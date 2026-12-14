//! `bvfs`: work with bono-vfs containers from the command line.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::mem::MaybeUninit;
use std::time::Instant;

use bono_vfs::codec::page::{INDEX_INTERIOR, INDEX_LEAF, TABLE_LEAF};
use bono_vfs::codec::{Report, decode_chunk, encode_chunk};
use bono_vfs::container::cache::Blocks;
use bono_vfs::container::{Container, Options};
use bono_vfs::optimize::{Background, Settings, optimize};
use bono_vfs::oslock::OsLock;
use bono_vfs::precision::{Profile, Spec, quantize};
use bono_vfs::schema::{Db, Schema};
use bono_vfs::storage::{FileStorage, Storage};
use rayon::prelude::*;
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};

type Fallible<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("codec") => codec(&args[1..]),
        Some("import") => import(&args[1..]),
        Some("export") => export(&args[1..]),
        Some("optimize") => optimize_cmd(&args[1..]),
        Some("stat") => stat(&args[1..]),
        Some("verify") => verify(&args[1..]),
        Some("bench") => bench(&args[1..]),
        Some("steps") => steps(&args[1..]),
        _ => {
            eprintln!(
                "usage: bvfs import <plain.db> <container> [--chunk-mib N]\n\
                 \x20      bvfs optimize <container> [--profile bono [--shift N] [--opp-shift N]] [--redo] [--threads N]\n\
                 \x20      bvfs stat <container>\n\
                 \x20      bvfs verify <container> <plain.db> [--profile bono [--shift N] [--opp-shift N]] [--integrity] [--values] [--columns]\n\
                 \x20      bvfs export <container> <plain.db>\n\
                 \x20      bvfs bench <plain.db> --dir <dir> [--rows N] [--speed X] [--optimize [--profile bono [--opp-shift N]]]\n\
                 \x20      bvfs steps [--shift N]\n\
                 \x20      bvfs codec <plain.db> [--chunk-mib N] [--skip-mib N] [--mib N] [--columns] [--profile bono [--shift N] [--opp-shift N]]"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("bvfs: {e}");
        std::process::exit(1);
    }
}

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|arg| arg == name)
}

fn option<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    let at = args.iter().position(|arg| arg == name)?;
    args.get(at + 1)?.parse().ok()
}

/// The schema of a plain database file that nothing else is writing, read without touching it.
fn schema_of(path: &str) -> Fallible<Schema> {
    let uri = format!("file:{}?mode=ro&immutable=1", path.replace('\\', "/"));
    let db = Db::open(&uri, libsqlite3_sys::SQLITE_OPEN_READONLY, None)?;
    // SAFETY: the connection is open and only used here
    Ok(unsafe { Schema::read(db.handle()) }?)
}

/// Runs the chunk codec over a plain SQLite file and says what it would come to.
fn codec(args: &[String]) -> Fallible<()> {
    let path = args.first().ok_or("which file?")?;
    let chunk_mib: usize = option(args, "--chunk-mib").unwrap_or(1);
    let skip_mib: u64 = option(args, "--skip-mib").unwrap_or(0);
    let limit_mib: Option<u64> = option(args, "--mib");
    let schema = schema_of(path)?;
    let hints = schema.hints();
    let mut names: HashMap<(u8, usize), String> = HashMap::new();
    for table in &schema.tables {
        let kinds: &[u8] = if table.without_rowid { &[INDEX_LEAF, INDEX_INTERIOR] } else { &[TABLE_LEAF] };
        for kind in kinds {
            if hints.classes.contains_key(&(*kind, table.cols.len())) {
                names.insert((*kind, table.cols.len()), table.name.clone());
            }
        }
    }

    let mut file = File::open(path)?;
    let mut header = [0u8; 100];
    file.read_exact(&mut header)?;
    let page_size = match u16::from_be_bytes([header[16], header[17]]) {
        1 => 65536,
        size => size as usize,
    };
    let chunk_blocks = (chunk_mib << 20) / page_size;
    let chunk_bytes = chunk_blocks * page_size;
    let mut data = Vec::new();
    {
        file.seek(SeekFrom::Start(skip_mib << 20))?;
        match limit_mib {
            Some(mib) => {
                file.take(mib << 20).read_to_end(&mut data)?;
            }
            None => {
                file.read_to_end(&mut data)?;
            }
        }
    }
    data.truncate(data.len() / page_size * page_size);

    let profile = match spec_of(args)? {
        Some(spec) => {
            let pages = std::fs::metadata(path)?.len() / page_size as u64;
            let profile = Profile::build(&schema, &spec, &header, pages);
            for note in &profile.skipped {
                println!("  note: {note}");
            }
            println!("  {} columns stored to a step (opp_shift {})", profile.applied.len(), profile.opponent_shift);
            Some(profile)
        }
        None => None,
    };

    let split: Option<u32> = option(args, "--split-key");
    let started = Instant::now();
    let results: Vec<Fallible<(usize, usize, Report, f64)>> = data
        .par_chunks(chunk_bytes)
        .map(|chunk| -> Fallible<(usize, usize, Report, f64)> {
            let mut blocks = Blocks::new(chunk_blocks, page_size);
            for (index, page) in chunk.chunks(page_size).enumerate() {
                blocks.set(index, page);
            }
            if let Some(profile) = &profile {
                profile.apply_chunk(&mut blocks);
            }
            let mut report = Report { split, ..Report::default() };
            let coded = encode_chunk(&blocks, Some(&hints), Some(&mut report))?;
            let decode_started = Instant::now();
            let back = decode_chunk(&coded, chunk_blocks, page_size)?;
            let decode_secs = decode_started.elapsed().as_secs_f64();
            if back != blocks {
                return Err("a chunk came back changed".into());
            }
            let zstd = zstd::bulk::compress(chunk, 3)?.len();
            Ok((coded.len(), zstd, report, decode_secs))
        })
        .collect();
    let elapsed = started.elapsed().as_secs_f64();

    let mut total = Report::default();
    let (mut coded, mut zstd, mut decode_secs) = (0usize, 0usize, 0.0);
    for result in results {
        let (c, z, report, secs) = result?;
        coded += c;
        zstd += z;
        decode_secs += secs;
        total.add(&report);
    }
    let mib = |bytes: usize| mib(bytes as u64);
    println!(
        "{}: {:.1} MiB in {} MiB chunks -> {:.2} MiB coded ({:.2}x), zstd-3 {:.2} MiB ({:.2}x)",
        path,
        mib(data.len()),
        chunk_mib,
        mib(coded),
        data.len() as f64 / coded as f64,
        mib(zstd),
        data.len() as f64 / zstd as f64
    );
    println!(
        "  {} pages, {} left whole ({:.2} MiB coded); layout {:.3} MiB; text {:.3} MiB; {:.1} s wall, decode {:.0} MiB/s per thread",
        total.pages,
        total.raw_pages,
        mib(total.raw_bytes),
        total.layout_bytes / 1048576.0,
        mib(total.lit_bytes),
        elapsed,
        mib(data.len()) / decode_secs
    );
    total.classes.sort_by(|a, b| {
        let bits = |class: &bono_vfs::codec::ClassReport| class.tally.cols.iter().sum::<f64>() + class.tally.ids + class.desc_bits;
        bits(b).total_cmp(&bits(a))
    });
    for class in &total.classes {
        let bits: f64 = class.tally.cols.iter().sum::<f64>() + class.tally.ids + class.desc_bits;
        let kind = match class.kind {
            TABLE_LEAF => "table leaf",
            INDEX_LEAF => "index leaf",
            INDEX_INTERIOR => "index interior",
            _ => "table interior",
        };
        let name = names.get(&(class.kind, class.ncols)).map(String::as_str).unwrap_or("?");
        println!(
            "  {name} ({kind}, {} columns): {} rows, {:.3} MiB = {:.1} bytes a row (descriptions {:.3} MiB, ids {:.3} MiB)",
            class.ncols,
            class.rows,
            bits / 8.0 / 1048576.0,
            bits / 8.0 / class.rows.max(1) as f64,
            class.desc_bits / 8.0 / 1048576.0,
            class.tally.ids / 8.0 / 1048576.0
        );
        if flag(args, "--columns") {
            let hint = hints.classes.get(&(class.kind, class.ncols));
            let mut cols: Vec<(usize, f64)> = class.tally.cols.iter().copied().enumerate().collect();
            cols.sort_by(|a, b| b.1.total_cmp(&a.1));
            let apart = class.tally.split_rows.max(1) as f64;
            let others = (class.rows - class.tally.split_rows).max(1) as f64;
            if class.tally.split_rows > 0 {
                let own: f64 = class.tally.split_cols.iter().sum();
                println!(
                    "      the key's {} rows: {:.1} bytes a row; the other {} rows: {:.1} bytes a row",
                    class.tally.split_rows,
                    own / 8.0 / apart,
                    class.rows - class.tally.split_rows,
                    (class.tally.cols.iter().sum::<f64>() - own) / 8.0 / others
                );
            }
            for (col, col_bits) in cols.iter().filter(|(_, bits)| *bits / class.rows.max(1) as f64 > 0.05) {
                let name = hint.and_then(|hint| hint.names.get(*col)).map(String::as_str).unwrap_or("?");
                let own = class.tally.split_cols.get(*col).copied().unwrap_or(0.0);
                let name_of = |col: usize| hint.and_then(|hint| hint.names.get(col)).cloned().unwrap_or_else(|| format!("#{col}"));
                let plan = class.plan.as_ref().and_then(|plan| plan.cols.get(*col)).map(|mode| mode.show(&name_of)).unwrap_or_default();
                println!(
                    "      {:>3} {:<36} {:>7.2} bits a row  {:>5.1}%   key {:>6.2}  others {:>6.2}   {}",
                    col,
                    name,
                    col_bits / class.rows.max(1) as f64,
                    100.0 * col_bits / bits,
                    own / apart,
                    (col_bits - own) / others,
                    plan
                );
            }
        }
    }
    Ok(())
}

fn spec_of(args: &[String]) -> Fallible<Option<Spec>> {
    match option::<String>(args, "--profile").as_deref() {
        Some("bono") => Ok(Some(Spec::bono_split(
            option(args, "--shift").unwrap_or(0),
            option(args, "--opp-shift").unwrap_or(0),
        ))),
        Some("exact") | None => Ok(None),
        Some(other) => Err(format!("no profile called {other}").into()),
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / 1048576.0
}

/// A container file opened without SQLite.
fn open_container(path: &str, write: bool) -> Fallible<(FileStorage, Container)> {
    let st = FileStorage(OpenOptions::new().read(true).write(write).open(path)?);
    let container = Container::open(&st, Box::new(OsLock::new(path)), Options::default())?;
    Ok((st, container))
}

/// Copies a plain SQLite file into a new container, page for page.
fn import(args: &[String]) -> Fallible<()> {
    let [src, dst, ..] = args else { return Err("usage: bvfs import <plain.db> <container> [--chunk-mib N]".into()) };
    let chunk_mib: u32 = option(args, "--chunk-mib").unwrap_or(8);
    if std::fs::metadata(format!("{src}-wal")).is_ok_and(|wal| wal.len() > 0) {
        return Err(format!("{src}-wal holds changes that aren't in {src} yet: checkpoint the database first").into());
    }
    let started = Instant::now();
    let mut file = File::open(src)?;
    let mut magic = [0u8; 16];
    file.read_exact(&mut magic)?;
    if &magic != b"SQLite format 3\0" {
        return Err(format!("{src} isn't a SQLite database").into());
    }
    file.seek(SeekFrom::Start(0))?;
    let st = FileStorage(OpenOptions::new().read(true).write(true).create_new(true).open(dst)?);
    let options = Options { chunk_bytes: chunk_mib << 20, ..Options::default() };
    let container = Container::open(&st, Box::new(OsLock::new(dst)), options)?;
    let mut buf = vec![0u8; 4 << 20];
    let mut off = 0u64;
    loop {
        let mut filled = 0;
        while filled < buf.len() {
            let n = file.read(&mut buf[filled..])?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        container.write(&st, off, &buf[..filled])?;
        off += filled as u64;
        if filled < buf.len() {
            break;
        }
    }
    // The file is one state of the database, whole
    container.settle(&st)?;
    container.seal_all(&st)?;
    container.compact(&st)?;
    let physical = st.size()?;
    println!(
        "{src}: {:.1} MiB -> {dst}: {:.1} MiB ({:.2}x, zstd chunks of {chunk_mib} MiB) in {:.1} s",
        mib(off),
        mib(physical),
        off as f64 / physical as f64,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Writes the database in a container out as a plain SQLite file.
fn export(args: &[String]) -> Fallible<()> {
    let [src, dst, ..] = args else { return Err("usage: bvfs export <container> <plain.db>".into()) };
    let started = Instant::now();
    let (st, container) = open_container(src, false)?;
    let size = container.size(&st)?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(dst)?;
    const PIECE: u64 = 8 << 20;
    let pieces: Vec<u64> = (0..size.div_ceil(PIECE)).collect();
    for batch in pieces.chunks(16) {
        let mut bufs: Vec<Box<[MaybeUninit<u8>]>> = batch
            .iter()
            .map(|piece| Box::new_uninit_slice(PIECE.min(size - piece * PIECE) as usize))
            .collect();
        let read: Vec<Fallible<&mut [u8]>> = batch
            .par_iter()
            .zip(bufs.par_iter_mut())
            .map(|(piece, buf)| -> Fallible<&mut [u8]> {
                let (bytes, _) = container.read(&st, piece * PIECE, buf)?;
                Ok(bytes)
            })
            .collect();
        for buf in read {
            out.write_all(buf?)?;
        }
    }
    out.sync_all()?;
    println!("{src} -> {dst}: {:.1} MiB in {:.1} s", mib(size), started.elapsed().as_secs_f64());
    Ok(())
}

fn optimize_cmd(args: &[String]) -> Fallible<()> {
    let path = args.first().ok_or("usage: bvfs optimize <container> [--profile bono [--shift N]] [--redo] [--threads N]")?;
    let mut settings = Settings::finished(spec_of(args)?);
    settings.redo = flag(args, "--redo");
    settings.threads = option(args, "--threads").unwrap_or(0);
    let started = Instant::now();
    let outcome = optimize(path, &settings)?;
    for note in &outcome.notes {
        println!("  note: {note}");
    }
    println!(
        "{path}: {:.1} MiB of database, {:.2} MiB -> {:.2} MiB on disk ({:.2}x; chunks {:.2} MiB -> {:.2} MiB) in {:.1} s",
        mib(outcome.logical),
        mib(outcome.before),
        mib(outcome.after),
        outcome.logical as f64 / outcome.after.max(1) as f64,
        mib(outcome.stored_before),
        mib(outcome.stored_after),
        started.elapsed().as_secs_f64()
    );
    println!(
        "  {} chunks: {} coded, {} coded before, {} no smaller, {} changed meanwhile; {} columns stored to a step in {} pages",
        outcome.chunks,
        outcome.coded,
        outcome.done_before,
        outcome.no_gain,
        outcome.raced,
        outcome.applied.len(),
        outcome.stepped_pages
    );
    Ok(())
}

fn connect(path: &str, vfs: bool) -> Fallible<Connection> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    if vfs {
        bono_vfs::register(false)?;
        // Able to write, so that it can take the write-ahead log's files away when it closes
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_URI | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        Ok(Connection::open_with_flags_and_vfs(path, flags, bono_vfs::VFS_NAME)?)
    } else {
        Ok(Connection::open_with_flags(format!("file:{}?mode=ro&immutable=1", path.replace('\\', "/")), flags)?)
    }
}

/// Seconds of session time a bono database holds, from where its recording epochs start.
fn recorded_seconds(conn: &Connection) -> Option<f64> {
    let time_at = |sql: &str, id: i64| conn.query_row(sql, [id], |row| row.get::<_, f64>(0)).ok();
    let last: i64 = conn.query_row("SELECT max(id) FROM telemetry", [], |row| row.get(0)).ok()?;
    let mut starts: Vec<i64> = Vec::new();
    if let Ok(mut query) = conn.prepare("SELECT DISTINCT telemetry_from FROM epoch WHERE telemetry_from IS NOT NULL ORDER BY 1") {
        starts = query.query_map([], |row| row.get(0)).ok()?.filter_map(|id| id.ok()).collect();
    }
    if starts.is_empty() {
        starts.push(1);
    }
    let mut total = 0.0;
    for (i, from) in starts.iter().enumerate() {
        let upto = starts.get(i + 1).map_or(last, |next| next - 1);
        let first = time_at("SELECT session_time FROM telemetry WHERE id >= ?1 ORDER BY id LIMIT 1", *from)?;
        let end = time_at("SELECT session_time FROM telemetry WHERE id <= ?1 ORDER BY id DESC LIMIT 1", upto)?;
        total += (end - first).max(0.0);
    }
    Some(total)
}

/// What a container holds and how large it is.
fn stat(args: &[String]) -> Fallible<()> {
    let path = args.first().ok_or("usage: bvfs stat <container>")?;
    let (st, container) = open_container(path, true)?;
    let stats = container.stats(&st)?;
    let physical = st.size()?;
    println!(
        "{path}: {:.1} MiB of database in {:.2} MiB on disk ({:.2}x), {} chunks of {} KiB",
        mib(stats.logical_size),
        mib(physical),
        stats.logical_size as f64 / physical.max(1) as f64,
        stats.chunks,
        stats.chunk_blocks as u64 * stats.block_size as u64 / 1024
    );
    println!(
        "  page codec: {} chunks, {:.2} MiB; zstd: {} chunks, {:.2} MiB; pages rewritten beside their chunk: {:.2} MiB; log: {} segments, {} pages; {}",
        stats.struct_chunks,
        mib(stats.struct_bytes),
        stats.zstd_chunks,
        mib(stats.zstd_bytes),
        mib(stats.overlay_bytes),
        stats.log_segments,
        stats.hot_blocks,
        if stats.ckpt & 1 == 0 { "settled" } else { "not settled" }
    );
    drop((st, container));
    if let Some(seconds) = connect(path, true).ok().and_then(|conn| recorded_seconds(&conn)).filter(|seconds| *seconds > 0.0) {
        let rate = physical as f64 / seconds;
        println!(
            "  {:.0} s of session time: {:.2} KiB/s on disk ({:.1} KiB/s as a plain file) = {:.3} GiB per 24 hours",
            seconds,
            rate / 1024.0,
            stats.logical_size as f64 / seconds / 1024.0,
            rate * 86400.0 / (1u64 << 30) as f64
        );
    }
    Ok(())
}

#[derive(Default)]
struct Moved {
    values: u64,
    worst: f64,
    worst_ratio: f64,
}

fn matches_step(got: f64, want: f64, bits: i8) -> bool {
    let q = quantize(want, bits);
    q.to_bits() == got.to_bits() || (q == 0.0 && got.to_bits() == 0)
}

/// Compares every value of one table. Returns rows, values looked at, and by column what moved.
fn compare_table(
    container: &str,
    plain: &str,
    table: &bono_vfs::schema::Table,
    steps: &HashMap<(String, String), i8>,
    opp_shift: i8,
) -> Fallible<(u64, u64, Vec<(String, i8, Moved)>)> {
    let (a, b) = (connect(container, true)?, connect(plain, false)?);
    let name = table.name.replace('"', "\"\"");
    let has_flag = table.cols.iter().any(|c| c.name == "is_player" && c.decl == "INTEGER");
    let parent_fk = if opp_shift != 0 && !has_flag {
        table.refs.iter().find(|(_, to_table, _)| to_table.eq_ignore_ascii_case("telemetry")).map(|(from, _, _)| from.clone())
    } else {
        None
    };
    let sql = if table.without_rowid {
        let mut keys: Vec<&bono_vfs::schema::Column> = table.cols.iter().filter(|col| col.pk > 0).collect();
        keys.sort_by_key(|col| col.pk);
        let keys: Vec<String> = keys.iter().map(|col| format!("t.\"{}\"", col.name.replace('"', "\"\""))).collect();
        if let Some(fk) = &parent_fk {
            format!(
                "SELECT t.*, COALESCE(p.is_player, 1) FROM \"{name}\" t LEFT JOIN telemetry p ON p.id = t.\"{}\" ORDER BY {}",
                fk.replace('"', "\"\""),
                keys.join(", ")
            )
        } else {
            format!("SELECT t.* FROM \"{name}\" t ORDER BY {}", keys.join(", "))
        }
    } else {
        format!("SELECT rowid, * FROM \"{name}\" ORDER BY rowid")
    };
    let (mut qa, mut qb) = (a.prepare(&sql)?, b.prepare(&sql)?);
    let all_cols: Vec<String> = qa.column_names().iter().map(|name| name.to_string()).collect();
    let data_cols = if parent_fk.is_some() { all_cols.len() - 1 } else { all_cols.len() };
    let flag_idx = if parent_fk.is_some() {
        Some(data_cols)
    } else if opp_shift != 0 && has_flag {
        all_cols[..data_cols].iter().position(|c| c == "is_player")
    } else {
        None
    };
    let columns = all_cols[..data_cols].to_vec();
    let bits: Vec<Option<i8>> = columns.iter().map(|col| steps.get(&(table.name.clone(), col.clone())).copied()).collect();
    let mut moved: Vec<Moved> = columns.iter().map(|_| Moved::default()).collect();
    let (mut ra, mut rb) = (qa.query([])?, qb.query([])?);
    let (mut rows, mut values) = (0u64, 0u64);
    loop {
        let (Some(x), Some(y)) = (ra.next()?, rb.next()?) else { break };
        rows += 1;
        let is_opp = flag_idx.is_some_and(|fi| matches!(y.get_ref(fi), Ok(ValueRef::Integer(0))));
        for (i, column) in columns.iter().enumerate() {
            let (got, want) = (x.get_ref(i)?, y.get_ref(i)?);
            values += 1;
            if got == want {
                continue;
            }
            match (got, want, bits[i]) {
                (ValueRef::Real(got), ValueRef::Real(want), _) if got.to_bits() == want.to_bits() => {}
                (ValueRef::Real(got), ValueRef::Real(want), Some(b)) => {
                    let opp_b = (b as i16 + opp_shift as i16).clamp(-20, 40) as i8;
                    let allowed = if is_opp && opp_shift != 0 {
                        if matches_step(got, want, opp_b) {
                            Some(opp_b)
                        } else if parent_fk.is_some() && matches_step(got, want, b) {
                            // Boundary child row whose parent lay in another chunk kept player precision
                            Some(b)
                        } else {
                            None
                        }
                    } else if matches_step(got, want, b) {
                        Some(b)
                    } else {
                        None
                    };
                    if let Some(used) = allowed {
                        let diff = (got - want).abs();
                        let half = 0.5 * 2f64.powi(-(used as i32));
                        moved[i].values += 1;
                        moved[i].worst = moved[i].worst.max(diff);
                        moved[i].worst_ratio = moved[i].worst_ratio.max(diff / half);
                    } else {
                        return Err(format!("{}.{column}, row {rows}: {want:?} in the plain file, {got:?} in the container", table.name).into());
                    }
                }
                _ => {
                    return Err(format!("{}.{column}, row {rows}: {want:?} in the plain file, {got:?} in the container", table.name).into());
                }
            }
        }
    }
    if ra.next()?.is_some() || rb.next()?.is_some() {
        return Err(format!("{}: the two don't have the same number of rows", table.name).into());
    }
    let moved = columns.into_iter().zip(bits).zip(moved).filter(|(_, moved)| moved.values > 0);
    Ok((rows, values, moved.map(|((column, bits), moved)| (column, bits.unwrap_or(0), moved)).collect()))
}

/// Checks a container against the plain database it was made from: byte for byte, or, when a
/// profile was applied, value for value with every difference accounted for by a column's step.
fn verify(args: &[String]) -> Fallible<()> {
    let [path, plain, ..] = args else {
        return Err("usage: bvfs verify <container> <plain.db> [--profile bono [--shift N]] [--integrity]".into());
    };
    let started = Instant::now();
    let (st, container) = open_container(path, false)?;
    let size = container.size(&st)?;
    let source = FileStorage(File::open(plain)?);
    if source.size()? != size {
        return Err(format!("the container holds {size} bytes and {plain} has {}", source.size()?).into());
    }
    let page = container.block_size(&st)?.ok_or("the container is empty")? as usize;
    const PIECE: u64 = 8 << 20;
    let differing: Vec<Fallible<u64>> = (0..size.div_ceil(PIECE))
        .into_par_iter()
        .map(|piece| -> Fallible<u64> {
            let off = piece * PIECE;
            let len = PIECE.min(size - off) as usize;
            let mut got_buf = Box::new_uninit_slice(len);
            let mut want = vec![0u8; len];
            let (got, _) = container.read(&st, off, &mut got_buf)?;
            source.read_at(off, &mut want)?;
            Ok(got.chunks(page).zip(want.chunks(page)).filter(|(got, want)| got != want).count() as u64)
        })
        .collect();
    let mut pages = 0;
    for count in differing {
        pages += count?;
    }
    drop((st, container));
    println!("{path}: {} pages, {pages} differ from {plain} ({:.1} s)", size / page as u64, started.elapsed().as_secs_f64());
    if flag(args, "--integrity") {
        let conn = connect(path, true)?;
        let result: String = conn.query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
        println!("  integrity_check: {result} ({:.1} s)", started.elapsed().as_secs_f64());
        if result != "ok" {
            return Err("the database in the container isn't sound".into());
        }
    }
    if pages == 0 && !flag(args, "--values") {
        println!("  every byte is the same");
        return Ok(());
    }
    let schema = schema_of(plain)?;
    let mut steps: HashMap<(String, String), i8> = HashMap::new();
    let mut opp_shift = 0i8;
    if let Some(spec) = spec_of(args)? {
        let mut header = [0u8; 100];
        source.read_at(0, &mut header)?;
        let profile = Profile::build(&schema, &spec, &header, size / page as u64);
        opp_shift = profile.opponent_shift;
        steps.extend(profile.applied.iter().map(|(table, column, bits)| ((table.clone(), column.clone()), *bits)));
    }
    let results: Vec<_> = schema.tables.par_iter().map(|table| (table, compare_table(path, plain, table, &steps, opp_shift))).collect();
    let (mut rows, mut values, mut moved_values, mut worst) = (0u64, 0u64, 0u64, 0.0f64);
    let mut lines = Vec::new();
    for (table, result) in results {
        let (table_rows, table_values, moved) = result?;
        rows += table_rows;
        values += table_values;
        for (column, bits, moved) in moved {
            let half = 0.5 * 2f64.powi(-(bits as i32));
            moved_values += moved.values;
            worst = worst.max(moved.worst_ratio);
            lines.push(format!(
                "    {}.{column}: step {}, {} values moved, by at most {:.3e} ({:.0}% of half a step)",
                table.name,
                2.0 * half,
                moved.values,
                moved.worst,
                100.0 * moved.worst_ratio
            ));
        }
    }
    println!(
        "  {rows} rows, {values} values: {} are the same; {moved_values} in {} columns are at the nearest multiple of their column's step, at most {:.0}% of half a step away ({:.1} s)",
        values - moved_values,
        lines.len(),
        100.0 * worst,
        started.elapsed().as_secs_f64()
    );
    if flag(args, "--columns") {
        for line in lines {
            println!("{line}");
        }
    }
    Ok(())
}

/// Replays a recording's telemetry rows into a plain file and into a container, a commit for
/// every sixty rows, and says how fast each took them.
fn bench(args: &[String]) -> Fallible<()> {
    let usage = "usage: bvfs bench <plain.db> --dir <dir> [--rows N] [--speed X] [--optimize [--profile bono]]";
    let src = args.first().ok_or(usage)?;
    let dir: String = option(args, "--dir").ok_or(usage)?;
    let rows: i64 = option(args, "--rows").unwrap_or(300_000);
    let spec = spec_of(args)?;
    let source = format!("file:{}?mode=ro&immutable=1", src.replace('\\', "/"));
    for vfs in [false, true] {
        let path = format!("{dir}/bench-{}.db", if vfs { "bvfs" } else { "plain" });
        for suffix in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{path}{suffix}"));
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = if vfs {
            bono_vfs::register(false)?;
            Connection::open_with_flags_and_vfs(&path, flags, bono_vfs::VFS_NAME)?
        } else {
            Connection::open_with_flags(&path, flags)?
        };
        conn.query_row("PRAGMA journal_mode=WAL", [], |_| Ok(()))?;
        conn.execute_batch("PRAGMA synchronous=NORMAL")?;
        conn.execute("ATTACH DATABASE ?1 AS src", [&source])?;
        let ddl: Vec<String> = {
            let mut query = conn.prepare(
                "SELECT sql FROM src.sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type = 'table' DESC, rowid",
            )?;
            query.query_map([], |row| row.get(0))?.collect::<Result<_, _>>()?
        };
        for sql in ddl {
            conn.execute_batch(&sql)?;
        }
        let first: i64 = conn.query_row("SELECT min(id) FROM src.telemetry", [], |row| row.get(0))?;
        // With a speed, rows go in that many times as fast as they were recorded, the way a
        // recorder writes them; without one, as fast as they can
        let speed: Option<f64> = option(args, "--speed");
        let time_at = |id: i64| -> Option<f64> { conn.query_row("SELECT session_time FROM src.telemetry WHERE id = ?1", [id], |row| row.get(0)).ok() };
        let began = time_at(first).unwrap_or(0.0);
        let background = (vfs && flag(args, "--optimize"))
            .then(|| Background::start(&path, Settings::recording(spec.clone()), std::time::Duration::from_secs(1)));
        let started = Instant::now();
        let (mut copied, mut commits, mut coded, mut passes, mut raced) = (0usize, 0u32, 0u64, 0u32, 0u64);
        let mut failures: Vec<String> = Vec::new();
        {
            let mut cars = conn.prepare("INSERT INTO telemetry SELECT * FROM src.telemetry WHERE id >= ?1 AND id < ?2")?;
            let mut wheels =
                conn.prepare("INSERT INTO telemetry_wheel SELECT * FROM src.telemetry_wheel WHERE telemetry_id >= ?1 AND telemetry_id < ?2")?;
            let mut at = first;
            while at < first + rows {
                conn.execute_batch("BEGIN")?;
                copied += cars.execute([at, at + 60])?;
                copied += wheels.execute([at, at + 60])?;
                conn.execute_batch("COMMIT")?;
                commits += 1;
                at += 60;
                if let Some(speed) = speed {
                    let due = time_at(at).map_or(0.0, |time| (time - began) / speed);
                    let ahead = due - started.elapsed().as_secs_f64();
                    if ahead > 0.0 {
                        std::thread::sleep(std::time::Duration::from_secs_f64(ahead.min(5.0)));
                    }
                }
                match background.as_ref().and_then(Background::take_last) {
                    Some(Ok(outcome)) => {
                        passes += 1;
                        coded += outcome.coded;
                        raced += outcome.raced;
                        for note in outcome.notes {
                            if !failures.contains(&note) {
                                failures.push(note);
                            }
                        }
                    }
                    Some(Err(e)) => {
                        passes += 1;
                        let said = e.to_string();
                        if !failures.contains(&said) {
                            failures.push(said);
                        }
                    }
                    None => {}
                }
            }
        }
        let wall = started.elapsed().as_secs_f64();
        let session: f64 = conn.query_row("SELECT max(session_time) - min(session_time) FROM telemetry", [], |row| row.get(0))?;
        let pages: i64 = conn.query_row("PRAGMA page_count", [], |row| row.get(0))?;
        let page: i64 = conn.query_row("PRAGMA page_size", [], |row| row.get(0))?;
        let inside: Option<String> = if vfs { conn.query_row("PRAGMA bvfs_stats", [], |row| row.get(0)).ok() } else { None };
        let while_open = std::fs::metadata(&path)?.len();
        drop(background);
        drop(conn);
        let logical = (pages * page) as u64;
        let physical = std::fs::metadata(&path)?.len();
        println!(
            "{}: {copied} rows in {commits} commits, {:.1} MiB of database in {:.2} s = {:.0} rows/s, {:.1} MiB/s, {:.0} times as fast as it was recorded; {:.1} MiB on disk",
            if vfs { "container" } else { "plain file" },
            mib(logical),
            wall,
            copied as f64 / wall,
            mib(logical) / wall,
            session / wall,
            mib(physical)
        );
        if let Some(inside) = inside {
            println!("  when the last row was written: {:.1} MiB on disk; {inside}", mib(while_open));
        }
        if vfs && flag(args, "--optimize") {
            println!("  {coded} chunks were coded beside the writer in {passes} passes ({raced} times a chunk changed meanwhile and was left for later)");
            for said in &failures {
                println!("  a pass said: {said}");
            }
            let started = Instant::now();
            let outcome = optimize(&path, &Settings::finished(spec.clone()))?;
            for note in &outcome.notes {
                println!("  note: {note}");
            }
            println!(
                "  once closed: {} more chunks coded in {:.1} s, {:.2} MiB on disk ({:.2}x) = {:.3} GiB per 24 hours of this",
                outcome.coded,
                started.elapsed().as_secs_f64(),
                mib(outcome.after),
                logical as f64 / outcome.after.max(1) as f64,
                outcome.after as f64 / session * 86400.0 / (1u64 << 30) as f64
            );
        }
    }
    Ok(())
}

/// Prints the steps of the `bono` profile: what is stored to which step, and why.
fn steps(args: &[String]) -> Fallible<()> {
    let shift: i16 = option(args, "--shift").unwrap_or(0);
    println!("| table | columns | step | why |");
    println!("|---|---|---|---|");
    for group in bono_vfs::precision::BONO {
        let bits = (group.bits as i16 + shift).clamp(-20, 40) as i32;
        let step = 2f64.powi(-bits);
        let columns: Vec<String> = group.columns.iter().map(|column| format!("`{column}`")).collect();
        println!("| `{}` | {} | {} {} | {} |", group.table, columns.join(", "), step, group.unit, group.why);
    }
    Ok(())
}
