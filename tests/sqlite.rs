//! SQLite, through the VFS, on real files.

use bono_vfs::container::{Container, Options};
use bono_vfs::oslock::OsLock;
use bono_vfs::storage::FileStorage;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rusqlite::{Connection, OpenFlags};
use std::path::Path;

fn open(path: &Path) -> Connection {
    bono_vfs::register(false).unwrap();
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_URI
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags_and_vfs(path, flags, bono_vfs::VFS_NAME).unwrap();
    conn.busy_timeout(std::time::Duration::from_secs(10)).unwrap();
    conn
}

/// The journal mode and sync level bono's recorder uses.
fn wal(conn: &Connection) {
    let mode: String = conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0)).unwrap();
    assert_eq!(mode, "wal");
    conn.execute_batch("PRAGMA synchronous=NORMAL").unwrap();
}

fn is_container(path: &Path) -> bool {
    std::fs::read(path).unwrap().starts_with(b"BONOVFS1")
}

fn is_plain(path: &Path) -> bool {
    std::fs::read(path).unwrap().starts_with(b"SQLite format 3\0")
}

fn stats(conn: &Connection) -> String {
    conn.query_row("PRAGMA bvfs_stats", [], |row| row.get(0)).unwrap()
}

fn integrity(conn: &Connection) {
    let result: String = conn.query_row("PRAGMA integrity_check", [], |row| row.get(0)).unwrap();
    assert_eq!(result, "ok");
}

/// Every row of `t`, with reals as their bits.
fn rows(conn: &Connection) -> Vec<(i64, Option<u64>, Option<String>)> {
    let mut query = conn.prepare("SELECT id, v, s FROM t ORDER BY id").unwrap();
    query
        .query_map([], |row| Ok((row.get(0)?, row.get::<_, Option<f64>>(1)?.map(f64::to_bits), row.get(2)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// Inserts, updates, deletes, an index and a vacuum: the same on any connection given the seed.
fn workload(conn: &mut Connection, seed: u64, rounds: usize) {
    let mut rng = StdRng::seed_from_u64(seed);
    conn.execute_batch("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, v REAL, s TEXT)").unwrap();
    for round in 0..rounds {
        let tx = conn.transaction().unwrap();
        for _ in 0..rng.random_range(50..400) {
            let text: String = (0..rng.random_range(0..120)).map(|_| rng.random_range('a'..='z')).collect();
            tx.execute("INSERT INTO t (v, s) VALUES (?1, ?2)", (rng.random::<f64>() * 1e3, text)).unwrap();
        }
        let top: i64 = tx.query_row("SELECT coalesce(max(id), 0) FROM t", [], |row| row.get(0)).unwrap();
        for _ in 0..30 {
            tx.execute("UPDATE t SET v = ?1 WHERE id = ?2", (rng.random::<f64>(), rng.random_range(0..=top))).unwrap();
        }
        tx.execute("DELETE FROM t WHERE id % 17 = ?1 AND id < ?2", (round as i64 % 17, top / 2)).unwrap();
        if rng.random_range(0..5) == 0 {
            // A transaction that is given up leaves no trace
            tx.execute("DELETE FROM t", []).unwrap();
            tx.rollback().unwrap();
        } else {
            tx.commit().unwrap();
        }
        match round {
            5 => conn.execute_batch("CREATE INDEX IF NOT EXISTS t_by_v ON t (v)").unwrap(),
            12 => conn.execute_batch("VACUUM").unwrap(),
            _ => {}
        }
    }
}

/// The file SQLite sees inside a container, read without SQLite.
fn logical_file(path: &Path) -> Vec<u8> {
    let st = FileStorage(std::fs::File::open(path).unwrap());
    let container = Container::open(&st, Box::new(OsLock::new(path)), Options::default()).unwrap();
    let mut raw = Box::new_uninit_slice(container.size(&st).unwrap() as usize);
    let (data, full) = container.read(&st, 0, &mut raw).unwrap();
    assert!(full);
    data.to_vec()
}

#[test]
fn a_wal_database_lives_in_a_container() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.db");
    let mut conn = open(&path);
    wal(&conn);
    workload(&mut conn, 1, 40);
    let before = rows(&conn);
    assert!(before.len() > 1000);
    integrity(&conn);
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    let report = stats(&conn);
    assert!(report.contains("settled=true"), "{report}");
    drop(conn);

    assert!(is_container(&path));
    let conn = open(&path);
    assert_eq!(rows(&conn), before);
    integrity(&conn);
    drop(conn);

    // What is inside is an ordinary database file, byte for byte what SQLite wrote
    let plain = dir.path().join("plain.db");
    std::fs::write(&plain, logical_file(&path)).unwrap();
    let conn = Connection::open(&plain).unwrap();
    assert_eq!(rows(&conn), before);
    integrity(&conn);
}

#[test]
fn the_same_work_gives_the_same_database_as_a_plain_file() {
    let dir = tempfile::tempdir().unwrap();
    for (mode, seed) in [("WAL", 2), ("DELETE", 3), ("TRUNCATE", 4)] {
        let ours = dir.path().join(format!("ours-{mode}.db"));
        let theirs = dir.path().join(format!("theirs-{mode}.db"));
        let mut a = open(&ours);
        let mut b = Connection::open(&theirs).unwrap();
        for conn in [&mut a, &mut b] {
            let _: String = conn.query_row(&format!("PRAGMA journal_mode={mode}"), [], |row| row.get(0)).unwrap();
            workload(conn, seed, 25);
        }
        assert_eq!(rows(&a), rows(&b), "{mode}");
        integrity(&a);
        drop((a, b));
        assert!(is_container(&ours) && is_plain(&theirs));
        // Not only the same rows: the same file
        assert!(logical_file(&ours) == std::fs::read(&theirs).unwrap(), "{mode}: the files differ");
    }
}

#[test]
fn readers_in_other_connections_follow_a_writer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("live.db");
    let conn = open(&path);
    wal(&conn);
    conn.execute_batch("CREATE TABLE t (id INTEGER PRIMARY KEY, v REAL, s TEXT); PRAGMA wal_autocheckpoint=200")
        .unwrap();
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (path, done) = (&path, &done);
        for _ in 0..3 {
            scope.spawn(move || {
                let conn = open(path);
                let mut last = 0;
                while !done.load(std::sync::atomic::Ordering::Acquire) {
                    // Row n holds v = n: a reader that saw part of a commit, or pages from two
                    // states of the file, would count rows whose sum doesn't fit
                    let (count, sum): (i64, f64) = conn
                        .query_row("SELECT count(*), coalesce(sum(v), 0) FROM t", [], |row| Ok((row.get(0)?, row.get(1)?)))
                        .unwrap();
                    assert_eq!(sum, (count * (count + 1) / 2) as f64);
                    assert!(count >= last && count % 100 == 0);
                    last = count;
                }
                assert!(last > 0);
            });
        }
        let filler = "x".repeat(300);
        for batch in 0..150 {
            let tx = conn.unchecked_transaction().unwrap();
            for n in 1..=100 {
                tx.execute("INSERT INTO t (v, s) VALUES (?1, ?2)", ((batch * 100 + n) as f64, &filler)).unwrap();
            }
            tx.commit().unwrap();
        }
        done.store(true, std::sync::atomic::Ordering::Release);
    });
    integrity(&conn);
    let count: i64 = conn.query_row("SELECT count(*) FROM t", [], |row| row.get(0)).unwrap();
    assert_eq!(count, 15_000);
    drop(conn);
    // 15,000 rows of 300 repeated letters: the container is much smaller than the database
    let logical = logical_file(&path).len() as u64;
    let physical = std::fs::metadata(&path).unwrap().len();
    assert!(physical * 3 < logical, "{physical} bytes on disk for a {logical} byte database");
}

#[test]
fn plain_databases_stay_plain() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.db");
    let mut conn = Connection::open(&path).unwrap();
    workload(&mut conn, 5, 5);
    let before = rows(&conn);
    drop(conn);

    let mut conn = open(&path);
    assert_eq!(rows(&conn), before);
    workload(&mut conn, 6, 5);
    integrity(&conn);
    drop(conn);
    assert!(is_plain(&path));

    // And a new one is plain when asked for
    let path = dir.path().join("new.db");
    let uri = format!("file:///{}?bvfs=off", path.display().to_string().replace('\\', "/").trim_start_matches('/'));
    bono_vfs::register(false).unwrap();
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE | OpenFlags::SQLITE_OPEN_URI;
    let mut conn = Connection::open_with_flags_and_vfs(&uri, flags, bono_vfs::VFS_NAME).unwrap();
    workload(&mut conn, 7, 3);
    drop(conn);
    assert!(is_plain(&path));
}

#[test]
fn a_backup_lands_in_a_container() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source.db");
    let mut src = Connection::open(&source).unwrap();
    workload(&mut src, 8, 30);
    let path = dir.path().join("copy.db");
    let mut dst = open(&path);
    rusqlite::backup::Backup::new(&src, &mut dst)
        .unwrap()
        .run_to_completion(500, std::time::Duration::ZERO, None)
        .unwrap();
    assert_eq!(rows(&dst), rows(&src));
    integrity(&dst);
    let report: String = dst.query_row("PRAGMA bvfs_compact", [], |row| row.get(0)).unwrap();
    assert!(report.contains("log_blocks=0"), "{report}");
    assert_eq!(rows(&dst), rows(&src));
    drop(dst);
    assert!(is_container(&path));
    assert_eq!(rows(&open(&path)), rows(&src));
}

#[test]
fn only_a_finished_checkpoint_settles_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settle.db");
    let mut conn = open(&path);
    // Pages written straight into the file, as a rollback journal has it done, may be half
    // of a transaction
    workload(&mut conn, 9, 3);
    assert!(stats(&conn).contains("settled=false"));
    wal(&conn);
    workload(&mut conn, 10, 3);
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    assert!(stats(&conn).contains("settled=true"));
    // Commits that are only in the write-ahead log leave the file as it was
    workload(&mut conn, 11, 1);
    assert!(stats(&conn).contains("settled=true"));
    conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)").unwrap();
    assert!(stats(&conn).contains("settled=true"));
}

/// A connection that makes a container with chunks small enough for a test to fill many.
fn open_small(path: &Path) -> Connection {
    bono_vfs::register(false).unwrap();
    let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
        | OpenFlags::SQLITE_OPEN_CREATE
        | OpenFlags::SQLITE_OPEN_URI
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let uri = format!("file:{}?bvfs_chunk_kib=256", path.to_string_lossy().replace('\\', "/"));
    let conn = Connection::open_with_flags_and_vfs(uri, flags, bono_vfs::VFS_NAME).unwrap();
    conn.busy_timeout(std::time::Duration::from_secs(10)).unwrap();
    conn
}

const SAMPLES: &str = "CREATE TABLE IF NOT EXISTS sample (id INTEGER PRIMARY KEY, car INTEGER NOT NULL, at REAL NOT NULL, \
                       speed REAL, load REAL, gear INTEGER, note TEXT)";

/// Rows like a recorder's: a few cars, each with values that drift.
fn record(conn: &mut Connection, rng: &mut StdRng, ticks: usize) {
    let tx = conn.transaction().unwrap();
    let from: i64 = tx.query_row("SELECT count(*) FROM sample", [], |row| row.get(0)).unwrap();
    for tick in 0..ticks {
        for car in 0..6i64 {
            let at = (from / 6 + tick as i64) as f64 * 0.05;
            let speed = 50.0 + 20.0 * (at * 0.3 + car as f64).sin() + rng.random::<f64>() * 0.01;
            let load = 4000.0 + 900.0 * (at * 1.7).cos() + rng.random::<f64>();
            let note = (tick % 97 == 0).then(|| format!("lap {tick}"));
            tx.execute(
                "INSERT INTO sample (car, at, speed, load, gear, note) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                (car, at, speed, load, 1 + (tick / 40 % 6) as i64, note),
            )
            .unwrap();
        }
    }
    tx.commit().unwrap();
}

type Sample = (i64, i64, u64, Option<u64>, Option<u64>, Option<i64>, Option<String>);

fn samples(conn: &Connection) -> Vec<Sample> {
    let bits = |value: Option<f64>| value.map(f64::to_bits);
    let mut query = conn.prepare("SELECT id, car, at, speed, load, gear, note FROM sample ORDER BY id").unwrap();
    query
        .query_map([], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get::<_, f64>(2)?.to_bits(), bits(row.get(3)?), bits(row.get(4)?), row.get(5)?, row.get(6)?))
        })
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

fn field(report: &str, name: &str) -> u64 {
    let at = report.find(&format!("{name}=")).unwrap() + name.len() + 1;
    report[at..].split(' ').next().unwrap().parse().unwrap()
}

#[test]
fn optimizing_keeps_every_byte_and_makes_the_file_smaller() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.db");
    let mut conn = open_small(&path);
    wal(&conn);
    conn.execute_batch(SAMPLES).unwrap();
    let mut rng = StdRng::seed_from_u64(11);
    for _ in 0..20 {
        record(&mut conn, &mut rng, 500);
    }
    workload(&mut conn, 12, 20);
    let (before, before_t) = (samples(&conn), rows(&conn));
    drop(conn);
    let logical = logical_file(&path);

    let settings = bono_vfs::optimize::Settings::finished(None);
    let outcome = bono_vfs::optimize::optimize(path.to_str().unwrap(), &settings).unwrap();
    assert!(outcome.chunks > 8, "{outcome:?}");
    assert!(outcome.coded > outcome.chunks / 2, "{outcome:?}");
    assert_eq!(outcome.stepped_pages, 0);
    assert!(outcome.stored_after < outcome.stored_before * 3 / 4, "{outcome:?}");
    assert!(outcome.after <= outcome.before, "{outcome:?}");
    assert_eq!(std::fs::metadata(&path).unwrap().len(), outcome.after);
    assert_eq!(logical_file(&path), logical, "the database changed");

    let mut conn = open_small(&path);
    assert_eq!(samples(&conn), before);
    assert_eq!(rows(&conn), before_t);
    integrity(&conn);
    assert!(field(&stats(&conn), "page_coded_chunks") > 0);
    // A second pass finds nothing to do
    let again = bono_vfs::optimize::optimize(path.to_str().unwrap(), &settings).unwrap();
    assert_eq!(again.coded, 0, "{again:?}");
    // The file is written to as before
    record(&mut conn, &mut rng, 300);
    workload(&mut conn, 13, 5);
    integrity(&conn);
    assert_eq!(samples(&conn).len(), before.len() + 1800);
}

fn step_spec() -> bono_vfs::precision::Spec {
    bono_vfs::precision::Spec {
        columns: vec![("sample".into(), "speed".into(), 6), ("sample".into(), "load".into(), 1)],
        opponent_shift: 0,
    }
}

/// What `step_spec` makes of a row.
fn stepped(row: &Sample) -> Sample {
    let to = |value: Option<u64>, bits: i8| {
        value.map(|value| {
            let at = bono_vfs::precision::quantize(f64::from_bits(value), bits);
            if at == 0.0 { 0 } else { at.to_bits() }
        })
    };
    (row.0, row.1, row.2, to(row.3, 6), to(row.4, 1), row.5, row.6.clone())
}

#[test]
fn a_profile_moves_the_columns_it_names_to_their_steps_and_nothing_else() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.db");
    let mut conn = open_small(&path);
    wal(&conn);
    conn.execute_batch(SAMPLES).unwrap();
    let mut rng = StdRng::seed_from_u64(21);
    for _ in 0..20 {
        record(&mut conn, &mut rng, 500);
    }
    workload(&mut conn, 22, 10);
    let (before, before_t) = (samples(&conn), rows(&conn));
    drop(conn);

    let exact = bono_vfs::optimize::optimize(path.to_str().unwrap(), &bono_vfs::optimize::Settings::finished(None)).unwrap();
    let mut settings = bono_vfs::optimize::Settings::finished(Some(step_spec()));
    settings.redo = true;
    let outcome = bono_vfs::optimize::optimize(path.to_str().unwrap(), &settings).unwrap();
    assert_eq!(outcome.applied.len(), 2, "{outcome:?}");
    assert!(outcome.stepped_pages > 100, "{outcome:?}");
    assert!(outcome.stored_after < exact.stored_after * 3 / 4, "{exact:?}\n{outcome:?}");

    let conn = open_small(&path);
    integrity(&conn);
    let after = samples(&conn);
    assert_eq!(after.len(), before.len());
    let mut moved = 0;
    for (got, was) in after.iter().zip(&before) {
        assert_eq!(*got, stepped(was));
        moved += (got != was) as usize;
    }
    assert!(moved > before.len() / 2);
    // A table the profile doesn't name is as it was, to the bit
    assert_eq!(rows(&conn), before_t);
}

#[test]
fn optimizing_beside_a_recorder_loses_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("session.db");
    let mut conn = open_small(&path);
    wal(&conn);
    conn.execute_batch(SAMPLES).unwrap();
    // Checkpoints as often as a recorder's come, for the little this one writes
    conn.execute_batch("PRAGMA wal_autocheckpoint=60").unwrap();
    let mut rng = StdRng::seed_from_u64(31);
    record(&mut conn, &mut rng, 200);

    let mut settings = bono_vfs::optimize::Settings::recording(Some(step_spec()));
    settings.tail_chunks = 1;
    let background =
        bono_vfs::optimize::Background::start(path.to_str().unwrap(), settings, std::time::Duration::from_millis(20));
    let mut coded = 0;
    let mut wrote: Vec<Sample> = Vec::new();
    for round in 0..2000 {
        if round >= 60 && coded > 0 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(3));
        record(&mut conn, &mut rng, 150);
        if round % 7 == 3 {
            // Rows that were coded already are written again
            conn.execute("UPDATE sample SET load = load + 1.0 WHERE id % 50 = ?1", [round as i64 % 50]).unwrap();
        }
        if let Some(result) = background.take_last() {
            coded += result.unwrap().coded;
        }
        if round == 40 {
            wrote = samples(&conn);
        }
    }
    let last = samples(&conn);
    assert!(wrote.len() < last.len());
    drop(background);
    assert!(coded > 0, "no pass coded anything while the recorder ran");
    // What the recorder reads back is what it wrote, or that at its step
    for (got, was) in last.iter().zip(&samples(&conn)) {
        assert!(got == was || stepped(got) == *was, "{got:?} became {was:?}");
    }
    integrity(&conn);
    drop(conn);

    let outcome =
        bono_vfs::optimize::optimize(path.to_str().unwrap(), &bono_vfs::optimize::Settings::finished(Some(step_spec()))).unwrap();
    assert!(outcome.notes.is_empty(), "{outcome:?}");
    let conn = open_small(&path);
    integrity(&conn);
    let end = samples(&conn);
    assert_eq!(end.len(), last.len());
    for (got, was) in end.iter().zip(&last) {
        assert_eq!(*got, stepped(was));
    }
}
