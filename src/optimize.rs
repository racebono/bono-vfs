//! Re-encoding a container's chunks with the page codec.
//!
//! What SQLite writes goes into the container's log and is sealed into chunks with zstd, which
//! is quick and makes a recording a few times smaller. This is the slower step that brings it
//! down to its size budget: every chunk is coded again by [`crate::codec`], checked to decode to
//! the same blocks, and put in place of what was there. It can run on a file nobody has open,
//! or beside a recorder that is still writing to it.
//!
//! By default nothing in the database changes: the same bytes come back. With a [`Spec`], the
//! floating point columns it lists are stored to the nearest multiple of their step, and
//! nothing else is touched.

use std::ffi::CStr;
use std::fs::OpenOptions;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use libsqlite3_sys as ffi;
use rayon::prelude::*;

use crate::codec::{Hints, decode_chunk, encode_chunk};
use crate::container::Container;
use crate::container::format::base_codec;
use crate::error::{Error, Result};
use crate::precision::{Profile, Spec};
use crate::schema::{Db, Schema};
use crate::storage::{FileStorage, Storage};
use crate::vfs::{VFS_NAME, open_container, register};

/// What one pass does.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Columns to store to a step. `None` keeps every byte of the database as it is.
    pub spec: Option<Spec>,
    /// Chunks at the end of the file to leave alone: where a recorder is still appending.
    pub tail_chunks: u64,
    /// Move everything out of the log into chunks first. For a file that is done with.
    pub seal: bool,
    /// Give freed space back to the file system afterwards.
    pub compact: bool,
    /// When `compact` is false, compact anyway if newly coded chunks left at least this many
    /// dead bytes in the file (and dead bytes exceed live bytes). Zero disables it.
    pub compact_above: u64,
    /// Code chunks again that the page codec has already coded.
    pub redo: bool,
    /// Threads to code chunks on. Zero is one for each core.
    pub threads: usize,
}

impl Settings {
    /// For a file nobody is writing: everything is coded and the file made as small as it gets.
    pub fn finished(spec: Option<Spec>) -> Settings {
        Settings { spec, tail_chunks: 0, seal: true, compact: true, compact_above: 0, redo: false, threads: 0 }
    }

    /// For a file a recorder is writing: the chunks it is appending to and the log are left to
    /// it, two threads do the work, and free space is returned to the OS once enough piles up.
    pub fn recording(spec: Option<Spec>) -> Settings {
        Settings { spec, tail_chunks: 2, seal: false, compact: false, compact_above: 24 << 20, redo: false, threads: 2 }
    }
}

/// What a pass did.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    /// Bytes in the database as SQLite sees it.
    pub logical: u64,
    /// Bytes in the container file before and after. A file grows and shrinks a megabyte or
    /// so at a time.
    pub before: u64,
    pub after: u64,
    /// Bytes the chunks take in the file, before and after.
    pub stored_before: u64,
    pub stored_after: u64,
    /// Chunks the file has.
    pub chunks: u64,
    /// Chunks coded by this pass.
    pub coded: u64,
    /// Chunks the page codec had coded already.
    pub done_before: u64,
    /// Chunks that changed while they were being coded: the next pass takes them.
    pub raced: u64,
    /// Chunks left as they were because the page codec made them no smaller.
    pub no_gain: u64,
    /// Pages whose values were moved to their steps.
    pub stepped_pages: u64,
    /// Columns stored to a step: table, column, bits after the binary point.
    pub applied: Vec<(String, String, i8)>,
    /// Why some or all of the [`Spec`] wasn't applied. When it says the file is left for a
    /// later pass, no chunk was coded by this one.
    pub notes: Vec<String>,
}

fn run(db: &Db, sql: &str) -> Result<()> {
    db.query(sql, &[], |_| {})
}

/// The schema of the database in the container, and whether the file was left settled.
fn read_schema(db: &Db, container: &Container, st: &FileStorage) -> Result<Schema> {
    let mut mode = String::new();
    db.query("PRAGMA journal_mode", &[], |row| mode = row.text(0).unwrap_or_default())?;
    let wal = mode.eq_ignore_ascii_case("wal");
    if wal && container.ckpt(st)? & 1 == 1 {
        // A checkpoint that gets to the end of the log leaves the file whole, and says so. This
        // kind takes what it can without making a writer or a reader wait
        let _ = run(db, "PRAGMA wal_checkpoint(PASSIVE)");
    }
    run(db, "BEGIN")?;
    let schema = (|| {
        run(db, "SELECT count(*) FROM sqlite_master")?;
        if !wal {
            // Nothing is written to the file while this connection holds its read lock, and a
            // commit that was cut short has been rolled back by now
            container.settle(st)?;
        }
        // SAFETY: the connection is open and used by this thread alone
        unsafe { Schema::read(db.handle()) }
    })();
    let _ = run(db, "COMMIT");
    schema
}

/// What a pass does about a [`Spec`].
enum Steps {
    /// There is none, or nothing in this database is covered by it.
    None,
    /// These pages are rewritten, for as long as [`Container::ckpt`] stays what it was.
    Apply(Profile, u32),
    /// The file isn't in a state that tells which pages are whose: it is left for a later pass.
    NotNow,
}

/// The profile for the file as it is now.
fn make_profile(
    container: &Container,
    st: &FileStorage,
    schema: &Schema,
    spec: &Spec,
    block_size: usize,
    notes: &mut Vec<String>,
) -> Result<Steps> {
    let ckpt = container.ckpt(st)?;
    if ckpt & 1 == 1 {
        notes.push("the file is part way through a checkpoint: left for a later pass".into());
        return Ok(Steps::NotNow);
    }
    let mut header_buf = [MaybeUninit::uninit(); 100];
    let (header, _) = container.read(st, 0, &mut header_buf)?;
    let cookie = u32::from_be_bytes([header[40], header[41], header[42], header[43]]);
    if cookie != schema.cookie {
        notes.push("the schema is changing: left for a later pass".into());
        return Ok(Steps::NotNow);
    }
    let pages = container.size(st)? / block_size as u64;
    let profile = Profile::build(schema, spec, header, pages);
    notes.extend(profile.skipped.iter().cloned());
    if container.ckpt(st)? != ckpt {
        notes.push("the file changed while it was looked at: left for a later pass".into());
        return Ok(Steps::NotNow);
    }
    Ok(if profile.is_empty() { Steps::None } else { Steps::Apply(profile, ckpt) })
}

enum Done {
    Coded { stepped: u64 },
    Before,
    Raced,
    NoGain,
    Empty,
}

fn one_chunk(
    container: &Container,
    st: &FileStorage,
    chunk: u64,
    hints: &Hints,
    profile: Option<(&Profile, u32)>,
    redo: bool,
) -> Result<Done> {
    let Some(mut image) = container.chunk_image(st, chunk)? else { return Ok(Done::Empty) };
    let entry = image.entry;
    if !redo && entry.base_codec == base_codec::STRUCT && entry.over_len == 0 && entry.cut == 0 && image.hot == 0 {
        return Ok(Done::Before);
    }
    if profile.is_some_and(|(_, ckpt)| ckpt != image.ckpt) {
        return Ok(Done::Raced);
    }
    let (cb, bs) = (image.blocks.chunk_blocks(), image.blocks.block_size());
    let stepped = profile.map_or(0, |(profile, _)| profile.apply_chunk(&mut image.blocks));
    let coded = encode_chunk(&image.blocks, Some(hints), None)?;
    if decode_chunk(&coded, cb, bs)? != image.blocks {
        return Err(Error::corrupt(format!("chunk {chunk} doesn't decode to what was coded: it is left as it was")));
    }
    if stepped == 0 && entry.base_len > 0 && coded.len() as u64 >= entry.base_len as u64 + entry.over_len as u64 {
        return Ok(Done::NoGain);
    }
    // Pages that were changed may only replace the ones they were made from
    let guard = (stepped > 0).then(|| profile.map(|(_, ckpt)| ckpt)).flatten();
    if container.install_base(st, chunk, &image, guard, &coded, base_codec::STRUCT)? {
        Ok(Done::Coded { stepped })
    } else {
        Ok(Done::Raced)
    }
}

/// Runs one pass over the container at `path`, which other connections, in this process or
/// others, may have open and be writing to.
pub fn optimize(path: &str, settings: &Settings) -> Result<Outcome> {
    register(false)?;
    let db = Db::open(path, ffi::SQLITE_OPEN_READWRITE, Some(VFS_NAME))?;
    // SAFETY: the connection is open, and the name is copied before it is closed
    let full = unsafe {
        let name = ffi::sqlite3_db_filename(db.handle(), c"main".as_ptr());
        if name.is_null() {
            return Err(Error::NotAContainer);
        }
        CStr::from_ptr(name.cast()).to_string_lossy().into_owned()
    };
    let shared = open_container(&full).ok_or(Error::NotAContainer)?;
    let container = &shared.container;
    let st = FileStorage(OpenOptions::new().read(true).write(true).open(&full)?);

    let mut outcome = Outcome::default();
    let (Some(bs), Some(cb)) = (container.block_size(&st)?, container.chunk_blocks(&st)?) else {
        return Ok(outcome);
    };
    let schema = read_schema(&db, container, &st)?;
    // Closing may checkpoint: what follows looks at the file as that leaves it
    drop(db);
    if settings.seal {
        container.seal_all(&st)?;
    }
    outcome.before = st.size()?;
    outcome.logical = container.size(&st)?;
    let stored = |stats: crate::container::Stats| stats.zstd_bytes + stats.struct_bytes + stats.overlay_bytes;
    outcome.stored_before = stored(container.stats(&st)?);

    let steps = match &settings.spec {
        Some(spec) => make_profile(container, &st, &schema, spec, bs as usize, &mut outcome.notes)?,
        None => Steps::None,
    };
    let chunks = outcome.logical.div_ceil(bs as u64 * cb as u64);
    outcome.chunks = chunks;
    let mut upto = chunks.saturating_sub(settings.tail_chunks);
    let profile = match &steps {
        Steps::Apply(profile, ckpt) => {
            outcome.applied = profile.applied.clone();
            Some((profile, *ckpt))
        }
        Steps::None => None,
        // Coding the chunks as they are would leave them like that for good
        Steps::NotNow => {
            upto = 0;
            None
        }
    };
    let hints = schema.hints();

    let (coded, before, raced, no_gain, stepped) =
        (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    let work = || -> Result<()> {
        (0..upto).into_par_iter().try_for_each(|chunk| -> Result<()> {
            match one_chunk(container, &st, chunk, &hints, profile, settings.redo)? {
                Done::Coded { stepped: pages } => {
                    coded.fetch_add(1, Ordering::Relaxed);
                    stepped.fetch_add(pages, Ordering::Relaxed);
                }
                Done::Before => drop(before.fetch_add(1, Ordering::Relaxed)),
                Done::Raced => drop(raced.fetch_add(1, Ordering::Relaxed)),
                Done::NoGain => drop(no_gain.fetch_add(1, Ordering::Relaxed)),
                Done::Empty => {}
            }
            Ok(())
        })
    };
    let result = if settings.threads == 0 {
        work()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(settings.threads)
            .build()
            .map_err(|e| Error::Io(std::io::Error::other(e)))?;
        pool.install(work)
    };
    outcome.coded = coded.into_inner();
    outcome.done_before = before.into_inner();
    outcome.raced = raced.into_inner();
    outcome.no_gain = no_gain.into_inner();
    outcome.stepped_pages = stepped.into_inner();
    // What was installed stays, whatever stopped the rest
    if settings.compact {
        container.compact(&st)?;
    } else {
        container.sync(&st)?;
        if settings.compact_above > 0 && outcome.coded > 0 {
            let stats = container.stats(&st)?;
            let physical = st.size()?;
            // Live bytes: chunks + overlays + table blocks + active log (~256 KiB/segment)
            let live = stored(stats.clone()) + stats.table_bytes + stats.log_segments * (256 << 10);
            let dead = physical.saturating_sub(live);
            if dead >= settings.compact_above && dead > live {
                container.compact(&st)?;
            }
        }
    }
    result?;
    outcome.after = st.size()?;
    outcome.stored_after = stored(container.stats(&st)?);
    Ok(outcome)
}

/// A thread that runs [`optimize`] on a file every so often until it is dropped.
pub struct Background {
    stop: Arc<AtomicBool>,
    last: Arc<Mutex<Option<Result<Outcome>>>>,
    thread: Option<JoinHandle<()>>,
}

impl Background {
    /// Starts passes over `path`, `every` apart. The file has to exist.
    pub fn start(path: &str, settings: Settings, every: Duration) -> Background {
        let stop = Arc::new(AtomicBool::new(false));
        let last = Arc::new(Mutex::new(None));
        let (path, stopped, slot) = (path.to_owned(), stop.clone(), last.clone());
        let thread = std::thread::spawn(move || {
            while !stopped.load(Ordering::Relaxed) {
                let result = optimize(&path, &settings);
                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                let mut waited = Duration::ZERO;
                while waited < every && !stopped.load(Ordering::Relaxed) {
                    let step = Duration::from_millis(50).min(every - waited);
                    std::thread::sleep(step);
                    waited += step;
                }
            }
        });
        Background { stop, last, thread: Some(thread) }
    }

    /// What the latest pass did, once one has finished.
    pub fn take_last(&self) -> Option<Result<Outcome>> {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
