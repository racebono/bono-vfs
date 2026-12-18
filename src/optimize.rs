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
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use libsqlite3_sys as ffi;
use rayon::prelude::*;

use crate::codec::{Hints, decode_chunk, encode_chunk};
use crate::container::{Container, Options};
use crate::container::format::base_codec;
use crate::error::{Error, Result};
use crate::oslock::OsLock;
use crate::precision::{Profile, Spec};
use crate::schema::{Db, Schema};
use crate::storage::Storage;
use crate::vfs::{VFS_NAME, open_container, open_storage, register};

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
    /// True if the pass stopped early because its cooperative stop flag was set.
    pub cancelled: bool,
}

fn run(db: &Db, sql: &str) -> Result<()> {
    db.query(sql, &[], |_| {})
}

/// The schema of the database in the container, and whether the file was left settled.
fn read_schema(db: &Db, container: &Container, st: &dyn Storage, seal: bool) -> Result<Schema> {
    let mut mode = String::new();
    db.query("PRAGMA journal_mode", &[], |row| mode = row.text(0).unwrap_or_default())?;
    let wal = mode.eq_ignore_ascii_case("wal");
    if wal {
        if seal {
            let before_seq = container.next_seq(st)?;
            let mut ckpt = None;
            db.query("PRAGMA wal_checkpoint(TRUNCATE)", &[], |row| {
                ckpt = Some((row.int(0), row.int(1), row.int(2)));
            })?;
            match ckpt {
                Some((0, log, checkpointed)) if log >= 0 && log == checkpointed => {
                    // On TRUNCATE, SQLite resets mxFrame to 0 and reports (0, 0, 0) even when
                    // frames were checkpointed (and io_truncate has already settled `ckpt` to
                    // even). Only if `ckpt` is still odd (e.g., an empty WAL skipped xTruncate,
                    // or a concurrent writer dirtied the container) do we attempt to settle — and
                    // only if no writer appended since `before_seq`.
                    if container.ckpt(st)? & 1 == 1
                        && !container.settle_if_unchanged(st, before_seq)?
                    {
                        return Err(Error::Busy);
                    }
                }
                _ => return Err(Error::Busy),
            }
        } else if container.ckpt(st)? & 1 == 1 {
            // A checkpoint that gets to the end of the log leaves the file whole, and says so. This
            // kind takes what it can without making a writer or a reader wait
            let _ = run(db, "PRAGMA wal_checkpoint(PASSIVE)");
        }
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
    st: &dyn Storage,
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
    st: &dyn Storage,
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

/// Chunk-level progress reported by [`optimize_with_progress`].
#[derive(Default, Debug)]
pub struct Progress {
    done: AtomicU64,
    total: AtomicU64,
}

impl Progress {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn done(&self) -> u64 {
        self.done.load(Ordering::Relaxed)
    }

    pub fn total(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }
}

/// Runs one pass over the container at `path`, which other connections, in this process or
/// others, may have open and be writing to.
pub fn optimize(path: &str, settings: &Settings) -> Result<Outcome> {
    optimize_with_progress(path, settings, &AtomicBool::new(false), None)
}

/// Runs one pass over the container at `path`, stopping early between chunks and before
/// compaction once `stop` is set. Any chunks already installed are synced before returning.
pub fn optimize_cancellable(path: &str, settings: &Settings, stop: &AtomicBool) -> Result<Outcome> {
    optimize_with_progress(path, settings, stop, None)
}

/// Runs one pass over the container at `path`, stopping early once `stop` is set and reporting
/// chunk counts into `progress` when provided.
pub fn optimize_with_progress(
    path: &str,
    settings: &Settings,
    stop: &AtomicBool,
    progress: Option<&Progress>,
) -> Result<Outcome> {
    optimize_with_pool(path, settings, stop, None, progress)
}

fn optimize_with_pool(
    path: &str,
    settings: &Settings,
    stop: &AtomicBool,
    pool: Option<&rayon::ThreadPool>,
    progress: Option<&Progress>,
) -> Result<Outcome> {
    if let Some(p) = progress {
        p.done.store(0, Ordering::Relaxed);
        p.total.store(0, Ordering::Relaxed);
    }
    if stop.load(Ordering::Relaxed) {
        return Ok(Outcome { cancelled: true, ..Outcome::default() });
    }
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
    // Keep `_shared` alive past `st` (dropped in reverse order) so `REGISTRY` retains `Shared`
    // and its cached Unix `storage_fd` for any in-process connection opened during this pass.
    let Some(_shared) = open_container(&full) else {
        return Err(Error::NotAContainer);
    };
    let st = open_storage(&_shared)?;
    if Container::is_plain_sqlite(&st)? {
        return Err(Error::NotAContainer);
    }
    // Own standalone Container + OsLock so compact() does not take the VFS REGISTRY Container's
    // state write lock and stall in-process SQLite readers.
    let container = Container::open(&st, Box::new(OsLock::new(&full)), Options::default())?;

    let mut outcome = Outcome::default();
    let schema = read_schema(&db, &container, &st, settings.seal)?;
    // Closing may checkpoint: what follows looks at the file as that leaves it
    drop(db);
    let (Some(bs), Some(cb)) = (container.block_size(&st)?, container.chunk_blocks(&st)?) else {
        return Ok(outcome);
    };
    if settings.seal {
        container.seal_all(&st)?;
    }
    outcome.before = st.size()?;
    outcome.logical = container.size(&st)?;
    let stored = |stats: crate::container::Stats| stats.zstd_bytes + stats.struct_bytes + stats.overlay_bytes;
    outcome.stored_before = stored(container.stats(&st)?);

    let steps = match &settings.spec {
        Some(spec) => make_profile(&container, &st, &schema, spec, bs as usize, &mut outcome.notes)?,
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
    if let Some(p) = progress {
        p.total.store(upto, Ordering::Relaxed);
        p.done.store(0, Ordering::Relaxed);
    }

    let (coded, before, raced, no_gain, stepped, cancelled) = (
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicBool::new(false),
    );
    let work = || -> Result<()> {
        (0..upto).into_par_iter().try_for_each(|chunk| -> Result<()> {
            if stop.load(Ordering::Relaxed) {
                cancelled.store(true, Ordering::Relaxed);
                return Ok(());
            }
            match one_chunk(&container, &st, chunk, &hints, profile, settings.redo)? {
                Done::Coded { stepped: pages } => {
                    coded.fetch_add(1, Ordering::Relaxed);
                    stepped.fetch_add(pages, Ordering::Relaxed);
                }
                Done::Before => drop(before.fetch_add(1, Ordering::Relaxed)),
                Done::Raced => drop(raced.fetch_add(1, Ordering::Relaxed)),
                Done::NoGain => drop(no_gain.fetch_add(1, Ordering::Relaxed)),
                Done::Empty => {}
            }
            if let Some(p) = progress {
                p.done.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })
    };
    let result = if let Some(pool) = pool {
        pool.install(work)
    } else if settings.threads == 0 {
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
    outcome.cancelled = cancelled.into_inner() || stop.load(Ordering::Relaxed);
    // What was installed stays, whatever stopped the rest
    if outcome.cancelled {
        container.sync(&st)?;
    } else if settings.compact {
        container.compact(&st)?;
    } else {
        container.sync(&st)?;
        if settings.compact_above > 0 && outcome.coded > 0 {
            let stats = container.stats(&st)?;
            let physical = st.size()?;
            // Live bytes: chunks + overlays + table blocks + active log (~256 KiB/segment)
            let live = stored(stats.clone()) + stats.table_bytes + stats.log_segments * (256 << 10);
            let dead = physical.saturating_sub(live);
            if stop.load(Ordering::Relaxed) {
                outcome.cancelled = true;
            } else if dead >= settings.compact_above && dead > live {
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
    wake: Arc<(Mutex<bool>, Condvar)>,
    last: Arc<Mutex<Option<Result<Outcome>>>>,
    thread: Option<JoinHandle<()>>,
}

impl Background {
    /// Starts passes over `path`, `every` apart. The file has to exist.
    pub fn start(path: &str, settings: Settings, every: Duration) -> Background {
        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));
        let last = Arc::new(Mutex::new(None));
        let (path, stopped, sleeper, slot) = (path.to_owned(), stop.clone(), wake.clone(), last.clone());
        let thread = std::thread::spawn(move || {
            let pool = if settings.threads > 0 {
                rayon::ThreadPoolBuilder::new().num_threads(settings.threads).build().ok()
            } else {
                None
            };
            while !stopped.load(Ordering::Relaxed) {
                let result = optimize_with_pool(&path, &settings, &stopped, pool.as_ref(), None);
                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                let (lock, cv) = &*sleeper;
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let _ = cv.wait_timeout_while(guard, every, |done| !*done);
            }
        });
        Background { stop, wake, last, thread: Some(thread) }
    }

    /// What the latest pass did, once one has finished.
    pub fn take_last(&self) -> Option<Result<Outcome>> {
        self.last.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let (lock, cv) = &*self.wake;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
