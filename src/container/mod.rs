//! The compressed file a database is stored in.
//!
//! SQLite sees a plain file of fixed-size blocks (its pages). On disk, blocks live in one of
//! three places, looked up in this order:
//!
//! 1. **The log**: every block written is appended to it at once, lightly compressed, so a
//!    write costs about as much as it would on a plain file.
//! 2. **A chunk's overlay**: a few blocks rewritten after the chunk's base was made.
//! 3. **A chunk's base**: all blocks of a run of `chunk_blocks`, compressed together. This is
//!    where the size is won: the log is kept short by moving blocks out of it into bases
//!    ("sealing"), and bases can be redone later with a slower, stronger codec.
//!
//! Nothing that is still referenced is ever overwritten. The log is the order of events: block
//! writes, new chunk entries and size changes are all records in it, and the state after a
//! power loss is the last superblock that reached the disk plus the log records after it that
//! did. Space is reused only after a sync has made the records that freed it durable.
//!
//! Any number of handles, in any number of processes, read while one writes. The writer
//! appends, then rewrites the publish header; readers notice the header changed and read the
//! new records. See [`Publish::epoch`] for how a reader avoids space that was reused under it.

mod alloc;
pub mod cache;
pub mod format;

use crate::error::{Error, Result};
use crate::storage::{ProcessLock, Storage};
use alloc::Allocator;
use cache::{Blocks, Cache};
use format::*;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

/// A writer that takes a container over from another numbers its records at least this far
/// above the last one it found: see [`State::start_run`].
const SEQ_JUMP: u64 = 1 << 32;

/// How a container is laid out and maintained. The layout part only matters when it's created.
#[derive(Clone, Debug)]
pub struct Options {
    /// Block size for a container whose first write doesn't say (SQLite's page size otherwise).
    pub block_size: u32,
    /// Logical bytes in a chunk.
    pub chunk_bytes: u32,
    /// Bytes in a log segment.
    pub seg_size: u32,
    /// Bytes the log may hold before its oldest blocks are sealed into chunks.
    pub log_budget: u64,
    /// zstd level for blocks in the log.
    pub hot_level: i32,
    /// zstd level for chunks sealed out of the log.
    pub seal_level: i32,
    /// Decoded extents kept in memory.
    pub cache_extents: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            block_size: 4096,
            chunk_bytes: 8 << 20,
            seg_size: 256 << 10,
            log_budget: 8 << 20,
            hot_level: 1,
            seal_level: 3,
            cache_extents: 8,
        }
    }
}

/// Hashes block numbers, which are already well spread once multiplied.
#[derive(Default)]
struct BlockHasher(u64);

impl Hasher for BlockHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ *byte as u64).wrapping_mul(0x100_0000_01B3);
        }
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = n.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
}

type BlockMap<V> = HashMap<u64, V, BuildHasherDefault<BlockHasher>>;

/// A block's newest version, in the log.
#[derive(Clone, Copy, Debug)]
struct HotRec {
    /// Where the payload is in the file.
    off: u64,
    len: u32,
    crc: u32,
    codec: u8,
    /// Which segment it's in, counting from the log's first ever.
    seg_no: u64,
    seq: u64,
}

struct Segment {
    off: u64,
    first_seq: u64,
    /// Blocks whose newest version is in this segment.
    live: u32,
    /// Every block that had its newest version here at some point.
    blocks: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    /// The physical file holds no container yet: the logical file is empty.
    Empty,
    Ready,
}

struct State {
    phase: Phase,
    /// The superblock as last read or written.
    sb: Superblock,
    table: Vec<ChunkEntry>,
    /// Table blocks whose entries differ from the copy on disk.
    table_dirty: Vec<bool>,
    hot: BlockMap<HotRec>,
    /// The log's segments, oldest first. The last is the one being written.
    segs: VecDeque<Segment>,
    first_seg_no: u64,
    /// Where the next record goes in the last segment.
    tail_pos: u32,
    next_seq: u64,
    logical_size: u64,
    epoch: u64,
    /// See [`Publish::ckpt`].
    ckpt: u32,
    /// The publish header this state matches.
    change: u64,
    /// Set when the publish header was found to describe a log longer than the one on disk (a
    /// power loss): the header with this change counter is ignored until a writer replaces it.
    stale_change: Option<u64>,
    /// Set when the publish header was unreadable when the container was loaded.
    no_header: bool,

    // Only kept by the process that is writing
    alloc: Option<Allocator>,
    /// Freed, but possibly still referenced by what's durable or by a reader: reusable after
    /// the next sync.
    pending_free: Vec<(u64, u64)>,
    /// The head or the size differs from the superblock on disk.
    sb_dirty: bool,
    /// The next record appended starts a new run of sequence numbers. See [`SEQ_JUMP`].
    jump_pending: bool,
}

/// Where a block is.
#[derive(Clone, Copy)]
enum Loc {
    Zero,
    Hot(HotRec),
    Chunk(ChunkEntry),
}

/// A container, shared by every handle this process has on the file.
pub struct Container {
    opts: Options,
    lock: Box<dyn ProcessLock>,
    /// Held by the thread that is changing the container, around `lock`.
    writer: Mutex<()>,
    state: RwLock<State>,
    cache: Mutex<Cache>,
    hot_zstd: Mutex<zstd::bulk::Compressor<'static>>,
}

/// What a container holds, for reports and tests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub block_size: u32,
    pub chunk_blocks: u32,
    pub logical_size: u64,
    /// Bytes the file needs to have. Zero when this process hasn't written to it.
    pub physical_end: u64,
    pub free_bytes: u64,
    pub pending_free_bytes: u64,
    pub log_segments: u64,
    pub hot_blocks: u64,
    pub chunks: u64,
    pub zstd_chunks: u64,
    pub zstd_bytes: u64,
    pub struct_chunks: u64,
    pub struct_bytes: u64,
    pub overlay_bytes: u64,
    pub table_bytes: u64,
    pub next_seq: u64,
    pub epoch: u64,
    pub ckpt: u32,
}

/// A chunk's blocks as they are now, for re-encoding its base.
pub struct ChunkImage {
    pub blocks: Blocks,
    /// The entry the blocks were read under: the new base can only replace this one.
    pub entry: ChunkEntry,
    /// Every block version up to here is in `blocks`.
    pub covers: u64,
    /// [`Publish::ckpt`] when the blocks were read.
    pub ckpt: u32,
    /// How many of the blocks came from the log rather than from the entry.
    pub hot: usize,
}

fn poisoned<T>(_: T) -> Error {
    Error::corrupt("an earlier operation on this container panicked")
}

fn too_large() -> Error {
    Error::Io(std::io::Error::other(
        "the file would be larger than a container can hold",
    ))
}

impl Container {
    /// Opens the container in `st`, which may be empty: it's then created by the first write.
    pub fn open(st: &dyn Storage, lock: Box<dyn ProcessLock>, opts: Options) -> Result<Self> {
        assert!(opts.log_budget >= 2 * opts.seg_size as u64);
        let state = State::load(st)?;
        Ok(Container {
            cache: Mutex::new(Cache::new(opts.cache_extents)),
            hot_zstd: Mutex::new(zstd::bulk::Compressor::new(opts.hot_level)?),
            opts,
            lock,
            writer: Mutex::new(()),
            state: RwLock::new(state),
        })
    }

    /// True if `st` holds a plain SQLite database rather than a container.
    pub fn is_plain_sqlite(st: &dyn Storage) -> Result<bool> {
        let mut magic = [0u8; 16];
        Ok(st.read_at(0, &mut magic)? && &magic == SQLITE_MAGIC)
    }

    /// This container's superblock UUID once created, or `None` while empty.
    pub fn uuid(&self) -> Result<Option<[u8; 16]>> {
        let state = self.read_state()?;
        Ok((state.phase == Phase::Ready).then_some(state.sb.uuid))
    }

    /// The newest valid superblock UUID currently stored in `st`, or `None` if empty/unfinished.
    pub fn disk_uuid(st: &dyn Storage) -> Result<Option<[u8; 16]>> {
        if st.size()? == 0 {
            return Ok(None);
        }
        let mut slots = [vec![0u8; SB_SIZE], vec![0u8; SB_SIZE]];
        st.read_at(0, &mut slots[0])?;
        st.read_at(SB_SIZE as u64, &mut slots[1])?;
        let a = Superblock::decode(&slots[0])?;
        let b = Superblock::decode(&slots[1])?;
        let sb = match (a, b) {
            (Some(a), Some(b)) => Some(if a.generation > b.generation { a } else { b }),
            (a, b) => a.or(b),
        };
        Ok(sb.map(|sb| sb.uuid))
    }

    fn read_state(&self) -> Result<RwLockReadGuard<'_, State>> {
        self.state.read().map_err(poisoned)
    }

    fn write_state(&self) -> Result<RwLockWriteGuard<'_, State>> {
        self.state.write().map_err(poisoned)
    }

    /// The state, brought up to date with what the writer has published.
    fn current(&self, st: &dyn Storage) -> Result<RwLockReadGuard<'_, State>> {
        loop {
            let mut publish = read_publish(st)?;
            if publish.is_none() {
                let state = self.read_state()?;
                if state.phase == Phase::Ready && !state.no_header {
                    // A header was there before: this read caught it half written
                    drop(state);
                    publish = read_publish_settled(st)?;
                }
            }
            {
                let state = self.read_state()?;
                if state.is_current(publish.as_ref()) {
                    return Ok(state);
                }
            }
            let mut state = self.write_state()?;
            if !state.is_current(publish.as_ref()) {
                state.refresh(st, publish.as_ref())?;
            }
        }
    }

    /// The size of the file SQLite sees.
    pub fn size(&self, st: &dyn Storage) -> Result<u64> {
        Ok(self.current(st)?.logical_size)
    }

    /// The block size, once the container exists.
    pub fn block_size(&self, st: &dyn Storage) -> Result<Option<u32>> {
        let state = self.current(st)?;
        Ok((state.phase == Phase::Ready).then_some(state.sb.block_size))
    }

    /// Blocks in a chunk, once the container exists.
    pub fn chunk_blocks(&self, st: &dyn Storage) -> Result<Option<u32>> {
        let state = self.current(st)?;
        Ok((state.phase == Phase::Ready).then_some(state.sb.chunk_blocks))
    }

    /// [`Publish::ckpt`] as of now.
    pub fn ckpt(&self, st: &dyn Storage) -> Result<u32> {
        Ok(self.current(st)?.view_ckpt())
    }

    /// The log sequence counter as of now.
    pub fn next_seq(&self, st: &dyn Storage) -> Result<u64> {
        Ok(self.current(st)?.next_seq)
    }

    /// Fills `buf` from `off` of the logical file and returns it as initialized bytes, along with
    /// `true` if the whole buffer lay within the file or `false` (with the rest zeroed) if the
    /// file ended first.
    pub fn read<'a>(
        &self,
        st: &dyn Storage,
        off: u64,
        buf: &'a mut [MaybeUninit<u8>],
    ) -> Result<(&'a mut [u8], bool)> {
        let mut block: Vec<MaybeUninit<u8>> = Vec::new();
        'retry: loop {
            let (epoch, logical, bs, cb, plan) = {
                let state = self.current(st)?;
                if state.phase == Phase::Empty {
                    let empty = buf.is_empty();
                    buf.fill(MaybeUninit::new(0));
                    // SAFETY: `buf.fill` initialized every byte.
                    let init = unsafe { buf.assume_init_mut() };
                    return Ok((init, empty));
                }
                let bs = state.sb.block_size as u64;
                let end = off.saturating_add(buf.len() as u64).min(state.logical_size);
                let plan: Vec<(u64, Loc)> = if off >= end {
                    Vec::new()
                } else {
                    (off / bs..=(end - 1) / bs)
                        .map(|b| (b, state.locate(b)))
                        .collect()
                };
                (
                    state.epoch,
                    state.logical_size,
                    bs,
                    state.sb.chunk_blocks as u64,
                    plan,
                )
            };
            let end = off.saturating_add(buf.len() as u64).min(logical);
            let filled = end.saturating_sub(off) as usize;
            let mut did_io = false;
            let mut cursor = 0usize;
            for (number, loc) in &plan {
                // The part of this block that the caller asked for
                let block_start = number * bs;
                let start = block_start.max(off);
                let stop = (block_start + bs).min(end);
                if start >= stop {
                    continue;
                }
                let dst_start = (start - off) as usize;
                let dst_stop = (stop - off) as usize;
                assert_eq!(dst_start, cursor);
                let dst = &mut buf[dst_start..dst_stop];
                let res = if dst.len() == bs as usize {
                    // Whole aligned block: write straight into `buf` without an intermediate copy.
                    self.fetch(
                        st,
                        loc,
                        (*number % cb) as usize,
                        bs as usize,
                        cb as usize,
                        dst,
                        &mut did_io,
                    )
                    .map(|_| ())
                } else {
                    block.resize(bs as usize, MaybeUninit::uninit());
                    self.fetch(
                        st,
                        loc,
                        (*number % cb) as usize,
                        bs as usize,
                        cb as usize,
                        &mut block,
                        &mut did_io,
                    )
                    .map(|got| {
                        let src_start = (start - block_start) as usize;
                        let src_stop = (stop - block_start) as usize;
                        dst.write_copy_of_slice(&got[src_start..src_stop]);
                    })
                };
                match res {
                    Ok(()) => cursor = dst_stop,
                    // What was read may have been reused for something else meanwhile
                    Err(Error::Corrupt(_)) if self.epoch_moved(st, epoch)? => continue 'retry,
                    Err(e) => return Err(e),
                }
            }
            if did_io && self.epoch_moved(st, epoch)? {
                continue 'retry;
            }
            assert_eq!(cursor, filled);
            if filled < buf.len() {
                buf[filled..].fill(MaybeUninit::new(0));
            }
            // SAFETY: `0..filled` was written contiguously (`cursor == filled`) by `fetch` /
            // `write_copy_of_slice`, and `filled..buf.len()` was zero-filled above.
            let init = unsafe { buf.assume_init_mut() };
            let full = off
                .checked_add(init.len() as u64)
                .is_some_and(|stop| stop <= logical);
            return Ok((init, full));
        }
    }

    /// True if space may have been reused since a state with `epoch` was looked at.
    fn epoch_moved(&self, st: &dyn Storage, epoch: u64) -> Result<bool> {
        match read_publish_settled(st)? {
            Some(publish) => Ok(publish.epoch != epoch),
            None => Ok(!self.read_state()?.no_header),
        }
    }

    /// Reads one block into `out` and returns it as initialized bytes.
    #[allow(clippy::too_many_arguments)]
    fn fetch<'a>(
        &self,
        st: &dyn Storage,
        loc: &Loc,
        index: usize,
        bs: usize,
        cb: usize,
        out: &'a mut [MaybeUninit<u8>],
        did_io: &mut bool,
    ) -> Result<&'a mut [u8]> {
        match loc {
            Loc::Zero => {
                out.fill(MaybeUninit::new(0));
                // SAFETY: `out.fill` initialized every byte.
                Ok(unsafe { out.assume_init_mut() })
            }
            Loc::Hot(rec) => {
                *did_io = true;
                read_hot(st, rec, out)
            }
            Loc::Chunk(entry) => {
                if entry.over_len > 0 {
                    let key = (entry.over_off, entry.over_len, entry.over_crc);
                    let overlay = self.extent(st, key, base_codec::ZSTD, bs, cb, did_io)?;
                    if let Some(block) = overlay.get(index) {
                        return Ok(out.write_copy_of_slice(block));
                    }
                }
                if entry.base_len > 0 {
                    let key = (entry.base_off, entry.base_len, entry.base_crc);
                    let base = self.extent(st, key, entry.base_codec, bs, cb, did_io)?;
                    if let Some(block) = base.get(index) {
                        return Ok(out.write_copy_of_slice(block));
                    }
                }
                out.fill(MaybeUninit::new(0));
                // SAFETY: `out.fill` initialized every byte.
                Ok(unsafe { out.assume_init_mut() })
            }
        }
    }

    /// An extent's blocks, decoded, from the cache when they're there.
    fn extent(
        &self,
        st: &dyn Storage,
        key: cache::Key,
        codec: u8,
        bs: usize,
        cb: usize,
        did_io: &mut bool,
    ) -> Result<Arc<Blocks>> {
        if let Some(blocks) = self.cache.lock().map_err(poisoned)?.get(key) {
            return Ok(blocks);
        }
        *did_io = true;
        let (off, len, sum) = key;
        let mut raw = vec![0u8; len as usize];
        if !st.read_at(off, &mut raw)? || crc(&[&raw]) != sum {
            return Err(Error::corrupt(format!(
                "chunk extent at {off} fails its checksum"
            )));
        }
        let blocks = Arc::new(decode_extent(&raw, codec, bs, cb)?);
        self.cache
            .lock()
            .map_err(poisoned)?
            .put(key, blocks.clone());
        Ok(blocks)
    }

    /// Takes both writer locks.
    fn begin_write(&self) -> Result<WriteGuard<'_>> {
        let guard = self.writer.lock().map_err(poisoned)?;
        self.lock.lock()?;
        Ok(WriteGuard {
            _guard: guard,
            lock: &*self.lock,
        })
    }

    /// Makes `state` the one true state of the file, ready to be changed. Returns false if
    /// the container doesn't exist yet.
    fn prepare_write(&self, st: &dyn Storage, state: &mut State) -> Result<bool> {
        let publish = read_publish_settled(st)?;
        if state.alloc.is_some() && publish.is_some_and(|p| p.change == state.change) {
            // Nobody else wrote since this process last did
            return Ok(true);
        }
        *state = State::load(st)?;
        if state.phase == Phase::Empty {
            return Ok(false);
        }
        state.start_tracking();
        let described = publish.is_some_and(|p| {
            p.next_seq == state.next_seq
                && p.tail_seg == state.tail_seg()
                && p.tail_pos == state.tail_pos
        });
        if !described || state.stale_change.is_some() || state.no_header {
            // The header doesn't describe the log that's there: the last writer died, maybe
            // with the power. Replace it, with an epoch no reader has seen
            state.epoch = publish.map_or(0, |p| p.epoch).max(state.epoch) + 1;
            state.change = publish.map_or_else(clock_nanos, |p| p.change);
            state.ckpt = publish.map_or(0, |p| p.ckpt) | 1;
            state.stale_change = None;
            state.no_header = false;
            state.publish(st)?;
        }
        state.jump_pending = true;
        Ok(true)
    }

    /// Writes `data` at `off` of the logical file.
    pub fn write(&self, st: &dyn Storage, off: u64, data: &[u8]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        if !self.prepare_write(st, &mut state)? {
            let block_size = if off == 0 {
                sqlite_page_size(data)
            } else {
                None
            };
            state.create(st, &self.opts, block_size.unwrap_or(self.opts.block_size))?;
        }
        let bs = state.sb.block_size as u64;
        let cb = state.sb.chunk_blocks as usize;
        let end = off + data.len() as u64;
        if end > state.max_size() {
            return Err(too_large());
        }
        state.ckpt |= 1;
        let size_after = state.logical_size.max(end);
        let mut block: Vec<MaybeUninit<u8>> = Vec::new();
        for number in off / bs..=(end - 1) / bs {
            let start = (number * bs).max(off);
            let stop = ((number + 1) * bs).min(end);
            let part = &data[(start - off) as usize..(stop - off) as usize];
            if part.len() == bs as usize {
                self.append_page(st, &mut state, number, part)?;
                continue;
            }
            // Part of a block: the rest of it stays as it was
            block.resize(bs as usize, MaybeUninit::uninit());
            let loc = if number * bs < state.logical_size {
                state.locate(number)
            } else {
                Loc::Zero
            };
            let got = self.fetch(
                st,
                &loc,
                (number % cb as u64) as usize,
                bs as usize,
                cb,
                &mut block,
                &mut false,
            )?;
            got[(start - number * bs) as usize..(stop - number * bs) as usize]
                .copy_from_slice(part);
            self.append_page(st, &mut state, number, got)?;
        }
        if state.logical_size != size_after {
            // A block record makes the file end where the block does: say where it really ends
            state.append(st, RecKind::Size, 0, size_after, &[])?;
        }
        self.maintain(st, &mut state)?;
        state.publish(st)
    }

    /// Appends a block's new contents to the log.
    fn append_page(
        &self,
        st: &dyn Storage,
        state: &mut State,
        block: u64,
        data: &[u8],
    ) -> Result<()> {
        if data.iter().all(|byte| *byte == 0) {
            return state.append(st, RecKind::Page, page_codec::ZERO, block, &[]);
        }
        let packed = self.hot_zstd.lock().map_err(poisoned)?.compress(data)?;
        if packed.len() < data.len() {
            state.append(st, RecKind::Page, page_codec::ZSTD, block, &packed)
        } else {
            state.append(st, RecKind::Page, page_codec::RAW, block, data)
        }
    }

    /// Seals the log's oldest blocks into chunks until the log fits its budget.
    fn maintain(&self, st: &dyn Storage, state: &mut State) -> Result<()> {
        let seg_size = state.sb.seg_size as u64;
        loop {
            let log_bytes = (state.segs.len() as u64 - 1) * seg_size + state.tail_pos as u64;
            if log_bytes <= self.opts.log_budget {
                break;
            }
            let no = state.first_seg_no;
            let live = state.segs[0]
                .blocks
                .iter()
                .copied()
                .find(|b| state.hot.get(b).is_some_and(|rec| rec.seg_no == no));
            let Some(block) = live else {
                return Err(Error::corrupt(
                    "a log segment counts live blocks it doesn't have",
                ));
            };
            self.seal(st, state, block / state.sb.chunk_blocks as u64)?;
        }
        // Without a sync, nothing freed can be reused and the file only grows: sync here when
        // SQLite doesn't ask for it often enough
        let pending: u64 = state.pending_free.iter().map(|(_, len)| len).sum();
        let end = state.alloc.as_ref().map_or(0, |alloc| alloc.end());
        if pending > (4 * self.opts.log_budget).max(end / 4) {
            self.sync_locked(st, state)?;
        }
        Ok(())
    }

    /// Moves every version of `chunk`'s blocks that is in the log into its entry.
    fn seal(&self, st: &dyn Storage, state: &mut State, chunk: u64) -> Result<()> {
        let bs = state.sb.block_size as usize;
        let cb = state.sb.chunk_blocks as usize;
        let entry = state.entry(chunk);
        let hot: Vec<(usize, HotRec)> = (0..cb)
            .filter_map(|i| Some((i, *state.hot.get(&(chunk * cb as u64 + i as u64))?)))
            .collect();
        if hot.is_empty() {
            return Ok(());
        }
        // What the entry holds past its cut is gone
        let kept = if entry.cut == 0 {
            cb
        } else {
            entry.cut as usize
        };
        let mut ignore = false;
        let mut overlay = Blocks::new(cb, bs);
        if entry.over_len > 0 {
            let key = (entry.over_off, entry.over_len, entry.over_crc);
            for (i, block) in self
                .extent(st, key, base_codec::ZSTD, bs, cb, &mut ignore)?
                .iter()
            {
                if i < kept {
                    overlay.set(i, block);
                }
            }
        }
        let mut block = Box::new_uninit_slice(bs);
        for (i, rec) in &hot {
            let got = read_hot(st, rec, &mut block)?;
            overlay.set(*i, got);
        }
        // A base that took real work to make is kept, with the rewritten blocks beside it,
        // until those are too many
        let keep_base =
            entry.base_codec == base_codec::STRUCT && entry.cut == 0 && overlay.count() * 4 <= cb;
        let mut new = ChunkEntry {
            covers: state.next_seq - 1,
            ..ChunkEntry::default()
        };
        if keep_base {
            let bytes = encode_blocks(&overlay, self.opts.seal_level)?;
            new.base_off = entry.base_off;
            new.base_len = entry.base_len;
            new.base_crc = entry.base_crc;
            new.base_codec = entry.base_codec;
            new.over_off = state.alloc_mut().alloc(bytes.len() as u64);
            new.over_len = bytes.len() as u32;
            new.over_crc = crc(&[&bytes]);
            st.write_at(new.over_off, &bytes)?;
        } else {
            let mut all = Blocks::new(cb, bs);
            if entry.base_len > 0 {
                let key = (entry.base_off, entry.base_len, entry.base_crc);
                for (i, block) in self
                    .extent(st, key, entry.base_codec, bs, cb, &mut ignore)?
                    .iter()
                {
                    if i < kept {
                        all.set(i, block);
                    }
                }
            }
            for (i, block) in overlay.iter() {
                all.set(i, block);
            }
            let bytes = encode_blocks(&all, self.opts.seal_level)?;
            new.base_off = state.alloc_mut().alloc(bytes.len() as u64);
            new.base_len = bytes.len() as u32;
            new.base_crc = crc(&[&bytes]);
            new.base_codec = base_codec::ZSTD;
            st.write_at(new.base_off, &bytes)?;
        }
        state.append(st, RecKind::Seal, 0, chunk, &new.encode())
    }

    /// Returns once everything written so far would survive a power loss.
    pub fn sync(&self, st: &dyn Storage) -> Result<()> {
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        // A process that changed nothing has nothing to record
        if state.alloc.is_none() || !self.prepare_write(st, &mut state)? {
            return st.sync();
        }
        self.sync_locked(st, &mut state)
    }

    fn sync_locked(&self, st: &dyn Storage, state: &mut State) -> Result<()> {
        let nothing_to_record = !state.sb_dirty
            && state.pending_free.is_empty()
            && !state.table_dirty.iter().any(|dirty| *dirty);
        if nothing_to_record {
            return st.sync();
        }
        // Each changed table block goes to a new place: the superblock on disk still points
        // at the old one until the new superblock has reached the disk
        for index in 0..state.table_dirty.len() {
            if !state.table_dirty[index] {
                continue;
            }
            let mut bytes = Vec::with_capacity(TABLE_BLOCK_SIZE);
            for entry in &state.table[index * TABLE_ENTRIES..(index + 1) * TABLE_ENTRIES] {
                bytes.extend_from_slice(&entry.encode());
            }
            let off = state.alloc_mut().alloc(TABLE_BLOCK_SIZE as u64);
            st.write_at(off, &bytes)?;
            if state.sb.table.len() <= index {
                state.sb.table.resize(index + 1, TablePtr::default());
            }
            let old = std::mem::replace(
                &mut state.sb.table[index],
                TablePtr {
                    off,
                    crc: crc(&[&bytes]),
                },
            );
            if old.off != 0 {
                state.pending_free.push((old.off, TABLE_BLOCK_SIZE as u64));
            }
            state.table_dirty[index] = false;
        }
        // A disk may keep a later write and lose an earlier one. The superblock is only written
        // once everything it points at has reached the disk
        st.sync()?;
        state.sb.head_off = state.segs[0].off;
        state.sb.head_seq = state.segs[0].first_seq;
        state.sb.logical_size = state.logical_size;
        state.sb.synced_seq = state.next_seq;
        state.sb.generation += 1;
        let freed = std::mem::take(&mut state.pending_free);
        st.write_at(
            (state.sb.generation & 1) * SB_SIZE as u64,
            &state.sb.encode(),
        )?;
        st.sync()?;
        state.sb_dirty = false;

        // What was freed before this sync is no longer referenced by anything durable. Readers
        // that still hold it find out from the epoch
        let alloc = state.alloc_mut();
        let before = alloc.end();
        for (off, len) in freed {
            alloc.release(off, len);
        }
        let after = alloc.end();
        state.epoch += 1;
        state.publish(st)?;
        if after < before {
            st.truncate(after)?;
        }
        Ok(())
    }

    /// Sets the logical file's size.
    pub fn truncate(&self, st: &dyn Storage, size: u64) -> Result<()> {
        if self.size(st)? == size {
            return Ok(());
        }
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        if !self.prepare_write(st, &mut state)? {
            if size == 0 {
                return Ok(());
            }
            state.create(st, &self.opts, self.opts.block_size)?;
        }
        if state.logical_size == size {
            return Ok(());
        }
        if size > state.max_size() {
            return Err(too_large());
        }
        state.ckpt |= 1;
        let bs = state.sb.block_size as u64;
        let cb = state.sb.chunk_blocks as u64;
        if size < state.logical_size && size % bs != 0 {
            // The block the new end falls in keeps its start, and reads as zeroes after it
            let mut tail = Box::new_uninit_slice(bs as usize);
            let loc = state.locate(size / bs);
            let got = self.fetch(
                st,
                &loc,
                (size / bs % cb) as usize,
                bs as usize,
                cb as usize,
                &mut tail,
                &mut false,
            )?;
            got[(size % bs) as usize..].fill(0);
            self.append_page(st, &mut state, size / bs, got)?;
        }
        state.append(st, RecKind::Size, 0, size, &[])?;
        self.maintain(st, &mut state)?;
        state.publish(st)
    }

    /// Records that the logical file is one state of the database, whole: nothing is part way
    /// through being copied into it. Any write after this takes it back.
    pub fn settle(&self, st: &dyn Storage) -> Result<()> {
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        if self.prepare_write(st, &mut state)? && state.ckpt & 1 == 1 {
            state.ckpt = state.ckpt.wrapping_add(1);
            state.publish(st)?;
        }
        Ok(())
    }

    /// Marks the container settled only if no records were appended since `expected_seq` was read.
    ///
    /// Returns `Ok(true)` if settled (or already empty/settled) and `Ok(false)` if another writer
    /// advanced the log sequence counter in between.
    pub fn settle_if_unchanged(&self, st: &dyn Storage, expected_seq: u64) -> Result<bool> {
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        if !self.prepare_write(st, &mut state)? {
            return Ok(true);
        }
        if state.next_seq != expected_seq {
            return Ok(false);
        }
        if state.ckpt & 1 == 1 {
            state.ckpt = state.ckpt.wrapping_add(1);
            state.publish(st)?;
        }
        Ok(true)
    }

    /// Moves everything out of the log into chunks, and syncs. For when a file is done with.
    pub fn seal_all(&self, st: &dyn Storage) -> Result<()> {
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        if !self.prepare_write(st, &mut state)? {
            return Ok(());
        }
        let cb = state.sb.chunk_blocks as u64;
        let mut chunks: Vec<u64> = state.hot.keys().map(|block| block / cb).collect();
        chunks.sort_unstable();
        chunks.dedup();
        for chunk in chunks {
            self.seal(st, &mut state, chunk)?;
        }
        state.publish(st)?;
        self.sync_locked(st, &mut state)
    }

    /// Moves what is stored towards the end of the file into free space nearer its start, and
    /// gives the end of the file back to the file system. Syncs, more than once.
    pub fn compact(&self, st: &dyn Storage) -> Result<()> {
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        if !self.prepare_write(st, &mut state)? {
            return Ok(());
        }
        loop {
            // What earlier changes freed can be used once they are durable
            self.sync_locked(st, &mut state)?;
            let mut moved = false;
            let seg_size = state.sb.seg_size as u64;
            if state
                .alloc_mut()
                .fit(seg_size)
                .is_some_and(|fit| fit < state.tail_seg())
            {
                // The log carries on in a segment lower down; the one it leaves is freed once
                // nothing in it is the newest version of a block
                let next = state.alloc_mut().alloc(seg_size);
                state.append(st, RecKind::Link, 0, next, &[])?;
                moved = true;
            }
            let mut extents: Vec<(u64, u32, u32, u64, bool)> = Vec::new();
            for (chunk, entry) in state.table.iter().enumerate() {
                if entry.base_len > 0 {
                    extents.push((
                        entry.base_off,
                        entry.base_len,
                        entry.base_crc,
                        chunk as u64,
                        false,
                    ));
                }
                if entry.over_len > 0 {
                    extents.push((
                        entry.over_off,
                        entry.over_len,
                        entry.over_crc,
                        chunk as u64,
                        true,
                    ));
                }
            }
            extents.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (off, len, sum, chunk, overlay) in extents {
                if !state
                    .alloc_mut()
                    .fit(len as u64)
                    .is_some_and(|fit| fit < off)
                {
                    continue;
                }
                let mut raw = vec![0u8; len as usize];
                if !st.read_at(off, &mut raw)? || crc(&[&raw]) != sum {
                    return Err(Error::corrupt(format!(
                        "chunk extent at {off} fails its checksum"
                    )));
                }
                let to = state.alloc_mut().alloc(len as u64);
                st.write_at(to, &raw)?;
                // The same entry, pointing at the copy
                let mut entry = state.entry(chunk);
                if overlay {
                    entry.over_off = to;
                } else {
                    entry.base_off = to;
                }
                state.append(st, RecKind::Seal, 0, chunk, &entry.encode())?;
                moved = true;
            }
            for index in 0..state.sb.table.len() {
                let at = state.sb.table[index].off;
                if at != 0
                    && state
                        .alloc_mut()
                        .fit(TABLE_BLOCK_SIZE as u64)
                        .is_some_and(|fit| fit < at)
                {
                    // Written again, lower down, by the next sync
                    state.table_dirty[index] = true;
                    moved = true;
                }
            }
            state.publish(st)?;
            if !moved {
                return Ok(());
            }
        }
    }

    /// The blocks of `chunk` as they are now, wherever they are. None if it has none.
    pub fn chunk_image(&self, st: &dyn Storage, chunk: u64) -> Result<Option<ChunkImage>> {
        'retry: loop {
            let (epoch, entry, covers, ckpt, bs, cb, plan) = {
                let state = self.current(st)?;
                if state.phase == Phase::Empty {
                    return Ok(None);
                }
                let cb = state.sb.chunk_blocks as u64;
                let bs = state.sb.block_size as u64;
                let blocks = state.logical_size.div_ceil(bs);
                let plan: Vec<(usize, Loc)> = (0..cb)
                    .filter(|i| chunk * cb + i < blocks)
                    .map(|i| (i as usize, state.locate(chunk * cb + i)))
                    .collect();
                (
                    state.epoch,
                    state.entry(chunk),
                    state.next_seq - 1,
                    state.view_ckpt(),
                    bs as usize,
                    cb as usize,
                    plan,
                )
            };
            let mut blocks = Blocks::new(cb, bs);
            let mut block = Box::new_uninit_slice(bs);
            let mut did_io = false;
            let hot = plan
                .iter()
                .filter(|(_, loc)| matches!(loc, Loc::Hot(_)))
                .count();
            for (index, loc) in &plan {
                // Blocks that were never written stay absent
                let present = match loc {
                    Loc::Zero => false,
                    Loc::Hot(_) => true,
                    Loc::Chunk(entry) => {
                        match self.chunk_has(st, entry, *index, bs, cb, &mut did_io) {
                            Ok(present) => present,
                            Err(Error::Corrupt(_)) if self.epoch_moved(st, epoch)? => {
                                continue 'retry;
                            }
                            Err(e) => return Err(e),
                        }
                    }
                };
                if !present {
                    continue;
                }
                let got = match self.fetch(st, loc, *index, bs, cb, &mut block, &mut did_io) {
                    Ok(got) => got,
                    Err(Error::Corrupt(_)) if self.epoch_moved(st, epoch)? => continue 'retry,
                    Err(e) => return Err(e),
                };
                blocks.set(*index, got);
            }
            if did_io && self.epoch_moved(st, epoch)? {
                continue 'retry;
            }
            if blocks.count() == 0 {
                return Ok(None);
            }
            return Ok(Some(ChunkImage {
                blocks,
                entry,
                covers,
                ckpt,
                hot,
            }));
        }
    }

    /// True if the entry's extents hold block `index`.
    fn chunk_has(
        &self,
        st: &dyn Storage,
        entry: &ChunkEntry,
        index: usize,
        bs: usize,
        cb: usize,
        did_io: &mut bool,
    ) -> Result<bool> {
        if entry.over_len > 0 {
            let key = (entry.over_off, entry.over_len, entry.over_crc);
            if self
                .extent(st, key, base_codec::ZSTD, bs, cb, did_io)?
                .get(index)
                .is_some()
            {
                return Ok(true);
            }
        }
        if entry.base_len > 0 {
            let key = (entry.base_off, entry.base_len, entry.base_crc);
            return Ok(self
                .extent(st, key, entry.base_codec, bs, cb, did_io)?
                .get(index)
                .is_some());
        }
        Ok(false)
    }

    /// Replaces `chunk`'s base and overlay with `base`, made from an image of it. Returns
    /// false, changing nothing, if the chunk's entry changed since the image was taken, or,
    /// with `ckpt`, if [`Publish::ckpt`] is no longer that.
    pub fn install_base(
        &self,
        st: &dyn Storage,
        chunk: u64,
        image: &ChunkImage,
        ckpt: Option<u32>,
        base: &[u8],
        codec: u8,
    ) -> Result<bool> {
        let _writing = self.begin_write()?;
        let mut state = self.write_state()?;
        if !self.prepare_write(st, &mut state)? {
            return Ok(false);
        }
        if state.entry(chunk) != image.entry || ckpt.is_some_and(|ckpt| ckpt != state.ckpt) {
            return Ok(false);
        }
        let off = state.alloc_mut().alloc(base.len() as u64);
        st.write_at(off, base)?;
        let new = ChunkEntry {
            base_off: off,
            base_len: base.len() as u32,
            base_crc: crc(&[base]),
            base_codec: codec,
            covers: image.covers,
            ..ChunkEntry::default()
        };
        state.append(st, RecKind::Seal, 0, chunk, &new.encode())?;
        state.publish(st)?;
        Ok(true)
    }

    /// Every chunk's entry, for deciding what to re-encode.
    pub fn entries(&self, st: &dyn Storage) -> Result<Vec<ChunkEntry>> {
        Ok(self.current(st)?.table.clone())
    }

    pub fn stats(&self, st: &dyn Storage) -> Result<Stats> {
        let state = self.current(st)?;
        let mut stats = Stats {
            block_size: state.sb.block_size,
            chunk_blocks: state.sb.chunk_blocks,
            logical_size: state.logical_size,
            physical_end: state.alloc.as_ref().map_or(0, |alloc| alloc.end()),
            free_bytes: state.alloc.as_ref().map_or(0, |alloc| alloc.free_bytes()),
            pending_free_bytes: state.pending_free.iter().map(|(_, len)| len).sum(),
            log_segments: state.segs.len() as u64,
            hot_blocks: state.hot.len() as u64,
            table_bytes: (state.sb.table.len() * TABLE_BLOCK_SIZE) as u64,
            next_seq: state.next_seq,
            epoch: state.epoch,
            ckpt: state.view_ckpt(),
            ..Stats::default()
        };
        for entry in state.table.iter().filter(|entry| !entry.is_empty()) {
            stats.chunks += 1;
            stats.overlay_bytes += entry.over_len as u64;
            match entry.base_codec {
                base_codec::ZSTD => {
                    stats.zstd_chunks += 1;
                    stats.zstd_bytes += entry.base_len as u64;
                }
                base_codec::STRUCT => {
                    stats.struct_chunks += 1;
                    stats.struct_bytes += entry.base_len as u64;
                }
                _ => {}
            }
        }
        Ok(stats)
    }
}

struct WriteGuard<'a> {
    _guard: MutexGuard<'a, ()>,
    lock: &'a dyn ProcessLock,
}

impl Drop for WriteGuard<'_> {
    fn drop(&mut self) {
        self.lock.unlock();
    }
}

impl State {
    fn empty() -> Self {
        State {
            phase: Phase::Empty,
            sb: Superblock {
                block_size: 0,
                chunk_blocks: 1,
                seg_size: 0,
                generation: 0,
                uuid: [0; 16],
                head_off: 0,
                head_seq: 0,
                logical_size: 0,
                synced_seq: 0,
                table: Vec::new(),
            },
            table: Vec::new(),
            table_dirty: Vec::new(),
            hot: BlockMap::default(),
            segs: VecDeque::new(),
            first_seg_no: 0,
            tail_pos: 0,
            next_seq: 0,
            logical_size: 0,
            epoch: 0,
            ckpt: 1,
            change: 0,
            stale_change: None,
            no_header: false,
            alloc: None,
            pending_free: Vec::new(),
            sb_dirty: false,
            jump_pending: false,
        }
    }

    fn alloc_mut(&mut self) -> &mut Allocator {
        self.alloc.as_mut().expect("the writer tracks space")
    }

    fn tail_seg(&self) -> u64 {
        self.segs.back().map_or(0, |seg| seg.off)
    }

    /// The largest logical file the chunk table can describe.
    fn max_size(&self) -> u64 {
        (MAX_TABLE_BLOCKS * TABLE_ENTRIES) as u64
            * self.sb.chunk_blocks as u64
            * self.sb.block_size as u64
    }

    /// [`Publish::ckpt`], or an odd number when the header can't be trusted to say.
    fn view_ckpt(&self) -> u32 {
        if self.stale_change.is_some() || self.no_header {
            self.ckpt | 1
        } else {
            self.ckpt
        }
    }

    fn is_current(&self, publish: Option<&Publish>) -> bool {
        // An empty state can come with a header too: one left by a container whose creation
        // never reached the disk
        match publish {
            None => self.no_header,
            Some(p) => p.change == self.change || self.stale_change == Some(p.change),
        }
    }

    /// Brings a reader's state up to the published header.
    fn refresh(&mut self, st: &dyn Storage, publish: Option<&Publish>) -> Result<()> {
        // Records read from here on were written by someone else: this process's idea of
        // what space is free is no longer right
        self.alloc = None;
        self.pending_free.clear();
        self.jump_pending = false;
        let caught_up = match (self.phase, publish) {
            (Phase::Ready, Some(p)) if !self.no_header && self.stale_change.is_none() => {
                let reachable = p.epoch == self.epoch || self.next_seq >= p.head_seq;
                reachable && self.next_seq <= p.next_seq && self.replay(st, Some(p))?
            }
            _ => false,
        };
        if !caught_up {
            *self = State::load(st)?;
            return Ok(());
        }
        let p = publish.expect("checked above");
        self.epoch = p.epoch;
        self.ckpt = p.ckpt;
        self.change = p.change;
        Ok(())
    }

    /// Reads the container from scratch.
    fn load(st: &dyn Storage) -> Result<State> {
        let mut last = None;
        for attempt in 0..20 {
            if attempt > 0 {
                std::thread::sleep(std::time::Duration::from_millis(1 << attempt.min(5)));
            }
            if st.size()? == 0 {
                return Ok(State {
                    no_header: true,
                    ..State::empty()
                });
            }
            let before = read_publish_settled(st)?;
            let mut slots = [vec![0u8; SB_SIZE], vec![0u8; SB_SIZE]];
            st.read_at(0, &mut slots[0])?;
            st.read_at(SB_SIZE as u64, &mut slots[1])?;
            if slots[0].starts_with(SQLITE_MAGIC) {
                return Err(Error::NotAContainer);
            }
            let loaded = (|| {
                let a = Superblock::decode(&slots[0])?;
                let b = Superblock::decode(&slots[1])?;
                let sb = match (a, b) {
                    (Some(a), Some(b)) => Some(if a.generation > b.generation { a } else { b }),
                    (a, b) => a.or(b),
                };
                let Some(sb) = sb else {
                    // A container whose creation never reached the disk holds nothing
                    let unfinished = slots[1].iter().all(|byte| *byte == 0)
                        && (slots[0].starts_with(&MAGIC) || slots[0].iter().all(|byte| *byte == 0));
                    return if unfinished {
                        Ok(State::empty())
                    } else {
                        Err(Error::NotAContainer)
                    };
                };
                State::from_superblock(st, sb)
            })();
            let after = read_publish_settled(st)?;
            let settled = before.map(|p| p.epoch) == after.map(|p| p.epoch);
            match loaded {
                Ok(mut state) if settled => {
                    match after {
                        Some(p) => {
                            state.epoch = p.epoch;
                            state.change = p.change;
                            if state.phase == Phase::Ready {
                                state.ckpt = p.ckpt;
                                if p.next_seq > state.next_seq {
                                    state.stale_change = Some(p.change);
                                }
                            }
                        }
                        None => state.no_header = true,
                    }
                    return Ok(state);
                }
                // Space was reused while it was being read: what was read may be nonsense
                Ok(_) => {}
                Err(e @ (Error::Corrupt(_) | Error::NotAContainer)) if settled && attempt >= 3 => {
                    return Err(e);
                }
                Err(e @ (Error::Corrupt(_) | Error::NotAContainer)) => last = Some(e),
                Err(e) => return Err(e),
            }
        }
        Err(last.unwrap_or_else(|| Error::corrupt("the container keeps changing while it's read")))
    }

    fn from_superblock(st: &dyn Storage, sb: Superblock) -> Result<State> {
        let mut table = vec![ChunkEntry::default(); sb.table.len() * TABLE_ENTRIES];
        let mut bytes = vec![0u8; TABLE_BLOCK_SIZE];
        for (index, ptr) in sb.table.iter().enumerate() {
            if !st.read_at(ptr.off, &mut bytes)? || crc(&[&bytes]) != ptr.crc {
                return Err(Error::corrupt(format!(
                    "table block {index} fails its checksum"
                )));
            }
            for (slot, raw) in bytes.chunks_exact(ENTRY_SIZE).enumerate() {
                table[index * TABLE_ENTRIES + slot] = ChunkEntry::decode(raw);
            }
        }
        let mut state = State {
            phase: Phase::Ready,
            table_dirty: vec![false; sb.table.len()],
            table,
            segs: VecDeque::from([Segment {
                off: sb.head_off,
                first_seq: sb.head_seq,
                live: 0,
                blocks: Vec::new(),
            }]),
            next_seq: sb.head_seq,
            logical_size: sb.logical_size,
            sb,
            ..State::empty()
        };
        state.replay(st, None)?;
        if state.next_seq < state.sb.synced_seq {
            return Err(Error::corrupt(
                "the log ends before records that had reached the disk",
            ));
        }
        Ok(state)
    }

    /// Applies log records from where this state ends. With `until`, up to the published tail:
    /// false if the log doesn't get there. Without, as far as valid records go.
    fn replay(&mut self, st: &dyn Storage, until: Option<&Publish>) -> Result<bool> {
        let seg_size = self.sb.seg_size as usize;
        let mut buf = Vec::new();
        loop {
            if let Some(p) = until
                && self.next_seq >= p.next_seq
            {
                return Ok(self.next_seq == p.next_seq
                    && self.tail_seg() == p.tail_seg
                    && self.tail_pos == p.tail_pos);
            }
            let seg_off = self.tail_seg();
            let pos = self.tail_pos as usize;
            let end = match until {
                Some(p) if p.tail_seg == seg_off => p.tail_pos as usize,
                _ => seg_size,
            };
            if pos + REC_HDR > end {
                return Ok(until.is_none());
            }
            buf.resize(end - pos, 0);
            st.read_at(seg_off + pos as u64, &mut buf)?;
            let mut at = 0;
            let mut linked = false;
            while at + REC_HDR <= buf.len() {
                let Some(header) = RecHeader::decode(&buf[at..], &self.sb.uuid) else {
                    break;
                };
                let in_order = header.seq == self.next_seq
                    || header.seq >= self.next_seq.saturating_add(SEQ_JUMP);
                if !in_order || at + header.span() > buf.len() {
                    break;
                }
                let payload = &buf[at + REC_HDR..at + REC_HDR + header.len as usize];
                if crc(&[payload]) != header.payload_crc {
                    break;
                }
                // A seal that may not have reached the disk whole, with what it points at,
                // ends the log: the blocks it stood for are still in the log before it
                let unproven = until.is_none()
                    && header.kind == RecKind::Seal
                    && header.seq >= self.sb.synced_seq;
                if unproven && !seal_is_whole(st, payload)? {
                    break;
                }
                if !self.apply(&header, payload, seg_off + (pos + at + REC_HDR) as u64) {
                    break;
                }
                at += header.span();
                if header.kind == RecKind::Link {
                    linked = true;
                    break;
                }
                if until.is_some_and(|p| self.next_seq >= p.next_seq) {
                    break;
                }
            }
            if !linked && until.is_none_or(|p| self.next_seq < p.next_seq) {
                // The log ends here
                return Ok(until.is_none());
            }
        }
    }

    /// Applies a record that is at the log's tail. `payload_off` is where its payload is in
    /// the file. False if the record makes no sense.
    fn apply(&mut self, header: &RecHeader, payload: &[u8], payload_off: u64) -> bool {
        let bs = self.sb.block_size as u64;
        let cb = self.sb.chunk_blocks as u64;
        // The table and the size the superblock was loaded with already reflect a record this
        // old. Only which blocks are in the log still has to be worked out from it
        let old = header.seq < self.sb.synced_seq;
        let seg_no = self.first_seg_no + self.segs.len() as u64 - 1;
        match header.kind {
            RecKind::Page => {
                // Not if a chunk entry already holds this version of the block
                if header.seq > self.entry(header.arg / cb).covers {
                    let rec = HotRec {
                        off: payload_off,
                        len: header.len,
                        crc: header.payload_crc,
                        codec: header.codec,
                        seg_no,
                        seq: header.seq,
                    };
                    if let Some(prev) = self.hot.insert(header.arg, rec) {
                        self.segs[(prev.seg_no - self.first_seg_no) as usize].live -= 1;
                    }
                    let seg = self.segs.back_mut().expect("the log has a segment");
                    seg.live += 1;
                    seg.blocks.push(header.arg);
                    if !old {
                        self.logical_size = self.logical_size.max((header.arg + 1) * bs);
                    }
                }
            }
            RecKind::Seal => {
                if payload.len() != ENTRY_SIZE {
                    return false;
                }
                let mut entry = ChunkEntry::decode(payload);
                entry.seal_seq = header.seq;
                self.set_entry(header.arg, entry);
            }
            RecKind::Size => {
                let first_gone = header.arg.div_ceil(bs);
                let gone: Vec<u64> = self
                    .hot
                    .keys()
                    .copied()
                    .filter(|block| *block >= first_gone)
                    .collect();
                for block in gone {
                    let rec = self.hot.remove(&block).expect("just listed");
                    self.segs[(rec.seg_no - self.first_seg_no) as usize].live -= 1;
                }
                if !old {
                    self.cut_entries(header.arg, header.seq);
                    self.logical_size = header.arg;
                    self.sb_dirty = true;
                }
            }
            RecKind::Link => {}
        }
        self.tail_pos += header.span() as u32;
        self.next_seq = header.seq + 1;
        if header.kind == RecKind::Link {
            self.segs.push_back(Segment {
                off: header.arg,
                first_seq: self.next_seq,
                live: 0,
                blocks: Vec::new(),
            });
            self.tail_pos = 0;
        }
        // Segments at the head with nothing live in them are done with
        while self.segs.len() > 1 && self.segs[0].live == 0 {
            let seg = self.segs.pop_front().expect("checked");
            self.first_seg_no += 1;
            self.sb_dirty = true;
            if self.alloc.is_some() {
                self.pending_free.push((seg.off, self.sb.seg_size as u64));
            }
        }
        true
    }

    fn entry(&self, chunk: u64) -> ChunkEntry {
        self.table.get(chunk as usize).copied().unwrap_or_default()
    }

    /// Puts `new` in the table, and frees what the entry it replaces held and `new` doesn't.
    fn replace_entry(&mut self, chunk: u64, new: ChunkEntry) {
        let index = chunk as usize;
        if self.table.len() <= index {
            let blocks = index / TABLE_ENTRIES + 1;
            self.table
                .resize(blocks * TABLE_ENTRIES, ChunkEntry::default());
            self.table_dirty.resize(blocks, false);
        }
        let old = std::mem::replace(&mut self.table[index], new);
        self.table_dirty[index / TABLE_ENTRIES] = true;
        if self.alloc.is_some() {
            if old.base_len > 0 && old.base_off != new.base_off {
                self.pending_free.push((old.base_off, old.base_len as u64));
            }
            if old.over_len > 0 && old.over_off != new.over_off {
                self.pending_free.push((old.over_off, old.over_len as u64));
            }
        }
    }

    /// Sets a chunk's entry from a seal record, unless a later record already set it.
    fn set_entry(&mut self, chunk: u64, entry: ChunkEntry) {
        if entry.seal_seq <= self.entry(chunk).seal_seq {
            return;
        }
        self.replace_entry(chunk, entry);
        let cb = self.sb.chunk_blocks as u64;
        for block in chunk * cb..(chunk + 1) * cb {
            if self
                .hot
                .get(&block)
                .is_some_and(|rec| rec.seq <= entry.covers)
            {
                let rec = self.hot.remove(&block).expect("just found");
                self.segs[(rec.seg_no - self.first_seg_no) as usize].live -= 1;
            }
        }
    }

    /// Takes the blocks past `new_size` out of the chunk entries, for the size record `seq`.
    /// Every entry it reaches is marked with `seq`, the empty ones too: a base made from an
    /// image taken before the file was cut can then no longer be installed.
    fn cut_entries(&mut self, new_size: u64, seq: u64) {
        let bs = self.sb.block_size as u64;
        let cb = self.sb.chunk_blocks as u64;
        let first_gone = new_size.div_ceil(bs);
        let old_blocks = self.logical_size.div_ceil(bs);
        if first_gone >= old_blocks {
            return;
        }
        for chunk in first_gone / cb..old_blocks.div_ceil(cb) {
            let old = self.entry(chunk);
            if old.seal_seq >= seq {
                continue;
            }
            let keep = if chunk == first_gone / cb {
                (first_gone % cb) as u16
            } else {
                0
            };
            let new = if keep == 0 || old.is_empty() {
                ChunkEntry {
                    seal_seq: seq,
                    covers: old.covers,
                    ..ChunkEntry::default()
                }
            } else {
                let cut = if old.cut == 0 {
                    keep
                } else {
                    old.cut.min(keep)
                };
                ChunkEntry {
                    seal_seq: seq,
                    cut,
                    ..old
                }
            };
            self.replace_entry(chunk, new);
        }
    }

    fn locate(&self, block: u64) -> Loc {
        if let Some(rec) = self.hot.get(&block) {
            return Loc::Hot(*rec);
        }
        let cb = self.sb.chunk_blocks as u64;
        let entry = self.entry(block / cb);
        if entry.is_empty() || (entry.cut != 0 && block % cb >= entry.cut as u64) {
            Loc::Zero
        } else {
            Loc::Chunk(entry)
        }
    }

    /// Starts keeping track of which space is free, with everything that looks free held back
    /// until the next sync: something durable, or a reader, may still point at it.
    fn start_tracking(&mut self) {
        let seg_size = self.sb.seg_size as u64;
        let mut used: Vec<(u64, u64)> = self.segs.iter().map(|seg| (seg.off, seg_size)).collect();
        used.extend(
            self.sb
                .table
                .iter()
                .filter(|ptr| ptr.off != 0)
                .map(|ptr| (ptr.off, TABLE_BLOCK_SIZE as u64)),
        );
        for entry in &self.table {
            if entry.base_len > 0 {
                used.push((entry.base_off, entry.base_len as u64));
            }
            if entry.over_len > 0 {
                used.push((entry.over_off, entry.over_len as u64));
            }
        }
        let mut alloc = Allocator::new(used);
        self.pending_free = alloc.take_free();
        self.alloc = Some(alloc);
    }

    /// Creates the container in an empty file.
    fn create(&mut self, st: &dyn Storage, opts: &Options, block_size: u32) -> Result<()> {
        let chunk_blocks = (opts.chunk_bytes / block_size).clamp(16, 4096);
        let seg_size = opts
            .seg_size
            .max(8 * (block_size + 64))
            .next_multiple_of(4096);
        let mut alloc = Allocator::new(Vec::new());
        let head_off = alloc.alloc(seg_size as u64);
        let sb = Superblock {
            block_size,
            chunk_blocks,
            seg_size,
            generation: 0,
            uuid: new_uuid(),
            head_off,
            head_seq: 1,
            logical_size: 0,
            synced_seq: 0,
            table: Vec::new(),
        };
        st.write_at(0, &sb.encode())?;
        *self = State {
            phase: Phase::Ready,
            segs: VecDeque::from([Segment {
                off: head_off,
                first_seq: 1,
                live: 0,
                blocks: Vec::new(),
            }]),
            next_seq: 1,
            alloc: Some(alloc),
            // Past anything a header left by an earlier, unfinished creation says
            epoch: self.epoch + 1,
            change: clock_nanos().max(self.change),
            sb,
            ..State::empty()
        };
        self.publish(st)
    }

    /// Tells every reader what the container now holds.
    fn publish(&mut self, st: &dyn Storage) -> Result<()> {
        self.change = self.change.wrapping_add(1);
        let publish = Publish {
            change: self.change,
            tail_seg: self.tail_seg(),
            tail_pos: self.tail_pos,
            ckpt: self.ckpt,
            next_seq: self.next_seq,
            epoch: self.epoch,
            head_seq: self.segs[0].first_seq,
            logical_size: self.logical_size,
        };
        st.write_at(PUB_OFF, &publish.encode())
    }

    /// Picks the sequence number for the first record of a writer that took the container over.
    ///
    /// After a power loss the log may end before records that did reach the disk, further on.
    /// The next writer carries on from where the log ends, and its records must never get the
    /// numbers those leftovers have, or a leftover that happens to start where a new record
    /// ends would pass for the record after it. A writer can't tell whether there are any, so
    /// every run of records starts above all numbers given out before: at the time of day,
    /// which is later than when any earlier writer started and far further from it than a
    /// writer gets through in the time between.
    fn start_run(&mut self) {
        let floor = self.next_seq + SEQ_JUMP;
        let by_clock = (clock_nanos() / 1000) << 12;
        self.next_seq = if by_clock > floor {
            by_clock
        } else {
            // The clock is far behind the one an earlier writer had. Chance has to do
            use std::hash::BuildHasher;
            let random = std::collections::hash_map::RandomState::new().hash_one(clock_nanos());
            floor + ((random & 0xF_FFFF) << 12)
        };
        self.jump_pending = false;
    }

    /// Appends a record to the log and applies it.
    fn append(
        &mut self,
        st: &dyn Storage,
        kind: RecKind,
        codec: u8,
        arg: u64,
        payload: &[u8],
    ) -> Result<()> {
        if self.jump_pending {
            self.start_run();
        }
        let span = REC_HDR + payload.len().next_multiple_of(8);
        // A segment always keeps room for the link to the next one
        if kind != RecKind::Link
            && self.tail_pos as usize + span + REC_HDR > self.sb.seg_size as usize
        {
            let seg_size = self.sb.seg_size as u64;
            let next = self.alloc_mut().alloc(seg_size);
            self.append(st, RecKind::Link, 0, next, &[])?;
        }
        let header = RecHeader {
            kind,
            codec,
            len: payload.len() as u32,
            seq: self.next_seq,
            arg,
            payload_crc: crc(&[payload]),
        };
        let mut bytes = Vec::with_capacity(span + REC_HDR);
        bytes.extend_from_slice(&header.encode(&self.sb.uuid));
        bytes.extend_from_slice(payload);
        // Zeroes where the next record's header will go: whatever was there before is not
        // the next record
        let end = if kind == RecKind::Link {
            span
        } else {
            span + REC_HDR
        };
        bytes.resize(end, 0);
        let at = self.tail_seg() + self.tail_pos as u64;
        st.write_at(at, &bytes)?;
        let applied = self.apply(&header, payload, at + REC_HDR as u64);
        debug_assert!(applied);
        Ok(())
    }
}

/// True if the extents a seal record's entry points at are on disk as they were written.
fn seal_is_whole(st: &dyn Storage, payload: &[u8]) -> Result<bool> {
    if payload.len() != ENTRY_SIZE {
        return Ok(false);
    }
    let entry = ChunkEntry::decode(payload);
    let extents = [
        (entry.base_off, entry.base_len, entry.base_crc),
        (entry.over_off, entry.over_len, entry.over_crc),
    ];
    for (off, len, sum) in extents {
        if len == 0 {
            continue;
        }
        let mut raw = vec![0u8; len as usize];
        if off < DATA_START || !st.read_at(off, &mut raw)? || crc(&[&raw]) != sum {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Reads a block out of the log into `out` and returns it as initialized bytes.
fn read_hot<'a>(
    st: &dyn Storage,
    rec: &HotRec,
    out: &'a mut [MaybeUninit<u8>],
) -> Result<&'a mut [u8]> {
    if rec.codec == page_codec::ZERO {
        out.fill(MaybeUninit::new(0));
        // SAFETY: `out.fill` initialized every byte.
        return Ok(unsafe { out.assume_init_mut() });
    }
    let mut raw = vec![0u8; rec.len as usize];
    if !st.read_at(rec.off, &mut raw)? || crc(&[&raw]) != rec.crc {
        return Err(Error::corrupt(format!(
            "log record at {} fails its checksum",
            rec.off
        )));
    }
    match rec.codec {
        page_codec::RAW if raw.len() == out.len() => Ok(out.write_copy_of_slice(&raw)),
        page_codec::ZSTD => {
            let bytes = zstd::bulk::decompress(&raw, out.len()).map_err(|e| {
                Error::corrupt(format!("log record at {} doesn't decompress: {e}", rec.off))
            })?;
            if bytes.len() != out.len() {
                return Err(Error::corrupt(format!(
                    "log record at {} holds {} bytes, not a block",
                    rec.off,
                    bytes.len()
                )));
            }
            Ok(out.write_copy_of_slice(&bytes))
        }
        _ => Err(Error::corrupt(format!(
            "log record at {} has an unknown form",
            rec.off
        ))),
    }
}

fn encode_blocks(blocks: &Blocks, level: i32) -> Result<Vec<u8>> {
    Ok(zstd::bulk::compress(&blocks.to_bytes(), level)?)
}

fn decode_extent(raw: &[u8], codec: u8, bs: usize, cb: usize) -> Result<Blocks> {
    match codec {
        base_codec::ZSTD => {
            let bytes = zstd::bulk::decompress(raw, cb.div_ceil(8) + cb * bs)
                .map_err(|e| Error::corrupt(format!("chunk extent doesn't decompress: {e}")))?;
            Blocks::from_bytes(&bytes, cb, bs)
                .ok_or_else(|| Error::corrupt("chunk extent holds a broken block list"))
        }
        base_codec::STRUCT => crate::codec::decode_chunk(raw, cb, bs),
        other => Err(Error::corrupt(format!(
            "chunk extent has unknown codec {other}"
        ))),
    }
}

fn read_publish(st: &dyn Storage) -> Result<Option<Publish>> {
    let mut buf = [0u8; PUB_SIZE];
    st.read_at(PUB_OFF, &mut buf)?;
    Ok(Publish::decode(&buf))
}

/// Reads the publish header, again if it's caught half written.
fn read_publish_settled(st: &dyn Storage) -> Result<Option<Publish>> {
    for attempt in 0..6 {
        if let Some(publish) = read_publish(st)? {
            return Ok(Some(publish));
        }
        if attempt > 0 {
            std::thread::yield_now();
        }
    }
    Ok(None)
}

/// The page size in a SQLite database header, if `data` starts with one.
fn sqlite_page_size(data: &[u8]) -> Option<u32> {
    if data.len() < 100 || !data.starts_with(SQLITE_MAGIC) {
        return None;
    }
    let size = match u16::from_be_bytes([data[16], data[17]]) {
        1 => 65536,
        n => n as u32,
    };
    (size.is_power_of_two() && (512..=65536).contains(&size)).then_some(size)
}

fn clock_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)
}

/// An id that no other container has, as far as checksums salted with it care.
fn new_uuid() -> [u8; 16] {
    use std::hash::BuildHasher;
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut out = [0u8; 16];
    // `RandomState` is seeded by the operating system, once per process
    let seed = std::collections::hash_map::RandomState::new();
    let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let a = seed.hash_one((clock_nanos(), std::process::id(), count));
    let b = seed.hash_one((count, a, 0x62_6F_6E_6Fu32));
    out[..8].copy_from_slice(&a.to_le_bytes());
    out[8..].copy_from_slice(&b.to_le_bytes());
    out
}

#[cfg(test)]
mod tests;
