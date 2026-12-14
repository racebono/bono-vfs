//! The container's on-disk structures. Every integer is little-endian.
//!
//! ```text
//! 0        superblock slot 0   (SB_SIZE bytes)
//! SB_SIZE  superblock slot 1
//! PUB_OFF  publish header      (what the writer has made visible; rewritten on every change)
//! DATA_START..                 extents: log segments, table blocks, chunk extents
//! ```
//!
//! The file never starts with SQLite's own magic, so SQLite's default VFS refuses it instead of
//! misreading it.

use crate::error::{Error, Result};

pub const MAGIC: [u8; 8] = *b"BONOVFS1";
pub const VERSION: u32 = 1;

pub const SB_SIZE: usize = 16384;
pub const PUB_OFF: u64 = 2 * SB_SIZE as u64;
pub const PUB_SIZE: usize = 64;
pub const DATA_START: u64 = 65536;

/// SQLite's default VFS locks bytes here on the file it opened (`PENDING_BYTE` and the 510 after
/// it). On Windows those locks stop other handles from reading the range, so nothing is stored
/// in it.
pub const LOCK_HOLE: std::ops::Range<u64> = 0x4000_0000..0x4001_0000;

pub const ENTRY_SIZE: usize = 64;
/// Chunk entries in a table block.
pub const TABLE_ENTRIES: usize = 512;
pub const TABLE_BLOCK_SIZE: usize = TABLE_ENTRIES * ENTRY_SIZE;
/// Table blocks a superblock can point to.
pub const MAX_TABLE_BLOCKS: usize = (SB_SIZE - SB_FIXED - 4) / 12;
const SB_FIXED: usize = 128;

pub const REC_HDR: usize = 32;
const REC_MAGIC: u16 = 0x6C42;

pub fn crc(parts: &[&[u8]]) -> u32 {
    let mut hasher = crc32fast::Hasher::new();
    for part in parts {
        hasher.update(part);
    }
    hasher.finalize()
}

fn u16_at(buf: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(buf[at..at + 2].try_into().unwrap())
}

fn u32_at(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(buf[at..at + 4].try_into().unwrap())
}

fn u64_at(buf: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(buf[at..at + 8].try_into().unwrap())
}

/// Where a table block is, and its checksum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TablePtr {
    pub off: u64,
    pub crc: u32,
}

/// What survives a power loss: written to the two slots in turn, and only ever read whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Superblock {
    /// Bytes in a block: the SQLite page size the container was created for.
    pub block_size: u32,
    /// Blocks in a chunk.
    pub chunk_blocks: u32,
    /// Bytes in a log segment.
    pub seg_size: u32,
    /// Goes up by one with each superblock written; the slot is `generation & 1`.
    pub generation: u64,
    pub uuid: [u8; 16],
    /// The log's oldest segment, and the sequence number of its first record.
    pub head_off: u64,
    pub head_seq: u64,
    /// The size of the file SQLite sees, when this was written.
    pub logical_size: u64,
    /// The sequence number the next log record had when this was written. Every record before
    /// it, and everything those records point at, had reached the disk by then, and the table
    /// and `logical_size` here already reflect them.
    pub synced_seq: u64,
    pub table: Vec<TablePtr>,
}

impl Superblock {
    pub fn encode(&self) -> Vec<u8> {
        assert!(self.table.len() <= MAX_TABLE_BLOCKS);
        let mut buf = vec![0u8; SB_SIZE];
        buf[0..8].copy_from_slice(&MAGIC);
        buf[8..12].copy_from_slice(&VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&self.block_size.to_le_bytes());
        buf[16..20].copy_from_slice(&self.chunk_blocks.to_le_bytes());
        buf[20..24].copy_from_slice(&self.seg_size.to_le_bytes());
        buf[24..32].copy_from_slice(&self.generation.to_le_bytes());
        buf[32..48].copy_from_slice(&self.uuid);
        buf[48..56].copy_from_slice(&self.head_off.to_le_bytes());
        buf[56..64].copy_from_slice(&self.head_seq.to_le_bytes());
        buf[64..72].copy_from_slice(&self.logical_size.to_le_bytes());
        buf[72..80].copy_from_slice(&self.synced_seq.to_le_bytes());
        buf[80..84].copy_from_slice(&(self.table.len() as u32).to_le_bytes());
        for (i, ptr) in self.table.iter().enumerate() {
            let at = SB_FIXED + i * 12;
            buf[at..at + 8].copy_from_slice(&ptr.off.to_le_bytes());
            buf[at + 8..at + 12].copy_from_slice(&ptr.crc.to_le_bytes());
        }
        let sum = crc(&[&buf[..SB_SIZE - 4]]);
        buf[SB_SIZE - 4..].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    /// None if the slot was never written, or only partly.
    pub fn decode(buf: &[u8]) -> Result<Option<Self>> {
        if buf.len() != SB_SIZE || buf[0..8] != MAGIC {
            return Ok(None);
        }
        if crc(&[&buf[..SB_SIZE - 4]]) != u32_at(buf, SB_SIZE - 4) {
            return Ok(None);
        }
        let version = u32_at(buf, 8);
        if version != VERSION {
            return Err(Error::corrupt(format!("unsupported container version {version}")));
        }
        let tables = u32_at(buf, 80) as usize;
        if tables > MAX_TABLE_BLOCKS {
            return Err(Error::corrupt("superblock lists too many table blocks"));
        }
        let table = (0..tables)
            .map(|i| {
                let at = SB_FIXED + i * 12;
                TablePtr { off: u64_at(buf, at), crc: u32_at(buf, at + 8) }
            })
            .collect();
        let sb = Superblock {
            block_size: u32_at(buf, 12),
            chunk_blocks: u32_at(buf, 16),
            seg_size: u32_at(buf, 20),
            generation: u64_at(buf, 24),
            uuid: buf[32..48].try_into().unwrap(),
            head_off: u64_at(buf, 48),
            head_seq: u64_at(buf, 56),
            logical_size: u64_at(buf, 64),
            synced_seq: u64_at(buf, 72),
            table,
        };
        let sane = sb.block_size.is_power_of_two()
            && (512..=65536).contains(&sb.block_size)
            && (1..=4096).contains(&sb.chunk_blocks)
            && sb.seg_size as usize >= 4 * (REC_HDR + sb.block_size as usize)
            && sb.head_off >= DATA_START;
        if !sane {
            return Err(Error::corrupt("superblock holds impossible values"));
        }
        Ok(Some(sb))
    }
}

/// What the writer has made visible to every other reader of the file, in this process or
/// another. Rewritten after every change; nothing in it needs to survive a power loss.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Publish {
    /// Goes up with every rewrite.
    pub change: u64,
    /// Where the next log record will go.
    pub tail_seg: u64,
    pub tail_pos: u32,
    /// Goes up by one each time the logical file stops or starts being known to hold one state
    /// of the database, whole. Odd while it may hold a mix of two: something was written to it
    /// since SQLite last finished copying a set of committed pages into it.
    pub ckpt: u32,
    /// The sequence number the next log record will have.
    pub next_seq: u64,
    /// Goes up each time freed space becomes reusable. A reader that sees it change mid-read
    /// may have read space that was reused, and reads again.
    pub epoch: u64,
    /// The first sequence number still in the log as of `epoch`: a reader further back than
    /// this can't catch up from the log, and loads the container afresh.
    pub head_seq: u64,
    pub logical_size: u64,
}

const PUB_MAGIC: u32 = 0x4255_5042;

impl Publish {
    pub fn encode(&self) -> [u8; PUB_SIZE] {
        let mut buf = [0u8; PUB_SIZE];
        buf[0..4].copy_from_slice(&PUB_MAGIC.to_le_bytes());
        buf[8..16].copy_from_slice(&self.change.to_le_bytes());
        buf[16..24].copy_from_slice(&self.tail_seg.to_le_bytes());
        buf[24..28].copy_from_slice(&self.tail_pos.to_le_bytes());
        buf[28..32].copy_from_slice(&self.ckpt.to_le_bytes());
        buf[32..40].copy_from_slice(&self.next_seq.to_le_bytes());
        buf[40..48].copy_from_slice(&self.epoch.to_le_bytes());
        buf[48..56].copy_from_slice(&self.head_seq.to_le_bytes());
        buf[56..64].copy_from_slice(&self.logical_size.to_le_bytes());
        let sum = crc(&[&buf[8..]]);
        buf[4..8].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    /// None if what was read is torn (a write was in progress) or was never written.
    pub fn decode(buf: &[u8; PUB_SIZE]) -> Option<Self> {
        if u32_at(buf, 0) != PUB_MAGIC || crc(&[&buf[8..]]) != u32_at(buf, 4) {
            return None;
        }
        Some(Publish {
            change: u64_at(buf, 8),
            tail_seg: u64_at(buf, 16),
            tail_pos: u32_at(buf, 24),
            ckpt: u32_at(buf, 28),
            next_seq: u64_at(buf, 32),
            epoch: u64_at(buf, 40),
            head_seq: u64_at(buf, 48),
            logical_size: u64_at(buf, 56),
        })
    }
}

/// What a log record is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RecKind {
    /// A block's new contents. `arg` is the block number.
    Page = 1,
    /// A chunk's new entry, as its payload. `arg` is the chunk number.
    Seal = 2,
    /// The logical file's new size, as `arg`: blocks past it are gone.
    Size = 3,
    /// The log carries on in the segment at offset `arg`.
    Link = 4,
}

/// How a page record's payload holds the block.
pub mod page_codec {
    pub const RAW: u8 = 0;
    pub const ZSTD: u8 = 1;
    /// The block is all zeroes, and the payload empty.
    pub const ZERO: u8 = 2;
}

/// How a chunk's base extent holds its blocks. Every one of them gives back exactly the bytes
/// that were written.
pub mod base_codec {
    pub const NONE: u8 = 0;
    /// A zstd frame: which blocks are there, then those blocks.
    pub const ZSTD: u8 = 1;
    /// The page-aware codec in `crate::codec`.
    pub const STRUCT: u8 = 2;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecHeader {
    pub kind: RecKind,
    pub codec: u8,
    /// Payload bytes, before the padding to a multiple of eight.
    pub len: u32,
    pub seq: u64,
    pub arg: u64,
    pub payload_crc: u32,
}

impl RecHeader {
    /// Bytes the record takes in the log.
    pub fn span(&self) -> usize {
        REC_HDR + (self.len as usize).next_multiple_of(8)
    }

    pub fn encode(&self, uuid: &[u8; 16]) -> [u8; REC_HDR] {
        let mut buf = [0u8; REC_HDR];
        buf[0..2].copy_from_slice(&REC_MAGIC.to_le_bytes());
        buf[2] = self.kind as u8;
        buf[3] = self.codec;
        buf[4..8].copy_from_slice(&self.len.to_le_bytes());
        buf[8..16].copy_from_slice(&self.seq.to_le_bytes());
        buf[16..24].copy_from_slice(&self.arg.to_le_bytes());
        buf[24..28].copy_from_slice(&self.payload_crc.to_le_bytes());
        let sum = crc(&[uuid, &buf[..28]]);
        buf[28..32].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    /// None unless `buf` starts with a record header written for this container. The checksum
    /// covers the container's id, so a record left over from another file, or from space that
    /// belonged to an earlier one, isn't taken for one of its own.
    pub fn decode(buf: &[u8], uuid: &[u8; 16]) -> Option<Self> {
        if buf.len() < REC_HDR || u16_at(buf, 0) != REC_MAGIC {
            return None;
        }
        if crc(&[uuid, &buf[..28]]) != u32_at(buf, 28) {
            return None;
        }
        let kind = match buf[2] {
            1 => RecKind::Page,
            2 => RecKind::Seal,
            3 => RecKind::Size,
            4 => RecKind::Link,
            _ => return None,
        };
        Some(RecHeader {
            kind,
            codec: buf[3],
            len: u32_at(buf, 4),
            seq: u64_at(buf, 8),
            arg: u64_at(buf, 16),
            payload_crc: u32_at(buf, 24),
        })
    }
}

/// Where a chunk's blocks are, apart from the ones still in the log.
///
/// A block is looked for in the log first, then in the overlay, then in the base.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkEntry {
    /// Every block of the chunk that had been written when the base was made.
    pub base_off: u64,
    pub base_len: u32,
    pub base_crc: u32,
    /// The blocks rewritten since, when it was cheaper to set them aside than to redo the base.
    pub over_off: u64,
    pub over_len: u32,
    pub over_crc: u32,
    /// The sequence number of the seal record that set this entry.
    pub seal_seq: u64,
    /// Block versions up to this sequence number are in the base or the overlay: their log
    /// records are no longer needed.
    pub covers: u64,
    pub base_codec: u8,
    /// When not zero, only the chunk's first `cut` blocks count: the file was cut short there
    /// after the base and the overlay were made, and what they hold past it is gone.
    pub cut: u16,
}

impl ChunkEntry {
    pub fn is_empty(&self) -> bool {
        self.base_len == 0 && self.over_len == 0
    }

    pub fn encode(&self) -> [u8; ENTRY_SIZE] {
        let mut buf = [0u8; ENTRY_SIZE];
        buf[0..8].copy_from_slice(&self.base_off.to_le_bytes());
        buf[8..12].copy_from_slice(&self.base_len.to_le_bytes());
        buf[12..16].copy_from_slice(&self.base_crc.to_le_bytes());
        buf[16..24].copy_from_slice(&self.over_off.to_le_bytes());
        buf[24..28].copy_from_slice(&self.over_len.to_le_bytes());
        buf[28..32].copy_from_slice(&self.over_crc.to_le_bytes());
        buf[32..40].copy_from_slice(&self.seal_seq.to_le_bytes());
        buf[40..48].copy_from_slice(&self.covers.to_le_bytes());
        buf[48] = self.base_codec;
        buf[50..52].copy_from_slice(&self.cut.to_le_bytes());
        buf
    }

    pub fn decode(buf: &[u8]) -> Self {
        ChunkEntry {
            base_off: u64_at(buf, 0),
            base_len: u32_at(buf, 8),
            base_crc: u32_at(buf, 12),
            over_off: u64_at(buf, 16),
            over_len: u32_at(buf, 24),
            over_crc: u32_at(buf, 28),
            seal_seq: u64_at(buf, 32),
            covers: u64_at(buf, 40),
            base_codec: buf[48],
            cut: u16_at(buf, 50),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superblock_round_trips_and_rejects_damage() {
        let sb = Superblock {
            block_size: 4096,
            chunk_blocks: 256,
            seg_size: 1 << 20,
            generation: 7,
            uuid: [9; 16],
            head_off: DATA_START,
            head_seq: 42,
            logical_size: 123 * 4096,
            synced_seq: 40,
            table: vec![TablePtr { off: 1 << 21, crc: 77 }, TablePtr { off: 1 << 22, crc: 78 }],
        };
        let mut buf = sb.encode();
        assert_eq!(Superblock::decode(&buf).unwrap(), Some(sb));
        buf[100] ^= 1;
        assert_eq!(Superblock::decode(&buf).unwrap(), None);
        assert_eq!(Superblock::decode(&vec![0u8; SB_SIZE]).unwrap(), None);
    }

    #[test]
    fn publish_round_trips_and_rejects_damage() {
        let publish = Publish {
            change: 3,
            tail_seg: DATA_START,
            tail_pos: 4096,
            ckpt: 2,
            next_seq: 99,
            epoch: 4,
            head_seq: 17,
            logical_size: 8192,
        };
        let mut buf = publish.encode();
        assert_eq!(Publish::decode(&buf), Some(publish));
        buf[20] ^= 0x80;
        assert_eq!(Publish::decode(&buf), None);
        assert_eq!(Publish::decode(&[0u8; PUB_SIZE]), None);
    }

    #[test]
    fn record_header_is_tied_to_its_container() {
        let header = RecHeader {
            kind: RecKind::Page,
            codec: page_codec::ZSTD,
            len: 1001,
            seq: 5,
            arg: 77,
            payload_crc: 0xDEAD_BEEF,
        };
        let uuid = [3u8; 16];
        let buf = header.encode(&uuid);
        assert_eq!(RecHeader::decode(&buf, &uuid), Some(header));
        assert_eq!(RecHeader::decode(&buf, &[4u8; 16]), None);
        assert_eq!(header.span(), REC_HDR + 1008);
    }

    #[test]
    fn chunk_entry_round_trips() {
        let entry = ChunkEntry {
            base_off: 1 << 33,
            base_len: 30_000,
            base_crc: 1,
            over_off: 1 << 20,
            over_len: 500,
            over_crc: 2,
            seal_seq: 1000,
            covers: 999,
            base_codec: base_codec::STRUCT,
            cut: 200,
        };
        assert_eq!(ChunkEntry::decode(&entry.encode()), entry);
        assert!(ChunkEntry::default().is_empty());
    }
}
