//! Decoded chunk extents, kept around because reading one block of a chunk decodes all of it.

use std::sync::Arc;

/// The blocks an extent holds, decoded.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Blocks {
    /// For each block of the chunk, where it is in `data` (in blocks), or `ABSENT`.
    slots: Vec<u16>,
    data: Vec<u8>,
    block_size: usize,
}

const ABSENT: u16 = u16::MAX;

impl Blocks {
    pub fn new(chunk_blocks: usize, block_size: usize) -> Self {
        Blocks { slots: vec![ABSENT; chunk_blocks], data: Vec::new(), block_size }
    }

    pub fn get(&self, index: usize) -> Option<&[u8]> {
        let slot = *self.slots.get(index)? as usize;
        if slot == ABSENT as usize {
            return None;
        }
        Some(&self.data[slot * self.block_size..(slot + 1) * self.block_size])
    }

    /// Sets a block, replacing what was there.
    pub fn set(&mut self, index: usize, block: &[u8]) {
        debug_assert_eq!(block.len(), self.block_size);
        let slot = self.slots[index] as usize;
        if slot != ABSENT as usize {
            self.data[slot * self.block_size..(slot + 1) * self.block_size].copy_from_slice(block);
            return;
        }
        self.slots[index] = (self.data.len() / self.block_size) as u16;
        self.data.extend_from_slice(block);
    }

    pub fn count(&self) -> usize {
        self.slots.iter().filter(|slot| **slot != ABSENT).count()
    }

    pub fn chunk_blocks(&self) -> usize {
        self.slots.len()
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// The blocks that are there, lowest first.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &[u8])> {
        (0..self.slots.len()).filter_map(|index| Some((index, self.get(index)?)))
    }

    /// Which blocks are there (a bit each, lowest block in the lowest bit), then those blocks
    /// in order.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.slots.len().div_ceil(8)];
        for (index, block) in self.iter() {
            out[index / 8] |= 1 << (index % 8);
            out.extend_from_slice(block);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8], chunk_blocks: usize, block_size: usize) -> Option<Self> {
        let map = chunk_blocks.div_ceil(8);
        let (bitmap, mut rest) = bytes.split_at_checked(map)?;
        let mut blocks = Blocks::new(chunk_blocks, block_size);
        for index in 0..chunk_blocks {
            if bitmap[index / 8] & (1 << (index % 8)) != 0 {
                let (block, tail) = rest.split_at_checked(block_size)?;
                blocks.set(index, block);
                rest = tail;
            }
        }
        rest.is_empty().then_some(blocks)
    }
}

/// What an extent is known by: where it is, how long, and its checksum. Space is reused, so
/// the place alone could name a later extent.
pub type Key = (u64, u32, u32);

/// The last few extents decoded, most recently used last.
pub struct Cache {
    entries: Vec<(Key, Arc<Blocks>)>,
    capacity: usize,
}

impl Cache {
    pub fn new(capacity: usize) -> Self {
        Cache { entries: Vec::new(), capacity: capacity.max(1) }
    }

    pub fn get(&mut self, key: Key) -> Option<Arc<Blocks>> {
        let at = self.entries.iter().position(|(have, _)| *have == key)?;
        let entry = self.entries.remove(at);
        let blocks = entry.1.clone();
        self.entries.push(entry);
        Some(blocks)
    }

    pub fn put(&mut self, key: Key, blocks: Arc<Blocks>) {
        self.entries.retain(|(have, _)| *have != key);
        if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push((key, blocks));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_round_trip_through_bytes() {
        let mut blocks = Blocks::new(20, 4);
        blocks.set(3, &[1, 2, 3, 4]);
        blocks.set(17, &[5, 6, 7, 8]);
        blocks.set(3, &[9, 9, 9, 9]);
        assert_eq!(blocks.count(), 2);
        assert_eq!(blocks.get(3), Some(&[9u8, 9, 9, 9][..]));
        assert_eq!(blocks.get(4), None);
        let bytes = blocks.to_bytes();
        assert_eq!(bytes.len(), 3 + 8);
        let back = Blocks::from_bytes(&bytes, 20, 4).unwrap();
        assert_eq!(back.get(3), blocks.get(3));
        assert_eq!(back.get(17), blocks.get(17));
        assert_eq!(back.count(), 2);
        assert!(Blocks::from_bytes(&bytes[..bytes.len() - 1], 20, 4).is_none());
        assert!(Blocks::from_bytes(&[bytes.as_slice(), &[0]].concat(), 20, 4).is_none());
    }

    #[test]
    fn cache_drops_the_least_recently_used() {
        let mut cache = Cache::new(2);
        cache.put((1, 10, 0), Arc::new(Blocks::new(1, 1)));
        cache.put((2, 10, 0), Arc::new(Blocks::new(1, 1)));
        assert!(cache.get((1, 10, 0)).is_some());
        cache.put((3, 10, 0), Arc::new(Blocks::new(1, 1)));
        assert!(cache.get((2, 10, 0)).is_none());
        assert!(cache.get((1, 10, 0)).is_some());
        assert!(cache.get((3, 10, 0)).is_some());
        assert!(cache.get((3, 10, 1)).is_none());
    }
}
