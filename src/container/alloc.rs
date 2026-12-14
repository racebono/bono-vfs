//! Which parts of the physical file are in use. Kept in memory only: it's rebuilt from the
//! container's metadata, which says where everything is.

use super::format::{DATA_START, LOCK_HOLE};
use std::collections::BTreeMap;

const ALIGN: u64 = 16;

/// The free ranges below `end`, the size the file needs to have.
#[derive(Debug)]
pub struct Allocator {
    /// Start of each free range, to its length. No two touch.
    free: BTreeMap<u64, u64>,
    end: u64,
}

impl Allocator {
    /// An allocator for a file where exactly `used` (offset, length) is taken.
    pub fn new(mut used: Vec<(u64, u64)>) -> Self {
        used.push((LOCK_HOLE.start, LOCK_HOLE.end - LOCK_HOLE.start));
        used.sort_unstable();
        let mut free = BTreeMap::new();
        let mut at = DATA_START;
        let mut last_real_end = DATA_START;
        for (off, len) in used {
            let (off, len) = (align_down(off), align_up(off + len) - align_down(off));
            if off > at {
                free.insert(at, off - at);
            }
            at = at.max(off + len);
            if off != LOCK_HOLE.start {
                last_real_end = last_real_end.max(off + len);
            }
        }
        // Past the last thing stored, the file just ends: the lock hole is only skipped over
        // once something is stored after it
        let end = last_real_end;
        free.retain(|off, len| {
            if *off >= end {
                return false;
            }
            *len = (*len).min(end - *off);
            true
        });
        Allocator { free, end }
    }

    /// The size the file needs to have to hold everything allocated.
    pub fn end(&self) -> u64 {
        self.end
    }

    pub fn free_bytes(&self) -> u64 {
        self.free.values().sum()
    }

    /// Takes `len` bytes: the lowest free range that fits, or the end of the file.
    pub fn alloc(&mut self, len: u64) -> u64 {
        let len = align_up(len.max(1));
        let found = self.free.iter().find(|(_, free)| **free >= len).map(|(off, free)| (*off, *free));
        if let Some((off, free)) = found {
            self.free.remove(&off);
            if free > len {
                self.free.insert(off + len, free - len);
            }
            return off;
        }
        // Nothing fits: grow the file, from the last free range if it reaches the end
        let mut off = self.end;
        if let Some((last, free)) = self.free.iter().next_back().map(|(o, f)| (*o, *f))
            && last + free == self.end
        {
            self.free.remove(&last);
            off = last;
        }
        if off < LOCK_HOLE.end && off + len > LOCK_HOLE.start {
            if LOCK_HOLE.start > off {
                self.free.insert(off, LOCK_HOLE.start - off);
            }
            off = LOCK_HOLE.end;
        }
        self.end = off + len;
        off
    }

    /// Takes every free range out, leaving the file's end where it is: what's free now can't be
    /// handed out until it's released again.
    pub fn take_free(&mut self) -> Vec<(u64, u64)> {
        std::mem::take(&mut self.free).into_iter().collect()
    }

    /// Gives back a range `alloc` returned (its length rounded as `alloc` rounded it).
    pub fn release(&mut self, off: u64, len: u64) {
        let (mut off, mut len) = (align_down(off), align_up(off + len.max(1)) - align_down(off));
        if let Some((prev, prev_len)) = self.free.range(..off).next_back().map(|(o, l)| (*o, *l))
            && prev + prev_len == off
        {
            self.free.remove(&prev);
            off = prev;
            len += prev_len;
        }
        if let Some(next_len) = self.free.remove(&(off + len)) {
            len += next_len;
        }
        self.free.insert(off, len);
        self.trim();
    }

    /// Drops free space at the very end, so the file can shrink to `end`.
    fn trim(&mut self) {
        loop {
            if self.end == LOCK_HOLE.end {
                // Nothing is stored past the lock hole any more
                self.end = LOCK_HOLE.start;
            }
            match self.free.iter().next_back().map(|(o, f)| (*o, *f)) {
                Some((last, free)) if last + free == self.end => {
                    self.free.remove(&last);
                    self.end = last.max(DATA_START);
                }
                _ => return,
            }
        }
    }

    /// Where `alloc` would put `len` bytes, if that is in free space rather than at the end.
    pub fn fit(&self, len: u64) -> Option<u64> {
        let len = align_up(len.max(1));
        self.free.iter().find(|(_, free)| **free >= len).map(|(off, _)| *off)
    }
}

fn align_up(n: u64) -> u64 {
    n.next_multiple_of(ALIGN)
}

fn align_down(n: u64) -> u64 {
    n / ALIGN * ALIGN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_the_lowest_gap_that_fits() {
        let mut alloc = Allocator::new(vec![(DATA_START, 1000), (DATA_START + 5000, 1000)]);
        // Used ranges are rounded out to multiples of 16
        assert_eq!(alloc.end(), DATA_START + 6000);
        assert_eq!(alloc.free_bytes(), 4992 - 1008);
        assert_eq!(alloc.fit(4500), None);
        assert_eq!(alloc.fit(100), Some(DATA_START + 1008));
        // Too big for the gap: goes to the end
        assert_eq!(alloc.alloc(4500), DATA_START + 6000);
        assert_eq!(alloc.alloc(100), DATA_START + 1008);
        assert_eq!(alloc.alloc(100), DATA_START + 1008 + 112);
    }

    #[test]
    fn released_space_merges_and_the_end_shrinks() {
        let mut alloc = Allocator::new(vec![]);
        let a = alloc.alloc(160);
        let b = alloc.alloc(160);
        let c = alloc.alloc(160);
        assert_eq!((a, b, c), (DATA_START, DATA_START + 160, DATA_START + 320));
        alloc.release(a, 160);
        alloc.release(b, 160);
        assert_eq!(alloc.free_bytes(), 320);
        assert_eq!(alloc.alloc(320), a);
        alloc.release(c, 160);
        assert_eq!(alloc.end(), DATA_START + 320);
        alloc.release(a, 320);
        assert_eq!(alloc.end(), DATA_START);
        assert_eq!(alloc.free_bytes(), 0);
    }

    #[test]
    fn nothing_is_stored_where_sqlite_locks() {
        let below = LOCK_HOLE.start - DATA_START - 4096;
        let mut alloc = Allocator::new(vec![(DATA_START, below)]);
        // Would straddle the hole: goes after it, and what's left before it stays free
        let off = alloc.alloc(8192);
        assert_eq!(off, LOCK_HOLE.end);
        assert_eq!(alloc.free_bytes(), 4096);
        assert_eq!(alloc.alloc(4096), LOCK_HOLE.start - 4096);
        alloc.release(off, 8192);
        assert_eq!(alloc.end(), LOCK_HOLE.start);

        // Rebuilt from what's used on both sides of the hole
        let alloc = Allocator::new(vec![(DATA_START, below), (LOCK_HOLE.end, 64)]);
        assert_eq!(alloc.end(), LOCK_HOLE.end + 64);
        assert_eq!(alloc.free_bytes(), 4096);
    }
}
