//! SQLite b-tree pages, taken apart into rows and put back together.
//!
//! Handled are the pages that hold whole rows: table leaves, and the leaves and interior
//! pages of index b-trees (which is also how `WITHOUT ROWID` tables are stored); and the
//! interior pages of table b-trees, which hold a row id and the page below it per cell. A
//! page with a row that spills onto overflow pages, or anything else, is left to the caller
//! as bytes.

pub const TABLE_LEAF: u8 = 0x0D;
pub const INDEX_LEAF: u8 = 0x0A;
pub const INDEX_INTERIOR: u8 = 0x02;
pub const TABLE_INTERIOR: u8 = 0x05;

/// What a stored value is, which also says how many bytes it takes. The numbers below ten
/// are SQLite's own serial types.
pub mod kind {
    pub const NULL: u8 = 0;
    pub const INT1: u8 = 1;
    pub const INT2: u8 = 2;
    pub const INT3: u8 = 3;
    pub const INT4: u8 = 4;
    pub const INT6: u8 = 5;
    pub const INT8: u8 = 6;
    pub const FLOAT: u8 = 7;
    pub const ZERO: u8 = 8;
    pub const ONE: u8 = 9;
    pub const TEXT: u8 = 10;
    pub const BLOB: u8 = 11;
    pub const COUNT: u8 = 12;

    pub fn is_int(kind: u8) -> bool {
        matches!(kind, INT1..=INT8 | ZERO | ONE)
    }

    pub fn is_bytes(kind: u8) -> bool {
        kind == TEXT || kind == BLOB
    }
}

/// One value of a row. `bits` is the integer for the integer kinds, the float's bits for
/// [`kind::FLOAT`], and for text and blobs where the bytes are in the arena: the offset in
/// the high half and the length in the low half.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Val {
    pub kind: u8,
    pub bits: u64,
}

impl Val {
    pub const NULL: Val = Val { kind: kind::NULL, bits: 0 };

    pub fn int(value: i64) -> Val {
        Val { kind: int_kind(value), bits: value as u64 }
    }

    /// A number as SQLite stores it in a `REAL` column: as an integer when it is one and
    /// takes fewer than eight bytes that way.
    pub fn real(value: f64) -> Val {
        // Above this an integer takes eight bytes, and SQLite keeps the float
        const LIMIT: f64 = 140_737_488_355_328.0;
        if value.abs() < LIMIT && value == value.trunc() {
            return Val::int(value as i64);
        }
        Val { kind: kind::FLOAT, bits: value.to_bits() }
    }

    pub fn bytes(kind: u8, offset: usize, len: usize) -> Val {
        Val { kind, bits: (offset as u64) << 32 | len as u64 }
    }

    pub fn span(&self) -> std::ops::Range<usize> {
        let offset = (self.bits >> 32) as usize;
        offset..offset + (self.bits & 0xFFFF_FFFF) as usize
    }

    /// The value as a float if it is a number.
    pub fn number(&self) -> Option<f64> {
        match self.kind {
            kind::FLOAT => Some(f64::from_bits(self.bits)),
            k if kind::is_int(k) => Some(self.bits as i64 as f64),
            _ => None,
        }
    }
}

/// The kind SQLite gives an integer: the fewest bytes that hold it.
pub fn int_kind(value: i64) -> u8 {
    let mag = if value < 0 { !value } else { value } as u64;
    match mag {
        0..=127 if value == 0 => kind::ZERO,
        0..=127 if value == 1 => kind::ONE,
        0..=127 => kind::INT1,
        128..=32767 => kind::INT2,
        32768..=8_388_607 => kind::INT3,
        8_388_608..=2_147_483_647 => kind::INT4,
        2_147_483_648..=140_737_488_355_327 => kind::INT6,
        _ => kind::INT8,
    }
}

fn int_len(kind: u8) -> usize {
    match kind {
        kind::INT1 => 1,
        kind::INT2 => 2,
        kind::INT3 => 3,
        kind::INT4 => 4,
        kind::INT6 => 6,
        kind::INT8 | kind::FLOAT => 8,
        _ => 0,
    }
}

pub fn read_varint(buf: &[u8], at: usize) -> Option<(u64, usize)> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *buf.get(at + i)?;
        value = (value << 7) | (byte & 0x7F) as u64;
        if byte < 0x80 {
            return Some((value, i + 1));
        }
    }
    Some(((value << 8) | *buf.get(at + 8)? as u64, 9))
}

pub fn varint_len(value: u64) -> usize {
    match value {
        0..=0x7F => 1,
        _ if value >> 56 != 0 => 9,
        _ => (64 - value.leading_zeros() as usize).div_ceil(7),
    }
}

pub fn write_varint(out: &mut Vec<u8>, value: u64) {
    if value >> 56 != 0 {
        for i in 0..8 {
            out.push(0x80 | (value >> (57 - 7 * i)) as u8);
        }
        out.push(value as u8);
        return;
    }
    let len = varint_len(value);
    for i in (0..len).rev() {
        let group = (value >> (7 * i)) as u8 & 0x7F;
        out.push(if i == 0 { group } else { group | 0x80 });
    }
}

/// A cell of a parsed page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    /// Where the cell is in the page.
    pub at: std::ops::Range<usize>,
    /// The page below, for interior pages.
    pub left_child: u32,
    /// For table pages: the row's id, or on an interior page the highest id below the cell.
    pub rowid: i64,
    /// Where the row's record is in the page. Empty on a table's interior pages.
    pub payload: std::ops::Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub kind: u8,
    /// For interior pages.
    pub right_child: u32,
    /// In key order.
    pub cells: Vec<Cell>,
    /// True if [`build_page`] gives these very bytes back from the cells: the cells are packed
    /// against the end in order and nothing else is in the page.
    pub packed: bool,
}

fn header_len(kind: u8) -> usize {
    if matches!(kind, INDEX_INTERIOR | TABLE_INTERIOR) { 12 } else { 8 }
}

/// The most payload bytes a cell holds before the rest goes to overflow pages.
fn max_local(kind: u8, usable: usize) -> usize {
    if kind == TABLE_LEAF { usable - 35 } else { (usable - 12) * 64 / 255 - 23 }
}

/// Takes a page apart. None if it isn't one of the handled kinds, isn't well formed, or has a
/// row that continues on overflow pages.
pub fn parse(page: &[u8]) -> Option<Page> {
    let size = page.len();
    if !(512..=65536).contains(&size) {
        return None;
    }
    let kind = page[0];
    if !matches!(kind, TABLE_LEAF | INDEX_LEAF | INDEX_INTERIOR | TABLE_INTERIOR) {
        return None;
    }
    let u16_at = |at: usize| u16::from_be_bytes([page[at], page[at + 1]]) as usize;
    let first_free = u16_at(1);
    let count = u16_at(3);
    let content = match u16_at(5) {
        0 => 65536,
        start => start,
    };
    let fragments = page[7];
    let header = header_len(kind);
    let right_child = if header == 12 { u32::from_be_bytes(page[8..12].try_into().unwrap()) } else { 0 };
    let pointers_end = header + 2 * count;
    if pointers_end > size || content > size || content < pointers_end {
        return None;
    }
    let limit = max_local(kind, size);
    let mut cells = Vec::with_capacity(count);
    let mut packed = first_free == 0 && fragments == 0;
    let mut expect_end = size;
    for i in 0..count {
        let start = u16_at(header + 2 * i);
        if start < content {
            return None;
        }
        let mut at = start;
        let mut left_child = 0;
        if header == 12 {
            left_child = u32::from_be_bytes(page.get(at..at + 4)?.try_into().unwrap());
            at += 4;
        }
        let (payload_len, n) = if kind == TABLE_INTERIOR { (0, 0) } else { read_varint(page, at)? };
        at += n;
        let mut rowid = 0;
        if matches!(kind, TABLE_LEAF | TABLE_INTERIOR) {
            let (value, n) = read_varint(page, at)?;
            rowid = value as i64;
            at += n;
        }
        if payload_len > limit as u64 {
            return None;
        }
        let end = at + payload_len as usize;
        if end > size {
            return None;
        }
        packed &= end == expect_end;
        expect_end = start;
        cells.push(Cell { at: start..end, left_child, rowid, payload: at..end });
    }
    packed &= content == expect_end && page[pointers_end..content].iter().all(|byte| *byte == 0);
    Some(Page { kind, right_child, cells, packed })
}

/// Reads a record into values, the bytes of text and blobs going to `arena`. Returns how many
/// columns it has, or None if it isn't a well formed record.
pub fn parse_record(payload: &[u8], vals: &mut Vec<Val>, arena: &mut Vec<u8>) -> Option<usize> {
    let (header_len, n) = read_varint(payload, 0)?;
    let header_len = usize::try_from(header_len).ok()?;
    if header_len > payload.len() || header_len < n {
        return None;
    }
    let mut type_at = n;
    let mut body_at = header_len;
    let mut count = 0;
    while type_at < header_len {
        let (serial, n) = read_varint(payload, type_at)?;
        type_at += n;
        if type_at > header_len {
            return None;
        }
        let val = match serial {
            0 => Val::NULL,
            1..=7 => {
                let kind = serial as u8;
                let len = int_len(kind);
                let bytes = payload.get(body_at..body_at + len)?;
                body_at += len;
                let mut value = if bytes[0] & 0x80 != 0 { u64::MAX } else { 0 };
                for byte in bytes {
                    value = (value << 8) | *byte as u64;
                }
                Val { kind, bits: value }
            }
            8 => Val { kind: kind::ZERO, bits: 0 },
            9 => Val { kind: kind::ONE, bits: 1 },
            10 | 11 => return None,
            _ => {
                let len = usize::try_from((serial - 12) / 2).ok()?;
                let bytes = payload.get(body_at..body_at.checked_add(len)?)?;
                body_at += len;
                let val = Val::bytes(if serial & 1 == 1 { kind::TEXT } else { kind::BLOB }, arena.len(), len);
                arena.extend_from_slice(bytes);
                val
            }
        };
        vals.push(val);
        count += 1;
    }
    (body_at == payload.len()).then_some(count)
}

fn serial_type(val: &Val) -> u64 {
    match val.kind {
        kind::TEXT => 13 + 2 * (val.bits & 0xFFFF_FFFF),
        kind::BLOB => 12 + 2 * (val.bits & 0xFFFF_FFFF),
        other => other as u64,
    }
}

/// Writes a row's record the way SQLite does.
pub fn build_record(vals: &[Val], arena: &[u8], out: &mut Vec<u8>) {
    let types: usize = vals.iter().map(|val| varint_len(serial_type(val))).sum();
    // The header's length counts the bytes of the length itself
    let mut header = types + 1;
    if header > 127 {
        header = types + varint_len(types as u64);
        if varint_len(header as u64) > varint_len(types as u64) {
            header += 1;
        }
    }
    write_varint(out, header as u64);
    for val in vals {
        write_varint(out, serial_type(val));
    }
    for val in vals {
        match val.kind {
            kind::TEXT | kind::BLOB => out.extend_from_slice(&arena[val.span()]),
            kind => {
                let len = int_len(kind);
                out.extend_from_slice(&val.bits.to_be_bytes()[8 - len..]);
            }
        }
    }
}

/// Lays cells out in a page the way a freshly filled page has them: packed against the end,
/// first cell last, nothing in between. `add` is called for each cell in key order with the
/// buffer to append the record to.
pub struct PageBuilder {
    kind: u8,
    size: usize,
    right_child: u32,
    /// Cells back to front: each new cell is put before the ones already there.
    cells: Vec<u8>,
    starts: Vec<u16>,
    scratch: Vec<u8>,
}

impl PageBuilder {
    pub fn new(kind: u8, size: usize, right_child: u32) -> Self {
        PageBuilder { kind, size, right_child, cells: Vec::new(), starts: Vec::new(), scratch: Vec::new() }
    }

    /// Adds the next cell. False if the page is full, or the row is too big for a cell. A
    /// table's interior pages take no record.
    pub fn add(&mut self, left_child: u32, rowid: i64, record: &[u8]) -> bool {
        if record.len() > max_local(self.kind, self.size) || (self.kind == TABLE_INTERIOR && !record.is_empty()) {
            return false;
        }
        self.scratch.clear();
        if header_len(self.kind) == 12 {
            self.scratch.extend_from_slice(&left_child.to_be_bytes());
        }
        if self.kind != TABLE_INTERIOR {
            write_varint(&mut self.scratch, record.len() as u64);
        }
        if matches!(self.kind, TABLE_LEAF | TABLE_INTERIOR) {
            write_varint(&mut self.scratch, rowid as u64);
        }
        let used = self.cells.len() + self.scratch.len() + record.len();
        if header_len(self.kind) + 2 * (self.starts.len() + 1) + used > self.size {
            return false;
        }
        // Kept reversed so the page can be filled from its end
        self.cells.extend(record.iter().rev());
        self.cells.extend(self.scratch.iter().rev());
        self.starts.push((self.size - used) as u16);
        true
    }

    pub fn finish(self, page: &mut [u8]) {
        debug_assert_eq!(page.len(), self.size);
        page.fill(0);
        let content = self.size - self.cells.len();
        page[0] = self.kind;
        page[3..5].copy_from_slice(&(self.starts.len() as u16).to_be_bytes());
        page[5..7].copy_from_slice(&(content as u16).to_be_bytes());
        let header = header_len(self.kind);
        if header == 12 {
            page[8..12].copy_from_slice(&self.right_child.to_be_bytes());
        }
        for (i, start) in self.starts.iter().enumerate() {
            page[header + 2 * i..header + 2 * i + 2].copy_from_slice(&start.to_be_bytes());
        }
        for (to, from) in page[content..].iter_mut().zip(self.cells.iter().rev()) {
            *to = *from;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints_are_sqlites() {
        for (value, bytes) in [
            (0u64, vec![0u8]),
            (127, vec![0x7F]),
            (128, vec![0x81, 0x00]),
            (16383, vec![0xFF, 0x7F]),
            (16384, vec![0x81, 0x80, 0x00]),
            ((1 << 56) - 1, vec![0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F]),
            (1 << 56, vec![0x80, 0xC0, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x00]),
            (u64::MAX, vec![0xFF; 9]),
        ] {
            let mut out = Vec::new();
            write_varint(&mut out, value);
            assert_eq!(out, bytes, "{value}");
            assert_eq!(varint_len(value), bytes.len());
            assert_eq!(read_varint(&out, 0), Some((value, bytes.len())));
        }
    }

    #[test]
    fn integers_get_the_kind_sqlite_gives_them() {
        for (value, kind) in [
            (0i64, kind::ZERO),
            (1, kind::ONE),
            (-1, kind::INT1),
            (127, kind::INT1),
            (-128, kind::INT1),
            (128, kind::INT2),
            (-129, kind::INT2),
            (32767, kind::INT2),
            (32768, kind::INT3),
            (8_388_607, kind::INT3),
            (8_388_608, kind::INT4),
            (2_147_483_647, kind::INT4),
            (-2_147_483_648, kind::INT4),
            (2_147_483_648, kind::INT6),
            (140_737_488_355_327, kind::INT6),
            (140_737_488_355_328, kind::INT8),
            (i64::MIN, kind::INT8),
        ] {
            assert_eq!(int_kind(value), kind, "{value}");
        }
        assert_eq!(Val::real(3.0), Val { kind: kind::INT1, bits: 3 });
        assert_eq!(Val::real(-0.0), Val { kind: kind::ZERO, bits: 0 });
        assert_eq!(Val::real(0.5).kind, kind::FLOAT);
        assert_eq!(Val::real(140_737_488_355_328.0).kind, kind::FLOAT);
        assert_eq!(Val::real(f64::INFINITY).kind, kind::FLOAT);
    }

    #[test]
    fn records_and_pages_rebuild_to_the_same_bytes() {
        let mut arena = b"hello".to_vec();
        let rows: Vec<Vec<Val>> = vec![
            vec![Val::NULL, Val::int(5), Val::real(1.5), Val::bytes(kind::TEXT, 0, 5), Val::int(-70000)],
            vec![Val::NULL, Val::int(1 << 40), Val::real(-2.0), Val::bytes(kind::BLOB, 1, 3), Val::int(0)],
        ];
        for page_kind in [TABLE_LEAF, INDEX_LEAF, INDEX_INTERIOR] {
            let mut builder = PageBuilder::new(page_kind, 1024, 77);
            for (i, row) in rows.iter().enumerate() {
                let mut record = Vec::new();
                build_record(row, &arena, &mut record);
                assert!(builder.add(40 + i as u32, 1000 + i as i64, &record));
            }
            let mut page = vec![0xAAu8; 1024];
            builder.finish(&mut page);
            let parsed = parse(&page).unwrap();
            assert!(parsed.packed);
            assert_eq!(parsed.kind, page_kind);
            assert_eq!(parsed.cells.len(), 2);
            for (i, cell) in parsed.cells.iter().enumerate() {
                let mut vals = Vec::new();
                let at = arena.len();
                assert_eq!(parse_record(&page[cell.payload.clone()], &mut vals, &mut arena), Some(5));
                assert_eq!(vals[1], rows[i][1]);
                assert_eq!(vals[2], rows[i][2]);
                assert_eq!(vals[3].kind, rows[i][3].kind);
                assert_eq!(arena[vals[3].span()], arena[rows[i][3].span()]);
                assert!(vals[3].span().start >= at);
                if page_kind == TABLE_LEAF {
                    assert_eq!(cell.rowid, 1000 + i as i64);
                }
                if page_kind == INDEX_INTERIOR {
                    assert_eq!(cell.left_child, 40 + i as u32);
                    assert_eq!(parsed.right_child, 77);
                }
            }
            // Anything out of place and the page no longer counts as packed
            let mut dirty = page.clone();
            dirty[100] = 1;
            assert!(!parse(&dirty).unwrap().packed);
        }
    }
}
