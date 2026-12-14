//! The page-aware chunk codec: a chunk's pages taken apart into rows, the rows coded column by
//! column against predictions, and put back together byte for byte.
//!
//! A coded chunk is:
//!
//! ```text
//! version
//! length, range-coded part: which pages there are and how each is laid out, which indexes
//!                           have their interior rows among their leaf rows, then per class
//!                           of rows how it is coded and the rows themselves
//! length, zstd part:        the pages that weren't taken apart, whole
//! length, length, zstd part: text and blob bytes
//! ```
//!
//! Lengths are LEB128. Decoding needs nothing but the chunk. [`encode_chunk`] never changes
//! what a chunk holds: it is exact, whatever it is given.

pub mod model;
pub mod page;
pub mod rc;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::container::cache::Blocks;
use crate::error::{Error, Result};
use model::{ClassDesc, Hint, Hist, Lits, Pairs, Parents, Place, ResModel, Table, Tally, code_residual, code_rows, plan, stream_keys};
use page::{INDEX_INTERIOR, INDEX_LEAF, PageBuilder, TABLE_INTERIOR, TABLE_LEAF, Val, build_record, parse, parse_record};
use rc::{Coder, Counting, Decoder, Encoder, Prob};

const VERSION: u8 = 2;
const KINDS: [u8; 4] = [TABLE_LEAF, INDEX_LEAF, INDEX_INTERIOR, TABLE_INTERIOR];
const RAW_LEVEL: i32 = 9;

/// What the encoder is told about the database's tables, to code them better. Nothing in it
/// is needed to decode.
#[derive(Debug, Default)]
pub struct Hints {
    /// By page kind and number of columns.
    pub classes: HashMap<(u8, usize), Hint>,
    /// What earlier chunks found out about each class, and how many chunks have used it.
    memos: Mutex<HashMap<(u8, usize), (Arc<Pairs>, u32)>>,
}

/// Chunks that go by what one chunk found before another looks afresh. One: every chunk looks
/// for itself. Sharing saved a tenth of the time to code, and made the result depend on which
/// of the chunks being coded at once came first, by up to 5 % in size.
const MEMO_USES: u32 = 1;

/// Where a coded chunk's bytes went.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// A key whose rows are to be counted on their own as well.
    pub split: Option<u32>,
    pub pages: usize,
    pub raw_pages: usize,
    /// Bytes of the range-coded part that say which pages there are and how they are laid out.
    pub layout_bytes: f64,
    pub raw_bytes: usize,
    pub lit_bytes: usize,
    pub classes: Vec<ClassReport>,
}

#[derive(Clone, Debug, Default)]
pub struct ClassReport {
    pub kind: u8,
    pub ncols: usize,
    pub rows: usize,
    pub desc_bits: f64,
    pub tally: Tally,
    /// How the class's rows were coded, in the first chunk that had any.
    pub plan: Option<ClassDesc>,
}

impl Report {
    /// Adds another chunk's numbers to these.
    pub fn add(&mut self, other: &Report) {
        self.pages += other.pages;
        self.raw_pages += other.raw_pages;
        self.layout_bytes += other.layout_bytes;
        self.raw_bytes += other.raw_bytes;
        self.lit_bytes += other.lit_bytes;
        for class in &other.classes {
            match self.classes.iter_mut().find(|have| have.kind == class.kind && have.ncols == class.ncols) {
                Some(have) => {
                    have.rows += class.rows;
                    have.desc_bits += class.desc_bits;
                    have.tally.ids += class.tally.ids;
                    have.tally.split_rows += class.tally.split_rows;
                    for (a, b) in have.tally.cols.iter_mut().zip(&class.tally.cols) {
                        *a += *b;
                    }
                    for (a, b) in have.tally.split_cols.iter_mut().zip(&class.tally.split_cols) {
                        *a += *b;
                    }
                }
                None => self.classes.push(class.clone()),
            }
        }
    }
}

/// How a page that was taken apart is put back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Layout {
    kind: u8,
    ncols: usize,
    ncells: usize,
    right_child: u32,
}

struct PageModels {
    present: [Prob; 2],
    structured: [Prob; 2],
    kind: [Prob; 4],
    same_cols: [Prob; 4],
    cols: [usize; 4],
    cells: [(ResModel, Hist); 4],
    cell_counts: [i64; 4],
}

impl PageModels {
    fn new() -> Self {
        PageModels {
            present: [Prob::default(); 2],
            structured: [Prob::default(); 2],
            kind: [Prob::default(); 4],
            same_cols: [Prob::default(); 4],
            cols: [0; 4],
            cells: std::array::from_fn(|_| (ResModel::new(), Hist::started())),
            cell_counts: [0; 4],
        }
    }
}

/// Codes which blocks of the chunk are there and how each is laid out. `given` is what to
/// write, by block; the same comes back when reading.
fn code_layouts<C: Coder>(
    c: &mut C,
    chunk_blocks: usize,
    block_size: usize,
    given: &[Option<Option<Layout>>],
) -> Result<Vec<Option<Option<Layout>>>> {
    let mut m = PageModels::new();
    let mut out = Vec::with_capacity(chunk_blocks);
    let (mut was_present, mut was_structured) = (false, false);
    for index in 0..chunk_blocks {
        let given = given.get(index).copied().flatten();
        let present = c.bit(&mut m.present[was_present as usize], given.is_some());
        was_present = present;
        if !present {
            out.push(None);
            continue;
        }
        let given = given.flatten();
        let structured = c.bit(&mut m.structured[was_structured as usize], given.is_some());
        was_structured = structured;
        if !structured {
            out.push(Some(None));
            continue;
        }
        let given = given.unwrap_or(Layout { kind: TABLE_LEAF, ncols: 0, ncells: 0, right_child: 0 });
        let which = KINDS.iter().position(|kind| *kind == given.kind).unwrap_or(0);
        let which = c.tree(&mut m.kind, 2, which as u32) as usize;
        let ncols = if c.bit(&mut m.same_cols[which], given.ncols != m.cols[which]) {
            c.raw(given.ncols as u64, 16) as usize
        } else {
            m.cols[which]
        };
        m.cols[which] = ncols;
        let (model, hist) = &mut m.cells[which];
        let level = hist.level();
        let r = code_residual(c, model, hist, level, 2, (given.ncells as i64).wrapping_sub(m.cell_counts[which]));
        let ncells = m.cell_counts[which].wrapping_add(r);
        m.cell_counts[which] = ncells;
        let right_child = if matches!(KINDS[which], INDEX_INTERIOR | TABLE_INTERIOR) { c.raw(given.right_child as u64, 32) as u32 } else { 0 };
        // Every value takes at least a byte of its page
        if ncols == 0 || ncells <= 0 || (ncells as u64).saturating_mul(ncols as u64) > block_size as u64 {
            return Err(Error::corrupt("a chunk has a page with more rows than fit"));
        }
        out.push(Some(Some(Layout { kind: KINDS[which], ncols, ncells: ncells as usize, right_child })));
    }
    Ok(out)
}

/// Builds a page from rows. False if they don't fit. A table's interior page has for each
/// row one value, the row id its cell holds.
fn build_page<'a>(
    layout: &Layout,
    rows: impl Iterator<Item = (u32, i64, &'a [Val])>,
    arena: &[u8],
    record: &mut Vec<u8>,
    out: &mut [u8],
) -> bool {
    let mut builder = PageBuilder::new(layout.kind, out.len(), layout.right_child);
    for (left_child, rowid, vals) in rows {
        record.clear();
        let rowid = if layout.kind == TABLE_INTERIOR {
            vals[0].bits as i64
        } else {
            build_record(vals, arena, record);
            rowid
        };
        if !builder.add(left_child, rowid, record) {
            return false;
        }
    }
    builder.finish(out);
    true
}

/// Takes a page apart into its class's table if it is one that comes back exactly.
fn absorb(block: &[u8], tables: &mut Vec<Table>, scratch: &mut Table, record: &mut Vec<u8>, rebuilt: &mut Vec<u8>) -> Option<Layout> {
    let parsed = parse(block)?;
    if !parsed.packed || parsed.cells.is_empty() {
        return None;
    }
    scratch.vals.clear();
    scratch.arena.clear();
    let mut ncols = 0;
    for (i, cell) in parsed.cells.iter().enumerate() {
        if parsed.kind == TABLE_INTERIOR {
            scratch.vals.push(Val::int(cell.rowid));
            ncols = 1;
            continue;
        }
        let count = parse_record(&block[cell.payload.clone()], &mut scratch.vals, &mut scratch.arena)?;
        if count == 0 || (i > 0 && count != ncols) {
            return None;
        }
        ncols = count;
    }
    let layout = Layout { kind: parsed.kind, ncols, ncells: parsed.cells.len(), right_child: parsed.right_child };
    // Only if the rows give the page back, byte for byte
    rebuilt.resize(block.len(), 0);
    let rows = parsed.cells.iter().zip(scratch.vals.chunks(ncols)).map(|(cell, vals)| (cell.left_child, cell.rowid, vals));
    if !build_page(&layout, rows, &scratch.arena, record, rebuilt) || rebuilt[..] != *block {
        return None;
    }
    let at = match tables.iter().position(|table| table.kind == layout.kind && table.ncols == ncols) {
        Some(at) => at,
        None => {
            tables.push(Table::new(layout.kind, ncols));
            tables.len() - 1
        }
    };
    let table = &mut tables[at];
    let base = table.arena.len();
    table.arena.extend_from_slice(&scratch.arena);
    table.vals.extend(scratch.vals.iter().map(|val| match page::kind::is_bytes(val.kind) {
        true => Val::bytes(val.kind, val.span().start + base, val.span().len()),
        false => *val,
    }));
    for cell in &parsed.cells {
        match layout.kind {
            TABLE_LEAF => table.rowids.push(cell.rowid),
            INDEX_INTERIOR | TABLE_INTERIOR => table.lefts.push(cell.left_child),
            _ => {}
        }
    }
    table.rows += layout.ncells;
    Some(layout)
}

/// An index's leaf rows with the rows of its interior pages put among them where they belong
/// by key, which is where they are predicted best: an interior row is the row between two
/// leaves. `page_of` says which interior page each interior row is from. None if the rows
/// aren't in an order that the first two columns give as whole numbers.
fn fold(leaf: &Table, inner: &Table, page_of: &[usize]) -> Option<Table> {
    let ncols = leaf.ncols;
    let key = |table: &Table, row: usize| -> Option<(i64, i64)> {
        let vals = table.row(row);
        let whole = |val: &Val| page::kind::is_int(val.kind).then_some(val.bits as i64);
        Some((whole(&vals[0])?, if ncols > 1 { whole(&vals[1])? } else { 0 }))
    };
    let leaf_keys: Vec<(i64, i64)> = (0..leaf.rows).map(|row| key(leaf, row)).collect::<Option<_>>()?;
    let inner_keys: Vec<(i64, i64)> = (0..inner.rows).map(|row| key(inner, row)).collect::<Option<_>>()?;
    // Leaves come in key order. Interior pages needn't, one being above the others, but each
    // page's own rows do, and that order is what gives them back to their pages.
    let mut order: Vec<usize> = (0..inner.rows).collect();
    order.sort_by_key(|row| inner_keys[*row]);
    let sorted = leaf_keys.windows(2).all(|pair| pair[0] < pair[1])
        && order.windows(2).all(|pair| inner_keys[pair[0]] < inner_keys[pair[1]])
        && (1..inner.rows).all(|row| page_of[row] != page_of[row - 1] || inner_keys[row - 1] < inner_keys[row]);
    if !sorted {
        return None;
    }
    let mut folded = Table::new(INDEX_LEAF, ncols);
    folded.folded = true;
    folded.rows = leaf.rows + inner.rows;
    folded.arena.extend_from_slice(&leaf.arena);
    folded.arena.extend_from_slice(&inner.arena);
    let (mut l, mut i) = (0, 0);
    while l < leaf.rows || i < inner.rows {
        let from_inner = if l == leaf.rows {
            true
        } else if i == inner.rows {
            false
        } else if leaf_keys[l] == inner_keys[order[i]] {
            return None;
        } else {
            inner_keys[order[i]] < leaf_keys[l]
        };
        if from_inner {
            let row = order[i];
            i += 1;
            folded.vals.extend(inner.row(row).iter().map(|val| match page::kind::is_bytes(val.kind) {
                true => Val::bytes(val.kind, val.span().start + leaf.arena.len(), val.span().len()),
                false => *val,
            }));
            folded.inner.push(1 + page_of[row] as u16);
            folded.lefts.push(inner.lefts[row]);
        } else {
            folded.vals.extend_from_slice(leaf.row(l));
            l += 1;
            folded.inner.push(0);
        }
    }
    Some(folded)
}

/// Codes which index leaf classes have their interior class's rows folded in: one bit for
/// each leaf class that has an interior class, in order. `classes` are the classes' page
/// kinds and columns; `given` says which interior classes are folded, when writing. What
/// comes back is, for each class, the class its rows are folded into.
fn code_folds<C: Coder>(c: &mut C, classes: &[(u8, usize)], given: &[bool]) -> Vec<Option<usize>> {
    let mut into = vec![None; classes.len()];
    for (leaf, (kind, ncols)) in classes.iter().enumerate() {
        if *kind != INDEX_LEAF {
            continue;
        }
        if let Some(inner) = classes.iter().position(|class| *class == (INDEX_INTERIOR, *ncols)) {
            if c.raw(given.get(inner).copied().unwrap_or(false) as u64, 1) != 0 {
                into[inner] = Some(leaf);
            }
        }
    }
    into
}

/// Which interior page each row of an index's interior class is from, counting the class's
/// pages as they come, and how many such pages there are.
fn inner_pages(layouts: &[Option<Option<Layout>>], ncols: usize) -> (Vec<usize>, usize) {
    let mut page_of = Vec::new();
    let mut pages = 0;
    for layout in layouts.iter().flatten().flatten() {
        if layout.kind == INDEX_INTERIOR && layout.ncols == ncols {
            page_of.extend(std::iter::repeat_n(pages, layout.ncells));
            pages += 1;
        }
    }
    (page_of, pages)
}

fn put_len(out: &mut Vec<u8>, mut len: usize) {
    loop {
        let byte = (len & 0x7F) as u8;
        len >>= 7;
        out.push(if len == 0 { byte } else { byte | 0x80 });
        if len == 0 {
            return;
        }
    }
}

fn take_len(raw: &[u8], at: &mut usize) -> Result<usize> {
    let mut len = 0usize;
    for shift in (0..35).step_by(7) {
        let byte = *raw.get(*at).ok_or_else(cut)?;
        *at += 1;
        len |= ((byte & 0x7F) as usize) << shift;
        if byte < 0x80 {
            return Ok(len);
        }
    }
    Err(cut())
}

fn take<'a>(raw: &'a [u8], at: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = at.checked_add(len).filter(|end| *end <= raw.len()).ok_or_else(cut)?;
    let bytes = &raw[*at..end];
    *at = end;
    Ok(bytes)
}

fn cut() -> Error {
    Error::corrupt("a coded chunk is cut short")
}

/// The order a chunk's classes are coded in: tables first, so that rows which belong to a
/// table's rows can go by them.
fn coding_order(classes: &[(u8, usize)]) -> Vec<usize> {
    let is_table = |at: &usize| classes[*at].0 == TABLE_LEAF;
    (0..classes.len()).filter(is_table).chain((0..classes.len()).filter(|at| !is_table(at))).collect()
}

/// Where the rows of the table a class links to are, worked out when first asked for.
/// None if that class isn't a table whose rows have been coded.
fn parent_streams<'a>(
    parent: usize,
    tables: &[Table],
    descs: &[Option<ClassDesc>],
    maps: &'a mut [Option<HashMap<i64, Place>>],
) -> Option<&'a HashMap<i64, Place>> {
    let (table, desc) = (tables.get(parent)?, descs.get(parent)?.as_ref()?);
    if table.kind != TABLE_LEAF {
        return None;
    }
    Some(maps[parent].get_or_insert_with(|| stream_keys(desc, table)))
}

/// A class's table to code, and with it the table its rows belong to rows of, to look at.
fn beside(tables: &mut [Table], at: usize, parent: Option<usize>) -> (&mut Table, Option<&Table>) {
    match parent {
        Some(parent) if parent < at && at < tables.len() => {
            let (before, rest) = tables.split_at_mut(at);
            (&mut rest[0], Some(&before[parent]))
        }
        Some(parent) if parent > at && parent < tables.len() => {
            let (before, rest) = tables.split_at_mut(parent);
            (&mut before[at], Some(&rest[0]))
        }
        _ => (&mut tables[at], None),
    }
}

fn write_classes<C: Coder>(
    c: &mut C,
    tables: &mut [Table],
    layouts: &[Option<Option<Layout>>],
    hints: Option<&Hints>,
    lits: &mut Lits,
    mut report: Option<&mut Report>,
) -> Result<()> {
    // Interior rows of an index go among its leaf rows where they can
    let classes: Vec<(u8, usize)> = tables.iter().map(|table| (table.kind, table.ncols)).collect();
    let mut gone = vec![false; tables.len()];
    for leaf in 0..tables.len() {
        let inner = classes.iter().position(|class| *class == (INDEX_INTERIOR, classes[leaf].1));
        let (INDEX_LEAF, Some(inner)) = (classes[leaf].0, inner) else { continue };
        let (page_of, pages) = inner_pages(layouts, classes[leaf].1);
        if pages >= u16::MAX as usize {
            continue;
        }
        if let Some(folded) = fold(&tables[leaf], &tables[inner], &page_of) {
            tables[leaf] = folded;
            gone[inner] = true;
        }
    }
    code_folds(c, &classes, &gone);

    let mut descs: Vec<Option<ClassDesc>> = vec![None; tables.len()];
    let mut maps: Vec<Option<HashMap<i64, Place>>> = vec![None; tables.len()];
    for at in coding_order(&classes) {
        if gone[at] {
            continue;
        }
        let key = (tables[at].kind, tables[at].ncols);
        let hint = hints.and_then(|hints| hints.classes.get(&key));
        // The table this class's rows belong to rows of, if it is in the chunk and coded
        let parent = hint.and_then(|hint| hint.link).and_then(|(_, class)| classes.iter().position(|have| *have == class));
        let parent = parent.filter(|parent| *parent != at && parent_streams(*parent, tables, &descs, &mut maps).is_some());
        let (table, theirs) = beside(tables, at, parent);
        let names = hint.and_then(|hint| hint.link).and_then(|(_, class)| hints?.classes.get(&class)).map_or(&[][..], |hint| &hint.names[..]);
        let linked = parent.and_then(|parent| {
            Some((parent as u16, Parents { rows: maps[parent].as_ref()?, table: theirs?, desc: descs[parent].as_ref()?, names }))
        });
        let known = hints.and_then(|hints| {
            let mut memos = hints.memos.lock().ok()?;
            let (pairs, uses) = memos.get_mut(&key)?;
            *uses += 1;
            (*uses % MEMO_USES != 0).then(|| pairs.clone())
        });
        let (desc, pairs) = plan(table, hint, known.as_deref(), linked);
        if let (None, Some(hints)) = (&known, hints) {
            if let Ok(mut memos) = hints.memos.lock() {
                let uses = memos.get(&key).map_or(0, |(_, uses)| *uses);
                memos.insert(key, (Arc::new(pairs), uses));
            }
        }
        let before = c.spent();
        desc.write(c);
        let desc_bits = c.spent() - before;
        let mut tally = Tally { split: report.as_deref().and_then(|report| report.split), ..Tally::default() };
        code_rows(c, &desc, table, lits, report.is_some().then_some(&mut tally), linked.map(|(_, parents)| parents))?;
        if let Some(report) = report.as_deref_mut() {
            report.classes.push(ClassReport { kind: table.kind, ncols: table.ncols, rows: table.rows, desc_bits, tally, plan: Some(desc.clone()) });
        }
        descs[at] = Some(desc);
    }
    Ok(())
}

/// Codes a chunk's blocks. With `report`, also says where the bytes went, which takes longer.
pub fn encode_chunk(blocks: &Blocks, hints: Option<&Hints>, mut report: Option<&mut Report>) -> Result<Vec<u8>> {
    let block_size = blocks.block_size();
    let mut tables: Vec<Table> = Vec::new();
    let mut layouts: Vec<Option<Option<Layout>>> = vec![None; blocks.chunk_blocks()];
    let mut raw_pages = Vec::new();
    let mut scratch = Table::default();
    let (mut record, mut rebuilt) = (Vec::new(), Vec::new());
    for (index, block) in blocks.iter() {
        let layout = absorb(block, &mut tables, &mut scratch, &mut record, &mut rebuilt);
        if layout.is_none() {
            raw_pages.extend_from_slice(block);
        }
        layouts[index] = Some(layout);
    }

    let mut lits = Lits::default();
    let coded = if let Some(report) = report.as_deref_mut() {
        let mut c = Counting { inner: Encoder::new(), bits: 0.0 };
        code_layouts(&mut c, blocks.chunk_blocks(), block_size, &layouts)?;
        report.pages += blocks.count();
        report.raw_pages += raw_pages.len() / block_size;
        report.layout_bytes += c.bits / 8.0;
        write_classes(&mut c, &mut tables, &layouts, hints, &mut lits, Some(report))?;
        c.inner.finish()
    } else {
        let mut c = Encoder::new();
        code_layouts(&mut c, blocks.chunk_blocks(), block_size, &layouts)?;
        write_classes(&mut c, &mut tables, &layouts, hints, &mut lits, None)?;
        c.finish()
    };

    let mut out = vec![VERSION];
    put_len(&mut out, coded.len());
    out.extend_from_slice(&coded);
    let raw = if raw_pages.is_empty() { Vec::new() } else { zstd::bulk::compress(&raw_pages, RAW_LEVEL)? };
    put_len(&mut out, raw.len());
    out.extend_from_slice(&raw);
    let text = if lits.buf.is_empty() { Vec::new() } else { zstd::bulk::compress(&lits.buf, RAW_LEVEL)? };
    put_len(&mut out, lits.buf.len());
    put_len(&mut out, text.len());
    out.extend_from_slice(&text);
    if let Some(report) = report {
        report.raw_bytes += raw.len();
        report.lit_bytes += text.len();
    }
    Ok(out)
}

/// Gives back the blocks [`encode_chunk`] was given.
pub fn decode_chunk(raw: &[u8], chunk_blocks: usize, block_size: usize) -> Result<Blocks> {
    if raw.first() != Some(&VERSION) {
        return Err(Error::corrupt("a coded chunk is of a version this build can't read"));
    }
    let mut at = 1;
    let len = take_len(raw, &mut at)?;
    let coded = take(raw, &mut at, len)?;
    let len = take_len(raw, &mut at)?;
    let raw_part = take(raw, &mut at, len)?;
    let text_len = take_len(raw, &mut at)?;
    let len = take_len(raw, &mut at)?;
    let text_part = take(raw, &mut at, len)?;
    if at != raw.len() || text_len > chunk_blocks * block_size {
        return Err(cut());
    }

    let mut c = Decoder::new(coded);
    let layouts = code_layouts(&mut c, chunk_blocks, block_size, &[])?;
    let raw_count = layouts.iter().filter(|layout| **layout == Some(None)).count();
    let unzip = |part: &[u8], len: usize| -> Result<Vec<u8>> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let bytes = zstd::bulk::decompress(part, len).map_err(|e| Error::corrupt(format!("a coded chunk doesn't decompress: {e}")))?;
        if bytes.len() != len { Err(cut()) } else { Ok(bytes) }
    };
    let raw_pages = unzip(raw_part, raw_count * block_size)?;
    let mut lits = Lits { buf: unzip(text_part, text_len)?, pos: 0 };

    // The classes, in the order their first pages come
    let mut tables: Vec<Table> = Vec::new();
    for layout in layouts.iter().flatten().flatten() {
        match tables.iter_mut().find(|table| table.kind == layout.kind && table.ncols == layout.ncols) {
            Some(table) => table.rows += layout.ncells,
            None => {
                let mut table = Table::new(layout.kind, layout.ncols);
                table.rows = layout.ncells;
                tables.push(table);
            }
        }
    }
    let classes: Vec<(u8, usize)> = tables.iter().map(|table| (table.kind, table.ncols)).collect();
    let into = code_folds(&mut c, &classes, &[]);
    let mut descs: Vec<Option<ClassDesc>> = vec![None; tables.len()];
    let mut maps: Vec<Option<HashMap<i64, Place>>> = vec![None; tables.len()];
    for at in coding_order(&classes) {
        if into[at].is_some() {
            continue;
        }
        let (kind, ncols, rows) = (tables[at].kind, tables[at].ncols, tables[at].rows);
        tables[at] = match into.iter().position(|leaf| *leaf == Some(at)) {
            Some(inner) => Table::blank_folded(ncols, rows, tables[inner].rows),
            None => Table::blank(kind, ncols, rows),
        };
        let desc = ClassDesc::read(&mut c, ncols)?;
        let parent = match desc.link {
            Some(link) => {
                let parent = link.parent as usize;
                let streams = if parent == at { None } else { parent_streams(parent, &tables, &descs, &mut maps) };
                streams.ok_or_else(|| Error::corrupt("a coded chunk's rows follow a table it doesn't have"))?;
                Some(parent)
            }
            None => None,
        };
        let (table, theirs) = beside(&mut tables, at, parent);
        let parents = parent.and_then(|parent| {
            Some(Parents { rows: maps[parent].as_ref()?, table: theirs?, desc: descs[parent].as_ref()?, names: &[] })
        });
        code_rows(&mut c, &desc, table, &mut lits, None, parents)?;
        descs[at] = Some(desc);
    }
    if !c.sound() {
        return Err(cut());
    }
    // Where each page's rows are. A folded table's rows are found by what they are: its leaf
    // rows in the order they come, and each interior page's rows likewise, with the page
    // below each.
    let mut rows_of: Vec<Vec<Vec<u32>>> = vec![Vec::new(); tables.len()];
    let mut lefts_of: Vec<Vec<u32>> = vec![Vec::new(); tables.len()];
    for (inner, leaf) in into.iter().enumerate() {
        let Some(leaf) = *leaf else { continue };
        let table = &tables[leaf];
        let pages = inner_pages(&layouts, table.ncols).1;
        let mut rows = vec![Vec::new(); pages + 1];
        let mut lefts = vec![0u32; table.rows];
        let mut next_left = 0;
        for (row, page) in table.inner.iter().enumerate() {
            rows.get_mut(*page as usize).ok_or_else(|| Error::corrupt("a coded chunk's index rows are from pages it doesn't have"))?.push(row as u32);
            if *page != 0 {
                lefts[row] = table.lefts[next_left];
                next_left += 1;
            }
        }
        rows_of[leaf] = rows;
        lefts_of[leaf] = lefts;
        let _ = inner;
    }

    let mut blocks = Blocks::new(chunk_blocks, block_size);
    let mut block = vec![0u8; block_size];
    let mut record = Vec::new();
    // By class: the next row, or for a folded interior class the next page
    let mut next = vec![0usize; tables.len()];
    let mut next_raw = 0;
    let misfit = || Error::corrupt("a coded chunk's rows don't fit their page");
    for (index, layout) in layouts.iter().enumerate() {
        match layout {
            None => continue,
            Some(None) => {
                block.copy_from_slice(&raw_pages[next_raw..next_raw + block_size]);
                next_raw += block_size;
            }
            Some(Some(layout)) => {
                let at = classes.iter().position(|class| *class == (layout.kind, layout.ncols)).expect("every laid out page has a class");
                let built = if let Some(leaf) = into[at] {
                    // An interior page of a folded index
                    next[at] += 1;
                    let (table, picked) = (&tables[leaf], &rows_of[leaf][next[at]]);
                    if picked.len() != layout.ncells {
                        return Err(misfit());
                    }
                    let rows = picked.iter().map(|row| (lefts_of[leaf][*row as usize], 0, table.row(*row as usize)));
                    build_page(layout, rows, &table.arena, &mut record, &mut block)
                } else if tables[at].folded {
                    let (table, picked) = (&tables[at], &rows_of[at][0]);
                    let picked = picked.get(next[at]..next[at] + layout.ncells).ok_or_else(misfit)?;
                    next[at] += layout.ncells;
                    let rows = picked.iter().map(|row| (0, 0, table.row(*row as usize)));
                    build_page(layout, rows, &table.arena, &mut record, &mut block)
                } else {
                    let table = &tables[at];
                    let first = next[at];
                    next[at] += layout.ncells;
                    let rows = (first..first + layout.ncells).map(|row| {
                        let rowid = table.rowids.get(row).copied().unwrap_or(0);
                        let left = table.lefts.get(row).copied().unwrap_or(0);
                        (left, rowid, table.row(row))
                    });
                    build_page(layout, rows, &table.arena, &mut record, &mut block)
                };
                if !built {
                    return Err(misfit());
                }
            }
        }
        blocks.set(index, &block);
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use page::kind;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn check(blocks: &Blocks) -> usize {
        let coded = encode_chunk(blocks, None, None).unwrap();
        let mut report = Report::default();
        let with_report = encode_chunk(blocks, None, Some(&mut report)).unwrap();
        assert_eq!(coded, with_report, "counting changed what was written");
        let back = decode_chunk(&coded, blocks.chunk_blocks(), blocks.block_size()).unwrap();
        assert!(back == *blocks, "blocks came back changed");
        coded.len()
    }

    /// A page of rows like a telemetry table's.
    fn row_page(rng: &mut StdRng, page_kind: u8, size: usize, first: i64, dirty: bool) -> Vec<u8> {
        let mut builder = PageBuilder::new(page_kind, size, 9);
        let mut record = Vec::new();
        for i in 0..rng.random_range(1..8) {
            let vals = [
                Val::NULL,
                Val::int((first + i) % 5),
                Val::real((first + i) as f64 * 0.01),
                Val::real(rng.random_range(0.0..90.0)),
                Val::real((rng.random_range(0.0..1.0f64) * 128.0).round() / 128.0),
                Val::int(rng.random_range(0..7)),
            ];
            record.clear();
            build_record(&vals, &[], &mut record);
            assert!(builder.add(3 + i as u32, first + i, &record));
        }
        let mut page = vec![0u8; size];
        builder.finish(&mut page);
        if dirty {
            // Left-over bytes in the unused middle, as SQLite leaves them
            page[size / 2] = 0x5A;
        }
        page
    }

    #[test]
    fn chunks_of_every_kind_of_page_come_back() {
        let mut rng = StdRng::seed_from_u64(21);
        for round in 0..40 {
            let size = [512usize, 1024, 4096][round % 3];
            let chunk_blocks = rng.random_range(1..40);
            let mut blocks = Blocks::new(chunk_blocks, size);
            let mut first = 1;
            for index in 0..chunk_blocks {
                let page = match rng.random_range(0..10) {
                    0 => continue,
                    1 => (0..size).map(|_| rng.random()).collect(),
                    2 => vec![0u8; size],
                    3 => row_page(&mut rng, TABLE_LEAF, size, first, true),
                    4 => row_page(&mut rng, INDEX_LEAF, size, first, false),
                    5 => row_page(&mut rng, INDEX_INTERIOR, size, first, false),
                    _ => row_page(&mut rng, TABLE_LEAF, size, first, false),
                };
                first += 8;
                blocks.set(index, &page);
            }
            check(&blocks);
        }
    }

    #[test]
    fn rows_cost_less_than_zstd_makes_them() {
        let mut rng = StdRng::seed_from_u64(22);
        let mut blocks = Blocks::new(64, 4096);
        let mut record = Vec::new();
        let mut row = 0i64;
        let mut speed = [40.0f64; 5];
        for index in 0..64 {
            let mut builder = PageBuilder::new(TABLE_LEAF, 4096, 0);
            loop {
                let car = (row % 5) as usize;
                speed[car] += rng.random_range(-0.3..0.3);
                let vals = [
                    Val::NULL,
                    Val::int(car as i64),
                    Val::real(row as f64 * 0.01),
                    Val::real((speed[car] * 128.0).round() / 128.0),
                    Val::real((speed[car] * 3.6 * 64.0).round() / 64.0),
                    Val::bytes(kind::TEXT, 0, 4),
                ];
                record.clear();
                build_record(&vals, b"abcd", &mut record);
                if !builder.add(0, row + 1, &record) {
                    break;
                }
                row += 1;
            }
            let mut page = vec![0u8; 4096];
            builder.finish(&mut page);
            blocks.set(index, &page);
        }
        let coded = check(&blocks);
        let zstd = zstd::bulk::compress(&blocks.to_bytes(), 19).unwrap().len();
        assert!(coded * 2 < zstd, "{coded} against zstd's {zstd}");
    }

    #[test]
    fn broken_chunks_are_refused_not_believed() {
        let mut rng = StdRng::seed_from_u64(23);
        let mut blocks = Blocks::new(8, 1024);
        for index in 0..8 {
            let page = row_page(&mut rng, TABLE_LEAF, 1024, 1 + index as i64 * 8, false);
            blocks.set(index, &page);
        }
        let coded = encode_chunk(&blocks, None, None).unwrap();
        for cut in 0..coded.len() {
            // Whatever comes of a cut chunk, it isn't a panic
            let _ = decode_chunk(&coded[..cut], 8, 1024);
        }
        for _ in 0..2000 {
            let mut broken = coded.clone();
            let at = rng.random_range(0..broken.len());
            broken[at] ^= 1 << rng.random_range(0..8);
            let _ = decode_chunk(&broken, 8, 1024);
        }
    }
}
