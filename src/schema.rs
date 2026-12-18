//! What a database's tables and indexes are, asked of SQLite itself.

use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr;

use libsqlite3_sys as ffi;

use crate::codec::Hints;
use crate::codec::model::Hint;
use crate::codec::page::{INDEX_INTERIOR, INDEX_LEAF, TABLE_LEAF};
use crate::error::{Error, Result};

/// An open SQLite connection, closed when dropped.
pub struct Db(*mut ffi::sqlite3);

// A connection may be used from any one thread at a time, which owning it ensures
unsafe impl Send for Db {}

impl Db {
    /// Opens `name` (a path, or a URI) with the given `SQLITE_OPEN_*` flags and VFS.
    pub fn open(name: &str, flags: c_int, vfs: Option<&str>) -> Result<Db> {
        let name = CString::new(name).map_err(|_| Error::Sqlite(ffi::SQLITE_MISUSE))?;
        let vfs = vfs.map(|vfs| CString::new(vfs).expect("VFS names have no NUL"));
        let mut db = ptr::null_mut();
        // SAFETY: the strings are NUL-terminated and outlive the call
        let rc = unsafe {
            ffi::sqlite3_open_v2(
                name.as_ptr(),
                &mut db,
                flags | ffi::SQLITE_OPEN_URI,
                vfs.as_ref().map_or(ptr::null(), |vfs| vfs.as_ptr()),
            )
        };
        let db = Db(db);
        if rc != ffi::SQLITE_OK {
            let ext = if !db.0.is_null() {
                // SAFETY: `db.0` is the failed handle returned by `sqlite3_open_v2`.
                unsafe { ffi::sqlite3_extended_errcode(db.0) }
            } else {
                rc
            };
            return Err(Error::Sqlite(ext));
        }
        // SAFETY: the connection is open
        unsafe {
            ffi::sqlite3_extended_result_codes(db.0, 1);
            ffi::sqlite3_busy_timeout(db.0, 5000);
        }
        Ok(db)
    }

    pub fn handle(&self) -> *mut ffi::sqlite3 {
        self.0
    }

    pub fn query(&self, sql: &str, params: &[&str], each: impl FnMut(&Row)) -> Result<()> {
        // SAFETY: the connection is open for as long as `self` is
        unsafe { query(self.0, sql, params, each) }
    }
}

impl Drop for Db {
    fn drop(&mut self) {
        // SAFETY: the handle came from sqlite3_open_v2, which wants it closed even if opening failed
        unsafe { ffi::sqlite3_close(self.0) };
    }
}

/// A row of a result.
pub struct Row(*mut ffi::sqlite3_stmt);

impl Row {
    pub fn text(&self, col: c_int) -> Option<String> {
        // SAFETY: the statement is on a row, and the text is copied before it steps again
        unsafe {
            let text = ffi::sqlite3_column_text(self.0, col);
            if text.is_null() { None } else { Some(CStr::from_ptr(text as *const c_char).to_string_lossy().into_owned()) }
        }
    }

    pub fn int(&self, col: c_int) -> i64 {
        // SAFETY: the statement is on a row
        unsafe { ffi::sqlite3_column_int64(self.0, col) }
    }
}

/// Runs `sql` with text parameters, calling `each` for every row.
///
/// # Safety
/// `db` must be an open connection that no other thread is using.
pub unsafe fn query(db: *mut ffi::sqlite3, sql: &str, params: &[&str], mut each: impl FnMut(&Row)) -> Result<()> {
    let mut stmt = ptr::null_mut();
    // SAFETY: the SQL is given with its length; the connection is open
    let rc = unsafe { ffi::sqlite3_prepare_v2(db, sql.as_ptr() as *const c_char, sql.len() as c_int, &mut stmt, ptr::null_mut()) };
    if rc != ffi::SQLITE_OK {
        return Err(Error::Sqlite(rc));
    }
    for (i, param) in params.iter().enumerate() {
        // SAFETY: SQLITE_TRANSIENT makes SQLite copy the text
        unsafe {
            ffi::sqlite3_bind_text(stmt, i as c_int + 1, param.as_ptr() as *const c_char, param.len() as c_int, ffi::SQLITE_TRANSIENT())
        };
    }
    let rc = loop {
        // SAFETY: the statement was prepared above
        match unsafe { ffi::sqlite3_step(stmt) } {
            ffi::SQLITE_ROW => each(&Row(stmt)),
            rc => break rc,
        }
    };
    // SAFETY: the statement is finalized once
    unsafe { ffi::sqlite3_finalize(stmt) };
    if rc == ffi::SQLITE_DONE { Ok(()) } else { Err(Error::Sqlite(rc)) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    pub name: String,
    /// The declared type, upper case.
    pub decl: String,
    /// Its place in the primary key, from one, or zero.
    pub pk: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Index {
    pub name: String,
    /// True if only some rows are in it, or it is over expressions: then what is in it depends
    /// on values in ways that can't be told from here.
    pub opaque: bool,
    /// The table's columns it holds.
    pub cols: Vec<String>,
    /// How many values each of its entries has.
    pub width: usize,
    /// True if it is the table itself: the primary key of a `WITHOUT ROWID` table.
    pub is_table: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub name: String,
    pub without_rowid: bool,
    pub strict: bool,
    pub sql: String,
    /// In the order they are declared.
    pub cols: Vec<Column>,
    /// True if some columns are generated or hidden, so stored rows don't follow `cols`.
    pub hidden: bool,
    pub indexes: Vec<Index>,
    /// Columns that refer to other tables' rows.
    pub foreign: Vec<String>,
    /// Foreign keys of one column: the column, the table it points into, and the column there
    /// (none when the key is declared against the table alone, which means its primary key).
    pub refs: Vec<(String, String, Option<String>)>,
}

impl Table {
    /// The columns in the order rows are stored with, if that is certain: as declared, which
    /// for a `WITHOUT ROWID` table needs the key's columns to be declared first and in order.
    pub fn stored(&self) -> Option<&[Column]> {
        if self.hidden {
            return None;
        }
        if self.without_rowid {
            let keys = self.cols.iter().filter(|col| col.pk > 0).count();
            let leading = self.cols.iter().take(keys).enumerate().all(|(i, col)| col.pk as usize == i + 1);
            if !leading {
                return None;
            }
        }
        Some(&self.cols)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Schema {
    /// Goes up whenever the schema changes; also at byte 40 of the database file.
    pub cookie: u32,
    pub tables: Vec<Table>,
}

impl Schema {
    /// Reads the main database's schema.
    ///
    /// # Safety
    /// `db` must be an open connection that no other thread is using.
    pub unsafe fn read(db: *mut ffi::sqlite3) -> Result<Schema> {
        // SAFETY: as the caller promises, for every query below
        let run = |sql: &str, params: &[&str], each: &mut dyn FnMut(&Row)| unsafe { query(db, sql, params, each) };
        let mut schema = Schema::default();
        run("PRAGMA main.schema_version", &[], &mut |row| schema.cookie = row.int(0) as u32)?;
        run(
            "SELECT l.name, l.wr, l.strict, coalesce(m.sql, '') FROM pragma_table_list l \
             LEFT JOIN main.sqlite_master m ON m.type = 'table' AND m.name = l.name \
             WHERE l.schema = 'main' AND l.type IN ('table', 'shadow') ORDER BY l.name",
            &[],
            &mut |row| {
                schema.tables.push(Table {
                    name: row.text(0).unwrap_or_default(),
                    without_rowid: row.int(1) != 0,
                    strict: row.int(2) != 0,
                    sql: row.text(3).unwrap_or_default(),
                    cols: Vec::new(),
                    hidden: false,
                    indexes: Vec::new(),
                    foreign: Vec::new(),
                    refs: Vec::new(),
                })
            },
        )?;
        for table in &mut schema.tables {
            let name = table.name.clone();
            run("SELECT name, type, pk, hidden FROM pragma_table_xinfo(?1) ORDER BY cid", &[&name], &mut |row| {
                table.hidden |= row.int(3) != 0;
                table.cols.push(Column {
                    name: row.text(0).unwrap_or_default(),
                    decl: row.text(1).unwrap_or_default().to_ascii_uppercase(),
                    pk: row.int(2) as u32,
                });
            })?;
            let mut indexes: Vec<(String, bool, bool)> = Vec::new();
            run("SELECT name, partial, origin FROM pragma_index_list(?1)", &[&name], &mut |row| {
                indexes.push((row.text(0).unwrap_or_default(), row.int(1) != 0, row.text(2).as_deref() == Some("pk")));
            })?;
            for (index, partial, is_pk) in indexes {
                let mut entry =
                    Index { name: index.clone(), opaque: partial, cols: Vec::new(), width: 0, is_table: is_pk && table.without_rowid };
                run("SELECT cid, name FROM pragma_index_xinfo(?1)", &[&index], &mut |row| {
                    entry.width += 1;
                    match (row.int(0), row.text(1)) {
                        // An expression
                        (-2, _) => entry.opaque = true,
                        (cid, Some(col)) if cid >= 0 => entry.cols.push(col),
                        _ => {}
                    }
                })?;
                table.indexes.push(entry);
            }
            let mut parts: Vec<(i64, String, String, Option<String>)> = Vec::new();
            run("SELECT id, \"from\", \"table\", \"to\" FROM pragma_foreign_key_list(?1)", &[&name], &mut |row| {
                table.foreign.extend(row.text(1));
                parts.push((row.int(0), row.text(1).unwrap_or_default(), row.text(2).unwrap_or_default(), row.text(3)));
            })?;
            for (id, from, to_table, to) in &parts {
                if parts.iter().filter(|part| part.0 == *id).count() == 1 {
                    table.refs.push((from.clone(), to_table.clone(), to.clone()));
                }
            }
        }
        Ok(schema)
    }

    /// Column names for the codec, for the tables whose pages can be told by how many columns
    /// their rows have.
    pub fn hints(&self) -> Hints {
        let mut hints = Hints::default();
        let mut seen: Vec<(u8, usize)> = Vec::new();
        for table in &self.tables {
            let Some(cols) = table.stored() else { continue };
            let kinds: &[u8] = if table.without_rowid { &[INDEX_LEAF, INDEX_INTERIOR] } else { &[TABLE_LEAF] };
            for kind in kinds {
                let key = (*kind, cols.len());
                if seen.contains(&key) {
                    hints.classes.remove(&key);
                    continue;
                }
                seen.push(key);
                hints.classes.insert(key, Hint::new(cols.iter().map(|col| col.name.clone()).collect()));
            }
        }
        // A column that holds row ids of another table whose pages can be told
        for table in &self.tables {
            let Some(cols) = table.stored() else { continue };
            let link = table.refs.iter().find_map(|(from, to_table, to)| {
                let parent = self.tables.iter().find(|parent| parent.name.eq_ignore_ascii_case(to_table) && !parent.without_rowid)?;
                let parent_cols = parent.stored()?;
                let mut keys = parent_cols.iter().filter(|col| col.pk > 0);
                let (Some(id), None) = (keys.next(), keys.next()) else { return None };
                // Only INTEGER PRIMARY KEY is the row id itself
                if id.decl != "INTEGER" || to.as_ref().is_some_and(|to| !to.eq_ignore_ascii_case(&id.name)) {
                    return None;
                }
                let class = (TABLE_LEAF, parent_cols.len());
                let col = cols.iter().position(|col| col.name.eq_ignore_ascii_case(from))?;
                hints.classes.contains_key(&class).then_some((col as u16, class))
            });
            let kinds: &[u8] = if table.without_rowid { &[INDEX_LEAF, INDEX_INTERIOR] } else { &[TABLE_LEAF] };
            for kind in kinds {
                if let Some(hint) = hints.classes.get_mut(&(*kind, cols.len())) {
                    // The class is this table's alone, or it would have been taken out above
                    hint.link = link.filter(|(_, class)| *class != (*kind, cols.len()));
                }
            }
        }
        hints
    }
}
