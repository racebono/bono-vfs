//! The VFS: how SQLite reads and writes containers.
//!
//! It sits on top of the VFS that was the default when it was registered (the "base"). A main
//! database file is stored as a container inside the file the base opens for it. Everything
//! else SQLite opens (rollback journals, write-ahead logs, temporary files), and any main
//! database that is already a plain SQLite file, is opened by the base as if this VFS weren't
//! there. Locks and shared memory for a container are the base's, on the container file.
//!
//! Open a database with `bvfs=off` in its URI to create or keep it as a plain file.

use crate::container::{Container, Options};
use crate::error::{Error, Result};
use crate::oslock::OsLock;
use crate::storage::Storage;
use libsqlite3_sys as ffi;
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The name the VFS is registered under.
pub const VFS_NAME: &str = "bvfs";

/// Registers the VFS with SQLite, as the default for every connection opened afterwards if
/// `make_default`. Call it before opening the databases it should handle; calling it again is
/// harmless.
pub fn register(make_default: bool) -> Result<()> {
    static VFS: OnceLock<usize> = OnceLock::new();
    let vfs = *VFS.get_or_init(|| {
        // SAFETY: SQLite hands out a pointer to a VFS that stays registered; its fields are
        // only read
        unsafe {
            let base = ffi::sqlite3_vfs_find(std::ptr::null());
            assert!(!base.is_null(), "SQLite has no default VFS");
            let mut vfs = *base;
            vfs.iVersion = vfs.iVersion.min(3);
            vfs.szOsFile = (HEADER + (*base).szOsFile as usize) as c_int;
            vfs.pNext = std::ptr::null_mut();
            vfs.zName = c"bvfs".as_ptr();
            vfs.pAppData = base.cast();
            vfs.xOpen = Some(x_open);
            vfs.xDelete = (*base).xDelete.map(|_| x_delete as _);
            vfs.xAccess = (*base).xAccess.map(|_| x_access as _);
            vfs.xFullPathname = (*base).xFullPathname.map(|_| x_full_pathname as _);
            vfs.xDlOpen = (*base).xDlOpen.map(|_| x_dl_open as _);
            vfs.xDlError = (*base).xDlError.map(|_| x_dl_error as _);
            vfs.xDlSym = (*base).xDlSym.map(|_| x_dl_sym as _);
            vfs.xDlClose = (*base).xDlClose.map(|_| x_dl_close as _);
            vfs.xRandomness = (*base).xRandomness.map(|_| x_randomness as _);
            vfs.xSleep = (*base).xSleep.map(|_| x_sleep as _);
            vfs.xCurrentTime = (*base).xCurrentTime.map(|_| x_current_time as _);
            vfs.xGetLastError = (*base).xGetLastError.map(|_| x_get_last_error as _);
            if vfs.iVersion >= 2 {
                vfs.xCurrentTimeInt64 = (*base).xCurrentTimeInt64.map(|_| x_current_time_int64 as _);
            }
            if vfs.iVersion >= 3 {
                vfs.xSetSystemCall = (*base).xSetSystemCall.map(|_| x_set_system_call as _);
                vfs.xGetSystemCall = (*base).xGetSystemCall.map(|_| x_get_system_call as _);
                vfs.xNextSystemCall = (*base).xNextSystemCall.map(|_| x_next_system_call as _);
            }
            Box::into_raw(Box::new(vfs)) as usize
        }
    });
    // SAFETY: the VFS is never freed
    let rc = unsafe { ffi::sqlite3_vfs_register(vfs as *mut ffi::sqlite3_vfs, make_default as c_int) };
    if rc == ffi::SQLITE_OK { Ok(()) } else { Err(Error::Sqlite(rc)) }
}

/// A container and what every handle on it in this process shares.
pub struct Shared {
    pub container: Container,
    pub path: String,
    /// On Unix, closing any fd on an inode cancels all POSIX `fcntl` locks in the process;
    /// caching the optimizer's fd here keeps it open until the last in-process VFS handle closes.
    #[cfg(unix)]
    storage_fd: Mutex<Option<Arc<std::fs::File>>>,
}

/// Opens a read-write [`crate::storage::SharedFileStorage`] for `shared`'s container path.
#[cfg(feature = "optimize")]
pub(crate) fn open_storage(shared: &Shared) -> Result<crate::storage::SharedFileStorage> {
    #[cfg(unix)]
    {
        let mut slot = shared.storage_fd.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(file) = slot.as_ref() {
            return Ok(crate::storage::SharedFileStorage(file.clone()));
        }
        let file = Arc::new(std::fs::OpenOptions::new().read(true).write(true).open(&shared.path)?);
        *slot = Some(file.clone());
        Ok(crate::storage::SharedFileStorage(file))
    }
    #[cfg(not(unix))]
    {
        let file = std::fs::OpenOptions::new().read(true).write(true).open(&shared.path)?;
        Ok(crate::storage::SharedFileStorage(Arc::new(file)))
    }
}

/// The containers open in this process, by the full path SQLite gave.
fn registry() -> &'static Mutex<HashMap<String, Weak<Shared>>> {
    static REGISTRY: OnceLock<Mutex<HashMap<String, Weak<Shared>>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

/// The container a connection in this process has open at `path`, as SQLite spells the path.
pub fn open_container(path: &str) -> Option<Arc<Shared>> {
    registry().lock().unwrap_or_else(|e| e.into_inner()).get(path)?.upgrade()
}

/// The physical file, through the base VFS's handle on it.
struct BaseStorage {
    file: *mut ffi::sqlite3_file,
    /// The flags SQLite gave the sync that is being carried out.
    sync_flags: Cell<c_int>,
}

impl BaseStorage {
    fn methods(&self) -> &ffi::sqlite3_io_methods {
        // SAFETY: the base file stays open for as long as this exists
        unsafe { &*(*self.file).pMethods }
    }
}

fn check(rc: c_int) -> Result<()> {
    if rc == ffi::SQLITE_OK { Ok(()) } else { Err(Error::Sqlite(rc)) }
}

impl Storage for BaseStorage {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<bool> {
        let read = self.methods().xRead.expect("a VFS reads");
        // SQLite counts bytes in an int
        const STEP: usize = 1 << 30;
        let mut done = 0;
        while done < buf.len() {
            let end = (done + STEP).min(buf.len());
            let part = &mut buf[done..end];
            // SAFETY: `part` is writable for its length
            let rc = unsafe { read(self.file, part.as_mut_ptr().cast(), part.len() as c_int, (off + done as u64) as i64) };
            done += part.len();
            match rc {
                ffi::SQLITE_OK => {}
                // The base has zeroed what it couldn't read of this part
                ffi::SQLITE_IOERR_SHORT_READ => {
                    buf[done..].fill(0);
                    return Ok(false);
                }
                rc => return Err(Error::Sqlite(rc)),
            }
        }
        Ok(true)
    }

    fn write_at(&self, mut off: u64, buf: &[u8]) -> Result<()> {
        let write = self.methods().xWrite.expect("a VFS writes");
        for part in buf.chunks(1 << 30) {
            // SAFETY: `part` is readable for its length
            check(unsafe { write(self.file, part.as_ptr().cast(), part.len() as c_int, off as i64) })?;
            off += part.len() as u64;
        }
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        let sync = self.methods().xSync.expect("a VFS syncs");
        // SAFETY: the file is open
        check(unsafe { sync(self.file, self.sync_flags.get()) })
    }

    fn size(&self) -> Result<u64> {
        let file_size = self.methods().xFileSize.expect("a VFS tells sizes");
        let mut size = 0i64;
        // SAFETY: the file is open and `size` is writable
        check(unsafe { file_size(self.file, &mut size) })?;
        Ok(size as u64)
    }

    fn truncate(&self, size: u64) -> Result<()> {
        let truncate = self.methods().xTruncate.expect("a VFS truncates");
        // SAFETY: the file is open
        check(unsafe { truncate(self.file, size as i64) })
    }
}

/// What SQLite's file handle starts with when the file is a container. The base's own handle
/// follows it in the same allocation, `HEADER` bytes in.
#[repr(C)]
struct Handle {
    file: ffi::sqlite3_file,
    inner: *mut Inner,
}

const HEADER: usize = size_of::<Handle>().next_multiple_of(16);

struct Inner {
    shared: Arc<Shared>,
    st: BaseStorage,
    /// SQLite said, in its last call on this handle, that it had finished copying pages out of
    /// the write-ahead log. If its next call cuts the file to size, it copied all of them.
    ckpt_done: Cell<bool>,
}

/// Runs a callback's body, turning a panic into an error code instead of unwinding into C.
fn guard(on_panic: c_int, body: impl FnOnce() -> c_int) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).unwrap_or(on_panic)
}

/// The code SQLite gets for an error, with `fallback` for plain I/O errors.
fn code(error: &Error, fallback: c_int) -> c_int {
    match error {
        Error::Sqlite(rc) => *rc,
        Error::Busy => ffi::SQLITE_BUSY,
        Error::NotAContainer => ffi::SQLITE_NOTADB,
        Error::Corrupt(what) => {
            log(ffi::SQLITE_IOERR_CORRUPTFS, &format!("bvfs: {what}"));
            ffi::SQLITE_IOERR_CORRUPTFS
        }
        Error::Io(e) if e.kind() == std::io::ErrorKind::StorageFull => ffi::SQLITE_FULL,
        Error::Io(e) => {
            log(fallback, &format!("bvfs: {e}"));
            fallback
        }
    }
}

fn log(code: c_int, message: &str) {
    if let Ok(message) = CString::new(message) {
        // SAFETY: the format takes one string
        unsafe { ffi::sqlite3_log(code, c"%s".as_ptr(), message.as_ptr()) };
    }
}

unsafe fn base_of(vfs: *mut ffi::sqlite3_vfs) -> *mut ffi::sqlite3_vfs {
    // SAFETY: `register` put the base there
    unsafe { (*vfs).pAppData.cast() }
}

unsafe fn base_file(file: *mut ffi::sqlite3_file) -> *mut ffi::sqlite3_file {
    // SAFETY: SQLite allocated `szOsFile` bytes, which is `HEADER` more than the base needs
    unsafe { file.cast::<u8>().add(HEADER).cast() }
}

unsafe fn inner<'a>(file: *mut ffi::sqlite3_file) -> &'a Inner {
    // SAFETY: only called on handles `x_open` set up as containers, before they're closed
    unsafe { &*(*file.cast::<Handle>()).inner }
}

/// True if the URI the database was opened with asks for a plain file.
unsafe fn wants_plain(name: *const c_char) -> bool {
    // SAFETY: `name` is a database filename from SQLite
    let value = unsafe { ffi::sqlite3_uri_parameter(name, c"bvfs".as_ptr()) };
    if value.is_null() {
        return false;
    }
    // SAFETY: a NUL-terminated string that outlives this call
    let value = unsafe { CStr::from_ptr(value) }.to_bytes().to_ascii_lowercase();
    matches!(value.as_slice(), b"off" | b"0" | b"no" | b"false" | b"plain")
}

/// How a container made by this open is laid out: `bvfs_chunk_kib` in the URI sets the size of
/// its chunks, which a container that exists already keeps as they are.
unsafe fn options_in(name: *const c_char) -> Options {
    let mut options = Options::default();
    // SAFETY: `name` is a database filename from SQLite
    let kib = unsafe { ffi::sqlite3_uri_int64(name, c"bvfs_chunk_kib".as_ptr(), 0) };
    if (64..=16384).contains(&kib) {
        options.chunk_bytes = kib as u32 * 1024;
    }
    options
}

/// The container in the file `st` reads, or None if the file is something else.
fn container_for(path: &str, st: &BaseStorage, options: Options) -> Result<Option<Arc<Shared>>> {
    if Container::is_plain_sqlite(st)? {
        return Ok(None);
    }
    let mut registry = registry().lock().unwrap_or_else(|e| e.into_inner());
    registry.retain(|_, shared| shared.strong_count() > 0);
    if let Some(shared) = registry.get(path).and_then(Weak::upgrade) {
        let cached = shared.container.uuid()?;
        let disk = Container::disk_uuid(st)?;
        if cached.is_some() && cached == disk {
            return Ok(Some(shared));
        }
    }
    match Container::open(st, Box::new(OsLock::new(path)), options) {
        Ok(container) => {
            let shared = Arc::new(Shared {
                container,
                path: path.to_owned(),
                #[cfg(unix)]
                storage_fd: Mutex::new(None),
            });
            registry.insert(path.to_owned(), Arc::downgrade(&shared));
            Ok(Some(shared))
        }
        Err(Error::NotAContainer) => Ok(None),
        Err(e) => Err(e),
    }
}

unsafe extern "C" fn x_open(
    vfs: *mut ffi::sqlite3_vfs,
    name: *const c_char,
    file: *mut ffi::sqlite3_file,
    flags: c_int,
    out_flags: *mut c_int,
) -> c_int {
    guard(ffi::SQLITE_CANTOPEN, || {
        // SAFETY: SQLite calls this with a handle of `szOsFile` bytes and a name that outlives
        // the handle; the base's functions get the base's own pointers
        unsafe {
            let base = base_of(vfs);
            let open = (*base).xOpen.expect("a VFS opens files");
            (*file).pMethods = std::ptr::null();
            let container = flags & ffi::SQLITE_OPEN_MAIN_DB != 0 && !name.is_null() && !wants_plain(name);
            if !container {
                return open(base, name, file, flags, out_flags);
            }
            let under = base_file(file);
            (*under).pMethods = std::ptr::null();
            let rc = open(base, name, under, flags, out_flags);
            if rc != ffi::SQLITE_OK {
                close_base(under);
                return rc;
            }
            let st = BaseStorage { file: under, sync_flags: Cell::new(ffi::SQLITE_SYNC_NORMAL) };
            let path = CStr::from_ptr(name).to_string_lossy().into_owned();
            match container_for(&path, &st, options_in(name)) {
                Ok(Some(shared)) => {
                    let inner = Box::new(Inner { shared, st, ckpt_done: Cell::new(false) });
                    let handle = file.cast::<Handle>();
                    (*handle).inner = Box::into_raw(inner);
                    (*handle).file.pMethods = &IO_METHODS;
                    ffi::SQLITE_OK
                }
                Ok(None) => {
                    // A plain database: the base opens it in the handle's place
                    close_base(under);
                    open(base, name, file, flags, out_flags)
                }
                Err(e) => {
                    close_base(under);
                    code(&e, ffi::SQLITE_CANTOPEN)
                }
            }
        }
    })
}

unsafe fn close_base(file: *mut ffi::sqlite3_file) {
    // SAFETY: a base handle with methods is an open one
    unsafe {
        if !(*file).pMethods.is_null() {
            if let Some(close) = (*(*file).pMethods).xClose {
                close(file);
            }
            (*file).pMethods = std::ptr::null();
        }
    }
}

macro_rules! forward_vfs {
    ($($name:ident => $field:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {$(
        unsafe extern "C" fn $name(vfs: *mut ffi::sqlite3_vfs $(, $arg: $ty)*) -> $ret {
            // SAFETY: the same call, on the base VFS; `register` only installs this when the
            // base has the method
            unsafe {
                let base = base_of(vfs);
                ((*base).$field.unwrap_unchecked())(base $(, $arg)*)
            }
        }
    )*};
}

type DlSymbol = Option<unsafe extern "C" fn(*mut ffi::sqlite3_vfs, *mut c_void, *const c_char)>;

forward_vfs! {
    x_delete => xDelete(name: *const c_char, sync_dir: c_int) -> c_int;
    x_access => xAccess(name: *const c_char, flags: c_int, out: *mut c_int) -> c_int;
    x_full_pathname => xFullPathname(name: *const c_char, n: c_int, out: *mut c_char) -> c_int;
    x_dl_open => xDlOpen(name: *const c_char) -> *mut c_void;
    x_dl_error => xDlError(n: c_int, message: *mut c_char) -> ();
    x_dl_sym => xDlSym(handle: *mut c_void, symbol: *const c_char) -> DlSymbol;
    x_dl_close => xDlClose(handle: *mut c_void) -> ();
    x_randomness => xRandomness(n: c_int, out: *mut c_char) -> c_int;
    x_sleep => xSleep(microseconds: c_int) -> c_int;
    x_current_time => xCurrentTime(out: *mut f64) -> c_int;
    x_get_last_error => xGetLastError(n: c_int, out: *mut c_char) -> c_int;
    x_current_time_int64 => xCurrentTimeInt64(out: *mut ffi::sqlite3_int64) -> c_int;
    x_set_system_call => xSetSystemCall(name: *const c_char, call: ffi::sqlite3_syscall_ptr) -> c_int;
    x_get_system_call => xGetSystemCall(name: *const c_char) -> ffi::sqlite3_syscall_ptr;
    x_next_system_call => xNextSystemCall(name: *const c_char) -> *const c_char;
}

static IO_METHODS: ffi::sqlite3_io_methods = ffi::sqlite3_io_methods {
    iVersion: 2,
    xClose: Some(io_close),
    xRead: Some(io_read),
    xWrite: Some(io_write),
    xTruncate: Some(io_truncate),
    xSync: Some(io_sync),
    xFileSize: Some(io_file_size),
    xLock: Some(io_lock),
    xUnlock: Some(io_unlock),
    xCheckReservedLock: Some(io_check_reserved_lock),
    xFileControl: Some(io_file_control),
    xSectorSize: Some(io_sector_size),
    xDeviceCharacteristics: Some(io_device_characteristics),
    xShmMap: Some(io_shm_map),
    xShmLock: Some(io_shm_lock),
    xShmBarrier: Some(io_shm_barrier),
    xShmUnmap: Some(io_shm_unmap),
    // No memory mapping: what is on disk isn't what SQLite reads
    xFetch: None,
    xUnfetch: None,
};

unsafe extern "C" fn io_close(file: *mut ffi::sqlite3_file) -> c_int {
    guard(ffi::SQLITE_IOERR_CLOSE, || {
        // SAFETY: SQLite closes a handle once, and doesn't use it afterwards
        unsafe {
            let handle = file.cast::<Handle>();
            drop(Box::from_raw((*handle).inner));
            (*handle).inner = std::ptr::null_mut();
            (*handle).file.pMethods = std::ptr::null();
            let under = base_file(file);
            let rc = match (*(*under).pMethods).xClose {
                Some(close) => close(under),
                None => ffi::SQLITE_OK,
            };
            (*under).pMethods = std::ptr::null();
            rc
        }
    })
}

unsafe extern "C" fn io_read(file: *mut ffi::sqlite3_file, buf: *mut c_void, amount: c_int, offset: i64) -> c_int {
    guard(ffi::SQLITE_IOERR_READ, || {
        if amount < 0 || offset < 0 {
            return ffi::SQLITE_IOERR_READ;
        }
        let len = amount as usize;
        let ptr = if len == 0 { NonNull::dangling().as_ptr() } else { buf.cast::<MaybeUninit<u8>>() };
        // SAFETY: SQLite gives a writable buffer of `amount` bytes (which may be uninitialized).
        let (inner, buf) = unsafe { (inner(file), std::slice::from_raw_parts_mut(ptr, len)) };
        inner.ckpt_done.set(false);
        match inner.shared.container.read(&inner.st, offset as u64, buf) {
            Ok((_, true)) => ffi::SQLITE_OK,
            Ok((_, false)) => ffi::SQLITE_IOERR_SHORT_READ,
            Err(e) => code(&e, ffi::SQLITE_IOERR_READ),
        }
    })
}

unsafe extern "C" fn io_write(file: *mut ffi::sqlite3_file, buf: *const c_void, amount: c_int, offset: i64) -> c_int {
    guard(ffi::SQLITE_IOERR_WRITE, || {
        // SAFETY: SQLite gives a buffer of `amount` bytes
        let (inner, buf) = unsafe { (inner(file), std::slice::from_raw_parts(buf.cast::<u8>(), amount as usize)) };
        inner.ckpt_done.set(false);
        match inner.shared.container.write(&inner.st, offset as u64, buf) {
            Ok(()) => ffi::SQLITE_OK,
            Err(e) => code(&e, ffi::SQLITE_IOERR_WRITE),
        }
    })
}

unsafe extern "C" fn io_truncate(file: *mut ffi::sqlite3_file, size: i64) -> c_int {
    guard(ffi::SQLITE_IOERR_TRUNCATE, || {
        // SAFETY: an open container handle
        let inner = unsafe { inner(file) };
        let container = &inner.shared.container;
        let after_checkpoint = inner.ckpt_done.replace(false);
        let done = container.truncate(&inner.st, size as u64).and_then(|()| {
            // SQLite only cuts the file to size straight after copying pages out of the
            // write-ahead log when it copied every one: the file is now one whole state of
            // the database
            if after_checkpoint { container.settle(&inner.st) } else { Ok(()) }
        });
        match done {
            Ok(()) => ffi::SQLITE_OK,
            Err(e) => code(&e, ffi::SQLITE_IOERR_TRUNCATE),
        }
    })
}

unsafe extern "C" fn io_sync(file: *mut ffi::sqlite3_file, flags: c_int) -> c_int {
    guard(ffi::SQLITE_IOERR_FSYNC, || {
        // SAFETY: an open container handle
        let inner = unsafe { inner(file) };
        inner.ckpt_done.set(false);
        inner.st.sync_flags.set(flags);
        match inner.shared.container.sync(&inner.st) {
            Ok(()) => ffi::SQLITE_OK,
            Err(e) => code(&e, ffi::SQLITE_IOERR_FSYNC),
        }
    })
}

unsafe extern "C" fn io_file_size(file: *mut ffi::sqlite3_file, size: *mut i64) -> c_int {
    guard(ffi::SQLITE_IOERR_FSTAT, || {
        // SAFETY: an open container handle, and a place for the answer
        let inner = unsafe { inner(file) };
        match inner.shared.container.size(&inner.st) {
            Ok(n) => {
                unsafe { *size = n as i64 };
                ffi::SQLITE_OK
            }
            Err(e) => code(&e, ffi::SQLITE_IOERR_FSTAT),
        }
    })
}

macro_rules! forward_io {
    ($($name:ident => $field:ident($($arg:ident: $ty:ty),*) -> $ret:ty;)*) => {$(
        unsafe extern "C" fn $name(file: *mut ffi::sqlite3_file $(, $arg: $ty)*) -> $ret {
            // SAFETY: the same call, on the base's handle for the container file
            unsafe {
                let under = base_file(file);
                match (*(*under).pMethods).$field {
                    Some(method) => method(under $(, $arg)*),
                    None => <$ret as NoMethod>::no_method(),
                }
            }
        }
    )*};
}

/// What a forwarded call returns when the base doesn't have the method.
trait NoMethod {
    fn no_method() -> Self;
}

impl NoMethod for c_int {
    fn no_method() -> Self {
        ffi::SQLITE_IOERR
    }
}

impl NoMethod for () {
    fn no_method() {}
}

forward_io! {
    io_lock => xLock(level: c_int) -> c_int;
    io_unlock => xUnlock(level: c_int) -> c_int;
    io_check_reserved_lock => xCheckReservedLock(out: *mut c_int) -> c_int;
    io_sector_size => xSectorSize() -> c_int;
    io_shm_map => xShmMap(page: c_int, size: c_int, extend: c_int, out: *mut *mut c_void) -> c_int;
    io_shm_lock => xShmLock(offset: c_int, n: c_int, flags: c_int) -> c_int;
    io_shm_barrier => xShmBarrier() -> ();
    io_shm_unmap => xShmUnmap(delete: c_int) -> c_int;
}

unsafe extern "C" fn io_device_characteristics(file: *mut ffi::sqlite3_file) -> c_int {
    // SAFETY: the same call, on the base's handle
    let base = unsafe {
        let under = base_file(file);
        match (*(*under).pMethods).xDeviceCharacteristics {
            Some(method) => method(under),
            None => 0,
        }
    };
    // A write to a container is an append to its log: nothing the base promises about writes
    // in place carries over, except that they don't damage what is next to them
    base & (ffi::SQLITE_IOCAP_POWERSAFE_OVERWRITE | ffi::SQLITE_IOCAP_UNDELETABLE_WHEN_OPEN)
}

unsafe extern "C" fn io_file_control(file: *mut ffi::sqlite3_file, op: c_int, arg: *mut c_void) -> c_int {
    guard(ffi::SQLITE_IOERR, || {
        // SAFETY: an open container handle; `arg` is what SQLite documents for `op`
        unsafe {
            let inner = inner(file);
            let done = inner.ckpt_done.replace(false);
            match op {
                ffi::SQLITE_FCNTL_CKPT_DONE => {
                    inner.ckpt_done.set(true);
                    ffi::SQLITE_OK
                }
                ffi::SQLITE_FCNTL_CKPT_START => ffi::SQLITE_OK,
                // These would have the base grow or map the physical file, which isn't laid
                // out like the file SQLite means
                ffi::SQLITE_FCNTL_SIZE_HINT | ffi::SQLITE_FCNTL_CHUNK_SIZE | ffi::SQLITE_FCNTL_MMAP_SIZE => {
                    inner.ckpt_done.set(done);
                    ffi::SQLITE_NOTFOUND
                }
                ffi::SQLITE_FCNTL_PRAGMA => {
                    let args = arg.cast::<*mut c_char>();
                    let name = CStr::from_ptr(*args.add(1)).to_bytes().to_ascii_lowercase();
                    match pragma(inner, &name) {
                        Some(Ok(text)) => {
                            if let Ok(text) = CString::new(text) {
                                *args = ffi::sqlite3_mprintf(c"%s".as_ptr(), text.as_ptr());
                            }
                            ffi::SQLITE_OK
                        }
                        Some(Err(e)) => code(&e, ffi::SQLITE_IOERR),
                        None => forward_control(file, op, arg),
                    }
                }
                _ => forward_control(file, op, arg),
            }
        }
    })
}

unsafe fn forward_control(file: *mut ffi::sqlite3_file, op: c_int, arg: *mut c_void) -> c_int {
    // SAFETY: the same call, on the base's handle
    unsafe {
        let under = base_file(file);
        match (*(*under).pMethods).xFileControl {
            Some(method) => method(under, op, arg),
            None => ffi::SQLITE_NOTFOUND,
        }
    }
}

/// Runs a pragma this VFS answers: `PRAGMA bvfs_stats`, `bvfs_seal`, `bvfs_compact`.
fn pragma(inner: &Inner, name: &[u8]) -> Option<Result<String>> {
    let container = &inner.shared.container;
    let st = &inner.st;
    let stats = |()| {
        let stats = container.stats(st)?;
        let physical = st.size()?;
        Ok(format!(
            "logical={} physical={} chunks={} zstd_chunks={} zstd_bytes={} page_coded_chunks={} page_coded_bytes={} \
             overlay_bytes={} log_segments={} log_blocks={} free_bytes={} freed_at_next_sync={} settled={}",
            stats.logical_size,
            physical,
            stats.chunks,
            stats.zstd_chunks,
            stats.zstd_bytes,
            stats.struct_chunks,
            stats.struct_bytes,
            stats.overlay_bytes,
            stats.log_segments,
            stats.hot_blocks,
            stats.free_bytes,
            stats.pending_free_bytes,
            stats.ckpt & 1 == 0,
        ))
    };
    match name {
        b"bvfs_stats" => Some(stats(())),
        b"bvfs_seal" => Some(container.seal_all(st).and_then(stats)),
        b"bvfs_compact" => Some(container.seal_all(st).and_then(|()| container.compact(st)).and_then(stats)),
        _ => None,
    }
}
