//! The lock that lets one process at a time change a container.
//!
//! On Windows it is one byte of the container file itself, locked through a handle of this
//! crate's own, at an offset where nothing is stored and SQLite locks nothing. On Unix a second
//! descriptor on the database file would make SQLite lose its own locks when it's closed, so
//! the lock is a file beside the database, `<database>-bvlock`.

use crate::error::Result;
use crate::storage::ProcessLock;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub struct OsLock {
    path: PathBuf,
    /// Opened when first locked: a process that only reads never needs it.
    file: Mutex<Option<Arc<File>>>,
}

impl OsLock {
    /// The lock for the container at `path`.
    pub fn new(path: impl AsRef<Path>) -> Self {
        OsLock { path: path.as_ref().to_owned(), file: Mutex::new(None) }
    }

    fn file(&self) -> Result<Arc<File>> {
        let mut slot = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(file) = &*slot {
            return Ok(file.clone());
        }
        let file = Arc::new(sys::open(&self.path)?);
        *slot = Some(file.clone());
        Ok(file)
    }
}

impl ProcessLock for OsLock {
    fn lock(&self) -> Result<()> {
        let file = self.file()?;
        Ok(sys::lock(&file)?)
    }

    fn unlock(&self) {
        if let Ok(file) = self.file() {
            sys::unlock(&file);
        }
    }
}

#[cfg(windows)]
mod sys {
    use crate::container::format::LOCK_HOLE;
    use std::fs::File;
    use std::io;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use std::path::Path;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, LOCKFILE_EXCLUSIVE_LOCK, LockFileEx, UnlockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    /// Past the bytes SQLite locks (`PENDING_BYTE` and the 511 after it), inside the range the
    /// container leaves unused.
    const LOCK_BYTE: u64 = LOCK_HOLE.start + 0x400;

    pub fn open(path: &Path) -> io::Result<File> {
        File::options().read(true).share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE).open(path)
    }

    fn at_lock_byte() -> OVERLAPPED {
        // SAFETY: all zeroes is a valid OVERLAPPED
        let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
        overlapped.Anonymous.Anonymous.Offset = LOCK_BYTE as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (LOCK_BYTE >> 32) as u32;
        overlapped
    }

    pub fn lock(file: &File) -> io::Result<()> {
        let mut overlapped = at_lock_byte();
        // SAFETY: the handle is open, and it isn't an overlapped one, so the call returns when
        // the lock is held and doesn't keep the pointer
        let ok = unsafe { LockFileEx(file.as_raw_handle(), LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut overlapped) };
        if ok == 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
    }

    pub fn unlock(file: &File) {
        let mut overlapped = at_lock_byte();
        // SAFETY: as for `lock`
        unsafe { UnlockFileEx(file.as_raw_handle(), 0, 1, 0, &mut overlapped) };
    }
}

#[cfg(unix)]
mod sys {
    use std::fs::File;
    use std::io;
    use std::path::Path;

    pub fn open(path: &Path) -> io::Result<File> {
        let mut name = path.as_os_str().to_owned();
        name.push("-bvlock");
        File::options().read(true).write(true).create(true).truncate(false).open(name)
    }

    pub fn lock(file: &File) -> io::Result<()> {
        file.lock()
    }

    pub fn unlock(file: &File) {
        let _ = file.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_holder_at_a_time() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db");
        std::fs::write(&path, b"").unwrap();
        // Two locks on one file stand for two processes
        let (a, b) = (OsLock::new(&path), OsLock::new(&path));
        let inside = std::sync::atomic::AtomicU32::new(0);
        std::thread::scope(|scope| {
            for lock in [&a, &b] {
                let inside = &inside;
                scope.spawn(move || {
                    for _ in 0..200 {
                        lock.lock().unwrap();
                        assert_eq!(inside.fetch_add(1, std::sync::atomic::Ordering::SeqCst), 0);
                        std::thread::yield_now();
                        inside.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                        lock.unlock();
                    }
                });
            }
        });
    }
}
