//! The physical file a container lives in, and the lock that keeps two processes from changing it
//! at once.

use crate::error::{Error, Result};
use std::fs::File;
use std::sync::{Arc, Condvar, Mutex};

/// Positional access to the container's physical file.
///
/// Reads and writes from different handles on the same file, in this process or another, must
/// see each other at once, as they do through the operating system's file cache.
pub trait Storage {
    /// Fills `buf` from `off`. Returns false, with the rest of `buf` zeroed, if the file ends first.
    fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<bool>;
    fn write_at(&self, off: u64, buf: &[u8]) -> Result<()>;
    /// Returns once everything written so far would survive a power loss.
    fn sync(&self) -> Result<()>;
    fn size(&self) -> Result<u64>;
    fn truncate(&self, size: u64) -> Result<()>;
}

/// Held by the one process (and thread) that is changing a container.
pub trait ProcessLock: Send + Sync {
    fn lock(&self) -> Result<()>;
    fn unlock(&self);
}

/// A file opened by this crate itself, for the tools and tests that don't go through SQLite.
pub struct FileStorage(pub File);

/// A shared handle to a file, used so Unix callers can keep an fd alive alongside in-process
/// SQLite connections without cancelling POSIX `fcntl` locks on close.
#[derive(Clone)]
pub struct SharedFileStorage(pub Arc<File>);

impl Storage for FileStorage {
    fn read_at(&self, mut off: u64, mut buf: &mut [u8]) -> Result<bool> {
        while !buf.is_empty() {
            let n = read_at(&self.0, buf, off)?;
            if n == 0 {
                buf.fill(0);
                return Ok(false);
            }
            buf = &mut buf[n..];
            off += n as u64;
        }
        Ok(true)
    }

    fn write_at(&self, mut off: u64, mut buf: &[u8]) -> Result<()> {
        while !buf.is_empty() {
            let n = write_at(&self.0, buf, off)?;
            if n == 0 {
                return Err(Error::Io(std::io::ErrorKind::WriteZero.into()));
            }
            buf = &buf[n..];
            off += n as u64;
        }
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        Ok(self.0.sync_data()?)
    }

    fn size(&self) -> Result<u64> {
        Ok(self.0.metadata()?.len())
    }

    fn truncate(&self, size: u64) -> Result<()> {
        Ok(self.0.set_len(size)?)
    }
}

impl Storage for SharedFileStorage {
    fn read_at(&self, mut off: u64, mut buf: &mut [u8]) -> Result<bool> {
        while !buf.is_empty() {
            let n = read_at(&self.0, buf, off)?;
            if n == 0 {
                buf.fill(0);
                return Ok(false);
            }
            buf = &mut buf[n..];
            off += n as u64;
        }
        Ok(true)
    }

    fn write_at(&self, mut off: u64, mut buf: &[u8]) -> Result<()> {
        while !buf.is_empty() {
            let n = write_at(&self.0, buf, off)?;
            if n == 0 {
                return Err(Error::Io(std::io::ErrorKind::WriteZero.into()));
            }
            buf = &buf[n..];
            off += n as u64;
        }
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        Ok(self.0.sync_data()?)
    }

    fn size(&self) -> Result<u64> {
        Ok(self.0.metadata()?.len())
    }

    fn truncate(&self, size: u64) -> Result<()> {
        Ok(self.0.set_len(size)?)
    }
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, off)
}

#[cfg(windows)]
fn write_at(file: &File, buf: &[u8], off: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_write(file, buf, off)
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, off)
}

#[cfg(unix)]
fn write_at(file: &File, buf: &[u8], off: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::write_at(file, buf, off)
}

/// A file in memory that can lose power: what was written since the last sync may then be kept,
/// dropped or half written, write by write. For tests.
#[derive(Clone, Default)]
pub struct MemStorage(Arc<MemFile>);

#[derive(Default)]
struct MemFile {
    inner: Mutex<MemInner>,
    lock: Mutex<bool>,
    unlocked: Condvar,
}

#[derive(Default)]
struct MemInner {
    data: Vec<u8>,
    /// The file as of the last sync.
    durable: Vec<u8>,
    /// What was done to it since, in order.
    unsynced: Vec<MemOp>,
    /// Counts writes, for tests that measure how much was written.
    pub written: u64,
    pub syncs: u64,
    /// Writes, truncates and syncs left before every one of them fails.
    fuse: Option<u64>,
}

impl MemInner {
    fn burn(&mut self) -> Result<()> {
        match &mut self.fuse {
            Some(0) => Err(Error::Io(std::io::Error::other("the fuse blew"))),
            Some(left) => {
                *left -= 1;
                Ok(())
            }
            None => Ok(()),
        }
    }
}

enum MemOp {
    Write(u64, Vec<u8>),
    Truncate(u64),
}

impl MemStorage {
    pub fn new() -> Self {
        Self::default()
    }

    /// The bytes written, and the syncs asked for, so far.
    pub fn counters(&self) -> (u64, u64) {
        let inner = self.0.inner.lock().unwrap();
        (inner.written, inner.syncs)
    }

    pub fn len(&self) -> u64 {
        self.0.inner.lock().unwrap().data.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Makes every write, truncate and sync fail once `ops` more of them have been done, as
    /// they would for a process that is about to die. None takes the limit away.
    pub fn set_fuse(&self, ops: Option<u64>) {
        self.0.inner.lock().unwrap().fuse = ops;
    }

    /// A copy of the whole file.
    pub fn snapshot(&self) -> Vec<u8> {
        self.0.inner.lock().unwrap().data.clone()
    }

    /// Loses power. `keep` is asked about each operation since the last sync, in order, and says
    /// how much of it reached the disk: 0 for none, 256 for all, and anything between for that
    /// share of a write's 512-byte sectors.
    pub fn crash(&self, mut keep: impl FnMut() -> u32) {
        let mut inner = self.0.inner.lock().unwrap();
        let mut image = std::mem::take(&mut inner.durable);
        for op in std::mem::take(&mut inner.unsynced) {
            let share = keep().min(256);
            match op {
                MemOp::Truncate(size) if share == 256 => image.resize(size as usize, 0),
                MemOp::Truncate(_) => {}
                MemOp::Write(off, bytes) => {
                    let sectors = bytes.len().div_ceil(512);
                    let kept = (sectors * share as usize / 256 * 512).min(bytes.len());
                    if kept > 0 {
                        apply(&mut image, off, &bytes[..kept]);
                    }
                }
            }
        }
        inner.data = image.clone();
        inner.durable = image;
        inner.fuse = None;
        // Whoever held the lock died with the power
        *self.0.lock.lock().unwrap() = false;
        self.0.unlocked.notify_all();
    }
}

fn apply(image: &mut Vec<u8>, off: u64, bytes: &[u8]) {
    let end = off as usize + bytes.len();
    if image.len() < end {
        image.resize(end, 0);
    }
    image[off as usize..end].copy_from_slice(bytes);
}

impl Storage for MemStorage {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<bool> {
        let inner = self.0.inner.lock().unwrap();
        let start = (off as usize).min(inner.data.len());
        let end = (start + buf.len()).min(inner.data.len());
        let n = end - start;
        buf[..n].copy_from_slice(&inner.data[start..end]);
        buf[n..].fill(0);
        Ok(n == buf.len())
    }

    fn write_at(&self, off: u64, buf: &[u8]) -> Result<()> {
        let mut inner = self.0.inner.lock().unwrap();
        inner.burn()?;
        apply(&mut inner.data, off, buf);
        inner.unsynced.push(MemOp::Write(off, buf.to_vec()));
        inner.written += buf.len() as u64;
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        let mut inner = self.0.inner.lock().unwrap();
        inner.burn()?;
        inner.durable = inner.data.clone();
        inner.unsynced.clear();
        inner.syncs += 1;
        Ok(())
    }

    fn size(&self) -> Result<u64> {
        Ok(self.0.inner.lock().unwrap().data.len() as u64)
    }

    fn truncate(&self, size: u64) -> Result<()> {
        let mut inner = self.0.inner.lock().unwrap();
        inner.burn()?;
        inner.data.resize(size as usize, 0);
        inner.unsynced.push(MemOp::Truncate(size));
        Ok(())
    }
}

impl ProcessLock for MemStorage {
    fn lock(&self) -> Result<()> {
        let mut held = self.0.lock.lock().unwrap();
        while *held {
            held = self.0.unlocked.wait(held).unwrap();
        }
        *held = true;
        Ok(())
    }

    fn unlock(&self) {
        *self.0.lock.lock().unwrap() = false;
        self.0.unlocked.notify_one();
    }
}
