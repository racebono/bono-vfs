//! A SQLite VFS that keeps a database compressed on disk.
//!
//! Pages are written to a log at once, lightly compressed, and moved into strongly compressed
//! chunks in the background. See [`container`] for the file format and [`codec`] for the
//! page-aware chunk codec.

pub mod codec;
pub mod container;
pub mod error;
#[cfg(feature = "optimize")]
pub mod optimize;
pub mod oslock;
pub mod precision;
pub mod schema;
pub mod storage;
pub mod vfs;

pub use error::{Error, Result};
pub use vfs::{VFS_NAME, register};
