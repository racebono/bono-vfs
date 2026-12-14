use std::fmt;

/// Why a container operation failed.
#[derive(Debug)]
pub enum Error {
    /// The operating system refused an operation on the file.
    Io(std::io::Error),
    /// The SQLite VFS underneath returned this result code.
    Sqlite(i32),
    /// The file's contents don't add up: a checksum, a length or a structure is wrong.
    Corrupt(String),
    /// The file holds something other than a container (a plain SQLite database, for one).
    NotAContainer,
    /// Another process holds what this operation needs, and waiting for it took too long.
    Busy,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn corrupt(what: impl Into<String>) -> Self {
        Error::Corrupt(what.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "i/o error: {e}"),
            Error::Sqlite(code) => write!(f, "sqlite vfs error {code}"),
            Error::Corrupt(what) => write!(f, "corrupt container: {what}"),
            Error::NotAContainer => write!(f, "not a bono-vfs container"),
            Error::Busy => write!(f, "container is busy"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
