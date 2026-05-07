//! Bounded file readers with pre-read size checks (memory-safety guardrails).
//!
//! This module ports the defenses from the Python sibling `llm-tldr`, which
//! gates every file read by size *before* slurping it into memory. Reading a
//! large file (generated/minified sources, stray dumps, accidental binary)
//! into `String` first and checking `len()` after can OOM the process.
//!
//! Call these helpers from any code path that previously used
//! `std::fs::read_to_string` or `std::fs::read` without a size guard.
//!
//! # Environment variables
//!
//! - `TLDR_MAX_FILE_SIZE` — General per-file cap, in **megabytes** (default 10MB).
//!   Mirrors the Python `MAX_FILE_SIZE = 5_000_000` but in MB for convenience.
//! - `TLDR_SEARCH_MAX_BYTES` — Search-path per-file cap, in **bytes**
//!   (default 10 * 1024 * 1024 = 10MiB). Mirrors Python `_SEARCH_MAX_BYTES`.
//!
//! # Example
//!
//! ```rust,ignore
//! use tldr_core::fs::read_bounded::{read_to_string_bounded, TLDR_MAX_FILE_SIZE_BYTES};
//!
//! let source = read_to_string_bounded(path, *TLDR_MAX_FILE_SIZE_BYTES)?;
//! ```

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use crate::error::TldrError;

/// Default for `TLDR_MAX_FILE_SIZE_BYTES` when the env var is unset (10 MiB).
const DEFAULT_MAX_FILE_SIZE_BYTES: u64 = 10 * 1024 * 1024;

/// Default for `TLDR_SEARCH_MAX_BYTES` when the env var is unset (10 MiB).
const DEFAULT_SEARCH_MAX_BYTES: u64 = 10 * 1024 * 1024;

/// Process-wide per-file cap in bytes.
///
/// Resolved once from env `TLDR_MAX_FILE_SIZE` (megabytes). If the variable is
/// missing or unparseable, defaults to 10 MiB.
pub static TLDR_MAX_FILE_SIZE_BYTES: LazyLock<u64> = LazyLock::new(|| {
    match std::env::var("TLDR_MAX_FILE_SIZE") {
        Ok(s) => match s.trim().parse::<u64>() {
            Ok(mb) if mb > 0 => mb.saturating_mul(1024 * 1024),
            _ => DEFAULT_MAX_FILE_SIZE_BYTES,
        },
        Err(_) => DEFAULT_MAX_FILE_SIZE_BYTES,
    }
});

/// Process-wide per-file cap for the search path in bytes.
///
/// Resolved once from env `TLDR_SEARCH_MAX_BYTES` (raw bytes). If the variable
/// is missing or unparseable, defaults to 10 MiB.
pub static TLDR_SEARCH_MAX_BYTES: LazyLock<u64> = LazyLock::new(|| {
    match std::env::var("TLDR_SEARCH_MAX_BYTES") {
        Ok(s) => match s.trim().parse::<u64>() {
            Ok(n) if n > 0 => n,
            _ => DEFAULT_SEARCH_MAX_BYTES,
        },
        Err(_) => DEFAULT_SEARCH_MAX_BYTES,
    }
});

/// Check the on-disk size of `path` against `max_bytes` without reading it.
///
/// Returns `Ok(size_in_bytes)` when the file is within the cap. Returns
/// `TldrError::FileTooLarge` when the file exceeds the cap. Any metadata I/O
/// error is mapped to the same `PathNotFound` / `PermissionDenied` /
/// `IoError` taxonomy used by the rest of the crate.
pub fn check_file_size(path: &Path, max_bytes: u64) -> Result<u64, TldrError> {
    let meta = std::fs::metadata(path).map_err(|e| map_io_err(path, e))?;
    let size = meta.len();
    if size > max_bytes {
        return Err(oversize(path, size, max_bytes));
    }
    Ok(size)
}

/// Size-gated equivalent of `std::fs::read_to_string`.
///
/// Performs a `metadata().len()` check *before* any read, so an
/// oversize/exotic file cannot OOM the process via slurp-then-check.
pub fn read_to_string_bounded(path: &Path, max_bytes: u64) -> Result<String, TldrError> {
    check_file_size(path, max_bytes)?;
    std::fs::read_to_string(path).map_err(|e| map_io_err(path, e))
}

/// Size-gated equivalent of `std::fs::read`.
///
/// Performs a `metadata().len()` check *before* any read.
pub fn read_bounded(path: &Path, max_bytes: u64) -> Result<Vec<u8>, TldrError> {
    check_file_size(path, max_bytes)?;
    std::fs::read(path).map_err(|e| map_io_err(path, e))
}

fn oversize(path: &Path, size: u64, max_bytes: u64) -> TldrError {
    // `FileTooLarge { size_mb, max_mb }` is in whole MB; round up so a file
    // that is (say) 11 MiB does not display as "10 MB (max 10 MB)".
    let size_mb = bytes_to_mb_ceil(size);
    let max_mb = bytes_to_mb_ceil(max_bytes).max(1);
    TldrError::FileTooLarge {
        path: path.to_path_buf(),
        size_mb,
        max_mb,
    }
}

fn bytes_to_mb_ceil(bytes: u64) -> usize {
    const MB: u64 = 1024 * 1024;
    bytes.div_ceil(MB) as usize
}

fn map_io_err(path: &Path, e: std::io::Error) -> TldrError {
    match e.kind() {
        std::io::ErrorKind::NotFound => TldrError::PathNotFound(path.to_path_buf()),
        std::io::ErrorKind::PermissionDenied => {
            TldrError::PermissionDenied(path.to_path_buf())
        }
        _ => TldrError::IoError(e),
    }
}

/// Return `true` if the given `TldrError` represents an oversize-file skip.
///
/// Useful at call sites that want to treat "too large" as "skip silently"
/// rather than propagate (matches the Python sibling, which logs-and-skips).
pub fn is_oversize(err: &TldrError) -> bool {
    matches!(err, TldrError::FileTooLarge { .. })
}

/// Utility: convenience alias for callers that want a PathBuf in the error.
pub fn oversize_path(err: &TldrError) -> Option<&PathBuf> {
    match err {
        TldrError::FileTooLarge { path, .. } => Some(path),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_tmp(bytes: &[u8]) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(bytes).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn under_limit_ok() {
        let f = write_tmp(b"hello world");
        let s = read_to_string_bounded(f.path(), 1024).expect("under limit");
        assert_eq!(s, "hello world");
    }

    #[test]
    fn at_limit_ok() {
        let payload = vec![b'x'; 16];
        let f = write_tmp(&payload);
        let s = read_to_string_bounded(f.path(), 16).expect("at limit");
        assert_eq!(s.len(), 16);
    }

    #[test]
    fn over_limit_rejected_before_read() {
        let payload = vec![b'x'; 2048];
        let f = write_tmp(&payload);
        let err = read_to_string_bounded(f.path(), 1024).unwrap_err();
        assert!(is_oversize(&err), "expected FileTooLarge, got {:?}", err);
        assert_eq!(oversize_path(&err).unwrap(), f.path());
    }

    #[test]
    fn over_limit_rejected_bytes_reader() {
        let payload = vec![0u8; 4096];
        let f = write_tmp(&payload);
        let err = read_bounded(f.path(), 1024).unwrap_err();
        assert!(is_oversize(&err));
    }

    #[test]
    fn missing_file_maps_to_path_not_found() {
        let err = read_to_string_bounded(Path::new("/nonexistent/tldr-test-xyz"), 1024)
            .unwrap_err();
        assert!(matches!(err, TldrError::PathNotFound(_)));
    }

    #[test]
    fn bytes_to_mb_ceil_rounds_up() {
        assert_eq!(bytes_to_mb_ceil(0), 0);
        assert_eq!(bytes_to_mb_ceil(1), 1);
        assert_eq!(bytes_to_mb_ceil(1024 * 1024), 1);
        assert_eq!(bytes_to_mb_ceil(1024 * 1024 + 1), 2);
        assert_eq!(bytes_to_mb_ceil(10 * 1024 * 1024), 10);
    }
}
