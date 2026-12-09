//! Replace a file atomically: the byte-slice adapter over the one shared
//! writer, [`ferric_core::atomic_write`] (also used by the SCF checkpoint and
//! the NPZ/cube exports). A same-directory locked temp file, `sync_all`,
//! `rename`, then on Unix an fsync of the directory; a symlink at the target
//! is refused.

use std::io::{self, Write};
use std::path::Path;

use ferric_core::atomic_write::AtomicWriteError;

/// Write `bytes` to `path` so that at every instant `path` holds either its
/// old complete contents or the new complete contents (no partial file).
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    ferric_core::atomic_write::write_atomic(path, |file| file.write_all(bytes)).map_err(|e| match e
    {
        AtomicWriteError::Content(e) => e,
        io_err @ AtomicWriteError::Io { .. } => io::Error::other(io_err.to_string()),
    })
}
