//! Replace a file atomically.
//!
//! The same sequence as the SCF checkpoint's writer
//! (`checkpoint/format.rs`, `write_atomic`): a same-directory temp file,
//! `sync_all`, `rename`, and on Unix an fsync of the directory. That writer
//! is private to the checkpoint module and speaks NPZ members; this one takes
//! bytes. They are meant to become one shared helper.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

/// Write `bytes` to `path` so that at every instant `path` holds either its
/// old complete contents or the new complete contents (no partial file). A
/// symlink at `path` is refused: the rename would replace the link and leave
/// its target stale.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(io::Error::other(
            "refusing to write through a symlink; name its target instead",
        ));
    }
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::other("the path has no file name"))?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let temp = parent.join(format!(
        ".{}.tmp.{}",
        name.to_string_lossy(),
        std::process::id()
    ));
    let written = (|| {
        let mut f = File::create(&temp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&temp, path)
    })();
    if let Err(e) = written {
        let _ = fs::remove_file(&temp);
        return Err(e);
    }
    sync_dir(parent)
}

#[cfg(unix)]
fn sync_dir(dir: &Path) -> io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Windows has no directory fsync (see `checkpoint/format.rs`): the rename
/// itself is not made durable there, though the file never is partial.
#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> io::Result<()> {
    Ok(())
}
