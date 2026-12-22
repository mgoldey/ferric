//! Crash-safe replacement of a file: write a locked sibling temp file, sync it,
//! rename it over the destination, sync the directory. A reader, or a run killed
//! at any point, sees the old complete file or the new complete file, never a
//! partial one. Shared by the SCF checkpoint and the NPZ / cube exports.
//!
//! Temp files are named `.<name>.tmp.<pid>.<seq>` next to the destination. A
//! killed writer leaves its temp behind (a kill runs no destructor); the next
//! write to the same path removes every such temp that no live writer holds,
//! the advisory lock on an open temp being what marks its writer as alive.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Points in a write, so kill tests can stop a real writer there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteStage {
    /// Part of the temp file is on disk.
    PartWritten,
    /// The temp file is complete and not yet durable.
    TempWritten,
    /// The temp file is durable; the destination is untouched.
    BeforeRename,
    /// The rename happened; the directory is not yet fsynced.
    Renamed,
}

/// A failed atomic write. The destination is as it was before the call.
#[derive(Debug)]
pub enum AtomicWriteError<E> {
    /// Creating, syncing or renaming the file failed, or the path is refused.
    Io {
        /// The destination.
        path: String,
        /// What failed, with the OS error.
        detail: String,
    },
    /// The content callback failed.
    Content(E),
}

impl<E: std::fmt::Display> std::fmt::Display for AtomicWriteError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, detail } => write!(f, "{path}: {detail}"),
            Self::Content(e) => e.fmt(f),
        }
    }
}

impl<E: std::fmt::Debug + std::fmt::Display> std::error::Error for AtomicWriteError<E> {}

/// The temp file a content callback writes into. Reports
/// [`WriteStage::PartWritten`] once, part way through.
pub struct StagedFile<'a> {
    file: File,
    written: u64,
    observer: &'a mut dyn FnMut(WriteStage),
    fired: bool,
}

/// Enough to be past a file's first bytes and short of the end of any real file.
const PART_WRITTEN_BYTES: u64 = 1024;

impl Write for StagedFile<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.file.write(buf)?;
        self.written += n as u64;
        if !self.fired && self.written >= PART_WRITTEN_BYTES {
            self.fired = true;
            (self.observer)(WriteStage::PartWritten);
        }
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Seek for StagedFile<'_> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}

fn io_error<E>(path: &Path, what: &str, e: &io::Error) -> AtomicWriteError<E> {
    AtomicWriteError::Io {
        path: path.display().to_string(),
        detail: format!("{what}: {e}"),
    }
}

/// Removes the temp file on any early return. A kill runs no destructor, which
/// is why a kill can leave one behind.
struct TempGuard(PathBuf);

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// The per-process temp-name sequence. Public for tests that plant the names
/// a restarted writer would pick.
#[doc(hidden)]
pub static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// How many taken temp names a write steps past before giving up.
const MAX_TEMP_ATTEMPTS: usize = 4096;

/// Every temp file of `path` starts with this.
fn temp_prefix<E>(path: &Path) -> Result<String, AtomicWriteError<E>> {
    let name = path
        .file_name()
        .ok_or_else(|| AtomicWriteError::Io {
            path: path.display().to_string(),
            detail: "the path has no file name".to_string(),
        })?
        .to_string_lossy();
    Ok(format!(".{name}.tmp."))
}

/// A sibling of `path` for this writer, never matching `path` itself. The PID and
/// sequence do not make it unique: a restarted job in a container can have the
/// PID of the job it replaced, and its sequence starts at 0 again.
fn temp_path(path: &Path, prefix: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    path.with_file_name(format!("{prefix}{}.{seq}", std::process::id()))
}

/// The open file is still what `temp` names, so no cleaner removed it between its
/// creation and its lock.
#[cfg(unix)]
fn still_named(file: &File, temp: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (file.metadata(), fs::symlink_metadata(temp)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
        _ => false,
    }
}

/// The open file is still what `temp` names, so no cleaner removed it between its
/// creation and its lock. Windows has no (dev, ino) in stable std; its file
/// identity is (volume serial number, file index), read from the open handle and
/// from a second handle on `temp` opened without following a reparse point (as
/// unix uses `symlink_metadata`). Creation times are NOT an identity there: file
/// system tunnelling gives a file re-created under a just-deleted name the old
/// creation time.
#[cfg(windows)]
fn still_named(file: &File, temp: &Path) -> bool {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
    };
    let Ok(named) = OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
        .open(temp)
    else {
        return false;
    };
    match (windows_file_id(file), windows_file_id(&named)) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// (volume serial number, 64-bit file index) of an open handle.
#[cfg(windows)]
fn windows_file_id(file: &File) -> Option<(u32, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
    };
    let mut info = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
    // SAFETY: the handle belongs to a live `File` borrowed for the whole call,
    // and `info` is a correctly sized, aligned out-parameter the call only writes.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) };
    if ok == 0 {
        return None;
    }
    // SAFETY: a nonzero return means the call filled `info`.
    let info = unsafe { info.assume_init() };
    let index = (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow);
    Some((info.dwVolumeSerialNumber, index))
}

/// Create and lock a new temp file. The lock is what marks a writer as alive: the
/// kernel drops it when the process dies, however it dies.
fn create_temp<E>(path: &Path, prefix: &str) -> Result<(PathBuf, File), AtomicWriteError<E>> {
    for _ in 0..MAX_TEMP_ATTEMPTS {
        let temp = temp_path(path, prefix);
        let file = match OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_error(path, "cannot create the temp file", &e)),
        };
        if file.try_lock().is_ok() && still_named(&file, &temp) {
            return Ok((temp, file));
        }
    }
    Err(AtomicWriteError::Io {
        path: path.display().to_string(),
        detail: format!("no free temp file name in {MAX_TEMP_ATTEMPTS} attempts"),
    })
}

fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    }
}

/// Remove temp files of `path` that no live writer holds. Best effort: a file that
/// cannot be inspected is left, and failing here must not fail the write.
fn remove_stale_temps(path: &Path, prefix: &str) {
    let Ok(entries) = fs::read_dir(parent_dir(path)) else {
        return;
    };
    for entry in entries.flatten() {
        let is_temp = entry.file_name().to_string_lossy().starts_with(prefix);
        let is_file = entry.file_type().is_ok_and(|t| t.is_file());
        if !is_temp || !is_file {
            continue;
        }
        let Ok(file) = File::open(entry.path()) else {
            continue;
        };
        if file.try_lock().is_ok() {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// `rename` would replace a link at `path` and leave its target holding the old
/// contents, so a later read through the target would see stale data.
fn refuse_symlink<E>(path: &Path) -> Result<(), AtomicWriteError<E>> {
    let is_link = fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink());
    if is_link {
        return Err(AtomicWriteError::Io {
            path: path.display().to_string(),
            detail: "refusing to write through a symlink; name its target instead".to_string(),
        });
    }
    Ok(())
}

/// Make the rename durable by syncing the directory entry (Unix: fsync of the
/// parent directory).
#[cfg(unix)]
fn sync_parent<E>(path: &Path) -> Result<(), AtomicWriteError<E>> {
    File::open(parent_dir(path))
        .and_then(|dir| dir.sync_all())
        .map_err(|e| io_error(path, "cannot sync the directory", &e))
}

/// Windows has no directory fsync: `File::open` on a directory fails with
/// "Access is denied" (it needs FILE_FLAG_BACKUP_SEMANTICS), and
/// FlushFileBuffers on a directory handle is not a supported durability call.
/// So this branch does NOT sync the directory after the rename: the temp
/// file's data was synced before the rename, but `fs::rename` gives no
/// documented power-loss guarantee for the rename itself. The Windows contract
/// is therefore weaker than Unix's: a crash right after a write can leave the
/// previous state (the old complete file, or no file at all after a first
/// write), never a partial file.
#[cfg(not(unix))]
fn sync_parent<E>(_path: &Path) -> Result<(), AtomicWriteError<E>> {
    Ok(())
}

/// Replace `path` with what `content` writes, atomically (see the module doc).
/// `content` must write everything before returning (flush any buffer it
/// wraps around the [`StagedFile`]); an error from it leaves `path` untouched
/// and removes the temp file.
pub fn write_atomic<E>(
    path: &Path,
    content: impl FnOnce(&mut StagedFile<'_>) -> Result<(), E>,
) -> Result<(), AtomicWriteError<E>> {
    write_atomic_observed(path, &mut |_| {}, content)
}

/// [`write_atomic`] reporting each [`WriteStage`] to `observer` (kill tests).
pub fn write_atomic_observed<E>(
    path: &Path,
    observer: &mut dyn FnMut(WriteStage),
    content: impl FnOnce(&mut StagedFile<'_>) -> Result<(), E>,
) -> Result<(), AtomicWriteError<E>> {
    refuse_symlink(path)?;
    let prefix = temp_prefix(path)?;
    remove_stale_temps(path, &prefix);
    let (temp, file) = create_temp(path, &prefix)?;
    let guard = TempGuard(temp.clone());
    let mut sink = StagedFile {
        file,
        written: 0,
        observer: &mut *observer,
        fired: false,
    };
    content(&mut sink).map_err(AtomicWriteError::Content)?;
    let file = sink.file;
    observer(WriteStage::TempWritten);
    file.sync_all()
        .map_err(|e| io_error(path, "cannot sync the temp file", &e))?;
    observer(WriteStage::BeforeRename);
    fs::rename(&temp, path).map_err(|e| io_error(path, "cannot rename into place", &e))?;
    std::mem::forget(guard);
    // Held until here: unlocked before the rename, a cleaner could remove it.
    drop(file);
    observer(WriteStage::Renamed);
    sync_parent(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let n = TEMP_SEQ.load(Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ferric-atomic-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn names(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn a_write_replaces_the_file_and_leaves_no_temp() {
        let dir = scratch("replace");
        let path = dir.join("out.bin");
        std::fs::write(&path, b"old").unwrap();
        write_atomic::<io::Error>(&path, |f| f.write_all(b"new contents")).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new contents");
        assert_eq!(names(&dir), ["out.bin"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_failed_content_callback_leaves_the_old_file_and_no_temp() {
        let dir = scratch("fail");
        let path = dir.join("out.bin");
        std::fs::write(&path, b"old").unwrap();
        let err = write_atomic(&path, |f| {
            f.write_all(&[7_u8; 4096]).unwrap();
            Err("the content failed")
        })
        .unwrap_err();
        assert!(matches!(
            err,
            AtomicWriteError::Content("the content failed")
        ));
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        assert_eq!(names(&dir), ["out.bin"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// `<path>\n<stage>` for the child writer; unset in a normal test run.
    const KILL_ENV: &str = "FERRIC_ATOMIC_TEST_KILL";
    const READY: &str = "ATOMIC-CHILD-AT-STAGE";
    const NEW: &[u8] = &[9_u8; 64 * 1024];

    #[test]
    fn child_stops_in_an_atomic_write() {
        let Ok(spec) = std::env::var(KILL_ENV) else {
            return;
        };
        let (path, stage) = spec.split_once('\n').unwrap();
        write_atomic_observed::<io::Error>(
            Path::new(path),
            &mut |s| {
                if format!("{s:?}") == stage {
                    println!("{READY}");
                    std::thread::sleep(std::time::Duration::from_secs(600));
                }
            },
            |f| f.write_all(NEW),
        )
        .unwrap();
        panic!("the write finished without reaching {stage}");
    }

    /// A writer SIGKILLed at any point before the rename leaves the old file
    /// byte for byte; killed after it, the new one. Either way never a mix, and
    /// the next write removes the dead writer's temp. (A kill cannot test the
    /// fsyncs: its writes survive in the page cache.)
    #[test]
    fn a_writer_killed_at_any_stage_leaves_a_whole_file() {
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};
        for stage in ["PartWritten", "TempWritten", "BeforeRename", "Renamed"] {
            let dir = scratch(stage);
            let path = dir.join("out.bin");
            std::fs::write(&path, b"old complete file").unwrap();
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "atomic_write::tests::child_stops_in_an_atomic_write",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(KILL_ENV, format!("{}\n{stage}", path.display()))
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let stdout = child.stdout.take().unwrap();
            let reached = BufReader::new(stdout)
                .lines()
                .any(|l| l.is_ok_and(|l| l.contains(READY)));
            assert!(reached, "the writer never reached {stage}");
            child.kill().unwrap();
            child.wait().unwrap();
            let now = std::fs::read(&path).unwrap();
            if stage == "Renamed" {
                assert_eq!(now, NEW, "{stage}");
            } else {
                assert_eq!(now, b"old complete file", "{stage}");
            }
            write_atomic::<io::Error>(&path, |f| f.write_all(b"after")).unwrap();
            assert_eq!(names(&dir), ["out.bin"], "{stage}: the dead temp stayed");
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn every_stage_is_reported_in_order() {
        let dir = scratch("stages");
        let path = dir.join("out.bin");
        let mut seen = Vec::new();
        write_atomic_observed::<io::Error>(&path, &mut |s| seen.push(s), |f| {
            f.write_all(&[1_u8; 4096])
        })
        .unwrap();
        assert_eq!(
            seen,
            [
                WriteStage::PartWritten,
                WriteStage::TempWritten,
                WriteStage::BeforeRename,
                WriteStage::Renamed
            ]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
