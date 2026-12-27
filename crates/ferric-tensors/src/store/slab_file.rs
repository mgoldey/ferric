//! [`SlabFile`]: an unlinked scratch file of fixed-length f64 rows.
//!
//! The only file IO for tensor data in the workspace. The direct-IO probe, the
//! aligned direct read, the page-cache hints and the read-ahead pipeline are the
//! 3-index spill's, moved here so every file-backed tensor shares them:
//!
//! * Writes are positional; a failed one, on whichever thread, fails every later
//!   call on the file (but the reads of a [`VecHistory`](super::VecHistory) that
//!   moves to memory: rows written back before are intact). [`SlabFile::finish_writes`] writes back and drops the
//!   written pages from the page cache, which is charged to the cgroup — an
//!   unbounded spill cache OOM-kills a job whose heap is within budget.
//! * Reads use a second `O_DIRECT` handle when the filesystem allows it (measured
//!   on the dev SATA SSD: 515 MB/s direct vs 359 MB/s buffered, and no cache
//!   growth) and the block is no shorter than [`DIRECT_MIN`], else buffered
//!   `pread`s whose pages are dropped right after.
//! * [`SlabFile::stream`] overlaps the read of block N+1 with the consumer's
//!   work on block N ([`super::stream`]).
//! * [`SlabFile::write_behind`] leaves a write to a helper thread while the
//!   caller makes the next block.

use super::os::{self, Advice};
use super::stream::{
    stream_panels, stream_unpacked, waiting, Lane, STREAM_BUFFER_BYTES, STREAM_MIN_BYTES,
};
use super::{scratch, trace};
use ferric_core::error::FerricError;
use std::fs::File;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock, PoisonError};
use std::thread::JoinHandle;

/// Alignment of `O_DIRECT` offsets, lengths and buffers.
pub const DIRECT_ALIGN: usize = 4096;

/// Fewest bytes of a direct read. The buffer of one is up to three
/// [`DIRECT_ALIGN`] longer than its rows, which no charge counts, and a run of
/// blocks shorter than a page would read each page several times.
pub const DIRECT_MIN: usize = 16 * DIRECT_ALIGN;

/// Bytes of a file that blocks written on an IO thread may leave in the page
/// cache before the thread waits for the disk and drops them.
const CACHED_MOST: u64 = STREAM_BUFFER_BYTES as u64;

/// Largest piece of a direct [`SlabFile::read_rows`]: the aligned buffer it
/// reads through is this big (and two alignments) at most. Not charged.
pub const DIRECT_READ_CHUNK: usize = 4 << 20;

fn io_err<'a>(what: &'a str, op: &'a str) -> impl Fn(std::io::Error) -> FerricError + 'a {
    move |e| FerricError::General(format!("{what}: scratch {op}: {e}"))
}

/// The file itself, shared with the writer thread: whichever thread meets a
/// failed write leaves the error where every other call finds it.
#[derive(Debug)]
struct Disk {
    file: File,
    what: String,
    /// The first write or write-back that failed. Its data is lost, so the file
    /// is of no use from then on.
    failed: OnceLock<String>,
    /// What IO threads wrote since the last [`Disk::evict`]: the bytes, and the
    /// range they lie in.
    cached: Mutex<(u64, Range<u64>)>,
    /// What a test allows to be written ([`scratch::with_room_for_writes`]).
    room: Option<scratch::WriteRoom>,
}

impl Disk {
    /// The first failure of a write, again. The system reports one once, while
    /// the rows it lost would read back as zeros for as long as the file lives.
    fn check_intact(&self) -> Result<(), FerricError> {
        match self.failed.get() {
            Some(e) => Err(FerricError::General(e.clone())),
            None => Ok(()),
        }
    }

    /// Keep the error of a write or write-back (`op`) for every later call.
    fn keep_failure(&self, op: &str, r: std::io::Result<()>) -> Result<(), FerricError> {
        if let Err(e) = r {
            let e = format!("{}: scratch {op}: {e}; the data is lost", self.what);
            self.failed.get_or_init(|| e);
        }
        self.check_intact()
    }

    /// Write `data` at byte `off`. The page cache is charged to the cgroup, and a
    /// file larger than the budget must not collect there: on an IO thread
    /// (`behind`) a large block starts on its way to the disk at once, and every
    /// [`CACHED_MOST`] bytes the thread waits for them and drops their pages.
    fn write_out(&self, off: u64, data: &[f64], behind: bool) -> Result<(), FerricError> {
        self.check_intact()?;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let written = self
            .take_room(bytes.len() as u64)
            .and_then(|()| os::write_all_at(&self.file, bytes, off));
        self.keep_failure("write", written)?;
        if behind && bytes.len() >= STREAM_MIN_BYTES {
            let len = bytes.len() as u64;
            self.keep_failure("write-back", os::start_write_back(&self.file, off, len))?;
            if let Some(r) = self.note_cached(off..off + len) {
                self.evict(r.start, r.end - r.start)?;
            }
        }
        Ok(())
    }

    fn take_room(&self, bytes: u64) -> std::io::Result<()> {
        let (order, take) = (Ordering::Relaxed, |r: u64| r.checked_sub(bytes));
        #[allow(deprecated)] // `try_update` is newer than the oldest toolchain
        match &self.room {
            Some(room) if room.fetch_update(order, order, take).is_err() => {
                Err(std::io::ErrorKind::StorageFull.into())
            }
            _ => Ok(()),
        }
    }

    /// Count the written `block`; the range to drop once there is enough of it.
    fn note_cached(&self, block: Range<u64>) -> Option<Range<u64>> {
        let mut c = self.cached.lock().unwrap_or_else(PoisonError::into_inner);
        let (held, range) = &mut *c;
        *range = if *held == 0 {
            block.clone()
        } else {
            range.start.min(block.start)..range.end.max(block.end)
        };
        *held += block.end - block.start;
        (*held >= CACHED_MOST).then(|| range.clone())
    }

    /// Write back a range (`len == 0`: to the end) and drop its pages, which
    /// stay after an error.
    fn evict(&self, off: u64, len: u64) -> Result<(), FerricError> {
        self.check_intact()?;
        let r = os::write_back_range(&self.file, off, len);
        self.keep_failure("write-back", r)?;
        os::fadvise(&self.file, off, len, Advice::DontNeed);
        *self.cached.lock().unwrap_or_else(PoisonError::into_inner) = (0, 0..0);
        Ok(())
    }
}

fn dead(what: &str) -> FerricError {
    FerricError::General(format!("{what}: scratch write: the writer thread died"))
}

/// The thread of [`SlabFile::write_behind`]. One block is on its way at most.
#[derive(Debug)]
struct Writer {
    /// Byte offset and contents of the next block.
    to_disk: mpsc::Sender<(u64, Vec<f64>)>,
    /// The buffer of a finished write; a failed one leaves its error in [`Disk`].
    back: mpsc::Receiver<Vec<f64>>,
    thread: JoinHandle<()>,
    /// The buffer between two writes.
    buf: Vec<f64>,
}

impl Writer {
    fn start(disk: &Arc<Disk>) -> std::io::Result<Self> {
        let disk = Arc::clone(disk);
        let (to_disk, blocks) = mpsc::channel::<(u64, Vec<f64>)>();
        let (done, back) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("scratch-write".into())
            .spawn(move || {
                for (off, buf) in blocks {
                    let _ = disk.write_out(off, &buf, true); // kept in `disk`
                    if done.send(buf).is_err() {
                        return;
                    }
                }
            })?;
        Ok(Self {
            to_disk,
            back,
            thread,
            buf: Vec::new(),
        })
    }

    fn stop(self) {
        drop(self.to_disk);
        let _ = self.thread.join();
    }
}

/// A file of `rows` rows of `len` f64 each, created unlinked in
/// [`scratch::scratch_dir`] and gone when dropped.
#[derive(Debug)]
pub struct SlabFile {
    disk: Arc<Disk>,
    direct: Option<File>,
    rows: usize,
    len: usize,
    /// Read and write calls so far, for [`trace::record_io`].
    calls: trace::IoCalls<AtomicU64>,
    /// The writer thread, from the first streamed write to `finish_writes`.
    writer: Mutex<Option<Writer>>,
    /// A block is with the writer thread.
    pending: AtomicBool,
}

impl Drop for SlabFile {
    fn drop(&mut self) {
        if let Some(w) = self.writer.get_mut().ok().and_then(Option::take) {
            w.stop();
        }
        trace::note_io(&self.disk.what, self.io_calls());
    }
}

impl SlabFile {
    /// Create a file for `rows × len` f64, after the free-space preflight.
    pub fn create(rows: usize, len: usize, what: &str) -> Result<Self, FerricError> {
        let bytes = (rows as u64).saturating_mul(len as u64).saturating_mul(8);
        scratch::preflight(bytes, what)?;
        Self::create_preflighted(rows, len, what)
    }

    /// [`create`](Self::create) for a caller that ran its own free-space
    /// preflight (with its own remedies) against [`scratch::scratch_dir`].
    pub fn create_preflighted(rows: usize, len: usize, what: &str) -> Result<Self, FerricError> {
        let bytes = (rows as u64).saturating_mul(len as u64).saturating_mul(8);
        let file = tempfile::tempfile_in(scratch::scratch_dir()).map_err(io_err(what, "create"))?;
        file.set_len(bytes).map_err(io_err(what, "size"))?;
        Ok(Self {
            disk: Arc::new(Disk {
                file,
                what: what.to_string(),
                failed: OnceLock::new(),
                cached: Mutex::new((0, 0..0)),
                room: scratch::write_room(),
            }),
            direct: None,
            rows,
            len,
            calls: trace::IoCalls::default(),
            writer: Mutex::new(None),
            pending: AtomicBool::new(false),
        })
    }

    /// Reads and writes this file has made, from any thread. Not counted: the
    /// probe of a new direct handle, and IO a caller drives through
    /// [`file`](Self::file).
    pub fn io_calls(&self) -> trace::IoCalls {
        trace::IoCalls {
            reads: self.calls.reads.load(Ordering::Relaxed),
            writes: self.calls.writes.load(Ordering::Relaxed),
        }
    }

    fn count_read(&self) {
        self.calls.reads.fetch_add(1, Ordering::Relaxed);
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// f64 per row.
    pub fn row_len(&self) -> usize {
        self.len
    }

    /// The label used in messages.
    pub fn what(&self) -> &str {
        &self.disk.what
    }

    /// The underlying (buffered) handle, for callers that drive their own IO
    /// pattern through [`os`].
    pub fn file(&self) -> &File {
        &self.disk.file
    }

    fn check_range(&self, r0: usize, n: usize, got: usize) -> Result<(), FerricError> {
        if r0 + n > self.rows || got != n * self.len {
            return Err(FerricError::General(format!(
                "{}: rows {r0}..{} of {} with a buffer of {got} f64 (rows of {})",
                self.disk.what,
                r0 + n,
                self.rows,
                self.len
            )));
        }
        Ok(())
    }

    /// Write `data` (whole rows) starting at row `r0`.
    ///
    /// # Errors
    ///
    /// Rows out of range, a failed write, or one that failed before.
    pub fn write_rows(&mut self, r0: usize, data: &[f64]) -> Result<(), FerricError> {
        let n = data.len().checked_div(self.len).unwrap_or(0);
        self.check_range(r0, n, data.len())?;
        self.write_elems(r0 * self.len, data, false)
    }

    /// Write `data` from element `e0` on, `behind` from an IO thread. For a pass,
    /// which borrows the file for
    /// writing and reads and writes it from one thread.
    ///
    /// A direct handle stays valid: the kernel writes back the dirty pages of the
    /// range a direct read asks for (`os::write_back`).
    pub(super) fn write_elems(
        &self,
        e0: usize,
        data: &[f64],
        behind: bool,
    ) -> Result<(), FerricError> {
        self.settle()?;
        self.calls.writes.fetch_add(1, Ordering::Relaxed);
        self.disk.write_out(8 * e0 as u64, data, behind)
    }

    /// [`write_rows`](Self::write_rows) on a helper thread: `data` is copied and
    /// the call returns once the block before it is written. Holds one more
    /// buffer of `data`'s size until [`finish_writes`](Self::finish_writes); the
    /// caller charges it. Small blocks are written at once.
    ///
    /// Reads wait for the block that is on its way, so they see it.
    ///
    /// # Errors
    ///
    /// Of this block when it is written at once, else of an earlier one. The
    /// last block's error comes from the next call on the file and every one
    /// after it, [`finish_writes`](Self::finish_writes) included.
    pub fn write_behind(&mut self, r0: usize, data: &[f64]) -> Result<(), FerricError> {
        if data.len() * 8 < STREAM_MIN_BYTES {
            return self.write_rows(r0, data);
        }
        let n = data.len().checked_div(self.len).unwrap_or(0);
        self.check_range(r0, n, data.len())?;
        self.settle()?;
        let slot = self.writer.get_mut().map_err(|_| dead(&self.disk.what))?;
        let w = match slot {
            Some(w) => w,
            None => {
                slot.insert(Writer::start(&self.disk).map_err(io_err(&self.disk.what, "write"))?)
            }
        };
        let mut buf = std::mem::take(&mut w.buf);
        buf.clear();
        buf.reserve_exact(data.len());
        buf.extend_from_slice(data);
        self.calls.writes.fetch_add(1, Ordering::Relaxed);
        let off = (r0 * self.len * 8) as u64;
        w.to_disk
            .send((off, buf))
            .map_err(|_| dead(&self.disk.what))?;
        self.pending.store(true, Ordering::Release);
        Ok(())
    }

    /// Wait for the block with the writer thread, if there is one, and fail if a
    /// write of this file ever did. First thing in every call that reads or
    /// writes.
    fn settle(&self) -> Result<(), FerricError> {
        if self.pending.load(Ordering::Acquire) {
            let mut writer = self.writer.lock().map_err(|_| dead(&self.disk.what))?;
            // Another reader may have waited for it meanwhile.
            if self.pending.load(Ordering::Acquire) {
                let w = writer.as_mut().ok_or_else(|| dead(&self.disk.what))?;
                let buf = waiting(|| w.back.recv());
                self.pending.store(false, Ordering::Release);
                match buf {
                    Ok(buf) => w.buf = buf,
                    // Whether the block was written is not known.
                    Err(_) => {
                        let died = std::io::Error::other("the writer thread died");
                        self.disk.keep_failure("write", Err(died))?;
                    }
                }
            }
        }
        self.disk.check_intact()
    }

    /// Write back the written pages and drop them from the page cache, then probe for a
    /// direct read handle if there is none yet. Call once a write phase is over; reads work
    /// without it (buffered), only slower and with cache growth.
    ///
    /// # Errors
    ///
    /// A write of this file failed, now or before: some of its rows are lost.
    pub fn finish_writes(&mut self) -> Result<(), FerricError> {
        let written = self.settle();
        if let Some(w) = self
            .writer
            .get_mut()
            .map_err(|_| dead(&self.disk.what))?
            .take()
        {
            w.stop();
        }
        written?;
        self.drop_written_pages()?;
        if self.direct.is_none() {
            self.direct = self.open_direct();
        }
        Ok(())
    }

    /// Write back and drop the written pages from the page cache, mid-write. IO
    /// threads drop what they wrote themselves as it adds up; this is for the
    /// blocks a caller writes itself.
    ///
    /// # Errors
    ///
    /// As [`finish_writes`](Self::finish_writes); the pages then stay.
    pub fn drop_written_pages(&self) -> Result<(), FerricError> {
        // DONTNEED drops only clean pages, so they are written back first. No
        // journal commit: the file is unlinked scratch.
        self.settle()?;
        waiting(|| self.disk.evict(0, 0))
    }

    /// A read-only `O_DIRECT` handle on the same file, or `None` when the
    /// filesystem refuses direct IO (tmpfs, some network mounts) or a probe read
    /// fails.
    fn open_direct(&self) -> Option<File> {
        if self.rows * self.len == 0 {
            return None;
        }
        let direct = os::open_direct_handle(&self.disk.file)?;
        let mut raw = vec![0.0_f64; 2 * DIRECT_ALIGN / 8];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut raw[..]);
        let s0 = bytes.as_ptr().align_offset(DIRECT_ALIGN);
        os::read_at(&direct, &mut bytes[s0..s0 + DIRECT_ALIGN], 0)
            .ok()
            .map(|_| direct)
    }

    /// The direct handle, for a read of `len` bytes that is worth its padding.
    fn direct_for(&self, len: usize) -> Option<&File> {
        self.direct.as_ref().filter(|_| len >= DIRECT_MIN)
    }

    /// Read `out` from byte `off` through the page cache, and drop the pages
    /// (advisory). The first page goes whole, since the kernel skips partial ones
    /// and the rows before it were read already; a partial last page stays for the
    /// next read.
    fn read_buffered(&self, off: usize, out: &mut [f64]) -> Result<(), FerricError> {
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(out);
        self.count_read();
        os::read_exact_at(&self.disk.file, bytes, off as u64)
            .map_err(io_err(&self.disk.what, "read"))?;
        let off_a = off / DIRECT_ALIGN * DIRECT_ALIGN;
        let len = (off + bytes.len() - off_a) as u64;
        os::fadvise(&self.disk.file, off_a as u64, len, Advice::DontNeed);
        Ok(())
    }

    /// Read rows `[r0, r0+n)` into a fresh buffer; the rows start at element
    /// `start` of the returned `Vec` (direct reads land at an aligned address
    /// inside an over-allocated buffer).
    pub fn read_block(&self, r0: usize, n: usize) -> Result<Chunk, FerricError> {
        self.check_range(r0, n, n * self.len)?;
        self.settle()?;
        let off = r0 * self.len * 8;
        let len = n * self.len * 8;
        let Some(direct) = self.direct_for(len) else {
            let mut buf = vec![0.0_f64; n * self.len];
            self.read_buffered(off, &mut buf)?;
            let len = buf.len();
            return Ok(Chunk {
                r0,
                buf,
                start: 0,
                len,
            });
        };
        let mut buf = Vec::new();
        let start = self.read_direct(direct, (off, len), &mut buf)?;
        Ok(Chunk {
            r0,
            buf,
            start,
            len: n * self.len,
        })
    }

    /// Read `len` bytes at `off` (both multiples of 8) through the direct
    /// handle into `buf`, grown to the aligned length where it is shorter.
    /// Returns the element of `buf` they start at.
    fn read_direct(
        &self,
        direct: &File,
        (off, len): (usize, usize),
        buf: &mut Vec<f64>,
    ) -> Result<usize, FerricError> {
        let off_a = off / DIRECT_ALIGN * DIRECT_ALIGN;
        let total = (off + len).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN - off_a;
        let elems = (total + DIRECT_ALIGN) / 8;
        if buf.len() < elems {
            // The old buffer goes first: never two at once.
            *buf = Vec::new();
            *buf = vec![0.0_f64; elems];
        }
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut buf[..]);
        let s0 = bytes.as_ptr().align_offset(DIRECT_ALIGN);
        let need = off + len - off_a;
        let mut done = 0usize;
        while done < need {
            // A short read is legal at the end of the file; zero progress is not.
            self.count_read();
            let got = os::read_at(
                direct,
                &mut bytes[s0 + done..s0 + total],
                (off_a + done) as u64,
            )
            .map_err(io_err(&self.disk.what, "read"))?;
            if got == 0 {
                return Err(FerricError::General(format!(
                    "{}: scratch read: unexpected end of file",
                    self.disk.what
                )));
            }
            done += got;
        }
        Ok((s0 + off - off_a) / 8)
    }

    /// Read rows `[r0, r0+n)` into `out` (exactly `n × row_len` long). Holds no
    /// second copy of them: a direct read goes through a buffer of
    /// [`DIRECT_READ_CHUNK`] bytes, piece by piece.
    pub fn read_rows(&self, r0: usize, out: &mut [f64]) -> Result<(), FerricError> {
        let n = out.len().checked_div(self.len).unwrap_or(0);
        self.check_range(r0, n, out.len())?;
        self.settle()?;
        let off = r0 * self.len * 8;
        let Some(direct) = self.direct_for(8 * out.len()) else {
            return self.read_buffered(off, out);
        };
        let mut buf = Vec::new();
        let mut at = off;
        for piece in out.chunks_mut(DIRECT_READ_CHUNK / 8) {
            let len = piece.len() * 8;
            let start = self.read_direct(direct, (at, len), &mut buf)?;
            piece.copy_from_slice(&buf[start..start + piece.len()]);
            at += len;
        }
        Ok(())
    }

    /// [`read_rows`](Self::read_rows) of rows an earlier
    /// [`finish_writes`](Self::finish_writes) found on the disk, from a file whose
    /// later writes may have failed: those lose only their own rows.
    pub(super) fn read_finished_rows(&self, r0: usize, out: &mut [f64]) -> Result<(), FerricError> {
        let n = out.len().checked_div(self.len).unwrap_or(0);
        self.check_range(r0, n, out.len())?;
        // waits for the writer thread; the failure is the caller's to handle
        let _ = self.settle();
        self.read_buffered(r0 * self.len * 8, out)
    }

    /// Rows `[r0, r0+n)` read into `buf` in one call and lent from there, for a
    /// caller that reads block after block through one buffer. `buf` grows to
    /// the rows and at most three [`DIRECT_ALIGN`]s, and is the only copy.
    pub fn read_into<'b>(
        &self,
        r0: usize,
        n: usize,
        buf: &'b mut Vec<f64>,
    ) -> Result<&'b mut [f64], FerricError> {
        let elems = n * self.len;
        self.check_range(r0, n, elems)?;
        let start = self.read_start(r0 * self.len, elems, buf)?;
        Ok(&mut buf[start..start + elems])
    }

    /// A buffer that [`read_start`](Self::read_start) never has to replace for up
    /// to `n` elements.
    pub(super) fn buffer(&self, n: usize) -> Vec<f64> {
        // The range is widened to whole pages at both ends, and the buffer
        // starts anywhere in a page.
        let pages = self.direct_for(8 * n).map_or(0, |_| 3 * DIRECT_ALIGN / 8);
        vec![0.0; n + pages]
    }

    /// Elements `[e0, e0+n)` read into `buf` in one call; they start at the
    /// element of `buf` returned.
    pub(super) fn read_start(
        &self,
        e0: usize,
        n: usize,
        buf: &mut Vec<f64>,
    ) -> Result<usize, FerricError> {
        self.settle()?;
        if n == 0 {
            return Ok(0);
        }
        if let Some(direct) = self.direct_for(8 * n) {
            return self.read_direct(direct, (8 * e0, 8 * n), buf);
        }
        if buf.len() < n {
            *buf = Vec::new();
            *buf = vec![0.0_f64; n];
        }
        self.read_buffered(8 * e0, &mut buf[..n])?;
        Ok(0)
    }

    /// Every row in blocks of `step`, in order, `f(r0, rows)`: the next block is
    /// read while `f` works on this one.
    pub fn stream(
        &self,
        step: usize,
        mut f: impl FnMut(usize, &[f64]) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let step = step.max(1);
        let blocks = (0..self.rows).step_by(step);
        let spans = blocks.map(|r0| (r0 * self.len, step.min(self.rows - r0) * self.len));
        let lane = Lane::read(self, spans.collect());
        stream_panels(vec![lane], true, |k, rows, _| f(k * step, rows[0]))
    }

    /// Every row in blocks of `step`, in order, for a caller that unpacks them:
    /// `take(state, r0, rows)`, then `work(state, r0)`, while which the next
    /// block is read into the same buffer. Holds one block.
    pub fn stream_unpacked<S>(
        &self,
        step: usize,
        state: &mut S,
        mut take: impl FnMut(&mut S, usize, &[f64]) -> Result<(), FerricError>,
        mut work: impl FnMut(&mut S, usize) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let step = step.max(1);
        let blocks = (0..self.rows).step_by(step);
        let spans = blocks.map(|r0| (r0 * self.len, step.min(self.rows - r0) * self.len));
        stream_unpacked(
            self,
            &spans.collect::<Vec<_>>(),
            state,
            |s, k, rows| take(s, k * step, rows),
            |s, k| work(s, k * step),
        )
    }

    /// A file every write to which fails for want of space, and whose reads give
    /// zeros (tests).
    #[cfg(all(test, target_os = "linux"))]
    pub(super) fn on_full_device(rows: usize, len: usize) -> Self {
        let full = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/full");
        Self {
            disk: Arc::new(Disk {
                file: full.expect("/dev/full"),
                what: "test full disk".into(),
                failed: OnceLock::new(),
                cached: Mutex::new((0, 0..0)),
                room: scratch::write_room(),
            }),
            direct: None,
            rows,
            len,
            calls: trace::IoCalls::default(),
            writer: Mutex::new(None),
            pending: AtomicBool::new(false),
        }
    }
}

/// One block of rows read from a [`SlabFile`].
#[derive(Debug)]
pub struct Chunk {
    /// First row of the block.
    pub r0: usize,
    /// The buffer; rows start at `start`.
    pub buf: Vec<f64>,
    /// Element offset of the first row in `buf`.
    pub start: usize,
    /// Elements of the block (rows × row length) from `start`.
    pub len: usize,
}

impl Chunk {
    /// The rows of the block.
    pub fn rows(&self) -> &[f64] {
        &self.buf[self.start..self.start + self.len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(rows: usize, len: usize) -> Vec<f64> {
        (0..rows * len)
            .map(|x| (x as f64).sin() * 1e3 + 0.5)
            .collect()
    }

    #[test]
    fn round_trip_buffered_and_direct() {
        let (rows, len) = (37, 2049); // not 4096-aligned; blocks over DIRECT_MIN
        let data = filled(rows, len);
        let mut f = SlabFile::create(rows, len, "test slab").unwrap();
        f.write_rows(0, &data[..10 * len]).unwrap();
        f.write_rows(10, &data[10 * len..]).unwrap();
        // Buffered (before finish_writes).
        let mut out = vec![0.0; 7 * len];
        f.read_rows(3, &mut out[..5 * len]).unwrap();
        assert_eq!(out[..5 * len], data[3 * len..8 * len]);
        // Direct if the filesystem allows it, else buffered again.
        f.finish_writes().unwrap();
        f.read_rows(30, &mut out[..7 * len]).unwrap();
        assert_eq!(out[..7 * len], data[30 * len..]);
        let mut seen = Vec::new();
        f.stream(8, |r0, rows| {
            assert_eq!(rows, &data[r0 * len..r0 * len + rows.len()]);
            seen.push(r0);
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, vec![0, 8, 16, 24, 32]);
    }

    /// Many small files, each written, read back and written again, as the
    /// ragged PCG does with its vectors. `finish_writes` waits for no journal
    /// commit, so this is where a direct read that missed the page cache's data
    /// would return zeros or the round before.
    #[test]
    fn small_rewritten_files_read_back_what_was_written_last() {
        let (rows, len) = (5, 2053); // the whole file is a direct read, a row is not
        let mut files: Vec<SlabFile> = (0..64)
            .map(|_| SlabFile::create(rows, len, "test slab").unwrap())
            .collect();
        let value = |round: usize, k: usize, x: usize| (round * 1_000_000 + k * 1000 + x) as f64;
        for round in 1..=4 {
            for (k, f) in files.iter_mut().enumerate() {
                let data: Vec<f64> = (0..rows * len).map(|x| value(round, k, x)).collect();
                f.write_rows(0, &data).unwrap();
                f.finish_writes().unwrap();
                let mut out = vec![0.0; rows * len];
                f.read_rows(0, &mut out).unwrap();
                assert_eq!(out, data, "round {round}, file {k}");
            }
            // Again once every file is written.
            for (k, f) in files.iter().enumerate() {
                let last = f.read_block(rows - 1, 1).unwrap();
                let want: Vec<f64> = ((rows - 1) * len..rows * len)
                    .map(|x| value(round, k, x))
                    .collect();
                assert_eq!(last.rows(), want, "round {round}, file {k}");
            }
        }
    }

    /// A panel is read, changed and written back while the panels before it are
    /// still dirty in the page cache; the reads go through the direct handle the
    /// first `finish_writes` opened. One read and one write per panel.
    #[test]
    fn panels_updated_in_place_read_back_what_was_written() {
        // Panels end inside a 4096-byte page, and all but the last are direct reads.
        let (rows, len, step) = (40, 1201, 7);
        let mut f = SlabFile::create(rows, len, "test slab").unwrap();
        f.write_rows(0, &filled(rows, len)).unwrap();
        f.finish_writes().unwrap();
        let before = f.io_calls();
        let mut buf = Vec::new();
        for _ in 0..3 {
            for r0 in (0..rows).step_by(step) {
                let n = step.min(rows - r0);
                let panel = f.read_into(r0, n, &mut buf).unwrap();
                panel.iter_mut().for_each(|x| *x += 1.0);
                let panel = panel.to_vec();
                f.write_rows(r0, &panel).unwrap();
            }
        }
        let after = f.io_calls();
        let sweeps = 3 * rows.div_ceil(step) as u64;
        assert_eq!(after.reads - before.reads, sweeps);
        assert_eq!(after.writes - before.writes, sweeps);
        let mut out = vec![0.0; rows * len];
        f.read_rows(0, &mut out).unwrap();
        let want: Vec<f64> = filled(rows, len)
            .iter()
            .map(|x| x + 1.0 + 1.0 + 1.0)
            .collect();
        assert_eq!(out, want);
        assert!(f.read_into(rows, 1, &mut buf).is_err());
        assert!(f.read_into(rows, 0, &mut buf).unwrap().is_empty());
    }

    /// Pages of `file` in the page cache, and its pages in all.
    #[cfg(target_os = "linux")]
    fn cached_pages(file: &File) -> (usize, usize) {
        use std::os::unix::io::AsRawFd;
        let bytes = file.metadata().unwrap().len() as usize;
        // SAFETY: a read-only shared mapping of the whole file, never read
        // through; `seen` has one byte per page, which is what mincore writes.
        unsafe {
            let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            let mut seen = vec![0u8; bytes.div_ceil(page)];
            let map = libc::mmap(
                std::ptr::null_mut(),
                bytes,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            );
            assert_ne!(map, libc::MAP_FAILED);
            assert_eq!(libc::mincore(map, bytes, seen.as_mut_ptr()), 0);
            libc::munmap(map, bytes);
            (seen.iter().filter(|&&p| p & 1 == 1).count(), seen.len())
        }
    }

    /// The page cache is charged to the cgroup, so a file larger than the
    /// budget must leave it as it is written. Fails without the write-back in
    /// `drop_written_pages`: dirty pages cannot be dropped.
    ///
    /// On request: `DONTNEED` is a hint, and the kernel may keep a page another
    /// process or a huge page still holds.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "reads the page cache, which other processes move: run on a quiet machine"]
    fn written_pages_leave_the_page_cache_block_by_block() {
        let (blocks, rows, len) = (4, 8, 1 << 17); // 8 MiB per block
        let mut f = SlabFile::create(blocks * rows, len, "test slab").unwrap();
        if f.open_direct().is_none() {
            eprintln!("skipped: this scratch directory lives in the page cache (tmpfs)");
            return;
        }
        let data = filled(rows, len);
        for b in 0..blocks {
            f.write_rows(b * rows, &data).unwrap();
            let (held, all) = cached_pages(f.file());
            // Memory pressure may have written and dropped them already.
            if held < all / blocks / 2 {
                eprintln!("note: block {b}: only {held} of {all} pages were still cached");
            }
            f.drop_written_pages().unwrap();
            let (held, _) = cached_pages(f.file());
            assert!(
                held <= all / blocks / 10,
                "block {b}: {held} of {all} pages"
            );
        }
        let last = f.read_block((blocks - 1) * rows, rows).unwrap();
        assert_eq!(last.rows(), data);
    }

    /// A block shorter than `DIRECT_MIN` is held in a buffer of its rows alone,
    /// a longer one in at most three alignments more, fresh or streamed; the rows
    /// are the same.
    #[test]
    fn short_blocks_are_read_without_padding() {
        let (rows, len) = (300, 225); // 1.8 kB rows, 540 kB in all
        let data = filled(rows, len);
        let mut f = SlabFile::create(rows, len, "test slab").unwrap();
        f.write_rows(0, &data).unwrap();
        f.finish_writes().unwrap();
        let most = DIRECT_MIN / (8 * len);
        for (n, padding) in [(1, 0), (2, 0), (most, 0), (most + 1, 3 * DIRECT_ALIGN / 8)] {
            let mut streamed = f.buffer(n * len);
            assert!(streamed.len() <= n * len + padding, "{n} rows, streamed");
            for r0 in (0..=rows - n).step_by(n) {
                let want = &data[r0 * len..(r0 + n) * len];
                let c = f.read_block(r0, n).unwrap();
                assert_eq!(c.rows(), want);
                let held = c.buf.len();
                assert!(held <= n * len + padding, "{n} rows at {r0}: {held} f64");
                let held = streamed.capacity();
                assert_eq!(f.read_into(r0, n, &mut streamed).unwrap(), want);
                assert_eq!(streamed.capacity(), held, "{n} rows at {r0}");
            }
        }
    }

    #[test]
    fn out_of_range_is_an_error() {
        let mut f = SlabFile::create(4, 3, "test slab").unwrap();
        assert!(f.write_rows(3, &[0.0; 6]).is_err());
        assert!(f.write_rows(0, &[0.0; 4]).is_err()); // not whole rows
        let mut out = [0.0; 3];
        assert!(f.read_rows(4, &mut out).is_err());
    }

    /// Streamed writes: read back while one is on its way, in any order of
    /// blocks, and whole after `finish_writes`.
    #[test]
    fn blocks_written_behind_read_back_at_once_and_at_the_end() {
        let (rows, len, step) = (24, 20_000, 5); // 800 kB a block
        let data = filled(rows, len);
        let mut f = SlabFile::create(rows, len, "test slab").unwrap();
        for round in 0..2 {
            for r0 in (0..rows).step_by(step).rev() {
                let r1 = (r0 + step).min(rows);
                f.write_behind(r0, &data[r0 * len..r1 * len]).unwrap();
                if r0 == 10 {
                    let mut out = vec![0.0; len];
                    f.read_rows(r1 - 1, &mut out).unwrap();
                    assert_eq!(out, data[(r1 - 1) * len..r1 * len], "round {round}");
                }
            }
            f.finish_writes().unwrap();
            let mut out = vec![0.0; rows * len];
            f.read_rows(0, &mut out).unwrap();
            assert_eq!(out, data, "round {round}");
        }
        assert_eq!(f.io_calls().writes, 2 * rows.div_ceil(step) as u64);
        assert!(f.write_behind(rows, &data[..2 * len]).is_err());
        // dropped with a block on its way
        f.write_behind(0, &data).unwrap();
    }

    /// Blocks written on the IO thread collect in the page cache up to
    /// `CACHED_MOST`, in any order, and no further: one wait for many blocks.
    /// Catches: a wait for every block, and pages that are never dropped.
    #[test]
    fn blocks_written_behind_leave_the_cache_together() {
        let (blocks, len) = (20, 1 << 19); // 4 MiB a block, 80 MiB in all
        let mut f = SlabFile::create(blocks, len, "test slab").unwrap();
        let data = filled(1, len);
        let held = |f: &SlabFile| f.disk.cached.lock().unwrap().0 / (8 * len as u64);
        let mut seen = Vec::new();
        for b in (0..blocks).rev() {
            f.write_behind(b, &data).unwrap();
            f.settle().unwrap();
            seen.push(held(&f));
        }
        // The 16th block makes it 64 MiB.
        let want: Vec<u64> = (1..16).chain(0..=4).collect();
        assert_eq!(seen, want);
        f.finish_writes().unwrap();
        assert_eq!(held(&f), 0);
        assert_eq!(f.read_block(3, 1).unwrap().rows(), data);
    }

    /// Every call on `f` that reads or writes fails with `first`.
    #[cfg(target_os = "linux")]
    fn all_fail_with(mut f: SlabFile, first: &str) {
        let (rows, len) = (f.rows(), f.row_len());
        let data = vec![2.0; rows * len];
        let (mut out, mut buf) = (vec![0.0; len], Vec::new());
        let ok = |_: &mut (), _: usize, _: &[f64]| Ok(());
        for (what, r) in [
            ("read_rows", f.read_rows(0, &mut out)),
            ("read_block", f.read_block(0, 1).map(|_| ())),
            ("read_into", f.read_into(0, 1, &mut buf).map(|_| ())),
            ("no rows", f.read_into(0, 0, &mut buf).map(|_| ())),
            ("stream", f.stream(2, |_, _| Ok(()))),
            (
                "stream_unpacked",
                f.stream_unpacked(2, &mut (), ok, |_, _| Ok(())),
            ),
            ("drop_written_pages", f.drop_written_pages()),
            ("write_rows", f.write_rows(0, &data)),
            ("write_behind", f.write_behind(0, &data)),
            ("finish_writes", f.finish_writes()),
            ("finish_writes again", f.finish_writes()),
        ] {
            assert_eq!(r.expect_err(what).to_string(), first, "{what}");
        }
    }

    /// A write-back that fails loses rows, which then read as zeros (`set_len`
    /// made the file), and the system reports it once. Every later call must
    /// fail with it, `finish_writes` included, whichever thread met it. Catches:
    /// the error dropped, or swallowed by a second sync, or returned by one call
    /// only, or left on the writer thread.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_write_back_is_never_forgotten() {
        let (rows, len) = (4, 50_000); // 1.6 MB: large enough to be streamed
        let data = filled(rows, len);
        for way in ["mid-write", "at the end", "writer thread", "pass"] {
            let mut f = SlabFile::create(rows, len, "test slab").unwrap();
            f.write_rows(0, &data).unwrap();
            os::fail_next_write_back(f.file(), libc::EIO);
            let first = match way {
                "mid-write" => f.drop_written_pages(),
                "at the end" => f.finish_writes(),
                "writer thread" => {
                    f.write_behind(0, &data).unwrap();
                    f.read_rows(0, &mut vec![0.0; len])
                }
                _ => {
                    let spans = (0..rows).map(|r| (r * len, len)).collect();
                    let lane = Lane::write(&mut f, false, spans);
                    stream_panels(vec![lane], true, |_, _, w| {
                        w[0].fill(1.0);
                        Ok(())
                    })
                }
            };
            let first = first.expect_err(way).to_string();
            assert!(first.contains("test slab: scratch write-back"), "{first}");
            // The next write-back of the file itself would succeed.
            assert!(os::take_next_error(f.file()).is_none(), "{way}");
            os::write_back(f.file()).unwrap();
            all_fail_with(f, &first);
        }
    }

    /// A system without `sync_file_range` is no failure: the full sync does it.
    #[cfg(target_os = "linux")]
    #[test]
    fn an_unknown_sync_call_falls_back_to_the_full_sync() {
        for code in [libc::EINVAL, libc::ENOSYS, libc::EOPNOTSUPP] {
            let mut f = SlabFile::create(2, 3, "test slab").unwrap();
            f.write_rows(0, &[1.5; 6]).unwrap();
            os::fail_next_write_back(f.file(), code);
            f.finish_writes().unwrap();
            assert!(os::take_next_error(f.file()).is_none());
            assert_eq!(f.read_block(0, 2).unwrap().rows(), [1.5; 6]);
        }
    }

    /// The error of a streamed write comes from the next call and stays.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_streamed_write_is_never_forgotten() {
        let (rows, len) = (4, 50_000);
        let data = filled(rows, len);
        for finish in [true, false] {
            let mut f = SlabFile::on_full_device(rows, len);
            f.write_behind(0, &data).unwrap();
            let first = if finish {
                f.finish_writes()
            } else {
                f.write_behind(0, &data)
            };
            let first = first.unwrap_err().to_string();
            assert!(first.contains("scratch write: "), "{first}");
            all_fail_with(f, &first);
        }
    }
}
