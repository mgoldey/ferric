//! [`SlabFile`]: an unlinked scratch file of fixed-length f64 rows.
//!
//! The only file IO for tensor data in the workspace. The direct-IO probe, the
//! aligned direct read, the page-cache hints and the read-ahead pipeline are the
//! 3-index spill's, moved here so every file-backed tensor shares them:
//!
//! * Writes are positional; [`SlabFile::finish_writes`] writes back and drops the
//!   written pages from the page cache, which is charged to the cgroup — an
//!   unbounded spill cache OOM-kills a job whose heap is within budget.
//! * Reads use a second `O_DIRECT` handle when the filesystem allows it (measured
//!   on the dev SATA SSD: 515 MB/s direct vs 359 MB/s buffered, and no cache
//!   growth), else buffered `pread`s whose pages are dropped right after.
//! * [`read_ahead`] overlaps the read of block N+1 with the consumer's work on
//!   block N on a helper thread, and checks that every row arrived.

use super::os::{self, Advice};
use super::{scratch, trace};
use ferric_core::error::FerricError;
use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};

/// Alignment of `O_DIRECT` offsets, lengths and buffers.
pub const DIRECT_ALIGN: usize = 4096;

/// Largest piece of a direct [`SlabFile::read_rows`]: the aligned buffer it
/// reads through is this big (and two alignments) at most. Not charged.
pub const DIRECT_READ_CHUNK: usize = 4 << 20;

fn io_err<'a>(what: &'a str, op: &'a str) -> impl Fn(std::io::Error) -> FerricError + 'a {
    move |e| FerricError::General(format!("{what}: scratch {op}: {e}"))
}

/// A file of `rows` rows of `len` f64 each, created unlinked in
/// [`scratch::scratch_dir`] and gone when dropped.
#[derive(Debug)]
pub struct SlabFile {
    file: File,
    direct: Option<File>,
    rows: usize,
    len: usize,
    what: String,
    /// Read and write calls so far, for [`trace::record_io`].
    calls: trace::IoCalls<AtomicU64>,
}

impl Drop for SlabFile {
    fn drop(&mut self) {
        trace::note_io(&self.what, self.io_calls());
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
            file,
            direct: None,
            rows,
            len,
            what: what.to_string(),
            calls: trace::IoCalls::default(),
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
        &self.what
    }

    /// The underlying (buffered) handle, for callers that drive their own IO
    /// pattern through [`os`].
    pub fn file(&self) -> &File {
        &self.file
    }

    fn check_range(&self, r0: usize, n: usize, got: usize) -> Result<(), FerricError> {
        if r0 + n > self.rows || got != n * self.len {
            return Err(FerricError::General(format!(
                "{}: rows {r0}..{} of {} with a buffer of {got} f64 (rows of {})",
                self.what,
                r0 + n,
                self.rows,
                self.len
            )));
        }
        Ok(())
    }

    /// Write `data` (whole rows) starting at row `r0`.
    pub fn write_rows(&mut self, r0: usize, data: &[f64]) -> Result<(), FerricError> {
        let n = data.len().checked_div(self.len).unwrap_or(0);
        self.check_range(r0, n, data.len())?;
        // A direct handle stays valid: the kernel writes back the dirty pages of
        // the range a direct read asks for (`os::write_back`), and `&mut self`
        // keeps reads out while this runs.
        self.calls.writes.fetch_add(1, Ordering::Relaxed);
        os::write_all_at(
            &self.file,
            bytemuck::cast_slice(data),
            (r0 * self.len * 8) as u64,
        )
        .map_err(io_err(&self.what, "write"))
    }

    /// Write back the written pages and drop them from the page cache, then probe for a
    /// direct read handle if there is none yet. Call once a write phase is over; reads work without it
    /// (buffered), only slower and with cache growth.
    pub fn finish_writes(&mut self) {
        self.drop_written_pages();
        if self.direct.is_none() {
            self.direct = self.open_direct();
        }
    }

    /// Write back and drop the written pages from the page cache, mid-write. A writer
    /// of a larger-than-budget file calls this after each block so the
    /// cgroup-charged cache never holds the whole file.
    pub fn drop_written_pages(&self) {
        // DONTNEED drops only clean pages, so write them back first. Advisory
        // throughout: no journal commit, the file is unlinked scratch.
        let _ = os::write_back(&self.file);
        os::fadvise(&self.file, 0, 0, Advice::DontNeed);
    }

    /// A read-only `O_DIRECT` handle on the same file, or `None` when the
    /// filesystem refuses direct IO (tmpfs, some network mounts) or a probe read
    /// fails.
    fn open_direct(&self) -> Option<File> {
        if self.rows * self.len == 0 {
            return None;
        }
        let direct = os::open_direct_handle(&self.file)?;
        let mut raw = vec![0.0_f64; 2 * DIRECT_ALIGN / 8];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut raw[..]);
        let s0 = bytes.as_ptr().align_offset(DIRECT_ALIGN);
        os::read_at(&direct, &mut bytes[s0..s0 + DIRECT_ALIGN], 0)
            .ok()
            .map(|_| direct)
    }

    /// Read rows `[r0, r0+n)` into a fresh buffer; the rows start at element
    /// `start` of the returned `Vec` (direct reads land at an aligned address
    /// inside an over-allocated buffer).
    pub fn read_block(&self, r0: usize, n: usize) -> Result<Chunk, FerricError> {
        self.check_range(r0, n, n * self.len)?;
        let off = r0 * self.len * 8;
        let len = n * self.len * 8;
        let Some(direct) = self.direct.as_ref() else {
            let mut buf = vec![0.0_f64; n * self.len];
            self.count_read();
            os::read_exact_at(
                &self.file,
                bytemuck::cast_slice_mut(&mut buf[..]),
                off as u64,
            )
            .map_err(io_err(&self.what, "read"))?;
            // The range is copied out: drop its pages (advisory).
            os::fadvise(&self.file, off as u64, len as u64, Advice::DontNeed);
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
            .map_err(io_err(&self.what, "read"))?;
            if got == 0 {
                return Err(FerricError::General(format!(
                    "{}: scratch read: unexpected end of file",
                    self.what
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
        let off = r0 * self.len * 8;
        let Some(direct) = self.direct.as_ref() else {
            let off = off as u64;
            self.count_read();
            os::read_exact_at(&self.file, bytemuck::cast_slice_mut(out), off)
                .map_err(io_err(&self.what, "read"))?;
            os::fadvise(&self.file, off, (out.len() * 8) as u64, Advice::DontNeed);
            return Ok(());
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
        if elems == 0 {
            return Ok(&mut []);
        }
        let start = match self.direct.as_ref() {
            Some(direct) => self.read_direct(direct, (r0 * self.len * 8, elems * 8), buf)?,
            None => {
                if buf.len() < elems {
                    *buf = Vec::new();
                    *buf = vec![0.0_f64; elems];
                }
                self.read_rows(r0, &mut buf[..elems])?;
                0
            }
        };
        Ok(&mut buf[start..start + elems])
    }

    /// Stream every row in blocks of `step` rows with read-ahead: `f(r0, rows)`.
    pub fn stream(
        &self,
        step: usize,
        f: impl FnMut(usize, &[f64]) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        if self.direct.is_none() {
            os::fadvise(&self.file, 0, 0, Advice::Sequential);
        }
        read_ahead(
            self.rows,
            step.max(1),
            self.len,
            |r0, n| self.read_block(r0, n),
            f,
        )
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

/// The read-ahead pipeline: a helper thread reads blocks of `step` rows of
/// `row_len` f64 with `read(r0, n)` and hands them over a rendezvous channel, so
/// the read of block N+1 runs while `f(r0, rows)` works on block N.
///
/// At most two blocks are live, the two a disk tensor is charged for
/// ([`super::StoreWant::charged_elems`]): the read of N+2 starts only once the
/// consumer has dropped N and taken N+1. A buffered channel would hold a third.
///
/// A reader error is forwarded and stops the reader; a consumer error drops the
/// channel, which stops the reader at its next send, and the scope joins it before
/// returning. The consumer checks it received all `rows` rows, so a reader that
/// stops early cannot yield a short, silently wrong contraction. Generic over the
/// reader so the failure paths can be driven without a broken disk.
pub fn read_ahead(
    rows: usize,
    step: usize,
    row_len: usize,
    read: impl Fn(usize, usize) -> Result<Chunk, FerricError> + Sync,
    mut f: impl FnMut(usize, &[f64]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let step = step.max(1);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Chunk, FerricError>>(0);
    let read = &read;
    std::thread::scope(|s| -> Result<(), FerricError> {
        s.spawn(move || {
            let mut r0 = 0usize;
            while r0 < rows {
                let n = step.min(rows - r0);
                let got = read(r0, n);
                let failed = got.is_err();
                if tx.send(got).is_err() || failed {
                    return;
                }
                r0 += n;
            }
        });
        let mut received = 0usize;
        for item in rx {
            let c = item?;
            let n = step.min(rows - c.r0);
            if c.len != n * row_len {
                return Err(FerricError::General(format!(
                    "scratch stream: block at row {} has {} of {} elements",
                    c.r0,
                    c.len,
                    n * row_len
                )));
            }
            f(c.r0, c.rows())?;
            received += n;
        }
        if received != rows {
            return Err(FerricError::General(format!(
                "scratch stream ended after {received} of {rows} rows"
            )));
        }
        Ok(())
    })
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
        let (rows, len) = (37, 129); // deliberately not 4096-aligned
        let data = filled(rows, len);
        let mut f = SlabFile::create(rows, len, "test slab").unwrap();
        f.write_rows(0, &data[..10 * len]).unwrap();
        f.write_rows(10, &data[10 * len..]).unwrap();
        // Buffered (before finish_writes).
        let mut out = vec![0.0; 7 * len];
        f.read_rows(3, &mut out[..5 * len]).unwrap();
        assert_eq!(out[..5 * len], data[3 * len..8 * len]);
        // Direct if the filesystem allows it, else buffered again.
        f.finish_writes();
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
        let (rows, len) = (5, 97);
        let mut files: Vec<SlabFile> = (0..64)
            .map(|_| SlabFile::create(rows, len, "test slab").unwrap())
            .collect();
        let value = |round: usize, k: usize, x: usize| (round * 1_000_000 + k * 1000 + x) as f64;
        for round in 1..=4 {
            for (k, f) in files.iter_mut().enumerate() {
                let data: Vec<f64> = (0..rows * len).map(|x| value(round, k, x)).collect();
                f.write_rows(0, &data).unwrap();
                f.finish_writes();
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
        let (rows, len, step) = (40, 97, 7); // panels end inside a 4096-byte page
        let mut f = SlabFile::create(rows, len, "test slab").unwrap();
        f.write_rows(0, &filled(rows, len)).unwrap();
        f.finish_writes();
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
    #[cfg(target_os = "linux")]
    #[test]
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
            assert!(held >= all / blocks / 2, "vacuous: {held} of {all} pages");
            f.drop_written_pages();
            let (held, _) = cached_pages(f.file());
            assert!(
                held <= all / blocks / 10,
                "block {b}: {held} of {all} pages"
            );
        }
        let last = f.read_block((blocks - 1) * rows, rows).unwrap();
        assert_eq!(last.rows(), data);
    }

    #[test]
    fn out_of_range_is_an_error() {
        let mut f = SlabFile::create(4, 3, "test slab").unwrap();
        assert!(f.write_rows(3, &[0.0; 6]).is_err());
        assert!(f.write_rows(0, &[0.0; 4]).is_err()); // not whole rows
        let mut out = [0.0; 3];
        assert!(f.read_rows(4, &mut out).is_err());
    }

    #[test]
    fn read_ahead_overlaps_and_holds_two_blocks() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use std::time::{Duration, Instant};
        let (started, done, peak) = (
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        );
        read_ahead(
            6,
            1,
            1,
            |r0, n| {
                // Blocks allocated and not yet released by the consumer.
                let live = started.fetch_add(1, SeqCst) + 1 - done.load(SeqCst);
                peak.fetch_max(live, SeqCst);
                Ok(Chunk {
                    r0,
                    buf: vec![0.0; n],
                    start: 0,
                    len: n,
                })
            },
            |r0, _| {
                if r0 == 0 {
                    // The next read must start while this block is in use.
                    let t = Instant::now();
                    while started.load(SeqCst) < 2 {
                        assert!(t.elapsed() < Duration::from_secs(30), "no read-ahead");
                        std::thread::yield_now();
                    }
                    // Time for a third read to start, if the channel allowed it.
                    std::thread::sleep(Duration::from_millis(50));
                }
                done.fetch_add(1, SeqCst);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(started.load(SeqCst), 6);
        assert_eq!(peak.load(SeqCst), 2);
    }

    #[test]
    fn reader_error_reaches_the_consumer() {
        let r = read_ahead(
            10,
            3,
            1,
            |r0, n| {
                if r0 >= 6 {
                    Err(FerricError::General("boom".into()))
                } else {
                    Ok(Chunk {
                        r0,
                        buf: vec![0.0; n],
                        start: 0,
                        len: n,
                    })
                }
            },
            |_, _| Ok(()),
        );
        assert!(format!("{r:?}").contains("boom"));
    }

    #[test]
    fn consumer_error_stops_the_reader() {
        let r = read_ahead(
            1000,
            1,
            1,
            |r0, n| {
                Ok(Chunk {
                    r0,
                    buf: vec![0.0; n],
                    start: 0,
                    len: n,
                })
            },
            |r0, _| {
                if r0 == 2 {
                    Err(FerricError::General("stop".into()))
                } else {
                    Ok(())
                }
            },
        );
        assert!(format!("{r:?}").contains("stop"));
    }
}
