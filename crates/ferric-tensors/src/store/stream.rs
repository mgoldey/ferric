//! One pass over the panels of one or more tensors with the disk working in the
//! background: [`stream_panels`].
//!
//! Every pass has two sets of buffers, one panel of each file per set, and one IO
//! thread. While the caller computes on one set, the thread writes back the set
//! before it and reads the next panel into the same buffers. So a pass that
//! reads, one that writes and one that updates in place all hold two panels a
//! tensor, which is what a disk tensor is charged
//! ([`super::StoreWant::charged_elems`]).
//!
//! **Order.** Panel `k + 2` is read after panel `k` is written. The panels a pass
//! writes must be disjoint, so nothing is read while its write is pending.
//!
//! **Bits.** The caller sees the panels in order, one at a time, and the panels
//! are its own: neither the thread nor the buffers change what it computes.
//!
//! **Threads.** The IO thread is no rayon worker and runs no BLAS or rayon work.
//! It never waits for more than the panel the caller is computing, so a caller
//! that is itself a rayon worker cannot deadlock with it.

use super::slab_file::SlabFile;
use ferric_core::error::FerricError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Instant;

/// Panels under this many bytes are read and written by the caller: starting
/// the thread costs more than it saves.
pub const STREAM_MIN_BYTES: usize = 256 << 10;

/// The widest buffer worth choosing for one tensor's panel, where the panel is a
/// matter of IO only. Provisional: not measured.
pub const STREAM_BUFFER_BYTES: usize = 64 << 20;

static WAITED: AtomicU64 = AtomicU64::new(0);

/// Seconds this process's computing threads have spent waiting for scratch
/// files in passes and streamed writes. Diagnostic only.
pub fn waited_seconds() -> f64 {
    WAITED.load(Ordering::Relaxed) as f64 * 1e-9
}

/// `f()`, its time counted by [`waited_seconds`].
pub(super) fn waiting<R>(f: impl FnOnce() -> R) -> R {
    let t = Instant::now();
    let r = f();
    WAITED.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

/// What a pass does with a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    Read,
    Write,
    Update,
}

enum Source<'a> {
    File(&'a SlabFile, Access),
    Shared(&'a [f64]),
    Own(&'a mut [f64]),
}

/// One tensor of a pass, in memory or on disk, with its panels as ranges of
/// elements `(first, count)`.
pub struct Lane<'a> {
    source: Source<'a>,
    spans: Vec<(usize, usize)>,
}

impl<'a> Lane<'a> {
    /// Read from a file. The panels may repeat and overlap.
    pub(super) fn read(file: &'a SlabFile, spans: Vec<(usize, usize)>) -> Self {
        Self {
            source: Source::File(file, Access::Read),
            spans,
        }
    }

    /// Write to a file; with `keep` the panels are read first. They must be
    /// disjoint.
    pub(super) fn write(file: &'a mut SlabFile, keep: bool, spans: Vec<(usize, usize)>) -> Self {
        let access = if keep { Access::Update } else { Access::Write };
        Self {
            source: Source::File(file, access),
            spans,
        }
    }

    /// Read in place.
    pub(super) fn memory(data: &'a [f64], spans: Vec<(usize, usize)>) -> Self {
        Self {
            source: Source::Shared(data),
            spans,
        }
    }

    /// Update in place.
    pub(super) fn memory_mut(data: &'a mut [f64], spans: Vec<(usize, usize)>) -> Self {
        Self {
            source: Source::Own(data),
            spans,
        }
    }

    fn reads(&self) -> bool {
        matches!(
            self.source,
            Source::File(_, Access::Read) | Source::Shared(_)
        )
    }
}

/// One panel in a buffer.
#[derive(Default)]
struct Slot {
    buf: Vec<f64>,
    start: usize,
    len: usize,
}

impl Slot {
    fn data(&self) -> &[f64] {
        &self.buf[self.start..self.start + self.len]
    }

    fn data_mut(&mut self) -> &mut [f64] {
        &mut self.buf[self.start..self.start + self.len]
    }
}

/// The files of a pass, in lane order (`None`: in memory).
type Files<'a> = Vec<Option<(&'a SlabFile, Access)>>;

/// The panels of every lane.
type Spans = Vec<Vec<(usize, usize)>>;

fn load(files: &Files<'_>, spans: &Spans, k: usize, set: &mut [Slot]) -> Result<(), FerricError> {
    for ((file, spans), slot) in files.iter().zip(spans).zip(set) {
        let Some((file, access)) = file else { continue };
        let (e0, n) = spans[k];
        slot.len = n;
        slot.start = match access {
            Access::Write => 0,
            Access::Read | Access::Update => file.read_start(e0, n, &mut slot.buf)?,
        };
    }
    Ok(())
}

fn store(
    files: &Files<'_>,
    spans: &Spans,
    k: usize,
    set: &[Slot],
    behind: bool,
) -> Result<(), FerricError> {
    for ((file, spans), slot) in files.iter().zip(spans).zip(set) {
        match file {
            Some((file, Access::Write | Access::Update)) => {
                file.write_elems(spans[k].0, slot.data(), behind)?
            }
            _ => continue,
        }
    }
    Ok(())
}

/// `f(k, reads, writes)` for every panel `k`, in order: `reads` are the panels
/// of the lanes that are read, `writes` those that are updated or written, each
/// in lane order. Every lane has the same number of panels. A lane that is
/// written without being read finds arbitrary values and must fill its panels.
///
/// With `ahead` the pass overlaps computing and IO as the module notes say and
/// holds two panels of each file; without it, or when every panel is under
/// [`STREAM_MIN_BYTES`], the caller does the IO and one panel is held.
///
/// Lanes in memory are lent in place.
///
/// # Errors
///
/// Of `f`, which ends the pass, or of the IO: all writes are done when this
/// returns `Ok`.
pub fn stream_panels(
    lanes: Vec<Lane<'_>>,
    ahead: bool,
    mut f: impl FnMut(usize, &[&[f64]], &mut [&mut [f64]]) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let n = lanes.first().map_or(0, |l| l.spans.len());
    if lanes.iter().any(|l| l.spans.len() != n) {
        return Err(FerricError::General(
            "a pass over tensors with different numbers of panels".into(),
        ));
    }
    let read_lane: Vec<bool> = lanes.iter().map(Lane::reads).collect();
    let mut files: Files<'_> = Vec::with_capacity(lanes.len());
    let mut spans: Spans = Vec::with_capacity(lanes.len());
    let mut shared: Vec<Option<&[f64]>> = Vec::with_capacity(lanes.len());
    let mut own: Vec<Option<&mut [f64]>> = Vec::with_capacity(lanes.len());
    for lane in lanes {
        let (file, s, o) = match lane.source {
            Source::File(file, access) => (Some((file, access)), None, None),
            Source::Shared(s) => (None, Some(s), None),
            Source::Own(s) => (None, None, Some(s)),
        };
        files.push(file);
        shared.push(s);
        own.push(o);
        spans.push(lane.spans);
    }
    let lanes = files.len();
    let mut compute = |k: usize, set: &mut [Slot]| -> Result<(), FerricError> {
        let (mut reads, mut writes) = (Vec::with_capacity(lanes), Vec::with_capacity(lanes));
        for (l, (slot, own)) in set.iter_mut().zip(&mut own).enumerate() {
            let (e0, len) = spans[l][k];
            match (shared[l], own, read_lane[l]) {
                (Some(s), _, _) => reads.push(&s[e0..e0 + len]),
                (_, Some(s), _) => writes.push(&mut s[e0..e0 + len]),
                (_, _, true) => reads.push(slot.data()),
                (_, _, false) => writes.push(slot.data_mut()),
            }
        }
        f(k, &reads, &mut writes)
    };
    // The caller allocates, once: the buffers show in its heap, and no panel
    // makes a new one.
    let widest = |spans: &[(usize, usize)]| spans.iter().map(|&(_, n)| n).max().unwrap_or(0);
    let new_set = || -> Vec<Slot> {
        let slot = |(file, spans): (&Option<(&SlabFile, Access)>, &Vec<_>)| match file {
            Some((file, _)) => Slot {
                buf: file.buffer(widest(spans)),
                ..Slot::default()
            },
            None => Slot::default(),
        };
        files.iter().zip(&spans).map(slot).collect()
    };
    let on_disk = files.iter().zip(&spans).filter(|(f, _)| f.is_some());
    let largest = on_disk.map(|(_, s)| widest(s)).max().unwrap_or(0);
    let large = largest.saturating_mul(8) >= STREAM_MIN_BYTES;
    if !(ahead && large && n > 1) {
        let mut set = new_set();
        for k in 0..n {
            waiting(|| load(&files, &spans, k, &mut set))?;
            compute(k, &mut set)?;
            waiting(|| store(&files, &spans, k, &set, false))?;
        }
        return Ok(());
    }
    let mut free = vec![new_set(), new_set()];
    let (files, spans) = (&files, &spans);
    let (to_caller, filled) = mpsc::channel::<(usize, Vec<Slot>)>();
    let (to_disk, done) = mpsc::channel::<(usize, Vec<Slot>)>();
    std::thread::scope(|s| {
        let io = s.spawn(move || -> Result<(), FerricError> {
            let (mut next, mut out) = (0, 0);
            loop {
                if next < n {
                    if let Some(mut set) = free.pop() {
                        load(files, spans, next, &mut set)?;
                        if to_caller.send((next, set)).is_err() {
                            return Ok(()); // the caller stopped
                        }
                        (next, out) = (next + 1, out + 1);
                        continue;
                    }
                }
                if out == 0 {
                    return Ok(());
                }
                let Ok((k, set)) = done.recv() else {
                    return Ok(()); // the caller stopped
                };
                store(files, spans, k, &set, true)?;
                out -= 1;
                free.push(set);
            }
        });
        let mut computed = 0;
        let mut res = Ok(());
        while let Ok((k, mut set)) = waiting(|| filled.recv()) {
            res = compute(k, &mut set);
            if res.is_err() || to_disk.send((k, set)).is_err() {
                break;
            }
            computed += 1;
        }
        drop((filled, to_disk));
        let io = waiting(|| io.join())
            .unwrap_or_else(|_| Err(FerricError::General("the scratch IO thread died".into())));
        res?;
        io?;
        if computed != n {
            return Err(FerricError::General(format!(
                "scratch pass ended after {computed} of {n} panels"
            )));
        }
        Ok(())
    })
}

/// `take(state, k, panel)` then `work(state, k)` for every panel of `spans` in
/// `file`, in order, with ONE buffer: `take` copies or unpacks what `work`
/// needs into `state`, and the next panel is read into the same buffer while
/// `work` runs. For a consumer that is charged one panel as it lies in the file
/// beside the form it works on.
pub(super) fn stream_unpacked<S>(
    file: &SlabFile,
    spans: &[(usize, usize)],
    state: &mut S,
    mut take: impl FnMut(&mut S, usize, &[f64]) -> Result<(), FerricError>,
    mut work: impl FnMut(&mut S, usize) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let widest = spans.iter().map(|&(_, n)| n).max().unwrap_or(0);
    let mut buf = file.buffer(widest);
    if spans.len() < 2 || widest.saturating_mul(8) < STREAM_MIN_BYTES {
        for (k, &(e0, n)) in spans.iter().enumerate() {
            let start = waiting(|| file.read_start(e0, n, &mut buf))?;
            take(state, k, &buf[start..start + n])?;
            work(state, k)?;
        }
        return Ok(());
    }
    let (to_caller, filled) = mpsc::channel::<(usize, Vec<f64>)>();
    let (to_disk, free) = mpsc::channel::<Vec<f64>>();
    std::thread::scope(|s| {
        let io = s.spawn(move || -> Result<(), FerricError> {
            for &(e0, n) in spans {
                let Ok(mut buf) = free.recv() else {
                    return Ok(()); // the caller stopped
                };
                let start = file.read_start(e0, n, &mut buf)?;
                if to_caller.send((start, buf)).is_err() {
                    return Ok(());
                }
            }
            Ok(())
        });
        // The reader has left if a send fails; its error comes from the join.
        let mut reading = to_disk.send(buf).is_ok();
        let mut pass = |k: usize, n: usize| -> Result<bool, FerricError> {
            let Ok((start, buf)) = waiting(|| filled.recv()) else {
                return Ok(false);
            };
            take(state, k, &buf[start..start + n])?;
            // The last buffer has no taker; every other is read into while
            // `work` runs.
            let _ = to_disk.send(buf);
            work(state, k)?;
            Ok(true)
        };
        let mut res = Ok(());
        for (k, &(_, n)) in spans.iter().enumerate() {
            if !reading {
                break;
            }
            match pass(k, n) {
                Ok(more) => reading = more,
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
        }
        drop((filled, to_disk));
        let io = waiting(|| io.join())
            .unwrap_or_else(|_| Err(FerricError::General("the scratch IO thread died".into())));
        res.and(io)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEN: usize = 6000; // f64 per row
    const ROWS: usize = 37;

    fn value(k: usize) -> f64 {
        (k as f64 * 0.731).sin() * 1e2 + 0.25
    }

    fn file(scale: f64) -> SlabFile {
        let data: Vec<f64> = (0..ROWS * LEN).map(|k| scale * value(k)).collect();
        let mut f = SlabFile::create(ROWS, LEN, "test stream").unwrap();
        f.write_rows(0, &data).unwrap();
        f.finish_writes().unwrap();
        f
    }

    fn spans(step: usize) -> Vec<(usize, usize)> {
        let rows = (0..ROWS).step_by(step);
        rows.map(|r| (r * LEN, step.min(ROWS - r) * LEN)).collect()
    }

    fn whole(f: &SlabFile) -> Vec<u64> {
        let mut out = vec![0.0; ROWS * LEN];
        f.read_rows(0, &mut out).unwrap();
        out.iter().map(|x| x.to_bits()).collect()
    }

    /// `x += a y`, `z = x` over panels of several widths, with and without the
    /// thread, and in memory: the same bits, and one read and one write a panel.
    #[test]
    fn a_pass_over_three_tensors_has_one_result_and_one_call_a_panel() {
        let step = |x: &[f64], y: &mut [f64], z: &mut [f64]| {
            for ((x, y), z) in x.iter().zip(y).zip(z) {
                *y += 0.3 * x;
                *z = *y;
            }
        };
        let x: Vec<f64> = (0..ROWS * LEN).map(value).collect();
        let mut y: Vec<f64> = x.iter().map(|x| 2.0 * x).collect();
        let mut z = vec![0.0; x.len()];
        stream_panels(
            vec![
                Lane::memory_mut(&mut y, spans(5)),
                Lane::memory(&x, spans(5)),
                Lane::memory_mut(&mut z, spans(5)),
            ],
            true,
            |_, r, w| {
                let [y, z] = w else { unreachable!("two") };
                step(r[0], y, z);
                Ok(())
            },
        )
        .unwrap();
        let want: Vec<u64> = y.iter().map(|x| x.to_bits()).collect();
        assert!(z.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
        for (width, ahead) in [(1, true), (6, true), (6, false), (ROWS, true), (20, true)] {
            let (fx, mut fy) = (file(1.0), file(2.0));
            let mut fz = SlabFile::create(ROWS, LEN, "test stream").unwrap();
            let before = [fx.io_calls(), fy.io_calls(), fz.io_calls()];
            let mut seen = Vec::new();
            stream_panels(
                vec![
                    Lane::write(&mut fy, true, spans(width)),
                    Lane::read(&fx, spans(width)),
                    Lane::write(&mut fz, false, spans(width)),
                ],
                ahead,
                |k, r, w| {
                    seen.push(k);
                    let [y, z] = w else { unreachable!("two") };
                    step(r[0], y, z);
                    Ok(())
                },
            )
            .unwrap();
            let np = spans(width).len();
            assert_eq!(seen, (0..np).collect::<Vec<_>>());
            let calls = [&fx, &fy, &fz].map(|f| f.io_calls());
            for (l, (r, w)) in [(1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                assert_eq!(calls[l].reads - before[l].reads, r * np as u64);
                assert_eq!(calls[l].writes - before[l].writes, w * np as u64);
            }
            fz.finish_writes().unwrap();
            assert_eq!(whole(&fy), want, "width {width}, ahead {ahead}");
            assert_eq!(whole(&fz), want, "width {width}, ahead {ahead}");
        }
    }

    #[test]
    fn a_callers_error_ends_the_pass_and_comes_back() {
        let mut f = file(1.0);
        for ahead in [true, false] {
            let mut seen = 0;
            let e = stream_panels(
                vec![Lane::write(&mut f, true, spans(6))],
                ahead,
                |k, _, _| {
                    seen += 1;
                    match k {
                        2 => Err(FerricError::General("halt".into())),
                        _ => Ok(()),
                    }
                },
            )
            .unwrap_err();
            assert!(e.to_string().contains("halt"));
            assert_eq!(seen, 3);
        }
        let (a, b) = (file(1.0), file(1.0));
        let uneven = vec![Lane::read(&a, spans(6)), Lane::read(&b, spans(7))];
        assert!(stream_panels(uneven, true, |_, _, _| Ok(())).is_err());
    }

    /// Every write to `/dev/full` fails with ENOSPC, its reads give zeros.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_write_reaches_the_caller() {
        for ahead in [true, false] {
            for keep in [true, false] {
                let mut full = SlabFile::on_full_device(ROWS, LEN);
                let lane = Lane::write(&mut full, keep, spans(12));
                let e = stream_panels(vec![lane], ahead, |_, _, _| Ok(())).unwrap_err();
                assert!(e.to_string().contains("scratch write"), "{e}");
            }
        }
    }

    /// Two panels a file while the thread runs, one without it. The buffers are
    /// told apart by their addresses.
    #[test]
    fn a_pass_holds_two_panels_of_a_file() {
        let f = file(1.0);
        for (ahead, most) in [(true, 2), (false, 1)] {
            let mut at = std::collections::HashSet::new();
            stream_panels(vec![Lane::read(&f, spans(6))], ahead, |_, r, _| {
                at.insert(r[0].as_ptr() as usize / 8192);
                Ok(())
            })
            .unwrap();
            // a panel starts within one page of its buffer's aligned address
            assert!((1..=2 * most).contains(&at.len()), "{at:?}");
        }
    }

    /// The next panel is read while the caller still works on this one.
    #[test]
    fn the_next_panel_is_read_while_the_caller_works() {
        use std::time::{Duration, Instant};
        let f = file(1.0);
        let start = f.io_calls().reads;
        stream_panels(vec![Lane::read(&f, spans(6))], true, |k, _, _| {
            if k == 0 {
                let t = Instant::now();
                while f.io_calls().reads < start + 2 {
                    assert!(t.elapsed() < Duration::from_secs(30), "no read-ahead");
                    std::thread::yield_now();
                }
                // time for a third read, if there were a buffer for it
                std::thread::sleep(Duration::from_millis(50));
                assert_eq!(f.io_calls().reads, start + 2);
            }
            Ok(())
        })
        .unwrap();
    }

    /// A pass inside a rayon pool of one thread, on the pool's only worker.
    #[test]
    fn a_pass_on_the_only_rayon_worker_ends() {
        let f = file(1.0);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        let sum = pool.unwrap().install(|| {
            use rayon::prelude::*;
            let mut sum = 0.0;
            stream_panels(vec![Lane::read(&f, spans(3))], true, |_, r, _| {
                let terms: Vec<f64> = r[0].par_iter().map(|x| x.abs()).collect();
                sum += terms.iter().sum::<f64>();
                Ok(())
            })
            .unwrap();
            sum
        });
        assert!(sum > 0.0);
    }

    /// One buffer: the next panel is read once `take` gave it back, while `work`
    /// runs, and not before. Every panel arrives, in order.
    #[test]
    fn an_unpacked_pass_reads_ahead_with_one_buffer() {
        use std::time::{Duration, Instant};
        let f = file(1.0);
        let start = f.io_calls().reads;
        let mut at = std::collections::HashSet::new();
        let mut got: (Vec<f64>, Vec<f64>) = Default::default();
        stream_unpacked(
            &f,
            &spans(6),
            &mut got,
            |got, k, p| {
                std::thread::sleep(Duration::from_millis(5));
                assert_eq!(f.io_calls().reads, start + k as u64 + 1);
                at.insert(p.as_ptr() as usize / 8192);
                got.0.clear();
                got.0.extend_from_slice(p);
                Ok(())
            },
            |got, k| {
                let more = spans(6).len() > k + 1;
                let t = Instant::now();
                while more && f.io_calls().reads < start + k as u64 + 2 {
                    assert!(t.elapsed() < Duration::from_secs(30), "no read-ahead");
                    std::thread::yield_now();
                }
                let (panel, all) = got;
                all.extend_from_slice(panel);
                Ok(())
            },
        )
        .unwrap();
        let bits: Vec<u64> = got.1.iter().map(|x| x.to_bits()).collect();
        assert_eq!(bits, whole(&f));
        assert!(at.len() <= 2, "more than one buffer: {at:?}");
        for stop in [0, 1] {
            let e = stream_unpacked(
                &f,
                &spans(6),
                &mut (),
                |(), k, _| match (stop, k) {
                    (0, 2) => Err(FerricError::General("halt".into())),
                    _ => Ok(()),
                },
                |(), k| match (stop, k) {
                    (1, 2) => Err(FerricError::General("halt".into())),
                    _ => Ok(()),
                },
            );
            assert!(e.unwrap_err().to_string().contains("halt"));
        }
    }
}
