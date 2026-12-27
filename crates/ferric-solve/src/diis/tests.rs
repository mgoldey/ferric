use super::*;

/// Deterministic values in [-1, 1) (xorshift64).
fn synthetic(seed: &mut u64) -> f64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn matrix(seed: &mut u64, rows: usize, cols: usize) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |_| synthetic(seed))
}

fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// The coefficients do not depend on the size of the errors: a converging
/// iteration shrinks the overlaps far below any absolute pivot floor.
#[test]
fn coefficients_do_not_depend_on_the_scale_of_the_errors() {
    let g = [4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0];
    let base = constrained_minimum(&g, 3, DIIS_PIVOT_RTOL).expect("well conditioned");
    assert!((base.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    for scale in [1e-4, 1e-10, 1e-16, 1e-30, 1e6] {
        let s = g.map(|v| v * scale);
        let c = constrained_minimum(&s, 3, DIIS_PIVOT_RTOL)
            .unwrap_or_else(|| panic!("scale {scale:e} reported singular"));
        for (c, b) in c.iter().zip(&base) {
            assert!((c - b).abs() < 1e-13, "scale {scale:e}: {c} against {b}");
        }
    }
}

/// The minimizer of `cᵀ G c` on `Σ c = 1` is `G⁻¹ 1` normalized.
#[test]
fn two_entries_match_the_closed_form() {
    let c = constrained_minimum(&[2.0, 0.5, 0.5, 1.0], 2, DIIS_PIVOT_RTOL).unwrap();
    assert!(
        (c[0] - 0.25).abs() < 1e-15 && (c[1] - 0.75).abs() < 1e-15,
        "{c:?}"
    );
}

/// Dependent errors are refused at any scale, and so are zero and non-finite
/// overlaps.
#[test]
fn dependent_errors_are_refused() {
    // v, 2v, and an independent one.
    let g = [1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 1.0];
    // (1, 0), (1, 0), (0, 1)
    let equal = [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for scale in [1.0, 1e-12, 1e8] {
        assert!(constrained_minimum(&equal.map(|v| v * scale), 3, DIIS_PIVOT_RTOL).is_none());
    }
    // Different multiples of one error still determine an extrapolation to
    // zero error (c = 2, -1, 0).
    let c = constrained_minimum(&g, 3, DIIS_PIVOT_RTOL).unwrap();
    assert!(
        (c[0] - 2.0).abs() < 1e-14 && (c[1] + 1.0).abs() < 1e-14,
        "{c:?}"
    );
    assert!(constrained_minimum(&[0.0; 4], 2, DIIS_PIVOT_RTOL).is_none());
    assert!(constrained_minimum(&[f64::NAN, 0.0, 0.0, 1.0], 2, DIIS_PIVOT_RTOL).is_none());
}

/// A degenerate subspace shrinks from the oldest end instead of ending the
/// extrapolation.
#[test]
fn degenerate_subspace_drops_the_oldest_entry() {
    let s = 1e-9;
    let v = [[s, 0.0], [s, 0.0], [0.0, s]];
    let gram = |i: usize, j: usize| v[i][0] * v[j][0] + v[i][1] * v[j][1];
    let (c, kept) = coefficients(&[0, 1, 2], gram, DIIS_PIVOT_RTOL).expect("two are independent");
    assert_eq!(kept, vec![1, 2]);
    assert!((c.iter().sum::<f64>() - 1.0).abs() < 1e-14);
}

/// Until two independent errors are held the value comes back unchanged, and a
/// reset starts over.
#[test]
fn first_and_dependent_steps_return_the_value() {
    let mut d = Diis::new(3);
    let zero = Array2::zeros((2, 2));
    let value = |s: f64| Array2::<f64>::eye(2) * s;
    assert_eq!(d.step(&value(1.0), &zero), value(1.0));
    assert_eq!(d.step(&value(2.0), &zero), value(2.0));
    d.reset();
    assert!(d.is_empty());
    let e = Array2::from_elem((2, 2), 0.1);
    assert_eq!(d.step(&value(3.0), &e), value(3.0));
    assert_eq!(d.len(), 1);
}

/// The number of parts can only change on an empty history.
#[test]
fn a_change_of_parts_needs_a_reset() {
    let mut d = Diis::new(3);
    let m = Array2::<f64>::eye(2);
    d.step(&m, &m);
    assert!(d.try_step_pair(&m, &m, &m, &m).is_err());
    d.reset();
    assert!(d.try_step_pair(&m, &m, &m, &m).is_ok());
}

/// DIIS written out serially: every overlap formed again at every step, owned
/// copies, `remove(0)`.
struct Serial {
    cap: usize,
    values: Vec<Vec<Array2<f64>>>,
    errors: Vec<Vec<Array2<f64>>>,
}

impl Serial {
    fn step(&mut self, v: &[&Array2<f64>], e: &[&Array2<f64>]) -> Vec<Array2<f64>> {
        self.values.push(v.iter().map(|&m| m.clone()).collect());
        self.errors.push(e.iter().map(|&m| m.clone()).collect());
        if self.values.len() > self.cap {
            self.values.remove(0);
            self.errors.remove(0);
        }
        let live: Vec<usize> = (0..self.values.len()).collect();
        let newest = self.values.last().unwrap().clone();
        if live.len() < 2 {
            return newest;
        }
        let gram = |i: usize, j: usize| {
            let (a, b) = (&self.errors[i], &self.errors[j]);
            a.iter().zip(b).map(|(a, b)| (a * b).sum()).sum::<f64>()
        };
        let Some((c, kept)) = coefficients(&live, gram, DIIS_PIVOT_RTOL) else {
            return newest;
        };
        (0..v.len())
            .map(|p| {
                let mut out = Array2::zeros(v[p].dim());
                for (&c, &k) in c.iter().zip(&kept) {
                    out.scaled_add(c, &self.values[k][p]);
                }
                out
            })
            .collect()
    }
}

/// `step`, `try_step_in_place` and `step_pair` return the bits of the serial form on 1, 3 and 6
/// threads and on both tiers, through several evictions, for a column longer
/// than one parallel task (its length not a multiple of 8) and a small matrix.
#[test]
fn step_is_bitwise_the_serial_reference() {
    let same =
        |x: &Array2<f64>, y: &Array2<f64>| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits());
    for (rows, cols) in [(70_001usize, 1usize), (37, 37)] {
        let mut seed = 0xD115_0001u64 ^ rows as u64;
        let inputs: Vec<[Array2<f64>; 4]> = (0..11)
            .map(|_| {
                let mut m = |s: f64| matrix(&mut seed, rows, cols) * s;
                [m(1.0), m(1.0), m(0.1), m(0.1)]
            })
            .collect();
        let serial = || Serial {
            cap: 4,
            values: Vec::new(),
            errors: Vec::new(),
        };
        let (mut one, mut two) = (serial(), serial());
        let want: Vec<_> = inputs
            .iter()
            .map(|[va, vb, ea, eb]| (one.step(&[va], &[ea]), two.step(&[va, vb], &[ea, eb])))
            .collect();
        let extrapolated = want.iter().zip(&inputs).any(|(w, i)| !same(&w.0[0], &i[0]));
        assert!(extrapolated, "the reference never extrapolated");
        for (threads, tier) in [
            (1, Tier::Memory),
            (3, Tier::Memory),
            (6, Tier::Memory),
            (3, Tier::Disk),
        ] {
            in_pool(threads, || {
                let mut single = Diis::with_tier(4, tier);
                let mut pair = Diis::with_tier(4, tier);
                let mut in_place = Diis::with_tier(4, tier);
                for (it, ([va, vb, ea, eb], (w, wp))) in inputs.iter().zip(&want).enumerate() {
                    let at = format!("{rows}x{cols}, {threads} threads, {tier:?}, step {it}");
                    assert!(same(&single.step(va, ea), &w[0]), "step: {at}");
                    let mut over = va.clone();
                    in_place.try_step_in_place(&mut over, ea).unwrap();
                    assert!(same(&over, &w[0]), "try_step_in_place: {at}");
                    let (a, b) = pair.step_pair(va, vb, ea, eb);
                    assert!(same(&a, &wp[0]) && same(&b, &wp[1]), "step_pair: {at}");
                }
            });
        }
    }
}

/// DIIS on a linear fixed point of dimension `n` is a Krylov method: with a
/// full history it ends after `n + 1` steps, far sooner than the plain
/// iteration.
#[test]
fn a_linear_fixed_point_is_reached_within_its_dimension() {
    let n = 5;
    let mut seed = 0xC0FFEEu64;
    let b = matrix(&mut seed, n, 1);
    let g = &matrix(&mut seed, n, n) * 0.15;
    let mut d = Diis::new(n + 2);
    let mut x = Array2::<f64>::zeros((n, 1));
    let mut size = f64::INFINITY;
    for _ in 0..n + 2 {
        let next = g.dot(&x) + &b;
        let err = &next - &x;
        size = err.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        x = d.step(&next, &err);
    }
    assert!(size < 1e-9, "error {size:e} after {} steps", n + 2);
}

/// On disk an extrapolation reads every held error and value but the newest,
/// which the caller still has.
#[test]
fn the_newest_entry_is_not_read_back() {
    use ferric_tensors::store::{trace::record_io, Tier};
    let entry = |s: usize, shift: f64| {
        Array2::from_shape_fn((60, 1), |(k, _)| ((s * 60 + k) as f64 * 0.7 + shift).sin())
    };
    for in_place in [true, false] {
        let ((), files) = record_io(|| {
            let mut d = Diis::with_tier(3, Tier::Disk);
            for s in 0..4 {
                let (mut v, e) = (entry(s, 0.0), entry(s, 1.0));
                if in_place {
                    d.try_step_in_place(&mut v, &e).unwrap();
                } else {
                    d.try_step(&v, &e).unwrap();
                }
            }
        });
        for what in ["DIIS value history", "DIIS error history"] {
            let f = files.iter().find(|f| f.what == what).expect("on disk");
            // steps with 1, 2, 3 and 3 entries held
            assert_eq!((f.calls.writes, f.calls.reads), (4, 1 + 2 + 2), "{what}");
        }
    }
}

/// A scratch disk that fails, at the first entry or after any number of them,
/// moves the history to memory: the same bits, and [`Diis::tier`] says so.
#[test]
fn a_failing_disk_moves_the_history_to_memory_with_the_same_bits() {
    use ferric_tensors::store::scratch::{with_free_bytes, with_room_for_writes};
    let (n, steps) = (60, 7);
    let run = |tier: Tier| {
        let mut d = Diis::with_tier(3, tier);
        let mut seed = 0xD15Cu64;
        let mut out = Vec::new();
        for _ in 0..steps {
            let (v, e) = (matrix(&mut seed, n, 1), matrix(&mut seed, n, 1));
            out.extend(d.try_step(&v, &e).unwrap().iter().map(|x| x.to_bits()));
        }
        (out, d.tier())
    };
    let (want, _) = run(Tier::Memory);
    assert_eq!(run(Tier::Disk), (want.clone(), Tier::Disk));
    let full = with_free_bytes(0, || run(Tier::Disk));
    assert_eq!(full, (want.clone(), Tier::Memory), "no file can be created");
    // every step writes a value and an error
    let vector = 8 * VecHistory::capacity_elems(1, n) as u64;
    for writes in 0..2 * steps as u64 {
        let got = with_room_for_writes(writes * vector, || run(Tier::Disk));
        assert_eq!(got, (want.clone(), Tier::Memory), "after {writes} writes");
    }
}
