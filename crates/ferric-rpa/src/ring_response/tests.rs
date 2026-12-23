//! The ring response on fake ranks, against the one-process frequency loops.

use super::*;
use crate::energy::{
    eval_signed_trace_log_summands, eval_trace_log_summands_aux_budgeted, SignedChannel,
};
use crate::panel_freq::{dielectrics_over_channels, DenseOvPanels, OvChannel};
use crate::sternheimer::build_scale_factors;
use ferric_core::rank_agree::inject_fault_for_test;
use ferric_tensors::dist::fake::{run_ranks, FakeComm};
use ferric_tensors::dist::Comm;

const RANKS: [usize; 4] = [1, 2, 3, 6];
const FREQS: [f64; 5] = [0.05, 0.3, 0.9, 2.5, 8.0];
const LARGE: usize = 1 << 50;

/// A made-up closed-shell factor `(naux, nov)` with orbital energies.
struct Case {
    b: Array2<f64>,
    eo: Vec<f64>,
    ev: Vec<f64>,
}

impl Case {
    fn new(naux: usize, nocc: usize, nvir: usize, phase: f64) -> Self {
        Self {
            b: Array2::from_shape_fn((naux, nocc * nvir), |(p, c)| {
                0.2 * (phase + 1.7 * p as f64 + 0.9 * c as f64 + 0.31 * (p * c) as f64).sin()
            }),
            eo: (0..nocc).map(|i| -1.5 + 0.3 * i as f64).collect(),
            ev: (0..nvir).map(|a| 0.2 + 0.15 * a as f64).collect(),
        }
    }

    fn scales(&self) -> Vec<Array1<f64>> {
        FREQS
            .iter()
            .map(|&w| build_scale_factors(&self.eo, &self.ev, w))
            .collect()
    }

    fn fill(&self, p0: usize, mut out: ArrayViewMut2<'_, f64>) -> Result<(), FerricError> {
        let rows = out.nrows();
        out.assign(&self.b.slice(s![p0..p0 + rows, ..]));
        Ok(())
    }
}

fn shape(rows: usize, novs: &[usize]) -> RingShape {
    RingShape {
        rows,
        novs: novs.to_vec(),
        n_freq: FREQS.len(),
        resident: 0,
        producer: 0,
    }
}

fn boom() -> FerricError {
    FerricError::General("boom".into())
}

/// The summands of `channels` on one rank of `comm`, all at `tier`, with the
/// bytes it sent.
fn run(
    comm: &FakeComm<'_>,
    plan: &RingPlan,
    tier: Tier,
    channels: &[(&FillRows<'_>, Vec<Array1<f64>>)],
    finish: Finish,
) -> Result<(Vec<f64>, u64), FerricError> {
    let d = Driver::enter(comm)?;
    let residency = Residency {
        tier,
        panel_rows: plan.widths().panel_rows,
    };
    let built: Result<Vec<_>, FerricError> = channels
        .iter()
        .map(|(fill, scales)| {
            let layout = plan.layout(scales[0].len());
            Ok(RingChannel {
                rows: LocalRows::build(layout, d.rank(), residency, *fill)?,
                scales: scales.clone(),
            })
        })
        .collect();
    let out = ring_log_det_summands(&d, plan, &built?, finish)?;
    Ok((out, d.bytes_sent()))
}

/// Rounding bar on a summand of `ε̃ = 1 + Π` (`m` rows, `nov` columns): each
/// element of `Π` is a sum of `nov` products, so two ways of adding it differ
/// by at most `2 (nov + 4) u Σ|terms|`, with `Σ_PQ Σ|terms| ≤ m tr Π`
/// (Cauchy-Schwarz). `‖ε̃⁻¹‖ ≤ 1`, so `ln det` and the trace each move by at
/// most that. The factorization adds a backward error of `4 m² u` of the size
/// of `tr ε̃`, twice.
fn bar(b: &Array2<f64>, scale: &Array1<f64>) -> f64 {
    let (m, nov) = (b.nrows() as f64, b.ncols() as f64);
    let y = b * scale;
    let tr: f64 = y.iter().map(|x| x * x).sum();
    f64::EPSILON * (2.0 * (nov + 4.0) * m * tr + 4.0 * m * m * (m + tr))
}

#[test]
fn every_pair_of_ranks_has_one_tile() {
    for size in 1..=9 {
        for a in 0..size {
            assert!(computes(a, a, size));
            for b in 0..a {
                assert!(
                    computes(a, b, size) != computes(b, a, size),
                    "{a} {b} {size}"
                );
            }
            // Nobody has more than one tile above another.
            let n = (0..size).filter(|&o| computes(a, o, size)).count();
            assert!(n == size.div_ceil(2) || n == size / 2 + 1, "{a} of {size}");
        }
    }
}

/// The tiles of all ranks cover each element pair `{P, Q}` of `Π`, and the plan
/// counts them.
#[test]
fn tiles_cover_the_response_once() {
    for (rows, panel_rows) in [(17, 2), (17, 100), (4, 1)] {
        for size in RANKS {
            let widths = RingWidths {
                panel_rows,
                freq_batch: 1,
                planes: 1,
            };
            let plan = RingPlan::with_widths(&shape(rows, &[3]), size, widths, LARGE);
            let mut seen = Array2::<u32>::zeros((rows, rows));
            for r in 0..size {
                let tiles = tiles_of(&plan.layout(3), r);
                let elems: usize = tiles.iter().map(Section::len).sum();
                assert_eq!(elems, plan.tile_elems(r), "rank {r} of {size}");
                for t in tiles {
                    for p in t.rows.0..t.rows.1 {
                        for q in t.cols.0..t.cols.1 {
                            // A diagonal tile holds both orders of a pair.
                            if t.rows != t.cols || p <= q {
                                seen[(p.min(q), p.max(q))] += 1;
                            }
                        }
                    }
                }
            }
            for ((p, q), &n) in seen.indexed_iter() {
                assert_eq!(n, u32::from(p <= q), "({p}, {q}), {size} ranks");
            }
        }
    }
}

/// The summands of the one-process loop, at every number of ranks, tier and
/// width; the same bits on every rank and tier; the planned bytes sent.
#[test]
fn ranks_give_the_one_process_summands() {
    let case = Case::new(17, 3, 7, 0.4);
    let want =
        eval_trace_log_summands_aux_budgeted(&case.b, &case.eo, &case.ev, &FREQS, None).unwrap();
    assert!(want.iter().any(|x| x.abs() > 1e-2), "vacuous: {want:?}");
    let scales = case.scales();
    let fill = |p0: usize, out: ArrayViewMut2<'_, f64>| case.fill(p0, out);
    for size in RANKS {
        for (panel_rows, freq_batch, planes) in [(17, 5, 8), (2, 5, 1), (1, 2, 1), (3, 3, 2)] {
            let widths = RingWidths {
                panel_rows,
                freq_batch,
                planes,
            };
            let plan = RingPlan::with_widths(&shape(17, &[21]), size, widths, LARGE);
            let mut first: Option<Vec<f64>> = None;
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                let out = run_ranks(size, |c| {
                    let one = [(&fill as &FillRows<'_>, scales.clone())];
                    run(c, &plan, tier, &one, Finish::Dielectric).unwrap()
                });
                for (r, ((got, sent), traffic)) in out.iter().enumerate() {
                    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                        let bar = bar(&case.b, &scales[k]);
                        assert!(
                            (g - w).abs() <= bar,
                            "{size} {widths:?} {k}: {g} {w} ({bar:e})"
                        );
                    }
                    let first = first.get_or_insert_with(|| got.clone());
                    assert_eq!(got, first, "{size} ranks, {tier:?}, rank {r}");
                    assert_eq!(*sent, plan.bytes_sent(r), "{size} ranks, {widths:?}");
                    assert_eq!(*sent, traffic.bytes_sent(r));
                }
            }
        }
    }
}

/// Panels of one block of rows, of several and of a rank's whole share give the
/// same bits, in any batches of frequencies.
#[test]
fn panels_of_whole_blocks_give_the_same_bits() {
    let naux = 5 * AUX_BLOCK + 9;
    let case = Case::new(naux, 3, 7, 0.4);
    let scales = case.scales();
    let fill = |p0: usize, out: ArrayViewMut2<'_, f64>| case.fill(p0, out);
    for size in [1, 2] {
        let mut first: Option<Vec<f64>> = None;
        for (panel_rows, freq_batch) in [(naux, 5), (AUX_BLOCK, 5), (2 * AUX_BLOCK, 2)] {
            let widths = RingWidths {
                panel_rows,
                freq_batch,
                planes: 1,
            };
            let plan = RingPlan::with_widths(&shape(naux, &[21]), size, widths, LARGE);
            let out = run_ranks(size, |c| {
                let one = [(&fill as &FillRows<'_>, scales.clone())];
                run(c, &plan, Tier::Memory, &one, Finish::Dielectric).unwrap()
            });
            for ((got, _), _) in &out {
                let first = first.get_or_insert_with(|| got.clone());
                assert_eq!(got, first, "{size} ranks, {widths:?}");
            }
        }
    }
}

/// Fewer auxiliary rows than ranks.
#[test]
fn ranks_without_rows_take_part() {
    let case = Case::new(4, 1, 5, 1.1);
    let want =
        eval_trace_log_summands_aux_budgeted(&case.b, &case.eo, &case.ev, &FREQS, None).unwrap();
    let fill = |p0: usize, out: ArrayViewMut2<'_, f64>| case.fill(p0, out);
    let plan = RingPlan::decide(&shape(4, &[5]), 6, LARGE).unwrap();
    assert!((0..6).any(|r| plan.rows(r).0 == plan.rows(r).1));
    let scales = case.scales();
    let out = run_ranks(6, |c| {
        let one = [(&fill as &FillRows<'_>, scales.clone())];
        run(c, &plan, Tier::Memory, &one, Finish::Dielectric).unwrap()
    });
    for ((got, _), _) in &out {
        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= bar(&case.b, &scales[k]), "{g} {w}");
        }
    }
}

/// Two spins, against the one-process two-channel dielectric.
#[test]
fn two_channels_add() {
    let (a, b) = (Case::new(9, 2, 6, 0.2), Case::new(9, 1, 7, 2.0));
    let (sa, sb) = (a.scales(), b.scales());
    let eps = dielectrics_over_channels(&mut [
        OvChannel {
            src: &mut DenseOvPanels::new(a.b.view(), 12),
            scales: &sa,
        },
        OvChannel {
            src: &mut DenseOvPanels::new(b.b.view(), 7),
            scales: &sb,
        },
    ])
    .unwrap();
    let want: Vec<f64> = eps
        .iter()
        .map(|e| dielectric_trace_log_summand(e, "test").unwrap())
        .collect();
    let fa = |p0: usize, out: ArrayViewMut2<'_, f64>| a.fill(p0, out);
    let fb = |p0: usize, out: ArrayViewMut2<'_, f64>| b.fill(p0, out);
    for size in RANKS {
        let plan = RingPlan::decide(&shape(9, &[12, 7]), size, LARGE).unwrap();
        let out = run_ranks(size, |c| {
            let both = [
                (&fa as &FillRows<'_>, sa.clone()),
                (&fb as &FillRows<'_>, sb.clone()),
            ];
            run(c, &plan, Tier::Memory, &both, Finish::Dielectric).unwrap()
        });
        for (r, ((got, sent), _)) in out.iter().enumerate() {
            assert_eq!(*sent, plan.bytes_sent(r));
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                let bar = bar(&a.b, &sa[k]) + bar(&b.b, &sb[k]);
                assert!((g - w).abs() <= bar, "{size} ranks, {k}: {g} {w}");
            }
        }
    }
}

/// A signed factor: the positive rows stacked on the negative ones.
#[test]
fn a_signed_factor_gives_the_signed_loop() {
    let (pos, neg) = (Case::new(8, 2, 5, 0.3), Case::new(8, 2, 5, 1.9));
    // Small negative part: the determinant stays positive.
    let neg_b = &neg.b * 0.2;
    let channel = SignedChannel {
        pos: &pos.b,
        neg: &neg_b,
        eps_occ: &pos.eo,
        eps_vir: &pos.ev,
        prefactor: 4.0,
    };
    let want = eval_signed_trace_log_summands(&[channel], &FREQS, None).unwrap();
    let stacked = Case {
        b: ndarray::concatenate![ndarray::Axis(0), pos.b, neg_b],
        ..pos
    };
    let plain =
        eval_trace_log_summands_aux_budgeted(&stacked.b, &stacked.eo, &stacked.ev, &FREQS, None)
            .unwrap();
    assert!(
        (plain[0] - want[0]).abs() > 1e-6,
        "vacuous: the sign has no effect"
    );
    let scales = stacked.scales();
    let fill = |p0: usize, out: ArrayViewMut2<'_, f64>| stacked.fill(p0, out);
    for size in RANKS {
        let plan = RingPlan::decide(&shape(16, &[10]), size, LARGE).unwrap();
        let out = run_ranks(size, |c| {
            let one = [(&fill as &FillRows<'_>, scales.clone())];
            let how = Finish::Signed { n_pos: 8 };
            run(c, &plan, Tier::Memory, &one, how).unwrap()
        });
        for ((got, _), _) in &out {
            for (g, w) in got.iter().zip(&want) {
                // No bound on the inverse of the indefinite matrix: a plain
                // rounding margin.
                assert!((g - w).abs() <= 1e-12, "{size} ranks: {g} {w}");
            }
        }
    }
}

/// A large shape: water-cluster proportions.
fn large() -> RingShape {
    RingShape {
        rows: 3000,
        novs: vec![150 * 700],
        n_freq: 48,
        resident: 2 * 3000 * 3000,
        producer: 256 * 150 * 700,
    }
}

/// Every rank's planned peak falls when ranks are added, and no rank is
/// charged for the whole `B`.
#[test]
fn planned_memory_per_rank_falls_with_ranks() {
    let shape = large();
    let b_bytes = 8 * shape.rows * shape.novs[0];
    let mut last = usize::MAX;
    for size in RANKS {
        let peaks = run_ranks(size, |c| {
            let d = Driver::enter(c).unwrap();
            let plan = RingPlan::decide(&shape, d.size(), LARGE).unwrap();
            let me = d.rank();
            let stored: usize = plan
                .wants(me)
                .iter()
                .map(|w| 8 * w.charged_elems(Tier::Memory))
                .sum();
            assert!(stored <= b_bytes.div_ceil(size) + 8 * shape.novs[0]);
            let peak = plan.peak_bytes(me, Tier::Memory);
            assert!(peak > stored, "the plan charges more than the rows");
            let all = d.all_values(Ok(peak as f64), "peaks").unwrap();
            all.into_iter().fold(0.0, f64::max) as usize
        });
        let peak = peaks[0].0;
        assert!(peak < last, "{size} ranks: {peak} after {last}");
        last = peak;
    }
}

/// One budget: too small for the rows on one rank, enough on six.
#[test]
fn more_ranks_keep_the_rows_in_memory() {
    let shape = large();
    let budget = 8 * shape.rows * shape.novs[0];
    let one = RingPlan::decide(&shape, 1, budget).unwrap();
    assert!(one.peak_bytes(0, Tier::Memory) > budget);
    assert!(one.peak_bytes(0, Tier::Disk) <= budget);
    let six = RingPlan::decide(&shape, 6, budget).unwrap();
    assert!((0..6).all(|r| six.peak_bytes(r, Tier::Memory) <= budget));
}

/// A budget that holds all frequencies with one-row panels only: fewer
/// frequencies a ring, and panels of a useful height. Where no batch allows
/// them, the plan says its panels are narrow.
#[test]
fn the_batch_is_cut_before_the_panels() {
    let shape = large();
    let at = |panel_rows, freq_batch, budget| {
        let widths = RingWidths {
            panel_rows,
            freq_batch,
            planes: 1,
        };
        RingPlan::with_widths(&shape, 6, widths, budget)
    };
    let peak = |p: &RingPlan| (0..6).map(|r| p.peak_bytes(r, Tier::Memory)).max().unwrap();
    let budget = peak(&at(1, shape.n_freq, LARGE));
    assert!(peak(&at(2, shape.n_freq, LARGE)) > budget, "vacuous");
    let plan = RingPlan::decide(&shape, 6, budget).unwrap();
    let w = plan.widths();
    assert!(w.panel_rows >= LEAST_PANEL_ROWS, "{w:?}");
    assert!(w.freq_batch < shape.n_freq, "{w:?}");
    assert!(peak(&plan) <= budget && !plan.narrow_panels());

    let least = peak(&at(1, 1, LARGE));
    let plan = RingPlan::decide(&shape, 6, least).unwrap();
    assert!(peak(&plan) <= least && plan.narrow_panels());
    // The whole share of a rank in one panel is not narrow.
    let small = RingPlan::decide(&self::shape(12, &[8]), 6, LARGE).unwrap();
    assert!(!small.narrow_panels());
}

/// The planned panel loads are the calls of the row producer.
#[test]
fn panel_loads_count_the_producer_calls() {
    let case = Case::new(17, 3, 7, 0.4);
    let scales = case.scales();
    for size in RANKS {
        for (panel_rows, freq_batch) in [(2, 2), (17, 5)] {
            let widths = RingWidths {
                panel_rows,
                freq_batch,
                planes: 1,
            };
            let plan = RingPlan::with_widths(&shape(17, &[21]), size, widths, LARGE);
            let out = run_ranks(size, |c| {
                let calls = std::cell::Cell::new(0);
                let fill = |p0: usize, out: ArrayViewMut2<'_, f64>| {
                    calls.set(calls.get() + 1);
                    case.fill(p0, out)
                };
                let one = [(&fill as &FillRows<'_>, scales.clone())];
                run(c, &plan, Tier::Recompute, &one, Finish::Dielectric).unwrap();
                calls.get()
            });
            for (r, (calls, _)) in out.iter().enumerate() {
                assert_eq!(
                    *calls,
                    plan.panel_loads(r),
                    "rank {r} of {size}, {widths:?}"
                );
            }
        }
    }
}

/// What cannot fit is refused by the memory check, and what one rank cannot
/// gather by the plan.
#[test]
fn a_plan_refuses_what_it_cannot_hold() {
    let shape = large();
    let plan = RingPlan::decide(&shape, 6, 1 << 20).unwrap();
    assert!(plan.memory_plan(0).check().is_err());
    let huge = RingShape {
        rows: 100_000,
        ..shape
    };
    let e = RingPlan::decide(&huge, 6, LARGE).unwrap_err().to_string();
    assert!(e.contains("distributed factorization"), "{e}");
}

/// Run `body` with the last rank failing: every rank must return an error,
/// in lockstep, and the same run without the failure must succeed.
fn one_rank_fails(
    what: &str,
    body: impl Fn(&FakeComm<'_>, bool) -> Result<(), FerricError> + Sync,
) {
    for size in RANKS {
        for (r, (res, _)) in run_ranks(size, |c| body(c, c.rank() + 1 == size))
            .iter()
            .enumerate()
        {
            let e = res.as_ref().expect_err(what).to_string();
            assert!(!e.contains("has left"), "{what}, rank {r}: {e}");
        }
        for (res, _) in run_ranks(size, |c| body(c, false)) {
            res.expect(what);
        }
    }
}

#[test]
fn a_failure_on_one_rank_ends_every_rank() {
    let case = Case::new(12, 2, 4, 0.7);
    let widths = RingWidths {
        panel_rows: 2,
        freq_batch: 3,
        planes: 1,
    };
    let go = |c: &FakeComm<'_>, fill: &FillRows<'_>, scales: Vec<Array1<f64>>| {
        let plan = RingPlan::with_widths(&shape(12, &[8]), c.size(), widths, LARGE);
        run(
            c,
            &plan,
            Tier::Recompute,
            &[(fill, scales)],
            Finish::Dielectric,
        )
        .map(|_| ())
    };
    one_rank_fails("a panel that cannot be recomputed", |c, fails| {
        let fill = |p0: usize, out: ArrayViewMut2<'_, f64>| {
            if fails {
                return Err(boom());
            }
            case.fill(p0, out)
        };
        go(c, &fill, case.scales())
    });
    let fill = |p0: usize, out: ArrayViewMut2<'_, f64>| case.fill(p0, out);
    for site in [RING_VOTE, LOG_DET_SUM] {
        one_rank_fails(site, |c, fails| {
            let _armed = fails.then(|| inject_fault_for_test(site));
            go(c, &fill, case.scales())
        });
    }
    one_rank_fails("rows of another layout", |c, fails| {
        let mut scales = case.scales();
        if fails {
            scales.pop();
        }
        go(c, &fill, scales)
    });
    // A NaN at frequency 1 of the first batch, on every rank: only its owner
    // sees the factorization fail.
    for size in RANKS {
        let mut scales = case.scales();
        scales[1][3] = f64::NAN;
        for (res, _) in run_ranks(size, |c| go(c, &fill, scales.clone())) {
            let e = res.expect_err("NaN response").to_string();
            assert!(!e.contains("has left"), "{e}");
        }
    }
}
