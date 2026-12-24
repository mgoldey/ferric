//! The operations on several fake ranks, against the whole matrix.

use super::fake::{run_ranks, FakeComm};
use super::ring::ring_capped;
use super::*;
use crate::store::{PanelStore, Panels, Residency, Tier};
use ferric_core::parallel::ParallelContext;
use ferric_core::rank_agree::inject_fault_for_test;
use ferric_core::FerricError;
use rayon::prelude::*;

const RANKS: [usize; 4] = [1, 2, 3, 6];
const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

/// Element `(p, q)` of the test matrix: distinct and exact.
fn elem(p: usize, q: usize) -> f64 {
    (1000 * p + q) as f64 + 0.5
}

fn boom() -> FerricError {
    FerricError::General("boom".into())
}

/// Sections of whole rows: `ranges[r] × [0, cols)`.
fn by_rows(ranges: &[(usize, usize)], cols: usize) -> Vec<Section> {
    let all = |&rows| Section::new(rows, (0, cols));
    ranges.iter().map(all).collect()
}

/// Sections of whole columns: `[0, rows) × ranges[r]`.
fn by_cols(rows: usize, ranges: &[(usize, usize)]) -> Vec<Section> {
    let all = |&cols| Section::new((0, rows), cols);
    ranges.iter().map(all).collect()
}

/// `rank`'s panels of the test matrix at `tier`; reading the panel that holds
/// matrix row `fail` is an error.
fn matrix(layout: &Layout, rank: usize, tier: Tier, fail: Option<usize>) -> DistPanels<'static> {
    let sec = layout.sections[rank];
    let r = Residency {
        tier,
        panel_rows: layout.local_panel_rows(rank),
    };
    let local = Panels::build(sec.nrows(), sec.ncols(), "test", &r, move |r0, mut v| {
        for ((i, j), x) in v.indexed_iter_mut() {
            let p = sec.rows.0 + r0 + i;
            if fail == Some(p) {
                return Err(boom());
            }
            *x = elem(p, sec.cols.0 + j);
        }
        Ok(())
    })
    .unwrap();
    DistPanels::new(layout.clone(), rank, local).unwrap()
}

/// Transpose ownership from rows to columns on `d`; returns this rank's
/// columns, row-major.
fn rows_to_cols(
    d: &Driver<'_>,
    (from, to): (&Layout, &Layout),
    (tier, max_elems): (Tier, usize),
    fail: Option<usize>,
) -> Result<Vec<f64>, FerricError> {
    let me = d.rank();
    let plan = ExchangePlan::new(from.sections.clone(), to.sections.clone(), max_elems)?;
    let source = matrix(from, me, tier, fail);
    let sec = to.sections[me];
    // A recomputed target cannot be written: it goes to disk.
    let r = Residency {
        tier: match tier {
            Tier::Recompute => Tier::Disk,
            t => t,
        },
        panel_rows: to.local_panel_rows(me),
    };
    let mut got = redistribute(d, "move", &plan, source, to.clone(), || {
        PanelStore::new(sec.nrows(), sec.ncols(), "target", &r)
    })?;
    assert_eq!(d.bytes_sent(), plan.bytes_sent(me));
    got.local().store().unwrap().to_vec()
}

#[test]
fn cost_split_is_a_contiguous_cover_for_any_size() {
    let w: Vec<f64> = (0..37).map(|i| 1.0 + (i % 5) as f64).collect();
    for size in 1..=40 {
        let c = contiguous_cost_split(&w, size);
        assert_eq!(c.len(), size + 1);
        assert_eq!((c[0], c[size]), (0, w.len()));
        assert!(c.windows(2).all(|p| p[0] <= p[1]), "cuts must not decrease");
    }
}

#[test]
fn cost_split_of_no_work_splits_on_count() {
    assert_eq!(contiguous_cost_split(&[0.0; 6], 3), vec![0, 2, 4, 6]);
    assert_eq!(contiguous_cost_split(&[], 3), vec![0, 0, 0, 0]);
}

#[test]
fn cost_split_balances_within_one_item() {
    let w: Vec<f64> = (0..49).map(|i| (49 - i) as f64 + 2.08).collect();
    let total: f64 = w.iter().sum();
    let wmax = w.iter().cloned().fold(0.0, f64::max);
    for size in [2, 3, 6] {
        let c = contiguous_cost_split(&w, size);
        for r in 0..size {
            let run: f64 = w[c[r]..c[r + 1]].iter().sum();
            assert!(
                (run - total / size as f64).abs() <= wmax,
                "size {size} run {r}: {run} vs ideal {}",
                total / size as f64
            );
        }
    }
}

/// `owner` and `range` say the same thing, with fewer panels than ranks,
/// empty ranks in the middle and very uneven costs included.
#[test]
fn every_panel_has_the_owner_whose_range_holds_it() {
    let uneven = [1.0, 1.0, 1e6, 1.0, 1.0, 1.0];
    for costs in [&[1.0, 1.0][..], &uneven, &[1.0; 17], &[]] {
        for size in [1, 2, 3, 6, 9] {
            let d = Distribution::by_cost(costs, size);
            assert_eq!((d.ranks(), d.npanels()), (size, costs.len()));
            for p in 0..costs.len() {
                let holders: Vec<usize> = (0..size)
                    .filter(|&r| (d.range(r).0..d.range(r).1).contains(&p))
                    .collect();
                assert_eq!(holders, vec![d.owner(p).unwrap()], "panel {p} of {costs:?}");
            }
            assert_eq!(d.owner(costs.len()), None);
        }
    }
    // The uneven case really leaves ranks without panels.
    let d = Distribution::by_cost(&uneven, 6);
    assert!(d.ranges().iter().any(|r| r.0 == r.1));
}

/// Rows to columns gives the matrix, whatever the ranks, the tier of the
/// panels, the balance and the size limit.
#[test]
fn redistribute_moves_every_element_on_every_tier() {
    let (rows, cols) = (11, 7);
    let even = (vec![1.0; rows], vec![1.0; cols]);
    let mut uneven = even.clone();
    uneven.0[2] = 1e6;
    uneven.1[5] = 1e6;
    // Fewer panels than ranks on both sides at 3 and 6 ranks.
    let few = (vec![1.0; 2], vec![1.0; 2]);
    let mut most_rounds = 0;
    for (row_cost, col_cost) in [even, uneven, few] {
        let (rows, cols) = (row_cost.len(), col_cost.len());
        for size in RANKS {
            let owned_rows = Distribution::by_cost(&row_cost, size).ranges();
            let owned_cols = Distribution::by_cost(&col_cost, size).ranges();
            let from = Layout {
                sections: by_rows(&owned_rows, cols),
                panel_rows: 2,
            };
            let to = Layout {
                sections: by_cols(rows, &owned_cols),
                panel_rows: 4,
            };
            for tier in TIERS {
                // `cols` is the smallest limit one row always fits.
                for limit in [MAX_MESSAGE_ELEMS, 2 * cols + 1, cols] {
                    let got = run_ranks(size, |c| {
                        let d = Driver::enter(c).unwrap();
                        rows_to_cols(&d, (&from, &to), (tier, limit), None).unwrap()
                    });
                    let plan = ExchangePlan::new(from.sections.clone(), to.sections.clone(), limit)
                        .unwrap();
                    most_rounds = most_rounds.max(plan.rounds());
                    for (r, (v, sent)) in got.iter().enumerate() {
                        let (q0, q1) = owned_cols[r];
                        let want: Vec<f64> = (0..rows)
                            .flat_map(|p| (q0..q1).map(move |q| elem(p, q)))
                            .collect();
                        assert_eq!(v, &want, "{size} ranks, {tier:?}, limit {limit}");
                        assert_eq!(sent.exchanges.len(), plan.rounds());
                        assert_eq!(sent.votes, ["move"]);
                        assert!(sent
                            .exchanges
                            .iter()
                            .all(|c| c.iter().sum::<usize>() <= limit));
                    }
                }
            }
        }
    }
    assert!(most_rounds > 1, "no case was split into rounds");
}

/// Bytes counted by hand. 10 rows of 6 on three ranks as rows 4 + 3 + 3, to
/// two columns each: a rank keeps 2 of its 6 columns and sends the other 4, so
/// 4·4·8 = 128, 3·4·8 = 96 and 96 bytes.
#[test]
fn bytes_sent_match_the_count_by_hand() {
    let from = Layout {
        sections: by_rows(&[(0, 4), (4, 7), (7, 10)], 6),
        panel_rows: 10,
    };
    let to = Layout {
        sections: by_cols(10, &[(0, 2), (2, 4), (4, 6)]),
        panel_rows: 10,
    };
    let run = |limit| {
        run_ranks(3, |c| {
            let d = Driver::enter(c).unwrap();
            rows_to_cols(&d, (&from, &to), (Tier::Memory, limit), None).unwrap();
            d.bytes_sent()
        })
    };
    let one = run(MAX_MESSAGE_ELEMS);
    let bytes: Vec<u64> = one.iter().map(|r| r.0).collect();
    assert_eq!(bytes, [128, 96, 96]);
    assert_eq!(one[0].1.exchanges, [[8, 8, 8]]);
    assert_eq!(one[1].1.exchanges, [[6, 6, 6]]);
    // A limit of 12 elements: a row costs its owner 6 and every receiver 2, so
    // a round ends when some rank has sent two rows (or received six). Rows
    // 0-2, then 2-6 (two of rank 0, two of rank 1), 6-9 (one of rank 1, two of
    // rank 2) and 9-10.
    let split = run(12);
    assert_eq!(
        split[1].1.exchanges,
        [[0, 0, 0], [4, 4, 4], [2, 2, 2], [0, 0, 0]]
    );
    for (r, (bytes, traffic)) in split.iter().enumerate() {
        assert_eq!(*bytes, one[r].0, "rounds do not change the total");
        assert_eq!(traffic.bytes_sent(r), *bytes);
    }
}

#[test]
fn a_plan_refuses_what_it_cannot_move() {
    let half = vec![Section::new((0, 2), (0, 4)), Section::default()];
    let all = vec![Section::new((0, 4), (0, 4)), Section::default()];
    let e = ExchangePlan::new(half.clone(), all.clone(), 100).unwrap_err();
    assert!(e.to_string().contains("wants 16 elements"), "{e}");
    let e = ExchangePlan::new(half.clone(), half.clone(), 3).unwrap_err();
    assert!(e.to_string().contains("one row"), "{e}");
    assert!(ExchangePlan::new(half, all[..1].to_vec(), 100).is_err());
}

/// Every rank sees every panel once, its own first and then its neighbours' in
/// ring order, in pieces or not, on every tier.
#[test]
fn ring_visits_every_panel_once() {
    let cols = 5;
    for rows in [2, 13] {
        for size in RANKS {
            let owned = Distribution::by_cost(&vec![1.0; rows], size).ranges();
            let layout = Layout {
                sections: by_rows(&owned, cols),
                panel_rows: 3,
            };
            for tier in TIERS {
                for limit in [MAX_MESSAGE_ELEMS, 4] {
                    let seen = run_ranks(size, |c| {
                        let d = Driver::enter(c).unwrap();
                        let mut m = matrix(&layout, d.rank(), tier, None);
                        let mut seen = Vec::new();
                        let visit =
                            |owner: usize, sec: Section, v: ndarray::ArrayView2<'_, f64>| {
                                assert!(sec.nrows() <= 3, "one panel at a time");
                                for ((i, j), &x) in v.indexed_iter() {
                                    assert_eq!(x, elem(sec.rows.0 + i, sec.cols.0 + j));
                                }
                                seen.push((owner, sec.rows));
                                Ok(())
                            };
                        ring_capped(&d, "ring", &mut m, limit, (|_, _| true, visit)).unwrap();
                        seen
                    });
                    for (me, (seen, _)) in seen.iter().enumerate() {
                        let mut want = Vec::new();
                        for owner in (0..size).map(|k| (me + k) % size) {
                            let (lo, hi) = owned[owner];
                            let starts = (lo..hi).step_by(3);
                            want.extend(starts.map(|p| (owner, (p, (p + 3).min(hi)))));
                        }
                        assert_eq!(seen, &want, "{size} ranks, {tier:?}, limit {limit}");
                    }
                }
            }
        }
    }
}

/// A ring that only sends to lower ranks sends nothing else.
#[test]
fn ring_sends_only_where_asked() {
    let layout = Layout {
        sections: by_rows(&[(0, 1), (1, 3), (3, 6)], 2),
        panel_rows: 6,
    };
    let out = run_ranks(3, |c| {
        let d = Driver::enter(c).unwrap();
        let mut m = matrix(&layout, d.rank(), Tier::Memory, None);
        let mut owners = Vec::new();
        ring(
            &d,
            "ring",
            &mut m,
            |from, to| from > to,
            |owner, _, _| {
                owners.push(owner);
                Ok(())
            },
        )
        .unwrap();
        owners
    });
    assert_eq!(out[0].0, [0, 1, 2]);
    assert_eq!(out[1].0, [1, 2]);
    assert_eq!(out[2].0, [2]);
    assert_eq!(out[0].1.exchanges, [[0, 0, 0], [0, 0, 0]]);
    assert_eq!(out[1].1.exchanges, [[4, 0, 0], [0, 0, 0]]);
    assert_eq!(out[2].1.exchanges, [[0, 6, 0], [6, 0, 0]]);
}

/// Run `body` on every world size with one failing rank, the last, and check
/// that every rank gets an error, the failing one its own.
fn one_rank_fails(
    what: &str,
    body: impl Fn(&FakeComm<'_>, bool) -> Result<(), FerricError> + Sync,
) {
    for size in RANKS {
        let out = run_ranks(size, |c| body(c, c.rank() + 1 == size));
        for (r, (res, _)) in out.iter().enumerate() {
            let e = res.as_ref().expect_err(what).to_string();
            assert!(!e.contains("has left"), "{what}: left the lockstep: {e}");
            if r + 1 == size {
                assert!(e.contains("boom") || e.contains("injected"), "{what}: {e}");
            }
        }
        // The same run without the failure succeeds: the failure is what ends
        // it.
        for (res, _) in run_ranks(size, |c| body(c, false)) {
            res.expect(what);
        }
    }
}

#[test]
fn a_failure_on_one_rank_is_an_error_on_every_rank() {
    let layouts = |size: usize| {
        let owned = Distribution::by_cost(&[1.0; 12], size).ranges();
        let from = Layout {
            sections: by_rows(&owned, 12),
            panel_rows: 2,
        };
        let to = Layout {
            sections: by_cols(12, &owned),
            panel_rows: 12,
        };
        (from, to)
    };
    // The last row belongs to the last rank; 24 elements force several rounds.
    one_rank_fails("reading the source", |c, fails| {
        let (from, to) = layouts(c.size());
        let d = Driver::enter(c)?;
        let row = fails.then_some(11);
        rows_to_cols(&d, (&from, &to), (Tier::Recompute, 24), row).map(|_| ())
    });
    one_rank_fails("making the target", |c, fails| {
        let (from, to) = layouts(c.size());
        let d = Driver::enter(c)?;
        let plan = ExchangePlan::new(from.sections.clone(), to.sections.clone(), 24)?;
        let source = matrix(&from, d.rank(), Tier::Memory, None);
        let sec = to.sections[d.rank()];
        redistribute(&d, "move", &plan, source, to, || {
            if fails {
                return Err(boom());
            }
            PanelStore::new(sec.nrows(), sec.ncols(), "target", &Residency::memory(12))
        })
        .map(|_| ())
    });
    one_rank_fails("the vote itself", |c, fails| {
        let (from, to) = layouts(c.size());
        let _armed = fails.then(|| inject_fault_for_test("move"));
        let d = Driver::enter(c)?;
        rows_to_cols(&d, (&from, &to), (Tier::Memory, 24), None).map(|_| ())
    });
    one_rank_fails("reading a ring panel", |c, fails| {
        let d = Driver::enter(c)?;
        let row = fails.then_some(11);
        let mut m = matrix(&layouts(c.size()).0, d.rank(), Tier::Recompute, row);
        ring(&d, "ring", &mut m, |_, _| true, |_, _, _| Ok(()))
    });
    one_rank_fails("visiting a ring panel", |c, fails| {
        let d = Driver::enter(c)?;
        let mut m = matrix(&layouts(c.size()).0, d.rank(), Tier::Memory, None);
        let visit = |_: usize, _: Section, _: ndarray::ArrayView2<'_, f64>| {
            if fails {
                Err(boom())
            } else {
                Ok(())
            }
        };
        ring(&d, "ring", &mut m, |_, _| true, visit)
    });
    one_rank_fails("a settled sum", |c, fails| {
        let local = if fails { Err(boom()) } else { Ok(()) };
        Driver::enter(c)?.settled_sum(local, &mut [1.0, 2.0], "sum")
    });
}

#[test]
fn a_settled_sum_adds_over_ranks_and_keeps_single_contributions() {
    for size in RANKS {
        let out = run_ranks(size, |c| {
            let d = Driver::enter(c).unwrap();
            // One element every rank adds to, one with a single contributor.
            let own = if d.rank() + 1 == size { 0.1 } else { 0.0 };
            let mut v = [1.0 + d.rank() as f64, own];
            d.settled_sum(Ok(()), &mut v, "sum").unwrap();
            v
        });
        let total = (size * (size + 1) / 2) as f64;
        assert!(out.iter().all(|r| r.0 == [total, 0.1]));
        assert_eq!(out[0].1.sums, [2]);
    }
}

#[test]
fn values_reach_every_rank_and_a_failure_does_too() {
    for size in RANKS {
        let out = run_ranks(size, |c| {
            let d = Driver::enter(c).unwrap();
            let all = d.all_values(Ok(0.1 + d.rank() as f64), "values").unwrap();
            let mut x = [0.3 + d.rank() as f64, 1.0 / (3.0 + d.rank() as f64)];
            d.from_root(Ok(()), &mut x, "root").unwrap();
            (all, x)
        });
        let want: Vec<f64> = (0..size).map(|r| 0.1 + r as f64).collect();
        for ((all, x), _) in &out {
            assert_eq!(all, &want);
            assert_eq!(x, &[0.3, 1.0 / 3.0]);
        }
    }
    one_rank_fails("a value", |c, fails| {
        let v = if fails { Err(boom()) } else { Ok(1.0) };
        Driver::enter(c)?.all_values(v, "values").map(|_| ())
    });
    one_rank_fails("the root's data", |c, fails| {
        let local = if fails { Err(boom()) } else { Ok(()) };
        Driver::enter(c)?.from_root(local, &mut [1.0], "root")
    });
}

/// A driver cannot be taken in a rayon worker or twice on one thread; the
/// serial body of an installed pool says so and may.
#[test]
fn collectives_are_refused_off_the_driver_thread() {
    let ctx = ParallelContext::for_rank(0, 1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    pool.install(|| {
        let refused = (0..64)
            .into_par_iter()
            .all(|_| Driver::enter(&ctx).is_err());
        assert!(refused, "a worker must not drive collectives");
        let d = Driver::enter_installed(&ctx).unwrap();
        assert!(d.agree(Ok(()), "serial body").is_ok());
        assert!(Driver::enter_installed(&ctx).is_err(), "already driving");
        drop(d);
        assert!(Driver::enter_installed(&ctx).is_ok());
    });
    assert!(Driver::enter(&ctx).is_ok());
}

/// The fake catches what would hang under MPI.
#[test]
fn the_fake_reports_ranks_out_of_step() {
    let left = run_ranks(3, |c| match c.rank() {
        0 => Ok(()),
        _ => c.agree(Ok(()), "alone"),
    });
    assert!(left[0].0.is_ok());
    for (res, _) in &left[1..] {
        let e = res.as_ref().unwrap_err().to_string();
        assert!(e.contains("has left"), "{e}");
    }
    let mixed = run_ranks(2, |c| c.agree(Ok(()), ["one", "two"][c.rank()]));
    for (res, _) in &mixed {
        let e = res.as_ref().unwrap_err().to_string();
        assert!(e.contains("different collectives"), "{e}");
    }
}

/// `ParallelContext` without a world is a one-rank [`Comm`].
#[test]
fn a_context_without_mpi_is_one_rank() {
    let ctx = ParallelContext::for_rank(0, 1);
    let d = Driver::enter(&ctx).unwrap();
    let from = Layout {
        sections: by_rows(&[(0, 5)], 3),
        panel_rows: 2,
    };
    let to = Layout {
        sections: by_cols(5, &[(0, 3)]),
        panel_rows: 5,
    };
    let got = rows_to_cols(&d, (&from, &to), (Tier::Memory, 6), None).unwrap();
    let want: Vec<f64> = (0..5)
        .flat_map(|p| (0..3).map(move |q| elem(p, q)))
        .collect();
    assert_eq!(got, want);
    assert_eq!(d.bytes_sent(), 0);
}
