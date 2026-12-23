//! Plans run in every tier against a loop over all indices that shares nothing
//! with the engine, on the contractions of the planner's own tests.

use super::*;
use crate::contract::plan::tests::{counter, random_job, Lcg};
use crate::contract::plan::{plan, Placement, Placements};
use crate::store::Residency;
use std::collections::HashMap;

const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

fn random_values(r: &mut Lcg, shape: &[usize]) -> ArrayD<f64> {
    let mut x = || (r.below(1 << 30) as f64 / (1u64 << 29) as f64) - 1.0;
    ArrayD::from_shape_simple_fn(IxDyn(shape), &mut x)
}

/// `x` over `term` as `(rows along index, the rest)`.
fn as_rows(x: &ArrayD<f64>, term: &[char], index: char) -> ndarray::Array2<f64> {
    let axis = term.iter().position(|&c| c == index).unwrap();
    let mut order: Vec<usize> = (0..term.len()).filter(|&a| a != axis).collect();
    order.insert(0, axis);
    let v = x.view().permuted_axes(IxDyn(&order));
    let v = v.as_standard_layout().into_owned();
    let n = v.shape()[0];
    let cols = v.len() / n;
    v.into_shape_with_order((n, cols)).unwrap()
}

/// The dense operands of `p` and what running it gives.
struct Case {
    plan: ContractPlan,
    terms: Vec<Vec<char>>,
    out: Vec<char>,
    operands: Vec<ArrayD<f64>>,
    before: ArrayD<f64>,
    alpha: f64,
    beta: f64,
}

impl Case {
    fn new(plan: ContractPlan, r: &mut Lcg) -> Self {
        let (ins, out) = plan.spec.split_once("->").unwrap();
        let terms: Vec<Vec<char>> = ins.split(',').map(|t| t.chars().collect()).collect();
        let out: Vec<char> = out.chars().collect();
        let mut operands: Vec<ArrayD<f64>> = Vec::new();
        for (shape, p) in plan.shapes.iter().zip(&plan.placements.operands) {
            let x = match p {
                Placement::SameAs(b) => operands[*b].clone(),
                _ => random_values(r, shape),
            };
            operands.push(x);
        }
        let mut case = Case {
            plan,
            terms,
            before: ArrayD::zeros(IxDyn(&[])),
            out,
            operands,
            alpha: -0.75,
            beta: 0.0,
        };
        case.before = random_values(r, &case.plan.output_shape());
        if !case.disk_output() && r.below(2) == 0 {
            case.beta = 1.5;
        }
        case
    }

    fn disk_output(&self) -> bool {
        matches!(
            self.plan.placements.output,
            Placement::Panels {
                tier: Tier::Disk,
                ..
            }
        )
    }

    fn extents(&self) -> HashMap<char, usize> {
        let shapes = self.plan.shapes.iter().flatten().copied();
        self.terms.iter().flatten().copied().zip(shapes).collect()
    }

    /// Run the plan with every stored operand in `tier`, or in the tier it was
    /// planned for.
    fn run(&self, tier: Option<Tier>) -> Result<(ArrayD<f64>, Moved), FerricError> {
        let mut stores: Vec<Option<PanelStore>> = Vec::new();
        let mut panels: Vec<Option<Panels<'_>>> = Vec::new();
        for (k, p) in self.plan.placements.operands.iter().enumerate() {
            let (mut store, mut made) = (None, None);
            if let Placement::Panels {
                index,
                rows,
                tier: planned,
            } = *p
            {
                let x = as_rows(&self.operands[k], &self.terms[k], index);
                let at = Residency {
                    tier: tier.unwrap_or(planned),
                    panel_rows: rows,
                };
                let (n, cols) = x.dim();
                let fill = move |r0: usize, mut v: ndarray::ArrayViewMut2<'_, f64>| {
                    let rows = v.nrows();
                    v.assign(&x.slice(ndarray::s![r0..r0 + rows, ..]));
                    Ok(())
                };
                let built = Panels::build(n, cols, "operand", &at, fill)?;
                // Both ways to hand over a store.
                if k % 2 == 1 && at.tier != Tier::Recompute {
                    store = built.into_store();
                } else {
                    made = Some(built);
                }
            }
            stores.push(store);
            panels.push(made);
        }
        let mut sources = Vec::new();
        let all = self.plan.placements.operands.iter().zip(&self.operands);
        for ((store, made), (p, x)) in stores.iter().zip(&mut panels).zip(all) {
            sources.push(match (p, store, made) {
                (Placement::SameAs(b), _, _) => Source::SameAs(*b),
                (_, Some(s), _) => Source::Store(s),
                (_, _, Some(p)) => Source::Panels(p),
                _ => Source::Memory(x.view()),
            });
        }
        let mut out = self.before.clone();
        if !self.disk_output() {
            let dest = Dest::Memory(out.view_mut());
            let m = contract(&self.plan, sources, dest, self.alpha, self.beta)?;
            return Ok((out, m));
        }
        let rows = out.shape()[0];
        let at = Residency {
            tier: tier.filter(|&t| t == Tier::Memory).unwrap_or(Tier::Disk),
            panel_rows: 1,
        };
        let mut store = PanelStore::new(rows, out.len() / rows, "output", &at)?;
        let dest = Dest::Store(&mut store);
        let m = contract(&self.plan, sources, dest, self.alpha, self.beta)?;
        let out = ArrayD::from_shape_vec(self.before.raw_dim(), store.to_vec()?).unwrap();
        Ok((out, m))
    }

    /// `got` against the sum over every index, and how far each element may be
    /// from it: `n` terms of `m` factors, added in any order, are within
    /// `(n + m) eps` of the sum of their magnitudes.
    fn check(&self, got: &ArrayD<f64>) -> Result<(), String> {
        let extents = self.extents();
        let mut summed: Vec<char> = extents.keys().copied().collect();
        summed.retain(|c| !self.out.contains(c));
        let names: Vec<char> = self.out.iter().chain(&summed).copied().collect();
        let place = |t: &[char]| -> Vec<usize> {
            let at = |c| names.iter().position(|x| x == c).unwrap();
            t.iter().map(at).collect()
        };
        let places: Vec<Vec<usize>> = self.terms.iter().map(|t| place(t)).collect();
        let of = |g: &[char]| counter(&g.iter().map(|c| extents[c]).collect::<Vec<_>>());
        let inner = of(&summed);
        for o in of(&self.out) {
            let old = self.beta * self.before[IxDyn(&o)];
            let (mut sum, mut size) = (old, old.abs());
            for i in &inner {
                let at = [o.as_slice(), i.as_slice()].concat();
                let x = self.operands.iter().zip(&places).map(|(x, p)| {
                    let p: Vec<usize> = p.iter().map(|&a| at[a]).collect();
                    x[IxDyn(&p)]
                });
                let x = self.alpha * x.product::<f64>();
                sum += x;
                size += x.abs();
            }
            let terms = inner.len() + self.terms.len() + 2;
            let bar = 2.0 * terms as f64 * f64::EPSILON * size;
            let g = got[IxDyn(&o)];
            if (g - sum).abs() > bar || g.is_nan() {
                return Err(format!(
                    "{o:?}: {g:e}, the loop gives {sum:e} (bar {bar:e})"
                ));
            }
        }
        Ok(())
    }
}

fn bits(x: &ArrayD<f64>) -> Vec<u64> {
    x.iter().map(|x| x.to_bits()).collect()
}

/// Random contractions with every kind of placement and split, each run at the
/// tiers it was planned for and with all stored operands in each tier.
fn random_cases(seed: u64, rounds: usize, mut f: impl FnMut(&Case)) {
    let mut r = Lcg(seed);
    let mut done = 0;
    while done < rounds {
        let job = random_job(&mut r, 4);
        let loops: usize = job.extents.iter().map(|x| x.1).product();
        if loops > 30_000 {
            continue;
        }
        done += 1;
        // The plan for a budget between the smallest and the largest peak, and
        // one split taken at random whatever it costs.
        let whole = job.choose(usize::MAX);
        let least = job.choose(0);
        let between = r.below(whole.peak_bytes().saturating_sub(least.peak_bytes()) + 1);
        let mut plans = vec![job.choose(least.peak_bytes() + between), whole];
        let splits = job.candidates();
        if !splits.is_empty() {
            let c = splits[r.below(splits.len())];
            let width = c.align * (1 + r.below(c.max));
            let cost = job.cost(Some((c.index, width)));
            plans.push(job.record(Some((c, width)), cost, 0));
        }
        for p in plans {
            f(&Case::new(p, &mut r));
        }
    }
}

/// The same bits in memory, on disk and recomputed, and the right ones.
#[test]
fn every_tier_gives_the_bits_of_the_same_right_answer() {
    let (mut split, mut streamed, mut summed, mut stored) = (0, 0, 0, 0);
    random_cases(3, 400, |case| {
        let p = &case.plan;
        let (first, _) = case.run(None).unwrap();
        case.check(&first).unwrap_or_else(|e| panic!("{e}\n{p}"));
        for tier in TIERS {
            let (got, _) = case.run(Some(tier)).unwrap();
            assert_eq!(bits(&got), bits(&first), "{tier:?}\n{p}");
        }
        split += usize::from(p.split.is_some());
        streamed += usize::from(p.steps.iter().any(|s| s.stream.is_some()));
        let class = p.split.map(|s| s.class);
        summed += usize::from(class == Some(crate::contract::plan::IndexClass::Contracted));
        let panels = |x: &&Placement| matches!(x, Placement::Panels { .. });
        stored += usize::from(p.placements.operands.iter().filter(panels).count() > 1);
    });
    for n in [split, streamed, summed, stored] {
        assert!(n > 20, "{split} {streamed} {summed} {stored}");
    }
}

/// What is read, recomputed and written is what the plan says.
#[test]
fn the_reads_are_the_planned_reads() {
    let mut moved = 0;
    random_cases(17, 300, |case| {
        let p = &case.plan;
        let (_, m) = case.run(None).unwrap();
        let said = Moved {
            read: p.bytes_read,
            recomputed: p.bytes_recomputed,
            written: p.bytes_written,
        };
        assert_eq!(m, said, "{p}");
        moved += usize::from(m.read > 0 && p.split.is_some());
        let (_, m) = case.run(Some(Tier::Memory)).unwrap();
        assert_eq!(m, Moved::default(), "nothing moves in memory");
    });
    assert!(moved > 20, "{moved}");
}

const NO: usize = 3;
const NV: usize = 6;
const NX: usize = 20;

/// `"Pac,Pbd,ijcd->ijab"` with the factor twice, stored over `P`, in slices
/// of `a`.
fn ladder(tier: Tier) -> ContractPlan {
    let (b, t) = ([NX, NV, NV], [NO, NO, NV, NV]);
    let placements = Placements {
        operands: vec![
            Placement::Panels {
                index: 'P',
                rows: 7,
                tier,
            },
            Placement::SameAs(0),
            Placement::Memory,
        ],
        output: Placement::Memory,
    };
    let shapes: [&[usize]; 3] = [&b, &b, &t];
    let at = |budget| plan("Pac,Pbd,ijcd->ijab", &shapes, &placements, budget).unwrap();
    // Two slices of the half of (ac|bd) and its copy, and the output block.
    let room = 2 * 4 * NV.pow(3) + NO * NO * 4 * NV;
    let held = at(usize::MAX).resident.iter().map(|x| x.1).sum::<usize>();
    let p = at(8 * (held + room));
    let s = p.split.unwrap();
    assert_eq!((s.index, s.width, s.slices), ('a', 4, 2), "{p}");
    assert_eq!(p.steps[0].stream, Some(('P', 7)));
    assert!(p.steps[1].swapped);
    p
}

/// The ladder, whose output order `einsum_chain_dyn` refuses, runs in slices.
#[test]
fn the_sliced_ladder_runs_with_its_terms_exchanged() {
    let mut r = Lcg(5);
    let case = Case::new(ladder(Tier::Disk), &mut r);
    let x: Vec<ArrayViewD<'_, f64>> = case.operands.iter().map(|x| x.view()).collect();
    assert!(crate::einsum_chain_dyn(&case.plan.spec, &x, 1.0).is_err());
    let (got, m) = case.run(None).unwrap();
    case.check(&got).unwrap();
    // One pass over the factor per slice, not one per operand and slice.
    assert_eq!(m.read, 2 * bytes(NX * NV * NV));
}

/// The check sees a slice read at the wrong place. The operand is replaced by
/// what a run that never moved its slice would read: the first slice again.
/// (Set `x.start` to 0 in `cut` to see the tests above fail in the same way.)
#[test]
fn a_slice_at_the_wrong_offset_is_caught() {
    let mut r = Lcg(5);
    let mut case = Case::new(ladder(Tier::Recompute), &mut r);
    let (right, _) = case.run(None).unwrap();
    case.check(&right).unwrap();
    let factor = case.operands[0].clone();
    let width = case.plan.split.unwrap().width;
    // Only `a`, an index of the first factor, is sliced: give the two factors
    // separate tensors so that the second keeps its values.
    case.plan.placements.operands[1] = Placement::Memory;
    let (right, _) = case.run(None).unwrap();
    case.check(&right).unwrap();
    for a in width..NV {
        let first = factor.index_axis(Axis(1), a - width).to_owned();
        case.operands[0].index_axis_mut(Axis(1), a).assign(&first);
    }
    let (wrong, _) = case.run(None).unwrap();
    case.operands[0] = factor;
    assert!(case.check(&wrong).is_err());
}

#[test]
fn operands_that_are_not_as_planned_are_errors() {
    let mut r = Lcg(1);
    let case = Case::new(ladder(Tier::Disk), &mut r);
    let b = as_rows(&case.operands[0], &case.terms[0], 'P');
    let store = |panel| {
        let (v, _) = b.clone().into_raw_vec_and_offset();
        PanelStore::from_vec(NX, NV * NV, panel, "B", v).unwrap()
    };
    let (right, wrong) = (store(7), store(5));
    let t = &case.operands[2];
    let mut out = case.before.clone();
    fn accepted<'a, 'p>(
        out: &mut ArrayD<f64>,
        plan: &ContractPlan,
        [b, again]: [Source<'a, 'p>; 2],
        t: ArrayViewD<'a, f64>,
    ) -> bool {
        let operands = vec![b, again, Source::Memory(t)];
        contract(plan, operands, Dest::Memory(out.view_mut()), 1.0, 0.0).is_ok()
    }
    let p = &case.plan;
    assert!(accepted(
        &mut out,
        p,
        [Source::Store(&right), Source::SameAs(0)],
        t.view()
    ));
    assert!(!accepted(
        &mut out,
        p,
        [Source::Store(&wrong), Source::SameAs(0)],
        t.view()
    ));
    let again = Source::Store(&right);
    assert!(!accepted(
        &mut out,
        p,
        [Source::Store(&right), again],
        t.view()
    ));
    let dense = Source::Memory(case.operands[0].view());
    assert!(!accepted(&mut out, p, [dense, Source::SameAs(0)], t.view()));
    // Transposed: the right shape, not contiguous.
    let turned = t.view().permuted_axes(IxDyn(&[1, 0, 2, 3]));
    assert!(!accepted(
        &mut out,
        p,
        [Source::Store(&right), Source::SameAs(0)],
        turned
    ));
    let mut bent = p.clone();
    bent.split.as_mut().unwrap().width = 0;
    assert!(!accepted(
        &mut out,
        &bent,
        [Source::Store(&right), Source::SameAs(0)],
        t.view()
    ));

    // An output on disk cannot be added to, and must have been planned.
    let at = Residency {
        tier: Tier::Disk,
        panel_rows: 1,
    };
    let (x, y) = (
        random_values(&mut r, &[2, 3]),
        random_values(&mut r, &[3, 4]),
    );
    let shapes: [&[usize]; 2] = [&[2, 3], &[3, 4]];
    let mut places = Placements::memory(2);
    let into_disk = |places: &Placements, beta| {
        let p = plan("ij,jk->ik", &shapes, places, usize::MAX).unwrap();
        let mut out = PanelStore::new(2, 4, "out", &at).unwrap();
        let operands = vec![Source::Memory(x.view()), Source::Memory(y.view())];
        contract(&p, operands, Dest::Store(&mut out), 1.0, beta).map(|m| m.written)
    };
    assert!(into_disk(&places, 0.0).is_err());
    places.output = Placement::Panels {
        index: 'i',
        rows: 1,
        tier: Tier::Disk,
    };
    assert_eq!(into_disk(&places, 0.0).unwrap(), 64);
    assert!(into_disk(&places, 1.0).is_err());
}

/// A sum over nothing leaves `beta * dest`.
#[test]
fn an_empty_sum_scales_the_output() {
    let p = plan(
        "ij,jk->ik",
        &[&[2, 0], &[0, 2]],
        &Placements::memory(2),
        1000,
    )
    .unwrap();
    let (x, y) = (
        ArrayD::<f64>::zeros(IxDyn(&[2, 0])),
        ArrayD::<f64>::zeros(IxDyn(&[0, 2])),
    );
    for (beta, want) in [(2.0, 6.0), (0.0, 0.0)] {
        let mut out = ArrayD::from_elem(IxDyn(&[2, 2]), 3.0);
        let operands = vec![Source::Memory(x.view()), Source::Memory(y.view())];
        contract(&p, operands, Dest::Memory(out.view_mut()), 1.0, beta).unwrap();
        assert!(out.iter().all(|&v| v == want));
    }
}

/// The bits do not follow the thread count.
#[test]
fn the_result_does_not_follow_the_thread_count() {
    let case = Case::new(ladder(Tier::Disk), &mut Lcg(9));
    let in_pool = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let pool = pool.build().unwrap();
        pool.install(|| bits(&case.run(None).unwrap().0))
    };
    assert_eq!(in_pool(1), in_pool(5));
}
