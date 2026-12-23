//! Two dense terms of the open-shell methods run from a contraction plan
//! (`ferric_tensors::contract::execute`) beside the code that computes them
//! today. The production terms are not replaced.
//!
//! - open-shell CCSD, `W_mNiJ += tau_iJeF (me|NF)`: [`crate::u_ccsd::ein`];
//! - LinLCCD hole ladder, `R_ijab += (ik|jl) T_klab`: the accumulating GEMM of
//!   `linlccd_closed_shell::residual`.
//!
//! `timing_at_ample_memory` is the stop rule of the executor: at ample memory a
//! planned term may take at most 5% longer than the present code, or methods
//! keep their own loops and the planner is a memory-planning tool only.

use crate::u_ccsd::ein;
use ferric_core::FerricError;
use ferric_tensors::contract::execute::{contract, Dest, Moved, Source};
use ferric_tensors::contract::plan::{plan, ContractPlan, Placement, Placements};
use ferric_tensors::einsum_dyn_into;
use ferric_tensors::store::{Panels, Residency, Tier};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use std::time::Instant;

const CCSD: &str = "iJeF,meNF->mNiJ";
const LINLCCD: &str = "ijkl,klab->ijab";

fn tensor(shape: &[usize], seed: u64) -> ArrayD<f64> {
    let mut x = seed;
    ArrayD::from_shape_simple_fn(IxDyn(shape), || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 34) as f64 / (1u64 << 29) as f64 - 1.0
    })
}

/// The two operands of each term for `no` and `nv` orbitals per spin.
fn operands(spec: &str, no: [usize; 2], nv: [usize; 2]) -> [ArrayD<f64>; 2] {
    let ([o, p], [v, w]) = (no, nv);
    match spec {
        CCSD => [tensor(&[o, p, v, w], 1), tensor(&[o, v, p, w], 2)],
        _ => [tensor(&[o, o, o, o], 3), tensor(&[o, o, v, v], 4)],
    }
}

/// `r += term` as the methods compute it now.
fn present(spec: &str, [x, y]: &[ArrayD<f64>; 2], r: &mut ArrayD<f64>) {
    if spec == CCSD {
        *r += &ein(spec, &[x, y]);
        return;
    }
    let pair = |a: ArrayViewD<'_, f64>| -> [usize; 2] {
        let s = a.shape();
        [s[0] * s[1], s[2] * s[3]]
    };
    let (sx, sy, sr) = (pair(x.view()), pair(y.view()), pair(r.view()));
    einsum_dyn_into(
        "pq,qr->pr",
        x.view().into_shape_with_order(IxDyn(&sx)).unwrap(),
        y.view().into_shape_with_order(IxDyn(&sy)).unwrap(),
        r.view_mut().into_shape_with_order(IxDyn(&sr)).unwrap(),
        1.0,
        1.0,
    )
    .unwrap();
}

fn planned(p: &ContractPlan, [x, y]: &[ArrayD<f64>; 2], r: &mut ArrayD<f64>) {
    let operands = vec![Source::Memory(x.view()), Source::Memory(y.view())];
    contract(p, operands, Dest::Memory(r.view_mut()), 1.0, 1.0).unwrap();
}

fn plan_for(spec: &str, x: &[ArrayD<f64>; 2], second: Placement, budget: usize) -> ContractPlan {
    let places = Placements {
        operands: vec![Placement::Memory, second],
        output: Placement::Memory,
    };
    plan(spec, &[x[0].shape(), x[1].shape()], &places, budget).unwrap()
}

/// The largest `|a - b|` over the largest `|b|`.
fn off(a: &ArrayD<f64>, b: &ArrayD<f64>) -> f64 {
    let top = b.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
    d.fold(0.0f64, f64::max) / top
}

/// `r += term` with the second operand stored in rows of its first index.
fn out_of_core(
    p: &ContractPlan,
    [x, y]: &[ArrayD<f64>; 2],
    tier: Tier,
    r: &mut ArrayD<f64>,
) -> Result<Moved, FerricError> {
    let Placement::Panels { rows, .. } = p.placements.operands[1] else {
        panic!("planned in panels");
    };
    let n = y.shape()[0];
    let cols = y.len() / n;
    let at = Residency {
        tier,
        panel_rows: rows,
    };
    let y = y.view().into_shape_with_order((n, cols)).unwrap();
    let mut y = Panels::build(n, cols, "operand", &at, |r0, mut v| {
        let rows = v.nrows();
        v.assign(&y.slice(ndarray::s![r0..r0 + rows, ..]));
        Ok(())
    })?;
    let operands = vec![Source::Memory(x.view()), Source::Panels(&mut y)];
    Ok(contract(p, operands, Dest::Memory(r.view_mut()), 1.0, 1.0)?)
}

/// Each term from a plan is the present term: in memory, and out of core with
/// the same bits in every tier.
#[test]
fn both_terms_agree_with_the_present_code() {
    for (spec, stored) in [(CCSD, 'm'), (LINLCCD, 'k')] {
        let x = operands(spec, [4, 3], [9, 11]);
        let whole = plan_for(spec, &x, Placement::Memory, usize::MAX);
        assert!(whole.split.is_none());
        let before = tensor(&whole.output_shape(), 9);
        let (mut want, mut got) = (before.clone(), before.clone());
        present(spec, &x, &mut want);
        planned(&whole, &x, &mut got);
        // Sums of 99 or 16 products of order 1.
        assert!(off(&got, &want) < 1e-13, "{spec}");
        if spec == LINLCCD {
            assert_eq!(got, want, "the same GEMM");
        }

        let panels = Placement::Panels {
            index: stored,
            rows: 1,
            tier: Tier::Disk,
        };
        let p = plan_for(spec, &x, panels, 0);
        assert!(p.split.is_some() || p.steps[0].stream.is_some(), "{p}");
        let mut first: Option<ArrayD<f64>> = None;
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            let mut got = before.clone();
            let moved = out_of_core(&p, &x, tier, &mut got).unwrap();
            assert!(off(&got, &want) < 1e-13, "{spec} {tier:?}");
            if tier == Tier::Disk {
                assert_eq!(moved.read, p.bytes_read);
            }
            let first = &*first.get_or_insert_with(|| got.clone());
            assert_eq!(&got, first, "{spec} {tier:?}");
        }
    }
}

/// The stop rule. Both ways run in turn on the same data; the fastest of nine
/// runs of each is compared. Run alone on a quiet machine:
///
/// ```text
/// OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-cc --lib \
///     einsum_exec_two_terms::timing -- --ignored --nocapture
/// ```
///
/// with `RAYON_NUM_THREADS=1` and again with the number of physical cores.
#[test]
#[ignore = "timing: run alone in release mode on a quiet machine"]
fn timing_at_ample_memory() {
    let mut worst = 0.0f64;
    for (no, nv) in [([12, 10], [50, 52]), ([30, 28], [100, 102])] {
        for spec in [CCSD, LINLCCD] {
            let x = operands(spec, no, nv);
            let mut r = ArrayD::zeros(IxDyn(
                &plan_for(spec, &x, Placement::Memory, usize::MAX).output_shape(),
            ));
            let mut best = [f64::INFINITY; 2];
            for _ in 0..9 {
                let t = Instant::now();
                present(spec, &x, &mut r);
                best[0] = best[0].min(t.elapsed().as_secs_f64());
                // Planning is part of the cost.
                let t = Instant::now();
                let p = plan_for(spec, &x, Placement::Memory, usize::MAX);
                planned(&p, &x, &mut r);
                best[1] = best[1].min(t.elapsed().as_secs_f64());
            }
            let ratio = best[1] / best[0];
            println!(
                "{spec} no={no:?} nv={nv:?}: present {:.5} s, planned {:.5} s, ratio {ratio:.3}",
                best[0], best[1]
            );
            worst = worst.max(ratio);
        }
    }
    assert!(worst <= 1.05, "a planned term is {worst:.3} times as slow");
}
