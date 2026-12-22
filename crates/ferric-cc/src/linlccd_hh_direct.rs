//! LinLCCD(hh) and drivers-only solved without iterating.
//!
//! The hh equation couples only occupied pairs: for each `(a,b)`
//!
//! ```text
//! (M − (ε_a + ε_b)) T^ab = V^ab,   M_ij,kl = δ_ij,kl (ε_i + ε_j) − (ik|jl)
//! ```
//!
//! with `V_ij^ab = (ia|jb)` (`book/src/16-coupled-cluster/05-linlccd.md#linlccd-hh-direct`).
//! `M` is symmetric and the same for every `(a,b)`, so one eigendecomposition
//! `M = U λ Uᵀ` of size `o²` gives the solution the Jacobi/DIIS iteration
//! converges to,
//!
//! ```text
//! T^ab = U [ (Uᵀ V^ab) / (λ − ε_a − ε_b) ],
//! ```
//!
//! at two `o⁴v²` GEMMs, one iteration's hh ladder being one of them. Without
//! the ladder `M` is diagonal and `T = V / D`.
//!
//! # Memory
//!
//! `(a,b)` are independent, so `V` is formed from `B_ov`, solved and dropped a
//! panel of virtuals `a` at a time. Held for the solve: `T`, which is the
//! result (`o²v²`), `B_ov`, `U` (`o⁴`) and the panel buffers. There are no
//! denominators, no residual and no DIIS history. `T` in one panel is filled
//! in place beside two buffers of its size; in several, each of the three
//! buffers holds `o²·(panel)·v`. The panel height depends on the shape and the
//! budget only. Nothing here needs scratch disk; the AO 3-index tensor of the
//! setup is on the tensor store.

use crate::linlccd::{LadderVariant, LinLccdShape};
use ferric_core::memory::plan::{Lifetime, MemoryPlan, WidthRule, F64_BYTES};
use ferric_core::FerricError;
use ferric_mp2::mo_transform::{dressed_setup_elems, AoSetup};
use ferric_tensors::einsum_dyn_into;
use ndarray::{s, Array2, Array4, ArrayD, ArrayView3, ArrayViewD, ArrayViewMutD, Ix3, IxDyn};
use ndarray_linalg::{Eigh, UPLO};
use rayon::prelude::*;

/// f64 of the panel buffers at `rows` virtuals per panel.
fn buffer_elems(no: usize, nv: usize, rows: usize) -> usize {
    let row = no.saturating_mul(no).saturating_mul(nv);
    if rows >= nv {
        row.saturating_mul(nv).saturating_mul(2)
    } else {
        row.saturating_mul(rows).saturating_mul(3)
    }
}

/// The memory plan of the direct solve, the AO tensor of its setup in memory,
/// and the virtuals per panel: all of them when that fits beside what the
/// solve holds, else the most that do (at least one).
pub(crate) fn memory_plan(
    shape: LinLccdShape,
    variant: LadderVariant,
    budget_bytes: usize,
) -> (MemoryPlan, usize) {
    let LinLccdShape { no, nv, naux, .. } = shape;
    let o2 = no.saturating_mul(no);
    let oovv = o2.saturating_mul(nv).saturating_mul(nv);
    let b_ov = naux.saturating_mul(no).saturating_mul(nv);
    let hh = if variant.needs_oooo() {
        o2.saturating_mul(o2)
    } else {
        0
    };
    let held = oovv.saturating_add(b_ov).saturating_add(hh);
    let spare = (budget_bytes / F64_BYTES).saturating_sub(held);
    let rows = if buffer_elems(no, nv, nv) <= spare {
        nv
    } else {
        WidthRule::up_to(nv.max(1)).width_within(spare, buffer_elems(no, nv, 1).max(1))
    };

    let mut plan = MemoryPlan::with_budget_bytes(
        budget_bytes,
        format!(
            "closed-shell RI LinLCCD {} (no={no}, nv={nv}, naux={naux}; direct solve)",
            variant.as_str()
        ),
    );
    plan.reserve("T [i,j,a,b] (the result)", oovv, Lifetime::Resident);
    plan.reserve("dressed B_ov", b_ov, Lifetime::Resident);
    plan.reserve(
        &format!("(ia|jb) panel buffers ({rows} of {nv} virtuals)"),
        buffer_elems(no, nv, rows),
        Lifetime::Resident,
    );
    if hh > 0 {
        plan.reserve("hh operand (ik|jl): eigenvectors", hh, Lifetime::Resident);
        plan.reserve(
            "forming the hh operand (dressed B_oo, matrix), before T",
            naux.saturating_mul(o2)
                .saturating_add(hh)
                .saturating_sub(oovv.saturating_add(buffer_elems(no, nv, rows))),
            Lifetime::Transient,
        );
    }
    ao_setup(shape, variant, rows).reserve_dense(&mut plan);
    (plan, rows)
}

/// The setup stage: the AO tensor and the blocks built from it, before `T`,
/// the panel buffers and the eigenvectors exist.
pub(crate) fn ao_setup(
    shape: LinLccdShape,
    variant: LadderVariant,
    rows: usize,
) -> AoSetup<'static> {
    let LinLccdShape {
        no, nv, nbas, naux, ..
    } = shape;
    let (o2, ov) = (no.saturating_mul(no), no.saturating_mul(nv));
    let oo = if variant.needs_oooo() { o2 } else { 0 };
    AoSetup {
        label: "setup: eri3_ao (P|mn) + dressed B_ov/B_oo blocks",
        naux,
        nao: nbas,
        beside: dressed_setup_elems(naux, ov.saturating_add(oo))
            .saturating_sub(naux.saturating_mul(ov)),
        later: o2
            .saturating_mul(nv)
            .saturating_mul(nv)
            .saturating_add(buffer_elems(no, nv, rows))
            .saturating_add(oo.saturating_mul(oo)),
    }
}

/// `M = U λ Uᵀ` of the module notes.
struct HhModes {
    lambda: Vec<f64>,
    u: Array2<f64>,
}

impl HhModes {
    /// From `B_oo` `(naux, o, o)` (consumed) and the occupied energies.
    fn new(b_oo: ArrayD<f64>, eo: &[f64]) -> Result<Self, FerricError> {
        let no = eo.len();
        let o2 = no * no;
        let m = {
            // (ik|jl) at [i,k,j,l].
            let mut g = Array2::<f64>::zeros((o2, o2));
            einsum_dyn_into(
                "Pik,Pjl->ikjl",
                b_oo.view(),
                b_oo.view(),
                g.view_mut()
                    .into_shape_with_order(IxDyn(&[no, no, no, no]))
                    .map_err(shape_error)?,
                -1.0,
                0.0,
            )
            .map_err(gemm_error)?;
            let mut m = Array2::from_shape_fn((o2, o2), |(ij, kl)| {
                g[[(ij / no) * no + kl / no, (ij % no) * no + kl % no]]
            });
            for ij in 0..o2 {
                m[[ij, ij]] += eo[ij / no] + eo[ij % no];
            }
            m
        };
        drop(b_oo);
        let (lambda, u) = m
            .eigh(UPLO::Lower)
            .map_err(|e| FerricError::General(format!("LinLCCD hh eigenproblem: {e}")))?;
        Ok(Self {
            lambda: lambda.to_vec(),
            u: u.as_standard_layout().into_owned(),
        })
    }
}

fn shape_error(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("LinLCCD direct solve: {e}"))
}

fn gemm_error(e: ferric_tensors::TensorError) -> FerricError {
    FerricError::General(format!("LinLCCD direct solve GEMM: {e}"))
}

/// `(E, T[i,j,a,b])` of drivers-only (`b_oo = None`) or LinLCCD(hh), from the
/// dressed blocks `B_ov` `(naux, o, v)` and `B_oo` `(naux, o, o)`, in panels of
/// `rows` virtuals `a`.
///
/// Refuses a system whose `λ_max` reaches `2 ε_LUMO`: some `(a,b)` then has a
/// zero or negative gap, where the equation has no ground-state solution (the
/// iteration diverged there).
pub(crate) fn solve(
    b_ov: ArrayD<f64>,
    b_oo: Option<ArrayD<f64>>,
    (eo, ev): (&[f64], &[f64]),
    rows: usize,
) -> Result<(f64, Array4<f64>), FerricError> {
    let (no, nv) = (eo.len(), ev.len());
    let o2 = no * no;
    if o2 * nv == 0 {
        return Ok((0.0, Array4::zeros((no, no, nv, nv))));
    }
    let b_ov = b_ov.into_dimensionality::<Ix3>().map_err(shape_error)?;
    let hh = b_oo.map(|b| HhModes::new(b, eo)).transpose()?;
    let max = |x: &[f64]| x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let top = hh.as_ref().map_or(2.0 * max(eo), |h| max(&h.lambda));
    let lumo = ev.iter().copied().fold(f64::INFINITY, f64::min);
    if top.partial_cmp(&(2.0 * lumo)) != Some(std::cmp::Ordering::Less) {
        return Err(FerricError::Convergence(format!(
            "closed-shell LinLCCD: no gap between the occupied pairs (highest {top:.6} Eh) and \
             twice the lowest virtual energy ({:.6} Eh); the amplitude equation is singular \
             or has no ground-state solution",
            2.0 * lumo
        )));
    }

    let rows = rows.clamp(1, nv);
    let panel = o2 * rows * nv;
    let (mut g, mut v) = (vec![0.0; panel], vec![0.0; panel]);
    let mut part = vec![0.0; if rows < nv { panel } else { 0 }];
    let mut t = Array4::<f64>::zeros((no, no, nv, nv));
    let mut e = 0.0;
    for a0 in (0..nv).step_by(rows) {
        let a1 = (a0 + rows).min(nv);
        let m = (a1 - a0) * nv;
        let (g, v) = (&mut g[..o2 * m], &mut v[..o2 * m]);
        driver_panel(b_ov.view(), (a0, a1), g, v)?;
        let out = if rows < nv {
            &mut part[..o2 * m]
        } else {
            t.as_slice_mut().expect("fresh")
        };
        match &hh {
            Some(h) => {
                rotate("qp,qr->pr", &h.u, v, g)?;
                divide(g, m, |k| h.lambda[k], (a0, ev));
                rotate("pq,qr->pr", &h.u, g, out)?;
            }
            None => {
                out.copy_from_slice(v);
                divide(out, m, |ij| eo[ij / no] + eo[ij % no], (a0, ev));
            }
        }
        e += pair_energy(v, out, no);
        if rows < nv {
            t.as_slice_mut()
                .expect("fresh")
                .par_chunks_mut(nv * nv)
                .zip(part.par_chunks(m))
                .for_each(|(slab, x)| slab[a0 * nv..a1 * nv].copy_from_slice(x));
        }
    }
    Ok((e, t))
}

/// `v[i,j,a,b] = (ia|jb)` for the virtuals `a` of one panel, through the GEMM
/// image `g[i,a,j,b]`.
fn driver_panel(
    b_ov: ArrayView3<'_, f64>,
    (a0, a1): (usize, usize),
    g: &mut [f64],
    v: &mut [f64],
) -> Result<(), FerricError> {
    let (_, no, nv) = b_ov.dim();
    let na = a1 - a0;
    let dims = IxDyn(&[no, na, no, nv]);
    einsum_dyn_into(
        "Pia,Pjb->iajb",
        b_ov.slice(s![.., .., a0..a1]).into_dyn(),
        b_ov.into_dyn(),
        ArrayViewMutD::from_shape(dims, g).map_err(shape_error)?,
        1.0,
        0.0,
    )
    .map_err(gemm_error)?;
    let g = &*g;
    v.par_chunks_mut(na * nv).enumerate().for_each(|(ij, out)| {
        let (i, j) = (ij / no, ij % no);
        for (a, row) in out.chunks_exact_mut(nv).enumerate() {
            let from = ((i * na + a) * no + j) * nv;
            row.copy_from_slice(&g[from..from + nv]);
        }
    });
    Ok(())
}

/// `y = Uᵀ x` or `U x` (`spec`) on `(o², columns)`.
fn rotate(spec: &str, u: &Array2<f64>, x: &[f64], y: &mut [f64]) -> Result<(), FerricError> {
    let dims = [u.nrows(), x.len() / u.nrows()];
    einsum_dyn_into(
        spec,
        u.view().into_dyn(),
        ArrayViewD::from_shape(IxDyn(&dims), x).map_err(shape_error)?,
        ArrayViewMutD::from_shape(IxDyn(&dims), y).map_err(shape_error)?,
        1.0,
        0.0,
    )
    .map_err(gemm_error)
}

/// `x[k,(a,b)] /= level(k) − ε_a − ε_b` over rows of `m` = (panel virtuals)·v.
fn divide(x: &mut [f64], m: usize, level: impl Fn(usize) -> f64 + Sync, (a0, ev): (usize, &[f64])) {
    x.par_chunks_mut(m).enumerate().for_each(|(k, slab)| {
        for (a, row) in slab.chunks_exact_mut(ev.len()).enumerate() {
            let left = level(k) - ev[a0 + a];
            for (y, eb) in row.iter_mut().zip(ev) {
                *y /= left - eb;
            }
        }
    });
}

/// `Σ_ij Σ_x v_ij[x] (2 t_ij[x] − t_ji[x])` over the `(a,b)` columns `x` of a
/// `[(i,j), x]` array: the closed-shell doubles energy, with `T_ij^ba` read as
/// `T_ji^ab`, its equal by the pair symmetry of `T`. Summed per pair in
/// parallel and over pairs in order, the same bits at any thread count.
pub(crate) fn pair_energy(v: &[f64], t: &[f64], no: usize) -> f64 {
    let m = v.len() / (no * no).max(1);
    if m == 0 {
        return 0.0;
    }
    let per_pair: Vec<f64> = v
        .par_chunks(m)
        .enumerate()
        .map(|(ij, vp)| {
            let ji = (ij % no) * no + ij / no;
            let (tp, tq) = (&t[ij * m..(ij + 1) * m], &t[ji * m..(ji + 1) * m]);
            vp.iter()
                .zip(tp.iter().zip(tq))
                .map(|(v, (t, x))| v * (2.0 * t - x))
                .sum()
        })
        .collect();
    per_pair.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO: usize = 3;
    const NV: usize = 7;
    const NAUX: usize = 11;
    const EO: [f64; NO] = [-1.9, -0.8, -0.55];
    const EV: [f64; NV] = [0.12, 0.3, 0.31, 0.8, 1.1, 1.7, 2.4];

    /// Deterministic values in (−0.1, 0.1).
    fn block(n: usize, m: usize, seed: usize) -> ArrayD<f64> {
        ArrayD::from_shape_fn(IxDyn(&[NAUX, n, m]), |ix| {
            let x = ((ix[0] * 131 + ix[1] * 17 + ix[2] * 7 + seed) as f64 * 12.9898).sin() * 437.5;
            0.2 * (x - x.floor()) - 0.1
        })
    }

    fn b_oo() -> ArrayD<f64> {
        let b = block(NO, NO, 5);
        ArrayD::from_shape_fn(IxDyn(&[NAUX, NO, NO]), |ix| {
            0.5 * (b[[ix[0], ix[1], ix[2]]] + b[[ix[0], ix[2], ix[1]]])
        })
    }

    /// The amplitudes satisfy `V + W T − D T = 0`, element by element with
    /// plain loops, at one panel and at heights that leave a ragged last one,
    /// and the energy is `Σ V (2 T_ij^ab − T_ij^ba)`.
    #[test]
    fn the_direct_solution_solves_the_amplitude_equation_at_any_panel_height() {
        let (bov, boo) = (block(NO, NV, 1), b_oo());
        let eri = |x: &ArrayD<f64>, y: &ArrayD<f64>, p: [usize; 4]| -> f64 {
            (0..NAUX)
                .map(|q| x[[q, p[0], p[1]]] * y[[q, p[2], p[3]]])
                .sum()
        };
        for hh in [true, false] {
            let mut whole = None;
            for rows in [NV, 3, 1] {
                let arg = hh.then(|| boo.clone());
                let (e, t) = solve(bov.clone(), arg, (&EO, &EV), rows).unwrap();
                let (mut worst, mut e_ref, mut ladder) = (0.0f64, 0.0, 0.0f64);
                for ((i, j, a, b), &x) in t.indexed_iter() {
                    let v = eri(&bov, &bov, [i, a, j, b]);
                    let mut w = 0.0;
                    if hh {
                        for k in 0..NO {
                            for l in 0..NO {
                                w += eri(&boo, &boo, [i, k, j, l]) * t[[k, l, a, b]];
                            }
                        }
                    }
                    worst = worst.max((v + w - (EO[i] + EO[j] - EV[a] - EV[b]) * x).abs());
                    ladder = ladder.max(w.abs());
                    e_ref += v * (2.0 * x - t[[i, j, b, a]]);
                }
                assert!(worst < 1e-14, "hh={hh} rows={rows}: residual {worst:.2e}");
                assert_eq!(hh, ladder > 1e-5, "the ladder must matter: {ladder:.2e}");
                assert!((e - e_ref).abs() < 1e-15 && e < -1e-4, "{e} vs {e_ref}");
                let (e1, t1) = whole.get_or_insert((e, t.clone()));
                assert!((e - *e1).abs() < 1e-15, "rows={rows}: {e} vs {e1}");
                assert!((&t - &*t1).iter().all(|d| d.abs() < 1e-15));
            }
        }
    }

    #[test]
    fn a_closed_gap_is_refused() {
        let eo = [-1.0, -0.5, 0.2];
        for boo in [None, Some(b_oo())] {
            let err = solve(block(NO, NV, 1), boo, (&eo, &EV), NV).unwrap_err();
            assert!(err.to_string().contains("no gap"), "{err}");
        }
    }

    /// 30 occupied and 900 virtual orbitals run in 8 GB: the 5.8 GB result
    /// beside `B_ov` and narrow panels, the AO tensor out of memory.
    #[test]
    fn thirty_occupied_nine_hundred_virtuals_fit_8_gb() {
        let shape = LinLccdShape {
            no: 30,
            nv: 900,
            nbas: 930,
            naux: 3000,
            diis_subspace: 6,
        };
        let budget = 8_000_000_000;
        let (mut plan, rows) = memory_plan(shape, LadderVariant::Hh, budget);
        assert!((32..900).contains(&rows), "{rows}");
        assert!(plan.check().is_err(), "a 20 GB AO tensor in memory");
        // One recomputed row of the AO tensor.
        ao_setup(shape, LadderVariant::Hh, rows).reserve(&mut plan, 930 * 930);
        plan.check().unwrap();
        // Everything in memory: T and two buffers of its size.
        let (ample, rows) = memory_plan(shape, LadderVariant::Hh, usize::MAX);
        assert_eq!(rows, 900);
        let oovv = 900 * 900 * 900 * 8;
        assert!(ample.peak_bytes() >= 3 * oovv && ample.peak_bytes() < 5 * oovv);
    }
}
