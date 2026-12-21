//! The `ovvv` integrals of closed-shell CCSD on the tensor store
//! ([`ferric_tensors::store`]): in memory, on scratch disk, or rebuilt from
//! the RI factors panel by panel, read once per iteration.
//!
//! # The panel index
//!
//! The iteration uses `(kd|ac)` in six terms. With `(ac|` symmetric, one of
//! the two virtuals of that pair can be named `a` in every one of them so that
//! `a` is a FREE index:
//!
//! ```text
//!   Lvv, T1      2 (kd|ac) t1_kd - (kc|ad) t1_kd            free a, c
//!   T1           2 (kd|ac) tau_ikcd - (kc|ad) tau_ikcd      free a
//!   Wvoov        (kc|ad) t1_id                              free a, k, c
//!   Wvovo        (kd|ac) t1_id                              free a, k, c
//!   T2           (ib|ac) t1_jc                              free a, i, b
//!   pp ladder    Y_kaij = (kd|ac) tau_ijcd                  free a, k
//! ```
//!
//! So a panel of `a` only splits the rows of each GEMM. No sum crosses a panel
//! edge, one sweep serves every term, and the smallest panel is `no nv^2` per
//! `a` (an occupied panel would be `nv^3` per `k`, and would cut the sums over
//! `k` of the first two terms). The store holds `S[a][k][d][c] = (kd|ac)`,
//! which three of the four GEMMs below read in place; the fourth reads its
//! `(d, c)` blocks transposed.
//!
//! # Four GEMMs instead of ten
//!
//! `X[a,k,c,i] = Sum_d (kc|ad) t1_id` is the Wvoov term, and with `(k, c, i)`
//! renamed `(i, b, j)` it is the T2 term. Its trace over `k = i` is the
//! exchange part of the `Lvv` term, and the trace of the Wvovo tensor is the
//! Coulomb part. The two T1 contractions share their left operand, so they are
//! one GEMM against `2 tau_ikcd - tau_ikdc`; using `tau` rather than `t2` there
//! also covers the `t1 t1` terms of the T1 equation.
//!
//! # Cost of each tier, per iteration
//!
//! The sweep reads `8 no nv^3` bytes from disk, or rebuilds the tensor with
//! `2 naux no nv^3` flops. Reading wins when the disk delivers more than
//! `4 F / naux` bytes per second at a GEMM rate of `F` flop/s, whatever `no`
//! and `nv` are: 0.5 GB/s at 200 Gflop/s and `naux = 1500`.

use ferric_core::memory::plan::{WidthRule, F64_BYTES};
use ferric_core::FerricError;
use ferric_integrals::blas_threads::with_blas_threads;
use ferric_tensors::store::{Panels, Residency, StoreWant};
use ferric_tensors::{combine4, einsum_dyn_into, PermSrc};
use ndarray::linalg::general_mat_mul;
use ndarray::{s, ArrayD, ArrayView2, ArrayViewD, ArrayViewMut2, Axis, IxDyn, Slice};
use rayon::prelude::*;

/// The plan label of the `ovvv` tensor.
pub(crate) const OVVV_LABEL: &str = "ovvv (kd|ac) [a][k][d][c]";

/// Share of the budget the two panels of a stored `ovvv` may take. The sweep's
/// GEMMs are already `width no` rows deep, so a wider panel buys nothing the
/// rest of the solve would not use better.
const OVVV_PANEL_BUDGET_SHARE: usize = 16;

/// Elements of one row (one `a`) of the store.
fn row_elems(no: usize, nv: usize) -> usize {
    no.saturating_mul(nv).saturating_mul(nv)
}

/// The narrowest panel the sweep uses. Two rows rather than one: OpenBLAS
/// finishes odd rows of a GEMM on another path, so an even width keeps the
/// bits those of the unsplit product.
pub(crate) fn min_panel_rows(nv: usize) -> usize {
    nv.clamp(1, 2)
}

/// Rows per panel, from the shape and the budget alone (never the tier).
/// The whole tensor when it fits the share.
pub(crate) fn panel_rows(no: usize, nv: usize, budget_bytes: usize) -> usize {
    let two_rows = row_elems(no, nv).saturating_mul(2 * F64_BYTES);
    let rule = WidthRule {
        min: min_panel_rows(nv),
        max: nv.max(1),
        align: 2,
    };
    let w = rule.width_within(budget_bytes / OVVV_PANEL_BUDGET_SHARE, two_rows);
    // Do not leave a panel of one row behind when `nv` is odd.
    if w + 1 >= nv {
        nv.max(1)
    } else {
        w
    }
}

/// The store request for a method's `decide_all`.
pub(crate) fn want(no: usize, nv: usize, panel_rows: usize) -> StoreWant {
    StoreWant::new(OVVV_LABEL, nv, row_elems(no, nv), panel_rows).recomputable()
}

fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("ovvv store: {e}"))
}

/// The tensor at the decided tier, from `B_ov` `(naux, no nv)` and `B_vv`
/// `(naux, nv^2)`. One GEMM of `no nv` rows per `a`, written in place, so the
/// bits of a row do not depend on the panel it is built in.
pub(crate) fn build<'b>(
    b_ov: ArrayView2<'b, f64>,
    b_vv: ArrayView2<'b, f64>,
    (no, nv): (usize, usize),
    at: &Residency,
) -> Result<Panels<'b>, FerricError> {
    Panels::build(
        nv,
        row_elems(no, nv),
        OVVV_LABEL,
        at,
        move |a0, mut panel: ArrayViewMut2<'_, f64>| {
            for (r, row) in panel.outer_iter_mut().enumerate() {
                let a = a0 + r;
                let out = row
                    .into_shape_with_order((no * nv, nv))
                    .map_err(shape_err)?;
                einsum_dyn_into(
                    "pm,pn->mn",
                    b_ov.view().into_dyn(),
                    b_vv.slice(s![.., a * nv..(a + 1) * nv]).into_dyn(),
                    out.into_dyn(),
                    1.0,
                    0.0,
                )
                .map_err(|e| FerricError::General(format!("ovvv store: {e}")))?;
            }
            Ok(())
        },
    )
}

/// Everything the iteration needs from `ovvv`, from one sweep.
pub(crate) struct OvvvTerms {
    /// `Sum_d (kc|ad) t1_id` at `[a,k,c,i]`.
    pub voov: ArrayD<f64>,
    /// `Sum_d (kd|ac) t1_id` at `[a,k,c,i]`.
    pub vovo: ArrayD<f64>,
    /// `Y_kaij = Sum_cd (kd|ac) tau_ijcd` at `[a,k,j,i]`.
    pub y: ArrayD<f64>,
    /// `Sum_kcd [2 (kd|ac) - (kc|ad)] tau_ikcd` at `[a,i]`.
    pub r1: ArrayD<f64>,
}

impl OvvvTerms {
    /// `Sum_kd [2 (kd|ac) - (kc|ad)] t1_kd` at `[a,c]`: the `k = i` traces of
    /// `vovo` and `voov`.
    pub fn lvv(&self) -> ArrayD<f64> {
        let (nv, no) = (self.voov.shape()[0], self.voov.shape()[1]);
        ArrayD::from_shape_fn(IxDyn(&[nv, nv]), |ix| {
            let (a, c) = (ix[0], ix[1]);
            (0..no)
                .map(|k| 2.0 * self.vovo[[a, k, c, k]] - self.voov[[a, k, c, k]])
                .sum()
        })
    }
}

/// Rows `a0..` of `out` = `spec(left, right)`; the row count is the panel's.
fn rows_into(
    spec: &str,
    a0: usize,
    left: &ArrayViewD<'_, f64>,
    right: &ArrayD<f64>,
    out: &mut ArrayD<f64>,
) -> Result<(), FerricError> {
    let w = left.shape()[0];
    let rows = out.slice_axis_mut(Axis(0), Slice::from(a0..a0 + w));
    einsum_dyn_into(spec, left.view(), right.view(), rows, 1.0, 0.0)
        .map_err(|e| FerricError::General(format!("ovvv sweep {spec}: {e}")))
}

/// One sweep over the store. `t1` is `(no, nv)`; `tau` is `t2 + t1 t1` at
/// `[i,j,a,b]` with `tau_ijcd = tau_jidc`. Both C-contiguous.
///
/// `vovo` is one small GEMM per `(a, k)` in rayon jobs, because its contracted
/// index sits between free ones; gathering the panel into another order would
/// need a second panel. The other three are one GEMM per panel.
pub(crate) fn sweep(
    ovvv: &mut Panels<'_>,
    t1: &ArrayD<f64>,
    tau: &ArrayD<f64>,
) -> Result<OvvvTerms, FerricError> {
    let (no, nv) = (t1.shape()[0], t1.shape()[1]);
    let zeros = |shape: &[usize]| ArrayD::<f64>::zeros(IxDyn(shape));
    let mut out = OvvvTerms {
        voov: zeros(&[nv, no, nv, no]),
        vovo: zeros(&[nv, no, nv, no]),
        y: zeros(&[nv, no, no, no]),
        r1: zeros(&[nv, no]),
    };
    if no * nv == 0 {
        return Ok(out);
    }
    let t1_mat = ArrayView2::from_shape(
        (no, nv),
        t1.as_slice()
            .ok_or_else(|| FerricError::General("ovvv sweep: t1 not contiguous".into()))?,
    )
    .map_err(shape_err)?;
    // u[i,k,d,c] = 2 tau_ikcd - tau_ikdc.
    let u = combine4(&[PermSrc::new(tau, [0, 1, 3, 2]), PermSrc::id(tau)], |v| {
        2.0 * v[0] - v[1]
    });
    let slab = nv * no;
    ovvv.for_each_panel(|a0, panel| {
        let w = panel.nrows();
        let flat = panel
            .as_slice()
            .ok_or_else(|| FerricError::General("ovvv sweep: panel not contiguous".into()))?;
        let s4 = ArrayViewD::from_shape(IxDyn(&[w, no, nv, nv]), flat).map_err(shape_err)?;
        // S[a,k,c,d] = (kc|ad).
        rows_into("akcd,id->akci", a0, &s4, t1, &mut out.voov)?;
        // tau_ijcd = tau_jidc puts the pair (d, c) in the order S has it.
        rows_into("akdc,jidc->akji", a0, &s4, tau, &mut out.y)?;
        rows_into("akdc,ikdc->ai", a0, &s4, &u, &mut out.r1)?;
        let vovo = out.vovo.as_slice_mut().expect("fresh array");
        with_blas_threads(1, || {
            vovo[a0 * no * slab..(a0 + w) * no * slab]
                .par_chunks_mut(slab)
                .zip(flat.par_chunks(nv * nv))
                .try_for_each(|(o, dc)| -> Result<(), FerricError> {
                    let dc = ArrayView2::from_shape((nv, nv), dc).map_err(shape_err)?;
                    let mut o = ArrayViewMut2::from_shape((nv, no), o).map_err(shape_err)?;
                    general_mat_mul(1.0, &dc.t(), &t1_mat.t(), 0.0, &mut o);
                    Ok(())
                })
        })
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_tensors::store::Tier;
    use ndarray::Array2;

    fn filler(seed: u64) -> impl FnMut() -> f64 {
        let mut s = seed;
        move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        }
    }

    struct Case {
        b_ov: Array2<f64>,
        b_vv: Array2<f64>,
        t1: ArrayD<f64>,
        tau: ArrayD<f64>,
        no: usize,
        nv: usize,
    }

    fn case(naux: usize, no: usize, nv: usize) -> Case {
        let mut r = filler(0x9e37_79b9_7f4a_7c15);
        let b_ov = Array2::from_shape_fn((naux, no * nv), |_| r());
        let mut b_vv = Array2::from_shape_fn((naux, nv * nv), |_| r());
        // (ac| = (ca|, as real orbitals give.
        for p in 0..naux {
            for a in 0..nv {
                for c in 0..a {
                    b_vv[[p, a * nv + c]] = b_vv[[p, c * nv + a]];
                }
            }
        }
        let t1 = ArrayD::from_shape_fn(IxDyn(&[no, nv]), |_| r());
        let x = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |_| r());
        let tau = &x + &x.view().permuted_axes(IxDyn(&[1, 0, 3, 2]));
        Case {
            b_ov,
            b_vv,
            t1,
            tau,
            no,
            nv,
        }
    }

    fn run(c: &Case, tier: Tier, panel_rows: usize) -> (OvvvTerms, ArrayD<f64>) {
        let at = Residency { tier, panel_rows };
        let mut p = build(c.b_ov.view(), c.b_vv.view(), (c.no, c.nv), &at).unwrap();
        assert_eq!(p.tier(), tier);
        let t = sweep(&mut p, &c.t1, &c.tau).unwrap();
        let l = t.lvv();
        (t, l)
    }

    /// Every output against its defining sum over explicit integrals.
    #[test]
    fn sweep_matches_the_defining_sums() {
        let c = case(11, 3, 5);
        let (no, nv) = (c.no, c.nv);
        // (kd|ac)
        let g = |k: usize, d: usize, a: usize, e: usize| -> f64 {
            (0..c.b_ov.nrows())
                .map(|p| c.b_ov[[p, k * nv + d]] * c.b_vv[[p, a * nv + e]])
                .sum()
        };
        let (t, lvv) = run(&c, Tier::Memory, 2);
        let near = |got: f64, want: f64, what: &str| {
            assert!((got - want).abs() < 1e-11, "{what}: {got} vs {want}");
        };
        let mut scale = 0.0f64;
        for a in 0..nv {
            for e in 0..nv {
                let mut l = 0.0;
                for k in 0..no {
                    for i in 0..no {
                        let voov: f64 = (0..nv).map(|d| g(k, e, a, d) * c.t1[[i, d]]).sum();
                        let vovo: f64 = (0..nv).map(|d| g(k, d, a, e) * c.t1[[i, d]]).sum();
                        near(t.voov[[a, k, e, i]], voov, "voov");
                        near(t.vovo[[a, k, e, i]], vovo, "vovo");
                        scale = scale.max(voov.abs()).max(vovo.abs());
                    }
                    for d in 0..nv {
                        l += (2.0 * g(k, d, a, e) - g(k, e, a, d)) * c.t1[[k, d]];
                    }
                }
                near(lvv[[a, e]], l, "lvv");
            }
            for i in 0..no {
                let mut r1 = 0.0;
                for k in 0..no {
                    for j in 0..no {
                        let mut y = 0.0;
                        for e in 0..nv {
                            for d in 0..nv {
                                y += g(k, d, a, e) * c.tau[[i, j, e, d]];
                            }
                        }
                        near(t.y[[a, k, j, i]], y, "y");
                    }
                    for e in 0..nv {
                        for d in 0..nv {
                            r1 += (2.0 * g(k, d, a, e) - g(k, e, a, d)) * c.tau[[i, k, e, d]];
                        }
                    }
                }
                near(t.r1[[a, i]], r1, "r1");
            }
        }
        assert!(scale > 1e-3, "vacuous");
    }

    fn all_bits((t, l): &(OvvvTerms, ArrayD<f64>)) -> Vec<u64> {
        [&t.voov, &t.vovo, &t.y, &t.r1, l]
            .iter()
            .flat_map(|x| x.iter().map(|v| v.to_bits()))
            .collect()
    }

    /// One bit pattern on every tier and at 1 and 4 threads, at each width,
    /// ragged last panels included.
    #[test]
    fn sweep_bits_do_not_depend_on_tier_or_threads() {
        let c = case(40, 5, 21);
        for rows in [2, 4, c.nv] {
            let want = all_bits(&run(&c, Tier::Memory, rows));
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                for n in [1, 4] {
                    let got = rayon::ThreadPoolBuilder::new()
                        .num_threads(n)
                        .build()
                        .unwrap()
                        .install(|| all_bits(&run(&c, tier, rows)));
                    assert!(got == want, "{tier:?}, {rows} rows, {n} threads");
                }
            }
        }
    }

    #[test]
    fn panel_rows_follow_the_shape_and_budget() {
        let (no, nv) = (15, 393);
        let row = no * nv * nv * 8;
        assert_eq!(panel_rows(no, nv, usize::MAX), nv);
        assert_eq!(panel_rows(no, nv, 0), 2);
        let w = panel_rows(no, nv, 16 * 2 * row * 11);
        assert_eq!(w, 10, "eleven rows fit the share; the width is even");
        // nv = 393: 392 rows would leave a one-row panel.
        assert_eq!(panel_rows(no, nv, 16 * 2 * row * 392), nv);
        assert_eq!(panel_rows(1, 1, 0), 1);
    }
}
