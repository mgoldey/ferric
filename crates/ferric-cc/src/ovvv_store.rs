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
//! So no sum crosses a panel edge, one sweep serves every term, and a panel is
//! `no nv^2` per `a` (an occupied panel would be `nv^3` per `k`, and would cut the sums over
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

use ferric_core::memory::plan::F64_BYTES;
use ferric_core::FerricError;
use ferric_tensors::contract::pair_rows::{self, SweepOperands};
use ferric_tensors::store::{PanelStore, Panels, Residency, StoreWant};
use ferric_tensors::{combine4, PermSrc};
use ndarray::{ArrayD, IxDyn};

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

/// Narrowest panel a halved block gives. Two rows rather than one: OpenBLAS
/// finishes odd rows of a GEMM on another path.
const LEAST_ROWS: usize = 2;

/// Panel heights for a budget that does not hold the share of [`rows_within`],
/// tallest first, of a tensor with extents `na` and `nk` of `(a, k)`: one block
/// of the sweep's GEMMs ([`pair_rows::row_grid`]), then its halves. A half cuts
/// the block ([`block_rows`]), so it can move the last digits.
pub(crate) fn narrow_rows(na: usize, nk: usize) -> impl Iterator<Item = usize> {
    pair_rows::row_grid(na, nk)
        .down_to(LEAST_ROWS)
        .map(|g| g.whole(1))
}

/// Rows of a whole block of the sweep; narrower panels cut it.
pub(crate) fn block_rows(na: usize, nk: usize) -> usize {
    pair_rows::row_grid(na, nk).widest()
}

/// Rows per panel, from the shape and the budget alone (never the tier).
/// The whole tensor when it fits the share.
pub(crate) fn panel_rows(no: usize, nv: usize, budget_bytes: usize) -> usize {
    rows_within((nv, no, nv), budget_bytes)
}

/// [`panel_rows`] for a pair-row tensor `S[a][k][d][c]`, given the extents
/// `(a, k, d)` (`c` has that of `a`): whole blocks of the sweep, at least one,
/// so the width moves no bit. Where one does not fit, [`narrow_rows`].
pub(crate) fn rows_within((na, nk, nd): (usize, usize, usize), budget_bytes: usize) -> usize {
    let per_row = nk.saturating_mul(nd).saturating_mul(na);
    let fit = budget_bytes / OVVV_PANEL_BUDGET_SHARE / per_row.saturating_mul(2 * F64_BYTES).max(1);
    pair_rows::row_grid(na, nk).whole(fit)
}

/// The store request for a method's `decide_all`.
pub(crate) fn want(no: usize, nv: usize, panel_rows: usize) -> StoreWant {
    StoreWant::new(OVVV_LABEL, nv, row_elems(no, nv), panel_rows).recomputable()
}

/// The tensor at the decided tier, from `B_ov` `(naux, no nv)` and `B_vv`
/// `(naux, nv^2)` ([`pair_rows::factor_rows_into`]).
pub(crate) fn build<'b>(
    b_ov: &'b PanelStore,
    b_vv: &'b PanelStore,
    (no, nv): (usize, usize),
    at: &Residency,
) -> Result<Panels<'b>, FerricError> {
    Panels::build(nv, row_elems(no, nv), OVVV_LABEL, at, move |a0, panel| {
        pair_rows::factor_rows_into(b_ov, b_vv, nv, a0, panel)
    })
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

/// One sweep over the store ([`pair_rows::sweep`]). `t1` is `(no, nv)`; `tau`
/// is `t2 + t1 t1` at `[i,j,a,b]` with `tau_ijcd = tau_jidc`. Both
/// C-contiguous.
pub(crate) fn sweep(
    ovvv: &mut Panels<'_>,
    t1: &ArrayD<f64>,
    tau: &ArrayD<f64>,
) -> Result<OvvvTerms, FerricError> {
    contract(ovvv, (t1, t1), (tau, tau))
}

/// [`sweep`] for the terms of linearized CCSD: `voov` and, with `t2` in the
/// place of `tau`, `r1`. The other two have no elements.
pub(crate) fn sweep_linear(
    ovvv: &mut Panels<'_>,
    t1: &ArrayD<f64>,
    t2: &ArrayD<f64>,
) -> Result<OvvvTerms, FerricError> {
    let nv = t1.shape()[1];
    let none = |shape: &[usize]| ArrayD::zeros(IxDyn(shape));
    contract(ovvv, (t1, &none(&[0, nv])), (&none(&[0, 0, nv, nv]), t2))
}

/// `voov` from `last`, `vovo` from `third`, `y` from `pairs` and `r1` from
/// `tau`.
fn contract(
    ovvv: &mut Panels<'_>,
    (last, third): (&ArrayD<f64>, &ArrayD<f64>),
    (pairs, tau): (&ArrayD<f64>, &ArrayD<f64>),
) -> Result<OvvvTerms, FerricError> {
    let (no, nv) = (last.shape()[0], last.shape()[1]);
    // u[i,k,d,c] = 2 tau_ikcd - tau_ikdc.
    let u = combine4(&[PermSrc::new(tau, [0, 1, 3, 2]), PermSrc::id(tau)], |v| {
        2.0 * v[0] - v[1]
    });
    let t = pair_rows::sweep(
        ovvv,
        (no, nv, nv),
        &SweepOperands {
            // S[a,k,c,d] = (kc|ad).
            last,
            third,
            // tau_ijcd = tau_jidc puts the pair (d, c) in the order S has it.
            pairs,
            triples: &u,
        },
    )?;
    Ok(OvvvTerms {
        voov: t.last,
        vovo: t.third,
        y: t.pairs,
        r1: t.triples,
    })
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

    fn aux_store(b: &Array2<f64>) -> PanelStore {
        let (naux, cols) = b.dim();
        let data = b.iter().copied().collect();
        PanelStore::from_vec(naux, cols, naux, "factor", data).unwrap()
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
        let (b_ov, b_vv) = (aux_store(&c.b_ov), aux_store(&c.b_vv));
        let mut p = build(&b_ov, &b_vv, (c.no, c.nv), &at).unwrap();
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

    /// The linear sweep has the bits of the whole one at `tau = t2`.
    #[test]
    fn the_linear_sweep_is_part_of_the_whole_one() {
        let c = case(11, 3, 5);
        let (b_ov, b_vv) = (aux_store(&c.b_ov), aux_store(&c.b_vv));
        let at = Residency {
            tier: Tier::Memory,
            panel_rows: 2,
        };
        let mut p = build(&b_ov, &b_vv, (c.no, c.nv), &at).unwrap();
        let whole = sweep(&mut p, &c.t1, &c.tau).unwrap();
        let part = sweep_linear(&mut p, &c.t1, &c.tau).unwrap();
        assert!(part.voov == whole.voov && part.r1 == whole.r1);
        assert!(part.vovo.is_empty() && part.y.is_empty());
    }

    fn all_bits((t, l): &(OvvvTerms, ArrayD<f64>)) -> Vec<u64> {
        [&t.voov, &t.vovo, &t.y, &t.r1, l]
            .iter()
            .flat_map(|x| x.iter().map(|v| v.to_bits()))
            .collect()
    }

    /// One bit pattern on every tier, at 1 and 4 threads and at every width of
    /// whole blocks, ragged last panels included.
    #[test]
    fn sweep_bits_do_not_depend_on_tier_or_threads() {
        let c = case(20, 40, 21);
        let want = all_bits(&run(&c, Tier::Memory, c.nv));
        assert_eq!(narrow_rows(c.nv, c.no).collect::<Vec<_>>(), [4, 2]);
        for rows in [4, 8, c.nv] {
            on_every_tier(&c, rows, &want);
        }
    }

    fn on_every_tier(c: &Case, rows: usize, want: &[u64]) {
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            for n in [1, 4] {
                let got = rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap()
                    .install(|| all_bits(&run(c, tier, rows)));
                assert!(got == want, "{tier:?}, {rows} rows, {n} threads");
            }
        }
    }

    /// Panels of half a block have one bit pattern of their own on every tier,
    /// and the values of whole blocks to rounding.
    #[test]
    fn halved_blocks_agree_on_every_tier() {
        let c = case(20, 40, 21);
        let whole = run(&c, Tier::Memory, c.nv);
        for rows in narrow_rows(c.nv, c.no).skip(1) {
            assert!(rows < block_rows(c.nv, c.no));
            let half = run(&c, Tier::Memory, rows);
            on_every_tier(&c, rows, &all_bits(&half));
            let (a, b) = (&whole.0.y, &half.0.y);
            let far = |(x, y): (&f64, &f64)| (x - y).abs() > 1e-10;
            assert!(!a.iter().zip(b).any(far), "{rows} rows");
        }
    }

    #[test]
    fn panel_rows_follow_the_shape_and_budget() {
        let (no, nv) = (15, 393);
        let row = no * nv * nv * 8;
        assert_eq!(panel_rows(no, nv, usize::MAX), nv);
        assert_eq!(panel_rows(no, nv, 0), 16);
        let w = panel_rows(no, nv, 16 * 2 * row * 40);
        assert_eq!(w, 32, "forty rows fit the share: two blocks of 16");
        assert_eq!(panel_rows(1, 1, 0), 1);
    }
}
