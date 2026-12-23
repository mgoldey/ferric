//! Local RI-K on the pair-major tensor: the occupied factor replaced by the
//! pivoted Cholesky factor of the density (CDD), whose columns are local, so
//! the half-transform and the reduction touch only the AO functions near each
//! group of Cholesky vectors.
//!
//! **Off unless asked for.** `[scf] ri_k_local = <tol>` (or
//! `FERRIC_RI_K_LOCAL=<tol>` where no config reaches the set-up) turns the
//! route on with an error tolerance `tol` in Hartree. Unset, K is the dense
//! route's, bit for bit.
//!
//! The fit is unchanged. With `D = C Cᵀ = L Lᵀ` (`L` the pivoted Cholesky
//! factor of `C Cᵀ`), `K = Σ_P B_P D B_P = Σ_P (B_P L)(B_P L)ᵀ` exactly. The
//! two approximations are the truncation of small elements of `L` and the
//! dropping of half-transformed columns whose norm bound is small; both are
//! set from `tol`, and every build checks a rigorous bound against it.
//!
//! # The error bound
//!
//! For a group `g` of vectors write `T_μ = Σ_ν B_μν L_νg` (the exact
//! half-transformed column, `w × |g|`) and `T̃_μ` the one built (truncated
//! factor; zero for a dropped column). With Frobenius norms,
//! `‖T_μ‖ ≤ e_μ = Σ_ν ‖B_μν‖ ‖L_νg‖` and `‖T_μ − T̃_μ‖ ≤ r_μ`, where
//! `r_μ = Σ_ν ‖B_μν‖ ‖(L − L̃)_νg‖` for a kept column and `r_μ = e_μ` for a
//! dropped one. Then `|K_μν − K̃_μν| ≤ r_μ e_ν + e_μ r_ν + r_μ r_ν`, and with
//! `P = C Cᵀ`
//!
//! ```text
//!   |tr(P K) − tr(P K̃)| ≤ Σ_g ( 2 rᵀ|P| e + rᵀ|P| r )  =: β.
//! ```
//!
//! The pivoted Cholesky factor stops when the remaining diagonal falls below
//! `CHOL_TOL` of the largest, so `L Lᵀ` can miss a positive semidefinite
//! residual `R = C Cᵀ − L Lᵀ`; its part of `tr(P K)` is at most
//! `tr(R) λ_max(P) Σ_P ‖B_P‖²_F` and is added to `β`. It vanishes to
//! rounding when the factor reaches the rank of `C`, as it does for an
//! orbital factor.
//!
//! The exchange energy is `−α tr(P K)` for a closed shell (`P` the
//! occupied-orbital product, `D = 2P`) and `−(α/2) Σ_σ tr(P_σ K_σ)` for an
//! open one, so with `α ≤ 1` each build's exchange-energy error is at most
//! `β`. The route takes `(τ, σ)` = (factor cut, column screen) from a
//! schedule, loosest first, and keeps the first pair whose `β ≤ tol`; when
//! none does, or the result is not cheaper than the dense route, K is the
//! dense route's. The bound is rigorous for the K it builds (up to rounding);
//! it says nothing about the RI fit itself, which is the dense route's. The
//! SCF energy moves by the same amount to first order (the error enters
//! through the functional at its stationary density).
//!
//! # Where the locality comes from
//!
//! The Cholesky vectors of a density are as local as the density itself
//! (Zienau, Clin, Doser & Ochsenfeld, JCP 130, 204112 (2009); used for RI
//! in RI-CDD-MP2, Maurer, Clin & Ochsenfeld, JCP 140, 224112 (2014)). The
//! same factor drives the LK exchange of Aquilante, Pedersen & Lindh, JCP
//! 126, 194106 (2007), with per-element bounds of the same kind; the
//! site's SCF page lists the related local fitting work. Vector `i`
//! has support `S_i` near its pivot. `T^P_{μi}` is then non-zero only for `μ`
//! with a Schwarz partner in `S_i`, and `K = Σ_g T_gᵀ T_g` over groups `g`
//! of vectors, each a DSYRK over the group's columns. On a chain the columns
//! per group stop growing once the chain is longer than the density's decay
//! length, so the reduction grows ~N² (the aux index stays global: the
//! Coulomb-metric dressing is not local in `P`). In a compact cluster of up
//! to ~150 atoms the supports are most of the molecule and the cost gate
//! keeps the dense path.
//!
//! # Not covered
//!
//! The f32 and device tiers and the density path keep their (aux-major,
//! dense) routes. A range-separated hybrid takes this route on one rank, with
//! one pair-major tensor for `erfc` and one for `erf`
//! (`DfK::try_pair_major_attenuated`) and `tol` shared between them
//! ([`RshKRequest::local_share`](crate::fock_assembly::RshKRequest::local_share)).
//! On several MPI ranks each rank plans
//! from its own aux band against `tol · w / naux` (its share of the rows), so
//! the ranks' bounds sum to at most `tol`.
//!
//! # Determinism
//!
//! The pivot order (largest remaining diagonal, ties to the lowest index),
//! the groups, the supports and every BLAS shape depend on the input only;
//! the groups' partials are folded in group order. K is bit-identical across
//! rayon thread counts at one BLAS thread.

use super::{PairMajor, K_REDUCE_ROWS};
use ferric_core::blas_ffi::{dgemm_, dsyrk_};
use ferric_core::config::{ThreadOverride, ThreadOverrideGuard};
use ferric_core::FerricError;
use ndarray::Array2;
use rayon::prelude::*;

/// Cholesky vectors per group: the DSYRK's inner width is `w · GROUP`.
pub const GROUP: usize = 16;

/// `(τ, σ)` pairs tried, loosest first: `τ` the factor cut relative to
/// `max|L|`, `σ` the column screen relative to the largest column bound.
/// The first pair whose bound `β` is within `tol` (the band's share of it)
/// is kept.
const SCHEDULE: [(f64, f64); 5] = [
    (1e-5, 1e-3),
    (1e-6, 1e-4),
    (1e-7, 1e-5),
    (1e-8, 1e-6),
    (1e-9, 1e-7),
];

/// Relative stopping tolerance of the pivoted Cholesky: the remaining
/// diagonal of `C Cᵀ` below `CHOL_TOL · max diag` ends the factor.
const CHOL_TOL: f64 = 1e-14;

/// Bytes one group's half-transform buffer may take; its aux rows are
/// processed in blocks that fit. Fixed, never derived from the thread count:
/// the blocks set the order of K's sums, so K stays bit-identical across
/// thread counts. Each group runs serially on one rayon worker, so the live
/// scratch is at most this per worker (charged to the pool); the dense path
/// holds one fixed 256 MiB buffer (`super::HALF_TRANSFORM_BYTES`).
const GROUP_T_BYTES: usize = 64 * 1024 * 1024;

/// The local route takes over only when its flop estimate is below this
/// fraction of the dense path's.
const GATE_FRACTION: f64 = 0.6;

/// Largest tolerance accepted, in Hartree.
pub const MAX_TOL: f64 = 1e-2;

/// Parse and check a tolerance: a finite number in `(0, MAX_TOL]` Hartree.
pub fn check_tol(tol: f64) -> Result<f64, String> {
    if tol.is_finite() && tol > 0.0 && tol <= MAX_TOL {
        Ok(tol)
    } else {
        Err(format!(
            "ri_k_local must be a tolerance in Hartree in (0, {MAX_TOL:e}], got {tol}"
        ))
    }
}

static RI_K_LOCAL: ferric_core::config::ConfigVar<LocalTol> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_RI_K_LOCAL",
    default: LocalTol(None),
    parse: |s| match s.trim().to_ascii_lowercase().as_str() {
        "off" | "" => Ok(LocalTol(None)),
        t => t
            .parse::<f64>()
            .map_err(|e| {
                format!("invalid value {s:?}: {e} (expected a tolerance in Hartree or \"off\")")
            })
            .and_then(check_tol)
            .map(|t| LocalTol(Some(t))),
    },
    validate: ferric_core::config::accept_any,
};

/// The local route's tolerance, `None` when the route is off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalTol(pub Option<f64>);

impl std::fmt::Display for LocalTol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(t) => write!(f, "{t:e}"),
            None => f.write_str("off"),
        }
    }
}

thread_local! {
    static TOL_CELL: std::cell::Cell<Option<LocalTol>> = const { std::cell::Cell::new(None) };
    static FORCE_CELL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static EXACT_CELL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
static TOL_OVERRIDE: ThreadOverride<LocalTol> = ThreadOverride::new(&TOL_CELL);
static FORCE_OVERRIDE: ThreadOverride<bool> = ThreadOverride::new(&FORCE_CELL);
static EXACT_OVERRIDE: ThreadOverride<bool> = ThreadOverride::new(&EXACT_CELL);

/// Restores the previous [`override_local_tol_for_test`] setting on drop.
#[doc(hidden)]
pub type LocalTolOverrideGuard = ThreadOverrideGuard<LocalTol>;
/// Restores the previous [`override_local_force_for_test`] setting on drop.
#[doc(hidden)]
pub type LocalForceOverrideGuard = ThreadOverrideGuard<bool>;

/// Use `tol` in place of `FERRIC_RI_K_LOCAL` on THIS thread until the guard
/// drops (a config value still wins). Test hook.
#[doc(hidden)]
pub fn override_local_tol_for_test(tol: Option<f64>) -> LocalTolOverrideGuard {
    TOL_OVERRIDE.set(LocalTol(tol))
}

/// Skip the cost gate (not the error bound) on THIS thread until the guard
/// drops. Test hook.
#[doc(hidden)]
pub fn override_local_force_for_test(on: bool) -> LocalForceOverrideGuard {
    FORCE_OVERRIDE.set(on)
}

/// The cost gates are lifted on this thread
/// ([`override_local_force_for_test`]).
pub(crate) fn gate_lifted() -> bool {
    FORCE_OVERRIDE.get() == Some(true)
}

/// The factor's truncation is off on this thread
/// ([`override_local_untruncated_for_test`]).
pub(crate) fn untruncated() -> bool {
    EXACT_OVERRIDE.get() == Some(true)
}

/// Run the local route untruncated (factor cut and column screen zero) on
/// THIS thread until the guard drops: the local K is then the dense K in
/// another summation order. Test hook.
#[doc(hidden)]
pub fn override_local_untruncated_for_test(on: bool) -> LocalForceOverrideGuard {
    EXACT_OVERRIDE.set(on)
}

/// The tolerance a set-up uses: the config's `ri_k_local` when set, else the
/// thread's test override, else `FERRIC_RI_K_LOCAL`, else off.
pub fn resolve_local_tol(config: Option<f64>) -> Result<Option<f64>, FerricError> {
    if let Some(t) = config {
        return check_tol(t)
            .map(Some)
            .map_err(|e| FerricError::General(format!("[scf] {e}")));
    }
    if let Some(t) = TOL_OVERRIDE.get() {
        return Ok(t.0);
    }
    RI_K_LOCAL
        .get()
        .map(|r| r.value.0)
        .map_err(|e| FerricError::General(format!("FERRIC_RI_K_LOCAL: {e}")))
}

/// Pivoted Cholesky factor of `C Cᵀ`, built from `C` without forming the
/// `n × n` product: returns `L` (`n × r`, column `k` the `k`-th vector) and
/// the pivots, in pivot order. `L Lᵀ = C Cᵀ` to `CHOL_TOL` of its largest
/// diagonal.
pub fn pivoted_cholesky_of_factor(c: &Array2<f64>) -> (Array2<f64>, Vec<usize>) {
    let (n, m) = c.dim();
    let mut diag: Vec<f64> = (0..n)
        .map(|mu| (0..m).map(|i| c[(mu, i)] * c[(mu, i)]).sum())
        .collect();
    let scale = diag.iter().fold(0.0f64, |a, &v| a.max(v));
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut piv = Vec::with_capacity(m);
    if scale <= 0.0 {
        return (Array2::zeros((n, 0)), piv);
    }
    let tol = CHOL_TOL * scale;
    for _ in 0..m {
        // Largest remaining diagonal; ties to the lowest index.
        let (mut p, mut dp) = (usize::MAX, tol);
        for (mu, &d) in diag.iter().enumerate() {
            if d > dp {
                (p, dp) = (mu, d);
            }
        }
        if p == usize::MAX {
            break;
        }
        let cp: Vec<f64> = (0..m).map(|i| c[(p, i)]).collect();
        let s = 1.0 / dp.sqrt();
        let mut col: Vec<f64> = (0..n)
            .into_par_iter()
            .map(|mu| {
                let mut v = 0.0;
                for (i, &x) in cp.iter().enumerate() {
                    v += c[(mu, i)] * x;
                }
                v
            })
            .collect();
        for prev in &cols {
            let lp = prev[p];
            if lp != 0.0 {
                col.iter_mut()
                    .zip(prev.iter())
                    .for_each(|(v, &l)| *v -= l * lp);
            }
        }
        for v in col.iter_mut() {
            *v *= s;
        }
        // Earlier pivots are exactly zero in exact arithmetic.
        for &q in &piv {
            col[q] = 0.0;
        }
        col[p] = dp.sqrt();
        for (d, &v) in diag.iter_mut().zip(col.iter()) {
            *d -= v * v;
        }
        diag[p] = 0.0;
        for &q in &piv {
            diag[q] = 0.0;
        }
        piv.push(p);
        cols.push(col);
    }
    let r = cols.len();
    let mut l = Array2::<f64>::zeros((n, r));
    for (k, col) in cols.iter().enumerate() {
        for (mu, &v) in col.iter().enumerate() {
            l[(mu, k)] = v;
        }
    }
    (l, piv)
}

/// One group of Cholesky vectors and what its half-transform touches.
struct Group {
    /// The group's vectors (columns of the factor).
    vecs: Vec<usize>,
    /// `A_g`: the kept functions `μ` with a partner in the AO hull `[lo, hi]`
    /// of the group's truncated support, and for each the contiguous range
    /// `[k0, k1)` of its partner list inside the hull.
    cols: Vec<(usize, usize, usize)>,
}

/// Per-group column bounds before the screen: for every `μ`, the screen's
/// estimate `Σ_ν ‖B_μν‖ ‖L̃_νg‖` (truncated factor), `e_μ` (full factor),
/// `d_μ` (the dropped factor elements) and the hull range.
struct GroupBounds {
    vecs: Vec<usize>,
    est: Vec<f64>,
    e: Vec<f64>,
    d: Vec<f64>,
    hull: Vec<(usize, usize)>,
}

/// A local plan: the truncated factor's cut, the groups, the bound `β` and
/// the schedule step taken.
pub(crate) struct LocalPlan {
    l: Array2<f64>,
    cut: f64,
    groups: Vec<Group>,
    bound: f64,
}

/// Aux rows per half-transform block of group `g` over `w` held rows.
fn group_t_rows(g: &Group, w: usize) -> usize {
    (GROUP_T_BYTES / (g.vecs.len() * g.cols.len() * 8).max(1)).clamp(1, w.max(1))
}

/// `y = |P| x`, row by row.
fn abs_matvec(p: &Array2<f64>, x: &[f64]) -> Vec<f64> {
    (0..p.nrows())
        .into_par_iter()
        .map(|i| p.row(i).iter().zip(x).map(|(a, b)| a.abs() * b).sum())
        .collect()
}

impl PairMajor {
    fn column_norms(&self) -> &[f64] {
        self.col_norms.get_or_init(|| {
            let w = self.held();
            self.data
                .par_chunks(w.max(1))
                .map(|col| col.iter().map(|v| v * v).sum::<f64>().sqrt())
                .collect()
        })
    }

    /// The connected component of every AO function in the Schwarz partner
    /// graph, numbered by its lowest function: fragments too far apart to
    /// share a surviving pair are separate components.
    fn partner_components(&self) -> Vec<usize> {
        let n = self.layout.nao;
        let mut parent: Vec<usize> = (0..n).collect();
        fn root(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        for mu in 0..n {
            for &nu in self.layout.partners(mu) {
                let (a, b) = (root(&mut parent, mu), root(&mut parent, nu as usize));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        (0..n).map(|mu| root(&mut parent, mu)).collect()
    }

    /// The groups' column bounds for factor `l` at the factor cut `cut`: the
    /// vectors ordered by the partner component of their pivot AO, then by
    /// pivot AO index, `GROUP` per group, and no group spans two components.
    /// A density over separated fragments is block diagonal, so each vector
    /// lives on one fragment, and the groups, their screen and their error
    /// are then each fragment's own whatever the fragments' orbital counts.
    fn group_bounds(&self, l: &Array2<f64>, piv: &[usize], cut: f64) -> Vec<GroupBounds> {
        let norms = self.column_norms();
        let comp = self.partner_components();
        let mut order: Vec<usize> = (0..piv.len()).collect();
        order.sort_by_key(|&k| (comp[piv[k]], piv[k], k));
        let n = l.nrows();
        let mut chunks: Vec<&[usize]> = Vec::new();
        for run in order.chunk_by(|&a, &b| comp[piv[a]] == comp[piv[b]]) {
            chunks.extend(run.chunks(GROUP));
        }
        chunks
            .into_par_iter()
            .map(|vecs| {
                let (mut lt, mut lf, mut ld) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                for nu in 0..n {
                    let (mut a, mut b) = (0.0f64, 0.0f64);
                    for &k in vecs {
                        let v = l[(nu, k)];
                        if v.abs() >= cut {
                            a += v * v;
                        } else {
                            b += v * v;
                        }
                    }
                    lt[nu] = a.sqrt();
                    ld[nu] = b.sqrt();
                    lf[nu] = (a + b).sqrt();
                }
                let lo = lt.iter().position(|&v| v > 0.0).unwrap_or(n);
                let hi = lt.iter().rposition(|&v| v > 0.0).unwrap_or(0);
                let (mut est, mut e, mut d) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let mut hull = vec![(0usize, 0usize); n];
                for mu in 0..n {
                    let partners = self.layout.partners(mu);
                    let base = self.layout.sig_start[mu];
                    let (mut s, mut f, mut r) = (0.0f64, 0.0f64, 0.0f64);
                    for (k, &nu) in partners.iter().enumerate() {
                        let (nb, nu) = (norms[base + k], nu as usize);
                        s += nb * lt[nu];
                        f += nb * lf[nu];
                        r += nb * ld[nu];
                    }
                    est[mu] = s;
                    e[mu] = f;
                    d[mu] = r;
                    if lo <= hi {
                        let k0 = partners.partition_point(|&nu| (nu as usize) < lo);
                        let k1 = partners.partition_point(|&nu| (nu as usize) <= hi);
                        hull[mu] = (k0, k1);
                    }
                }
                GroupBounds {
                    vecs: vecs.to_vec(),
                    est,
                    e,
                    d,
                    hull,
                }
            })
            .collect()
    }

    /// The groups after the screen `σ` (relative to the largest estimate)
    /// and the bound `β` of the module doc, against `|P|`.
    fn screened(&self, bounds: &[GroupBounds], sigma: f64, p: &Array2<f64>) -> (Vec<Group>, f64) {
        let top = bounds
            .iter()
            .flat_map(|g| g.est.iter().copied())
            .fold(0.0f64, f64::max);
        let keep = sigma * top;
        let parts: Vec<(Group, f64)> = bounds
            .par_iter()
            .map(|g| {
                let n = g.e.len();
                let mut cols = Vec::new();
                let mut r = vec![0.0f64; n];
                for mu in 0..n {
                    let (k0, k1) = g.hull[mu];
                    if k1 > k0 && g.est[mu] > 0.0 && g.est[mu] >= keep {
                        cols.push((mu, k0, k1));
                        r[mu] = g.d[mu];
                    } else {
                        r[mu] = g.e[mu];
                    }
                }
                let pe = abs_matvec(p, &g.e);
                let pr = abs_matvec(p, &r);
                let b: f64 = r
                    .iter()
                    .zip(pe.iter().zip(pr.iter()))
                    .map(|(ri, (a, c))| ri * (2.0 * a + c))
                    .sum();
                (
                    Group {
                        vecs: g.vecs.clone(),
                        cols,
                    },
                    b,
                )
            })
            .collect();
        let bound = parts.iter().map(|x| x.1).sum();
        (parts.into_iter().map(|x| x.0).collect(), bound)
    }

    /// A bound on `tr(P K_R)`, the part of `K` the pivoted Cholesky factor
    /// leaves out when it stops early: `R = C Cᵀ − L Lᵀ` is positive
    /// semidefinite, so `0 ≤ tr(P K_R) = Σ_P tr(P B_P R B_P)
    /// ≤ tr(R) λ_max(P) Σ_P ‖B_P‖²_F`, with `λ_max(P)` bounded by the largest
    /// absolute row sum of `P` and the Frobenius sum taken over both
    /// orderings of every stored pair. Zero (to rounding) when the factor
    /// reaches the rank of `C`.
    fn cholesky_residual_bound(&self, c: &Array2<f64>, l: &Array2<f64>, p: &Array2<f64>) -> f64 {
        let tr_r: f64 = (0..c.nrows())
            .map(|mu| {
                let cc: f64 = c.row(mu).iter().map(|v| v * v).sum();
                let ll: f64 = l.row(mu).iter().map(|v| v * v).sum();
                (cc - ll).max(0.0)
            })
            .sum();
        if tr_r == 0.0 {
            return 0.0;
        }
        let lam = (0..p.nrows())
            .map(|i| p.row(i).iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0f64, f64::max);
        let frob: f64 = self.column_norms().iter().map(|v| v * v).sum();
        tr_r * lam * 2.0 * frob
    }

    /// The local plan for factor `c` at tolerance `tol`: the first schedule
    /// step whose bound is within the band's share of `tol`, or `None` when
    /// none is, or when the plan is not cheaper than the dense route (unless
    /// the test override skips that gate).
    pub(crate) fn local_plan(&self, c: &Array2<f64>, tol: f64) -> Option<LocalPlan> {
        let (n, w) = (self.layout.nao, self.held());
        let nocc = c.ncols();
        if nocc == 0 || n == 0 || w == 0 {
            return None;
        }
        let share = tol * w as f64 / self.naux.max(1) as f64;
        let (l, piv) = pivoted_cholesky_of_factor(c);
        let lmax = l.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let p = c.dot(&c.t());
        let resid = self.cholesky_residual_bound(c, &l, &p);
        if resid > share {
            return None;
        }
        let debug = std::env::var_os("FERRIC_RI_K_LOCAL_DEBUG").is_some();
        let (wf, nf, of) = (w as f64, n as f64, nocc as f64);
        let sig: f64 = (0..n).map(|mu| self.layout.partners(mu).len() as f64).sum();
        let dense = 2.0 * wf * sig * of + wf * of * nf * nf;
        let exact = [(0.0, 0.0)];
        let schedule: &[(f64, f64)] = if EXACT_OVERRIDE.get() == Some(true) {
            &exact
        } else {
            &SCHEDULE
        };
        for &(tau, sigma) in schedule {
            let cut = tau * lmax;
            let bounds = self.group_bounds(&l, &piv, cut);
            let (groups, bound) = self.screened(&bounds, sigma, &p);
            let local: f64 = groups
                .iter()
                .map(|g| {
                    let gf = g.vecs.len() as f64;
                    let a = g.cols.len() as f64;
                    let ht: f64 = g.cols.iter().map(|&(_, k0, k1)| (k1 - k0) as f64).sum();
                    2.0 * wf * ht * gf + wf * gf * a * a
                })
                .sum();
            if debug {
                let amean = groups.iter().map(|g| g.cols.len()).sum::<usize>() as f64
                    / groups.len().max(1) as f64;
                eprintln!(
                    "[ri-k-local] n {n} nocc {nocc} tau {tau:e} sigma {sigma:e} bound {bound:.3e} (share {share:.1e}) mean|A_g| {amean:.0} flops local/dense {:.3}",
                    local / dense
                );
            }
            let bound = bound + resid;
            if bound <= share {
                let forced = FORCE_OVERRIDE.get() == Some(true);
                if !forced && local > GATE_FRACTION * dense {
                    return None;
                }
                return Some(LocalPlan {
                    l,
                    cut,
                    groups,
                    bound,
                });
            }
        }
        None
    }

    /// The bound `β` the local route would hold `K` to for factor `c` at
    /// tolerance `tol`, `None` when it would keep the dense route. Test hook.
    #[doc(hidden)]
    pub fn local_bound_for_test(&self, c: &Array2<f64>, tol: f64) -> Option<f64> {
        self.local_plan(c, tol).map(|p| p.bound)
    }

    /// `K = Σ_P (B_P C)(B_P C)ᵀ` by the local route at tolerance `tol`, or
    /// `None` when `tol` is `None` or the plan keeps the dense route. `k` is
    /// written (overwritten, exactly symmetric) only when `Some` is returned.
    ///
    /// The groups' partials are computed in parallel batches whose partials
    /// together stay within `band_bytes` (the reduction budget the dense path
    /// is held to), at least one group per batch, and folded in group order,
    /// so K does not depend on the batching. Each group runs serially on one
    /// worker with a half-transform buffer of at most [`GROUP_T_BYTES`] (the
    /// running buffers are charged to the pool).
    pub(crate) fn build_k_occ_local(
        &self,
        c: &Array2<f64>,
        k: &mut Array2<f64>,
        band_bytes: usize,
        tol: Option<f64>,
    ) -> Result<Option<f64>, FerricError> {
        let Some(tol) = tol else {
            return Ok(None);
        };
        let Some(LocalPlan {
            l,
            cut,
            groups,
            bound,
        }) = self.local_plan(c, tol)
        else {
            return Ok(None);
        };
        let n = self.layout.nao;
        k.fill(0.0);
        let w = self.held();
        let workers = rayon::current_num_threads().max(1);
        // Soft, as the dense path's half-transform charge is: a refused
        // charge leaves the scratch uncounted rather than failing a build.
        let live: usize = {
            let mut sizes: Vec<usize> = groups
                .iter()
                .map(|g| group_t_rows(g, w) * g.vecs.len() * g.cols.len() * 8)
                .collect();
            sizes.sort_unstable_by(|a, b| b.cmp(a));
            sizes.iter().take(workers).sum()
        };
        let _charge = ferric_core::memory::pool::try_reserve_global(
            "DF pair-major local K half-transformed blocks",
            live,
        );
        let mut g0 = 0usize;
        while g0 < groups.len() {
            let mut g1 = g0 + 1;
            let mut kbytes = groups[g0].cols.len().pow(2) * 8;
            while g1 < groups.len() {
                let kb = groups[g1].cols.len().pow(2) * 8;
                if kbytes + kb > band_bytes {
                    break;
                }
                kbytes += kb;
                g1 += 1;
            }
            let batch = &groups[g0..g1];
            let partials: Vec<Array2<f64>> = batch
                .par_iter()
                .map(|g| self.local_group_k(g, &l, cut))
                .collect::<Result<_, _>>()?;
            for (g, kg) in batch.iter().zip(partials.iter()) {
                for (a, &(mu, _, _)) in g.cols.iter().enumerate() {
                    for (b, &(nu, _, _)) in g.cols.iter().enumerate().take(a + 1) {
                        // DSYRK 'U' on column-major storage: element (b, a),
                        // b ≤ a, at `a·na + b`, which the row-major Array2
                        // reads as (a, b).
                        k[(mu, nu)] += kg[(a, b)];
                    }
                }
            }
            g0 = g1;
        }
        for mu in 0..n {
            for nu in 0..mu {
                k[(nu, mu)] = k[(mu, nu)];
            }
        }
        Ok(Some(bound))
    }

    /// One group's partial `T_gᵀ T_g` over its `A_g` columns (lower triangle
    /// in row-major order; the upper is not written).
    #[allow(clippy::manual_c_str_literals)]
    fn local_group_k(
        &self,
        g: &Group,
        l: &Array2<f64>,
        cut: f64,
    ) -> Result<Array2<f64>, FerricError> {
        let na = g.cols.len();
        let mut kg = Array2::<f64>::zeros((na, na));
        if na == 0 {
            return Ok(kg);
        }
        let (w, ng) = (self.held(), g.vecs.len());
        let rows = group_t_rows(g, w);
        let (one, zero) = (1.0f64, 0.0f64);
        let mut t = vec![0.0f64; rows * ng * na];
        let mut p0 = 0usize;
        while p0 < w {
            let pb = rows.min(w - p0);
            let ld = pb * ng;
            // Serial within the group: a worker holds one group's buffer at a
            // time, so the live scratch is at most one buffer per worker.
            t[..ld * na]
                .chunks_mut(ld)
                .zip(g.cols.iter())
                .for_each(|(tcol, &(mu, k0, k1))| {
                    let partners = &self.layout.partners(mu)[k0..k1];
                    let ns = partners.len();
                    // L[partners, g] column-major (ns × ng), truncated.
                    let mut lsig = vec![0.0f64; ns * ng];
                    for (i, &kv) in g.vecs.iter().enumerate() {
                        for (r, &nu) in partners.iter().enumerate() {
                            let v = l[(nu as usize, kv)];
                            if v.abs() >= cut {
                                lsig[i * ns + r] = v;
                            }
                        }
                    }
                    let (m, nn, kk, lda) = (pb as i32, ng as i32, ns as i32, w as i32);
                    // SAFETY: A is rows [p0, p0 + pb) of columns [k0, k1) of
                    // μ's `w × |sig(μ)|` block (lda = w); B is `ns × ng`; C is
                    // the `pb × ng` column `tcol`.
                    unsafe {
                        dgemm_(
                            b"N\0".as_ptr(),
                            b"N\0".as_ptr(),
                            &m,
                            &nn,
                            &kk,
                            &one,
                            self.block_ptr(mu).add(k0 * w + p0),
                            &lda,
                            lsig.as_ptr(),
                            &kk,
                            &zero,
                            tcol.as_mut_ptr(),
                            &m,
                        );
                    }
                });
            // K_g += Tᵀ T, in fixed row chunks of T (the (P, i) index).
            let mut r0 = 0usize;
            while r0 < ld {
                let kk = K_REDUCE_ROWS.min(ld - r0);
                let (ni, kki, lda) = (na as i32, kk as i32, ld as i32);
                // SAFETY: A is rows [r0, r0 + kk) of the column-major `ld × na`
                // T (lda = ld); the output is `na × na`, accumulated (beta = 1).
                unsafe {
                    dsyrk_(
                        b"U\0".as_ptr(),
                        b"T\0".as_ptr(),
                        &ni,
                        &kki,
                        &one,
                        t.as_ptr().add(r0),
                        &lda,
                        &one,
                        kg.as_mut_ptr(),
                        &ni,
                    );
                }
                r0 += kk;
            }
            p0 += pb;
        }
        Ok(kg)
    }
}
