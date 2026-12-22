//! Local RI-K on the pair-major tensor: the occupied factor replaced by the
//! pivoted Cholesky factor of the density (CDD), whose columns are local, so
//! the half-transform and the reduction touch only the AO functions near each
//! group of Cholesky vectors.
//!
//! The fit is unchanged. With `D = C Cᵀ = L Lᵀ` (`L` the pivoted Cholesky
//! factor of `C Cᵀ`), `K = Σ_P B_P D B_P = Σ_P (B_P L)(B_P L)ᵀ` exactly, so the
//! only new approximation is the truncation of small elements of `L`
//! (`|L_νi| < τ · max|L|`, [`LOCAL_THRESH`]). The density path of the
//! dressed tensor (`crate::df_k`) and the aux-major tensors are untouched.
//!
//! # Where the locality comes from
//!
//! The Cholesky vectors of a density are as local as the density itself
//! (Zienau, Clin, Doser & Ochsenfeld, JCTC 5, 1026 (2009); used for RI in
//! RI-CDD-MP2, Maurer, Clin & Ochsenfeld, JCP 140, 224112 (2014)): vector `i`
//! has support `S_i` near its pivot. `T^P_{μi} = Σ_ν B^P_{μν} L_νi` is then
//! non-zero only for `μ` with a Schwarz partner in `S_i`, and
//! `K = Σ_g T_gᵀ T_g` over groups `g` of vectors, each a DSYRK over the
//! group's `A_g = {μ : sig(μ) ∩ S_g ≠ ∅}` columns: `naux · |g| · |A_g|²`
//! flops per group in place of the dense path's `naux · nocc · n²` in total.
//! On a chain `|A_g|` stops growing once the chain is longer than the
//! density's decay length, so the reduction grows ~N² (the aux index stays
//! global: the Coulomb-metric dressing is not local in `P`). In a compact
//! cluster of up to ~150 atoms the supports are most of the molecule and the
//! cost gate ([`LocalMode::Auto`]) keeps the dense path.
//!
//! # Measured (PBE0 / def2-SVP / def2-universal-jkfit, 4 threads)
//!
//! Water chains (2.85 Å spacing), RI-K seconds per SCF iteration, dense →
//! local: 48 atoms 0.21 → 0.15, 72 atoms 0.88 → 0.38, 96 atoms 2.7 → 0.71,
//! 144 atoms 14.5 → 1.5 (the whole 144-atom run 173 s → 40 s; exact J/K
//! 100 s). Energies against the dense route: 7.9e-11 to 1.2e-9 Ha (RKS), 8e-12
//! Ha (UKS doublet cation, 48 atoms). A 3×3×3 water block (81 atoms): every
//! group reaches the whole molecule, the gate keeps the dense path, and the
//! plan costs ~30 ms per build. Screen sweep at the default `τ`, 48-atom
//! chain error and 144-atom flop fraction: `σ` 1e-6 4.6e-12 / 0.12, 1e-5
//! 4.0e-10 / 0.09, 1e-4 1.6e-8 / 0.07, 1e-3 2.6e-6 / 0.04.
//!
//! # Not covered
//!
//! The pair-major tensor is built for the Coulomb operator only, so
//! range-separated hybrids, the f32 and device tiers and the density path
//! keep their (aux-major, dense) routes. On several MPI ranks each rank plans
//! from its own aux band (the column norms are band-local), so the ranks may
//! take different routes; each band's partial is still within the same
//! thresholds.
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

/// Relative truncation of the Cholesky factor: `|L_νi| < τ · max|L|` is
/// dropped (`FERRIC_RI_K_LOCAL_THRESH`).
pub const LOCAL_THRESH: f64 = 1e-7;

/// Relative screen of the half-transformed columns: a column `μ` of a group
/// whose bound `Σ_ν |B_μν| |L_ν,g|` is below `σ · max` over all groups is
/// dropped (`FERRIC_RI_K_LOCAL_SCREEN`).
pub const LOCAL_SCREEN: f64 = 1e-5;

/// Relative stopping tolerance of the pivoted Cholesky: the remaining
/// diagonal of `C Cᵀ` below `CHOL_TOL · max diag` ends the factor.
const CHOL_TOL: f64 = 1e-14;

/// Bytes the half-transformed blocks of all running groups may take
/// together: the dense path's fixed half-transform size
/// (`super::HALF_TRANSFORM_BYTES`), so the local route's live scratch never
/// exceeds the dense route's. Each group runs serially on one rayon worker
/// and gets an equal share; its aux rows are processed in blocks that fit.
const LIVE_T_BYTES: usize = 256 * 1024 * 1024;

/// The local route takes over only when its flop estimate is below this
/// fraction of the dense path's.
const GATE_FRACTION: f64 = 0.6;

/// Which occupied-path K the pair-major tensor runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalMode {
    /// The dense half-transform and reduction (the route before local K).
    Off,
    /// The local route whenever its flop estimate beats the dense one by the
    /// gate fraction (the default).
    Auto,
    /// The local route always (tests, and timing it where the gate says no).
    On,
}

impl std::fmt::Display for LocalMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        })
    }
}

static RI_K_LOCAL: ferric_core::config::ConfigVar<LocalMode> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_RI_K_LOCAL",
    default: LocalMode::Auto,
    parse: |s| match s.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(LocalMode::Off),
        "auto" => Ok(LocalMode::Auto),
        "on" => Ok(LocalMode::On),
        _ => Err(format!(
            "invalid value {s:?}: expected \"off\", \"auto\" or \"on\" (unset means \"auto\")"
        )),
    },
    validate: ferric_core::config::accept_any,
};

static RI_K_LOCAL_THRESH: ferric_core::config::ConfigVar<f64> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_RI_K_LOCAL_THRESH",
    default: LOCAL_THRESH,
    parse: |s| {
        s.trim()
            .parse::<f64>()
            .map_err(|e| format!("invalid value {s:?}: {e}"))
    },
    validate: |v| {
        if v.is_finite() && *v >= 0.0 && *v < 1.0 {
            Ok(())
        } else {
            Err(format!("must be in [0, 1), got {v}"))
        }
    },
};

static RI_K_LOCAL_SCREEN: ferric_core::config::ConfigVar<f64> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_RI_K_LOCAL_SCREEN",
    default: LOCAL_SCREEN,
    parse: |s| {
        s.trim()
            .parse::<f64>()
            .map_err(|e| format!("invalid value {s:?}: {e}"))
    },
    validate: |v| {
        if v.is_finite() && *v >= 0.0 && *v < 1.0 {
            Ok(())
        } else {
            Err(format!("must be in [0, 1), got {v}"))
        }
    },
};

thread_local! {
    static SCREEN_CELL: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
    static MODE_CELL: std::cell::Cell<Option<LocalMode>> = const { std::cell::Cell::new(None) };
    static THRESH_CELL: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}
static MODE_OVERRIDE: ThreadOverride<LocalMode> = ThreadOverride::new(&MODE_CELL);
static THRESH_OVERRIDE: ThreadOverride<f64> = ThreadOverride::new(&THRESH_CELL);
static SCREEN_OVERRIDE: ThreadOverride<f64> = ThreadOverride::new(&SCREEN_CELL);

/// Use `sigma` in place of `FERRIC_RI_K_LOCAL_SCREEN` on THIS thread until
/// the guard drops. Test hook.
#[doc(hidden)]
pub fn override_local_screen_for_test(sigma: f64) -> LocalThreshOverrideGuard {
    SCREEN_OVERRIDE.set(sigma)
}

/// The column screen (override, else `FERRIC_RI_K_LOCAL_SCREEN`).
pub fn local_screen() -> Result<f64, FerricError> {
    if let Some(t) = SCREEN_OVERRIDE.get() {
        return Ok(t);
    }
    RI_K_LOCAL_SCREEN
        .get()
        .map(|r| r.value)
        .map_err(|e| FerricError::General(format!("FERRIC_RI_K_LOCAL_SCREEN: {e}")))
}

/// Restores the previous [`override_local_k_for_test`] setting on drop.
#[doc(hidden)]
pub type LocalModeOverrideGuard = ThreadOverrideGuard<LocalMode>;
/// Restores the previous [`override_local_thresh_for_test`] setting on drop.
#[doc(hidden)]
pub type LocalThreshOverrideGuard = ThreadOverrideGuard<f64>;

/// Use `mode` in place of `FERRIC_RI_K_LOCAL` on THIS thread until the guard
/// drops. Test hook.
#[doc(hidden)]
pub fn override_local_k_for_test(mode: LocalMode) -> LocalModeOverrideGuard {
    MODE_OVERRIDE.set(mode)
}

/// Use `tau` in place of `FERRIC_RI_K_LOCAL_THRESH` on THIS thread until
/// the guard drops. Test hook.
#[doc(hidden)]
pub fn override_local_thresh_for_test(tau: f64) -> LocalThreshOverrideGuard {
    THRESH_OVERRIDE.set(tau)
}

/// The requested mode (override, else `FERRIC_RI_K_LOCAL`, else auto).
pub fn local_mode() -> Result<LocalMode, FerricError> {
    if let Some(m) = MODE_OVERRIDE.get() {
        return Ok(m);
    }
    RI_K_LOCAL
        .get()
        .map(|r| r.value)
        .map_err(|e| FerricError::General(format!("FERRIC_RI_K_LOCAL: {e}")))
}

/// The truncation threshold (override, else `FERRIC_RI_K_LOCAL_THRESH`).
pub fn local_thresh() -> Result<f64, FerricError> {
    if let Some(t) = THRESH_OVERRIDE.get() {
        return Ok(t);
    }
    RI_K_LOCAL_THRESH
        .get()
        .map(|r| r.value)
        .map_err(|e| FerricError::General(format!("FERRIC_RI_K_LOCAL_THRESH: {e}")))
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

/// Aux rows per half-transform block of group `g` over `w` held rows, with
/// `workers` groups running at once.
fn group_t_rows(g: &Group, w: usize, workers: usize) -> usize {
    let share = LIVE_T_BYTES / workers.max(1);
    (share / (g.vecs.len() * g.cols.len() * 8).max(1)).clamp(1, w.max(1))
}

/// One group of Cholesky vectors and what its half-transform touches.
struct Group {
    /// The group's vectors (columns of the truncated factor).
    vecs: Vec<usize>,
    /// `A_g`: the functions `μ` with a partner in the AO hull `[lo, hi]` of
    /// the group's truncated support, and for each the
    /// contiguous range `[k0, k1)` of its partner list inside the hull.
    cols: Vec<(usize, usize, usize)>,
}

impl PairMajor {
    /// The groups of the truncated factor `l` (vectors ordered by pivot AO
    /// index, `GROUP` per group).
    fn local_groups(&self, l: &Array2<f64>, piv: &[usize], cut: f64, sigma: f64) -> Vec<Group> {
        let norms = self.col_norms.get_or_init(|| {
            let w = self.held();
            self.data
                .par_chunks(w.max(1))
                .map(|col| col.iter().map(|v| v * v).sum::<f64>().sqrt())
                .collect()
        });
        let mut order: Vec<usize> = (0..piv.len()).collect();
        order.sort_by_key(|&k| (piv[k], k));
        let n = l.nrows();
        let mut groups: Vec<(Vec<usize>, Vec<(usize, usize, usize, f64)>)> = order
            .chunks(GROUP)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|vecs| {
                // Per-AO norm of the group's truncated rows.
                let lnorm: Vec<f64> = (0..n)
                    .map(|nu| {
                        vecs.iter()
                            .map(|&k| {
                                let v = l[(nu, k)];
                                if v.abs() >= cut {
                                    v * v
                                } else {
                                    0.0
                                }
                            })
                            .sum::<f64>()
                            .sqrt()
                    })
                    .collect();
                let lo = lnorm.iter().position(|&v| v > 0.0);
                let hi = lnorm.iter().rposition(|&v| v > 0.0);
                let mut cols = Vec::new();
                if let (Some(lo), Some(hi)) = (lo, hi) {
                    for mu in 0..n {
                        let partners = self.layout.partners(mu);
                        let k0 = partners.partition_point(|&nu| (nu as usize) < lo);
                        let k1 = partners.partition_point(|&nu| (nu as usize) <= hi);
                        if k1 > k0 {
                            let base = self.layout.sig_start[mu];
                            let est: f64 = (k0..k1)
                                .map(|k| norms[base + k] * lnorm[partners[k] as usize])
                                .sum();
                            if est > 0.0 {
                                cols.push((mu, k0, k1, est));
                            }
                        }
                    }
                }
                (vecs.to_vec(), cols)
            })
            .collect();
        let top = groups
            .iter()
            .flat_map(|(_, c)| c.iter().map(|x| x.3))
            .fold(0.0f64, f64::max);
        let keep = sigma * top;
        groups
            .drain(..)
            .map(|(vecs, cols)| Group {
                vecs,
                cols: cols
                    .into_iter()
                    .filter(|x| x.3 >= keep)
                    .map(|(mu, k0, k1, _)| (mu, k0, k1))
                    .collect(),
            })
            .collect()
    }

    /// The local route's factor, cut and groups for `c`, or `None` when the
    /// mode is off or, in auto, the cost gate keeps the dense path.
    fn local_plan(
        &self,
        c: &Array2<f64>,
        mode: LocalMode,
        tau: f64,
        sigma: f64,
    ) -> Option<(Array2<f64>, f64, Vec<Group>)> {
        let (n, w) = (self.layout.nao, self.held());
        let nocc = c.ncols();
        if mode == LocalMode::Off || nocc == 0 || n == 0 || w == 0 {
            return None;
        }
        let (l, piv) = pivoted_cholesky_of_factor(c);
        let lmax = l.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let cut = tau * lmax;
        let groups = self.local_groups(&l, &piv, cut, sigma);
        let (wf, nf, of) = (w as f64, n as f64, nocc as f64);
        let sig: f64 = (0..n).map(|mu| self.layout.partners(mu).len() as f64).sum();
        let dense = 2.0 * wf * sig * of + wf * of * nf * nf;
        let local: f64 = groups
            .iter()
            .map(|g| {
                let gf = g.vecs.len() as f64;
                let a = g.cols.len() as f64;
                let ht: f64 = g.cols.iter().map(|&(_, k0, k1)| (k1 - k0) as f64).sum();
                2.0 * wf * ht * gf + wf * gf * a * a
            })
            .sum();
        if std::env::var_os("FERRIC_RI_K_LOCAL_DEBUG").is_some() {
            let amean = groups.iter().map(|g| g.cols.len()).sum::<usize>() as f64
                / groups.len().max(1) as f64;
            eprintln!(
                "[ri-k-local] n {n} nocc {nocc} rank {} groups {} mean|A_g| {amean:.0} flops local/dense {:.3}",
                piv.len(),
                groups.len(),
                local / dense
            );
        }
        if mode == LocalMode::Auto && local > GATE_FRACTION * dense {
            return None;
        }
        Some((l, cut, groups))
    }

    /// Whether [`Self::build_k_occ`] takes the local route for `c` under the
    /// current settings. Test hook.
    #[doc(hidden)]
    pub fn local_route_taken_for_test(&self, c: &Array2<f64>) -> Result<bool, FerricError> {
        Ok(self.local_plan_from_settings(c)?.is_some())
    }

    /// [`Self::local_plan`] under the current settings. The thresholds are
    /// read only when the mode is not off, so a malformed threshold cannot
    /// fail a run that has turned the route off.
    fn local_plan_from_settings(
        &self,
        c: &Array2<f64>,
    ) -> Result<Option<(Array2<f64>, f64, Vec<Group>)>, FerricError> {
        let mode = local_mode()?;
        if mode == LocalMode::Off {
            return Ok(None);
        }
        Ok(self.local_plan(c, mode, local_thresh()?, local_screen()?))
    }

    /// `K = Σ_P (B_P C)(B_P C)ᵀ` by the local route, or `None` when the
    /// mode is off or the cost gate keeps the dense path. `k` is written
    /// (overwritten, exactly symmetric) only when `Some` is returned.
    ///
    /// The groups' partials are computed in parallel batches whose partials
    /// together stay within `band_bytes` (the reduction budget the dense path
    /// is held to), at least one group per batch, and folded in group order,
    /// so K does not depend on the batching. Each group runs serially on one
    /// worker with a half-transform buffer of at most [`LIVE_T_BYTES`] over
    /// the worker count (the running buffers are charged to the pool).
    pub(crate) fn build_k_occ_local(
        &self,
        c: &Array2<f64>,
        k: &mut Array2<f64>,
        band_bytes: usize,
    ) -> Result<Option<()>, FerricError> {
        let Some((l, cut, groups)) = self.local_plan_from_settings(c)? else {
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
                .map(|g| group_t_rows(g, w, workers) * g.vecs.len() * g.cols.len() * 8)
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
                .map(|g| self.local_group_k(g, &l, cut, workers))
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
        Ok(Some(()))
    }

    /// One group's partial `T_gᵀ T_g` over its `A_g` columns (lower triangle
    /// in row-major order; the upper is not written).
    #[allow(clippy::manual_c_str_literals)]
    fn local_group_k(
        &self,
        g: &Group,
        l: &Array2<f64>,
        cut: f64,
        workers: usize,
    ) -> Result<Array2<f64>, FerricError> {
        let na = g.cols.len();
        let mut kg = Array2::<f64>::zeros((na, na));
        if na == 0 {
            return Ok(kg);
        }
        let (w, ng) = (self.held(), g.vecs.len());
        let rows = group_t_rows(g, w, workers);
        let (one, zero) = (1.0f64, 0.0f64);
        let mut t = vec![0.0f64; rows * ng * na];
        let mut p0 = 0usize;
        while p0 < w {
            let pb = rows.min(w - p0);
            let ld = pb * ng;
            // Serial within the group: a worker holds one group's buffer at a
            // time, so the live scratch is bounded by the shares above.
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
