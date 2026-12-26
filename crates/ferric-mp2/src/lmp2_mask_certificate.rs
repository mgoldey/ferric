//! Hylleraas mask certificate of an amplitude-threshold local MP2 result:
//! a two-sided interval on the error the amplitude mask makes, from
//! quantities available after the masked solve (book chapter 13,
//! §lmp2-mask-certificate; sympy proof `scripts/lmp2_mask_certificate_sympy.py`).
//!
//! # What is bounded
//!
//! The closed-shell Hylleraas functional `E[t] = 2⟨Mt, g⟩ + ⟨Mt, At⟩`
//! (`M = 2 − S`, `S` the a↔b swap within a pair, `A` the Fock
//! superoperator, `g = (ia|jb)`) is minimized over the kept set `P` by the
//! masked solve. With the full residual `r = g + A t_P`,
//!
//! `E_P − E* = ⟨M r, A⁻¹ r⟩ ≥ 0`
//!
//! exactly, where `E*` is the minimum over the WHOLE amplitude space with the
//! SAME `g` and `A`. The certificate bounds this one number. It does not see
//! any approximation inside `g`: on this (in-core, global-metric) path `g` is
//! `B̃ᵀB̃`, the canonical RI integrals, so `E*` is the canonical RI-MP2
//! energy; the integral-direct path's maps and the pair-local fit change `g`
//! and are refused here (`crate::lmp2_amplitude::amplitude_lmp2_with_virtuals`).
//!
//! # Smooth cutoff
//!
//! With the level shift `C ≥ 0` of [`crate::cutoff`] the solve returns the
//! stationary point of `E[t] + ⟨Mt, Ct⟩` and reports that value. `t_P` is
//! still a vector of the whole space, so
//!
//! `E_P − E* = σ + ⟨M r, A⁻¹ r⟩`,  `σ = ⟨M t_P, C t_P⟩ ≥ 0`,
//!
//! with the unshifted residual `r = g + A t_P`, which is `−C t_P` on the
//! shifted elements. `σ` is added to both bounds and to the estimate, and the
//! shifted elements join the line search. Without a shift `σ = 0` and nothing
//! changes.
//!
//! # What the bounds guarantee
//!
//! Every inequality below is proven in exact arithmetic for the stored `t_P`,
//! `B̃` and Fock blocks. The code evaluates them in f64 without a validated
//! rounding bound: the residual, the energy `E_P`, the LAPACK eigenvalues in
//! the node and the Gram difference all carry rounding of the order of the
//! unit roundoff times their magnitude, which the interval does not include.
//! It is therefore a numerical interval, not a machine-verified enclosure, and
//! says nothing about differences at the rounding level (the PCG-converged,
//! nothing-dropped limit). See book §lmp2-mask-certificate-rounding.
//!
//! # The cheap route
//!
//! The residual on the dropped set `Q` is split into a NEAR set
//! `N = {q ∈ Q : |(A t_P)_q| > τ or |(A t_P)_{Sq}| > τ}` (swap-closed) and
//! the FAR rest. `g` is evaluated on `N` only; on the far set only its norm
//! enters, from the RI Gram identity
//! `‖g_far‖² = ‖B̃B̃ᵀ‖_F² − ‖g_P‖² − ‖g_N‖²` (naux × naux). Then
//!
//! - upper: `U = (√U_near + √U_far)²` with `U_near` the one-step
//!   Gauss–Radau bound on `⟨M v, A⁻¹ v⟩`, `v = r` on `P ∪ N` (the PCG
//!   residual on `P` is included, so `U` also covers the solver error), node
//!   `λ_min = 2(ε_LUMO − ε_HOMO)` from the eigenvalues of the localized Fock
//!   blocks (rotation-invariant; the local Fock diagonal is NOT a bound), and
//!   `U_far = (√3‖g_far‖ + ‖h_far‖_M)²/λ_min`;
//! - lower: `L = x²/y`, the energy decrease of an exact line search from
//!   `t_P` along `d = D⁻¹ r_N` (`x = ⟨M d, r_N⟩`, `y = ⟨M d, A d⟩`, `D` the
//!   local Fock diagonal), which is a Hylleraas value and so never below `E*`;
//! - estimate: `x` itself (not a bound).
//!
//! Cost: two streaming passes over the `no² · nv²` amplitude space (no
//! amplitude-sized object beyond the kept and near sets is stored), the
//! integrals on `N`, and one naux × naux Gram. The retained entries and the
//! Gram are charged to the memory pool; the dense nv × nv scratch of each
//! rayon worker is not, as in the ragged PCG
//! ([`crate::ragged::solve_resident_bytes`]).

use std::time::Instant;

use ndarray::{Array2, Axis};
use rayon::prelude::*;

use ferric_core::error::FerricError;
use ferric_core::memory::pool::Reservation;

use crate::lmp2_amplitude::operator_lambda_min_lower_bound;
use crate::ragged::{PairRef, Ragged};
use ferric_mo::ov_store::charge_mo_side;

/// Relative allowance added to the Gram far-set norm against the cancellation
/// of the three sums it is the difference of. A fixed number, not a derived
/// rounding bound.
const GRAM_ROUNDING_REL: f64 = 1e-13;

/// The mask certificate of one local MP2 run. Energies in Hartree; the error
/// is `E_P − E* ≥ 0`, the local correlation energy minus the full-space
/// Hylleraas minimum with the same integrals.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskCertificate {
    /// Point estimate of the mask error, `σ + ⟨M d, r⟩` (NOT a bound).
    pub error_estimate: f64,
    /// Lower bound on the error (`σ` plus the line search, `x²/y`); see the module doc for
    /// what the bounds guarantee in f64.
    pub lower_bound: f64,
    /// Upper bound on the error (`σ + (√U_near + √U_far)²`); it also
    /// covers the PCG residual on the kept set.
    pub upper_bound: f64,
    /// Interval on `E*`: `[e_corr − upper_bound, e_corr − lower_bound]`.
    pub e_corr_interval: [f64; 2],
    /// `e_corr − error_estimate`: the optionally corrected correlation energy.
    pub e_corr_corrected: f64,
    /// Gauss–Radau bound on the kept + near residual's contribution.
    pub near_upper: f64,
    /// Bound on the far residual's contribution.
    pub far_upper: f64,
    /// `σ`, what the level shift of a smooth cutoff adds to the energy, part
    /// of the estimate and of both bounds; 0 for a sharp mask.
    pub shift_energy: f64,
    /// `‖g_far‖²` from the RI Gram identity (rounding allowance included).
    pub g_far_sq: f64,
    /// `‖h_far‖²_M`, `h = A t_P` on the far set.
    pub h_far_m_sq: f64,
    /// The Radau node `2(ε_LUMO − ε_HOMO)` (Ha).
    pub lambda_min: f64,
    /// Near-set threshold τ (= ε).
    pub tau: f64,
    /// Kept amplitudes `|P|`.
    pub n_kept: u64,
    /// Near-set size `|N|`.
    pub n_near: u64,
    /// Far-set size `|Q| − |N|`.
    pub n_far: u64,
    /// Wall seconds of the certificate: the node's eigenvalues, both passes,
    /// the near integrals and the Gram, plus, from the local MP2 driver, the
    /// whitening of B.
    pub t_s: f64,
}

impl MaskCertificate {
    /// Serialized entries, shared by the CLI run-log JSON and the Python
    /// `result.local["mask_certificate"]` dict.
    pub fn fields(&self) -> Vec<(&'static str, crate::lmp2_certificate::CertValue)> {
        use crate::lmp2_certificate::CertValue as V;
        let u = |n: u64| V::Usize(usize::try_from(n).unwrap_or(usize::MAX));
        vec![
            ("bounds", V::Str(SCOPE.to_string())),
            ("error_estimate", V::F64(self.error_estimate)),
            ("lower_bound", V::F64(self.lower_bound)),
            ("upper_bound", V::F64(self.upper_bound)),
            ("e_corr_interval_lo", V::F64(self.e_corr_interval[0])),
            ("e_corr_interval_hi", V::F64(self.e_corr_interval[1])),
            ("e_corr_corrected", V::F64(self.e_corr_corrected)),
            ("near_upper", V::F64(self.near_upper)),
            ("far_upper", V::F64(self.far_upper)),
            ("shift_energy", V::F64(self.shift_energy)),
            ("g_far_sq", V::F64(self.g_far_sq)),
            ("h_far_m_sq", V::F64(self.h_far_m_sq)),
            ("lambda_min", V::F64(self.lambda_min)),
            ("tau", V::F64(self.tau)),
            ("n_kept", u(self.n_kept)),
            ("n_near", u(self.n_near)),
            ("n_far", u(self.n_far)),
            ("t_s", V::F64(self.t_s)),
        ]
    }
}

/// What the certificate bounds, in one sentence, for every printout.
pub const SCOPE: &str = "the amplitude-mask error E_P - E* for the integrals actually solved \
     (in-core global-metric RI: E* is the canonical RI-MP2 energy of the run's operator); it \
     does not see the RI fit error against exact integrals. The inequalities hold in exact \
     arithmetic; f64 rounding in evaluating them is not included";

/// The inputs of [`mask_certificate`].
pub struct MaskCertificateInputs<'a> {
    /// The ragged system of the masked solve (kept set `P`, `g` on `P`).
    pub rg: &'a Ragged,
    /// The masked amplitudes `t_P`, one block per pair of `rg`.
    pub t: &'a [Array2<f64>],
    /// Localized active-occupied Fock block (no × no).
    pub f_oo: &'a Array2<f64>,
    /// Localized virtual Fock block (nv × nv).
    pub f_vv: &'a Array2<f64>,
    /// Whitened RI factor `B̃` (naux × no·nv, column `i·nv + a`), with
    /// `g_iajb = B̃_iaᵀ B̃_jb` everywhere (the integrals `rg` holds on `P`).
    pub btilde: &'a Array2<f64>,
    /// Near-set threshold τ.
    pub tau: f64,
    /// The reported (Hylleraas) correlation energy of the masked solve.
    pub e_corr: f64,
}

/// One retained entry of the near vector `v` (r on `P ∪ N`) of a pair: the
/// global virtual indices, `r`, and the line-search direction `d = r/D`
/// (0 on the unshifted elements of `P`).
#[derive(Clone, Copy)]
struct Entry {
    a: u32,
    b: u32,
    v: f64,
    d: f64,
}

/// Pass-1 sums of one output pair.
#[derive(Default, Clone, Copy)]
struct Sums {
    g_p2: f64,
    g_n2: f64,
    h_far_m2: f64,
    x_n: f64,
    mu0: f64,
    sigma: f64,
    n_kept: u64,
    n_near: u64,
    n_far: u64,
}

impl Sums {
    fn add(mut self, o: Sums) -> Sums {
        self.g_p2 += o.g_p2;
        self.g_n2 += o.g_n2;
        self.h_far_m2 += o.h_far_m2;
        self.x_n += o.x_n;
        self.mu0 += o.mu0;
        self.sigma += o.sigma;
        self.n_kept += o.n_kept;
        self.n_near += o.n_near;
        self.n_far += o.n_far;
        self
    }
}

/// Element class of the dense per-pair buffer.
const FAR: u8 = 0;
const KEPT: u8 = 1;
const NEAR: u8 = 2;
/// Kept with a level shift.
const SHIFTED: u8 = 3;

/// `pair_index[i·no + j]` = the block of (i, j), or `None`. Errors on a
/// duplicated block.
fn pair_index(rg: &Ragged, no: usize) -> Result<Vec<Option<PairRef>>, FerricError> {
    let mut idx = vec![None; no * no];
    for r in rg.ordered() {
        if idx[r.i * no + r.j].replace(r).is_some() {
            return Err(FerricError::General(format!(
                "mask_certificate: pair ({}, {}) carries two blocks",
                r.i, r.j
            )));
        }
    }
    Ok(idx)
}

/// `h_ij = (A t_P)_ij` on the whole nv × nv square of output pair (i, j),
/// accumulated into `h` (zeroed by the caller): the virtual Fock products of
/// block (i, j) and the occupied couplings from blocks (k, j) and (i, k).
/// Same sign convention as [`crate::ragged::matvec_indexed`].
fn full_fock_product(
    inp: &MaskCertificateInputs<'_>,
    idx: &[Option<PairRef>],
    no: usize,
    i: usize,
    j: usize,
    h: &mut Array2<f64>,
) {
    let (rg, t, f_oo, f_vv) = (inp.rg, inp.t, inp.f_oo, inp.f_vv);
    if let Some(r) = idx[i * no + j] {
        let tp = r.of(t);
        // (F T)[c, b] for every c, and (T F)[a, c] for every c
        let x = f_vv.select(Axis(1), r.rows(rg)).dot(&tp);
        for (cb, &b) in r.cols(rg).iter().enumerate() {
            for c in 0..h.nrows() {
                h[(c, b)] += x[(c, cb)];
            }
        }
        let y = tp.dot(&f_vv.select(Axis(0), r.cols(rg)));
        for (ra, &a) in r.rows(rg).iter().enumerate() {
            for c in 0..h.ncols() {
                h[(a, c)] += y[(ra, c)];
            }
        }
    }
    for k in 0..no {
        for (q, f) in [
            (idx[k * no + j], f_oo[(i, k)]),
            (idx[i * no + k], f_oo[(k, j)]),
        ] {
            let Some(q) = q.filter(|_| f != 0.0) else {
                continue;
            };
            let tq = q.of(t);
            for (r, &a) in q.rows(rg).iter().enumerate() {
                for (c, &b) in q.cols(rg).iter().enumerate() {
                    h[(a, b)] -= f * tq[(r, c)];
                }
            }
        }
    }
}

/// Pass 1 over output pair (i, j): classify every element (kept / near /
/// far), evaluate `g` on the near set, and return the pair's near-vector
/// entries with the pool charge that covers them and its sums. The charge is
/// taken once the near set is counted, before the entries are allocated, and
/// is hard: they have no smaller form.
fn pass_one(
    inp: &MaskCertificateInputs<'_>,
    idx: &[Option<PairRef>],
    no: usize,
    nv: usize,
    i: usize,
    j: usize,
) -> Result<(Vec<Entry>, Reservation, Sums), FerricError> {
    let rg = inp.rg;
    let mut h = Array2::<f64>::zeros((nv, nv));
    full_fock_product(inp, idx, no, i, j, &mut h);
    let mut cls = vec![FAR; nv * nv];
    let mut rbuf = Array2::<f64>::zeros((nv, nv));
    let mut s = Sums::default();
    if let Some(own) = idx[i * no + j] {
        let pb = &rg.pairs[own.p];
        let (g_own, t_own) = (own.oriented(&pb.j_blk), own.of(inp.t));
        let nb = pb.db.len();
        for (r, &a) in own.rows(rg).iter().enumerate() {
            for (c, &b) in own.cols(rg).iter().enumerate() {
                // the place in the stored block
                let (sr, sc) = if own.transposed { (c, r) } else { (r, c) };
                if pb.pat[sr * nb + sc] {
                    let g = g_own[(r, c)];
                    cls[a * nv + b] = KEPT;
                    rbuf[(a, b)] = g + h[(a, b)];
                    s.g_p2 += g * g;
                    s.n_kept += 1;
                    let shift = pb.denom.shift_at(sr, sc);
                    if shift > 0.0 {
                        cls[a * nv + b] = SHIFTED;
                        let swapped = t_own[(own.row_at(rg)[b], own.col_at(rg)[a])];
                        let t = t_own[(r, c)];
                        s.sigma += (2.0 * t - swapped) * shift * t;
                    }
                }
            }
        }
    }
    // near set, swap-closed: |h_ab| > τ or |h_ba| > τ
    let mut near: Vec<(usize, usize)> = Vec::new();
    for a in 0..nv {
        for b in 0..nv {
            if cls[a * nv + b] == FAR && (h[(a, b)].abs() > inp.tau || h[(b, a)].abs() > inp.tau) {
                near.push((a, b));
            }
        }
    }
    for &(a, b) in &near {
        cls[a * nv + b] = NEAR;
    }
    if !near.is_empty() {
        let mut rows: Vec<usize> = near.iter().map(|x| x.0).collect();
        rows.sort_unstable();
        rows.dedup();
        let mut cols: Vec<usize> = near.iter().map(|x| x.1).collect();
        cols.sort_unstable();
        cols.dedup();
        let ci: Vec<usize> = rows.iter().map(|&a| i * nv + a).collect();
        let cj: Vec<usize> = cols.iter().map(|&b| j * nv + b).collect();
        let gsub = inp
            .btilde
            .select(Axis(1), &ci)
            .t()
            .dot(&inp.btilde.select(Axis(1), &cj));
        let mut pos_r = vec![usize::MAX; nv];
        for (k, &a) in rows.iter().enumerate() {
            pos_r[a] = k;
        }
        let mut pos_c = vec![usize::MAX; nv];
        for (k, &b) in cols.iter().enumerate() {
            pos_c[b] = k;
        }
        for &(a, b) in &near {
            let g = gsub[(pos_r[a], pos_c[b])];
            rbuf[(a, b)] = g + h[(a, b)];
            s.g_n2 += g * g;
        }
        s.n_near = near.len() as u64;
    }
    let fo = |k: usize| inp.f_oo[(k, k)];
    let fv = |a: usize| inp.f_vv[(a, a)];
    let n_entries = s.n_kept as usize + near.len();
    let charge = charge_mo_side(
        "mask certificate entries of one orbital pair (kept and near amplitudes)",
        n_entries * std::mem::size_of::<Entry>(),
    )?;
    let mut entries = Vec::with_capacity(n_entries);
    for a in 0..nv {
        for b in 0..nv {
            match cls[a * nv + b] {
                FAR => {
                    let hab = h[(a, b)];
                    s.h_far_m2 += (2.0 * hab - h[(b, a)]) * hab;
                    s.n_far += 1;
                }
                c => {
                    let v = rbuf[(a, b)];
                    let mv = 2.0 * v - rbuf[(b, a)];
                    s.mu0 += mv * v;
                    let d = if c != KEPT {
                        let den = fv(a) + fv(b) - fo(i) - fo(j);
                        s.x_n += mv * v / den;
                        v / den
                    } else {
                        0.0
                    };
                    entries.push(Entry {
                        a: a as u32,
                        b: b as u32,
                        v,
                        d,
                    });
                }
            }
        }
    }
    Ok((entries, charge, s))
}

/// Pass-2 sums: `⟨Mv, Av⟩`, `‖Av‖²_M`, `⟨Md, Ad⟩`.
#[derive(Default, Clone, Copy)]
struct Sums2 {
    alpha: f64,
    nu: f64,
    y: f64,
}

/// Pass 2 over output pair (i, j): `A v` and `A d` on the whole square of
/// the pair from the sparse entries of every coupled pair.
fn pass_two(
    f_oo: &Array2<f64>,
    f_vv: &Array2<f64>,
    ent: &[Vec<Entry>],
    no: usize,
    nv: usize,
    i: usize,
    j: usize,
) -> Sums2 {
    let own = &ent[i * no + j];
    let coupled = (0..no).any(|k| !ent[k * no + j].is_empty() || !ent[i * no + k].is_empty());
    if own.is_empty() && !coupled {
        return Sums2::default();
    }
    let mut w1 = Array2::<f64>::zeros((nv, nv));
    let mut w2 = Array2::<f64>::zeros((nv, nv));
    for e in own {
        let (a, b) = (e.a as usize, e.b as usize);
        for c in 0..nv {
            w1[(c, b)] += e.v * f_vv[(a, c)];
            w1[(a, c)] += e.v * f_vv[(b, c)];
        }
        if e.d != 0.0 {
            for c in 0..nv {
                w2[(c, b)] += e.d * f_vv[(a, c)];
                w2[(a, c)] += e.d * f_vv[(b, c)];
            }
        }
    }
    for k in 0..no {
        for (src, f) in [
            (&ent[k * no + j], f_oo[(i, k)]),
            (&ent[i * no + k], f_oo[(k, j)]),
        ] {
            if f == 0.0 {
                continue;
            }
            for e in src {
                let (a, b) = (e.a as usize, e.b as usize);
                w1[(a, b)] -= f * e.v;
                w2[(a, b)] -= f * e.d;
            }
        }
    }
    let mut s = Sums2::default();
    if !own.is_empty() {
        let mut vd = Array2::<f64>::zeros((nv, nv));
        let mut dd = Array2::<f64>::zeros((nv, nv));
        for e in own {
            vd[(e.a as usize, e.b as usize)] = e.v;
            dd[(e.a as usize, e.b as usize)] = e.d;
        }
        for e in own {
            let (a, b) = (e.a as usize, e.b as usize);
            s.alpha += (2.0 * e.v - vd[(b, a)]) * w1[(a, b)];
            s.y += (2.0 * e.d - dd[(b, a)]) * w2[(a, b)];
        }
    }
    for a in 0..nv {
        for b in 0..nv {
            s.nu += (2.0 * w1[(a, b)] - w1[(b, a)]) * w1[(a, b)];
        }
    }
    s
}

/// One-step Gauss–Radau upper bound on `⟨M v, A⁻¹ v⟩` in the M inner
/// product, node `0 < a ≤ λ_min(A)`, from `μ₀ = ⟨Mv, v⟩`, `α' = ⟨Mv, Av⟩` and
/// `ν = ‖Av‖²_M`; never above the zero-step bound `μ₀/a`. `a ≤ λ_min` is the
/// caller's to guarantee; a node that is not positive (or NaN) gives no bound,
/// returned as `+∞`.
///
/// With `s = β²/(α − a) ≥ 0` the bound is `μ₀(a + s)/(a(α + s))`, whose
/// denominator is the Radau determinant `αω − β²` with the leading terms
/// cancelled on paper: as a floating-point subtraction it loses the digits of
/// `a/α`, and the result can fall below the exact value.
pub fn radau_one_step(mu0: f64, alpha_raw: f64, nu: f64, a: f64) -> f64 {
    if mu0 <= 0.0 {
        return 0.0;
    }
    if a.is_nan() || a <= 0.0 {
        return f64::INFINITY;
    }
    let crude = mu0 / a;
    let alpha = alpha_raw / mu0;
    let beta2 = (nu / mu0 - alpha * alpha).max(0.0);
    if alpha - a <= 1e-14 * alpha.abs() {
        return crude;
    }
    let s = beta2 / (alpha - a);
    (mu0 * (a + s) / (a * (alpha + s))).min(crude)
}

/// The mask certificate of a masked solve ([`MaskCertificate`]). The Radau
/// node is computed here from the Fock blocks, so it is `λ_min(A)` and not a
/// caller's guess; a system with no positive gap is an error.
pub fn mask_certificate(inp: &MaskCertificateInputs<'_>) -> Result<MaskCertificate, FerricError> {
    let t0 = Instant::now();
    let (no, nv) = (inp.f_oo.nrows(), inp.f_vv.nrows());
    if inp.btilde.ncols() != no * nv {
        return Err(FerricError::General(format!(
            "mask_certificate: B has {} columns, expected no·nv = {}",
            inp.btilde.ncols(),
            no * nv
        )));
    }
    if inp.rg.share.is_some() {
        return Err(FerricError::General(
            "mask_certificate: the ragged system is split over MPI ranks; the blocks this rank \
             does not own hold no integrals, so the certificate needs the whole system on one rank"
                .into(),
        ));
    }
    let lmin = operator_lambda_min_lower_bound(inp.f_oo, inp.f_vv)?;
    if !(lmin.is_finite() && lmin > 0.0) {
        return Err(FerricError::General(
            "mask_certificate: the Radau node 2(e_LUMO - e_HOMO) of the localized Fock blocks \
             is not positive; the bounds are undefined"
                .into(),
        ));
    }
    let idx = pair_index(inp.rg, no)?;
    let pass1 = (0..no * no)
        .into_par_iter()
        .map(|ij| pass_one(inp, &idx, no, nv, ij / no, ij % no))
        .collect::<Result<Vec<_>, FerricError>>()?;
    let mut s = Sums::default();
    let mut ent: Vec<Vec<Entry>> = Vec::with_capacity(pass1.len());
    // held until the entries are dropped at the end of the function
    let mut _charges: Vec<Reservation> = Vec::with_capacity(pass1.len());
    for (entries, charge, sums) in pass1 {
        s = s.add(sums);
        ent.push(entries);
        _charges.push(charge);
    }
    // Added in pair order, so the bounds do not follow the thread count.
    let s2 = (0..no * no)
        .into_par_iter()
        .map(|ij| pass_two(inp.f_oo, inp.f_vv, &ent, no, nv, ij / no, ij % no))
        .collect::<Vec<_>>()
        .into_iter()
        .fold(Sums2::default(), |a, b| Sums2 {
            alpha: a.alpha + b.alpha,
            nu: a.nu + b.nu,
            y: a.y + b.y,
        });
    let near_upper = radau_one_step(s.mu0, s2.alpha, s2.nu, lmin);
    let (g_far_sq, far_upper) = if s.n_far == 0 {
        (0.0, 0.0)
    } else {
        let naux = inp.btilde.nrows();
        let _gram = charge_mo_side("mask certificate Gram matrix", naux * naux * 8)?;
        let gram = inp.btilde.dot(&inp.btilde.t());
        let g_tot: f64 = gram.iter().map(|x| x * x).sum();
        let g_far_sq = (g_tot - s.g_p2 - s.g_n2).max(0.0) + GRAM_ROUNDING_REL * g_tot;
        let h_far = s.h_far_m2.max(0.0).sqrt();
        let far = (3f64.sqrt() * g_far_sq.sqrt() + h_far).powi(2) / lmin;
        (g_far_sq, far)
    };
    let upper = s.sigma + (near_upper.sqrt() + far_upper.sqrt()).powi(2);
    let lower = s.sigma
        + if s.x_n > 0.0 && s2.y > 0.0 {
            s.x_n * s.x_n / s2.y
        } else {
            0.0
        };
    let estimate = s.sigma + s.x_n;
    Ok(MaskCertificate {
        error_estimate: estimate,
        lower_bound: lower,
        upper_bound: upper,
        e_corr_interval: [inp.e_corr - upper, inp.e_corr - lower],
        e_corr_corrected: inp.e_corr - estimate,
        near_upper,
        far_upper,
        shift_energy: s.sigma,
        g_far_sq,
        h_far_m_sq: s.h_far_m2,
        lambda_min: lmin,
        tau: inp.tau,
        n_kept: s.n_kept,
        n_near: s.n_near,
        n_far: s.n_far,
        t_s: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ragged::PairBlock;

    /// On a diagonal operator the one-step Radau bound is exact for a
    /// two-level vector with its node on the lower eigenvalue, and above the
    /// exact value (never below) for any node under λ_min.
    #[test]
    fn radau_one_step_is_exact_on_two_levels_and_an_upper_bound_below() {
        // A = diag(2, 5), v = (1, 1), M = 1 (plain inner product)
        let (l1, l2) = (2.0f64, 5.0f64);
        let exact = 1.0 / l1 + 1.0 / l2;
        let mu0 = 2.0;
        let alpha = l1 + l2;
        let nu = l1 * l1 + l2 * l2;
        let at_node = radau_one_step(mu0, alpha, nu, l1);
        assert!((at_node - exact).abs() < 1e-14, "{at_node} vs {exact}");
        for a in [0.5, 1.0, 1.9] {
            let u = radau_one_step(mu0, alpha, nu, a);
            assert!(u >= exact && u <= mu0 / a, "node {a}: {u} vs {exact}");
        }
        assert_eq!(radau_one_step(0.0, 0.0, 0.0, 1.0), 0.0);
    }

    /// A node far below the spectrum: the determinant `αω − β²` evaluated as
    /// a subtraction returned HALF the exact form at `a = 2⁻⁵³`, and was
    /// 2e-9 (relative) below it at `a = 1e-6`.
    #[test]
    fn radau_one_step_keeps_its_digits_at_a_small_node() {
        for (l1, l2) in [(2f64.powi(-53), 2.0), (1e-10, 3.0), (1e-6, 50.0)] {
            let exact = 1.0 / l1 + 1.0 / l2;
            let u = radau_one_step(2.0, l1 + l2, l1 * l1 + l2 * l2, l1);
            assert!(
                (u / exact - 1.0).abs() < 1e-14,
                "{l1:e}: {u:e} vs {exact:e}"
            );
        }
    }

    /// No bound exists for a node outside `0 < a`; a finite number there
    /// would read as one.
    #[test]
    fn radau_one_step_gives_no_bound_without_a_positive_node() {
        for a in [0.0, -1.0, f64::NAN] {
            assert_eq!(radau_one_step(2.0, 7.0, 29.0, a), f64::INFINITY, "{a}");
        }
    }

    /// One occupied, one virtual orbital, one kept amplitude: `A = 2·f_vv −
    /// 2·f_oo`, `g = 1`.
    fn one_amplitude(f_oo: f64, f_vv: f64, t: f64) -> Result<MaskCertificate, FerricError> {
        let m = |x: f64| Array2::from_elem((1, 1), x);
        let fvv = std::sync::Arc::new(m(f_vv));
        let rg = Ragged::from_pairs(vec![PairBlock {
            i: 0,
            j: 0,
            da: vec![0],
            db: vec![0],
            pat: vec![true],
            fvv_aa: std::sync::Arc::clone(&fvv),
            fvv_bb: fvv,
            fvv_of_mirror: false,
            j_blk: m(1.0),
            denom: crate::ragged::Denominators {
                shift: Default::default(),
                row: vec![f_vv],
                col: vec![f_vv],
                occ: [f_oo, f_oo],
            },
            pos_da: vec![0],
            pos_db: vec![0],
        }]);
        mask_certificate(&MaskCertificateInputs {
            rg: &rg,
            t: &[m(t)],
            f_oo: &m(f_oo),
            f_vv: &m(f_vv),
            btilde: &m(1.0),
            tau: 0.0,
            e_corr: 2.0 * t + t * (2.0 * (f_vv - f_oo)) * t,
        })
    }

    #[test]
    fn a_system_without_a_gap_is_refused() {
        assert!(one_amplitude(0.0, 1.5, -0.25).is_ok());
        let e = one_amplitude(1.5, 0.0, -0.25).unwrap_err().to_string();
        assert!(e.contains("not positive"), "{e}");
    }

    /// The bounds are not a machine-verified enclosure: with `A = 3` and
    /// `t = −fl(1/3)` the residual rounds to exactly 0, so the interval has
    /// zero width although `E* = −1/3` is not an f64. Every printout and
    /// serialized certificate must therefore say that rounding is not
    /// included, and must not call the interval certified.
    #[test]
    fn a_rounded_residual_gives_a_zero_width_interval_and_the_scope_says_so() {
        let c = one_amplitude(0.0, 1.5, -(1.0f64 / 3.0)).unwrap();
        assert_eq!(c.upper_bound, 0.0);
        assert_eq!(c.e_corr_interval[0], c.e_corr_interval[1]);
        assert!(SCOPE.contains("f64 rounding"), "{SCOPE}");
        for word in ["rigorous", "certified"] {
            assert!(!SCOPE.contains(word), "{SCOPE}");
        }
    }
}
