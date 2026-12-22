//! Many-body-dispersion C6 coefficients (data-product track).
//!
//! Two sources of the per-atom dynamic polarizability α^A(iω):
//!   * [`crate::dispersion::ts_dynamic_polarizability`] — Tkatchenko-Scheffler single-pole London
//!     model (Phase 1).
//!   * `pdep_dynamic_polarizability` — PDEP-RPA imaginary-frequency SMW
//!     (Phase 2, added later).
//!
//! Both feed [`crate::dispersion::casimir_polder_c6`], which contracts α^A(iω):α^B(iω) over the
//! imaginary-frequency quadrature to give isotropic and anisotropic C6^{AB}.

pub mod free_atom_ref;
pub mod mbd;
pub mod mbd_rsscs;
pub mod mbd_scf;

pub use mbd::mbd_dynamic_polarizability;
pub use mbd_rsscs::{
    mbd_rsscs_beta_for_functional, mbd_rsscs_energy, mbd_rsscs_energy_from_params,
    mbd_rsscs_gradient, mbd_rsscs_gradient_from_params, MbdAtomParams, MbdRsscsConfig,
    MbdRsscsGradient, MbdRsscsResult,
};
pub use mbd_scf::{
    live_free_atom_volume, live_free_atom_volume_with, mbd_rsscs_for_density,
    mbd_rsscs_for_restricted_open_densities, mbd_rsscs_for_scf, mbd_rsscs_for_spin_densities,
    FreeAtomVolumeQuadrature, MbdFreeAtomCache, MbdScfResult,
};

use ndarray::Array2;

use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::result::ScfResult;

use crate::config::PdepRpaConfig;
use crate::PdepRpaResult;

/// Per-atom dynamic polarizability on an imaginary-frequency quadrature grid.
#[derive(Debug, Clone)]
pub struct DynamicPolarizability {
    /// Imaginary-frequency nodes ω_k (a.u.).
    pub freqs: Vec<f64>,
    /// Casimir-Polder quadrature weights w_k (a.u.).
    pub weights: Vec<f64>,
    /// `per_atom[a][k]` = 3×3 tensor α^A_{ij}(iω_k), a.u. — for the PDEP
    /// source, the Krishtal–Senet–Van Alsenoy *intrinsic* atomic
    /// polarizability (JCP 125, 034312 (2006)): atom-centred dipole
    /// w_A (r − R_A) on the bra, analytic molecular dipole on the field-side
    /// ket; charge transfer between atoms excluded. Origin-independent; this
    /// is the object for atom-resolved C6 (TS/MBD convention).
    pub per_atom: Vec<Vec<[[f64; 3]; 3]>>,
    /// `molecular[k]` = 3×3 molecular α_{ij}(iω_k), a.u. — the global-origin
    /// total molecular polarizability (origin-independent for the response).
    /// This drives the molecular C6 total (DOSD-comparable); it is NOT the sum
    /// of the intrinsic per-atom tensors: `molecular[k] − Σ_A per_atom[A][k]`
    /// is the charge-transfer remainder
    /// (`properties::charge_transfer_remainder_dynamic`).
    pub molecular: Vec<[[f64; 3]; 3]>,
}

/// C6 result: the fundamental per-atom α(iω) plus derived pair coefficients.
///
/// CONSUMER WARNING (open-work-triage item #9 / S9 spike, 2026-07-17):
/// `c6_iso_pair.sum()` is **not** an approximation of `c6_molecular_iso`, and
/// the gap is not a rounding-level effect — measured water/aug-cc-pVDZ/
/// RPA@PBE, Hirshfeld partition: -19.5% (30.61 vs 38.05 a.u.); the Becke
/// partition gap is pinned by the same regression test. This is expected
/// physics, not a bug: `c6_iso_pair`/`c6_aniso_pair` are built from the
/// intrinsic `per_atom` tensors (see [`DynamicPolarizability::per_atom`]),
/// which by construction exclude the inter-atomic charge transfer that the
/// lab-frame `molecular` response captures. See
/// `crates/ferric-rpa/tests/s9_per_atom_c6_consistency.rs` — both the spike
/// probes and `bounded_divergence_pair_sum_vs_molecular_c6_water` (the
/// regression test asserting the gap is bounded, not a bug that got fixed)
/// — and `docs/dosd-c6-rpa-vs-ts.md`'s "Numerical notes" for the analogous
/// H2 case. If you want the DOSD-comparable molecular total, use
/// `c6_molecular_iso`, not `c6_iso_pair.sum()`.
#[derive(Debug, Clone)]
#[must_use]
pub struct C6Result {
    /// The per-atom and molecular α(iω) on the Casimir–Polder grid from which
    /// the C6 coefficients below were integrated.
    pub per_atom_dynamic: DynamicPolarizability,
    /// Isotropic C6^{AB}, shape (N, N), a.u. Per-atom PAIR tensor — see the
    /// CONSUMER WARNING on [`C6Result`] before summing this to approximate
    /// a molecular total; use `c6_molecular_iso` for that instead.
    pub c6_iso_pair: Array2<f64>,
    /// Anisotropic C6^{AB}_{ij}: `c6_aniso_pair[a][b]` = 3×3 tensor. Same
    /// per-atom-pair caveat as `c6_iso_pair` — see the CONSUMER WARNING on
    /// [`C6Result`].
    pub c6_aniso_pair: Vec<Vec<[[f64; 3]; 3]>>,
    /// Molecular isotropic C6 from the molecular α(iω) (the DOSD-comparable
    /// total), computed independently of the per-atom pair matrix. This is
    /// the correct quantity to compare against DOSD/experimental molecular
    /// C6 — NOT `c6_iso_pair.sum()` (see the CONSUMER WARNING on
    /// [`C6Result`]).
    pub c6_molecular_iso: f64,
}

/// Partition scheme for the per-atom decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DispersionPartition {
    /// Becke fuzzy-cell weights. The `Default` of this enum and the default
    /// for the TS/MBD C6 sources ([`C6Source::default_partition`]).
    #[default]
    Becke,
    /// Hirshfeld (proatom-density) weights. The default for the PDEP C6
    /// source; the dynamic per-atom path is closed-shell only and falls back
    /// to Becke for open-shell references.
    Hirshfeld,
}

impl DispersionPartition {
    /// Parse a `[rpa] c6_partition` string. `None` yields `Ok(None)` so the
    /// caller can apply its source-dependent default (Hirshfeld for PDEP,
    /// Becke for TS). Unknown strings are an error — falling through
    /// to that same default would silently produce a *different* per-atom
    /// decomposition than requested (per-atom α/C6 are partition-dependent by
    /// ~10×, so that changes numbers, not just performance).
    pub fn parse_config_str(s: Option<&str>) -> Result<Option<Self>, String> {
        match s.map(|x| x.trim().to_ascii_lowercase()).as_deref() {
            None => Ok(None),
            Some("becke") => Ok(Some(DispersionPartition::Becke)),
            Some("hirshfeld") => Ok(Some(DispersionPartition::Hirshfeld)),
            Some(other) => Err(format!(
                "unknown c6_partition {other:?}; expected \"becke\" or \"hirshfeld\""
            )),
        }
    }

    /// The canonical config spelling of this partition — the exact inverse of
    /// [`Self::parse_config_str`] (round-trip pinned by
    /// `partition_and_source_labels_round_trip_through_the_strict_parsers`).
    ///
    /// Exists so downstream consumers (notably the NPZ `c6_partition` tag)
    /// label a per-atom decomposition with a string that parses back to the
    /// same variant, instead of each call site hand-rolling a `match` that
    /// can silently drift from the parser.
    pub fn as_config_str(&self) -> &'static str {
        match self {
            DispersionPartition::Becke => "becke",
            DispersionPartition::Hirshfeld => "hirshfeld",
        }
    }
}

/// Source of the dynamic polarizability α(iω) that feeds the Casimir-Polder C6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum C6Source {
    /// Tkatchenko-Scheffler single-pole model scaled by Hirshfeld volume ratios.
    #[default]
    Ts,
    /// True PDEP-RPA dynamic α(iω) evaluated on the RPA quadrature grid.
    Pdep,
    /// Many-body dispersion on top of the TS single-pole α (coupled-dipole).
    /// Modestly improves TS's worst case (soft covalent atoms like Si) but
    /// does not fully repair it — screening a still-imperfect free-atom
    /// polarizability reference can only refine it, not replace it. See
    /// `docs/VALIDATION.md`'s "MBD@TS screening" row for current numbers.
    Mbd,
}

impl C6Source {
    /// Parse a `[rpa] c6_source` string. Unknown values are an error, never a silent
    /// fall-through to the TS branch.
    pub fn parse_config_str(s: Option<&str>) -> Result<Self, String> {
        match s.map(|x| x.trim().to_ascii_lowercase()).as_deref() {
            None | Some("ts") => Ok(C6Source::Ts),
            Some("pdep") => Ok(C6Source::Pdep),
            Some("mbd") => Ok(C6Source::Mbd),
            Some(other) => Err(format!(
                "unknown c6_source {other:?}; expected \"ts\", \"pdep\", or \"mbd\""
            )),
        }
    }

    /// The canonical config spelling of this source — the exact inverse of
    /// [`Self::parse_config_str`] (round-trip pinned by
    /// `partition_and_source_labels_round_trip_through_the_strict_parsers`).
    /// See [`DispersionPartition::as_config_str`] for why this lives here
    /// rather than at each call site.
    pub fn as_config_str(&self) -> &'static str {
        match self {
            C6Source::Ts => "ts",
            C6Source::Pdep => "pdep",
            C6Source::Mbd => "mbd",
        }
    }

    /// The per-atom partition used when `c6_partition` is unset. PDEP needs
    /// Hirshfeld for correct anisotropy (proatom sum rule); TS/MBD default to
    /// Becke, which only shapes `alpha_static` (volumes are always Hirshfeld).
    pub fn default_partition(&self) -> DispersionPartition {
        match self {
            C6Source::Pdep => DispersionPartition::Hirshfeld,
            C6Source::Ts | C6Source::Mbd => DispersionPartition::Becke,
        }
    }
}

/// One row of the (a,b) Casimir-Polder pair reduction: (isotropic C6 row,
/// anisotropic C6 tensor row), both indexed by `b`.
type C6PairRow = (Vec<f64>, Vec<[[f64; 3]; 3]>);

/// Casimir-Polder contraction. SHARED SEAM between TS and PDEP-RPA sources.
///
/// ```text
///   C6^{AB}_{ij} = (3/π) Σ_k w_k α^A_{ij}(iω_k) α^B_{ij}(iω_k)
///   C6^{AB}_iso  = (3/π) Σ_k w_k α^A_iso(iω_k) α^B_iso(iω_k)
/// ```
/// where α_iso(iω_k) = (1/3) Tr α(iω_k).
pub fn casimir_polder_c6(dyn_pol: &DynamicPolarizability) -> C6Result {
    use rayon::prelude::*;
    use std::f64::consts::PI;
    let natoms = dyn_pol.per_atom.len();
    let nfreq = dyn_pol.freqs.len();
    let pref = 3.0 / PI;

    // Precompute per-atom isotropic profiles α_iso^A(iω_k).
    let mut iso: Vec<Vec<f64>> = vec![vec![0.0; nfreq]; natoms];
    for a in 0..natoms {
        for k in 0..nfreq {
            let t = dyn_pol.per_atom[a][k];
            iso[a][k] = (t[0][0] + t[1][1] + t[2][2]) / 3.0;
        }
    }

    // The (a,b) pair reduction is embarrassingly parallel and independent of
    // BLAS (plain scalar contractions over the frequency axis, no GEMM/eigh)
    // — no with_blas_threads guard needed. Each pair writes disjoint output
    // cells, so a flat par_iter over the row index with an order-preserving
    // collect reproduces the serial nested loop exactly.
    let rows: Vec<C6PairRow> = (0..natoms)
        .into_par_iter()
        .map(|a| {
            let mut iso_row = vec![0.0_f64; natoms];
            let mut aniso_row = vec![[[0.0_f64; 3]; 3]; natoms];
            for b in 0..natoms {
                // Isotropic.
                let mut s_iso = 0.0;
                for k in 0..nfreq {
                    s_iso += dyn_pol.weights[k] * iso[a][k] * iso[b][k];
                }
                iso_row[b] = pref * s_iso;

                // Anisotropic, element-wise.
                for i in 0..3 {
                    for j in 0..3 {
                        let mut s = 0.0;
                        for k in 0..nfreq {
                            s += dyn_pol.weights[k]
                                * dyn_pol.per_atom[a][k][i][j]
                                * dyn_pol.per_atom[b][k][i][j];
                        }
                        aniso_row[b][i][j] = pref * s;
                    }
                }
            }
            (iso_row, aniso_row)
        })
        .collect();

    let mut c6_iso_pair = Array2::<f64>::zeros((natoms, natoms));
    let mut c6_aniso_pair: Vec<Vec<[[f64; 3]; 3]>> = vec![vec![[[0.0; 3]; 3]; natoms]; natoms];
    for (a, (iso_row, aniso_row)) in rows.into_iter().enumerate() {
        for b in 0..natoms {
            c6_iso_pair[(a, b)] = iso_row[b];
        }
        c6_aniso_pair[a] = aniso_row;
    }

    // Molecular isotropic C6 from the molecular α(iω) — the DOSD-comparable
    // total, computed from the global-origin molecular response, NOT the
    // intrinsic per-atom pair sum (which omits inter-atomic coupling).
    let c6_molecular_iso = if dyn_pol.molecular.len() == nfreq {
        let mut s = 0.0;
        for k in 0..nfreq {
            let t = dyn_pol.molecular[k];
            let iso_mol = (t[0][0] + t[1][1] + t[2][2]) / 3.0;
            s += dyn_pol.weights[k] * iso_mol * iso_mol;
        }
        pref * s
    } else {
        // Fallback (e.g. molecular not populated): use the intrinsic pair sum.
        c6_iso_pair.sum()
    };

    C6Result {
        per_atom_dynamic: dyn_pol.clone(),
        c6_iso_pair,
        c6_aniso_pair,
        c6_molecular_iso,
    }
}

/// Tkatchenko-Scheffler dynamic per-atom polarizability via a single London
/// pole, with directional shape inherited from the static α^A tensor.
///
/// Inputs:
///   * `z`            — atomic numbers, length N.
///   * `vol_ratio`    — effective-volume ratio v_A / v_free\[Z_A\], length N.
///   * `alpha_static` — static per-atom α^A_{ij} tensors (a.u.), length N.
///   * `freqs`,`weights` — imaginary-frequency quadrature (a.u.).
///
/// For each atom:
/// ```text
///   α_iso_eff = ratio · alpha_free[Z]
///   C6_eff    = ratio² · c6_free[Z]
///   ω_A       = (4/3) C6_eff / α_iso_eff²        (single-pole identity)
///   α_iso(iω) = α_iso_eff / (1 + (ω/ω_A)²)
///   α_{ij}(iω) = α_iso(iω) · (α^static_{ij} / α^static_iso)   (shape)
/// ```
///
/// Only α_iso_eff and ω_A come from the free-atom reference; the static tensor
/// supplies the (unit-trace) directional shape.
///
/// # Errors
///
/// Returns [`FerricError::General`] when any atom's Z lies outside the TS
/// free-atom reference table (Z=1..=54) — see [`mbd::ts_atom_params`]. Heavy
/// atoms are a hard error, not a silent hydrogen-substituted fallback.
pub fn ts_dynamic_polarizability(
    z: &[usize],
    vol_ratio: &[f64],
    alpha_static: &[[[f64; 3]; 3]],
    freqs: &[f64],
    weights: &[f64],
) -> Result<DynamicPolarizability, FerricError> {
    let natoms = z.len();
    let nfreq = freqs.len();
    let mut per_atom: Vec<Vec<[[f64; 3]; 3]>> = vec![vec![[[0.0; 3]; 3]; nfreq]; natoms];

    // Per-atom (α_eff, ω_A) — shared with the MBD path (mbd::ts_atom_params).
    let params = crate::dispersion::mbd::ts_atom_params(z, vol_ratio, alpha_static)?;

    for a in 0..natoms {
        let st = alpha_static[a];
        let st_iso = (st[0][0] + st[1][1] + st[2][2]) / 3.0;

        let (alpha_iso_eff, omega_a) = params[a];

        // Shape factor: static tensor normalized so its iso average is 1.
        let inv_st_iso = if st_iso.abs() > 1e-12 {
            1.0 / st_iso
        } else {
            0.0
        };
        let mut shape = [[0.0_f64; 3]; 3];
        if inv_st_iso != 0.0 {
            for i in 0..3 {
                for j in 0..3 {
                    shape[i][j] = st[i][j] * inv_st_iso;
                }
            }
        } else {
            // Degenerate static tensor → isotropic shape.
            shape[0][0] = 1.0;
            shape[1][1] = 1.0;
            shape[2][2] = 1.0;
        }

        for (k, &w) in freqs.iter().enumerate() {
            let a_iso = alpha_iso_eff / (1.0 + (w / omega_a).powi(2));
            for i in 0..3 {
                for j in 0..3 {
                    per_atom[a][k][i][j] = a_iso * shape[i][j];
                }
            }
        }
    }

    // TS has no inter-atomic charge transfer (atomic London oscillators), so the
    // molecular α is exactly the sum of the per-atom tensors.
    let molecular: Vec<[[f64; 3]; 3]> = (0..nfreq)
        .map(|k| {
            let mut m = [[0.0; 3]; 3];
            for at in &per_atom {
                for i in 0..3 {
                    for j in 0..3 {
                        m[i][j] += at[k][i][j];
                    }
                }
            }
            m
        })
        .collect();

    Ok(DynamicPolarizability {
        freqs: freqs.to_vec(),
        weights: weights.to_vec(),
        per_atom,
        molecular,
    })
}

/// The partition [`pdep_dynamic_polarizability`] actually applies for a
/// `requested` one on a reference of the given `spin`.
///
/// The Hirshfeld dynamic per-atom path exists for a restricted (closed-shell)
/// reference only; an unrestricted or restricted-open-shell reference runs the
/// Becke partition, which has the per-spin branch. Callers that LABEL their
/// per-atom output (the NPZ `c6_partition` tag) must use this, not the
/// requested value.
pub fn effective_dynamic_partition(
    requested: DispersionPartition,
    spin: ferric_scf::result::Spin,
) -> DispersionPartition {
    if requested == DispersionPartition::Hirshfeld
        && !matches!(spin, ferric_scf::result::Spin::Restricted)
    {
        DispersionPartition::Becke
    } else {
        requested
    }
}

/// PDEP-RPA per-atom dynamic polarizability α^A(iω) (Phase 2 source).
///
/// Evaluates the per-atom polarizability tensors at the imaginary-frequency
/// quadrature nodes drawn from `cfg.quadrature` (the same Gauss-Legendre grid
/// the RPA correlation energy uses), so the resulting `weights` are the exact
/// Casimir-Polder weights for [`casimir_polder_c6`].
///
/// Unlike [`ts_dynamic_polarizability`], this is a genuine frequency-dependent
/// response: at ω=0 it reproduces the static per-atom α exactly, and it carries
/// the true RPA frequency dependence rather than a single-pole London model.
///
/// `partition` selects the atomic decomposition. `Hirshfeld` uses the
/// Hirshfeld dynamic per-atom path for a restricted (closed-shell) reference
/// and silently falls back to Becke for an unrestricted/open-shell one, which
/// has a per-spin branch only on the Becke path. The molecular α(iω) is
/// partition-independent.
#[allow(clippy::too_many_arguments)]
pub fn pdep_dynamic_polarizability(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &ferric_core::basis::BasisSet,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    op: Operator,
    cfg: &PdepRpaConfig,
    partition: DispersionPartition,
    proatom: Option<&crate::properties::ProatomProvider>,
) -> Result<DynamicPolarizability, FerricError> {
    let (freqs, weights) = crate::quadrature::build_quadrature(&cfg.quadrature);

    // The Hirshfeld dynamic per-atom path is closed-shell only. For open-shell
    // references fall back to the Becke partition, which has a complete per-spin
    // (U) branch. The molecular total below is partition-independent, so only the
    // per-atom decomposition differs — and per-atom magnitudes are already
    // partition-sensitive (see per-atom-c6-status). CLAUDE.md documents this
    // "Hirshfeld (dynamic falls back to Becke)" behavior; this wires it.
    let per_atom =
        if effective_dynamic_partition(partition, rhf.spin) == DispersionPartition::Hirshfeld {
            crate::properties::pdep_polarizability_hirshfeld_dynamic(
                mol, obs, obs_bs, dfbs, rhf, op, cfg, &freqs, proatom,
            )?
        } else {
            crate::properties::pdep_polarizability_becke_dynamic(
                mol, obs, obs_bs, dfbs, rhf, op, cfg, &freqs,
            )?
        };

    // Molecular (whole-system) α(iω) for the DOSD-comparable molecular C6 total.
    // Partition-independent; computed from the lab-frame molecular dipole. Now
    // supports open-shell via the spin-summed dielectric (per-spin g_σ), so
    // casimir_polder_c6 gets the correct molecular total rather than falling back
    // to the per-atom pair sum.
    let molecular =
        crate::properties::molecular_dynamic_polarizability(mol, obs, dfbs, rhf, op, cfg, &freqs)?;

    Ok(DynamicPolarizability {
        freqs,
        weights,
        per_atom,
        molecular,
    })
}

/// PDEP-truncated per-atom dynamic polarizability (spike/benchmark).
///
/// Replaces the full `naux × naux` SMW solve in `pdep_dynamic_polarizability`
/// with a rank-M projection onto the PDEP eigenbasis from a prior
/// `run_pdep_rpa` call.  M ≪ naux (typically 5-30% of modes survive
/// `trunc_thresh`), so each per-frequency step costs O(M · nov) instead of
/// O(naux² · nov + naux³).
///
/// # Formula
///
/// In the full SMW path at frequency ω:
/// ```text
///   ε̃(ω) = I + B̃ diag(4g(ω)) B̃ᵀ          (naux × naux)
///   w^d   = B̃ g(ω) μ^d                      (naux,)
///   y^d   = ε̃(ω)⁻¹ w^d                      (naux,)   ← O(naux³) solve
///   α_ij  = 4 μⁱ·g·μʲ − 16 wⁱ·yʲ
/// ```
///
/// In the PDEP-truncated path U = `rpa.dressed_eigenvectors` (naux × M, the
/// Davidson/Lanczos eigenvectors of ε̃(0) in the same dressed basis as B̃) and
/// every ω uses the M × M projection:
/// ```text
///   ε̃_M(ω) = I_M + Uᵀ B̃ diag(4g(ω)) B̃ᵀ U
///   w_M^d   = Uᵀ B̃ g(ω) μ^d
///   α_ij    = 4 μⁱ·g·μʲ − 16 w_Mⁱ · ε̃_M(ω)⁻¹ w_Mʲ
/// ```
/// This is exact whenever span(U) ⊇ range(B̃) (e.g. `trunc_thresh = 0`): then
/// w ∈ span(U) and ε̃ is block-diagonal in (span U, its complement). Dropping
/// modes with λ_α(0) ≈ 1 discards only their (small) coupling to w.
///
/// # Arguments
/// * `rpa` — already-computed `PdepRpaResult` (provides `dressed_eigenvectors`
///   and the quadrature grid, which is reused as-is).
/// * `mol`, `obs`, `obs_bs` — molecule + orbital basis (for the Becke grid).
/// * `rhf` — SCF result (for MO coefficients; must match the one used for `rpa`).
/// * `partition` — Becke (default) or Hirshfeld (falls back to Becke).
#[allow(clippy::too_many_arguments)]
pub fn pdep_dynamic_polarizability_truncated(
    rpa: &PdepRpaResult,
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &ferric_core::basis::BasisSet,
    dfbs: &PreparedBasis,
    rhf: &ScfResult,
    op: Operator,
    cfg: &PdepRpaConfig,
    partition: DispersionPartition,
) -> Result<DynamicPolarizability, FerricError> {
    use ferric_dft::grid::{build_atomic_grid, AtomicGridConfig};
    use ferric_mp2::rimp2::RiMp2Config;
    use ferric_scf::result::Spin;

    let _ = partition; // Becke only for now (same as full path)

    if !matches!(rhf.spin, Spin::Restricted) {
        return Err(FerricError::General(
            "pdep_dynamic_polarizability_truncated: closed-shell only".into(),
        ));
    }

    // Re-use the quadrature grid from the prior RPA run.
    let freqs = rpa.quad_freqs.clone();
    let weights = rpa.quad_weights.clone();
    let nfreq = freqs.len();
    let natoms = mol.atoms.len();

    // The projection uses `rpa.dressed_eigenvectors` (U, the raw eigensolver
    // output) against the dressed B̃ rebuilt below from the same operator and
    // aux basis — the same basis the eigensolve ran in, so no metric factor
    // enters. `rpa.eigenpotentials` (physical aux coefficients) is not used.

    // frozen_core = 0: all occupied orbitals respond, matching the full path
    // and every other polarizability path (see pdep_polarizability_becke_dynamic).
    let mp2_cfg = RiMp2Config {
        frozen_core: 0,
        memory_budget_bytes: cfg.memory_budget_bytes,
        ..Default::default()
    };
    let inter = ferric_mp2::rimp2::compute_rpa_intermediates(mol, obs, dfbs, op, rhf, &mp2_cfg)?;
    let b_ov = &inter.b_ov; // shape (naux, nov) — dressed B̃ = F·(Q|ia)
    let nocc = inter.nocc;
    let nvir = inter.nvir;
    let nocc_total = inter.nocc_total;
    let first_occ = inter.first_occ;
    let nov = nocc * nvir;
    let _naux = inter.naux;

    let eps = rhf.eps_r();
    let eps_occ: Vec<f64> = eps[first_occ..first_occ + nocc].to_vec();
    let eps_vir: Vec<f64> = eps[nocc_total..nocc_total + nvir].to_vec();
    let mut e_ia = ndarray::Array1::<f64>::zeros(nov);
    for i in 0..nocc {
        for a in 0..nvir {
            e_ia[i * nvir + a] = eps_vir[a] - eps_occ[i];
        }
    }

    let c = rhf.mos_r();
    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + nocc])
        .to_owned();
    let c_vir = c
        .slice(ndarray::s![.., nocc_total..nocc_total + nvir])
        .to_owned();

    // Becke grid + per-atom atom-centred AO dipoles (identical to full path).
    let grid_cfg = AtomicGridConfig::default();
    let grid = build_atomic_grid(mol, &grid_cfg);
    let points: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
    let wts: Vec<f64> = grid.iter().map(|g| g.weight).collect();
    let home_atom: Vec<usize> = grid.iter().map(|g| g.home_atom).collect();
    let npts = points.len();

    // Pre-flight before the grid work: one plan for the whole driver, as the
    // Becke per-atom drivers have (`properties::becke_points_shape`): the RI
    // intermediates, the bra vectors and grid arrays resident, the grid
    // accumulation as the phase before the loop, and the frequency loop's
    // scratch at a fixed nominal width it then runs at
    // (`map_admitted_frequencies`), so admission does not read the thread
    // count. The loop's `(M, nov)` + `M²` scratch is charged as the full-rank
    // kernel's `(naux, nov)` + `2·naux²` (`M <= naux`): conservative. The
    // projection `ct_b = Uᵀ B̃` (`M·nov`, formed after the grid phase and read
    // by every frequency) is resident beside the bra vectors; it was
    // uncharged, a `b_ov`-sized plane at `M = naux`.
    let nov_per_spin = [nov];
    let n_modes = rpa.dressed_eigenvectors.ncols();
    let mut shape = crate::properties::becke_points_shape(
        inter.naux,
        &nov_per_spin,
        npts,
        (obs.nbasis(), natoms),
        nfreq,
        ferric_core::memory::resolve_budget_bytes(cfg.memory_budget_bytes),
    );
    shape.extra_resident_elems = shape
        .extra_resident_elems
        .saturating_add(n_modes.saturating_mul(nov));
    let adm = crate::properties::admit_frequency_loop(
        &format!(
            "pdep_dynamic_polarizability_truncated (natoms={natoms}, nbf={}, npts={npts}, \
             naux={}, nfreq={nfreq})",
            obs.nbasis(),
            inter.naux
        ),
        cfg.memory_budget_bytes,
        shape,
    )?;

    // nbf from the prepared basis, not a materialized chi: the shared
    // accumulator evaluates chi per grid chunk.
    let nbf = obs.nbasis();
    let atom_pos: Vec<[f64; 3]> = mol.atoms.iter().map(|at| [at.x, at.y, at.zpos]).collect();

    // Was a duplicate serial `for g in 0..npts` sweep over a monolithic
    // (nbf, npts) chi -- ~3.75 GB at incident scale. This is the SAME
    // computation as properties.rs's accumulator, so call that instead of
    // maintaining a second copy: chi is evaluated per grid chunk (a few MB per
    // worker), and the banding is bounded by the resolved budget.
    //
    // NUMERICAL NOTE: the shared version folds chunk partials in ascending
    // order rather than doing one serial sweep, so results here shift in the
    // last digits. Blocked summation is a coarse pairwise sum, so this is if
    // anything slightly MORE accurate (see DRESS_ROW_BLOCK's measurements) --
    // but it is a real change, not a no-op, and it is thread-count-independent
    // by construction (chunk_size is a pure function of npts).
    let (band, grid_charge) = adm.grid_band(npts, nbf, natoms);
    let mut d_ai_ao = crate::properties::accumulate_atom_centred_dipoles_pub(
        npts, natoms, nbf, &home_atom, &wts, &points, &atom_pos, mol, obs_bs, band,
    )?;
    drop(grid_charge);
    for a in 0..natoms {
        for d in 0..3 {
            let m = &mut d_ai_ao[a][d];
            for i in 0..nbf {
                for j in (i + 1)..nbf {
                    let avg = 0.5 * (m[(i, j)] + m[(j, i)]);
                    m[(i, j)] = avg;
                    m[(j, i)] = avg;
                }
            }
        }
    }

    // Per-atom (bra) MO dipoles, and the analytic molecular dipole as the
    // field-side ket — the same Krishtal intrinsic definition as the full
    // path (`properties::pdep_polarizability_becke_dynamic`).
    let mu_ai_mo: Vec<[Array2<f64>; 3]> = (0..natoms)
        .map(|a| std::array::from_fn(|d| c_occ.t().dot(&d_ai_ao[a][d]).dot(&c_vir)))
        .collect();
    let dip_ao_analytical = ferric_integrals::oneelectron::dipole(obs, [0.0, 0.0, 0.0])?;
    let mu_mo: [Array2<f64>; 3] =
        std::array::from_fn(|d| c_occ.t().dot(&dip_ao_analytical[d]).dot(&c_vir));

    let mu_flat: [ndarray::Array1<f64>; 3] = std::array::from_fn(|d| {
        let mut v = ndarray::Array1::<f64>::zeros(nov);
        for i in 0..nocc {
            for ax in 0..nvir {
                v[i * nvir + ax] = mu_mo[d][(i, ax)];
            }
        }
        v
    });
    let mu_ai_flat: Vec<[ndarray::Array1<f64>; 3]> = (0..natoms)
        .map(|a| {
            std::array::from_fn(|d| {
                let mut v = ndarray::Array1::<f64>::zeros(nov);
                for i in 0..nocc {
                    for ax in 0..nvir {
                        v[i * nvir + ax] = mu_ai_mo[a][d][(i, ax)];
                    }
                }
                v
            })
        })
        .collect();
    // The grid-phase planes and the unflattened copies are not read again:
    // the admission charges the frequency loop with only the flat bra/ket
    // vectors resident (`bra_resident_elems`), so they go before it.
    drop((d_ai_ao, mu_ai_mo, mu_mo, dip_ao_analytical));

    // Use the dressed (V^{-1/2}-basis) eigenvectors stored in PdepRpaResult.
    // b_ov = V^{-1/2} (P|ia) is also in the dressed basis, so:
    //   u_αᵀ B̃ = dressed_Uᵀ · b_ov   ← exact projection in the dressed basis.
    // This gives the correct PDEP rank-M approximation to the SMW solve.
    let evecs = &rpa.dressed_eigenvectors; // (naux, M) dressed

    // Precompute Uᵀ B̃_ov: (M, nov)  [B̃_ov is the dressed tensor from inter]
    let ct_b: Array2<f64> = evecs.t().dot(b_ov); // (M, nov)

    // Frequency loop.
    // Cost per frequency: O(M·nov) for g-weighted projections + O(M³) for
    // M×M solve — vs O(naux²·nov + naux³) for the full path.
    //
    // PDEP-subspace approximation:
    //   ε̃_M(ω) = Uᵀ ε̃(ω) U   (M×M projection of the full dielectric)
    //   w_M^d   = Uᵀ w^d       (M-vector, U = dressed eigenvectors)
    //   y_M^d   = ε̃_M(ω)^{-1} w_M^d   (M×M solve)
    //   α_ij   = 4 bare_ij − 16 w_M^{i,T} y_M^j
    // This is exact within the M-dimensional PDEP subspace; modes outside
    // the subspace contribute only through the bare (non-interacting) term.
    // Each ω is independent — parallelize over frequencies (energy.rs
    // pattern). The (M × nov) `ct_b_g` scratch (a full clone of `ct_b` per
    // frequency in the serial version) is one buffer per in-flight frequency,
    // at most the admitted width at once (`map_admitted_frequencies`, which
    // also pins BLAS to 1 inside the rayon region).
    let rows: Vec<Result<Vec<[[f64; 3]; 3]>, FerricError>> =
        crate::properties::map_admitted_frequencies(
            // Zeros, not `.clone()`: the closure's first statement is
            // `ct_b_g.assign(&ct_b)`, which overwrites every element
            // before any of them is read, so the cloned contents are
            // copied and then immediately discarded. That is
            // `n_workers * m_modes * nov * 8` bytes of pure copy cost for
            // a buffer whose initial value is unobservable.
            //
            // Five sites in `properties.rs` were changed from clone to
            // zeros for exactly this reason (see the "Zeros, not
            // `.clone()`" note there); this one was missed. Identical
            // resident footprint, identical numbers — only the wasted
            // memcpy goes away.
            &adm,
            &freqs,
            || Array2::<f64>::zeros(ct_b.raw_dim()),
            |ct_b_g, omega| -> Result<Vec<[[f64; 3]; 3]>, FerricError> {
                let omega2 = omega * omega;
                let mut g = ndarray::Array1::<f64>::zeros(nov);
                for ia in 0..nov {
                    let e = e_ia[ia];
                    g[ia] = e / (omega2 + e * e);
                }

                // ε̃_M(ω) = I_M + Uᵀ B̃ diag(4g) B̃ᵀ U = I + S Sᵀ with
                // S = (Uᵀ B̃) diag(sqrt(4g)) — the same sqrt(4g) column
                // scaling as the full path (properties.rs), so ε̃_M is
                // exactly symmetric. (Scaling by g and multiplying by 4
                // would give diag(4g²), not diag(4g).)
                ct_b_g.assign(&ct_b);
                for ia in 0..nov {
                    let s = (4.0 * g[ia]).sqrt();
                    ct_b_g.column_mut(ia).mapv_inplace(|x| x * s);
                }
                let mut eps_m: Array2<f64> = ct_b_g.dot(&ct_b_g.t());
                for alpha in 0..n_modes {
                    eps_m[(alpha, alpha)] += 1.0;
                }

                // Molecular projected dipole: w_M^d = Uᵀ B̃ (g ⊙ μ^d)
                let mu_g: [ndarray::Array1<f64>; 3] = std::array::from_fn(|d| &mu_flat[d] * &g);
                let w_mol_m: [ndarray::Array1<f64>; 3] =
                    std::array::from_fn(|d| ct_b.dot(&mu_g[d]));
                // Solve ε̃_M y_M^d = w_M^d  (M×M, small)
                let y_mol_m = crate::properties::solve_dielectric_3(&eps_m, &w_mol_m)?;

                let mut row: Vec<[[f64; 3]; 3]> = vec![[[0.0; 3]; 3]; natoms];
                for a in 0..natoms {
                    // Per-atom projected dipole: w_M^{A,d} = Uᵀ B̃ (g ⊙ μ^{A,d})
                    let w_ai_m: [ndarray::Array1<f64>; 3] =
                        std::array::from_fn(|d| ct_b.dot(&(&mu_ai_flat[a][d] * &g)));

                    let mut tensor = [[0.0_f64; 3]; 3];
                    for d in 0..3 {
                        for j in 0..3 {
                            let bare = mu_ai_flat[a][d].dot(&mu_g[j]);
                            let coupled = w_ai_m[d].dot(&y_mol_m[j]);
                            tensor[d][j] = 4.0 * bare - 16.0 * coupled;
                        }
                    }
                    // Symmetrize.
                    for i in 0..3 {
                        for j in (i + 1)..3 {
                            let avg = 0.5 * (tensor[i][j] + tensor[j][i]);
                            tensor[i][j] = avg;
                            tensor[j][i] = avg;
                        }
                    }
                    row[a] = tensor;
                }
                Ok(row)
            },
        );

    let mut out: Vec<Vec<[[f64; 3]; 3]>> = vec![vec![[[0.0; 3]; 3]; nfreq]; natoms];
    for (k, row) in rows.into_iter().enumerate() {
        let row = row?;
        for a in 0..natoms {
            out[a][k] = row[a];
        }
    }

    // Truncated/benchmark path: molecular total not its concern; leave empty so
    // casimir_polder_c6 falls back to the per-atom pair sum.
    Ok(DynamicPolarizability {
        freqs,
        weights,
        per_atom: out,
        molecular: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fine trapezoid grid on [0, ωmax] for analytic Casimir-Polder checks.
    fn trapezoid_grid(n: usize, wmax: f64) -> (Vec<f64>, Vec<f64>) {
        let dw = wmax / (n as f64);
        let mut freqs = Vec::with_capacity(n + 1);
        let mut weights = Vec::with_capacity(n + 1);
        for k in 0..=n {
            freqs.push(k as f64 * dw);
            weights.push(if k == 0 || k == n { 0.5 * dw } else { dw });
        }
        (freqs, weights)
    }

    /// Single-pole isotropic α(iω) = α0/(1+(ω/ω0)²): Casimir-Polder must
    /// reproduce analytic C6 = (3/4) α0² ω0.
    #[test]
    fn casimir_polder_single_pole_analytic() {
        let alpha0 = 4.5_f64;
        let omega0 = 0.5_f64;
        let (freqs, weights) = trapezoid_grid(20000, 200.0);
        let per_atom: Vec<Vec<[[f64; 3]; 3]>> = vec![freqs
            .iter()
            .map(|&w| {
                let a = alpha0 / (1.0 + (w / omega0).powi(2));
                [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]
            })
            .collect()];
        let dp = DynamicPolarizability {
            freqs,
            weights,
            per_atom,
            molecular: Vec::new(),
        };
        let res = casimir_polder_c6(&dp);
        let c6 = res.c6_iso_pair[(0, 0)];
        let analytic = 0.75 * alpha0 * alpha0 * omega0;
        assert!(
            (c6 - analytic).abs() / analytic < 2e-3,
            "C-P C6={c6} vs analytic={analytic}"
        );
        let tr = (res.c6_aniso_pair[0][0][0][0]
            + res.c6_aniso_pair[0][0][1][1]
            + res.c6_aniso_pair[0][0][2][2])
            / 3.0;
        assert!((tr - c6).abs() / c6 < 1e-12, "aniso trace {tr} != iso {c6}");
    }

    /// TS dynamic α round-trip: C6 from C-P equals the closed-form c6_eff.
    #[test]
    fn ts_dynamic_round_trip_c6() {
        let z = vec![1usize];
        let vol_ratio = vec![1.0_f64];
        let alpha_static = vec![[[4.5, 0.0, 0.0], [0.0, 4.5, 0.0], [0.0, 0.0, 4.5]]];
        let (freqs, weights) = trapezoid_grid(20000, 200.0);
        let dp =
            ts_dynamic_polarizability(&z, &vol_ratio, &alpha_static, &freqs, &weights).unwrap();
        let res = casimir_polder_c6(&dp);
        let c6 = res.c6_iso_pair[(0, 0)];
        assert!(
            (c6 - 6.5).abs() / 6.5 < 3e-3,
            "TS round-trip C6={c6} vs c6_eff=6.5"
        );
    }

    /// Anisotropy inherited from the static tensor: prolate static → prolate C6.
    #[test]
    fn ts_dynamic_inherits_static_anisotropy() {
        let z = vec![6usize];
        let vol_ratio = vec![1.0_f64];
        let alpha_static = vec![[[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 18.0]]];
        let (freqs, weights) = trapezoid_grid(4000, 100.0);
        let dp =
            ts_dynamic_polarizability(&z, &vol_ratio, &alpha_static, &freqs, &weights).unwrap();
        let res = casimir_polder_c6(&dp);
        let czz = res.c6_aniso_pair[0][0][2][2];
        let cxx = res.c6_aniso_pair[0][0][0][0];
        assert!(czz > cxx, "expected prolate C6: zz={czz} xx={cxx}");
    }

    /// Heavy atom (Z=55, Cs) with no TS free-atom reference must HARD-ERROR, not
    /// silently substitute hydrogen's London frequency. The error names the atom
    /// index and Z so the caller can act.
    #[test]
    fn ts_dynamic_heavy_atom_errors_not_hydrogen() {
        let z = vec![55usize]; // Cs — outside the TS table (Z=1..=54)
        let vol_ratio = vec![1.0_f64];
        let alpha_static = vec![[[9.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]]];
        let (freqs, weights) = trapezoid_grid(100, 100.0);
        let err = ts_dynamic_polarizability(&z, &vol_ratio, &alpha_static, &freqs, &weights)
            .expect_err("Z=55 must error, not silently use hydrogen ω");
        let msg = format!("{err}");
        assert!(msg.contains("Z=55"), "error must name the element: {msg}");
    }
}
