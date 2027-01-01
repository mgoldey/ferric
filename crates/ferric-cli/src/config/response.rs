//! `[rpa]`, `[gw]` and `[tddft]`.

use super::local::FrozenCore;
use super::{section_keys_set, Config};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct RpaCfg {
    pub auxbasis: Option<String>,
    /// Core orbitals excluded from the RPA correlation treatment: an explicit
    /// count, or `"auto"` for the standard small-core count of this molecule.
    /// Default 0 (all-electron). See [`FrozenCore`].
    #[serde(default, skip_serializing)]
    pub frozen_core: FrozenCore,
    /// Number of imaginary-frequency quadrature points.
    ///
    /// Unset: `ferric_rpa::config::DEFAULT_RPA_QUAD_POINTS` (20) for every RPA
    /// correlation energy and gradient, `ferric_gw::DEFAULT_N_QUAD` (48) for
    /// `gw` and `bse-tda`.
    pub n_quad: Option<usize>,
    /// Imaginary-frequency quadrature scheme. One of:
    ///   "elliptic"                        — midpoint rule on the reference's excitation energies, with a
    ///                                       printed error estimate (default of the RPA energies and gradients)
    ///   "gauss-legendre" | "gl"           — GL nodes mapped via ω = u₀(1+x)/(1−x) (default of gw and bse-tda)
    ///   "minimax" | "mm"                  — not a minimax rule: "gauss-legendre" with u₀ from a table in n_quad
    ///   "chebyshev-tan" | "chebyshev" | "ct" — Eshuis-Yarkony-Furche Chebyshev-2 nodes, ω = u₀ tan(π(1+x)/4)
    ///
    /// Unknown values are a hard error, and so is "elliptic" for `gw` and
    /// `bse-tda`. `u0` is honoured by "gauss-legendre" and "chebyshev-tan";
    /// "minimax" and "elliptic" set their own scale and ignore it with a
    /// warning. `u0` without `quadrature` selects "gauss-legendre".
    pub quadrature: Option<String>,
    /// Drop dielectric modes with |λ − 1| at or below this. Unset is 0: every
    /// mode is kept, for energies, gradients and GW alike.
    pub trunc_thresh: Option<f64>,
    /// Nuclear gradient of `task = "optimize"`: `"analytic"` (Z-vector relaxed
    /// densities; full-rank, dense chi0, Coulomb only) or `"fd"` (3-point
    /// central finite difference, h = 5e-4 Bohr, `6 N_atoms` RHF + RPA
    /// energies). Unset: analytic when the configuration allows it, else finite differences with the reason
    /// printed and recorded in the certificate. An explicit `"analytic"` with
    /// a truncating `trunc_thresh` or a sparse `chi0_sparsity` is an error.
    /// Unknown values are a hard error.
    pub gradient: Option<String>,
    /// No effect, and a warning when set: the static dielectric matrix is
    /// diagonalized by one dense eigh, which has no threshold. Accepted, with
    /// its older name `davidson_conv_thresh`, so that existing inputs run.
    #[serde(alias = "davidson_conv_thresh")]
    pub eigensolver_conv_thresh: Option<f64>,
    /// χ₀ sparsity strategy. One of:
    ///   "dense"            — dense MO-basis χ₀ (default, exact)
    ///   "boys"             — Boys-screened, default thresh 1e-4
    ///   `"boys:<thresh>"`    — Boys-screened with explicit threshold, e.g. "boys:1e-3"
    ///
    /// Only the name selects the screening; the molecule's size never does.
    /// `"auto"` (which used to switch at 30 atoms) still parses, runs the dense
    /// χ₀ and warns.
    pub chi0_sparsity: Option<String>,
    /// Scale (Eₕ) of the "gauss-legendre" and "chebyshev-tan" maps. Unset:
    /// 1.5 for the default grid of `gw` and `bse-tda`, else 0.5.
    pub u0: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub run_diagnostics: bool,
    /// If set, write PDEP eigenpotentials to `<prefix>_eigpot_NNN.cube`: each
    /// cube holds the charge density Σ_P c_P χ_P(r) whose Coulomb potential is
    /// the eigenpotential (unit Coulomb self-energy).
    pub export_eigpot_prefix: Option<String>,
    /// Number of leading eigenpotentials to export (default: 10).
    pub export_eigpot_count: Option<usize>,
    /// Cube grid spacing in Bohr (default: 0.2).
    pub cube_spacing: Option<f64>,
    /// Cube grid margin in Bohr beyond bounding box (default: 4.0).
    pub cube_margin: Option<f64>,
    /// If set, write per-molecule features to this NPZ path (eigenpotentials,
    /// coords, atomic numbers, optional ESP-at-atoms and α tensor).
    pub export_npz: Option<String>,
    /// Compute and include ESP at each nuclear position in the NPZ bundle.
    /// Default: true when `export_npz` is set.
    pub compute_esp: Option<bool>,
    /// Sample the electrostatic potential on the van der Waals surface, not at
    /// the nuclei. `esp_atoms` is dominated by each atom's own nuclear cusp and
    /// separates elements perfectly (H, C, N, O, F occupy disjoint ranges), so
    /// it leaks identity to any model asked to predict it. The surface field is
    /// what a binding partner feels and what shape/electrostatics-conditioned
    /// generative models consume.
    pub compute_esp_surface: Option<bool>,
    /// vdW-radius multiplier for the `compute_esp_surface` shell (default 1.4).
    pub esp_surface_vdw_scale: Option<f64>,
    /// Lebedev order per atom for the `compute_esp_surface` shell (default 110).
    pub esp_surface_n_angular: Option<usize>,
    /// Compute and include the static polarizability tensor in the NPZ bundle
    /// (`alpha_tensor`). Together with `compute_alpha_atomic` it also emits
    /// `alpha_ct` (see there). Default: true when `export_npz` is set.
    pub compute_polarizability: Option<bool>,
    /// Compute and include the per-atom **Becke** intrinsic polarizability
    /// (`alpha_atomic`, shape (N, 3, 3)): the Krishtal–Senet–Van Alsenoy
    /// definition (JCP 125, 034312 (2006)), atom-centred dipole w_A (r − R_A)
    /// on the bra and the molecular dipole on the field-side ket. Charge
    /// transfer between atoms is excluded, so Σ_A alpha_atomic ≠ alpha_tensor;
    /// when `compute_polarizability` is also on, the remainder
    /// `alpha_ct = alpha_tensor − Σ_A alpha_atomic` (3, 3) is exported too.
    ///
    /// This path always uses the Becke partition (`pdep_polarizability_becke`);
    /// it is NOT governed by `c6_partition`, which only selects the partition
    /// for the C6 lane. Per-atom magnitudes are strongly partition-dependent
    /// (~10× between schemes) — see the `per-atom-c6-status` finding — so do
    /// not compare these against Hirshfeld-partitioned per-atom α.
    /// Default: true when `export_npz` is set.
    pub compute_alpha_atomic: Option<bool>,
    /// Compute and include the electric field at each nuclear position in the
    /// NPZ bundle (stored as `electric_field`, shape (natoms, 3), a.u.).
    /// Default: true when `export_npz` is set.
    pub compute_electric_field: Option<bool>,
    /// Include the AO-basis density matrix in the NPZ bundle (stored as
    /// `density_matrix`, shape (n_bf, n_bf), float64). Needed downstream for
    /// CM5 charge derivation and density-derived properties.
    /// Default: true when `export_npz` is set.
    pub compute_density_matrix: Option<bool>,
    /// Compute and include the molecular dipole moment in the NPZ bundle
    /// (stored as `dipole`, shape (3,), float64, atomic units e·a0). This is the
    /// exact dipole of the SCF/RPA total density, μ = −Tr(P·D) + Σ_A Z_A R_A,
    /// where D is the AO dipole-integral matrix ⟨μ|r|ν⟩ about the origin. Neutral
    /// molecules → origin-independent. It is the QC ground-truth dipole against
    /// which partition-derived (Löwdin/Hirshfeld) dipoles are adjudicated.
    /// Default: true when `export_npz` is set.
    pub compute_dipole: Option<bool>,
    /// Compute and include Hirshfeld atomic charges in the NPZ bundle
    /// (stored as `hirshfeld_charges`, shape (natoms,), float64, units of e).
    /// These are the Hirshfeld baseline charges; downstream CM5 pair-correction
    /// is applied in the consumer.
    /// Default: true when `export_npz` is set.
    pub compute_hirshfeld_charges: Option<bool>,
    /// Compute and include Löwdin atomic charges (from symmetrically-
    /// orthogonalized AOs) in the NPZ bundle as `lowdin_charges`,
    /// shape (natoms,), float64, e. Recommended baseline charges for CM5
    /// (no proatom approximation, basis-set-stable).
    /// Default: true when `export_npz` is set.
    pub compute_lowdin_charges: Option<bool>,
    /// Compute and include Mulliken atomic charges (the standard textbook
    /// population analysis, D@S diagonal) in the NPZ bundle as
    /// `mulliken_charges`, shape (natoms,), float64, e. More basis-set-
    /// sensitive than Löwdin — included as the standard baseline every QC
    /// package provides, not a recommended charge scheme.
    /// Default: true when `export_npz` is set.
    pub compute_mulliken_charges: Option<bool>,
    /// Compute and include CHELPG atomic charges (units of e) in the NPZ
    /// bundle as `chelpg_charges`, shape (natoms,), float64. Structurally
    /// different from Hirshfeld/Löwdin/Mulliken: an ESP-FITTED scheme (atom-
    /// centered point charges chosen to best reproduce the molecular
    /// electrostatic potential on a grid around the molecule), not a
    /// population partition. Standard scheme for force-field electrostatics.
    /// Default: true when `export_npz` is set.
    pub compute_chelpg_charges: Option<bool>,
    /// Compute and include RESP atomic charges (units of e) in the NPZ
    /// bundle as `resp_charges`, shape (natoms,), float64. Same ESP grid-fit
    /// as CHELPG plus a hyperbolic restraint damping non-hydrogen charges
    /// toward zero (single-stage restrained fit — not full multi-stage/
    /// multi-conformer RESP averaging). Default: true when `export_npz` is set.
    pub compute_resp_charges: Option<bool>,
    /// Compute per-atom anisotropic C6 dispersion coefficients and include them
    /// in the NPZ bundle (`c6_iso`, `c6_aniso`, `alpha_atomic_dynamic`,
    /// `c6_freqs`, `c6_weights`, `c6_molecular_iso`, `c6_partition`,
    /// `c6_source`, and — for `c6_source = "pdep"` only — the dynamic
    /// charge-transfer remainder `alpha_ct_dynamic` (nfreq, 3, 3) =
    /// molecular α(iω) − Σ_A α^A(iω)). Default: true when `export_npz` is set.
    pub compute_c6: Option<bool>,
    /// Accept an NPZ bundle that is MISSING one or more requested properties,
    /// and still exit 0. Default: false (an incomplete bundle fails the run).
    ///
    /// # Why the default is false
    ///
    /// Each property in the export path is computed in a
    /// `match { Ok => Some, Err => { warn; None } }` arm, and the bundle is
    /// written regardless with the gaps as absent arrays. With no non-zero exit
    /// anywhere in that block, a run whose polarizability step was refused by
    /// the memory gate produced a well-formed, feature-poor NPZ and reported
    /// success — indistinguishable to a caller from a complete one except by
    /// re-reading stderr.
    ///
    /// That is how a 500-molecule QM9 feature regeneration lost `alpha_atomic`
    /// on 476 of 500 molecules without a single failing job.
    ///
    /// The per-property warnings remain: a partial bundle is sometimes what a
    /// user wants, and forcing a re-run of an expensive SCF to recover the
    /// properties that DID work would be worse. What the default changes is
    /// only that the run stops claiming success. Set this to `true` to opt back
    /// in when gaps are acceptable — the honest form of what used to be
    /// implicit. It forgives gaps in a bundle that was written; a bundle that
    /// could not be written at all still fails the run.
    pub allow_partial_npz: Option<bool>,
    /// C6 polarizability source. One of:
    ///   "ts"   — Tkatchenko-Scheffler single-pole model (default)
    ///   "pdep" — true PDEP-RPA dynamic α(iω) on the RPA quadrature grid
    ///   "mbd"  — many-body dispersion (coupled-dipole) on top of the TS α.
    ///            Post-G8 (live free-atom SCF, no hardcoded vol_free table),
    ///            MBD screening modestly improves TS's worst case (SiH4 at
    ///            aug-cc-pVTZ: TS +28.7% vs DOSD, MBD +24.3%) rather than
    ///            making it worse. Residual
    ///            error remains real: screening a still-imperfect free-atom
    ///            reference for soft covalent atoms can't fully repair it.
    ///
    /// Unknown values are a hard error (they used to silently run "ts").
    pub c6_source: Option<String>,
    /// Per-atom partition for C6: "hirshfeld" or "becke". Unset defaults to
    /// Hirshfeld when `c6_source = "pdep"`, Becke for "ts"/"mbd".
    /// Hirshfeld is required for correct anisotropy in pdep C6 — Becke atom-centred
    /// dipoles lose charge-transfer contributions and invert bond-axis ordering.
    /// For TS, partition only affects alpha_static shape; Hirshfeld volumes are
    /// always used for the volume ratio regardless of this setting.
    ///
    /// Unknown values are a hard error (they used to silently use the default).
    pub c6_partition: Option<String>,
    /// XC functional for the RPA *reference* orbitals (e.g. "PBE0", "PBE").
    /// `None` (default) uses a Hartree-Fock reference (RPA@HF). Setting this
    /// runs the closed-shell KS-DFT solver first, so the RPA/PDEP response and
    /// C6 are built on KS orbitals (RPA@PBE0 etc.) — KS orbitals have smaller
    /// HOMO-LUMO gaps, raising the polarizability toward experiment.
    pub xc: Option<String>,
}

impl RpaCfg {
    /// The `[rpa]` keys this file set (a `frozen_core` of 0 and
    /// `run_diagnostics = false`, their defaults, are not listed).
    pub fn set_keys(&self) -> Vec<String> {
        let mut keys = section_keys_set(self);
        if self.frozen_core != FrozenCore::default() {
            keys.push("frozen_core".to_string());
        }
        keys
    }

    /// The frequency quadrature of an RPA correlation energy or gradient.
    pub fn rpa_quadrature(&self) -> Result<ferric_rpa::config::QuadratureConfig, String> {
        use ferric_rpa::config::QuadratureConfig;
        QuadratureConfig::from_keys(
            self.quadrature.as_deref(),
            self.n_quad,
            self.u0,
            QuadratureConfig::elliptic_default(),
        )
        .map_err(|e| format!("[rpa] {e}"))
    }

    /// The W grid of `gw` and `bse-tda`.
    pub fn gw_quadrature(&self) -> Result<ferric_rpa::config::QuadratureConfig, String> {
        ferric_gw::quadrature_from_keys(self.quadrature.as_deref(), self.n_quad, self.u0)
            .map_err(|e| format!("[rpa] {e}"))
    }

    /// The PDEP-RPA configuration of the `[rpa]` keys on `quadrature`
    /// ([`Self::rpa_quadrature`] or [`Self::gw_quadrature`]): the library's
    /// defaults with every key that was set applied.
    pub fn pdep_config(
        &self,
        quadrature: ferric_rpa::config::QuadratureConfig,
        frozen_core: usize,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_rpa::PdepRpaConfig, String> {
        self.warn_unused_conv_thresh();
        let d = ferric_rpa::PdepRpaConfig::default();
        Ok(ferric_rpa::PdepRpaConfig {
            frozen_core,
            trunc_thresh: self.trunc_thresh.unwrap_or(d.trunc_thresh),
            quadrature,
            run_diagnostics: self.run_diagnostics,
            chi0_sparsity: self.parse_chi0_sparsity()?,
            memory_budget_bytes,
            ..d
        })
    }

    /// The dRPA configuration of every rs-mp2-rpa route: the library's
    /// defaults with the `[rpa]` keys that kind reads applied.
    pub fn rs_mp2_rpa_drpa(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_rpa::PdepRpaConfig, String> {
        let d = ferric_rpa::RsMp2RpaConfig::default().drpa;
        Ok(ferric_rpa::PdepRpaConfig {
            trunc_thresh: self.trunc_thresh.unwrap_or(d.trunc_thresh),
            quadrature: self.rpa_quadrature()?,
            memory_budget_bytes,
            ..d
        })
    }

    /// `[rpa] allow_partial_npz`, off by default.
    pub fn allows_partial_npz(&self) -> bool {
        self.allow_partial_npz.unwrap_or(false)
    }

    /// `[rpa] gradient` through the strict shared parser; `None` when unset
    /// (the default then resolves by `RpaGradientMethod::resolve_default`).
    pub fn requested_gradient(
        &self,
    ) -> Result<Option<ferric_rpa::gradient::RpaGradientMethod>, String> {
        use ferric_rpa::gradient::RpaGradientMethod;
        self.gradient
            .as_deref()
            .map(|s| RpaGradientMethod::parse_config_str(s).map_err(|e| e.to_string()))
            .transpose()
    }

    /// `[rpa] chi0_sparsity` through `Chi0Sparsity::parse_config_str`, which
    /// lists the accepted forms.
    pub fn parse_chi0_sparsity(&self) -> Result<ferric_rpa::config::Chi0Sparsity, String> {
        // Canonical parser lives on the type (shared with the Python bindings).
        ferric_rpa::config::Chi0Sparsity::parse_config_str(self.chi0_sparsity.as_deref())
    }

    /// Warns when `[rpa] eigensolver_conv_thresh` is set: no PDEP eigensolver
    /// iterates, so nothing reads it.
    pub fn warn_unused_conv_thresh(&self) {
        if self.eigensolver_conv_thresh.is_some() {
            eprintln!(
                "warning: [rpa] eigensolver_conv_thresh is ignored: the static dielectric \
                 matrix is diagonalized by one dense eigh, which has no convergence \
                 threshold; remove the key"
            );
        }
    }
}

/// The `[gw]` TOML section: `GwConfig` knobs for `method.kind = "gw"`. Reuses
/// the existing `[rpa]` section for the underlying `PdepRpaConfig` (a GW run
/// needs both — `[rpa]` for the screened-interaction PDEP basis, `[gw]` for
/// the self-energy/QP-solver knobs), exactly like `pdep-rpa` already does.
#[derive(Deserialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct GwCfg {
    /// GW method: "g0w0" | "cohsex" | "evgw0" | "evgw" (case-insensitive).
    /// Unknown values are a hard error — never silently defaults to G0W0.
    pub method: Option<String>,
    /// Range of MOs (absolute indices, `[lo, hi)`) for which to compute QP
    /// energies. Unset → library default `{HOMO-2..LUMO+2}`.
    pub qp_mos: Option<[usize; 2]>,
    /// Max evGW/evGW0 outer (eigenvalue self-consistency) iterations.
    pub max_ev_iter: Option<usize>,
    /// evGW/evGW0 convergence threshold on |Δε^QP|_max (Ha).
    pub ev_conv_thresh: Option<f64>,
    /// Number of Padé continued-fraction nodes, picked from a fixed
    /// 100-point imaginary-axis grid that does not depend on `[rpa] n_quad`.
    /// 0/unset → 18 nodes (the PySCF `gw_ac` default).
    pub pade_npts: Option<usize>,
    /// Newton-step damping for the QP solver.
    pub qp_newton_damp: Option<f64>,
    /// Real-axis continuation of Σ_c: `"contour"` (unset: contour
    /// deformation with the real-frequency W for every state), `"hybrid"`
    /// (Thiele–Padé within 0.6 Ha of ε_F unless its amplification exceeds
    /// 1e6, contour deformation otherwise) or `"pade"` (Thiele–Padé for
    /// every state). Unknown values are a hard error.
    pub qp_continuation: Option<String>,
    /// Cap on real-frequency W evaluations per QP state under
    /// a state solved by contour deformation. Unset → 20000.
    pub contour_max_w_evals: Option<usize>,
    /// Frozen core for the GW self-energy build: an explicit count, or
    /// `"auto"` for the standard small-core count of this molecule (see
    /// [`FrozenCore`]). Must match `[rpa] frozen_core` for self-consistency
    /// between W and Σ — the CLI passes this value to both
    /// `GwConfig.frozen_core` and overrides the PDEP config's frozen_core
    /// with it. Unset (not `"none"`) falls back to `[rpa] frozen_core`, which
    /// is why this one key is an `Option` while the others are not.
    pub frozen_core: Option<FrozenCore>,
    /// Scissor shift (Hartree) added to every virtual orbital energy before
    /// assembling the RPAx@KS diagonal. Only consumed by
    /// `method.kind = "tdhf-static-polarizability"`
    /// (`ferric_gw::bse::run_rpax_static_polarizability`'s `scissor` arg) — a
    /// cheap proxy for widening a KS gap toward a GW-level gap. Unset → 0.0
    /// (plain KS). Ignored by the other `[gw]`-consuming method kinds.
    ///
    /// NOTE: the 0.0 default is the setting that triggers the known excitonic
    /// instability (a negative α diagonal) on several small closed-shell
    /// molecules. That is now REFUSED in the library rather than returned, so a
    /// `scissor = 0.0` run on an affected system aborts with an actionable
    /// error naming ~0.3–0.4 Ha as the remedy — see
    /// `ferric_gw::bse::check_alpha_diagonal_positive`. The default is left at
    /// 0.0 deliberately: silently substituting a nonzero scissor would change
    /// the physics behind the user's back.
    pub scissor: Option<f64>,
    /// Open-shell reference for `method.kind = "gw"`: `"uhf"` (default) or
    /// `"rohf"` (case-insensitive; anything else is an error). With `[rpa] xc`
    /// the reference becomes UKS or ROKS respectively. Same values as the
    /// Python `run_u_gw(reference=)` kwarg. Only meaningful for an open-shell
    /// molecule (multiplicity > 1): a closed-shell `gw` runs on an RHF/RKS
    /// reference, so setting it there is an error rather than a silent no-op.
    pub reference: Option<String>,
}

/// `[gw] reference` and `[mp2] reference`, strictly parsed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OpenShellReference {
    /// `solve_uhf` (UKS with `[rpa] xc`).
    Uhf,
    /// `solve_rohf` (ROKS with `[rpa] xc`).
    Rohf,
}

impl OpenShellReference {
    /// The value of `key` (`"uhf"` or `"rohf"`, any case); unset is UHF.
    pub(super) fn parse(key: &str, value: Option<&str>) -> Result<Self, String> {
        match value.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("uhf") => Ok(Self::Uhf),
            Some("rohf") => Ok(Self::Rohf),
            Some(other) => Err(format!(
                "{key}: unknown value \"{other}\"; expected \"uhf\" or \"rohf\""
            )),
        }
    }
}

impl GwCfg {
    /// `[gw] scissor` (Ha), 0 by default.
    pub fn scissor_shift(&self) -> f64 {
        self.scissor.unwrap_or(0.0)
    }

    /// The `[gw]` quasiparticle-solver keys, unset ones at their defaults.
    /// The caller sets `frozen_core`, the memory budget and `verbose`.
    pub fn solver_config(&self) -> Result<ferric_gw::GwConfig, String> {
        let (qp_continuation, contour_max_w_evals) = self.parse_continuation()?;
        let d = ferric_gw::GwConfig::default();
        Ok(ferric_gw::GwConfig {
            method: self.parse_method()?,
            qp_mos: self.qp_mos.map(|[lo, hi]| lo..hi),
            max_ev_iter: self.max_ev_iter.unwrap_or(d.max_ev_iter),
            ev_conv_thresh: self.ev_conv_thresh.unwrap_or(d.ev_conv_thresh),
            pade_npts: self.pade_npts.unwrap_or(d.pade_npts),
            qp_newton_damp: self.qp_newton_damp.unwrap_or(d.qp_newton_damp),
            qp_continuation,
            contour_max_w_evals,
            ..d
        })
    }

    /// Parse `[gw] reference`; unset is UHF.
    pub fn parse_reference(&self) -> Result<OpenShellReference, String> {
        OpenShellReference::parse("[gw] reference", self.reference.as_deref())
    }

    /// Parse the `[gw] method` TOML string into a [`ferric_gw::GwMethod`].
    /// Unset defaults to G0W0 (matches `GwConfig::default()`); unknown
    /// strings are a hard error (this repo's strict-config-parsing
    /// convention — never silently default to a method the user didn't ask
    /// for).
    pub fn parse_method(&self) -> Result<ferric_gw::GwMethod, String> {
        use ferric_gw::GwMethod;
        match self.method.as_deref().map(|s| s.trim().to_ascii_lowercase()) {
            None => Ok(GwMethod::G0W0),
            Some(ref s) if s == "g0w0" => Ok(GwMethod::G0W0),
            Some(ref s) if s == "cohsex" => Ok(GwMethod::Cohsex),
            Some(ref s) if s == "evgw0" => Ok(GwMethod::EvGw0),
            Some(ref s) if s == "evgw" => Ok(GwMethod::EvGw),
            Some(other) => Err(format!(
                "[gw] method: unknown value \"{other}\"; expected \"g0w0\", \"cohsex\", \"evgw0\", or \"evgw\""
            )),
        }
    }

    /// `qp_continuation` and `contour_max_w_evals` resolved: unset gives the
    /// contour default and [`ferric_gw::DEFAULT_CONTOUR_MAX_W_EVALS`]; an
    /// unknown continuation or a zero cap is an error.
    pub fn parse_continuation(&self) -> Result<(ferric_gw::QpContinuation, usize), String> {
        let cont = self
            .qp_continuation
            .as_deref()
            .map(ferric_gw::QpContinuation::parse)
            .transpose()
            .map_err(|e| format!("[gw] {e}"))?
            .unwrap_or_default();
        let cap = match self.contour_max_w_evals {
            Some(0) => return Err("[gw] contour_max_w_evals must be positive".to_string()),
            Some(n) => n,
            None => ferric_gw::DEFAULT_CONTOUR_MAX_W_EVALS,
        };
        Ok((cont, cap))
    }
}

fn default_n_roots() -> usize {
    ferric_tddft::tddft::TddftConfig::default().n_roots
}

#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct TddftCfg {
    #[serde(default = "default_n_roots")]
    pub n_roots: usize,
    /// Reference functional (the SCF runs with it). Selects the exact
    /// exchange (a global fraction, or c_sr / c_lr / ω for a range-separated
    /// hybrid) and the f_xc kernel; VV10 functionals and meta-GGAs without a
    /// kernel are refused. Absent = HF reference (CIS / TDHF).
    pub xc: Option<String>,
    /// Override of the exact-exchange fraction on the `−c_HF` terms. Only
    /// accepted together with `xc` (an HF reference with `c_hf != 1` is
    /// refused); the f_xc kernel still comes from `xc`.
    pub c_hf: Option<f64>,
    /// Eigensolver: `"dense"`, `"davidson"` or `"auto"` (default). Parsed
    /// strictly by [`TddftCfg::solver`].
    pub solver: Option<String>,
    /// Spin of the excited states: `"singlet"` (default) or `"triplet"`.
    /// Parsed strictly by [`TddftCfg::spin`].
    pub spin: Option<String>,
    /// With `[pcm]`: `"nonequilibrium"` (default; the response term at
    /// `[pcm] eps_optical`) or `"equilibrium"` (at the static dielectric).
    pub pcm_solvation: Option<String>,
}

impl Config {
    /// The TDDFT response's PCM model from `[pcm]` (ground-state `pcm`,
    /// `solvent`, `eps_optical`) and `[tddft] pcm_solvation`: the rules of
    /// [`ferric_tddft::TddftPcm::from_settings`], shared with Python.
    pub fn tddft_pcm(&self, pcm: ferric_pcm::PcmConfig) -> Result<ferric_tddft::TddftPcm, String> {
        let p = self.pcm.as_ref();
        ferric_tddft::TddftPcm::from_settings(
            pcm,
            p.and_then(|p| p.solvent.as_deref()),
            p.and_then(|p| p.eps_optical),
            self.tddft.pcm_solvation.as_deref(),
        )
        .map_err(|e| format!("[pcm]/[tddft]: {e}"))
    }
}

impl TddftCfg {
    /// The `solver` key; absent is `auto`, an unknown value an error.
    pub fn solver(&self) -> Result<ferric_tddft::TddftSolver, String> {
        self.solver
            .as_deref()
            .map_or(Ok(ferric_tddft::TddftSolver::Auto), |s| {
                ferric_tddft::TddftSolver::parse_config_str(s)
                    .map_err(|e| format!("[tddft] solver: {e}"))
            })
    }

    /// The `spin` key; absent is singlet, an unknown value an error.
    pub fn spin(&self) -> Result<ferric_tddft::ResponseSpin, String> {
        self.spin
            .as_deref()
            .map_or(Ok(ferric_tddft::ResponseSpin::Singlet), |s| {
                ferric_tddft::ResponseSpin::parse_config_str(s)
                    .map_err(|e| format!("[tddft] spin: {e}"))
            })
    }
}

impl Default for TddftCfg {
    fn default() -> Self {
        Self {
            n_roots: default_n_roots(),
            xc: None,
            c_hf: None,
            solver: None,
            spin: None,
            pcm_solvation: None,
        }
    }
}
