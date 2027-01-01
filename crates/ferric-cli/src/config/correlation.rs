//! `[cc]`, `[eom]`, `[adc2]` and `[mp2]`.

use super::local::FrozenCore;
use super::response::OpenShellReference;
use super::section_keys_set;
use ferric_core::mol::Molecule;
use ferric_mp2::attenuated::DEFAULT_OMEGA_PER_ANGSTROM;
use ferric_mp2::laplace::DEFAULT_LAPLACE_POINTS;
use serde::{Deserialize, Serialize};

/// `[cc]` — closed-shell CCSD knobs, read by `method.kind = "ccsd"` and
/// `"ccsd(t)"` only (any other kind refuses the section rather than ignoring
/// it). The aux basis and frozen core stay in `[mp2]`, where every correlated
/// kind reads them.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct CcCfg {
    /// Particle-particle ladder route: `"auto"` (default; dense when its
    /// memory plan fits the budget, RI otherwise), `"dense"` or `"ri"`.
    /// See `ferric_cc::CcsdLadder`.
    pub ladder: Option<String>,
    /// Frozen-natural-orbital truncation of the virtual space (`ccsd`,
    /// `ccsd(t)`): keep the MP2 natural virtuals whose spin-summed
    /// occupation is at least this, run CC in that space and add the
    /// ΔMP2 correction. Absent = no truncation (the canonical method).
    /// `0` keeps every virtual (the exact limit). See `ferric_cc::fno`.
    pub fno_threshold: Option<f64>,
    /// FNO truncation by retained occupation: keep the fewest natural
    /// virtuals holding at least this fraction of the total virtual MP2
    /// occupation (`0 < f <= 1`; `1` keeps every virtual). Exclusive with
    /// `fno_threshold`.
    pub fno_retained: Option<f64>,
}

impl CcCfg {
    /// The FNO criterion; a negative, NaN or infinite value, or both keys at
    /// once, is an error, never a clamp.
    pub fn fno(&self) -> Result<Option<ferric_cc::fno::FnoCriterion>, String> {
        use ferric_cc::fno::FnoCriterion;
        match (self.fno_threshold, self.fno_retained) {
            (Some(_), Some(_)) => Err("[cc] fno_threshold and fno_retained are exclusive".into()),
            (Some(t), None) if !(t.is_finite() && t >= 0.0) => Err(format!(
                "[cc] fno_threshold must be a finite number >= 0, got {t}"
            )),
            (None, Some(f)) if !(f.is_finite() && f > 0.0 && f <= 1.0) => {
                Err(format!("[cc] fno_retained must be in (0, 1], got {f}"))
            }
            (Some(t), None) => Ok(Some(FnoCriterion::Occupation(t))),
            (None, Some(f)) => Ok(Some(FnoCriterion::Retained(f))),
            (None, None) => Ok(None),
        }
    }

    /// The parsed ladder; an unknown spelling is an error, never a default.
    pub fn ladder(&self) -> Result<ferric_cc::CcsdLadder, String> {
        match &self.ladder {
            None => Ok(ferric_cc::CcsdLadder::Auto),
            Some(s) => {
                ferric_cc::CcsdLadder::parse_config_str(s).map_err(|e| format!("[cc] ladder: {e}"))
            }
        }
    }
}

/// `[eom]` — the EE-EOM-CCSD singlet eigensolver, read by
/// `method.kind = "eom-ccsd"` only (any other kind refuses the section). The
/// CCSD stage before it reads `[cc]` and `[mp2]` as `ccsd` does.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct EomCfg {
    /// Number of lowest singlet roots. Default 5.
    pub n_roots: Option<usize>,
    /// Davidson residual-norm threshold (Hartree). Default 1e-6.
    pub conv_tol: Option<f64>,
    /// Davidson iteration cap; an unconverged root is an error. Default 100.
    pub max_iter: Option<usize>,
    /// Davidson subspace size before a collapse. Default
    /// `max(n_guess + 10·n_roots, 50)`.
    pub max_space: Option<usize>,
    /// Also report transition dipoles and oscillator strengths (CCSD Lambda
    /// and left eigenvectors). Default false.
    pub properties: Option<bool>,
}

impl EomCfg {
    /// The library config; a zero count or a non-positive tolerance is an
    /// error, never a clamp.
    pub fn to_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::eom_ccsd::EomCcsdConfig, String> {
        let d = ferric_cc::eom_ccsd::EomCcsdConfig::default();
        let n_roots = self.n_roots.unwrap_or(d.n_roots);
        if n_roots == 0 {
            return Err("[eom] n_roots must be at least 1".into());
        }
        let conv_tol = self.conv_tol.unwrap_or(d.conv_tol);
        if !(conv_tol.is_finite() && conv_tol > 0.0) {
            return Err(format!("[eom] conv_tol must be positive, got {conv_tol}"));
        }
        let max_iter = self.max_iter.unwrap_or(d.max_iter);
        if max_iter == 0 {
            return Err("[eom] max_iter must be at least 1".into());
        }
        if self.max_space == Some(0) {
            return Err("[eom] max_space must be at least 1".into());
        }
        Ok(ferric_cc::eom_ccsd::EomCcsdConfig {
            n_roots,
            conv_tol,
            max_iter,
            max_space: self.max_space,
            memory_budget_bytes,
            properties: self.properties.unwrap_or(d.properties),
        })
    }
}

/// `[adc2]` — the strict ADC(2) singlet solver, read by
/// `method.kind = "adc2"` only (any other kind refuses the section). The aux
/// basis and the frozen core stay in `[mp2]`.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct Adc2Cfg {
    /// Number of lowest singlet roots. Default 5.
    pub n_roots: Option<usize>,
    /// Davidson residual-norm threshold (Hartree). Default 1e-6.
    pub conv_tol: Option<f64>,
    /// Newton threshold on the change of a root's energy (Hartree). Default
    /// 1e-8.
    pub omega_tol: Option<f64>,
    /// Davidson iteration cap per Newton step. Default 100.
    pub max_iter: Option<usize>,
    /// Newton iteration cap per root; an unconverged root is an error.
    /// Default 30.
    pub max_newton: Option<usize>,
    /// Davidson subspace size before a collapse. Default
    /// `max(n_guess + 10·n_roots, 50)`.
    pub max_space: Option<usize>,
}

impl Adc2Cfg {
    /// The library config; a zero count or a non-positive tolerance is an
    /// error, never a clamp.
    pub fn to_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::adc2::Adc2Config, String> {
        let d = ferric_cc::adc2::Adc2Config::default();
        let count = |key: &str, set: Option<usize>, default: usize| match set {
            Some(0) => Err(format!("[adc2] {key} must be at least 1")),
            _ => Ok(set.unwrap_or(default)),
        };
        let positive = |key: &str, set: Option<f64>, default: f64| match set {
            Some(x) if !(x.is_finite() && x > 0.0) => {
                Err(format!("[adc2] {key} must be positive, got {x}"))
            }
            _ => Ok(set.unwrap_or(default)),
        };
        Ok(ferric_cc::adc2::Adc2Config {
            n_roots: count("n_roots", self.n_roots, d.n_roots)?,
            conv_tol: positive("conv_tol", self.conv_tol, d.conv_tol)?,
            omega_tol: positive("omega_tol", self.omega_tol, d.omega_tol)?,
            max_iter: count("max_iter", self.max_iter, d.max_iter)?,
            max_newton: count("max_newton", self.max_newton, d.max_newton)?,
            max_space: self
                .max_space
                .map(|n| count("max_space", Some(n), n))
                .transpose()?,
            memory_budget_bytes,
        })
    }
}

/// `Serialize` is derived for one reason: [`Mp2Cfg::set_keys`] reads the
/// keys a file actually set from serde's own field table, so the
/// "\[mp2\] key the selected method does not read" refusal of the local
/// correlation path cannot drift from the struct (a hand-kept list would).
#[derive(Deserialize, Serialize, Default, Debug)]
#[serde(deny_unknown_fields)]
pub struct Mp2Cfg {
    /// `[mp2] auxbasis`: bundled RI auxiliary basis for the correlated
    /// methods. Default: the set matched to the orbital basis
    /// (`ferric_scf::scf_jk::defaults::omitted_ri_aux`), or `cc-pvdz-ri`
    /// with a warning where there is none.
    pub auxbasis: Option<String>,
    /// Core orbitals excluded from the correlation treatment: an explicit
    /// count, or `"auto"` for the standard small-core count of this molecule.
    /// Default 0 (all-electron correlation). See `FrozenCore`.
    ///
    /// Shared by the whole MP2 family AND by the CC/double-hybrid methods,
    /// which read this key rather than defining one of their own.
    #[serde(default, skip_serializing)]
    pub frozen_core: FrozenCore,
    // NOTE: `orbital_optimize` used to live here behind `#[allow(dead_code)]`.
    // Nothing ever read it — orbital optimization is selected with
    // `method.kind = "oo-rimp2"`. Setting it did nothing, which silently gave
    // plain RI-MP2 to anyone who expected OO-RI-MP2. Removed rather than wired
    // up: `kind` is already the selector, and with `deny_unknown_fields` the
    // stale key now errors instead of lying.
    /// Range-separation parameter ω in Å⁻¹ (for att-rimp2 and rs-mp2-rpa). Default 0.420.
    pub omega: Option<f64>,
    /// LinLCCD (`kind = "linlccd"`) ladder variant — part of the METHOD, so
    /// it applies to the exact and the local (`[local]`) run alike: `"hh"`
    /// (default, LinLCCD(hh)), `"drivers-only"` (no ladder — reproduces
    /// RI-MP2), or `"full"` (hh + pp ladders, CCD-like VVVV memory). Unknown
    /// values are a hard error ([`Mp2Cfg::linlccd_variant`]), and so is the
    /// key on any other kind.
    pub linlccd_variant: Option<String>,
    /// LinLCCD (`kind = "linlccd"`) integrals: `"ri"` (default, the
    /// closed-shell spin-adapted RI solver under `[mp2] auxbasis`) or
    /// `"exact"` (exact four-centre integrals in spin orbitals, the
    /// reference route; reads no aux basis and has no `[local]` form).
    /// Unknown values are a hard error ([`Mp2Cfg::linlccd_integrals`]), and
    /// so is the key on any other kind.
    pub linlccd_integrals: Option<String>,
    /// κ-regularized MP2 (Lee/Head-Gordon JCTC 2018) for `kind = "rimp2"`:
    /// damps every amplitude by (1 − e^{−κΔ})², κ in inverse Hartree
    /// (κ→∞ recovers plain MP2; the paper's recommended value is ~1.45).
    /// Omitted = plain MP2, byte-identical code path. Validated finite/>0
    /// at the library boundary.
    pub kappa: Option<f64>,
    /// Open-shell reference of the exact `kind = "rimp2"` energy: `"uhf"`
    /// (default) or `"rohf"` (any case). ROHF-MP2 runs on the per-spin
    /// semicanonical orbitals and adds the singles energy
    /// `Σ_σ Σ_ia |f_ia|²/(ε_i − ε_a)`, printed apart from the doubles. An
    /// error on a closed-shell molecule, another kind or another task. Same
    /// as the Python `run_rimp2(reference=)`.
    pub reference: Option<String>,
    /// SCS opposite-spin scaling coefficient.
    pub c_os: Option<f64>,
    /// SCS same-spin scaling coefficient.
    pub c_ss: Option<f64>,
    /// Number of Laplace quadrature points (for laplace-mp2 and laplace-sos-mp2).
    /// Must be one of {3, 5, 7} — `LaplaceQuadrature::new` hard-errors otherwise
    /// rather than silently capping.
    pub n_quad: Option<usize>,
    /// Laplace SOS-MP2 algebra (for `method.kind = "laplace-sos-mp2"`):
    ///
    ///   "mo" (default) — τ-weighted `(P|ia)` amplitudes, `J = B(t)B(t)ᵀ`.
    ///   "ao"           — occupied/virtual pseudo-densities; no MO transform
    ///                    inside the quadrature loop.
    ///   "ao-sparse"    — "ao" with the pseudo-densities restricted to
    ///                    Boys-orbital AO domains; needs `domain_cutoff_bohr`.
    ///                    The cutoff changes the energy only, not the cost.
    ///   "local"        — Boys LMOs x VV-HV localized virtuals; each LMO keeps
    ///                    the virtuals within `domain_cutoff_bohr`. The radius
    ///                    sets the size of the dense Gram GEMM (approximate).
    ///
    /// "mo" and "ao" compute the SAME quantity and agree to round-off (asserted
    /// in `ferric-mp2`'s tests). The AO path is the correctness reference for
    /// the pseudo-density limit — it is dense here, so selecting it is NOT a
    /// scaling win. "ao-sparse" is the one approximate variant; see
    /// `domain_cutoff_bohr` below. Unknown values are a hard error
    /// (`SosFormulation::parse_config_str`).
    ///
    /// Distinct from `formulation`, which selects the rs-mp2-rpa long-range correction.
    pub sos_formulation: Option<String>,
    /// Domain radius in **Bohr** for `sos_formulation = "ao-sparse"` or `"local"`.
    ///
    /// Required by those two formulations and REJECTED by the exact ones —
    /// there is no safe default (the right radius is system- and
    /// basis-dependent) and silently ignoring it on an exact path would run a
    /// different method than the one configured.
    ///
    /// Both are APPROXIMATE and converge to the exact energy as the radius
    /// grows: "ao-sparse" discards AO pairs outside every Boys-orbital domain,
    /// "local" discards localized virtuals farther than the radius from each
    /// Boys orbital.
    pub domain_cutoff_bohr: Option<f64>,
    /// SR-MP2 + LR-RPA formulation (for rs-mp2-rpa):
    ///
    ///   "lr-rings"      (default) — MP2 + LR rings: E_MP2\[Coulomb\] + (E_dRPA\[erf\] − 2·E_OS\[erf\]).
    ///                   Pure-LR rings; mixed SR×LR rings dropped. Cost: 1 dRPA\[erf\] call.
    ///
    ///   "mixed-rings"   — MP2 + LR + mixed rings: E_MP2\[Coulomb\] + ΔdRPA\[Coulomb\] − ΔdRPA\[erfc\].
    ///                   Screens all rings (ΔdRPA\[Coulomb\]), un-screens pure-SR rings
    ///                   (−ΔdRPA\[erfc\]). Adds all mixed SR×LR rings. Cost: 2 dRPA calls.
    ///
    /// Both formulations have the same exact limits: ω→0 ⇒ plain MP2; ω→∞ ⇒ MP2+ΔdRPA\[Coulomb\].
    /// "delta-lr" and "coupled-rings", the earlier names, select the same two.
    pub formulation: Option<String>,
    /// SR-MP2 + LR-RPA range-separation kernel (for rs-mp2-rpa):
    ///
    ///   "erf"  (default) — LR=erf(ωr)/r, SR=erfc(ωr)/r, parameterized by `omega` (Å⁻¹).
    ///   "both"           — `omega_scan` (erf) and `r0_sweep` (terf) in one run: one
    ///                      SCF and one Coulomb stage for both scans.
    ///   "terf"           — tempered Dutoi/Goldey split: LR=terf(r,r0)/r, SR=terfc(r,r0)/r
    ///                      with terf+terfc=Coulomb exactly; parameterized by `r0` (Å).
    ///                      When "terf", `omega` is IGNORED (ω=1/(r0·√2) is derived).
    ///
    /// Same split identity ⇒ same exact limits as erf; only the attenuator SHAPE
    /// differs. terf needs the interpolation tables (FERRIC_TERF_TABLE_DIR).
    pub attenuator: Option<String>,
    /// Range-separation length r0 in **Å**, used ONLY when `attenuator = "terf"`.
    /// The single tempered-split knob; ω is derived (ω = 1/(r0·√2), computed in
    /// Bohr internally — this field is converted Å→Bohr at the CLI boundary,
    /// same convention as `r0_bonded`/`r0_nonbonded` below). Default 1.6828 Å
    /// (= 3.18 Bohr) ⇒ ω ≈ 0.42 Å⁻¹ (the erf operating point). Ignored for erf.
    /// FIXED 2026-07-21: this field used to be Bohr, inconsistent with every
    /// other r0-shaped field in this struct (`r0_bonded`/`r0_nonbonded` below
    /// were always Å) — the mismatch directly caused a unit-conversion bug in
    /// benchmarks/grid/run_grid.py (an Å value fed through a Bohr-assuming
    /// formula, off by a factor of ~1.89).
    pub r0: Option<f64>,
    /// rs-mp2-rpa with `attenuator = "terf"` only: decouple the terf/terfc seam
    /// sharpness ω (**Å⁻¹**) from `r0`. Omitted = the Dutoi curvature link
    /// ω = 1/(r0·√2) (byte-identical to a run without the key). Converted to
    /// Bohr⁻¹ at the CLI boundary, same convention as `omega` and the Python
    /// `run_rs_mp2_rpa(terf_omega=)` kwarg. Must be finite and > 0; an error on
    /// any other kind or attenuator.
    pub terf_omega: Option<f64>,
    /// Sweep several `r0` values (**Å**) in ONE job, reusing a single SCF.
    ///
    /// Only meaningful with `attenuator = "terf"`. When set, `r0` is ignored
    /// and the correlation stage is evaluated once per listed r0, printing a
    /// full result block per point. Values are sorted and de-duplicated.
    ///
    /// This exists because the SCF dominates a single-r0 job at aug-cc-pVQZ:
    /// amortizing it across N points makes an N-point scan roughly N times
    /// cheaper than N separate runs (measured ~5x for a 5-point scan, which is
    /// the difference between a ~4 h and a ~20 h A24 sweep).
    ///
    /// HISTORY worth knowing: an equivalent field existed uncommitted during
    /// the 2026-07-22/23 production sweeps and was lost, which left committed
    /// output data that no committed code could regenerate. That is why this is
    /// a real config field with a regression test rather than a local patch.
    pub r0_sweep: Option<Vec<f64>>,
    /// Evaluate several ω (**Å⁻¹**) in ONE `rs-mp2-rpa` job: the Coulomb pieces
    /// (MP2 and, for `mixed-rings`, the Coulomb dRPA) are built once and each ω adds only
    /// its erf/erfc stage. Exclusive with `omega`, `r0_sweep` and `terf_omega`.
    /// With `attenuator = "terf"` each value is the decoupled seam sharpness
    /// (`terf_omega`) at the fixed `r0`. A result block is printed per
    /// (ω, formulation), ω-major in the order given.
    pub omega_scan: Option<Vec<f64>>,
    /// Several `rs-mp2-rpa` formulations (`"lr-rings"`, `"mixed-rings"`) in
    /// one job; exclusive with `formulation`. Pairs with `omega_scan` or runs
    /// alone at the single `omega`.
    pub formulations: Option<Vec<String>>,
    /// `rs-mp2-rpa` only: which dRPA rings to compute. `"needed"` (default) runs
    /// only the rings the formulations read; `"all"` also runs the Coulomb dRPA
    /// for `lr-rings` and the SR/LR rings for `mixed-rings`, so plain dRPA, the attenuated MP2 and
    /// both formulations come from ONE run (one SCF, one Coulomb stage). The
    /// per-range block printed after the usual lines carries every ring.
    pub rings: Option<String>,
    /// `rs-mp2-rpa`, formulation `"lr-rings"`: compute the long-range numbers
    /// (its dRPA and the second order subtracted from it) in the shells of the
    /// RI set that the long-range interaction needs, to this threshold
    /// (between 0 and 1; a smaller value keeps more). The Coulomb and
    /// short-range MP2 keep the full set. Omitted: the full set everywhere.
    pub lr_aux_threshold: Option<f64>,
    /// `rs-mp2-rpa`, `lr_aux_threshold` set: fit the occupied coefficients of the
    /// long range locally, `[inner, outer]` in Å (whole shells within `inner` of the
    /// orbital's centre, none beyond `outer`). The erf long range and a closed shell only.
    /// With `lr_propagator` the long-range part is faster for straight chains beyond about 24
    /// carbons. Omitted: the global fit.
    pub lr_local_fit: Option<Vec<f64>>,
    /// `rs-mp2-rpa`, with `lr_local_fit`: the long-range dRPA by imaginary time with the
    /// occupied propagator faded over `[inner, outer]` in Å (the local response). Needs
    /// `lr_local_fit`; `[rpa] trunc_thresh` above zero is refused with it (the response does
    /// not truncate). Omitted: the dense response.
    pub lr_propagator: Option<Vec<f64>>,
    /// `drpa` without `[local]`: how the one full-rank energy is evaluated. `"log-det"`
    /// (default), `"laplace"` / `"laplace:N"` (N = 3, 5, 7), `"imaginary-time"` or `"plasmon"`
    /// (small molecules).
    pub rpa_route: Option<String>,
    /// `drpa`, `rpa_route = "imaginary-time"`: fit each localized occupied on the auxiliary
    /// shells near it, `[inner, outer]` in Å. An approximation. Omitted: the global fit.
    pub rpa_local_fit: Option<Vec<f64>>,
    /// `drpa`, with `rpa_local_fit`: fade the occupied propagator over `[inner, outer]` in Å. An
    /// approximation. Omitted: every pair of occupieds.
    pub rpa_propagator: Option<Vec<f64>>,
    /// Bonded (shorter-range) terfc cutoff **r0(1)** in **Å**, used ONLY by
    /// `method.kind = "scs-mp2-2terfc"`. Omitted: 0.75 Å for aug-cc-pVTZ (the
    /// SCS-MP2(2terfc, aTZ) fit, J. Phys. Chem. B 118, 6519 (2014)); any other
    /// basis needs both r0 set (`ferric_mp2::terfc_r0::resolve_scs_2terfc`).
    /// Requires the terfc interpolation tables (`FERRIC_TERF_TABLE_DIR`).
    pub r0_bonded: Option<f64>,
    /// Non-bonded (longer-range) terfc cutoff **r0(2)** in **Å**, used ONLY by
    /// `method.kind = "scs-mp2-2terfc"`. Must be > `r0_bonded`. Omitted: 1.05 Å
    /// for aug-cc-pVTZ only (the aTZ fit). Requires the terfc interpolation tables
    /// (`FERRIC_TERF_TABLE_DIR`).
    pub r0_nonbonded: Option<f64>,

    // ---- MP2-V (`method.kind = "mp2-v"`) -----------------------------------
    // Attenuated MP2 + damped VV10, Goldey/Belzunces/Head-Gordon JCTC 11, 4159
    // (2015). These knobs are deliberately NOT the generic `r0`/`attenuator`
    // fields above: those two belong to `rs-mp2-rpa`, carry different defaults
    // (r0 = 1.6828 Å, attenuator = "erf") and a different meaning for
    // `attenuator` ("erf"/"terf", the *splitter*, vs MP2-V's "terfc"/"erfc",
    // the *short-range operator*). Sharing them would make one TOML key mean
    // two things depending on `method.kind`, which the config-honesty
    // convention forbids.
    /// MP2-V range-separation length r₀ in **Å**. Shared by BOTH halves of
    /// MP2-V: it sets the MP2 attenuation operator AND the VV10 damping factor
    /// `1 − terfc(R, r₀)²` (paper Eq. 11 + p. 4161, "the r0 parameter is shared
    /// with the attenuated short-range MP2 part"). Default **1.00 Å**, the
    /// published MP2-V(terfc, aTZ) value (Table 1 RMSD minimum).
    ///
    /// `b` is NOT independently tunable from this — Table 1's valley runs
    /// (0.85, 8.0) → (1.10, 14.5). Move `mp2v_b` with it or you leave the
    /// fitted valley silently.
    pub mp2v_r0: Option<f64>,
    /// VV10 damping parameter `b`. Default **11.0** (Table 1, the r₀ = 1.00 Å
    /// row). See `mp2v_r0` — these two are correlated, not independent.
    pub mp2v_b: Option<f64>,
    /// VV10 long-range correlation parameter `C`. Default **0.0089** — the
    /// paper FIXED this at the LC-VV10 value rather than fitting it (§3), so
    /// changing it leaves the published parameterization entirely.
    pub mp2v_c: Option<f64>,
    /// Short-range attenuator on the MP2 correlation operator:
    ///
    ///   "terfc" (default) — the published operator (Dutoi/Goldey tempered
    ///                       erfc). Requires the interpolation tables
    ///                       (`FERRIC_TERF_TABLE_DIR`).
    ///   "erfc"            — `erfc(ωr)/r` with ω = 1/(r₀√2). Table-free
    ///                       CONTROL only; the fitted (r₀, b, C) do NOT
    ///                       transfer to it (different tail at matched r₀).
    ///
    /// Unknown values are a hard error.
    pub mp2v_attenuator: Option<String>,
    /// Decoupled terfc seam sharpness ω in **Å⁻¹** (2026-08 modernization;
    /// `Operator::terfc_with_omega`). Omitted = the Dutoi curvature link
    /// ω = 1/(r₀√2), which is the published method and byte-identical to the
    /// pre-decoupling behavior. When set, the SAME (r₀, ω) reaches BOTH halves
    /// of Eq. 11 in lockstep — the MP2 attenuator and the VV10 damping factor
    /// (the library derives the damping's ω from this, so the halves cannot
    /// silently diverge). Terfc-attenuator only: combining it with
    /// `mp2v_attenuator = "erfc"` is a hard error. The published (r₀, b, C)
    /// were fitted at the LINKED width, so any decoupled-ω run is
    /// unparameterized extrapolation until b is refit.
    pub mp2v_omega: Option<f64>,
    /// VV10 short-range damping:
    ///
    ///   "terfc" (default) — `1 − terfc(R, r₀)²`, the published Eq. 11 form,
    ///                       sharing `mp2v_r0`.
    ///   "none"            — bare (ωB97X-V-style) VV10. **NOT the published
    ///                       method**: it double-counts the short-range
    ///                       correlation attenuated MP2 already carries.
    ///                       Offered only so that double-counting is
    ///                       measurable.
    ///
    /// Unknown values are a hard error.
    pub mp2v_vv10_damping: Option<String>,
    /// Radial points in the VV10 nonlocal-correlation grid. Default 50 (ferric's
    /// own NLC grid shape, the same one `ferric_scf`'s KS drivers pass for
    /// HSE06-V). The paper used SG-1, which ferric does not have — a documented
    /// convention mismatch, not a silent one.
    pub mp2v_nlc_n_radial: Option<usize>,
    /// Angular points in the VV10 nonlocal-correlation grid. Default 50.
    /// (Unpruned; `AtomicGridConfig::prune` is deliberately not exposed here
    /// because pruning hard-errors at `n_angular = 50`.)
    pub mp2v_nlc_n_angular: Option<usize>,

    // ---- OO-RI-MP2 (`method.kind = "oo-rimp2"`) ----------------------------
    // Orbital-rotation loop knobs, applied to BOTH the closed-shell
    // (`OoRiMp2Config`) and the open-shell UHF-reference (`UOoRiMp2Config`)
    // paths. Omitted = the library default, which is the same for both. Same
    // four knobs as the Python `run_oo_rimp2(max_iter=, grad_conv=,
    // level_shift=, diis_size=)` kwargs; an error on any other kind.
    /// Maximum orbital-optimization iterations (≥ 1). Default 100.
    pub oo_max_iter: Option<usize>,
    /// Convergence threshold on the orbital-gradient norm (finite, > 0).
    /// Default 1e-4.
    pub oo_grad_conv: Option<f64>,
    /// Level shift (Hartree) on the approximate diagonal orbital Hessian
    /// (finite, ≥ 0). Default 0.1.
    pub oo_level_shift: Option<f64>,
    /// DIIS subspace size for the orbital rotations (≥ 1). Default 6.
    pub oo_diis_size: Option<usize>,

    // ---- att-rimp2 (`method.kind = "att-rimp2"`) ---------------------------
    // Own keys rather than the rs-mp2-rpa `attenuator`/`r0`, for the same
    // reason as the `mp2v_*` block above: there `attenuator` names the range
    // SPLIT ("erf"/"terf") and `r0` defaults to 1.6828 Å; here the operator is
    // the short-range one and the terfc r0 defaults per basis (`ferric_mp2::terfc_r0`). One key must
    // not mean two things depending on `method.kind`.
    /// Short-range operator on the att-rimp2 MP2 correlation (see
    /// `AttRimp2Op`; the SCF stays full Coulomb):
    ///
    ///   "erfc"  (default) — erfc(ωr)/r at ω = `omega` (Å⁻¹).
    ///   "terfc"           — the exact tempered erfc terfc(r, `att_r0`)/r,
    ///                       as the Python `run_terfc_rimp2`. Needs
    ///                       FERRIC_TERF_TABLE_DIR.
    ///
    /// Case-insensitive; anything else is an error, and so is the key on any
    /// kind other than att-rimp2.
    pub att_operator: Option<String>,
    /// terfc cutoff r0 in **Å** for `att_operator = "terfc"` (omitted: the
    /// basis-aware table default of `ferric_mp2::terfc_r0`, e.g. 1.35 for
    /// aug-cc-pVTZ, 1.05 for aug-cc-pVDZ; an untabulated basis is an error).
    /// Must be finite and > 0; an error with the erfc operator.
    pub att_r0: Option<f64>,
    /// Decoupled terfc seam sharpness ω in **Å⁻¹** for
    /// `att_operator = "terfc"` (`Operator::terfc_with_omega`, the same
    /// decoupling as `mp2v_omega`). Omitted = the Dutoi curvature link
    /// ω = 1/(r₀√2) (byte-identical to a run without the key). The sharp
    /// setting measured sparser integrals at r₀ω = 4. Must be finite and
    /// > 0; an error with the erfc operator (use `omega` there).
    pub att_omega: Option<f64>,
    /// Pivoted-Cholesky truncation of the Laplace pseudo-densities for the
    /// omega-RI-CDD route of `laplace-mp2` / `laplace-sos-mp2` (setting it,
    /// or `[ri] metric = "erfc"`, selects that route). `0` (the value
    /// when only `[ri]` is written) keeps every pseudo-MO above roundoff
    /// and equals the MO Laplace energy. Must be finite and >= 0.
    pub cdd_tol: Option<f64>,
    /// Schwarz-type virtual screen of the omega-RI-CDD exchange term
    /// (Glasbrenner, Graf, Ochsenfeld JCTC 16, 6856 (2020): theta_schwarz,
    /// paper value 1e-9). `laplace-mp2` only (SOS-MP2 has no exchange
    /// term). Omitted = 0 = nothing screened. Must be finite and >= 0.
    pub cdd_schwarz_thresh: Option<f64>,
    /// Occupied-pair prescreen of the omega-RI-CDD exchange term (the
    /// paper's theta_ij, value 1e-6). `laplace-mp2` only. Omitted = 0 =
    /// every pair kept. Must be finite and >= 0.
    pub cdd_pair_thresh: Option<f64>,
}

/// The short-range operator `method.kind = "att-rimp2"` attenuates the MP2
/// correlation with (`[mp2] att_operator`). The SCF stays full Coulomb.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttRimp2Op {
    /// `erfc(ωr)/r` at `ω = [mp2] omega` (Å⁻¹, default 0.420):
    /// `ferric_mp2::attenuated::attenuated_ri_mp2`.
    Erfc,
    /// The exact tempered erfc `terfc(r, r0)/r` at `r0 = [mp2] att_r0` (Å,
    /// basis-aware default): `ri_mp2` with `Operator::terfc`, as in the Python
    /// `run_terfc_rimp2`.
    Terfc,
}

/// A `[inner, outer]` key of `[mp2]`, in Å.
fn mp2_window(key: &str, v: &Option<Vec<f64>>) -> Result<Option<(f64, f64)>, String> {
    match v.as_deref() {
        None => Ok(None),
        Some(&[a, b]) => Ok(Some((a, b))),
        Some(_) => Err(format!(
            "[mp2] {key} takes two numbers, [inner, outer] in Å"
        )),
    }
}

impl Mp2Cfg {
    /// `[mp2] omega`, Å⁻¹ (default 0.420).
    pub fn omega_per_angstrom(&self) -> f64 {
        self.omega.unwrap_or(DEFAULT_OMEGA_PER_ANGSTROM)
    }

    /// `[mp2] n_quad`, the Laplace points (default 7).
    pub fn laplace_points(&self) -> usize {
        self.n_quad.unwrap_or(DEFAULT_LAPLACE_POINTS)
    }

    /// The `rs-mp2-rpa` formulations of the run: `[mp2] formulations`, or the
    /// single `formulation` (default `"lr-rings"`). Never empty: an
    /// empty list and an unknown name are errors.
    pub fn rs_formulations(&self) -> Result<Vec<ferric_rpa::RsMp2RpaFormulation>, String> {
        use ferric_rpa::RsMp2RpaFormulation as Form;
        let parse = |key: &str, f: &str| Form::parse(f).map_err(|e| format!("[mp2] {key}: {e}"));
        match (&self.formulations, &self.formulation) {
            (Some(fs), _) if fs.is_empty() => {
                Err("[mp2] formulations must not be empty".to_string())
            }
            (Some(fs), _) => fs.iter().map(|f| parse("formulations", f)).collect(),
            (None, Some(f)) => Ok(vec![parse("formulation", f)?]),
            (None, None) => Ok(vec![Form::default()]),
        }
    }

    /// `[mp2] attenuator` as written (default `"erf"`).
    pub fn attenuator_name(&self) -> &str {
        self.attenuator.as_deref().unwrap_or("erf")
    }

    /// `[mp2] attenuator = "both"`: an erf omega_scan and a terf r0_sweep in
    /// one rs-mp2-rpa run.
    fn is_both_attenuator(&self) -> bool {
        self.attenuator.as_deref() == Some("both")
    }

    /// `attenuator = "both"` needs both of its point lists.
    fn validate_both_attenuator(&self) -> Result<(), String> {
        if self.is_both_attenuator() && (self.omega_scan.is_none() || self.r0_sweep.is_none()) {
            return Err(
                "[mp2] attenuator = \"both\" needs omega_scan (erf ω, Å⁻¹) and \
                        r0_sweep (terf r0, Å)"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// `[mp2] omega_scan` / `formulations` (rs-mp2-rpa multi-point run): read by
    /// `method.kind = "rs-mp2-rpa"` only, and exclusive with the single-point
    /// keys they replace. Unknown names, duplicates, empty lists and
    /// non-positive ω are errors, never silently dropped.
    pub fn validate_rs_scan_keys(&self, kind: &str) -> Result<(), String> {
        self.validate_both_attenuator()?;
        if self.omega_scan.is_none() && self.formulations.is_none() {
            return Ok(());
        }
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] omega_scan / formulations are read by method.kind = \"rs-mp2-rpa\" \
                 only; kind = \"{kind}\" would silently ignore them"
            ));
        }
        if let Some(ws) = &self.omega_scan {
            if ws.is_empty() || ws.iter().any(|w| !(w.is_finite() && *w > 0.0)) {
                return Err(format!(
                    "[mp2] omega_scan must be a non-empty list of finite ω > 0 (Å⁻¹), got {ws:?}"
                ));
            }
            // attenuator = "both": omega_scan is the erf scan and r0_sweep the
            // terf scan of one combined run.
            for (key, set) in [
                ("omega", self.omega.is_some()),
                (
                    "r0_sweep",
                    self.r0_sweep.is_some() && !self.is_both_attenuator(),
                ),
                ("terf_omega", self.terf_omega.is_some()),
            ] {
                if set {
                    return Err(format!(
                        "[mp2] omega_scan and {key} are mutually exclusive (omega_scan \
                         replaces the single ω; with attenuator = \"terf\" its values \
                         are the seam sharpness at the fixed r0)"
                    ));
                }
            }
        }
        if self.formulations.is_some() {
            if self.formulation.is_some() {
                return Err("[mp2] formulations and formulation are mutually exclusive".to_string());
            }
            let forms = self.rs_formulations()?;
            for (i, f) in forms.iter().enumerate() {
                if forms[..i].contains(f) {
                    return Err(format!("[mp2] formulations lists \"{}\" twice", f.name()));
                }
            }
        }
        Ok(())
    }

    /// `[mp2] rings`: read by `method.kind = "rs-mp2-rpa"` only; `"needed"` or
    /// `"all"`.
    pub fn validate_rs_rings(&self, kind: &str) -> Result<(), String> {
        let Some(r) = &self.rings else {
            return Ok(());
        };
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] rings is read by method.kind = \"rs-mp2-rpa\" only; \
                 kind = \"{kind}\" would silently ignore it"
            ));
        }
        match r.as_str() {
            "needed" | "all" => Ok(()),
            other => Err(format!(
                "[mp2] rings: unknown \"{other}\"; expected \"needed\" or \"all\""
            )),
        }
    }

    /// What `[local] subtraction = "matched"` does not run, by key.
    pub(super) fn validate_matched_subtraction(&self) -> Result<(), String> {
        let bad = if self.rs_formulations()? != [ferric_rpa::RsMp2RpaFormulation::LrRings] {
            "formulation = \"mixed-rings\": the matched subtraction belongs to \"lr-rings\""
        } else if self.rs_rings() == ferric_rpa::RingSelection::All {
            "rings = \"all\": only the long-range ring is computed"
        } else if self.r0_sweep.is_some() || self.attenuator_name() == "both" {
            "r0_sweep or attenuator = \"both\": one point per run"
        } else {
            return Ok(());
        };
        Err(format!(
            "[local] subtraction = \"matched\" does not take [mp2] {bad}"
        ))
    }

    /// `[mp2] lr_aux_threshold`: read by `method.kind = "rs-mp2-rpa"` with
    /// formulation `"lr-rings"` alone, and a usable threshold.
    pub fn validate_lr_aux(&self, kind: &str) -> Result<(), String> {
        self.lr_local(kind)?;
        let Some(threshold) = self.lr_aux_threshold else {
            return Ok(());
        };
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] lr_aux_threshold is read by method.kind = \"rs-mp2-rpa\" only; \
                 kind = \"{kind}\" would silently ignore it"
            ));
        }
        if self.rs_formulations()? != [ferric_rpa::RsMp2RpaFormulation::LrRings] {
            return Err(
                "[mp2] lr_aux_threshold belongs to formulation \"lr-rings\": \"mixed-rings\" \
                 has no long-range ring to compute in a smaller set"
                    .to_string(),
            );
        }
        ferric_integrals::long_range_aux::check_threshold(threshold)
            .map_err(|e| format!("[mp2] {e}"))
    }

    /// `[mp2] rpa_route` with its windows, checked.
    pub fn full_rank_rpa(
        &self,
    ) -> Result<
        (
            ferric_rpa::rpa_route::RpaRoute,
            ferric_rpa::imaginary_time::ImaginaryTime,
        ),
        String,
    > {
        use ferric_rpa::rpa_route::RpaRoute;
        let route = self
            .rpa_route
            .as_deref()
            .map_or(Ok(RpaRoute::default()), RpaRoute::parse)
            .map_err(|e| format!("[mp2] rpa_route: {e}"))?;
        let windows = ferric_rpa::imaginary_time::ImaginaryTime {
            local_fit: mp2_window("rpa_local_fit", &self.rpa_local_fit)?,
            propagator: mp2_window("rpa_propagator", &self.rpa_propagator)?,
        };
        if route != RpaRoute::ImaginaryTime && windows != Default::default() {
            return Err(format!(
                "[mp2] rpa_local_fit and rpa_propagator are windows of rpa_route = \
                 \"imaginary-time\"; rpa_route = \"{}\" does not read them",
                route.label()
            ));
        }
        windows
            .validate()
            .map_err(|e| format!("[mp2] rpa_local_fit, rpa_propagator: {e}"))?;
        Ok((route, windows))
    }

    /// Whether any of the keys of the local long range is set.
    pub fn lr_local_set(&self) -> bool {
        self.lr_local_fit.is_some() || self.lr_propagator.is_some()
    }

    /// `[mp2] lr_local_fit` and `lr_propagator` as the setting of the run: read by
    /// `rs-mp2-rpa` only, the fit needs `lr_aux_threshold`, the response needs the fit.
    pub fn lr_local(
        &self,
        kind: &str,
    ) -> Result<Option<ferric_rpa::lr_local_fit::LrLocalFit>, String> {
        if !self.lr_local_set() {
            return Ok(None);
        }
        if kind != "rs-mp2-rpa" {
            return Err(format!(
                "[mp2] lr_local_fit and lr_propagator are read by method.kind = \
                 \"rs-mp2-rpa\" only; kind = \"{kind}\" would silently ignore them"
            ));
        }
        let response = mp2_window("lr_propagator", &self.lr_propagator)?
            .map(|propagator| ferric_rpa::lr_local_response::LrLocalResponse { propagator });
        let Some((inner, outer)) = mp2_window("lr_local_fit", &self.lr_local_fit)? else {
            return Err(
                "[mp2] lr_propagator needs lr_local_fit: the local response reads the \
                 local fit"
                    .to_string(),
            );
        };
        if self.lr_aux_threshold.is_none() {
            return Err(
                "[mp2] lr_local_fit is fitted in the small set: set lr_aux_threshold".to_string(),
            );
        }
        let fit = ferric_rpa::lr_local_fit::LrLocalFit {
            inner,
            outer,
            response,
        };
        fit.validate().map_err(|e| format!("[mp2] {e}"))?;
        Ok(Some(fit))
    }

    /// The parsed `[mp2] rings` (validated by [`Mp2Cfg::validate_rs_rings`]).
    pub fn rs_rings(&self) -> ferric_rpa::RingSelection {
        match self.rings.as_deref() {
            Some("all") => ferric_rpa::RingSelection::All,
            _ => ferric_rpa::RingSelection::Needed,
        }
    }

    /// The `att-rimp2` short-range operator (`att_operator`), strictly parsed
    /// and checked against the keys only one operator reads: `att_r0` with
    /// erfc and `omega` with terfc are errors (each would be silently
    /// ignored). The rs-mp2-rpa keys `attenuator`/`r0`/`r0_sweep` are refused
    /// with a pointer to the att-rimp2 keys.
    pub fn att_rimp2_op(&self) -> Result<AttRimp2Op, String> {
        if self.attenuator.is_some() || self.r0.is_some() || self.r0_sweep.is_some() {
            return Err(
                "[mp2] attenuator / r0 / r0_sweep are the rs-mp2-rpa range-split \
                        keys and are not read by method.kind = \"att-rimp2\"; use \
                        att_operator = \"erfc\" | \"terfc\" and att_r0 (Å, terfc only)"
                    .to_string(),
            );
        }
        let op = match self
            .att_operator
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("erfc") => AttRimp2Op::Erfc,
            Some("terfc") => AttRimp2Op::Terfc,
            Some(other) => {
                return Err(format!(
                    "[mp2] att_operator: unknown value \"{other}\"; expected \"erfc\" \
                     (default) or \"terfc\""
                ))
            }
        };
        self.check_att_key_combination(op).map(|()| op)
    }

    /// Refuse the att-rimp2 key combinations that would be silently ignored
    /// (or are out of range) for the already-parsed operator.
    fn check_att_key_combination(&self, op: AttRimp2Op) -> Result<(), String> {
        match (op, self.att_r0) {
            (AttRimp2Op::Erfc, _) if self.att_omega.is_some() => Err(
                "[mp2] att_omega is the decoupled terfc seam sharpness and is not read by \
                 att-rimp2's default erfc operator (whose sharpness is omega); set \
                 att_operator = \"terfc\" or remove att_omega"
                    .to_string(),
            ),
            (AttRimp2Op::Terfc, _)
                if self.att_omega.is_some_and(|w| !(w.is_finite() && w > 0.0)) =>
            {
                Err(format!(
                    "[mp2] att_omega must be finite and > 0 (Å⁻¹), got {}",
                    self.att_omega.unwrap_or(f64::NAN)
                ))
            }
            (AttRimp2Op::Erfc, Some(_)) => Err(
                "[mp2] att_r0 is the terfc cutoff and is not read by att-rimp2's default \
                 erfc operator (which uses omega); set att_operator = \"terfc\" or remove \
                 att_r0"
                    .to_string(),
            ),
            (AttRimp2Op::Terfc, _) if self.omega.is_some() => Err(
                "[mp2] omega is not read by att-rimp2 with att_operator = \"terfc\" (its \
                 sharpness is derived from att_r0, or set decoupled by att_omega); remove omega"
                    .to_string(),
            ),
            (AttRimp2Op::Terfc, Some(r0)) if !(r0.is_finite() && r0 > 0.0) => {
                Err(format!("[mp2] att_r0 must be finite and > 0 (Å), got {r0}"))
            }
            _ => Ok(()),
        }
    }

    /// The correlation `Operator` an `att-rimp2` run attenuates with, built
    /// from the strictly validated `att_operator` / `omega` / `att_r0` /
    /// `att_omega` keys ([`Mp2Cfg::att_rimp2_op`] has already refused the
    /// combinations that would be silently ignored). Å and Å⁻¹ at the TOML
    /// boundary, Bohr in the operator. The SCF operator is NOT this one.
    ///
    /// With `att_operator = "terfc"` and no `att_r0`, `r0` is the basis-aware
    /// default of [`ferric_mp2::terfc_r0`] for `basis`; an untabulated basis
    /// is an error.
    pub fn att_rimp2_operator(
        &self,
        basis: &str,
    ) -> Result<ferric_integrals::operator::Operator, String> {
        use ferric_integrals::operator::Operator;
        let ang_to_bohr = ferric_core::units::ANGSTROM_TO_BOHR;
        // Å⁻¹ -> Bohr⁻¹ multiplies by BOHR_TO_ANGSTROM (Å per Bohr).
        let inv_ang_to_inv_bohr = ferric_core::units::BOHR_TO_ANGSTROM;
        Ok(match self.att_rimp2_op()? {
            AttRimp2Op::Erfc => Operator::erfc(self.omega_per_angstrom() * inv_ang_to_inv_bohr),
            AttRimp2Op::Terfc => {
                let r0 = self.att_terfc_r0(basis)?.r0_angstrom * ang_to_bohr;
                match self.att_omega {
                    None => Operator::terfc(r0),
                    Some(w) => Operator::terfc_with_omega(r0, w * inv_ang_to_inv_bohr),
                }
            }
        })
    }

    /// The terfc `r0` for `basis`: `[mp2] att_r0` when set, else the table
    /// default (`note` carries the line to print), else an error.
    pub fn att_terfc_r0(
        &self,
        basis: &str,
    ) -> Result<ferric_mp2::terfc_r0::ResolvedTerfcR0, String> {
        ferric_mp2::terfc_r0::resolve_terfc_r0(basis, self.att_r0)
            .map_err(|e| format!("[mp2] att_r0: {e}"))
    }

    /// True when any `oo_*` orbital-optimization key is set.
    pub fn sets_oo_keys(&self) -> bool {
        self.oo_max_iter.is_some()
            || self.oo_grad_conv.is_some()
            || self.oo_level_shift.is_some()
            || self.oo_diis_size.is_some()
    }

    /// Range checks on the `oo_*` keys (the kind check is
    /// [`Config::validate_cli_wired_keys`](super::Config::validate_cli_wired_keys)'s).
    pub(super) fn validate_oo_keys(&self) -> Result<(), String> {
        if self.oo_max_iter == Some(0) {
            return Err("[mp2] oo_max_iter must be >= 1".to_string());
        }
        if self.oo_diis_size == Some(0) {
            return Err("[mp2] oo_diis_size must be >= 1".to_string());
        }
        if let Some(g) = self.oo_grad_conv {
            if !(g.is_finite() && g > 0.0) {
                return Err(format!(
                    "[mp2] oo_grad_conv must be finite and > 0, got {g}"
                ));
            }
        }
        if let Some(ls) = self.oo_level_shift {
            if !(ls.is_finite() && ls >= 0.0) {
                return Err(format!(
                    "[mp2] oo_level_shift must be finite and >= 0 (Hartree), got {ls}"
                ));
            }
        }
        Ok(())
    }

    /// `[mp2] linlccd_variant` for `kind = "linlccd"`, parsed strictly by the
    /// shared [`ferric_cc::linlccd::LadderVariant::parse_config_str`]:
    /// `"hh"` (default), `"drivers-only"`, `"full"`. Anything else is an
    /// error listing the valid spellings, never a silent default.
    pub fn linlccd_variant(&self) -> Result<ferric_cc::linlccd::LadderVariant, String> {
        match self.linlccd_variant.as_deref() {
            None => Ok(ferric_cc::linlccd::LadderVariant::Hh),
            Some(s) => ferric_cc::linlccd::LadderVariant::parse_config_str(s)
                .map_err(|e| format!("[mp2] linlccd_variant: {e}")),
        }
    }

    /// `[mp2] linlccd_integrals` for `kind = "linlccd"`, parsed strictly by
    /// the shared [`ferric_cc::linlccd::LinLccdIntegrals::parse_config_str`]:
    /// `"ri"` (default) or `"exact"`.
    pub fn linlccd_integrals(&self) -> Result<ferric_cc::linlccd::LinLccdIntegrals, String> {
        match self.linlccd_integrals.as_deref() {
            None => Ok(ferric_cc::linlccd::LinLccdIntegrals::Ri),
            Some(s) => ferric_cc::linlccd::LinLccdIntegrals::parse_config_str(s)
                .map_err(|e| format!("[mp2] linlccd_integrals: {e}")),
        }
    }

    /// The `[mp2]` keys this file SET, read from serde's own view of the
    /// struct (a key is set when it serializes at all: `toml` skips `None`
    /// fields and, unlike `serde_json`, keeps a non-finite float such as
    /// `nan`/`inf` instead of mapping it to null). `frozen_core` is never
    /// listed: every correlated kind reads it.
    pub fn set_keys(&self) -> Vec<String> {
        section_keys_set(self)
    }

    /// Build the MP2-V (`method.kind = "mp2-v"`) library config from the
    /// `mp2v_*` keys, starting from the published MP2-V(terfc, aTZ)
    /// parameterization and overriding only what the TOML actually set.
    ///
    /// Every string knob parses strictly (unknown values are a hard error, per
    /// the config-honesty convention). `r0` is Å at the CLI boundary and
    /// converted to Bohr here, the same way `r0_bonded`/`r0_nonbonded` are —
    /// and when it is set, the VV10 damping's r₀ is moved with it via
    /// `from_r0_angstrom`, so the two halves of Eq. 11 cannot silently diverge.
    ///
    /// `frozen_core` and `memory_budget_bytes` come from the shared `[mp2]
    /// frozen_core` key and `[memory]`, matching every other MP2-family method.
    /// `mol` is needed only to resolve a `frozen_core = "auto"` against this
    /// molecule (see `FrozenCore::resolve`).
    pub fn build_att_vv10_config(
        &self,
        mol: &Molecule,
        budget_bytes: Option<usize>,
    ) -> Result<ferric_mp2::att_vv10::AttVv10Config, String> {
        let mut cfg = self.att_vv10_parameters()?;
        cfg.frozen_core = self.frozen_core.resolve(mol);
        cfg.memory_budget_bytes = budget_bytes;
        Ok(cfg)
    }

    /// The `mp2v_*` keys of [`Self::build_att_vv10_config`].
    pub fn att_vv10_parameters(&self) -> Result<ferric_mp2::att_vv10::AttVv10Config, String> {
        use ferric_dft::grid::AtomicGridConfig;
        use ferric_dft::vv10::Vv10Damping;
        use ferric_mp2::att_vv10::{AttVv10Attenuator, AttVv10Config};

        // Start from the published parameterization: r0 = 1.00 A, b = 11.0,
        // C = 0.0089, terfc attenuator, terfc-damped VV10.
        let mut cfg = AttVv10Config::mp2_v_terfc_atz();

        cfg.attenuator = match self
            .mp2v_attenuator
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
        {
            None => cfg.attenuator,
            Some(ref s) if s == "terfc" => AttVv10Attenuator::Terfc,
            Some(ref s) if s == "erfc" => AttVv10Attenuator::Erfc,
            Some(other) => {
                return Err(format!(
                    "[mp2] mp2v_attenuator: unknown value \"{other}\"; expected \"terfc\" (published) or \"erfc\" (control)"
                ))
            }
        };

        // Set the damping BEFORE r0, so `from_r0_angstrom` (which only syncs a
        // Terfc damping) sees the final variant.
        cfg.vv10_damping = match self
            .mp2v_vv10_damping
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
        {
            None => cfg.vv10_damping,
            Some(ref s) if s == "terfc" => Vv10Damping::Terfc {
                r0_bohr: cfg.r0_bohr,
                // The seam sharpness is derived from `cfg.omega` at evaluation
                // time (`effective_vv10_damping`), so `mp2v_omega` need not —
                // and must not — be duplicated here.
                omega_bohr_inv: None,
            },
            Some(ref s) if s == "none" => Vv10Damping::None,
            Some(other) => {
                return Err(format!(
                    "[mp2] mp2v_vv10_damping: unknown value \"{other}\"; expected \"terfc\" (published, Eq. 11) or \"none\" (bare VV10, double-counts short range)"
                ))
            }
        };

        if let Some(r0_ang) = self.mp2v_r0 {
            // `is_finite()` already rejects NaN/inf, so a plain `<= 0.0`
            // suffices here and reads better than the negated comparison.
            if !r0_ang.is_finite() || r0_ang <= 0.0 {
                return Err(format!(
                    "[mp2] mp2v_r0 must be finite and > 0 (got {r0_ang} A)"
                ));
            }
            // Keeps the VV10 damping r0 in lockstep with the MP2 r0.
            cfg = cfg.from_r0_angstrom(r0_ang);
        }
        if let Some(b) = self.mp2v_b {
            if !b.is_finite() {
                return Err(format!("[mp2] mp2v_b must be finite (got {b})"));
            }
            cfg.vv10.b = b;
        }
        if let Some(c) = self.mp2v_c {
            if !c.is_finite() {
                return Err(format!("[mp2] mp2v_c must be finite (got {c})"));
            }
            cfg.vv10.c = c;
        }

        if let Some(w_ang) = self.mp2v_omega {
            if !w_ang.is_finite() || w_ang <= 0.0 {
                return Err(format!(
                    "[mp2] mp2v_omega must be finite and > 0 (got {w_ang} A^-1); omit it for \
                     the curvature-linked width 1/(r0*sqrt(2))"
                ));
            }
            if cfg.attenuator == AttVv10Attenuator::Erfc {
                return Err(
                    "[mp2] mp2v_omega applies to the terfc attenuator only; the erfc \
                     control's width is 1/(r0*sqrt(2)) by definition. Drop mp2v_omega or set \
                     mp2v_attenuator = \"terfc\"."
                        .to_string(),
                );
            }
            // Å⁻¹ at the TOML boundary (like `omega`/`terf_omega` elsewhere),
            // Bohr⁻¹ internally.
            cfg.omega = Some(w_ang * ferric_core::units::BOHR_INV_PER_ANG_INV);
        }

        let n_radial = self.mp2v_nlc_n_radial.unwrap_or(cfg.nlc_grid.n_radial);
        let n_angular = self.mp2v_nlc_n_angular.unwrap_or(cfg.nlc_grid.n_angular);
        if n_radial == 0 || n_angular == 0 {
            return Err(format!(
                "[mp2] mp2v_nlc_n_radial/mp2v_nlc_n_angular must be > 0 (got {n_radial}x{n_angular})"
            ));
        }
        cfg.nlc_grid = AtomicGridConfig {
            n_radial,
            n_angular,
            // Deliberately unpruned: `PruneScheme::NwchemLike` hard-errors at
            // n_angular = 50, which is this grid's default.
            prune: None,
            weight_cut: None,
            partition: ferric_dft::becke::PartitionScheme::Becke,
        };
        Ok(cfg)
    }
}

impl Mp2Cfg {
    /// Parse `[mp2] reference`; unset is UHF.
    pub fn parse_reference(&self) -> Result<OpenShellReference, String> {
        OpenShellReference::parse("[mp2] reference", self.reference.as_deref())
    }
}
