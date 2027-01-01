//! The model certificate of an amplitude-threshold local MP2 result: what
//! was computed (scheme, threshold, maps, precision, solver state), how far
//! the result is validated, and every way this run sits outside the
//! measured record. CLI JSON (`"local"`) and Python (`result.local`) both
//! serialize [`fields`](crate::lmp2_certificate::Lmp2Certificate::fields),
//! so the two surfaces cannot drift; each adds the build commit/dirty flag
//! (the library does not link `ferric-build-info`).
//!
//! The ε-trust line quotes the MEASURED local-error record (C4/cc-pVDZ and
//! C8 at ε = 1e-3, Coulomb operator; the error falls faster than ε). It is a record of
//! measurements on n-alkanes, not a bound, and it was measured for the
//! Coulomb operator only: a run on any other operator (`att-rimp2`, erfc)
//! gets the same table plus an explicit caveat and warning.

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::{Operator, OperatorKind};
use ferric_mo::localize::OccupiedScheme;
use ferric_scf::certificate::operator_label;

use crate::cutoff::SWITCH_RATIO_DEFAULT;
use crate::lmp2_amplitude::{
    AmplitudeLmp2Config, AmplitudeLmp2Result, CgRtolOutcome, CgRtolSource,
    LMP2_CG_ENERGY_ERROR_TARGET,
};
use crate::lmp2_direct::{DirectConfig, DirectStats};

/// Largest ε whose MEASURED recovery is comparable to ORCA DLPNO-MP2
/// NormalPNO (C4/cc-pVDZ: 99.9995% at 1e-5 vs NormalPNO's 99.96-99.98%).
/// One system, one basis, no independent finite-ε reference: a comparison
/// point, NOT a validated range (the name is kept for API stability).
pub const VALIDATED_EPS_MAX: f64 = 1e-5;

/// Heuristic "alkane-like 1-D" cut on √(λ₂/λ₁) of the unweighted atomic
/// gyration tensor. Chosen so the measured n-alkane series passes (C4 0.48,
/// C8 0.28, C20 0.12) and benzene (1.00) does not. A shape label, not a
/// locality measure.
pub const ONE_D_RATIO_MAX: f64 = 0.5;

/// Smallest orbital-basis primitive exponent below which the basis counts
/// as diffuse. The measured record is 6-31G / cc-pVDZ (smallest exponents
/// ~0.12-0.17 for H/C); aug-cc-pVDZ (0.03-0.05) is flagged.
pub const DIFFUSE_EXPONENT_MIN: f64 = 0.08;

/// The measured C4/cc-pVDZ recovery of the canonical DF-MP2 correlation
/// energy (all electrons, in core, the defaults: λ-Boys λ = 10, the
/// Fock-propagated screen κ = 1 and the smooth cutoff, `switch_ratio` 2), as
/// (ε, percent as recorded; measured 2026-12-26 by
/// `tests/validation_lmp2_amplitude.rs`). The sharp mask (`switch_ratio` 1)
/// recovers 99.99896 / 99.8919 / 96.6138.
pub const MEASURED_RECOVERY_C4: [(f64, &str); 3] =
    [(1e-5, "99.99952"), (1e-4, "99.9304"), (1e-3, "97.4001")];

/// The measured C8 recovery at ε = 1e-3 (the size trend: it LOSES more
/// than C4 at the same ε), as (ε, percent as recorded). In core, the
/// defaults of [`MEASURED_RECOVERY_C4`]; the sharp mask recovers 95.60.
pub const MEASURED_RECOVERY_C8: (f64, &str) = (1e-3, "96.45");

/// Log-log slope of the C4 lost fraction per decade of ε, from
/// [`MEASURED_RECOVERY_C4`]: 0.00048% -> 0.0696% -> 2.5999% lost gives
/// 2.16 and 1.57, i.e. ~1.9 (superlinear; 2.02 and 1.50 with the sharp mask).
pub const MEASURED_SLOPE_C4: &str = "~1.9 (2.16, 1.57)";

/// The integral-direct locality maps of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct DirectMaps {
    /// [`DirectConfig::aux_radius_bohr`] (Bohr).
    pub aux_radius: f64,
    /// [`DirectConfig::virt_radius_bohr`] (Bohr); `None` keeps all virtuals.
    pub virt_radius: Option<f64>,
    /// [`DirectConfig::ao_tail`].
    pub ao_tail: f64,
    /// [`DirectConfig::schwarz_skip`].
    pub schwarz_skip: f64,
    /// [`DirectConfig::batch_merge`].
    pub batch_merge: usize,
    /// [`DirectConfig::eri3_pass`], in its user-facing spelling.
    pub eri3_pass: &'static str,
    /// [`DirectConfig::virt_schwarz_kappa`].
    pub virt_schwarz_kappa: Option<f64>,
    /// [`DirectConfig::exact_gate`].
    pub exact_gate: bool,
}

impl From<&DirectConfig> for DirectMaps {
    fn from(d: &DirectConfig) -> Self {
        Self {
            aux_radius: d.aux_radius_bohr,
            virt_radius: d.virt_radius_bohr,
            ao_tail: d.ao_tail,
            schwarz_skip: d.schwarz_skip,
            batch_merge: d.batch_merge,
            eri3_pass: d.eri3_pass.as_config_str(),
            virt_schwarz_kappa: d.virt_schwarz_kappa,
            exact_gate: d.exact_gate,
        }
    }
}

/// The local fits and the passes over the integrals of an integral-direct run (from
/// [`DirectStats`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairFitCounters {
    /// [`DirectStats::n_fit_solves`].
    pub n_fit_solves: usize,
    /// [`DirectStats::fit_bytes`] and [`DirectStats::fits_kept`].
    pub fits: (usize, bool),
    /// [`DirectStats::n_strip_passes`] and [`DirectStats::strips_on_disk`].
    pub strips: (usize, bool),
}

impl PairFitCounters {
    fn fields(&self) -> Vec<(&'static str, CertValue)> {
        use CertValue as V;
        vec![
            ("n_fit_solves", V::Usize(self.n_fit_solves)),
            ("fit_bytes", V::Usize(self.fits.0)),
            ("fits_kept", V::Bool(self.fits.1)),
            ("n_strip_passes", V::Usize(self.strips.0)),
            ("strips_on_disk", V::Bool(self.strips.1)),
        ]
    }
}

impl From<&DirectStats> for PairFitCounters {
    fn from(st: &DirectStats) -> Self {
        Self {
            n_fit_solves: st.n_fit_solves,
            fits: (st.fit_bytes, st.fits_kept),
            strips: (st.n_strip_passes, st.strips_on_disk),
        }
    }
}

/// Geometry/basis classification the out-of-range warnings use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SystemShape {
    /// √(λ₂/λ₁) of the atomic gyration tensor (0 for a single atom).
    pub gyration_ratio: f64,
    /// Smallest primitive exponent of the orbital basis over the molecule.
    pub min_exponent: f64,
}

impl SystemShape {
    /// Classify `mol` (gyration ratio of its atom positions) and `obs_bs`
    /// (smallest primitive exponent over the elements present).
    pub fn new(mol: &Molecule, obs_bs: &BasisSet) -> Self {
        Self {
            gyration_ratio: gyration_ratio(mol),
            min_exponent: min_exponent(mol, obs_bs),
        }
    }

    /// `gyration_ratio <= ONE_D_RATIO_MAX`: the alkane-like 1-D shape label.
    pub fn one_d(&self) -> bool {
        self.gyration_ratio <= ONE_D_RATIO_MAX
    }

    /// `min_exponent < DIFFUSE_EXPONENT_MIN`: the basis counts as diffuse.
    pub fn diffuse(&self) -> bool {
        self.min_exponent < DIFFUSE_EXPONENT_MIN
    }
}

fn gyration_ratio(mol: &Molecule) -> f64 {
    use ndarray_linalg::Eigh;
    let n = mol.atoms.len();
    if n < 2 {
        return 0.0;
    }
    let mut x = ndarray::Array2::from_shape_fn((n, 3), |(i, k)| {
        let a = &mol.atoms[i];
        [a.x, a.y, a.zpos][k]
    });
    let mean = x.mean_axis(ndarray::Axis(0)).expect("n >= 2 rows");
    x -= &mean;
    let g = x.t().dot(&x) / n as f64;
    match g.eigh(ndarray_linalg::UPLO::Lower) {
        Ok((w, _)) if w[2] > 0.0 => (w[1].max(0.0) / w[2]).sqrt(),
        _ => 0.0,
    }
}

fn min_exponent(mol: &Molecule, obs_bs: &BasisSet) -> f64 {
    mol.atoms
        .iter()
        .filter_map(|a| obs_bs.for_element(a.z))
        .flat_map(|shells| shells.iter().flat_map(|s| s.exponents.iter().copied()))
        .fold(f64::INFINITY, f64::min)
}

/// One certificate value, typed for both serializers.
#[derive(Debug, Clone, PartialEq)]
pub enum CertValue {
    /// Absent value (JSON `null`, Python `None`).
    Null,
    /// Boolean.
    Bool(bool),
    /// Non-negative integer (counts, byte sizes).
    Usize(usize),
    /// Floating-point value.
    F64(f64),
    /// String.
    Str(String),
    /// List of strings (the warning lists).
    StrList(Vec<String>),
    /// Nested key/value entries, in serialization order.
    Map(Vec<(&'static str, CertValue)>),
}

impl From<Option<f64>> for CertValue {
    fn from(v: Option<f64>) -> Self {
        v.map_or(CertValue::Null, CertValue::F64)
    }
}

/// The certificate itself; see the module doc.
#[derive(Debug, Clone, PartialEq)]
pub struct Lmp2Certificate {
    /// Local scheme name; always `"amplitude-threshold"`.
    pub scheme: &'static str,
    /// The amplitude threshold ε of the run.
    pub eps: f64,
    /// Width of its smooth cutoff ([`crate::cutoff`]); 1 is the sharp mask.
    pub switch_ratio: f64,
    /// [`AmplitudeLmp2Result::keep_fraction`].
    pub keep_fraction: f64,
    /// [`AmplitudeLmp2Result::pair_fraction`].
    pub pair_fraction: f64,
    /// [`AmplitudeLmp2Result::n_pairs_gated`].
    pub n_pairs_gated: usize,
    /// [`AmplitudeLmp2Config::pair_gate_cal`]; `None` when the gate is off.
    pub gate_cal: Option<f64>,
    /// [`AmplitudeLmp2Config::fock_screen`] (κ); `None` when the screen is off.
    pub fock_screen: Option<f64>,
    /// Whether the run used the integral-direct assembly.
    pub integral_direct: bool,
    /// `None` on the in-core (global-B) path.
    pub maps: Option<DirectMaps>,
    /// Stage-5 counters; `None` on the in-core path (set by
    /// [`Lmp2Certificate::with_direct_stats`]).
    pub pair_fit: Option<PairFitCounters>,
    /// Arithmetic precision of every kernel; `"f64"` until a mixed kernel
    /// ships.
    pub precision: &'static str,
    /// The last PCG relative-residual target the solve ran to. The energy is
    /// the stationary Hylleraas form, so its solver error is second order in
    /// the achieved residual (`cg_relres`).
    pub cg_rtol: f64,
    /// Where it came from ([`CgRtolSource::as_str`]).
    pub cg_rtol_source: &'static str,
    /// Whether the error bound forced the PCG past its starting tolerance.
    pub cg_tightened: bool,
    /// The bound target (Ha); `None` unless the bound governed the solve.
    pub cg_energy_error_target: Option<f64>,
    /// Whether the target was met; `None` when no target applied. A run that
    /// reaches a certificate converged, so `false` means the floor or residual
    /// drift, never the iteration limit.
    pub cg_energy_target_met: Option<bool>,
    /// The PCG's recursive residual.
    pub cg_relres: f64,
    /// The true residual `‖J + A t‖ / ‖PJ‖`, from the energy's own matvec.
    pub cg_true_relres: f64,
    /// Bound (Ha) on the Hylleraas energy's solver error at `cg_true_relres`:
    /// `3·‖PJ‖²·relres²/λ_min`, λ_min ≥ 2(ε_LUMO − ε_HOMO).
    pub cg_energy_error_bound: f64,
    /// Always true: a PCG that runs out of iterations fails the run, so no
    /// certificate is written for it.
    pub cg_converged: bool,
    /// Frozen-core orbital count of the run.
    pub frozen_core: usize,
    /// [`operator_label`] of the run's operator; the ε record is Coulomb.
    pub operator: String,
    /// Size of the PCG matvec's plan (bytes).
    pub solve_plan_bytes: usize,
    /// Bytes resident beside the plan for the whole solve: ragged system, PCG
    /// vectors and one worker of the matvec.
    pub solve_resident_bytes: usize,
    /// The matvec path the solve ran: `"halved"`, one stored block per pair.
    pub matvec_path: &'static str,
    /// Validation statement: `Proven (narrow)` at ε = 0 (the exactness
    /// anchor), otherwise "measured error map, not validated".
    pub validation_grade: String,
    /// The measured C4/C8 recovery record quoted against this ε (with an
    /// operator caveat when the run is not Coulomb), or the exact-limit
    /// note at ε = 0.
    pub eps_trust: String,
    /// Ways the run sits outside the measured record (ε, gate, shape,
    /// diffuse basis, operator, ranked hard virtuals).
    pub warnings: Vec<String>,
    /// Where the solve's tolerance leaves the energy error above, or without,
    /// its bound. Separate from `warnings`, which describe the measured record.
    pub solver_warnings: Vec<String>,
    /// [`AmplitudeLmp2Result::mask_certificate`]: the Hylleraas mask
    /// certificate when the run asked for it (serialized as
    /// `"mask_certificate"`, `null` otherwise).
    pub mask_certificate: Option<crate::lmp2_mask_certificate::MaskCertificate>,
    /// [`AmplitudeLmp2Result::mask_certificate_not_computed`]: why a requested
    /// certificate is missing.
    pub mask_certificate_not_computed: Option<String>,
}

/// A radius at or above this is no restriction
/// ([`DirectConfig::aux_radius_bohr`]).
const NO_RADIUS_BOHR: f64 = 1e5;

impl DirectMaps {
    /// Whether no map restricts or screens anything. The maps stay active at
    /// ε = 0, so only then does an ε = 0 run reach the canonical energy.
    pub(crate) fn truncate_nothing(&self) -> bool {
        self.aux_radius >= NO_RADIUS_BOHR
            && self.virt_radius.is_none_or(|r| r >= NO_RADIUS_BOHR)
            && self.ao_tail == 0.0
            && self.schwarz_skip == 0.0
    }

    /// `c` capped to [`ferric_core::certificate::Grade::Ungraded`] unless
    /// [`Self::truncate_nothing`].
    pub(crate) fn cap(
        &self,
        c: ferric_core::certificate::Certificate,
    ) -> ferric_core::certificate::Certificate {
        if self.truncate_nothing() {
            c
        } else {
            c.cap_grade(
                ferric_core::certificate::Grade::Ungraded,
                "integral-direct maps that truncate or screen: not validated against the \
                 canonical energy",
            )
        }
    }

    /// The maps as the certificate's `integral-direct` approximation words them.
    pub(crate) fn detail(&self) -> String {
        format!(
            "aux_radius = {}, ao_tail = {:e}, schwarz_skip = {:e}, virt_radius = {}",
            self.aux_radius,
            self.ao_tail,
            self.schwarz_skip,
            self.virt_radius.map_or("none".into(), |r| r.to_string())
        )
    }
}

impl Lmp2Certificate {
    /// Build the certificate from the run's config, optional integral-direct
    /// config, result, system classification and operator. `pair_fit` starts
    /// unset; see [`Self::with_direct_stats`].
    pub fn new(
        cfg: &AmplitudeLmp2Config,
        direct: Option<&DirectConfig>,
        r: &AmplitudeLmp2Result,
        shape: &SystemShape,
        op: &Operator,
    ) -> Self {
        let coulomb = op.kind == OperatorKind::Coulomb;
        Self {
            scheme: "amplitude-threshold",
            eps: cfg.eps,
            switch_ratio: cfg.switch_ratio,
            keep_fraction: r.keep_fraction,
            pair_fraction: r.pair_fraction,
            n_pairs_gated: r.n_pairs_gated,
            gate_cal: cfg.pair_gate_cal,
            fock_screen: cfg.fock_screen,
            integral_direct: direct.is_some(),
            maps: direct.map(DirectMaps::from),
            pair_fit: None,
            precision: "f64",
            cg_rtol: r.cg_rtol_outcome.rtol_used,
            cg_rtol_source: r.cg_rtol_outcome.source.as_str(),
            cg_tightened: r.cg_rtol_outcome.tightened,
            cg_energy_error_target: r.cg_rtol_outcome.target_ha,
            cg_energy_target_met: r.cg_rtol_outcome.target_met,
            cg_relres: r.cg_relres,
            cg_true_relres: r.cg_true_relres,
            cg_energy_error_bound: r.cg_energy_error_bound,
            cg_converged: r.cg_converged,
            frozen_core: cfg.frozen_core,
            operator: operator_label(op),
            solve_plan_bytes: r.solve_plan_bytes,
            solve_resident_bytes: r.solve_resident_bytes,
            matvec_path: r.matvec_path.as_str(),
            validation_grade: validation_grade(cfg.eps),
            eps_trust: qualify_localization(
                eps_trust(cfg.eps, cfg.switch_ratio, coulomb),
                (cfg.eps, cfg.localization),
            ),
            warnings: {
                let mut w = warnings(cfg.eps, cfg.pair_gate_cal, shape, coulomb);
                w.extend(r.lambda_boys.warnings());
                w
            },
            solver_warnings: solver_warnings(
                &r.cg_rtol_outcome,
                r.cg_energy_error_bound,
                r.cg_true_relres,
                r.cg_relres,
            ),
            mask_certificate: r.mask_certificate.clone(),
            mask_certificate_not_computed: r.mask_certificate_not_computed.clone(),
        }
    }

    /// Attach an integral-direct run's stage-5 counters (`None`, the
    /// in-core path, leaves `pair_fit` unset).
    pub fn with_direct_stats(mut self, st: Option<&DirectStats>) -> Self {
        self.pair_fit = st.map(PairFitCounters::from);
        self
    }

    /// Every certificate entry in serialization order. The single source
    /// both the CLI JSON and the Python dict are built from.
    pub fn fields(&self) -> Vec<(&'static str, CertValue)> {
        use CertValue as V;
        let maps = self.maps.as_ref().map_or(V::Null, |m| {
            V::Map(vec![
                ("aux_radius", V::F64(m.aux_radius)),
                ("virt_radius", m.virt_radius.into()),
                ("ao_tail", V::F64(m.ao_tail)),
                ("schwarz_skip", V::F64(m.schwarz_skip)),
                ("batch_merge", V::Usize(m.batch_merge)),
                ("eri3_pass", V::Str(m.eri3_pass.to_string())),
                ("virt_schwarz_kappa", m.virt_schwarz_kappa.into()),
                ("exact_gate", V::Bool(m.exact_gate)),
            ])
        });
        let pair_fit = self.pair_fit.map_or(V::Null, |c| V::Map(c.fields()));
        vec![
            ("scheme", V::Str(self.scheme.to_string())),
            ("eps", V::F64(self.eps)),
            ("switch_ratio", V::F64(self.switch_ratio)),
            ("keep_fraction", V::F64(self.keep_fraction)),
            ("pair_fraction", V::F64(self.pair_fraction)),
            ("n_pairs_gated", V::Usize(self.n_pairs_gated)),
            ("gate_cal", self.gate_cal.into()),
            ("fock_screen", self.fock_screen.into()),
            ("integral_direct", V::Bool(self.integral_direct)),
            ("maps", maps),
            ("pair_fit", pair_fit),
            ("precision", V::Str(self.precision.to_string())),
            ("cg_rtol", V::F64(self.cg_rtol)),
            ("cg_rtol_source", V::Str(self.cg_rtol_source.to_string())),
            ("cg_tightened", V::Bool(self.cg_tightened)),
            ("cg_energy_error_target", self.cg_energy_error_target.into()),
            (
                "cg_energy_target_met",
                self.cg_energy_target_met.map_or(V::Null, V::Bool),
            ),
            ("cg_relres", V::F64(self.cg_relres)),
            ("cg_true_relres", V::F64(self.cg_true_relres)),
            ("cg_energy_error_bound", V::F64(self.cg_energy_error_bound)),
            ("cg_converged", V::Bool(self.cg_converged)),
            ("frozen_core", V::Usize(self.frozen_core)),
            ("operator", V::Str(self.operator.clone())),
            ("solve_plan_bytes", V::Usize(self.solve_plan_bytes)),
            ("solve_resident_bytes", V::Usize(self.solve_resident_bytes)),
            ("matvec_path", V::Str(self.matvec_path.to_string())),
            ("validation_grade", V::Str(self.validation_grade.clone())),
            ("eps_trust", V::Str(self.eps_trust.clone())),
            ("warnings", V::StrList(self.warnings.clone())),
            ("solver_warnings", V::StrList(self.solver_warnings.clone())),
            (
                "mask_certificate",
                self.mask_certificate
                    .as_ref()
                    .map_or(V::Null, |m| V::Map(m.fields())),
            ),
            (
                "mask_certificate_not_computed",
                self.mask_certificate_not_computed
                    .clone()
                    .map_or(V::Null, V::Str),
            ),
        ]
    }
}

impl Lmp2Certificate {
    /// This certificate as a [`ferric_core::certificate::Certificate`]: the
    /// `rimp2` grade from the validation page, capped for the local scheme
    /// (`Proven (narrow)` at ε = 0, the exactness anchor; `not graded` at
    /// finite ε, where only a measured error map exists), the approximations
    /// in effect, both warning lists and a certificate that did not fit. The detail fields stay on this type.
    pub fn certificate(&self) -> ferric_core::certificate::Certificate {
        use ferric_core::certificate::{Certificate, Grade};
        let mut c =
            Certificate::for_method_kind("rimp2").with_approximation("ri", "density fitting");
        c = c.with_approximation(
            "local",
            format!(
                "{} eps = {:e}, switch_ratio = {}, keep_fraction = {}, pair_fraction = {}",
                self.scheme, self.eps, self.switch_ratio, self.keep_fraction, self.pair_fraction
            ),
        );
        if let Some(m) = &self.maps {
            c = m.cap(c.with_approximation("integral-direct", m.detail()));
        }
        if self.frozen_core > 0 {
            c = c.with_approximation("frozen-core", self.frozen_core.to_string());
        }
        if self.precision == "f64" {
            c = c.with_precision(&ferric_core::gpu::provenance::PrecisionRecord::f64());
        }
        c = if self.eps == 0.0 {
            c.cap_grade(Grade::ProvenNarrow, validation_grade(self.eps))
        } else {
            c.cap_grade(Grade::Ungraded, validation_grade(self.eps))
        };
        c.extend_warnings(self.warnings.iter().cloned());
        c.extend_warnings(self.solver_warnings.iter().cloned());
        c.extend_warnings(
            self.mask_certificate_not_computed
                .iter()
                .map(|why| format!("mask certificate {why}")),
        );
        c
    }
}

fn validation_grade(eps: f64) -> String {
    if eps == 0.0 {
        "Proven (narrow): eps = 0 reproduces canonical RI-MP2 to CG tolerance (anchor <= 1e-9)"
            .to_string()
    } else {
        "finite eps: measured error map, not validated".to_string()
    }
}

/// The recovery record was measured with λ-Boys occupieds; say so when the
/// run used others. Nothing is truncated at ε = 0, so nothing to qualify.
fn qualify_localization(record: String, (eps, scheme): (f64, OccupiedScheme)) -> String {
    if eps == 0.0 || scheme == OccupiedScheme::Boys {
        return record;
    }
    format!(
        "{record}; CAVEAT: measured with λ-Boys occupied orbitals, this run used {}",
        scheme.name()
    )
}

fn eps_trust(eps: f64, switch_ratio: f64, coulomb: bool) -> String {
    if eps == 0.0 {
        return "eps = 0: nothing truncated (exact limit)".to_string();
    }
    let table = MEASURED_RECOVERY_C4
        .iter()
        .map(|(e, pct)| format!("{pct}% at {e:.0e}"))
        .collect::<Vec<_>>()
        .join(", ");
    let (lo, hi) = (MEASURED_RECOVERY_C4[0].0, MEASURED_RECOVERY_C4[2].0);
    let where_ = if eps < lo * 0.999 || eps > hi * 1.001 {
        "outside the measured range"
    } else {
        "inside the measured range"
    };
    let (e8, pct8) = MEASURED_RECOVERY_C8;
    let op_note = if coulomb {
        ""
    } else {
        "; CAVEAT: the record is the Coulomb operator and this run's operator is not, so \
         it does not cover this run"
    };
    let switch_note = if switch_ratio == SWITCH_RATIO_DEFAULT {
        String::new()
    } else {
        format!(
            "; CAVEAT: the record is for switch_ratio = {SWITCH_RATIO_DEFAULT} and this run's \
             is {switch_ratio}"
        )
    };
    format!(
        "measured Coulomb C4/cc-pVDZ recovery of the canonical DF-MP2 correlation energy: \
         {table}; error superlinear in eps (C4 slope {MEASURED_SLOPE_C4} per decade); \
         larger systems lose more (C8 recovers {pct8}% at {e8:.0e}); this run's eps = \
         {eps:.1e} is {where_}{op_note}{switch_note}"
    )
}

/// The losses of [`MEASURED_RECOVERY_C4`] above [`VALIDATED_EPS_MAX`], in percent
/// to two digits.
fn lost_c4() -> String {
    let lost = |(e, pct): &(f64, &str)| {
        let x = 100.0 - pct.parse::<f64>().expect("a recorded percentage");
        let decimals = (1 - x.log10().floor() as i32).max(0) as usize;
        format!("{x:.decimals$}% of the correlation energy at {e:.0e}")
    };
    let loose = MEASURED_RECOVERY_C4
        .iter()
        .filter(|(e, _)| *e > VALIDATED_EPS_MAX);
    loose.map(lost).collect::<Vec<_>>().join(", ")
}

fn warnings(eps: f64, gate_cal: Option<f64>, shape: &SystemShape, coulomb: bool) -> Vec<String> {
    let mut w = Vec::new();
    if eps > VALIDATED_EPS_MAX {
        w.push(format!(
            "eps = {eps:.1e} > {VALIDATED_EPS_MAX:.0e}: looser than the DLPNO-NormalPNO-comparable \
             range (C4/cc-pVDZ at switch_ratio = {SWITCH_RATIO_DEFAULT} loses {})",
            lost_c4()
        ));
    }
    if !coulomb && eps > 0.0 {
        w.push(
            "non-Coulomb operator: the finite-eps error record is Coulomb only; this \
             operator's local error is unmeasured"
                .to_string(),
        );
    }
    let checked = crate::lmp2_direct::DIRECT_DEFAULT_PAIR_GATE_CAL;
    if let (Some(cal), true) = (gate_cal.filter(|&c| c < checked), eps > 0.0) {
        w.push(format!(
            "gate_cal = {cal} drops pairs that the default {checked} keeps: a dropped pair can \
             cost more than 1e-7 Ha"
        ));
    }
    if !shape.one_d() {
        w.push(format!(
            "geometry is not alkane-like 1-D (gyration ratio {:.2} > {ONE_D_RATIO_MAX}): the \
             finite-eps record is n-alkanes only; 3-D systems are untested",
            shape.gyration_ratio
        ));
    }
    if shape.diffuse() {
        w.push(format!(
            "diffuse basis (smallest exponent {:.3} < {DIFFUSE_EXPONENT_MIN}): the measured record \
             is 6-31G / cc-pVDZ; diffuse bases are untested",
            shape.min_exponent
        ));
    }
    w
}

/// Every way the solve's tolerance leaves its energy error unbounded by the
/// default target.
fn solver_warnings(o: &CgRtolOutcome, bound: f64, true_relres: f64, relres: f64) -> Vec<String> {
    let mut w = Vec::new();
    match o.source {
        CgRtolSource::StrictNoGap => w.push(format!(
            "no positive orbital gap: the PCG energy-error bound is undefined, so the solve ran \
             at the strict cg_rtol = {:.0e}",
            o.rtol_used
        )),
        CgRtolSource::Strict | CgRtolSource::EnergyBound if o.target_met == Some(false) => {
            w.push(format!(
                "PCG energy-error target NOT met: bound {bound:.2e} Ha > {:.0e} Ha at true relres \
             {true_relres:.2e}, recursive {relres:.2e} (cg_rtol {:.0e}; floor or residual drift)",
                o.target_ha.unwrap_or(f64::NAN),
                o.rtol_used
            ))
        }
        CgRtolSource::Explicit if bound.is_nan() => w.push(format!(
            "explicit cg_rtol = {:.0e}: no positive orbital gap, the PCG energy-error bound is \
             undefined",
            o.rtol_used
        )),
        CgRtolSource::Explicit if bound > LMP2_CG_ENERGY_ERROR_TARGET => w.push(format!(
            "explicit cg_rtol = {:.0e}: PCG energy-error bound {bound:.2e} Ha exceeds \
             {LMP2_CG_ENERGY_ERROR_TARGET:.0e} Ha; not tightened, as asked",
            o.rtol_used
        )),
        _ => {}
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(source: CgRtolSource, met: Option<bool>) -> CgRtolOutcome {
        CgRtolOutcome {
            source,
            rtol_used: 1e-6,
            tightened: false,
            target_ha: met.map(|_| 1e-10),
            target_met: met,
        }
    }

    /// Each tolerance outcome that weakens or voids the bound says so; a run
    /// inside it says nothing.
    #[test]
    fn solver_warnings_fire_exactly_on_their_conditions() {
        use CgRtolSource::*;
        assert!(solver_warnings(&outcome(Strict, Some(true)), 1e-13, 5e-7, 5e-7).is_empty());
        assert!(solver_warnings(&outcome(Explicit, None), 1e-13, 5e-7, 5e-7).is_empty());
        let w = solver_warnings(&outcome(Strict, Some(false)), 1e-9, 5e-7, 5e-7);
        assert!(w.len() == 1 && w[0].contains("NOT met"), "{w:?}");
        assert!(!w[0].contains("iteration limit"), "{w:?}");
        assert!(solver_warnings(&outcome(EnergyBound, Some(true)), 1e-9, 5e-5, 5e-5).is_empty());
        let w = solver_warnings(&outcome(EnergyBound, Some(false)), 1e-6, 5e-5, 5e-5);
        assert!(w.len() == 1 && w[0].contains("NOT met"), "{w:?}");
        let w = solver_warnings(&outcome(StrictNoGap, None), f64::NAN, 1e-12, 1e-12);
        assert!(w.len() == 1 && w[0].contains("undefined"), "{w:?}");
        let w = solver_warnings(&outcome(Explicit, None), 1e-9, 5e-7, 5e-7);
        assert!(w.len() == 1 && w[0].contains("not tightened"), "{w:?}");
        let w = solver_warnings(&outcome(Explicit, None), f64::NAN, 5e-7, 5e-7);
        assert!(w.len() == 1 && w[0].contains("undefined"), "{w:?}");
    }

    fn shape(ratio: f64, emin: f64) -> SystemShape {
        SystemShape {
            gyration_ratio: ratio,
            min_exponent: emin,
        }
    }

    /// Each out-of-range condition raises exactly its own warning, and an
    /// in-range run (eps <= 1e-5, no gate, 1-D, compact basis) raises none.
    #[test]
    fn warnings_fire_exactly_on_their_conditions() {
        assert!(warnings(1e-5, None, &shape(0.3, 0.12), true).is_empty());
        assert!(warnings(0.0, Some(0.7), &shape(0.3, 0.12), true).is_empty());
        assert!(warnings(0.0, None, &shape(0.3, 0.12), false).is_empty());
        let w = warnings(1e-4, Some(0.7), &shape(0.9, 0.03), false);
        assert_eq!(w.len(), 5, "{w:?}");
        assert!(w[0].contains("1.0e-4") && w[1].contains("Coulomb") && w[2].contains("gate"));
        assert!(w[3].contains("1-D") && w[4].contains("diffuse"));
        assert_eq!(warnings(1e-6, None, &shape(0.51, 0.12), true).len(), 1);
        assert_eq!(warnings(1e-6, None, &shape(0.3, 0.079), true).len(), 1);
        assert_eq!(warnings(1e-6, None, &shape(0.3, 0.12), false).len(), 1);
    }

    /// The losses in the warning are those of the table, and the text names the
    /// switch_ratio they were measured with.
    #[test]
    fn the_loose_eps_warning_quotes_the_table() {
        let w = warnings(1e-4, None, &shape(0.3, 0.12), true);
        for ((eps, pct), said) in MEASURED_RECOVERY_C4[1..].iter().zip(["0.070%", "2.6%"]) {
            let lost = 100.0 - pct.parse::<f64>().unwrap();
            assert!((lost - said[..said.len() - 1].parse::<f64>().unwrap()).abs() < 0.02);
            let text = format!("{said} of the correlation energy at {eps:.0e}");
            assert!(w[0].contains(&text), "{}", w[0]);
        }
        assert!(w[0].contains("switch_ratio = 2 loses"), "{}", w[0]);
    }

    #[test]
    fn grade_and_trust_distinguish_the_exact_limit() {
        assert!(validation_grade(0.0).starts_with("Proven"));
        assert!(validation_grade(1e-6).contains("not validated"));
        assert!(eps_trust(0.0, SWITCH_RATIO_DEFAULT, true).contains("exact"));
        let t = eps_trust(1e-4, SWITCH_RATIO_DEFAULT, true);
        assert!(
            t.contains("99.9304% at 1e-4") && t.contains("inside"),
            "{t}"
        );
        assert!(
            t.contains("slope ~1.9") && t.contains("96.45% at 1e-3"),
            "{t}"
        );
        assert!(!t.contains("1.2-1.8") && !t.contains("CAVEAT"), "{t}");
        assert!(eps_trust(1e-6, SWITCH_RATIO_DEFAULT, true).contains("outside"));
        assert!(eps_trust(1e-4, SWITCH_RATIO_DEFAULT, false).contains("CAVEAT"));
        assert!(eps_trust(1e-4, 1.0, true).contains("switch_ratio = 2"));
        assert!(!eps_trust(0.0, 1.0, false).contains("CAVEAT"));
    }

    #[test]
    fn another_localization_qualifies_the_record() {
        let q = |eps, scheme| qualify_localization("r".to_string(), (eps, scheme));
        assert_eq!(q(1e-4, OccupiedScheme::Boys), "r");
        assert_eq!(q(0.0, OccupiedScheme::Ibo), "r");
        assert!(q(1e-4, OccupiedScheme::Ibo).ends_with("this run used ibo"));
    }

    /// The quoted slope is the one the C4 table implies (lost fraction,
    /// log10 ratio per decade), not a constant typed in separately.
    #[test]
    fn quoted_slope_matches_the_c4_table() {
        let lost: Vec<f64> = MEASURED_RECOVERY_C4
            .iter()
            .map(|(_, p)| 100.0 - p.parse::<f64>().unwrap())
            .collect();
        let s1 = (lost[1] / lost[0]).log10();
        let s2 = (lost[2] / lost[1]).log10();
        assert!(
            (s1 - 2.16).abs() < 0.01 && (s2 - 1.57).abs() < 0.01,
            "{s1} {s2}"
        );
        assert!(MEASURED_SLOPE_C4.contains("2.16") && MEASURED_SLOPE_C4.contains("1.57"));
    }

    fn cert(eps: f64) -> Lmp2Certificate {
        Lmp2Certificate {
            scheme: "amplitude-threshold",
            eps,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            keep_fraction: 0.5,
            pair_fraction: 0.75,
            n_pairs_gated: 0,
            gate_cal: None,
            fock_screen: None,
            integral_direct: false,
            maps: None,
            pair_fit: None,
            precision: "f64",
            cg_rtol: 1e-6,
            cg_rtol_source: "strict",
            cg_tightened: false,
            cg_energy_error_target: None,
            cg_energy_target_met: None,
            cg_relres: 1e-7,
            cg_true_relres: 1e-7,
            cg_energy_error_bound: 1e-14,
            cg_converged: true,
            frozen_core: 0,
            operator: "coulomb".into(),
            solve_plan_bytes: 0,
            solve_resident_bytes: 0,
            matvec_path: "halved",
            validation_grade: validation_grade(eps),
            eps_trust: eps_trust(eps, SWITCH_RATIO_DEFAULT, true),
            warnings: vec!["w-record".into()],
            solver_warnings: vec!["w-solver".into(), "w-record".into()],
            mask_certificate: None,
            mask_certificate_not_computed: None,
        }
    }

    /// The unified certificate caps the `rimp2` page grade for the local
    /// scheme (never raises it) and carries both warning lists.
    #[test]
    fn unified_certificate_caps_the_grade_for_the_local_scheme() {
        use ferric_core::certificate::Grade;
        let exact = cert(0.0).certificate();
        assert_eq!(exact.capability, "rimp2");
        assert_eq!(exact.grade, Grade::ProvenNarrow);
        let finite = cert(1e-5).certificate();
        assert_eq!(finite.grade, Grade::Ungraded);
        assert!(finite.warnings[0].starts_with("grade capped from Proven to not graded"));
        assert_eq!(&finite.warnings[1..], ["w-record", "w-solver"]);
        assert_eq!(finite.approximations[1].name, "local");
        assert!(finite.approximations[1].detail.contains("eps = 1e-5"));
        assert_eq!(finite.precision.as_ref().unwrap()["precision"], "f64");
        assert!(finite.build.is_none(), "the library never stamps a build");
    }

    /// An ε = 0 direct run keeps its grade only with maps that truncate and
    /// screen nothing.
    #[test]
    fn unified_certificate_caps_direct_maps_that_truncate() {
        use ferric_core::certificate::Grade;
        let run = |d: &DirectConfig| {
            let mut c = cert(0.0);
            c.maps = Some(DirectMaps::from(d));
            c.certificate()
        };
        let anchor = DirectConfig {
            aux_radius_bohr: 1e6,
            ..Default::default()
        };
        assert_eq!(run(&anchor).grade, Grade::ProvenNarrow);
        let screened = run(&DirectConfig::production());
        assert_eq!(screened.grade, Grade::Ungraded);
        assert!(screened
            .approximations
            .iter()
            .any(|a| a.detail.contains("virt_radius = 20")));
    }
}
