//! The result certificate: which build produced a number, how strongly the
//! capability behind it is validated, its recorded error against an
//! independent reference, the approximations in effect, the arithmetic
//! precision, and every warning raised along the way.
//!
//! One type for every method. The pieces that already exist are fields of
//! it, not parallel concepts:
//!
//! * precision provenance ([`crate::gpu::provenance::PrecisionRecord`]) is
//!   attached with [`Certificate::with_precision`];
//! * a method-specific certificate (e.g. the local-MP2 model certificate in
//!   `ferric_mp2::lmp2_certificate`) maps onto this type and keeps its own
//!   detail fields for its own surfaces;
//! * the build stamp is a [`BuildStamp`] the top-level artifact fills in
//!   (`ferric-cli` and `ferric-python` link `ferric-build-info`; library
//!   crates do not, by design, so a library-built certificate says
//!   `unstamped` rather than guessing);
//! * the provenance of a result a caller composed from the Python building
//!   blocks is a list of [`BlockRecord`]s ([`Certificate::from_blocks`],
//!   always ungraded; see [`blocks`]);
//! * an exact computational route worth naming (the in-core ERI store of an
//!   SCF) is a `routes` entry ([`Certificate::with_route`]), not an
//!   approximation: it changes cost, not the number beyond rounding.
//!
//! # Grades are never fabricated
//!
//! The grade of a `method.kind` comes from [`METHOD_KIND_GRADES`], a copy of
//! the Grade column of the `method.kind` matrix on
//! `site/src/reference/validation.md`; a unit test fails if the two differ.
//! Anything not in that table is [`Grade::Ungraded`]. A method can only
//! LOWER a grade ([`Certificate::cap_grade`]), and doing so records why as a
//! warning; there is no API that raises one.
//!
//! # Measured error and the validation envelope
//!
//! [`anchors::ENERGY_ANCHORS`] records the headline energy anchor of every
//! Proven `method.kind`: the stated agreement with an independent
//! reference from the Anchors table of the same page, the test that pins it,
//! and the elements, basis sets and functionals that test covers.
//! [`Certificate::with_energy_anchor`] fills `measured_error` from it and
//! [`Certificate::with_envelope`] warns when a run lies outside the covered
//! set. A test keeps each entry equal to its page row.
//!
//! # Example
//!
//! ```
//! use ferric_core::certificate::{BuildStamp, Certificate, Grade, MeasuredError};
//!
//! let cert = Certificate::for_method_kind("rimp2")
//!     .with_build(BuildStamp::new("0.5.0.dev1", "testcommit", Some(false)))
//!     .with_approximation("ri", "auxiliary basis cc-pvdz-ri")
//!     .with_measured_error(
//!         MeasuredError::new("energy", 1e-8, "Ha", "PySCF", "testdata/reference/*_rimp2.json")
//!             .unwrap(),
//!     )
//!     .warn("frozen_core = 1 is outside the reference set");
//! assert_eq!(cert.grade, Grade::Proven);
//!
//! // A finite local threshold the page does not grade: cap, never raise.
//! let local = cert.clone().cap_grade(Grade::Ungraded, "local eps = 1e-4 is not graded");
//! assert_eq!(local.grade, Grade::Ungraded);
//! assert_eq!(local.warnings.len(), 2);
//!
//! // Unknown capabilities are Ungraded, not Proven.
//! assert_eq!(Certificate::for_method_kind("no-such-kind").grade, Grade::Ungraded);
//!
//! // JSON round trip.
//! let s = serde_json::to_string(&cert).unwrap();
//! let back: Certificate = serde_json::from_str(&s).unwrap();
//! assert_eq!(back, cert);
//! println!("{cert}");
//! ```

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::gpu::provenance::PrecisionRecord;

pub mod anchors;
pub mod blocks;
pub use anchors::{
    energy_anchor, with_anchor_envelope, with_anchor_in_scope, EnergyAnchor, RunEnvelope,
    ENERGY_ANCHORS,
};
pub use blocks::{BasisRecord, BlockRecord, BlockUse, ElementSource, BLOCKS_CAPABILITY_PREFIX};

/// Where [`METHOD_KIND_GRADES`] is copied from.
pub const GRADE_SOURCE_PAGE: &str = "site/src/reference/validation.md";
/// The heading of the table on [`GRADE_SOURCE_PAGE`] that holds the grades.
pub const GRADE_SOURCE_HEADING: &str = "## CLI `method.kind` matrix";

/// Validation grade, in the vocabulary of the validation pages.
///
/// Ordered from weakest to strongest, so `min` is the meaningful combinator.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Grade {
    /// No grade is recorded for this capability. The default.
    #[default]
    Ungraded,
    /// No validating test, or a placeholder ("Stub / none").
    Stub,
    /// New code with no comparison to a reference code yet.
    Spike,
    /// A test runs it and checks an invariant; the value is not pinned to a
    /// reference.
    Smoke,
    /// Asserted against an independent reference, for one or two small
    /// systems or one basis. Generalization unverified.
    ProvenNarrow,
    /// Asserted against an independent reference to a tight tolerance in a
    /// committed test.
    Proven,
}

impl Grade {
    /// The page spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Grade::Ungraded => "not graded",
            Grade::Stub => "Stub",
            Grade::Spike => "Spike",
            Grade::Smoke => "Smoke",
            Grade::ProvenNarrow => "Proven (narrow)",
            Grade::Proven => "Proven",
        }
    }

    /// Parse one Grade cell of a validation-page table. Strict: an
    /// unrecognised cell is an error, never a default. Accepts a markdown
    /// link (`[Proven](#anchors)`), bold, and the qualified narrow form
    /// (`Proven (narrow, closed shell)`).
    pub fn parse_page_cell(cell: &str) -> Result<Grade, String> {
        let mut g = cell.trim();
        if let (Some(rest), Some(close)) = (g.strip_prefix('['), g.find("](")) {
            if g.ends_with(')') {
                g = &rest[..close - 1];
            }
        }
        let g = g.trim_matches('*').trim();
        match g {
            "Proven" => Ok(Grade::Proven),
            "Smoke" => Ok(Grade::Smoke),
            "Spike" => Ok(Grade::Spike),
            "Stub" | "Stub / none" => Ok(Grade::Stub),
            "not graded" => Ok(Grade::Ungraded),
            _ if g.starts_with("Proven (narrow") && g.ends_with(')') => Ok(Grade::ProvenNarrow),
            _ => Err(format!("unrecognised grade cell {cell:?}")),
        }
    }
}

impl fmt::Display for Grade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The grade of every CLI `method.kind`, copied from the Grade column of
/// [`GRADE_SOURCE_HEADING`] on [`GRADE_SOURCE_PAGE`]. When a grade changes,
/// change the page and this table together; the
/// `method_kind_grades_match_the_page` test fails if they disagree.
pub const METHOD_KIND_GRADES: &[(&str, Grade)] = &[
    ("rhf", Grade::Proven),
    ("uhf", Grade::Proven),
    ("rohf", Grade::Proven),
    ("ksdft", Grade::Proven),
    ("rimp2", Grade::Proven),
    ("mp3", Grade::Proven),
    ("oo-rimp2", Grade::ProvenNarrow),
    ("att-rimp2", Grade::Proven),
    ("mp2-v", Grade::ProvenNarrow),
    ("scs-mp2", Grade::Proven),
    ("scs-mp2-2terfc", Grade::ProvenNarrow),
    ("laplace-mp2", Grade::Proven),
    ("laplace-sos-mp2", Grade::Proven),
    ("rpa", Grade::Proven),
    ("pdep-rpa", Grade::Proven),
    ("rs-mp2-rpa", Grade::Proven),
    ("gw", Grade::ProvenNarrow),
    ("bse-tda", Grade::Smoke),
    ("tdhf-static-polarizability", Grade::Smoke),
    ("ccsd", Grade::Proven),
    ("ccd", Grade::ProvenNarrow),
    ("ccsd(t)", Grade::ProvenNarrow),
    ("eom-ccsd", Grade::ProvenNarrow),
    ("cc2", Grade::ProvenNarrow),
    ("adc2", Grade::ProvenNarrow),
    ("linlccd", Grade::ProvenNarrow),
    ("drpa", Grade::ProvenNarrow),
    ("rpax", Grade::ProvenNarrow),
    ("wb97x-l-v", Grade::ProvenNarrow),
    ("b2plyp", Grade::Proven),
    ("dsd-pbep86", Grade::Proven),
    ("rt-tddft", Grade::Smoke),
    ("tda", Grade::ProvenNarrow),
    ("tddft", Grade::ProvenNarrow),
    ("casscf", Grade::Proven),
    ("nevpt2", Grade::Proven),
    ("opmp3", Grade::Smoke),
];

/// The recorded grade of a CLI `method.kind`; [`Grade::Ungraded`] when the
/// table has no row for it.
pub fn method_kind_grade(kind: &str) -> Grade {
    METHOD_KIND_GRADES
        .iter()
        .find(|(k, _)| *k == kind)
        .map_or(Grade::Ungraded, |&(_, g)| g)
}

/// The `(task, method.kind)` pairs of the `method.kind` matrix on
/// [`GRADE_SOURCE_PAGE`] whose `task = "optimize"` / `task = "frequencies"`
/// cell is neither `—` nor marked `not graded`. A pair outside this table is
/// not graded by the page (the task is refused, or it runs and is marked `not
/// graded`), so its certificate is [`Grade::Ungraded`]. The
/// `task_kind_rows_match_the_page` test fails if the table and the page
/// disagree.
pub const TASK_KIND_ROWS: &[(&str, &str)] = &[
    ("optimize", "rhf"),
    ("optimize", "uhf"),
    ("optimize", "rohf"),
    ("optimize", "ksdft"),
    ("optimize", "rimp2"),
    ("optimize", "scs-mp2"),
    ("optimize", "att-rimp2"),
    ("optimize", "scs-mp2-2terfc"),
    ("optimize", "oo-rimp2"),
    ("optimize", "rpa"),
    ("optimize", "pdep-rpa"),
    ("frequencies", "rhf"),
    ("frequencies", "uhf"),
    ("frequencies", "rohf"),
    ("frequencies", "ksdft"),
    ("frequencies", "rimp2"),
    ("frequencies", "rpa"),
    ("frequencies", "pdep-rpa"),
];

/// `(task, method.kind, ceiling)`: task rows whose cell on
/// [`GRADE_SOURCE_PAGE`] names a grade below the kind's own (the energy's). The
/// task certificate takes the lower of the two. The
/// `task_grade_caps_match_the_page` test fails unless the page cell of each
/// pair names the ceiling.
pub const TASK_KIND_GRADE_CAPS: &[(&str, &str, Grade)] = &[
    ("optimize", "scs-mp2", Grade::ProvenNarrow),
    ("optimize", "att-rimp2", Grade::ProvenNarrow),
    ("frequencies", "rimp2", Grade::ProvenNarrow),
    ("frequencies", "rpa", Grade::ProvenNarrow),
    ("frequencies", "pdep-rpa", Grade::ProvenNarrow),
];

/// The build that produced a result. Filled by the top-level artifact from
/// `ferric-build-info` (`VERSION`, `COMMIT`, `DIRTY`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildStamp {
    /// Package version, or `"unknown"`.
    pub version: String,
    /// Full git commit, or `"unknown"`.
    pub commit: String,
    /// Whether tracked sources differed from `commit`; `None` when unknown.
    pub dirty: Option<bool>,
}

impl BuildStamp {
    /// A stamp from its three parts, stored as given.
    pub fn new(version: impl Into<String>, commit: impl Into<String>, dirty: Option<bool>) -> Self {
        BuildStamp {
            version: version.into(),
            commit: commit.into(),
            dirty,
        }
    }
}

impl fmt::Display for BuildStamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let short = &self.commit[..12.min(self.commit.len())];
        let dirty = match self.dirty {
            Some(true) => " (dirty)",
            Some(false) => "",
            None => " (dirty: unknown)",
        };
        write!(f, "{} {short}{dirty}", self.version)
    }
}

/// A capability's error against an independent reference, as recorded by a
/// committed test (not a per-run bound).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasuredError {
    /// What was compared, e.g. `"energy"`, `"gradient (max |dE/dR|)"`.
    pub quantity: String,
    /// The largest absolute deviation recorded, in `units`. Finite, >= 0.
    pub value: f64,
    /// Units of `value`, e.g. `"Ha"`.
    pub units: String,
    /// The reference code or data, e.g. `"PySCF 2.6"`.
    pub reference: String,
    /// The committed test or reference file that records it.
    pub evidence: String,
}

impl MeasuredError {
    /// Errors on a non-finite or negative `value` (JSON cannot carry NaN or
    /// infinity, and a negative deviation is meaningless).
    pub fn new(
        quantity: impl Into<String>,
        value: f64,
        units: impl Into<String>,
        reference: impl Into<String>,
        evidence: impl Into<String>,
    ) -> Result<Self, String> {
        if !value.is_finite() || value < 0.0 {
            return Err(format!(
                "measured error must be finite and >= 0, got {value}"
            ));
        }
        Ok(MeasuredError {
            quantity: quantity.into(),
            value,
            units: units.into(),
            reference: reference.into(),
            evidence: evidence.into(),
        })
    }
}

/// One approximation in effect for a result, e.g. `("ri", "aux cc-pvdz-ri")`
/// or `("local", "amplitude-threshold eps = 1e-5")`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Approximation {
    /// Short identifier, e.g. `"ri"`, `"frozen-core"`, `"local"`; a name taken
    /// over from an SCF reference is prefixed `"scf "`.
    pub name: String,
    /// Free-text settings of the approximation, e.g. `"aux cc-pvdz-ri"`.
    pub detail: String,
}

/// The certificate of one result; see the module doc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Certificate {
    /// What was computed: a CLI `method.kind`, or a library capability name.
    pub capability: String,
    /// `None` until a top-level artifact stamps it.
    pub build: Option<BuildStamp>,
    /// Validation grade. The constructors take it from [`METHOD_KIND_GRADES`]
    /// (or [`Grade::Ungraded`]); the builder methods only lower it
    /// ([`Certificate::cap_grade`]).
    pub grade: Grade,
    /// Where `grade` came from: [`GRADE_SOURCE_PAGE`] for a table hit,
    /// `None` for [`Grade::Ungraded`] with no recorded source.
    pub grade_source: Option<String>,
    /// The capability's recorded error against an independent reference,
    /// when one is attached.
    pub measured_error: Option<MeasuredError>,
    /// Approximations in effect, in the order recorded.
    pub approximations: Vec<Approximation>,
    /// [`PrecisionRecord::to_json`] of the result, when attached.
    pub precision: Option<serde_json::Value>,
    /// In the order raised; exact duplicates are dropped.
    pub warnings: Vec<String>,
    /// The building-block records a caller's result was composed from
    /// ([`Certificate::from_blocks`]); empty for every other certificate,
    /// and then absent from the JSON.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<BlockRecord>,
    /// Exact routes the result was computed by, named for the record but not
    /// approximations (e.g. `("eri", "in-core four-centre ERIs ...")`); empty
    /// for most certificates, and then absent from the JSON.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub routes: Vec<Approximation>,
    /// Settings that decide how far the result can be trusted without being
    /// approximations or evidence, e.g. `("convergence", "RMS density change <
    /// 1e-6, ...")`; empty for a certificate that records none, and then
    /// absent from the JSON.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub settings: Vec<Approximation>,
}

/// The [`TASK_KIND_GRADE_CAPS`] ceiling for `(task, kind)`, if it has one.
fn task_grade_cap(task: &str, kind: &str) -> Option<Grade> {
    TASK_KIND_GRADE_CAPS
        .iter()
        .find(|&&(t, k, _)| t == task && k == kind)
        .map(|&(_, _, cap)| cap)
}

impl Certificate {
    /// A certificate with no recorded grade.
    pub fn ungraded(capability: impl Into<String>) -> Self {
        Certificate {
            capability: capability.into(),
            build: None,
            grade: Grade::Ungraded,
            grade_source: None,
            measured_error: None,
            approximations: Vec::new(),
            precision: None,
            warnings: Vec::new(),
            blocks: Vec::new(),
            routes: Vec::new(),
            settings: Vec::new(),
        }
    }

    /// A certificate graded from [`METHOD_KIND_GRADES`]. A kind with no row
    /// is [`Grade::Ungraded`] with no source.
    pub fn for_method_kind(kind: &str) -> Self {
        let mut c = Self::ungraded(kind);
        if let Some(&(_, g)) = METHOD_KIND_GRADES.iter().find(|(k, _)| *k == kind) {
            c.grade = g;
            c.grade_source = Some(GRADE_SOURCE_PAGE.to_string());
        }
        c
    }

    /// The certificate of a post-SCF `kind` (MP2, CC, RPA, GW, ...) computed
    /// on the SCF result that `reference` certifies:
    /// [`Self::for_method_kind`]`(kind)`, then [`Self::with_reference`] and
    /// [`Self::with_run_choices`].
    pub fn for_post_scf(kind: &str, reference: &Certificate) -> Self {
        Self::for_method_kind(kind)
            .with_reference(reference)
            .with_run_choices()
    }

    /// The certificate of a `task` (`"optimize"`, `"frequencies"`) run with
    /// `method.kind = kind`, whose final point is certified by `reference`.
    ///
    /// The capability is `"<task>:<kind>"`. The grade is the `kind` row's when
    /// [`TASK_KIND_ROWS`] has the pair, [`Grade::Ungraded`] (with a warning
    /// saying so) when it does not, and in both cases capped at the
    /// reference's grade by [`Self::with_reference`].
    pub fn for_task(task: &str, kind: &str, reference: &Certificate) -> Self {
        let mut c = Self::ungraded(format!("{task}:{kind}"));
        if TASK_KIND_ROWS.contains(&(task, kind)) {
            let base = Self::for_method_kind(kind);
            c.grade = task_grade_cap(task, kind).map_or(base.grade, |cap| base.grade.min(cap));
            c.grade_source = base.grade_source;
        } else {
            c.push_warning(format!(
                "{GRADE_SOURCE_PAGE} grades no task = \"{task}\" run with method.kind = \
                 \"{kind}\""
            ));
        }
        c.with_reference(reference)
    }

    /// Fold in the certificate of the SCF reference this result is built on.
    ///
    /// * The grade is capped at the reference's grade (an unconverged
    ///   reference is [`Grade::Ungraded`], so its post-SCF result is too).
    /// * Each reference approximation, route and setting is kept with its name
    ///   prefixed `scf ` (`scf ri-j`, `scf xc-grid`, `scf eri`, ...).
    /// * Each reference warning is kept, prefixed `scf reference: `.
    /// * The reference's build stamp is taken when this one has none.
    ///
    /// The reference's precision record is not copied: it describes the
    /// SCF, not this result.
    pub fn with_reference(mut self, reference: &Certificate) -> Self {
        if self.build.is_none() {
            self.build = reference.build.clone();
        }
        self.approximations
            .extend(scf_prefixed(&reference.approximations));
        self.routes.extend(scf_prefixed(&reference.routes));
        self.settings.extend(scf_prefixed(&reference.settings));
        for w in &reference.warnings {
            self.push_warning(format!("scf reference: {w}"));
        }
        let why = format!(
            "the SCF reference ({}) is {}",
            reference.capability, reference.grade
        );
        self.cap_grade(reference.grade, why)
    }

    /// Record density fitting with auxiliary basis `aux` (approximation `ri`);
    /// a generated set also with its size ([`crate::basis::acd::describe`]).
    pub fn with_ri(self, aux: &str) -> Self {
        let aux = crate::basis::acd::describe(aux);
        self.with_approximation("ri", format!("aux {aux}"))
    }

    /// Record `n` frozen core orbitals (approximation `frozen-core`); `0`
    /// records nothing.
    pub fn with_frozen_core(self, n: usize) -> Self {
        if n == 0 {
            self
        } else {
            self.with_approximation("frozen-core", format!("{n} core orbital(s) frozen"))
        }
    }

    /// Set the build stamp, replacing any already held.
    pub fn with_build(mut self, build: BuildStamp) -> Self {
        self.build = Some(build);
        self
    }

    /// Attach `record` as JSON ([`PrecisionRecord::to_json`]), replacing any
    /// precision already held.
    pub fn with_precision(mut self, record: &PrecisionRecord) -> Self {
        self.precision = Some(record.to_json());
        self
    }

    /// Attach the measured error, replacing any already held. The grade is not
    /// changed.
    pub fn with_measured_error(mut self, e: MeasuredError) -> Self {
        self.measured_error = Some(e);
        self
    }

    /// Append one approximation `(name, detail)`; duplicates are kept.
    pub fn with_approximation(
        mut self,
        name: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        self.approximations.push(Approximation {
            name: name.into(),
            detail: detail.into(),
        });
        self
    }

    /// Append one exact route `(name, detail)` (see the `routes` field).
    pub fn with_route(mut self, name: impl Into<String>, detail: impl Into<String>) -> Self {
        self.routes.push(Approximation {
            name: name.into(),
            detail: detail.into(),
        });
        self
    }

    /// Append one setting `(name, detail)` (see the `settings` field).
    pub fn with_setting(mut self, name: impl Into<String>, detail: impl Into<String>) -> Self {
        self.settings.push(Approximation {
            name: name.into(),
            detail: detail.into(),
        });
        self
    }

    /// Add the numerical choices the run has recorded
    /// ([`crate::memory::choices`]) as routes, one per site, with the budget
    /// each was decided from; a choice live memory changed is a warning too. A
    /// choice the SCF reference already carries is not repeated.
    pub fn with_run_choices(mut self) -> Self {
        for c in crate::memory::choices::snapshot() {
            let detail = c.describe();
            let scf = format!("scf {}", c.site);
            if self
                .routes
                .iter()
                .any(|r| (r.name == c.site || r.name == scf) && r.detail == detail)
            {
                continue;
            }
            if c.changed.is_some() {
                self.push_warning(format!("{}: {detail}", c.site));
            } else if c.fitted.is_some() {
                let effect = crate::memory::choices::MORE_MEMORY;
                self.push_warning(format!("{}: {detail}. {effect}", c.site));
            }
            self = self.with_route(c.site, detail);
        }
        self
    }

    /// Add one warning (builder form of [`Self::push_warning`]).
    pub fn warn(mut self, w: impl Into<String>) -> Self {
        self.push_warning(w);
        self
    }

    /// Add one warning; an exact duplicate of one already held is dropped.
    pub fn push_warning(&mut self, w: impl Into<String>) {
        let w = w.into();
        if !self.warnings.contains(&w) {
            self.warnings.push(w);
        }
    }

    /// Add every warning of `ws`, in order, through [`Self::push_warning`].
    pub fn extend_warnings<I, S>(&mut self, ws: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for w in ws {
            self.push_warning(w);
        }
    }

    /// Lower the grade to at most `ceiling`. When this lowers it, the
    /// reason is recorded as a warning; a ceiling at or above the current
    /// grade changes nothing. There is no way to raise a grade.
    pub fn cap_grade(mut self, ceiling: Grade, reason: impl Into<String>) -> Self {
        if ceiling < self.grade {
            let from = self.grade;
            self.grade = ceiling;
            self.push_warning(format!(
                "grade capped from {from} to {ceiling}: {}",
                reason.into()
            ));
        }
        self
    }

    /// The certificate as JSON (CLI run log, Python).
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("Certificate serializes (no non-finite floats)")
    }
}

/// `items` with each name prefixed `scf ` (a reference's entries as a
/// post-SCF certificate carries them).
fn scf_prefixed(items: &[Approximation]) -> impl Iterator<Item = Approximation> + '_ {
    items.iter().map(|a| Approximation {
        name: format!("scf {}", a.name),
        detail: a.detail.clone(),
    })
}

/// One `  <key>= name: detail` line per item.
fn write_named(f: &mut fmt::Formatter<'_>, key: &str, items: &[Approximation]) -> fmt::Result {
    for a in items {
        writeln!(f, "  {key}= {}: {}", a.name, a.detail)?;
    }
    Ok(())
}

impl fmt::Display for Certificate {
    /// A fixed-width block for printouts, one `key = value` per line.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "certificate")?;
        writeln!(f, "  capability  = {}", self.capability)?;
        match &self.build {
            Some(b) => writeln!(f, "  build       = {b}")?,
            None => writeln!(f, "  build       = unstamped")?,
        }
        match &self.grade_source {
            Some(s) => writeln!(f, "  grade       = {} ({s})", self.grade)?,
            None => writeln!(f, "  grade       = {}", self.grade)?,
        }
        match &self.measured_error {
            Some(e) => writeln!(
                f,
                "  error       = {} {:.1e} {} vs {} ({})",
                e.quantity, e.value, e.units, e.reference, e.evidence
            )?,
            None => writeln!(f, "  error       = none recorded")?,
        }
        if self.approximations.is_empty() {
            writeln!(f, "  approx      = none")?;
        }
        write_named(f, "approx      ", &self.approximations)?;
        write_named(f, "route       ", &self.routes)?;
        write_named(f, "setting     ", &self.settings)?;
        match self.precision.as_ref().and_then(|p| p.get("precision")) {
            Some(serde_json::Value::String(p)) => writeln!(f, "  precision   = {p}")?,
            _ => writeln!(f, "  precision   = not recorded")?,
        }
        for b in &self.blocks {
            writeln!(
                f,
                "  block       = {} {} ({} uses)",
                b.object,
                b.basis.name,
                b.uses.len()
            )?;
        }
        for w in &self.warnings {
            writeln!(f, "  warning     = {w}")?;
        }
        Ok(())
    }
}

/// Workspace root at RUN time (see ferric-cli's
/// `grades_match_cli_warnings.rs` for why not `CARGO_MANIFEST_DIR` alone).
#[cfg(test)]
fn workspace_root() -> std::path::PathBuf {
    use std::path::{Path, PathBuf};
    let looks_like_root = |p: &Path| {
        p.join("Cargo.toml").is_file() && p.join("site").is_dir() && p.join("crates").is_dir()
    };
    if let Ok(cwd) = std::env::current_dir() {
        let mut here: Option<&Path> = Some(cwd.as_path());
        while let Some(p) = here {
            if looks_like_root(p) {
                return p.to_path_buf();
            }
            here = p.parent();
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/ferric-core sits two levels below the workspace root")
        .to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn full() -> Certificate {
        Certificate::for_method_kind("rimp2")
            .with_build(BuildStamp::new(
                "0.5.0.dev1",
                "testcommit-0123456789",
                Some(true),
            ))
            .with_approximation("ri", "aux cc-pvdz-ri")
            .with_measured_error(
                MeasuredError::new("energy", 1e-8, "Ha", "PySCF", "x_rimp2.json").unwrap(),
            )
            .with_precision(&PrecisionRecord::f64())
            .warn("w1")
    }

    #[test]
    fn serialization_round_trips() {
        for c in [full(), Certificate::ungraded("x")] {
            let s = serde_json::to_string(&c).unwrap();
            let back: Certificate = serde_json::from_str(&s).unwrap();
            assert_eq!(back, c);
            assert_eq!(
                c.to_json(),
                serde_json::from_str::<serde_json::Value>(&s).unwrap()
            );
        }
        let j = full().to_json();
        assert_eq!(j["grade"], "proven");
        assert_eq!(j["build"]["dirty"], true);
        assert_eq!(j["precision"]["precision"], "f64");
        // Strict: an unknown key is an error, not ignored.
        let mut bad = j.clone();
        bad["grde"] = serde_json::json!("proven");
        assert!(serde_json::from_value::<Certificate>(bad).is_err());
    }

    #[test]
    fn display_formats_every_field() {
        let s = full().to_string();
        let want = "certificate\n\
                    \x20 capability  = rimp2\n\
                    \x20 build       = 0.5.0.dev1 testcommit-0 (dirty)\n\
                    \x20 grade       = Proven (site/src/reference/validation.md)\n\
                    \x20 error       = energy 1.0e-8 Ha vs PySCF (x_rimp2.json)\n\
                    \x20 approx      = ri: aux cc-pvdz-ri\n\
                    \x20 precision   = f64\n\
                    \x20 warning     = w1\n";
        assert_eq!(s, want);
        let u = Certificate::ungraded("x").to_string();
        assert!(u.contains("build       = unstamped"), "{u}");
        assert!(u.contains("grade       = not graded\n"), "{u}");
        assert!(u.contains("error       = none recorded"), "{u}");
        assert!(u.contains("approx      = none"), "{u}");
        assert!(u.contains("precision   = not recorded"), "{u}");
        assert!(!u.contains("warning"), "{u}");
    }

    #[test]
    fn warnings_accumulate_in_order_without_duplicates() {
        let mut c = Certificate::ungraded("x").warn("a").warn("b");
        c.push_warning("a");
        c.extend_warnings(["c", "b", "d"]);
        assert_eq!(c.warnings, ["a", "b", "c", "d"]);
    }

    #[test]
    fn ungraded_is_the_default_and_unknown_kinds_get_it() {
        assert_eq!(Grade::default(), Grade::Ungraded);
        let c = Certificate::for_method_kind("not-a-kind");
        assert_eq!(c.grade, Grade::Ungraded);
        assert_eq!(c.grade_source, None);
        assert_eq!(method_kind_grade("not-a-kind"), Grade::Ungraded);
        assert_eq!(Certificate::ungraded("rhf").grade, Grade::Ungraded);
    }

    #[test]
    fn cap_grade_only_lowers_and_says_why() {
        let c = Certificate::for_method_kind("rhf");
        let same = c.clone().cap_grade(Grade::Proven, "no-op");
        assert_eq!(same, c, "a ceiling at the grade changes nothing");
        let low = c.cap_grade(Grade::Smoke, "because");
        assert_eq!(low.grade, Grade::Smoke);
        assert_eq!(low.warnings, ["grade capped from Proven to Smoke: because"]);
        let still = low.cap_grade(Grade::Proven, "try to raise");
        assert_eq!(still.grade, Grade::Smoke, "cap_grade must never raise");
    }

    #[test]
    fn post_scf_inherits_the_reference() {
        let stamp = BuildStamp::new("0.5.0", "abc", Some(false));
        let scf = Certificate::for_method_kind("rhf")
            .with_build(stamp.clone())
            .with_approximation("ri-j", "aux def2-universal-jkfit")
            .warn("w");
        let c = Certificate::for_post_scf("ccsd(t)", &scf)
            .with_ri("cc-pvdz-ri")
            .with_frozen_core(0)
            .with_frozen_core(1);
        assert_eq!(c.capability, "ccsd(t)");
        assert_eq!(c.grade, Grade::ProvenNarrow, "Proven reference: no cap");
        assert_eq!(c.build, Some(stamp));
        let names: Vec<&str> = c.approximations.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["scf ri-j", "ri", "frozen-core"]);
        assert_eq!(c.approximations[1].detail, "aux cc-pvdz-ri");
        assert_eq!(c.warnings, ["scf reference: w"]);
        assert_eq!(c.precision, None);

        // An unconverged (ungraded) reference caps the post-SCF grade.
        let bad = Certificate::for_method_kind("rhf").cap_grade(Grade::Ungraded, "not converged");
        let c = Certificate::for_post_scf("rimp2", &bad);
        assert_eq!(c.grade, Grade::Ungraded);
        assert_eq!(
            c.warnings,
            [
                "scf reference: grade capped from Proven to not graded: not converged",
                "grade capped from Proven to not graded: the SCF reference (rhf) is not graded",
            ]
        );
        // An own build stamp is kept over the reference's.
        let own = BuildStamp::new("x", "own", None);
        let c = Certificate::ungraded("gw")
            .with_build(own.clone())
            .with_reference(&scf);
        assert_eq!(c.build, Some(own));
    }

    #[test]
    fn measured_error_rejects_non_finite_and_negative() {
        for v in [f64::NAN, f64::INFINITY, -1e-9] {
            assert!(MeasuredError::new("e", v, "Ha", "r", "t").is_err(), "{v}");
        }
        assert!(MeasuredError::new("e", 0.0, "Ha", "r", "t").is_ok());
    }

    #[test]
    fn grade_cells_parse_strictly() {
        let cases = [
            ("[Proven](#anchors)", Grade::Proven),
            ("Proven", Grade::Proven),
            ("**Smoke**", Grade::Smoke),
            (
                "[Proven (narrow, closed shell)](#anchors)",
                Grade::ProvenNarrow,
            ),
            ("Proven (narrow)", Grade::ProvenNarrow),
            ("Spike", Grade::Spike),
            ("Stub / none", Grade::Stub),
            ("not graded", Grade::Ungraded),
        ];
        for (cell, g) in cases {
            assert_eq!(Grade::parse_page_cell(cell), Ok(g), "{cell}");
        }
        for bad in ["", "proven", "Proven (pending PR #1)", "Smoke-ish"] {
            assert!(Grade::parse_page_cell(bad).is_err(), "{bad:?}");
        }
        // Every variant's page spelling parses back to itself.
        for g in [
            Grade::Ungraded,
            Grade::Stub,
            Grade::Spike,
            Grade::Smoke,
            Grade::ProvenNarrow,
            Grade::Proven,
        ] {
            assert_eq!(Grade::parse_page_cell(g.as_str()), Ok(g));
        }
    }

    /// kind -> grade cell of the table under [`GRADE_SOURCE_HEADING`]; the
    /// Grade column is located by its header.
    fn page_grades(page: &str) -> BTreeMap<String, Grade> {
        let start = page.find(GRADE_SOURCE_HEADING).expect("matrix heading");
        let cells = |row: &str| -> Vec<String> {
            row.trim()
                .trim_matches('|')
                .replace("\\|", "\u{0}")
                .split('|')
                .map(|c| c.replace('\u{0}', "|").trim().to_string())
                .collect()
        };
        let mut rows = page[start..]
            .lines()
            .skip_while(|l| !l.trim_start().starts_with('|'))
            .take_while(|l| l.trim_start().starts_with('|'));
        let header = cells(rows.next().expect("header row"));
        let col = header
            .iter()
            .position(|h| h == "Grade")
            .expect("Grade column");
        let mut out = BTreeMap::new();
        for row in rows.skip(1) {
            let c = cells(row);
            let kind = c[0].trim_matches('`').to_string();
            let g = Grade::parse_page_cell(&c[col]).unwrap_or_else(|e| panic!("`{kind}`: {e}"));
            assert!(out.insert(kind.clone(), g).is_none(), "`{kind}` twice");
        }
        out
    }

    /// `(task, kind)` pairs whose task cell of the matrix is not `—`.
    fn page_task_rows(page: &str) -> std::collections::BTreeSet<(String, String)> {
        let start = page.find(GRADE_SOURCE_HEADING).expect("matrix heading");
        let cells = |row: &str| -> Vec<String> {
            row.trim()
                .trim_matches('|')
                .replace("\\|", "\u{0}")
                .split('|')
                .map(|c| c.replace('\u{0}', "|").trim().to_string())
                .collect()
        };
        let table: Vec<&str> = page[start..]
            .lines()
            .skip_while(|l| !l.trim_start().starts_with('|'))
            .take_while(|l| l.trim_start().starts_with('|'))
            .collect();
        let header = cells(table[0]);
        let mut out = std::collections::BTreeSet::new();
        for task in ["optimize", "frequencies"] {
            let head = format!("`task = \"{task}\"`");
            let col = header
                .iter()
                .position(|h| *h == head)
                .unwrap_or_else(|| panic!("{head} column"));
            for row in &table[2..] {
                let c = cells(row);
                if c[col] != "\u{2014}" && !c[col].contains("not graded") {
                    out.insert((task.to_string(), c[0].trim_matches('`').to_string()));
                }
            }
        }
        out
    }

    #[test]
    fn task_grade_caps_match_the_page() {
        let path = workspace_root().join(GRADE_SOURCE_PAGE);
        let page =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let start = page.find(GRADE_SOURCE_HEADING).expect("matrix heading");
        let rows: Vec<&str> = page[start..]
            .lines()
            .skip_while(|l| !l.trim_start().starts_with('|'))
            .take_while(|l| l.trim_start().starts_with('|'))
            .collect();
        for &(task, kind, ceiling) in TASK_KIND_GRADE_CAPS {
            let head = format!("`task = \"{task}\"`");
            let col = rows[0]
                .trim()
                .trim_matches('|')
                .split('|')
                .position(|h| h.trim() == head)
                .expect("task column");
            let prefix = format!("| `{kind}` |");
            let row = rows.iter().find(|r| r.starts_with(&prefix)).expect("row");
            let cell = row.trim().trim_matches('|').split('|').nth(col).unwrap();
            assert!(
                cell.contains(&ceiling.to_string()),
                "{task}:{kind} cell {cell:?} does not name {ceiling}"
            );
            assert!(TASK_KIND_ROWS.contains(&(task, kind)));
        }
        let c = Certificate::for_task(
            "optimize",
            "scs-mp2",
            &Certificate::for_method_kind("scs-mp2"),
        );
        assert_eq!(c.grade, Grade::ProvenNarrow);
        let c = Certificate::for_task(
            "optimize",
            "oo-rimp2",
            &Certificate::for_method_kind("oo-rimp2"),
        );
        assert_eq!(c.grade, Grade::ProvenNarrow);
        let c = Certificate::for_task(
            "optimize",
            "att-rimp2",
            &Certificate::for_method_kind("att-rimp2"),
        );
        assert_eq!(c.grade, Grade::ProvenNarrow);
    }

    #[test]
    fn task_kind_rows_match_the_page() {
        let path = workspace_root().join(GRADE_SOURCE_PAGE);
        let page =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let ours: std::collections::BTreeSet<(String, String)> = TASK_KIND_ROWS
            .iter()
            .map(|&(t, k)| (t.to_string(), k.to_string()))
            .collect();
        assert_eq!(ours, page_task_rows(&page));
    }

    #[test]
    fn settings_are_printed_and_carried_by_the_post_scf_certificate() {
        let scf = Certificate::for_method_kind("rhf").with_setting("convergence", "RMS < 1e-6");
        assert!(scf
            .to_string()
            .contains("  setting     = convergence: RMS < 1e-6\n"));
        let mp2 = Certificate::for_post_scf("rimp2", &scf);
        assert_eq!(mp2.settings.len(), 1);
        assert_eq!(mp2.settings[0].name, "scf convergence");
        // None recorded: no key, so older readers see the same JSON.
        let bare = Certificate::for_method_kind("rhf").to_json();
        assert!(bare.get("settings").is_none());
    }

    #[test]
    fn for_task_caps_at_the_reference_and_flags_ungraded_pairs() {
        let proven = Certificate::for_method_kind("rhf");
        let c = Certificate::for_task("optimize", "rhf", &proven);
        assert_eq!(c.capability, "optimize:rhf");
        assert_eq!(c.grade, Grade::Proven);
        assert_eq!(c.grade_source.as_deref(), Some(GRADE_SOURCE_PAGE));
        // A reference below the kind's grade lowers it.
        let weak = Certificate::for_method_kind("rhf").cap_grade(Grade::Smoke, "test");
        assert_eq!(
            Certificate::for_task("frequencies", "rhf", &weak).grade,
            Grade::Smoke
        );
        // No row for the pair: ungraded, with the reason, even on a Proven reference.
        let n = Certificate::for_task("frequencies", "scs-mp2", &proven);
        assert_eq!(n.grade, Grade::Ungraded);
        assert!(n.grade_source.is_none());
        assert!(
            n.warnings.iter().any(|w| w.contains("grades no task")),
            "{n}"
        );
    }

    #[test]
    fn method_kind_grades_match_the_page() {
        let path = workspace_root().join(GRADE_SOURCE_PAGE);
        let page =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let on_page = page_grades(&page);
        assert!(on_page.len() >= 20, "parsed only {} rows", on_page.len());
        let ours: BTreeMap<String, Grade> = METHOD_KIND_GRADES
            .iter()
            .map(|&(k, g)| (k.to_string(), g))
            .collect();
        assert_eq!(
            ours.len(),
            METHOD_KIND_GRADES.len(),
            "duplicate kind in METHOD_KIND_GRADES"
        );
        assert_eq!(
            ours, on_page,
            "METHOD_KIND_GRADES disagrees with {GRADE_SOURCE_PAGE}"
        );
    }
}
