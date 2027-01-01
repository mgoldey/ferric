//! `[cell]`: a periodic system, and the plan a periodic run follows.

use super::geometry::parse_coord_system;
use super::Config;
use crate::methods;
use crate::methods::Functional;
use serde::Deserialize;

// ---------------------------------------------------------------------------
// [cell]: periodic systems (the ferric-pbc drivers)
// ---------------------------------------------------------------------------

/// Ångström -> Bohr: the factor ferric-core's XYZ parser uses, so a lattice
/// given in Å and the atoms read from the XYZ are converted identically.
pub const ANGSTROM_TO_BOHR: f64 = ferric_core::units::ANGSTROM_TO_BOHR;

/// `[cell]` — a 3-D periodic system. The `[molecule]` XYZ supplies the atoms
/// of the reference cell (Å, as every XYZ); this section supplies the lattice
/// and the periodic knobs. Every knob mirrors a keyword of the Python
/// periodic bindings (`run_rhf_gamma`, `run_uhf_gamma`, ..., `run_drpa_kpts`)
/// and is STRICT: an unknown value, or a knob the selected route would
/// ignore, is an error (see [`periodic_plan`]).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct CellCfg {
    /// Lattice vectors as ROWS, `[[ax,ay,az],[bx,by,bz],[cx,cy,cz]]`, in `unit`.
    pub lattice: [[f64; 3]; 3],
    /// Unit of `lattice`, `omega` (its inverse), `neighbour_cutoff` and `neighbour_switch`:
    /// `"angstrom"` (default) or `"bohr"`.
    pub unit: Option<String>,
    /// k-point mesh `[n1, n2, n3]`. Absent = the Gamma point only (the Gamma
    /// drivers). Present (even `[1, 1, 1]`) = the k-point drivers, which
    /// exist for `rhf`, `uhf`, `rimp2` and `pdep-rpa` only.
    pub kmesh: Option<[usize; 3]>,
    /// Mesh centring (`kmesh` only): `"gamma"` (default) or `"mp"`.
    pub centring: Option<String>,
    /// Exchange G = 0 treatment: `"ewald"` (default) or `"none"`.
    pub exxdiv: Option<String>,
    /// J/K builder: `"dense"` (default; toy-scale dense AFT oracle) or
    /// `"rsgdf"` (range-separated GDF; requires `auxbasis`).
    pub jk: Option<String>,
    /// RS-GDF auxiliary basis (bundled name); `jk = "rsgdf"` only.
    pub auxbasis: Option<String>,
    /// Opt-in RS-GDF range split (`ferric_pbc::rsgdf::RangeSplit`): `false`
    /// (default, off), `true` (λ = `DEFAULT_RANGE_SPLIT_LAMBDA`) or a
    /// positive number (λ). `jk = "rsgdf"` with `task = "energy"` only
    /// (Gamma point or `kmesh`).
    pub range_split: Option<RangeSplitKey>,
    /// Nuclear-attraction Ewald split, in `unit`⁻¹ (> 0). Absent =
    /// `ferric_pbc::hcore::default_hcore_omega`:
    /// `min(2.5 sqrt(pi) / volume^(1/3), 0.9636 Bohr⁻¹)` (the cap puts the
    /// hcore G sphere on the RS-GDF one, so with `gdf_omega` set it is
    /// `0.9636 · gdf_omega`). A given value is used as is.
    pub omega: Option<f64>,
    /// RS-GDF Ewald split ω_gdf, in `unit`⁻¹ like `omega` (finite, > 0);
    /// `jk = "rsgdf"` only. Absent = `ferric_pbc::rsgdf::DEFAULT_RSGDF_OMEGA`
    /// (1 Bohr⁻¹), today's build bit for bit. Any value gives the same
    /// energy up to the fit's truncation; it moves work between the SR
    /// lattice sums (radii ∝ 1/ω) and the LR G sphere (|G| ≤ 2ω√ln(1/p)).
    /// With `omega` absent, the default hcore split's cap follows it
    /// (`ferric_pbc::hcore::default_hcore_omega_for_gdf`). The string
    /// `"auto"` (opt-in; the default stays 1 Bohr⁻¹) lets ferric pick ω from
    /// a cost model of this cell (`ferric_pbc::rsgdf::auto_omega`): Gamma
    /// point, task = "energy" only, refused elsewhere by name.
    pub gdf_omega: Option<GdfOmegaKey>,
    /// Column rotation of generally contracted shells in the short-range
    /// walks (`ferric_pbc::SrColumnRotation` on both the RS-GDF SR 3-centre
    /// sum and the hcore SR attraction). Absent (default): on for a
    /// `jk = "rsgdf"` run (Gamma or `kmesh` energy, and the Gamma
    /// `task = "optimize"`: the forces differentiate the same rotated walks),
    /// off with `jk = "dense"`. `false`:
    /// off (the unrotated build bit for bit). `true`: on, refused by name
    /// where it cannot be honoured (see `resolve_sr_column_rotation`). Same
    /// energy to the screening precision, fewer SR integral calls on
    /// cc-pVXZ-style bases.
    pub sr_column_rotation: Option<bool>,
    /// Cap on the dense AFT ERI tensor, GiB (> 0; default 0.5); `jk =
    /// "dense"` only.
    pub max_eri_gb: Option<f64>,
    /// Open-shell SCF with `exxdiv = "ewald"` only: `"staged"` (default) or
    /// `"direct"`.
    pub ewald_start: Option<String>,
    /// `rimp2` / `pdep-rpa` only, REQUIRED there: `"shifted"` or `"unshifted"`.
    pub denominators: Option<String>,
    /// Frozen core orbitals (`rimp2` / `pdep-rpa` only; default 0).
    pub frozen_core: Option<usize>,
    /// dRPA frequency points (`pdep-rpa` only; Gamma needs `jk = "rsgdf"`,
    /// k-point needs `drpa_energy = "quadrature"`). Default 40.
    pub quad_points: Option<usize>,
    /// k-point dRPA energy construction: `"quadrature"` (default),
    /// `"plasmon"` or `"second-order"`. `pdep-rpa` with `kmesh` only.
    pub drpa_energy: Option<String>,
    /// k-point SCF orbital-gradient threshold (`kmesh` only; default 1e-9).
    pub grad_conv: Option<f64>,
    /// Print the analytic 3x3 stress tensor of the converged SCF
    /// (Hartree/Bohr^3 and GPa) and write it to the run log's `run_end`
    /// record. `task = "energy"` on rhf / uhf / rohf / ksdft, at the Gamma
    /// point or with `kmesh`; the same functional and J/K allowlists as the
    /// Python bindings' `with_stress`. Default false.
    pub stress: Option<bool>,
    /// Periodic XC grid radial points (Kohn-Sham routes only; default 75).
    pub n_radial: Option<usize>,
    /// Periodic XC grid Lebedev points (Kohn-Sham routes only; default 302).
    pub n_angular: Option<usize>,
    /// Periodic XC grid image cutoff in `unit` (Kohn-Sham routes only; absent
    /// = no cutoff, the exact partition weights; with `neighbour_switch` W,
    /// max(10 Bohr, covering-radius bound) + W).
    pub neighbour_cutoff: Option<f64>,
    /// Width (in `unit`) of the smooth taper on the XC grid's neighbour mask
    /// (Kohn-Sham routes only; absent or 0 = no taper).
    pub neighbour_switch: Option<f64>,
}

/// The raw `[cell] gdf_omega` value: a positive number (in `unit`⁻¹) or the
/// string `"auto"`. Any other string is a parse error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GdfOmegaKey {
    Value(f64),
    Auto,
}

impl GdfOmegaKey {
    /// The explicit value; `None` for `"auto"`.
    fn value(self) -> Option<f64> {
        match self {
            GdfOmegaKey::Value(w) => Some(w),
            GdfOmegaKey::Auto => None,
        }
    }
}

impl<'de> Deserialize<'de> for GdfOmegaKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = GdfOmegaKey;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a positive number (the RS-GDF omega) or the string \"auto\"")
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<GdfOmegaKey, E> {
                Ok(GdfOmegaKey::Value(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<GdfOmegaKey, E> {
                Ok(GdfOmegaKey::Value(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<GdfOmegaKey, E> {
                Ok(GdfOmegaKey::Value(v as f64))
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<GdfOmegaKey, E> {
                if v == "auto" {
                    Ok(GdfOmegaKey::Auto)
                } else {
                    Err(E::custom(format!(
                        "gdf_omega = {v:?}: the only accepted string is \"auto\" (or give a \
                         positive number)"
                    )))
                }
            }
        }
        d.deserialize_any(V)
    }
}

/// The raw `[cell] range_split` value: a flag or an explicit λ. Resolved
/// (and refused where the route cannot honour it) by [`periodic_plan`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RangeSplitKey {
    Flag(bool),
    Lambda(f64),
}

impl<'de> Deserialize<'de> for RangeSplitKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl serde::de::Visitor<'_> for V {
            type Value = RangeSplitKey;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("false, true, or a positive number (the range-split lambda)")
            }
            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Flag(v))
            }
            fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Lambda(v))
            }
            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Lambda(v as f64))
            }
            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<RangeSplitKey, E> {
                Ok(RangeSplitKey::Lambda(v as f64))
            }
        }
        d.deserialize_any(V)
    }
}

/// Which `ferric-pbc` driver a periodic run dispatches to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeriodicRoute {
    Rhf,
    Rks,
    Uhf,
    Uks,
    Rohf,
    Roks,
    Mp2,
    Drpa,
}

impl PeriodicRoute {
    /// Printed label (`RHF`, `UKS`, `MP2`, ...).
    pub fn label(self) -> &'static str {
        match self {
            PeriodicRoute::Rhf => "RHF",
            PeriodicRoute::Rks => "RKS",
            PeriodicRoute::Uhf => "UHF",
            PeriodicRoute::Uks => "UKS",
            PeriodicRoute::Rohf => "ROHF",
            PeriodicRoute::Roks => "ROKS",
            PeriodicRoute::Mp2 => "MP2",
            PeriodicRoute::Drpa => "dRPA",
        }
    }
    /// A multiplicity-1, even-electron route (RHF/RKS and the correlation
    /// methods on top of RHF).
    pub fn closed_shell(self) -> bool {
        matches!(
            self,
            PeriodicRoute::Rhf | PeriodicRoute::Rks | PeriodicRoute::Mp2 | PeriodicRoute::Drpa
        )
    }
    pub fn open_shell(self) -> bool {
        !self.closed_shell()
    }
    pub fn kohn_sham(self) -> bool {
        matches!(
            self,
            PeriodicRoute::Rks | PeriodicRoute::Uks | PeriodicRoute::Roks
        )
    }
    pub fn correlated(self) -> bool {
        matches!(self, PeriodicRoute::Mp2 | PeriodicRoute::Drpa)
    }
    /// Single k-point capability check: `Ok(())` when a `[cell] kmesh` run
    /// of this route (with `functional` on a Kohn-Sham route) has a driver,
    /// else a typed refusal naming what is not yet supported. This is the
    /// one place to widen when a k-point driver lands (open-shell hybrid
    /// meta-GGA derivatives, range-separated meta-GGA derivatives, ...); the dispatcher in
    /// `periodic.rs` must gain the matching arm.
    ///
    /// Energy gate: LDA, GGA, global hybrids and the range-separated hybrids
    /// (HSE06, CAM-B3LYP, wB97X) on every Kohn-Sham route; the pure
    /// meta-GGAs SCAN / r2SCAN / TPSS on the RKS, UKS and ROKS routes (UKS /
    /// ROKS through the library `resolve_kuks_functional` /
    /// `resolve_kroks_functional`, either J/K); the SCAN0 / TPSSh hybrid
    /// meta-GGAs and the range-separated LC-TMLYP on RKS, UKS and ROKS (the
    /// open-shell ones with force and stress since #731) and, closed shell, the
    /// M06-2X / r2SCAN0 energies (#731). The
    /// force, optimize and stress gates are the separate library allowlist
    /// `ferric_pbc::kxcgrad::check_deriv_functional`.
    pub fn check_kpoint_support(self, functional: Option<&str>) -> Result<(), String> {
        match self {
            PeriodicRoute::Rhf
            | PeriodicRoute::Uhf
            | PeriodicRoute::Rohf
            | PeriodicRoute::Mp2
            | PeriodicRoute::Drpa => Ok(()),
            PeriodicRoute::Rks | PeriodicRoute::Uks | PeriodicRoute::Roks => {
                let f = functional.unwrap_or_default();
                let energy = match self {
                    PeriodicRoute::Rks if ferric_pbc::rsh::is_range_separated(f) => Ok(()),
                    PeriodicRoute::Rks => ferric_pbc::dft::resolve_periodic_functional_mgga(
                        f,
                        ferric_pbc::kxcgrad::is_validated_mgga_energy(f),
                    )
                    .map(|_| ()),
                    PeriodicRoute::Uks => ferric_pbc::kuks::resolve_kuks_functional(f),
                    _ => ferric_pbc::kroks::resolve_kroks_functional(f),
                };
                energy.map_err(|e| {
                    format!(
                        "[cell] kmesh with functional {f:?}: {e}. k-point {} supports {}",
                        self.label(),
                        if self == PeriodicRoute::Rks {
                            "LDA, GGA and global-hybrid functionals, the SCAN / r2SCAN / \
                             TPSS meta-GGAs, the SCAN0 / TPSSh / M06-2X / r2SCAN0 hybrid \
                             meta-GGAs, the LC-TMLYP range-separated meta-GGA and \
                             range-separated hybrids"
                        } else {
                            "LDA, GGA and global-hybrid functionals, the SCAN / r2SCAN / \
                             TPSS meta-GGAs, the SCAN0 / TPSSh hybrid meta-GGAs and the \
                             LC-TMLYP range-separated meta-GGA (energy) and \
                             range-separated hybrids"
                        }
                    )
                })
            }
        }
    }
}

/// The J/K builder of a periodic run.
#[derive(Debug, Clone)]
pub enum PeriodicJk {
    /// Dense pure-AFT ERI, hard-capped at `max_eri_bytes`.
    Dense { max_eri_bytes: usize },
    /// RS-GDF with a bundled aux basis and an optional explicit budget
    /// (`None` = ferric's unified budget chain). `range_split`: the opt-in
    /// split's λ (`None` = off, today's construction bit for bit); only ever
    /// `Some` on an energy run. `gdf_omega_bohr`: the RS-GDF Ewald split
    /// (Bohr⁻¹; `None` = `DEFAULT_RSGDF_OMEGA`, bit for bit).
    /// `gdf_omega_auto`: `[cell] gdf_omega = "auto"` (then `gdf_omega_bohr`
    /// is `None` until `crate::periodic` resolves it from the cell; only
    /// ever `true` on a Gamma-point energy run).
    RsGdf {
        auxbasis: String,
        budget_bytes: Option<usize>,
        range_split: Option<f64>,
        gdf_omega_bohr: Option<f64>,
        gdf_omega_auto: bool,
    },
}

/// Default `[optimize] stress_thresh` (GPa). Read against the force thresholds
/// it accompanies (`g_max` 4.5e-4 Hartree/Bohr is 0.023 eV/Angstrom): 0.1 GPa
/// is CASTEP's default stress tolerance and the same order as Quantum ESPRESSO's
/// `press_conv_thr` (0.05 GPa); it is 100x the ferric stress's agreement with
/// finite differences of its own energy (1e-7 Hartree/Bohr^3 = 0.003 GPa, the
/// anchors of `tests/pbc_stress.rs`), so the test is not decided by noise.
pub const DEFAULT_STRESS_THRESH_GPA: f64 = 0.1;

/// The resolved `[optimize] cell` of a periodic optimization (`cell` is not
/// `"fixed"`).
#[derive(Debug, Clone)]
pub struct CellRelaxPlan {
    pub mode: ferric_pbc::cellopt::CellMode,
    /// External pressure, GPa.
    pub pressure_gpa: f64,
    /// `max |sigma + P I|` below which the stress counts as converged, GPa.
    pub stress_thresh_gpa: f64,
}

/// A fully validated periodic run: what `crate::periodic` executes. Every
/// field is resolved (units converted to Bohr, strings parsed, the Python
/// bindings' defaults filled in where a key was not written).
#[derive(Debug, Clone)]
pub struct PeriodicPlan {
    pub route: PeriodicRoute,
    /// XC functional (Kohn-Sham routes only).
    pub functional: Option<String>,
    pub lattice_bohr: [[f64; 3]; 3],
    /// `true` when `[cell] unit = "bohr"` (for the printout only).
    pub unit_bohr: bool,
    pub omega_bohr: Option<f64>,
    pub exxdiv: ferric_pbc::ExxDiv,
    pub jk: PeriodicJk,
    /// `Some` = k-point drivers.
    pub kmesh: Option<([usize; 3], ferric_pbc::MeshCentring)>,
    /// Open-shell routes: how an `exxdiv = "ewald"` SCF starts.
    pub ewald_start: ferric_pbc::EwaldStart,
    pub denominators: Option<ferric_pbc::Mp2Denominators>,
    pub frozen_core: usize,
    pub quad_points: Option<usize>,
    pub drpa_energy: ferric_pbc::KDrpaEnergy,
    pub max_iter: usize,
    /// `[scf] max_iter` was written. When it was not, the ROKS route keeps
    /// `GammaRoksConfig::new`'s own cap (600 for a hybrid, with its level
    /// shift) instead of `max_iter` (200).
    pub max_iter_explicit: bool,
    /// Gamma SCF density threshold.
    pub density_conv: f64,
    /// k-point SCF energy threshold (per cell).
    pub energy_conv: f64,
    /// k-point SCF orbital-gradient threshold.
    pub grad_conv: f64,
    /// k-point ROHF / ROKS `[scf] level_shift` (Hartree) where WRITTEN;
    /// `None` = the solver's automatic shift (0.05, ramped out, for a hybrid
    /// ROKS; 0 for LDA/GGA and ROHF; `ferric_pbc::kroks::KRohfConfig`).
    pub level_shift: Option<f64>,
    pub n_radial: usize,
    pub n_angular: usize,
    pub neighbour_cutoff_bohr: Option<f64>,
    /// `[cell] neighbour_switch` in Bohr (0 = no taper).
    pub neighbour_switch_bohr: f64,
    /// The resolved `[cell] sr_column_rotation`: the hcore and RS-GDF builds
    /// run their SR walks column-rotated. Only ever `true` with `jk =
    /// "rsgdf"` (the default there).
    pub sr_column_rotation: bool,
    /// Why `sr_column_rotation` resolved as it did (header and run log),
    /// e.g. `"on (default)"` or `"off (default: kmesh ...)"`.
    pub sr_column_rotation_note: &'static str,
    /// `method.task = "optimize"`: Gamma-point SCF routes (RHF/UHF/ROHF/RKS/
    /// UKS/ROKS) and k-point RHF/UHF, either J/K; atoms at a fixed lattice unless
    /// `cell_relax` (`[optimize] cell`) relaxes the lattice with them.
    pub optimize: bool,
    /// `[optimize] cell = "full" | "isotropic"`: the lattice relaxes with the
    /// atoms (`None` = fixed lattice, today's optimize bit for bit).
    pub cell_relax: Option<CellRelaxPlan>,
    /// `[cell] stress = true`: a `task = "energy"` run (Gamma point or k-point
    /// mesh) also computes and prints the analytic stress tensor (the gates of
    /// the Python `with_stress` path: `ferric_pbc::kxcgrad::
    /// check_kpoint_deriv_*` at a mesh, `ferric_pbc::dft::check_gamma_*_request`
    /// at the Gamma point).
    pub stress: bool,
}

/// The error of a kind that is a density functional and got none.
pub(super) fn require_functional(kind: &str, functional: Option<&str>) -> Result<(), String> {
    match (methods::entry(kind).functional, functional) {
        (Functional::Dft { required: true }, None) => Err(format!(
            "method.kind = \"{kind}\" needs a functional: set [dft] functional, for example \
             \"PBE\", \"PBE0\" or \"wB97X-V\" (\"LDA\" was the default before)"
        )),
        _ => Ok(()),
    }
}

/// `method.kind` (+ `[dft] functional`, multiplicity) -> periodic route,
/// mirroring the molecular `Config::dispatch_kind`: `rhf`/`uhf`/`rohf` with a
/// functional are RKS/UKS/ROKS, `ksdft` is RKS (UKS for an open shell),
/// with the functional required.
fn periodic_route(
    kind: &str,
    functional: Option<&str>,
    multiplicity: usize,
) -> Result<(PeriodicRoute, Option<String>), String> {
    let m = methods::entry(kind);
    let Some(routes) = m.periodic else {
        return Err(format!(
            "method.kind = \"{kind}\" is not implemented for periodic systems ([cell] is \
             present). Periodic kinds: {}",
            methods::quoted(|m| m.periodic.is_some())
        ));
    };
    require_functional(kind, functional)?;
    let picks_its_shell = matches!(m.functional, Functional::Dft { required: true });
    let functional = functional.map(str::to_string);
    let route = match (&functional, routes.ks) {
        (None, _) => routes.hf,
        (Some(_), None) => {
            return Err(format!(
                "[dft] functional is not read by periodic method.kind = \"{kind}\" (its \
                 reference is periodic RHF); remove it"
            ))
        }
        // `ksdft` picks its shell from the multiplicity.
        (Some(_), Some(_)) if picks_its_shell && multiplicity > 1 => PeriodicRoute::Uks,
        (Some(_), Some(ks)) => ks,
    };
    Ok((route, functional))
}

/// The keys written in the raw TOML table `section` (empty if absent).
pub(super) fn raw_keys<'a>(raw: &'a toml::Value, section: &str) -> Vec<&'a str> {
    raw.get(section)
        .and_then(|v| v.as_table())
        .map(|t| t.keys().map(String::as_str).collect())
        .unwrap_or_default()
}

/// A finite, strictly positive float knob.
fn cell_positive(name: &str, v: f64) -> Result<f64, String> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("[cell] {name} must be finite and > 0, got {v}"))
    }
}

/// Resolve `[cell] gdf_omega` (in `unit`⁻¹) to Bohr⁻¹. RS-GDF only: the
/// dense J/K has no RS-GDF split, so a value there is refused by name
/// (checked before the value, which that path never reads). `"auto"` is
/// `Ok(None)` here (no explicit value; `ferric_pbc::rsgdf::auto_omega`
/// chooses it from the cell at run time, see [`resolve_gdf_omega_auto`]).
fn resolve_gdf_omega(
    key: Option<GdfOmegaKey>,
    rsgdf: bool,
    to_bohr: f64,
) -> Result<Option<f64>, String> {
    let Some(key) = key else {
        return Ok(None);
    };
    if !rsgdf {
        return Err(gdf_omega_dense_message(key));
    }
    key.value()
        .map(|w| cell_positive("gdf_omega", w).map(|v| v / to_bohr))
        .transpose()
}

/// The refusal of any `gdf_omega` value with `jk = "dense"`.
fn gdf_omega_dense_message(key: GdfOmegaKey) -> String {
    let shown = match key {
        GdfOmegaKey::Value(w) => w.to_string(),
        GdfOmegaKey::Auto => "\"auto\"".into(),
    };
    format!(
        "[cell] gdf_omega = {shown} is the RS-GDF Ewald split and is ignored by jk = \
         \"dense\"; set jk = \"rsgdf\" (with an auxbasis) or drop gdf_omega. The \
         nuclear-attraction split is [cell] omega"
    )
}

/// `gdf_omega = "auto"` is calibrated for the Gamma-point energy build only:
/// the k-point builds (full G sphere, different walk) and the optimizer's
/// derivative builds (no range split) were not measured, so
/// it is refused there by name rather than half-applied.
fn resolve_gdf_omega_auto(
    key: Option<GdfOmegaKey>,
    kpoints: bool,
    optimize: bool,
) -> Result<bool, String> {
    if key != Some(GdfOmegaKey::Auto) {
        return Ok(false);
    }
    if kpoints {
        return Err(
            "[cell] gdf_omega = \"auto\" is calibrated for the Gamma-point build; \
                    with kmesh set a number (or drop gdf_omega for the default 1 Bohr^-1)"
                .into(),
        );
    }
    if optimize {
        return Err(
            "[cell] gdf_omega = \"auto\" is calibrated for energy runs; with task = \
                    \"optimize\" set a number (or drop gdf_omega for the default 1 Bohr^-1)"
                .into(),
        );
    }
    Ok(true)
}

/// Resolve the opt-in `[cell] range_split` key. Energy runs (Gamma or
/// kmesh) on jk = "rsgdf" only. `false` is today's construction, which every
/// route runs, so it is accepted anywhere. An explicit λ must be finite and
/// > 0. Whether a force or stress may be asked of the split is the library
/// gate's ([`check_split_deriv_request`]).
fn resolve_range_split(key: Option<RangeSplitKey>, rsgdf: bool) -> Result<Option<f64>, String> {
    let lambda = match key {
        None | Some(RangeSplitKey::Flag(false)) => return Ok(None),
        Some(RangeSplitKey::Lambda(l)) => cell_positive("range_split", l)?,
        Some(RangeSplitKey::Flag(true)) => ferric_pbc::rsgdf::DEFAULT_RANGE_SPLIT_LAMBDA,
    };
    if !rsgdf {
        return Err(
            "[cell] range_split partitions the RS-GDF short-range sums and requires \
             jk = \"rsgdf\"; jk = \"dense\" would ignore it"
                .into(),
        );
    }
    Ok(Some(lambda))
}

/// The library's range-split derivative gate
/// (`ferric_pbc::rsgdf::split_gate::check_range_split_deriv`, the one the
/// Python `with_gradient` / `with_stress` run, so the two cannot diverge) for
/// a plan whose `jk` carries a split; `what` names the request in this CLI's
/// vocabulary. No split passes.
fn check_split_deriv_request(
    route: PeriodicRoute,
    functional: Option<&str>,
    jk: &PeriodicJk,
    kpoints: bool,
    deriv: ferric_pbc::kxcgrad::Deriv,
    what: &str,
) -> Result<(), String> {
    use ferric_pbc::rsgdf::split_gate::{
        check_range_split_deriv, SplitDerivRequest, SplitDerivRoute,
    };
    let PeriodicJk::RsGdf {
        range_split: Some(lambda),
        ..
    } = jk
    else {
        return Ok(());
    };
    let route = match route {
        PeriodicRoute::Rhf => SplitDerivRoute::Rhf,
        PeriodicRoute::Uhf => SplitDerivRoute::Uhf,
        PeriodicRoute::Rohf => SplitDerivRoute::Rohf,
        PeriodicRoute::Rks => SplitDerivRoute::Rks,
        PeriodicRoute::Uks => SplitDerivRoute::Uks,
        PeriodicRoute::Roks => SplitDerivRoute::Roks,
        // Correlated routes are refused before any derivative gate.
        PeriodicRoute::Mp2 | PeriodicRoute::Drpa => return Ok(()),
    };
    let req = SplitDerivRequest {
        route,
        functional,
        lambda: *lambda,
        gamma_point: !kpoints,
    };
    check_range_split_deriv(&req, &[deriv]).map_err(|e| format!("{what}: {e}"))
}

/// Resolve the `[cell] sr_column_rotation` key to `(on, note)`. `false` is
/// the unrotated build, which every route runs, so it is accepted anywhere.
/// Absent (the default) is ON exactly where `true` is accepted and silently
/// OFF elsewhere (the note says why). `true` is refused by name wherever it
/// cannot be honoured:
///
/// * `jk = "dense"`: the rotation is a cost knob of the RS-GDF SR 3-centre
///   walk; the dense AFT oracle has no such walk, and rotating only the
///   hcore SR attraction there would buy nothing measurable, so the key is
///   refused rather than half-applied (and the default keeps the dense
///   oracle unrotated).
///
/// `kmesh` accepts it: the k-point hcore and RS-GDF energy builders run the
/// same rotated walks, back-transformed before the phase contraction.
/// `task = "optimize"` accepts it (Gamma point and k-point RHF/UHF): the force
/// builders differentiate the same rotated walks the energy runs.
fn resolve_sr_column_rotation(
    key: Option<bool>,
    rsgdf: bool,
) -> Result<(bool, &'static str), String> {
    match key {
        Some(false) => Ok((false, "off (sr_column_rotation = false)")),
        None if !rsgdf => Ok((false, "off (default: not applied with jk = \"dense\")")),
        None => Ok((true, "on (default)")),
        Some(true) if !rsgdf => Err(
            "[cell] sr_column_rotation rotates the RS-GDF short-range walks and requires \
             jk = \"rsgdf\" (with an auxbasis); jk = \"dense\" would ignore it"
                .into(),
        ),
        Some(true) => Ok((true, "on (sr_column_rotation = true)")),
    }
}

/// Resolve the short-range knobs of `[cell]` once the J/K, the mesh and the
/// task are known: the range split (installed into an RS-GDF `jk`) and the
/// SR column rotation (`(on, note)`).
fn resolve_sr_knobs(
    c: &CellCfg,
    jk: PeriodicJk,
    rsgdf: bool,
    kpoints: bool,
    optimize: bool,
) -> Result<(PeriodicJk, (bool, &'static str)), String> {
    let range_split = resolve_range_split(c.range_split, rsgdf)?;
    let rotation = resolve_sr_column_rotation(c.sr_column_rotation, rsgdf)?;
    let auto = resolve_gdf_omega_auto(c.gdf_omega, kpoints, optimize)?;
    Ok((jk_with_sr_knobs(jk, range_split, auto), rotation))
}

/// Install the resolved range split and the `gdf_omega = "auto"` flag into an
/// RS-GDF J/K choice; the dense builder has neither and passes through
/// unchanged.
fn jk_with_sr_knobs(jk: PeriodicJk, range_split: Option<f64>, auto: bool) -> PeriodicJk {
    match jk {
        PeriodicJk::RsGdf {
            auxbasis,
            budget_bytes,
            gdf_omega_bohr,
            ..
        } => PeriodicJk::RsGdf {
            auxbasis,
            budget_bytes,
            range_split,
            gdf_omega_bohr,
            gdf_omega_auto: auto,
        },
        dense => dense,
    }
}

/// The binding derivative family of a Kohn-Sham route.
fn deriv_spin(route: PeriodicRoute) -> ferric_pbc::kxcgrad::DerivSpin {
    use ferric_pbc::kxcgrad::DerivSpin;
    match route {
        PeriodicRoute::Rks => DerivSpin::Restricted,
        PeriodicRoute::Uks => DerivSpin::Unrestricted,
        _ => DerivSpin::RestrictedOpen,
    }
}

/// The `task = "optimize"` gates beyond the energy gate
/// (`check_kpoint_support`; correlated routes are refused earlier). The force
/// has its own functional allowlist, independent of the energy gate, so
/// widening the energy path cannot silently enable an optimize: at a k-point
/// mesh the library `ferric_pbc::kxcgrad::check_deriv_functional` (per route
/// and J/K, `rsgdf`); at the Gamma point the library request gates
/// (`check_gamma_rks_request`: the SCAN / r2SCAN / TPSS and SCAN0 / TPSSh force
/// through the 1x1x1 route on either J/K, closed shell, and the closed-shell
/// LC-TMLYP force on either J/K; `check_gamma_uks_request` /
/// `check_gamma_roks_request`: the open-shell SCAN / r2SCAN / TPSS and SCAN0 /
/// TPSSh force on either J/K, the LC-TMLYP force on the dense-AFT J/K, and the
/// validated range-separated hybrid force on either J/K).
/// Whether the periodic optimizer warm-starts this route's SCF from the
/// previous step's density: the k-point RHF and RKS derivative routes do
/// (`periodic.rs` `KWarmStart`, read by `k_derivs_rhf` / `k_derivs_rks`);
/// the Gamma-point routes and the k-point open-shell ones solve each step
/// from their own guess. `[optimize] scf_warm_start = true` is admitted
/// exactly where this is true.
pub(crate) fn periodic_warm_start(route: PeriodicRoute, kpoints: bool) -> bool {
    kpoints && matches!(route, PeriodicRoute::Rhf | PeriodicRoute::Rks)
}

fn check_optimize_gate(
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    rsgdf: bool,
) -> Result<(), String> {
    if !route.kohn_sham() {
        return Ok(());
    }
    use ferric_pbc::kxcgrad::Deriv::Force;
    let f = functional.unwrap_or_default();
    if !kpoints {
        let gate = match route {
            PeriodicRoute::Rks => ferric_pbc::dft::check_gamma_rks_request(f, &[Force], rsgdf),
            PeriodicRoute::Uks => ferric_pbc::dft::check_gamma_uks_request(f, &[Force]),
            _ => ferric_pbc::dft::check_gamma_roks_request(f, &[Force]),
        };
        return gate.map_err(|e| format!("method.task = \"optimize\" with [cell]: {e}"));
    }
    ferric_pbc::kxcgrad::check_deriv_functional(deriv_spin(route), rsgdf, f)
        .map_err(|e| format!("method.task = \"optimize\" with [cell] kmesh: {e}"))
}

/// The Gamma-point stress gates, the library's own (the ones the Python
/// `run_*_gamma(with_stress=True)` runs, so the two cannot diverge): the
/// closed-shell request gate (`check_gamma_rks_request`: validated
/// range-separated hybrids (LC-TMLYP included) on either J/K, SCAN / r2SCAN /
/// TPSS and SCAN0 / TPSSh on either J), the
/// open-shell ones (`check_gamma_uks_request`, `check_gamma_roks_request`:
/// SCAN / r2SCAN / TPSS and SCAN0 / TPSSh on either J, LC-TMLYP on the
/// dense-AFT J and the validated range-separated hybrids; no other open-shell
/// meta-GGA). The ROHF / ROKS stress on RS-GDF
/// J/K has no native entry: it is the 1x1x1 k-point stress on the SCF's own fit
/// (`ferric_pbc::gamma_mgga::gamma_{rohf,roks}_stress_jk`, the range-separated
/// and meta-GGA ROKS twins likewise), so no route is refused for the J/K kind.
/// Every refusal names the key.
fn check_gamma_stress_request(
    route: PeriodicRoute,
    functional: Option<&str>,
    rsgdf: bool,
    what: &str,
) -> Result<(), String> {
    use ferric_pbc::kxcgrad::Deriv::Stress;
    let f = functional.unwrap_or_default();
    let gate = match route {
        PeriodicRoute::Rks => ferric_pbc::dft::check_gamma_rks_request(f, &[Stress], rsgdf),
        PeriodicRoute::Uks => ferric_pbc::dft::check_gamma_uks_request(f, &[Stress]),
        PeriodicRoute::Roks => ferric_pbc::dft::check_gamma_roks_request(f, &[Stress]),
        _ => Ok(()),
    };
    gate.map_err(|e| format!("{what}: {e}"))
}

/// `[cell] stress`: the analytic stress of a `task = "energy"` run, at the
/// Gamma point or a k-point mesh. Every refusal names the key. The functional
/// and meta-GGA/J-K gates are the ones the Python `with_stress` path runs
/// (`ferric_pbc::kxcgrad::check_kpoint_deriv_functional` / `_cell` at a mesh,
/// [`check_gamma_stress_request`] at the Gamma point), so the two cannot
/// diverge.
fn resolve_stress(
    key: Option<bool>,
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    optimize: bool,
    cell_relax: bool,
    jk: &PeriodicJk,
) -> Result<bool, String> {
    if key != Some(true) {
        return Ok(false);
    }
    let what = "[cell] stress = true";
    if route.correlated() {
        return Err(format!(
            "{what}: periodic {} has no analytic stress (rhf, uhf, rohf and ksdft only, at \
             the Gamma point or a k-point mesh)",
            route.label()
        ));
    }
    if optimize {
        // The stress of an optimization is computed (and printed) only to
        // relax the lattice, `[optimize] cell`; at a fixed lattice it would be
        // reported by nothing.
        if !cell_relax {
            return Err(format!(
                "{what} is not available with method.task = \"optimize\" at a fixed lattice \
                 (the stress would not be used); set [optimize] cell = \"full\" or \
                 \"isotropic\" to relax the lattice with it (the final stress is printed), or \
                 use task = \"energy\""
            ));
        }
    }
    check_stress_gates(route, functional, kpoints, jk, what)?;
    Ok(true)
}

/// The analytic-STRESS gates of a periodic route: the range-split request,
/// then the Gamma request gate or the k-point functional gate (the library's
/// own, the ones the Python `with_stress` path runs). Shared by `[cell] stress`
/// and the variable-cell optimization, which needs the force AND the stress.
fn check_stress_gates(
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    jk: &PeriodicJk,
    what: &str,
) -> Result<(), String> {
    check_split_deriv_request(
        route,
        functional,
        jk,
        kpoints,
        ferric_pbc::kxcgrad::Deriv::Stress,
        what,
    )?;
    let rsgdf = matches!(jk, PeriodicJk::RsGdf { .. });
    if !kpoints {
        return check_gamma_stress_request(route, functional, rsgdf, what);
    }
    if route.kohn_sham() {
        let f = functional.unwrap_or_default();
        ferric_pbc::kxcgrad::check_kpoint_deriv_functional(deriv_spin(route), rsgdf, f, what)?;
    }
    Ok(())
}

/// `[optimize] cell` / `pressure` / `stress_thresh` of a periodic optimization.
/// `None` = a fixed lattice (the default, or `cell = "fixed"`). A variable cell
/// needs BOTH the analytic force and the analytic stress of its route: the
/// force gates already ran (`check_optimize_gate`,
/// `check_split_deriv_request(Force)`); the stress gates run here, and a route
/// with a force but no stress is refused by name with the library's message.
fn resolve_cell_relax(
    cfg: &Config,
    route: PeriodicRoute,
    functional: Option<&str>,
    kpoints: bool,
    jk: &PeriodicJk,
) -> Result<Option<CellRelaxPlan>, String> {
    use ferric_pbc::cellopt::CellMode;
    let o = &cfg.optimize;
    let mode = match o.cell.as_deref().map(str::to_ascii_lowercase).as_deref() {
        None | Some("fixed") => None,
        Some("full") => Some(CellMode::Full),
        Some("isotropic") => Some(CellMode::Isotropic),
        Some(other) => {
            return Err(format!(
                "[optimize] cell must be \"fixed\", \"full\" or \"isotropic\", got {other:?}"
            ))
        }
    };
    let Some(mode) = mode else {
        for (key, set) in [
            ("pressure", o.pressure.is_some()),
            ("stress_thresh", o.stress_thresh.is_some()),
        ] {
            if set {
                return Err(format!(
                    "[optimize] {key} is read only by a variable-cell optimization; set \
                     [optimize] cell = \"full\" or \"isotropic\" (the default \"fixed\" moves \
                     the atoms at a fixed lattice and would ignore it)"
                ));
            }
        }
        return Ok(None);
    };
    let what = format!(
        "[optimize] cell = \"{}\" (the variable-cell optimization follows the analytic stress)",
        o.cell.as_deref().unwrap_or_default().to_ascii_lowercase()
    );
    check_stress_gates(route, functional, kpoints, jk, &what)?;
    let pressure_gpa = o.pressure.unwrap_or(0.0);
    if !pressure_gpa.is_finite() {
        return Err(format!(
            "[optimize] pressure must be finite, got {pressure_gpa}"
        ));
    }
    let stress_thresh_gpa = o.stress_thresh.unwrap_or(DEFAULT_STRESS_THRESH_GPA);
    if !(stress_thresh_gpa.is_finite() && stress_thresh_gpa > 0.0) {
        return Err(format!(
            "[optimize] stress_thresh must be finite and > 0 (GPa), got {stress_thresh_gpa}"
        ));
    }
    Ok(Some(CellRelaxPlan {
        mode,
        pressure_gpa,
        stress_thresh_gpa,
    }))
}

/// Refuse every section and key the periodic path would not read. The
/// periodic drivers take only the `[cell]` knobs, `[scf]` max_iter /
/// density_conv (Gamma) / energy_conv (k-point), `[dft] functional` (Kohn-Sham
/// routes), `[memory]` budget (RS-GDF) and `[optimize]` (task = "optimize");
/// anything else would be a silent no-op.
fn periodic_raw_key_check(
    raw: &toml::Value,
    route: PeriodicRoute,
    kpoints: bool,
    rsgdf: bool,
    optimize: bool,
) -> Result<(), String> {
    let Some(top) = raw.as_table() else {
        return Ok(());
    };
    for section in top.keys() {
        match section.as_str() {
            "molecule" | "basis" | "method" | "cell" | "output" => {}
            "optimize" if optimize => {}
            "scf" => {
                for key in raw_keys(raw, "scf") {
                    let ok = match key {
                        "max_iter" => true,
                        "density_conv" => !kpoints,
                        "energy_conv" => kpoints,
                        "level_shift" => {
                            kpoints && matches!(route, PeriodicRoute::Rohf | PeriodicRoute::Roks)
                        }
                        _ => false,
                    };
                    if !ok {
                        return Err(format!(
                            "[scf] {key} is not read by the periodic ([cell]) {} path. It \
                             reads [scf] max_iter, density_conv (Gamma point), energy_conv \
                             (k-point mesh) and level_shift (k-point ROHF / ROKS) only",
                            if kpoints { "k-point" } else { "Gamma-point" }
                        ));
                    }
                }
            }
            "dft" => {
                for key in raw_keys(raw, "dft") {
                    if key != "functional" || !route.kohn_sham() {
                        return Err(format!(
                            "[dft] {key} is not read by the periodic ([cell]) {} route; the \
                             periodic path reads only [dft] functional, on a Kohn-Sham route",
                            route.label()
                        ));
                    }
                }
            }
            "memory" => {
                if !rsgdf {
                    return Err(
                        "[memory] bounds RS-GDF and is ignored by the periodic [cell] jk = \
                         \"dense\" path; bound the dense tensor with [cell] max_eri_gb instead"
                            .into(),
                    );
                }
            }
            other => {
                return Err(format!(
                    "[{other}] is not read by the periodic ([cell]) path; remove it. \
                     Periodic correlation knobs (denominators, frozen_core, quad_points, \
                     drpa_energy) live in [cell]"
                ));
            }
        }
    }
    Ok(())
}

/// The `[scf]` knobs a periodic run reads: the user's value where WRITTEN,
/// else the periodic default (`periodic_raw_key_check` has already refused
/// every other key, and `level_shift` off the k-point ROHF / ROKS routes).
struct PeriodicScfKnobs {
    max_iter: usize,
    max_iter_explicit: bool,
    density_conv: f64,
    energy_conv: f64,
    level_shift: Option<f64>,
}

fn periodic_scf_knobs(cfg: &Config, raw: &toml::Value) -> Result<PeriodicScfKnobs, String> {
    let written = raw_keys(raw, "scf");
    let max_iter_explicit = written.contains(&"max_iter");
    let max_iter = if max_iter_explicit {
        cfg.scf.max_iter
    } else {
        ferric_pbc::DEFAULT_PERIODIC_SCF_MAX_ITER
    };
    let density_conv = if written.contains(&"density_conv") {
        cell_positive("density_conv ([scf])", cfg.scf.density_conv)?
    } else {
        ferric_pbc::DEFAULT_PERIODIC_SCF_DENSITY_CONV
    };
    let energy_conv = if written.contains(&"energy_conv") {
        cell_positive("energy_conv ([scf])", cfg.scf.energy_conv)?
    } else {
        ferric_pbc::KScfConfig::default().energy_conv
    };
    Ok(PeriodicScfKnobs {
        max_iter,
        max_iter_explicit,
        density_conv,
        energy_conv,
        level_shift: periodic_level_shift(cfg, &written)?,
    })
}

/// `[scf] level_shift` where written (admitted by `periodic_raw_key_check`
/// on the k-point ROHF / ROKS routes only): finite and >= 0, Hartree.
fn periodic_level_shift(cfg: &Config, written: &[&str]) -> Result<Option<f64>, String> {
    match cfg.scf.level_shift {
        Some(v) if written.contains(&"level_shift") => {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!(
                    "[scf] level_shift must be finite and >= 0 (Hartree), got {v}"
                ));
            }
            Ok(Some(v))
        }
        _ => Ok(None),
    }
}

/// `[cell] kmesh` / `centring` with the functional gates of the route: the
/// Gamma point (`None`) runs the Gamma gates, a mesh the k-point ones.
fn resolve_kmesh(
    c: &CellCfg,
    route: PeriodicRoute,
    functional: Option<&str>,
    jk: &PeriodicJk,
) -> Result<Option<([usize; 3], ferric_pbc::MeshCentring)>, String> {
    let Some(n) = c.kmesh else {
        if let Some(ce) = &c.centring {
            return Err(format!(
                "[cell] centring = {ce:?} only applies with kmesh; the Gamma-point run \
                 would ignore it"
            ));
        }
        check_gamma_meta_gga(route, functional, jk)?;
        return Ok(None);
    };
    if n.contains(&0) {
        return Err(format!("[cell] kmesh = {n:?}: every entry must be >= 1"));
    }
    route.check_kpoint_support(functional)?;
    let centring = match c
        .centring
        .as_deref()
        .unwrap_or("gamma")
        .to_ascii_lowercase()
        .as_str()
    {
        "gamma" => ferric_pbc::MeshCentring::Gamma,
        "mp" => ferric_pbc::MeshCentring::MonkhorstPack,
        other => {
            return Err(format!(
                "[cell] centring must be \"gamma\" or \"mp\", got {other:?}"
            ))
        }
    };
    Ok(Some((n, centring)))
}

/// Gamma-point meta-GGA: closed-shell RKS, SCAN / r2SCAN / TPSS, the SCAN0 /
/// TPSSh / M06-2X / r2SCAN0 hybrids and the range-separated LC-TMLYP (library
/// `check_gamma_rks_request`); the UKS and ROKS routes, the SCAN / r2SCAN /
/// TPSS and SCAN0 / TPSSh energy, force and stress on either J/K, and the
/// LC-TMLYP energy, force and stress on the dense-AFT J/K (the library request
/// gates; LC-TMLYP on RS-GDF and any other meta-GGA are refused by name).
/// Plan time.
fn check_gamma_meta_gga(
    route: PeriodicRoute,
    functional: Option<&str>,
    jk: &PeriodicJk,
) -> Result<(), String> {
    match functional {
        Some(f)
            if matches!(route, PeriodicRoute::Uks | PeriodicRoute::Roks)
                && ferric_pbc::dft::is_meta_gga_name(f) =>
        {
            let (gate, label) = if route == PeriodicRoute::Uks {
                (ferric_pbc::dft::check_gamma_uks_request(f, &[]), "UKS")
            } else {
                (ferric_pbc::dft::check_gamma_roks_request(f, &[]), "ROKS")
            };
            let rsgdf = matches!(jk, PeriodicJk::RsGdf { .. });
            gate.and_then(|()| ferric_pbc::dft::check_gamma_open_mgga_jk(f, label, rsgdf))
                .map_err(|e| format!("[dft] functional {f:?} at the Gamma point: {e}"))
        }
        Some(f) if route == PeriodicRoute::Rks && ferric_pbc::dft::is_meta_gga_name(f) => {
            ferric_pbc::dft::check_gamma_rks_request(f, &[], false)
                .map_err(|e| format!("[dft] functional {f:?} at the Gamma point: {e}"))
        }
        _ => Ok(()),
    }
}

/// Validate `[cell]` against the rest of the config and resolve it into a
/// [`PeriodicPlan`]. `Ok(None)` when there is no `[cell]`. `raw` is the same
/// file as a plain TOML value: which `[scf]` keys were WRITTEN decides between
/// the user's value and the periodic default (the Python bindings' 200
/// iterations, density_conv 1e-10, energy_conv 1e-12), which differ from the
/// molecular `[scf]` defaults.
pub fn periodic_plan(cfg: &Config, raw: &toml::Value) -> Result<Option<PeriodicPlan>, String> {
    use ferric_pbc::{EwaldStart, ExxDiv, KDrpaEnergy, Mp2Denominators};
    let Some(c) = cfg.cell.as_ref() else {
        return Ok(None);
    };
    let kind = cfg.method.kind.as_str();
    let task = cfg.method.task.as_str();
    let mult = cfg.molecule.multiplicity;
    let (route, functional) = periodic_route(kind, cfg.dft.functional.as_deref(), mult)?;

    // Molecule-level refusals shared by every periodic driver.
    if cfg.molecule.charge != 0 {
        return Err(format!(
            "[cell]: charged cell (charge = {}) is not supported: a periodic charged cell \
             needs a neutralising-background correction for the electrons that is not \
             implemented. Use a neutral cell.",
            cfg.molecule.charge
        ));
    }
    if route.closed_shell() && mult != 1 {
        return Err(format!(
            "[cell]: multiplicity {mult} requested, but the periodic {} driver is \
             closed-shell only; use method.kind = \"uhf\"/\"rohf\" (or \"ksdft\") for an \
             open-shell cell",
            route.label()
        ));
    }

    // Units.
    let unit_bohr = match c
        .unit
        .as_deref()
        .unwrap_or("angstrom")
        .to_ascii_lowercase()
        .as_str()
    {
        "angstrom" => false,
        "bohr" => true,
        other => {
            return Err(format!(
                "[cell] unit must be \"angstrom\" or \"bohr\", got {other:?}"
            ))
        }
    };
    let to_bohr = if unit_bohr { 1.0 } else { ANGSTROM_TO_BOHR };
    let mut lattice_bohr = [[0.0_f64; 3]; 3];
    for (i, row) in c.lattice.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("[cell] lattice[{i}][{j}] = {v} is not finite"));
            }
            lattice_bohr[i][j] = v * to_bohr;
        }
    }
    let omega_bohr = match c.omega {
        None => None,
        Some(w) => Some(cell_positive("omega", w)? / to_bohr),
    };

    let exxdiv = ExxDiv::parse_config_str(c.exxdiv.as_deref().unwrap_or("ewald"))
        .map_err(|e| format!("[cell] {e}"))?;

    // J/K builder, with the knobs only one of them reads.
    let rsgdf = match c
        .jk
        .as_deref()
        .unwrap_or("dense")
        .to_ascii_lowercase()
        .as_str()
    {
        "dense" => false,
        "rsgdf" => true,
        other => {
            return Err(format!(
                "[cell] jk must be \"dense\" or \"rsgdf\", got {other:?}"
            ))
        }
    };
    let jk = if rsgdf {
        if let Some(g) = c.max_eri_gb {
            return Err(format!(
                "[cell] max_eri_gb = {g} caps the dense AFT tensor and is ignored by jk = \
                 \"rsgdf\"; bound RS-GDF with [memory] budget_gb instead"
            ));
        }
        let Some(aux) = c.auxbasis.clone() else {
            return Err(
                "[cell] jk = \"rsgdf\" requires auxbasis (a bundled name such as \
                 \"cc-pvdz-ri\" or \"def2-universal-jkfit\"); there is no default aux basis"
                    .into(),
            );
        };
        PeriodicJk::RsGdf {
            auxbasis: aux,
            budget_bytes: cfg.memory.budget_bytes(),
            // Resolved below, once the mesh and the task are known.
            range_split: None,
            gdf_omega_bohr: resolve_gdf_omega(c.gdf_omega, rsgdf, to_bohr)?,
            // Set with the range split in `resolve_sr_knobs`.
            gdf_omega_auto: false,
        }
    } else {
        resolve_gdf_omega(c.gdf_omega, rsgdf, to_bohr)?;
        if c.auxbasis.is_some() {
            return Err(
                "[cell] auxbasis is only used by jk = \"rsgdf\"; jk = \"dense\" would ignore \
                 it. Set jk = \"rsgdf\" or drop auxbasis."
                    .into(),
            );
        }
        let max_eri_bytes = match c.max_eri_gb {
            None => ferric_pbc::dense_aft::DEFAULT_DENSE_AFT_MAX_BYTES,
            Some(g) => ferric_core::memory::gib_to_bytes(cell_positive("max_eri_gb", g)?),
        };
        PeriodicJk::Dense { max_eri_bytes }
    };

    // k-point mesh.
    let kmesh = resolve_kmesh(c, route, functional.as_deref(), &jk)?;
    let kpoints = kmesh.is_some();

    // Open-shell Ewald start.
    let ewald_start = match (&c.ewald_start, route.open_shell(), exxdiv) {
        (None, _, _) => EwaldStart::Staged,
        (Some(v), false, _) => {
            return Err(format!(
                "[cell] ewald_start = {v:?} applies to the open-shell SCF routes only; the \
                 {} route would ignore it",
                route.label()
            ))
        }
        (Some(v), true, ExxDiv::None) => {
            return Err(format!(
                "[cell] ewald_start = {v:?} only applies to exxdiv = \"ewald\"; exxdiv = \
                 \"none\" would ignore it"
            ))
        }
        (Some(v), true, ExxDiv::Ewald) => {
            EwaldStart::parse_config_str(v).map_err(|e| format!("[cell] {e}"))?
        }
    };

    // Correlation knobs.
    let only_corr = |name: &str, given: bool| -> Result<(), String> {
        if given && !route.correlated() {
            Err(format!(
                "[cell] {name} is read by periodic rimp2 / pdep-rpa only; the {} route would \
                 ignore it",
                route.label()
            ))
        } else {
            Ok(())
        }
    };
    only_corr("denominators", c.denominators.is_some())?;
    only_corr("frozen_core", c.frozen_core.is_some())?;
    let denominators = match (&c.denominators, route.correlated()) {
        (Some(d), _) => {
            Some(Mp2Denominators::parse_config_str(d).map_err(|e| format!("[cell] {e}"))?)
        }
        (None, true) => {
            return Err(format!(
                "[cell] denominators is REQUIRED for periodic {}: \"shifted\" (Madelung-shifted \
                 occupied energies, the physical convention) or \"unshifted\". There is no \
                 default convention.",
                route.label()
            ))
        }
        (None, false) => None,
    };
    if (c.quad_points.is_some() || c.drpa_energy.is_some()) && route != PeriodicRoute::Drpa {
        return Err(format!(
            "[cell] quad_points / drpa_energy are read by periodic pdep-rpa only; the {} \
             route would ignore them",
            route.label()
        ));
    }
    if c.drpa_energy.is_some() && !kpoints {
        return Err(
            "[cell] drpa_energy selects the k-point dRPA energy construction and requires \
             kmesh; the Gamma-point dRPA would ignore it"
                .into(),
        );
    }
    let drpa_energy = match c
        .drpa_energy
        .as_deref()
        .unwrap_or("quadrature")
        .to_ascii_lowercase()
        .as_str()
    {
        "quadrature" => KDrpaEnergy::Quadrature,
        "plasmon" => KDrpaEnergy::Plasmon,
        "second-order" => KDrpaEnergy::SecondOrder,
        other => {
            return Err(format!(
                "[cell] drpa_energy must be \"quadrature\", \"plasmon\" or \"second-order\", \
                 got {other:?}"
            ))
        }
    };
    if let Some(q) = c.quad_points {
        if q == 0 {
            return Err("[cell] quad_points must be >= 1".into());
        }
        if !kpoints && !rsgdf {
            return Err(format!(
                "[cell] quad_points = {q} is ignored by the Gamma-point jk = \"dense\" dRPA \
                 (the exact plasmon formula has no frequency quadrature); drop it or use \
                 jk = \"rsgdf\""
            ));
        }
        if kpoints && drpa_energy != KDrpaEnergy::Quadrature {
            return Err(format!(
                "[cell] quad_points = {q} is only used by drpa_energy = \"quadrature\""
            ));
        }
    }

    // Kohn-Sham grid knobs.
    if !route.kohn_sham()
        && (c.n_radial.is_some()
            || c.n_angular.is_some()
            || c.neighbour_cutoff.is_some()
            || c.neighbour_switch.is_some())
    {
        return Err(format!(
            "[cell] n_radial / n_angular / neighbour_cutoff / neighbour_switch set the periodic \
             XC grid and are \
             read by Kohn-Sham routes only; the {} route would ignore them",
            route.label()
        ));
    }
    let neighbour_cutoff_bohr = match c.neighbour_cutoff {
        None => None,
        Some(d) => Some(cell_positive("neighbour_cutoff", d)? * to_bohr),
    };
    let neighbour_switch_bohr = match c.neighbour_switch {
        None => 0.0,
        Some(w) if w.is_finite() && w >= 0.0 => w * to_bohr,
        Some(w) => {
            return Err(format!(
                "[cell] neighbour_switch must be finite and >= 0, got {w}"
            ))
        }
    };

    // SCF thresholds: the user's value where WRITTEN, else the periodic default.
    if let Some(g) = c.grad_conv {
        if !kpoints {
            return Err(format!(
                "[cell] grad_conv = {g} is a k-point SCF threshold; the Gamma-point SCF would \
                 ignore it (it converges on [scf] density_conv)"
            ));
        }
        cell_positive("grad_conv", g)?;
    }
    let optimize = match task {
        "energy" => false,
        "optimize" => {
            if route.correlated() {
                return Err(format!(
                    "method.task = \"optimize\" with [cell] is implemented for the SCF routes \
                     (rhf, uhf, rohf, ksdft at the Gamma point; rhf, uhf, rohf, ksdft at a \
                     k-point mesh) only: periodic {} has no analytic gradient",
                    route.label()
                ));
            }
            check_optimize_gate(route, functional.as_deref(), kpoints, rsgdf)?;
            if let Some(s) = cfg.optimize.coordinates.as_deref() {
                if parse_coord_system(s)? != ferric_scf::optimize::CoordSystem::Cartesian {
                    return Err(
                        "[optimize] coordinates: periodic optimization is Cartesian only \
                         (internal coordinates are not periodic-aware)"
                            .into(),
                    );
                }
            }
            if cfg.optimize.scf_warm_start == Some(true) && !periodic_warm_start(route, kpoints) {
                return Err(format!(
                    "[optimize] scf_warm_start = true: the periodic optimizer warm-starts the \
                     k-point RHF and RKS SCFs only (each step from the previous step's D(k)); \
                     this {} run ({}) solves each step's SCF from its own guess. Remove the key \
                     or set it to false",
                    route.label(),
                    if kpoints {
                        "k-point mesh"
                    } else {
                        "Gamma point"
                    }
                ));
            }
            true
        }
        other => {
            return Err(format!(
                "method.task = \"{other}\" is not implemented for periodic systems ([cell] is \
                 present); use \"energy\" (or \"optimize\" for a Gamma-point SCF route)"
            ))
        }
    };
    let (jk, (sr_column_rotation, sr_column_rotation_note)) =
        resolve_sr_knobs(c, jk, rsgdf, kpoints, optimize)?;
    if optimize {
        check_split_deriv_request(
            route,
            functional.as_deref(),
            &jk,
            kpoints,
            ferric_pbc::kxcgrad::Deriv::Force,
            "method.task = \"optimize\" with [cell] range_split",
        )?;
    }
    periodic_raw_key_check(raw, route, kpoints, rsgdf, optimize)?;
    let cell_relax = resolve_cell_relax(cfg, route, functional.as_deref(), kpoints, &jk)?;
    let stress = resolve_stress(
        c.stress,
        route,
        functional.as_deref(),
        kpoints,
        optimize,
        cell_relax.is_some(),
        &jk,
    )?;
    let PeriodicScfKnobs {
        max_iter,
        max_iter_explicit,
        density_conv,
        energy_conv,
        level_shift,
    } = periodic_scf_knobs(cfg, raw)?;

    Ok(Some(PeriodicPlan {
        route,
        functional,
        lattice_bohr,
        unit_bohr,
        omega_bohr,
        exxdiv,
        jk,
        kmesh,
        ewald_start,
        denominators,
        frozen_core: c.frozen_core.unwrap_or(0),
        quad_points: c.quad_points,
        drpa_energy,
        max_iter,
        max_iter_explicit,
        density_conv,
        energy_conv,
        grad_conv: c
            .grad_conv
            .unwrap_or(ferric_pbc::KScfConfig::default().grad_conv),
        level_shift,
        n_radial: c
            .n_radial
            .unwrap_or(ferric_pbc::dft::DEFAULT_PERIODIC_N_RADIAL),
        n_angular: c
            .n_angular
            .unwrap_or(ferric_pbc::dft::DEFAULT_PERIODIC_N_ANGULAR),
        neighbour_cutoff_bohr,
        neighbour_switch_bohr,
        sr_column_rotation,
        sr_column_rotation_note,
        optimize,
        cell_relax,
        stress,
    }))
}
