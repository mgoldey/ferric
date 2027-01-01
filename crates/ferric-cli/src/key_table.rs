//! The keys each run reads, section by section: one closed table, and the
//! refusal of every key an input writes that its run would ignore. A key
//! written at the value an omitted one has changes nothing by being ignored:
//! it is accepted, and the run warns that it is unused
//! ([`unused_defaults_warning`]). The defaults are the ones the section's own
//! type and resolvers give ([`is_default`]).
//!
//! [`Run::reads`] is the table: the `keys` of the kind's row in
//! `crate::methods`, and the sections every kind reads alike. It covers the
//! sections whose reading depends on `method.kind`, `method.task` or the
//! molecule ([`SECTIONS`]). The other
//! sections are read by every run (`[molecule]`, `[basis]`, `[method]`,
//! `[memory]`, `[parallel]`, `[gpu]`, `[precision]`, `[output]`) or have a
//! closed check of their own (`[dft]`, `[local]`, `[ri]`, `[cc]`, `[eom]`, `[adc2]`,
//! `[md]`, `[pcm]`, `[cosmo]`). Runs that resolve their own plan from the raw
//! text (`[cell]`, `[cdft]`, and the kinds whose row has no `keys`) check their
//! sections there and are not in the table.
//!
//! A row with `Keys::NONE` reads nothing, so its first input with a key is
//! refused. A new key of a listed section needs a kind that reads it
//! (`every_key_is_read_by_some_run`).

use crate::config::{
    is_gradient_task, re_solves_reference, Config, ExternalPotentialCfg, FrequenciesCfg, GwCfg,
    Mp2Cfg, OptimizeCfg, QmmmCfg, RpaCfg, ScfCfg, TddftCfg,
};
use crate::methods::{self, GradientReference, MethodEntry};
use ferric_cc::linlccd::LinLccdIntegrals;
use ferric_core::capability::GRADIENT_KINDS;
use ferric_mp2::laplace::SosFormulation;
use serde::de::DeserializeOwned;
use std::fmt::Debug;

/// The sections the table covers, in the order they are checked.
pub(crate) const SECTIONS: &[&str] = &[
    "external_potential",
    "qmmm",
    "mp2",
    "rpa",
    "gw",
    "tddft",
    "optimize",
    "frequencies",
    "scf",
];

/// What a kind reads of the sections whose keys depend on it.
#[derive(Clone, Copy)]
pub(crate) struct Keys {
    pub mp2: KeySet,
    pub rpa: KeySet,
    pub gw: KeySet,
    /// All of `[tddft]`.
    pub tddft: bool,
}

impl Keys {
    pub(crate) const NONE: Keys = Keys {
        mp2: KeySet::Groups(&[]),
        rpa: KeySet::Groups(&[]),
        gw: KeySet::Groups(&[]),
        tddft: false,
    };
}

/// The keys of one section.
#[derive(Clone, Copy)]
pub(crate) enum KeySet {
    /// These, on every run of the kind.
    Groups(&'static [&'static [&'static str]]),
    /// These, by the run.
    By(fn(&Run<'_>) -> Vec<&'static str>),
}

impl KeySet {
    fn of(&self, run: &Run<'_>) -> Vec<&'static str> {
        match self {
            KeySet::Groups(groups) => groups.concat(),
            KeySet::By(keys) => keys(run),
        }
    }
}

/// The `[scf]` keys the reference SCF of a correlated gradient reads, on its
/// four-centre or RI-JK route.
const GRADIENT_REFERENCE_KEYS: &[&str] = &[
    "max_iter",
    "energy_conv",
    "density_conv",
    "density_max_conv",
    "diis_size",
    "diis",
    "diis_switch_thresh",
    "guess",
    "guess_basis",
    "guess_projection",
    "soscf",
    "level_shift",
    "integral_thresh",
    "eri_precision",
    "jk_storage",
    "k_builder",
    "screening",
    "eri",
    "gc_rotation",
    "jk_digest",
    "gc_kernel",
    "verbose",
    "df_guess",
    "df_guess_aux",
    "check_stability",
];

/// Those of its RI-JK route, which the RPA gradient does not have.
const GRADIENT_FIT_KEYS: &[&str] = &[
    "jk",
    "jk_aux",
    "df_j_aux",
    "df_k_aux",
    "ri_j_precision",
    "ri_k_precision",
];

/// What a run reads of one section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Reads {
    /// Every key.
    All,
    /// Every key but these.
    AllBut(&'static [&'static str]),
    /// These keys only (none: the section is not read).
    Only(Vec<&'static str>),
}

impl Reads {
    pub(crate) fn has(&self, key: &str) -> bool {
        match self {
            Reads::All => true,
            Reads::AllBut(not) => !not.contains(&key),
            Reads::Only(keys) => keys.contains(&key),
        }
    }

    fn when(read: bool) -> Self {
        if read {
            Reads::All
        } else {
            Reads::Only(Vec::new())
        }
    }
}

/// The properties of a run its keys depend on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Run<'a> {
    pub kind: &'a str,
    pub task: &'a str,
    pub open_shell: bool,
    /// A `[local]` scheme other than `"none"`.
    pub local: bool,
    /// `[mp2] linlccd_integrals = "exact"`, which fits no auxiliary basis.
    pub exact_linlccd: bool,
    /// `[local] subtraction = "matched"` (rs-mp2-rpa).
    pub matched: bool,
    /// `[rpa] export_eigpot_prefix` / `export_npz` are set.
    pub export_eigpot: bool,
    pub export_npz: bool,
}

pub(crate) const RPA_CORE: &[&str] = &[
    "auxbasis",
    "frozen_core",
    "n_quad",
    "quadrature",
    "u0",
    "trunc_thresh",
    "chi0_sparsity",
    "eigensolver_conv_thresh",
    // serde alias of the line above
    "davidson_conv_thresh",
];

const RPA_NPZ: &[&str] = &[
    "compute_esp",
    "compute_esp_surface",
    "esp_surface_vdw_scale",
    "esp_surface_n_angular",
    "compute_polarizability",
    "compute_alpha_atomic",
    "compute_electric_field",
    "compute_density_matrix",
    "compute_dipole",
    "compute_hirshfeld_charges",
    "compute_lowdin_charges",
    "compute_mulliken_charges",
    "compute_chelpg_charges",
    "compute_resp_charges",
    "compute_c6",
    "allow_partial_npz",
    "c6_source",
    "c6_partition",
];

/// `[mp2]` of `rimp2`.
pub(crate) fn rimp2_keys(run: &Run<'_>) -> Vec<&'static str> {
    let mut keys = vec!["auxbasis", "frozen_core"];
    if !run.local && !is_gradient_task(run.task) {
        keys.push(if run.open_shell { "reference" } else { "kappa" });
    }
    keys
}

/// `[mp2]` of `linlccd`; its exact-integral route fits no auxiliary basis.
pub(crate) fn linlccd_keys(run: &Run<'_>) -> Vec<&'static str> {
    let own = ["frozen_core", "linlccd_variant", "linlccd_integrals"];
    if run.exact_linlccd {
        own.to_vec()
    } else {
        [&["auxbasis"][..], &own].concat()
    }
}

/// The `[rpa]` keys about the eigenmodes of the static dielectric matrix:
/// their truncation, how they are found and their exports.
const RPA_MODES: &[&str] = &[
    "trunc_thresh",
    "chi0_sparsity",
    "eigensolver_conv_thresh",
    "davidson_conv_thresh",
    "export_eigpot_prefix",
    "export_npz",
];

/// `[rpa]` of `rpa`: the keys of `pdep-rpa` that are not about eigenmodes.
pub(crate) fn rpa_keys(run: &Run<'_>) -> Vec<&'static str> {
    let run = Run {
        export_eigpot: false,
        export_npz: false,
        ..*run
    };
    let mut keys = pdep_rpa_keys(&run);
    keys.retain(|k| !RPA_MODES.contains(k));
    keys
}

/// `[rpa]` of `pdep-rpa`: its gradient, or the energy and its exports.
pub(crate) fn pdep_rpa_keys(run: &Run<'_>) -> Vec<&'static str> {
    let mut keys = RPA_CORE.to_vec();
    if is_gradient_task(run.task) {
        keys.push("gradient");
        return keys;
    }
    keys.extend([
        "run_diagnostics",
        "xc",
        "export_eigpot_prefix",
        "export_npz",
    ]);
    if run.export_eigpot {
        keys.extend(["export_eigpot_count", "cube_spacing", "cube_margin"]);
    }
    if run.export_npz {
        keys.extend(RPA_NPZ);
    }
    keys
}

/// `[rpa]` of `rs-mp2-rpa`. The masked rings come from a Riccati solve: no
/// frequency grid and no PDEP truncation. The matched subtraction keeps the
/// exact ring.
pub(crate) fn rs_mp2_rpa_ring_keys(run: &Run<'_>) -> Vec<&'static str> {
    if run.local && !run.matched {
        Vec::new()
    } else {
        vec!["n_quad", "quadrature", "trunc_thresh", "u0"]
    }
}

impl<'a> Run<'a> {
    /// The run `cfg` describes; `None` for one that checks its own keys.
    pub(crate) fn of(cfg: &'a Config) -> Option<Self> {
        let kind = cfg.method.kind.as_str();
        if cfg.cell.is_some() || cfg.cdft.is_some() || methods::entry(kind).keys.is_none() {
            return None;
        }
        let local = cfg.local_model();
        Some(Run {
            kind,
            task: cfg.method.task.as_str(),
            open_shell: cfg.molecule.multiplicity > 1,
            local: matches!(local, Ok(Some(_))),
            matched: local.is_ok_and(|m| m.is_some_and(|m| m.matched.is_some())),
            exact_linlccd: cfg.mp2.linlccd_integrals() == Ok(LinLccdIntegrals::Exact),
            export_eigpot: cfg.rpa.export_eigpot_prefix.is_some(),
            export_npz: cfg.rpa.export_npz.is_some(),
        })
    }

    fn entry(&self) -> &'static MethodEntry {
        methods::entry(self.kind)
    }

    /// The gradient differentiates a four-centre reference of its own, with
    /// no fit and no embedding term.
    fn four_centre_gradient(&self) -> bool {
        self.entry().gradient_reference == GradientReference::FourCentre
            && is_gradient_task(self.task)
    }

    /// The table: what this run reads of `section`.
    pub(crate) fn reads(&self, section: &str) -> Reads {
        let keys = self.entry().keys.unwrap_or(Keys::NONE);
        match section {
            "mp2" => Reads::Only(keys.mp2.of(self)),
            "rpa" => Reads::Only(keys.rpa.of(self)),
            "gw" => Reads::Only(keys.gw.of(self)),
            "tddft" => Reads::when(keys.tddft),
            "optimize" => Reads::when(self.task == "optimize"),
            "frequencies" => Reads::when(self.task == "frequencies"),
            "external_potential" | "qmmm" => Reads::when(!self.four_centre_gradient()),
            "scf" => self.scf(),
            _ => Reads::All,
        }
    }

    fn scf(&self) -> Reads {
        if re_solves_reference(self.kind, self.task) {
            let fit = if self.four_centre_gradient() {
                &[]
            } else {
                GRADIENT_FIT_KEYS
            };
            return Reads::Only([GRADIENT_REFERENCE_KEYS, fit].concat());
        }
        let ladder = self.entry().is_laddered() && self.task == "energy" && !self.open_shell;
        if ladder {
            Reads::All
        } else {
            Reads::AllBut(&["ladder"])
        }
    }

    /// `method.kind = "..." with task = "..."`, and the shell or `[local]`
    /// where the run has one.
    fn describe(&self) -> String {
        let what = if self.local {
            format!("the local (amplitude-threshold) {}", self.kind)
        } else {
            format!("method.kind = \"{}\"", self.kind)
        };
        let shell = if self.open_shell {
            " on an open-shell molecule"
        } else {
            ""
        };
        format!("{what} with task = \"{}\"{shell}", self.task)
    }

    /// Where `[section] key` is read, for the refusal: this kind with other
    /// options, then another section of this run, then the other kinds.
    fn read_where(&self, section: &str, key: &str) -> Option<String> {
        let exports = Run {
            export_eigpot: true,
            export_npz: true,
            ..*self
        };
        let plain = Run {
            local: false,
            exact_linlccd: false,
            matched: false,
            ..*self
        };
        let energy = Run {
            task: "energy",
            ..plain
        };
        let other = |r: Run<'a>| Run {
            open_shell: !r.open_shell,
            ..r
        };
        let unlocal = if self.local {
            "without [local]"
        } else {
            "with [mp2] linlccd_integrals = \"ri\""
        };
        let shell = if self.open_shell {
            "on a closed-shell molecule"
        } else {
            "on an open-shell molecule"
        };
        let variants = [
            (
                exports,
                "with [rpa] export_npz or export_eigpot_prefix".to_string(),
            ),
            (plain, unlocal.to_string()),
            (energy, "with task = \"energy\"".to_string()),
            (other(plain), shell.to_string()),
            (other(energy), format!("with task = \"energy\" {shell}")),
        ];
        if let Some((_, how)) = variants.iter().find(|(r, _)| r.reads(section).has(key)) {
            return Some(format!(
                "read by method.kind = \"{}\" only {how}",
                self.kind
            ));
        }
        let elsewhere = SECTIONS.iter().find(|s| {
            **s != section && matches!(self.reads(s), Reads::Only(keys) if keys.contains(&key))
        });
        if let Some(s) = elsewhere {
            return Some(format!("this run reads [{s}] {key}"));
        }
        let kinds = methods::quoted(|m| {
            m.keys.is_some()
                && (!is_gradient_task(self.task) || GRADIENT_KINDS.contains(&m.kind))
                && Run {
                    kind: m.kind,
                    ..plain
                }
                .reads(section)
                .has(key)
        });
        (!kinds.is_empty()).then(|| format!("read by method.kind = {kinds}"))
    }

    /// Why this run reads less of `section` than one would expect.
    fn reason(&self, section: &str, stray: &[String]) -> &'static str {
        match section {
            "external_potential" | "qmmm" => {
                "; the RPA gradient has no embedding term, so the run would follow the \
                 gas-phase surface"
            }
            "scf" if re_solves_reference(self.kind, self.task) => {
                let occupation = |k: &String| k.starts_with("mom_") || k == "smearing_sigma";
                if stray.iter().any(occupation) {
                    "; its gradient takes the lowest orbitals as the occupied set, with integer \
                     occupations"
                } else if self.four_centre_gradient() {
                    "; its gradient differentiates a four-centre RHF solved at each geometry"
                } else {
                    "; its gradient differentiates a four-centre or RI-JK reference solved at \
                     each geometry"
                }
            }
            "optimize" => "; the section is read with task = \"optimize\"",
            "frequencies" => "; the section is read with task = \"frequencies\"",
            "mp2" if self.exact_linlccd => "; the exact-integral route fits no aux basis",
            _ => "",
        }
    }
}

/// The keys `cfg` writes in `section`.
fn written(cfg: &Config, section: &str) -> Vec<String> {
    let mut keys: Vec<String> = cfg
        .written_keys
        .get(section)
        .map(|t| t.keys().cloned().collect())
        .unwrap_or_default();
    // A Config parsed without `load_config` has no raw text; these two
    // sections can still say what was set.
    let typed = match section {
        "mp2" => cfg.mp2.set_keys(),
        "rpa" => cfg.rpa.set_keys(),
        _ => Vec::new(),
    };
    for key in typed {
        // One key, two spellings (a serde alias).
        let alias =
            key == "eigensolver_conv_thresh" && keys.iter().any(|k| k == "davidson_conv_thresh");
        if !alias && !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

/// Whether `key = value` alone leaves the section `S` as an omitted key does:
/// in the parsed type (its serde defaults), or, for a key whose default is
/// applied later, after `resolve`, the code that applies it for the runs that
/// read the key (`None`: the key has no such default).
fn same_as_omitted<S: DeserializeOwned + Debug>(
    key: &str,
    value: &toml::Value,
    resolve: impl Fn(&S) -> Option<String>,
) -> bool {
    let written = toml::Table::from_iter([(key.to_string(), value.clone())]);
    let (Ok(written), Ok(omitted)) = (written.try_into::<S>(), toml::Table::new().try_into::<S>())
    else {
        return false;
    };
    let same_type = format!("{written:?}") == format!("{omitted:?}");
    same_type || resolve(&written).is_some_and(|w| Some(w) == resolve(&omitted))
}

/// A resolver's result as text; `None` when it refuses the value.
fn shown<T: Debug, E>(resolved: Result<T, E>) -> Option<String> {
    resolved.ok().map(|v| format!("{v:?}"))
}

/// Whether `[section] key = value`, which the run of `cfg` does not read, is
/// the default. A key whose default depends on the kind (`[rpa] n_quad` and
/// `trunc_thresh`, `[mp2] c_os` and `c_ss`) has none here: a run of another kind that writes it
/// asked for something. `[rpa] quadrature` and `u0` pass at the values full
/// example files have written out for kinds that do not read them.
fn is_default(cfg: &Config, run: &Run<'_>, section: &str, key: &str, value: &toml::Value) -> bool {
    match section {
        "scf" => same_as_omitted::<ScfCfg>(key, value, |s| match key {
            "mom_reference" => shown(s.mom_reference_resolved()),
            "stability_max_iter" | "stability_max_subspace" => shown(s.stability_limits()),
            "rsh_lr_exchange" => shown(s.rsh_lr_exchange_resolved().map(Option::unwrap_or_default)),
            _ => None,
        }),
        "mp2" | "rpa" if key == "auxbasis" => {
            value.as_str().is_some_and(|v| same_aux_as_run(cfg, run, v))
        }
        "mp2" => same_as_omitted::<Mp2Cfg>(key, value, |s| match key {
            "reference" => shown(s.parse_reference()),
            "omega" => Some(s.omega_per_angstrom().to_string()),
            "n_quad" => Some(s.laplace_points().to_string()),
            "formulation" => shown(s.rs_formulations()),
            "attenuator" => Some(s.attenuator_name().to_string()),
            "sos_formulation" => shown(SosFormulation::parse_config_str(
                s.sos_formulation.as_deref(),
                s.domain_cutoff_bohr,
            )),
            k if k.starts_with("mp2v_") => shown(s.att_vv10_parameters()),
            _ => None,
        }),
        // Has no effect on any run, whatever its value.
        "rpa" if key == "eigensolver_conv_thresh" => true,
        "rpa" if key == "quadrature" => {
            use ferric_rpa::config::QuadratureScheme::{self, Elliptic, GaussLegendre};
            value.as_str().is_some_and(|v| {
                matches!(
                    QuadratureScheme::parse_config_str(v),
                    Ok(Elliptic | GaussLegendre)
                )
            })
        }
        "rpa" if key == "u0" => value
            .as_float()
            .is_some_and(|v| v == 0.5 || v == ferric_gw::DEFAULT_QUAD_U0),
        "rpa" => same_as_omitted::<RpaCfg>(key, value, |s| match key {
            "chi0_sparsity" => shown(s.parse_chi0_sparsity()),
            "allow_partial_npz" => Some(s.allows_partial_npz().to_string()),
            "cube_spacing" | "cube_margin" | "export_eigpot_count" => {
                Some(format!("{:?}", crate::eigpot_cube_spec(s)))
            }
            k if k.starts_with("compute_") || k.starts_with("esp_surface_") => {
                Some(format!("{:?}", crate::pdep_property_request(s)))
            }
            _ => None,
        }),
        "gw" => same_as_omitted::<GwCfg>(key, value, |s| match key {
            // Its default is `[rpa] frozen_core`.
            "frozen_core" => None,
            "reference" => shown(s.parse_reference()),
            "scissor" => Some(s.scissor_shift().to_string()),
            _ => shown(s.solver_config()),
        }),
        "tddft" => same_as_omitted::<TddftCfg>(key, value, |s| match key {
            "solver" => shown(s.solver()),
            "spin" => shown(s.spin()),
            _ => None,
        }),
        "optimize" => same_as_omitted::<OptimizeCfg>(key, value, |s| match key {
            "resume" => Some(crate::geom_resume::is_on(s.resume.as_ref()).to_string()),
            // Periodic: refused without a [cell], whatever the value.
            "cell" | "pressure" | "stress_thresh" => None,
            _ => {
                let mut c = s.search_config().ok()?;
                c.initial_hessian = Some(c.requested_search().initial_hessian);
                Some(format!("{c:?}"))
            }
        }),
        "frequencies" => same_as_omitted::<FrequenciesCfg>(key, value, |s| match key {
            "delta" | "scf_warm_start" => shown(s.stencil_config()),
            "hessian" => shown(s.hessian_method()),
            "temperature" | "pressure" | "symmetry_number" => {
                shown(crate::thermo_ir::thermo_config(s))
            }
            "resume" => Some(crate::geom_resume::is_on(s.resume.as_ref()).to_string()),
            _ => None,
        }),
        "external_potential" => same_as_omitted::<ExternalPotentialCfg>(key, value, |_| None),
        "qmmm" => same_as_omitted::<QmmmCfg>(key, value, |_| None),
        _ => false,
    }
}

/// Whether the correlation fitting basis `name`, written in the section the
/// run does not read, is the one it fits with: the other section's, or where
/// that is omitted the default (`ferric_scf::scf_jk::defaults::matched_ri_aux`).
/// `cc-pvdz-ri`, the default of every orbital basis before the matched sets,
/// counts as the default too: inputs that copied it still run, with the
/// warning.
fn same_aux_as_run(cfg: &Config, run: &Run<'_>, name: &str) -> bool {
    use ferric_core::basis::acd;
    use ferric_scf::scf_jk::defaults;
    let own = [("mp2", &cfg.mp2.auxbasis), ("rpa", &cfg.rpa.auxbasis)]
        .into_iter()
        .find(|(s, _)| run.reads(s).has("auxbasis"))
        .and_then(|(_, aux)| aux.as_deref());
    let stem = ferric_core::basis::bundled_stem;
    let orbital = cfg.basis.name.as_deref().unwrap_or_default();
    // `own` is resolved, `name` as written: "accd" against "accd(...)#...".
    let generated = acd::Kind::parse(name);
    let same = |other: &str| {
        generated.is_some() && generated == acd::kind_of_name(other)
            || stem(name).is_some() && stem(name) == stem(other)
    };
    match own {
        Some(own) => same(own),
        None => {
            same(defaults::UNMATCHED_RI_AUX) || defaults::matched_ri_aux(orbital).is_some_and(same)
        }
    }
}

/// The keys `cfg` writes in `section` that its run does not read: those at
/// their default, and the others.
fn unread_keys(cfg: &Config, run: &Run<'_>, section: &str) -> (Vec<String>, Vec<String>) {
    let reads = run.reads(section);
    let table = cfg.written_keys.get(section);
    written(cfg, section)
        .into_iter()
        .filter(|k| !reads.has(k))
        .partition(|k| {
            let value = table.and_then(|t| t.get(k));
            value.is_some_and(|v| is_default(cfg, run, section, k, v))
        })
}

/// The warning that names the unread keys `cfg` writes at their default;
/// `None` when there is none.
pub(crate) fn unused_defaults_warning(cfg: &Config) -> Option<String> {
    let run = Run::of(cfg)?;
    let unused: Vec<String> = SECTIONS
        .iter()
        .flat_map(|s| {
            let (defaults, _) = unread_keys(cfg, &run, s);
            defaults.into_iter().map(move |k| format!("[{s}] {k}"))
        })
        .collect();
    (!unused.is_empty()).then(|| {
        format!(
            "unused, and without effect at the value the input gives: {} ({} does not read {})",
            unused.join(", "),
            run.describe(),
            if unused.len() == 1 { "it" } else { "them" },
        )
    })
}

/// Refuse the keys `cfg` writes in `section` that its run does not read,
/// unless they are at their default ([`unused_defaults_warning`]).
pub(crate) fn check_section(cfg: &Config, section: &str) -> Result<(), String> {
    let Some(run) = Run::of(cfg) else {
        return Ok(());
    };
    let reads = run.reads(section);
    let (_, stray) = unread_keys(cfg, &run, section);
    if stray.is_empty() {
        return Ok(());
    }
    let (verb, them) = if stray.len() == 1 {
        ("is", "it")
    } else {
        ("are", "them")
    };
    let only = match &reads {
        Reads::Only(keys) if keys.is_empty() => format!(", which reads no [{section}] key"),
        Reads::Only(keys) => {
            let keys: Vec<&str> = keys
                .iter()
                .copied()
                .filter(|k| *k != "davidson_conv_thresh")
                .collect();
            format!(", which reads only [{section}] {}", keys.join(", "))
        }
        _ => String::new(),
    };
    // Keys read in the same place share one hint.
    let mut hints: Vec<(String, Vec<&str>)> = Vec::new();
    for key in stray.iter().map(String::as_str) {
        if let Some(place) = run.read_where(section, key) {
            match hints.iter_mut().find(|(p, _)| *p == place) {
                Some((_, keys)) => keys.push(key),
                None => hints.push((place, vec![key])),
            }
        }
    }
    let hints: String = hints
        .iter()
        .map(|(place, keys)| format!(" [{section}] {}: {place}.", keys.join(", ")))
        .collect();
    Err(format!(
        "[{section}] {} {verb} not read by {}{only}{}. The run would silently ignore {them}; \
         remove {them}.{hints}",
        stray.join(", "),
        run.describe(),
        run.reason(section, &stray),
    ))
}

/// [`check_section`] on every section of the table.
pub(crate) fn check(cfg: &Config) -> Result<(), String> {
    SECTIONS.iter().try_for_each(|s| check_section(cfg, s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::written_keys;

    /// Water / STO-3G at `mult`, `[method]` and `rest`, as `load_config`
    /// leaves it.
    fn config(kind: &str, task: &str, mult: usize, rest: &str) -> Config {
        let text = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\nmultiplicity = {mult}\n\
             [basis]\nname = \"sto-3g\"\n[method]\nkind = \"{kind}\"\ntask = \"{task}\"\n{rest}"
        );
        let mut cfg: Config = toml::from_str(&text).expect("test config must parse");
        cfg.written_keys = written_keys(&text);
        cfg
    }

    /// Keys a run ignored are refused by name, with where they are read.
    #[test]
    fn unread_keys_are_refused_by_name() {
        let charge =
            "[external_potential]\npoint_charges = [{ q = 1.0, x = 0.0, y = 0.0, z = 8.0 }]\n";
        let qmmm = "[qmmm]\npqr = \"testdata/molecules/water_na.pqr\"\nqm_indices = [0, 1, 2]\n";
        let cases: &[(&str, &str, usize, &str, &[&str])] = &[
            (
                "rimp2",
                "energy",
                1,
                "[mp2]\nc_os = 1.2\nc_ss = 0.3\n",
                &["c_os, c_ss", "\"scs-mp2\""],
            ),
            (
                "rimp2",
                "optimize",
                1,
                "[mp2]\nkappa = 1.1\n",
                &["kappa", "task = \"energy\""],
            ),
            (
                "rimp2",
                "frequencies",
                1,
                "[mp2]\nkappa = 1.1\n",
                &["kappa", "task = \"energy\""],
            ),
            (
                "rimp2",
                "energy",
                3,
                "[mp2]\nkappa = 1.1\n",
                &["kappa", "open-shell", "closed-shell"],
            ),
            (
                "rimp2",
                "optimize",
                1,
                "[scf]\nmom_after_iter = 5\n",
                &["[scf] mom_after_iter", "occupied set"],
            ),
            (
                "scs-mp2",
                "frequencies",
                1,
                "[scf]\nsmearing_sigma = 0.01\n",
                &["[scf] smearing_sigma", "integer"],
            ),
            (
                "att-rimp2",
                "optimize",
                1,
                "[scf]\ndf_increments = true\n",
                &["df_increments", "RI-JK"],
            ),
            (
                "pdep-rpa",
                "optimize",
                1,
                "[scf]\nri_j_precision = \"f64\"\n",
                &["ri_j_precision", "four-centre"],
            ),
            (
                "pdep-rpa",
                "optimize",
                1,
                charge,
                &["[external_potential]", "embedding"],
            ),
            (
                "pdep-rpa",
                "frequencies",
                1,
                charge,
                &["[external_potential]", "embedding"],
            ),
            ("pdep-rpa", "optimize", 1, qmmm, &["[qmmm]", "embedding"]),
            (
                "pdep-rpa",
                "optimize",
                1,
                "[rpa]\nrun_diagnostics = true\n",
                &["run_diagnostics"],
            ),
            (
                "pdep-rpa",
                "energy",
                1,
                "[mp2]\nauxbasis = \"cc-pvtz-ri\"\n",
                &["this run reads [rpa] auxbasis"],
            ),
            (
                "pdep-rpa",
                "energy",
                1,
                "[rpa]\ncompute_c6 = false\n",
                &["compute_c6", "export_npz"],
            ),
            (
                "ccsd",
                "energy",
                1,
                "[rpa]\nn_quad = 8\n",
                &["[rpa] n_quad"],
            ),
            (
                "bse-tda",
                "energy",
                1,
                "[rpa]\nxc = \"PBE\"\n",
                &["[rpa] xc", "\"gw\""],
            ),
            (
                "tda",
                "energy",
                1,
                "[mp2]\nfrozen_core = 1\n",
                &["[mp2] frozen_core"],
            ),
            (
                "rhf",
                "energy",
                1,
                "[optimize]\nmax_steps = 5\n",
                &["[optimize] max_steps"],
            ),
            (
                "rhf",
                "optimize",
                1,
                "[frequencies]\ndelta = 1e-3\n",
                &["[frequencies] delta"],
            ),
            (
                "rhf",
                "energy",
                1,
                "[tddft]\nn_roots = 4\n",
                &["[tddft] n_roots", "\"tda\""],
            ),
            (
                "rhf",
                "energy",
                1,
                "[gw]\nqp_mos = [0, 1]\n",
                &["[gw] qp_mos", "\"gw\""],
            ),
            (
                "uhf",
                "energy",
                3,
                "[[scf.ladder]]\nmax_iter = 5\n",
                &["[scf] ladder"],
            ),
        ];
        for (kind, task, mult, rest, needles) in cases {
            let e = check(&config(kind, task, *mult, rest))
                .expect_err(&format!("{kind} {task} {rest}"));
            assert!(e.contains(kind), "{e}");
            for n in *needles {
                assert!(e.contains(n), "want {n:?} in: {e}");
            }
        }
    }

    /// Keys a run reads, and those documented as accepted with a warning,
    /// pass.
    #[test]
    fn read_and_warned_keys_are_accepted() {
        for (kind, task, mult, rest) in [
            ("rimp2", "energy", 1, "[mp2]\nkappa = 1.1\n"),
            ("rimp2", "energy", 3, "[mp2]\nreference = \"rohf\"\n"),
            (
                "rimp2",
                "optimize",
                1,
                "[scf]\njk = \"exact\"\njk_digest = \"pair\"\nk_builder = \"link\"\n",
            ),
            (
                "oo-rimp2",
                "optimize",
                1,
                "[scf]\nmax_iter = 50\n[mp2]\noo_max_iter = 9\n",
            ),
            (
                "rimp2",
                "optimize",
                1,
                "[scf]\nmax_iter = 50\ndensity_conv = 1e-10\nlevel_shift = 0.2\n\
                 diis = \"adiis\"\nsoscf = true\nri_j_precision = \"f64\"\n",
            ),
            (
                "pdep-rpa",
                "frequencies",
                1,
                "[scf]\nmax_iter = 50\nguess = \"hcore\"\nscreening = \"csam\"\n",
            ),
            ("scs-mp2", "optimize", 1, "[mp2]\nc_os = 1.0\nc_ss = 0.0\n"),
            ("laplace-sos-mp2", "energy", 1, "[mp2]\nc_ss = 0.3\n"),
            (
                "pdep-rpa",
                "energy",
                1,
                "[rpa]\neigensolver_conv_thresh = 1e-6\n",
            ),
            (
                "pdep-rpa",
                "energy",
                1,
                "[rpa]\ndavidson_conv_thresh = 1e-6\n",
            ),
            (
                "pdep-rpa",
                "optimize",
                1,
                "[rpa]\ngradient = \"fd\"\n[optimize]\nmax_steps = 2\n",
            ),
            (
                "pdep-rpa",
                "energy",
                1,
                "[rpa]\nexport_npz = \"a.npz\"\ncompute_c6 = true\n",
            ),
            (
                "pdep-rpa",
                "energy",
                1,
                "[external_potential]\nfield = [0.0, 0.0, 0.1]\n",
            ),
            (
                "rimp2",
                "optimize",
                1,
                "[external_potential]\nfield = [0.0, 0.0, 0.1]\n",
            ),
            ("rhf", "energy", 1, "[[scf.ladder]]\nmax_iter = 5\n"),
        ] {
            assert_eq!(
                check(&config(kind, task, mult, rest)),
                Ok(()),
                "{kind} {task} {rest}"
            );
        }
    }

    /// The inputs of 5b360fc44 that write a key their run does not read, each
    /// at the value of an omitted key: they load, and one line names the key.
    #[test]
    fn shipped_inputs_with_unused_defaults_load_with_a_warning() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/shipped-5b360fc44"
        );
        for (file, key) in [
            ("rimp2-optimize", "[scf] mom_after_iter"),
            ("rimp2-frequencies", "[scf] mom_after_iter"),
            ("tda", "[mp2] frozen_core"),
            ("tddft", "[mp2] frozen_core"),
            ("water-omega-ri-rpa", "[mp2] auxbasis"),
        ] {
            let cfg = crate::config::load_config(&format!("{dir}/{file}.toml"))
                .unwrap_or_else(|e| panic!("{e}"));
            cfg.validate_task_compat()
                .unwrap_or_else(|e| panic!("{file}: {e}"));
            let w = unused_defaults_warning(&cfg).unwrap_or_else(|| panic!("{file}: no warning"));
            assert!(w.contains(key) && !w.contains('\n'), "{file}: {w}");
        }
    }

    /// An unread key passes at its default, however the default is defined,
    /// and is refused at any other value.
    #[test]
    fn unread_keys_pass_at_their_default_only() {
        for (kind, task, section, default, other) in [
            (
                "rimp2",
                "optimize",
                "scf",
                "mom_after_iter = 0",
                "mom_after_iter = 5",
            ),
            (
                "rimp2",
                "optimize",
                "scf",
                "mom_reference = \"Previous\"",
                "mom_reference = \"initial\"",
            ),
            (
                "rimp2",
                "optimize",
                "mp2",
                "formulation = \"delta-lr\"",
                "formulation = \"coupled-rings\"",
            ),
            (
                "rimp2",
                "optimize",
                "scf",
                "df_increments = false",
                "df_increments = true",
            ),
            (
                "rimp2",
                "optimize",
                "scf",
                "stability_max_iter = 100",
                "stability_max_iter = 99",
            ),
            (
                "rhf",
                "energy",
                "mp2",
                "frozen_core = false",
                "frozen_core = \"auto\"",
            ),
            (
                "rhf",
                "energy",
                "mp2",
                "auxbasis = \"cc-pvdz-rifit\"",
                "auxbasis = \"cc-pvtz-ri\"",
            ),
            (
                "pdep-rpa",
                "energy",
                "mp2",
                "auxbasis = \"cc-pvdz-ri\"",
                "auxbasis = \"cc-pvtz-ri\"",
            ),
            (
                "rimp2",
                "energy",
                "rpa",
                "auxbasis = \"cc-pvdz-ri\"",
                "auxbasis = \"cc-pvtz-ri\"",
            ),
            (
                "rhf",
                "energy",
                "rpa",
                "quadrature = \"gl\"",
                "quadrature = \"minimax\"",
            ),
            (
                "pdep-rpa",
                "energy",
                "rpa",
                "compute_c6 = true",
                "compute_c6 = false",
            ),
            (
                "pdep-rpa",
                "energy",
                "rpa",
                "cube_margin = 4.0",
                "cube_margin = 5.0",
            ),
            ("rimp2", "energy", "mp2", "omega = 0.42", "omega = 0.3"),
            ("rimp2", "energy", "mp2", "mp2v_r0 = 1.0", "mp2v_r0 = 1.05"),
            (
                "rimp2",
                "energy",
                "mp2",
                "sos_formulation = \"mo\"",
                "sos_formulation = \"ao\"",
            ),
            ("rhf", "energy", "rpa", "u0 = 0.5", "u0 = 0.7"),
            (
                "rhf",
                "energy",
                "gw",
                "method = \"G0W0\"",
                "method = \"evgw\"",
            ),
            (
                "rhf",
                "energy",
                "gw",
                "max_ev_iter = 20",
                "max_ev_iter = 21",
            ),
            ("rhf", "energy", "tddft", "n_roots = 3", "n_roots = 4"),
            (
                "rhf",
                "energy",
                "tddft",
                "spin = \"singlet\"",
                "spin = \"triplet\"",
            ),
            (
                "rhf",
                "energy",
                "optimize",
                "max_steps = 100",
                "max_steps = 5",
            ),
            (
                "rhf",
                "energy",
                "optimize",
                "initial_hessian = \"lindh\"",
                "initial_hessian = \"simple\"",
            ),
            (
                "rhf",
                "energy",
                "optimize",
                "resume = false",
                "g_max_thresh = 1e-5",
            ),
            (
                "rhf",
                "optimize",
                "frequencies",
                "delta = 5e-3",
                "delta = 1e-3",
            ),
            (
                "rhf",
                "optimize",
                "frequencies",
                "temperature = 298.15",
                "temperature = 300.0",
            ),
            (
                "pdep-rpa",
                "optimize",
                "external_potential",
                "point_charges = []",
                "field = [0.0, 0.0, 0.1]",
            ),
        ] {
            let with = |line: &str| config(kind, task, 1, &format!("[{section}]\n{line}\n"));
            let cfg = with(default);
            assert_eq!(check(&cfg), Ok(()), "{kind} {task} [{section}] {default}");
            let w = unused_defaults_warning(&cfg).expect(default);
            let key = default.split(' ').next().unwrap();
            assert!(w.contains(&format!("[{section}] {key}")), "{w}");
            let cfg = with(other);
            assert!(check(&cfg).is_err(), "{kind} {task} [{section}] {other}");
            assert_eq!(unused_defaults_warning(&cfg), None, "{other}");
        }
        // The run fits with [rpa] auxbasis, so the [mp2] default is another
        // basis than the one asked for.
        let rest = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n[rpa]\nauxbasis = \"cc-pvtz-ri\"\n";
        assert!(check(&config("pdep-rpa", "energy", 1, rest)).is_err());
        // A generated basis: the section the run reads holds the resolved name.
        for (mp2, same) in [("accd", true), ("acd", false)] {
            let rest = format!("[mp2]\nauxbasis = \"{mp2}\"\n[rpa]\nauxbasis = \"accd\"\n");
            let mut cfg = config("pdep-rpa", "energy", 1, &rest);
            cfg.rpa.auxbasis = Some("accd(sto-3g,1e-5)#0123456789abcdef".into());
            assert_eq!(check(&cfg).is_ok(), same, "{mp2}");
        }
        // With [rpa] auxbasis omitted the run fits with the set matched to the
        // orbital basis; the old default still passes, with the warning.
        for basis in ["cc-pvdz", "aug-cc-pvtz", "def2-svp"] {
            let rest = "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n";
            let mut cfg = config("pdep-rpa", "energy", 1, rest);
            cfg.basis.name = Some(basis.into());
            assert_eq!(check(&cfg), Ok(()), "{basis}");
            let w = unused_defaults_warning(&cfg).expect(basis);
            assert!(w.contains("[mp2] auxbasis"), "{basis}: {w}");
        }
        // A read key is not reported.
        let read = config("rhf", "energy", 1, "[scf]\nmom_after_iter = 0\n");
        assert_eq!(unused_defaults_warning(&read), None);
    }

    /// Every default the generated full examples write is recognised, except
    /// those listed: the default of the first six depends on the kind or the
    /// configuration, and other checks refuse the rest for a kind that does
    /// not read them. The `[scf]` keys every reference SCF reads are not
    /// looked at.
    #[test]
    fn the_defaults_of_the_full_examples_are_recognised() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/full");
        let mut missed = std::collections::BTreeSet::new();
        let read = [GRADIENT_REFERENCE_KEYS, GRADIENT_FIT_KEYS].concat();
        for file in std::fs::read_dir(dir).unwrap() {
            let path = file.unwrap().path();
            // The `<name>+<feature>` files write keys only their feature reads.
            if path.extension() != Some("toml".as_ref()) || path.to_string_lossy().contains('+') {
                continue;
            }
            let text = std::fs::read_to_string(path).unwrap();
            // A value the minimal input sets is not a default.
            let lines = text.lines().filter(|l| !l.contains("[minimal input]"));
            let text = lines.collect::<Vec<_>>().join("\n");
            let cfg = config("rhf", "energy", 1, "");
            let run = Run::of(&cfg).unwrap();
            for (section, table) in written_keys(&text) {
                if !SECTIONS.contains(&section.as_str()) {
                    continue;
                }
                for (key, value) in table {
                    if section == "scf" && read.contains(&key.as_str()) {
                        continue;
                    }
                    if !is_default(&cfg, &run, &section, &key, &value) {
                        missed.insert(format!("[{section}] {key}"));
                    }
                }
            }
        }
        let by_kind = [
            "[frequencies] ir_intensities",
            "[mp2] c_os",
            "[mp2] c_ss",
            "[rpa] gradient",
            "[rpa] n_quad",
            "[rpa] trunc_thresh",
        ];
        let refused_elsewhere = [
            "[mp2] att_operator",
            "[mp2] linlccd_integrals",
            "[mp2] linlccd_variant",
            "[mp2] oo_diis_size",
            "[mp2] oo_grad_conv",
            "[mp2] oo_level_shift",
            "[mp2] oo_max_iter",
            "[mp2] rings",
            "[mp2] rpa_route",
        ];
        let want = by_kind.into_iter().chain(refused_elsewhere);
        let want: std::collections::BTreeSet<_> = want.map(String::from).collect();
        assert_eq!(missed, want);
    }
}
