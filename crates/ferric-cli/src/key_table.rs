//! The keys each run reads, section by section: one closed table, and the
//! refusal of every key an input writes that its run would ignore.
//!
//! [`Run::reads`] is the table. It covers the sections whose reading depends
//! on `method.kind`, `method.task` or the molecule ([`SECTIONS`]). The other
//! sections are read by every run (`[molecule]`, `[basis]`, `[method]`,
//! `[memory]`, `[parallel]`, `[gpu]`, `[precision]`, `[output]`) or have a
//! closed check of their own (`[dft]`, `[local]`, `[ri]`, `[cc]`, `[eom]`,
//! `[md]`, `[pcm]`, `[cosmo]`). Runs that resolve their own plan from the raw
//! text (`[cell]`, `[cdft]`, and the kinds in [`OWN_PLAN_KINDS`]) check their
//! sections there and are not in the table.
//!
//! A new `method.kind` needs a line in [`Run::mp2`] (and in the other
//! sections it reads); a kind that is missing reads nothing, so its first
//! input with a key is refused. A new key of a listed section needs a kind
//! that reads it (`every_key_is_read_by_some_run`).

use crate::config::{is_gradient_task, re_solves_reference, Config};
use crate::SUPPORTED_METHOD_KINDS;
use ferric_cc::linlccd::LinLccdIntegrals;
use ferric_core::capability::GRADIENT_KINDS;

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

/// Kinds that check their own sections and `[scf]` keys (`crate::cas`,
/// `crate::opmp3`).
pub(crate) const OWN_PLAN_KINDS: &[&str] = &["casscf", "nevpt2", "opmp3"];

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
    /// `[rpa] export_eigpot_prefix` / `export_npz` are set.
    pub export_eigpot: bool,
    pub export_npz: bool,
}

const RPA_CORE: &[&str] = &[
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

impl<'a> Run<'a> {
    /// The run `cfg` describes; `None` for one that checks its own keys.
    pub(crate) fn of(cfg: &'a Config) -> Option<Self> {
        let kind = cfg.method.kind.as_str();
        if cfg.cell.is_some() || cfg.cdft.is_some() || OWN_PLAN_KINDS.contains(&kind) {
            return None;
        }
        Some(Run {
            kind,
            task: cfg.method.task.as_str(),
            open_shell: cfg.molecule.multiplicity > 1,
            local: matches!(cfg.local_model(), Ok(Some(_))),
            exact_linlccd: cfg.mp2.linlccd_integrals() == Ok(LinLccdIntegrals::Exact),
            export_eigpot: cfg.rpa.export_eigpot_prefix.is_some(),
            export_npz: cfg.rpa.export_npz.is_some(),
        })
    }

    /// The table: what this run reads of `section`.
    pub(crate) fn reads(&self, section: &str) -> Reads {
        match section {
            "mp2" => Reads::Only(self.mp2()),
            "rpa" => Reads::Only(self.rpa()),
            "gw" => Reads::Only(self.gw()),
            "tddft" => Reads::when(matches!(self.kind, "tda" | "tddft")),
            "optimize" => Reads::when(self.task == "optimize"),
            "frequencies" => Reads::when(self.task == "frequencies"),
            // The RI-dRPA gradient has no embedding term.
            "external_potential" | "qmmm" => {
                Reads::when(!(self.kind == "pdep-rpa" && is_gradient_task(self.task)))
            }
            "scf" => self.scf(),
            _ => Reads::All,
        }
    }

    fn mp2(&self) -> Vec<&'static str> {
        let extra: &[&'static str] = match self.kind {
            "tda" | "tddft" => return vec!["auxbasis"],
            "linlccd" if self.exact_linlccd => {
                return vec!["frozen_core", "linlccd_variant", "linlccd_integrals"]
            }
            "linlccd" => &["linlccd_variant", "linlccd_integrals"],
            "rimp2" if self.local || is_gradient_task(self.task) => &[],
            "rimp2" if self.open_shell => &["reference"],
            "rimp2" => &["kappa"],
            "mp3" | "ccsd" | "ccd" | "ccsd(t)" | "eom-ccsd" | "drpa" | "rpax" | "wb97x-l-v"
            | "b2plyp" | "dsd-pbep86" => &[],
            "oo-rimp2" => &[
                "oo_max_iter",
                "oo_grad_conv",
                "oo_level_shift",
                "oo_diis_size",
            ],
            "att-rimp2" => &["omega", "att_operator", "att_r0", "att_omega"],
            "mp2-v" => &[
                "mp2v_r0",
                "mp2v_b",
                "mp2v_c",
                "mp2v_attenuator",
                "mp2v_omega",
                "mp2v_vv10_damping",
                "mp2v_nlc_n_radial",
                "mp2v_nlc_n_angular",
            ],
            "scs-mp2" => &["c_os", "c_ss"],
            "scs-mp2-2terfc" => &["c_os", "c_ss", "r0_bonded", "r0_nonbonded"],
            "laplace-mp2" => &["n_quad", "cdd_tol", "cdd_schwarz_thresh", "cdd_pair_thresh"],
            // c_ss is accepted with a warning (SOS-MP2 has no same-spin term).
            "laplace-sos-mp2" => &[
                "n_quad",
                "c_os",
                "c_ss",
                "sos_formulation",
                "domain_cutoff_bohr",
                "cdd_tol",
            ],
            "rs-mp2-rpa" => &[
                "omega",
                "formulation",
                "attenuator",
                "r0",
                "terf_omega",
                "r0_sweep",
                "omega_scan",
                "formulations",
                "rings",
            ],
            _ => return Vec::new(),
        };
        ["auxbasis", "frozen_core"]
            .iter()
            .chain(extra)
            .copied()
            .collect()
    }

    fn rpa(&self) -> Vec<&'static str> {
        let mut keys = RPA_CORE.to_vec();
        match self.kind {
            "pdep-rpa" if is_gradient_task(self.task) => keys.push("gradient"),
            "pdep-rpa" => {
                keys.extend([
                    "run_diagnostics",
                    "xc",
                    "export_eigpot_prefix",
                    "export_npz",
                ]);
                if self.export_eigpot {
                    keys.extend(["export_eigpot_count", "cube_spacing", "cube_margin"]);
                }
                if self.export_npz {
                    keys.extend(RPA_NPZ);
                }
            }
            "gw" | "tdhf-static-polarizability" => keys.extend(["run_diagnostics", "xc"]),
            "bse-tda" => keys.push("run_diagnostics"),
            // The local rings come from a Riccati solve: no frequency grid
            // and no PDEP truncation.
            "rs-mp2-rpa" if !self.local => {
                return vec!["n_quad", "quadrature", "trunc_thresh", "u0"]
            }
            _ => return Vec::new(),
        }
        keys
    }

    fn gw(&self) -> Vec<&'static str> {
        match self.kind {
            "gw" => vec![
                "method",
                "qp_mos",
                "max_ev_iter",
                "ev_conv_thresh",
                "pade_npts",
                "qp_newton_damp",
                "qp_continuation",
                "contour_max_w_evals",
                "frozen_core",
                "reference",
            ],
            "bse-tda" => vec!["frozen_core"],
            "tdhf-static-polarizability" => vec!["frozen_core", "scissor"],
            _ => Vec::new(),
        }
    }

    fn scf(&self) -> Reads {
        if re_solves_reference(self.kind, self.task) {
            let fit = if self.kind == "pdep-rpa" {
                &[]
            } else {
                GRADIENT_FIT_KEYS
            };
            return Reads::Only([GRADIENT_REFERENCE_KEYS, fit].concat());
        }
        let ladder =
            matches!(self.kind, "rhf" | "ksdft") && self.task == "energy" && !self.open_shell;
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
        let kinds: Vec<String> = SUPPORTED_METHOD_KINDS
            .iter()
            .copied()
            .filter(|k| !OWN_PLAN_KINDS.contains(k))
            .filter(|k| !is_gradient_task(self.task) || GRADIENT_KINDS.contains(k))
            .filter(|k| Run { kind: *k, ..plain }.reads(section).has(key))
            .map(|k| format!("\"{k}\""))
            .collect();
        (!kinds.is_empty()).then(|| format!("read by method.kind = {}", kinds.join(", ")))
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
                } else if self.kind == "pdep-rpa" {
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
    let mut keys = cfg.written_keys.get(section).cloned().unwrap_or_default();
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

/// Refuse the keys `cfg` writes in `section` that its run does not read.
pub(crate) fn check_section(cfg: &Config, section: &str) -> Result<(), String> {
    let Some(run) = Run::of(cfg) else {
        return Ok(());
    };
    let reads = run.reads(section);
    let stray: Vec<String> = written(cfg, section)
        .into_iter()
        .filter(|k| !reads.has(k))
        .collect();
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
                "[mp2]\nauxbasis = \"cc-pvdz-ri\"\n",
                &["this run reads [rpa] auxbasis"],
            ),
            (
                "pdep-rpa",
                "energy",
                1,
                "[rpa]\ncompute_c6 = true\n",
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
                "[tddft]\nn_roots = 3\n",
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
}
