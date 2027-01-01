//! Checks across sections: keys the selected method or task does not read, and
//! molecules it cannot represent.

use super::correlation::{AttRimp2Op, CcCfg};
use super::local::LocalModel;
use super::periodic::require_functional;
use super::resources::GpuSection;
use super::scf::is_gradient_task;
use super::Config;
use crate::methods::Functional;
use crate::{key_table, methods};
use ferric_core::capability::{
    COSX_GRADIENT_KINDS, ENERGY_ONLY_KINDS, OPEN_SHELL_ENERGY_KINDS, OPEN_SHELL_OPTIMIZE_KINDS,
    OPEN_SHELL_SCF_KINDS, PCM_KINDS, PCM_OPTIMIZE_KINDS, X2C_KINDS,
};
use ferric_scf::scf_jk::defaults::{omitted_jk, OmittedJk, ReferenceClass};

// ─── Method/section compatibility guards ────────────────────────────────────
//
// Each of these catches a config the CLI used to ACCEPT and then quietly
// answer a different question for: a key that no code path of the selected
// `method.kind`/`task` reads, or a molecule the selected method cannot
// represent. They are pure functions of the config (plus, for the spin
// check, the resolved multiplicity) so they are unit-tested here and called
// from `run()` before any integral is computed.

/// `method.kind`s that accept an open-shell molecule, per task. For
/// `task = "energy"`, `pdep-rpa`/`gw`/`mp2-v` switch to a UHF reference
/// themselves, and `rimp2`/`oo-rimp2` run their unrestricted variants
/// (`u_ri_mp2`/`u_oo_ri_mp2`) on a UHF reference. `att-rimp2` (erfc and
/// terfc), `scs-mp2` and `scs-mp2-2terfc` take the open-shell spin split of
/// `ferric_mp2::u_rimp2::ri_mp2_spin_components_any` (`E_OS = E_αβ`,
/// `E_SS = E_αα + E_ββ`) and `rs-mp2-rpa` the spin-summed U-dRPA, all on a UHF
/// reference (energy only for `rs-mp2-rpa`; the others also have the
/// unrestricted gradient; their local paths stay closed-shell).
/// `laplace-sos-mp2` takes it in its `mo` formulation. `opmp3` runs its
/// own ROHF/ROKS reference, energy only.
/// `tda`/`tddft` run the
/// spin-conserving unrestricted response on a UHF/UKS reference (ROHF/ROKS is
/// refused by `ferric_tddft::run_tddft`). `ksdft` on an open-shell
/// molecule runs UKS (see [`Config::dispatch_kind`]). The gradient paths
/// (`optimize`, `frequencies`) of `rimp2`, `scs-mp2`, `att-rimp2` and
/// `scs-mp2-2terfc` run the unrestricted RI-MP2 gradient on a UHF reference; every other correlated
/// gradient path builds an RHF reference.
fn open_shell_kinds(task: &str) -> &'static [&'static str] {
    match task {
        "energy" => OPEN_SHELL_ENERGY_KINDS,
        "optimize" | "frequencies" => OPEN_SHELL_OPTIMIZE_KINDS,
        _ => OPEN_SHELL_SCF_KINDS,
    }
}

impl Config {
    /// Whether `[dft] dispersion` asks an MP2-based double hybrid
    /// (`b2plyp`, `dsd-pbep86`) for its D3(BJ) set.
    ///
    /// `Ok(false)` when the key is absent. `Ok(true)` for `"d3bj"` or
    /// `"d3(bj)"`: the parameters are the double hybrid's own published
    /// D3(BJ) fit, so an explicit functional name (`"d3bj(pbe)"`) and `mbd` are
    /// errors, never a silent substitution.
    pub fn double_hybrid_d3bj(&self) -> Result<bool, String> {
        let Some(spec) = self.dft.dispersion.as_deref() else {
            return Ok(false);
        };
        match spec.trim().to_ascii_lowercase().as_str() {
            "d3bj" | "d3(bj)" => Ok(true),
            _ => Err(format!(
                "[dft] dispersion = {spec:?} is not available for method.kind = \"{}\": a \
                 double hybrid takes \"d3bj\" (or \"d3(bj)\"), which selects its own published \
                 D3(BJ) set (B2PLYP-D3(BJ), DSD-PBEP86-D3(BJ)). A named functional would \
                 substitute another fit, and MBD@rsSCS has no double-hybrid beta.",
                self.method.kind
            )),
        }
    }

    /// What an omitted `[scf] jk`, `df_j_aux` or `df_k_aux` means for `task`:
    /// the shared rule (`ferric_scf::scf_jk::defaults`), exact four-centre J
    /// and K for every energy. An MP2-family gradient task fits its reference
    /// unless the input sets a key only the four-centre route reads.
    pub fn omitted_scf_jk(&self, task: &str) -> OmittedJk {
        let reference = if methods::entry(&self.method.kind).gradient_takes_scf_jk() {
            ReferenceClass::Mp2Gradient
        } else {
            ReferenceClass::of_functional(self.scf_functional().as_deref())
        };
        let exact_because = self
            .scf
            .exact_route_key()
            .filter(|_| reference == ReferenceClass::Mp2Gradient)
            .map(|key| format!("[scf] {key} reads the four-centre route"));
        let orbital = self.basis.name.as_deref().unwrap_or_default();
        omitted_jk(
            reference,
            crate::ri_j_task_for(task),
            orbital,
            exact_because,
        )
    }

    /// [`ScfCfg::scf_jk_choice`](super::ScfCfg::scf_jk_choice) for this run's kind and `task`, with
    /// [`Config::omitted_scf_jk`] for an omitted `jk`.
    pub fn scf_jk_choice(&self, task: &str) -> Result<Option<ferric_scf::scf_jk::ScfJk>, String> {
        self.scf
            .scf_jk_choice(&self.method.kind, task, &self.omitted_scf_jk(task))
    }

    /// The Kohn-Sham functional the SCF of this run uses when it is one of
    /// the SCF-only kinds: `ksdft`'s required one, and `rhf`/`uhf`/
    /// `rohf` exactly when `[dft] functional` is set -- the functional
    /// promotes the reference to RKS/UKS/ROKS. `None` for every other kind
    /// (their KS reference, if any, comes from `[rpa] xc` / `[tddft] xc` or
    /// is baked into the double hybrid).
    pub fn ks_functional(&self) -> Option<String> {
        match methods::entry(&self.method.kind).functional {
            Functional::Dft { .. } | Functional::RealTime => self.dft.functional.clone(),
            _ => None,
        }
    }

    /// The functional of the run's shared `RhfConfig` (`None`: Hartree-Fock):
    /// [`Config::ks_functional`], `[rpa] xc` for the RPA/GW kinds and `[tddft]
    /// xc` for TDA/TDDFT. `tdhf-static-polarizability` requires one: its own
    /// dispatch arm refuses an unset `[rpa] xc`.
    pub fn scf_functional(&self) -> Option<String> {
        let functional = methods::entry(&self.method.kind).functional;
        self.ks_functional().or_else(|| match functional {
            Functional::Rpa => self.rpa.xc.clone(),
            Functional::Tddft => self.tddft.xc.clone(),
            _ => None,
        })
    }

    /// The kind `run()` DISPATCHES on once the molecule is known. It differs
    /// from `method.kind` by two promotions, both of which keep the answer
    /// the config asked for:
    ///
    /// * `ksdft` on an open-shell molecule -> `"uhf"`: the UKS route
    ///   (`solve_uhf` with `RhfConfig::xc` set, and `ks_gradient_uks` for
    ///   optimize/frequencies). For ROKS use `kind = "rohf"` with `[dft]
    ///   functional`.
    /// * `rhf` with `[dft] functional` -> `"ksdft"`: RKS, identical to
    ///   `ksdft` with the same functional.
    ///
    /// `uhf`/`rohf` with a functional keep their names: the functional in
    /// `RhfConfig::xc` (from [`Config::scf_functional`]) is what
    /// makes their SCF and gradient UKS/ROKS.
    pub fn dispatch_kind(&self, multiplicity: usize) -> &str {
        match self.method.kind.as_str() {
            "ksdft" if multiplicity > 1 => "uhf",
            "rhf" if self.dft.functional.is_some() => "ksdft",
            kind => kind,
        }
    }

    /// Does this run build an integration grid the `[dft]` grid keys describe?
    /// A Kohn-Sham run does, and so does a constrained one, whose weight
    /// operator is integrated on it with or without a functional.
    fn runs_a_ks_grid(&self) -> bool {
        self.ks_grid_functional().is_some() || self.cdft.is_some()
    }

    /// The functional integrated on the run's Kohn-Sham grid, wherever its
    /// name comes from; `None` when the run builds no grid.
    pub(super) fn ks_grid_functional(&self) -> Option<String> {
        match methods::entry(&self.method.kind).functional {
            Functional::HartreeFock => None,
            Functional::Dft { .. } | Functional::RealTime => self.ks_functional(),
            Functional::Rpa => self.rpa.xc.clone(),
            Functional::Tddft => self.tddft.xc.clone(),
            Functional::DoubleHybrid { name, .. } => Some(name().to_string()),
        }
    }

    /// The run's main KS grid (`RhfConfig::dft_grid`): the `[dft]` grid keys
    /// ([`DftCfg::grid_config`](super::DftCfg::grid_config)) when any is set, otherwise `None`: the
    /// functional's default
    /// ([`ferric_dft::grid::AtomicGridConfig::for_functional`]). A constrained
    /// run may write the two sizes in `[cdft]` instead.
    pub fn main_dft_grid(
        &self,
        prune: Option<ferric_dft::prune::PruneScheme>,
    ) -> Result<Option<ferric_dft::grid::AtomicGridConfig>, String> {
        let xc = self.ks_grid_functional();
        match &self.cdft {
            Some(c) => crate::cdft::main_grid(c, &self.dft, prune, xc.as_deref()),
            None => self.dft.grid_config(prune, xc.as_deref()),
        }
    }

    /// Refuse a `[dft]` key that the selected `method.kind` never reads, and
    /// a missing `[dft] functional` where the kind needs one.
    ///
    /// The case that motivated it: a `[dft] functional` on a kind that runs no
    /// functional (a correlated method on an HF reference, or an RPA/TDDFT
    /// kind whose functional comes from its own section) would print a
    /// result without that functional under a config that asks for it. A
    /// plain HF number in the output looks exactly like a DFT one.
    ///
    /// On the SCF-only kinds the functional is READ: `rhf`/`uhf`/`rohf` +
    /// `[dft] functional` run RKS/UKS/ROKS (see [`Config::ks_functional`]).
    ///
    /// `[dft] dispersion` is not handled here: `run()` already refuses it for
    /// any run without a Kohn-Sham SCF, with its own message, before this
    /// runs.
    pub fn validate_dft_section(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        require_functional(kind, self.dft.functional.as_deref())?;
        if let Some(f) = self.dft.functional.as_deref() {
            // The double hybrids warn when it is not their own.
            let hint = match methods::entry(kind).functional {
                Functional::Dft { .. } | Functional::RealTime | Functional::DoubleHybrid { .. } => {
                    None
                }
                Functional::Rpa => {
                    Some("this method's Kohn-Sham reference is selected by [rpa] xc".to_string())
                }
                Functional::Tddft => {
                    Some("the TDDFT functional is selected by [tddft] xc".to_string())
                }
                Functional::HartreeFock => Some(format!(
                    "kind = \"{kind}\" runs on a Hartree-Fock reference"
                )),
            };
            if let Some(hint) = hint {
                return Err(format!(
                    "[dft] functional = \"{f}\" is not used by method.kind = \"{kind}\"; the run \
                     would silently ignore it and report a result without that functional -- \
                     {hint}. Remove the key, or pick a kind that uses it."
                ));
            }
        }
        if (self.dft.lambda.is_some() || self.dft.omega.is_some()) && kind != "wb97x-l-v" {
            return Err(format!(
                "[dft] lambda / omega are the wB97X-L-V double-hybrid parameters and are only \
                 read by method.kind = \"wb97x-l-v\"; got kind = \"{kind}\", which would \
                 silently ignore them"
            ));
        }
        if self.dft.sets_grid_size() {
            // Values first (they are errors on any kind), then whether this
            // kind builds a grid for them to size at all.
            self.dft
                .grid_config(None, self.ks_grid_functional().as_deref())?;
            if !self.runs_a_ks_grid() {
                return Err(format!(
                    "[dft] grid_radial / grid_angular have no Kohn-Sham grid to size: \
                     method.kind = \"{kind}\" runs no exchange-correlation functional here, so \
                     the keys would be silently ignored"
                ));
            }
            if kind == "gw" {
                return Err("[dft] grid_radial / grid_angular are not supported with \
                            method.kind = \"gw\": the Sigma_x - v_xc correction evaluates v_xc \
                            on the DEFAULT grid, so it would not match a reference SCF run on \
                            this one"
                    .to_string());
            }
        }
        if let Some(s) = self.dft.grid_prune.as_deref() {
            // A value that parses to "no pruning" asks for nothing, so it is
            // harmless anywhere. A malformed value is left for `run()`'s
            // strict parse, which reports it first.
            let prunes = matches!(
                ferric_dft::prune::PruneScheme::parse_config_str(s),
                Ok(Some(_))
            );
            if prunes && !self.runs_a_ks_grid() {
                return Err(format!(
                    "[dft] grid_prune = \"{s}\" has no Kohn-Sham grid to prune: method.kind = \
                     \"{kind}\" runs no exchange-correlation functional here, so the key would \
                     be silently ignored"
                ));
            }
        }
        // GW's Sigma_x - v_xc correction evaluates v_xc on the default grid,
        // so ANY grid key, even one that turns pruning or the cutoff off
        // ("none", 0), would move the reference SCF off that grid.
        if kind == "gw"
            && (self.dft.grid_prune.is_some()
                || self.dft.grid_weight_cut.is_some()
                || self.dft.grid_partition.is_some())
        {
            return Err(
                "[dft] grid_prune / grid_weight_cut / grid_partition are not supported with \
                 method.kind = \"gw\": the Sigma_x - v_xc correction evaluates v_xc on the \
                 DEFAULT grid, so any other reference grid (\"none\" and 0 included) would \
                 not match it"
                    .to_string(),
            );
        }
        // Value first (an error on any kind), then whether a grid reads it.
        if self.dft.grid_partition()?.is_some() && !self.runs_a_ks_grid() {
            let p = self.dft.grid_partition.as_deref().unwrap_or_default();
            return Err(format!(
                "[dft] grid_partition = \"{p}\" has no Kohn-Sham grid to partition: \
                 method.kind = \"{kind}\" runs no exchange-correlation functional here, so \
                 the key would be silently ignored"
            ));
        }
        // Value first (an error on any kind); a cutoff of 0 asks for nothing,
        // so it is harmless anywhere.
        if let Some(cut) = self.dft.grid_weight_cut()? {
            if !self.runs_a_ks_grid() {
                return Err(format!(
                    "[dft] grid_weight_cut = {cut:e} has no Kohn-Sham grid to cut: method.kind = \
                     \"{kind}\" runs no exchange-correlation functional here, so the key would \
                     be silently ignored"
                ));
            }
            if kind == "gw" {
                return Err(
                    "[dft] grid_weight_cut is not supported with method.kind = \"gw\": \
                     the Sigma_x - v_xc correction evaluates v_xc on the DEFAULT grid, so it \
                     would not match a reference SCF run on this one"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    /// Refuse an open-shell molecule for a `method.kind`/`task` that can only
    /// build a closed-shell (RHF/RKS) reference.
    ///
    /// Two failure modes, one cause (`solve_rhf` never read the multiplicity):
    ///
    /// * an ODD electron count (measured: `ksdft` on the OH doublet, before
    ///   that kind was routed to UKS) died in the SCF with
    ///   `ScfConvergence { iterations: 0, last_energy: 0.0 }`, which reads as
    ///   a convergence problem rather than "this method is closed-shell";
    /// * an EVEN count with multiplicity > 1 SUCCEEDED as the singlet: water
    ///   with multiplicity = 3 under `rimp2` returned the singlet's RI-MP2
    ///   energy, to every digit.
    ///
    /// `solve_rhf` now refuses both itself (`ferric_scf::rhf::require_closed_shell`),
    /// which is the backstop; this check runs first so the CLI can say what
    /// IS available for the kind the user picked.
    pub fn validate_multiplicity(&self, multiplicity: usize) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if let ("laplace-sos-mp2", true, Some(form @ ("ao" | "ao-sparse" | "local"))) =
            (kind, multiplicity > 1, self.mp2.sos_formulation.as_deref())
        {
            return Err(format!(
                "[mp2] sos_formulation = \"{form}\" requires a closed-shell (restricted) \
                 reference, but the molecule has multiplicity = {multiplicity}; use \
                 sos_formulation = \"mo\" (the default) for an open-shell molecule"
            ));
        }
        if multiplicity <= 1 || open_shell_kinds(task).contains(&kind) {
            return Ok(());
        }
        let hint = match methods::entry(kind).open_shell_hint {
            Some(hint) => hint.replace("{kind}", kind).replace("{task}", task),
            None => format!("no open-shell variant of kind = \"{kind}\" is available from the CLI"),
        };
        Err(format!(
            "method.kind = \"{kind}\" (task = \"{task}\") requires a closed-shell (restricted) \
             reference, but the molecule has multiplicity = {multiplicity}; running it would \
             either fail in the SCF or silently compute the closed-shell singlet. {hint}."
        ))
    }

    /// Refuse the `[scf]` keys the open-shell SCF drivers (UHF/UKS, ROHF/ROKS)
    /// never read, when the run is open-shell: `kind = "uhf"`/`"rohf"`, or any
    /// kind on a molecule with `multiplicity > 1` (its reference is UHF).
    ///
    /// * `[scf] diis = "adiis" | "ediis"`: the open-shell solvers always run
    ///   plain Pulay DIIS (the energy-based variants exist for the closed-shell
    ///   driver only). `diis = "pulay"` is what they run, so it is admitted.
    /// * `[scf] smearing_sigma`: Fermi-Dirac smearing is closed-shell only; the
    ///   open-shell drivers keep integer occupations.
    ///
    /// A silently ignored convergence aid reads as "set, and it did not help".
    /// Honouring either is a solver change (the energy-based DIIS history and
    /// the fractional-occupation density are not one-line wire-ups there).
    pub fn validate_open_shell_scf_keys(&self, multiplicity: usize) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        if multiplicity <= 1 && methods::entry(kind).solver.is_none() {
            return Ok(());
        }
        let what = if multiplicity > 1 {
            format!("multiplicity = {multiplicity}")
        } else {
            format!("method.kind = \"{kind}\"")
        };
        if self.scf.diis_flavor()? != ferric_scf::diis::DiisFlavor::Pulay {
            return Err(format!(
                "[scf] diis = {:?} is not supported for an open-shell reference ({what}): \
                 UHF/UKS and ROHF/ROKS always run plain Pulay DIIS, so the key would be \
                 silently ignored. Remove it (or use diis = \"pulay\")",
                self.scf.diis
            ));
        }
        if self.scf.smearing_sigma.is_some() {
            return Err(format!(
                "[scf] smearing_sigma is not supported for an open-shell reference ({what}): \
                 Fermi smearing is implemented for the closed-shell solver only, so the key \
                 would be silently ignored. Remove it"
            ));
        }
        Ok(())
    }
    /// The route capability table (`ferric_core::capability::check`) on the
    /// run as configured: kind, task (`optimize` / `frequencies` need a
    /// gradient), an open-shell molecule, `[pcm]` and `[scf] relativistic`.
    /// `try_run` calls it right after [`Config::validate_multiplicity`] and
    /// the open-shell key check, before the basis is loaded, so the
    /// tailored messages of those checks (and of `validate_task_compat`)
    /// come first and this is what is left: chiefly a gradient task on a kind
    /// with no gradient outside `ENERGY_ONLY_KINDS`, which
    /// `run_optimize` / `run_frequencies` refused only after the basis and
    /// memory pool were set up. The message names every kind that runs the
    /// whole route.
    pub fn validate_route(&self, multiplicity: usize) -> Result<(), String> {
        use ferric_core::capability::{capabilities, check, Route, Task};
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if capabilities(kind).is_none() || !matches!(task, "energy" | "optimize" | "frequencies") {
            // Unknown kinds and tasks have their own messages in `try_run`.
            return Ok(());
        }
        let route = Route {
            kind,
            task: Task::from_cli(task),
            open_shell: multiplicity > 1,
            solvent: self.pcm.is_some(),
            relativistic: matches!(self.scf.relativistic_resolved(), Ok(Some(_))),
        };
        check(&route).map_err(|e| {
            if route.task.needs_gradient()
                && !ferric_core::capability::GRADIENT_KINDS.contains(&kind)
            {
                format!("method.task = \"{task}\" needs a method.kind with a nuclear gradient: {e}")
            } else {
                format!("method.kind = \"{kind}\" (task = \"{task}\"): {e}")
            }
        })
    }

    /// `[mp2] rpa_route` and its windows: their values, and that `[local]` does not ignore them.
    fn validate_full_rank_rpa(&self) -> Result<(), String> {
        self.mp2.full_rank_rpa()?;
        let named = self.mp2.rpa_route.is_some() || self.mp2.rpa_local_fit.is_some();
        if named && matches!(self.local_model(), Ok(Some(_))) {
            return Err(
                "[mp2] rpa_route and its windows choose how the full-rank dRPA is evaluated; \
                 [local] runs the amplitude solver, which reads none of them"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// `[mp2] lr_propagator` makes the long-range ring in imaginary time from the `[rpa]`
    /// frequency grid alone: `[rpa] trunc_thresh` would change the dense dRPA and nothing here.
    fn validate_local_response_rpa(&self, kind: &str) -> Result<(), String> {
        self.validate_full_rank_rpa()?;
        let truncates = self.rpa.trunc_thresh.is_some_and(|t| t > 0.0);
        if kind == "rs-mp2-rpa" && self.mp2.lr_propagator.is_some() && truncates {
            return Err(
                "[rpa] trunc_thresh truncates the dense dRPA, which [mp2] lr_propagator \
                 replaces by the local response: that response would ignore it. Remove \
                 trunc_thresh (or set it to 0), or remove lr_propagator"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Refuse a `[scf]`/`[rpa]` setting that the selected `method.task` path
    /// never reads, or reads inconsistently.
    ///
    /// * `pdep-rpa` + `task = "optimize"` + `[rpa] xc`: the RPA optimizer
    ///   (`ferric_rpa::optimize::optimize_geometry_rpa`) takes no functional
    ///   and always builds an RHF reference, so the run optimized RPA@HF and
    ///   printed "(RHF + RPA)" under a config asking for RPA@<xc> (measured:
    ///   H2/STO-3G with xc = "PBE" converged to -1.1375270338 "(RHF + RPA)").
    ///   Refused rather than warned: the result is a different method, not a
    ///   slightly different number.
    ///
    /// * `[scf] k_builder = "cosx"` + a gradient task on a kind whose
    ///   gradient does not differentiate COSX (everything except
    ///   [`COSX_GRADIENT_KINDS`]: the RI-MP2 and RPA gradients
    ///   have no COSX exchange response). Pairing COSX energies with an exact-exchange gradient
    ///   steers the optimizer to the exact-exchange stationary point while its
    ///   energies come from COSX (measured on water by central FD: -8.9e-6
    ///   Ha/Bohr at STO-3G, -1.4e-5 at cc-pVDZ). RHF/RKS, UHF/UKS and
    ///   ROHF/ROKS route through `restricted_scf_gradient` /
    ///   `unrestricted_scf_gradient` / `restricted_open_scf_gradient`, which
    ///   differentiate the COSX (and RI-J) energy the SCF built, so they are
    ///   admitted here; the library refuses the configurations those gradients
    ///   do not cover (the overlap fit with a functional, or for ROHF/ROKS)
    ///   before the SCF.
    pub fn validate_task_compat(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if matches!(kind, "rpa" | "pdep-rpa") && is_gradient_task(task) {
            if let Some(xc) = self.rpa.xc.as_deref() {
                return Err(format!(
                    "[rpa] xc = \"{xc}\" is not supported with method.kind = \"{kind}\", \
                     task = \"{task}\": the RPA gradient always differentiates an RHF \
                     reference (RPA@HF), so the functional would be silently ignored. Remove \
                     [rpa] xc to optimize on the RPA@HF surface, or use task = \"energy\" for \
                     RPA@{xc}."
                ));
            }
        }
        // The TDHF static polarizability is wired and checked on a Kohn-Sham
        // reference only. The arm refused a missing `[rpa] xc` too, but only
        // after the (HF) reference SCF had run.
        if kind == "tdhf-static-polarizability" && self.rpa.xc.is_none() {
            return Err(
                "method.kind = \"tdhf-static-polarizability\" requires [rpa] xc \
                 (e.g. xc = \"PBE\") -- this path is only wired and checked for a \
                 Kohn-Sham reference"
                    .to_string(),
            );
        }
        if task != "energy" && ENERGY_ONLY_KINDS.contains(&kind) {
            return Err(format!(
                "method.kind = \"{kind}\" supports task = \"energy\" only (got \"{task}\" with \
                 multiplicity = {}): it has no nuclear gradient, for closed or open shells, and \
                 optimize/frequencies are built from analytic gradients. Use task = \"energy\".",
                self.molecule.multiplicity
            ));
        }
        self.validate_cli_wired_keys()?;
        if task != "energy" && self.scf.k_builder_is_cosx() && !COSX_GRADIENT_KINDS.contains(&kind)
        {
            return Err(format!(
                "[scf] k_builder = \"cosx\" is not supported with method.kind = \"{kind}\", \
                 task = \"{task}\": this method's gradient is built from exact exchange, so it would not be the derivative of the COSX energy. \
                 COSX gradients exist for kind = \"rhf\" / \"uhf\" / \"rohf\" / \"ksdft\"; \
                 use k_builder = \"direct\" or \"link\" here, or task = \"energy\"."
            ));
        }
        // Last, so a refusal above that says more comes first.
        key_table::check(self)
    }
}

impl Config {
    /// The typed `[gpu]` + `[precision]` request (call after
    /// `validate_loaded_values`; a malformed `[precision]` key reads as unset
    /// here). The `--gpu` flag is added by the caller.
    pub fn gpu_explicit(&self) -> ferric_core::gpu::GpuSettingsExplicit {
        ferric_core::gpu::GpuSettingsExplicit {
            precision_section: self.precision.typed().unwrap_or_default(),
            ..self.gpu.explicit()
        }
    }

    /// Value checks on `[external_potential]` smeared-charge widths and the
    /// `[pcm]` section, run by [`load_config`](super::load_config) so a bad value fails at load
    /// time on every entry point.
    /// `dfj-f32` in `[precision] mixed_kernels` names the f32 RI-J tensor
    /// (`ferric_scf::df_j::resolve_ri_j_precision`); naming it next to
    /// `ri_j_precision = "f64"` asks for both precisions and is refused.
    pub(super) fn check_ri_j_precision_against_mixed_kernels(&self) -> Result<(), String> {
        let gpu_kernels = match &self.gpu {
            GpuSection::Table(t) => t.mixed_kernels.as_ref(),
            GpuSection::Preset(_) => None,
        };
        let names_dfj_f32 = self
            .precision
            .mixed_kernels
            .iter()
            .chain(gpu_kernels)
            .flatten()
            .any(|k| k.trim() == ferric_core::gpu::MixedKernel::DfjF32.name());
        if names_dfj_f32
            && self.scf.ri_j_precision_resolved()? == Some(ferric_scf::df_j::RiJPrecision::F64)
        {
            return Err(
                "[scf] ri_j_precision = \"f64\" contradicts \"dfj-f32\" in mixed_kernels \
                 (which asks for the f32 RI-J tensor); drop one of them"
                    .into(),
            );
        }
        Ok(())
    }
    /// Every post-parse value check `load_config` runs, in order: memory,
    /// SCF, `[mp2] linlccd_variant` and the `[local]` values, then the
    /// CLI-wired keys.
    pub(super) fn validate_loaded_values(&self) -> Result<(), String> {
        self.validate_md()?;
        crate::geom_resume::validate(self)?;
        self.memory.validate()?;
        self.parallel.validate()?;
        self.gpu.validate()?;
        self.precision.validate()?;
        self.gpu_explicit().check_precision_aliases()?;
        self.scf.validate()?;
        self.check_ri_j_precision_against_mixed_kernels()?;
        self.validate_guess_basis_keys()?;
        self.mp2.linlccd_variant()?;
        self.mp2.linlccd_integrals()?;
        self.cc_ladder()?;
        self.cc_fno()?;
        self.local_model()?;
        self.external_potential.validate()?;
        match &self.pcm {
            Some(pcm) => pcm.to_pcm_config().map(|_| ()),
            None => Ok(()),
        }
    }

    /// What `[local]` on `method.kind = "rs-mp2-rpa"` does not support, each
    /// refused by the key that asks for it: more than one point, the smaller
    /// fitting set of the long range, a canonical reference, and with the
    /// per-range masks (`ferric_rpa::rs_mp2_rpa_local`) the terf split (the
    /// signed long-range factor has no path under masking), so `attenuator`,
    /// `r0`, `r0_sweep` and `terf_omega`. The matched subtraction
    /// (`ferric_rpa::rs_mp2_rpa_matched`) takes the terf split, and refuses
    /// formulation `"mixed-rings"` and `rings = "all"`. `integral_direct`,
    /// `virtual_space` and `eps_sweep` are refused by the shared rules above
    /// and below; open shell by the closed-shell rule at the end of
    /// [`Config::validate_local`].
    fn validate_local_rs_mp2_rpa(&self, model: &LocalModel) -> Result<(), String> {
        let m = &self.mp2;
        let terf_keys = [
            (
                m.attenuator.as_deref().is_some_and(|a| a != "erf"),
                "attenuator",
            ),
            (m.r0.is_some(), "r0"),
            (m.r0_sweep.is_some(), "r0_sweep"),
            (m.terf_omega.is_some(), "terf_omega"),
        ];
        // One point, one formulation: the local route is a single-point
        // approximation, compared against the RI scan point by point.
        let scan_keys = [
            (m.omega_scan.is_some(), "omega_scan"),
            (m.formulations.is_some(), "formulations"),
        ];
        if let Some((_, key)) = scan_keys.iter().find(|(set, _)| *set) {
            return Err(format!(
                "[local] with method.kind = \"rs-mp2-rpa\" runs one omega and one \
                 formulation: [mp2] {key} is not supported under [local]. Run the points as \
                 separate inputs, or remove [local] to scan exactly"
            ));
        }
        if m.lr_aux_threshold.is_some() {
            return Err(
                "[mp2] lr_aux_threshold (and lr_local_fit, lr_propagator) is not read \
                 under [local], which fits every range in the full set: remove one of the two"
                    .to_string(),
            );
        }
        if model.matched.is_some() {
            m.validate_matched_subtraction()?;
        } else if let Some((_, key)) = terf_keys.iter().find(|(set, _)| *set) {
            return Err(format!(
                "[local] with method.kind = \"rs-mp2-rpa\" supports the erf split only: \
                 [mp2] {key} selects the terf split, whose long-range factor is the signed \
                 [B_C; B_terfc] and has no path under the amplitude mask. Remove [mp2] {key} \
                 (erf), set [local] subtraction = \"matched\", or remove [local] to run terf \
                 exactly"
            ));
        }
        if model.reference {
            return Err(
                "[local] reference = true is not supported with method.kind = \"rs-mp2-rpa\": \
                 there is no canonical reference inside the local run; compare with the same \
                 input without [local] (the RI scan), which is the eps -> 0 limit"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// The integral-direct-specific `[local]` rules: the kind, and the
    /// validated terfc parameter box of the Schwarz cut (the angular-momentum
    /// limit needs the molecule's basis and is reported when the run starts).
    fn validate_local_direct(&self, kind: &str, model: &LocalModel) -> Result<(), String> {
        // the local OP-MP3 shares the local MP2 maps, but has no integral-direct path
        let maps_kind = matches!(kind, "rimp2" | "att-rimp2" | "opmp3");
        if kind != "rimp2" && kind != "att-rimp2" {
            if let Some(l) = self.local.as_ref() {
                // The kinds a key applies to: the local MP2, or also the
                // local OP-MP3 on the MP2 maps.
                const MP2: &str = "\"rimp2\" or \"att-rimp2\"";
                const MAPS: &str = "\"rimp2\", \"att-rimp2\" or \"opmp3\"";
                // (key set?, key, what it selects, what the other kinds do
                // instead, the kinds it applies to)
                let mp2_only: [(bool, &str, &str, &str, &str); 4] = [
                    (
                        l.integral_direct.is_some(),
                        "integral_direct",
                        "is the integral-direct local MP2",
                        "",
                        MP2,
                    ),
                    (
                        // rs-mp2-rpa's local MP2 ranges run the same PCG
                        l.cg_energy_target.is_some() && kind != "rs-mp2-rpa",
                        "cg_energy_target",
                        "sets the energy-error stop of the local-MP2 amplitude solve",
                        ", which solves to its own tolerance",
                        MP2,
                    ),
                    (
                        l.mask_certificate.is_some(),
                        "mask_certificate",
                        "is the Hylleraas mask certificate of the local MP2",
                        "",
                        MP2,
                    ),
                    (
                        l.virtual_space.is_some() && !maps_kind,
                        "virtual_space",
                        "selects the VV-HV build of the local MP2",
                        ", which always uses the dense build",
                        MAPS,
                    ),
                ];
                if let Some((_, key, what, instead, kinds)) = mp2_only.iter().find(|r| r.0) {
                    return Err(format!(
                        "[local] {key} {what} and applies to method.kind = {kinds} only (got \
                         \"{kind}\"{instead})"
                    ));
                }
            }
        }
        if kind == "att-rimp2"
            && model.direct.as_ref().is_some_and(|d| d.schwarz_skip > 0.0)
            && self.mp2.att_rimp2_op()? == AttRimp2Op::Terfc
        {
            // A basis given by `path` has no registry name; the table default
            // is not consulted there, so the check runs when r0 is explicit.
            let basis = self.basis.name.as_deref().unwrap_or("");
            if self.mp2.att_r0.is_some() || !basis.is_empty() {
                ferric_integrals::schwarz::check_terfc_parameters_validated(
                    self.mp2.att_rimp2_operator(basis)?,
                )
                .map_err(|e| format!("[local] integral_direct: {e}"))?;
            }
        }
        Ok(())
    }

    /// The `[cc] ladder` route for closed-shell CCSD (`Auto` when the
    /// section or key is absent).
    pub fn cc_ladder(&self) -> Result<ferric_cc::CcsdLadder, String> {
        self.cc
            .as_ref()
            .map_or(Ok(ferric_cc::CcsdLadder::Auto), CcCfg::ladder)
    }

    /// The `[cc] fno_threshold` / `fno_retained` criterion (`None` when the
    /// section or keys are absent).
    pub fn cc_fno(&self) -> Result<Option<ferric_cc::fno::FnoCriterion>, String> {
        self.cc.as_ref().map_or(Ok(None), CcCfg::fno)
    }

    /// `[eom]` is read by `eom-ccsd` only, and its values are checked here.
    fn validate_eom_section(&self, kind: &str) -> Result<(), String> {
        let Some(eom) = &self.eom else {
            return Ok(());
        };
        if kind != "eom-ccsd" {
            return Err(format!(
                "[eom] is read by method.kind = \"eom-ccsd\" only; kind = \"{kind}\" would \
                 silently ignore it"
            ));
        }
        eom.to_config(None).map(|_| ())
    }

    /// The `[eom]` solver config (defaults when the section is absent).
    pub fn eom_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::eom_ccsd::EomCcsdConfig, String> {
        self.eom
            .clone()
            .unwrap_or_default()
            .to_config(memory_budget_bytes)
    }

    /// `[adc2]` is read by `adc2` only, and its values are checked here.
    fn validate_adc2_section(&self, kind: &str) -> Result<(), String> {
        let Some(adc2) = &self.adc2 else {
            return Ok(());
        };
        if kind != "adc2" {
            return Err(format!(
                "[adc2] is read by method.kind = \"adc2\" only; kind = \"{kind}\" would \
                 silently ignore it"
            ));
        }
        adc2.to_config(None).map(|_| ())
    }

    /// The `[adc2]` solver config (defaults when the section is absent).
    pub fn adc2_config(
        &self,
        memory_budget_bytes: Option<usize>,
    ) -> Result<ferric_cc::adc2::Adc2Config, String> {
        self.adc2
            .clone()
            .unwrap_or_default()
            .to_config(memory_budget_bytes)
    }

    /// `[cc]` is read by the closed-shell CCSD kinds only. An open shell
    /// admits the section when it says no more than `ladder = "auto"`, the
    /// default.
    fn validate_cc_section(&self, kind: &str, mult: usize) -> Result<(), String> {
        let Some(cc) = &self.cc else {
            return Ok(());
        };
        if !matches!(kind, "ccsd" | "ccsd(t)" | "eom-ccsd") {
            return Err(format!(
                "[cc] is read by method.kind = \"ccsd\", \"ccsd(t)\" and \"eom-ccsd\" only; \
                 kind = \"{kind}\" would silently ignore it"
            ));
        }
        if kind == "eom-ccsd" && self.cc_fno()?.is_some() {
            return Err(
                "[cc] fno_threshold / fno_retained are read by kind = \"ccsd\" and \"ccsd(t)\" only: the \
                 ΔMP2 correction restores a ground-state correlation energy and says nothing \
                 about an excitation energy"
                    .into(),
            );
        }
        let default_only = cc.ladder.as_deref().is_none_or(|l| l == "auto")
            && cc.fno_threshold.is_none()
            && cc.fno_retained.is_none();
        if mult > 1 && !default_only {
            return Err(format!(
                "[cc] applies to closed-shell CCSD only; multiplicity = {mult} would take an \
                 open-shell route with no ladder choice"
            ));
        }
        Ok(())
    }

    /// `[scf] guess_basis` / `guess_projection`: strict parse, and refused
    /// for a periodic `[cell]` system (the secondary-basis guess is molecular).
    pub(super) fn validate_guess_basis_keys(&self) -> Result<(), String> {
        self.scf.guess_basis_config()?;
        if self.scf.guess_basis.is_none() {
            return Ok(());
        }
        if self.cell.is_some() {
            return Err(
                "[scf] guess_basis is not supported for a periodic [cell] system: \
                        the secondary-basis guess is molecular only"
                    .into(),
            );
        }
        Ok(())
    }

    /// Kind/task/value checks for the keys that wire Python-only library
    /// capabilities into the CLI: `[pcm]`, `[scf] stability_descent`,
    /// `[dft] grid_radial`/`grid_angular` (task side; the kind side is in
    /// [`Config::validate_dft_section`]), `[mp2] oo_*`, `[mp2] terf_omega`,
    /// `[mp2] attenuator`/`r0` on `att-rimp2`, and `[gw] reference`.
    ///
    /// Every refusal is a key the selected kind/task would otherwise read
    /// wrongly or not at all. Pure function of the config: the multiplicity
    /// is `[molecule] multiplicity`, which is what the solved molecule
    /// carries (with `[qmmm]` too — the QM region takes it).
    /// `[scf] relativistic`: energies only, for [`X2C_KINDS`], molecules only.
    fn validate_relativistic(&self) -> Result<(), String> {
        let Some(rel) = self.scf.relativistic_resolved()? else {
            return Ok(());
        };
        let (kind, task) = (self.method.kind.as_str(), self.method.task.as_str());
        let name = rel.as_str();
        if task != "energy" {
            return Err(format!(
                "[scf] relativistic = \"{name}\" is not supported with method.task = \"{task}\": \
                 the X2C-1e core Hamiltonian has no analytic nuclear derivative, so a gradient \
                 or Hessian would belong to the nonrelativistic surface. Use task = \"energy\"."
            ));
        }
        if self.cell.is_some() {
            return Err(format!(
                "[scf] relativistic = \"{name}\" is not available with [cell]: X2C-1e is built \
                 for a molecule's nuclear potential only"
            ));
        }
        if !X2C_KINDS.contains(&kind) {
            return Err(format!(
                "[scf] relativistic = \"{name}\" is wired for method.kind = {} only; kind = \
                 \"{kind}\" either rebuilds the nonrelativistic core Hamiltonian from the \
                 reference or has not been checked against an X2C reference. Remove \
                 relativistic, or use one of those kinds.",
                X2C_KINDS.join(", ")
            ));
        }
        Ok(())
    }

    /// `[pcm]`: its own keys, no `[cosmo]` beside it, and the kinds and tasks
    /// whose solvent treatment is wired.
    fn validate_pcm(&self, kind: &str, task: &str) -> Result<(), String> {
        if let Some(pcm) = &self.pcm {
            pcm.to_pcm_config()?;
            if self.cosmo.is_some() {
                return Err(
                    "[pcm] and [cosmo] are both set: they are two models of the same \
                            solvent and would be ADDED, solvating the molecule twice. Keep one."
                        .to_string(),
                );
            }
            let optimize_ok = task == "optimize" && PCM_OPTIMIZE_KINDS.contains(&kind);
            if task != "energy" && !optimize_ok {
                return Err(format!(
                    "[pcm] is not supported with method.task = \"{task}\" for kind = \
                     \"{kind}\": the IEF-PCM gradient term is wired into task = \"optimize\" \
                     for kind = {} only, so this run would mix a vacuum gradient/Hessian with \
                     solvated energies. Use task = \"energy\".",
                    PCM_OPTIMIZE_KINDS.join(", ")
                ));
            }
            if !PCM_KINDS.contains(&kind) {
                return Err(format!(
                    "[pcm] is wired for method.kind = {} only; kind = \"{kind}\" would run \
                     its method on a solvated reference whose solvent treatment has not been \
                     validated for it. Remove [pcm], or use one of those kinds.",
                    PCM_KINDS.join(", ")
                ));
            }
            if kind == "pdep-rpa" && self.rpa.export_npz.is_some() {
                return Err(
                    "[pcm] with [rpa] export_npz is not supported: the NPZ property \
                            paths re-run free-atom and property SCFs from the same SCF \
                            config, which would put isolated atoms in the solvent cavity. \
                            Run the export without [pcm]."
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    /// `[scf] stability_max_iter` / `stability_max_subspace` only where a
    /// stability eigensolve runs: a limit of a solve that never happens is an
    /// error, not ignored.
    fn validate_stability_limits(&self) -> Result<(), String> {
        let s = &self.scf;
        let key = match (s.stability_max_iter, s.stability_max_subspace) {
            (Some(_), _) => "stability_max_iter",
            (None, Some(_)) => "stability_max_subspace",
            (None, None) => return Ok(()),
        };
        let cdft_descends = |c: &crate::cdft::CdftCfg| c.stability_descent != Some(false);
        if s.runs_stability_check() || self.cdft.as_ref().is_some_and(cdft_descends) {
            return Ok(());
        }
        Err(format!(
            "[scf] {key} limits the stability eigensolve, which this run does not do; set \
             check_stability = true or stability_descent = true, or remove it"
        ))
    }

    /// `[scf] stability_descent`: task = "energy" on a descent-capable SCF only.
    fn validate_stability_descent(&self, kind: &str, task: &str) -> Result<(), String> {
        if self.scf.stability_descent {
            if task != "energy" {
                return Err(format!(
                    "[scf] stability_descent is supported for task = \"energy\" only (got \
                     \"{task}\"): a descent can switch the electronic state between geometry \
                     steps, so the surface being followed would not be one surface."
                ));
            }
            let m = methods::entry(kind);
            if !m.is_rhf_or_uhf_solver() {
                let why = if m.is_scf() {
                    "ROHF/ROKS has no implemented orbital Hessian (the Roothaan \
                     open-shell Hessian is a third operator), so there is no \
                     descent to follow"
                        .to_string()
                } else {
                    format!("kind = \"{kind}\" does not run the descent-capable SCF")
                };
                return Err(format!(
                    "[scf] stability_descent is honoured by kind = \"rhf\", \"uhf\" and \
                     \"ksdft\" only: {why}."
                ));
            }
        }
        Ok(())
    }

    /// `[scf] save_reference` / `read_reference` / `reference_file` /
    /// `read_reference_other_build` (combinations: `ReferenceKeys::validate`):
    /// only the runs whose reference SCF is the shared one in `try_run` (the
    /// correlated kinds, `task = "energy"`) save or read it. Everything else
    /// solves its SCF elsewhere (its own driver, a convergence ladder, one SCF
    /// per geometry), so the key would be silently ignored there.
    pub fn validate_reference_io(&self) -> Result<(), String> {
        let s = &self.scf;
        let keys = s.reference_keys();
        keys.validate(crate::reference_io::Surface::Cli)?;
        let Some(key) = keys.key() else {
            return Ok(());
        };
        let task = self.method.task.as_str();
        if task != "energy" {
            return Err(format!(
                "[scf] {key} is supported for task = \"energy\" only (got \"{task}\"): \
                 an optimization or a Hessian solves a new SCF at every geometry"
            ));
        }
        if self.periodic.is_some() || self.cell.is_some() {
            return Err(format!(
                "[scf] {key} is not supported with [cell]: the periodic SCF is not checkpointed"
            ));
        }
        let kind = self.dispatch_kind(self.molecule.multiplicity);
        let m = methods::entry(kind);
        let why = if m.is_scf() {
            Some(
                "an SCF kind converges through its own route (the rhf/ksdft convergence \
                 ladder, or the UHF/ROHF driver), which the correlated kinds do not take, \
                 so its reference would be refused by every correlated run; save the \
                 reference from the first correlated run instead",
            )
        } else if m.is_double_hybrid() {
            Some("a double hybrid converges its own Kohn-Sham reference")
        } else if m.keys.is_none() {
            Some("this kind runs its own reference SCF")
        } else {
            None
        };
        if let Some(why) = why {
            return Err(format!(
                "[scf] {key} is supported by the correlated kinds (rimp2, ccsd, drpa, gw, \
                 ...) only, not kind = \"{kind}\": {why}"
            ));
        }
        if keys.may_read() {
            for (set, name) in [
                (s.check_stability, "check_stability"),
                (s.stability_descent, "stability_descent"),
            ] {
                if set {
                    return Err(format!(
                        "[scf] {key} cannot be combined with {name}: the stability \
                         analysis is not stored with the reference, so a run that reads it \
                         would report it as not run"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn validate_cli_wired_keys(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        let mult = self.molecule.multiplicity;
        self.scf_jk_choice(task)?;

        if self.cosmo.is_some() && task != "energy" {
            return Err(format!(
                "[cosmo] is not supported with method.task = \"{task}\": COSMO has no \
                 analytic gradient, so this run would follow the vacuum-form gradient of a \
                 solvated energy. Use [pcm] (IEF-PCM, which has one; task = \"optimize\"), \
                 or task = \"energy\" with [cosmo]."
            ));
        }

        // A solvated reference under linear response needs the solvent's own
        // response term; it is built for IEF-PCM (`[pcm]`), not for COSMO.
        // Fixed charges (`[external_potential]`, `[qmmm]`) need none.
        let td = methods::entry(kind).is_tddft();
        if self.cosmo.is_some() && td {
            return Err(format!(
                "[cosmo] is not supported with method.kind = \"{kind}\": the roots would come \
                 from a solvated reference with no solvent response term in the linear-response \
                 matrices. Use [pcm] (IEF-PCM, with its response term); fixed charges in \
                 [external_potential] or [qmmm] are supported too."
            ));
        }
        if self.pcm.as_ref().is_some_and(|p| p.eps_optical.is_some()) && !td {
            return Err(format!(
                "[pcm] eps_optical is the optical dielectric of the TDDFT response and is read \
                 by kind = \"tda\" / \"tddft\" only; kind = \"{kind}\" would ignore it. Remove it."
            ));
        }
        if self.tddft.pcm_solvation.is_some() && !(td && self.pcm.is_some()) {
            return Err(
                "[tddft] pcm_solvation needs [pcm] and kind = \"tda\" or \"tddft\"".to_string(),
            );
        }
        if td {
            if let Some(p) = &self.pcm {
                self.tddft_pcm(p.to_pcm_config()?)?;
            }
        }

        self.validate_pcm(kind, task)?;

        self.validate_relativistic()?;
        self.validate_polarizable_embedding()?;
        crate::cdft::validate(self)?;
        self.scf.validate_accelerators(kind, mult)?;
        self.validate_symmetry_keys()?;

        self.validate_stability_descent(kind, task)?;
        self.validate_stability_limits()?;
        self.validate_reference_io()?;

        if self.mp2.sets_oo_keys() {
            if kind != "oo-rimp2" {
                return Err(format!(
                    "[mp2] oo_max_iter / oo_grad_conv / oo_level_shift / oo_diis_size are \
                     read by method.kind = \"oo-rimp2\" only; kind = \"{kind}\" would \
                     silently ignore them"
                ));
            }
            self.mp2.validate_oo_keys()?;
        }

        if kind == "rs-mp2-rpa" {
            self.local_model()?;
            key_table::check_section(self, "rpa")?;
        }
        self.mp2.validate_rs_scan_keys(kind)?;
        self.mp2.validate_rs_rings(kind)?;
        self.mp2.validate_lr_aux(kind)?;
        self.validate_local_response_rpa(kind)?;

        if let Some(w) = self.mp2.terf_omega {
            if kind != "rs-mp2-rpa" || self.mp2.attenuator.as_deref() != Some("terf") {
                return Err(format!(
                    "[mp2] terf_omega is read by method.kind = \"rs-mp2-rpa\" with \
                     attenuator = \"terf\" only (got kind = \"{kind}\", attenuator = {:?}); \
                     it would be silently ignored",
                    self.mp2.attenuator
                ));
            }
            if !(w.is_finite() && w > 0.0) {
                return Err(format!(
                    "[mp2] terf_omega must be finite and > 0 (Å⁻¹), got {w}"
                ));
            }
        }

        if kind == "att-rimp2" {
            self.mp2.att_rimp2_op()?;
        } else if self.mp2.att_operator.is_some()
            || self.mp2.att_r0.is_some()
            || self.mp2.att_omega.is_some()
        {
            let hint = if kind == "rs-mp2-rpa" {
                " (rs-mp2-rpa's range split is attenuator = \"erf\" | \"terf\" with r0)"
            } else {
                ""
            };
            return Err(format!(
                "[mp2] att_operator / att_r0 / att_omega are read by method.kind = \"att-rimp2\" only; \
                 kind = \"{kind}\" would silently ignore them{hint}"
            ));
        }

        self.validate_local()?;
        self.validate_ri(kind, mult)?;
        crate::f12::validate(self, kind, mult)?;
        self.validate_cc_section(kind, mult)?;
        self.validate_eom_section(kind)?;
        self.validate_adc2_section(kind)?;

        if self.mp2.reference.is_some() {
            self.mp2.parse_reference()?;
            if kind != "rimp2" || self.method.task != "energy" {
                return Err(format!(
                    "[mp2] reference is read by method.kind = \"rimp2\" with task = \"energy\" \
                     only; kind = \"{kind}\" with task = \"{}\" runs its open shells on a UHF \
                     reference and would silently ignore it",
                    self.method.task
                ));
            }
            if mult <= 1 {
                return Err(
                    "[mp2] reference applies to an open-shell molecule (multiplicity > 1); a \
                     closed-shell rimp2 runs on an RHF reference, so the key would be silently \
                     ignored"
                        .to_string(),
                );
            }
        }

        if self.gw.reference.is_some() {
            self.gw.parse_reference()?;
            if kind != "gw" {
                return Err(format!(
                    "[gw] reference is read by method.kind = \"gw\" only; kind = \"{kind}\" \
                     would silently ignore it"
                ));
            }
            if mult <= 1 {
                return Err(
                    "[gw] reference applies to an open-shell molecule (multiplicity > \
                            1); a closed-shell gw runs on an RHF/RKS reference, so the key \
                            would be silently ignored"
                        .to_string(),
                );
            }
        }
        Ok(())
    }
}

impl Config {
    /// The local model of this run: `Ok(None)` when the method is computed
    /// exactly (no `[local]`, or `scheme = "none"`), else the resolved
    /// amplitude-threshold model. Value rules only; the kind rules are
    /// [`Config::validate_local`]'s.
    pub fn local_model(&self) -> Result<Option<LocalModel>, String> {
        match &self.local {
            None => Ok(None),
            Some(l) => l.model(),
        }
    }

    /// The kind/task rules of `[qmmm] polarizabilities_angstrom3` / `thole_a`.
    ///
    /// The induced dipoles enter the SCF energy and the SCF Fock matrix only.
    /// Nothing else differentiates or consumes them: the CLI's geometry and
    /// frequency tasks use the plain gradient, and a correlated method treats
    /// the polarized SCF as an ordinary reference. Each of those would report
    /// a number that silently omits the polarization, so they are refused.
    /// ROHF/ROKS runs the shared SCF code but has no polarizable test.
    pub fn validate_polarizable_embedding(&self) -> Result<(), String> {
        let Some(q) = self.qmmm.as_ref() else {
            return Ok(());
        };
        if q.polarizabilities_angstrom3.is_empty() {
            return match (q.thole_a, &q.polarization_exclusions) {
                (Some(_), _) => Err("[qmmm] thole_a needs polarizabilities_angstrom3: with no \
                                     polarizable site it would be silently ignored"
                    .to_string()),
                (_, Some(_)) => Err("[qmmm] polarization_exclusions needs \
                                     polarizabilities_angstrom3: with no polarizable site it \
                                     would be silently ignored"
                    .to_string()),
                _ => Ok(()),
            };
        }
        if let Some(e) = &q.polarization_exclusions {
            ferric_scf::qmmm::PolarizationExclusions::parse_config_str(e)
                .map_err(|err| format!("[qmmm] {err}"))?;
        }
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if task != "energy" {
            return Err(format!(
                "[qmmm] polarizabilities_angstrom3 is supported for method.task = \"energy\" \
                 only (got \"{task}\"): the CLI's optimizers and frequency runs use the \
                 non-polarizable gradient, so they would follow a different surface than the \
                 polarized energy. Python run_qmmm carries the polarizable gradient."
            ));
        }
        if !methods::entry(kind).is_rhf_or_uhf_solver() {
            return Err(format!(
                "[qmmm] polarizabilities_angstrom3 is wired for method.kind = \"rhf\", \
                 \"uhf\" and \"ksdft\" (with [dft] functional for KS) only; kind = \"{kind}\" \
                 would not carry the induced-dipole terms through its method."
            ));
        }
        if self.cosmo.is_some() || self.pcm.is_some() {
            return Err(
                "[qmmm] polarizabilities_angstrom3 with [cosmo] or [pcm] is not supported: the \
                 combination of a polarizable embedding and an implicit solvent has not been \
                 validated"
                    .to_string(),
            );
        }
        if self.scf.relativistic.is_some() {
            return Err(
                "[qmmm] polarizabilities_angstrom3 with [scf] relativistic is not supported: \
                 the polarizable embedding has been validated on the nonrelativistic core \
                 Hamiltonian only"
                    .to_string(),
            );
        }
        if let Some(a) = q.thole_a {
            if !(a.is_finite() && a >= 0.0) {
                return Err(format!(
                    "[qmmm] thole_a must be finite and >= 0 (0.0 disables damping), got {a}"
                ));
            }
        }
        Ok(())
    }

    /// The fit selected by `[ri]` (`Coulomb` when the section is absent).
    pub fn ri_fit(&self) -> Result<ferric_mo::omega_ri::RiFit, String> {
        match &self.ri {
            None => Ok(ferric_mo::omega_ri::RiFit::Coulomb),
            Some(r) => r.fit(),
        }
    }

    /// Whether `laplace-mp2` / `laplace-sos-mp2` take the omega-RI-CDD route:
    /// a non-Coulomb `[ri]` fit or any `[mp2] cdd_*` key selects it (an
    /// `[ri]` section that names the Coulomb fit leaves the plain path).
    pub fn uses_cdd_route(&self) -> bool {
        self.ri_fit().map(|f| !f.is_coulomb()).unwrap_or(false)
            || self.mp2.cdd_tol.is_some()
            || self.mp2.cdd_schwarz_thresh.is_some()
            || self.mp2.cdd_pair_thresh.is_some()
    }

    /// The rules of `[ri]` and `[mp2] cdd_*`. Each refusal is a key a run
    /// would otherwise silently ignore, or a combination no code path
    /// implements: `[ri]` on a kind without a fit choice; and, for the erfc fit,
    /// `task != "energy"` (no omega-RI gradient), a local `[local]` scheme,
    /// open-shell `rimp2` /
    /// `laplace-*` (closed-shell drivers only), or on `pdep-rpa` with an NPZ
    /// / eigenpotential export (the property paths build their own Coulomb
    /// fit); `cdd_*` on any kind but `laplace-mp2` / `laplace-sos-mp2`; the
    /// exchange screens on `laplace-sos-mp2`; and `sos_formulation` /
    /// `domain_cutoff_bohr` on the CDD route.
    pub fn validate_ri(&self, kind: &str, mult: usize) -> Result<(), String> {
        let lap = matches!(kind, "laplace-mp2" | "laplace-sos-mp2");
        let cdd_keys: Vec<&str> = [
            ("cdd_tol", self.mp2.cdd_tol),
            ("cdd_schwarz_thresh", self.mp2.cdd_schwarz_thresh),
            ("cdd_pair_thresh", self.mp2.cdd_pair_thresh),
        ]
        .into_iter()
        .filter_map(|(k, v)| v.map(|_| k))
        .collect();
        if !cdd_keys.is_empty() && !lap {
            return Err(format!(
                "[mp2] {} {} read by method.kind = \"laplace-mp2\" / \"laplace-sos-mp2\" \
                 only; kind = \"{kind}\" would silently ignore it",
                cdd_keys.join(", "),
                if cdd_keys.len() == 1 { "is" } else { "are" }
            ));
        }
        for (k, v) in [
            ("cdd_tol", self.mp2.cdd_tol),
            ("cdd_schwarz_thresh", self.mp2.cdd_schwarz_thresh),
            ("cdd_pair_thresh", self.mp2.cdd_pair_thresh),
        ] {
            if let Some(x) = v {
                if !(x.is_finite() && x >= 0.0) {
                    return Err(format!("[mp2] {k} must be finite and >= 0 (got {x})"));
                }
            }
        }
        if kind == "laplace-sos-mp2"
            && (self.mp2.cdd_schwarz_thresh.is_some() || self.mp2.cdd_pair_thresh.is_some())
        {
            return Err(
                "[mp2] cdd_schwarz_thresh / cdd_pair_thresh screen the exchange term, which \
                 SOS-MP2 does not have; remove them for laplace-sos-mp2"
                    .to_string(),
            );
        }
        if lap && self.uses_cdd_route() {
            if self.mp2.sos_formulation.is_some() || self.mp2.domain_cutoff_bohr.is_some() {
                return Err(
                    "[mp2] sos_formulation / domain_cutoff_bohr select the plain Laplace \
                     SOS-MP2 algebra; the omega-RI-CDD route ([ri] or [mp2] cdd_*) has its \
                     own. Remove one or the other."
                        .to_string(),
                );
            }
            if mult != 1 {
                return Err(format!(
                    "the omega-RI-CDD route of {kind} is closed-shell only (multiplicity = {mult})"
                ));
            }
        }
        let Some(ri) = &self.ri else {
            return Ok(());
        };
        if !methods::entry(kind).ri {
            return Err(format!(
                "[ri] applies to method.kind = {} only; kind = \"{kind}\" would silently \
                 ignore it. Remove [ri].",
                methods::quoted(|m| m.ri)
            ));
        }
        if ri.fit()?.is_coulomb() {
            // The Coulomb fit is what every path computes without [ri].
            return Ok(());
        }
        if self.method.task != "energy" {
            return Err(format!(
                "[ri] is energy-only: there is no omega-RI gradient (task = \"{}\")",
                self.method.task
            ));
        }
        if matches!(self.local_model(), Ok(Some(_))) {
            return Err(
                "[ri] metric = \"erfc\" and a local [local] scheme cannot be combined: the local correlation paths build \
                 their own Coulomb-metric fits"
                    .to_string(),
            );
        }
        if kind == "rimp2" && mult != 1 {
            return Err(format!(
                "[ri] on rimp2 is closed-shell only (multiplicity = {mult}); the open-shell \
                 RI-MP2 has no omega-RI fit"
            ));
        }
        if kind == "pdep-rpa"
            && (self.rpa.export_npz.is_some() || self.rpa.export_eigpot_prefix.is_some())
        {
            return Err(
                "[ri] on pdep-rpa is energy-only: the NPZ / eigenpotential property exports \
                 build their own Coulomb-metric fit. Remove [rpa] export_npz / \
                 export_eigpot_prefix or [ri]."
                    .to_string(),
            );
        }
        Ok(())
    }

    /// The `[mp2]` LinLCCD keys are read by `kind = "linlccd"` only, and its
    /// exact-integral route has no `[local]` form. Returns whether this run
    /// is the exact-integral LinLCCD.
    fn linlccd_key_scope(&self, kind: &str, local: bool) -> Result<bool, String> {
        for (key, set) in [
            ("linlccd_variant", self.mp2.linlccd_variant.is_some()),
            ("linlccd_integrals", self.mp2.linlccd_integrals.is_some()),
        ] {
            if set && kind != "linlccd" {
                return Err(format!(
                    "[mp2] {key} is read by method.kind = \"linlccd\" only; kind = \
                     \"{kind}\" would silently ignore it"
                ));
            }
        }
        let exact = kind == "linlccd"
            && self.mp2.linlccd_integrals()? == ferric_cc::linlccd::LinLccdIntegrals::Exact;
        if exact && local {
            return Err(
                "[mp2] linlccd_integrals = \"exact\" is the canonical exact-integral \
                 LinLCCD; [local] runs its own localized RI solver. Remove one of them."
                    .to_string(),
            );
        }
        if kind == "linlccd" && self.molecule.multiplicity > 1 {
            // The open-shell route is `ferric_cc::linlccd_u`: RI integrals, and
            // the variants with an independent (PySCF + numpy) reference test.
            if exact {
                return Err(
                    "[mp2] linlccd_integrals = \"exact\" is closed-shell only (the open-shell \
                     LinLCCD, ferric_cc::linlccd_u, runs on RI integrals); the molecule has \
                     multiplicity > 1"
                        .to_string(),
                );
            }
            ferric_cc::linlccd_u::check_exposed_variant(self.mp2.linlccd_variant()?).map_err(
                |e| format!("[mp2] linlccd_variant: {e} (the molecule has multiplicity > 1)"),
            )?;
        }
        Ok(exact)
    }

    /// The kind/task rules of `[local]` and of the `[mp2]` keys a correlated
    /// kind with a local variant does not read. Every refusal is a key the run
    /// would otherwise silently ignore, or a combination no code path
    /// implements:
    ///
    /// * `[local]` on a kind without a local approximation;
    /// * `eps_sweep` on anything but `drpa`, `integral_direct` on anything but
    ///   `rimp2`;
    /// * a local run with `task != "energy"` (no local gradient exists) or an
    ///   open-shell molecule (every local path localizes one restricted
    ///   occupied space);
    /// * `[mp2] linlccd_variant` or `linlccd_integrals` on any kind but
    ///   `linlccd`, and `linlccd_integrals = "exact"` with `[local]`;
    /// * an `[mp2]` key the local method or the exact LinLCCD does not read
    ///   (`crate::key_table`; other runs are checked by
    ///   [`Config::validate_task_compat`]).
    pub fn validate_local(&self) -> Result<(), String> {
        let kind = self.method.kind.as_str();
        let task = self.method.task.as_str();
        if self.local.is_some() && !methods::entry(kind).local {
            return Err(format!(
                "[local] applies to method.kind = {} only; kind = \"{kind}\" has no local \
                 approximation, so the section would be silently ignored. Remove [local].",
                methods::quoted(|m| m.local)
            ));
        }
        let model = self.local_model()?;
        let exact_linlccd = self.linlccd_key_scope(kind, model.is_some())?;
        if model.is_some() || exact_linlccd {
            key_table::check_section(self, "mp2")?;
        }
        let Some(model) = model else {
            return Ok(());
        };
        if kind == "rs-mp2-rpa" {
            self.validate_local_rs_mp2_rpa(&model)?;
        } else if self.local.as_ref().is_some_and(|l| l.subtraction.is_some()) {
            return Err(format!(
                "[local] subtraction chooses the long-range subtraction of method.kind = \
                 \"rs-mp2-rpa\"; kind = \"{kind}\" has none and would silently ignore it"
            ));
        }
        if model.is_sweep && kind != "drpa" {
            return Err(format!(
                "[local] eps_sweep is supported for method.kind = \"drpa\" only (got \
                 \"{kind}\"); use a single eps"
            ));
        }
        self.validate_local_direct(kind, &model)?;
        if task != "energy" {
            return Err(format!(
                "[local] scheme = \"amplitude-threshold\" supports task = \"energy\" only (got \
                 \"{task}\"): no local correlation method has a nuclear gradient. Remove \
                 [local] to run the exact method's {task}."
            ));
        }
        if self.molecule.multiplicity > 1 {
            return Err(format!(
                "[local] scheme = \"amplitude-threshold\" is closed-shell only (it localizes a \
                 single restricted occupied space), but the molecule has multiplicity = {}. \
                 Remove [local] to run the exact method.",
                self.molecule.multiplicity
            ));
        }
        Ok(())
    }
}
