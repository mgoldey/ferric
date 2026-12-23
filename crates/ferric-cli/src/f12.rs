//! `[f12]`: the explicitly correlated MP2-F12 correction to `method.kind = "rimp2"`
//! (`ferric_mp2::f12_mp2`). Absent section = the plain RI-MP2 run, unchanged.

use crate::config::Config;
use crate::error::CliError;
use ferric_core::basis::{self, BasisSet};
use ferric_core::certificate::Certificate;
use ferric_core::mol::Molecule;
use ferric_mp2::f12_mp2::{
    certificate_grade, default_gamma, mp2_f12_correction, F12Config, F12Result, Geminal,
};
use ferric_scf::options::AuxBasis;
use ferric_scf::result::ScfResult;
use serde::Deserialize;

/// `[f12]`: the MP2-F12 correction settings.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct F12Cfg {
    /// The complementary (RI) auxiliary basis the CABS is built from: a bundled
    /// name, e.g. `cc-pvdz-f12-optri`. Required, no default.
    pub cabs: String,
    /// Slater exponent γ (Bohr⁻¹) of the geminal `-exp(-γ r12)/γ`. Default: the
    /// published value of the orbital basis (0.9, 1.0, 1.1 for cc-pVDZ/TZ/QZ-F12);
    /// any other basis needs it written.
    pub gamma: Option<f64>,
    /// The correlation factor: `"slater"` (default, the exact Slater geminal) or `"stg-6g"`
    /// (Tew and Klopper's six-Gaussian fit of it, the geminal of Psi4 and MPQC; exact
    /// four-index integrals only, so not with `df_aux`).
    pub geminal: Option<String>,
    /// Density-fit the geminal integrals with this bundled auxiliary basis (robust
    /// fit, Coulomb-metric densities; see the book section). Absent: the exact
    /// four-index integrals.
    pub df_aux: Option<String>,
}

impl F12Cfg {
    /// γ for `basis_name`: the key, else the published value.
    pub fn resolve_gamma(&self, basis_name: &str) -> Result<f64, String> {
        let g = match self.gamma {
            Some(g) => g,
            None => default_gamma(basis_name).ok_or_else(|| {
                format!(
                    "[f12] gamma is required for basis \"{basis_name}\": the published exponents \
                     exist for cc-pvdz-f12 (0.9), cc-pvtz-f12 (1.0) and cc-pvqz-f12 (1.1) only"
                )
            })?,
        };
        if !(g.is_finite() && g > 0.0) {
            return Err(format!("[f12] gamma must be finite and > 0 (got {g})"));
        }
        Ok(g)
    }
}

/// The checks that need the whole config (`[f12]` is a feature of `rimp2`).
pub fn validate(cfg: &Config, kind: &str, mult: usize) -> Result<(), String> {
    let Some(f) = cfg.f12.as_ref() else {
        return Ok(());
    };
    if kind != "rimp2" {
        return Err(format!(
            "[f12] applies to method.kind = \"rimp2\" only; kind = \"{kind}\" would silently \
             ignore it. Remove [f12]."
        ));
    }
    if cfg.method.task != "energy" {
        return Err(format!(
            "[f12] is energy-only: there is no MP2-F12 gradient (task = \"{}\")",
            cfg.method.task
        ));
    }
    if mult != 1 {
        return Err(format!(
            "[f12] is closed-shell only (multiplicity = {mult}): the MP2-F12 intermediates are \
             spin-adapted for an RHF reference"
        ));
    }
    if cfg.local.is_some() {
        return Err(
            "[f12] and [local] cannot be combined: the correction is formed for the \
                    canonical pair energies"
                .into(),
        );
    }
    if cfg.ri.is_some() {
        return Err(
            "[f12] and [ri] cannot be combined (the F12 intermediates use the Coulomb \
                    metric)"
                .into(),
        );
    }
    if let Some(jk) = cfg.scf.jk.as_deref() {
        if !jk.eq_ignore_ascii_case("exact") {
            return Err(format!(
                "[f12] needs the four-centre reference ([scf] jk = \"exact\", the default with \
                 [f12]): the Fock matrix the F12 intermediates use over the CABS is exact, and \
                 the orbitals must be its eigenfunctions (got jk = \"{jk}\")"
            ));
        }
    }
    // The reference must be the plain exact-four-centre RHF: a fitted J/K (explicit
    // df_j_aux / df_k_aux, which bypass `jk`) or a seminumerical exchange (k_builder = "cosx")
    // makes the orbitals eigenfunctions of a different Fock operator than the exact one the
    // F12 intermediates form over the CABS.
    // The opt-out spellings ("exact", "none", "off", ...) resolve to `AuxBasis::Off`.
    let (j_aux, k_aux) = cfg.scf.df_aux_resolved()?;
    let fitted = |a: &Option<AuxBasis>| matches!(a, Some(AuxBasis::Fit(_)));
    if fitted(&j_aux) || fitted(&k_aux) {
        return Err(
            "[f12] needs the four-centre reference: [scf] df_j_aux / df_k_aux fit J/K, \
                    so the orbitals are not eigenfunctions of the exact Fock matrix the F12 \
                    intermediates use. Remove them (or spell them \"exact\")"
                .into(),
        );
    }
    if cfg
        .scf
        .k_builder
        .as_deref()
        .is_some_and(|k| k.eq_ignore_ascii_case("cosx"))
    {
        return Err(
            "[f12] needs the four-centre reference: [scf] k_builder = \"cosx\" is a \
                    seminumerical exchange. Remove it"
                .into(),
        );
    }
    if let Some(r) = cfg.scf.relativistic.as_deref() {
        return Err(format!(
            "[f12] is nonrelativistic: the F12 Fock matrix is built from the nonrelativistic core \
             Hamiltonian, so [scf] relativistic = \"{r}\" would mix two Hamiltonians. Remove one"
        ));
    }
    if let Some(k) = cfg.mp2.kappa {
        return Err(format!(
            "[f12] and [mp2] kappa = {k} cannot be combined: the F12 correction is added to the \
             unregularized MP2 energy, so the printed total would not be kappa-MP2-F12"
        ));
    }
    if !cfg.external_potential.point_charges.is_empty()
        || cfg.external_potential.field.is_some()
        || cfg.qmmm.is_some()
        || cfg.cosmo.is_some()
        || cfg.pcm.is_some()
    {
        return Err(
            "[f12] cannot be combined with [external_potential], [qmmm], [cosmo] or \
                    [pcm]: the F12 intermediates form their Fock matrix from the bare molecule, \
                    which would silently drop the embedding or solvent"
                .into(),
        );
    }
    let geminal = f
        .geminal
        .as_deref()
        .map(Geminal::parse)
        .transpose()?
        .unwrap_or_default();
    if geminal == Geminal::Stg6g && f.df_aux.is_some() {
        return Err(
            "[f12] geminal = \"stg-6g\" has exact four-index integrals only; remove \
                    df_aux"
                .into(),
        );
    }
    if f.df_aux.as_deref().is_some_and(|a| a.trim().is_empty()) {
        return Err("[f12] df_aux must name an auxiliary basis".into());
    }
    if f.cabs.trim().is_empty() {
        return Err("[f12] cabs must name an auxiliary basis".into());
    }
    Ok(())
}

/// What an `[f12]` run produced.
pub struct F12Outcome {
    /// The correction and its basis bookkeeping.
    pub result: F12Result,
    /// The CABS auxiliary basis name.
    pub cabs: String,
    /// The fitting basis of the geminal integrals, `None` for the exact ones.
    pub df_aux: Option<String>,
    /// The correlation factor used.
    pub geminal: Geminal,
}

impl F12Outcome {
    /// Print the `[f12]` block of a run whose RI-MP2 correlation and total
    /// energies are `mp2_corr` and `mp2_total`.
    pub fn print(&self, mp2_corr: f64, mp2_total: f64) {
        let r = &self.result;
        println!(
            "MP2-F12 correction (3C, SP fixed amplitudes, {} geminal) with CABS {}",
            match self.geminal {
                Geminal::Slater => "exact Slater",
                Geminal::Stg6g => "STG-6G fitted",
            },
            self.cabs
        );
        println!("  gamma      = {} Bohr^-1", r.gamma);
        println!(
            "  geminal integrals = {}",
            match &self.df_aux {
                Some(a) => format!("density-fitted, robust fit with {a}"),
                None => "exact four-index".to_string(),
            }
        );
        println!("  CABS size  = {} functions (RIBS {})", r.ncabs, r.nri);
        println!("  F12 pair functional = {:.10} Hartree", r.e_f12);
        println!("  conventional coupling = {:.10} Hartree", r.e_coupling);
        println!(
            "  second-order coupling = {:.10} Hartree (-C D^-1 C, included above)",
            r.e_coupling_second
        );
        println!("  F12 corr   = {:.10} Hartree (doubles)", r.doubles());
        println!("  CABS singles = {:.10} Hartree", r.e_singles);
        println!("  MP2-F12 corr = {:.10} Hartree", mp2_corr + r.total());
        println!(
            "  Total (RI-MP2-F12) = {:.10} Hartree",
            mp2_total + r.total()
        );
    }

    /// The `f12` object of the run log's `components`.
    pub fn to_json(&self) -> serde_json::Value {
        let r = &self.result;
        serde_json::json!({
            "e_f12": r.e_f12,
            "e_coupling": r.e_coupling,
            "e_coupling_second": r.e_coupling_second,
            "e_doubles": r.doubles(),
            "e_singles": r.e_singles,
            "gamma": r.gamma,
            "cabs": self.cabs,
            "df_aux": self.df_aux,
            "ncabs": r.ncabs,
            "nri": r.nri,
            "geminal": self.geminal.as_str(),
            "ansatz": "3C, SP fixed amplitudes",
        })
    }
}

/// `cert` with the correction of `outcome` recorded and the grade capped to
/// what the F12 configuration has evidence for; unchanged without `[f12]`.
pub fn certify(cert: Certificate, outcome: Option<&F12Outcome>) -> Certificate {
    let Some(o) = outcome else {
        return cert;
    };
    let (grade, why) = certificate_grade(o.geminal, o.df_aux.is_some());
    cert.with_approximation(
        "f12",
        format!(
            "MP2-F12 3C, SP fixed amplitudes, {} geminal, gamma {}, CABS {}, geminal integrals {}",
            o.geminal.as_str(),
            o.result.gamma,
            o.cabs,
            o.df_aux
                .as_deref()
                .map_or("exact".to_string(), |a| format!("robust DF {a}"))
        ),
    )
    .cap_grade(grade, why)
}

/// [`run`] when the config has an `[f12]` section, else `None`.
pub fn run_if_requested(
    cfg: &Config,
    mol: &Molecule,
    obs: &BasisSet,
    result: &ScfResult,
    frozen_core: usize,
) -> Result<Option<F12Outcome>, CliError> {
    if cfg.f12.is_none() {
        return Ok(None);
    }
    run(cfg, mol, obs, result, frozen_core).map(Some)
}

/// The CABS auxiliary set and the library settings an `[f12]` section asks for.
fn correction_config(
    cfg: &Config,
    f: &F12Cfg,
    obs: &BasisSet,
    frozen_core: usize,
) -> Result<(BasisSet, F12Config), CliError> {
    let gamma = f.resolve_gamma(&obs.name).map_err(CliError::msg)?;
    let cabs = basis::bundled(&f.cabs).map_err(CliError::msg)?;
    let fcfg = F12Config {
        gamma,
        frozen_core,
        precision: 1e-14,
        geminal: f
            .geminal
            .as_deref()
            .map(Geminal::parse)
            .transpose()
            .map_err(CliError::msg)?
            .unwrap_or_default(),
        fit_aux: f
            .df_aux
            .as_deref()
            .map(basis::bundled)
            .transpose()
            .map_err(CliError::msg)?,
        memory_budget_bytes: cfg.memory.budget_bytes(),
    };
    Ok((cabs, fcfg))
}

/// Refuse, before the SCF, an `[f12]` run whose dense arrays exceed the memory
/// budget (the check the correction repeats after the SCF).
pub fn preflight(cfg: &Config, mol: &Molecule, obs: &BasisSet) -> Result<(), CliError> {
    let Some(f) = cfg.f12.as_ref() else {
        return Ok(());
    };
    let (cabs, fcfg) = correction_config(cfg, f, obs, cfg.mp2.frozen_core.resolve(mol))?;
    ferric_mp2::f12_memory::mp2_f12_preflight(mol, obs, &cabs, &fcfg).map_err(|e| {
        CliError::verbatim(format!(
            "error: [f12]: the MP2-F12 tensors do not fit the memory budget; refused before \
             the SCF.\n{e}\nhint: a smaller [basis] or [f12] cabs set, or a larger [memory] \
             budget_gb. [f12] df_aux and frozen core save time, not peak memory."
        ))
    })
}

/// Run the correction for the converged RHF `result`.
pub fn run(
    cfg: &Config,
    mol: &Molecule,
    obs: &BasisSet,
    result: &ScfResult,
    frozen_core: usize,
) -> Result<F12Outcome, CliError> {
    let f = cfg
        .f12
        .as_ref()
        .ok_or_else(|| CliError::msg("internal: [f12] run without an [f12] section"))?;
    if !obs.ecps.is_empty() {
        return Err(CliError::msg(
            "[f12] does not support effective core potentials (the CABS projector assumes \
             all-electron orbitals)",
        ));
    }
    let (cabs, fcfg) = correction_config(cfg, f, obs, frozen_core)?;
    let nocc = (mol.nelec() / 2) as usize;
    let fcfg_geminal = fcfg.geminal;
    let r = mp2_f12_correction(mol, obs, &cabs, result.mos_r(), result.eps_r(), nocc, &fcfg)?;
    Ok(F12Outcome {
        result: r,
        cabs: f.cabs.clone(),
        df_aux: f.df_aux.clone(),
        geminal: fcfg_geminal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(extra: &str, kind: &str, mult: usize) -> Config {
        let text = format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\nmultiplicity = {mult}\n\
             [basis]\nname = \"cc-pvdz-f12\"\n[method]\nkind = \"{kind}\"\n{extra}"
        );
        toml::from_str::<Config>(&text).unwrap()
    }

    #[test]
    fn section_is_optional_and_gamma_has_published_defaults() {
        let c = cfg("", "rimp2", 1);
        assert!(c.f12.is_none());
        assert!(validate(&c, "rimp2", 1).is_ok());
        let c = cfg("[f12]\ncabs = \"cc-pvdz-f12-optri\"\n", "rimp2", 1);
        let f = c.f12.as_ref().unwrap();
        assert!(validate(&c, "rimp2", 1).is_ok());
        assert_eq!(f.resolve_gamma("cc-pvdz-f12").unwrap(), 0.9);
        assert_eq!(f.resolve_gamma("CC-PVTZ-F12").unwrap(), 1.0);
        assert_eq!(f.resolve_gamma("cc-pvqz-f12").unwrap(), 1.1);
        assert!(f
            .resolve_gamma("cc-pvdz")
            .unwrap_err()
            .contains("gamma is required"));
    }

    #[test]
    fn explicit_gamma_is_validated() {
        let c = cfg("[f12]\ncabs = \"x\"\ngamma = 1.3\n", "rimp2", 1);
        assert_eq!(c.f12.unwrap().resolve_gamma("cc-pvdz").unwrap(), 1.3);
        for bad in ["0.0", "-1.0"] {
            let c = cfg(&format!("[f12]\ncabs = \"x\"\ngamma = {bad}\n"), "rimp2", 1);
            assert!(c.f12.unwrap().resolve_gamma("cc-pvdz-f12").is_err());
        }
    }

    #[test]
    fn unknown_keys_and_missing_cabs_are_errors() {
        let text = "[molecule]\nxyz = \"a\"\n[basis]\nname = \"cc-pvdz-f12\"\n[method]\nkind = \"rimp2\"\n[f12]\ncabs = \"x\"\nansatz = \"3c\"\n";
        assert!(toml::from_str::<Config>(text).is_err());
        let text = "[molecule]\nxyz = \"a\"\n[basis]\nname = \"cc-pvdz-f12\"\n[method]\nkind = \"rimp2\"\n[f12]\ngamma = 1.0\n";
        assert!(toml::from_str::<Config>(text).is_err());
    }

    #[test]
    fn refusals_name_the_reason() {
        let ok = "[f12]\ncabs = \"cc-pvdz-f12-optri\"\n";
        let c = cfg(ok, "ccsd", 1);
        assert!(validate(&c, "ccsd", 1).unwrap_err().contains("rimp2"));
        let c = cfg(ok, "rimp2", 2);
        assert!(validate(&c, "rimp2", 2)
            .unwrap_err()
            .contains("closed-shell"));
        let c = cfg(
            &format!("{ok}[method2]\n").replace("[method2]\n", ""),
            "rimp2",
            1,
        );
        let mut c = c;
        c.method.task = "optimize".into();
        assert!(validate(&c, "rimp2", 1)
            .unwrap_err()
            .contains("energy-only"));
        let c = cfg(&format!("[scf]\njk = \"rijk\"\n{ok}"), "rimp2", 1);
        assert!(validate(&c, "rimp2", 1)
            .unwrap_err()
            .contains("four-centre"));
        let c = cfg(&format!("[scf]\njk = \"exact\"\n{ok}"), "rimp2", 1);
        assert!(validate(&c, "rimp2", 1).is_ok());
        let c = cfg(
            &format!("[local]\nscheme = \"amplitude-threshold\"\neps = 1e-4\n{ok}"),
            "rimp2",
            1,
        );
        assert!(validate(&c, "rimp2", 1).unwrap_err().contains("[local]"));
        // The exact opt-out spellings select the four-centre reference and are accepted.
        for spelling in ["exact", "none", "off", "conventional"] {
            let c = cfg(
                &format!("[scf]\ndf_j_aux = \"{spelling}\"\ndf_k_aux = \"{spelling}\"\n{ok}"),
                "rimp2",
                1,
            );
            assert!(validate(&c, "rimp2", 1).is_ok(), "{spelling}");
        }
        // A reference that is not the exact four-centre RHF, or an embedding, is refused.
        for (toml, needle) in [
            ("[scf]\ndf_j_aux = \"def2-universal-jkfit\"\n", "df_j_aux"),
            ("[scf]\nk_builder = \"cosx\"\n", "cosx"),
            (
                "[scf]\ndf_k_aux = \"def2-universal-jkfit\"\n",
                "df_j_aux / df_k_aux",
            ),
            ("[mp2]\nkappa = 1.1\n", "kappa"),
            ("[scf]\nrelativistic = \"x2c1e\"\n", "nonrelativistic"),
            (
                "[[external_potential.point_charges]]\nq = 0.1\nx = 0.0\ny = 0.0\nz = 5.0\n",
                "external_potential",
            ),
        ] {
            let c = cfg(&format!("{toml}{ok}"), "rimp2", 1);
            let err = validate(&c, "rimp2", 1).unwrap_err();
            assert!(err.contains(needle), "{toml}: {err}");
        }
    }

    #[test]
    fn omitted_jk_is_exact_with_f12() {
        let c = cfg("[f12]\ncabs = \"cc-pvdz-f12-optri\"\n", "rimp2", 1);
        let j = c.omitted_scf_jk();
        assert!(j.why.contains("[f12]"), "{}", j.why);
        let plain = cfg("", "rimp2", 1).omitted_scf_jk();
        assert!(plain.why.contains("MP2-family"), "{}", plain.why);
    }
}
