//! The dispersion correction of an SCF energy, gradient or Hessian.

use crate::config::Config;
use crate::error::CliError;
use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;

/// A `[dft] dispersion` correction evaluated at one geometry.
///
/// Computed ONCE per single point and shared by the printout and the JSON run
/// log, so the two can never disagree and MBD's free-atom SCFs never run twice.
pub(crate) struct DispersionCorrection {
    /// Model label as printed and logged: `"D3(BJ)"` or `"MBD@rsSCS"`.
    pub(crate) model: &'static str,
    /// The functional whose published parameters were used.
    pub(crate) params: String,
    /// Dispersion energy (Hartree), ADDED to the SCF energy.
    pub(crate) energy: f64,
    /// MBD@rsSCS only.
    pub(crate) mbd: Option<MbdDetails>,
}

/// What an MBD@rsSCS correction was evaluated with.
pub(crate) struct MbdDetails {
    /// The range-separation β.
    pub(crate) beta: f64,
    /// The Hirshfeld volume ratios v_A / v_A^free the TS inputs were scaled by.
    volume_ratios: Vec<f64>,
    /// The functional of the free atoms behind the ratios.
    pub(crate) free_atoms: String,
}

impl DispersionCorrection {
    /// The MBD@rsSCS result `r` at `beta` for the damping of `functional`, on
    /// the free atoms of `cache`.
    fn mbd(
        functional: String,
        beta: f64,
        r: ferric_rpa::dispersion::mbd_scf::MbdScfResult,
        cache: &ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache,
    ) -> Self {
        Self {
            model: "MBD@rsSCS",
            params: functional,
            energy: r.energy,
            mbd: Some(MbdDetails {
                beta,
                volume_ratios: r.volume_ratios,
                free_atoms: cache.functional().to_string(),
            }),
        }
    }

    /// The dispersion lines of an SCF printout: the uncorrected KS energy, the
    /// correction, and the corrected total on the `energy` line.
    fn print(&self, scf_energy: f64) {
        println!("  E(KS-DFT)  = {scf_energy:.10} Hartree");
        match &self.mbd {
            None => {
                println!(
                    "  E(D3BJ)    = {:+.10} Hartree [params: {}]",
                    self.energy, self.params
                );
                println!(
                    "  energy     = {:.10} Hartree (KS-DFT + D3(BJ), two-body)",
                    scf_energy + self.energy
                );
            }
            Some(m) => {
                println!(
                    "  E(MBD@rsSCS) = {:+.10} Hartree [beta: {}, functional: {}, free atoms: {}]",
                    self.energy, m.beta, self.params, m.free_atoms
                );
                println!(
                    "  energy     = {:.10} Hartree (KS-DFT + MBD@rsSCS)",
                    scf_energy + self.energy
                );
            }
        }
    }

    /// The `"dispersion"` object of the JSON run log.
    pub(crate) fn to_json(&self) -> serde_json::Value {
        let mut v = serde_json::json!({
            "model": self.model,
            "params": self.params,
            "energy": self.energy,
        });
        if let Some(m) = &self.mbd {
            v["beta"] = m.beta.into();
            v["volume_ratios"] = m.volume_ratios.clone().into();
            v["free_atoms"] = m.free_atoms.clone().into();
        }
        v
    }
}

/// The parsed `[dft] dispersion` request, if the key is set. A parse error
/// (unknown spelling, or a functional with no published parameters) is an
/// error.
pub(crate) fn dispersion_request(
    cfg: &Config,
) -> Result<Option<crate::config::DispersionRequest>, CliError> {
    let Some(spec) = cfg.dft.dispersion.as_deref() else {
        return Ok(None);
    };
    Ok(Some(crate::config::DispersionRequest::parse_config_str(
        spec,
        cfg.dft.functional.as_deref(),
    )?))
}

/// The `[dft] dispersion` correction at `mol`, if one was asked for, given the
/// converged SCF's spin-summed AO density (MBD@rsSCS takes its per-atom
/// polarizabilities from Hirshfeld volumes of it; D3(BJ) ignores it).
///
/// A failure is an error rather than letting the caller print an uncorrected
/// energy under a heading that claims a correction was applied.
pub(crate) fn dispersion_correction(
    cfg: &Config,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    density_total: &ndarray::Array2<f64>,
) -> Result<Option<DispersionCorrection>, CliError> {
    let Some(req) = dispersion_request(cfg)? else {
        return Ok(None);
    };
    let evaluated = match req {
        crate::config::DispersionRequest::D3Bj { functional } => {
            ferric_d3::d3bj_params_for_functional(&functional)
                .and_then(|params| ferric_d3::d3bj_energy_for_molecule(mol, &params))
                .map(|e| DispersionCorrection {
                    model: "D3(BJ)",
                    params: functional,
                    energy: e,
                    mbd: None,
                })
        }
        crate::config::DispersionRequest::Mbd { functional } => {
            match ferric_rpa::dispersion::mbd_rsscs::MbdRsscsConfig::for_functional(&functional) {
                Err(e) => Err(e),
                // A free-atom reference failure is its own error
                // (`mbd_free_atom_cache`), not a `[dft] dispersion:` one.
                Ok(mcfg) => {
                    let cache = mbd_free_atom_cache(ctx, mol, bs, op, rhf_config)?;
                    ferric_rpa::dispersion::mbd_scf::mbd_rsscs_for_density(
                        &cache,
                        mol,
                        bs,
                        density_total,
                        &mcfg,
                        false,
                    )
                    .map(|r| DispersionCorrection::mbd(functional, mcfg.beta, r, &cache))
                }
            }
        }
    };
    evaluated
        .map(Some)
        .map_err(|e| CliError::msg(format!("[dft] dispersion: {e}")))
}

/// A `[dft] dispersion` model resolved ONCE for a task that needs its energy
/// AND gradient at many geometries (`optimize`, `frequencies`).
///
/// The energy and the gradient come from the SAME resolved parameters, which
/// is the property that makes optimizing on (or differentiating) this surface
/// meaningful -- a mismatched pair describes no surface at all.
pub(crate) enum DispersionGradientModel {
    /// D3(BJ) with `functional`'s damping parameters (geometry only).
    D3Bj {
        functional: String,
        params: ferric_d3::D3Params,
    },
    /// MBD@rsSCS: the free-atom references are per element, so they are built
    /// once here, not at every geometry.
    Mbd {
        functional: String,
        cache: ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache,
        mcfg: ferric_rpa::dispersion::mbd_rsscs::MbdRsscsConfig,
    },
}

impl DispersionGradientModel {
    /// The correction and its exact analytic nuclear gradient (natoms, 3) at
    /// `mol`, given the SCF converged there. For MBD@rsSCS the gradient
    /// includes the orbital relaxation of the Hirshfeld volumes (Z-vector).
    pub(crate) fn evaluate(
        &self,
        ctx: &ParallelContext,
        mol: &Molecule,
        bs: &BasisSet,
        op: Operator,
        rhf_config: &RhfConfig,
        scf: &ferric_scf::result::ScfResult,
    ) -> Result<(DispersionCorrection, ndarray::Array2<f64>), ferric_core::FerricError> {
        match self {
            DispersionGradientModel::D3Bj { functional, params } => {
                let e = ferric_d3::d3bj_energy_for_molecule(mol, params)?;
                let g = ferric_d3::d3bj_gradient_for_molecule(mol, params)?;
                let mut arr = ndarray::Array2::<f64>::zeros((g.len(), 3));
                for (k, row) in g.iter().enumerate() {
                    for a in 0..3 {
                        arr[[k, a]] = row[a];
                    }
                }
                let c = DispersionCorrection {
                    model: "D3(BJ)",
                    params: functional.clone(),
                    energy: e,
                    mbd: None,
                };
                Ok((c, arr))
            }
            DispersionGradientModel::Mbd {
                functional,
                cache,
                mcfg,
            } => {
                let mut r = ferric_rpa::dispersion::mbd_scf::mbd_rsscs_for_scf(
                    ctx, cache, mol, bs, op, rhf_config, scf, mcfg,
                )?;
                let g = r.gradient.take().ok_or_else(|| {
                    ferric_core::FerricError::General(
                        "MBD@rsSCS returned no gradient although one was requested".to_string(),
                    )
                })?;
                let c = DispersionCorrection::mbd(functional.clone(), mcfg.beta, r, cache);
                Ok((c, g))
            }
        }
    }
}

/// The `[dft] dispersion` model for a gradient-consuming `task`, if the key is
/// set. Every failure is an error before any molecular SCF: an unknown functional,
/// or (MBD@rsSCS) a configuration whose exact gradient is unavailable, which
/// would otherwise fail after the first SCF.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispersion_gradient_model(
    cfg: &Config,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    task: &str,
    spin: ferric_scf::Spin,
) -> Result<Option<DispersionGradientModel>, CliError> {
    let Some(req) = dispersion_request(cfg)? else {
        return Ok(None);
    };
    match req {
        crate::config::DispersionRequest::D3Bj { functional } => {
            let params = ferric_d3::d3bj_params_for_functional(&functional)?;
            Ok(Some(DispersionGradientModel::D3Bj { functional, params }))
        }
        crate::config::DispersionRequest::Mbd { functional } => {
            let mcfg =
                ferric_rpa::dispersion::mbd_rsscs::MbdRsscsConfig::for_functional(&functional)?;
            // The gradient's orbital-relaxation (Z-vector) term must be
            // available, or the run would fail after the first SCF.
            let unsupported = match spin {
                ferric_scf::Spin::Restricted => {
                    ferric_scf::zvector_ks::unsupported_reason(rhf_config)
                }
                ferric_scf::Spin::Unrestricted => {
                    ferric_scf::zvector_ks::unsupported_reason_unrestricted(rhf_config)
                }
                ferric_scf::Spin::RestrictedOpen => {
                    ferric_scf::zvector_ks::unsupported_reason_roks(rhf_config)
                }
            };
            if let Some(r) = unsupported {
                return Err(CliError::msg(format!(
                    "[dft] dispersion = \"mbd\" with method.task = \"{task}\": \
                     the exact MBD@rsSCS gradient is not available: {r}"
                )));
            }
            let cache = mbd_free_atom_cache(ctx, mol, bs, op, rhf_config)?;
            Ok(Some(DispersionGradientModel::Mbd {
                functional,
                cache,
                mcfg,
            }))
        }
    }
}

/// The per-element free-atom data (Hirshfeld proatoms and live-SCF free-atom
/// volumes) MBD@rsSCS needs, built once per run. Its free-atom SCFs are
/// internal sub-solves, logged as such rather than as the run's SCF.
fn mbd_free_atom_cache(
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
) -> Result<ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache, CliError> {
    let _sub = ferric_scf::runlog::SubSolveScope::enter();
    ferric_rpa::dispersion::mbd_scf::MbdFreeAtomCache::build(ctx, mol, bs, op, rhf_config)
        .map_err(|e| CliError::msg(format!("MBD@rsSCS free-atom reference failed: {e}")))
}

/// The energy line(s) of an SCF printout (RKS, UKS, ROKS, or plain HF).
///
/// Dispersion is added only if `[dft] dispersion` asked for it, which `try_run()`
/// admits only on a Kohn-Sham SCF. With the key absent the output is
/// byte-identical to before the key existed: one "energy" line and no
/// dispersion line at all.
pub(crate) fn print_scf_energy(energy: f64, dispersion: Option<&DispersionCorrection>) {
    match dispersion {
        None => println!("  energy     = {energy:.10} Hartree"),
        Some(d) => d.print(energy),
    }
}

/// Runs that return before `try_run()`'s terminal `run_end` record (open-shell
/// UKS/ROKS energies, `task = "frequencies"`) log a dispersion correction as
/// its own `dispersion` record: the SCF energy, the corrected total, and the
/// model, at the run's input geometry.
pub(crate) fn log_scf_dispersion(scf_energy: f64, dispersion: Option<&DispersionCorrection>) {
    if let (Some(d), Some(rl)) = (dispersion, ferric_scf::runlog::log()) {
        rl.note(
            "dispersion",
            serde_json::json!({
                "scf_energy": scf_energy,
                "energy": scf_energy + d.energy,
                "dispersion": d.to_json(),
            }),
        );
    }
}

/// The frequency run itself: plain, or on the KS + `[dft] dispersion` surface
/// (`harmonic_frequencies_with_geometric_correction` for D3(BJ),
/// `harmonic_frequencies_with_scf_correction` for MBD@rsSCS), returning the correction at
/// the UNDISPLACED geometry for the printout and the run log (the driver
/// evaluates the closure there first). A driver error is reported as
/// `error computing frequencies: ...`.
#[allow(clippy::type_complexity)]
pub(crate) fn frequencies_maybe_dispersion(
    cfg: &Config,
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    fcfg: &ferric_scf::frequencies::FrequencyConfig,
) -> Result<
    (
        ferric_scf::frequencies::FrequencyResult,
        Option<DispersionCorrection>,
    ),
    CliError,
> {
    use ferric_scf::frequencies::{
        harmonic_frequencies, harmonic_frequencies_with_scf_correction, FrequencyReference,
    };
    // The spin of the SCF the frequency driver solves for this reference; the
    // MBD@rsSCS model checks that reference's Z-vector is available before
    // any SCF.
    let freq_err = |e: ferric_core::FerricError| {
        CliError::verbatim(format!("error computing frequencies: {e}"))
    };
    let spin = match fcfg.reference {
        FrequencyReference::Rhf => ferric_scf::Spin::Restricted,
        FrequencyReference::Uhf => ferric_scf::Spin::Unrestricted,
        FrequencyReference::Rohf => ferric_scf::Spin::RestrictedOpen,
    };
    // MBD@rsSCS follows the density, so its Hessian is always finite
    // differences of the corrected gradient: refuse an analytic request before
    // the model is built (it solves free atoms), not after. D3(BJ) depends on
    // the geometry only and carries its own analytic Hessian, so every route
    // is open to it.
    if matches!(
        dispersion_request(cfg)?,
        Some(crate::config::DispersionRequest::Mbd { .. })
    ) {
        ferric_scf::frequencies::check_scf_correction_config(fcfg).map_err(freq_err)?;
    }
    let Some(model) =
        dispersion_gradient_model(cfg, ctx, mol, bs, op, rhf_config, "frequencies", spin)?
    else {
        return harmonic_frequencies(ctx, mol, &bs.name, op, rhf_config, fcfg)
            .map(|r| (r, None))
            .map_err(freq_err);
    };
    if let DispersionGradientModel::D3Bj { functional, params } = &model {
        return d3_frequencies(ctx, mol, bs, op, rhf_config, fcfg, functional, params)
            .map_err(freq_err);
    }
    let mut at_reference: Option<DispersionCorrection> = None;
    let res = harmonic_frequencies_with_scf_correction(
        ctx,
        mol,
        &bs.name,
        op,
        rhf_config,
        fcfg,
        |m, scf| {
            let (c, g) = model.evaluate(ctx, m, bs, op, rhf_config, scf)?;
            let e = c.energy;
            at_reference.get_or_insert(c);
            Ok((e, Some(g)))
        },
    )
    .map_err(freq_err)?;
    Ok((res, at_reference))
}

/// Frequencies on the KS + D3(BJ) surface: the analytic SCF Hessian plus the
/// analytic D3(BJ) Hessian wherever `harmonic_frequencies` would use an
/// analytic SCF Hessian, finite differences of the corrected gradient
/// otherwise (`harmonic_frequencies_with_geometric_correction`).
#[allow(clippy::too_many_arguments)]
fn d3_frequencies(
    ctx: &ParallelContext,
    mol: &Molecule,
    bs: &BasisSet,
    op: Operator,
    rhf_config: &RhfConfig,
    fcfg: &ferric_scf::frequencies::FrequencyConfig,
    functional: &str,
    params: &ferric_d3::D3Params,
) -> Result<
    (
        ferric_scf::frequencies::FrequencyResult,
        Option<DispersionCorrection>,
    ),
    ferric_core::FerricError,
> {
    let res = ferric_scf::frequencies::harmonic_frequencies_with_geometric_correction(
        ctx,
        mol,
        &bs.name,
        op,
        rhf_config,
        fcfg,
        |m| d3_geometric_correction(m, params),
    )?;
    let at_reference = DispersionCorrection {
        model: "D3(BJ)",
        params: functional.to_string(),
        energy: res.correction_energy,
        mbd: None,
    };
    Ok((res, Some(at_reference)))
}

/// D3(BJ) energy, gradient and Hessian at `mol`.
fn d3_geometric_correction(
    mol: &Molecule,
    params: &ferric_d3::D3Params,
) -> Result<ferric_scf::frequencies::GeometricCorrection, ferric_core::FerricError> {
    let energy = ferric_d3::d3bj_energy_for_molecule(mol, params)?;
    let rows = ferric_d3::d3bj_gradient_for_molecule(mol, params)?;
    let gradient = ndarray::Array2::from_shape_fn((rows.len(), 3), |(k, a)| rows[k][a]);
    let hessian = ferric_d3::d3bj_hessian_for_molecule(mol, params)?;
    Ok(ferric_scf::frequencies::GeometricCorrection {
        energy,
        gradient,
        hessian,
    })
}
