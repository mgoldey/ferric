//! `save_reference=` / `read_reference=` / `reference_file=` /
//! `read_reference_other_build=` on the correlated and response Python
//! drivers: the CLI's `[scf]` keys of the same names
//! (`ferric_cli::reference_io`, whose `ReferenceKeys` validates and resolves
//! them for both surfaces), on the reference SCF these entry points solve.
//! `reference_file=` reads the file when it exists and otherwise solves and
//! saves it, so a script killed in its correlated stage re-runs without
//! re-solving the SCF.
//!
//! Four solve rules, each naming its route in the file's identity:
//! [`solve_reference`] (the shared spin rule of
//! `PreparedSystem::solve_reference`: UHF for an open shell, else RHF),
//! [`solve_rhf_reference`] (the closed-shell drivers'
//! `PreparedSystem::solve_rhf_reference`, refusing an open shell only when a
//! file is named), [`solve_open_shell_reference`] (UHF/UKS or ROHF/ROKS by
//! request, closed-shell molecules included) and [`solve_ks_ladder_reference`]
//! (the closed-shell Kohn-Sham level-shift ladder). Routes: "python
//! solve_rhf", or `"python df_guess aux=<aux>"` behind the DF-guess
//! pre-stage; "python solve_uhf"; "python solve_rohf"; "python ks_ladder"
//! (with ` df_guess aux=<aux>` behind the pre-stage). The functional, grids,
//! range-separation omega, multiplicity and the rest of the SCF configuration
//! are the library identity's (`ScfIdentity`); the file holds both spin
//! blocks of an open-shell reference (and the ROHF spin Fock matrices). A
//! Python file and a CLI file are never read as each other. A read reference
//! replaces the solve; every refusal (another calculation, a corrupted or
//! missing file, another build) is an `InputError` (a `ValueError`) naming
//! why, never a fresh SCF in its place.

use crate::errors::{from_core, input_err};
use ferric_cli::reference_io::{self, ReferenceAction, ReferenceKeys, ReferencePlan, Surface};
use ferric_core::certificate::Certificate;
use ferric_core::FerricError;
use ferric_scf::ladder::DfGuessPlan;
use ferric_scf::result::{ScfResult, Spin};
use ferric_scf::rhf::RhfConfig;
use ferric_scf::PreparedSystem;
use pyo3::PyErr;
use pyo3::PyResult;

/// The reference-file keywords, validated before any integral is computed.
#[derive(Clone, Debug)]
pub(crate) struct ReferenceFile {
    keys: ReferenceKeys,
}

/// A driver failure: a core error, or a reference file this call cannot use.
pub(crate) enum DriverError {
    Core(FerricError),
    Reference(String),
}

impl From<FerricError> for DriverError {
    fn from(e: FerricError) -> Self {
        DriverError::Core(e)
    }
}

impl From<DriverError> for PyErr {
    fn from(e: DriverError) -> Self {
        match e {
            DriverError::Core(e) => from_core(&e),
            DriverError::Reference(msg) => input_err(msg),
        }
    }
}

impl ReferenceFile {
    /// `None` when no path is given. `who` prefixes the refusals. Every
    /// driver that takes the keywords builds them here, so the combinations
    /// are refused alike everywhere (`ReferenceKeys::validate`).
    pub(crate) fn new(
        who: &str,
        save: Option<String>,
        read: Option<String>,
        reuse: Option<String>,
        other_build: bool,
    ) -> PyResult<Option<Self>> {
        let keys = ReferenceKeys {
            save,
            read,
            reuse,
            other_build,
        };
        keys.validate(Surface::Python)
            .map_err(|e| input_err(format!("{who}: {e}")))?;
        Ok(keys.any().then_some(ReferenceFile { keys }))
    }

    /// A refusal for a call path that cannot use a file (`why`), when one
    /// was named; nothing otherwise.
    pub(crate) fn refuse(file: Option<&Self>, who: &str, why: &str) -> PyResult<()> {
        match file.and_then(|f| f.keys.key()) {
            Some(key) => Err(input_err(format!("{who}: {key} {why}"))),
            None => Ok(()),
        }
    }

    /// The reference of `sys` under `config`: read from the file, or solved
    /// by `solve` (and saved when asked). `spin` and `route` name the solve
    /// in the file's identity, so a read file must have been solved the same
    /// way. `solve` returns the result and, when the file must not store it,
    /// why (the result is then returned unsaved, with a warning). The second
    /// value is the certificate route of a read reference
    /// (`with_read_route`).
    fn solve(
        &self,
        sys: &PreparedSystem,
        config: &RhfConfig,
        spin: Spin,
        route: String,
        solve: impl FnOnce() -> Result<(ScfResult, Option<String>), DriverError>,
    ) -> Result<(ScfResult, Option<String>), DriverError> {
        let msg = |e: ferric_cli::error::CliError| DriverError::Reference(e.message());
        let plan = ReferencePlan {
            spin,
            config,
            route,
            surface: Surface::Python,
        };
        let identity = reference_io::identity(sys, &plan).map_err(msg)?;
        let action = self
            .keys
            .action()
            .expect("a ReferenceFile names a path (ReferenceFile::new)");
        if let ReferenceAction::Save { path, key } = &action {
            reference_io::check_save_path(Surface::Python, key, path).map_err(msg)?;
        }
        reference_io::refuse_unstorable(Surface::Python, action.key(), config, config.k_builder)
            .map_err(msg)?;
        match action {
            ReferenceAction::Read { path, key } => {
                let read =
                    reference_io::read(&path, key, sys, &identity, &plan, self.keys.other_build)
                        .map_err(msg)?;
                Ok((read.result, Some(read.provenance)))
            }
            ReferenceAction::Save { path, key } => {
                let (result, unstorable) = solve()?;
                match unstorable {
                    Some(why) => {
                        if sys.ctx().is_root() {
                            eprintln!("warning: {key} {path:?} not written: {why}");
                        }
                    }
                    None => reference_io::save(&path, key, sys, identity, &plan, &result)
                        .map_err(msg)?,
                }
                Ok((result, None))
            }
        }
    }
}

/// The route of a reference solved with spin treatment `spin`: "python
/// solve_rhf" (or the DF-guess pre-stage's), "python solve_uhf", "python
/// solve_rohf".
fn spin_route(spin: Spin, plan: &DfGuessPlan) -> String {
    match spin {
        Spin::Restricted if plan.run() => format!("python df_guess aux={}", plan.aux),
        Spin::Restricted => "python solve_rhf".to_string(),
        open => open_shell_route(open).to_string(),
    }
}

/// "python solve_rohf" for `Spin::RestrictedOpen`, else "python solve_uhf".
fn open_shell_route(spin: Spin) -> &'static str {
    match spin {
        Spin::RestrictedOpen => "python solve_rohf",
        _ => "python solve_uhf",
    }
}

/// `solve`'s result, stored unconditionally.
fn storable(r: Result<ScfResult, FerricError>) -> Result<(ScfResult, Option<String>), DriverError> {
    Ok((r?, None))
}

/// The converged reference of a driver that takes these keywords:
/// `PreparedSystem::solve_reference` (UHF on an open shell, else RHF behind
/// the DF-guess pre-stage where `df_guess`, the driver's
/// [`crate::scf::reference_plan`], runs it), through the file when one is
/// named.
pub(crate) fn solve_reference(
    file: Option<&ReferenceFile>,
    sys: &PreparedSystem,
    config: &RhfConfig,
    df_guess: &DfGuessPlan,
) -> Result<(ScfResult, Option<String>), DriverError> {
    let solve = || sys.solve_reference(config, df_guess);
    match file {
        Some(f) => {
            let spin = if sys.mol().multiplicity > 1 {
                Spin::Unrestricted
            } else {
                Spin::Restricted
            };
            let route = spin_route(spin, df_guess);
            f.solve(sys, config, spin, route, || storable(solve()))
        }
        None => Ok((solve()?, None)),
    }
}

/// The converged closed-shell reference of a driver that solves RHF whatever
/// the multiplicity (`PreparedSystem::solve_rhf_reference`, then
/// `into_converged`), through the file when one is named. A named file on an
/// open-shell molecule is refused: these drivers have no open-shell
/// reference to store.
pub(crate) fn solve_rhf_reference(
    file: Option<&ReferenceFile>,
    who: &str,
    sys: &PreparedSystem,
    config: &RhfConfig,
    df_guess: &DfGuessPlan,
) -> Result<(ScfResult, Option<String>), DriverError> {
    let solve = || {
        sys.solve_rhf_reference(config, df_guess)
            .and_then(ScfResult::into_converged)
    };
    match file {
        Some(_) if sys.mol().multiplicity > 1 => Err(DriverError::Reference(format!(
            "{who}: reference-file keywords need a closed-shell molecule here (this driver \
             solves an RHF reference)"
        ))),
        Some(f) => {
            let route = spin_route(Spin::Restricted, df_guess);
            f.solve(sys, config, Spin::Restricted, route, || storable(solve()))
        }
        None => Ok((solve()?, None)),
    }
}

/// The converged open-shell-form reference of a driver that picks its spin
/// treatment itself: `Spin::Unrestricted` (`PreparedSystem::solve_uhf`, a
/// closed-shell molecule included) or `Spin::RestrictedOpen`
/// (`solve_rohf`), Hartree-Fock or Kohn-Sham per `config.xc`; through the
/// file when one is named. The file stores both spin blocks (and the ROHF
/// spin Fock matrices); the identity holds the spin treatment, the
/// multiplicity and the whole configuration.
pub(crate) fn solve_open_shell_reference(
    file: Option<&ReferenceFile>,
    sys: &PreparedSystem,
    config: &RhfConfig,
    spin: Spin,
) -> Result<(ScfResult, Option<String>), DriverError> {
    let solve = || {
        match spin {
            Spin::RestrictedOpen => sys.solve_rohf(config),
            Spin::Unrestricted => sys.solve_uhf(config),
            Spin::Restricted => unreachable!("solve_open_shell_reference: a restricted spin"),
        }
        .and_then(ScfResult::into_converged)
    };
    match file {
        Some(f) => {
            let route = open_shell_route(spin).to_string();
            f.solve(sys, config, spin, route, || storable(solve()))
        }
        None => Ok((solve()?, None)),
    }
}

/// The closed-shell Kohn-Sham reference through the level-shift ladder
/// (`ferric_scf::ladder::ksdft_ladder` of `config`, behind the DF-guess
/// pre-stage where `df_guess` runs it), and the configuration of the rung
/// that converged it; through the file when one is named. Not checked for
/// convergence (a reference that did not converge is never saved).
///
/// The file stores a reference the FIRST rung converged, under that rung's
/// configuration and the route "python ks_ladder": a read restores exactly
/// what a fresh run that stops on rung 0 returns. A reference a later rung
/// converged (a level shift, ADIIS, a Newton tail or Fermi smearing) is
/// returned unsaved with a warning: its configuration is not the first
/// rung's, and a read could not tell which rung it was.
pub(crate) fn solve_ks_ladder_reference(
    file: Option<&ReferenceFile>,
    sys: &PreparedSystem,
    config: &RhfConfig,
    df_guess: &DfGuessPlan,
) -> Result<(ScfResult, RhfConfig, Option<String>), DriverError> {
    let ladder = ferric_scf::ladder::ksdft_ladder(config);
    let solve = || -> Result<(ScfResult, usize), FerricError> {
        let (lr, _) = sys.solve_rhf_ladder_planned(&ladder, df_guess)?;
        Ok((lr.result, lr.rung_reached))
    };
    // A read reference is a first-rung one.
    let mut rung = 0;
    let (result, read_from) = match file {
        Some(f) => {
            let route = match df_guess.run() {
                true => format!("python ks_ladder df_guess aux={}", df_guess.aux),
                false => "python ks_ladder".to_string(),
            };
            f.solve(sys, &ladder[0].config, Spin::Restricted, route, || {
                let (result, reached) = solve()?;
                rung = reached;
                let why = (reached > 0).then(|| {
                    format!(
                        "the Kohn-Sham ladder converged this reference on rung {reached}, not \
                         the first, and the file stores only a first-rung reference"
                    )
                });
                Ok((result, why))
            })?
        }
        None => {
            let (result, reached) = solve()?;
            rung = reached;
            (result, None)
        }
    };
    let rung_config = ladder
        .get(rung)
        .map_or_else(|| config.clone(), |r| r.config.clone());
    Ok((result, rung_config, read_from))
}

/// `c` with the CLI's `reference` route (`read from <file> (checksum ...)`)
/// when the reference was read.
pub(crate) fn with_read_route(c: Certificate, provenance: Option<String>) -> Certificate {
    match provenance {
        Some(p) => c.with_route("reference", p),
        None => c,
    }
}
