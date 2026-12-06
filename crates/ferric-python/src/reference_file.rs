//! `save_reference=` / `read_reference=` / `reference_file=` /
//! `read_reference_other_build=` on the correlated Python drivers: the CLI's
//! `[scf]` keys of the same names (`ferric_cli::reference_io`, whose
//! `ReferenceKeys` validates and resolves them for both surfaces), on the
//! reference SCF these entry points solve. `reference_file=` reads the file
//! when it exists and otherwise solves and saves it, so a script killed in
//! its correlated stage re-runs without re-solving the SCF.
//!
//! Two solve rules: [`solve_reference`] (the shared spin rule of
//! `PreparedSystem::solve_reference`: UHF for an open shell, else RHF) and
//! [`solve_rhf_reference`] (the closed-shell drivers'
//! `PreparedSystem::solve_rhf_reference`, refusing an open shell only when a
//! file is named). Both name their route the same way for a closed shell
//! ("python solve_rhf", or `"python df_guess aux=<aux>"` behind the DF-guess
//! pre-stage), because both run the same SCF there; an open shell is
//! "python solve_uhf". A Python file and a CLI file are never read as each
//! other. A read reference replaces the solve; every refusal (another
//! calculation, a corrupted or missing file, another build) is an
//! `InputError` (a `ValueError`) naming why, never a fresh SCF in its place.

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

    /// The reference of `sys` under `config` and its DF-guess decision
    /// `df_guess`: read from the file, or solved by `solve` (and saved when
    /// asked). `spin` and the route name the solve in the file's identity,
    /// so a read file must have been solved the same way. The second value
    /// is the certificate route of a read reference (`with_read_route`).
    fn solve(
        &self,
        sys: &PreparedSystem,
        config: &RhfConfig,
        df_guess: &DfGuessPlan,
        spin: Spin,
        solve: impl FnOnce() -> Result<ScfResult, FerricError>,
    ) -> Result<(ScfResult, Option<String>), DriverError> {
        let msg = |e: ferric_cli::error::CliError| DriverError::Reference(e.message());
        let route = match spin {
            Spin::Restricted if df_guess.run() => format!("python df_guess aux={}", df_guess.aux),
            Spin::Restricted => "python solve_rhf".to_string(),
            _ => "python solve_uhf".to_string(),
        };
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
                let read = reference_io::read(
                    &path,
                    key,
                    sys,
                    &identity,
                    &plan,
                    self.keys.other_build,
                )
                .map_err(msg)?;
                Ok((read.result, Some(read.provenance)))
            }
            ReferenceAction::Save { path, key } => {
                let result = solve()?;
                reference_io::save(&path, key, sys, identity, &plan, &result).map_err(msg)?;
                Ok((result, None))
            }
        }
    }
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
            f.solve(sys, config, df_guess, spin, solve)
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
        Some(f) => f.solve(sys, config, df_guess, Spin::Restricted, solve),
        None => Ok((solve()?, None)),
    }
}

/// `c` with the CLI's `reference` route (`read from <file> (checksum ...)`)
/// when the reference was read.
pub(crate) fn with_read_route(c: Certificate, provenance: Option<String>) -> Certificate {
    match provenance {
        Some(p) => c.with_route("reference", p),
        None => c,
    }
}
