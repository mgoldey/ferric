//! The `frozen_core=` keyword of every correlation binding: an explicit
//! orbital count, or `"auto"` for the standard small-core count of the
//! molecule at hand.
//!
//! This is the same surface the CLI's TOML has carried since
//! `[mp2] frozen_core = "auto"` landed (`ferric_cli::config::FrozenCore`), and
//! it resolves through the same single definition of the convention,
//! [`Molecule::auto_frozen_core`]. Two spellings of one count would be a
//! convention that could drift between the two front ends; there is only one.
//!
//! What `None` means is unchanged: the binding's own default, which is
//! all-electron everywhere today. Frozen core stays opt-in, so a call that
//! does not pass `frozen_core` computes exactly what it computed before this
//! keyword grew a string form.

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_scf::EcpMolecule;
use pyo3::prelude::*;
use pyo3::types::PyBool;

/// `frozen_core=` as a Python caller may write it.
///
/// Accepted: a non-negative `int`, `"auto"`, `"none"`, `True` (= `"auto"`) and
/// `False` (= `"none"`). Anything else raises before any integral is computed
/// — a `frozen_core="fc"` that fell through to 0 would correlate the core and
/// change the energy with no diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrozenCoreArg {
    /// `"auto"` / `True`: the standard small-core count for the molecule at
    /// hand, ECPs and ghost centers accounted for. See
    /// [`ferric_core::mol::core_orbitals`] for the convention and its
    /// deliberate exceptions (the 3d shell of Sc–Zn stays correlated).
    Auto,
    /// An explicit orbital count, exactly as written. `0` correlates
    /// everything.
    Count(usize),
}

impl<'a, 'py> FromPyObject<'a, 'py> for FrozenCoreArg {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        // `bool` is a SUBCLASS of `int` in Python, so this check must come
        // first: `extract::<usize>()` accepts `True` and yields 1, which would
        // silently freeze one orbital for a caller who meant "use the
        // convention". A wrong count is exactly the failure this keyword's
        // string form exists to prevent, so True/False are given the meaning
        // the TOML surface gives them instead of being left to int coercion.
        if obj.is_instance_of::<PyBool>() {
            return Ok(if obj.extract::<bool>()? {
                Self::Auto
            } else {
                Self::Count(0)
            });
        }
        if let Ok(n) = obj.extract::<usize>() {
            return Ok(Self::Count(n));
        }
        if let Ok(s) = obj.extract::<String>() {
            return match s.trim().to_ascii_lowercase().as_str() {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::Count(0)),
                other => Err(crate::errors::input_err(format!(
                    "frozen_core: unknown value {other:?}; expected \"auto\" (the standard \
                     small core for this molecule), \"none\", or a non-negative integer \
                     orbital count"
                ))),
            };
        }
        // A negative int reaches here because the `usize` extraction above
        // rejected it; say so in this keyword's own terms rather than leave
        // pyo3's OverflowError to explain it.
        if let Ok(n) = obj.extract::<i64>() {
            return Err(crate::errors::input_err(format!(
                "frozen_core must be >= 0 (got {n}); pass 0 or \"none\" to correlate every \
                 occupied orbital, or \"auto\" for the standard small core"
            )));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "frozen_core must be a non-negative int, \"auto\" or \"none\"",
        ))
    }
}

/// Resolve a `frozen_core=` keyword against the molecule it will be applied
/// to, with `basis_set` the orbital basis of the same call.
///
/// The return type is `Option<usize>` and NOT `usize` on purpose: several
/// bindings distinguish an omitted `frozen_core` from `frozen_core=0` (the
/// optimizer refuses a kwarg its method would ignore, for instance), so
/// "absent" has to survive resolution. `None` in, `None` out.
///
/// `basis_set` is read only for `"auto"`, and only to apply the ECP: an
/// effective core potential has already removed core orbitals from the MO
/// space, so the count is taken on what is left (see
/// [`Molecule::auto_frozen_core`]). [`EcpMolecule::new`] is the same staging
/// the molecular and periodic bindings put their molecule through before the
/// SCF, so the number resolved here is the number those orbitals are counted
/// against.
pub(crate) fn resolve(
    arg: Option<FrozenCoreArg>,
    mol: &Molecule,
    basis_set: &BasisSet,
) -> PyResult<Option<usize>> {
    match arg {
        None => Ok(None),
        // An explicit count is passed through untouched, including one too
        // large to correlate anything: that case has always been the
        // correlation kernel's own error (`ferric_core::orbitals::active_occ`),
        // and it names the number the caller wrote. Only `"auto"` is checked
        // below, because only `"auto"` produces a number the caller did not
        // write and so cannot recognise in that message.
        Some(FrozenCoreArg::Count(n)) => Ok(Some(n)),
        Some(FrozenCoreArg::Auto) => {
            let valence = EcpMolecule::new(mol.clone(), basis_set).into_mol();
            let n = valence.auto_frozen_core();
            refuse_all_frozen(n, &valence)?;
            Ok(Some(n))
        }
    }
}

/// [`resolve`] for the bindings that take a basis-set NAME (`run_optimize`,
/// `run_frequencies`) rather than a prepared `BasisSet`.
///
/// The basis is loaded only for `"auto"`, so a call that passes a count — or
/// nothing — does no extra work and cannot fail here for a reason it would
/// not have failed for anyway.
pub(crate) fn resolve_named(
    arg: Option<FrozenCoreArg>,
    mol: &Molecule,
    basis_name: &str,
) -> PyResult<Option<usize>> {
    match arg {
        None => Ok(None),
        Some(FrozenCoreArg::Count(n)) => Ok(Some(n)),
        Some(FrozenCoreArg::Auto) => {
            let bs = ferric_core::basis::bundled(basis_name).map_err(crate::errors::input_err)?;
            resolve(arg, mol, &bs)
        }
    }
}

/// Refuse an auto count that would leave nothing to correlate, saying where
/// the number came from.
///
/// The bound is the MINORITY-spin occupied count, which is the binding one:
/// freezing `n` orbitals freezes them in both spin channels, so an open-shell
/// molecule runs out of β occupieds first. For a closed-shell molecule the two
/// counts coincide. This mirrors `ferric_cli::config::Config::
/// validate_frozen_core`, and the condition is the one
/// `ferric_core::orbitals::active_occ` enforces inside the kernels — caught here
/// so the message can say `frozen_core="auto"` rather than quote a count the
/// caller never typed.
fn refuse_all_frozen(n_frozen: usize, mol: &Molecule) -> PyResult<()> {
    if n_frozen == 0 {
        return Ok(());
    }
    let two_s = mol.multiplicity as i32 - 1;
    let n_occ_minority = ((mol.nelec() - two_s) / 2).max(0) as usize;
    if n_frozen >= n_occ_minority {
        return Err(crate::errors::input_err(format!(
            "frozen_core=\"auto\" is {n_frozen} orbital(s) for this molecule, which freezes all \
             {n_occ_minority} occupied orbital(s) of the minority spin — nothing left to \
             correlate. Pass an explicit smaller count, or 0 to correlate every occupied \
             orbital."
        )));
    }
    Ok(())
}
