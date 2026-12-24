//! What an omitted J/K or fitting-set setting means
//! (`ferric_scf::scf_jk::defaults`), readable from Python. The entry points
//! and the CLI resolve their omitted settings through the same functions.

use ferric_scf::df_j::RiJTask;
use ferric_scf::scf_jk::{defaults, matched_jk_aux};
use pyo3::prelude::*;

/// How a reference SCF builds J and K when the settings are omitted:
/// `(mode, aux, why)`, with `mode` as in `scf_jk=` (`"exact"` or `"rijk"`),
/// `aux` the JK-fit set of a fitted mode (`None` for `"exact"`) and `why` the
/// rule in words. The CLI and every entry point here use this rule.
///
/// `reference`: `"hf"`, `"ks"` (a functional) or `"mp2"` (the Hartree-Fock
/// reference of an MP2-family method). `task`: `"energy"` or `"geometry"`
/// (optimization, frequencies, MD). `basis` is the orbital basis name; the
/// `"mp2"` set is matched to it.
#[pyfunction]
#[pyo3(signature = (reference, basis, task="energy"))]
pub(crate) fn default_scf_jk(
    reference: &str,
    basis: &str,
    task: &str,
) -> PyResult<(&'static str, Option<&'static str>, String)> {
    let bad = |text: String| crate::errors::input_err(format!("default_scf_jk: {text}"));
    let reference = match reference {
        "hf" => defaults::ReferenceClass::HartreeFock,
        "ks" => defaults::ReferenceClass::KohnSham,
        "mp2" => defaults::ReferenceClass::Mp2Gradient,
        r => {
            return Err(bad(format!(
                "reference must be \"hf\", \"ks\" or \"mp2\", got {r:?}"
            )))
        }
    };
    let task = match task {
        "energy" => RiJTask::Energy,
        "geometry" => RiJTask::Geometry,
        t => {
            return Err(bad(format!(
                "task must be \"energy\" or \"geometry\", got {t:?}"
            )))
        }
    };
    let rule = defaults::omitted_jk(reference, task, basis, None);
    let fitted = rule.mode != ferric_scf::scf_jk::ScfJkMode::Exact;
    Ok((rule.mode.as_str(), fitted.then_some(rule.aux), rule.why))
}

/// The bundled RI (MP2-fit) set matched to the orbital basis `basis`, which an
/// omitted correlation `auxbasis` becomes; `None` when none is bundled (the
/// run then uses cc-pvdz-ri and warns).
#[pyfunction]
pub(crate) fn matched_ri_auxbasis(basis: &str) -> Option<&'static str> {
    defaults::matched_ri_aux(basis)
}

/// The bundled JK-fit set matched to the orbital basis `basis`, which
/// `scf_jk="rijk"` without `jk_auxbasis` uses: a Dunning set's own, else
/// def2-universal-jkfit.
#[pyfunction]
pub(crate) fn matched_jk_auxbasis(basis: &str) -> &'static str {
    matched_jk_aux(basis)
}
