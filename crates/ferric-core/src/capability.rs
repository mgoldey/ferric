//! The route capability table: which `(method, task, reference, solvent,
//! relativistic)` combinations ferric runs, in one place the CLI's config
//! checks and the Python bindings both read.
//!
//! Every list below used to be a private `const` in `ferric-cli` (its
//! `config.rs` and `lib.rs`), next to the check that read it. They moved here
//! unchanged, so the CLI keeps its messages and the Python side can answer the
//! same question (`ferric.check_route`, `ferric.route_capabilities`) without a
//! second copy that drifts.
//!
//! [`check`] is the generic question: is this route implemented, and if not,
//! which method kinds would run it? It returns
//! [`FerricError::Unsupported`] naming the first axis that refuses the route
//! and every kind that admits the whole route, so a caller can refuse before
//! any basis, integral or SCF work. The CLI keeps its own, more specific
//! messages for the same lists (they say which key to change); [`check`] is
//! the backstop and the Python-facing form.
//!
//! The method names are the CLI's `method.kind` values. A Python entry point
//! that has no CLI kind (`run_bse_full`, the periodic drivers) is not in this
//! table.

use crate::FerricError;

/// Every `method.kind` the CLI dispatches, in the order the unknown-kind
/// error lists them.
///
/// SINGLE SOURCE for both the accept check in `ferric_cli::try_run` and the
/// error message (`ferric_cli::unsupported_method_message`). The two used to
/// be a `matches!` and a hand-written string, and the string drifted: it
/// omitted two kinds the `matches!` accepted.
/// `crates/ferric-cli/tests/method_kinds_are_listed.rs` checks this list
/// against the dispatch arms in `try_run`, so a kind added to one and not the
/// other fails a test.
pub const SUPPORTED_METHOD_KINDS: &[&str] = &[
    "rhf",
    "uhf",
    "rohf",
    "ksdft",
    "rimp2",
    "mp3",
    "oo-rimp2",
    "att-rimp2",
    "mp2-v",
    "scs-mp2",
    "scs-mp2-2terfc",
    "laplace-mp2",
    "laplace-sos-mp2",
    "pdep-rpa",
    "rs-mp2-rpa",
    "gw",
    "bse-tda",
    "tdhf-static-polarizability",
    "ccsd",
    "ccd",
    "ccsd(t)",
    "eom-ccsd",
    "linlccd",
    "drpa",
    "rpax",
    "wb97x-l-v",
    "b2plyp",
    "dsd-pbep86",
    "tda",
    "tddft",
    "casscf",
    "nevpt2",
    "opmp3",
];

/// `method.kind`s with a correlated analytic nuclear gradient: the surfaces
/// `task = "optimize"` and `task = "frequencies"` both differentiate.
pub const CORRELATED_GRADIENT_KINDS: &[&str] = &[
    "pdep-rpa",
    "rimp2",
    "scs-mp2",
    "oo-rimp2",
    "att-rimp2",
    "scs-mp2-2terfc",
];

/// Every `method.kind` the `optimize` and `frequencies` tasks accept: the SCF
/// kinds plus [`CORRELATED_GRADIENT_KINDS`].
pub const GRADIENT_KINDS: &[&str] = &[
    "rhf",
    "ksdft",
    "uhf",
    "rohf",
    "pdep-rpa",
    "rimp2",
    "scs-mp2",
    "oo-rimp2",
    "att-rimp2",
    "scs-mp2-2terfc",
];

/// Correlated `method.kind`s with no nuclear gradient, refused up front by
/// the CLI's `Config::validate_task_compat` for `optimize`/`frequencies` so
/// the run stops before the basis is even loaded. (`run_optimize`/
/// `run_frequencies` also refuse every kind they do not handle, but only
/// after the geometry, basis and memory pool are set up.)
pub const ENERGY_ONLY_KINDS: &[&str] = &["ccd", "ccsd(t)", "eom-ccsd", "drpa", "rpax"];

/// Kinds with an open-shell route for `task = "energy"`.
pub const OPEN_SHELL_ENERGY_KINDS: &[&str] = &[
    "uhf",
    "rohf",
    "ksdft",
    "rimp2",
    "oo-rimp2",
    "att-rimp2",
    "scs-mp2",
    "scs-mp2-2terfc",
    "laplace-sos-mp2",
    "rs-mp2-rpa",
    "pdep-rpa",
    "gw",
    "mp2-v",
    "tda",
    "tddft",
    // The MP2-based double hybrids run on a UKS reference.
    "b2plyp",
    "dsd-pbep86",
    // Spin-blocked UCCSD / UCCSD(T) on a UHF reference.
    "ccsd",
    "ccsd(t)",
    // Runs its own UHF/ROHF/UKS/ROKS reference (`[opmp3] reference`).
    "opmp3",
    // The doubles-only methods with a PySCF or numpy reference of their
    // open-shell energy, on a converged UHF reference (the CLI refuses ROHF and
    // Kohn-Sham orbitals through `ferric_scf::semicanonical::require_converged_uhf`):
    // U-MP3 (`ferric_mp2::u_mp3`), LinLCCD(hh) and its drivers-only variant
    // (`ferric_cc::linlccd_u`), and RPAx (`ferric_rpa::run_rpax`).
    "mp3",
    "linlccd",
    "rpax",
];

/// Kinds with an open-shell analytic gradient for `task = "optimize"` and
/// (by finite differences of it) `task = "frequencies"`; `rimp2` is the
/// unrestricted RI-MP2 gradient on a UHF reference
/// (`ferric_mp2::u_rimp2_gradient`), `scs-mp2` its spin-scaled form
/// (`total_u_scs_mp2_gradient_on` there), `att-rimp2` its erfc- and
/// terfc-attenuated forms
/// (`ferric_mp2::att_rimp2_gradient::total_u_att_rimp2_gradient_on`,
/// `total_u_terfc_rimp2_gradient_on`), `scs-mp2-2terfc` its two-cutoff
/// spin-scaled form
/// (`ferric_mp2::scs_2terfc_gradient::total_u_scs_mp2_2terfc_gradient_on`).
pub const OPEN_SHELL_OPTIMIZE_KINDS: &[&str] = &[
    "uhf",
    "rohf",
    "ksdft",
    "rimp2",
    "scs-mp2",
    "att-rimp2",
    "scs-mp2-2terfc",
];

/// Kinds with an open-shell route for every other task.
pub const OPEN_SHELL_SCF_KINDS: &[&str] = &["uhf", "rohf", "ksdft"];

/// `method.kind`s whose optimize / frequencies tasks differentiate COSX
/// exchange (`ferric_scf::gradient::restricted_scf_gradient` /
/// `unrestricted_scf_gradient` / `restricted_open_scf_gradient` behind
/// `optimize_geometry*` and the frequency driver): RHF/RKS, UHF/UKS and
/// ROHF/ROKS (the library refuses the overlap fit with a functional, and for
/// ROHF/ROKS, before the SCF). Every other kind's gradient ignores `k_builder`.
pub const COSX_GRADIENT_KINDS: &[&str] = &["rhf", "ksdft", "uhf", "rohf"];

/// `method.kind`s whose run honours `[pcm]`: the SCF-only kinds (the
/// reported energy IS the solvated SCF energy; `solve_rhf`/`solve_uhf`/
/// `solve_rohf` all fold the IEF-PCM reaction field into the Fock matrix every
/// iteration) and `pdep-rpa`, whose total is that solvated reference plus the
/// RPA correlation evaluated on its orbitals (the same scope as the Python
/// `run_pdep_rpa(solvent=)`; the correlation itself carries no reaction-field
/// response term).
pub const PCM_KINDS: &[&str] = &["rhf", "uhf", "rohf", "ksdft", "pdep-rpa", "tda", "tddft"];

/// `method.kind`s whose `task = "optimize"` honours `[pcm]`: the SCF kinds,
/// whose gradients (`restricted_scf_gradient` / `unrestricted_scf_gradient` /
/// `restricted_open_scf_gradient`) add the analytic IEF-PCM term
/// (`ferric_pcm::pcm_gradient`).
pub const PCM_OPTIMIZE_KINDS: &[&str] = &["rhf", "uhf", "rohf", "ksdft"];

/// The kinds `[scf] relativistic` (X2C-1e) runs with: the SCF energies and
/// the post-SCF energies that read the reference's orbitals and orbital
/// energies and never rebuild the core Hamiltonian. Kinds that rebuild it
/// (OO-RI-MP2, CASSCF, NEVPT2) or are not checked against it are refused.
pub const X2C_KINDS: &[&str] = &[
    "rhf", "uhf", "rohf", "ksdft", "rimp2", "scs-mp2", "ccsd", "ccsd(t)",
];

/// What the route asks the method for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    /// A single-point energy.
    Energy,
    /// An analytic nuclear gradient (`task = "optimize"`, Python
    /// `with_gradient=True`).
    Gradient,
    /// Harmonic frequencies (`task = "frequencies"`): a gradient, by finite
    /// differences of it or an analytic Hessian. IEF-PCM is wired into the
    /// optimize gradient only, so a solvated frequency run is refused.
    Frequencies,
}

impl Task {
    /// The CLI's `method.task`: `"optimize"` needs the gradient,
    /// `"frequencies"` the gradient and no solvent; `"energy"` (and anything
    /// else, which the CLI refuses on its own) is an energy.
    pub fn from_cli(task: &str) -> Self {
        match task {
            "optimize" => Task::Gradient,
            "frequencies" => Task::Frequencies,
            _ => Task::Energy,
        }
    }

    /// Whether the task needs a nuclear gradient.
    pub fn needs_gradient(self) -> bool {
        !matches!(self, Task::Energy)
    }

    fn name(self) -> &'static str {
        match self {
            Task::Energy => "energy",
            Task::Gradient => "nuclear gradient",
            Task::Frequencies => "frequencies",
        }
    }
}

/// One combination to look up: a method kind and what is asked of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route<'a> {
    /// The CLI `method.kind`.
    pub kind: &'a str,
    /// Energy or gradient.
    pub task: Task,
    /// An open-shell molecule (multiplicity > 1), which needs an unrestricted
    /// or restricted-open reference.
    pub open_shell: bool,
    /// An implicit solvent (IEF-PCM).
    pub solvent: bool,
    /// The X2C-1e scalar-relativistic Hamiltonian.
    pub relativistic: bool,
}

impl<'a> Route<'a> {
    /// A closed-shell, gas-phase, non-relativistic energy of `kind`; set the
    /// other fields on the result.
    pub fn energy(kind: &'a str) -> Self {
        Self {
            kind,
            task: Task::Energy,
            open_shell: false,
            solvent: false,
            relativistic: false,
        }
    }
}

/// One row of the table: what each axis admits for a kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// The kind.
    pub kind: &'static str,
    /// An analytic nuclear gradient ([`GRADIENT_KINDS`]).
    pub gradient: bool,
    /// An open-shell energy ([`OPEN_SHELL_ENERGY_KINDS`]).
    pub open_shell_energy: bool,
    /// An open-shell gradient ([`OPEN_SHELL_OPTIMIZE_KINDS`]).
    pub open_shell_gradient: bool,
    /// An IEF-PCM energy ([`PCM_KINDS`]).
    pub solvent_energy: bool,
    /// An IEF-PCM gradient for `task = "optimize"` ([`PCM_OPTIMIZE_KINDS`];
    /// no kind runs solvated frequencies).
    pub solvent_gradient: bool,
    /// An X2C-1e energy ([`X2C_KINDS`]; energies only).
    pub relativistic_energy: bool,
}

/// The row for `kind`; `None` when the CLI has no such kind.
pub fn capabilities(kind: &str) -> Option<Capabilities> {
    let kind = *SUPPORTED_METHOD_KINDS.iter().find(|k| **k == kind)?;
    Some(Capabilities {
        kind,
        gradient: GRADIENT_KINDS.contains(&kind),
        open_shell_energy: OPEN_SHELL_ENERGY_KINDS.contains(&kind),
        open_shell_gradient: OPEN_SHELL_OPTIMIZE_KINDS.contains(&kind),
        solvent_energy: PCM_KINDS.contains(&kind),
        solvent_gradient: PCM_OPTIMIZE_KINDS.contains(&kind),
        relativistic_energy: X2C_KINDS.contains(&kind),
    })
}

/// Every row, in [`SUPPORTED_METHOD_KINDS`] order.
pub fn table() -> Vec<Capabilities> {
    SUPPORTED_METHOD_KINDS
        .iter()
        .filter_map(|k| capabilities(k))
        .collect()
}

/// The first axis of `route` that `caps` refuses, as (what was asked, why);
/// `None` when the row admits the whole route.
fn refusal(caps: &Capabilities, route: &Route<'_>) -> Option<(String, &'static str)> {
    let gradient = route.task.needs_gradient();
    if gradient && !caps.gradient {
        return Some((
            "a nuclear gradient".into(),
            "it has no analytic nuclear gradient (optimize and frequencies are built from one)",
        ));
    }
    if route.open_shell {
        let ok = if gradient {
            caps.open_shell_gradient
        } else {
            caps.open_shell_energy
        };
        if !ok {
            return Some((
                format!("an open-shell {}", route.task.name()),
                "it runs on a closed-shell (restricted) reference only for this task",
            ));
        }
    }
    if route.solvent {
        let ok = match route.task {
            Task::Energy => caps.solvent_energy,
            Task::Gradient => caps.solvent_gradient,
            // The IEF-PCM gradient term is wired into optimize only.
            Task::Frequencies => false,
        };
        if !ok {
            return Some((
                format!("an IEF-PCM solvent with the {}", route.task.name()),
                "its run does not fold the reaction field into what it reports",
            ));
        }
    }
    if route.relativistic && (gradient || !caps.relativistic_energy) {
        return Some((
            format!("X2C-1e with the {}", route.task.name()),
            "X2C-1e is wired for the energies of the kinds that never rebuild the core \
             Hamiltonian",
        ));
    }
    None
}

/// The kinds that admit every axis of `route` (its `kind` aside), in
/// [`SUPPORTED_METHOD_KINDS`] order.
pub fn alternatives(route: &Route<'_>) -> Vec<&'static str> {
    table()
        .iter()
        .filter(|c| refusal(c, route).is_none())
        .map(|c| c.kind)
        .collect()
}

/// `Ok` when `route` is implemented. Otherwise [`FerricError::Unsupported`]
/// naming the first refused axis and the kinds that would run the whole
/// route, so a front end can refuse before any basis, integral or SCF work.
pub fn check(route: &Route<'_>) -> Result<(), FerricError> {
    let listed = |kinds: &[&str]| {
        kinds
            .iter()
            .map(|k| format!("\"{k}\""))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let Some(caps) = capabilities(route.kind) else {
        return Err(FerricError::unsupported(
            format!("method kind \"{}\"", route.kind),
            format!("expected one of {}", listed(SUPPORTED_METHOD_KINDS)),
        ));
    };
    let Some((asked, why)) = refusal(&caps, route) else {
        return Ok(());
    };
    let alts = alternatives(route);
    let suggestion = if alts.is_empty() {
        "no method kind runs this combination".to_string()
    } else {
        format!("kinds that run this combination: {}", listed(&alts))
    };
    Err(FerricError::unsupported(
        format!("{asked} for method kind \"{}\"", route.kind),
        format!("{why}; {suggestion}"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_kind_is_a_supported_kind() {
        for list in [
            CORRELATED_GRADIENT_KINDS,
            GRADIENT_KINDS,
            ENERGY_ONLY_KINDS,
            OPEN_SHELL_ENERGY_KINDS,
            OPEN_SHELL_OPTIMIZE_KINDS,
            OPEN_SHELL_SCF_KINDS,
            COSX_GRADIENT_KINDS,
            PCM_KINDS,
            PCM_OPTIMIZE_KINDS,
            X2C_KINDS,
        ] {
            for k in list {
                assert!(SUPPORTED_METHOD_KINDS.contains(k), "{k} is not a kind");
            }
        }
    }

    #[test]
    fn the_lists_nest_as_the_routes_do() {
        // An open-shell gradient is an open-shell energy plus a gradient; a
        // solvated gradient is a solvated energy plus a gradient.
        for k in OPEN_SHELL_OPTIMIZE_KINDS {
            assert!(
                OPEN_SHELL_ENERGY_KINDS.contains(k) && GRADIENT_KINDS.contains(k),
                "{k}"
            );
        }
        for k in PCM_OPTIMIZE_KINDS {
            assert!(PCM_KINDS.contains(k) && GRADIENT_KINDS.contains(k), "{k}");
        }
        for k in CORRELATED_GRADIENT_KINDS {
            assert!(GRADIENT_KINDS.contains(k), "{k}");
        }
        for k in ENERGY_ONLY_KINDS {
            assert!(!GRADIENT_KINDS.contains(k), "{k}");
        }
    }

    #[test]
    fn supported_routes_pass() {
        assert!(check(&Route::energy("ccsd(t)")).is_ok());
        for kind in ["opmp3", "mp3", "linlccd", "rpax"] {
            assert!(check(&Route {
                open_shell: true,
                ..Route::energy(kind)
            })
            .is_ok());
        }
        let g = Route {
            task: Task::Gradient,
            open_shell: true,
            ..Route::energy("rimp2")
        };
        assert!(check(&g).is_ok());
        let pcm = Route {
            task: Task::Gradient,
            solvent: true,
            ..Route::energy("ksdft")
        };
        assert!(check(&pcm).is_ok());
    }

    #[test]
    fn refusal_names_the_axis_and_the_kinds_that_run_it() {
        let r = Route {
            task: Task::Gradient,
            ..Route::energy("ccsd(t)")
        };
        let e = check(&r).unwrap_err();
        assert_eq!(e.category(), crate::ErrorCategory::Unsupported);
        let msg = e.to_string();
        assert!(
            msg.contains("a nuclear gradient for method kind \"ccsd(t)\""),
            "{msg}"
        );
        assert!(
            msg.contains("\"rimp2\"") && msg.contains("\"pdep-rpa\""),
            "{msg}"
        );
        assert!(!msg.contains("\"ccd\""), "{msg}");

        // Open-shell + solvent + gradient: only the open-shell SCF kinds.
        let r = Route {
            kind: "pdep-rpa",
            task: Task::Gradient,
            open_shell: true,
            solvent: true,
            relativistic: false,
        };
        let msg = check(&r).unwrap_err().to_string();
        assert!(msg.contains("open-shell nuclear gradient"), "{msg}");
        assert!(
            msg.ends_with("kinds that run this combination: \"uhf\", \"rohf\", \"ksdft\""),
            "{msg}"
        );
    }

    #[test]
    fn solvated_frequencies_are_refused_for_every_kind() {
        let r = Route {
            task: Task::Frequencies,
            solvent: true,
            ..Route::energy("rhf")
        };
        let msg = check(&r).unwrap_err().to_string();
        assert!(
            msg.contains("IEF-PCM solvent with the frequencies"),
            "{msg}"
        );
        assert!(
            msg.contains("no method kind runs this combination"),
            "{msg}"
        );
        let opt = Route {
            task: Task::Gradient,
            ..r
        };
        assert!(check(&opt).is_ok());
        assert_eq!(Task::from_cli("frequencies"), Task::Frequencies);
        assert_eq!(Task::from_cli("optimize"), Task::Gradient);
    }

    #[test]
    fn unknown_kind_lists_every_kind() {
        let msg = check(&Route::energy("mp4")).unwrap_err().to_string();
        assert!(msg.contains("\"opmp3\""), "{msg}");
    }

    #[test]
    fn x2c_is_energy_only() {
        let r = Route {
            task: Task::Gradient,
            relativistic: true,
            ..Route::energy("rhf")
        };
        let msg = check(&r).unwrap_err().to_string();
        assert!(
            msg.contains("no method kind runs this combination"),
            "{msg}"
        );
    }
}
