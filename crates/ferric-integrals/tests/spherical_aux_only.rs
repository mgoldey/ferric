//! A libint2 generated for spherical auxiliary shells only aborts the process
//! on a Cartesian one with l > 1. ferric must refuse such a shell first, in
//! every 2- and 3-centre engine and for a generated fitting set.
//!
//! The library's own answer is replaced for the tests
//! (`set_spherical_aux_only_for_test`), so both sides run with any libint2. On
//! a library that does have the limit the permissive side is not computed.

use ferric_core::basis::{acd::Kind, bundled, BasisSet};
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::capability::{
    generate_auxiliary, set_spherical_aux_only_for_test, SPHERICAL_AUX_ONLY,
};
use ferric_integrals::engine::Engine;
use ferric_integrals::libint_spherical_aux_only;
use ferric_integrals::operator::Operator;
use ferric_integrals::threeindex::coulomb_metric_2c;
use std::sync::{Mutex, PoisonError};

static OVERRIDE: Mutex<()> = Mutex::new(());

/// Run `f` as if the linked libint2 had the limit (or not).
fn with_limit<T>(only: bool, f: impl FnOnce() -> T) -> T {
    let _one_at_a_time = OVERRIDE.lock().unwrap_or_else(PoisonError::into_inner);
    set_spherical_aux_only_for_test(Some(only));
    let out = f();
    set_spherical_aux_only_for_test(None);
    out
}

fn helium() -> Molecule {
    Molecule::parse_xyz("1\n\nHe 0 0 0\n", 0, 1).unwrap()
}

/// cc-pVTZ has a d shell on helium; `pure` sets its type.
fn aux(pure: bool) -> BasisSet {
    let mut set = bundled("cc-pvtz").unwrap();
    for shell in set.shells.get_mut(&2).unwrap() {
        shell.pure = pure && shell.l > 1;
    }
    set
}

/// The outcome of each engine that takes an auxiliary basis.
fn engines(aux: &BasisSet) -> Vec<(&'static str, Result<(), FerricError>)> {
    let mol = helium();
    let obs = PreparedBasis::new(&mol, &bundled("6-31g").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, aux).unwrap();
    let op = Operator::coulomb;
    vec![
        ("3c", Engine::new_3center(op(), &obs, &aux, 0.0).map(drop)),
        ("2c", Engine::new_2center(op(), &aux, 0.0).map(drop)),
        (
            "3c gradient",
            Engine::new_3center_deriv(op(), &obs, &aux, 0.0).map(drop),
        ),
        (
            "2c gradient",
            Engine::new_2center_deriv(op(), &aux, 0.0).map(drop),
        ),
        ("metric", coulomb_metric_2c(op(), &aux).map(drop)),
    ]
}

#[test]
fn a_cartesian_auxiliary_shell_is_refused_before_every_engine() {
    for (what, outcome) in with_limit(true, || engines(&aux(false))) {
        let e = outcome.expect_err(what).to_string();
        for part in [
            SPHERICAL_AUX_ONLY,
            "\"cc-pvtz\"",
            "l = 2",
            "published ferric wheels",
            "bundled fitting basis",
            "conda-forge",
        ] {
            assert!(e.contains(part), "{what}: no {part:?} in {e}");
        }
    }
}

#[test]
fn spherical_sets_pass_and_cartesian_ones_where_the_library_takes_them() {
    for (what, outcome) in with_limit(true, || engines(&aux(true))) {
        outcome.unwrap_or_else(|e| panic!("{what}: {e}"));
    }
    if libint_spherical_aux_only().into_values().any(|only| only) {
        return;
    }
    for (what, outcome) in with_limit(false, || engines(&aux(false))) {
        outcome.unwrap_or_else(|e| panic!("{what}: {e}"));
    }
}

#[test]
fn a_generated_set_is_refused_by_name_only_where_it_cannot_run() {
    let orbital = bundled("6-31g*").unwrap();
    let make = |z| generate_auxiliary(&orbital, &[z], Kind::Accd, 1e-5);
    let e = with_limit(true, || make(8)).unwrap_err().to_string();
    assert!(
        e.contains(SPHERICAL_AUX_ONLY) && e.contains("accd(6-31g*,1e-5)"),
        "{e}"
    );
    with_limit(false, || make(8)).unwrap();
    // Products of s shells are s shells.
    with_limit(true, || make(1)).unwrap();
}

/// An angular momentum the library lacks is an error, not an abort, for the
/// value engines too.
#[test]
fn an_auxiliary_shell_above_the_library_limit_is_refused() {
    let limit = ferric_integrals::capability::max_auxiliary_l();
    let mut set = aux(true);
    let shells = set.shells.get_mut(&2).unwrap();
    let mut high = shells.last().unwrap().clone();
    high.l = limit + 1;
    shells.push(high);
    for (what, outcome) in with_limit(false, || engines(&set)) {
        let e = outcome.expect_err(what).to_string();
        assert!(e.contains(&format!("l = {}", limit + 1)), "{what}: {e}");
    }
}
