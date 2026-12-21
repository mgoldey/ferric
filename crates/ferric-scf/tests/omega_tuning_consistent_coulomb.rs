//! Both states of an ω-tuning evaluation must use the SAME Coulomb treatment.
//!
//! The cation is range-separated UKS, and `solve_uhf` takes no auto-default
//! aux basis; `solve_rhf` auto-selects RI-J for a functional when `df_j_aux`
//! is unset. With no resolution, the neutral ran RI-J and the cation exact J,
//! so the ΔSCF IP carried the neutral's fitting error (2.3e-5 to 2.8e-5 Ha for
//! ωB97X-V/def2-SVP H2O, ~1.4e-4 Bohr⁻¹ in ω*). `state_scf_config` therefore
//! resolves an unset `df_j_aux` to exact J; a named aux basis reaches both
//! solvers, which fit J on it for ω > 0 as for any functional.
//!
//! The end-to-end test carries its own negative control: the unresolved
//! default config must give DIFFERENT routes, so the equality it asserts for
//! the resolved config is not vacuous.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::omega_tuning::{state_scf_config, OmegaTuneConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;

const FUNCTIONAL: &str = "wB97X-V";

fn cfg_with(df_j_aux: Option<&str>) -> OmegaTuneConfig {
    OmegaTuneConfig {
        functional: FUNCTIONAL.into(),
        scf: {
            let mut c = RhfConfig::default();
            c.df_j_aux = df_j_aux.map(|a| ferric_scf::options::AuxBasis::parse(a).unwrap());
            c
        },
        ..Default::default()
    }
}

#[test]
fn unset_resolves_to_exact_j_and_a_named_aux_passes_through() {
    let unset = state_scf_config(&cfg_with(None), 0.4).expect("unset is accepted");
    assert_eq!(
        unset
            .df_j_aux
            .as_ref()
            .map(ferric_scf::options::AuxBasis::label),
        Some(""),
        "unset must resolve to exact J"
    );
    assert_eq!(unset.xc_omega, Some(0.4));
    assert_eq!(
        state_scf_config(&cfg_with(Some("")), 0.4)
            .expect("explicit exact J is accepted")
            .df_j_aux
            .as_ref()
            .map(ferric_scf::options::AuxBasis::label),
        Some(""),
        "explicit exact J must pass through"
    );
    assert_eq!(
        state_scf_config(&cfg_with(Some("cc-pvtz-jkfit")), 0.4)
            .expect("a named aux reaches both states")
            .df_j_aux
            .as_ref()
            .map(ferric_scf::options::AuxBasis::label),
        Some("cc-pvtz-jkfit"),
    );
}

fn j_route(r: &ScfResult) -> Option<String> {
    r.df_jk
        .as_ref()
        .and_then(|d| d.j_aux.as_ref().map(|f| f.label().to_string()))
}

/// End to end on water/STO-3G, ωB97X-V at ω = 0.4: the neutral RKS and the
/// cation UKS record the same J route (exact J) under the resolved config,
/// and different routes under the unresolved one.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn neutral_and_cation_run_the_same_coulomb_route() {
    let ctx = ParallelContext::default();
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0.000000 0.000000 0.117300\n\
         H 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200\n",
        0,
        1,
    )
    .unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let mut cation = mol.clone();
    cation.charge += 1;
    cation.multiplicity = 2;

    let resolved = state_scf_config(&cfg_with(None), 0.4).unwrap();
    let neutral = solve_rhf(&ctx, &mol, &prep, op, &bounds, &resolved).unwrap();
    let cat = solve_uhf(&ctx, &cation, &prep, &bounds, &resolved).unwrap();
    assert!(neutral.converged && cat.converged);
    assert_eq!(
        j_route(&neutral),
        j_route(&cat),
        "neutral and cation J routes differ"
    );
    assert!(j_route(&neutral).is_none(), "the resolved route is exact J");

    // A named aux: both states fit J on it (the RSH cation included).
    let named = state_scf_config(&cfg_with(Some("def2-universal-jkfit")), 0.4).unwrap();
    let neutral_ri = solve_rhf(&ctx, &mol, &prep, op, &bounds, &named).unwrap();
    let cat_ri = solve_uhf(&ctx, &cation, &prep, &bounds, &named).unwrap();
    assert_eq!(
        j_route(&neutral_ri).as_deref(),
        Some("def2-universal-jkfit")
    );
    assert_eq!(
        j_route(&cat_ri),
        j_route(&neutral_ri),
        "named aux: J routes differ"
    );

    // Negative control: the same config with df_j_aux left unresolved.
    let mut unresolved = resolved;
    unresolved.df_j_aux = None;
    let neutral_raw = solve_rhf(&ctx, &mol, &prep, op, &bounds, &unresolved).unwrap();
    let cat_raw = solve_uhf(&ctx, &cation, &prep, &bounds, &unresolved).unwrap();
    assert_ne!(
        j_route(&neutral_raw),
        j_route(&cat_raw),
        "control: unresolved, the neutral auto-selects RI-J and the RSH cation \
         stays exact, so the routes must differ -- if they do not, the equality \
         above is not testing anything"
    );
}
