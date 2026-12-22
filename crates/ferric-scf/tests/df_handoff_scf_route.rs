//! A geometry task's RI-JK SCF takes the route of an energy run, hand-off or
//! not, and its gradient certifies a full-rank metric without `eigh`.
//!
//! Before 2026-12-05 an installed hand-off (`ferric_scf::raw_handoff`) made
//! DF-K diagonalise its metric so the gradient could reuse the `eigh`, which
//! also declined the pair-major RI-JK route (it needs the Cholesky factor):
//! a different, slower SCF (MEASURED n-octane/cc-pVDZ RI-MP2: +0.4 s fitter
//! set-up, +0.3 s J/K builds per SCF). Now:
//!
//! * `scf_with_a_handoff_is_the_scf_without_one_bitwise`: RHF and UHF RI-JK
//!   with and without a hand-off take the same number of pair-major set-ups
//!   (at least one: reachability) and converge to the same energy, density
//!   and Fock bits. Mutation seen to fail (2026-12-05): `attempts_cholesky`
//!   declining while a hand-off captures the metric (the old gate): the
//!   pair-major count differs (water RHF: 1 without, 0 with).
//! * `certified_metric_gradient_is_the_eigh_decided_one_bitwise`: the DF-JK
//!   gradient with the shifted-Cholesky certificate computes no `eigh` and is
//!   bit for bit the gradient whose `eigh` decided the same full-rank route
//!   (`FERRIC_DFK_METRIC=eigh`); both take the Cholesky route. Mutation seen
//!   to fail (2026-12-05): a certified metric sent to the eigenbasis route
//!   (`keeps_every_mode` false for it) fails on the `eigh` counter (it then
//!   diagonalises, 1 vs 0).

use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_gradient::{
    dfg_cholesky_routes_for_test, dfg_metric_certified_for_test, dfg_metric_eighs_computed_for_test,
};
use ferric_scf::df_pair::pair_major_count_for_test;
use ferric_scf::gradient::restricted_scf_gradient;
use ferric_scf::raw_handoff::with_fresh_handoff;
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_testkit::molecules::water_xyz;
use ndarray::Array2;

const AUX: &str = "def2-universal-jkfit";

fn rijk_geometry_config() -> RhfConfig {
    RhfConfig::default()
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .for_geometry_task()
}

struct Setup {
    mol: Molecule,
    bs: ferric_core::basis::BasisSet,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
}

fn setup(mol: Molecule) -> Setup {
    let bs = ferric_core::basis::bundled("cc-pvdz").expect("basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).expect("schwarz");
    Setup {
        mol,
        bs,
        prep,
        bounds,
    }
}

/// The SCF and how many pair-major set-ups it took.
fn scf(s: &Setup, open: bool, cfg: &RhfConfig) -> (ScfResult, usize) {
    let ctx = ParallelContext::default();
    let before = pair_major_count_for_test();
    let res = if open {
        solve_uhf(&ctx, &s.mol, &s.prep, &s.bounds, cfg)
    } else {
        solve_rhf(&ctx, &s.mol, &s.prep, Operator::coulomb(), &s.bounds, cfg)
    }
    .expect("SCF");
    assert!(res.converged, "SCF did not converge");
    (res, pair_major_count_for_test() - before)
}

fn bits(a: &Array2<f64>) -> Vec<u64> {
    a.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn scf_with_a_handoff_is_the_scf_without_one_bitwise() {
    let oh = "2\nOH\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n";
    for (s, open) in [
        (setup(water_xyz()), false),
        (setup(Molecule::parse_xyz(oh, 0, 2).expect("OH")), true),
    ] {
        let base = rijk_geometry_config();
        let (plain, n_plain) = scf(&s, open, &base);
        let (handed, n_handed) = scf(&s, open, &with_fresh_handoff(&base));
        assert!(
            n_plain >= 1,
            "the pair-major route was not taken (open {open})"
        );
        assert_eq!(
            n_plain, n_handed,
            "the hand-off changed the route (open {open})"
        );
        assert_eq!(plain.energy.to_bits(), handed.energy.to_bits(), "energy");
        assert_eq!(
            bits(plain.density_total()),
            bits(handed.density_total()),
            "density"
        );
        assert_eq!(bits(&plain.fock_alpha), bits(&handed.fock_alpha), "Fock");
        if open {
            assert_eq!(
                bits(plain.fock_beta.as_ref().unwrap()),
                bits(handed.fock_beta.as_ref().unwrap()),
                "beta Fock"
            );
        }
    }
}

#[test]
fn certified_metric_gradient_is_the_eigh_decided_one_bitwise() {
    let s = setup(water_xyz());
    let cfg = rijk_geometry_config();
    let (res, _) = scf(&s, false, &cfg);
    let op = Operator::coulomb();
    let grad = || {
        restricted_scf_gradient(&s.mol, &s.prep, &s.bs, op, &s.bounds, &cfg, &res)
            .expect("gradient")
    };
    let counters = || {
        (
            dfg_metric_certified_for_test(),
            dfg_metric_eighs_computed_for_test(),
            dfg_cholesky_routes_for_test(),
        )
    };

    let c0 = counters();
    let g_cert = grad();
    let c1 = counters();
    assert_eq!(c1.0 - c0.0, 1, "the metric was not certified");
    assert_eq!(c1.1 - c0.1, 0, "a certified metric was diagonalised");
    assert_eq!(
        c1.2 - c0.2,
        1,
        "the certified metric missed the Cholesky route"
    );

    let g_eigh = {
        let _eigh = ferric_scf::df_k::override_dfk_metric_for_test(
            ferric_scf::df_k::DfkMetricSetting::Eigh,
        );
        grad()
    };
    let c2 = counters();
    assert_eq!(c2.0 - c1.0, 0, "certified under FERRIC_DFK_METRIC=eigh");
    assert_eq!(c2.1 - c1.1, 1, "the eigh-decided gradient computed no eigh");
    assert_eq!(
        c2.2 - c1.2,
        1,
        "the eigh-decided gradient missed the Cholesky route"
    );

    assert!(
        g_cert.iter().any(|v| v.abs() > 1e-3),
        "vacuous: ~zero gradient"
    );
    assert_eq!(bits(&g_cert), bits(&g_eigh));
}
