//! Every builder whose shell-pair list is a
//! `ferric_integrals::shell_pairs::ShellPairSet` against the same builder with
//! nothing screened.
//!
//! The reference is each builder at threshold 0, which keeps every pair, so
//! the check is numerical and machine-independent.
//!
//! # The bar
//!
//! A screen at threshold `t` drops only integrals bounded by `t`, and every
//! element of J or K sums integrals times density elements, so what it loses
//! per element is at most `t * sum|D|`. The four-index builders carry a
//! rounding floor on top (`ROUNDING`), since their `t` is near it.
//!
//! Butane in def2-SVP is long enough that the screens drop pairs; the last
//! assertion checks that they did.

use ferric_core::basis;
use ferric_core::gpu::DeviceSite;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_j::{DfJ, RiJPrecision};
use ferric_scf::df_k::DfK;
use ferric_scf::direct_j::DirectJ;
use ferric_scf::direct_jk::DirectJK;
use ferric_scf::direct_k::DirectK;
use ferric_scf::fock::{JBuilder, KBuilder};
use ferric_scf::link_k::LinkK;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::split_rij::SplitRiJ;
use ndarray::Array2;

const AUX: &str = "def2-universal-jkfit";

/// Absolute rounding floor of one J/K element summed in a different order.
const ROUNDING: f64 = 1e-12;

fn max_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0, |m, (x, y)| f64::max(m, (x - y).abs()))
}

#[test]
fn screened_builders_match_their_unscreened_builds() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let n = obs.nbasis();
    let mem = 1usize << 32;
    let mut cfg = RhfConfig::default();
    cfg.eri = ferric_scf::incore_jk::EriMode::Direct;
    let r = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(r.converged);
    let d = r.density_r().clone();
    let d_sum: f64 = d.iter().map(|x| x.abs()).sum();

    let zeros = || Array2::<f64>::zeros((n, n));
    let direct_jk = |t: f64| {
        let (mut j, mut k) = (zeros(), zeros());
        DirectJK::new(&ctx, &obs, &bounds, t, mem)
            .build(&d, &mut j, &mut k)
            .unwrap();
        (j, k)
    };
    let direct_j = |t: f64| {
        let mut j = zeros();
        DirectJ::new(&ctx, &obs, &bounds, t, mem)
            .build(&d, &mut j)
            .unwrap();
        j
    };
    let direct_k = |t: f64| {
        let mut k = zeros();
        DirectK::new(&ctx, &obs, &bounds, t, mem)
            .build(&d, &mut k)
            .unwrap();
        k
    };
    let link_k = |t: f64| {
        let mut k = zeros();
        LinkK::new(&ctx, &obs, &bounds, op, t, mem)
            .build(&d, &mut k)
            .unwrap();
        k
    };
    let ri_j = |t: f64| {
        let mut j = zeros();
        DfJ::new_for_jk(
            op,
            &mol,
            &obs,
            &dfbs,
            usize::MAX / 4,
            None,
            t,
            RiJPrecision::F64,
            DeviceSite::plain(n),
        )
        .unwrap()
        .build(&d, &mut j)
        .unwrap();
        j
    };
    let df_k_pair = |t: f64| {
        let mut k = zeros();
        let _pair = ferric_scf::df_pair::override_pair_layout_for_test(true);
        DfK::pair_major_for_test(op, (&obs, &dfbs), t)
            .unwrap()
            .expect("the pair-major route declined")
            .build(&d, &mut k)
            .unwrap();
        k
    };
    let split_j = |t: f64| {
        let mut j = zeros();
        SplitRiJ::new(op, &obs, &dfbs, t)
            .unwrap()
            .build(&d, &mut j)
            .unwrap();
        j
    };

    let (j_full, k_full) = direct_jk(0.0);
    let (j12, k12) = direct_jk(1e-12);
    let checks = [
        ("direct_jk J", 1e-12, max_diff(&j12, &j_full)),
        ("direct_jk K", 1e-12, max_diff(&k12, &k_full)),
        ("direct_j", 1e-12, max_diff(&direct_j(1e-12), &j_full)),
        ("direct_k", 1e-12, max_diff(&direct_k(1e-12), &k_full)),
        ("link_k", 1e-10, max_diff(&link_k(1e-10), &k_full)),
        ("ri_j", 1e-8, max_diff(&ri_j(1e-8), &ri_j(0.0))),
        (
            "df_k pair",
            1e-8,
            max_diff(&df_k_pair(1e-8), &df_k_pair(0.0)),
        ),
        ("split_ri_j", 1e-8, max_diff(&split_j(1e-8), &split_j(0.0))),
    ];
    for (name, t, err) in checks {
        let bar = t * d_sum + ROUNDING;
        eprintln!("{name}: max error {err:.2e}, bar {bar:.2e} (t = {t:.0e})");
        assert!(err <= bar, "{name}: error {err:e} above {bar:e}");
    }
    // Reachability: with no pair dropped the comparisons would be vacuous.
    for (name, _, err) in &checks[4..] {
        assert!(*err > 0.0, "{name}: the screen dropped nothing");
    }
}
