//! Local RI-K on the pair-major tensor (`ferric_scf::df_pair::local`): the
//! occupied factor replaced by the pivoted Cholesky factor of the density.
//!
//! * The pivoted Cholesky factor reproduces `C Cᵀ` and stops at its rank.
//! * Untruncated (`τ = σ = 0`), the local K is the dense K to reassociation,
//!   on plain and on column-rotated shells.
//! * The local K is bit-identical across rayon thread counts.
//! * The auto gate keeps the dense path for one water and takes the local
//!   route on a water chain with a short-ranged factor.
//! * At the default thresholds, RHF and UHF (doublet cation) Hartree-Fock
//!   energies on a six-water chain match the dense route to 1e-8 Ha.
//!
//! The SCF tests set `FERRIC_RI_K_LOCAL` in the process environment (the SCF
//! may build K on rayon workers, which do not see a thread override), so
//! they are serialized under a mutex and always restore the variable.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_pair::local::{
    override_local_k_for_test, override_local_screen_for_test, override_local_thresh_for_test,
    pivoted_cholesky_of_factor, LocalMode,
};
use ferric_scf::df_pair::PairMajor;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::{solve_uhf, UhfConfig};
use ndarray::Array2;
use std::sync::Mutex;

const AUX: &str = "def2-universal-jkfit";

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// A linear chain of `nw` waters, 2.85 Å apart (the benchmark geometry).
fn chain(nw: usize) -> String {
    let mut s = format!("{}\nwater chain\n", 3 * nw);
    for k in 0..nw {
        let x = 2.85 * k as f64;
        s += &format!(
            "O {x:.6} 0 0\nH {:.6} 0 0\nH {:.6} 0.926627 0\n",
            x + 0.9572,
            x - 0.239987
        );
    }
    s
}

fn tensor(xyz: &str, name: &str, rotated: bool) -> (PairMajor, usize) {
    use ferric_integrals::contraction_rotation::RotationLevel;
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let op = Operator::coulomb();
    let v = ferric_integrals::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
    let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
    let q = ferric_integrals::three_index_source::pair_screen::aux_schwarz_max(&v);
    let level = rotated.then_some(RotationLevel::Ogc);
    let t = PairMajor::build(op, &obs, &dfbs, &linv, (q, 1e-12), level, usize::MAX)
        .unwrap()
        .expect("fits an unbounded budget");
    let n = t.nao();
    (t, n)
}

/// A deterministic factor with mixed signs, decaying away from a centre per
/// column (over `width` functions) so it has the banded shape of a local
/// density factor.
fn banded_factor(n: usize, m: usize, width: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, m), |(i, j)| {
        let centre = (j * n) / m;
        let d = (i as f64 - centre as f64).abs() / width;
        let x = ((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45;
        x * (-d).exp()
    })
}

fn k_with(t: &PairMajor, c: &Array2<f64>, mode: LocalMode, tau: f64, sigma: f64) -> Array2<f64> {
    let _m = override_local_k_for_test(mode);
    let _t = override_local_thresh_for_test(tau);
    let _s = override_local_screen_for_test(sigma);
    let n = t.nao();
    let mut k = Array2::<f64>::zeros((n, n));
    t.build_k_occ(c, &mut k).unwrap();
    k
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

/// Catches a wrong update of the remaining diagonal, a pivot taken twice, a
/// missing scale, and a factor that runs past the rank (a duplicated column
/// leaves rank m − 1).
#[test]
fn the_pivoted_cholesky_factor_reproduces_the_density_and_stops_at_its_rank() {
    let n = 40;
    let mut c = banded_factor(n, 7, 12.0);
    let (l, piv) = pivoted_cholesky_of_factor(&c);
    let p = c.dot(&c.t());
    let scale = max_abs(&p);
    assert_eq!(l.ncols(), 7);
    let err = max_abs(&(l.dot(&l.t()) - &p));
    assert!(err <= 1e-13 * scale, "L Lᵀ misses C Cᵀ by {err:e}");
    let mut seen = piv.clone();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), piv.len(), "a pivot was taken twice");
    for (k, &q) in piv.iter().enumerate() {
        for j in k + 1..l.ncols() {
            assert_eq!(l[(q, j)], 0.0, "column {j} not zero at earlier pivot {q}");
        }
    }
    let col = c.column(2).to_owned();
    c.column_mut(5).assign(&col);
    let (l, _) = pivoted_cholesky_of_factor(&c);
    assert_eq!(l.ncols(), 6, "rank-deficient factor");
    let p = c.dot(&c.t());
    let err = max_abs(&(l.dot(&l.t()) - &p));
    assert!(
        err <= 1e-12 * max_abs(&p),
        "rank-deficient L Lᵀ off by {err:e}"
    );
}

/// Untruncated, the local route sums exactly the dense route's terms in
/// another order. Catches a dropped or doubled group, a column range that
/// misses partners, a wrong scatter of a group's triangle, and a missing
/// rotation (cc-pVDZ shells rotate).
#[test]
fn an_untruncated_local_k_is_the_dense_k() {
    for (name, rotated) in [("def2-svp", false), ("cc-pvdz", true)] {
        let (t, n) = tensor(&chain(4), name, rotated);
        assert_eq!(t.is_rotated(), rotated, "{name}: rotation");
        let c = banded_factor(n, 20, 12.0);
        let dense = k_with(&t, &c, LocalMode::Off, 0.0, 0.0);
        let local = k_with(&t, &c, LocalMode::On, 0.0, 0.0);
        let big = max_abs(&dense);
        let diff = max_abs(&(&local - &dense));
        assert!(big > 1e-3, "{name}: K must not be ~zero");
        assert!(
            diff <= 1e-12 * big,
            "{name}: local K off by {diff:e} (max |K| {big:e})"
        );
        assert!(
            local.iter().zip(local.t().iter()).all(|(a, b)| a == b),
            "{name}: local K not exactly symmetric"
        );
    }
}

/// Every group's work is one serial chain of BLAS calls and the partials
/// are folded in group order, so the thread count cannot change K.
#[test]
fn the_local_k_is_bit_identical_across_thread_counts() {
    let (t, n) = tensor(&chain(4), "def2-svp", false);
    let c = banded_factor(n, 20, 12.0);
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| k_with(&t, &c, LocalMode::On, 1e-7, 1e-5))
    };
    let (a, b) = (run(1), run(3));
    assert!(
        a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "local K differs between 1 and 3 threads"
    );
}

/// The groups' partials are batched under the reduction budget and folded in
/// group order, so a budget that holds one group at a time gives the same K
/// bit for bit as an ample one.
#[test]
fn the_local_k_does_not_depend_on_the_reduction_budget() {
    let (t, n) = tensor(&chain(4), "def2-svp", false);
    let c = banded_factor(n, 40, 6.0);
    let _m = override_local_k_for_test(LocalMode::On);
    let run = |band| {
        let mut k = Array2::<f64>::zeros((n, n));
        t.build_k_occ_banded(&c, &mut k, band).unwrap();
        k
    };
    let _t = override_local_thresh_for_test(ferric_scf::df_pair::local::LOCAL_THRESH);
    let _s = override_local_screen_for_test(ferric_scf::df_pair::local::LOCAL_SCREEN);
    let (ample, tight) = (run(usize::MAX / 4), run(1));
    assert!(
        ample
            .iter()
            .zip(tight.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "local K moved with the reduction budget"
    );
}

/// With the route off, its thresholds are never read: a malformed one must
/// not fail a dense K build.
#[test]
fn a_malformed_threshold_does_not_fail_a_run_with_the_route_off() {
    let (t, n) = tensor(&chain(1), "def2-svp", false);
    let c = banded_factor(n, 5, 3.0);
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("FERRIC_RI_K_LOCAL_THRESH", "not-a-number");
    std::env::set_var("FERRIC_RI_K_LOCAL_SCREEN", "-1");
    let r = {
        let _m = override_local_k_for_test(LocalMode::Off);
        let mut k = Array2::<f64>::zeros((n, n));
        t.build_k_occ(&c, &mut k)
    };
    let on = {
        let _m = override_local_k_for_test(LocalMode::On);
        let mut k = Array2::<f64>::zeros((n, n));
        t.build_k_occ(&c, &mut k)
    };
    std::env::remove_var("FERRIC_RI_K_LOCAL_THRESH");
    std::env::remove_var("FERRIC_RI_K_LOCAL_SCREEN");
    assert!(r.is_ok(), "off: {r:?}");
    assert!(on.is_err(), "on must report the malformed threshold");
}

/// The cost gate: one water's supports cover the molecule, so auto keeps
/// the dense path; a twelve-water chain's (factor decaying over 3
/// functions) do not.
#[test]
fn the_auto_gate_keeps_dense_for_one_water_and_goes_local_on_a_chain() {
    let _m = override_local_k_for_test(LocalMode::Auto);
    // The default thresholds as overrides, so a sibling test's environment
    // is never read.
    let _t = override_local_thresh_for_test(ferric_scf::df_pair::local::LOCAL_THRESH);
    let _s = override_local_screen_for_test(ferric_scf::df_pair::local::LOCAL_SCREEN);
    let (t, n) = tensor(&chain(1), "def2-svp", false);
    assert!(!t
        .local_route_taken_for_test(&banded_factor(n, 5, 3.0))
        .unwrap());
    let (t, n) = tensor(&chain(12), "def2-svp", false);
    assert!(t
        .local_route_taken_for_test(&banded_factor(n, 60, 3.0))
        .unwrap());
}

fn energy_or_plateau(r: Result<ferric_scf::ScfResult, FerricError>) -> f64 {
    match r {
        Ok(res) => res.energy,
        Err(FerricError::ScfConvergence { last_energy, .. }) => last_energy,
        Err(e) => panic!("unexpected SCF error: {e:?}"),
    }
}

fn with_env<R>(value: &str, f: impl FnOnce() -> R) -> R {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("FERRIC_RI_K_LOCAL", value);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::env::remove_var("FERRIC_RI_K_LOCAL");
    r.unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// SCF energies at the default thresholds against the dense route: RHF on a
/// six-water chain and UHF on its doublet cation (two spin factors, the β one
/// of different rank). Bar 1e-8 Ha: the measured gap is ~1e-10 (the dropped
/// factor elements and columns), and an error in either channel's K is mHa.
#[test]
fn local_rhf_and_uhf_energies_match_the_dense_route() {
    let xyz = chain(6);
    let op = Operator::coulomb();
    let aux = || ferric_scf::options::AuxBasis::parse(AUX).unwrap();
    let ctx = ParallelContext::default();
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let rcfg = RhfConfig::default()
        .with_energy_conv(1e-3)
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_df_j_aux(aux())
        .with_df_k_aux(aux());
    let rhf = |m| {
        with_env(m, || {
            energy_or_plateau(solve_rhf(&ctx, &mol, &prep, op, &bounds, &rcfg))
        })
    };
    let (e_dense, e_local) = (rhf("off"), rhf("on"));
    assert!(
        (e_dense - e_local).abs() <= 1e-8,
        "RHF: local {e_local} vs dense {e_dense}"
    );
    let cation = Molecule::parse_xyz(&xyz, 1, 2).unwrap();
    let prep = PreparedBasis::new(&cation, &basis::bundled("def2-svp").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ucfg = UhfConfig::default()
        .with_energy_conv(1e-3)
        .with_density_conv(1e-8)
        .with_max_iter(300)
        .with_df_j_aux(aux())
        .with_df_k_aux(aux());
    let uhf = |m| {
        with_env(m, || {
            energy_or_plateau(solve_uhf(&ctx, &cation, &prep, &bounds, &ucfg))
        })
    };
    let (e_dense, e_local) = (uhf("off"), uhf("on"));
    assert!(
        (e_dense - e_local).abs() <= 1e-8,
        "UHF: local {e_local} vs dense {e_dense}"
    );
}
