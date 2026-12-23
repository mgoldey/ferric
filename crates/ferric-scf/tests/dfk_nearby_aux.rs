//! RI-K with nearby auxiliary fits (`ferric_scf::df_k_nearby`) against the
//! dense, globally fitted K of the pair-major tensor.
//!
//! * With domains that cover the molecule, the nearby K is the dense K.
//! * Below that, `K_dense − K` is positive semidefinite, `K` is too, and the
//!   exchange energy lost stays within the tolerance.
//! * K is bit-identical across rayon thread counts, and the same to rounding
//!   whatever memory it may keep.
//! * RHF and UHF energies on a water chain lie above the dense ones by at
//!   most the tolerance, and a compact cluster keeps the global fit.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_k_nearby::{resolve_nearby_tol, NearbyK};
use ferric_scf::df_pair::local::{
    override_local_force_for_test, override_local_tol_for_test,
    override_local_untruncated_for_test, pivoted_cholesky_of_factor,
};
use ferric_scf::df_pair::PairMajor;
use ferric_scf::options::AuxBasis;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ndarray::Array2;
use ndarray_linalg::{Eigh, UPLO};

const AUX: &str = "def2-universal-jkfit";
const SPACING: f64 = 2.85;

fn waters(at: impl Iterator<Item = [f64; 3]>) -> String {
    let atoms: Vec<String> = at
        .map(|[x, y, z]| {
            format!(
                "O {x:.6} {y:.6} {z:.6}\nH {:.6} {y:.6} {z:.6}\nH {:.6} {:.6} {z:.6}\n",
                x + 0.9572,
                x - 0.239987,
                y + 0.926627
            )
        })
        .collect();
    format!("{}\n\n{}", 3 * atoms.len(), atoms.concat())
}

fn chain(nw: usize) -> String {
    waters((0..nw).map(|k| [SPACING * k as f64, 0.0, 0.0]))
}

struct System {
    obs: PreparedBasis,
    dfbs: PreparedBasis,
}

fn system(xyz: &str) -> System {
    system_of(xyz, 1)
}

fn system_of(xyz: &str, multiplicity: usize) -> System {
    let mol = Molecule::parse_xyz(xyz, 0, multiplicity as _).unwrap();
    System {
        obs: PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap(),
        dfbs: PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap(),
    }
}

/// The dense K of the global fit (no pair screened), whatever
/// `FERRIC_RI_K_LOCAL` this process inherited.
fn dense_k(s: &System, c: &Array2<f64>) -> Array2<f64> {
    let _t = override_local_tol_for_test(None);
    let op = Operator::coulomb();
    let v = ferric_integrals::threeindex::coulomb_metric_2c(op, &s.dfbs).unwrap();
    let linv = ferric_core::linalg::cholesky_inverse_lower(&v).unwrap();
    let t = PairMajor::build(op, &s.obs, &s.dfbs, &linv, (1.0, 0.0), None, usize::MAX)
        .unwrap()
        .expect("fits an unbounded budget");
    let mut k = Array2::zeros((t.nao(), t.nao()));
    t.build_k_occ(c, &mut k).unwrap();
    k
}

fn nearby(s: &System, tol: f64, budget: usize) -> NearbyK {
    NearbyK::new(Operator::coulomb(), &s.obs, &s.dfbs, 0.0, tol, budget).unwrap()
}

/// K of the `builds`-th build (the radius settles over the first ones).
fn nearby_k(k: &mut NearbyK, c: &Array2<f64>, builds: usize) -> Array2<f64> {
    let mut out = Array2::zeros((k.nao(), k.nao()));
    for _ in 0..builds {
        k.build_k_occ(c, &mut out).unwrap();
    }
    out
}

/// A factor of `m` columns, column `j` decaying over `width` functions from
/// its centre: the shape of a local density factor, of any sign.
fn banded_factor(n: usize, m: usize, width: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, m), |(i, j)| {
        let d = (i as f64 - ((j * n) / m) as f64).abs() / width;
        (((i * 7 + j * 13 + 3) % 17) as f64 / 17.0 - 0.45) * (-d).exp() * 0.5
    })
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

fn trace(p: &Array2<f64>, k: &Array2<f64>) -> f64 {
    p.iter().zip(k.iter()).map(|(a, b)| a * b).sum()
}

fn bits_equal(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Catches a wrong metric block, a row scattered to another atom's place, a
/// transposed pair block (`a < b` reads the mirror), a missed partner, and a
/// band whose rows are left out of the reduction: any of them breaks the
/// identity with the dense K, which holds to rounding once every domain is
/// the whole molecule and nothing is truncated.
#[test]
fn with_whole_molecule_domains_the_nearby_k_is_the_dense_k() {
    let s = system(&chain(3));
    let c = banded_factor(s.obs.nbasis(), 15, 12.0);
    let dense = dense_k(&s, &c);
    let mut k = nearby(&s, 1e-13, usize::MAX);
    let got = nearby_k(&mut k, &c, 1);
    assert_eq!(k.report().max_aux, k.naux(), "domains cover the chain");
    assert_eq!(k.report().fit_error, 0.0);
    let (big, diff) = (max_abs(&dense), max_abs(&(&got - &dense)));
    assert!(big > 1e-3, "vacuous K");
    assert!(diff <= 1e-11 * big, "off by {diff:e} (largest {big:e})");
}

/// The structure the module relies on: with the density factor whole, the fit
/// error is a projection residual, so `K_dense − K` and `K` have no negative
/// eigenvalue however small the domains are.
#[test]
fn a_smaller_domain_only_removes_exchange() {
    let s = system(&chain(10));
    let c = banded_factor(s.obs.nbasis(), 50, 5.0);
    let p = c.dot(&c.t());
    let dense = dense_k(&s, &c);
    let lowest = |m: &Array2<f64>| m.eigh(UPLO::Lower).unwrap().0[0];
    let _x = override_local_untruncated_for_test(true);
    let mut k = nearby(&s, 1e-3, usize::MAX);
    let got = nearby_k(&mut k, &c, 3);
    let (r, noise) = (k.report(), 1e-12 * max_abs(&dense));
    assert!(r.max_aux < k.naux() && r.factor_bound < 1e-12, "{r:?}");
    let left = &dense - &got;
    let lost = trace(&p, &left);
    assert!(lost > 1e-7 && lost <= 5e-4, "lost {lost:e}, {r:?}");
    assert!(lowest(&got) >= -noise, "indefinite K");
    let low = lowest(&left);
    assert!(
        low >= -noise,
        "K exceeds the global fit: {low:e}, noise {noise:e}"
    );
}

/// The energy lost is within the tolerance, and within the two parts the
/// report names.
#[test]
fn the_exchange_lost_stays_within_the_tolerance() {
    let s = system(&chain(10));
    let c = banded_factor(s.obs.nbasis(), 50, 5.0);
    let p = c.dot(&c.t());
    let dense = dense_k(&s, &c);
    let mut smaller = 0;
    for tol in [1e-3, 1e-4, 1e-5, 1e-6] {
        let mut k = nearby(&s, tol, usize::MAX);
        let got = nearby_k(&mut k, &c, 3);
        let r = k.report();
        let lost = trace(&p, &(&dense - &got));
        assert!(
            r.factor_bound <= 0.5 * tol && r.fit_error <= 0.5 * tol,
            "tol {tol:e}: {r:?}"
        );
        assert!(
            lost <= r.fit_error + r.factor_bound && lost >= -r.factor_bound,
            "tol {tol:e}: lost {lost:e}, {r:?}"
        );
        smaller += usize::from(r.max_aux < k.naux());
    }
    assert!(smaller >= 3, "domains must be smaller than the molecule");
}

/// A factor whose columns differ by 2^24 in scale: the pivoted Cholesky factor
/// stops after the first, and the density it misses must be in the bound or be
/// put back.
#[test]
fn density_the_cholesky_factor_misses_is_not_lost() {
    let s = system(&chain(2));
    let mut c = Array2::<f64>::zeros((s.obs.nbasis(), 2));
    c[(1, 0)] = 4096.0;
    c[(2, 1)] = 1.0 / 4096.0;
    assert_eq!(pivoted_cholesky_of_factor(&c).0.ncols(), 1, "stops early");
    let tol = 1e-3;
    let mut k = nearby(&s, tol, usize::MAX);
    let got = nearby_k(&mut k, &c, 1);
    let r = k.report();
    let lost = trace(&c.dot(&c.t()), &(&dense_k(&s, &c) - &got));
    let scale = trace(&c.dot(&c.t()), &got);
    assert!(
        lost.abs() <= r.fit_error + r.factor_bound + 1e-13 * scale && r.factor_bound <= tol,
        "lost {lost:e} of {scale:e}, {r:?}"
    );
}

/// An SCF's builds may be loose while the density moves and only then: a
/// guess that is no projector may, a finished density may not, and neither may
/// a build whose density stands still.
#[test]
fn only_a_moving_density_loosens_the_fit() {
    let s = system(&chain(10));
    let c = banded_factor(s.obs.nbasis(), 50, 5.0);
    let mut k = nearby(&s, 1e-7, usize::MAX).for_scf();
    k.in_scf(true);
    nearby_k(&mut k, &c, 1);
    assert!(k.report().loose, "a guess");
    nearby_k(&mut k, &c, 1);
    let r = k.report();
    assert!(!r.loose && r.fit_error <= 0.5e-7, "standing still: {r:?}");

    // Response builds in between leave the comparison alone and are strict.
    let part = banded_factor(s.obs.nbasis(), 20, 8.0);
    let mut out = Array2::zeros((k.nao(), k.nao()));
    k.in_scf(false);
    for _ in 0..2 {
        k.build_k_occ(&part, &mut out).unwrap();
        assert!(!k.report().loose, "a response density");
    }
    k.in_scf(true);
    nearby_k(&mut k, &c, 1);
    assert!(!k.report().loose, "standing still after a response");

    // S-orthonormal columns: idempotent, as a finished density is.
    let ov = ferric_integrals::oneelectron::overlap(&s.obs);
    let l = ferric_core::linalg::cholesky_inverse_lower(&c.t().dot(&ov).dot(&c)).unwrap();
    let mut k = nearby(&s, 1e-5, usize::MAX).for_scf();
    k.in_scf(true);
    let c = c.dot(&l.t());
    nearby_k(&mut k, &c, 1);
    assert!(!k.report().loose, "a finished density: {:?}", k.report());
    let mut k = nearby(&s, 1e-5, usize::MAX).for_scf();
    k.in_scf(true);
    nearby_k(&mut k, &(&c * 2f64.sqrt()), 1);
    assert!(!k.report().loose, "with its factor 2: {:?}", k.report());
}

/// Every BLAS shape and fold order depends on the input only, so the thread
/// count cannot change K. Integrals and factors formed again in batches (a
/// budget of one byte) have other shapes: the same K to rounding.
#[test]
fn the_nearby_k_does_not_depend_on_threads_or_memory() {
    let s = system(&chain(6));
    let c = banded_factor(s.obs.nbasis(), 30, 6.0);
    let run = |threads: usize, budget: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| nearby_k(&mut nearby(&s, 1e-5, budget), &c, 2))
    };
    let one = run(1, usize::MAX);
    assert!(bits_equal(&one, &run(3, usize::MAX)), "thread count");
    let off = max_abs(&(&run(3, 1) - &one));
    assert!(off <= 1e-12 * max_abs(&one), "one byte: off by {off:e}");
}

/// Two densities in turn, as the spins of an open shell come, the first one
/// moving: its groups keep the domains they began with, so what the memory has
/// no room for (the other spin's metric factors) must not take them along.
#[test]
fn alternating_densities_keep_their_domains_whatever_the_memory() {
    let s = system(&chain(10));
    let n = s.obs.nbasis();
    let b = banded_factor(n, 40, 6.0);
    let run = |first: &Array2<f64>, last: &Array2<f64>, budget: usize| {
        let mut k = nearby(&s, 1e-3, budget);
        for _ in 0..3 {
            nearby_k(&mut k, first, 1);
            nearby_k(&mut k, &b, 1);
        }
        let out = nearby_k(&mut k, last, 1);
        (out, k.report())
    };
    // Changes large enough to put atoms in another distance band.
    for (from, to) in [(5.0, 9.0), (3.0, 4.0)] {
        let (a, moved) = (banded_factor(n, 50, from), banded_factor(n, 50, to));
        let ((all, r), (little, r1)) = (run(&a, &moved, usize::MAX), run(&a, &moved, 1));
        let (fresh, r2) = run(&moved, &moved, usize::MAX);
        assert_eq!((r.radius, r.radius), (r1.radius, r2.radius));
        let other = max_abs(&(&fresh - &all));
        assert!(
            other > 1e-8,
            "vacuous: the domains did not move ({other:e})"
        );
        let off = max_abs(&(&little - &all));
        assert!(
            off <= 1e-12 * max_abs(&all),
            "{from} to {to}: off by {off:e}"
        );
    }
}

/// Metric blocks and factors together stay within their third of the memory
/// charged, whatever the budget; what does not fit is formed where it is read.
#[test]
fn kept_metric_data_stays_within_its_share_of_the_budget() {
    let s = system(&chain(6));
    let c = banded_factor(s.obs.nbasis(), 30, 6.0);
    let run = |budget: usize| {
        let mut k = nearby(&s, 1e-5, budget);
        let m = nearby_k(&mut k, &c, 2);
        (m, k.report())
    };
    let (all, free) = run(usize::MAX);
    for part in [3, 10, 100] {
        let budget = free.fit_bytes / part;
        let (m, r) = run(budget);
        assert!(r.reserved_bytes <= budget, "{r:?}");
        assert!(3 * r.fit_bytes <= r.reserved_bytes, "{r:?}");
        let off = max_abs(&(&m - &all));
        assert!(off <= 1e-12 * max_abs(&all), "1/{part}: off by {off:e}");
    }
}

/// Two chains 60 Å apart: the exchange lost is the sum of the parts' own, and
/// no domain reaches across. The 33 vectors of a chain do not fill its groups,
/// so a group that took vectors of both chains would show.
#[test]
fn separated_fragments_lose_what_they_lose_alone() {
    let n = 6;
    let at = |k: usize| [SPACING * (k % n) as f64, 60.0 * (k / n) as f64, 0.0];
    let (one, two) = (system(&chain(n)), system(&waters((0..2 * n).map(at))));
    let nao = one.obs.nbasis();
    let c = banded_factor(nao, 33, 6.0);
    let mut cc = Array2::zeros((2 * nao, 66));
    cc.slice_mut(ndarray::s![..nao, ..33]).assign(&c);
    cc.slice_mut(ndarray::s![nao.., 33..]).assign(&c);
    let lost = |s: &System, c: &Array2<f64>, tol: f64| {
        let mut k = nearby(s, tol, usize::MAX);
        let got = nearby_k(&mut k, c, 3);
        let e = trace(&c.dot(&c.t()), &(&dense_k(s, c) - &got));
        (e, k.report())
    };
    let ((e1, r1), (e2, r2)) = (lost(&one, &c, 1e-5), lost(&two, &cc, 2e-5));
    assert!(r2.max_aux <= one.dfbs.nbasis(), "{r2:?}");
    assert_eq!(2 * r1.groups, r2.groups, "a group spans both chains");
    assert_eq!(r1.radius, r2.radius, "same tolerance per fragment");
    assert!((e2 - 2.0 * e1).abs() <= 1e-9, "{e2:e} against twice {e1:e}");
}

/// Energies through the SCF set-up. The energy functional lies above the
/// global fit's for every density, so the converged energy does too; the cap
/// is the tolerance times the exchange fraction (1 here, per spin for UHF).
#[test]
fn hartree_fock_energies_lie_above_the_global_fit_by_at_most_the_tolerance() {
    let xyz = chain(14);
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    let aux = || AuxBasis::parse(AUX).unwrap();
    let base = RhfConfig::default()
        .with_density_conv(1e-7)
        .with_df_j_aux(aux())
        .with_df_k_aux(aux())
        .with_ri_k_local_aux(false);
    let tol = 1e-5;
    let _t = override_local_tol_for_test(None);
    // The chain is shorter than the gate asks for.
    let _f = override_local_force_for_test(true);
    let near = base.clone().with_ri_k_local(tol).with_ri_k_local_aux(true);

    let s = system(&xyz);
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let rhf = |cfg| {
        let r = solve_rhf(&ctx, &mol, &s.obs, op, &bounds, cfg).unwrap();
        assert!(r.converged);
        r.energy
    };
    let de = rhf(&near) - rhf(&base);
    assert!(de > 1e-9 && de <= tol, "RHF: {de:e}");

    // One unpaired electron on a hydrogen atom beyond the chain's end.
    let open = xyz.replacen("42", "43", 1) + "H -3.0 0.0 0.0\n";
    let s = system_of(&open, 2);
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let mol = Molecule::parse_xyz(&open, 0, 2).unwrap();
    let uhf = |cfg| {
        let r = solve_uhf(&ctx, &mol, &s.obs, &bounds, cfg).unwrap();
        assert!(r.converged);
        r.energy
    };
    let de = uhf(&near) - uhf(&base);
    assert!(de > 1e-9 && de <= tol, "UHF: {de:e}");
}

/// The gate reads the geometry only: a chain pays, a compact block and a
/// short chain do not.
#[test]
fn only_extended_molecules_take_the_nearby_fit() {
    let pays = |xyz: &str| nearby(&system(xyz), 1e-6, usize::MAX).pays();
    assert!(pays(&chain(48)));
    assert!(!pays(&chain(16)));
    let block = (0..27).map(|k| [k / 9, k / 3 % 3, k % 3].map(|v| SPACING * v as f64));
    assert!(!pays(&waters(block)));
}

/// A run that will need response K says so, and then keeps the global fit.
#[test]
fn second_order_runs_keep_the_global_fit() {
    let plain = RhfConfig::default();
    assert!(!plain.builds_response_k());
    assert!(plain.clone().with_check_stability(true).builds_response_k());
    let mut newton = plain;
    newton.newton_trigger = 1e-3;
    assert!(newton.builds_response_k());

    let xyz = chain(3);
    let (op, s) = (Operator::coulomb(), system(&xyz));
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let _f = override_local_force_for_test(true);
    let base = newton
        .with_density_conv(1e-7)
        .with_df_j_aux(AuxBasis::parse(AUX).unwrap())
        .with_df_k_aux(AuxBasis::parse(AUX).unwrap())
        .with_ri_k_local(1e-3)
        .with_ri_k_local_aux(false);
    let near = base.clone().with_ri_k_local_aux(true);
    let e = [base, near].map(|cfg| {
        solve_rhf(&ParallelContext::default(), &mol, &s.obs, op, &bounds, &cfg)
            .unwrap()
            .energy
    });
    assert_eq!(e[0].to_bits(), e[1].to_bits(), "{e:?}");
}

/// Off unless asked for, and no tolerance is guessed.
#[test]
fn the_nearby_fit_needs_the_switch_and_a_tolerance() {
    let near = |aux, tol| resolve_nearby_tol(Some(aux), tol);
    assert_eq!(near(false, Some(1e-6)).unwrap(), None);
    assert_eq!(near(true, Some(1e-6)).unwrap(), Some(1e-6));
    let _t = override_local_tol_for_test(None);
    assert!(near(true, None).is_err());
}
