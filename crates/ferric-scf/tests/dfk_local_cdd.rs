//! Local RI-K on the pair-major tensor (`ferric_scf::df_pair::local`): the
//! occupied factor replaced by the pivoted Cholesky factor of the density.
//!
//! * The pivoted Cholesky factor reproduces `C Cᵀ` and stops at its rank.
//! * Untruncated, the local K is the dense K to reassociation, on plain and
//!   on column-rotated shells.
//! * At each tolerance, the measured exchange-energy change `|tr(P ΔK)|` is
//!   within the build's stated bound, and the bound within the tolerance.
//! * The local K is bit-identical across rayon thread counts and reduction
//!   budgets.
//! * The route is off unless a tolerance is set; a bad tolerance is refused.
//! * Separated fragments with a block-diagonal factor get their own groups,
//!   so the pair's local K is each fragment's own on its block.
//! * The route acts at every size, from one water to a chain, within its
//!   bound.
//! * With `ri_k_local = 1e-8`, RHF and UHF (doublet cation) Hartree-Fock
//!   energies on a six-water chain match the dense route to 1e-8 Ha.
//!
//! The tests that read `FERRIC_RI_K_LOCAL` from the process environment are
//! serialized under a mutex and always restore the variable.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_pair::local::{
    override_local_tol_for_test, override_local_untruncated_for_test, pivoted_cholesky_of_factor,
    resolve_local_tol,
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

/// K for factor `c` with the route at `tol` (`None`: off).
fn k_with(t: &PairMajor, c: &Array2<f64>, tol: Option<f64>) -> Array2<f64> {
    let _t = override_local_tol_for_test(tol);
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
        let dense = k_with(&t, &c, None);
        let local = {
            let _x = override_local_untruncated_for_test(true);
            k_with(&t, &c, Some(1e-6))
        };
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

/// The bound is the contract: for every tolerance, `|tr(P (K̃ − K))|` (the
/// RHF exchange-energy change for a unit exchange fraction) is within the
/// build's bound `β`, and `β` within the tolerance. Catches a bound that
/// forgets the dropped columns or the cut elements, and a schedule step
/// taken although its bound is over the tolerance.
#[test]
fn the_exchange_energy_change_is_within_the_bound_and_the_bound_within_the_tolerance() {
    let (t, n) = tensor(&chain(8), "def2-svp", false);
    let c = banded_factor(n, 40, 4.0);
    let p = c.dot(&c.t());
    let dense = k_with(&t, &c, None);
    let mut taken = 0;
    for tol in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8] {
        let bound = t.local_bound_for_test(&c, tol);
        let Some(bound) = bound else { continue };
        taken += 1;
        let local = k_with(&t, &c, Some(tol));
        let de: f64 = (&local - &dense)
            .iter()
            .zip(p.iter())
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            bound <= tol,
            "tol {tol:e}: bound {bound:e} over the tolerance"
        );
        assert!(
            de.abs() <= bound * (1.0 + 1e-9) + 1e-14,
            "tol {tol:e}: |tr(P dK)| {:e} over the bound {bound:e}",
            de.abs()
        );
    }
    assert!(
        taken >= 3,
        "the local route should run at most tolerances ({taken})"
    );
}

/// A factor whose columns span sixteen orders of magnitude: the pivoted
/// Cholesky stops before the small column, so `L Lᵀ` misses part of `C Cᵀ`.
/// Any plan the route accepts must still bound the change, residual
/// included. Catches a bound that covers only the truncation of `L`.
#[test]
fn the_bound_covers_the_part_the_cholesky_factor_leaves_out() {
    // Two orbitals on neighbouring functions of the first oxygen: one large,
    // one 2^24 times smaller, so its pivot falls below the stopping
    // tolerance and only the large one is kept. The truncation part of the
    // bound is then ~0 while K loses Σ_P (B_P)²_ab.
    let (t, n) = tensor(&chain(2), "def2-svp", false);
    let mut c = Array2::<f64>::zeros((n, 2));
    c[(1, 0)] = 4096.0;
    c[(2, 1)] = 1.0 / 4096.0;
    assert_eq!(
        pivoted_cholesky_of_factor(&c).0.ncols(),
        1,
        "the factor must stop early"
    );
    let p = c.dot(&c.t());
    let dense = k_with(&t, &c, None);
    let local = k_with(&t, &c, Some(1e-2));
    let de: f64 = (&local - &dense)
        .iter()
        .zip(p.iter())
        .map(|(a, b)| a * b)
        .sum();
    let bound = t.local_bound_for_test(&c, 1e-2);
    assert!(
        de.abs() > 1e-2 || bound.is_none(),
        "loss {de:e} too small to test, bound {bound:?}"
    );
    match bound {
        // A plan was taken: its bound must hold.
        Some(b) => assert!(
            de.abs() <= b * (1.0 + 1e-9),
            "|tr(P dK)| {:e} over the bound {b:e}",
            de.abs()
        ),
        // Refused: K is the dense one.
        None => assert_eq!(de, 0.0, "a refused plan must leave the dense K"),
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
            .install(|| k_with(&t, &c, Some(1e-6)))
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
    let _t = override_local_tol_for_test(Some(1e-6));
    let run = |band| {
        let mut k = Array2::<f64>::zeros((n, n));
        t.build_k_occ_banded(&c, &mut k, band).unwrap();
        k
    };
    let (ample, tight) = (run(usize::MAX / 4), run(1));
    assert!(
        ample
            .iter()
            .zip(tight.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "local K moved with the reduction budget"
    );
}

/// Off unless a tolerance is set; the input setting wins over the
/// environment; a malformed or out-of-range value is refused, not ignored.
#[test]
fn the_route_is_off_by_default_and_a_bad_tolerance_is_refused() {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_RI_K_LOCAL") };
    assert_eq!(
        resolve_local_tol(None).unwrap(),
        None,
        "default must be off"
    );
    assert_eq!(resolve_local_tol(Some(1e-6)).unwrap(), Some(1e-6));
    for bad in [0.0, -1e-6, 1.0, f64::NAN] {
        assert!(
            resolve_local_tol(Some(bad)).is_err(),
            "config {bad} accepted"
        );
    }
    let cases: [(&str, Result<Option<f64>, ()>); 5] = [
        ("off", Ok(None)),
        ("1e-7", Ok(Some(1e-7))),
        ("on", Err(())),
        ("0", Err(())),
        ("not-a-number", Err(())),
    ];
    for (v, want) in cases {
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::set_var("FERRIC_RI_K_LOCAL", v) };
        let got = resolve_local_tol(None).map_err(|_| ());
        let wins = resolve_local_tol(Some(1e-5)).unwrap();
        // SAFETY: one test per process under nextest, which is how CI runs them.
        unsafe { std::env::remove_var("FERRIC_RI_K_LOCAL") };
        assert_eq!(got, want, "FERRIC_RI_K_LOCAL={v}");
        assert_eq!(wins, Some(1e-5), "the input setting must win over {v}");
    }
}

/// Two copies of a three-water chain 60 Å apart, each with 15 factor
/// columns (not a multiple of the 16-vector group), the density block
/// diagonal. At a tolerance where the pair takes the copies' truncation step
/// (its bound is twice theirs), the local route's change to each diagonal
/// block of K is the copy's own change and nothing reaches the off-diagonal
/// block. (The dense K itself is not exactly additive: the Coulomb-metric fit
/// couples the copies at long range, so the changes are compared.) Grouping
/// the vectors by pivot index alone puts one copy's last vector in a group
/// with the other's, whose screen then differs from either copy's, and
/// fails this.
#[test]
fn separated_fragments_get_their_own_groups_and_their_own_k() {
    let one = chain(3);
    let mut two = String::from("18\ntwo chains\n");
    for shift in [0.0, 60.0] {
        for line in one.lines().skip(2) {
            let f: Vec<&str> = line.split_whitespace().collect();
            let y = f[2].parse::<f64>().unwrap() + shift;
            two += &format!("{} {} {y:.6} {}\n", f[0], f[1], f[3]);
        }
    }
    let (t1, n) = tensor(&one, "def2-svp", false);
    let (t2, n2) = tensor(&two, "def2-svp", false);
    assert_eq!(n2, 2 * n);
    let c1 = banded_factor(n, 15, 3.0);
    let mut c2 = Array2::<f64>::zeros((2 * n, 30));
    c2.slice_mut(ndarray::s![..n, ..15]).assign(&c1);
    c2.slice_mut(ndarray::s![n.., 15..]).assign(&c1);
    let tol = 1e-2;
    let (b1, b2) = {
        (
            t1.local_bound_for_test(&c1, tol).unwrap(),
            t2.local_bound_for_test(&c2, tol).unwrap(),
        )
    };
    assert!((b2 - 2.0 * b1).abs() <= 1e-7 * b2, "bounds {b1:e} {b2:e}");
    let d1 = k_with(&t1, &c1, Some(tol)) - k_with(&t1, &c1, None);
    let d2 = k_with(&t2, &c2, Some(tol)) - k_with(&t2, &c2, None);
    let scale = max_abs(&d1);
    assert!(scale > 1e-8, "the step truncates something: {scale:e}");
    for r in [0, n] {
        let blk = d2.slice(ndarray::s![r..r + n, r..r + n]).to_owned();
        let d = max_abs(&(&blk - &d1));
        assert!(d <= 1e-6 * scale, "block {r}: {d:e} of {scale:e}");
    }
    let cross = max_abs(&d2.slice(ndarray::s![..n, n..]).to_owned());
    assert!(cross <= 1e-6 * scale, "cross block {cross:e} of {scale:e}");
}

/// The tolerance alone turns the route on: from one water, whose supports cover
/// the molecule, to a chain, every size takes a truncation within it.
#[test]
fn the_local_route_acts_at_every_size() {
    const TOL: f64 = 1e-6;
    for nw in [1, 2, 4, 8, 12] {
        let (t, n) = tensor(&chain(nw), "def2-svp", false);
        let c = banded_factor(n, 5 * nw, 3.0);
        let bound = t.local_bound_for_test(&c, TOL).expect("dense K");
        let de = ((k_with(&t, &c, Some(TOL)) - k_with(&t, &c, None)) * c.dot(&c.t()))
            .sum()
            .abs();
        // A few ulps of tr(P K) beside the bound: the two sums are ordered
        // differently.
        let scale = (k_with(&t, &c, None) * c.dot(&c.t())).sum().abs();
        assert!(bound <= TOL, "{nw} waters: bound {bound:e}");
        assert!(
            de <= bound + 1e-13 * scale,
            "{nw} waters: {de:e} over {bound:e}"
        );
    }
}

fn energy_or_plateau(r: Result<ferric_scf::ScfResult, FerricError>) -> f64 {
    match r {
        Ok(res) => res.energy,
        Err(FerricError::ScfConvergence { last_energy, .. }) => last_energy,
        Err(e) => panic!("unexpected SCF error: {e:?}"),
    }
}

/// SCF energies with `ri_k_local = 1e-8` against the dense route: RHF on a
/// six-water chain and UHF on its doublet cation (two spin factors, the β one
/// of different rank). Bar 1e-8 Ha, the tolerance: an error in either
/// channel's K is mHa.
#[test]
fn local_rhf_and_uhf_energies_match_the_dense_route() {
    // The dense runs read FERRIC_RI_K_LOCAL; hold the lock so the parser
    // test's malformed values cannot reach them.
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let xyz = chain(6);
    let op = Operator::coulomb();
    let aux = || ferric_scf::options::AuxBasis::parse(AUX).unwrap();
    let ctx = ParallelContext::default();
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let base = RhfConfig::default()
        .with_energy_conv(1e-3)
        .with_density_conv(1e-8)
        .with_max_iter(200)
        .with_df_j_aux(aux())
        .with_df_k_aux(aux());
    let rhf = |cfg: &RhfConfig| energy_or_plateau(solve_rhf(&ctx, &mol, &prep, op, &bounds, cfg));
    let (e_dense, e_local) = (rhf(&base), rhf(&base.clone().with_ri_k_local(1e-8)));
    assert!(
        (e_dense - e_local).abs() <= 1e-8,
        "RHF: local {e_local} vs dense {e_dense}"
    );
    let cation = Molecule::parse_xyz(&xyz, 1, 2).unwrap();
    let prep = PreparedBasis::new(&cation, &basis::bundled("def2-svp").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ubase = UhfConfig::default()
        .with_energy_conv(1e-3)
        .with_density_conv(1e-8)
        .with_max_iter(300)
        .with_df_j_aux(aux())
        .with_df_k_aux(aux());
    let uhf = |cfg: &UhfConfig| energy_or_plateau(solve_uhf(&ctx, &cation, &prep, &bounds, cfg));
    let (e_dense, e_local) = (uhf(&ubase), uhf(&ubase.clone().with_ri_k_local(1e-8)));
    assert!(
        (e_dense - e_local).abs() <= 1e-8,
        "UHF: local {e_local} vs dense {e_dense}"
    );
}
