//! `CosxK::build_unit_scaled` (a homogeneous K) and the basis-value cache
//! (`CosxK::set_basis_cache_bytes`, a reusable builder).
//!
//! COSX screens at absolute thresholds (the pair screen on `F = D X`, the
//! `eps_d` row mask on `D`), so `KBuilder::build` is not linear in the
//! density's magnitude: a difference density `P = D - D_ref` with
//! `max|P| ~ 1e-4` is screened as if it were as important as `D`. The unit
//! scaling gives:
//!
//! (a) HOMOGENEITY: `K[cD] = c K[D]` to ~1e-12 relative for `c` in
//!     `{1e-6, 1, 1e3}`;
//! (b) REGRESSION: on a fixed grid the UNscreened build is exactly linear in
//!     `D`, so it is the oracle for a difference correction. On C8 / def2-SVP,
//!     grid (10, 14), erf 0.3, the core-guess density plus a 1e-5 perturbation
//!     (|K[P]| 5.5e-6): the screened build of `P` as given is off by 2.1e-7
//!     (the noise that stalled a dual-level SCF at 1e-5); on `P`'s own scale
//!     the error is 1.4e-12, and `K[D1] - K[D0]` is good to 2e-11;
//! (c) CACHE: with the basis-value cache on, `K` is BITWISE the uncached one,
//!     on the first (filling) and later (reusing) builds, and a cap smaller
//!     than the data fills only part and stays bitwise;
//! (d) zero density gives zero `K`, a non-finite one is refused.
//!
//! Mutants (applied by hand to `cosx_k.rs`, run, reverted): `build_unit_scaled`
//! building `d` instead of `d / s` turns (a) and (b) RED; `xcache_get`
//! returning the next block's entry turns (c) RED.

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::overlap;
use ferric_scf::cosx_k::{CosxConfig, CosxK};
use ferric_scf::fock::KBuilder;
use ndarray::Array2;

fn alkane(n: usize) -> (Molecule, PreparedBasis) {
    let path = format!(
        "{}/../../testdata/molecules/alkane_{n}.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&path).expect("alkane xyz");
    let bs = bundled("def2-svp").expect("basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    (mol, prep)
}

fn cfg(screen: Option<f64>) -> CosxConfig {
    let mut c = CosxConfig::flat_reference();
    c.grid = AtomicGridConfig {
        n_radial: 10,
        n_angular: 14,
        ..Default::default()
    };
    c.screen_thresh = screen;
    c.operator = ferric_integrals::operator::Operator::erf(0.3);
    c
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// A symmetric, spatially decaying model density: `0.3 S` (positive, same
/// sparsity as an overlap).
fn model_density(prep: &PreparedBasis) -> Array2<f64> {
    overlap(prep).mapv(|v| 0.3 * v)
}

/// The core-Hamiltonian guess density `2 C_occ C_occ^T`: decays like a real
/// density, so the pair screen has something to drop.
fn core_density(mol: &Molecule, prep: &PreparedBasis) -> Array2<f64> {
    use ndarray_linalg::{Eigh, UPLO};
    let s = overlap(prep);
    let h =
        ferric_integrals::oneelectron::kinetic(prep) + ferric_integrals::oneelectron::nuclear(prep);
    let (w, v) = s.eigh(UPLO::Lower).expect("eigh S");
    let x = &v * &w.mapv(|e| 1.0 / e.sqrt()).insert_axis(ndarray::Axis(0));
    let (_, u) = x.t().dot(&h).dot(&x).eigh(UPLO::Lower).expect("eigh H");
    let c = x.dot(&u);
    let occ = c
        .slice(ndarray::s![.., ..(mol.nelec() / 2) as usize])
        .to_owned();
    2.0 * occ.dot(&occ.t())
}

/// Deterministic symmetric perturbation with `D0`'s sparsity, `max|P| = delta`.
fn perturbation(d0: &Array2<f64>, delta: f64) -> Array2<f64> {
    let n = d0.nrows();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut r = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((x >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
            r[(i, j)] = u;
            r[(j, i)] = u;
        }
    }
    let p = &r * d0;
    let m = max_abs(&p);
    p * (delta / m)
}

fn k_plain(ck: &mut CosxK, d: &Array2<f64>) -> Array2<f64> {
    let n = d.nrows();
    let mut k = Array2::<f64>::zeros((n, n));
    ck.build(d, &mut k).expect("build");
    k
}

fn k_scaled(ck: &mut CosxK, d: &Array2<f64>) -> Array2<f64> {
    let n = d.nrows();
    let mut k = Array2::<f64>::zeros((n, n));
    ck.build_unit_scaled(d, &mut k).expect("build_unit_scaled");
    k
}

#[test]
fn unit_scaled_build_is_homogeneous() {
    let (mol, prep) = alkane(4);
    let ctx = ParallelContext::default();
    let d = model_density(&prep);
    let mut ck = CosxK::new(&ctx, &mol, &prep, cfg(Some(1e-7)), 0).unwrap();
    let k1 = k_scaled(&mut ck, &d);
    assert!(max_abs(&k1) > 1e-3, "vacuous: K is {}", max_abs(&k1));
    for c in [1e-6, 1.0, 1e3] {
        let kc = k_scaled(&mut ck, &(&d * c));
        let rel = max_abs(&(&kc - &(&k1 * c))) / max_abs(&(&k1 * c));
        assert!(rel < 1e-12, "c = {c}: relative homogeneity defect {rel:e}");
    }
    // The plain build is NOT homogeneous at a small scale (the control: the
    // property under test is the scaling, not the screen being loose).
    let kp = k_plain(&mut ck, &(&d * 1e-6));
    let rel = max_abs(&(&kp - &(&k1 * 1e-6))) / max_abs(&(&k1 * 1e-6));
    assert!(rel > 1e-4, "control: plain build was homogeneous ({rel:e})");
}

#[test]
fn difference_correction_carries_no_screen_noise() {
    let (mol, prep) = alkane(8);
    let ctx = ParallelContext::default();
    let d0 = core_density(&mol, &prep);
    let p = perturbation(&d0, 1e-5);
    let d1 = &d0 + &p;

    // Unscreened, on a fixed grid, K is exactly linear in D: the oracle.
    let mut exact = CosxK::new(&ctx, &mol, &prep, cfg(None), 0).unwrap();
    let k_p_exact = k_plain(&mut exact, &p);
    let truth = &k_plain(&mut exact, &d1) - &k_plain(&mut exact, &d0);
    let t = max_abs(&truth);

    let mut ck = CosxK::new(&ctx, &mol, &prep, cfg(Some(1e-7)), 0).unwrap();
    // The screened map applied to P as given, and on P's own scale.
    let plain = max_abs(&(&k_plain(&mut ck, &p) - &k_p_exact));
    let scaled = max_abs(&(&k_scaled(&mut ck, &p) - &k_p_exact));
    // The dual-level correction K[D1] - K[D0], formed three ways.
    let by_plain_diff = max_abs(&(&(&k_plain(&mut ck, &d1) - &k_plain(&mut ck, &d0)) - &truth));
    let by_scaled_diff = max_abs(&(&(&k_scaled(&mut ck, &d1) - &k_scaled(&mut ck, &d0)) - &truth));
    eprintln!(
        "|K[P]| {t:.2e}; error of K[P]: plain {plain:.2e}, unit scaled {scaled:.2e}; \
         error of K[D1]-K[D0]: screened builds {by_plain_diff:.2e} (plain) \
         {by_scaled_diff:.2e} (scaled)"
    );
    // The screened build of the small P alone is badly off; on its own scale
    // it is accurate to the screen's error for a unit density.
    assert!(
        plain > 10.0 * scaled,
        "control: plain {plain:e}, scaled {scaled:e}"
    );
    assert!(
        scaled < 1e-3 * t,
        "K[P] on its own scale: {scaled:e} vs |K[P]| {t:e}"
    );
    // The ~1e-7 noise of the unscaled correction (2.1e-7 measured) is gone:
    // on P's own scale the screen error is that of a unit density.
    assert!(
        plain > 1e-8,
        "control: the plain error {plain:e} is not the noise under test"
    );
    assert!(scaled < 1e-10, "unit-scaled K[P] error {scaled:e}");
    // Differences of two builds are no worse than that.
    assert!(
        by_scaled_diff < 1e-9,
        "K[D1]-K[D0] error {by_scaled_diff:e}"
    );
}

#[test]
fn basis_cache_is_bitwise_and_bounded() {
    let (mol, prep) = alkane(4);
    let ctx = ParallelContext::default();
    let d = model_density(&prep);
    let p = perturbation(&d, 1e-3);
    let d2 = &d + &p;

    let mut plain = CosxK::new(&ctx, &mol, &prep, cfg(Some(1e-7)), 0).unwrap();
    let (r1, r2) = (k_scaled(&mut plain, &d), k_scaled(&mut plain, &d2));
    assert_eq!(plain.basis_cache_bytes(), 0);

    let mut cached = CosxK::new(&ctx, &mol, &prep, cfg(Some(1e-7)), 0).unwrap();
    cached.set_basis_cache_bytes(usize::MAX);
    assert_eq!(k_scaled(&mut cached, &d), r1, "filling build");
    let held = cached.basis_cache_bytes();
    assert!(held > 0, "nothing was cached");
    assert_eq!(k_scaled(&mut cached, &d2), r2, "reusing build");
    assert_eq!(cached.basis_cache_bytes(), held, "the cache grew on reuse");
    assert_eq!(k_scaled(&mut cached, &d), r1, "reusing build, again");

    let mut capped = CosxK::new(&ctx, &mol, &prep, cfg(Some(1e-7)), 0).unwrap();
    capped.set_basis_cache_bytes(held / 2);
    assert_eq!(k_scaled(&mut capped, &d), r1);
    let part = capped.basis_cache_bytes();
    assert!(part > 0 && part <= held / 2, "cap {} held {part}", held / 2);
    assert_eq!(k_scaled(&mut capped, &d2), r2, "partly cached");

    // Lowering the cap below what is held drops it, then refills within it.
    cached.set_basis_cache_bytes(held / 2);
    assert_eq!(
        cached.basis_cache_bytes(),
        0,
        "held blocks survived a lower cap"
    );
    assert_eq!(k_scaled(&mut cached, &d), r1);
    let refilled = cached.basis_cache_bytes();
    assert!(
        refilled > 0 && refilled <= held / 2,
        "cap {} held {refilled}",
        held / 2
    );
    assert_eq!(k_scaled(&mut cached, &d2), r2);

    cached.set_basis_cache_bytes(0);
    assert_eq!(cached.basis_cache_bytes(), 0);
    assert_eq!(k_scaled(&mut cached, &d2), r2, "cache dropped");
}

#[test]
fn zero_density_and_non_finite_input() {
    let (mol, prep) = alkane(4);
    let ctx = ParallelContext::default();
    let n = prep.nbasis();
    let mut ck = CosxK::new(&ctx, &mol, &prep, cfg(Some(1e-7)), 0).unwrap();
    let mut k = Array2::<f64>::ones((n, n));
    ck.build_unit_scaled(&Array2::zeros((n, n)), &mut k)
        .unwrap();
    assert_eq!(max_abs(&k), 0.0);
    let mut bad = Array2::<f64>::zeros((n, n));
    bad[(0, 0)] = f64::NAN;
    assert!(ck.build_unit_scaled(&bad, &mut k).is_err());
}
