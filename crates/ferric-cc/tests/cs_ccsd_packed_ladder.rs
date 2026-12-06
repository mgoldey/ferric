//! Closed-shell CCSD's dense particle-particle ladder against the ladder it
//! replaced (2026-12-05), kept as a test-only oracle (`dense_ladder_reference`,
//! `LadderKernel::Reference`).
//!
//! Audit item 2: the second t1 term's `Y'_kbij = Σ_cd (kc|bd) τ_ijcd` equals
//! `Y_kbji` by `τ_ijcd = τ_jidc`, so the ladder computes one `Y` GEMM and reads
//! it with the occupied and virtual pairs swapped. Bars: the kernels on random
//! pair-symmetric inputs agree to 1e-13 of the largest element (the number of
//! last-bit differences is printed); whole solves agree to 1e-10 Ha in the
//! energy and 1e-10 elementwise in `t1`/`t2`, with identical iteration counts,
//! on water/aug-cc-pVDZ (here) and propane/cc-pVDZ (`--ignored`).
use ferric_cc::ccsd_closed_shell::{
    ccsd_closed_shell_with_kernel, dense_ladder, dense_ladder_reference, vacbd_block, LadderKernel,
};
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::{einsum, permute_to_owned};
use ndarray::{ArrayD, IxDyn};

/// Deterministic pseudo-random filler (no rand dependency).
fn filler(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// `(b_vv, t1, tau, ovvv_0213)` with `tau_ijcd = tau_jidc` EXACTLY
/// (built as `X + X^T`) and no other symmetry.
struct Inputs {
    b_vv: ArrayD<f64>,
    t1: ArrayD<f64>,
    tau: ArrayD<f64>,
    ovvv_0213: ArrayD<f64>,
}

fn inputs(naux: usize, no: usize, nv: usize, seed: u64) -> Inputs {
    let mut r = filler(seed);
    let b_vv = ArrayD::from_shape_fn(IxDyn(&[naux, nv, nv]), |_| r());
    let b_ov = ArrayD::from_shape_fn(IxDyn(&[naux, no, nv]), |_| r());
    let t1 = ArrayD::from_shape_fn(IxDyn(&[no, nv]), |_| r());
    let x = ArrayD::from_shape_fn(IxDyn(&[no, no, nv, nv]), |_| r());
    let tau = &x + &x.view().permuted_axes(IxDyn(&[1, 0, 3, 2]));
    // ovvv = (ia|bc) at [i,a,b,c], as the solver builds it; its [0,2,1,3] layout.
    let ovvv: ArrayD<f64> = einsum!("Pia,Pbc->iabc", &b_ov, &b_vv);
    let ovvv_0213 = permute_to_owned(ovvv.view().permuted_axes(IxDyn(&[0, 2, 1, 3])));
    Inputs {
        b_vv,
        t1,
        tau,
        ovvv_0213,
    }
}

fn max_abs(a: &ArrayD<f64>) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(v.abs()))
}

fn max_abs_diff(a: &ArrayD<f64>, b: &ArrayD<f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.iter()
        .zip(b.iter())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn reference_ladder(x: &Inputs) -> ArrayD<f64> {
    dense_ladder_reference(&vacbd_block(&x.b_vv), &x.ovvv_0213, &x.t1, &x.tau)
}

/// The single-`Y` dense ladder vs the two-`Y` oracle on random inputs with
/// the solver's pair symmetry (exact here, `τ = X + Xᵀ`).
#[test]
fn single_y_dense_ladder_matches_the_two_y_oracle() {
    for (naux, no, nv) in [(11usize, 3usize, 5usize), (13, 4, 9), (40, 6, 30)] {
        let x = inputs(naux, no, nv, 0x9e37_79b9_7f4a_7c15 ^ (nv as u64));
        let vacbd = vacbd_block(&x.b_vv);
        let want = reference_ladder(&x);
        let got = dense_ladder(&vacbd, &x.ovvv_0213, &x.t1, &x.tau);
        let differ = got
            .iter()
            .zip(want.iter())
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        let (d, scale) = (max_abs_diff(&want, &got), max_abs(&want));
        println!(
            "single-Y vs two-Y (no={no}, nv={nv}): {differ} of {} differ in bits, \
             max|d| = {d:.3e} (scale {scale:.3e})",
            got.len()
        );
        assert!(scale > 1e-3, "reference is ~zero: vacuous");
        assert!(d <= 1e-13 * scale, "single-Y ladder departs by {d:.3e}");
    }
}

/// Audit item 2: `Y'_kbij = Σ_cd (kc|bd) τ_ijcd` equals `Y_kbji` with
/// `Y_kaij = Σ_cd (kd|ac) τ_ijcd`, by `τ_ijcd = τ_jidc`. Measured at the
/// GEMM level: reports how many elements differ in the last bit (none
/// expected when τ is exactly pair-symmetric: the same products in the same
/// order), and bounds the difference at rounding level either way.
#[test]
fn y_prime_is_y_with_the_occupied_pair_swapped() {
    let x = inputs(17, 5, 11, 0x0bad_cafe_f00d_d00d);
    let y: ArrayD<f64> = einsum!("kadc,ijcd->kaij", &x.ovvv_0213, &x.tau);
    let y2: ArrayD<f64> = einsum!("kbcd,ijcd->kbij", &x.ovvv_0213, &x.tau);
    let yt = permute_to_owned(y.view().permuted_axes(IxDyn(&[0, 1, 3, 2])));
    let differ = y2
        .iter()
        .zip(yt.iter())
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    let (d, scale) = (max_abs_diff(&y2, &yt), max_abs(&y2));
    println!(
        "Y' vs Y^T(ij): {differ} of {} elements differ in bits, max|d| {d:.3e}",
        y2.len()
    );
    assert!(scale > 1e-3, "vacuous");
    assert!(
        d <= 1e-13 * scale,
        "Y' is not Y with (i,j) swapped: {d:.3e}"
    );
}

const WATER: &str = "3\n\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";

/// One RHF + the closed-shell CCSD solves to compare, at tight convergence.
fn compare_solves(mol: &Molecule, basis_name: &str, aux_name: &str) {
    let obs = PreparedBasis::new(mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(mol, &basis::bundled(aux_name).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf = RhfConfig::default()
        .with_density_conv(1e-10)
        .with_energy_conv(1e-11)
        .with_max_iter(300);
    let rhf = solve_rhf(&ParallelContext::default(), mol, &obs, op, &bounds, &scf).unwrap();
    assert!(rhf.converged);
    let cfg = |ladder| CcConfig {
        max_iter: 200,
        energy_conv: 1e-12,
        ladder,
        ..Default::default()
    };
    let solve = |ladder, kernel| {
        ccsd_closed_shell_with_kernel(mol, &obs, &dfbs, op, &rhf, &cfg(ladder), kernel).unwrap()
    };
    let (oracle, it_oracle) = solve(CcsdLadder::Dense, LadderKernel::Reference);
    assert!(oracle.correlation_energy.abs() > 0.1, "vacuous");
    for (route, ladder) in [("dense", CcsdLadder::Dense), ("ri", CcsdLadder::Ri)] {
        let (r, it) = solve(ladder, LadderKernel::Production);
        let de = (r.correlation_energy - oracle.correlation_energy).abs();
        let t1 = r.t1.as_ref().unwrap();
        let d1 = t1
            .iter()
            .zip(oracle.t1.as_ref().unwrap().iter())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let d2 =
            r.t2.iter()
                .zip(oracle.t2.iter())
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        println!(
            "{basis_name} {route}: E production {:+.15e} oracle {:+.15e} |dE| {de:.2e} \
             |dt1| {d1:.2e} |dt2| {d2:.2e} iterations {it} vs {it_oracle}",
            r.correlation_energy, oracle.correlation_energy
        );
        assert!(de <= 1e-10, "{route}: energy moved by {de:.3e}");
        assert!(
            d1 <= 1e-10 && d2 <= 1e-10,
            "{route}: amplitudes moved ({d1:.3e}, {d2:.3e})"
        );
        assert_eq!(it, it_oracle, "{route}: iteration count changed");
    }
}

#[test]
fn production_solve_matches_the_reference_ladder_water_aug_cc_pvdz() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    compare_solves(&mol, "aug-cc-pvdz", "aug-cc-pvdz-ri");
}

#[test]
#[ignore = "propane/cc-pVDZ, three CCSD solves (~1 min in release): run with --ignored"]
fn production_solve_matches_the_reference_ladder_propane_cc_pvdz() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/alkane_3.xyz"
    );
    let mol = Molecule::load_xyz(path).unwrap();
    compare_solves(&mol, "cc-pvdz", "cc-pvdz-ri");
}
