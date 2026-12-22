//! The pair-packed particle-particle ladder of closed-shell CCSD against the
//! unpacked ladder it replaced (2026-12-05), kept as a test-only oracle
//! (`dense_ladder_reference`, `LadderKernel::Reference`).
//!
//! The packing uses `τ_ijcd = τ_jidc` and `W_abcd = W_badc` to split the
//! ladder into a symmetric and an antisymmetric GEMM over packed pairs
//! (derivation in the `ferric_cc::ri_ladder` module docs).
//! It changes the summation order, so it is not bit-identical to the old
//! ladder; the bars are:
//!
//! * kernels on random inputs with the solver's pair symmetry: ≤ 1e-12 of the
//!   largest element (both routes, every RI block width);
//! * whole solves, packed vs the old kernel: correlation energy ≤ 1e-10 Ha,
//!   `t1`/`t2` ≤ 1e-10 elementwise, identical iteration counts, on
//!   water/aug-cc-pVDZ (here) and propane/cc-pVDZ (`--ignored`, ~1 min);
//! * the packed kernels are bit-identical across rayon thread counts.
//!
//! Item 2 of the audit (one `Y` GEMM instead of two) rests on
//! `Y'_kbij = Y_kbji`; `y_prime_is_y_with_the_occupied_pair_swapped` pins it.
//!
//! What each test catches (mutation-tested 2026-12-05): a wrong diagonal
//! weight on the packed `c = d` pairs, or the symmetric and antisymmetric
//! parts swapped, moves the ladder by O(1) of its scale.
use ferric_cc::ccsd_closed_shell::{
    ccsd_closed_shell_with_kernel, dense_ladder, dense_ladder_reference, vacbd_block, LadderKernel,
};
use ferric_cc::ri_ladder::ri_ladder_contract;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::contract::ladder::packed_vacbd;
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

/// `(b_vv, b_ov, t1, tau, ovvv_0213)` with `tau_ijcd = tau_jidc` EXACTLY
/// (built as `X + X^T`) and no other symmetry.
struct Inputs {
    b_vv: ArrayD<f64>,
    b_ov: ArrayD<f64>,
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
        b_ov,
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

/// Reachability: the parts of the ladder each mutation moves must be large,
/// or the oracle comparison cannot see them. The antisymmetric (under i<->j)
/// part of Z is exactly the Z- GEMM's contribution.
fn assert_both_parts_carry_signal(z: &ArrayD<f64>) {
    let zt = z.view().permuted_axes(IxDyn(&[1, 0, 2, 3]));
    let anti = (z - &zt).mapv(|v| 0.5 * v);
    let sym = (z + &zt).mapv(|v| 0.5 * v);
    let (sa, ss) = (max_abs(&anti), max_abs(&sym));
    assert!(
        sa > 1e-2 * max_abs(z) && ss > 1e-2 * max_abs(z),
        "a part of the ladder is ~zero (sym {ss:.3e}, antisym {sa:.3e}): the check is vacuous"
    );
}

/// The dense route: packed `(ac|bd)` block + one `Y` GEMM vs the unpacked
/// `nv⁴` ladder with two `Y` GEMMs.
#[test]
fn packed_dense_ladder_matches_the_unpacked_oracle() {
    for (naux, no, nv) in [(11usize, 3usize, 5usize), (13, 4, 9), (9, 1, 6), (7, 3, 1)] {
        let x = inputs(naux, no, nv, 0x9e37_79b9_7f4a_7c15 ^ (nv as u64));
        let want = reference_ladder(&x);
        let c = packed_vacbd(&x.b_vv).unwrap();
        let got = dense_ladder(&c, &x.ovvv_0213, &x.t1, &x.tau).unwrap();
        let (d, scale) = (max_abs_diff(&want, &got), max_abs(&want));
        println!("dense packed vs oracle (no={no}, nv={nv}): max|d| = {d:.3e} (scale {scale:.3e})");
        assert!(scale > 1e-3, "reference is ~zero: vacuous");
        if no > 1 && nv > 1 {
            assert_both_parts_carry_signal(&want);
        }
        assert!(d <= 1e-12 * scale, "packed dense ladder departs by {d:.3e}");
    }
}

/// The RI route: packed rows of `W` for `b ≥ a` only, at every block width
/// (ragged final blocks included), vs the unpacked dense oracle over the SAME
/// RI blocks (an algebraic identity, so the bar is rounding).
#[test]
fn packed_ri_ladder_matches_the_unpacked_oracle() {
    let (naux, no, nv) = (13usize, 3usize, 7usize);
    let x = inputs(naux, no, nv, 0x2545_f491_4f6c_dd1d);
    let want = reference_ladder(&x);
    let scale = max_abs(&want);
    assert!(scale > 1e-3, "reference is ~zero: vacuous");
    assert_both_parts_carry_signal(&want);
    for blk in 1..=nv {
        let got = ri_ladder_contract(&x.b_vv, &x.b_ov, &x.t1, &x.tau, blk).unwrap();
        let d = max_abs_diff(&want, &got);
        println!("RI packed vs oracle (blk={blk}): max|d| = {d:.3e} (scale {scale:.3e})");
        assert!(
            d <= 1e-12 * scale,
            "blk={blk}: packed RI ladder departs by {d:.3e}"
        );
    }
}

/// Both packed ladders at shapes large enough that the dense GEMMs take the
/// row-banded parallel path: one bit pattern at 1, 2, 4 and 7 threads.
#[test]
fn packed_ladders_are_bit_identical_across_thread_counts() {
    let (naux, no, nv) = (40usize, 6usize, 30usize);
    let x = inputs(naux, no, nv, 0x1234_5678_9abc_def1);
    let run = |n: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| {
                let c = packed_vacbd(&x.b_vv).unwrap();
                let d = dense_ladder(&c, &x.ovvv_0213, &x.t1, &x.tau).unwrap();
                let r = ri_ladder_contract(&x.b_vv, &x.b_ov, &x.t1, &x.tau, 4).unwrap();
                (c, d, r)
            })
    };
    let one = run(1);
    assert!(max_abs(&one.1) > 1e-3, "vacuous");
    for n in [2, 4, 7] {
        let many = run(n);
        let differ = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .filter(|(p, q)| p.to_bits() != q.to_bits())
                .count()
        };
        assert_eq!(
            differ(one.0.as_slice().unwrap(), many.0.as_slice().unwrap()),
            0,
            "packed (ac|bd) differs at {n} threads"
        );
        assert_eq!(
            differ(one.1.as_slice().unwrap(), many.1.as_slice().unwrap()),
            0,
            "dense packed ladder differs at {n} threads"
        );
        assert_eq!(
            differ(one.2.as_slice().unwrap(), many.2.as_slice().unwrap()),
            0,
            "RI packed ladder differs at {n} threads"
        );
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
