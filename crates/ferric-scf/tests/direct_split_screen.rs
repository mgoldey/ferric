//! The split direct builders (`DirectJ`, `DirectK`: the mixed routes RI-J +
//! direct K and direct J + LinK/COSX K) screen with the combined builder's
//! shell-pair Häser-Ahlrichs keys: `SixPair` for J, the exchange-only
//! `FourPairK` for K, on the `|D|` shell table made symmetric, behind the
//! same bra-pair prefilter (which includes `max|D|`).
//!
//! * Against an unscreened build (threshold 1e-30): every element within
//!   `TOL`, for symmetric and non-symmetric densities. The screen is
//!   rigorous: a dropped quartet's integrals are bounded by `Q12 Q34` and
//!   its density factor by the key, so each dropped term is below the
//!   1e-12 threshold.
//! * `DirectJ`'s J equals the combined `DirectJK`'s J bit for bit on a
//!   symmetric density (same key, same walk, same partition).
//!
//! Artifact hypothesis: the exchange-only key used for J drops Coulomb
//! quartets whose exchange pairings are small but whose `d12`/`d34` are
//! O(1). Measured (that mutation, 2026-12-05): max|dJ| 1.8e-11 (def2-SVP)
//! and 2.2e-10 (cc-pVDZ) against an unscreened build, far smaller than the
//! naive `Q12·Q34` estimate. The cc-pVDZ case clears `TOL` by only 2x, and
//! def2-SVP does not clear it at all, so the bitwise comparison with
//! `DirectJK` below is the anchor that catches that mutation in both bases.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_scf::direct_j::DirectJ;
use ferric_scf::direct_jk::{DirectJK, GcRotate};
use ferric_scf::direct_k::DirectK;
use ferric_scf::fock::{JBuilder, KBuilder};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

const THRESH: f64 = 1e-12;
const TOL: f64 = 1e-10;

/// Two waters 8 Å apart.
const DIMER: &str = "6
water dimer, 8 A
O 0.000000 0.000000 0.000000
H 0.757000 0.586000 0.000000
H -0.757000 0.586000 0.000000
O 0.000000 0.000000 8.000000
H 0.757000 0.586000 8.000000
H -0.757000 0.586000 8.000000
";

fn prep(basis_name: &str) -> (Molecule, PreparedBasis) {
    let mol = Molecule::parse_xyz(DIMER, 0, 1).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    (mol, prep)
}

/// The core-Hamiltonian guess (symmetric, `max|D| > 1`) and a
/// non-symmetric decaying density.
fn densities(mol: &Molecule, prep: &PreparedBasis) -> [Array2<f64>; 2] {
    let s = oneelectron::overlap(prep);
    let h = oneelectron::hcore(prep);
    let nocc = usize::try_from(mol.nelec()).unwrap() / 2;
    let d = ferric_scf::guess::hcore_guess(&s, &h, nocc).unwrap();
    let n = prep.nbasis();
    let ns = Array2::from_shape_fn((n, n), |(i, j)| {
        let v = ((i * 7 + j * 3) % 11) as f64 - 5.0;
        0.2 * v * (-0.1 * (i as f64 - j as f64).abs()).exp()
    });
    [d, ns]
}

fn split(prep: &PreparedBasis, d: &Array2<f64>, thresh: f64) -> (Array2<f64>, Array2<f64>) {
    let ctx = ParallelContext::default();
    let b = SchwarzBounds::compute(Operator::coulomb(), prep).unwrap();
    let n = prep.nbasis();
    let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
    DirectJ::new(&ctx, prep, &b, thresh, usize::MAX / 4)
        .build(d, &mut j)
        .unwrap();
    DirectK::new(&ctx, prep, &b, thresh, usize::MAX / 4)
        .build(d, &mut k)
        .unwrap();
    (j, k)
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn split_builders_match_an_unscreened_build() {
    for basis_name in ["def2-svp", "cc-pvdz"] {
        let (mol, prep) = prep(basis_name);
        for (tag, d) in ["hcore (symmetric)", "non-symmetric"]
            .iter()
            .zip(densities(&mol, &prep))
        {
            let (j, k) = split(&prep, &d, THRESH);
            let (jr, kr) = split(&prep, &d, 1e-30);
            let (dj, dk) = (max_abs_diff(&j, &jr), max_abs_diff(&k, &kr));
            let scale = jr.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            eprintln!("{basis_name} {tag}: max|J| {scale:.2e} max|dJ| {dj:.2e} max|dK| {dk:.2e}");
            assert!(scale > 1e-2, "{basis_name} {tag}: vacuous J");
            assert!(dj <= TOL, "{basis_name} {tag}: max|dJ| = {dj:e}");
            assert!(dk <= TOL, "{basis_name} {tag}: max|dK| = {dk:e}");
        }
    }
}

#[test]
fn direct_j_is_the_combined_builders_j_bitwise() {
    for basis_name in ["def2-svp", "cc-pvdz"] {
        let (mol, prep) = prep(basis_name);
        let [d, _] = densities(&mol, &prep);
        let (j, _) = split(&prep, &d, THRESH);
        let ctx = ParallelContext::default();
        let b = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let n = prep.nbasis();
        let (mut jc, mut kc) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        // libint2 throughout, as `DirectJ` (the segmented low-`l` kernel
        // moves integrals at the 1e-15 level; its own anchor is
        // `tests/seg_kernel_jk.rs`).
        DirectJK::new(&ctx, &prep, &b, THRESH, usize::MAX / 4)
            .with_gc_rotation(GcRotate::Off)
            .with_seg_kernel(false)
            .build(&d, &mut jc, &mut kc)
            .unwrap();
        let same = j
            .iter()
            .zip(jc.iter())
            .all(|(a, c)| a.to_bits() == c.to_bits());
        assert!(
            same,
            "{basis_name}: DirectJ's J differs from DirectJK's (max {:e})",
            max_abs_diff(&j, &jc)
        );
    }
}
