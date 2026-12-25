//! The PCM point-charge operators on `ferric_integrals::shell_pairs::ShellPairSet`.
//!
//! The libint2 path is pinned by a digest, FNV-1a over the IEEE-754 bits of the
//! operator, captured on the commit before the port to the shared pair list
//! (257d11e73): it walks every pair `s1 >= s2` in row-major order. The batched
//! kernel walks the same list and is held to the libint2 operator.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::md3c1e::Md3c1e;
use ferric_pcm::potential::{point_charge_operator_libint, point_charge_operator_md3c1e};
use ferric_testkit::molecules::water_xyz;

fn digest<'a>(xs: impl IntoIterator<Item = &'a f64>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[test]
fn point_charge_operators_keep_their_values() {
    let mol: Molecule = water_xyz();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let points: Vec<[f64; 3]> = (0..17)
        .map(|k| {
            let t = k as f64 * 0.7;
            [3.0 * t.cos(), 3.0 * t.sin(), 0.4 * t - 2.0]
        })
        .collect();
    let q: Vec<f64> = (0..17).map(|k| 0.05 * (k as f64 - 8.0)).collect();
    let kernel = Md3c1e::new(&prep).unwrap();
    let a = point_charge_operator_md3c1e(&kernel, &prep, &points, &q).unwrap();
    let b = point_charge_operator_libint(&prep, &points, &q).unwrap();
    // The batched kernel reads the shared Boys table, so its last bits move with
    // the table: it is held to libint2 element by element instead of to a digest.
    let worst = (&a - &b).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
    let scale = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    eprintln!("largest element {scale:.3e}, md3c1e against libint2 {worst:.3e}");
    assert!(worst <= 1e-14 * scale.max(1.0), "{worst:e}");
    // Captured on 257d11e73.
    let got = digest(b.iter());
    assert_eq!(got, 0xb4ab_6358_6b5f_bd81, "0x{got:016x}");
}
