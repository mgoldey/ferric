//! Bitwise pins of the PCM point-charge operators, whose shell-pair list
//! moved onto `ferric_integrals::shell_pairs::ShellPairSet`.
//!
//! Each digest is FNV-1a over the IEEE-754 bits of the operator, captured on
//! the commit before the port (257d11e73): both the batched kernel and the
//! libint path walk every pair `s1 >= s2` in row-major order, and the port
//! keeps that order, so the bits must not move.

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
fn point_charge_operators_keep_their_bits() {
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
    let got = [digest(a.iter()), digest(b.iter())];
    eprintln!("md3c1e 0x{:016x}, libint 0x{:016x}", got[0], got[1]);
    // Captured on 257d11e73.
    assert_eq!(got, [0xa8d6_ef85_d8df_6031, 0xb4ab_6358_6b5f_bd81]);
}
