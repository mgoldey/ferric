//! Bitwise pins of the outputs whose shell-pair lists moved onto
//! `ferric_integrals::shell_pairs::ShellPairSet`.
//!
//! Each digest is FNV-1a over the IEEE-754 bits of one output, captured on the
//! commit before the port (257d11e73). A port that keeps each list's order and
//! keep rule leaves every digest unchanged; a changed digest names the output
//! whose kept set or summation order moved.
//!
//! Butane in def2-SVP is long enough that every screen below drops pairs:
//! the direct bra lists (`screened_canonical_bra_pairs`, integral threshold
//! 1e-12), the gradient's quartet walk, LinK's significant pairs (1e-10), the
//! RI-J pair screen and the DF-K pair layout (1e-8), and split-RI-J (1e-8).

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

/// The pinned digests, captured on 257d11e73.
const GOLDEN: &[(&str, u64)] = &[
    ("scf_energy", 0xd8a3dac57623e959),
    ("scf_density", 0xef3a9c2ad8f062d4),
    ("gradient", 0x2d7f19947361c684),
    ("direct_jk_j", 0x1f8e4e263aa98016),
    ("direct_jk_k", 0xd6eb6994f2f65081),
    ("direct_j", 0x1f8e4e263aa98016),
    ("direct_k", 0x5c701485c9bdbe91),
    ("link_k", 0x141f1caead8bff8f),
    ("ri_j_screened", 0x5fb3e28c20f750ef),
    ("df_k_pair_major", 0x933b66740694d262),
    ("split_ri_j", 0xe30443c23f58398a),
];

#[test]
fn shell_pair_lists_keep_their_bits() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let n = obs.nbasis();
    let mem = 1usize << 32;

    let mut cfg = RhfConfig::default()
        .with_energy_conv(1e-9)
        .with_density_conv(1e-7);
    cfg.eri = ferric_scf::incore_jk::EriMode::Direct;
    let r = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(r.converged);
    let d = r.density_r().clone();
    let mut got: Vec<(&str, u64)> = vec![
        ("scf_energy", digest([&r.energy])),
        ("scf_density", digest(d.iter())),
    ];
    let g = ferric_scf::gradient::rhf_gradient(&mol, &obs, op, &bounds, &r, None).unwrap();
    got.push(("gradient", digest(g.iter())));

    let zeros = || Array2::<f64>::zeros((n, n));
    let (mut j, mut k) = (zeros(), zeros());
    DirectJK::new(&ctx, &obs, &bounds, 1e-12, mem)
        .build(&d, &mut j, &mut k)
        .unwrap();
    got.push(("direct_jk_j", digest(j.iter())));
    got.push(("direct_jk_k", digest(k.iter())));
    let mut j = zeros();
    DirectJ::new(&ctx, &obs, &bounds, 1e-12, mem)
        .build(&d, &mut j)
        .unwrap();
    got.push(("direct_j", digest(j.iter())));
    let mut k = zeros();
    DirectK::new(&ctx, &obs, &bounds, 1e-12, mem)
        .build(&d, &mut k)
        .unwrap();
    got.push(("direct_k", digest(k.iter())));
    let mut k = zeros();
    LinkK::new(&ctx, &obs, &bounds, op, 1e-10, mem)
        .build(&d, &mut k)
        .unwrap();
    got.push(("link_k", digest(k.iter())));

    let mut j = zeros();
    DfJ::new_for_jk(
        op,
        &mol,
        &obs,
        &dfbs,
        usize::MAX / 4,
        None,
        1e-8,
        RiJPrecision::F64,
        DeviceSite::plain(n),
    )
    .unwrap()
    .build(&d, &mut j)
    .unwrap();
    got.push(("ri_j_screened", digest(j.iter())));

    let mut k = zeros();
    {
        let _pair = ferric_scf::df_pair::override_pair_layout_for_test(true);
        DfK::pair_major_for_test(op, (&obs, &dfbs), 1e-8)
            .unwrap()
            .expect("the pair-major route declined")
            .build(&d, &mut k)
            .unwrap();
    }
    got.push(("df_k_pair_major", digest(k.iter())));

    let mut j = zeros();
    SplitRiJ::new(op, &obs, &dfbs, 1e-8)
        .unwrap()
        .build(&d, &mut j)
        .unwrap();
    got.push(("split_ri_j", digest(j.iter())));

    for (name, h) in &got {
        eprintln!("    (\"{name}\", 0x{h:016x}),");
    }
    let bad: Vec<_> = got
        .iter()
        .zip(GOLDEN)
        .filter(|((_, h), (_, want))| h != want)
        .map(|((name, _), _)| *name)
        .collect();
    assert!(bad.is_empty(), "outputs whose bits changed: {bad:?}");
}
