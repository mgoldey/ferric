//! Shell-pair screening of S, T and V (`pair_screen`): the screened matrices
//! agree with the unscreened ones to the threshold, the per-pair bound really
//! bounds every dropped element, and the screen actually drops far pairs.
use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, PointCharge};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron::{
    kinetic, kinetic_with_threshold, nuclear, nuclear_with_external,
    nuclear_with_external_threshold, nuclear_with_threshold, overlap, overlap_with_threshold,
};
use ferric_integrals::pair_screen::{PairScreen, ScreenOp, DEFAULT_PAIR_THRESHOLD};
use ndarray::Array2;

fn alkane(n: usize) -> Molecule {
    Molecule::load_xyz(&format!("../../testdata/molecules/alkane_{n}.xyz")).unwrap()
}

/// Two waters `sep` bohr apart along x.
fn water_pair(sep: f64) -> Molecule {
    let bohr = 0.529_177_210_903;
    let text = format!(
        "6\nwater dimer\nO 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587\nO {x} 0 0\nH {x} 0.757 0.587\nH {x} -0.757 0.587\n",
        x = sep * bohr
    );
    Molecule::parse_xyz(&text, 0, 1).unwrap()
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn check_agreement(mol: &Molecule, basis_name: &str, tol: f64) {
    let prep = PreparedBasis::new(mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let n = prep.nbasis() as f64;
    // the default must be the documented threshold, and equal the explicit call
    assert_eq!(
        overlap(&prep),
        overlap_with_threshold(&prep, DEFAULT_PAIR_THRESHOLD)
    );
    for (name, scr, full) in [
        ("S", overlap(&prep), overlap_with_threshold(&prep, 0.0)),
        ("T", kinetic(&prep), kinetic_with_threshold(&prep, 0.0)),
        ("V", nuclear(&prep), nuclear_with_threshold(&prep, 0.0)),
    ] {
        let d = max_abs_diff(&scr, &full);
        assert!(
            d <= tol,
            "{name} {basis_name}: max |screened - full| = {d:.2e} > {tol:.0e} (N={n})"
        );
    }
}

#[test]
fn long_alkane_matches_unscreened() {
    // 0.5 nm-scale pairs are dropped across a 16-carbon chain; every element
    // stays within the threshold (here a hair above, for the Frobenius slack
    // of summing several dropped primitive tails).
    check_agreement(&alkane(16), "def2-svp", 1e-13);
}

#[test]
fn cartesian_d_basis_matches_unscreened() {
    check_agreement(&alkane(8), "6-31g*", 1e-13);
}

#[test]
fn far_dimer_matches_unscreened_and_drops_cross_blocks() {
    let mol = water_pair(80.0);
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    check_agreement(&mol, "def2-svp", 1e-13);
    // S and T cross blocks between the two monomers are exactly zero (skipped)
    let s = overlap(&prep);
    let t = kinetic(&prep);
    let half = prep.nbasis() / 2;
    for i in 0..half {
        for j in half..prep.nbasis() {
            assert_eq!(s[(i, j)], 0.0);
            assert_eq!(t[(i, j)], 0.0);
        }
    }
    // V keeps its 1/R tail only through kept pairs: the monomer blocks still
    // feel the other molecule's nuclei, so they equal the unscreened ones.
    let v = nuclear(&prep);
    let vf = nuclear_with_threshold(&prep, 0.0);
    for i in 0..half {
        for j in 0..half {
            assert_eq!(v[(i, j)], vf[(i, j)]);
        }
    }
}

#[test]
fn threshold_is_tunable_and_zero_is_exact() {
    let prep = PreparedBasis::new(&alkane(16), &basis::bundled("def2-svp").unwrap()).unwrap();
    let full = overlap_with_threshold(&prep, 0.0);
    let loose = overlap_with_threshold(&prep, 1e-6);
    let tight = overlap_with_threshold(&prep, 1e-14);
    let (dl, dt) = (max_abs_diff(&loose, &full), max_abs_diff(&tight, &full));
    assert!(
        dl > dt,
        "a looser threshold must drop more ({dl:e} vs {dt:e})"
    );
    assert!(
        dl < 1e-5,
        "loose error {dl:e} should be of the order of its threshold"
    );
}

#[test]
fn external_point_charges_keep_screening_valid() {
    let mol = alkane(8);
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    let ext = ExternalPotential {
        point_charges: vec![
            PointCharge {
                q: 1.0,
                x: 3.0,
                y: 2.0,
                z: 1.0,
            },
            PointCharge {
                q: -2.0,
                x: -4.0,
                y: 1.0,
                z: 0.5,
            },
            PointCharge {
                q: 0.5,
                x: 40.0,
                y: 0.0,
                z: 0.0,
            },
        ],
        ..Default::default()
    };
    let scr = nuclear_with_external(&prep, &ext);
    let full = nuclear_with_external_threshold(&prep, &ext, 0.0);
    assert!(max_abs_diff(&scr, &full) < 1e-13);
}

/// The bound is an upper bound on every element of every block, for pure and
/// Cartesian shells, including the pairs the screen keeps.
#[test]
fn bound_dominates_every_block() {
    for (basis_name, n) in [("def2-svp", 8usize), ("6-31g*", 4), ("cc-pvdz", 4)] {
        let mol = alkane(n);
        let prep = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
        let ztot: f64 = prep.atoms().iter().map(|a| a.atomic_number.abs()).sum();
        let offs = prep.shell_offsets();
        let dims = prep.shell_dims();
        for (op, full) in [
            (ScreenOp::Overlap, overlap_with_threshold(&prep, 0.0)),
            (ScreenOp::Kinetic, kinetic_with_threshold(&prep, 0.0)),
            (ScreenOp::Nuclear(ztot), nuclear_with_threshold(&prep, 0.0)),
        ] {
            let screen = PairScreen::new(&prep, op, 1e-14);
            let mut worst_ratio = 0.0_f64;
            for s1 in 0..prep.nshells() {
                for s2 in 0..=s1 {
                    let mut m = 0.0_f64;
                    for i in 0..dims[s1] {
                        for j in 0..dims[s2] {
                            m = m.max(full[(offs[s1] + i, offs[s2] + j)].abs());
                        }
                    }
                    let b = screen.bound(s1, s2);
                    assert!(
                        b >= m,
                        "{basis_name} {op:?}: bound {b:e} < element {m:e} on shells ({s1},{s2})"
                    );
                    if m > 1e-12 {
                        worst_ratio = worst_ratio.max(m / b);
                    }
                }
            }
            // sanity: the bound is not absurdly loose where it matters
            assert!(
                worst_ratio > 1e-3,
                "{basis_name} {op:?}: bound looser than 1000x"
            );
        }
    }
}

/// The screen drops a growing share of pairs as the chain lengthens.
#[test]
fn screen_drops_far_pairs() {
    let count = |n: usize| {
        let prep = PreparedBasis::new(&alkane(n), &basis::bundled("def2-svp").unwrap()).unwrap();
        let screen = PairScreen::new(&prep, ScreenOp::Overlap, DEFAULT_PAIR_THRESHOLD);
        let nsh = prep.nshells();
        let kept = (0..nsh)
            .flat_map(|a| (0..=a).map(move |b| (a, b)))
            .filter(|&(a, b)| screen.keep(a, b))
            .count();
        (kept, nsh * (nsh + 1) / 2)
    };
    let (k16, t16) = count(16);
    let (k48, t48) = count(48);
    assert!(k16 < t16 && k48 < t48);
    // kept pairs per shell stay bounded as the chain grows: roughly linear
    let per16 = k16 as f64 / t16 as f64;
    let per48 = k48 as f64 / t48 as f64;
    assert!(
        per48 < per16,
        "kept fraction must fall with size ({per16} -> {per48})"
    );
}
