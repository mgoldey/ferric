//! The segmented low-`l` kernel against libint2, integral by integral.

use super::*;
use crate::engine::Engine;
use crate::engine_pool::ERI_PRECISION;
use crate::operator::Operator;
use ferric_core::basis::{self, BasisSet, Shell};
use ferric_core::mol::Molecule;
use std::collections::HashMap;

/// Every covered quartet of `prep`, in every shell order (so each shell sits
/// in each position), against libint2: per integral within
/// `1e-13 |I| + 1e-15`, and a [`Eval::Zero`] only where libint2 also gives
/// (numerically) zero. Returns the number of quartets compared per total L.
fn check(prep: &PreparedBasis, what: &str) -> [usize; 3] {
    let kern = SegKernel::new(prep, ERI_PRECISION);
    let mut eng = Engine::new_2e(Operator::coulomb(), prep, ERI_PRECISION).unwrap();
    let nsh = prep.nshells();
    let ls = prep.located_shells();
    let cov: Vec<usize> = (0..nsh).filter(|&s| kern.covers_shell(s)).collect();
    let mut counts = [0usize; 3];
    let mut out = [0.0f64; 9];
    for &s1 in &cov {
        for &s2 in &cov {
            for &s3 in &cov {
                for &s4 in &cov {
                    let s = [s1, s2, s3, s4];
                    let l: i32 = s.iter().map(|&x| ls[x].l).sum();
                    let r = kern.eval(s, &mut out);
                    if l > 2 {
                        assert_eq!(r, Eval::NotCovered, "{what} {s:?}: L {l} covered");
                        continue;
                    }
                    let lib = eng
                        .compute_quartet(prep, s1, s2, s3, s4)
                        .map(<[f64]>::to_vec);
                    match r {
                        Eval::NotCovered => panic!("{what} {s:?}: L {l} not covered"),
                        Eval::Zero => {
                            let mx =
                                lib.map_or(0.0, |q| q.iter().fold(0.0f64, |m, x| m.max(x.abs())));
                            assert!(mx < 1e-15, "{what} {s:?}: kernel zero, libint {mx:e}");
                        }
                        Eval::Done(n) => {
                            let q = lib.unwrap_or_else(|| vec![0.0; n]);
                            assert_eq!(q.len(), n, "{what} {s:?}: block length");
                            for (i, (x, y)) in out[..n].iter().zip(&q).enumerate() {
                                assert!(x.is_finite(), "{what} {s:?}[{i}]: kernel {x}");
                                let err = (x - y).abs();
                                assert!(
                                    err <= 1e-13 * y.abs() + 1e-15,
                                    "{what} {s:?}[{i}]: kernel {x:e} vs libint {y:e}"
                                );
                            }
                            counts[l as usize] += 1;
                        }
                    }
                }
            }
        }
    }
    counts
}

fn load(name: &str) -> Molecule {
    Molecule::load_xyz(&format!("../../testdata/molecules/{name}.xyz")).unwrap()
}

#[test]
fn kernel_matches_libint_on_segmented_and_general_shells() {
    let dimer = Molecule::parse_xyz(
        "6\nwater dimer\nO 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0\n\
         O 2.85 0.1 0.2\nH 3.607 0.686 0.2\nH 2.093 0.686 0.2\n",
        0,
        1,
    )
    .unwrap();
    for (m, b) in [
        (dimer, "def2-svp"),
        (load("ch3oh"), "def2-svp"),
        (load("water"), "cc-pvdz"),
        (load("c2h2"), "6-31g"),
    ] {
        let prep = PreparedBasis::new(&m, &basis::bundled(b).unwrap()).unwrap();
        let c = check(&prep, b);
        assert!(c.iter().all(|&n| n > 0), "{b}: some class untested {c:?}");
    }
}

/// One-primitive shells placed so the Boys argument hits 0, grid points,
/// the nearest-point switch and both sides of the asymptotic switch at 40;
/// tight × diffuse contracted pairs on top.
#[test]
fn kernel_matches_libint_at_boys_edges_and_extreme_exponents() {
    let shell = |l: i32, e: f64| Shell {
        l,
        pure: l != 1,
        exponents: vec![e],
        coefficients: vec![1.0],
    };
    let mut bs = BasisSet {
        name: "seg-kernel-test".into(),
        shells: HashMap::new(),
        ecps: HashMap::new(),
    };
    bs.shells.insert(1, vec![shell(0, 1.0), shell(1, 1.0)]);
    bs.shells.insert(
        2,
        vec![
            shell(0, 1.0),
            Shell {
                l: 0,
                pure: true,
                exponents: vec![1e4, 0.01],
                coefficients: vec![0.3, 0.8],
            },
            shell(1, 0.03),
        ],
    );
    for t in [
        0.0f64, 1e-9, 0.05, 0.05000001, 0.1, 0.15, 3.25, 17.35, 39.9, 39.95, 39.99999, 40.0,
        40.00001, 41.0, 60.0,
    ] {
        let r_ang = t.sqrt() / ferric_core::units::ANGSTROM_TO_BOHR;
        let xyz = format!("2\nedge\nH 0 0 0\nHe 0.1 -0.2 {r_ang:.17}\n");
        let m = Molecule::parse_xyz(&xyz, 0, 2).unwrap();
        let prep = PreparedBasis::new(&m, &bs).unwrap();
        check(&prep, &format!("edge T = {t}"));
    }
}

#[test]
fn boys_table_matches_libint() {
    let mut ts: Vec<f64> = vec![
        0.0,
        1e-12,
        39.95,
        39.99999999,
        40.0,
        40.0000001,
        55.0,
        117.0,
    ];
    for k in 0..400 {
        let t0 = k as f64 * 0.1;
        ts.extend([
            t0,
            t0 + 0.0499999999,
            t0 + 0.05,
            t0 + 0.0500000001,
            t0 + 0.0731,
        ]);
    }
    for &t in &ts {
        let lib = crate::engine::boys_fm_chebyshev7(t, 2).unwrap();
        let ours = boys_for_tests(t, 2);
        for m in 0..3 {
            let rel = (ours[m] - lib[m]).abs() / lib[m].abs();
            assert!(
                rel < 5e-15,
                "F_{m}({t}): {} vs libint {} (rel {rel:e})",
                ours[m],
                lib[m]
            );
        }
    }
}

/// d shells, pure p shells and `L > 2` are left to libint2.
#[test]
fn uncovered_shells_and_classes_are_refused() {
    let m = load("water");
    let prep = PreparedBasis::new(&m, &basis::bundled("def2-svp").unwrap()).unwrap();
    let kern = SegKernel::new(&prep, ERI_PRECISION);
    let ls = prep.located_shells();
    let d = (0..prep.nshells()).find(|&s| ls[s].l == 2).unwrap();
    let s0 = (0..prep.nshells()).find(|&s| ls[s].l == 0).unwrap();
    let p = (0..prep.nshells()).find(|&s| ls[s].l == 1).unwrap();
    assert!(!kern.covers_shell(d));
    let mut out = [0.0; 9];
    assert_eq!(kern.eval([d, s0, s0, s0], &mut out), Eval::NotCovered);
    assert_eq!(kern.eval([p, p, p, s0], &mut out), Eval::NotCovered);
    assert!(matches!(kern.eval([p, p, s0, s0], &mut out), Eval::Done(9)));

    let mut bs = BasisSet {
        name: "pure-p".into(),
        shells: HashMap::new(),
        ecps: HashMap::new(),
    };
    bs.shells.insert(
        1,
        vec![Shell {
            l: 1,
            pure: true,
            exponents: vec![0.5],
            coefficients: vec![1.0],
        }],
    );
    let h = Molecule::parse_xyz("1\nh\nH 0 0 0\n", 0, 2).unwrap();
    let prep = PreparedBasis::new(&h, &bs).unwrap();
    assert!(!SegKernel::new(&prep, ERI_PRECISION).covers_shell(0));
}
