//! Grid long-range electrostatics (`ferric_scf::grid_lr::GridLrCoulomb`)
//! against the exact long-range terms from libint2.
//!
//! The reference is INDEPENDENT of the grid code: `J^LR` from libint2's
//! 4-centre erf integrals, `V_ne^LR` from its 3-centre Coulomb integrals against a
//! unit Gaussian charge of exponent ω² on each nucleus (`erf(ωr)/r` is that
//! charge's potential), and `E_nn^LR = Σ_{A<B} Z_A Z_B erf(ωR)/R` in closed
//! form. The grid result converges to it as `exp(−c/h²)`; the bars below are
//! a few times the errors measured with the Python prototype on the same
//! molecule (2026-12, ethane def2-SVP, ω = 0.3: |ΔE| = 2e-5 / 2e-7 / 2e-10 at
//! h = 1.5 / 1.2 / 1.0). A defect (a wrong E coefficient, a cart→sph slip, a
//! lost primitive, an FFT normalization) shows as an O(1e-3..1) error.

use ferric_core::basis::{self, BasisSet, Shell};
use ferric_core::mol::Molecule;
use ferric_core::special::erf;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_scf::grid_lr::GridLrCoulomb;
use ndarray::{s, Array2, Array4};
use ndarray_linalg::{Eigh, UPLO};
use std::collections::HashMap;

const OMEGA: f64 = 0.3;

fn ethane() -> (Molecule, PreparedBasis) {
    let path = format!(
        "{}/../../testdata/molecules/alkane_2.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&path).unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
    (mol, prep)
}

/// The core-Hamiltonian guess density `2 C_occ C_occᵀ` (a physical density,
/// so the measured grid errors apply).
fn hcore_density(mol: &Molecule, prep: &PreparedBasis) -> Array2<f64> {
    let s = oneelectron::overlap(prep);
    let h = oneelectron::hcore(prep);
    let (w, v) = s.eigh(UPLO::Upper).unwrap();
    let x = Array2::from_shape_fn(v.dim(), |(i, j)| v[[i, j]] / w[j].sqrt());
    let (_, c) = x.t().dot(&h).dot(&x).eigh(UPLO::Upper).unwrap();
    let nocc = (mol.nelec() / 2) as usize;
    let c = x.dot(&c.slice(s![.., ..nocc]));
    2.0 * c.dot(&c.t())
}

/// Deterministic symmetric density with a dominant diagonal.
fn test_density(n: usize) -> Array2<f64> {
    let a = Array2::from_shape_fn((n, n), |(i, j)| {
        let x = ((i * 37 + j * 11 + 5) % 23) as f64 / 23.0 - 0.4;
        if i == j {
            0.5 + 0.25 * x
        } else {
            0.1 * x * (-0.1 * (i as f64 - j as f64).abs()).exp()
        }
    });
    &a + &a.t()
}

/// `(J^LR[D] + V_ne^LR, E_LR)` from libint2 (see the module docs).
fn exact(mol: &Molecule, prep: &PreparedBasis, d: &Array2<f64>) -> (Array2<f64>, f64) {
    let n = prep.nbasis();
    let (dims, offs) = (prep.shell_dims().to_vec(), prep.shell_offsets().to_vec());
    let ns = prep.nshells();
    // Dense (μν|erf|λσ).
    let mut eri = Array4::<f64>::zeros((n, n, n, n));
    let mut eng = Engine::new_2e(Operator::erf(OMEGA), prep, 0.0).unwrap();
    for a in 0..ns {
        for b in 0..ns {
            for c in 0..ns {
                for e in 0..ns {
                    let Some(blk) = eng.compute_quartet(prep, a, b, c, e) else {
                        continue;
                    };
                    let (na, nb, nc, ne) = (dims[a], dims[b], dims[c], dims[e]);
                    for i in 0..na {
                        for j in 0..nb {
                            for k in 0..nc {
                                for l in 0..ne {
                                    eri[[offs[a] + i, offs[b] + j, offs[c] + k, offs[e] + l]] =
                                        blk[((i * nb + j) * nc + k) * ne + l];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut jm = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                for l in 0..n {
                    s += eri[[i, j, k, l]] * d[[k, l]];
                }
            }
            jm[[i, j]] = s;
        }
    }
    // V_ne^LR from unit-normalized s charges of exponent ω² (one per atom).
    let alpha = OMEGA * OMEGA;
    let mut shells = HashMap::new();
    for a in &mol.atoms {
        shells.insert(
            a.z,
            vec![Shell {
                l: 0,
                pure: false,
                exponents: vec![alpha],
                coefficients: vec![1.0],
            }],
        );
    }
    let charges = BasisSet {
        name: "unit-charges".into(),
        shells,
        ecps: HashMap::new(),
    };
    let aux = PreparedBasis::new(mol, &charges).unwrap();
    let norm = 2f64.powf(0.75) * (std::f64::consts::PI / alpha).powf(0.75);
    // Plain Coulomb against the charge: its potential is erf(ωr)/r.
    let mut e3 = Engine::new_3center(Operator::coulomb(), prep, &aux, 0.0).unwrap();
    let mut v = Array2::<f64>::zeros((n, n));
    for (p, atom) in mol.atoms.iter().enumerate() {
        for a in 0..ns {
            for b in 0..ns {
                let Some(blk) = e3.compute_eri3(prep, &aux, p, a, b) else {
                    continue;
                };
                for i in 0..dims[a] {
                    for j in 0..dims[b] {
                        v[[offs[a] + i, offs[b] + j]] -=
                            atom.z as f64 * blk[i * dims[b] + j] / norm;
                    }
                }
            }
        }
    }
    let mut enn = 0.0;
    for (i, a) in mol.atoms.iter().enumerate() {
        for b in &mol.atoms[..i] {
            let r = ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.zpos - b.zpos).powi(2)).sqrt();
            enn += (a.z * b.z) as f64 * erf(OMEGA * r) / r;
        }
    }
    let e = (d * &(0.5 * &jm + &v)).sum() + enn;
    (jm + v, e)
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
fn converges_to_the_exact_long_range_terms() {
    let (mol, prep) = ethane();
    let d = hcore_density(&mol, &prep);
    let (m_ref, e_ref) = exact(&mol, &prep, &d);
    let mut prev = f64::INFINITY;
    for (h, bar) in [(1.5, 1e-4), (1.2, 1e-6), (1.0, 2e-9)] {
        let g = GridLrCoulomb::new(&prep, OMEGA, h, 10.0, 1e-11, None).unwrap();
        let out = g.build(&d).unwrap();
        let de = (out.energy - e_ref).abs();
        let dm = max_abs(&(&out.matrix - &m_ref));
        eprintln!("h = {h}: |dE| = {de:.3e}, max|dM| = {dm:.3e}");
        assert!(
            de < bar && dm < bar,
            "h = {h}: |dE| = {de:e}, max|dM| = {dm:e}"
        );
        assert!(de < prev, "the error must fall as h shrinks");
        prev = de;
        assert_eq!(out.matrix, out.matrix.t());
    }
}

/// `E` is a quadratic form in `D` and `M` its exact gradient:
/// `E(D + δX) − E(D − δX) = 2δ ⟨M(D), X⟩` holds to rounding at any δ.
#[test]
fn matrix_is_the_exact_derivative_of_the_energy() {
    let (_, prep) = ethane();
    let n = prep.nbasis();
    let d = test_density(n);
    let x = Array2::from_shape_fn((n, n), |(i, j)| {
        ((i * 7 + j * 7 + i * j) % 13) as f64 / 13.0 - 0.5
    });
    let g = GridLrCoulomb::new(&prep, OMEGA, 1.2, 8.0, 1e-11, None).unwrap();
    let dl = 0.25;
    let ep = g.build(&(&d + &(dl * &x))).unwrap().energy;
    let em = g.build(&(&d - &(dl * &x))).unwrap().energy;
    let m = g.build(&d).unwrap().matrix;
    let want = 2.0 * dl * (&m * &x).sum();
    assert!(
        ((ep - em) - want).abs() < 1e-10 * want.abs().max(1.0),
        "{} vs {want}",
        ep - em
    );
}

#[test]
fn refuses_bad_parameters() {
    let (_, prep) = ethane();
    for (w, h, margin, eps) in [
        (0.0, 1.0, 10.0, 1e-11),
        (-0.3, 1.0, 10.0, 1e-11),
        (f64::NAN, 1.0, 10.0, 1e-11),
        (f64::INFINITY, 1.0, 10.0, 1e-11),
        (0.3, 0.0, 10.0, 1e-11),
        (0.3, -1.0, 10.0, 1e-11),
        (0.3, f64::NAN, 10.0, 1e-11),
        (0.3, 1.0, -1.0, 1e-11),
        (0.3, 1.0, f64::INFINITY, 1e-11),
        (0.3, 1.0, 10.0, 0.0),
        (0.3, 1e-4, 10.0, 1e-11),
        (0.3, 1e-20, 10.0, 1e-11),
        (0.3, 1e110, 10.0, 1e-11),
        (1e155, 1.0, 10.0, 1e-11),
        (1e154, 1.0, 10.0, 1e-11),
        (1e-155, 1.0, 10.0, 1e-11),
        // beta finite, but Z (beta/pi)^1.5 overflows the nuclear source.
        (1e110, 1.0, 0.0, 1e-11),
    ] {
        let err = GridLrCoulomb::new(&prep, w, h, margin, eps, None).unwrap_err();
        assert!(err.to_string().contains("grid long-range"), "{err}");
    }
    let g = GridLrCoulomb::new(&prep, OMEGA, 1.5, 6.0, 1e-11, None).unwrap();
    assert!(g.build(&Array2::zeros((3, 3))).is_err());
}

/// A budget below the set-up peak is refused before allocation, as
/// `MemoryExhausted`; one that covers it gives the same result.
#[test]
fn respects_the_memory_budget() {
    let (_, prep) = ethane();
    let err = GridLrCoulomb::new(&prep, OMEGA, 1.0, 10.0, 1e-11, Some(1000)).unwrap_err();
    assert!(matches!(err, FerricError::MemoryExhausted(_)), "{err}");
    let free = GridLrCoulomb::new(&prep, OMEGA, 1.0, 10.0, 1e-11, None).unwrap();
    let roomy = GridLrCoulomb::new(&prep, OMEGA, 1.0, 10.0, 1e-11, Some(1 << 30)).unwrap();
    let d = Array2::<f64>::eye(prep.nbasis());
    // Thread-local grids are summed in scheduling order, so equal to rounding.
    let (a, b) = (
        free.build(&d).unwrap().energy,
        roomy.build(&d).unwrap().energy,
    );
    assert!((a - b).abs() < 1e-10 * a.abs(), "{a} vs {b}");
}

/// The budget bounds the stored grids and a build's scratch TOGETHER, also
/// with no pool installed: a budget that admits construction and the scratch
/// alone, but not both at once, refuses the build.
#[test]
fn a_build_is_budgeted_with_the_stored_grids() {
    let (_, prep) = ethane();
    let d = Array2::<f64>::eye(prep.nbasis());
    // Many threads, so one build's scratch (a grid per thread) exceeds the
    // set-up scratch and the budget below admits construction.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(32)
        .build()
        .unwrap();
    let probe = GridLrCoulomb::new(&prep, OMEGA, 1.0, 10.0, 1e-11, None).unwrap();
    let (stored, scratch) = (probe.memory_bytes(), probe.build_bytes(32));
    let tight = stored + scratch - 1;
    assert!(scratch <= tight);
    let g = GridLrCoulomb::new(&prep, OMEGA, 1.0, 10.0, 1e-11, Some(tight)).unwrap();
    let err = pool.install(|| g.build(&d)).unwrap_err();
    assert!(matches!(err, FerricError::MemoryExhausted(_)), "{err}");
    let g = GridLrCoulomb::new(&prep, OMEGA, 1.0, 10.0, 1e-11, Some(tight + 1)).unwrap();
    pool.install(|| g.build(&d)).unwrap();
}
