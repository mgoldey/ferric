//! SCF-level results on a basis with a duplicated shell equal those on the
//! basis without it: the dropped function is not an orbital of the stability
//! Hessian, of the semicanonical frames or of the second-order steps.
//!
//! The padded columns are exact zeros, so every `Cᵀ F C` gives them energy 0,
//! below every true virtual: they entered as false low-lying orbitals.

mod lindep_common;

use ferric_core::mol::Molecule;
use ferric_core::orbitals::{retained_mo_count, PADDED_ORBITAL_ENERGY};
use ferric_scf::result::eps_span;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::semicanonical::unrestricted_reference;
use ferric_scf::{ScfResult, Spin};
use ferric_testkit::lindep::{nh2, water};
use lindep_common::{pair_with, tight};

fn pair(mol: &Molecule, z: i32, spin: Spin, cfg: &RhfConfig) -> [ScfResult; 2] {
    pair_with(mol, "cc-pvdz", z, spin, cfg).map(|c| c.scf)
}

/// He: the occupied-to-padding rotation has diagonal `-ε_1s` (0.91 Ha), below
/// the lowest true eigenvalue.
#[test]
fn stability_eigenvalues_ignore_dropped_functions() {
    let he = Molecule::parse_xyz("1\nHe\nHe 0.0 0.0 0.0\n", 0, 1).unwrap();
    let cfg = tight().with_check_stability(true);
    for spin in [Spin::Restricted, Spin::Unrestricted] {
        let [plain, dup] = pair(&he, 2, spin, &cfg);
        let low = |r: &ScfResult| {
            let s = r.stability.as_ref().expect("stability was requested");
            assert!(s.converged);
            s.lowest_eigenvalue
        };
        let (a, b) = (low(&plain), low(&dup));
        assert!((a - b).abs() < 1e-4, "internal: {a} vs {b}");
        if let (Some(p), Some(d)) = (&plain.stability_external, &dup.stability_external) {
            let (a, b) = (p.lowest_eigenvalue, d.lowest_eigenvalue);
            assert!((a - b).abs() < 1e-4, "external: {a} vs {b}");
        }
    }
}

#[test]
fn padded_energy_is_not_in_the_spectral_span() {
    let [plain, dup] = pair(&water(), 1, Spin::Restricted, &tight());
    assert_eq!(*dup.eps_r().last().unwrap(), PADDED_ORBITAL_ENERGY);
    let (a, b) = (eps_span(plain.eps_r()), eps_span(dup.eps_r()));
    assert!((a - b).abs() < 1e-6, "{a} vs {b}");
}

/// Re-diagonalizing the virtual block sorted the zero columns to its front.
#[test]
fn semicanonical_frames_keep_the_padding_last() {
    let mol = nh2();
    let [plain, dup] = pair(&mol, 1, Spin::RestrictedOpen, &tight());
    let sp = unrestricted_reference(&mol, &plain).unwrap();
    let sd = unrestricted_reference(&mol, &dup).unwrap();
    let nmo = plain.mos_alpha.ncols();
    for (c, e, want) in [
        (sd.mos_a(), sd.eps_a(), sp.eps_a()),
        (sd.mos_b(), sd.eps_b(), sp.eps_b()),
    ] {
        assert_eq!(retained_mo_count(c).unwrap(), nmo);
        assert_eq!(e.len(), c.ncols());
        assert!(e[nmo..].iter().all(|&x| x == PADDED_ORBITAL_ENERGY));
        for (p, (x, y)) in want.iter().zip(e).enumerate() {
            assert!((x - y).abs() < 1e-6, "MO {p}: {x} vs {y}");
        }
    }
}

#[test]
fn second_order_steps_reach_the_same_energy() {
    let mut newton = tight();
    newton.newton_trigger = 1e-2;
    let mut trah = tight();
    trah.trah_trigger = Some(1e-2);
    for cfg in [&newton, &trah] {
        let _ = pair(&water(), 1, Spin::Restricted, cfg);
        let _ = pair(&nh2(), 1, Spin::Unrestricted, cfg);
        let _ = pair(&nh2(), 1, Spin::RestrictedOpen, cfg);
    }
}

/// `retained` trims both spins and every energy list, and is a borrow when
/// there is nothing to trim.
#[test]
fn retained_trims_only_what_was_dropped() {
    let [plain, dup] = pair(&nh2(), 1, Spin::Unrestricted, &tight());
    assert!(matches!(
        plain.retained().unwrap(),
        std::borrow::Cow::Borrowed(_)
    ));
    let nmo = plain.mos_alpha.ncols();
    let r = dup.retained().unwrap();
    assert_eq!([r.mos_a().ncols(), r.mos_b().ncols()], [nmo; 2]);
    assert_eq!([r.eps_a().len(), r.eps_b().len()], [nmo; 2]);
    assert!(r.eps_a().iter().chain(r.eps_b()).all(|&e| e < 1e5));
}
