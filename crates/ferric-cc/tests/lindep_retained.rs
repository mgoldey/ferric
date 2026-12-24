//! LinLCCD and CCD on a basis with a duplicated shell equal the same solver on
//! the basis without it. The comparison is between two runs of one solver;
//! no number here is a reference value.

#[path = "../../ferric-scf/tests/lindep_common/mod.rs"]
mod lindep_common;

use ferric_cc::ccd::ccd;
use ferric_cc::linlccd::{linlccd, linlccd_spin_orbital, LadderVariant};
use ferric_cc::linlccd_exact::linlccd_exact;
use ferric_cc::linlccd_u::u_linlccd;
use ferric_cc::CcConfig;
use ferric_scf::semicanonical::unrestricted_reference;
use ferric_scf::Spin;
use ferric_testkit::lindep::{nh2, water};
use lindep_common::{op, pair_with, same, tight};

fn cfg() -> CcConfig {
    CcConfig {
        max_iter: 100,
        energy_conv: 1e-10,
        ..Default::default()
    }
}

/// STO-3G keeps the spin-orbital solvers small: 7 orbitals, 2 virtuals.
#[test]
fn closed_shell_solvers() {
    let c = pair_with(&water(), "sto-3g", 1, Spin::Restricted, &tight());
    let v = LadderVariant::Hh;
    let ri = same("LinLCCD", &c, 1e-8, |c| {
        let r = linlccd(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &cfg(), v).unwrap();
        r.correlation_energy
    });
    let so = same("LinLCCD, spin-orbital", &c, 1e-8, |c| {
        let r = linlccd_spin_orbital(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &cfg(), v).unwrap();
        assert!(r.t2.shape().contains(&4), "{:?}", r.t2.shape());
        assert!(!r.t2.shape().contains(&8), "{:?}", r.t2.shape());
        r.correlation_energy
    });
    assert!((ri - so).abs() < 1e-7, "{ri} vs {so}");
    let _ = same("LinLCCD, exact integrals", &c, 1e-8, |c| {
        let r = linlccd_exact(&c.mol, &c.obs, op(), &c.scf, &cfg(), v).unwrap();
        r.correlation_energy
    });
    let _ = same("CCD", &c, 1e-8, |c| {
        let r = ccd(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &cfg()).unwrap();
        r.correlation_energy
    });
}

/// On a semicanonicalized ROHF reference the zero columns sat in front of the
/// virtuals, and the orbital count stopped at them.
#[test]
fn open_shell_linlccd_on_a_semicanonical_rohf_reference() {
    let c = pair_with(&nh2(), "cc-pvdz", 1, Spin::RestrictedOpen, &tight());
    let _ = same("U-LinLCCD", &c, 1e-7, |c| {
        let u = unrestricted_reference(&c.mol, &c.scf).unwrap();
        let r = u_linlccd(&c.mol, &c.obs, &c.dfbs, op(), &u, &cfg(), LadderVariant::Hh).unwrap();
        r.correlation_energy
    });
}
