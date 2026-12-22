//! GW and the closed-shell excitation drivers on a basis with a duplicated
//! shell equal the same drivers on the basis without it, over the retained
//! orbitals only.

#[path = "../../ferric-scf/tests/lindep_common/mod.rs"]
mod lindep_common;

use ferric_gw::bse::{run_bse_tda, run_cis_tda};
use ferric_gw::mo_b::build_full_b;
use ferric_gw::{run_gw, run_u_gw, GwConfig};
use ferric_rpa::PdepRpaConfig;
use ferric_scf::Spin;
use ferric_testkit::lindep::{nh2, water};
use lindep_common::{op, pair, pair_with, same_list, tight, Case};
use ndarray::Array1;

// Both runs of a pair are the same calculation, so they differ by how far each
// iteration stops from its solution. INTEGRATOR: derived, not measured. Print
// the largest difference of each list and tighten to about ten times it; a
// failure is a finding, not a reason to loosen.

/// Excitation energies without a GW step (Ha). `tight()` stops at an RMS density
/// change of 1e-10, so `|dP|_F <= 29 * 1e-10 = 3e-9` in the largest basis here
/// and an orbital energy or a CIS root moves by that times two-electron
/// integrals of order 1 Ha: about 1e-8, with a factor of ten for the constant.
const TOL_CIS: f64 = 1e-7;

/// Quasiparticle energies (Ha): the Newton iteration stops at a step of 1e-7 in
/// each run (2e-7), and the continuation to the real axis magnifies the 1e-8 of
/// the SCF about tenfold near the gap in each (2e-7). The screening adds nothing:
/// full rank is one dense `eigh`.
const TOL_QP: f64 = 5e-7;

/// BSE roots (Ha): a root moves by at most the shift of one occupied and one
/// virtual quasiparticle energy, beside which the kernel's shift is small.
const TOL_BSE: f64 = 2.0 * TOL_QP;

fn rpa() -> PdepRpaConfig {
    PdepRpaConfig {
        trunc_thresh: 0.0,
        need_inv_dielectric_freq: true,
        ..Default::default()
    }
}

/// The dressed tensor holds the retained orbitals: 24, not 24 plus copies.
#[test]
fn dressed_tensor_has_the_retained_shape() {
    for case in &pair(&water()) {
        let b = build_full_b(&case.mol, &case.obs, &case.dfbs, op(), &case.scf, 0, None).unwrap();
        assert_eq!(b.b_full.dim(), (case.dfbs.nbasis(), 24, 24));
        assert_eq!(b.eps_act.len(), 24);
        assert!(b.eps_act.iter().all(|&e| e < 1e5));
    }
}

#[test]
fn quasiparticles_match_and_a_dropped_function_has_none() {
    let c = pair(&water());
    let run = |c: &Case, qp: std::ops::Range<usize>, v: Option<&Array1<f64>>| {
        let cfg = GwConfig::default().with_qp_mos(qp);
        run_gw(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &rpa(), &cfg, v)
    };
    same_list("G0W0", &c, TOL_QP, |c| {
        run(c, 3..7, None).unwrap().eps_qp.to_vec()
    });
    // A v_xc diagonal over every MO column or over the retained ones.
    let dup = &c[1];
    let [full, kept] = [dup.obs.nbasis(), 24].map(|n| {
        let v = Array1::from_elem(n, -0.1);
        run(dup, 3..7, Some(&v)).unwrap().eps_qp
    });
    assert_eq!(full, kept);
    assert!(run(dup, 3..7, Some(&Array1::zeros(23))).is_err());
    assert!(run(dup, 23..25, None).is_err(), "MO 24 is not an orbital");
}

#[test]
fn open_shell_quasiparticles_match() {
    for spin in [Spin::Unrestricted, Spin::RestrictedOpen] {
        let c = pair_with(&nh2(), "cc-pvdz", 1, spin, &tight());
        same_list("U-G0W0", &c, TOL_QP, |c| {
            let cfg = GwConfig::default().with_qp_mos(3..6);
            let r = run_u_gw(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &rpa(), &cfg, None).unwrap();
            r.eps_qp_a.iter().chain(&r.eps_qp_b).copied().collect()
        });
    }
}

/// A frozen core on Kohn-Sham-like orbitals (a v_xc diagonal, so Σ_x with the
/// core enters the shift) keeps its place beside a dropped function: the
/// virtuals end at the last retained MO, and the core is orbital 0.
#[test]
fn frozen_core_quasiparticles_match_with_a_dropped_function() {
    let c = pair(&water());
    let pdep = PdepRpaConfig {
        frozen_core: 1,
        ..rpa()
    };
    let cfg = GwConfig::default().with_qp_mos(3..7).with_frozen_core(1);
    same_list("G0W0 frozen core", &c, TOL_QP, |c| {
        let v = Array1::from_elem(c.obs.nbasis(), -0.1);
        let r = run_gw(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &pdep, &cfg, Some(&v)).unwrap();
        r.eps_qp.to_vec()
    });
}

/// The full TDA spectrum: with padding it had `nocc` extra roots near 1e6 Ha
/// per dropped function.
#[test]
fn cis_spectrum_has_no_padded_root() {
    let c = pair_with(&water(), "sto-3g", 1, Spin::Restricted, &tight());
    same_list("CIS", &c, TOL_CIS, |c| {
        let r = run_cis_tda(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, 0).unwrap();
        assert_eq!((r.nocc, r.nvir), (5, 2));
        r.omega
    });
}

/// The frozen-core `(ia)` space ends at the last retained orbital: one occupied
/// orbital fewer, the same virtuals, no quasiparticle for a dropped function.
#[test]
fn frozen_core_response_space_has_no_padded_virtual() {
    let c = pair_with(&water(), "sto-3g", 1, Spin::Restricted, &tight());
    let pdep = PdepRpaConfig {
        frozen_core: 1,
        ..rpa()
    };
    same_list("CIS frozen core", &c, TOL_CIS, |c| {
        let r = run_cis_tda(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, 1).unwrap();
        assert_eq!((r.nocc, r.nvir, r.eps_qp.len()), (4, 2, 6));
        r.omega
    });
    same_list("BSE frozen core", &c, TOL_BSE, |c| {
        let r = run_bse_tda(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &pdep, 1).unwrap();
        assert_eq!((r.nocc, r.nvir, r.eps_qp.len()), (4, 2, 6));
        r.omega[..3].to_vec()
    });
}
