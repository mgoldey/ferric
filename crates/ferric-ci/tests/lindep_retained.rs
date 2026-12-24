//! CAS-CI, CASSCF and NEVPT2 on a basis with a duplicated shell equal the same
//! methods on the basis without it.

#[path = "../../ferric-scf/tests/lindep_common/mod.rs"]
mod lindep_common;

use ferric_ci::nevpt2::{sc_nevpt2, Nevpt2Config, Nevpt2Reference};
use ferric_ci::{run_cas_ci, run_casscf, CasCiConfig, CasScfConfig, CasScfOptimizer};
use ferric_core::mol::Molecule;
use ferric_scf::Spin;
use lindep_common::{pair_with, same, tight, Case};

fn lih() -> [Case; 2] {
    let mol = Molecule::parse_xyz("2\nLiH\nLi 0 0 0\nH 0 0 1.6\n", 0, 1).unwrap();
    pair_with(&mol, "6-31g", 1, Spin::Restricted, &tight())
}

fn casci(n_active: usize) -> CasCiConfig {
    CasCiConfig {
        n_active,
        n_elec_active: (1, 1),
        active_start: 1,
        conv_thresh: 1e-10,
        ..Default::default()
    }
}

/// Rotating an orbital into a zero column only shrinks its norm, so the
/// optimizer must not see one.
#[test]
fn casscf_and_nevpt2_match() {
    let c = lih();
    let nmo = c[0].nmo();
    for optimizer in [CasScfOptimizer::Bfgs, CasScfOptimizer::AugmentedHessian] {
        let cfg = CasScfConfig {
            n_active: 2,
            n_elec_active: (1, 1),
            n_core: 1,
            optimizer,
            ..Default::default()
        };
        let _ = same("CASSCF", &c, 1e-8, |c| {
            let r = run_casscf(&c.mol, &c.obs, &c.scf, &cfg).unwrap();
            assert!(r.converged);
            assert_eq!(r.mo_coeff.ncols(), nmo);
            r.e_total
        });
        let _ = same("NEVPT2 on CASSCF", &c, 1e-7, |c| {
            let r = run_casscf(&c.mol, &c.obs, &c.scf, &cfg).unwrap();
            let reference = Nevpt2Reference::from_casscf(&r, &cfg).unwrap();
            sc_nevpt2(&c.mol, &c.obs, &reference, &Nevpt2Config::default())
                .unwrap()
                .e_corr
        });
    }
    // On CAS-CI the reference carries the SCF's own padded matrix.
    let cas = casci(2);
    let _ = same("NEVPT2 on CAS-CI", &c, 1e-8, |c| {
        let ci = run_cas_ci(&c.mol, &c.obs, &c.scf, cas).unwrap();
        let reference = Nevpt2Reference::from_casci(&ci, c.scf.mos_r(), &cas).unwrap();
        let r = sc_nevpt2(&c.mol, &c.obs, &reference, &Nevpt2Config::default()).unwrap();
        assert_eq!(r.n_virtual, nmo - 3);
        assert_eq!(r.mo_energy.len(), nmo);
        r.e_corr
    });
}

/// A window over the retained orbitals is the plain one; one more is refused,
/// not filled with a zero orbital.
#[test]
fn active_window_stops_at_the_retained_orbitals() {
    let c = lih();
    let n_active = c[0].nmo() - 1;
    let _ = same("CAS-CI", &c, 1e-8, |c| {
        run_cas_ci(&c.mol, &c.obs, &c.scf, casci(n_active))
            .unwrap()
            .e_total
    });
    let dup = &c[1];
    assert!(run_cas_ci(&dup.mol, &dup.obs, &dup.scf, casci(n_active + 1)).is_err());
}
