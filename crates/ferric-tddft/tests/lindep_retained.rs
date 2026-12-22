//! TDDFT on a basis with a duplicated shell equals TDDFT on the basis without
//! it, root for root over the whole particle-hole space.

#[path = "../../ferric-scf/tests/lindep_common/mod.rs"]
mod lindep_common;

use ferric_scf::Spin;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod, TddftSolver};
use ferric_testkit::lindep::{nh2, water};
use lindep_common::{pair_with, same_list, tight};

/// More roots are asked for than the space holds, so the count of returned
/// ones is its dimension: padding added roots near 1e6 Ha.
#[test]
fn full_spectra_match() {
    for (mol, spin, n_ov) in [
        (water(), Spin::Restricted, 5 * 2),
        (nh2(), Spin::Unrestricted, 5 * 2 + 4 * 3),
    ] {
        let c = pair_with(&mol, "sto-3g", 1, spin, &tight());
        for method in [TddftMethod::Tda, TddftMethod::Casida] {
            let mut cfg = TddftConfig::new(n_ov + 20, method);
            cfg.solver = TddftSolver::Dense;
            same_list("excitation energies", &c, 1e-6, |c| {
                let r = run_tddft(&c.mol, &c.obs, &c.dfbs, &c.scf, &cfg).unwrap();
                assert_eq!(r.excitation_energies.len(), n_ov);
                r.excitation_energies
            });
        }
    }
}

#[test]
fn lowest_roots_match_in_a_larger_space() {
    let c = pair_with(&water(), "cc-pvdz", 1, Spin::Restricted, &tight());
    let mut cfg = TddftConfig::new(3, TddftMethod::Casida);
    cfg.solver = TddftSolver::Dense;
    same_list("roots", &c, 1e-6, |c| {
        let r = run_tddft(&c.mol, &c.obs, &c.dfbs, &c.scf, &cfg).unwrap();
        assert!(r.excitation_energies.iter().all(|&w| w < 10.0));
        r.excitation_energies
    });
}
