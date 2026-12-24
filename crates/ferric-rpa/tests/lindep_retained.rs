//! RPA on a basis with a duplicated shell equals RPA on the basis without it.

#[path = "../../ferric-scf/tests/lindep_common/mod.rs"]
mod lindep_common;

use ferric_rpa::dist_rpa::ring_drpa_energy;
use ferric_rpa::{
    exact_drpa_config, run_pdep_rpa, run_rpa_variants, run_rpax, Chi0Backend, PdepRpaConfig,
    RingIntegrals, RpaVariantsConfig,
};
use ferric_scf::Spin;
use ferric_tensors::dist::fake::run_ranks;
use ferric_testkit::lindep::{nh2, water};
use lindep_common::{op, pair, pair_with, same, same_list, tight, Case};

/// Ten times the density threshold of the two separate SCFs (`tight`), which a
/// correlation energy follows to first order. Measured: 2.5e-14 to 3.0e-14 Eh.
const E_BAR: f64 = 1e-9;

/// The Laplace range is set by the largest virtual energy, 1e6 with padding.
#[test]
fn drpa_with_dense_and_laplace_chi0() {
    let c = pair(&water());
    let run = |c: &Case, chi0_backend| {
        let cfg = PdepRpaConfig {
            chi0_backend,
            trunc_thresh: 1e-8,
            ..Default::default()
        };
        run_pdep_rpa(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &cfg)
            .unwrap()
            .e_rpa
    };
    let dense = same("dRPA, dense chi0", &c, E_BAR, |c| {
        run(c, Chi0Backend::Dense)
    });
    let lap = same("dRPA, Laplace chi0", &c, E_BAR, |c| {
        run(c, Chi0Backend::Laplace { n_quad: 7 })
    });
    assert!((dense - lap).abs() < 1e-2, "{dense} vs {lap}");
}

/// The distributed energy counts its virtuals itself, apart from the serial
/// one: a dropped function must not come back as a virtual on any rank.
#[test]
fn distributed_drpa() {
    let c = pair(&water());
    let _ = same("dRPA over two ranks", &c, E_BAR, |c| {
        let cfg = exact_drpa_config(1, None);
        let sys = (&c.mol, &c.obs, &c.dfbs);
        let ranks = run_ranks(2, |comm| {
            ring_drpa_energy(comm, sys, op(), &c.scf, &cfg, 1 << 40).unwrap()
        });
        let e: Vec<f64> = ranks.iter().map(|r| r.0.result.e_rpa).collect();
        assert_eq!(e[0].to_bits(), e[1].to_bits());
        e[0]
    });
}

/// The ring problem re-diagonalizes the virtual block, where a zero column
/// came back as a virtual at 0 Ha and added low spurious stability roots.
#[test]
fn ring_variants_and_their_stability() {
    for (mol, spin) in [(water(), Spin::Restricted), (nh2(), Spin::Unrestricted)] {
        let c = pair_with(&mol, "sto-3g", 1, spin, &tight());
        let run = |c: &Case| {
            let cfg = RpaVariantsConfig::default();
            run_rpa_variants(&c.mol, &c.obs, &c.dfbs, op(), &c.scf, &cfg).unwrap()
        };
        same_list("channel dimensions", &c, 0.5, |c| {
            run(c).stability.iter().map(|s| s.dim as f64).collect()
        });
        same_list("lowest eigenvalues", &c, 1e-6, |c| {
            run(c)
                .stability
                .iter()
                .flat_map(|s| [s.min_eig_a_minus_b, s.min_eig_a_plus_b])
                .collect()
        });
        same_list("energies", &c, 1e-7, |c| {
            let r = run(c);
            let e = r.variants.iter().map(|(_, o)| o.energy().unwrap_or(0.0));
            e.chain([r.mp2, r.direct_mp2]).collect()
        });
    }
    let c = pair_with(&water(), "sto-3g", 1, Spin::Restricted, &tight());
    let _ = same("RPAx", &c, E_BAR, |c| {
        let ints = RingIntegrals::Ri(&c.dfbs);
        run_rpax(&c.mol, &c.obs, ints, op(), &c.scf, 0, None)
            .unwrap()
            .e_corr
            .expect("water is stable")
    });
}
