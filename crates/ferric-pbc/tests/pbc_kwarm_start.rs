//! Warm starts of the retaining k-point drivers (`solve_krhf_keep_with_guess`,
//! `solve_krks_keep_with_guess`), the start the CLI k-point optimizer hands
//! each step (the previous step's converged `D(k)`, src/periodic.rs
//! `KWarmStart` in ferric-cli).
//!
//! Anchor: at geometry B, the SCF started from the converged densities of a
//! DISPLACED geometry A (one atom moved 0.05 Bohr, a typical optimizer step)
//! reaches the cold (core-guess) energy of B within 1e-10 Ha/cell, in fewer
//! iterations; `None` is bitwise the plain `_keep` driver. Mesh 1x1x3 (has
//! q != 0 classes), H2 in a 4 Bohr cell: RHF / STO-3G on dense AFT, PBE /
//! 6-31G on RS-GDF (STO-3G PBE converges in 4 iterations from either start).
//!
//! Measured on the CLI (H2 cc-pVDZ / RS-GDF 2x2x2, 5-step optimize): steps 2-6
//! take 32 vs 40 SCF iterations (RHF) and 23 vs 30 (PBE), same final energy to
//! 1e-10.
//!
//! Artifact hypothesis: if the guess were dropped (core start), the warm run
//! takes the cold iteration count (the `<` assertion fails); if a stale
//! guess leaked into the converged state (thresholds not met from the new
//! start), the energies differ by far more than 1e-10.
//!
//! Mutation record (2026-12-05): kscf.rs `solve_krhf_keep_with_guess` passing
//! `None` instead of `dm0` to the injected SCF:
//! `krhf_warm_start_from_a_displaced_geometry_reconverges` FAILS
//! (iterations not fewer).

mod common;

use common::*;
use ferric_core::basis;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdft::{solve_krks_keep, solve_krks_keep_with_guess, KRksConfig};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kscf::{solve_krhf_keep, solve_krhf_keep_with_guess, KJkKind, KRhfConfig};
use ferric_pbc::lattice::Cell;
use ferric_pbc::rsgdf::kpoint::KRsGdfConfig;
use ferric_pbc::rsgdf::RsGdfConfig;

const AMPLE: usize = 1 << 30;

/// H2 in the 4 Bohr cube with atom 1 moved by `dz` Bohr along z.
fn cell_at(dz: f64) -> Cell {
    let mut pos = H2_ATOMS;
    pos[1][2] += dz;
    Cell::new(hydrogens(&pos), cubic(4.0)).unwrap()
}

#[test]
fn krhf_warm_start_from_a_displaced_geometry_reconverges() {
    let bs = pyscf_sto3g_h();
    let (a, b) = (cell_at(0.05), cell_at(0.0));
    let (pa, pb) = (prep_for(&a, &bs), prep_for(&b, &bs));
    let ma = KPointMesh::gamma_centred(&a, [1, 1, 3]).unwrap();
    let mb = KPointMesh::gamma_centred(&b, [1, 1, 3]).unwrap();
    let cfg = |c: &Cell| {
        let mut k = KRhfConfig::for_cell(c, ExxDiv::Ewald);
        k.hcore = PeriodicHcoreConfig::with_omega(0.8);
        k
    };
    let (ra, _) = solve_krhf_keep(&a, &pa, None, &ma, &cfg(&a)).unwrap();
    let (cold, _) = solve_krhf_keep(&b, &pb, None, &mb, &cfg(&b)).unwrap();
    let (none, _) = solve_krhf_keep_with_guess(&b, &pb, None, &mb, &cfg(&b), None).unwrap();
    assert_eq!(none.energy.to_bits(), cold.energy.to_bits());
    assert_eq!(none.iterations, cold.iterations);
    let (warm, _) =
        solve_krhf_keep_with_guess(&b, &pb, None, &mb, &cfg(&b), Some(&ra.densities)).unwrap();
    eprintln!(
        "kRHF: cold {:.15} ({} it), warm {:.15} ({} it), d {:.1e}",
        cold.energy,
        cold.iterations,
        warm.energy,
        warm.iterations,
        warm.energy - cold.energy
    );
    assert!(cold.converged && warm.converged);
    assert!((warm.energy - cold.energy).abs() <= 1e-10);
    assert!(warm.iterations < cold.iterations);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn krks_warm_start_from_a_displaced_geometry_reconverges() {
    let bs = pyscf_631g_h();
    let (a, b) = (cell_at(0.05), cell_at(0.0));
    let (pa, pb) = (prep_for(&a, &bs), prep_for(&b, &bs));
    let aux = |c: &Cell| {
        PreparedBasis::new(c.mol(), &basis::bundled("cc-pvdz-ri").unwrap()).unwrap()
    };
    let (xa, xb) = (aux(&a), aux(&b));
    let ma = KPointMesh::gamma_centred(&a, [1, 1, 3]).unwrap();
    let mb = KPointMesh::gamma_centred(&b, [1, 1, 3]).unwrap();
    let cfg = |c: &Cell| {
        let mut k = KRksConfig::new(c, ExxDiv::Ewald, "PBE");
        k.krhf.hcore = PeriodicHcoreConfig::with_omega(0.8);
        k.krhf.jk = KJkKind::RsGdf;
        k.krhf.rsgdf = KRsGdfConfig {
            gdf: RsGdfConfig {
                omega: 0.8,
                exxdiv: ExxDiv::Ewald,
                budget_bytes: Some(AMPLE),
                ..Default::default()
            },
            mutation: None,
        };
        k.grid.n_radial = 30;
        k.grid.n_angular = 110;
        k
    };
    let (ra, _) = solve_krks_keep(&a, &pa, Some(&xa), &ma, &cfg(&a)).unwrap();
    let (cold, _) = solve_krks_keep(&b, &pb, Some(&xb), &mb, &cfg(&b)).unwrap();
    let (warm, _) =
        solve_krks_keep_with_guess(&b, &pb, Some(&xb), &mb, &cfg(&b), Some(&ra.scf.densities))
            .unwrap();
    eprintln!(
        "kRKS: cold {:.15} ({} it), warm {:.15} ({} it), d {:.1e}",
        cold.scf.energy,
        cold.scf.iterations,
        warm.scf.energy,
        warm.scf.iterations,
        warm.scf.energy - cold.scf.energy
    );
    assert!((warm.scf.energy - cold.scf.energy).abs() <= 1e-10);
    assert!(warm.scf.iterations < cold.scf.iterations);
}
