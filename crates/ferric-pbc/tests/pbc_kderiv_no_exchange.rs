//! k-point RS-GDF force and stress with NO exact exchange (`kderiv` module
//! doc, "No exchange"): the fit derivative runs the q = 0 class alone, the
//! Fock guard builds J alone, and the `_keep` drivers retain the Coulomb-only
//! fit ([`KRsGdf::build_coulomb_only`]).
//!
//! Anchors (all BITWISE, `==` on the `f64` bits):
//!
//! * `pure_force_and_stress_are_bitwise_the_every_class_loop` — PBE on a
//!   mesh with TRIM AND non-TRIM q ≠ 0 classes (2x1x3): the force and stress
//!   on the retained Coulomb-only fit, and on a full [`KRsGdf::build`] with the
//!   skip, equal the every-class loop on the full build
//!   ([`KGradMutation::AllQClasses`] / [`KStressMutation::AllQClasses`],
//!   the path before the skip; its guard still builds K).
//! * the same test, PBE0: exchange present, nothing is skipped, production
//!   equals the oracle (catches a skip that ignores the exchange list).
//! * a hybrid derivative on a Coulomb-only fit is a typed error.
//!
//! Artifact hypothesis: if a skipped q ≠ 0 class carried anything (a Coulomb
//! or G = 0 term), the skip moves the force on this mesh by a finite amount
//! (never by 0); on a 1x1x1 mesh it could not, so the mesh has q ≠ 0 classes.
//! A skipped class can only add signed zeros, which cannot change a finite
//! accumulator started at +0, so the comparison is exact.
//!
//! Mutation record (2026-12-05): see the report of the commit that added
//! this file (`q0_only` ignoring the exchange list -> the PBE0 case FAILS;
//! the skip also dropping q = 0 -> the PBE case FAILS; the KS force guard's
//! `with_k` inverted -> the PBE0 guard refuses -> FAILS).

mod common;

use common::*;
use ferric_core::basis;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::PeriodicGridConfig;
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdft::{solve_krks_keep, KRksConfig};
use ferric_pbc::kgrad::{KGradConfig, KGradJk, KGradMutation, KRsGdfGradSource};
use ferric_pbc::kpts::{KPointMesh, MeshCentring};
use ferric_pbc::kscf::{KJkKind, KRetainedJk, KScfConfig};
use ferric_pbc::kstress::{KStressConfig, KStressJk, KStressMutation};
use ferric_pbc::kxcgrad::{kpoint_rks_gradient, KRksGradConfig, KXcGrid};
use ferric_pbc::kxcstress::{kpoint_rks_stress, KRksStressConfig};
use ferric_pbc::lattice::Cell;
use ferric_pbc::rsgdf::kpoint::{KRsGdf, KRsGdfConfig};
use ferric_pbc::rsgdf::RsGdfConfig;

const ATOMS: [[f64; 3]; 2] = [[0.3, 0.2, 0.1], [0.35, 0.12, 1.5]];

fn grid() -> PeriodicGridConfig {
    PeriodicGridConfig::with_size(30, 110)
}

fn cfg(cell: &Cell, functional: &str) -> KRksConfig {
    let mut c = KRksConfig::new(cell, ExxDiv::Ewald, functional);
    c.krhf.scf = KScfConfig {
        energy_conv: 1e-12,
        grad_conv: 1e-9,
        max_iter: 200,
        ..Default::default()
    };
    c.krhf.hcore = PeriodicHcoreConfig::with_omega(0.8);
    c.krhf.jk = KJkKind::RsGdf;
    c.krhf.rsgdf = KRsGdfConfig {
        gdf: RsGdfConfig {
            omega: 1.0,
            budget_bytes: Some(1 << 31),
            ..Default::default()
        },
        mutation: None,
    };
    c.grid = grid();
    c
}

fn grad_cfg(m: Option<KGradMutation>) -> KRksGradConfig {
    KRksGradConfig {
        grad: KGradConfig {
            mutation: m,
            ..Default::default()
        },
        grid: KXcGrid::Atom(grid()),
        exxdiv: Some(ExxDiv::Ewald),
        ..Default::default()
    }
}

fn stress_cfg(m: Option<KStressMutation>) -> KRksStressConfig {
    KRksStressConfig {
        stress: KStressConfig {
            mutation: m,
            ..Default::default()
        },
        grid: KXcGrid::Atom(grid()),
        exxdiv: Some(ExxDiv::Ewald),
        ..Default::default()
    }
}

fn bits<'a>(xs: impl IntoIterator<Item = &'a f64>) -> Vec<u64> {
    xs.into_iter().map(|v| v.to_bits()).collect()
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn pure_force_and_stress_are_bitwise_the_every_class_loop() {
    let cell = Cell::new(hydrogens(&ATOMS), cubic(4.0)).unwrap();
    let mesh = KPointMesh::new(&cell, [2, 1, 3], MeshCentring::Gamma).unwrap();
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let aux = PreparedBasis::new(cell.mol(), &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    for functional in ["PBE", "PBE0"] {
        let pure = functional == "PBE";
        let c = cfg(&cell, functional);
        let (r, kept) = solve_krks_keep(&cell, &prep, Some(&aux), &mesh, &c).unwrap();
        let retained = match &kept.jk {
            KRetainedJk::RsGdf(g) => g,
            _ => unreachable!(),
        };
        assert_eq!(
            retained.is_coulomb_only(),
            pure,
            "{functional}: retained fit"
        );
        // The every-class oracle needs the full build (for PBE0 it IS the
        // retained one; built again here for both, same config and S(k)).
        let full = KRsGdf::build(&cell, &prep, &aux, &mesh, &kept.hk.s, &c.krhf.rsgdf)
            .unwrap()
            .with_exxdiv(c.krhf.exxdiv);
        assert!(!full.is_coulomb_only());
        let src = |gdf| KRsGdfGradSource {
            gdf,
            cfg: &c.krhf.rsgdf,
            aux: &aux,
        };
        let force = |gdf, m| {
            kpoint_rks_gradient(
                &cell,
                &prep,
                &mesh,
                &c.krhf.hcore,
                &kept.hk,
                KGradJk::RsGdf(src(gdf)),
                &r.scf,
                functional,
                &grad_cfg(m),
            )
            .unwrap()
            .grad
        };
        let stress = |gdf, m| {
            kpoint_rks_stress(
                &cell,
                &prep,
                &mesh,
                &c.krhf.hcore,
                &kept.hk,
                KStressJk::RsGdf(src(gdf)),
                &r.scf,
                functional,
                &stress_cfg(m),
            )
            .unwrap()
            .sigma
        };
        let f_oracle = force(&full, Some(KGradMutation::AllQClasses));
        let s_oracle = stress(&full, Some(KStressMutation::AllQClasses));
        let f_kept = force(retained, None);
        let f_full = force(&full, None);
        let s_kept = stress(retained, None);
        eprintln!("{functional}: force {f_kept:?}\n  stress {s_kept:?}");
        assert!(
            f_oracle.iter().any(|v| v.abs() > 1e-4),
            "{functional}: force too small"
        );
        assert_eq!(
            bits(&f_kept),
            bits(&f_oracle),
            "{functional}: force, retained fit"
        );
        assert_eq!(
            bits(&f_full),
            bits(&f_oracle),
            "{functional}: force, full fit"
        );
        assert_eq!(
            bits(s_kept.iter().flatten()),
            bits(s_oracle.iter().flatten()),
            "{functional}: stress, retained fit"
        );
        if pure {
            // A hybrid derivative on the Coulomb-only fit is refused.
            let e = kpoint_rks_gradient(
                &cell,
                &prep,
                &mesh,
                &c.krhf.hcore,
                &kept.hk,
                KGradJk::RsGdf(src(retained)),
                &r.scf,
                "PBE0",
                &grad_cfg(None),
            )
            .expect_err("PBE0 force on a Coulomb-only fit")
            .to_string();
            assert!(e.contains("Coulomb-only"), "{e}");
        }
    }
}
