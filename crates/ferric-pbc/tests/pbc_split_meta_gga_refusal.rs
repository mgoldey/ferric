//! A meta-GGA on a range-split RS-GDF build is refused by every LIBRARY
//! derivative entry, not only by the Python / CLI request gate (#492 review).
//!
//! `ferric_pbc::rsgdf::split_gate::check_range_split_deriv` refuses the pair
//! because a split meta-GGA derivative has no anchor, but only the bindings
//! called it, so a direct library caller handed `kpoint_{rks,uks,roks}_{gradient,
//! stress}` a split build and a SCAN / r2SCAN / TPSS functional received an
//! unanchored force or stress. The entries now run the same gate before any
//! assembly.
//!
//! The builds here are REAL split builds (the SCF ran on the split fit and the
//! derivative is handed the same split fit); the refusal is the gate's, not a
//! Fock-guard mismatch. Controls: an UNSPLIT RS-GDF meta-GGA derivative is
//! still computed (RKS and ROKS force), and a split non-meta functional (PBE0)
//! passes the gate (the gate's own unit tests and `pbc_kuks_split.rs` anchor
//! the numbers). The closed-shell Gamma route (`gamma_rks_mgga_*_jk`) has its
//! own test in `pbc_gamma_mgga_rsgdf_derivs.rs`.

mod common;
#[path = "kroks_gdf_support/mod.rs"]
mod ro;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use common::*;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::hcore::kpoint::{periodic_hcore_kpts, PeriodicHcoreK};
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdft::solve_krks;
use ferric_pbc::kgrad::{KGradConfig, KGradJk, KRsGdfGradSource};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kroks::solve_kroks;
use ferric_pbc::kstress::{KStressConfig, KStressJk};
use ferric_pbc::kuks::solve_kuks;
use ferric_pbc::kuxcgrad::{kpoint_roks_gradient, kpoint_uks_gradient, KUksGradConfig};
use ferric_pbc::kuxcstress::{kpoint_roks_stress, kpoint_uks_stress, KUksStressConfig};
use ferric_pbc::kxcgrad::{kpoint_rks_gradient, KRksGradConfig, KXcGrid};
use ferric_pbc::kxcstress::{kpoint_rks_stress, KRksStressConfig};
use ferric_pbc::lattice::Cell;
use ferric_pbc::rsgdf::kpoint::{KRsGdf, KRsGdfConfig};
use ferric_pbc::rsgdf::RangeSplit;
use support::*;

fn split_cfg(split: bool) -> KRsGdfConfig {
    let mut c = rsgdf_cfg();
    c.gdf.range_split = split.then(|| RangeSplit::new(1.0));
    c
}

struct Fx {
    cell: Cell,
    prep: PreparedBasis,
    aux: PreparedBasis,
    mesh: KPointMesh,
    hk: PeriodicHcoreK,
    gdf: KRsGdf,
    kc: KRsGdfConfig,
    grid: KXcGrid,
}

fn fx(split: bool) -> Fx {
    let cell = h_cell(&H2);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let aux = prep_for(&cell, &et_sp_aux());
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 1]).unwrap();
    let hk = periodic_hcore_kpts(
        &cell,
        &prep,
        &mesh,
        &PeriodicHcoreConfig::with_omega(OMEGA_HCORE),
    )
    .unwrap();
    let kc = split_cfg(split);
    let gdf = KRsGdf::build(&cell, &prep, &aux, &mesh, &hk.s, &kc)
        .unwrap()
        .with_exxdiv(ExxDiv::Ewald);
    Fx {
        cell,
        prep,
        aux,
        mesh,
        hk,
        gdf,
        kc,
        grid: atom_grid(),
    }
}

impl Fx {
    fn src(&self) -> KRsGdfGradSource<'_> {
        KRsGdfGradSource {
            gdf: &self.gdf,
            cfg: &self.kc,
            aux: &self.aux,
        }
    }
    fn gjk(&self) -> KGradJk<'_> {
        KGradJk::RsGdf(self.src())
    }
    fn sjk(&self) -> KStressJk<'_> {
        KStressJk::RsGdf(self.src())
    }
    fn grad_cfg(&self) -> KRksGradConfig {
        KRksGradConfig {
            grad: KGradConfig {
                budget_bytes: Some(AMPLE),
                ..Default::default()
            },
            grid: self.grid.clone(),
            ..Default::default()
        }
    }
    fn stress_cfg(&self) -> KRksStressConfig {
        KRksStressConfig {
            stress: KStressConfig {
                budget_bytes: Some(AMPLE),
                ..Default::default()
            },
            grid: self.grid.clone(),
            ..Default::default()
        }
    }
}

fn hcfg() -> PeriodicHcoreConfig {
    PeriodicHcoreConfig::with_omega(OMEGA_HCORE)
}

fn refused(e: ferric_core::FerricError, route: &str, f: &str) {
    let s = e.to_string();
    assert!(
        s.contains("range_split with a force or stress is not supported")
            && s.contains(&format!("k-point {route}"))
            && s.contains(f)
            && s.contains("meta-GGA"),
        "{route} {f}: {s}"
    );
}

/// RKS: SCAN, r2SCAN, TPSS and the SCAN0 / TPSSh hybrids on a split build are
/// refused by force and by stress; the same functional on an UNSPLIT build
/// still gives a force (control).
#[test]
fn rks_split_meta_gga_is_refused_and_unsplit_is_not() {
    let s = fx(true);
    let grid = atom_grid();
    // One SCAN SCF on the split fit is enough: the gate precedes the Fock guard
    // and the functional is checked by name, so the other names reuse it.
    let mut cfg = krks_cfg(&s.cell, "SCAN", Jk::Gdf, &grid);
    cfg.krhf.rsgdf = split_cfg(true);
    let r = solve_krks(&s.cell, &s.prep, Some(&s.aux), &s.mesh, &cfg).unwrap();
    assert!(r.scf.converged);
    for f in ["SCAN", "r2SCAN", "TPSS", "SCAN0", "TPSSh"] {
        let e = kpoint_rks_gradient(
            &s.cell,
            &s.prep,
            &s.mesh,
            &hcfg(),
            &s.hk,
            s.gjk(),
            &r.scf,
            f,
            &s.grad_cfg(),
        )
        .expect_err("a split meta-GGA force has no anchor");
        refused(e, "RKS", f);
        let e = kpoint_rks_stress(
            &s.cell,
            &s.prep,
            &s.mesh,
            &hcfg(),
            &s.hk,
            s.sjk(),
            &r.scf,
            f,
            &s.stress_cfg(),
        )
        .expect_err("a split meta-GGA stress has no anchor");
        refused(e, "RKS", f);
    }
    // Control: the same functional on an unsplit build is differentiated.
    let u = fx(false);
    let mut ucfg = krks_cfg(&u.cell, "SCAN", Jk::Gdf, &grid);
    ucfg.krhf.rsgdf = split_cfg(false);
    let ur = solve_krks(&u.cell, &u.prep, Some(&u.aux), &u.mesh, &ucfg).unwrap();
    let g = kpoint_rks_gradient(
        &u.cell,
        &u.prep,
        &u.mesh,
        &hcfg(),
        &u.hk,
        u.gjk(),
        &ur.scf,
        "SCAN",
        &u.grad_cfg(),
    )
    .expect("an unsplit RS-GDF meta-GGA force stays supported");
    assert!(g.grad.iter().all(|v| v.is_finite()) && g.grad.iter().any(|v| v.abs() > 1e-3));
}

/// UKS: the same refusals on the open-shell entries (force and stress).
#[test]
fn uks_split_meta_gga_is_refused() {
    let s = fx(true);
    let grid = atom_grid();
    let mut cfg = kuks_cfg(&s.cell, "SCAN", Jk::Gdf, &grid);
    cfg.kuhf.rsgdf = split_cfg(true);
    let r = solve_kuks(&s.cell, &s.prep, Some(&s.aux), &s.mesh, &cfg).unwrap();
    assert!(r.scf.converged);
    let gcfg = KUksGradConfig {
        base: s.grad_cfg(),
        ..Default::default()
    };
    let scfg = KUksStressConfig {
        base: s.stress_cfg(),
        ..Default::default()
    };
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        let e = kpoint_uks_gradient(
            &s.cell,
            &s.prep,
            &s.mesh,
            &hcfg(),
            &s.hk,
            s.gjk(),
            &r.scf,
            f,
            &gcfg,
        )
        .expect_err("a split meta-GGA force has no anchor");
        refused(e, "UKS", f);
        let e = kpoint_uks_stress(
            &s.cell,
            &s.prep,
            &s.mesh,
            &hcfg(),
            &s.hk,
            s.sjk(),
            &r.scf,
            f,
            &scfg,
        )
        .expect_err("a split meta-GGA stress has no anchor");
        refused(e, "UKS", f);
    }
}

/// ROKS: the refusal the removed RS-GDF meta-GGA guard used to give, now the
/// split gate's, on both entries; the unsplit RS-GDF force is still computed.
#[test]
fn roks_split_meta_gga_is_refused_and_unsplit_is_not() {
    let s = fx(true);
    let grid = atom_grid();
    let mut cfg = ro::kroks_cfg(&s.cell, "SCAN", Jk::Gdf, &grid);
    cfg.rohf.rsgdf = split_cfg(true);
    let r = solve_kroks(&s.cell, &s.prep, Some(&s.aux), &s.mesh, &cfg).unwrap();
    assert!(r.scf.converged);
    let gcfg = KUksGradConfig {
        base: s.grad_cfg(),
        ..Default::default()
    };
    let scfg = KUksStressConfig {
        base: s.stress_cfg(),
        ..Default::default()
    };
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        let e = kpoint_roks_gradient(
            &s.cell,
            &s.prep,
            &s.mesh,
            &hcfg(),
            &s.hk,
            s.gjk(),
            &r.scf,
            f,
            &gcfg,
        )
        .expect_err("a split meta-GGA force has no anchor");
        refused(e, "ROKS", f);
        let e = kpoint_roks_stress(
            &s.cell,
            &s.prep,
            &s.mesh,
            &hcfg(),
            &s.hk,
            s.sjk(),
            &r.scf,
            f,
            &scfg,
        )
        .expect_err("a split meta-GGA stress has no anchor");
        refused(e, "ROKS", f);
    }
    let u = fx(false);
    let mut ucfg = ro::kroks_cfg(&u.cell, "SCAN", Jk::Gdf, &grid);
    ucfg.rohf.rsgdf = split_cfg(false);
    let ur = solve_kroks(&u.cell, &u.prep, Some(&u.aux), &u.mesh, &ucfg).unwrap();
    let ugcfg = KUksGradConfig {
        base: u.grad_cfg(),
        ..Default::default()
    };
    let g = kpoint_roks_gradient(
        &u.cell,
        &u.prep,
        &u.mesh,
        &hcfg(),
        &u.hk,
        u.gjk(),
        &ur.scf,
        "SCAN",
        &ugcfg,
    )
    .expect("an unsplit RS-GDF ROKS meta-GGA force stays supported");
    assert!(g.grad.iter().all(|v| v.is_finite()));
}
