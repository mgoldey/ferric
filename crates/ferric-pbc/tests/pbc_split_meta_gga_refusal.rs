//! A HYBRID meta-GGA on a range-split RS-GDF build is refused by every LIBRARY
//! derivative entry, not only by the Python / CLI request gate (#492 review):
//! the open-shell SCAN0 / TPSSh (and every open-shell hybrid) and, closed shell,
//! M06-2X / r2SCAN0. The pure SCAN / r2SCAN / TPSS are anchored on a split build
//! (`pbc_kmgga_split.rs`) and no longer refused, nor are the closed-shell SCAN0 /
//! TPSSh (`pbc_kmgga_hybrid_split.rs`, #731).
//!
//! `ferric_pbc::rsgdf::split_gate::check_range_split_deriv` refuses the pair
//! because a split hybrid meta-GGA derivative has no anchor, but only the bindings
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

/// RKS: the other hybrid meta-GGAs (M06-2X, r2SCAN0) on a split build are
/// refused by force and by stress (the pure SCAN / r2SCAN / TPSS are anchored,
/// `pbc_kmgga_split.rs`, and so are SCAN0 / TPSSh since #731,
/// `pbc_kmgga_hybrid_split.rs`, where the gate no longer answers: only the
/// Fock guard of this SCAN SCF does); the same functional on an UNSPLIT build
/// still gives a force (control).
#[test]
fn rks_split_hybrid_meta_gga_is_refused_and_unsplit_is_not() {
    let s = fx(true);
    let grid = atom_grid();
    // One SCAN SCF on the split fit is enough: the gate precedes the Fock guard
    // and the functional is checked by name, so the other names reuse it.
    let mut cfg = krks_cfg(&s.cell, "SCAN", Jk::Gdf, &grid);
    cfg.krhf.rsgdf = split_cfg(true);
    let r = solve_krks(&s.cell, &s.prep, Some(&s.aux), &s.mesh, &cfg).unwrap();
    assert!(r.scf.converged);
    for f in ["M06-2X", "r2SCAN0"] {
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
        .expect_err("a split hybrid meta-GGA force has no anchor");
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
        .expect_err("a split hybrid meta-GGA stress has no anchor");
        refused(e, "RKS", f);
    }
    // Control 1: the PURE meta-GGA on the same split build is differentiated.
    for f in ["SCAN", "r2SCAN", "TPSS"] {
        let g = kpoint_rks_gradient(
            &s.cell,
            &s.prep,
            &s.mesh,
            &hcfg(),
            &s.hk,
            s.gjk(),
            &r.scf,
            f,
            &s.grad_cfg(),
        );
        // The SCF is SCAN's, so SCAN must give a finite force. r2SCAN / TPSS
        // differ from that SCF: the only error allowed is the Fock guard's
        // (never the split gate's or any other failure).
        match g {
            Ok(g) => assert!(
                g.grad.iter().all(|v| v.is_finite()),
                "{f}: non-finite force"
            ),
            Err(e) => {
                let e = e.to_string();
                assert!(
                    f != "SCAN"
                        && e.contains(
                            "the Fock matrix rebuilt from the density and the J/K source differs"
                        )
                        && !e.contains("range_split with a force"),
                    "{f}: {e}"
                );
            }
        }
    }
    // Control 2: the same functional on an unsplit build is differentiated.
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
fn uks_split_hybrid_meta_gga_is_refused() {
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
    for f in ["SCAN0", "TPSSh"] {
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
        .expect_err("a split hybrid meta-GGA force has no anchor");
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
        .expect_err("a split hybrid meta-GGA stress has no anchor");
        refused(e, "UKS", f);
    }
}

/// ROKS: the refusal the removed RS-GDF meta-GGA guard used to give, now the
/// split gate's, on both entries; the unsplit RS-GDF force is still computed.
#[test]
fn roks_split_hybrid_meta_gga_is_refused_and_unsplit_is_not() {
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
    for f in ["SCAN0", "TPSSh"] {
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
        .expect_err("a split hybrid meta-GGA force has no anchor");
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
        .expect_err("a split hybrid meta-GGA stress has no anchor");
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

/// The library entries run the FUNCTIONAL gate the bindings run
/// (`check_deriv_functional`, with the actual J/K kind), not only the split
/// gate: an UNSPLIT RS-GDF build handed a hybrid meta-GGA used to pass (no
/// split, so the split gate is silent) and returned an unanchored tau +
/// exact-exchange derivative (#492 review). Since #731 SCAN0 / TPSSh are
/// anchored on RS-GDF for every spin (RKS `pbc_kxcgrad_mgga_hybrid_rsgdf.rs`,
/// UKS / ROKS `pbc_kopen_hybrid_mgga_derivs.rs`), so M06-2X / r2SCAN0 (closed-shell
/// energies only) play the refused role on every entry. The SCF is a converged
/// SCAN one: the gate is by name and precedes the Fock guard. The pure meta-GGA
/// controls above (unsplit RS-GDF SCAN force, RKS and ROKS) are unchanged.
#[test]
fn unsplit_rsgdf_unanchored_hybrid_meta_gga_is_refused_by_every_library_entry() {
    let u = fx(false);
    let grid = atom_grid();
    let mut rcfg = krks_cfg(&u.cell, "SCAN", Jk::Gdf, &grid);
    rcfg.krhf.rsgdf = split_cfg(false);
    let r = solve_krks(&u.cell, &u.prep, Some(&u.aux), &u.mesh, &rcfg).unwrap();
    let mut ucfg = kuks_cfg(&u.cell, "SCAN", Jk::Gdf, &grid);
    ucfg.kuhf.rsgdf = split_cfg(false);
    let ur = solve_kuks(&u.cell, &u.prep, Some(&u.aux), &u.mesh, &ucfg).unwrap();
    let mut ocfg = ro::kroks_cfg(&u.cell, "SCAN", Jk::Gdf, &grid);
    ocfg.rohf.rsgdf = split_cfg(false);
    let or = solve_kroks(&u.cell, &u.prep, Some(&u.aux), &u.mesh, &ocfg).unwrap();
    let gcfg = KUksGradConfig {
        base: u.grad_cfg(),
        ..Default::default()
    };
    let scfg = KUksStressConfig {
        base: u.stress_cfg(),
        ..Default::default()
    };
    let gate = |e: ferric_core::FerricError, f: &str, spin: &str| {
        let s = e.to_string();
        assert!(
            s.contains(&format!(
                "{f}: the k-point {spin} force and stress cover LDA, GGA, global-hybrid, \
                 SCAN / r2SCAN / TPSS, SCAN0 / TPSSh and range-separated hybrid functionals"
            )),
            "{f} {spin}: {s}"
        );
    };
    for f in ["M06-2X", "r2SCAN0"] {
        let e = kpoint_rks_gradient(
            &u.cell,
            &u.prep,
            &u.mesh,
            &hcfg(),
            &u.hk,
            u.gjk(),
            &r.scf,
            f,
            &u.grad_cfg(),
        )
        .expect_err("RS-GDF M06-2X / r2SCAN0 force has no anchor");
        gate(e, f, "RKS");
        let e = kpoint_rks_stress(
            &u.cell,
            &u.prep,
            &u.mesh,
            &hcfg(),
            &u.hk,
            u.sjk(),
            &r.scf,
            f,
            &u.stress_cfg(),
        )
        .expect_err("RS-GDF M06-2X / r2SCAN0 stress has no anchor");
        gate(e, f, "RKS");
        let e = kpoint_uks_gradient(
            &u.cell,
            &u.prep,
            &u.mesh,
            &hcfg(),
            &u.hk,
            u.gjk(),
            &ur.scf,
            f,
            &gcfg,
        )
        .expect_err("open-shell M06-2X / r2SCAN0 force has no anchor");
        gate(e, f, "UKS");
        let e = kpoint_uks_stress(
            &u.cell,
            &u.prep,
            &u.mesh,
            &hcfg(),
            &u.hk,
            u.sjk(),
            &ur.scf,
            f,
            &scfg,
        )
        .expect_err("open-shell M06-2X / r2SCAN0 stress has no anchor");
        gate(e, f, "UKS");
        let e = kpoint_roks_gradient(
            &u.cell,
            &u.prep,
            &u.mesh,
            &hcfg(),
            &u.hk,
            u.gjk(),
            &or.scf,
            f,
            &gcfg,
        )
        .expect_err("open-shell M06-2X / r2SCAN0 force has no anchor");
        gate(e, f, "ROKS");
        let e = kpoint_roks_stress(
            &u.cell,
            &u.prep,
            &u.mesh,
            &hcfg(),
            &u.hk,
            u.sjk(),
            &or.scf,
            f,
            &scfg,
        )
        .expect_err("open-shell M06-2X / r2SCAN0 stress has no anchor");
        gate(e, f, "ROKS");
    }
    // SCAN0 / TPSSh pass the functional gate on every spin on the RS-GDF J (#731).
    for f in ["SCAN0", "TPSSh"] {
        for spin in [
            ferric_pbc::kxcgrad::DerivSpin::Restricted,
            ferric_pbc::kxcgrad::DerivSpin::Unrestricted,
            ferric_pbc::kxcgrad::DerivSpin::RestrictedOpen,
        ] {
            ferric_pbc::kxcgrad::check_deriv_functional(spin, true, f)
                .unwrap_or_else(|e| panic!("{f} {spin:?}: {e}"));
        }
    }
}

/// One rule for forces and stresses: the build's range split must be the
/// config's, in both directions. A split-BUILT source with an unsplit config
/// used to slip past the force entries' meta-GGA split gate (it read the
/// config's split state), while the stresses refused it (#492 review).
#[test]
fn a_build_config_split_mismatch_is_refused_by_forces_and_stresses() {
    let grid = atom_grid();
    let needle = |e: ferric_core::FerricError, built: &str| {
        let s = e.to_string();
        assert!(
            s.contains(&format!("the RS-GDF build {built} the range split")),
            "{s}"
        );
    };
    // Split build, unsplit config, SCAN (passes the split gate, which reads
    // the config): RKS and UKS force and stress.
    let s = fx(true);
    let mut rcfg = krks_cfg(&s.cell, "SCAN", Jk::Gdf, &grid);
    rcfg.krhf.rsgdf = split_cfg(true);
    let r = solve_krks(&s.cell, &s.prep, Some(&s.aux), &s.mesh, &rcfg).unwrap();
    let mut ucfg = kuks_cfg(&s.cell, "SCAN", Jk::Gdf, &grid);
    ucfg.kuhf.rsgdf = split_cfg(true);
    let ur = solve_kuks(&s.cell, &s.prep, Some(&s.aux), &s.mesh, &ucfg).unwrap();
    let unsplit_cfg = split_cfg(false);
    let src = KRsGdfGradSource {
        gdf: &s.gdf,
        cfg: &unsplit_cfg,
        aux: &s.aux,
    };
    let e = kpoint_rks_gradient(
        &s.cell,
        &s.prep,
        &s.mesh,
        &hcfg(),
        &s.hk,
        KGradJk::RsGdf(src),
        &r.scf,
        "SCAN",
        &s.grad_cfg(),
    )
    .expect_err("a split build with an unsplit config must be refused");
    needle(e, "ran");
    let e = kpoint_rks_stress(
        &s.cell,
        &s.prep,
        &s.mesh,
        &hcfg(),
        &s.hk,
        KStressJk::RsGdf(src),
        &r.scf,
        "SCAN",
        &s.stress_cfg(),
    )
    .expect_err("the stress refuses the same mismatch");
    needle(e, "ran");
    let gcfg = KUksGradConfig {
        base: s.grad_cfg(),
        ..Default::default()
    };
    let e = kpoint_uks_gradient(
        &s.cell,
        &s.prep,
        &s.mesh,
        &hcfg(),
        &s.hk,
        KGradJk::RsGdf(src),
        &ur.scf,
        "SCAN",
        &gcfg,
    )
    .expect_err("a split build with an unsplit config must be refused");
    needle(e, "ran");
    // The reverse direction, on a global hybrid (a split meta-GGA config is
    // the split gate's own refusal): an UNSPLIT build with a split config.
    let u = fx(false);
    let mut pcfg = krks_cfg(&u.cell, "PBE0", Jk::Gdf, &grid);
    pcfg.krhf.rsgdf = split_cfg(false);
    let pr = solve_krks(&u.cell, &u.prep, Some(&u.aux), &u.mesh, &pcfg).unwrap();
    let split_c = split_cfg(true);
    let src = KRsGdfGradSource {
        gdf: &u.gdf,
        cfg: &split_c,
        aux: &u.aux,
    };
    let e = kpoint_rks_gradient(
        &u.cell,
        &u.prep,
        &u.mesh,
        &hcfg(),
        &u.hk,
        KGradJk::RsGdf(src),
        &pr.scf,
        "PBE0",
        &u.grad_cfg(),
    )
    .expect_err("an unsplit build with a split config must be refused");
    needle(e, "did not run");
    // Control: the matching unsplit build and config still differentiate a
    // meta-GGA (`rks_split_meta_gga_is_refused_and_unsplit_is_not`).
}
