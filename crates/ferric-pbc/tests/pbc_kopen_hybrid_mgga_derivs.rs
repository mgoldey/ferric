//! Open-shell (UKS and ROKS) k-point force and stress of the global hybrid
//! meta-GGAs SCAN0 and TPSSh, on the dense-AFT and the RS-GDF J/K (issue #731;
//! #729 lifted their ENERGIES, PySCF-pinned in `pbc_mgga_hybrid_open.rs` /
//! `pbc_open_tpssh_lctmlyp.rs`).
//!
//! The open-shell derivative composes three pieces that are each validated
//! alone: the per-spin exact-exchange derivative of the global hybrid
//! (`K_sigma = K[D_sigma]` scaled by `a`; PBE0 / B3LYP UKS and ROKS,
//! `pbc_kuxcgrad*.rs`), the per-spin tau terms of the pure meta-GGAs
//! (`pbc_kopen_tpss.rs`) and the hybrid's own semilocal remainder. Only the
//! allowlist gate refused the combination, so these are the independent
//! anchors that make lifting it honest:
//!
//! * a singlet UKS / ROKS equals the closed-shell RKS hybrid derivative on the
//!   same J/K (energy, force, stress; independent SCF loops);
//! * on a genuinely polarized H3 doublet (the spin asymmetry is asserted) the
//!   force (one component) and the zz strain derivative equal the central FD
//!   of ferric's own converged SCF energy;
//! * the mutation ledger: the K derivative dropped / scaled twice / unscaled
//!   (dense walk or RS-GDF fit), the other spin's K in the Pulay Fock, the tau
//!   terms dropped or swapped, the ROKS `W` cross term dropped, must each MISS
//!   the (FD-validated) analytic force and stress by more than `MUTANT_BAR`;
//! * on RS-GDF J/K the dense-AFT result of the same cell is the sibling that
//!   must DIFFER (the et-sp fit is not exact), so the route is not the dense
//!   one in disguise.

mod common;
#[path = "kroks_gdf_support/mod.rs"]
mod ro;
#[path = "kuks_mgga_rsgdf_support/mod.rs"]
mod support;

use ferric_core::FerricError;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kgrad::{KGradConfig, KGradMutation};
use ferric_pbc::kuxcgrad::{
    kpoint_roks_gradient, kpoint_uks_gradient, KUSpinMutation, KUksGradConfig, KUksGradient,
};
use ferric_pbc::kuxcstress::{KUStressMutation, KUksStress};
use ferric_pbc::kxcgrad::{KRksGradConfig, KXcMutation};
use ferric_pbc::kxcstress::KXcStressMutation;
use support::*;

const FORCE_BAR: f64 = 1e-7;
const STRESS_BAR: f64 = 5e-7;

type FRes = Result<KUksGradient, FerricError>;
type SRes = Result<KUksStress, FerricError>;

fn grad_cfg(
    grid: &KXcGridT,
    gm: Option<KGradMutation>,
    sm: Option<KUSpinMutation>,
) -> KUksGradConfig {
    KUksGradConfig {
        base: KRksGradConfig {
            grad: KGradConfig {
                budget_bytes: Some(AMPLE),
                mutation: gm,
                ..Default::default()
            },
            grid: grid.clone(),
            exxdiv: Some(ExxDiv::Ewald),
            ..Default::default()
        },
        spin_mutation: sm,
    }
}
type KXcGridT = ferric_pbc::kxcgrad::KXcGrid;

/// One open-shell fixture (UKS or ROKS) behind the same closures.
struct Case {
    name: String,
    asym: f64,
    force: Box<dyn Fn(Option<KXcMutation>, Option<KUSpinMutation>, Option<KGradMutation>) -> FRes>,
    stress: Box<dyn Fn(Option<KXcStressMutation>, Option<KUStressMutation>) -> SRes>,
    fd_force: Box<dyn Fn(&[(usize, usize)]) -> Vec<f64>>,
    fd_stress: Box<dyn Fn(&[(usize, usize)]) -> Vec<f64>>,
}

fn uks_case(cell: ferric_pbc::lattice::Cell, pos: &'static [[f64; 3]], f: &str, jk: Jk) -> Case {
    let fx = std::rc::Rc::new(fixture(cell, [1, 1, 1], f, jk, atom_grid()));
    let (a, b, c, d) = (fx.clone(), fx.clone(), fx.clone(), fx.clone());
    Case {
        name: format!("{f} UKS {jk:?}"),
        asym: spin_asymmetry(&fx),
        force: Box::new(move |xm, sm, gm| {
            let cfg = {
                let mut c = grad_cfg(&a.grid, gm, sm);
                c.base.mutation = xm;
                c
            };
            let h = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
            with_jk(&a, |g, _| {
                kpoint_uks_gradient(
                    &a.cell, &a.prep, &a.mesh, &h, &a.hk, g, &a.res.scf, &a.f, &cfg,
                )
            })
        }),
        stress: Box::new(move |xm, sm| try_stress(&b, xm, sm)),
        fd_force: Box::new(move |comps| fd_scf_force(&c, &h_cell, pos, 1e-4, comps)),
        fd_stress: Box::new(move |comps| fd_scf_stress(&d, 1e-4, comps)),
    }
}

fn roks_case(cell: ferric_pbc::lattice::Cell, pos: &'static [[f64; 3]], f: &str, jk: Jk) -> Case {
    let fx = std::rc::Rc::new(ro::rfixture(cell, [1, 1, 1], f, jk, atom_grid()));
    let (a, b, c, d) = (fx.clone(), fx.clone(), fx.clone(), fx.clone());
    Case {
        name: format!("{f} ROKS {jk:?}"),
        asym: ro::rspin_asymmetry(&fx),
        force: Box::new(move |xm, sm, gm| {
            let cfg = {
                let mut c = grad_cfg(&a.grid, gm, sm);
                c.base.mutation = xm;
                c
            };
            let h = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
            with_built(&a.built, &a.aux, |g, _| {
                kpoint_roks_gradient(
                    &a.cell, &a.prep, &a.mesh, &h, &a.hk, g, &a.res.scf, &a.f, &cfg,
                )
            })
        }),
        stress: Box::new(move |xm, sm| ro::try_rstress(&b, xm, sm)),
        fd_force: Box::new(move |comps| ro::fd_roks_scf_force(&c, &h_cell, pos, 1e-4, comps)),
        fd_stress: Box::new(move |comps| ro::fd_roks_scf_stress(&d, 1e-4, comps)),
    }
}

fn translation_sum(g: &KUksGradient) -> f64 {
    (0..3)
        .map(|x| g.grad.column(x).sum().abs())
        .fold(0.0, f64::max)
}

/// The FD anchor on the H3 doublet: translation sum, one force component and
/// the zz strain against the central FD of the SCF energy.
fn polarized_fd(c: &Case) {
    assert!(c.asym > 0.1, "{}: not polarized", c.name);
    let g = (c.force)(None, None, None).unwrap();
    let sum = translation_sum(&g);
    assert!(amax(&g.grad) > 1e-3 && sum < 1e-10, "sum_A F_A = {sum:e}");
    let fcomps = [(1, 2)];
    let fmiss = force_miss(&g.grad, &(c.fd_force)(&fcomps), &fcomps);
    let comps = [(2, 2)];
    let s = (c.stress)(None, None).unwrap();
    let smiss = stress_miss(&s.de_deps, &(c.fd_stress)(&comps), &comps);
    eprintln!(
        "{} polarized: asym {:.2} sum {sum:.1e} force FD {fmiss:.2e} stress FD {smiss:.2e}",
        c.name, c.asym
    );
    assert!(fmiss < FORCE_BAR, "{} force vs FD {fmiss:e}", c.name);
    assert!(smiss < STRESS_BAR, "{} stress vs FD {smiss:e}", c.name);
}

/// The mutation ledger against the (FD-validated) analytic force / stress.
fn ledger(c: &Case, rsgdf: bool, roks: bool) {
    let g0 = (c.force)(None, None, None).unwrap();
    let s0 = (c.stress)(None, None).unwrap();
    let fmiss = |r: FRes| r.map(|g| diff(&g.grad, &g0.grad)).unwrap_or(f64::INFINITY);
    let smiss = |r: SRes| {
        r.map(|s| mdiff(&s.de_deps, &s0.de_deps))
            .unwrap_or(f64::INFINITY)
    };
    use KGradMutation as G;
    use KUSpinMutation as U;
    let unscaled = if rsgdf {
        G::ExchFitUnscaled
    } else {
        G::ExchDenseUnscaled
    };
    let mut frows = vec![
        (
            "ExchDropped",
            fmiss((c.force)(None, None, Some(G::ExchDropped))),
        ),
        (
            "ExchScaledTwice",
            fmiss((c.force)(None, None, Some(G::ExchScaledTwice))),
        ),
        ("ExchUnscaled", fmiss((c.force)(None, None, Some(unscaled)))),
        (
            "TauDropBeta",
            fmiss((c.force)(None, Some(U::TauDropBeta), None)),
        ),
        (
            "TauSpinSwap",
            fmiss((c.force)(None, Some(U::TauSpinSwap), None)),
        ),
        (
            "TauNoAo",
            fmiss((c.force)(Some(KXcMutation::TauNoAo), None, None)),
        ),
    ];
    frows.push(if roks {
        (
            "RoWDropCross",
            fmiss((c.force)(None, Some(U::RoWDropCross), None)),
        )
    } else {
        (
            "PulayKSwap",
            fmiss((c.force)(None, Some(U::PulayKSwap), None)),
        )
    });
    use KUStressMutation as V;
    let mut srows = vec![
        (
            "ExchDropped",
            smiss((c.stress)(Some(KXcStressMutation::ExchDropped), None)),
        ),
        (
            "ExchScaledTwice",
            smiss((c.stress)(Some(KXcStressMutation::ExchScaledTwice), None)),
        ),
        ("TauDropBeta", smiss((c.stress)(None, Some(V::TauDropBeta)))),
        (
            "TauNoVxcBeta",
            smiss((c.stress)(None, Some(V::TauNoVxcBeta))),
        ),
    ];
    if !roks {
        srows.push(("PulayKSwap", smiss((c.stress)(None, Some(V::PulayKSwap)))));
    }
    for (what, rows) in [("force", frows), ("stress", srows)] {
        for (name, d) in rows {
            eprintln!("  {} {what} {name}: miss {d:.2e}", c.name);
            assert!(
                d > MUTANT_BAR,
                "{} {name} survives the {what}: {d:e}",
                c.name
            );
        }
    }
}

/// Singlet == the closed-shell hybrid on the same J/K: energy, force, stress.
fn singlet_uks(f: &str, jk: Jk) {
    let fx = fixture(h_cell(&H2), [1, 1, 1], f, jk, atom_grid());
    let g = force(&fx, None, None);
    let s = stress(&fx, None, None);
    let (e, rg, rs) = rks_twin(&fx);
    singlet_rows(
        &format!("{f} {jk:?} singlet UKS"),
        (fx.res.scf.energy, e),
        (&g, &s),
        (&rg, &rs),
    );
}

fn singlet_roks(f: &str, jk: Jk) {
    let fx = ro::rfixture(h_cell(&H2), [1, 1, 1], f, jk, atom_grid());
    let g = ro::rforce(&fx, None, None);
    let s = ro::rstress(&fx, None, None);
    let (e, rg, rs) = ro::rks_twin_of(&fx);
    singlet_rows(
        &format!("{f} {jk:?} singlet ROKS"),
        (fx.res.scf.energy, e),
        (&g, &s),
        (&rg, &rs),
    );
}

fn singlet_rows(
    tag: &str,
    (e, er): (f64, f64),
    (g, s): (&KUksGradient, &KUksStress),
    (rg, rs): (
        &ferric_pbc::kxcgrad::KRksGradient,
        &ferric_pbc::kxcstress::KRksStress,
    ),
) {
    let rows = [
        ("energy", (e - er).abs()),
        ("force", diff(&g.grad, &rg.grad)),
        ("force xc_ao", diff(&g.xc_ao, &rg.xc_ao)),
        ("stress", mdiff(&s.de_deps, &rs.de_deps)),
        ("stress xc_ao", mdiff(&s.xc_ao, &rs.xc_ao)),
    ];
    assert!(amax(&g.xc_ao) > 1e-3 && mmax(&s.xc_ao) > 1e-3);
    for (name, d) in rows {
        eprintln!("{tag} vs RKS: {name:<13} {d:.2e}");
        assert!(d < SINGLET_BAR, "{tag} {name}: {d:e}");
    }
}

// ------------------------------------------------------------ dense-AFT J/K

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_uks_scan0_dense_equals_rks() {
    singlet_uks("SCAN0", Jk::Dense);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_roks_scan0_dense_equals_rks() {
    singlet_roks("SCAN0", Jk::Dense);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_uks_tpssh_dense_equals_rks() {
    singlet_uks("TPSSh", Jk::Dense);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_scan0_dense_matches_fd() {
    polarized_fd(&uks_case(h_cell(&H3), &H3, "SCAN0", Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_tpssh_dense_matches_fd() {
    polarized_fd(&uks_case(h_cell(&H3), &H3, "TPSSh", Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_scan0_dense_matches_fd() {
    polarized_fd(&roks_case(h_cell(&H3), &H3, "SCAN0", Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_tpssh_dense_matches_fd() {
    polarized_fd(&roks_case(h_cell(&H3), &H3, "TPSSh", Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan0_dense_mutation_ledger_misses() {
    ledger(
        &uks_case(h_cell(&H3), &H3, "SCAN0", Jk::Dense),
        false,
        false,
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan0_dense_mutation_ledger_misses() {
    ledger(
        &roks_case(h_cell(&H3), &H3, "SCAN0", Jk::Dense),
        false,
        true,
    );
}

// ----------------------------------------------------------------- RS-GDF

/// On RS-GDF the closed-shell hybrid meta-GGA derivative is a different
/// route (not lifted by this file), so the singlet anchor is the other
/// open-shell route: a singlet UKS and a singlet ROKS are independent SCF
/// loops and independent derivative drivers (spin-resolved vs the ROHF `W`).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_uks_scan0_rsgdf_equals_singlet_roks() {
    let u = fixture(h_cell(&H2), [1, 1, 1], "SCAN0", Jk::Gdf, atom_grid());
    let r = ro::rfixture(h_cell(&H2), [1, 1, 1], "SCAN0", Jk::Gdf, atom_grid());
    let (gu, su) = (force(&u, None, None), stress(&u, None, None));
    let (gr, sr) = (ro::rforce(&r, None, None), ro::rstress(&r, None, None));
    let rows = [
        ("energy", (u.res.scf.energy - r.res.scf.energy).abs()),
        ("force", diff(&gu.grad, &gr.grad)),
        ("stress", mdiff(&su.de_deps, &sr.de_deps)),
    ];
    assert!(amax(&gu.xc_ao) > 1e-3 && mmax(&su.xc_ao) > 1e-3);
    for (name, d) in rows {
        eprintln!("SCAN0 RS-GDF singlet UKS vs ROKS: {name:<8} {d:.2e}");
        assert!(d < 1e-9, "{name}: {d:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_scan0_rsgdf_matches_fd_and_differs_from_dense() {
    let c = uks_case(h_cell(&H3), &H3, "SCAN0", Jk::Gdf);
    polarized_fd(&c);
    differs_from_dense(&c, &uks_case(h_cell(&H3), &H3, "SCAN0", Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_scan0_rsgdf_matches_fd_and_differs_from_dense() {
    let c = roks_case(h_cell(&H3), &H3, "SCAN0", Jk::Gdf);
    polarized_fd(&c);
    differs_from_dense(&c, &roks_case(h_cell(&H3), &H3, "SCAN0", Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_tpssh_rsgdf_matches_fd() {
    polarized_fd(&uks_case(h_cell(&H3), &H3, "TPSSh", Jk::Gdf));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_scan0_rsgdf_mutation_ledger_misses() {
    ledger(&uks_case(h_cell(&H3), &H3, "SCAN0", Jk::Gdf), true, false);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_scan0_rsgdf_mutation_ledger_misses() {
    ledger(&roks_case(h_cell(&H3), &H3, "SCAN0", Jk::Gdf), true, true);
}

fn differs_from_dense(gdf: &Case, dense: &Case) {
    let a = (gdf.force)(None, None, None).unwrap();
    let b = (dense.force)(None, None, None).unwrap();
    let d = diff(&a.grad, &b.grad);
    eprintln!("{} vs dense force: {d:.2e}", gdf.name);
    assert!(
        d > 1e-6,
        "{}: RS-GDF force equals the dense one ({d:e})",
        gdf.name
    );
}

// ------------------------------------------- range-separated LC-TMLYP

const LC: &str = "HYB_MGGA_XC_LC_TMLYP";

/// The range-separated meta-GGA's mutation ledger: the attenuated exchange
/// (kernel factor, fractions, omega, the K walk itself) and the tau terms.
fn ledger_lc(c: &Case, roks: bool) {
    let g0 = (c.force)(None, None, None).unwrap();
    let s0 = (c.stress)(None, None).unwrap();
    let fmiss = |r: FRes| r.map(|g| diff(&g.grad, &g0.grad)).unwrap_or(f64::INFINITY);
    let smiss = |r: SRes| {
        r.map(|s| mdiff(&s.de_deps, &s0.de_deps))
            .unwrap_or(f64::INFINITY)
    };
    use KGradMutation as G;
    use KUSpinMutation as U;
    let mut frows = vec![
        (
            "ExchDropped",
            fmiss((c.force)(None, None, Some(G::ExchDropped))),
        ),
        (
            "RshNoKernelFactor",
            fmiss((c.force)(None, None, Some(G::RshNoKernelFactor))),
        ),
        (
            "RshSwapFractions",
            fmiss((c.force)(None, None, Some(G::RshSwapFractions))),
        ),
        (
            "RshOmegaScaled",
            fmiss((c.force)(None, None, Some(G::RshOmegaScaled))),
        ),
        (
            "TauDropBeta",
            fmiss((c.force)(None, Some(U::TauDropBeta), None)),
        ),
        (
            "TauNoAo",
            fmiss((c.force)(Some(KXcMutation::TauNoAo), None, None)),
        ),
    ];
    frows.push(if roks {
        (
            "RoWDropCross",
            fmiss((c.force)(None, Some(U::RoWDropCross), None)),
        )
    } else {
        (
            "PulayKSwap",
            fmiss((c.force)(None, Some(U::PulayKSwap), None)),
        )
    });
    use KUStressMutation as V;
    let srows = [
        (
            "ExchDropped",
            smiss((c.stress)(Some(KXcStressMutation::ExchDropped), None)),
        ),
        ("TauDropBeta", smiss((c.stress)(None, Some(V::TauDropBeta)))),
        (
            "TauNoVxcBeta",
            smiss((c.stress)(None, Some(V::TauNoVxcBeta))),
        ),
    ];
    for (what, rows) in [("force", frows), ("stress", srows.to_vec())] {
        for (name, d) in rows {
            // A 1 % error in omega moves this long-range-only (c_sr = 0) force
            // by only ~2e-6: below MUTANT_BAR but 20x the FD anchor's bar
            // (the analytic force matches the FD to < 3e-10), so the anchor
            // is what catches it; that row is held to 10x the FD bar.
            let bar = if name == "RshOmegaScaled" {
                10.0 * FORCE_BAR
            } else {
                MUTANT_BAR
            };
            eprintln!("  {} {what} {name}: miss {d:.2e} (bar {bar:.0e})", c.name);
            assert!(d > bar, "{} {name} survives the {what}: {d:e}", c.name);
        }
    }
}

/// Singlet UKS == singlet ROKS for LC-TMLYP (the closed-shell route is not
/// this file's): independent SCF loops and derivative drivers.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn singlet_uks_lc_tmlyp_equals_singlet_roks() {
    let u = fixture(h_cell(&H2), [1, 1, 1], LC, Jk::Dense, atom_grid());
    let r = ro::rfixture(h_cell(&H2), [1, 1, 1], LC, Jk::Dense, atom_grid());
    let (gu, su) = (force(&u, None, None), stress(&u, None, None));
    let (gr, sr) = (ro::rforce(&r, None, None), ro::rstress(&r, None, None));
    let rows = [
        ("energy", (u.res.scf.energy - r.res.scf.energy).abs()),
        ("force", diff(&gu.grad, &gr.grad)),
        ("stress", mdiff(&su.de_deps, &sr.de_deps)),
    ];
    assert!(amax(&gu.xc_ao) > 1e-3 && mmax(&su.xc_ao) > 1e-3);
    for (name, d) in rows {
        eprintln!("LC-TMLYP singlet UKS vs ROKS: {name:<8} {d:.2e}");
        assert!(d < 1e-9, "{name}: {d:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_lc_tmlyp_dense_matches_fd() {
    polarized_fd(&uks_case(h_cell(&H3), &H3, LC, Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_lc_tmlyp_dense_matches_fd() {
    polarized_fd(&roks_case(h_cell(&H3), &H3, LC, Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_uks_lc_tmlyp_rsgdf_matches_fd_and_differs_from_dense() {
    let c = uks_case(h_cell(&H3), &H3, LC, Jk::Gdf);
    polarized_fd(&c);
    differs_from_dense(&c, &uks_case(h_cell(&H3), &H3, LC, Jk::Dense));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn polarized_roks_lc_tmlyp_rsgdf_matches_fd() {
    polarized_fd(&roks_case(h_cell(&H3), &H3, LC, Jk::Gdf));
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_lc_tmlyp_dense_mutation_ledger_misses() {
    ledger_lc(&uks_case(h_cell(&H3), &H3, LC, Jk::Dense), false);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_lc_tmlyp_dense_mutation_ledger_misses() {
    ledger_lc(&roks_case(h_cell(&H3), &H3, LC, Jk::Dense), true);
}
