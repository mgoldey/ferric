//! Closed-shell k-point force and stress of the range-separated meta-GGA
//! `HYB_MGGA_XC_LC_TMLYP` (libxc 7: omega 0.28, `c_sr = 0`, `c_lr = 1`, a
//! tau-dependent LYP, no VV10), dense-AFT and RS-GDF J/K (mgoldey/ferric#731).
//!
//! The range-separated GGA hybrid derivative (`pbc_krsh_force.rs`,
//! `pbc_krsh_stress.rs`, `pbc_krsh_rsgdf_force.rs`) is generic in
//! `(c_sr, c_lr, omega)` plus a libxc semilocal kernel, and the meta-GGA terms
//! (tau AO term, `V^tau`, tau strain) are generic in the semilocal functional,
//! so the pair composes without new code; the gates refused it by name
//! ("the range-separated meta-GGA (LC-TMLYP) runs as an energy"). This file is
//! the anchor of the pair:
//!
//! * force and stress against the central difference of ferric's own converged
//!   LC-TMLYP SCF energy (4 Bohr cube, H2, 1x1x2 mesh, atom grid, `exxdiv =
//!   ewald` so the mixed Madelung constant is in the energy being
//!   differenced), on the dense-AFT J/K and on RS-GDF (the attenuated fit of
//!   `KRsGdf::build_rsh`);
//! * siblings that must differ: another range-separated functional (the GGA
//!   CAM-B3LYP) and the other J/K;
//! * the mutants that delete the exchange-derivative piece (the kernel factor,
//!   the fractions, omega, the attenuated fit, the Madelung strain) or the tau
//!   piece must each miss the FD-validated derivative.
//!
//! LC-TMLYP has `c_sr = 0` (no short-range exact exchange), so the mutants that
//! only rescale `c_sr` terms are blind on it; the ledger below lists which of
//! the range-separation mutants are live and asserts those.

mod common;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod support;

use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::kgrad::{KGradConfig, KGradMutation};
use ferric_pbc::kstress::{KStressConfig, KStressMutation};
use ferric_pbc::kxcgrad::{
    kpoint_rks_gradient, KRksGradConfig, KRksGradient, KXcGrid, KXcMutation,
};
use ferric_pbc::kxcstress::{kpoint_rks_stress, KRksStress, KRksStressConfig, KXcStressMutation};
use ferric_pbc::lattice::Cell;
use support::*;

const NAME: &str = "HYB_MGGA_XC_LC_TMLYP";
const X: ExxDiv = ExxDiv::Ewald;
const H: f64 = 1e-4;
/// FD bars: the h^2 truncation floors of the CAM-B3LYP rows of
/// `validation_krsh_rsgdf_force.rs` (2e-9 force, 3e-9 strain) with the tau
/// term's own noise; the mutants below miss by >= 1e-3.
const FORCE_BAR: f64 = 1e-7;
const STRESS_BAR: f64 = 5e-7;
const MUTANT_BAR: f64 = 1e-5;

fn cube4(pos: &[[f64; 3]]) -> Cell {
    Cell::new(common::hydrogens(pos), common::cubic(4.0)).unwrap()
}

fn lindep(rsgdf: bool) -> Option<f64> {
    rsgdf.then_some(LINDEP_FD)
}

fn force_with(
    ks: &Ks,
    xm: Option<KXcMutation>,
    gm: Option<KGradMutation>,
) -> Result<KRksGradient, ferric_core::FerricError> {
    let aux = ks.rsgdf.then_some(&ks.sys.aux);
    let jk = ks.kept.grad_jk(aux, &ks.cfg.krhf.rsgdf)?;
    kpoint_rks_gradient(
        &ks.sys.cell,
        &ks.sys.prep,
        &ks.sys.mesh,
        &ks.cfg.krhf.hcore,
        &ks.kept.hk,
        jk,
        &ks.res.scf,
        &ks.f,
        &KRksGradConfig {
            grad: KGradConfig {
                budget_bytes: Some(AMPLE),
                mutation: gm,
                ..Default::default()
            },
            grid: KXcGrid::Atom(grid_cfg()),
            exxdiv: Some(ks.exxdiv),
            mutation: xm,
            ..Default::default()
        },
    )
}

fn stress_with(
    ks: &Ks,
    xm: Option<KXcStressMutation>,
    sm: Option<KStressMutation>,
) -> Result<KRksStress, ferric_core::FerricError> {
    let aux = ks.rsgdf.then_some(&ks.sys.aux);
    let jk = ks.kept.stress_jk(aux, &ks.cfg.krhf.rsgdf)?;
    kpoint_rks_stress(
        &ks.sys.cell,
        &ks.sys.prep,
        &ks.sys.mesh,
        &ks.cfg.krhf.hcore,
        &ks.kept.hk,
        jk,
        &ks.res.scf,
        &ks.f,
        &KRksStressConfig {
            stress: KStressConfig {
                budget_bytes: Some(AMPLE),
                mutation: sm,
                ..Default::default()
            },
            grid: KXcGrid::Atom(grid_cfg()),
            exxdiv: Some(ks.exxdiv),
            mutation: xm,
            ..Default::default()
        },
    )
}

fn run(f: &str, rsgdf: bool) -> Ks {
    ks_run(cube4(&H2_BIG), f, lindep(rsgdf), X)
}

fn strain_fd(f: &str, rsgdf: bool, i: usize, j: usize) -> f64 {
    let cell = cube4(&H2_BIG);
    let e = |t: f64| {
        ks_energy(
            cell.strained(&eps_at(i, j, t)).unwrap(),
            f,
            lindep(rsgdf),
            X,
        )
    };
    (e(H) - e(-H)) / (2.0 * H)
}

fn force_fd(f: &str, rsgdf: bool, a: usize, x: usize) -> f64 {
    ks_fd(&cube4, &H2_BIG, (a, x, H), f, lindep(rsgdf), X)
}

/// Force vs the central FD of the SCF energy, dense and RS-GDF; the other J/K
/// and CAM-B3LYP are the siblings that must differ.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn lc_tmlyp_force_matches_fd_of_the_scf_energy() {
    let mut forces = Vec::new();
    for rsgdf in [false, true] {
        let ks = run(NAME, rsgdf);
        let g = force_with(&ks, None, None).expect("LC-TMLYP force").grad;
        let mut worst = 0.0_f64;
        for (a, x) in [(0, 0), (0, 2), (1, 1)] {
            let fd = force_fd(NAME, rsgdf, a, x);
            let r = (g[(a, x)] - fd).abs();
            eprintln!(
                "LC-TMLYP rsgdf={rsgdf} F({a},{x}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
                g[(a, x)]
            );
            assert!(r.is_finite(), "non-finite residual");
            worst = worst.max(r);
        }
        assert!(worst < FORCE_BAR, "rsgdf={rsgdf}: {worst:e}");
        let cam = ks_force(&run(CAM, rsgdf)).grad;
        let sib = diff(&cam, &g);
        eprintln!("LC-TMLYP rsgdf={rsgdf} vs CAM-B3LYP: {sib:.2e}");
        assert!(sib > 1e-4, "CAM-B3LYP sibling too close");
        forces.push(g);
    }
    let jk = diff(&forces[0], &forces[1]);
    eprintln!("LC-TMLYP dense vs RS-GDF force: {jk:.2e}");
    assert!(jk > 1e-8, "the J/K siblings coincide");
}

/// Stress vs the central FD of the SCF energy under strain, dense and RS-GDF.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn lc_tmlyp_stress_matches_fd_of_the_scf_energy() {
    let mut stresses = Vec::new();
    for rsgdf in [false, true] {
        let ks = run(NAME, rsgdf);
        let s = stress_with(&ks, None, None)
            .expect("LC-TMLYP stress")
            .de_deps;
        let mut worst = 0.0_f64;
        for (i, j) in [(0, 0), (2, 2)] {
            let fd = strain_fd(NAME, rsgdf, i, j);
            let r = (s[i][j] - fd).abs();
            eprintln!(
                "LC-TMLYP rsgdf={rsgdf} dE/de({i},{j}): analytic {:+.10e} FD {fd:+.10e} diff {r:.2e}",
                s[i][j]
            );
            assert!(r.is_finite() && s[i][j].abs() > 1e-3);
            worst = worst.max(r);
        }
        assert!(worst < STRESS_BAR, "rsgdf={rsgdf}: {worst:e}");
        let cam = stress_with(&run(CAM, rsgdf), None, None).unwrap().de_deps;
        let sib = mdiff(&cam, &s);
        eprintln!("LC-TMLYP rsgdf={rsgdf} vs CAM-B3LYP: {sib:.2e}");
        assert!(sib > 1e-4, "CAM-B3LYP sibling too close");
        stresses.push(s);
    }
    let jk = mdiff(&stresses[0], &stresses[1]);
    eprintln!("LC-TMLYP dense vs RS-GDF stress: {jk:.2e}");
    assert!(jk > 1e-8, "the J/K siblings coincide");
}

/// The mutants that delete the exchange-derivative or the tau piece of the
/// FD-validated force each miss it (the unmutated force equals the FD within
/// 1e-7 above, so a mutant that moves the force by more than 1e-5 misses the
/// FD by the same amount). `c_sr = 0` blinds the mutants that rescale only the
/// short-range fraction; the live ones are asserted, the blind ones must move
/// nothing.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn lc_tmlyp_force_mutants_miss_the_fd() {
    use KGradMutation as G;
    let tau = [
        KXcMutation::TauNoAo,
        KXcMutation::TauDoubled,
        KXcMutation::TauNoPoint,
    ];
    let cases: [(bool, Vec<G>); 2] = [
        (
            false,
            vec![
                G::RshNoKernelFactor,
                G::RshKernelOnJ,
                G::RshSwapFractions,
                G::RshOmegaScaled,
                G::RshPlainMadelung,
            ],
        ),
        (
            true,
            vec![
                G::RshFitKeepC0,
                G::RshMadelungUnmixed,
                G::RshPlainMadelung,
                G::RshNoMadelungTerm,
            ],
        ),
    ];
    // `RshFitNoScale` applies coefficient 1 where the attenuated fit's is
    // `c_lr - c_sr`, which IS 1 for LC-TMLYP: an identity here (live for the
    // CAM-type rows of `validation_krsh_rsgdf_force.rs`), asserted to move
    // nothing so a future change of the fractions cannot hide it.
    {
        let ks = run(NAME, true);
        let base = force_with(&ks, None, None).unwrap().grad;
        let m = force_with(&ks, None, Some(G::RshFitNoScale)).unwrap().grad;
        assert_eq!(
            diff(&m, &base),
            0.0,
            "RshFitNoScale is an identity at c_lr - c_sr = 1"
        );
    }
    for (rsgdf, mutants) in cases {
        let ks = run(NAME, rsgdf);
        let base = force_with(&ks, None, None).unwrap().grad;
        for m in mutants {
            let g = force_with(&ks, None, Some(m)).map(|r| r.grad);
            let miss = match g {
                Ok(g) => diff(&g, &base),
                // A refused mutant (a rebuilt-B check) is caught too.
                Err(e) => {
                    eprintln!("LC-TMLYP rsgdf={rsgdf} {m:?}: refused ({e})");
                    continue;
                }
            };
            eprintln!("LC-TMLYP rsgdf={rsgdf} {m:?}: moves the force by {miss:.2e}");
            assert!(
                miss > MUTANT_BAR,
                "{m:?} survives (rsgdf={rsgdf}): {miss:e}"
            );
        }
        for m in tau {
            let miss = diff(&force_with(&ks, Some(m), None).unwrap().grad, &base);
            eprintln!("LC-TMLYP rsgdf={rsgdf} {m:?}: moves the force by {miss:.2e}");
            assert!(
                miss > MUTANT_BAR,
                "{m:?} survives (rsgdf={rsgdf}): {miss:e}"
            );
        }
    }
}

/// The stress counterpart of the force mutants.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn lc_tmlyp_stress_mutants_miss_the_fd() {
    use KStressMutation as S;
    let xc = [
        KXcStressMutation::NoTauStrain,
        KXcStressMutation::TauDoubled,
        KXcStressMutation::TauNoVxc,
    ];
    let cases: [(bool, Vec<S>); 2] = [
        (
            false,
            vec![
                S::RshNoKernelSlope,
                S::RshKernelOnJ,
                S::RshSwapFractions,
                S::RshPlainMadelungStrain,
                S::RshNoLrMadelungStrain,
            ],
        ),
        (
            true,
            vec![
                S::RshFitNoAttenuated,
                S::RshPlainMadelungStrain,
                S::RshNoLrMadelungStrain,
            ],
        ),
    ];
    // `RshFitNoScale`: coefficient 1 for `c_lr - c_sr`, an identity at 1.
    {
        let ks = run(NAME, true);
        let base = stress_with(&ks, None, None).unwrap().de_deps;
        let m = stress_with(&ks, None, Some(S::RshFitNoScale))
            .unwrap()
            .de_deps;
        assert_eq!(
            mdiff(&m, &base),
            0.0,
            "RshFitNoScale is an identity at c_lr - c_sr = 1"
        );
    }
    for (rsgdf, mutants) in cases {
        let ks = run(NAME, rsgdf);
        let base = stress_with(&ks, None, None).unwrap().de_deps;
        for m in mutants {
            let miss = mdiff(&stress_with(&ks, None, Some(m)).unwrap().de_deps, &base);
            eprintln!("LC-TMLYP rsgdf={rsgdf} {m:?}: moves the stress by {miss:.2e}");
            assert!(
                miss > MUTANT_BAR,
                "{m:?} survives (rsgdf={rsgdf}): {miss:e}"
            );
        }
        for m in xc {
            let miss = mdiff(&stress_with(&ks, Some(m), None).unwrap().de_deps, &base);
            eprintln!("LC-TMLYP rsgdf={rsgdf} {m:?}: moves the stress by {miss:.2e}");
            assert!(
                miss > MUTANT_BAR,
                "{m:?} survives (rsgdf={rsgdf}): {miss:e}"
            );
        }
    }
}

/// The library gate (the one both bindings call): the closed-shell pair is
/// admitted on either J/K, the open-shell routes and every other
/// range-separated meta-GGA stay refused with the specific diagnostic.
#[test]
fn closed_shell_lc_tmlyp_gate_admits_both_jk_and_keeps_the_rest_refused() {
    use ferric_pbc::kxcgrad::{check_deriv_functional, DerivSpin};
    for rsgdf in [false, true] {
        check_deriv_functional(DerivSpin::Restricted, rsgdf, NAME)
            .unwrap_or_else(|e| panic!("rsgdf={rsgdf}: {e}"));
        for spin in [DerivSpin::Unrestricted, DerivSpin::RestrictedOpen] {
            let e = check_deriv_functional(spin, rsgdf, NAME)
                .expect_err("open shell")
                .to_string();
            assert!(
                e.contains("open-shell") && e.contains("LC-TMLYP"),
                "{spin:?}: {e}"
            );
        }
    }
}
