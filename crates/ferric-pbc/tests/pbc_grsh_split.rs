//! Gamma-point range-separated hybrids on a RANGE-SPLIT RS-GDF build
//! (`GammaRshSizing::range_split`; the split gate used to refuse the pair with "range_split would
//! shape only the Gamma J, never the attenuated K").
//!
//! PHYSICS hypothesis: the exchange is `K = c_sr K[1/r] + (c_lr - c_sr) K[erf] + v_M S D S`. The
//! split partitions the SHORT-RANGE real-space sums of the full-Coulomb fit `K[1/r]` (and the
//! Gamma J); the erf-attenuated fit is a pure G-space fit with no short-range sum, so there is
//! nothing in it to move. The pair is therefore well defined: the energy equals the unsplit RSH
//! energy to the fit's truncation, and the routed 1x1x1 force and stress (which differentiate the
//! exchange's own fit along its partition, the full piece split and the attenuated piece as it
//! was) are the derivatives of the split energy.
//!
//! ARTIFACT hypotheses: (1) "the split RSH force passes FD because the split never reached the
//! exchange" -- `SplitNoSmoothOverlap` (a split-only term of the fit derivative) must move the
//! routed force, which it cannot if the exchange's fit ran unsplit; (2) "the energy agrees
//! because nothing moved" -- the split energy is NOT the unsplit one bit for bit, and the
//! derivative is compared with FD of the SPLIT energy rebuilt at every displacement.

mod common;
#[path = "grsh_rsgdf_support/mod.rs"]
mod gs;
#[path = "krsh_rsgdf_force_support/mod.rs"]
mod rs;

use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::kgrad::KGradMutation;
use gs::*;

const FD_BAR: f64 = 5e-8;

fn energy_split_and_unsplit(sp: Sp, atoms: &[[f64; 3]]) -> (f64, f64) {
    SPLIT.with(|s| s.set(None));
    let u = gamma_run(cell_at(atoms), sp, CAM, ExxDiv::Ewald, Jk::RsGdf)
        .scf
        .energy;
    SPLIT.with(|s| s.set(Some(1.0)));
    let s = gamma_run(cell_at(atoms), sp, CAM, ExxDiv::Ewald, Jk::RsGdf)
        .scf
        .energy;
    (s, u)
}

/// The split CAM-B3LYP energy is the unsplit one to the fit's truncation (not bit for bit: the
/// split moved something) for all three spin treatments.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn split_rsh_energy_is_the_unsplit_one_to_the_fit_truncation() {
    for (sp, atoms) in [
        (Sp::Rks, &H2[..]),
        (Sp::Uks, &H3D[..]),
        (Sp::Roks, &H3D[..]),
    ] {
        let (s, u) = energy_split_and_unsplit(sp, atoms);
        eprintln!(
            "{sp:?}: split {s:.12} unsplit {u:.12} diff {:.2e}",
            (s - u).abs()
        );
        assert!((s - u).abs() < 1e-9, "{sp:?}: {:e}", (s - u).abs());
        assert_ne!(s.to_bits(), u.to_bits(), "{sp:?}: the split changed no bit");
    }
}

/// The routed force on the split exchange vs FD of the SPLIT energy (RS-GDF J and exchange fits
/// and the SCF rebuilt at every displacement), RKS CAM-B3LYP, and the split-only
/// `SplitNoSmoothOverlap` term moves it (the exchange's fit really ran the split).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn split_rsh_rks_force_matches_fd_and_sees_the_split_term() {
    SPLIT.with(|s| s.set(Some(1.0)));
    let x = ExxDiv::Ewald;
    let g = gamma_run(cell_at(&H2), Sp::Rks, CAM, x, Jk::RsGdf);
    let gf = gamma_force(&g).unwrap();
    for (a, c) in [(0, 2), (1, 0)] {
        let d = fd_force(Sp::Rks, CAM, x, (a, c, 1e-4));
        let miss = (gf.grad[(a, c)] - d).abs();
        eprintln!(
            "RKS ({a},{c}): analytic {:+.10e} FD {d:+.10e} miss {miss:.2e}",
            gf.grad[(a, c)]
        );
        assert!(miss < FD_BAR, "({a},{c}): {miss:e}");
    }
    let GCfg::R(d) = &g.cfg else { unreachable!() };
    let m = ferric_pbc::gamma_rsh::gamma_rks_rsh_gradient(
        &g.cell,
        &g.prep,
        &hcore_cfg(),
        &g.scf,
        d,
        &g.ex,
        &ferric_pbc::kgrad::KGradConfig {
            mutation: Some(KGradMutation::SplitNoSmoothOverlap),
            ..kgrad_cfg()
        },
    )
    .unwrap();
    let moved = diff(&m.grad, &gf.grad);
    eprintln!("SplitNoSmoothOverlap moves the routed force by {moved:.2e}");
    assert!(
        moved > 1e-5,
        "the exchange's fit did not run the split: {moved:e}"
    );
}

/// UKS and ROKS (H3 chain): the routed split force vs FD of the split energy.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn split_rsh_open_shell_forces_match_fd() {
    SPLIT.with(|s| s.set(Some(1.0)));
    let x = ExxDiv::Ewald;
    for sp in [Sp::Uks, Sp::Roks] {
        let g = gamma_run(cell_at(&H3D), sp, CAM, x, Jk::RsGdf);
        let gf = gamma_force(&g).unwrap();
        let (a, c) = (0, 2);
        let d = fd_force(sp, CAM, x, (a, c, 1e-4));
        let miss = (gf.grad[(a, c)] - d).abs();
        eprintln!(
            "{sp:?} ({a},{c}): analytic {:+.10e} FD {d:+.10e} miss {miss:.2e}",
            gf.grad[(a, c)]
        );
        assert!(gf.grad[(a, c)].abs() > 1e-4, "{sp:?}: vacuous component");
        assert!(miss < FD_BAR, "{sp:?}: {miss:e}");
    }
}

/// The routed stress on the split exchange (RKS, UKS) vs FD of the strained split energy.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn split_rsh_stress_matches_fd() {
    SPLIT.with(|s| s.set(Some(1.0)));
    let x = ExxDiv::Ewald;
    for (sp, atoms) in [(Sp::Rks, &H2[..]), (Sp::Uks, &H3D[..])] {
        let g = gamma_run(cell_at(atoms), sp, CAM, x, Jk::RsGdf);
        let st = gamma_stress(&g).unwrap();
        for (i, j) in [(2, 2), (0, 1)] {
            let f2 = fd_strain(sp, CAM, x, (i, j, 2e-4));
            let a = st.de_deps[i][j];
            eprintln!(
                "{sp:?} eps_{i}{j}: analytic {a:+.10e} FD {f2:+.10e} diff {:.2e}",
                (a - f2).abs()
            );
            assert!(
                (a - f2).abs() < 2e-7,
                "{sp:?} ({i},{j}): {:e}",
                (a - f2).abs()
            );
        }
    }
}
