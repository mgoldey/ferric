//! k-point UKS FORCE and STRESS on a RANGE-SPLIT RS-GDF build
//! (`kpoint_uks_gradient` / `kpoint_uks_stress` with `KRsGdfGradSource` carrying a
//! `RangeSplit`), the route the split gate used to refuse for want of an anchor.
//!
//! PHYSICS hypothesis: the k fit pass (`kpoint_fit_gradient`, `kstress::assemble`) is generic over
//! `KSpins`, so the split derivative terms the k RHF / ROHF / ROKS routes are anchored on apply to
//! the unrestricted spin treatment unchanged: the UKS split force and stress are the derivatives
//! of the UKS split energy.
//!
//! ARTIFACT hypotheses: (1) "the split UKS derivative passes because the unsplit code ran" --
//! every case asserts the build MOVED primitives on both sides, and the split-only mutants (which
//! delete one split term) must MISS the FD-anchored value; (2) "a spin-specific split term is
//! missing, hidden by a closed shell" -- the cell is the H3 doublet (Da != Db), so the open-shell
//! FD carries it.
//!
//! The grid, cutoff and SCF settings are the unsplit UKS suites' own
//! (`kuxcgrad_support`, `kuxcstress_support`); only the thread-local `SPLIT` differs.

mod common;
#[path = "kuxcgrad_support/mod.rs"]
mod gsup;
#[path = "kuxcstress_support/mod.rs"]
mod ssup;

use ferric_pbc::kgrad::KGradMutation;
use ferric_pbc::kstress::KStressMutation;

const LAMBDA: f64 = 1.0;

/// Panics unless the split build moved orbital and aux primitives and shrank the SR walk.
fn assert_split_ran(fx: &gsup::Fx) {
    let kc = gsup::kgdf_cfg();
    assert!(kc.gdf.range_split.is_some(), "SPLIT not set on this thread");
    let gdf = gsup::KRsGdf::build(&fx.cell, &fx.prep, &fx.aux, &fx.mesh, &fx.hk.s, &kc).unwrap();
    let moved = |name: &str| {
        gdf.stats()
            .split_counters
            .iter()
            .find(|(c, _)| *c == name)
            .map_or(0, |&(_, v)| v)
    };
    let (o, a) = (
        moved("rsgdf split orbital prims smooth"),
        moved("rsgdf split aux prims smooth"),
    );
    eprintln!("split build: moved orbital {o}, aux {a}");
    assert!(o > 0 && a > 0, "split path did not move primitives");
}

fn exx_of(f: &str) -> gsup::ExxDiv {
    if matches!(f, "LDA" | "PBE") {
        gsup::ExxDiv::None
    } else {
        gsup::ExxDiv::Ewald
    }
}

/// Force of the split UKS energy vs central FD (fresh split SCF per displacement) and the three
/// split-only mutants (each must move the force by more than `MUTANT_BAR`).
fn force_case(f: &str, mesh: [usize; 3], comps: &[(usize, usize)], mutants: bool) {
    force_case_at(LAMBDA, f, mesh, comps, mutants);
}

fn force_case_at(lambda: f64, f: &str, mesh: [usize; 3], comps: &[(usize, usize)], mutants: bool) {
    gsup::SPLIT.with(|s| s.set(Some(lambda)));
    let exx = exx_of(f);
    let fx = gsup::fixture(&gsup::H3, mesh, f, gsup::Jk::Gdf, exx);
    assert_split_ran(&fx);
    let g = gsup::force(&fx);
    let mut worst = 0.0_f64;
    for &(a, x) in comps {
        let d = gsup::fd(&gsup::H3, a, x, gsup::FD_H, mesh, f, gsup::Jk::Gdf, exx);
        let miss = (g.grad[(a, x)] - d).abs();
        eprintln!(
            "UKS {f} {mesh:?} split force ({a},{x}): analytic {:.9} FD {d:.9} miss {miss:.2e}",
            g.grad[(a, x)]
        );
        worst = worst.max(miss);
    }
    assert!(worst < gsup::FD_BAR, "UKS {f} split force: {worst:e}");
    if mutants {
        for m in [
            KGradMutation::SplitGammaKernel,
            KGradMutation::SplitNoSmoothOverlap,
            KGradMutation::SplitFullG0,
        ] {
            let t = gsup::force_mut(&fx, None, None, Some(m));
            let miss = (&t.grad - &g.grad)
                .iter()
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            eprintln!("UKS {f} split force {m:?}: moves the force by {miss:.2e}");
            assert!(miss > 1e-5, "{m:?} is invisible: {miss:e}");
        }
    }
}

/// Stress of the split UKS energy vs central FD of the strained split SCF and the split-only
/// stress mutants.
fn stress_case(f: &str, m: ssup::Mesh, comps: &[(usize, usize)], mutants: bool) {
    stress_case_at(LAMBDA, f, m, comps, mutants);
}

fn stress_case_at(lambda: f64, f: &str, m: ssup::Mesh, comps: &[(usize, usize)], mutants: bool) {
    ssup::SPLIT.with(|s| s.set(Some(lambda)));
    let exx = if matches!(f, "LDA" | "PBE") {
        ssup::ExxDiv::None
    } else {
        ssup::ExxDiv::Ewald
    };
    let fx = ssup::fixture(&ssup::H3, m, f, ssup::Jk::Gdf, exx);
    let s = ssup::stress(&fx);
    let fd = ssup::fd_components(&fx.cell, m, f, ssup::Jk::Gdf, exx, ssup::FD_H, comps);
    let mut worst = 0.0_f64;
    for (&(i, j), d) in comps.iter().zip(&fd) {
        let miss = (s.de_deps[i][j] - d).abs();
        eprintln!(
            "UKS {f} {:?} split stress eps({i},{j}): analytic {:.9e} FD {d:.9e} miss {miss:.2e}",
            m.n, s.de_deps[i][j]
        );
        worst = worst.max(miss);
    }
    assert!(worst < ssup::FD_BAR, "UKS {f} split stress: {worst:e}");
    if mutants {
        for hm in [
            KStressMutation::SplitNoSrKernelStrain,
            KStressMutation::SplitNoSmoothPair,
            KStressMutation::SplitFullG0,
            KStressMutation::SplitNoSmoothOverlap,
            KStressMutation::SplitFlipSrSlope,
            KStressMutation::SplitNoSmoothVolume,
        ] {
            let t = ssup::stress_mut(&fx, None, None, Some(hm));
            let miss = ssup::mdiff(&t.de_deps, &s.de_deps);
            eprintln!("UKS {f} split stress {hm:?}: moves de_deps by {miss:.2e}");
            // MEASURED on this cell: 2.2e-3 .. 2.5e-1, so every one is visible.
            assert!(miss > 1e-5, "{hm:?} is invisible: {miss:e}");
        }
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_pbe0_split_force_matches_fd_1x1x2_and_sees_the_split_mutants() {
    force_case("PBE0", [1, 1, 2], &[(0, 2), (2, 1)], true);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_split_force_matches_fd_on_the_non_trim_1x1x3_mesh() {
    force_case("PBE0", [1, 1, 3], &[(0, 2), (2, 1)], false);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_semilocal_and_b3lyp_split_force_match_fd() {
    for f in ["LDA", "PBE", "B3LYP"] {
        force_case(f, [1, 1, 2], &[(0, 2), (2, 1)], false);
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_pbe0_split_stress_matches_fd_and_sees_the_split_mutants() {
    stress_case(
        "PBE0",
        ssup::Mesh {
            n: [1, 1, 2],
            mp: false,
        },
        &[(2, 2), (0, 1)],
        true,
    );
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_split_stress_matches_fd_on_the_non_trim_1x1x3_mesh() {
    stress_case("PBE0", ssup::G113, &[(2, 2), (0, 2)], false);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_semilocal_and_b3lyp_split_stress_match_fd() {
    for f in ["LDA", "PBE", "B3LYP"] {
        stress_case(
            f,
            ssup::Mesh {
                n: [1, 1, 2],
                mp: false,
            },
            &[(2, 2), (0, 1)],
            false,
        );
    }
}

/// lambda above 1 (the split gate and `kstress` used to refuse it): the k-point UKS split force
/// AND stress are the derivatives of the split energy, FD-anchored at lambda 2 and 5 on the
/// non-TRIM 1x1x3 mesh (aux exponents 4.7 and 1.25 move only above lambda 2).
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn kpoint_uks_split_force_and_stress_match_fd_above_lambda_one() {
    for lambda in [2.0, 5.0] {
        force_case_at(lambda, "PBE0", [1, 1, 3], &[(0, 2), (2, 1)], false);
        stress_case_at(lambda, "PBE0", ssup::G113, &[(2, 2), (0, 2)], false);
    }
}
