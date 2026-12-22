//! CASSCF and SC-NEVPT2 have the same bits with their two-electron integral
//! tensor in memory, on scratch disk and recomputed (`[memory] storage`), and
//! each run is checked to have put it there (`ferric_testkit::tiers`).
//!
//! The dense route keeps the AO block, which is recomputed on request; the RI
//! route keeps `B(P|mn)`, which goes to disk under both `disk` and
//! `recompute` (every `P` needs all the raw integrals below it). A tensor that
//! fits is read in one panel on every tier, so the `*_under_a_tight_budget`
//! tests take the smallest budget the run accepts, where the memory tier does
//! not fit, and compare disk with recompute in several panels.
//!
//! The cut sums differ from the one-panel sums only in their order, so the
//! tight runs reproduce the ample energies to convergence: bar 1e-9 Ha, from
//! `|g|^2 / (2 lambda_min)` with `|g| <= 1e-7` and `lambda_min > 1e-3` (below
//! 1e-11) plus the CI threshold and rounding of energies near 76 Ha (1e-12).

mod casscf_common;

use casscf_common::{molecule_text, setup_text};
use ferric_ci::casscf::{
    run_casscf, CasScfConfig, CasScfIntegrals, CasScfOptimizer, CasScfProblem,
};
use ferric_ci::nevpt2::{sc_nevpt2, Nevpt2Config, Nevpt2Integrals, Nevpt2Reference};
use ferric_ci::ri::RI_LABEL;
use ferric_ci::CasScfResult;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_mp2::ao_eri::AO_ERI_LABEL;
use ferric_scf::ScfResult;
use ferric_testkit::tiers::{
    assert_off_memory_tiers_agree, assert_tiers_agree, placed_under, policy_lock, Moves,
    StoragePolicy, Tier,
};

const AUX: &str = "def2-universal-jkfit";
const AMPLE: usize = 8_000_000_000;
const AO: &[Moves<'static>] = &[(AO_ERI_LABEL, Tier::Recompute)];
const RI: &[Moves<'static>] = &[(RI_LABEL, Tier::Disk)];
const BAR: f64 = 1e-9;

struct Sys {
    mol: Molecule,
    prep: PreparedBasis,
    rhf: ScfResult,
}

fn water() -> Sys {
    let (mol, prep, rhf) = setup_text(&molecule_text("water.xyz"), "6-31g");
    Sys { mol, prep, rhf }
}

/// CAS(4,4) on three core orbitals, followed to a stable solution (the
/// default): from a saddle, rounding would decide where a run ends.
fn config(integrals: CasScfIntegrals, optimizer: CasScfOptimizer) -> CasScfConfig {
    CasScfConfig {
        n_active: 4,
        n_elec_active: (2, 2),
        n_core: 3,
        integrals,
        optimizer,
        memory_budget_bytes: Some(AMPLE),
        ..Default::default()
    }
}

fn casscf(s: &Sys, cfg: &CasScfConfig) -> CasScfResult {
    let r = run_casscf(&s.mol, &s.prep, &s.rhf, cfg).unwrap();
    assert!(r.converged, "CASSCF: |g| = {:e}", r.grad_norm);
    r
}

fn numbers(r: &CasScfResult) -> Vec<f64> {
    let mut v = vec![r.e_total, r.grad_norm];
    v.extend(r.mo_coeff.iter());
    v
}

/// The smallest budget `run` accepts on the disk tier, to one byte. A refusal
/// must be the memory plan's.
fn floor_budget(run: impl Fn(usize) -> Result<(), FerricError>) -> usize {
    let _g = policy_lock();
    let fits = |b: usize| match placed_under(StoragePolicy::Disk, || run(b)).0 {
        Ok(()) => true,
        Err(FerricError::MemoryExhausted(_)) => false,
        Err(e) => panic!("budget {b}: {e}"),
    };
    let (mut lo, mut hi) = (0usize, 1usize << 30);
    assert!(fits(hi), "1 GiB must hold the run");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if fits(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

#[test]
fn casscf_has_the_same_bits_on_every_tier() {
    let s = water();
    for optimizer in [CasScfOptimizer::Bfgs, CasScfOptimizer::AugmentedHessian] {
        for (integrals, moves) in [
            (CasScfIntegrals::Dense, AO),
            (CasScfIntegrals::Ri { aux: AUX }, RI),
        ] {
            let what = format!("CASSCF {} {}", integrals.as_str(), optimizer.as_str());
            let cfg = config(integrals, optimizer);
            assert_tiers_agree(&what, moves, || numbers(&casscf(&s, &cfg)));
        }
    }
}

#[test]
fn casscf_under_a_tight_budget_runs_in_panels() {
    let s = water();
    let nmo = s.rhf.mos_r().ncols();
    for (integrals, moves) in [
        (CasScfIntegrals::Dense, AO),
        (CasScfIntegrals::Ri { aux: AUX }, RI),
    ] {
        let mut cfg = config(integrals, CasScfOptimizer::AugmentedHessian);
        let ample = casscf(&s, &cfg).e_total;
        let floor = floor_budget(|b| {
            let cfg = CasScfConfig {
                memory_budget_bytes: Some(b),
                ..cfg
            };
            CasScfProblem::new(&s.mol, &s.prep, nmo, &cfg).map(|_| ())
        });
        cfg.memory_budget_bytes = Some(floor);
        let what = format!("CASSCF {} at {floor} B", integrals.as_str());
        let tight = assert_off_memory_tiers_agree(&what, moves, || numbers(&casscf(&s, &cfg)));
        assert!(
            (tight[0] - ample).abs() < BAR,
            "{what}: {} vs {ample}",
            tight[0]
        );
    }
}

#[test]
fn nevpt2_has_the_same_bits_on_every_tier_and_budget() {
    let s = water();
    for (cas, pt2, moves) in [
        (CasScfIntegrals::Dense, Nevpt2Integrals::Dense, AO),
        (
            CasScfIntegrals::Ri { aux: AUX },
            Nevpt2Integrals::Ri { aux: AUX },
            RI,
        ),
    ] {
        let cfg = config(cas, CasScfOptimizer::AugmentedHessian);
        let r = casscf(&s, &cfg);
        let reference = Nevpt2Reference::from_casscf(&r, &cfg).unwrap();
        let run = |budget: usize| {
            let c = Nevpt2Config {
                memory_budget_bytes: Some(budget),
                integrals: pt2,
                ..Default::default()
            };
            sc_nevpt2(&s.mol, &s.prep, &reference, &c).map(|r| r.energies.to_array().to_vec())
        };
        let what = format!("SC-NEVPT2 {}", cas.as_str());
        let ample = assert_tiers_agree(&what, moves, || run(AMPLE).unwrap());
        let floor = floor_budget(|b| run(b).map(|_| ()));
        let tight = assert_off_memory_tiers_agree(&format!("{what} at {floor} B"), moves, || {
            run(floor).unwrap()
        });
        for (a, b) in tight.iter().zip(&ample) {
            assert!((a - b).abs() < BAR, "{what}: {tight:?} vs {ample:?}");
        }
    }
}
