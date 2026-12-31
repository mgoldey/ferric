//! ΔD (incremental) Fock builds on the pluggable exchange route (LinK,
//! COSX), all through `fock_assembly::DeltaFock`.
//!
//! Each test solves the same SCF twice in one binary: `FERRIC_SCF_INCREMENTAL=0`
//! (every iteration a full build: the pre-ΔD route bit for bit) and `=1`
//! (ΔD on the shared schedule). K is linear in D, so the converged energy
//! must agree within 1e-9 Ha and the iteration count within one. A liveness
//! check (the two runs are NOT bitwise equal in energy and density) guards against a gate that
//! silently leaves the increment off, under which both arms are the same run.
//!
//! COSX is never fed ΔD (`KBuilder::incremental_exact` is false for it: at
//! its default screens the accumulated K is off by ~1e-6 and benzene
//! RIJCOSX took 16 iterations instead of 9, measured with ΔD on), so its
//! arms must be BITWISE equal: the switch must not reach it.
//!
//! ARTIFACT HYPOTHESIS: a ΔD build that drops or double-counts the running K
//! (accumulator not added, or the full density fed on an "incremental"
//! iteration) shifts K by O(|K|), i.e. the energy by >1e-3 Ha or the SCF does
//! not converge; a screen that bites on ΔD shifts it by the screen's error
//! (<1e-9 at these thresholds), which is what the bar allows.
//!
//! Commands:
//!   cargo test --release -p ferric-scf --test pluggable_k_incremental
//!   (benzene: add `-- --include-ignored`)

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::options::KBuilderKind;
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use std::sync::Mutex;

/// Serializes the `FERRIC_SCF_INCREMENTAL` mutation across this binary's tests.
static ENV_LOCK: Mutex<()> = Mutex::new(());

const E_TOL: f64 = 1e-9;
const JK: &str = "def2-universal-jkfit";

const CH3: &str = "4\nCH3 doublet\nC 0.0000 0.0000 0.0000\nH 1.0790 0.0000 0.0000\n\
                   H -0.5395 0.9345 0.0000\nH -0.5395 -0.9345 0.0000\n";

#[derive(Clone, Copy)]
enum Solver {
    Rhf,
    Uhf,
    Rohf,
}

fn load(path_or_xyz: &str, mult: usize) -> Molecule {
    if path_or_xyz.ends_with(".xyz") {
        Molecule::load_xyz(path_or_xyz).expect("xyz")
    } else {
        Molecule::parse_xyz(path_or_xyz, 0, mult).expect("xyz")
    }
}

fn solve(solver: Solver, mol: &Molecule, basis_name: &str, cfg: &RhfConfig) -> ScfResult {
    let bs = basis::bundled(basis_name).expect("basis");
    let prep = PreparedBasis::new(mol, &bs).expect("prep");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).expect("schwarz");
    let ctx = ParallelContext::default();
    match solver {
        Solver::Rhf => solve_rhf(&ctx, mol, &prep, op, &bounds, cfg),
        Solver::Uhf => solve_uhf(&ctx, mol, &prep, &bounds, cfg),
        Solver::Rohf => solve_rohf(&ctx, mol, &prep, op, &bounds, cfg),
    }
    .expect("scf")
}

/// `(full, incremental)` for one system, holding `ENV_LOCK`.
fn ab(solver: Solver, mol: &Molecule, basis_name: &str, cfg: &RhfConfig) -> (ScfResult, ScfResult) {
    let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "0") };
    let full = solve(solver, mol, basis_name, cfg);
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::set_var("FERRIC_SCF_INCREMENTAL", "1") };
    let incr = solve(solver, mol, basis_name, cfg);
    // SAFETY: one test per process under nextest, which is how CI runs them.
    unsafe { std::env::remove_var("FERRIC_SCF_INCREMENTAL") };
    (full, incr)
}

fn report(label: &str, full: &ScfResult, incr: &ScfResult) {
    eprintln!(
        "{label}: E_full = {:.12} ({} it, {} quartets)  E_incr = {:.12} ({} it, {} quartets)  dE = {:+.3e}",
        full.energy,
        full.iterations,
        full.computed_quartets,
        incr.energy,
        incr.iterations,
        incr.computed_quartets,
        incr.energy - full.energy
    );
}

/// A route that takes ΔD: same energy to 1e-9, iterations within one, and
/// not bitwise the full-build run.
fn check(label: &str, (full, incr): (ScfResult, ScfResult)) {
    report(label, &full, &incr);
    let de = incr.energy - full.energy;
    assert!(
        full.converged && incr.converged,
        "{label}: both arms must converge"
    );
    assert!(
        de.abs() < E_TOL,
        "{label}: ΔD route moved the energy by {de:+.3e} Ha"
    );
    let dit = incr.iterations as i64 - full.iterations as i64;
    assert!(
        dit.abs() <= 1,
        "{label}: iterations {} (ΔD) vs {} (full)",
        incr.iterations,
        full.iterations
    );
    // Liveness over the energy AND the density: two energies can share their
    // last bit by chance (a CI runner returned dE = 0 for UHF LinK CH3 where
    // this box gives 6e-14), but not every density element as well.
    let same_density = incr
        .density_total
        .iter()
        .zip(full.density_total.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(
        incr.energy.to_bits() != full.energy.to_bits() || !same_density,
        "{label}: the two arms are bitwise equal, so the ΔD build never ran"
    );
}

/// A route the switch must not reach (COSX): bitwise the same run.
fn check_untouched(label: &str, (full, incr): (ScfResult, ScfResult)) {
    report(label, &full, &incr);
    assert!(full.converged, "{label}: must converge");
    assert_eq!(
        incr.energy.to_bits(),
        full.energy.to_bits(),
        "{label}: COSX was fed ΔD"
    );
    assert_eq!(incr.iterations, full.iterations, "{label}");
}

fn link() -> RhfConfig {
    RhfConfig::default().with_k_builder(KBuilderKind::Link)
}

fn rijcosx() -> RhfConfig {
    RhfConfig::default()
        .with_k_builder(KBuilderKind::Cosx)
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(JK).unwrap())
}

#[test]
fn rhf_link_water_ccpvdz() {
    let mol = load("../../testdata/molecules/water.xyz", 1);
    check(
        "RHF LinK water/cc-pVDZ",
        ab(Solver::Rhf, &mol, "cc-pvdz", &link()),
    );
}

#[test]
fn rhf_rijcosx_water_ccpvdz() {
    let mol = load("../../testdata/molecules/water.xyz", 1);
    check_untouched(
        "RHF RIJCOSX water/cc-pVDZ",
        ab(Solver::Rhf, &mol, "cc-pvdz", &rijcosx()),
    );
}

#[test]
fn rhf_cosx_exact_j_water_ccpvdz() {
    // COSX with exact (DirectJ) Coulomb: the non-DF pluggable branch.
    let mol = load("../../testdata/molecules/water.xyz", 1);
    let cfg = RhfConfig::default().with_k_builder(KBuilderKind::Cosx);
    check_untouched(
        "RHF COSX+DirectJ water/cc-pVDZ",
        ab(Solver::Rhf, &mol, "cc-pvdz", &cfg),
    );
}

#[test]
#[ignore = "benzene/cc-pVDZ LinK + RIJCOSX A/B: ~1-2 min in release"]
fn rhf_link_and_rijcosx_benzene_ccpvdz() {
    let mol = load("../../testdata/molecules/benzene.xyz", 1);
    check(
        "RHF LinK benzene/cc-pVDZ",
        ab(Solver::Rhf, &mol, "cc-pvdz", &link()),
    );
    check_untouched(
        "RHF RIJCOSX benzene/cc-pVDZ",
        ab(Solver::Rhf, &mol, "cc-pvdz", &rijcosx()),
    );
}

#[test]
fn uhf_link_ch3_ccpvdz() {
    let mol = load(CH3, 2);
    check(
        "UHF LinK CH3/cc-pVDZ",
        ab(Solver::Uhf, &mol, "cc-pvdz", &link()),
    );
}

#[test]
fn uhf_rijcosx_ch3_ccpvdz() {
    let mol = load(CH3, 2);
    check_untouched(
        "UHF RIJCOSX CH3/cc-pVDZ",
        ab(Solver::Uhf, &mol, "cc-pvdz", &rijcosx()),
    );
}

#[test]
fn rohf_link_ch3_ccpvdz() {
    let mol = load(CH3, 2);
    check(
        "ROHF LinK CH3/cc-pVDZ",
        ab(Solver::Rohf, &mol, "cc-pvdz", &link()),
    );
}

#[test]
fn rks_b3lyp_rijcosx_water_ccpvdz() {
    // RIJCOSX: RI-J named, COSX supplies K.
    let mol = load("../../testdata/molecules/water.xyz", 1);
    let cfg = RhfConfig::default()
        .with_k_builder(KBuilderKind::Cosx)
        .with_xc("B3LYP")
        .with_ks_fits();
    check_untouched(
        "RKS B3LYP RIJCOSX water/cc-pVDZ",
        ab(Solver::Rhf, &mol, "cc-pvdz", &cfg),
    );
}

#[test]
fn uks_pbe0_cosx_ch3_ccpvdz() {
    let mol = load(CH3, 2);
    let cfg = RhfConfig::default()
        .with_k_builder(KBuilderKind::Cosx)
        .with_xc("PBE0");
    check_untouched(
        "UKS PBE0 COSX (exact J) CH3/cc-pVDZ",
        ab(Solver::Uhf, &mol, "cc-pvdz", &cfg),
    );
}
