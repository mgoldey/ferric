//! A tight pool must not cost the MINAO guess a block.
//!
//! With VV10 the NLC cache is charged at construction. The free-atom solves
//! behind MINAO used to be refused in the band where the cache is about 1.06 `T`
//! and the pool 1.15 `T`, too little for the oxygen atom's in-core tensor: that
//! element's block of the guess was left zero (more iterations, and different
//! energy bits in UKS and ROKS), and the loss was reported on stderr and in the
//! run log. The DF tier now reads the pool, so the atom's tensor takes the
//! spilled tier and the block is built (MEASURED 2026-12-07, pool ratios 1.08
//! and 1.15: no block lost; at 1.0 and below the molecular solve itself is
//! refused with a typed error before any guess).
//!
//! If that holds, the band reports no lost block and its spill warning shows the
//! pool was binding. If the pool stopped binding, the spill warning would be
//! absent and the guard assertion would fail rather than pass vacuously. The
//! wording of the lost-block report is pinned by the unit tests beside
//! `guess_block_lost_text` in `driver.rs`.
//!
//! Own binary: the pool and run log are process-global.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use std::process::Command;

const AUX: &str = "def2-universal-jkfit";
const CHILD: &str = "FERRIC_GUESS_FALLBACK_CHILD";
const WATER: &str = "../../testdata/molecules/water.xyz";

fn run(solver: &str, ratio: Option<f64>) {
    let mol = match solver {
        "RHF" => Molecule::load_xyz_with_charge(WATER, 0, 1),
        "ATOM" => Molecule::parse_xyz("1\n\nO 0 0 0\n", 0, 3),
        _ => Molecule::load_xyz_with_charge(WATER, 1, 2),
    }
    .unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let tensor = aux.nbasis() * prep.nbasis() * prep.nbasis() * 8;
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let p = ratio.map_or(8_000_000_000, |r| (r * tensor as f64) as usize);
    install_global(MemoryPool::with_capacity_bytes(p));
    let grid = |n_radial, n_angular| {
        Some(AtomicGridConfig {
            n_radial,
            n_angular,
            prune: None,
            weight_cut: None,
            partition: ferric_dft::becke::PartitionScheme::Becke,
        })
    };
    let mut c = RhfConfig::default()
        .with_xc("wB97X-V")
        .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_df_k_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
        .with_max_iter(1);
    c.three_index_budget_bytes = p;
    c.dft_grid = grid(30, 50);
    c.nlc_grid = grid(10, 14);
    let ctx = ParallelContext::default();
    // One iteration is enough: the guess comes first. RHF returns Ok unconverged,
    // UHF and ROHF return this error. Anything else is a real failure, and must not
    // pass as an absent warning.
    let got = match solver {
        "RHF" => solve_rhf(&ctx, &mol, &prep, op, &bounds, &c),
        "UHF" | "ATOM" => solve_uhf(&ctx, &mol, &prep, &bounds, &c),
        _ => solve_rohf(&ctx, &mol, &prep, op, &bounds, &c),
    };
    if let Err(e) = got {
        assert!(e.to_string().contains("did not converge"), "{solver}: {e}");
    }
    clear_global();
}

/// The body each child process runs. A no-op in a normal test run.
#[test]
fn child() {
    let Ok(spec) = std::env::var(CHILD) else {
        return;
    };
    let (solver, rest) = spec.split_once(':').unwrap();
    let (ratio, log) = rest.split_once(':').unwrap();
    ferric_scf::runlog::init(std::path::Path::new(log));
    run(solver, ratio.parse().ok());
}

/// `(stderr, run log)` of `solver` in its own process.
fn in_child(solver: &str, ratio: &str) -> (String, String) {
    let log = std::env::temp_dir().join(format!(
        "ferric_guess_fallback_{}_{solver}_{ratio}.jsonl",
        std::process::id()
    ));
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--nocapture"])
        .env(CHILD, format!("{solver}:{ratio}:{}", log.display()))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "{stderr}");
    let records = std::fs::read_to_string(&log).unwrap_or_default();
    let _ = std::fs::remove_file(&log);
    (stderr, records)
}

/// `solver` at the band's pool: the pool binds (a spill is reported), and no
/// block of the guess is lost.
fn band_keeps_the_guess(solver: &str) {
    let (stderr, records) = in_child(solver, "1.15");
    assert!(
        stderr.contains("spilled to disk"),
        "{solver}: the pool must bind in this band:\n{stderr}"
    );
    for lost in ["free-atom SCF failed", "left zero", "partial MINAO"] {
        assert!(!stderr.contains(lost), "{solver}: {lost:?} in\n{stderr}");
    }
    assert!(!stderr.contains("first Fock matrix is hcore"), "{stderr}");
    assert!(
        !records.contains("guess_block_lost"),
        "{solver}:\n{records}"
    );
    let (ample, ample_records) = in_child(solver, "ample");
    assert!(!ample.contains("spilled to disk"), "{solver}:\n{ample}");
    assert!(!ample_records.contains("guess_block_lost"), "{solver}");
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn the_band_that_lost_a_block_keeps_it_in_every_solver() {
    for solver in ["RHF", "UHF", "ROHF"] {
        band_keeps_the_guess(solver);
    }
}

/// One element: a lost block here used to leave no guess at all.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn the_band_keeps_the_guess_of_a_single_atom() {
    band_keeps_the_guess("ATOM");
}
