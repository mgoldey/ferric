//! RI-J and DF-K on different auxiliary bases, built one after the other
//! under ONE budget.
//!
//! # The defect
//!
//! DF-K was built against the full budget `B` beside RI-J's resident tensor,
//! and a raw tensor that fit `B` unpacked was admitted unpacked without asking
//! the pool what RI-J left. With a pool (the CLI) the run was REFUSED
//! (`MemoryExhausted`) at budgets above ones that ran: on the old code,
//! water/cc-pVDZ ran at P/T = 0.25 and was refused at P/T = 1.25.
//!
//! Two changes each close it: the unpacked tier asks the pool
//! (`memory_tier`), and DF-K is built against the budget RI-J leaves
//! (`fock_assembly::budget_beside`). Reverting either alone keeps this sweep
//! green (the other still closes it); reverting both fails it (seen).
//! `ferric-integrals/tests/mwe_unpacked_tier_respects_pool.rs` pins the first
//! on its own.
//!
//! (The RSH erfc/erf pair alone has no refusal window under a pool: the first
//! fitter's dressing needs its raw tensor beside it, so whenever the first
//! band stays resident the second raw tensor fits too. Measured: no refusal
//! on the old code, so no sweep of it is kept.)
//!
//! Own binary: it installs the process-global pool; the mutex keeps tests
//! apart. The worker count is pinned.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use std::sync::{Mutex, MutexGuard};

const AUX: &str = "def2-universal-jkfit";
const OTHER_AUX: &str = "cc-pvtz-jkfit";
const THREADS: usize = 2;
static SLOT: Mutex<()> = Mutex::new(());

fn slot() -> MutexGuard<'static, ()> {
    let g = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    clear_global();
    g
}

fn pinned<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .unwrap()
        .install(f)
}

struct Sys {
    mol: Molecule,
    prep: PreparedBasis,
    bounds: SchwarzBounds,
    /// Unpacked raw tensor bytes on [`AUX`].
    tensor: usize,
}

fn water() -> Sys {
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let prep = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled(AUX).unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let tensor = aux.nbasis() * prep.nbasis() * prep.nbasis() * 8;
    Sys {
        mol,
        prep,
        bounds,
        tensor,
    }
}

/// `P/T` from a quarter of the tensor to six tensors, in quarter steps.
fn ratios() -> Vec<f64> {
    (1..=24).map(|i| f64::from(i) * 0.25).collect()
}

/// One SCF iteration under `c`; only a refusal is an error.
fn admits(s: &Sys, c: &RhfConfig) -> Result<(), String> {
    let ctx = ParallelContext::default();
    solve_rhf(&ctx, &s.mol, &s.prep, Operator::coulomb(), &s.bounds, c)
        .map(|_| ())
        .or_else(|e| {
            let e = e.to_string();
            if e.contains("did not converge") {
                Ok(())
            } else {
                Err(e)
            }
        })
}

/// Sweep the pool (= budget) upward; assert no refusal after an admission.
fn sweep_scf(what: &str, cfg: impl Fn(usize) -> RhfConfig + Sync) {
    let s = water();
    let mut admitted_at = None;
    let mut refused = 0;
    for r in ratios() {
        let p = (r * s.tensor as f64) as usize;
        install_global(MemoryPool::with_capacity_bytes(p));
        let c = cfg(p);
        let got = pinned(|| admits(&s, &c));
        clear_global();
        match got {
            Ok(()) => admitted_at = admitted_at.or(Some(r)),
            Err(e) => {
                refused += 1;
                assert!(
                    admitted_at.is_none(),
                    "{what}: ran at P/T={admitted_at:?}, refused at the higher P/T={r}: {e}"
                );
            }
        }
    }
    assert!(admitted_at.is_some(), "{what}: never ran");
    eprintln!("{what}: first admitted at P/T={admitted_at:?}, {refused} refusals below");
}

fn base(budget: usize) -> RhfConfig {
    let mut c = RhfConfig::default().with_max_iter(1);
    c.three_index_budget_bytes = budget;
    c
}

#[test]
fn raising_the_budget_never_refuses_a_running_split_aux_pair() {
    let _s = slot();
    sweep_scf("RHF RI-J/DF-K on two aux bases", |p| {
        base(p)
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse(AUX).unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse(OTHER_AUX).unwrap())
    });
}
