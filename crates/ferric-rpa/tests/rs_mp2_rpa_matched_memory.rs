//! The memory of the matched local second order (`rs_mp2_rpa_matched`),
//! measured on the heap.
//!
//! # What is claimed
//!
//! - What the pair stage charges to the memory pool covers what it holds, with
//!   everything in memory and with everything on disk.
//! - A tight budget gives the same bits from another tier, and the heap stays
//!   within that budget.
//! - A budget one byte below the least need, or a pool that something else
//!   fills, is refused before the solver's vectors exist, with the need named.
//!
//! The slack is three quarters of one vector of the solver, so a vector that is
//! held and not charged fails. It covers per-pair headers and the masks and
//! candidate lists of the assembly.
//!
//! The count is process-wide: one test in this binary.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::units::BOHR_INV_PER_ANG_INV;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_mp2::local_memory::{local_memory_minimum, LocalShapes};
use ferric_rpa::rs_mp2_rpa::RsMp2RpaConfig;
use ferric_rpa::rs_mp2_rpa_matched::{matched_second_order, MatchedLocal, MatchedStats};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedSystem;
use ferric_tensors::store::trace::record_io;
use ferric_testkit::heap::{peak_of, Counting};

#[global_allocator]
static HEAP: Counting = Counting;

const AMPLE: usize = 1 << 40;

type Out = Result<(f64, f64, MatchedStats), FerricError>;

/// One run in a pool: its result, the heap it held, the most the pool was
/// charged, and whether it wrote to scratch.
struct Run {
    out: Out,
    heap: usize,
    charged: usize,
    wrote: bool,
}

fn bits(out: &Out) -> (u64, u64) {
    let (a, b, _) = out.as_ref().unwrap();
    (a.to_bits(), b.to_bits())
}

/// The need a refusal names, `"(N bytes)"`.
fn named_need(out: &Out) -> usize {
    let msg = out.as_ref().unwrap_err().to_string();
    assert!(msg.contains("refused before the solve"), "{msg}");
    let (head, _) = msg.split_once(" bytes)").expect("the need in bytes");
    head[head.rfind('(').unwrap() + 1..].parse().unwrap()
}

#[test]
fn the_pair_stage_is_charged_kept_within_the_budget_and_refused_below_it() {
    let xyz = format!(
        "{}/../../testdata/molecules/alkane_4.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&xyz).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("6-31g*").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let ctx = ParallelContext::default();
    let (mol, obs) = (sys.mol(), sys.basis());
    let scf = RhfConfig::default();
    let rhf = solve_rhf(&ctx, mol, obs, Operator::coulomb(), &bounds, &scf).unwrap();
    let set = basis::bundled("cc-pvdz-rifit").unwrap();
    let aux = sys.prepare_aux(&set).unwrap();
    const FC: usize = 4;
    let s = LocalShapes::of_reference(mol, &rhf, aux.basis().nbasis(), FC).unwrap();

    let run_in = |local: &MatchedLocal, budget: usize, filled: usize| {
        let mut cfg = RsMp2RpaConfig {
            omega: 0.673 * BOHR_INV_PER_ANG_INV,
            frozen_core: FC,
            ..Default::default()
        };
        cfg.drpa.memory_budget_bytes = Some(budget);
        let pool = MemoryPool::with_capacity_bytes(budget);
        let _other = pool.reserve("another stage", filled).unwrap();
        install_global(pool.clone());
        let (heap, (out, files)) =
            peak_of(|| record_io(|| matched_second_order(&aux, &rhf, &cfg, local)));
        clear_global();
        Run {
            out,
            heap,
            charged: pool.peak_bytes() - filled,
            wrote: files.iter().any(|f| f.calls.writes > 0),
        }
    };

    for eps in [1e-6, 0.0] {
        let local = MatchedLocal::new(eps);
        let run = |budget| run_in(&local, budget, 0);
        let ample = run(AMPLE);
        let stats = ample.out.as_ref().unwrap().2;
        // ordered pairs times the square of the mean domain: at most one set of
        // pair values. A vector of the solver has a block per stored pair.
        let ordered = 2 * stats.pairs - s.no;
        let block = 8.0 * stats.mean_domain.powi(2);
        let set = (ordered as f64 * block) as usize;
        let slack = (0.75 * stats.pairs as f64 * block) as usize;
        assert!(!ample.wrote, "an ample budget needs no disk");

        let early = local_memory_minimum("t", &local.memory(), &s);
        let least = match eps > 0.0 {
            true => named_need(&run(early).out),
            false => early,
        };
        let tight = run(least);
        assert!(tight.wrote, "the least budget needs the disk");
        // Room for the solver's vectors, not for the integrals beside them.
        let middle = run(least + 2 * set);
        assert!(middle.wrote);
        for r in [&tight, &middle] {
            assert_eq!(bits(&r.out), bits(&ample.out), "a tier changed the energy");
        }
        for (what, r) in [("ample", &ample), ("middle", &middle), ("tight", &tight)] {
            println!(
                "eps {eps:e} {what}: heap {} B, charged {} B, least {least} B, set {set} B",
                r.heap, r.charged
            );
            assert!(r.heap <= r.charged + slack, "{what}: held and not charged");
            // a charge far over the heap would refuse runs that fit
            assert!(r.charged <= r.heap + slack, "{what}: charged and not held");
        }
        assert!(tight.heap <= least + slack);
        assert!(middle.heap <= least + 2 * set + slack);
        assert!(ample.heap > tight.heap + 2 * set, "nothing left memory");

        if eps > 0.0 {
            let under = run(least - 1);
            assert_eq!(named_need(&under.out), least);
            println!(
                "refused: heap {} B, charged {} B",
                under.heap, under.charged
            );
            assert!(under.heap <= under.charged + slack, "held and not charged");
            assert!(under.heap <= least + slack);
            // Only the integrals of the assembly exist by then: a run of the least
            // budget writes its first pair values to disk before it solves.
            assert!(!under.wrote, "refused too late");
            // the budget holds the run, and the pool does not
            let crowded = run_in(&local, 2 * least, least + 1);
            let msg = crowded.out.unwrap_err().to_string();
            assert!(msg.contains("another stage"), "{msg}");
            assert!(!crowded.wrote && crowded.heap <= least + slack);
        }
    }
}
