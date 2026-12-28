//! What direct local MP2 of butane holds where neither its strips nor its fits go to scratch
//! disk and the integrals of the pairs are made in their place, against the memory budget,
//! or against what the record of a run over the budget says.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

use ferric_core::basis;
use ferric_core::memory::pool;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{build_vvhv, AmplitudeLmp2Config};
use ferric_mp2::lmp2_direct::{amplitude_lmp2_direct_with_virtuals, DirectConfig};
use ferric_mp2::local_memory::with_storage_policy;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{scratch::set_scratch_dir, StoragePolicy};
use ferric_testkit::heap::{peak_of, Counting};

#[global_allocator]
static HEAP: Counting = Counting;

#[test]
fn the_integrals_in_place_of_the_strips_hold_what_is_recorded() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
    let obs_bs = basis::bundled("6-31g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let vvhv = build_vvhv(&mol, &obs, &obs_bs, &rhf).unwrap();
    let threads = |n| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(n);
        pool.build().unwrap()
    };
    set_scratch_dir(Some("/nonexistent-scratch".into()));
    let gate = |exact_gate| DirectConfig {
        exact_gate,
        ..DirectConfig::production()
    };
    // Not counted: the headers of the small arrays, one for each pair of shells of the metric
    // and each shell of a fit, and index lists.
    let shells = aux.shell_dims().len();
    let headers = 64 * (shells * (shells + 1) / 2 + 2 * 13 * shells) + 350_000;
    let (full, memory) = (StoragePolicy::Auto, StoragePolicy::Memory);
    // Fits made again and made once, over the budget and within it.
    for (budget, policy, once, over) in [
        (3_945_772, full, false, true),
        (4_727_124, full, true, true),
        (6_094_490, full, true, false),
        (3_945_772, memory, false, false),
        (4_727_124, memory, false, false),
        (6_094_490, memory, true, false),
    ] {
        for (t, exact) in [(1, true), (4, true), (1, false), (4, false)] {
            // the sketched gate where the budget is not the least one
            if !exact && budget < 4_000_000 {
                continue;
            }
            let maps = gate(exact);
            let cfg = AmplitudeLmp2Config::production(1e-3, 4, Some(budget));
            let run = || {
                let sys = (&mol, &obs, &aux);
                amplitude_lmp2_direct_with_virtuals(
                    sys.0, sys.1, sys.2, op, &rhf, &cfg, &maps, &vvhv,
                )
            };
            pool::install_global(pool::MemoryPool::with_capacity_bytes(1 << 40));
            let (peak, r) = threads(t).install(|| with_storage_policy(policy, || peak_of(run)));
            let said = pool::global().and_then(|p| p.over_budget_bytes());
            pool::clear_global();
            let st = r.unwrap().1;
            let need = st.strip_bytes_total + st.memory.metric_bytes + st.pair_scratch_bytes_max;
            let what = format!("exact {exact}, {policy:?}, {t} threads, {budget} B: held {peak} B, counted {need} B, recorded {said:?}");
            eprintln!("{what}, {} fits", st.n_fit_solves);
            assert!(!st.strips_on_disk, "{what}");
            // the estimates of the sketched gate make every fit twice before
            let fits = st.n_fit_solves - if exact { 0 } else { 2 * 13 };
            assert_eq!(fits == 13, once, "{what}");
            assert_eq!(st.fits_kept, once && exact, "{what}");
            assert_eq!(need > budget, over, "{what}");
            assert_eq!(said, over.then_some(need), "{what}");
            // the queues and jobs of the workers, up to 10 kB at 4 threads
            let headers = headers + 4096 * t;
            assert!(peak <= need.max(budget) + headers, "{what}");
            assert!(peak > need / 100 * 95, "{what}");
        }
    }
    set_scratch_dir(None);
}
