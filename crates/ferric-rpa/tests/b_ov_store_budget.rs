//! The closed-shell dRPA energy at every budget that holds one block of its
//! occupied-virtual sum has the same bits, whatever the storage and the threads.
//!
//! Own binary, one test: the memory pool and the storage policy are
//! process-wide.

use ferric_core::basis;
use ferric_core::memory::choices::snapshot;
use ferric_core::memory::pool::{clear_global, install_resolved_global};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
use ferric_rpa::{run_pdep_rpa_energy, PdepRpaConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::StoragePolicy;
use ferric_testkit::tiers::{placed_under, policy_lock};

/// The least bytes of the disk route in panels of one block of 256 columns, for
/// `m` auxiliary functions, `nov` columns, `nvir` virtuals and 6 frequencies:
/// metric planes (3 m²), stream chunk (m·nov), accumulators (6 m²), a dressing
/// block of two orbitals, and two read, eight scaled and one producer panel.
fn least_for_one_block(m: usize, nov: usize, nvir: usize) -> usize {
    8 * m * (3 * m + nov + 6 * m + 2 * nvir + 11 * 256)
}

/// Wherever the budget holds one block of 256 of ethylene/aug-cc-pVDZ's 518 ov
/// columns, the energy has the same bits: in core, on disk and recomputed, in
/// any number of panels, at one thread and at four. Where it does not, the run
/// record says so. FAILS if a panel's edge cuts the sum over the columns or a
/// GEMM of `B`.
#[test]
fn drpa_energy_does_not_follow_the_budget_where_one_block_fits() {
    let mol = Molecule::load_xyz("../../testdata/molecules/c2h4.xyz").unwrap();
    let prep = |b: &str| PreparedBasis::new(&mol, &basis::bundled(b).unwrap()).unwrap();
    let (obs, dfbs) = (prep("aug-cc-pvdz"), prep("cc-pvdz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default().with_density_conv(1e-9);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
    let _g = policy_lock();
    let run = |policy, budget: usize, threads: usize| {
        install_resolved_global(Some(budget));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        let cfg = PdepRpaConfig {
            quadrature: QuadratureConfig {
                scheme: QuadratureScheme::GaussLegendre,
                n_points: 6,
                u0: 0.5,
            },
            ..ferric_rpa::energy_route::exact_drpa_config(1, Some(budget))
        };
        let e = pool.unwrap().install(|| {
            let run = || run_pdep_rpa_energy(&mol, &obs, &dfbs, op, &rhf, &cfg);
            placed_under(policy, run).0
        });
        let mut noted = snapshot();
        noted.retain(|c| c.site == "rpa-frequency-panel");
        clear_global();
        let cut = noted
            .iter()
            .any(|c| c.narrowed.is_some() || c.changed.is_some());
        e.ok().map(|r| (r.e_rpa, cut, noted))
    };
    use StoragePolicy::{Auto, Disk, Memory, Recompute};
    let (want, cut, _) = run(Memory, 4_000_000_000, 4).unwrap();
    assert!(!cut);
    let mut panelled = [0; 4];
    let mut narrow = 0;
    let least = least_for_one_block(168, 518, 74);
    // Each with the panels of its disk run.
    let budgets = [
        // The smallest that holds a block on disk: the exact bits start here.
        (least, 256),
        // One byte less: the disk run is cut and says so, and the recomputed
        // one, which holds one panel fewer, still has its block.
        (least - 1, 255),
        // In core the loop runs in two panels, 512 columns and the last 6.
        (8_700_000, 256),
        // The in-core loop has its full width, which the store does not hold
        // (9,889,152 B): the disk run was refused for that, and takes one block.
        (9_000_000, 256),
        // Ample: full width on every route.
        (16_000_000, 518),
    ];
    for (budget, on_disk) in budgets {
        for (p, policy) in [Auto, Memory, Disk, Recompute].into_iter().enumerate() {
            for threads in [1, 4] {
                let at = format!("{policy:?}, {budget} B, {threads} threads");
                let (e, cut, noted) = run(policy, budget, threads).expect(&at);
                let text = noted.first().map_or(String::new(), |c| c.chosen.clone());
                if policy == Disk {
                    let panels = format!("panels of {on_disk} of 518 ");
                    assert!(text.starts_with(&panels), "{at}: {text}");
                    assert_eq!(cut, on_disk == 255, "{at}: {text}");
                }
                if cut {
                    narrow += 1;
                    assert!((e - want).abs() < 1e-10, "{at}: {e} vs {want}: {text}");
                } else {
                    assert_eq!(e.to_bits(), want.to_bits(), "{at}: {text}");
                    let full = text.contains("518 of 518");
                    panelled[p] += usize::from(!text.is_empty() && !full);
                }
            }
        }
    }
    eprintln!("runs in several panels {panelled:?}, in cut blocks {narrow}");
    assert!(panelled[2] > 0 && panelled[3] > 0 && narrow > 0, "vacuous");
}
