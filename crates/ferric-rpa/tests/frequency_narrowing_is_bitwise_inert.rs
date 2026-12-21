//! A frequency loop narrowed below its full width returns the full-width
//! result BIT FOR BIT (R3, 2026-12-05).
//!
//! The narrowing is applied through the shared pool, not the cfg budget: the
//! cfg budget also sets the RI build's 3-index blocking (`eri3_budget_bytes`),
//! so narrowing that way reorders sums upstream of the loop and the
//! comparison would not isolate the scheduler. Here both runs carry the same
//! ample cfg budget; the narrowed one runs under a pool whose capacity admits
//! exactly two of the five frequencies in flight (the plan's residents plus
//! two per-frequency scratch sets), which the pool's high-water mark confirms.
//!
//! ONE test: the pool is process-global.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_rpa::properties::{molecular_dynamic_polarizability, response_kernel_scratch_elems};
use ferric_rpa::PdepRpaConfig;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const F64: usize = 8;
const FREQS: [f64; 5] = [0.0, 0.25, 0.5, 1.0, 2.0];

#[test]
fn molecular_dynamic_narrowed_through_the_pool_is_bitwise_inert() {
    let xyz = "3\nh2o\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let cfg = PdepRpaConfig {
        memory_budget_bytes: Some(1 << 36),
        ..Default::default()
    };
    let naux = dfbs.nbasis();
    let nocc = mol.nelec() as usize / 2;
    let nov = nocc * (obs.nbasis() - nocc);
    let resident = (naux * nov + naux * naux) * F64;
    let unit = response_kernel_scratch_elems(naux, &[nov]) * F64;
    let cap = resident + 2 * unit;

    let run = || molecular_dynamic_polarizability(&mol, &obs, &dfbs, &rhf, op, &cfg, &FREQS);
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let ample = run().unwrap();
            let pool = MemoryPool::with_capacity_bytes(cap);
            install_global(pool.clone());
            let narrow = run();
            clear_global();
            let narrow = narrow.unwrap();
            assert_eq!(
                pool.peak_bytes(),
                cap,
                "the loop must have been admitted at width 2 of 5"
            );
            for (a, b) in narrow.iter().zip(&ample) {
                assert_eq!(
                    a.map(|r| r.map(f64::to_bits)),
                    b.map(|r| r.map(f64::to_bits)),
                    "narrowing changed a tensor"
                );
            }
        });
}
