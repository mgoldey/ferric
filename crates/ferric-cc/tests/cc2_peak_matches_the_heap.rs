//! What a CC2 run holds on the heap, against what its memory plan charges.
//!
//! In its own binary: it counts the heap.

use ferric_cc::cc2::{cc2_memory_plan, cc2_on, cc2_preflight, Cc2Shape};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::PreparedSystem;
use ferric_testkit::heap::{peak_of, Counting};

#[global_allocator]
static HEAP: Counting = Counting;

const TWO_N2: &str = "4\nN2 dimer\nN 0 0 0\nN 0 0 1.10\nN 4 0 0\nN 4 0 1.10\n";

/// FAILS if a block of doubles and the dressed factors, held together, are
/// charged as alternatives, or if an intermediate outlives its use.
#[test]
fn a_run_holds_no_more_than_its_plan() {
    let mol = Molecule::parse_xyz(TWO_N2, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("cc-pvtz").unwrap()).unwrap();
    let rhf = sys.solve_rhf(&RhfConfig::default()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvtz-rifit").unwrap())
        .unwrap();
    let nbas = sys.basis().nbasis();
    let shape = Cc2Shape {
        no: 14,
        nv: nbas - 14,
        nbas,
        naux: aux.basis().nbasis(),
    };
    for block in [1, 14] {
        let budget = cc2_memory_plan(shape, block, usize::MAX).peak_bytes();
        let cfg = CcConfig {
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        let (peak, r) = peak_of(|| cc2_on(&aux, &rhf, &cfg));
        assert!(r.is_ok());
        let ratio = peak as f64 / budget as f64;
        println!("block {block}: held {peak} of {budget} bytes ({ratio:.3})");
        assert!(ratio < 1.02, "{ratio:.3} of the plan at block {block}");
        assert!(ratio > 0.5, "{ratio:.3}: the plan is far too large");
    }
    // The check before the SCF agrees with the run, on both sides of the least budget.
    for (share, fits) in [(1, true), (8, false)] {
        let cfg = CcConfig {
            memory_budget_bytes: Some(cc2_memory_plan(shape, 1, usize::MAX).peak_bytes() / share),
            ..Default::default()
        };
        assert_eq!(cc2_preflight(&aux, nbas, &cfg).is_ok(), fits, "1/{share}");
        assert_eq!(cc2_on(&aux, &rhf, &cfg).is_ok(), fits, "1/{share}");
    }
}
