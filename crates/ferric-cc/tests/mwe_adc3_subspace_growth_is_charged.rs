//! The ADC(3) operator charges the global pool for Davidson columns past its
//! plan: a degenerate diagonal can raise the solver's guess count after the
//! operator was planned, and [`Adc3Operator::ensure_space`] must then debit
//! the added vectors and products, not only check them against the budget.
//!
//! MUTATION: drop the `commit()` of the growth plan in `ensure_space` (keep
//! the `check()`) → `growth_past_the_plan_is_charged_to_the_pool` fails.

use ferric_cc::adc3::{Adc3Operator, Adc3Storage};
use ferric_core::basis;
use ferric_core::memory::pool::{install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_testkit::pool::CleanSlot;

const PLANNED: usize = 23;
const GROWN: usize = 43;

#[test]
fn growth_past_the_plan_is_charged_to_the_pool() {
    let _s = CleanSlot::acquire();
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").expect("water.xyz");
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").expect("sto-3g")).expect("obs");
    let dfbs =
        PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").expect("cc-pvdz-ri")).expect("dfbs");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).expect("schwarz");
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default(),
    )
    .expect("RHF");

    let pool = MemoryPool::with_capacity_bytes(1 << 30);
    install_global(pool.clone());
    let mut opr = Adc3Operator::new(
        &mol,
        &obs,
        &dfbs,
        op,
        &rhf,
        0,
        Adc3Storage {
            max_space: PLANNED,
            memory_budget_bytes: None,
        },
    )
    .expect("operator");
    let dim = opr.dim();
    assert!(GROWN < dim, "fixture too small: dim {dim}");
    let base = pool.outstanding_bytes();
    assert!(base > 0, "the operator's own plan charged nothing");

    // Within the plan: nothing more is charged.
    opr.ensure_space(PLANNED).expect("within plan");
    assert_eq!(pool.outstanding_bytes(), base);

    // Past it: exactly the added vectors and products (2 x columns x dim f64).
    opr.ensure_space(GROWN).expect("growth fits");
    let added = 2 * (GROWN - PLANNED) * dim * std::mem::size_of::<f64>();
    assert_eq!(pool.outstanding_bytes(), base + added);

    // Asking again for the same space charges nothing new.
    opr.ensure_space(GROWN).expect("same space");
    assert_eq!(pool.outstanding_bytes(), base + added);

    drop(opr);
    assert_eq!(pool.outstanding_bytes(), 0, "charges outlived the operator");
}
