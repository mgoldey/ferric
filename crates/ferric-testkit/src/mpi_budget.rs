//! The memory budgets the ranks of one node plan with.

use ferric_core::memory::{
    node_sharers, override_available_ram_for_test, AUTO_FRACTION, ENV_LEGACY_ERI3, ENV_LEGACY_OOC,
    ENV_UNIFIED,
};
use ferric_core::parallel::ParallelContext;

const GIB: usize = 1 << 30;

/// Check that the ranks' plans add up to the node's budget and never pass it.
/// `plan(budget)` runs the routine with that configured budget and returns the
/// bytes this rank planned with. Every rank must be on one node.
///
/// * Unset, with 2 GiB available on the node: the plans add up to the
///   automatic fraction of it, less at most a byte a rank.
/// * Set: a budget is per rank, so each rank plans with the whole figure.
///
/// Collective. It unsets the budget variables while it runs (they would hide
/// the automatic budget), so no other test may run beside it.
///
/// # Panics
/// When a plan is not the rank's budget, on every rank alike.
pub fn assert_plans_fill_the_node(
    ctx: &ParallelContext,
    what: &str,
    plan: impl Fn(Option<usize>) -> usize,
) {
    assert_eq!(node_sharers(), ctx.size, "{what}: the ranks share no node");
    let vars = [ENV_UNIFIED, ENV_LEGACY_OOC, ENV_LEGACY_ERI3].map(|v| (v, std::env::var_os(v)));
    for (var, _) in &vars {
        // SAFETY: no other test may run beside this one (see above).
        unsafe { std::env::remove_var(var) };
    }
    override_available_ram_for_test(Some(2 * GIB));
    let auto = plan(None);
    override_available_ram_for_test(None);
    let set = plan(Some(GIB));
    for (var, value) in vars {
        if let Some(value) = value {
            // SAFETY: no other test may run beside this one (see above).
            unsafe { std::env::set_var(var, value) };
        }
    }
    let mut sums = [auto as f64, set as f64];
    ctx.all_reduce_sum(&mut sums);
    let node = (2.0 * GIB as f64 * AUTO_FRACTION).floor();
    let ranks = ctx.size as f64;
    eprintln!(
        "[budget] {what}, rank {}/{}: unset {auto} (ranks {} of the node's {node}), set {set} \
         (ranks {} of {})",
        ctx.rank,
        ctx.size,
        sums[0],
        sums[1],
        ranks * GIB as f64
    );
    assert!(
        sums[0] <= node && sums[0] > node - ranks,
        "{what}, unset: the ranks plan {} of the node's {node} bytes",
        sums[0]
    );
    assert_eq!(
        sums[1],
        ranks * GIB as f64,
        "{what}, set: a rank does not plan with the figure it was given"
    );
}
