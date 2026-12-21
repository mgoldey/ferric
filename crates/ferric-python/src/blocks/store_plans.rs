//! Memory-plan pieces of the tensor store, for prototyping a method's plan:
//!
//! * `decide_tier_dependent(plan_for, policy="auto", disk_free=None)`: the
//!   store decision for a plan whose own terms depend on where its stores
//!   land (`ferric_mp2::panel_contract::decide_tier_dependent`).
//! * `ri_store_pack_elems(nv, blk)`: the per-job packing rows the store pp
//!   ladder may hold at once at `a`-block width `blk`
//!   (`ferric_mp2::packed_ladder::ri_store_pack_elems`).

use super::store::tier_name;
use crate::errors::{from_core, input_err};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_tensors::store::{StoragePolicy, StoreWant, Tier};
use pyo3::prelude::*;
use std::cell::RefCell;

/// A plan term from Python: `(label, elems, lifetime)`.
type Term = (String, usize, String);
/// A store from Python: `(label, rows, cols, panel_rows, recomputable)`.
type Want = (String, usize, usize, usize, bool);

/// `plan_for(tiers)` returns `(budget_bytes, terms, wants)`: `terms` are
/// `(label, elems, "resident" | "transient")` (f64 elements) and `wants` the
/// stores `(label, rows, cols, panel_rows, recomputable)` in the order they
/// leave memory; `tiers` (one of "memory", "disk", "recompute" per want, or
/// empty on the first call, which only counts the wants) is where the plan
/// may assume they end. Returns `(peak_bytes, tiers)`; MemoryError when even
/// the deepest tiers the policy allows do not fit.
#[pyfunction]
#[pyo3(signature = (plan_for, policy = "auto", disk_free = None))]
fn decide_tier_dependent(
    plan_for: Bound<'_, PyAny>,
    policy: &str,
    disk_free: Option<u64>,
) -> PyResult<(usize, Vec<&'static str>)> {
    let policy: StoragePolicy = policy.parse().map_err(input_err)?;
    let failed: RefCell<Option<PyErr>> = RefCell::new(None);
    let build = |tiers: &[Tier]| -> PyResult<(MemoryPlan, Vec<StoreWant>)> {
        let names: Vec<&str> = tiers.iter().map(|&t| tier_name(t)).collect();
        let (budget, terms, wants): (usize, Vec<Term>, Vec<Want>) =
            plan_for.call1((names,))?.extract()?;
        let mut plan = MemoryPlan::with_budget_bytes(budget, "python plan");
        for (label, elems, life) in terms {
            let life = match life.as_str() {
                "resident" => Lifetime::Resident,
                "transient" => Lifetime::Transient,
                other => {
                    return Err(input_err(format!(
                        "plan term {label:?}: lifetime {other:?}, expected \"resident\" or \"transient\""
                    )))
                }
            };
            plan.reserve(&label, elems, life);
        }
        let wants = wants
            .into_iter()
            .map(|(label, rows, cols, panel_rows, rec)| {
                let w = StoreWant::new(label, rows, cols, panel_rows);
                if rec {
                    w.recomputable()
                } else {
                    w
                }
            })
            .collect();
        Ok((plan, wants))
    };
    let (plan, r) = ferric_mp2::panel_contract::decide_tier_dependent(
        |tiers| match build(tiers) {
            Ok(p) => p,
            Err(e) => {
                failed.borrow_mut().get_or_insert(e);
                (
                    MemoryPlan::with_budget_bytes(usize::MAX, "failed"),
                    Vec::new(),
                )
            }
        },
        policy,
        disk_free,
        &mut |_, _| {},
    );
    if let Some(e) = failed.into_inner() {
        return Err(e);
    }
    let res = r.map_err(|e| from_core(&e))?;
    Ok((
        plan.peak_bytes(),
        res.iter().map(|r| tier_name(r.tier)).collect(),
    ))
}

/// f64 of the per-job `nv²` packing rows the store pp ladder may hold at once
/// at `a`-block width `blk`: one row per GEMM job, of which a block has at
/// most `PP_BLOCK_JOBS` plus the number of `a` it touches. A block is as many
/// packed pairs `(a, b >= a)` as the first (widest) `blk` values of `a` have,
/// so a later one, whose `a` have fewer pairs, may touch more than `blk` of
/// them. Part of `ladder_block_elems`.
#[pyfunction]
fn ri_store_pack_elems(nv: usize, blk: usize) -> usize {
    ferric_mp2::packed_ladder::ri_store_pack_elems(nv, blk)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decide_tier_dependent, m)?)?;
    m.add_function(wrap_pyfunction!(ri_store_pack_elems, m)?)
}
