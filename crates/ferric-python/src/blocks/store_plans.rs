//! Memory-plan pieces of the tensor store, for prototyping a method's plan:
//!
//! * `decide_tier_dependent(plan_for, policy="auto", disk_free=None)`: the
//!   store decision for a plan whose own terms depend on where its stores
//!   land (`ferric_tensors::store::decide_tier_dependent`).
//! * `ri_store_pack_elems(nv, blk)`: the per-job packing rows the store pp
//!   ladder may hold at once at `a`-block width `blk`
//!   (`ferric_tensors::contract::ladder::ri_store_pack_elems`).
//! * `cs_ccsd_plan(shape, budget_bytes, ...)`: the ladder route and the tiers
//!   closed-shell CCSD would take (`ferric_cc::ccsd_closed_shell::cs_ccsd_plan`).

use super::memory_plan::PyMemoryPlan;
use super::store::{tier_name, PyResidency};
use crate::errors::{from_core, input_err};
use ferric_cc::ccsd_closed_shell::{self as cs, LadderRoute};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_mp2::mo_transform::AoTier;
use ferric_tensors::store::{StoragePolicy, StoreWant, Tier};
use pyo3::prelude::*;
use pyo3::types::PyDict;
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
    let (plan, r) = ferric_tensors::store::decide_tier_dependent(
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
    ferric_tensors::contract::ladder::ri_store_pack_elems(nv, blk)
}

/// The plan closed-shell CCSD would run under `budget_bytes`, from the shape
/// `(no, nv, nbas, naux)` alone (`ferric_cc::ccsd_closed_shell::cs_ccsd_plan`):
/// a dict of `ladder_route` (`"dense"` or `"ri"`), `ladder_block` (the RI
/// `a`-block width, else `None`), the tier of the setup's AO 3-index tensor
/// `ao`, the tier of the DIIS history `diis`, the `Residency` of the `(kd|ac)`
/// integrals `ovvv`, and the `MemoryPlan` `plan`. MemoryBudgetError when nothing the
/// storage policy (`set_storage`) allows fits.
#[pyfunction]
#[pyo3(signature = (shape, budget_bytes, ladder="auto", ri_ladder_block=None, diis_subspace=6))]
fn cs_ccsd_plan<'py>(
    py: Python<'py>,
    shape: (usize, usize, usize, usize),
    budget_bytes: usize,
    ladder: &str,
    ri_ladder_block: Option<usize>,
    diis_subspace: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (no, nv, nbas, naux) = shape;
    let shape = cs::CsCcsdShape {
        no,
        nv,
        nbas,
        naux,
        diis_subspace,
    };
    let cfg = ferric_cc::CcConfig {
        ladder: ferric_cc::CcsdLadder::parse_config_str(ladder).map_err(input_err)?,
        ri_ladder_block,
        diis_subspace,
        ..Default::default()
    };
    let p = cs::cs_ccsd_plan(shape, &cfg, budget_bytes).map_err(|e| from_core(&e))?;
    let (route, block) = match p.route {
        LadderRoute::Dense => ("dense", None),
        LadderRoute::Ri { block } => ("ri", Some(block)),
    };
    let ao = match p.ao {
        AoTier::Dense => Tier::Memory,
        AoTier::Panels(r) => r.tier,
    };
    let d = PyDict::new(py);
    d.set_item("ladder_route", route)?;
    d.set_item("ladder_block", block)?;
    d.set_item("ao", tier_name(ao))?;
    d.set_item("diis", tier_name(p.diis))?;
    d.set_item("ovvv", Py::new(py, PyResidency { inner: p.ovvv })?)?;
    d.set_item("plan", Py::new(py, PyMemoryPlan { inner: p.plan })?)?;
    Ok(d)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decide_tier_dependent, m)?)?;
    m.add_function(wrap_pyfunction!(cs_ccsd_plan, m)?)?;
    m.add_function(wrap_pyfunction!(ri_store_pack_elems, m)?)
}
