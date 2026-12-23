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
//! * `u_ccsd_plan`, `u_ccsd_t_plan`, `u_linlccd_plan` and `adc2_plan`: the
//!   same for the open-shell solvers and ADC(2).
//! * `cs_t_plan(shape, budget_bytes)`: the same for the closed-shell (T)
//!   triples (`ferric_cc::ccsd_t_closed_shell::cs_t_plan`).
//! * `plan_ao_setup(shape, width, budget_bytes, held=0)`: where a method keeps
//!   the AO 3-index tensor while it builds dressed blocks from it
//!   (`ferric_mp2::mo_transform::AoSetup`).
//! * `linlccd_hh_solve(b_ov, b_oo, eps_occ, eps_vir, panel=None)`: LinLCCD(hh)
//!   amplitudes by one eigendecomposition (`ferric_cc::linlccd_hh_direct`).
//! * `linlccd_hh_spin_block(b_ov, w, eps_occ, eps_vir, same_spin, panel=None)`:
//!   one spin block of the open-shell solution.

use super::memory_plan::PyMemoryPlan;
use super::store::{tier_name, PyResidency};
use crate::errors::{from_core, input_err};
use ferric_cc::ccsd_closed_shell::{self as cs, LadderRoute};
use ferric_cc::linlccd::LadderVariant;
use ferric_cc::linlccd_u::ULinLccdShape;
use ferric_cc::u_ccsd::UCcsdShape;
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_mp2::mo_transform::{dressed_setup_elems, AoSetup, AoTier};
use ferric_tensors::store::{Residency, StoragePolicy, StoreWant, Tier};
use numpy::{PyArray2, PyArray4, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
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
/// may assume they end. Returns `(peak_bytes, tiers)`; MemoryBudgetError when even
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
/// at `a`-block width `blk`: one row per GEMM job, of which a block has one
/// per `W_PAIRS` pairs plus the number of `a` it touches, at most
/// `PP_PACK_JOBS` of them at once. A block is as many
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
    let d = plan_dict(py, p.plan, p.ao)?;
    d.set_item("ladder_route", route)?;
    d.set_item("ladder_block", block)?;
    d.set_item("diis", tier_name(p.diis))?;
    d.set_item("ovvv", residencies(py, [p.ovvv])?.remove(0))?;
    Ok(d)
}

/// The dict every solver plan starts from: `plan` and the tier `ao` of the
/// setup's AO 3-index tensor.
fn plan_dict(py: Python<'_>, plan: MemoryPlan, ao: AoTier) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("ao", ao_tier_name(ao))?;
    d.set_item("plan", Py::new(py, PyMemoryPlan { inner: plan })?)?;
    Ok(d)
}

fn residencies(
    py: Python<'_>,
    at: impl IntoIterator<Item = Residency>,
) -> PyResult<Vec<Py<PyResidency>>> {
    at.into_iter()
        .map(|inner| Py::new(py, PyResidency { inner }))
        .collect()
}

/// `((no_a, no_b), (nv_a, nv_b), nbas, naux)`.
type SpinShape = ((usize, usize), (usize, usize), usize, usize);

fn u_ccsd_shape((no, nv, nbas, naux): SpinShape, diis_subspace: usize) -> UCcsdShape {
    UCcsdShape {
        no: no.into(),
        nv: nv.into(),
        nbas,
        naux,
        diis_subspace,
    }
}

/// The plan UCCSD would run under `budget_bytes`, from the shape
/// `((no_a, no_b), (nv_a, nv_b), nbas, naux)` alone
/// (`ferric_cc::u_ccsd::u_ccsd_plan`): a dict of the tiers `ao` and `diis`,
/// the `Residency` lists `ovvv` (the `(kd|ac)` blocks, by the spins of
/// `(a,c)` and `(k,d)`: aa, bb, ba, ab) and `vvvv` (the ladder blocks aa, bb,
/// ab; `"recompute"` is the RI ladder), and the `MemoryPlan` `plan`.
/// MemoryBudgetError when nothing the storage policy allows fits.
#[pyfunction]
#[pyo3(signature = (shape, budget_bytes, diis_subspace=6))]
fn u_ccsd_plan(
    py: Python<'_>,
    shape: SpinShape,
    budget_bytes: usize,
    diis_subspace: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let p = ferric_cc::u_ccsd::u_ccsd_plan(u_ccsd_shape(shape, diis_subspace), budget_bytes)
        .map_err(|e| from_core(&e))?;
    let d = plan_dict(py, p.plan, p.ao)?;
    d.set_item("diis", tier_name(p.diis))?;
    d.set_item("ovvv", residencies(py, p.ovvv)?)?;
    d.set_item("vvvv", residencies(py, p.vvvv)?)?;
    Ok(d)
}

/// The plan UCCSD(T)'s triples would run under `budget_bytes`
/// (`ferric_cc::u_ccsd_t::u_ccsd_t_plan`), `shape` as in `u_ccsd_plan`: a dict
/// of the tier `ao`, the `Residency` list `teup` (the `(te|up)` blocks, by the
/// spins of `(t,e)` and `(u,p)`: aa, ab, ba, bb), `tile` (occupied orbitals
/// per tile, None when every block is in memory), `band` (triples formed at
/// once) and the `MemoryPlan` `plan`. MemoryBudgetError when it does not fit.
#[pyfunction]
fn u_ccsd_t_plan(
    py: Python<'_>,
    shape: SpinShape,
    budget_bytes: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let p = ferric_cc::u_ccsd_t::u_ccsd_t_plan(u_ccsd_shape(shape, 1), budget_bytes)
        .map_err(|e| from_core(&e))?;
    let d = plan_dict(py, p.plan, p.ao)?;
    d.set_item("teup", residencies(py, p.g1.into_iter().flatten())?)?;
    d.set_item("tile", p.tile)?;
    d.set_item("band", p.band)?;
    Ok(d)
}

/// The plan open-shell LinLCCD would run under `budget_bytes`
/// (`ferric_cc::linlccd_u::u_linlccd_plan`), `shape` as in `u_ccsd_plan`,
/// `variant` `"full"`, `"hh"` or `"drivers-only"`: a dict of the tiers `ao`
/// and `diis`, the `Residency` list `vvvv` (aa, bb, ab; None without the pp
/// ladder), `panels` (virtuals per panel of the direct solution, by block;
/// None for `"full"`) and the `MemoryPlan` `plan`. MemoryBudgetError when it does not fit.
#[pyfunction]
#[pyo3(signature = (shape, budget_bytes, variant="full", diis_subspace=6))]
fn u_linlccd_plan<'py>(
    py: Python<'py>,
    shape: SpinShape,
    budget_bytes: usize,
    variant: &str,
    diis_subspace: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let variant = LadderVariant::parse_config_str(variant).map_err(input_err)?;
    let (no, nv, nbas, naux) = shape;
    let shape = ULinLccdShape {
        no: no.into(),
        nv: nv.into(),
        nbas,
        naux,
        diis_subspace,
    };
    let p = ferric_cc::linlccd_u::u_linlccd_plan(shape, variant, budget_bytes)
        .map_err(|e| from_core(&e))?;
    let d = plan_dict(py, p.plan, p.ao)?;
    d.set_item("diis", tier_name(p.diis))?;
    d.set_item("panels", p.panel_virtuals)?;
    let vvvv = p.vvvv.map(|v| residencies(py, v)).transpose()?;
    d.set_item("vvvv", vvvv)?;
    Ok(d)
}

/// The plan ADC(2) would run under `budget_bytes`, from the shape
/// `(no, nv, nbas, naux)` and the Davidson space `max_space`
/// (`ferric_cc::adc2::adc2_plan`): a dict of the tiers `ao` and `theta`,
/// `band` (occupied orbitals per band of a product), `block` (occupied orbitals
/// per GEMM, which alone can move the last digits) and the `MemoryPlan` `plan`. MemoryBudgetError when it does not fit.
#[pyfunction]
#[pyo3(signature = (shape, budget_bytes, max_space=50))]
fn adc2_plan(
    py: Python<'_>,
    shape: (usize, usize, usize, usize),
    budget_bytes: usize,
    max_space: usize,
) -> PyResult<Bound<'_, PyDict>> {
    let (no, nv, nbas, naux) = shape;
    let shape = ferric_cc::adc2::Adc2Shape {
        no,
        nv,
        nbas,
        naux,
        max_space,
    };
    let p = ferric_cc::adc2::adc2_plan(shape, budget_bytes).map_err(|e| from_core(&e))?;
    let d = plan_dict(py, p.plan, p.ao)?;
    d.set_item("theta", tier_name(p.theta))?;
    d.set_item("band", p.band)?;
    d.set_item("block", p.block)?;
    Ok(d)
}

fn ao_tier_name(ao: AoTier) -> &'static str {
    tier_name(match ao {
        AoTier::Dense => Tier::Memory,
        AoTier::Panels(r) => r.tier,
    })
}

/// The plan the closed-shell (T) triples would run under `budget_bytes`, from
/// the shape `(no, nv, nbas, naux)` alone
/// (`ferric_cc::ccsd_t_closed_shell::cs_t_plan`): a dict of the `Residency` of
/// the `(kd|ac)` integrals `ovvv`, the tier `ao` of the setup's AO 3-index
/// tensor, the `MemoryPlan` `plan` of the triples loop, the peak `setup_bytes`
/// of the setup, `ovvv_panel_reads`, the panels one run reads (1 in memory),
/// and `c_batch`, the `c` values per GEMM. MemoryBudgetError when nothing the storage policy allows fits.
#[pyfunction]
fn cs_t_plan(
    py: Python<'_>,
    shape: (usize, usize, usize, usize),
    budget_bytes: usize,
) -> PyResult<Bound<'_, PyDict>> {
    use ferric_cc::ccsd_t_closed_shell as t;
    let (no, nv, nbas, naux) = shape;
    let shape = t::CsTShape { no, nv, nbas, naux };
    let p = t::cs_t_plan(shape, budget_bytes).map_err(|e| from_core(&e))?;
    let panels = nv.div_ceil(p.ovvv.panel_rows.max(1));
    let d = plan_dict(py, p.plan, p.ao)?;
    d.set_item("ovvv", residencies(py, [p.ovvv])?.remove(0))?;
    d.set_item("ovvv_panel_reads", t::t_ovvv_panel_reads(panels))?;
    d.set_item("setup_bytes", p.setup_bytes)?;
    d.set_item("c_batch", p.c_batch)?;
    Ok(d)
}

/// Where a method keeps the AO 3-index tensor `(naux, nao**2)` while it builds
/// dressed blocks of `width` MO pairs in total from it, beside `held` f64 of
/// its own (`ferric_mp2::mo_transform::AoSetup`): `(tier, rows, plan)`, the
/// rows in memory at once and the `MemoryPlan` of the setup. The tensor goes to
/// disk, or is recomputed, when it does not fit or the storage policy
/// (`set_storage`) says so. When nothing fits it stays in memory and
/// `plan.check()` refuses.
#[pyfunction]
#[pyo3(signature = (shape, width, budget_bytes, held=0))]
fn plan_ao_setup(
    shape: (usize, usize),
    width: usize,
    budget_bytes: usize,
    held: usize,
) -> PyResult<(&'static str, usize, PyMemoryPlan)> {
    let (naux, nao) = shape;
    let mut plan = MemoryPlan::with_budget_bytes(budget_bytes, "AO setup");
    plan.reserve("held", held, Lifetime::Resident);
    let ao = AoSetup {
        label: "setup: eri3_ao (P|mn) + dressed blocks",
        naux,
        nao,
        beside: dressed_setup_elems(naux, width),
        later: 0,
    }
    .decide(&mut plan)
    .map_err(|e| from_core(&e))?;
    let rows = match ao {
        AoTier::Dense => naux,
        AoTier::Panels(r) => r.panel_rows,
    };
    Ok((ao_tier_name(ao), rows, PyMemoryPlan { inner: plan }))
}

/// LinLCCD(hh) from the dressed blocks `b_ov` `(naux, o, v)` and `b_oo`
/// `(naux, o, o)`, or drivers-only (MP2 amplitudes) with `b_oo=None`:
/// `(E, T[i,j,a,b])`, the exact solution of the amplitude equation by one
/// `o**2` eigendecomposition, `panel` virtuals at a time (`None`: all).
/// ConvergenceError when the occupied pairs have no gap to the virtuals.
#[pyfunction]
#[pyo3(signature = (b_ov, b_oo, eps_occ, eps_vir, panel=None))]
fn linlccd_hh_solve<'py>(
    py: Python<'py>,
    b_ov: PyReadonlyArray3<'py, f64>,
    b_oo: Option<PyReadonlyArray3<'py, f64>>,
    eps_occ: PyReadonlyArray1<'py, f64>,
    eps_vir: PyReadonlyArray1<'py, f64>,
    panel: Option<usize>,
) -> PyResult<(f64, Bound<'py, PyArray4<f64>>)> {
    let (eo, ev) = (eps_occ.as_array().to_vec(), eps_vir.as_array().to_vec());
    let bov = b_ov.as_array().as_standard_layout().into_owned();
    let boo = b_oo.map(|b| b.as_array().as_standard_layout().into_owned());
    let (naux, no, nv) = (bov.dim().0, eo.len(), ev.len());
    let oo = boo.as_ref().map_or((naux, no, no), |b| b.dim());
    if bov.dim() != (naux, no, nv) || oo != (naux, no, no) {
        return Err(input_err(format!(
            "b_ov {:?} and b_oo {oo:?} do not match {no} occupied and {nv} virtual energies",
            bov.dim()
        )));
    }
    if panel == Some(0) {
        return Err(input_err("panel must be at least 1"));
    }
    let rows = panel.unwrap_or(nv);
    let (e, t) = py
        .allow_threads(|| {
            let boo = boo.map(|b| b.into_dyn());
            ferric_cc::linlccd_hh_direct::solve(bov.into_dyn(), boo, (&eo, &ev), rows)
        })
        .map_err(|e| from_core(&e))?;
    Ok((e, PyArray4::from_owned_array(py, t)))
}

/// One spin block of LinLCCD(hh) (`w=None`: drivers-only), solved directly
/// (`ferric_cc::linlccd_hh_direct::solve_spin_block`): `(E, T[pair, pair])`
/// with rows `(i,j)` and columns `(a,b)` over all pairs, or over `i<j`, `a<b`
/// with `(ia|jb) - (ib|ja)` for `same_spin`. `b_ov`, `eps_occ` and `eps_vir`
/// are pairs, one entry per spin of the block (the same twice for
/// `same_spin`); `w[(i,j),(k,l)]` is `(ik|jl)`, antisymmetrized for
/// `same_spin`. `panel` virtuals `a` at a time (`None`: all).
/// ConvergenceError without a gap.
#[pyfunction]
#[pyo3(signature = (b_ov, w, eps_occ, eps_vir, same_spin, panel=None))]
#[allow(clippy::type_complexity)]
fn linlccd_hh_spin_block<'py>(
    py: Python<'py>,
    b_ov: [PyReadonlyArray3<'py, f64>; 2],
    w: Option<PyReadonlyArray2<'py, f64>>,
    eps_occ: [PyReadonlyArray1<'py, f64>; 2],
    eps_vir: [PyReadonlyArray1<'py, f64>; 2],
    same_spin: bool,
    panel: Option<usize>,
) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
    use ferric_cc::linlccd_hh_direct::{solve_spin_block, PairKind};
    if panel == Some(0) {
        return Err(input_err("panel must be at least 1"));
    }
    let kind = if same_spin {
        PairKind::Strict
    } else {
        PairKind::All
    };
    let b = [&b_ov[0], &b_ov[1]].map(|b| b.as_array().as_standard_layout().into_owned());
    let w = w.map(|w| w.as_array().as_standard_layout().into_owned());
    let eo = eps_occ.map(|e| e.as_array().to_vec());
    let ev = eps_vir.map(|e| e.as_array().to_vec());
    let rows = panel.unwrap_or(usize::MAX);
    let (e, t) = py
        .allow_threads(|| {
            solve_spin_block(
                kind,
                [b[0].view(), b[1].view()],
                w,
                [&eo[0], &eo[1]],
                [&ev[0], &ev[1]],
                rows,
            )
        })
        .map_err(|e| from_core(&e))?;
    Ok((e, PyArray2::from_owned_array(py, t)))
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decide_tier_dependent, m)?)?;
    m.add_function(wrap_pyfunction!(cs_ccsd_plan, m)?)?;
    m.add_function(wrap_pyfunction!(cs_t_plan, m)?)?;
    m.add_function(wrap_pyfunction!(plan_ao_setup, m)?)?;
    m.add_function(wrap_pyfunction!(linlccd_hh_solve, m)?)?;
    m.add_function(wrap_pyfunction!(linlccd_hh_spin_block, m)?)?;
    m.add_function(wrap_pyfunction!(u_ccsd_plan, m)?)?;
    m.add_function(wrap_pyfunction!(u_ccsd_t_plan, m)?)?;
    m.add_function(wrap_pyfunction!(u_linlccd_plan, m)?)?;
    m.add_function(wrap_pyfunction!(adc2_plan, m)?)?;
    m.add_function(wrap_pyfunction!(ri_store_pack_elems, m)?)
}
