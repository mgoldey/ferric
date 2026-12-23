//! `B(P|ia)` on the tensor store, and the dRPA frequency loop that reads it
//! panel by panel.
//!
//! # Layout
//!
//! `B_ov` is `(naux, nov)`, aux-major, `nov = nocc·nvir` columns `ia = i·nvir + a`.
//! It is held as `Panels` of `ceil(nov / W)` rows: row `k` is the ov panel
//! `B[:, kW .. min((k+1)W, nov)]`, stored aux-major as `(naux, W)` and
//! zero-padded past the ragged end of the last panel. `W` is the frequency
//! loop's panel width.
//!
//! # Tiers
//!
//! One producer fills a panel: it streams the occupied orbitals the panel's
//! columns touch (`i0..i1`, all of them when `W` is a multiple of `nvir`)
//! through the shared AO→MO streamer
//! ([`ferric_mp2::rimp2::stream_dressed_mo_band`], on
//! [`ferric_mp2::mo_factors`]) and keeps the panel's columns. In memory and on
//! disk it runs once per panel at build time; recomputed, nothing is stored
//! and it runs again when the frequency loop reads the panel (once per run:
//! the loop is panel-outer). The producer sees the same panel on every tier,
//! so the panels, and everything summed from them, have the same bits on
//! every tier.
//!
//! # The loop
//!
//! In core ([`crate::energy`]) the frequency loop is frequency-outer: each
//! worker takes a frequency ω and sums `ε̃(iω) = I + Σ_panels (B_p∘s_p)(B_p∘s_p)ᵀ`
//! over the ov panels of width `W`, in order. Here it is panel-outer,
//! frequency-inner: each panel is read once (from memory, from disk with the
//! next one read ahead, or regenerated) and added into one `naux × naux`
//! accumulator per frequency. Each accumulator receives the same panels, in
//! the same order, through the same kernel (the shared loop,
//! [`crate::panel_freq::dielectrics_over_panels`]) with
//! a scratch of the same width, so for a given `B` the summands have the bits
//! of the in-core loop at the same `W` (unit tests below).
//!
//! The in-core route builds `B` in one streamed pass over every occupied
//! orbital; the producer streams `i0..i1` alone, a GEMM of another shape, so
//! the store route's `B` equals the in-core route's to rounding, not
//! necessarily to the bit (`tests/b_ov_store_disk.rs` measures it). The store
//! route is taken only when the in-core plan does not fit, or under
//! `[memory] storage = "disk"` / `"recompute"`.
//!
//! # Memory
//!
//! The store route holds the metric planes, the `B` panels its tier charges
//! (all of them in memory, two on disk — the one in use and the one read
//! ahead — one recomputed), `n_quad` accumulators of `naux²`, one scaled panel
//! per worker and the producer's block, instead of the whole `B` and one
//! `naux²` plane per worker. A run is refused only when even the recomputed
//! tier at width 1 does not fit.

use crate::energy::dielectric_trace_log_summand;
use crate::panel_freq::{dielectrics_over_panels, OvPanelSource};
use crate::sternheimer::build_scale_factors;
use ferric_core::FerricError;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_tensors::store::{Panels, Residency, StoreWant, Tier};
use ndarray::{s, Array2, ArrayView2, ArrayViewMut2};

/// `B(P|ia)`, `(naux, nov)`, in ov panels of `width` columns (see the module
/// docs).
pub struct BOvPanels<'p> {
    panels: Panels<'p>,
    naux: usize,
    nov: usize,
    width: usize,
}

/// Panels of `width` columns covering `nov`.
fn n_panels(nov: usize, width: usize) -> usize {
    nov.div_ceil(width.max(1)).max(1)
}

fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("B(P|ia) panel shape: {e}"))
}

/// Columns `[c0, c1)` of ov panel `k`.
fn panel_cols(k: usize, width: usize, nov: usize) -> (usize, usize) {
    (k * width, ((k + 1) * width).min(nov))
}

impl<'p> BOvPanels<'p> {
    /// The store want of a `(naux, nov)` `B` in panels of `width` columns
    /// (recomputable: the producer regenerates a panel from the AO source).
    pub fn want(naux: usize, nov: usize, width: usize) -> StoreWant {
        StoreWant::new(
            "B(P|ia) [ov panel][P][ia]",
            n_panels(nov, width),
            naux.saturating_mul(width.max(1)),
            1,
        )
        .recomputable()
    }

    /// Panels of `width` columns at `residency`, panel `k` (columns
    /// `[c0, c1)`) filled by `fill(c0, c1, out)` into `out` `(naux, c1 − c0)`.
    fn with_producer(
        (naux, nov, width): (usize, usize, usize),
        residency: &Residency,
        mut fill: impl FnMut(usize, usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError> + 'p,
    ) -> Result<Self, FerricError> {
        let width = width.clamp(1, nov.max(1));
        let w = Self::want(naux, nov, width);
        let panels = Panels::build(w.rows, w.cols, &w.label, residency, move |k0, mut rows| {
            for (dk, row) in rows.outer_iter_mut().enumerate() {
                let (c0, c1) = panel_cols(k0 + dk, width, nov);
                let mut panel = row
                    .into_shape_with_order((naux, width))
                    .map_err(shape_err)?;
                panel.slice_mut(s![.., c1 - c0..]).fill(0.0);
                fill(c0, c1, panel.slice_mut(s![.., ..c1 - c0]))?;
            }
            Ok(())
        })?;
        Ok(Self {
            panels,
            naux,
            nov,
            width,
        })
    }

    /// An in-core `b_ov` `(naux, nov)` in panels of `width` columns.
    pub fn from_dense(
        b_ov: ArrayView2<'p, f64>,
        width: usize,
        residency: &Residency,
    ) -> Result<Self, FerricError> {
        let (naux, nov) = b_ov.dim();
        Self::with_producer((naux, nov, width), residency, move |c0, c1, mut out| {
            out.assign(&b_ov.slice(s![.., c0..c1]));
            Ok(())
        })
    }

    /// `B = m (Q|ia)` (`c_occ`, `c_vir` the active occupied and the virtual
    /// coefficients) streamed from `src` into panels of `width` columns at
    /// `residency`. Each panel streams the occupied orbitals its columns
    /// touch; recomputed, `src` stays borrowed for the panels' lifetime.
    pub fn build(
        src: &'p mut ThreeIndexSource,
        m: &'p Array2<f64>,
        (c_occ, c_vir): (&'p Array2<f64>, &'p Array2<f64>),
        width: usize,
        residency: &Residency,
    ) -> Result<Self, FerricError> {
        let naux = m.nrows();
        let nvir = c_vir.ncols();
        let nov = c_occ.ncols() * nvir;
        Self::with_producer((naux, nov, width), residency, move |c0, c1, mut out| {
            let (i0, i1) = (c0 / nvir, c1.div_ceil(nvir));
            let left = c_occ.slice(s![.., i0..i1]).to_owned();
            let block = ferric_mp2::rimp2::stream_dressed_mo_band(src, m, &left, c_vir, None)?;
            let off = i0 * nvir;
            out.assign(&block.slice(s![.., c0 - off..c1 - off]));
            Ok(())
        })
    }

    /// Where the panels live.
    pub fn tier(&self) -> Tier {
        self.panels.tier()
    }

    /// `B` back as one `(naux, nov)` matrix (reads every panel).
    pub fn to_dense(&mut self) -> Result<Array2<f64>, FerricError> {
        let mut out = Array2::<f64>::zeros((self.naux, self.nov));
        self.for_each_panel(&mut |c0, c1, panel| {
            out.slice_mut(s![.., c0..c1]).assign(&panel);
            Ok(())
        })?;
        Ok(out)
    }

    /// The per-frequency summands `S(iω) = ln det ε̃ − tr(ε̃ − I)` of the
    /// aux-basis log-det route, `ε̃(iω) = I + B S(iω)² Bᵀ`, from the shared
    /// panel-outer loop ([`dielectrics_over_panels`]): each panel read or
    /// regenerated once for all frequencies, and the bits of
    /// `energy::eval_trace_log_summands_aux_panelled` at the panel width
    /// `W`.
    pub fn trace_log_summands(
        &mut self,
        eps_occ: &[f64],
        eps_vir: &[f64],
        quad_freqs: &[f64],
    ) -> Result<Vec<f64>, FerricError> {
        use ferric_integrals::blas_threads::with_blas_threads;
        use rayon::prelude::*;
        if eps_occ.len() * eps_vir.len() != self.nov {
            return Err(FerricError::General(format!(
                "B(P|ia) store: {} occupied x {} virtual energies for {} columns",
                eps_occ.len(),
                eps_vir.len(),
                self.nov
            )));
        }
        let scales: Vec<_> = quad_freqs
            .iter()
            .map(|&omega| build_scale_factors(eps_occ, eps_vir, omega))
            .collect();
        let eps = dielectrics_over_panels(self, &scales)?;
        with_blas_threads(1, || {
            eps.par_iter()
                .map(|e| dielectric_trace_log_summand(e, "dielectric log-det failed"))
                .collect()
        })
    }
}

impl OvPanelSource for BOvPanels<'_> {
    fn naux(&self) -> usize {
        self.naux
    }
    fn nov(&self) -> usize {
        self.nov
    }
    fn width(&self) -> usize {
        self.width
    }
    fn for_each_panel(
        &mut self,
        f: &mut dyn FnMut(usize, usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (naux, nov, width) = (self.naux, self.nov, self.width);
        self.panels.for_each_panel(|k0, rows| {
            for (dk, row) in rows.outer_iter().enumerate() {
                let (c0, c1) = panel_cols(k0 + dk, width, nov);
                let panel = row
                    .into_shape_with_order((naux, width))
                    .map_err(shape_err)?;
                f(c0, c1, panel.slice(s![.., ..c1 - c0]))?;
            }
            Ok(())
        })
    }
}

pub use ferric_mp2::mo_factors::ao_source_budget;

/// The store route of the aux-basis log-det dRPA: where `B` lives, its panel
/// width and AO budget, and the pool charge held for the run.
#[derive(Debug)]
pub(crate) struct StoredPlan {
    residency: Residency,
    width: usize,
    ao_budget: usize,
    _charge: ferric_core::memory::pool::Reservation,
}

/// Decide whether the aux-basis log-det route of `config` runs on the store
/// route, and plan it. `None`: the in-core route runs, unchanged (its plan
/// fits and the policy is `auto`, or the policy is `memory`, or the run asks
/// for the diagnostic energy, which reads the dense `B`).
///
/// The in-core loop and the store give the same bits at one width. A set
/// budget fixes the width; without one the in-core loop runs at full width, so
/// a run that live memory sends to the store sums in narrower panels, and that
/// is recorded as a change.
///
/// The panel width `W` is a function of the shape and the budget only, never
/// of the tier or the policy: when the in-core plan fits, the in-core loop's
/// own width; otherwise the widest `W` (a multiple of `nvir` once it reaches
/// `nvir`) whose two read panels, per-worker scaled panels and producer
/// block fit beside the metric planes, the `n_quad` accumulators and the
/// stream chunk. [`ferric_tensors::store::decide_all`] then keeps `B` in
/// memory if it fits, else on disk, else recomputed.
pub(crate) fn plan_stored_route(
    mol: &ferric_core::mol::Molecule,
    obs: &ferric_integrals::basis_bridge::PreparedBasis,
    nmo: usize,
    dfbs: &ferric_integrals::basis_bridge::PreparedBasis,
    config: &crate::config::PdepRpaConfig,
) -> Result<Option<StoredPlan>, FerricError> {
    use ferric_tensors::store::{storage_policy, StoragePolicy};
    if config.run_diagnostics {
        return Ok(None);
    }
    let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
    let (shape, charge, allowance) =
        crate::closed_shell_charge(mol, obs, nmo, dfbs, config, planes)?;
    let budget = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);
    // The route sets the panel width, so it is decided at the nominal worker
    // count whatever the pool. `charge` holds one worker's scratch, the least
    // the in-core loop runs with.
    let in_core_need = in_core_need(shape, config, planes);
    let in_core_fits = in_core_need <= budget;
    let policy = storage_policy()?;
    match policy {
        StoragePolicy::Memory => return Ok(None),
        StoragePolicy::Auto if in_core_fits => return Ok(None),
        _ => {}
    }
    let in_core_runs = policy == StoragePolicy::Auto && charge.total <= budget;
    let plan = stored_plan(config, (shape, &charge, allowance), (in_core_need, budget));
    match plan {
        // The store does not fit either, but the in-core loop does with fewer
        // workers' scratch: run that rather than refuse.
        Err(_) if in_core_runs => Ok(None),
        p => p.map(Some),
    }
}

/// What the in-core route needs at the nominal worker count
/// ([`crate::energy::NOMINAL_PANEL_WORKERS`]).
fn in_core_need(
    shape: crate::budget::PeakEstimateShape,
    config: &crate::config::PdepRpaConfig,
    planes: crate::budget::EnergyRoutePlanes,
) -> usize {
    let nominal = crate::budget::PeakEstimateShape {
        n_workers: crate::energy::NOMINAL_PANEL_WORKERS,
        ..shape
    };
    let budget = ferric_core::memory::resolve_budget(config.memory_budget_bytes);
    crate::closed_shell_charge_of(
        nominal,
        planes,
        crate::frequency_loop_is_panelled(config),
        (budget.bytes, budget.explicit_bytes()),
    )
    .0
    .total
}

/// The store route's plan for a run whose in-core route needs `in_core_need`
/// of the `budget` bytes ([`plan_stored_route`]).
fn stored_plan(
    config: &crate::config::PdepRpaConfig,
    (shape, charge, allowance): (
        crate::budget::PeakEstimateShape,
        &crate::budget::ScanCharge,
        crate::energy::PanelAllowance,
    ),
    (in_core_need, budget): (usize, usize),
) -> Result<StoredPlan, FerricError> {
    use ferric_core::memory::plan::{Lifetime, MemoryPlan, WidthRule};
    use ferric_tensors::store::decide_all;
    let in_core_fits = in_core_need <= budget;
    let workers = crate::energy::panel_sizing_workers();
    let (m, nvir) = (shape.naux, shape.nvir);
    let nov = shape.nocc.saturating_mul(nvir);
    let b_elems = m.saturating_mul(nov);
    let mut plan = MemoryPlan::with_budget_bytes(
        budget,
        format!("PDEP-RPA aux log-det, B(P|ia) on the tensor store (naux={m}, nov={nov})"),
    );
    plan.reserve(
        "RI metric planes",
        (charge.persistent / 8).saturating_sub(b_elems),
        Lifetime::Resident,
    );
    // The producer's stream chunk, at its widest (every ov column).
    plan.reserve(
        "MO stream chunk",
        ferric_mp2::rimp2::mo_stream_scratch_bytes(m, nov) / 8,
        Lifetime::Resident,
    );
    let acc = shape.n_quad.max(1).saturating_mul(m).saturating_mul(m);
    let drpa_label = "dRPA phase: n_quad naux^2 accumulators + scaled panels + producer block";
    plan.reserve(drpa_label, acc, Lifetime::Transient);
    // Per column: two read panels, one scaled panel per worker, and the
    // producer's block (the panel's occupied rows; up to `W + 2·nvir`
    // columns, bounded by one column of slack per column plus `2·nvir`).
    let slack = 2usize.saturating_mul(nvir).saturating_mul(m);
    plan.reserve("producer block slack", slack, Lifetime::Resident);
    let per_col = (3 + workers).saturating_mul(m);
    let width = if in_core_fits {
        crate::energy::panel_width(m, nov, workers, allowance)
    } else {
        let w = plan.fit_width_aligned(per_col, WidthRule::up_to(nov));
        if w >= nvir.max(1) {
            w - w % nvir
        } else {
            w
        }
    };
    let scratch = (1 + workers).saturating_mul(m).saturating_mul(width);
    plan.reserve(drpa_label, acc.saturating_add(scratch), Lifetime::Transient);
    let residency = decide_all(&mut plan, &[BOvPanels::want(m, nov, width)])?[0];
    plan.check()?;
    let _charge = ferric_core::memory::pool::reserve_global(plan.label(), plan.peak_bytes())?;
    let ao_budget = budget.saturating_sub(plan.peak_bytes()).max(1);
    {
        use ferric_core::memory::{choices, resolve_numeric_budget, BudgetSource};
        const SITE: &str = crate::energy::FREQUENCY_PANEL_SITE;
        let numeric = resolve_numeric_budget(config.memory_budget_bytes);
        let chosen = format!("panels of {width} of {nov} occupied-virtual columns");
        // Panels of whole blocks of the sum over them move no bit.
        let block = crate::sternheimer::SYRK_SUM_BLOCK;
        if width >= nov || width.is_multiple_of(block) {
            choices::record(SITE, chosen, numeric);
        } else if numeric.source == BudgetSource::Nominal && !in_core_fits {
            let why = format!(
                "the full-width loop needs {:.3} GB, more than the {:.3} GB budget",
                in_core_need as f64 / 1e9,
                budget as f64 / 1e9
            );
            choices::record_changed(SITE, chosen, numeric, why);
        } else {
            let why = format!("its panels are not whole blocks of {block} columns");
            choices::record_narrowed(SITE, chosen, numeric, why);
        }
    }
    Ok(StoredPlan {
        residency,
        width,
        ao_budget,
        _charge,
    })
}

/// The closed-shell aux-basis log-det dRPA energy on the store route `plan`:
/// `B` from the AO source into its panels ([`BOvPanels::build`], with the
/// operator's [`MetricFactor`] — the dressing `compute_rpa_intermediates`
/// uses), then the panel-outer frequency loop. Returns the summands and
/// `naux`.
///
/// [`MetricFactor`]: ferric_mp2::metric_factor::MetricFactor
pub(crate) fn stored_aux_summands(
    sys: (
        &ferric_core::mol::Molecule,
        &ferric_integrals::basis_bridge::PreparedBasis,
        &ferric_integrals::basis_bridge::PreparedBasis,
        ferric_integrals::operator::Operator,
        &ferric_scf::ScfResult,
    ),
    config: &crate::config::PdepRpaConfig,
    plan: &StoredPlan,
) -> Result<(Vec<f64>, usize), FerricError> {
    let (mol, obs, dfbs, op, rhf) = sys;
    let fc = config.frozen_core;
    let nocc_total = (mol.nelec() as usize) / 2;
    let nocc = ferric_mp2::rimp2::active_occ(nocc_total, fc)?;
    let c = rhf.mos_r();
    let nvir = ferric_core::orbitals::active_vir(c, nocc_total)?;
    let c_occ = c.slice(s![.., fc..fc + nocc]).to_owned();
    let c_vir = c.slice(s![.., nocc_total..nocc_total + nvir]).to_owned();
    let m = ferric_mp2::metric_factor::MetricFactor::for_operator(op, dfbs)?.into_matrix()?;
    let budget = ao_source_budget(plan.ao_budget, dfbs.nbasis(), obs.nbasis())?;
    let mut src = ThreeIndexSource::build(op, obs, dfbs, budget)?;
    let t = crate::timing::Stage::start("pdep:b_ov_store(ERI3+metric+MOtransform)");
    let mut b = BOvPanels::build(&mut src, &m, (&c_occ, &c_vir), plan.width, &plan.residency)?;
    t.end();
    let e = rhf.eps_r();
    let (quad_freqs, _) = crate::quadrature::build_quadrature(&config.quadrature);
    let t = crate::timing::Stage::start("pdep:freq_quad(aux-basis logdet, stored B)");
    let summands = b.trace_log_summands(
        &e[fc..fc + nocc],
        &e[nocc_total..nocc_total + nvir],
        &quad_freqs,
    )?;
    t.end();
    Ok((summands, m.nrows()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::{eval_trace_log_summands_aux_panelled, PanelAllowance};

    fn fill(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }

    const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];

    /// Catches: the store route taken at eight threads and the in-core one at
    /// one, on the same input and set budget, where only the scratch of the
    /// live workers decides whether the in-core plan fits.
    #[test]
    fn the_storage_route_does_not_read_the_thread_count() {
        let planes = crate::budget::EnergyRoutePlanes::AuxBasisLogDet;
        let shape = |n_workers: usize| crate::budget::PeakEstimateShape {
            naux: 400,
            nocc: 10,
            nvir: 60,
            n_quad: 16,
            n_workers,
            n_keep: 400,
            grid: None,
            nao: 70,
            need_inv_dielectric: false,
        };
        let mut live_differs = false;
        for mb in 1..60usize {
            let budget = mb << 20;
            let config = crate::config::PdepRpaConfig {
                memory_budget_bytes: Some(budget),
                ..Default::default()
            };
            let fits = |n: usize| in_core_need(shape(n), &config, planes) <= budget;
            assert_eq!(fits(1), fits(8), "{mb} MiB");
            let live = |n: usize| {
                let at = (budget, Some(budget));
                crate::closed_shell_charge_of(shape(n), planes, true, at)
                    .0
                    .total
                    <= budget
            };
            live_differs |= live(1) != live(8);
        }
        assert!(live_differs, "vacuous: the live charge decides the same");
    }

    /// The panel-outer loop over a stored `B`, on every tier, gives the bits
    /// of the in-core frequency-outer loop at the same panel width, for a
    /// full-width panel, an aligned one and a ragged one.
    #[test]
    fn stored_summands_are_the_in_core_bits_on_every_tier() {
        let (naux, nocc, nvir) = (19, 3, 7);
        let nov = nocc * nvir;
        let mut seed = 11u64;
        let b = Array2::from_shape_fn((naux, nov), |_| 0.3 * fill(&mut seed));
        let eo: Vec<f64> = (0..nocc).map(|i| -1.6 + 0.3 * i as f64).collect();
        let ev: Vec<f64> = (0..nvir).map(|a| 0.2 + 0.17 * a as f64).collect();
        let freqs = [0.05, 0.4, 1.3, 7.0];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // Scratch allowances giving about W = nov, 2·nvir (aligned) and 5
        // (ragged) for 8 nominal workers, n·(m·W + m²)·8 bytes; the width is
        // the in-core loop's own for the live pool.
        let workers = crate::energy::panel_sizing_workers();
        let mut widths = Vec::new();
        for target in [nov, 2 * nvir, 5] {
            let allowance = PanelAllowance::Scratch(8 * (naux * target + naux * naux) * 8);
            let w = crate::energy::panel_width(naux, nov, workers, allowance);
            widths.push(w);
            let reference =
                eval_trace_log_summands_aux_panelled(&b, &eo, &ev, &freqs, allowance).unwrap();
            for tier in TIERS {
                let r = Residency {
                    tier,
                    panel_rows: 1,
                };
                let mut stored = BOvPanels::from_dense(b.view(), w, &r).unwrap();
                assert_eq!(stored.tier(), tier);
                assert_eq!(stored.to_dense().unwrap(), b, "W = {w}, {tier:?}");
                let got = stored.trace_log_summands(&eo, &ev, &freqs).unwrap();
                assert_eq!(bits(&got), bits(&reference), "W = {w}, {tier:?}");
            }
        }
        widths.dedup();
        assert_eq!(
            widths.len(),
            3,
            "the allowances must give three widths: {widths:?}"
        );
    }
}
