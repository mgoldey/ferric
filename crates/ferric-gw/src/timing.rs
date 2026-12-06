//! `FERRIC_TIMING` stage timers for the GW drivers.
//!
//! The whole-stage timers are [`ferric_core::timing::Stage`]s (wall, process
//! CPU and busy ratio), one `[timing] gw:<stage>` line per call: an evGW outer
//! iteration prints its own PDEP rebuild, projection and sweep lines, so the
//! per-iteration cost and the iteration count both read off the log.
//!
//! The QP sweep is one parallel region, and the placement rule of
//! `ferric_core::timing` forbids a `Stage` inside it. Its per-state pieces
//! (the screened elements, the Σc sums at the Padé nodes, the Padé fit, the QP
//! root search) are instead summed over workers into the counters below, one
//! clock read per piece per state (a few dozen per sweep, against pieces that
//! cost milliseconds), and only when timing is enabled. [`SweepTimer::end`]
//! prints them as `worker-sum` rows under the sweep's wall line: they add up to
//! about `busy ×` the sweep's wall time, not to the wall time itself.
//!
//! The counters are process-global. Two GW runs timed concurrently in one
//! process (parallel tests with `FERRIC_TIMING=1`) would mix their rows; the
//! numerics are untouched either way.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub(crate) use ferric_core::timing::{enabled, Stage};

/// One per-state piece of a QP sweep.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SweepPart {
    /// `screened_elements`: the `n_quad` GEMMs `W̃(iω_k)·M[:, m, :]`.
    Screened = 0,
    /// Σc at the Padé nodes from the screened elements (scalar sums).
    NodeSums = 1,
    /// The Thiele continued-fraction fit.
    PadeFit = 2,
    /// Linearized start, Newton iteration and the weighted-root fallback.
    QpRoot = 3,
}

const PART_LABELS: [&str; 4] = [
    "screened_elements",
    "sigma_c_node_sums",
    "pade_fit",
    "qp_root(newton+fallback)",
];

static PART_NS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static PART_CALLS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Open a per-state piece; `None` (no clock read) when timing is off.
#[inline]
pub(crate) fn part_start() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Close a piece opened by [`part_start`], adding its wall time to the
/// worker-summed counter of `part`.
#[inline]
pub(crate) fn part_end(part: SweepPart, t0: Option<Instant>) {
    if let Some(t0) = t0 {
        let ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        PART_NS[part as usize].fetch_add(ns, Ordering::Relaxed);
        PART_CALLS[part as usize].fetch_add(1, Ordering::Relaxed);
    }
}

fn snapshot() -> [(u64, u64); 4] {
    std::array::from_fn(|i| {
        (
            PART_NS[i].load(Ordering::Relaxed),
            PART_CALLS[i].load(Ordering::Relaxed),
        )
    })
}

/// A QP sweep's wall-time [`Stage`] plus the worker-summed per-state pieces
/// accumulated while it ran.
pub(crate) struct SweepTimer {
    label: &'static str,
    stage: Stage,
    before: Option<[(u64, u64); 4]>,
}

impl SweepTimer {
    /// Start timing the sweep `label`.
    pub(crate) fn start(label: &'static str) -> Self {
        Self {
            label,
            stage: Stage::start(label),
            before: enabled().then(snapshot),
        }
    }

    /// Print the sweep's wall line, then one worker-sum row per piece.
    pub(crate) fn end(self) {
        self.stage.end();
        let Some(before) = self.before else { return };
        let after = snapshot();
        for (i, name) in PART_LABELS.iter().enumerate() {
            let ns = after[i].0.saturating_sub(before[i].0);
            let calls = after[i].1.saturating_sub(before[i].1);
            if calls == 0 {
                continue;
            }
            eprintln!(
                "[timing]   {}/{:<28} {:>9.1} ms  worker-sum, {} calls",
                self.label,
                name,
                ns as f64 * 1e-6,
                calls
            );
        }
    }
}

/// Print the outer-iteration count of an evGW/evGW₀ loop.
pub(crate) fn outer_iterations(label: &str, n: usize, converged: bool) {
    if enabled() {
        eprintln!("[timing] {label} outer iterations {n} (converged: {converged})");
    }
}
