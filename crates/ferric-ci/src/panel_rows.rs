//! How many rows of a run's two-electron integral tensor are held at once,
//! and where the tensor lives.

use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::memory::{choices, resolve_numeric_budget};
use ferric_core::FerricError;
use ferric_tensors::store::{decide_all, Residency, StoreWant, Tier};

/// Bytes `want` charges when read in panels: the whole tensor when one panel
/// is all of it, else the most any tier off memory holds.
pub(crate) fn panelled_bytes(want: &StoreWant) -> usize {
    let tier = if want.panel_rows >= want.rows {
        Tier::Memory
    } else {
        Tier::Disk
    };
    want.charged_elems(tier).saturating_mul(F64_BYTES)
}

/// The plan of a run that keeps one integral tensor, and where the tensor
/// lives. `plan_for(w)` is everything else the run holds beside it when it
/// reads `w` rows at a time, `want(w)` the tensor; `later_bytes` is the least
/// that has to stay free of both for what the run allocates under its own
/// plan afterwards (a CI solve, the RDMs), which decides with them but is not
/// in the returned plan. The plan charges a tensor read in panels alike on
/// disk and recomputed ([`panelled_bytes`]): widths taken from what it leaves
/// (the Davidson subspace of the CI) are then the same on every tier. Where the
/// disk tier's charge does not fit, a recomputed tensor is charged what it
/// holds and the run goes on, recorded ([`choices`]).
/// `(rows, align, min)` and `explicit` are those of [`panel_rows`].
pub(crate) fn place(
    site: &'static str,
    shape: (usize, usize, usize),
    explicit: Option<usize>,
    (plan_for, later_bytes): (impl Fn(usize) -> MemoryPlan, usize),
    want: impl Fn(usize) -> StoreWant,
) -> Result<(MemoryPlan, Residency), FerricError> {
    let live = plan_for(shape.0).budget_bytes();
    let panel = panel_rows(site, shape, (explicit, live), |w| {
        plan_for(w)
            .peak_bytes()
            .saturating_add(panelled_bytes(&want(w)))
            .saturating_add(later_bytes)
    });
    let want = want(panel);
    let mut with_later = plan_for(panel);
    with_later.reserve(
        "the least the stages after these integrals need",
        later_bytes.div_ceil(F64_BYTES),
        Lifetime::Resident,
    );
    let r = decide_all(&mut with_later, std::slice::from_ref(&want))?[0];
    let mut plan = plan_for(panel);
    let alike = want
        .charged_elems(r.tier)
        .max(panelled_bytes(&want).div_ceil(F64_BYTES));
    plan.reserve(&want.label, alike, Lifetime::Resident);
    if plan.peak_bytes().saturating_add(later_bytes) > plan.budget_bytes() {
        // Only the tier the run got fits: charge what that one holds.
        plan.reserve(&want.label, want.charged_elems(r.tier), Lifetime::Resident);
        note_one_panel(site, panel, want.rows, explicit);
    }
    Ok((plan, r))
}

/// Records a recomputed tensor charged one panel, where the disk tier's two
/// do not fit. The panels, and so the bits, are those of the disk tier.
fn note_one_panel(site: &'static str, panel: usize, rows: usize, explicit: Option<usize>) {
    choices::record(
        site,
        format!("integrals in panels of {panel} of {rows} rows, one held at a time"),
        resolve_numeric_budget(explicit),
    );
}

/// Rows per panel, at most `rows` and a multiple of `align` below that, of a
/// run whose peak is `peak(w)` bytes at `w` rows per panel. All the rows when
/// the numeric budget of `explicit` holds the run that way, else the widest
/// panel it holds. `align` rows are one block of the products over the first
/// index, so panels of whole blocks move no bit; a budget below one block gives
/// a narrower panel, at least `min` rows, which does and is recorded as such.
/// `live_bytes` can only narrow it, where the run would otherwise be refused;
/// that is recorded only when it cuts a block ([`choices::record_short`]).
pub(crate) fn panel_rows(
    site: &'static str,
    (rows, align, min): (usize, usize, usize),
    (explicit, live_bytes): (Option<usize>, usize),
    peak: impl Fn(usize) -> usize,
) -> usize {
    let rows = rows.max(1);
    let align = align.clamp(1, rows);
    let at = |bytes: usize| match widest_fitting(rows, |w| peak(w) <= bytes) {
        w if w >= rows => rows,
        w if w < align => w.max(min).max(1),
        w => w / align * align,
    };
    let budget = resolve_numeric_budget(explicit);
    let (want, live) = (at(budget.bytes), at(live_bytes));
    let chosen = |w: usize| {
        if w >= rows {
            "integrals in one panel".to_string()
        } else {
            format!("integrals in panels of {w} of {rows} rows")
        }
    };
    let rows_read = want.min(live);
    if rows_read >= align {
        choices::record(site, chosen(rows_read), budget);
    } else if live < want {
        let gb = peak(want) as f64 / 1e9;
        let what = format!("the {gb:.3} GB of the run with panels of {want} rows");
        choices::record_short(site, chosen(live), budget, &what);
    } else {
        let why = format!(
            "the run needs {:.3} GB with one panel, {:.3} GB are there",
            peak(rows) as f64 / 1e9,
            budget.bytes as f64 / 1e9
        );
        choices::record_narrowed(site, chosen(want), budget, why);
    }
    rows_read
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The width is the whole tensor, or the widest aligned panel the set
    /// budget holds; free memory narrows it only when it holds less.
    #[test]
    fn the_width_follows_the_budget() {
        // 100 bytes beside a tensor of 40 rows of 10 bytes, two panels live
        // when it is cut.
        let peak = |w: usize| 100 + if w >= 40 { 400 } else { (20 * w).min(400) };
        let at =
            |set: usize, live: usize| panel_rows("test-rows", (40, 4, 4), (Some(set), live), peak);
        assert_eq!(at(500, 1 << 20), 40);
        // 499 - 100 bytes hold 19 rows twice: 16 with the alignment.
        assert_eq!(at(499, 1 << 20), 16);
        assert_eq!(at(499, 499), 16);
        // One aligned panel is the floor.
        assert_eq!(at(1, 1 << 20), 4);
        assert_eq!(at(500, 260), 8);
        assert_eq!(at(260, 500), 8);
    }

    /// Panels of whole blocks move no bit, so their record holds neither a
    /// change nor a narrowed choice, whoever set their height; a cut block is
    /// one or the other, and a change only in a pool that is not the budget.
    /// FAILS if every panelled run is recorded as changed.
    #[test]
    fn only_a_cut_block_is_recorded_as_a_departure() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices, pool};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let peak = |w: usize| 100 + if w >= 40 { 400 } else { 20 * w };
        let in_pool = |capacity: usize, set: usize, live: usize| {
            pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
            let w = panel_rows("test-rows", (40, 8, 1), (Some(set), live), peak);
            let c = choices::snapshot().remove(0);
            pool::clear_global();
            (w, c.narrowed.is_some(), c.changed.is_some())
        };
        let at = |set: usize, live: usize| in_pool(1 << 20, set, live);
        assert_eq!(at(500, 1 << 20), (40, false, false));
        assert_eq!(at(499, 1 << 20), (16, false, false));
        assert_eq!(at(500, 260), (8, false, false));
        assert_eq!(at(200, 1 << 20), (5, true, false));
        assert_eq!(at(500, 200), (5, false, true));
        assert_eq!(in_pool(500, 500, 200), (5, true, false));
    }

    #[test]
    fn a_cut_tensor_charges_two_panels() {
        assert_eq!(panelled_bytes(&StoreWant::new("t", 40, 5, 40)), 1600);
        assert_eq!(panelled_bytes(&StoreWant::new("t", 40, 5, 4)), 320);
    }
}
