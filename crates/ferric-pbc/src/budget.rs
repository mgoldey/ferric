//! Memory gating for the ferric-pbc builders (Stage 1 step 10,
//! `wiki/archive/ferric-pbc-residue-2026-10-25/reference/pbc/stage1-design.md` §5).
//!
//! The budget is ferric's unified one: [`ferric_core::memory::resolve_budget_bytes`]
//! (explicit config value > `FERRIC_MEM_BUDGET_GB` > legacy env vars > 0.8 ×
//! available RAM > 2 GiB). Every large buffer is RESERVED on a `Ledger`
//! before it is allocated; the reservation fails with
//! [`ferric_core::memory::check_alloc`]'s error, whose label names the
//! quantity and carries the exact byte counts (the GB figures in
//! `check_alloc`'s own text round tiny test budgets to 0.00).
//!
//! The ledger composes: each reservation is checked against what is LEFT of
//! the budget after the earlier, still-live reservations — not against the
//! whole budget (the "gates do not compose" defect of
//! `ferric_core::memory::plan`'s module doc). It does not read RSS, so a gate
//! decision is a pure function of the shapes and the budget (deterministic
//! in tests).

use ferric_core::memory::{check_alloc, resolve_budget_bytes};
use ferric_core::FerricError;

/// Resolve a ferric-pbc budget: `explicit` (a config field) or ferric's
/// unified default chain ([`resolve_budget_bytes`]).
pub fn resolve(explicit: Option<usize>) -> usize {
    resolve_budget_bytes(explicit)
}

/// The memory budget left for a Gamma-point force or stress after the SCF's
/// J/K object stays resident (a [`crate::DenseAftEri`] or [`crate::RsGdf`],
/// `resident_bytes`): the resolved `explicit` budget minus `resident_bytes`,
/// floored at 1 byte (0 would mean "unset"; a derivative that then needs memory
/// fails its ledger with a typed error). The Gamma twin of
/// `KRetained::derivative_budget`; the derivative entries open their own
/// ledger, so pass this as their `budget_bytes`.
pub fn derivative_budget(explicit: Option<usize>, resident_bytes: usize) -> usize {
    resolve(explicit).saturating_sub(resident_bytes).max(1)
}

/// The warning of a periodic run given storage `settings` (`key = value`, from
/// `ferric_tensors::store::named_settings`): the periodic drivers keep their
/// tensors in memory and refuse what does not fit, so the settings do nothing.
/// `None` when there are none. The CLI and Python both print this text.
pub fn storage_ignored_warning(settings: &[String]) -> Option<String> {
    (!settings.is_empty()).then(|| {
        format!(
            "[memory] {} has no effect on a periodic run: its tensors stay in memory, and one \
             that does not fit its budget is refused, not written to disk or recomputed",
            settings.join(" and ")
        )
    })
}

#[cfg(test)]
mod derivative_budget_tests {
    use super::{derivative_budget, storage_ignored_warning};

    #[test]
    fn the_storage_warning_names_what_was_set_and_is_silent_otherwise() {
        assert_eq!(storage_ignored_warning(&[]), None);
        let set = [
            "storage = \"disk\"".to_string(),
            "scratch_dir = \"/x\"".into(),
        ];
        let w = storage_ignored_warning(&set).unwrap();
        assert!(set.iter().all(|s| w.contains(s)), "{w}");
        assert!(w.contains("no effect on a periodic run"), "{w}");
    }

    #[test]
    fn subtracts_the_resident_bytes_and_floors_at_one() {
        assert_eq!(derivative_budget(Some(1000), 300), 700);
        assert_eq!(derivative_budget(Some(1000), 1000), 1);
        assert_eq!(derivative_budget(Some(1000), 5000), 1);
    }
}

/// `count × size` as bytes, saturating (a saturated value always fails a
/// gate instead of wrapping to a small number).
pub(crate) fn bytes_of(count: u64, size: usize) -> usize {
    usize::try_from(count)
        .unwrap_or(usize::MAX)
        .saturating_mul(size)
}

/// Running account of the live reservations against one budget.
#[derive(Debug, Clone)]
pub(crate) struct Ledger {
    budget: usize,
    resident: usize,
}

impl Ledger {
    /// Ledger with `budget` bytes available and nothing reserved.
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            resident: 0,
        }
    }

    /// Total budget in bytes (fixed at construction).
    pub(crate) fn budget(&self) -> usize {
        self.budget
    }

    /// Bytes reserved so far.
    pub(crate) fn resident(&self) -> usize {
        self.resident
    }

    /// Bytes still available.
    pub(crate) fn remaining(&self) -> usize {
        self.budget.saturating_sub(self.resident)
    }

    /// Bytes of one pair-FT chunk of a sum over G vectors:
    /// [`G_CHUNK_BYTES`](crate::hcore::G_CHUNK_BYTES) whatever the budget, so
    /// the sum is cut the same way at every budget that has them left. Fewer
    /// left narrow the chunk, which regroups the sum, and the run says so
    /// ([`ferric_core::memory::choices`]).
    pub(crate) fn g_chunk_budget(&self) -> usize {
        use ferric_core::memory::choices;
        const SITE: &str = "pbc-g-chunk";
        let (full, left) = (crate::hcore::G_CHUNK_BYTES, self.remaining());
        if left >= full {
            return full;
        }
        let budget = ferric_core::memory::resolve_numeric_budget(None);
        let chosen = format!("G-vector sums in chunks of {left} bytes");
        let why = format!("{full} bytes a chunk are not left");
        if budget.explicit_bytes().is_some() {
            choices::record_narrowed(SITE, chosen, budget, why);
        } else {
            choices::record_changed(SITE, chosen, budget, why);
        }
        left
    }

    /// Check `bytes` of `quantity` against the remaining budget WITHOUT
    /// reserving it (for per-chunk buffers that are freed each iteration).
    pub(crate) fn check(&self, quantity: &str, bytes: usize) -> Result<(), FerricError> {
        let left = self.remaining();
        check_alloc(
            &format!(
                "ferric-pbc {quantity} ({bytes} bytes; {left} of the {} byte budget left)",
                self.budget
            ),
            bytes,
            left,
        )
    }

    /// [`Ledger::check`], then count `bytes` as resident.
    pub(crate) fn reserve(&mut self, quantity: &str, bytes: usize) -> Result<(), FerricError> {
        self.check(quantity, bytes)?;
        self.resident = self.resident.saturating_add(bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The G chunk is the constant at two budgets that hold it beside what is
    /// resident, and what is left (never more) below that.
    #[test]
    fn the_g_chunk_is_fixed_until_too_little_is_left() {
        let full = crate::hcore::G_CHUNK_BYTES;
        for budget in [full + 1000, 100 * full] {
            let mut l = Ledger::new(budget);
            l.reserve("resident", 1000).unwrap();
            assert_eq!(l.g_chunk_budget(), full);
        }
        let mut l = Ledger::new(full);
        l.reserve("resident", 1000).unwrap();
        assert_eq!(l.g_chunk_budget(), full - 1000);
    }

    #[test]
    fn ledger_composes_and_names_the_numbers() {
        let mut l = Ledger::new(1000);
        l.reserve("first", 600).unwrap();
        // 600 + 500 > 1000 although 500 alone fits the whole budget.
        let msg = l.reserve("second buffer", 500).unwrap_err().to_string();
        assert!(
            msg.contains("second buffer (500 bytes; 400 of the 1000 byte budget left)"),
            "{msg}"
        );
        assert_eq!(l.resident(), 600);
        l.reserve("third", 400).unwrap();
        assert_eq!(l.remaining(), 0);
        assert_eq!(bytes_of(u64::MAX, 24), usize::MAX);
    }
}
