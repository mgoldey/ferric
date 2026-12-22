//! The numerical choices of a run: which route, storage precision, subspace
//! or width each site took from its [`numeric_budget`](super::numeric_budget),
//! and which of them live memory forced it to change.
//!
//! A choice made from the numeric budget repeats on any machine; one that live
//! memory changed does not, so it is printed and recorded. The record lives in
//! the process pool ([`MemoryPool`](super::pool::MemoryPool)), one per run, and the
//! certificate carries it
//! ([`Certificate::with_run_choices`](crate::certificate::Certificate::with_run_choices)).
//! With no pool installed nothing is kept (a changed choice is still printed).
//! Calls that share one pool share one record.

use super::{pool, BudgetResolution};

/// One site's choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// What was decided, e.g. `"eri-auto"`.
    pub site: &'static str,
    /// What it took.
    pub chosen: String,
    /// The budget it was decided from.
    pub budget: BudgetResolution,
    /// Why live memory did not allow what the budget chose; `None` when it did.
    pub changed: Option<String>,
}

impl Choice {
    /// The certificate text: the choice, the budget and its source, and the
    /// change when there was one.
    #[must_use]
    pub fn describe(&self) -> String {
        let budget = format!(
            "{}; numeric budget {:.2} GiB [{}]",
            self.chosen,
            self.budget.bytes as f64 / super::GIB_F,
            self.budget.source.label()
        );
        match &self.changed {
            None => budget,
            Some(why) => format!("{budget}; CHANGED BY LIVE MEMORY: {why}"),
        }
    }
}

/// Record that `site` took `chosen`, decided from `budget`.
pub fn record(site: &'static str, chosen: impl Into<String>, budget: BudgetResolution) {
    keep(Choice {
        site,
        chosen: chosen.into(),
        budget,
        changed: None,
    });
}

/// Record and print that live memory did not allow what `budget` chose at
/// `site`, so it took `chosen` instead, because of `why`. The numbers of this
/// run then depend on the memory that was free. Printed once per process for
/// each `(site, chosen)`.
pub fn record_changed(
    site: &'static str,
    chosen: impl Into<String>,
    budget: BudgetResolution,
    why: impl Into<String>,
) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(&'static str, String)>>> =
        std::sync::Mutex::new(None);
    let choice = Choice {
        site,
        chosen: chosen.into(),
        budget,
        changed: Some(why.into()),
    };
    let first = SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert((site, choice.chosen.clone()));
    if first {
        eprintln!(
            "ferric WARNING [{site}]: {}. The last digits of this run may differ from one with \
             more free memory; set [memory] budget_gb / FERRIC_MEM_BUDGET_GB to a figure this \
             machine holds to make the choice repeatable",
            choice.describe()
        );
    }
    keep(choice);
}

/// Keep `c` as its site's choice. A site decided again (the next geometry
/// step) replaces its entry, except that a change by live memory stays.
fn keep(c: Choice) {
    if let Some(p) = pool::global() {
        p.with_choices(|all| match all.iter_mut().find(|x| x.site == c.site) {
            Some(old) if old.changed.is_some() && c.changed.is_none() => {}
            Some(old) => *old = c,
            None => all.push(c),
        });
    }
}

/// The choices recorded in the process pool so far, in the order first made;
/// empty when no pool is installed.
#[must_use]
pub fn snapshot() -> Vec<Choice> {
    pool::global().map_or_else(Vec::new, |p| p.with_choices(|all| all.clone()))
}
