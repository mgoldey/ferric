//! The numerical choices of a run: which route, storage precision, subspace
//! or width each site took from its `numeric_budget`,
//! and which of them live memory forced it to change.
//!
//! A choice made from the numeric budget repeats on any machine; one that live
//! memory changed does not, so it is printed and recorded. The record lives in
//! the process pool ([`MemoryPool`](crate::memory::pool::MemoryPool)), one per run, and the
//! certificate carries it
//! ([`Certificate::with_run_choices`](crate::certificate::Certificate::with_run_choices)).
//! With no pool installed nothing is kept (a changed choice is still printed).
//! Calls that share one pool share one record.

use std::borrow::Cow;

use super::{pool, BudgetResolution, BudgetSource};

/// One site's choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Choice {
    /// What was decided, e.g. `"eri-auto"`.
    pub site: Cow<'static, str>,
    /// What it took.
    pub chosen: String,
    /// The budget it was decided from.
    pub budget: BudgetResolution,
    /// Why that budget is too small for what an ample one chooses.
    pub narrowed: Option<String>,
    /// Why a last resort ran below its normal size, where the budget and the
    /// free memory decide it together ([`record_fitted`]).
    pub fitted: Option<String>,
    /// Why live memory did not allow what the budget chose; `None` when it did.
    pub changed: Option<String>,
}

impl Choice {
    /// The certificate text: the choice, the budget and its source, and the
    /// change when there was one.
    #[must_use]
    pub fn describe(&self) -> String {
        let narrowed = self
            .narrowed
            .as_ref()
            .or(self.fitted.as_ref())
            .map_or_else(String::new, |why| format!(" ({why})"));
        let budget = format!(
            "{}{narrowed}; numeric budget {:.2} GiB [{}]",
            self.chosen,
            self.budget.bytes as f64 / super::GIB_F,
            self.budget.source.label()
        );
        match &self.changed {
            None => budget,
            Some(why) => format!("{budget}; CHANGED BY LIVE MEMORY: {why}"),
        }
    }

    /// How far this choice is from an ample budget's: a later, better one at
    /// the same site does not replace it in the record.
    fn departure(&self) -> u8 {
        match self {
            c if c.changed.is_some() || c.fitted.is_some() => 2,
            c if c.narrowed.is_some() => 1,
            _ => 0,
        }
    }
}

/// Record that `site` took `chosen`, decided from `budget`.
pub fn record(site: &'static str, chosen: impl Into<String>, budget: BudgetResolution) {
    keep(Choice {
        site: site.into(),
        chosen: chosen.into(),
        budget,
        narrowed: None,
        fitted: None,
        changed: None,
    });
}

/// Record and print that `budget` itself is too small for the choice `site`
/// makes at an ample one, so it took `chosen`, because of `why`. The choice
/// still repeats at the same budget. Printed once per process for each
/// `(site, chosen)`.
pub fn record_narrowed(
    site: &'static str,
    chosen: impl Into<String>,
    budget: BudgetResolution,
    why: impl Into<String>,
) {
    let choice = Choice {
        site: site.into(),
        chosen: chosen.into(),
        budget,
        narrowed: Some(why.into()),
        fitted: None,
        changed: None,
    };
    say_once(
        &choice,
        "Runs at a larger budget may differ in the last digits",
    );
    keep(choice);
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
    let choice = Choice {
        site: site.into(),
        chosen: chosen.into(),
        budget,
        narrowed: None,
        fitted: None,
        changed: Some(why.into()),
    };
    let effect = if budget.source == BudgetSource::Device {
        "The last digits of this run may differ from one with more free GPU memory; set [gpu] \
         memory_gb / FERRIC_GPU_MEM_GB to a figure the card has free to make the choice repeatable"
    } else {
        "The last digits of this run may differ from one with more free memory; set [memory] \
         budget_gb / FERRIC_MEM_BUDGET_GB to a figure this machine holds to make the choice \
         repeatable"
    };
    say_once(&choice, effect);
    keep(choice);
}

/// Record and print that `site` took `chosen` because `what`, which `budget`
/// itself holds, did not fit in the process pool. A pool of the budget itself,
/// or of the set budget `budget` is the rest of, is short only of what the run
/// holds beside `what`, which repeats at the same budget: [`record_narrowed`].
/// Any other pool (a smaller one is the free memory of a run whose budget is not
/// set, a larger one serves other calls too) or none is short by live memory:
/// [`record_changed`]. Disk that is short is neither: [`record_fitted`].
pub fn record_short(
    site: &'static str,
    chosen: impl Into<String>,
    budget: BudgetResolution,
    what: &str,
) {
    let set = super::resolve_numeric_budget(None).explicit_bytes();
    let repeats = pool::global().is_some_and(|p| {
        let capacity = p.capacity_bytes();
        capacity == budget.bytes || (set == Some(capacity) && budget.bytes < capacity)
    });
    if repeats {
        let why = format!("{what} do not fit beside what the run already holds");
        record_narrowed(site, chosen, budget, why);
    } else {
        let why = format!("{what} do not fit in the free memory");
        record_changed(site, chosen, budget, why);
    }
}

/// Record and print that `site` took the last resort `chosen` because its
/// normal size did not fit in what `budget` and the other holders of memory
/// left, with the figures in `why`. It blames neither: a run with more memory
/// can differ in the last digits. Printed once per process for each `(site,
/// chosen)`.
pub fn record_fitted(
    site: &'static str,
    chosen: impl Into<String>,
    budget: BudgetResolution,
    why: impl Into<String>,
) {
    let choice = Choice {
        site: site.into(),
        chosen: chosen.into(),
        budget,
        narrowed: None,
        fitted: Some(why.into()),
        changed: None,
    };
    say_once(&choice, MORE_MEMORY);
    keep(choice);
}

/// The site of [`go_on_over_budget`] in the record of choices.
pub const OVER_BUDGET_SITE: &str = "memory-budget";

/// Print and record that `label` goes on although it needs `need` bytes and the
/// memory budget is `budget` bytes. For a run nothing smaller can replace: it
/// completed before its memory was counted, and is not refused because it now
/// is.
///
/// Printed the first time in a pool (without a pool, every time), by one process
/// a node ([`crate::parallel::speaks_for_node`]); the record, and so the
/// certificate, keeps the largest need.
pub fn go_on_over_budget(label: &str, need: usize, budget: usize) {
    match pool::global() {
        Some(p) => over_budget(Some(&p), label, need, budget),
        None => over_budget(None, label, need, budget),
    }
}

/// [`go_on_over_budget`] for `need` outstanding bytes of `pool`.
pub(super) fn pool_went_over(pool: &pool::MemoryPool, need: usize) {
    over_budget(Some(pool), "this run", need, pool.capacity_bytes());
}

fn over_budget(pool: Option<&pool::MemoryPool>, label: &str, need: usize, budget: usize) {
    let first = match pool.map(|p| p.note_over(need)) {
        Some(None) => return,
        Some(Some(before)) => before == 0,
        None => true,
    };
    let gb = |b: usize| b as f64 / 1e9;
    let why = format!(
        "{label} needs {:.3} GB and the memory budget is {:.3} GB",
        gb(need),
        gb(budget)
    );
    if first && crate::parallel::speaks_for_node() {
        eprintln!(
            "ferric WARNING [{OVER_BUDGET_SITE}]: {why}. The run goes on over the budget; raise \
             [memory] budget_gb / FERRIC_MEM_BUDGET_GB if the machine has the memory"
        );
    }
    let Some(pool) = pool else { return };
    let choice = Choice {
        site: OVER_BUDGET_SITE.into(),
        chosen: "went on over the budget".into(),
        budget: super::resolve_numeric_budget(None),
        narrowed: None,
        fitted: Some(why),
        changed: None,
    };
    keep_in(pool, choice);
}

/// What a [`record_fitted`] choice means for the numbers.
pub const MORE_MEMORY: &str = "A run with more memory can differ in the last digits";

/// Print `c` and what it means, once per process for each site and choice.
fn say_once(c: &Choice, effect: &str) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<(Cow<'static, str>, String)>>> =
        std::sync::Mutex::new(None);
    let first = SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Default::default)
        .insert((c.site.clone(), c.chosen.clone()));
    if first {
        eprintln!("ferric WARNING [{}]: {}. {effect}", c.site, c.describe());
    }
}

/// Keep `c` as its site's choice. A site decided again (the next geometry
/// step, a product on fewer vectors) replaces its entry, except that a
/// narrowed or changed choice stays.
fn keep(c: Choice) {
    if let Some(p) = pool::global() {
        keep_in(&p, c);
    }
}

/// [`keep`] in the record of `p`.
fn keep_in(p: &pool::MemoryPool, c: Choice) {
    p.with_choices(|all| match all.iter_mut().find(|x| x.site == c.site) {
        Some(old) if old.departure() > c.departure() => {}
        Some(old) => *old = c,
        None => all.push(c),
    });
}

/// Run `f`, a stage that only starts the calculation the record describes (the
/// fitted pre-stage of an exact SCF), and keep the choices it records under
/// `"<stage> <site>"`: what it chose can still move the last digits, but it is
/// not how the calculation itself was done.
pub fn in_stage<R>(stage: &str, f: impl FnOnce() -> R) -> R {
    let Some(pool) = pool::global() else {
        return f();
    };
    let before = pool.with_choices(std::mem::take);
    let out = f();
    for mut c in pool.with_choices(|all| std::mem::replace(all, before)) {
        c.site = format!("{stage} {}", c.site).into();
        keep(c);
    }
    out
}

/// Record the choices of an earlier run whose result this one uses (an SCF
/// reference read from a file), so this run's certificate names them as the
/// run that made them did. Nothing is printed: a choice live memory changed
/// is a certificate warning.
pub fn restore(choices: Vec<Choice>) {
    choices.into_iter().for_each(keep);
}

/// The choices recorded in the process pool so far, in the order first made;
/// empty when no pool is installed.
#[must_use]
pub fn snapshot() -> Vec<Choice> {
    pool::global().map_or_else(Vec::new, |p| p.with_choices(|all| all.clone()))
}
