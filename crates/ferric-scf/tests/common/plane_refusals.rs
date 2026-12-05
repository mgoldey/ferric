//! Which memory plane a pool refuses, as a function of its capacity.
//!
//! A computation that charges planes `P1, P2, …, Pk` in that order (each held
//! until it returns) is refused by `P1` below `|P1|`, by `P2` from `|P1|` up to
//! `|P1| + |P2|`, and so on, and admitted from `Σ|Pi|` up. Walking the
//! capacity upward and recording the refusing label at every boundary gives
//! the list of planes the computation charges, in order, without pinning a
//! byte count: a charge that is deleted (or charges zero bytes) never refuses
//! and drops out of the list, which is what makes the deletion visible.
//!
//! Include with `#[path = "common/plane_refusals.rs"] mod plane_refusals;`
//! and hold a `ferric_testkit::pool::CleanSlot` around the calls.

#![allow(dead_code)]

use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::FerricError;

/// `None` when a pool of `capacity` bytes admits `run`, else the label the
/// refusal names. Any error other than a pool refusal fails the test.
pub fn outcome(capacity: usize, run: &dyn Fn() -> Result<(), FerricError>) -> Option<String> {
    install_global(MemoryPool::with_capacity_bytes(capacity));
    let r = run();
    clear_global();
    match r {
        Ok(()) => None,
        Err(FerricError::MemoryExhausted(msg)) => {
            // `memory pool exhausted: "<label>" needs …`
            let label = msg
                .split('"')
                .nth(1)
                .unwrap_or_else(|| panic!("refusal without a quoted plane label: {msg}"));
            Some(label.to_string())
        }
        Err(e) => panic!("expected admission or a pool refusal at {capacity} B, got: {e}"),
    }
}

/// The refusing labels met as the capacity grows from 0 to `admit`, ending in
/// `None` (admitted), and the smallest admitting capacity. `admit` must
/// admit `run` (pass the peak of an ample-pool run).
pub fn refusal_sequence(
    admit: usize,
    run: &dyn Fn() -> Result<(), FerricError>,
) -> (Vec<Option<String>>, usize) {
    assert!(
        outcome(admit, run).is_none(),
        "a pool of the ample-run peak ({admit} B) must admit the computation"
    );
    let mut seq = vec![outcome(0, run)];
    let mut lo = 0usize;
    while let Some(cur) = seq.last().cloned().flatten() {
        // outcome(lo) refuses with `cur`, outcome(admit) admits: bisect for
        // the first capacity whose outcome differs.
        let (mut a, mut b) = (lo, admit);
        while b - a > 1 {
            let m = a + (b - a) / 2;
            if outcome(m, run).as_deref() == Some(cur.as_str()) {
                a = m;
            } else {
                b = m;
            }
        }
        lo = b;
        seq.push(outcome(b, run));
        assert!(
            seq.len() <= 64,
            "refusal sequence does not terminate: {seq:?}"
        );
    }
    (seq, lo)
}

/// The expected sequence for planes `"{prefix} {part}"`, then admission.
pub fn expected(prefix: &str, parts: &[&str]) -> Vec<Option<String>> {
    parts
        .iter()
        .map(|p| Some(format!("{prefix} {p}")))
        .chain(std::iter::once(None))
        .collect()
}
