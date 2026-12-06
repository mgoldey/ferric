//! Ordered parallel fold over the XC grid chunks, shared by the Gamma
//! ([`crate::dft::PeriodicXc`]) and k-point ([`crate::kdft`]) XC builds.
//!
//! Each chunk's result is computed independently (in parallel, at most
//! `window` chunks in flight) and handed to the fold in ASCENDING chunk
//! order, so the reduction order is fixed by the chunking alone and the sum
//! is bit-identical at any thread count. The chunk kernels run on rayon
//! workers, where `opt_in_blas_threads()` is 1: no serial-section BLAS raise
//! (and no OpenBLAS pool restart on its exit) happens per chunk.
//!
//! Memory: at most `window` results are held at once. The window is capped
//! by [`FOLD_WINDOW_BYTES`]; what a caller reserves for it is
//! [`fold_window_bound`], which does not read the thread count.

use rayon::prelude::*;

/// Most bytes of per-chunk results [`fold_in_order_with`] holds at once (it
/// never limits the window below one chunk).
pub(crate) const FOLD_WINDOW_BYTES: usize = 256 << 20;

/// Upper bound on what [`fold_in_order_with`] holds at once for results of
/// `one` bytes each over `nchunks` chunks, independent of the thread count:
/// the window cap (or one result if larger), but never more than every
/// chunk's.
pub(crate) fn fold_window_bound(one: usize, nchunks: usize) -> usize {
    one.saturating_mul(nchunks)
        .min(FOLD_WINDOW_BYTES.max(one))
}

/// Run `f` on every item of `items` (in parallel unless `serial`, at most
/// `min(threads, FOLD_WINDOW_BYTES / out_bytes)` items in flight) and hand
/// the results to `fold` in ascending item order. `init` builds one per-task
/// scratch state (rayon `map_init`; one state for the whole serial run).
/// Scratch must not influence the result's bits (buffers only).
pub(crate) fn fold_in_order_with<C, T, S>(
    items: &[C],
    serial: bool,
    out_bytes: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, &C) -> T + Sync,
    mut fold: impl FnMut(T),
) where
    C: Sync,
    T: Send,
{
    if serial {
        let mut s = init();
        for c in items {
            fold(f(&mut s, c));
        }
        return;
    }
    let by_bytes = (FOLD_WINDOW_BYTES / out_bytes.max(1)).max(1);
    let window = rayon::current_num_threads().clamp(1, by_bytes);
    for w in items.chunks(window) {
        let outs: Vec<T> = w.par_iter().map_init(&init, &f).collect();
        outs.into_iter().for_each(&mut fold);
    }
}

/// [`fold_in_order_with`] without per-task scratch (the k-point XC's form;
/// `kdft.rs` switches to it in WP-A's follow-up, until then only the tests
/// call it).
#[allow(dead_code)]
pub(crate) fn fold_in_order<C, T>(
    items: &[C],
    serial: bool,
    out_bytes: usize,
    f: impl Fn(&C) -> T + Sync,
    fold: impl FnMut(T),
) where
    C: Sync,
    T: Send,
{
    fold_in_order_with(items, serial, out_bytes, || (), |_, c| f(c), fold);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Floating sums whose value depends on the order: the fold must see
    /// ascending order whatever the thread count or window.
    #[test]
    fn fold_order_is_ascending_at_any_thread_count() {
        let items: Vec<f64> = (0..1000).map(|i| 1.0 / (1.0 + i as f64).powi(3) * 1e16).collect();
        let reference = {
            let mut acc = Vec::new();
            fold_in_order(&items, true, 8, |x| *x, |x| acc.push(x));
            acc
        };
        for threads in [1, 2, 5] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            for out_bytes in [8, FOLD_WINDOW_BYTES / 3, FOLD_WINDOW_BYTES * 2] {
                let mut acc = Vec::new();
                pool.install(|| fold_in_order(&items, false, out_bytes, |x| *x, |x| acc.push(x)));
                assert_eq!(acc, reference, "threads {threads}, out_bytes {out_bytes}");
            }
        }
    }

    #[test]
    fn window_bound_never_exceeds_every_chunk_nor_the_cap() {
        assert_eq!(fold_window_bound(10, 3), 30);
        assert_eq!(fold_window_bound(FOLD_WINDOW_BYTES, 4), FOLD_WINDOW_BYTES);
        assert_eq!(fold_window_bound(2 * FOLD_WINDOW_BYTES, 4), 2 * FOLD_WINDOW_BYTES);
    }
}
