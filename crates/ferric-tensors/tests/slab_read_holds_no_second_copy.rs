//! The heap of a [`SlabFile`] row read. One test: the allocator counts every
//! thread of the binary.

use ferric_tensors::store::slab_file::{SlabFile, DIRECT_ALIGN, DIRECT_READ_CHUNK};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static HIGH: AtomicUsize = AtomicUsize::new(0);

// SAFETY: both methods forward to `System` unchanged and only update atomics;
// the default `realloc` and `alloc_zeroed` go through them.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        unsafe {
            let now = LIVE.fetch_add(l.size(), SeqCst) + l.size();
            HIGH.fetch_max(now, SeqCst);
            System.alloc(l)
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe {
            LIVE.fetch_sub(l.size(), SeqCst);
            System.dealloc(p, l);
        }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// Reading every row of a 24 MB file into the caller's buffer allocates one
/// piece, whatever the filesystem allows, and gives the rows back exactly, also
/// from an unaligned row on. Catches: a direct read that lands in a second
/// buffer as large as the rows, which the one-panel charge does not hold.
#[test]
fn a_row_read_holds_no_second_copy_of_the_rows() {
    let (rows, len) = (301, 9973);
    let data: Vec<f64> = (0..rows * len).map(|k| (k as f64).sin()).collect();
    let mut f = SlabFile::create(rows, len, "test slab").unwrap();
    f.write_rows(0, &data).unwrap();
    f.finish_writes().unwrap();
    let mut out = vec![0.0; data.len()];
    for r0 in [0, 1, 150] {
        let part = &mut out[r0 * len..];
        part.fill(0.0);
        let base = LIVE.load(SeqCst);
        HIGH.store(base, SeqCst);
        f.read_rows(r0, part).unwrap();
        let held = HIGH.load(SeqCst) - base;
        assert!(part == &data[r0 * len..], "rows from {r0}");
        eprintln!(
            "from row {r0}: {held} B beside {} B of rows",
            part.len() * 8
        );
        assert!(
            held <= DIRECT_READ_CHUNK + 4 * DIRECT_ALIGN,
            "{held} B beside the rows"
        );
    }
}
