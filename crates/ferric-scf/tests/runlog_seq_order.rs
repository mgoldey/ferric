//! `seq` is the line order of the run log, even when several threads emit at
//! once.
//!
//! Readers (`scripts/mpi-cli-check.sh`, the run-log tooling) rely on record `n`
//! being line `n`: `seq` exists so a reader can detect a gap. The counter used
//! to be drawn BEFORE the file lock, so two threads could take `n` and `n + 1`
//! and then write them in the other order; an `-np 3` CI run log read
//! `0, 1, 2, 4, 3, ...`. Mutation: move `sink.seq.fetch_add` back above
//! `sink.file.lock()` in `RunLog::emit` and this test fails (lines out of order
//! within a few thousand concurrent records).
//!
//! One test in its own binary: the sink is a process-global `OnceLock`, so this
//! process owns exactly one log.

use std::sync::{Arc, Barrier};

#[test]
fn seq_is_the_line_order_under_concurrent_emitters() {
    let dir = std::env::temp_dir().join(format!("ferric-runlog-seq-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("seq.ferric.jsonl");
    assert!(ferric_scf::runlog::init(&path), "could not open {path:?}");
    let log = ferric_scf::runlog::log().expect("run log installed");

    const THREADS: usize = 8;
    const PER_THREAD: usize = 2000;
    let start = Arc::new(Barrier::new(THREADS));
    let handles: Vec<_> = (0..THREADS)
        .map(|t| {
            let start = Arc::clone(&start);
            std::thread::spawn(move || {
                start.wait();
                for i in 0..PER_THREAD {
                    log.note("seq_probe", serde_json::json!({ "thread": t, "i": i }));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    let text = std::fs::read_to_string(&path).unwrap();
    let seqs: Vec<u64> = text
        .lines()
        .map(|l| {
            serde_json::from_str::<serde_json::Value>(l).unwrap()["seq"]
                .as_u64()
                .expect("every record carries seq")
        })
        .collect();
    assert_eq!(seqs.len(), THREADS * PER_THREAD, "a record is missing");
    let first_bad = seqs.iter().enumerate().find(|&(i, &s)| s != i as u64);
    assert!(
        first_bad.is_none(),
        "seq is not the line order: line {} has seq {}",
        first_bad.unwrap().0,
        first_bad.unwrap().1
    );
    let _ = std::fs::remove_dir_all(&dir);
}
