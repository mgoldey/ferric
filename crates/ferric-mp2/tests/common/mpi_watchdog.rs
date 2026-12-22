//! A hang guard for MPI tests whose ranks may wait in a collective a failed
//! peer never joins.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Ends the process (exit 124, so `mpirun` fails) unless [`Watchdog::disarm`]
/// is called within `secs`: a rank blocked in a collective its failed peer
/// never joins hangs forever, and a hang must fail the test instead. Disarm
/// only after the test's last collective (its result vote), so a rank whose
/// peers stopped early cannot wait there unguarded.
pub struct Watchdog(Arc<AtomicBool>);

impl Watchdog {
    pub fn arm(secs: u64, what: &'static str) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let flag = done.clone();
        std::thread::spawn(move || {
            for _ in 0..secs {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if flag.load(Ordering::SeqCst) {
                    return;
                }
            }
            eprintln!("TIMEOUT after {secs} s: {what} (a rank is stuck in a collective)");
            std::process::exit(124);
        });
        Self(done)
    }

    pub fn disarm(self) {
        self.0.store(true, Ordering::SeqCst);
    }
}
