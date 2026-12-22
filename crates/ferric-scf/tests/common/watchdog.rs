//! A hang guard for the MPI tests, shared by the test binaries that include
//! it (`#[path = "common/watchdog.rs"] mod watchdog;`).

/// Aborts the process if not dropped within `limit`: a rank stuck in a
/// collective its peers skipped never returns, and a hung job is the failure
/// this guards against, so it must fail the run rather than stall it.
pub struct Watchdog(Option<std::sync::mpsc::Sender<()>>);

impl Watchdog {
    pub fn start(limit: std::time::Duration) -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        std::thread::spawn(move || {
            if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(limit) {
                eprintln!("[fault] watchdog: no result after {limit:?}, a rank is hung; aborting");
                std::process::abort();
            }
        });
        Self(Some(tx))
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        self.0.take();
    }
}
