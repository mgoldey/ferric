//! The thread that may issue collectives.

use super::Comm;
use ferric_core::FerricError;
use std::cell::Cell;
use std::marker::PhantomData;

thread_local! {
    /// Whether this thread holds a [`Driver`].
    static DRIVING: Cell<bool> = const { Cell::new(false) };
}

/// The right to issue collectives on a [`Comm`], held by one thread.
///
/// Ranks match collectives by the order they are issued, so a collective
/// issued from parallel tasks pairs with the wrong one on another rank, or
/// waits for ever. Two things prevent that:
///
/// * a `Driver` is neither `Send` nor `Sync`, so a rayon closure that uses one
///   does not compile;
/// * a new one cannot be taken inside a rayon worker ([`Driver::enter`]), nor
///   on a thread that already holds one, which may be running a stolen task.
///
/// ```compile_fail,E0277
/// use ferric_core::parallel::ParallelContext;
/// use ferric_tensors::dist::Driver;
/// use rayon::prelude::*;
/// let ctx = ParallelContext::for_rank(0, 1);
/// let driver = Driver::enter(&ctx).unwrap();
/// (0..4).into_par_iter().for_each(|_| {
///     let _ = driver.agree(Ok(()), "inside a worker");
/// });
/// ```
pub struct Driver<'c> {
    comm: &'c dyn Comm,
    /// Payload bytes sent to other ranks so far.
    sent: Cell<u64>,
    /// Neither `Send` nor `Sync`, whatever the fields are.
    _one_thread: PhantomData<*const ()>,
}

impl<'c> Driver<'c> {
    /// Drive `comm` from this thread. An error inside a rayon worker and on a
    /// thread that already drives one.
    pub fn enter(comm: &'c dyn Comm) -> Result<Self, FerricError> {
        if rayon::current_thread_index().is_some() {
            return Err(FerricError::General(
                "rank collectives cannot be issued from a rayon worker: the ranks would \
                 issue them in different orders"
                    .into(),
            ));
        }
        Self::enter_installed(comm)
    }

    /// [`Self::enter`] for the serial body of a `ThreadPool::install`, which
    /// runs on a worker of that pool although nothing runs beside it. rayon
    /// cannot tell the two apart, so the caller vouches for it: never call
    /// this from a parallel iterator, `join` or `spawn`.
    pub fn enter_installed(comm: &'c dyn Comm) -> Result<Self, FerricError> {
        if DRIVING.replace(true) {
            return Err(FerricError::General(
                "this thread already drives rank collectives: a parallel task or a nested \
                 call tried to drive them too"
                    .into(),
            ));
        }
        Ok(Self {
            comm,
            sent: Cell::new(0),
            _one_thread: PhantomData,
        })
    }

    /// This rank.
    pub fn rank(&self) -> usize {
        self.comm.rank()
    }

    /// Number of ranks.
    pub fn size(&self) -> usize {
        self.comm.size()
    }

    /// Payload bytes this driver sent to other ranks in exchanges and shifts.
    /// Sums, votes and the exchange of message sizes are not counted.
    pub fn bytes_sent(&self) -> u64 {
        self.sent.get()
    }

    fn count(&self, elems: usize) {
        self.sent.set(self.sent.get() + 8 * elems as u64);
    }

    /// [`Comm::exchange`].
    pub fn exchange(
        &self,
        send: &[f64],
        counts: &[usize],
    ) -> Result<(Vec<f64>, Vec<usize>), FerricError> {
        let got = self.comm.exchange(send, counts)?;
        self.count(send.len() - counts[self.rank()]);
        Ok(got)
    }

    /// [`Comm::shift`].
    pub fn shift(&self, send: &[f64], to: Option<usize>) -> Result<Vec<f64>, FerricError> {
        let got = self.comm.shift(send, to)?;
        if to.is_some_and(|r| r != self.rank()) {
            self.count(send.len());
        }
        Ok(got)
    }

    /// [`Comm::settled_sum`]. See the [module](super) notes for what it
    /// guarantees about the last digits.
    pub fn settled_sum(
        &self,
        local: Result<(), FerricError>,
        data: &mut [f64],
        what: &str,
    ) -> Result<(), FerricError> {
        self.comm.settled_sum(local, data, what)
    }

    /// Every rank's `value`, in rank order, or an error on every rank when
    /// `value` is one on any. Collective.
    pub fn all_values(
        &self,
        value: Result<f64, FerricError>,
        what: &str,
    ) -> Result<Vec<f64>, FerricError> {
        let mut all = vec![0.0; self.size()];
        let local = value.map(|v| all[self.rank()] = v);
        self.settled_sum(local, &mut all, what)?;
        Ok(all)
    }

    /// Overwrite `data` with rank 0's values, bit for bit (but `-0.0` arrives
    /// as `+0.0`), or an error on every rank when `local` is one on any. The
    /// length is the same on every rank. Collective.
    pub fn from_root(
        &self,
        local: Result<(), FerricError>,
        data: &mut [f64],
        what: &str,
    ) -> Result<(), FerricError> {
        if self.rank() != 0 {
            data.fill(0.0);
        }
        self.settled_sum(local, data, what)
    }

    /// [`Comm::agree`].
    pub fn agree(&self, local: Result<(), FerricError>, what: &str) -> Result<(), FerricError> {
        self.comm.agree(local, what)
    }
}

impl Drop for Driver<'_> {
    fn drop(&mut self) {
        DRIVING.set(false);
    }
}
