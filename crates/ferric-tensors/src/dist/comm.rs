//! The collectives the distributed store needs, and their MPI implementation.

use ferric_core::parallel::ParallelContext;
use ferric_core::rank_agree;
use ferric_core::FerricError;

/// The collectives of a group of ranks. Every rank calls the same ones in the
/// same order, from one thread: go through a [`Driver`](super::Driver), which
/// enforces the thread.
pub trait Comm {
    /// This rank.
    fn rank(&self) -> usize;

    /// Number of ranks, at least 1.
    fn size(&self) -> usize;

    /// Ragged all-to-all. `send` holds the messages to ranks `0..size` back to
    /// back, `counts[r]` values for rank `r`. Returns `(recv, offsets)`: the
    /// message from rank `s` is `recv[offsets[s]..offsets[s + 1]]`. A bad
    /// count on one rank is an error on every rank.
    fn exchange(
        &self,
        send: &[f64],
        counts: &[usize],
    ) -> Result<(Vec<f64>, Vec<usize>), FerricError>;

    /// One step of a ring: `send` goes to rank `to` (`None`: this rank sends
    /// nothing), and what arrives is returned. At most one rank sends to each.
    fn shift(&self, send: &[f64], to: Option<usize>) -> Result<Vec<f64>, FerricError> {
        let mut counts = vec![0; self.size()];
        let send = match to {
            Some(r) => {
                counts[r] = send.len();
                send
            }
            None => &[],
        };
        Ok(self.exchange(send, &counts)?.0)
    }

    /// Sum `data` over the ranks in place, carrying each rank's outcome: when
    /// `local` is an error on any rank, every rank returns an error and `data`
    /// has no meaning. `what` names the step in messages.
    fn settled_sum(
        &self,
        local: Result<(), FerricError>,
        data: &mut [f64],
        what: &str,
    ) -> Result<(), FerricError>;

    /// A vote, and with it a barrier: `Ok` on every rank when `local` is `Ok`
    /// on every rank, else an error on every rank.
    fn agree(&self, local: Result<(), FerricError>, what: &str) -> Result<(), FerricError>;
}

/// MPI, through the collectives of ferric-core (which do nothing without its
/// `mpi` feature or with one rank).
impl Comm for ParallelContext {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size.max(1)
    }

    fn exchange(
        &self,
        send: &[f64],
        counts: &[usize],
    ) -> Result<(Vec<f64>, Vec<usize>), FerricError> {
        self.all_to_all_v(send, counts)
    }

    fn settled_sum(
        &self,
        local: Result<(), FerricError>,
        data: &mut [f64],
        what: &str,
    ) -> Result<(), FerricError> {
        rank_agree::settled_sum(self, local, data, what)
    }

    fn agree(&self, local: Result<(), FerricError>, what: &str) -> Result<(), FerricError> {
        rank_agree::agree_ok(self, local, what)
    }
}
