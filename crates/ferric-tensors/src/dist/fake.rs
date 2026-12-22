//! Several ranks on threads of one process: a [`Comm`] for tests that need no
//! MPI launcher.
//!
//! [`run_ranks`] runs one closure per rank and records what each rank sent.
//! It is stricter than MPI: ranks that issue different collectives, and a rank
//! that finishes or panics while others wait for it, give an error on every
//! waiting rank instead of a hang.
//! [`fault_point`](ferric_core::rank_agree::fault_point) sites work as under
//! MPI, one rank at a time, since each rank is a thread.

use super::Comm;
use ferric_core::rank_agree::fault_point;
use ferric_core::FerricError;
use std::cell::RefCell;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// What one rank contributes to a collective.
struct Part {
    /// Which collective, and its label: all ranks must agree.
    op: &'static str,
    what: String,
    data: Vec<f64>,
    counts: Vec<usize>,
    /// This rank's outcome was an error.
    failed: bool,
}

#[derive(Default)]
struct State {
    /// Collectives completed.
    done: u64,
    parts: Vec<Option<Part>>,
    arrived: usize,
    /// The parts of the last completed collective.
    last: Arc<Vec<Part>>,
    /// A rank that will issue no more collectives.
    gone: Option<usize>,
}

struct World {
    size: usize,
    state: Mutex<State>,
    turn: Condvar,
}

impl World {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Hand in `part` and wait for every rank's.
    fn meet(&self, rank: usize, part: Part) -> Result<Arc<Vec<Part>>, FerricError> {
        let (op, what) = (part.op, part.what.clone());
        let mut st = self.lock();
        let turn = st.done;
        st.parts[rank] = Some(part);
        st.arrived += 1;
        if st.arrived == self.size {
            let parts = st.parts.iter_mut().filter_map(Option::take).collect();
            st.last = Arc::new(parts);
            st.arrived = 0;
            st.done += 1;
            self.turn.notify_all();
        }
        while st.done == turn {
            if let Some(r) = st.gone {
                return Err(FerricError::General(format!(
                    "rank {rank} waits in {op} \"{what}\", but rank {r} has left"
                )));
            }
            st = self.turn.wait(st).unwrap_or_else(PoisonError::into_inner);
        }
        let all = Arc::clone(&st.last);
        drop(st);
        if all.iter().any(|p| p.op != op || p.what != what) {
            let calls: Vec<String> = all
                .iter()
                .map(|p| format!("{} \"{}\"", p.op, p.what))
                .collect();
            return Err(FerricError::General(format!(
                "the ranks issued different collectives: {}",
                calls.join(", ")
            )));
        }
        Ok(all)
    }
}

/// What one rank issued, in order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Traffic {
    /// Per exchange (ring steps included), the elements sent to each rank.
    pub exchanges: Vec<Vec<usize>>,
    /// The length of each sum.
    pub sums: Vec<usize>,
    /// The name of each vote.
    pub votes: Vec<String>,
}

impl Traffic {
    /// Payload bytes rank `rank` sent to other ranks in exchanges.
    pub fn bytes_sent(&self, rank: usize) -> u64 {
        let away = |counts: &Vec<usize>| counts.iter().sum::<usize>() - counts[rank];
        self.exchanges.iter().map(|c| 8 * away(c) as u64).sum()
    }
}

/// One rank of a [`run_ranks`] world.
pub struct FakeComm<'w> {
    rank: usize,
    world: &'w World,
    traffic: RefCell<Traffic>,
}

impl FakeComm<'_> {
    fn part(&self, op: &'static str, what: &str, failed: bool) -> Part {
        Part {
            op,
            what: what.to_string(),
            data: Vec::new(),
            counts: Vec::new(),
            failed,
        }
    }

    /// This rank's own error, or one naming the rank that failed.
    fn verdict(
        local: Result<(), FerricError>,
        all: &[Part],
        what: &str,
    ) -> Result<(), FerricError> {
        local?;
        match all.iter().position(|p| p.failed) {
            Some(r) => Err(FerricError::General(format!("{what}: rank {r} failed"))),
            None => Ok(()),
        }
    }
}

impl Comm for FakeComm<'_> {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.world.size
    }

    fn exchange(
        &self,
        send: &[f64],
        counts: &[usize],
    ) -> Result<(Vec<f64>, Vec<usize>), FerricError> {
        self.traffic.borrow_mut().exchanges.push(counts.to_vec());
        let local = if counts.len() == self.size() && counts.iter().sum::<usize>() == send.len() {
            Ok(())
        } else {
            Err(FerricError::General(format!(
                "exchange: counts {counts:?} for {} values",
                send.len()
            )))
        };
        let mut part = self.part("exchange", "", local.is_err());
        part.data = send.to_vec();
        part.counts = counts.to_vec();
        let all = self.world.meet(self.rank, part)?;
        Self::verdict(local, &all, "exchange")?;
        let (mut recv, mut offsets) = (Vec::new(), vec![0]);
        for p in all.iter() {
            let at: usize = p.counts[..self.rank].iter().sum();
            recv.extend_from_slice(&p.data[at..at + p.counts[self.rank]]);
            offsets.push(recv.len());
        }
        Ok((recv, offsets))
    }

    fn settled_sum(
        &self,
        local: Result<(), FerricError>,
        data: &mut [f64],
        what: &str,
    ) -> Result<(), FerricError> {
        self.traffic.borrow_mut().sums.push(data.len());
        let local = local.and_then(|()| fault_point(what));
        let mut part = self.part("sum", what, local.is_err());
        part.data = data.to_vec();
        let all = self.world.meet(self.rank, part)?;
        Self::verdict(local, &all, what)?;
        if all.iter().any(|p| p.data.len() != data.len()) {
            return Err(FerricError::General(format!(
                "{what}: the ranks sum different lengths"
            )));
        }
        data.copy_from_slice(&all[0].data);
        for p in &all[1..] {
            for (x, y) in data.iter_mut().zip(&p.data) {
                *x += y;
            }
        }
        Ok(())
    }

    fn agree(&self, local: Result<(), FerricError>, what: &str) -> Result<(), FerricError> {
        self.traffic.borrow_mut().votes.push(what.to_string());
        let local = local.and_then(|()| fault_point(what));
        let part = self.part("vote", what, local.is_err());
        let all = self.world.meet(self.rank, part)?;
        Self::verdict(local, &all, what)
    }
}

impl Drop for FakeComm<'_> {
    fn drop(&mut self) {
        self.world.lock().gone.get_or_insert(self.rank);
        self.world.turn.notify_all();
    }
}

/// Run `body` once per rank of a `size`-rank world, each on its own thread;
/// returns every rank's result and traffic in rank order. A panic in one rank
/// is raised again here once all have finished.
pub fn run_ranks<T: Send>(
    size: usize,
    body: impl Fn(&FakeComm<'_>) -> T + Sync,
) -> Vec<(T, Traffic)> {
    let size = size.max(1);
    let world = World {
        size,
        state: Mutex::new(State {
            parts: (0..size).map(|_| None).collect(),
            ..State::default()
        }),
        turn: Condvar::new(),
    };
    std::thread::scope(|scope| {
        let (world, body) = (&world, &body);
        let ranks: Vec<_> = (0..size)
            .map(|rank| {
                scope.spawn(move || {
                    let comm = FakeComm {
                        rank,
                        world,
                        traffic: RefCell::default(),
                    };
                    let out = body(&comm);
                    (out, comm.traffic.take())
                })
            })
            .collect();
        ranks
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            })
            .collect()
    })
}
