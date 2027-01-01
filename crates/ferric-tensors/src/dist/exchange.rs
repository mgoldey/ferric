//! Moving a matrix from one cut over the ranks to another.

use super::{DistPanels, Driver, Layout, Section};
use crate::store::{PanelStore, Panels};
use ferric_core::FerricError;
use ndarray::{s, ArrayView2, ArrayViewMut1};
use std::collections::BTreeSet;

/// The most elements one rank may send or receive in one exchange: MPI counts
/// are `int`.
pub const MAX_MESSAGE_ELEMS: usize = i32::MAX as usize;

/// Who sends what to whom, and in which round: a pure function of the two cuts
/// and the size limit, so every rank derives the same plan.
///
/// Rank `s` sends rank `r` the elements that are in both `from[s]` and
/// `to[r]`, row by row. A round moves the elements of one run of matrix rows,
/// the longest for which no rank sends or receives more than the limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExchangePlan {
    from: Vec<Section>,
    to: Vec<Section>,
    /// Matrix rows of each round; at least one round, possibly empty.
    rounds: Vec<(usize, usize)>,
}

impl ExchangePlan {
    /// Move what each rank holds (`from`, one section per rank, disjoint) to
    /// where it is wanted (`to`, one section per rank, which may overlap), at
    /// most `max_elems` elements sent and at most as many received per rank
    /// and round.
    ///
    /// An error when the ranks do not hold exactly the wanted elements, or when
    /// a single row is over the limit.
    pub fn new(
        from: Vec<Section>,
        to: Vec<Section>,
        max_elems: usize,
    ) -> Result<Self, FerricError> {
        if from.is_empty() || from.len() != to.len() {
            return Err(FerricError::General(format!(
                "exchange plan: {} source and {} target sections",
                from.len(),
                to.len()
            )));
        }
        for (r, want) in to.iter().enumerate() {
            let held: usize = from.iter().map(|f| f.meet(want).len()).sum();
            if held != want.len() {
                return Err(FerricError::General(format!(
                    "exchange plan: rank {r} wants {} elements, the ranks hold {held} of \
                     that section",
                    want.len()
                )));
            }
        }
        let rounds = plan_rounds(&from, &to, max_elems)?;
        Ok(Self { from, to, rounds })
    }

    /// Number of ranks.
    pub fn ranks(&self) -> usize {
        self.from.len()
    }

    /// Number of all-to-all exchanges, at least 1.
    pub fn rounds(&self) -> usize {
        self.rounds.len()
    }

    /// What rank `sender` sends rank `receiver` in round `round`.
    pub fn piece(&self, sender: usize, receiver: usize, round: usize) -> Section {
        let rows = Section::new(self.rounds[round], (0, usize::MAX));
        self.from[sender].meet(&self.to[receiver]).meet(&rows)
    }

    /// Elements rank `sender` sends to each rank (itself included) in `round`.
    pub fn send_counts(&self, sender: usize, round: usize) -> Vec<usize> {
        (0..self.ranks())
            .map(|r| self.piece(sender, r, round).len())
            .collect()
    }

    /// Payload bytes `rank` sends to other ranks over all rounds.
    pub fn bytes_sent(&self, rank: usize) -> u64 {
        let away = (0..self.ranks()).filter(|&r| r != rank);
        away.map(|r| 8 * self.from[rank].meet(&self.to[r]).len() as u64)
            .sum()
    }

    /// The largest send and receive buffer of `rank` together in one round,
    /// in bytes.
    pub fn buffer_bytes(&self, rank: usize) -> usize {
        (0..self.rounds())
            .map(|t| {
                (0..self.ranks())
                    .map(|r| self.piece(rank, r, t).len() + self.piece(r, rank, t).len())
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0)
            .saturating_mul(8)
    }
}

/// The rounds of [`ExchangePlan::new`].
fn plan_rounds(
    from: &[Section],
    to: &[Section],
    max_elems: usize,
) -> Result<Vec<(usize, usize)>, FerricError> {
    let size = from.len();
    // Elements each rank sends (first half) and receives (second half) among
    // `rows`.
    let loads = |rows: (usize, usize)| {
        let rows = Section::new(rows, (0, usize::MAX));
        let mut load = vec![0usize; 2 * size];
        for (s, f) in from.iter().enumerate() {
            for (r, t) in to.iter().enumerate() {
                let n = f.meet(t).meet(&rows).len();
                load[s] += n;
                load[size + r] += n;
            }
        }
        load
    };
    // Between two neighbouring edges every row costs the same.
    let edges: BTreeSet<usize> = from
        .iter()
        .chain(to)
        .filter(|s| !s.is_empty())
        .flat_map(|s| [s.rows.0, s.rows.1])
        .collect();
    let (Some(&first), Some(&last)) = (edges.first(), edges.last()) else {
        return Ok(vec![(0, 0)]);
    };
    if loads((first, last)).iter().all(|&n| n <= max_elems) {
        return Ok(vec![(first, last)]);
    }
    let edges: Vec<usize> = edges.into_iter().collect();
    let mut rounds = Vec::new();
    let (mut lo, mut load) = (first, vec![0usize; 2 * size]);
    for w in edges.windows(2) {
        let per_row = loads((w[0], w[0] + 1));
        let mut q = w[0];
        while q < w[1] {
            let room = load
                .iter()
                .zip(&per_row)
                .filter(|&(_, &p)| p > 0)
                .map(|(&l, &p)| (max_elems - l) / p)
                .min()
                .unwrap_or(usize::MAX);
            if room == 0 {
                if load.iter().all(|&l| l == 0) {
                    return Err(FerricError::General(format!(
                        "exchange plan: one row moves more than {max_elems} elements to or \
                         from one rank"
                    )));
                }
                rounds.push((lo, q));
                lo = q;
                load.fill(0);
                continue;
            }
            let n = room.min(w[1] - q);
            for (l, p) in load.iter_mut().zip(&per_row) {
                *l += n * p;
            }
            q += n;
        }
    }
    rounds.push((lo, last));
    Ok(rounds)
}

/// This rank's messages of `round`, back to back in rank order, read from
/// `source` panel by panel.
fn pack(
    source: &mut DistPanels<'_>,
    plan: &ExchangePlan,
    round: usize,
    counts: &[usize],
    send: &mut [f64],
) -> Result<(), FerricError> {
    let (me, here) = (source.rank, source.section());
    // Where the next row of each rank's message goes.
    let mut at = Vec::with_capacity(counts.len());
    let mut total = 0;
    for &c in counts {
        at.push(total);
        total += c;
    }
    let step = source.local.panel_rows();
    let mut buf = Vec::new();
    for k in 0..source.local.npanels() {
        let r0 = here.rows.0 + k * step;
        let panel = Section::new((r0, (r0 + step).min(here.rows.1)), here.cols);
        let pieces: Vec<Section> = (0..counts.len())
            .map(|r| plan.piece(me, r, round).meet(&panel))
            .collect();
        if pieces.iter().all(Section::is_empty) {
            continue;
        }
        source.local.with_panel(k, &mut buf, |_, v| {
            for (p, at) in pieces.iter().zip(&mut at) {
                if p.is_empty() {
                    continue;
                }
                let (c0, n) = (p.cols.0 - here.cols.0, p.ncols());
                for q in p.rows.0..p.rows.1 {
                    ArrayViewMut1::from(&mut send[*at..*at + n])
                        .assign(&v.slice(s![q - panel.rows.0, c0..c0 + n]));
                    *at += n;
                }
            }
        })?;
    }
    Ok(())
}

/// Write the messages of `round` into `dest`, this rank's section `here` of
/// the target.
fn place(
    dest: &mut PanelStore,
    here: Section,
    (plan, me, round): (&ExchangePlan, usize, usize),
    (recv, offsets): (&[f64], &[usize]),
) -> Result<(), FerricError> {
    let mut blocks = Vec::new();
    for sender in 0..plan.ranks() {
        let p = plan.piece(sender, me, round);
        let got = &recv[offsets[sender]..offsets[sender + 1]];
        if got.len() != p.len() {
            return Err(FerricError::General(format!(
                "rank {sender} sent {} values, expected {}",
                got.len(),
                p.len()
            )));
        }
        if !p.is_empty() {
            let v = ArrayView2::from_shape((p.nrows(), p.ncols()), got)
                .map_err(|e| FerricError::General(format!("exchange piece: {e}")))?;
            blocks.push((p, v));
        }
    }
    let (Some(lo), Some(hi)) = (
        blocks.iter().map(|b| b.0.rows.0).min(),
        blocks.iter().map(|b| b.0.rows.1).max(),
    ) else {
        return Ok(());
    };
    dest.update_rows(lo - here.rows.0, hi - lo, &mut Vec::new(), |mut rows| {
        for (p, v) in &blocks {
            let (r0, c0) = (p.rows.0 - lo, p.cols.0 - here.cols.0);
            rows.slice_mut(s![r0..r0 + p.nrows(), c0..c0 + p.ncols()])
                .assign(v);
        }
    })
}

/// Move `source` to the cut `target` as `plan` says. Collective.
///
/// `plan.from` must lie inside the source's sections and `plan.to` inside the
/// target's; what the target stores beyond `plan.to` is whatever `make` put
/// there. `make` creates this rank's target store after the first exchange.
/// The source is dropped before the last exchange, so with one round a caller
/// that gives its panels away never holds both; with several rounds the two
/// are live together.
///
/// Values are copied, so the target does not depend on the number of ranks or
/// rounds. A failure on one rank (reading the source, making or writing the
/// target) is an error on every rank, after one vote named `what`.
pub fn redistribute(
    driver: &Driver<'_>,
    what: &str,
    plan: &ExchangePlan,
    source: DistPanels<'_>,
    target: Layout,
    make: impl FnOnce() -> Result<PanelStore, FerricError>,
) -> Result<DistPanels<'static>, FerricError> {
    let (me, size) = (driver.rank(), driver.size());
    // The same verdict on every rank: only shared data is read.
    let covers = |outer: &[Section], inner: &[Section]| {
        outer.len() == size && outer.iter().zip(inner).all(|(o, i)| o.contains(i))
    };
    if plan.ranks() != size
        || !covers(&source.layout.sections, &plan.from)
        || !covers(&target.sections, &plan.to)
    {
        return Err(FerricError::General(format!(
            "{what}: the exchange plan does not match the {size} ranks' sections"
        )));
    }
    let here = target.sections[me];
    let (mut source, mut make) = (Some(source), Some(make));
    let mut dest = None;
    // The first local failure: recorded, because the other ranks are still
    // exchanging.
    let mut bad: Option<FerricError> = None;
    for round in 0..plan.rounds() {
        let counts = plan.send_counts(me, round);
        let mut send = vec![0.0; counts.iter().sum()];
        if bad.is_none() {
            if let Some(src) = source.as_mut() {
                bad = pack(src, plan, round, &counts, &mut send).err();
            }
        }
        if round + 1 == plan.rounds() {
            source = None;
        }
        let (recv, offsets) = driver.exchange(&send, &counts)?;
        drop(send);
        if bad.is_none() {
            if let Some(make) = make.take() {
                match make() {
                    Ok(store) => dest = Some(store),
                    Err(e) => bad = Some(e),
                }
            }
        }
        if bad.is_none() {
            if let Some(store) = dest.as_mut() {
                bad = place(store, here, (plan, me, round), (&recv, &offsets)).err();
            }
        }
    }
    let built = match (bad, dest) {
        (None, Some(mut store)) => {
            store.finish_writes()?;
            DistPanels::new(target, me, Panels::stored(store))
        }
        (bad, _) => Err(bad
            .unwrap_or_else(|| FerricError::General(format!("{what}: no target store was made")))),
    };
    let (built, vote) = match built {
        Ok(d) => (Some(d), Ok(())),
        Err(e) => (None, Err(e)),
    };
    driver.agree(vote, what)?;
    built.ok_or_else(|| FerricError::General(format!("{what}: no target store was made")))
}
