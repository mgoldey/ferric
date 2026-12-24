//! Ownership of panels: a pure function of their costs.

/// Contiguous split of `weights` into `size` runs of near-equal summed weight:
/// returns `size + 1` cut points `0 = c_0 <= c_1 <= ... <= c_size = len`, run
/// `r` being `c_r..c_{r+1}` (possibly empty when there are fewer items than
/// ranks). Cut `r` is the first index whose prefix sum reaches `r/size` of the
/// total, so a run's excess over the ideal share is at most one item.
///
/// Weights summing to zero (no work anywhere) split on item count instead.
///
/// A pure function of `(weights, size)`: every rank computes the same cuts.
pub fn contiguous_cost_split(weights: &[f64], size: usize) -> Vec<usize> {
    let size = size.max(1);
    let n = weights.len();
    let total: f64 = weights.iter().sum();
    if n > 0 && (total.is_nan() || total <= 0.0) {
        return contiguous_cost_split(&vec![1.0; n], size);
    }
    let mut cuts = Vec::with_capacity(size + 1);
    cuts.push(0);
    let mut prefix = 0.0;
    let mut k = 0;
    for r in 1..size {
        let target = total * r as f64 / size as f64;
        while k < n && prefix + 0.5 * weights[k] < target {
            prefix += weights[k];
            k += 1;
        }
        cuts.push(k);
    }
    cuts.push(n);
    cuts
}

/// The rank that owns each panel: rank `r` owns a contiguous run of panels.
///
/// To balance panels that should not be contiguous, order them first and
/// distribute positions in that order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Distribution {
    /// `ranks + 1` cut points, ascending from 0 to the number of panels.
    cuts: Vec<usize>,
}

impl Distribution {
    /// Runs of near-equal summed cost ([`contiguous_cost_split`]), one cost
    /// per panel. Every rank that passes the same costs gets the same answer.
    pub fn by_cost(costs: &[f64], ranks: usize) -> Self {
        Self {
            cuts: contiguous_cost_split(costs, ranks),
        }
    }

    /// Number of ranks.
    pub fn ranks(&self) -> usize {
        self.cuts.len() - 1
    }

    /// Number of panels.
    pub fn npanels(&self) -> usize {
        self.cuts[self.ranks()]
    }

    /// The panels `[lo, hi)` rank `rank` owns (empty when `lo == hi`).
    pub fn range(&self, rank: usize) -> (usize, usize) {
        (self.cuts[rank], self.cuts[rank + 1])
    }

    /// [`Self::range`] of every rank, in rank order.
    pub fn ranges(&self) -> Vec<(usize, usize)> {
        (0..self.ranks()).map(|r| self.range(r)).collect()
    }

    /// The rank that owns `panel`; `None` past the last panel.
    pub fn owner(&self, panel: usize) -> Option<usize> {
        // The last cut at or below `panel`: an empty rank shares its cut with
        // the next one, and only the last of them reaches past it.
        (panel < self.npanels()).then(|| self.cuts.partition_point(|&c| c <= panel) - 1)
    }
}
