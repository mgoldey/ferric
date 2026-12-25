//! `W̃(iω_k) = ε̃(iω_k)⁻¹ − I` at every quadrature node, on the shared panel
//! store: the largest array of a full-rank GW run that no step reads whole.
//!
//! One node is one row of `m²` f64 in a [`PanelStore`], so a consumer that takes
//! the nodes one at a time holds one matrix, not `n_quad` of them. In memory a
//! node is borrowed; on scratch disk it is read into its own buffer. The bytes
//! are the same on both tiers, and every node is formed on its own, so the tier
//! moves no bit of a result.

use ferric_core::FerricError;
use ferric_tensors::store::{
    move_notice, scratch, storage_policy, PanelStore, Residency, Rows, StoragePolicy, StoreWant,
    Tier,
};
use ndarray::{Array2, ArrayView2};
use std::sync::{Arc, Mutex, PoisonError};

/// The label of the store in messages.
const WHAT: &str = "the inverse dielectric W(iω) [node][m][m]";

/// `ε̃(iω_k)⁻¹ − I` per node, as a consumer reads it: from
/// [`InverseDielectric`], or from matrices already in memory.
pub trait DielectricNodes: Sync {
    /// Number of nodes.
    fn n_nodes(&self) -> usize;
    /// The `(m, m)` matrix at node `k`, to hold while it is used.
    ///
    /// # Errors
    ///
    /// `k` is out of range, or the read from scratch disk failed.
    fn node(&self, k: usize) -> Result<Node<'_>, FerricError>;
    /// Bytes a [`Node`] allocates while it is held (0 when it borrows).
    fn node_buffer_bytes(&self) -> usize {
        0
    }
}

/// One node's matrix.
#[derive(Debug)]
pub struct Node<'s> {
    rows: Rows<'s>,
    m: usize,
}

impl Node<'_> {
    /// The `(m, m)` matrix.
    pub fn view(&self) -> ArrayView2<'_, f64> {
        ArrayView2::from_shape((self.m, self.m), self.rows.as_slice())
            .expect("a node is m*m contiguous f64")
    }
}

impl DielectricNodes for Vec<Array2<f64>> {
    fn n_nodes(&self) -> usize {
        self.len()
    }

    fn node(&self, k: usize) -> Result<Node<'_>, FerricError> {
        let w = self
            .get(k)
            .ok_or_else(|| FerricError::General(format!("node {k} of {}", self.len())))?;
        let rows = match w.as_slice() {
            Some(s) => Rows::Memory(s),
            None => Rows::Made(w.iter().copied().collect()),
        };
        Ok(Node { rows, m: w.nrows() })
    }
}

/// The stored matrices. A clone shares the store.
#[derive(Debug, Clone)]
pub struct InverseDielectric {
    m: usize,
    store: Arc<PanelStore>,
}

/// The store's declaration: one node per panel.
fn want(n_nodes: usize, m: usize) -> StoreWant {
    StoreWant::new(WHAT, n_nodes, m.saturating_mul(m), 1)
}

/// Bytes `n_nodes` matrices of `m × m` hold in memory at `tier`: all of them, or
/// on disk the one in use and the one written behind or read ahead.
pub fn resident_bytes(n_nodes: usize, m: usize, tier: Tier) -> usize {
    want(n_nodes, m).charged_elems(tier).saturating_mul(8)
}

/// Where the matrices go when all of them in memory do (`fits`) or do not fit
/// the run, under the `[memory] storage` policy. Without room on the scratch
/// disk they stay in memory, and the run's own check then refuses it.
///
/// # Errors
///
/// A malformed storage policy in the environment.
pub fn placement((n_nodes, m): (usize, usize), fits: bool) -> Result<Tier, FerricError> {
    let to_disk = match storage_policy()? {
        StoragePolicy::Memory => false,
        StoragePolicy::Disk | StoragePolicy::Recompute => true,
        StoragePolicy::Auto => {
            let need = resident_bytes(n_nodes, m, Tier::Memory) as u64;
            !fits
                && scratch::free_bytes(&scratch::scratch_dir())
                    .is_none_or(|free| scratch::disk_fits(need, free))
        }
    };
    Ok(if to_disk { Tier::Disk } else { Tier::Memory })
}

/// Hands one node's matrix to the store, from any worker.
type Put<'a> = &'a (dyn Fn(usize, Array2<f64>) -> Result<(), FerricError> + Sync);

impl InverseDielectric {
    /// The matrices of `n_nodes` nodes at `tier`, from `fill`, which hands each
    /// one to its argument once, as `(k, W̃(iω_k))`, in any order.
    pub(crate) fn build(
        (n_nodes, m): (usize, usize),
        tier: Tier,
        fill: impl FnOnce(Put<'_>) -> Result<(), FerricError>,
    ) -> Result<Self, FerricError> {
        let store = Mutex::new(Self::store((n_nodes, m), tier)?);
        fill(&|k, w| {
            let w = w.as_standard_layout();
            store
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .write_rows(k, w.as_slice().expect("standard layout"))
        })?;
        let mut store = store.into_inner().unwrap_or_else(PoisonError::into_inner);
        store.finish_writes()?;
        Ok(Self {
            m,
            store: Arc::new(store),
        })
    }

    /// An empty store at `tier`; says so when the budget moved it to disk.
    fn store((n_nodes, m): (usize, usize), tier: Tier) -> Result<PanelStore, FerricError> {
        if tier == Tier::Disk && storage_policy()? == StoragePolicy::Auto {
            move_notice("this run", &want(n_nodes, m), tier);
        }
        let r = Residency {
            tier,
            panel_rows: 1,
        };
        PanelStore::new(n_nodes, m * m, WHAT, &r)
    }

    /// Every node on every rank of `ctx`, where node `k` was formed by rank
    /// `k % size` alone: one node at a time through one buffer, so a rank holds
    /// its store and `m²` numbers more. Each rank's store may be on its own tier.
    ///
    /// # Errors
    ///
    /// On every rank together: a read or write of some rank's scratch disk
    /// failed.
    #[cfg(feature = "mpi")]
    pub(crate) fn share_over(
        mut self,
        ctx: &ferric_core::parallel::ParallelContext,
    ) -> Result<Self, FerricError> {
        if !ctx.reduces() {
            return Ok(self);
        }
        let (n_nodes, m) = (self.n_nodes(), self.m);
        let store = Arc::get_mut(&mut self.store)
            .ok_or_else(|| FerricError::General(format!("{WHAT}: shared before it is whole")))?;
        let _charge = ferric_core::memory::pool::try_reserve_global(
            "RPA inverse-dielectric node in transit",
            m * m * 8,
        );
        let mut buf = vec![0.0; m * m];
        // A rank whose disk failed still takes part in every sum.
        let mut outcome = Ok(());
        for k in 0..n_nodes {
            let own = k % ctx.size == ctx.rank;
            if own && outcome.is_ok() {
                outcome = store.read_rows(k, &mut buf);
            }
            if !own || outcome.is_err() {
                buf.fill(0.0);
            }
            ctx.all_reduce_sum(&mut buf);
            if !own && outcome.is_ok() {
                outcome = store.write_rows(k, &buf);
            }
        }
        let outcome = outcome.and_then(|()| store.finish_writes());
        ferric_core::rank_agree::agree_ok(ctx, outcome, "RPA inverse-dielectric stack")?;
        Ok(self)
    }

    /// The matrices in `data`, `n_nodes · m²` f64 node after node (no copy).
    pub fn from_vec(n_nodes: usize, m: usize, data: Vec<f64>) -> Result<Self, FerricError> {
        Ok(Self {
            m,
            store: Arc::new(PanelStore::from_vec(n_nodes, m * m, 1, WHAT, data)?),
        })
    }

    /// Rows (and columns) of each matrix.
    pub fn modes(&self) -> usize {
        self.m
    }

    /// Where the matrices are.
    pub fn tier(&self) -> Tier {
        self.store.tier()
    }

    /// Bytes held in memory ([`resident_bytes`] at the current tier).
    pub fn resident_bytes(&self) -> usize {
        resident_bytes(self.n_nodes(), self.m, self.tier())
    }

    /// Every matrix, copied into memory.
    pub fn to_matrices(&self) -> Result<Vec<Array2<f64>>, FerricError> {
        (0..self.n_nodes())
            .map(|k| Ok(self.node(k)?.view().to_owned()))
            .collect()
    }

    /// Move the matrices to scratch disk, unless they are there.
    pub fn to_disk(&mut self) -> Result<(), FerricError> {
        if self.tier() == Tier::Disk {
            return Ok(());
        }
        let mut disk = Self::store((self.n_nodes(), self.m), Tier::Disk)?;
        self.store
            .for_each_panel(|k, w| disk.write_rows(k, w.as_slice().expect("whole rows")))?;
        disk.finish_writes()?;
        self.store = Arc::new(disk);
        Ok(())
    }
}

impl DielectricNodes for InverseDielectric {
    fn n_nodes(&self) -> usize {
        self.store.rows()
    }

    fn node(&self, k: usize) -> Result<Node<'_>, FerricError> {
        Ok(Node {
            rows: self.store.load(k, 1)?,
            m: self.m,
        })
    }

    fn node_buffer_bytes(&self) -> usize {
        match self.tier() {
            Tier::Memory => 0,
            _ => resident_bytes(1, self.m, Tier::Memory),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(k: usize, m: usize) -> Array2<f64> {
        Array2::from_shape_fn((m, m), |(p, q)| ((k * 31 + p * 7 + q) as f64).sin())
    }

    fn at(tier: Tier) -> InverseDielectric {
        InverseDielectric::build((5, 6), tier, |put| {
            [4, 0, 2, 3, 1]
                .into_iter()
                .try_for_each(|k| put(k, matrix(k, 6)))
        })
        .unwrap()
    }

    #[test]
    fn both_tiers_give_every_matrix_back_bit_for_bit() {
        let mut moved = at(Tier::Memory);
        moved.to_disk().unwrap();
        assert_eq!(moved.tier(), Tier::Disk);
        for w in [&at(Tier::Memory), &at(Tier::Disk), &moved] {
            assert_eq!((w.n_nodes(), w.modes()), (5, 6));
            // Out of order, as the workers of a sweep read them.
            for k in [3, 0, 4, 1, 2] {
                assert_eq!(w.node(k).unwrap().view(), matrix(k, 6).view());
            }
            assert!(w.node(5).is_err());
        }
    }

    #[test]
    fn on_disk_two_matrices_are_charged() {
        let m = 6 * 6 * 8;
        assert_eq!(at(Tier::Memory).resident_bytes(), 5 * m);
        assert_eq!(at(Tier::Disk).resident_bytes(), 2 * m);
    }

    #[test]
    fn a_column_major_matrix_keeps_its_elements() {
        let t = vec![matrix(1, 4).reversed_axes()];
        assert_eq!(t.node(0).unwrap().view(), matrix(1, 4).t());
        assert!(t.node(1).is_err());
    }
}
