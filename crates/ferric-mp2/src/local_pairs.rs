//! Pieces for prototyping local pair methods on ONE ragged pattern.
//!
//! The local drivers solve `A t = −J` for one operator and contract `t` with
//! that operator's integrals. A mixed-operator local pair energy needs the
//! amplitudes of one operator against the integral blocks of others, and
//! right-hand sides that are sums of operators, all on the same pairs and
//! virtuals. This module splits the drivers' ragged system
//! ([`crate::ragged::Ragged`]) into its two halves:
//!
//! * [`PairSystem`]: the pattern (kept pairs, each pair's virtual list and
//!   element mask) and the localized Fock data. Built from the Eq-8 threshold
//!   of a dressed factor ([`PairSystem::from_factor`]), from an explicit pair
//!   and virtual list ([`PairSystem::from_pattern`]), or by thresholding any
//!   values on an existing pattern ([`PairSystem::with_threshold`]).
//! * [`PairValues`]: one number per retained `(i, j, a, b)`, integrals or
//!   amplitudes, in a [`RaggedStore`] in memory or on scratch disk.
//!
//! With `x_ij[a, b]` the value of `(ia|jb)`, the system applies and inverts
//! the local MP2 operator
//!
//! `(A x)_ij = F_vv x_ij + x_ij F_vv − Σ_k F_ik x_kj − Σ_k x_ik F_kj`,
//!
//! projected on the pattern (`P A P`), through the shared matvec and PCG of
//! [`crate::ragged`]. `solve(b)` returns `t` with `P A P t = P b`: the sign is
//! the caller's (the MP2 amplitudes of the drivers are `solve(−J)`).
//!
//! ## What the pattern must satisfy
//!
//! It is closed under the exchange swap (`(i,j,a,b)` kept iff `(i,j,b,a)` is)
//! and under the pair mirror (kept iff `(j,i,b,a)` is). The first makes
//! `(ib|ja)` a transposed block of the same pattern and the swap commute with
//! the projection; the second makes an ordered-pair sum the whole energy. Both
//! are checked when the system is built. The solve needs `F` symmetric with a gap,
//! which is checked too; an asymmetry of up to 1e-8 of the largest element is
//! averaged away.
//!
//! ## A cutoff without a step
//!
//! A pattern decided by a threshold changes discontinuously along a geometry
//! path, and so does the energy. [`PairSystem::from_factor`] and
//! [`PairSystem::from_spaces`] take a [`Cutoff`]: with a width, the elements near
//! the threshold carry its weights as a level shift on the diagonal of `A`, and
//! every product and solve on the system has it. An element whose weight goes to
//! 0 is decoupled there, so it leaves the pattern without a step.
//!
//! ## One block per pair
//!
//! The system stores the pattern of `i ≤ j` once for both orders. Values are
//! listed and stored for the ordered pairs, since they may have no symmetry
//! between `x_ij` and `x_ji`. A product or a solve splits them into an even and
//! an odd part ([`crate::pair_product`]), each with one block per pair; the odd
//! part of integrals and amplitudes is zero and costs nothing.
//!
//! ## Storage
//!
//! Tier, panels and batches depend on the pattern and the budget only, and
//! every inner product is a sum in pair order of per-pair sums, so the memory
//! and the disk tier give the same bits. On disk a panel of blocks is one read
//! or one write, never one per block.

use crate::cutoff::Cutoff;
use crate::ladders::PpSource;
use crate::lmp2_amplitude::{
    assemble_ragged_on_factor, check_eps, gram_tasks, gram_tiles, operator_lambda_min_lower_bound,
    whiten_owned, with_pair_grams, LocalizedSpaces,
};
use crate::local_memory::{
    check_basis_planes, decide_local_stores, dressed_factor_elems, exact_ragged_bytes,
    local_storage_policy, LocalShapes,
};
use crate::near_levels::NearLevels;
use crate::pair_product::{joined, split, PairProduct, Parity};
use crate::ragged::{
    amplitude_vector_bytes, block_views, check_swap_closed, gather_into, kept_fraction,
    lanczos_kappa, pair_block_from_g_cand, pair_blocks_with_gate, panels_within, read_all_blocks,
    ring_worker_bytes, solve_ragged_rhs_stored, write_blocks, MatvecPath, PairBlock, PairRef,
    Passes, Ragged, RaggedSolve,
};
use crate::singles_coupling::{
    internal_blocks_global, singles_apply_bytes, InternalBlocks, SinglesCoupling,
};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{count_global, Reservation};
use ferric_core::memory::resolve_budget_bytes;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{RaggedStore, StoragePolicy, StoreWant, Tier};
use ndarray::{Array2, Array4, ArrayView2, ArrayView4};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

fn err(msg: impl Into<String>) -> FerricError {
    FerricError::General(msg.into())
}

/// Refuse `bytes` for `what` over the resolved budget.
fn within_budget(what: &str, bytes: usize, budget: Option<usize>) -> Result<(), FerricError> {
    let have = resolve_budget_bytes(budget);
    if bytes <= have {
        return Ok(());
    }
    Err(FerricError::MemoryExhausted(format!(
        "{what} needs {:.3} GB, the memory budget is {:.3} GB",
        bytes as f64 / 1e9,
        have as f64 / 1e9
    )))
}

/// Where the result of an operation is put.
#[derive(Debug, Clone, Copy, Default)]
pub struct Place {
    /// `Some`: that tier (memory or disk). `None`: memory when the budget
    /// holds the values beside those of the same system already in memory,
    /// else disk, or as `[memory] storage` says.
    pub tier: Option<Tier>,
    /// The memory budget in bytes (`None`: resolved as everywhere else).
    pub budget_bytes: Option<usize>,
}

/// Held across one [`PairSystem::ring_product`], so that concurrent callers are
/// admitted one after another. An admission counts the values held outside the
/// current pool (their pool scope closed) in its own budget check only, so two
/// products admitted together could each pass and exceed the budget between
/// them. A caller on a rayon worker is not held: the worker could steal a second
/// product while it holds the gate, and wait on itself.
fn ring_product_gate() -> Option<MutexGuard<'static, ()>> {
    static RING_PRODUCTS: Mutex<()> = Mutex::new(());
    let lock = || RING_PRODUCTS.lock().unwrap_or_else(PoisonError::into_inner);
    rayon::current_thread_index().is_none().then(lock)
}

/// A ragged pair pattern with its localized Fock data (see the module docs).
#[derive(Debug)]
pub struct PairSystem {
    /// The pattern, its virtual Fock matrix and denominators; every `j_blk` is
    /// empty.
    rg: Ragged,
    f_oo: Array2<f64>,
    /// The ordered pairs, whose blocks the values list: each stored one,
    /// followed by its mirror.
    order: Vec<PairRef>,
    /// Position in `order` of each ordered pair.
    index: HashMap<(usize, usize), usize>,
    /// Bytes of the values of this system held in memory.
    live: Arc<AtomicUsize>,
    /// The pool charge of `rg` and the Fock blocks.
    _charge: Reservation,
}

/// What a [`PairSystem::solve`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairSolveInfo {
    /// Whether `relres < rtol` was reached.
    pub converged: bool,
    /// PCG iterations; of the longer solve where `rhs` has an even and an odd
    /// part.
    pub iterations: usize,
    /// Recursive relative residual `‖r‖ / ‖P b‖`.
    pub relres: f64,
    /// Lanczos lower bound on the preconditioned condition number (NaN when
    /// no iteration ran).
    pub kappa: f64,
    /// The matvec of the solve.
    pub path: MatvecPath,
}

/// Square, finite, symmetric Fock blocks with a gap: what makes the operator
/// symmetric positive definite on every pattern.
fn check_fock(f_oo: &Array2<f64>, f_vv: &Array2<f64>) -> Result<(), FerricError> {
    for (f, what) in [(f_oo, "f_oo"), (f_vv, "f_vv")] {
        let (n, m) = f.dim();
        if n != m || n == 0 {
            return Err(err(format!(
                "{what} has shape ({n}, {m}), expected a non-empty square"
            )));
        }
        if !f.iter().all(|x| x.is_finite()) {
            return Err(err(format!("{what} contains NaN or inf")));
        }
        crate::pair_product::check_symmetric(f, what, 1e-8)?;
    }
    if operator_lambda_min_lower_bound(f_oo, f_vv)?.is_nan() {
        return Err(err(
            "the lowest eigenvalue of f_vv is not above the highest of f_oo: without a gap the \
             local MP2 operator is not positive definite",
        ));
    }
    Ok(())
}

fn diagonal(f: &Array2<f64>) -> Vec<f64> {
    f.diag().to_vec()
}

/// `½ (f + fᵀ)`: `f` itself where it is symmetric to the bit.
fn symmetrized(f: Array2<f64>) -> Array2<f64> {
    0.5 * (&f + &f.t())
}

/// The block `g` of pair `p` and, transposed, that of its mirror `q`. The
/// integrals `(ia|ib)` of `q = p` are symmetric, the product that made them only
/// to rounding.
fn with_mirror(p: usize, q: usize, g: Array2<f64>) -> impl Iterator<Item = (usize, Array2<f64>)> {
    let (g, other) = match q == p {
        true => (0.5 * (&g + &g.t()), None),
        false => {
            let other = g.t().to_owned();
            (g, Some((q, other)))
        }
    };
    std::iter::once((p, g)).chain(other)
}

impl PairSystem {
    /// Check the closures of the pattern and take it, dropping its integrals.
    fn from_ragged(mut rg: Ragged, f_oo: Array2<f64>) -> Result<Arc<Self>, FerricError> {
        if rg.pairs.is_empty() {
            return Err(err("the pattern keeps no pair"));
        }
        check_swap_closed(&rg).map_err(err)?;
        rg.f_vv = Arc::new(symmetrized((*rg.f_vv).clone()));
        for pb in &mut rg.pairs {
            pb.j_blk = Array2::zeros((0, 0));
        }
        let fock = 8 * (f_oo.len() + rg.f_vv.len());
        let _charge = count_global("pair pattern and Fock blocks", rg.heap_bytes() + fock);
        let order = rg.ordered();
        let index = order.iter().enumerate().map(|(p, r)| ((r.i, r.j), p));
        Ok(Arc::new(Self {
            index: index.collect(),
            rg,
            f_oo: symmetrized(f_oo),
            order,
            live: Arc::new(AtomicUsize::new(0)),
            _charge,
        }))
    }

    /// The pattern as the solver takes it, without integrals: for the byte
    /// counts of [`crate::ragged`].
    pub fn ragged(&self) -> &Ragged {
        &self.rg
    }

    /// The stored block of the ordered pair at `p`. Masks and domains are
    /// symmetric, so it serves both orders as it is.
    fn at(&self, p: usize) -> &PairBlock {
        &self.rg.pairs[self.order[p].p]
    }

    /// Rows and columns of the blocks of a value set.
    fn dims(&self) -> Vec<(usize, usize)> {
        let of = |p| (self.at(p).da.len(), self.at(p).db.len());
        (0..self.order.len()).map(of).collect()
    }

    /// Elements of each block of a value set.
    fn lens(&self) -> Vec<usize> {
        self.dims().iter().map(|(na, nb)| na * nb).collect()
    }

    /// The blocks of a value set in panels, one read or write each.
    fn panels(&self) -> Vec<(usize, usize)> {
        panels_within(self.lens(), usize::MAX)
    }

    /// The pattern the local drivers use at `cutoff`, for the integrals of the
    /// dressed factor `b` `(rows, no·nv)`. A bare threshold `eps` is the sharp
    /// mask: `(i, j, a, b)` is kept iff `|(ia|jb)| > eps` or `|(ib|ja)| > eps`
    /// (every element at `eps = 0`). A [`Cutoff`] with a width also keeps the
    /// elements down to `eps / ratio`, whose weights the system's operator
    /// carries.
    pub fn from_factor(
        b: ArrayView2<'_, f64>,
        f_oo: Array2<f64>,
        f_vv: Array2<f64>,
        cutoff: impl Into<Cutoff>,
        budget: Option<usize>,
    ) -> Result<Arc<Self>, FerricError> {
        let near = NearLevels::default();
        Self::assembled(b, (f_oo, &Arc::new(f_vv), &near), cutoff.into(), budget)
    }

    /// [`Self::from_factor`] on the localized spaces `sp`, whose hard virtuals
    /// close in energy share a smooth cutoff ([`NearLevels`]), as in the
    /// drivers.
    pub fn from_spaces(
        b: ArrayView2<'_, f64>,
        sp: &LocalizedSpaces,
        cutoff: impl Into<Cutoff>,
        budget: Option<usize>,
    ) -> Result<Arc<Self>, FerricError> {
        let fock = (sp.f_oo.clone(), &sp.f_vv, &*sp.near);
        Self::assembled(b, fock, cutoff.into(), budget)
    }

    fn assembled(
        b: ArrayView2<'_, f64>,
        (f_oo, f_vv, near): (Array2<f64>, &Arc<Array2<f64>>, &NearLevels),
        cutoff: Cutoff,
        budget: Option<usize>,
    ) -> Result<Arc<Self>, FerricError> {
        cutoff.validate("local pairs")?;
        check_fock(&f_oo, f_vv)?;
        if cutoff.eps == 0.0 {
            let need = exact_ragged_bytes(f_oo.nrows(), f_vv.nrows());
            within_budget("the complete pair pattern (eps = 0)", need, budget)?;
        }
        let rg = assemble_ragged_on_factor(b, (&f_oo, f_vv, near), cutoff)?;
        if rg.pairs.is_empty() {
            return Err(err(format!(
                "the cutoff eps = {} keeps no pair: no integral reaches eps / switch_ratio = \
                 {:e}; a smaller eps keeps some, 0 keeps all",
                cutoff.eps,
                cutoff.floor()
            )));
        }
        Self::from_ragged(rg, f_oo)
    }

    /// An explicit pattern: the ordered `pairs` (`None`: all), pair `k` with
    /// the virtuals `virtuals[k]` (strictly increasing; `None`: all) in both
    /// indices. The mirror `(j, i)` of every pair must be listed with the same
    /// virtuals; with `add_mirrors`, a missing one is added. Blocks are kept in
    /// the drivers' order (each `i ≤ j` ascending, followed by its mirror), not
    /// in the caller's.
    pub fn from_pattern(
        f_oo: Array2<f64>,
        f_vv: Array2<f64>,
        pairs: Option<&[(usize, usize)]>,
        virtuals: Option<&[Vec<usize>]>,
        add_mirrors: bool,
        budget: Option<usize>,
    ) -> Result<Arc<Self>, FerricError> {
        check_fock(&f_oo, &f_vv)?;
        let (no, nv) = (f_oo.nrows(), f_vv.nrows());
        let every: Vec<(usize, usize)>;
        let pairs = match pairs {
            Some(p) => p,
            None => {
                every = (0..no).flat_map(|i| (0..no).map(move |j| (i, j))).collect();
                every.as_slice()
            }
        };
        if let Some(v) = virtuals.filter(|v| v.len() != pairs.len()) {
            return Err(err(format!(
                "{} virtual lists for {} pairs",
                v.len(),
                pairs.len()
            )));
        }
        let all: Vec<usize> = (0..nv).collect();
        let dom_of = |k: usize| virtuals.map_or(all.as_slice(), |v| v[k].as_slice());
        let mut domains = listed_domains(pairs, dom_of, add_mirrors, (no, nv))?;
        check_closed(&domains)?;
        domains.retain(|&(i, j), _| i <= j);
        // one |D|² f64 plane, the mask and the four index vectors
        let bytes = |d: &[usize]| 9 * d.len() * d.len() + 16 * (d.len() + nv);
        let need: usize = domains.values().map(|d| bytes(d)).sum();
        within_budget("the pair pattern", need, budget)?;
        let order: Vec<((usize, usize), &[usize])> = domains.into_iter().collect();
        let (fo, fv) = (diagonal(&f_oo), diagonal(&f_vv));
        let blocks: Vec<Option<PairBlock>> = order
            .par_iter()
            .map(|&((i, j), dom)| {
                // eps = 0 keeps the whole square whatever the values
                let none = Array2::zeros((dom.len(), dom.len()));
                let mut pb = pair_block_from_g_cand(i, j, &none, dom, nv, &fo, &fv, 0.0)?;
                pb.j_blk = Array2::zeros((0, 0));
                Some(pb)
            })
            .collect();
        let rg = Ragged::from_pairs(blocks.into_iter().flatten().collect(), f_vv);
        Self::from_ragged(rg, f_oo)
    }

    /// The part of this pattern the Eq-8 test keeps for the values `x` at
    /// `eps` (`|x_ij[a,b]| > eps` or `|x_ij[b,a]| > eps`; at `eps = 0` the
    /// whole virtual square of each pair): the pattern of any combination of
    /// operators, e.g. a difference with no factor of its own. The mask is
    /// sharp, whatever the cutoff of this system. `x` must have
    /// the pair symmetry `x_ji = x_ijᵀ`; the blocks `i ≤ j` are read.
    pub fn with_threshold(
        self: &Arc<Self>,
        x: &PairValues,
        eps: f64,
    ) -> Result<Arc<Self>, FerricError> {
        check_eps("local pairs: eps", eps).map_err(err)?;
        self.check_own(x)?;
        let (fo, fv) = (diagonal(&self.f_oo), diagonal(&self.rg.f_vv));
        let unique = self.unique();
        let at: Vec<usize> = unique.iter().map(|k| self.index[k]).collect();
        let blocks: Vec<Vec<PairBlock>> = x.map_blocks(&at, |k, g| {
            let ((i, j), dom) = (unique[k], &self.at(at[k]).da);
            pair_blocks_with_gate(i, j, &g.to_owned(), None, dom, fv.len(), &fo, &fv, eps)
        })?;
        let f_vv = Arc::clone(&self.rg.f_vv);
        let rg = Ragged::from_pairs(blocks.into_iter().flatten().collect(), f_vv);
        Self::from_ragged(rg, self.f_oo.clone())
    }

    /// The kept pairs `i ≤ j`, ascending.
    fn unique(&self) -> Vec<(usize, usize)> {
        let mut u: Vec<_> = self.index.keys().filter(|p| p.0 <= p.1).copied().collect();
        u.sort_unstable();
        u
    }

    /// Occupied orbitals.
    pub fn n_occ(&self) -> usize {
        self.f_oo.nrows()
    }

    /// Virtual orbitals.
    pub fn n_vir(&self) -> usize {
        self.rg.f_vv.nrows()
    }

    /// The ordered pairs, in block order.
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        self.order.iter().map(|r| (r.i, r.j)).collect()
    }

    /// The virtuals of block `p`, or `None` past the last block.
    pub fn virtuals(&self, p: usize) -> Option<&[usize]> {
        (p < self.order.len()).then(|| self.at(p).da.as_slice())
    }

    /// The element mask of block `p` (`n × n` over [`Self::virtuals`]).
    pub fn mask(&self, p: usize) -> Option<Array2<bool>> {
        let pb = &self.rg.pairs[self.order.get(p)?.p];
        Array2::from_shape_vec((pb.da.len(), pb.db.len()), pb.pat.clone()).ok()
    }

    /// Retained elements over all blocks.
    pub fn n_kept(&self) -> usize {
        let kept = |p| self.at(p).pat.iter().filter(|&&k| k).count();
        (0..self.order.len()).map(kept).sum()
    }

    /// [`Self::n_kept`] over `(no·nv)²`.
    pub fn kept_fraction(&self) -> f64 {
        kept_fraction(&self.rg, self.n_occ(), self.n_vir())
    }

    fn check_own(&self, x: &PairValues) -> Result<(), FerricError> {
        if std::ptr::eq(self, Arc::as_ptr(&x.sys)) {
            return Ok(());
        }
        Err(err(
            "these pair values belong to another pair system; project them on this one first",
        ))
    }

    /// The tier of a new value set under `at`.
    fn tier(&self, at: Place) -> Result<Tier, FerricError> {
        match at.tier {
            Some(Tier::Recompute) => {
                return Err(err("pair values are stored in memory or on disk"));
            }
            Some(t) => return Ok(t),
            None => {}
        }
        let policy = local_storage_policy()?;
        let lens = self.lens();
        let panel = self
            .panels()
            .iter()
            .map(|&(p0, p1)| lens[p0..p1].iter().sum::<usize>())
            .max()
            .unwrap_or(0);
        let budget = resolve_budget_bytes(at.budget_bytes);
        let mut plan = MemoryPlan::with_budget_bytes(budget, "local pair values");
        let held = self.live.load(Ordering::Relaxed);
        plan.reserve("pair pattern", self.rg.heap_bytes() / 8, Lifetime::Resident);
        plan.reserve("pair values in memory", held / 8, Lifetime::Resident);
        let want = StoreWant::new("pair values", lens.iter().sum(), 1, panel);
        Ok(match decide_local_stores(&mut plan, &[want]) {
            Ok(d) if d[0].tier == Tier::Memory => Tier::Memory,
            // What is held already may exceed the budget; disk adds a panel.
            Err(_) if matches!(policy, StoragePolicy::Memory) => Tier::Memory,
            _ => Tier::Disk,
        })
    }

    /// An unwritten value set.
    fn blank(self: &Arc<Self>, what: &str, at: Place) -> Result<PairValues, FerricError> {
        let tier = self.tier(at)?;
        let lens = self.lens();
        let store = RaggedStore::new(&lens, 1, what, tier)?;
        let bytes = match tier {
            Tier::Memory => 8 * store.total(),
            _ => 0,
        };
        self.live.fetch_add(bytes, Ordering::Relaxed);
        Ok(PairValues {
            sys: Arc::clone(self),
            store,
            bytes,
            _charge: count_global("pair values", bytes),
        })
    }

    /// The value set whose blocks `p0..p1` are `make((p0, p1), buf)` on the
    /// pattern, a panel at a time. `buf` is for a panel read on the way, so on
    /// disk at most two panels are held: the blocks and this buffer.
    fn fill(
        self: &Arc<Self>,
        what: &str,
        at: Place,
        make: impl Fn((usize, usize), &mut Vec<f64>) -> Result<Vec<Array2<f64>>, FerricError>,
    ) -> Result<PairValues, FerricError> {
        let mut out = self.blank(what, at)?;
        let mut buf = Vec::new();
        for (p0, p1) in self.panels() {
            let mut blocks = make((p0, p1), &mut buf)?;
            blocks
                .par_iter_mut()
                .enumerate()
                .for_each(|(k, x)| self.at(p0 + k).project(x));
            write_blocks(&mut out.store, p0, &blocks, &mut buf)?;
        }
        out.store.finish_writes()?;
        Ok(out)
    }

    /// `(ia|jb) = Σ_P b[P, i·nv+a] b[P, j·nv+b]` on the pattern, from a
    /// dressed factor `b` `(rows, no·nv)`, by the wide products of the
    /// drivers' assembly.
    pub fn values_from_factor(
        self: &Arc<Self>,
        b: ArrayView2<'_, f64>,
        at: Place,
    ) -> Result<PairValues, FerricError> {
        let nv = self.n_vir();
        if b.ncols() != self.n_occ() * nv {
            return Err(err(format!(
                "the dressed factor has {} columns, expected no*nv = {}",
                b.ncols(),
                self.n_occ() * nv
            )));
        }
        let unique = self.unique();
        let tasks = gram_tasks(&unique, nv);
        let dom = |k: &(usize, usize)| self.at(self.index[k]).da.as_slice();
        let elems = |blk: &[(usize, usize)]| -> usize {
            blk.iter().map(|k| 2 * dom(k).len() * dom(k).len()).sum()
        };
        let mut out = self.blank("pair integrals", at)?;
        let mut buf = Vec::new();
        let cap = out.store.total().div_ceil(4);
        let mut t0 = 0;
        while t0 < tasks.len() {
            let (mut t1, mut held) = (t0 + 1, elems(tasks[t0]));
            while t1 < tasks.len() && held + elems(tasks[t1]) <= cap {
                held += elems(tasks[t1]);
                t1 += 1;
            }
            let held = |(_, g): &(usize, Array2<f64>)| 8 * g.len();
            // without the mirrors, which are made after the products
            let most_held = |blk: &[(usize, usize)]| 8 * elems(blk) / 2;
            let shape = (nv, b.nrows(), 1);
            let made = gram_tiles(&tasks[t0..t1], shape, (held, most_held), |blk| {
                let cands: Vec<&[usize]> = blk.iter().map(dom).collect();
                with_pair_grams(b, blk, &cands, nv, 1.0, None, |k, cand, gram, _| {
                    let p = self.index[&k];
                    let mut g = gram.on_candidates(cand, 1.0);
                    self.at(p).project(&mut g);
                    (p, g)
                })
            });
            let (made, _charges): (Vec<_>, Vec<_>) = made.into_iter().unzip();
            self.write_with_mirrors(&mut out.store, made, &mut buf)?;
            t0 = t1;
        }
        out.store.finish_writes()?;
        Ok(out)
    }

    /// Write the blocks `made` (by pair number) and their mirrors, in block order:
    /// a run of consecutive blocks is one write.
    fn write_with_mirrors(
        &self,
        store: &mut RaggedStore<'static>,
        made: Vec<Vec<(usize, Array2<f64>)>>,
        buf: &mut Vec<f64>,
    ) -> Result<(), FerricError> {
        let mut made: Vec<(usize, Array2<f64>)> = made
            .into_par_iter()
            .flatten()
            .flat_map_iter(|(p, g)| {
                let mirror = self.order[p].mirror();
                with_mirror(p, self.index[&(mirror.i, mirror.j)], g)
            })
            .collect();
        made.sort_unstable_by_key(|&(p, _)| p);
        let (at, blocks): (Vec<usize>, Vec<Array2<f64>>) = made.into_iter().unzip();
        let mut k0 = 0;
        for run in at.chunk_by(|p, q| p + 1 == *q) {
            let k1 = k0 + run.len();
            write_blocks(store, run[0], &blocks[k0..k1], buf)?;
            k0 = k1;
        }
        Ok(())
    }

    /// `(ia|op|jb)` on the pattern in the RI of `op`'s own metric, for the
    /// orbitals `(c_occ, c_vir)` (nao × no, nao × nv). terf has no positive
    /// metric: its blocks are the Coulomb ones minus the terfc ones
    /// ([`ferric_mo::metric_factor::signed_split`]).
    pub fn values_of_operator(
        self: &Arc<Self>,
        basis: (&PreparedBasis, &PreparedBasis),
        op: Operator,
        coeffs: (&Array2<f64>, &Array2<f64>),
        at: Place,
    ) -> Result<PairValues, FerricError> {
        let of = |op: Operator| self.values_in_own_metric(basis, op, coeffs, at);
        match ferric_mo::metric_factor::signed_split(op) {
            None => of(op),
            Some((pos, neg)) => self.combine(&[(1.0, &of(pos)?), (-1.0, &of(neg)?)], at),
        }
    }

    /// [`Self::values_of_operator`] of an operator with a positive metric.
    fn values_in_own_metric(
        self: &Arc<Self>,
        basis: (&PreparedBasis, &PreparedBasis),
        op: Operator,
        coeffs: (&Array2<f64>, &Array2<f64>),
        at: Place,
    ) -> Result<PairValues, FerricError> {
        let (b, _charge) = charged_local_factor(basis, op, coeffs, at.budget_bytes)?;
        self.values_from_factor(b.view(), at)
    }

    /// The values `x[i, j, a, b]` of a dense `(no, no, nv, nv)` array.
    pub fn values_from_dense(
        self: &Arc<Self>,
        x: ArrayView4<'_, f64>,
        at: Place,
    ) -> Result<PairValues, FerricError> {
        let (no, nv) = (self.n_occ(), self.n_vir());
        if x.dim() != (no, no, nv, nv) {
            return Err(err(format!(
                "the dense array has shape {:?}, expected [i, j, a, b] = {:?}",
                x.dim(),
                (no, no, nv, nv)
            )));
        }
        self.fill("pair values", at, |(p0, p1), _| {
            let of = |r: &PairRef| self.block_of_dense(r, &x);
            Ok(self.order[p0..p1].par_iter().map(of).collect())
        })
    }

    /// The elements of a dense `[i, j, a, b]` array on the virtuals of the pair `r`.
    fn block_of_dense(&self, r: &PairRef, x: &ArrayView4<'_, f64>) -> Array2<f64> {
        let (rows, cols) = (r.rows(&self.rg), r.cols(&self.rg));
        Array2::from_shape_fn((rows.len(), cols.len()), |(a, b)| {
            x[[r.i, r.j, rows[a], cols[b]]]
        })
    }

    /// `Σ_k c_k x_k`, added in the order given; every `x_k` on this system.
    pub fn combine(
        self: &Arc<Self>,
        terms: &[(f64, &PairValues)],
        at: Place,
    ) -> Result<PairValues, FerricError> {
        let Some((&(c0, x0), rest)) = terms.split_first() else {
            return Err(err("a linear combination needs at least one term"));
        };
        for (_, x) in terms {
            self.check_own(x)?;
        }
        self.fill("pair values", at, |panel, buf| {
            let mut acc: Vec<Array2<f64>> = x0.with_blocks(panel, buf, |b| {
                let scaled = |b: &ArrayView2<'_, f64>| {
                    let mut b = b.to_owned();
                    if c0 != 1.0 {
                        b *= c0;
                    }
                    b
                };
                b.par_iter().map(scaled).collect()
            })?;
            for &(c, x) in rest {
                x.with_blocks(panel, buf, |b| {
                    acc.par_iter_mut()
                        .zip(b)
                        .for_each(|(acc, b)| acc.scaled_add(c, b));
                })?;
            }
            Ok(acc)
        })
    }

    /// The values `x` of another system on this one's pattern: elements both
    /// keep are copied, elements only this one keeps are zero.
    pub fn project(self: &Arc<Self>, x: &PairValues, at: Place) -> Result<PairValues, FerricError> {
        let from = &x.sys;
        if (from.n_occ(), from.n_vir()) != (self.n_occ(), self.n_vir()) {
            return Err(err(format!(
                "values over ({}, {}) occupied and virtual orbitals projected on a system of \
                 ({}, {})",
                from.n_occ(),
                from.n_vir(),
                self.n_occ(),
                self.n_vir()
            )));
        }
        self.fill("pair values", at, |(p0, p1), buf| {
            project_panel(x, (self, &self.order[p0..p1]), buf)
        })
    }

    /// `P Σ_k x_ik y_kj` over the ordered pairs (the ring product of the pair
    /// blocks, [`crate::ragged::ring_product`]), `c` running over the virtuals
    /// both `(i, k)` and `(k, j)` keep. `x` and `y` need no symmetry.
    pub fn ring_product(
        self: &Arc<Self>,
        x: &PairValues,
        y: &PairValues,
        at: Place,
    ) -> Result<PairValues, FerricError> {
        self.check_own(x)?;
        self.check_own(y)?;
        let _gate = ring_product_gate();
        let (_charge, width) = self.admit_ring_product(at.budget_bytes)?;
        let z = crate::ragged::ring_product_at(width, &self.rg, &x.blocks()?, &y.blocks()?);
        self.fill("x y", at, |(p0, p1), _| Ok(z[p0..p1].to_vec()))
    }

    /// Check and debit what [`Self::ring_product`] holds: a copy of each
    /// operand and the product, whatever their tiers, and one worker's panels.
    /// The budget is checked with the pattern and the values of this system
    /// already in memory; those are on the pool's record already, so the pool
    /// is debited for the new allocations alone. Returns the workers both hold
    /// beside the rest.
    fn admit_ring_product(
        &self,
        budget: Option<usize>,
    ) -> Result<(Reservation, WorkerWidth), FerricError> {
        let total: usize = self.lens().iter().sum();
        let scratch = ring_worker_bytes(self.rg.widest(), self.rg.occupied().count());
        let held = ("both operands and the product", total.saturating_mul(3));
        self.admit("local pair ring product", held, scratch, budget)
    }

    /// Check and debit `elems` new elements and one worker's `scratch` bytes
    /// for the operation `label`, as [`Self::admit_ring_product`] says.
    fn admit(
        &self,
        label: &str,
        (what, elems): (&str, usize),
        scratch: usize,
        budget: Option<usize>,
    ) -> Result<(Reservation, WorkerWidth), FerricError> {
        let new = |plan: &mut MemoryPlan| {
            plan.reserve(what, elems, Lifetime::Resident);
            plan.reserve("one worker's panels", scratch / 8, Lifetime::Transient);
        };
        let mut whole = MemoryPlan::resolve(budget, label);
        whole.reserve("pair pattern", self.rg.heap_bytes() / 8, Lifetime::Resident);
        let held = self.live.load(Ordering::Relaxed) / 8;
        whole.reserve("pair values in memory", held, Lifetime::Resident);
        new(&mut whole);
        whole.check()?;
        let mut fresh = MemoryPlan::resolve(budget, label);
        new(&mut fresh);
        if let Some(pool) = ferric_core::memory::pool::global() {
            fresh = fresh.with_pool(&pool);
        }
        let charge = fresh.commit()?;
        let beside = |plan: &MemoryPlan| {
            let held = plan.peak_bytes().saturating_sub(scratch);
            plan.budget_bytes().saturating_sub(held)
        };
        let left = beside(&whole).min(beside(&fresh));
        Ok((charge, WorkerWidth::beside(scratch, 0, left)))
    }

    /// The coupling of the singles `t1`, `(no, nv)`, and the doubles `t2` of
    /// local LCCSD ([`SinglesCoupling`]) from whitened factors `b_oo`, `(naux,
    /// no²)`, `b_ov`, `(naux, no·nv)`, and `b_vv`, `(naux, nv²)`: its part of the
    /// singles residual, and that of the doubles residual on the pattern. `t2`
    /// has the symmetry `t_ji = t_ijᵀ`.
    pub fn singles_coupling(
        self: &Arc<Self>,
        (t1, t2): (&Array2<f64>, &PairValues),
        (b_oo, b_ov, b_vv): (&Array2<f64>, &Array2<f64>, &Array2<f64>),
        at: Place,
    ) -> Result<(Array2<f64>, PairValues), FerricError> {
        self.check_own(t2)?;
        let (no, nv, naux) = (self.n_occ(), self.n_vir(), b_oo.nrows());
        for (what, x, dim) in [
            ("t1", t1, (no, nv)),
            ("b_oo", b_oo, (naux, no * no)),
            ("b_ov", b_ov, (naux, no * nv)),
            ("b_vv", b_vv, (naux, nv * nv)),
        ] {
            if x.dim() != dim {
                let have = x.dim();
                return Err(err(format!("{what} has shape {have:?}, expected {dim:?}")));
            }
        }
        let internal: usize = (self.rg.pairs.iter())
            .map(|pb| InternalBlocks::elems(no, pb.da.len(), pb.i == pb.j))
            .sum();
        let total: usize = self.lens().iter().sum();
        let held = (
            "the doubles, their residual and (ki|jb)",
            total
                .saturating_mul(2)
                .saturating_add(2 * internal)
                .saturating_add(no.saturating_mul(nv)),
        );
        let scratch = singles_apply_bytes(naux, self.rg.widest(), (no, nv));
        let _gate = ring_product_gate();
        let (_charge, _) = self.admit("local singles coupling", held, scratch, at.budget_bytes)?;
        let (even, odd) = split(&self.rg, t2.blocks()?)?;
        if odd.is_some() {
            return Err(err("the doubles must have the symmetry t_ji = t_ij^T"));
        }
        let pp = PpSource::GlobalWhitened {
            bvv_t: b_vv,
            nv,
            bov_t: Some(b_ov),
        };
        let weights: Vec<_> = (self.rg.pairs.iter())
            .map(PairBlock::virtual_weights)
            .collect();
        let coupling = SinglesCoupling {
            rg: &self.rg,
            pp: &pp,
            internal: &internal_blocks_global(&self.rg, b_oo, b_ov, (no, nv)),
            weights: &weights,
            memory_budget_bytes: at.budget_bytes,
        };
        let mut r1 = Array2::zeros((no, nv));
        let mut r2: Vec<_> = even.iter().map(|t| Array2::zeros(t.dim())).collect();
        coupling.apply((t1, &even), &mut r1, &mut r2)?;
        let r2 = self.fill("singles coupling", at, |(p0, p1), _| {
            let of = |r: &PairRef| r.owned(&r2[r.p]);
            Ok(self.order[p0..p1].iter().map(of).collect())
        })?;
        Ok((r1, r2))
    }

    /// `P A x` (the module docs' operator), with the level shift of a smooth
    /// cutoff.
    pub fn matvec(self: &Arc<Self>, x: &PairValues, at: Place) -> Result<PairValues, FerricError> {
        self.check_own(x)?;
        let _charge = count_global("local pairs: vector of a product", 8 * x.store.total());
        let parts = split(&self.rg, x.blocks()?)?;
        self.fill("A x", at, |panel, _| self.product_panel(&parts, panel))
    }

    /// The blocks `p0..p1` of `P A x`, from the even and the odd part of `x`.
    fn product_panel(
        &self,
        (even, odd): &(Vec<Array2<f64>>, Option<Vec<Array2<f64>>>),
        (p0, p1): (usize, usize),
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        // the stored blocks of the panel
        let of = &self.order[p0..p1];
        let (q0, q1) = (of[0].p, of[of.len() - 1].p + 1);
        let product = |x: &[Array2<f64>], parity| {
            let mut ax = vec![Array2::zeros((0, 0)); q1 - q0];
            let of = PairProduct::new(&self.rg, &self.f_oo, &[], parity)?;
            of.apply_from(x, q0, &mut ax, &mut 0);
            Ok::<_, FerricError>(ax)
        };
        let even = product(even, Parity::Even)?;
        let odd = odd.as_ref().map(|x| product(x, Parity::Odd)).transpose()?;
        Ok(self.join_panel((p0, p1), q0, &even, odd.as_deref()))
    }

    /// The blocks `p0..p1` of the vector with the parts `even` and `odd`, which list
    /// the stored blocks from `q0` on.
    fn join_panel(
        &self,
        (p0, p1): (usize, usize),
        q0: usize,
        even: &[Array2<f64>],
        odd: Option<&[Array2<f64>]>,
    ) -> Vec<Array2<f64>> {
        let one = |r: &PairRef| joined(r, &even[r.p - q0], odd.map(|odd| &odd[r.p - q0]));
        self.order[p0..p1].iter().map(one).collect()
    }

    /// `t` with `P A P t = rhs`, by the drivers' denominator-preconditioned CG
    /// to `‖r‖ < rtol ‖rhs‖`. `rhs` may have any symmetry or none: its even and
    /// its odd part are solved one after the other, each to its share of the
    /// tolerance (`part_tolerances`). Running out of `max_iter` is not an error:
    /// read [`PairSolveInfo::converged`].
    pub fn solve(
        self: &Arc<Self>,
        rhs: &PairValues,
        rtol: f64,
        max_iter: usize,
        at: Place,
    ) -> Result<(PairValues, PairSolveInfo), FerricError> {
        self.check_own(rhs)?;
        check_solve(rtol, max_iter, at)?;
        let whole = count_global("local pairs: right-hand side", 8 * rhs.store.total());
        let (even, odd) = split(&self.rg, rhs.blocks()?)?;
        drop(whole);
        let norm = |x: &[Array2<f64>]| self.rg.dot(x, x).sqrt();
        let norms = [norm(&even), odd.as_deref().map_or(0.0, norm)];
        let targets = part_tolerances(norms, rtol);
        // the odd part waits while the even one is solved, and the reverse
        let waiting = odd.as_ref().map_or(0, |_| amplitude_vector_bytes(&self.rg));
        let budget = resolve_budget_bytes(at.budget_bytes)
            .saturating_sub(self.live.load(Ordering::Relaxed))
            .saturating_sub(waiting);
        let limits = (max_iter, budget, at.tier);
        let even = self.solve_part(even, targets[0], Parity::Even, limits)?;
        let odd = odd
            .map(|rhs| self.solve_part(rhs, targets[1], Parity::Odd, limits))
            .transpose()?;
        let held = (1 + usize::from(odd.is_some())) * amplitude_vector_bytes(&self.rg);
        let _charge = count_global("local pairs: solution", held);
        let parts: Vec<&RaggedSolve> = std::iter::once(&even).chain(&odd).collect();
        let info = joint_info(&parts, norms);
        let odd = odd.as_ref().map(|s| s.t.as_slice());
        let t = self.fill("pair amplitudes", at, |panel, _| {
            Ok(self.join_panel(panel, 0, &even.t, odd))
        })?;
        Ok((t, info))
    }

    /// The solve for one part of a right-hand side to the relative residual
    /// `target`; without one the part stays at zero.
    fn solve_part(
        &self,
        rhs: Vec<Array2<f64>>,
        target: Option<f64>,
        parity: Parity,
        (max_iter, budget, tier): (usize, usize, Option<Tier>),
    ) -> Result<RaggedSolve, FerricError> {
        let Some(target) = target else {
            return Ok(left_at_zero(&self.rg));
        };
        let (rg, f_oo) = (&self.rg, &self.f_oo);
        solve_ragged_rhs_stored(rg, f_oo, (rhs, parity), target, max_iter, budget, tier)
            .map(|b| b.solve)
    }
}

/// The settings [`PairSystem::solve`] accepts.
fn check_solve(rtol: f64, max_iter: usize, at: Place) -> Result<(), FerricError> {
    if !(rtol > 0.0 && rtol.is_finite()) || max_iter == 0 {
        return Err(err(format!(
            "rtol must be positive and finite and max_iter at least 1, got {rtol} and \
             {max_iter}"
        )));
    }
    if at.tier == Some(Tier::Recompute) {
        return Err(err("the solver keeps its vectors in memory or on disk"));
    }
    Ok(())
}

/// What the solves of the parts of a right-hand side, of norms `norms`, say
/// together.
fn joint_info(parts: &[&RaggedSolve], norms: [f64; 2]) -> PairSolveInfo {
    let left = parts.iter().zip(norms).map(|(s, n)| (s.relres * n).powi(2));
    let whole = norms[0].hypot(norms[1]);
    // the longer solve has seen more of the spectrum
    let longest = parts.iter().max_by_key(|s| s.iterations).expect("a part");
    PairSolveInfo {
        converged: parts.iter().all(|s| s.converged),
        iterations: longest.iterations,
        relres: match whole > 0.0 {
            true => left.sum::<f64>().sqrt() / whole,
            false => 0.0,
        },
        kappa: lanczos_kappa(&longest.trace),
        path: MatvecPath::Halved,
    }
}

/// The relative tolerances of the solves for the even and the odd part, of norms
/// `n`, that leave a residual below `rtol` of the whole right-hand side:
/// `r² = r_e² + r_o²`. A part below half of that residual stays at zero (`None`)
/// and the other one takes what it leaves; else each takes half of `r²`.
fn part_tolerances(n: [f64; 2], rtol: f64) -> [Option<f64>; 2] {
    let most = rtol * n[0].hypot(n[1]);
    let small = n.map(|n| n <= 0.5 * most);
    let left = |k: usize| (most * most - n[1 - k] * n[1 - k]).sqrt() / n[k];
    [0, 1].map(|k| match (small[k], small[1 - k]) {
        (true, _) => None,
        (false, true) if n[1 - k] == 0.0 => Some(rtol),
        (false, true) => Some(left(k)),
        (false, false) => Some(most / (2.0f64.sqrt() * n[k])),
    })
}

/// The solve of a part whose right-hand side is below its tolerance.
fn left_at_zero(rg: &Ragged) -> RaggedSolve {
    let zeros = |pb: &PairBlock| Array2::zeros((pb.da.len(), pb.db.len()));
    RaggedSolve {
        t: rg.pairs.iter().map(zeros).collect(),
        iterations: 0,
        relres: 1.0,
        converged: true,
        flops_per_matvec: 0,
        trace: Default::default(),
    }
}

/// The virtuals of each pair of an explicit pattern: those `dom_of(k)` of pair `k`,
/// and with `add_mirrors` the same for a mirror that is not listed.
fn listed_domains<'a>(
    pairs: &[(usize, usize)],
    dom_of: impl Fn(usize) -> &'a [usize],
    add_mirrors: bool,
    sizes: (usize, usize),
) -> Result<BTreeMap<(usize, usize), &'a [usize]>, FerricError> {
    let mut domains: BTreeMap<(usize, usize), &'a [usize]> = BTreeMap::new();
    for (k, &(i, j)) in pairs.iter().enumerate() {
        check_pair((i, j), dom_of(k), sizes)?;
        if domains.insert((i, j), dom_of(k)).is_some() {
            return Err(err(format!("pair ({i}, {j}) is listed twice")));
        }
    }
    if add_mirrors {
        for (k, &(i, j)) in pairs.iter().enumerate() {
            domains.entry((j, i)).or_insert(dom_of(k));
        }
    }
    Ok(domains)
}

/// Every pair of an explicit pattern has its mirror, with the same virtuals.
fn check_closed(domains: &BTreeMap<(usize, usize), &[usize]>) -> Result<(), FerricError> {
    for (&(i, j), dom) in domains {
        match domains.get(&(j, i)) {
            None => {
                return Err(err(format!(
                    "the pattern is not closed: pair ({i}, {j}) is kept but its mirror \
                     ({j}, {i}) is not"
                )));
            }
            Some(other) if other != dom => {
                return Err(err(format!(
                    "the pattern is not closed: pairs ({i}, {j}) and ({j}, {i}) keep \
                     different virtuals"
                )));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Pair and virtual list of an explicit pattern.
fn check_pair(
    (i, j): (usize, usize),
    dom: &[usize],
    (no, nv): (usize, usize),
) -> Result<(), FerricError> {
    if i >= no || j >= no {
        return Err(err(format!(
            "pair ({i}, {j}) is out of range for {no} occupied orbitals"
        )));
    }
    if dom.is_empty() {
        return Err(err(format!(
            "pair ({i}, {j}) has no virtuals; leave the pair out instead"
        )));
    }
    if dom.windows(2).any(|w| w[0] >= w[1]) || dom[dom.len() - 1] >= nv {
        return Err(err(format!(
            "the virtuals of pair ({i}, {j}) must be strictly increasing and below {nv}"
        )));
    }
    Ok(())
}

/// One value per retained `(i, j, a, b)` of a [`PairSystem`], zero off the
/// pattern, in memory or on scratch disk.
#[derive(Debug)]
pub struct PairValues {
    sys: Arc<PairSystem>,
    /// Row `p`: block `p`, row-major over its virtual square.
    store: RaggedStore<'static>,
    /// Bytes counted in the system's `live`.
    bytes: usize,
    /// Their pool charge.
    _charge: Reservation,
}

impl Drop for PairValues {
    fn drop(&mut self) {
        self.sys.live.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

impl PairValues {
    /// The system the values belong to.
    pub fn system(&self) -> &Arc<PairSystem> {
        &self.sys
    }

    /// Where they are.
    pub fn tier(&self) -> Tier {
        self.store.tier()
    }

    /// `f` on blocks `p0..p1`: borrowed in memory, one read into `buf` on disk.
    fn with_blocks<R>(
        &self,
        (p0, p1): (usize, usize),
        buf: &mut Vec<f64>,
        f: impl FnOnce(&[ArrayView2<'_, f64>]) -> R,
    ) -> Result<R, FerricError> {
        self.store.with_rows(p0, p1 - p0, buf, |v| {
            f(&block_views(v, &self.sys.dims()[p0..p1]))
        })
    }

    /// `f(k, block at[k])` for every `k`, in order, whatever blocks `at` lists.
    fn map_blocks<T: Send>(
        &self,
        at: &[usize],
        f: impl Fn(usize, ArrayView2<'_, f64>) -> T + Sync,
    ) -> Result<Vec<T>, FerricError> {
        self.map_blocks_into(at, &mut Vec::new(), f)
    }

    /// [`map_blocks`](Self::map_blocks) through the caller's buffer: ascending
    /// blocks are read together, with those between them, up to a panel.
    fn map_blocks_into<T: Send>(
        &self,
        at: &[usize],
        buf: &mut Vec<f64>,
        f: impl Fn(usize, ArrayView2<'_, f64>) -> T + Sync,
    ) -> Result<Vec<T>, FerricError> {
        let cap = self.store.total().div_ceil(4);
        let mut out = Vec::with_capacity(at.len());
        let mut k0 = 0;
        while k0 < at.len() {
            let p0 = at[k0];
            let (mut k1, mut p1, mut held) = (k0 + 1, p0 + 1, self.store.row_len(p0));
            while k1 < at.len() && at[k1] >= p1 {
                held += (p1..=at[k1]).map(|p| self.store.row_len(p)).sum::<usize>();
                if held > cap {
                    break;
                }
                p1 = at[k1] + 1;
                k1 += 1;
            }
            self.with_blocks((p0, p1), buf, |b| {
                let one = |k: usize| f(k, b[at[k] - p0].view());
                out.par_extend((k0..k1).into_par_iter().map(one));
            })?;
            k0 = k1;
        }
        Ok(out)
    }

    /// Block `p`, `x_ij[a, b]` over the pair's virtuals.
    pub fn block(&self, p: usize) -> Result<Array2<f64>, FerricError> {
        self.with_blocks((p, p + 1), &mut Vec::new(), |b| b[0].to_owned())
    }

    fn blocks(&self) -> Result<Vec<Array2<f64>>, FerricError> {
        let passes = Passes::over(self.sys.lens(), Tier::Disk.into());
        read_all_blocks(&self.store, &self.sys.dims(), &passes)
    }

    /// `y_ij[a, b] = x_ij[b, a]`: the exchange integrals `(ib|ja)` of `(ia|jb)`.
    pub fn swap(&self, at: Place) -> Result<PairValues, FerricError> {
        self.sys.fill("swapped pair values", at, |panel, buf| {
            self.with_blocks(panel, buf, |b| {
                b.par_iter().map(|b| b.t().to_owned()).collect()
            })
        })
    }

    /// `Σ x_ij[a,b] y_ij[a,b]` over the ordered pairs of the shared pattern,
    /// summed in pair order.
    pub fn dot(&self, other: &PairValues) -> Result<f64, FerricError> {
        self.sys.check_own(other)?;
        let mut per_block: Vec<f64> = Vec::with_capacity(self.store.rows());
        let (mut bx, mut by) = (Vec::new(), Vec::new());
        for panel in self.sys.panels() {
            self.with_blocks(panel, &mut bx, |x| {
                other.with_blocks(panel, &mut by, |y| {
                    per_block.par_extend(x.par_iter().zip(y).map(|(x, y)| (x * y).sum()));
                })
            })??;
        }
        Ok(per_block.into_iter().sum())
    }

    /// The dense `(no, no, nv, nv)` array `[i, j, a, b]`, zero off the pattern.
    pub fn to_dense(&self, budget: Option<usize>) -> Result<Array4<f64>, FerricError> {
        let (no, nv) = (self.sys.n_occ(), self.sys.n_vir());
        let elems = [no, no, nv, nv, 8]
            .iter()
            .fold(1usize, |n, &m| n.saturating_mul(m));
        within_budget("the dense (no, no, nv, nv) array", elems, budget)?;
        let mut out = Array4::zeros((no, no, nv, nv));
        let mut buf = Vec::new();
        for (p0, p1) in self.sys.panels() {
            self.with_blocks((p0, p1), &mut buf, |blocks| {
                for (x, r) in blocks.iter().zip(&self.sys.order[p0..p1]) {
                    let (rows, cols) = (r.rows(&self.sys.rg), r.cols(&self.sys.rg));
                    for ((a, b), &v) in x.indexed_iter() {
                        out[[r.i, r.j, rows[a], cols[b]]] = v;
                    }
                }
            })?;
        }
        Ok(out)
    }
}

/// The values `x` on the ordered pairs `dst` of another system: zero where `x`
/// keeps nothing.
fn project_panel(
    x: &PairValues,
    (sys, dst): (&PairSystem, &[PairRef]),
    buf: &mut Vec<f64>,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let from = &x.sys;
    let zeros = |pb: &PairBlock| Array2::zeros((pb.da.len(), pb.db.len()));
    let mut out: Vec<Array2<f64>> = dst.iter().map(|r| zeros(&sys.rg.pairs[r.p])).collect();
    let (to, of): (Vec<usize>, Vec<usize>) = dst
        .iter()
        .enumerate()
        .filter_map(|(k, r)| Some((k, *from.index.get(&(r.i, r.j))?)))
        .unzip();
    let moved = x.map_blocks_into(&of, buf, |n, b| {
        let (dst, src) = (&sys.rg.pairs[dst[to[n]].p], from.at(of[n]));
        let mut block = zeros(dst);
        gather_into(&mut block, src, dst, 1.0, &b, &mut 0);
        block
    })?;
    for (k, block) in to.into_iter().zip(moved) {
        out[k] = block;
    }
    Ok(out)
}

/// [`dressed_local_factor`] with its charge in the memory pool: the build
/// ([`dressed_factor_elems`]), then the factor alone.
pub fn charged_local_factor(
    basis: (&PreparedBasis, &PreparedBasis),
    op: Operator,
    coeffs: (&Array2<f64>, &Array2<f64>),
    budget_bytes: Option<usize>,
) -> Result<(Array2<f64>, Reservation), FerricError> {
    let ov = coeffs.0.ncols() * coeffs.1.ncols();
    let build = 8 * dressed_factor_elems(basis.1.nbasis(), ov);
    let mut charge = count_global("dressed RI factor of the local pairs", build);
    let b = dressed_local_factor(basis, op, coeffs, budget_bytes)?;
    charge.shrink_to(8 * b.len());
    Ok((b, charge))
}

/// The dressed RI factor `B[P, i·nv+a]` of `op` for the orbitals
/// `(c_occ, c_vir)`, in `op`'s own metric (`(ia|jb) = Bᵀ B`): the factor the
/// local drivers whiten. terf is refused (it has no positive metric).
pub fn dressed_local_factor(
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    op: Operator,
    (c_occ, c_vir): (&Array2<f64>, &Array2<f64>),
    budget: Option<usize>,
) -> Result<Array2<f64>, FerricError> {
    if ferric_mo::metric_factor::signed_split(op).is_some() {
        return Err(err(
            "terf has no positive definite metric and so no single dressed factor; use the \
             Coulomb blocks minus the terfc blocks",
        ));
    }
    let (no, nv) = (c_occ.ncols(), c_vir.ncols());
    if c_occ.nrows() != obs.nbasis() || c_vir.nrows() != obs.nbasis() {
        return Err(err(format!(
            "orbitals with {} and {} rows for {} basis functions",
            c_occ.nrows(),
            c_vir.nrows(),
            obs.nbasis()
        )));
    }
    let shapes = LocalShapes {
        nbas: obs.nbasis(),
        naux: dfbs.nbasis(),
        no,
        nv,
    };
    check_basis_planes(&shapes, budget)?;
    let bytes = resolve_budget_bytes(budget);
    let raw = ferric_mo::mo_stream::eri3_mo_ov_blocked(op, obs, dfbs, c_occ, c_vir, bytes)?
        .into_shape_with_order((shapes.naux, no * nv))
        .map_err(|e| err(format!("dressed_local_factor: {e}")))?;
    let v = ferric_integrals::threeindex::coulomb_metric_2c(op, dfbs)?;
    whiten_owned(&v, raw.into(), op)
}

/// `(U_occ, U_vir)` with `C_loc = C_can U`: the rotations from the canonical
/// orbitals `(c_occ, c_vir)` to the localized ones of `sp`, `U = C_canᵀ S
/// C_loc`. A localized amplitude goes back to the canonical orbitals as
/// `U_occ t U_occᵀ` in the pair and `U_vir t U_virᵀ` in the virtual indices.
/// Refused when `sp` does not span the canonical spaces.
pub fn canonical_rotations(
    s_ao: &Array2<f64>,
    (c_occ, c_vir): (&Array2<f64>, &Array2<f64>),
    sp: &LocalizedSpaces,
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let of = |can: &Array2<f64>, loc: &Array2<f64>, what: &str| {
        let u = can.t().dot(&s_ao.dot(loc));
        // the Frobenius norm keeps a NaN, which a maximum would drop
        let dev = (u.t().dot(&u) - Array2::<f64>::eye(loc.ncols()))
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        if can.ncols() != loc.ncols() || dev.is_nan() || dev > 1e-6 {
            return Err(err(format!(
                "the localized {what} orbitals do not span the canonical ones (deviation \
                 {dev:.2e}): the reference belongs to another molecule or basis"
            )));
        }
        Ok(u)
    };
    Ok((
        of(c_occ, &sp.c_locc, "occupied")?,
        of(c_vir, &sp.c_vloc, "virtual")?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;
    use ndarray_linalg::Solve;

    const NO: usize = 3;
    const NV: usize = 5;
    const MEM: Place = Place {
        tier: Some(Tier::Memory),
        budget_bytes: None,
    };
    const DISK: Place = Place {
        tier: Some(Tier::Disk),
        budget_bytes: None,
    };

    fn wave(k: usize) -> f64 {
        (k as f64 * 1.37 + 0.4).sin()
    }

    fn fock(n: usize, e0: f64) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                e0 + 0.2 * i as f64
            } else {
                0.08 * wave(i + j + i * j)
            }
        })
    }

    fn system_data() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
        let b = Array2::from_shape_fn((40, NO * NV), |(p, x)| {
            0.1 * wave(p * 17 + x * 5 + p * x) / (1.0 + (x % NV) as f64)
        });
        (fock(NO, -1.4), fock(NV, 0.5), b)
    }

    /// A pattern that drops the pair (0, 2) and some virtuals.
    fn truncated() -> Arc<PairSystem> {
        let (f_oo, f_vv, _) = system_data();
        let pairs = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)];
        let dom = [
            vec![0, 1, 2, 3, 4],
            vec![1, 3],
            vec![0, 2, 3, 4],
            vec![0, 4],
            vec![1, 2, 3],
        ];
        PairSystem::from_pattern(f_oo, f_vv, Some(&pairs), Some(&dom), true, None).unwrap()
    }

    fn dense_integrals(b: &Array2<f64>) -> Array4<f64> {
        let g = b.t().dot(b);
        Array4::from_shape_fn((NO, NO, NV, NV), |(i, j, a, c)| g[(i * NV + a, j * NV + c)])
    }

    /// Both operands and the product are held in memory, wherever the
    /// operands live, and a budget without room for them is refused.
    #[test]
    fn a_ring_product_over_budget_is_refused() {
        let s = truncated();
        let (_, _, b) = system_data();
        let dense = dense_integrals(&b);
        let x = s.values_from_dense(dense.view(), DISK).unwrap();
        let bytes: usize = 8 * s.lens().iter().sum::<usize>();
        let under = |budget_bytes| Place {
            tier: Some(Tier::Disk),
            budget_bytes: Some(budget_bytes),
        };
        let refused = s.ring_product(&x, &x, under(2 * bytes));
        assert!(
            matches!(refused, Err(FerricError::MemoryExhausted(_))),
            "{refused:?}"
        );
        let roomy = s.ring_product(&x, &x, under(1 << 30)).unwrap();
        let unset = s.ring_product(&x, &x, DISK).unwrap();
        assert_eq!(roomy.to_dense(None).unwrap(), unset.to_dense(None).unwrap());
    }

    /// The pool has the pattern and the values on record already: a ring
    /// product is debited for what it adds alone.
    #[test]
    fn a_ring_product_debits_the_pool_for_new_allocations_alone() {
        use ferric_core::memory::pool::{install_global, MemoryPool};
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let (_, _, b) = system_data();
        let dense = dense_integrals(&b);
        let admitted = |capacity| {
            let pool = MemoryPool::with_capacity_bytes(capacity);
            install_global(pool.clone());
            let s = truncated();
            let _x = s.values_from_dense(dense.view(), MEM).unwrap();
            let held = pool.outstanding_bytes();
            let total: usize = s.lens().iter().sum();
            let scratch = ring_worker_bytes(s.rg.widest(), s.rg.occupied().count());
            let fits = s.admit_ring_product(None).map(drop);
            (held, 3 * 8 * total + scratch, fits)
        };
        let (held, new, roomy) = admitted(1 << 30);
        roomy.unwrap();
        admitted(held + new + 64).2.unwrap();
        let refused = admitted(held + new - 64).2;
        assert!(
            matches!(refused, Err(FerricError::MemoryExhausted(_))),
            "{refused:?}"
        );
    }

    /// A ring product waits for the one that is running: it is admitted
    /// against what that one leaves behind.
    #[test]
    fn concurrent_ring_products_run_one_at_a_time() {
        let s = truncated();
        let (_, _, b) = system_data();
        let dense = dense_integrals(&b);
        let x = s.values_from_dense(dense.view(), MEM).unwrap();
        let running = ring_product_gate().expect("a test thread is not a rayon worker");
        let (done, waiting) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(|| done.send(s.ring_product(&x, &x, MEM).map(drop)));
            let early = waiting.recv_timeout(std::time::Duration::from_millis(500));
            assert!(early.is_err(), "ran beside another product: {early:?}");
            drop(running);
            waiting.recv().unwrap().unwrap();
        });
    }

    /// The workers of an admitted ring product are those its budget holds,
    /// whatever the pool.
    #[test]
    fn a_ring_product_runs_on_the_workers_its_budget_holds() {
        let s = truncated();
        let scratch = ring_worker_bytes(s.rg.widest(), s.rg.occupied().count());
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        // the least budget: the plan with one worker
        let (mut lo, mut hi) = (0usize, 1usize << 30);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            match s.admit_ring_product(Some(mid)) {
                Ok(_) => hi = mid,
                Err(_) => lo = mid,
            }
        }
        for workers in [1, 3] {
            let budget = hi + (workers - 1) * scratch;
            let live = pool.install(|| {
                let (_, width) = s.admit_ring_product(Some(budget)).unwrap();
                width.live_workers("test", 1000)
            });
            assert_eq!(live, workers, "budget {budget}");
        }
    }

    /// The projected operator over the kept elements, built elementwise from
    /// the Fock blocks, and its LU solution.
    fn dense_solve(s: &PairSystem, rhs: &Array4<f64>) -> Array4<f64> {
        let mut idx = Vec::new();
        for (p, (i, j)) in s.pairs().into_iter().enumerate() {
            let (v, m) = (s.virtuals(p).unwrap(), s.mask(p).unwrap());
            for ((r, c), &k) in m.indexed_iter() {
                if k {
                    idx.push([i, j, v[r], v[c]]);
                }
            }
        }
        let d = |x: usize, y: usize| f64::from(u8::from(x == y));
        let a = Array2::from_shape_fn((idx.len(), idx.len()), |(x, y)| {
            let ([i, j, a, b], [k, l, c, e]) = (idx[x], idx[y]);
            d(i, k) * d(j, l) * (s.rg.f_vv[(a, c)] * d(b, e) + s.rg.f_vv[(b, e)] * d(a, c))
                - d(a, c) * d(b, e) * (s.f_oo[(i, k)] * d(j, l) + s.f_oo[(j, l)] * d(i, k))
        });
        let b: Array1<f64> = idx.iter().map(|&x| rhs[x]).collect();
        let t = a.solve(&b).unwrap();
        let mut out = Array4::zeros((NO, NO, NV, NV));
        for (&x, &v) in idx.iter().zip(&t) {
            out[x] = v;
        }
        out
    }

    fn worst(a: &Array4<f64>, b: &Array4<f64>) -> f64 {
        (a - b).iter().fold(0.0, |m, x| m.max(x.abs()))
    }

    #[test]
    fn blocks_swap_dot_and_combination_match_dense() {
        let (f_oo, f_vv, b) = system_data();
        let full = PairSystem::from_pattern(f_oo, f_vv, None, None, false, None).unwrap();
        assert_eq!(full.n_kept(), (NO * NV).pow(2));
        for s in [full, truncated()] {
            let g = dense_integrals(&b);
            let on = s.values_from_dense(g.view(), MEM).unwrap();
            let j = s.values_from_factor(b.view(), MEM).unwrap();
            let gp = on.to_dense(None).unwrap();
            assert!(worst(&j.to_dense(None).unwrap(), &gp) < 1e-14);
            let k = j.swap(MEM).unwrap();
            let kd = gp.view().permuted_axes([0, 1, 3, 2]).to_owned();
            assert!(worst(&k.to_dense(None).unwrap(), &kd) < 1e-14);
            assert!((j.dot(&k).unwrap() - (&gp * &kd).sum()).abs() < 1e-13);
            let c = s.combine(&[(2.0, &j), (-1.0, &k)], MEM).unwrap();
            assert!(worst(&c.to_dense(None).unwrap(), &(2.0 * &gp - &kd)) < 1e-14);
        }
    }

    /// A smooth cutoff solves the dense `(w A w + (1 − w²) D) y = w b` with
    /// `t = w y`, `w` from [`Cutoff::weight`] on the integrals: on both tiers with
    /// the same bits. The product undoes the solve.
    #[test]
    fn a_smooth_cutoff_is_the_dense_weighted_solution() {
        let (f_oo, f_vv, b) = system_data();
        let g = dense_integrals(&b);
        let top = g.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let cut = Cutoff {
            eps: 0.2 * top,
            ratio: 8.0,
        };
        let w = Array4::from_shape_fn(g.dim(), |(i, j, a, c)| {
            cut.weight(g[[i, j, a, c]], g[[i, j, c, a]])
        });
        let kept: Vec<[usize; 4]> = w
            .indexed_iter()
            .filter(|&(_, &w)| w > crate::cutoff::WEIGHT_FLOOR)
            .map(|((i, j, a, c), _)| [i, j, a, c])
            .collect();
        let partial = kept.iter().filter(|&&x| w[x] < 1.0).count();
        assert!(partial > 3 && kept.len() < w.len(), "vacuous: {partial}");

        let d = |x: usize, y: usize| f64::from(u8::from(x == y));
        let op = Array2::from_shape_fn((kept.len(), kept.len()), |(x, y)| {
            let ([i, j, a, b], [k, l, c, e]) = (kept[x], kept[y]);
            let bare = d(i, k) * d(j, l) * (f_vv[(a, c)] * d(b, e) + f_vv[(b, e)] * d(a, c))
                - d(a, c) * d(b, e) * (f_oo[(i, k)] * d(j, l) + f_oo[(j, l)] * d(i, k));
            let den = f_vv[(a, a)] + f_vv[(b, b)] - f_oo[(i, i)] - f_oo[(j, j)];
            let (wx, wy) = (w[kept[x]], w[kept[y]]);
            wx * bare * wy + if x == y { (1.0 - wx * wx) * den } else { 0.0 }
        });
        let rhs: Array1<f64> = kept.iter().map(|&x| w[x] * g[x]).collect();
        let y = op.solve(&rhs).unwrap();
        let mut want = Array4::zeros(g.dim());
        for (&x, &y) in kept.iter().zip(&y) {
            want[x] = w[x] * y;
        }

        let s = PairSystem::from_factor(b.view(), f_oo.clone(), f_vv.clone(), cut, None).unwrap();
        assert_eq!(s.n_kept(), kept.len());
        let solved = |at: Place| {
            let j = s.values_from_factor(b.view(), at).unwrap();
            let (t, info) = s.solve(&j, 1e-13, 200, at).unwrap();
            assert!(info.converged, "{info:?}");
            let back = s.matvec(&t, at).unwrap();
            let left = s.combine(&[(1.0, &back), (-1.0, &j)], at).unwrap();
            assert!(left.dot(&left).unwrap() < 1e-22 * j.dot(&j).unwrap());
            t.to_dense(None).unwrap()
        };
        let t = solved(MEM);
        assert!(worst(&t, &want) < 1e-11, "{:.2e}", worst(&t, &want));
        assert_eq!(t, solved(DISK));
        // the sharp mask at the same threshold is another energy
        let sharp = PairSystem::from_factor(b.view(), f_oo, f_vv, cut.eps, None).unwrap();
        let j = sharp.values_from_factor(b.view(), MEM).unwrap();
        let (hard, _) = sharp.solve(&j, 1e-13, 200, MEM).unwrap();
        assert!(worst(&hard.to_dense(None).unwrap(), &want) > 1e-6);
    }

    /// The truncated solution is the Galerkin one: the LU solution of the
    /// operator restricted to the kept elements. The right-hand side has
    /// neither swap nor pair symmetry.
    #[test]
    fn solve_is_the_projected_dense_solution_for_any_rhs() {
        let (f_oo, f_vv, _) = system_data();
        let full = PairSystem::from_pattern(f_oo, f_vv, None, None, false, None).unwrap();
        let raw = Array4::from_shape_fn((NO, NO, NV, NV), |(i, j, a, b)| {
            wave(i * 101 + j * 37 + a * 11 + b * 3)
        });
        let mut answers = Vec::new();
        for s in [full, truncated()] {
            let rhs = s.values_from_dense(raw.view(), MEM).unwrap();
            let (t, info) = s.solve(&rhs, 1e-13, 200, MEM).unwrap();
            assert!(info.converged && info.iterations > 1, "{info:?}");
            let t = t.to_dense(None).unwrap();
            let want = dense_solve(&s, &raw);
            assert!(worst(&t, &want) < 1e-11, "{:.2e}", worst(&t, &want));
            answers.push(want);
        }
        // the truncation is not vacuous
        assert!(worst(&answers[0], &answers[1]) > 1e-2);
    }

    #[test]
    fn matvec_undoes_the_solve_and_tiers_agree_bitwise() {
        let s = truncated();
        let (_, _, b) = system_data();
        let bits = |x: &PairValues| -> Vec<u64> {
            let d = x.to_dense(None).unwrap();
            d.iter().map(|v| v.to_bits()).collect()
        };
        let run = |at: Place| {
            let j = s.values_from_factor(b.view(), at).unwrap();
            let k = j.swap(at).unwrap();
            let r = s.combine(&[(2.0, &j), (-0.7, &k)], at).unwrap();
            let (t, info) = s.solve(&r, 1e-12, 100, at).unwrap();
            let back = s.matvec(&t, at).unwrap();
            for x in [&j, &k, &r, &t, &back] {
                assert_eq!(Some(x.tier()), at.tier);
            }
            let left = s.combine(&[(1.0, &back), (-1.0, &r)], at).unwrap();
            assert!(left.dot(&left).unwrap() < 1e-22 * r.dot(&r).unwrap());
            let e = t.dot(&j).unwrap();
            (bits(&t), bits(&back), e.to_bits(), info.iterations)
        };
        assert_eq!(run(MEM), run(DISK));
        // nothing is counted as held once the values are gone
        assert_eq!(s.live.load(Ordering::Relaxed), 0);
    }

    /// On disk each operation reads and writes whole panels. Catches: a read or
    /// a write per pair block coming back.
    #[test]
    fn values_on_disk_move_a_panel_per_call() {
        use ferric_tensors::store::trace::record_io;
        let (f_oo, f_vv, b) = system_data();
        let s = PairSystem::from_pattern(f_oo, f_vv, None, None, false, None).unwrap();
        let (np, blocks) = (s.panels().len() as u64, s.pairs().len() as u64);
        assert!(np < blocks, "vacuous: {np} panels of {blocks} blocks");
        let calls = |f: &dyn Fn() -> PairValues| {
            let ((), files) = record_io(|| drop(f()));
            let own = files.last().expect("the values' file").calls;
            (own.reads, own.writes)
        };
        let j = s.values_from_factor(b.view(), DISK).unwrap();
        let k = j.swap(DISK).unwrap();
        assert_eq!(calls(&|| j.swap(DISK).unwrap()), (0, np));
        let sum = || s.combine(&[(2.0, &j), (-1.0, &k)], DISK).unwrap();
        assert_eq!(calls(&sum), (0, np));
        assert_eq!(calls(&|| s.project(&j, DISK).unwrap()), (0, np));
        assert_eq!(calls(&|| s.matvec(&j, DISK).unwrap()), (0, np));
        // reading: a dot product, all blocks at once, the dense array, a
        // threshold over the pairs i <= j
        let read = || {
            let x = sum();
            x.dot(&k).unwrap();
            x.blocks().unwrap();
            x.to_dense(None).unwrap();
            s.with_threshold(&j, 1e-3).unwrap();
            x
        };
        let whole = Passes::over(s.lens(), Tier::Disk.into()).panels.len() as u64;
        assert_eq!(calls(&read), (2 * np + whole, np));
        let j_io = || {
            let x = s.values_from_factor(b.view(), DISK).unwrap();
            s.project(&x, MEM).unwrap();
            s.with_threshold(&x, 1e-3).unwrap();
            x
        };
        let (reads, writes) = calls(&j_io);
        assert!(reads <= 4 * np, "{reads} reads for {np} panels");
        // the pairs of one occupied and their mirrors are made, and lie, together
        assert!(writes <= NO as u64, "{writes} writes");
    }

    #[test]
    fn thresholds_agree_and_projection_moves_values_between_patterns() {
        let (f_oo, f_vv, b) = system_data();
        let eps = 2e-3;
        let all = PairSystem::from_factor(b.view(), f_oo.clone(), f_vv.clone(), 0.0, None).unwrap();
        let cut = PairSystem::from_factor(b.view(), f_oo, f_vv, eps, None).unwrap();
        assert!(0 < cut.n_kept() && cut.n_kept() < all.n_kept());
        let j = all.values_from_factor(b.view(), MEM).unwrap();
        let again = all.with_threshold(&j, eps).unwrap();
        assert_eq!(again.pairs(), cut.pairs());
        for p in 0..cut.pairs().len() {
            assert_eq!(again.virtuals(p), cut.virtuals(p));
            assert_eq!(again.mask(p), cut.mask(p));
        }
        let moved = cut.project(&j, MEM).unwrap().to_dense(None).unwrap();
        let direct = cut.values_from_factor(b.view(), MEM).unwrap();
        assert!(worst(&moved, &direct.to_dense(None).unwrap()) < 1e-14);
        // values of one system are refused by another
        assert!(cut.solve(&j, 1e-8, 10, MEM).is_err());
        assert!(direct.dot(&j).is_err());
    }

    /// Integrals and what is made of them have no odd part, to the bit, so each
    /// product and solve takes one block per pair. Values without the symmetry
    /// have one, and the product is still the operator.
    #[test]
    fn only_values_without_the_symmetry_have_an_odd_part() {
        let (_, _, b) = system_data();
        let s = truncated();
        let odd = |x: &PairValues| split(&s.rg, x.blocks().unwrap()).unwrap().1.is_some();
        let j = s.values_from_factor(b.view(), MEM).unwrap();
        let (y, info) = s.solve(&j, 1e-12, 100, MEM).unwrap();
        assert_eq!(info.path, MatvecPath::Halved);
        for x in [&j, &j.swap(MEM).unwrap(), &y, &s.matvec(&y, MEM).unwrap()] {
            assert!(!odd(x));
        }
        let raw = Array4::from_shape_fn((NO, NO, NV, NV), |(i, j, a, b)| {
            wave(i * 101 + j * 37 + a * 11 + b * 3)
        });
        let raw = s.values_from_dense(raw.view(), MEM).unwrap();
        assert!(odd(&raw));
        // A (A^-1 raw) = raw, with A^-1 from the dense operator
        let x = dense_solve(&s, &raw.to_dense(None).unwrap());
        let x = s.values_from_dense(x.view(), MEM).unwrap();
        let back = s.matvec(&x, MEM).unwrap().to_dense(None).unwrap();
        assert!(worst(&back, &raw.to_dense(None).unwrap()) < 1e-12);
    }

    /// The two parts together stay below the tolerance of the whole, whichever is
    /// solved. Catches: a part dropped without tightening the other, and both
    /// solved to the full tolerance.
    #[test]
    fn the_parts_share_the_tolerance() {
        let rtol = 1e-3;
        for n in [
            [1.0, 0.0],
            [1.0, 4e-4],
            [1.0, 0.3],
            [2e-4, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ] {
            let of = part_tolerances(n, rtol);
            let left = |k: usize| n[k] * of[k].unwrap_or(1.0);
            assert!(
                left(0).hypot(left(1)) <= rtol * n[0].hypot(n[1]) * (1.0 + 1e-12),
                "{n:?}"
            );
            assert!(of.iter().flatten().all(|x| *x <= 1.0), "{n:?}: {of:?}");
        }
        assert_eq!(part_tolerances([1.0, 0.0], rtol), [Some(rtol), None]);
        assert!(part_tolerances([1.0, 4e-4], rtol)[0].unwrap() < rtol);
        assert!(part_tolerances([1.0, 0.3], rtol)
            .iter()
            .all(Option::is_some));
    }

    #[test]
    fn bad_patterns_and_fock_blocks_are_refused() {
        let (f_oo, f_vv, b) = system_data();
        let make = |pairs: &[(usize, usize)], dom: Option<&[Vec<usize>]>| {
            PairSystem::from_pattern(f_oo.clone(), f_vv.clone(), Some(pairs), dom, false, None)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        assert!(make(&[(0, 0), (0, 1)], None).contains("mirror (1, 0)"));
        let uneven = [vec![0, 1], vec![0, 2]];
        assert!(make(&[(0, 1), (1, 0)], Some(&uneven)).contains("different virtuals"));
        assert!(make(&[(0, 0), (0, 0)], None).contains("twice"));
        assert!(make(&[(0, NO)], None).contains("out of range"));
        assert!(make(&[(0, 0)], Some(&[vec![2, 1]])).contains("strictly increasing"));
        assert!(make(&[(0, 0)], Some(&[vec![]])).contains("no virtuals"));
        assert!(make(&[(0, 0)], Some(&uneven)).contains("2 virtual lists for 1 pairs"));
        assert!(make(&[], None).contains("keeps no pair"));
        let none = PairSystem::from_factor(b.view(), f_oo.clone(), f_vv.clone(), 1e3, None);
        let Err(e) = none else {
            panic!("a pattern of nothing");
        };
        let msg = e.to_string();
        assert!(msg.contains("eps = 1000 keeps no pair"), "{msg}");
        let refused = |o: Array2<f64>, v: Array2<f64>| {
            PairSystem::from_factor(b.view(), o, v, 0.0, None).is_err()
        };
        assert!(refused(f_vv.clone(), f_vv.clone()));
        assert!(refused(fock(NO, 3.0), f_vv.clone()));
        let mut skew = f_oo.clone();
        skew[(0, 1)] += 0.1;
        assert!(refused(skew, f_vv.clone()));
        assert!(!refused(f_oo.clone(), f_vv.clone()));
    }
}
