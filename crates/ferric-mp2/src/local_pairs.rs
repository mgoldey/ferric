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
//! are checked when the system is built. The solve itself needs neither: it
//! needs `F` symmetric with a gap, which is checked too.
//!
//! ## A cutoff without a jump
//!
//! A pattern decided by a threshold changes discontinuously along a geometry
//! path, and so does the energy. [`PairSystem::switch_weights`] gives each
//! element a weight `w` that falls smoothly to 0 at the threshold, and
//! [`PairSystem::solve_switched`] solves `(w A w + (1 − w²) D) y = w b`. An
//! element with `w = 0` is decoupled there, so it leaves the pattern without a
//! step. `w y` are the amplitudes.
//!
//! ## Storage
//!
//! Tier, panels and batches depend on the pattern and the budget only, and
//! every inner product is a sum in pair order of per-pair sums, so the memory
//! and the disk tier give the same bits. On disk a panel of blocks is one read
//! or one write, never one per block.

use crate::lmp2_amplitude::{
    assemble_ragged_on_factor, check_eps, gram_tasks, operator_lambda_min_lower_bound, whiten_b,
    with_pair_grams, LocalizedSpaces,
};
use crate::local_memory::{
    check_basis_planes, count_dressed_factor, decide_local_stores, exact_ragged_bytes,
    local_storage_policy, LocalShapes,
};
use crate::ragged::{
    apply_pattern, block_lens, block_views, check_swap_closed, close_switched, gather_into,
    kept_fraction, lanczos_kappa, matvec_indexed_from, pair_block_from_g_cand,
    pair_blocks_with_gate, pair_index_of, pcg_panels, product_room, read_all_blocks,
    solve_ragged_switched_stored, write_blocks, MatvecPath, PairBlock, Passes, Ragged,
};
use ferric_core::memory::plan::{Lifetime, MemoryPlan};
use ferric_core::memory::pool::{count_global, Reservation};
use ferric_core::memory::resolve_budget_bytes;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{RaggedStore, StoragePolicy, StoreWant, Tier};
use ndarray::{Array2, Array4, ArrayView2, ArrayView4};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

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

/// A ragged pair pattern with its localized Fock data (see the module docs).
#[derive(Debug)]
pub struct PairSystem {
    /// The pattern, `fvv` blocks and denominators; every `j_blk` is empty.
    rg: Ragged,
    f_oo: Array2<f64>,
    f_vv: Array2<f64>,
    /// Position of each ordered pair.
    index: HashMap<(usize, usize), usize>,
    /// Position of each pair's mirror `(j, i)` (itself for `i = j`).
    mirror: Vec<usize>,
    /// Bytes of the values of this system held in memory.
    live: Arc<AtomicUsize>,
    /// The pool charge of `rg`.
    _charge: Reservation,
}

/// What a [`PairSystem::solve`] did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairSolveInfo {
    /// Whether `relres < rtol` was reached.
    pub converged: bool,
    /// PCG iterations (one matvec each).
    pub iterations: usize,
    /// Recursive relative residual `‖r‖ / ‖P b‖`.
    pub relres: f64,
    /// Lanczos lower bound on the preconditioned condition number (NaN when
    /// no iteration ran).
    pub kappa: f64,
    /// Multiply-adds of one matvec, averaged over the iterations.
    pub flops_per_matvec: u64,
    /// The matvec the budget admitted (the same result either way).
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
        let scale = f.iter().fold(1.0f64, |s, x| s.max(x.abs()));
        let asym = f
            .iter()
            .zip(f.t().iter())
            .fold(0.0f64, |s, (x, y)| s.max((x - y).abs()));
        if asym > 1e-8 * scale {
            return Err(err(format!(
                "{what} is not symmetric (max |F - F^T| = {asym:.2e}); the solver needs a \
                 symmetric positive definite operator"
            )));
        }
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

impl PairSystem {
    /// Check the closures of the pattern and take it, dropping its integrals.
    fn from_ragged(
        mut rg: Ragged,
        f_oo: Array2<f64>,
        f_vv: Array2<f64>,
    ) -> Result<Arc<Self>, FerricError> {
        if rg.pairs.is_empty() {
            return Err(err("the pattern keeps no pair"));
        }
        check_swap_closed(&rg).map_err(err)?;
        let index = pair_index_of(&rg);
        let mirror_of = |pb: &PairBlock| {
            let Some(&q) = index.get(&(pb.j, pb.i)) else {
                return Err(err(format!(
                    "the pattern is not closed: pair ({}, {}) is kept but its mirror ({}, {}) \
                     is not",
                    pb.i, pb.j, pb.j, pb.i
                )));
            };
            let m = &rg.pairs[q];
            // each mask is symmetric, so the mirror's transpose is itself
            if m.da != pb.da || m.pat != pb.pat {
                return Err(err(format!(
                    "the pattern is not closed: pairs ({}, {}) and ({}, {}) keep different \
                     virtuals",
                    pb.i, pb.j, pb.j, pb.i
                )));
            }
            Ok(q)
        };
        let mirror: Vec<usize> = rg.pairs.iter().map(mirror_of).collect::<Result<_, _>>()?;
        let mut _charge = count_global("pair pattern and Fock blocks", rg.heap_bytes());
        for pb in &mut rg.pairs {
            pb.j_blk = Array2::zeros((0, 0));
        }
        _charge.shrink_to(rg.heap_bytes());
        Ok(Arc::new(Self {
            rg,
            f_oo,
            f_vv,
            index,
            mirror,
            live: Arc::new(AtomicUsize::new(0)),
            _charge,
        }))
    }

    /// The pattern the local drivers use at threshold `eps`: `(i, j, a, b)` is
    /// kept iff `|(ia|jb)| > eps` or `|(ib|ja)| > eps`, for the integrals of
    /// the dressed factor `b` `(rows, no·nv)` (every element at `eps = 0`).
    pub fn from_factor(
        b: ArrayView2<'_, f64>,
        f_oo: Array2<f64>,
        f_vv: Array2<f64>,
        eps: f64,
        budget: Option<usize>,
    ) -> Result<Arc<Self>, FerricError> {
        check_eps("local pairs: eps", eps).map_err(err)?;
        check_fock(&f_oo, &f_vv)?;
        if eps == 0.0 {
            let need = exact_ragged_bytes(f_oo.nrows(), f_vv.nrows());
            within_budget("the complete pair pattern (eps = 0)", need, budget)?;
        }
        let rg = assemble_ragged_on_factor(b, (&f_oo, &f_vv), eps)?;
        Self::from_ragged(rg, f_oo, f_vv)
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
        let mut domains: BTreeMap<(usize, usize), &[usize]> = BTreeMap::new();
        for (k, &(i, j)) in pairs.iter().enumerate() {
            let dom = virtuals.map_or(all.as_slice(), |v| v[k].as_slice());
            check_pair((i, j), dom, (no, nv))?;
            if domains.insert((i, j), dom).is_some() {
                return Err(err(format!("pair ({i}, {j}) is listed twice")));
            }
        }
        if add_mirrors {
            for (k, &(i, j)) in pairs.iter().enumerate() {
                let dom = virtuals.map_or(all.as_slice(), |v| v[k].as_slice());
                domains.entry((j, i)).or_insert(dom);
            }
        }
        // three |D|² f64 planes, the mask and the four index vectors
        let bytes = |d: &[usize]| 25 * d.len() * d.len() + 16 * (d.len() + nv);
        let need: usize = domains.values().map(|d| bytes(d)).sum();
        within_budget("the pair pattern and its Fock blocks", need, budget)?;
        let mut order: Vec<((usize, usize), &[usize])> = domains.into_iter().collect();
        order.sort_by_key(|&((i, j), _)| (i.min(j), i.max(j), i > j));
        let (fo, fv) = (diagonal(&f_oo), diagonal(&f_vv));
        let blocks: Vec<Option<PairBlock>> = order
            .par_iter()
            .map(|&((i, j), dom)| {
                // eps = 0 keeps the whole square whatever the values
                let none = Array2::zeros((dom.len(), dom.len()));
                let mut pb = pair_block_from_g_cand(i, j, &none, dom, nv, &f_vv, &fo, &fv, 0.0)?;
                pb.j_blk = Array2::zeros((0, 0));
                Some(pb)
            })
            .collect();
        let rg = Ragged::from_pairs(blocks.into_iter().flatten().collect());
        Self::from_ragged(rg, f_oo, f_vv)
    }

    /// The part of this pattern the Eq-8 test keeps for the values `x` at
    /// `eps` (`|x_ij[a,b]| > eps` or `|x_ij[b,a]| > eps`; at `eps = 0` the
    /// whole virtual square of each pair): the pattern of any combination of
    /// operators, e.g. a difference with no factor of its own. `x` must have
    /// the pair symmetry `x_ji = x_ijᵀ`; the blocks `i ≤ j` are read.
    pub fn with_threshold(
        self: &Arc<Self>,
        x: &PairValues,
        eps: f64,
    ) -> Result<Arc<Self>, FerricError> {
        check_eps("local pairs: eps", eps).map_err(err)?;
        self.check_own(x)?;
        let (fo, fv) = (diagonal(&self.f_oo), diagonal(&self.f_vv));
        let unique = self.unique();
        let at: Vec<usize> = unique.iter().map(|k| self.index[k]).collect();
        let blocks: Vec<Vec<PairBlock>> = x.map_blocks(&at, |k, g| {
            let ((i, j), dom) = (unique[k], &self.rg.pairs[at[k]].da);
            pair_blocks_with_gate(
                i,
                j,
                &g.to_owned(),
                None,
                dom,
                fv.len(),
                &self.f_vv,
                &fo,
                &fv,
                eps,
            )
        })?;
        let rg = Ragged::from_pairs(blocks.into_iter().flatten().collect());
        Self::from_ragged(rg, self.f_oo.clone(), self.f_vv.clone())
    }

    /// The kept pairs `i ≤ j`, ascending.
    fn unique(&self) -> Vec<(usize, usize)> {
        let mut u: Vec<_> = self.index.keys().filter(|p| p.0 <= p.1).copied().collect();
        u.sort_unstable();
        u
    }

    /// The pattern as the solver takes it, without integrals: for the byte
    /// counts of [`crate::ragged`].
    pub fn ragged(&self) -> &Ragged {
        &self.rg
    }

    /// Occupied orbitals.
    pub fn n_occ(&self) -> usize {
        self.f_oo.nrows()
    }

    /// Virtual orbitals.
    pub fn n_vir(&self) -> usize {
        self.f_vv.nrows()
    }

    /// The ordered pairs, in block order.
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        self.rg.pairs.iter().map(|pb| (pb.i, pb.j)).collect()
    }

    /// The virtuals of block `p`, or `None` past the last block.
    pub fn virtuals(&self, p: usize) -> Option<&[usize]> {
        self.rg.pairs.get(p).map(|pb| pb.da.as_slice())
    }

    /// The element mask of block `p` (`n × n` over [`Self::virtuals`]).
    pub fn mask(&self, p: usize) -> Option<Array2<bool>> {
        let pb = self.rg.pairs.get(p)?;
        Array2::from_shape_vec((pb.da.len(), pb.db.len()), pb.pat.clone()).ok()
    }

    /// Retained elements over all blocks.
    pub fn n_kept(&self) -> usize {
        let kept = |pb: &PairBlock| pb.pat.iter().filter(|&&k| k).count();
        self.rg.pairs.iter().map(kept).sum()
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
        let lens = block_lens(&self.rg.pairs);
        let panel = pcg_panels(&self.rg)
            .iter()
            .map(|&(p0, p1)| lens[p0..p1].iter().sum::<usize>())
            .max()
            .unwrap_or(0);
        let budget = resolve_budget_bytes(at.budget_bytes);
        let mut plan = MemoryPlan::with_budget_bytes(budget, "local pair values");
        let held = self.live.load(Ordering::Relaxed);
        plan.reserve(
            "pair pattern and Fock blocks",
            self.rg.heap_bytes() / 8,
            Lifetime::Resident,
        );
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
        let lens = block_lens(&self.rg.pairs);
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
        for (p0, p1) in pcg_panels(&self.rg) {
            let mut blocks = make((p0, p1), &mut buf)?;
            blocks
                .par_iter_mut()
                .zip(&self.rg.pairs[p0..p1])
                .for_each(|(x, pb)| apply_pattern(x, &pb.pat, pb.db.len()));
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
        let dom = |k: &(usize, usize)| self.rg.pairs[self.index[k]].da.as_slice();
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
            let made: Vec<Vec<(usize, Array2<f64>)>> = tasks[t0..t1]
                .par_iter()
                .map(|blk| {
                    let cands: Vec<&[usize]> = blk.iter().map(dom).collect();
                    with_pair_grams(b, blk, &cands, nv, 1.0, |k, cand, gram| {
                        let p = self.index[&k];
                        let mut g = gram.on_candidates(cand, 1.0);
                        apply_pattern(&mut g, &self.rg.pairs[p].pat, cand.len());
                        (p, g)
                    })
                })
                .collect();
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
                let q = self.mirror[p];
                let mirrored = (q != p).then(|| (q, g.t().to_owned()));
                std::iter::once((p, g)).chain(mirrored)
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

    /// [`Self::values_of_operator`] for an `op` with a positive metric.
    fn values_in_own_metric(
        self: &Arc<Self>,
        basis: (&PreparedBasis, &PreparedBasis),
        op: Operator,
        coeffs: (&Array2<f64>, &Array2<f64>),
        at: Place,
    ) -> Result<PairValues, FerricError> {
        let _charge = count_dressed_factor(basis.1.nbasis(), self.n_occ() * self.n_vir());
        let b = dressed_local_factor(basis, op, coeffs, at.budget_bytes)?;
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
            let of = |pb: &PairBlock| {
                Array2::from_shape_fn((pb.da.len(), pb.db.len()), |(r, c)| {
                    x[[pb.i, pb.j, pb.da[r], pb.db[c]]]
                })
            };
            Ok(self.rg.pairs[p0..p1].par_iter().map(of).collect())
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
            project_panel(x, &self.rg.pairs[p0..p1], buf)
        })
    }

    /// The weights `w = s(ln(g/eps) / ln(ratio))` of a smooth cutoff on the
    /// values `x`: `g` the root mean square of `x_ij[a,b]` and `x_ij[b,a]`, `s`
    /// the smoothstep `u³(10 − 15u + 6u²)` clamped to `[0, 1]`. So `w = 0` where
    /// `g ≤ eps`, `w = 1` where `g ≥ ratio·eps`, and `w` has two continuous
    /// derivatives in between. The Eq-8 pattern of `x` at the same `eps` holds
    /// every element with `w > 0`. `w` is closed under the swap; it is closed
    /// under the pair mirror when `x` is.
    pub fn switch_weights(
        self: &Arc<Self>,
        x: &PairValues,
        eps: f64,
        ratio: f64,
        at: Place,
    ) -> Result<PairValues, FerricError> {
        self.check_own(x)?;
        check_eps("local pairs: eps", eps).map_err(err)?;
        if eps == 0.0 || !(ratio > 1.0 && ratio.is_finite()) {
            return Err(err(format!(
                "a smooth cutoff needs eps > 0 and a finite ratio > 1, got {eps} and {ratio}"
            )));
        }
        let width = ratio.ln();
        let weight = |x: f64, y: f64| {
            let g = (0.5 * (x * x + y * y)).sqrt();
            let u = ((g / eps).ln() / width).clamp(0.0, 1.0);
            // rounding must not carry a weight past 1
            (u * u * u * (10.0 + u * (6.0 * u - 15.0))).min(1.0)
        };
        self.fill("switch weights", at, |panel, buf| {
            x.with_blocks(panel, buf, |b| {
                let of = |b: &ArrayView2<'_, f64>| {
                    Array2::from_shape_fn(b.dim(), |(r, c)| weight(b[(r, c)], b[(c, r)]))
                };
                b.par_iter().map(of).collect()
            })
        })
    }

    /// `P A x` (the module docs' operator).
    pub fn matvec(self: &Arc<Self>, x: &PairValues, at: Place) -> Result<PairValues, FerricError> {
        self.matvec_switched(x, None, at)
    }

    /// `(w A w + (1 − w²) D) x`, the operator of [`Self::solve_switched`];
    /// without weights [`Self::matvec`].
    pub fn matvec_switched(
        self: &Arc<Self>,
        x: &PairValues,
        w: Option<&PairValues>,
        at: Place,
    ) -> Result<PairValues, FerricError> {
        self.check_own(x)?;
        let left =
            resolve_budget_bytes(at.budget_bytes).saturating_sub(self.live.load(Ordering::Relaxed));
        let (_charge, panels) = product_room(&self.rg, 1 + 2 * w.iter().len(), left);
        let x = x.blocks()?;
        let w = self.weight_blocks(w)?;
        let scaled: Option<Vec<Array2<f64>>> = w
            .as_ref()
            .map(|w| w.par_iter().zip(&x).map(|(w, x)| w * x).collect());
        let t = scaled.as_ref().unwrap_or(&x);
        let mut out = self.blank("A x", at)?;
        let mut buf = Vec::new();
        for (p0, p1) in panels {
            let mut ax = vec![Array2::zeros((0, 0)); p1 - p0];
            matvec_indexed_from(&self.rg, &self.f_oo, t, p0, &mut ax, &mut 0);
            if let Some(w) = &w {
                close_switched(&self.rg, w, &x, p0, &mut ax);
            }
            write_blocks(&mut out.store, p0, &ax, &mut buf)?;
        }
        out.store.finish_writes()?;
        Ok(out)
    }

    /// The blocks of the weights `w`, checked to be weights.
    fn weight_blocks(
        &self,
        w: Option<&PairValues>,
    ) -> Result<Option<Vec<Array2<f64>>>, FerricError> {
        let Some(w) = w else { return Ok(None) };
        self.check_own(w)?;
        let blocks = w.blocks()?;
        let ok = |b: &Array2<f64>| b.iter().all(|x| (0.0..=1.0).contains(x));
        if !blocks.par_iter().all(ok) {
            return Err(err("switch weights must lie in [0, 1]"));
        }
        Ok(Some(blocks))
    }

    /// `t` with `P A P t = rhs`, by the drivers' denominator-preconditioned CG
    /// to `‖r‖ < rtol ‖rhs‖`. `rhs` may have any symmetry or none. Running out
    /// of `max_iter` is not an error: read [`PairSolveInfo::converged`].
    pub fn solve(
        self: &Arc<Self>,
        rhs: &PairValues,
        rtol: f64,
        max_iter: usize,
        at: Place,
    ) -> Result<(PairValues, PairSolveInfo), FerricError> {
        self.solve_switched(rhs, None, (rtol, max_iter), at)
    }

    /// `y` with `(w A w + (1 − w²) D) y = rhs`, `D` the denominators and `w` the
    /// element weights of a smooth cutoff ([`Self::switch_weights`]), by the CG
    /// of [`Self::solve`]. With `rhs = w b` the amplitudes are `w y`, and
    /// `⟨w y, b⟩ = ⟨y, rhs⟩`. No weights is [`Self::solve`], and `w = 1`
    /// everywhere gives it bit for bit.
    pub fn solve_switched(
        self: &Arc<Self>,
        rhs: &PairValues,
        w: Option<&PairValues>,
        (rtol, max_iter): (f64, usize),
        at: Place,
    ) -> Result<(PairValues, PairSolveInfo), FerricError> {
        self.check_own(rhs)?;
        let w = self.weight_blocks(w)?;
        if !(rtol > 0.0 && rtol.is_finite()) || max_iter == 0 {
            return Err(err(format!(
                "rtol must be positive and finite and max_iter at least 1, got {rtol} and \
                 {max_iter}"
            )));
        }
        if at.tier == Some(Tier::Recompute) {
            return Err(err("the solver keeps its vectors in memory or on disk"));
        }
        let budget =
            resolve_budget_bytes(at.budget_bytes).saturating_sub(self.live.load(Ordering::Relaxed));
        let (s, path) = {
            let b = solve_ragged_switched_stored(
                &self.rg,
                &self.f_oo,
                (rhs.blocks()?, w.as_deref()),
                rtol,
                max_iter,
                budget,
                at.tier,
            )?;
            (b.solve, b.decision.path)
        };
        let info = PairSolveInfo {
            converged: s.converged,
            iterations: s.iterations,
            relres: s.relres,
            kappa: lanczos_kappa(&s.trace),
            flops_per_matvec: s.flops_per_matvec,
            path,
        };
        let mut out = self.blank("pair amplitudes", at)?;
        let mut buf = Vec::new();
        for (p0, p1) in pcg_panels(&self.rg) {
            write_blocks(&mut out.store, p0, &s.t[p0..p1], &mut buf)?;
        }
        out.store.finish_writes()?;
        Ok((out, info))
    }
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
            f(&block_views(v, &self.sys.rg.pairs[p0..p1]))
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
        let rg = &self.sys.rg;
        read_all_blocks(&self.store, rg, &Passes::at(rg, Tier::Disk.into()))
    }

    /// `y_ij[a, b] = x_ij[b, a]`: the exchange integrals `(ib|ja)` of `(ia|jb)`.
    pub fn swap(&self, at: Place) -> Result<PairValues, FerricError> {
        self.sys.fill("swapped pair values", at, |panel, buf| {
            self.with_blocks(panel, buf, |b| {
                b.par_iter().map(|b| b.t().to_owned()).collect()
            })
        })
    }

    /// `x_ij[a,b] w_ij[a,b]`, element by element.
    pub fn times(&self, w: &PairValues, at: Place) -> Result<PairValues, FerricError> {
        self.sys.check_own(w)?;
        self.sys.fill("weighted pair values", at, |panel, buf| {
            let mut out: Vec<Array2<f64>> =
                self.with_blocks(panel, buf, |b| b.par_iter().map(|b| b.to_owned()).collect())?;
            w.with_blocks(panel, buf, |w| {
                out.par_iter_mut().zip(w).for_each(|(x, w)| *x *= w);
            })?;
            Ok(out)
        })
    }

    /// `Σ x_ij[a,b] y_ij[a,b]` over the ordered pairs of the shared pattern,
    /// summed in pair order.
    pub fn dot(&self, other: &PairValues) -> Result<f64, FerricError> {
        self.sys.check_own(other)?;
        let mut per_block: Vec<f64> = Vec::with_capacity(self.store.rows());
        let (mut bx, mut by) = (Vec::new(), Vec::new());
        for panel in pcg_panels(&self.sys.rg) {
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
        for (p0, p1) in pcg_panels(&self.sys.rg) {
            self.with_blocks((p0, p1), &mut buf, |blocks| {
                for (x, pb) in blocks.iter().zip(&self.sys.rg.pairs[p0..p1]) {
                    for ((r, c), &v) in x.indexed_iter() {
                        out[[pb.i, pb.j, pb.da[r], pb.db[c]]] = v;
                    }
                }
            })?;
        }
        Ok(out)
    }
}

/// The values `x` on the blocks `dst` of another system: zero where `x` keeps
/// nothing.
fn project_panel(
    x: &PairValues,
    dst: &[PairBlock],
    buf: &mut Vec<f64>,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let from = &x.sys;
    let zeros = |pb: &PairBlock| Array2::zeros((pb.da.len(), pb.db.len()));
    let mut out: Vec<Array2<f64>> = dst.iter().map(zeros).collect();
    let (to, of): (Vec<usize>, Vec<usize>) = dst
        .iter()
        .enumerate()
        .filter_map(|(k, pb)| Some((k, *from.index.get(&(pb.i, pb.j))?)))
        .unzip();
    let moved = x.map_blocks_into(&of, buf, |n, b| {
        let (dst, src) = (&dst[to[n]], &from.rg.pairs[of[n]]);
        let mut block = zeros(dst);
        gather_into(&mut block, src, dst, 1.0, &b, &mut 0);
        block
    })?;
    for (k, block) in to.into_iter().zip(moved) {
        out[k] = block;
    }
    Ok(out)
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
    whiten_b(&v, &raw, op)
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
            d(i, k) * d(j, l) * (s.f_vv[(a, c)] * d(b, e) + s.f_vv[(b, e)] * d(a, c))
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

    /// The switched solve is the LU solution of `w A w + (1 − w²) D`, on both
    /// tiers with the same bits, and `w = 1` is the plain solve bit for bit.
    #[test]
    fn switched_solve_is_the_dense_solution_of_the_weighted_operator() {
        let (_, _, b) = system_data();
        let s = truncated();
        let j = s.values_from_factor(b.view(), MEM).unwrap();
        let jd = j.to_dense(None).unwrap();
        let top = jd.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let w = s.switch_weights(&j, 0.02 * top, 8.0, MEM).unwrap();
        let wd = w.to_dense(None).unwrap();
        let partial = wd.iter().filter(|&&w| w > 0.0 && w < 1.0).count();
        assert!(partial > 3, "vacuous: {partial} switched elements");

        // y column by column: the dense operator applied to unit vectors
        let kept: Vec<[usize; 4]> = (0..s.pairs().len())
            .flat_map(|p| {
                let ((i, j), v) = (s.pairs()[p], s.virtuals(p).unwrap().to_vec());
                let vals = v.clone();
                v.into_iter()
                    .flat_map(move |a| vals.clone().into_iter().map(move |c| [i, j, a, c]))
                    .collect::<Vec<_>>()
            })
            .collect();
        let d = |x: usize, y: usize| f64::from(u8::from(x == y));
        let op = Array2::from_shape_fn((kept.len(), kept.len()), |(x, y)| {
            let ([i, j, a, b], [k, l, c, e]) = (kept[x], kept[y]);
            let bare = d(i, k) * d(j, l) * (s.f_vv[(a, c)] * d(b, e) + s.f_vv[(b, e)] * d(a, c))
                - d(a, c) * d(b, e) * (s.f_oo[(i, k)] * d(j, l) + s.f_oo[(j, l)] * d(i, k));
            let den = s.f_vv[(a, a)] + s.f_vv[(b, b)] - s.f_oo[(i, i)] - s.f_oo[(j, j)];
            let (wx, wy) = (wd[kept[x]], wd[kept[y]]);
            wx * bare * wy + if x == y { (1.0 - wx * wx) * den } else { 0.0 }
        });
        let rhs = j.times(&w, MEM).unwrap();
        let rd = rhs.to_dense(None).unwrap();
        let want = op
            .solve(&kept.iter().map(|&x| rd[x]).collect::<Array1<f64>>())
            .unwrap();
        let bits = |at: Place, w: &PairValues| {
            let (y, info) = s.solve_switched(&rhs, Some(w), (1e-13, 200), at).unwrap();
            assert!(info.converged, "{info:?}");
            let back = s.matvec_switched(&y, Some(w), at).unwrap();
            let left = s.combine(&[(1.0, &back), (-1.0, &rhs)], at).unwrap();
            assert!(left.dot(&left).unwrap() < 1e-22 * rhs.dot(&rhs).unwrap());
            y.to_dense(None).unwrap()
        };
        let y = bits(MEM, &w);
        for (&x, &v) in kept.iter().zip(&want) {
            assert!((y[x] - v).abs() < 1e-11, "{x:?}: {} against {v}", y[x]);
        }
        assert_eq!(y, bits(DISK, &w));
        let one = Array4::from_elem((NO, NO, NV, NV), 1.0);
        let one = s.values_from_dense(one.view(), MEM).unwrap();
        let (plain, _) = s.solve(&rhs, 1e-13, 200, MEM).unwrap();
        assert_eq!(bits(MEM, &one), plain.to_dense(None).unwrap());
        assert!(worst(&y, &plain.to_dense(None).unwrap()) > 1e-6);
    }

    /// Elements with weight 0 are as good as absent: the full pattern with the
    /// weights of [`truncated`]'s pattern (1 inside, 0 outside) gives its
    /// solution. This is what makes leaving the pattern free of a step.
    #[test]
    fn a_zero_weight_removes_the_element() {
        let (f_oo, f_vv, b) = system_data();
        let full = PairSystem::from_pattern(f_oo, f_vv, None, None, false, None).unwrap();
        let cut = truncated();
        let inside = Array4::from_elem((NO, NO, NV, NV), 1.0);
        let inside = cut.values_from_dense(inside.view(), MEM).unwrap();
        let w = full.project(&inside, MEM).unwrap();
        let j = full.values_from_factor(b.view(), MEM).unwrap();
        let rhs = j.times(&w, MEM).unwrap();
        let (y, _) = full
            .solve_switched(&rhs, Some(&w), (1e-13, 200), MEM)
            .unwrap();
        let small = cut.values_from_factor(b.view(), MEM).unwrap();
        let (t, _) = cut.solve(&small, 1e-13, 200, MEM).unwrap();
        let (y, t) = (y.to_dense(None).unwrap(), t.to_dense(None).unwrap());
        assert!(worst(&y, &t) < 1e-12, "{:.2e}", worst(&y, &t));
        // and it differs from the solution without weights
        let (all, _) = full.solve(&j, 1e-13, 200, MEM).unwrap();
        assert!(worst(&all.to_dense(None).unwrap(), &t) > 1e-4);
    }

    #[test]
    fn switch_weights_fall_from_one_to_zero_at_the_threshold() {
        let (f_oo, f_vv, _) = system_data();
        let s = PairSystem::from_pattern(f_oo, f_vv, None, None, false, None).unwrap();
        let (eps, ratio) = (1e-3, 4.0);
        // one magnitude for all of a pair's elements, so g is the value
        let mags = [0.0, 0.999, 1.0, 1.001, 2.0, 3.999, 4.0, 50.0, 0.5];
        let x = Array4::from_shape_fn((NO, NO, NV, NV), |(i, j, _, _)| {
            -eps * mags[i.min(j) * NO + i.max(j)]
        });
        let x = s.values_from_dense(x.view(), MEM).unwrap();
        let w = s.switch_weights(&x, eps, ratio, MEM).unwrap();
        let w = w.to_dense(None).unwrap();
        let at = |i: usize, j: usize| w[[i, j, 1, 2]];
        assert_eq!((at(0, 0), at(0, 1)), (0.0, 0.0));
        // at the threshold g may round to either side of it
        assert!(at(0, 2) < 1e-30, "{}", at(0, 2));
        // halfway in the logarithm
        assert!((at(1, 1) - 0.5).abs() < 1e-14, "{}", at(1, 1));
        assert!(1.0 - at(1, 2) < 1e-8 && at(1, 2) <= 1.0);
        assert_eq!(at(2, 2), 0.0);
        for bad in [(0.0, 4.0), (1e-3, 1.0), (1e-3, f64::NAN), (-1.0, 4.0)] {
            assert!(s.switch_weights(&x, bad.0, bad.1, MEM).is_err(), "{bad:?}");
        }
        // weights outside [0, 1] are refused
        assert!(s.solve_switched(&x, Some(&x), (1e-8, 9), MEM).is_err());
    }

    /// On disk each operation reads and writes whole panels. Catches: a read or
    /// a write per pair block coming back.
    #[test]
    fn values_on_disk_move_a_panel_per_call() {
        use ferric_tensors::store::trace::record_io;
        let (f_oo, f_vv, b) = system_data();
        let s = PairSystem::from_pattern(f_oo, f_vv, None, None, false, None).unwrap();
        let (np, blocks) = (pcg_panels(&s.rg).len() as u64, s.rg.pairs.len() as u64);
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
        let whole = Passes::at(&s.rg, Tier::Disk.into()).panels.len() as u64;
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
