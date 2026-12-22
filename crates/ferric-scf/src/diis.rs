//! DIIS (Direct Inversion in the Iterative Subspace) convergence accelerator.
//!
//! Implements Pulay's DIIS extrapolation for accelerating SCF convergence.
//! The error vectors (FDS - SDF) are used to construct a least-squares
//! extrapolation of the Fock matrix.
//!
//! ## Incremental B-matrix bookkeeping
//!
//! The B-matrix entry `B[i][j] = <err_i, err_j>` only changes for the row/column
//! of a newly-pushed vector; all other entries are unchanged from the previous
//! iteration. History is kept in a ring buffer addressed by *physical slot*
//! (`0..max_subspace`); when a new vector overwrites the oldest logical entry,
//! only that physical slot's cached inner products against all other live slots
//! need to be recomputed, and the rest of the cache is reused verbatim.
//! `remove(0)` array shifting is replaced by index arithmetic.

use ferric_core::error::FerricError;
use ferric_tensors::store::{LaneDot, Tier, VecHistory};
use ndarray::Array2;

/// Fixed-capacity ring buffer of history vectors, addressed by physical slot.
///
/// `push` overwrites the oldest logical entry once at capacity. `logical_order()`
/// yields physical slot indices in oldest-to-newest order, matching the order the
/// old `Vec` + `remove(0)` bookkeeping produced.
struct RingHistory<T> {
    capacity: usize,
    slots: Vec<Option<T>>,
    /// Physical slot the *next* push will write to.
    next_slot: usize,
    /// Total number of pushes ever made (monotonic).
    total_pushed: usize,
}

impl<T> RingHistory<T> {
    fn new(capacity: usize) -> Self {
        RingHistory {
            capacity,
            slots: (0..capacity).map(|_| None).collect(),
            next_slot: 0,
            total_pushed: 0,
        }
    }

    fn clear(&mut self) {
        for s in self.slots.iter_mut() {
            *s = None;
        }
        self.next_slot = 0;
        self.total_pushed = 0;
    }

    fn len(&self) -> usize {
        self.total_pushed.min(self.capacity)
    }

    /// Push a new value, evicting the oldest if at capacity.
    /// Returns the physical slot index the value was written to.
    fn push(&mut self, value: T) -> usize {
        let slot = self.next_slot;
        self.slots[slot] = Some(value);
        self.next_slot = (self.next_slot + 1) % self.capacity;
        self.total_pushed += 1;
        slot
    }

    /// Physical slot indices of currently-live entries, oldest first.
    fn logical_order(&self) -> Vec<usize> {
        let m = self.len();
        if self.total_pushed <= self.capacity {
            // No wraparound yet: slots 0..m were filled in order.
            (0..m).collect()
        } else {
            // Wrapped: oldest is next_slot, then wrap around to next_slot-1.
            (0..m)
                .map(|k| (self.next_slot + k) % self.capacity)
                .collect()
        }
    }

    fn get(&self, slot: usize) -> &T {
        self.slots[slot].as_ref().expect("slot must be occupied")
    }

    /// The newest entry (the tests' serial reference DIIS).
    #[cfg(test)]
    fn last(&self) -> &T {
        let last_slot = (self.next_slot + self.capacity - 1) % self.capacity;
        self.get(last_slot)
    }
}

/// A DIIS history of equal-shape matrices, held as a [`VecHistory`] in memory
/// or on scratch disk (the tier the caller's memory plan chose).
///
/// The [`VecHistory`] is created at the first push, when the length is known.
/// Its inner products are [`LaneDot`]s (the bits of [`unrolled_dot`]) and its
/// linear combination accumulates `0 + c_0 v_0 + c_1 v_1 + …` in slot order,
/// so the extrapolation is the same bits on either tier and as the in-memory
/// ring of owned matrices this replaced.
struct MatHistory {
    capacity: usize,
    tier: Tier,
    what: &'static str,
    shape: (usize, usize),
    hist: Option<VecHistory>,
}

impl MatHistory {
    fn new(capacity: usize, tier: Tier, what: &'static str) -> Self {
        MatHistory {
            capacity,
            tier,
            what,
            shape: (0, 0),
            hist: None,
        }
    }

    fn clear(&mut self) {
        if let Some(h) = &mut self.hist {
            h.clear();
        }
    }

    fn len(&self) -> usize {
        self.hist.as_ref().map_or(0, VecHistory::len)
    }

    fn logical_order(&self) -> Vec<usize> {
        self.hist
            .as_ref()
            .map_or_else(Vec::new, VecHistory::logical_order)
    }

    fn live(&self) -> &VecHistory {
        self.hist.as_ref().expect("a pushed DIIS history")
    }

    /// Store a copy of `m`. Returns its slot. A shape other than the one the
    /// history holds is an error (reset first).
    fn push(&mut self, m: &Array2<f64>) -> Result<usize, FerricError> {
        if self.hist.is_none() || self.len() == 0 {
            if self.hist.as_ref().is_none_or(|h| h.dim() != m.len()) {
                self.hist = Some(VecHistory::new(
                    self.capacity,
                    m.len(),
                    self.what,
                    self.tier,
                )?);
            }
            self.shape = m.dim();
        } else if m.dim() != self.shape {
            return Err(FerricError::General(format!(
                "{}: a {:?} matrix pushed onto a history of {:?}",
                self.what,
                m.dim(),
                self.shape
            )));
        }
        let h = self.hist.as_mut().expect("created above");
        match m.as_slice() {
            Some(s) => h.push(s),
            None => h.push(m.as_standard_layout().as_slice().expect("standard layout")),
        }
    }

    /// `<entry s, m>` for each slot of `slots`.
    fn dots_with(&self, slots: &[usize], m: &Array2<f64>) -> Result<Vec<f64>, FerricError> {
        match m.as_slice() {
            Some(s) => self.live().dots_with(slots, s),
            None => self
                .live()
                .dots_with(slots, m.as_standard_layout().as_slice().expect("standard")),
        }
    }

    /// `Σ_i c_i · entry(slots_i)` (only the first `slots.len()` of `c`).
    fn combine(&self, c: &[f64], slots: &[usize]) -> Result<Array2<f64>, FerricError> {
        let mut out = Array2::<f64>::zeros(self.shape);
        let o = out.as_slice_mut().expect("fresh array");
        self.live().combine(&c[..slots.len()], slots, o)?;
        Ok(out)
    }

    /// The newest entry.
    fn last(&self) -> Result<Array2<f64>, FerricError> {
        let mut out = Array2::<f64>::zeros(self.shape);
        let h = self.live();
        h.read(h.last_slot(), out.as_slice_mut().expect("fresh array"))?;
        Ok(out)
    }
}

/// Cache of pairwise inner products among live history entries, addressed by
/// physical slot index (stable across evictions — only an overwritten slot's
/// row/column goes stale).
struct GramCache {
    capacity: usize,
    /// `values[i * capacity + j]` = <vec_i, vec_j> for physical slots i, j.
    /// Only entries among currently-live slots are meaningful.
    values: Vec<f64>,
}

impl GramCache {
    fn new(capacity: usize) -> Self {
        GramCache {
            capacity,
            values: vec![0.0; capacity * capacity],
        }
    }

    fn clear(&mut self) {
        self.values.iter_mut().for_each(|v| *v = 0.0);
    }

    /// Store the row/column of `new_slot`: `dots[k] = <new, live_slots[k]>`.
    fn set_slot(&mut self, new_slot: usize, live_slots: &[usize], dots: &[f64]) {
        let cap = self.capacity;
        for (&other, &d) in live_slots.iter().zip(dots) {
            self.values[new_slot * cap + other] = d;
            self.values[other * cap + new_slot] = d;
        }
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        self.values[i * self.capacity + j]
    }
}

/// DIIS extrapolator with a fixed-size rolling subspace.
///
/// Its value and error histories are [`VecHistory`]s at the tier given to
/// [`Diis::with_tier`] ([`Diis::new`]: in memory), so a solver whose memory
/// plan moves the DIIS subspace to scratch disk gets the same bits.
pub struct Diis {
    fock_hist: MatHistory,
    err_hist: MatHistory,
    /// Optional β-spin history used by `step_pair` for coupled UHF DIIS.
    /// Kept parallel to `fock_hist`/`err_hist` when in pair mode.
    fock_hist_b: MatHistory,
    err_hist_b: MatHistory,
    /// Cached <err_i, err_j> Gram matrix (α-only for `step`; α-contribution
    /// for `step_pair`), addressed by physical slot.
    gram: GramCache,
    /// Cached <err_b_i, err_b_j> Gram matrix, used only by `step_pair`.
    gram_b: GramCache,
}

impl std::fmt::Debug for Diis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Diis")
            .field("subspace_len", &self.fock_hist.len())
            .finish_non_exhaustive()
    }
}

/// Number of `nbf × nbf` history buffers a [`Diis`] holds once its subspace is
/// full, by driver variant.
///
/// This lives next to the [`Diis`] fields it counts so that adding a history
/// buffer and forgetting to update the memory projection is a change to two
/// adjacent lines rather than to two files. The projection in
/// `driver::warn_if_diis_history_large` previously hardcoded `2` and was called
/// only from RHF — so UHF, the variant that populates *twice* as many
/// buffers, projected nothing at all.
///
/// [`Diis::new`] always *allocates* four `RingHistory`s, but a `RingHistory` is
/// empty until pushed into: the α-only `step` path fills `fock_hist` and
/// `err_hist`, while `step_pair` additionally fills `fock_hist_b` and
/// `err_hist_b`. So the resident count is the number of buffers the driver's
/// step function actually pushes, not the number the struct declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiisHistoryShape {
    /// RHF / ROHF: `step` fills `fock_hist` + `err_hist`.
    SingleSpin,
    /// UHF: `step_pair` additionally fills `fock_hist_b` + `err_hist_b`.
    PairSpin,
}

impl DiisHistoryShape {
    /// `nbf × nbf` matrices retained at a full subspace, per subspace entry.
    pub const fn matrices_per_entry(self) -> usize {
        match self {
            DiisHistoryShape::SingleSpin => 2,
            DiisHistoryShape::PairSpin => 4,
        }
    }
}

/// Bytes a [`Diis`] holds at a full subspace: `entries × matrices × nbf² × 8`.
///
/// `energy_diis` adds `EnergyDiis`'s two further histories (`fock_hist` +
/// `dens_hist`, `EnergyDiis::new`), which the ADIIS/EDIIS drivers hold
/// *alongside* the Pulay `Diis` rather than instead of it — a term the old
/// projection omitted entirely.
pub fn diis_history_bytes(
    nbf: usize,
    diis_size: usize,
    shape: DiisHistoryShape,
    energy_diis: bool,
) -> usize {
    let matrices = shape
        .matrices_per_entry()
        .saturating_add(if energy_diis { 2 } else { 0 });
    diis_size
        .max(1)
        .saturating_mul(matrices)
        .saturating_mul(nbf)
        .saturating_mul(nbf)
        .saturating_mul(std::mem::size_of::<f64>())
}

/// A DIIS history that can be cleared (the COSX grid schedule restarts it at
/// the coarse -> production switch; see `crate::cosx_schedule`).
pub(crate) trait HistoryReset {
    fn reset_history(&mut self);
}

impl HistoryReset for Diis {
    fn reset_history(&mut self) {
        self.reset();
    }
}

impl HistoryReset for DiisDriver {
    fn reset_history(&mut self) {
        self.reset();
    }
}

impl Diis {
    /// Create a DIIS accelerator with the given maximum subspace size, its
    /// history in memory.
    pub fn new(max_subspace: usize) -> Self {
        Self::with_tier(max_subspace, Tier::Memory)
    }

    /// [`new`](Self::new) with the history at `tier` (from the caller's
    /// memory plan, via `ferric_tensors::store::decide_all`). Same bits on
    /// either tier.
    pub fn with_tier(max_subspace: usize, tier: Tier) -> Self {
        let cap = max_subspace.max(1);
        Diis {
            fock_hist: MatHistory::new(cap, tier, "DIIS value history"),
            err_hist: MatHistory::new(cap, tier, "DIIS error history"),
            fock_hist_b: MatHistory::new(cap, tier, "DIIS beta value history"),
            err_hist_b: MatHistory::new(cap, tier, "DIIS beta error history"),
            gram: GramCache::new(cap),
            gram_b: GramCache::new(cap),
        }
    }

    /// Clear the DIIS history.
    pub fn reset(&mut self) {
        self.fock_hist.clear();
        self.err_hist.clear();
        self.fock_hist_b.clear();
        self.err_hist_b.clear();
        self.gram.clear();
        self.gram_b.clear();
    }

    /// Add a Fock matrix and error vector to the history, return the extrapolated Fock matrix.
    ///
    /// The new B-matrix row (one [`LaneDot`] per live entry, in parallel in
    /// memory) and the extrapolation (element-wise in slot order) have the
    /// arithmetic of the serial loop element for element: the result is the
    /// same bits at any thread count, on either tier, and as the serial form
    /// (`tests::step_is_bitwise_the_serial_reference`).
    ///
    /// # Panics
    ///
    /// On a scratch-disk IO error of a disk-tier history; such callers use
    /// [`try_step`](Self::try_step).
    pub fn step(&mut self, f: &Array2<f64>, err: &Array2<f64>) -> Array2<f64> {
        self.try_step(f, err)
            .unwrap_or_else(|e| panic!("DIIS history: {e}"))
    }

    /// [`step`](Self::step), returning a history IO error.
    pub fn try_step(
        &mut self,
        f: &Array2<f64>,
        err: &Array2<f64>,
    ) -> Result<Array2<f64>, FerricError> {
        match self.push_and_solve(f, err)? {
            Some((c, kept)) => self.fock_hist.combine(&c, &kept),
            None => Ok(f.clone()),
        }
    }

    /// [`try_step`](Self::try_step) with the extrapolant written over `f`, so
    /// a solver of large amplitude columns holds no third one: the same bits.
    /// `f` must be in standard layout (a column always is).
    pub fn try_step_in_place(
        &mut self,
        f: &mut Array2<f64>,
        err: &Array2<f64>,
    ) -> Result<(), FerricError> {
        let Some((c, kept)) = self.push_and_solve(f, err)? else {
            return Ok(());
        };
        let out = f.as_slice_mut().ok_or_else(|| {
            FerricError::General("DIIS in place needs a standard-layout array".into())
        })?;
        self.fock_hist.live().combine(&c, &kept, out)
    }

    /// Push `(f, err)` and return the coefficients and slots of the
    /// extrapolant; `None` when it is `f` itself.
    fn push_and_solve(
        &mut self,
        f: &Array2<f64>,
        err: &Array2<f64>,
    ) -> Result<Option<(Vec<f64>, Vec<usize>)>, FerricError> {
        self.fock_hist.push(f)?;
        let new_slot = self.err_hist.push(err)?;
        let live = self.err_hist.logical_order();
        let dots = self.err_hist.dots_with(&live, err)?;
        self.gram.set_slot(new_slot, &live, &dots);
        if live.len() < 2 {
            return Ok(None);
        }
        Ok(solve_diis_coeffs(&live, |si, sj| self.gram.get(si, sj)))
    }

    /// Coupled UHF DIIS step. Stores (F_α, F_β, err_α, err_β) pairs and
    /// computes a single coefficient vector by minimizing the *joint* error
    /// norm ‖Σ c_i err_α^i‖² + ‖Σ c_i err_β^i‖². Same coefficients applied
    /// to both spin blocks so α and β stay synchronized.
    ///
    /// On the first call (no history), returns the inputs unchanged. The
    /// inner B-matrix is the sum of per-spin err inner products, equivalent
    /// to block-diagonal err vectors.
    ///
    /// # Panics
    ///
    /// On a scratch-disk IO error of a disk-tier history.
    pub fn step_pair(
        &mut self,
        f_a: &Array2<f64>,
        f_b: &Array2<f64>,
        err_a: &Array2<f64>,
        err_b: &Array2<f64>,
    ) -> (Array2<f64>, Array2<f64>) {
        self.try_step_pair(f_a, f_b, err_a, err_b)
            .unwrap_or_else(|e| panic!("DIIS history: {e}"))
    }

    /// [`step_pair`](Self::step_pair), returning a history IO error.
    pub fn try_step_pair(
        &mut self,
        f_a: &Array2<f64>,
        f_b: &Array2<f64>,
        err_a: &Array2<f64>,
        err_b: &Array2<f64>,
    ) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
        // Reuse fock_hist/err_hist for α; keep β in parallel ring buffers.
        self.fock_hist.push(f_a)?;
        let new_slot = self.err_hist.push(err_a)?;
        self.fock_hist_b.push(f_b)?;
        let new_slot_b = self.err_hist_b.push(err_b)?;
        debug_assert_eq!(
            new_slot, new_slot_b,
            "α/β ring buffers must stay in lockstep"
        );

        let live = self.err_hist.logical_order();
        let dots = self.err_hist.dots_with(&live, err_a)?;
        self.gram.set_slot(new_slot, &live, &dots);
        let dots_b = self.err_hist_b.dots_with(&live, err_b)?;
        self.gram_b.set_slot(new_slot_b, &live, &dots_b);

        if live.len() < 2 {
            return Ok((f_a.clone(), f_b.clone()));
        }
        // Joint inner product = α-block + β-block (block-diagonal err vector).
        // Same oldest-first shrink-and-retry as `step` — see `solve_diis_coeffs`.
        let solved = solve_diis_coeffs(&live, |si, sj| {
            self.gram.get(si, sj) + self.gram_b.get(si, sj)
        });
        let Some((c, kept)) = solved else {
            return Ok((self.fock_hist.last()?, self.fock_hist_b.last()?));
        };
        Ok((
            self.fock_hist.combine(&c, &kept)?,
            self.fock_hist_b.combine(&c, &kept)?,
        ))
    }
} // impl Diis

/// `<a, b> = Σ_k a_k b_k`, bit-identical to `(a * b).sum()` and without its
/// temporary.
///
/// For two standard-layout operands the product array is standard layout
/// too, and ndarray's `sum` folds its memory-order slice with
/// `numeric_util::unrolled_fold` (eight lane accumulators, combined as
/// `((((0 + (p0+p4)) + (p1+p5)) + (p2+p6)) + (p3+p7))`, then at most seven
/// tail elements). [`unrolled_dot`] is that fold over the products formed on
/// the fly, so every rounding is the same. Any other layout keeps the old
/// expression. [`Diis`] itself dots through its [`VecHistory`], whose
/// [`LaneDot`] is the same fold fed chunk by chunk.
fn dot(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    match (a.as_slice(), b.as_slice()) {
        (Some(x), Some(y)) if a.dim() == b.dim() => unrolled_dot(x, y),
        _ => (a * b).sum(),
    }
}

/// ndarray 0.16's `numeric_util::unrolled_fold` applied to `x_k * y_k` (see
/// [`dot`]): [`LaneDot::dot`]. Pinned against `(a * b).sum()` bit for bit by
/// `tests::dot_is_bitwise_the_product_sum`.
fn unrolled_dot(x: &[f64], y: &[f64]) -> f64 {
    LaneDot::dot(x, y)
}

// ===========================================================================
// The DIIS error matrix (the commutator), shared by RHF/RKS, UHF/UKS and
// ROHF/ROKS.
//
// RHF/UHF: e = F D S − S D F. F, D and S are symmetric, so S D F = (F D S)ᵀ
// and e = G − Gᵀ with G = F D S: two n³ products instead of the four the
// solvers used to form (F·D, (FD)·S, S·D, (SD)·F). When the density is a
// plain occupied product D = s · C Cᵀ (C the n × k occupied block that made
// it, s = 2 closed shell, 1 per spin) G factors further,
//     G = s · (F C)(S C)ᵀ,
// three n²·k products (k = nocc ≪ n). ROHF's error is S C (g − gᵀ) Cᵀ S
// with g nonzero only in the occupied columns (`rohf::rohf_gradient_mo`), so
// G = (S C g[:, occ]) (S C[:, occ])ᵀ, the same G − Gᵀ of an outer product.
//
// Every product runs through [`fixed_tile_gemm`]: a fixed partition of the
// output into tiles, one single-threaded BLAS call per tile on the rayon
// pool, so the error matrix is the same bits at any thread count.
// ===========================================================================

/// Output rows per [`fixed_tile_gemm`] task. A compile-time constant (never
/// derived from the thread count) and EVEN: an odd row split moves OpenBLAS
/// results in the last bits (2-wide SIMD lanes; see `three_index_source.rs`'s
/// `DRESS_ROW_BLOCK`).
const COMMUTATOR_ROW_BAND: usize = 64;

/// `c = a · b`, tiled as fixed row bands of [`COMMUTATOR_ROW_BAND`] × the
/// fixed column blocks of [`ferric_core::linalg::par_gemm_into`], one
/// single-threaded BLAS call per tile on the rayon pool. Each element comes
/// from one tile's GEMM over a full row of `a` and column of `b`, and the
/// partition depends on the shapes only, so the bits do not depend on the
/// thread count.
fn fixed_tile_gemm(
    a: &ndarray::ArrayView2<'_, f64>,
    b: &ndarray::ArrayView2<'_, f64>,
    c: &mut Array2<f64>,
) {
    use ndarray::Axis;
    use rayon::prelude::*;
    assert_eq!(
        c.dim(),
        (a.nrows(), b.ncols()),
        "fixed_tile_gemm: output shape"
    );
    let bands: Vec<_> = c
        .axis_chunks_iter_mut(Axis(0), COMMUTATOR_ROW_BAND)
        .zip(a.axis_chunks_iter(Axis(0), COMMUTATOR_ROW_BAND))
        .collect();
    ferric_integrals::blas_threads::with_blas_threads(1, || {
        crate::blas_probe::record(&crate::blas_probe::DIIS_COMMUTATOR);
        bands.into_par_iter().for_each(|(cb, ab)| {
            ferric_core::linalg::par_gemm_into(1.0, &ab, b, 0.0, cb);
        });
    });
}

/// Resize `buf` to `dim` (contents unspecified) without reallocating when it
/// already has that shape.
fn ensure_shape(buf: &mut Array2<f64>, dim: (usize, usize)) {
    if buf.dim() != dim {
        *buf = Array2::zeros(dim);
    }
}

/// Reusable buffers for [`fds_commutator`] / [`antisymmetric_outer`], so the
/// per-iteration commutator allocates nothing once the shapes settle.
#[derive(Default)]
pub(crate) struct CommutatorScratch {
    left: Array2<f64>,
    right: Array2<f64>,
    g: Array2<f64>,
}

/// `err = scale · (A Bᵀ − B Aᵀ)` for `n × k` factors `a`, `b`: one `n²·k`
/// product `G = A Bᵀ` and an exact transpose-subtract. `scale` should be a
/// power of two (2 closed shell, 1 per spin) so it adds no rounding.
pub(crate) fn antisymmetric_outer(
    a: &ndarray::ArrayView2<'_, f64>,
    b: &ndarray::ArrayView2<'_, f64>,
    scale: f64,
    g: &mut Array2<f64>,
    err: &mut Array2<f64>,
) {
    let n = a.nrows();
    ensure_shape(g, (n, n));
    fixed_tile_gemm(a, &b.t(), g);
    antisymmetrize(g, scale, err);
}

/// `err = scale · (g − gᵀ)`: exactly antisymmetric (`err[i,j]` and `err[j,i]`
/// are the same subtraction, negated).
fn antisymmetrize(g: &Array2<f64>, scale: f64, err: &mut Array2<f64>) {
    let n = g.nrows();
    ensure_shape(err, (n, n));
    for i in 0..n {
        err[(i, i)] = 0.0;
        for j in 0..i {
            let e = scale * (g[(i, j)] - g[(j, i)]);
            err[(i, j)] = e;
            err[(j, i)] = -e;
        }
    }
}

/// The DIIS error `err = F D S − S D F` (F, D, S symmetric).
///
/// `occ = Some((C, s))` asserts `D = s · C Cᵀ` for the `n × k` block `C` that
/// formed `D` (the solvers' cached occupied MOs): the error then costs three
/// `n²·k` products. `None` (a guess density, fractional occupations) takes
/// `G = (F D) S`, two `n³` products. Both return `G − Gᵀ`, equal to the
/// four-product form to rounding (`tests::fds_commutator_matches_the_four_product_form`).
pub(crate) fn fds_commutator(
    f: &Array2<f64>,
    s: &Array2<f64>,
    d: &Array2<f64>,
    occ: Option<(&Array2<f64>, f64)>,
    scratch: &mut CommutatorScratch,
    err: &mut Array2<f64>,
) {
    let n = f.nrows();
    let CommutatorScratch { left, right, g } = scratch;
    match occ {
        Some((c, scale)) => {
            debug_assert!(
                {
                    let dc = scale * c.dot(&c.t());
                    let dev = (&dc - d).iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    let dmax = d.iter().fold(1.0f64, |m, v| m.max(v.abs()));
                    dev <= 1e-12 * dmax
                },
                "fds_commutator: the occupied factor does not reproduce D"
            );
            let k = c.ncols();
            ensure_shape(left, (n, k));
            ensure_shape(right, (n, k));
            fixed_tile_gemm(&f.view(), &c.view(), left);
            fixed_tile_gemm(&s.view(), &c.view(), right);
            antisymmetric_outer(&left.view(), &right.view(), scale, g, err);
        }
        None => {
            ensure_shape(left, (n, n));
            ensure_shape(g, (n, n));
            fixed_tile_gemm(&f.view(), &d.view(), left);
            fixed_tile_gemm(&left.view(), &s.view(), g);
            antisymmetrize(g, 1.0, err);
        }
    }
}

/// The ROHF DIIS error `err = S C (g − gᵀ) Cᵀ S` for an MO-basis gradient
/// `g` whose only nonzero columns are the first `nocc` (closed and open:
/// `rohf::rohf_gradient_mo`'s v→c, v→o and o→c blocks). With `P = S C`,
/// `P g Pᵀ = (P g[:, ..nocc]) (P[:, ..nocc])ᵀ`, so the error is one `n²·m`
/// product (`P`) and two `n·m·nocc` ones instead of the four `n³` products of
/// the chain. Equal to the chain to rounding
/// (`tests::rohf_error_matches_the_chain`).
pub(crate) fn rohf_error(
    s: &Array2<f64>,
    c: &Array2<f64>,
    g_mo: &Array2<f64>,
    nocc: usize,
    scratch: &mut CommutatorScratch,
    err: &mut Array2<f64>,
) {
    use ndarray::s;
    debug_assert!(
        g_mo.slice(s![.., nocc..]).iter().all(|v| *v == 0.0),
        "rohf_error: the gradient has a nonzero virtual column"
    );
    let (n, m) = c.dim();
    let CommutatorScratch { left, right, g } = scratch;
    ensure_shape(left, (n, m));
    ensure_shape(right, (n, nocc));
    fixed_tile_gemm(&s.view(), &c.view(), left);
    fixed_tile_gemm(&left.view(), &g_mo.slice(s![.., ..nocc]), right);
    antisymmetric_outer(&right.view(), &left.slice(s![.., ..nocc]), 1.0, g, err);
}

// ===========================================================================
// Energy-based DIIS variants: ADIIS (Hu & Yang, JCP 132, 054109 (2010)) and
// EDIIS (Kudin, Scuseria & Cancès, JCP 116, 8255 (2002)).
//
// Plain Pulay DIIS extrapolates the Fock matrix by minimizing the commutator
// error norm ‖Σ c_i err_i‖² with the SINGLE linear constraint Σ c_i = 1 and no
// sign constraint on c_i. That is cheap and quadratically convergent NEAR the
// solution, but far from convergence (hard cases: transition-metal dimers with
// near-degenerate d-manifolds) the unconstrained extrapolation can produce
// coefficients of either sign that overshoot into a worse point, stalling or
// limit-cycling.
//
// ADIIS/EDIIS instead minimize an *energy*-based functional over the density
// history under the FULL simplex constraint (c_i ≥ 0 AND Σ c_i = 1). The
// extrapolated density Σ c_i D_i is therefore a genuine convex combination of
// previously-seen densities — it can never leave their hull — which is what
// makes these variants robust in the early/far regime. The mature-code recipe
// (PySCF `scf.ADIIS`/`EDIIS`, ORCA, Psi4) is: run ADIIS or EDIIS while the DIIS
// error is large, then switch to (or blend with) plain DIIS once the error is
// small enough that the quadratic model is trustworthy. `DiisDriver` below
// implements exactly that switch.
//
// Both functionals are of the form  f(c) = gᵀc + ½ cᵀ H c  restricted to the
// simplex, differing only in how g (linear) and H (quadratic) are assembled:
//
//   EDIIS:  g_i = E_i
//           H_ij = −½ Tr[(D_i − D_j)·(F_i − F_j)]       (symmetric, H_ii = 0)
//
//           so f(c) = Σ c_i E_i − ¼ Σ_ij c_i c_j Tr[ΔD_ij ΔF_ij], which for
//           Hartree–Fock (exactly quadratic in D) IS E(Σ c_i D_i). The ¼ is
//           for ferric's TOTAL density with F = ∂E/∂D. Kudin–Scuseria–Cancès
//           (and PySCF) write −½ (PySCF −1) for a Fock matrix that is half
//           the energy gradient of their density variable; used with a total
//           D that doubles (quadruples) the curvature term. For KS the
//           Coulomb and exact-exchange part is exact and Tr[ΔD ΔV_xc] is a
//           secant estimate of E_xc's curvature along each chord, so the ¼
//           is the consistent second-order model there too.
//
//   ADIIS:  reference = the newest pair (D_n, F_n).  With ΔD_i = D_i − D_n,
//           ΔF_j = F_j − F_n:
//           g_i = 2·Tr[ΔD_i · F_n]
//           H_ij = 2·Tr[ΔD_i · ΔF_j]                    (NOT symmetric in general)
//
// Neither H is guaranteed positive-definite, so we do not solve a KKT linear
// system (which can hand back an exterior point). Instead we minimize on the
// simplex directly by the standard PySCF trick: parametrize c_i = t_i² / Σ t_k²,
// which automatically enforces c_i ≥ 0 and Σ c_i = 1 for any real t, turning a
// constrained problem into an unconstrained one in t. We then run a short
// projected/backtracking gradient descent in t. The objective is smooth and the
// simplex is tiny (subspace ≤ diis_size, typically ≤ 8), so a few dozen steps
// converge to machine precision at negligible cost relative to a Fock build.
// ===========================================================================

/// Which family of DIIS coefficients to compute for a given step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiisFlavor {
    /// Plain Pulay commutator-DIIS (least-squares error-norm, unconstrained sign).
    Pulay,
    /// ADIIS energy functional (Hu & Yang) referenced to the newest density.
    Adiis,
    /// EDIIS energy functional (Kudin–Scuseria–Cancès) over the SCF energies.
    Ediis,
}

impl DiisFlavor {
    /// The accepted config spellings, in the order error messages list them.
    pub const VALID: &'static [&'static str] = &["pulay", "adiis", "ediis"];

    /// Strict config-string parser shared by the CLI (`[scf] diis`) and the
    /// Python bindings (`diis=`): `"pulay"`, `"adiis"` or `"ediis"`, ASCII
    /// case-insensitive (the CLI historically accepted `"ADIIS"`/`"Pulay"`).
    /// Anything else is an error naming the valid options -- never a silent
    /// default, and never a panic (the CLI used to `panic!` here).
    pub fn parse_config_str(s: &str) -> Result<Self, ferric_core::FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "pulay" => Ok(Self::Pulay),
            "adiis" => Ok(Self::Adiis),
            "ediis" => Ok(Self::Ediis),
            _ => Err(ferric_core::FerricError::General(format!(
                "unknown diis '{s}': valid options are 'pulay' (default), 'adiis' and 'ediis'"
            ))),
        }
    }

    /// The config-string spelling (inverse of [`Self::parse_config_str`]).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pulay => "pulay",
            Self::Adiis => "adiis",
            Self::Ediis => "ediis",
        }
    }
}

/// The energy-DIIS model `f(c) = gᵀc + ½ cᵀ H c` (`h` row-major `m×m`,
/// `m = c.len()`). One definition for the minimizer and the model anchors.
fn simplex_objective(g: &[f64], h: &[f64], c: &[f64]) -> f64 {
    let m = c.len();
    let mut fval = 0.0;
    for i in 0..m {
        fval += g[i] * c[i];
        for j in 0..m {
            fval += 0.5 * h[i * m + j] * c[i] * c[j];
        }
    }
    fval
}

/// Minimize `f(c) = g·c + ½ cᵀ H c` over the probability simplex
/// (`c_i ≥ 0`, `Σ c_i = 1`) via the `c_i = t_i²/Σt_k²` reparametrization plus
/// backtracking gradient descent in `t`. `h` is row-major `m×m` (need not be
/// symmetric — the ADIIS quadratic isn't). Returns the minimizing convex
/// coefficients. `m` is assumed ≥ 1.
fn minimize_on_simplex(g: &[f64], h: &[f64], m: usize) -> Vec<f64> {
    debug_assert_eq!(g.len(), m);
    debug_assert_eq!(h.len(), m * m);

    // c_i = t_i² / S with S = Σ t_k². Start from the uniform point (all t equal),
    // i.e. c_i = 1/m — an interior point so every coordinate can move.
    let mut t = vec![1.0f64; m];

    // Objective and gradient (w.r.t. t) evaluated at a given t.
    // c = t∘t / S.  f(c) = g·c + ½ cᵀ H c.
    // df/dc_k = g_k + ½ Σ_j (H_kj + H_jk) c_j   (symmetrized H acts on the quad).
    // dc_i/dt_l = (2 t_i/S)(δ_il − c_i)   ⇒   df/dt_l = 2 t_l/S (df/dc_l − Σ_i c_i df/dc_i).
    let eval = |t: &[f64]| -> (f64, Vec<f64>, Vec<f64>) {
        let s: f64 = t.iter().map(|x| x * x).sum::<f64>().max(1e-300);
        let c: Vec<f64> = t.iter().map(|x| x * x / s).collect();
        let fval = simplex_objective(g, h, &c);
        // df/dc
        let mut dfdc = vec![0.0f64; m];
        for k in 0..m {
            let mut acc = g[k];
            for j in 0..m {
                // ½(H_kj + H_jk) c_j
                acc += 0.5 * (h[k * m + j] + h[j * m + k]) * c[j];
            }
            dfdc[k] = acc;
        }
        // chain rule to t
        let mean_grad: f64 = (0..m).map(|i| c[i] * dfdc[i]).sum();
        let mut dfdt = vec![0.0f64; m];
        for l in 0..m {
            dfdt[l] = 2.0 * t[l] / s * (dfdc[l] - mean_grad);
        }
        (fval, dfdt, c)
    };

    let (mut fval, mut grad, mut c) = eval(&t);
    for _ in 0..500 {
        let gnorm: f64 = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
        if gnorm < 1e-12 {
            break;
        }
        // Backtracking line search along −grad in t-space.
        let mut step = 1.0;
        let mut improved = false;
        for _ in 0..40 {
            let t_try: Vec<f64> = (0..m).map(|i| t[i] - step * grad[i]).collect();
            let (f_try, grad_try, c_try) = eval(&t_try);
            // Armijo-lite: accept any strict decrease (objective is smooth, cheap).
            if f_try < fval - 1e-14 * step * gnorm * gnorm {
                t = t_try;
                fval = f_try;
                grad = grad_try;
                c = c_try;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }
    c
}

/// Energy-based DIIS accelerator holding the density/Fock (and, for EDIIS, the
/// energy) history needed to assemble the ADIIS/EDIIS simplex objective.
///
/// Kept deliberately separate from [`Diis`] (which owns the commutator/Fock
/// history and its incremental Gram-matrix bookkeeping): the energy-based
/// variants need the *density* matrices, which plain DIIS never stores. A step
/// returns the extrapolated **Fock** matrix `Σ c_i F_i` — a drop-in replacement
/// for `Diis::step`'s return value, so the SCF loop diagonalizes it identically.
pub(crate) struct EnergyDiis {
    flavor: DiisFlavor,
    fock_hist: RingHistory<Array2<f64>>,
    dens_hist: RingHistory<Array2<f64>>,
    energy_hist: RingHistory<f64>,
}

impl std::fmt::Debug for EnergyDiis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnergyDiis")
            .field("flavor", &self.flavor)
            .field("subspace_len", &self.fock_hist.len())
            .finish_non_exhaustive()
    }
}

impl EnergyDiis {
    /// Create an ADIIS or EDIIS accelerator with the given subspace capacity.
    /// Passing `DiisFlavor::Pulay` is a programming error (energy-based history
    /// is meaningless for plain DIIS) and panics — use [`Diis`] for Pulay.
    pub fn new(flavor: DiisFlavor, max_subspace: usize) -> Self {
        assert!(
            flavor != DiisFlavor::Pulay,
            "EnergyDiis is ADIIS/EDIIS only; use Diis for DiisFlavor::Pulay"
        );
        let cap = max_subspace.max(1);
        EnergyDiis {
            flavor,
            fock_hist: RingHistory::new(cap),
            dens_hist: RingHistory::new(cap),
            energy_hist: RingHistory::new(cap),
        }
    }

    /// Clear the `(F, D, E)` history.
    pub fn reset(&mut self) {
        self.fock_hist.clear();
        self.dens_hist.clear();
        self.energy_hist.clear();
    }

    /// Push the current `(F, D, E)` and return the energy-DIIS-extrapolated
    /// Fock matrix `Σ c_i F_i`, along with the convex coefficients `c` (for the
    /// caller to blend with a Pulay step if desired). On the first call
    /// (single entry) the coefficients are trivially `[1.0]` and the Fock is
    /// returned unchanged.
    pub fn step(
        &mut self,
        f: &Array2<f64>,
        d: &Array2<f64>,
        energy: f64,
    ) -> (Array2<f64>, Vec<f64>) {
        self.fock_hist.push(f.clone());
        self.dens_hist.push(d.clone());
        self.energy_hist.push(energy);

        let live = self.fock_hist.logical_order();
        let m = live.len();
        if m < 2 {
            return (f.clone(), vec![1.0]);
        }

        let c = self.coefficients(&live);

        let mut out = Array2::zeros(f.dim());
        for (i, &si) in live.iter().enumerate() {
            out.scaled_add(c[i], self.fock_hist.get(si));
        }
        (out, c)
    }

    /// Minimize the ADIIS/EDIIS objective over the live history slots on the
    /// simplex.
    fn coefficients(&self, live: &[usize]) -> Vec<f64> {
        let (g, h) = self.objective(live);
        minimize_on_simplex(&g, &h, live.len())
    }

    /// The model `f(c) = gᵀc + ½ cᵀ H c` over the live history at the convex
    /// coefficients `c` (oldest → newest), for the interpolant anchors.
    #[cfg(test)]
    fn model_energy(&self, c: &[f64]) -> f64 {
        let live = self.fock_hist.logical_order();
        assert_eq!(c.len(), live.len());
        let (g, h) = self.objective(&live);
        simplex_objective(&g, &h, c)
    }

    /// Assemble the ADIIS/EDIIS linear term `g` and row-major quadratic `H`
    /// over the live history slots.
    fn objective(&self, live: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let m = live.len();
        let mut g = vec![0.0f64; m];
        let mut h = vec![0.0f64; m * m];

        match self.flavor {
            DiisFlavor::Ediis => {
                // g_i = E_i ;  H_ij = −½Tr[(D_i−D_j)(F_i−F_j)]: the exact
                // HF interpolant for the total density (module comment).
                for (i, &si) in live.iter().enumerate() {
                    g[i] = *self.energy_hist.get(si);
                }
                for (i, &si) in live.iter().enumerate() {
                    let di = self.dens_hist.get(si);
                    let fi = self.fock_hist.get(si);
                    for (j, &sj) in live.iter().enumerate() {
                        let dj = self.dens_hist.get(sj);
                        let fj = self.fock_hist.get(sj);
                        // Tr[(D_i−D_j)(F_i−F_j)] = <D_i−D_j, F_i−F_j> (both symmetric).
                        let dd = di - dj;
                        let df = fi - fj;
                        h[i * m + j] = -0.5 * dot(&dd, &df);
                    }
                }
            }
            DiisFlavor::Adiis => {
                // Reference = newest entry (last in oldest→newest order).
                let &s_n = live.last().unwrap();
                let dn = self.dens_hist.get(s_n);
                let fn_ = self.fock_hist.get(s_n);
                // g_i = 2 Tr[(D_i−D_n) F_n] ;  H_ij = 2 Tr[(D_i−D_n)(F_j−F_n)]
                for (i, &si) in live.iter().enumerate() {
                    let ddi = self.dens_hist.get(si) - dn;
                    g[i] = 2.0 * dot(&ddi, fn_);
                    for (j, &sj) in live.iter().enumerate() {
                        let dfj = self.fock_hist.get(sj) - fn_;
                        h[i * m + j] = 2.0 * dot(&ddi, &dfj);
                    }
                }
            }
            DiisFlavor::Pulay => unreachable!("EnergyDiis never holds Pulay"),
        }
        (g, h)
    }
}

/// Whether `d` is a closed-shell idempotent density in the `s` metric, i.e.
/// `max|D S D - 2 D| <= tol * max(1, max|D|)`. Densities built from occupied MOs
/// by diagonalization satisfy this to ~1e-14; a MINAO/SAD guess does not.
pub(crate) fn is_idempotent_closed_shell(d: &Array2<f64>, s: &Array2<f64>, tol: f64) -> bool {
    let dsd = d.dot(s).dot(d);
    let scale = d.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    let dev = (&dsd - &(2.0 * d))
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    dev <= tol * scale
}

/// Commutator bound used by [`DiisDriver::commutator_veto_bound`] when
/// `switch_thresh` is infinite (energy-based DIIS throughout).
pub(crate) const INFINITE_SWITCH_VETO_BOUND: f64 = 1e-2;

/// Combined DIIS driver implementing the mature-code recipe: run an energy-based
/// variant (ADIIS or EDIIS) while the DIIS error is large, then switch to plain
/// Pulay DIIS once the commutator error drops below `switch_thresh`.
///
/// The driver owns BOTH a [`Diis`] (for the late/Pulay regime) and an
/// [`EnergyDiis`] (for the early regime), feeding history to both every step so
/// neither has a cold start at the switch point. Each `step` returns the
/// extrapolated Fock matrix the SCF loop should diagonalize — a drop-in for
/// `Diis::step`'s return.
///
/// Set `switch_thresh = 0.0` to disable the energy-based phase entirely (pure
/// Pulay — behaves exactly like calling `Diis::step` directly, so the default
/// SCF path is unperturbed). Set it to `f64::INFINITY` for energy-DIIS-only.
/// PySCF's default crossover is ~1e-1; ORCA switches around the same scale.
pub(crate) struct DiisDriver {
    pulay: Diis,
    energy: EnergyDiis,
    /// Commutator err_max below which the driver uses plain Pulay DIIS.
    switch_thresh: f64,
}

impl std::fmt::Debug for DiisDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiisDriver")
            .field("switch_thresh", &self.switch_thresh)
            .field("pulay", &self.pulay)
            .field("energy", &self.energy)
            .finish()
    }
}

/// The crossover a driver actually uses: 0 for Pulay (no energy phase), +inf
/// for NaN, else as given. NaN compares below no error, so every
/// `err_max < thresh` / `err_max >= thresh` test would misfire on it
/// (`step_checked` would hand the step to Pulay and the veto bound would be
/// NaN); it is the never-switch regime, so it is normalised to +inf once, here.
fn effective_switch_thresh(flavor: DiisFlavor, switch_thresh: f64) -> f64 {
    if flavor == DiisFlavor::Pulay {
        0.0
    } else if switch_thresh.is_nan() {
        f64::INFINITY
    } else {
        switch_thresh
    }
}

impl DiisDriver {
    /// Build a combined driver. `flavor` selects the early-regime variant
    /// (ADIIS or EDIIS); `switch_thresh` is the err_max crossover to Pulay.
    ///
    /// `flavor == Pulay` (or `switch_thresh == 0.0`) yields a driver that is
    /// pure Pulay DIIS — identical to using [`Diis`] directly.
    pub fn new(flavor: DiisFlavor, max_subspace: usize, switch_thresh: f64) -> Self {
        let energy_flavor = if flavor == DiisFlavor::Pulay {
            // Placeholder history holder; never consulted when switch_thresh==0.
            DiisFlavor::Adiis
        } else {
            flavor
        };
        DiisDriver {
            pulay: Diis::new(max_subspace),
            energy: EnergyDiis::new(energy_flavor, max_subspace),
            switch_thresh: effective_switch_thresh(flavor, switch_thresh),
        }
    }

    /// Whether an ADIIS/EDIIS history is live (`false` for pure Pulay).
    pub fn uses_energy_history(&self) -> bool {
        self.switch_thresh > 0.0
    }

    /// The commutator bound above which a repeated density is NOT a converged
    /// one while the energy-based variant (ADIIS/EDIIS) is steering, or `None`
    /// for pure Pulay (where the SCF's own gate is unchanged) and after the
    /// one-shot fallback ([`Self::fall_back_to_pulay`]).
    ///
    /// ADIIS/EDIIS minimize an energy functional, not the commutator. Their
    /// weights can freeze on a few old history entries (#422: EDIIS in a charged
    /// field, `c ~ [0.41, 0.41, 0.19]` for 30+ iterations), so the extrapolated
    /// Fock stops changing, `dp_rms` falls to zero and the density-based gate
    /// reports convergence while `err_max` is O(1). That regime is where
    /// `err_max >= switch_thresh` (the energy variant is in control), so the
    /// crossover is the bound.
    ///
    /// An infinite `switch_thresh` (energy variant throughout) has no crossover;
    /// `INFINITE_SWITCH_VETO_BOUND` (1e-2) stands in. That value is chosen, not
    /// derived. Measured on a 240-run seed scan over benzene, water, methane and
    /// sulfamethoxazole in point-charge fields: the weakest stall caught had
    /// `err_max` 0.064 (6x the bound), and every legitimate exit under an
    /// infinite switch ended at `err_max <= 2.2e-5`. A stall that settles
    /// between ~1e-4 and 1e-2 would still be accepted; none was observed.
    ///
    /// Caveat on a finite switch: the RI commutator floor (~1e-6) is below the
    /// default switch (1e-1) but NOT below a user switch at or under it
    /// (`diis_switch_thresh <= ~1e-6`). There the veto can fire on a genuinely
    /// converged run, costing a few extra Pulay iterations (measured +3 at
    /// 1e-6 and 1e-8); the energy is unaffected.
    pub fn commutator_veto_bound(&self) -> Option<f64> {
        if self.switch_thresh <= 0.0 {
            None
        } else if self.switch_thresh.is_infinite() {
            Some(INFINITE_SWITCH_VETO_BOUND)
        } else {
            Some(self.switch_thresh)
        }
    }

    /// Abandon the energy-based phase for the rest of the run and restart plain
    /// Pulay DIIS from a CLEAN history. The Pulay history is cleared too: it was
    /// fed the whole stalled trajectory (large, near-parallel error vectors from
    /// the chaotic early phase), and extrapolating from that diverged to
    /// E = -936 Ha on the #422 case, while a fresh history converges. Used when
    /// the energy variant has demonstrably stalled (see
    /// [`Self::commutator_veto_bound`]).
    pub fn fall_back_to_pulay(&mut self) {
        self.switch_thresh = 0.0;
        self.pulay.reset();
        self.energy.reset();
    }

    /// Clear both histories (Pulay and energy-DIIS).
    pub fn reset(&mut self) {
        self.pulay.reset();
        self.energy.reset();
    }

    /// One combined step. `err_max` is the max-abs commutator error (the SCF
    /// loop already computes it). When `err_max >= switch_thresh` the energy
    /// variant drives; otherwise plain Pulay drives. History is pushed to BOTH
    /// every call so the inactive one is warm at the crossover. Returns the
    /// extrapolated Fock matrix to diagonalize.
    ///
    /// `switch_thresh == f64::INFINITY` selects the energy variant
    /// unconditionally ("energy-DIIS-only", as the struct doc promises). This
    /// is special-cased because the natural `err_max >= switch_thresh` test is
    /// vacuously FALSE against an infinite threshold — a finite `err_max` is
    /// never `>= INFINITY` — which silently made the documented
    /// energy-DIIS-only sentinel run pure Pulay instead.
    pub fn step(
        &mut self,
        f: &Array2<f64>,
        err: &Array2<f64>,
        d: &Array2<f64>,
        energy: f64,
        err_max: f64,
    ) -> Array2<f64> {
        self.step_checked(f, err, d, energy, err_max, true)
    }

    /// [`Self::step`] with a validity flag for the energy-based history.
    ///
    /// `d_variational = false` keeps this iterate's `(F, D, E)` OUT of the
    /// ADIIS/EDIIS history (Pulay still receives its commutator). ADIIS and
    /// EDIIS minimize a functional built from the energies/Fock matrices of the
    /// stored densities, and that functional is only meaningful when every
    /// stored `D` is a genuine N-electron idempotent density (`D S D = 2 D`):
    /// then `E(D) >= E_gs` and the points lie on the variational manifold. A
    /// non-idempotent starting density (the MINAO/SAD guess, or a user-supplied
    /// `init_guess_density`) can have an "energy" far BELOW the ground state
    /// (-1938.78 Ha against a true -1936.03 Ha on the #411 case), so the energy
    /// functional puts all of its weight on that one entry (`c = [1, 1e-17]`),
    /// the extrapolated Fock is `F_1` again, and the next density repeats the
    /// last one exactly -- a false `dp_rms = 0` convergence at iteration 3.
    ///
    /// Scope: this removes the non-idempotent-entry trigger only. A history of
    /// valid densities can still extrapolate to a repeated Fock while the
    /// commutator error is large (the convergence gate does not read it); that
    /// is handled at the gate's call site: see
    /// [`DiisDriver::commutator_veto_bound`] (#422).
    pub fn step_checked(
        &mut self,
        f: &Array2<f64>,
        err: &Array2<f64>,
        d: &Array2<f64>,
        energy: f64,
        err_max: f64,
        d_variational: bool,
    ) -> Array2<f64> {
        // Always feed Pulay so its Gram history is current at the crossover.
        let f_pulay = self.pulay.step(f, err);

        if self.switch_thresh <= 0.0 {
            // Pure Pulay: don't even touch the energy history (keeps it cheap).
            return f_pulay;
        }

        if !d_variational {
            // Not a point the energy functional may trust: no energy-history
            // entry. With an empty history the energy variant has nothing to
            // extrapolate from, so take the plain (un-extrapolated) Fock this
            // iteration -- or the Pulay one if it is already past the switch.
            return if !self.switch_thresh.is_infinite() && err_max < self.switch_thresh {
                f_pulay
            } else {
                f.clone()
            };
        }

        let (f_energy, _c) = self.energy.step(f, d, energy);

        if self.switch_thresh.is_infinite() || err_max >= self.switch_thresh {
            f_energy
        } else {
            f_pulay
        }
    }
}

/// Solve the bordered DIIS equations for `live` (oldest→newest slots), shrinking
/// the subspace from the OLDEST end until the system is non-singular.
///
/// Returns the coefficients together with the slots they correspond to (a
/// suffix of `live`), or `None` if even the two most recent vectors are
/// linearly dependent — the one case where refusing to extrapolate is right.
///
/// # Why retry instead of giving up
///
/// As an SCF converges its error vectors become genuinely linearly dependent:
/// each is nearly a scalar multiple of the last, so the Gram matrix goes
/// singular no matter how the pivot test is written. The previous code treated
/// that as terminal — one failed solve and `step` returned the un-extrapolated
/// Fock, permanently, because every later iteration pushed another dependent
/// vector onto an already-degenerate history that could never recover.
///
/// MEASURED on water / STO-3G / PBE: the solve first failed at subspace size 7
/// and then failed on all 73 remaining iterations, leaving the SCF running bare
/// Roothaan steps with DIIS dead. `dp_rms` bottomed at 1.8e-8 and drifted
/// *upward* 10× instead of draining past the 1e-8 gate.
///
/// Dropping the oldest vectors is the standard remedy (and is exactly why a
/// small `diis_size` accidentally "fixed" the same run — eviction kept the
/// stale directions out). The newest vectors carry the current search
/// direction, so a suffix is the right thing to keep.
fn solve_diis_coeffs<F>(live: &[usize], gram: F) -> Option<(Vec<f64>, Vec<usize>)>
where
    F: Fn(usize, usize) -> f64,
{
    // Shrink from the oldest end: keep the newest `m` vectors, m = len … 2.
    for m in (2..=live.len()).rev() {
        let kept = &live[live.len() - m..];
        let dim = m + 1;
        let mut a = vec![0.0f64; dim * dim];
        let mut rhs = vec![0.0f64; dim];
        for (i, &si) in kept.iter().enumerate() {
            for (j, &sj) in kept.iter().enumerate() {
                a[i * dim + j] = gram(si, sj);
            }
            a[i * dim + m] = 1.0;
            a[m * dim + i] = 1.0;
        }
        // Constraint row: Σ c_i = 1.
        rhs[m] = 1.0;
        // Normalize the Gram BLOCK ONLY (not the border of 1.0s) to unit scale.
        //
        // Scaling the whole assembled matrix would let the border set the scale:
        // the Gram entries shrink as ‖err‖² on a converging SCF, so against a
        // border fixed at 1.0 they get crushed to relative zero and EVERY
        // subspace looks singular — the same failure this fix exists to remove,
        // just relocated. Normalizing the block alone keeps the two parts of the
        // bordered system commensurate.
        //
        // Dividing the Gram by `g_scale` measures the error vectors in units of
        // the largest one, which leaves the DIIS coefficients unchanged: they
        // are invariant to a common rescaling of all error vectors (the
        // minimizer of ‖Σ c_i err_i‖² under Σ c_i = 1 does not depend on a
        // uniform scale factor).
        let mut g_scale = 0.0f64;
        for i in 0..m {
            for j in 0..m {
                g_scale = g_scale.max(a[i * dim + j].abs());
            }
        }
        if !(g_scale > 0.0) || !g_scale.is_finite() {
            continue;
        }
        let inv = 1.0 / g_scale;
        for i in 0..m {
            for j in 0..m {
                a[i * dim + j] *= inv;
            }
        }
        if let Some(c) = solve_linear(a, rhs, dim) {
            return Some((c, kept.to_vec()));
        }
    }
    None
}

/// Relative pivot tolerance for the DIIS linear solve.
///
/// Applied to a B-matrix pre-scaled so its largest entry is 1 (see
/// [`solve_linear`]), so this is a genuine conditioning test: it rejects a
/// system whose pivots have collapsed *relative to the matrix's own scale*,
/// which is the only scale-free statement of "singular". Sized well above
/// f64 epsilon (2.2e-16) to leave headroom for the elimination's own
/// round-off growth.
const DIIS_PIVOT_RTOL: f64 = 1e-13;

/// Solve `A x = b` by Gaussian elimination with partial pivoting, returning
/// `None` when `A` is numerically singular.
///
/// # Why the pivot test is relative, not absolute
///
/// `A` here is the bordered DIIS B-matrix, whose interior entries are
/// `⟨err_i, err_j⟩` — they scale as ‖err‖². A *converging* SCF therefore drives
/// the whole matrix toward zero: at ‖err‖ ~ 1e-8 the entries are ~1e-16.
///
/// An ABSOLUTE pivot floor (this function previously used `< 1e-14`) turns that
/// benign rescaling into a spurious singularity report. MEASURED on water /
/// STO-3G / PBE: from iteration 7 onward every solve tripped the absolute
/// floor, `step` silently fell back to the un-extrapolated Fock, and the SCF
/// ran 74 further iterations with DIIS effectively dead — `dp_rms` bottomed at
/// 1.8e-8, then drifted *upward* by 10× and never met the 1e-8 gate. Plain HF
/// was unaffected only because its errors stay large enough to clear 1e-14.
///
/// Scaling `A` by its largest-magnitude entry before elimination makes the test
/// scale-free, so it fires on genuine linear dependence among the error vectors
/// (which SHOULD stop extrapolation) and not on mere convergence. Scaling both
/// sides leaves the solution exactly invariant — `(A/s)x = b/s` has the same
/// `x` as `Ax = b` for any `s > 0` — so this changes only which systems are
/// *rejected*, never the coefficients of an accepted one.
///
/// Note that [`solve_diis_coeffs`] additionally normalizes the Gram block on its
/// own — excluding the border of 1.0s, which would otherwise set the scale and
/// crush the Gram entries to relative zero. The normalization here is a
/// general-purpose safeguard for any other caller, and is a no-op on a system
/// that already arrives scaled.
fn solve_linear(mut a: Vec<f64>, mut x: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    // Scale-free conditioning: normalize by the largest entry so the pivot
    // test below measures conditioning rather than absolute magnitude.
    let scale = a.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if !(scale > 0.0) || !scale.is_finite() {
        return None;
    }
    let inv = 1.0 / scale;
    for v in a.iter_mut() {
        *v *= inv;
    }
    for v in x.iter_mut() {
        *v *= inv;
    }

    for col in 0..n {
        let mut pivot = col;
        let mut max_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot = r;
            }
        }
        if max_val < DIIS_PIVOT_RTOL {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                a.swap(col * n + k, pivot * n + k);
            }
            x.swap(col, pivot);
        }
        for r in (col + 1)..n {
            let factor = a[r * n + col] / a[col * n + col];
            for k in col..n {
                a[r * n + k] -= factor * a[col * n + k];
            }
            x[r] -= factor * x[col];
        }
    }
    for r in (0..n).rev() {
        let mut s = x[r];
        for k in (r + 1)..n {
            s -= a[r * n + k] * x[k];
        }
        x[r] = s / a[r * n + r];
    }
    Some(x)
}

#[cfg(test)]
mod tests {

    /// Every spelling round-trips; unknown values ERR (not panic, not default)
    /// and the message lists every valid option.
    #[test]
    fn diis_flavor_parse_is_strict() {
        for &name in DiisFlavor::VALID {
            let f = DiisFlavor::parse_config_str(name).unwrap();
            assert_eq!(f.as_str(), name);
        }
        assert_eq!(
            DiisFlavor::parse_config_str("ADIIS").unwrap(),
            DiisFlavor::Adiis
        );
        assert_eq!(
            DiisFlavor::parse_config_str("Pulay").unwrap(),
            DiisFlavor::Pulay
        );
        for bad in ["", "diis", "cdiis", "pulay "] {
            let msg = DiisFlavor::parse_config_str(bad).unwrap_err().to_string();
            for &name in DiisFlavor::VALID {
                assert!(msg.contains(&format!("'{name}'")), "{bad:?}: {msg}");
            }
        }
    }
    use super::*;

    /// `solve_linear` must be invariant to a uniform rescaling of the system.
    ///
    /// This is the property the old absolute pivot floor violated: `A x = b`
    /// and `(sA) x = (sb)` have the same solution for any `s > 0`, so the
    /// solver must accept or reject them together. Scaling by 1e-10 puts a
    /// well-conditioned system's entries under the old `1e-14` floor, which is
    /// exactly how a converging SCF's B-matrix was mistaken for singular.
    #[test]
    fn solve_linear_is_scale_invariant() {
        let n = 3;
        // Well-conditioned, symmetric-positive-definite-ish system.
        let a = vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.25, 0.5, 0.25, 2.0];
        let b = vec![1.0, 2.0, 3.0];

        let base = solve_linear(a.clone(), b.clone(), n).expect("well-conditioned solve");

        for scale in [1e-4, 1e-10, 1e-16, 1e6] {
            let a_s: Vec<f64> = a.iter().map(|v| v * scale).collect();
            let b_s: Vec<f64> = b.iter().map(|v| v * scale).collect();
            let got = solve_linear(a_s, b_s, n)
                .unwrap_or_else(|| panic!("scale {scale:e} spuriously reported singular"));
            for (i, (g, r)) in got.iter().zip(&base).enumerate() {
                assert!(
                    (g - r).abs() <= 1e-9 * r.abs().max(1.0),
                    "scale {scale:e}: x[{i}] = {g} vs unscaled {r}"
                );
            }
        }
    }

    /// A genuinely singular system must still be rejected — the relative test
    /// must not be so permissive that it accepts a rank-deficient B-matrix.
    #[test]
    fn solve_linear_still_rejects_singular() {
        // Row 2 is exactly 2× row 0: rank-deficient at any scale.
        let n = 3;
        let a = vec![1.0, 2.0, 3.0, 0.0, 1.0, 1.0, 2.0, 4.0, 6.0];
        let b = vec![1.0, 1.0, 2.0];
        assert!(
            solve_linear(a.clone(), b.clone(), n).is_none(),
            "singular system accepted"
        );

        // ...and the same holds after rescaling, in both directions.
        for scale in [1e-12, 1e8] {
            let a_s: Vec<f64> = a.iter().map(|v| v * scale).collect();
            let b_s: Vec<f64> = b.iter().map(|v| v * scale).collect();
            assert!(
                solve_linear(a_s, b_s, n).is_none(),
                "singular system accepted at scale {scale:e}"
            );
        }
    }

    /// When the full subspace is degenerate, `solve_diis_coeffs` must fall back
    /// to a smaller (newest-first) subspace rather than refusing outright.
    ///
    /// Models the converged-SCF situation directly: three "error vectors" whose
    /// Gram matrix is rank-1 in the two oldest directions but informative in the
    /// newest. The old code returned nothing here and killed DIIS permanently.
    #[test]
    fn degenerate_subspace_shrinks_instead_of_failing() {
        // Slots 0,1 carry identical directions (perfectly dependent); slot 2 is
        // independent. Gram entries: <i,j> = v_i · v_j with v_0 = v_1 = (1,0),
        // v_2 = (0,1) — scaled tiny to mimic a converged SCF.
        let s = 1e-9;
        let v = [[s, 0.0], [s, 0.0], [0.0, s]];
        let gram = |i: usize, j: usize| v[i][0] * v[j][0] + v[i][1] * v[j][1];

        let (c, kept) = solve_diis_coeffs(&[0, 1, 2], gram)
            .expect("must fall back to a smaller subspace, not give up");

        assert!(kept.len() >= 2, "kept subspace too small: {kept:?}");
        assert!(
            kept.len() < 3,
            "full degenerate subspace should not have solved: {kept:?}"
        );
        // DIIS coefficients over the kept vectors always sum to 1.
        let sum: f64 = c[..kept.len()].iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-8,
            "coefficients sum to {sum}, expected 1"
        );
        // The retained slots must be the NEWEST ones (a suffix of the input).
        assert_eq!(kept, vec![1, 2], "must keep the newest vectors");
    }

    #[test]
    fn test_diis_one_iteration() {
        let mut d = Diis::new(8);
        let f = Array2::eye(3);
        let err = Array2::zeros((3, 3));
        let out = d.step(&f, &err);
        assert_eq!(out, f);
    }

    #[test]
    fn test_diis_two_iterations() {
        let mut d = Diis::new(8);
        let f1 = Array2::eye(3);
        let err1 = Array2::zeros((3, 3));
        d.step(&f1, &err1);
        let f2 = Array2::eye(3) * 2.0;
        let err2 = Array2::zeros((3, 3));
        let out = d.step(&f2, &err2);
        assert_eq!(out.dim(), (3, 3));
    }

    // --- Reference (from-scratch) bookkeeping, kept only for cross-checking
    // the incremental ring-buffer implementation above. Mirrors the
    // pre-optimization `step`/`step_pair` logic exactly (full B recompute
    // every iteration, `remove(0)` eviction).
    struct RefDiis {
        max_subspace: usize,
        fock_hist: Vec<Array2<f64>>,
        err_hist: Vec<Array2<f64>>,
        fock_hist_b: Vec<Array2<f64>>,
        err_hist_b: Vec<Array2<f64>>,
    }

    impl RefDiis {
        fn new(max_subspace: usize) -> Self {
            RefDiis {
                max_subspace,
                fock_hist: Vec::new(),
                err_hist: Vec::new(),
                fock_hist_b: Vec::new(),
                err_hist_b: Vec::new(),
            }
        }

        fn step(&mut self, f: &Array2<f64>, err: &Array2<f64>) -> (Array2<f64>, Vec<f64>) {
            self.fock_hist.push(f.clone());
            self.err_hist.push(err.clone());
            if self.fock_hist.len() > self.max_subspace {
                self.fock_hist.remove(0);
                self.err_hist.remove(0);
            }
            let m = self.fock_hist.len();
            if m < 2 {
                return (f.clone(), vec![]);
            }
            let dim = m + 1;
            let mut a = vec![0.0f64; dim * dim];
            let mut rhs = vec![0.0f64; dim];
            for i in 0..m {
                for j in 0..m {
                    a[i * dim + j] = dot(&self.err_hist[i], &self.err_hist[j]);
                }
                a[i * dim + m] = 1.0;
                a[m * dim + i] = 1.0;
            }
            rhs[m] = 1.0;
            let b_flat = a.clone();
            let c = match solve_linear(a, rhs, dim) {
                Some(c) => c,
                None => return (self.fock_hist.last().unwrap().clone(), b_flat),
            };
            let shape = f.dim();
            let mut out = Array2::zeros(shape);
            for i in 0..m {
                out.scaled_add(c[i], &self.fock_hist[i]);
            }
            (out, b_flat)
        }

        fn step_pair(
            &mut self,
            f_a: &Array2<f64>,
            f_b: &Array2<f64>,
            err_a: &Array2<f64>,
            err_b: &Array2<f64>,
        ) -> ((Array2<f64>, Array2<f64>), Vec<f64>) {
            self.fock_hist.push(f_a.clone());
            self.err_hist.push(err_a.clone());
            self.fock_hist_b.push(f_b.clone());
            self.err_hist_b.push(err_b.clone());
            if self.fock_hist.len() > self.max_subspace {
                self.fock_hist.remove(0);
                self.err_hist.remove(0);
                self.fock_hist_b.remove(0);
                self.err_hist_b.remove(0);
            }
            let m = self.fock_hist.len();
            if m < 2 {
                return ((f_a.clone(), f_b.clone()), vec![]);
            }
            let dim = m + 1;
            let mut a = vec![0.0f64; dim * dim];
            let mut rhs = vec![0.0f64; dim];
            for i in 0..m {
                for j in 0..m {
                    a[i * dim + j] = dot(&self.err_hist[i], &self.err_hist[j])
                        + dot(&self.err_hist_b[i], &self.err_hist_b[j]);
                }
                a[i * dim + m] = 1.0;
                a[m * dim + i] = 1.0;
            }
            rhs[m] = 1.0;
            let b_flat = a.clone();
            let c = match solve_linear(a, rhs, dim) {
                Some(c) => c,
                None => {
                    return (
                        (
                            self.fock_hist.last().unwrap().clone(),
                            self.fock_hist_b.last().unwrap().clone(),
                        ),
                        b_flat,
                    )
                }
            };
            let mut out_a = Array2::zeros(f_a.dim());
            let mut out_b = Array2::zeros(f_b.dim());
            for i in 0..m {
                out_a.scaled_add(c[i], &self.fock_hist[i]);
                out_b.scaled_add(c[i], &self.fock_hist_b[i]);
            }
            ((out_a, out_b), b_flat)
        }
    }

    /// Recover the assembled B-matrix (dim = m+1 upper-left m x m block) from
    /// the new incremental implementation, by re-deriving it the same way
    /// `step` does internally: read back gram entries in logical order.
    fn assembled_b_from_new(d: &Diis) -> Vec<f64> {
        let live = d.err_hist.logical_order();
        let m = live.len();
        if m < 2 {
            return vec![];
        }
        let dim = m + 1;
        let mut a = vec![0.0f64; dim * dim];
        for (i, &si) in live.iter().enumerate() {
            for (j, &sj) in live.iter().enumerate() {
                a[i * dim + j] = d.gram.get(si, sj);
            }
            a[i * dim + m] = 1.0;
            a[m * dim + i] = 1.0;
        }
        a
    }

    fn assembled_b_pair_from_new(d: &Diis) -> Vec<f64> {
        let live = d.err_hist.logical_order();
        let m = live.len();
        if m < 2 {
            return vec![];
        }
        let dim = m + 1;
        let mut a = vec![0.0f64; dim * dim];
        for (i, &si) in live.iter().enumerate() {
            for (j, &sj) in live.iter().enumerate() {
                a[i * dim + j] = d.gram.get(si, sj) + d.gram_b.get(si, sj);
            }
            a[i * dim + m] = 1.0;
            a[m * dim + i] = 1.0;
        }
        a
    }

    /// Deterministic pseudo-random f64 in [-1, 1) from a simple LCG, so the
    /// test has no external RNG dependency.
    fn synthetic(seed: &mut u64) -> f64 {
        // xorshift64
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn synthetic_matrix(seed: &mut u64, n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |_| synthetic(seed))
    }

    #[test]
    fn incremental_b_matches_from_scratch_step() {
        let max_subspace = 5;
        let n_iters = 3 * max_subspace + 2; // exercise multiple full eviction cycles
        let dim = 4;
        let mut seed = 0xDEADBEEFu64;

        let mut d_ref = RefDiis::new(max_subspace);
        let mut d_new = Diis::new(max_subspace);

        for iter in 0..n_iters {
            let f = synthetic_matrix(&mut seed, dim);
            let err = synthetic_matrix(&mut seed, dim);

            let (out_ref, b_ref) = d_ref.step(&f, &err);
            let out_new = d_new.step(&f, &err);
            let b_new = assembled_b_from_new(&d_new);

            assert_eq!(
                b_ref.len(),
                b_new.len(),
                "B dimension mismatch at iter {iter}"
            );
            for (k, (br, bn)) in b_ref.iter().zip(b_new.iter()).enumerate() {
                assert!(
                    (br - bn).abs() < 1e-15,
                    "B mismatch at iter {iter}, entry {k}: ref={br} new={bn}"
                );
            }
            assert_eq!(out_ref.dim(), out_new.dim());
            for (a, b) in out_ref.iter().zip(out_new.iter()) {
                assert!(
                    (a - b).abs() < 1e-15,
                    "extrapolated F mismatch at iter {iter}: ref={a} new={b}"
                );
            }
        }
    }

    #[test]
    fn incremental_b_matches_from_scratch_step_pair() {
        let max_subspace = 4;
        let n_iters = 3 * max_subspace + 2;
        let dim = 3;
        let mut seed = 0xC0FFEE_u64;

        let mut d_ref = RefDiis::new(max_subspace);
        let mut d_new = Diis::new(max_subspace);

        for iter in 0..n_iters {
            let f_a = synthetic_matrix(&mut seed, dim);
            let f_b = synthetic_matrix(&mut seed, dim);
            let err_a = synthetic_matrix(&mut seed, dim);
            let err_b = synthetic_matrix(&mut seed, dim);

            let ((out_a_ref, out_b_ref), b_ref) = d_ref.step_pair(&f_a, &f_b, &err_a, &err_b);
            let (out_a_new, out_b_new) = d_new.step_pair(&f_a, &f_b, &err_a, &err_b);
            let b_new = assembled_b_pair_from_new(&d_new);

            assert_eq!(
                b_ref.len(),
                b_new.len(),
                "B dimension mismatch at iter {iter}"
            );
            for (k, (br, bn)) in b_ref.iter().zip(b_new.iter()).enumerate() {
                assert!(
                    (br - bn).abs() < 1e-15,
                    "B mismatch at iter {iter}, entry {k}: ref={br} new={bn}"
                );
            }
            for (a, b) in out_a_ref.iter().zip(out_a_new.iter()) {
                assert!((a - b).abs() < 1e-15, "F_a mismatch at iter {iter}");
            }
            for (a, b) in out_b_ref.iter().zip(out_b_new.iter()) {
                assert!((a - b).abs() < 1e-15, "F_b mismatch at iter {iter}");
            }
        }
    }

    #[test]
    fn ring_history_logical_order_matches_vec_remove0() {
        // Sanity-check the ring buffer's oldest-to-newest ordering against a
        // naive Vec + remove(0) model across pushes that both fill and wrap.
        let cap = 3;
        let mut ring = RingHistory::<i32>::new(cap);
        let mut naive: Vec<i32> = Vec::new();

        for v in 0..10 {
            ring.push(v);
            naive.push(v);
            if naive.len() > cap {
                naive.remove(0);
            }
            let order = ring.logical_order();
            let ring_vals: Vec<i32> = order.iter().map(|&s| *ring.get(s)).collect();
            assert_eq!(ring_vals, naive, "mismatch after pushing {v}");
        }
    }

    // ----- ADIIS / EDIIS ----------------------------------------------------

    /// The simplex minimizer must always return a valid convex combination:
    /// all coefficients ≥ 0 and summing to 1, for arbitrary (g, H).
    #[test]
    fn simplex_min_returns_valid_convex_combination() {
        let m = 4;
        // Non-symmetric H with mixed signs, arbitrary g.
        let g = vec![0.3, -1.2, 0.7, 0.1];
        let h = vec![
            0.0, -0.5, 0.2, 0.1, 0.4, 0.0, -0.3, 0.6, -0.1, 0.2, 0.0, -0.4, 0.3, -0.2, 0.5, 0.0,
        ];
        let c = minimize_on_simplex(&g, &h, m);
        assert_eq!(c.len(), m);
        let sum: f64 = c.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10, "coeffs must sum to 1, got {sum}");
        for (i, &ci) in c.iter().enumerate() {
            assert!(ci >= -1e-12, "coeff {i} must be ≥ 0, got {ci}");
        }
    }

    /// On a purely-linear objective (H = 0) over the simplex, the minimum is the
    /// vertex at the smallest g_i — the minimizer should put ~all weight there.
    #[test]
    fn simplex_min_linear_picks_smallest_g_vertex() {
        let m = 3;
        let g = vec![1.0, -2.0, 0.5]; // smallest is index 1
        let h = vec![0.0; m * m];
        let c = minimize_on_simplex(&g, &h, m);
        let sum: f64 = c.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10);
        assert!(
            c[1] > 0.99,
            "weight should collapse onto min-g vertex; c={c:?}"
        );
        assert!(c[0] < 1e-2 && c[2] < 1e-2, "other vertices ~0; c={c:?}");
    }

    /// EDIIS coefficients: build a synthetic history where one point has a much
    /// lower energy and near-zero energy-difference coupling to itself; the
    /// convex EDIIS solution must be a valid simplex point favoring the low-E
    /// point.
    #[test]
    fn ediis_coefficients_favor_low_energy_and_are_convex() {
        let n = 2;
        let mut ed = EnergyDiis::new(DiisFlavor::Ediis, 8);
        // Two distinct (F, D, E) with the SECOND much lower in energy.
        let f0 = Array2::from_shape_fn((n, n), |(i, j)| (i + j) as f64 * 0.1);
        let d0 = Array2::eye(n);
        let f1 = &f0 + &Array2::from_elem((n, n), 0.05);
        let d1 = &d0 * 1.2;
        ed.step(&f0, &d0, -1.0);
        let (_f, c) = ed.step(&f1, &d1, -5.0); // second is much lower
        assert_eq!(c.len(), 2);
        let sum: f64 = c.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-10,
            "EDIIS coeffs sum to 1, got {sum}"
        );
        assert!(c[0] >= -1e-12 && c[1] >= -1e-12, "EDIIS coeffs ≥ 0: {c:?}");
        assert!(
            c[1] > c[0],
            "lower-energy point should carry more weight: {c:?}"
        );
    }

    /// A Hartree–Fock history for the interpolant anchors: water/6-31G, the
    /// converged total density plus seeded symmetric perturbations (the
    /// identity holds for ANY symmetric D, idempotent or not, because the HF
    /// energy is exactly quadratic in D). Returns `(D_i, F_i, E_i)` with
    /// `F = h + J - ½K` and `E = ½<D, h + F> + E_nn`, the convention of the RHF
    /// loop, and a closure-free energy evaluator for an arbitrary `D`.
    struct HfHistory {
        h: Array2<f64>,
        e_nn: f64,
        prep: ferric_integrals::basis_bridge::PreparedBasis,
        bounds: crate::screening::SchwarzBounds,
        points: Vec<(Array2<f64>, Array2<f64>, f64)>,
    }

    impl HfHistory {
        fn fock_and_energy(&self, d: &Array2<f64>) -> (Array2<f64>, f64) {
            let ctx = ferric_core::parallel::ParallelContext::default();
            let n = d.nrows();
            let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
            crate::rhf::build_jk(&ctx, &self.prep, &self.bounds, 1e-14, d, &mut j, &mut k).unwrap();
            let f = &self.h + &j - &(0.5 * &k);
            let e = 0.5 * dot(d, &(&self.h + &f)) + self.e_nn;
            (f, e)
        }

        fn water(npts: usize) -> Self {
            use ferric_integrals::operator::Operator;
            let mol =
                ferric_core::mol::Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
            let bs = ferric_core::basis::bundled("6-31g").unwrap();
            let prep = ferric_integrals::basis_bridge::PreparedBasis::new(&mol, &bs).unwrap();
            let op = Operator::coulomb();
            let bounds = crate::screening::SchwarzBounds::compute(op, &prep).unwrap();
            let ctx = ferric_core::parallel::ParallelContext::default();
            let r = crate::rhf::solve_rhf(
                &ctx,
                &mol,
                &prep,
                op,
                &bounds,
                &crate::rhf::RhfConfig::default(),
            )
            .unwrap();
            let d0 = r.density_r().clone();
            let mut hist = HfHistory {
                h: ferric_integrals::oneelectron::hcore(&prep),
                e_nn: mol.nuclear_repulsion(),
                prep,
                bounds,
                points: Vec::new(),
            };
            let n = d0.nrows();
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            for _ in 0..npts {
                let x = synthetic_matrix(&mut seed, n);
                let d = &d0 + &(0.05 * (&x + &x.t()));
                let (f, e) = hist.fock_and_energy(&d);
                hist.points.push((d, f, e));
            }
            hist
        }
    }

    /// Seeded interior points of the `m`-simplex (plus the barycentre).
    fn convex_points(m: usize) -> Vec<Vec<f64>> {
        let mut seed = 0x0123_4567_89ab_cdefu64;
        let mut out = vec![vec![1.0 / m as f64; m]];
        for _ in 0..5 {
            let w: Vec<f64> = (0..m).map(|_| synthetic(&mut seed).abs() + 0.05).collect();
            let s: f64 = w.iter().sum();
            out.push(w.iter().map(|x| x / s).collect());
        }
        out
    }

    /// EDIIS interpolant anchor. For Hartree–Fock the energy is exactly
    /// quadratic in the density, so the EDIIS model at any convex `c` must
    /// equal the HF energy of `Σ c_i D_i` to round-off. With ferric's total
    /// (occupation-2) density and `F = ∂E/∂D` that requires
    /// `H_ij = -½<D_i - D_j, F_i - F_j>` (model `-¼ Σ c_i c_j <ΔD, ΔF>`);
    /// the former `H_ij = -<ΔD, ΔF>` (Kudin–Scuseria–Cancès's `-½` model,
    /// written for a Fock matrix that is half the gradient of their density)
    /// doubled the curvature and missed by the whole quadratic term.
    /// The quadratic term is checked to be far above the tolerance, so a wrong
    /// factor cannot pass. Derivation: book §8.1, scripts/ediis_interpolant_sympy.py.
    #[test]
    fn ediis_model_equals_hf_energy_of_the_interpolated_density() {
        let hist = HfHistory::water(4);
        let mut ed = EnergyDiis::new(DiisFlavor::Ediis, 8);
        for (d, f, e) in &hist.points {
            ed.step(f, d, *e);
        }
        for c in convex_points(hist.points.len()) {
            let mut dc = Array2::<f64>::zeros(hist.points[0].0.dim());
            let mut lin = 0.0;
            for (ci, (d, _, e)) in c.iter().zip(&hist.points) {
                dc.scaled_add(*ci, d);
                lin += ci * e;
            }
            let (_, e_exact) = hist.fock_and_energy(&dc);
            let model = ed.model_energy(&c);
            assert!(
                (e_exact - lin).abs() > 1e-3,
                "quadratic term too small to discriminate the factor: {}",
                e_exact - lin
            );
            assert!(
                (model - e_exact).abs() < 1e-9,
                "EDIIS model {model:.12} != E(sum c D) {e_exact:.12} (diff {:.3e}, \
                 quadratic part {:.3e}) at c={c:?}",
                model - e_exact,
                e_exact - lin
            );
        }
    }

    /// ADIIS carries a uniform factor 2: `E_n + ½ f_ADIIS(c)` is the exact HF
    /// energy of `Σ c_i D_i` (second-order Taylor about the newest point, exact
    /// for a quadratic functional). The factor does not move the minimizer.
    #[test]
    fn adiis_model_is_twice_the_hf_energy_change_from_the_newest_point() {
        let hist = HfHistory::water(4);
        let mut ad = EnergyDiis::new(DiisFlavor::Adiis, 8);
        for (d, f, e) in &hist.points {
            ad.step(f, d, *e);
        }
        let e_n = hist.points.last().unwrap().2;
        for c in convex_points(hist.points.len()) {
            let mut dc = Array2::<f64>::zeros(hist.points[0].0.dim());
            for (ci, (d, _, _)) in c.iter().zip(&hist.points) {
                dc.scaled_add(*ci, d);
            }
            let (_, e_exact) = hist.fock_and_energy(&dc);
            let model = e_n + 0.5 * ad.model_energy(&c);
            assert!(
                (model - e_exact).abs() < 1e-9,
                "ADIIS E_n + model/2 = {model:.12} != E(sum c D) {e_exact:.12} at c={c:?}"
            );
        }
    }

    /// ADIIS coefficients over a synthetic history must also form a valid convex
    /// combination, with the reference (newest) point receiving finite weight.
    #[test]
    fn adiis_coefficients_are_convex() {
        let n = 3;
        let mut ad = EnergyDiis::new(DiisFlavor::Adiis, 8);
        let mut seed = 0x1234_5678u64;
        for _ in 0..4 {
            let f = synthetic_matrix(&mut seed, n);
            let d = synthetic_matrix(&mut seed, n);
            let e = synthetic(&mut seed);
            let (_f, c) = ad.step(&f, &d, e);
            let sum: f64 = c.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-10,
                "ADIIS coeffs sum to 1, got {sum}"
            );
            for &ci in &c {
                assert!(ci >= -1e-12, "ADIIS coeff ≥ 0: {c:?}");
            }
        }
    }

    /// #411 at the mixing step: EDIIS handed a history whose OLDEST entry has an
    /// absurdly low energy (a non-idempotent guess) puts all its weight there, so
    /// the extrapolated Fock is the OLD Fock and the next density repeats.
    /// `step_checked(.., false)` keeps that entry out, so the driver returns the
    /// newest Fock instead. The unchecked path is the defect witness.
    #[test]
    fn a_vetoed_entry_never_reaches_the_energy_history() {
        let n = 2;
        let f0 = Array2::from_shape_fn((n, n), |(i, j)| (i + j) as f64 * 0.1);
        let f1 = &f0 + &Array2::from_elem((n, n), 0.05);
        let d0 = Array2::eye(n);
        let d1 = &d0 * 0.9;
        let err = Array2::from_elem((n, n), 0.5); // large: stay in the energy regime
                                                  // Witness: trusted guess entry at E=-100 vs a later E=-5 => c = [1, 0].
        let mut bad = DiisDriver::new(DiisFlavor::Ediis, 8, 1e-1);
        bad.step_checked(&f0, &err, &d0, -100.0, 0.5, true);
        let out_bad = bad.step_checked(&f1, &err, &d1, -5.0, 0.5, true);
        assert!(
            (&out_bad - &f0).iter().all(|v| v.abs() < 1e-6),
            "witness: the low-energy guess captured the extrapolation"
        );
        // Vetoed: the guess is not in the history, so the step is the newest Fock.
        let mut ok = DiisDriver::new(DiisFlavor::Ediis, 8, 1e-1);
        ok.step_checked(&f0, &err, &d0, -100.0, 0.5, false);
        let out_ok = ok.step_checked(&f1, &err, &d1, -5.0, 0.5, true);
        assert_eq!(out_ok, f1);
    }

    /// The idempotency vet: a projector in the S metric passes, a scaled one does not.
    /// A NaN switch is the never-switch regime (NaN compares below nothing), so
    /// it gets the infinite-switch bound, not a NaN bound that would disable
    /// the veto.
    #[test]
    fn a_nan_switch_is_normalised_to_the_never_switch_regime() {
        let nan = DiisDriver::new(DiisFlavor::Ediis, 8, f64::NAN);
        let inf = DiisDriver::new(DiisFlavor::Ediis, 8, f64::INFINITY);
        assert_eq!(
            nan.commutator_veto_bound(),
            Some(INFINITE_SWITCH_VETO_BOUND)
        );
        assert_eq!(nan.commutator_veto_bound(), inf.commutator_veto_bound());
        // The step itself must follow the +inf driver bit for bit (the energy
        // variant steers), not drop to Pulay on `err_max >= NaN` being false.
        let n = 2;
        let f0 = Array2::from_shape_fn((n, n), |(i, j)| (i + j) as f64 * 0.1);
        let f1 = &f0 + &Array2::from_elem((n, n), 0.05);
        let err = Array2::from_elem((n, n), 0.5);
        let (mut a, mut b) = (nan, inf);
        let (d0, d1) = (Array2::eye(n), Array2::eye(n) * 0.9);
        for (f, d, e) in [(&f0, &d0, -100.0), (&f1, &d1, -5.0)] {
            let x = a.step_checked(f, &err, d, e, 0.5, true);
            let y = b.step_checked(f, &err, d, e, 0.5, true);
            assert_eq!(x, y);
        }
    }

    #[test]
    fn veto_bound_and_pulay_fallback() {
        let pulay = DiisDriver::new(DiisFlavor::Pulay, 8, 1e-1);
        assert_eq!(pulay.commutator_veto_bound(), None);
        let mut e = DiisDriver::new(DiisFlavor::Ediis, 8, 1e-1);
        assert_eq!(e.commutator_veto_bound(), Some(1e-1));
        let inf = DiisDriver::new(DiisFlavor::Adiis, 8, f64::INFINITY);
        assert_eq!(
            inf.commutator_veto_bound(),
            Some(INFINITE_SWITCH_VETO_BOUND)
        );
        // After the fallback the driver is pure Pulay: no energy history is
        // consulted, no veto bound, and the step equals a FRESH Pulay driver's.
        let n = 2;
        let f0 = Array2::from_shape_fn((n, n), |(i, j)| (i + j) as f64 * 0.1);
        let err = Array2::from_elem((n, n), 0.5);
        let d = Array2::eye(n);
        e.step(&f0, &err, &d, -100.0, 0.5);
        e.fall_back_to_pulay();
        assert!(!e.uses_energy_history());
        assert_eq!(e.commutator_veto_bound(), None);
        let mut ref_p = DiisDriver::new(DiisFlavor::Pulay, 8, 1e-1);
        let f1 = &f0 + &Array2::from_elem((n, n), 0.05);
        let a = e.step(&f1, &err, &d, -5.0, 0.5);
        let b = ref_p.step(&f1, &err, &d, -5.0, 0.5);
        assert_eq!(a, b);
    }

    #[test]
    fn idempotency_check_separates_projectors_from_scaled_densities() {
        let s = Array2::eye(3);
        let mut d = Array2::zeros((3, 3));
        d[(0, 0)] = 2.0; // D = 2 c c^T with c = e0, S = I: D S D = 2 D
        assert!(is_idempotent_closed_shell(&d, &s, 1e-6));
        assert!(!is_idempotent_closed_shell(&(&d * 1.25), &s, 1e-6));
    }

    /// The extrapolated Fock returned by EnergyDiis::step must equal Σ c_i F_i.
    #[test]
    fn energy_diis_fock_is_convex_combo_of_history() {
        let n = 2;
        let mut ad = EnergyDiis::new(DiisFlavor::Adiis, 8);
        let f0 = Array2::from_elem((n, n), 1.0);
        let f1 = Array2::from_elem((n, n), 3.0);
        let d0 = Array2::eye(n);
        let d1 = &d0 * 2.0;
        ad.step(&f0, &d0, -1.0);
        let (f_out, c) = ad.step(&f1, &d1, -1.5);
        // Reconstruct expected Σ c_i F_i (history order: f0 then f1).
        let expected = c[0] * &f0 + c[1] * &f1;
        for (a, b) in f_out.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-12, "Fock ≠ Σ c_i F_i: {a} vs {b}");
        }
    }

    /// DiisDriver with switch_thresh = 0 must be byte-identical to plain Diis —
    /// the default SCF path must be unperturbed by the new driver.
    #[test]
    fn driver_pure_pulay_matches_plain_diis() {
        let max_subspace = 5;
        let n_iters = 3 * max_subspace + 2;
        let dim = 4;
        let mut seed = 0xABCDEFu64;

        let mut plain = Diis::new(max_subspace);
        // flavor=Pulay forces switch_thresh internally to 0.
        let mut driver = DiisDriver::new(DiisFlavor::Pulay, max_subspace, 1e-1);

        for _ in 0..n_iters {
            let f = synthetic_matrix(&mut seed, dim);
            let err = synthetic_matrix(&mut seed, dim);
            let d = synthetic_matrix(&mut seed, dim);
            let energy = synthetic(&mut seed);
            let err_max = err.iter().map(|v| v.abs()).fold(0.0, f64::max);

            let out_plain = plain.step(&f, &err);
            let out_driver = driver.step(&f, &err, &d, energy, err_max);
            for (a, b) in out_plain.iter().zip(out_driver.iter()) {
                assert!(
                    (a - b).abs() < 1e-15,
                    "driver(Pulay) ≠ plain DIIS: {a} vs {b}"
                );
            }
        }
    }

    /// Above the switch threshold the driver returns the energy-DIIS Fock; below
    /// it, the plain-Pulay Fock. Verify the crossover picks the right branch.
    #[test]
    fn driver_switches_at_threshold() {
        let dim = 3;
        let mut seed = 0x55AA_55AAu64;
        let mut driver = DiisDriver::new(DiisFlavor::Ediis, 6, 1e-2);

        // Independent references to compare each branch.
        let mut ref_pulay = Diis::new(6);
        let mut ref_energy = EnergyDiis::new(DiisFlavor::Ediis, 6);

        for iter in 0..5 {
            let f = synthetic_matrix(&mut seed, dim);
            let err = synthetic_matrix(&mut seed, dim);
            let d = synthetic_matrix(&mut seed, dim);
            let energy = synthetic(&mut seed);
            // Force above-threshold for first 3 iters, below for the rest.
            let err_max = if iter < 3 { 1.0 } else { 1e-6 };

            let out = driver.step(&f, &err, &d, energy, err_max);
            let ref_p = ref_pulay.step(&f, &err);
            let (ref_e, _c) = ref_energy.step(&f, &d, energy);

            if iter < 2 {
                // First iter both return f unchanged (single history entry);
                // from iter 1 the energy branch is active above threshold.
                continue;
            }
            let expect = if err_max >= 1e-2 { &ref_e } else { &ref_p };
            for (a, b) in out.iter().zip(expect.iter()) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "wrong branch at iter {iter}: {a} vs {b}"
                );
            }
        }
    }

    /// `switch_thresh = INFINITY` is documented on `DiisDriver` as selecting the
    /// energy variant only. It previously ran pure Pulay instead: the dispatch
    /// test was `err_max >= switch_thresh`, and no finite `err_max` is ever
    /// `>= INFINITY`, so the energy branch was unreachable. The bug was
    /// invisible to a same-flavor A/B (both arms returned the Pulay matrix and
    /// so agreed bit-for-bit), which is exactly what made it survive.
    #[test]
    fn infinite_switch_thresh_selects_energy_variant_not_pulay() {
        let n = 4;
        let mk = |seed: f64| {
            Array2::from_shape_fn((n, n), |(i, j)| ((i * n + j) as f64 * 0.37 + seed).sin())
        };
        let drive = |flavor: DiisFlavor, thresh: f64| -> Array2<f64> {
            let mut drv = DiisDriver::new(flavor, 8, thresh);
            let mut last = Array2::<f64>::zeros((n, n));
            for it in 0..5 {
                last = drv.step(
                    &mk(it as f64),
                    &mk(it as f64 + 10.0),
                    &mk(it as f64 + 20.0),
                    -100.0 - it as f64,
                    // Well below any finite threshold used here, so only the
                    // INFINITY special-case can route to the energy variant.
                    1.0,
                );
            }
            last
        };

        let pulay = drive(DiisFlavor::Pulay, 1e-1);
        let adiis_inf = drive(DiisFlavor::Adiis, f64::INFINITY);
        let ediis_inf = drive(DiisFlavor::Ediis, f64::INFINITY);

        let maxdiff = |a: &Array2<f64>, b: &Array2<f64>| {
            (a - b).iter().map(|v| v.abs()).fold(0.0f64, f64::max)
        };
        assert!(
            maxdiff(&adiis_inf, &pulay) > 1e-8,
            "ADIIS with switch_thresh=INFINITY must not fall back to Pulay"
        );
        assert!(
            maxdiff(&ediis_inf, &pulay) > 1e-8,
            "EDIIS with switch_thresh=INFINITY must not fall back to Pulay"
        );
    }

    #[test]
    fn reset_clears_ring_and_gram_cache() {
        let mut d = Diis::new(3);
        let f1 = Array2::eye(2);
        let err1 = Array2::from_elem((2, 2), 0.1);
        d.step(&f1, &err1);
        let f2 = Array2::eye(2) * 2.0;
        let err2 = Array2::from_elem((2, 2), 0.2);
        d.step(&f2, &err2);

        d.reset();
        assert_eq!(d.err_hist.len(), 0);

        // After reset, behaves like a fresh Diis: first step returns f unchanged.
        let f3 = Array2::eye(2) * 3.0;
        let err3 = Array2::zeros((2, 2));
        let out = d.step(&f3, &err3);
        assert_eq!(out, f3);
    }

    // --- Item: allocation-free, parallel `Diis::step` (bit-identity anchors) ---

    fn in_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(f)
    }

    fn rect_matrix(seed: &mut u64, rows: usize, cols: usize) -> Array2<f64> {
        Array2::from_shape_fn((rows, cols), |_| synthetic(seed))
    }

    /// `dot` is `(a * b).sum()` bit for bit: every length mod 8 (the tail),
    /// long vectors, and the non-standard-layout fallback.
    #[test]
    fn dot_is_bitwise_the_product_sum() {
        let mut seed = 0x5EED_1234u64;
        let mut lengths: Vec<usize> = (0..40).collect();
        lengths.extend([1000, 4097, 70_001]);
        for len in lengths {
            let a = rect_matrix(&mut seed, len, 1);
            let b = rect_matrix(&mut seed, len, 1);
            assert_eq!(
                dot(&a, &b).to_bits(),
                (&a * &b).sum().to_bits(),
                "len {len}"
            );
        }
        let a = rect_matrix(&mut seed, 13, 7);
        let b = rect_matrix(&mut seed, 7, 13).reversed_axes();
        assert_eq!(
            dot(&a, &b).to_bits(),
            (&a * &b).sum().to_bits(),
            "f-order rhs"
        );
    }

    /// The pre-change `Diis::step`/`step_pair`, kept verbatim as the bit
    /// reference: owned clones into the ring, `(a * b).sum()` B row, serial
    /// zero + `scaled_add` extrapolation.
    struct SerialDiis {
        fock: RingHistory<Array2<f64>>,
        err: RingHistory<Array2<f64>>,
        fock_b: RingHistory<Array2<f64>>,
        err_b: RingHistory<Array2<f64>>,
        gram: GramCache,
        gram_b: GramCache,
    }

    impl SerialDiis {
        fn new(cap: usize) -> Self {
            SerialDiis {
                fock: RingHistory::new(cap),
                err: RingHistory::new(cap),
                fock_b: RingHistory::new(cap),
                err_b: RingHistory::new(cap),
                gram: GramCache::new(cap),
                gram_b: GramCache::new(cap),
            }
        }

        fn row(g: &mut GramCache, slot: usize, live: &[usize], h: &RingHistory<Array2<f64>>) {
            let cap = g.capacity;
            for &o in live {
                let d = (h.get(slot) * h.get(o)).sum();
                g.values[slot * cap + o] = d;
                g.values[o * cap + slot] = d;
            }
        }

        fn combine(c: &[f64], kept: &[usize], h: &RingHistory<Array2<f64>>) -> Array2<f64> {
            let mut out = Array2::zeros(h.get(kept[0]).dim());
            for (i, &si) in kept.iter().enumerate() {
                out.scaled_add(c[i], h.get(si));
            }
            out
        }

        fn step(&mut self, f: &Array2<f64>, e: &Array2<f64>) -> Array2<f64> {
            self.fock.push(f.clone());
            let slot = self.err.push(e.clone());
            let live = self.err.logical_order();
            Self::row(&mut self.gram, slot, &live, &self.err);
            if live.len() < 2 {
                return f.clone();
            }
            let Some((c, kept)) = solve_diis_coeffs(&live, |i, j| self.gram.get(i, j)) else {
                return self.fock.last().clone();
            };
            Self::combine(&c, &kept, &self.fock)
        }

        fn step_pair(
            &mut self,
            fa: &Array2<f64>,
            fb: &Array2<f64>,
            ea: &Array2<f64>,
            eb: &Array2<f64>,
        ) -> (Array2<f64>, Array2<f64>) {
            self.fock.push(fa.clone());
            let slot = self.err.push(ea.clone());
            self.fock_b.push(fb.clone());
            self.err_b.push(eb.clone());
            let live = self.err.logical_order();
            Self::row(&mut self.gram, slot, &live, &self.err);
            Self::row(&mut self.gram_b, slot, &live, &self.err_b);
            if live.len() < 2 {
                return (fa.clone(), fb.clone());
            }
            let solved =
                solve_diis_coeffs(&live, |i, j| self.gram.get(i, j) + self.gram_b.get(i, j));
            let Some((c, kept)) = solved else {
                return (self.fock.last().clone(), self.fock_b.last().clone());
            };
            (
                Self::combine(&c, &kept, &self.fock),
                Self::combine(&c, &kept, &self.fock_b),
            )
        }
    }

    /// `Diis::step` and `step_pair` return the pre-change bits on 1, 3 and 6
    /// threads, through several ring evictions, for a CC-like long column
    /// (longer than the element-wise task chunk, length not a multiple of 8) and a
    /// small square SCF-like matrix.
    #[test]
    fn step_is_bitwise_the_serial_reference() {
        for (rows, cols) in [(70_001usize, 1usize), (37, 37)] {
            let mut seed = 0xD115_0001u64 ^ rows as u64;
            let inputs: Vec<[Array2<f64>; 4]> = (0..11)
                .map(|_| {
                    // Shrinking errors, like a converging iteration.
                    [
                        rect_matrix(&mut seed, rows, cols),
                        rect_matrix(&mut seed, rows, cols),
                        rect_matrix(&mut seed, rows, cols) * 0.1,
                        rect_matrix(&mut seed, rows, cols) * 0.1,
                    ]
                })
                .collect();
            let mut reference = SerialDiis::new(4);
            let want: Vec<(Array2<f64>, Array2<f64>, Array2<f64>)> = {
                let mut pair_ref = SerialDiis::new(4);
                inputs
                    .iter()
                    .map(|[fa, fb, ea, eb]| {
                        let single = reference.step(fa, ea);
                        let (pa, pb) = pair_ref.step_pair(fa, fb, ea, eb);
                        (single, pa, pb)
                    })
                    .collect()
            };
            for threads in [1usize, 3, 6] {
                in_pool(threads, || {
                    let mut single = Diis::new(4);
                    let mut pair = Diis::new(4);
                    let mut in_place = Diis::new(4);
                    for (it, ([fa, fb, ea, eb], (w, wa, wb))) in
                        inputs.iter().zip(&want).enumerate()
                    {
                        let got = single.step(fa, ea);
                        let (ga, gb) = pair.step_pair(fa, fb, ea, eb);
                        let mut over = fa.clone();
                        in_place.try_step_in_place(&mut over, ea).unwrap();
                        let same = |x: &Array2<f64>, y: &Array2<f64>| {
                            x.iter()
                                .zip(y.iter())
                                .all(|(p, q)| p.to_bits() == q.to_bits())
                        };
                        assert!(
                            same(&got, w),
                            "{rows}x{cols} step, {threads} threads, iter {it}"
                        );
                        assert!(same(&over, w), "{rows}x{cols} in place, iter {it}");
                        assert!(
                            same(&ga, wa),
                            "{rows}x{cols} step_pair a, {threads} threads, iter {it}"
                        );
                        assert!(
                            same(&gb, wb),
                            "{rows}x{cols} step_pair b, {threads} threads, iter {it}"
                        );
                    }
                });
            }
        }
    }

    // --- Item: the shared DIIS commutator ---

    /// Symmetric test matrix.
    fn sym(seed: &mut u64, n: usize) -> Array2<f64> {
        let a = rect_matrix(seed, n, n);
        &a + &a.t()
    }

    /// `max|x - y|`.
    fn max_abs_diff(x: &Array2<f64>, y: &Array2<f64>) -> f64 {
        x.iter()
            .zip(y.iter())
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
    }

    fn fro(x: &Array2<f64>) -> f64 {
        x.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    /// The commutator, both forms (dense D: `G = (F D) S`; occupied factor:
    /// `G = s (F C)(S C)ᵀ`), equals the four-product `F D S − S D F` the
    /// solvers used to form.
    ///
    /// Bound. Each element of a computed product `X Y` of inner dimension m
    /// carries at most `γ_m |X| |Y|` (entry-wise, `γ_m ≈ m u`), and the
    /// entry-wise bounds chain through `‖|X||Y|‖ ≤ ‖X‖_F ‖Y‖_F`. The reference
    /// and the new form each form two triple products, each with two
    /// roundings of inner dimension ≤ n, so `max|Δ| ≤ 2 · 2 · 2 n u ‖F‖_F
    /// ‖D‖_F ‖S‖_F` (the factored path's `D` is itself `fl(s C Cᵀ)`, one more
    /// `k u` term inside the same bound since k < n). The test uses that bound,
    /// `8 n u ‖F‖‖D‖‖S‖`; the measured error sits orders of magnitude below it.
    /// Also: the result is exactly antisymmetric, and the factored path is
    /// not the dense path's bits (it really ran).
    #[test]
    fn fds_commutator_matches_the_four_product_form() {
        let u = f64::EPSILON / 2.0;
        for &(n, k, scale) in &[
            (150usize, 37usize, 2.0f64),
            (70, 9, 1.0),
            (5, 2, 2.0),
            (6, 0, 1.0),
        ] {
            let mut seed = 0xC0FF_EE00u64 ^ (n * 31 + k) as u64;
            let f = sym(&mut seed, n);
            let s = &sym(&mut seed, n) * 0.05 + &Array2::<f64>::eye(n);
            let c = rect_matrix(&mut seed, n, k);
            let d = scale * c.dot(&c.t());
            let reference = &f.dot(&d).dot(&s) - &s.dot(&d).dot(&f);
            let bound = 8.0 * n as f64 * u * fro(&f) * fro(&d).max(1.0) * fro(&s);
            let mut scratch = CommutatorScratch::default();
            let mut dense = Array2::zeros((1, 1));
            let mut factored = Array2::zeros((1, 1));
            fds_commutator(&f, &s, &d, None, &mut scratch, &mut dense);
            fds_commutator(&f, &s, &d, Some((&c, scale)), &mut scratch, &mut factored);
            for (name, e) in [("dense", &dense), ("factored", &factored)] {
                let dev = max_abs_diff(e, &reference);
                assert!(
                    dev <= bound,
                    "n={n} k={k} {name}: max|dE| {dev:e} > bound {bound:e}"
                );
                let asym = e + &e.t();
                assert!(
                    asym.iter().all(|v| *v == 0.0),
                    "n={n} {name}: not exactly antisymmetric"
                );
            }
            if k > 0 && n > 10 {
                assert!(
                    max_abs_diff(&dense, &factored) > 0.0,
                    "n={n}: factored path did not run"
                );
            }
        }
    }

    /// The commutator is the same bits on 1..=6 threads, both forms. The
    /// shapes make a thread-derived split land on odd and uneven blocks.
    #[test]
    fn fds_commutator_is_thread_count_invariant() {
        let (n, k) = (150usize, 37usize);
        let mut seed = 0xBEEF_0042u64;
        let f = sym(&mut seed, n);
        let s = &sym(&mut seed, n) * 0.05 + &Array2::<f64>::eye(n);
        let c = rect_matrix(&mut seed, n, k);
        let d = 2.0 * c.dot(&c.t());
        let run = |threads: usize| {
            in_pool(threads, || {
                let mut scratch = CommutatorScratch::default();
                let (mut a, mut b) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
                fds_commutator(&f, &s, &d, None, &mut scratch, &mut a);
                fds_commutator(&f, &s, &d, Some((&c, 2.0)), &mut scratch, &mut b);
                (a, b)
            })
        };
        let (a1, b1) = run(1);
        for threads in 2..=6 {
            let (a, b) = run(threads);
            let same = |x: &Array2<f64>, y: &Array2<f64>| {
                x.iter()
                    .zip(y.iter())
                    .all(|(p, q)| p.to_bits() == q.to_bits())
            };
            assert!(same(&a, &a1), "dense form differs at {threads} threads");
            assert!(same(&b, &b1), "factored form differs at {threads} threads");
        }
    }

    /// The ROHF error from the occupied-column factorization equals the
    /// chain `S C (g − gᵀ) Cᵀ S` the solver formed, within the same
    /// derivation as `fds_commutator_matches_the_four_product_form` (four
    /// products of inner dimension ≤ n each side: `16 n u ‖S‖²‖C‖²‖g‖`), is
    /// exactly antisymmetric, and is the same bits on 1..=6 threads.
    #[test]
    fn rohf_error_matches_the_chain() {
        let u = f64::EPSILON / 2.0;
        let (n, m, nocc) = (150usize, 150usize, 41usize);
        let mut seed = 0x0A0B_0C0Du64;
        let s = &sym(&mut seed, n) * 0.05 + &Array2::<f64>::eye(n);
        let c = rect_matrix(&mut seed, n, m);
        let mut g = rect_matrix(&mut seed, m, m);
        g.slice_mut(ndarray::s![.., nocc..]).fill(0.0);
        let g_anti = &g - &g.t();
        let chain = s.dot(&c).dot(&g_anti).dot(&c.t()).dot(&s);
        let run = |threads: usize| {
            in_pool(threads, || {
                let mut scratch = CommutatorScratch::default();
                let mut err = Array2::zeros((0, 0));
                rohf_error(&s, &c, &g, nocc, &mut scratch, &mut err);
                err
            })
        };
        let e1 = run(1);
        let bound = 16.0 * n as f64 * u * fro(&s).powi(2) * fro(&c).powi(2) * fro(&g);
        let dev = max_abs_diff(&e1, &chain);
        assert!(dev <= bound, "max|dE| {dev:e} > bound {bound:e}");
        assert!(
            (&e1 + &e1.t()).iter().all(|v| *v == 0.0),
            "not exactly antisymmetric"
        );
        for threads in 2..=6 {
            let e = run(threads);
            assert!(
                e.iter()
                    .zip(e1.iter())
                    .all(|(p, q)| p.to_bits() == q.to_bits()),
                "differs at {threads} threads"
            );
        }
    }
}
