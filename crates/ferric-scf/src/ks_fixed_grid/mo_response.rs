//! The response kernel in the molecular-orbital form the CPKS iterates in.
//!
//! A CPKS trial vector is a rotation `U` (rows: a set of MOs `r`, columns:
//! the occupied `i`) whose AO density is
//! `D1 = occ (C_r U C_oᵀ + C_o Uᵀ C_rᵀ)`. With the MOs on the grid,
//! `φ_p = Σ_μ C_μp χ_μ`, evaluated once per Hessian ([`MoTable`]), its
//! density and gradient on the points are
//!
//! ```text
//!   ρ1  = 2 occ Σ_i φ_i φ̃_i,                     φ̃_i = Σ_r U_ri φ_r
//!   ∇ρ1 = 2 occ Σ_i (∇φ_i φ̃_i + φ_i ∇φ̃_i),       ∇φ̃_i = Σ_r U_ri ∇φ_r
//! ```
//!
//! and the potential `V[F, G]` (the same pointwise weights the AO route
//! computes) projected to MO rows `p` of a chosen set and occupied columns is
//!
//! ```text
//!   (Cᵀ V C_o)_pi = Σ_g φ_p (F φ_i + G·∇φ_i) + Σ_γ Σ_g ∂γφ_p (G_γ φ_i).
//! ```
//!
//! Per point and density that is eight `nocc × n_r` products for a GGA (two
//! for an LDA) where the AO route ([`super::response_block`]) does two
//! `nbf × nbf` ones, and the pointwise work runs over `nocc` rows, not `nbf`.
//! The AO route is the oracle (`mo_product_equals_the_projected_ao_product`).
//!
//! Every density of a block is put on the points of a chunk with one product
//! per plane (`[U_1ᵀ; …; U_nᵀ] Φ_r`), and contracted back with one product per
//! plane; each density's result is the sum of its chunk contributions added
//! in chunk order.
//!
//! Memory: the table holds `nmo × npts` doubles per plane (1 for an LDA, 4 for
//! a GGA) per spin. It is a store of the shared tensor layer
//! ([`ferric_tensors::store`]) whose rows are the point chunks, so it lives in
//! memory when the budget holds it, else on scratch disk, else each panel is
//! evaluated again whenever it is read. The chunks, the AO batches behind them
//! and the order they are added in are the same on every tier and at every
//! panel width, so the tier cannot change a bit. A chunk holds, per density,
//! `8 nocc × RESPONSE_CHUNK` doubles of planes and two `nmo × nocc` results;
//! [`mo_block_width`] caps the densities per pass so that [`MAX_BATCH_BAND`]
//! chunks of them stay within [`super::response_block::RESPONSE_BLOCK_BYTES`].
//! None of these reads the thread count.

use super::response_block::{column_dots, PointDensities, PotentialWeights, RESPONSE_BLOCK_BYTES};
use super::{
    eval_ao, fold_batches, Ao, FixedGridKs, Level, XcGeometry, BATCH, MAX_BATCH_BAND,
    RESPONSE_CHUNK,
};
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::memory::pool::{try_reserve_global, Reservation};
use ferric_core::FerricError;
use ferric_tensors::store::{decide_all, PanelStore, Panels, Residency, StoreWant, Tier};
use ndarray::{s, Array2, Array3, ArrayView2, ArrayView3, ArrayViewMut2, Axis, Zip};
use std::ops::Range;

/// Plan and trace label of the table's store.
pub(crate) const MO_TABLE_LABEL: &str = "Kohn-Sham response orbitals [point chunk][plane p g]";

/// Store rows (point chunks) one AO batch fills. A panel is a whole number of
/// batches, so a recomputed panel evaluates the batches the stored one did.
const ROWS_PER_BATCH: usize = BATCH / RESPONSE_CHUNK;
const _: () = assert!(BATCH.is_multiple_of(RESPONSE_CHUNK));

/// Which MOs a rotation's rows, or a result's rows, run over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoRows {
    /// The occupied MOs `0..nocc`.
    Occupied,
    /// The virtual MOs `nocc..nmo`.
    Virtual,
    /// Every MO.
    All,
}

/// What the memory of the response table is decided from.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResponseBudget {
    /// The run's memory budget when it is set.
    pub explicit: Option<usize>,
    /// Bytes the caller charges to the pool after the table is placed. The
    /// table leaves memory before it takes their room.
    pub beside_bytes: usize,
}

/// The sizes of a table: its spins, planes and points.
struct MoLayout {
    /// `(nmo, nocc)` of each spin (one for a restricted reference).
    spins: Vec<(usize, usize)>,
    gga: bool,
    npts: usize,
}

impl MoLayout {
    /// `φ`, and `∂γφ` for a GGA.
    fn planes(&self) -> usize {
        if self.gga {
            4
        } else {
            1
        }
    }

    fn nmo(&self, spin: usize) -> usize {
        self.spins[spin].0
    }

    fn nocc(&self, spin: usize) -> usize {
        self.spins[spin].1
    }

    /// Store rows: point chunks.
    fn rows(&self) -> usize {
        self.npts.div_ceil(RESPONSE_CHUNK)
    }

    /// Doubles per store row (a short last chunk leaves its tail unused).
    fn cols(&self) -> usize {
        let nmo: usize = self.spins.iter().map(|s| s.0).sum();
        self.planes() * nmo * RESPONSE_CHUNK
    }

    /// The points of store row `r`.
    fn points(&self, r: usize) -> (usize, usize) {
        let c0 = r * RESPONSE_CHUNK;
        (c0, (c0 + RESPONSE_CHUNK).min(self.npts))
    }

    /// The MO index range of `rows` for `spin`.
    fn range(&self, spin: usize, rows: MoRows) -> Range<usize> {
        let (nmo, nocc) = self.spins[spin];
        match rows {
            MoRows::Occupied => 0..nocc,
            MoRows::Virtual => nocc..nmo,
            MoRows::All => 0..nmo,
        }
    }

    /// `spin`'s planes in a store row of `nc` points: spin after spin, plane
    /// after plane, each `(nmo, nc)`.
    fn chunk<'t>(&self, spin: usize, row: &'t [f64], nc: usize) -> MoChunk<'t> {
        let nmo = self.nmo(spin);
        let before: usize = self.spins[..spin].iter().map(|s| s.0).sum();
        let mine = &row[self.planes() * before * nc..][..self.planes() * nmo * nc];
        let (phi, dphi) = mine.split_at(nmo * nc);
        MoChunk {
            phi: ArrayView2::from_shape((nmo, nc), phi).expect("nmo x nc"),
            dphi: self
                .gga
                .then(|| ArrayView3::from_shape((3, nmo, nc), dphi).expect("3 x nmo x nc")),
        }
    }
}

/// The MOs of every spin on every grid point: a store whose row is one point
/// chunk (see the module doc).
pub(super) struct MoTable<'a> {
    grid: &'a FixedGridKs,
    geo: XcGeometry<'a>,
    /// Each spin's MO coefficients, `(nbf, nmo)`.
    c: Vec<Array2<f64>>,
    layout: MoLayout,
    residency: Residency,
    /// `None` when the panels are recomputed.
    store: Option<PanelStore>,
    /// The panel being filled for a store on disk.
    pending: Vec<f64>,
    _charge: Option<Reservation>,
}

impl<'a> MoTable<'a> {
    /// The empty table of the MOs `spins` = `(C, nocc)`, placed by `budget`;
    /// fill it with [`Self::store`].
    pub fn new(
        grid: &'a FixedGridKs,
        geo: &XcGeometry<'a>,
        spins: &[(&Array2<f64>, usize)],
        budget: ResponseBudget,
    ) -> Result<Self, FerricError> {
        let layout = MoLayout {
            spins: spins.iter().map(|(c, nocc)| (c.ncols(), *nocc)).collect(),
            gga: grid.gga,
            npts: grid.npts(),
        };
        let nbf = spins.first().map_or(0, |(c, _)| c.nrows());
        let (residency, charge) = place(&layout, nbf, budget)?;
        let store = match residency.tier {
            Tier::Recompute => None,
            _ => Some(PanelStore::new(
                layout.rows(),
                layout.cols(),
                MO_TABLE_LABEL,
                &residency,
            )?),
        };
        Ok(MoTable {
            grid,
            geo: geo.clone(),
            c: spins.iter().map(|(c, _)| (*c).clone()).collect(),
            layout,
            residency,
            store,
            pending: Vec::new(),
            _charge: charge,
        })
    }

    /// Store the MOs of the AO batch that starts at point `g0`. The batches
    /// come in order, all of them; nothing is kept of a recomputed table.
    pub fn store(&mut self, g0: usize, ao: &Ao) -> Result<(), FerricError> {
        let Some(mut store) = self.store.take() else {
            return Ok(());
        };
        let r0 = g0 / RESPONSE_CHUNK;
        let r1 = r0 + ao.chi.ncols().div_ceil(RESPONSE_CHUNK);
        let done = if let Some(mut all) = store.as_memory_mut() {
            let mut rows = all.slice_mut(s![r0..r1, ..]);
            self.put(ao, rows.as_slice_mut().expect("whole rows"));
            Ok(())
        } else {
            self.store_on_disk(&mut store, (r0, r1), ao)
        };
        self.store = Some(store);
        done
    }

    /// Gather whole panels and write each when its last batch is in.
    fn store_on_disk(
        &mut self,
        store: &mut PanelStore,
        (r0, r1): (usize, usize),
        ao: &Ao,
    ) -> Result<(), FerricError> {
        let mut pending = std::mem::take(&mut self.pending);
        let at = pending.len();
        pending.resize(at + (r1 - r0) * self.layout.cols(), 0.0);
        self.put(ao, &mut pending[at..]);
        let last = r1 == self.layout.rows();
        if last || r1.is_multiple_of(store.panel_rows()) {
            let first = (r1 - 1) / store.panel_rows() * store.panel_rows();
            store.write_rows(first, &pending)?;
            pending.clear();
        }
        if last {
            pending = Vec::new();
            store.finish_writes()?;
        }
        self.pending = pending;
        Ok(())
    }

    /// `Cᵀ χ` (and `Cᵀ ∂γχ`) of every spin for the points of one AO batch, into
    /// its store rows.
    fn put(&self, ao: &Ao, rows: &mut [f64]) {
        let (cols, nb) = (self.layout.cols(), ao.chi.ncols());
        // Doubles per point before the plane being written.
        let mut before = 0;
        for c in &self.c {
            for plane in 0..self.layout.planes() {
                let chi = match plane {
                    0 => ao.chi.view(),
                    _ => ao.dchi().index_axis(Axis(0), plane - 1),
                };
                let phi = c.t().dot(&chi);
                let nmo = phi.nrows();
                for (row, c0) in rows.chunks_mut(cols).zip((0..nb).step_by(RESPONSE_CHUNK)) {
                    let nc = RESPONSE_CHUNK.min(nb - c0);
                    let out = &mut row[before * nc..(before + nmo) * nc];
                    ArrayViewMut2::from_shape((nmo, nc), out)
                        .expect("nmo x nc")
                        .assign(&phi.slice(s![.., c0..c0 + nc]));
                }
                before += nmo;
            }
        }
    }

    /// The store rows from `r0` on, evaluated again batch by batch.
    fn recompute(&self, r0: usize, mut out: ArrayViewMut2<'_, f64>) -> Result<(), FerricError> {
        let level = if self.layout.gga {
            Level::Grad
        } else {
            Level::Value
        };
        let batches = out.axis_chunks_iter_mut(Axis(0), ROWS_PER_BATCH);
        for (i, mut rows) in batches.enumerate() {
            let g0 = (r0 + i * ROWS_PER_BATCH) * RESPONSE_CHUNK;
            let g1 = (g0 + BATCH).min(self.layout.npts);
            let ao = eval_ao(&self.geo, &self.grid.pts[g0..g1], level)?;
            self.put(&ao, rows.as_slice_mut().expect("whole rows"));
        }
        Ok(())
    }

    /// The table read in panels, from wherever it lives.
    fn panels(&self) -> Result<Panels<'_>, FerricError> {
        match &self.store {
            Some(s) => Ok(Panels::view(s)),
            None => Panels::build(
                self.layout.rows(),
                self.layout.cols(),
                MO_TABLE_LABEL,
                &self.residency,
                |r0, out| self.recompute(r0, out),
            ),
        }
    }

    /// Occupied MOs of `spin`.
    pub fn nocc(&self, spin: usize) -> usize {
        self.layout.nocc(spin)
    }
}

/// Where the table lives and in what panels, with its pool charge.
///
/// A panel of [`MAX_BATCH_BAND`] rows keeps every worker of a pass busy; a
/// budget that does not hold two of them narrows it, which changes no number.
/// The narrowest panels are not refused: where the pool has no room for them,
/// they are held uncharged.
fn place(
    layout: &MoLayout,
    nbf: usize,
    budget: ResponseBudget,
) -> Result<(Residency, Option<Reservation>), FerricError> {
    const METHOD: &str = "analytic Kohn-Sham Hessian response";
    let (rows, cols) = (layout.rows(), layout.cols());
    let want = |w: usize| StoreWant::new(MO_TABLE_LABEL, rows, cols, w).recomputable();
    let plan_for = |bytes: usize| {
        let mut plan = MemoryPlan::with_budget_bytes(bytes, METHOD);
        plan.reserve(
            "coupled-perturbed solve",
            budget.beside_bytes.div_ceil(F64_BYTES),
            Lifetime::Resident,
        );
        plan.reserve(
            "atomic orbitals of one batch and their transform",
            2 * layout.planes() * nbf * BATCH,
            Lifetime::Transient,
        );
        plan
    };
    let peak = |w: usize, tier: Tier| {
        let table = want(w).charged_elems(tier).saturating_mul(F64_BYTES);
        plan_for(usize::MAX).peak_bytes().saturating_add(table)
    };
    let ceiling = MemoryPlan::from_global_pool(budget.explicit, METHOD)
        .budget_bytes()
        .max(peak(ROWS_PER_BATCH, Tier::Disk));
    let width = ROWS_PER_BATCH
        * widest_fitting(MAX_BATCH_BAND / ROWS_PER_BATCH, |b| {
            peak(b * ROWS_PER_BATCH, Tier::Disk) <= ceiling
        });
    let want = want(width);
    let mut r = decide_all(&mut plan_for(ceiling), std::slice::from_ref(&want))?[0];
    let bytes = want.charged_elems(r.tier).saturating_mul(F64_BYTES);
    if r.tier == Tier::Memory {
        // One panel: a pass then streams nothing.
        r.panel_rows = rows.max(1);
    }
    Ok((r, try_reserve_global(MO_TABLE_LABEL, bytes)))
}

/// Some MOs of a table on one point chunk.
#[derive(Clone, Copy)]
struct MoChunk<'t> {
    phi: ArrayView2<'t, f64>,
    dphi: Option<ArrayView3<'t, f64>>,
}

impl<'t> MoChunk<'t> {
    fn rows(&self, r: Range<usize>) -> MoChunk<'t> {
        MoChunk {
            phi: self.phi.slice_move(s![r.clone(), ..]),
            dphi: self.dphi.map(|d| d.slice_move(s![.., r, ..])),
        }
    }

    fn plane(&self, gam: usize) -> ArrayView2<'t, f64> {
        self.dphi.expect("GGA table").index_axis_move(Axis(0), gam)
    }
}

/// `[U_1ᵀ; …; U_nᵀ]`, `(n·nocc, n_r)`, from rotations `(n_r, nocc)`.
fn stack_transposed(us: &[&Array2<f64>]) -> Array2<f64> {
    let (nr, nocc) = us.first().map_or((0, 0), |u| u.dim());
    let mut out = Array2::<f64>::zeros((us.len() * nocc, nr));
    for (x, u) in us.iter().enumerate() {
        out.slice_mut(s![x * nocc..(x + 1) * nocc, ..])
            .assign(&u.t());
    }
    out
}

/// The `n` densities on a chunk of the rotations stacked in `ut` (rows over
/// the MOs `input`), each scaled by `scale` = `2 occ`. `n` is passed, not read
/// from `ut`: a spin with no occupied MOs stacks zero rows for every density,
/// and each of its densities is exactly zero.
fn chunk_densities(
    table: MoChunk<'_>,
    nocc: usize,
    ut: &Array2<f64>,
    n: usize,
    input: Range<usize>,
    scale: f64,
) -> PointDensities {
    let (occ, rin) = (table.rows(0..nocc), table.rows(input));
    debug_assert_eq!(ut.nrows(), n * nocc);
    let nc = table.phi.ncols();
    let tilde = ut.dot(&rin.phi);
    let dtilde = rin
        .dphi
        .map(|_| [0, 1, 2].map(|gam| ut.dot(&rin.plane(gam))));
    let mut rho1 = Array2::<f64>::zeros((n, nc));
    let mut g1 = dtilde.as_ref().map(|_| Array3::<f64>::zeros((n, 3, nc)));
    for x in 0..n {
        let rows = s![x * nocc..(x + 1) * nocc, ..];
        let tx = tilde.slice(rows);
        column_dots(occ.phi, tx, rho1.row_mut(x), scale);
        if let (Some(dt), Some(g1)) = (dtilde.as_ref(), g1.as_mut()) {
            for gam in 0..3 {
                let mut out = g1.slice_mut(s![x, gam, ..]);
                column_dots(occ.plane(gam), tx, out.view_mut(), scale);
                column_dots(occ.phi, dt[gam].slice(rows), out, scale);
            }
        }
    }
    PointDensities { rho1, g1 }
}

/// `(Cᵀ V[F_x, G_x] C_o)` on the MO rows `output` for every density's weights,
/// `(n_out, nocc)` each: `L0 = F φ_o + G·∇φ_o` and `L_γ = G_γ φ_o` stacked
/// over the densities, then `L0 Φ_outᵀ + Σ_γ L_γ ∂γΦ_outᵀ`.
fn chunk_potentials(
    table: MoChunk<'_>,
    nocc: usize,
    weights: &[PotentialWeights],
    output: Range<usize>,
) -> Vec<Array2<f64>> {
    let (occ, out) = (table.rows(0..nocc), table.rows(output));
    let n = weights.len();
    let nc = table.phi.ncols();
    let gga = weights.iter().any(|(_, g)| g.is_some()) && table.dphi.is_some();
    let mut l0 = Array2::<f64>::zeros((n * nocc, nc));
    let mut lg = gga.then(|| [0, 1, 2].map(|_| Array2::<f64>::zeros((n * nocc, nc))));
    for (x, (fw, gw)) in weights.iter().enumerate() {
        let rows = s![x * nocc..(x + 1) * nocc, ..];
        let mut l0x = l0.slice_mut(rows);
        Zip::from(&mut l0x)
            .and(&occ.phi)
            .and_broadcast(&fw.view().insert_axis(Axis(0)))
            .for_each(|l, &p, &f| *l = f * p);
        if let (Some(gw), Some(lg)) = (gw, lg.as_mut()) {
            for gam in 0..3 {
                let g = gw.row(gam).insert_axis(Axis(0));
                Zip::from(&mut l0x)
                    .and(&occ.plane(gam))
                    .and_broadcast(&g)
                    .for_each(|l, &d, &g| *l += g * d);
                Zip::from(&mut lg[gam].slice_mut(rows))
                    .and(&occ.phi)
                    .and_broadcast(&g)
                    .for_each(|l, &p, &g| *l = g * p);
            }
        }
    }
    let mut acc = l0.dot(&out.phi.t());
    if let Some(lg) = &lg {
        for (gam, l) in lg.iter().enumerate() {
            ndarray::linalg::general_mat_mul(1.0, l, &out.plane(gam).t(), 1.0, &mut acc);
        }
    }
    (0..n)
        .map(|x| acc.slice(s![x * nocc..(x + 1) * nocc, ..]).t().to_owned())
        .collect()
}

/// Bytes one point chunk holds per density with `nocc` occupied and `nmo`
/// MOs: eight `nocc × RESPONSE_CHUNK` planes (`φ̃`, `∇φ̃`, `L0`, `L_γ`) and two
/// `nmo × nocc` results (the stacked product and the density's matrix).
fn per_density_chunk_bytes(nmo: usize, nocc: usize) -> usize {
    (8 * nocc * RESPONSE_CHUNK + 2 * nmo * nocc).max(1) * std::mem::size_of::<f64>()
}

/// Densities per lockstep pass, in whole groups of `group`, at least one
/// group: [`MAX_BATCH_BAND`] chunks of [`per_density_chunk_bytes`] each within
/// [`RESPONSE_BLOCK_BYTES`]. A pure function of the sizes.
pub(super) fn mo_block_width(nmo: usize, nocc: usize, group: usize) -> usize {
    let group = group.max(1);
    let per_group = MAX_BATCH_BAND * group * per_density_chunk_bytes(nmo, nocc);
    (RESPONSE_BLOCK_BYTES / per_group).max(1) * group
}

/// One MO-form product: rotations of the rows `input`, results on the rows
/// `output`, each density scaled by `2 occ` (`scale`). Density `x` belongs to
/// the table's spin `x % nspin`.
pub(super) struct MoProduct<'a, 't> {
    pub table: &'a MoTable<'t>,
    pub input: MoRows,
    pub output: MoRows,
    pub scale: f64,
}

impl MoProduct<'_, '_> {
    /// The projected responses to every rotation of `us` (spins interleaved
    /// when there are two), in passes of at most [`mo_block_width`] densities
    /// over the point chunks in parallel. The table is read once, panel by
    /// panel, whatever the number of passes. `weights(c0, c1, pd)` maps the
    /// chunk's point densities to one [`PotentialWeights`] per density.
    ///
    /// # Errors
    ///
    /// A table on disk could not be read, or a recomputed one not evaluated.
    pub fn apply<W>(&self, us: &[&Array2<f64>], weights: W) -> Result<Vec<Array2<f64>>, FerricError>
    where
        W: Fn(usize, usize, &PointDensities) -> Vec<PotentialWeights> + Sync,
    {
        let layout = &self.table.layout;
        let nspin = layout.spins.len();
        let nmo = layout.spins.iter().map(|s| s.0).max().unwrap_or(0);
        let nocc = layout.spins.iter().map(|s| s.1).max().unwrap_or(0);
        let width = mo_block_width(nmo, nocc, nspin);
        let out_dim = |x: usize| {
            let spin = x % nspin;
            (layout.range(spin, self.output).len(), layout.nocc(spin))
        };
        let mut v: Vec<Array2<f64>> = (0..us.len()).map(|x| Array2::zeros(out_dim(x))).collect();
        if us.is_empty() {
            return Ok(v);
        }
        let chunk = ChunkProduct {
            layout,
            input: self.input,
            output: self.output,
            scale: self.scale,
        };
        self.table.panels()?.for_each_panel(|r0, panel| {
            let rows: Vec<usize> = (0..panel.nrows()).collect();
            for (pass, v) in us.chunks(width).zip(v.chunks_mut(width)) {
                let stacked: Vec<Array2<f64>> = (0..nspin)
                    .map(|s| stack_transposed(&spin_members(pass, s, nspin)))
                    .collect();
                let elems: usize = v.iter().map(|v| v.len()).sum();
                fold_batches(
                    &rows,
                    elems,
                    |&i| {
                        let row = panel.row(i);
                        let row = row.to_slice().expect("a store row is contiguous");
                        Ok(chunk.of(layout.points(r0 + i), row, &stacked, pass.len(), &weights))
                    },
                    |parts| v.iter_mut().zip(parts).for_each(|(v, p)| *v += &p),
                )?;
            }
            Ok(())
        })?;
        Ok(v)
    }
}

/// [`MoProduct`] on one point chunk, without the store (which the workers of a
/// pass do not share).
struct ChunkProduct<'l> {
    layout: &'l MoLayout,
    input: MoRows,
    output: MoRows,
    scale: f64,
}

impl ChunkProduct<'_> {
    /// The densities of every spin on the points `c0..c1` stored in `row`, the
    /// caller's pointwise kernel, the projected potentials, all in the pass's
    /// density order.
    fn of<W>(
        &self,
        (c0, c1): (usize, usize),
        row: &[f64],
        stacked: &[Array2<f64>],
        n: usize,
        weights: &W,
    ) -> Vec<Array2<f64>>
    where
        W: Fn(usize, usize, &PointDensities) -> Vec<PotentialWeights>,
    {
        let t = self.layout;
        let nspin = t.spins.len();
        let chunk = |s: usize| t.chunk(s, row, c1 - c0);
        let per_spin: Vec<PointDensities> = (0..nspin)
            .map(|s| {
                let input = t.range(s, self.input);
                // Densities of spin `s` among the pass's `n` (interleaved).
                let members = (n + nspin - 1 - s) / nspin;
                chunk_densities(chunk(s), t.nocc(s), &stacked[s], members, input, self.scale)
            })
            .collect();
        let pd = interleave(per_spin, n);
        let ws = weights(c0, c1, &pd);
        let mut per_spin_out: Vec<std::vec::IntoIter<Array2<f64>>> = (0..nspin)
            .map(|s| {
                let mine: Vec<PotentialWeights> =
                    ws.iter().skip(s).step_by(nspin).cloned().collect();
                chunk_potentials(chunk(s), t.nocc(s), &mine, t.range(s, self.output)).into_iter()
            })
            .collect();
        (0..n)
            .map(|x| {
                per_spin_out[x % nspin]
                    .next()
                    .expect("one result per density")
            })
            .collect()
    }
}

/// The rotations of spin `s` among `nspin` interleaved spins.
fn spin_members<'a>(us: &[&'a Array2<f64>], s: usize, nspin: usize) -> Vec<&'a Array2<f64>> {
    us.iter().skip(s).step_by(nspin).copied().collect()
}

/// Point densities of `n` densities in pass order from the per-spin ones
/// (density `x` is row `x / nspin` of spin `x % nspin`).
fn interleave(mut per_spin: Vec<PointDensities>, n: usize) -> PointDensities {
    let nspin = per_spin.len();
    if nspin == 1 {
        return per_spin.remove(0);
    }
    let nc = per_spin[0].rho1.ncols();
    let mut rho1 = Array2::<f64>::zeros((n, nc));
    let mut g1 = per_spin[0]
        .g1
        .as_ref()
        .map(|_| Array3::<f64>::zeros((n, 3, nc)));
    for x in 0..n {
        let src = &per_spin[x % nspin];
        rho1.row_mut(x).assign(&src.rho1.row(x / nspin));
        if let (Some(dst), Some(g)) = (g1.as_mut(), src.g1.as_ref()) {
            dst.index_axis_mut(Axis(0), x)
                .assign(&g.index_axis(Axis(0), x / nspin));
        }
    }
    PointDensities { rho1, g1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pass width is a function of the sizes alone: the same under every
    /// pool, whole spin pairs, at least one group, and its live set within the
    /// ceiling whenever more than one group fits.
    #[test]
    fn mo_block_width_is_charged_and_ignores_the_pool() {
        for threads in [1usize, 2, 12] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                for (nmo, nocc) in [(10usize, 5usize), (106, 17), (500, 80), (4000, 2000)] {
                    for group in [1usize, 2] {
                        let w = mo_block_width(nmo, nocc, group);
                        assert!(w.is_multiple_of(group) && w >= group);
                        let live = MAX_BATCH_BAND * w * per_density_chunk_bytes(nmo, nocc);
                        assert!(w == group || live <= RESPONSE_BLOCK_BYTES, "{nmo} {nocc}");
                    }
                }
                assert_eq!(mo_block_width(106, 17, 1), 19);
            });
        }
    }
}
