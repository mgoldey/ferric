//! Orbital-optimized RI-MP2 (OO-RI-MP2).
//!
//! Minimizes E_HF + E_MP2 jointly by optimizing orbital rotation parameters
//! using a level-shifted approximate Newton step with DIIS extrapolation
//! and Cayley orbital rotations.
//!
//! The level-shifted diagonal Hessian uses orbital energy differences as the
//! approximate Hessian: kappa_{ai} = -g_{ai} / (eps_a - eps_i + mu), following
//! Bozkaya & Sherrill, JCP 135, 104103 (2011). DIIS (Pulay extrapolation)
//! accelerates convergence of the orbital rotation parameters.
//!
//! The analytic orbital gradient uses the Hylleraas functional derivative,
//! which includes both the 1-PDM/Fock terms and the 2-electron integral
//! response terms from the MO integral derivatives.
//!
//! # The functional (textbook OMP2, since F2 of the 2026-09-24 validation campaign)
//!
//! `E(C) = E_HF(C) + E_MP2^RI(C)`, where the MP2 part is evaluated in the
//! SEMICANONICAL frame of `C`: the active occ-occ and vir-vir blocks of
//! `CᵀF(C)C` are diagonalised first (see `semicanonical_rotation`). That is
//! the full-Fock non-canonical Hylleraas functional of Bozkaya's OMP2 (Psi4
//! `omp2`), and it is invariant to occ-occ and vir-vir rotations, so the
//! occ-vir stationarity the solver enforces IS full stationarity — the property
//! the no-Z-vector nuclear gradient in `oo_rimp2_gradient` relies on.
//!
//! The previous functional read the orbital energies off `diag(CᵀFC)` in
//! whatever frame the solver happened to be in. It was not invariant to
//! occ-occ / vir-vir rotations, which the solver never optimises, so its
//! converged point carried a residual occ-occ/vir-vir gradient of ~1e-2
//! (H2O and NH3 cc-pVDZ) and no envelope theorem applied to it. Measured
//! (`scripts/oo_mp2_stationarity_proto.py gap`) it differs from the textbook
//! value by +3.2e-5 Ha (H2O/cc-pVDZ) and −9.8e-5 Ha (NH3/cc-pVDZ); the
//! textbook functional with exact integrals reproduces Psi4 `omp2-1` to
//! 1.2e-9 Ha (`... psi4`).

use crate::orbital_rotation::cayley_rotation;
use crate::rimp2::{active_occ, cholesky_inverse_sqrt};
use ferric_core::exec::width::{ordered_waves, WorkerWidth};
use ferric_core::external_potential::ExternalPotential;
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpace;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_integrals::threeindex;
use ferric_scf::engine_pool::EnginePool;
use ferric_scf::response_jk::ResponseJk;
use ferric_scf::result::DfJkRoute;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::PreparedAux;
use ferric_scf::ScfResult;
use ferric_solve::diis::Diis;
use ferric_tensors::grid::Grid;
use ferric_tensors::store::{Panels, Residency};
use ndarray::{Array2, Array3};
use std::cell::RefCell;

/// Configuration for OO-RI-MP2.
#[derive(Debug, Clone)]
pub struct OoRiMp2Config {
    /// Maximum orbital-optimization iterations; reaching it returns the
    /// current point with `converged = false`.
    pub max_iter: usize,
    /// Converged when the orbital-gradient norm drops below this, or below
    /// `10 × grad_conv` once the energy change is under `energy_conv`.
    pub grad_conv: f64,
    /// Energy-change threshold (Hartree) for the secondary stopping test
    /// described on `grad_conv`.
    pub energy_conv: f64,
    /// Number of lowest occupied orbitals excluded from correlation.
    pub frozen_core: usize,
    /// Level shift for the approximate diagonal Hessian (Ha).
    /// Regularizes the Newton step when orbital energy gaps are small.
    pub level_shift: f64,
    /// Maximum DIIS subspace size for orbital rotation extrapolation.
    pub diis_size: usize,
    /// Whether to use DIIS for orbital rotations.
    pub use_diis: bool,
    /// Optional resident-bytes ceiling for the 3-index MO transform. `None` →
    /// resolved via [`ferric_core::memory::resolve_budget_bytes`].
    pub memory_budget_bytes: Option<usize>,
    /// Print one line per orbital-optimization iteration to stdout while the
    /// job runs (HF/MP2/total energy, gradient norm) — live progress for a
    /// long-running job, opt-in and additive. Default `false` (unchanged,
    /// silent-until-done output). Mirrors `ferric_scf::rhf::RhfConfig::verbose`;
    /// the CLI's `--verbose`/`-v` flag ORs into this the same way it does for
    /// `RhfConfig.verbose`.
    pub verbose: bool,
    /// Build each point's four-centre J/K from the previous point's by
    /// difference, the increment under the homogeneous screen
    /// ([`ferric_scf::rhf::build_jk_with_pool_homogeneous`]). `false` (the
    /// default) is the plain build at
    /// every point. Ignored on the fitted route.
    ///
    /// Off by default because it did not pay where measured: hexane/cc-pVDZ
    /// (nbas 154), one pair of runs on a loaded box, 817 CPU s with it
    /// against 802 s without, same 9 iterations, |ΔE| 4e-12 Ha. The
    /// homogeneous screen keeps every quartet the increment's own magnitude
    /// pattern needs, and that pattern is as dense as the full density's.
    pub difference_jk: bool,
}

impl Default for OoRiMp2Config {
    fn default() -> Self {
        Self {
            max_iter: 100,
            grad_conv: 1e-4,
            energy_conv: 1e-8,
            frozen_core: 0,
            level_shift: 0.1,
            diis_size: 6,
            use_diis: true,
            memory_budget_bytes: None,
            verbose: false,
            difference_jk: false,
        }
    }
}

/// Result from OO-RI-MP2.
#[derive(Debug, Clone)]
#[must_use]
pub struct OoRiMp2Result {
    /// Total energy: E_HF(optimized) + E_MP2(optimized).
    pub total_energy: f64,
    /// Re-optimized HF energy component.
    pub hf_energy: f64,
    /// MP2 correlation energy with optimized orbitals.
    pub mp2_corr: f64,
    /// Whether gradient and energy convergence thresholds were met.
    pub converged: bool,
    /// Number of orbital optimization iterations.
    pub iterations: usize,
    /// Final orbital gradient norm.
    pub grad_norm: f64,
    /// Optimized MO coefficients, in the SEMICANONICAL frame (active occ-occ
    /// and vir-vir blocks of `CᵀFC` diagonal). The energy is invariant to that
    /// choice of frame; `oo_rimp2_gradient::oo_ri_mp2_gradient` relies on it.
    pub mos: Array2<f64>,
    /// Diagonal of `CᵀFC` for `mos`: the MP2 denominators actually used.
    pub orbital_energies: Vec<f64>,
    /// The fitted J/K route the functional was evaluated on (the reference
    /// SCF's RI-J + RI-K on one auxiliary basis), `None` for four-centre J/K.
    pub jk_route: Option<DfJkRoute>,
    /// J/K of the final HF density `2 C_occ C_occᵀ`.
    pub hf_jk: DensityJk,
    /// J/K of the final point's MP2 response density `C W Cᵀ` (see
    /// `fock_response_gradient`), when the solver evaluated its gradient
    /// there. `oo_rimp2_gradient::oo_ri_mp2_gradient` reuses this and
    /// `hf_jk` when their densities match the ones it forms.
    pub response_jk: Option<DensityJk>,
}

impl std::fmt::Display for OoRiMp2Result {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "OO-RI-MP2 total: {:.10} Ha ({} iters, converged: {})",
            self.total_energy, self.iterations, self.converged
        )
    }
}

/// AO-side invariants for OO-RI-MP2, built once and reused across every
/// orbital-rotation iteration. These depend only on `(obs, dfbs, op)` — not on
/// the MO coefficients — so rebuilding them per iteration (and per line-search
/// backtrack) was pure waste.
///
/// The `(naux, nao, nao)` AO 3-index tensor is served through a
/// memory-budgeted [`ThreeIndexSource`] (`FERRIC_ERI3_BUDGET_GB`): in-core when
/// it fits the budget (identical to the old resident `Array3`), disk-spilled in
/// aux-blocks when it does not. Consumers pull raw aux-blocks via
/// `for_each_block` and dress each block with `V^{-1/2}` on the fly, so the peak
/// resident 3-index footprint is one aux-block, not the full tensor.
///
/// `RefCell` gives the `for_each_block` iterator the `&mut` it needs (disk seek
/// + scratch reuse) while `OoRiMp2AoTensors` is shared as `&self` across the
/// hot orbital-optimization loop. Borrows are non-overlapping (each transform
/// takes the borrow, streams, drops it), so no runtime borrow conflict arises.
pub struct OoRiMp2AoTensors {
    /// V^{-1/2}, shape (naux, naux).
    pub v2c_inv_sqrt: Array2<f64>,
    /// Budget-aware raw AO 3-center integral source (P|mu nu), (naux, nao, nao).
    pub eri3_ao: crate::mo_factors::SharedSource,
    naux: usize,
    nao: usize,
    /// The most the AO source holds: its budget, or the whole tensor.
    source_bytes: usize,
}

impl std::fmt::Debug for OoRiMp2AoTensors {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OoRiMp2AoTensors")
            .field("naux", &self.naux)
            .field("nao", &self.nao)
            .finish_non_exhaustive()
    }
}

impl OoRiMp2AoTensors {
    /// Build the AO-side invariants once, budget from `FERRIC_ERI3_BUDGET_GB`.
    pub fn build(
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
    ) -> Result<Self, FerricError> {
        Self::build_with_budget(
            obs,
            dfbs,
            op,
            ferric_core::memory::resolve_budget_bytes(None),
        )
    }

    /// Build with an explicit resident-bytes budget for the raw 3-index tensor.
    pub fn build_with_budget(
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        budget_bytes: usize,
    ) -> Result<Self, FerricError> {
        let v2c = threeindex::coulomb_metric_2c(op, dfbs)?;
        let v2c_inv_sqrt = cholesky_inverse_sqrt(&v2c)?;
        let src = crate::mo_factors::ao_source(op, obs, dfbs, budget_bytes)?;
        let naux = src.naux();
        let nao = src.nao();
        Ok(Self {
            v2c_inv_sqrt,
            eri3_ao: RefCell::new(Some(src)),
            naux,
            nao,
            source_bytes: naux
                .saturating_mul(nao)
                .saturating_mul(nao)
                .saturating_mul(8)
                .min(budget_bytes),
        })
    }

    /// The most bytes the AO source holds, for a plan of what lives beside it.
    /// Follows shape and budget, not the tier the pool allowed.
    pub(crate) fn source_bytes(&self) -> usize {
        self.source_bytes
    }

    /// Number of auxiliary basis functions (rows of the 3-index tensor).
    pub fn naux(&self) -> usize {
        self.naux
    }
    /// Number of AO basis functions.
    pub fn nao(&self) -> usize {
        self.nao
    }

    /// The AO source, borrowed for one pass.
    pub fn source(&self) -> std::cell::RefMut<'_, ThreeIndexSource> {
        std::cell::RefMut::map(self.eri3_ao.borrow_mut(), |s| {
            s.as_mut().expect("the AO tensors keep their source")
        })
    }

    /// `b_full` on `c` as MO-row panels ([`b_full_panels`]).
    pub fn b_full_panels<'p>(
        &'p self,
        c: &'p Array2<f64>,
        residency: &Residency,
    ) -> Result<Panels<'p>, FerricError> {
        b_full_panels(&self.eri3_ao, &self.v2c_inv_sqrt, c, residency)
    }
}

/// MO rows of `b_full` transformed and dressed per set of GEMMs, a multiple of
/// the Imat GEMM block ([`b_full_row_block`]).
///
/// A budget that does not hold three panels of one block runs in panels and
/// blocks of [`crate::zvector::IMAT_ROW_BLOCK`] rows, which is recorded: that
/// moves the last digits. On benzene/cc-pVTZ (264 orbitals) blocks of 24 add 19% to
/// the build of `b_full`, itself 0.6% of an RI-MP2 gradient with direct J/K;
/// blocks of 96 add 3% to 8%, but three of them are the whole tensor.
pub(crate) const B_FULL_ROW_BLOCK: usize = 3 * crate::zvector::IMAT_ROW_BLOCK;

/// Orbitals up to which `b_full` runs in blocks of one Imat GEMM block: the
/// build is a moment there, and the least panel matters more.
const B_FULL_SMALL_NMO: usize = 96;

/// The row block of `b_full` on `nmo` orbitals wherever three panels of it fit:
/// from the shape alone.
fn b_full_row_block(nmo: usize) -> usize {
    if nmo <= B_FULL_SMALL_NMO {
        crate::zvector::IMAT_ROW_BLOCK
    } else {
        B_FULL_ROW_BLOCK
    }
}

/// The row block of `b_full` in panels of `panel_rows`: only a budget that does
/// not hold [`b_full_row_block`] gives a lower panel ([`b_full_shape`]).
fn b_full_block_of(panel_rows: usize, nmo: usize) -> usize {
    let block = b_full_row_block(nmo);
    if panel_rows < block.min(nmo) {
        crate::zvector::IMAT_ROW_BLOCK
    } else {
        block
    }
}

/// The row block of `b_full` whose three panels fit in `avail` bytes, or the
/// least one.
fn b_full_block_within(naux: usize, nmo: usize, avail: usize) -> usize {
    let block = b_full_row_block(nmo);
    if b_full_panels_bytes(naux, nmo, block) <= avail {
        block
    } else {
        crate::zvector::IMAT_ROW_BLOCK
    }
}

/// The live panels of `block` rows.
fn b_full_panels_bytes(naux: usize, nmo: usize, block: usize) -> usize {
    (B_FULL_LIVE_PANELS * block.min(nmo))
        .saturating_mul(naux)
        .saturating_mul(nmo)
        .saturating_mul(8)
}

/// Record the blocks a placed `b_full` runs in beside `resident` bytes.
fn note_b_full_blocks(naux: usize, nmo: usize, panel_rows: usize, resident: usize) {
    let block = b_full_row_block(nmo);
    crate::mo_factors::note_grid_panels(
        "b-full-blocks",
        None,
        (panel_rows, block, nmo),
        b_full_panels_bytes(naux, nmo, block).saturating_add(resident),
    );
}

/// The pair of `b_full` on `c`, on the grid a build in panels of `panel_rows`
/// runs on.
fn b_full_pair(c: &Array2<f64>, panel_rows: usize) -> crate::mo_factors::MoPair<'_> {
    crate::mo_factors::MoPair::on_left_grid(c, c, b_full_block_of(panel_rows, c.ncols()))
}

/// An error for panels of `rows` MO rows that cut a GEMM block of `b_full`.
fn check_b_full_panel(rows: usize, nmo: usize) -> Result<(), FerricError> {
    let block = b_full_block_of(rows, nmo);
    if Grid::new(nmo, block).is_whole(0, rows) {
        return Ok(());
    }
    Err(FerricError::General(format!(
        "{B_FULL_LABEL}: panels of {rows} rows cut the {block}-row GEMM blocks"
    )))
}

/// `b_full[P, p, q] = Σ_Q m[P,Q] (cᵀ (Q|μν) c)[p,q]` as MO-row panels: row
/// `p` is `b_full[:, p, :]` (`naux·nmo` f64) and the panel of rows
/// `[p0, p1)` the aux-major block `b_full[:, p0..p1, :]`
/// ([`crate::mo_factors::ov_panels`] with `c_left = c_right = c`). One panel
/// stored (memory or disk) is one pass with the whole `c`; narrower panels
/// take one pass each with `c[:, p0..p1]`, and recomputed panels again on
/// every read. Every build transforms and dresses the same blocks of
/// `b_full_row_block` rows, so all have the bits of [`compute_b_full_mo`];
/// panels lower than one block run in blocks of
/// `IMAT_ROW_BLOCK` rows, the same bits on every tier. A panel
/// height that cuts a block is refused.
pub fn b_full_panels<'p>(
    src: &'p crate::mo_factors::SharedSource,
    m: &'p Array2<f64>,
    c: &'p Array2<f64>,
    residency: &Residency,
) -> Result<Panels<'p>, FerricError> {
    check_b_full_panel(residency.panel_rows, c.ncols())?;
    Ok(crate::mo_factors::ov_panels(
        src,
        m,
        &[b_full_pair(c, residency.panel_rows)],
        crate::rimp2::MO_STREAM_CHUNK,
        std::slice::from_ref(residency),
        B_FULL_LABEL,
    )?
    .pop()
    .expect("one pair in, one factor out"))
}

/// `b_full` whole, `(naux, nmo²)`, from one pass over `src`.
fn b_full_whole(
    src: &mut ThreeIndexSource,
    m: &Array2<f64>,
    c: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let chunk = crate::rimp2::MO_STREAM_CHUNK;
    let mut out =
        crate::mo_factors::dressed_mo_blocks(src, m, &[b_full_pair(c, c.ncols())], None, chunk)?;
    Ok(out.pop().expect("one pair in, one block out"))
}

/// Compute the full-MO 3-center B tensor: B^P_{pq} for all MO pairs p,q.
///
/// Returns b_full of shape (naux, nmo, nmo) where:
///   b_full[(P, p, q)] = sum_Q V^{-1/2}_{PQ} sum_{mu,nu} (Q|mu nu) C_{mu,p} C_{nu,q}
///
/// AO-side objects are rebuilt each call; prefer [`compute_b_full_mo_with`] in
/// hot loops where the AO invariants are hoisted.
pub fn compute_b_full_mo(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    c: &Array2<f64>,
) -> Result<Array3<f64>, FerricError> {
    let ao = OoRiMp2AoTensors::build(obs, dfbs, op)?;
    compute_b_full_mo_with(&ao, c)
}

/// A metric factor `V^{-1/2}` and the operator whose metric it factors, as
/// [`OoRiMp2AoTensors::build`] builds it
/// (`cholesky_inverse_sqrt(coulomb_metric_2c(op, dfbs))`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MetricFactor<'a> {
    pub(crate) op: Operator,
    pub(crate) v_inv_sqrt: &'a Array2<f64>,
}

impl<'a> MetricFactor<'a> {
    /// The factor of intermediates built by
    /// [`crate::rimp2::compute_mp2_intermediates_ov_only`] on `op`, which
    /// builds `V^{-1/2}` exactly as above. Only for those: an `inter`
    /// assembled from other densities may carry another factor.
    pub(crate) fn of_ov_intermediates(
        op: Operator,
        inter: &'a crate::rimp2::Mp2Intermediates,
    ) -> Self {
        MetricFactor {
            op,
            v_inv_sqrt: &inter.v_inv_sqrt,
        }
    }
}

/// [`compute_b_full_mo`] with the metric factor already built: only the raw
/// `(P|μν)` source is built, under the same budget, and streamed through the
/// same transform, so the result is that of [`compute_b_full_mo`]. A factor
/// of another operator, or of another aux basis size, is an error.
#[cfg(test)]
pub(crate) fn compute_b_full_mo_with_metric(
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    metric: MetricFactor<'_>,
    c: &Array2<f64>,
) -> Result<Array3<f64>, FerricError> {
    let (naux, nmo) = (dfbs.nbasis(), c.ncols());
    let BFullSource { v_inv_sqrt, src } =
        BFullSource::build(obs, dfbs, op, Some(metric), usize::MAX)?;
    let mut src = src.into_inner().expect("a source just built");
    let b_flat = b_full_whole(&mut src, &v_inv_sqrt, c)?;
    b_flat
        .into_shape_with_order((naux, nmo, nmo))
        .map_err(|e| FerricError::General(format!("compute_b_full_mo_with_metric reshape: {e}")))
}

/// The raw `(P|μν)` source and the metric factor `b_full` is dressed with,
/// for [`BFullSource::panels`].
pub struct BFullSource<'m> {
    /// `V^{-1/2}`: the caller's factor, or one built as
    /// [`OoRiMp2AoTensors::build`] builds it.
    pub v_inv_sqrt: std::borrow::Cow<'m, Array2<f64>>,
    /// The AO source the panels are produced from (and regenerated from,
    /// when recomputed).
    pub src: crate::mo_factors::SharedSource,
}

impl<'m> BFullSource<'m> {
    /// [`Self::build`] with `b_full` on `nmo` orbitals placed beside it: the
    /// budget, and what the pool has free, is divided between the two
    /// ([`split_b_full`]), both live beside `resident` bytes that the caller
    /// has charged. `b_full` is charged here, with the MO chunk it is built
    /// through; the source charges itself.
    pub(crate) fn build_with_b_full(
        (obs, dfbs, op): (&PreparedBasis, &PreparedBasis, Operator),
        metric: Option<MetricFactor<'m>>,
        nmo: usize,
        resident: usize,
        budget: usize,
    ) -> Result<(Self, PlacedBFull), FerricError> {
        let naux = dfbs.nbasis();
        // The metric and its factor, when they are built here.
        let factor = match metric {
            Some(_) => 0,
            None => naux.saturating_mul(naux).saturating_mul(8),
        };
        let both = factor.saturating_mul(2);
        let metric_charge = crate::rimp2::charge_mo_side("RI b_full metric", both)?;
        let resident = resident.saturating_add(both);
        let budget = crate::mo_factors::budget_in_pool(budget, resident);
        let split = split_b_full((naux, obs.nbasis(), nmo), resident, budget);
        let (residency, held) = crate::mo_factors::rows_placement(
            B_FULL_LABEL,
            b_full_shape(naux, nmo, budget.saturating_sub(split.beside)),
            split.beside,
            budget,
        )?;
        note_b_full_blocks(naux, nmo, residency.panel_rows, split.beside);
        let chunk = b_full_chunk_bytes(naux, nmo, &residency);
        let charge = crate::rimp2::charge_mo_side(B_FULL_LABEL, held.saturating_add(chunk))?;
        let source = Self::build(obs, dfbs, op, metric, split.source_budget)?;
        let placed = PlacedBFull {
            residency,
            held,
            charge,
            metric_charge,
            factor,
        };
        Ok((source, placed))
    }

    /// Call once the panels of [`Self::build_with_b_full`] are built: unless
    /// they are recomputed on every read, the AO source and the MO chunk are
    /// not needed again and are released.
    pub(crate) fn release_after_build(&self, placed: &mut PlacedBFull) {
        placed.metric_charge.shrink_to(placed.factor);
        if placed.residency.tier != ferric_tensors::store::Tier::Recompute {
            self.src.borrow_mut().take();
            placed.charge.shrink_to(placed.held);
        }
    }

    /// The source under `budget` bytes on `op`, with `metric` when the caller
    /// holds it (a factor of another operator, or of another aux basis size,
    /// is an error), else the metric and its factor are built.
    pub(crate) fn build(
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        op: Operator,
        metric: Option<MetricFactor<'m>>,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let v_inv_sqrt = match metric {
            Some(metric) => {
                if metric.op != op {
                    return Err(FerricError::General(format!(
                        "b_full: the metric factor was built for {:?}, the transform is on {:?}",
                        metric.op, op
                    )));
                }
                let naux = dfbs.nbasis();
                if metric.v_inv_sqrt.dim() != (naux, naux) {
                    return Err(FerricError::General(format!(
                        "b_full: V^-1/2 is {:?}, the aux basis has {naux} functions",
                        metric.v_inv_sqrt.dim()
                    )));
                }
                std::borrow::Cow::Borrowed(metric.v_inv_sqrt)
            }
            None => std::borrow::Cow::Owned(cholesky_inverse_sqrt(
                &threeindex::coulomb_metric_2c(op, dfbs)?,
            )?),
        };
        let src = crate::mo_factors::ao_source(op, obs, dfbs, budget)?;
        Ok(Self {
            v_inv_sqrt,
            src: RefCell::new(Some(src)),
        })
    }

    /// `b_full` on `c` as MO-row panels ([`b_full_panels`]).
    pub fn panels<'p>(
        &'p self,
        c: &'p Array2<f64>,
        residency: &Residency,
    ) -> Result<Panels<'p>, FerricError> {
        b_full_panels(&self.src, &self.v_inv_sqrt, c, residency)
    }
}

/// Where [`BFullSource::build_with_b_full`] put `b_full`, and its charge: hold
/// it as long as the panels.
pub(crate) struct PlacedBFull {
    pub(crate) residency: Residency,
    /// Bytes of the tensor or its live panels.
    held: usize,
    charge: ferric_core::memory::pool::Reservation,
    metric_charge: ferric_core::memory::pool::Reservation,
    /// Bytes of a metric factor built with the source (0: the caller's).
    factor: usize,
}

/// Store label of the `b_full` MO-row panels.
pub const B_FULL_LABEL: &str = "RI b_full (P|pq) MO rows";

/// Where `b_full` (`nmo` rows of `naux·nmo` f64) lives beside `resident`
/// bytes under `budget`, through [`crate::mo_factors::rows_residency`]:
/// whole when it fits; else panels whose height is a multiple of
/// `b_full_row_block`, or of the Imat GEMM block where three panels of that
/// do not fit (so the transform, the dressing and
/// [`crate::zvector::build_imat_ri_panels`] run the GEMMs of the whole tensor) with three panels live (two on disk, one read
/// or produced); recomputable from the AO source. `resident` includes the AO
/// source: [`split_b_full`] says what it holds.
pub fn b_full_residency(
    naux: usize,
    nmo: usize,
    resident: usize,
    budget: usize,
) -> Result<Residency, FerricError> {
    let shape = b_full_shape(naux, nmo, budget.saturating_sub(resident));
    let r = crate::mo_factors::rows_residency(B_FULL_LABEL, shape, resident, budget)?;
    note_b_full_blocks(naux, nmo, r.panel_rows, resident);
    Ok(r)
}

/// `b_full` in panels of whole blocks, the ones that fit in `avail` bytes. The
/// height, and with it the block, follows the bytes alone, never the tier.
fn b_full_shape(naux: usize, nmo: usize, avail: usize) -> crate::mo_factors::RowPanelShape {
    crate::mo_factors::RowPanelShape {
        rows: nmo,
        cols: naux * nmo,
        align: b_full_block_within(naux, nmo, avail),
        live: B_FULL_LIVE_PANELS,
        recomputable: true,
    }
}

/// Bytes of the MO chunk to charge beside `b_full` placed at `at`: that of a
/// narrower panel is no larger than the panel, and is live only where fewer
/// than the charged panels are.
fn b_full_chunk_bytes(naux: usize, nmo: usize, at: &Residency) -> usize {
    if at.panel_rows < nmo {
        return 0;
    }
    crate::rimp2::mo_stream_scratch_bytes(naux, nmo.saturating_mul(nmo))
}

/// `b_full` panels [`b_full_residency`] sizes for.
const B_FULL_LIVE_PANELS: usize = 3;

/// The least bytes `b_full` runs in under the storage policy: its narrowest
/// live panels, or the whole tensor under `storage = "memory"`.
pub(crate) fn b_full_least_bytes(naux: usize, nmo: usize) -> Result<usize, FerricError> {
    use ferric_tensors::store::{storage_policy, StoragePolicy};
    Ok(match storage_policy()? {
        StoragePolicy::Memory => nmo.saturating_mul(naux).saturating_mul(nmo) * 8,
        _ => b_full_panels_bytes(naux, nmo, crate::zvector::IMAT_ROW_BLOCK),
    })
}

/// How `budget` divides between the AO source `(naux, nao²)` and the `b_full`
/// on `nmo` orbitals streamed out of it, beside `resident` bytes
/// ([`crate::mo_factors::split_ao_source`]). Every caller that holds both
/// builds the source at `source_budget` and passes `beside` to
/// [`b_full_residency`].
pub fn split_b_full(
    (naux, nao, nmo): (usize, usize, usize),
    resident: usize,
    budget: usize,
) -> crate::mo_factors::SourceSplit {
    let row = naux.saturating_mul(nmo).saturating_mul(8);
    // Whole blocks come before a larger source block.
    let room = budget
        .saturating_sub(resident)
        .saturating_sub(crate::mo_factors::least_source_bytes(naux, nao));
    let block = b_full_block_within(naux, nmo, room);
    crate::mo_factors::split_ao_source(
        (naux, nao),
        crate::mo_factors::StreamedBytes {
            whole: nmo.saturating_mul(row),
            chunk: crate::rimp2::mo_stream_scratch_bytes(naux, nmo.saturating_mul(nmo)),
            floor: b_full_panels_bytes(naux, nmo, block),
        },
        resident,
        budget,
    )
}

/// Full-MO 3-center B tensor from pre-built AO invariants.
///
/// One pass of the chunked-aux-streaming, rayon-parallel MO transform
/// ([`crate::mo_factors::dressed_mo_blocks`]) with `c_left = c_right = c`, on
/// the row grid of [`b_full_panels`] (memory: one `(naux, nmo, nmo)` output tensor, transient bounded to one
/// `(≤256, nmo²)` panel, dressed in place with no second full-size copy).
///
/// Exactness: `b_full[P,p,q] = Σ_Q V^{-1/2}[P,Q] · (C^T (Q|μν) C)[p,q]`, the
/// same contraction as before — reordered, not approximated.
pub fn compute_b_full_mo_with(
    ao: &OoRiMp2AoTensors,
    c: &Array2<f64>,
) -> Result<Array3<f64>, FerricError> {
    let naux = ao.naux();
    let nmo = c.ncols();
    let b_flat = b_full_whole(&mut ao.source(), &ao.v2c_inv_sqrt, c)?;
    b_flat
        .into_shape_with_order((naux, nmo, nmo))
        .map_err(|e| FerricError::General(format!("compute_b_full_mo_with reshape: {e}")))
}

/// Compute the RI-MP2 energy for a given set of MO coefficients.
///
/// Returns (e_mp2, b_ov_flat) where b_ov_flat is (naux, nocc*nvir) for reuse.
/// Uses pre-built AO invariants (see [`OoRiMp2AoTensors`]); only the MO
/// transform + fitting contraction depend on `c`.
fn compute_rimp2_with_orbitals(
    ao: &OoRiMp2AoTensors,
    c: &Array2<f64>,
    eps: &[f64],
    orb: &OrbitalSpace,
) -> Result<(f64, Array2<f64>), FerricError> {
    let OrbitalSpace {
        nocc,
        nocc_total,
        first_occ,
        nvir,
    } = *orb;

    let c_occ = c
        .slice(ndarray::s![.., first_occ..first_occ + nocc])
        .to_owned();
    let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();

    // MO transform (P|μν) -> (P|ia) and dress with V^{-1/2} on the fly, via the
    // shared canonical streamer (see `compute_b_full_mo_with`'s doc):
    //   b_flat[P, ia] = Σ_Q V^{-1/2}[P,Q] (C_occ^T (Q|μν) C_vir)[ia]
    let b_flat = crate::rimp2::stream_dressed_mo_band(
        &mut ao.source(),
        &ao.v2c_inv_sqrt,
        &c_occ,
        &c_vir,
        None,
    )?;

    // MP2 energy via i-blocked wide GEMMs (same path as the main RI-MP2 lane).
    let sc =
        crate::rimp2::spin_components_from_b_ov(&b_flat, eps, nocc, nvir, first_occ, nocc_total);
    Ok((sc.e_total, b_flat))
}

/// Screening threshold of every four-centre J/K build in OO-RI-MP2.
pub(crate) const JK_THRESH: f64 = 1e-12;

/// A symmetric AO density with its Coulomb and exchange matrices.
#[derive(Debug, Clone)]
pub struct DensityJk {
    /// The density.
    pub d: Array2<f64>,
    /// `J[d]`.
    pub j: Array2<f64>,
    /// `K[d]`.
    pub k: Array2<f64>,
}

impl DensityJk {
    /// Whether `d` equals this density to `tol · max(1, max|d|)` elementwise.
    pub(crate) fn is_for(&self, d: &Array2<f64>, tol: f64) -> bool {
        if self.d.dim() != d.dim() {
            return false;
        }
        let scale = d.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        self.d
            .iter()
            .zip(d.iter())
            .all(|(a, b)| (a - b).abs() <= tol * scale)
    }
}

/// The J/K builds of one OO-RI-MP2 run.
///
/// * Route: the reference SCF's. Four-centre J/K unless the SCF fitted both J
///   and K on one auxiliary basis (`scf_jk = "rijk"`), in which case every J/K
///   here (HF energy, Fock matrix, Fock response) is that fit, through
///   [`ResponseJk`], and the optimised functional is the fitted one. Any other
///   fitted route (RI-J with four-centre or COSX exchange, range-separated
///   exchange) keeps the four-centre J/K.
/// * Difference builds (four-centre route only, `difference = true`): a
///   density `d` with a `previous` density `d₀` whose J/K are known takes
///   `J[d] = J[d₀] + J[d − d₀]` (same for K), the increment built under the
///   homogeneous screen ([`ferric_scf::rhf::build_jk_with_pool_homogeneous`]),
///   whose dropped quartets bound an error relative to `max|d − d₀|`, not an
///   absolute one. With `difference = false`, or without a `previous`, the
///   build is the plain four-centre one, bit for bit.
pub(crate) struct OoJk<'a> {
    ctx: &'a ferric_core::parallel::ParallelContext,
    obs: &'a PreparedBasis,
    bounds: &'a SchwarzBounds,
    route: ResponseJk<'a>,
    pool: Option<&'a EnginePool>,
    band_bytes: usize,
    difference: bool,
}

impl<'a> OoJk<'a> {
    /// Four-centre J/K with a caller-held engine pool.
    pub(crate) fn exact(
        ctx: &'a ferric_core::parallel::ParallelContext,
        obs: &'a PreparedBasis,
        bounds: &'a SchwarzBounds,
        pool: &'a EnginePool,
        band_bytes: usize,
        difference: bool,
    ) -> Self {
        OoJk {
            ctx,
            obs,
            bounds,
            route: ResponseJk::exact(ctx, obs, bounds),
            pool: Some(pool),
            band_bytes,
            difference,
        }
    }

    /// The route of `scf` as described on [`OoJk`]: fitted for an RI-JK
    /// reference, four-centre (with `pool`) otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_reference(
        ctx: &'a ferric_core::parallel::ParallelContext,
        mol: &Molecule,
        obs: &'a PreparedBasis,
        bounds: &'a SchwarzBounds,
        scf: &ScfResult,
        pool: &'a EnginePool,
        band_bytes: usize,
        difference: bool,
    ) -> Result<Self, FerricError> {
        match rijk_route(scf) {
            Some(route) => Ok(OoJk {
                ctx,
                obs,
                bounds,
                route: ResponseJk::for_route(ctx, mol, obs, bounds, Some(route))?,
                pool: None,
                band_bytes,
                difference: false,
            }),
            None => Ok(Self::exact(ctx, obs, bounds, pool, band_bytes, difference)),
        }
    }

    /// The fitted route, `None` for four-centre J/K.
    pub(crate) fn fitted_route(&self) -> Option<&DfJkRoute> {
        self.route.route()
    }

    /// J and K of `d`, from `previous` by difference when that is enabled.
    pub(crate) fn build(
        &self,
        d: Array2<f64>,
        previous: Option<&DensityJk>,
    ) -> Result<DensityJk, FerricError> {
        if let (true, Some(prev), Some(pool)) = (self.difference, previous, self.pool) {
            let delta = &d - &prev.d;
            let (mut j, mut k) = (prev.j.clone(), prev.k.clone());
            ferric_scf::rhf::build_jk_with_pool_homogeneous(
                self.ctx,
                self.obs,
                self.bounds,
                JK_THRESH,
                &delta,
                &mut j,
                &mut k,
                pool,
                self.band_bytes,
            )?;
            return Ok(DensityJk { d, j, k });
        }
        let (j, k) = self
            .route
            .jk_with_pool(&d, JK_THRESH, self.pool, self.band_bytes)?;
        Ok(DensityJk { d, j, k })
    }
}

/// The route of an SCF that fitted J and K on one auxiliary basis with no
/// range separation and no COSX: the only fitted route [`OoJk`] follows.
pub(crate) fn rijk_route(scf: &ScfResult) -> Option<&DfJkRoute> {
    if scf.cosx_final.is_some() || scf.cosx_schedule.is_some() {
        return None;
    }
    scf.df_jk
        .as_ref()
        .filter(|r| r.rsh_k.is_none() && r.j_aux.is_some() && r.j_aux == r.k_aux)
}

/// Build the HF energy from MO coefficients + 1e integrals + J/K.
///
/// J and K come from `jk` (see [`OoJk`]), by difference from `previous` when
/// that route is on. Returns `(E_HF, F_AO, (D, J, K))`.
///
/// `vnn` is the FULL classical nuclear-repulsion-like constant: plain
/// `mol.nuclear_repulsion()` in vacuum, or (when an external potential is
/// present) that PLUS `ext.charge_nuclear_energy(mol) +
/// ext.field_nuclear_energy(mol)` — the same three-term sum
/// `ferric_scf::driver::prepare_scf_env` folds into its own `vnn` once before
/// the SCF loop (see that module). Passing plain `mol.nuclear_repulsion()`
/// here when `ext` is Some silently drops the classical charge-nuclear/
/// field-nuclear terms — this was a bug (found together with the hcore-only
/// bug this function's caller, `oo_ri_mp2`, fixes): the ~1.6 Ha spurious
/// energy lowering it produced is NOT a small missing correction, because an
/// UNCONSTRAINED Cayley orbital rotation can otherwise "discover" that
/// increasing the (uncompensated, missing) attractive charge-electron
/// one-electron term without the offsetting classical repulsion is
/// variationally favorable, collapsing well past any physical stationary
/// point. `vnn` must be computed ONCE by the caller (it does not depend on
/// the orbitals `c`) and threaded into every `compute_hf_energy` call for a
/// given `oo_ri_mp2`/`energy_at_kappa` run — never recomputed per call from
/// `mol` alone once `ext` is `Some`.
fn compute_hf_energy(
    jk: &OoJk<'_>,
    previous: Option<&DensityJk>,
    c: &Array2<f64>,
    nocc_total: usize,
    h: &Array2<f64>,
    vnn: f64,
) -> Result<(f64, Array2<f64>, DensityJk), FerricError> {
    let n = c.nrows();

    // Build density: D = 2 * C_occ C_occ^T
    let mut d = Array2::zeros((n, n));
    for mu in 0..n {
        for nu in 0..n {
            let mut sum = 0.0;
            for i in 0..nocc_total {
                sum += c[(mu, i)] * c[(nu, i)];
            }
            d[(mu, nu)] = 2.0 * sum;
        }
    }

    let djk = jk.build(d, previous)?;

    // F = H + J - 0.5*K
    let f = h + &djk.j - &(0.5 * &djk.k);

    // E_elec = 0.5 * tr(D * (H + F))
    let hpf = h + &f;
    let d = &djk.d;
    let e_elec: f64 = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| 0.5 * d[(i, j)] * hpf[(i, j)])
        .sum();
    let e_hf = e_elec + vnn;

    Ok((e_hf, f, djk))
}

/// Diagonal of `CᵀFC`, used ONLY as the diagonal-Hessian preconditioner of the
/// Newton step (`kappa_ai = -g_ai / (eps_a - eps_i + mu)`), in the solver's own
/// orbital frame.
///
/// These are NOT the MP2 denominators. Those come from [`semicanonical_rotation`]
/// (eigenvalues of the active occ-occ and vir-vir Fock blocks). Reading
/// denominators off this diagonal in a rotated frame was defect F2, the same
/// class as the Boys-screened `eps_loc` bug in `ferric-rpa/src/screen.rs`
/// (fixed 17e994e). "Small" off-diagonal Fock elements (~1e-3 at convergence)
/// did not make it harmless: they came with a ~1e-2 occ-occ/vir-vir gradient.
fn orbital_energies(c: &Array2<f64>, f: &Array2<f64>) -> Vec<f64> {
    let n = c.ncols();
    let f_mo = c.t().dot(f).dot(c);
    (0..n).map(|i| f_mo[(i, i)]).collect()
}

/// Symmetric eigendecomposition of one diagonal block `[lo, hi)` of `m`,
/// written into the same block of `u` (eigenvectors) and `eps` (eigenvalues,
/// ascending). The block is symmetrised first so that roundoff asymmetry in
/// `CᵀFC` cannot leak into the eigensolve.
fn eigh_block_into(
    m: &Array2<f64>,
    lo: usize,
    hi: usize,
    u: &mut Array2<f64>,
    eps: &mut [f64],
) -> Result<(), FerricError> {
    use ndarray_linalg::{Eigh, UPLO};
    if hi <= lo {
        return Ok(());
    }
    let blk = m.slice(ndarray::s![lo..hi, lo..hi]);
    let sym = 0.5 * (&blk + &blk.t());
    let (w, v) = sym
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("OO-RI-MP2 semicanonical eigh: {e}")))?;
    u.slice_mut(ndarray::s![lo..hi, lo..hi]).assign(&v);
    for (k, wk) in w.iter().enumerate() {
        eps[lo + k] = *wk;
    }
    Ok(())
}

/// Rotation to the SEMICANONICAL frame of an MO Fock matrix `f_mo = CᵀFC`:
/// the active occupied block `[first_occ, nocc_total)` and the virtual block
/// `[nocc_total, nmo)` are diagonalised separately. Frozen-core rows/columns
/// are left untouched (identity block, `eps = diag`).
///
/// Returns `(u, eps)` with `u` block-diagonal (so `C·u` spans the same
/// occupied and virtual spaces as `C`) and `eps` the orbital energies of
/// `C·u`: eigenvalues on the rotated blocks, the plain diagonal on the core.
///
/// Evaluating MP2 with these denominators in the frame `C·u` IS the full-Fock
/// (non-canonical) Hylleraas functional, so the resulting energy is invariant
/// to occ-occ / vir-vir rotations of `C` — see the module doc.
pub(crate) fn semicanonical_rotation(
    f_mo: &Array2<f64>,
    first_occ: usize,
    nocc_total: usize,
) -> Result<(Array2<f64>, Vec<f64>), FerricError> {
    let nmo = f_mo.nrows();
    let mut u = Array2::<f64>::eye(nmo);
    let mut eps: Vec<f64> = (0..nmo).map(|p| f_mo[(p, p)]).collect();
    eigh_block_into(f_mo, first_occ, nocc_total, &mut u, &mut eps)?;
    eigh_block_into(f_mo, nocc_total, nmo, &mut u, &mut eps)?;
    Ok((u, eps))
}

/// Löwdin (symmetric) re-orthonormalisation `C (CᵀSC)^{-1/2}`: the orthonormal
/// set closest to `C`.
///
/// Needed after DIIS extrapolation. DIIS on the MO coefficients returns a
/// LINEAR COMBINATION of coefficient matrices, which is not orthonormal. The
/// energy of a non-orthonormal `C` (non-idempotent `D = 2C_oC_oᵀ`) is not a
/// determinant energy, and the analytic orbital gradient assumes
/// orthonormality. Measured with a faithful emulation of this solver
/// (`scripts/oo_mp2_stationarity_proto.py solve`): without this step the
/// converged `C` is off orthonormality by 4.9e-5 (H2/cc-pVDZ) to 2.4e-5
/// (NH3/6-31G), which moved the converged energy by up to 7.8e-5 Ha.
pub(crate) fn lowdin_orthonormalize(
    c: &Array2<f64>,
    s: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    use ndarray_linalg::{Eigh, UPLO};
    let m = c.t().dot(s).dot(c);
    let sym = 0.5 * (&m + &m.t());
    let (w, v) = sym
        .eigh(UPLO::Lower)
        .map_err(|e| FerricError::General(format!("OO-RI-MP2 Löwdin eigh: {e}")))?;
    let mut v_scaled = v.clone();
    for (k, wk) in w.iter().enumerate() {
        if wk.is_nan() || *wk <= 0.0 {
            return Err(FerricError::General(format!(
                "OO-RI-MP2 Löwdin: MO metric CᵀSC is not positive definite (eigenvalue {wk:.3e}); \
                 the DIIS-extrapolated orbitals are linearly dependent"
            )));
        }
        let f = 1.0 / wk.sqrt();
        v_scaled.column_mut(k).mapv_inplace(|x| x * f);
    }
    Ok(c.dot(&v_scaled.dot(&v.t())))
}

/// Everything the solver needs at one set of orbitals `c` (the solver's own
/// frame), evaluated once.
struct OoPoint {
    e_hf: f64,
    f_ao: Array2<f64>,
    /// The HF density `2 C_occ C_occᵀ` with its J and K.
    hf_jk: DensityJk,
    /// Block-diagonal rotation to the semicanonical frame: `c_sc = c · u_sc`.
    u_sc: Array2<f64>,
    c_sc: Array2<f64>,
    /// Orbital energies of `c_sc` (the MP2 denominators).
    eps_sc: Vec<f64>,
    e_mp2: f64,
    /// `(naux, nocc·nvir)` dressed OV B tensor in the semicanonical frame.
    b_ov_sc: Array2<f64>,
}

impl OoPoint {
    fn total(&self) -> f64 {
        self.e_hf + self.e_mp2
    }
}

/// Evaluate the textbook OMP2 functional at `c`: HF energy and Fock matrix,
/// semicanonical frame, and RI-MP2 in that frame. `previous` is the point
/// whose J/K a difference build starts from (see [`OoJk`]).
#[allow(clippy::too_many_arguments)]
fn evaluate_point(
    jk: &OoJk<'_>,
    previous: Option<&DensityJk>,
    c: &Array2<f64>,
    h: &Array2<f64>,
    vnn: f64,
    ao: &OoRiMp2AoTensors,
    orb: &OrbitalSpace,
) -> Result<OoPoint, FerricError> {
    let (e_hf, f_ao, hf_jk) = compute_hf_energy(jk, previous, c, orb.nocc_total, h, vnn)?;
    let f_mo = c.t().dot(&f_ao).dot(c);
    let (u_sc, eps_sc) = semicanonical_rotation(&f_mo, orb.first_occ, orb.nocc_total)?;
    let c_sc = c.dot(&u_sc);
    let (e_mp2, b_ov_sc) = compute_rimp2_with_orbitals(ao, &c_sc, &eps_sc, orb)?;
    Ok(OoPoint {
        e_hf,
        f_ao,
        hf_jk,
        u_sc,
        c_sc,
        eps_sc,
        e_mp2,
        b_ov_sc,
    })
}

/// Orbital gradient `g_ai = +dE/dkappa_ai` at `point`, in the SOLVER's frame
/// (the frame of the `c` that `point` was evaluated at).
///
/// The gradient is computed in the semicanonical frame (`c_sc = c·u`) and
/// rotated back. Because `E` is invariant to occ-occ/vir-vir rotations,
/// `E(c·U(kappa)) = E(c_sc·U(uᵀ kappa u))`, so `g = U_v · g_sc · U_oᵀ` with
/// `U_o`/`U_v` the active-occupied / virtual blocks of `u`. Rotating back keeps
/// the DIIS error vector and the Newton step in one continuous frame (the
/// semicanonical frame itself jumps: eigenvector signs and order are
/// arbitrary).
///
/// `b_full` is placed against the budget in `gradient_b_blocks` and the t2
/// slabs here, each whole in memory only when it fits.
///
/// Also returns the Fock response's density `C W Cᵀ` with its J/K, built by
/// difference from `previous_response` when [`OoJk`] does that.
#[allow(clippy::too_many_arguments)]
fn orbital_gradient_solver_frame(
    point: &OoPoint,
    ao: &OoRiMp2AoTensors,
    jk: &OoJk<'_>,
    previous_response: Option<&DensityJk>,
    orb: &OrbitalSpace,
    budget_bytes: usize,
    rss_probe: bool,
    acc: &mut PhaseAccumulator,
) -> Result<(Array2<f64>, DensityJk), FerricError> {
    let OrbitalSpace {
        nocc,
        nocc_total,
        first_occ,
        nvir,
    } = *orb;
    // The run's J/K builders and whatever else the pool holds are live too.
    // What they leave narrows the panels and refuses nothing: either stage's
    // least still runs wherever the budget itself holds it.
    let [b_least, t2_least] = gradient_stage_least_bytes(ao.naux(), point.c_sc.ncols(), orb)?;
    let least = b_least.max(t2_least).saturating_add(ao.source_bytes());
    let budget_bytes = crate::mo_factors::budget_in_pool(budget_bytes, ao.source_bytes())
        .max(least.min(budget_bytes));
    let b = acc.time("gradient: b_full and its B blocks", || {
        let beside = b_block_stage_bytes(ao.naux(), orb);
        gradient_b_blocks(ao, &point.c_sc, orb, beside, budget_bytes, rss_probe)
    })?;
    // t2 as occupied slabs placed beside the B blocks and the gradient
    // intermediates: whole in memory when it fits (one panel, the bits of
    // `compute_t2`), else on disk or recomputed from `b_ov` per panel.
    let space = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);
    let (t2_res, t2_bytes) = crate::mo_factors::rows_placement(
        "OO-RI-MP2 t2 occupied slabs",
        t2_slab_shape(orb),
        t2_stage_bytes(b.naux, orb).saturating_add(ao.source_bytes()),
        budget_bytes,
    )?;
    let _t2_charge = crate::rimp2::charge_mo_side_soft(
        "OO-RI-MP2 t2 (whole, or the panels being read)",
        t2_bytes,
    );
    let mut t2 = acc.time("gradient: t2 and (ia|jb)", || {
        t2_panels(&point.b_ov_sc, &point.eps_sc, space, &t2_res)
    })?;
    let f_mo_sc = point.c_sc.t().dot(&point.f_ao).dot(&point.c_sc);
    let (g_sc, response_jk) = compute_orbital_gradient(
        &point.c_sc,
        &f_mo_sc,
        &mut t2,
        &b,
        orb,
        jk,
        previous_response,
        budget_bytes,
        acc,
    )?;
    let u_o = point.u_sc.slice(ndarray::s![
        first_occ..first_occ + nocc,
        first_occ..first_occ + nocc
    ]);
    let u_v = point.u_sc.slice(ndarray::s![nocc_total.., nocc_total..]);
    Ok((u_v.dot(&g_sc).dot(&u_o.t()), response_jk))
}

/// Bytes beside `b_full` and the AO source while the gradient's B blocks are
/// copied out: the blocks and the point's own `b_ov`.
fn b_block_stage_bytes(naux: usize, orb: &OrbitalSpace) -> usize {
    crate::orbital_gradient_gemm::GradientB::elems(naux, orb.nocc, orb.nvir)
        .saturating_add(naux.saturating_mul(orb.nocc).saturating_mul(orb.nvir))
        .saturating_mul(8)
}

/// Bytes the two stages of the orbital gradient hold at their narrowest beside
/// the AO source and the J/K builders: the B blocks copied out of the least
/// panels of `b_full`, and the intermediates with the t2 slabs one row at a time.
/// Room for the panels read ahead from disk is in it: a run that recomputes them
/// needs less ([`gradient_floor_bytes`]).
fn gradient_stage_least_bytes(
    naux: usize,
    nmo: usize,
    orb: &OrbitalSpace,
) -> Result<[usize; 2], FerricError> {
    Ok([
        b_full_least_bytes(naux, nmo)?.saturating_add(b_block_stage_bytes(naux, orb)),
        t2_stage_bytes(naux, orb).saturating_add(t2_least_slab_bytes(orb)),
    ])
}

/// The least bytes either stage of [`gradient_stage_least_bytes`] is admitted
/// in, on the tier that holds least.
fn gradient_floor_bytes(
    naux: usize,
    nmo: usize,
    orb: &OrbitalSpace,
) -> Result<[usize; 2], FerricError> {
    let policy = ferric_tensors::store::storage_policy()?;
    let b_full = b_full_floor_bytes(naux, nmo, policy);
    let t2 = t2_slab_shape(orb).least_bytes(policy);
    Ok([
        b_full.saturating_add(b_block_stage_bytes(naux, orb)),
        t2.saturating_add(t2_stage_bytes(naux, orb)),
    ])
}

/// The least bytes `b_full` is admitted in under `policy`, on the tier that holds
/// least ([`b_full_least_bytes`] keeps room to read ahead).
pub(crate) fn b_full_floor_bytes(
    naux: usize,
    nmo: usize,
    policy: ferric_tensors::store::StoragePolicy,
) -> usize {
    b_full_shape(naux, nmo, 0).least_bytes(policy)
}

/// The t2 slabs of the gradient, one occupied row and up.
fn t2_slab_shape(orb: &OrbitalSpace) -> crate::mo_factors::RowPanelShape {
    crate::mo_factors::RowPanelShape {
        rows: orb.nocc,
        cols: orb.nvir * orb.nocc * orb.nvir,
        align: 1,
        live: T2_LIVE_PANELS,
        recomputable: true,
    }
}

/// Bytes of the t2 slabs live at once, one occupied row each.
fn t2_least_slab_bytes(orb: &OrbitalSpace) -> usize {
    orb.nvir
        .saturating_mul(orb.nocc)
        .saturating_mul(orb.nvir)
        .saturating_mul(8 * T2_LIVE_PANELS)
}

/// Refuse an [`oo_ri_mp2`] run whose orbital gradient cannot fit `budget_bytes`,
/// from the molecule and the sizes alone: for a driver to call before the
/// reference SCF. `nmo` is the orbitals the SCF will keep
/// ([`ferric_scf::lindep::retained_orbitals`]). A budget this admits runs: the AO
/// source and the J/K builders take their tiers from what the gradient leaves. An
/// in-core ERI store asked for by name (`[scf] eri = "incore"`) is kept, and is
/// not counted here.
///
/// # Errors
///
/// A stage of the gradient does not fit; the message names its bytes.
pub fn oo_ri_mp2_preflight(
    mol: &Molecule,
    nmo: usize,
    naux: usize,
    frozen_core: usize,
    budget_bytes: usize,
) -> Result<(), FerricError> {
    let nocc_total = mol.nelec() as usize / 2;
    let nocc = active_occ(nocc_total, frozen_core)?;
    let nvir = nmo.saturating_sub(nocc_total);
    let label = "OO-RI-MP2 gradient intermediates";
    check_gradient_intermediates_alloc(label, nocc, nvir, naux, nmo, budget_bytes)?;
    let orb = OrbitalSpace::new(nocc, nvir, nocc_total, frozen_core);
    let [b_full, t2] = gradient_floor_bytes(naux, nmo, &orb)?;
    let what = "OO-RI-MP2 gradient B blocks and the least panels of b_full";
    ferric_core::memory::check_alloc(what, b_full, budget_bytes)?;
    let what = "OO-RI-MP2 gradient intermediates and the least t2 slabs";
    ferric_core::memory::check_alloc(what, t2, budget_bytes)
}

/// Panels of t2 slabs live at once in a sweep ([`for_each_pair_batch`]): the one
/// in use and, from disk, the one being read.
pub(crate) const T2_LIVE_PANELS: usize = 2;

/// Bytes beside the t2 slabs and the AO source in the gradient's GEMMs: its
/// intermediates ([`gradient_intermediate_elems`]) and the point's `b_ov`.
fn t2_stage_bytes(naux: usize, orb: &OrbitalSpace) -> usize {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        ..
    } = *orb;
    gradient_intermediate_elems(nocc, nvir, naux, nocc_total + nvir)
        .saturating_add(naux.saturating_mul(nocc).saturating_mul(nvir))
        .saturating_mul(8)
}

/// The budget of the AO source an OO-RI-MP2 run holds throughout: what the
/// tighter of the gradient's two stages leaves it, `b_full` beside its B
/// blocks ([`split_b_full`]) or the t2 slabs beside the intermediates.
fn oo_source_budget((naux, nao): (usize, usize), orb: &OrbitalSpace, budget: usize) -> usize {
    let nmo = orb.nocc_total + orb.nvir;
    let b_full = split_b_full((naux, nao, nmo), b_block_stage_bytes(naux, orb), budget);
    let slab = orb
        .nvir
        .saturating_mul(orb.nocc)
        .saturating_mul(orb.nvir)
        .saturating_mul(8);
    let t2 = crate::mo_factors::split_ao_source(
        (naux, nao),
        crate::mo_factors::StreamedBytes {
            whole: slab.saturating_mul(orb.nocc),
            chunk: 0,
            floor: slab.saturating_mul(T2_LIVE_PANELS),
        },
        t2_stage_bytes(naux, orb),
        budget,
    );
    b_full.source_budget.min(t2.source_budget)
}

/// The B blocks the orbital gradient reads ([`GradientB`](crate::orbital_gradient_gemm::GradientB)),
/// copied out of `b_full` on `c` held as MO-row panels
/// ([`OoRiMp2AoTensors::b_full_panels`]) placed by [`b_full_residency`]
/// beside the AO source and `beside` bytes (the blocks and whatever else the
/// caller holds): whole in memory when it fits (one pass, the bits of
/// [`compute_b_full_mo_with`]), else on disk or recomputed in panels.
/// `b_full` is dropped here. The open-shell gradient calls it once per spin.
pub(crate) fn gradient_b_blocks(
    ao: &OoRiMp2AoTensors,
    c: &Array2<f64>,
    orb: &OrbitalSpace,
    beside: usize,
    budget_bytes: usize,
    rss_probe: bool,
) -> Result<crate::orbital_gradient_gemm::GradientB, FerricError> {
    use crate::orbital_gradient_gemm::GradientB;
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    let (naux, nmo) = (ao.naux(), c.ncols());
    let resident = beside.saturating_add(ao.source_bytes());
    let residency = b_full_residency(naux, nmo, resident, budget_bytes)?;
    // Soft: the bytes the store holds in memory (all of `b_full`, or one
    // panel being read or produced), while the blocks are copied out.
    let _charge = crate::rimp2::charge_mo_side_soft(
        "OO-RI-MP2 b_full (whole or one panel) while its B blocks are copied",
        residency
            .panel_rows
            .min(nmo)
            .saturating_mul(naux)
            .saturating_mul(nmo)
            .saturating_mul(8),
    );
    let mut panels = ao.b_full_panels(c, &residency)?;
    // Stage-seam RSS safety net (observational only): `b_full` and the
    // amplitudes are the two largest allocations of an iteration.
    if rss_probe {
        ferric_core::memory::warn_if_rss_over("OO-RI-MP2 b_full built", budget_bytes, 1.1);
    }
    GradientB::from_panels(&mut panels, nocc, nvir, first_occ, nocc_total)
}

/// The antisymmetric `(nmo, nmo)` matrix with `x` (shape `(nvir, nocc)`) in
/// its active virtual-occupied block and `−xᵀ` in the occupied-virtual one.
fn embed_ov_antisymmetric(x: &Array2<f64>, orb: &OrbitalSpace, nmo: usize) -> Array2<f64> {
    let mut m = Array2::zeros((nmo, nmo));
    for a in 0..orb.nvir {
        let a_mo = orb.nocc_total + a;
        for i in 0..orb.nocc {
            let i_mo = orb.first_occ + i;
            m[(a_mo, i_mo)] = x[(a, i)];
            m[(i_mo, a_mo)] = -x[(a, i)];
        }
    }
    m
}

/// The solver's orbital gradients across iterations.
#[derive(Default)]
struct GradientState {
    /// The response density's J/K at the last point whose gradient was
    /// built: where the next one starts from by difference, and what the
    /// result hands the nuclear gradient.
    last_response: Option<DensityJk>,
    /// A gradient already built at the current point (the energy-converged
    /// recheck), used by the next iteration instead of building it again.
    at_point: Option<Array2<f64>>,
}

impl GradientState {
    /// The orbital gradient at `point` (see [`orbital_gradient_solver_frame`]):
    /// the one already built there, else a new build.
    #[allow(clippy::too_many_arguments)]
    fn at(
        &mut self,
        point: &OoPoint,
        ao: &OoRiMp2AoTensors,
        jk: &OoJk<'_>,
        orb: &OrbitalSpace,
        budget_bytes: usize,
        rss_probe: bool,
        acc: &mut PhaseAccumulator,
    ) -> Result<Array2<f64>, FerricError> {
        if let Some(g) = self.at_point.take() {
            return Ok(g);
        }
        let (g, response) = orbital_gradient_solver_frame(
            point,
            ao,
            jk,
            self.last_response.as_ref(),
            orb,
            budget_bytes,
            rss_probe,
            acc,
        )?;
        self.last_response = Some(response);
        Ok(g)
    }
}

/// Orbital-energy (Fock) response of the MP2 energy to an occ-vir rotation,
/// the term the full-Fock Hylleraas functional adds on top of the fixed-
/// denominator integral response.
///
/// With `W = dE_MP2/dF_pq` the unrelaxed MP2 density (`P_oo + P_ooᵀ`,
/// `P_vv + P_vvᵀ` from [`build_mp2_density`], zero elsewhere) and the rotation
/// `dC_k = C_c`, `dC_c = -C_k` (so `dD = 2(C_c C_kᵀ + C_k C_cᵀ)`):
///
/// ```text
///   Σ_pq W_pq dF_pq/dkappa_ck
///     = 2·[(F·W)_ck − (W·F)_ck]            (orbital-rotation part)
///     + 4·[Cᵀ G[C W Cᵀ] C]_ck,  G[X] = J[X] − ½K[X]   (density part)
/// ```
///
/// The density part is ONE J/K build on the pseudo-density `C W Cᵀ`, on the
/// same route ([`OoJk`]) as the Fock matrix whose response this is (the one
/// in `compute_hf_energy`): four-centre for a four-centre functional. The shipped code built it
/// per `(c,k)` from RI integrals (`-4(pp|ck)_RI + 2(pc|pk)_RI` on the diagonal
/// only). That RI mismatch alone left a κ-independent error of 1.2e-6 to
/// 3.8e-5 Ha/rad at the canonical RHF point. The rotation part was dropped
/// entirely: it vanishes only where `F_ov = 0`, i.e. at the RHF start, and
/// never at an OO iterate.
/// Returns the gradient and `C W Cᵀ` with its J/K.
fn fock_response_gradient(
    c: &Array2<f64>,
    f_mo: &Array2<f64>,
    t2: &mut ferric_tensors::store::Panels<'_>,
    orb: &OrbitalSpace,
    jk: &OoJk<'_>,
    previous: Option<&DensityJk>,
    acc: &mut PhaseAccumulator,
) -> Result<(Array2<f64>, DensityJk), FerricError> {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    let nmo = c.ncols();
    let tok = acc.begin("  MP2 density");
    let (p_oo, p_vv) = build_mp2_density_panels(t2, nocc, nvir)?;
    acc.stop_nested(tok);
    let mut w = Array2::<f64>::zeros((nmo, nmo));
    for i in 0..nocc {
        for j in 0..nocc {
            w[(first_occ + i, first_occ + j)] = p_oo[(i, j)] + p_oo[(j, i)];
        }
    }
    for a in 0..nvir {
        for b in 0..nvir {
            w[(nocc_total + a, nocc_total + b)] = p_vv[(a, b)] + p_vv[(b, a)];
        }
    }
    let w_ao = c.dot(&w).dot(&c.t());
    let tok = acc.begin("  J/K");
    let w_jk = jk.build(w_ao, previous)?;
    acc.stop_nested(tok);
    let g_ao = &w_jk.j - &(0.5 * &w_jk.k);
    let g_mo = c.t().dot(&g_ao).dot(c);
    let fw = f_mo.dot(&w);
    let wf = w.dot(f_mo);
    let mut g = Array2::<f64>::zeros((nvir, nocc));
    for a in 0..nvir {
        let a_mo = nocc_total + a;
        for i in 0..nocc {
            let i_mo = first_occ + i;
            g[(a, i)] = 4.0 * g_mo[(a_mo, i_mo)] + 2.0 * (fw[(a_mo, i_mo)] - wf[(a_mo, i_mo)]);
        }
    }
    Ok((g, w_jk))
}

/// Below this many (ia,jb) pairs the elementwise denominator-divide pass
/// after the `eri_ov` GEMM runs serially (rayon dispatch overhead beats the
/// win on tiny jobs). Pure function of `nov²`, never of thread count — same
/// discipline as `PAR_2E_QUARTET_THRESHOLD` (ferric-scf/src/gradient.rs) and
/// `PAR_DENSITY_PAIRS_THRESHOLD` (ferric-scf/src/pairs.rs).
const PAR_T2_ELEMENT_THRESHOLD: usize = 4096;

/// Element count of the dense intermediates [`compute_orbital_gradient`]
/// holds co-resident, shared by its pre-flight guard and its pool charge:
///
/// * the integral response: `b_ov` (naux×nov), `b_vv` (naux×nvir²), `b_oo`
///   (naux×nocc²), `ooov` (nocc²×nov) and the `Γ` rows (nocc×naux·nvir).
/// * [`fock_response_gradient`]: `P_oo`/`P_vv`, and eight nmo×nmo planes (`W`,
///   `C W Cᵀ`, `J`, `K`, `G`, `CᵀGC`, `F·W`, `W·F`).
fn gradient_intermediate_elems(nocc: usize, nvir: usize, naux: usize, nmo: usize) -> usize {
    let nov = nocc.saturating_mul(nvir);
    let aux_elems = naux.saturating_mul(
        nov.saturating_add(nvir.saturating_mul(nvir))
            .saturating_add(nocc.saturating_mul(nocc)),
    ); // b_ov + b_vv + b_oo
    let ooov = nocc.saturating_mul(nocc).saturating_mul(nov);
    let gamma = naux.saturating_mul(nov);
    let fock_resp = nmo
        .saturating_mul(nmo)
        .saturating_mul(8)
        .saturating_add(nocc.saturating_mul(nocc))
        .saturating_add(nvir.saturating_mul(nvir));
    aux_elems
        .saturating_add(ooov)
        .saturating_add(gamma)
        .saturating_add(fock_resp)
}

/// Fail-fast pre-flight guard for the dense MO-space intermediates
/// [`compute_orbital_gradient`] allocates unconditionally (see
/// [`gradient_intermediate_elems`]). None of these is blocked, so the budget
/// check has to happen up front. The co-resident t2 in the caller is guarded by
/// `orbital_gradient_solver_frame` (t2 slabs).
///
/// `budget_bytes` is the already-resolved [`ferric_core::memory::resolve_budget_bytes`]
/// value, threaded down from `oo_ri_mp2`'s once-per-call resolution. Pure arithmetic: never allocates.
fn check_gradient_intermediates_alloc(
    label: &str,
    nocc: usize,
    nvir: usize,
    naux: usize,
    nmo: usize,
    budget_bytes: usize,
) -> Result<(), FerricError> {
    let peak = gradient_intermediate_elems(nocc, nvir, naux, nmo).saturating_mul(8);
    ferric_core::memory::check_alloc(
        &format!("{label} (nocc={nocc}, nvir={nvir}, naux={naux}, nmo={nmo}; co-resident b_ov/b_vv/b_oo + ooov + Fock-response planes)"),
        peak,
        budget_bytes,
    )
}

/// The t2 amplitudes and the `(ia|jb)` integrals from the dressed `(P|ia)`
/// tensor `b_flat`, shape `(naux, nocc·nvir)`.
///
/// Returns `(t2, eri_ov)`, both flat C-order of length `(nocc·nvir)²`, indexed
/// `[ia·nov + jb]` with `ia = i·nvir + a`, `jb = j·nvir + b`:
///
/// ```text
///   eri_ov[ia,jb] = Σ_P b_flat[P,ia] · b_flat[P,jb]
///   t2[ia,jb]     = eri_ov[ia,jb] / (ε_i + ε_j − ε_a − ε_b)
/// ```
///
/// `eri_ov` is one `b_flatᵀ · b_flat` product, `2·naux·nov²` FLOPs, run
/// through [`ferric_core::linalg::par_gemm`]: fixed 128-column blocks on the
/// rayon pool at one BLAS thread each, so the result does not depend on the
/// thread count. The product is written into the returned buffer; no second
/// `nov²` copy is made.
pub fn compute_t2_and_integrals(
    b_flat: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    nocc_total: usize,
    first_occ: usize,
    _naux: usize,
) -> (Vec<f64>, Vec<f64>) {
    let eri_ov = eri_ov_product(b_flat, nvir);
    let mut t2 = eri_ov.clone();
    divide_by_mp2_denominators(&mut t2, eps, nocc, nvir, nocc_total, first_occ);
    (t2, eri_ov)
}

/// The t2 amplitudes alone: [`compute_t2_and_integrals`]'s `t2`, bit for bit,
/// in ONE `nov²` buffer (the `(ia|jb)` product is divided in place). For the
/// callers that never read the integrals, which is every production caller.
pub fn compute_t2(
    b_flat: &Array2<f64>,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    nocc_total: usize,
    first_occ: usize,
) -> Vec<f64> {
    let mut t2 = eri_ov_product(b_flat, nvir);
    divide_by_mp2_denominators(&mut t2, eps, nocc, nvir, nocc_total, first_occ);
    t2
}

/// The rows `(ia|·)` of the occupied orbitals from `i0` that `out` holds, one
/// [`ferric_core::linalg::par_gemm_into`] per orbital, so a slab of any number
/// of orbitals runs the products of the whole. Blocks of one orbital cost
/// nothing on benzene/cc-pVTZ (0.96 and 0.98 of one GEMM at 1 and 3 threads).
fn ovov_rows(
    b_flat: &Array2<f64>,
    i0: usize,
    nvir: usize,
    mut out: ndarray::ArrayViewMut2<'_, f64>,
) {
    for (r, rows) in out
        .axis_chunks_iter_mut(ndarray::Axis(0), nvir.max(1))
        .enumerate()
    {
        let i = i0 + r;
        let a = b_flat.slice(ndarray::s![.., i * nvir..(i + 1) * nvir]);
        ferric_core::linalg::par_gemm_into(1.0, &a.t(), &b_flat.view(), 0.0, rows);
    }
}

/// `(ia|jb) = Σ_P b[P,ia] b[P,jb]` as a flat C-order `nov²` vector, through
/// [`ferric_core::linalg::par_gemm`] (fixed column blocks: the bits do not
/// depend on the thread count).
fn eri_ov_product(b_flat: &Array2<f64>, nvir: usize) -> Vec<f64> {
    let nov = b_flat.ncols();
    let mut eri_ov_mat = Array2::<f64>::zeros((nov, nov));
    ovov_rows(b_flat, 0, nvir, eri_ov_mat.view_mut());
    // `zeros` is C-order, so the raw vector is `eri_ov[ia*nov + jb]`.
    eri_ov_mat.into_raw_vec_and_offset().0
}

/// `x[ia,jb] /= ε_i + ε_j − ε_a − ε_b` over a flat `nov²` buffer, in place.
fn divide_by_mp2_denominators(
    x: &mut [f64],
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    nocc_total: usize,
    first_occ: usize,
) {
    divide_rows_by_mp2_denominators(x, 0, eps, nocc, nvir, nocc_total, first_occ);
}

/// [`divide_by_mp2_denominators`] on the rows `ia0..` of the `nov²` buffer
/// held in `x` (whole rows). Each row is divided on its own, so the bits do
/// not depend on which rows share the call or on the fan-out.
fn divide_rows_by_mp2_denominators(
    x: &mut [f64],
    ia0: usize,
    eps: &[f64],
    nocc: usize,
    nvir: usize,
    nocc_total: usize,
    first_occ: usize,
) {
    let nov = nocc * nvir;
    if nov == 0 {
        return;
    }
    let fill_row = |ia: usize, row: &mut [f64]| {
        let i = ia / nvir;
        let a = ia % nvir;
        for j in 0..nocc {
            for b in 0..nvir {
                let jb = j * nvir + b;
                let denom = eps[first_occ + i] + eps[first_occ + j]
                    - eps[nocc_total + a]
                    - eps[nocc_total + b];
                row[jb] /= denom;
            }
        }
    };

    if x.len() < PAR_T2_ELEMENT_THRESHOLD {
        for (r, row) in x.chunks_mut(nov).enumerate() {
            fill_row(ia0 + r, row);
        }
    } else {
        use rayon::prelude::*;
        x.par_chunks_mut(nov)
            .enumerate()
            .for_each(|(r, row)| fill_row(ia0 + r, row));
    }
}

/// Build the full relaxed 1-PDM for OO-MP2 in MO basis.
///
/// For OO-MP2, the density is already "relaxed" because it is a stationary
/// point w.r.t. orbital rotations. The MO-basis density is:
///   P_pq = delta_pq (for occ) + P^MP2_pq
pub fn build_oo_mp2_relaxed_density(
    t2: &[f64],
    nocc: usize,
    nvir: usize,
    nmo: usize,
    first_occ: usize,
) -> Array2<f64> {
    let (p_oo, p_vv) = build_mp2_density(t2, nocc, nvir);
    let mut p = Array2::zeros((nmo, nmo));

    // HF occupied part
    for i in 0..nocc {
        let idx = first_occ + i;
        p[(idx, idx)] = 2.0;
    }

    // MP2 correction
    for i in 0..nocc {
        for j in 0..nocc {
            p[(first_occ + i, first_occ + j)] += p_oo[(i, j)];
        }
    }
    for a in 0..nvir {
        for b in 0..nvir {
            let nocc_total = nmo - nvir;
            p[(nocc_total + a, nocc_total + b)] += p_vv[(a, b)];
        }
    }
    p
}

/// Scratch cap, in f64 elements, for one task of [`build_mp2_density`]
/// (16 MiB). A constant, so the slab widths and the summation order do not
/// depend on the thread count or the memory budget.
pub(crate) const MP2_DENSITY_SLAB_ELEMS: usize = 1 << 21;

/// The unrelaxed MP2 one-particle density blocks `(P_oo, P_vv)` in the MO
/// basis, from the flat amplitudes `t2[ia·nov + jb]` (`ia = i·nvir + a`):
///
/// ```text
///   P_ij = − Σ_kab t_ik^ab (2 t_jk^ab − t_jk^ba)
///   P_ab =   Σ_ijc t_ij^ac (2 t_ij^bc − t_ij^cb)
/// ```
///
/// With `A_ij` the `nvir × nvir` block `t2[(i,·),(j,·)]`, these are
///
/// ```text
///   P_vv      = Σ_i Σ_j A_ij · (2 A_ijᵀ − A_ij)
///   P_oo[i,j] = − Σ_k ⟨A_ik, 2 A_jk − A_jkᵀ⟩
/// ```
///
/// `P_vv` is one task per `i`: a GEMM of the contiguous `nvir × nov` row
/// block of `t2` against the stacked `2 A_ijᵀ − A_ij`, in slabs of `j`
/// (`2·nocc²·nvir³` FLOPs in total). `P_oo` is one task per `k`: a GEMM of
/// the gathered `nocc × nvir²` slices, in slabs of `a` (`2·nocc³·nvir²`
/// FLOPs). Tasks run on the rayon pool at one BLAS thread and their results
/// are added in index order, so the densities do not depend on the thread
/// count. Scratch is at most `max(MP2_DENSITY_SLAB_ELEMS, nvir²)` elements
/// per `P_vv` task and `2·max(MP2_DENSITY_SLAB_ELEMS, nocc·nvir)` per `P_oo`
/// task.
///
/// `t2` needs no symmetry: `t_ij^ab = t_ji^ba` is not assumed.
pub fn build_mp2_density(t2: &[f64], nocc: usize, nvir: usize) -> (Array2<f64>, Array2<f64>) {
    build_mp2_density_slabbed(t2, nocc, nvir, MP2_DENSITY_SLAB_ELEMS)
}

/// [`build_mp2_density`] with the per-task scratch cap as an argument, so a
/// test can force several slabs on a small system.
fn build_mp2_density_slabbed(
    t2: &[f64],
    nocc: usize,
    nvir: usize,
    slab_elems: usize,
) -> (Array2<f64>, Array2<f64>) {
    let width = WorkerWidth::UNBOUNDED;
    pair_density_slabbed(t2, nocc, nvir, slab_elems, PairDensity::Mp2, width)
}

/// Which amplitude-pair density [`pair_density_slabbed`] builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PairDensity {
    /// `P(t, 2t − t̄)`: [`build_mp2_density`].
    Mp2,
    /// `P(t, t)`: [`crate::rimp2::opposite_spin_density`].
    OppositeSpin,
}

impl PairDensity {
    /// `(d, e)` of the `P_oo` partner `M = d·A − e·Aᵀ`.
    fn oo_weights(self) -> (f64, f64) {
        match self {
            PairDensity::Mp2 => (2.0, 1.0),
            PairDensity::OppositeSpin => (1.0, 0.0),
        }
    }

    /// One `i` of `P_vv` from the slab `A_i` (`nvir × nov`).
    fn vv(
        self,
        a_i: ndarray::ArrayView2<'_, f64>,
        nocc: usize,
        nvir: usize,
        slab_elems: usize,
    ) -> Array2<f64> {
        match self {
            PairDensity::Mp2 => density_vv_task(a_i, nocc, nvir, slab_elems),
            PairDensity::OppositeSpin => a_i.dot(&a_i.t()),
        }
    }
}

/// What a narrowed fan-out of the pair-density tasks is reported and charged as.
pub(crate) const DENSITY_WIDTH: &str = "MP2 pair-density workers";

/// `task(0..n)` in index order, as many at once as `width` has room for.
fn density_tasks(
    n: usize,
    width: WorkerWidth,
    task: impl Fn(usize) -> Array2<f64> + Sync + Send,
) -> Vec<Array2<f64>> {
    let mut parts = Vec::with_capacity(n);
    let wave = width.wave_len(DENSITY_WIDTH, n);
    ordered_waves(n, wave, task, |_, p| parts.push(p));
    parts
}

/// Bytes the pair-density build holds beside the amplitudes:
/// `(results, one worker)`. The results are one `nvir²` and one `nocc²` array
/// per occupied orbital, summed at the end; a worker holds one partner slab of
/// the `P_vv` task or two of the `P_oo` task, [`MP2_DENSITY_SLAB_ELEMS`] each
/// at most (or one orbital's block, when that is larger).
pub(crate) fn pair_density_bytes(nocc: usize, nvir: usize) -> (usize, usize) {
    let (oo, vv) = (nocc.saturating_mul(nocc), nvir.saturating_mul(nvir));
    let nov = nocc.saturating_mul(nvir);
    let slabs = |unit: usize, n: usize| {
        (MP2_DENSITY_SLAB_ELEMS / unit.max(1))
            .clamp(1, n.max(1))
            .saturating_mul(unit)
    };
    let worker = slabs(vv, nocc).max(slabs(nov, nvir).saturating_mul(2));
    let results = nocc.saturating_add(1).saturating_mul(oo.saturating_add(vv));
    (results.saturating_mul(8), worker.saturating_mul(8))
}

/// `(P_oo, P_vv)` of `kind` from the flat amplitudes: per-`i` `P_vv` tasks
/// on the slab of `i`, per-`k` `P_oo` tasks ([`density_oo_task`]), one BLAS
/// thread each, summed in index order (thread-count independent).
pub(crate) fn pair_density_slabbed(
    t2: &[f64],
    nocc: usize,
    nvir: usize,
    slab_elems: usize,
    kind: PairDensity,
    width: WorkerWidth,
) -> (Array2<f64>, Array2<f64>) {
    use ndarray::{s, ArrayView2};

    let nov = nocc * nvir;
    assert_eq!(t2.len(), nov * nov, "build_mp2_density: t2 length");
    if nov == 0 {
        return (Array2::zeros((nocc, nocc)), Array2::zeros((nvir, nvir)));
    }
    let t = ArrayView2::from_shape((nov, nov), t2).expect("t2 is nov x nov");
    let slab = |i: usize| t.slice(s![i * nvir..(i + 1) * nvir, ..]);
    let block =
        |i: usize, j: usize| t.slice(s![i * nvir..(i + 1) * nvir, j * nvir..(j + 1) * nvir]);
    // One BLAS thread per task whatever the caller's serial-section count,
    // and results added in index order.
    let (per_i, per_k): (Vec<Array2<f64>>, Vec<Array2<f64>>) =
        ferric_integrals::blas_threads::with_blas_threads(1, || {
            (
                density_tasks(nocc, width, |i| kind.vv(slab(i), nocc, nvir, slab_elems)),
                density_tasks(nocc, width, |k| {
                    density_oo_task(|i| block(i, k), nocc, nvir, slab_elems, kind.oo_weights())
                }),
            )
        });
    (
        sum_in_order(nocc, nocc, &per_k),
        sum_in_order(nvir, nvir, &per_i),
    )
}

fn sum_in_order(r: usize, c: usize, parts: &[Array2<f64>]) -> Array2<f64> {
    let mut acc = Array2::<f64>::zeros((r, c));
    for p in parts {
        acc += p;
    }
    acc
}

/// The amplitude blocks of the occupied rows `[k0, k1)` that one panel of t2
/// slabs ([`t2_panels`]) holds, of `nvir × nvir` each.
///
/// Closed-shell amplitudes have `t_ak^xy = t_ka^yx`, so the column block `A_ak`
/// is read as `A_kaᵀ` and a batch needs its own panel only. A task that belongs
/// to `k` reads row `k` in every tier, in memory too, so it has the same bits in
/// each: `A_ak` as stored is another GEMM's output and may differ in the last
/// digit.
pub(crate) struct PairBatch<'a> {
    /// First occupied row of the batch.
    pub(crate) k0: usize,
    /// One past the last.
    pub(crate) k1: usize,
    nvir: usize,
    /// `((k − k0)·nvir + x, b·nvir + y)`.
    rows: ndarray::ArrayView2<'a, f64>,
}

impl<'a> PairBatch<'a> {
    /// The rows of `k`: `[A_k0, A_k1, ...]`, `nvir × nov`.
    fn slab(&self, k: usize) -> ndarray::ArrayView2<'a, f64> {
        let at = (k - self.k0) * self.nvir;
        self.rows.slice_move(ndarray::s![at..at + self.nvir, ..])
    }

    /// `[A_kb, A_bk]` of a `k` in the batch.
    pub(crate) fn pair(&self, k: usize, b: usize) -> [ndarray::ArrayView2<'a, f64>; 2] {
        let cols = b * self.nvir..(b + 1) * self.nvir;
        let a_kb = self.slab(k).slice_move(ndarray::s![.., cols]);
        [a_kb, a_kb.reversed_axes()]
    }
}

/// Hand every panel of the t2 slabs `t2` to `f` as a [`PairBatch`], in ascending
/// order: one sweep, on every tier.
pub(crate) fn for_each_pair_batch(
    t2: &mut ferric_tensors::store::Panels<'_>,
    nocc: usize,
    nvir: usize,
    mut f: impl FnMut(&PairBatch<'_>) -> Result<(), FerricError>,
) -> Result<(), FerricError> {
    let nov = nocc * nvir;
    if nov == 0 {
        return Ok(());
    }
    t2.for_each_panel(|k0, v| {
        let n = v.nrows();
        let flat = v.to_slice().expect("a panel is contiguous");
        f(&PairBatch {
            k0,
            k1: k0 + n,
            nvir,
            rows: ndarray::ArrayView2::from_shape((n * nvir, nov), flat)
                .expect("panel is n*nvir x nov"),
        })
    })
}

/// One `i` of `P_vv` ([`build_mp2_density`]): `Σ_j A_ij · (2 A_ijᵀ − A_ij)`
/// from the slab `A_i = t2[(i,·), :]` (`nvir × nov`), in slabs of `j`.
fn density_vv_task(
    a_i: ndarray::ArrayView2<'_, f64>,
    nocc: usize,
    nvir: usize,
    slab_elems: usize,
) -> Array2<f64> {
    use ferric_core::linalg::gemm;
    use ndarray::{s, Zip};
    let j_slab = (slab_elems / (nvir * nvir)).clamp(1, nocc);
    let mut acc = Array2::<f64>::zeros((nvir, nvir));
    let mut m = Array2::<f64>::zeros((j_slab * nvir, nvir));
    for j0 in (0..nocc).step_by(j_slab) {
        let j1 = (j0 + j_slab).min(nocc);
        for j in j0..j1 {
            let a_ij = a_i.slice(s![.., j * nvir..(j + 1) * nvir]);
            let rows = (j - j0) * nvir..(j - j0 + 1) * nvir;
            Zip::from(m.slice_mut(s![rows, ..]))
                .and(&a_ij)
                .and(a_ij.t())
                .for_each(|out, &x, &xt| *out = 2.0 * xt - x);
        }
        let a_slab = a_i.slice(s![.., j0 * nvir..j1 * nvir]);
        let m_slab = m.slice(s![..(j1 - j0) * nvir, ..]);
        gemm(1.0, &a_slab, &m_slab, 1.0, &mut acc);
    }
    acc
}

/// One `k` of `P_oo` ([`build_mp2_density`]): `−T · Mᵀ` over slabs of `a`,
/// `T[i,(a,b)] = A_ik[a,b]`, `M[j,(a,b)] = d·A_jk[a,b] − e·A_jk[b,a]` (`(2, 1)`
/// for MP2; `(1, 0)` makes `M = T` exactly), with `block(i) = A_ik`.
fn density_oo_task<'b>(
    block: impl Fn(usize) -> ndarray::ArrayView2<'b, f64>,
    nocc: usize,
    nvir: usize,
    slab_elems: usize,
    (d, e): (f64, f64),
) -> Array2<f64> {
    use ferric_core::linalg::gemm;
    use ndarray::{s, Zip};
    let nov = nocc * nvir;
    let a_slab = (slab_elems / nov).clamp(1, nvir);
    let mut acc = Array2::<f64>::zeros((nocc, nocc));
    let mut tk = Array2::<f64>::zeros((nocc, a_slab * nvir));
    let mut mk = Array2::<f64>::zeros((nocc, a_slab * nvir));
    for a0 in (0..nvir).step_by(a_slab) {
        let a1 = (a0 + a_slab).min(nvir);
        let width = (a1 - a0) * nvir;
        for i in 0..nocc {
            let a_ik = block(i);
            let direct = a_ik.slice(s![a0..a1, ..]);
            let swapped = a_ik.slice(s![.., a0..a1]);
            let shape = (a1 - a0, nvir);
            let mut t_row = tk.slice_mut(s![i, ..width]);
            let mut m_row = mk.slice_mut(s![i, ..width]);
            let mut t_row = t_row.view_mut().into_shape_with_order(shape).unwrap();
            let m_row = m_row.view_mut().into_shape_with_order(shape).unwrap();
            t_row.assign(&direct);
            Zip::from(m_row)
                .and(&direct)
                .and(swapped.t())
                .for_each(|out, &x, &xt| *out = d * x - e * xt);
        }
        let t_slab = tk.slice(s![.., ..width]);
        let m_slab = mk.slice(s![.., ..width]);
        gemm(-1.0, &t_slab, &m_slab.t(), 1.0, &mut acc);
    }
    acc
}

/// The t2 amplitudes as occupied slabs: [`Panels`]
/// of `nocc` rows, row `i` the `nvir × nov` slab `t2[(i,·), :]` of
/// [`compute_t2`]'s flat array, held in memory, on disk or recomputed from
/// `b_flat` per panel, as `residency` says.
///
/// A panel of rows `[i0, i1)` is `b_flat[:, i0·nvir..i1·nvir]ᵀ · b_flat`
/// through [`ferric_core::linalg::par_gemm_into`], divided by the
/// denominators: one panel of every row is [`compute_t2`] bit for bit (the
/// same GEMM, written in place), and narrower panels (heights from shape and
/// budget only) change only the GEMM's row count.
pub fn t2_panels<'p>(
    b_flat: &'p Array2<f64>,
    eps: &'p [f64],
    space: OrbitalSpace,
    residency: &ferric_tensors::store::Residency,
) -> Result<ferric_tensors::store::Panels<'p>, FerricError> {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = space;
    let nov = nocc * nvir;
    ferric_tensors::store::Panels::build(
        nocc,
        nvir * nov,
        "MP2 t2 occupied slabs",
        residency,
        move |i0, mut v| {
            let n = v.nrows();
            let flat = v.as_slice_mut().expect("a whole panel is contiguous");
            let mut c = ndarray::ArrayViewMut2::from_shape((n * nvir, nov), flat)
                .expect("panel is n*nvir x nov");
            ovov_rows(b_flat, i0, nvir, c.view_mut());
            divide_rows_by_mp2_denominators(
                c.as_slice_mut().expect("contiguous"),
                i0 * nvir,
                eps,
                nocc,
                nvir,
                nocc_total,
                first_occ,
            );
            Ok(())
        },
    )
}

/// [`build_mp2_density`] from occupied slabs ([`t2_panels`]) in one sweep, with
/// the same bits on every tier and at every panel height. It relies on
/// `t_ik^ab = t_ki^ba`, which every closed-shell amplitude has: `P_oo` reads
/// `A_ik` as `A_kiᵀ`, so it agrees with [`build_mp2_density`] to rounding, and
/// `P_vv` to the bit.
pub fn build_mp2_density_panels(
    t2: &mut ferric_tensors::store::Panels<'_>,
    nocc: usize,
    nvir: usize,
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    pair_density_panels(t2, nocc, nvir, PairDensity::Mp2, WorkerWidth::UNBOUNDED)
}

/// [`pair_density_slabbed`] from occupied slabs: see [`build_mp2_density_panels`].
pub(crate) fn pair_density_panels(
    t2: &mut ferric_tensors::store::Panels<'_>,
    nocc: usize,
    nvir: usize,
    kind: PairDensity,
    width: WorkerWidth,
) -> Result<(Array2<f64>, Array2<f64>), FerricError> {
    let slab_elems = MP2_DENSITY_SLAB_ELEMS;
    let mut per_i: Vec<Array2<f64>> = Vec::with_capacity(nocc);
    let mut per_k: Vec<Array2<f64>> = Vec::with_capacity(nocc);
    for_each_pair_batch(t2, nocc, nvir, |pb| {
        let n = pb.k1 - pb.k0;
        ferric_integrals::blas_threads::with_blas_threads(1, || {
            per_i.extend(density_tasks(n, width, |r| {
                kind.vv(pb.slab(pb.k0 + r), nocc, nvir, slab_elems)
            }));
            per_k.extend(density_tasks(n, width, |r| {
                let block = |i| pb.pair(pb.k0 + r, i)[1];
                density_oo_task(block, nocc, nvir, slab_elems, kind.oo_weights())
            }));
        });
        Ok(())
    })?;
    Ok((
        sum_in_order(nocc, nocc, &per_k),
        sum_in_order(nvir, nvir, &per_i),
    ))
}

/// Compute the full OO-MP2 orbital gradient `g_ai = +dE/dkappa_ai` for
/// occupied-virtual rotations, at `kappa = 0` around the orbitals `c`.
///
/// PRECONDITION: `c`, `f_mo = cᵀFc`, `t2` and `b_full` are all in the
/// SEMICANONICAL frame of `c` (active occ-occ and vir-vir blocks of `f_mo`
/// diagonal, `t2` built with those diagonal elements as denominators). Callers
/// in the solver go through [`orbital_gradient_solver_frame`], which
/// establishes this. In that frame the diagonal-denominator formula IS the
/// full-Fock Hylleraas functional, and the gradient below is exact for ANY
/// such point: canonical RHF or an arbitrary OO iterate with `F_ov != 0`.
///
/// Three pieces (sign: canonical Cayley `U = (I−κ/2)⁻¹(I+κ/2) ≈ exp(κ)`, so
/// `dC_k = C_c`, `dC_c = −C_k` for `kappa_ck`):
///
/// ```text
///   g_ck = 4 F_ck                                          (HF, "Term0")
///        + 2 Σ_ijab T̃_ij^ab d(ia|jb)/dkappa_ck              (integral response,
///              T̃ = 2t − t^swap; Term1..Term4 below)          fixed denominators)
///        + Σ_pq W_pq dF_pq/dkappa_ck                        (Fock response,
///                                                             fock_response_gradient)
/// ```
///
/// with `d(ia|jb)/dkappa_ck = δ_ik (ca|jb) + δ_jk (ia|cb) − δ_ac (ik|jb) − δ_bc (ia|jk)`
/// and `W` the unrelaxed MP2 density.
///
/// # History (defect F2, 2026-09-24)
///
/// The previous version replaced the Fock response by a DIAGONAL
/// orbital-energy response `Σ_p W_pp d(eps_p)/dkappa_ck`, with
/// `d(eps_p)/dkappa_ck = 4(pp|ck) − 2(pc|pk)` built from RI integrals. That
/// formula is exact only at the canonical RHF point, and only up to the RI
/// error of the J/K build. Measured against 4-point FD of its own
/// functional (`scripts/oo_mp2_stationarity_proto.py grad`, reference
/// `C_RHF·U(kappa)` with random antisymmetric kappa):
///
/// | system     | κ=0     | ‖κ‖=0.05 | ‖κ‖=0.2 |
/// |------------|---------|----------|---------|
/// | H2/cc-pVDZ | 4.5e-6  | 4.9e-4   | 2.0e-3  |
/// | H2O/STO-3G | 1.2e-6  | 4.6e-3   | 1.9e-2  |
/// | NH3/6-31G  | 3.8e-5  | 1.7e-3   | 7.2e-3  |
///
/// The κ-proportional part is exactly the missing `2(F·W − W·F)_ck` rotation
/// term. The κ=0 offset is the RI-vs-exact J/K mismatch. This formula: 1e-11
/// to 4e-11 at every κ. Since the solver re-references every
/// macro-iteration, "κ≠0" is its normal operating point. The solver
/// therefore stopped 2.2e-4 Ha/rad (FD) from the stationary point of its own
/// functional on H2/cc-pVDZ while reporting |g| = 2e-8.
// Orbital-space sizes plus the integral context and budget are all
// irreducibly distinct inputs.
#[allow(clippy::too_many_arguments)]
fn compute_orbital_gradient(
    c: &Array2<f64>,
    f_mo: &Array2<f64>,
    t2: &mut ferric_tensors::store::Panels<'_>,
    b: &crate::orbital_gradient_gemm::GradientB,
    orb: &OrbitalSpace,
    jk: &OoJk<'_>,
    previous_response: Option<&DensityJk>,
    budget_bytes: usize,
    acc: &mut PhaseAccumulator,
) -> Result<(Array2<f64>, DensityJk), FerricError> {
    let OrbitalSpace {
        nocc,
        nvir,
        nocc_total,
        first_occ,
    } = *orb;
    // `budget_bytes` is the caller's ALREADY-RESOLVED budget (oo_ri_mp2
    // resolves resolve_budget_bytes(config.memory_budget_bytes) once per call
    // and threads it here).
    let naux = b.naux;
    let nmo = nocc_total + nvir;
    // Fail-fast guard on the dense intermediates the integral response and
    // the Fock response allocate unconditionally (the t2 slabs are placed
    // by the caller; `b_full` is gone, its blocks `b` are charged here).
    check_gradient_intermediates_alloc(
        "OO-RI-MP2 gradient intermediates",
        nocc,
        nvir,
        naux,
        nmo,
        budget_bytes,
    )?;
    // DEBIT the shared pool for the same dense intermediates the guard above
    // projects, held for this function's body -- which is exactly how long
    // they are resident.
    //
    // This is the plane whose charge MATTERS most for composition: the caller
    // is still holding the t2 when this runs, and its own guard compared it
    // against the whole ceiling. Now the two sum in one ledger.
    //
    // HARD: the buffers are allocated unconditionally and the pre-flight
    // immediately above already errors on the same bytes.
    let _grad_charge = crate::rimp2::charge_mo_side(
        "OO-RI-MP2 gradient intermediates (b_ov/b_vv/b_oo + ooov + Γ + Fock-response W/J/K)",
        gradient_intermediate_elems(nocc, nvir, naux, nmo).saturating_mul(8),
    )?;
    let tok = acc.begin("gradient: MP2 integral response");
    let mut g = hf_and_integral_response_gradient_timed(
        f_mo, t2, b, nocc, nvir, first_occ, nocc_total, acc,
    )?;
    acc.stop(tok);
    let tok = acc.begin("gradient: Fock response (density + J/K)");
    let (g_fock, response_jk) =
        fock_response_gradient(c, f_mo, t2, orb, jk, previous_response, acc)?;
    g += &g_fock;
    acc.stop(tok);
    Ok((g, response_jk))
}

/// HF + fixed-denominator integral-response part of [`compute_orbital_gradient`]
/// (everything except the Fock response):
///
/// ```text
///   g[c,k] = 4 F_ck + 2·(G_V[c,k] + G_O[c,k])
///   G_V[c,k] = Σ_{P,x} B^P_{cx} Γ_k[P,x],   Γ_k = Σ_j B_j M_kjᵀ,
///              M_kj = 2A_kj − A_kjᵀ + 2A_jkᵀ − A_jk
///   G_O[c,k] = −Σ_{i,j,y} N_ij[c,y] (ik|jy),  N_ij = 2A_ij − A_ji + 2A_jiᵀ − A_ijᵀ
/// ```
///
/// with `A_ij[x,y] = t_ij^xy` the `(i, j)` block of `t2` and `B_j` the
/// `(naux, nvir)` slice `B^P_{jy}`. These are the four delta terms of
/// `d(ia|jb)/dkappa_ck` in [`compute_orbital_gradient`] contracted with
/// `2t − t^swap`, regrouped over the RI factors so no `(nvir², nocc·nvir)` VVOV
/// block is formed (see `orbital_gradient_gemm`). The scalar definition is the
/// `orbital_gradient_scalar_reference` test oracle.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn hf_and_integral_response_gradient(
    f_mo: &Array2<f64>,
    t2: &[f64],
    b_full: &Array3<f64>,
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
) -> Array2<f64> {
    hf_and_integral_response_gradient_timed(
        f_mo,
        &mut ferric_tensors::store::Panels::stored(
            ferric_tensors::store::PanelStore::from_vec(
                nocc,
                nvir * nocc * nvir,
                nocc,
                "test t2",
                t2.to_vec(),
            )
            .expect("t2 is nocc x nvir*nov"),
        ),
        &crate::orbital_gradient_gemm::GradientB::extract(
            b_full, nocc, nvir, first_occ, nocc_total,
        ),
        nocc,
        nvir,
        first_occ,
        nocc_total,
        &mut PhaseAccumulator::new(),
    )
    .expect("t2 shape")
}

/// `hf_and_integral_response_gradient` with its sub-phases recorded in `acc`
/// as nested rows (inert unless `FERRIC_TIMING` is set).
#[allow(clippy::too_many_arguments)]
fn hf_and_integral_response_gradient_timed(
    f_mo: &Array2<f64>,
    t2: &mut ferric_tensors::store::Panels<'_>,
    b: &crate::orbital_gradient_gemm::GradientB,
    nocc: usize,
    nvir: usize,
    first_occ: usize,
    nocc_total: usize,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    use crate::orbital_gradient_gemm::VV_CONTRACT_AUX_SLAB;
    let resp = integral_response_kernel(t2, b, VV_CONTRACT_AUX_SLAB, acc)?;
    // g_ck = 4 F_ck + 2·resp_ck. Sign follows the CANONICAL Cayley convention
    // (shared `orbital_rotation::cayley_rotation`, U = (I−κ/2)⁻¹(I+κ/2) ≈
    // exp(κ), g = +∂E/∂κ), where κ_{ai}>0 mixes virtual into occupied via
    // C_new ≈ C(I+κ). The HF term is the closed-shell analogue of
    // u_oo_rimp2's `+2·F_ai` (factor 4 vs 2 is the RHF density doubling).
    let mut g = Array2::<f64>::zeros((nvir, nocc));
    for a in 0..nvir {
        for i in 0..nocc {
            g[(a, i)] = 4.0 * f_mo[(nocc_total + a, first_occ + i)];
        }
    }
    g.scaled_add(2.0, &resp);
    Ok(g)
}

/// `G_V + G_O` of [`hf_and_integral_response_gradient`], shape `(nvir, nocc)`,
/// from the t2 slabs ([`t2_panels`]) and the B blocks. `aux_slab` is the `P` slab
/// of the `(ca|jb)` contraction, an argument so a test can force several.
fn integral_response_kernel(
    t2: &mut ferric_tensors::store::Panels<'_>,
    b: &crate::orbital_gradient_gemm::GradientB,
    aux_slab: usize,
    acc: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    use crate::orbital_gradient_gemm::{
        charge_pair_scratch, contract_vv_gamma, ordered_task_parts, pair_gamma_rows_from,
        pair_ooov_term, par_gemm_tn,
    };
    use ndarray::s;
    let (nocc, nvir, naux) = (b.nocc, b.nvir, b.naux);
    let nov = nocc * nvir;
    if t2.rows() != nocc || t2.cols() != nvir * nov {
        return Err(FerricError::General(format!(
            "OO-MP2 gradient: t2 slabs are {} x {}, not nocc ({nocc}) x nvir*nov ({})",
            t2.rows(),
            t2.cols(),
            nvir * nov
        )));
    }
    let _scratch = charge_pair_scratch("OO-RI-MP2 gradient pair scratch", nvir);

    // (ik|jb) = ooov[(i,k),(j,b)]
    let tok = acc.begin("  ooov GEMM");
    let ooov = par_gemm_tn(&b.boo, &b.bov);
    acc.stop_nested(tok);

    // Per batch of occupied rows (one t2 panel): the Γ rows of the batch and
    // the (ik|jb) task parts of its `i`. Each row and each part is the task
    // of the whole-t2 code, and the parts are added in `i` order, so the
    // panel height and the tier change no bit.
    let tok = acc.begin("  Γ pair GEMMs and (ik|jb) terms");
    let mut gamma = Array2::<f64>::zeros((nocc, naux * nvir));
    let _oo_charge = crate::rimp2::charge_mo_side_soft(
        "OO-RI-MP2 gradient oo partials",
        nocc.saturating_mul(nvir)
            .saturating_mul(nocc)
            .saturating_mul(8),
    );
    let mut oo_parts: Vec<Array2<f64>> = Vec::with_capacity(nocc);
    for_each_pair_batch(t2, nocc, nvir, |pb| {
        let pair = |k: usize, j: usize| pb.pair(k, j);
        pair_gamma_rows_from(
            pb.k0,
            &pair,
            2.0,
            1.0,
            1.0,
            b,
            gamma.slice_mut(s![pb.k0..pb.k1, ..]),
        );
        oo_parts.extend(ordered_task_parts(pb.k0..pb.k1, (nvir, nocc), |i, acc| {
            pair_ooov_term(
                &pair,
                2.0,
                1.0,
                -1.0,
                &ooov,
                i,
                nocc,
                nvir,
                &mut acc.view_mut(),
            );
        }));
        Ok(())
    })?;
    acc.stop_nested(tok);

    let tok = acc.begin("  (ca|jb) contraction");
    let mut g = contract_vv_gamma(
        "OO-RI-MP2 gradient partials",
        &b.bvv,
        &gamma,
        naux,
        nvir,
        aux_slab,
    );
    g += &sum_in_order(nvir, nocc, &oo_parts);
    acc.stop_nested(tok);
    Ok(g)
}

/// [`oo_ri_mp2`] on the system `aux` was prepared on (see [`PreparedAux`]):
/// `rhf` is checked against that system first
/// ([`PreparedAux::check_reference`]).
/// The reference must be a closed-shell restricted (RHF / RKS) result
/// ([`PreparedAux::check_restricted_reference`]).
pub fn oo_ri_mp2_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    config: &OoRiMp2Config,
    ext: Option<&ExternalPotential>,
) -> Result<OoRiMp2Result, FerricError> {
    let sys = aux.system();
    aux.check_restricted_reference(rhf)?;
    oo_ri_mp2(
        sys.mol(),
        sys.basis(),
        aux.basis(),
        sys.op(),
        sys.bounds(),
        rhf,
        config,
        ext,
    )
}

/// Run OO-RI-MP2.
///
/// Starting from converged RHF orbitals, iteratively optimize MO coefficients
/// to minimize E_HF + E_MP2 jointly (the textbook full-Fock OMP2 functional,
/// see the module doc).
///
/// The returned `mos` are in the SEMICANONICAL frame (active occ-occ and
/// vir-vir Fock blocks diagonal) and `orbital_energies` are their diagonal
/// Fock elements, i.e. the MP2 denominators actually used. This is what
/// `oo_rimp2_gradient::oo_ri_mp2_gradient` expects.
#[allow(clippy::too_many_arguments)]
pub fn oo_ri_mp2(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    rhf: &ScfResult,
    config: &OoRiMp2Config,
    ext: Option<&ExternalPotential>,
) -> Result<OoRiMp2Result, FerricError> {
    ferric_scf::x2c::refuse_relativistic(
        rhf.relativistic,
        "orbital-optimized MP2 (it rebuilds the nonrelativistic core Hamiltonian)",
    )?;
    ferric_scf::occupations::check_perturbative_reference(mol, rhf, config.frozen_core, "OO-MP2")?;
    ferric_scf::incore_jk::lend_store(bounds);
    let nbas = obs.nbasis();
    let nelec = mol.nelec() as usize;
    let nocc_total = nelec / 2;
    let nocc = active_occ(nocc_total, config.frozen_core)?;
    let first_occ = config.frozen_core;
    // The SCF's retained MOs only: a lindep-filtered reference pads trailing
    // zero columns, and carrying them made the Löwdin step (CᵀSC) singular
    // at the first DIIS extrapolation. The optimisation runs in the
    // `nmo`-column space and the result is padded back to `nbas` columns.
    let nmo = ferric_core::orbitals::retained_mo_count(rhf.mos_r())?;
    let nvir = ferric_core::orbitals::active_vir(rhf.mos_r(), nocc_total)?;
    let orb = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);

    // Resolved once per call (not per iteration): the AO-tensor budget above
    // and the t2/eri_ov_mat guard below both gate off the same configured
    // ceiling, so re-resolving per iteration would only add repeated
    // env/auto-detect work for an answer that cannot change mid-run.
    let budget_bytes = ferric_core::memory::resolve_budget_bytes(config.memory_budget_bytes);

    // One-electron integrals (fixed). `ext = None` is byte-for-byte identical
    // to the pre-fix `oneelectron::hcore(obs)` call (see
    // `hcore_with_external`'s doc comment) — this was a bug, not a design
    // choice: OO-MP2 rebuilt the bare hcore here and at `energy_at_kappa`,
    // silently dropping any external potential the caller's `RhfConfig` set,
    // even though `rhf` (the starting-orbital SCF result passed in) was
    // itself solved WITH the potential. Every downstream `compute_hf_energy`
    // call in this function reuses this one `h`.
    //
    // ECP: `hcore_ecp_with_external` adds V_ECP (zero work, byte-identical
    // result for an all-electron basis). With plain `hcore_with_external` an
    // ECP molecule got V_nuc built from the ECP-REDUCED charges (and V_nn
    // from the same charges) but no V_ECP, i.e. a different Hamiltonian from
    // the one `rhf` was solved with: HI/def2-SVP started 50.46 Ha
    // (= tr(D V_ECP)) below its own RHF energy at zero rotation.
    let h = oneelectron::hcore_ecp_with_external(obs, mol, obs.basis_set(), ext)?;
    // Classical constant: plain nuclear repulsion in vacuum, or (with `ext`)
    // PLUS the charge-nuclear/field-nuclear terms — see `compute_hf_energy`'s
    // doc comment for why this must be threaded explicitly rather than
    // recomputed from `mol` alone (a second, independent bug from the hcore
    // one: an uncompensated one-electron attraction with no offsetting
    // classical repulsion let the unconstrained Cayley rotation collapse to a
    // spuriously low, unphysical stationary point).
    let vnn = mol.nuclear_repulsion()
        + ext
            .map(|e| e.charge_nuclear_energy(mol) + e.field_nuclear_energy(mol))
            .unwrap_or(0.0);
    // AO overlap, for re-orthonormalising DIIS-extrapolated orbitals.
    let s_ao = oneelectron::overlap(obs);

    // AO-side invariants: built once, reused every iteration + backtrack.
    // The source lives through the run, so it takes what the gradient's
    // tensors leave of the config budget (M1 resolver).
    let ao = OoRiMp2AoTensors::build_with_budget(
        obs,
        dfbs,
        op,
        oo_source_budget((dfbs.nbasis(), nbas), &orb, budget_bytes),
    )?;

    // EnginePool is geometry/basis-only (density-independent) — build ONCE
    // here and reuse across every J/K build in the outer iteration and
    // backtracking loops below (this is the OO-MP2 orbital rotation loop:
    // (mol, obs, bounds) never change across iterations, only the orbital
    // coefficients C do), instead of build_jk constructing a fresh pool per
    // call. Reduction order is unchanged, so results stay bit-identical across
    // thread counts.
    let pool = EnginePool::new(
        bounds.op,
        obs,
        ferric_integrals::engine_pool::eri_precision(),
    )?;
    let ctx = ferric_core::parallel::ParallelContext::default();
    // The J/K builders keep what the pool has free: the gradient's least stays
    // reserved while they choose their tiers.
    let naux = dfbs.nbasis();
    let kernel = gradient_intermediate_elems(orb.nocc, orb.nvir, naux, nmo).saturating_mul(8);
    let [b_least, t2_least] = gradient_stage_least_bytes(naux, nmo, &orb)?;
    let label = "OO-RI-MP2 gradient intermediates";
    let kernel_room = crate::rimp2::charge_mo_side(label, kernel)?;
    // The rest of the larger stage, or as much of it as is free.
    let rest = b_least.max(t2_least).saturating_sub(kernel);
    let free = ferric_core::memory::pool::global_available_bytes().unwrap_or(rest);
    let label = "OO-RI-MP2 gradient, the rest of its larger stage";
    let rest_room = crate::rimp2::charge_mo_side_soft(label, rest.min(free));
    let jk = OoJk::for_reference(
        &ctx,
        mol,
        obs,
        bounds,
        rhf,
        &pool,
        ferric_scf::reduce::resolve_band_bytes(budget_bytes),
        config.difference_jk,
    )?;
    drop((kernel_room, rest_room));

    // Start from converged RHF orbitals. `c` is the solver's own frame; it is
    // kept continuous across iterations (DIIS mixes successive `c`s), while
    // every energy and gradient is evaluated in the semicanonical frame of `c`
    // (see `evaluate_point` / `orbital_gradient_solver_frame`).
    let mut c = rhf.mos_r().slice(ndarray::s![.., ..nmo]).to_owned();
    // Phase table (FERRIC_TIMING); inert otherwise.
    let mut acc = PhaseAccumulator::new().report_on_drop("OO-RI-MP2");
    let mut point = acc.time("evaluate point (HF energy + RI-MP2)", || {
        evaluate_point(&jk, None, &c, &h, vnn, &ao, &orb)
    })?;
    let mut grads = GradientState::default();
    let mut grad_norm = f64::MAX;
    let max_kappa = 0.3; // cap individual rotation angles (radians)

    let jk_route = jk.fitted_route().cloned();
    let finish = |point: OoPoint,
                  response_jk: Option<DensityJk>,
                  converged: bool,
                  iterations: usize,
                  grad_norm: f64| OoRiMp2Result {
        total_energy: point.total(),
        hf_energy: point.e_hf,
        mp2_corr: point.e_mp2,
        converged,
        iterations,
        grad_norm,
        mos: ferric_core::orbitals::pad_mo_columns(point.c_sc, nbas),
        orbital_energies: ferric_core::orbitals::pad_orbital_energies(point.eps_sc, nbas),
        jk_route: jk_route.clone(),
        hf_jk: point.hf_jk,
        response_jk,
    };

    // DIIS for orbital rotation extrapolation.
    //
    // We apply DIIS to the MO coefficient matrix C itself (the state variable),
    // using the orbital gradient mapped into the AO basis as the error vector.
    // This mirrors how SCF DIIS works: the Fock matrix is replaced by C, and
    // the commutator error is replaced by the orbital gradient.  The gradient
    // is mapped to a (nbas, nbas) matrix G_AO = C * g_full * C^T where g_full
    // is the antisymmetric gradient in the MO basis (g_full[a,i] = g[a,i],
    // g_full[i,a] = -g[a,i]).  This ensures the DIIS error has the same shape
    // as the trial vector (C). The extrapolated C is a linear combination and
    // is Löwdin re-orthonormalised before use (see `lowdin_orthonormalize`).
    let mut diis = if config.use_diis {
        Some(Diis::new(config.diis_size))
    } else {
        None
    };

    for iter in 1..=config.max_iter {
        // `b_full` and the t2 slabs are placed against the budget inside the
        // gradient helper (`gradient_b_blocks`, `orbital_gradient_solver_frame`):
        // whole in memory when they fit, else on disk or recomputed in panels,
        // and released with the iteration. `check_gradient_intermediates_alloc`
        // (inside `compute_orbital_gradient`) covers the other intermediates.

        // Orbital gradient in the solver's frame (b_full, t2 and the full 2e +
        // Fock response are built and dropped inside).
        let g = grads.at(&point, &ao, &jk, &orb, budget_bytes, iter == 1, &mut acc)?;

        // Check gradient norm
        grad_norm = g.iter().map(|x| x * x).sum::<f64>().sqrt();

        // Live per-iteration progress (see RhfConfig.verbose's doc for the
        // full rationale). STDOUT, opt-in via `config.verbose`.
        if config.verbose {
            println!(
                "OO-RI-MP2 iter {:3}: E_HF={:.10} E_MP2={:.10} E_tot={:.10} |g|={:.2e}",
                iter,
                point.e_hf,
                point.e_mp2,
                point.total(),
                grad_norm
            );
        }

        if grad_norm < config.grad_conv {
            return Ok(finish(point, grads.last_response, true, iter, grad_norm));
        }

        // Level-shifted approximate Newton step:
        //   kappa_{ai} = -g_{ai} / (eps_a - eps_i + mu)
        // The diagonal Hessian is the orbital energy gap (in the solver's
        // frame, where `g` lives); the level shift mu regularizes small gaps
        // (Bozkaya & Sherrill, JCP 135, 104103, 2011).
        let eps_step = orbital_energies(&c, &point.f_ao);
        let mut kappa_ov = Array2::zeros((nvir, nocc));
        for a in 0..nvir {
            for i in 0..nocc {
                let gap = eps_step[nocc_total + a] - eps_step[first_occ + i];
                kappa_ov[(a, i)] = -g[(a, i)] / (gap + config.level_shift);
            }
        }

        // Cap the step by scaling uniformly if any element exceeds max_kappa.
        let kappa_max_abs = kappa_ov.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        if kappa_max_abs > max_kappa {
            let scale = max_kappa / kappa_max_abs;
            kappa_ov *= scale;
        }

        // Build full antisymmetric kappa matrix (nmo x nmo) from ov block
        let kappa = embed_ov_antisymmetric(&kappa_ov, &orb, nmo);

        // Cayley rotation
        let u = cayley_rotation(&kappa)?;
        let mut c_new = c.dot(&u);

        // DIIS extrapolation on the MO coefficients.
        // Error vector: map the orbital gradient to the AO basis as an
        // antisymmetric matrix in MO space, then project to AO:
        //   err_AO = C * g_antisym * C^T
        if let Some(ref mut diis_obj) = diis {
            let g_antisym = embed_ov_antisymmetric(&g, &orb, nmo);
            let err_ao = c_new.dot(&g_antisym).dot(&c_new.t());
            c_new = diis_obj.step(&c_new, &err_ao);
            // A linear combination of orbital sets is not orthonormal.
            c_new = lowdin_orthonormalize(&c_new, &s_ao)?;
        }

        // Evaluate energy at the new (possibly DIIS-extrapolated) orbitals
        let trial = acc.time("evaluate point (HF energy + RI-MP2)", || {
            evaluate_point(&jk, Some(&point.hf_jk), &c_new, &h, vnn, &ao, &orb)
        })?;
        let total_new = trial.total();
        let de = (total_new - point.total()).abs();

        // Backtracking if energy increased by more than a small tolerance.
        // DIIS can produce small uphill steps; we tolerate those.
        if total_new > point.total() + 1e-4 {
            // Fall back to a damped Newton step without DIIS extrapolation.
            let mut bt_kappa_ov = kappa_ov.clone();
            let mut bt_c = c.dot(&u);
            // The rejected trial seeds the backtrack; each step frees the
            // previous point BEFORE evaluating the next, so at most `point`
            // plus one backtrack amplitude set are resident.
            let mut bt_point = Some(trial);

            for _bt in 0..10 {
                bt_kappa_ov *= 0.5;
                let k = embed_ov_antisymmetric(&bt_kappa_ov, &orb, nmo);
                let u2 = cayley_rotation(&k)?;
                bt_c = c.dot(&u2);
                drop(bt_point.take());
                let p = acc.time("evaluate point (HF energy + RI-MP2)", || {
                    evaluate_point(&jk, Some(&point.hf_jk), &bt_c, &h, vnn, &ao, &orb)
                })?;
                let accepted = p.total() <= point.total() + 1e-12;
                bt_point = Some(p);
                if accepted {
                    break;
                }
            }

            // The backtracking loop commits bt_* to its last trial step on every
            // path (break or exhaustion), so bt_c is always the step to take.
            c = bt_c;
            point = bt_point.expect("the backtracking loop evaluates at least one point");

            // Reset DIIS after backtracking since the extrapolated
            // subspace produced an uphill step.
            if let Some(ref mut diis_obj) = diis {
                diis_obj.reset();
            }
        } else {
            // Accept the (possibly DIIS-extrapolated) step
            c = c_new;
            point = trial;
        }

        if de < config.energy_conv && iter > 1 {
            // Energy converged; recompute gradient to check convergence.
            let g2 = grads.at(&point, &ao, &jk, &orb, budget_bytes, false, &mut acc)?;
            grad_norm = g2.iter().map(|x| x * x).sum::<f64>().sqrt();

            if grad_norm < config.grad_conv * 10.0 {
                return Ok(finish(point, grads.last_response, true, iter, grad_norm));
            }
            grads.at_point = Some(g2);
        }
    }

    // `grads.last_response` belongs to the point before the last step; the
    // nuclear gradient would not match it, so it is not handed on.
    Ok(finish(point, None, false, config.max_iter, grad_norm))
}

/// Compute RI-MP2 energy for orbitals rotated by kappa (for finite-difference testing).
///
/// Takes initial MO coefficients, applies a Cayley rotation with the given kappa,
/// rebuilds Fock / density, and returns E_HF + E_MP2 — the same textbook OMP2
/// functional (semicanonical-frame MP2) `oo_ri_mp2` optimises. Vacuum only (no
/// external potential; V_ECP is included when the basis carries ECPs, as in
/// `oo_ri_mp2`).
// System context (mol, two bases, operator, bounds) plus the rotation inputs
// (c_init, kappa) and orbital partition — all distinct, nothing left to bundle.
#[allow(clippy::too_many_arguments)]
pub fn energy_at_kappa(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    c_init: &Array2<f64>,
    kappa: &Array2<f64>,
    orb: &OrbitalSpace,
) -> Result<f64, FerricError> {
    let h = oneelectron::hcore_ecp(obs, mol, obs.basis_set());
    let vnn = mol.nuclear_repulsion();
    let ao = OoRiMp2AoTensors::build(obs, dfbs, op)?;
    let u = cayley_rotation(kappa)?;
    let c_rot = c_init.dot(&u);
    let pool = EnginePool::new(
        bounds.op,
        obs,
        ferric_integrals::engine_pool::eri_precision(),
    )?;
    let ctx = ferric_core::parallel::ParallelContext::default();
    let band =
        ferric_scf::reduce::resolve_band_bytes(ferric_core::memory::resolve_budget_bytes(None));
    let jk = OoJk::exact(&ctx, obs, bounds, &pool, band, false);
    let point = evaluate_point(&jk, None, &c_rot, &h, vnn, &ao, orb)?;
    Ok(point.total())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;

    fn setup_h2() -> (
        Molecule,
        PreparedBasis,
        PreparedBasis,
        Operator,
        SchwarzBounds,
        ScfResult,
    ) {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        assert!(rhf.converged);
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        (mol, obs, dfbs, op, bounds, rhf)
    }

    /// The scalar definition of the MP2 density blocks, element by element,
    /// with the absolute sum `S = Σ |t|·(2|t'| + |t''|)` of each element's
    /// terms. Independent of the GEMM construction in `build_mp2_density`.
    #[allow(clippy::type_complexity)]
    fn mp2_density_scalar_reference(
        t2: &[f64],
        nocc: usize,
        nvir: usize,
    ) -> ((Array2<f64>, Array2<f64>), (Array2<f64>, Array2<f64>)) {
        let nov = nocc * nvir;
        let at = |i: usize, a: usize, j: usize, b: usize| t2[(i * nvir + a) * nov + j * nvir + b];
        let mut p_oo = Array2::<f64>::zeros((nocc, nocc));
        let mut s_oo = Array2::<f64>::zeros((nocc, nocc));
        for i in 0..nocc {
            for j in 0..nocc {
                for k in 0..nocc {
                    for a in 0..nvir {
                        for b in 0..nvir {
                            let (x, y, z) = (at(i, a, k, b), at(j, a, k, b), at(j, b, k, a));
                            p_oo[(i, j)] -= x * (2.0 * y - z);
                            s_oo[(i, j)] += x.abs() * (2.0 * y.abs() + z.abs());
                        }
                    }
                }
            }
        }
        let mut p_vv = Array2::<f64>::zeros((nvir, nvir));
        let mut s_vv = Array2::<f64>::zeros((nvir, nvir));
        for a in 0..nvir {
            for b in 0..nvir {
                for i in 0..nocc {
                    for j in 0..nocc {
                        for c in 0..nvir {
                            let (x, y, z) = (at(i, a, j, c), at(i, b, j, c), at(i, c, j, b));
                            p_vv[(a, b)] += x * (2.0 * y - z);
                            s_vv[(a, b)] += x.abs() * (2.0 * y.abs() + z.abs());
                        }
                    }
                }
            }
        }
        ((p_oo, p_vv), (s_oo, s_vv))
    }

    /// The check before the SCF asks for what the placements ask for: at
    /// the floor of a stage it is admitted, one number below it is not.
    /// FAILS if the check counts the panel a disk store reads ahead, which a
    /// recomputing run does not hold: it then refuses budgets that run.
    #[test]
    fn the_early_check_is_the_floor_of_the_placements() {
        let _g = crate::rimp2::store_tests::POLICY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (naux, nmo, nocc) in [(84, 24, 5), (146, 58, 5), (60, 10, 2)] {
            let orb = OrbitalSpace::new(nocc, nmo - nocc, nocc, 0);
            let [b, t2] = gradient_floor_bytes(naux, nmo, &orb).unwrap();
            let b_full =
                |budget| b_full_residency(naux, nmo, b_block_stage_bytes(naux, &orb), budget);
            let slabs = |budget| {
                let resident = t2_stage_bytes(naux, &orb);
                crate::mo_factors::rows_placement("t2", t2_slab_shape(&orb), resident, budget)
            };
            assert!(b_full(b).is_ok() && b_full(b - 8).is_err(), "{nmo}");
            assert!(slabs(t2).is_ok() && slabs(t2 - 8).is_err(), "{nmo}");
        }
    }

    /// `b_full` that does not fit goes to disk, in panels as wide as the three
    /// live ones allow. Sized for two, the disk tier (charged three) never
    /// fitted and every such run recomputed its panels.
    #[test]
    fn b_full_panels_are_sized_for_the_disk_tier() {
        let _g = crate::rimp2::store_tests::POLICY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (naux, nmo) = (100, 80);
        let row = naux * nmo * 8;
        let r = b_full_residency(naux, nmo, 0, 55 * row).unwrap();
        assert_eq!(r.tier, ferric_tensors::store::Tier::Disk);
        assert_eq!(r.panel_rows, 16);
    }

    /// Three panels of 24 rows are not the least `b_full` runs in: below them it
    /// takes panels of 8, 16 rows, in blocks of 8. A height is the same on disk
    /// and recomputed, and so are the bits. FAILS if a block of 24 is the least
    /// panel, or if a tier dresses a low panel on another grid.
    #[test]
    fn b_full_panels_below_one_block_run_in_imat_blocks() {
        use ferric_tensors::store::Tier;
        let _g = crate::rimp2::store_tests::POLICY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_, obs, dfbs, op, ..) = setup_h2();
        let (nao, naux, nmo) = (obs.nbasis(), dfbs.nbasis(), 100usize);
        let row = naux * nmo * 8;
        for (rows, height) in [(24, 8), (47, 8), (48, 16), (71, 16), (72, 24), (99, 24)] {
            let r = b_full_residency(naux, nmo, 0, rows * row).unwrap();
            assert_eq!(r.panel_rows, height, "{rows} rows");
        }
        assert_eq!(b_full_least_bytes(naux, nmo).unwrap(), 24 * row);
        // More orbitals than functions: only the shape matters here.
        let c = Array2::from_shape_fn((nao, nmo), |(m, p)| ((m * 7 + p * 3) as f64).sin());
        let ao = OoRiMp2AoTensors::build(&obs, &dfbs, op).unwrap();
        let whole = compute_b_full_mo_with(&ao, &c).unwrap();
        for height in [8, 16, 24] {
            let of = |tier| {
                let r = Residency {
                    tier,
                    panel_rows: height,
                };
                let mut out = Vec::new();
                ao.b_full_panels(&c, &r)
                    .unwrap()
                    .for_each_panel(|_, b| {
                        out.extend(b.iter().copied());
                        Ok::<(), FerricError>(())
                    })
                    .unwrap();
                out
            };
            let (disk, again) = (of(Tier::Disk), of(Tier::Recompute));
            assert_eq!(disk.len(), whole.len());
            let same = |(x, y): (&f64, &f64)| x.to_bits() == y.to_bits();
            assert!(disk.iter().zip(&again).all(same), "{height} rows");
        }
    }

    /// The run's AO source leaves room for the narrowest panels of either
    /// stage of the gradient at every budget those run at, and with room for
    /// everything it is whole.
    #[test]
    fn the_oo_source_fits_beside_both_gradient_stages() {
        let (naux, nao, nmo) = (1621usize, 536usize, 517usize);
        let orb = OrbitalSpace::new(49, 468, 49, 0);
        let ao = naux * nao * nao * 8;
        let stages = [
            (b_block_stage_bytes(naux, &orb), 3 * 8 * naux * nmo * 8),
            // one t2 panel in use, one being read
            (t2_stage_bytes(naux, &orb), 2 * 468 * 49 * 468 * 8),
        ];
        assert!(oo_source_budget((naux, nao), &orb, 1 << 40) >= ao);
        let least = stages.iter().map(|(r, f)| r + f).max().unwrap();
        for budget in (0..40).map(|k| least + k * 200_000_000) {
            let source = oo_source_budget((naux, nao), &orb, budget).min(ao);
            for (resident, floor) in stages {
                assert!(resident + source + floor <= budget, "{budget}: {source}");
            }
        }
    }

    /// `build_mp2_density` (GEMMs over amplitude blocks) against the scalar
    /// definition, on amplitudes with no `(ia) <-> (jb)` symmetry so a
    /// transposed or mislabelled block changes the result at order one.
    ///
    /// Bar, per element: both routes evaluate the same `N` products
    /// `x·(2y − z)` and differ only in the order of the additions and in
    /// fused multiply-adds. Each evaluation is within `(N + 2)·u·S` of the
    /// exact sum (`u` the unit roundoff, `S` the absolute sum of the terms),
    /// so the two differ by at most `2·(N + 2)·u·S`. The assert uses
    /// `f64::EPSILON = 2u`, a factor two of slack. `N = nocc·nvir²` for
    /// `P_oo` and `nocc²·nvir` for `P_vv`.
    ///
    /// Run at the production slab cap (one slab here) and at a 40-element
    /// cap, which forces one `j` per `P_vv` slab and several `a` slabs per
    /// `P_oo` task. Pools of 1, 2 and 5 threads must give the same bits.
    ///
    /// FAILS if a block is transposed, a slab is dropped or overwritten, or
    /// the per-task results are reduced in a thread-dependent order.
    #[test]
    fn mp2_density_gemm_matches_the_scalar_definition() {
        let (nocc, nvir) = (3usize, 7usize);
        let nov = nocc * nvir;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let t2: Vec<f64> = (0..nov * nov)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
            })
            .collect();
        let ((p_oo_ref, p_vv_ref), (s_oo, s_vv)) = mp2_density_scalar_reference(&t2, nocc, nvir);
        // The bar must sit far below the values it guards: elements are of
        // order `scale`, and every bar is asserted below 1e-10.
        let scale = p_vv_ref.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(scale > 0.1, "reference P_vv is degenerate: max {scale:e}");

        let n_oo = (nocc * nvir * nvir + 2) as f64;
        let n_vv = (nocc * nocc * nvir + 2) as f64;
        let check =
            |label: &str, got: &Array2<f64>, want: &Array2<f64>, s: &Array2<f64>, n: f64| {
                for ((idx, g), (w, s)) in got.indexed_iter().zip(want.iter().zip(s.iter())) {
                    let bar = n * f64::EPSILON * s;
                    assert!(bar < 1e-10, "{label}{idx:?}: bar {bar:e} is not tight");
                    assert!(
                        (g - w).abs() <= bar,
                        "{label}{idx:?}: {g:e} vs scalar {w:e}, |diff| {:e} > bar {bar:e}",
                        (g - w).abs()
                    );
                }
            };
        for slab_elems in [MP2_DENSITY_SLAB_ELEMS, 40] {
            let (p_oo, p_vv) = build_mp2_density_slabbed(&t2, nocc, nvir, slab_elems);
            check("P_oo", &p_oo, &p_oo_ref, &s_oo, n_oo);
            check("P_vv", &p_vv, &p_vv_ref, &s_vv, n_vv);
            for threads in [1usize, 2, 5] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (q_oo, q_vv) =
                    pool.install(|| build_mp2_density_slabbed(&t2, nocc, nvir, slab_elems));
                assert_eq!(q_oo, p_oo, "P_oo bits differ on {threads} threads");
                assert_eq!(q_vv, p_vv, "P_vv bits differ on {threads} threads");
            }
        }
        // The public entry point is the production cap.
        let (p_oo, p_vv) = build_mp2_density(&t2, nocc, nvir);
        let (q_oo, q_vv) = build_mp2_density_slabbed(&t2, nocc, nvir, MP2_DENSITY_SLAB_ELEMS);
        assert_eq!((p_oo, p_vv), (q_oo, q_vv));
        // No orbitals on one side: empty blocks, no panic.
        let (e_oo, e_vv) = build_mp2_density(&[], 0, 4);
        assert_eq!((e_oo.dim(), e_vv.dim()), ((0, 0), (4, 4)));
    }

    /// Memory-guard regression for the gradient-intermediates guard at the
    /// production-scale shape (nocc=60, nvir=900 → nov=54,000; b_vv
    /// alone is naux·nvir²·8 ≈ 19 GB at naux=3000, plus b_ov/b_oo and ooov)
    /// the guard must fire against a small budget, naming the label and the
    /// budget so an operator can act on it.
    /// Pure arithmetic — allocates nothing.
    #[test]
    fn check_gradient_intermediates_alloc_rejects_realistic_large_scale() {
        let nocc = 60;
        let nvir = 900;
        let naux = 3000; // realistic RI aux dimension at this orbital scale
        let nmo = nocc + nvir; // no frozen core: nocc_total + nvir
        let budget_bytes = ferric_core::memory::gib_to_bytes(1.0); // 1 GiB — tiny vs ~22 GB
        let err = check_gradient_intermediates_alloc(
            "OO-RI-MP2 gradient intermediates",
            nocc,
            nvir,
            naux,
            nmo,
            budget_bytes,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("OO-RI-MP2 gradient intermediates"),
            "expected the guard label in the error message, got: {msg}"
        );
        assert!(
            msg.contains("budget is 1."),
            "expected the ~1 GiB configured budget in the error message, got: {msg}"
        );

        // Companion small-scale check (water/cc-pVDZ shape): must pass under
        // the same 1 GiB budget — a wrong estimate formula would otherwise
        // break every currently-passing OO-MP2 convergence test.
        assert!(check_gradient_intermediates_alloc(
            "OO-RI-MP2 gradient intermediates",
            5,
            19,
            84,
            24,
            budget_bytes,
        )
        .is_ok());
    }

    /// GEMM restructure (P6-residual) regression: `compute_t2_and_integrals`
    /// must reproduce the original per-element scalar
    /// formula `eri_iajb = Σ_p b_flat[p,ia]·b_flat[p,jb]` exactly (to
    /// numerical noise) — this is the check that would catch a transposition
    /// bug in the `b_flat^T @ b_flat` GEMM reindexing that a same-shape
    /// (nov×nov, symmetric-looking) mistake could otherwise hide.
    #[test]
    fn test_t2_gemm_matches_scalar_formula() {
        let (mol, obs, dfbs, op, bounds, rhf) = setup_h2();
        let nbas = obs.nbasis();
        let nocc_total = (mol.nelec() as usize) / 2;
        let nocc = nocc_total;
        let first_occ = 0;
        let nvir = nbas - nocc_total;
        let naux = dfbs.nbasis();
        let orb = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);
        let c = rhf.mos_r();
        let h = oneelectron::hcore(&obs);
        let ao = OoRiMp2AoTensors::build(&obs, &dfbs, op).unwrap();
        let pool =
            EnginePool::new(op, &obs, ferric_integrals::engine_pool::eri_precision()).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let jk = OoJk::exact(
            &ctx,
            &obs,
            &bounds,
            &pool,
            ferric_scf::reduce::default_band_bytes(),
            false,
        );
        let (_e_hf, f_ao, _) =
            compute_hf_energy(&jk, None, c, nocc_total, &h, mol.nuclear_repulsion()).unwrap();
        let eps = orbital_energies(c, &f_ao);
        let (_e, b_flat) = compute_rimp2_with_orbitals(&ao, c, &eps, &orb).unwrap();

        let nov = nocc * nvir;
        // Reference: the original O(nov^2 * naux) scalar double-dot formula,
        // reimplemented independently of compute_t2_and_integrals.
        let mut t2_ref = vec![0.0f64; nov * nov];
        let mut eri_ov_ref = vec![0.0f64; nov * nov];
        for i in 0..nocc {
            for a in 0..nvir {
                let ia = i * nvir + a;
                for j in 0..nocc {
                    for b in 0..nvir {
                        let jb = j * nvir + b;
                        let eri_iajb: f64 = (0..naux.min(b_flat.nrows()))
                            .map(|p| b_flat[(p, ia)] * b_flat[(p, jb)])
                            .sum();
                        let denom = eps[first_occ + i] + eps[first_occ + j]
                            - eps[nocc_total + a]
                            - eps[nocc_total + b];
                        eri_ov_ref[ia * nov + jb] = eri_iajb;
                        t2_ref[ia * nov + jb] = eri_iajb / denom;
                    }
                }
            }
        }

        let (t2_gemm, eri_ov_gemm) =
            compute_t2_and_integrals(&b_flat, &eps, nocc, nvir, nocc_total, first_occ, naux);

        let max_t2_diff = t2_ref
            .iter()
            .zip(t2_gemm.iter())
            .map(|(r, g)| (r - g).abs())
            .fold(0.0, f64::max);
        let max_eri_diff = eri_ov_ref
            .iter()
            .zip(eri_ov_gemm.iter())
            .map(|(r, g)| (r - g).abs())
            .fold(0.0, f64::max);

        assert!(
            max_t2_diff < 1e-12,
            "compute_t2_and_integrals t2 vs scalar formula maxdiff={max_t2_diff:.3e}"
        );
        assert!(
            max_eri_diff < 1e-12,
            "compute_t2_and_integrals eri_ov vs scalar formula maxdiff={max_eri_diff:.3e}"
        );
    }

    #[test]
    fn test_oo_rimp2_lowers_energy() {
        let (mol, obs, dfbs, op, bounds, rhf) = setup_h2();

        // Standard RI-MP2
        let ri_result = crate::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &crate::rimp2::RiMp2Config::default(),
        )
        .unwrap();

        // OO-RI-MP2
        let oo_result = oo_ri_mp2(
            &mol,
            &obs,
            &dfbs,
            op,
            &bounds,
            &rhf,
            &OoRiMp2Config::default(),
            None,
        )
        .unwrap();

        eprintln!("Standard RI-MP2 total: {:.10}", ri_result.total_energy);
        eprintln!(
            "OO-RI-MP2 total: {:.10} (HF={:.10}, MP2={:.10})",
            oo_result.total_energy, oo_result.hf_energy, oo_result.mp2_corr
        );
        eprintln!(
            "OO converged: {}, iters: {}, |g|: {:.2e}",
            oo_result.converged, oo_result.iterations, oo_result.grad_norm
        );
        eprintln!(
            "Energy lowering: {:.2e}",
            ri_result.total_energy - oo_result.total_energy
        );

        // OO-RI-MP2 total energy should be <= standard RI-MP2 total energy
        // (variational principle for orbital optimization)
        assert!(
            oo_result.total_energy <= ri_result.total_energy + 1e-10,
            "OO total ({:.10}) should be <= RI total ({:.10})",
            oo_result.total_energy,
            ri_result.total_energy
        );
        assert!(oo_result.converged, "OO-RI-MP2 should converge");
    }

    // ------------------------------------------------------------------
    // Orbital-gradient / stationarity harness (defect F2, 2026-09-24).
    //
    // Reference numbers quoted below come from
    // `scripts/oo_mp2_stationarity_proto.py`, an independent numpy rebuild of
    // this functional on PySCF integrals (which reproduces Psi4 omp2-1 to
    // 1.2e-9 Ha with exact integrals, and reproduced this module's pre-fix
    // H2O/STO-3G κ=0 error, 1.24e-6, digit for digit).
    //
    // BAR DERIVATION (all FD tests below): 4-point central stencil, step
    // 1e-3, whose truncation error is O(h⁴) ~ 1e-12. Its roundoff is
    // (J/K screening noise ~1e-12 Ha) / h ~ 1e-9. The corrected formula
    // measured 1e-11..4e-11 against the same stencil in the prototype. The
    // bar is 1e-7: >= 100x the expected FD floor, and 12x below the SMALLEST
    // pre-fix error (1.24e-6, H2O/STO-3G at κ=0).
    // ------------------------------------------------------------------

    const FD_STEP: f64 = 1e-3;
    const ORB_GRAD_BAR: f64 = 1e-7;

    /// Pre-built context for orbital-gradient FD tests, so each FD energy
    /// evaluation reuses the AO 3-index tensor and engine pool.
    struct OrbFd {
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        op: Operator,
        bounds: SchwarzBounds,
        rhf: ScfResult,
        mol: Molecule,
        ao: OoRiMp2AoTensors,
        pool: EnginePool,
        h: Array2<f64>,
        orb: OrbitalSpace,
        ctx: ferric_core::parallel::ParallelContext,
    }

    impl OrbFd {
        fn new(xyz: &str, basis_name: &str) -> Self {
            Self::with_reference(xyz, basis_name, None)
        }

        /// `jk_aux`: fit the reference RHF's J and K on that basis (RI-JK),
        /// which puts the functional on the fitted route.
        fn with_reference(xyz: &str, basis_name: &str, jk_aux: Option<&str>) -> Self {
            let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
            let bs = basis::bundled(basis_name).unwrap();
            let obs = PreparedBasis::new(&mol, &bs).unwrap();
            let op = Operator::coulomb();
            let bounds = SchwarzBounds::compute(op, &obs).unwrap();
            let rhf = solve_rhf(
                &ferric_core::parallel::ParallelContext::default(),
                &mol,
                &obs,
                op,
                &bounds,
                &{
                    let mut c = RhfConfig::default()
                        .with_energy_conv(1e-11)
                        .with_density_conv(1e-10);
                    c.df_j_aux = jk_aux.map(|a| ferric_scf::options::AuxBasis::parse(a).unwrap());
                    c.df_k_aux = jk_aux.map(|a| ferric_scf::options::AuxBasis::parse(a).unwrap());
                    c
                }
                .for_geometry_task(),
            )
            .unwrap();
            assert!(rhf.converged);
            assert_eq!(rijk_route(&rhf).is_some(), jk_aux.is_some());
            let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
            let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
            let ao = OoRiMp2AoTensors::build_with_budget(&obs, &dfbs, op, usize::MAX).unwrap();
            let pool =
                EnginePool::new(op, &obs, ferric_integrals::engine_pool::eri_precision()).unwrap();
            let h = oneelectron::hcore(&obs);
            let nbas = obs.nbasis();
            let nocc_total = mol.nelec() as usize / 2;
            let orb = OrbitalSpace::new(nocc_total, nbas - nocc_total, nocc_total, 0);
            OrbFd {
                obs,
                dfbs,
                op,
                bounds,
                rhf,
                mol,
                ao,
                pool,
                h,
                orb,
                ctx: ferric_core::parallel::ParallelContext::default(),
            }
        }

        /// The J/K route `oo_ri_mp2` takes for this reference (no
        /// difference builds: every point is evaluated from scratch).
        fn jk(&self) -> OoJk<'_> {
            OoJk::for_reference(
                &self.ctx,
                &self.mol,
                &self.obs,
                &self.bounds,
                &self.rhf,
                &self.pool,
                ferric_scf::reduce::default_band_bytes(),
                false,
            )
            .unwrap()
        }

        fn point(&self, jk: &OoJk<'_>, c: &Array2<f64>) -> OoPoint {
            evaluate_point(
                jk,
                None,
                c,
                &self.h,
                self.mol.nuclear_repulsion(),
                &self.ao,
                &self.orb,
            )
            .unwrap()
        }

        /// The production gradient path, exactly as `oo_ri_mp2` calls it.
        fn analytic(&self, c: &Array2<f64>) -> Array2<f64> {
            let jk = self.jk();
            orbital_gradient_solver_frame(
                &self.point(&jk, c),
                &self.ao,
                &jk,
                None,
                &self.orb,
                usize::MAX,
                false,
                &mut PhaseAccumulator::new(),
            )
            .unwrap()
            .0
        }

        /// 4-point central FD of E(c·U(kappa)) in every occ-vir direction.
        fn fd(&self, c: &Array2<f64>) -> Array2<f64> {
            let OrbitalSpace {
                nocc,
                nvir,
                nocc_total,
                first_occ,
            } = self.orb;
            let n = c.ncols();
            let jk = self.jk();
            let mut g = Array2::zeros((nvir, nocc));
            for a in 0..nvir {
                for i in 0..nocc {
                    let e_at = |s: f64| {
                        let mut k = Array2::zeros((n, n));
                        k[(nocc_total + a, first_occ + i)] = s * FD_STEP;
                        k[(first_occ + i, nocc_total + a)] = -s * FD_STEP;
                        self.point(&jk, &c.dot(&cayley_rotation(&k).unwrap()))
                            .total()
                    };
                    g[(a, i)] = (-e_at(2.0) + 8.0 * e_at(1.0) - 8.0 * e_at(-1.0) + e_at(-2.0))
                        / (12.0 * FD_STEP);
                }
            }
            g
        }
    }

    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        (a - b).iter().map(|v| v.abs()).fold(0.0, f64::max)
    }

    /// Deterministic dense antisymmetric kappa over ALL blocks (occ-occ,
    /// vir-vir and occ-vir) with Frobenius norm `norm`, from a 64-bit LCG. A
    /// full kappa makes the reference `C_RHF·U(kappa)` both non-Brillouin
    /// (F_ov != 0) and non-canonical in its occ-occ/vir-vir blocks, which is
    /// the state every OO macro-iteration after the first is in.
    fn pseudo_random_kappa(n: usize, norm: f64, seed: u64) -> Array2<f64> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let mut k = Array2::<f64>::zeros((n, n));
        for p in 0..n {
            for q in 0..p {
                let v = next();
                k[(p, q)] = v;
                k[(q, p)] = -v;
            }
        }
        let fro = k.iter().map(|v| v * v).sum::<f64>().sqrt();
        k * (norm / fro)
    }

    const H2O_XYZ: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
    const NH3_XYZ: &str = "4\nammonia\nN 0.0000 0.0000 0.1162\nH 0.0000 0.9397 -0.2711\nH 0.8138 -0.4699 -0.2711\nH -0.8138 -0.4699 -0.2711\n";
    const H2_XYZ: &str = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";

    /// Analytic orbital gradient vs FD at `C_RHF·U(kappa)`, ‖kappa‖_F = `norm`.
    fn check_orbital_gradient_at(xyz: &str, basis_name: &str, norm: f64, label: &str) {
        let ctx = OrbFd::new(xyz, basis_name);
        let c0 = ctx.rhf.mos_r().clone();
        let c = if norm == 0.0 {
            c0
        } else {
            c0.dot(&cayley_rotation(&pseudo_random_kappa(c0.ncols(), norm, 7)).unwrap())
        };
        let an = ctx.analytic(&c);
        let fd = ctx.fd(&c);
        let err = max_abs_diff(&an, &fd);
        let gmax = an.iter().map(|v| v.abs()).fold(0.0, f64::max);
        eprintln!("{label}: ‖kappa‖={norm}: max|g|={gmax:.3e}, max|analytic − FD|={err:.3e}");
        // TEETH: at ‖kappa‖ > 0 the point must actually be off-stationary, or
        // agreement is vacuous.
        if norm > 0.0 {
            assert!(
                gmax > 1e-3,
                "{label}: reference point is already stationary (max|g|={gmax:.2e})"
            );
        }
        assert!(
            err < ORB_GRAD_BAR,
            "{label} ‖kappa‖={norm}: max|analytic − FD| = {err:.3e} ≥ {ORB_GRAD_BAR:e}"
        );
    }

    /// κ = 0 around canonical RHF, H2/cc-pVDZ (nocc = 1).
    ///
    /// MUTATION NOTE: the pre-2026-07-20 formula (no denominator response)
    /// missed here by 3.4e-4, and the 2026-07-20 RI diagonal response by
    /// 4.5e-6. Both passed the old 1e-3 bar; both fail this one.
    #[test]
    fn test_oo_rimp2_gradient_finite_difference() {
        check_orbital_gradient_at(H2_XYZ, "cc-pvdz", 0.0, "H2/cc-pVDZ");
    }

    /// κ = 0 around canonical RHF, H2O/STO-3G (nocc = 5).
    ///
    /// MUTATION NOTE: the 2026-07-20 RI diagonal orbital-energy response
    /// missed here by 1.24e-6 (measured in Rust AND reproduced by the
    /// prototype), which is 12x this bar. At κ = 0, F_ov = 0, so a missing
    /// `2(F·W − W·F)` rotation term is INVISIBLE to this test. That is why the
    /// κ ≠ 0 tests below exist.
    #[test]
    fn test_oo_rimp2_gradient_finite_difference_h2o_sto3g() {
        check_orbital_gradient_at(H2O_XYZ, "sto-3g", 0.0, "H2O/STO-3G");
    }

    /// κ ≠ 0: the reference `C_RHF·U(kappa)` has F_ov != 0 and non-canonical
    /// occ-occ/vir-vir blocks, which is the solver's normal operating point.
    ///
    /// MUTATION NOTE (prototype, shipped formula vs its own functional):
    /// H2O/STO-3G missed by 4.6e-3 at ‖κ‖=0.05 and 1.9e-2 at 0.2, growing
    /// linearly with ‖κ‖ and equal to the dropped rotation term.
    #[test]
    fn test_oo_rimp2_gradient_fd_off_reference_h2o_sto3g() {
        check_orbital_gradient_at(H2O_XYZ, "sto-3g", 0.05, "H2O/STO-3G");
        check_orbital_gradient_at(H2O_XYZ, "sto-3g", 0.2, "H2O/STO-3G");
    }

    /// κ ≠ 0 on a second, larger system (nocc = 5, nvir = 10).
    ///
    /// MUTATION NOTE (prototype): the shipped formula missed by 3.8e-5 at
    /// κ = 0 (RI-vs-exact J/K), 1.7e-3 at ‖κ‖=0.05 and 7.2e-3 at 0.2.
    #[test]
    fn test_oo_rimp2_gradient_fd_off_reference_nh3_631g() {
        check_orbital_gradient_at(NH3_XYZ, "6-31g", 0.0, "NH3/6-31G");
        check_orbital_gradient_at(NH3_XYZ, "6-31g", 0.05, "NH3/6-31G");
        check_orbital_gradient_at(NH3_XYZ, "6-31g", 0.2, "NH3/6-31G");
    }

    const JKFIT: &str = "def2-universal-jkfit";

    /// RI-JK reference: the analytic orbital gradient of the FITTED
    /// functional (HF energy, Fock matrix and Fock response all on the SCF's
    /// RI-J/RI-K) against FD of that functional, H2O/cc-pVDZ at ‖κ‖ = 0.05
    /// (F_ov ≠ 0). Bar `ORB_GRAD_BAR`, derived above for the four-centre
    /// functional; the fitted J/K are unscreened, so its floor is no higher.
    ///
    /// TEETH: the four-centre analytic gradient at the same orbitals differs
    /// from the fitted one by more than 10× the bar, so a route that left any
    /// J/K four-centre (exact K under a fitted reference) would be caught by
    /// the anchor below or by this FD comparison, whichever it breaks.
    #[test]
    fn oo_rimp2_orbital_gradient_on_an_rijk_reference_matches_fd_h2o_ccpvdz() {
        let fit = OrbFd::with_reference(H2O_XYZ, "cc-pvdz", Some(JKFIT));
        let exact = OrbFd::new(H2O_XYZ, "cc-pvdz");
        let k = pseudo_random_kappa(fit.rhf.mos_r().ncols(), 0.05, 7);
        let c = fit.rhf.mos_r().dot(&cayley_rotation(&k).unwrap());
        let an = fit.analytic(&c);
        let fd = fit.fd(&c);
        let err = max_abs_diff(&an, &fd);
        let fit_effect = max_abs_diff(&an, &exact.analytic(&c));
        let gmax = an.iter().map(|v| v.abs()).fold(0.0, f64::max);
        eprintln!(
            "H2O/cc-pVDZ RI-JK: max|g| = {gmax:.3e}, max|analytic − FD| = {err:.3e}, \
             max|fitted − four-centre| = {fit_effect:.3e}"
        );
        assert!(gmax > 1e-3, "reference point is stationary");
        assert!(
            fit_effect > 10.0 * ORB_GRAD_BAR,
            "fit effect {fit_effect:.3e}"
        );
        assert!(err < ORB_GRAD_BAR, "max|analytic − FD| = {err:.3e}");
    }

    /// Trivial limit of the fitted route: at the RI-JK SCF's own orbitals the
    /// OO HF energy IS that SCF's energy. Bar 1e-9 Ha: the SCF is converged
    /// to energy_conv 1e-11 / density_conv 1e-10, and E_HF recomputed from
    /// its orbitals differs from its reported energy by the second-order
    /// density error and the J/K rebuild's rounding, both far below.
    ///
    /// TEETH: the four-centre HF energy at the same orbitals is printed and
    /// must differ by more than 1e-6 Ha (the RI-JK fit error), so exact J or
    /// K anywhere in the HF energy fails here.
    #[test]
    fn oo_hf_energy_on_an_rijk_reference_is_the_scf_energy() {
        let fit = OrbFd::with_reference(H2O_XYZ, "cc-pvdz", Some(JKFIT));
        let exact = OrbFd::new(H2O_XYZ, "cc-pvdz");
        let c = fit.rhf.mos_r();
        let e_fit = fit.point(&fit.jk(), c).e_hf;
        let e_four = exact.point(&exact.jk(), c).e_hf;
        eprintln!(
            "E_HF fitted {e_fit:.12}, SCF {:.12}, four-centre {e_four:.12}",
            fit.rhf.energy
        );
        assert!((e_fit - fit.rhf.energy).abs() < 1e-9);
        assert!((e_four - fit.rhf.energy).abs() > 1e-6);
    }

    /// Difference J/K builds (`difference_jk`) against the plain build at every
    /// point: same iteration count and converged energy to 1e-9 Ha.
    ///
    /// BAR: each increment J/K[ΔD] is screened homogeneously at 1e-12 of
    /// max|ΔD| (≤ ~0.3 rad steps keep max|ΔD| ≲ 1), so each step adds at most
    /// the plain build's own screening error (quartets with bound·|D| <
    /// 1e-12, ~1e-11 Ha in the energy for these sizes); over ≲ 20 accepted
    /// steps that is ≲ 2e-10. 1e-9 leaves 5× over that and is 1e4 below the
    /// solver's energy_conv-driven noise at grad_conv 1e-4.
    ///
    /// MUTATION NOTE: carrying a stale difference density (each new point
    /// recorded with its predecessor's `D`) is caught here.
    #[test]
    fn oo_rimp2_difference_jk_matches_plain_builds() {
        for (xyz, basis_name, label) in [
            (H2O_XYZ, "cc-pvdz", "H2O/cc-pVDZ"),
            (NH3_XYZ, "cc-pvdz", "NH3/cc-pVDZ"),
        ] {
            let ctx = OrbFd::new(xyz, basis_name);
            let run = |difference_jk: bool| {
                let cfg = OoRiMp2Config {
                    difference_jk,
                    grad_conv: 1e-6,
                    ..Default::default()
                };
                oo_ri_mp2(
                    &ctx.mol,
                    &ctx.obs,
                    &ctx.dfbs,
                    ctx.op,
                    &ctx.bounds,
                    &ctx.rhf,
                    &cfg,
                    None,
                )
                .unwrap()
            };
            let (on, off) = (run(true), run(false));
            let de = (on.total_energy - off.total_energy).abs();
            eprintln!(
                "{label}: difference E={:.13} ({} it), plain E={:.13} ({} it), |ΔE|={de:.2e}",
                on.total_energy, on.iterations, off.total_energy, off.iterations
            );
            assert!(on.converged && off.converged);
            assert_eq!(on.iterations, off.iterations, "{label}: iteration counts");
            assert!(de < 1e-9, "{label}: |ΔE| = {de:.3e}");
        }
    }

    /// The solver's converged point must be a stationary point of the energy
    /// it reports, checked by FD that is independent of the solver's own
    /// gradient. The returned orbitals must also be orthonormal and
    /// semicanonical (the contract `oo_ri_mp2_gradient` relies on).
    ///
    /// BAR: grad_conv 1e-8, and the energy_conv early exit accepts
    /// |g| < 10·grad_conv, so max|g_ai| ≤ 1e-7 analytically, and FD agrees with
    /// analytic to ≤ ORB_GRAD_BAR. So max|g_FD| < 1e-6 has ≥ 5x margin.
    ///
    /// MUTATION NOTE: a faithful emulation of the shipped solver
    /// (`... solve`) converged H2/cc-pVDZ to analytic |g| = 2.2e-8 with FD
    /// 2.18e-4. That is the value `test_oo_rimp2_converged_gradient_vanishes_h2_ccpvdz`
    /// used to pass under its 1e-3 bar. The same emulation left CᵀSC − 1 at
    /// 4.9e-5 (H2) / 6.5e-7 (H2O/STO-3G) / 2.4e-5 (NH3/6-31G) through DIIS on C.
    fn check_converged_point(xyz: &str, basis_name: &str, label: &str) {
        let ctx = OrbFd::new(xyz, basis_name);
        let config = OoRiMp2Config {
            grad_conv: 1e-8,
            energy_conv: 1e-11,
            max_iter: 200,
            ..Default::default()
        };
        let oo = oo_ri_mp2(
            &ctx.mol,
            &ctx.obs,
            &ctx.dfbs,
            ctx.op,
            &ctx.bounds,
            &ctx.rhf,
            &config,
            None,
        )
        .unwrap();
        assert!(
            oo.converged,
            "{label}: OO-RI-MP2 did not converge ({} iters, |g|={:.2e})",
            oo.iterations, oo.grad_norm
        );
        let c = &oo.mos;
        let n = c.ncols();
        let OrbitalSpace { nocc_total, .. } = ctx.orb;

        // Orthonormal.
        let s = oneelectron::overlap(&ctx.obs);
        let ortho = max_abs_diff(&c.t().dot(&s).dot(c), &Array2::eye(n));
        // Semicanonical, with orbital_energies == diag(CᵀFC).
        let point = ctx.point(&ctx.jk(), c);
        assert!((point.total() - oo.total_energy).abs() < 1e-10);
        let f_mo = c.t().dot(&point.f_ao).dot(c);
        let mut off_oo_vv = 0.0f64;
        let mut max_fov = 0.0f64;
        let mut eps_err = 0.0f64;
        for p in 0..n {
            eps_err = eps_err.max((f_mo[(p, p)] - oo.orbital_energies[p]).abs());
            for q in 0..n {
                let same_block = (p < nocc_total) == (q < nocc_total);
                if p != q && same_block {
                    off_oo_vv = off_oo_vv.max(f_mo[(p, q)].abs());
                } else if !same_block {
                    max_fov = max_fov.max(f_mo[(p, q)].abs());
                }
            }
        }
        let fd = ctx.fd(c);
        let an = ctx.analytic(c);
        let fd_max = fd.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let err = max_abs_diff(&an, &fd);
        eprintln!(
            "{label}: iters={} E={:.12} |CᵀSC−1|={ortho:.2e} max|F_oo/vv offdiag|={off_oo_vv:.2e} \
             max|F_ov|={max_fov:.2e} max|g_FD|={fd_max:.2e} max|an−FD|={err:.2e}",
            oo.iterations, oo.total_energy
        );
        assert!(
            ortho < 1e-10,
            "{label}: returned MOs not orthonormal: {ortho:.2e}"
        );
        assert!(
            off_oo_vv < 1e-8,
            "{label}: returned MOs not semicanonical: {off_oo_vv:.2e}"
        );
        assert!(
            eps_err < 1e-10,
            "{label}: orbital_energies != diag(CᵀFC): {eps_err:.2e}"
        );
        // TEETH: OO must have moved off the Brillouin point (F_ov = 0 at RHF).
        assert!(
            max_fov > 1e-4,
            "{label}: F_ov ~ 0 ({max_fov:.2e}); OO did not rotate"
        );
        assert!(
            fd_max < 1e-6,
            "{label}: FD gradient at convergence {fd_max:.3e} ≥ 1e-6"
        );
        assert!(
            err < ORB_GRAD_BAR,
            "{label}: analytic vs FD at convergence {err:.3e}"
        );
    }

    #[test]
    fn test_oo_rimp2_converged_gradient_vanishes_h2_ccpvdz() {
        check_converged_point(H2_XYZ, "cc-pvdz", "H2/cc-pVDZ");
    }

    #[test]
    fn test_oo_rimp2_converged_gradient_vanishes_h2o_sto3g() {
        check_converged_point(H2O_XYZ, "sto-3g", "H2O/STO-3G");
    }

    #[test]
    fn test_oo_rimp2_converged_gradient_vanishes_h2o_ccpvdz() {
        check_converged_point(H2O_XYZ, "cc-pvdz", "H2O/cc-pVDZ");
    }

    #[test]
    fn test_oo_rimp2_converged_gradient_vanishes_nh3_ccpvdz() {
        check_converged_point(NH3_XYZ, "cc-pvdz", "NH3/cc-pVDZ");
    }

    /// The energy is the textbook (full-Fock) OMP2 functional, so it must be
    /// INVARIANT to occ-occ and vir-vir rotations of the orbitals. The former
    /// diag(CᵀFC) functional was not, and its dE/dkappa in those directions was
    /// 5e-3..1.5e-2 at convergence (H2O, NH3 cc-pVDZ; `... gap`).
    ///
    /// MUTATION NOTE: evaluating MP2 with `orbital_energies(c, f)` (the old
    /// denominators) instead of the semicanonical ones changes the energy
    /// under the oo/vv rotation below by O(‖κ‖²·spread of F diag). At
    /// ‖κ‖=0.2 that is ≫ 1e-10.
    #[test]
    fn test_oo_energy_is_invariant_to_occ_occ_and_vir_vir_rotations() {
        let ctx = OrbFd::new(H2O_XYZ, "sto-3g");
        let c0 = ctx.rhf.mos_r().clone();
        let n = c0.ncols();
        let nocc = ctx.orb.nocc_total;
        // Start from an off-Brillouin point, then rotate within blocks only.
        let c = c0.dot(&cayley_rotation(&pseudo_random_kappa(n, 0.1, 3)).unwrap());
        let mut k_blk = pseudo_random_kappa(n, 0.2, 11);
        for p in 0..n {
            for q in 0..n {
                if (p < nocc) != (q < nocc) {
                    k_blk[(p, q)] = 0.0;
                }
            }
        }
        let jk = ctx.jk();
        let e_a = ctx.point(&jk, &c).total();
        let e_b = ctx
            .point(&jk, &c.dot(&cayley_rotation(&k_blk).unwrap()))
            .total();
        eprintln!(
            "E(C) = {e_a:.12}, E(C·U_oo/vv) = {e_b:.12}, diff {:.2e}",
            e_a - e_b
        );
        assert!(
            (e_a - e_b).abs() < 1e-10,
            "oo/vv rotation changed E by {:.3e}",
            e_a - e_b
        );
    }

    #[test]
    fn test_oo_rimp2_h2o_ccpvdz() {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        assert!(rhf.converged);
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        let ri = crate::rimp2::ri_mp2(
            &mol,
            &obs,
            &dfbs,
            op,
            &rhf,
            &crate::rimp2::RiMp2Config::default(),
        )
        .unwrap();

        let config = OoRiMp2Config::default();
        let oo = oo_ri_mp2(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();

        eprintln!("H2O RI-MP2 total:    {:.10}", ri.total_energy);
        eprintln!(
            "H2O OO-RI-MP2 total: {:.10} (HF={:.10}, MP2={:.10})",
            oo.total_energy, oo.hf_energy, oo.mp2_corr
        );
        eprintln!(
            "OO converged: {}, iters: {}, |g|: {:.2e}",
            oo.converged, oo.iterations, oo.grad_norm
        );

        assert!(
            oo.converged,
            "OO-RI-MP2 H2O did not converge: {} iters, |g|={:.2e}",
            oo.iterations, oo.grad_norm
        );
        assert!(
            oo.total_energy <= ri.total_energy + 1e-10,
            "OO={:.10} should be <= RI={:.10}",
            oo.total_energy,
            ri.total_energy
        );
    }

    /// External absolute-energy cross-check against Psi4's OMP2 implementation
    /// (Bozkaya's `OMP2 (OO-MP2)` module, the same JCP 135, 104103 (2011)
    /// method this module's doc comment cites).
    ///
    /// Reference source: Psi4's own regression-test suite,
    /// `tests/omp2-1/{input.dat,output.ref}` (fetched from
    /// `github.com/psi4/psi4`, Psi4 1.1rc3.dev5, run 2017-05-15) — a genuine,
    /// independently-maintained OMP2 implementation, not a number we derived
    /// ourselves. Geometry: H2O Z-matrix `O; H 1 0.958; H 1 0.958 2 104.4776`
    /// (Angstrom), reproduced here as Cartesians built from the same bond
    /// length/angle. Confirmed to be the *exact* same geometry Psi4 used: our
    /// from-scratch nuclear-repulsion recomputation matches Psi4's printed
    /// `refnuc = 9.18738642147759` to all 11 digits when using the older
    /// CODATA Bohr radius (0.52917720859 Å) that 2017-era Psi4 shipped with;
    /// ferric's own (newer CODATA 2018) constant gives NRE 9.187386462 instead
    /// of 9.187386421 — a 4e-8 Ha geometry-constant drift, immaterial here.
    /// Basis: cc-pVDZ, `mp2_type conv` (Psi4 ran CONVENTIONAL 4-index OMP2,
    /// not density-fitted) — Psi4's DF-OMP2 variant exists but this test file
    /// deliberately used the conventional-integral path.
    ///
    /// Method mismatch this test does NOT paper over: ferric's `oo_ri_mp2` is
    /// density-fitted (RI) throughout, Psi4's reference here is not. The two
    /// are different methods (RI-OMP2 vs conventional OMP2), not the same
    /// method run twice, so exact agreement is neither expected nor claimed.
    /// We bound the expected RI-fitting error independently: running plain
    /// (non-orbital-optimized) MP2 on this exact geometry/basis through PySCF
    /// gives conventional E_corr = -0.20401925 Ha vs DF-MP2 (aux=cc-pVDZ-RI)
    /// E_corr = -0.20400407 Ha — a 1.52e-5 Ha RI error at the plain-MP2 level.
    ///
    /// Two assertions (defect F2, 2026-09-24):
    ///
    /// 1. The SAME method with the same aux basis, rebuilt independently in
    ///    `scripts/oo_mp2_stationarity_proto.py psi4` on PySCF integrals, gives
    ///    E = -76.2316624303 Ha. That rebuild with EXACT integrals reproduces
    ///    Psi4 to 1.2e-9 Ha. ferric must match the RI rebuild to 1e-6 (the
    ///    floor is ferric-vs-PySCF basis/constant drift, ~4e-8 in the NRE alone).
    /// 2. Vs Psi4 itself: the RI error of the rebuild is 1.36e-5 Ha, so the
    ///    bar is 3e-5.
    ///
    /// MUTATION NOTE: the pre-F2 solver (diag-Fock functional, non-orthonormal
    /// DIIS output, gradient exact only at the RHF point) landed 1.32e-4 from
    /// Psi4 and passed the former 2e-4 bar. It fails both bars above: the
    /// prototype's diag-functional value alone is 3.2e-5 from the textbook
    /// value.
    #[test]
    fn test_oo_rimp2_h2o_ccpvdz_matches_psi4_omp2_reference() {
        // Cartesian geometry reconstructed from Psi4's Z-matrx
        // (O; H 1 0.958; H 1 0.958 2 104.4776, degrees), same convention Psi4
        // prints in its "Geometry (in Angstrom)" block.
        let xyz = "3\nwater (psi4 omp2-1 geometry)\n\
                   O 0.000000000000 0.000000000000 0.000000000000\n\
                   H 0.000000000000 0.000000000000 0.958000000000\n\
                   H 0.000000000000 0.927579144347 -0.239501421649\n";
        let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();

        // Sanity-check the geometry against Psi4's printed nuclear repulsion
        // energy before trusting anything downstream (catches a transcription
        // error in the Cartesian coordinates above, independent of any
        // ferric-side bug).
        let nre = mol.nuclear_repulsion();
        let psi4_nre_newer_codata_bohr = 9.187386461930224; // matches ferric's ANGSTROM_TO_BOHR constant
        assert!(
            (nre - psi4_nre_newer_codata_bohr).abs() < 1e-7,
            "geometry transcription mismatch: ferric NRE={nre:.10}, expected {psi4_nre_newer_codata_bohr:.10} \
             (Psi4-printed refnuc 9.18738642147759 under Psi4's older CODATA Bohr radius)"
        );

        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        assert!(rhf.converged);

        // SCF cross-check: Psi4 refscf = -76.02676109559437 Ha.
        let psi4_refscf = -76.02676109559437;
        assert!(
            (rhf.energy - psi4_refscf).abs() < 1e-6,
            "SCF mismatch vs Psi4 refscf: ferric={:.10}, psi4={:.10}, diff={:.2e}",
            rhf.energy,
            psi4_refscf,
            (rhf.energy - psi4_refscf).abs()
        );

        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        let config = OoRiMp2Config {
            grad_conv: 1e-7,
            energy_conv: 1e-11,
            max_iter: 200,
            ..Default::default()
        };
        let oo = oo_ri_mp2(&mol, &obs, &dfbs, op, &bounds, &rhf, &config, None).unwrap();
        assert!(
            oo.converged,
            "OO-RI-MP2 H2O (psi4 geometry) did not converge: {} iters, |g|={:.2e}",
            oo.iterations, oo.grad_norm
        );

        // Psi4 OMP2 total energy (conventional integrals): refomp2 = -76.23167598916250.
        // The output.ref run itself printed -76.23167597922692 (tiny
        // version-drift between the pinned #TEST constant and the actual run
        // in that same file) -- both agree to 1e-8 Ha, well inside our
        // RI-driven tolerance, so either is a valid target.
        let psi4_omp2_total = -76.23167598916250_f64;
        let diff = oo.total_energy - psi4_omp2_total;
        eprintln!(
            "ferric OO-RI-MP2 total: {:.10}  Psi4 OMP2 (conventional) total: {:.10}  diff: {:.3e}",
            oo.total_energy, psi4_omp2_total, diff
        );
        let prototype_ri_total = -76.2316624303_f64;
        let d_proto = oo.total_energy - prototype_ri_total;
        eprintln!("  vs independent RI rebuild (same aux): {d_proto:.3e}");
        assert!(
            d_proto.abs() < 1e-6,
            "ferric OO-RI-MP2={:.10} vs independent RI-OMP2 rebuild={prototype_ri_total:.10}: \
             diff={d_proto:.3e} Ha",
            oo.total_energy
        );
        assert!(
            diff.abs() < 3e-5,
            "ferric OO-RI-MP2={:.10} vs Psi4 OMP2={:.10}: diff={:.3e} Ha exceeds 3e-5 \
             (the RI error of the same functional is 1.36e-5 Ha)",
            oo.total_energy,
            psi4_omp2_total,
            diff
        );
    }

    /// The aux-blocked (disk-spill) path through the ThreeIndexSource must give
    /// bit-comparable results to the in-core path: b_full, the OV-dressed MP2
    /// energy, and the orbital gradient all agree to machine precision.
    #[test]
    fn test_spill_budget_paths_match_incore() {
        let (mol, obs, dfbs, op, bounds, rhf) = setup_h2();
        let nbas = obs.nbasis();
        let nocc_total = (mol.nelec() as usize) / 2;
        let nvir = nbas - nocc_total;
        let orb = OrbitalSpace::new(nocc_total, nvir, nocc_total, 0);
        let c = rhf.mos_r();
        let h = oneelectron::hcore(&obs);

        // In-core reference (unlimited budget).
        let ao_ref = OoRiMp2AoTensors::build_with_budget(&obs, &dfbs, op, usize::MAX).unwrap();
        assert_eq!(ao_ref.source().n_blocks(), 1);
        // Tiny budget: ~3 aux rows per block, forces disk spill + many blocks.
        let tiny = obs.nbasis() * obs.nbasis() * 8 * 3;
        let ao_spill = OoRiMp2AoTensors::build_with_budget(&obs, &dfbs, op, tiny).unwrap();
        assert!(
            ao_spill.source().n_blocks() > 1,
            "expected multi-block spill, got {}",
            ao_spill.source().n_blocks()
        );

        // b_full identical.
        let b_ref = compute_b_full_mo_with(&ao_ref, c).unwrap();
        let b_spill = compute_b_full_mo_with(&ao_spill, c).unwrap();
        let maxdiff = (&b_ref - &b_spill)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            maxdiff < 1e-12,
            "b_full spill vs in-core maxdiff={maxdiff:.2e}"
        );

        // MP2 energy + b_ov identical.
        let pool =
            EnginePool::new(op, &obs, ferric_integrals::engine_pool::eri_precision()).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let jk = OoJk::exact(
            &ctx,
            &obs,
            &bounds,
            &pool,
            ferric_scf::reduce::default_band_bytes(),
            false,
        );
        let (_e_hf, f_ao, _) =
            compute_hf_energy(&jk, None, c, nocc_total, &h, mol.nuclear_repulsion()).unwrap();
        let eps = orbital_energies(c, &f_ao);
        let (e_ref, bov_ref) = compute_rimp2_with_orbitals(&ao_ref, c, &eps, &orb).unwrap();
        let (e_spill, bov_spill) = compute_rimp2_with_orbitals(&ao_spill, c, &eps, &orb).unwrap();
        assert!(
            (e_ref - e_spill).abs() < 1e-12,
            "E_MP2 spill vs in-core: {:.3e}",
            (e_ref - e_spill).abs()
        );
        let bovdiff = (&bov_ref - &bov_spill)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            bovdiff < 1e-12,
            "b_ov spill vs in-core maxdiff={bovdiff:.2e}"
        );
    }

    /// The fixed-denominator integral response `G` of
    /// `hf_and_integral_response_gradient` (so `g = 4F + 2G`) by the scalar
    /// loops of its four delta terms,
    ///
    /// ```text
    ///   G_ck = Σ_jab t_kj^ab [2(ca|jb) − (cb|ja)] + Σ_iab t_ik^ab [2(ia|cb) − (ib|ca)]
    ///        − Σ_ijb t_ij^cb [2(ik|jb) − (ib|jk)] − Σ_ija t_ij^ac [2(ia|jk) − (ik|ja)],
    /// ```
    ///
    /// with every integral `(pq|rs) = Σ_P B^P_{pq} B^P_{rs}` read straight
    /// from `b_full`. Returns `(G, S, N)`: `S` the per-element sum of the
    /// absolute values of the `t·B·B` monomials, `N` their count.
    fn orbital_gradient_scalar_reference(
        t2: &[f64],
        b_full: &Array3<f64>,
        nocc: usize,
        nvir: usize,
        first_occ: usize,
        nocc_total: usize,
    ) -> (Array2<f64>, Array2<f64>, usize) {
        let naux = b_full.shape()[0];
        let nov = nocc * nvir;
        let t = |i: usize, a: usize, j: usize, b: usize| t2[(i * nvir + a) * nov + j * nvir + b];
        let (o, v) = (|i: usize| first_occ + i, |a: usize| nocc_total + a);
        let eri = |p: usize, q: usize, r: usize, s: usize| {
            (0..naux).fold((0.0, 0.0), |(x, y), pp| {
                let m = b_full[(pp, p, q)] * b_full[(pp, r, s)];
                (x + m, y + m.abs())
            })
        };
        let mut g = Array2::<f64>::zeros((nvir, nocc));
        let mut sabs = Array2::<f64>::zeros((nvir, nocc));
        // sign·t·[2·e1 − e2]
        let mut term = |c: usize, k: usize, sign: f64, t: f64, e1: (f64, f64), e2: (f64, f64)| {
            g[(c, k)] += sign * t * (2.0 * e1.0 - e2.0);
            sabs[(c, k)] += t.abs() * (2.0 * e1.1 + e2.1);
        };
        for c in 0..nvir {
            for k in 0..nocc {
                for j in 0..nocc {
                    for a in 0..nvir {
                        for b in 0..nvir {
                            let cajb = eri(v(c), v(a), o(j), v(b));
                            let cbja = eri(v(c), v(b), o(j), v(a));
                            term(c, k, 1.0, t(k, a, j, b), cajb, cbja);
                            // i = j: t_jk^ab [2(ja|cb) − (jb|ca)], (ja|cb) = (cb|ja)
                            term(c, k, 1.0, t(j, a, k, b), cbja, cajb);
                        }
                    }
                }
                for i in 0..nocc {
                    for j in 0..nocc {
                        for x in 0..nvir {
                            let ikjx = eri(o(i), o(k), o(j), v(x));
                            let jkix = eri(o(j), o(k), o(i), v(x));
                            // t_ij^cx [2(ik|jx) − (ix|jk)], (ix|jk) = (jk|ix)
                            term(c, k, -1.0, t(i, c, j, x), ikjx, jkix);
                            // t_ij^xc [2(ix|jk) − (ik|jx)]
                            term(c, k, -1.0, t(i, x, j, c), jkix, ikjx);
                        }
                    }
                }
            }
        }
        let n = 4 * naux * (nocc * nvir * nvir + nocc * nocc * nvir);
        (g, sabs, n)
    }

    /// The integral response (RI `Γ` route on the pool, no VVOV block)
    /// against the scalar definition, with a frozen core, on a `b_full` with no
    /// symmetry and a `t2` with only the one it always has, `t_ij^ab = t_ji^ba`,
    /// which the kernel relies on. A transposed block or a misplaced orbital
    /// offset changes the result at order one.
    ///
    /// Bar, per element: `G_ck` is `Σ c·t·B·B` over `N` monomials (`c` = ±1
    /// or ±2, exact). Each route forms every monomial with two rounded
    /// multiplications and sums the monomials (the amplitude or integral
    /// combinations being internal nodes) in a tree of `N − 1` additions, so
    /// each is within `(N + 1)·u·S` of the exact sum, `S = Σ|c·t·B·B|`, and
    /// the two differ by at most `(N + 2)·ε·S`.
    ///
    /// Run at the production `P` slab and at a 2-function slab (four slabs of
    /// seven auxiliary functions). Pools of 1, 2 and 5 threads must give the
    /// same bits. The public wrapper's `4F + 2G` is checked against the
    /// kernel on the same inputs.
    ///
    /// FAILS if a block is transposed, a slab is dropped, or a reduction runs
    /// in a thread-dependent order.
    #[test]
    fn orbital_gradient_gemm_matches_the_scalar_definition() {
        use crate::orbital_gradient_gemm::{GradientB, VV_CONTRACT_AUX_SLAB};
        let (first_occ, nocc, nvir, naux) = (1usize, 3usize, 5usize, 7usize);
        let nocc_total = first_occ + nocc;
        let nmo = nocc_total + nvir;
        let nov = nocc * nvir;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let r = Array2::from_shape_fn((nov, nov), |_| next());
        let t2: Vec<f64> = (&r + &r.t()).iter().copied().collect();
        let b_full = Array3::from_shape_fn((naux, nmo, nmo), |_| next());
        let f_mo = Array2::from_shape_fn((nmo, nmo), |_| next());
        let (g_ref, s_ref, n) =
            orbital_gradient_scalar_reference(&t2, &b_full, nocc, nvir, first_occ, nocc_total);
        let scale = g_ref.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(scale > 0.1, "reference G is degenerate: max {scale:e}");
        let b = GradientB::extract(&b_full, nocc, nvir, first_occ, nocc_total);
        use ferric_tensors::store::{Panels, Residency, Tier};
        let slabs = |h: usize, tier: Tier| {
            let res = Residency {
                tier,
                panel_rows: h,
            };
            Panels::build(nocc, nvir * nov, "test t2", &res, |i0, mut v| {
                let n = v.nrows();
                v.as_slice_mut()
                    .unwrap()
                    .copy_from_slice(&t2[i0 * nvir * nov..(i0 + n) * nvir * nov]);
                Ok(())
            })
            .unwrap()
        };
        let run_at = |aux_slab, h, tier| {
            integral_response_kernel(
                &mut slabs(h, tier),
                &b,
                aux_slab,
                &mut PhaseAccumulator::new(),
            )
            .unwrap()
        };
        let run = |aux_slab| run_at(aux_slab, nocc, Tier::Memory);
        for aux_slab in [VV_CONTRACT_AUX_SLAB, 2] {
            let g = run(aux_slab);
            for ((idx, x), (w, s)) in g.indexed_iter().zip(g_ref.iter().zip(s_ref.iter())) {
                let bar = (n + 2) as f64 * f64::EPSILON * s;
                assert!(bar < 1e-10, "G{idx:?}: bar {bar:e} is not tight");
                assert!(
                    (x - w).abs() <= bar,
                    "G{idx:?}: {x:e} vs scalar {w:e}, |diff| {:e} > bar {bar:e}",
                    (x - w).abs()
                );
            }
            for threads in [1usize, 2, 5] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                assert_eq!(
                    pool.install(|| run(aux_slab)),
                    g,
                    "G bits differ on {threads} threads"
                );
            }
        }
        let g = run(VV_CONTRACT_AUX_SLAB);
        // t2 in narrower slab panels, on disk and recomputed: the same bits.
        for h in [1, 2] {
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                assert_eq!(
                    run_at(VV_CONTRACT_AUX_SLAB, h, tier),
                    g,
                    "G bits differ at panel height {h} ({tier:?})"
                );
            }
        }
        let full = hf_and_integral_response_gradient(
            &f_mo, &t2, &b_full, nocc, nvir, first_occ, nocc_total,
        );
        for ((a, i), x) in full.indexed_iter() {
            let want = 4.0 * f_mo[(nocc_total + a, first_occ + i)] + 2.0 * g[(a, i)];
            assert_eq!(x.to_bits(), want.to_bits(), "4F + 2G at ({a}, {i})");
        }
    }

    /// Slabs on disk are read once for a density and once for the integral
    /// response, however narrow the panels. Catches a sweep per batch, which
    /// gathered the column blocks `A_ak`: `nocc` times the reads at one orbital
    /// a panel.
    #[test]
    fn a_pair_sweep_reads_every_t2_panel_once() {
        use crate::orbital_gradient_gemm::GradientB;
        use ferric_tensors::store::{trace::record_io, Residency, Tier};
        let (naux, nocc, nvir) = (7, 4, 5);
        let b_ov = Array2::from_shape_fn((naux, nocc * nvir), |(p, x)| ((3 * p + x) as f64).sin());
        let eps: Vec<f64> = (0..nocc + nvir).map(|k| k as f64 - 3.5).collect();
        let b_full = Array3::from_shape_fn((naux, nocc + nvir, nocc + nvir), |(p, q, r)| {
            ((p + 5 * q + 11 * r) as f64).cos()
        });
        let b = GradientB::extract(&b_full, nocc, nvir, 0, nocc);
        for h in [1, 2] {
            let res = Residency {
                tier: Tier::Disk,
                panel_rows: h,
            };
            let ((), files) = record_io(|| {
                let space = OrbitalSpace::new(nocc, nvir, nocc, 0);
                let mut t2 = t2_panels(&b_ov, &eps, space, &res).unwrap();
                build_mp2_density_panels(&mut t2, nocc, nvir).unwrap();
                integral_response_kernel(&mut t2, &b, 2, &mut PhaseAccumulator::new()).unwrap();
            });
            assert_eq!(files.len(), 1, "one file of slabs");
            let panels = nocc.div_ceil(h) as u64;
            assert_eq!(files[0].calls.reads, 2 * panels, "panels of {h}");
        }
    }

    /// Region 2 (P6-residual): the per-q MO-transform loops in
    /// `compute_b_full_mo_with` / `compute_rimp2_with_orbitals` fan out over
    /// rayon above `PAR_MO_TRANSFORM_WORK_THRESHOLD`. `OoRiMp2AoTensors` holds
    /// a `RefCell` (not `Sync`), so we cannot force distinct rayon thread-pool
    /// sizes around a call that borrows it (rayon's `ThreadPool::install`
    /// requires `Send` on the closure and its captures) the way
    /// `test_oo_gradient_bit_identical_across_thread_counts` does for the
    /// (pure-data) orbital-gradient path. Instead, cross-check the rayon-path
    /// result (this system clears `PAR_MO_TRANSFORM_WORK_THRESHOLD`, so the
    /// default global rayon pool exercises the parallel branch) against a
    /// direct (non-chunked, non-parallel) scalar MO transform built straight
    /// from the raw AO 3-index tensor + metric, proving the rayon branch
    /// computes the identical contraction to ground truth.
    #[test]
    fn test_region2_mo_transform_matches_scalar_reference() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("aug-cc-pvtz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        assert!(rhf.converged);
        let aux_bs = basis::bundled("aug-cc-pvtz-rifit").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        let nbas = obs.nbasis();
        let nocc_total = (mol.nelec() as usize) / 2;
        let nvir = nbas - nocc_total;
        let orb = OrbitalSpace::new(nocc_total, nvir, nocc_total, 0);
        let c = rhf.mos_r().clone();
        let ao = OoRiMp2AoTensors::build(&obs, &dfbs, op).unwrap();

        // Sanity: confirm this system actually clears the rayon threshold for
        // at least one of the two loops, so the test is exercising the branch
        // it claims to.
        let naux = ao.naux();
        let qc_full = naux.min(crate::rimp2::MO_STREAM_CHUNK);
        let nov = nocc_total * nvir;
        assert!(
            qc_full * nbas * nbas >= crate::rimp2::PAR_MO_TRANSFORM_WORK_THRESHOLD
                || qc_full * nov >= crate::rimp2::PAR_MO_TRANSFORM_WORK_THRESHOLD,
            "test fixture too small to exercise Region 2 rayon branch: \
             qc={qc_full} nbas={nbas} nov={nov}"
        );

        let b_full = compute_b_full_mo_with(&ao, &c).unwrap();
        let (_e, b_ov) = compute_rimp2_with_orbitals(&ao, &c, rhf.eps_r(), &orb).unwrap();

        // Independent, unchunked, unparallelized scalar reference for both
        // outputs, built directly from the raw AO 3-index tensor + metric
        // (bypasses for_each_block/MO_CHUNK/rayon entirely).
        let v2c = threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let v2c_inv_sqrt = cholesky_inverse_sqrt(&v2c).unwrap();
        let eri3_raw = threeindex::eri3_tensor(op, &obs, &dfbs).unwrap(); // (naux, nao, nao)
        let nao = obs.nbasis();
        let nmo = nbas;

        // b_full_ref[P,p,q] = sum_Q v2c_inv_sqrt[P,Q] * (C^T (Q|mu nu) C)[p,q]
        let mut mo_raw = Array3::<f64>::zeros((naux, nmo, nmo));
        for qidx in 0..naux {
            let bq_ao = eri3_raw.slice(ndarray::s![qidx, .., ..]);
            let half = bq_ao.dot(&c);
            let bq_mo = c.t().dot(&half);
            mo_raw.slice_mut(ndarray::s![qidx, .., ..]).assign(&bq_mo);
        }
        let mo_raw_flat = mo_raw.into_shape_with_order((naux, nmo * nmo)).unwrap();
        let b_full_ref_flat = v2c_inv_sqrt.dot(&mo_raw_flat);
        let b_full_ref = b_full_ref_flat
            .into_shape_with_order((naux, nmo, nmo))
            .unwrap();

        let b_full_maxdiff = (&b_full - &b_full_ref)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            b_full_maxdiff < 1e-10,
            "compute_b_full_mo_with (rayon path) vs unchunked scalar reference: maxdiff={b_full_maxdiff:.3e}"
        );

        // b_ov_ref[P,ia] = sum_Q v2c_inv_sqrt[P,Q] * (C_occ^T (Q|mu nu) C_vir)[ia]
        let c_occ = c.slice(ndarray::s![.., 0..nocc_total]).to_owned();
        let c_vir = c.slice(ndarray::s![.., nocc_total..]).to_owned();
        let mut mo_ov_raw = Array2::<f64>::zeros((naux, nov));
        for qidx in 0..naux {
            let bq_ao = eri3_raw.slice(ndarray::s![qidx, .., ..]);
            // occ-first contraction, matching the production transform
            // (stream_dressed_mo_band / transform_3center_ov) so this reference
            // agrees with it bitwise rather than only to the reassociation floor.
            let tmp = c_occ.t().dot(&bq_ao);
            let bq_mo = tmp.dot(&c_vir);
            mo_ov_raw
                .slice_mut(ndarray::s![qidx, ..])
                .assign(&bq_mo.into_shape_with_order(nov).unwrap());
        }
        let b_ov_ref = v2c_inv_sqrt.dot(&mo_ov_raw);
        let b_ov_maxdiff = (&b_ov - &b_ov_ref)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            b_ov_maxdiff < 1e-10,
            "compute_rimp2_with_orbitals b_ov (rayon path) vs unchunked scalar reference: maxdiff={b_ov_maxdiff:.3e}"
        );
        let _ = nao; // used only for the (naux, nao, nao) shape documented above
    }

    /// The integral-response gradient on real water amplitudes must be
    /// byte-for-byte identical on any thread count: every pool task writes its
    /// own rows or accumulator, and accumulators are added in task order, so
    /// no summation order depends on scheduling. Mirrors
    /// `whole_pipeline_rhf_gradient_bit_identical_across_thread_counts` in
    /// ferric-scf/src/rhf.rs.
    #[test]
    fn test_oo_gradient_bit_identical_across_thread_counts() {
        // Water/cc-pVDZ gives nocc=5, nvir=19 — enough c-values for rayon to
        // actually split work across threads, unlike H2 (nvir=9, nocc=1).
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("cc-pvdz").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let rhf = solve_rhf(
            &ferric_core::parallel::ParallelContext::default(),
            &mol,
            &obs,
            op,
            &bounds,
            &RhfConfig::default().with_energy_conv(1e-10),
        )
        .unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();

        let nbas = obs.nbasis();
        let nocc_total = (mol.nelec() as usize) / 2;
        let nocc = nocc_total;
        let first_occ = 0;
        let nvir = nbas - nocc_total;
        let naux = dfbs.nbasis();
        let orb = OrbitalSpace::new(nocc, nvir, nocc_total, first_occ);
        let c = rhf.mos_r();
        let h = oneelectron::hcore(&obs);
        let ao = OoRiMp2AoTensors::build(&obs, &dfbs, op).unwrap();
        let pool =
            EnginePool::new(op, &obs, ferric_integrals::engine_pool::eri_precision()).unwrap();
        let ctx = ferric_core::parallel::ParallelContext::default();
        let jk = OoJk::exact(
            &ctx,
            &obs,
            &bounds,
            &pool,
            ferric_scf::reduce::default_band_bytes(),
            false,
        );
        let (_e_hf, f_ao, _) =
            compute_hf_energy(&jk, None, c, nocc_total, &h, mol.nuclear_repulsion()).unwrap();
        let eps = orbital_energies(c, &f_ao);
        let (_e, b_ov) = compute_rimp2_with_orbitals(&ao, c, &eps, &orb).unwrap();
        let (t2, _) =
            compute_t2_and_integrals(&b_ov, &eps, nocc, nvir, nocc_total, first_occ, naux);
        let b_full = compute_b_full_mo_with(&ao, c).unwrap();
        let f_mo = c.t().dot(&f_ao).dot(c);

        let run_with_threads = |n: usize| -> Array2<f64> {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| {
                hf_and_integral_response_gradient(
                    &f_mo, &t2, &b_full, nocc, nvir, first_occ, nocc_total,
                )
            })
        };

        let g1 = run_with_threads(1);
        let g4 = run_with_threads(4);
        let g8 = run_with_threads(8);

        for a in 0..nvir {
            for i in 0..nocc {
                assert_eq!(
                    g1[(a, i)].to_bits(),
                    g4[(a, i)].to_bits(),
                    "OO gradient not bit-identical 1 vs 4 threads at (a={a}, i={i}): \
                     1={:.17e} (0x{:016x}), 4={:.17e} (0x{:016x})",
                    g1[(a, i)],
                    g1[(a, i)].to_bits(),
                    g4[(a, i)],
                    g4[(a, i)].to_bits(),
                );
                assert_eq!(
                    g1[(a, i)].to_bits(),
                    g8[(a, i)].to_bits(),
                    "OO gradient not bit-identical 1 vs 8 threads at (a={a}, i={i}): \
                     1={:.17e} (0x{:016x}), 8={:.17e} (0x{:016x})",
                    g1[(a, i)],
                    g1[(a, i)].to_bits(),
                    g8[(a, i)],
                    g8[(a, i)].to_bits(),
                );
            }
        }
    }

    #[test]
    fn test_cayley_is_unitary() {
        let n = 5;
        // Build a random antisymmetric matrix
        let mut kappa = Array2::zeros((n, n));
        let vals = [0.1, -0.2, 0.05, -0.15, 0.3, 0.08, -0.12, 0.25, -0.07, 0.18];
        let mut idx = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                kappa[(i, j)] = vals[idx % vals.len()];
                kappa[(j, i)] = -vals[idx % vals.len()];
                idx += 1;
            }
        }

        let u = cayley_rotation(&kappa).unwrap();
        // U^T U should be identity
        let utu = u.t().dot(&u);
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (utu[(i, j)] - expected).abs() < 1e-12,
                    "U^T U[{},{}] = {}, expected {}",
                    i,
                    j,
                    utu[(i, j)],
                    expected
                );
            }
        }
    }
}
