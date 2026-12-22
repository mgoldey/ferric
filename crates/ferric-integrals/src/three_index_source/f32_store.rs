//! Opt-in single-precision storage of the RI-J raw tensor (`dfj-f32`).
//!
//! RI-J reads `B[P, k] = (P|μν)` twice per Fock build (`d_P = Σ_k B_Pk w_k`,
//! `J_k = Σ_P B_Pk c_P`). Holding `B` as f32 halves the resident tensor; the
//! consumer (`ferric_scf::df_j`) multiplies the f32 entries by f64 vectors with
//! f64 accumulation, so the ONLY single-precision rounding in a build is the one
//! rounding of each stored entry made here.
//!
//! ```text
//!   tier              resident             columns
//!   InCorePacked      naux·n(n+1)/2·8      every packed pair
//!   InCorePairScr.    naux·ncols·8         Schwarz-kept pairs
//!   InCoreF32         naux·cols·4          either layout (screen None / Some)
//! ```
//!
//! Rounding contract (IEEE 754 round to nearest): for a finite `x` with
//! `|x| ≤ f32::MAX`, `x̂ = x as f32` satisfies
//! `|x̂ − x| ≤ u32·|x| + η`, `u32 = 2⁻²⁴`, `η = 2⁻¹⁵⁰` ([`F32_UNDERFLOW_ABS`],
//! half the smallest f32 subnormal; it is 0 for `|x| ≥ f32::MIN_POSITIVE`). A
//! finite value beyond `f32::MAX` would round to infinity: the build refuses it
//! ([`F32Declined::OutOfRange`]) and the caller keeps the f64 tiers. A Coulomb
//! 3-index integral is bounded by `Q_P·Q_μν` (Schwarz), orders of magnitude
//! below that, so the refusal exists to be honest, not because it is expected.
//!
//! The f32 tensor is in-core only. When it does not fit, an f64 source in any
//! other tier is read through the same rounding a block at a time
//! ([`ThreeIndexSource::read_as_ri_j_f32`]): the stored precision is the
//! request's, and memory decides only where the rows come from. RI-J reads both
//! through [`ThreeIndexSource::for_each_ri_j_f32_block`].
//!
//! The tier is RI-J only: it cannot be unpacked
//! or dressed (DF-K needs the f64 tensor), and it is taken only under the
//! memory policies (`[scf] jk_storage = "auto"` or `"memory"`, and `"split"`
//! where a stored J tensor is still built), the user's `disk`/`direct` being an
//! instruction to keep the tensor out of core.
//!
//! Memory: the tensor is hard-charged at 4 bytes per element under labels that
//! end in "f32". The transient f64 block the packed layout is computed through
//! (at most `PACKED_SCRATCH_CAP_BYTES`, at least one row) is uncharged, as the
//! f64 packed build's own block is, and the fit check leaves the same 64-row
//! headroom for it that `packed_in_core_fits` leaves. The pair-screened layout
//! is rounded as it is filled and needs no block; its fit check still leaves
//! that headroom, so the f32/f64 decision is the one it always was.
use super::{
    jk_storage, pack_lower_triangle, packed_len, pair_screen, Backend, JkStorage, Operator,
    PairScreen, PreparedBasis, ThreeIndexSource, PACKED_MIN_SCRATCH_ROWS, PACKED_SCRATCH_CAP_BYTES,
};
use ferric_core::memory::pool::Reservation;
use ferric_core::timing::PhaseAccumulator;
use ferric_core::FerricError;
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use std::sync::Arc;

/// `η = 2⁻¹⁵⁰`: the largest absolute error of rounding a value below
/// `f32::MIN_POSITIVE` to the nearest f32 (half the smallest subnormal).
pub const F32_UNDERFLOW_ABS: f64 = 7.006_492_321_624_085e-46;

/// How each f64 integral is rounded into the f32 tier.
// `TowardZero` is hidden because it is a test mutation, not because the enum is
// meant to grow: clippy's non-exhaustive heuristic misreads that.
#[allow(clippy::manual_non_exhaustive)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F32Rounding {
    /// IEEE round to nearest, ties to even (`x as f32`): the contract above.
    Nearest,
    /// Toward zero. A MUTATION, never a production mode: the defect the
    /// error-bound tests of `ferric_scf::df_j` must catch (`TRUNCATE_DFJ_F32`).
    #[doc(hidden)]
    TowardZero,
}

impl F32Rounding {
    /// `x` rounded to f32 in this mode.
    #[inline]
    pub fn round(self, x: f64) -> f32 {
        let r = x as f32;
        match self {
            F32Rounding::Nearest => r,
            F32Rounding::TowardZero => {
                if r.is_finite() && f64::from(r).abs() > x.abs() {
                    // One ulp toward zero (sign-magnitude: the bits shrink for either sign).
                    f32::from_bits(r.to_bits() - 1)
                } else {
                    r
                }
            }
        }
    }
}

/// Why the f32 RI-J tensor was not built. Two of these are about memory only
/// ([`F32Declined::is_placement`]): the caller then reads the same f32 values
/// from an f64 source. The others keep the f64 tiers.
#[derive(Clone, Debug, PartialEq)]
pub enum F32Declined {
    /// `[scf] jk_storage` is `disk` or `direct`.
    Policy(JkStorage),
    /// The f32 tensor (plus its build block) does not fit the budget, or what
    /// the shared pool has free (`budget` is whichever refused it).
    DoesNotFit { need: usize, budget: usize },
    /// A finite integral beyond `f32::MAX` (global aux row, stored column).
    OutOfRange { row: usize, col: usize, value: f64 },
    /// Another rank's band did not fit, so no rank holds an f32 tensor
    /// ([`F32Vote`]).
    OtherRank,
    /// Another rank met a value beyond the f32 range, so this rank keeps f64
    /// too: the ranks' bands of one tensor are stored at one precision.
    OtherRankOutOfRange,
}

impl F32Declined {
    /// Is this about where the tensor would be held, and not about its values?
    /// The f32 request then still stands: the rows are rounded as they are read
    /// ([`ThreeIndexSource::read_as_ri_j_f32`]).
    pub fn is_placement(&self) -> bool {
        matches!(self, Self::DoesNotFit { .. } | Self::OtherRank)
    }
}

/// The agreement of an f32 RI-J decision over the ranks that hold the bands
/// of one tensor: called with this rank's answer (`true`: f32 taken so far),
/// it returns whether every rank's answer was `true`. A collective under
/// MPI (each rank calls it the same number of times, at the same points);
/// [`local_f32_vote`] on one rank.
pub type F32Vote<'a> = &'a dyn Fn(bool) -> bool;

/// The single-rank [`F32Vote`]: this rank's answer.
pub fn local_f32_vote(ok: bool) -> bool {
    ok
}

/// `mine` when every rank agreed on `ok`, else this rank's own reason or
/// `other`. A rank whose step failed still votes `false` (the other ranks then
/// leave the collective) before it returns its error, so no rank is left
/// waiting in the vote.
fn voted(
    vote: F32Vote<'_>,
    mine: Result<F32Outcome<()>, FerricError>,
    other: F32Declined,
) -> Result<F32Outcome<()>, FerricError> {
    let all = vote(matches!(mine, Ok(Ok(()))));
    match mine {
        Err(e) => Err(e),
        Ok(Err(why)) => Ok(Err(why)),
        Ok(Ok(())) if all => Ok(Ok(())),
        Ok(Ok(())) => Ok(Err(other)),
    }
}

impl std::fmt::Display for F32Declined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            F32Declined::Policy(p) => {
                write!(f, "jk_storage = \"{p}\" keeps the tensor out of core")
            }
            F32Declined::DoesNotFit { need, budget } => write!(
                f,
                "the f32 tensor needs {:.3} GB, {:.3} GB are available to it",
                *need as f64 / 1e9,
                *budget as f64 / 1e9
            ),
            F32Declined::OutOfRange { row, col, value } => {
                write!(f, "B[{row}, {col}] = {value:e} is beyond the f32 range")
            }
            F32Declined::OtherRank => write!(f, "another rank cannot hold its f32 band"),
            F32Declined::OtherRankOutOfRange => write!(
                f,
                "another rank's band of the tensor stays f64, so every rank's does"
            ),
        }
    }
}

/// Outcome of an f32 build or conversion that did not fail with an error.
pub type F32Outcome<T> = Result<T, F32Declined>;

/// `x` rounded by `mode`, or `None` for a finite value that overflows.
#[inline]
fn round_checked(x: f64, mode: F32Rounding) -> Option<f32> {
    let r = mode.round(x);
    (!x.is_finite() || r.is_finite()).then_some(r)
}

/// Round `src` into `dst`; `Err(i)` names the first finite value that
/// overflowed.
fn round_into(src: &[f64], dst: &mut [f32], mode: F32Rounding) -> Result<(), usize> {
    for (i, (d, &s)) in dst.iter_mut().zip(src).enumerate() {
        *d = round_checked(s, mode).ok_or(i)?;
    }
    Ok(())
}

/// Round `rows` (f64, `cols` per row, first row = global aux row `p0`) into
/// the matching rows of `dst`, in parallel over rows.
fn round_rows(
    src: &[f64],
    dst: &mut [f32],
    cols: usize,
    p0: usize,
    mode: F32Rounding,
) -> F32Outcome<()> {
    let cols = cols.max(1);
    dst.par_chunks_mut(cols)
        .zip(src.par_chunks(cols))
        .enumerate()
        .try_for_each(|(i, (d, s))| {
            round_into(s, d, mode).map_err(|k| F32Declined::OutOfRange {
                row: p0 + i,
                col: k,
                value: s[k],
            })
        })
}

/// Does `tensor` bytes plus `min(64, rows)` rows of `scratch_row` f64 bytes
/// (capped like the packed tier's headroom) fit the budget?
fn f32_fits(tensor: usize, rows: usize, scratch_row: usize, budget: usize) -> F32Outcome<()> {
    let head = scratch_row
        .saturating_mul(PACKED_MIN_SCRATCH_ROWS.min(rows.max(1)))
        .min(PACKED_SCRATCH_CAP_BYTES);
    let need = tensor.saturating_add(head);
    if need <= budget {
        Ok(())
    } else {
        Err(F32Declined::DoesNotFit { need, budget })
    }
}

/// The pool charge of an f32 RI-J tensor of `bytes`, or
/// [`F32Declined::DoesNotFit`] when the pool cannot hold it. Refusing here
/// moves the rows to another tier and changes no value
/// ([`F32Declined::is_placement`]).
fn admit_f32(screened: bool, bytes: usize) -> F32Outcome<Reservation> {
    let label = if screened {
        "DF 3-index (P|mn) in-core packed, pair-screened, f32"
    } else {
        "DF 3-index (P|mn) in-core packed, f32"
    };
    ferric_core::memory::pool::try_reserve_global(label, bytes).ok_or_else(|| {
        F32Declined::DoesNotFit {
            need: bytes,
            budget: super::pool_free_bytes(),
        }
    })
}

/// Rows per f64 build block of a band of `rows`: the budget left after the
/// f32 tensor, capped at `PACKED_SCRATCH_CAP_BYTES`, at least one row and at
/// most `rows`. Called by the build that runs at the width; a collapse to one
/// row is reported ([`ferric_core::memory::warn_width_collapsed`]).
fn block_rows(tensor: usize, scratch_row: usize, budget: usize, rows: usize) -> usize {
    let head = budget.saturating_sub(tensor).min(PACKED_SCRATCH_CAP_BYTES);
    let step = (head / scratch_row.max(1)).max(1).min(rows.max(1));
    if step == 1 && rows > 1 {
        ferric_core::memory::warn_width_collapsed(
            "f32 RI-J build block",
            step,
            rows,
            head,
            "one auxiliary row per f64 build block",
        );
    }
    step
}

/// Aux row ranges covering `[p0, p1)`, each cut at an aux shell boundary once it
/// holds at least `step` rows (so no aux shell's integrals are computed twice).
fn shell_aligned_edges(
    offsets: &[usize],
    (p0, p1): (usize, usize),
    step: usize,
) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    if p0 >= p1 {
        return edges;
    }
    let mut q0 = p0;
    let cuts = offsets
        .iter()
        .copied()
        .filter(|&o| o > p0 && o < p1)
        .chain([p1]);
    for b in cuts {
        if b - q0 >= step || b == p1 {
            edges.push((q0, b));
            q0 = b;
        }
    }
    edges
}

/// The packed column list `(μ, ν ≤ μ)` in row-major order.
fn packed_cols(nao: usize) -> Vec<(u32, u32)> {
    let mut cols = Vec::with_capacity(packed_len(nao));
    for mu in 0..nao as u32 {
        for nu in 0..=mu {
            cols.push((mu, nu));
        }
    }
    cols
}

/// An f64 source read through the f32 tier's rounding
/// ([`ThreeIndexSource::read_as_ri_j_f32`]).
pub(super) struct RoundedStream {
    source: ThreeIndexSource,
    screen: Option<Arc<PairScreen>>,
    /// Where each served column sits in a row of `source` (`None`: the row's
    /// own columns).
    at: Option<Vec<usize>>,
    rounding: F32Rounding,
}

impl RoundedStream {
    pub(super) fn source(&self) -> &ThreeIndexSource {
        &self.source
    }

    pub(super) fn release_scratch(&mut self) {
        self.source.release_scratch();
    }

    /// [`ThreeIndexSource::for_each_ri_j_f32_block`] for this source.
    fn for_each_block(
        &mut self,
        align: usize,
        mut f: impl FnMut(usize, &[f32]) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let cols = self
            .screen
            .as_ref()
            .map_or(packed_len(self.source.nao), |s| s.ncols());
        let (rows, band) = (
            self.source.packed_stream_rows(align),
            self.source.band_naux(),
        );
        let _charge = super::charge_three_index_soft(
            "RI-J f32 read block",
            ThreeIndexSource::ri_j_f32_bytes(rows.min(band), cols),
        );
        let (at, rounding) = (self.at.as_deref(), self.rounding);
        let mut buf: Vec<f32> = Vec::new();
        let mut serve = |p0: usize, src: ArrayView2<'_, f64>| -> Result<(), FerricError> {
            let std = src.as_standard_layout();
            let flat = std
                .as_slice()
                .ok_or_else(|| FerricError::General("f64 rows not contiguous".into()))?;
            buf.resize(src.nrows() * cols, 0.0);
            gather_rows(flat, (src.ncols(), at), &mut buf, cols, p0, rounding)
                .map_err(|why| FerricError::General(format!("f32 RI-J: {why}")))?;
            f(p0, &buf)
        };
        let p0 = self.source.band_p0;
        let held = self
            .source
            .incore_flat()
            .or_else(|| self.source.pair_screened().map(|(d, _)| d));
        if let Some(data) = held {
            return (0..band).step_by(rows).try_for_each(|l| {
                serve(p0 + l, data.slice(ndarray::s![l..(l + rows).min(band), ..]))
            });
        }
        self.source
            .for_each_packed_block(align, |blk| serve(blk.p0, blk.data))
    }
}

/// [`round_rows`] of the columns `at` of rows `width` values wide (`None`: the
/// rows as they are).
fn gather_rows(
    src: &[f64],
    (width, at): (usize, Option<&[usize]>),
    dst: &mut [f32],
    cols: usize,
    p0: usize,
    mode: F32Rounding,
) -> F32Outcome<()> {
    let Some(at) = at else {
        return round_rows(src, dst, cols, p0, mode);
    };
    dst.par_chunks_mut(cols.max(1))
        .zip(src.par_chunks(width.max(1)))
        .enumerate()
        .try_for_each(|(i, (d, s))| {
            for (k, (d, &c)) in d.iter_mut().zip(at).enumerate() {
                *d = round_checked(s[c], mode).ok_or(F32Declined::OutOfRange {
                    row: p0 + i,
                    col: k,
                    value: s[c],
                })?;
            }
            Ok(())
        })
}

/// One block of f64 rows `[q0, q1)` of the packed triangle (the pair-screened
/// layout is rounded as it is filled, without an f64 block).
fn f64_rows(
    (op, obs, dfbs): (Operator, &PreparedBasis, &PreparedBasis),
    (q0, q1): (usize, usize),
    phases: &mut PhaseAccumulator,
) -> Result<Array2<f64>, FerricError> {
    let nao = obs.nbasis();
    let t = phases.begin("block fill (unpacked)");
    let blk = crate::threeindex::eri3_block_screened(op, obs, dfbs, q0, q1, None)?;
    phases.stop(t);
    let pair = packed_len(nao);
    let t = phases.begin("block alloc (zeroed)");
    let mut out = Array2::<f64>::zeros((q1 - q0, pair));
    phases.stop(t);
    let t = phases.begin("block pack");
    let dst = out
        .as_slice_mut()
        .ok_or_else(|| FerricError::General("packed rows not contiguous".into()))?;
    pack_lower_triangle(&blk.view(), nao, dst);
    phases.stop(t);
    Ok(out)
}

impl ThreeIndexSource {
    /// Would `budget_bytes`, with `pool_free` bytes left in the shared pool
    /// (`usize::MAX`: the budget alone decides), hold the f32 tensor of a band
    /// of `rows` aux functions? The fit check of [`Self::build_ri_j_f32`].
    pub fn ri_j_f32_fits(
        nao: usize,
        rows: usize,
        screen: Option<&PairScreen>,
        (budget_bytes, pool_free): (usize, usize),
    ) -> bool {
        let cols = screen.map_or(packed_len(nao), |s| s.ncols());
        let scratch_row = match screen {
            None => nao.saturating_mul(nao).saturating_mul(8),
            Some(_) => cols.saturating_mul(8),
        };
        let tensor = Self::ri_j_f32_bytes(rows, cols);
        tensor <= pool_free && f32_fits(tensor, rows, scratch_row, budget_bytes).is_ok()
    }

    /// Bytes of an f32 tensor of `band` rows and `cols` stored columns.
    pub fn ri_j_f32_bytes(band: usize, cols: usize) -> usize {
        band.saturating_mul(cols).saturating_mul(4)
    }

    /// Build the band `[band_p0, band_p1)` directly as the f32 RI-J tier:
    /// the packed triangle (`screen` None), computed in f64 one block at a time
    /// and rounded by `rounding` (the f64 tensor is never whole in memory, so
    /// the peak is the f32 tensor plus one f64 block), or `screen`'s kept
    /// pairs, each integral rounded as the fill computes it (no f64 block).
    ///
    /// Every stored value is the rounding of the value the matching f64 tier
    /// stores (same engine calls: `eri3_block_screened(.., None)` for the packed
    /// layout, `fill_eri3_pairs` for the kept pairs), so it is bit-identical to
    /// rounding that tier's tensor.
    ///
    /// `Ok(Err(why))` when not taken: a `disk`/`direct` policy, a tensor that
    /// does not fit the budget or the pool, or a value beyond `f32::MAX`.
    pub fn build_ri_j_f32(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        budget_bytes: usize,
        band: (usize, usize),
        screen: Option<Arc<PairScreen>>,
        rounding: F32Rounding,
    ) -> Result<F32Outcome<Self>, FerricError> {
        Self::build_ri_j_f32_voted(
            op,
            (obs, dfbs),
            budget_bytes,
            band,
            screen,
            rounding,
            &local_f32_vote,
        )
    }

    /// [`Self::build_ri_j_f32`] for one band of a tensor whose bands several
    /// ranks hold: the fit (before anything is charged or built) and the
    /// f32 range of the built band (before it is kept) are each agreed with
    /// `vote`, so every rank stores its band at one precision.
    pub fn build_ri_j_f32_voted(
        op: Operator,
        (obs, dfbs): (&PreparedBasis, &PreparedBasis),
        budget_bytes: usize,
        (band_p0, band_p1): (usize, usize),
        screen: Option<Arc<PairScreen>>,
        rounding: F32Rounding,
        vote: F32Vote<'_>,
    ) -> Result<F32Outcome<Self>, FerricError> {
        let policy = jk_storage();
        // `split` stores a J tensor only where Split-RI-J cannot run (it is then
        // placed as under `auto`), so it takes the f32 tier the same way.
        if !matches!(
            policy,
            JkStorage::Auto | JkStorage::Memory | JkStorage::Split
        ) {
            return Ok(Err(F32Declined::Policy(policy)));
        }
        // A band that fails the check still takes the fit vote (voting
        // "failed") before it returns its error, so no rank is left in it.
        let checked = pair_screen::check_band(dfbs, (band_p0, band_p1));
        let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
        let rows = band_p1.saturating_sub(band_p0);
        let cols = screen.as_ref().map_or(packed_len(nao), |s| s.ncols());
        let bytes = Self::ri_j_f32_bytes(rows, cols);
        // The f64 block: an unpacked eri3 block (rows × n²) for the packed
        // layout, the compressed rows (rows × ncols) for the kept pairs.
        let scratch_row = match &screen {
            None => nao.saturating_mul(nao).saturating_mul(8),
            Some(_) => cols.saturating_mul(8),
        };
        let mut held = None;
        let fit = checked.map(|()| -> F32Outcome<()> {
            f32_fits(bytes, rows, scratch_row, budget_bytes)?;
            held = Some(admit_f32(screen.is_some(), bytes)?);
            Ok(())
        });
        if let Err(why) = voted(vote, fit, F32Declined::OtherRank)? {
            return Ok(Err(why));
        }
        let _charge =
            held.ok_or_else(|| FerricError::General("f32 RI-J: admitted without a charge".into()))?;
        let step = block_rows(bytes, scratch_row, budget_bytes, rows);
        if super::ooc_trace() {
            eprintln!(
                "[OOC build] jk_storage={policy} nao={nao} band=[{band_p0},{band_p1}) budget={:.2}GB \
                 -> InCoreF32 ({cols} columns{}, {:.2}GB, build block {step} rows)",
                budget_bytes as f64 / 1e9,
                if screen.is_some() { ", pair-screened" } else { "" },
                bytes as f64 / 1e9,
            );
        }
        // Sub-stages of the build, one table under FERRIC_TIMING.
        let mut phases = PhaseAccumulator::new().report_on_drop("RI-J f32 tensor build");
        let t = phases.begin("f32 tensor alloc (zeroed)");
        let mut data = Array2::<f32>::zeros((rows, cols));
        phases.stop(t);
        let edges = shell_aligned_edges(dfbs.shell_offsets(), (band_p0, band_p1), step);
        let ranged = (|| -> Result<F32Outcome<()>, FerricError> {
            // The kept pairs are rounded as they are computed: no f64 block
            // (its zeroed allocation, second pass and page faults cost more
            // than the rounding), one parallel region over the whole band.
            if let Some(s) = screen.as_deref() {
                let t = phases.begin("fill and round (kept pairs)");
                let dst = data
                    .as_slice_mut()
                    .ok_or_else(|| FerricError::General("f32 rows not contiguous".into()))?;
                let refused = pair_screen::fill_eri3_pairs_with(
                    op,
                    (obs, dfbs),
                    (band_p0, band_p1),
                    s,
                    dst,
                    |x| round_checked(x, rounding),
                )?;
                phases.stop(t);
                return Ok(match refused {
                    None => Ok(()),
                    Some(r) => Err(F32Declined::OutOfRange {
                        row: r.row,
                        col: r.col,
                        value: r.value,
                    }),
                });
            }
            for (q0, q1) in edges {
                let blk = f64_rows((op, obs, dfbs), (q0, q1), &mut phases)?;
                let t = phases.begin("round to f32");
                let src = blk
                    .as_slice()
                    .ok_or_else(|| FerricError::General("f64 rows not contiguous".into()))?;
                let dst = data
                    .slice_mut(ndarray::s![q0 - band_p0..q1 - band_p0, ..])
                    .into_slice()
                    .ok_or_else(|| FerricError::General("f32 rows not contiguous".into()))?;
                if let Err(why) = round_rows(src, dst, cols, q0, rounding) {
                    return Ok(Err(why));
                }
                phases.stop(t);
                let t = phases.begin("block free");
                drop(blk);
                phases.stop(t);
            }
            Ok(Ok(()))
        })();
        if let Err(why) = voted(vote, ranged, F32Declined::OtherRankOutOfRange)? {
            return Ok(Err(why));
        }
        Ok(Ok(Self {
            naux,
            nao,
            block_naux: rows.max(1),
            band_p0,
            band_p1,
            backend: Backend::InCoreF32 { data, screen },
            _charge,
        }))
    }

    /// Convert this (f64) source into the f32 RI-J tier: the pair-screened tier
    /// keeps its columns, every other tier becomes the packed triangle (an
    /// unpacked tensor is packed, a spilled or recomputed one streamed once). An
    /// f32 source is returned as it is.
    ///
    /// Used where the raw tensor was built in f64 for another consumer first
    /// (the shared RI-JK path, where DF-K dresses it). It converts when the f32
    /// tensor plus this f64 tensor's resident bytes fit the budget (the caller
    /// passes the budget left beside anything else it holds, such as the
    /// dressed DF-K band) and the pool holds the f32 tensor.
    /// Returns the source (the f32 one, or this one unchanged) and, when
    /// it was not converted, why. On success the f64 tensor and its charge are
    /// dropped.
    pub fn into_ri_j_f32(
        self,
        budget_bytes: usize,
        rounding: F32Rounding,
    ) -> Result<(Self, Option<F32Declined>), FerricError> {
        self.into_ri_j_f32_beside((budget_bytes, 0), rounding)
    }

    /// The f64 bytes a raw tensor of this shape holds in core when placed by
    /// the budget alone, `beside_bytes` held next to it (the placement of
    /// `build_for_jk_beside` and `dress_first_wanted` without their pool
    /// checks): unpacked when it and the band beside it fit, else packed when
    /// that fits beside the band, else none (dress-first, spilled or
    /// recomputed). The pool can only push the real placement down this
    /// list, so this bounds the resident tensor and depends on the shapes and
    /// the budget only. A pair-screened tensor counts its own bytes.
    fn budget_placed_f64_bytes(&self, budget_bytes: usize, beside_bytes: usize) -> usize {
        if let Some(bytes) = match &self.backend {
            Backend::InCorePairScreened { data, .. } => Some(data.len().saturating_mul(8)),
            Backend::InCoreF32 { .. } | Backend::RoundedF32(_) => Some(0),
            _ => None,
        } {
            return bytes;
        }
        let (rows, nao) = (self.band_naux(), self.nao);
        let full = rows
            .saturating_mul(nao)
            .saturating_mul(nao)
            .saturating_mul(8);
        let packed = rows.saturating_mul(packed_len(nao)).saturating_mul(8);
        let head = nao
            .saturating_mul(nao)
            .saturating_mul(8)
            .saturating_mul(PACKED_MIN_SCRATCH_ROWS)
            .min(PACKED_SCRATCH_CAP_BYTES);
        if full.saturating_add(beside_bytes) <= budget_bytes {
            full
        } else if packed.saturating_add(head) <= budget_bytes
            // a raw tensor that does not fit beside the dressed band is not
            // held (dress-first, or spilled)
            && (beside_bytes == 0 || packed.saturating_add(beside_bytes) <= budget_bytes)
        {
            packed
        } else {
            // Not held. The buffers a conversion streams it through are
            // soft-charged by `for_each_packed_block` and sized by the
            // source's own block, so they are not counted here (a follow-up).
            0
        }
    }

    /// [`Self::into_ri_j_f32`] with `beside_bytes` already held next to the
    /// tensor (the dressed DF-K band of a shared RI-JK set-up). The decision
    /// counts the f32 tensor, the f64 tensor at its budget-only placement
    /// (`budget_placed_f64_bytes`) and the bytes beside, against
    /// `budget_bytes`, then what the pool has free. A decline for either is
    /// [`F32Declined::is_placement`]: it moves the rows, not their precision.
    pub fn into_ri_j_f32_beside(
        self,
        budget_bytes: (usize, usize),
        rounding: F32Rounding,
    ) -> Result<(Self, Option<F32Declined>), FerricError> {
        self.into_ri_j_f32_beside_voted(budget_bytes, rounding, &local_f32_vote)
    }

    /// [`Self::into_ri_j_f32_beside`] for one band of a tensor whose bands
    /// several ranks hold: the fit (before the f32 tensor is charged) and
    /// the f32 range of the converted band (before this f64 band is dropped)
    /// are each agreed with `vote`, so every rank keeps its band at one
    /// precision. A band that is f32 already, or a `disk`/`direct` policy,
    /// takes no vote: both are the same on every rank.
    pub fn into_ri_j_f32_beside_voted(
        mut self,
        (budget_bytes, beside_bytes): (usize, usize),
        rounding: F32Rounding,
        vote: F32Vote<'_>,
    ) -> Result<(Self, Option<F32Declined>), FerricError> {
        if self.is_ri_j_f32() {
            return Ok((self, None));
        }
        let policy = jk_storage();
        // `split` stores a J tensor only where Split-RI-J cannot run (it is then
        // placed as under `auto`), so it takes the f32 tier the same way.
        if !matches!(
            policy,
            JkStorage::Auto | JkStorage::Memory | JkStorage::Split
        ) {
            return Ok((self, Some(F32Declined::Policy(policy))));
        }
        let (rows, nao, p0) = (self.band_naux(), self.nao, self.band_p0);
        let screen = match &self.backend {
            Backend::InCorePairScreened { screen, .. } => Some(Arc::clone(screen)),
            _ => None,
        };
        let cols = screen.as_ref().map_or(packed_len(nao), |s| s.ncols());
        let bytes = Self::ri_j_f32_bytes(rows, cols);
        // The conversion holds this f64 tensor beside the new f32 one until it
        // returns, so both count, at the placement the budget alone gives.
        let need = bytes
            .saturating_add(self.budget_placed_f64_bytes(budget_bytes, beside_bytes))
            .saturating_add(beside_bytes);
        let mut held = None;
        let fits = if need > budget_bytes {
            Err(F32Declined::DoesNotFit {
                need,
                budget: budget_bytes,
            })
        } else {
            admit_f32(screen.is_some(), bytes).map(|c| held = Some(c))
        };
        if let Err(declined) = voted(vote, Ok(fits), F32Declined::OtherRank)? {
            return Ok((self, Some(declined)));
        }
        let charge =
            held.ok_or_else(|| FerricError::General("f32 RI-J: admitted without a charge".into()))?;
        enum Kind {
            InMemory,
            Stream,
        }
        let kind = match &self.backend {
            Backend::InCorePairScreened { .. } | Backend::InCore(_) => Kind::InMemory,
            _ => Kind::Stream,
        };
        let mut data = Array2::<f32>::zeros((rows, cols));
        let filled = (|| -> Result<F32Outcome<()>, FerricError> {
            let dst = data
                .as_slice_mut()
                .ok_or_else(|| FerricError::General("f32 rows not contiguous".into()))?;
            Ok(if matches!(kind, Kind::Stream) {
                let mut why: Option<F32Declined> = None;
                let streamed = self.for_each_packed_block(1, |blk| {
                    let std = blk.data.as_standard_layout();
                    let src = std.as_slice().ok_or_else(|| {
                        FerricError::General("packed block not contiguous".into())
                    })?;
                    let l0 = blk.p0 - p0;
                    let d = &mut dst[l0 * cols..l0 * cols + src.len()];
                    if let Err(w) = round_rows(src, d, cols, blk.p0, rounding) {
                        why = Some(w);
                        return Err(FerricError::General("f32 range".into()));
                    }
                    Ok(())
                });
                match (why, streamed) {
                    (Some(w), _) => Err(w),
                    (None, Err(e)) => return Err(e),
                    (None, Ok(())) => Ok(()),
                }
            } else {
                match &self.backend {
                    Backend::InCorePairScreened { data: d64, .. } => {
                        let std = d64.as_standard_layout();
                        let src = std.as_slice().ok_or_else(|| {
                            FerricError::General("pair rows not contiguous".into())
                        })?;
                        round_rows(src, dst, cols, p0, rounding)
                    }
                    Backend::InCore(eri) => {
                        // Pack one aux row at a time (no second f64 tensor).
                        let mut out = Ok(());
                        let mut row = vec![0.0f64; cols];
                        for i in 0..rows {
                            let one = eri.slice(ndarray::s![i..i + 1, .., ..]);
                            pack_lower_triangle(&one, nao, &mut row);
                            let d = &mut dst[i * cols..(i + 1) * cols];
                            if let Err(why) = round_rows(&row, d, cols, p0 + i, rounding) {
                                out = Err(why);
                                break;
                            }
                        }
                        out
                    }
                    _ => unreachable!("kind is read from the backend above"),
                }
            })
        })();
        if let Err(why) = voted(vote, filled, F32Declined::OtherRankOutOfRange)? {
            drop(charge);
            return Ok((self, Some(why)));
        }
        let me = Self {
            naux: self.naux,
            nao,
            block_naux: rows.max(1),
            band_p0: self.band_p0,
            band_p1: self.band_p1,
            backend: Backend::InCoreF32 { data, screen },
            _charge: charge,
        };
        drop(self);
        Ok((me, None))
    }

    /// The f32 RI-J tensor held in memory, `(band_naux, cols)`, and its pair screen (`None`: the
    /// packed triangle in `(μ, ν ≤ μ)` row-major order); `None` unless this
    /// source holds one. Rows are band-local.
    pub fn ri_j_f32(&self) -> Option<(ArrayView2<'_, f32>, Option<&PairScreen>)> {
        match &self.backend {
            Backend::InCoreF32 { data, screen } => Some((data.view(), screen.as_deref())),
            _ => None,
        }
    }

    /// Does this source serve the f32 RI-J values, from the f32 tensor or by
    /// rounding an f64 source as it is read?
    pub fn is_ri_j_f32(&self) -> bool {
        matches!(
            self.backend,
            Backend::InCoreF32 { .. } | Backend::RoundedF32(_)
        )
    }

    /// The pair screen whose kept columns an f32 source serves; `None` for the
    /// packed triangle (and for a source that is not f32).
    pub fn ri_j_f32_screen(&self) -> Option<&PairScreen> {
        match &self.backend {
            Backend::InCoreF32 { screen, .. } => screen.as_deref(),
            Backend::RoundedF32(s) => s.screen.as_deref(),
            _ => None,
        }
    }

    /// This f64 source as the f32 RI-J tier without an f32 tensor: every read
    /// ([`Self::for_each_ri_j_f32_block`]) rounds its rows by `rounding` and
    /// hands out `screen`'s kept columns (`None`: the packed triangle; a
    /// pair-screened source keeps its own). The values are those
    /// [`Self::build_ri_j_f32`] stores, bit for bit, so memory may pick
    /// between the two. An f32 source is returned as it is.
    pub fn read_as_ri_j_f32(self, screen: Option<Arc<PairScreen>>, rounding: F32Rounding) -> Self {
        if self.is_ri_j_f32() {
            return self;
        }
        let nao = self.nao;
        let (screen, at) = match &self.backend {
            Backend::InCorePairScreened { screen, .. } => (Some(Arc::clone(screen)), None),
            backend => {
                let dense = matches!(backend, Backend::InCore(_));
                let at = |&(mu, nu): &(u32, u32)| {
                    let (mu, nu) = (mu as usize, nu as usize);
                    if dense {
                        mu * nao + nu
                    } else {
                        packed_len(mu) + nu
                    }
                };
                let at = match &screen {
                    Some(s) => Some(s.cols().iter().map(at).collect()),
                    None if dense => Some(packed_cols(nao).iter().map(at).collect()),
                    None => None,
                };
                (screen, at)
            }
        };
        Self {
            naux: self.naux,
            nao,
            block_naux: self.block_naux,
            band_p0: self.band_p0,
            band_p1: self.band_p1,
            backend: Backend::RoundedF32(Box::new(RoundedStream {
                source: self,
                screen,
                at,
                rounding,
            })),
            _charge: Reservation::inert("RI-J f32 values read from an f64 source"),
        }
    }

    /// Run `f(p0, rows)` over the band's f32 rows in ascending order: `rows` is
    /// row-major, one row per aux function from GLOBAL index `p0`, one value
    /// per stored column ([`Self::ri_j_f32_screen`]). Every block but the last
    /// has a multiple of `align` rows, so a consumer that folds fixed
    /// `align`-row chunks sees the same chunks whichever tier serves them.
    pub fn for_each_ri_j_f32_block(
        &mut self,
        align: usize,
        mut f: impl FnMut(usize, &[f32]) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let p0 = self.band_p0;
        match &mut self.backend {
            Backend::InCoreF32 { data, .. } => f(
                p0,
                data.as_slice()
                    .ok_or_else(|| FerricError::General("f32 rows not contiguous".into()))?,
            ),
            Backend::RoundedF32(s) => s.for_each_block(align.max(1), f),
            _ => Err(FerricError::General(
                "the RI-J source does not serve f32 rows".into(),
            )),
        }
    }

    /// Bytes this source's shared-pool charge holds (0 when no pool is
    /// installed: the charge is then inert).
    pub fn charged_bytes(&self) -> usize {
        match &self.backend {
            Backend::RoundedF32(s) => s.source.charged_bytes(),
            _ => self._charge.bytes(),
        }
    }

    /// Bytes of the tensor itself resident in this source (4 per element for
    /// the f32 tier, 8 for the f64 in-core tiers, 0 for spill and recompute).
    pub fn resident_tensor_bytes(&self) -> usize {
        self.tensor_resident_bytes()
    }

    /// The stored rows as f64 `(band_naux, cols)` and their `(μ, ν)` columns:
    /// the f32 tier upcast exactly, the pair-screened tier as stored, every other
    /// tier as its packed triangle. Test hook.
    #[doc(hidden)]
    pub fn stored_rows_f64_for_test(
        &mut self,
    ) -> Result<(Array2<f64>, Vec<(u32, u32)>), FerricError> {
        let (rows, nao, p0) = (self.band_naux(), self.nao, self.band_p0);
        if self.is_ri_j_f32() {
            let cols = self
                .ri_j_f32_screen()
                .map_or_else(|| packed_cols(nao), |s| s.cols().to_vec());
            let mut out = Vec::with_capacity(rows * cols.len());
            self.for_each_ri_j_f32_block(1, |_, x| {
                out.extend(x.iter().map(|&v| f64::from(v)));
                Ok(())
            })?;
            let out = Array2::from_shape_vec((rows, cols.len()), out)
                .map_err(|e| FerricError::General(format!("f32 rows: {e}")))?;
            return Ok((out, cols));
        }
        match &self.backend {
            Backend::InCorePairScreened { data, screen } => {
                return Ok((data.clone(), screen.cols().to_vec()));
            }
            Backend::InCore(eri) => {
                let pair = packed_len(nao);
                let mut out = Array2::<f64>::zeros((rows, pair));
                let dst = out
                    .as_slice_mut()
                    .ok_or_else(|| FerricError::General("packed rows not contiguous".into()))?;
                pack_lower_triangle(&eri.view(), nao, dst);
                return Ok((out, packed_cols(nao)));
            }
            _ => {}
        }
        let mut out = Array2::<f64>::zeros((rows, packed_len(nao)));
        self.for_each_packed_block(1, |blk| {
            let l0 = blk.p0 - p0;
            out.slice_mut(ndarray::s![l0..l0 + blk.data.nrows(), ..])
                .assign(&blk.data);
            Ok(())
        })?;
        Ok((out, packed_cols(nao)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A build block the budget allows one row of says so; the width itself
    /// is unchanged by the report (capped at the band, floored at one row).
    #[test]
    fn an_f32_build_block_collapsed_to_one_row_is_reported() {
        assert_eq!(block_rows(1000, 100, 1500, 3), 3);
        assert_eq!(block_rows(1000, 100, 1050, 10), 1);
        assert!(ferric_core::memory::width_collapse_was_reported(
            "f32 RI-J build block"
        ));
    }

    /// The f32/f64 choice of a conversion reads the shapes, the budget and the
    /// figure beside it, never the tier the raw tensor happens to be in (which
    /// also reads the pool): an in-core and a spilled raw tensor of one shape
    /// get the same decision at every budget, with and without a band beside.
    #[test]
    fn conversion_decision_does_not_depend_on_the_raw_tier() {
        use ferric_core::{basis, mol::Molecule};
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let (naux, nao) = (dfbs.nbasis(), obs.nbasis());
        let full = naux * nao * nao * 8;
        let resident = || ThreeIndexSource::build(op, &obs, &dfbs, 1 << 40).unwrap();
        let spilled = || ThreeIndexSource::build(op, &obs, &dfbs, full / 8).unwrap();
        assert!(resident().is_resident());
        assert!(!spilled().is_resident());
        let f32_bytes = ThreeIndexSource::ri_j_f32_bytes(naux, packed_len(nao));
        let band = full / 3;
        for beside in [0, band] {
            for budget in [
                f32_bytes,
                f32_bytes + full / 2,
                f32_bytes + full + beside,
                2 * full + beside,
                1 << 40,
            ] {
                let decide = |src: ThreeIndexSource| {
                    src.into_ri_j_f32_beside((budget, beside), F32Rounding::Nearest)
                        .unwrap()
                        .1
                        .is_some()
                };
                assert_eq!(
                    decide(resident()),
                    decide(spilled()),
                    "budget {budget}, beside {beside}"
                );
            }
        }
    }

    /// A hydrogen chain whose far pairs the RI-J screen drops, its aux basis,
    /// and the screen.
    fn screened_chain() -> (PreparedBasis, PreparedBasis, PairScreen) {
        use ferric_core::{basis, mol::Molecule};
        let xyz: String = (0..8)
            .map(|i| {
                format!(
                    "H 0 0 {:.2}\nH 0 0.74 {:.2}\n",
                    4.0 * i as f64,
                    4.0 * i as f64
                )
            })
            .collect();
        let mol = Molecule::parse_xyz(&format!("16\n\n{xyz}"), 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
        let dfbs =
            PreparedBasis::new(&mol, &basis::bundled("def2-universal-jkfit").unwrap()).unwrap();
        let op = Operator::coulomb();
        let v = crate::threeindex::coulomb_metric_2c(op, &dfbs).unwrap();
        let q = pair_screen::aux_schwarz_max(&v);
        let screen = PairScreen::schwarz(op, &obs, q, 1e-8).unwrap();
        assert!(
            screen.ncols() < screen.total_pairs(),
            "the screen drops pairs"
        );
        (obs, dfbs, screen)
    }

    /// The pair-screened f32 tier holds exactly the rounding, in its mode, of
    /// every value of the f64 pair-screened fill, over a band that cuts aux
    /// shells at both ends. Catches: the rounding mode not reaching the fill,
    /// a value stored at the wrong row or column, a row left unfilled.
    #[test]
    fn screened_f32_tier_is_the_rounding_of_the_f64_fill() {
        let (obs, dfbs, screen) = screened_chain();
        let op = Operator::coulomb();
        let band = (1, dfbs.nbasis() - 2);
        let mut want = Array2::<f64>::zeros((band.1 - band.0, screen.ncols()));
        pair_screen::fill_eri3_pairs(op, &obs, &dfbs, band, &screen, &mut want).unwrap();
        assert!(want.iter().all(|x| x.is_finite()) && want.iter().any(|&x| x != 0.0));
        let screen = Arc::new(screen);
        for mode in [F32Rounding::Nearest, F32Rounding::TowardZero] {
            let src = ThreeIndexSource::build_ri_j_f32(
                op,
                &obs,
                &dfbs,
                1 << 40,
                band,
                Some(Arc::clone(&screen)),
                mode,
            )
            .unwrap()
            .unwrap();
            let (got, held) = src.ri_j_f32().unwrap();
            assert_eq!(held.map(PairScreen::ncols), Some(screen.ncols()));
            assert_eq!(got.dim(), want.dim());
            for ((r, c), &g) in got.indexed_iter() {
                let w = mode.round(want[(r, c)]);
                assert_eq!(g.to_bits(), w.to_bits(), "{mode:?} B[{r}, {c}]");
            }
        }
    }

    /// The rows an f64 source serves through the f32 rounding are the f32
    /// tensor's, bit for bit, from every tier the source can be in and with
    /// or without a screen, over a band that cuts aux shells; and every block
    /// but the last holds whole `align`-row chunks. Catches: a column gathered
    /// from the wrong place (the screen's order is not the triangle's), the
    /// rounding mode not applied, a tier that computes other values.
    #[test]
    fn rows_rounded_on_reading_are_the_f32_tensor() {
        let (obs, dfbs, screen) = screened_chain();
        let op = Operator::coulomb();
        let nao = obs.nbasis();
        let (p0, p1) = (1, dfbs.nbasis() - 2);
        assert!(
            screen.cols() != packed_cols(nao).as_slice(),
            "the screen keeps the triangle: vacuous gather"
        );
        let row = nao * nao * 8;
        // Dense in core; packed in core; spilled.
        let packed = (p1 - p0) * packed_len(nao) * 8;
        let budgets = [1usize << 40, packed + 64 * row, 40 * row];
        for screen in [None, Some(Arc::new(screen))] {
            for mode in [F32Rounding::Nearest, F32Rounding::TowardZero] {
                let held = ThreeIndexSource::build_ri_j_f32(
                    op,
                    &obs,
                    &dfbs,
                    1 << 40,
                    (p0, p1),
                    screen.clone(),
                    mode,
                )
                .unwrap()
                .unwrap();
                let (want, _) = held.ri_j_f32().unwrap();
                let cols = want.ncols();
                let mut tiers = std::collections::HashSet::new();
                for budget in budgets {
                    let raw =
                        ThreeIndexSource::build_band(op, &obs, &dfbs, budget, p0, p1).unwrap();
                    tiers.insert(if raw.is_incore() {
                        "dense"
                    } else if raw.is_packed_incore_for_test() {
                        "packed"
                    } else {
                        "streamed"
                    });
                    let mut src = raw.read_as_ri_j_f32(screen.clone(), mode);
                    assert!(src.is_ri_j_f32() && src.ri_j_f32().is_none());
                    let (align, mut next) = (7, p0);
                    src.for_each_ri_j_f32_block(align, |q0, x| {
                        assert_eq!(q0, next);
                        let b = x.len() / cols;
                        assert!(b % align == 0 || q0 + b == p1, "a split chunk");
                        for (r, got) in x.chunks_exact(cols).enumerate() {
                            for (k, g) in got.iter().enumerate() {
                                let w = want[(q0 - p0 + r, k)];
                                assert_eq!(g.to_bits(), w.to_bits(), "B[{}, {k}]", q0 + r);
                            }
                        }
                        next = q0 + b;
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(next, p1, "rows missing");
                }
                assert_eq!(tiers.len(), 3, "tiers covered: {tiers:?}");
            }
        }
    }

    /// A value the store refuses stops the fill and is reported with its
    /// global aux row and stored column. Catches: a refusal reported at the
    /// band-local row, at the wrong column, or not at all.
    #[test]
    fn a_refused_value_is_reported_where_it_is() {
        let (obs, dfbs, screen) = screened_chain();
        let op = Operator::coulomb();
        let band = (2, dfbs.nbasis());
        let mut f64s = Array2::<f64>::zeros((band.1 - band.0, screen.ncols()));
        pair_screen::fill_eri3_pairs(op, &obs, &dfbs, band, &screen, &mut f64s).unwrap();
        let cut = f64s.iter().fold(0.0_f64, |m, x| m.max(x.abs())) * 0.5;
        let mut out = vec![0.0f64; f64s.len()];
        let refused =
            pair_screen::fill_eri3_pairs_with(op, (&obs, &dfbs), band, &screen, &mut out, |x| {
                (x.abs() < cut).then_some(x)
            })
            .unwrap()
            .expect("a value above the cut is refused");
        assert!(refused.value.abs() >= cut);
        assert_eq!(refused.value, f64s[(refused.row - band.0, refused.col)]);
    }

    /// Catches: a toward-zero mutant that rounds the wrong way for negative
    /// values, and a nearest mode that is not `as f32`.
    #[test]
    fn rounding_modes() {
        for x in [
            1.0 / 3.0,
            -1.0 / 3.0,
            2.0f64.powi(-140) / 3.0,
            1e30 / 7.0,
            0.0,
            -0.0,
        ] {
            let n = F32Rounding::Nearest.round(x);
            assert_eq!(n.to_bits(), (x as f32).to_bits());
            let t = F32Rounding::TowardZero.round(x);
            assert!(
                f64::from(t).abs() <= x.abs(),
                "{x:e}: toward zero went outward"
            );
            assert!(
                t.to_bits() == n.to_bits() || t.to_bits() + 1 == n.to_bits(),
                "{x:e}"
            );
            // Contract of nearest: |x̂ − x| ≤ u32|x| + η.
            let err = (f64::from(n) - x).abs();
            assert!(err <= 2f64.powi(-24) * x.abs() + F32_UNDERFLOW_ABS, "{x:e}");
        }
        assert_eq!(F32_UNDERFLOW_ABS, 2f64.powi(-150));
    }

    /// Catches: a range check that lets a finite value become infinity.
    #[test]
    fn overflow_is_refused_with_its_index() {
        let src = [1.0, f64::from(f32::MAX) * 2.0, 3.0];
        let mut dst = [0.0f32; 3];
        assert_eq!(round_into(&src, &mut dst, F32Rounding::Nearest), Err(1));
    }

    /// Catches: edges that miss a row, overlap, or cut inside an aux shell.
    #[test]
    fn shell_aligned_edges_cover_the_band_at_shell_cuts() {
        let offsets = [0usize, 3, 4, 9, 10, 15];
        for (band, step) in [
            ((0usize, 20usize), 4usize),
            ((2, 12), 1),
            ((0, 20), 100),
            ((5, 5), 3),
        ] {
            let e = shell_aligned_edges(&offsets, band, step);
            let mut at = band.0;
            for &(q0, q1) in &e {
                assert_eq!(q0, at);
                assert!(q1 > q0);
                assert!(
                    q1 == band.1 || offsets.contains(&q1),
                    "{band:?} cut at {q1}"
                );
                at = q1;
            }
            assert_eq!(at, band.1.max(band.0));
        }
    }
}
