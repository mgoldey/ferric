//! The dRPA ring and its second-order term in imaginary time from fit coefficients, with no
//! solve: the long range of `rs-mp2-rpa` in its small set, and the full range
//! ([`crate::imaginary_time`]).
//! Derivation: `book/src/26-rs-mp2-rpa/10-imaginary-time.md`.
//!
//! With the coefficients `c_j` of the Boys-localized occupieds (rows: the functions of the fit
//! domain of `j`, columns: virtuals), `d/(d² + ω²) ≈ Σ_k g_k(ω) exp(-d τ_k)` over the
//! excitation energies `d = ε_a − ε_i` ([`crate::time_quadrature`]) turns the response function
//! into a sum of positive ones,
//!
//! `χ(τ) = 4 Σ_i Y_i Y_iᵀ`, `Y_i = Σ_j O_ij c_j exp(-(ε_a − μ) τ/2)`,
//! `O = exp((F − μ) τ/2)` in the localized occupieds, times a fade of the distance of the two
//! centres (the propagator window),
//!
//! `χ(iω) = Σ_k g_k(ω) χ(τ_k)`. `Y_i` holds the aux functions of the domains of the orbitals `j`
//! within the fade only; one symmetric rank-k product per orbital and time adds its part. Then
//! `χ = 4 W T Wᵀ` with `W = F V` of the metric factor, and the energy is that of the
//! eigenvalues of `χ`, as in the dense route. Everything is real.

use crate::config::QuadratureConfig;
use crate::lr_local_fit::{with_local_fit, FitOf, LrLocalFit};
use crate::quadrature::{grid_of_reference, FrequencyGrid};
use crate::sternheimer::syrk_upper_one_call;
use crate::time_quadrature::{time_grid_to, TimeGrid};
use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::linalg::gemm;
use ferric_core::linalg::{eigh_dc, eigvalsh_dc, Uplo};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpaces;
use ferric_core::units::ANGSTROM_TO_BOHR;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_mp2::cutoff::smoothstep;
use ferric_mp2::local_fit_factor::OccupiedCoefficients;
use ferric_scf::ScfResult;
use ndarray::{s, Array1, Array2, ArrayView2, ArrayViewMut2};

/// The local response: the fade of the occupied propagator (Å).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LrLocalResponse {
    /// `(inner, outer)` over which `exp((F − μ) τ/2)_ij` fades with the distance of the centres
    /// of `i` and `j`.
    pub propagator: (f64, f64),
}

impl Default for LrLocalResponse {
    fn default() -> Self {
        Self {
            propagator: (8.0, 10.0),
        }
    }
}

impl LrLocalResponse {
    /// The window with `0 < inner < outer`.
    pub fn validate(&self) -> Result<(), FerricError> {
        let (a, b) = self.propagator;
        if !(a.is_finite() && b.is_finite() && 0.0 < a && a < b) {
            return Err(FerricError::General(format!(
                "lr_propagator window ({a}, {b}) A: need 0 < inner < outer"
            )));
        }
        Ok(())
    }
}

/// `1` up to `inner`, `0` from `outer` on, `1 − smoothstep` between (Bohr).
fn fade(r: f64, (inner, outer): (f64, f64)) -> f64 {
    1.0 - smoothstep((r - inner) / (outer - inner))
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// What the response reads.
pub struct ResponseData<'a> {
    /// Fit coefficients of the localized occupieds, aux functions of the small set.
    pub coefficients: &'a dyn OccupiedCoefficients,
    /// `F V`: rows of the factor, columns the aux functions.
    pub dress: ArrayView2<'a, f64>,
    /// Fock matrix in the localized occupieds.
    pub f_oo: ArrayView2<'a, f64>,
    /// Virtual orbital energies.
    pub eps_vir: &'a [f64],
    /// Centres of the occupieds (Bohr).
    pub occupied_centres: &'a [[f64; 3]],
    /// Kernel error the time grid aims at ([`crate::time_quadrature::time_grid_to`]).
    pub kernel_target: f64,
}

/// Counted work of one run, from the arrays and products actually made.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResponseCounts {
    /// Wall time of the response and the log-dets of all frequencies, s.
    pub seconds: f64,
    /// Floating-point operations of the products over all frequencies.
    pub flops: f64,
    /// Elements of the largest set one worker holds: the sums of all times, one orbital's `Y`
    /// and its product.
    pub largest_array: usize,
    /// Elements of the fit coefficients held (`Σ_i |D_i| · nv`).
    pub fit_elements: usize,
    /// Bytes the response holds in the global memory pool while the log-dets run: the segment
    /// coefficients, the propagators and the sums of all times; 0 without a pool.
    pub held_bytes: usize,
    /// Mean number of orbitals within the fade of an orbital.
    pub mean_neighbours: f64,
    /// Times of the exponential sum.
    pub times: usize,
    /// The error of the exponential sum of the kernel
    /// ([`crate::time_quadrature::TimeGrid::kernel_error`]): the largest relative error
    /// `|Δ| d`, with the error at each frequency multiplied by the weight of that frequency in
    /// the energy relative to the largest, so a frequency of little weight may have a larger
    /// error than this number.
    pub kernel_error: f64,
    /// Where the time went (see [`ResponseSplit`]).
    pub split: ResponseSplit,
}

impl ResponseCounts {
    /// The times and the error of their exponential sum, with what the error is.
    pub fn describe_grid(&self) -> String {
        format!(
            "{} times, kernel error {:.1e} (relative error of the kernel, each frequency scaled \
             by its weight in the energy)",
            self.times, self.kernel_error
        )
    }
}

/// Seconds of the stages of the response. `y`, `syrk` and `scatter` are summed over the workers
/// (CPU time of the stage), the others are wall time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ResponseSplit {
    pub grid: f64,
    pub propagators: f64,
    pub y: f64,
    pub syrk: f64,
    pub scatter: f64,
    pub merge: f64,
    pub logdet: f64,
}

/// The ring and its second-order term.
#[derive(Debug, Clone, Copy)]
pub struct LocalRing {
    /// Wall time of the fits and the factor before the response, s.
    pub setup_seconds: f64,
    pub ring: f64,
    pub second_order: f64,
    pub counts: ResponseCounts,
}

/// Orbitals one block of the products takes. A shape-only number: the sums, and so the bits, do
/// not depend on the thread count.
const ORBITALS_PER_BLOCK: usize = 16;

/// A run of consecutive aux functions that exactly the same orbitals are fitted on (an atom's
/// functions, as the domains are cut by distance of atoms).
struct Segment {
    start: usize,
    len: usize,
    /// Ranks of the orbitals whose domain holds it, ascending.
    orbitals: Vec<usize>,
}

/// A block of orbitals (ranks) and the segments any of them reaches.
struct Block {
    first: usize,
    last: usize,
    /// Ascending segment ids.
    segments: Vec<usize>,
}

/// The shape of the work: orbitals in rank order (neighbours along the molecule are neighbours
/// in rank, so that a block shares the segments it reaches), segments, reaches and blocks.
struct Plan {
    /// `order[rank]` is the orbital.
    order: Vec<usize>,
    /// `fade` of the centres, rank × rank.
    fades: Array2<f64>,
    segments: Vec<Segment>,
    /// Segment ids of the domain of each rank.
    domain: Vec<Vec<usize>>,
    /// Segment ids within the fade of each rank (union of the domains of its neighbours).
    reach: Vec<Vec<usize>>,
    /// Aux functions in `reach`.
    reach_len: Vec<usize>,
    blocks: Vec<Block>,
    /// Mean number of orbitals within the fade.
    mean_neighbours: f64,
}

/// Orbital indices sorted by position along the principal axis of the centres.
fn rank_order(centres: &[[f64; 3]]) -> Result<Vec<usize>, FerricError> {
    let no = centres.len();
    let mean: [f64; 3] =
        std::array::from_fn(|d| centres.iter().map(|c| c[d]).sum::<f64>() / no.max(1) as f64);
    let cov = Array2::from_shape_fn((3, 3), |(a, b)| {
        centres
            .iter()
            .map(|c| (c[a] - mean[a]) * (c[b] - mean[b]))
            .sum::<f64>()
    });
    let (_, z) = eigh_dc(&cov, Uplo::Upper)?;
    let axis = z.column(2);
    let along: Vec<f64> = centres
        .iter()
        .map(|c| (0..3).map(|d| (c[d] - mean[d]) * axis[d]).sum())
        .collect();
    let mut order: Vec<usize> = (0..no).collect();
    order.sort_by(|&a, &b| along[a].total_cmp(&along[b]).then(a.cmp(&b)));
    Ok(order)
}

/// The segments of the domains of `order`ed orbitals over `n` aux functions.
fn segments_of(c: &dyn OccupiedCoefficients, order: &[usize], n: usize) -> Vec<Segment> {
    let mut members = vec![Vec::<usize>::new(); n];
    for (rank, &j) in order.iter().enumerate() {
        for &p in c.functions(j) {
            members[p].push(rank);
        }
    }
    let mut segments: Vec<Segment> = Vec::new();
    for (p, orbitals) in members
        .into_iter()
        .enumerate()
        .filter(|(_, m)| !m.is_empty())
    {
        match segments.last_mut() {
            Some(s) if s.start + s.len == p && s.orbitals == orbitals => s.len += 1,
            _ => segments.push(Segment {
                start: p,
                len: 1,
                orbitals,
            }),
        }
    }
    segments
}

/// `window` is the fade of the propagator (Bohr); `None` keeps every pair of occupieds whole.
fn plan(data: &ResponseData<'_>, window: Option<(f64, f64)>) -> Result<Plan, FerricError> {
    let c = data.coefficients;
    let no = c.occupieds();
    let order = rank_order(data.occupied_centres)?;
    let centres: Vec<&[f64; 3]> = order.iter().map(|&j| &data.occupied_centres[j]).collect();
    let fades = Array2::from_shape_fn((no, no), |(a, b)| {
        window.map_or(1.0, |w| fade(distance(centres[a], centres[b]), w))
    });
    let segments = segments_of(c, &order, data.dress.ncols());
    let mut domain = vec![Vec::new(); no];
    for (id, s) in segments.iter().enumerate() {
        for &r in &s.orbitals {
            domain[r].push(id);
        }
    }
    let near: Vec<Vec<usize>> = (0..no)
        .map(|a| (0..no).filter(|&b| fades[(a, b)] > 0.0).collect())
        .collect();
    let reach: Vec<Vec<usize>> = near
        .iter()
        .map(|js| {
            let mut all: Vec<usize> = js.iter().flat_map(|&j| domain[j].iter().copied()).collect();
            all.sort_unstable();
            all.dedup();
            all
        })
        .collect();
    let reach_len = reach
        .iter()
        .map(|r| r.iter().map(|&s| segments[s].len).sum())
        .collect();
    let blocks = (0..no.div_ceil(ORBITALS_PER_BLOCK))
        .map(|b| {
            let (first, last) = (
                b * ORBITALS_PER_BLOCK,
                ((b + 1) * ORBITALS_PER_BLOCK).min(no),
            );
            let mut ids: Vec<usize> = reach[first..last].iter().flatten().copied().collect();
            ids.sort_unstable();
            ids.dedup();
            Block {
                first,
                last,
                segments: ids,
            }
        })
        .collect();
    let mean_neighbours = near.iter().map(|j| j.len() as f64).sum::<f64>() / no.max(1) as f64;
    Ok(Plan {
        order,
        fades,
        segments,
        domain,
        reach,
        reach_len,
        blocks,
        mean_neighbours,
    })
}

/// The coefficients once per segment: rows the orbitals of the domain, columns `(function,
/// virtual)` with the virtual fastest, so that one product of a block of propagator rows makes
/// the block's `Y` of the segment.
fn segment_coefficients(
    c: &dyn OccupiedCoefficients,
    plan: &Plan,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let nv = c.virtuals();
    let mut out: Vec<Array2<f64>> = plan
        .segments
        .iter()
        .map(|s| Array2::zeros((s.orbitals.len(), s.len * nv)))
        .collect();
    for (rank, &j) in plan.order.iter().enumerate() {
        let (cj, functions) = (c.coefficients(j)?, c.functions(j));
        for &id in &plan.domain[rank] {
            let s = &plan.segments[id];
            let row0 = functions
                .binary_search(&s.start)
                .expect("segment in the domain");
            let at = s
                .orbitals
                .binary_search(&rank)
                .expect("orbital in the segment");
            for q in 0..s.len {
                out[id]
                    .slice_mut(s![at, q * nv..(q + 1) * nv])
                    .assign(&cj.row(row0 + q));
            }
        }
    }
    Ok(out)
}

/// The propagators `O_k = exp((F − μ) τ_k/2) ∘ fade`, `[k][rank_i, rank_j]`, and the virtual
/// factors `exp(-(ε_a − μ) τ_k/2)`.
fn propagators(
    data: &ResponseData<'_>,
    plan: &Plan,
    (times, mu): (&[f64], f64),
) -> Result<(Vec<Array2<f64>>, Vec<Array1<f64>>), FerricError> {
    let (eo, z) = eigh_dc(&data.f_oo.to_owned(), Uplo::Upper)?;
    let no = eo.len();
    let o = times
        .iter()
        .map(|&t| {
            let scaled = Array2::from_shape_fn((no, no), |(i, k)| {
                z[(i, k)] * ((eo[k] - mu) * t / 2.0).exp()
            });
            let full = scaled.dot(&z.t());
            Array2::from_shape_fn((no, no), |(a, b)| {
                full[(plan.order[a], plan.order[b])] * plan.fades[(a, b)]
            })
        })
        .collect();
    let v = times
        .iter()
        .map(|&t| {
            data.eps_vir
                .iter()
                .map(|e| (-(e - mu) * t / 2.0).exp())
                .collect()
        })
        .collect();
    Ok((o, v))
}

/// What the sum of one time reads.
struct TimeWork<'a> {
    plan: &'a Plan,
    /// Per segment, see [`segment_coefficients`].
    coefficients: &'a [Array2<f64>],
    o: &'a [Array2<f64>],
    v: &'a [Array1<f64>],
    /// Aux functions and virtuals.
    n: usize,
    nv: usize,
}

/// The upper triangle of `Σ_i Y_i Y_iᵀ` of one time.
struct Partial {
    sum: Array2<f64>,
    flops: f64,
    split: ResponseSplit,
}

/// Buffers one worker reuses over the blocks of its time.
struct Scratch {
    /// `Y` of the segments of a block, `(orbitals, function · virtual)` one after the other.
    block: Vec<f64>,
    /// `Y_i`, `(reach, virtuals)`.
    y: Vec<f64>,
    /// `Y_i Y_iᵀ`, `(reach, reach)`.
    product: Vec<f64>,
}

impl TimeWork<'_> {
    fn longest_reach(&self) -> usize {
        self.plan.reach_len.iter().copied().max().unwrap_or(0)
    }

    /// Elements of the largest block of segments' `Y`.
    fn longest_block(&self) -> usize {
        self.plan
            .blocks
            .iter()
            .map(|b| self.block_elements(b))
            .max()
            .unwrap_or(0)
    }

    fn block_elements(&self, b: &Block) -> usize {
        (b.last - b.first)
            * b.segments
                .iter()
                .map(|&s| self.plan.segments[s].len)
                .sum::<usize>()
            * self.nv
    }

    fn scratch(&self) -> Scratch {
        let m = self.longest_reach();
        Scratch {
            block: vec![0.0; self.longest_block()],
            y: vec![0.0; m * self.nv],
            product: vec![0.0; m * m],
        }
    }

    /// `Y` of every segment the block reaches, for all its orbitals, one product per segment:
    /// `O_k[block, J_s] · C_s`. Returns the offsets of the segments in the buffer.
    fn block_products(
        &self,
        k: usize,
        block: &Block,
        buf: &mut [f64],
        flops: &mut f64,
    ) -> Vec<usize> {
        let nb = block.last - block.first;
        let mut at = 0;
        let mut offsets = Vec::with_capacity(block.segments.len());
        for &id in &block.segments {
            let (seg, c) = (&self.plan.segments[id], &self.coefficients[id]);
            let o = Array2::from_shape_fn((nb, seg.orbitals.len()), |(a, b)| {
                self.o[k][(block.first + a, seg.orbitals[b])]
            });
            let width = seg.len * self.nv;
            let mut y = ArrayViewMut2::from_shape((nb, width), &mut buf[at..at + nb * width])
                .expect("block buffer shape");
            gemm(1.0, &o, c, 0.0, &mut y);
            *flops += 2.0 * (nb * seg.orbitals.len() * width) as f64;
            offsets.push(at);
            at += nb * width;
        }
        offsets
    }

    /// `Y_i` of the orbital in row `a` of the block: its reached segments one under the other,
    /// the virtual factor applied on the way.
    fn gather(
        &self,
        (k, rank): (usize, usize),
        block: &Block,
        offsets: &[usize],
        buf: &[f64],
        y: &mut [f64],
    ) {
        let (nv, a) = (self.nv, rank - block.first);
        let mut row = 0;
        for &id in &self.plan.reach[rank] {
            let slot = block
                .segments
                .binary_search(&id)
                .expect("segment of the block");
            let len = self.plan.segments[id].len;
            let from = &buf[offsets[slot] + a * len * nv..][..len * nv];
            for (dst, src) in y[row * nv..(row + len) * nv]
                .chunks_exact_mut(nv)
                .zip(from.chunks_exact(nv))
            {
                for ((d, s), f) in dst.iter_mut().zip(src).zip(self.v[k].iter()) {
                    *d = s * f;
                }
            }
            row += len;
        }
    }

    /// Add the upper triangle of `product` (rows of the reach of `rank`) to the sum, whole
    /// aux ranges of a segment at a time.
    fn scatter(&self, rank: usize, product: ArrayView2<'_, f64>, sum: &mut Array2<f64>) {
        let ids = &self.plan.reach[rank];
        let seg = &self.plan.segments;
        let mut row = 0;
        for (u, &su) in ids.iter().enumerate() {
            let mut col = row;
            for &sw in &ids[u..] {
                for r in 0..seg[su].len {
                    let first = if su == sw { r } else { 0 };
                    let from = product.slice(s![row + r, col + first..col + seg[sw].len]);
                    let at = seg[sw].start + first;
                    let mut to =
                        sum.slice_mut(s![seg[su].start + r, at..seg[sw].start + seg[sw].len]);
                    to += &from;
                }
                col += seg[sw].len;
            }
            row += seg[su].len;
        }
    }

    /// `Σ_i Y_i Y_iᵀ` of time `k`, block by block.
    fn time_sum(&self, k: usize) -> Partial {
        let mut sum = Array2::<f64>::zeros((self.n, self.n));
        let mut scratch = self.scratch();
        let (mut flops, mut split) = (0.0, ResponseSplit::default());
        let lap = |t: &mut std::time::Instant| {
            let s = t.elapsed().as_secs_f64();
            *t = std::time::Instant::now();
            s
        };
        let mut clock = std::time::Instant::now();
        for block in &self.plan.blocks {
            let offsets = self.block_products(k, block, &mut scratch.block, &mut flops);
            split.y += lap(&mut clock);
            for rank in block.first..block.last {
                let m = self.plan.reach_len[rank];
                self.gather((k, rank), block, &offsets, &scratch.block, &mut scratch.y);
                split.y += lap(&mut clock);
                scratch.product.resize(m * m, 0.0);
                let y = ArrayView2::from_shape((m, self.nv), &scratch.y[..m * self.nv])
                    .expect("y shape");
                let mut product =
                    Array2::from_shape_vec((m, m), std::mem::take(&mut scratch.product))
                        .expect("product shape");
                syrk_upper_one_call(y, &mut product, 0.0);
                flops += (m * (m + 1) * self.nv) as f64;
                split.syrk += lap(&mut clock);
                self.scatter(rank, product.view(), &mut sum);
                scratch.product = product.into_raw_vec_and_offset().0;
                split.scatter += lap(&mut clock);
            }
        }
        Partial { sum, flops, split }
    }
}

/// The ring of the local response in imaginary time, and its second-order term. Without
/// `windows` the propagator is whole.
pub fn local_ring(
    data: &ResponseData<'_>,
    windows: Option<&LrLocalResponse>,
    grid: &FrequencyGrid,
) -> Result<LocalRing, FerricError> {
    windows.map_or(Ok(()), LrLocalResponse::validate)?;
    let started = std::time::Instant::now();
    let window = windows.map(|w| {
        let (a, b) = w.propagator;
        (a * ANGSTROM_TO_BOHR, b * ANGSTROM_TO_BOHR)
    });
    let clock = std::time::Instant::now();
    let (times, mu) = grid_and_shift(data, grid)?;
    let grid_seconds = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let plan = plan(data, window)?;
    let nk = times.times.len();
    // Before the arrays are made, and until the log-dets are done.
    let pool_before = pool_outstanding();
    let held = hold_response(data, &plan, nk)?;
    let (o, v) = propagators(data, &plan, (&times.times, mu))?;
    let coefficients = segment_coefficients(data.coefficients, &plan)?;
    let work = TimeWork {
        plan: &plan,
        coefficients: &coefficients,
        o: &o,
        v: &v,
        n: data.dress.ncols(),
        nv: data.eps_vir.len(),
    };
    let mut counts = ResponseCounts {
        fit_elements: coefficients.iter().map(Array2::len).sum(),
        mean_neighbours: plan.mean_neighbours,
        times: nk,
        kernel_error: times.kernel_error,
        split: ResponseSplit {
            grid: grid_seconds,
            propagators: clock.elapsed().as_secs_f64(),
            ..Default::default()
        },
        largest_array: work.n * work.n
            + work.longest_block()
            + work.longest_reach() * (work.nv + work.longest_reach()),
        ..Default::default()
    };
    let totals = time_sums(&work, &mut counts)?;
    counts.held_bytes = pool_outstanding().saturating_sub(pool_before);
    let (ring, second) = log_dets(data, grid, (&times, &totals), &mut counts)?;
    drop(held);
    let two_pi = 2.0 * std::f64::consts::PI;
    counts.seconds = started.elapsed().as_secs_f64();
    Ok(LocalRing {
        setup_seconds: 0.0,
        ring: ring / two_pi,
        second_order: second / two_pi,
        counts,
    })
}

/// Bytes the global pool holds, 0 without one.
fn pool_outstanding() -> usize {
    ferric_core::memory::pool::global().map_or(0, |p| p.outstanding_bytes())
}

/// The arrays the response keeps until its log-dets are done, held before they are made: the
/// segment coefficients and the sums of all times (reserved, as before), and the propagators of
/// all times (counted: they were not charged at all, and a run that fitted is not refused for
/// them).
struct ResponseHold {
    _coefficients_and_sums: ferric_core::memory::pool::Reservation,
    _propagators: ferric_core::memory::pool::Reservation,
}

fn hold_response(
    data: &ResponseData<'_>,
    plan: &Plan,
    nk: usize,
) -> Result<ResponseHold, FerricError> {
    let (n, nv, no) = (
        data.dress.ncols(),
        data.eps_vir.len(),
        data.coefficients.occupieds(),
    );
    let fit: usize = plan
        .segments
        .iter()
        .map(|s| s.orbitals.len() * s.len * nv)
        .sum();
    Ok(ResponseHold {
        _coefficients_and_sums: ferric_core::memory::pool::reserve_global(
            "imaginary-time RPA response (segment coefficients, sums of all times)",
            8 * (fit + nk * n * n),
        )?,
        _propagators: ferric_core::memory::pool::count_global(
            "imaginary-time RPA response (propagators)",
            8 * nk * (no * no + nv),
        ),
    })
}

/// The time grid of the excitation energies and the shift `μ` of the exponentials.
fn grid_and_shift(
    data: &ResponseData<'_>,
    grid: &FrequencyGrid,
) -> Result<(TimeGrid, f64), FerricError> {
    let (eo, _) = eigh_dc(&data.f_oo.to_owned(), Uplo::Upper)?;
    let top = eo.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let bottom = eo.iter().copied().fold(f64::INFINITY, f64::min);
    let lowest = data.eps_vir.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = data
        .eps_vir
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if lowest <= top {
        return Err(FerricError::General(format!(
            "imaginary-time RPA response: the lowest virtual {lowest} is not above the highest occupied {top}"
        )));
    }
    let times = time_grid_to(
        (lowest - top, highest - bottom),
        (&grid.freqs, &grid.weights),
        data.kernel_target,
    )?;
    Ok((times, 0.5 * (top + lowest)))
}

/// The sums of all times, one worker per time holding its own `N × N` array and `Y` blocks.
fn time_sums(
    work: &TimeWork<'_>,
    counts: &mut ResponseCounts,
) -> Result<Vec<Array2<f64>>, FerricError> {
    const WHAT: &str = "imaginary-time RPA response: the sum of one time";
    let (n, nk) = (work.n, work.o.len());
    let m = work.longest_reach();
    let elements = |x: usize| 8 * x;
    let per_tile = elements(n * n + work.longest_block() + m * work.nv + m * m);
    // The arrays that stay are charged already ([`hold_response`]).
    let width = WorkerWidth::beside_live(per_tile, 0, None);
    let _charge = width.charge_soft(WHAT, nk);
    let mut totals: Vec<Array2<f64>> = Vec::with_capacity(nk);
    Exec::driver().tiles(
        WHAT,
        nk,
        width,
        |k| work.time_sum(k),
        |_, part| {
            counts.flops += part.flops;
            counts.split.y += part.split.y;
            counts.split.syrk += part.split.syrk;
            counts.split.scatter += part.split.scatter;
            totals.push(part.sum);
        },
    );
    for total in &mut totals {
        for p in 0..n {
            for q in 0..p {
                total[(p, q)] = total[(q, p)];
            }
        }
    }
    Ok(totals)
}

/// What one frequency adds: `(ring, second-order, flops)`, before the weight of the frequency.
type FrequencyTerms = (f64, f64, f64);

/// `χ(iω_m) = 4 W (Σ_k g_k(ω_m) S_k) Wᵀ`, the log-det of `1 + χ` and the second-order term
/// `−Σ λ²/2`.
fn frequency_terms(
    data: &ResponseData<'_>,
    (times, totals): (&TimeGrid, &[Array2<f64>]),
    m: usize,
) -> Result<FrequencyTerms, FerricError> {
    let n = data.dress.ncols();
    let mut t = Array2::<f64>::zeros((n, n));
    for (k, total) in totals.iter().enumerate() {
        t.scaled_add(times.weights[(k, m)], total);
    }
    let w = data.dress;
    let chi = w.dot(&t).dot(&w.t()) * 4.0;
    let flops = (2 * totals.len() * n * n) as f64 + 2.0 * (w.nrows() * n * (n + w.nrows())) as f64;
    let chi = (&chi + &chi.t()) * 0.5;
    let lambda = eigvalsh_dc(&chi, Uplo::Upper)?;
    if lambda.iter().any(|&l| l <= -1.0) {
        return Err(FerricError::General(
            "imaginary-time RPA response: the response function has an eigenvalue at or below -1"
                .into(),
        ));
    }
    let dielectric: Vec<f64> = lambda.iter().map(|l| 1.0 + l).collect();
    Ok((
        crate::energy::trace_log_sum(&dielectric),
        -lambda.iter().map(|l| l * l).sum::<f64>() / 2.0,
        flops,
    ))
}

/// The log-dets of all frequencies: one worker per frequency, summed in the order of the
/// frequencies with their weights. The arrays that stay live are charged already
/// ([`hold_response`]). Returns `(ring, second-order)` before the `2π`.
fn log_dets(
    data: &ResponseData<'_>,
    grid: &FrequencyGrid,
    sums: (&TimeGrid, &[Array2<f64>]),
    counts: &mut ResponseCounts,
) -> Result<(f64, f64), FerricError> {
    const WHAT: &str = "imaginary-time RPA response: the response function of one frequency";
    let clock = std::time::Instant::now();
    let (n, rows) = (data.dress.ncols(), data.dress.nrows());
    let width = WorkerWidth::beside_live(8 * (n * n + 2 * rows * n + 4 * rows * rows), 0, None);
    let _charge = width.charge_soft(WHAT, grid.freqs.len());
    let (mut ring, mut second) = (0.0, 0.0);
    Exec::driver().try_tiles(
        WHAT,
        grid.freqs.len(),
        width,
        || (),
        |_, m| frequency_terms(data, sums, m),
        |m, (r, s, flops)| {
            ring += grid.weights[m] * r;
            second += grid.weights[m] * s;
            counts.flops += flops;
        },
    )?;
    counts.split.logdet = clock.elapsed().as_secs_f64();
    Ok((ring, second))
}

/// The local ring of the interaction `of` in the aux set `dfbs` from the local fits of
/// `fit_setting`.
pub(crate) fn local_terms(
    bases: (&PreparedBasis, &PreparedBasis),
    of: FitOf,
    reference: (&ScfResult, &OrbitalSpaces, &Molecule),
    settings: (&LrLocalFit, Option<&LrLocalResponse>, &QuadratureConfig),
    (budget, frozen_core): (usize, usize),
) -> Result<LocalRing, FerricError> {
    let (rhf, spaces, mol) = reference;
    let (fit_setting, windows, quadrature) = settings;
    let space = *spaces.closed_shell()?;
    let grid = grid_of_reference(quadrature, mol, rhf, frozen_core)?;
    let eps_vir = space.virtuals().energies(rhf.eps_r()).to_vec();
    let started = std::time::Instant::now();
    let mut ring = with_local_fit(
        bases,
        of,
        (rhf, spaces),
        (fit_setting, budget),
        |fits, p| {
            let f_oo = p.c_loc.t().dot(&rhf.fock_r().dot(&p.c_loc));
            let data = ResponseData {
                coefficients: fits,
                dress: p.dress.view(),
                f_oo: f_oo.view(),
                eps_vir: &eps_vir,
                occupied_centres: &p.centres,
                kernel_target: of.kernel_target,
            };
            local_ring(&data, windows, &grid)
        },
    )?;
    ring.setup_seconds = started.elapsed().as_secs_f64() - ring.counts.seconds;
    Ok(ring)
}
