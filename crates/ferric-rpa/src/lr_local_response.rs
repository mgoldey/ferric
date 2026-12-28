//! The local response of the small-set long range, in imaginary time: the dRPA ring and its
//! second-order term from the local fit coefficients, with no solve.
//! Derivation: `book/src/13-local-mp2/08-robust-local-fit.md`, "Local response".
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
use crate::lr_local_fit::{with_local_fit, LrLocalFit};
use crate::quadrature::{grid_of_reference, FrequencyGrid};
use crate::sternheimer::syrk_upper_one_call;
use crate::time_quadrature::time_grid;
use ferric_core::exec::{Exec, WorkerWidth};
use ferric_core::linalg::{eigh_dc, eigvalsh_dc, Uplo};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::OrbitalSpaces;
use ferric_core::units::ANGSTROM_TO_BOHR;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::smoothstep;
use ferric_mp2::local_fit_factor::OccupiedCoefficients;
use ferric_scf::ScfResult;
use ndarray::{Array1, Array2, ArrayView2};

/// Orbitals one tile of the products takes. A shape-only number: the partial sums, and so the
/// bits, do not depend on the thread count.
const ORBITALS_PER_TILE: usize = 4;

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
    /// Mean number of orbitals within the fade of an orbital.
    pub mean_neighbours: f64,
    /// Times of the exponential sum and its largest relative error.
    pub times: usize,
    pub kernel_error: f64,
    /// Where the time went (see [`ResponseSplit`]).
    pub split: ResponseSplit,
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

/// The orbitals within the fade of each orbital, and the sorted union of their domains.
struct Neighbours {
    near: Vec<Vec<usize>>,
    reach: Vec<Vec<usize>>,
}

fn neighbours(data: &ResponseData<'_>, window: (f64, f64)) -> Neighbours {
    let no = data.coefficients.occupieds();
    let centres = data.occupied_centres;
    let near: Vec<Vec<usize>> = (0..no)
        .map(|i| {
            (0..no)
                .filter(|&j| fade(distance(&centres[i], &centres[j]), window) > 0.0)
                .collect()
        })
        .collect();
    let reach = near
        .iter()
        .map(|js| {
            let mut all: Vec<usize> = js
                .iter()
                .flat_map(|&j| data.coefficients.functions(j).iter().copied())
                .collect();
            all.sort_unstable();
            all.dedup();
            all
        })
        .collect();
    Neighbours { near, reach }
}

/// The propagators `O_k = exp((F − μ) τ_k/2) ∘ fade`, `[k][i, j]`, and the virtual factors
/// `exp(-(ε_a − μ) τ_k/2)`.
fn propagators(
    data: &ResponseData<'_>,
    window: (f64, f64),
    (times, mu): (&[f64], f64),
) -> Result<(Vec<Array2<f64>>, Vec<Array1<f64>>), FerricError> {
    let (eo, z) = eigh_dc(&data.f_oo.to_owned(), Uplo::Upper)?;
    let no = eo.len();
    let centres = data.occupied_centres;
    let fades = Array2::from_shape_fn((no, no), |(i, j)| {
        fade(distance(&centres[i], &centres[j]), window)
    });
    let o = times
        .iter()
        .map(|&t| {
            let scaled = Array2::from_shape_fn((no, no), |(i, k)| {
                z[(i, k)] * ((eo[k] - mu) * t / 2.0).exp()
            });
            scaled.dot(&z.t()) * &fades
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

/// What one tile of orbitals adds: the upper triangle of `Σ_i Y_i Y_iᵀ` of each time.
struct Partial {
    sums: Vec<Array2<f64>>,
    flops: f64,
    split: ResponseSplit,
}

/// `Σ_i Y_i Y_iᵀ` of the orbitals `first..last` for every time.
fn tile_sums(
    data: &ResponseData<'_>,
    near: &Neighbours,
    (o, v): (&[Array2<f64>], &[Array1<f64>]),
    coefficients: &[Array2<f64>],
    (first, last): (usize, usize),
) -> Partial {
    let n = data.dress.ncols();
    let nv = data.eps_vir.len();
    let mut sums = vec![Array2::<f64>::zeros((n, n)); o.len()];
    let mut flops = 0.0;
    let mut split = ResponseSplit::default();
    let lap = |t: &mut std::time::Instant| {
        let s = t.elapsed().as_secs_f64();
        *t = std::time::Instant::now();
        s
    };
    let mut clock = std::time::Instant::now();
    for i in first..last {
        let reach = &near.reach[i];
        let m = reach.len();
        let places: Vec<(usize, Vec<usize>)> = near.near[i]
            .iter()
            .map(|&j| {
                let at = data
                    .coefficients
                    .functions(j)
                    .iter()
                    .map(|p| reach.binary_search(p).expect("domain in the reach"))
                    .collect();
                (j, at)
            })
            .collect();
        let mut y = Array2::<f64>::zeros((m, nv));
        let mut product = Array2::<f64>::zeros((m, m));
        for (k, sum) in sums.iter_mut().enumerate() {
            y.fill(0.0);
            for (j, at) in &places {
                let w = o[k][(i, *j)];
                for (r, &p) in at.iter().enumerate() {
                    y.row_mut(p).scaled_add(w, &coefficients[*j].row(r));
                }
                flops += 2.0 * (at.len() * nv) as f64;
            }
            y *= &v[k].view().insert_axis(ndarray::Axis(0));
            split.y += lap(&mut clock);
            syrk_upper_one_call(y.view(), &mut product, 0.0);
            flops += (m * (m + 1) * nv) as f64;
            split.syrk += lap(&mut clock);
            for (r, &p) in reach.iter().enumerate() {
                for (c, &q) in reach.iter().enumerate().skip(r) {
                    sum[(p, q)] += product[(r, c)];
                }
            }
            split.scatter += lap(&mut clock);
        }
    }
    Partial { sums, flops, split }
}

/// The ring of the local response in imaginary time, and its second-order term.
pub fn local_ring(
    data: &ResponseData<'_>,
    windows: &LrLocalResponse,
    grid: &FrequencyGrid,
) -> Result<LocalRing, FerricError> {
    const WHAT: &str = "rs-mp2-rpa local response: sums of the products of a tile of orbitals";
    windows.validate()?;
    let started = std::time::Instant::now();
    let window = {
        let (a, b) = windows.propagator;
        (a * ANGSTROM_TO_BOHR, b * ANGSTROM_TO_BOHR)
    };
    let c = data.coefficients;
    let no = c.occupieds();
    let n = data.dress.ncols();
    let (eo, _) = eigh_dc(&data.f_oo.to_owned(), Uplo::Upper)?;
    let (top, bottom) = (
        eo.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        eo.iter().copied().fold(f64::INFINITY, f64::min),
    );
    let lowest = data.eps_vir.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = data
        .eps_vir
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if lowest <= top {
        return Err(FerricError::General(format!(
            "lr_local_response: the lowest virtual {lowest} is not above the highest occupied {top}"
        )));
    }
    let clock = std::time::Instant::now();
    let times = time_grid(
        (lowest - top, highest - bottom),
        (&grid.freqs, &grid.weights),
    )?;
    let mu = 0.5 * (top + lowest);
    let grid_seconds = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let (o, v) = propagators(data, window, (&times.times, mu))?;
    let near = neighbours(data, window);
    let coefficients: Vec<Array2<f64>> = (0..no)
        .map(|i| c.coefficients(i))
        .collect::<Result<_, _>>()?;
    let propagator_seconds = clock.elapsed().as_secs_f64();
    let longest = near.reach.iter().map(Vec::len).max().unwrap_or(0);
    let nk = times.times.len();
    let mut counts = ResponseCounts {
        fit_elements: coefficients.iter().map(Array2::len).sum(),
        mean_neighbours: near.near.iter().map(|j| j.len() as f64).sum::<f64>() / no.max(1) as f64,
        times: nk,
        kernel_error: times.kernel_error,
        split: ResponseSplit {
            grid: grid_seconds,
            propagators: propagator_seconds,
            ..Default::default()
        },
        largest_array: nk * n * n + longest * data.eps_vir.len() + longest * longest,
        ..Default::default()
    };
    let _held = ferric_core::memory::pool::reserve_global(
        "rs-mp2-rpa local response (sums of all times, products, chi)",
        8 * (nk * n * n + 4 * n * n + data.dress.nrows() * n),
    )?;
    let mut totals = vec![Array2::<f64>::zeros((n, n)); nk];
    let tiles = no.div_ceil(ORBITALS_PER_TILE);
    let per_tile = 8 * (nk * n * n + longest * data.eps_vir.len() + longest * longest);
    let width = WorkerWidth::beside_live(per_tile, 8 * nk * n * n, None);
    let _charge = width.charge_soft(WHAT, tiles);
    Exec::driver().tiles(
        WHAT,
        tiles,
        width,
        |t| {
            let first = t * ORBITALS_PER_TILE;
            tile_sums(
                data,
                &near,
                (&o, &v),
                &coefficients,
                (first, (first + ORBITALS_PER_TILE).min(no)),
            )
        },
        |_, part| {
            counts.flops += part.flops;
            let clock = std::time::Instant::now();
            for (total, add) in totals.iter_mut().zip(&part.sums) {
                *total += add;
            }
            counts.split.merge += clock.elapsed().as_secs_f64();
            counts.split.y += part.split.y;
            counts.split.syrk += part.split.syrk;
            counts.split.scatter += part.split.scatter;
        },
    );
    for total in &mut totals {
        for p in 0..n {
            for q in 0..p {
                total[(p, q)] = total[(q, p)];
            }
        }
    }
    let (mut ring, mut second) = (0.0, 0.0);
    let clock = std::time::Instant::now();
    for (m, (&omega, &weight)) in grid.freqs.iter().zip(&grid.weights).enumerate() {
        let _ = omega;
        let mut t = Array2::<f64>::zeros((n, n));
        for (k, total) in totals.iter().enumerate() {
            t.scaled_add(times.weights[(k, m)], total);
        }
        let w = data.dress;
        let chi = w.dot(&t).dot(&w.t()) * 4.0;
        counts.flops += 2.0 * (w.nrows() * n * (n + w.nrows())) as f64;
        let chi = (&chi + &chi.t()) * 0.5;
        let lambda = eigvalsh_dc(&chi, Uplo::Upper)?;
        if lambda.iter().any(|&l| l <= -1.0) {
            return Err(FerricError::General(
                "lr_local_response: the response function has an eigenvalue at or below -1".into(),
            ));
        }
        let dielectric: Vec<f64> = lambda.iter().map(|l| 1.0 + l).collect();
        ring += weight * crate::energy::trace_log_sum(&dielectric);
        second -= weight * lambda.iter().map(|l| l * l).sum::<f64>() / 2.0;
    }
    counts.split.logdet = clock.elapsed().as_secs_f64();
    let two_pi = 2.0 * std::f64::consts::PI;
    counts.seconds = started.elapsed().as_secs_f64();
    Ok(LocalRing {
        setup_seconds: 0.0,
        ring: ring / two_pi,
        second_order: second / two_pi,
        counts,
    })
}

/// The local ring of `op` in the aux set `dfbs` from the local fits of `fit_setting`.
pub(crate) fn local_terms(
    bases: (&PreparedBasis, &PreparedBasis),
    op: Operator,
    reference: (&ScfResult, &OrbitalSpaces, &Molecule),
    settings: (&LrLocalFit, &LrLocalResponse, &QuadratureConfig),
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
        op,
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
            };
            local_ring(&data, windows, &grid)
        },
    )?;
    ring.setup_seconds = started.elapsed().as_secs_f64() - ring.counts.seconds;
    Ok(ring)
}
