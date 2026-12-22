//! VV10 nonlocal correlation (Vydrov-Van Voorhis JCP 133, 244103 (2010)).
//!
//! Closed-shell energy:
//! ```text
//!     E_nl = ∫ ρ(r) · [β + ½ · ∫ ρ(r') Φ(r,r') dr'] dr
//!     Φ(r,r') = −3 / [2 g(r) g(r') (g(r) + g(r'))]
//!     g(r)    = ω₀(r) · |r − r'|² + κ(r)
//!     ω₀²(r)  = C · (|∇ρ|/ρ)⁴ + (4π/3) · ρ
//!     κ(r)    = b · (3π/2) · (ρ/(9π))^(1/6)
//!     β       = (1/32) · (3/b²)^(3/4)
//! ```
//!
//! V_nl potential is the functional derivative δE_nl/δρ + δE_nl/δσ via the
//! chain rule through ω₀ and κ — see PySCF `_vv10nlc` for the exact form.
//! Algorithm direct from PySCF's `pyscf/dft/numint.py::_vv10nlc`.
//!
//! The O(npts²) pair sums parallelize over the outer (row) index with rayon;
//! each row's inner (partner) loop stays serial, so the per-row summation
//! order — and therefore the floating-point result — is identical to the
//! serial code.

use ferric_core::special::erf;
use ferric_integrals::blas_threads::{opt_in_blas_threads, with_blas_threads};
use ndarray::{Array1, Array2, Array3, Axis};
use rayon::prelude::*;

use crate::density_on_grid::DensityGrid;
use crate::grid::GridPoint;
use crate::libxc::Vv10Params;
use crate::vxc::{scale_columns_into, VxcScratch};

/// Density threshold below which a grid point is skipped — keeps κ, ω₀, and
/// their derivatives well-conditioned. Matches PySCF's `_vv10nlc` thresh=1e-8.
const RHO_THRESH: f64 = 1e-8;

/// Below this many outer points the O(npts²) pair sums run serially — rayon
/// spawn/join/steal overhead dwarfs the work on tiny grids (the free-atom
/// SCF case; see the matching guard in `ao_grid`).
const PAR_MIN_PTS: usize = 128;

// ---------------------------------------------------------------------------
// Distance cutoff for the VV10 pair sum
// ---------------------------------------------------------------------------
//
// The VV10 kernel decays with pair distance R = |r − r'|:
//
//     Φ(r,r') = −3 / [2 · g_i · g_p · (g_i + g_p)]
//     g       = ω₀ · R² + κ ,   ω₀² = C·(|∇ρ|/ρ)⁴ + (4π/3)·ρ ,   κ = k_b · ρ^(1/6)
//
// Because every *active* point satisfies ρ ≥ RHO_THRESH (points below are
// already dropped), both g-terms are floored: g ≥ ω₀·R² with
// ω₀ ≥ ω₀_min = √((4π/3)·RHO_THRESH). Hence the kernel envelope is R⁻⁶:
//
//     |Φ(R)| ≤ 3 / [2 · ω₀_i ω₀_p (ω₀_i+ω₀_p) · R⁶].
//
// The truncation error in the energy from dropping every pair with R > R_cut is
//
//     |ΔE_nl| = |½ Σ_i w_i ρ_i Σ_{p:R>R_cut} w_p ρ_p Φ_ip|
//             ≤ (3/4) Σ_{i,p : R>R_cut}  w_i ρ_i · w_p ρ_p
//                                       / [ω₀_i ω₀_p (ω₀_i+ω₀_p) R_ip⁶].
//
// The crucial step is that ω₀ in the denominator is *coupled* to the ρ in the
// numerator: ω₀ ≥ √((4π/3)·ρ), so a low-density (small-ω₀) tail point also
// carries a small ρ·w in the numerator — the two cannot both be worst-case.
// Using ω₀_i ≥ √(a·ρ_i), ω₀_p ≥ √(a·ρ_p) with a = 4π/3, and
// (ω₀_i+ω₀_p) ≥ √a·√(max(ρ_i,ρ_p)), the density dependence collapses to
// √(min(ρ_i,ρ_p)) ≤ (ρ_i ρ_p)^(1/4):
//
//     |ΔE_nl| ≤ (3/4) / (a^(3/2) · R_cut⁶) · [Σ_g w_g ρ_g^(1/4)]².
//
// The bracket S = Σ_g w_g ρ_g^(1/4) is an O(molecular-volume) quantity: for
// water S ≈ 10, and it grows only linearly with system size (per-atom
// contributions are bounded). The R⁻⁶ decay means the cutoff the bound needs
// grows slowly with S (S×2 ⇒ R_cut×2^(1/3) ≈ 1.26); a molecule with S ≈ 200
// would need R_cut ≈ 84 Bohr to hold |ΔE_nl| < 1e-8 Ha.
//
// NLC_CUTOFF_BOHR = 40 Bohr (≈ 21 Å). There the prefactor
// (3/4)·a^(-3/2)·R_cut⁻⁶ is 2.1e-11 Ha, so the bound is 2.1e-9 Ha for water
// (a ~5× margin) and stays below 1e-8 Ha only for S ≲ 21. Larger systems are
// not covered by this bound. The tests (`cutoff_energy_bounded_*`) measure
// |E_nl(cutoff) − E_nl(exact)| directly and assert it is < 1e-8 on both water
// (fallback path) and a 20-atom alkane (cutoff active). This is a
// screening approximation with a documented error bound, NOT a re-derivation.
//
// Hard-coded on purpose: this is a numerical accuracy floor, not a user knob —
// exposing it as config would invite loosening the proven bound.
const NLC_CUTOFF_BOHR: f64 = 40.0;

/// Below this many active points, run the exact (no-cutoff) dense pair sum:
/// the O(npts²) cost is negligible on small grids and the cell-list binning
/// overhead is not worth it. Above it, bin into cells and visit only the 27
/// neighboring cells. Shares the `PAR_MIN_PTS` shape/rationale (small grids
/// stay simple); the cutoff itself only *removes* pairs, so results below this
/// threshold are bit-identical to the pre-cutoff dense code.
const CELL_LIST_MIN_PTS: usize = PAR_MIN_PTS;

/// Distance (in units of the seam width) past `r0` beyond which the Eq-11
/// damping factor `1 - terfc^2` is exactly 1.0 in double precision. At z = 5
/// seam widths terfc ~ erfc(5)/2 ~ 8e-13.
const DAMP_ONE_SIGMAS: f64 = 5.0;

/// Test-only global counter of retained pair visits in the energy pair sum,
/// so a test can quantify the cell-list reduction versus dense O(npts²).
#[cfg(test)]
static PAIR_VISITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
#[inline]
fn count_pair_visit() {
    PAIR_VISITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Uniform spatial hash over active grid points, cell edge = `NLC_CUTOFF_BOHR`.
///
/// Every pair within the cutoff lies in the same or an adjacent cell, so a
/// point's partners are found by scanning the 3×3×3 block of cells around it.
/// `cell_points[c]` lists the point indices in cell `c` **in ascending order**
/// (points are bucketed in index order), so a row that concatenates its 27
/// neighbor cells and sorts the union visits retained partners in the exact
/// ascending index order the dense loop used — the per-row float summation
/// order is preserved bit-for-bit for the pairs that are kept.
struct CellList {
    inv_edge: f64,
    origin: [f64; 3],
    dims: [i64; 3],
    /// Flattened cell index (ix + iy*nx + iz*nx*ny) → sorted point indices.
    cell_points: Vec<Vec<usize>>,
}

impl CellList {
    /// Build over the active points identified by `active[i]` with coords `xyz[i]`.
    fn build(xyz: &[[f64; 3]], active: &[bool], edge: f64) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for (i, &on) in active.iter().enumerate() {
            if !on {
                continue;
            }
            for d in 0..3 {
                lo[d] = lo[d].min(xyz[i][d]);
                hi[d] = hi[d].max(xyz[i][d]);
            }
        }
        // Degenerate (no active points): a 1×1×1 grid; loop bodies still guard.
        if !lo[0].is_finite() {
            lo = [0.0; 3];
            hi = [0.0; 3];
        }
        let inv_edge = 1.0 / edge;
        let mut dims = [0i64; 3];
        for d in 0..3 {
            let span = (hi[d] - lo[d]) * inv_edge;
            dims[d] = (span.floor() as i64) + 1; // at least 1 cell per axis
        }
        let ncells = (dims[0] * dims[1] * dims[2]) as usize;
        let mut cell_points: Vec<Vec<usize>> = vec![Vec::new(); ncells];
        // Bucket in ascending index order ⇒ each cell's list is sorted.
        for (i, &on) in active.iter().enumerate() {
            if !on {
                continue;
            }
            let c = Self::cell_index(&lo, inv_edge, &dims, xyz[i]);
            cell_points[c].push(i);
        }
        CellList {
            inv_edge,
            origin: lo,
            dims,
            cell_points,
        }
    }

    #[inline]
    fn cell_coord(origin: &[f64; 3], inv_edge: f64, dims: &[i64; 3], p: [f64; 3]) -> [i64; 3] {
        let mut c = [0i64; 3];
        for d in 0..3 {
            let mut k = ((p[d] - origin[d]) * inv_edge).floor() as i64;
            if k < 0 {
                k = 0;
            }
            if k >= dims[d] {
                k = dims[d] - 1;
            }
            c[d] = k;
        }
        c
    }

    #[inline]
    fn cell_index(origin: &[f64; 3], inv_edge: f64, dims: &[i64; 3], p: [f64; 3]) -> usize {
        let c = Self::cell_coord(origin, inv_edge, dims, p);
        (c[0] + c[1] * dims[0] + c[2] * dims[0] * dims[1]) as usize
    }

    /// Collect the partner indices in the 3×3×3 block around point `p`, in
    /// ascending index order, into the caller-owned `buf` (cleared first).
    /// Serial and allocation-free per call (buf is reused across a row).
    fn neighbors_into(&self, p: [f64; 3], buf: &mut Vec<usize>) {
        self.neighbors_radius_into(p, 1, true, buf);
    }

    /// Same as [`Self::neighbors_into`] for a (2k+1)^3 block of cells around `p`
    /// (Chebyshev cell distance <= `k`); `k = 1` is the historical 3x3x3 scan.
    fn neighbors_radius_into(&self, p: [f64; 3], k: i64, sorted: bool, buf: &mut Vec<usize>) {
        buf.clear();
        let c = Self::cell_coord(&self.origin, self.inv_edge, &self.dims, p);
        for dz in -k..=k {
            let iz = c[2] + dz;
            if iz < 0 || iz >= self.dims[2] {
                continue;
            }
            for dy in -k..=k {
                let iy = c[1] + dy;
                if iy < 0 || iy >= self.dims[1] {
                    continue;
                }
                for dx in -k..=k {
                    let ix = c[0] + dx;
                    if ix < 0 || ix >= self.dims[0] {
                        continue;
                    }
                    let idx = (ix + iy * self.dims[0] + iz * self.dims[0] * self.dims[1]) as usize;
                    buf.extend_from_slice(&self.cell_points[idx]);
                }
            }
        }
        // Neighbor cells were appended cell-by-cell (not globally sorted); sort
        // so the per-row inner loop visits partners in ascending index order —
        // identical float summation order to the dense loop for retained pairs.
        if sorted {
            buf.sort_unstable();
        }
    }
}

/// Map `row_fn` over `0..n`, in parallel when the pair-sum work is large
/// enough to amortize rayon overhead. `row_fn` must be a pure function of
/// its row index; rows are accumulated independently (no shared state), so
/// the result is bit-identical to the serial map.
fn map_rows<T, F>(n: usize, row_fn: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    if n >= PAR_MIN_PTS {
        (0..n).into_par_iter().map(row_fn).collect()
    } else {
        (0..n).map(row_fn).collect()
    }
}

/// Compute per-grid-point VV10 potentials `(v_ρ, v_σ)` plus the energy E_nl.
///
/// Factored out of `add_vv10` so the nuclear-gradient path can reuse the
/// pair sum without going through the matrix assembly.
pub fn compute_vv10_potentials(
    grid: &[GridPoint],
    dens: &DensityGrid,
    params: &Vv10Params,
) -> (Vec<f64>, Vec<f64>) {
    let out = vv10_internal(grid, dens, params);
    (out.vrho, out.vsig)
}

/// Like `compute_vv10_potentials` but also returns E_nl.
pub fn compute_vv10_energy_and_potentials(
    grid: &[GridPoint],
    dens: &DensityGrid,
    params: &Vv10Params,
) -> (f64, Vec<f64>, Vec<f64>) {
    let out = vv10_internal(grid, dens, params);
    (out.e_nl, out.vrho, out.vsig)
}

/// Like [`compute_vv10_energy_and_potentials`] but with an explicit
/// short-range [`Vv10Damping`] on the pair kernel.
///
/// `Vv10Damping::None` is bit-identical to
/// [`compute_vv10_energy_and_potentials`] (it dispatches through the same
/// internal routine with the multiply skipped). `Vv10Damping::Terfc { r0_bohr }`
/// applies the MP2-V Eq. 11 factor `1 − terfc(R, r0)²`, which is what an
/// attenuated-correlation method needs so the VV10 tail does not double-count
/// the short-range correlation the wave-function part already carries.
pub fn compute_vv10_damped_energy_and_potentials(
    grid: &[GridPoint],
    dens: &DensityGrid,
    params: &Vv10Params,
    damping: Vv10Damping,
) -> (f64, Vec<f64>, Vec<f64>) {
    let out = vv10_internal_cutoff(grid, dens, params, Some(NLC_CUTOFF_BOHR), damping);
    (out.e_nl, out.vrho, out.vsig)
}

/// Opt-in, user-controlled distance screen for the VV10 pair sum (post-HF
/// MP2-V use; the default path never constructs one).
///
/// Space is binned into cubic cells of edge `r_cut_bohr / near_shells`. For an
/// outer point `i`, partners in cells within Chebyshev cell distance
/// `near_shells` of `i`'s cell are evaluated EXACTLY (point-point); every
/// other (far) cell, guaranteed at least `r_cut_bohr` away from `i`, is either
/// dropped (`far_field = false`, pure truncation) or replaced by ONE kernel
/// evaluation against the cell's monopole (`far_field = true`): total
/// weighted density Q_c = sum w rho, Q-weighted centroid, Q-weighted mean
/// omega0 and kappa.
///
/// Trivial limit (anchor): when `r_cut_bohr` exceeds the bounding box of the
/// active points, no cell is far and every pair is evaluated, so the result
/// equals the dense exact pair sum TO ROUNDING (relative 1e-13 in the energy,
/// 1e-12 in the potentials), not bitwise: screened rows skip the per-row index
/// sort and add partners in cell order, so the summation order differs.
///
/// Potentials: with `far_field = false` the potentials are the exact
/// derivatives of the truncated (symmetric) pair sum. With `far_field = true`
/// the energy depends on the far cells' aggregate charge, centroid, omega0 and
/// kappa, whose derivatives with respect to the source densities are NOT
/// propagated, so `vrho`/`vsig` would not match the energy; they are returned
/// EMPTY in that mode (energy only; use truncation for potentials).
///
/// Error structure: truncation drops pairs whose kernel is bounded by the R^-6
/// envelope documented at `NLC_CUTOFF_BOHR`; the monopole far field replaces
/// the dropped tail by its zeroth-order multipole, leaving an error of relative
/// order (cell extent / R)^2 plus the Jensen error of using mean omega0, kappa.
/// Cost: per outer point about (near-block points) + (occupied cells), instead
/// of all points. With the far field the total is still O(N * N_cells): a
/// large constant-factor cut, not an O(N) algorithm (that needs a hierarchy).
#[derive(Debug, Clone, Copy)]
pub struct Vv10Screen {
    /// Minimum separation (Bohr) of any pair that is not evaluated exactly.
    pub r_cut_bohr: f64,
    /// Cells per `r_cut_bohr` (>= 1). Larger gives a tighter near block.
    pub near_shells: usize,
    /// Replace dropped far cells by their monopole instead of discarding.
    pub far_field: bool,
    /// Evaluate the Eq-11 damping factor by 4-point Lagrange interpolation on
    /// a 0.01 Bohr table instead of two `erf` per pair (about 20x cheaper per
    /// pair). NOT bit-identical to the direct evaluation (interpolation error
    /// <~ 1e-10 relative in the factor); ignored when undamped.
    pub fast_damping: bool,
}

/// Tabulated `1 - terfc(r)^2` on a uniform grid (node k at r = (k-1)*h).
struct DampTable {
    inv_h: f64,
    r_one2: f64,
    vals: Vec<f64>,
}

impl DampTable {
    const H: f64 = 0.01;

    fn build(d: &Vv10Damping) -> Self {
        let (r0, om) = match *d {
            Vv10Damping::Terfc {
                r0_bohr,
                omega_bohr_inv,
            } => (r0_bohr, omega_bohr_inv),
            Vv10Damping::None => unreachable!("table built for Terfc only"),
        };
        let r_one = damping_r_one(r0, om);
        let n = (r_one / Self::H).ceil() as usize + 4;
        // Direct evaluation at the nodes via the exact (non-skipping) formula.
        let vals = (0..n)
            .map(|k| {
                let r = (k as f64 - 1.0) * Self::H;
                let tc = terfc_dispatch(r, r0, om);
                1.0 - tc * tc
            })
            .collect();
        DampTable {
            inv_h: 1.0 / Self::H,
            r_one2: r_one * r_one,
            vals,
        }
    }

    #[inline]
    fn eval(&self, r2: f64) -> f64 {
        if r2 > self.r_one2 {
            return 1.0;
        }
        let x = r2.sqrt() * self.inv_h + 1.0;
        let i = x.floor();
        let t = x - i;
        let i = i as usize;
        let (a, b, c, d) = (
            self.vals[i - 1],
            self.vals[i],
            self.vals[i + 1],
            self.vals[i + 2],
        );
        let wa = -t * (t - 1.0) * (t - 2.0) * (1.0 / 6.0);
        let wb = (t + 1.0) * (t - 1.0) * (t - 2.0) * 0.5;
        let wc = -(t + 1.0) * t * (t - 2.0) * 0.5;
        let wd = (t + 1.0) * t * (t - 1.0) * (1.0 / 6.0);
        wa * a + wb * b + wc * c + wd * d
    }
}

impl Vv10Screen {
    fn cell_edge(&self) -> f64 {
        (self.r_cut_bohr / self.near_shells.max(1) as f64).max(1.0)
    }
}

/// Energy, potentials and work counters from a screened VV10 evaluation.
#[derive(Debug, Clone)]
pub struct Vv10ScreenedResult {
    /// VV10 nonlocal correlation energy (Hartree), `Σ_g w_g ρ_g (β + ½ Φ_g)`
    /// over active points, including the constant `β` term.
    pub e_nl: f64,
    /// d(E_nl)/d(rho) per grid point (per unit weight). EMPTY when the screen
    /// has `far_field = true` (energy-only mode, see [`Vv10Screen`]).
    pub vrho: Vec<f64>,
    /// d(E_nl)/d(sigma) per grid point (per unit weight); EMPTY with the far
    /// field, like `vrho`.
    pub vsig: Vec<f64>,
    /// Active (rho >= 1e-8) grid points.
    pub n_active: usize,
    /// Exact point-point kernel evaluations.
    pub pairs_near: u64,
    /// Point-cell monopole kernel evaluations.
    pub pairs_far: u64,
}

/// Damped/undamped VV10 energy with an explicit [`Vv10Screen`].
///
/// `screen = None` is the EXACT dense pair sum (no cutoff at all, not the
/// production 40 Bohr cell list): the reference for the anchors and error
/// tables. Production callers wanting the historical behaviour use
/// [`compute_vv10_damped_energy_and_potentials`].
pub fn compute_vv10_screened(
    grid: &[GridPoint],
    dens: &DensityGrid,
    params: &Vv10Params,
    damping: Vv10Damping,
    screen: Option<Vv10Screen>,
) -> Vv10ScreenedResult {
    let out = vv10_internal_screened(grid, dens, params, None, damping, screen);
    // The far-field energy depends on the far cells' aggregates, whose
    // derivatives are not propagated: the potentials would not be its
    // derivatives, so they are withheld rather than returned wrong.
    let energy_only = screen.is_some_and(|sc| sc.far_field);
    Vv10ScreenedResult {
        e_nl: out.e_nl,
        n_active: out.active.iter().filter(|&&a| a).count(),
        vrho: if energy_only { Vec::new() } else { out.vrho },
        vsig: if energy_only { Vec::new() } else { out.vsig },
        pairs_near: out.pairs_near,
        pairs_far: out.pairs_far,
    }
}

/// Per-occupied-cell monopole aggregates for the far field.
struct FarCells {
    coord: Vec<[i64; 3]>,
    q: Vec<f64>,
    xyz: Vec<[f64; 3]>,
    w0: Vec<f64>,
    kp: Vec<f64>,
}

impl FarCells {
    fn build(cl: &CellList, xyz: &[[f64; 3]], rho_w: &[f64], w0: &[f64], kp: &[f64]) -> Self {
        let mut f = FarCells {
            coord: vec![],
            q: vec![],
            xyz: vec![],
            w0: vec![],
            kp: vec![],
        };
        let (nx, ny) = (cl.dims[0], cl.dims[1]);
        for (idx, pts) in cl.cell_points.iter().enumerate() {
            if pts.is_empty() {
                continue;
            }
            let (mut q, mut cx, mut cw, mut ck) = (0.0, [0.0; 3], 0.0, 0.0);
            for &p in pts {
                let m = rho_w[p];
                q += m;
                for d in 0..3 {
                    cx[d] += m * xyz[p][d];
                }
                cw += m * w0[p];
                ck += m * kp[p];
            }
            if q <= 0.0 {
                continue;
            }
            let i = idx as i64;
            f.coord.push([i % nx, (i / nx) % ny, i / (nx * ny)]);
            f.q.push(q);
            f.xyz.push([cx[0] / q, cx[1] / q, cx[2] / q]);
            f.w0.push(cw / q);
            f.kp.push(ck / q);
        }
        f
    }
}

/// Per-point pieces of the VV10 nuclear gradient on one grid (the
/// point-motion and weight terms of
/// `book/src/14-derivatives/03-xc-gradient.md#xc-gradient-vv10`).
#[derive(Debug, Clone)]
pub struct Vv10GradPieces {
    /// `v_ρ(g)`, as [`compute_vv10_potentials`].
    pub vrho: Vec<f64>,
    /// `v_σ(g)`, as [`compute_vv10_potentials`].
    pub vsig: Vec<f64>,
    /// `∂E_nl/∂W_g = ρ_g (β + f_g)`, the factor of the weight derivative.
    pub de_dw: Vec<f64>,
    /// `∂f_g/∂r_g` (`npts × 3`): the derivative of the pair sum
    /// `f_g = Σ_p W_p ρ_p Φ_gp` with respect to the point's own position
    /// ([`vv10_egrad`] with the grid as its own partner set).
    pub df_dr: Array2<f64>,
}

/// Everything the VV10 nuclear gradient needs from the pair sums: the
/// potentials and `∂E/∂W` from the energy pair sum, and `∂f/∂r` from a
/// second pair sum of the same shape (same cutoff and cell list, so the
/// pair set is the one the energy summed). Both pair sums run in parallel
/// over rows; memory is O(npts).
pub fn compute_vv10_gradient_pieces(
    grid: &[GridPoint],
    dens: &DensityGrid,
    params: &Vv10Params,
) -> Vv10GradPieces {
    let out = vv10_internal(grid, dens, params);
    let df_dr = vv10_egrad(grid, dens, grid, dens, params);
    Vv10GradPieces {
        vrho: out.vrho,
        vsig: out.vsig,
        de_dw: out.de_dw,
        df_dr,
    }
}

/// Per-grid-point VV10 egrad `F[g, axis] = -3 · Σ_p RpW_p · Q[g,p] · DR[g,p]`
/// where `Q[g,p] = (1/(g_i·g_p·g_t)) · (ω₀_i/g_i + ω₀_p/g_p + (ω₀_i+ω₀_p)/g_t)`
/// and `DR = r_p − r_g`.
///
/// This is the gradient of the VV10 pair integrand with respect to the
/// **outer** grid coordinate r_g. The outer grid (`outer`) and the inner
/// partner grid (`inner`) may be the same (canonical full-grid) or distinct
/// (e.g. PySCF's `vvrho_sub` / `vvcoords_sub` which excludes the atom whose
/// gradient is being computed, avoiding self-coupling). The energy double-
/// integral factor of ½ is absorbed at the use site via the `ρ·w·F` outer
/// sum — matches PySCF's `excsum[atm_id] += einsum('r,rx->x', rho*weight, F)`.
pub fn vv10_egrad(
    outer_grid: &[GridPoint],
    outer_dens: &DensityGrid,
    inner_grid: &[GridPoint],
    inner_dens: &DensityGrid,
    params: &Vv10Params,
) -> ndarray::Array2<f64> {
    let n_out = outer_grid.len();
    let n_in = inner_grid.len();
    let b_vv = params.b;
    let c_vv = params.c;
    let pi = std::f64::consts::PI;
    let pi43 = 4.0 * pi / 3.0;
    let k_vv = b_vv * 1.5 * pi * (9.0 * pi).powf(-1.0 / 6.0);

    // Cache outer ω₀, κ, coords (active outer points only).
    let mut w0_out = vec![0.0f64; n_out];
    let mut k_out = vec![0.0f64; n_out];
    let mut active_out = vec![false; n_out];
    let mut xyz_out = vec![[0.0f64; 3]; n_out];
    for i in 0..n_out {
        let r = outer_dens.rho[i];
        if r < RHO_THRESH {
            continue;
        }
        let s = outer_dens.sigma[i];
        let w0sq = c_vv * (s / (r * r)).powi(2) + pi43 * r;
        w0_out[i] = w0sq.sqrt();
        k_out[i] = k_vv * r.powf(1.0 / 6.0);
        xyz_out[i] = outer_grid[i].xyz;
        active_out[i] = true;
    }

    // Cache inner ω₀, κ, RpW, coords.
    let mut w0_in = vec![0.0f64; n_in];
    let mut k_in = vec![0.0f64; n_in];
    let mut rpw = vec![0.0f64; n_in];
    let mut xyz_in = vec![[0.0f64; 3]; n_in];
    let mut active_in = vec![false; n_in];
    for j in 0..n_in {
        let r = inner_dens.rho[j];
        if r < RHO_THRESH {
            continue;
        }
        let s = inner_dens.sigma[j];
        let w0sq = c_vv * (s / (r * r)).powi(2) + pi43 * r;
        w0_in[j] = w0sq.sqrt();
        k_in[j] = k_vv * r.powf(1.0 / 6.0);
        rpw[j] = r * inner_grid[j].weight;
        xyz_in[j] = inner_grid[j].xyz;
        active_in[j] = true;
    }

    // Same distance-cutoff / cell-list treatment as `vv10_internal`: for large
    // grids bin the *inner* (partner) points into cells of edge NLC_CUTOFF_BOHR
    // and visit only the 27 neighbor cells per outer row, dropping R > R_cut
    // pairs. Retained partners are visited in ascending inner-index order in
    // both paths, so the kept summation is bit-identical; the cutoff error on
    // the gradient inherits the same R⁻⁶ envelope as the energy bound above.
    let use_cells = n_in >= CELL_LIST_MIN_PTS;
    let cells = use_cells.then(|| CellList::build(&xyz_in, &active_in, NLC_CUTOFF_BOHR));

    // Per-pair egrad accumulation for outer point i, partner j.
    let accum =
        |j: usize, w0i: f64, ki: f64, xi: [f64; 3], fx: &mut f64, fy: &mut f64, fz: &mut f64| {
            let dx = xyz_in[j][0] - xi[0];
            let dy = xyz_in[j][1] - xi[1];
            let dz = xyz_in[j][2] - xi[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let g_i = r2 * w0i + ki;
            let g_p = r2 * w0_in[j] + k_in[j];
            let g_t = g_i + g_p;
            if g_i < 1e-30 || g_p < 1e-30 || g_t < 1e-30 {
                return;
            }
            let t = rpw[j] / (g_i * g_p * g_t);
            let q = t * (w0i / g_i + w0_in[j] / g_p + (w0i + w0_in[j]) / g_t);
            *fx += q * dx;
            *fy += q * dy;
            *fz += q * dz;
        };

    // Outer rows are independent — parallel map, serial inner loop.
    let rows = map_rows(n_out, |i| {
        if !active_out[i] {
            return [0.0f64; 3];
        }
        let xi = xyz_out[i];
        let w0i = w0_out[i];
        let ki = k_out[i];
        let mut fx = 0.0f64;
        let mut fy = 0.0f64;
        let mut fz = 0.0f64;
        match &cells {
            None => {
                for j in 0..n_in {
                    if !active_in[j] {
                        continue;
                    }
                    accum(j, w0i, ki, xi, &mut fx, &mut fy, &mut fz);
                }
            }
            Some(cl) => {
                let mut buf: Vec<usize> = Vec::new();
                cl.neighbors_into(xi, &mut buf);
                for &j in &buf {
                    accum(j, w0i, ki, xi, &mut fx, &mut fy, &mut fz);
                }
            }
        }
        [-3.0 * fx, -3.0 * fy, -3.0 * fz]
    });

    let mut f = ndarray::Array2::<f64>::zeros((n_out, 3));
    for (i, row) in rows.iter().enumerate() {
        f[(i, 0)] = row[0];
        f[(i, 1)] = row[1];
        f[(i, 2)] = row[2];
    }
    f
}

// ---------------------------------------------------------------------------
// Short-range damping of the VV10 kernel (MP2-V, JCTC 11, 4159 (2015) Eq. 11)
// ---------------------------------------------------------------------------

/// Multiplicative short-range damping applied to the VV10 pair kernel.
///
/// Plain VV10 (`None` at the call sites) integrates the bare kernel
/// `Φ_VV10(|r−r'|)`. When VV10 is used to *paste back* the long-range tail
/// that an attenuated correlation method deleted, the short-range part of
/// `Φ_VV10` double-counts correlation the wave-function method already has.
/// Goldey, Belzunces & Head-Gordon (JCTC 11, 4159 (2015), Eq. 11) remove it
/// with a multiplicative factor built from the SAME `r0` used to attenuate
/// the MP2 correlation:
///
/// ```text
///   E_nl = ∫dr ρ(r) ∫dr' ρ(r') Φ_VV10(|r−r'|, b, C) · [1 − terfc(|r−r'|, r0)²]
///   terf(R, r0)  = ½ [ erf((R−r0)/(r0√2)) + erf((R+r0)/(r0√2)) ]
///   terfc(R, r0) = 1 − terf(R, r0)
/// ```
///
/// The factor → 0 as R → 0 (terfc → 1: fully damped, no double counting) and
/// → 1 as R → ∞ (terfc → 0: the full VV10 tail survives), which is exactly the
/// complement of what attenuated MP2 keeps.
///
/// # What is and is not damped
///
/// ferric (following PySCF) writes the energy as
/// `E_nl = Σ_g w_g ρ_g (β + ½ f_g)` where `β > 0` is a **local** self-energy
/// constant and `f_g < 0` is the **nonlocal** pair integral. Eq. 11 damps
/// `Φ_VV10` — the kernel *inside* the double integral — so only `f` is scaled;
/// `β` carries no `|r − r'|` and is not a pair quantity. Consequence worth
/// stating because it inverts the naive expectation: damping makes `f` less
/// negative, so the *total* `E_nl` goes **UP**, not down. The attractive
/// dispersion the term supplies is a difference effect (dimer minus monomers),
/// not the sign of the absolute number.
///
/// Also note the damping cannot vanish exactly at any finite `r0`: the pair sum
/// includes the `p = i` self-pair at exactly `R = 0`, where the factor is 0 for
/// **every** `r0 > 0`. So the `r0 → 0` limit converges to a small nonzero FLOOR
/// (that one always-fully-damped term), not to plain VV10. Measured on
/// water/cc-pVDZ: the residual saturates at 9.05e-6 Ha — 0.05% of E_nl — for
/// every `r0 ≤ 1e-3` Bohr. Asserted in `ferric-mp2`'s
/// `damping_vanishes_as_r0_goes_to_zero`. Use `Vv10Damping::None`, not a tiny
/// `r0`, when you want undamped VV10.
///
/// `r0` is in **Bohr** (the same length unit as the grid coordinates); the
/// paper quotes it in Å, so callers must convert.
#[derive(Debug, Clone, Copy)]
pub enum Vv10Damping {
    /// Bare VV10 kernel — the historical behavior, bit-identical to the
    /// pre-damping code path (the damping factor is never even evaluated).
    None,
    /// `1 − terfc(R; r0, ω)²` with `r0` in Bohr (MP2-V Eq. 11).
    Terfc {
        /// Range-separation length r0 in **Bohr**.
        r0_bohr: f64,
        /// Seam sharpness ω in **Bohr⁻¹**, decoupled from r0 (2026-08:
        /// `terf(R; r0, ω) = ½[erf(ω(R−r0)) + erf(ω(R+r0))]`, matching
        /// `Operator::terfc_with_omega`). `None` keeps the Dutoi curvature
        /// link ω = 1/(r0√2) — the published MP2-V form — and is evaluated
        /// through the exact pre-decoupling arithmetic (byte-identical to
        /// the historical `Terfc { r0_bohr }` behavior).
        ///
        /// When VV10 pastes the tail back for a decoupled-sharpness
        /// attenuated MP2, this MUST carry the same ω as the MP2 operator —
        /// the two halves of Eq. 11 diverging silently double-counts the
        /// correlation in the seam region. `AttVv10Config` derives it in
        /// lockstep; set it by hand only if you are building the damping
        /// directly.
        omega_bohr_inv: Option<f64>,
    },
}

impl Vv10Damping {
    /// The damping factor at squared pair distance `r2` (Bohr²).
    ///
    /// Takes `r2` rather than `r` because the pair loop already has `r2` and
    /// the `None` arm must not pay for a `sqrt`.
    #[inline]
    fn factor_from_r2(&self, r2: f64) -> f64 {
        match *self {
            Vv10Damping::None => 1.0,
            Vv10Damping::Terfc {
                r0_bohr,
                omega_bohr_inv,
            } => {
                // Beyond `r_one` the factor is EXACTLY 1.0 in f64 (see
                // `damping_r_one`): skipping the two erf evaluations is
                // byte-identical, not an approximation.
                let r_one = damping_r_one(r0_bohr, omega_bohr_inv);
                if r2 > r_one * r_one {
                    return 1.0;
                }
                // The `None` arm keeps the original linked-width arithmetic
                // (byte-identical to the pre-decoupling code path).
                let tc = terfc_dispatch(r2.sqrt(), r0_bohr, omega_bohr_inv);
                1.0 - tc * tc
            }
        }
    }

    /// True when this damping is the identity (lets callers keep the exact
    /// original arithmetic instead of multiplying by a literal 1.0).
    #[inline]
    fn is_none(&self) -> bool {
        matches!(self, Vv10Damping::None)
    }
}

/// Distance beyond which `1 - terfc^2` is exactly 1.0 in double precision:
/// terfc < 1e-12 there, so tc*tc << ulp(1)/2 and `1 - tc*tc` rounds to 1.0
/// bit-for-bit. Asserted by `damping_skip_beyond_r_one_is_bit_exact`.
fn damping_r_one(r0: f64, omega: Option<f64>) -> f64 {
    let width = match omega {
        None => r0 * std::f64::consts::SQRT_2,
        Some(w) => 1.0 / w,
    };
    r0 + DAMP_ONE_SIGMAS * width
}

/// terfc with the linked (`None`) or decoupled (`Some(omega)`) seam width;
/// the `None` arm is the original linked arithmetic, untouched.
#[inline]
fn terfc_dispatch(r: f64, r0: f64, omega: Option<f64>) -> f64 {
    match omega {
        None => terfc_scalar(r, r0),
        Some(w) => terfc_scalar_decoupled(r, r0, w),
    }
}

/// `terf(r, r0) = ½[erf((r−r0)/(r0√2)) + erf((r+r0)/(r0√2))]`, the "tempered"
/// long-range switching function of Dutoi/Goldey; `terfc = 1 − terf`.
///
/// Matches [`ferric_integrals::operator::Operator::terfc`]'s convention
/// (curvature constraint `r0·ω = 1/√2`) — this is the same real-space function
/// whose two-electron integrals that operator evaluates, re-derived here so
/// `ferric-dft` needs no dependency on the integrals crate's operator module.
#[inline]
fn terfc_scalar(r: f64, r0: f64) -> f64 {
    let s = r0 * std::f64::consts::SQRT_2;
    let terf = 0.5 * (erf((r - r0) / s) + erf((r + r0) / s));
    1.0 - terf
}

/// `terf(r; r0, ω) = ½[erf(ω(r−r0)) + erf(ω(r+r0))]` with the sharpness ω
/// DECOUPLED from r0 (no curvature link); `terfc = 1 − terf`. At the linked
/// ω = 1/(r0√2) this reproduces [`terfc_scalar`] to the last ulp or two
/// (multiply-by-reciprocal vs divide), which is why the linked path keeps its
/// own arithmetic. Matches `Operator::terfc_with_omega`'s convention.
#[inline]
fn terfc_scalar_decoupled(r: f64, r0: f64, omega: f64) -> f64 {
    let terf = 0.5 * (erf(omega * (r - r0)) + erf(omega * (r + r0)));
    1.0 - terf
}

/// Everything the single VV10 pair-sum traversal yields.
struct Vv10Internal {
    e_nl: f64,
    vrho: Vec<f64>,
    vsig: Vec<f64>,
    /// Per-grid-point weight derivative ∂E_nl/∂W_g = ρ_g (β + f_g); 0.0 on
    /// inactive points. Not the energy density β + ½ f_g: W_g is also the
    /// partner weight in every f_p, which doubles the pair part.
    de_dw: Vec<f64>,
    active: Vec<bool>,
    /// Exact point-point kernel evaluations in the pair sum.
    pairs_near: u64,
    /// Point-cell (aggregated far-field) kernel evaluations.
    pairs_far: u64,
}

/// Internal: compute (E_nl, vrho, vsig, ∂E/∂W, active) on a single grid, using
/// the production distance cutoff (`NLC_CUTOFF_BOHR`) for large grids.
fn vv10_internal(grid: &[GridPoint], dens: &DensityGrid, params: &Vv10Params) -> Vv10Internal {
    vv10_internal_cutoff(grid, dens, params, Some(NLC_CUTOFF_BOHR), Vv10Damping::None)
}

/// Internal core with an explicit cutoff policy (test seam):
///   * `cutoff = Some(edge)` — cell-list screening at `edge` Bohr for grids
///     ≥ `CELL_LIST_MIN_PTS` (the production path).
///   * `cutoff = None` — exact dense O(npts²) pair sum, no screening; used by
///     the bounded-error tests as the reference "exact" energy.
fn vv10_internal_cutoff(
    grid: &[GridPoint],
    dens: &DensityGrid,
    params: &Vv10Params,
    cutoff: Option<f64>,
    damping: Vv10Damping,
) -> Vv10Internal {
    vv10_internal_screened(grid, dens, params, cutoff, damping, None)
}

/// Core pair-sum. `screen = None` is the historical behaviour (dense below
/// `CELL_LIST_MIN_PTS`, 3x3x3 cell list of edge `cutoff` above) and is
/// byte-identical to the pre-`Vv10Screen` code. `screen = Some(_)` OVERRIDES
/// `cutoff` and always uses the explicit near/far scheme of [`Vv10Screen`].
fn vv10_internal_screened(
    grid: &[GridPoint],
    dens: &DensityGrid,
    params: &Vv10Params,
    cutoff: Option<f64>,
    damping: Vv10Damping,
    screen: Option<Vv10Screen>,
) -> Vv10Internal {
    let npts = dens.rho.len();
    let b_vv = params.b;
    let c_vv = params.c;
    let pi = std::f64::consts::PI;
    let pi43 = 4.0 * pi / 3.0;
    let k_vv = b_vv * 1.5 * pi * (9.0 * pi).powf(-1.0 / 6.0);
    let beta = (3.0 / (b_vv * b_vv)).powf(0.75) / 32.0;

    // Per-point setup (ω₀, κ and their derivatives): sqrt/powf transcendentals
    // per point, each point independent and write-once into its own slot g —
    // parallel map is bit-identical to the serial loop by construction
    // (index-order-preserving collect, no cross-point accumulation).
    #[derive(Clone, Copy)]
    struct PointSetup {
        active: bool,
        rho: f64,
        w0: f64,
        kp: f64,
        dw0_dr: f64,
        dw0_dg: f64,
        dk_dr: f64,
        xyz: [f64; 3],
        rho_w: f64,
    }
    let setup_point = |g: usize| -> PointSetup {
        let mut p = PointSetup {
            active: false,
            rho: 0.0,
            w0: 0.0,
            kp: 0.0,
            dw0_dr: 0.0,
            dw0_dg: 0.0,
            dk_dr: 0.0,
            xyz: [0.0; 3],
            rho_w: 0.0,
        };
        let r = dens.rho[g];
        let s = dens.sigma[g];
        if r < RHO_THRESH {
            return p;
        }
        p.active = true;
        p.rho = r;
        p.xyz = grid[g].xyz;
        p.rho_w = r * grid[g].weight;
        let w0tmp = c_vv * (s / (r * r)).powi(2);
        let w0sq = w0tmp + pi43 * r;
        p.w0 = w0sq.sqrt();
        p.kp = k_vv * r.powf(1.0 / 6.0);
        p.dk_dr = p.kp / 6.0;
        p.dw0_dr = (0.5 * pi43 * r - 2.0 * w0tmp) / p.w0;
        // ρ·∂ω₀/∂σ = C·σ/(ρ³ω₀) (PySCF's `W0tmp·R/(G·W0)` without the 1/σ),
        // for EVERY active point: ω₀ depends on σ wherever ρ is active, so
        // gating this on σ would leave E_nl's σ-dependence out of V_nl.
        p.dw0_dg = c_vv * s / (r * r * r * p.w0);
        p
    };
    let setup = map_rows(npts, setup_point);

    let mut rho = vec![0.0_f64; npts];
    let mut w0 = vec![0.0_f64; npts];
    let mut kp = vec![0.0_f64; npts];
    let mut dw0_dr = vec![0.0_f64; npts];
    let mut dw0_dg = vec![0.0_f64; npts];
    let mut dk_dr = vec![0.0_f64; npts];
    let mut active = vec![false; npts];
    let mut xyz = vec![[0.0_f64; 3]; npts];
    let mut rho_w = vec![0.0_f64; npts];
    for (g, p) in setup.iter().enumerate() {
        active[g] = p.active;
        rho[g] = p.rho;
        w0[g] = p.w0;
        kp[g] = p.kp;
        dw0_dr[g] = p.dw0_dr;
        dw0_dg[g] = p.dw0_dg;
        dk_dr[g] = p.dk_dr;
        xyz[g] = p.xyz;
        rho_w[g] = p.rho_w;
    }

    // Pair sum: outer rows independent → parallel map; inner loop serial so
    // each row's accumulation order matches the serial code.
    //
    // Small grids run the exact dense O(npts²) loop over all partners; large
    // grids build a cell list (edge = NLC_CUTOFF_BOHR) and visit only the 27
    // neighboring cells per row, dropping pairs beyond the cutoff. Retained
    // partners are visited in ascending index order in both paths, so the kept
    // per-row summation is bit-identical between dense and cell-list — the only
    // difference is the (bounded, < 1e-8 Ha) omission of R > R_cut pairs.
    let use_cells = matches!(cutoff, Some(_)) && npts >= CELL_LIST_MIN_PTS;
    let cells = match (screen, cutoff) {
        (Some(sc), _) => Some(CellList::build(&xyz, &active, sc.cell_edge())),
        (None, Some(edge)) if use_cells => Some(CellList::build(&xyz, &active, edge)),
        _ => None,
    };
    // Far-field aggregates (only for `Vv10Screen { far_field: true }`).
    let far = match (screen, &cells) {
        (Some(sc), Some(cl)) if sc.far_field => Some(FarCells::build(cl, &xyz, &rho_w, &w0, &kp)),
        _ => None,
    };
    let near_k: i64 = screen.map_or(1, |s| s.near_shells.max(1) as i64);

    // Per-pair kernel accumulation into (fi, ui, wi) for outer point i and
    // partner p. Shared by the dense and cell-list paths so the arithmetic is
    // provably identical.
    //
    // `damping` multiplies the whole pair contribution by a function of the
    // pair distance ONLY (see `Vv10Damping`). Because it does not depend on ρ
    // or σ, the same factor carries through the ρ/σ chain rule unchanged, so
    // scaling `t` alone damps the energy AND both potentials consistently.
    // The `Vv10Damping::None` branch skips the multiply entirely, so the
    // undamped path is bit-identical to the pre-damping code.
    let damped = !damping.is_none();
    let table = match (screen, damping) {
        (Some(sc), Vv10Damping::Terfc { .. }) if sc.fast_damping => {
            Some(DampTable::build(&damping))
        }
        _ => None,
    };
    let factor = |r2: f64| -> f64 {
        match &table {
            Some(t) => t.eval(r2),
            None => damping.factor_from_r2(r2),
        }
    };
    let accum =
        |p: usize, w0i: f64, ki: f64, xi: [f64; 3], fi: &mut f64, ui: &mut f64, wi: &mut f64| {
            #[cfg(test)]
            count_pair_visit();
            let dx = xyz[p][0] - xi[0];
            let dy = xyz[p][1] - xi[1];
            let dz = xyz[p][2] - xi[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let gp_val = r2 * w0[p] + kp[p];
            let gi_val = r2 * w0i + ki;
            let gt_val = gi_val + gp_val;
            if gi_val < 1e-30 || gp_val < 1e-30 || gt_val < 1e-30 {
                return;
            }
            let t = if damped {
                rho_w[p] * factor(r2) / (gi_val * gp_val * gt_val)
            } else {
                rho_w[p] / (gi_val * gp_val * gt_val)
            };
            *fi += t;
            let t_u = t * (1.0 / gi_val + 1.0 / gt_val);
            *ui += t_u;
            *wi += t_u * r2;
        };

    let row_fn = |i: usize| -> (f64, f64, f64, u64, u64) {
        if !active[i] {
            return (0.0_f64, 0.0_f64, 0.0_f64, 0, 0);
        }
        let xi = xyz[i];
        let w0i = w0[i];
        let ki = kp[i];
        let mut fi = 0.0_f64;
        let mut ui = 0.0_f64;
        let mut wi = 0.0_f64;
        let mut n_near = 0u64;
        let mut n_far = 0u64;
        match &cells {
            None => {
                for p in 0..npts {
                    if !active[p] {
                        continue;
                    }
                    n_near += 1;
                    accum(p, w0i, ki, xi, &mut fi, &mut ui, &mut wi);
                }
            }
            Some(cl) => {
                // Per-row neighbor buffer (thread-local by construction: this
                // closure body runs on one row at a time within a thread).
                let mut buf: Vec<usize> = Vec::new();
                cl.neighbors_radius_into(xi, near_k, screen.is_none(), &mut buf);
                n_near = buf.len() as u64;
                for &p in &buf {
                    // active[p] is guaranteed (only active points are binned).
                    accum(p, w0i, ki, xi, &mut fi, &mut ui, &mut wi);
                }
                if let Some(fc) = &far {
                    let ci = CellList::cell_coord(&cl.origin, cl.inv_edge, &cl.dims, xi);
                    for c in 0..fc.q.len() {
                        let cc = fc.coord[c];
                        if (cc[0] - ci[0]).abs() <= near_k
                            && (cc[1] - ci[1]).abs() <= near_k
                            && (cc[2] - ci[2]).abs() <= near_k
                        {
                            continue; // handled exactly above
                        }
                        n_far += 1;
                        let dx = fc.xyz[c][0] - xi[0];
                        let dy = fc.xyz[c][1] - xi[1];
                        let dz = fc.xyz[c][2] - xi[2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        let gp_val = r2 * fc.w0[c] + fc.kp[c];
                        let gi_val = r2 * w0i + ki;
                        let gt_val = gi_val + gp_val;
                        let t = if damped {
                            fc.q[c] * factor(r2) / (gi_val * gp_val * gt_val)
                        } else {
                            fc.q[c] / (gi_val * gp_val * gt_val)
                        };
                        fi += t;
                        let t_u = t * (1.0 / gi_val + 1.0 / gt_val);
                        ui += t_u;
                        wi += t_u * r2;
                    }
                }
            }
        }
        (-1.5 * fi, ui, wi, n_near, n_far)
    };
    let fuw = map_rows(npts, row_fn);

    // Finalization left serial: ~10 flops/point next to the O(npts²) pair sum
    // above, and the e_nl scalar fold would have to be re-associated to go
    // parallel — no win to buy with that risk.
    let mut vrho = vec![0.0_f64; npts];
    let mut vsig = vec![0.0_f64; npts];
    let mut de_dw = vec![0.0_f64; npts];
    let mut e_nl = 0.0_f64;
    let mut pairs_near = 0u64;
    let mut pairs_far = 0u64;
    for g in 0..npts {
        if !active[g] {
            continue;
        }
        let (f_g, u_g, w_g, nn, nf) = fuw[g];
        pairs_near += nn;
        pairs_far += nf;
        let exc_g = beta + 0.5 * f_g;
        de_dw[g] = rho[g] * (beta + f_g);
        vrho[g] = beta + f_g + 1.5 * (u_g * dk_dr[g] + w_g * dw0_dr[g]);
        vsig[g] = 1.5 * w_g * dw0_dg[g];
        e_nl += grid[g].weight * rho[g] * exc_g;
    }
    Vv10Internal {
        e_nl,
        vrho,
        vsig,
        de_dw,
        active,
        pairs_near,
        pairs_far,
    }
}

/// Energy-only VV10 pair sum for MANY `(damping, b)` combinations at once.
///
/// Returns `e[a][k]` = E_nl for `dampings[a]` and `bs[k]` at fixed `C` on the
/// same grid/density. One cell-list traversal serves every combination: the
/// pair geometry (`r²`, neighbor search) is shared, the damping factor `D_a(R)`
/// (two `erf` evaluations — the dominant per-pair cost) is evaluated once per
/// damping per pair, and the b-dependent `g_i·g_p·g_t` denominators once per b
/// per pair. This is what makes refitting `b` along a valley cost one pair sum
/// instead of `len(bs)`.
///
/// Arithmetic per `(a, k)` is the SAME expression, in the SAME summation order,
/// as [`compute_vv10_damped_energy_and_potentials`], so a 1×1 call is
/// bit-identical to it (the exactness anchor, asserted in the tests). No
/// potentials are produced — energy only, post-HF use.
pub fn compute_vv10_damped_energy_scan(
    grid: &[GridPoint],
    dens: &DensityGrid,
    c: f64,
    bs: &[f64],
    dampings: &[Vv10Damping],
) -> Vec<Vec<f64>> {
    let w: Vec<Vv10Weight> = dampings.iter().map(|d| Vv10Weight::Damping(*d)).collect();
    compute_vv10_weighted_energy_scan(grid, dens, c, bs, &w)
}

/// A multiplicative pair-kernel weight for RESEARCH comparisons of alternative
/// short-range VV10 constructions (benchmarks/a24-mp2v-refit, Addendum A).
/// `Damping` is the production Eq. 11 path; `TerfPower` multiplies the kernel
/// by `terf(R; r0, ω)^power` with `terf = 1 - terfc` (power 1: V_A, power 2:
/// V_B). Not used by any production path.
#[derive(Debug, Clone, Copy)]
pub enum Vv10Weight {
    /// The production damping: factor `1` for [`Vv10Damping::None`],
    /// `1 − terfc²` for the terfc damping.
    Damping(Vv10Damping),
    /// Factor `(1 − terfc(R; r0, ω))^power`.
    TerfPower {
        /// terfc seam centre `r0` (Bohr).
        r0_bohr: f64,
        /// Decoupled seam parameter ω (Bohr⁻¹); `None` uses the width linked
        /// to `r0`.
        omega_bohr_inv: Option<f64>,
        /// Exponent applied to `terf = 1 − terfc`.
        power: i32,
    },
}

impl Vv10Weight {
    #[inline]
    fn factor_from_r2(&self, r2: f64) -> f64 {
        match *self {
            Vv10Weight::Damping(d) => d.factor_from_r2(r2),
            Vv10Weight::TerfPower {
                r0_bohr,
                omega_bohr_inv,
                power,
            } => {
                let r = r2.sqrt();
                let tc = match omega_bohr_inv {
                    None => terfc_scalar(r, r0_bohr),
                    Some(w) => terfc_scalar_decoupled(r, r0_bohr, w),
                };
                (1.0 - tc).powi(power)
            }
        }
    }
    #[inline]
    fn is_identity(&self) -> bool {
        matches!(self, Vv10Weight::Damping(d) if d.is_none())
    }
}

/// [`compute_vv10_damped_energy_scan`] generalised to [`Vv10Weight`] kernels.
pub fn compute_vv10_weighted_energy_scan(
    grid: &[GridPoint],
    dens: &DensityGrid,
    c: f64,
    bs: &[f64],
    dampings: &[Vv10Weight],
) -> Vec<Vec<f64>> {
    let npts = dens.rho.len();
    let nb = bs.len();
    let na = dampings.len();
    let pi = std::f64::consts::PI;
    let pi43 = 4.0 * pi / 3.0;
    let k_vv: Vec<f64> = bs
        .iter()
        .map(|&b| b * 1.5 * pi * (9.0 * pi).powf(-1.0 / 6.0))
        .collect();
    let beta: Vec<f64> = bs
        .iter()
        .map(|&b| (3.0 / (b * b)).powf(0.75) / 32.0)
        .collect();

    let mut active = vec![false; npts];
    let mut w0 = vec![0.0_f64; npts];
    let mut kp = vec![vec![0.0_f64; npts]; nb];
    let mut xyz = vec![[0.0_f64; 3]; npts];
    let mut rho_w = vec![0.0_f64; npts];
    for g in 0..npts {
        let r = dens.rho[g];
        if r < RHO_THRESH {
            continue;
        }
        let s = dens.sigma[g];
        active[g] = true;
        xyz[g] = grid[g].xyz;
        rho_w[g] = r * grid[g].weight;
        let w0sq = c * (s / (r * r)).powi(2) + pi43 * r;
        w0[g] = w0sq.sqrt();
        for k in 0..nb {
            kp[k][g] = k_vv[k] * r.powf(1.0 / 6.0);
        }
    }
    let cells =
        (npts >= CELL_LIST_MIN_PTS).then(|| CellList::build(&xyz, &active, NLC_CUTOFF_BOHR));
    // kp point-major (`kpt[p * nb + k]`): the pair loop reads all b at one p.
    let mut kpt = vec![0.0_f64; npts * nb];
    for (k, kk) in kp.iter().enumerate() {
        for (p, &v) in kk.iter().enumerate() {
            kpt[p * nb + k] = v;
        }
    }

    let row_fn = |i: usize| -> Vec<f64> {
        let mut acc = vec![0.0_f64; na * nb];
        if !active[i] {
            return acc;
        }
        let xi = xyz[i];
        let w0i = w0[i];
        let mut den = vec![0.0_f64; nb];
        let mut ok = vec![false; nb];
        let kpi: Vec<f64> = (0..nb).map(|k| kp[k][i]).collect();
        // The per-b loops below are branch-free so they vectorize: a pair
        // whose denominator is unusable adds +0.0 instead of being skipped.
        // Every kept term is the same `t_num / den` in the same order, and
        // the accumulators are never -0.0 (all terms are >= 0), so the result
        // is bit-identical to the skipping loop and to the single-combination
        // kernel (`energy_scan_matches_single_combination_bitwise`).
        let mut visit = |p: usize, acc: &mut Vec<f64>| {
            let dx = xyz[p][0] - xi[0];
            let dy = xyz[p][1] - xi[1];
            let dz = xyz[p][2] - xi[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let (r2w0p, r2w0i) = (r2 * w0[p], r2 * w0i);
            let mut any = false;
            for (k, (dk, okk)) in den.iter_mut().zip(ok.iter_mut()).enumerate() {
                let gp_val = r2w0p + kpt[p * nb + k];
                let gi_val = r2w0i + kpi[k];
                let gt_val = gi_val + gp_val;
                *okk = !(gi_val < 1e-30 || gp_val < 1e-30 || gt_val < 1e-30);
                *dk = gi_val * gp_val * gt_val;
                any |= *okk;
            }
            if !any {
                return;
            }
            for (d, row) in dampings.iter().zip(acc.chunks_exact_mut(nb)) {
                let t_num = if d.is_identity() {
                    rho_w[p]
                } else {
                    rho_w[p] * d.factor_from_r2(r2)
                };
                for ((a, &dk), &okk) in row.iter_mut().zip(&den).zip(&ok) {
                    let q = t_num / dk;
                    *a += if okk { q } else { 0.0 };
                }
            }
        };
        match &cells {
            None => {
                for p in 0..npts {
                    if active[p] {
                        visit(p, &mut acc);
                    }
                }
            }
            Some(cl) => {
                let mut buf: Vec<usize> = Vec::new();
                cl.neighbors_into(xi, &mut buf);
                for &p in &buf {
                    visit(p, &mut acc);
                }
            }
        }
        acc
    };
    let rows = map_rows(npts, row_fn);

    let mut e = vec![vec![0.0_f64; nb]; na];
    for g in 0..npts {
        if !active[g] {
            continue;
        }
        for a in 0..na {
            for k in 0..nb {
                let f_g = -1.5 * rows[g][a * nb + k];
                let exc_g = beta[k] + 0.5 * f_g;
                e[a][k] += grid[g].weight * dens.rho[g] * exc_g;
            }
        }
    }
    e
}

/// Compute the VV10 energy contribution and add the matrix V_nl to `f`.
///
/// Convenience wrapper over [`add_vv10_scratch`] that allocates a fresh scratch
/// — fine for one-shot callers; SCF loops should hold a [`VxcScratch`] and call
/// the `_scratch` variant to skip the per-iteration `(nbf, npts)` allocation.
pub fn add_vv10(
    grid: &[GridPoint],
    chi: &Array2<f64>,  // (nbf, npts)
    dchi: &Array3<f64>, // (3, nbf, npts)
    dens: &DensityGrid,
    params: &Vv10Params,
    f: &mut Array2<f64>,
) -> f64 {
    add_vv10_scratch(grid, chi, dchi, dens, params, f, &mut VxcScratch::new())
}

/// VV10 energy + V_nl assembly with caller-owned scratch (see [`VxcScratch`]).
///
/// Single-grid implementation: the NLC grid serves as both outer (integration)
/// and inner (kernel partner) points. O(N²) in grid size. The `(nbf, npts)`
/// pre-scaled-χ scratch is refilled per GEMM operand; holding it across SCF
/// iterations (via `KsXc::scratch`) removes the per-iteration allocation that
/// the semilocal path already amortizes.
pub fn add_vv10_scratch(
    grid: &[GridPoint],
    chi: &Array2<f64>,  // (nbf, npts)
    dchi: &Array3<f64>, // (3, nbf, npts)
    dens: &DensityGrid,
    params: &Vv10Params,
    f: &mut Array2<f64>,
    scratch: &mut VxcScratch,
) -> f64 {
    let (nbf, npts) = chi.dim();
    debug_assert_eq!(dchi.dim(), (3, nbf, npts));
    debug_assert_eq!(dens.rho.len(), npts);

    // Compute energy + per-point potentials via the shared pair-sum routine.
    let out = vv10_internal(grid, dens, params);
    let Vv10Internal {
        e_nl,
        vrho,
        vsig,
        active,
        ..
    } = out;

    // V_nl matrix contribution — same GEMM pattern as semilocal V_xc.
    //   LDA-like piece: V_μν += Σ_g w_g · vrho_g · χ_μg · χ_νg
    //   GGA-like piece: V_μν += Σ_g 2·w_g · vsig_g · Σ_axis ∇ρ_axis_g ·
    //                           [χ_μg · ∂_axis χ_νg + χ_νg · ∂_axis χ_μg]
    // One reused scratch buffer serves all four GEMM operands (refilled per use).
    let buf = scratch.ensure((nbf, npts));

    let s: Array1<f64> = (0..npts)
        .map(|g| {
            if active[g] {
                grid[g].weight * vrho[g]
            } else {
                0.0
            }
        })
        .collect();
    scale_columns_into(chi.view(), &s, buf);
    // Digestion GEMM (nbf, npts)·(npts, nbf), outside any rayon region — this
    // whole function runs once per KS iteration at the top level (called from
    // ks.rs, never from inside map_rows' rayon fan-out above). Opt-in BLAS
    // raise via FERRIC_BLAS_THREADS (default: the rayon pool size; 1 on a rayon worker); mirrors
    // vxc.rs's semilocal_vxc_closed_scratch idiom exactly.
    let mut v_nl: Array2<f64> = with_blas_threads(opt_in_blas_threads(), || buf.dot(&chi.t()));

    for axis in 0..3 {
        let dchi_axis = dchi.index_axis(Axis(0), axis);
        let f_ax: Array1<f64> = (0..npts)
            .map(|g| {
                if active[g] {
                    2.0 * grid[g].weight * vsig[g] * dens.grad[(axis, g)]
                } else {
                    0.0
                }
            })
            .collect();
        scale_columns_into(chi.view(), &f_ax, buf);
        // Same opt-in-raise digestion GEMM as the LDA-like piece above.
        let m_axis: Array2<f64> =
            with_blas_threads(opt_in_blas_threads(), || buf.dot(&dchi_axis.t()));
        v_nl = v_nl + &m_axis + &m_axis.t();
    }

    // Symmetrize and accumulate.
    let v_nl_sym = 0.5 * (&v_nl + &v_nl.t());
    *f += &v_nl_sym;

    e_nl
}

// ---------------------------------------------------------------------------
// Linear response of V_nl (the VV10 f_xc kernel)
// ---------------------------------------------------------------------------

/// A value and its directional derivative (forward-mode dual number), for
/// differentiating the V_nl pair sum exactly as implemented.
#[derive(Clone, Copy, Debug)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    const fn c(v: f64) -> Self {
        Dual { v, d: 0.0 }
    }
    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        Dual {
            v: r,
            d: 0.5 * self.d / r,
        }
    }
    fn powf(self, e: f64) -> Self {
        let p = self.v.powf(e);
        Dual {
            v: p,
            d: e * p / self.v * self.d,
        }
    }
    fn sq(self) -> Self {
        self * self
    }
    fn recip(self) -> Self {
        Dual {
            v: 1.0 / self.v,
            d: -self.d / (self.v * self.v),
        }
    }
}

impl std::ops::Add for Dual {
    type Output = Dual;
    fn add(self, o: Dual) -> Dual {
        Dual {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }
}
impl std::ops::Sub for Dual {
    type Output = Dual;
    fn sub(self, o: Dual) -> Dual {
        Dual {
            v: self.v - o.v,
            d: self.d - o.d,
        }
    }
}
impl std::ops::Mul for Dual {
    type Output = Dual;
    fn mul(self, o: Dual) -> Dual {
        Dual {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
        }
    }
}
impl std::ops::Mul<Dual> for f64 {
    type Output = Dual;
    fn mul(self, o: Dual) -> Dual {
        Dual {
            v: self * o.v,
            d: self * o.d,
        }
    }
}
impl std::ops::Div for Dual {
    type Output = Dual;
    fn div(self, o: Dual) -> Dual {
        let q = self.v / o.v;
        Dual {
            v: q,
            d: (self.d - q * o.d) / o.v,
        }
    }
}
impl std::ops::AddAssign for Dual {
    fn add_assign(&mut self, o: Dual) {
        *self = *self + o;
    }
}

/// Per-point VV10 setup of [`vv10_internal_screened`] in dual numbers.
#[derive(Clone, Copy)]
struct DualSetup {
    w0: Dual,
    kp: Dual,
    dw0_dr: Dual,
    dw0_dg: Dual,
    dk_dr: Dual,
    rho_w: Dual,
}

/// `(vrho, vsig)` of the production V_nl at `dens` and their directional
/// derivatives along `(drho, dsigma)`: the same active set, pair set (dense
/// below `CELL_LIST_MIN_PTS`, the `NLC_CUTOFF_BOHR` cell list above) and
/// guards as [`vv10_internal`], so the tangent is the exact derivative of the
/// V_nl the SCF uses. The active mask is held at the reference.
fn vv10_potential_tangent(
    grid: &[GridPoint],
    dens: &DensityGrid,
    drho: &[f64],
    dsigma: &[f64],
    params: &Vv10Params,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let npts = dens.rho.len();
    let (b_vv, c_vv) = (params.b, params.c);
    let pi = std::f64::consts::PI;
    let pi43 = 4.0 * pi / 3.0;
    let k_vv = b_vv * 1.5 * pi * (9.0 * pi).powf(-1.0 / 6.0);
    let beta = (3.0 / (b_vv * b_vv)).powf(0.75) / 32.0;

    let active: Vec<bool> = (0..npts).map(|g| dens.rho[g] >= RHO_THRESH).collect();
    let xyz: Vec<[f64; 3]> = grid.iter().map(|gp| gp.xyz).collect();
    let zero = DualSetup {
        w0: Dual::c(0.0),
        kp: Dual::c(0.0),
        dw0_dr: Dual::c(0.0),
        dw0_dg: Dual::c(0.0),
        dk_dr: Dual::c(0.0),
        rho_w: Dual::c(0.0),
    };
    let setup: Vec<DualSetup> = map_rows(npts, |g| {
        if !active[g] {
            return zero;
        }
        let r = Dual {
            v: dens.rho[g],
            d: drho[g],
        };
        let s = Dual {
            v: dens.sigma[g],
            d: dsigma[g],
        };
        let w0tmp = c_vv * (s / (r * r)).sq();
        let w0 = (w0tmp + pi43 * r).sqrt();
        let kp = k_vv * r.powf(1.0 / 6.0);
        let dw0_dg = Dual::c(c_vv) * s / (r * r * r * w0);
        DualSetup {
            w0,
            kp,
            dw0_dr: (0.5 * pi43 * r - 2.0 * w0tmp) / w0,
            dw0_dg,
            dk_dr: (1.0 / 6.0) * kp,
            rho_w: grid[g].weight * r,
        }
    });

    let cells =
        (npts >= CELL_LIST_MIN_PTS).then(|| CellList::build(&xyz, &active, NLC_CUTOFF_BOHR));
    let row_fn = |i: usize| -> (Dual, Dual, Dual) {
        let (mut fi, mut ui, mut wi) = (Dual::c(0.0), Dual::c(0.0), Dual::c(0.0));
        if !active[i] {
            return (fi, ui, wi);
        }
        let (xi, si) = (xyz[i], setup[i]);
        let mut pair = |p: usize| {
            let dx = xyz[p][0] - xi[0];
            let dy = xyz[p][1] - xi[1];
            let dz = xyz[p][2] - xi[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let sp = setup[p];
            let gp = r2 * sp.w0 + sp.kp;
            let gi = r2 * si.w0 + si.kp;
            let gt = gi + gp;
            if gi.v < 1e-30 || gp.v < 1e-30 || gt.v < 1e-30 {
                return;
            }
            let t = sp.rho_w / (gi * gp * gt);
            fi += t;
            let t_u = t * (gi.recip() + gt.recip());
            ui += t_u;
            wi += r2 * t_u;
        };
        match &cells {
            None => (0..npts).filter(|&p| active[p]).for_each(&mut pair),
            Some(cl) => {
                let mut buf = Vec::new();
                cl.neighbors_into(xi, &mut buf);
                buf.iter().for_each(|&p| pair(p));
            }
        }
        ((-1.5) * fi, ui, wi)
    };
    let fuw = map_rows(npts, row_fn);

    let (mut vrho, mut vsig) = (vec![0.0; npts], vec![0.0; npts]);
    let (mut dvrho, mut dvsig) = (vec![0.0; npts], vec![0.0; npts]);
    for g in (0..npts).filter(|&g| active[g]) {
        let (f, u, w) = fuw[g];
        let s = setup[g];
        let vr = Dual::c(beta) + f + 1.5 * (u * s.dk_dr + w * s.dw0_dr);
        let vs = 1.5 * (w * s.dw0_dg);
        (vrho[g], dvrho[g]) = (vr.v, vr.d);
        (vsig[g], dvsig[g]) = (vs.v, vs.d);
    }
    (vrho, vsig, dvrho, dvsig)
}

/// The VV10 part of the closed-shell f_xc kernel: `V1_nl = d/dt V_nl[D + t D1]`
/// at `t = 0` on the NLC grid, built once at the reference TOTAL density and
/// applied to any symmetric `D1` (indefinite allowed). It differentiates the
/// V_nl matrix `add_vv10` assembles (the potential the SCF uses), including
/// the `vsig · δ∇ρ` term of the GGA-like piece. VV10 depends on the total
/// density only, so a spin-polarized response adds the same `V1_nl[D1_a +
/// D1_b]` to both spins.
pub struct Vv10Response {
    grid: Vec<GridPoint>,
    chi: Array2<f64>,
    dchi: Array3<f64>,
    dens: DensityGrid,
    params: Vv10Params,
}

impl Vv10Response {
    /// Build on the NLC grid of `cfg` (as `KsXc` does) at total density `d`.
    pub fn new(
        mol: &ferric_core::mol::Molecule,
        bs: &ferric_core::basis::BasisSet,
        params: Vv10Params,
        cfg: &crate::grid::AtomicGridConfig,
        d: &Array2<f64>,
    ) -> Result<Self, ferric_core::FerricError> {
        let grid = crate::grid::build_atomic_grid_pruned(mol, cfg, cfg.prune)?;
        let pts: Vec<[f64; 3]> = grid.iter().map(|gp| gp.xyz).collect();
        let (chi, dchi) = crate::ao_grid::eval_basis_and_grad_on_points(mol, bs, &pts)
            .map_err(|e| ferric_core::FerricError::General(format!("VV10 response grid: {e}")))?;
        let dens = crate::density_on_grid::eval_density_closed(d, &chi, &dchi);
        Ok(Vv10Response {
            grid,
            chi,
            dchi,
            dens,
            params,
        })
    }

    /// `V1_nl` for the symmetric total density change `d1`.
    pub fn apply(&self, d1: &Array2<f64>) -> Array2<f64> {
        let (chi, dchi) = (&self.chi, &self.dchi);
        let (nbf, npts) = chi.dim();
        let lin = crate::density_on_grid::eval_density_closed(d1, chi, dchi);
        let g0 = &self.dens.grad;
        let dsigma: Vec<f64> = (0..npts)
            .map(|g| 2.0 * (0..3).map(|a| g0[(a, g)] * lin.grad[(a, g)]).sum::<f64>())
            .collect();
        let drho = lin.rho.to_vec();
        let (_, vsig, dvrho, dvsig) =
            vv10_potential_tangent(&self.grid, &self.dens, &drho, &dsigma, &self.params);
        let w = |g: usize| self.grid[g].weight;
        let mut buf = Array2::<f64>::zeros((nbf, npts));
        let s: Array1<f64> = (0..npts).map(|g| w(g) * dvrho[g]).collect();
        scale_columns_into(chi.view(), &s, &mut buf);
        let mut v1 = buf.dot(&chi.t());
        for axis in 0..3 {
            let f_ax: Array1<f64> = (0..npts)
                .map(|g| 2.0 * w(g) * (dvsig[g] * g0[(axis, g)] + vsig[g] * lin.grad[(axis, g)]))
                .collect();
            scale_columns_into(chi.view(), &f_ax, &mut buf);
            let m = buf.dot(&dchi.index_axis(Axis(0), axis).t());
            v1 = v1 + &m + &m.t();
        }
        0.5 * (&v1 + &v1.t())
    }
}

#[cfg(test)]
mod damping_tests {
    //! Accuracy anchors for the hand-rolled erfc/terfc used by [`Vv10Damping`].
    //!
    //! References are `scipy.special.erfc` / `erf` values, transcribed at full
    //! double precision. Without these, a silently-degraded special function
    //! would shift every damped E_nl by an amount no energy test could
    //! attribute.

    use super::*;

    /// erfc against scipy at points spanning both signs and the tail.
    #[test]
    fn erfc_matches_scipy() {
        const REF: [(f64, f64); 8] = [
            (0.0, 1.000_000_000_000_000_0e0),
            (0.5, 4.795_001_221_869_534_8e-1),
            (1.0, 1.572_992_070_502_851_6e-1),
            (-1.0, 1.842_700_792_949_714_8e0),
            (2.5, 4.069_520_174_449_588_6e-4),
            (-2.5, 1.999_593_047_982_555_0e0),
            (4.0, 1.541_725_790_028_002_0e-8),
            (-0.25, 1.276_326_390_168_236_9e0),
        ];
        let mut max_rel = 0.0_f64;
        for (x, expect) in REF {
            let got = ferric_core::special::erfc(x);
            let rel = (got - expect).abs() / expect.abs();
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-13,
                "erfc({x}) = {got}, scipy = {expect}, rel = {rel:.2e}"
            );
        }
        eprintln!("special::erfc vs scipy: max relative error {max_rel:.2e}");
    }

    /// terfc against a 40-digit mpmath evaluation of
    /// `1 − ½[erf((r−r₀)/(r₀√2)) + erf((r+r₀)/(r₀√2))]` at r₀ = 1.00 Å (the
    /// MP2-V value) = 1/0.52917721092 Bohr.
    #[test]
    fn terfc_matches_scipy_at_mp2v_r0() {
        const R0: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
        const REF: [(f64, f64); 6] = [
            (0.0, 1.000_000_000_000_000_0e0),
            (0.5, 8.719_649_276_879_381_3e-1),
            (1.0, 7.442_266_147_038_318_1e-1),
            (3.0, 2.832_566_719_683_937_7e-1),
            (5.0, 5.002_684_631_245_952_8e-2),
            (8.0, 6.116_760_991_385_155_9e-4),
        ];
        for (r, expect) in REF {
            let got = terfc_scalar(r, R0);
            assert!(
                (got - expect).abs() < 1e-13,
                "terfc({r}, {R0}) = {got}, mpmath = {expect}"
            );
        }
    }

    /// The damping factor's two physical limits, which are what make it the
    /// right complement to attenuated MP2:
    ///   * R → 0 ⇒ factor → 0 (all short-range VV10 removed, no double counting)
    ///   * R → ∞ ⇒ factor → 1 (the full long-range tail survives)
    #[test]
    fn damping_factor_limits() {
        let d = Vv10Damping::Terfc {
            r0_bohr: ferric_core::units::ANGSTROM_TO_BOHR,
            omega_bohr_inv: None,
        };
        let at_zero = d.factor_from_r2(0.0);
        let far = d.factor_from_r2(30.0 * 30.0);
        eprintln!("damping factor: R=0 -> {at_zero:.3e}, R=30 Bohr -> {far:.14}");
        assert!(
            at_zero.abs() < 1e-12,
            "factor at R=0 must vanish, got {at_zero}"
        );
        assert!(
            (far - 1.0).abs() < 1e-12,
            "factor at R=30 Bohr must be 1, got {far}"
        );
        // Monotone increasing in R, and always in [0, 1].
        let mut prev = -1.0_f64;
        for r in [0.0_f64, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] {
            let f = d.factor_from_r2(r * r);
            assert!((0.0..=1.0).contains(&f), "factor {f} out of [0,1] at R={r}");
            assert!(
                f > prev,
                "factor must increase with R (R={r}: {f} !> {prev})"
            );
            prev = f;
        }
        // The None arm is the exact identity, never a near-1.0 float.
        assert_eq!(Vv10Damping::None.factor_from_r2(1.234), 1.0);
        assert!(Vv10Damping::None.is_none());
        assert!(!d.is_none());
    }

    /// EXACTNESS ANCHOR for the decoupled width: at the linked ω = 1/(r0√2)
    /// the decoupled arm must reproduce the linked arm to float noise (they
    /// share the math but not the arithmetic — multiply vs divide), and a
    /// sharper ω must damp LESS outside r0 / MORE inside r0 (the seam
    /// tightens toward a step at r0).
    #[test]
    fn decoupled_damping_matches_linked_at_the_linked_omega() {
        const R0: f64 = ferric_core::units::ANGSTROM_TO_BOHR;
        let linked = Vv10Damping::Terfc {
            r0_bohr: R0,
            omega_bohr_inv: None,
        };
        let decoupled_linked = Vv10Damping::Terfc {
            r0_bohr: R0,
            omega_bohr_inv: Some(1.0 / (R0 * std::f64::consts::SQRT_2)),
        };
        for r in [0.0_f64, 0.3, 1.0, R0, 2.5, 4.0, 8.0, 15.0] {
            let a = linked.factor_from_r2(r * r);
            let b = decoupled_linked.factor_from_r2(r * r);
            assert!(
                (a - b).abs() < 1e-14,
                "linked vs decoupled-at-linked-omega factor at R={r}: {a} vs {b}"
            );
        }
        // Sharpness: at 4x the linked omega the seam is tighter on both sides.
        let sharp = Vv10Damping::Terfc {
            r0_bohr: R0,
            omega_bohr_inv: Some(4.0 / (R0 * std::f64::consts::SQRT_2)),
        };
        let inside = 0.5 * R0;
        let outside = 2.0 * R0;
        assert!(
            sharp.factor_from_r2(inside * inside) < linked.factor_from_r2(inside * inside),
            "sharper omega must damp MORE inside r0"
        );
        assert!(
            sharp.factor_from_r2(outside * outside) > linked.factor_from_r2(outside * outside),
            "sharper omega must damp LESS outside r0"
        );
    }
}

#[cfg(test)]
mod cutoff_tests {
    //! Bounded-error proof for the VV10 distance cutoff.
    //!
    //! For a converged wB97X-V density we compute E_nl with the production
    //! cutoff (cell list, `NLC_CUTOFF_BOHR`) and with the exact dense pair sum
    //! (`cutoff = None`) and assert the difference is under the documented
    //! 1e-8 Ha bound — on water (exercises the small-grid dense fallback) and a
    //! 20-atom alkane (cutoff genuinely active, large grid). The alkane case
    //! also reports the pair-visit reduction to evidence the complexity win.

    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ferric_core::parallel::ParallelContext;
    use ferric_dft_self_scf::*;
    use std::sync::atomic::Ordering;

    // `ferric-scf` is a dev-dependency; alias its imports so the `use super::*`
    // glob above stays unambiguous.
    mod ferric_dft_self_scf {
        pub use ferric_integrals::basis_bridge::PreparedBasis;
        pub use ferric_integrals::operator::Operator;
        pub use ferric_scf::rhf::{solve_rhf, RhfConfig};
        pub use ferric_scf::screening::SchwarzBounds;
    }

    /// Solve wB97X-V and return (density_total, NLC grid, χ, ∇χ) so the tests
    /// can drive the VV10 internals directly. Only used for small molecules
    /// (water) — see `synthetic_density_on_grid` for larger geometries, where
    /// a real SCF is too slow for a debug-build unit test.
    fn nlc_density(mol: &Molecule, basis_name: &str) -> (Vv10Params, Vec<GridPoint>, DensityGrid) {
        let bs = basis::bundled(basis_name).unwrap();
        let obs = PreparedBasis::new(mol, &bs).unwrap();
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let ctx = ParallelContext::default();
        let cfg = RhfConfig::default()
            .with_xc("wB97X-V")
            .with_df_j_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
            .with_df_k_aux(ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap())
            .with_energy_conv(1e-10)
            .with_density_conv(1e-8);
        let res = solve_rhf(&ctx, mol, &obs, op, &bounds, &cfg).unwrap();
        let d = res.density_total().clone();

        let nlc_cfg = crate::grid::AtomicGridConfig {
            n_radial: 50,
            n_angular: 50,
            ..Default::default()
        };
        let grid = crate::grid::build_atomic_grid(mol, &nlc_cfg);
        let pts: Vec<[f64; 3]> = grid.iter().map(|g| g.xyz).collect();
        let (chi, dchi) = crate::ao_grid::eval_basis_and_grad_on_points(mol, &bs, &pts).unwrap();
        let dens = crate::density_on_grid::eval_density_closed(&d, &chi, &dchi);

        let params = crate::libxc::xc_def_from_name("wB97X-V")
            .unwrap()
            .vv10
            .unwrap();
        (params, grid, dens)
    }

    /// Build a real (n_radial, n_angular) atomic grid over `mol`'s actual
    /// geometry, plus a synthetic atom-centered Gaussian-superposition
    /// density — no SCF. `ρ(r) = Σ_A exp(-α|r - R_A|²)`, smooth, positive,
    /// and decaying, which is all the VV10 cutoff bound needs: it exercises
    /// the same pair-sum numerics as a converged density on any geometry
    /// (including one whose real extent exceeds NLC_CUTOFF_BOHR) without
    /// paying for a self-consistent solve.
    fn synthetic_density_on_grid(
        mol: &Molecule,
        n_radial: usize,
        n_angular: usize,
    ) -> (Vv10Params, Vec<GridPoint>, DensityGrid) {
        let nlc_cfg = crate::grid::AtomicGridConfig {
            n_radial,
            n_angular,
            ..Default::default()
        };
        let grid = crate::grid::build_atomic_grid(mol, &nlc_cfg);
        let npts = grid.len();
        const ALPHA: f64 = 2.0; // Bohr^-2, a valence-like decay. The tests
                                // that use this density measure the cutoff
                                // error directly; they do not rely on
                                // S = Σ w ρ^(1/4) staying inside the S ≲ 21
                                // range the analytic bound at
                                // NLC_CUTOFF_BOHR covers.

        let mut rho = Array1::<f64>::zeros(npts);
        let mut grad = Array2::<f64>::zeros((3, npts));
        for (g, pt) in grid.iter().enumerate() {
            let mut r = 0.0f64;
            let mut gx = 0.0f64;
            let mut gy = 0.0f64;
            let mut gz = 0.0f64;
            for atom in &mol.atoms {
                let dx = pt.xyz[0] - atom.x;
                let dy = pt.xyz[1] - atom.y;
                let dz = pt.xyz[2] - atom.zpos;
                let r2 = dx * dx + dy * dy + dz * dz;
                let g_a = (-ALPHA * r2).exp();
                r += g_a;
                // d/dx exp(-α r²) = -2α·dx·exp(-α r²)
                gx += -2.0 * ALPHA * dx * g_a;
                gy += -2.0 * ALPHA * dy * g_a;
                gz += -2.0 * ALPHA * dz * g_a;
            }
            rho[g] = r;
            grad[(0, g)] = gx;
            grad[(1, g)] = gy;
            grad[(2, g)] = gz;
        }
        let sigma = (&grad.row(0) * &grad.row(0)
            + &grad.row(1) * &grad.row(1)
            + &grad.row(2) * &grad.row(2))
            .to_owned();
        let dens = DensityGrid { rho, grad, sigma };

        let params = crate::libxc::xc_def_from_name("wB97X-V")
            .unwrap()
            .vv10
            .unwrap();
        (params, grid, dens)
    }

    #[test]
    fn cutoff_energy_bounded_water() {
        // These tests build a `KsXc` through `solve_rhf`, which resolves its
        // memory budget from the process-global env var — there is no config
        // path to pass one explicitly. Sibling unit tests in THIS SAME binary
        // set that var as low as 1e-6 GiB (~1 KB; see `ks::tests`, which checks
        // a mid-flight budget change cannot break an already-batched run), and
        // cargo runs unit tests multi-threaded. That raced on CI: this test
        // failed with `OverBudget { budget_gb: 1.0737e-5 }` — exactly that
        // 1e-6 GiB. Take the crate-wide lock (lib.rs) that every other
        // budget-touching test module already uses; a module-local lock cannot
        // stop a cross-module race on a process-global.
        let _env = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::parse_xyz(
            "3\nH2O\nO 0 0 0\nH 0 0.7572 0.5868\nH 0 -0.7572 0.5868\n",
            0,
            1,
        )
        .unwrap();
        let (params, grid, dens) = nlc_density(&mol, "cc-pvdz");

        let e_exact = vv10_internal_cutoff(&grid, &dens, &params, None, Vv10Damping::None).e_nl;
        let e_cut = vv10_internal_cutoff(
            &grid,
            &dens,
            &params,
            Some(NLC_CUTOFF_BOHR),
            Vv10Damping::None,
        )
        .e_nl;
        let err = (e_cut - e_exact).abs();
        eprintln!(
            "[water] npts={} E_nl exact={:.12} cutoff={:.12} |Δ|={:.3e}",
            dens.rho.len(),
            e_exact,
            e_cut,
            err
        );
        assert!(
            err < 1e-8,
            "water VV10 cutoff error {err:.3e} exceeds 1e-8 Ha"
        );
    }

    #[test]
    fn cutoff_energy_bounded_alkane20() {
        // These tests build a `KsXc` through `solve_rhf`, which resolves its
        // memory budget from the process-global env var — there is no config
        // path to pass one explicitly. Sibling unit tests in THIS SAME binary
        // set that var as low as 1e-6 GiB (~1 KB; see `ks::tests`, which checks
        // a mid-flight budget change cannot break an already-batched run), and
        // cargo runs unit tests multi-threaded. That raced on CI: this test
        // failed with `OverBudget { budget_gb: 1.0737e-5 }` — exactly that
        // 1e-6 GiB. Take the crate-wide lock (lib.rs) that every other
        // budget-touching test module already uses; a module-local lock cannot
        // stop a cross-module race on a process-global.
        let _env = crate::TEST_BUDGET_ENV_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // A synthetic 24-atom linear chain (bond length 2.9 Bohr, ≈1.53 Å,
        // matching a real C-C bond), NOT a bundled alkane geometry: the
        // longest bundled alkane (C20H42, 62 atoms) only spans ≈59 Bohr along
        // its axis, which is < 2·NLC_CUTOFF_BOHR (80 Bohr) — with only 2
        // cells along that axis, the 3×3×3 neighbor scan trivially covers
        // both cells and the cutoff never drops a pair (verified: dense ==
        // cutoff visits exactly on alkane_14/alkane_20). A chain spanning
        // ≳3·NLC_CUTOFF_BOHR (≥3 cells) is required to genuinely exercise
        // pair-dropping. This is a real property of the cell-list algorithm,
        // not a test artifact — worth keeping in mind for production
        // molecules near the 1-2 cell boundary, where the cutoff still
        // bounds the error correctly but yields no speedup.
        const NCHAIN: usize = 48;
        const BOND_BOHR: f64 = 2.9;
        let mut xyz = String::new();
        xyz.push_str(&format!("{NCHAIN}\nsynthetic chain\n"));
        for i in 0..NCHAIN {
            xyz.push_str(&format!(
                "C {:.6} 0.0 0.0\n",
                i as f64 * BOND_BOHR * ferric_core::units::BOHR_TO_ANGSTROM
            ));
        }
        let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
        assert!(mol.atoms.len() >= 20, "expected ≥20-atom chain");
        let span_bohr = (NCHAIN - 1) as f64 * BOND_BOHR;
        assert!(
            span_bohr > 3.0 * NLC_CUTOFF_BOHR,
            "chain span {span_bohr:.1} Bohr must exceed 3x cutoff to force ≥3 cells"
        );
        // No SCF: an actual RHF/DFT solve on 24+ heavy atoms is far too slow
        // for a debug-build unit test (minutes-to-unbounded, since every
        // functional in this codebase's KS loop that includes VV10 pays the
        // O(npts²) pair sum this test exists to bound, once per iteration —
        // even a VV10-free functional's SCF at this size is untested
        // territory; every other DFT test in this crate uses water). The
        // property under test — |ΔE_nl(cutoff) − E_nl(exact)| < 1e-8 Ha from
        // dropping R > 40 Bohr pairs — is a function of grid geometry and
        // density smoothness, not of self-consistency, so a synthetic
        // atom-centered Gaussian superposition density on the real geometry
        // exercises the same numerics instantly.
        let (params, grid, dens) = synthetic_density_on_grid(&mol, 14, 14);
        let npts = dens.rho.len();

        PAIR_VISITS.store(0, Ordering::Relaxed);
        let e_exact = vv10_internal_cutoff(&grid, &dens, &params, None, Vv10Damping::None).e_nl;
        let visits_dense = PAIR_VISITS.swap(0, Ordering::Relaxed);

        let e_cut = vv10_internal_cutoff(
            &grid,
            &dens,
            &params,
            Some(NLC_CUTOFF_BOHR),
            Vv10Damping::None,
        )
        .e_nl;
        let visits_cut = PAIR_VISITS.load(Ordering::Relaxed);

        let err = (e_cut - e_exact).abs();
        eprintln!(
            "[chain24] atoms={} npts={} E_nl exact={:.12} cutoff={:.12} |Δ|={:.3e}",
            mol.atoms.len(),
            npts,
            e_exact,
            e_cut,
            err
        );
        eprintln!(
            "[chain24] pair visits: dense={} cutoff={} reduction={:.2}x ({:.1}% removed)",
            visits_dense,
            visits_cut,
            visits_dense as f64 / visits_cut.max(1) as f64,
            100.0 * (1.0 - visits_cut as f64 / visits_dense.max(1) as f64),
        );
        assert!(
            err < 1e-8,
            "alkane_14 VV10 cutoff error {err:.3e} exceeds 1e-8 Ha"
        );
        assert!(
            visits_cut < visits_dense,
            "cutoff should visit strictly fewer pairs (dense={visits_dense}, cutoff={visits_cut})"
        );
    }
    /// EXACTNESS ANCHOR for the multi-(damping, b) energy scan: every entry
    /// must equal the single-combination production path BIT-FOR-BIT (same
    /// expression, same summation order), for the undamped, linked-damped and
    /// decoupled-damped kernels — on a grid large enough to take the
    /// cell-list branch. A mutated scan (damping factor applied to the wrong
    /// arm, b index swapped) fails this immediately.
    #[test]
    fn energy_scan_matches_single_combination_bitwise() {
        let mol = Molecule::parse_xyz(
            "3\nwater\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n",
            0,
            1,
        )
        .unwrap();
        let (params, grid, dens) = synthetic_density_on_grid(&mol, 16, 14);
        assert!(grid.len() >= CELL_LIST_MIN_PTS);
        let r0 = ferric_core::units::ANGSTROM_TO_BOHR;
        let dampings = [
            Vv10Damping::None,
            Vv10Damping::Terfc {
                r0_bohr: r0,
                omega_bohr_inv: None,
            },
            Vv10Damping::Terfc {
                r0_bohr: r0,
                omega_bohr_inv: Some(4.0 / (r0 * std::f64::consts::SQRT_2)),
            },
            Vv10Damping::Terfc {
                r0_bohr: 1.1 * r0,
                omega_bohr_inv: Some(2.0),
            },
        ];
        let bs = [8.0, 11.0, 14.5];
        let scan = compute_vv10_damped_energy_scan(&grid, &dens, params.c, &bs, &dampings);
        for (a, d) in dampings.iter().enumerate() {
            for (k, &b) in bs.iter().enumerate() {
                let p = Vv10Params { c: params.c, b };
                let single = compute_vv10_damped_energy_and_potentials(&grid, &dens, &p, *d).0;
                assert_eq!(
                    scan[a][k].to_bits(),
                    single.to_bits(),
                    "scan[{a}][{k}] = {} vs single {}",
                    scan[a][k],
                    single
                );
            }
        }
        // Not vacuous: arms and b values must actually differ.
        assert!((scan[0][1] - scan[1][1]).abs() > 1e-6);
        assert!((scan[1][1] - scan[2][1]).abs() > 1e-7);
        assert!((scan[1][0] - scan[1][2]).abs() > 1e-6);
    }

    fn chain(n: usize) -> Molecule {
        let mut xyz = format!("{n}\nchain\n");
        for i in 0..n {
            xyz.push_str(&format!(
                "C {:.6} 0.0 0.0\n",
                i as f64 * 2.9 * ferric_core::units::BOHR_TO_ANGSTROM
            ));
        }
        Molecule::parse_xyz(&xyz, 0, 1).unwrap()
    }

    const TERFC: Vv10Damping = Vv10Damping::Terfc {
        r0_bohr: ferric_core::units::ANGSTROM_TO_BOHR,
        omega_bohr_inv: None,
    };

    /// EXACTNESS ANCHOR for `Vv10Screen`: with the cut beyond the molecular
    /// extent no cell is far, so the energy (and, without the far field, both
    /// potentials) must equal the dense sum to rounding (not bitwise: screened
    /// rows skip the index sort), for every `near_shells` and with the far
    /// field on or off, damped and undamped.
    #[test]
    fn screen_matches_dense_exactly_in_the_trivial_limit() {
        let mol = chain(8); // span ~20 Bohr
        let (params, grid, dens) = synthetic_density_on_grid(&mol, 12, 14);
        for damping in [Vv10Damping::None, TERFC] {
            let dense = compute_vv10_screened(&grid, &dens, &params, damping, None);
            for k in [1usize, 2, 3] {
                for far in [false, true] {
                    let sc = Vv10Screen {
                        r_cut_bohr: 1.0e3,
                        near_shells: k,
                        far_field: far,
                        fast_damping: false,
                    };
                    let s = compute_vv10_screened(&grid, &dens, &params, damping, Some(sc));
                    // Screened rows skip the per-row index sort (it cost as much
                    // as the kernel), so the partner summation ORDER differs from
                    // the dense loop: agreement is to rounding, not bitwise.
                    let rel = (s.e_nl - dense.e_nl).abs() / dense.e_nl.abs();
                    assert!(rel < 1e-13, "k={k} far={far} rel={rel:e}");
                    if far {
                        assert!(
                            s.vrho.is_empty() && s.vsig.is_empty(),
                            "far field is energy-only"
                        );
                    } else {
                        assert_eq!(s.vrho.len(), dense.vrho.len());
                        for (a, b) in s.vrho.iter().zip(&dense.vrho) {
                            assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()));
                        }
                        for (a, b) in s.vsig.iter().zip(&dense.vsig) {
                            assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()));
                        }
                    }
                    assert_eq!(s.pairs_far, 0);
                    assert_eq!(s.pairs_near, dense.pairs_near);
                }
            }
        }
    }

    /// The truncated potentials are the derivatives of the truncated energy
    /// (the pair drop is symmetric): central differences of `e_nl` in rho and
    /// sigma at a few points agree with `w * vrho` / `w * vsig` for a cut that
    /// really drops pairs. (The far-field mode is energy-only; see
    /// `Vv10Screen`.)
    #[test]
    fn truncated_potentials_are_the_derivative_of_the_truncated_energy() {
        let mol = chain(8);
        let (params, grid, dens) = synthetic_density_on_grid(&mol, 8, 14);
        let sc = Vv10Screen {
            r_cut_bohr: 3.0,
            near_shells: 1,
            far_field: false,
            fast_damping: false,
        };
        let base = compute_vv10_screened(&grid, &dens, &params, TERFC, Some(sc));
        let dense = compute_vv10_screened(&grid, &dens, &params, TERFC, None);
        assert!(
            base.pairs_near < dense.pairs_near,
            "the cut must drop pairs"
        );
        // points with the largest weight*rho carry the signal
        let mut order: Vec<usize> = (0..grid.len()).collect();
        order.sort_by(|&a, &b| {
            (grid[b].weight * dens.rho[b])
                .partial_cmp(&(grid[a].weight * dens.rho[a]))
                .unwrap()
        });
        for &g in order.iter().take(3) {
            let w = grid[g].weight;
            for which in 0..2 {
                let h = 1e-5
                    * (1.0
                        + if which == 0 {
                            dens.rho[g]
                        } else {
                            dens.sigma[g]
                        });
                let eval = |sign: f64| {
                    let mut d = dens.clone();
                    if which == 0 {
                        d.rho[g] += sign * h;
                    } else {
                        d.sigma[g] += sign * h;
                    }
                    compute_vv10_screened(&grid, &d, &params, TERFC, Some(sc)).e_nl
                };
                let fd = (eval(1.0) - eval(-1.0)) / (2.0 * h);
                let an = w * if which == 0 {
                    base.vrho[g]
                } else {
                    base.vsig[g]
                };
                assert!(
                    (fd - an).abs() <= 1e-8 * (1.0 + an.abs()),
                    "point {g} {}: fd {fd:e} vs analytic {an:e}",
                    if which == 0 { "rho" } else { "sigma" }
                );
            }
        }
    }

    /// `vsig` is ∂E_nl/∂σ (÷ w) at active points with σ < RHO_THRESH too:
    /// ω₀ depends on σ at every active point, so a σ-gated ∂ω₀/∂σ leaves
    /// that dependence out of V_nl (3.6e-6 relative in Tr[V_nl X] on
    /// NH2/6-31G). Exact dense pair sum; direction δσ_g = σ_g on exactly
    /// those points (relative, so none crosses a branch). The bar is ~20x
    /// the measured Richardson-FD error (5.3e-7 at t = 1e-2); a gated vsig
    /// gives relative error 1.
    #[test]
    fn vsig_is_the_sigma_derivative_at_low_gradient_points() {
        let mol = Molecule::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let (params, grid, dens) = synthetic_density_on_grid(&mol, 20, 26);
        let base = vv10_internal_cutoff(&grid, &dens, &params, None, Vv10Damping::None);
        let low: Vec<usize> = (0..grid.len())
            .filter(|&g| base.active[g] && dens.sigma[g] < RHO_THRESH && dens.sigma[g] > 0.0)
            .collect();
        assert!(low.len() >= 10, "{} active low-sigma points", low.len());
        let e_at = |t: f64| {
            let mut d = dens.clone();
            for &g in &low {
                d.sigma[g] *= 1.0 + t;
            }
            vv10_internal_cutoff(&grid, &d, &params, None, Vv10Damping::None).e_nl
        };
        let c = |h: f64| (e_at(h) - e_at(-h)) / (2.0 * h);
        let h = 1e-2;
        let fd = (4.0 * c(0.5 * h) - c(h)) / 3.0;
        let an: f64 = low
            .iter()
            .map(|&g| grid[g].weight * base.vsig[g] * dens.sigma[g])
            .sum();
        eprintln!(
            "{} points: fd {fd:.10e} an {an:.10e} rel {:.2e}",
            low.len(),
            (fd - an) / fd
        );
        assert!(fd.abs() > 1e-12, "E_nl must depend on sigma there: {fd:e}");
        assert!(
            (fd - an).abs() <= 1e-5 * fd.abs(),
            "fd {fd:e} vs analytic {an:e}"
        );
    }

    /// The anchor's complement: a cut INSIDE the molecule must actually drop
    /// pairs (else the anchor above is vacuous), and truncation-only error
    /// must fall monotonically as the cut grows.
    #[test]
    fn screen_error_is_monotone_in_the_cut_and_pairs_are_dropped() {
        let mol = chain(12); // span ~32 Bohr
        let (params, grid, dens) = synthetic_density_on_grid(&mol, 12, 14);
        let dense = compute_vv10_screened(&grid, &dens, &params, TERFC, None);
        let mut prev_err = f64::INFINITY;
        let mut prev_pairs = 0u64;
        for r in [6.0, 10.0, 16.0, 24.0] {
            let sc = Vv10Screen {
                r_cut_bohr: r,
                near_shells: 2,
                far_field: false,
                fast_damping: false,
            };
            let s = compute_vv10_screened(&grid, &dens, &params, TERFC, Some(sc));
            let err = (s.e_nl - dense.e_nl).abs();
            eprintln!("[screen] R={r} err={err:.3e} near={}", s.pairs_near);
            assert!(s.pairs_near < dense.pairs_near, "R={r} dropped nothing");
            assert!(s.pairs_near >= prev_pairs);
            assert!(err <= prev_err, "error not monotone at R={r}");
            prev_err = err;
            prev_pairs = s.pairs_near;
        }
    }

    /// The `r > r_one` shortcut in `factor_from_r2` must be bit-exact: compare
    /// against the unskipped formula over a dense scan across the threshold,
    /// for both the linked and a decoupled seam.
    #[test]
    fn damping_skip_beyond_r_one_is_bit_exact() {
        for (r0, om) in [
            (ferric_core::units::ANGSTROM_TO_BOHR, None),
            (ferric_core::units::ANGSTROM_TO_BOHR, Some(0.5)),
            (3.0, Some(2.0)),
        ] {
            let d = Vv10Damping::Terfc {
                r0_bohr: r0,
                omega_bohr_inv: om,
            };
            let width = match om {
                None => r0 * std::f64::consts::SQRT_2,
                Some(w) => 1.0 / w,
            };
            let r_one = r0 + DAMP_ONE_SIGMAS * width;
            let mut n_skipped = 0;
            let mut r = 0.0;
            while r < r_one + 40.0 {
                let tc = match om {
                    None => terfc_scalar(r, r0),
                    Some(w) => terfc_scalar_decoupled(r, r0, w),
                };
                let direct = 1.0 - tc * tc;
                let f = d.factor_from_r2(r * r);
                assert_eq!(f.to_bits(), direct.to_bits(), "r={r} r0={r0} om={om:?}");
                if r * r > r_one * r_one {
                    n_skipped += 1;
                    assert_eq!(f, 1.0);
                }
                r += 0.0137;
            }
            assert!(n_skipped > 100, "skip region never exercised");
        }
    }

    /// Table interpolation accuracy vs direct evaluation.
    #[test]
    fn damping_table_matches_direct() {
        for om in [None, Some(0.8)] {
            let d = Vv10Damping::Terfc {
                r0_bohr: ferric_core::units::ANGSTROM_TO_BOHR,
                omega_bohr_inv: om,
            };
            let t = DampTable::build(&d);
            let mut worst = 0.0f64;
            let mut r = 0.0;
            while r < 25.0 {
                let e = (t.eval(r * r) - d.factor_from_r2(r * r)).abs();
                worst = worst.max(e);
                r += 0.00371;
            }
            eprintln!("[damp table] om={om:?} max abs err {worst:.3e}");
            assert!(worst < 1e-9, "table error {worst:.3e}");
        }
    }

    /// The monopole far field must not be worse than discarding the tail.
    #[test]
    fn far_field_improves_on_truncation() {
        let mol = chain(12);
        let (params, grid, dens) = synthetic_density_on_grid(&mol, 12, 14);
        let dense = compute_vv10_screened(&grid, &dens, &params, TERFC, None);
        let mk = |far_field| Vv10Screen {
            r_cut_bohr: 8.0,
            near_shells: 2,
            far_field,
            fast_damping: false,
        };
        let cut = compute_vv10_screened(&grid, &dens, &params, TERFC, Some(mk(false)));
        let tail = compute_vv10_screened(&grid, &dens, &params, TERFC, Some(mk(true)));
        let (e_cut, e_tail) = (
            (cut.e_nl - dense.e_nl).abs(),
            (tail.e_nl - dense.e_nl).abs(),
        );
        eprintln!("[far] trunc err={e_cut:.3e} tail err={e_tail:.3e}");
        assert!(tail.pairs_far > 0);
        assert!(
            e_tail < 0.5 * e_cut,
            "monopole must recover most of the tail"
        );
    }

    /// The dual-number tangent's VALUES are production `(vrho, vsig)` (same
    /// active set, pair set and arithmetic), and its DERIVATIVES are a
    /// Richardson central difference of production `(vrho, vsig)` along
    /// `(δρ, δσ)`, on the dense path (< CELL_LIST_MIN_PTS points) and the
    /// cell-list path. Perturbations are relative (δρ ∝ ρ, δσ ∝ σ) so no point
    /// crosses the RHO_THRESH branches within the steps.
    #[test]
    fn potential_tangent_is_the_derivative_of_production_vnl() {
        let h2 = Molecule::parse_xyz("2\n\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let water = Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        for (mol, nr, na, dense) in [(&h2, 5, 6, true), (&water, 20, 26, false)] {
            let (params, grid, dens) = synthetic_density_on_grid(mol, nr, na);
            let npts = grid.len();
            assert_eq!(npts < CELL_LIST_MIN_PTS, dense, "{npts} points");
            let drho: Vec<f64> = (0..npts)
                .map(|g| 0.3 * dens.rho[g] * (g as f64).sin())
                .collect();
            let dsig: Vec<f64> = (0..npts)
                .map(|g| 0.2 * dens.sigma[g] * (0.7 * g as f64).cos())
                .collect();
            let (vr, vs, dvr, dvs) = vv10_potential_tangent(&grid, &dens, &drho, &dsig, &params);
            let prod = vv10_internal(&grid, &dens, &params);
            let scale = prod.vrho.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            for g in 0..npts {
                assert!((vr[g] - prod.vrho[g]).abs() <= 1e-13 * scale, "vrho {g}");
                assert!(
                    (vs[g] - prod.vsig[g]).abs() <= 1e-12 * scale.max(1.0),
                    "vsig {g}"
                );
            }
            let at = |t: f64| {
                let mut d = dens.clone();
                for g in 0..npts {
                    d.rho[g] += t * drho[g];
                    d.sigma[g] += t * dsig[g];
                }
                let o = vv10_internal(&grid, &d, &params);
                (o.vrho, o.vsig)
            };
            let central = |h: f64| {
                let ((rp, sp), (rm, sm)) = (at(h), at(-h));
                let r: Vec<f64> = (0..npts).map(|g| (rp[g] - rm[g]) / (2.0 * h)).collect();
                let s: Vec<f64> = (0..npts).map(|g| (sp[g] - sm[g]) / (2.0 * h)).collect();
                (r, s)
            };
            let ((r1, s1), (r2, s2)) = (central(1e-3), central(5e-4));
            let dmax = dvr.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let smax = dvs.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(dmax > 1e-6 && smax > 0.0, "the perturbation moves V_nl");
            let (mut er, mut es) = (0.0f64, 0.0f64);
            for g in 0..npts {
                er = er.max(((4.0 * r2[g] - r1[g]) / 3.0 - dvr[g]).abs());
                es = es.max(((4.0 * s2[g] - s1[g]) / 3.0 - dvs[g]).abs());
            }
            eprintln!("dense={dense} npts={npts} |dvrho|max={dmax:.3e} err={er:.2e} |dvsig|max={smax:.3e} err={es:.2e}");
            assert!(er < 1e-8 * dmax.max(1.0), "dvrho err {er:.3e}");
            assert!(es < 1e-8 * smax.max(1.0), "dvsig err {es:.3e}");
        }
    }
}
