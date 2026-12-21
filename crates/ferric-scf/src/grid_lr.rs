//! Long-range Coulomb electrostatics of a neutral molecule on one uniform grid.
//!
//! The Coulomb kernel is split at a free range-separation parameter `ω`,
//! `1/r = erfc(ωr)/r + erf(ωr)/r`. This module builds the LONG-RANGE half of
//! the whole neutral charge (electrons and nuclei) for one AO density `D`:
//!
//! ```text
//!   E_LR = ½ ⟨ρ_tot | erf(ωr)/r | ρ_tot⟩ − Σ_A Z_A² ω/√π
//!        = ½ Σ D J^LR D + Σ D V_ne^LR + E_nn^LR
//!   M    = ∂E_LR/∂D = J^LR[D] + V_ne^LR
//! ```
//!
//! (`ρ_tot` = point nuclei minus electrons; the last term of the first line
//! removes the point-nucleus self-interaction, which the erf kernel makes
//! finite.) The short-range half is left to an analytic erfc builder.
//!
//! # The construction
//!
//! The erf kernel factorizes in reciprocal space,
//! `4π e^{−k²/4ω²}/k² = [e^{−k²/4β}]² · 4π e^{−k²/4ω_r²}/k²` with
//! `2/β + 1/ω_r² = 1/ω²`. So `(ρ|erf_ω|ρ) = (ρ̃|erf_{ω_r}|ρ̃)`, where `ρ̃` is
//! `ρ` convolved with a normalized Gaussian of exponent `β`. Smoothing a
//! Gaussian product of exponent `p` gives exponent `q = pβ/(p+β) <= β`, so
//! every smoothed AO product (core ones included) is band-limited, and is
//! collocated ANALYTICALLY: in McMurchie-Davidson form the product is
//! `Σ_t E_t Λ_t(p)`, and the smoothed Hermite Gaussian `Λ_t` of exponent `p`
//! is `s · q^{t/2} H_t(√q u) e^{−q u²}` per axis with `s = √(β/(p+β))`.
//! [`optimal_beta`](crate::grid_lr::optimal_beta) chooses `β` to minimize `β + ω_r²`, the bandwidth of the
//! smoothed density times the residual kernel.
//!
//! The residual kernel `erf(ω_r r)/r` is smooth and is applied by Hockney's
//! isolated convolution: zero padding to at least twice the grid along every
//! axis and one real FFT round trip. That convolution is exact for the
//! discrete sum, so the only discretization error is the trapezoid rule on
//! the grid of spacing `h` (it falls like `exp(−c/h²)`).
//!
//! Each build makes two passes over the significant shell pairs, both
//! parallel over pairs and both recomputing the collocated pair functions
//! (memory is the grid, never the pair blocks):
//!
//! * **density pass**: `ρ̃(g) = Σ_{μν} D_μν ρ̃_μν(g)`, with the density pushed
//!   through the spherical transform and the Hermite expansion first
//!   (`G_tuv = Σ_ij D^cart_ij E_t E_u E_v`), so the grid work per primitive
//!   pair is `(L+1)` multiply-adds per box point;
//! * **matrix pass**: `M_μν = −h³ Σ_g ρ̃_μν(g) V(g)`, the mirror image (the
//!   potential is integrated against the Hermite functions axis by axis).
//!
//! In between, the source `Σ_A Z_A (β/π)^{3/2} e^{−β|r−R_A|²} − ρ̃` (smoothed
//! nuclei, sampled) goes through ONE convolution, and
//! `E = ½ h³ ⟨src, V⟩ − Σ_A Z_A² ω/√π`.
//!
//! # Screening
//!
//! A primitive pair with `|c_a c_b| e^{−μR²} (π/p)^{3/2} < 10⁻² ε` is dropped.
//! A kept one is collocated on the box around its centre of radius
//! `√(ln(pref/ε)/q) + ¾ (l_a+l_b)/√q` (clipped to the grid), outside which its
//! smoothed value is below `ε` times a polynomial factor. The rule is
//! density-independent, so `E` stays a quadratic form in `D` and `M` is its
//! exact derivative.

use crate::reduce::{grouped_deterministic_fold_columns, MAX_FOLD_PARTIALS};
use ferric_core::linalg::compensated_sum_with_abs;
use ferric_core::memory::pool::{global, reserve_global, MemoryPool, Reservation};
use ferric_core::memory::{check_alloc, resolve_budget_bytes};
use ferric_core::special::erf;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::md3c1e;
use ferric_integrals::shell_pairs::{ShellPairSet, Triangle};
use ndarray::Array2;
use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

type C64 = Complex<f64>;

/// Most pair groups the density is split into ([`GridLrCoulomb::density_groups`]):
/// enough for load balance on one node, few enough that folding the group
/// grids (one grid-length add per group) stays small next to the pair work.
const DENSITY_GROUPS: usize = 64;

/// Default margin (bohr) added around the outermost nuclei on every side.
pub const DEFAULT_MARGIN: f64 = 10.0;
/// Default collocation threshold `ε` (see the module docs).
pub const DEFAULT_EPS: f64 = 1e-11;
/// Largest padded FFT grid accepted (points): a guard against a spacing far
/// too small for the molecule, refused before anything is allocated.
pub const MAX_PADDED_POINTS: usize = 1 << 31;
/// A smoothed nucleus is sampled where `β d² <= NUCLEUS_CUTOFF` along each
/// axis (`e^{−70} ≈ 4·10⁻³¹`).
const NUCLEUS_CUTOFF: f64 = 70.0;

/// The smoothing exponent `β` that minimizes `β + ω_r²` at range-separation
/// parameter `omega`: `β = √2 (1 + √2) ω²`.
pub fn optimal_beta(omega: f64) -> f64 {
    std::f64::consts::SQRT_2 * (1.0 + std::f64::consts::SQRT_2) * omega * omega
}

/// The residual kernel parameter `ω_r` with `2/β + 1/ω_r² = 1/ω²`, or `None`
/// when `β <= 2ω²` (no smoothing that strong exists).
pub fn residual_omega(omega: f64, beta: f64) -> Option<f64> {
    let inv = 1.0 / (omega * omega) - 2.0 / beta;
    (inv > 0.0).then(|| 1.0 / inv.sqrt())
}

/// A uniform grid: point `(i, j, k)` sits at `origin + h (i, j, k)`, and a
/// grid array is stored with the last index fastest.
#[derive(Clone, Debug, PartialEq)]
pub struct UniformGrid {
    /// Position of point `(0, 0, 0)`, bohr.
    pub origin: [f64; 3],
    /// Spacing, bohr.
    pub h: f64,
    /// Points per axis.
    pub n: [usize; 3],
}

impl UniformGrid {
    /// The grid of spacing `h` covering the bounding box of `coords` widened
    /// by `margin` on every side, centred on that box:
    /// `n_d = ⌈(hi_d − lo_d)/h⌉ + 1`.
    ///
    /// Refuses an axis whose point count is not finite or exceeds
    /// [`MAX_PADDED_POINTS`] (checked in floating point, before any cast).
    pub fn around(coords: &[[f64; 3]], h: f64, margin: f64) -> Result<Self, FerricError> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for c in coords {
            for d in 0..3 {
                lo[d] = lo[d].min(c[d] - margin);
                hi[d] = hi[d].max(c[d] + margin);
            }
        }
        let mut n = [0usize; 3];
        for d in 0..3 {
            let points = ((hi[d] - lo[d]) / h).ceil() + 1.0;
            if !(points.is_finite() && points >= 1.0 && points <= MAX_PADDED_POINTS as f64) {
                return Err(FerricError::General(format!(
                    "grid long-range Coulomb: axis {d} needs {points:e} points at h = {h} \
                     (limit {MAX_PADDED_POINTS}); use a larger h or a smaller margin"
                )));
            }
            n[d] = points as usize;
        }
        let origin = [0, 1, 2].map(|d| 0.5 * (lo[d] + hi[d]) - h * (n[d] - 1) as f64 * 0.5);
        Ok(Self { origin, h, n })
    }
    /// Number of points.
    pub fn len(&self) -> usize {
        self.n.iter().product()
    }
    /// `true` for a grid with no points.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Coordinate of index `i` along axis `d`.
    fn coord(&self, d: usize, i: usize) -> f64 {
        self.origin[d] + self.h * i as f64
    }
}

/// One shell with its primitive normalization folded into the coefficients.
struct GridShell {
    l: usize,
    center: [f64; 3],
    exps: Vec<f64>,
    coefs: Vec<f64>,
    comps: Vec<[u8; 3]>,
    /// `(ncart × nf)` row-major cart→sph matrix; `None` = Cartesian shell.
    c2s: Option<Vec<f64>>,
    off: usize,
    nf: usize,
}

impl GridShell {
    fn ncart(&self) -> usize {
        self.comps.len()
    }
}

/// A significant shell pair `a >= b`.
#[derive(Clone, Copy, Debug)]
struct ShellPair {
    a: u32,
    b: u32,
}

/// One primitive pair of a shell pair, with its collocation box.
struct PrimPair {
    a: f64,
    b: f64,
    /// `c_a c_b` (normalized coefficients).
    dd: f64,
    q: f64,
    s: f64,
    center: [f64; 3],
    lo: [usize; 3],
    hi: [usize; 3],
}

impl PrimPair {
    fn dims(&self) -> [usize; 3] {
        [0, 1, 2].map(|d| self.hi[d] - self.lo[d])
    }
}

/// The result of one [`GridLrCoulomb::build`].
#[derive(Clone, Debug)]
pub struct GridLrBuild {
    /// `∂E/∂D = J^LR[D] + V_ne^LR` (nao × nao, symmetric).
    pub matrix: Array2<f64>,
    /// Long-range electrostatic energy, `E_nn^LR` included.
    pub energy: f64,
    /// `h³ Σ_g ρ̃(g)`: the electron count the grid sees (a diagnostic; it
    /// falls short of `tr(DS)` where the grid's margin clips the density).
    pub electrons: f64,
}

/// Long-range (erf) Coulomb + nuclear attraction + nuclear repulsion of a
/// neutral molecule on one uniform grid (see the module docs).
///
/// Holds the grid, per-shell data, the significant shell-pair list, the
/// smoothed nuclei and the transformed kernel; no pair functions are stored.
pub struct GridLrCoulomb {
    nao: usize,
    omega: f64,
    beta: f64,
    wr: f64,
    eps: f64,
    grid: UniformGrid,
    shells: Vec<GridShell>,
    pairs: Vec<ShellPair>,
    nuclei: Vec<f64>,
    self_energy: f64,
    conv: Hockney,
    /// The caller's memory budget (bytes; `None` = the resolved default),
    /// checked again by every build.
    budget: Option<usize>,
    /// The pool charge for the stored grids, held for this object's lifetime.
    _held: Reservation,
    /// The pool `_held` debits (`None` when no pool was installed): a build
    /// running under another pool charges the stored grids there as well.
    held_pool: Option<MemoryPool>,
}

impl std::fmt::Debug for GridLrCoulomb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GridLrCoulomb")
            .field("nao", &self.nao)
            .field("omega", &self.omega)
            .field("h", &self.grid.h)
            .field("shape", &self.grid.n)
            .field("pairs", &self.pairs.len())
            .finish()
    }
}

/// `x`, refused unless finite and positive.
fn positive(x: f64, what: &str) -> Result<f64, FerricError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(FerricError::General(format!(
            "grid long-range Coulomb: {what} must be finite and > 0, got {x}"
        )))
    }
}

/// Admit `bytes` for `label`: against the caller's `budget` (resolved like
/// every other gate) and debited from the process memory pool when one is
/// installed. Refusal is [`FerricError::MemoryExhausted`].
fn admit(label: &str, bytes: usize, budget: Option<usize>) -> Result<Reservation, FerricError> {
    let label = format!("grid long-range Coulomb: {label}");
    check_alloc(&label, bytes, resolve_budget_bytes(budget)).map_err(|e| match e {
        FerricError::General(msg) => FerricError::MemoryExhausted(msg),
        other => other,
    })?;
    reserve_global(&label, bytes)
}

/// Bytes of the stored grids: smoothed nuclei and the transformed kernel.
fn stored_bytes(n: [usize; 3], big: [usize; 3]) -> usize {
    8usize.saturating_mul(
        n.iter()
            .product::<usize>()
            .saturating_add(big[0] * big[1] * (big[2] / 2 + 1)),
    )
}

/// Peak bytes of construction on top of the stored grids: the real-space
/// kernel on the padded grid and two complex padded arrays (the transform
/// and its x-pass copy).
fn setup_scratch_bytes(big: [usize; 3]) -> usize {
    let real = big[0] * big[1] * big[2];
    let cplx = big[0] * big[1] * (big[2] / 2 + 1);
    real.saturating_mul(8)
        .saturating_add(cplx.saturating_mul(32))
}

fn shells_of(prep: &PreparedBasis) -> Result<Vec<GridShell>, FerricError> {
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    prep.located_shells()
        .iter()
        .enumerate()
        .map(|(s, sh)| {
            let l = usize::try_from(sh.l).unwrap_or(usize::MAX);
            if l > md3c1e::MAX_L {
                return Err(FerricError::Unsupported {
                    feature: format!("grid long-range Coulomb with an l={} shell", sh.l),
                    reason: format!("collocation is implemented up to l={}", md3c1e::MAX_L),
                });
            }
            let comps = md3c1e::cart_components(l);
            let pure = sh.pure && l >= 2;
            Ok(GridShell {
                l,
                center: sh.center,
                exps: sh.exponents.to_vec(),
                coefs: sh
                    .exponents
                    .iter()
                    .zip(sh.coefficients)
                    .map(|(&a, &c)| c * md3c1e::prim_norm(a, l))
                    .collect(),
                c2s: pure.then(|| md3c1e::ferric_cart2sph(l)),
                nf: dims[s],
                off: offs[s],
                comps,
            })
        })
        .collect()
}

impl GridLrCoulomb {
    /// Set up for the basis `prep` at range-separation parameter `omega`
    /// (bohr⁻¹), grid spacing `h` (bohr), `margin` (bohr) around the nuclei
    /// and collocation threshold `eps`. Nuclear charges are the basis's
    /// effective ones (ECP cores removed, ghosts zero).
    ///
    /// Refuses a non-finite or non-positive `omega`, `h` or `eps`, an `h`
    /// whose volume element `h³` is not finite, an `omega` whose `β` or `ω_r`
    /// is not finite and positive, a negative or non-finite `margin`, a shell
    /// above l = 4, and a padded grid above [`MAX_PADDED_POINTS`].
    ///
    /// Memory: the construction peak (the real-space kernel and two complex
    /// arrays on the padded grid, plus the stored grids) is admitted against
    /// `budget` (bytes; `None` = the resolved default, `FERRIC_MEM_BUDGET_GB`
    /// or the auto-detected one) and the process memory pool before anything
    /// is allocated and held until construction ends; the stored grids then
    /// stay charged to that pool while this object lives. A build that runs
    /// under a different pool (Python installs one per call) charges them to
    /// that pool for its duration. Between builds, a pool installed after
    /// construction does not see them: the pool is a per-run ledger, and an
    /// object that outlives the run that made it is not charged to later
    /// ones. A refusal is
    /// [`FerricError::MemoryExhausted`]. Every [`build`](Self::build) admits
    /// its own scratch ([`build_bytes`](Self::build_bytes)) the same way.
    pub fn new(
        prep: &PreparedBasis,
        omega: f64,
        h: f64,
        margin: f64,
        eps: f64,
        budget: Option<usize>,
    ) -> Result<Self, FerricError> {
        let omega = positive(omega, "omega")?;
        let h = positive(h, "h (grid spacing)")?;
        positive(h.powi(3), "h^3 (the grid's volume element)")?;
        let eps = positive(eps, "eps")?;
        if !(margin.is_finite() && margin >= 0.0) {
            return Err(FerricError::General(format!(
                "grid long-range Coulomb: margin must be finite and >= 0, got {margin}"
            )));
        }
        let beta = positive(optimal_beta(omega), "the smoothing exponent beta")?;
        let wr = residual_omega(omega, beta).unwrap_or(f64::NAN);
        let wr = positive(wr, "the residual kernel parameter wr")?;
        let atoms: Vec<([f64; 3], f64)> = prep
            .atoms()
            .iter()
            .map(|a| ([a.x, a.y, a.z], a.atomic_number))
            .collect();
        // The largest smoothed-nucleus value, Z (beta/pi)^{3/2}, must be
        // finite or the source grid holds inf (omega = 1e110 overflows it).
        let zmax = atoms.iter().fold(1.0_f64, |m, a| m.max(a.1.abs()));
        positive(
            zmax * (beta / std::f64::consts::PI).powf(1.5),
            "the smoothed-nucleus peak Z (beta/pi)^1.5",
        )?;
        let coords: Vec<[f64; 3]> = atoms.iter().map(|a| a.0).collect();
        let grid = UniformGrid::around(&coords, h, margin)?;
        let too_big = |shape: [usize; 3]| {
            shape
                .iter()
                .try_fold(1usize, |acc, &m| acc.checked_mul(m))
                .is_none_or(|p| p > MAX_PADDED_POINTS)
        };
        let refuse = |shape: [usize; 3]| {
            FerricError::General(format!(
                "grid long-range Coulomb: grid {:?} at h = {h} pads to {shape:?} points, above \
                 the limit of {MAX_PADDED_POINTS}; use a larger h or a smaller margin",
                grid.n
            ))
        };
        // The doubled axes first (the least any padding needs), so a hopeless
        // shape is refused before the smooth-length search.
        let doubled = grid.n.map(|m| m.saturating_mul(2));
        if too_big(doubled) {
            return Err(refuse(doubled));
        }
        let padded = padded_shape(grid.n);
        if too_big(padded) {
            return Err(refuse(padded));
        }
        let stored = stored_bytes(grid.n, padded);
        // Held while constructing; swapped for the stored grids' charge at the end.
        let setup = admit(
            &format!("set-up (padded grid {padded:?})"),
            stored.saturating_add(setup_scratch_bytes(padded)),
            budget,
        )?;
        let shells = shells_of(prep)?;
        let pairs: Vec<ShellPair> = ShellPairSet::from_fn(shells.len(), Triangle::Lower, |a, b| {
            !prim_pairs(&shells[a], &shells[b], &grid, beta, eps).is_empty()
        })
        .iter()
        .map(|(a, b)| ShellPair {
            a: a as u32,
            b: b as u32,
        })
        .collect();
        let nuclei = smoothed_nuclei(&atoms, &grid, beta);
        if nuclei.iter().any(|v| !v.is_finite()) {
            return Err(FerricError::General(format!(
                "grid long-range Coulomb: the smoothed nuclei overflow at omega = {omega}"
            )));
        }
        let self_energy =
            atoms.iter().map(|a| a.1 * a.1).sum::<f64>() * omega / std::f64::consts::PI.sqrt();
        let conv = Hockney::new(grid.n, padded, h, wr);
        drop(setup);
        let held = admit(&format!("stored grids (grid {:?})", grid.n), stored, budget)?;
        let held_pool = if held.is_inert() { None } else { global() };
        Ok(Self {
            nao: prep.nbasis(),
            omega,
            beta,
            wr,
            eps,
            grid,
            shells,
            pairs,
            nuclei,
            self_energy,
            conv,
            budget,
            _held: held,
            held_pool,
        })
    }

    /// Number of AO basis functions.
    pub fn nao(&self) -> usize {
        self.nao
    }
    /// The range-separation parameter `ω`.
    pub fn omega(&self) -> f64 {
        self.omega
    }
    /// The smoothing exponent `β` ([`optimal_beta`]).
    pub fn beta(&self) -> f64 {
        self.beta
    }
    /// The residual kernel parameter `ω_r` ([`residual_omega`]).
    pub fn residual_omega(&self) -> f64 {
        self.wr
    }
    /// The collocation threshold `ε`.
    pub fn eps(&self) -> f64 {
        self.eps
    }
    /// The grid.
    pub fn grid(&self) -> &UniformGrid {
        &self.grid
    }
    /// The zero-padded FFT shape.
    pub fn padded_shape(&self) -> [usize; 3] {
        self.conv.big
    }
    /// Number of significant shell pairs (`a >= b`).
    pub fn n_pairs(&self) -> usize {
        self.pairs.len()
    }
    /// Bytes held between builds (smoothed nuclei and transformed kernel).
    pub fn memory_bytes(&self) -> usize {
        8 * (self.nuclei.len() + self.conv.kernel.len())
    }
    /// Peak bytes one [`build`](Self::build) allocates on top of
    /// [`memory_bytes`](Self::memory_bytes): the density accumulator and one
    /// band of group grids ([`density_band`](Self::density_band), a shape-only
    /// count), the source and potential, two complex padded arrays, and the
    /// AO-matrix assembly (the `nao × nao` result and the per-pair blocks, at
    /// most another `nao × nao`). Per-worker scratch of one primitive pair's
    /// box is not counted. Independent of the thread count.
    pub fn build_bytes(&self) -> usize {
        let [n0, n1, n2] = self.conv.big;
        let grids = self
            .grid
            .len()
            .saturating_mul(self.density_band().saturating_add(2));
        let cplx = (n0 * n1 * (n2 / 2 + 1)).saturating_mul(4);
        let ao = self.nao.saturating_mul(self.nao).saturating_mul(2);
        8usize.saturating_mul(grids.saturating_add(cplx).saturating_add(ao))
    }

    /// Admit one build: its scratch plus the stored grids against the
    /// caller's budget, and the scratch debited from the process pool. The
    /// stored grids are debited too when the installed pool is not the one
    /// construction charged (a Python call opens its own pool per call, so
    /// the construction pool is gone by the time `build` runs).
    fn admit_build(&self) -> Result<(Reservation, Reservation), FerricError> {
        let scratch = self.build_bytes();
        let label = "grid long-range Coulomb: build scratch";
        check_alloc(
            label,
            scratch.saturating_add(self.memory_bytes()),
            resolve_budget_bytes(self.budget),
        )
        .map_err(|e| match e {
            FerricError::General(msg) => FerricError::MemoryExhausted(msg),
            other => other,
        })?;
        let current = global();
        let charged_here = match (&self.held_pool, &current) {
            (Some(held), Some(cur)) => held.same_pool(cur),
            _ => false,
        };
        let stored = if charged_here || current.is_none() {
            Reservation::inert("grid long-range Coulomb: stored grids")
        } else {
            reserve_global(
                "grid long-range Coulomb: stored grids (this build's pool)",
                self.memory_bytes(),
            )?
        };
        Ok((stored, reserve_global(label, scratch)?))
    }

    /// `(M, E)` and the grid's electron count for the symmetric AO density
    /// `d` (a TOTAL density, `2 C_occ C_occᵀ` closed shell).
    pub fn build(&self, d: &Array2<f64>) -> Result<GridLrBuild, FerricError> {
        if d.dim() != (self.nao, self.nao) {
            return Err(FerricError::General(format!(
                "grid long-range Coulomb: density is {:?}, expected ({n}, {n})",
                d.dim(),
                n = self.nao
            )));
        }
        let _scratch = self.admit_build()?;
        let rho = self.density_on_grid(d);
        let h3 = self.grid.h.powi(3);
        // Compensated serial sums: O(grid) next to the FFTs, a fixed order
        // (so no thread-count dependence), and error ≈ 2u·Σ|t|.
        let electrons = compensated_sum_with_abs(rho.iter().copied()).0 * h3;
        let src: Vec<f64> = self.nuclei.iter().zip(&rho).map(|(n, r)| n - r).collect();
        drop(rho);
        let v = self.conv.potential(&src);
        let sv = compensated_sum_with_abs(src.iter().zip(&v).map(|(s, v)| s * v)).0;
        let energy = 0.5 * h3 * sv - self.self_energy;
        let matrix = self.matrix_from_potential(&v);
        Ok(GridLrBuild {
            matrix,
            energy,
            electrons,
        })
    }

    /// Groups the pair list is split into for the density: contiguous runs
    /// of pairs, each summed serially onto its own grid. A shape-only count,
    /// so the per-point addition order, and the bits, never depend on the
    /// thread count or the scheduling.
    fn density_groups(&self) -> usize {
        self.pairs.len().div_ceil(self.pairs_per_group())
    }

    /// Pairs in each density group but the last (shape-only).
    fn pairs_per_group(&self) -> usize {
        self.pairs.len().div_ceil(DENSITY_GROUPS).max(1)
    }

    /// Group grids held at once while folding ([`MAX_FOLD_PARTIALS`] at most;
    /// shape-only, and it cannot change a result).
    fn density_band(&self) -> usize {
        self.density_groups().clamp(1, MAX_FOLD_PARTIALS)
    }

    /// `ρ̃(g) = Σ_μν D_μν ρ̃_μν(g)` on the grid: the pairs in
    /// [`density_groups`](Self::density_groups) fixed contiguous groups, each
    /// summed in pair order onto its own grid, the group grids folded onto
    /// `ρ̃` in group order ([`grouped_deterministic_fold_columns`]).
    fn density_on_grid(&self, d: &Array2<f64>) -> Vec<f64> {
        let mut rho = vec![0.0; self.grid.len()];
        let groups = self.density_groups();
        let per = self.pairs_per_group();
        let mut scratch = Vec::new();
        grouped_deterministic_fold_columns(
            &mut rho,
            groups,
            self.density_band(),
            &mut scratch,
            |g, y| {
                y.fill(0.0);
                let end = ((g + 1) * per).min(self.pairs.len());
                for &pair in &self.pairs[g * per..end] {
                    self.add_pair_density(pair, d, y);
                }
            },
        );
        rho
    }

    /// The `(ncart_a × ncart_b)` Cartesian density of the pair: the spherical
    /// transform of `D_ab` (+ `D_baᵀ` off the diagonal) pushed back.
    fn cartesian_density(
        &self,
        sa: &GridShell,
        sb: &GridShell,
        d: &Array2<f64>,
        diag: bool,
    ) -> Vec<f64> {
        let (nfa, nfb) = (sa.nf, sb.nf);
        let mut dt = vec![0.0; nfa * nfb];
        for i in 0..nfa {
            for j in 0..nfb {
                let mut v = d[[sa.off + i, sb.off + j]];
                if !diag {
                    v += d[[sb.off + j, sa.off + i]];
                }
                dt[i * nfb + j] = v;
            }
        }
        // left: (ncart_a × nfa) · dt ; right: · (nfb × ncart_b)
        let left = apply_c2s_left(sa, &dt, nfb);
        apply_c2s_right(sb, &left, sa.ncart())
    }

    /// Add one shell pair's `Σ D_μν ρ̃_μν` into the grid `rho`.
    fn add_pair_density(&self, pair: ShellPair, d: &Array2<f64>, rho: &mut [f64]) {
        let (sa, sb) = (&self.shells[pair.a as usize], &self.shells[pair.b as usize]);
        let dc = self.cartesian_density(sa, sb, d, pair.a == pair.b);
        let l = sa.l + sb.l;
        let nt = l + 1;
        let [_, n1, n2] = self.grid.n;
        let mut work = PairWork::new(sa, sb);
        for pp in prim_pairs(sa, sb, &self.grid, self.beta, self.eps) {
            work.hermite_density(sa, sb, &pp, &dc);
            let lam = hermite_gauss_axes(&pp, l, &self.grid);
            let [nx, ny, nz] = pp.dims();
            // U1[ty][tz][x] = Σ_tx G[tx,ty,tz] Λx[tx][x]
            let mut u1 = vec![0.0; nt * nt * nx];
            for tx in 0..nt {
                let lx = &lam[0][tx * nx..(tx + 1) * nx];
                for ty in 0..nt - tx {
                    for tz in 0..nt - tx - ty {
                        let g = work.g[(tx * nt + ty) * nt + tz];
                        if g == 0.0 {
                            continue;
                        }
                        let row = &mut u1[(ty * nt + tz) * nx..(ty * nt + tz + 1) * nx];
                        row.iter_mut().zip(lx).for_each(|(u, &x)| *u += g * x);
                    }
                }
            }
            // U2[tz][x][y] = Σ_ty U1[ty][tz][x] Λy[ty][y]
            let mut u2 = vec![0.0; nt * nx * ny];
            for ty in 0..nt {
                let ly = &lam[1][ty * ny..(ty + 1) * ny];
                for tz in 0..nt - ty {
                    for x in 0..nx {
                        let c = u1[(ty * nt + tz) * nx + x];
                        if c == 0.0 {
                            continue;
                        }
                        let row = &mut u2[(tz * nx + x) * ny..(tz * nx + x + 1) * ny];
                        row.iter_mut().zip(ly).for_each(|(u, &y)| *u += c * y);
                    }
                }
            }
            // ρ[x][y][z] += Σ_tz U2[tz][x][y] Λz[tz][z]
            for x in 0..nx {
                for y in 0..ny {
                    let base = ((pp.lo[0] + x) * n1 + pp.lo[1] + y) * n2 + pp.lo[2];
                    let line = &mut rho[base..base + nz];
                    for tz in 0..nt {
                        let c = u2[(tz * nx + x) * ny + y];
                        if c == 0.0 {
                            continue;
                        }
                        let lz = &lam[2][tz * nz..(tz + 1) * nz];
                        line.iter_mut().zip(lz).for_each(|(r, &z)| *r += c * z);
                    }
                }
            }
        }
    }

    /// `M_μν = −h³ Σ_g ρ̃_μν(g) V(g)` for every significant pair, symmetric.
    fn matrix_from_potential(&self, v: &[f64]) -> Array2<f64> {
        let blocks: Vec<Vec<f64>> = self
            .pairs
            .par_iter()
            .map(|&p| self.pair_matrix(p, v))
            .collect();
        let mut m = Array2::<f64>::zeros((self.nao, self.nao));
        for (pair, blk) in self.pairs.iter().zip(blocks) {
            let (sa, sb) = (&self.shells[pair.a as usize], &self.shells[pair.b as usize]);
            for i in 0..sa.nf {
                for j in 0..sb.nf {
                    let x = blk[i * sb.nf + j];
                    m[[sa.off + i, sb.off + j]] = x;
                    m[[sb.off + j, sa.off + i]] = x;
                }
            }
        }
        m
    }

    /// One pair's `(nf_a × nf_b)` block of `M`.
    fn pair_matrix(&self, pair: ShellPair, v: &[f64]) -> Vec<f64> {
        let (sa, sb) = (&self.shells[pair.a as usize], &self.shells[pair.b as usize]);
        let l = sa.l + sb.l;
        let nt = l + 1;
        let [_, n1, n2] = self.grid.n;
        let mut work = PairWork::new(sa, sb);
        let mut mc = vec![0.0; sa.ncart() * sb.ncart()];
        for pp in prim_pairs(sa, sb, &self.grid, self.beta, self.eps) {
            let lam = hermite_gauss_axes(&pp, l, &self.grid);
            let [nx, ny, nz] = pp.dims();
            // W2[tz][x][y] = Σ_z Λz[tz][z] V[x][y][z]
            let mut w2 = vec![0.0; nt * nx * ny];
            for x in 0..nx {
                for y in 0..ny {
                    let base = ((pp.lo[0] + x) * n1 + pp.lo[1] + y) * n2 + pp.lo[2];
                    let line = &v[base..base + nz];
                    for tz in 0..nt {
                        let lz = &lam[2][tz * nz..(tz + 1) * nz];
                        w2[(tz * nx + x) * ny + y] =
                            line.iter().zip(lz).map(|(a, b)| a * b).sum::<f64>();
                    }
                }
            }
            // W1[ty][tz][x] = Σ_y Λy[ty][y] W2[tz][x][y]
            let mut w1 = vec![0.0; nt * nt * nx];
            for ty in 0..nt {
                let ly = &lam[1][ty * ny..(ty + 1) * ny];
                for tz in 0..nt - ty {
                    for x in 0..nx {
                        let row = &w2[(tz * nx + x) * ny..(tz * nx + x + 1) * ny];
                        w1[(ty * nt + tz) * nx + x] =
                            row.iter().zip(ly).map(|(a, b)| a * b).sum::<f64>();
                    }
                }
            }
            // W[tx,ty,tz] = Σ_x Λx[tx][x] W1[ty][tz][x]
            for tx in 0..nt {
                let lx = &lam[0][tx * nx..(tx + 1) * nx];
                for ty in 0..nt - tx {
                    for tz in 0..nt - tx - ty {
                        let row = &w1[(ty * nt + tz) * nx..(ty * nt + tz + 1) * nx];
                        work.g[(tx * nt + ty) * nt + tz] =
                            row.iter().zip(lx).map(|(a, b)| a * b).sum::<f64>();
                    }
                }
            }
            work.cartesian_matrix(sa, sb, &pp, &mut mc);
        }
        let scale = -self.grid.h.powi(3);
        let left = apply_c2s_t_left(sa, &mc, sb.ncart());
        let mut blk = apply_c2s_t_right(sb, &left, sa.nf);
        blk.iter_mut().for_each(|x| *x *= scale);
        blk
    }
}

/// `(nrow_out × ncols)`: `C_aᵀ`-side transform of a `(nf_a × ncols)` block to
/// `(ncart_a × ncols)`, i.e. `out = C_a · x` (C is `ncart × nf`).
fn apply_c2s_left(s: &GridShell, x: &[f64], ncols: usize) -> Vec<f64> {
    let Some(c) = &s.c2s else {
        return x.to_vec();
    };
    let (nc, nf) = (s.ncart(), s.nf);
    let mut out = vec![0.0; nc * ncols];
    for i in 0..nc {
        for f in 0..nf {
            let w = c[i * nf + f];
            if w == 0.0 {
                continue;
            }
            for j in 0..ncols {
                out[i * ncols + j] += w * x[f * ncols + j];
            }
        }
    }
    out
}

/// `x · C_bᵀ`: a `(nrows × nf_b)` block to `(nrows × ncart_b)`.
fn apply_c2s_right(s: &GridShell, x: &[f64], nrows: usize) -> Vec<f64> {
    let Some(c) = &s.c2s else {
        return x.to_vec();
    };
    let (nc, nf) = (s.ncart(), s.nf);
    let mut out = vec![0.0; nrows * nc];
    for r in 0..nrows {
        for j in 0..nc {
            out[r * nc + j] = (0..nf).map(|f| x[r * nf + f] * c[j * nf + f]).sum();
        }
    }
    out
}

/// `C_aᵀ · x`: a `(ncart_a × ncols)` block to `(nf_a × ncols)`.
fn apply_c2s_t_left(s: &GridShell, x: &[f64], ncols: usize) -> Vec<f64> {
    let Some(c) = &s.c2s else {
        return x.to_vec();
    };
    let (nc, nf) = (s.ncart(), s.nf);
    let mut out = vec![0.0; nf * ncols];
    for i in 0..nc {
        for f in 0..nf {
            let w = c[i * nf + f];
            if w == 0.0 {
                continue;
            }
            for j in 0..ncols {
                out[f * ncols + j] += w * x[i * ncols + j];
            }
        }
    }
    out
}

/// `x · C_b`: a `(nrows × ncart_b)` block to `(nrows × nf_b)`.
fn apply_c2s_t_right(s: &GridShell, x: &[f64], nrows: usize) -> Vec<f64> {
    let Some(c) = &s.c2s else {
        return x.to_vec();
    };
    let (nc, nf) = (s.ncart(), s.nf);
    let mut out = vec![0.0; nrows * nf];
    for r in 0..nrows {
        for f in 0..nf {
            out[r * nf + f] = (0..nc).map(|j| x[r * nc + j] * c[j * nf + f]).sum();
        }
    }
    out
}

/// Per-pair scratch: the three E tables and the Hermite array `G_tuv`.
struct PairWork {
    la: usize,
    lb: usize,
    e: [Vec<f64>; 3],
    g: Vec<f64>,
}

impl PairWork {
    fn new(sa: &GridShell, sb: &GridShell) -> Self {
        let (la, lb) = (sa.l, sb.l);
        let nt = la + lb + 1;
        let ne = (la + 1) * (lb + 1) * nt;
        Self {
            la,
            lb,
            e: [vec![0.0; ne], vec![0.0; ne], vec![0.0; ne]],
            g: vec![0.0; nt * nt * nt],
        }
    }
    fn fill_e(&mut self, sa: &GridShell, sb: &GridShell, pp: &PrimPair) {
        for d in 0..3 {
            md3c1e::e_table(
                self.la,
                self.lb,
                pp.a,
                pp.b,
                sa.center[d] - sb.center[d],
                &mut self.e[d],
            );
        }
    }
    /// Offset of `E^{ij}_0` in an E table.
    fn e_off(&self, i: u8, j: u8) -> usize {
        (i as usize * (self.lb + 1) + j as usize) * (self.la + self.lb + 1)
    }
    /// `G_tuv = c_a c_b Σ_ij D^cart_ij E^x E^y E^z`.
    fn hermite_density(&mut self, sa: &GridShell, sb: &GridShell, pp: &PrimPair, dc: &[f64]) {
        self.fill_e(sa, sb, pp);
        self.g.iter_mut().for_each(|x| *x = 0.0);
        let nt = self.la + self.lb + 1;
        let nb = sb.ncart();
        for (i, ci) in sa.comps.iter().enumerate() {
            for (j, cj) in sb.comps.iter().enumerate() {
                let w = pp.dd * dc[i * nb + j];
                if w == 0.0 {
                    continue;
                }
                let (ox, oy, oz) = (
                    self.e_off(ci[0], cj[0]),
                    self.e_off(ci[1], cj[1]),
                    self.e_off(ci[2], cj[2]),
                );
                for tx in 0..=(ci[0] + cj[0]) as usize {
                    let wx = w * self.e[0][ox + tx];
                    for ty in 0..=(ci[1] + cj[1]) as usize {
                        let wxy = wx * self.e[1][oy + ty];
                        for tz in 0..=(ci[2] + cj[2]) as usize {
                            self.g[(tx * nt + ty) * nt + tz] += wxy * self.e[2][oz + tz];
                        }
                    }
                }
            }
        }
    }
    /// `mc_ij += c_a c_b Σ_tuv E^x E^y E^z W_tuv`, with `W` in `self.g`.
    fn cartesian_matrix(&mut self, sa: &GridShell, sb: &GridShell, pp: &PrimPair, mc: &mut [f64]) {
        self.fill_e(sa, sb, pp);
        let nt = self.la + self.lb + 1;
        let nb = sb.ncart();
        for (i, ci) in sa.comps.iter().enumerate() {
            for (j, cj) in sb.comps.iter().enumerate() {
                let (ox, oy, oz) = (
                    self.e_off(ci[0], cj[0]),
                    self.e_off(ci[1], cj[1]),
                    self.e_off(ci[2], cj[2]),
                );
                let mut acc = 0.0;
                for tx in 0..=(ci[0] + cj[0]) as usize {
                    let ex = self.e[0][ox + tx];
                    for ty in 0..=(ci[1] + cj[1]) as usize {
                        let exy = ex * self.e[1][oy + ty];
                        for tz in 0..=(ci[2] + cj[2]) as usize {
                            acc += exy * self.e[2][oz + tz] * self.g[(tx * nt + ty) * nt + tz];
                        }
                    }
                }
                mc[i * nb + j] += pp.dd * acc;
            }
        }
    }
}

/// The kept primitive pairs of `(sa, sb)` with their clipped boxes (empty =
/// the shell pair is not significant).
fn prim_pairs(
    sa: &GridShell,
    sb: &GridShell,
    grid: &UniformGrid,
    beta: f64,
    eps: f64,
) -> Vec<PrimPair> {
    let r = [0, 1, 2].map(|d| sa.center[d] - sb.center[d]);
    let r2 = r.iter().map(|x| x * x).sum::<f64>();
    let lsum = (sa.l + sb.l) as f64;
    let mut out = Vec::new();
    for (&a, &ca) in sa.exps.iter().zip(&sa.coefs) {
        for (&b, &cb) in sb.exps.iter().zip(&sb.coefs) {
            let p = a + b;
            let pref =
                (ca * cb).abs() * (-a * b / p * r2).exp() * (std::f64::consts::PI / p).powf(1.5);
            if pref < eps * 1e-2 {
                continue;
            }
            let q = p * beta / (p + beta);
            let s = (beta / (p + beta)).sqrt();
            let rad = ((pref / eps).ln().max(0.0) / q).sqrt() + 0.75 * lsum / q.sqrt();
            let center = [0, 1, 2].map(|d| (a * sa.center[d] + b * sb.center[d]) / p);
            let mut lo = [0usize; 3];
            let mut hi = [0usize; 3];
            let mut empty = false;
            for d in 0..3 {
                let l = ((center[d] - rad - grid.origin[d]) / grid.h).ceil();
                let u = ((center[d] + rad - grid.origin[d]) / grid.h).floor() + 1.0;
                let l = l.max(0.0);
                let u = u.min(grid.n[d] as f64);
                if u <= l {
                    empty = true;
                    break;
                }
                lo[d] = l as usize;
                hi[d] = u as usize;
            }
            if empty {
                continue;
            }
            out.push(PrimPair {
                a,
                b,
                dd: ca * cb,
                q,
                s,
                center,
                lo,
                hi,
            });
        }
    }
    out
}

/// The smoothed Hermite Gaussians `s q^{t/2} H_t(√q u) e^{−q u²}`,
/// `t = 0..=l`, on the pair's box along each axis: `[axis][t * n_d + i]`.
fn hermite_gauss_axes(pp: &PrimPair, l: usize, grid: &UniformGrid) -> [Vec<f64>; 3] {
    let sq = pp.q.sqrt();
    [0, 1, 2].map(|d| {
        let n = pp.hi[d] - pp.lo[d];
        let mut out = vec![0.0; (l + 1) * n];
        for i in 0..n {
            let u = grid.coord(d, pp.lo[d] + i) - pp.center[d];
            let y = sq * u;
            let g = pp.s * (-pp.q * u * u).exp();
            let (mut hm1, mut h0) = (0.0, 1.0);
            let mut qt = 1.0;
            for t in 0..=l {
                out[t * n + i] = qt * h0 * g;
                let hp1 = 2.0 * y * h0 - 2.0 * t as f64 * hm1;
                hm1 = h0;
                h0 = hp1;
                qt *= sq;
            }
        }
        out
    })
}

/// `Σ_A Z_A (β/π)^{3/2} e^{−β|r−R_A|²}` sampled on the grid.
fn smoothed_nuclei(atoms: &[([f64; 3], f64)], grid: &UniformGrid, beta: f64) -> Vec<f64> {
    let [_, n1, n2] = grid.n;
    let mut out = vec![0.0; grid.len()];
    let norm = (beta / std::f64::consts::PI).powf(1.5);
    let reach = (NUCLEUS_CUTOFF / beta).sqrt();
    for &(r, z) in atoms {
        if z == 0.0 {
            continue;
        }
        let range = |d: usize| {
            let lo = ((r[d] - reach - grid.origin[d]) / grid.h).ceil().max(0.0) as usize;
            let hi = (((r[d] + reach - grid.origin[d]) / grid.h).floor() + 1.0)
                .clamp(0.0, grid.n[d] as f64) as usize;
            (lo, hi.max(lo))
        };
        let g = |d: usize, i: usize| (-beta * (grid.coord(d, i) - r[d]).powi(2)).exp();
        let (x0, x1) = range(0);
        let (y0, y1) = range(1);
        let (z0, z1) = range(2);
        let gz: Vec<f64> = (z0..z1).map(|k| g(2, k)).collect();
        for i in x0..x1 {
            let gx = z * norm * g(0, i);
            for j in y0..y1 {
                let gxy = gx * g(1, j);
                let base = (i * n1 + j) * n2;
                for (k, &gzk) in (z0..z1).zip(&gz) {
                    out[base + k] += gxy * gzk;
                }
            }
        }
    }
    out
}

/// Smallest `m >= n` whose prime factors are all 2, 3, 5 or 7.
fn smooth_at_least(n: usize) -> usize {
    let mut m = n.max(1);
    loop {
        let mut r = m;
        for p in [2, 3, 5, 7] {
            while r.is_multiple_of(p) {
                r /= p;
            }
        }
        if r == 1 {
            return m;
        }
        m += 1;
    }
}

/// The padded FFT shape for a grid of `n` points per axis: at least `2n`
/// (Hockney's isolated convolution), rounded up to an FFT-friendly size.
fn padded_shape(n: [usize; 3]) -> [usize; 3] {
    n.map(|m| smooth_at_least(2 * m))
}

/// Isolated convolution with `erf(ω_r r)/r` on a grid by zero padding:
/// `V(g) = h³ Σ_{g'} K(g − g') src(g')`, exact for the discrete sum.
struct Hockney {
    n: [usize; 3],
    big: [usize; 3],
    /// `h³ · FFT(K)`, real (the kernel is even), `big[0] × big[1] × kz`.
    kernel: Vec<f64>,
    r2c: Arc<dyn RealToComplex<f64>>,
    c2r: Arc<dyn ComplexToReal<f64>>,
    fwd: [Arc<dyn Fft<f64>>; 2],
    inv: [Arc<dyn Fft<f64>>; 2],
}

impl Hockney {
    fn new(n: [usize; 3], big: [usize; 3], h: f64, wr: f64) -> Self {
        let mut rp = RealFftPlanner::<f64>::new();
        let mut cp = FftPlanner::<f64>::new();
        let mut me = Self {
            n,
            big,
            kernel: Vec::new(),
            r2c: rp.plan_fft_forward(big[2]),
            c2r: rp.plan_fft_inverse(big[2]),
            fwd: [cp.plan_fft_forward(big[0]), cp.plan_fft_forward(big[1])],
            inv: [cp.plan_fft_inverse(big[0]), cp.plan_fft_inverse(big[1])],
        };
        let image = |m: usize, nn: usize| (m.min(nn - m) as f64) * h;
        let [b0, b1, b2] = big;
        let at_zero = 2.0 * wr / std::f64::consts::PI.sqrt();
        let mut k = vec![0.0; b0 * b1 * b2];
        k.par_chunks_mut(b1 * b2).enumerate().for_each(|(i, slab)| {
            let x = image(i, b0);
            for j in 0..b1 {
                let y = image(j, b1);
                for l in 0..b2 {
                    let z = image(l, b2);
                    let r = (x * x + y * y + z * z).sqrt();
                    slab[j * b2 + l] = if r > 0.0 { erf(wr * r) / r } else { at_zero };
                }
            }
        });
        let h3 = h.powi(3);
        me.kernel = me.forward(&k, big).iter().map(|c| c.re * h3).collect();
        me
    }

    /// Number of complex points along the last axis after the real FFT.
    fn kz(&self) -> usize {
        self.big[2] / 2 + 1
    }

    /// 3-D real FFT of `src` (`active` points per axis, zero-padded to `big`).
    fn forward(&self, src: &[f64], active: [usize; 3]) -> Vec<C64> {
        let [b0, b1, b2] = self.big;
        let kz = self.kz();
        let [a0, a1, a2] = active;
        let mut c = vec![C64::new(0.0, 0.0); b0 * b1 * kz];
        // z: real-to-complex on the lines that hold data.
        c.par_chunks_mut(kz).enumerate().for_each_init(
            || (vec![0.0; b2], self.r2c.make_scratch_vec()),
            |(line, scratch), (li, out)| {
                let (x, y) = (li / b1, li % b1);
                if x >= a0 || y >= a1 {
                    return;
                }
                line.iter_mut().for_each(|v| *v = 0.0);
                let base = (x * a1 + y) * a2;
                line[..a2].copy_from_slice(&src[base..base + a2]);
                self.r2c
                    .process_with_scratch(line, out, scratch)
                    .expect("real FFT lengths match the plan");
            },
        );
        // y: on the slabs x < a0 (the rest is zero).
        self.axis_y(&mut c, a0, &self.fwd[1]);
        // x: every (y, kz) column.
        self.axis_x(&mut c, &self.fwd[0]);
        c
    }

    /// Complex FFT along y of every slab `x < nx`.
    fn axis_y(&self, c: &mut [C64], nx: usize, fft: &Arc<dyn Fft<f64>>) {
        let b1 = self.big[1];
        let kz = self.kz();
        c.par_chunks_mut(b1 * kz).take(nx).for_each_init(
            || {
                (
                    vec![C64::new(0.0, 0.0); b1],
                    vec![C64::new(0.0, 0.0); fft.get_inplace_scratch_len()],
                )
            },
            |(line, scratch), slab| {
                for k in 0..kz {
                    for y in 0..b1 {
                        line[y] = slab[y * kz + k];
                    }
                    fft.process_with_scratch(line, scratch);
                    for y in 0..b1 {
                        slab[y * kz + k] = line[y];
                    }
                }
            },
        );
    }

    /// Complex FFT along x of every `(y, kz)` column.
    fn axis_x(&self, c: &mut [C64], fft: &Arc<dyn Fft<f64>>) {
        let b0 = self.big[0];
        let cols = self.big[1] * self.kz();
        let lines: Vec<Vec<C64>> = (0..cols)
            .into_par_iter()
            .map_init(
                || vec![C64::new(0.0, 0.0); fft.get_inplace_scratch_len()],
                |scratch, col| {
                    let mut line: Vec<C64> = (0..b0).map(|x| c[x * cols + col]).collect();
                    fft.process_with_scratch(&mut line, scratch);
                    line
                },
            )
            .collect();
        c.par_chunks_mut(cols).enumerate().for_each(|(x, slab)| {
            for (col, v) in slab.iter_mut().enumerate() {
                *v = lines[col][x];
            }
        });
    }

    /// The potential of `src` (the grid's own shape) on the grid.
    fn potential(&self, src: &[f64]) -> Vec<f64> {
        let [b0, b1, b2] = self.big;
        let [n0, n1, n2] = self.n;
        let kz = self.kz();
        let mut c = self.forward(src, self.n);
        c.par_iter_mut()
            .zip(&self.kernel)
            .for_each(|(c, k)| *c *= *k);
        self.axis_x(&mut c, &self.inv[0]);
        self.axis_y(&mut c, n0, &self.inv[1]);
        let norm = 1.0 / (b0 * b1 * b2) as f64;
        let mut v = vec![0.0; n0 * n1 * n2];
        v.par_chunks_mut(n2).enumerate().for_each_init(
            || {
                (
                    vec![C64::new(0.0, 0.0); kz],
                    vec![0.0; b2],
                    self.c2r.make_scratch_vec(),
                )
            },
            |(spec, line, scratch), (li, out)| {
                let (x, y) = (li / n1, li % n1);
                let base = (x * b1 + y) * kz;
                spec.copy_from_slice(&c[base..base + kz]);
                // The DC (and, for even length, Nyquist) bins of a real signal
                // are real; drop the rounding-level imaginary parts.
                spec[0].im = 0.0;
                if b2.is_multiple_of(2) {
                    spec[kz - 1].im = 0.0;
                }
                self.c2r
                    .process_with_scratch(spec, line, scratch)
                    .expect("inverse real FFT lengths match the plan");
                out.iter_mut()
                    .zip(&line[..n2])
                    .for_each(|(o, l)| *o = l * norm);
            },
        );
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_and_residual_satisfy_the_split() {
        for w in [0.15, 0.3, 1.0] {
            let b = optimal_beta(w);
            let wr = residual_omega(w, b).unwrap();
            assert!((2.0 / b + 1.0 / (wr * wr) - 1.0 / (w * w)).abs() < 1e-12 / (w * w));
        }
        assert!(residual_omega(0.3, 0.18).is_none());
    }

    #[test]
    fn grid_is_centred_and_covers_the_margin() {
        let g = UniformGrid::around(&[[0.0, 0.0, 0.0], [3.0, 1.0, 0.0]], 1.0, 10.0).unwrap();
        assert_eq!(g.n, [24, 22, 21]);
        for d in 0..3 {
            let mid = g.origin[d] + 0.5 * g.h * (g.n[d] - 1) as f64;
            let want = [1.5, 0.5, 0.0][d];
            assert!((mid - want).abs() < 1e-12);
        }
    }

    #[test]
    fn padding_is_smooth_and_at_least_twice() {
        assert_eq!(smooth_at_least(22), 24);
        assert_eq!(smooth_at_least(2 * 11), 24);
        assert_eq!(smooth_at_least(2 * 31), 63);
        assert_eq!(smooth_at_least(1), 1);
        for n in 1..200 {
            let m = smooth_at_least(2 * n);
            assert!(m >= 2 * n);
        }
    }

    /// The FFT convolution equals the direct discrete sum.
    #[test]
    fn hockney_matches_the_direct_sum() {
        let n = [5, 4, 6];
        let (h, wr) = (0.7, 0.4);
        let conv = Hockney::new(n, padded_shape(n), h, wr);
        let len = n.iter().product::<usize>();
        let src: Vec<f64> = (0..len)
            .map(|i| ((i * 37 % 11) as f64 - 5.0) * 0.1)
            .collect();
        let v = conv.potential(&src);
        let idx = |i: usize, j: usize, k: usize| (i * n[1] + j) * n[2] + k;
        let mut worst = 0.0_f64;
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let mut s = 0.0;
                    for a in 0..n[0] {
                        for b in 0..n[1] {
                            for c in 0..n[2] {
                                let dx = (i as f64 - a as f64) * h;
                                let dy = (j as f64 - b as f64) * h;
                                let dz = (k as f64 - c as f64) * h;
                                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                                let kv = if r > 0.0 {
                                    erf(wr * r) / r
                                } else {
                                    2.0 * wr / std::f64::consts::PI.sqrt()
                                };
                                s += kv * src[idx(a, b, c)];
                            }
                        }
                    }
                    let err = (v[idx(i, j, k)] - s * h.powi(3)).abs();
                    assert!(err.is_finite(), "non-finite potential at {i},{j},{k}");
                    worst = worst.max(err);
                }
            }
        }
        assert!(worst < 1e-13, "worst {worst}");
    }

    fn ethane_grid(h: f64) -> (GridLrCoulomb, Array2<f64>) {
        let path = format!(
            "{}/../../testdata/molecules/alkane_2.xyz",
            env!("CARGO_MANIFEST_DIR")
        );
        let mol = ferric_core::mol::Molecule::load_xyz(&path).unwrap();
        let bs = ferric_core::basis::bundled("def2-svp").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let n = prep.nbasis();
        let d = Array2::from_shape_fn((n, n), |(i, j)| {
            let x = ((i * 37 + j * 11 + 5) % 23) as f64 / 23.0 - 0.4;
            let y = ((j * 37 + i * 11 + 5) % 23) as f64 / 23.0 - 0.4;
            if i == j {
                0.5 + 0.25 * x
            } else {
                0.05 * (x + y) * (-0.1 * (i as f64 - j as f64).abs()).exp()
            }
        });
        let g = GridLrCoulomb::new(&prep, 0.3, h, 10.0, 1e-11, None).unwrap();
        (g, d)
    }

    /// A build gives the same bits at 1, 2 and 6 threads: the density's
    /// per-point addition order is fixed by the pair groups, and the electron
    /// count and energy are serial compensated sums.
    #[test]
    fn a_build_is_independent_of_the_thread_count() {
        let (g, d) = ethane_grid(1.2);
        assert!(g.pairs.len() > g.density_groups(), "more pairs than groups");
        let run = |t: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap();
            pool.install(|| g.build(&d).unwrap())
        };
        let bits = |b: &GridLrBuild| {
            let mut v: Vec<u64> = b.matrix.iter().map(|x| x.to_bits()).collect();
            v.push(b.energy.to_bits());
            v.push(b.electrons.to_bits());
            v
        };
        let one = bits(&run(1));
        for t in [2, 6] {
            assert_eq!(bits(&run(t)), one, "{t} threads");
        }
    }

    /// The grouped density against a per-point compensated (Neumaier) sum of
    /// the pair contributions: within the a-priori bound `γ_n·Σ|t|` of an
    /// `n`-pair sum at every point. Prints the worst error and its bound.
    #[test]
    fn the_grouped_density_is_within_the_rounding_bound() {
        let (g, d) = ethane_grid(1.5);
        let ng = g.grid.len();
        let (mut s, mut c, mut a) = (vec![0.0; ng], vec![0.0; ng], vec![0.0; ng]);
        let mut t = vec![0.0; ng];
        for &pair in &g.pairs {
            t.fill(0.0);
            g.add_pair_density(pair, &d, &mut t);
            for i in 0..ng {
                let (si, ti) = (s[i], t[i]);
                let u = si + ti;
                c[i] += if si.abs() >= ti.abs() {
                    (si - u) + ti
                } else {
                    (ti - u) + si
                };
                s[i] = u;
                a[i] += ti.abs();
            }
        }
        let rho = g.density_on_grid(&d);
        let n = g.pairs.len();
        let (mut worst, mut worst_bound, mut over) = (0.0_f64, 0.0_f64, 0usize);
        for i in 0..ng {
            let err = (rho[i] - (s[i] + c[i])).abs();
            let bound = ferric_core::linalg::contraction_tolerance(n, 0, a[i]);
            over += usize::from(err > bound);
            if err > worst {
                (worst, worst_bound) = (err, bound);
            }
        }
        eprintln!(
            "grouped density: worst |err| {worst:.3e} (bound there {worst_bound:.3e}), \
             {n} pairs, {ng} points"
        );
        assert_eq!(over, 0, "points above the rounding bound");
    }

    /// The smoothed Hermite functions against their closed forms at t = 0, 1, 2.
    #[test]
    fn hermite_gauss_closed_forms() {
        let grid = UniformGrid {
            origin: [-2.0, -2.0, -2.0],
            h: 0.5,
            n: [9, 9, 9],
        };
        let pp = PrimPair {
            a: 1.0,
            b: 1.0,
            dd: 1.0,
            q: 0.7,
            s: 0.8,
            center: [0.1, -0.2, 0.3],
            lo: [0, 0, 0],
            hi: [9, 9, 9],
        };
        let lam = hermite_gauss_axes(&pp, 2, &grid);
        for i in 0..9 {
            let u = grid.coord(0, i) - 0.1;
            let g = 0.8 * (-0.7 * u * u).exp();
            assert!((lam[0][i] - g).abs() < 1e-15);
            assert!((lam[0][9 + i] - 2.0 * 0.7 * u * g).abs() < 1e-14);
            let want2 = 0.7 * (4.0 * 0.7 * u * u - 2.0) * g;
            assert!((lam[0][18 + i] - want2).abs() < 1e-14);
        }
    }
}
