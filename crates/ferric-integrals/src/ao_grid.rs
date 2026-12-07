//! Evaluate Gaussian-type orbital (GTO) basis functions on a 3D Cartesian grid.
//!
//! Core AO evaluator shared by `ferric-dft` (Becke-Lebedev grids) and
//! `ferric-export` (cube-file grids).

use ferric_core::basis::{num_functions, BasisSet};
use ferric_core::mol::Molecule;
use ndarray::{Array2, Array3};
use thiserror::Error;

/// Errors from GTO evaluation on a real-space grid.
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum GtoEvalError {
    /// The basis set has no shells for an element present in the molecule.
    #[error("no basis shells for Z={z} in basis set")]
    MissingElement {
        /// Atomic number of the uncovered element.
        z: i32,
    },
    /// A shell's angular momentum is beyond what the evaluator implements.
    #[error("angular momentum l={l} not supported for grid evaluation (only s, p, d, f, g)")]
    UnsupportedL {
        /// The rejected angular momentum.
        l: i32,
    },
    /// Pre-flight size guard: the dense AO-on-grid buffer would exceed the memory
    /// budget. Carries the fully-formatted message from
    /// `ferric_core::memory::check_alloc`.
    #[error("{0}")]
    OutOfBudget(String),
}

impl From<GtoEvalError> for ferric_core::error::FerricError {
    fn from(e: GtoEvalError) -> Self {
        Self::General(e.to_string())
    }
}

/// Number of resident `f64` "planes" of shape `(nbf, npts)` a dense AO-grid
/// evaluation keeps alive at once.
///
/// - `chi` alone: 1 plane.
/// - `chi` + `dchi` (value + 3-component gradient): 1 + 3 = 4 planes — the
///   formula the dense SCF grid cache used (retired 2026-09 for the screened
///   batches in `ferric_dft::xc_batch`) and the gradient / f_xc paths still use.
/// - `chi` + `dchi` + `ddchi` (value + gradient + full 3×3 Hessian): 1 + 3 + 9
///   = 13 planes in principle, but `ddchi` is symmetric (∂²/∂a∂b = ∂²/∂b∂a) —
///   [`eval_basis_grad_hess_on_points`] nonetheless *materializes* the full
///   redundant 3×3 (9-plane) tensor (see its `Array4<f64>` return shape), so
///   the resident allocation really is 1 + 3 + 9 = 13 planes at peak — NOT the
///   10 a naive "value + grad + unique Hessian components" count would give.
///   We size the guard for what is actually allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AoGridKind {
    /// `chi` only.
    ValueOnly,
    /// `chi` + `dchi`.
    ValueAndGrad,
    /// `chi` + `dchi` + `ddchi` (full, non-deduplicated 3×3 Hessian).
    ValueGradHess,
    /// The ten unique third derivatives of the AOs
    /// ([`crate::ao_grid_third::eval_basis_third_on_points`]).
    Third,
}

impl AoGridKind {
    /// Number of `(nbf, npts)` `f64` planes resident at once for this kind.
    /// `const fn` so callers (e.g. `ks.rs`'s batched-fallback sizing) can fold
    /// it into a `const` at compile time.
    pub const fn planes(self) -> usize {
        match self {
            AoGridKind::ValueOnly => 1,
            AoGridKind::ValueAndGrad => 4,
            AoGridKind::ValueGradHess => 13,
            AoGridKind::Third => 10,
        }
    }
}

/// Fail fast if a dense AO-grid evaluation of `kind` for `nbf` basis functions
/// on `npts` grid points would exceed the resolved memory budget.
///
/// This is the single shared formula behind every dense AO/∇AO/∇∇AO buffer in
/// the crate: `ks.rs`'s SCF-energy grid cache (`ValueAndGrad`, doubled by the
/// caller when a VV10 NLC grid is also resident), and the DFT analytic-
/// gradient (`gradient.rs`) and f_xc Newton-kernel (`fxc.rs`) paths, which
/// this function itself now guards internally so every call site is covered
/// without having to thread a budget parameter through `ks_gradient.rs` /
/// `rohf.rs`.
///
/// The budget comes from the unified M1 resolver
/// [`ferric_core::memory::resolve_budget_bytes`] (no explicit config field
/// reaches these evaluators today, so `None` → `FERRIC_MEM_BUDGET_GB` >
/// legacy env vars > 0.8×RAM, same precedence as every other unconfigured
/// budget check in the workspace).
pub fn check_ao_grid_budget(kind: AoGridKind, nbf: usize, npts: usize) -> Result<(), GtoEvalError> {
    check_ao_grid_budget_reserved(kind, nbf, npts).map(|_| ())
}

/// [`check_ao_grid_budget`], but hands back the
/// [`Reservation`](ferric_core::memory::pool::Reservation) that admitted
/// the buffer so a caller which OWNS the buffer can hold the charge for the
/// buffer's whole LIFETIME.
///
/// This is the difference between accounting and decoration. `check_*` on its
/// own debits the pool, returns, and the guard drops at the end of the
/// statement — so the bytes are credited back while the array it approved is
/// still resident, and the next plane to ask sees a pool that looks empty.
/// That is precisely the composition failure the pool exists to fix, so the
/// long-lived owner (the resident screened cache in `ferric_dft::ks`) must store the guard
/// in the same struct field as the arrays.
///
/// Callers whose buffer really is transient (dropped before the next plane
/// allocates — the DFT analytic-gradient and f_xc paths, which allocate,
/// contract, and free within one call) can use `check_ao_grid_budget` and let
/// the guard drop: for them the charge is a genuine admission test, and
/// holding it longer would over-charge the pool.
///
/// # Why this DEBITS rather than re-reading a ceiling
///
/// Resolving `resolve_budget_bytes(None)` — the WHOLE ceiling —
/// on every call would make the grid cache's question "do I fit in 4.72 GiB?"
/// while the DF 3-index tensor asks the identical question against the
/// identical number. Both pass; the process holds the sum and is OOM-killed
/// (observed at 6.04 GiB). Against a pool the second asker sees only what the
/// first left.
///
/// With NO pool installed this is EXACTLY the unpooled behaviour: the reservation
/// is inert and the comparison falls back to the resolved ceiling, so the
/// unbudgeted path is bit-identical (pinned by
/// `ferric-scf/tests/mwe_ksdft_pool_is_inert_without_a_pool.rs`).
pub fn check_ao_grid_budget_reserved(
    kind: AoGridKind,
    nbf: usize,
    npts: usize,
) -> Result<ferric_core::memory::pool::Reservation, GtoEvalError> {
    let needed = kind
        .planes()
        .saturating_mul(nbf)
        .saturating_mul(npts)
        .saturating_mul(8);
    // Pool installed: DEBIT it, so this plane's bytes are not available
    // to the next plane that asks. Refusal carries the pool's own occupancy
    // breakdown, which names the dominant incumbent plane.
    if let Some(pool) = ferric_core::memory::pool::global() {
        return pool
            .reserve(&format!("KS grid AO cache ({kind:?})"), needed)
            .map_err(|e| {
                GtoEvalError::OutOfBudget(format!(
                    "DFT AO-grid buffer ({kind:?}) needs {needed_gb:.2} GB (nbf={nbf}, \
                     npts={npts}) and the shared memory pool cannot cover it — use a smaller \
                     grid, a smaller basis, or raise [memory] budget_gb / \
                     FERRIC_MEM_BUDGET_GB\n{e}",
                    needed_gb = needed as f64 / 1e9,
                ))
            });
    }
    // No pool: the historical ceiling comparison, unchanged. This is the
    // trivial limit.
    let budget = ferric_core::memory::resolve_budget_bytes(None);
    if needed > budget {
        return Err(GtoEvalError::OutOfBudget(format!(
            "DFT AO-grid buffer ({kind:?}) needs {needed_gb:.2} GB (nbf={nbf}, npts={npts}) \
             but the budget is {budget_gb:.2} GB — raise [memory] budget_gb / \
             FERRIC_MEM_BUDGET_GB, use a smaller grid, or a smaller basis",
            needed_gb = needed as f64 / 1e9,
            budget_gb = budget as f64 / 1e9,
        )));
    }
    Ok(ferric_core::memory::pool::Reservation::inert(
        "KS grid AO cache",
    ))
}

/// One contracted GTO shell located in space (centered on its parent atom).
#[derive(Debug, Clone)]
pub struct LocatedShell<'a> {
    /// Angular momentum.
    pub l: i32,
    /// `true` for spherical-harmonic functions, `false` for Cartesian.
    pub pure: bool,
    /// Primitive exponents, borrowed from the [`BasisSet`].
    pub exponents: &'a [f64],
    /// Contraction coefficients as stored in the [`BasisSet`], one per
    /// exponent; the evaluator applies primitive normalization itself.
    pub coefficients: &'a [f64],
    /// Centre (the parent atom's position), Bohr.
    pub center: [f64; 3],
}

/// Highest angular momentum the grid evaluators implement (g, pure and
/// Cartesian).
pub const MAX_GRID_L: i32 = 4;

/// Functions in the largest shell the grid evaluators fill (Cartesian g,
/// `(l+1)(l+2)/2` at [`MAX_GRID_L`]): the size of every per-shell scratch
/// buffer in this module.
pub const MAX_SHELL_FUNCTIONS: usize = ((MAX_GRID_L + 1) * (MAX_GRID_L + 2) / 2) as usize;

/// The first `nfunc` slots of a per-shell scratch buffer, or
/// [`GtoEvalError::UnsupportedL`] when the shell does not fit (l above
/// [`MAX_GRID_L`]). Never a slice-index panic.
#[inline]
fn shell_slot(
    buf: &mut [f64; MAX_SHELL_FUNCTIONS],
    l: i32,
    nfunc: usize,
) -> Result<&mut [f64], GtoEvalError> {
    buf.get_mut(..nfunc).ok_or(GtoEvalError::UnsupportedL { l })
}

/// Build the flat list of basis functions in the same order as `PreparedBasis`
/// (atom-major, shell-within-atom in basis-set order, function-within-shell).
///
/// Errors with [`GtoEvalError::UnsupportedL`] on a shell above
/// [`MAX_GRID_L`]: every grid evaluator fed from this list would reject it
/// anyway, and rejecting it here keeps callers that size per-shell buffers at
/// [`MAX_SHELL_FUNCTIONS`] (ferric-dft, ferric-pbc) from overrunning them on a
/// Cartesian h shell (21 functions).
pub fn collect_shells<'a>(
    mol: &Molecule,
    bs: &'a BasisSet,
) -> Result<Vec<LocatedShell<'a>>, GtoEvalError> {
    let mut out = Vec::new();
    for atom in &mol.atoms {
        let shells = bs
            .for_element(atom.z)
            .ok_or(GtoEvalError::MissingElement { z: atom.z })?;
        for sh in shells {
            if !(0..=MAX_GRID_L).contains(&sh.l) {
                return Err(GtoEvalError::UnsupportedL { l: sh.l });
            }
            out.push(LocatedShell {
                l: sh.l,
                pure: sh.pure,
                exponents: &sh.exponents,
                coefficients: &sh.coefficients,
                center: [atom.x, atom.y, atom.zpos],
            });
        }
    }
    Ok(out)
}

/// Number of basis functions in `mol` × `bs` (matches `PreparedBasis::nbasis`).
pub fn nbasis(mol: &Molecule, bs: &BasisSet) -> Result<usize, GtoEvalError> {
    let shells = collect_shells(mol, bs)?;
    Ok(shells.iter().map(|s| num_functions(s.l, s.pure)).sum())
}

/// Evaluate a contracted radial part: Σ_p c_p · N(α_p, l) · exp(-α_p r²).
///
/// The basis-set JSON files store contraction coefficients `c_p` that
/// multiply un-normalized primitives `exp(-α r²) · r^l · Y_lm`. To
/// evaluate the actual normalized AO we need to multiply each primitive
/// by its individual normalization constant
///
/// ```text
///   N(α, l) = (2α/π)^(3/4) · (4α)^(l/2) · 1/√((2l-1)!!)
/// ```
///
/// For l = 0 this is the familiar `(2α/π)^{3/4}`. Without this factor,
/// AO evaluations are wrong by ~100-400× for tight 1s primitives on
/// heavy atoms, which silently breaks any grid integration that
/// relies on `eval_basis_on_*` (cube density visualization happened to
/// look "fine" because the relative shape is qualitatively correct
/// even with the wrong absolute scale).
#[inline]
fn radial(shell: &LocatedShell, r2: f64) -> f64 {
    radial_at::<0>(shell, r2)[0]
}

/// `N(α, l)` of [`radial`]: `(2α/π)^(3/4) · (4α)^(l/2) / √((2l-1)!!)`.
#[inline]
fn prim_norm(a: f64, l: i32) -> f64 {
    let pi = std::f64::consts::PI;
    // (2l-1)!! for l = 0..4
    let dbl_fact: f64 = match l {
        0 | 1 => 1.0,
        2 => 3.0,
        3 => 15.0,
        4 => 105.0,
        _ => 1.0,
    };
    (2.0 * a / pi).powf(0.75) * (4.0 * a).powi(l).sqrt() / dbl_fact.sqrt()
}

/// One primitive's share of the contracted radial part and its first two
/// derivatives in `r²`: with `e = exp(-α r²)`,
///
/// ```text
///   rad      += c0 · e      c0 =  c·N
///   drad     += c1 · e      c1 = −c·N·α
///   d2rad    += c2 · e      c2 =  c·N·α²
/// ```
///
/// This is the ONE place a primitive's coefficient is formed. The per-point
/// evaluators ([`eval_shell`], [`eval_shell_and_grad`], [`eval_shell_grad_hess`])
/// build it on the fly; [`AoEvalPlan`] builds it once per shell. The products
/// are associated exactly as the original per-point loop wrote them
/// (`c * n * e`, `-c * n * a * e`, `c * n * a * a * e`), so both routes give
/// the same bits.
#[derive(Debug, Clone, Copy)]
struct PrimTerm {
    /// Index of the primitive in its exponent list.
    prim: u32,
    c0: f64,
    c1: f64,
    c2: f64,
}

impl PrimTerm {
    #[inline]
    fn new(prim: usize, a: f64, c: f64, l: i32) -> Self {
        let cn = c * prim_norm(a, l);
        Self {
            prim: prim as u32,
            c0: cn,
            c1: -cn * a,
            c2: cn * a * a,
        }
    }
}

/// `[rad, drad, d2rad]` of `shell` at `r²`, the derivatives up to `ORDER`
/// (higher entries are left at zero).
#[inline]
fn radial_at<const ORDER: usize>(shell: &LocatedShell, r2: f64) -> [f64; 3] {
    let mut out = [0.0_f64; 3];
    for (p, (&a, &c)) in shell
        .exponents
        .iter()
        .zip(shell.coefficients.iter())
        .enumerate()
    {
        let t = PrimTerm::new(p, a, c, shell.l);
        let e = (-a * r2).exp();
        out[0] += t.c0 * e;
        if ORDER >= 1 {
            out[1] += t.c1 * e;
        }
        if ORDER >= 2 {
            out[2] += t.c2 * e;
        }
    }
    out
}

/// Cartesian → pure (solid-harmonic) transforms for d shells.
///
/// Convention matches libint2's pure shell ordering (m = -l, -l+1, ..., l-1, l):
/// d: [d_{-2}, d_{-1}, d_0, d_1, d_2] = [dxy, dyz, dz2, dxz, dx2-y2] (un-normalized
/// proportionality; the contraction coefficients absorb the radial normalization).
///
/// For Cartesian d: order is xx, xy, xz, yy, yz, zz (libint2 convention).
///
/// Supports s, p, d, f, and g (pure + Cartesian); l ≥ 5 returns `UnsupportedL`.
pub fn eval_shell(
    shell: &LocatedShell,
    dx: f64,
    dy: f64,
    dz: f64,
    out: &mut [f64],
) -> Result<(), GtoEvalError> {
    let r2 = dx * dx + dy * dy + dz * dz;
    shell_values(shell.l, shell.pure, radial(shell, r2), dx, dy, dz, out)
}

/// The angular half of [`eval_shell`]: the shell's functions from its
/// contracted radial value `rad` at the offset `(dx, dy, dz)`.
#[inline]
fn shell_values(
    l: i32,
    pure: bool,
    rad: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    out: &mut [f64],
) -> Result<(), GtoEvalError> {
    match (l, pure) {
        (0, _) => {
            out[0] = rad;
        }
        (1, _) => {
            // p shells: Cartesian order [px, py, pz].
            //
            // The `_` arm is safe ONLY because ferric never constructs a pure
            // l=1 shell: basis.rs's loader forces `shell_pure = pure && l >= 2`,
            // so every l<2 shell is Cartesian regardless of what the basis-set
            // JSON says (def2-svp DOES declare gto_spherical p shells on I).
            // Pinned by basis::tests::l_below_2_is_never_pure.
            //
            // Do NOT relax that gate without fixing this arm: libint2 orders
            // PURE p as (y, z, x) — the m = -1, 0, +1 solid-harmonic order —
            // not (x, y, z). libint2 does NOT use Cartesian order for pure p.
            out[0] = rad * dx;
            out[1] = rad * dy;
            out[2] = rad * dz;
        }
        (2, true) => {
            // Pure d: 5 real solid harmonics (libint2 m = -2 .. +2 order).
            //   S(2,-2) = √3 xy
            //   S(2,-1) = √3 yz
            //   S(2, 0) = (2z² - x² - y²) / 2
            //   S(2,+1) = √3 xz
            //   S(2,+2) = √3 (x² - y²) / 2
            let sqrt3 = 3.0_f64.sqrt();
            out[0] = rad * sqrt3 * dx * dy;
            out[1] = rad * sqrt3 * dy * dz;
            out[2] = rad * (2.0 * dz * dz - dx * dx - dy * dy) * 0.5;
            out[3] = rad * sqrt3 * dx * dz;
            out[4] = rad * sqrt3 * (dx * dx - dy * dy) * 0.5;
        }
        (2, false) => {
            // Cartesian d: 6 functions in libint2 order xx, xy, xz, yy, yz, zz
            out[0] = rad * dx * dx;
            out[1] = rad * dx * dy;
            out[2] = rad * dx * dz;
            out[3] = rad * dy * dy;
            out[4] = rad * dy * dz;
            out[5] = rad * dz * dz;
        }
        (3, true) => {
            // Pure f: 7 real solid harmonics, m = -3 .. +3 (libint2 order).
            // Normalizations from Helgaker/Jørgensen/Olsen Table 6.3 (real Y_lm).
            let sqrt15 = 15.0_f64.sqrt();
            let sqrt10_4 = 10.0_f64.sqrt() * 0.25; // √10 / 4
            let sqrt6_4 = 6.0_f64.sqrt() * 0.25;
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            // m = -3: √(5/8) · y(3x² − y²)  (proportional)
            out[0] = rad * sqrt10_4 * dy * (3.0 * x2 - y2);
            // m = -2: √15 · xyz
            out[1] = rad * sqrt15 * dx * dy * dz;
            // m = -1: √(3/8) · y(5z² − r²) = √(3/8) · y(4z² − x² − y²)
            out[2] = rad * sqrt6_4 * dy * (4.0 * z2 - x2 - y2);
            // m =  0: ½ · z(2z² − 3x² − 3y²) = ½ · z(5z² − 3r²)
            out[3] = rad * 0.5 * dz * (2.0 * z2 - 3.0 * x2 - 3.0 * y2);
            // m = +1: √(3/8) · x(5z² − r²)
            out[4] = rad * sqrt6_4 * dx * (4.0 * z2 - x2 - y2);
            // m = +2: ½ · √15 · z(x² − y²)
            out[5] = rad * 0.5 * sqrt15 * dz * (x2 - y2);
            // m = +3: √(5/8) · x(x² − 3y²)
            out[6] = rad * sqrt10_4 * dx * (x2 - 3.0 * y2);
        }
        (3, false) => {
            // Cartesian f: 10 functions in libint2 order
            //   xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            out[0] = rad * x2 * dx;
            out[1] = rad * x2 * dy;
            out[2] = rad * x2 * dz;
            out[3] = rad * dx * y2;
            out[4] = rad * dx * dy * dz;
            out[5] = rad * dx * z2;
            out[6] = rad * y2 * dy;
            out[7] = rad * y2 * dz;
            out[8] = rad * dy * z2;
            out[9] = rad * z2 * dz;
        }
        (4, true) => {
            // Pure g: 9 real solid harmonics, m = -4 .. +4 (libint2 STANDARD
            // order). Angular normalizations are the raw libint2
            // solidharmonics::coeff() applied to the bare monomials (the same
            // convention the d/f arms use); `radial` supplies the uniform l=4
            // shell normalization. Verified against the analytic overlap matrix.
            let s35 = 35.0_f64.sqrt();
            let s70 = 70.0_f64.sqrt();
            let s5 = 5.0_f64.sqrt();
            let s10 = 10.0_f64.sqrt();
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            let r2v = x2 + y2 + z2;
            // m = -4: (√35/2) · xy(x² − y²)
            out[0] = rad * 0.5 * s35 * dx * dy * (x2 - y2);
            // m = -3: (√70/4) · yz(3x² − y²)
            out[1] = rad * 0.25 * s70 * dy * dz * (3.0 * x2 - y2);
            // m = -2: (√5/2) · xy(7z² − r²)
            out[2] = rad * 0.5 * s5 * dx * dy * (7.0 * z2 - r2v);
            // m = -1: (√10/4) · yz(7z² − 3r²)
            out[3] = rad * 0.25 * s10 * dy * dz * (7.0 * z2 - 3.0 * r2v);
            // m =  0: (1/8) · (35z⁴ − 30z²r² + 3r⁴)
            out[4] = rad * 0.125 * (35.0 * z2 * z2 - 30.0 * z2 * r2v + 3.0 * r2v * r2v);
            // m = +1: (√10/4) · xz(7z² − 3r²)
            out[5] = rad * 0.25 * s10 * dx * dz * (7.0 * z2 - 3.0 * r2v);
            // m = +2: (√5/4) · (x² − y²)(7z² − r²)
            out[6] = rad * 0.25 * s5 * (x2 - y2) * (7.0 * z2 - r2v);
            // m = +3: (√70/4) · xz(x² − 3y²)
            out[7] = rad * 0.25 * s70 * dx * dz * (x2 - 3.0 * y2);
            // m = +4: (√35/8) · (x⁴ − 6x²y² + y⁴)
            out[8] = rad * 0.125 * s35 * (x2 * x2 - 6.0 * x2 * y2 + y2 * y2);
        }
        (4, false) => {
            // Cartesian g: 15 functions in libint2 STANDARD order
            //   xxxx, xxxy, xxxz, xxyy, xxyz, xxzz, xyyy, xyyz, xyzz, xzzz,
            //   yyyy, yyyz, yyzz, yzzz, zzzz
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            out[0] = rad * x2 * x2;
            out[1] = rad * x2 * dx * dy;
            out[2] = rad * x2 * dx * dz;
            out[3] = rad * x2 * y2;
            out[4] = rad * x2 * dy * dz;
            out[5] = rad * x2 * z2;
            out[6] = rad * dx * y2 * dy;
            out[7] = rad * dx * y2 * dz;
            out[8] = rad * dx * dy * z2;
            out[9] = rad * dx * z2 * dz;
            out[10] = rad * y2 * y2;
            out[11] = rad * y2 * dy * dz;
            out[12] = rad * y2 * z2;
            out[13] = rad * dy * z2 * dz;
            out[14] = rad * z2 * z2;
        }
        (l, _) => return Err(GtoEvalError::UnsupportedL { l }),
    }
    Ok(())
}

/// Evaluate all basis functions on an arbitrary list of points (not necessarily
/// a regular grid).
///
/// Returns `Array2` of shape `(nbasis, npts)`. Used by Becke-Lebedev atomic
/// integration where the points are atom-centered radial × angular nodes.
pub fn eval_basis_on_points(
    mol: &Molecule,
    bs: &BasisSet,
    points: &[[f64; 3]],
) -> Result<Array2<f64>, GtoEvalError> {
    let plan = AoEvalPlan::from_molecule(mol, bs)?;
    let mut chi = Array2::<f64>::zeros((plan.nbasis(), points.len()));
    plan.eval_dense_values(points, &mut chi)?;
    Ok(chi)
}

/// Helper returning both the contracted radial value and its derivative w.r.t. r².
///
/// rad(r²)        = Σ_p c_p · N(α_p, l) · exp(-α_p r²)
/// d_rad/d(r²)    = -Σ_p c_p · N(α_p, l) · α_p · exp(-α_p r²)
///
/// Then ∂(rad)/∂x = 2x · d_rad/d(r²).
#[inline]
fn radial_and_d(shell: &LocatedShell, r2: f64) -> (f64, f64) {
    let [rad, drad, _] = radial_at::<1>(shell, r2);
    (rad, drad)
}

/// Like `radial_and_d` but also returns d²rad/d(r²)² = Σ c·N·α²·exp(-α r²).
#[inline]
fn radial_and_d_d2(shell: &LocatedShell, r2: f64) -> (f64, f64, f64) {
    let [rad, drad, d2rad] = radial_at::<2>(shell, r2);
    (rad, drad, d2rad)
}

/// Per-shell evaluation of χ and ∇χ at a relative offset (dx, dy, dz) from the
/// shell center.
///
/// Convention (must match `eval_shell` exactly):
///   * s shell: `out[0] = rad`
///   * p shell: `[px, py, pz] · rad` (Cartesian order)
///   * pure-d:  5 solid harmonics, m = -2..+2 order
///   * cart-d:  6 functions in libint2 xx, xy, xz, yy, yz, zz order
///   * pure-f:  7 solid harmonics, m = -3..+3 order
///   * cart-f:  10 functions in libint2 xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz order
///   * pure-g:  9 solid harmonics, m = -4..+4 order
///   * cart-g:  15 functions in libint2 xxxx, xxxy, xxxz, xxyy, xxyz, xxzz, xyyy, xyyz, xyzz, xzzz, yyyy, yyyz, yyzz, yzzz, zzzz order
///   * l ≥ 5:   not supported (UnsupportedL)
///
/// Public so `ferric_dft::xc_batch` can evaluate only the *screened* shells of
/// one spatial grid batch, serially inside a rayon worker, with values that
/// are bit-identical to the dense [`eval_basis_and_grad_on_points_unchecked`]
/// (same function, same `p - center` offsets). `out` must have at least
/// `num_functions(l, pure)` entries; callers zero `out`/`out_grad` first, as
/// the dense evaluator does.
pub fn eval_shell_and_grad(
    sh: &LocatedShell,
    dx: f64,
    dy: f64,
    dz: f64,
    out: &mut [f64],
    out_grad: &mut [[f64; 15]; 3],
) -> Result<(), GtoEvalError> {
    let r2 = dx * dx + dy * dy + dz * dz;
    let (rad, drad_dr2) = radial_and_d(sh, r2);
    shell_values_and_grad(sh.l, sh.pure, [rad, drad_dr2], [dx, dy, dz], out, out_grad)
}

/// The angular half of [`eval_shell_and_grad`], from the contracted radial
/// value `rad` and its `r²`-derivative `drad_dr2`, at the offset
/// `(dx, dy, dz)` from the shell centre (the argument layout of
/// [`shell_values_grad_hess`]).
#[inline]
fn shell_values_and_grad(
    l: i32,
    pure: bool,
    [rad, drad_dr2]: [f64; 2],
    [dx, dy, dz]: [f64; 3],
    out: &mut [f64],
    out_grad: &mut [[f64; 15]; 3],
) -> Result<(), GtoEvalError> {
    let two_dr = 2.0 * drad_dr2;

    match (l, pure) {
        (0, _) => {
            // A = 1 → ∂A = 0; χ = rad, ∇χ = 2·drad·(dx, dy, dz)
            out[0] = rad;
            out_grad[0][0] = two_dr * dx;
            out_grad[1][0] = two_dr * dy;
            out_grad[2][0] = two_dr * dz;
        }
        (1, _) => {
            // A_i = (dx, dy, dz); χ_i = rad · A_i.
            // ∂(rad · A_i)/∂a = 2·drad·a·A_i + rad·∂A_i/∂a = 2·drad·a·A_i + rad·δ_{ai}
            out[0] = rad * dx;
            out[1] = rad * dy;
            out[2] = rad * dz;
            // i = 0 (px):
            out_grad[0][0] = two_dr * dx * dx + rad;
            out_grad[1][0] = two_dr * dy * dx;
            out_grad[2][0] = two_dr * dz * dx;
            // i = 1 (py):
            out_grad[0][1] = two_dr * dx * dy;
            out_grad[1][1] = two_dr * dy * dy + rad;
            out_grad[2][1] = two_dr * dz * dy;
            // i = 2 (pz):
            out_grad[0][2] = two_dr * dx * dz;
            out_grad[1][2] = two_dr * dy * dz;
            out_grad[2][2] = two_dr * dz * dz + rad;
        }
        (2, true) => {
            // Pure d (libint2 m = -2 .. +2):
            //   m=-2: A = √3 xy        ∂x=√3 y,  ∂y=√3 x,  ∂z=0
            //   m=-1: A = √3 yz        ∂x=0,     ∂y=√3 z,  ∂z=√3 y
            //   m= 0: A = (2z²−x²−y²)/2 ∂x=−x,   ∂y=−y,    ∂z=2z
            //   m=+1: A = √3 xz        ∂x=√3 z,  ∂y=0,     ∂z=√3 x
            //   m=+2: A = √3 (x²−y²)/2 ∂x=√3 x,  ∂y=−√3 y, ∂z=0
            let s3 = 3.0_f64.sqrt();
            let a_m = [
                s3 * dx * dy,
                s3 * dy * dz,
                (2.0 * dz * dz - dx * dx - dy * dy) * 0.5,
                s3 * dx * dz,
                s3 * (dx * dx - dy * dy) * 0.5,
            ];
            let amx = [s3 * dy, 0.0, -dx, s3 * dz, s3 * dx];
            let amy = [s3 * dx, s3 * dz, -dy, 0.0, -s3 * dy];
            let amz = [0.0, s3 * dy, 2.0 * dz, s3 * dx, 0.0];
            for m in 0..5 {
                out[m] = rad * a_m[m];
                out_grad[0][m] = two_dr * dx * a_m[m] + rad * amx[m];
                out_grad[1][m] = two_dr * dy * a_m[m] + rad * amy[m];
                out_grad[2][m] = two_dr * dz * a_m[m] + rad * amz[m];
            }
        }
        (2, false) => {
            // Cartesian d (libint2 order: xx, xy, xz, yy, yz, zz):
            let a_m = [dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz];
            let amx = [2.0 * dx, dy, dz, 0.0, 0.0, 0.0];
            let amy = [0.0, dx, 0.0, 2.0 * dy, dz, 0.0];
            let amz = [0.0, 0.0, dx, 0.0, dy, 2.0 * dz];
            for m in 0..6 {
                out[m] = rad * a_m[m];
                out_grad[0][m] = two_dr * dx * a_m[m] + rad * amx[m];
                out_grad[1][m] = two_dr * dy * a_m[m] + rad * amy[m];
                out_grad[2][m] = two_dr * dz * a_m[m] + rad * amz[m];
            }
        }
        (3, true) => {
            // Pure f (libint2 m = -3 .. +3), normalizations matching `eval_shell`.
            let s15 = 15.0_f64.sqrt();
            let c10 = 10.0_f64.sqrt() * 0.25; // √10 / 4
            let c6 = 6.0_f64.sqrt() * 0.25; // √6  / 4
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            // A_m
            let a_m = [
                c10 * dy * (3.0 * x2 - y2),                  // m = -3
                s15 * dx * dy * dz,                          // m = -2
                c6 * dy * (4.0 * z2 - x2 - y2),              // m = -1
                0.5 * dz * (2.0 * z2 - 3.0 * x2 - 3.0 * y2), // m =  0
                c6 * dx * (4.0 * z2 - x2 - y2),              // m = +1
                0.5 * s15 * dz * (x2 - y2),                  // m = +2
                c10 * dx * (x2 - 3.0 * y2),                  // m = +3
            ];
            // ∂A_m/∂x
            let amx = [
                c10 * 6.0 * dx * dy,
                s15 * dy * dz,
                c6 * (-2.0) * dx * dy,
                -3.0 * dx * dz,
                c6 * (4.0 * z2 - 3.0 * x2 - y2),
                s15 * dx * dz,
                c10 * (3.0 * x2 - 3.0 * y2),
            ];
            // ∂A_m/∂y
            let amy = [
                c10 * (3.0 * x2 - 3.0 * y2),
                s15 * dx * dz,
                c6 * (4.0 * z2 - x2 - 3.0 * y2),
                -3.0 * dy * dz,
                c6 * (-2.0) * dx * dy,
                -s15 * dy * dz,
                c10 * (-6.0) * dx * dy,
            ];
            // ∂A_m/∂z
            let amz = [
                0.0,
                s15 * dx * dy,
                c6 * 8.0 * dy * dz,
                0.5 * (6.0 * z2 - 3.0 * x2 - 3.0 * y2),
                c6 * 8.0 * dx * dz,
                0.5 * s15 * (x2 - y2),
                0.0,
            ];
            for m in 0..7 {
                out[m] = rad * a_m[m];
                out_grad[0][m] = two_dr * dx * a_m[m] + rad * amx[m];
                out_grad[1][m] = two_dr * dy * a_m[m] + rad * amy[m];
                out_grad[2][m] = two_dr * dz * a_m[m] + rad * amz[m];
            }
        }
        (3, false) => {
            // Cartesian f (libint2 order: xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz).
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            let a_m = [
                x2 * dx,
                x2 * dy,
                x2 * dz,
                dx * y2,
                dx * dy * dz,
                dx * z2,
                y2 * dy,
                y2 * dz,
                dy * z2,
                z2 * dz,
            ];
            let amx = [
                3.0 * x2,
                2.0 * dx * dy,
                2.0 * dx * dz,
                y2,
                dy * dz,
                z2,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let amy = [
                0.0,
                x2,
                0.0,
                2.0 * dx * dy,
                dx * dz,
                0.0,
                3.0 * y2,
                2.0 * dy * dz,
                z2,
                0.0,
            ];
            let amz = [
                0.0,
                0.0,
                x2,
                0.0,
                dx * dy,
                2.0 * dx * dz,
                0.0,
                y2,
                2.0 * dy * dz,
                3.0 * z2,
            ];
            for m in 0..10 {
                out[m] = rad * a_m[m];
                out_grad[0][m] = two_dr * dx * a_m[m] + rad * amx[m];
                out_grad[1][m] = two_dr * dy * a_m[m] + rad * amy[m];
                out_grad[2][m] = two_dr * dz * a_m[m] + rad * amz[m];
            }
        }
        (4, true) => {
            // Pure g (libint2 m = -4 .. +4), normalizations matching `eval_shell`.
            // Angular polynomials and their derivatives are generated from the
            // real solid harmonics via sympy (see docs) so no term is
            // hand-transcribed; validated against grid overlap + FD.
            let s35 = 35.0_f64.sqrt();
            let s70 = 70.0_f64.sqrt();
            let s5 = 5.0_f64.sqrt();
            let s10 = 10.0_f64.sqrt();
            let a_m = [
                0.5 * s35 * (1.0 * dx * dx * dx * dy - 1.0 * dx * dy * dy * dy), // m=-4
                0.25 * s70 * (-1.0 * dy * dy * dy * dz + 3.0 * dx * dx * dy * dz), // m=-3
                0.5 * s5
                    * (-1.0 * dx * dy * dy * dy - 1.0 * dx * dx * dx * dy
                        + 6.0 * dx * dy * dz * dz), // m=-2
                0.25 * s10
                    * (-3.0 * dy * dy * dy * dz + 4.0 * dy * dz * dz * dz
                        - 3.0 * dx * dx * dy * dz), // m=-1
                0.125
                    * (3.0 * dx * dx * dx * dx + 3.0 * dy * dy * dy * dy + 8.0 * dz * dz * dz * dz
                        - 24.0 * dx * dx * dz * dz
                        - 24.0 * dy * dy * dz * dz
                        + 6.0 * dx * dx * dy * dy), // m= 0
                0.25 * s10
                    * (-3.0 * dx * dx * dx * dz + 4.0 * dx * dz * dz * dz
                        - 3.0 * dx * dy * dy * dz), // m=+1
                0.25 * s5
                    * (1.0 * dy * dy * dy * dy - 1.0 * dx * dx * dx * dx - 6.0 * dy * dy * dz * dz
                        + 6.0 * dx * dx * dz * dz), // m=+2
                0.25 * s70 * (1.0 * dx * dx * dx * dz - 3.0 * dx * dy * dy * dz), // m=+3
                0.125
                    * s35
                    * (1.0 * dx * dx * dx * dx + 1.0 * dy * dy * dy * dy - 6.0 * dx * dx * dy * dy), // m=+4
            ];
            let amx = [
                0.5 * s35 * (-1.0 * dy * dy * dy + 3.0 * dx * dx * dy), // m=-4
                0.25 * s70 * (6.0 * dx * dy * dz),                      // m=-3
                0.5 * s5 * (-1.0 * dy * dy * dy - 3.0 * dx * dx * dy + 6.0 * dy * dz * dz), // m=-2
                0.25 * s10 * (-6.0 * dx * dy * dz),                     // m=-1
                0.125 * (12.0 * dx * dx * dx - 48.0 * dx * dz * dz + 12.0 * dx * dy * dy), // m= 0
                0.25 * s10 * (4.0 * dz * dz * dz - 9.0 * dx * dx * dz - 3.0 * dy * dy * dz), // m=+1
                0.25 * s5 * (-4.0 * dx * dx * dx + 12.0 * dx * dz * dz), // m=+2
                0.25 * s70 * (-3.0 * dy * dy * dz + 3.0 * dx * dx * dz), // m=+3
                0.125 * s35 * (4.0 * dx * dx * dx - 12.0 * dx * dy * dy), // m=+4
            ];
            let amy = [
                0.5 * s35 * (1.0 * dx * dx * dx - 3.0 * dx * dy * dy), // m=-4
                0.25 * s70 * (-3.0 * dy * dy * dz + 3.0 * dx * dx * dz), // m=-3
                0.5 * s5 * (-1.0 * dx * dx * dx - 3.0 * dx * dy * dy + 6.0 * dx * dz * dz), // m=-2
                0.25 * s10 * (4.0 * dz * dz * dz - 9.0 * dy * dy * dz - 3.0 * dx * dx * dz), // m=-1
                0.125 * (12.0 * dy * dy * dy - 48.0 * dy * dz * dz + 12.0 * dx * dx * dy), // m= 0
                0.25 * s10 * (-6.0 * dx * dy * dz),                    // m=+1
                0.25 * s5 * (4.0 * dy * dy * dy - 12.0 * dy * dz * dz), // m=+2
                0.25 * s70 * (-6.0 * dx * dy * dz),                    // m=+3
                0.125 * s35 * (4.0 * dy * dy * dy - 12.0 * dx * dx * dy), // m=+4
            ];
            let amz = [
                0.0,                                                                           // m=-4
                0.25 * s70 * (-1.0 * dy * dy * dy + 3.0 * dx * dx * dy), // m=-3
                0.5 * s5 * (12.0 * dx * dy * dz),                        // m=-2
                0.25 * s10 * (-3.0 * dy * dy * dy - 3.0 * dx * dx * dy + 12.0 * dy * dz * dz), // m=-1
                0.125 * (32.0 * dz * dz * dz - 48.0 * dx * dx * dz - 48.0 * dy * dy * dz), // m= 0
                0.25 * s10 * (-3.0 * dx * dx * dx - 3.0 * dx * dy * dy + 12.0 * dx * dz * dz), // m=+1
                0.25 * s5 * (-12.0 * dy * dy * dz + 12.0 * dx * dx * dz), // m=+2
                0.25 * s70 * (1.0 * dx * dx * dx - 3.0 * dx * dy * dy),   // m=+3
                0.0,                                                      // m=+4
            ];
            for m in 0..9 {
                out[m] = rad * a_m[m];
                out_grad[0][m] = two_dr * dx * a_m[m] + rad * amx[m];
                out_grad[1][m] = two_dr * dy * a_m[m] + rad * amy[m];
                out_grad[2][m] = two_dr * dz * a_m[m] + rad * amz[m];
            }
        }
        (4, false) => {
            // Cartesian g (libint2 STANDARD order):
            //   xxxx, xxxy, xxxz, xxyy, xxyz, xxzz, xyyy, xyyz, xyzz, xzzz,
            //   yyyy, yyyz, yyzz, yzzz, zzzz
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            let x3 = x2 * dx;
            let y3 = y2 * dy;
            let z3 = z2 * dz;
            let a_m = [
                x2 * x2,
                x3 * dy,
                x3 * dz,
                x2 * y2,
                x2 * dy * dz,
                x2 * z2,
                dx * y3,
                dx * y2 * dz,
                dx * dy * z2,
                dx * z3,
                y2 * y2,
                y3 * dz,
                y2 * z2,
                dy * z3,
                z2 * z2,
            ];
            let amx = [
                4.0 * x3,
                3.0 * x2 * dy,
                3.0 * x2 * dz,
                2.0 * dx * y2,
                2.0 * dx * dy * dz,
                2.0 * dx * z2,
                y3,
                y2 * dz,
                dy * z2,
                z3,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let amy = [
                0.0,
                x3,
                0.0,
                2.0 * x2 * dy,
                x2 * dz,
                0.0,
                3.0 * dx * y2,
                2.0 * dx * dy * dz,
                dx * z2,
                0.0,
                4.0 * y3,
                3.0 * y2 * dz,
                2.0 * dy * z2,
                z3,
                0.0,
            ];
            let amz = [
                0.0,
                0.0,
                x3,
                0.0,
                x2 * dy,
                2.0 * x2 * dz,
                0.0,
                dx * y2,
                2.0 * dx * dy * dz,
                3.0 * dx * z2,
                0.0,
                y3,
                2.0 * y2 * dz,
                3.0 * dy * z2,
                4.0 * z3,
            ];
            for m in 0..15 {
                out[m] = rad * a_m[m];
                out_grad[0][m] = two_dr * dx * a_m[m] + rad * amx[m];
                out_grad[1][m] = two_dr * dy * a_m[m] + rad * amy[m];
                out_grad[2][m] = two_dr * dz * a_m[m] + rad * amz[m];
            }
        }
        (l, _) => return Err(GtoEvalError::UnsupportedL { l }),
    }
    Ok(())
}

/// Evaluate χ_μ(r_g) AND ∇χ_μ(r_g) at a set of points.
///
/// Returns `(chi, dchi)` where:
///   `chi`  has shape `(nbasis, npts)`
///   `dchi` has shape `(3, nbasis, npts)` with axis order [x, y, z]
///
/// Each AO has the form χ = rad(r²) · A(x, y, z) where A is the angular
/// polynomial. Its gradient is:
///   ∂χ/∂a = 2 · (a − A_a) · drad_dr2 · A + rad · ∂A/∂a
/// where `a` ranges over {x, y, z} and A_a is the shell center coordinate.
pub fn eval_basis_and_grad_on_points(
    mol: &Molecule,
    bs: &BasisSet,
    points: &[[f64; 3]],
) -> Result<(Array2<f64>, Array3<f64>), GtoEvalError> {
    let shells = collect_shells(mol, bs)?;
    let nbf: usize = shells.iter().map(|s| num_functions(s.l, s.pure)).sum();
    let npts = points.len();
    check_ao_grid_budget(AoGridKind::ValueAndGrad, nbf, npts)?;
    eval_basis_and_grad_on_points_unchecked(&shells, nbf, points)
}

/// Same evaluation as [`eval_basis_and_grad_on_points`], but WITHOUT its own
/// `check_ao_grid_budget` re-resolution — the caller has already sized this
/// exact call against a memory budget it resolved itself and must guarantee
/// stays valid. Still returns `Result`: shell evaluation can still fail for a
/// genuine reason (`UnsupportedL`), unrelated to the memory budget — only the
/// budget re-check is skipped, not error propagation in general.
///
/// Written for `ferric_dft::ks`'s former batched V_xc fallback (retired
/// 2026-09: `KsXc`/`KsXcUks` now use `ferric_dft::xc_batch`, which evaluates
/// per-batch screened shells through [`AoEvalPlan`]), whose
/// caller resolved the budget ONCE in `new()` and sized each batch against
/// it; it remains the unchecked entry point for callers that did the same,
/// and the independent dense evaluator the `xc_batch` tests compare against.
/// `check_ao_grid_budget` resolves
/// [`ferric_core::memory::resolve_budget_bytes`] itself — a *live* 0.8×
/// MemAvailable reading in the auto-detect case — so calling it again from
/// inside the per-batch loop re-reads a budget that has been shrinking as the
/// SCF allocates, and can spuriously reject a batch the caller already sized
/// correctly (this was the mid-run `.expect(...)` panic site before this
/// function existed: `check_ao_grid_budget` firing on a drifted reading
/// protects nothing once the caller has already accounted for the real
/// budget with better information). Callers that have not sized the call
/// themselves should use the checked [`eval_basis_and_grad_on_points`].
pub fn eval_basis_and_grad_on_points_unchecked(
    shells: &[LocatedShell],
    nbf: usize,
    points: &[[f64; 3]],
) -> Result<(Array2<f64>, Array3<f64>), GtoEvalError> {
    let plan = AoEvalPlan::new(shells);
    debug_assert_eq!(plan.nbasis(), nbf);
    let npts = points.len();
    // Allocated ONCE; every tile of points scatters into its own columns.
    let mut chi = Array2::<f64>::zeros((nbf, npts));
    let mut dchi = Array3::<f64>::zeros((3, nbf, npts));
    let plane = nbf * npts;
    let chi_addr = chi.as_mut_ptr() as usize;
    let dchi_addr = dchi.as_mut_ptr() as usize;
    plan.for_each_tile(points, |all, g0, tile| {
        plan.eval_values_and_grad(all, tile, |k, g, v, gr| {
            let row0 = plan.offset(all[k] as usize);
            let col = g0 + g;
            for (i, &x) in v.iter().enumerate() {
                let o = (row0 + i) * npts + col;
                // SAFETY: `row0 + i < nbf` and `col < npts`, so every offset is
                // in bounds, and column `col` belongs to this tile alone.
                unsafe {
                    *(chi_addr as *mut f64).add(o) = x;
                    for (a, gra) in gr.iter().enumerate() {
                        *(dchi_addr as *mut f64).add(a * plane + o) = gra[i];
                    }
                }
            }
        })
    })?;
    Ok((chi, dchi))
}

/// Per-shell evaluation of χ, ∇χ, and ∇∇χ (the Hessian).
///
/// `hess_buf[a*3+b][i]` = ∂²χ_i/∂x_a ∂x_b for the i-th basis function.
///
/// Public so `ferric_pbc`'s periodic XC gradient can evaluate lattice-image
/// shells one at a time (skipping shells beyond their extent), the
/// `ValueGradHess` twin of [`eval_shell_and_grad`]. Callers zero
/// `out`/`out_grad`/`out_hess` first, as the dense evaluator does.
pub fn eval_shell_grad_hess(
    sh: &LocatedShell,
    dx: f64,
    dy: f64,
    dz: f64,
    out: &mut [f64],
    out_grad: &mut [[f64; 15]; 3],
    out_hess: &mut [[f64; 15]; 9], // axis-pair index 3*a+b, function index i
) -> Result<(), GtoEvalError> {
    let r2 = dx * dx + dy * dy + dz * dz;
    let (rad, drad, d2rad) = radial_and_d_d2(sh, r2);
    shell_values_grad_hess(
        sh.l,
        sh.pure,
        [rad, drad, d2rad],
        [dx, dy, dz],
        out,
        out_grad,
        out_hess,
    )
}

/// The angular half of [`eval_shell_grad_hess`], from `[rad, drad, d2rad]`
/// (the contracted radial value and its first two `r²`-derivatives) at the
/// offset `[dx, dy, dz]`.
#[inline]
fn shell_values_grad_hess(
    l: i32,
    pure: bool,
    [rad, drad, d2rad]: [f64; 3],
    [dx, dy, dz]: [f64; 3],
    out: &mut [f64],
    out_grad: &mut [[f64; 15]; 3],
    out_hess: &mut [[f64; 15]; 9],
) -> Result<(), GtoEvalError> {
    let two_dr = 2.0 * drad;
    let four_d2r = 4.0 * d2rad;
    let d = [dx, dy, dz];

    match (l, pure) {
        (0, _) => {
            // χ = rad
            // ∂χ/∂xa = 2·drad·xa
            // ∂²χ/∂xa∂xb = 2·drad·δ_ab + 4·d²rad·xa·xb
            out[0] = rad;
            for a in 0..3 {
                out_grad[a][0] = two_dr * d[a];
                for b in 0..3 {
                    let delta_ab = if a == b { 1.0 } else { 0.0 };
                    out_hess[a * 3 + b][0] = two_dr * delta_ab + four_d2r * d[a] * d[b];
                }
            }
        }
        (1, _) => {
            // χ_i = rad · d_i  (i = 0,1,2 for px,py,pz)
            // ∂χ_i/∂xa = 2·drad·xa·d_i + rad·δ_{ai}
            // ∂²χ_i/∂xa∂xb = 2·drad·δ_ab·d_i + 4·d²rad·xa·xb·d_i
            //              + 2·drad·xa·δ_{bi} + 2·drad·xb·δ_{ai}
            for i in 0..3 {
                out[i] = rad * d[i];
            }
            for a in 0..3 {
                for i in 0..3 {
                    let d_ai = if a == i { 1.0 } else { 0.0 };
                    out_grad[a][i] = two_dr * d[a] * d[i] + rad * d_ai;
                }
                for b in 0..3 {
                    let delta_ab = if a == b { 1.0 } else { 0.0 };
                    for i in 0..3 {
                        let d_ai = if a == i { 1.0 } else { 0.0 };
                        let d_bi = if b == i { 1.0 } else { 0.0 };
                        out_hess[a * 3 + b][i] = two_dr * delta_ab * d[i]
                            + four_d2r * d[a] * d[b] * d[i]
                            + two_dr * d[a] * d_bi
                            + two_dr * d[b] * d_ai;
                    }
                }
            }
        }
        (2, true) => {
            // Pure d, libint2 m = −2..+2 (matches eval_shell_and_grad).
            //   m=−2: A = √3 dx dy
            //   m=−1: A = √3 dy dz
            //   m= 0: A = (2dz² − dx² − dy²) / 2
            //   m=+1: A = √3 dx dz
            //   m=+2: A = √3 (dx² − dy²) / 2
            let s3 = 3.0_f64.sqrt();
            let a_m = [
                s3 * dx * dy,
                s3 * dy * dz,
                (2.0 * dz * dz - dx * dx - dy * dy) * 0.5,
                s3 * dx * dz,
                s3 * (dx * dx - dy * dy) * 0.5,
            ];
            // Angular gradient ∂A_m/∂x_a: rows = axis (x, y, z), cols = m.
            let amx = [s3 * dy, 0.0, -dx, s3 * dz, s3 * dx];
            let amy = [s3 * dx, s3 * dz, -dy, 0.0, -s3 * dy];
            let amz = [0.0, s3 * dy, 2.0 * dz, s3 * dx, 0.0];
            // Angular Hessian ∂²A_m/∂x_a∂x_b: rows = (a*3+b), cols = m.
            // m_xy:  d²/dxdy = √3,  others 0
            // m_yz:  d²/dydz = √3,  others 0
            // m_z²:  d²/dxx = -1, d²/dyy = -1, d²/dzz = 2,  off-diag 0
            // m_xz:  d²/dxdz = √3,  others 0
            // m_x²−y²: d²/dxx = √3, d²/dyy = -√3, others 0
            let ah: [[f64; 5]; 9] = [
                // xx
                [0.0, 0.0, -1.0, 0.0, s3],
                // xy
                [s3, 0.0, 0.0, 0.0, 0.0],
                // xz
                [0.0, 0.0, 0.0, s3, 0.0],
                // yx (= xy by symmetry)
                [s3, 0.0, 0.0, 0.0, 0.0],
                // yy
                [0.0, 0.0, -1.0, 0.0, -s3],
                // yz
                [0.0, s3, 0.0, 0.0, 0.0],
                // zx (= xz)
                [0.0, 0.0, 0.0, s3, 0.0],
                // zy (= yz)
                [0.0, s3, 0.0, 0.0, 0.0],
                // zz
                [0.0, 0.0, 2.0, 0.0, 0.0],
            ];
            let ag = [amx, amy, amz];
            for m in 0..5 {
                out[m] = rad * a_m[m];
                for a in 0..3 {
                    out_grad[a][m] = two_dr * d[a] * a_m[m] + rad * ag[a][m];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                        out_hess[a * 3 + b][m] = two_dr * delta_ab * a_m[m]
                            + four_d2r * d[a] * d[b] * a_m[m]
                            + two_dr * d[a] * ag[b][m]
                            + two_dr * d[b] * ag[a][m]
                            + rad * ah[a * 3 + b][m];
                    }
                }
            }
        }
        (2, false) => {
            // Cartesian d, libint2 order: xx, xy, xz, yy, yz, zz.
            let a_m = [dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz];
            let amx = [2.0 * dx, dy, dz, 0.0, 0.0, 0.0];
            let amy = [0.0, dx, 0.0, 2.0 * dy, dz, 0.0];
            let amz = [0.0, 0.0, dx, 0.0, dy, 2.0 * dz];
            // Angular Hessians ∂²A_m/∂x_a∂x_b for each m:
            //   xx: only Hxx = 2
            //   xy: Hxy = Hyx = 1
            //   xz: Hxz = Hzx = 1
            //   yy: only Hyy = 2
            //   yz: Hyz = Hzy = 1
            //   zz: only Hzz = 2
            let ah: [[f64; 6]; 9] = [
                // xx
                [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                // xy
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                // xz
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                // yx
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                // yy
                [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                // yz
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                // zx
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                // zy
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                // zz
                [0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
            ];
            let ag = [amx, amy, amz];
            for m in 0..6 {
                out[m] = rad * a_m[m];
                for a in 0..3 {
                    out_grad[a][m] = two_dr * d[a] * a_m[m] + rad * ag[a][m];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                        out_hess[a * 3 + b][m] = two_dr * delta_ab * a_m[m]
                            + four_d2r * d[a] * d[b] * a_m[m]
                            + two_dr * d[a] * ag[b][m]
                            + two_dr * d[b] * ag[a][m]
                            + rad * ah[a * 3 + b][m];
                    }
                }
            }
        }
        (3, true) => {
            // Pure f (libint2 m = -3 .. +3), matches `eval_shell` normalizations.
            let s15 = 15.0_f64.sqrt();
            let c10 = 10.0_f64.sqrt() * 0.25;
            let c6 = 6.0_f64.sqrt() * 0.25;
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            let a_m = [
                c10 * dy * (3.0 * x2 - y2),
                s15 * dx * dy * dz,
                c6 * dy * (4.0 * z2 - x2 - y2),
                0.5 * dz * (2.0 * z2 - 3.0 * x2 - 3.0 * y2),
                c6 * dx * (4.0 * z2 - x2 - y2),
                0.5 * s15 * dz * (x2 - y2),
                c10 * dx * (x2 - 3.0 * y2),
            ];
            let amx = [
                c10 * 6.0 * dx * dy,
                s15 * dy * dz,
                c6 * (-2.0) * dx * dy,
                -3.0 * dx * dz,
                c6 * (4.0 * z2 - 3.0 * x2 - y2),
                s15 * dx * dz,
                c10 * (3.0 * x2 - 3.0 * y2),
            ];
            let amy = [
                c10 * (3.0 * x2 - 3.0 * y2),
                s15 * dx * dz,
                c6 * (4.0 * z2 - x2 - 3.0 * y2),
                -3.0 * dy * dz,
                c6 * (-2.0) * dx * dy,
                -s15 * dy * dz,
                c10 * (-6.0) * dx * dy,
            ];
            let amz = [
                0.0,
                s15 * dx * dy,
                c6 * 8.0 * dy * dz,
                0.5 * (6.0 * z2 - 3.0 * x2 - 3.0 * y2),
                c6 * 8.0 * dx * dz,
                0.5 * s15 * (x2 - y2),
                0.0,
            ];
            // Angular Hessians ∂²A_m/∂a∂b (a*3+b indexing), m = 0..7
            // m=-3: y(3x²-y²)·c10 → Hxx=6c10·y, Hyy=-6c10·y, Hzz=0, Hxy=6c10·x, Hxz=Hyz=0
            // m=-2: xyz·s15       → Hxy=s15·z, Hxz=s15·y, Hyz=s15·x; diag = 0
            // m=-1: y(4z²-x²-y²)·c6 → Hxx=-2c6·y, Hyy=-6c6·y, Hzz=8c6·y, Hxy=-2c6·x, Hxz=0, Hyz=8c6·z
            // m= 0: z(2z²-3x²-3y²)·½ → Hxx=-3z, Hyy=-3z, Hzz=6z, Hxy=0, Hxz=-3x, Hyz=-3y
            // m=+1: x(4z²-x²-y²)·c6  → Hxx=-6c6·x, Hyy=-2c6·x, Hzz=8c6·x, Hxy=-2c6·y, Hxz=8c6·z, Hyz=0
            // m=+2: z(x²-y²)·s15/2  → Hxx=s15·z, Hyy=-s15·z, Hzz=0, Hxy=0, Hxz=s15·x, Hyz=-s15·y
            // m=+3: x(x²-3y²)·c10   → Hxx=6c10·x, Hyy=-6c10·x, Hzz=0, Hxy=-6c10·y, Hxz=Hyz=0
            let ah: [[f64; 7]; 9] = [
                // xx: m=-3..+3
                [
                    6.0 * c10 * dy,
                    0.0,
                    -2.0 * c6 * dy,
                    -3.0 * dz,
                    -6.0 * c6 * dx,
                    s15 * dz,
                    6.0 * c10 * dx,
                ],
                // xy
                [
                    6.0 * c10 * dx,
                    s15 * dz,
                    -2.0 * c6 * dx,
                    0.0,
                    -2.0 * c6 * dy,
                    0.0,
                    -6.0 * c10 * dy,
                ],
                // xz
                [0.0, s15 * dy, 0.0, -3.0 * dx, 8.0 * c6 * dz, s15 * dx, 0.0],
                // yx (= xy)
                [
                    6.0 * c10 * dx,
                    s15 * dz,
                    -2.0 * c6 * dx,
                    0.0,
                    -2.0 * c6 * dy,
                    0.0,
                    -6.0 * c10 * dy,
                ],
                // yy
                [
                    -6.0 * c10 * dy,
                    0.0,
                    -6.0 * c6 * dy,
                    -3.0 * dz,
                    -2.0 * c6 * dx,
                    -s15 * dz,
                    -6.0 * c10 * dx,
                ],
                // yz
                [0.0, s15 * dx, 8.0 * c6 * dz, -3.0 * dy, 0.0, -s15 * dy, 0.0],
                // zx (= xz)
                [0.0, s15 * dy, 0.0, -3.0 * dx, 8.0 * c6 * dz, s15 * dx, 0.0],
                // zy (= yz)
                [0.0, s15 * dx, 8.0 * c6 * dz, -3.0 * dy, 0.0, -s15 * dy, 0.0],
                // zz
                [0.0, 0.0, 8.0 * c6 * dy, 6.0 * dz, 8.0 * c6 * dx, 0.0, 0.0],
            ];
            let ag = [amx, amy, amz];
            for m in 0..7 {
                out[m] = rad * a_m[m];
                for a in 0..3 {
                    out_grad[a][m] = two_dr * d[a] * a_m[m] + rad * ag[a][m];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                        out_hess[a * 3 + b][m] = two_dr * delta_ab * a_m[m]
                            + four_d2r * d[a] * d[b] * a_m[m]
                            + two_dr * d[a] * ag[b][m]
                            + two_dr * d[b] * ag[a][m]
                            + rad * ah[a * 3 + b][m];
                    }
                }
            }
        }
        (3, false) => {
            // Cartesian f (libint2 order): xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz.
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            let a_m = [
                x2 * dx,
                x2 * dy,
                x2 * dz,
                dx * y2,
                dx * dy * dz,
                dx * z2,
                y2 * dy,
                y2 * dz,
                dy * z2,
                z2 * dz,
            ];
            let amx = [
                3.0 * x2,
                2.0 * dx * dy,
                2.0 * dx * dz,
                y2,
                dy * dz,
                z2,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let amy = [
                0.0,
                x2,
                0.0,
                2.0 * dx * dy,
                dx * dz,
                0.0,
                3.0 * y2,
                2.0 * dy * dz,
                z2,
                0.0,
            ];
            let amz = [
                0.0,
                0.0,
                x2,
                0.0,
                dx * dy,
                2.0 * dx * dz,
                0.0,
                y2,
                2.0 * dy * dz,
                3.0 * z2,
            ];
            // Angular Hessians by monomial (xxx ... zzz)
            //   xxx (x³): Hxx=6x
            //   xxy (x²y): Hxx=2y, Hxy=2x
            //   xxz (x²z): Hxx=2z, Hxz=2x
            //   xyy (xy²): Hyy=2x, Hxy=2y
            //   xyz (xyz): Hxy=z, Hxz=y, Hyz=x
            //   xzz (xz²): Hzz=2x, Hxz=2z
            //   yyy (y³): Hyy=6y
            //   yyz (y²z): Hyy=2z, Hyz=2y
            //   yzz (yz²): Hzz=2y, Hyz=2z
            //   zzz (z³): Hzz=6z
            let ah: [[f64; 10]; 9] = [
                // xx
                [
                    6.0 * dx,
                    2.0 * dy,
                    2.0 * dz,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                // xy
                [0.0, 2.0 * dx, 0.0, 2.0 * dy, dz, 0.0, 0.0, 0.0, 0.0, 0.0],
                // xz
                [0.0, 0.0, 2.0 * dx, 0.0, dy, 2.0 * dz, 0.0, 0.0, 0.0, 0.0],
                // yx (= xy)
                [0.0, 2.0 * dx, 0.0, 2.0 * dy, dz, 0.0, 0.0, 0.0, 0.0, 0.0],
                // yy
                [
                    0.0,
                    0.0,
                    0.0,
                    2.0 * dx,
                    0.0,
                    0.0,
                    6.0 * dy,
                    2.0 * dz,
                    0.0,
                    0.0,
                ],
                // yz
                [0.0, 0.0, 0.0, 0.0, dx, 0.0, 0.0, 2.0 * dy, 2.0 * dz, 0.0],
                // zx (= xz)
                [0.0, 0.0, 2.0 * dx, 0.0, dy, 2.0 * dz, 0.0, 0.0, 0.0, 0.0],
                // zy (= yz)
                [0.0, 0.0, 0.0, 0.0, dx, 0.0, 0.0, 2.0 * dy, 2.0 * dz, 0.0],
                // zz
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    2.0 * dx,
                    0.0,
                    0.0,
                    2.0 * dy,
                    6.0 * dz,
                ],
            ];
            let ag = [amx, amy, amz];
            for m in 0..10 {
                out[m] = rad * a_m[m];
                for a in 0..3 {
                    out_grad[a][m] = two_dr * d[a] * a_m[m] + rad * ag[a][m];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                        out_hess[a * 3 + b][m] = two_dr * delta_ab * a_m[m]
                            + four_d2r * d[a] * d[b] * a_m[m]
                            + two_dr * d[a] * ag[b][m]
                            + two_dr * d[b] * ag[a][m]
                            + rad * ah[a * 3 + b][m];
                    }
                }
            }
        }
        (4, true) => {
            // Pure g (libint2 m = -4 .. +4), matches `eval_shell` normalizations.
            let s35 = 35.0_f64.sqrt();
            let s70 = 70.0_f64.sqrt();
            let s5 = 5.0_f64.sqrt();
            let s10 = 10.0_f64.sqrt();
            let a_m = [
                0.5 * s35 * (1.0 * dx * dx * dx * dy - 1.0 * dx * dy * dy * dy), // m=-4
                0.25 * s70 * (-1.0 * dy * dy * dy * dz + 3.0 * dx * dx * dy * dz), // m=-3
                0.5 * s5
                    * (-1.0 * dx * dy * dy * dy - 1.0 * dx * dx * dx * dy
                        + 6.0 * dx * dy * dz * dz), // m=-2
                0.25 * s10
                    * (-3.0 * dy * dy * dy * dz + 4.0 * dy * dz * dz * dz
                        - 3.0 * dx * dx * dy * dz), // m=-1
                0.125
                    * (3.0 * dx * dx * dx * dx + 3.0 * dy * dy * dy * dy + 8.0 * dz * dz * dz * dz
                        - 24.0 * dx * dx * dz * dz
                        - 24.0 * dy * dy * dz * dz
                        + 6.0 * dx * dx * dy * dy), // m= 0
                0.25 * s10
                    * (-3.0 * dx * dx * dx * dz + 4.0 * dx * dz * dz * dz
                        - 3.0 * dx * dy * dy * dz), // m=+1
                0.25 * s5
                    * (1.0 * dy * dy * dy * dy - 1.0 * dx * dx * dx * dx - 6.0 * dy * dy * dz * dz
                        + 6.0 * dx * dx * dz * dz), // m=+2
                0.25 * s70 * (1.0 * dx * dx * dx * dz - 3.0 * dx * dy * dy * dz), // m=+3
                0.125
                    * s35
                    * (1.0 * dx * dx * dx * dx + 1.0 * dy * dy * dy * dy - 6.0 * dx * dx * dy * dy), // m=+4
            ];
            let amx = [
                0.5 * s35 * (-1.0 * dy * dy * dy + 3.0 * dx * dx * dy), // m=-4
                0.25 * s70 * (6.0 * dx * dy * dz),                      // m=-3
                0.5 * s5 * (-1.0 * dy * dy * dy - 3.0 * dx * dx * dy + 6.0 * dy * dz * dz), // m=-2
                0.25 * s10 * (-6.0 * dx * dy * dz),                     // m=-1
                0.125 * (12.0 * dx * dx * dx - 48.0 * dx * dz * dz + 12.0 * dx * dy * dy), // m= 0
                0.25 * s10 * (4.0 * dz * dz * dz - 9.0 * dx * dx * dz - 3.0 * dy * dy * dz), // m=+1
                0.25 * s5 * (-4.0 * dx * dx * dx + 12.0 * dx * dz * dz), // m=+2
                0.25 * s70 * (-3.0 * dy * dy * dz + 3.0 * dx * dx * dz), // m=+3
                0.125 * s35 * (4.0 * dx * dx * dx - 12.0 * dx * dy * dy), // m=+4
            ];
            let amy = [
                0.5 * s35 * (1.0 * dx * dx * dx - 3.0 * dx * dy * dy), // m=-4
                0.25 * s70 * (-3.0 * dy * dy * dz + 3.0 * dx * dx * dz), // m=-3
                0.5 * s5 * (-1.0 * dx * dx * dx - 3.0 * dx * dy * dy + 6.0 * dx * dz * dz), // m=-2
                0.25 * s10 * (4.0 * dz * dz * dz - 9.0 * dy * dy * dz - 3.0 * dx * dx * dz), // m=-1
                0.125 * (12.0 * dy * dy * dy - 48.0 * dy * dz * dz + 12.0 * dx * dx * dy), // m= 0
                0.25 * s10 * (-6.0 * dx * dy * dz),                    // m=+1
                0.25 * s5 * (4.0 * dy * dy * dy - 12.0 * dy * dz * dz), // m=+2
                0.25 * s70 * (-6.0 * dx * dy * dz),                    // m=+3
                0.125 * s35 * (4.0 * dy * dy * dy - 12.0 * dx * dx * dy), // m=+4
            ];
            let amz = [
                0.0,                                                                           // m=-4
                0.25 * s70 * (-1.0 * dy * dy * dy + 3.0 * dx * dx * dy), // m=-3
                0.5 * s5 * (12.0 * dx * dy * dz),                        // m=-2
                0.25 * s10 * (-3.0 * dy * dy * dy - 3.0 * dx * dx * dy + 12.0 * dy * dz * dz), // m=-1
                0.125 * (32.0 * dz * dz * dz - 48.0 * dx * dx * dz - 48.0 * dy * dy * dz), // m= 0
                0.25 * s10 * (-3.0 * dx * dx * dx - 3.0 * dx * dy * dy + 12.0 * dx * dz * dz), // m=+1
                0.25 * s5 * (-12.0 * dy * dy * dz + 12.0 * dx * dx * dz), // m=+2
                0.25 * s70 * (1.0 * dx * dx * dx - 3.0 * dx * dy * dy),   // m=+3
                0.0,                                                      // m=+4
            ];
            // Angular Hessians ∂²A_m/∂a∂b (a*3+b indexing), cols m=-4..+4.
            // Generated from the same sympy solid-harmonic derivation.
            let ah: [[f64; 9]; 9] = [
                // xx
                [
                    0.5 * s35 * (6.0 * dx * dy),
                    0.25 * s70 * (6.0 * dy * dz),
                    0.5 * s5 * (-6.0 * dx * dy),
                    0.25 * s10 * (-6.0 * dy * dz),
                    0.125 * (-48.0 * dz * dz + 12.0 * dy * dy + 36.0 * dx * dx),
                    0.25 * s10 * (-18.0 * dx * dz),
                    0.25 * s5 * (-12.0 * dx * dx + 12.0 * dz * dz),
                    0.25 * s70 * (6.0 * dx * dz),
                    0.125 * s35 * (-12.0 * dy * dy + 12.0 * dx * dx),
                ],
                // xy
                [
                    0.5 * s35 * (-3.0 * dy * dy + 3.0 * dx * dx),
                    0.25 * s70 * (6.0 * dx * dz),
                    0.5 * s5 * (-3.0 * dx * dx - 3.0 * dy * dy + 6.0 * dz * dz),
                    0.25 * s10 * (-6.0 * dx * dz),
                    0.125 * (24.0 * dx * dy),
                    0.25 * s10 * (-6.0 * dy * dz),
                    0.0,
                    0.25 * s70 * (-6.0 * dy * dz),
                    0.125 * s35 * (-24.0 * dx * dy),
                ],
                // xz
                [
                    0.0,
                    0.25 * s70 * (6.0 * dx * dy),
                    0.5 * s5 * (12.0 * dy * dz),
                    0.25 * s10 * (-6.0 * dx * dy),
                    0.125 * (-96.0 * dx * dz),
                    0.25 * s10 * (-9.0 * dx * dx - 3.0 * dy * dy + 12.0 * dz * dz),
                    0.25 * s5 * (24.0 * dx * dz),
                    0.25 * s70 * (-3.0 * dy * dy + 3.0 * dx * dx),
                    0.0,
                ],
                // yx (= xy)
                [
                    0.5 * s35 * (-3.0 * dy * dy + 3.0 * dx * dx),
                    0.25 * s70 * (6.0 * dx * dz),
                    0.5 * s5 * (-3.0 * dx * dx - 3.0 * dy * dy + 6.0 * dz * dz),
                    0.25 * s10 * (-6.0 * dx * dz),
                    0.125 * (24.0 * dx * dy),
                    0.25 * s10 * (-6.0 * dy * dz),
                    0.0,
                    0.25 * s70 * (-6.0 * dy * dz),
                    0.125 * s35 * (-24.0 * dx * dy),
                ],
                // yy
                [
                    0.5 * s35 * (-6.0 * dx * dy),
                    0.25 * s70 * (-6.0 * dy * dz),
                    0.5 * s5 * (-6.0 * dx * dy),
                    0.25 * s10 * (-18.0 * dy * dz),
                    0.125 * (-48.0 * dz * dz + 12.0 * dx * dx + 36.0 * dy * dy),
                    0.25 * s10 * (-6.0 * dx * dz),
                    0.25 * s5 * (-12.0 * dz * dz + 12.0 * dy * dy),
                    0.25 * s70 * (-6.0 * dx * dz),
                    0.125 * s35 * (-12.0 * dx * dx + 12.0 * dy * dy),
                ],
                // yz
                [
                    0.0,
                    0.25 * s70 * (-3.0 * dy * dy + 3.0 * dx * dx),
                    0.5 * s5 * (12.0 * dx * dz),
                    0.25 * s10 * (-9.0 * dy * dy - 3.0 * dx * dx + 12.0 * dz * dz),
                    0.125 * (-96.0 * dy * dz),
                    0.25 * s10 * (-6.0 * dx * dy),
                    0.25 * s5 * (-24.0 * dy * dz),
                    0.25 * s70 * (-6.0 * dx * dy),
                    0.0,
                ],
                // zx (= xz)
                [
                    0.0,
                    0.25 * s70 * (6.0 * dx * dy),
                    0.5 * s5 * (12.0 * dy * dz),
                    0.25 * s10 * (-6.0 * dx * dy),
                    0.125 * (-96.0 * dx * dz),
                    0.25 * s10 * (-9.0 * dx * dx - 3.0 * dy * dy + 12.0 * dz * dz),
                    0.25 * s5 * (24.0 * dx * dz),
                    0.25 * s70 * (-3.0 * dy * dy + 3.0 * dx * dx),
                    0.0,
                ],
                // zy (= yz)
                [
                    0.0,
                    0.25 * s70 * (-3.0 * dy * dy + 3.0 * dx * dx),
                    0.5 * s5 * (12.0 * dx * dz),
                    0.25 * s10 * (-9.0 * dy * dy - 3.0 * dx * dx + 12.0 * dz * dz),
                    0.125 * (-96.0 * dy * dz),
                    0.25 * s10 * (-6.0 * dx * dy),
                    0.25 * s5 * (-24.0 * dy * dz),
                    0.25 * s70 * (-6.0 * dx * dy),
                    0.0,
                ],
                // zz
                [
                    0.0,
                    0.0,
                    0.5 * s5 * (12.0 * dx * dy),
                    0.25 * s10 * (24.0 * dy * dz),
                    0.125 * (-48.0 * dx * dx - 48.0 * dy * dy + 96.0 * dz * dz),
                    0.25 * s10 * (24.0 * dx * dz),
                    0.25 * s5 * (-12.0 * dy * dy + 12.0 * dx * dx),
                    0.0,
                    0.0,
                ],
            ];
            let ag = [amx, amy, amz];
            for m in 0..9 {
                out[m] = rad * a_m[m];
                for a in 0..3 {
                    out_grad[a][m] = two_dr * d[a] * a_m[m] + rad * ag[a][m];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                        out_hess[a * 3 + b][m] = two_dr * delta_ab * a_m[m]
                            + four_d2r * d[a] * d[b] * a_m[m]
                            + two_dr * d[a] * ag[b][m]
                            + two_dr * d[b] * ag[a][m]
                            + rad * ah[a * 3 + b][m];
                    }
                }
            }
        }
        (4, false) => {
            // Cartesian g (libint2 STANDARD order):
            //   xxxx, xxxy, xxxz, xxyy, xxyz, xxzz, xyyy, xyyz, xyzz, xzzz,
            //   yyyy, yyyz, yyzz, yzzz, zzzz
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            let x3 = x2 * dx;
            let y3 = y2 * dy;
            let z3 = z2 * dz;
            let a_m = [
                x2 * x2,
                x3 * dy,
                x3 * dz,
                x2 * y2,
                x2 * dy * dz,
                x2 * z2,
                dx * y3,
                dx * y2 * dz,
                dx * dy * z2,
                dx * z3,
                y2 * y2,
                y3 * dz,
                y2 * z2,
                dy * z3,
                z2 * z2,
            ];
            let amx = [
                4.0 * x3,
                3.0 * x2 * dy,
                3.0 * x2 * dz,
                2.0 * dx * y2,
                2.0 * dx * dy * dz,
                2.0 * dx * z2,
                y3,
                y2 * dz,
                dy * z2,
                z3,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ];
            let amy = [
                0.0,
                x3,
                0.0,
                2.0 * x2 * dy,
                x2 * dz,
                0.0,
                3.0 * dx * y2,
                2.0 * dx * dy * dz,
                dx * z2,
                0.0,
                4.0 * y3,
                3.0 * y2 * dz,
                2.0 * dy * z2,
                z3,
                0.0,
            ];
            let amz = [
                0.0,
                0.0,
                x3,
                0.0,
                x2 * dy,
                2.0 * x2 * dz,
                0.0,
                dx * y2,
                2.0 * dx * dy * dz,
                3.0 * dx * z2,
                0.0,
                y3,
                2.0 * y2 * dz,
                3.0 * dy * z2,
                4.0 * z3,
            ];
            // Angular Hessians ∂²A_m/∂a∂b, rows = axis-pair (a*3+b), cols = 15 g cart.
            let ah: [[f64; 15]; 9] = [
                // xx
                [
                    12.0 * x2,
                    6.0 * dx * dy,
                    6.0 * dx * dz,
                    2.0 * y2,
                    2.0 * dy * dz,
                    2.0 * z2,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                // xy
                [
                    0.0,
                    3.0 * x2,
                    0.0,
                    4.0 * dx * dy,
                    2.0 * dx * dz,
                    0.0,
                    3.0 * y2,
                    2.0 * dy * dz,
                    z2,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                // xz
                [
                    0.0,
                    0.0,
                    3.0 * x2,
                    0.0,
                    2.0 * dx * dy,
                    4.0 * dx * dz,
                    0.0,
                    y2,
                    2.0 * dy * dz,
                    3.0 * z2,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                // yx (= xy)
                [
                    0.0,
                    3.0 * x2,
                    0.0,
                    4.0 * dx * dy,
                    2.0 * dx * dz,
                    0.0,
                    3.0 * y2,
                    2.0 * dy * dz,
                    z2,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                // yy
                [
                    0.0,
                    0.0,
                    0.0,
                    2.0 * x2,
                    0.0,
                    0.0,
                    6.0 * dx * dy,
                    2.0 * dx * dz,
                    0.0,
                    0.0,
                    12.0 * y2,
                    6.0 * dy * dz,
                    2.0 * z2,
                    0.0,
                    0.0,
                ],
                // yz
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    x2,
                    0.0,
                    0.0,
                    2.0 * dx * dy,
                    2.0 * dx * dz,
                    0.0,
                    0.0,
                    3.0 * y2,
                    4.0 * dy * dz,
                    3.0 * z2,
                    0.0,
                ],
                // zx (= xz)
                [
                    0.0,
                    0.0,
                    3.0 * x2,
                    0.0,
                    2.0 * dx * dy,
                    4.0 * dx * dz,
                    0.0,
                    y2,
                    2.0 * dy * dz,
                    3.0 * z2,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                // zy (= yz)
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    x2,
                    0.0,
                    0.0,
                    2.0 * dx * dy,
                    2.0 * dx * dz,
                    0.0,
                    0.0,
                    3.0 * y2,
                    4.0 * dy * dz,
                    3.0 * z2,
                    0.0,
                ],
                // zz
                [
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    2.0 * x2,
                    0.0,
                    0.0,
                    2.0 * dx * dy,
                    6.0 * dx * dz,
                    0.0,
                    0.0,
                    2.0 * y2,
                    6.0 * dy * dz,
                    12.0 * z2,
                ],
            ];
            let ag = [amx, amy, amz];
            for m in 0..15 {
                out[m] = rad * a_m[m];
                for a in 0..3 {
                    out_grad[a][m] = two_dr * d[a] * a_m[m] + rad * ag[a][m];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let delta_ab = if a == b { 1.0 } else { 0.0 };
                        out_hess[a * 3 + b][m] = two_dr * delta_ab * a_m[m]
                            + four_d2r * d[a] * d[b] * a_m[m]
                            + two_dr * d[a] * ag[b][m]
                            + two_dr * d[b] * ag[a][m]
                            + rad * ah[a * 3 + b][m];
                    }
                }
            }
        }
        (l, _) => return Err(GtoEvalError::UnsupportedL { l }),
    }
    Ok(())
}

/// Evaluate χ_μ(r_g), ∇χ_μ(r_g), and ∇∇χ_μ(r_g) at a set of points.
///
/// Returns `(chi, dchi, ddchi)` where:
///   `chi`   has shape `(nbasis, npts)`
///   `dchi`  has shape `(3, nbasis, npts)` with axis order [x, y, z]
///   `ddchi` has shape `(3, 3, nbasis, npts)` — full 3×3 Hessian
///
/// Supports s, p, d, f, and g (pure + Cartesian) shells. l ≥ 5 still
/// returns `UnsupportedL`.
// Returns (values, gradients, hessians) as rank-2/3/4 arrays; the tuple is
// self-documenting and used once, so a type alias would only add indirection.
#[allow(clippy::type_complexity)]
pub fn eval_basis_grad_hess_on_points(
    mol: &ferric_core::mol::Molecule,
    bs: &ferric_core::basis::BasisSet,
    points: &[[f64; 3]],
) -> Result<(Array2<f64>, Array3<f64>, ndarray::Array4<f64>), GtoEvalError> {
    let shells = collect_shells(mol, bs)?;
    let nbf: usize = shells.iter().map(|s| num_functions(s.l, s.pure)).sum();
    check_ao_grid_budget(AoGridKind::ValueGradHess, nbf, points.len())?;
    eval_basis_grad_hess_on_points_unchecked(&shells, nbf, points)
}

/// Same evaluation as [`eval_basis_grad_hess_on_points`], but WITHOUT its own
/// `check_ao_grid_budget` re-resolution — the caller has already sized this
/// exact call against a budget it resolved itself.
///
/// The `ValueGradHess` twin of [`eval_basis_and_grad_on_points_unchecked`],
/// and it exists for the same reason: `ferric_dft::gradient`'s batched XC
/// gradient resolves the budget ONCE (from the pool ledger) and sizes
/// `batch_pts` so that a batch of exactly that many points is guaranteed to
/// fit. Re-resolving inside the per-batch loop would read a budget that has
/// drifted since the sizing ran, which protects nothing and can spuriously
/// reject a batch the caller already accounted for correctly.
///
/// The 13 `(nbf, npts)` planes this allocates are the gradient's dominant
/// cost (9 of them are `ddchi` alone), so the whole point of the batched
/// caller is that `npts` here is `batch_pts`, not the full grid.
///
/// Still returns `Result`: a genuine per-shell `UnsupportedL` still
/// propagates — only the *budget* re-check is skipped.
// Returns (values, gradients, hessians) as rank-2/3/4 arrays; the tuple is
// self-documenting and used twice, so a type alias would only add indirection.
#[allow(clippy::type_complexity)]
pub fn eval_basis_grad_hess_on_points_unchecked(
    shells: &[LocatedShell<'_>],
    nbf: usize,
    points: &[[f64; 3]],
) -> Result<(Array2<f64>, Array3<f64>, ndarray::Array4<f64>), GtoEvalError> {
    let plan = AoEvalPlan::new(shells);
    debug_assert_eq!(plan.nbasis(), nbf);
    let npts = points.len();
    // Allocated once; every tile of points scatters into its own columns.
    let mut chi = Array2::<f64>::zeros((nbf, npts));
    let mut dchi = Array3::<f64>::zeros((3, nbf, npts));
    let mut ddchi = ndarray::Array4::<f64>::zeros((3, 3, nbf, npts));
    let plane = nbf * npts; // stride between axis-planes of dchi / (a,b)-planes of ddchi
    let chi_addr = chi.as_mut_ptr() as usize;
    let dchi_addr = dchi.as_mut_ptr() as usize;
    let ddchi_addr = ddchi.as_mut_ptr() as usize;
    plan.for_each_tile(points, |all, g0, tile| {
        plan.eval_values_grad_hess(all, tile, |k, g, v, gr, hs| {
            let row0 = plan.offset(all[k] as usize);
            let col = g0 + g;
            for (i, &x) in v.iter().enumerate() {
                let o = (row0 + i) * npts + col;
                // SAFETY: `row0 + i < nbf`, `col < npts` and plane indices
                // < 3 (resp. 9), so every offset is in bounds; column `col`
                // belongs to this tile alone.
                unsafe {
                    *(chi_addr as *mut f64).add(o) = x;
                    for (a, gra) in gr.iter().enumerate() {
                        *(dchi_addr as *mut f64).add(a * plane + o) = gra[i];
                    }
                    for (ab, h) in hs.iter().enumerate() {
                        *(ddchi_addr as *mut f64).add(ab * plane + o) = h[i];
                    }
                }
            }
        })
    })?;
    Ok((chi, dchi, ddchi))
}

// ---------------------------------------------------------------------------
// Precomputed, batched evaluation (`AoEvalPlan`)
// ---------------------------------------------------------------------------

/// Points per tile of [`AoEvalPlan`]'s evaluation. One tile's exponentials
/// for every active exponent list are held at once.
const PLAN_TILE: usize = 128;

/// One distinct `(centre, exponent list)` of an [`AoEvalPlan`]. Shells that
/// share it (the columns of a general contraction, e.g. cc-pVXZ's s and p
/// blocks) share its exponentials.
#[derive(Debug, Clone)]
struct PrimGroup {
    center: [f64; 3],
    exponents: Vec<f64>,
}

/// One shell of an [`AoEvalPlan`]: its nonzero primitives as [`PrimTerm`]s
/// indexing its group's exponent list.
#[derive(Debug, Clone)]
struct PlanShell {
    l: i32,
    pure: bool,
    nfunc: usize,
    offset: usize,
    group: usize,
    terms: Vec<PrimTerm>,
}

/// A shell list prepared for repeated evaluation on many points.
///
/// The per-point evaluators ([`eval_shell`] and its gradient / Hessian twins)
/// form every primitive's normalization (`powf`, `powi`, `sqrt`) and its
/// exponential at every point, including primitives whose contraction
/// coefficient is zero, and evaluate the same exponentials once per column of
/// a general contraction (`ferric_core::basis` keeps one shell per column,
/// each with the block's full exponent list). The plan forms each
/// primitive's coefficients once ([`PrimTerm`], zero coefficients dropped),
/// evaluates each distinct `(centre, exponent list)`'s exponentials once per
/// point, and runs the radial contraction over a tile of points.
///
/// Every value is bit-identical to the per-point evaluators': the same
/// offsets `p - centre`, the same `r²`, the same `exp`, the same products
/// summed in the same primitive order (a dropped zero term adds an exact
/// zero), and the same angular code. Shell order and function offsets are the
/// input order (`collect_shells` order for [`AoEvalPlan::from_molecule`]).
#[derive(Debug, Clone)]
pub struct AoEvalPlan {
    groups: Vec<PrimGroup>,
    shells: Vec<PlanShell>,
    nbf: usize,
}

impl AoEvalPlan {
    /// Plan for `shells`, in order.
    pub fn new(shells: &[LocatedShell]) -> Self {
        let mut index: std::collections::HashMap<Vec<u64>, usize> =
            std::collections::HashMap::new();
        let mut groups: Vec<PrimGroup> = Vec::new();
        let mut offset = 0usize;
        let shells = shells
            .iter()
            .map(|sh| {
                let key: Vec<u64> = sh
                    .center
                    .iter()
                    .chain(sh.exponents)
                    .map(|v| v.to_bits())
                    .collect();
                let group = *index.entry(key).or_insert_with(|| {
                    groups.push(PrimGroup {
                        center: sh.center,
                        exponents: sh.exponents.to_vec(),
                    });
                    groups.len() - 1
                });
                let terms = sh
                    .exponents
                    .iter()
                    .zip(sh.coefficients)
                    .enumerate()
                    .filter(|(_, (_, &c))| c != 0.0)
                    .map(|(p, (&a, &c))| PrimTerm::new(p, a, c, sh.l))
                    .collect();
                let nfunc = num_functions(sh.l, sh.pure);
                let s = PlanShell {
                    l: sh.l,
                    pure: sh.pure,
                    nfunc,
                    offset,
                    group,
                    terms,
                };
                offset += nfunc;
                s
            })
            .collect();
        Self {
            groups,
            shells,
            nbf: offset,
        }
    }

    /// Plan for every shell of `mol` × `bs` ([`collect_shells`] order).
    pub fn from_molecule(mol: &Molecule, bs: &BasisSet) -> Result<Self, GtoEvalError> {
        Ok(Self::new(&collect_shells(mol, bs)?))
    }

    /// Number of shells.
    pub fn nshells(&self) -> usize {
        self.shells.len()
    }

    /// Number of basis functions.
    pub fn nbasis(&self) -> usize {
        self.nbf
    }

    /// Functions of shell `s`.
    pub fn nfunc(&self, s: usize) -> usize {
        self.shells[s].nfunc
    }

    /// Global index of shell `s`'s first function.
    pub fn offset(&self, s: usize) -> usize {
        self.shells[s].offset
    }

    /// Exponentials one point costs for all shells: `(per-point evaluators,
    /// this plan)`. The first counts every primitive of every shell, the
    /// second every primitive of every distinct exponent list.
    pub fn exponentials_per_point(&self) -> (usize, usize) {
        let naive = self
            .shells
            .iter()
            .map(|s| self.groups[s.group].exponents.len())
            .sum();
        let plan = self.groups.iter().map(|g| g.exponents.len()).sum();
        (naive, plan)
    }

    /// Shells in `active` (indices into this plan) that may reach `thresh` in
    /// absolute value at some point of `pts` once scaled by at most `scale`
    /// (`|scale · χ| >= thresh`); the others provably stay below it at every
    /// point (see [`radial_bound_sums`]). `thresh <= 0` keeps every shell.
    pub fn screen_values(&self, pts: &[[f64; 3]], scale: f64, thresh: f64) -> Vec<u32> {
        let all = 0..self.shells.len() as u32;
        if !(thresh > 0.0) || pts.is_empty() {
            return all.collect();
        }
        let bx = points_box(pts);
        let target = thresh * (1.0 - SCREEN_RADIUS_MARGIN);
        all.filter(|&s| {
            let sh = &self.shells[s as usize];
            let grp = &self.groups[sh.group];
            let d2 = box_dist2(grp.center, bx) * (1.0 - SCREEN_DIST2_MARGIN);
            let bound = value_bound_beyond(
                sh.l,
                sh.terms
                    .iter()
                    .map(|t| (grp.exponents[t.prim as usize], t.c0.abs())),
                d2.max(0.0).sqrt(),
            );
            // `!(x <= target)` keeps the shell on a NaN.
            !(scale * bound <= target)
        })
        .collect()
    }

    /// The tiled driver behind the three evaluators: for each tile of `pts`,
    /// every active exponent list's exponentials, then each active shell's
    /// radial part up to `ORDER` (vectorizable over the tile), then
    /// `f(k, g, shell, [rad, drad, d2rad], p - centre)` for the `k`-th shell of
    /// `active` at point `g`, shell-major within a tile.
    fn drive<const ORDER: usize>(
        &self,
        active: &[u32],
        pts: &[[f64; 3]],
        mut f: impl FnMut(usize, usize, &PlanShell, [f64; 3], [f64; 3]) -> Result<(), GtoEvalError>,
    ) -> Result<(), GtoEvalError> {
        if pts.is_empty() || active.is_empty() {
            return Ok(());
        }
        // Active exponent lists, each given a slot of `tile · nprim`
        // exponentials in `exps`.
        let mut slot_of = vec![usize::MAX; self.groups.len()];
        let mut slots: Vec<(usize, usize)> = Vec::new(); // (group, first exponential row)
        let mut nexp = 0usize;
        for &s in active {
            let g = self.shells[s as usize].group;
            if slot_of[g] == usize::MAX {
                slot_of[g] = slots.len();
                slots.push((g, nexp));
                nexp += self.groups[g].exponents.len();
            }
        }
        let tile = PLAN_TILE.min(pts.len());
        let mut exps = vec![0.0_f64; nexp * tile];
        let mut r2 = vec![0.0_f64; tile];
        let mut rad = [
            vec![0.0_f64; tile],
            vec![0.0_f64; tile],
            vec![0.0_f64; tile],
        ];
        for (t, chunk) in pts.chunks(tile).enumerate() {
            let nt = chunk.len();
            for &(g, row0) in &slots {
                let grp = &self.groups[g];
                let c = grp.center;
                for (r, p) in r2.iter_mut().zip(chunk) {
                    let dx = p[0] - c[0];
                    let dy = p[1] - c[1];
                    let dz = p[2] - c[2];
                    *r = dx * dx + dy * dy + dz * dz;
                }
                for (pi, &a) in grp.exponents.iter().enumerate() {
                    let e = &mut exps[(row0 + pi) * tile..][..nt];
                    for (e, &r) in e.iter_mut().zip(&r2[..nt]) {
                        *e = (-a * r).exp();
                    }
                }
            }
            for (k, &s) in active.iter().enumerate() {
                let sh = &self.shells[s as usize];
                let row0 = slots[slot_of[sh.group]].1;
                for (o, r) in rad.iter_mut().enumerate() {
                    if o <= ORDER {
                        r[..nt].fill(0.0);
                    }
                }
                for term in &sh.terms {
                    let e = &exps[(row0 + term.prim as usize) * tile..][..nt];
                    for (r, &e) in rad[0][..nt].iter_mut().zip(e) {
                        *r += term.c0 * e;
                    }
                    if ORDER >= 1 {
                        for (r, &e) in rad[1][..nt].iter_mut().zip(e) {
                            *r += term.c1 * e;
                        }
                    }
                    if ORDER >= 2 {
                        for (r, &e) in rad[2][..nt].iter_mut().zip(e) {
                            *r += term.c2 * e;
                        }
                    }
                }
                let c = self.groups[sh.group].center;
                for (g, p) in chunk.iter().enumerate() {
                    let rv = [
                        rad[0][g],
                        if ORDER >= 1 { rad[1][g] } else { 0.0 },
                        if ORDER >= 2 { rad[2][g] } else { 0.0 },
                    ];
                    f(
                        k,
                        t * tile + g,
                        sh,
                        rv,
                        [p[0] - c[0], p[1] - c[1], p[2] - c[2]],
                    )?;
                }
            }
        }
        Ok(())
    }

    /// χ of the shells `active` at `pts`: `sink(k, g, values)` receives the
    /// `k`-th active shell's functions at point `g` (bit-identical to
    /// [`eval_shell`]).
    pub fn eval_values(
        &self,
        active: &[u32],
        pts: &[[f64; 3]],
        mut sink: impl FnMut(usize, usize, &[f64]),
    ) -> Result<(), GtoEvalError> {
        let mut buf = [0.0_f64; MAX_SHELL_FUNCTIONS];
        self.drive::<0>(active, pts, |k, g, sh, r, d| {
            let v = shell_slot(&mut buf, sh.l, sh.nfunc)?;
            shell_values(sh.l, sh.pure, r[0], d[0], d[1], d[2], v)?;
            sink(k, g, v);
            Ok(())
        })
    }

    /// χ and ∇χ (bit-identical to [`eval_shell_and_grad`]); `sink(k, g,
    /// values, grad)` with `grad[axis][i]`.
    pub fn eval_values_and_grad(
        &self,
        active: &[u32],
        pts: &[[f64; 3]],
        mut sink: impl FnMut(usize, usize, &[f64], &[[f64; 15]; 3]),
    ) -> Result<(), GtoEvalError> {
        let mut buf = [0.0_f64; MAX_SHELL_FUNCTIONS];
        let mut gbuf = [[0.0_f64; MAX_SHELL_FUNCTIONS]; 3];
        self.drive::<1>(active, pts, |k, g, sh, r, d| {
            let v = shell_slot(&mut buf, sh.l, sh.nfunc)?;
            shell_values_and_grad(sh.l, sh.pure, [r[0], r[1]], d, v, &mut gbuf)?;
            sink(k, g, v, &gbuf);
            Ok(())
        })
    }

    /// χ, ∇χ and ∇∇χ (bit-identical to [`eval_shell_grad_hess`]);
    /// `sink(k, g, values, grad, hess)` with `hess[3a + b][i]`.
    pub fn eval_values_grad_hess(
        &self,
        active: &[u32],
        pts: &[[f64; 3]],
        mut sink: impl FnMut(usize, usize, &[f64], &[[f64; 15]; 3], &[[f64; 15]; 9]),
    ) -> Result<(), GtoEvalError> {
        let mut buf = [0.0_f64; MAX_SHELL_FUNCTIONS];
        let mut gbuf = [[0.0_f64; MAX_SHELL_FUNCTIONS]; 3];
        let mut hbuf = [[0.0_f64; MAX_SHELL_FUNCTIONS]; 9];
        self.drive::<2>(active, pts, |k, g, sh, r, d| {
            let v = shell_slot(&mut buf, sh.l, sh.nfunc)?;
            shell_values_grad_hess(sh.l, sh.pure, r, d, v, &mut gbuf, &mut hbuf)?;
            sink(k, g, v, &gbuf, &hbuf);
            Ok(())
        })
    }

    /// Every shell index, the `active` list of a dense evaluation.
    fn all_shells(&self) -> Vec<u32> {
        (0..self.shells.len() as u32).collect()
    }

    /// Run `body(all, g0, tile)` on consecutive tiles of `pts` (`g0` = the
    /// tile's first point, `all` = every shell), in parallel when the work is
    /// large enough. Rayon overhead poisons tiny workloads (the free-atom /
    /// proatom SCF case — single atom, few points — was ~18× slower under
    /// threads), so below a work threshold the tiles run serially. Each tile
    /// owns its columns, so the result does not depend on the schedule.
    fn for_each_tile<F>(&self, pts: &[[f64; 3]], body: F) -> Result<(), GtoEvalError>
    where
        F: Fn(&[u32], usize, &[[f64; 3]]) -> Result<(), GtoEvalError> + Sync,
    {
        use rayon::prelude::*;
        const PAR_WORK_THRESHOLD: usize = 50_000; // ~npts·nbf flops-ish
        let all = self.all_shells();
        if pts.len() * self.nbf >= PAR_WORK_THRESHOLD {
            pts.par_chunks(PLAN_TILE)
                .enumerate()
                .try_for_each(|(t, tile)| body(&all, t * PLAN_TILE, tile))
        } else {
            pts.chunks(PLAN_TILE)
                .enumerate()
                .try_for_each(|(t, tile)| body(&all, t * PLAN_TILE, tile))
        }
    }

    /// χ of every shell at `pts` into the `(nbasis, npts)` array `chi`
    /// (overwritten), parallel over tiles of points when large enough.
    pub fn eval_dense_values(
        &self,
        pts: &[[f64; 3]],
        chi: &mut Array2<f64>,
    ) -> Result<(), GtoEvalError> {
        let npts = pts.len();
        assert_eq!(chi.dim(), (self.nbf, npts), "chi must be (nbasis, npts)");
        let chi = chi.as_slice_mut().expect("chi must be in standard layout");
        let chi_addr = chi.as_mut_ptr() as usize;
        self.for_each_tile(pts, |all, g0, tile| {
            self.eval_values(all, tile, |k, g, v| {
                let row0 = self.offset(all[k] as usize);
                for (i, &x) in v.iter().enumerate() {
                    // SAFETY: `row0 + i < nbasis`, `g0 + g < npts`; column
                    // `g0 + g` belongs to this tile alone.
                    unsafe {
                        *(chi_addr as *mut f64).add((row0 + i) * npts + g0 + g) = x;
                    }
                }
            })
        })
    }
}

// ---------------------------------------------------------------------------
// Rigorous distance screens (shared by the XC batches and COSX)
// ---------------------------------------------------------------------------

/// Largest sum of `|coefficient|` over the terms of any angular polynomial `A` of
/// [`eval_shell_and_grad`] at each `l`, pure or Cartesian. Each monomial of
/// degree `k` is at most `r^k` in size, so `|A| <= K r^l`. Read off the code; the
/// largest are pure `d` `m=0` (2), pure `f` `m=0` (4), pure `g` `m=-2` (8.94).
const ANGULAR_VALUE_BOUND: [f64; 5] = [1.0, 1.0, 2.0, 4.0, 9.0];
/// The same for each `∂A/∂x_i`, so `|∂A| <= K r^(l-1)`. The largest are Cartesian
/// `xx` and pure `d` `m=0` (2), pure `f` `m=0` in `∂z` (6), pure `g` `m=0` in `∂z`
/// (16).
const ANGULAR_GRAD_BOUND: [f64; 5] = [0.0, 1.0, 2.0, 6.0, 16.0];
/// [`shell_screen_radius`] aims this far below the threshold. It has to exceed
/// the rounding of the evaluator against the exact bound, a relative `1e-11` at
/// most: `exp` is within an ulp, `r²` is off by 3u, which moves `exp(-a r²)` by at
/// most `745 * 3u` before it underflows, and a shell of fewer than a thousand
/// primitives adds under `1e-12`.
pub const SCREEN_RADIUS_MARGIN: f64 = 1e-6;
/// Takes the rounding of the box distance and of `r²` out of the comparison.
pub const SCREEN_DIST2_MARGIN: f64 = 1e-12;
/// Below this a term of the evaluator can lose all its precision to underflow.
const SCREEN_MIN_THRESH: f64 = 1e-290;

/// `[Σ T, Σ a T, Σ a² T]` with `T = |c N| e^(-a r²)` over `terms = (a, |c N|)`.
/// `e` is clamped at the smallest normal so that an underflow cannot make a
/// bound less than the true value.
#[inline]
fn radial_bound_sums(terms: impl Iterator<Item = (f64, f64)>, r: f64) -> [f64; 3] {
    let mut s = [0.0_f64; 3];
    for (a, acn) in terms {
        let t = acn * (-a * r * r).exp().max(f64::MIN_POSITIVE);
        s[0] += t;
        s[1] += a * t;
        s[2] += a * a * t;
    }
    s
}

/// `(a, |c|·N)` of every primitive of `sh`, zero coefficients included.
fn located_bound_terms<'a>(sh: &'a LocatedShell) -> impl Iterator<Item = (f64, f64)> + 'a {
    sh.exponents
        .iter()
        .zip(sh.coefficients)
        .map(move |(&a, &c)| (a, c.abs() * prim_norm(a, sh.l)))
}

/// Upper bound at distance `r` on every `|χ|` of a shell of angular momentum
/// `l` whose radial sums ([`radial_bound_sums`]) are `[rad, ..]`: `K_v r^l R`.
fn value_bound(l: i32, [rad, _, _]: [f64; 3], r: f64) -> f64 {
    ANGULAR_VALUE_BOUND[l as usize] * r.powi(l) * rad
}

/// Upper bound at distance `r` on `|χ|` and `|∂χ|`.
///
/// With `R = Σ|c N e^(-a r²)|` and `D = Σ|c N a e^(-a r²)|`, `χ = rad A` and
/// `∂_iχ = 2 drad d_i A + rad ∂_iA` give `|χ| <= K_v r^l R` and
/// `|∂_iχ| <= 2 K_v r^(l+1) D + K_g r^(l-1) R`.
fn value_grad_bound(l: i32, [rad, drad, _]: [f64; 3], r: f64) -> f64 {
    let lu = l as usize;
    let rl = r.powi(l);
    let value = ANGULAR_VALUE_BOUND[lu] * rl * rad;
    let lower = if lu > 0 {
        ANGULAR_GRAD_BOUND[lu] * r.powi(l - 1) * rad
    } else {
        0.0
    };
    value.max(2.0 * ANGULAR_VALUE_BOUND[lu] * rl * r * drad + lower)
}

/// Upper bound at distance `r` on `|χ|`, `|∂χ|` AND every `|∂_i∂_jχ|` — the
/// AO-Hessian twin of [`value_grad_bound`], for the XC nuclear gradient,
/// which contracts `∂²χ` and so cannot screen on value + gradient alone (a
/// tight shell's Hessian outruns its gradient by `~2 a r` in the tail).
///
/// With `D2 = Σ|c N a² e^(-a r²)|`, `∂_i∂_jχ = 4 rad'' d_i d_j A + 2 rad' δ_ij A
/// + 2 rad' (d_i ∂_jA + d_j ∂_iA) + rad ∂_i∂_jA` gives
/// `|∂²χ| <= 4 K_v r^(l+2) D2 + 2 K_v r^l D + 4 K_g r^l D + K_h r^(l-2) R`.
/// `K_h = l(l-1) K_v`: a degree-`l` monomial's second derivative carries a
/// factor of at most `l(l-1)` and degree `l-2`, so `Σ|coef|` times that bounds
/// every second derivative of the angular polynomial.
fn hess_bound(l: i32, sums: [f64; 3], r: f64) -> f64 {
    let [rad, drad, d2rad] = sums;
    let lu = l as usize;
    let kv = ANGULAR_VALUE_BOUND[lu];
    let kg = ANGULAR_GRAD_BOUND[lu];
    let kh = (lu * lu.saturating_sub(1)) as f64 * kv;
    let rl = r.powi(l);
    let hess_low = if lu >= 2 {
        kh * r.powi(l - 2) * rad
    } else {
        0.0
    };
    let hess =
        4.0 * kv * rl * r * r * d2rad + 2.0 * kv * rl * drad + 4.0 * kg * rl * drad + hess_low;
    value_grad_bound(l, sums, r).max(hess)
}

/// True when the bounds above apply to a shell: `0 <= l <= 4` and every
/// exponent finite and positive, every coefficient finite.
fn bound_applies(l: i32, mut terms: impl Iterator<Item = (f64, f64)>) -> bool {
    (0..=4).contains(&l) && terms.all(|(a, acn)| a.is_finite() && a > 0.0 && acn.is_finite())
}

/// The value bound at `d` when it holds for every distance `>= d` too, else
/// `INFINITY`. Each term `r^l e^(-a r²)` decreases for `r >= √(l / 2a)`, so
/// from `√(l / 2 a_min)` outward the bound does.
fn value_bound_beyond(l: i32, terms: impl Iterator<Item = (f64, f64)> + Clone, d: f64) -> f64 {
    if !bound_applies(l, terms.clone()) {
        return f64::INFINITY;
    }
    let a_min = terms.clone().map(|(a, _)| a).fold(f64::INFINITY, f64::min);
    if !(d >= (f64::from(l) / (2.0 * a_min)).sqrt()) {
        return f64::INFINITY;
    }
    value_bound(l, radial_bound_sums(terms, d), d)
}

/// A distance beyond which no value or gradient component of `sh`, as
/// [`eval_shell_and_grad`] computes it, exceeds `thresh`. `INFINITY` says
/// nothing is known, so the shell is always evaluated.
///
/// Every term of [`value_grad_bound`] is `r^k e^(-a r²)` with `k <= l + 1`, which
/// decreases for `r >= √(k / 2a)`. So from `√((l+1) / 2 a_min)` outward the bound
/// decreases, and a radius at which it is below the target holds for all larger
/// distances. Below that floor it may still rise, which is why the search never
/// goes there.
pub fn shell_screen_radius(sh: &LocatedShell, thresh: f64) -> f64 {
    screen_radius_with(sh, thresh, 1, value_grad_bound)
}

/// [`shell_screen_radius`] for [`hess_bound`]: beyond it no value, gradient
/// or Hessian component exceeds `thresh`. Its terms reach `r^(l+2)`, hence
/// the `l + 2` monotonicity floor.
pub fn shell_screen_radius_hess(sh: &LocatedShell, thresh: f64) -> f64 {
    screen_radius_with(sh, thresh, 2, hess_bound)
}

/// The radius search shared by the value/gradient and Hessian bounds: `extra`
/// is the largest power of `r` above `l` among the bound's terms.
fn screen_radius_with(
    sh: &LocatedShell,
    thresh: f64,
    extra: i32,
    bound: fn(i32, [f64; 3], f64) -> f64,
) -> f64 {
    let valid = (0..=4).contains(&sh.l)
        && thresh >= SCREEN_MIN_THRESH
        && thresh.is_finite()
        && sh.exponents.iter().all(|a| a.is_finite() && *a > 0.0)
        && sh.coefficients.iter().all(|c| c.is_finite());
    if !valid {
        return f64::INFINITY;
    }
    let at = |r: f64| bound(sh.l, radial_bound_sums(located_bound_terms(sh), r), r);
    let target = thresh * (1.0 - SCREEN_RADIUS_MARGIN);
    let a_min = sh.exponents.iter().copied().fold(f64::INFINITY, f64::min);
    let floor = (f64::from(sh.l + extra) / (2.0 * a_min)).sqrt();
    if at(floor) <= target {
        return floor;
    }
    let (mut lo, mut hi) = (floor, floor * 2.0);
    while at(hi) > target {
        (lo, hi) = (hi, hi * 2.0);
        if !hi.is_finite() || hi > 1e9 {
            return f64::INFINITY;
        }
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if at(mid) <= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// Bounding box of `pts`. NaN coordinates are ignored, as `f64::max` ignores them
/// in the screening value.
pub fn points_box(pts: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in pts {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    (lo, hi)
}

/// Squared distance from `center` to the box `(lo, hi)` (0 inside it).
fn box_dist2(center: [f64; 3], (lo, hi): ([f64; 3], [f64; 3])) -> f64 {
    let mut d2 = 0.0_f64;
    for a in 0..3 {
        let e = (lo[a] - center[a]).max(center[a] - hi[a]).max(0.0);
        d2 += e * e;
    }
    d2
}

/// False when `center` is further from the box `(lo, hi)` than a screening
/// radius (`radius2` squared), i.e. when the shell provably fails the screen
/// on every point inside the box.
pub fn within_screen_radius(center: [f64; 3], radius2: f64, bx: ([f64; 3], [f64; 3])) -> bool {
    let d2 = box_dist2(center, bx);
    // Written as `!(d2 > r)` so a NaN distance keeps the shell (it is then
    // evaluated), as the screen always did.
    !(d2 > radius2 * (1.0 + SCREEN_DIST2_MARGIN))
}

/// A 3D Cartesian grid specification for volumetric data.
///
/// Point `(ix, iy, iz)` lies at `origin + ix*step_x + iy*step_y + iz*step_z`.
/// [`eval_basis_on_grid`] reads only the diagonal steps (`step_x[0]`,
/// `step_y[1]`, `step_z[2]`), so it assumes axis-aligned step vectors.
#[derive(Debug, Clone)]
pub struct GridSpec {
    /// Position of grid point `(0, 0, 0)`, Bohr.
    pub origin: [f64; 3],
    /// Number of points along the first axis.
    pub n_x: usize,
    /// Number of points along the second axis.
    pub n_y: usize,
    /// Number of points along the third axis.
    pub n_z: usize,
    /// Step vector between consecutive points along the first axis, Bohr.
    pub step_x: [f64; 3],
    /// Step vector between consecutive points along the second axis, Bohr.
    pub step_y: [f64; 3],
    /// Step vector between consecutive points along the third axis, Bohr.
    pub step_z: [f64; 3],
}

impl GridSpec {
    /// Constructs a uniform orthogonal grid tightly bounding the molecule plus a margin.
    pub fn bounding_box(mol: &Molecule, margin_bohr: f64, spacing_bohr: f64) -> Self {
        let mut min = [f64::MAX; 3];
        let mut max = [f64::MIN; 3];

        for atom in &mol.atoms {
            let coords = [atom.x, atom.y, atom.zpos];
            for i in 0..3 {
                if coords[i] < min[i] {
                    min[i] = coords[i];
                }
                if coords[i] > max[i] {
                    max[i] = coords[i];
                }
            }
        }

        let origin = [
            min[0] - margin_bohr,
            min[1] - margin_bohr,
            min[2] - margin_bohr,
        ];

        let lengths = [
            (max[0] - min[0]) + 2.0 * margin_bohr,
            (max[1] - min[1]) + 2.0 * margin_bohr,
            (max[2] - min[2]) + 2.0 * margin_bohr,
        ];

        let n_x = (lengths[0] / spacing_bohr).ceil() as usize;
        let n_y = (lengths[1] / spacing_bohr).ceil() as usize;
        let n_z = (lengths[2] / spacing_bohr).ceil() as usize;

        GridSpec {
            origin,
            n_x,
            n_y,
            n_z,
            step_x: [spacing_bohr, 0.0, 0.0],
            step_y: [0.0, spacing_bohr, 0.0],
            step_z: [0.0, 0.0, spacing_bohr],
        }
    }
}

/// Below this many grid points, run the serial loop directly — avoids
/// rayon/scratch-buffer overhead for small cube grids (mirrors the
/// `PAR_*_THRESHOLD` convention used across ferric-integrals/ferric-scf).
const PAR_GRID_POINT_THRESHOLD: usize = 512;

/// Evaluate all basis functions on every grid point.
///
/// Returns `Array2` of shape `(nbasis, n_x*n_y*n_z)` where rows are basis functions
/// and columns are grid points in (ix, iy, iz) row-major order matching `export_cube`.
///
/// Memory: `nbasis × n_grid × 8` bytes. For a 50³ grid + 100 basis functions ≈ 100 MB.
/// Caller should keep this in mind for large systems / fine grids.
pub fn eval_basis_on_grid(
    mol: &Molecule,
    bs: &BasisSet,
    grid: &GridSpec,
) -> Result<Array2<f64>, GtoEvalError> {
    let shells = collect_shells(mol, bs)?;
    let nbf: usize = shells.iter().map(|s| num_functions(s.l, s.pure)).sum();
    let npts = grid.n_x * grid.n_y * grid.n_z;

    let peak = nbf.saturating_mul(npts).saturating_mul(8);
    ferric_core::memory::check_alloc(
        &format!(
            "cube AO-on-grid (nbf={nbf}, npts={npts} = {}×{}×{})",
            grid.n_x, grid.n_y, grid.n_z
        ),
        peak,
        ferric_core::memory::resolve_budget_bytes(None),
    )
    .map_err(|e| GtoEvalError::OutOfBudget(e.to_string()))?;

    let mut chi = Array2::<f64>::zeros((nbf, npts));

    let hx = grid.step_x[0];
    let hy = grid.step_y[1];
    let hz = grid.step_z[2];

    let shell_offsets: Vec<usize> = {
        let mut off = 0usize;
        shells
            .iter()
            .map(|sh| {
                let o = off;
                off += num_functions(sh.l, sh.pure);
                o
            })
            .collect()
    };

    if npts < PAR_GRID_POINT_THRESHOLD {
        let mut shell_buf = [0.0f64; MAX_SHELL_FUNCTIONS];
        for ix in 0..grid.n_x {
            let x = grid.origin[0] + ix as f64 * hx;
            for iy in 0..grid.n_y {
                let y = grid.origin[1] + iy as f64 * hy;
                for iz in 0..grid.n_z {
                    let z = grid.origin[2] + iz as f64 * hz;
                    let g = grid_index(grid, ix, iy, iz);
                    eval_point_into(
                        &shells,
                        &shell_offsets,
                        x,
                        y,
                        z,
                        &mut shell_buf,
                        |row, v| {
                            chi[(row, g)] = v;
                        },
                    )?;
                }
            }
        }
        return Ok(chi);
    }

    use rayon::prelude::*;
    let chi_ptr = chi.as_mut_ptr() as usize;
    let stride = npts;
    let n_y = grid.n_y;
    let n_z = grid.n_z;
    let (ox, oy, oz) = (grid.origin[0], grid.origin[1], grid.origin[2]);

    (0..npts).into_par_iter().try_for_each_init(
        || [0.0f64; MAX_SHELL_FUNCTIONS],
        |shell_buf, g| -> Result<(), GtoEvalError> {
            let ix = g / (n_y * n_z);
            let rem = g % (n_y * n_z);
            let iy = rem / n_z;
            let iz = rem % n_z;
            let x = ox + ix as f64 * hx;
            let y = oy + iy as f64 * hy;
            let z = oz + iz as f64 * hz;
            eval_point_into(&shells, &shell_offsets, x, y, z, shell_buf, |row, v| {
                let base = chi_ptr as *mut f64;
                unsafe {
                    *base.add(row * stride + g) = v;
                }
            })
        },
    )?;
    Ok(chi)
}

/// Evaluate every shell at one grid point `(x, y, z)` and hand each computed
/// AO value to `write(row, value)`.
#[inline]
fn eval_point_into(
    shells: &[LocatedShell],
    shell_offsets: &[usize],
    x: f64,
    y: f64,
    z: f64,
    shell_buf: &mut [f64; MAX_SHELL_FUNCTIONS],
    mut write: impl FnMut(usize, f64),
) -> Result<(), GtoEvalError> {
    for (sh, &row_offset) in shells.iter().zip(shell_offsets) {
        let buf = shell_slot(shell_buf, sh.l, num_functions(sh.l, sh.pure))?;
        let dx = x - sh.center[0];
        let dy = y - sh.center[1];
        let dz = z - sh.center[2];
        eval_shell(sh, dx, dy, dz, buf)?;
        for (i, &v) in buf.iter().enumerate() {
            write(row_offset + i, v);
        }
    }
    Ok(())
}

/// Index from (ix, iy, iz) to flat grid offset (matches cube row-major order).
pub fn grid_index(grid: &GridSpec, ix: usize, iy: usize, iz: usize) -> usize {
    (ix * grid.n_y + iy) * grid.n_z + iz
}

#[cfg(test)]
mod plan_tests {
    //! [`AoEvalPlan`] against the per-point evaluators as they were before the
    //! plan existed: the radial parts below are verbatim copies of the
    //! original `radial` / `radial_and_d` / `radial_and_d_d2` (normalization
    //! formed per primitive per point, every primitive evaluated), feeding the
    //! unchanged angular code. Agreement is required BITWISE, route by route
    //! (the value, value+gradient and Hessian routes have their own angular
    //! code and already differed from each other in the last bits).
    use super::*;

    fn legacy_norm(a: f64, l: i32) -> f64 {
        let pi = std::f64::consts::PI;
        let dbl_fact: f64 = match l {
            0 | 1 => 1.0,
            2 => 3.0,
            3 => 15.0,
            4 => 105.0,
            _ => 1.0,
        };
        (2.0 * a / pi).powf(0.75) * (4.0 * a).powi(l).sqrt() / dbl_fact.sqrt()
    }

    fn legacy_radial(sh: &LocatedShell, r2: f64) -> [f64; 3] {
        let (mut rad, mut drad, mut d2rad) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (a, c) in sh.exponents.iter().zip(sh.coefficients.iter()) {
            let n = legacy_norm(*a, sh.l);
            let e = (-a * r2).exp();
            rad += c * n * e;
            drad += -c * n * a * e;
            d2rad += c * n * a * a * e;
        }
        [rad, drad, d2rad]
    }

    /// Bits of every route's output at one point.
    #[derive(Debug, PartialEq)]
    struct Routes {
        value: Vec<u64>,
        grad: Vec<u64>,
        hess: Vec<u64>,
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn pack_grad(v: &[f64], g: &[[f64; 15]; 3]) -> Vec<u64> {
        let n = v.len();
        let mut out = bits(v);
        for row in g {
            out.extend(bits(&row[..n]));
        }
        out
    }

    fn pack_hess(v: &[f64], g: &[[f64; 15]; 3], h: &[[f64; 15]; 9]) -> Vec<u64> {
        let n = v.len();
        let mut out = pack_grad(v, g);
        for row in h {
            out.extend(bits(&row[..n]));
        }
        out
    }

    fn legacy(sh: &LocatedShell, p: [f64; 3]) -> Routes {
        let d = [
            p[0] - sh.center[0],
            p[1] - sh.center[1],
            p[2] - sh.center[2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r = legacy_radial(sh, r2);
        let n = num_functions(sh.l, sh.pure);
        let mut v = vec![0.0; n];
        let mut g = [[0.0; 15]; 3];
        let mut h = [[0.0; 15]; 9];
        shell_values(sh.l, sh.pure, r[0], d[0], d[1], d[2], &mut v).unwrap();
        let value = bits(&v);
        shell_values_and_grad(sh.l, sh.pure, [r[0], r[1]], d, &mut v, &mut g).unwrap();
        let grad = pack_grad(&v, &g);
        shell_values_grad_hess(sh.l, sh.pure, r, d, &mut v, &mut g, &mut h).unwrap();
        let hess = pack_hess(&v, &g, &h);
        Routes { value, grad, hess }
    }

    /// The public per-point evaluators (which now form [`PrimTerm`]s too).
    fn per_point(sh: &LocatedShell, p: [f64; 3]) -> Routes {
        let d = [
            p[0] - sh.center[0],
            p[1] - sh.center[1],
            p[2] - sh.center[2],
        ];
        let n = num_functions(sh.l, sh.pure);
        let mut v = vec![0.0; n];
        let mut g = [[0.0; 15]; 3];
        let mut h = [[0.0; 15]; 9];
        eval_shell(sh, d[0], d[1], d[2], &mut v).unwrap();
        let value = bits(&v);
        eval_shell_and_grad(sh, d[0], d[1], d[2], &mut v, &mut g).unwrap();
        let grad = pack_grad(&v, &g);
        eval_shell_grad_hess(sh, d[0], d[1], d[2], &mut v, &mut g, &mut h).unwrap();
        let hess = pack_hess(&v, &g, &h);
        Routes { value, grad, hess }
    }

    /// Water + a carbon atom + a far neon in cc-pVTZ (general contraction:
    /// the s and p columns share one exponent list each; s-f).
    fn fixture() -> (Molecule, BasisSet) {
        let mol = Molecule::parse_xyz(
            "5\n\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\nC 1.9 -0.3 0.4\nNe -6.0 2.0 1.0\n",
            0,
            1,
        )
        .unwrap();
        (mol, ferric_core::basis::bundled("cc-pvtz").unwrap())
    }

    /// The fixture's shells plus Cartesian d/f/g, pure d/f/g on the carbon
    /// (its d exponents), so every `(l, pure)` arm with `l <= 4` is covered.
    fn all_kind_shells<'a>(mol: &Molecule, bs: &'a BasisSet) -> Vec<LocatedShell<'a>> {
        let mut shells = collect_shells(mol, bs).unwrap();
        let c_d = shells
            .iter()
            .find(|s| s.l == 2 && s.center[0] > 1.0)
            .unwrap()
            .clone();
        for (l, pure) in [
            (2, false),
            (3, false),
            (4, false),
            (4, true),
            (3, true),
            (2, true),
        ] {
            shells.push(LocatedShell {
                l,
                pure,
                ..c_d.clone()
            });
        }
        shells
    }

    fn points() -> Vec<[f64; 3]> {
        // Deterministic LCG points near the nuclei and in the tails, plus two
        // exactly on nuclei (r = 0).
        let mut s = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut pts: Vec<[f64; 3]> = (0..300)
            .map(|i| {
                let scale = [0.3, 2.0, 8.0][i % 3];
                [
                    (next() - 0.5) * scale + 1.0,
                    (next() - 0.5) * scale,
                    (next() - 0.5) * scale,
                ]
            })
            .collect();
        pts.push([0.0, 0.0, 0.12]);
        pts.push([1.9, -0.3, 0.4]);
        pts
    }

    #[test]
    fn plan_is_bit_identical_to_the_legacy_per_point_evaluator() {
        let (mol, bs) = fixture();
        let shells = all_kind_shells(&mol, &bs);
        for (l, pure) in [
            (0, false),
            (1, false),
            (2, true),
            (3, true),
            (4, true),
            (2, false),
            (3, false),
            (4, false),
        ] {
            assert!(
                shells.iter().any(|s| s.l == l && s.pure == pure),
                "fixture lacks l={l} pure={pure}"
            );
        }
        let plan = AoEvalPlan::new(&shells);
        // The general contraction is actually shared, and zero coefficients
        // exist to drop (the two things the plan changes).
        let (naive, shared) = plan.exponentials_per_point();
        assert!(
            shared < naive,
            "no exponent list shared: {naive} vs {shared}"
        );
        assert!(shells.iter().any(|s| s.coefficients.contains(&0.0)));

        let pts = points();
        let n = shells.len() as u32;
        // An active subset in a scrambled order, and the full list.
        let subset: Vec<u32> = (0..n).rev().filter(|s| s % 3 != 1).collect();
        for active in [plan.all_shells(), subset] {
            let na = active.len();
            let mut value: Vec<Vec<Vec<u64>>> = vec![Vec::new(); na];
            let mut grad: Vec<Vec<Vec<u64>>> = vec![Vec::new(); na];
            let mut hess: Vec<Vec<Vec<u64>>> = vec![Vec::new(); na];
            plan.eval_values(&active, &pts, |k, g, v| {
                assert_eq!(value[k].len(), g, "points arrive in order per shell");
                value[k].push(bits(v));
            })
            .unwrap();
            plan.eval_values_and_grad(&active, &pts, |k, _, v, gr| grad[k].push(pack_grad(v, gr)))
                .unwrap();
            plan.eval_values_grad_hess(&active, &pts, |k, _, v, gr, hs| {
                hess[k].push(pack_hess(v, gr, hs))
            })
            .unwrap();
            for (k, &s) in active.iter().enumerate() {
                let sh = &shells[s as usize];
                assert_eq!(value[k].len(), pts.len());
                for (g, p) in pts.iter().enumerate() {
                    let want = legacy(sh, *p);
                    let ctx = format!("shell {s} (l={}, pure={}) point {g}", sh.l, sh.pure);
                    let got = Routes {
                        value: value[k][g].clone(),
                        grad: grad[k][g].clone(),
                        hess: hess[k][g].clone(),
                    };
                    assert_eq!(got, want, "plan vs legacy, {ctx}");
                    assert_eq!(per_point(sh, *p), want, "per-point vs legacy, {ctx}");
                }
            }
        }
    }

    #[test]
    fn dense_evaluators_are_bit_identical_to_the_legacy_per_point_evaluator() {
        let (mol, bs) = fixture();
        let shells = collect_shells(&mol, &bs).unwrap();
        let nbf = nbasis(&mol, &bs).unwrap();
        // Enough points for the parallel tile path (npts·nbf >= 50 000) and
        // for several tiles.
        let mut pts = points();
        while pts.len() * nbf < 60_000 || pts.len() < 3 * PLAN_TILE {
            let more: Vec<[f64; 3]> = pts
                .iter()
                .map(|p| [p[0] + 0.37, p[1], p[2] - 0.21])
                .collect();
            pts.extend(more);
        }
        for pts in [&pts[..7], &pts[..]] {
            let chi = eval_basis_on_points(&mol, &bs, pts).unwrap();
            let (chi1, dchi1) = eval_basis_and_grad_on_points_unchecked(&shells, nbf, pts).unwrap();
            let (chi2, dchi2, ddchi2) =
                eval_basis_grad_hess_on_points_unchecked(&shells, nbf, pts).unwrap();
            let mut row0 = 0;
            for sh in &shells {
                let nf = num_functions(sh.l, sh.pure);
                for (g, p) in pts.iter().enumerate() {
                    let want = legacy(sh, *p);
                    let rows = row0..row0 + nf;
                    let v: Vec<f64> = rows.clone().map(|r| chi[(r, g)]).collect();
                    let mut v1 = Vec::new();
                    let mut g1 = [[0.0; 15]; 3];
                    let mut v2 = Vec::new();
                    let mut g2 = [[0.0; 15]; 3];
                    let mut h2 = [[0.0; 15]; 9];
                    for (i, r) in rows.enumerate() {
                        v1.push(chi1[(r, g)]);
                        v2.push(chi2[(r, g)]);
                        for a in 0..3 {
                            g1[a][i] = dchi1[(a, r, g)];
                            g2[a][i] = dchi2[(a, r, g)];
                            for b in 0..3 {
                                h2[3 * a + b][i] = ddchi2[(a, b, r, g)];
                            }
                        }
                    }
                    let got = Routes {
                        value: bits(&v),
                        grad: pack_grad(&v1, &g1),
                        hess: pack_hess(&v2, &g2, &h2),
                    };
                    assert_eq!(got, want, "dense vs legacy, l={} point {g}", sh.l);
                }
                row0 += nf;
            }
        }
    }

    /// The value screen keeps every shell that reaches `thresh` anywhere on
    /// the points, and drops some on a spread-out fixture (reachability).
    #[test]
    fn value_screen_never_drops_a_shell_that_reaches_the_threshold() {
        let (mol, bs) = fixture();
        let shells = all_kind_shells(&mol, &bs);
        let plan = AoEvalPlan::new(&shells);
        let pts = points();
        let mut dropped_any = false;
        for chunk in pts.chunks(16) {
            for (thresh, scale) in [(1e-10, 1.0), (1e-6, 3.0), (1e-3, 0.5)] {
                let kept = plan.screen_values(chunk, scale, thresh);
                dropped_any |= kept.len() < shells.len();
                let mut maxv = vec![0.0_f64; shells.len()];
                plan.eval_values(&plan.all_shells(), chunk, |k, _, v| {
                    for x in v {
                        maxv[k] = maxv[k].max((scale * x).abs());
                    }
                })
                .unwrap();
                for (s, m) in maxv.iter().enumerate() {
                    if *m >= thresh {
                        assert!(
                            kept.contains(&(s as u32)),
                            "shell {s} reaches {m} >= {thresh} but was screened"
                        );
                    }
                }
            }
        }
        assert!(
            dropped_any,
            "the screen never dropped a shell: the test cannot fail"
        );
        // Trivial limit: thresh <= 0 keeps everything.
        assert_eq!(plan.screen_values(&pts, 1.0, 0.0), plan.all_shells());
    }
}
