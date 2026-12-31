//! PDEP Sternheimer response: independent-particle polarizability kernel.
//!
//! For a trial potential V (vector in the RI auxiliary basis), computes the
//! scalar χ(V, V; iω) = ⟨V|χ₀(iω)|V⟩ using the RI-MO Sternheimer equation.
//!
//! In the PDEP formalism all response is expressed via MO-basis B^P_ia
//! tensors — no AO-space Fock rebuild is needed at this level.

use crate::channel::RpaChannel;
use ferric_core::blas_ffi::dsyrk_;
use ferric_tensors::grid::Grid;
use ndarray::{Array1, Array2, ArrayView2, Axis, Zip};

/// Rows (and columns) of one tile of the tiled SYRK
/// ([`syrk_upper_accumulate`]): a multiple of the OpenBLAS DGEMM register
/// tiles, so every tile edge is an edge the one-call SYRK's kernels also
/// see. A constant: a shape `m ≤ SYRK_TILE` is the one-call SYRK itself.
pub const SYRK_TILE: usize = 256;

/// `c ← A·Aᵀ + beta·c` on the upper triangle of the row-major `(m, m)` `c`
/// (the lower triangle is not touched), `a` row-major `(m, k)` with unit
/// column stride (its row stride, at least `k`, is the BLAS leading
/// dimension): ONE `dsyrk` call. The reference [`syrk_upper_accumulate`]
/// keeps the bits of.
///
/// Reading row-major `(m, k)` as Fortran order gives a `(k, m)` matrix; its
/// `AᵀA` lower triangle (Fortran `'L'`) is the row-major upper triangle.
pub(crate) fn syrk_upper_one_call(a: ArrayView2<f64>, c: &mut Array2<f64>, beta: f64) {
    let (m, kdim, lda) = syrk_operand(a, c);
    if m == 0 {
        return;
    }
    if kdim == 0 {
        scale_upper(c, beta);
        return;
    }
    let (n_i32, k_i32, lda, ldc) = (m as i32, kdim as i32, lda as i32, m as i32);
    // SAFETY: `a` is row-major with unit column stride and row stride
    // `lda >= kdim` (checked by `syrk_operand`), so BLAS's column-major
    // `kdim × m` view addresses exactly `a`'s elements; `c` is `(m, m)`
    // contiguous (checked) and does not alias `a`.
    unsafe {
        #[allow(clippy::manual_c_str_literals)]
        dsyrk_(
            b"L\0".as_ptr(),
            b"T\0".as_ptr(),
            &n_i32,
            &k_i32,
            &1.0,
            a.as_ptr(),
            &lda,
            &beta,
            c.as_mut_ptr(),
            &ldc,
        );
    }
}

/// `(m, k, lda)` of a SYRK operand, after checking the layouts both SYRK
/// paths rely on.
fn syrk_operand(a: ArrayView2<f64>, c: &Array2<f64>) -> (usize, usize, usize) {
    let (m, kdim) = a.dim();
    assert_eq!(c.shape(), &[m, m], "syrk: output buffer shape mismatch");
    assert!(c.is_standard_layout(), "syrk: output must be contiguous");
    let strides = a.strides();
    assert!(
        (strides[1] == 1 || kdim <= 1) && (m <= 1 || strides[0] >= kdim as isize),
        "syrk: input must be row-major with unit column stride"
    );
    let lda = if m <= 1 {
        kdim.max(1)
    } else {
        strides[0] as usize
    };
    (m, kdim, lda.max(1))
}

/// `c ← beta·c` on the upper triangle (the `k = 0` SYRK).
fn scale_upper(c: &mut Array2<f64>, beta: f64) {
    let m = c.nrows();
    for i in 0..m {
        for j in i..m {
            c[(i, j)] = if beta == 0.0 { 0.0 } else { beta * c[(i, j)] };
        }
    }
}

/// A raw `(m, m)` output shared by the tile tasks, each of which writes a
/// disjoint block.
#[derive(Clone, Copy)]
struct TileOut(*mut f64);
// SAFETY: the tile tasks write pairwise disjoint blocks of the buffer.
unsafe impl Send for TileOut {}
unsafe impl Sync for TileOut {}
impl TileOut {
    /// The buffer at element `off` (a method, so closures capture the
    /// whole `Sync` wrapper rather than its raw-pointer field).
    fn at(self, off: usize) -> *mut f64 {
        // SAFETY: callers pass offsets inside the `m×m` buffer.
        unsafe { self.0.add(off) }
    }
}

/// The columns of `A` one BLAS call of [`syrk_upper_accumulate`] sums over.
/// Panels of whole blocks therefore add up to the bits of one SYRK over all
/// columns, at any memory budget; the panel widths of the frequency loops are
/// rounded to it.
pub const SYRK_SUM_BLOCK: usize = 256;

/// `c ← A·Aᵀ + beta·c` on the upper triangle of `c`, summed in blocks of
/// [`SYRK_SUM_BLOCK`] columns of `A` counted from its first, each as
/// `syrk_upper_one_call`, cut into fixed [`SYRK_TILE`]-square tiles that
/// run as parallel tasks (one `dsyrk` per diagonal tile, one `dgemm` per
/// tile above it), so a pool wider than the frequency count has work.
///
/// The tiles depend on `m` alone (never the pool), BLAS runs at one thread
/// in each, and every element is the same `k`-ordered dot product through
/// the same OpenBLAS kernels as in the one-call SYRK of its block, so the
/// result is its bits (`tiled_syrk_is_the_one_call_bits`). Up to `SYRK_TILE`
/// rows it IS that call. Memory: none beyond `c`.
pub fn syrk_upper_accumulate(a: ArrayView2<f64>, c: &mut Array2<f64>, beta: f64) {
    use ferric_integrals::blas_threads::with_blas_threads;
    use rayon::prelude::*;
    let (m, kdim, lda) = syrk_operand(a, c);
    let sums = Grid::new(kdim, SYRK_SUM_BLOCK);
    if kdim == 0 {
        return syrk_upper_one_call(a, c, beta);
    }
    // `beta` scales `c` once, before the first block is added.
    let beta_of = |k0: usize| if k0 == 0 { beta } else { 1.0 };
    if m <= SYRK_TILE {
        for (k0, k1) in sums.blocks() {
            syrk_upper_one_call(a.slice(ndarray::s![.., k0..k1]), c, beta_of(k0));
        }
        return;
    }
    let nt = m.div_ceil(SYRK_TILE);
    let tiles: Vec<(usize, usize)> = (0..nt).flat_map(|i| (i..nt).map(move |j| (i, j))).collect();
    let out = TileOut(c.as_mut_ptr());
    let ap = a.as_ptr() as usize;
    let edge = |t: usize| (t * SYRK_TILE, ((t + 1) * SYRK_TILE).min(m));
    with_blas_threads(1, || {
        tiles.par_iter().for_each(|&(ti, tj)| {
            let (r0, r1) = edge(ti);
            let (s0, s1) = edge(tj);
            for (k0, k1) in sums.blocks() {
                // SAFETY: rows r0..r1 and s0..s1, columns k0..k1 of `a` lie inside it (`lda`
                // checked by `syrk_operand`); the block of `c` at rows r0..r1,
                // columns s0..s1 (row-major, leading dimension m) is written by
                // this task alone; `c` does not alias `a`.
                unsafe {
                    let a = ((ap as *const f64).add(k0), lda);
                    let c = (out.at(r0 * m + s0), m);
                    syrk_tile(a, c, ((r0, r1), (s0, s1)), k1 - k0, beta_of(k0));
                }
            }
        })
    });
}

/// `c ← A[rows] A[cols]ᵀ + beta·c` over `k` columns, one BLAS call: a SYRK (the
/// upper triangle) where `rows == cols`, else a GEMM.
///
/// # Safety
/// `a` is the first element of a row-major matrix of leading dimension `a.1`
/// that holds the rows `rows` and `cols` with `k` columns; `c` is the first
/// element of a block `(rows, cols)` of leading dimension `c.1`, which nothing
/// else reads or writes and which does not alias `a`.
unsafe fn syrk_tile(
    (a, lda): (*const f64, usize),
    (c, ldc): (*mut f64, usize),
    ((r0, r1), (s0, s1)): ((usize, usize), (usize, usize)),
    k: usize,
    beta: f64,
) {
    use ferric_core::blas_ffi::dgemm_;
    let (k, lda_i32, ldc) = (k as i32, lda as i32, ldc as i32);
    let (rows, cols) = ((r1 - r0) as i32, (s1 - s0) as i32);
    if r0 == s0 {
        // SAFETY: the caller's contract.
        #[allow(clippy::manual_c_str_literals)]
        unsafe {
            dsyrk_(
                b"L\0".as_ptr(),
                b"T\0".as_ptr(),
                &rows,
                &k,
                &1.0,
                a.add(r0 * lda),
                &lda_i32,
                &beta,
                c,
                &ldc,
            );
        }
        return;
    }
    // Fortran C(p, q) = c[r0+q][s0+p] = Σ_k a[s0+p][k]·a[r0+q][k]: the larger
    // index on M, as inside the one-call SYRK.
    // SAFETY: the caller's contract.
    #[allow(clippy::manual_c_str_literals)]
    unsafe {
        dgemm_(
            b"T\0".as_ptr(),
            b"N\0".as_ptr(),
            &cols,
            &rows,
            &k,
            &1.0,
            a.add(s0 * lda),
            &lda_i32,
            a.add(r0 * lda),
            &lda_i32,
            &beta,
            c,
            &ldc,
        );
    }
}

/// Copy the upper triangle of a row-major square matrix onto its lower one.
fn mirror_upper_to_lower(out: &mut Array2<f64>) {
    let m = out.nrows();
    for i in 0..m {
        for j in 0..i {
            out[(i, j)] = out[(j, i)];
        }
    }
}

/// `A·Aᵀ` for a row-major `(m, k)` `a`, full symmetric `(m, m)`
/// ([`syrk_upper_accumulate`] onto zeros, then mirrored).
pub(crate) fn syrk_aat(a: &Array2<f64>) -> Array2<f64> {
    let mut c = Array2::<f64>::zeros((a.nrows(), a.nrows()));
    syrk_aat_into(a, &mut c);
    c
}

/// Same as [`syrk_aat`], writing into a caller-provided `(m, m)` buffer instead
/// of allocating. Lets per-frequency callers reuse one output buffer across
/// many calls (see `dielectric_matrix_from_projection_into`).
pub(crate) fn syrk_aat_into(a: &Array2<f64>, c: &mut Array2<f64>) {
    syrk_upper_accumulate(a.view(), c, 0.0);
    mirror_upper_to_lower(c);
}

/// Same as [`syrk_aat_into`], but accumulates (`beta=1`) into the caller's
/// `(m, m)` buffer's upper triangle instead of overwriting it, and does not
/// mirror. Used by the nov-panelled dielectric assembly
/// ([`dielectric_matrix_from_projection_into_panelled`]) to sum
/// `Σ_panels rhs_scaled_panel · rhs_scaled_panelᵀ` across panels without
/// ever materializing the full `(m, nov)` scaled projection at once; the
/// caller zeroes or seeds `c` first and mirrors once after the last panel.
///
/// Takes a view (not `&Array2`) so a panel can be passed directly with no
/// copy: a full-width panel is a contiguous row-major sub-slice of the
/// caller's `(m, panel_width)` scratch, and a ragged final panel
/// (`w < panel_width`) is its column slice, whose row stride `panel_width`
/// is passed to BLAS as the leading dimension.
pub(crate) fn syrk_aat_accumulate_into(a: ArrayView2<f64>, c: &mut Array2<f64>) {
    syrk_upper_accumulate(a, c, 1.0);
}

/// Build the (nov,) array of per-(ia) scale factors s_ia = sqrt(4·e_ia / (ω²+e_ia²)).
///
/// Hoisted out of `dielectric_matrix` so callers iterating over many frequencies
/// can keep the dominant GEMM/SYRK costs in BLAS and avoid scalar work entirely.
///
/// The factor 4 = 2 (spin pairs) · 2 (occupation, closed-shell). For
/// open-shell U-RPA, build per-spin factors with prefactor 2 each via
/// [`build_scale_factors_with_prefactor`] and sum the two contributions.
#[inline]
pub fn build_scale_factors(eps_occ: &[f64], eps_vir: &[f64], omega: f64) -> Array1<f64> {
    build_scale_factors_with_prefactor(eps_occ, eps_vir, omega, 4.0)
}

/// Number of descents (adjacent order violations) in `v`.
///
/// Zero for a freshly diagonalized (sorted) set. A Boys/PNO-rotated set is
/// effectively a random permutation of the energies, so it has ~n/2 descents.
#[inline]
fn descent_count(v: &[f64]) -> usize {
    v.windows(2).filter(|w| w[0] > w[1] + 1e-12).count()
}

/// Heuristic used by the canonical-eigenvalue guard: are these energies
/// plausibly the diagonal of a Fock-DIAGONAL basis?
///
/// # Why not "sorted ascending"
///
/// A strict sortedness test would be WRONG — it conflates two
/// different properties:
///
/// * "came from a diagonalization" (⇒ sorted), and
/// * "the basis is Fock-diagonal" (⇒ the scalar `e_ia = eps_a − eps_i` is valid).
///
/// Only the second is what this function's callers actually require, and
/// sortedness is *not* necessary for it. evGW is the counterexample to a strict check: `ferric_gw::sigma::run_evgw` overlays self-consistent
/// quasiparticle energies onto the canonical set (`sigma.rs`, the single
/// `shifted_rhf.eps_alpha[mo_abs] = eps_qp[idx]` assignment — the MO
/// COEFFICIENTS are never touched, so the basis stays exactly canonical). A QP
/// correction can legitimately push a level past its neighbour: for H2O/cc-pVDZ
/// evGW@PBE the HOMO sinks from −0.3046 to −0.4293 Ha, crossing HOMO-1 at
/// −0.4567. The basis is still perfectly diagonal and the scalar denominator is
/// still exactly right — the set is simply not sorted.
///
/// # What this checks instead
///
/// The defect class the guard exists for (Boys/PNO-localized orbitals fed in as
/// if canonical — `screen.rs`, commit 17e994e; AO-Laplace, commit 3693d5d) does
/// not produce a *slightly* reordered set. A localizing rotation mixes orbitals
/// freely, so the resulting `diag(Cᵀ F C)` is essentially a random permutation
/// of the energy range, with ~n/2 descents. A physical level crossing displaces
/// a handful of levels and leaves a small number.
///
/// So: allow a few descents, reject wholesale scrambling. The threshold is
/// `max(1, n/4)` — comfortably above any realistic number of QP crossings
/// (evGW's `qp_mos` block is a handful of states) and far below the ~n/2 a
/// random permutation gives.
///
/// This remains a cheap, debug-grade tripwire, not a correctness proof: a
/// rotation among near-degenerate orbitals can preserve order and slip through.
/// Catching that would require checking the off-diagonal Fock norm directly,
/// which this function does not have the matrix to do.
#[inline]
fn is_plausibly_diagonal(v: &[f64]) -> bool {
    let allowed = std::cmp::max(1, v.len() / 4);
    descent_count(v) <= allowed
}

/// Build scale factors s_ia = sqrt(prefactor·e_ia / (ω²+e_ia²)).
///
/// Use `prefactor=4` for closed-shell (single B_ov), `prefactor=2` per spin
/// channel for open-shell (two B_ov tensors summed).
///
/// # INVARIANT: `eps_occ`/`eps_vir` MUST come from a Fock-DIAGONAL basis
///
/// `e_ia = eps_a − eps_i` is a per-pair SCALAR denominator. That form is valid
/// only when the orbitals are Fock EIGENVECTORS — for a rotated (localized,
/// PNO, semicanonical-pending) basis the Fock matrix is not diagonal and the
/// scalar silently discards the off-diagonal coupling.
///
/// Note this requires the basis to be DIAGONAL, not the energies to be SORTED.
/// Self-consistently updated quasiparticle energies (evGW) may cross and end up
/// out of ascending order while the underlying basis is still exactly canonical;
/// that is legitimate and the scalar denominator stays correct. See
/// `is_plausibly_diagonal` for how the guard below draws that distinction.
///
/// This is not hypothetical. `screen.rs` fed exactly this function per-orbital
/// energies taken as `diag(C_locᵀ F C_loc)` from Boys-localized orbitals; the
/// discarded coupling was 1.3–2.9% of the diagonal spread (`screen.rs`
/// semicanonicalizes to avoid it). The same defect class produces
/// a fully bogus locality result in the AO-Laplace path.
///
/// Every current caller passes canonical `rhf.eps_r()`-derived values, so this
/// is a LATENT trap rather than a live bug — hence a `debug_assert`-grade guard
/// rather than a hard error: it costs nothing in release, and it fires in tests
/// the moment someone wires a rotated basis in here.
///
/// If you legitimately need a rotated basis, SEMICANONICALIZE first
/// (re-diagonalize the occ and vir Fock blocks and rotate the coefficients to
/// match) exactly as `dlpno_rpa.rs` and `screen.rs` now do.
#[inline]
pub fn build_scale_factors_with_prefactor(
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    prefactor: f64,
) -> Array1<f64> {
    debug_assert!(
        is_plausibly_diagonal(eps_occ) && is_plausibly_diagonal(eps_vir),
        "build_scale_factors: eps_occ/eps_vir are heavily out of ascending \
         order, which means they are almost certainly NOT the diagonal of a \
         Fock-DIAGONAL basis but of a rotated (localized/PNO) one. The per-pair \
         scalar denominator e_ia = eps_a - eps_i is only valid in a \
         Fock-diagonal basis; for a rotated basis it silently drops the \
         off-diagonal coupling (see this function's docs, and screen.rs's \
         semicanonicalization). Semicanonicalize before calling. \
         NOTE: a few descents are allowed and expected — self-consistent QP \
         energies (evGW) legitimately cross while the basis stays canonical."
    );
    let nocc = eps_occ.len();
    let nvir = eps_vir.len();
    let omega2 = omega * omega;
    let mut s = Array1::<f64>::zeros(nocc * nvir);
    for (i, &eps_i) in eps_occ.iter().enumerate() {
        for (a, &eps_a) in eps_vir.iter().enumerate() {
            let e_ia = eps_a - eps_i;
            s[i * nvir + a] = (prefactor * e_ia / (omega2 + e_ia * e_ia)).sqrt();
        }
    }
    s
}

/// Compute ⟨V|χ₀(iω)|V⟩ for a single trial potential V.
///
/// Returns −2 Σ_{ia} (Σ_P V_P B^P_ia)² / (ε_a − ε_i + ω). This is ≤ 0.
pub fn chi_from_trial_potential(
    v: &Array1<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
) -> f64 {
    let nocc = eps_occ.len();
    let nvir = eps_vir.len();
    let nov = nocc * nvir;
    assert_eq!(b_ov.shape()[1], nov);

    // rhs_ia = Σ_P V_P B^P_ia  (shape: nov)
    let rhs = v.dot(b_ov); // shape (nov,)

    let mut chi = 0.0f64;
    for i in 0..nocc {
        for a in 0..nvir {
            let ia = i * nvir + a;
            let e_ia = eps_vir[a] - eps_occ[i];
            chi -= 2.0 * e_ia / (omega * omega + e_ia * e_ia) * rhs[ia] * rhs[ia];
        }
    }
    chi
}

/// Compute the dielectric matrix ε̃_αβ(iω) = δ_αβ − χ₀_αβ(iω) in a subspace.
///
/// Given trial potentials V of shape (naux, m) (columns = trial vecs),
/// stores positive 2 Σ_{ia} and adds 1 to diagonal to form I − χ₀.
/// Returns the m×m symmetric matrix with eigenvalues ≥ 1 for a physical system.
pub fn dielectric_matrix(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
) -> Array2<f64> {
    let scale = build_scale_factors(eps_occ, eps_vir, omega);
    dielectric_matrix_with_scale(v_mat, b_ov, &scale)
}

/// Same as `dielectric_matrix` but takes a precomputed scale-factor array.
///
/// Hot-path entry point for callers that evaluate the dielectric matrix at many
/// frequencies: scale factors depend only on (ω, ε_occ, ε_vir), not on `v_mat`
/// or `b_ov`, so they can be built once per (ω, orbital set).
pub fn dielectric_matrix_with_scale(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    scale: &Array1<f64>,
) -> Array2<f64> {
    assert_eq!(b_ov.shape()[1], scale.len());

    // PySCF: chi0 = 2·e_ov·f_ov/(ω²+e_ov²) with e_ov = e_occ−e_vir < 0, f_ov = 2
    //        = 4 · (-e_ia) / (ω²+e_ia²) — negative
    // Ferric stores +|χ₀| = 4·e_ia/(ω²+e_ia²) so that ε̃ = I − Π matches PySCF I − χ₀.
    //
    // The projection y = Vᵀ·B_ov (m × nov) is frequency-independent; the per-ω
    // work (scale + DSYRK) lives in dielectric_matrix_from_projection.
    let y = v_mat.t().dot(b_ov); // (m, nov), owned & contiguous row-major
    dielectric_matrix_from_projection(&y, scale)
}

/// Build ε̃(iω) from a *precomputed* projection `y = Vᵀ·B_ov` (m × nov).
///
/// The projection is frequency-independent, so callers that sweep many
/// frequencies (the RPA quadrature loop) compute `y` once and call this per ω
/// with only the ω-dependent `scale`. Bit-identical to
/// [`dielectric_matrix_with_scale`], which recomputes `y` each call.
pub fn dielectric_matrix_from_projection(y: &Array2<f64>, scale: &Array1<f64>) -> Array2<f64> {
    let m = y.shape()[0];
    let nov = scale.len();
    assert_eq!(y.shape()[1], nov);

    // rhs_scaled[α,ia] = y[α,ia] · sqrt(4·e_ia/(ω²+e_ia²)); χ = rhs·rhsᵀ via DSYRK.
    let mut rhs_scaled = y.clone();
    let scale_row = scale.view().insert_axis(Axis(0));
    Zip::from(&mut rhs_scaled)
        .and_broadcast(scale_row)
        .for_each(|x, &s| *x *= s);

    let mut eps_mat = syrk_aat(&rhs_scaled);
    for alpha in 0..m {
        eps_mat[(alpha, alpha)] += 1.0;
    }
    eps_mat
}

/// Same as [`dielectric_matrix_from_projection`], writing into caller-provided
/// `(m, nov)` and `(m, m)` scratch buffers instead of allocating a fresh
/// `y.clone()` + output on every call.
///
/// Exists because the RPA quadrature loop (`energy.rs::eval_eigenvalues_at_frequencies`)
/// calls this once per frequency inside a `rayon::par_iter` — allocating a full
/// `(naux, nov)` clone per call means up to `min(n_quad, active_threads)`
/// concurrent multi-GB clones, entirely unbounded by `[memory] budget_gb`
/// (measured: ~1.4 GB per clone at naux=2976/nov=61740, i.e. benzene
/// aug-cc-pVQZ). Reusing one `(rhs_scaled, out)` pair per rayon worker via
/// `map_init` (already the pattern in `dielectric_matrix_laplace_into`) caps
/// this at one buffer pair per THREAD instead of per FREQUENCY.
pub fn dielectric_matrix_from_projection_into(
    y: &Array2<f64>,
    scale: &Array1<f64>,
    rhs_scaled: &mut Array2<f64>,
    out: &mut Array2<f64>,
) {
    let m = y.shape()[0];
    let nov = scale.len();
    assert_eq!(y.shape()[1], nov);
    assert_eq!(rhs_scaled.shape(), &[m, nov], "rhs_scaled scratch shape");
    assert_eq!(out.shape(), &[m, m], "out shape");

    rhs_scaled.assign(y);
    let scale_row = scale.view().insert_axis(Axis(0));
    Zip::from(&mut *rhs_scaled)
        .and_broadcast(scale_row)
        .for_each(|x, &s| *x *= s);

    syrk_aat_into(rhs_scaled, out);
    for alpha in 0..m {
        out[(alpha, alpha)] += 1.0;
    }
}

/// Budget-aware nov-panelled sibling of [`dielectric_matrix_from_projection_into`].
///
/// [`dielectric_matrix_from_projection_into`]'s `rhs_scaled` scratch is a full
/// `(m, nov)` buffer PER RAYON WORKER (via `map_init` in
/// `energy.rs::eval_eigenvalues_at_frequencies`) — the per-worker scratch
/// scales with `n_workers·(m·nov + m²)·8` bytes, budget-blind (this is the
/// term `budget.rs::estimate_peak_bytes` flags as the crux of the 2026-07-21
/// incident: more rayon workers ⇒ more concurrent scratch, with no cap).
///
/// This function instead scales `y`'s `nov` columns in contiguous panels of
/// width `panel_width`, SYRK-accumulating (`beta=1`) each panel's contribution
/// into `out` rather than materializing the whole `(m, nov)` scaled `y` at
/// once. Peak resident scratch per call is `O(m·panel_width)` instead of
/// `O(m·nov)` — and, since every full-width panel is passed to
/// `syrk_aat_accumulate_into` as a contiguous view with no extra copy (only a
/// possible ragged *final* panel, `w < panel_width`, needs one small owned
/// `to_owned()` copy strictly smaller than the persistent scratch), the
/// steady-state live set never doubles the `(m, panel_width)` buffer the way
/// an unconditional per-panel copy would. Mathematically identical to the
/// non-panelled version: SYRK is linear in its accumulation
/// (`Σ_panels A_panel·A_panelᵀ = A·Aᵀ` when the `A_panel`s partition `A`'s
/// columns), so panelling changes nothing about the result, only the peak
/// memory of computing it.
///
/// `rhs_scaled_panel` must have exactly `m` rows and at least 1 column; its
/// column count is read as the (fixed) panel width (the last panel may use
/// fewer columns via a sub-slice — see the loop body). `out` must be `(m, m)`.
///
/// Falls back to a single full-width "panel" (mathematically the same as
/// [`dielectric_matrix_from_projection_into`], just routed through the
/// panelled accumulation path) when `panel_width >= nov` — callers should
/// prefer the plain function in that case; this one is exposed primarily for
/// [`crate::energy::eval_eigenvalues_at_frequencies`] to dispatch on a
/// resolved budget.
pub fn dielectric_matrix_from_projection_into_panelled(
    y: &Array2<f64>,
    scale: &Array1<f64>,
    rhs_scaled_panel: &mut Array2<f64>,
    out: &mut Array2<f64>,
) {
    let m = y.shape()[0];
    assert_eq!(out.shape(), &[m, m], "out shape");
    out.fill(0.0);
    accumulate_scaled_projection(y, scale, rhs_scaled_panel, out);
    // Mirror upper → lower ONCE, after all panels have accumulated (each
    // panel's dsyrk_ call only wrote/accumulated into one triangle).
    finish_panelled_dielectric(out);
}

/// Accumulate `(y∘s)(y∘s)ᵀ` (`s` = `scale` broadcast over rows) into ONE
/// triangle of `out` (`beta = 1`), `nov` columns at a time in panels of the
/// scratch's width: the panel loop shared by the closed-shell
/// ([`dielectric_matrix_from_projection_into_panelled`]) and open-shell
/// ([`dielectric_matrix_unrestricted_from_projections_into`]) assemblies.
/// The caller zeroes or seeds `out` and mirrors it afterwards.
///
/// `rhs_scaled_panel` must have exactly `m` rows and at least 1 column; its
/// column count is read as the (fixed) panel width.
fn accumulate_scaled_projection(
    y: &Array2<f64>,
    scale: &Array1<f64>,
    rhs_scaled_panel: &mut Array2<f64>,
    out: &mut Array2<f64>,
) {
    let m = y.shape()[0];
    let nov = scale.len();
    assert_eq!(y.shape()[1], nov);
    assert_eq!(out.shape(), &[m, m], "out shape");
    assert_eq!(
        rhs_scaled_panel.shape()[0],
        m,
        "rhs_scaled_panel row count must be m"
    );
    let panel_width = rhs_scaled_panel.shape()[1].max(1);

    let mut col0 = 0usize;
    while col0 < nov {
        let col1 = (col0 + panel_width).min(nov);
        accumulate_scaled_panel(
            y.slice(ndarray::s![.., col0..col1]),
            scale.slice(ndarray::s![col0..col1]),
            rhs_scaled_panel,
            out,
        );
        col0 = col1;
    }
}

/// One panel of [`accumulate_scaled_projection`]: `out += (y_p∘s_p)(y_p∘s_p)ᵀ`
/// into ONE triangle, for the `(m, w)` columns `y_panel` of a projection and
/// their scale factors, scaled in the first `w` columns of the `(m, W)`
/// scratch (`w ≤ W`). Shared by the in-core panel loop and the panel-outer
/// loop over a stored `B_ov` (`crate::b_ov_store`), so the two run the same
/// arithmetic on the same panel and give the same bits.
pub(crate) fn accumulate_scaled_panel(
    y_panel: ArrayView2<f64>,
    scale_panel: ndarray::ArrayView1<f64>,
    rhs_scaled_panel: &mut Array2<f64>,
    out: &mut Array2<f64>,
) {
    let w = y_panel.ncols();
    // Sub-slice the scratch down to the (possibly narrower) final panel width
    // so syrk_aat_accumulate_into sees exactly (m, w).
    let mut panel_view = rhs_scaled_panel.slice_mut(ndarray::s![.., ..w]);
    panel_view.assign(&y_panel);
    let scale_row = scale_panel.insert_axis(Axis(0));
    Zip::from(&mut panel_view)
        .and_broadcast(scale_row)
        .for_each(|x, &s| *x *= s);

    // A ragged final panel (w < panel_width) is a column slice of the
    // (m, panel_width) scratch; it is passed as that strided view (row
    // stride = BLAS leading dimension), so no copy is ever made and the
    // per-worker footprint is the scratch alone, as `quad_panel_width`
    // charges it. Bitwise the copy's result
    // (`syrk_on_a_strided_column_slice_is_the_copy_bitwise`).
    syrk_aat_accumulate_into(panel_view.view(), out);
}

/// `out += I`, then the upper triangle copied onto the lower: the close of
/// every panelled dielectric assembly, after the last panel's one-triangle
/// SYRK.
pub(crate) fn finish_panelled_dielectric(out: &mut Array2<f64>) {
    for alpha in 0..out.nrows() {
        out[(alpha, alpha)] += 1.0;
    }
    mirror_upper_to_lower(out);
}

/// `out = I + Σ·out` for a stacked factor `[Y₊; Y₋]` with signature
/// `Σ = diag(+1_{n_pos}, −1)`: mirror the one-triangle SYRK sum, flip the rows
/// of the minus block, add the identity.
pub(crate) fn finish_signed_dielectric(out: &mut Array2<f64>, n_pos: usize) {
    mirror_upper_to_lower(out);
    out.slice_mut(ndarray::s![n_pos.., ..]).mapv_inplace(|x| -x);
    for alpha in 0..out.nrows() {
        out[(alpha, alpha)] += 1.0;
    }
}

/// `out = I + Σ_c (y_c∘s_c)(y_c∘s_c)ᵀ` over χ₀ channels `(y_c, s_c)`, each
/// accumulated through [`accumulate_scaled_projection`] into ONE triangle of
/// `out` (so the channels are summed before the mirror), `scratch`'s width at
/// a time: the static-eigensolve assembly of
/// [`crate::static_eigs::full_rank_static_eigs`]. With one channel and a scratch
/// at least `nov` wide it is bitwise [`dielectric_matrix_from_projection_into`]
/// (a `beta = 1` SYRK onto zeros is the `beta = 0` one), panelled it is
/// [`dielectric_matrix_from_projection_into_panelled`].
pub(crate) fn dielectric_matrix_of_channels_into(
    channels: &[(&Array2<f64>, &Array1<f64>)],
    scratch: &mut Array2<f64>,
    out: &mut Array2<f64>,
) {
    out.fill(0.0);
    for &(y, scale) in channels {
        accumulate_scaled_projection(y, scale, scratch, out);
    }
    finish_panelled_dielectric(out);
}

/// Open-shell ε̃_U(iω) = I + Π_α + Π_β in the subspace whose PRECOMPUTED
/// projections are `y_σ = Vᵀ B_σ` (each `(m, nov_σ)`), with `scale_σ` the
/// per-spin `sqrt(2 e_ia / (ω² + e_ia²))` factors
/// ([`build_scale_factors_with_prefactor`], prefactor 2).
///
/// The projections are frequency-independent, so a frequency loop forms them
/// once and calls this per ω with only the scales (the closed-shell loop's
/// schedule). Each spin goes through the closed-shell panel loop
/// (`accumulate_scaled_projection`); `rhs_scaled_panel` is `(m, k)` for any
/// `k ≥ 1` (`k ≥ max nov_σ` is one panel per spin) and `chi` is `(m, m)`
/// scratch for the β block. Summed as `(I + Π_α) + Π_β`, the order of
/// [`dielectric_matrix_unrestricted`]'s original per-ω form.
pub fn dielectric_matrix_unrestricted_from_projections_into(
    (y_a, scale_a): (&Array2<f64>, &Array1<f64>),
    (y_b, scale_b): (&Array2<f64>, &Array1<f64>),
    rhs_scaled_panel: &mut Array2<f64>,
    chi: &mut Array2<f64>,
    out: &mut Array2<f64>,
) {
    let m = y_a.nrows();
    assert_eq!(y_b.nrows(), m, "both spins project onto the same subspace");
    out.fill(0.0);
    accumulate_scaled_projection(y_a, scale_a, rhs_scaled_panel, out);
    mirror_upper_to_lower(out);
    for alpha in 0..m {
        out[(alpha, alpha)] += 1.0;
    }
    chi.fill(0.0);
    accumulate_scaled_projection(y_b, scale_b, rhs_scaled_panel, chi);
    mirror_upper_to_lower(chi);
    *out += &*chi;
}

/// Apply the dielectric matrix to a block of trial vectors: returns ε̃ · V.
///
/// For what needs A·V rather than V^T·A·V: [`crate::operator_static_eigs`], an iteration.
pub fn dielectric_apply(
    v_mat: &Array2<f64>,
    b_ov: &Array2<f64>,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
) -> Array2<f64> {
    use ndarray::linalg::general_mat_mul;
    let scale = build_scale_factors(eps_occ, eps_vir, omega);
    let nov = scale.len();
    assert_eq!(b_ov.shape()[1], nov);

    // y = V^T · B_ov   (m × nov)
    let mut y: Array2<f64> = v_mat.t().dot(b_ov);

    // Scale columns by s_ia²: ε̃ = I + B^T diag(s²) B.
    let scale_row = scale.view().insert_axis(Axis(0));
    Zip::from(&mut y)
        .and_broadcast(scale_row)
        .for_each(|x, &s| *x *= s * s);

    // out = V + B_ov · y^T   (naux × m)
    let mut out: Array2<f64> = v_mat.to_owned();
    general_mat_mul(1.0, b_ov, &y.t(), 1.0, &mut out);
    out
}

/// Unrestricted dielectric apply: ε̃_U = I + Π_α + Π_β.
///
/// Each spin channel contributes Π_σ = B_ov_σ diag(2·e_iaσ/(ω²+e_iaσ²)) B_ov_σ^T.
/// Closed-shell `dielectric_apply` is the special case with B_α = B_β,
/// e_α = e_β, prefactor 4 instead of 2+2 — both produce the same Π for a
/// closed-shell density when run on the spin-symmetric SCF result.
pub fn dielectric_apply_unrestricted(
    v_mat: &Array2<f64>,
    chan_a: &RpaChannel,
    chan_b: &RpaChannel,
    omega: f64,
) -> Array2<f64> {
    use ndarray::linalg::general_mat_mul;

    let mut out: Array2<f64> = v_mat.to_owned();

    for chan in [chan_a, chan_b] {
        let RpaChannel {
            b_ov,
            eps_occ,
            eps_vir,
        } = *chan;
        let scale = build_scale_factors_with_prefactor(eps_occ, eps_vir, omega, 2.0);
        let nov = scale.len();
        assert_eq!(b_ov.shape()[1], nov);

        let mut y: Array2<f64> = v_mat.t().dot(b_ov);
        let scale_row = scale.view().insert_axis(Axis(0));
        Zip::from(&mut y)
            .and_broadcast(scale_row)
            .for_each(|x, &s| *x *= s * s);

        // out += B_ov · y^T
        general_mat_mul(1.0, b_ov, &y.t(), 1.0, &mut out);
    }
    out
}

/// Unrestricted ε̃ in subspace V: V^T (I + Π_α + Π_β) V.
///
/// Forms both projections `y_σ = Vᵀ B_σ` for this one ω; a frequency loop
/// forms them once instead and calls
/// [`dielectric_matrix_unrestricted_from_projections_into`] per ω.
pub fn dielectric_matrix_unrestricted(
    v_mat: &Array2<f64>,
    chan_a: &RpaChannel,
    chan_b: &RpaChannel,
    omega: f64,
) -> Array2<f64> {
    let m = v_mat.ncols();
    let (y_a, y_b) = unrestricted_projections(v_mat, chan_a, chan_b);
    let (s_a, s_b) = unrestricted_scales(chan_a, chan_b, omega);
    let width = s_a.len().max(s_b.len()).max(1);
    let mut rhs = Array2::<f64>::zeros((m, width));
    let mut chi = Array2::<f64>::zeros((m, m));
    let mut out = Array2::<f64>::zeros((m, m));
    dielectric_matrix_unrestricted_from_projections_into(
        (&y_a, &s_a),
        (&y_b, &s_b),
        &mut rhs,
        &mut chi,
        &mut out,
    );
    out
}

/// The frequency-independent projections `(Vᵀ B_α, Vᵀ B_β)` of an
/// open-shell dielectric.
pub(crate) fn unrestricted_projections(
    v_mat: &Array2<f64>,
    chan_a: &RpaChannel,
    chan_b: &RpaChannel,
) -> (Array2<f64>, Array2<f64>) {
    (v_mat.t().dot(chan_a.b_ov), v_mat.t().dot(chan_b.b_ov))
}

/// The per-spin χ₀ scale factors (prefactor 2) of an open-shell dielectric
/// at `omega`.
pub(crate) fn unrestricted_scales(
    chan_a: &RpaChannel,
    chan_b: &RpaChannel,
    omega: f64,
) -> (Array1<f64>, Array1<f64>) {
    let scale = |c: &RpaChannel| {
        let s = build_scale_factors_with_prefactor(c.eps_occ, c.eps_vir, omega, 2.0);
        assert_eq!(c.b_ov.shape()[1], s.len());
        s
    };
    (scale(chan_a), scale(chan_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ragged column slice of a wider row-major buffer, passed with its row
    /// stride as BLAS's leading dimension, accumulates exactly what an owned
    /// copy of it does (the signed log-det's final panel; no copy is made).
    #[test]
    fn syrk_on_a_strided_column_slice_is_the_copy_bitwise() {
        let (m, width, w) = (7, 11, 4);
        let buf = Array2::from_shape_fn((m, width), |(i, j)| {
            ((i * 31 + j * 17) % 13) as f64 * 0.37 - 1.9
        });
        let view = buf.slice(ndarray::s![.., ..w]);
        let owned = view.to_owned();
        let (mut a, mut b) = (Array2::<f64>::eye(m), Array2::<f64>::eye(m));
        syrk_aat_accumulate_into(view, &mut a);
        syrk_aat_accumulate_into(owned.view(), &mut b);
        let bits = |x: &Array2<f64>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b));
    }

    /// The tiled SYRK gives the one-call SYRK's bits, accumulating and
    /// overwriting, on a contiguous and a strided operand, at shapes with a
    /// ragged last tile and an odd `k`.
    #[test]
    fn tiled_syrk_is_the_one_call_bits() {
        for &(m, k, width) in &[
            (SYRK_TILE + 37, 129, 133),
            (2 * SYRK_TILE + 1, 64, 64),
            (700, 7, 9),
        ] {
            let buf = Array2::from_shape_fn((m, width), |(i, j)| {
                ((i * 37 + j * 11) % 23) as f64 * 0.137 - 1.3
            });
            let a = buf.slice(ndarray::s![.., ..k]);
            let seed = Array2::from_shape_fn((m, m), |(i, j)| ((i + 3 * j) % 7) as f64 * 0.01);
            for beta in [0.0, 1.0] {
                let (mut tiled, mut one) = (seed.clone(), seed.clone());
                syrk_upper_accumulate(a, &mut tiled, beta);
                syrk_upper_one_call(a, &mut one, beta);
                let same = tiled
                    .iter()
                    .zip(&one)
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same, "m {m}, k {k}, beta {beta}");
                assert_ne!(tiled, seed, "vacuous");
            }
        }
    }

    /// Panels of whole [`SYRK_SUM_BLOCK`]s, of any number, add up to the bits of
    /// the SYRK over all columns, below and above one tile of rows.
    #[test]
    fn syrk_bits_do_not_depend_on_the_panel_of_columns() {
        let k = 3 * SYRK_SUM_BLOCK + 77;
        for m in [41, SYRK_TILE + 9] {
            let a = Array2::from_shape_fn((m, k), |(i, j)| {
                ((i * 37 + j * 11) % 23) as f64 * 0.137 - 1.3
            });
            let mut whole = Array2::<f64>::zeros((m, m));
            syrk_upper_accumulate(a.view(), &mut whole, 0.0);
            for blocks in [1, 2] {
                let mut sum = Array2::<f64>::zeros((m, m));
                for (k0, k1) in Grid::new(k, blocks * SYRK_SUM_BLOCK).blocks() {
                    syrk_aat_accumulate_into(a.slice(ndarray::s![.., k0..k1]), &mut sum);
                }
                let same = sum
                    .iter()
                    .zip(&whole)
                    .all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same, "m {m}, panels of {blocks} blocks");
            }
        }
    }

    #[test]
    fn chi_static_two_level_system() {
        // 1 occupied, 1 virtual, 1 aux function.
        // B^P_ia = 1.0, eps_occ = -0.5, eps_vir = 0.5
        // χ₀(0) = -2 * B^2 / (eps_vir - eps_occ) = -2 * 1.0 / 1.0 = -2.0
        let b_ov = ndarray::array![[1.0f64]]; // shape (1, 1): naux=1, nocc*nvir=1
        let eps_occ = vec![-0.5f64];
        let eps_vir = vec![0.5f64];
        let v = ndarray::array![1.0f64]; // trial potential, naux=1
        let chi = chi_from_trial_potential(&v, &b_ov, &eps_occ, &eps_vir, 0.0);
        assert!((chi + 2.0).abs() < 1e-12, "expected χ = -2.0, got {}", chi);
    }

    #[test]
    fn chi_freq_shift() {
        // Same system at omega=1.0
        // χ₀(i·1) = -2 * 1.0 / (1.0 + 1.0) = -1.0
        let b_ov = ndarray::array![[1.0f64]];
        let eps_occ = vec![-0.5f64];
        let eps_vir = vec![0.5f64];
        let v = ndarray::array![1.0f64];
        let chi = chi_from_trial_potential(&v, &b_ov, &eps_occ, &eps_vir, 1.0);
        assert!((chi + 1.0).abs() < 1e-12, "expected χ = -1.0, got {}", chi);
    }

    #[test]
    fn dielectric_matrix_identity_at_zero_coupling() {
        // With B=0, dielectric should be identity.
        use ndarray::Array2;
        let b_ov = Array2::zeros((2, 2));
        let v_mat = ndarray::array![[1.0, 0.0], [0.0, 1.0f64]];
        let eps_occ = vec![-0.5f64];
        let eps_vir = vec![0.5f64, 1.5f64];
        let eps = dielectric_matrix(&v_mat, &b_ov, &eps_occ, &eps_vir, 0.0);
        assert!((eps[(0, 0)] - 1.0).abs() < 1e-12);
        assert!((eps[(1, 1)] - 1.0).abs() < 1e-12);
        assert!(eps[(0, 1)].abs() < 1e-12);
    }

    #[test]
    fn dielectric_matrix_two_level_system() {
        use ndarray_linalg::{Eigh, UPLO};
        // 1 occ, 1 vir, 1 aux. B=1, e_ia=1, ω=0:
        // Π = 4*e_ia/(0+e_ia²)·B² = 4  (RHF factor 4)
        // ε̃ = I + Π = 1 + 4 = 5 (= I − χ₀ since χ₀ = −Π < 0)
        let b_ov = ndarray::array![[1.0f64]];
        let v_mat = ndarray::array![[1.0f64]];
        let eps_occ = vec![-0.5f64];
        let eps_vir = vec![0.5f64];
        let eps = dielectric_matrix(&v_mat, &b_ov, &eps_occ, &eps_vir, 0.0);

        let (evals, _) = eps.eigh(UPLO::Upper).expect("Failed to diagonalize");
        assert!(
            (evals[0] - 5.0).abs() < 1e-12,
            "expected ε̃=5 (I + Π with RHF factor 4), got {}",
            evals[0]
        );
    }

    /// Regression for the 2026-07-21 per-frequency-clone memory fix: the
    /// scratch-reusing `_into` variant (introduced so
    /// `energy.rs::eval_eigenvalues_at_frequencies` can use `map_init` instead
    /// of allocating a fresh `y.clone()` per quadrature frequency) must produce
    /// bit-identical output to the original allocating version on a
    /// non-trivial (m > 1, nov > 1) case.
    #[test]
    fn dielectric_matrix_from_projection_into_matches_allocating_version() {
        let y = ndarray::array![
            [1.0f64, 2.0, -0.5, 0.25],
            [0.3, -1.2, 0.8, 1.1],
            [-0.6, 0.4, 2.0, -0.9],
        ];
        let scale = ndarray::array![0.7f64, 1.3, 0.9, 2.1];

        let expected = dielectric_matrix_from_projection(&y, &scale);

        let m = y.shape()[0];
        let nov = y.shape()[1];
        let mut rhs_scaled = Array2::<f64>::zeros((m, nov));
        let mut out = Array2::<f64>::zeros((m, m));
        dielectric_matrix_from_projection_into(&y, &scale, &mut rhs_scaled, &mut out);

        assert_eq!(expected.shape(), out.shape());
        for ((i, j), &e) in expected.indexed_iter() {
            assert!(
                (out[(i, j)] - e).abs() < 1e-14,
                "mismatch at ({i},{j}): into={:?} allocating={e:?}",
                out[(i, j)]
            );
        }
    }

    /// The `_into` variant must be safely callable many times in a row with
    /// the SAME scratch buffers (the whole point of `map_init` reuse) — each
    /// call must fully overwrite its scratch, not accumulate stale data from a
    /// previous frequency.
    #[test]
    fn dielectric_matrix_from_projection_into_reuses_scratch_correctly_across_calls() {
        let y = ndarray::array![[1.0f64, -2.0], [0.5, 3.0]];
        let scale_a = ndarray::array![1.0f64, 1.0];
        let scale_b = ndarray::array![2.0f64, 0.5];

        let mut rhs_scaled = Array2::<f64>::zeros((2, 2));
        let mut out = Array2::<f64>::zeros((2, 2));

        dielectric_matrix_from_projection_into(&y, &scale_a, &mut rhs_scaled, &mut out);
        let first = out.clone();
        dielectric_matrix_from_projection_into(&y, &scale_b, &mut rhs_scaled, &mut out);
        let second = out.clone();

        // Different scale factors must give different results (proves the
        // second call actually recomputed rather than reusing stale `out`).
        // Element (0,0) happens to coincide for these particular scale/y
        // values (1²·1²+(-2)²·1² == 1²·2²+(-2)²·0.5² == 5, both +1 = 6) — use
        // (1,1), which genuinely differs (10.25 vs 4.25), so this assertion
        // can't pass by numerical coincidence.
        assert!(
            (first[(1, 1)] - second[(1, 1)]).abs() > 1e-10,
            "second call with a different scale should not match the first"
        );

        // And the second call's result must match a fresh allocating call
        // with the same inputs (proves reuse doesn't corrupt correctness).
        let expected_b = dielectric_matrix_from_projection(&y, &scale_b);
        for ((i, j), &e) in expected_b.indexed_iter() {
            assert!(
                (second[(i, j)] - e).abs() < 1e-14,
                "reused-scratch call diverged from a fresh allocating call at ({i},{j})"
            );
        }
    }

    /// Item 2b regression: the nov-panelled dielectric assembly
    /// (`dielectric_matrix_from_projection_into_panelled`) must reproduce the
    /// non-panelled allocating reference (`dielectric_matrix_from_projection`)
    /// to ~1e-12 at several panel widths spanning the full range: k=1 (every
    /// column its own panel — the narrowest possible, worst case for the
    /// accumulate-and-mirror-once bookkeeping), k=nov/2 (a ragged split when
    /// nov is odd), and k=nov (a single "panel" covering everything, the
    /// fallback-to-full-width case explicitly called out in the function's
    /// doc comment).
    #[test]
    fn dielectric_matrix_from_projection_into_panelled_matches_allocating_at_several_widths() {
        let y = ndarray::array![
            [1.0f64, 2.0, -0.5, 0.25, 0.6, -1.1],
            [0.3, -1.2, 0.8, 1.1, -0.4, 0.9],
            [-0.6, 0.4, 2.0, -0.9, 1.3, 0.2],
        ];
        let scale = ndarray::array![0.7f64, 1.3, 0.9, 2.1, 1.5, 0.4];
        let m = y.shape()[0];
        let nov = y.shape()[1];

        let expected = dielectric_matrix_from_projection(&y, &scale);

        for panel_width in [1usize, nov / 2, nov] {
            let panel_width = panel_width.max(1);
            let mut rhs_scaled_panel = Array2::<f64>::zeros((m, panel_width));
            let mut out = Array2::<f64>::zeros((m, m));
            dielectric_matrix_from_projection_into_panelled(
                &y,
                &scale,
                &mut rhs_scaled_panel,
                &mut out,
            );

            for ((i, j), &e) in expected.indexed_iter() {
                assert!(
                    (out[(i, j)] - e).abs() < 1e-12,
                    "panel_width={panel_width}: mismatch at ({i},{j}): panelled={:?} allocating={e:?}",
                    out[(i, j)]
                );
            }
        }
    }

    /// The panelled path must also match the scratch-reusing `_into` version
    /// (not just the plain allocating one), since that's the direct
    /// non-panelled sibling `eval_eigenvalues_at_frequencies` falls back to
    /// when panelling isn't needed.
    #[test]
    fn dielectric_matrix_from_projection_into_panelled_matches_into_version() {
        let y = ndarray::array![[2.0f64, -0.3, 1.1, 0.4], [0.5, 1.7, -0.9, 0.2],];
        let scale = ndarray::array![1.1f64, 0.6, 2.3, 0.9];
        let m = y.shape()[0];
        let nov = y.shape()[1];

        let mut rhs_scaled = Array2::<f64>::zeros((m, nov));
        let mut expected = Array2::<f64>::zeros((m, m));
        dielectric_matrix_from_projection_into(&y, &scale, &mut rhs_scaled, &mut expected);

        for panel_width in [1usize, 2, nov] {
            let mut rhs_scaled_panel = Array2::<f64>::zeros((m, panel_width));
            let mut out = Array2::<f64>::zeros((m, m));
            dielectric_matrix_from_projection_into_panelled(
                &y,
                &scale,
                &mut rhs_scaled_panel,
                &mut out,
            );
            for ((i, j), &e) in expected.indexed_iter() {
                assert!(
                    (out[(i, j)] - e).abs() < 1e-12,
                    "panel_width={panel_width}: mismatch at ({i},{j}) vs _into version: {:?} vs {e:?}",
                    out[(i, j)]
                );
            }
        }
    }

    /// Repeated calls with the SAME scratch buffers (the `map_init` reuse
    /// pattern) must not accumulate stale data across calls — `out.fill(0.0)`
    /// at the top of the panelled function must genuinely reset state.
    #[test]
    fn dielectric_matrix_from_projection_into_panelled_reuses_scratch_correctly_across_calls() {
        let y = ndarray::array![[1.0f64, -2.0, 0.5], [0.5, 3.0, -1.0]];
        let scale_a = ndarray::array![1.0f64, 1.0, 1.0];
        let scale_b = ndarray::array![2.0f64, 0.5, 1.5];

        let mut rhs_scaled_panel = Array2::<f64>::zeros((2, 2)); // panel width 2 < nov=3
        let mut out = Array2::<f64>::zeros((2, 2));

        dielectric_matrix_from_projection_into_panelled(
            &y,
            &scale_a,
            &mut rhs_scaled_panel,
            &mut out,
        );
        let first = out.clone();
        dielectric_matrix_from_projection_into_panelled(
            &y,
            &scale_b,
            &mut rhs_scaled_panel,
            &mut out,
        );
        let second = out.clone();

        assert!(
            (first[(0, 0)] - second[(0, 0)]).abs() > 1e-10,
            "second call with a different scale should not match the first"
        );

        let expected_b = dielectric_matrix_from_projection(&y, &scale_b);
        for ((i, j), &e) in expected_b.indexed_iter() {
            assert!(
                (second[(i, j)] - e).abs() < 1e-12,
                "reused-scratch panelled call diverged from a fresh allocating call at ({i},{j})"
            );
        }
    }
}

#[cfg(test)]
mod canonical_guard_tests {
    use super::*;

    /// The canonical-eigenvalue guard must actually FIRE on a rotated basis.
    ///
    /// A tripwire nobody has seen trip is an assumption, not a check. This is
    /// the lesson from the union-rank gate, whose GO condition turned out to be
    /// unreachable, and from the AO-Laplace tripwire that fires only once the
    /// bug is absent.
    /// The guard is a `debug_assert!` (free in release, see
    /// `build_scale_factors_with_prefactor`), so the `should_panic` tests below
    /// run only with debug assertions. This one checks the predicate itself,
    /// on the same fixtures, in every build profile.
    #[test]
    fn guard_predicate_rejects_scrambled_and_reversed_energies() {
        for eps in [
            &[-0.5, -0.9, -0.6, -1.1, -0.7, -1.0, -0.8, -1.2][..],
            &[0.7, 0.2, 0.8, 0.3, 0.9, 0.4, 1.0, 0.5][..],
            &[-0.5, -0.7, -0.9, -1.1, -1.3][..],
        ] {
            assert!(!is_plausibly_diagonal(eps), "{eps:?} must be rejected");
        }
        assert!(is_plausibly_diagonal(&[-1.2, -1.0, -0.8, -0.6]));
    }

    /// A Boys/PNO-localized occupied set: `diag(C_locᵀ F C_loc)` is a scrambled
    /// permutation of the energy range, not a sorted eigenvalue list. This is
    /// the shape of the bug `screen.rs` avoids by semicanonicalizing.
    ///
    /// Built as an explicit shuffle of a canonical ladder so the values are all
    /// physically plausible orbital energies — only their ORDER is wrong.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "heavily out of ascending order")]
    fn scale_factor_guard_fires_on_localized_occupied_energies() {
        let eps_occ = [-0.5, -0.9, -0.6, -1.1, -0.7, -1.0, -0.8, -1.2];
        assert!(
            descent_count(&eps_occ) > eps_occ.len() / 4,
            "test fixture must be scrambled"
        );
        let eps_vir = [0.2, 0.4, 0.6, 0.8];
        let _ = build_scale_factors(&eps_occ, &eps_vir, 0.0);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "heavily out of ascending order")]
    fn scale_factor_guard_fires_on_localized_virtual_energies() {
        let eps_occ = [-1.2, -1.0, -0.8, -0.6];
        let eps_vir = [0.7, 0.2, 0.8, 0.3, 0.9, 0.4, 1.0, 0.5];
        assert!(
            descent_count(&eps_vir) > eps_vir.len() / 4,
            "test fixture must be scrambled"
        );
        let _ = build_scale_factors(&eps_occ, &eps_vir, 0.0);
    }

    /// The relaxation must not swallow the real defect: a fully REVERSED set
    /// (the maximally-unsorted case, n−1 descents) must still fire.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "heavily out of ascending order")]
    fn scale_factor_guard_fires_on_fully_reversed_energies() {
        let eps_occ = [-0.5, -0.7, -0.9, -1.1, -1.3];
        let eps_vir = [0.2, 0.4, 0.6, 0.8];
        let _ = build_scale_factors(&eps_occ, &eps_vir, 0.0);
    }

    /// The evGW case that motivated the relaxation: canonical energies with a
    /// single quasiparticle level pushed past its neighbour. The basis is still
    /// exactly canonical (only ε is updated, never the coefficients — see
    /// `ferric_gw::sigma::run_evgw`), so this MUST be accepted.
    ///
    /// Values are the real H2O/cc-pVDZ evGW@PBE occupied set observed at the
    /// converged outer iteration: the HOMO has sunk from its KS −0.3046 Ha to
    /// −0.4293 Ha, below HOMO−1 at −0.4567 Ha.
    #[test]
    fn scale_factor_guard_accepts_evgw_quasiparticle_crossing() {
        let eps_occ = [-18.739_034, -0.903_088, -0.456_660, -0.304_597, -0.429_283];
        let eps_vir = [0.034_073, 0.109_506, 0.518_296, 0.570_668, 0.854_162];
        let s = build_scale_factors(&eps_occ, &eps_vir, 0.0);
        assert!(s.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    /// ...and must NOT fire on genuine canonical input, or it is useless.
    #[test]
    fn scale_factor_guard_accepts_canonical_energies() {
        let eps_occ = [-0.9, -0.5];
        let eps_vir = [0.2, 0.7];
        let s = build_scale_factors(&eps_occ, &eps_vir, 0.0);
        assert_eq!(s.len(), 4);
        assert!(s.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    /// Degenerate eigenvalues (equal, within tolerance) are legitimate and must
    /// pass — symmetry-equivalent orbitals are common and are still canonical.
    #[test]
    fn scale_factor_guard_accepts_degenerate_energies() {
        let eps_occ = [-0.5, -0.5];
        let eps_vir = [0.3, 0.3];
        let _ = build_scale_factors(&eps_occ, &eps_vir, 0.0);
    }
}
