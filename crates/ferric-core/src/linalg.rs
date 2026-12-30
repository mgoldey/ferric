//! Small, dependency-light LAPACK helpers shared across the workspace.
//!
//! # Why this module exists
//!
//! The symmetric/Hermitian eigensolver reached through `ndarray-linalg`'s
//! `Eigh` (`ndarray_linalg::Eigh`) trait resolves (via the `lax` crate) to the
//! QR-algorithm LAPACK drivers `dsyev_`/`zheev_`. `lax` hardcodes those and
//! exposes **no** divide-and-conquer variant — there is no feature flag or
//! parameter to switch. For the large symmetric Fock / dielectric / metric
//! diagonalizations ferric performs every SCF iteration and every RPA
//! quadrature point, the divide-and-conquer driver `dsyevd_` is materially
//! faster (~5x measured at n=414 single-threaded: 99 ms → 21 ms) while
//! computing the *same* decomposition.
//!
//! [`crate::linalg::eigh_dc`] wraps `dsyevd_` directly (through the already-linked
//! `lapack-sys` bindings and the OpenBLAS backend the rest of the workspace
//! uses) with the standard LAPACK workspace-query calling convention, and
//! returns results in the **same convention as `ndarray_linalg::Eigh::eigh`**:
//! eigenvalues ascending, eigenvectors as the **columns** of a
//! standard-layout `(n, n)` array (`a · vecs[:, i] = evals[i] · vecs[:, i]`).
//!
//! # Layout note (row-major ndarray vs column-major LAPACK)
//!
//! LAPACK is column-major; `ndarray` is row-major. For a **symmetric** input
//! `A = Aᵀ`, the row-major byte buffer of `A` is bit-identical to the
//! column-major byte buffer of `A`, so we can hand the buffer to LAPACK
//! without transposing the input (this is why we require a symmetric matrix).
//! On output `dsyevd_` overwrites that buffer with the eigenvectors as
//! **columns in column-major order**. Read back as a row-major `ndarray`,
//! those columns land in the **rows**, so [`crate::linalg::eigh_dc`] transposes once at the
//! end to restore the "eigenvectors in columns" convention that every ferric
//! call site (and `ndarray_linalg`) expects.
//!
//! # When it is (and is NOT) safe to swap `.eigh()` → these helpers
//!
//! `dsyev_` (QR) and `dsyevd_` (divide-and-conquer) return **identical
//! eigenvalues** but may return **different eigenvectors inside a degenerate
//! eigenspace** — any orthonormal basis of that subspace is a valid answer,
//! and the two algorithms make different (equally correct) choices.
//!
//! - **Safe:** consumers that use only the eigen*values*
//!   ([`crate::linalg::eigvalsh_dc`] — e.g. RPA per-frequency dielectric trace-log sweeps),
//!   and consumers that build a **symmetric matrix function** `U f(Λ) Uᵀ`
//!   (S^{±1/2}, V^{-1/2}) whose result is invariant to degenerate-subspace
//!   rotation.
//! - **Safe:** consumers of eigenvectors that only use whole degenerate
//!   blocks, such as the SCF **Fock diagonalization** (`ferric-scf`
//!   `driver::diagonalize_rect`), whose density and occupied factors are
//!   invariant to a rotation inside a block that is wholly occupied or wholly
//!   virtual. It moved to `eigh_dc` on 2026-11-06. The 2026-07-24 rejection
//!   (methane/Td ΔP limit-cycling above the 1e-8 gate) was the RI-J explicit
//!   metric inverse amplifying a rounding-level density change, not the
//!   eigenvector choice; see `driver::FockEigensolver`.
//! - **NOT safe:** consumers that feed individual eigenvectors forward in a
//!   way that must reproduce a specific basis inside a degenerate subspace
//!   (e.g. anything that splits a degenerate block, or tracks single vectors
//!   across calls by index).

use std::os::raw::{c_char, c_int};

use crate::error::FerricError;
use crate::exec::Exec;
use ndarray::{Array2, ArrayBase, ArrayView2, ArrayViewMut2, Axis, Data, DataMut, Ix2};

/// Which triangle of the (symmetric) input holds the data. Mirrors
/// `ndarray_linalg::UPLO` so call sites read the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Uplo {
    /// Passed to LAPACK as `'L'` on a column-major copy of `a`, so the
    /// entries `a[[i, j]]` with `i >= j` are read.
    Upper,
    /// Passed to LAPACK as `'U'`, so LAPACK reads the entries `a[[i, j]]`
    /// with `i <= j`.
    Lower,
}

/// Whether the workspace `dsyevd_` needs for eigenvectors, `1 + 6n + 2n²`, can
/// be stated in LAPACK's 32-bit integers: up to `n = 32766`.
fn dsyevd_workspace_fits(n: usize) -> bool {
    let need = n
        .checked_mul(n)
        .and_then(|n2| n2.checked_mul(2))
        .and_then(|x| x.checked_add(1 + 6 * n));
    need.is_some_and(|x| x <= c_int::MAX as usize)
}

/// Eigenvalues of the column-major symmetric `buf`, overwritten with the
/// eigenvectors as columns, by divide and conquer (`dsyevd_`).
fn dsyevd_in_place(buf: &mut [f64], n: usize, uplo: c_char) -> Result<Vec<f64>, FerricError> {
    let jobz: c_char = b'V' as c_char; // eigenvalues + eigenvectors
    let n_i = n as c_int;
    let mut evals: Vec<f64> = vec![0.0; n];
    let mut info: c_int = 0;

    // --- Workspace query (lwork = -1, liwork = -1) -------------------------
    let mut work_query = [0.0f64; 1];
    let mut iwork_query = [0 as c_int; 1];
    unsafe {
        lapack_sys::dsyevd_(
            &jobz,
            &uplo,
            &n_i,
            buf.as_mut_ptr(),
            &n_i,
            evals.as_mut_ptr(),
            work_query.as_mut_ptr(),
            &(-1 as c_int),
            iwork_query.as_mut_ptr(),
            &(-1 as c_int),
            &mut info,
        );
    }
    if info != 0 {
        return Err(FerricError::Lapack(format!(
            "eigh_dc: dsyevd_ workspace query failed (info={info})"
        )));
    }
    let lwork = work_query[0] as usize;
    let liwork = iwork_query[0] as usize;
    // LAPACK guarantees lwork ≥ 1+6n+2n², liwork ≥ 3+5n for jobz='V'; use the
    // returned optimum but never allocate below the documented floor.
    let lwork = lwork.max(1 + 6 * n + 2 * n * n);
    let liwork = liwork.max(3 + 5 * n);

    let mut work: Vec<f64> = vec![0.0; lwork];
    let mut iwork: Vec<c_int> = vec![0; liwork];
    let lwork_i = lwork as c_int;
    let liwork_i = liwork as c_int;

    // --- Real solve --------------------------------------------------------
    unsafe {
        lapack_sys::dsyevd_(
            &jobz,
            &uplo,
            &n_i,
            buf.as_mut_ptr(),
            &n_i,
            evals.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork_i,
            iwork.as_mut_ptr(),
            &liwork_i,
            &mut info,
        );
    }
    if info != 0 {
        return Err(FerricError::Lapack(format!(
            "eigh_dc: dsyevd_ failed to converge or bad argument (info={info})"
        )));
    }
    Ok(evals)
}

/// [`dsyevd_in_place`] by QR iteration (`dsyev_`): slower, with a workspace that
/// grows only linearly in `n`, for matrices beyond [`dsyevd_workspace_fits`].
fn dsyev_in_place(buf: &mut [f64], n: usize, uplo: c_char) -> Result<Vec<f64>, FerricError> {
    let jobz: c_char = b'V' as c_char;
    let n_i = n as c_int;
    let mut evals: Vec<f64> = vec![0.0; n];
    let mut info: c_int = 0;
    let mut call = |work: &mut [f64], lwork: c_int| {
        // SAFETY: `buf` holds n x n and `evals` n elements; `work` has `lwork`
        // elements, or one for the size query (`lwork = -1`).
        unsafe {
            lapack_sys::dsyev_(
                &jobz,
                &uplo,
                &n_i,
                buf.as_mut_ptr(),
                &n_i,
                evals.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork,
                &mut info,
            );
        }
        info
    };
    let mut query = [0.0f64; 1];
    let mut status = call(&mut query, -1);
    if status == 0 {
        let lwork = (query[0] as usize).max(3 * n);
        status = call(&mut vec![0.0; lwork], lwork as c_int);
    }
    if status != 0 {
        return Err(FerricError::Lapack(format!(
            "eigh_dc: dsyev_ failed to converge or bad argument (info={status})"
        )));
    }
    Ok(evals)
}

/// `n x n` f64 matrices [`eigh_dc`] holds at its peak, its input included.
pub const EIGH_DC_PEAK_MATS: usize = 4;

/// Divide-and-conquer symmetric eigensolver (`dsyevd_`).
///
/// Memory: at its peak the call holds the input `a`, a column-major copy and
/// LAPACK's workspace of at least `2n²`: [`EIGH_DC_PEAK_MATS`] matrices of
/// `n²` f64 with `a` (the output is allocated after the workspace is freed).
///
/// Above `n = 32766` that workspace no longer fits LAPACK's 32-bit integers and
/// `dsyev_` is used, which needs a workspace linear in `n`.
///
/// Computes all eigenvalues (ascending) and eigenvectors of the real
/// symmetric matrix `a`. Returns `(evals, evecs)` where `evecs.column(i)` is
/// the normalized eigenvector for `evals[i]` — identical convention to
/// `ndarray_linalg::Eigh::eigh(UPLO::…)`.
///
/// `a` MUST be square and symmetric (only one triangle is read; see [`Uplo`]
/// for which). A non-zero LAPACK `info` return surfaces as
/// [`FerricError::Lapack`] rather than a panic.
pub fn eigh_dc(a: &Array2<f64>, uplo: Uplo) -> Result<(Vec<f64>, Array2<f64>), FerricError> {
    let (nrows, ncols) = a.dim();
    if nrows != ncols {
        return Err(FerricError::Lapack(format!(
            "eigh_dc: matrix must be square, got {nrows}x{ncols}"
        )));
    }
    let n = nrows;
    if n == 0 {
        return Ok((Vec::new(), Array2::<f64>::zeros((0, 0))));
    }

    // Column-major work buffer. We copy `a` in column-major order (buf[i + j*n]
    // = a[[i, j]]). Because LAPACK reads only the `uplo` triangle and the input
    // is symmetric, this is exact. On output `dsyevd_` overwrites `buf` with the
    // eigenvectors as columns in column-major order, i.e. eigenvector `j`
    // occupies buf[0 + j*n .. n + j*n]. We reconstruct the ndarray from that
    // below so eigenvectors end up in the COLUMNS of a standard-layout array,
    // matching `ndarray_linalg::Eigh::eigh`.
    let mut buf: Vec<f64> = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            buf[i + j * n] = a[[i, j]];
        }
    }

    // The flag is flipped relative to `uplo`. `buf` holds `a` itself in
    // column-major order (not its transpose), so the flip makes `Uplo::Upper`
    // read the lower triangle of `a` as indexed (see `Uplo`). For a symmetric
    // matrix the result is identical either way.
    let uplo_lapack: c_char = match uplo {
        Uplo::Upper => b'L' as c_char,
        Uplo::Lower => b'U' as c_char,
    };
    // The solver's workspace (at least 2n² f64 for `dsyevd_`) is freed when it
    // returns, before the output is allocated, so the peak is the input, `buf`
    // and that workspace (`EIGH_DC_PEAK_MATS`), not those and the output.
    let evals = if dsyevd_workspace_fits(n) {
        dsyevd_in_place(&mut buf, n, uplo_lapack)?
    } else {
        dsyev_in_place(&mut buf, n, uplo_lapack)?
    };

    // `buf` now holds eigenvectors as column-major columns: eigenvector j lives
    // in buf[i + j*n]. Place it into evecs[[i, j]] so eigenvectors are the
    // COLUMNS of a standard-layout (row-major) array — the ndarray_linalg
    // convention.
    let mut evecs = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        for i in 0..n {
            evecs[[i, j]] = buf[i + j * n];
        }
    }

    Ok((evals, evecs))
}

/// Divide-and-conquer symmetric eigen*value* solver (`dsyevd_`, `jobz='N'`).
///
/// Returns only the ascending eigenvalues of the real symmetric matrix `a`,
/// skipping eigenvector accumulation (cheaper than [`eigh_dc`] when the vectors
/// are unused — e.g. RPA per-frequency dielectric eigenvalue sweeps). Same
/// eigenvalues as `eigh_dc(a, uplo).0` and as `ndarray_linalg::Eigh::eigh`.
pub fn eigvalsh_dc(a: &Array2<f64>, uplo: Uplo) -> Result<Vec<f64>, FerricError> {
    let (nrows, ncols) = a.dim();
    if nrows != ncols {
        return Err(FerricError::Lapack(format!(
            "eigvalsh_dc: matrix must be square, got {nrows}x{ncols}"
        )));
    }
    let n = nrows;
    if n == 0 {
        return Ok(Vec::new());
    }

    // Column-major copy (symmetric → row/col-major buffers coincide). With
    // jobz='N' the input triangle is still read but `buf` is not overwritten
    // with eigenvectors.
    let mut buf: Vec<f64> = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            buf[i + j * n] = a[[i, j]];
        }
    }

    let uplo_lapack: c_char = match uplo {
        Uplo::Upper => b'L' as c_char,
        Uplo::Lower => b'U' as c_char,
    };
    let jobz: c_char = b'N' as c_char; // eigenvalues only
    let n_i = n as c_int;

    let mut evals: Vec<f64> = vec![0.0; n];
    let mut info: c_int = 0;

    let mut work_query = [0.0f64; 1];
    let mut iwork_query = [0 as c_int; 1];
    unsafe {
        lapack_sys::dsyevd_(
            &jobz,
            &uplo_lapack,
            &n_i,
            buf.as_mut_ptr(),
            &n_i,
            evals.as_mut_ptr(),
            work_query.as_mut_ptr(),
            &(-1 as c_int),
            iwork_query.as_mut_ptr(),
            &(-1 as c_int),
            &mut info,
        );
    }
    if info != 0 {
        return Err(FerricError::Lapack(format!(
            "eigvalsh_dc: dsyevd_ workspace query failed (info={info})"
        )));
    }
    // jobz='N' floors: lwork ≥ 2n+1, liwork ≥ 1.
    let lwork = (work_query[0] as usize).max(2 * n + 1);
    let liwork = (iwork_query[0] as usize).max(1);

    let mut work: Vec<f64> = vec![0.0; lwork];
    let mut iwork: Vec<c_int> = vec![0; liwork];
    let lwork_i = lwork as c_int;
    let liwork_i = liwork as c_int;

    unsafe {
        lapack_sys::dsyevd_(
            &jobz,
            &uplo_lapack,
            &n_i,
            buf.as_mut_ptr(),
            &n_i,
            evals.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork_i,
            iwork.as_mut_ptr(),
            &liwork_i,
            &mut info,
        );
    }
    if info != 0 {
        return Err(FerricError::Lapack(format!(
            "eigvalsh_dc: dsyevd_ failed to converge or bad argument (info={info})"
        )));
    }

    Ok(evals)
}

/// Output-column width of one [`par_gemm`] task. Fixed (not derived from the
/// thread count) so the blocking, and hence every bit of the result, is the
/// same on any number of threads.
pub const PAR_GEMM_COL_BLOCK: usize = 128;

/// Strides under which `ndarray` hands an `m × n` view to BLAS, for a view of
/// one row or one column, or `None` for any other shape.
fn blas_strides((m, n): (usize, usize), strides: &[isize]) -> Option<(usize, usize)> {
    match (m, n) {
        (_, 1) if m > 1 => usize::try_from(strides[0]).ok().map(|s| (s, 1)),
        (1, _) if n > 1 => match strides[1] {
            1 => Some((n, 1)),
            s => usize::try_from(s).ok().map(|s| (1, s)),
        },
        (1, 1) => Some((1, 1)),
        _ => None,
    }
    .filter(|&(s0, s1)| s0 > 0 && s1 > 0)
}

/// `c = alpha · a · b + beta · c` through BLAS, whatever the views were cut
/// from.
///
/// `ndarray` gives an axis cut down to one element the stride 0, and
/// [`general_mat_mul`](ndarray::linalg::general_mat_mul) does not hand such a
/// view to BLAS: the product runs in `matrixmultiply`, which packs a copy of
/// `b` on the heap (uncharged, as large as `b`) and rounds differently from
/// the same product on a view that was not cut. The stride of an axis of one
/// element is never used, so this sets it to one BLAS takes.
pub fn gemm<A, B, C>(
    alpha: f64,
    a: &ArrayBase<A, Ix2>,
    b: &ArrayBase<B, Ix2>,
    beta: f64,
    c: &mut ArrayBase<C, Ix2>,
) where
    A: Data<Elem = f64>,
    B: Data<Elem = f64>,
    C: DataMut<Elem = f64>,
{
    use ndarray::ShapeBuilder;
    fn cut<S: Data<Elem = f64>>(x: &ArrayBase<S, Ix2>) -> ArrayView2<'_, f64> {
        match blas_strides(x.dim(), x.strides()) {
            // SAFETY: the elements of `x`, borrowed as long as `x` is: only the
            // stride of an axis of one element can differ.
            Some(s) => unsafe { ArrayView2::from_shape_ptr(x.dim().strides(s), x.as_ptr()) },
            None => x.view(),
        }
    }
    let (a, b) = (cut(a), cut(b));
    let dim = c.dim();
    match blas_strides(dim, c.strides()) {
        Some(s) => {
            // SAFETY: as above, and `c` is borrowed mutably for the call.
            let mut c =
                unsafe { ndarray::ArrayViewMut2::from_shape_ptr(dim.strides(s), c.as_mut_ptr()) };
            ndarray::linalg::general_mat_mul(alpha, &a, &b, beta, &mut c);
        }
        None => ndarray::linalg::general_mat_mul(alpha, &a, &b, beta, c),
    }
}

/// `c = alpha · a · b + beta · c`, with `c` (and `b`) split into fixed-width
/// column blocks computed in place, in parallel on the rayon pool, one
/// single-threaded BLAS GEMM per block (no temporary beyond BLAS's own).
///
/// For large products that run outside any rayon region (metric functions,
/// gradient weights, the RI-MP2 V^-1/2 dressing) and would otherwise use one
/// core under ferric's one-thread-BLAS convention. Every element comes from
/// one block's GEMM over a full row of `a` and a column of `b`, so the result
/// does not depend on the thread count.
///
/// The blocks are [`Exec`] tiles: they run at one BLAS
/// thread whatever the caller's count, so a caller inside a raised
/// serial-section scope (ferric-gw's `mo_b` raises around the RI-MP2 MO
/// stream) does not multiply rayon workers by BLAS threads, and inside another
/// tile they run one after another on its thread, with the same bits.
pub fn par_gemm(
    alpha: f64,
    a: &ArrayView2<'_, f64>,
    b: &ArrayView2<'_, f64>,
    beta: f64,
    c: &mut Array2<f64>,
) {
    par_gemm_into(alpha, a, b, beta, c.view_mut());
}

/// [`par_gemm`] into a mutable view (a row band of a larger output, say),
/// with the same fixed column blocking and so the same bits.
pub fn par_gemm_into(
    alpha: f64,
    a: &ArrayView2<'_, f64>,
    b: &ArrayView2<'_, f64>,
    beta: f64,
    c: ndarray::ArrayViewMut2<'_, f64>,
) {
    assert_eq!(a.ncols(), b.nrows(), "par_gemm: inner dimensions differ");
    assert_eq!(c.dim(), (a.nrows(), b.ncols()), "par_gemm: output shape");
    par_columns(b, c, PAR_GEMM_COL_BLOCK, |bb, mut cb| {
        gemm(alpha, a, &bb, beta, &mut cb)
    });
}

/// Call `f(b_block, c_block)` for every block of `block` columns (counted from
/// column 0) of `b` and `c`, as [`Exec`] tiles: the column
/// fan-out of [`par_gemm`], for a caller that also blocks its rows.
///
/// # Panics
/// If `b` and `c` have different column counts.
pub fn par_columns(
    b: &ArrayView2<'_, f64>,
    mut c: ndarray::ArrayViewMut2<'_, f64>,
    block: usize,
    f: impl Fn(ArrayView2<'_, f64>, ndarray::ArrayViewMut2<'_, f64>) + Sync + Send,
) {
    assert_eq!(b.ncols(), c.ncols(), "par_columns: column counts differ");
    let block = block.max(1);
    let blocks: Vec<_> = c
        .axis_chunks_iter_mut(Axis(1), block)
        .zip(b.axis_chunks_iter(Axis(1), block))
        .collect();
    Exec::until_migrated().tiles_into(blocks, |(cb, bb)| {
        par_gemm_probe::record();
        f(bb, cb)
    });
}

/// Test probe for [`par_gemm`]: how many column blocks ran, and the largest
/// OpenBLAS thread count any block saw. Read by tests that check a call site
/// goes through `par_gemm` and that its blocks ran at one BLAS thread.
#[doc(hidden)]
pub mod par_gemm_probe {
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Column blocks computed since the last [`reset`].
    pub static BLOCKS: AtomicUsize = AtomicUsize::new(0);
    /// Largest `openblas_get_num_threads()` seen inside a block since the
    /// last [`reset`].
    pub static MAX_BLAS_THREADS: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn record() {
        BLOCKS.fetch_add(1, Ordering::Relaxed);
        MAX_BLAS_THREADS.fetch_max(
            crate::blas_threads::current_blas_threads(),
            Ordering::Relaxed,
        );
    }

    /// Zero both counters.
    pub fn reset() {
        BLOCKS.store(0, Ordering::Relaxed);
        MAX_BLAS_THREADS.store(0, Ordering::Relaxed);
    }
}

/// `ln det(A)` for a real matrix with a **positive** determinant, via LU
/// factorization (`dgetrf_`).
///
/// # Why this exists
///
/// The RPA correlation energy is a *trace* functional of the dielectric
/// matrix: `Σ_α [ln λ_α + (1 − λ_α)]`. Both terms are basis-invariant, so the
/// individual eigenvalues are never needed — `Σ_α ln λ_α ≡ ln det(ε)` and
/// `Σ_α (1 − λ_α) ≡ tr(I − ε)` (the trace is available for free from the
/// diagonal). LU is ~2/3·n³ flops versus ~4/3·n³ for the eigenvalue-only
/// divide-and-conquer `dsyevd_`, so routing the energy through this function
/// roughly halves the diagonalization slice of the quadrature loop. This is
/// the same formulation PySCF uses (`pyscf/gw/rpa.py`: `np.log(np.linalg.det(
/// ...))`).
///
/// # Layout note
///
/// Unlike [`eigh_dc`]/[`eigvalsh_dc`], `dgetrf_` reads the **whole** matrix,
/// not one triangle — so the row-major/column-major distinction matters in
/// general. It does not matter for the intended caller: `det(Aᵀ) = det(A)`,
/// and reinterpreting a row-major buffer as column-major *is* transposition.
/// So `ln det` is identical either way, for symmetric AND non-symmetric input,
/// and this function copies the buffer straight across without transposing.
/// (Pivoting differs between A and Aᵀ, but the signed determinant does not.)
///
/// # Sign handling
///
/// `det(A) = (−1)^(#row swaps) · Π_i U_ii`. A physically-sensible dielectric
/// matrix at imaginary frequency is positive-definite, so every `U_ii > 0` and
/// the determinant is positive. If the accumulated sign comes out negative, or
/// any `U_ii` is exactly zero (`info > 0`, exactly singular), `ln det` is not a
/// real number: this returns [`FerricError::Lapack`] rather than silently
/// producing `NaN`/`-inf`. A non-finite result likewise errors — a NaN/Inf
/// dielectric (e.g. from a near-degenerate reference poisoning χ₀) must surface
/// as `Err`, per the repo's dielectric-solve reliability convention.
pub fn logdet_lu(a: &Array2<f64>) -> Result<f64, FerricError> {
    let (nrows, ncols) = a.dim();
    if nrows != ncols {
        return Err(FerricError::Lapack(format!(
            "logdet_lu: matrix must be square, got {nrows}x{ncols}"
        )));
    }
    let n = nrows;
    if n == 0 {
        // det(empty) = 1 by convention → ln det = 0.
        return Ok(0.0);
    }

    // Straight buffer copy (no transpose): see the layout note above — LAPACK
    // sees Aᵀ, and det(Aᵀ) = det(A).
    let mut buf: Vec<f64> = Vec::with_capacity(n * n);
    for row in a.rows() {
        buf.extend(row.iter().copied());
    }

    let n_i = n as c_int;
    let mut ipiv: Vec<c_int> = vec![0; n];
    let mut info: c_int = 0;

    unsafe {
        lapack_sys::dgetrf_(
            &n_i,
            &n_i,
            buf.as_mut_ptr(),
            &n_i,
            ipiv.as_mut_ptr(),
            &mut info,
        );
    }
    if info < 0 {
        return Err(FerricError::Lapack(format!(
            "logdet_lu: dgetrf_ bad argument (info={info})"
        )));
    }
    if info > 0 {
        return Err(FerricError::Lapack(format!(
            "logdet_lu: matrix is exactly singular (U[{i},{i}] = 0, dgetrf_ info={info}); \
             ln det is undefined",
            i = info - 1
        )));
    }

    // det = (−1)^(#swaps) · Π U_ii. `ipiv` is 1-based; entry j records a swap
    // of row j with row ipiv[j], and only ipiv[j] != j+1 counts as a swap.
    let mut negative = false;
    for (j, &p) in ipiv.iter().enumerate() {
        if p != (j as c_int) + 1 {
            negative = !negative;
        }
    }

    let mut log_abs_det = 0.0f64;
    for i in 0..n {
        // Column-major diagonal: U_ii lives at buf[i + i*n].
        let u_ii = buf[i + i * n];
        if u_ii < 0.0 {
            negative = !negative;
        }
        log_abs_det += u_ii.abs().ln();
    }

    if negative {
        return Err(FerricError::Lapack(
            "logdet_lu: determinant is negative — ln det is undefined over the reals \
             (a dielectric matrix at imaginary frequency must be positive-definite)"
                .to_string(),
        ));
    }
    if !log_abs_det.is_finite() {
        return Err(FerricError::Lapack(format!(
            "logdet_lu: non-finite ln det ({log_abs_det}) — NaN/Inf or numerically \
             singular input matrix"
        )));
    }

    Ok(log_abs_det)
}

/// `L⁻¹` for the Cholesky factor of a symmetric positive definite matrix,
/// `V = L Lᵀ` (`L` lower triangular), by LAPACK `dpotrf_` + `dtrtri_`.
///
/// Returns the lower-triangular `L⁻¹` with the strict upper triangle zero, so
/// `L⁻¹ V L⁻ᵀ = I` and `(L⁻¹)ᵀ L⁻¹ = V⁻¹`. This is the RI metric factor every
/// `B = L⁻¹ (P|ia)` builder uses (`ferric_mo::metric::cholesky_inverse_sqrt`).
///
/// Layout: the row-major buffer of a symmetric `V` is its column-major buffer,
/// so `dpotrf_('U')` factors `V = Uᵀ U` in place with `U` upper triangular in
/// column-major order. Read back row-major, that triangle is `Uᵀ = L`.
/// `dtrtri_('U')` then overwrites it with `U⁻¹`, whose row-major reading is
/// `U⁻ᵀ = L⁻¹`. The other triangle still holds input entries and is zeroed.
///
/// A matrix that is not positive definite (`dpotrf_` info > 0) is an error,
/// not a panic. Threading is whatever the caller's OpenBLAS count is.
pub fn cholesky_inverse_lower(v: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let (n, ncols) = v.dim();
    if n != ncols {
        return Err(FerricError::Lapack(format!(
            "cholesky_inverse_lower: matrix must be square, got {n}x{ncols}"
        )));
    }
    if n == 0 {
        return Ok(Array2::zeros((0, 0)));
    }
    let mut buf: Vec<f64> = v.as_standard_layout().iter().copied().collect();
    let n_i = n as c_int;
    let uplo: c_char = b'U' as c_char;
    let diag: c_char = b'N' as c_char;
    let mut info: c_int = 0;
    unsafe {
        lapack_sys::dpotrf_(&uplo, &n_i, buf.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        return Err(FerricError::Lapack(format!(
            "Cholesky on (P|Q): dpotrf_ info={info} (the leading minor of order {info} \
             is not positive definite)"
        )));
    }
    unsafe {
        lapack_sys::dtrtri_(&uplo, &diag, &n_i, buf.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        return Err(FerricError::Lapack(format!(
            "cholesky_inverse_lower: dtrtri_ info={info} (singular Cholesky factor)"
        )));
    }
    let mut out = Array2::from_shape_vec((n, n), buf)
        .map_err(|e| FerricError::Lapack(format!("cholesky_inverse_lower: reshape: {e}")))?;
    for i in 0..n {
        for j in (i + 1)..n {
            out[[i, j]] = 0.0;
        }
    }
    Ok(out)
}

/// Right-hand-side columns per task of [`CholeskyFactor::solve_in_place`].
/// Fixed (not derived from the thread count) so the blocking, and hence every
/// bit of the result, is the same on any number of threads.
pub const CHOL_SOLVE_COL_BLOCK: usize = 256;

/// The Cholesky factor of a symmetric positive definite matrix (LAPACK
/// `dpotrf_`), kept to solve `V X = B` for many right-hand sides by
/// [`CholeskyFactor::solve_in_place`] (two `dtrsm_`, blocked over the rayon
/// pool).
///
/// Solving is backward stable: `X` carries a forward error of about
/// `κ(V) ε |X|`. Multiplying by an explicit `V⁻¹` instead rounds to about
/// `κ(V) ε |V⁻¹| |B|`, which is far larger when `B` lies mostly in the
/// large-eigenvalue modes of `V` (a fitted RI integral against its Coulomb
/// metric), and that rounding does not vary smoothly with the inputs.
pub struct CholeskyFactor {
    n: usize,
    /// `dpotrf_('U')` output: column-major `U` with `V = Uᵀ U`.
    buf: Vec<f64>,
}

impl CholeskyFactor {
    /// Factor `v`. A matrix that is not positive definite is an error.
    pub fn new(v: &Array2<f64>) -> Result<Self, FerricError> {
        Self::of(v.as_standard_layout().into_owned())
    }

    /// [`CholeskyFactor::new`] in the memory of `v`.
    pub fn of(v: Array2<f64>) -> Result<Self, FerricError> {
        let (n, ncols) = v.dim();
        if n != ncols {
            return Err(FerricError::Lapack(format!(
                "CholeskyFactor: matrix must be square, got {n}x{ncols}"
            )));
        }
        // Symmetric: the row-major buffer is the column-major one.
        let v = match v.is_standard_layout() {
            true => v,
            false => v.as_standard_layout().into_owned(),
        };
        let (mut buf, offset) = v.into_raw_vec_and_offset();
        if offset.is_some_and(|o| o > 0) || buf.len() != n * n {
            buf = buf[offset.unwrap_or(0)..][..n * n].to_vec();
        }
        if n > 0 {
            let n_i = n as c_int;
            let uplo: c_char = b'U' as c_char;
            let mut info: c_int = 0;
            unsafe {
                lapack_sys::dpotrf_(&uplo, &n_i, buf.as_mut_ptr(), &n_i, &mut info);
            }
            if info != 0 {
                return Err(FerricError::Lapack(format!(
                    "CholeskyFactor: dpotrf_ info={info} (the leading minor of order {info} \
                     is not positive definite)"
                )));
            }
        }
        Ok(Self { n, buf })
    }

    /// `B ← V⁻¹ B` in place, for an `(n, k)` view with unit column stride (a
    /// row-major array or a column band of one).
    ///
    /// Read with leading dimension = its row stride, `B`'s buffer is the
    /// column-major `(k, n)` matrix `Bᵀ`, and `Xᵀ = Bᵀ V⁻¹ = Bᵀ U⁻¹ U⁻ᵀ` is two
    /// right-side triangular solves on it (`dtrsm_('R', 'U', 'N')` then
    /// `'T'`), with the factor in the column-major layout `dpotrf_` left it in:
    /// no copy, no transpose, no second buffer. The columns of `B` are
    /// independent right-hand sides, so fixed blocks of
    /// [`CHOL_SOLVE_COL_BLOCK`] columns are solved in parallel on the rayon
    /// pool at one BLAS thread each (the [`par_gemm`] schedule); the result does
    /// not depend on the thread count. Backward stable like `dpotrs_`.
    pub fn solve_in_place(&self, mut b: ArrayViewMut2<'_, f64>) -> Result<(), FerricError> {
        let (n, k) = b.dim();
        if n != self.n {
            return Err(FerricError::Lapack(format!(
                "CholeskyFactor::solve_in_place: right-hand side has {n} rows, factor is {}",
                self.n
            )));
        }
        if n == 0 || k == 0 {
            return Ok(());
        }
        let (rs, cs) = (b.strides()[0], b.strides()[1]);
        if (k > 1 && cs != 1) || (n > 1 && (rs < 0 || (rs as usize) < k)) {
            return Err(FerricError::Lapack(format!(
                "CholeskyFactor::solve_in_place: needs unit column stride and row stride >= \
                 {k}, got strides ({rs}, {cs})"
            )));
        }
        let ld = if n > 1 { rs as usize } else { k };
        let blocks: Vec<ArrayViewMut2<'_, f64>> = b
            .axis_chunks_iter_mut(Axis(1), CHOL_SOLVE_COL_BLOCK)
            .collect();
        let (n_i, ld_i) = (n as c_int, ld as c_int);
        let one = 1.0f64;
        Exec::until_migrated().tiles_into(blocks, |mut blk| {
            let m_i = blk.ncols() as c_int;
            let ptr = blk.as_mut_ptr();
            for transa in [c"N", c"T"] {
                // SAFETY: `ptr` addresses the block's `m` columns of each
                // of the `n` rows (column-major m × n, ldb = ld >= m);
                // blocks are disjoint, the factor is n × n (lda = n) and
                // only read; every dimension fits i32.
                unsafe {
                    crate::blas_ffi::dtrsm_(
                        c"R".as_ptr().cast::<u8>(),
                        c"U".as_ptr().cast::<u8>(),
                        transa.as_ptr().cast::<u8>(),
                        c"N".as_ptr().cast::<u8>(),
                        &m_i,
                        &n_i,
                        &one,
                        self.buf.as_ptr(),
                        &n_i,
                        ptr,
                        &ld_i,
                    );
                }
            }
        });
        Ok(())
    }

    /// `X = V⁻¹ B` by `dpotrs_` on a transposed copy of `B`: the route
    /// [`Self::solve_in_place`] replaced, kept as its test oracle (an
    /// independent schedule of the same backward-stable solve). Holds two
    /// `(n, k)` buffers at the peak; threading is the caller's OpenBLAS count.
    #[doc(hidden)]
    pub fn solve_by_dpotrs(&self, b: Array2<f64>) -> Result<Array2<f64>, FerricError> {
        let (n, k) = b.dim();
        if n != self.n {
            return Err(FerricError::Lapack(format!(
                "CholeskyFactor::solve: right-hand side has {n} rows, factor is {}",
                self.n
            )));
        }
        if n == 0 || k == 0 {
            return Ok(b);
        }
        // Row-major (k, n) Bᵀ is column-major (n, k) B, ldb = n.
        let mut bt: Vec<f64> = b.t().iter().copied().collect();
        drop(b);
        let (n_i, k_i) = (n as c_int, k as c_int);
        let uplo: c_char = b'U' as c_char;
        let mut info: c_int = 0;
        unsafe {
            lapack_sys::dpotrs_(
                &uplo,
                &n_i,
                &k_i,
                self.buf.as_ptr(),
                &n_i,
                bt.as_mut_ptr(),
                &n_i,
                &mut info,
            );
        }
        if info != 0 {
            return Err(FerricError::Lapack(format!(
                "CholeskyFactor::solve: dpotrs_ info={info}"
            )));
        }
        let xt = Array2::from_shape_vec((k, n), bt)
            .map_err(|e| FerricError::Lapack(format!("CholeskyFactor::solve: reshape: {e}")))?;
        Ok(xt.t().as_standard_layout().into_owned())
    }
}

/// `A^{1/2} = U diag(√λ) Uᵀ` for a symmetric positive definite `A` (the
/// overlap `S^{1/2}` of Löwdin orthogonalization), through [`eigh_dc`]. A
/// symmetric matrix function, so the degenerate-subspace freedom of the
/// eigensolver does not reach the result. An eigenvalue `<= 0` is an error
/// (linear dependence), not a NaN.
pub fn symmetric_sqrt(a: &Array2<f64>) -> Result<Array2<f64>, FerricError> {
    let (evals, evecs) = eigh_dc(a, Uplo::Upper)?;
    if let Some(&lmin) = evals.first() {
        if lmin <= 0.0 {
            return Err(FerricError::Lapack(format!(
                "symmetric_sqrt: eigenvalue {lmin:e} <= 0 (linear dependence)"
            )));
        }
    }
    let mut us = evecs.clone();
    for (mut col, &l) in us.axis_iter_mut(Axis(1)).zip(&evals) {
        col *= l.sqrt();
    }
    Ok(us.dot(&evecs.t()))
}

/// A reference sum for checking a contraction: `(Σ t, Σ |t|)` with the sum
/// compensated (Neumaier), so its own error is `≈ 2u·Σ|t|` independent of
/// the term count. A floating-point evaluation of the same sum in any order
/// over `n` terms is within `γ_n·Σ|t|` (`γ_n = n·u/(1 − n·u)`, `u = 2⁻⁵³`)
/// of the exact value, which is what [`contraction_tolerance`] returns.
pub fn compensated_sum_with_abs(terms: impl IntoIterator<Item = f64>) -> (f64, f64) {
    let (mut s, mut c, mut a) = (0.0_f64, 0.0_f64, 0.0_f64);
    for t in terms {
        let u = s + t;
        c += if s.abs() >= t.abs() {
            (s - u) + t
        } else {
            (t - u) + s
        };
        s = u;
        a += t.abs();
    }
    (s + c, a)
}

/// The a-priori error bound of an `n`-term floating-point sum whose terms
/// have absolute sum `abs_sum` (each term itself a product of `factors`
/// rounded numbers): `γ_{n + factors}·abs_sum` plus the reference's own
/// `2u·abs_sum`. A contraction evaluated in any summation order and any
/// blocking is within it of [`compensated_sum_with_abs`]'s value.
pub fn contraction_tolerance(n_terms: usize, factors: usize, abs_sum: f64) -> f64 {
    let u = f64::EPSILON / 2.0;
    let nu = (n_terms + factors) as f64 * u;
    (nu / (1.0 - nu) + 2.0 * u) * abs_sum
}

/// `a.max(b)` that PROPAGATES NaN. `f64::max` returns the non-NaN operand, so
/// `fold(0.0, f64::max)` over a vector holding a NaN reads as the largest
/// finite element, and a `max_residual < tol` test passes on a broken vector.
/// Reduce residuals, deviations and gradients with this one:
/// `v.iter().map(|x| x.abs()).fold(0.0, max_or_nan)`.
pub fn max_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// `max |x|` over `values`, `0.0` when empty, NaN when any element is NaN
/// (see [`max_or_nan`]). The reduction for residuals, gradients and
/// deviations that a tolerance test reads.
pub fn max_abs_or_nan<'a>(values: impl IntoIterator<Item = &'a f64>) -> f64 {
    values.into_iter().fold(0.0, |m, v| max_or_nan(m, v.abs()))
}

#[cfg(test)]
mod gemm_tests {
    use super::*;
    use ndarray::{s, ShapeBuilder};

    /// One row or one column cut from a larger array has the bits of the same
    /// row or column on its own, in either memory order.
    #[test]
    fn a_cut_row_or_column_has_the_bits_of_a_whole_one() {
        let mat = |m: usize, n: usize, seed: f64, by_cols: bool| {
            Array2::from_shape_fn((m, n).set_f(by_cols), |(i, j)| {
                ((i * 37 + j * 11) as f64 * 0.731 + seed).sin()
            })
        };
        let k = 70;
        for (m, n) in [(1, 45), (45, 1), (1, 1)] {
            for by_cols in [false, true] {
                let a = mat(m + 3, k, 0.3, by_cols);
                let b = mat(k, n + 3, 1.1, by_cols);
                let (av, bv) = (a.slice(s![1..=m, ..]), b.slice(s![.., 2..n + 2]));
                let (ao, bo) = (av.to_owned(), bv.to_owned());
                let mut whole = mat(m, n, 2.0, false);
                let mut wide = mat(m + 2, n + 2, 9.0, by_cols);
                wide.slice_mut(s![1..=m, 1..=n]).assign(&whole);
                let around = wide.clone();
                gemm(0.5, &ao.view(), &bo.view(), 2.0, &mut whole.view_mut());
                gemm(0.5, &av, &bv, 2.0, &mut wide.slice_mut(s![1..=m, 1..=n]));
                let plain = &around.slice(s![1..=m, 1..=n]) * 2.0 + ao.dot(&bo) * 0.5;
                assert!((&whole - &plain).iter().all(|d| d.abs() < 1e-13));
                let got = wide.slice(s![1..=m, 1..=n]).to_owned();
                if by_cols {
                    // BLAS may take the transposes for a column-major output.
                    assert!((&got - &whole).iter().all(|d| d.abs() < 1e-13));
                } else {
                    assert!(got == whole, "{m}x{n}");
                }
                // Nothing beside the block is written.
                wide.slice_mut(s![1..=m, 1..=n])
                    .assign(&around.slice(s![1..=m, 1..=n]));
                assert!(wide == around, "{m}x{n}: wrote outside the output");
            }
        }
    }
}

#[cfg(test)]
mod max_or_nan_tests {
    use super::{max_abs_or_nan, max_or_nan};

    #[test]
    fn max_abs_or_nan_reads_signs_empties_and_nans() {
        assert_eq!(max_abs_or_nan(&[0.5, -2.0, 1.0]), 2.0);
        assert_eq!(max_abs_or_nan(&[] as &[f64]), 0.0);
        assert!(max_abs_or_nan(&[1.0, f64::NAN, -3.0]).is_nan());
        assert!(max_abs_or_nan(&[f64::NAN]).is_nan());
    }

    #[test]
    fn a_nan_anywhere_survives_the_reduction_and_fails_a_tolerance_test() {
        let v = [1e-9, f64::NAN, 3e-9, 2e-9];
        // The mistake this replaces: the NaN is dropped and 3e-9 passes.
        assert_eq!(v.iter().copied().fold(0.0, f64::max), 3e-9);
        for order in [v.to_vec(), v.iter().rev().copied().collect::<Vec<_>>()] {
            let m = order.iter().copied().fold(0.0, max_or_nan);
            assert!(m.is_nan());
            assert!(!(m < 1e-6), "a NaN maximum must fail `max < tol`");
        }
    }

    #[test]
    fn without_a_nan_it_is_the_maximum() {
        assert_eq!(max_or_nan(1e-9, 1e-12), 1e-9);
        assert_eq!(max_or_nan(0.0, 2.5), 2.5);
        assert_eq!([0.5, 2.0, 1.0].iter().copied().fold(0.0, max_or_nan), 2.0);
        assert_eq!(max_or_nan(f64::INFINITY, 1.0), f64::INFINITY);
    }
}

#[cfg(test)]
mod cholesky_inverse_tests {
    use super::*;

    fn spd(n: usize, seed: u64) -> Array2<f64> {
        let mut s = seed;
        let m = Array2::from_shape_fn((n, n), |_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        });
        m.dot(&m.t()) + Array2::<f64>::eye(n) * (n as f64)
    }

    /// `L⁻¹` is lower triangular and whitens `V`, checked against the textbook
    /// scalar forward substitution on an explicit factor (an independent route).
    #[test]
    fn cholesky_inverse_lower_whitens_and_matches_forward_substitution() {
        let n = 37;
        let v = spd(n, 5);
        let li = cholesky_inverse_lower(&v).unwrap();
        for i in 0..n {
            for j in (i + 1)..n {
                assert_eq!(li[[i, j]], 0.0);
            }
        }
        let w = li.dot(&v).dot(&li.t()) - Array2::<f64>::eye(n);
        let err = w.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        assert!(err < 1e-12, "L^-1 V L^-T - I = {err:e}");
        // scalar Cholesky + forward substitution
        let mut l = Array2::<f64>::zeros((n, n));
        for j in 0..n {
            let mut d = v[[j, j]];
            for k in 0..j {
                d -= l[[j, k]] * l[[j, k]];
            }
            l[[j, j]] = d.sqrt();
            for i in (j + 1)..n {
                let mut s = v[[i, j]];
                for k in 0..j {
                    s -= l[[i, k]] * l[[j, k]];
                }
                l[[i, j]] = s / l[[j, j]];
            }
        }
        let mut want = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            want[[i, i]] = 1.0 / l[[i, i]];
            for j in (0..i).rev() {
                let s: f64 = (j..i).map(|k| l[[i, k]] * want[[k, j]]).sum();
                want[[i, j]] = -s / l[[i, i]];
            }
        }
        let d = (&li - &want).iter().fold(0.0f64, |a, x| a.max(x.abs()));
        assert!(d < 1e-13, "LAPACK vs scalar L^-1: {d:e}");
    }

    #[test]
    fn symmetric_sqrt_squares_back() {
        let v = spd(23, 9);
        let h = symmetric_sqrt(&v).unwrap();
        let e = (&h.dot(&h) - &v).iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let asym = (&h - &h.t()).iter().fold(0.0f64, |a, x| a.max(x.abs()));
        assert!(e < 1e-11 && asym < 1e-12, "{e:e} {asym:e}");
        let mut bad = v.clone();
        bad[[0, 0]] = -1e3;
        assert!(symmetric_sqrt(&bad).is_err());
    }

    #[test]
    fn cholesky_inverse_lower_refuses_an_indefinite_matrix() {
        let mut v = spd(6, 1);
        v[[3, 3]] = -1.0;
        assert!(cholesky_inverse_lower(&v).is_err());
        assert!(CholeskyFactor::new(&v).is_err());
    }

    /// `CholeskyFactor::solve_by_dpotrs` of a non-square right-hand side (`n = 29`,
    /// `k = 11`, catching a row/column-major slip) against the explicit
    /// `L⁻ᵀ L⁻¹ B` of the independently tested [`cholesky_inverse_lower`], and
    /// its residual `V X − B`.
    #[test]
    fn cholesky_factor_solve_matches_the_inverse_and_has_a_small_residual() {
        let (n, k) = (29, 11);
        let v = spd(n, 3);
        let b = spd(n, 4).slice(ndarray::s![.., ..k]).to_owned();
        let x = CholeskyFactor::new(&v)
            .unwrap()
            .solve_by_dpotrs(b.clone())
            .unwrap();
        assert_eq!(x.dim(), (n, k));
        let li = cholesky_inverse_lower(&v).unwrap();
        let want = li.t().dot(&li.dot(&b));
        let d = (&x - &want).iter().fold(0.0f64, |a, e| a.max(e.abs()));
        let r = (&v.dot(&x) - &b).iter().fold(0.0f64, |a, e| a.max(e.abs()));
        assert!(
            d < 1e-13 && r < 1e-12,
            "solve vs inverse {d:e}, residual {r:e}"
        );
        assert!(CholeskyFactor::new(&v)
            .unwrap()
            .solve_by_dpotrs(b.t().to_owned())
            .is_err());
    }
}

#[cfg(test)]
mod eigh_dc_size_tests {
    use super::*;

    /// The largest size whose `dsyevd_` workspace fits a 32-bit integer, and that
    /// the solver used beyond it gives the same eigenpairs.
    #[test]
    fn eigh_dc_beyond_the_dsyevd_workspace_limit() {
        assert!(dsyevd_workspace_fits(32766));
        assert!(!dsyevd_workspace_fits(32767));
        assert!(!dsyevd_workspace_fits(usize::MAX / 8));
        let n = 40;
        let a: Vec<f64> = (0..n * n)
            .map(|k| ((k / n * (k % n)) as f64 * 0.37 + (k / n + k % n) as f64).sin())
            .collect();
        let uplo = b'L' as c_char;
        let (mut dc, mut qr) = (a.clone(), a.clone());
        let w = dsyevd_in_place(&mut dc, n, uplo).unwrap();
        let w_qr = dsyev_in_place(&mut qr, n, uplo).unwrap();
        for j in 0..n {
            assert!((w[j] - w_qr[j]).abs() < 1e-12 * n as f64, "level {j}");
            for i in 0..n {
                let av: f64 = (0..n).map(|k| a[i + k * n] * qr[k + j * n]).sum();
                assert!((av - w_qr[j] * qr[i + j * n]).abs() < 1e-12 * n as f64);
            }
        }
    }
}
