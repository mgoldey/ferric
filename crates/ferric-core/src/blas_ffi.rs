//! Raw Fortran BLAS level-2/3 bindings shared across the workspace.
//!
//! A few hot paths call BLAS directly instead of through `ndarray`'s `dot`
//! (which only reaches `dgemm`): symmetric rank-k updates (`dsyrk`),
//! symmetric multiplies (`dsymm`), triangular multiplies (`dtrmm`), and
//! GEMV/GEMM on strided sub-blocks. Every such call site used to declare its
//! own `extern "C"` block; they all bind to the same OpenBLAS symbols, so the
//! declarations live here once.
//!
//! The library is not linked by this crate. The OpenBLAS backend comes in
//! through `openblas-src` in the crates that call these functions (as for
//! [`crate::blas_threads`]); a binary that never calls them never needs the
//! symbols.
//!
//! All arguments are passed by pointer (Fortran calling convention). The
//! character arguments (`side`, `uplo`, `trans*`, `diag`) are single ASCII
//! bytes; callers pass `b"L\0".as_ptr()` or `&b'L'`. Integer dimensions are
//! LP64 `i32`. Storage is column-major: a row-major `(r, c)` buffer reads as
//! its `(c, r)` transpose with leading dimension `c`.
//!
//! # Safety
//!
//! Every function is `unsafe`: the caller guarantees each pointer is valid
//! for the extent BLAS reads or writes (`lda`/`ldb`/`ldc` times the relevant
//! column count), that the output does not alias an input, and that every
//! dimension fits in `i32`.

unsafe extern "C" {
    /// `C := alpha·op(A)·op(B) + beta·C`.
    pub fn dgemm_(
        transa: *const u8,
        transb: *const u8,
        m: *const i32,
        n: *const i32,
        k: *const i32,
        alpha: *const f64,
        a: *const f64,
        lda: *const i32,
        b: *const f64,
        ldb: *const i32,
        beta: *const f64,
        c: *mut f64,
        ldc: *const i32,
    );

    /// `y := alpha·op(A)·x + beta·y`.
    pub fn dgemv_(
        trans: *const u8,
        m: *const i32,
        n: *const i32,
        alpha: *const f64,
        a: *const f64,
        lda: *const i32,
        x: *const f64,
        incx: *const i32,
        beta: *const f64,
        y: *mut f64,
        incy: *const i32,
    );

    /// `C := alpha·A·B + beta·C` (`side = 'L'`) or `alpha·B·A + beta·C`
    /// (`side = 'R'`) with `A` symmetric (only the `uplo` triangle is read).
    pub fn dsymm_(
        side: *const u8,
        uplo: *const u8,
        m: *const i32,
        n: *const i32,
        alpha: *const f64,
        a: *const f64,
        lda: *const i32,
        b: *const f64,
        ldb: *const i32,
        beta: *const f64,
        c: *mut f64,
        ldc: *const i32,
    );

    /// `C := alpha·A·Aᵀ + beta·C` (`trans = 'N'`) or `alpha·Aᵀ·A + beta·C`
    /// (`trans = 'T'`); only the `uplo` triangle of `C` is written.
    pub fn dsyrk_(
        uplo: *const u8,
        trans: *const u8,
        n: *const i32,
        k: *const i32,
        alpha: *const f64,
        a: *const f64,
        lda: *const i32,
        beta: *const f64,
        c: *mut f64,
        ldc: *const i32,
    );

    /// `B := alpha·op(A)⁻¹·B` (`side = 'L'`) or `alpha·B·op(A)⁻¹`
    /// (`side = 'R'`) with `A` triangular, in place (a triangular solve, never
    /// an explicit inverse).
    pub fn dtrsm_(
        side: *const u8,
        uplo: *const u8,
        transa: *const u8,
        diag: *const u8,
        m: *const i32,
        n: *const i32,
        alpha: *const f64,
        a: *const f64,
        lda: *const i32,
        b: *mut f64,
        ldb: *const i32,
    );

    /// `B := alpha·op(A)·B` (`side = 'L'`) or `alpha·B·op(A)` (`side = 'R'`)
    /// with `A` triangular, in place.
    pub fn dtrmm_(
        side: *const u8,
        uplo: *const u8,
        transa: *const u8,
        diag: *const u8,
        m: *const i32,
        n: *const i32,
        alpha: *const f64,
        a: *const f64,
        lda: *const i32,
        b: *mut f64,
        ldb: *const i32,
    );
}
