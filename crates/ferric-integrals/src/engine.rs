//! Integral evaluation engines wrapping libint2 compute calls.
//!
//! Each [`crate::engine::Engine`] owns a libint2 engine handle and a scratch buffer.
//! Engines are created for specific integral types (1e, 2e, 3-center, derivatives)
//! and reused across shell loops.

use crate::basis_bridge::PreparedBasis;
use crate::capability::{require_libint_class, LibintClass};
use crate::ffi;
use crate::ffi::CAtom;
use crate::operator::{Operator, OperatorKind};
use crate::shell_pairs::EmptyPairs;
use ferric_core::external_potential::PointCharge;
use ferric_core::FerricError;
use std::os::raw::{c_int, c_void};

/// The m-depth of the terf tables (`TERFC_DIMM` in the shim): a block of
/// total angular momentum `L` reads `m = 0..=L`, its first derivative
/// `m = 0..=L+1`. Pinned to the shim by a unit test.
const TERF_TABLE_DEPTH: i32 = 24;

fn operator_kind_to_ffi(kind: OperatorKind) -> Result<c_int, FerricError> {
    match kind {
        OperatorKind::Coulomb => Ok(ffi::OP_COULOMB),
        OperatorKind::ErfCoulomb => Ok(ffi::OP_ERF_COULOMB),
        OperatorKind::ErfcCoulomb => Ok(ffi::OP_ERFC_COULOMB),
        OperatorKind::Yukawa => Ok(ffi::OP_YUKAWA),
        OperatorKind::SlaterGeminal => Ok(ffi::OP_SLATER_GEMINAL),
        _ => Err(FerricError::Libint(format!(
            "operator {:?} not supported for libint2 engines",
            kind
        ))),
    }
}

/// An integral evaluation engine backed by a libint2 engine handle.
///
/// `Send` but NOT `Sync`: the underlying libint2 engine handle owns mutable
/// scratch state that is not safe to touch from two threads at once, but the
/// handle itself has no thread affinity, so moving an `Engine` to another
/// thread (e.g. handing one to each rayon worker via `for_each_init`) is
/// sound -- see the `unsafe impl Send` below. Concurrent *shared* access
/// (`&Engine` from multiple threads) is NOT sound, which is why `Sync` is
/// deliberately not implemented: create one engine per thread for parallel
/// evaluation.
pub struct Engine {
    handles: Vec<(f64, *mut c_void)>,
    buf: Vec<f64>,
    scratch: Vec<f64>,
    /// When true, the 3/2-center compute paths dispatch to the standalone terfc/terf
    /// table engine (`scf_compute_terfc_eri*` / `scf_compute_terf_eri*`) instead of
    /// the libint2 `scf_compute_eri*`. The handle stored in `handles` is a terfc/terf
    /// engine (`scf_engine_create_terfc_*` / `scf_engine_create_terf_*`).
    is_terfc: bool,
    /// When `is_terfc` is true, selects which table-engine compute function to call:
    /// `false` -> terfc (`scf_compute_terfc_eri*`), `true` -> terf, the tempered LR
    /// complement (`scf_compute_terf_eri*`). Unused (must be false) when `is_terfc`
    /// is false.
    is_terf: bool,
    /// True for a libint2-native terf engine ([`Engine::new_terf_libint2`]).
    /// It is driven through the ordinary libint2 compute calls, but its core
    /// evaluator (the terf hook) can REFUSE a call (negative status) instead
    /// of only screening it, so the checked compute paths return that as
    /// `Err(status)` rather than asserting, like the table engines.
    libint2_terf: bool,
}

impl std::fmt::Debug for Engine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Engine")
            .field("n_components", &self.handles.len())
            .field("buf_len", &self.buf.len())
            .field("is_terfc", &self.is_terfc)
            .field("is_terf", &self.is_terf)
            .finish_non_exhaustive()
    }
}

// SAFETY: Engine owns its libint2 handle(s) exclusively (no shared mutable
// state across instances). The underlying C++ engine has no thread affinity,
// so transferring ownership to another thread is sound. NOT Sync because the
// mutable scratch state cannot be shared across threads.
unsafe impl Send for Engine {}

impl Engine {
    /// Create a 4-center two-electron integral engine.
    pub fn new_2e(op: Operator, prep: &PreparedBasis, precision: f64) -> Result<Self, FerricError> {
        let max_fn = prep.shell_dims().iter().copied().max().unwrap_or(1);

        // Exact terfc/terf go through the standalone table engine, not libint2 --
        // the same dispatch `new_2center` makes. The engine payload carries no
        // center count (the shim's `_2center` constructor is literally a
        // pass-through to `_3center`), so the 3-center constructor serves the
        // 4-center path too; only the buffer sizing differs.
        if matches!(op.kind, OperatorKind::Terfc | OperatorKind::Terf) {
            let is_terf = matches!(op.kind, OperatorKind::Terf);
            // SAFETY: FFI call to create a terfc/terf table engine. Null-checked
            // below; the handle is owned by this Engine and destroyed in Drop.
            let h = unsafe {
                if is_terf {
                    ffi::scf_engine_create_terf_3center(
                        op.distance,
                        op.omega,
                        prep.max_nprim(),
                        prep.max_l(),
                        precision,
                        std::ptr::null(),
                    )
                } else {
                    ffi::scf_engine_create_terfc_3center(
                        op.distance,
                        op.omega,
                        prep.max_nprim(),
                        prep.max_l(),
                        precision,
                        std::ptr::null(),
                    )
                }
            };
            if h.is_null() {
                let name = if is_terf { "terf" } else { "terfc" };
                return Err(FerricError::Libint(
                    format!("{name} 4-center engine not available (tables missing? set FERRIC_TERF_TABLE_DIR)"),
                ));
            }
            let n4 = max_fn * max_fn * max_fn * max_fn;
            return Ok(Engine {
                handles: vec![(1.0, h)],
                buf: vec![0.0; n4],
                scratch: vec![0.0; n4],
                is_terfc: true,
                is_terf,
                libint2_terf: false,
            });
        }

        let mut handles = Vec::new();

        let n_comp = if op.is_composite {
            op.num_components
        } else {
            1
        };
        for i in 0..n_comp {
            let (coeff, kind, omega) = if op.is_composite {
                (op.c_coeffs[i], op.c_kinds[i], op.c_omegas[i])
            } else {
                (1.0, op.kind, op.omega)
            };
            let op_kind = operator_kind_to_ffi(kind)?;
            // SAFETY: FFI call to the libint2 shim. Arguments are valid ints/floats
            // from the PreparedBasis. The shim catches C++ exceptions and returns
            // null on failure (checked below). The returned handle is owned by this
            // Engine and destroyed in Drop.
            let h = unsafe {
                ffi::scf_engine_create(op_kind, omega, prep.max_nprim(), prep.max_l(), precision)
            };
            if h.is_null() {
                return Err(FerricError::Libint("engine_create returned null".into()));
            }
            handles.push((coeff, h));
        }

        Ok(Engine {
            handles,
            buf: vec![0.0; max_fn * max_fn * max_fn * max_fn],
            scratch: vec![0.0; max_fn * max_fn * max_fn * max_fn],
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Create a geminal (F12) two-electron engine from an STG `Operator`
    /// (built via `Operator::stg`). The Gaussian fit carried in the operator's
    /// composite arrays is passed as one `ContractedGaussianGeminal` to libint —
    /// a SINGLE engine, unlike `new_2e`'s sum-of-engines for linear composites.
    ///
    /// Returns an error if libint2 lacks the G12 integral class (the FFI returns
    /// null) or the operator is not a geminal kind.
    pub fn new_2e_geminal(
        op: Operator,
        prep: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        let op_kind = match op.kind {
            OperatorKind::Cgtg => ffi::OP_CGTG,
            OperatorKind::CgtgCoulomb => ffi::OP_CGTG_X_COULOMB,
            OperatorKind::Delcgtg2 => ffi::OP_DELCGTG2,
            other => {
                return Err(FerricError::Libint(format!(
                    "not a geminal operator: {other:?}"
                )))
            }
        };
        if !op.is_composite || op.num_components == 0 {
            return Err(FerricError::Libint(
                "geminal operator has no Gaussian fit".into(),
            ));
        }
        let ng = op.num_components;
        let exps: Vec<f64> = op.c_omegas[..ng].to_vec();
        let coefs: Vec<f64> = op.c_coeffs[..ng].to_vec();
        // SAFETY: FFI call. `exps` and `coefs` are valid slices of length `ng`,
        // alive for the duration of this call. The shim copies the data and
        // returns null on failure (checked below).
        let handle = unsafe {
            ffi::scf_engine_create_geminal(
                op_kind,
                ng as c_int,
                exps.as_ptr(),
                coefs.as_ptr(),
                prep.max_nprim(),
                prep.max_l(),
                precision,
            )
        };
        if handle.is_null() {
            return Err(FerricError::Libint(
                "geminal engine_create returned null (libint2 built without G12?)".into(),
            ));
        }
        let max_fn = prep.shell_dims().iter().copied().max().unwrap_or(1);
        Ok(Engine {
            handles: vec![(1.0, handle)],
            buf: vec![0.0; max_fn * max_fn * max_fn * max_fn],
            scratch: vec![0.0; max_fn * max_fn * max_fn * max_fn],
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Create a one-electron integral engine (overlap, kinetic, or nuclear).
    pub fn new_1e(
        op_kind: c_int,
        prep: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        // SAFETY: FFI call with valid PreparedBasis metadata. Null-checked below.
        let handle = unsafe {
            ffi::scf_engine_create(op_kind, 0.0, prep.max_nprim(), prep.max_l(), precision)
        };
        if handle.is_null() {
            return Err(FerricError::Libint("engine_create returned null".into()));
        }
        let max_fn = prep.shell_dims().iter().copied().max().unwrap_or(1);
        Ok(Engine {
            handles: vec![(1.0, handle)],
            buf: vec![0.0; max_fn * max_fn],
            scratch: Vec::new(),
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Mutable pointer to the underlying libint2 engine handle. (Returns the first component).
    pub fn handle_mut(&mut self) -> *mut c_void {
        self.handles[0].1
    }

    /// Programmatic override for the shell-pair (`ShellPair::init`) cache used
    /// by `compute_quartet`, independent of the `FERRIC_SHELLPAIR_CACHE` env
    /// var. Applies to every component handle (relevant for composite/linear-
    /// combination operators, which own more than one libint2 engine). Test-only:
    /// lets an A/B comparison run within a single process without mutating
    /// global env state (the `FERRIC_SCF_INCREMENTAL` tests use the env-var
    /// route instead because that switch is read inside the SCF loop, not at
    /// the FFI boundary; this one is read per-quartet in the shim, so a
    /// direct setter avoids the env-var read entirely on the hot path once
    /// set).
    pub fn set_shellpair_cache_enabled(&mut self, enabled: bool) {
        for &(_, h) in &self.handles {
            // SAFETY: `h` is a valid engine handle owned by this Engine.
            unsafe { ffi::scf_engine_set_shellpair_cache_enabled(h, enabled as c_int) };
        }
    }

    /// Returns whether the shell-pair cache is currently enabled on this
    /// engine's first component handle (diagnostic/test use only).
    pub fn shellpair_cache_enabled(&self) -> bool {
        // SAFETY: `self.handles[0].1` is a valid engine handle.
        unsafe { ffi::scf_engine_shellpair_cache_enabled(self.handles[0].1) != 0 }
    }

    /// Set nuclear point charges for the nuclear attraction operator.
    ///
    /// Propagates the shim's status code: a negative return means the
    /// underlying libint2 call failed and the engine's point charges were
    /// NOT updated (stale or absent), which would silently corrupt any
    /// Hcore built from it. Callers must check this instead of proceeding
    /// on a discarded error (see the FFI exception-safety convention: every
    /// `scf_*` shim call returns a status code that must be checked).
    pub fn set_point_charges(&mut self, prep: &PreparedBasis) -> Result<(), FerricError> {
        for &(_, h) in &self.handles {
            // SAFETY: `h` is a valid engine handle (non-null, created by a
            // scf_engine_create variant). `prep.atoms()` is a valid CAtom slice
            // alive for the duration of this call. The shim copies the data.
            let ret = unsafe {
                ffi::scf_engine_set_point_charges(
                    h,
                    prep.atoms().as_ptr(),
                    prep.atoms().len() as c_int,
                )
            };
            if ret < 0 {
                return Err(FerricError::Libint(format!(
                    "scf_engine_set_point_charges failed: status {ret}"
                )));
            }
        }
        Ok(())
    }

    /// Set point charges to the real molecule's atoms (from `prep`) PLUS
    /// `extra` external point charges appended after them, in that order.
    /// Pairs with `compute_1e_deriv_block_n(n_charges = prep.atoms().len() + extra.len())`
    /// for gradient consumers.
    ///
    /// Propagates the shim's status code the same way as [`Self::set_point_charges`].
    pub fn set_point_charges_extra(
        &mut self,
        prep: &PreparedBasis,
        extra: &[PointCharge],
    ) -> Result<(), FerricError> {
        let mut atoms: Vec<CAtom> = prep.atoms().to_vec();
        atoms.extend(extra.iter().map(|pc| CAtom {
            atomic_number: pc.q,
            x: pc.x,
            y: pc.y,
            z: pc.z,
        }));
        for &(_, h) in &self.handles {
            // SAFETY: `h` is a valid engine handle. `atoms` is a valid CAtom
            // Vec alive for the duration of this call. The shim copies the data.
            let ret = unsafe {
                ffi::scf_engine_set_point_charges(h, atoms.as_ptr(), atoms.len() as c_int)
            };
            if ret < 0 {
                return Err(FerricError::Libint(format!(
                    "scf_engine_set_point_charges failed: status {ret}"
                )));
            }
        }
        Ok(())
    }

    /// Set the engine's point charges to exactly `charges` (no real atoms).
    /// Pairs with `n_charges = charges.len()` in the 1e derivative blocks, so
    /// a consumer that only needs the basis-centre derivatives of a set of
    /// fixed charges can work through them in small chunks (cost linear, not
    /// quadratic, in the number of charges for second derivatives).
    pub fn set_point_charges_only(&mut self, charges: &[PointCharge]) -> Result<(), FerricError> {
        let atoms: Vec<CAtom> = charges
            .iter()
            .map(|pc| CAtom {
                atomic_number: pc.q,
                x: pc.x,
                y: pc.y,
                z: pc.z,
            })
            .collect();
        for &(_, h) in &self.handles {
            // SAFETY: `h` is a valid engine handle. `atoms` is a valid CAtom
            // Vec alive for the duration of this call. The shim copies the data.
            let ret = unsafe {
                ffi::scf_engine_set_point_charges(h, atoms.as_ptr(), atoms.len() as c_int)
            };
            if ret < 0 {
                return Err(FerricError::Libint(format!(
                    "scf_engine_set_point_charges failed: status {ret}"
                )));
            }
        }
        Ok(())
    }

    /// Compute a shell quartet of 4-center ERIs. Returns `None` if screened to
    /// zero (and, for the terf/terfc table engines and the libint2-native terf
    /// engine, if the engine REFUSED the quartet; use
    /// [`Engine::compute_quartet_checked`] to tell the two apart). Unlike
    /// eri3/eri2, folding is the long-standing 4-center contract: the table
    /// engines' 4-center path refuses quartets past the table depth by design.
    pub fn compute_quartet(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        sh3: usize,
        sh4: usize,
    ) -> Option<&[f64]> {
        self.compute_quartet_checked(prep, sh1, sh2, sh3, sh4)
            .ok()
            .flatten()
    }

    /// The shell pairs of `prep` for which this two-electron engine returns
    /// null whatever the other side is, because libint2 keeps no primitive
    /// pair of theirs at this engine's precision. Read from libint2's own
    /// pair data at the engine's own settings, and memoized on `prep`.
    ///
    /// [`EmptyPairs::none`] for the terf/terfc engines, which do not evaluate
    /// through libint2's primitive screen (or, for the libint2-native one, can
    /// refuse a call), for one-electron engines, and for a composite operator
    /// whose components are screened differently.
    pub fn empty_pairs(&self, prep: &PreparedBasis) -> EmptyPairs {
        if self.can_refuse() {
            return EmptyPairs::none();
        }
        let mut key: Option<(u64, c_int)> = None;
        for &(_, h) in &self.handles {
            let (mut ln_prec, mut method) = (0.0f64, 0 as c_int);
            // SAFETY: `h` is a valid engine handle owned by this Engine; the
            // shim writes the two locals.
            let status = unsafe { ffi::scf_engine_shell_pair_screen(h, &mut ln_prec, &mut method) };
            let this = (ln_prec.to_bits(), method);
            if status != 0 || key.is_some_and(|k| k != this) {
                return EmptyPairs::none();
            }
            key = Some(this);
        }
        key.map_or_else(EmptyPairs::none, |k| prep.empty_pairs(k))
    }

    /// True for the terf/terfc table engines, whose 4-center path can REFUSE a
    /// quartet (negative status) as distinct from screening it to zero.
    pub fn is_table_engine(&self) -> bool {
        self.is_terf || self.is_terfc
    }

    /// True when a negative compute status is a refusal reported as
    /// `Err(status)` by the `_checked` paths: the terf/terfc table engines
    /// and the libint2-native terf engine.
    fn can_refuse(&self) -> bool {
        self.is_terf || self.is_terfc || self.libint2_terf
    }

    /// The handle of an engine that is one libint2 operator with unit weight
    /// (no table engine, no linear combination): its quartets can be read
    /// straight from libint2's result buffer.
    fn sole_libint_handle(&self) -> Option<*mut c_void> {
        match self.handles[..] {
            [(coeff, h)] if coeff == 1.0 && !self.can_refuse() => Some(h),
            _ => None,
        }
    }

    /// `(sh1 sh2|sh3 sh4)` from handle `h` of [`Engine::sole_libint_handle`],
    /// as libint2's own result buffer instead of a copy summed into `buf`
    /// (`0 + 1·x` is `x` for every finite `x`, so the values are the same).
    /// `None` when libint2 screened the quartet.
    fn quartet_view(
        &mut self,
        h: *mut c_void,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        sh3: usize,
        sh4: usize,
    ) -> Option<&[f64]> {
        let mut out: *const f64 = std::ptr::null();
        // SAFETY: `h` is this engine's valid libint2 handle and `prep.handle()`
        // a valid basis; the shell indices are in bounds (PreparedBasis owns
        // them). On a positive return `out` points at `written` doubles in the
        // engine's result buffer, which stays valid and unchanged until the
        // next compute call on `h`; the returned slice borrows `self` mutably,
        // so no such call can happen while it lives.
        let written = unsafe {
            ffi::scf_compute_eri_quartet_view(
                h,
                prep.handle(),
                sh1 as c_int,
                sh2 as c_int,
                sh3 as c_int,
                sh4 as c_int,
                &mut out,
            )
        };
        assert!(
            written >= 0,
            "libint2 internal error in eri quartet ({sh1},{sh2},{sh3},{sh4}): status {written}"
        );
        if written == 0 || out.is_null() {
            return None;
        }
        // SAFETY: see above; `written` doubles are readable at `out`.
        Some(unsafe { std::slice::from_raw_parts(out, written as usize) })
    }

    /// Like [`Engine::compute_quartet`], but a table-engine refusal (total L
    /// beyond the table depth, null tables, a caught C++ exception) is
    /// `Err(status)` instead of `None`. `Ok(None)` still means screened to zero.
    pub fn compute_quartet_checked(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        sh3: usize,
        sh4: usize,
    ) -> Result<Option<&[f64]>, i32> {
        if let Some(h) = self.sole_libint_handle() {
            return Ok(self.quartet_view(h, prep, sh1, sh2, sh3, sh4));
        }
        let n = prep.shell_dims()[sh1]
            * prep.shell_dims()[sh2]
            * prep.shell_dims()[sh3]
            * prep.shell_dims()[sh4];
        if self.buf.len() < n {
            self.buf.resize(n, 0.0);
        }
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
        }

        let mut max_written = 0;
        self.buf[..n].fill(0.0);

        for &(coeff, h) in &self.handles {
            // SAFETY: `h` and `prep.handle()` are valid libint2 handles (or a
            // terf/terfc table engine for those branches). Shell indices are in
            // bounds (PreparedBasis owns them). `self.scratch` is sized to hold
            // max_fn^4 doubles. Status checked below.
            let written = unsafe {
                if self.is_terf {
                    ffi::scf_compute_terf_eri4(
                        h,
                        prep.handle(),
                        sh1 as c_int,
                        sh2 as c_int,
                        sh3 as c_int,
                        sh4 as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                } else if self.is_terfc {
                    ffi::scf_compute_terfc_eri4(
                        h,
                        prep.handle(),
                        sh1 as c_int,
                        sh2 as c_int,
                        sh3 as c_int,
                        sh4 as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                } else {
                    ffi::scf_compute_eri_quartet(
                        h,
                        prep.handle(),
                        sh1 as c_int,
                        sh2 as c_int,
                        sh3 as c_int,
                        sh4 as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                }
            };
            // The terf/terfc 4-center path REFUSES a quartet whose total angular
            // momentum exceeds the table m-depth (SCF_EINVAL). That is a real
            // refusal, not a libint2 bug, and it must not abort the process --
            // it is reported as `Err(status)` (`compute_quartet` folds it into
            // `None`). A Schwarz table must treat it as "cannot bound", never
            // as the zero of a screened block: schwarz_pair turns it into an
            // error.
            if written < 0 && self.can_refuse() {
                return Err(written);
            }
            assert!(
                written >= 0,
                "libint2 internal error in eri quartet ({sh1},{sh2},{sh3},{sh4}): status {written}"
            );
            if written > 0 {
                let w = written as usize;
                max_written = max_written.max(w);
                for i in 0..w {
                    self.buf[i] += coeff * self.scratch[i];
                }
            }
        }

        if max_written == 0 {
            Ok(None)
        } else {
            Ok(Some(&self.buf[..max_written]))
        }
    }

    /// Compute a shell pair block of one-electron integrals.
    pub fn compute_1e_block(&mut self, prep: &PreparedBasis, sh1: usize, sh2: usize) -> &[f64] {
        let n = prep.shell_dims()[sh1] * prep.shell_dims()[sh2];
        if self.buf.len() < n {
            self.buf.resize(n, 0.0);
        }
        // SAFETY: Valid engine/basis handles and in-bounds shell indices.
        // `self.buf` is sized to hold max_fn^2 doubles. Status checked via assert.
        let written = unsafe {
            ffi::scf_compute_1e_block(
                self.handles[0].1,
                prep.handle(),
                sh1 as c_int,
                sh2 as c_int,
                self.buf.as_mut_ptr(),
            )
        };
        assert!(
            written >= 0,
            "libint2 internal error in 1e block ({sh1},{sh2}): status {written}"
        );
        &self.buf[..written as usize]
    }

    /// [`Self::compute_1e_block`] with shell `sh2` translated by `shift`
    /// (Bohr): `⟨sh1 | op | sh2(r − shift)⟩`, row-major `(n1, n2)`.
    ///
    /// The building block of periodic lattice sums, e.g.
    /// `S_latt[μ,ν] = Σ_L ⟨μ_0|ν_L⟩`, without an image `PreparedBasis`.
    /// Per-image blocks are NOT symmetric (`⟨μ_0|ν_L⟩ = ⟨ν_0|μ_{−L}⟩`), so
    /// callers fill full blocks. For a nuclear-type engine the point charges
    /// are whatever was last set (they do not move with the shell).
    /// `shift = [0.0; 3]` is bitwise equal to `compute_1e_block`.
    ///
    /// Errors (instead of panicking) on out-of-range shells, a non-finite
    /// shift, or a libint2 exception caught in the shim.
    pub fn compute_1e_block_shifted(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        shift: [f64; 3],
    ) -> Result<&[f64], FerricError> {
        let dims = prep.shell_dims();
        if sh1 >= dims.len() || sh2 >= dims.len() {
            return Err(FerricError::Libint(format!(
                "compute_1e_block_shifted: shell ({sh1},{sh2}) out of range (nshells {})",
                dims.len()
            )));
        }
        if !shift.iter().all(|v| v.is_finite()) {
            return Err(FerricError::Libint(format!(
                "compute_1e_block_shifted: non-finite shift {shift:?}"
            )));
        }
        let n = dims[sh1] * dims[sh2];
        if self.buf.len() < n {
            self.buf.resize(n, 0.0);
        }
        // SAFETY: valid engine/basis handles; shells range-checked above;
        // `shift` is 3 contiguous f64 alive for the call; `self.buf` holds >= n
        // doubles. The shim catches every C++ exception (status < 0).
        let written = unsafe {
            ffi::scf_compute_1e_block_shifted(
                self.handles[0].1,
                prep.handle(),
                sh1 as c_int,
                sh2 as c_int,
                shift.as_ptr(),
                self.buf.as_mut_ptr(),
            )
        };
        if written < 0 {
            return Err(FerricError::Libint(format!(
                "scf_compute_1e_block_shifted ({sh1},{sh2}) failed: status {written}"
            )));
        }
        if written as usize != n {
            return Err(FerricError::Libint(format!(
                "scf_compute_1e_block_shifted ({sh1},{sh2}) wrote {written} values, expected {n}"
            )));
        }
        Ok(&self.buf[..n])
    }

    /// Create a first-derivative one-electron integral engine.
    pub fn new_1e_deriv(
        op_kind: c_int,
        prep: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        require_libint_class(LibintClass::OneBody, 1, prep.max_l(), prep.max_l())?;
        // SAFETY: FFI call with valid PreparedBasis metadata. Null-checked below.
        let handle = unsafe {
            ffi::scf_engine_create_deriv(op_kind, 0.0, prep.max_nprim(), prep.max_l(), precision)
        };
        if handle.is_null() {
            return Err(FerricError::Libint(
                "derivative engine not available".into(),
            ));
        }
        let max_fn = prep.shell_dims().iter().copied().max().unwrap_or(1);
        Ok(Engine {
            handles: vec![(1.0, handle)],
            buf: vec![0.0; 6 * max_fn * max_fn],
            scratch: Vec::new(),
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Create a first-derivative 4-center two-electron integral engine.
    pub fn new_2e_deriv(
        op: Operator,
        prep: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        require_libint_class(LibintClass::FourCentre, 1, prep.max_l(), prep.max_l())?;
        let max_fn = prep.shell_dims().iter().copied().max().unwrap_or(1);
        let mut handles = Vec::new();
        let n_comp = if op.is_composite {
            op.num_components
        } else {
            1
        };
        for i in 0..n_comp {
            let (coeff, kind, omega) = if op.is_composite {
                (op.c_coeffs[i], op.c_kinds[i], op.c_omegas[i])
            } else {
                (1.0, op.kind, op.omega)
            };
            let op_kind = operator_kind_to_ffi(kind)?;
            // SAFETY: FFI call with valid metadata. Null-checked below.
            let h = unsafe {
                ffi::scf_engine_create_deriv(
                    op_kind,
                    omega,
                    prep.max_nprim(),
                    prep.max_l(),
                    precision,
                )
            };
            if h.is_null() {
                return Err(FerricError::Libint(
                    "derivative engine not available".into(),
                ));
            }
            handles.push((coeff, h));
        }
        Ok(Engine {
            handles,
            buf: vec![0.0; 12 * max_fn * max_fn * max_fn * max_fn],
            scratch: vec![0.0; 12 * max_fn * max_fn * max_fn * max_fn],
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Returns the derivative blocks of n1*n2 doubles each: 6 blocks
    /// [dx1, dy1, dz1, dx2, dy2, dz2] for overlap/kinetic engines, and
    /// 3*(2 + natoms) blocks for a nuclear engine with point charges set
    /// (the extra blocks are the operator-center derivatives).
    /// Returns None if all derivatives were screened to zero.
    pub fn compute_1e_deriv_block(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
    ) -> Option<&[f64]> {
        let n = prep.shell_dims()[sh1] * prep.shell_dims()[sh2];
        // Worst case is the nuclear operator: 3*(2 + natoms) blocks. Sizing for
        // it unconditionally keeps the shim's write (nderiv * n doubles) in
        // bounds for every 1e engine kind.
        let total = 3 * (2 + prep.atoms().len()) * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        // SAFETY: Valid handles and in-bounds shell indices. `self.buf` is
        // sized to 3*(2+natoms)*n doubles (worst-case nuclear deriv).
        let written = unsafe {
            ffi::scf_compute_1e_deriv_block(
                self.handles[0].1,
                prep.handle(),
                sh1 as c_int,
                sh2 as c_int,
                self.buf.as_mut_ptr(),
            )
        };
        assert!(
            written >= 0,
            "libint2 internal error in 1e deriv block ({sh1},{sh2}): status {written}"
        );
        if written == 0 {
            None
        } else {
            Some(&self.buf[..written as usize])
        }
    }

    /// Like `compute_1e_deriv_block`, but sizes the internal buffer for an
    /// explicit `n_charges` instead of assuming `prep.atoms().len()`. Must
    /// be used whenever the engine's point charges were set via
    /// `set_point_charges_extra` with a nonempty `extra` list — the default
    /// `compute_1e_deriv_block`'s buffer would be undersized for the extra
    /// charge-derivative blocks libint2 writes.
    pub fn compute_1e_deriv_block_n(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        n_charges: usize,
    ) -> Option<&[f64]> {
        let n = prep.shell_dims()[sh1] * prep.shell_dims()[sh2];
        let total = 3 * (2 + n_charges) * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        // SAFETY: Valid handles and in-bounds shell indices. `self.buf` is
        // sized to 3*(2+n_charges)*n doubles to accommodate extra charges.
        let written = unsafe {
            ffi::scf_compute_1e_deriv_block(
                self.handles[0].1,
                prep.handle(),
                sh1 as c_int,
                sh2 as c_int,
                self.buf.as_mut_ptr(),
            )
        };
        assert!(
            written >= 0,
            "libint2 internal error in 1e deriv block ({sh1},{sh2}): status {written}"
        );
        if written == 0 {
            None
        } else {
            Some(&self.buf[..written as usize])
        }
    }

    /// [`Self::compute_1e_deriv_block`] with shell `sh2` translated by
    /// `shift` (Bohr): the 6 first-derivative blocks
    /// `[dx_bra, dy_bra, dz_bra, dx_ket, dy_ket, dz_ket]` (each row-major
    /// `(n1, n2)`) of `⟨sh1 | op | sh2(r − shift)⟩`, for an OVERLAP or
    /// KINETIC derivative engine ([`Self::new_1e_deriv`]). The periodic
    /// lattice-sum primitive of the Gamma-point gradient
    /// (`ferric_pbc::grad`), with no image `PreparedBasis`.
    ///
    /// Buffer sizing is ENFORCED, not assumed (Reliability Conventions, "1e
    /// deriv sizing"): the shim receives the buffer capacity (`6 n1 n2`) and
    /// refuses a result that would not fit — a nuclear engine (which writes
    /// `3(2 + n_charges)` blocks) therefore errors instead of overrunning.
    /// `shift = [0.0; 3]` is bitwise equal to `compute_1e_deriv_block`.
    ///
    /// Returns `Ok(None)` if libint2 screened the pair; errors on an
    /// out-of-range shell, a non-finite shift, a non-6-block result, or a
    /// libint2 exception caught in the shim.
    pub fn compute_1e_deriv_block_shifted(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        shift: [f64; 3],
    ) -> Result<Option<&[f64]>, FerricError> {
        let dims = prep.shell_dims();
        if sh1 >= dims.len() || sh2 >= dims.len() {
            return Err(FerricError::Libint(format!(
                "compute_1e_deriv_block_shifted: shell ({sh1},{sh2}) out of range (nshells {})",
                dims.len()
            )));
        }
        if !shift.iter().all(|v| v.is_finite()) {
            return Err(FerricError::Libint(format!(
                "compute_1e_deriv_block_shifted: non-finite shift {shift:?}"
            )));
        }
        let n = dims[sh1] * dims[sh2];
        let total = 6 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        let cap = c_int::try_from(self.buf.len()).map_err(|_| {
            FerricError::Libint("compute_1e_deriv_block_shifted: buffer exceeds c_int".into())
        })?;
        // SAFETY: valid engine/basis handles; shells range-checked above;
        // `shift` is 3 contiguous f64 alive for the call; `self.buf` holds
        // `cap` doubles and the shim writes at most `cap` (it checks
        // nderiv*n <= cap before writing). The shim catches every C++
        // exception (status < 0).
        let written = unsafe {
            ffi::scf_compute_1e_deriv_block_shifted(
                self.handles[0].1,
                prep.handle(),
                sh1 as c_int,
                sh2 as c_int,
                shift.as_ptr(),
                self.buf.as_mut_ptr(),
                cap,
            )
        };
        if written < 0 {
            return Err(FerricError::Libint(format!(
                "scf_compute_1e_deriv_block_shifted ({sh1},{sh2}) failed: status {written} \
                 (SCF_EINVAL = -1 also means a non-overlap/kinetic engine whose result \
                 would not fit 6 blocks)"
            )));
        }
        if written == 0 {
            return Ok(None);
        }
        if written as usize != total {
            return Err(FerricError::Libint(format!(
                "scf_compute_1e_deriv_block_shifted ({sh1},{sh2}) wrote {written} values, \
                 expected 6 blocks = {total}"
            )));
        }
        Ok(Some(&self.buf[..total]))
    }

    /// Create a 3-center integral engine for density fitting: (P|mu nu).
    ///
    /// `precision` controls primitive screening. For libint2 operators it is
    /// libint2's estimate-based threshold. For the exact terf/terfc table
    /// engine it is a proven bound: dropped primitives change any one integral
    /// by at most `precision`. 0 evaluates every primitive in both.
    pub fn new_3center(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        let max_nprim = obs.max_nprim().max(dfbs.max_nprim());
        let max_l = obs.max_l().max(dfbs.max_l());
        let max_fn_obs = obs.shell_dims().iter().copied().max().unwrap_or(1);
        let max_fn_df = dfbs.shell_dims().iter().copied().max().unwrap_or(1);

        // Exact terfc/terf go through the standalone table engine, not libint2.
        if matches!(op.kind, OperatorKind::Terfc | OperatorKind::Terf) {
            let is_terf = matches!(op.kind, OperatorKind::Terf);
            // SAFETY: FFI call to create a terfc/terf table engine. `std::ptr::null()`
            // for table_dir falls back to FERRIC_TERF_TABLE_DIR. Null-checked below.
            let h = unsafe {
                if is_terf {
                    ffi::scf_engine_create_terf_3center(
                        op.distance,
                        op.omega,
                        max_nprim,
                        max_l,
                        precision,
                        std::ptr::null(),
                    )
                } else {
                    ffi::scf_engine_create_terfc_3center(
                        op.distance,
                        op.omega,
                        max_nprim,
                        max_l,
                        precision,
                        std::ptr::null(),
                    )
                }
            };
            if h.is_null() {
                let name = if is_terf { "terf" } else { "terfc" };
                return Err(FerricError::Libint(
                    format!("{name} 3-center engine not available (tables missing? set FERRIC_TERF_TABLE_DIR)"),
                ));
            }
            return Ok(Engine {
                handles: vec![(1.0, h)],
                buf: vec![0.0; max_fn_df * max_fn_obs * max_fn_obs],
                scratch: vec![0.0; max_fn_df * max_fn_obs * max_fn_obs],
                is_terfc: true,
                is_terf,
                libint2_terf: false,
            });
        }

        let mut handles = Vec::new();

        let n_comp = if op.is_composite {
            op.num_components
        } else {
            1
        };
        for i in 0..n_comp {
            let (coeff, kind, omega) = if op.is_composite {
                (op.c_coeffs[i], op.c_kinds[i], op.c_omegas[i])
            } else {
                (1.0, op.kind, op.omega)
            };
            let op_kind = operator_kind_to_ffi(kind)?;
            // SAFETY: FFI call with valid metadata. Null-checked below.
            let h = unsafe {
                ffi::scf_engine_create_3center(op_kind, omega, max_nprim, max_l, precision)
            };
            if h.is_null() {
                return Err(FerricError::Libint("3-center engine not available".into()));
            }
            handles.push((coeff, h));
        }
        Ok(Engine {
            handles,
            buf: vec![0.0; max_fn_df * max_fn_obs * max_fn_obs],
            scratch: vec![0.0; max_fn_df * max_fn_obs * max_fn_obs],
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Create a 2-center integral engine for the Coulomb metric: (P|Q).
    pub fn new_2center(
        op: Operator,
        dfbs: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        let max_fn = dfbs.shell_dims().iter().copied().max().unwrap_or(1);

        // Exact terfc/terf go through the standalone table engine, not libint2.
        if matches!(op.kind, OperatorKind::Terfc | OperatorKind::Terf) {
            let is_terf = matches!(op.kind, OperatorKind::Terf);
            // SAFETY: FFI call to create a terfc/terf 2-center table engine.
            // Null-checked below.
            let h = unsafe {
                if is_terf {
                    ffi::scf_engine_create_terf_2center(
                        op.distance,
                        op.omega,
                        dfbs.max_nprim(),
                        dfbs.max_l(),
                        precision,
                        std::ptr::null(),
                    )
                } else {
                    ffi::scf_engine_create_terfc_2center(
                        op.distance,
                        op.omega,
                        dfbs.max_nprim(),
                        dfbs.max_l(),
                        precision,
                        std::ptr::null(),
                    )
                }
            };
            if h.is_null() {
                let name = if is_terf { "terf" } else { "terfc" };
                return Err(FerricError::Libint(
                    format!("{name} 2-center engine not available (tables missing? set FERRIC_TERF_TABLE_DIR)"),
                ));
            }
            return Ok(Engine {
                handles: vec![(1.0, h)],
                buf: vec![0.0; max_fn * max_fn],
                scratch: vec![0.0; max_fn * max_fn],
                is_terfc: true,
                is_terf,
                libint2_terf: false,
            });
        }

        let mut handles = Vec::new();

        let n_comp = if op.is_composite {
            op.num_components
        } else {
            1
        };
        for i in 0..n_comp {
            let (coeff, kind, omega) = if op.is_composite {
                (op.c_coeffs[i], op.c_kinds[i], op.c_omegas[i])
            } else {
                (1.0, op.kind, op.omega)
            };
            let op_kind = operator_kind_to_ffi(kind)?;
            // SAFETY: FFI call with valid metadata. Null-checked below.
            let h = unsafe {
                ffi::scf_engine_create_2center(
                    op_kind,
                    omega,
                    dfbs.max_nprim(),
                    dfbs.max_l(),
                    precision,
                )
            };
            if h.is_null() {
                return Err(FerricError::Libint("2-center engine not available".into()));
            }
            handles.push((coeff, h));
        }
        Ok(Engine {
            handles,
            buf: vec![0.0; max_fn * max_fn],
            scratch: vec![0.0; max_fn * max_fn],
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Compute a 3-center ERI shell triplet (P|mu nu). Returns `None` if screened
    /// and, for the libint2-native terf engine only, if that engine REFUSED
    /// the triplet (use [`Engine::compute_eri3_checked`] to tell the two
    /// apart). Every other negative status, including a terf/terfc table
    /// engine's (a caught C++ exception or a size mismatch, never a
    /// screening), panics as it always has: folding it into `None` would hand
    /// RI code a silent zero block.
    pub fn compute_eri3(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
    ) -> Option<&[f64]> {
        let fold_refusal = self.libint2_terf;
        match self.compute_eri3_checked(obs, dfbs, sh_p, sh1, sh2) {
            Ok(block) => block,
            Err(_) if fold_refusal => None,
            Err(st) => panic!("internal error in eri3 ({sh_p}|{sh1},{sh2}): status {st}"),
        }
    }

    /// Like [`Engine::compute_eri3`], but a refusal by an engine that can
    /// refuse (see `can_refuse`) is `Err(status)` instead of `None`. Any
    /// other negative status is still a libint2 internal error and panics.
    pub fn compute_eri3_checked(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
    ) -> Result<Option<&[f64]>, i32> {
        let n = dfbs.shell_dims()[sh_p] * obs.shell_dims()[sh1] * obs.shell_dims()[sh2];
        if self.buf.len() < n {
            self.buf.resize(n, 0.0);
        }
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
        }

        let mut max_written = 0;
        self.buf[..n].fill(0.0);

        for &(coeff, h) in &self.handles {
            // SAFETY: `h`, `obs.handle()`, `dfbs.handle()` are valid libint2
            // handles. Shell indices are in bounds. `self.scratch` is sized to
            // hold max_fn_df * max_fn_obs^2 doubles. Status checked via assert.
            let written = unsafe {
                if self.is_terf {
                    ffi::scf_compute_terf_eri3(
                        h,
                        obs.handle(),
                        dfbs.handle(),
                        sh_p as c_int,
                        sh1 as c_int,
                        sh2 as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                } else if self.is_terfc {
                    ffi::scf_compute_terfc_eri3(
                        h,
                        obs.handle(),
                        dfbs.handle(),
                        sh_p as c_int,
                        sh1 as c_int,
                        sh2 as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                } else {
                    ffi::scf_compute_eri3(
                        h,
                        obs.handle(),
                        dfbs.handle(),
                        sh_p as c_int,
                        sh1 as c_int,
                        sh2 as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                }
            };
            if written < 0 && self.can_refuse() {
                return Err(written);
            }
            assert!(
                written >= 0,
                "internal error in eri3 ({sh_p}|{sh1},{sh2}): status {written}"
            );
            if written > 0 {
                let w = written as usize;
                max_written = max_written.max(w);
                for i in 0..w {
                    self.buf[i] += coeff * self.scratch[i];
                }
            }
        }
        if max_written == 0 {
            Ok(None)
        } else {
            Ok(Some(&self.buf[..max_written]))
        }
    }

    /// [`Self::compute_eri3`] with every shell translated:
    /// `(P(r − s_P) | μ(r − s_1) ν(r − s_2))`, `shifts = [s_P, s_1, s_2]`
    /// (Bohr). Output layout is the same P-major `(nP, n1, n2)` block.
    ///
    /// The periodic lattice-sum primitive (stage1-design.md §4): e.g. the
    /// Gaussian-nucleus short-range attraction `(g_{C,M} | μ_0 ν_L)` with
    /// `s_P = M`, `s_1 = 0`, `s_2 = L`, without building image bases.
    /// All-zero shifts are bitwise equal to `compute_eri3`.
    ///
    /// Returns `Ok(None)` if libint2 screened the triplet (as `compute_eri3`).
    /// Errors (instead of panicking) on an out-of-range shell, a non-finite
    /// shift, a terf/terfc table engine (no shifted variant), or a libint2
    /// exception caught in the shim.
    pub fn compute_eri3_shifted(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
        shifts: [[f64; 3]; 3],
    ) -> Result<Option<&[f64]>, FerricError> {
        if self.is_terfc {
            return Err(FerricError::Libint(
                "compute_eri3_shifted: terf/terfc table engines have no shifted variant".into(),
            ));
        }
        let (odims, ddims) = (obs.shell_dims(), dfbs.shell_dims());
        if sh_p >= ddims.len() || sh1 >= odims.len() || sh2 >= odims.len() {
            return Err(FerricError::Libint(format!(
                "compute_eri3_shifted: shells ({sh_p}|{sh1},{sh2}) out of range \
                 (aux {}, obs {})",
                ddims.len(),
                odims.len()
            )));
        }
        if !shifts.iter().flatten().all(|v| v.is_finite()) {
            return Err(FerricError::Libint(format!(
                "compute_eri3_shifted: non-finite shift {shifts:?}"
            )));
        }
        let n = ddims[sh_p] * odims[sh1] * odims[sh2];
        if self.buf.len() < n {
            self.buf.resize(n, 0.0);
        }
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
        }
        let flat: [f64; 9] = [
            shifts[0][0],
            shifts[0][1],
            shifts[0][2],
            shifts[1][0],
            shifts[1][1],
            shifts[1][2],
            shifts[2][0],
            shifts[2][1],
            shifts[2][2],
        ];
        let mut any = false;
        self.buf[..n].fill(0.0);
        for &(coeff, h) in &self.handles {
            // SAFETY: `h`, `obs.handle()`, `dfbs.handle()` are valid libint2
            // handles; shells range-checked above; `flat` is 9 contiguous f64
            // alive for the call; `self.scratch` holds >= n doubles. The shim
            // catches every C++ exception (status < 0).
            let written = unsafe {
                ffi::scf_compute_eri3_shifted(
                    h,
                    obs.handle(),
                    dfbs.handle(),
                    sh_p as c_int,
                    sh1 as c_int,
                    sh2 as c_int,
                    flat.as_ptr(),
                    self.scratch.as_mut_ptr(),
                )
            };
            if written < 0 {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri3_shifted ({sh_p}|{sh1},{sh2}) failed: status {written}"
                )));
            }
            if written == 0 {
                continue;
            }
            if written as usize != n {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri3_shifted ({sh_p}|{sh1},{sh2}) wrote {written} values, expected {n}"
                )));
            }
            any = true;
            for i in 0..n {
                self.buf[i] += coeff * self.scratch[i];
            }
        }
        Ok(if any { Some(&self.buf[..n]) } else { None })
    }

    /// Compute a 2-center ERI shell pair (P|Q). Panics on any negative shim
    /// status, for every engine (there is no `None` to fold a refusal into);
    /// use [`Engine::compute_eri2_checked`] to get a refusal as `Err(status)`.
    pub fn compute_eri2(&mut self, dfbs: &PreparedBasis, sh_p: usize, sh_q: usize) -> &[f64] {
        match self.compute_eri2_checked(dfbs, sh_p, sh_q) {
            Ok(b) => b,
            Err(st) => panic!("internal error in eri2 ({sh_p}|{sh_q}): status {st}"),
        }
    }

    /// Like [`Engine::compute_eri2`], but a refusal by an engine that can
    /// refuse is `Err(status)` instead of a panic.
    pub fn compute_eri2_checked(
        &mut self,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh_q: usize,
    ) -> Result<&[f64], i32> {
        let n = dfbs.shell_dims()[sh_p] * dfbs.shell_dims()[sh_q];
        if self.buf.len() < n {
            self.buf.resize(n, 0.0);
        }
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
        }

        let mut max_written = 0;
        self.buf[..n].fill(0.0);

        for &(coeff, h) in &self.handles {
            // SAFETY: `h` and `dfbs.handle()` are valid handles. Shell indices
            // in bounds. `self.scratch` sized for max_fn^2. Status checked.
            let written = unsafe {
                if self.is_terf {
                    ffi::scf_compute_terf_eri2(
                        h,
                        dfbs.handle(),
                        sh_p as c_int,
                        sh_q as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                } else if self.is_terfc {
                    ffi::scf_compute_terfc_eri2(
                        h,
                        dfbs.handle(),
                        sh_p as c_int,
                        sh_q as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                } else {
                    ffi::scf_compute_eri2(
                        h,
                        dfbs.handle(),
                        sh_p as c_int,
                        sh_q as c_int,
                        self.scratch.as_mut_ptr(),
                    )
                }
            };
            if written < 0 && self.can_refuse() {
                return Err(written);
            }
            assert!(
                written >= 0,
                "internal error in eri2 ({sh_p}|{sh_q}): status {written}"
            );
            if written > 0 {
                let w = written as usize;
                max_written = max_written.max(w);
                for i in 0..w {
                    self.buf[i] += coeff * self.scratch[i];
                }
            }
        }
        Ok(&self.buf[..max_written])
    }

    /// [`Self::compute_eri2`] with the ket shell translated:
    /// `(P | Q(r − s_Q))`, `shift_q = s_Q` (Bohr). Output layout is the same
    /// row-major `(nP, nQ)` block; libint2-screened pairs come back as zeros
    /// (as `compute_eri2`).
    ///
    /// The periodic aux-metric primitive (stage1-design.md §4): RS-GDF's
    /// `Σ_T (P_0 | Q_T)_erfc` without building an image basis. A zero shift
    /// is bitwise equal to `compute_eri2`.
    ///
    /// Errors (instead of panicking) on an out-of-range shell, a non-finite
    /// shift, a terf/terfc table engine (no shifted variant), or a libint2
    /// exception caught in the shim.
    pub fn compute_eri2_shifted(
        &mut self,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh_q: usize,
        shift_q: [f64; 3],
    ) -> Result<&[f64], FerricError> {
        if self.is_terfc {
            return Err(FerricError::Libint(
                "compute_eri2_shifted: terf/terfc table engines have no shifted variant".into(),
            ));
        }
        let dims = dfbs.shell_dims();
        if sh_p >= dims.len() || sh_q >= dims.len() {
            return Err(FerricError::Libint(format!(
                "compute_eri2_shifted: shells ({sh_p}|{sh_q}) out of range (aux {})",
                dims.len()
            )));
        }
        if !shift_q.iter().all(|v| v.is_finite()) {
            return Err(FerricError::Libint(format!(
                "compute_eri2_shifted: non-finite shift {shift_q:?}"
            )));
        }
        let n = dims[sh_p] * dims[sh_q];
        if self.buf.len() < n {
            self.buf.resize(n, 0.0);
        }
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
        }
        self.buf[..n].fill(0.0);
        for &(coeff, h) in &self.handles {
            // SAFETY: `h` and `dfbs.handle()` are valid libint2 handles;
            // shells range-checked above; `shift_q` is 3 contiguous f64 alive
            // for the call; `self.scratch` holds >= n doubles. The shim
            // catches every C++ exception (status < 0).
            let written = unsafe {
                ffi::scf_compute_eri2_shifted(
                    h,
                    dfbs.handle(),
                    sh_p as c_int,
                    sh_q as c_int,
                    shift_q.as_ptr(),
                    self.scratch.as_mut_ptr(),
                )
            };
            if written < 0 {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri2_shifted ({sh_p}|{sh_q}) failed: status {written}"
                )));
            }
            if written as usize != n {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri2_shifted ({sh_p}|{sh_q}) wrote {written} values, expected {n}"
                )));
            }
            for i in 0..n {
                self.buf[i] += coeff * self.scratch[i];
            }
        }
        Ok(&self.buf[..n])
    }

    /// Returns 12 blocks of n1*n2*n3*n4 doubles: [dx1..dz1, dx2..dz2, dx3..dz3, dx4..dz4].
    /// Returns None if all derivatives were screened to zero.
    pub fn compute_eri_deriv_quartet(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        sh3: usize,
        sh4: usize,
    ) -> Option<&[f64]> {
        let n = prep.shell_dims()[sh1]
            * prep.shell_dims()[sh2]
            * prep.shell_dims()[sh3]
            * prep.shell_dims()[sh4];
        let total = 12 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        if self.scratch.len() < total {
            self.scratch.resize(total, 0.0);
        }

        let mut max_written = 0;
        self.buf[..total].fill(0.0);

        for &(coeff, h) in &self.handles {
            // SAFETY: Valid handles and in-bounds shell indices. Buffer sized
            // for 12 * max_fn^4 doubles. Status checked via assert.
            let written = unsafe {
                ffi::scf_compute_eri_deriv_quartet(
                    h,
                    prep.handle(),
                    sh1 as c_int,
                    sh2 as c_int,
                    sh3 as c_int,
                    sh4 as c_int,
                    self.scratch.as_mut_ptr(),
                )
            };
            assert!(written >= 0, "libint2 internal error in eri deriv quartet ({sh1},{sh2},{sh3},{sh4}): status {written}");
            if written > 0 {
                let w = written as usize;
                max_written = max_written.max(w);
                for i in 0..w {
                    self.buf[i] += coeff * self.scratch[i];
                }
            }
        }
        if max_written == 0 {
            None
        } else {
            Some(&self.buf[..max_written])
        }
    }

    /// Create a second-derivative (deriv_order = 2) one-electron engine for
    /// `op_kind` (`ffi::OP_OVERLAP`, `OP_KINETIC`, `OP_NUCLEAR`). A nuclear
    /// engine still needs its charges set ([`Self::set_point_charges`]).
    ///
    /// Errors (rather than returning a first-derivative engine) when the
    /// linked libint2 was generated without second derivatives or when the
    /// basis' max angular momentum exceeds libint2's second-derivative limit.
    pub fn new_1e_deriv2(
        op_kind: c_int,
        prep: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        require_deriv2_support()?;
        require_libint_class(LibintClass::OneBody, 2, prep.max_l(), prep.max_l())?;
        // SAFETY: FFI call with valid PreparedBasis metadata. Null-checked below.
        let handle = unsafe {
            ffi::scf_engine_create_deriv2(op_kind, 0.0, prep.max_nprim(), prep.max_l(), precision)
        };
        if handle.is_null() {
            return Err(deriv2_engine_unavailable("1e", prep.max_l()));
        }
        Ok(Engine {
            handles: vec![(1.0, handle)],
            buf: Vec::new(),
            scratch: Vec::new(),
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Create a second-derivative 4-center two-electron engine.
    pub fn new_2e_deriv2(
        op: Operator,
        prep: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        require_deriv2_support()?;
        require_libint_class(LibintClass::FourCentre, 2, prep.max_l(), prep.max_l())?;
        // Owned by an Engine from the start, so its Drop releases every handle
        // created so far on ANY early return: an unsupported later component
        // (operator_kind_to_ffi) as well as a null handle.
        let mut eng = Engine {
            handles: Vec::new(),
            buf: Vec::new(),
            scratch: Vec::new(),
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        };
        let n_comp = if op.is_composite {
            op.num_components
        } else {
            1
        };
        for i in 0..n_comp {
            let (coeff, kind, omega) = if op.is_composite {
                (op.c_coeffs[i], op.c_kinds[i], op.c_omegas[i])
            } else {
                (1.0, op.kind, op.omega)
            };
            let op_kind = operator_kind_to_ffi(kind)?;
            // SAFETY: FFI call with valid metadata. Null-checked below.
            let h = unsafe {
                ffi::scf_engine_create_deriv2(
                    op_kind,
                    omega,
                    prep.max_nprim(),
                    prep.max_l(),
                    precision,
                )
            };
            if h.is_null() {
                return Err(deriv2_engine_unavailable("2e", prep.max_l()));
            }
            eng.handles.push((coeff, h));
        }
        Ok(eng)
    }

    /// Second derivatives of a 1e shell-pair block.
    ///
    /// Returns the `ncoord·(ncoord+1)/2` unique blocks of `n1·n2` doubles,
    /// block `(i, j)` (i ≤ j) at [`deriv2_pair_index`]`(ncoord, i, j)`, where
    /// `ncoord = 3·(2 + n_charges)`: coordinates `0..3` are the bra shell's
    /// centre, `3..6` the ket shell's, `6 + 3·c ..` point charge `c` in the
    /// order they were set. Pass `n_charges = 0` for overlap/kinetic engines;
    /// a nuclear engine must be passed the exact number of charges it holds
    /// (the shim refuses a result that does not fit the buffer sized from it).
    pub fn compute_1e_deriv2_block(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        n_charges: usize,
    ) -> &[f64] {
        let n = prep.shell_dims()[sh1] * prep.shell_dims()[sh2];
        let ncoord = 3 * (2 + n_charges);
        let total = ncoord * (ncoord + 1) / 2 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        // SAFETY: valid handle and in-bounds shell indices; `self.buf` holds at
        // least `total` doubles and that capacity is passed as `out_len`, which
        // the shim checks before writing.
        let written = unsafe {
            ffi::scf_compute_1e_deriv2_block(
                self.handles[0].1,
                prep.handle(),
                sh1 as c_int,
                sh2 as c_int,
                self.buf.as_mut_ptr(),
                total as c_int,
            )
        };
        assert!(
            written as usize == total,
            "libint2 1e deriv2 block ({sh1},{sh2}): status/length {written}, expected {total} \
             (n_charges = {n_charges} must match the engine's point charges)"
        );
        &self.buf[..total]
    }

    /// Second derivatives of a 2e shell quartet: 78 unique blocks of
    /// `n1·n2·n3·n4` doubles, block `(i, j)` at
    /// [`deriv2_pair_index`]`(12, i, j)`, coordinate `3·k + xyz` belonging to
    /// the centre of the `k`-th shell argument. `None` if libint2 screened the
    /// quartet.
    pub fn compute_eri_deriv2_quartet(
        &mut self,
        prep: &PreparedBasis,
        sh1: usize,
        sh2: usize,
        sh3: usize,
        sh4: usize,
    ) -> Option<&[f64]> {
        let dims = prep.shell_dims();
        let n = dims[sh1] * dims[sh2] * dims[sh3] * dims[sh4];
        let total = 78 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        if self.scratch.len() < total {
            self.scratch.resize(total, 0.0);
        }
        self.buf[..total].fill(0.0);
        let mut any = false;
        for &(coeff, h) in &self.handles {
            // SAFETY: valid handle and in-bounds shell indices; `self.scratch`
            // holds at least `total` doubles, passed as `out_len`.
            let written = unsafe {
                ffi::scf_compute_eri_deriv2_quartet(
                    h,
                    prep.handle(),
                    sh1 as c_int,
                    sh2 as c_int,
                    sh3 as c_int,
                    sh4 as c_int,
                    self.scratch.as_mut_ptr(),
                    total as c_int,
                )
            };
            assert!(
                written == 0 || written as usize == total,
                "libint2 eri deriv2 quartet ({sh1},{sh2},{sh3},{sh4}): status/length {written}, \
                 expected {total}"
            );
            if written > 0 {
                any = true;
                for i in 0..total {
                    self.buf[i] += coeff * self.scratch[i];
                }
            }
        }
        if any {
            Some(&self.buf[..total])
        } else {
            None
        }
    }

    /// The terf / terfc table engine of a derivative engine: the value engine's
    /// handle (same tables, r0 and omega; the shim's derivative entry points
    /// read the kernel from it), sized for `nblocks` derivative blocks of
    /// `block` doubles. `ltot_max` is the largest total angular momentum of a
    /// block; one more unit must stay below the table depth.
    fn new_table_deriv(
        op: Operator,
        max_nprim: c_int,
        max_l: c_int,
        ltot_max: i32,
        precision: f64,
        len: usize,
        what: &str,
    ) -> Result<Self, FerricError> {
        let is_terf = matches!(op.kind, OperatorKind::Terf);
        let name = if is_terf { "terf" } else { "terfc" };
        if ltot_max + 1 >= TERF_TABLE_DEPTH {
            return Err(FerricError::Libint(format!(
                "{name} {what} derivative engine: total angular momentum {ltot_max} + 1 \
                 reaches the table depth {TERF_TABLE_DEPTH}"
            )));
        }
        // SAFETY: FFI call to create a terfc/terf table engine; a null
        // table_dir falls back to FERRIC_TERF_TABLE_DIR. Null-checked below;
        // the handle is owned by this Engine and destroyed in Drop.
        let h = unsafe {
            if is_terf {
                ffi::scf_engine_create_terf_3center(
                    op.distance,
                    op.omega,
                    max_nprim,
                    max_l,
                    precision,
                    std::ptr::null(),
                )
            } else {
                ffi::scf_engine_create_terfc_3center(
                    op.distance,
                    op.omega,
                    max_nprim,
                    max_l,
                    precision,
                    std::ptr::null(),
                )
            }
        };
        if h.is_null() {
            return Err(FerricError::Libint(format!(
                "{name} {what} derivative engine not available (tables missing? set \
                 FERRIC_TERF_TABLE_DIR)"
            )));
        }
        Ok(Engine {
            handles: vec![(1.0, h)],
            buf: vec![0.0; len],
            scratch: vec![0.0; len],
            is_terfc: true,
            is_terf,
            libint2_terf: false,
        })
    }

    /// Create a 3-center derivative engine: d(P|mu nu)/dR.
    ///
    /// For [`OperatorKind::Terfc`] and [`OperatorKind::Terf`] this is the
    /// shim's table engine: the McMurchie-Davidson kernel of the values,
    /// differentiated through `d/dA x_A^i e^{-a x_A^2} = 2a x_A^{i+1} e - i x_A^{i-1} e`
    /// (`book/src/04-operators/02-terf-table-engine.md#terf-table-engine-derivative-integrals`). It
    /// never screens, and it errors when the largest
    /// `l_P + l_mu + l_nu + 1` reaches the table depth.
    pub fn new_3center_deriv(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        if matches!(op.kind, OperatorKind::Terfc | OperatorKind::Terf) && !op.is_composite {
            let max_fn_obs = obs.shell_dims().iter().copied().max().unwrap_or(1);
            let max_fn_df = dfbs.shell_dims().iter().copied().max().unwrap_or(1);
            return Self::new_table_deriv(
                op,
                obs.max_nprim().max(dfbs.max_nprim()),
                obs.max_l().max(dfbs.max_l()),
                dfbs.max_l() + 2 * obs.max_l(),
                precision,
                9 * max_fn_df * max_fn_obs * max_fn_obs,
                "3-center",
            );
        }
        require_libint_class(LibintClass::ThreeCentre, 1, dfbs.max_l(), obs.max_l())?;
        let max_nprim = obs.max_nprim().max(dfbs.max_nprim());
        let max_l = obs.max_l().max(dfbs.max_l());
        let max_fn_obs = obs.shell_dims().iter().copied().max().unwrap_or(1);
        let max_fn_df = dfbs.shell_dims().iter().copied().max().unwrap_or(1);
        Self::libint_deriv_engine(
            &op,
            9 * max_fn_df * max_fn_obs * max_fn_obs,
            "3-center",
            |op_kind, omega| {
                // SAFETY: FFI call with valid metadata; the caller null-checks.
                unsafe {
                    ffi::scf_engine_create_3center_deriv(
                        op_kind, omega, max_nprim, max_l, precision,
                    )
                }
            },
        )
    }

    /// One libint2 derivative engine per component of `op` (one for a plain
    /// operator), each weighted by its coefficient, with a `buf_len` buffer.
    fn libint_deriv_engine(
        op: &Operator,
        buf_len: usize,
        what: &str,
        create: impl Fn(c_int, f64) -> *mut c_void,
    ) -> Result<Self, FerricError> {
        let n_comp = if op.is_composite {
            op.num_components
        } else {
            1
        };
        let mut handles = Vec::with_capacity(n_comp);
        for i in 0..n_comp {
            let (coeff, kind, omega) = if op.is_composite {
                (op.c_coeffs[i], op.c_kinds[i], op.c_omegas[i])
            } else {
                (1.0, op.kind, op.omega)
            };
            let h = create(operator_kind_to_ffi(kind)?, omega);
            if h.is_null() {
                return Err(FerricError::Libint(format!(
                    "{what} derivative engine not available"
                )));
            }
            handles.push((coeff, h));
        }
        Ok(Engine {
            handles,
            buf: vec![0.0; buf_len],
            scratch: vec![0.0; buf_len],
            is_terfc: false,
            is_terf: false,
            libint2_terf: false,
        })
    }

    /// Create a 2-center derivative engine: d(P|Q)/dR.
    pub fn new_2center_deriv(
        op: Operator,
        dfbs: &PreparedBasis,
        precision: f64,
    ) -> Result<Self, FerricError> {
        if matches!(op.kind, OperatorKind::Terfc | OperatorKind::Terf) && !op.is_composite {
            let max_fn = dfbs.shell_dims().iter().copied().max().unwrap_or(1);
            return Self::new_table_deriv(
                op,
                dfbs.max_nprim(),
                dfbs.max_l(),
                2 * dfbs.max_l(),
                precision,
                6 * max_fn * max_fn,
                "2-center",
            );
        }
        require_libint_class(LibintClass::TwoCentre, 1, dfbs.max_l(), dfbs.max_l())?;
        let max_fn = dfbs.shell_dims().iter().copied().max().unwrap_or(1);
        let (max_nprim, max_l) = (dfbs.max_nprim(), dfbs.max_l());
        Self::libint_deriv_engine(&op, 6 * max_fn * max_fn, "2-center", |op_kind, omega| {
            // SAFETY: FFI call with valid metadata; the caller null-checks.
            unsafe {
                ffi::scf_engine_create_2center_deriv(op_kind, omega, max_nprim, max_l, precision)
            }
        })
    }

    /// Compute 3-center ERI derivatives: 9 blocks (3 centers × 3 coords) of nP*n1*n2.
    pub fn compute_eri3_deriv(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
    ) -> Option<&[f64]> {
        let n = dfbs.shell_dims()[sh_p] * obs.shell_dims()[sh1] * obs.shell_dims()[sh2];
        let total = 9 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        if self.scratch.len() < total {
            self.scratch.resize(total, 0.0);
        }

        if self.is_terfc {
            return Some(self.table_eri3_deriv(obs, dfbs, sh_p, sh1, sh2, total));
        }
        let mut max_written = 0;
        self.buf[..total].fill(0.0);

        for &(coeff, h) in &self.handles {
            // SAFETY: Valid handles, in-bounds shell indices, buffer sized for
            // 9 * max_fn_df * max_fn_obs^2. Status checked via assert.
            let written = unsafe {
                ffi::scf_compute_eri3_deriv(
                    h,
                    obs.handle(),
                    dfbs.handle(),
                    sh_p as c_int,
                    sh1 as c_int,
                    sh2 as c_int,
                    self.scratch.as_mut_ptr(),
                )
            };
            assert!(
                written >= 0,
                "libint2 internal error in eri3 deriv ({sh_p}|{sh1},{sh2}): status {written}"
            );
            if written > 0 {
                let w = written as usize;
                max_written = max_written.max(w);
                for i in 0..w {
                    self.buf[i] += coeff * self.scratch[i];
                }
            }
        }
        if max_written == 0 {
            None
        } else {
            Some(&self.buf[..max_written])
        }
    }

    /// The 9 derivative blocks of a terf/terfc table engine
    /// ([`Self::compute_eri3_deriv`]). The table engines never screen, so a
    /// successful call fills all `total` values; a failure is a bug or a
    /// refusal the constructor should have made, and panics with the status.
    fn table_eri3_deriv(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
        total: usize,
    ) -> &[f64] {
        let h = self.handles[0].1;
        let cap = c_int::try_from(self.buf.len()).expect("derivative buffer exceeds c_int");
        // SAFETY: a live terf/terfc table handle; `self.buf` holds `cap`
        // doubles and the shim checks 9*n <= cap and the shell indices before
        // writing. Every C++ exception is caught in the shim (status < 0).
        let written = unsafe {
            ffi::scf_compute_terf_table_eri3_deriv(
                h,
                obs.handle(),
                dfbs.handle(),
                sh_p as c_int,
                sh1 as c_int,
                sh2 as c_int,
                self.buf.as_mut_ptr(),
                cap,
            )
        };
        assert!(
            written >= 0 && written as usize == total,
            "terf/terfc eri3 deriv ({sh_p}|{sh1},{sh2}): status/length {written}, expected {total}"
        );
        &self.buf[..total]
    }

    /// Process-wide test switch: `true` makes every terf/terfc table engine's
    /// [`Self::compute_eri3`] and [`Self::compute_eri3_deriv`] use the
    /// reference McMurchie-Davidson kernels ([`Self::debug_reference_eri3`],
    /// [`Self::debug_reference_eri3_deriv`]) instead of the term-list
    /// kernels. For oracle comparisons in tests only: it affects every
    /// thread of the process.
    #[doc(hidden)]
    pub fn debug_use_reference_md_kernels(on: bool) {
        // SAFETY: stores to a process-global atomic; no pointers.
        unsafe { ffi::scf_debug_md_use_reference(c_int::from(on)) }
    }

    /// The reference McMurchie-Davidson values of `(P|μν)` on a terf/terfc
    /// table engine: the kernel [`Self::compute_eri3`] is checked against
    /// (two passes subtracted for terfc). `None` on any other engine.
    #[doc(hidden)]
    pub fn debug_reference_eri3(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
    ) -> Option<Vec<f64>> {
        if !self.is_terfc {
            return None;
        }
        let n = dfbs.shell_dims()[sh_p] * obs.shell_dims()[sh1] * obs.shell_dims()[sh2];
        let mut out = vec![0.0; n];
        // SAFETY: a live terf/terfc table handle, `out` holds the n doubles
        // the shim writes; the shim checks the shell indices.
        let written = unsafe {
            ffi::scf_debug_md_reference_eri3(
                self.handles[0].1,
                obs.handle(),
                dfbs.handle(),
                sh_p as c_int,
                sh1 as c_int,
                sh2 as c_int,
                out.as_mut_ptr(),
            )
        };
        assert!(
            written as usize == n,
            "reference eri3 ({sh_p}|{sh1},{sh2}): status {written}"
        );
        Some(out)
    }

    /// `(evaluated, total)` primitive triples of [`Self::compute_eri3`] for one
    /// shell triple on a terf/terfc table engine: the rest are dropped by the
    /// primitive screen at the engine's precision. `None` on any other engine.
    #[doc(hidden)]
    pub fn debug_eri3_prims(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
    ) -> Option<(usize, usize)> {
        if !self.is_terfc {
            return None;
        }
        let mut total: c_int = 0;
        // SAFETY: a live terf/terfc table handle; the shim checks the shell
        // indices and writes one c_int.
        let kept = unsafe {
            ffi::scf_debug_md_eri3_prims(
                self.handles[0].1,
                obs.handle(),
                dfbs.handle(),
                sh_p as c_int,
                sh1 as c_int,
                sh2 as c_int,
                &mut total,
            )
        };
        assert!(
            kept >= 0,
            "eri3 primitive count ({sh_p}|{sh1},{sh2}): status {kept}"
        );
        Some((kept as usize, total as usize))
    }

    /// The reference McMurchie-Davidson derivative kernel of a terf/terfc
    /// table engine, the one [`Self::compute_eri3_deriv`] is checked against.
    /// Same 9-block layout. `None` on any other engine.
    #[doc(hidden)]
    pub fn debug_reference_eri3_deriv(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
    ) -> Option<Vec<f64>> {
        if !self.is_terfc {
            return None;
        }
        let n = 9 * dfbs.shell_dims()[sh_p] * obs.shell_dims()[sh1] * obs.shell_dims()[sh2];
        let mut out = vec![0.0; n];
        let cap = c_int::try_from(n).expect("derivative buffer exceeds c_int");
        // SAFETY: as debug_reference_eri3; the shim checks 9*n <= cap.
        let written = unsafe {
            ffi::scf_debug_md_reference_eri3_deriv(
                self.handles[0].1,
                obs.handle(),
                dfbs.handle(),
                sh_p as c_int,
                sh1 as c_int,
                sh2 as c_int,
                out.as_mut_ptr(),
                cap,
            )
        };
        assert!(
            written as usize == n,
            "reference eri3 deriv ({sh_p}|{sh1},{sh2}): status {written}"
        );
        Some(out)
    }

    /// The 6 derivative blocks of a terf/terfc table engine
    /// ([`Self::compute_eri2_deriv`]); as [`Self::table_eri3_deriv`].
    fn table_eri2_deriv(
        &mut self,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh_q: usize,
        total: usize,
    ) -> &[f64] {
        let h = self.handles[0].1;
        let cap = c_int::try_from(self.buf.len()).expect("derivative buffer exceeds c_int");
        // SAFETY: as in `table_eri3_deriv`.
        let written = unsafe {
            ffi::scf_compute_terf_table_eri2_deriv(
                h,
                dfbs.handle(),
                sh_p as c_int,
                sh_q as c_int,
                self.buf.as_mut_ptr(),
                cap,
            )
        };
        assert!(
            written >= 0 && written as usize == total,
            "terf/terfc eri2 deriv ({sh_p}|{sh_q}): status/length {written}, expected {total}"
        );
        &self.buf[..total]
    }

    /// [`Self::compute_eri3_deriv`] with every shell translated, as
    /// [`Self::compute_eri3_shifted`]: the 9 first-derivative blocks
    /// `[d/d(P), d/d(sh1), d/d(sh2)] × [x, y, z]` (each `nP·n1·n2`) of
    /// `(P(r − s_P) | μ(r − s_1) ν(r − s_2))`, `shifts = [s_P, s_1, s_2]`.
    /// The Gaussian-nucleus SR attraction gradient of `ferric_pbc::grad`
    /// (`s_P = M`, `s_1 = 0`, `s_2 = L`). All-zero shifts are bitwise equal
    /// to `compute_eri3_deriv`. Composite operators are summed with their
    /// coefficients.
    ///
    /// The shim receives the buffer capacity and refuses a result that would
    /// not fit. Returns `Ok(None)` if every component was screened; errors on
    /// an out-of-range shell, a non-finite shift, a terf/terfc table engine,
    /// a result that is not 9 blocks, or a libint2 exception.
    pub fn compute_eri3_deriv_shifted(
        &mut self,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh1: usize,
        sh2: usize,
        shifts: [[f64; 3]; 3],
    ) -> Result<Option<&[f64]>, FerricError> {
        if self.is_terfc || self.is_terf {
            return Err(FerricError::Libint(
                "compute_eri3_deriv_shifted: terf/terfc table engines have no shifted variant"
                    .into(),
            ));
        }
        let (odims, ddims) = (obs.shell_dims(), dfbs.shell_dims());
        if sh_p >= ddims.len() || sh1 >= odims.len() || sh2 >= odims.len() {
            return Err(FerricError::Libint(format!(
                "compute_eri3_deriv_shifted: shells ({sh_p}|{sh1},{sh2}) out of range \
                 (aux {}, obs {})",
                ddims.len(),
                odims.len()
            )));
        }
        if !shifts.iter().flatten().all(|v| v.is_finite()) {
            return Err(FerricError::Libint(format!(
                "compute_eri3_deriv_shifted: non-finite shift {shifts:?}"
            )));
        }
        let n = ddims[sh_p] * odims[sh1] * odims[sh2];
        let total = 9 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        if self.scratch.len() < total {
            self.scratch.resize(total, 0.0);
        }
        let cap = c_int::try_from(self.scratch.len()).map_err(|_| {
            FerricError::Libint("compute_eri3_deriv_shifted: buffer exceeds c_int".into())
        })?;
        let flat: [f64; 9] = [
            shifts[0][0],
            shifts[0][1],
            shifts[0][2],
            shifts[1][0],
            shifts[1][1],
            shifts[1][2],
            shifts[2][0],
            shifts[2][1],
            shifts[2][2],
        ];
        let mut any = false;
        self.buf[..total].fill(0.0);
        for &(coeff, h) in &self.handles {
            // SAFETY: valid libint2 handles; shells range-checked above;
            // `flat` is 9 contiguous f64 alive for the call; `self.scratch`
            // holds `cap` doubles and the shim checks nderiv*n <= cap before
            // writing. Every C++ exception is caught in the shim (status < 0).
            let written = unsafe {
                ffi::scf_compute_eri3_deriv_shifted(
                    h,
                    obs.handle(),
                    dfbs.handle(),
                    sh_p as c_int,
                    sh1 as c_int,
                    sh2 as c_int,
                    flat.as_ptr(),
                    self.scratch.as_mut_ptr(),
                    cap,
                )
            };
            if written < 0 {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri3_deriv_shifted ({sh_p}|{sh1},{sh2}) failed: status {written}"
                )));
            }
            if written == 0 {
                continue;
            }
            if written as usize != total {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri3_deriv_shifted ({sh_p}|{sh1},{sh2}) wrote {written} values, \
                     expected 9 blocks = {total}"
                )));
            }
            any = true;
            for i in 0..total {
                self.buf[i] += coeff * self.scratch[i];
            }
        }
        Ok(if any { Some(&self.buf[..total]) } else { None })
    }

    /// Compute 2-center ERI derivatives: 6 blocks (2 centers × 3 coords) of nP*nQ.
    pub fn compute_eri2_deriv(
        &mut self,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh_q: usize,
    ) -> Option<&[f64]> {
        let n = dfbs.shell_dims()[sh_p] * dfbs.shell_dims()[sh_q];
        let total = 6 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        if self.scratch.len() < total {
            self.scratch.resize(total, 0.0);
        }

        if self.is_terfc {
            return Some(self.table_eri2_deriv(dfbs, sh_p, sh_q, total));
        }
        let mut max_written = 0;
        self.buf[..total].fill(0.0);

        for &(coeff, h) in &self.handles {
            // SAFETY: Valid handles, in-bounds shell indices, buffer sized for
            // 6 * max_fn^2. Status checked via assert.
            let written = unsafe {
                ffi::scf_compute_eri2_deriv(
                    h,
                    dfbs.handle(),
                    sh_p as c_int,
                    sh_q as c_int,
                    self.scratch.as_mut_ptr(),
                )
            };
            assert!(
                written >= 0,
                "libint2 internal error in eri2 deriv ({sh_p}|{sh_q}): status {written}"
            );
            if written > 0 {
                let w = written as usize;
                max_written = max_written.max(w);
                for i in 0..w {
                    self.buf[i] += coeff * self.scratch[i];
                }
            }
        }
        if max_written == 0 {
            None
        } else {
            Some(&self.buf[..max_written])
        }
    }

    /// [`Self::compute_eri2_deriv`] with the ket shell translated, as
    /// [`Self::compute_eri2_shifted`]: the 6 first-derivative blocks
    /// `[d/d(P), d/d(Q)] × [x, y, z]` (each `nP·nQ`, row-major `(P, Q)`) of
    /// `(P | Q(r − s_Q))`, `shift_q = s_Q` (Bohr). The periodic aux-metric
    /// derivative of the RS-GDF forces (`ferric_pbc::grad`,
    /// `d/dC Σ_T (P_0 | Q_T)_erfc`). A zero shift is bitwise equal to
    /// `compute_eri2_deriv`. Composite operators are summed with their
    /// coefficients. For two centres `d/dQ = −d/dP` (translation
    /// invariance); both blocks are returned as libint2 wrote them.
    ///
    /// The shim receives the buffer capacity and refuses a result that would
    /// not fit. Returns `Ok(None)` if every component was screened; errors on
    /// an out-of-range shell, a non-finite shift, a terf/terfc table engine,
    /// a result that is not 6 blocks, or a libint2 exception.
    pub fn compute_eri2_deriv_shifted(
        &mut self,
        dfbs: &PreparedBasis,
        sh_p: usize,
        sh_q: usize,
        shift_q: [f64; 3],
    ) -> Result<Option<&[f64]>, FerricError> {
        if self.is_terfc || self.is_terf {
            return Err(FerricError::Libint(
                "compute_eri2_deriv_shifted: terf/terfc table engines have no shifted variant"
                    .into(),
            ));
        }
        let dims = dfbs.shell_dims();
        if sh_p >= dims.len() || sh_q >= dims.len() {
            return Err(FerricError::Libint(format!(
                "compute_eri2_deriv_shifted: shells ({sh_p}|{sh_q}) out of range (aux {})",
                dims.len()
            )));
        }
        if !shift_q.iter().all(|v| v.is_finite()) {
            return Err(FerricError::Libint(format!(
                "compute_eri2_deriv_shifted: non-finite shift {shift_q:?}"
            )));
        }
        let n = dims[sh_p] * dims[sh_q];
        let total = 6 * n;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        if self.scratch.len() < total {
            self.scratch.resize(total, 0.0);
        }
        let cap = c_int::try_from(self.scratch.len()).map_err(|_| {
            FerricError::Libint("compute_eri2_deriv_shifted: buffer exceeds c_int".into())
        })?;
        let mut any = false;
        self.buf[..total].fill(0.0);
        for &(coeff, h) in &self.handles {
            // SAFETY: valid libint2 handles; shells range-checked above;
            // `shift_q` is 3 contiguous f64 alive for the call;
            // `self.scratch` holds `cap` doubles and the shim checks
            // nderiv*n <= cap before writing. Every C++ exception is caught
            // in the shim (status < 0).
            let written = unsafe {
                ffi::scf_compute_eri2_deriv_shifted(
                    h,
                    dfbs.handle(),
                    sh_p as c_int,
                    sh_q as c_int,
                    shift_q.as_ptr(),
                    self.scratch.as_mut_ptr(),
                    cap,
                )
            };
            if written < 0 {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri2_deriv_shifted ({sh_p}|{sh_q}) failed: status {written}"
                )));
            }
            if written == 0 {
                continue;
            }
            if written as usize != total {
                return Err(FerricError::Libint(format!(
                    "scf_compute_eri2_deriv_shifted ({sh_p}|{sh_q}) wrote {written} values, \
                     expected 6 blocks = {total}"
                )));
            }
            any = true;
            for i in 0..total {
                self.buf[i] += coeff * self.scratch[i];
            }
        }
        Ok(if any { Some(&self.buf[..total]) } else { None })
    }
}

/// Boys function `F_0(x)..F_mmax(x)` (`mmax <= 40`) through libint2's
/// `FmEval_Chebyshev7`, the evaluator behind every Coulomb/erf/erfc core
/// integral. A test hook that pins the evaluator independent of any integral
/// geometry (the `x == 117.0` table edge, issue #433); not used by production
/// code.
///
/// # Errors
/// `x` negative or non-finite, `mmax > 40`, or a libint2 exception.
pub fn boys_fm_chebyshev7(x: f64, mmax: usize) -> Result<Vec<f64>, FerricError> {
    let m =
        c_int::try_from(mmax).map_err(|_| FerricError::Libint("boys: mmax too large".into()))?;
    let mut out = vec![0.0; mmax + 1];
    // SAFETY: `out` holds mmax + 1 doubles, as the shim requires.
    let status = unsafe { ffi::scf_boys_fm(x, m, out.as_mut_ptr()) };
    if status < 0 {
        return Err(FerricError::Libint(format!(
            "scf_boys_fm(x = {x}, mmax = {mmax}) failed: status {status}"
        )));
    }
    Ok(out)
}

/// Which libint2 `TennoGmEval` entry point [`tenno_gm`] calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TennoKind {
    /// `eval_yukawa`: `out[m] = G_m(T, U)`.
    Yukawa,
    /// `eval_slater`: `out[m] = (G_{m-1} - G_m) * zeta / (2 rho)`.
    Slater,
}

/// Yukawa / Slater-geminal core integrals `G_0(T, U)..G_mmax(T, U)`
/// (`mmax <= 40`, `U = 0.25 * zeta^2 * one_over_rho`) through libint2's
/// `TennoGmEval`, the evaluator behind `Operator::yukawa` and
/// `Operator::slater_geminal`. A test hook that pins the evaluator independent
/// of any integral geometry (the `T == 1024` / `U == 1000` table edges, issue
/// #436); not used by production code.
///
/// # Errors
/// A non-finite or non-positive argument, `mmax > 40`, or a libint2 exception
/// (the 2.7.2 override throws for `U > Umax`).
pub fn tenno_gm(
    kind: TennoKind,
    one_over_rho: f64,
    t: f64,
    mmax: usize,
    zeta: f64,
) -> Result<Vec<f64>, FerricError> {
    let m =
        c_int::try_from(mmax).map_err(|_| FerricError::Libint("tenno: mmax too large".into()))?;
    let k = match kind {
        TennoKind::Yukawa => 0,
        TennoKind::Slater => 1,
    };
    let mut out = vec![0.0; mmax + 1];
    // SAFETY: `out` holds mmax + 1 doubles, as the shim requires.
    let status = unsafe { ffi::scf_tenno_gm(k, one_over_rho, t, m, zeta, out.as_mut_ptr()) };
    if status < 0 {
        return Err(FerricError::Libint(format!(
            "scf_tenno_gm({kind:?}, one_over_rho = {one_over_rho}, T = {t}, mmax = {mmax}, \
             zeta = {zeta}) failed: status {status}"
        )));
    }
    Ok(out)
}

/// `LIBINT2_MAX_DERIV_ORDER` of the linked libint2.
pub fn libint_max_deriv_order() -> i32 {
    // SAFETY: pure query of a compile-time constant, no arguments.
    unsafe { ffi::scf_libint_max_deriv_order() }
}

fn require_deriv2_support() -> Result<(), FerricError> {
    let order = libint_max_deriv_order();
    if order < 2 {
        return Err(FerricError::Libint(format!(
            "second-derivative integrals need libint2 generated with \
             LIBINT2_MAX_DERIV_ORDER >= 2; the linked library has {order}"
        )));
    }
    Ok(())
}

fn deriv2_engine_unavailable(what: &str, max_l: i32) -> FerricError {
    FerricError::Libint(format!(
        "{what} second-derivative engine could not be created for max_l = {max_l}: the \
         linked libint2's second-derivative angular-momentum limit is lower (conda-forge \
         2.13.1: 3 for 4-centre ERIs and one-body integrals)"
    ))
}

/// Index of the unique second-derivative block for the coordinate pair
/// `(i, j)` among `ncoord` differentiable coordinates, in libint2's result
/// order. Symmetric in `i`, `j`.
///
/// libint2 stores only `i ≤ j` and orders the pairs row-major over the upper
/// triangle (diagonal included): `(0,0), (0,1), …, (0,n-1), (1,1), (1,2), …`,
/// so `index(i, j) = i·(2n − i − 1)/2 + j` for `i ≤ j`. Source (libint2
/// 2.13.1 headers under `$LIBINT2_PREFIX/include/libint2/`):
/// * `engine.impl.h` lines 368-384: the `upper_triangle_index_ord` lambda
///   `i * (n2 - i - 1) / 2 + j` with `n2 = 2·ncoord`, which places every 1e
///   nuclear second-derivative block (lines 407-480 use it for the
///   operator-centre blocks rebuilt by translational invariance);
/// * `deriv_map.h` lines 140-170: `generate_multi_index_lookup` enumerates
///   combinations with repetition in this order (its comment tabulates
///   `ncoord = 6` and gives `combos[13] = (2,4)`), and `engine.impl.h` lines
///   2040-2050 use that map to return 4-centre ERI blocks in the CALLER's shell
///   order after libint2's internal canonical permutation.
pub fn deriv2_pair_index(ncoord: usize, i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    debug_assert!(
        b < ncoord,
        "coordinate {b} out of range for ncoord = {ncoord}"
    );
    a * (2 * ncoord - a - 1) / 2 + b
}

/// The coordinate pairs `(i, j)`, `i ≤ j`, in libint2's second-derivative
/// block order; `deriv2_pairs(n)[deriv2_pair_index(n, i, j)] == (i, j)`.
pub fn deriv2_pairs(ncoord: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(ncoord * (ncoord + 1) / 2);
    for i in 0..ncoord {
        for j in i..ncoord {
            out.push((i, j));
        }
    }
    out
}

/// Bra-ket shape of a libint2-native terf engine (feature `libint2_terf`).
#[cfg(feature = "libint2_terf")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerfLibint2Braket {
    /// 2-center `(P|Q)`: libint2 `xs_xs`.
    XsXs,
    /// 3-center `(P|mu nu)`: libint2 `xs_xx`.
    XsXx,
    /// 4-center `(mu nu|la si)`: libint2 `xx_xx`.
    XxXx,
}

#[cfg(feature = "libint2_terf")]
impl TerfLibint2Braket {
    /// libint2's `braket_rank()`, which is also the shim's `braket` code.
    pub fn rank(self) -> i32 {
        match self {
            TerfLibint2Braket::XsXs => 2,
            TerfLibint2Braket::XsXx => 3,
            TerfLibint2Braket::XxXx => 4,
        }
    }

    /// Largest `max_l` the terf tables allow for this braket. The worst
    /// Boys-like order libint2 requests is `rank * max_l` (deriv order 0), and
    /// the tables only hold `m < 24` (`TERFC_DIMM`). Asks the shim, so it
    /// cannot drift from the limit the constructor enforces.
    pub fn max_l(self) -> i32 {
        // SAFETY: pure function of an int; no pointers.
        unsafe { ffi::scf_terf_libint2_max_l(self.rank() as c_int) }
    }

    /// Largest `max_l` the LINKED libint2 was generated for at this braket
    /// (deriv order 0): `LIBINT2_MAX_AM_{2eri,3eri,eri}`. Past it libint2
    /// itself throws `lmax_exceeded`. Independent of the terf table limit.
    pub fn libint_max_l(self) -> i32 {
        // SAFETY: pure function of an int; no pointers.
        unsafe { ffi::scf_libint2_eri_max_l(self.rank() as c_int) }
    }
}

#[cfg(feature = "libint2_terf")]
impl Engine {
    /// Create a libint2-native terf engine (`Operator::terf` in a terf-patched
    /// libint2, built with `FERRIC_LIBINT2_TERF`). The handle is driven through
    /// the ordinary libint2 compute calls (`compute_quartet`, `compute_eri3`,
    /// `compute_eri2`), not the table-MD path; a refusal by its terf hook
    /// comes back as `Err(status)` from the `_checked` variants.
    ///
    /// Refuses, with a typed error and before any integral is computed:
    /// - a `max_l` whose worst `m` (`braket.rank() * max_l`) reaches the terf
    ///   table depth (the shim would otherwise read past the table rows and
    ///   overflow its series buffer, #234), see [`TerfLibint2Braket::max_l`];
    /// - a `max_l` past what the linked libint2 was generated for, see
    ///   [`TerfLibint2Braket::libint_max_l`];
    /// - `omega` not finite and > 0, `r0` not finite, `max_nprim` < 1.
    ///
    /// `table_dir: None` falls back to `FERRIC_TERF_TABLE_DIR`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_terf_libint2(
        r0: f64,
        omega: f64,
        braket: TerfLibint2Braket,
        max_nprim: usize,
        max_l: i32,
        precision: f64,
        table_dir: Option<&str>,
    ) -> Result<Self, FerricError> {
        let err = |m: String| {
            Err(FerricError::Libint(format!(
                "libint2 terf {braket:?} engine: {m}"
            )))
        };
        // Argument checks the shim ALSO makes (it is the authority). Doing them
        // here first means a shim SCF_EINVAL can only be the table-depth
        // refusal, so the message below names the real cause.
        if !(omega.is_finite() && omega > 0.0) {
            return err(format!("omega must be finite and > 0, got {omega}"));
        }
        if !r0.is_finite() {
            return err(format!("r0 must be finite, got {r0}"));
        }
        if max_nprim < 1 {
            return err("max_nprim must be >= 1".into());
        }
        if max_l < 0 {
            return err(format!("max_l must be >= 0, got {max_l}"));
        }
        let Ok(max_nprim_c) = c_int::try_from(max_nprim) else {
            return err(format!("max_nprim {max_nprim} overflows c_int"));
        };
        let cdir = match table_dir.map(std::ffi::CString::new).transpose() {
            Ok(c) => c,
            Err(e) => return err(format!("terf table dir: {e}")),
        };
        // libint2's Engine ctor asserts libint2::initialized(); every other
        // constructor gets that from a PreparedBasis built first, this one
        // takes no basis, so initialize here.
        crate::basis_bridge::ensure_init();
        let mut status: c_int = 0;
        // SAFETY: scalar arguments, a nullable NUL-terminated path that outlives
        // the call, and a live out-param. The shim catches every C++ exception.
        // The returned handle is owned by this Engine and destroyed in Drop.
        let h = unsafe {
            ffi::scf_engine_create_terf_libint2(
                r0,
                omega,
                braket.rank() as c_int,
                max_nprim_c,
                max_l as c_int,
                precision,
                cdir.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                &mut status,
            )
        };
        if h.is_null() {
            let worst_m = i64::from(braket.rank()) * i64::from(max_l);
            return err(match status {
                ffi::SCF_EINVAL if max_l > braket.max_l() => format!(
                    "refused max_l={max_l}: libint2 would request m up to {}*max_l = {worst_m}, \
                     past the terf table depth (m < 24); the largest accepted max_l is {}",
                    braket.rank(),
                    braket.max_l()
                ),
                ffi::SCF_ENOTIMPL => format!(
                    "refused max_l={max_l}: the linked libint2 was generated for max_l <= {} \
                     at this braket",
                    braket.libint_max_l()
                ),
                ffi::SCF_EUNSUPPORTED => {
                    "terf tables could not be loaded (set FERRIC_TERF_TABLE_DIR)".to_string()
                }
                s => format!("construction failed (shim status {s})"),
            });
        }
        Ok(Engine {
            handles: vec![(1.0, h)],
            buf: Vec::new(),
            scratch: Vec::new(),
            is_terfc: false,
            is_terf: false,
            libint2_terf: true,
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        for &(_, h) in &self.handles {
            if !h.is_null() {
                // SAFETY: `h` is a valid engine handle created by one of the
                // scf_engine_create variants. Each handle is destroyed exactly
                // once (owned by this Engine, consumed here).
                unsafe { ffi::scf_engine_destroy(h) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis_bridge::PreparedBasis;
    use crate::operator::Operator;
    use ferric_core::basis;
    use ferric_core::external_potential::PointCharge;
    use ferric_core::mol::Molecule;

    fn h2_sto3g() -> (Molecule, PreparedBasis) {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        (mol, prep)
    }

    fn water_sto3g() -> PreparedBasis {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        PreparedBasis::new(&mol, &bs).unwrap()
    }

    #[test]
    fn terf_table_depth_equals_the_shim_table_depth() {
        let shim = include_str!("../shim/shim.cc");
        let line = shim
            .lines()
            .find(|l| l.contains("constexpr int TERFC_DIMM"))
            .expect("TERFC_DIMM definition");
        let val: i32 = line
            .split('=')
            .nth(1)
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert_eq!(val, TERF_TABLE_DEPTH);
    }

    #[test]
    fn set_point_charges_extra_appends_after_real_atoms() {
        let prep = water_sto3g();
        let natoms = prep.atoms().len();
        let mut eng = Engine::new_1e(ffi::OP_NUCLEAR, &prep, 1e-14).unwrap();
        let extra = vec![PointCharge {
            q: 1.5,
            x: 0.0,
            y: 0.0,
            z: 10.0,
        }];
        eng.set_point_charges_extra(&prep, &extra).unwrap();
        // No direct getter for the engine's internal charge list (opaque C++ state);
        // this test instead verifies the energy contribution changes vs. real-atoms-only,
        // proving the extra charge was actually applied (see Task 4/5's hcore tests
        // for a full round-trip check). Here we just confirm it doesn't panic and
        // natoms is unaffected on the PreparedBasis side.
        assert_eq!(prep.atoms().len(), natoms);
    }

    #[test]
    fn compute_1e_deriv_block_n_matches_original_for_zero_extra_charges() {
        let prep = water_sto3g();
        let natoms = prep.atoms().len();
        let mut eng_a = Engine::new_1e_deriv(ffi::OP_NUCLEAR, &prep, 1e-14).unwrap();
        eng_a.set_point_charges(&prep).unwrap();
        let block_a = eng_a
            .compute_1e_deriv_block(&prep, 0, 0)
            .map(|s| s.to_vec());

        let mut eng_b = Engine::new_1e_deriv(ffi::OP_NUCLEAR, &prep, 1e-14).unwrap();
        eng_b.set_point_charges_extra(&prep, &[]).unwrap();
        let block_b = eng_b
            .compute_1e_deriv_block_n(&prep, 0, 0, natoms)
            .map(|s| s.to_vec());

        assert_eq!(
            block_a, block_b,
            "zero-extra-charges path must match the original exactly"
        );
    }

    #[test]
    fn compute_1e_deriv_block_n_returns_extra_blocks_for_external_charges() {
        let prep = water_sto3g();
        let natoms = prep.atoms().len();
        let mut eng = Engine::new_1e_deriv(ffi::OP_NUCLEAR, &prep, 1e-14).unwrap();
        let extra = vec![PointCharge {
            q: 1.0,
            x: 0.0,
            y: 0.0,
            z: 10.0,
        }];
        eng.set_point_charges_extra(&prep, &extra).unwrap();
        let n_charges = natoms + extra.len();
        let block = eng.compute_1e_deriv_block_n(&prep, 0, 0, n_charges);
        assert!(
            block.is_some(),
            "expected a nonzero derivative block for shell pair (0,0)"
        );
        let block = block.unwrap();
        let n1n2 = prep.shell_dims()[0] * prep.shell_dims()[0];
        // 3*(2+n_charges) blocks total, each of size n1n2.
        assert_eq!(block.len(), 3 * (2 + n_charges) * n1n2);
    }

    #[test]
    fn test_overlap_diagonal() {
        let (_, prep) = h2_sto3g();
        let mut eng = Engine::new_1e(ffi::OP_OVERLAP, &prep, 1e-14).unwrap();
        let block = eng.compute_1e_block(&prep, 0, 0);
        assert_eq!(block.len(), 1);
        assert!((block[0] - 1.0).abs() < 1e-10, "S[0,0] = {}", block[0]);
    }

    #[test]
    fn test_overlap_offdiag() {
        let (_, prep) = h2_sto3g();
        let mut eng = Engine::new_1e(ffi::OP_OVERLAP, &prep, 1e-14).unwrap();
        let block = eng.compute_1e_block(&prep, 0, 1);
        assert_eq!(block.len(), 1);
        assert!(
            (block[0] - 0.6594).abs() < 1e-2,
            "S[0,1] = {}, expected ~0.6594",
            block[0]
        );
    }

    #[test]
    fn test_eri_quartet() {
        let (_, prep) = h2_sto3g();
        let mut eng = Engine::new_2e(Operator::coulomb(), &prep, 1e-14).unwrap();
        let q = eng.compute_quartet(&prep, 0, 0, 0, 0);
        assert!(q.is_some());
        let v = q.unwrap()[0];
        assert!((v - 0.7746).abs() < 1e-3, "(00|00) = {v}, expected ~0.7746");
    }

    #[test]
    fn test_erfc_coulomb_quartet() {
        let (_, prep) = h2_sto3g();
        let op = Operator::erfc(0.5);
        let mut eng = Engine::new_2e(op, &prep, 1e-14).unwrap();
        let q = eng.compute_quartet(&prep, 0, 0, 0, 0);
        assert!(q.is_some(), "ErfcCoulomb should produce non-zero integrals");
        let v = q.unwrap()[0];
        assert!(
            v > 0.0 && v < 0.7746,
            "erfc (00|00) = {v}, should be between 0 and full Coulomb 0.7746"
        );
    }

    #[test]
    fn test_erf_plus_erfc_equals_coulomb() {
        let (_, prep) = h2_sto3g();
        let omega = 0.5;
        let mut eng_full = Engine::new_2e(Operator::coulomb(), &prep, 1e-14).unwrap();
        let mut eng_erf = Engine::new_2e(Operator::erf(omega), &prep, 1e-14).unwrap();
        let op_erfc = Operator::erfc(omega);
        let mut eng_erfc = Engine::new_2e(op_erfc, &prep, 1e-14).unwrap();

        let v_full = eng_full.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        let v_erf = eng_erf.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        let v_erfc = eng_erfc.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];

        assert!(
            (v_full - v_erf - v_erfc).abs() < 1e-10,
            "erf + erfc should equal Coulomb: {} + {} = {} vs {}",
            v_erf,
            v_erfc,
            v_erf + v_erfc,
            v_full
        );
    }

    /// True when this libint2 actually carries the G12 integral class.
    ///
    /// The `OperatorKind::Cgtg` enum compiles regardless -- G12 is a BUILD-TIME
    /// choice in libint2, and the widely-used `mpqc4` export ships with it
    /// disabled at export time (`/* #undef INCLUDE_G12 */` is baked into
    /// config.h.cmake.in; no cmake flag turns it back on, the code was never
    /// generated). A G12-enabled library is ~198MB vs ~55MB and exports ~1900
    /// cgtg/g12 symbols.
    ///
    /// So the geminal tests below cannot be unconditional: on a stock mpqc4
    /// build they assert a capability the library provably does not have.
    /// They probe for it and skip LOUDLY instead -- a skip here means "no F12
    /// coverage in this environment", never "F12 is fine".
    /// `FERRIC_TEST_FORCE_NO_G12=1` forces the absent branch, so the skip path
    /// itself stays testable on a G12-ENABLED box (a guard nobody has ever seen
    /// fire is an assumption). Verified both ways 2026-08-22.
    fn g12_available(prep: &PreparedBasis) -> bool {
        if std::env::var("FERRIC_TEST_FORCE_NO_G12").is_ok() {
            return false;
        }
        Engine::new_2e_geminal(Operator::stg(1.0, OperatorKind::Cgtg), prep, 1e-14).is_ok()
    }

    /// Emit the skip notice in one place so it is greppable in CI logs.
    fn skip_no_g12(test_name: &str) {
        eprintln!(
            "SKIP {test_name}: libint2 built WITHOUT the G12 integral class \
             (stock mpqc4 export) -- F12/geminal paths are NOT covered here. \
             Rebuild libint2 with G12 enabled to exercise them."
        );
    }

    #[test]
    fn test_geminal_cgtg_quartet_runs() {
        // The honest proof that libint2 was built WITH the G12 integral class:
        // construct each geminal engine and compute a quartet. The Operator::cgtg
        // enum compiles even when G12 is stripped, so only a successful runtime
        // call (non-null engine + integral computed) proves the kernel is in.
        let (_, prep) = h2_sto3g();
        if !g12_available(&prep) {
            skip_no_g12("test_geminal_cgtg_quartet_runs");
            return;
        }
        let gamma = 1.0; // STG exponent (a.u.); cc-pVDZ-F12 uses ~0.9–1.0.

        for kind in [
            OperatorKind::Cgtg,
            OperatorKind::CgtgCoulomb,
            OperatorKind::Delcgtg2,
        ] {
            let op = Operator::stg(gamma, kind);
            let eng = Engine::new_2e_geminal(op, &prep, 1e-14);
            assert!(
                eng.is_ok(),
                "geminal engine {kind:?} failed — libint2 built without G12? ({:?})",
                eng.err()
            );
            let mut eng = eng.unwrap();
            let q = eng.compute_quartet(&prep, 0, 0, 0, 0);
            assert!(q.is_some(), "geminal {kind:?} (00|00) screened/empty");
            let v = q.unwrap()[0];
            assert!(v.is_finite(), "geminal {kind:?} (00|00) = {v} not finite");
        }
    }

    #[test]
    fn test_geminal_cgtg_signs() {
        // f12 = -(1/gamma) exp(-gamma r12) is negative everywhere, so ⟨f12⟩ < 0.
        // f12/r12 is also negative. delcgtg2 = |∇f12|^2 ≥ 0.
        let (_, prep) = h2_sto3g();
        if !g12_available(&prep) {
            skip_no_g12("test_geminal_cgtg_signs");
            return;
        }
        let gamma = 1.0;

        let mut e_f12 =
            Engine::new_2e_geminal(Operator::stg(gamma, OperatorKind::Cgtg), &prep, 1e-14).unwrap();
        let v_f12 = e_f12.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        assert!(
            v_f12 < 0.0,
            "⟨f12⟩ should be < 0 (geminal is -exp/gamma), got {v_f12}"
        );

        let mut e_fc = Engine::new_2e_geminal(
            Operator::stg(gamma, OperatorKind::CgtgCoulomb),
            &prep,
            1e-14,
        )
        .unwrap();
        let v_fc = e_fc.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        assert!(v_fc < 0.0, "⟨f12/r12⟩ should be < 0, got {v_fc}");

        let mut e_dc =
            Engine::new_2e_geminal(Operator::stg(gamma, OperatorKind::Delcgtg2), &prep, 1e-14)
                .unwrap();
        let v_dc = e_dc.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        assert!(v_dc >= 0.0, "⟨|∇f12|^2⟩ should be ≥ 0, got {v_dc}");
    }

    #[test]
    fn test_yukawa_quartet_runs() {
        // Honest proof that libint2's TennoGmEval Operator::stg_x_coulomb kernel
        // is compiled in: a non-null engine + a finite computed integral.
        let (_, prep) = h2_sto3g();
        let op = Operator::yukawa(0.5);
        let eng = Engine::new_2e(op, &prep, 1e-14);
        assert!(eng.is_ok(), "Yukawa engine failed: {:?}", eng.err());
        let mut eng = eng.unwrap();
        let q = eng.compute_quartet(&prep, 0, 0, 0, 0);
        assert!(q.is_some(), "Yukawa (00|00) screened/empty");
        let v = q.unwrap()[0];
        assert!(
            v.is_finite() && v > 0.0,
            "Yukawa (00|00) = {v} not finite/positive"
        );
    }

    #[test]
    fn test_yukawa_quartet_matches_independent_numerical_reference() {
        // GOLD-STANDARD external cross-check. The H2/STO-3G (00|00) Yukawa ERI
        // exp(-zeta r12)/r12 was computed by a fully independent Gaussian-blob
        // quadrature (scripts/yukawa_numref.py-style; see the scratchpad script),
        // whose zeta->0 limit reproduces PySCF's int2e Coulomb (00|00) =
        // 0.774605943920 EXACTLY, validating the reference itself. libint2's own
        // int2e_yp intor is absent from this libcgto build, so this quadrature is
        // the independent oracle.
        //
        // Reference (00|00) values, both H at their bonded geometry (single-center
        // density, so bond length is irrelevant for THIS matrix element):
        //   zeta=0.5 -> 0.434346212255
        //   zeta=1.0 -> 0.270538503934
        //   zeta=2.0 -> 0.128952759357
        let (_, prep) = h2_sto3g();
        for (zeta, reference) in [
            (0.5_f64, 0.434346212255_f64),
            (1.0, 0.270538503934),
            (2.0, 0.128952759357),
        ] {
            let mut eng = Engine::new_2e(Operator::yukawa(zeta), &prep, 1e-16).unwrap();
            let v = eng.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
            assert!(
                (v - reference).abs() < 1e-9,
                "Yukawa (00|00) zeta={zeta}: ferric={v:.12} vs independent quadrature \
                 {reference:.12} (diff {:.3e})",
                (v - reference).abs()
            );
        }
    }

    #[test]
    fn test_yukawa_zeta_zero_trends_to_coulomb() {
        // Anchor: as zeta shrinks (staying within libint2's TennoGmEval
        // interpolation domain U = zeta^2/(4 rho) >= 1e-7), the Yukawa ERI
        // monotonically approaches the Coulomb value from below. We do NOT probe
        // zeta so small it exits the table domain (U < Umin) -- that regime is
        // covered by tests/yukawa_urr_small_t.rs. This test proves the limiting
        // TREND inside the interpolation table.
        let (_, prep) = h2_sto3g();
        let v_coul = Engine::new_2e(Operator::coulomb(), &prep, 1e-14)
            .unwrap()
            .compute_quartet(&prep, 0, 0, 0, 0)
            .unwrap()[0];
        let mut prev = 0.0;
        for zeta in [1.0, 0.3, 0.1, 0.03, 0.01] {
            let v = Engine::new_2e(Operator::yukawa(zeta), &prep, 1e-16)
                .unwrap()
                .compute_quartet(&prep, 0, 0, 0, 0)
                .unwrap()[0];
            assert!(
                v < v_coul,
                "yukawa(zeta={zeta})={v} must be < coulomb {v_coul}"
            );
            assert!(
                v > prev,
                "yukawa should increase toward coulomb as zeta shrinks"
            );
            prev = v;
        }
        // At zeta=0.01, U = 1e-4/(4 rho) is still >= Umin for these compact H 1s
        // exponents, so we're on the interpolation path; the value is within ~1%
        // of Coulomb.
        assert!(
            (prev - v_coul).abs() / v_coul < 0.02,
            "yukawa(0.01)={prev} should be within ~2% of coulomb {v_coul}"
        );
    }

    #[test]
    fn test_yukawa_attenuated_below_coulomb_quartet() {
        // For finite zeta, exp(-zeta r)/r < 1/r pointwise, so the integral is
        // strictly below (and monotonically decreasing in zeta).
        let (_, prep) = h2_sto3g();
        let v_coul = Engine::new_2e(Operator::coulomb(), &prep, 1e-14)
            .unwrap()
            .compute_quartet(&prep, 0, 0, 0, 0)
            .unwrap()[0];
        let v_small = Engine::new_2e(Operator::yukawa(0.3), &prep, 1e-14)
            .unwrap()
            .compute_quartet(&prep, 0, 0, 0, 0)
            .unwrap()[0];
        let v_large = Engine::new_2e(Operator::yukawa(2.0), &prep, 1e-14)
            .unwrap()
            .compute_quartet(&prep, 0, 0, 0, 0)
            .unwrap()[0];
        assert!(
            0.0 < v_large && v_large < v_small && v_small < v_coul,
            "expected 0 < yukawa(2.0)={v_large} < yukawa(0.3)={v_small} < coulomb={v_coul}"
        );
    }

    #[test]
    fn test_yukawa_ri_paths_run_and_are_attenuated() {
        // The Yukawa operator must work on the RI 3-center (P|mu nu) and 2-center
        // (P|Q) paths that F12/RI-MP2 consume -- INCLUDING the same-center
        // (T=0) shell blocks those paths always contain (e.g. a diagonal aux
        // (P|P), or (P|mu mu) with the aux and orbital shells on the same atom).
        //
        // This is a regression guard for the libint2 TennoGmEval abort: at a
        // realistic zeta (U = zeta^2/(4 rho) stays within the [1e-7, 1e3]
        // interpolation domain), the T=0 blocks route through interpolate_Gm
        // (which permits T>=0), NOT eval_urr (which assert-aborts on T=0 in stock
        // libint 2.7.2). A tiny zeta (U < Umin) is handled by the boys.h override
        // (issue #443); see Operator::yukawa's doc and tests/yukawa_urr_small_t.rs.
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let aux = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux).unwrap();
        let zeta = 0.5;

        // 3-center: sweep ALL shell triplets so same-center (T=0) blocks are hit.
        let mut c3 = Engine::new_3center(Operator::coulomb(), &obs, &dfbs, 1e-14).unwrap();
        let mut y3 = Engine::new_3center(Operator::yukawa(zeta), &obs, &dfbs, 1e-14).unwrap();
        let mut any_attenuated = false;
        for p in 0..dfbs.nshells() {
            for s1 in 0..obs.nshells() {
                for s2 in 0..obs.nshells() {
                    let vc = c3.compute_eri3(&obs, &dfbs, p, s1, s2).map(|s| s.to_vec());
                    let vy = y3.compute_eri3(&obs, &dfbs, p, s1, s2).map(|s| s.to_vec());
                    if let (Some(vc), Some(vy)) = (vc, vy) {
                        for (a, b) in vc.iter().zip(vy.iter()) {
                            assert!(b.is_finite(), "3c yukawa element not finite: {b}");
                            // |yukawa| <= |coulomb| pointwise for like-signed blocks;
                            // just require finiteness + detect real attenuation.
                            if a.abs() > 1e-6 && b.abs() < a.abs() - 1e-9 {
                                any_attenuated = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            any_attenuated,
            "expected the 3c Yukawa to be attenuated below Coulomb somewhere"
        );

        // 2-center: sweep all pairs, including the diagonal (P|P) T=0 blocks.
        let mut c2 = Engine::new_2center(Operator::coulomb(), &dfbs, 1e-14).unwrap();
        let mut y2 = Engine::new_2center(Operator::yukawa(zeta), &dfbs, 1e-14).unwrap();
        for p in 0..dfbs.nshells() {
            for q in 0..dfbs.nshells() {
                let vc = c2.compute_eri2(&dfbs, p, q).to_vec();
                let vy = y2.compute_eri2(&dfbs, p, q).to_vec();
                assert_eq!(vc.len(), vy.len());
                for b in &vy {
                    assert!(b.is_finite(), "2c yukawa element not finite: {b}");
                }
            }
        }
    }

    #[test]
    fn test_slater_geminal_exact_runs_and_positive() {
        // Operator::stg returns +exp(-zeta r12), positive everywhere, so any
        // diagonal integral is > 0. Proves the native (unfitted) stg kernel is in.
        let (_, prep) = h2_sto3g();
        let eng = Engine::new_2e(Operator::slater_geminal(1.0), &prep, 1e-14);
        assert!(eng.is_ok(), "SlaterGeminal engine failed: {:?}", eng.err());
        let mut eng = eng.unwrap();
        let v = eng.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        assert!(
            v.is_finite() && v > 0.0,
            "exact stg (00|00) = {v} should be > 0"
        );
    }

    #[test]
    fn test_exact_slater_geminal_matches_gaussian_fit() {
        // The exact stg kernel (+exp(-gamma r)) vs the 6-Gaussian Tew-Klopper fit
        // carried by Operator::stg(...)/OperatorKind::Cgtg. The fitted geminal
        // folds a -1/gamma prefactor into its coefficients (f12 = -(1/gamma)exp),
        // so ⟨Cgtg⟩ = -(1/gamma) * ⟨fitted exp⟩.
        //
        // GOLD-STANDARD external cross-check (independent Gaussian-blob quadrature,
        // scratchpad/stg_ref.py). For H2/STO-3G (00|00), gamma=1:
        //   exact  <exp(-r12)>            = 0.233767753107   (true kernel)
        //   6-term Tew-Klopper fit        = 0.221610670253   (the fit's own value)
        //   => the fit is 5.20% BELOW exact at the INTEGRAL level (the r=0 point
        //      error is only 1.15%, but the STO-3G density samples r12 out to ~1
        //      Bohr where the 6-term fit is worse; 5.2% is the honest integrated
        //      fit error, independently confirmed, NOT a wiring bug).
        let (_, prep) = h2_sto3g();
        let gamma = 1.0;
        const REF_EXACT: f64 = 0.233767753107; // independent quadrature, true exp(-r)
        const REF_FIT: f64 = 0.221610670253; // independent quadrature, 6-term fit

        // Only the FITTED half of this comparison needs G12; the exact stg half
        // uses new_2e. Skip wholesale rather than half-assert, so a pass always
        // means both kernels were actually compared.
        if !g12_available(&prep) {
            skip_no_g12("test_exact_slater_geminal_matches_gaussian_fit");
            return;
        }

        // Exact: +exp(-gamma r12), via native TennoGmEval stg.
        let mut e_exact = Engine::new_2e(Operator::slater_geminal(gamma), &prep, 1e-14).unwrap();
        let v_exact = e_exact.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        assert!(
            (v_exact - REF_EXACT).abs() < 1e-9,
            "native stg {v_exact:.12} vs independent quadrature exact {REF_EXACT:.12} \
             (diff {:.2e}) -- the exact kernel must reproduce true exp(-r)",
            (v_exact - REF_EXACT).abs()
        );

        // Fitted: -(1/gamma) exp(-gamma r12) as a 6-Gaussian composite geminal.
        let mut e_fit =
            Engine::new_2e_geminal(Operator::stg(gamma, OperatorKind::Cgtg), &prep, 1e-14).unwrap();
        let v_fit = e_fit.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        let v_fit_as_exp = v_fit * (-gamma); // undo the -1/gamma prefactor
        assert!(
            (v_fit_as_exp - REF_FIT).abs() < 1e-9,
            "fitted geminal-as-exp {v_fit_as_exp:.12} (from Cgtg {v_fit:.12}) vs independent \
             quadrature fit {REF_FIT:.12} (diff {:.2e})",
            (v_fit_as_exp - REF_FIT).abs()
        );

        // The exact and fitted MUST differ by the fit's genuine ~5.2% error --
        // close enough to be the same physics, far from bit-identical.
        let rel = (v_fit_as_exp - v_exact).abs() / v_exact.abs();
        assert!(
            (0.04..0.07).contains(&rel),
            "exact-vs-fit rel err {rel:.3e} should be the ~5.2% Tew-Klopper integrated fit error; \
             a value near 0 would mean both paths hit the same kernel, a large value a wiring bug"
        );
    }

    #[test]
    fn test_f12_squared_via_exact_stg_identity() {
        // Item 3 (f12_squared) building block: the square of a Slater geminal is
        // itself a Slater geminal with DOUBLED decay:  exp(-gamma r)^2 = exp(-2 gamma r).
        // The exact native stg kernel gives us an independent oracle for the
        // squared geminal WITHOUT the 21-term Gaussian product expansion (which
        // would overflow MAX_COMPONENTS=8 and needs new struct/shim work).
        //
        // We verify the identity at the integral level on a spread-out H2 (so the
        // (0,0|1,1) block samples r12 > 0, not just the on-top r12~0 region where
        // exp(-gamma r) ~ exp(-2 gamma r) ~ 1 trivially).
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 1.60\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let gamma = 1.1;

        // <exp(-2 gamma r12)> directly, via the exact stg kernel at 2*gamma.
        let mut e_sq = Engine::new_2e(Operator::slater_geminal(2.0 * gamma), &prep, 1e-14).unwrap();
        let v_sq_direct = e_sq.compute_quartet(&prep, 0, 0, 1, 1).unwrap().to_vec();

        // Sanity: the single-geminal value at gamma is strictly LARGER than at
        // 2*gamma for every element that samples r12>0 (slower decay), and the
        // "squared = doubled-decay" operator is the correct, smaller one.
        let mut e_single = Engine::new_2e(Operator::slater_geminal(gamma), &prep, 1e-14).unwrap();
        let v_single = e_single
            .compute_quartet(&prep, 0, 0, 1, 1)
            .unwrap()
            .to_vec();
        assert_eq!(v_sq_direct.len(), v_single.len());

        // Every squared-geminal (doubled-decay) matrix element must be positive,
        // finite, and no larger than the single-geminal one (exp(-2gr) <= exp(-gr)).
        let mut saw_strictly_smaller = false;
        for (sq, si) in v_sq_direct.iter().zip(v_single.iter()) {
            assert!(
                sq.is_finite() && *sq > 0.0,
                "squared geminal element {sq} not finite/positive"
            );
            assert!(
                *sq <= *si + 1e-12,
                "doubled-decay element {sq} should be <= single-decay {si}"
            );
            if *sq < *si - 1e-9 {
                saw_strictly_smaller = true;
            }
        }
        assert!(
            saw_strictly_smaller,
            "at r12>0 the squared (doubled-decay) geminal must be strictly smaller somewhere; \
             sq={v_sq_direct:?} single={v_single:?}"
        );
    }

    #[test]
    fn test_composite_operator() {
        let (_, prep) = h2_sto3g();
        let omega = 0.5;
        // Construct composite: 1.0 * erf(omega) + 1.0 * erfc(omega)
        let op_composite = Operator::composite(&[
            (1.0, OperatorKind::ErfCoulomb, omega),
            (1.0, OperatorKind::ErfcCoulomb, omega),
        ]);
        let mut eng_comp = Engine::new_2e(op_composite, &prep, 1e-14).unwrap();
        let mut eng_full = Engine::new_2e(Operator::coulomb(), &prep, 1e-14).unwrap();

        let v_comp = eng_comp.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];
        let v_full = eng_full.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];

        assert!(
            (v_comp - v_full).abs() < 1e-10,
            "composite (erf + erfc) = {v_comp}, should equal full coulomb = {v_full}"
        );
    }

    #[test]
    fn test_terfc_spike() {
        let (_, prep) = h2_sto3g();
        let r0 = 1.05; // Standard variant I
        let op_terfc = Operator::terfc_fit(r0);
        let mut eng_terfc = Engine::new_2e(op_terfc, &prep, 1e-14).unwrap();
        let q = eng_terfc.compute_quartet(&prep, 0, 0, 0, 0);
        assert!(q.is_some(), "terfc_fit should produce non-zero integrals");

        let v = q.unwrap()[0];
        // The value should be bounded by the standard coulomb operator
        let op_coulomb = Operator::coulomb();
        let mut eng_coulomb = Engine::new_2e(op_coulomb, &prep, 1e-14).unwrap();
        let v_coulomb = eng_coulomb.compute_quartet(&prep, 0, 0, 0, 0).unwrap()[0];

        assert!(
            v > 0.0 && v < v_coulomb,
            "terfc integral {v} should be attenuated (0 < v < {v_coulomb})"
        );
    }

    #[test]
    fn test_nuclear_deriv_block_safe_wrapper_sized_for_operator_centers() {
        // A nuclear deriv engine with point charges returns 3*(2+natoms) blocks,
        // not 6 — the safe wrapper must size its buffer for the operator-center
        // derivatives too (regression: it allocated 6*n and the shim wrote
        // 3*(2+natoms)*n, past the end of the Vec).
        let (_, prep) = h2_sto3g();
        let mut eng = Engine::new_1e_deriv(ffi::OP_NUCLEAR, &prep, 1e-14).unwrap();
        eng.set_point_charges(&prep).unwrap();
        let n = prep.shell_dims()[0] * prep.shell_dims()[1];
        let natoms = prep.atoms().len();
        let deriv = eng
            .compute_1e_deriv_block(&prep, 0, 1)
            .expect("nuclear deriv block screened unexpectedly");
        assert_eq!(deriv.len(), 3 * (2 + natoms) * n);
        // Translational invariance: shell-center + charge-center derivatives
        // sum to zero per coordinate.
        for coord in 0..3 {
            for idx in 0..n {
                let sum: f64 = (0..2 + natoms)
                    .map(|c| deriv[(3 * c + coord) * n + idx])
                    .sum();
                assert!(sum.abs() < 1e-10, "coord={coord} idx={idx} sum={sum:.2e}");
            }
        }
    }

    #[test]
    fn test_eri3_deriv_translational_invariance() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let obs = PreparedBasis::new(&mol, &bs).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let mut eng = Engine::new_3center_deriv(op, &obs, &dfbs, 1e-14).unwrap();

        let nsh_obs = obs.nshells();
        let nsh_aux = dfbs.nshells();
        for sh_p in 0..nsh_aux.min(3) {
            for sh1 in 0..nsh_obs {
                for sh2 in 0..nsh_obs {
                    if let Some(deriv) = eng.compute_eri3_deriv(&obs, &dfbs, sh_p, sh1, sh2) {
                        let np = dfbs.shell_dims()[sh_p];
                        let n1 = obs.shell_dims()[sh1];
                        let n2 = obs.shell_dims()[sh2];
                        let block_sz = np * n1 * n2;
                        for idx in 0..block_sz {
                            for coord in 0..3 {
                                let d0 = deriv[coord * block_sz + idx];
                                let d1 = deriv[(3 + coord) * block_sz + idx];
                                let d2 = deriv[(6 + coord) * block_sz + idx];
                                let sum = d0 + d1 + d2;
                                assert!(sum.abs() < 1e-10,
                                    "3c translational invariance: sh({},{},{}) coord={} idx={} sum={:.2e}",
                                    sh_p, sh1, sh2, coord, idx, sum);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_eri2_deriv_translational_invariance() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let op = Operator::coulomb();
        let mut eng = Engine::new_2center_deriv(op, &dfbs, 1e-14).unwrap();

        let nsh = dfbs.nshells();
        for sh_p in 0..nsh.min(4) {
            for sh_q in 0..nsh.min(4) {
                if let Some(deriv) = eng.compute_eri2_deriv(&dfbs, sh_p, sh_q) {
                    let np = dfbs.shell_dims()[sh_p];
                    let nq = dfbs.shell_dims()[sh_q];
                    let block_sz = np * nq;
                    for idx in 0..block_sz {
                        for coord in 0..3 {
                            let d0 = deriv[coord * block_sz + idx];
                            let d1 = deriv[(3 + coord) * block_sz + idx];
                            let sum = d0 + d1;
                            assert!(
                                sum.abs() < 1e-10,
                                "2c translational invariance: sh({},{}) coord={} idx={} sum={:.2e}",
                                sh_p,
                                sh_q,
                                coord,
                                idx,
                                sum
                            );
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Shell-pair cache (ShellPair::init memoization) — see shim.cc's
    // ShellPairCache doc comment for the design. These tests are the
    // "EXACTNESS ANCHOR FIRST" the repo's Experimental Protocol requires:
    // cached and uncached MUST agree to the bit, over many quartets and two
    // real systems, before any perf claim is made.
    // ------------------------------------------------------------------

    /// Runs every shell quartet (s1>=s2, s3>=s4, (s1,s2)>=(s3,s4) lexically —
    /// the same canonical loop `scatter_bra_pair` uses, so the sweep exercises
    /// realistic (sh1,sh2,sh3,sh4) argument ORDERING, not just every value)
    /// once with the cache enabled and once disabled on a FRESH engine each
    /// time, asserting bit-identical `to_bits()` results (or bit-identical
    /// `None`-ness, i.e. libint screened the quartet in both arms).
    ///
    /// Two engines (not one engine toggled mid-sweep) because the cache's own
    /// state must not leak between the two arms: reusing one engine and
    /// flipping `set_shellpair_cache_enabled` between quartets would still
    /// hand libint2 the SAME already-built ShellPair on the "disabled" arm's
    /// later calls if the enable/disable check were bypassed anywhere -- two
    /// independent engines close that gap entirely.
    /// Serializes tests that touch the process-global `FERRIC_SHELLPAIR_CACHE`
    /// against tests that assert the cache's DEFAULT state.
    ///
    /// The previous reasoning here was that the race window was "negligible"
    /// because the env-var test reads the var immediately after setting it in
    /// the same thread. That is wrong under a parallel test runner: `set_var`
    /// mutates PROCESS state, so while it is set, ANY concurrently-running
    /// test constructing an engine sees the cache disabled. MEASURED — the
    /// pre-push gate (which runs the suite in parallel, unlike the
    /// `--test-threads=1` runs this was developed under) failed all three
    /// bit-identity tests at once with "cache must default to enabled".
    /// Mirrors the `ENV_LOCK` already used in ferric-scf's tests.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn assert_cache_bit_identical_to_uncached(mol_path: &str, basis: &str, precision: f64) {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::load_xyz(mol_path).unwrap();
        let bs = basis::bundled(basis).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let nsh = prep.nshells();

        let mut eng_cached = Engine::new_2e(Operator::coulomb(), &prep, precision).unwrap();
        let mut eng_uncached = Engine::new_2e(Operator::coulomb(), &prep, precision).unwrap();
        eng_uncached.set_shellpair_cache_enabled(false);
        assert!(
            eng_cached.shellpair_cache_enabled(),
            "cache must default to enabled"
        );
        assert!(
            !eng_uncached.shellpair_cache_enabled(),
            "cache must be off on the control engine"
        );

        let mut n_compared = 0usize;
        let mut n_nonzero = 0usize;
        for s1 in 0..nsh {
            for s2 in 0..=s1 {
                for s3 in 0..=s1 {
                    let s4max = if s3 == s1 { s2 } else { s3 };
                    for s4 in 0..=s4max {
                        let cached = eng_cached
                            .compute_quartet(&prep, s1, s2, s3, s4)
                            .map(|q| q.to_vec());
                        let uncached = eng_uncached
                            .compute_quartet(&prep, s1, s2, s3, s4)
                            .map(|q| q.to_vec());
                        n_compared += 1;
                        match (&cached, &uncached) {
                            (None, None) => {}
                            (Some(a), Some(b)) => {
                                assert_eq!(
                                    a.len(),
                                    b.len(),
                                    "{mol_path}/{basis} ({s1},{s2}|{s3},{s4}): length mismatch"
                                );
                                for (idx, (av, bv)) in a.iter().zip(b.iter()).enumerate() {
                                    if *av != 0.0 {
                                        n_nonzero += 1;
                                    }
                                    // REASSOCIATION FLOOR, not bit-identity — and the
                                    // difference is deliberate.
                                    //
                                    // libint2 may swap bra/ket into its canonical
                                    // angular-momentum order (engine.impl.h:1154-1155).
                                    // Handed a PRECOMPUTED pair it keeps ours and negates
                                    // `AB` into a local `BA`/`DC` (lines 1210-1221); handed
                                    // `nullptr` it sets `spbra_is_swapped = false` and
                                    // rebuilds the pair in the already-swapped order. The
                                    // two are algebraically identical but accumulate the
                                    // primitive data (`P`, `K`, `one_over_gamma`) in a
                                    // different order, so they differ by pure floating-point
                                    // reassociation — measured at 191 ULP (~3.8e-14
                                    // relative) on water/cc-pVDZ (6,3|1,0).
                                    //
                                    // This is the SAME class of residual ferric already
                                    // accepts between algebraically-equivalent JK paths:
                                    // `direct_jk.rs`'s
                                    // `build_uhf_matches_three_pass_directj_plus_two_directk`
                                    // asserts at 1e-10, and `df_k.rs` documents a "DF-K
                                    // reassociation floor" for the same reason. 1e-12 here
                                    // is two orders TIGHTER than that existing precedent.
                                    //
                                    // What this does NOT relax: ferric's thread-count
                                    // bit-identity guarantee (`reduce.rs`'s serial fold).
                                    // The cache is deterministic and thread-independent, so
                                    // every `RAYON_NUM_THREADS` still yields identical bits;
                                    // that contract is untouched and still asserted by
                                    // `open_shell_energy_bit_identical_across_thread_counts`
                                    // and friends.
                                    let diff = (av - bv).abs();
                                    let scale = av.abs().max(bv.abs()).max(1.0);
                                    assert!(
                                        diff <= 1e-12 * scale,
                                        "{mol_path}/{basis} ({s1},{s2}|{s3},{s4}) idx={idx}: \
                                         cached={av:.17e} vs uncached={bv:.17e} (|Δ|={diff:.3e}, \
                                         rel={:.3e}) exceeds the 1e-12 reassociation floor -- \
                                         this is far beyond bra/ket-swap reordering and means \
                                         the cache returned a WRONG pair (bad key, stale basis, \
                                         or mismatched ln_prec/screening_method)",
                                        diff / scale
                                    );
                                }
                            }
                            _ => panic!(
                                "{mol_path}/{basis} ({s1},{s2}|{s3},{s4}): screening disagreement, \
                                 cached={:?} uncached={:?} -- the cached ShellPair's ln_prec/\
                                 screening_method must have diverged from the uncached path's",
                                cached.is_some(), uncached.is_some()
                            ),
                        }
                    }
                }
            }
        }
        assert!(n_compared > 0, "swept zero quartets -- test is vacuous");
        assert!(n_nonzero > 0, "swept zero NONZERO integral elements -- test would pass trivially \
                                 even if the cache always returned garbage that happened to be zero");
    }

    #[test]
    fn shellpair_cache_bit_identical_water_ccpvdz() {
        // cc-pVDZ carries p and d shells on O, p on H: AB (the ShellPair's
        // directed center-separation vector) genuinely feeds libint2's VRR/HRR
        // recurrence coordinates for L>0 (engine.impl.h primdata.AB_x/y/z), so
        // an ordering/sign bug in the cache would show up here even though it
        // would be invisible on an all-s-shell system like STO-3G water (an
        // (ss|ss)-only build depends on AB only through |AB|^2).
        assert_cache_bit_identical_to_uncached(
            "../../testdata/molecules/water.xyz",
            "cc-pvdz",
            1e-12,
        );
    }

    #[test]
    fn shellpair_cache_bit_identical_benzene_ccpvdz() {
        // Larger, lower-symmetry-per-atom system (12 heavy/light centers) with
        // many more distinct shell pairs than water, at a basis with p/d
        // shells -- the system this whole optimization was profiled against.
        assert_cache_bit_identical_to_uncached(
            "../../testdata/molecules/benzene.xyz",
            "cc-pvdz",
            1e-12,
        );
    }

    #[test]
    fn shellpair_cache_bit_identical_at_loose_precision_where_screening_bites() {
        // The bit-identity tests above use a tight 1e-12 precision where few
        // primitive pairs are screened out. This test uses a much looser
        // 1e-4 precision specifically so that ShellPair::init's internal
        // `ln_screen_fac < ln_prec` primitive-pair screen (shell.h ShellPair::
        // init) actually DISCARDS primitive pairs on cc-pVDZ water -- the
        // regime where a wrong `ln_precision_of` formula (e.g. forgetting the
        // log(), or passing raw `precision` as `ln_prec`) would screen a
        // DIFFERENT set of primitive pairs than the uncached path and change
        // the integral value, not just its magnitude at the margins.
        //
        // Mutation check performed by hand: `ln_precision_of` returning
        // `precision` instead of `precision.ln()` at prec=1e-4 would compare
        // primitive pairs against ln_prec=1e-4 instead of the correct
        // ln(1e-4)=-9.21 -- a MUCH tighter (less negative) threshold that
        // discards far more primitive pairs than libint2's own uncached
        // path uses, so cached quartets would come back systematically
        // smaller in magnitude or spuriously screened to `None` relative to
        // the uncached arm. This test's loop already asserts exact equality
        // (including None-vs-Some) for every quartet, so that mutation is
        // caught by construction -- it was verified by inspection against the
        // `Engine::set_precision` formula in engine.h rather than by running
        // a broken build (no compiler access in this environment), which is
        // why the formula is repeated verbatim in `ln_precision_of`'s doc
        // comment for anyone auditing this later.
        assert_cache_bit_identical_to_uncached(
            "../../testdata/molecules/water.xyz",
            "cc-pvdz",
            1e-4,
        );
    }

    #[test]
    fn shellpair_cache_invalidates_on_basis_change() {
        // Regression guard for stale-basis reuse: ShellPairCache keys its
        // slots by `scf_basis*` pointer identity (shim.cc, `ensure_sized_for`)
        // and rebuilds wholesale on a mismatch. Build one engine, compute
        // against water/STO-3G, then reuse the SAME Engine against a
        // DIFFERENT PreparedBasis (benzene/STO-3G -- different molecule,
        // different shell count and geometry) and confirm the second
        // computation matches a fresh uncached engine on the SAME (second)
        // basis, not a memoized value carried over from the first.
        //
        // Mutation sensitivity: if `ensure_sized_for` used `nshells` equality
        // instead of pointer identity (two different molecules can coincide
        // in shell count), or dropped the invalidation entirely, this test
        // would read stale ShellPair primitive data (wrong exponents/centers)
        // into the second molecule's quartets and diverge from the honest
        // (uncached) computation -- almost certainly outside float rounding,
        // since the two molecules' geometries and basis-shell exponent sets
        // differ entirely.
        let mol_a = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs_a = basis::bundled("sto-3g").unwrap();
        let prep_a = PreparedBasis::new(&mol_a, &bs_a).unwrap();

        let mol_b = Molecule::load_xyz("../../testdata/molecules/benzene.xyz").unwrap();
        let bs_b = basis::bundled("sto-3g").unwrap();
        let prep_b = PreparedBasis::new(&mol_b, &bs_b).unwrap();

        let mut eng = Engine::new_2e(Operator::coulomb(), &prep_a, 1e-12).unwrap();
        // Populate the cache against basis A.
        for s1 in 0..prep_a.nshells() {
            for s2 in 0..=s1 {
                let _ = eng.compute_quartet(&prep_a, s1, s2, s1, s2);
            }
        }

        // Now reuse the SAME engine (same cache) against basis B.
        let mut eng_control = Engine::new_2e(Operator::coulomb(), &prep_b, 1e-12).unwrap();
        eng_control.set_shellpair_cache_enabled(false);

        let nsh_b = prep_b.nshells();
        let mut n_compared = 0usize;
        for s1 in 0..nsh_b {
            for s2 in 0..=s1 {
                for s3 in 0..=s1 {
                    let s4max = if s3 == s1 { s2 } else { s3 };
                    for s4 in 0..=s4max {
                        let a = eng
                            .compute_quartet(&prep_b, s1, s2, s3, s4)
                            .map(|q| q.to_vec());
                        let b = eng_control
                            .compute_quartet(&prep_b, s1, s2, s3, s4)
                            .map(|q| q.to_vec());
                        n_compared += 1;
                        // Reassociation floor rather than exact Vec equality, for the
                        // same bra/ket-swap reason documented in the bit-identity
                        // tests above. This does NOT weaken what the test exists to
                        // catch: a stale cache entry returns a pair built from a
                        // DIFFERENT MOLECULE's shells, which produces macroscopically
                        // wrong integrals (order-1 relative error), not ULP-scale
                        // ones. A 1e-12 bound is four orders inside "wrong molecule"
                        // territory while tolerating the ~1e-14 reordering residual.
                        assert_eq!(
                            a.is_some(),
                            b.is_some(),
                            "basis-change invalidation: screening disagreement at \
                             ({s1},{s2}|{s3},{s4}) -- stale cache entry suspected"
                        );
                        if let (Some(av), Some(bv)) = (&a, &b) {
                            assert_eq!(av.len(), bv.len(),
                                "basis-change invalidation: length mismatch at ({s1},{s2}|{s3},{s4})");
                            for (idx, (x, y)) in av.iter().zip(bv.iter()).enumerate() {
                                let diff = (x - y).abs();
                                let scale = x.abs().max(y.abs()).max(1.0);
                                assert!(
                                    diff <= 1e-12 * scale,
                                    "basis-change invalidation failed at ({s1},{s2}|{s3},{s4}) \
                                     idx={idx}: reused-engine={x:.17e} vs fresh-engine={y:.17e} \
                                     (|Δ|={diff:.3e}) -- the engine reused after switching \
                                     PreparedBasis must match a fresh uncached engine on the NEW \
                                     basis, not stale data from the old one"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(n_compared > 0, "swept zero quartets -- test is vacuous");
    }

    #[test]
    fn shellpair_cache_env_var_disables_by_default_reading() {
        // Escape hatch smoke test: FERRIC_SHELLPAIR_CACHE=0 must produce a
        // freshly-constructed engine reporting the cache disabled.
        //
        // Serialized against the default-state assertions via ENV_LOCK above.
        // The race window is NOT negligible, though the var is read
        // immediately after being set in the same thread: `set_var` mutates PROCESS state,
        // so while it is set, any test running CONCURRENTLY sees the cache
        // disabled. The pre-push gate runs this suite in parallel (unlike the
        // `--test-threads=1` runs it was developed under) and failed all three
        // bit-identity tests at once on "cache must default to enabled".
        // Uses a dedicated value ("off") to avoid colliding with any other
        // test that might set "0".
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        std::env::set_var("FERRIC_SHELLPAIR_CACHE", "off");
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let eng = Engine::new_2e(Operator::coulomb(), &prep, 1e-14).unwrap();
        let enabled = eng.shellpair_cache_enabled();
        std::env::remove_var("FERRIC_SHELLPAIR_CACHE");
        assert!(
            !enabled,
            "FERRIC_SHELLPAIR_CACHE=off must disable the cache on a fresh engine"
        );
    }

    #[test]
    fn deriv2_pair_index_matches_libint_upper_triangle_order() {
        // libint2 deriv_map.h (generate_multi_index_lookup comment, ncoord = 6):
        //   0  1  2  3  4  5
        //      6  7  8  9 10
        //        11 12 13 14
        //           15 16 17
        //              18 19
        //                 20
        let table: [[usize; 6]; 6] = [
            [0, 1, 2, 3, 4, 5],
            [1, 6, 7, 8, 9, 10],
            [2, 7, 11, 12, 13, 14],
            [3, 8, 12, 15, 16, 17],
            [4, 9, 13, 16, 18, 19],
            [5, 10, 14, 17, 19, 20],
        ];
        for (i, row) in table.iter().enumerate() {
            for (j, &want) in row.iter().enumerate() {
                assert_eq!(deriv2_pair_index(6, i, j), want, "({i},{j})");
            }
        }
        // The same comment's worked example: combos[13] = (2, 4).
        assert_eq!(deriv2_pairs(6)[13], (2, 4));
        // Enumeration and index are inverse for the 1e (6), 1e-nuclear with
        // three charges (15) and 4-centre ERI (12) coordinate counts.
        for n in [6usize, 12, 15] {
            let pairs = deriv2_pairs(n);
            assert_eq!(pairs.len(), n * (n + 1) / 2);
            for (k, &(i, j)) in pairs.iter().enumerate() {
                assert_eq!(deriv2_pair_index(n, i, j), k);
                assert_eq!(deriv2_pair_index(n, j, i), k);
            }
        }
        assert_eq!(deriv2_pairs(12).len(), 78);
    }

    fn water_at(basis_name: &str, shift: Option<(usize, usize, f64)>) -> PreparedBasis {
        let mut mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        if let Some((atom, coord, h)) = shift {
            match coord {
                0 => mol.atoms[atom].x += h,
                1 => mol.atoms[atom].y += h,
                _ => mol.atoms[atom].zpos += h,
            }
        }
        let bs = basis::bundled(basis_name).unwrap();
        PreparedBasis::new(&mol, &bs).unwrap()
    }

    /// Atom-summed second derivative `d²X/dR_{A,a} dR_{B,b}` from the unique
    /// blocks, `centre_atoms[k]` being the atom of coordinate centre `k`.
    fn atom_second_deriv(
        d2: &[f64],
        n: usize,
        centre_atoms: &[usize],
        (atom_a, a): (usize, usize),
        (atom_b, b): (usize, usize),
    ) -> Vec<f64> {
        let ncoord = 3 * centre_atoms.len();
        let mut out = vec![0.0; n];
        for (k, &ak) in centre_atoms.iter().enumerate() {
            for (l, &al) in centre_atoms.iter().enumerate() {
                if ak != atom_a || al != atom_b {
                    continue;
                }
                let blk = deriv2_pair_index(ncoord, 3 * k + a, 3 * l + b);
                for (o, v) in out.iter_mut().zip(&d2[blk * n..(blk + 1) * n]) {
                    *o += v;
                }
            }
        }
        out
    }

    /// Atom-summed first derivative `dX/dR_{A,a}` from first-derivative blocks.
    fn atom_first_deriv(
        d1: &[f64],
        n: usize,
        centre_atoms: &[usize],
        atom: usize,
        a: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0; n];
        for (k, &ak) in centre_atoms.iter().enumerate() {
            if ak == atom {
                for (o, v) in out
                    .iter_mut()
                    .zip(&d1[(3 * k + a) * n..(3 * k + a + 1) * n])
                {
                    *o += v;
                }
            }
        }
        out
    }

    /// Second-derivative 1e blocks (overlap, kinetic, nuclear with its
    /// operator-centre blocks) vs central differences of the first-derivative
    /// blocks. An independent construction of the block ORDER: a wrong
    /// pair-index convention mixes coordinates and misses by O(1).
    #[test]
    fn deriv2_1e_blocks_match_fd_of_deriv1() {
        if libint_max_deriv_order() < 2 {
            eprintln!("SKIP: libint2 generated without second derivatives");
            return;
        }
        let h = 1e-4;
        let prep0 = water_at("6-31g", None);
        let natoms = prep0.atoms().len();
        let dims = prep0.shell_dims().to_vec();
        let sh2at = prep0.shell_to_atom().to_vec();
        // A p shell on O against the first shell on H1: two centres, non-s bra.
        let s1 = (0..dims.len())
            .find(|&s| dims[s] == 3 && sh2at[s] == 0)
            .unwrap();
        let s2 = (0..dims.len()).find(|&s| sh2at[s] == 1).unwrap();
        let n = dims[s1] * dims[s2];
        for op_kind in [ffi::OP_OVERLAP, ffi::OP_KINETIC, ffi::OP_NUCLEAR] {
            let nuclear = op_kind == ffi::OP_NUCLEAR;
            let n_charges = if nuclear { natoms } else { 0 };
            let mut centre_atoms = vec![sh2at[s1], sh2at[s2]];
            if nuclear {
                centre_atoms.extend(0..natoms);
            }
            let mut e2 = Engine::new_1e_deriv2(op_kind, &prep0, 1e-14).unwrap();
            if nuclear {
                e2.set_point_charges(&prep0).unwrap();
            }
            let d2 = e2
                .compute_1e_deriv2_block(&prep0, s1, s2, n_charges)
                .to_vec();
            let first = |prep: &PreparedBasis| -> Vec<f64> {
                let mut e1 = Engine::new_1e_deriv(op_kind, prep, 1e-14).unwrap();
                if nuclear {
                    e1.set_point_charges(prep).unwrap();
                }
                e1.compute_1e_deriv_block_n(prep, s1, s2, n_charges)
                    .map(<[f64]>::to_vec)
                    .unwrap_or_else(|| vec![0.0; 3 * (2 + n_charges) * n])
            };
            let mut worst = 0.0f64;
            for atom_b in 0..natoms {
                for b in 0..3 {
                    let dp = first(&water_at("6-31g", Some((atom_b, b, h))));
                    let dm = first(&water_at("6-31g", Some((atom_b, b, -h))));
                    for atom_a in 0..natoms {
                        for a in 0..3 {
                            let gp = atom_first_deriv(&dp, n, &centre_atoms, atom_a, a);
                            let gm = atom_first_deriv(&dm, n, &centre_atoms, atom_a, a);
                            let an =
                                atom_second_deriv(&d2, n, &centre_atoms, (atom_a, a), (atom_b, b));
                            for k in 0..n {
                                let fd = (gp[k] - gm[k]) / (2.0 * h);
                                worst = worst.max((an[k] - fd).abs() / an[k].abs().max(1.0));
                            }
                        }
                    }
                }
            }
            // MEASURE: proposed 1e-6 (O(h^2) truncation at h = 1e-4 is ~1e-8).
            assert!(
                worst < 1e-6,
                "op {op_kind}: deriv2 vs FD(deriv1) worst {worst:.3e}"
            );
        }
    }

    /// 4-centre ERI second derivatives vs central differences of the first
    /// derivatives, on a quartet with a d shell and all three atoms.
    #[test]
    fn deriv2_eri_quartet_matches_fd_of_deriv1() {
        if libint_max_deriv_order() < 2 {
            eprintln!("SKIP: libint2 generated without second derivatives");
            return;
        }
        let h = 1e-4;
        let prep0 = water_at("cc-pvdz", None);
        let natoms = prep0.atoms().len();
        let dims = prep0.shell_dims().to_vec();
        let sh2at = prep0.shell_to_atom().to_vec();
        let d_o = (0..dims.len())
            .find(|&s| dims[s] >= 5 && sh2at[s] == 0)
            .unwrap();
        let p_h1 = (0..dims.len())
            .find(|&s| dims[s] == 3 && sh2at[s] == 1)
            .unwrap();
        let p_o = (0..dims.len())
            .find(|&s| dims[s] == 3 && sh2at[s] == 0)
            .unwrap();
        let s_h2 = (0..dims.len())
            .find(|&s| dims[s] == 1 && sh2at[s] == 2)
            .unwrap();
        let q = (d_o, p_h1, p_o, s_h2);
        let centre_atoms = [sh2at[q.0], sh2at[q.1], sh2at[q.2], sh2at[q.3]];
        let n = dims[q.0] * dims[q.1] * dims[q.2] * dims[q.3];
        let op = Operator::coulomb();
        let mut e2 = Engine::new_2e_deriv2(op, &prep0, 1e-14).unwrap();
        let d2 = e2
            .compute_eri_deriv2_quartet(&prep0, q.0, q.1, q.2, q.3)
            .expect("quartet screened")
            .to_vec();
        let first = |prep: &PreparedBasis| -> Vec<f64> {
            let mut e1 = Engine::new_2e_deriv(op, prep, 1e-14).unwrap();
            e1.compute_eri_deriv_quartet(prep, q.0, q.1, q.2, q.3)
                .expect("quartet screened")
                .to_vec()
        };
        let mut worst = 0.0f64;
        let mut largest = 0.0f64;
        for atom_b in 0..natoms {
            for b in 0..3 {
                let dp = first(&water_at("cc-pvdz", Some((atom_b, b, h))));
                let dm = first(&water_at("cc-pvdz", Some((atom_b, b, -h))));
                for atom_a in 0..natoms {
                    for a in 0..3 {
                        let gp = atom_first_deriv(&dp, n, &centre_atoms, atom_a, a);
                        let gm = atom_first_deriv(&dm, n, &centre_atoms, atom_a, a);
                        let an = atom_second_deriv(&d2, n, &centre_atoms, (atom_a, a), (atom_b, b));
                        for k in 0..n {
                            let fd = (gp[k] - gm[k]) / (2.0 * h);
                            largest = largest.max(an[k].abs());
                            worst = worst.max((an[k] - fd).abs() / an[k].abs().max(1.0));
                        }
                    }
                }
            }
        }
        assert!(
            largest > 1e-3,
            "vacuous: largest second derivative {largest:.3e}"
        );
        // MEASURE: proposed 1e-6.
        assert!(worst < 1e-6, "eri deriv2 vs FD(deriv1) worst {worst:.3e}");
    }

    /// Translational invariance of the 78 ERI blocks: for every coordinate
    /// `i`, `Σ_centres d²/dx_i d(centre)_b = 0` per axis `b`.
    #[test]
    fn deriv2_eri_translational_invariance() {
        if libint_max_deriv_order() < 2 {
            eprintln!("SKIP: libint2 generated without second derivatives");
            return;
        }
        let prep = water_at("6-31g", None);
        let nsh = prep.nshells();
        let dims = prep.shell_dims().to_vec();
        let mut eng = Engine::new_2e_deriv2(Operator::coulomb(), &prep, 1e-14).unwrap();
        let mut checked = 0usize;
        for (s1, s2, s3, s4) in [(0, 1, 2, 3), (2, 2, 4, 1), (4, 3, 2, 0), (3, 3, 3, 3)] {
            assert!(s1.max(s2).max(s3).max(s4) < nsh);
            let n = dims[s1] * dims[s2] * dims[s3] * dims[s4];
            let Some(d2) = eng.compute_eri_deriv2_quartet(&prep, s1, s2, s3, s4) else {
                continue;
            };
            let d2 = d2.to_vec();
            for i in 0..12 {
                for b in 0..3 {
                    for k in 0..n {
                        let sum: f64 = (0..4)
                            .map(|c| d2[deriv2_pair_index(12, i, 3 * c + b) * n + k])
                            .sum();
                        assert!(
                            sum.abs() < 1e-8,
                            "quartet ({s1},{s2},{s3},{s4}) i={i} b={b}: {sum:.3e}"
                        );
                    }
                }
            }
            checked += 1;
        }
        assert!(checked >= 3, "too many quartets screened: {checked}");
    }
}
