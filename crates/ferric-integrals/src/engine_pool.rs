//! Per-thread integral-engine pool (2e via [`EnginePool::new`]; any engine
//! kind via [`EnginePool::from_fn`]).
//!
//! Lives in `ferric-integrals` (next to [`crate::engine::Engine`]) rather than `ferric-scf` so
//! that lower-level integral code — Schwarz bounds, 3-index drivers — can use it
//! too. `ferric_scf::engine_pool` re-exports it, so existing callers are
//! unaffected. It was originally written for the direct (exact-ERI) Fock
//! builders; `schwarz.rs` could not reuse it while it lived in the higher crate,
//! and hand-rolled a per-chunk `map_init` that hit exactly the pathology
//! described below (123 ms at RAYON=1 vs 3211 ms at RAYON=12).
//!
//! ## Why this exists
//!
//! libint2 engine construction is **expensive** (it allocates scratch sized by
//! the basis's max angular momentum and max primitive count, and builds
//! recurrence tables) and is **serialized behind a global mutex** in the shim
//! (libint2 `Engine` ctors are not thread-safe). The direct builders parallelize
//! with `into_par_iter().fold(|| Engine::new_2e(...), ...)`. Rayon calls a
//! `fold` init closure **once per work-chunk, not once per thread** — for a small
//! molecule the shell-pair list splits into dozens of chunks, so the engine was
//! constructed dozens of times per Fock build, every one of them queueing on the
//! global ctor mutex. With N threads all stuck on that mutex, wall time
//! *exploded* (PH3/aug-cc-pVDZ: 9.6 s at RAYON=1 vs >120 s at RAYON=8 — the
//! threads spent all their time contending, not computing). The effect is worst
//! for high-angular-momentum heavy-element bases (Si, P, S, Cl) where each
//! construction is slowest.
//!
//! ## The fix
//!
//! Build **exactly one engine per rayon worker thread** up front (so the mutex is
//! hit at most `num_threads` times total), store them in a pool indexed by
//! `rayon::current_thread_index()`, and have each parallel task borrow its
//! thread's engine via a `Mutex`. Construction count drops from O(chunks) to
//! O(threads), killing the contention while keeping full parallelism.

use crate::basis_bridge::PreparedBasis;
use crate::engine::Engine;
use crate::operator::Operator;
use ferric_core::FerricError;
use std::sync::Mutex;

/// libint2 engine precision for the four-centre integrals that build energies
/// and Fock matrices: J, K, LinK, CFMM and Newton/stability response of the
/// SCF, the exact tensor of CASSCF, NEVPT2, MP2, MP3, LinLCCD and RPAx
/// ([`crate::dense_eri`]), the four-centre first and second derivatives of the
/// gradients and Hessians, and the response equations of the MP2 gradients and
/// polarizabilities. `tests/four_centre_precision_is_shared.rs` refuses a
/// second value in any crate.
///
/// libint2 drops primitive products whose estimated contribution falls below
/// this value, and the dropped mass accumulates over contracted core shells.
/// Measured on one full J/K build at a fixed converged density (cc-pVDZ),
/// against precision 0 (no primitive screening):
///
/// | precision | worst E_J error | worst Σ D·K error | build cost vs 1e-14 |
/// |---|---:|---:|---|
/// | 1e-14 | 7.0e-10 (CCl4) | 1.5e-9 (CCl4) | 1 |
/// | 1e-16 | 4.6e-13 | 1.4e-10 (CCl4) | 0.99–1.16 |
/// | 1e-18 | 2.3e-13 | 1.7e-13 | 1.12–1.29 |
/// | 1e-20 | 0 | 0 | 1.09–1.40 |
/// | 0 | – | – | 1.8–5.7 |
///
/// (benzene, CS2, CCl4; the high end of each cost range is CCl4.) On free atoms
/// in aug-cc-pVDZ, 1e-14 put E_J off by up to 6.0e-9 Ha (Al; Na 5.3e-9) against
/// PySCF's unscreened integrals, and 1e-18 still left Na at 3e-11; 1e-20 matches
/// to ≤1e-13. 1e-20 is the loosest value that reaches double precision on every
/// system measured.
pub const ERI_PRECISION: f64 = 1e-20;

/// The precision the four-centre engines actually use: [`ERI_PRECISION`] unless
/// overridden.
///
/// Precedence, as for every [`ferric_core::config::ConfigVar`]: an explicit
/// value set with [`set_eri_precision`] (the CLI's `[scf] eri_precision`) beats
/// the `FERRIC_ERI_PRECISION` environment variable, which beats the default.
/// Allowed values are `0 ≤ p ≤ 1e-8`; 0 turns primitive screening off (exact,
/// 1.8–5.7x slower per J/K build). A malformed or out-of-range environment
/// value warns and falls back to the default, because this is read where no
/// `Result` can propagate; an explicit value is validated when it is set.
pub fn eri_precision() -> f64 {
    let bits = ERI_PRECISION_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    let explicit = (bits != UNSET).then(|| f64::from_bits(bits));
    ERI_PRECISION_VAR
        .resolve(explicit, ferric_core::config::env_lookup)
        .map(|r| r.value)
        .unwrap_or_else(|e| {
            eprintln!("[config] FERRIC_ERI_PRECISION: {e}; using default {ERI_PRECISION:e}");
            ERI_PRECISION
        })
}

/// Set (or with `None`, clear) the process-wide explicit precision that
/// [`eri_precision`] returns ahead of the environment. Errors on a value
/// outside `0 ≤ p ≤ 1e-8`.
pub fn set_eri_precision(value: Option<f64>) -> Result<(), String> {
    let bits = match value {
        Some(v) => {
            (ERI_PRECISION_VAR.validate)(&v).map_err(|e| format!("eri_precision {v:e}: {e}"))?;
            v.to_bits()
        }
        None => UNSET,
    };
    ERI_PRECISION_OVERRIDE.store(bits, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// Sentinel for "no explicit precision" (a NaN payload no caller can set,
/// because validation rejects NaN).
const UNSET: u64 = u64::MAX;
static ERI_PRECISION_OVERRIDE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(UNSET);

/// The descriptor behind [`eri_precision`].
pub static ERI_PRECISION_VAR: ferric_core::config::ConfigVar<f64> =
    ferric_core::config::ConfigVar {
        env_name: "FERRIC_ERI_PRECISION",
        default: ERI_PRECISION,
        parse: |s| s.parse::<f64>().map_err(|e| e.to_string()),
        validate: |v| {
            (v.is_finite() && (0.0..=1e-8).contains(v))
                .then_some(())
                .ok_or_else(|| "must be finite with 0 <= p <= 1e-8".to_string())
        },
    };

/// libint2 engine precision for the density-fitting integrals: 3-centre
/// `(P|μν)`, 2-centre `(P|Q)` and their nuclear derivatives (RI-J/RI-K SCF,
/// RI-MP2 and its gradient, local MP2, Laplace-local SOS-MP2, PDEP-RPA
/// screening, the DF SCF gradient and DF Hessians).
///
/// Unlike the 4-centre [`ERI_PRECISION`], 1e-14 already reaches double
/// precision in every energy and gradient it feeds. Measured 2026-12-06
/// against precision 0 (no primitive screening), the same libint2 build,
/// ten cases: Na2, AlH3 and CCl4 with def2-SVP and def2-TZVP /
/// def2-universal-jkfit and cc-pVDZ / cc-pVDZ-RI, plus Na2
/// aug-cc-pVDZ / aug-cc-pVDZ-RIFIT:
///
/// | precision | max abs (P\|μν) error | (P\|Q) error | worst ΔE_J, ΔE_K (fixed D) | worst ΔE_MP2 | worst Δ DF gradient |
/// |---|---:|---:|---:|---:|---:|
/// | 1e-14 | 7.0e-12 (Na2 TZVP) | 0 | 1.1e-12, 1.7e-13 Ha | 4.5e-14 Ha | 3.4e-12 Ha/Bohr |
/// | 1e-16 | 5.5e-14 | 0 | 9.1e-13, 1.3e-13 Ha | 1.1e-12 Ha | 1.0e-12 Ha/Bohr |
/// | 1e-20 | 6.1e-18 | 0 | 0, 7e-15 Ha | 4.3e-14 Ha | 1.6e-12 Ha/Bohr |
///
/// The 1e-14 energy and gradient deltas sit at the roundoff floor of the
/// same quantities at 1e-16 and 1e-20 (|E_J| reaches 1268 Ha on CCl4, an
/// ulp of 2.3e-13), so tightening would buy nothing measurable here; the
/// raw-element error does fall monotonically with the precision (1e-14 ->
/// ~1e-12, 1e-20 -> ~1e-18), which is libint2's primitive screen and nothing
/// else. The 3-centre fill cost did not change with precision at these sizes.
/// Data and harness: `scripts/queue/out/perf-2026-12-05/fix-intcorr/` in the
/// main checkout (measure.tsv, df_precision_measure.rs).
pub const DF_ERI_PRECISION: f64 = 1e-14;

/// A pool of 2e engines, one slot per rayon worker thread (plus one spare for
/// the calling thread / non-rayon contexts at index `len-1`).
pub struct EnginePool {
    engines: Vec<Mutex<Engine>>,
    /// `(operator, precision)` of a pool of plain 2e engines
    /// ([`EnginePool::new`]); `None` for [`EnginePool::from_fn`].
    eri_key: Option<(Operator, f64)>,
}

impl std::fmt::Debug for EnginePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnginePool")
            .field("n_engines", &self.engines.len())
            .finish_non_exhaustive()
    }
}

impl EnginePool {
    /// Construct `num_threads + 1` engines (serialized, but bounded). The `+1`
    /// covers `current_thread_index() == None` (work run on a non-pool thread).
    pub fn new(op: Operator, prep: &PreparedBasis, precision: f64) -> Result<Self, FerricError> {
        let n = rayon::current_num_threads().max(1) + 1;
        let mut engines = Vec::with_capacity(n);
        for _ in 0..n {
            engines.push(Mutex::new(Engine::new_2e(op, prep, precision)?));
        }
        Ok(EnginePool {
            engines,
            eri_key: Some((op, precision)),
        })
    }

    /// A pool of engines of ANY kind (3-centre, 2-centre, 1e, ...): `make` is
    /// called `num_threads + 1` times, serially, on the calling thread (the
    /// same count and slot layout as [`EnginePool::new`]). Call it inside the
    /// rayon pool the parallel loop will run in, so the slot count matches
    /// that pool's `current_thread_index()` range.
    pub fn from_fn(
        mut make: impl FnMut() -> Result<Engine, FerricError>,
    ) -> Result<Self, FerricError> {
        let n = rayon::current_num_threads().max(1) + 1;
        let mut engines = Vec::with_capacity(n);
        for _ in 0..n {
            engines.push(Mutex::new(make()?));
        }
        Ok(EnginePool {
            engines,
            eri_key: None,
        })
    }

    /// The operator and primitive precision of a pool of plain 2e engines
    /// built by [`EnginePool::new`]; `None` for a pool built by
    /// [`EnginePool::from_fn`] (any engine kind). Lets a caller that is
    /// handed a pool build a matching one on another basis (the contraction
    /// rotation of the direct J/K builds).
    pub fn eri_key(&self) -> Option<(Operator, f64)> {
        self.eri_key
    }

    /// Number of engines in the pool (`num_threads + 1` at construction).
    pub fn len(&self) -> usize {
        self.engines.len()
    }

    /// Always false (a pool holds at least the spare slot).
    pub fn is_empty(&self) -> bool {
        self.engines.is_empty()
    }

    /// Run `f` with this thread's engine. Indexed by `current_thread_index()`;
    /// falls back to the spare slot for non-rayon threads. The per-slot `Mutex`
    /// is uncontended in practice (one thread maps to one slot), so the lock is
    /// effectively free — it exists only to satisfy `&mut Engine` borrowing.
    #[inline]
    pub fn with<R>(&self, f: impl FnOnce(&mut Engine) -> R) -> R {
        let idx = rayon::current_thread_index().unwrap_or(self.engines.len() - 1);
        // Guard against an index beyond the pool (shouldn't happen, but be safe).
        let slot = idx.min(self.engines.len() - 1);
        let mut eng = self.engines[slot].lock().unwrap();
        f(&mut eng)
    }
}

/// Run `f(engine, i)` for every `i` in `0..n`, stopping at the first error:
/// on one engine from `make`, serially, when `parallel` is false; else in
/// parallel with one pooled engine per rayon worker ([`EnginePool::from_fn`],
/// never rayon's per-split `*_init`). Callers pick `parallel` from a fixed
/// `PAR_*_THRESHOLD` work cutoff, so small jobs skip the pool and rayon.
pub fn for_each_with_engine<E>(
    parallel: bool,
    n: usize,
    mut make: impl FnMut() -> Result<Engine, FerricError>,
    f: impl Fn(&mut Engine, usize) -> Result<(), E> + Sync,
) -> Result<(), E>
where
    E: From<FerricError> + Send,
{
    use rayon::prelude::*;
    if !parallel {
        let mut eng = make()?;
        return (0..n).try_for_each(|i| f(&mut eng, i));
    }
    let pool = EnginePool::from_fn(make)?;
    (0..n)
        .into_par_iter()
        .try_for_each(|i| pool.with(|eng| f(eng, i)))
}

#[cfg(test)]
mod eri_precision_tests {
    use super::{ERI_PRECISION, ERI_PRECISION_VAR};

    #[test]
    fn explicit_beats_env_beats_default() {
        let env = |v: Option<&'static str>| {
            move |k: &str| {
                (k == "FERRIC_ERI_PRECISION")
                    .then_some(v)
                    .flatten()
                    .map(str::to_string)
            }
        };
        assert_eq!(
            ERI_PRECISION_VAR.resolve(None, env(None)).unwrap().value,
            ERI_PRECISION
        );
        assert_eq!(
            ERI_PRECISION_VAR
                .resolve(None, env(Some("1e-16")))
                .unwrap()
                .value,
            1e-16
        );
        assert_eq!(
            ERI_PRECISION_VAR
                .resolve(Some(0.0), env(Some("1e-16")))
                .unwrap()
                .value,
            0.0
        );
    }

    #[test]
    fn out_of_range_and_malformed_are_errors() {
        let env = |v: &'static str| move |_: &str| Some(v.to_string());
        for bad in ["1e-6", "-1e-20", "nan", "inf", "abc"] {
            assert!(
                ERI_PRECISION_VAR.resolve(None, env(bad)).is_err(),
                "{bad} accepted"
            );
        }
        assert!(ERI_PRECISION_VAR.resolve(Some(1e-7), env("1e-16")).is_err());
    }
}
