//! In-core four-centre J and K: the AO electron-repulsion integrals of one
//! geometry held in memory, and J/K of any number of densities by GEMM.
//!
//! # Why
//!
//! A direct J/K build recomputes every significant shell quartet on every
//! call. Below about 200 basis functions the whole integral set fits in a few
//! GB, and contracting it with a density is memory-bandwidth work: on benzene /
//! cc-pVDZ (114 functions, 0.34 GB store, 12 rayon threads) one direct J/K
//! build takes 2.3 s, building the store 2.2 s, and J + K from the store
//! 0.13 s (J 0.02 s, K 0.11 s). The exact four-centre route carries the RHF
//! reference of every correlated method, its CPHF, the RI-MP2 Z-vector and the
//! OO-MP2 loop, which call J/K tens to hundreds of times on one geometry.
//!
//! # Layout
//!
//! The lower triangle of the `npair × npair` pair matrix, `npair =
//! n(n+1)/2`, packed by rows: row `r` holds `(r|s)` for `s = 0..=r`, with
//! `pq = p(p+1)/2 + q` for `p ≥ q`. It keeps all eight permutational
//! symmetries (`n^4/8` doubles, as PySCF's in-core `_eri`), and every read
//! below is a contiguous run of one row:
//!
//! * **J** `J_pq = Σ_rs (pq|rs) w_rs` with the pair-packed density
//!   `w_rs = D_rs + D_sr` (`r > s`) and `w_rr = D_rr`. The off-diagonal pair
//!   weight folds the `(rs)`/`(sr)` halves of the sum into one column; `J[D]`
//!   reads only the symmetric part of `D`, as the direct builder does. The
//!   task owning pair rows `lo..hi` sums their stored rows (`s ≤ r`) and the
//!   column segments `lo..hi` of every later row (`s > r`), so each element
//!   of `J` comes from one task in a fixed order.
//! * **K** `K_mb = Σ_{l a} (m l|a b) D_la` splits by which triangle holds the
//!   integral. Task `t` gathers, for each `l`, the stored prefix of row
//!   `pair(t, l)` unpacked to `X_l[a, b]` (zero where `pair(a, b) >
//!   pair(t, l)`), in fixed blocks of [`k_l_block`]`(n)` values of `l`, and one GEMM of
//!   the slab's transpose with `[vec D | vec Dᵀ]` gives row `t` of `K`
//!   (the terms with `pair(a, b) ≤ pair(m, l)`) and column `t` (the terms
//!   with `pair(a, b) > pair(m, l)`, read from row `pair(a, b)`), less the
//!   `pair(a, b) = pair(m, l)` terms the row part already has. A worker
//!   holds at most [`K_SLAB_DOUBLES`] (or `n²`) doubles. Any `D` is accepted, symmetric or not:
//!   `K[D]_mb = Σ (m l|a b) D_la` exactly as the direct builder's 8-fold
//!   scatter forms it. From [`PACKED_K_MIN_N`] functions up the same
//!   row and column parts are summed straight from the packed row (an
//!   `axpy` per row segment and a fixed-order dot for its mirror image),
//!   with no slab: about four times faster at 200-280 functions.
//!
//! On octane / cc-pVDZ (202 functions, 12 threads, single runs) the store
//! is 1.68 GB, half the full pair matrix; the SCF's ten J/K calls (store
//! build included) took 11.5 s against 14.6 s on the pair matrix, and the
//! RI-MP2 Z-vector's CPHF 11.8 s against 14.5 s.
//!
//! Each J row block and each K row is computed by one task over a fixed
//! partition (row blocks of [`J_ROW_BLOCK`], one task per `m`, `l` blocks of
//! [`k_l_block`]`(n)`), so the result does not depend on the thread count.
//!
//! # Lifetime and staleness
//!
//! The store belongs to ONE geometry. It lives in the
//! [`SchwarzBounds`] of that geometry
//! (`bounds.incore`), which every driver already rebuilds per geometry
//! (optimizer step, finite-difference displacement), so the store is dropped
//! with the bounds it was built for. As a second line, every use checks the
//! store against the [`PreparedBasis`] it is about to serve (atom positions
//! and charges, shell layout and exponents, operator) and refuses a mismatch
//! with an error rather than returning another geometry's J/K.
//!
//! # Who builds it and who uses it
//!
//! `solve_rhf` / `solve_uhf` / `solve_rohf` clear the slot on entry
//! ([`begin_scf`]), so the guess Fock build is always direct and an SCF's
//! bits do not depend on what ran before it on the same bounds; a repeat SCF
//! on one geometry (a CDFT outer loop, a cold retry) rebuilds the store, at
//! about the cost of one direct J/K build. [`attach_for_scf`] is called by
//! the same drivers once their J/K route is known. It builds the store when `[scf] eri`
//! ([`EriMode`]) asks for it and the route is exact four-centre J and K with
//! the plain Coulomb operator (no RI, COSX, LinK or range separation), and
//! clears the slot otherwise. The direct builders (`DirectJK::build`,
//! `DirectJK::build_uhf`, `rhf::build_jk*`, the block and spin response
//! builders) serve from the store whenever the bounds carry one, so the SCF,
//! the CPHF of the Hessian, the RI-MP2 Z-vector and the OO-MP2 loop that
//! follow it on the same bounds all use it.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use ferric_core::memory::plan::{Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::memory::pool::{EvictableReservation, Reservation};
use ferric_core::parallel::ParallelContext;
use ferric_core::worker_width::{ordered_waves, WorkerWidth};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::shell_pairs::{packed_index, packed_len};
use ndarray::{s, Array2, ArrayView2};
use rayon::prelude::*;

use crate::rhf::RhfConfig;
use crate::screening::SchwarzBounds;

/// The accepted `[scf] eri` spellings, in the order error messages list them.
pub const ERI_MODES: &[&str] = &["auto", "direct", "incore"];

/// `auto` takes the store when it fits in `budget / AUTO_BUDGET_DIVISOR`, the
/// budget being the numeric one
/// ([`ferric_core::memory::resolve_numeric_budget`]: the user's, else a fixed
/// figure), because the store and the direct builders give energies about
/// 1e-10 Ha apart. The store is held for the SCF and kept for the response
/// builds that follow on the same bounds until a later stage needs its memory.
/// The SCF's own planes share the budget with it, so it may claim a quarter.
pub const AUTO_BUDGET_DIVISOR: usize = 4;

/// `auto` takes the store only when at least this fraction of the integrals
/// passes the Schwarz screen (`schwarz_quartet_fraction`): the store holds
/// and contracts every integral, while a direct build computes only the
/// screened ones (and, incrementally, fewer each iteration). Measured
/// (PBE0, exact J/K, 4 threads, whole SCF incl. the store build, 2026-12-20),
/// direct / in-core wall: (H2O)8 def2-SVP (192 functions, fraction 0.16)
/// 0.53; (H2O)4 def2-SVP (96, 0.48) 1.12; octane def2-SVP (202, 0.59) 1.28;
/// octane cc-pVDZ (202, 0.77) 1.45; benzene def2-SVP / cc-pVDZ (114, 0.97 /
/// 0.99) 1.76 / 2.14. The ratio runs at about 2-3 times the fraction, so
/// the break-even is near 0.35-0.45; below 0.35 direct is taken.
pub const AUTO_MIN_SCHWARZ_FRACTION: f64 = 0.35;

/// Rows of the pair-packed store per J task.
pub const J_ROW_BLOCK: usize = 256;

/// The size of one worker's K slab block, in doubles (32 KiB, an L1 data
/// cache): a block holds [`k_l_block`]`(n)` values of `l`, `n²` doubles each.
pub const K_SLAB_DOUBLES: usize = 4096;

/// From this many functions up, K is digested straight from the packed rows
/// ([`IncoreEri::exchange`]'s packed kernel) instead of through unpacked
/// slabs and a GEMM. Measured on the store's `exchange` alone, 6 threads,
/// 3 reps each, min (2026-12-05): octane / cc-pVDZ (202 functions) 0.52 s
/// slab vs 0.133 s packed, C11 / cc-pVDZ (274) 1.85 s vs 0.433 s; the two
/// agree to 4e-15 / 7e-15 of max|K|. Below it the slab route stays, so
/// small-basis results (the recorded STO-3G optimizer trajectories among
/// them) keep their bits; it is a function of `n` only, never of the
/// machine or the thread count.
pub const PACKED_K_MIN_N: usize = 64;

/// Values of `l` per K slab block for `n` basis functions: as many as fit
/// [`K_SLAB_DOUBLES`], at least 1 (so 1 from `n = 64` up, and the whole of
/// `l` in one block up to `n = 16`).
///
/// The block was a fixed 16, which gave each worker 5.2 MB at n = 202: six
/// workers needed 31 MB against a 15 MB L3. Measured 2026-11-28 (6-core /
/// 15 MB L3 box; in-core K of one symmetric density, min of 3, s;
/// `scripts/queue/out/rayonfix/` harness), by block width:
///
/// | n (alkane / cc-pVDZ) | T | 16 | 8 | 4 | 2 | 1 |
/// |---|---|---|---|---|---|---|
/// | 106 (C4) | 1 | 0.212 | 0.209 | 0.215 | 0.193 | 0.164 |
/// | 106 (C4) | 6 | 0.045 | 0.047 | 0.049 | 0.040 | 0.034 |
/// | 202 (C8) | 1 | 3.00 | 2.92 | 2.90 | 2.94 | 2.85 |
/// | 202 (C8) | 6 | 0.920 | 0.666 | 0.528 | 0.529 | 0.509 |
/// | 274 (C11) | 1 | 11.26 | 10.74 | 10.59 | 10.42 | 9.97 |
/// | 274 (C11) | 6 | 3.37 | 3.29 | 2.36 | 1.90 | 1.85 |
///
/// 1 is fastest at every size measured. Below that, a block that fits L1
/// costs nothing, and up to n = 16 it is the old single block, so small-basis
/// results (the recorded STO-3G optimizer trajectories among them) keep
/// their bits. The block fixes the order in which a K element's terms are
/// summed, so it depends on `n` only: never on the thread count or on a
/// cache size read at run time, which would make results machine-dependent.
pub fn k_l_block(n: usize) -> usize {
    (K_SLAB_DOUBLES / n.saturating_mul(n).max(1)).clamp(1, n.max(1))
}

/// How the exact four-centre route builds J and K (`[scf] eri`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EriMode {
    /// The in-core store when it fits [`AUTO_BUDGET_DIVISOR`] of the numeric budget
    /// and the route is exact four-centre J and K; direct otherwise.
    #[default]
    Auto,
    /// Always the integral-direct builders.
    Direct,
    /// Always the in-core store; an error when it does not fit the budget or
    /// the route is not exact four-centre J and K.
    Incore,
}

impl EriMode {
    /// Strict parse: exactly `"auto"`, `"direct"` or `"incore"`.
    pub fn parse_config_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "direct" => Ok(Self::Direct),
            "incore" => Ok(Self::Incore),
            other => Err(format!(
                "unknown value \"{other}\"; expected one of {ERI_MODES:?}"
            )),
        }
    }

    /// The canonical spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Incore => "incore",
        }
    }
}

/// Elements of the store for `n` basis functions (`npair (npair + 1) / 2`,
/// the lower triangle of the pair matrix), `None` on overflow.
pub fn store_elems(n: usize) -> Option<usize> {
    let npair = n.checked_mul(n + 1)? / 2;
    npair.checked_mul(npair + 1).map(|x| x / 2)
}

/// Offset of row `r` of the packed lower triangle of the pair matrix: row
/// `r` holds `(r|s)` for `s = 0..=r` at `row_start(r) + s`.
#[inline(always)]
fn row_start(r: usize) -> usize {
    packed_index(r, 0)
}

/// The identity of the geometry and basis a store (or a contraction
/// rotation, `direct_jk::gc_rotation`) serves: atom positions and charges,
/// the shell layout, every shell's angular momentum, spherical or Cartesian
/// form, exponents and contraction coefficients, and the operator. Two
/// bases that differ only in coefficients get different keys.
pub(crate) fn geometry_key(prep: &PreparedBasis, op: Operator) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    prep.nbasis().hash(&mut h);
    for a in prep.atoms() {
        for v in [a.atomic_number, a.x, a.y, a.z] {
            v.to_bits().hash(&mut h);
        }
    }
    prep.shell_dims().hash(&mut h);
    prep.shell_to_atom().hash(&mut h);
    for sh in prep.located_shells() {
        sh.l.hash(&mut h);
        sh.pure.hash(&mut h);
        sh.exponents.len().hash(&mut h);
        for e in sh.exponents {
            e.to_bits().hash(&mut h);
        }
        sh.coefficients.len().hash(&mut h);
        for c in sh.coefficients {
            c.to_bits().hash(&mut h);
        }
    }
    format!("{op:?}").hash(&mut h);
    h.finish()
}

/// The store's bytes in the memory pool.
#[allow(dead_code)] // held for their `Drop`
enum StoreCharge {
    /// The store stays until an SCF or a stage releases it.
    Held(Reservation),
    /// The pool takes the bytes back when a reservation needs them
    /// ([`lend_store`]).
    Lent(EvictableReservation),
}

/// The AO ERIs of one geometry, pair-packed (see the module doc).
pub struct IncoreEri {
    n: usize,
    npair: usize,
    eri: Vec<f64>,
    op: Operator,
    key: u64,
    quartets: usize,
    build_seconds: f64,
    charge: Mutex<StoreCharge>,
    /// How many K slab blocks the budget holds beside the store.
    k_width: WorkerWidth,
    /// The contraction rotation the integrals were computed in
    /// ([`crate::direct_jk::gc_rotation`]): the store holds the ERIs of the
    /// rotated shells, and every J/K is `T X'[Tᵀ D T] Tᵀ`. `None`: the
    /// basis's own shells.
    rot: Option<Arc<crate::direct_jk::gc_rotation::RotatedJk>>,
    /// Asked for by name (`eri = "incore"`), so [`make_room`] leaves it.
    named: bool,
}

impl std::fmt::Debug for IncoreEri {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IncoreEri")
            .field("n", &self.n)
            .field("bytes", &self.bytes())
            .field("quartets", &self.quartets)
            .finish_non_exhaustive()
    }
}

/// The stored prefix of the pair rows `R_l = pair(m, l)` for `l` in
/// `l0..l0+nl`, unpacked to `out[((l-l0) n + a) n + b] = X_l[a, b]`:
/// `X_l[a, b] = (m l|a b)` when `pair(a, b) ≤ R_l` (the part row `R_l` of
/// the triangle holds) and 0 otherwise. Every read is contiguous.
fn gather_prefix_slab(store: &IncoreEri, m: usize, l0: usize, nl: usize, out: &mut [f64]) {
    let n = store.n;
    for dl in 0..nl {
        let l = l0 + dl;
        let r = packed_index(m.max(l), m.min(l));
        let row = &store.eri[row_start(r)..=row_start(r) + r];
        let blk = &mut out[dl * n * n..(dl + 1) * n * n];
        blk.fill(0.0);
        for a in 0..n {
            let base = packed_index(a, 0);
            if base > r {
                break;
            }
            for b in 0..=a.min(r - base) {
                let v = row[base + b];
                blk[a * n + b] = v;
                blk[b * n + a] = v;
            }
        }
    }
}

/// `dmat[(l n + a), i] = D_i[l, a]` (`transposed = false`) or `D_i[a, l]`
/// (`transposed = true`): the vectorised densities the K GEMM contracts.
fn vectorised_densities(ds: &[&Array2<f64>], n: usize, transposed: bool) -> Array2<f64> {
    let mut dmat = Array2::<f64>::zeros((n * n, ds.len()));
    for (i, d) in ds.iter().enumerate() {
        for ((l, a), &x) in d.indexed_iter() {
            let row = if transposed { a * n + l } else { l * n + a };
            dmat[(row, i)] = x;
        }
    }
    dmat
}

/// The pair-packed densities J contracts, row-major `npair × m`:
/// `w[pair(p, q), i] = D_i[p, q] + D_i[q, p]` (`p > q`) and `D_i[p, p]`. The
/// off-diagonal weight folds the `(pq)` / `(qp)` halves of the sum into one
/// pair, so `J[D]` reads only the symmetric part of `D`.
fn pair_weighted_densities(ds: &[&Array2<f64>], n: usize, np: usize) -> Array2<f64> {
    let mut w = Array2::<f64>::zeros((np, ds.len()));
    for (i, d) in ds.iter().enumerate() {
        for p in 0..n {
            for q in 0..p {
                w[(packed_index(p, q), i)] = d[(p, q)] + d[(q, p)];
            }
            w[(packed_index(p, p), i)] = d[(p, p)];
        }
    }
    w
}

impl IncoreEri {
    /// The memory plan of a store for `prep` against `budget_bytes` (and the
    /// process pool when one is installed): the store itself, resident, and
    /// one worker's K slab block ([`IncoreEri::exchange`] runs as many as the
    /// budget leaves room for).
    pub fn plan(prep: &PreparedBasis, budget_bytes: usize) -> Result<MemoryPlan, FerricError> {
        let n = prep.nbasis();
        let elems = store_elems(n).ok_or_else(|| {
            FerricError::General(format!("in-core ERI store for {n} functions overflows"))
        })?;
        let mut plan = MemoryPlan::from_global_pool(Some(budget_bytes), "in-core ERI store");
        plan.reserve("in-core ERI (pq|rs)", elems, Lifetime::Resident);
        plan.reserve_per_worker("in-core K slab block", k_l_block(n) * n * n, 1);
        Ok(plan)
    }

    /// Compute every unique shell quartet of `op` over `prep` once (no
    /// Schwarz or density screening) and store it pair-packed. `charge` is
    /// the pool reservation the store holds for its lifetime.
    pub fn build(
        ctx: &ParallelContext,
        prep: &PreparedBasis,
        op: Operator,
        plan: &MemoryPlan,
        charge: Reservation,
    ) -> Result<Self, FerricError> {
        Self::build_in(ctx, prep, None, op, plan, charge)
    }

    /// [`IncoreEri::build`] on the rotated shells of `rot` when given (the
    /// store then serves `prep`, the parent basis, through the transforms).
    fn build_in(
        ctx: &ParallelContext,
        parent: &PreparedBasis,
        rot: Option<Arc<crate::direct_jk::gc_rotation::RotatedJk>>,
        op: Operator,
        plan: &MemoryPlan,
        charge: Reservation,
    ) -> Result<Self, FerricError> {
        let t0 = std::time::Instant::now();
        let stage = ferric_core::timing::Stage::start("incore:eri-build");
        let prep = rot.as_ref().map_or(parent, |r| &r.basis.prep);
        let n = prep.nbasis();
        let npair = packed_len(n);
        let k_width = WorkerWidth::of_plan(plan, k_l_block(n) * n * n * F64_BYTES)?;
        let mut eri = plan.alloc_vec("in-core ERI (pq|rs)", row_start(npair))?;
        let pool = crate::engine_pool::EnginePool::new(
            op,
            prep,
            ferric_integrals::engine_pool::eri_precision(),
        )?;
        let dims = prep.shell_dims();
        let offs = prep.shell_offsets();
        let pairs = crate::quartet_scatter::canonical_bra_pairs(prep.nshells());
        let quartets = AtomicUsize::new(0);

        struct StorePtr(*mut f64);
        // SAFETY: every stored element (max(pq, rs) | min(pq, rs)) belongs to
        // exactly one unique shell quartet, and each unique quartet is
        // computed by exactly one task (the one owning its larger bra pair),
        // so no two tasks write the same element.
        unsafe impl Send for StorePtr {}
        unsafe impl Sync for StorePtr {}
        let ptr = StorePtr(eri.as_mut_ptr());
        let ptr = &ptr;
        let pairs_ref = &pairs;
        pairs_ref
            .par_iter()
            .enumerate()
            .for_each(|(p12, &(s1, s2))| {
                if ferric_core::INTERRUPT.load(Ordering::Relaxed) {
                    return;
                }
                let base = ptr.0;
                let mut local = 0usize;
                pool.with(|eng| {
                    for &(s3, s4) in &pairs_ref[..=p12] {
                        let Some(q) = eng.compute_quartet(prep, s1, s2, s3, s4) else {
                            continue;
                        };
                        local += 1;
                        let (n1, n2, n3, n4) = (dims[s1], dims[s2], dims[s3], dims[s4]);
                        let (o1, o2, o3, o4) = (offs[s1], offs[s2], offs[s3], offs[s4]);
                        for a in 0..n1 {
                            let mu = o1 + a;
                            for b in 0..n2 {
                                let nu = o2 + b;
                                if nu > mu {
                                    continue;
                                }
                                let pq = packed_index(mu, nu);
                                for c in 0..n3 {
                                    let la = o3 + c;
                                    for d in 0..n4 {
                                        let sg = o4 + d;
                                        if sg > la {
                                            continue;
                                        }
                                        let rs = packed_index(la, sg);
                                        let v = q[((a * n2 + b) * n3 + c) * n4 + d];
                                        let at = row_start(pq.max(rs)) + pq.min(rs);
                                        // SAFETY: at < row_start(npair);
                                        // disjoint ownership as argued at
                                        // `StorePtr`.
                                        unsafe {
                                            *base.add(at) = v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
                quartets.fetch_add(local, Ordering::Relaxed);
            });
        stage.end();
        ctx.check_interrupted()?;
        Ok(IncoreEri {
            n,
            npair,
            eri,
            op,
            key: geometry_key(parent, op),
            quartets: quartets.load(Ordering::SeqCst),
            build_seconds: t0.elapsed().as_secs_f64(),
            charge: Mutex::new(StoreCharge::Held(charge)),
            k_width,
            rot,
            named: false,
        })
    }

    /// Basis functions.
    pub fn nbasis(&self) -> usize {
        self.n
    }

    /// Resident bytes of the store.
    pub fn bytes(&self) -> usize {
        self.eri.len() * std::mem::size_of::<f64>()
    }

    /// Unique shell quartets computed into the store.
    pub fn quartets(&self) -> usize {
        self.quartets
    }

    /// Wall seconds the store took to build.
    pub fn build_seconds(&self) -> f64 {
        self.build_seconds
    }

    /// The operator the store holds.
    pub fn op(&self) -> Operator {
        self.op
    }

    /// Does this store hold the integrals of `prep` under `op`?
    pub fn serves(&self, prep: &PreparedBasis, op: Operator) -> bool {
        self.n == prep.nbasis() && self.key == geometry_key(prep, op)
    }

    /// A copy whose integrals are `|(pq|rs)|`. With absolute densities its
    /// J and K are `Σ |(pq|rs)| |D_rs|`-type sums, the scale of a
    /// floating-point rounding bound on the same contraction.
    ///
    /// An error for a rotated store: it holds `|(p'q'|r's')|` on the
    /// rotated shells, and `J` and `K` of it go through the signed
    /// transforms `T X' Tᵀ` and `Tᵀ D T`, so with absolute densities they
    /// are neither `Σ |(pq|rs)| |D_rs|` nor a bound on it (an absolute
    /// value does not commute with the transforms).
    #[doc(hidden)]
    pub fn abs_copy(&self) -> Result<Self, FerricError> {
        if self.rot.is_some() {
            return Err(FerricError::General(
                "in-core ERI store: abs_copy of a contraction-rotated store is not a rounding \
                 bound of the AO contraction (build the store with gc_rotation = off)"
                    .into(),
            ));
        }
        Ok(IncoreEri {
            n: self.n,
            npair: self.npair,
            eri: self.eri.iter().map(|v| v.abs()).collect(),
            op: self.op,
            key: self.key,
            quartets: self.quartets,
            build_seconds: 0.0,
            charge: Mutex::new(StoreCharge::Held(Reservation::inert(
                "in-core ERI abs copy",
            ))),
            k_width: self.k_width,
            rot: None,
            named: self.named,
        })
    }

    /// Whether the store holds the ERIs of the contraction-rotated shells.
    pub fn rotated(&self) -> bool {
        self.rot.is_some()
    }

    /// Whether the store was built on exactly the rotation `rot` (`None`:
    /// unrotated). The rotations are the bounds' cached ones, one per
    /// level, so identity is pointer identity.
    fn has_rotation(&self, rot: Option<&Arc<crate::direct_jk::gc_rotation::RotatedJk>>) -> bool {
        match (&self.rot, rot) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// `f(ds)` on the stored shells: the densities forward-transformed and
    /// the matrices back-transformed when the store is rotated. The
    /// transformed densities and results (`2 · m · n²` doubles for `m`
    /// densities) are charged to the memory pool while they live; a density
    /// of the wrong size is an error.
    fn in_store_basis(
        &self,
        ds: &[&Array2<f64>],
        f: impl FnOnce(&[&Array2<f64>]) -> Vec<Array2<f64>>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let n = self.n;
        if let Some(d) = ds.iter().find(|d| d.dim() != (n, n)) {
            return Err(FerricError::General(format!(
                "in-core ERI store: a {:?} density for a store of {n} functions",
                d.dim()
            )));
        }
        let Some(r) = &self.rot else {
            return Ok(f(ds));
        };
        let _charge = r.charge(2 * ds.len())?;
        let dr: Vec<Array2<f64>> = ds.iter().map(|d| r.forward(d)).collect();
        let refs: Vec<&Array2<f64>> = dr.iter().collect();
        f(&refs).iter().map(|x| r.back(x)).collect()
    }

    /// `J[D_i]` for every density (symmetric `n × n` results).
    pub fn coulomb(&self, ds: &[&Array2<f64>]) -> Result<Vec<Array2<f64>>, FerricError> {
        self.in_store_basis(ds, |ds| self.coulomb_stored(ds))
    }

    fn coulomb_stored(&self, ds: &[&Array2<f64>]) -> Vec<Array2<f64>> {
        let (n, np, m) = (self.n, self.npair, ds.len());
        if m == 0 {
            return Vec::new();
        }
        let w = pair_weighted_densities(ds, n, np);
        let w = w.as_slice().expect("standard layout");
        let nblk = np.div_ceil(J_ROW_BLOCK);
        let blocks: Vec<Vec<f64>> = (0..nblk)
            .into_par_iter()
            .map(|b| {
                let lo = b * J_ROW_BLOCK;
                let hi = (lo + J_ROW_BLOCK).min(np);
                let mut jp = self.coulomb_lower_rows(w, m, lo, hi);
                let upper = self.coulomb_upper_columns(w, m, lo, hi);
                for (x, u) in jp.iter_mut().zip(&upper) {
                    *x += u;
                }
                jp
            })
            .collect();
        let mut out = vec![Array2::<f64>::zeros((n, n)); m];
        for p in 0..n {
            for q in 0..=p {
                let pq = packed_index(p, q);
                let blk = &blocks[pq / J_ROW_BLOCK];
                let row = &blk[(pq % J_ROW_BLOCK) * m..][..m];
                for (j, &v) in out.iter_mut().zip(row) {
                    j[(p, q)] = v;
                    j[(q, p)] = v;
                }
            }
        }
        out
    }

    /// `Σ_{s ≤ r} (r|s) w[s, i]` for the pair rows `r` in `lo..hi`, row-major
    /// `(hi - lo) × m`: the half of `J` the stored rows hold.
    fn coulomb_lower_rows(&self, w: &[f64], m: usize, lo: usize, hi: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; (hi - lo) * m];
        for r in lo..hi {
            let row = &self.eri[row_start(r)..=row_start(r) + r];
            let acc = &mut out[(r - lo) * m..][..m];
            for (s, &v) in row.iter().enumerate() {
                for (a, &x) in acc.iter_mut().zip(&w[s * m..][..m]) {
                    *a += v * x;
                }
            }
        }
        out
    }

    /// `Σ_{r > c} (r|c) w[r, i]` for the pair columns `c` in `lo..hi`,
    /// row-major `(hi - lo) × m`: the half of `J` above the diagonal, read
    /// as the column segment `lo..min(hi, r)` of every later row `r`.
    fn coulomb_upper_columns(&self, w: &[f64], m: usize, lo: usize, hi: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; (hi - lo) * m];
        for r in lo + 1..self.npair {
            let seg = &self.eri[row_start(r) + lo..row_start(r) + hi.min(r)];
            let wr = &w[r * m..][..m];
            for (dc, &v) in seg.iter().enumerate() {
                for (a, &x) in out[dc * m..][..m].iter_mut().zip(wr) {
                    *a += v * x;
                }
            }
        }
        out
    }

    /// `K[D_i]_mb = Σ_la (m l|a b) D_i[l, a]` for every density (any `D`).
    ///
    /// The sum splits by which triangle holds `(m l|a b)`: the terms with
    /// `pair(a, b) ≤ pair(m, l)` are in row `pair(m, l)` and give row `m` of
    /// `K` (`A`); the terms with `pair(a, b) > pair(m, l)` are in row
    /// `pair(a, b)` and give column `b` (`B`). Task `t` gathers the stored
    /// prefixes `X_l` of the rows `pair(t, l)` once and gets both from one
    /// GEMM: `A[t, b] = Σ_la X_l[a, b] D[l, a]` and
    /// `B[m', t] = Σ_la X_l[a, m'] D[a, l]`, less the `pair(a, b) =
    /// pair(m, l)` terms `B` must not count (`remove_diagonal_pair_terms`).
    pub fn exchange(&self, ds: &[&Array2<f64>]) -> Result<Vec<Array2<f64>>, FerricError> {
        self.in_store_basis(ds, |ds| self.exchange_stored(ds))
    }

    fn exchange_stored(&self, ds: &[&Array2<f64>]) -> Vec<Array2<f64>> {
        if self.n >= PACKED_K_MIN_N {
            return self.exchange_packed(ds);
        }
        let (n, m) = (self.n, ds.len());
        if m == 0 {
            return Vec::new();
        }
        let n2 = n * n;
        let klb = k_l_block(n);
        // Columns 0..m contract D (row parts A), m..2m contract Dᵀ (column parts B).
        let mut dmat = Array2::<f64>::zeros((n2, 2 * m));
        dmat.slice_mut(s![.., ..m])
            .assign(&vectorised_densities(ds, n, false));
        dmat.slice_mut(s![.., m..])
            .assign(&vectorised_densities(ds, n, true));
        let mut parts: Vec<Array2<f64>> = Vec::with_capacity(n);
        ordered_waves(
            n,
            self.k_width.wave_len("in-core K slab blocks", n),
            |t| {
                let mut slab = vec![0.0f64; klb * n2];
                let mut kr = Array2::<f64>::zeros((n, 2 * m));
                let mut l0 = 0;
                while l0 < n {
                    let nl = klb.min(n - l0);
                    gather_prefix_slab(self, t, l0, nl, &mut slab);
                    let v = ArrayView2::from_shape((nl * n, n), &slab[..nl * n2])
                        .expect("slab block is (nl n) x n");
                    let dblk = dmat.slice(s![l0 * n..(l0 + nl) * n, ..]);
                    ferric_core::linalg::gemm(1.0, &v.t(), &dblk, 1.0, &mut kr);
                    l0 += nl;
                }
                self.remove_diagonal_pair_terms(t, ds, &mut kr);
                kr
            },
            |_, kr| parts.push(kr),
        );
        let mut out = vec![Array2::<f64>::zeros((n, n)); m];
        for (t, kr) in parts.iter().enumerate() {
            for (i, k) in out.iter_mut().enumerate() {
                for b in 0..n {
                    k[(t, b)] = kr[(b, i)];
                }
            }
        }
        for (t, kr) in parts.iter().enumerate() {
            for (i, k) in out.iter_mut().enumerate() {
                for mm in 0..n {
                    k[(mm, t)] += kr[(mm, m + i)];
                }
            }
        }
        out
    }

    /// `K[D_i]` digested straight from the packed rows (no unpacked slab),
    /// the route from [`PACKED_K_MIN_N`] functions up.
    ///
    /// Task `t` reads, for each `l`, the stored prefix of row
    /// `r = pair(t, l)` once: an element `v = (t l|a b)`, `a ≥ b`,
    /// `pair(a, b) ≤ r`, adds `v D[l, a]` to `K[t, b]` and (`a ≠ b`)
    /// `v D[l, b]` to `K[t, a]` (row part), and, unless `pair(a, b) = r`
    /// (which the row part already holds), `v D[a, l]` to `K[b, t]` and
    /// (`a ≠ b`) `v D[b, l]` to `K[a, t]` (column part). Every sum runs in a
    /// fixed order per task, so the result does not depend on the thread
    /// count.
    fn exchange_packed(&self, ds: &[&Array2<f64>]) -> Vec<Array2<f64>> {
        let (n, m) = (self.n, ds.len());
        if m == 0 {
            return Vec::new();
        }
        // drow[i][l n + a] = D_i[l, a], dcol[i][l n + a] = D_i[a, l].
        let drow: Vec<Vec<f64>> = ds.iter().map(|d| d.iter().copied().collect()).collect();
        let dcol: Vec<Vec<f64>> = ds.iter().map(|d| d.t().iter().copied().collect()).collect();
        let parts: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|t| {
                // [A_0 .. A_{m-1}, B_0 .. B_{m-1}], n each.
                let mut acc = vec![0.0f64; 2 * m * n];
                for l in 0..n {
                    let r = packed_index(t.max(l), t.min(l));
                    let row = &self.eri[row_start(r)..=row_start(r) + r];
                    for a in 0..n {
                        let base = packed_index(a, 0);
                        if base > r {
                            break;
                        }
                        let bmax = a.min(r - base);
                        let seg = &row[base..=base + bmax];
                        // Elements with b < a (the a = b element has no
                        // mirror image), and the column part's elements
                        // (all but pair(a, b) = r).
                        let off = seg.len().min(a);
                        let ncol = if base + bmax == r { bmax } else { bmax + 1 };
                        for i in 0..m {
                            let dl = &drow[i][l * n..(l + 1) * n];
                            let dtl = &dcol[i][l * n..(l + 1) * n];
                            let (ka, kb) = acc.split_at_mut(m * n);
                            let ka = &mut ka[i * n..(i + 1) * n];
                            let kb = &mut kb[i * n..(i + 1) * n];
                            axpy(&mut ka[..seg.len()], dl[a], seg);
                            ka[a] += dot(&seg[..off], &dl[..off]);
                            axpy(&mut kb[..ncol], dtl[a], &seg[..ncol]);
                            kb[a] += dot(&seg[..off.min(ncol)], &dtl[..off.min(ncol)]);
                        }
                    }
                }
                acc
            })
            .collect();
        let mut out = vec![Array2::<f64>::zeros((n, n)); m];
        for (t, acc) in parts.iter().enumerate() {
            for (i, k) in out.iter_mut().enumerate() {
                for b in 0..n {
                    k[(t, b)] = acc[i * n + b];
                }
            }
        }
        for (t, acc) in parts.iter().enumerate() {
            for (i, k) in out.iter_mut().enumerate() {
                for mm in 0..n {
                    k[(mm, t)] += acc[(m + i) * n + mm];
                }
            }
        }
        out
    }

    /// Take out of task `t`'s column part `kr[.., m..]` the terms with
    /// `pair(a, b) = pair(t, l)`, which the row part already counts: `X_l`
    /// holds `(t l|t l)` at `(t, l)` and `(l, t)`, so column `l` lost
    /// `g_l D[t, l]` and column `t` `g_l D[l, l]` (once when `l = t`).
    fn remove_diagonal_pair_terms(&self, t: usize, ds: &[&Array2<f64>], kr: &mut Array2<f64>) {
        let m = ds.len();
        for l in 0..self.n {
            let r = packed_index(t.max(l), t.min(l));
            let g = self.eri[row_start(r) + r];
            for (i, d) in ds.iter().enumerate() {
                if l != t {
                    kr[(l, m + i)] -= g * d[(t, l)];
                }
                kr[(t, m + i)] -= g * d[(l, l)];
            }
        }
    }

    /// `J[jd_i]` and `K[kd_i]` in one call.
    #[allow(clippy::type_complexity)]
    pub fn jk_multi(
        &self,
        jd: &[&Array2<f64>],
        kd: &[&Array2<f64>],
    ) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
        Ok((self.coulomb(jd)?, self.exchange(kd)?))
    }

    /// `J[D_a + D_b]` and, when `exchange`, `[K[D_a], K[D_b]]`: the spin
    /// response builder's contract.
    pub fn spin_jk(
        &self,
        d: [&Array2<f64>; 2],
        exchange: bool,
    ) -> Result<(Array2<f64>, Option<[Array2<f64>; 2]>), FerricError> {
        let total = d[0] + d[1];
        let kd: &[&Array2<f64>] = if exchange { &d } else { &[] };
        let (j, k) = self.jk_multi(&[&total], kd)?;
        let mut j = j.into_iter();
        let k = <[Array2<f64>; 2]>::try_from(k).ok();
        Ok((j.next().unwrap_or_default(), k))
    }

    /// `j += J[d]`, `k += K[d]` (accumulating, as the direct builders do).
    pub fn add_jk(
        &self,
        d: &Array2<f64>,
        j: &mut Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<(), FerricError> {
        let (jj, kk) = self.jk_multi(&[d], &[d])?;
        *j += &jj[0];
        *k += &kk[0];
        Ok(())
    }

    /// `j += J[d_total]`, `k_a += K[d_a]`, `k_b += K[d_b]`.
    pub fn add_uhf(
        &self,
        d_total: &Array2<f64>,
        d_a: &Array2<f64>,
        d_b: &Array2<f64>,
        j: &mut Array2<f64>,
        k_a: &mut Array2<f64>,
        k_b: &mut Array2<f64>,
    ) -> Result<(), FerricError> {
        let (jj, kk) = self.jk_multi(&[d_total], &[d_a, d_b])?;
        *j += &jj[0];
        *k_a += &kk[0];
        *k_b += &kk[1];
        Ok(())
    }
}

/// The store slot of one [`SchwarzBounds`]. Clones share the slot (a cloned
/// bounds describes the same geometry).
#[derive(Clone, Default)]
pub struct IncoreSlot(Arc<RwLock<SlotState>>);

#[derive(Default)]
struct SlotState {
    store: Option<Arc<IncoreEri>>,
    /// The memory pool took the store ([`lend_store`]), and no J/K was built
    /// since.
    taken: bool,
}

impl std::fmt::Debug for IncoreSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.get() {
            Some(s) => write!(f, "IncoreSlot({s:?})"),
            None => write!(f, "IncoreSlot(empty)"),
        }
    }
}

impl IncoreSlot {
    /// The attached store, if any.
    pub fn get(&self) -> Option<Arc<IncoreEri>> {
        self.0.read().ok().and_then(|g| g.store.clone())
    }

    /// Attach (`Some`) or clear (`None`) the store.
    pub fn set(&self, store: Option<Arc<IncoreEri>>) {
        self.replace(store, false);
    }

    fn replace(&self, store: Option<Arc<IncoreEri>>, taken: bool) {
        if let Ok(mut g) = self.0.write() {
            *g = SlotState { store, taken };
        }
    }

    /// A J/K build finds no store: the first one after the pool took it
    /// records that the route changed. A stage that builds none has nothing to
    /// record.
    fn note_direct_build(&self) {
        use ferric_core::memory::{choices, resolve_numeric_budget};
        if !self.0.read().is_ok_and(|g| g.taken) {
            return;
        }
        self.replace(None, false);
        choices::record_short(
            "eri-after-scf",
            "integral-direct J/K",
            resolve_numeric_budget(None),
            "the integrals of the in-core ERI store",
        );
    }
}

/// The tightest screen of the four-centre builds on one [`SchwarzBounds`]
/// after an SCF whose J and K came from the four-centre route
/// ([`attach_for_scf`] records it; clones share it). The in-core store answers
/// those builds unscreened while it is attached, and `eri = "auto"` attaches it
/// or not, and the pool may take it back ([`lend_store`]), by memory; the direct builds that stand
/// in for it are therefore screened at
/// [`FINAL_INTEGRAL_THRESH`](crate::options::FINAL_INTEGRAL_THRESH) or
/// tighter, which is equal to the store to rounding. Nothing is recorded when
/// the user named `integral_thresh`: each build then keeps the threshold it
/// asks for.
#[derive(Clone, Default, Debug)]
pub struct ScreenSlot(Arc<RwLock<Option<f64>>>);

impl ScreenSlot {
    fn set(&self, thresh: Option<f64>) {
        if let Ok(mut g) = self.0.write() {
            *g = thresh;
        }
    }

    /// The threshold of a full four-centre build that asks for `thresh`.
    pub fn full_build(&self, thresh: f64) -> f64 {
        match self.0.read().map(|g| *g).unwrap_or_default() {
            Some(t) => thresh.min(t),
            None => thresh,
        }
    }
}

/// Detach any store from `bounds` at the start of an SCF, so every SCF
/// decides its own store ([`attach_for_scf`]) and a repeat SCF on the same
/// bounds builds J/K exactly as the first did. The open-shell guess runs
/// after the attach (`driver::OpenShellJk::guess_jk`) and is served by the
/// store the iterations use; the response solves that follow the SCF on the
/// same bounds (CPHF, Z-vector, OO-MP2) still find it, unless the pool needed
/// its memory ([`lend_store`]).
pub fn begin_scf(bounds: &SchwarzBounds) {
    release_store(bounds);
    bounds.screen.set(None);
}

/// Detach any store from `bounds`, which frees its memory and returns its
/// pool charge once no J/K builder still holds it. A stage after the SCF that
/// builds no more J/K on these bounds calls this, so the store stops holding
/// budget the stage needs. A later J/K build on the bounds goes direct, and a
/// later SCF decides its own store.
pub fn release_store(bounds: &SchwarzBounds) {
    bounds.incore.set(None);
}

/// The SCF on `bounds` is over: the pool may take the memory of the store
/// that `eri = "auto"` chose. Its bytes count as free from here on, so a stage
/// after the SCF plans with the whole budget, and the first reservation that
/// needs them drops the store. J/K builds that follow are then
/// integral-direct at the screen of [`ScreenSlot`], the same J and K to
/// rounding, and the first of them records it
/// (`eri-after-scf`, [`ferric_core::memory::choices::record_short`]); until
/// then they still use the store. A store asked for by name stays. Without a
/// pool nothing happens.
pub fn lend_store(bounds: &SchwarzBounds) {
    let Some(store) = bounds.incore.get().filter(|s| !s.named) else {
        return;
    };
    let mut charge = store.charge.lock().unwrap_or_else(|e| e.into_inner());
    let StoreCharge::Held(held) = &mut *charge else {
        return;
    };
    if held.is_inert() {
        return;
    }
    // Weak: the pool must not keep the store alive.
    let slot = Arc::downgrade(&bounds.incore.0);
    let this = Arc::downgrade(&store);
    let evict = move || {
        if let Some(slot) = slot.upgrade().map(IncoreSlot) {
            if slot.get().is_some_and(|s| Arc::as_ptr(&s) == this.as_ptr()) {
                slot.replace(None, true);
            }
        }
    };
    let (label, bytes) = (held.label().to_string(), held.bytes());
    held.release_now();
    match ferric_core::memory::pool::reserve_evictable_global(&label, bytes, Box::new(evict)) {
        Some(lent) => *charge = StoreCharge::Lent(lent),
        // Another thread took the bytes in between.
        None => {
            drop(charge);
            bounds.incore.replace(None, true);
        }
    }
}

/// Free what J/K builds on `bounds` can do without until the memory pool has
/// `bytes` free, for a stage after the SCF that charges them and goes on
/// building J/K: the automatic store is lent ([`lend_store`]), and if that is
/// not enough the cached kernel data goes, which the next build makes again
/// where it fits. Without a pool, or with the bytes free, nothing is dropped.
pub fn make_room(bounds: &SchwarzBounds, bytes: usize) {
    lend_store(bounds);
    if ferric_core::memory::pool::global_available_bytes().is_some_and(|free| free < bytes) {
        bounds.gc.drop_kernel_data();
    }
}

/// The store `bounds` carries for `prep`: `Ok(None)` when it carries none,
/// an error when it carries one built for another geometry, basis or
/// operator (a stale store must never answer).
pub fn store_for(
    bounds: &SchwarzBounds,
    prep: &PreparedBasis,
) -> Result<Option<Arc<IncoreEri>>, FerricError> {
    let Some(s) = bounds.incore.get() else {
        bounds.incore.note_direct_build();
        return Ok(None);
    };
    if !s.serves(prep, bounds.op) {
        return Err(FerricError::General(
            "in-core ERI store: the bounds carry a store built for another geometry, basis \
             or operator; it is never reused across geometries (rebuild the bounds, or set \
             [scf] eri = \"direct\")"
                .into(),
        ));
    }
    Ok(Some(s))
}

/// What the in-core route of the last SCF on a config was: shared by the
/// config's clones, written by [`attach_for_scf`], read by the certificate.
#[derive(Clone, Default)]
pub struct EriRouteRecord(Arc<Mutex<Option<EriRoute>>>);

impl std::fmt::Debug for EriRouteRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EriRouteRecord({:?})", self.get())
    }
}

impl EriRouteRecord {
    /// The recorded route of the last SCF (`None`: direct, or no SCF yet).
    pub fn get(&self) -> Option<EriRoute> {
        self.0.lock().ok().and_then(|g| g.clone())
    }

    pub(crate) fn set(&self, r: Option<EriRoute>) {
        if let Ok(mut g) = self.0.lock() {
            *g = r;
        }
    }
}

/// An SCF that served J/K from the in-core store.
#[derive(Debug, Clone, PartialEq)]
pub struct EriRoute {
    /// Basis functions.
    pub nbasis: usize,
    /// Resident bytes of the store.
    pub bytes: usize,
    /// Unique shell quartets held.
    pub quartets: usize,
    /// Wall seconds of the store build (0 when an existing store was reused).
    pub build_seconds: f64,
    /// The `[scf] eri` mode that selected it.
    pub mode: EriMode,
}

impl EriRoute {
    /// The certificate text. It carries no timing, so two runs of the same
    /// input give the same certificate; the build time is in the run log.
    pub fn describe(&self) -> String {
        format!(
            "in-core four-centre ERIs ([scf] eri = \"{}\"): {} functions, {:.3} GB, {} \
             unique shell quartets, no Schwarz or density screening",
            self.mode.as_str(),
            self.nbasis,
            self.bytes as f64 / 1e9,
            self.quartets,
        )
    }
}

/// The site of the `eri = "auto"` decision in the record of numerical choices.
const ERI_AUTO_SITE: &str = "eri-auto";

/// Does `eri = "auto"` take the store planned in `plan`? The numeric budget
/// decides (`config`'s when set). A store it takes and live memory does not
/// hold has no other tier (every J/K contracts all of it), so that switch to
/// the direct builders is printed and recorded ([`ferric_core::memory::choices::record_short`]).
fn auto_takes_store(prep: &PreparedBasis, config: &RhfConfig, plan: &MemoryPlan) -> bool {
    use ferric_core::memory::choices;
    let set = crate::rhf::set_three_index_budget(config.three_index_budget_bytes);
    let budget = ferric_core::memory::resolve_numeric_budget(set);
    let bytes = store_elems(prep.nbasis())
        .unwrap_or(usize::MAX)
        .saturating_mul(F64_BYTES);
    if bytes > budget.bytes / AUTO_BUDGET_DIVISOR {
        choices::record(ERI_AUTO_SITE, "integral-direct J/K", budget);
        if config.verbose {
            eprintln!(
                "[ferric] SCF J/K: direct four-centre ([scf] eri = \"auto\": the in-core store \
                 needs {:.3} GB, more than 1/{AUTO_BUDGET_DIVISOR} of the {:.3} GB numeric budget)",
                bytes as f64 / 1e9,
                budget.bytes as f64 / 1e9
            );
        }
        return false;
    }
    if plan.commit().is_err() {
        let what = format!("{:.3} GB of the in-core ERI store", bytes as f64 / 1e9);
        choices::record_short(ERI_AUTO_SITE, "integral-direct J/K", budget, &what);
        return false;
    }
    choices::record(ERI_AUTO_SITE, "in-core ERI store", budget);
    true
}

/// The exact four-centre builder for an SCF, with the in-core store attached
/// first ([`attach_for_scf`]); `None` when the route is not `direct_route`.
pub fn direct_builder_for_scf<'a>(
    ctx: &'a ParallelContext,
    prep: &'a PreparedBasis,
    bounds: &'a SchwarzBounds,
    config: &RhfConfig,
    budget_bytes: usize,
    (direct_route, omega): (bool, f64),
) -> Result<Option<crate::direct_jk::DirectJK<'a>>, FerricError> {
    attach_for_scf(
        ctx,
        prep,
        bounds,
        config,
        budget_bytes,
        (direct_route, omega),
    )?;
    Ok(direct_route.then(|| {
        crate::direct_jk::DirectJK::new(ctx, prep, bounds, config.integral_thresh, budget_bytes)
            .with_gc_request(config.gc_rotation)
    }))
}

/// Decide, and when chosen build or reuse, the in-core store for an SCF on
/// `bounds`.
///
/// `(direct_route, omega)` is the driver's own test that J and K both come
/// from the combined direct four-centre builder (no RI-J/RI-K, no LinK/COSX,
/// no injected J/K) and the exchange's range-separation parameter; the route
/// is exact when it is direct, `omega` is 0 and the operator is plain
/// Coulomb. Returns the
/// store the SCF will serve from, or `None` (slot cleared) for the direct
/// route. Errors only for `eri = "incore"` on a route or budget that cannot
/// take it, and for a failed store build.
pub fn attach_for_scf(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    budget_bytes: usize,
    (direct_route, omega): (bool, f64),
) -> Result<Option<Arc<IncoreEri>>, FerricError> {
    let mode = config.eri;
    let clear = || {
        bounds.incore.set(None);
        config.eri_route.set(None);
        Ok(None)
    };
    let exact = direct_route && omega == 0.0 && bounds.op == Operator::coulomb();
    // A named threshold is kept as each build asks for it.
    let last = config.final_integral_thresh();
    bounds
        .screen
        .set((exact && last != config.integral_thresh).then_some(last));
    match (mode, exact) {
        (EriMode::Direct, _) => return clear(),
        (EriMode::Auto, false) => return clear(),
        (EriMode::Incore, false) => {
            return Err(FerricError::General(
                "[scf] eri = \"incore\" needs the exact four-centre J and K route; this SCF \
                 builds J/K by density fitting, LinK, COSX or a range-separated operator. Use \
                 [scf] eri = \"auto\" or \"direct\""
                    .into(),
            ))
        }
        _ => {}
    }
    if mode == EriMode::Auto && ctx.size > 1 {
        return clear();
    }
    let record = |s: &Arc<IncoreEri>, built: bool| {
        let route = EriRoute {
            nbasis: s.nbasis(),
            bytes: s.bytes(),
            quartets: s.quartets(),
            build_seconds: if built { s.build_seconds() } else { 0.0 },
            mode,
        };
        config.eri_route.set(Some(route.clone()));
        route
    };
    // The store holds the ERIs of the contraction-rotated shells when the
    // SCF's direct builds would rotate (`direct_jk::gc_rotation`): about half
    // the libint time on cc-pVXZ, J/K equal to the unrotated store's to
    // rounding (no screening here). Resolved before any reuse: a store of
    // another rotation (rotated under `off`, unrotated under `auto`, the
    // other stage) is rebuilt, never served.
    let gc_mode = crate::direct_jk::GcRotate::resolve(config.gc_rotation)?;
    let rot = bounds.gc.rotation(prep, bounds, gc_mode)?;
    if let Some(s) = bounds.incore.get() {
        if s.serves(prep, bounds.op) && s.has_rotation(rot.as_ref()) {
            record(&s, false);
            return Ok(Some(s));
        }
        bounds.incore.set(None);
    }
    if mode == EriMode::Auto {
        let frac = schwarz_quartet_fraction(prep, &bounds.q, config.integral_thresh);
        if frac < AUTO_MIN_SCHWARZ_FRACTION {
            if config.verbose {
                eprintln!(
                    "[ferric] SCF J/K: direct four-centre ([scf] eri = \"auto\": only {:.0}% of \
                     the integrals pass the Schwarz screen, below the in-core store's {:.0}% \
                     break-even)",
                    100.0 * frac,
                    100.0 * AUTO_MIN_SCHWARZ_FRACTION
                );
            }
            return clear();
        }
    }
    let plan = IncoreEri::plan(prep, budget_bytes)?;
    if mode == EriMode::Auto && !auto_takes_store(prep, config, &plan) {
        return clear();
    }
    let charge = plan.commit()?;
    let mut store = IncoreEri::build_in(ctx, prep, rot, bounds.op, &plan, charge)?;
    store.named = mode == EriMode::Incore;
    let store = Arc::new(store);
    bounds.incore.set(Some(store.clone()));
    let route_rotated = store.rotated();
    let route = record(&store, true);
    if config.verbose {
        eprintln!(
            "[ferric] SCF J/K: {}; built in {:.2} s",
            route.describe(),
            route.build_seconds
        );
    }
    warn_keys_idle_on_store(config);
    if let Some(log) = crate::runlog::log() {
        log.note(
            "eri_store",
            serde_json::json!({
                "route": "incore",
                "mode": mode.as_str(),
                "gc_rotation": gc_mode.as_str(),
                "rotated": route_rotated,
                "nbasis": route.nbasis,
                "bytes": route.bytes,
                "quartets": route.quartets,
                "build_seconds": route.build_seconds,
            }),
        );
    }
    Ok(Some(store))
}

/// Say, once per process and set of keys, that `jk_digest` or
/// `gc_kernel = "auto"` set in `config` does nothing for J/K served from the
/// store: both act on direct builds only. The run log gets a `warning` note.
fn warn_keys_idle_on_store(config: &RhfConfig) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let digest = config
        .jk_digest
        .map(|d| format!("[scf] jk_digest = \"{}\"", d.as_str()));
    let kernel = (config.gc_kernel == Some(crate::direct_jk::GcKernel::Auto))
        .then(|| "[scf] gc_kernel = \"auto\"".to_string());
    let keys: Vec<String> = digest.into_iter().chain(kernel).collect();
    if keys.is_empty() {
        return;
    }
    let keys = keys.join(" and ");
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&keys) {
        return;
    }
    let text = format!(
        "{keys} has no effect on this SCF: J and K come from the in-core ERI store, and the key \
         acts on direct four-centre builds only ([scf] eri = \"direct\", or eri = \"auto\" when \
         the store exceeds 1/{AUTO_BUDGET_DIVISOR} of the memory budget)"
    );
    eprintln!("warning: {text}");
    if let Some(log) = crate::runlog::log() {
        log.note(
            "warning",
            serde_json::json!({"kind": "key_idle_on_eri_store", "text": text}),
        );
    }
    said.push(keys);
}

/// The fraction of the four-index integrals `(ab|cd)` (over all ordered
/// function quartets) whose shell quartet passes the plain Schwarz test
/// `Q_ab · Q_cd >= thresh` with a unit density: the share of the in-core
/// store a direct build can ever need. Shell pairs sorted by `Q`, so
/// `O(P log P)` in the `P` shell pairs.
pub(crate) fn schwarz_quartet_fraction(prep: &PreparedBasis, q: &Array2<f64>, thresh: f64) -> f64 {
    let dims = prep.shell_dims();
    let nsh = dims.len();
    if q.dim() != (nsh, nsh) || !(thresh > 0.0) {
        return 1.0;
    }
    // (Q, functions) per ordered shell pair, Q descending.
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(nsh * nsh);
    for a in 0..nsh {
        for b in 0..nsh {
            pairs.push((q[(a, b)], (dims[a] * dims[b]) as f64));
        }
    }
    if pairs.iter().any(|p| !p.0.is_finite()) {
        return 1.0;
    }
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut prefix = Vec::with_capacity(pairs.len() + 1);
    prefix.push(0.0f64);
    for p in &pairs {
        prefix.push(prefix.last().copied().unwrap_or(0.0) + p.1);
    }
    let total = prefix.last().copied().unwrap_or(0.0);
    if total <= 0.0 {
        return 1.0;
    }
    let mut kept = 0.0;
    for &(qi, wi) in &pairs {
        if qi <= 0.0 {
            break;
        }
        let need = thresh / qi;
        let k = pairs.partition_point(|p| p.0 >= need);
        kept += wi * prefix[k];
    }
    kept / (total * total)
}

/// `y += alpha x`.
#[inline(always)]
fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += alpha * x;
    }
}

/// `Σ x_i y_i` in four interleaved partial sums (vectorizable; a fixed order).
#[inline(always)]
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let mut s = [0.0f64; 4];
    let (cx, rx) = x.as_chunks::<4>();
    let (cy, ry) = y.as_chunks::<4>();
    for (a, b) in cx.iter().zip(cy) {
        for k in 0..4 {
            s[k] += a[k] * b[k];
        }
    }
    let mut tail = 0.0;
    for (a, b) in rx.iter().zip(ry) {
        tail += a * b;
    }
    (s[0] + s[1]) + (s[2] + s[3]) + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Catches: a K slab charged per thread, which refused `eri = "incore"` at
    /// eight threads under a budget that ran at one. K has the same bits at
    /// every width.
    #[test]
    fn the_store_is_admitted_with_one_k_slab_at_any_thread_count() {
        let mol = ferric_testkit::molecules::water_xyz();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let n = prep.nbasis();
        assert!(n > 8 && n < PACKED_K_MIN_N, "vacuous: the slab route");
        let one = k_l_block(n) * n * n * 8;
        let least = store_elems(n).unwrap() * 8 + one;
        let d = Array2::from_shape_fn((n, n), |(i, j)| 1.0 / (1.0 + (i + 2 * j) as f64));
        let exchange = |threads: usize, budget: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                // Its own budget, not the process pool.
                let mut plan = MemoryPlan::with_budget_bytes(budget, "in-core ERI store");
                for r in IncoreEri::plan(&prep, usize::MAX)?.reservations() {
                    plan.reserve_sized(&r.label, r.elems, F64_BYTES, r.lifetime, r.workers);
                }
                let ctx = ParallelContext::default();
                let op = Operator::coulomb();
                let store = IncoreEri::build(&ctx, &prep, op, &plan, Reservation::inert("t"))?;
                store.exchange(&[&d])
            })
        };
        let ample: Vec<Array2<f64>> = exchange(1, usize::MAX).unwrap();
        assert!(ample[0].iter().any(|x| x.abs() > 1e-3), "vacuous K");
        for threads in [1, 8] {
            assert!(exchange(threads, least - 1).is_err());
            for budget in [least, least + 2 * one] {
                assert_eq!(exchange(threads, budget).unwrap(), ample, "{threads}");
            }
        }
    }

    /// Catches: the integrals of the reference SCF still counting against the
    /// stage after it, a pool that keeps them alive, a second SCF without its
    /// own store, and a store asked for by name leaving.
    #[test]
    fn an_automatic_store_leaves_when_the_next_stage_needs_its_memory() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use crate::prepared::PreparedSystem;
        use ferric_core::memory::{choices, pool};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let sys = PreparedSystem::new(ferric_testkit::molecules::water_xyz(), &bs).unwrap();
        let store = store_elems(sys.basis().nbasis()).unwrap() * F64_BYTES;
        let cap = 100 * store;
        pool::install_global(pool::MemoryPool::with_capacity_bytes(cap));
        // Bytes the next stage cannot have: charged and not evictable.
        let fixed = || {
            let p = pool::global().unwrap();
            p.outstanding_bytes() - p.evictable_bytes()
        };
        let held = || sys.bounds().incore.get().is_some();
        let solve = |eri| {
            let config = RhfConfig {
                eri,
                ..Default::default()
            };
            sys.solve_rhf(&config).unwrap()
        };
        let jk = |d: &Array2<f64>| {
            crate::response_jk::ResponseJk::exact(sys.ctx(), sys.basis(), sys.bounds())
                .jk(d, 1e-12)
                .unwrap()
        };
        let changed = || {
            choices::snapshot()
                .iter()
                .any(|c| c.site == "eri-after-scf")
        };

        let first = solve(EriMode::Auto);
        assert!(held() && fixed() >= store, "vacuous: nothing is held");
        sys.check_reference(&first).unwrap();
        assert_eq!(fixed(), 0);
        assert!(held(), "kept until its memory is needed");
        let (j, k) = jk(&first.density_total);
        let stage = pool::reserve_global("stage", cap).unwrap();
        assert!(!held());
        assert!(!changed(), "a stage without J/K changes no route");
        drop(stage);
        let (j2, k2) = jk(&first.density_total);
        assert!(changed(), "the first direct build is recorded");
        for (a, b) in [(&j, &j2), (&k, &k2)] {
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-10));
        }

        let second = solve(EriMode::Auto);
        assert!(held(), "a later SCF builds its own store");
        assert_eq!(second.energy.to_bits(), first.energy.to_bits());
        sys.check_reference(&second).unwrap();

        let named = solve(EriMode::Incore);
        sys.check_reference(&named).unwrap();
        assert!(pool::reserve_global("stage", cap).is_err());
        assert!(held(), "a store asked for by name stays");
        let auto = solve(EriMode::Auto);
        sys.check_reference(&auto).unwrap();
        drop(sys);
        assert_eq!(pool::global().unwrap().outstanding_bytes(), 0);
    }

    /// `eri = "auto"` under two free memories that both hold the store, one of
    /// them less than [`AUTO_BUDGET_DIVISOR`] stores, takes the store in both.
    /// Catches: the free memory choosing between two routes whose energies
    /// differ by about 1e-10 Ha. A memory that cannot hold the store goes
    /// direct and records a change, or a narrowed choice in a pool that is the
    /// budget itself; a set budget below the divisor goes direct as an ordinary
    /// choice.
    #[test]
    fn auto_takes_the_store_whatever_memory_is_free() {
        if ferric_testkit::pool::rerun_in_own_process() {
            return;
        }
        use ferric_core::memory::{choices, pool};
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let mol = ferric_testkit::molecules::water_xyz();
        let bs = ferric_core::basis::bundled("6-31g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        let n = prep.nbasis();
        let store = store_elems(n).unwrap() * F64_BYTES;
        let least = store + k_l_block(n) * n * n * F64_BYTES;
        let tight = AUTO_BUDGET_DIVISOR * store - 1;
        assert!(tight >= least, "vacuous: the tight memory must hold it");
        let ctx = ParallelContext::default();
        // Held, and whether the record is a narrowed choice or a change, with
        // `used` bytes of the pool taken.
        let run = |capacity: usize, set: usize, used: usize| {
            let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
            pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
            let _used = pool::reserve_global("used", used).unwrap();
            let config = RhfConfig {
                three_index_budget_bytes: set,
                ..Default::default()
            };
            let held = attach_for_scf(&ctx, &prep, &bounds, &config, capacity, (true, 0.0))
                .unwrap()
                .is_some();
            let mut site = choices::snapshot();
            site.retain(|c| c.site == ERI_AUTO_SITE);
            pool::clear_global();
            assert_eq!(site.len(), 1);
            let c = &site[0];
            (held, c.narrowed.is_some(), c.changed.is_some())
        };
        assert_eq!(run(1 << 30, 0, 0), (true, false, false));
        assert_eq!(run(tight, 0, 0), (true, false, false));
        assert_eq!(run(least - 1, 0, 0), (false, false, true));
        let full = (1 << 30) - (least - 1);
        assert_eq!(run(1 << 30, 1 << 30, full), (false, true, false));
        assert_eq!(run(1 << 30, tight, 0), (false, false, false));
    }

    /// The K block: the whole of `l` up to n = 16 (the old fixed 16, so those
    /// sizes keep their bits), an L1-sized slab above, one `l` from n = 64.
    #[test]
    fn k_block_is_a_function_of_n_only() {
        for n in 1..=16 {
            assert_eq!(k_l_block(n), n, "n = {n}");
        }
        assert_eq!(k_l_block(0), 1);
        assert_eq!(k_l_block(17), 14);
        assert_eq!(k_l_block(32), 4);
        assert_eq!(k_l_block(63), 1);
        assert_eq!(k_l_block(64), 1);
        assert_eq!(k_l_block(202), 1);
        for n in 1..300 {
            assert!(k_l_block(n) * n * n <= K_SLAB_DOUBLES.max(n * n), "n = {n}");
        }
    }

    /// The Schwarz fraction that gates `auto`: near 1 for a compact
    /// molecule, falling on a chain as it grows, 0 above every product, 1
    /// at no threshold to pass, and equal to a brute-force count over
    /// function quartets.
    #[test]
    fn schwarz_quartet_fraction_counts_screened_integrals() {
        use ferric_core::{basis, mol::Molecule};
        let frac = |xyz: &str, thresh: f64| {
            let mol = Molecule::load_xyz(&format!("../../testdata/molecules/{xyz}")).unwrap();
            let prep = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
            let b = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
            (schwarz_quartet_fraction(&prep, &b.q, thresh), prep, b)
        };
        let (benzene, _, _) = frac("benzene.xyz", 1e-12);
        assert!(benzene > 0.9, "benzene {benzene}");
        let (c8, _, _) = frac("alkane_8.xyz", 1e-12);
        let (c32, prep, b) = frac("alkane_32.xyz", 1e-12);
        assert!(c32 < c8 && c8 <= 1.0, "C8 {c8} C32 {c32}");
        assert_eq!(schwarz_quartet_fraction(&prep, &b.q, 1e6), 0.0);
        assert_eq!(schwarz_quartet_fraction(&prep, &b.q, 0.0), 1.0);
        // Brute force on C8.
        let (_, prep, b) = frac("alkane_8.xyz", 1e-12);
        let dims = prep.shell_dims();
        let nsh = dims.len();
        let (mut kept, mut total) = (0.0f64, 0.0f64);
        for a in 0..nsh {
            for bb in 0..nsh {
                for c in 0..nsh {
                    for d in 0..nsh {
                        let w = (dims[a] * dims[bb] * dims[c] * dims[d]) as f64;
                        total += w;
                        if b.q[(a, bb)] * b.q[(c, d)] >= 1e-12 {
                            kept += w;
                        }
                    }
                }
            }
        }
        let got = schwarz_quartet_fraction(&prep, &b.q, 1e-12);
        assert!(
            (got - kept / total).abs() < 1e-12,
            "{got} vs {}",
            kept / total
        );
    }
}
