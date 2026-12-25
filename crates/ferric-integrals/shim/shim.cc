#include <chrono>
// Implementation of the scf libint2 shim. See shim.h for the contract.
#include "shim.h"

#include <libint2.hpp>
#include <libint2/solidharmonics.h>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <atomic>
#include <mutex>
#include <memory>
#include <string>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <cstdio>
#include <algorithm>
#include <limits>

#ifdef _WIN32
#include <filesystem>
// Declared here rather than via <windows.h>, whose min/max macros break Eigen.
extern "C" __declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(
    const char *name, char *buffer, unsigned long size);
#endif

// Environment lookup for the shim's knobs (FERRIC_SHELLPAIR_CACHE,
// FERRIC_TERF_PTS_DIV, ...). On Windows the CRT's getenv reads a copy of the
// environment taken at process start, so a variable set later through Rust's
// std::env::set_var or the Win32 API (Python's os.environ also updates that
// block) was invisible to the shim. GetEnvironmentVariableA reads the live
// process block. The returned pointer is valid until the next call on the same
// thread; every caller below consumes it immediately. Elsewhere this is getenv.
static const char *ferric_getenv(const char *name) {
#ifdef _WIN32
    thread_local std::string buf;
    unsigned long n = GetEnvironmentVariableA(name, nullptr, 0);
    if (n == 0) return nullptr;
    buf.assign(n, '\0');
    unsigned long got = GetEnvironmentVariableA(name, &buf[0], n);
    if (got == 0 || got >= n) return nullptr;
    buf.resize(got);
    return buf.c_str();
#else
    return std::getenv(name);
#endif
}

using libint2::Engine;
using libint2::Operator;
using libint2::Shell;
using libint2::BasisSet;
using libint2::ShellPair;
using libint2::BraKet;

struct scf_basis {
    BasisSet           bs;
    std::vector<int>   nfunc;       // nfunc per shell: (2L+1) if pure, (L+1)(L+2)/2 if Cartesian
    int                max_nprim;
    int                max_L;
};

// Forward declaration; the terfc table set is defined further down.
struct TerfcTableSet;

/* ==========================================================================
 *  Per-engine ShellPair cache.
 *
 *  libint2's Engine::compute(sh1,sh2,sh3,sh4) 4-argument overload forwards
 *  to compute2<...>(sh1,sh2,sh3,sh4,nullptr,nullptr): passing null for the
 *  precomputed bra/ket ShellPair forces libint2 to call ShellPair::init(...)
 *  from scratch for BOTH pairs on EVERY quartet (engine.impl.h,
 *  Engine::compute2: `spbra_.init(bra1, bra2, target_shellpair_ln_precision,
 *  screening_method_)` when no precomputed pair is supplied or the supplied
 *  one was built at a looser precision). A `perf` profile of benzene/
 *  aug-cc-pVDZ RHF showed ShellPair::init + its internal exp() calls at
 *  ~7.5% of total runtime, entirely redundant: shell pairs recur constantly
 *  across a quartet sweep (scatter_bra_pair fixes the bra pair for an entire
 *  ket loop; ket pairs themselves recur across bra iterations too).
 *
 *  This cache stores one ShellPair per unique ORDERED shell index pair (i,j)
 *  requested (see "Why NOT triangular" below), built once per engine and
 *  reused for every quartet that touches it.
 *
 *  --- Precision matching (the whole correctness question) ---
 *  ShellPair::init's `ln_prec` argument is compared against a per-primitive-
 *  pair log-screening factor; get it wrong and primitive pairs are
 *  included/excluded differently than the uncached path, silently changing
 *  integrals (see schwarz.rs's SCHWARZ_TABLE_PRECISION comment for the same
 *  class of bug in a different table). libint2 itself computes:
 *      ln_precision_ = (precision_ > 0) ? log(precision_)
 *                                       : numeric_limits<scalar_type>::lowest();
 *  (engine.h, Engine::set_precision) and then uses exactly that value as
 *  `target_shellpair_ln_precision` for BOTH bra and ket in the nullptr path
 *  (engine.impl.h, Engine::compute2). `ln_precision_` has no public accessor,
 *  but `Engine::precision()` (the pre-log value passed to set_precision) does
 *  -- so we reproduce the identical formula from it. A cached pair built at
 *  ln_prec == target_shellpair_ln_precision makes libint2's own
 *  `recompute_spbra = pair->ln_prec > target_shellpair_ln_precision` check
 *  evaluate false (not `>`), so the precomputed pair is accepted AS-IS: this
 *  is not an approximation of the uncached path, it is the same computation
 *  memoized. `screening_method_` must also match (engine.impl.h asserts
 *  `spbra.screening_method_ == screening_method_`); scf_engine_create never
 *  overrides it, so it is always `Engine::screening_method()`'s value (a
 *  public accessor), read at cache-build time.
 *
 *  --- Ownership / lifetime ---
 *  Owned by scf_engine (one cache per libint2::Engine), not scf_basis. Engines
 *  are per-thread (ferric's EnginePool: one Engine per rayon worker via a
 *  Mutex<Engine>, never shared live across threads), so a per-engine cache
 *  needs no locking. A composite ferric Engine (linear combination of several
 *  scf_engine handles, e.g. range-separated operators) gets one cache PER
 *  scf_engine handle, which is correct: ShellPair data depends only on
 *  geometry + ln_prec + screening_method, all identical across the
 *  composite's component engines in practice, but there is no cross-engine
 *  sharing here to keep the invariant trivially local (each scf_engine is
 *  self-contained).
 *
 *  --- Basis invalidation ---
 *  Keyed by the `scf_basis*` pointer last used to populate it: a compute call
 *  against a different basis clears and rebuilds. This is a pointer-identity
 *  check only (cheap), sufficient because scf_basis is immutable after
 *  scf_basis_create (see basis_bridge.rs: PreparedBasis has no mutation API)
 *  -- the shell array a given scf_basis* denotes never changes underneath it.
 *
 *  --- Memory ---
 *  Storage is a flat nshells*nshells matrix of lazily-built slots (NOT
 *  triangular -- see below for why), each a `ShellPair` plus a `built` flag.
 *  Slots are allocated up front as empty (`ShellPair()`'s default ctor is a
 *  few small members, no heap use until `init` runs -- see the byte estimate
 *  below), and each ShellPair's internal `primpairs` vector is populated only
 *  when that exact ordered pair is first requested. No unbounded growth: slot
 *  count is fixed at cache-build time from nshells, and each populated
 *  ShellPair holds at most max_nprim^2 PrimPairData entries (its primitive-
 *  pair count for that specific shell pair, typically far below max_nprim^2
 *  after screening).
 *
 *  --- Why NOT triangular ---
 *  `ShellPair::init(s1, s2, ...)` stores a DIRECTED `AB = s1.O - s2.O` vector.
 *  Engine::compute2 accepts a precomputed pair only for the EXACT (tbra1,
 *  tbra2) / (tket1,tket2) order the shells were passed to compute() in (it
 *  internally permutes the pair's AB sign via `swap_bra`/`swap_ket` ONLY
 *  relative to libint2's own canonical angular-momentum ordering, not
 *  relative to whatever order the pair was cached under) -- see
 *  engine.impl.h: `BA[xyz] = -spbra_precomputed->AB[xyz]` is applied only
 *  when `spbra_is_swapped` (i.e. when the SUPPLIED pair is precomputed AND
 *  the shells needed permuting for libint2's internal convention), not as a
 *  general "we'll sort it out" step. A pair built as `init(shells[j],
 *  shells[i], ...)` and handed back for a call passing `(shells[i],
 *  shells[j])` in that order would silently carry a sign-flipped `AB` (and,
 *  in general, swap primitive-pair `P`, `nonsph_screen_fac`, etc.) relative
 *  to what the uncached path would have built -- exactly the class of
 *  "compiles, computes, silently wrong" bug this whole project's
 *  Experimental Protocol warns about. Rather than re-deriving which specific
 *  fields are safe to swap post hoc, this cache keys strictly on the ORDERED
 *  pair (i,j) as requested and never reuses a slot across (i,j) and (j,i).
 *  ferric's own call sites (scatter_bra_pair, qqr.rs, schwarz.rs) already
 *  request shells in a canonical i>=j order for one of bra/ket, so in
 *  practice only close to half the matrix is ever populated -- this is a
 *  safety-over-density tradeoff, not a missed optimization.
 * ========================================================================== */
struct ShellPairCacheEntry {
    ShellPair pair;
    bool      built = false;
};

struct ShellPairCache {
    // Flat nshells x nshells matrix, ordered-pair-keyed (see doc above).
    std::vector<ShellPairCacheEntry> slots;
    int                              nshells = 0;
    const void                      *basis_key = nullptr;  // scf_basis* last used
    bool                             enabled = true;
    bool                             env_checked = false;

    inline size_t index(int i, int j) const {
        return (size_t)i * (size_t)nshells + (size_t)j;
    }

    void ensure_sized_for(const scf_basis *bs) {
        if (basis_key != bs) {
            // Basis changed (or first use): drop everything and resize fresh.
            // A stale ShellPair computed from another basis's shells would be
            // a use-after-free hazard (Shell references live inside the old
            // BasisSet) as well as numerically wrong, so a full rebuild (not a
            // partial invalidation) is the only safe response here.
            nshells = static_cast<int>(bs->bs.size());
            slots.clear();
            slots.resize((size_t)nshells * (size_t)nshells);
            basis_key = bs;
        }
    }

    // Read the FERRIC_SHELLPAIR_CACHE kill switch exactly once (lazily, on
    // first real use) so a normal run pays one getenv call, and tests that
    // mutate the env var before constructing/using a fresh engine still see
    // the intended value (each new scf_engine gets its own ShellPairCache
    // with env_checked=false).
    void check_env_once() {
        if (env_checked) return;
        env_checked = true;
        const char *v = ferric_getenv("FERRIC_SHELLPAIR_CACHE");
        if (v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 ||
                  std::strcmp(v, "false") == 0 || std::strcmp(v, "OFF") == 0 ||
                  std::strcmp(v, "FALSE") == 0)) {
            enabled = false;
        }
    }

    // Look up (or lazily build) the ShellPair for the ORDERED pair (i,j) at
    // the given engine precision/screening method. Returns nullptr if the
    // cache is disabled (caller falls back to the uncached nullptr,nullptr
    // path). (i,j) and (j,i) are DISTINCT slots -- see the class doc above
    // for why this must not be canonicalized.
    const ShellPair *get(const scf_basis *bs, int i, int j, double ln_prec,
                        libint2::ScreeningMethod screening_method) {
        check_env_once();
        if (!enabled) return nullptr;
        ensure_sized_for(bs);
        ShellPairCacheEntry &slot = slots[index(i, j)];
        if (!slot.built) {
            slot.pair.init(bs->bs[i], bs->bs[j], ln_prec, screening_method);
            slot.built = true;
        }
        return &slot.pair;
    }

    void set_enabled(bool e) {
        env_checked = true;  // explicit override wins over the env var
        enabled = e;
    }
};

struct scf_engine {
    Engine engine;
    // --- terfc extension (unused/default for ordinary libint engines) ---
    bool                            is_terfc = false;
    // When true, the compute functions below return the "terf" complement
    // (the tempered LR piece) instead of "terfc" (coulomb - terf). Both reuse
    // the identical table set / OS machinery; only the final combine step
    // differs (see scf_compute_terf_eri3/2 vs scf_compute_terfc_eri3/2).
    bool                            is_terf_complement = false;
    double                          r0 = 0.0;
    double                          omega = 0.0;
    double                          precision = 1e-14;
    int                             max_L = 0;
    // Explicit null default so aggregate-init sites (scf_engine{...}) that
    // omit trailing members compile clean under -Wmissing-field-initializers
    // (value-init already produced null; this only silences the warning).
    std::shared_ptr<TerfcTableSet>  terfc_tables = nullptr;
    // Lazily-populated shell-pair cache for scf_compute_eri_quartet. Declared
    // last so every existing aggregate-init site (scf_engine{std::move(eng)},
    // scf_engine{std::move(eng), ...}) keeps compiling: default-constructed,
    // trailing member, no positional initializer needed.
    // Explicit default-init for the same reason `terfc_tables` carries one
    // above: the eight `scf_engine{...}` aggregate-init sites in this file all
    // omit the trailing members, which is correct (value-init already runs
    // ShellPairCache's own default ctor) but trips
    // -Wmissing-field-initializers on every one of them. This only silences
    // the warning; it changes no behavior.
    ShellPairCache                  shellpair_cache = {};
    // Reusable translated-shell slots for scf_compute_eri3_shifted ({P, mu,
    // nu}). A fresh `Shell p = bs[i]` per call heap-allocates whenever a shell
    // has more than LIBINT2_SVECTOR_OPTIMIZED_RANK (6) primitives (cc-pVDZ C
    // s shells carry 9: alpha, coeff and max_ln_coeff = 3 malloc/free pairs
    // per copy). Copy-ASSIGNING into these slots reuses their capacity, so the
    // steady state allocates nothing; the assigned values are identical to a
    // fresh copy, so results are bit-identical. Per engine => thread-private
    // (an Engine is never shared across threads). Trailing + `= {}` for the
    // same aggregate-init reason as `shellpair_cache`.
    Shell                           eri3_shift_slots[3] = {};
};

#ifdef FERRIC_LIBINT2_TERF
/* Which terf table set the libint2 terf hook evaluates with. libint2's hook
 * signature (terf_gm_eval::hook_type) carries no engine context, so every
 * scf_compute_* entry point that drives eng->engine publishes ITS engine's
 * table set here for the duration of the call (FERRIC_TERF_HOOK_SCOPE). An
 * Engine is driven by one thread at a time and libint2 computes on the calling
 * thread, so a thread_local is exact: the hook always sees the tables the
 * engine was built with, never another engine's, and never reads the
 * process-global cache (get_terfc_tables), which a later load of a different
 * table directory reassigns. The engine owns its shared_ptr for its lifetime,
 * so the raw pointer cannot dangle during the call. Ordinary engines publish
 * nullptr, which the terf hook (the only reader) never sees. */
thread_local const TerfcTableSet *t_terf_hook_tables = nullptr;

class TerfHookTablesScope {
  public:
    explicit TerfHookTablesScope(const scf_engine *eng)
        : prev_(t_terf_hook_tables) {
        t_terf_hook_tables = eng ? eng->terfc_tables.get() : nullptr;
    }
    explicit TerfHookTablesScope(const TerfcTableSet *set)
        : prev_(t_terf_hook_tables) {
        t_terf_hook_tables = set;
    }
    ~TerfHookTablesScope() { t_terf_hook_tables = prev_; }
    TerfHookTablesScope(const TerfHookTablesScope &) = delete;
    TerfHookTablesScope &operator=(const TerfHookTablesScope &) = delete;

  private:
    const TerfcTableSet *prev_;
};
#define FERRIC_TERF_HOOK_SCOPE(eng) TerfHookTablesScope ferric_terf_hook_scope_(eng)
#else
#define FERRIC_TERF_HOOK_SCOPE(eng) ((void)(eng))
#endif

static std::atomic<int> libint_init_count{0};

// libint2's Engine and Shell/BasisSet constructors touch process-global
// state (libint2::initialize() tables, normalization scratch) and are NOT
// reentrant. Compute on a fully-constructed Engine is thread-safe (each
// thread owns its own Engine), but *construction* must be serialized.
// Without this, many threads building engines at once (e.g. the parallel
// test binary, or several SCFs in flight) corrupt the heap. Production runs
// one SCF at a time so it rarely trips, but it is the same latent bug.
static std::mutex libint_ctor_mutex;

// Guards the init/finalize COUNT TRANSITION, not just the counter. The
// counter alone is not enough: an atomic fetch_add makes the increment
// indivisible, but it does not make the window between "I incremented" and
// "libint2::initialize() has returned" exclusive. Thread A would take the
// count 0->1 and start initializing; thread B would take it 1->2, observe
// non-zero, skip the init and go straight to building an engine -- tripping
// `assert(libint2::initialized())` inside libint2's Engine ctor while A was
// still inside initialize(). That is what made the parallel
// terfc_base_validation binary abort ("libint is not initialized"): nine
// tests in one process, seven of them racing to initialize.
//
// Holding this mutex ACROSS the initialize()/finalize() call means every
// caller that returns from scf_libint_init() is guaranteed libint is ready,
// which is the contract the name implies. Both are called once per
// process/engine-group, never in a hot loop, so the serialization costs
// nothing measurable.
static std::mutex libint_init_mutex;

/* libint2's core-integral evaluator singletons (FmEval_Chebyshev7,
 * TennoGmEval, ...) are NOT thread-safe in instance(m_max): when a caller asks
 * for a larger m_max than the current instance holds, instance() REPLACES the
 * function-local static std::shared_ptr (under its own private mutex), while
 * every other caller reads `instance_->max_m()` and copies `instance_` with no
 * lock at all. A copy racing that replacement touches the freed old instance
 * (or its control block): ThreadSanitizer reports a data race between the
 * shared_ptr operator= and the unlocked max_m() read, then a read of the memory
 * that operator= freed, and the process SIGSEGVs or aborts in free(). The
 * pattern is identical in stock 2.7.2 and 2.13.1 and in ferric's boys.h
 * overrides.
 *
 * Engine constructors reach instance() through make_core_eval_pack and already
 * hold libint_ctor_mutex, so every instance() call made through this shim must
 * hold it too; then no copy can overlap a replacement. Only the acquisition
 * needs the lock: the returned shared_ptr keeps its instance alive, and eval()
 * on a constructed instance is const and thread-safe. A parallel
 * tenno_table_edge run (engine ctors and the unlocked scf_tenno_gm hook at
 * different m_max) crashed this way in the wheels perturb canary;
 * tests/core_eval_singleton_race.rs reproduces it. */
template <typename CoreEval>
static std::shared_ptr<const CoreEval> core_eval_instance(int mmax) {
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    return CoreEval::instance(mmax);
}

/* Boys function F_0..F_mmax at x through libint2's FmEval_Chebyshev7 (the
 * evaluator behind every Coulomb/erf/erfc core integral), so a test can pin
 * its behaviour independent of any integral geometry (issue #433: x == 117.0
 * exactly read one table row past the end). out must hold mmax+1 doubles.
 * Returns mmax+1, or SCF_EINVAL (bad pointer / x not finite or negative /
 * mmax outside [0, 40]) or SCF_EINTERNAL on a libint2 exception. */
int scf_boys_fm(double x, int mmax, double *out) {
    if (!out || !std::isfinite(x) || x < 0.0 || mmax < 0 || mmax > 40)
        return SCF_EINVAL;
    try {
        auto fm = core_eval_instance<libint2::FmEval_Chebyshev7<double>>(mmax);
        fm->eval(out, x, mmax);
        return mmax + 1;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

/* Yukawa / Slater-geminal core integrals G_m(T, U) through libint2's
 * TennoGmEval (the evaluator behind Operator::yukawa and Operator::slater_geminal),
 * so a test can pin its table edges independent of any integral geometry
 * (issue #436: T == Tmax == 1024 and U == Umax == 1000 indexed one entry past
 * the table). kind 0: eval_yukawa (out[m] = G_m), kind 1: eval_slater
 * (out[m] = (G_{m-1} - G_m) zeta / (2 rho)); U = zeta^2 / (4 rho) is formed by
 * libint2 as 0.25 * zeta * zeta * one_over_rho. out must hold mmax+1 doubles.
 * Returns mmax+1, SCF_EINVAL (bad pointer / kind / non-finite or negative
 * argument / mmax outside [0, 40]) or SCF_EINTERNAL on a libint2 exception
 * (including the invalid_argument the 2.7.2 override throws for U > Umax). */
int scf_tenno_gm(int kind, double one_over_rho, double T, int mmax, double zeta,
                 double *out) {
    if (!out || (kind != 0 && kind != 1) || !std::isfinite(one_over_rho) ||
        one_over_rho <= 0.0 || !std::isfinite(T) || T < 0.0 ||
        !std::isfinite(zeta) || zeta <= 0.0 || mmax < 0 || mmax > 40)
        return SCF_EINVAL;
    try {
        auto ev = core_eval_instance<libint2::TennoGmEval<double>>(mmax);
        if (kind == 0)
            ev->eval_yukawa(out, one_over_rho, T, static_cast<size_t>(mmax), zeta);
        else
            ev->eval_slater(out, one_over_rho, T, static_cast<size_t>(mmax), zeta);
        return mmax + 1;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

const char *scf_libint_version(void) {
#ifdef LIBINT_VERSION
    return LIBINT_VERSION;
#else
    return "unknown";
#endif
}

void scf_libint_init(void) {
    std::lock_guard<std::mutex> lock(libint_init_mutex);
    if (libint_init_count.fetch_add(1) == 0) {
        libint2::initialize();
    }
}

void scf_libint_finalize(void) {
    std::lock_guard<std::mutex> lock(libint_init_mutex);
    if (libint_init_count.fetch_sub(1) == 1) {
        libint2::finalize();
    }
}

scf_basis *scf_basis_create(const scf_shell *shells, int nshells,
                                const scf_atom *atoms, int natoms) {
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        // Build per-atom Atom records (libint type) for nuclear positions.
        std::vector<libint2::Atom> li_atoms(natoms);
        for (int a = 0; a < natoms; ++a) {
            li_atoms[a].atomic_number = static_cast<int>(atoms[a].Z);
            li_atoms[a].x = atoms[a].x;
            li_atoms[a].y = atoms[a].y;
            li_atoms[a].z = atoms[a].z;
        }
        // Build the libint shell list, one libint::Shell per scf_shell.
        std::vector<Shell> li_shells;
        li_shells.reserve(nshells);
        for (int s = 0; s < nshells; ++s) {
            const scf_shell &g = shells[s];
            libint2::svector<double> exps(g.exponents, g.exponents + g.nprim);
            libint2::svector<double> coefs(g.coefficients, g.coefficients + g.nprim);
            libint2::svector<libint2::Shell::Contraction> contr;
            contr.push_back({g.L, g.pure != 0, coefs});
            std::array<double, 3> c{
                atoms[g.atom_index].x,
                atoms[g.atom_index].y,
                atoms[g.atom_index].z,
            };
            li_shells.emplace_back(exps, contr, c);
        }
        BasisSet bs(std::move(li_shells));
        auto *out = new (std::nothrow) scf_basis{std::move(bs), {}, 0, 0};
        if (!out) return nullptr;
        out->nfunc.reserve(out->bs.size());
        for (const auto &sh : out->bs) {
            int L = sh.contr[0].l;
            bool pure = sh.contr[0].pure;
            out->nfunc.push_back(pure ? (2 * L + 1) : ((L + 1) * (L + 2)) / 2);
            int nprim = static_cast<int>(sh.alpha.size());
            if (nprim > out->max_nprim) out->max_nprim = nprim;
            if (L > out->max_L) out->max_L = L;
        }
        return out;
    } catch (...) {
        return nullptr;
    }
}

void scf_basis_destroy(scf_basis *bs) {
    delete bs;
}

int scf_basis_nbasis(const scf_basis *bs) {
    return static_cast<int>(bs->bs.nbf());
}

int scf_basis_nshells(const scf_basis *bs) {
    return static_cast<int>(bs->bs.size());
}

void scf_basis_shell_dims(const scf_basis *bs, int *out) {
    for (size_t i = 0; i < bs->nfunc.size(); ++i) out[i] = bs->nfunc[i];
}

void scf_basis_max_dims(const scf_basis *bs, int *max_nprim, int *max_L) {
    *max_nprim = bs->max_nprim;
    *max_L = bs->max_L;
}

static Operator op_for_kind(int kind, bool *ok) {
    *ok = true;
    switch (kind) {
        case 0:   return Operator::coulomb;
        case 1:   return Operator::erf_coulomb;
        case 2:   return Operator::erfc_coulomb;
        // Yukawa / screened Coulomb exp(-zeta r)/r. libint2 aliases this as
        // Operator::yukawa == Operator::stg_x_coulomb (TennoGmEval core).
        case 3:   return Operator::stg_x_coulomb;
        // Exact (unfitted) Slater-type geminal exp(-zeta r) (TennoGmEval core).
        case 4:   return Operator::stg;
        case 100: return Operator::overlap;
        case 101: return Operator::kinetic;
        case 102: return Operator::nuclear;
        default:  *ok = false; return Operator::coulomb;
    }
}

// True for op_kinds whose libint2 operator takes a single scalar attenuation/
// decay parameter set post-construction via Engine::set_params(double):
//   1 = erf_coulomb (omega), 2 = erfc_coulomb (omega),
//   3 = stg_x_coulomb/yukawa (zeta), 4 = stg (zeta).
// The geminal ops (200/202) instead pass a ContractedGaussianGeminal through the
// constructor and are handled in scf_engine_create_geminal, not here.
static bool op_needs_scalar_param(int kind) {
    return kind == 1 || kind == 2 || kind == 3 || kind == 4;
}

/* Geminal engine: cgtg / cgtg_x_coulomb / delcgtg2. Requires libint2 built
 * with the G12 integral class (G12_MAX_AM defined). */
scf_engine *scf_engine_create_geminal(int op_kind, int ngauss,
                                          const double *exps, const double *coefs,
                                          int max_nprim, int max_L, double precision) {
#ifdef G12_MAX_AM
    Operator op;
    switch (op_kind) {
        case 200: op = Operator::cgtg;           break;
        case 201: op = Operator::cgtg_x_coulomb; break;
        case 202: op = Operator::delcgtg2;       break;
        default:  return nullptr;
    }
    libint2::ContractedGaussianGeminal cgg;
    cgg.reserve(ngauss);
    for (int i = 0; i < ngauss; ++i) {
        cgg.emplace_back(exps[i], coefs[i]);
    }
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        // Pass the geminal via the constructor's params argument (6th arg), as
        // libint's own HF++ test does. The set_params() path throws bad_any_cast
        // for delcgtg2 (its K=2 core-eval params are derived differently when
        // set post-construction); the ctor routes through enforce_params_type.
        Engine eng(op, max_nprim, max_L, 0, precision, cgg);
        auto *out = new (std::nothrow) scf_engine{std::move(eng)};
        return out;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "scf_engine_create_geminal(op_kind=%d): %s\n", op_kind, e.what());
        return nullptr;
    } catch (...) {
        std::fprintf(stderr, "scf_engine_create_geminal(op_kind=%d): unknown exception\n", op_kind);
        return nullptr;
    }
#else
    (void)op_kind; (void)ngauss; (void)exps; (void)coefs;
    (void)max_nprim; (void)max_L; (void)precision;
    return nullptr;
#endif
}

scf_engine *scf_engine_create(int op_kind, double omega,
                                  int max_nprim, int max_L, double precision) {
    bool ok = false;
    Operator op = op_for_kind(op_kind, &ok);
    if (!ok) return nullptr;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        Engine eng(op, max_nprim, max_L, 0, precision);
        if (op_needs_scalar_param(op_kind)) {
            // Scalar attenuation/decay parameter: erf/erfc omega, or stg/yukawa zeta.
            eng.set_params(omega);
        }
        auto *out = new (std::nothrow) scf_engine{std::move(eng)};
        return out;
    } catch (...) {
        return nullptr;
    }
}

scf_engine *scf_engine_create_deriv(int op_kind, double omega,
                                        int max_nprim, int max_L, double precision) {
#if LIBINT2_MAX_DERIV_ORDER >= 1
    bool ok = false;
    Operator op = op_for_kind(op_kind, &ok);
    if (!ok) return nullptr;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        Engine eng(op, max_nprim, max_L, 1, precision);
        if (op_needs_scalar_param(op_kind)) {
            eng.set_params(omega);
        }
        auto *out = new (std::nothrow) scf_engine{std::move(eng)};
        return out;
    } catch (...) {
        return nullptr;
    }
#else
    return nullptr;
#endif
}

void scf_engine_destroy(scf_engine *eng) {
    delete eng;
}

int scf_engine_set_point_charges(scf_engine *eng,
                                   const scf_atom *atoms, int natoms) {
    try {
        std::vector<std::pair<double, std::array<double, 3>>> q(natoms);
        for (int a = 0; a < natoms; ++a) {
            q[a].first = static_cast<double>(atoms[a].Z);
            q[a].second = {atoms[a].x, atoms[a].y, atoms[a].z};
        }
        eng->engine.set_params(q);
        return SCF_OK;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

/* Compute functions: libint2's Engine::compute can throw (std::bad_alloc under
 * memory pressure, or invalid engine/shell combinations). A C++ exception must
 * never unwind across the C ABI into Rust (undefined behavior), so every
 * compute path catches and returns SCF_EINTERNAL. */

int scf_compute_1e_block(scf_engine *eng, const scf_basis *bs,
                           int sh1, int sh2, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
  try {
    const auto &shells = bs->bs;
    eng->engine.compute(shells[sh1], shells[sh2]);
    const auto &result = eng->engine.results();
    int n = bs->nfunc[sh1] * bs->nfunc[sh2];
    if (result[0] == nullptr) {
        // All zero.
        for (int i = 0; i < n; ++i) out[i] = 0.0;
    } else {
        for (int i = 0; i < n; ++i) out[i] = result[0][i];
    }
    return n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
}

/* Same as scf_compute_1e_block, but with shell sh2 translated by `shift`
 * (Bohr): computes <sh1 | op | sh2(r - shift)>, the lattice-image block a
 * periodic lattice sum needs, without building an image basis. The shell is
 * COPIED and Shell::move()d, so the immutable scf_basis (and the per-engine
 * ShellPair cache keyed on it, which only the quartet path reads) is never
 * touched. Shell::move changes only the origin -- contraction coefficients
 * and max_ln_coeff are copied verbatim -- so shift = {0,0,0} is bitwise
 * identical to scf_compute_1e_block. Nuclear-type operators keep whatever
 * point charges the engine holds (the caller places image charges).
 * Returns n1*n2, SCF_EINVAL on null pointers / out-of-range shells / a
 * non-finite shift, or SCF_EINTERNAL on any libint2 exception. */
int scf_compute_1e_block_shifted(scf_engine *eng, const scf_basis *bs,
                                   int sh1, int sh2, const double *shift,
                                   double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
    if (!eng || !bs || !shift || !out) return SCF_EINVAL;
    const int nsh = static_cast<int>(bs->bs.size());
    if (sh1 < 0 || sh1 >= nsh || sh2 < 0 || sh2 >= nsh) return SCF_EINVAL;
    if (!std::isfinite(shift[0]) || !std::isfinite(shift[1]) ||
        !std::isfinite(shift[2])) {
        return SCF_EINVAL;
    }
    try {
        const auto &shells = bs->bs;
        Shell moved = shells[sh2];
        moved.move({moved.O[0] + shift[0], moved.O[1] + shift[1],
                    moved.O[2] + shift[2]});
        eng->engine.compute(shells[sh1], moved);
        const auto &result = eng->engine.results();
        int n = bs->nfunc[sh1] * bs->nfunc[sh2];
        if (result[0] == nullptr) {
            for (int i = 0; i < n; ++i) out[i] = 0.0;
        } else {
            for (int i = 0; i < n; ++i) out[i] = result[0][i];
        }
        return n;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "scf_compute_1e_block_shifted: %s\n", ex.what());
        return SCF_EINTERNAL;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

// Reproduces libint2's Engine::set_precision formula (engine.h) from the
// public Engine::precision() accessor, since ln_precision_ itself has no
// public getter. MUST stay byte-identical to that formula: it is what makes
// a cached ShellPair's ln_prec compare equal (not just close) to the
// target_shellpair_ln_precision libint2 computes internally for the
// nullptr,nullptr path (engine.impl.h, Engine::compute2), which is the whole
// basis for claiming the cached and uncached paths compute the same thing.
static inline double ln_precision_of(const Engine &engine) {
    const double prec = engine.precision();
    if (prec > 0.0) {
        return std::log(prec);
    }
    return std::numeric_limits<double>::lowest();
}

// Looks up the compute2 function pointer for `engine`'s current
// (operator, braket, deriv_order) via the SAME public dispatch table
// Engine::compute()'s 4-shell overload uses internally (engine.impl.h lines
// ~146-163), but exposes the spbra/spket parameters that overload hardcodes
// to nullptr. All symbols used here (Engine::oper(), Engine::braket(),
// Engine::deriv_order(), Engine::compute2_ptrs(), Engine::compute2_ptr_type,
// libint2::nbrakets_2body, libint2::nderivorders_2body, Operator::
// first_2body_oper, BraKet::first_2body_braket) are public libint2 API --
// this is not a private-member reach-around, it is the identical arithmetic
// Engine::compute() performs, made externally callable so we can pass real
// ShellPair pointers instead of null ones.
static inline Engine::compute2_ptr_type quartet_compute_ptr(const Engine &engine) {
    // Signed arithmetic throughout (matches the *intent* of engine.impl.h's
    // own `Engine::compute`, which computes this same index as `auto` --
    // deduced size_t there only because it mixes with the size_t constants
    // below, making its own `compute_ptr_idx >= 0` assert vacuously true;
    // done in `long` here so the not-a-2-body-operator guard below is a real
    // check rather than dead code).
    const long oper_off = static_cast<long>(engine.oper()) -
                         static_cast<long>(Operator::first_2body_oper);
    const long braket_off = static_cast<long>(engine.braket()) -
                           static_cast<long>(BraKet::first_2body_braket);
    const long compute_ptr_idx =
        (oper_off * static_cast<long>(libint2::nbrakets_2body) + braket_off) *
            static_cast<long>(libint2::nderivorders_2body) +
        static_cast<long>(engine.deriv_order());
    const auto &ptrs = engine.compute2_ptrs();
    if (compute_ptr_idx < 0 ||
        static_cast<size_t>(compute_ptr_idx) >= ptrs.size()) {
        return nullptr;
    }
    return ptrs[static_cast<size_t>(compute_ptr_idx)];
}

// Compute (sh1 sh2|sh3 sh4) into the engine's own result buffer and return
// it (nullptr when libint2 screened the quartet). Throws on a libint2 error;
// the extern "C" wrappers below catch.
static const double *compute_eri_quartet_raw(scf_engine *eng, const scf_basis *bs,
                                             int sh1, int sh2, int sh3, int sh4) {
    const auto &shells = bs->bs;
    Engine &engine = eng->engine;

    // Try the cached-ShellPair fast path first. Falls through to the
    // uncached libint2 default (compute(), which passes nullptr,nullptr and
    // re-runs ShellPair::init on every call) whenever: the cache is disabled
    // (FERRIC_SHELLPAIR_CACHE=0), or this engine's operator/braket/deriv
    // combination has no entry in compute2_ptrs() (e.g. an operator variant
    // outside the standard 2-body dispatch table -- defensive only, every
    // op_kind scf_engine_create supports is a standard 2-body operator).
    auto compute_ptr = quartet_compute_ptr(engine);
    const ShellPair *spbra = nullptr;
    const ShellPair *spket = nullptr;
    if (compute_ptr != nullptr) {
        const double ln_prec = ln_precision_of(engine);
        const auto screening_method = engine.screening_method();
        spbra = eng->shellpair_cache.get(bs, sh1, sh2, ln_prec, screening_method);
        if (spbra != nullptr) {
            spket = eng->shellpair_cache.get(bs, sh3, sh4, ln_prec, screening_method);
        }
    }

    if (compute_ptr != nullptr && spbra != nullptr && spket != nullptr) {
        (engine.*compute_ptr)(shells[sh1], shells[sh2], shells[sh3], shells[sh4],
                              spbra, spket);
    } else {
        engine.compute(shells[sh1], shells[sh2], shells[sh3], shells[sh4]);
    }
    return engine.results()[0];
}

int scf_compute_eri_quartet(scf_engine *eng, const scf_basis *bs,
                              int sh1, int sh2, int sh3, int sh4, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
  try {
    const double *result = compute_eri_quartet_raw(eng, bs, sh1, sh2, sh3, sh4);
    if (result == nullptr) {
        return 0;  // libint screened the quartet (all zero).
    }
    int n = bs->nfunc[sh1] * bs->nfunc[sh2] * bs->nfunc[sh3] * bs->nfunc[sh4];
    for (int i = 0; i < n; ++i) out[i] = result[i];
    return n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
}

int scf_compute_eri_quartet_view(scf_engine *eng, const scf_basis *bs,
                                 int sh1, int sh2, int sh3, int sh4,
                                 const double **out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
    if (out == nullptr) {
        return SCF_EINVAL;
    }
    *out = nullptr;
  try {
    const double *result = compute_eri_quartet_raw(eng, bs, sh1, sh2, sh3, sh4);
    if (result == nullptr) {
        return 0;  // libint screened the quartet (all zero).
    }
    *out = result;
    return bs->nfunc[sh1] * bs->nfunc[sh2] * bs->nfunc[sh3] * bs->nfunc[sh4];
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
}

int scf_engine_shell_pair_screen(const scf_engine *eng, double *ln_prec, int *method) {
    if (!eng || !ln_prec || !method) return SCF_EINVAL;
    if (static_cast<int>(eng->engine.oper()) <
        static_cast<int>(Operator::first_2body_oper)) {
        return SCF_EINVAL;
    }
    *ln_prec = ln_precision_of(eng->engine);
    *method = static_cast<int>(eng->engine.screening_method());
    return SCF_OK;
}

int scf_basis_empty_shell_pairs(const scf_basis *bs, double ln_prec, int method,
                                unsigned char *empty) {
    if (!bs || !empty) return SCF_EINVAL;
    const auto m = static_cast<libint2::ScreeningMethod>(method);
    // The two methods ShellPair::init takes without a Schwarz evaluator, and
    // the only ones a compute() call without precomputed pair data accepts.
    if (m != libint2::ScreeningMethod::Original &&
        m != libint2::ScreeningMethod::Conservative) {
        return SCF_EINVAL;
    }
  try {
    ShellPair pair;
    const size_t nsh = bs->bs.size();
    size_t k = 0;
    for (size_t i = 0; i < nsh; ++i) {
        for (size_t j = 0; j <= i; ++j, ++k) {
            // libint2 may build the pair in either order (it swaps by angular
            // momentum) and the last bit of ln_scr depends on the order, so a
            // pair counts as empty only if both orders are.
            pair.init(bs->bs[i], bs->bs[j], ln_prec, m);
            bool none = pair.primpairs.empty();
            if (none) {
                pair.init(bs->bs[j], bs->bs[i], ln_prec, m);
                none = pair.primpairs.empty();
            }
            empty[k] = none ? 1 : 0;
        }
    }
    return SCF_OK;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
}

void scf_engine_set_shellpair_cache_enabled(scf_engine *eng, int enabled) {
    eng->shellpair_cache.set_enabled(enabled != 0);
}

int scf_engine_shellpair_cache_enabled(const scf_engine *eng) {
    // check_env_once() is non-const (lazily latches the env-var read), so
    // mirror its logic read-only here rather than const_cast: if the env
    // check hasn't happened yet, report what it WOULD report (this getter is
    // test/diagnostic-only, never on the hot compute path).
    if (eng->shellpair_cache.env_checked) {
        return eng->shellpair_cache.enabled ? 1 : 0;
    }
    const char *v = ferric_getenv("FERRIC_SHELLPAIR_CACHE");
    if (v && (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 ||
              std::strcmp(v, "false") == 0 || std::strcmp(v, "OFF") == 0 ||
              std::strcmp(v, "FALSE") == 0)) {
        return 0;
    }
    return 1;
}

int scf_compute_schwarz(scf_engine *eng, const scf_basis *bs, double *qmat) {
    FERRIC_TERF_HOOK_SCOPE(eng);
  try {
    const int nsh = static_cast<int>(bs->bs.size());
    for (int i = 0; i < nsh; ++i) {
        for (int j = 0; j <= i; ++j) {
            int n1 = bs->nfunc[i];
            int n2 = bs->nfunc[j];
            // Compute (ij|ij).
            eng->engine.compute(bs->bs[i], bs->bs[j], bs->bs[i], bs->bs[j]);
            const auto &r = eng->engine.results();
            double maxv = 0.0;
            if (r[0] != nullptr) {
                // Self-contracted entries: indices a,b in [0, n1)x[0, n2).
                // The full (ab|ab) magnitude is |result[a*n2+b, a*n2+b]|.
                for (int a = 0; a < n1; ++a) {
                    for (int b = 0; b < n2; ++b) {
                        int idx = ((a * n2 + b) * n1 + a) * n2 + b;
                        double v = std::fabs(r[0][idx]);
                        if (v > maxv) maxv = v;
                    }
                }
            }
            double q = std::sqrt(maxv);
            qmat[i * nsh + j] = q;
            qmat[j * nsh + i] = q;
        }
    }
    return SCF_OK;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
}

int scf_compute_1e_deriv_block(scf_engine *eng, const scf_basis *bs,
                                 int sh1, int sh2, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_MAX_DERIV_ORDER >= 1
  try {
    const auto &shells = bs->bs;
    eng->engine.compute(shells[sh1], shells[sh2]);
    const auto &result = eng->engine.results();
    int n = bs->nfunc[sh1] * bs->nfunc[sh2];
    // For overlap/kinetic: 2 centers × 3 coords = 6 derivative blocks
    // For nuclear: 2 shell centers + natoms nuclear centers = 3*(2+natoms) blocks
    int nderiv = static_cast<int>(result.size());
    if (result[0] == nullptr) {
        for (int i = 0; i < nderiv * n; ++i) out[i] = 0.0;
        return 0;
    }
    for (int d = 0; d < nderiv; ++d) {
        const double *src = result[d];
        double *dst = out + d * n;
        if (src) {
            for (int i = 0; i < n; ++i) dst[i] = src[i];
        } else {
            for (int i = 0; i < n; ++i) dst[i] = 0.0;
        }
    }
    return nderiv * n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)bs; (void)sh1; (void)sh2; (void)out;
    return 0;
#endif
}

/* scf_compute_1e_deriv_block with shell sh2 translated by `shift` (Bohr):
 * first derivatives of <sh1 | op | sh2(r - shift)> with respect to the two
 * shell centres (the lattice-image block of a periodic 1e gradient). Shells
 * are COPIED and Shell::move()d (origin only), so shift = {0,0,0} is bitwise
 * identical to scf_compute_1e_deriv_block and the immutable scf_basis is never
 * touched. `out_len` is the caller's buffer capacity in doubles: libint2's
 * derivative count (6 for overlap/kinetic, 3*(2+ncharges) for nuclear) times
 * n1*n2 must fit, else SCF_EINVAL before anything is written (the 1e deriv
 * sizing rule of the 2026-07-06 audit, enforced here instead of assumed).
 * Returns nderiv*n1*n2, 0 if libint2 screened the pair (zeros written),
 * SCF_EINVAL on a null pointer / out-of-range shell / non-finite shift /
 * short buffer, SCF_EINTERNAL on any libint2 exception. */
int scf_compute_1e_deriv_block_shifted(scf_engine *eng, const scf_basis *bs,
                                         int sh1, int sh2, const double *shift,
                                         double *out, int out_len) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_MAX_DERIV_ORDER >= 1
    if (!eng || !bs || !shift || !out || out_len < 0) return SCF_EINVAL;
    const int nsh = static_cast<int>(bs->bs.size());
    if (sh1 < 0 || sh1 >= nsh || sh2 < 0 || sh2 >= nsh) return SCF_EINVAL;
    if (!std::isfinite(shift[0]) || !std::isfinite(shift[1]) ||
        !std::isfinite(shift[2])) {
        return SCF_EINVAL;
    }
    try {
        const auto &shells = bs->bs;
        Shell moved = shells[sh2];
        moved.move({moved.O[0] + shift[0], moved.O[1] + shift[1],
                    moved.O[2] + shift[2]});
        eng->engine.compute(shells[sh1], moved);
        const auto &result = eng->engine.results();
        const int n = bs->nfunc[sh1] * bs->nfunc[sh2];
        const int nderiv = static_cast<int>(result.size());
        if (static_cast<long long>(nderiv) * n > static_cast<long long>(out_len))
            return SCF_EINVAL;
        if (nderiv == 0 || result[0] == nullptr) {
            for (int i = 0; i < nderiv * n; ++i) out[i] = 0.0;
            return 0;
        }
        for (int d = 0; d < nderiv; ++d) {
            const double *src = result[d];
            double *dst = out + d * n;
            if (src) {
                for (int i = 0; i < n; ++i) dst[i] = src[i];
            } else {
                for (int i = 0; i < n; ++i) dst[i] = 0.0;
            }
        }
        return nderiv * n;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "scf_compute_1e_deriv_block_shifted: %s\n", ex.what());
        return SCF_EINTERNAL;
    } catch (...) {
        return SCF_EINTERNAL;
    }
#else
    (void)eng; (void)bs; (void)sh1; (void)sh2; (void)shift; (void)out; (void)out_len;
    return SCF_EINTERNAL;
#endif
}

int scf_compute_eri_deriv_quartet(scf_engine *eng, const scf_basis *bs,
                                    int sh1, int sh2, int sh3, int sh4, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_MAX_DERIV_ORDER >= 1
  try {
    const auto &shells = bs->bs;
    eng->engine.compute(shells[sh1], shells[sh2], shells[sh3], shells[sh4]);
    const auto &result = eng->engine.results();
    int n = bs->nfunc[sh1] * bs->nfunc[sh2] * bs->nfunc[sh3] * bs->nfunc[sh4];
    // 4 centers × 3 coords = 12 derivative blocks
    int nderiv = 12;
    if (result[0] == nullptr) {
        return 0;
    }
    for (int d = 0; d < nderiv; ++d) {
        const double *src = result[d];
        double *dst = out + d * n;
        if (src) {
            for (int i = 0; i < n; ++i) dst[i] = src[i];
        } else {
            for (int i = 0; i < n; ++i) dst[i] = 0.0;
        }
    }
    return nderiv * n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)bs; (void)sh1; (void)sh2; (void)sh3; (void)sh4; (void)out;
    return 0;
#endif
}

/* --- Second derivative integrals --- *
 *
 * Result ordering (libint2 2.13, verified in the headers, not assumed):
 * with ncoord differentiable coordinates (coordinate = 3*centre + xyz), the
 * engine returns the ncoord*(ncoord+1)/2 unique (i <= j) blocks in row-major
 * upper-triangle order, index(i,j) = i*(2*ncoord - i - 1)/2 + j:
 *   - engine.impl.h `upper_triangle_index_ord` (the lambda in Engine::compute1,
 *     deriv_order_ case 2), used to place every 1e nuclear block, including
 *     the operator-centre blocks rebuilt by translational invariance;
 *   - deriv_map.h `generate_multi_index_lookup` (combinations with repetition,
 *     its comment tabulates 6 coordinates: combos[13] = (2,4)), which maps the
 *     4-centre ERI blocks back to the caller's shell order after libint2's
 *     internal canonical permutation (engine.impl.h, Engine::compute2,
 *     `DerivMapGenerator::instance`).
 * The Rust twin is `ferric_integrals::engine::deriv2_pair_index`. */

int scf_libint_max_deriv_order(void) {
#ifdef LIBINT2_MAX_DERIV_ORDER
    return LIBINT2_MAX_DERIV_ORDER;
#else
    return 0;
#endif
}

/* Each SCF_AM_* expands to its libint2_params.h macro, or -1 when that
 * libint2 build does not define it (class not generated, or derivative order
 * above LIBINT2_MAX_DERIV_ORDER). Pure compile-time constants: cannot throw. */
#ifdef LIBINT2_MAX_AM_eri
#define SCF_AM_ERI0 LIBINT2_MAX_AM_eri
#else
#define SCF_AM_ERI0 (-1)
#endif
#ifdef LIBINT2_MAX_AM_eri1
#define SCF_AM_ERI1 LIBINT2_MAX_AM_eri1
#else
#define SCF_AM_ERI1 (-1)
#endif
#ifdef LIBINT2_MAX_AM_eri2
#define SCF_AM_ERI2 LIBINT2_MAX_AM_eri2
#else
#define SCF_AM_ERI2 (-1)
#endif
#ifdef LIBINT2_MAX_AM_3eri
#define SCF_AM_3ERI0 LIBINT2_MAX_AM_3eri
#else
#define SCF_AM_3ERI0 (-1)
#endif
#ifdef LIBINT2_MAX_AM_3eri1
#define SCF_AM_3ERI1 LIBINT2_MAX_AM_3eri1
#else
#define SCF_AM_3ERI1 (-1)
#endif
#ifdef LIBINT2_MAX_AM_3eri2
#define SCF_AM_3ERI2 LIBINT2_MAX_AM_3eri2
#else
#define SCF_AM_3ERI2 (-1)
#endif
#ifdef LIBINT2_MAX_AM_2eri
#define SCF_AM_2ERI0 LIBINT2_MAX_AM_2eri
#else
#define SCF_AM_2ERI0 (-1)
#endif
#ifdef LIBINT2_MAX_AM_2eri1
#define SCF_AM_2ERI1 LIBINT2_MAX_AM_2eri1
#else
#define SCF_AM_2ERI1 (-1)
#endif
#ifdef LIBINT2_MAX_AM_2eri2
#define SCF_AM_2ERI2 LIBINT2_MAX_AM_2eri2
#else
#define SCF_AM_2ERI2 (-1)
#endif
#ifdef LIBINT2_MAX_AM_overlap
#define SCF_AM_1B0 LIBINT2_MAX_AM_overlap
#else
#define SCF_AM_1B0 (-1)
#endif
#ifdef LIBINT2_MAX_AM_overlap1
#define SCF_AM_1B1 LIBINT2_MAX_AM_overlap1
#else
#define SCF_AM_1B1 (-1)
#endif
#ifdef LIBINT2_MAX_AM_overlap2
#define SCF_AM_1B2 LIBINT2_MAX_AM_overlap2
#else
#define SCF_AM_1B2 (-1)
#endif

/* A class whose task libint2 did not generate (LIBINT2_TASK_EXISTS_<task>
 * defined as 0) has no build functions of its own: an engine for it falls
 * back to libint2's "default" task and the first compute ASSERTS ("null build
 * function ptr"), e.g. conda-forge's win-64 2.13.1, which has no 4-centre
 * second derivatives. Report such a class as absent (-1) even if its MAX_AM
 * macro happens to be defined. */
#if defined(LIBINT2_TASK_EXISTS_4eri) && !LIBINT2_TASK_EXISTS_4eri
#undef SCF_AM_ERI0
#define SCF_AM_ERI0 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_4eri1) && !LIBINT2_TASK_EXISTS_4eri1
#undef SCF_AM_ERI1
#define SCF_AM_ERI1 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_4eri2) && !LIBINT2_TASK_EXISTS_4eri2
#undef SCF_AM_ERI2
#define SCF_AM_ERI2 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_3eri) && !LIBINT2_TASK_EXISTS_3eri
#undef SCF_AM_3ERI0
#define SCF_AM_3ERI0 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_3eri1) && !LIBINT2_TASK_EXISTS_3eri1
#undef SCF_AM_3ERI1
#define SCF_AM_3ERI1 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_3eri2) && !LIBINT2_TASK_EXISTS_3eri2
#undef SCF_AM_3ERI2
#define SCF_AM_3ERI2 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_2eri) && !LIBINT2_TASK_EXISTS_2eri
#undef SCF_AM_2ERI0
#define SCF_AM_2ERI0 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_2eri1) && !LIBINT2_TASK_EXISTS_2eri1
#undef SCF_AM_2ERI1
#define SCF_AM_2ERI1 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_2eri2) && !LIBINT2_TASK_EXISTS_2eri2
#undef SCF_AM_2ERI2
#define SCF_AM_2ERI2 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_2overlap) && !LIBINT2_TASK_EXISTS_2overlap
#undef SCF_AM_1B0
#define SCF_AM_1B0 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_2overlap1) && !LIBINT2_TASK_EXISTS_2overlap1
#undef SCF_AM_1B1
#define SCF_AM_1B1 (-1)
#endif
#if defined(LIBINT2_TASK_EXISTS_2overlap2) && !LIBINT2_TASK_EXISTS_2overlap2
#undef SCF_AM_1B2
#define SCF_AM_1B2 (-1)
#endif

/* libint2's default-class limit per derivative order: the ket (non-auxiliary)
 * shells of a centre-dependent 3- or 2-centre class are generated only up to
 * it (see the FERRIC_TERF_3ERI_UNIFORM_MAX_AM note further down). */
#ifdef LIBINT2_MAX_AM_default
#define SCF_AM_DEFAULT0 LIBINT2_MAX_AM_default
#else
#define SCF_AM_DEFAULT0 (-1)
#endif
#ifdef LIBINT2_MAX_AM_default1
#define SCF_AM_DEFAULT1 LIBINT2_MAX_AM_default1
#else
#define SCF_AM_DEFAULT1 (-1)
#endif
#ifdef LIBINT2_MAX_AM_default2
#define SCF_AM_DEFAULT2 LIBINT2_MAX_AM_default2
#else
#define SCF_AM_DEFAULT2 (-1)
#endif
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri) && LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri
#define SCF_AM_3ERIK0 (SCF_AM_3ERI0 < 0 ? -1 : SCF_AM_DEFAULT0)
#else
#define SCF_AM_3ERIK0 SCF_AM_3ERI0
#endif
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri1) && LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri1
#define SCF_AM_3ERIK1 (SCF_AM_3ERI1 < 0 ? -1 : SCF_AM_DEFAULT1)
#else
#define SCF_AM_3ERIK1 SCF_AM_3ERI1
#endif
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri2) && LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri2
#define SCF_AM_3ERIK2 (SCF_AM_3ERI2 < 0 ? -1 : SCF_AM_DEFAULT2)
#else
#define SCF_AM_3ERIK2 SCF_AM_3ERI2
#endif
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri) && LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri
#define SCF_AM_2ERIK0 (SCF_AM_2ERI0 < 0 ? -1 : SCF_AM_DEFAULT0)
#else
#define SCF_AM_2ERIK0 SCF_AM_2ERI0
#endif
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri1) && LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri1
#define SCF_AM_2ERIK1 (SCF_AM_2ERI1 < 0 ? -1 : SCF_AM_DEFAULT1)
#else
#define SCF_AM_2ERIK1 SCF_AM_2ERI1
#endif
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri2) && LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri2
#define SCF_AM_2ERIK2 (SCF_AM_2ERI2 < 0 ? -1 : SCF_AM_DEFAULT2)
#else
#define SCF_AM_2ERIK2 SCF_AM_2ERI2
#endif

/* cls 0..3 are the public classes (ferric_integrals::LIBINT_AM_CLASSES:
 * eri, eri3, eri2, onebody; for eri3/eri2 the limit of the bra = auxiliary
 * shell). cls 4 and 5 are the KET shells of eri3 (the two orbital shells) and
 * eri2: the same limit unless the class is centre-dependent, then libint2's
 * default-class limit. Rust: ferric_integrals::capability. */
int scf_libint_max_am(int cls, int deriv) {
    static const int table[6][3] = {
        {SCF_AM_ERI0, SCF_AM_ERI1, SCF_AM_ERI2},
        {SCF_AM_3ERI0, SCF_AM_3ERI1, SCF_AM_3ERI2},
        {SCF_AM_2ERI0, SCF_AM_2ERI1, SCF_AM_2ERI2},
        {SCF_AM_1B0, SCF_AM_1B1, SCF_AM_1B2},
        {SCF_AM_3ERIK0, SCF_AM_3ERIK1, SCF_AM_3ERIK2},
        {SCF_AM_2ERIK0, SCF_AM_2ERIK1, SCF_AM_2ERIK2},
    };
    if (cls < 0 || cls > 5 || deriv < 0 || deriv > 2) return -1;
    return table[cls][deriv];
}

/* The very macros engine.impl.h asserts under (2.7.2: ERI3_PURE_SH; 2.13:
 * LIBINT_ERI3_PURE_SH), and the generator's own record in libint2_params.h. */
int scf_libint_spherical_aux_only(int cls) {
    switch (cls) {
#if defined(ERI3_PURE_SH) || defined(LIBINT_ERI3_PURE_SH) || defined(LIBINT2_ERI3_PURE_SH)
        case 1: return 1;
#endif
#if defined(ERI2_PURE_SH) || defined(LIBINT_ERI2_PURE_SH) || defined(LIBINT2_ERI2_PURE_SH)
        case 2: return 1;
#endif
        default: return 0;
    }
}

int scf_libint_g12_max_am(void) {
#if defined(LIBINT2_SUPPORT_G12) && defined(LIBINT2_MAX_AM_R12kG12)
    return LIBINT2_MAX_AM_R12kG12;
#else
    return -1;
#endif
}

scf_engine *scf_engine_create_deriv2(int op_kind, double omega,
                                       int max_nprim, int max_L, double precision) {
#if LIBINT2_MAX_DERIV_ORDER >= 2
    bool ok = false;
    Operator op = op_for_kind(op_kind, &ok);
    if (!ok) return nullptr;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        Engine eng(op, max_nprim, max_L, 2, precision);
        if (op_needs_scalar_param(op_kind)) {
            eng.set_params(omega);
        }
        auto *out = new (std::nothrow) scf_engine{std::move(eng)};
        return out;
    } catch (...) {
        return nullptr;
    }
#else
    (void)op_kind; (void)omega; (void)max_nprim; (void)max_L; (void)precision;
    return nullptr;
#endif
}

int scf_compute_1e_deriv2_block(scf_engine *eng, const scf_basis *bs,
                                  int sh1, int sh2, double *out, int out_len) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_MAX_DERIV_ORDER >= 2
  try {
    if (eng->engine.deriv_order() != 2) return SCF_EINVAL;
    const auto &shells = bs->bs;
    eng->engine.compute(shells[sh1], shells[sh2]);
    const auto &result = eng->engine.results();
    const long n = static_cast<long>(bs->nfunc[sh1]) * bs->nfunc[sh2];
    const long nderiv = static_cast<long>(result.size());
    // nderiv must be a triangular number ncoord*(ncoord+1)/2 with ncoord a
    // multiple of 3 (whole centres); anything else means the result layout is
    // not the one documented above.
    long ncoord = 0;
    while (ncoord * (ncoord + 1) / 2 < nderiv) ++ncoord;
    if (ncoord * (ncoord + 1) / 2 != nderiv || ncoord % 3 != 0 || ncoord < 6) {
        return SCF_EINTERNAL;
    }
    if (nderiv * n > static_cast<long>(out_len)) return SCF_EINVAL;
    for (long d = 0; d < nderiv; ++d) {
        const double *src = result[d];
        double *dst = out + d * n;
        if (src) {
            for (long i = 0; i < n; ++i) dst[i] = src[i];
        } else {
            for (long i = 0; i < n; ++i) dst[i] = 0.0;
        }
    }
    return static_cast<int>(nderiv * n);
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)bs; (void)sh1; (void)sh2; (void)out; (void)out_len;
    return SCF_EUNSUPPORTED;
#endif
}

int scf_compute_eri_deriv2_quartet(scf_engine *eng, const scf_basis *bs,
                                     int sh1, int sh2, int sh3, int sh4,
                                     double *out, int out_len) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_MAX_DERIV_ORDER >= 2
  try {
    if (eng->engine.deriv_order() != 2) return SCF_EINVAL;
    const auto &shells = bs->bs;
    eng->engine.compute(shells[sh1], shells[sh2], shells[sh3], shells[sh4]);
    const auto &result = eng->engine.results();
    const long n = static_cast<long>(bs->nfunc[sh1]) * bs->nfunc[sh2] *
                   bs->nfunc[sh3] * bs->nfunc[sh4];
    // 4 centres x 3 coords = 12 coordinates -> 12*13/2 = 78 unique blocks.
    const long nderiv = 78;
    if (static_cast<long>(result.size()) != nderiv) return SCF_EINTERNAL;
    if (result[0] == nullptr) {
        return 0;
    }
    if (nderiv * n > static_cast<long>(out_len)) return SCF_EINVAL;
    for (long d = 0; d < nderiv; ++d) {
        const double *src = result[d];
        double *dst = out + d * n;
        if (src) {
            for (long i = 0; i < n; ++i) dst[i] = src[i];
        } else {
            for (long i = 0; i < n; ++i) dst[i] = 0.0;
        }
    }
    return static_cast<int>(nderiv * n);
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)bs; (void)sh1; (void)sh2; (void)sh3; (void)sh4;
    (void)out; (void)out_len;
    return SCF_EUNSUPPORTED;
#endif
}

/* --- Electric dipole integrals via emultipole1 --- */

int scf_compute_dipole(const scf_basis *bs, const double *origin,
                         int nbas, double *out) {
    try {
        // Zero output: 3 matrices of size nbas*nbas
        int total = 3 * nbas * nbas;
        for (int i = 0; i < total; ++i) out[i] = 0.0;

        // Create emultipole1 engine: results are [overlap, x, y, z]
        Engine eng(Operator::emultipole1, bs->max_nprim, bs->max_L, 0, 1e-14);
        std::array<double, 3> orig{origin[0], origin[1], origin[2]};
        eng.set_params(orig);

        const int nsh = static_cast<int>(bs->bs.size());
        // Compute shell offsets
        std::vector<int> sh_off(nsh + 1, 0);
        for (int s = 0; s < nsh; ++s) sh_off[s + 1] = sh_off[s] + bs->nfunc[s];

        double *ox = out;
        double *oy = out + nbas * nbas;
        double *oz = out + 2 * nbas * nbas;

        for (int s1 = 0; s1 < nsh; ++s1) {
            for (int s2 = 0; s2 <= s1; ++s2) {
                eng.compute(bs->bs[s1], bs->bs[s2]);
                const auto &result = eng.results();
                int n1 = bs->nfunc[s1];
                int n2 = bs->nfunc[s2];
                int o1 = sh_off[s1];
                int o2 = sh_off[s2];
                // result[0] = overlap, result[1] = x, result[2] = y, result[3] = z
                for (int c = 0; c < 3; ++c) {
                    double *mat = (c == 0) ? ox : (c == 1) ? oy : oz;
                    const double *src = result[c + 1];
                    if (src == nullptr) continue;
                    for (int i = 0; i < n1; ++i) {
                        for (int j = 0; j < n2; ++j) {
                            double v = src[i * n2 + j];
                            mat[(o1 + i) * nbas + (o2 + j)] = v;
                            mat[(o2 + j) * nbas + (o1 + i)] = v;
                        }
                    }
                }
            }
        }
        return total;
    } catch (...) {
        return -1;
    }
}

/* --- Cartesian second-moment integrals via emultipole2 --- */

int scf_compute_second_moment(const scf_basis *bs, const double *origin,
                              int nbas, double *out) {
    try {
        // Zero output: 6 matrices (xx, xy, xz, yy, yz, zz) of size nbas*nbas
        int total = 6 * nbas * nbas;
        for (int i = 0; i < total; ++i) out[i] = 0.0;

        // emultipole2 results: [overlap, x, y, z, xx, xy, xz, yy, yz, zz]
        Engine eng(Operator::emultipole2, bs->max_nprim, bs->max_L, 0, 1e-14);
        std::array<double, 3> orig{origin[0], origin[1], origin[2]};
        eng.set_params(orig);

        const int nsh = static_cast<int>(bs->bs.size());
        std::vector<int> sh_off(nsh + 1, 0);
        for (int s = 0; s < nsh; ++s) sh_off[s + 1] = sh_off[s] + bs->nfunc[s];

        for (int s1 = 0; s1 < nsh; ++s1) {
            for (int s2 = 0; s2 <= s1; ++s2) {
                eng.compute(bs->bs[s1], bs->bs[s2]);
                const auto &result = eng.results();
                int n1 = bs->nfunc[s1];
                int n2 = bs->nfunc[s2];
                int o1 = sh_off[s1];
                int o2 = sh_off[s2];
                for (int c = 0; c < 6; ++c) {
                    double *mat = out + c * nbas * nbas;
                    const double *src = result[c + 4];
                    if (src == nullptr) continue;
                    for (int i = 0; i < n1; ++i) {
                        for (int j = 0; j < n2; ++j) {
                            double v = src[i * n2 + j];
                            mat[(o1 + i) * nbas + (o2 + j)] = v;
                            mat[(o2 + j) * nbas + (o1 + i)] = v;
                        }
                    }
                }
            }
        }
        return total;
    } catch (...) {
        return -1;
    }
}

/* --- 3-center and 2-center ERI engines for density fitting / RI --- */

// The contraction length is set after the bra-ket: libint2 allocates
// max_nprim^rank primitive records, the constructor does so for rank 4, and
// `set` does not give them back.
scf_engine *scf_engine_create_3center(int op_kind, double omega,
                                          int max_nprim, int max_L, double precision) {
#if LIBINT2_SUPPORT_ERI3
    bool ok = false;
    Operator op = op_for_kind(op_kind, &ok);
    if (!ok) return nullptr;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        Engine eng(op, 1, max_L, 0, precision);
        eng.set(libint2::BraKet::xs_xx).set_max_nprim(max_nprim);
        if (op_needs_scalar_param(op_kind)) eng.set_params(omega);
        return new (std::nothrow) scf_engine{std::move(eng)};
    } catch (...) {
        return nullptr;
    }
#else
    (void)op_kind; (void)omega; (void)max_nprim; (void)max_L; (void)precision;
    return nullptr;
#endif
}

scf_engine *scf_engine_create_2center(int op_kind, double omega,
                                          int max_nprim, int max_L, double precision) {
#if LIBINT2_SUPPORT_ERI2
    bool ok = false;
    Operator op = op_for_kind(op_kind, &ok);
    if (!ok) return nullptr;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        Engine eng(op, 1, max_L, 0, precision);
        eng.set(libint2::BraKet::xs_xs).set_max_nprim(max_nprim);
        if (op_needs_scalar_param(op_kind)) eng.set_params(omega);
        return new (std::nothrow) scf_engine{std::move(eng)};
    } catch (...) {
        return nullptr;
    }
#else
    (void)op_kind; (void)omega; (void)max_nprim; (void)max_L; (void)precision;
    return nullptr;
#endif
}

int scf_compute_eri3(scf_engine *eng, const scf_basis *obs,
                       const scf_basis *dfbs,
                       int shP, int sh1, int sh2, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI3
  try {
    // BraKet::xs_xx rank=3: compute(aux_shell, obs_shell1, obs_shell2)
    eng->engine.compute(dfbs->bs[shP], obs->bs[sh1], obs->bs[sh2]);
    const auto &result = eng->engine.results();
    if (result[0] == nullptr) return 0;
    int nP = dfbs->nfunc[shP];
    int n1 = obs->nfunc[sh1];
    int n2 = obs->nfunc[sh2];
    int n = nP * n1 * n2;
    for (int i = 0; i < n; ++i) out[i] = result[0][i];
    return n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)obs; (void)dfbs; (void)shP; (void)sh1; (void)sh2; (void)out;
    return 0;
#endif
}

/* scf_compute_eri3 with each of the three shells translated:
 * (shP(r - sP) | sh1(r - s1) sh2(r - s2)), shifts = {sP, s1, s2} (9 doubles,
 * Bohr). The shells are COPIED and Shell::move()d (origin only; coefficients
 * and max_ln_coeff are copied verbatim), so all-zero shifts are bitwise
 * identical to scf_compute_eri3, and the immutable scf_basis objects are never
 * touched. The 3-centre path never reads the quartet ShellPair cache, so there
 * is no cache-invalidation hazard. The periodic lattice-sum primitive of
 * stage1-design.md §4 (Gaussian-nucleus SR attraction now, RS-GDF later).
 * Returns nP*n1*n2, 0 if libint2 screened the triplet, SCF_EINVAL on a null
 * pointer / out-of-range shell / non-finite shift, SCF_EINTERNAL on any
 * libint2 exception. */
int scf_compute_eri3_shifted(scf_engine *eng, const scf_basis *obs,
                               const scf_basis *dfbs,
                               int shP, int sh1, int sh2,
                               const double *shifts, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI3
    if (!eng || !obs || !dfbs || !shifts || !out) return SCF_EINVAL;
    const int nobs = static_cast<int>(obs->bs.size());
    const int ndf = static_cast<int>(dfbs->bs.size());
    if (shP < 0 || shP >= ndf || sh1 < 0 || sh1 >= nobs || sh2 < 0 || sh2 >= nobs)
        return SCF_EINVAL;
    for (int k = 0; k < 9; ++k) {
        if (!std::isfinite(shifts[k])) return SCF_EINVAL;
    }
    try {
        // Copy-assign into the engine's reusable slots (no steady-state heap
        // allocation; the same values as a fresh copy — see scf_engine).
        Shell &p = eng->eri3_shift_slots[0];
        Shell &a = eng->eri3_shift_slots[1];
        Shell &b = eng->eri3_shift_slots[2];
        p = dfbs->bs[shP];
        a = obs->bs[sh1];
        b = obs->bs[sh2];
        p.move({p.O[0] + shifts[0], p.O[1] + shifts[1], p.O[2] + shifts[2]});
        a.move({a.O[0] + shifts[3], a.O[1] + shifts[4], a.O[2] + shifts[5]});
        b.move({b.O[0] + shifts[6], b.O[1] + shifts[7], b.O[2] + shifts[8]});
        // BraKet::xs_xx rank=3: compute(aux_shell, obs_shell1, obs_shell2)
        eng->engine.compute(p, a, b);
        const auto &result = eng->engine.results();
        if (result[0] == nullptr) return 0;
        const int n = dfbs->nfunc[shP] * obs->nfunc[sh1] * obs->nfunc[sh2];
        for (int i = 0; i < n; ++i) out[i] = result[0][i];
        return n;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "scf_compute_eri3_shifted: %s\n", ex.what());
        return SCF_EINTERNAL;
    } catch (...) {
        return SCF_EINTERNAL;
    }
#else
    (void)eng; (void)obs; (void)dfbs; (void)shP; (void)sh1; (void)sh2;
    (void)shifts; (void)out;
    return SCF_EINTERNAL;
#endif
}

int scf_compute_eri2(scf_engine *eng, const scf_basis *dfbs,
                       int shP, int shQ, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI2
  try {
    // BraKet::xs_xs rank=2: compute(aux_shell_P, aux_shell_Q)
    eng->engine.compute(dfbs->bs[shP], dfbs->bs[shQ]);
    const auto &result = eng->engine.results();
    int n = dfbs->nfunc[shP] * dfbs->nfunc[shQ];
    if (result[0] == nullptr) {
        for (int i = 0; i < n; ++i) out[i] = 0.0;
    } else {
        for (int i = 0; i < n; ++i) out[i] = result[0][i];
    }
    return n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)dfbs; (void)shP; (void)shQ; (void)out;
    return 0;
#endif
}

/* scf_compute_eri2 with the ket shell translated: (shP | shQ(r - shiftQ)),
 * shiftQ = 3 doubles (Bohr). The shell is COPIED and Shell::move()d (origin
 * only; coefficients and max_ln_coeff copied verbatim), so a zero shift is
 * bitwise identical to scf_compute_eri2 and the immutable scf_basis is never
 * touched. The periodic aux-metric lattice sum of stage1-design.md §4
 * (sum_T (P_0 | Q_T) for RS-GDF). Like scf_compute_eri2 it always writes
 * nP*nQ values (zeros if libint2 screened the pair). Returns nP*nQ,
 * SCF_EINVAL on a null pointer / out-of-range shell / non-finite shift, or
 * SCF_EINTERNAL on any libint2 exception. */
int scf_compute_eri2_shifted(scf_engine *eng, const scf_basis *dfbs,
                               int shP, int shQ, const double *shiftQ,
                               double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI2
    if (!eng || !dfbs || !shiftQ || !out) return SCF_EINVAL;
    const int ndf = static_cast<int>(dfbs->bs.size());
    if (shP < 0 || shP >= ndf || shQ < 0 || shQ >= ndf) return SCF_EINVAL;
    if (!std::isfinite(shiftQ[0]) || !std::isfinite(shiftQ[1]) ||
        !std::isfinite(shiftQ[2])) {
        return SCF_EINVAL;
    }
    try {
        Shell q = dfbs->bs[shQ];
        q.move({q.O[0] + shiftQ[0], q.O[1] + shiftQ[1], q.O[2] + shiftQ[2]});
        // BraKet::xs_xs rank=2: compute(aux_shell_P, aux_shell_Q)
        eng->engine.compute(dfbs->bs[shP], q);
        const auto &result = eng->engine.results();
        const int n = dfbs->nfunc[shP] * dfbs->nfunc[shQ];
        if (result[0] == nullptr) {
            for (int i = 0; i < n; ++i) out[i] = 0.0;
        } else {
            for (int i = 0; i < n; ++i) out[i] = result[0][i];
        }
        return n;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "scf_compute_eri2_shifted: %s\n", ex.what());
        return SCF_EINTERNAL;
    } catch (...) {
        return SCF_EINTERNAL;
    }
#else
    (void)eng; (void)dfbs; (void)shP; (void)shQ; (void)shiftQ; (void)out;
    return SCF_EINTERNAL;
#endif
}

/* --- 3-center and 2-center ERI derivative engines --- */

scf_engine *scf_engine_create_3center_deriv(int op_kind, double omega,
                                                int max_nprim, int max_L, double precision) {
#if LIBINT2_SUPPORT_ERI3 && LIBINT2_MAX_DERIV_ORDER >= 1
    bool ok = false;
    Operator op = op_for_kind(op_kind, &ok);
    if (!ok) return nullptr;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        Engine eng(op, 1, max_L, 1, precision);
        eng.set(libint2::BraKet::xs_xx).set_max_nprim(max_nprim);
        if (op_needs_scalar_param(op_kind)) eng.set_params(omega);
        return new (std::nothrow) scf_engine{std::move(eng)};
    } catch (...) {
        return nullptr;
    }
#else
    (void)op_kind; (void)omega; (void)max_nprim; (void)max_L; (void)precision;
    return nullptr;
#endif
}

scf_engine *scf_engine_create_2center_deriv(int op_kind, double omega,
                                                int max_nprim, int max_L, double precision) {
#if LIBINT2_SUPPORT_ERI2 && LIBINT2_MAX_DERIV_ORDER >= 1
    bool ok = false;
    Operator op = op_for_kind(op_kind, &ok);
    if (!ok) return nullptr;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        Engine eng(op, 1, max_L, 1, precision);
        eng.set(libint2::BraKet::xs_xs).set_max_nprim(max_nprim);
        if (op_needs_scalar_param(op_kind)) eng.set_params(omega);
        return new (std::nothrow) scf_engine{std::move(eng)};
    } catch (...) {
        return nullptr;
    }
#else
    (void)op_kind; (void)omega; (void)max_nprim; (void)max_L; (void)precision;
    return nullptr;
#endif
}

int scf_compute_eri3_deriv(scf_engine *eng, const scf_basis *obs,
                             const scf_basis *dfbs,
                             int shP, int sh1, int sh2, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI3 && LIBINT2_MAX_DERIV_ORDER >= 1
  try {
    eng->engine.compute(dfbs->bs[shP], obs->bs[sh1], obs->bs[sh2]);
    const auto &result = eng->engine.results();
    if (result[0] == nullptr) return 0;
    int nP = dfbs->nfunc[shP];
    int n1 = obs->nfunc[sh1];
    int n2 = obs->nfunc[sh2];
    int n = nP * n1 * n2;
    int nderiv = (int)result.size();
    for (int d = 0; d < nderiv; ++d) {
        const double *src = result[d];
        double *dst = out + d * n;
        if (src) {
            for (int i = 0; i < n; ++i) dst[i] = src[i];
        } else {
            for (int i = 0; i < n; ++i) dst[i] = 0.0;
        }
    }
    return nderiv * n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)obs; (void)dfbs; (void)shP; (void)sh1; (void)sh2; (void)out;
    return 0;
#endif
}

/* scf_compute_eri3_deriv with each shell translated, as
 * scf_compute_eri3_shifted: first derivatives of
 * (shP(r - sP) | sh1(r - s1) sh2(r - s2)), shifts = {sP, s1, s2} (9 doubles,
 * Bohr), laid out [d/d(shP), d/d(sh1), d/d(sh2)] x [x, y, z], each block
 * nP*n1*n2 doubles. Shells are COPIED and moved (origin only): all-zero
 * shifts are bitwise identical to scf_compute_eri3_deriv. `out_len` is the
 * caller's capacity in doubles; nderiv*nP*n1*n2 must fit, else SCF_EINVAL.
 * Returns nderiv*nP*n1*n2, 0 if libint2 screened the triplet, SCF_EINVAL on
 * a null pointer / out-of-range shell / non-finite shift / short buffer,
 * SCF_EINTERNAL on any libint2 exception. */
int scf_compute_eri3_deriv_shifted(scf_engine *eng, const scf_basis *obs,
                                     const scf_basis *dfbs,
                                     int shP, int sh1, int sh2,
                                     const double *shifts, double *out,
                                     int out_len) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI3 && LIBINT2_MAX_DERIV_ORDER >= 1
    if (!eng || !obs || !dfbs || !shifts || !out || out_len < 0) return SCF_EINVAL;
    const int nobs = static_cast<int>(obs->bs.size());
    const int ndf = static_cast<int>(dfbs->bs.size());
    if (shP < 0 || shP >= ndf || sh1 < 0 || sh1 >= nobs || sh2 < 0 || sh2 >= nobs)
        return SCF_EINVAL;
    for (int k = 0; k < 9; ++k) {
        if (!std::isfinite(shifts[k])) return SCF_EINVAL;
    }
    try {
        Shell p = dfbs->bs[shP];
        Shell a = obs->bs[sh1];
        Shell b = obs->bs[sh2];
        p.move({p.O[0] + shifts[0], p.O[1] + shifts[1], p.O[2] + shifts[2]});
        a.move({a.O[0] + shifts[3], a.O[1] + shifts[4], a.O[2] + shifts[5]});
        b.move({b.O[0] + shifts[6], b.O[1] + shifts[7], b.O[2] + shifts[8]});
        eng->engine.compute(p, a, b);
        const auto &result = eng->engine.results();
        if (result.empty() || result[0] == nullptr) return 0;
        const int n = dfbs->nfunc[shP] * obs->nfunc[sh1] * obs->nfunc[sh2];
        const int nderiv = static_cast<int>(result.size());
        if (static_cast<long long>(nderiv) * n > static_cast<long long>(out_len))
            return SCF_EINVAL;
        for (int d = 0; d < nderiv; ++d) {
            const double *src = result[d];
            double *dst = out + d * n;
            if (src) {
                for (int i = 0; i < n; ++i) dst[i] = src[i];
            } else {
                for (int i = 0; i < n; ++i) dst[i] = 0.0;
            }
        }
        return nderiv * n;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "scf_compute_eri3_deriv_shifted: %s\n", ex.what());
        return SCF_EINTERNAL;
    } catch (...) {
        return SCF_EINTERNAL;
    }
#else
    (void)eng; (void)obs; (void)dfbs; (void)shP; (void)sh1; (void)sh2;
    (void)shifts; (void)out; (void)out_len;
    return SCF_EINTERNAL;
#endif
}

int scf_compute_eri2_deriv(scf_engine *eng, const scf_basis *dfbs,
                             int shP, int shQ, double *out) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI2 && LIBINT2_MAX_DERIV_ORDER >= 1
  try {
    eng->engine.compute(dfbs->bs[shP], dfbs->bs[shQ]);
    const auto &result = eng->engine.results();
    if (result[0] == nullptr) return 0;
    int nP = dfbs->nfunc[shP];
    int nQ = dfbs->nfunc[shQ];
    int n = nP * nQ;
    int nderiv = (int)result.size();
    for (int d = 0; d < nderiv; ++d) {
        const double *src = result[d];
        double *dst = out + d * n;
        if (src) {
            for (int i = 0; i < n; ++i) dst[i] = src[i];
        } else {
            for (int i = 0; i < n; ++i) dst[i] = 0.0;
        }
    }
    return nderiv * n;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s: %s\n", __func__, ex.what());
    return SCF_EINTERNAL;
  } catch (...) {
    return SCF_EINTERNAL;
  }
#else
    (void)eng; (void)dfbs; (void)shP; (void)shQ; (void)out;
    return 0;
#endif
}

/* scf_compute_eri2_deriv with the ket shell translated, as
 * scf_compute_eri2_shifted: first derivatives of (shP | shQ(r - shiftQ)),
 * shiftQ = 3 doubles (Bohr), laid out [d/d(shP), d/d(shQ)] x [x, y, z], each
 * block nP*nQ doubles. The shell is COPIED and Shell::move()d (origin only;
 * coefficients and max_ln_coeff copied verbatim), so a zero shift is bitwise
 * identical to scf_compute_eri2_deriv and the immutable scf_basis is never
 * touched. The periodic aux-metric derivative d/dC sum_T (P_0 | Q_T) of the
 * RS-GDF forces (ferric_pbc::grad). `out_len` is the caller's capacity in
 * doubles; nderiv*nP*nQ must fit, else SCF_EINVAL before writing. Returns
 * nderiv*nP*nQ, 0 if libint2 screened the pair, SCF_EINVAL on a null
 * pointer / out-of-range shell / non-finite shift / short buffer,
 * SCF_EINTERNAL on any libint2 exception. */
int scf_compute_eri2_deriv_shifted(scf_engine *eng, const scf_basis *dfbs,
                                     int shP, int shQ, const double *shiftQ,
                                     double *out, int out_len) {
    FERRIC_TERF_HOOK_SCOPE(eng);
#if LIBINT2_SUPPORT_ERI2 && LIBINT2_MAX_DERIV_ORDER >= 1
    if (!eng || !dfbs || !shiftQ || !out || out_len < 0) return SCF_EINVAL;
    const int ndf = static_cast<int>(dfbs->bs.size());
    if (shP < 0 || shP >= ndf || shQ < 0 || shQ >= ndf) return SCF_EINVAL;
    if (!std::isfinite(shiftQ[0]) || !std::isfinite(shiftQ[1]) ||
        !std::isfinite(shiftQ[2])) {
        return SCF_EINVAL;
    }
    try {
        Shell q = dfbs->bs[shQ];
        q.move({q.O[0] + shiftQ[0], q.O[1] + shiftQ[1], q.O[2] + shiftQ[2]});
        // BraKet::xs_xs rank=2: compute(aux_shell_P, aux_shell_Q)
        eng->engine.compute(dfbs->bs[shP], q);
        const auto &result = eng->engine.results();
        if (result.empty() || result[0] == nullptr) return 0;
        const int n = dfbs->nfunc[shP] * dfbs->nfunc[shQ];
        const int nderiv = static_cast<int>(result.size());
        if (static_cast<long long>(nderiv) * n > static_cast<long long>(out_len))
            return SCF_EINVAL;
        for (int d = 0; d < nderiv; ++d) {
            const double *src = result[d];
            double *dst = out + d * n;
            if (src) {
                for (int i = 0; i < n; ++i) dst[i] = src[i];
            } else {
                for (int i = 0; i < n; ++i) dst[i] = 0.0;
            }
        }
        return nderiv * n;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "scf_compute_eri2_deriv_shifted: %s\n", ex.what());
        return SCF_EINTERNAL;
    } catch (...) {
        return SCF_EINTERNAL;
    }
#else
    (void)eng; (void)dfbs; (void)shP; (void)shQ; (void)shiftQ; (void)out;
    (void)out_len;
    return SCF_EINTERNAL;
#endif
}

/* ==========================================================================
 *  terfc(r,r0)/r attenuated 3-center / 2-center integral engine
 *
 *  Clean "Coulomb - terf" decomposition (machine-precision verified against a
 *  1e-60 closed-form oracle; see terf-tables/terfc_lookup_reference.py and the
 *  Rust harness tests/terfc_base_validation.rs):
 *
 *    terfc(r,r0)/r = 1/r  -  terf(r,r0)/r
 *    terf(r,r0)/r  = (erf(w(r-r0)) + erf(w(r+r0))) / (2 r),   w = 1/(r0 sqrt2).
 *
 *  Both pieces are built by the SAME McMurchie-Davidson Cartesian pass
 *  (compute_cart_eri3 / _eri2) so the ordering + normalization are byte-
 *  compatible with libint's Coulomb eri3/eri2 (verified: MD Coulomb == libint to
 *  ~1e-12 for s/p/d/f). The output goes through libint2::solidharmonics so the
 *  spherical component ordering matches libint (p is m=-1,0,+1 = y,z,x).
 *
 *  Per primitive (p = aux exp, q = obs-pair combined exp, R = |P-Q|):
 *    theta^2 = p q/(p+q)                       # Coulomb reduced exponent
 *    phi^2   = 1/(1/p + 1/q + 1/omega^2)       # folds in 1/omega^2  (the crux)
 *    T = theta^2 R^2,   S = phi^2 R^2,   s = phi^2 r0^2
 *  The Coulomb pass uses reduced exponent theta^2 and Boys F_m(T); the terf pass
 *  uses reduced exponent phi^2 and the tabulated replacement
 *    A_m = (phi/theta) * G_{m,0}(S,s)          # (phi/theta): Dutoi Eq 9 vs 6
 *  as the drop-in Boys vector (n-index = 0 for energies). See terf_aux().
 * ========================================================================== */

constexpr int TERFC_DIMM = 24;  // m-index depth stored in tables
constexpr int TERFC_DIMN = 12;  // n-index depth stored in tables

// One loaded G_{m,n}(S,s) table. Defined at global scope (not the anonymous
// namespace) so it matches the forward declaration used by scf_engine.
struct TerfcTable {
    int    nS = 0, ns = 0, dimm = 0, dimn = 0;
    double delta_S = 0.0, delta_s = 0.0;   // grid spacing = 1/pts
    double S_max = 0.0, s_max = 0.0;
    std::vector<double> data;              // [nS][ns][dimm][dimn], C-order

    inline double at(int iS, int is, int m, int n) const {
        return data[(((size_t)iS * ns + is) * dimm + m) * dimn + n];
    }
    bool covers(double S, double s) const { return S <= S_max && s <= s_max; }
};

// The four tables, ordered finest-first for query-time selection.
struct TerfcTableSet {
    std::vector<TerfcTable> tables;  // sorted so tables[0] is finest
};

namespace {

// Load one binary table file (little-endian: 4x int32 header + f64 data).
// pts is used to set the grid spacing (delta = 1/pts) and S_max/s_max.
bool load_terfc_table(const std::string &path, int pts, double S_max, double s_max,
                      TerfcTable &out) {
#ifdef _WIN32
    // The path is UTF-8 (ferric-integrals/src/terf_tables.rs); a narrow path
    // would be read in the ANSI code page.
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
#else
    std::ifstream f(path, std::ios::binary);
#endif
    if (!f) return false;
    int32_t hdr[4];
    f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    if (!f) return false;
    out.nS = hdr[0];
    out.ns = hdr[1];
    out.dimm = hdr[2];
    out.dimn = hdr[3];
    if (out.nS <= 1 || out.ns <= 1 || out.dimm < TERFC_DIMM || out.dimn < TERFC_DIMN)
        return false;
    size_t count = (size_t)out.nS * out.ns * out.dimm * out.dimn;
    out.data.resize(count);
    f.read(reinterpret_cast<char *>(out.data.data()), count * sizeof(double));
    if (!f) return false;
    // EXPERIMENT (2026-09-15): only n=0 is ever read by the live kernel, so
    // drop the n axis here. Footprint falls 12x and consecutive m become
    // contiguous (m-stride 12 doubles -> 1). Values are bit-identical: this
    // is a gather of the same entries, no arithmetic.
    {
        std::vector<double> packed((size_t)out.nS * out.ns * out.dimm);
        for (size_t iS = 0; iS < (size_t)out.nS; ++iS)
            for (size_t is = 0; is < (size_t)out.ns; ++is)
                for (size_t m = 0; m < (size_t)out.dimm; ++m)
                    packed[(iS * out.ns + is) * out.dimm + m] =
                        out.data[((iS * out.ns + is) * out.dimm + m) * out.dimn];
        out.data.swap(packed);
        out.dimn = 1;
    }
    out.delta_S = 1.0 / pts;
    out.delta_s = 1.0 / pts;
    out.S_max = S_max;
    out.s_max = s_max;
    return true;
}

// The caller's table directory, empty if null. The lookup (argument,
// FERRIC_TERF_TABLE_DIR, process default) is in ferric-integrals'
// src/terf_tables.rs; the shim gets its result.
std::string table_dir_arg(const char *table_dir) {
    return table_dir ? std::string(table_dir) : std::string();
}

// Process-global cache of the loaded table set, keyed by directory.
std::mutex terfc_tables_mutex;
std::shared_ptr<TerfcTableSet> g_terfc_tables;   // last loaded set
std::string                    g_terfc_dir;      // its directory

std::shared_ptr<TerfcTableSet> get_terfc_tables(const std::string &dir) {
    if (dir.empty()) return nullptr;
    std::lock_guard<std::mutex> lock(terfc_tables_mutex);
    if (g_terfc_tables && g_terfc_dir == dir) return g_terfc_tables;
    auto set = std::make_shared<TerfcTableSet>();
    // (pts, S_max, s_max, filename) finest-first.
    struct Spec { int pts; double S_max; double s_max; const char *name; };
    // pts/unit is normally the shipped 16/8/4/2. FERRIC_TERF_PTS_DIV=N divides
    // every pts by N so a COARSER regenerated table set (same S/s coverage,
    // fewer points per unit) can be loaded with the correct delta_S/delta_s.
    // Experiment knob only -- the default path is unchanged.
    int ptsdiv = 1;
    if (const char *e = ferric_getenv("FERRIC_TERF_PTS_DIV")) {
        // Only 1 and 2 are valid: the shipped pts are 16/8/4/2, so any larger
        // divisor drives the last table's pts to 0 and delta = 1.0/0 = inf,
        // silently corrupting every lookup rather than failing.
        int v = atoi(e);
        if (v == 1 || v == 2) ptsdiv = v;
    }
    const Spec specs[] = {
        {16 / ptsdiv, 4.0,  2.0,  "16_4_2.bin"},
        {8  / ptsdiv, 10.0, 5.0,  "8_10_5.bin"},
        {4  / ptsdiv, 20.0, 20.0, "4_20_20.bin"},
        {2  / ptsdiv, 20.0, 80.0, "2_20_80.bin"},
    };
    for (const auto &sp : specs) {
        TerfcTable t;
        std::string path = dir;
        if (!path.empty() && path.back() != '/') path.push_back('/');
        path += sp.name;
        if (!load_terfc_table(path, sp.pts, sp.S_max, sp.s_max, t)) {
            return nullptr;  // missing/corrupt table => fail engine creation
        }
        set->tables.push_back(std::move(t));
    }
    g_terfc_tables = set;
    g_terfc_dir = dir;
    return set;
}

// 1D Lagrange interpolation on consecutive-integer nodes {node0, node0+1, ...}.
// vals[j] is the tabulated value at integer node (node0 + j); x is the continuous
// grid coordinate (S*pts or s*pts). K nodes. This is the exact analogue of the
// Python reference's _lagrange_1d.
inline double lagrange_1d(int node0, const double *vals, int K, double x) {
    double tot = 0.0;
    for (int j = 0; j < K; ++j) {
        double xj = node0 + j;
        double term = vals[j];
        for (int k = 0; k < K; ++k) {
            if (k == j) continue;
            double xk = node0 + k;
            term *= (x - xk) / (xj - xk);
        }
        tot += term;
    }
    return tot;
}

// 10x10-term polynomial (Lagrange) interpolation of G_{m,n}(S,s) from the finest
// covering table. Matches terfc_lookup_reference.py interp_G to ~1e-12 (bilinear
// was ~1e-4). Returns false only if no table covers (S,s) (caller: negligible).
inline bool interp_G(const TerfcTableSet &set, double S, double s,
                     int m, int n, double &out, int K = 10) {
    const TerfcTable *tbl = nullptr;
    for (const auto &t : set.tables) {
        if (t.covers(S, s)) { tbl = &t; break; }
    }
    if (!tbl) return false;
    const int nS = tbl->nS, ns = tbl->ns;
    const double fS = S / tbl->delta_S;  // == S * pts
    const double fs = s / tbl->delta_s;  // == s * pts

    // Window: K nodes centered on floor(f), clamped to [0, N-K] (mirrors the
    // reference's `window`: i0 = floor(f) - K/2 + 1, clamp to [0, N-K]).
    auto window = [](double f, int N, int Kw) -> int {
        if (N < Kw) return 0;
        int i0 = (int)std::floor(f) - Kw / 2 + 1;
        if (i0 < 0) i0 = 0;
        if (i0 > N - Kw) i0 = N - Kw;
        return i0;
    };
    const int K_S = std::min(K, nS);
    const int K_s = std::min(K, ns);
    const int iS0 = window(fS, nS, K_S);
    const int is0 = window(fs, ns, K_s);

    // Interpolate along s for each S node, then along S. K<=10 so stack scratch.
    double col[16];
    double row[16];
    for (int a = 0; a < K_S; ++a) {
        const int iS = iS0 + a;
        for (int c = 0; c < K_s; ++c)
            row[c] = tbl->at(iS, is0 + c, m, n);
        col[a] = lagrange_1d(is0, row, K_s, fs);
    }
    out = lagrange_1d(iS0, col, K_S, fS);
    return true;
}

// Boys function F_m(T) via upward recursion from F_0, downward-stable eval of F_0.
// Only used inside A_m (S is the Boys arg); we need F_0..F_Lmax.
void boys_upto(int mmax, double T, double *F) {
    // F_0(T) = sqrt(pi/(4T)) erf(sqrt T); series near T=0.
    if (T < 1e-13) {
        for (int m = 0; m <= mmax; ++m) F[m] = 1.0 / (2 * m + 1);
        return;
    }
    // F_0 accurate; then upward recursion F_{m+1}=((2m+1)F_m - e^{-T})/(2T)
    // Upward recursion is stable for T >= ~ mmax; for small T use downward.
    double eT = std::exp(-T);
    if (T > (double)mmax) {
        F[0] = std::sqrt(M_PI / (4.0 * T)) * std::erf(std::sqrt(T));
        for (int m = 0; m < mmax; ++m)
            F[m + 1] = ((2 * m + 1) * F[m] - eT) / (2.0 * T);
    } else {
        // Downward recursion from a high starting order for stability.
        const int mtop = mmax + 20;
        double f = 0.0;  // asymptotic seed for F_mtop ~ small
        // series for F_mtop(T): F_m = e^{-T} sum_{k>=0} (2m-1)!!... use Kummer series:
        // F_m(T) = e^{-T} sum_{k=0}^inf (2T)^k (2m-1)!!/(2m+2k+1)!! ; approximate a few terms.
        double term = 1.0 / (2 * mtop + 1);
        double sum = term;
        for (int k = 1; k < 200; ++k) {
            term *= (2.0 * T) / (2 * mtop + 2 * k + 1);
            sum += term;
            if (term < 1e-17 * sum) break;
        }
        f = eT * sum;
        double Fm = f;
        for (int m = mtop; m > 0; --m) {
            double Fm1 = (2.0 * T * Fm + eT) / (2 * m - 1);
            if (m - 1 <= mmax) F[m - 1] = Fm1;
            Fm = Fm1;
        }
        // F[mmax] .. F[0] filled for m-1<=mmax; also set F[mmax] if not.
        // The loop above fills F[m-1] for m-1 in [0,mtop-1]; covers [0,mmax].
    }
}

// Exact evaluation of the Dutoi auxiliary G_{m,0}(S,s) by its DEFINING Poisson
// series (generate_tables.py `_compute_Gmn`):
//   pmf_S[i] = e^{-S} S^i / i!                        (k=1 row)
//   gS[k][i] = gS[k-1][i] - gS[k-1][i-1], k >= 2      (forward differences)
//   cdf_s[i] = sum_{j<=i} e^{-s} s^j / j!             (n=0 row)
//   df(2i)   = (2i)!! / (2i+1)!!
//   G_{m,0}(S,s) = sum_i df(2i) * gS[m+1][i] * cdf_s[i]
//
// Used when (S,s) lies outside every interpolation table. Every table stops at
// S = 20, so the series serves all S > 20. Under the curvature constraint
// r0*omega = 1/sqrt2, s = phi^2 r0^2 <= omega^2 r0^2 = 1/2; with decoupled
// omega (Operator::terfc_with_omega) s reaches ~80, the s-range of the
// 2_20_80 table. So the out-of-table region is S > 20 at any s up to ~80
// (plus s > 80, which only a decoupled omega past that range can produce).
//
// float64 series validated against the 256-bit mpmath reference: <= 6e-12
// relative for S in [20.25, 200], s in [0, 0.5], m <= 16 (worst 5e-5 at m=16,
// S=200 where |G| ~ 1e-26). At s=0 the series reduces exactly to the Boys
// function, G_m(S,0) = F_m(S) (verified to 1e-77). For S > 600 the
// s-dependence is < e^{-580} relative, so Boys is used directly (also avoids
// e^{-S} underflow in the PMF recurrence).
// Crossover to the large-S asymptotic G_m -> F_m(S).
//
// terf = 1/2[erf(w(r+r0)) + erf(w(r-r0))], so at large separation the r0 shift
// washes out and the reduced auxiliary collapses onto the plain Boys function.
// (Oracle check, mpmath: the ratio Phi_terf/Phi_erf converges to exactly
// 2.000000, and in the reduced variables the erf anchor identity
// Phi[erf(w r)/r] = sqrt(scr) F_0(scr S) leaves F_m(S) itself.)
//
// MEASURED asymptotic-vs-series relative error (m=0..4), 2026-09-15:
//    S=20  1.6e-5 .. 5.2e-3   (s=0.05..1.0)  -- NOT converged, keep the series
//    S=30  5.3e-9 .. 7.8e-6                  -- still short
//    S=50  1.3e-13                           -- converged
//    S=75  1.1e-13, and s-INDEPENDENT from here on
//    S=300 1.9e-12   S=600 1.1e-11           -- error GROWS
//
// That growth is the SERIES degrading, not the asymptotic: the series sums
// N = S + 12*sqrt(S) + 60 terms with cancellation, so the old 600.0 cutoff sat
// exactly where the series is WEAKEST. 75.0 is chosen conservatively: 1.1e-13
// is four orders below the 1.7e-9 the K=10 interpolation itself delivers, so
// this never becomes the accuracy-limiting step.
//
// Cost: the series is 6563 ns/call (five heap allocations plus ~five loops of
// length N); the asymptotic is one Boys call at 29.6 ns/call -- 222x.
//
// WHERE the series traffic actually sits (measured; this is what sets 50 rather
// than 75). Series calls by S bucket:
//            (20,30]  (30,50]  (50,75]  (75,150]  (150,400]
//   decane     50.6%    43.2%     6.3%      0.0%       0.0%
//   alkane_20  17.9%    26.2%    20.5%     27.9%       7.4%
//
// A 75 cutoff reaches 0.0% of decane's series traffic and 35.3% of
// alkane_20's -- and the end-to-end benchmark tracked that exposure exactly
// (decane 8.79x -> 8.72x i.e. unchanged; alkane_20 19.65x -> 12.91x, +34%).
// Dropping to 50 keeps 1.3e-13 accuracy -- still four orders below the 1.7e-9
// the K=10 table itself delivers -- while lifting alkane_20 coverage to 55.8%.
//
// Going below 50 is NOT free: at S=30 the asymptotic is only 5.3e-9..7.8e-6,
// i.e. no better than the table. The (20,50] window needs the B1/B2 tau
// quadrature instead. See
// book/src/04-operators/02-terf-table-engine.md.
constexpr double TERF_ASYMPTOTIC_S = 50.0;

// Far-field test for the G_m -> F_m(S) shortcut. The S > 50 cut alone was
// derived on the curvature-linked s <= 1/2 regime. terf = 1/2[erf(w(r+r0)) +
// erf(w(r-r0))] only collapses to the Coulomb-form Boys function when the
// pair is beyond the r0 shell by many 1/w, i.e. when sqrt(S) - sqrt(s) =
// phi (R - r0) >> 1 (the neglected piece is ~erfc(sqrt(S) - sqrt(s))). With
// decoupled omega (Operator::terfc_with_omega) s = phi^2 r0^2 reaches
// ~(r0*omega)^2, so S in (50, (6+sqrt(s))^2) is NOT far field: measured miss
// of O(1) in terfc/coulomb (2-center oracle, p=30 q=45 D=2 Bohr, r0*omega=16)
// before this guard. The 6.0 margin keeps every linked-regime call
// (s <= 1/2, S > 50 => sqrt(S) - sqrt(s) >= 6.36) on the old Boys shortcut,
// so linked results are bit-identical.
inline bool terf_far_field(double S, double s) {
    return S > TERF_ASYMPTOTIC_S && std::sqrt(S) - std::sqrt(s) > 6.0;
}

void terf_G_series(double S, double s, int mmax, double *G) {
    if (terf_far_field(S, s)) {
        boys_upto(mmax, S, G);
        return;
    }
    const int N = (int)(S + 12.0 * std::sqrt(S) + 60.0);
    std::vector<double> pmf(N), cdf(N), df(N), next(N);
    pmf[0] = std::exp(-S);
    for (int i = 1; i < N; ++i) pmf[i] = pmf[i - 1] * S / i;
    double t = std::exp(-s), acc = t;
    cdf[0] = acc;
    for (int i = 1; i < N; ++i) {
        t *= s / i;
        acc += t;
        cdf[i] = acc < 1.0 ? acc : 1.0;
    }
    df[0] = 1.0;
    for (int i = 1; i < N; ++i) df[i] = df[i - 1] * (2.0 * i) / (2.0 * i + 1.0);
    std::vector<double> row = pmf;  // k=1 row; order m uses row k=m+1
    for (int m = 0; m <= mmax; ++m) {
        if (m > 0) {  // advance k=m -> k=m+1 by one forward difference
            next[0] = row[0];
            for (int i = 1; i < N; ++i) next[i] = row[i] - row[i - 1];
            row.swap(next);
        }
        double total = 0.0;
        for (int i = 0; i < N; ++i) total += df[i] * row[i] * cdf[i];
        G[m] = total;
    }
}

// The tail form below (terf_delta) is built for s up to ~80 (the last table's
// edge) and breaks well before its buffer cap: its truncation index
// 1.80*s + 40 reaches TERF_TAIL_IMAX = 260 at s = 122.2, and past the cap the
// sum is cut BELOW s, the top-down seed sums terms on the rising side of the
// Poisson(s) mass, and tail_s(i) collapses toward 0. G = F - Delta then loses
// everything. MEASURED (60-digit mpmath reference, worst over m in 0..8,
// error relative to F_m(S), every non-far-field S in 20.5..300):
//      s <= 100: tail form <= 1.3e-9
//      s  = 120: 1.4e-1 at S = 50, 9e1 at S = 80, 1.9e4 at S = 120
// and Delta itself is 100% wrong at s = 400 and 700. That made the terfc
// integral of a tight pair ~0 instead of ~Coulomb, and (P|Q)_terfc indefinite
// (A24 #20/#21, Ar, r0*omega = 32, aug-cc-pVDZ-RI: dpotrf info = 2 on the bare
// atom). Only a decoupled omega reaches this: s = phi^2 r0^2 <= (r0*omega)^2,
// so r0*omega > 10.
//
// Past TERF_TAIL_S_MAX, G is evaluated from its defining series with no
// subtraction:
//   G_{m,0}(S,s) = sum_i df(2i) * Delta^m pmf_S(i) * cdf_s(i)
// by terf_G_series (best measured: <= 2.3e-9 over the same grid, s up to 120,
// S up to 300) while e^{-S} and e^{-s} are both representable, and by the
// log-space variant below once either would underflow (s or S past ~700,
// r0*omega > ~26), where terf_G_series would seed a spurious exact zero.
//
// MEASURED after the switch (same reference, worst over m in 0..8, error
// relative to F_m(S)): <= 1.3e-9 for s <= 100 (unchanged tail form), <= 7e-9
// for 100 < s <= 400 (r0*omega <= 20) at every non-far-field S. KNOWN LIMIT:
// once S and s are both >~ 700 (r0*omega >~ 26, a tight pair at R ~ r0) the
// high-m values lose digits to the alternating Poisson differences, up to
// 3.5e-5 x F at m = 8 (1.4e-7 at S = s = 699). Bounded and smooth, unlike the
// O(1)..1e4 misses it replaces, but not full precision there.
constexpr double TERF_TAIL_S_MAX = 100.0;
constexpr double TERF_SERIES_EXP_MAX = 700.0;

void terf_G_series_logspace(double S, double s, int mmax, double *G) {
    const int N = (int)(S + 12.0 * std::sqrt(S) + 60.0);
    std::vector<double> row(N), cdf(N), df(N), next(N);
    const double lnS = (S > 0.0) ? std::log(S) : 0.0;
    const double lns = std::log(s);  // s > TERF_TAIL_S_MAX > 0 here
    double acc = 0.0;
    for (int i = 0; i < N; ++i) {
        const double lg = std::lgamma((double)i + 1.0);
        // pmf_S(i) = e^{-S} S^i / i!  (S = 0: pmf = delta_{i0})
        if (S > 0.0) {
            const double lp = (double)i * lnS - S - lg;
            row[i] = (lp < -745.0) ? 0.0 : std::exp(lp);
        } else {
            row[i] = (i == 0) ? 1.0 : 0.0;
        }
        // cdf_s(i) = sum_{j<=i} e^{-s} s^j / j!
        const double lt = (double)i * lns - s - lg;
        acc += (lt < -745.0) ? 0.0 : std::exp(lt);
        cdf[i] = acc < 1.0 ? acc : 1.0;
    }
    df[0] = 1.0;
    for (int i = 1; i < N; ++i) df[i] = df[i - 1] * (2.0 * i) / (2.0 * i + 1.0);
    for (int m = 0; m <= mmax; ++m) {
        if (m > 0) {  // k=m -> k=m+1 by one forward difference, as terf_G_series
            next[0] = row[0];
            for (int i = 1; i < N; ++i) next[i] = row[i] - row[i - 1];
            row.swap(next);
        }
        double total = 0.0;
        for (int i = 0; i < N; ++i) total += df[i] * row[i] * cdf[i];
        G[m] = total;
    }
}

// --------------------------------------------------------------------------
//  TAIL FORM of the same auxiliary: G_m(S,s) = F_m(S) - Delta_m(S,s).
//
//  Write cdf_s(i) = 1 - tail_s(i), tail_s(i) = e^{-s} sum_{j>i} s^j/j!. Then
//  splitting the defining sum of terf_G_series gives, EXACTLY (no truncation
//  of the identity itself, only of a super-exponentially decaying series):
//
//    G_m(S,s) = sum_i df(2i) Delta^m pmf_S(i) * 1        <- this IS F_m(S)
//             - sum_i df(2i) Delta^m pmf_S(i) * tail_s(i)
//             = F_m(S) - Delta_m(S,s).
//
//  (The first sum is the s=0 case of the same series, and G_m(S,0) == F_m(S)
//  is the anchor identity already verified to 1e-77 in the comment above.)
//
//  WHY THIS IS FAST: the sum length of Delta is set by *s*, not by S. The
//  series form must carry S's Poisson support, N = S + 12 sqrt(S) + 60 terms;
//  the tail form only needs i far enough out that tail_s(i) is below double
//  rounding, and tail_s(i) decays super-exponentially once i > s (the ratio of
//  consecutive terms is s/(j+1) < 1 there, and keeps shrinking). Under the
//  curvature constraint omega = 1/(r0 sqrt2) we have s = phi^2 r0^2 <=
//  omega^2 r0^2 = 1/2, and ~40 terms then hold the truncation error below
//  1e-14 for every S and every m <= 12. NOTE that ~40 is a MEASURED
//  requirement and is much larger than the tail's raw magnitude suggests --
//  see terf_tail_index. Either way the length is O(tens) and set by s, not S.
//
//  WHY IT IS ALSO MORE ACCURATE WHERE IT MATTERS: production consumes the
//  TERFC auxiliary, F - G, which IS Delta. Computing Delta directly returns
//  that quantity without ever forming the difference of two nearly-equal
//  O(1) numbers, so the ~4 digits of cancellation in F - G disappear.
//
//  MEASURED, and note WHICH quantity the bar is set on -- this distinction
//  changes the required I by ~6 and is easy to get wrong:
//
//  (a) on G, against a 200-bit mpmath reference (float64 tail form,
//      S in [0.01,100], s <= 0.5): I=10 -> 6.3e-11 (mmax=8); I=12 -> 1.07e-13
//      (mmax=8) and 1.9e-12 (mmax=12); I=14 -> 1.07e-13 at both.
//
//  (b) on DELTA, against an independent long-double evaluation (S in
//      [0.01,49], s in [0.01,0.5], mmax <= 12), which is the bar that actually
//      governs production because Delta IS the terfc auxiliary:
//        I=10 -> 1.4e-04   I=14 -> 2.8e-08   I=18 -> 8.1e-13
//        I=12 -> 2.6e-06   I=16 -> 1.9e-10   I=20 -> 1.4e-14  (saturated)
//
//  G's bar is ~5 orders looser than Delta's for the SAME I, because the error
//  is divided by F_m(S) ~ O(1) instead of by the much smaller Delta. So the
//  familiar "I = 14 is enough" reading of (a) would silently cost five digits
//  on the quantity that is consumed. The +16 additive constant below exists to
//  clear (b), not (a), and is load-bearing: do not trim it on the strength of
//  a G-based measurement.

// Upper bound on the adaptive truncation index I (sizes the stack buffers).
// Set from the 1.80*s + 40 rule below at the largest shipped s (80): the rule
// gives 184, and 260 leaves headroom without making the stack frame awkward
// (five double[262] buffers = ~10.5 KB, see terf_delta).
constexpr int TERF_TAIL_IMAX = 260;

// Pick the truncation index I for the tail sum from s alone.
//
//  The naive Poisson-tail estimate (I ~ s + 8 sqrt(s) + 16, from a Chernoff
//  bound on the upper tail of a Poisson(s) variate) is TOO SMALL and was
//  rejected on measurement. An independent 200-bit mpmath reference, sweeping
//  S in {0.01..100} and m in 0..12, gives the truncation length actually
//  needed to reach 1e-14:
//        s=0.5 -> I >= 32     s=2  -> I >= 35     s=10 -> I >= 49
//        s=20  -> I >= 66     s=80 -> I >= 172
//  i.e. an empirical fit I(1e-14) ~= 1.761*s + 30.688. The Chernoff estimate
//  returns 23/30/52/72/168 and is short at s=0.5, s=2 AND s=80.
//
//  So the rule below is the fit plus margin: 1.80*s + 40 sits above the
//  reference across the whole measured range (s in [0.01,80]), with ~9 terms
//  of headroom at small s and ~7 at s=80.
//
//  THE INTERCEPT IS THE LOAD-BEARING PART, and it is the opposite of the
//  intuition: the curvature-constrained case s <= 1/2 still needs ~32 terms,
//  NOT ~14. The familiar "I = 14 suffices" reading holds only against a
//  coarser target -- at 1e-14 it is adequate for SOME (S,m) pairs, not all --
//  and only when the bar is set on G, whose error is divided by F_m(S) ~ O(1).
//  On DELTA, which is what production consumes, the same I is ~5 orders
//  worse. Hence the lower clamp of 40 rather than anything near 14.
//
//  Adaptivity is still required at the top end: Operator::terfc_with_omega
//  decouples omega from r0, so s = phi^2 r0^2 is no longer bounded by 1/2 and
//  can reach ~80 (the shipped 2_20_80 table covers s <= 80), where a
//  small fixed I would be badly wrong.
inline int terf_tail_index(double s) {
    const int I = (int)std::ceil(1.80 * s + 40.0);
    if (I < 40) return 40;
    if (I > TERF_TAIL_IMAX) return TERF_TAIL_IMAX;
    return I;
}

// One Poisson term u_j = s^j/j!, via logs so neither factor over/underflows on
// its own. `lns` is log(s), passed in because the caller needs it repeatedly.
// Returns exactly 0.0 when the term is below the double underflow threshold,
// which is its correct double-precision value.
inline double terf_tail_term(double lns, int j) {
    const double lg = (double)j * lns - std::lgamma((double)j + 1.0);
    return (lg < -745.0) ? 0.0 : std::exp(lg);
}

// Delta_m(S,s) = sum_{i<=I} df(2i) * Delta^m pmf_S(i) * tail_s(i), m = 0..mmax.
//
// Fixed-size stack buffers throughout: terf_G_series' five heap allocations per
// call are a large part of its 6563 ns, and there is nothing to allocate here
// once I is bounded by TERF_TAIL_IMAX.
// Reciprocals 1/i for i = 1..TERF_TAIL_IMAX+1, built once.
// MEASURED (perf annotate, after the accumulator fix): the two remaining
// `divsd` -- one in the pmf build (row[i-1]*S/i) and one in the seed loop
// (v *= s/j) -- were 17.8% of terf_delta. They divide by the LOOP COUNTER, so
// the divisors are the same on every call and a lookup replaces a ~14-cycle
// serialized divide with a ~4-cycle pipelined multiply.
struct TerfRecip {
    double v[TERF_TAIL_IMAX + 3];
    TerfRecip() { v[0] = 0.0; for (int i = 1; i <= TERF_TAIL_IMAX + 2; ++i) v[i] = 1.0 / (double)i; }
};
static const TerfRecip kTerfRecip;

void terf_delta(double S, double s, int mmax, double *D) {

    const int I = terf_tail_index(s);
    const size_t N = (size_t)I + 1;                 // indices i = 0..I

    // --- tail_s(i), built DOWNWARD from the top. -------------------------
    // tail_s(i) = e^{-s} sum_{j>i} s^j/j! is a sum of the SMALL far terms, so
    // accumulating from the top (smallest first) keeps them all resolvable.
    // Building it as 1 - cdf_s(i) is NOT acceptable: for s <= 1/2 the cdf is
    // within ~1e-17 of 1 by i ~ 14, so the subtraction is catastrophic
    // cancellation precisely in the regime production runs in.
    //
    // Recurrence, top down: let u_j = s^j/j!. Then u_{j-1} = u_j * j / s, and
    // tail(i-1) = tail(i) + u_i. We seed u at j = I+1 by the log form to avoid
    // over/underflow in the factorial for large I, then walk down.
    double tail[TERF_TAIL_IMAX + 2];

    const double expms = std::exp(-s);
    if (!(s > 0.0)) {
        // EXACTNESS ANCHOR, taken before any arithmetic: s = 0 (or a negative
        // argument, which is not physical) means cdf_s == 1, tail == 0, and
        // therefore Delta == 0 and G == F EXACTLY. Returning zeros here is the
        // exact limit, not an approximation of it -- and it keeps the s in the
        // denominator of the downward tail recurrence strictly positive below.
        for (int m = 0; m <= mmax; ++m) D[m] = 0.0;
        return;
    }
    if (expms == 0.0) {
        // s so large that e^{-s} underflows: cdf_s(i) is 0 to double precision
        // for every i <= I, so tail == 1 there. Not reachable under the
        // curvature constraint (s <= 1/2) but cheap to be exact about.
        for (size_t i = 0; i < N; ++i) tail[i] = 1.0;
    } else {
        // u_j = s^j/j!, evaluated through logs so neither s^j nor j! can
        // over/underflow on its own: u_j = exp(j ln s - lgamma(j+1)).
        // (s > 0 is guaranteed by the anchor branch above, so log(s) is finite.)
        //
        // The downward walk u_{j-1} = u_j * j/s is the cheap way to get every
        // term, but it CANNOT be seeded from a u that underflowed to exactly
        // zero -- 0 * j/s stays 0 for the rest of the walk, which would report
        // a zero tail at every i even though tail_s(0) = 1 - e^{-s} ~ s is
        // perfectly representable. That is reachable for very small s (e.g.
        // s = 1e-30 with I = 14 puts u_15 near e^{-1065}). So: seed from the
        // log form, and whenever the running u is still zero, re-evaluate that
        // term from the log form instead of propagating the zero.
        const double lns = std::log(s);
        double u = terf_tail_term(lns, I + 1);        // u_{I+1}
        double acc = u;                                  // sum_{j>I}, from the top
        // Extend a little past I+1 so the seeded tail itself is converged:
        // terms beyond j = I+1 shrink by s/j each step, and 24 extra orders is
        // far past the double floor for any s <= TERF_TAIL_IMAX's design point.
        double v = u;
        for (int j = I + 2; j <= I + 26; ++j) {
            v *= s * kTerfRecip.v[j];
            if (v == 0.0) break;
            acc += v;
        }
        tail[I] = acc * expms;
        // tail(i-1) = tail(i) + e^{-s} u_i, walking u down from j = I+1.
        // Hoist 1/s out of the walk. MEASURED (perf annotate): the two `divsd`
        // here were 16.7% of the whole kernel. A reciprocal multiply is ~4
        // cycles against ~14 for a divide, and unlike divide it pipelines.
        const double inv_s = 1.0 / s;
        for (int i = I; i >= 1; --i) {
            // On entry to iteration i, u holds u_{i+1} = s^{i+1}/(i+1)!;
            // multiplying by (i+1)/s yields u_i = s^i/i!, which is exactly the
            // term crossed when going from tail(i) to tail(i-1).
            u = (u == 0.0) ? terf_tail_term(lns, i)
                           : u * ((double)(i + 1) * inv_s);
            tail[i - 1] = tail[i] + expms * u;
        }
        // tail(i) is a probability tail: clamp the top end against rounding
        // overshoot so the reconstructed cdf never goes negative.
        for (size_t i = 0; i < N; ++i) {
            if (tail[i] > 1.0) tail[i] = 1.0;
            if (tail[i] < 0.0) tail[i] = 0.0;
        }
    }

    // EXACT s -> 0 LIMIT (and the exactness anchor of the whole rearrangement):
    // if the tail underflows at i = 0 there is no resolvable s-dependence at
    // all, Delta == 0, and G == F identically.
    if (tail[0] == 0.0) {
        for (int m = 0; m <= mmax; ++m) D[m] = 0.0;
        return;
    }

    // --- df(2i) = (2i)!!/(2i+1)!! ---------------------------------------
    double df[TERF_TAIL_IMAX + 2];
    df[0] = 1.0;
    for (size_t i = 1; i < N; ++i)
        df[i] = df[i - 1] * (2.0 * (double)i) / (2.0 * (double)i + 1.0);

    // --- Delta^m pmf_S(i): the same forward-difference ladder as the series.
    // pmf_S(i) = e^{-S} S^i/i!; the k=1 row is the pmf itself and order m uses
    // row k = m+1, advanced one forward difference at a time.
    double row[TERF_TAIL_IMAX + 2];
    double next[TERF_TAIL_IMAX + 2];
    double w[TERF_TAIL_IMAX + 2];      // df*tail: the s-only vector
    row[0] = std::exp(-S);
    for (size_t i = 1; i < N; ++i) row[i] = row[i - 1] * S * kTerfRecip.v[i];

    // ABEL SUMMATION + 4-way accumulation.
    //
    // (1) Discrete integration by parts moves the m-ladder off pmf (which
    //     depends on S, so it changes every call) onto w = df*tail, which
    //     depends on s ALONE:
    //         SUM_i (Delta x)[i] y[i] = SUM_i x[i] (y[i] - y[i+1]),  y[N] = 0
    //     Verified EXACT vs the direct form at 200-bit precision: max relative
    //     difference 2e-60..8e-60 over S in {1,25,45} x s in {0.1,0.5}, mmax=8.
    //     No boundary term is needed with the code's x[-1] = 0 convention.
    //     This matters because s = phi2*r0^2 carries NO PQ2 dependence -- over a
    //     decane run, 49.1M terf_aux calls span only 4560 distinct s values --
    //     so the dominant ladder now runs on a vector that is cacheable across
    //     calls in a way the pmf ladder never was.
    //
    // (2) FOUR independent accumulators. MEASURED (perf annotate): a single
    //     accumulator put 31.5% of the whole kernel on ONE `addsd` -- the
    //     reduction is loop-carried, so each add waits the previous one's
    //     4-cycle latency and nothing pipelines.
    //
    // Summation order changes, so neither is bit-identical to the serial form;
    // both are gated on accuracy against the mpmath reference, not bit-equality.
    // S-SIDE LADDER CACHE.
    //
    // After the Abel rewrite every row of the ladder depends on s ALONE -- s =
    // phi2*r0^2 carries no PQ2 dependence. MEASURED on decane/terf(r0=2):
    // 7.6M terf_delta calls, and a 1024-entry direct-mapped cache keyed on the
    // s bit pattern hits 97.2% of them. (A single-entry "last s" cache hits
    // only 0.6% -- s does NOT repeat between consecutive calls, so recency is
    // the wrong policy and keying is essential.)
    //
    // Storing all (mmax+1) finished rows turns the per-call ladder -- 8 passes
    // x 41 subtractions plus the df and tail builds -- into a memcpy on 97% of
    // calls. thread_local so rayon workers never share or lock.
    struct SLadder {
        double key = -1.0;
        int m_have = -1;
        size_t n = 0;
        double rows[(TERFC_DIMM + 1) * (TERF_TAIL_IMAX + 2)];
    };
    static thread_local std::vector<SLadder> slad(1024);
    unsigned long long kb; std::memcpy(&kb, &s, 8);
    SLadder &ent = slad[(size_t)((kb ^ (kb >> 31)) & 1023)];
    const bool hit = (ent.key == s && ent.m_have >= mmax && ent.n == N);
    if (!hit) {
        for (size_t i = 0; i < N; ++i) w[i] = df[i] * tail[i];
    }
    for (int m = 0; m <= mmax; ++m) {
        if (hit) {
            std::memcpy(w, ent.rows + (size_t)m * (TERF_TAIL_IMAX + 2),
                        N * sizeof(double));
        } else {
        if (m > 0) {  // adjoint backward difference: w[i] <- w[i] - w[i+1]
            for (size_t i = 0; i + 1 < N; ++i) next[i] = w[i] - w[i + 1];
            next[N - 1] = w[N - 1];
            std::memcpy(w, next, N * sizeof(double));
        }
        std::memcpy(ent.rows + (size_t)m * (TERF_TAIL_IMAX + 2), w,
                    N * sizeof(double));
        }
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        size_t i = 0;
        for (; i + 4 <= N; i += 4) {
            a0 += row[i]     * w[i];
            a1 += row[i + 1] * w[i + 1];
            a2 += row[i + 2] * w[i + 2];
            a3 += row[i + 3] * w[i + 3];
        }
        double total = (a0 + a1) + (a2 + a3);
        for (; i < N; ++i) total += row[i] * w[i];
        D[m] = total;
    }
    if (!hit) { ent.key = s; ent.m_have = mmax; ent.n = N; }
}

// G_m(S,s) = F_m(S) - Delta_m(S,s), m = 0..mmax.
//
// Drop-in replacement for terf_G_series with the same signature and semantics.
// terf_G_series is deliberately left untouched: it is the reference the gate
// compares against.
//
// ACCURACY DOMAIN -- MEASURED, and the one caveat a reviewer must not miss.
// Validated against an independent long-double evaluation of the defining
// series (mmax = 12, S in [0.01,49]):
//    s <= 0.5 (the curvature-constrained production regime): 1.1e-11 worst
//             relative on G, and G(S,0) == F(S) BIT-FOR-BIT.
//    s >= ~20: G is NOT recoverable this way. Delta converges onto F to all
//             16 digits (at S=5, s=80: F = 3.957e-1, Delta = 3.957e-1, true
//             G = 4.7e-22), so F - Delta is pure subtractive cancellation and
//             the returned G has NO correct digits.
// This is NOT a defect in Delta -- terf_delta itself is 2.1e-11 worst relative
// over that WHOLE range, s = 80 included. It is the unavoidable conditioning of
// reconstructing a ~1e-22 quantity as the difference of two O(1) numbers.
//
// CONSEQUENCE FOR CALLERS: prefer terf_delta directly. The quantity production
// consumes is the TERFC auxiliary F - G, which IS Delta, so the cancellation
// never has to be formed at all -- and that is precisely where this
// rearrangement is strongest. Use terf_G_tail only where G itself is wanted
// AND s is small (the curvature-constrained case), and keep terf_G_series for
// the large-s regime if raw G is ever needed there.
void terf_G_tail(double S, double s, int mmax, double *G) {
    if (terf_far_field(S, s)) {
        // Same far-field shortcut the series takes: G_m -> F_m(S).
        boys_upto(mmax, S, G);
        return;
    }
    if (s > TERF_TAIL_S_MAX) {
        // Past the tail form's measured domain (see TERF_TAIL_S_MAX): direct
        // series, no F - Delta subtraction. Every s <= TERF_TAIL_S_MAX call
        // (the linked regime and every r0*omega <= 10) is unchanged below.
        if (s < TERF_SERIES_EXP_MAX && S < TERF_SERIES_EXP_MAX)
            terf_G_series(S, s, mmax, G);
        else
            terf_G_series_logspace(S, s, mmax, G);
        return;
    }
    double D[TERFC_DIMM];
    boys_upto(mmax, S, G);
    terf_delta(S, s, mmax, D);
    for (int m = 0; m <= mmax; ++m) G[m] -= D[m];
}

// -------------------------------------------------------------------------
//  terf Boys-replacement vector  A[m] = (phi/theta) * G_{m,0}(S,s).
//
//  The clean decomposition (verified to 1e-16 vs the 1e-60 oracle, see
//  terfc_lookup_reference.py + verify_terf_pref.py):
//    I[terfc] = I[coulomb] - I[terf]
//  where the terf piece is a STANDARD Coulomb-form McMurchie-Davidson integral
//  with the reduced exponent theta^2 replaced by phi^2 = 1/(1/p+1/q+1/omega^2)
//  and the Boys vector F_m(T) replaced by A[m]:
//    S = phi^2 * |P-Q|^2,   s = phi^2 * r0^2,   theta^2 = p q/(p+q),
//    A[m] = (phi/theta) * G_{m,0}(S,s).
//  The overall MD prefactor (2 pi^2.5 K)/(p q sqrt(p+q)) is IDENTICAL to the
//  Coulomb pass; the (phi/theta) factor is the ratio of the two operators'
//  fundamental normalisations (Dutoi Eq 9 vs Eq 6) and is m-independent.
//
//  For ENERGY integrals the n-index is a fixed spectator at 0 (s already carries
//  r0 through phi).
//
//  Out-of-table (S,s) — i.e. far-field S > 20 — falls back to the exact
//  Poisson-series evaluation (terf_G_series). This is NOT optional: at large
//  separation terf -> full Coulomb (it is terfc that is negligible), so
//  SKIPPING the terf subtraction leaves the full Coulomb value in the terfc
//  result and inflates far-field integrals from ~0 to 1/R magnitude. That bug
//  made (P|Q)_terfc spuriously INDEFINITE on larger systems (alkane_4+/
//  cc-pVDZ-RI at r0=0.75 A; alkane_12 at r0=1.05 A) and blew up downstream
//  RI-MP2 energies. Always returns true.
//
//  FREQUENCY, measured — the series path is NOT rare, despite reading like an
//  edge case. Instrumented on decane / cc-pVDZ + cc-pVDZ-RI (terf 3-index
//  block): 40 785 656 table hits vs 8 330 944 series fallbacks = 17.0% of all
//  terf_aux calls, and `perf` puts terf_G_series at 18.4% of total runtime
//  (second only to terf_aux itself at 29.6%). The coverage ceiling is
//  S_max = 20 across every registered table, and tight primitives on separated
//  centers clear it routinely.
//
//  So the obvious next optimization on this kernel is NOT micro-tuning the
//  interpolation further — it is extending table coverage past S = 20 (or
//  giving the series a cheaper large-S asymptotic form), which would convert
//  ~18% of runtime into ~10x-cheaper table lookups. Not attempted here: it
//  changes numerical output in the far field, so it needs its own accuracy
//  gate against the series, which is the exact reference.
// -------------------------------------------------------------------------
extern "C" { unsigned long long g_terf_tab = 0, g_terf_ser = 0; }
inline bool terf_aux(const TerfcTableSet &set, double S, double s,
                     double phi_over_theta, int mmax, double *A) {
    // Bounds (#234): every table row holds exactly TERFC_DIMM m-values (the
    // loader rejects dimm < TERFC_DIMM) and the series fallback below writes
    // into gser[TERFC_DIMM]. An mmax at or past that depth would read past
    // each node's m-row (and past the table at the last node) and overflow
    // gser on the stack. The MD callers already cap Ltot; this is the guard
    // for everyone else, notably the libint2 hook, whose mmax comes from
    // libint2 (braket rank x the engine's max_L).
    if (mmax < 0 || mmax >= TERFC_DIMM) return false;
    // Fast path: every m shares the SAME (S, s), so the table selection, the
    // node windows and the Lagrange WEIGHTS are identical across m -- only the
    // tabulated values differ. The old loop called interp_G once per m, which
    // recomputed all of that mmax+1 times; lagrange_1d is O(K^2) with a divide
    // in its inner loop and runs 11 times per interp_G, so that redundancy
    // dominated the terf kernel (measured: terf eri3 31.5 s vs Coulomb 0.54 s
    // on decane/cc-pVDZ+RI).
    //
    // Hoist everything (S, s)-dependent, then loop m innermost over a plain
    // weighted sum of table reads. Numerically this is the SAME interpolation:
    // same nodes, same weights, same summation order over (a, c) -- the weights
    // are merely computed once instead of mmax+1 times. Pinned bit-identical
    // against the reference path by tests/terf_table_interp_identity.rs.
    {
        const TerfcTable *tbl = nullptr;
        for (const auto &t : set.tables) {
            if (t.covers(S, s)) { tbl = &t; break; }
        }
        if (tbl) {
            // K=10 per Dutoi. MEASURED 2026-09-15 vs the exact Poisson series:
            // K=10 -> 1.7e-9, K=8 -> 5.6e-7, K=6 -> 1.8e-4, K=4 -> 1.0e-1.
            // Smooth geometric convergence (~24x per step), so this is real
            // Lagrange behaviour, not sampling noise. RI-MP2 needs ~1e-9 on the
            // kernel for uHa energies, so 10 is the MINIMUM usable order --
            // lowering it is not a speed/accuracy tradeoff, it is a broken
            // kernel. See tests/terf_interp_accuracy.rs.
            const int K = 10;
            const int nS = tbl->nS, ns = tbl->ns;
            const double fS = S / tbl->delta_S;
            const double fs = s / tbl->delta_s;
            auto window = [](double f, int N, int Kw) -> int {
                if (N < Kw) return 0;
                int i0 = (int)std::floor(f) - Kw / 2 + 1;
                if (i0 < 0) i0 = 0;
                if (i0 > N - Kw) i0 = N - Kw;
                return i0;
            };
            const int K_S = std::min(K, nS);
            const int K_s = std::min(K, ns);
            const int iS0 = window(fS, nS, K_S);
            const int is0 = window(fs, ns, K_s);

            // Lagrange cardinal weights on consecutive-integer nodes. Computed
            // exactly as lagrange_1d does (same factor order), so the products
            // below reproduce its arithmetic term by term.
            double wS[16], ws[16];
            for (int j = 0; j < K_S; ++j) {
                const double xj = iS0 + j;
                double term = 1.0;
                for (int k = 0; k < K_S; ++k) {
                    if (k == j) continue;
                    const double xk = iS0 + k;
                    term *= (fS - xk) / (xj - xk);
                }
                wS[j] = term;
            }
            for (int j = 0; j < K_s; ++j) {
                const double xj = is0 + j;
                double term = 1.0;
                for (int k = 0; k < K_s; ++k) {
                    if (k == j) continue;
                    const double xk = is0 + k;
                    term *= (fs - xk) / (xj - xk);
                }
                ws[j] = term;
            }

            // n is ALWAYS 0 at every call site, so index the row directly and
            // walk m with the table's m-stride instead of re-deriving the
            // offset per lookup.
            __atomic_fetch_add(&g_terf_tab, 1, __ATOMIC_RELAXED);
            const int dimn = tbl->dimn;
            for (int m = 0; m <= mmax; ++m) {
                double acc = 0.0;
                for (int a = 0; a < K_S; ++a) {
                    const int iS = iS0 + a;
                    double rowacc = 0.0;
                    for (int c = 0; c < K_s; ++c) {
                        rowacc += ws[c] * tbl->data[((((size_t)iS * ns) + (is0 + c)) * tbl->dimm + m) * dimn];
                    }
                    acc += wS[a] * rowacc;
                }
                A[m] = phi_over_theta * acc;
            }
            return true;
        }
    }
    // Outside all tables: exact series (S > 20 at any s; s > 80 only with a
    // decoupled omega beyond the last table's range).
    __atomic_fetch_add(&g_terf_ser, 1, __ATOMIC_RELAXED);
    double gser[TERFC_DIMM];
    // ROUTE to the tail form. Identical semantics to terf_G_series (verified:
    // 243-sample sweep agrees to 2.7e-12 on G and 5.3e-11 on Delta, both
    // inside the float64 series' own 1e-14..3.8e-11 error band), but it sums
    // only ~I terms set by s rather than N = S + 12*sqrt(S) + 60 set by S.
    // Guarded by FERRIC_TERF_TAIL=0 so the old path stays one env var away.
    static const bool use_tail = [](){
        const char *e = ferric_getenv("FERRIC_TERF_TAIL");
        return !(e && e[0] == '0');
    }();
    if (use_tail) terf_G_tail(S, s, mmax, gser);
    else          terf_G_series(S, s, mmax, gser);
    for (int m = 0; m <= mmax; ++m) A[m] = phi_over_theta * gser[m];
    return true;
}


/* ==========================================================================
 *  The terf kernel as a libint2 core evaluator
 *
 *  terf_gm_eval_impl is the argument-mapping core of a libint2
 *  `os_core_ints::terf_gm_eval<Real>`. libint2 hands a core evaluator
 *  (Gm, rho, T, mmax, <oper params>); terf_aux needs (S, s, phi_over_theta).
 *  The map, with theta2 == libint2's rho and T == theta2 * PQ2:
 *
 *      phi2           = rho * omega^2 / (rho + omega^2)
 *      S              = phi2 * PQ2   = T * (phi2 / rho)
 *      s              = phi2 * r0^2
 *      phi_over_theta = sqrt(phi2 / rho)
 *
 *  Nothing here is new numerics -- it is the SAME terf_aux on arguments
 *  recovered from libint2's convention. The gate
 *  scf_terf_gm_eval_matches_terf_aux() proves that claim bit-for-bit before a
 *  single libint2 header is patched. If it ever fails, the mapping is wrong
 *  and the port must stop.
 * ========================================================================== */
inline bool terf_gm_eval_impl(const TerfcTableSet &set, double rho, double T,
                              int mmax, double omega, double r0, double *Gm) {
    if (!(rho > 0.0) || !(omega > 0.0)) return false;
    const double omega2 = omega * omega;
    const double phi2 = rho * omega2 / (rho + omega2);
    // Recover PQ2 and form S exactly as compute_cart_eri3 does (S = phi2*PQ2),
    // NOT as T*(phi2/rho). The two are algebraically identical but round
    // differently: measured 32/336 sample points differ by up to 7.1e-15,
    // which propagated to 242/3024 mismatches in the gate. Matching the
    // reference's expression keeps the port bit-identical, so the gate tests
    // the MAPPING rather than a choice of floating-point association.
    const double PQ2 = T / rho;
    const double S = phi2 * PQ2;
    const double s = phi2 * r0 * r0;
    const double phi_over_theta = std::sqrt(phi2 / rho);
    return terf_aux(set, S, s, phi_over_theta, mmax, Gm);
}


#ifdef FERRIC_LIBINT2_TERF
/* Host hook for libint2's Operator::terf core evaluator (STEP 4).
 *
 * libint2 must not own the multi-MB interpolation tables, so terf_gm_eval calls
 * back here. Signature is fixed by libint2::os_core_ints::terf_gm_eval::hook_type.
 * Returns false only if the tables are unavailable.
 *
 * Thread-safety: the hook evaluates with the table set its CALLER published in
 * t_terf_hook_tables (the engine's own terfc_tables, via
 * FERRIC_TERF_HOOK_SCOPE in every scf_compute_* entry point). It never touches
 * the process-global cache g_terfc_tables: copying that shared_ptr here,
 * unlocked, raced get_terfc_tables reassigning it under terfc_tables_mutex
 * when a different table directory was loaded (the same unlocked-copy-vs-
 * replace use-after-free as libint2's core-evaluator singletons), and it also
 * evaluated with the LAST-loaded set instead of the engine's. The tables are
 * immutable once loaded and terf_gm_eval_impl only reads them.
 */
// Test-only fault injection (scf_terf_libint2_inject_hook_fault).
std::atomic<bool> g_terf_hook_fault{false};

bool ferric_terf_libint2_hook(double rho, double T, int mmax, double omega,
                              double r0, double *Gm) {
    // Second line of defence behind the max_L refusal in
    // scf_engine_create_terf_libint2 (#234). The tables and terf_aux's series
    // buffer are TERFC_DIMM deep, so an mmax at or past that depth cannot be
    // evaluated. Returning false is NOT safe here: the patched libint2
    // evaluator answers a false hook by zero-filling Gm, which would turn the
    // refusal into silently wrong integrals. Throw instead. The hook runs
    // inside libint2's compute call, under the try/catch of every
    // scf_compute_* entry point, so this surfaces as SCF_EINTERNAL and never
    // unwinds across the C ABI.
    //
    // The same applies to every other way this hook can fail: a false return
    // is a silent zero, so each failure throws.
    if (g_terf_hook_fault.load(std::memory_order_relaxed)) {
        throw std::runtime_error("terf libint2 hook: injected fault (test only)");
    }
    if (mmax < 0 || mmax >= TERFC_DIMM) {
        throw std::out_of_range(
            "terf libint2 hook: mmax " + std::to_string(mmax) +
            " is outside the table depth [0, " + std::to_string(TERFC_DIMM) + ")");
    }
    const TerfcTableSet *set = t_terf_hook_tables;
    if (!set) {
        throw std::runtime_error(
            "terf libint2 hook: no engine table set in scope (called outside an "
            "scf_compute_* entry point)");
    }
    if (!terf_gm_eval_impl(*set, rho, T, mmax, omega, r0, Gm)) {
        // terf_gm_eval_impl only declines rho <= 0 or omega <= 0 (or NaN).
        throw std::invalid_argument("terf libint2 hook: needs rho > 0 and omega > 0");
    }

    /* PREFACTOR CONVENTION -- the reason the first cut was ~200x off.
     *
     * Two independent mismatches had to be undone here:
     *
     * 1. terf_aux returns `sqrt(phi2/rho) * G_m`, a CONSTANT-in-m factor, and
     *    libint2 separately applies its own `pfac = K12*sqrt(gammapq)/gammapq`
     *    after this hook returns. Returning the baked-in factor double-counts.
     *
     * 2. Deeper: the MD driver feeds `alpha_R = phi2` (NOT rho) into its own
     *    Hermite-R recursion, so its reduced exponent differs from libint2's.
     *    libint2's generated recurrences are hardwired to rho, and the way
     *    every other attenuated operator reconciles that is an M-DEPENDENT
     *    power -- erf_coulomb_gm_eval scales by (w2/(w2+rho))^(m+1/2).
     *
     * So convert to libint2's convention: strip terf_aux's constant factor and
     * apply (phi2/rho)^(m+1/2) instead. At m=3 the two differ by 27x-3.6e4x
     * over the rho/omega range in play, which brackets the 1.989e2 the gate saw.
     */
    const double omega2 = omega * omega;
    const double phi2 = rho * omega2 / (rho + omega2);
    const double ratio = phi2 / rho;
    const double inv_const = 1.0 / std::sqrt(ratio);   // undo terf_aux's factor
    double pow_m = std::sqrt(ratio);                   // (ratio)^(m+1/2), m=0
    for (int m = 0; m <= mmax; ++m, pow_m *= ratio) {
        Gm[m] *= inv_const * pow_m;
    }
    return true;
}
#endif

} // anonymous namespace

/* --------------------------------------------------------------------------
 *  Cartesian Obara-Saika 3-center engine for the terfc operator.
 *
 *  We compute the Cartesian block (P_cart | a_cart b_cart) for one primitive
 *  combination via McMurchie-Davidson. For Coulomb (use_boys) the Boys vector is
 *  F_m(T) with reduced exponent theta^2; for terf the Boys vector is the
 *  tabulated A_m = (phi/theta) G_{m,0}(S,s) with reduced exponent phi^2 (see
 *  terf_aux). Cartesian component ordering follows libint's FOR_CART macro so
 *  that libint2::solidharmonics::tform_* produces byte-compatible spherical
 *  output.
 *
 *  Reference scheme (aux P is one "electron", the obs pair a,b the other):
 *    Treat as a 3-center (P | a b). Build [P|ab] by:
 *      (1) vertical recurrence on P (the aux/bra) building [e0|s s] with the
 *          A_m auxiliaries, then
 *      (2) electron-transfer / horizontal recurrence to move angular momentum
 *          onto a and b.
 *  For clarity and correctness we use the McMurchie-Davidson-free OS form.
 * -------------------------------------------------------------------------- */

#include <libint2/cgshell_ordering.h>

namespace {

// Enumerate Cartesian components (lx,ly,lz) for angular momentum L in libint's
// FOR_CART order. Returns list of (lx,ly,lz).
void cart_components(int L, std::vector<std::array<int,3>> &out) {
    out.clear();
    int i, j, k;
    FOR_CART(i, j, k, L)
        out.push_back({i, j, k});
    END_FOR_CART
}

// --------------------------------------------------------------------------
//  McMurchie-Davidson Hermite-expansion 3-center / 2-center engine.
//
//  We compute the Cartesian block over *unnormalized* Cartesian monomials
//  x^lx y^ly z^lz exp(-a r^2) -- i.e. the same "unnormalized Cartesian" that
//  libint2::solidharmonics feeds its cart->pure transform. Each primitive
//  carries the libint-renormalized radial coefficient contr[0].coeff[p]
//  (identical radial factor for every Cartesian component of a shell), so
//  applying libint2's solidharmonics::coeff() reproduces the pure integrals
//  byte-for-byte.
//
//  The ONLY operator-specific input is the Boys-order vector: Coulomb uses
//  F_m(T); terfc uses A[m] = G_{m,0}(S,s). Both plug into the identical
//  Hermite-Coulomb R_{tuv} recurrence below.
// --------------------------------------------------------------------------

// Hermite expansion coefficients E^{i,j}_t for one Cartesian direction.
// Product of two 1D Gaussians (exp a at Ax, exp b at Bx). p=a+b, mu=a*b/p.
// E[i][j][t], i in 0..li, j in 0..lj, t in 0..(li+lj). Recurrence (Helgaker).
struct HermiteE {
    int li, lj;
    std::vector<double> e;  // (li+1)*(lj+1)*(li+lj+1)
    inline int idx(int i, int j, int t) const {
        return (i * (lj + 1) + j) * (li + lj + 1) + t;
    }
    inline double at(int i, int j, int t) const {
        if (t < 0 || t > i + j) return 0.0;
        return e[idx(i, j, t)];
    }
};

void build_hermite_E(double a, double b, double Ax, double Bx, int li, int lj,
                     HermiteE &H) {
    H.li = li;
    H.lj = lj;
    const double p = a + b;
    const double mu = a * b / p;
    const double AB = Ax - Bx;
    const double Px = (a * Ax + b * Bx) / p;
    const double PA = Px - Ax;
    const double PB = Px - Bx;
    const int tmax = li + lj;
    H.e.assign((size_t)(li + 1) * (lj + 1) * (tmax + 1), 0.0);
    auto set = [&](int i, int j, int t, double v) { H.e[H.idx(i, j, t)] = v; };
    auto get = [&](int i, int j, int t) -> double {
        if (t < 0 || t > i + j) return 0.0;
        return H.e[H.idx(i, j, t)];
    };
    set(0, 0, 0, std::exp(-mu * AB * AB));
    // Increment i first (j=0), then increment j.
    for (int i = 0; i <= li; ++i) {
        for (int j = 0; j <= lj; ++j) {
            if (i == 0 && j == 0) continue;
            for (int t = 0; t <= i + j; ++t) {
                double v = 0.0;
                if (i > 0) {
                    // lower i by one
                    v += (1.0 / (2.0 * p)) * get(i - 1, j, t - 1);
                    v += PA * get(i - 1, j, t);
                    v += (t + 1) * get(i - 1, j, t + 1);
                } else {
                    // lower j by one
                    v += (1.0 / (2.0 * p)) * get(i, j - 1, t - 1);
                    v += PB * get(i, j - 1, t);
                    v += (t + 1) * get(i, j - 1, t + 1);
                }
                set(i, j, t, v);
            }
        }
    }
}

// Hermite Coulomb integrals R_{tuv} built from a Boys-order vector Fn[0..tot].
// PQ = P - Q; alpha = reduced exponent theta; Rpc = |PQ|^2 already folded into Fn.
// Standard downward recurrence (Helgaker 9.9.18-20).
struct HermiteR {
    int tmax;
    std::vector<double> r;  // (tmax+1)^3, index (t,u,v)
    inline int idx(int t, int u, int v) const {
        return (t * (tmax + 1) + u) * (tmax + 1) + v;
    }
    inline double at(int t, int u, int v) const {
        if (t < 0 || u < 0 || v < 0) return 0.0;
        return r[idx(t, u, v)];
    }
};

// Build R_{tuv} for t+u+v <= L. Fn must hold the (already prefactor-free)
// Boys-order auxiliary A_n = (-2 theta)^n * <base>_n; here we pass the vector
// scaled so that R^{0}_{000..n} = Fn[n]. We use the auxiliary-index recurrence.
void build_hermite_R(int L, double theta, double PQx, double PQy, double PQz,
                     const double *Fn, HermiteR &R) {
    R.tmax = L;
    const int dim = (L + 1) * (L + 1) * (L + 1);
    // Auxiliary R^{n}_{tuv}; we only need R^{0}. Store per-n scratch.
    // R^{n}_{000} = (-2 theta)^n Fn[n].
    std::vector<double> Rn((size_t)(L + 1) * dim, 0.0);
    auto RIDX = [&](int n, int t, int u, int v) {
        return (size_t)n * dim + (size_t)(t * (L + 1) + u) * (L + 1) + v;
    };
    double fac = 1.0;
    for (int n = 0; n <= L; ++n) {
        Rn[RIDX(n, 0, 0, 0)] = fac * Fn[n];
        fac *= (-2.0 * theta);
    }
    // Build up t+u+v from 1..L. R^{n}_{t+1,u,v} = t*R^{n+1}_{t-1,u,v} + PQx*R^{n+1}_{t,u,v}
    for (int tot = 1; tot <= L; ++tot) {
        for (int t = 0; t <= tot; ++t) {
            for (int u = 0; u <= tot - t; ++u) {
                int v = tot - t - u;
                for (int n = 0; n <= L - tot; ++n) {
                    double val = 0.0;
                    if (t > 0) {
                        val = PQx * Rn[RIDX(n + 1, t - 1, u, v)];
                        if (t > 1) val += (t - 1) * Rn[RIDX(n + 1, t - 2, u, v)];
                    } else if (u > 0) {
                        val = PQy * Rn[RIDX(n + 1, t, u - 1, v)];
                        if (u > 1) val += (u - 1) * Rn[RIDX(n + 1, t, u - 2, v)];
                    } else { // v > 0
                        val = PQz * Rn[RIDX(n + 1, t, u, v - 1)];
                        if (v > 1) val += (v - 1) * Rn[RIDX(n + 1, t, u, v - 2)];
                    }
                    Rn[RIDX(n, t, u, v)] = val;
                }
            }
        }
    }
    R.r.assign(dim, 0.0);
    for (int t = 0; t <= L; ++t)
        for (int u = 0; u <= L; ++u)
            for (int v = 0; v <= L; ++v)
                if (t + u + v <= L)
                    R.r[R.idx(t, u, v)] = Rn[RIDX(0, t, u, v)];
}

// Solid-harmonic (cart->pure) transform matching libint2 for one shell axis.
// Given a Cartesian block of dimension (ncart_row x rest), transform the row
// axis to pure if pure_row; layout is row-major [cart_row][rest].
// We provide simple explicit transforms for the three shells.

// Number of cartesian / pure functions.
inline int ncart_of(int L) { return (L + 1) * (L + 2) / 2; }
inline int npure_of(int L) { return 2 * L + 1; }

// Total angular momentum the MD paths can serve: their Fn / Boys / terf-aux
// buffers are TERFC_DIMM deep (m = 0..Ltot). Entry points call these BEFORE
// computing and return SCF_EINVAL, so the refusal is a status the Rust side
// reports (Err / panic), never a "screened" zero block. eri3 reaches it at
// lP+lA+lB = 24 (e.g. three l = 8 shells), eri2 at lP+lQ = 24 (two l = 12).
inline bool eri3_Ltot_exceeds_tables(const Shell &shP, const Shell &shA,
                                     const Shell &shB) {
    return shP.contr[0].l + shA.contr[0].l + shB.contr[0].l >= TERFC_DIMM;
}
inline bool eri2_Ltot_exceeds_tables(const Shell &shP, const Shell &shQ) {
    return shP.contr[0].l + shQ.contr[0].l >= TERFC_DIMM;
}

// Belt-and-braces stop inside the MD kernels, behind the entry-point checks.
// Throws (caught by every extern "C" entry point as SCF_EINTERNAL) instead of
// returning false, because false means "screened" to the callers and would
// hand back zeros for a block that was merely too high-L.
[[noreturn]] inline void md_Ltot_overflow(int Ltot) {
    throw std::out_of_range("terf MD kernel: total angular momentum " +
                            std::to_string(Ltot) + " reaches the table depth " +
                            std::to_string(TERFC_DIMM));
}

// Compute the terfc (or Coulomb, if use_boys) Cartesian 3-center block
// (P_cart | a_cart b_cart), contracted over primitives, into out_cart
// (row-major [ncartP][ncartA][ncartB]).
//
// tables/r0/omega used only when use_boys==false (terfc path).
// Returns false if every primitive contribution was screened out of the tables.
bool compute_cart_eri3(const Shell &shP, const Shell &shA, const Shell &shB,
                       const TerfcTableSet *tables, double omega, double r0,
                       bool use_boys, std::vector<double> &out_cart) {
    const int lP = shP.contr[0].l;
    const int lA = shA.contr[0].l;
    const int lB = shB.contr[0].l;
    const int Ltot = lP + lA + lB;
    if (Ltot >= TERFC_DIMM) md_Ltot_overflow(Ltot);   // Fn[TERFC_DIMM] below
    const int ncP = ncart_of(lP), ncA = ncart_of(lA), ncB = ncart_of(lB);
    out_cart.assign((size_t)ncP * ncA * ncB, 0.0);

    std::vector<std::array<int, 3>> compP, compA, compB;
    cart_components(lP, compP);
    cart_components(lA, compA);
    cart_components(lB, compB);

    const auto &AO = shA.O;
    const auto &BO = shB.O;
    const auto &PO = shP.O;

    const double omega2 = omega * omega;
    const double r02 = r0 * r0;
    bool any = false;

    // Loop obs pair primitives (a,b) then aux primitive P.
    for (size_t pa = 0; pa < shA.alpha.size(); ++pa) {
        const double a = shA.alpha[pa];
        const double ca = shA.contr[0].coeff[pa];
        for (size_t pb = 0; pb < shB.alpha.size(); ++pb) {
            const double b = shB.alpha[pb];
            const double cb = shB.contr[0].coeff[pb];
            const double q = a + b;
            const double Qx = (a * AO[0] + b * BO[0]) / q;
            const double Qy = (a * AO[1] + b * BO[1]) / q;
            const double Qz = (a * AO[2] + b * BO[2]) / q;
            // NOTE: the Gaussian-product factor exp(-(ab/q)|A-B|^2) is already
            // carried by the Hermite E-coefficients below (E_x(0,0,0)*E_y*E_z =
            // exp(-mu|AB|^2)); do NOT multiply it in again here.
            const double cab = ca * cb;

            // Hermite E-coefficients for the obs pair, per direction.
            HermiteE Ex, Ey, Ez;
            build_hermite_E(a, b, AO[0], BO[0], lA, lB, Ex);
            build_hermite_E(a, b, AO[1], BO[1], lA, lB, Ey);
            build_hermite_E(a, b, AO[2], BO[2], lA, lB, Ez);

            for (size_t pp = 0; pp < shP.alpha.size(); ++pp) {
                const double p = shP.alpha[pp];
                const double cP = shP.contr[0].coeff[pp];
                // aux P is a single Gaussian: Hermite expansion of a monomial at
                // its own center (partner = phantom s at same center).
                HermiteE EPx, EPy, EPz;
                build_hermite_E(p, 0.0, PO[0], PO[0], lP, 0, EPx);
                build_hermite_E(p, 0.0, PO[1], PO[1], lP, 0, EPy);
                build_hermite_E(p, 0.0, PO[2], PO[2], lP, 0, EPz);

                // theta2 = Coulomb reduced exponent (p q/(p+q)); phi2 folds in
                // 1/omega^2 for the terf piece. The MD R-recurrence uses whichever
                // reduced exponent matches the operator (theta2 for Coulomb F_m,
                // phi2 for terf G_m). See terf_aux() for the decomposition.
                const double theta2 = p * q / (p + q);
                const double PQx = PO[0] - Qx;
                const double PQy = PO[1] - Qy;
                const double PQz = PO[2] - Qz;
                const double PQ2 = PQx * PQx + PQy * PQy + PQz * PQz;

                double alpha_R;             // reduced exponent for build_hermite_R
                double Fn[TERFC_DIMM];      // Boys / terf-aux vector
                if (use_boys) {
                    alpha_R = theta2;
                    boys_upto(Ltot, theta2 * PQ2 /* Boys T */, Fn);
                } else {
                    // phi^2 = 1/(1/p + 1/q + 1/omega^2) = theta2*omega2/(theta2+omega2)
                    const double phi2 = theta2 * omega2 / (theta2 + omega2);
                    const double S = phi2 * PQ2;
                    const double s = phi2 * r02;
                    const double phi_over_theta = std::sqrt(phi2 / theta2);
                    // terf_aux always succeeds (table interp, or exact series
                    // for far-field S > 20); the guard is defensive only.
                    // Skipping here would leave the full Coulomb value
                    // un-subtracted (terf -> 1/r at large r, NOT negligible).
                    if (!terf_aux(*tables, S, s, phi_over_theta, Ltot, Fn)) md_Ltot_overflow(Ltot);
                    alpha_R = phi2;
                }

                const double pref =
                    2.0 * std::pow(M_PI, 2.5) / (p * q * std::sqrt(p + q));
                const double scale = pref * cab * cP;

                HermiteR R;
                build_hermite_R(Ltot, alpha_R, PQx, PQy, PQz, Fn, R);
                any = true;

                // Assemble Cartesian integrals.
                // (P_cart | a_cart b_cart) = scale *
                //   sum_{t'u'v'} EP_{t'} * sum_{tuv} Eab_{tuv} * (-1)^{t+u+v}
                //     * R_{t'+t, u'+u, v'+v}
                for (int ip = 0; ip < ncP; ++ip) {
                    const int px = compP[ip][0], py = compP[ip][1], pz = compP[ip][2];
                    for (int ia = 0; ia < ncA; ++ia) {
                        const int ax = compA[ia][0], ay = compA[ia][1], az = compA[ia][2];
                        for (int ib = 0; ib < ncB; ++ib) {
                            const int bx = compB[ib][0], by = compB[ib][1], bz = compB[ib][2];
                            double sum = 0.0;
                            for (int tp = 0; tp <= px; ++tp) {
                                const double eptx = EPx.at(px, 0, tp);
                                if (eptx == 0.0) continue;
                                for (int up = 0; up <= py; ++up) {
                                    const double epty = EPy.at(py, 0, up);
                                    if (epty == 0.0) continue;
                                    for (int vp = 0; vp <= pz; ++vp) {
                                        const double eptz = EPz.at(pz, 0, vp);
                                        if (eptz == 0.0) continue;
                                        const double eP = eptx * epty * eptz;
                                        for (int t = 0; t <= ax + bx; ++t) {
                                            const double ex = Ex.at(ax, bx, t);
                                            if (ex == 0.0) continue;
                                            for (int u = 0; u <= ay + by; ++u) {
                                                const double ey = Ey.at(ay, by, u);
                                                if (ey == 0.0) continue;
                                                for (int v = 0; v <= az + bz; ++v) {
                                                    const double ez = Ez.at(az, bz, v);
                                                    if (ez == 0.0) continue;
                                                    const double eab = ex * ey * ez;
                                                    const double sgn =
                                                        ((t + u + v) & 1) ? -1.0 : 1.0;
                                                    sum += eP * eab * sgn *
                                                           R.at(tp + t, up + u, vp + v);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            out_cart[((size_t)ip * ncA + ia) * ncB + ib] += scale * sum;
                        }
                    }
                }
            }
        }
    }
    return any;
}

// 2-center metric (P | Q): both are single aux Gaussians (phantom s partner).
// Same MD scheme with the "ket" being a single Gaussian Q.
bool compute_cart_eri2(const Shell &shP, const Shell &shQ,
                       const TerfcTableSet *tables, double omega, double r0,
                       bool use_boys, std::vector<double> &out_cart) {
    const int lP = shP.contr[0].l;
    const int lQ = shQ.contr[0].l;
    const int Ltot = lP + lQ;
    if (Ltot >= TERFC_DIMM) md_Ltot_overflow(Ltot);   // Fn[TERFC_DIMM] below
    const int ncP = ncart_of(lP), ncQ = ncart_of(lQ);
    out_cart.assign((size_t)ncP * ncQ, 0.0);

    std::vector<std::array<int, 3>> compP, compQ;
    cart_components(lP, compP);
    cart_components(lQ, compQ);

    const auto &PO = shP.O;
    const auto &QO = shQ.O;
    const double omega2 = omega * omega;
    const double r02 = r0 * r0;
    bool any = false;

    for (size_t pp = 0; pp < shP.alpha.size(); ++pp) {
        const double p = shP.alpha[pp];
        const double cP = shP.contr[0].coeff[pp];
        HermiteE EPx, EPy, EPz;
        build_hermite_E(p, 0.0, PO[0], PO[0], lP, 0, EPx);
        build_hermite_E(p, 0.0, PO[1], PO[1], lP, 0, EPy);
        build_hermite_E(p, 0.0, PO[2], PO[2], lP, 0, EPz);
        for (size_t pq = 0; pq < shQ.alpha.size(); ++pq) {
            const double q = shQ.alpha[pq];
            const double cQ = shQ.contr[0].coeff[pq];
            HermiteE EQx, EQy, EQz;
            build_hermite_E(q, 0.0, QO[0], QO[0], lQ, 0, EQx);
            build_hermite_E(q, 0.0, QO[1], QO[1], lQ, 0, EQy);
            build_hermite_E(q, 0.0, QO[2], QO[2], lQ, 0, EQz);

            const double theta2 = p * q / (p + q);
            const double PQx = PO[0] - QO[0];
            const double PQy = PO[1] - QO[1];
            const double PQz = PO[2] - QO[2];
            const double PQ2 = PQx * PQx + PQy * PQy + PQz * PQz;

            double alpha_R;
            double Fn[TERFC_DIMM];
            if (use_boys) {
                alpha_R = theta2;
                boys_upto(Ltot, theta2 * PQ2 /* Boys T */, Fn);
            } else {
                const double phi2 = theta2 * omega2 / (theta2 + omega2);
                const double S = phi2 * PQ2;
                const double s = phi2 * r02;
                const double phi_over_theta = std::sqrt(phi2 / theta2);
                // Always succeeds (table or exact far-field series); defensive.
                if (!terf_aux(*tables, S, s, phi_over_theta, Ltot, Fn)) md_Ltot_overflow(Ltot);
                alpha_R = phi2;
            }
            const double pref =
                2.0 * std::pow(M_PI, 2.5) / (p * q * std::sqrt(p + q));
            const double scale = pref * cP * cQ;

            HermiteR R;
            build_hermite_R(Ltot, alpha_R, PQx, PQy, PQz, Fn, R);
            any = true;

            for (int ip = 0; ip < ncP; ++ip) {
                const int px = compP[ip][0], py = compP[ip][1], pz = compP[ip][2];
                for (int iq = 0; iq < ncQ; ++iq) {
                    const int qx = compQ[iq][0], qy = compQ[iq][1], qz = compQ[iq][2];
                    double sum = 0.0;
                    for (int tp = 0; tp <= px; ++tp) {
                        const double eptx = EPx.at(px, 0, tp);
                        if (eptx == 0.0) continue;
                        for (int up = 0; up <= py; ++up) {
                            const double epty = EPy.at(py, 0, up);
                            if (epty == 0.0) continue;
                            for (int vp = 0; vp <= pz; ++vp) {
                                const double eptz = EPz.at(pz, 0, vp);
                                if (eptz == 0.0) continue;
                                const double eP = eptx * epty * eptz;
                                for (int tq = 0; tq <= qx; ++tq) {
                                    const double eqx = EQx.at(qx, 0, tq);
                                    if (eqx == 0.0) continue;
                                    for (int uq = 0; uq <= qy; ++uq) {
                                        const double eqy = EQy.at(qy, 0, uq);
                                        if (eqy == 0.0) continue;
                                        for (int vq = 0; vq <= qz; ++vq) {
                                            const double eqz = EQz.at(qz, 0, vq);
                                            if (eqz == 0.0) continue;
                                            const double eQ = eqx * eqy * eqz;
                                            const double sgn =
                                                ((tq + uq + vq) & 1) ? -1.0 : 1.0;
                                            sum += eP * eQ * sgn *
                                                   R.at(tp + tq, up + uq, vp + vq);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out_cart[(size_t)ip * ncQ + iq] += scale * sum;
                }
            }
        }
    }
    return any;
}

// --------------------------------------------------------------------------
//  First nuclear derivatives of the MD 3-center / 2-center integrals.
//
//  The derivative of a primitive Cartesian Gaussian with respect to its own
//  centre is a combination of the same Gaussian one angular-momentum unit up
//  and down (`book/src/03-integrals/03-derivatives.md#integrals-derivatives`):
//
//      d/dA_x [ x_A^i e^{-a x_A^2} ] = 2a x_A^{i+1} e^{-a x_A^2} - i x_A^{i-1} e^{-a x_A^2}.
//
//  In the Hermite form this is the same linear combination of the E
//  coefficients, so the derivative of an E table is
//      dE^{i,j}_t/dA_x = 2a E^{i+1,j}_t - i E^{i-1,j}_t   (t <= i+j+1),
//  and the operator enters only through R_{tuv}, now needed to t+u+v <= Ltot+1.
//  Nothing here depends on the operator: the same tables give Coulomb, terf
//  and terfc, which is what lets the Coulomb branch be checked against
//  libint2's derivative engine.
//
//  The aux centre P and the bra centre A are differentiated explicitly; the
//  ket centre B follows from translational invariance, dB = -(dP + dA), since
//  each kernel depends on r12 only.
// --------------------------------------------------------------------------

// Which kernel an MD derivative pass contracts: Coulomb (Boys F_m), terf
// (the table G_m), or terfc = Coulomb - terf, formed on the Hermite R table
// before the contraction (both pieces share the same E coefficients and the
// same prefactor, so subtracting R is the same as subtracting the integrals).
enum class MdKernel { Coulomb = 0, Terf = 1, Terfc = 2 };

// A 1-D Hermite table T(i, j, t) with i <= ni, j <= nj and t <= i + j + extra.
// Out-of-range indices read as zero.
struct HermiteTab {
    int ni = 0, nj = 0, nt = 0;
    std::vector<double> v;
    void init(int ni_, int nj_, int extra) {
        ni = ni_;
        nj = nj_;
        nt = ni_ + nj_ + extra;
        v.assign((size_t)(ni + 1) * (nj + 1) * (nt + 1), 0.0);
    }
    inline double at(int i, int j, int t) const {
        if (i < 0 || j < 0 || t < 0 || i > ni || j > nj || t > nt) return 0.0;
        return v[((size_t)i * (nj + 1) + j) * (nt + 1) + t];
    }
    inline void set(int i, int j, int t, double x) {
        v[((size_t)i * (nj + 1) + j) * (nt + 1) + t] = x;
    }
};

// Value table (i <= li, j <= lj) copied out of an E table built to (li+1, lj+1).
void hermite_value_tab(const HermiteE &H, int li, int lj, HermiteTab &T) {
    T.init(li, lj, 0);
    for (int i = 0; i <= li; ++i)
        for (int j = 0; j <= lj; ++j)
            for (int t = 0; t <= i + j; ++t) T.set(i, j, t, H.at(i, j, t));
}

// d/d(first centre) of an E table built to (li+1, lj): 2a E^{i+1,j} - i E^{i-1,j}.
void hermite_deriv_first(const HermiteE &H, double a, int li, int lj, HermiteTab &T) {
    T.init(li, lj, 1);
    for (int i = 0; i <= li; ++i)
        for (int j = 0; j <= lj; ++j)
            for (int t = 0; t <= i + j + 1; ++t) {
                double x = 2.0 * a * H.at(i + 1, j, t);
                if (i > 0) x -= i * H.at(i - 1, j, t);
                T.set(i, j, t, x);
            }
}

// Contract one Cartesian block of the 3-center form
//   sum_{t'u'v'} P_x P_y P_z sum_{tuv} X Y Z (-1)^{t+u+v} R_{t'+t, u'+u, v'+v}
// into out (row-major [ncP][ncA][ncB]), times `scale`.
void md_contract3(const std::vector<std::array<int, 3>> &compP,
                  const std::vector<std::array<int, 3>> &compA,
                  const std::vector<std::array<int, 3>> &compB,
                  const HermiteTab &Px, const HermiteTab &Py, const HermiteTab &Pz,
                  const HermiteTab &X, const HermiteTab &Y, const HermiteTab &Z,
                  const HermiteR &R, double scale, double *out) {
    const int ncA = (int)compA.size(), ncB = (int)compB.size();
    for (size_t ip = 0; ip < compP.size(); ++ip) {
        const int px = compP[ip][0], py = compP[ip][1], pz = compP[ip][2];
        for (int ia = 0; ia < ncA; ++ia) {
            const int ax = compA[ia][0], ay = compA[ia][1], az = compA[ia][2];
            for (int ib = 0; ib < ncB; ++ib) {
                const int bx = compB[ib][0], by = compB[ib][1], bz = compB[ib][2];
                double sum = 0.0;
                for (int tp = 0; tp <= px + 1; ++tp) {
                    const double e1 = Px.at(px, 0, tp);
                    if (e1 == 0.0) continue;
                    for (int up = 0; up <= py + 1; ++up) {
                        const double e2 = Py.at(py, 0, up);
                        if (e2 == 0.0) continue;
                        for (int vp = 0; vp <= pz + 1; ++vp) {
                            const double e3 = Pz.at(pz, 0, vp);
                            if (e3 == 0.0) continue;
                            const double eP = e1 * e2 * e3;
                            for (int t = 0; t <= ax + bx + 1; ++t) {
                                const double ex = X.at(ax, bx, t);
                                if (ex == 0.0) continue;
                                for (int u = 0; u <= ay + by + 1; ++u) {
                                    const double ey = Y.at(ay, by, u);
                                    if (ey == 0.0) continue;
                                    for (int v = 0; v <= az + bz + 1; ++v) {
                                        const double ez = Z.at(az, bz, v);
                                        if (ez == 0.0) continue;
                                        const double sgn = ((t + u + v) & 1) ? -1.0 : 1.0;
                                        sum += eP * ex * ey * ez * sgn *
                                               R.at(tp + t, up + u, vp + v);
                                    }
                                }
                            }
                        }
                    }
                }
                out[((size_t)ip * ncA + ia) * ncB + ib] += scale * sum;
            }
        }
    }
}

// The Hermite R table of `kernel` for one primitive pair of Gaussian
// distributions (reduced Coulomb exponent theta2, separation PQ), built to
// t+u+v <= L. terfc is R[Coulomb] - R[terf].
void md_kernel_R(MdKernel kernel, int L, double theta2, double PQx, double PQy,
                 double PQz, const TerfcTableSet *tables, double omega, double r0,
                 HermiteR &R) {
    const double PQ2 = PQx * PQx + PQy * PQy + PQz * PQz;
    double Fn[TERFC_DIMM];
    if (L >= TERFC_DIMM) md_Ltot_overflow(L);
    if (kernel == MdKernel::Coulomb || kernel == MdKernel::Terfc) {
        boys_upto(L, theta2 * PQ2, Fn);
        build_hermite_R(L, theta2, PQx, PQy, PQz, Fn, R);
    }
    if (kernel == MdKernel::Terf || kernel == MdKernel::Terfc) {
        if (!tables) throw std::invalid_argument("terf MD derivative: no table set");
        const double omega2 = omega * omega;
        const double phi2 = theta2 * omega2 / (theta2 + omega2);
        const double S = phi2 * PQ2;
        const double s = phi2 * r0 * r0;
        const double phi_over_theta = std::sqrt(phi2 / theta2);
        if (!terf_aux(*tables, S, s, phi_over_theta, L, Fn)) md_Ltot_overflow(L);
        if (kernel == MdKernel::Terf) {
            build_hermite_R(L, phi2, PQx, PQy, PQz, Fn, R);
        } else {
            HermiteR Rt;
            build_hermite_R(L, phi2, PQx, PQy, PQz, Fn, Rt);
            for (size_t k = 0; k < R.r.size(); ++k) R.r[k] -= Rt.r[k];
        }
    }
}

// The 9 Cartesian first-derivative blocks of (P|AB) under `kernel`, layout
// [dP_x, dP_y, dP_z, dA_x, dA_y, dA_z, dB_x, dB_y, dB_z], each row-major
// [ncP][ncA][ncB] (the order of libint2's 3-center derivative engine).
void compute_cart_eri3_deriv(const Shell &shP, const Shell &shA, const Shell &shB,
                             MdKernel kernel, const TerfcTableSet *tables,
                             double omega, double r0, std::vector<double> &out) {
    const int lP = shP.contr[0].l, lA = shA.contr[0].l, lB = shB.contr[0].l;
    const int L = lP + lA + lB + 1;
    if (L >= TERFC_DIMM) md_Ltot_overflow(L);
    const int ncP = ncart_of(lP), ncA = ncart_of(lA), ncB = ncart_of(lB);
    const size_t blk = (size_t)ncP * ncA * ncB;
    out.assign(9 * blk, 0.0);
    std::vector<std::array<int, 3>> compP, compA, compB;
    cart_components(lP, compP);
    cart_components(lA, compA);
    cart_components(lB, compB);
    const auto &AO = shA.O, &BO = shB.O, &PO = shP.O;

    for (size_t pa = 0; pa < shA.alpha.size(); ++pa) {
        const double a = shA.alpha[pa];
        const double ca = shA.contr[0].coeff[pa];
        for (size_t pb = 0; pb < shB.alpha.size(); ++pb) {
            const double b = shB.alpha[pb];
            const double cb = shB.contr[0].coeff[pb];
            const double q = a + b;
            const double Qx = (a * AO[0] + b * BO[0]) / q;
            const double Qy = (a * AO[1] + b * BO[1]) / q;
            const double Qz = (a * AO[2] + b * BO[2]) / q;
            HermiteE Hx, Hy, Hz;
            build_hermite_E(a, b, AO[0], BO[0], lA + 1, lB, Hx);
            build_hermite_E(a, b, AO[1], BO[1], lA + 1, lB, Hy);
            build_hermite_E(a, b, AO[2], BO[2], lA + 1, lB, Hz);
            HermiteTab Ex, Ey, Ez, DAx, DAy, DAz;
            hermite_value_tab(Hx, lA, lB, Ex);
            hermite_value_tab(Hy, lA, lB, Ey);
            hermite_value_tab(Hz, lA, lB, Ez);
            hermite_deriv_first(Hx, a, lA, lB, DAx);
            hermite_deriv_first(Hy, a, lA, lB, DAy);
            hermite_deriv_first(Hz, a, lA, lB, DAz);
            for (size_t pp = 0; pp < shP.alpha.size(); ++pp) {
                const double p = shP.alpha[pp];
                const double cP = shP.contr[0].coeff[pp];
                HermiteE GPx, GPy, GPz;
                build_hermite_E(p, 0.0, PO[0], PO[0], lP + 1, 0, GPx);
                build_hermite_E(p, 0.0, PO[1], PO[1], lP + 1, 0, GPy);
                build_hermite_E(p, 0.0, PO[2], PO[2], lP + 1, 0, GPz);
                HermiteTab EPx, EPy, EPz, DPx, DPy, DPz;
                hermite_value_tab(GPx, lP, 0, EPx);
                hermite_value_tab(GPy, lP, 0, EPy);
                hermite_value_tab(GPz, lP, 0, EPz);
                hermite_deriv_first(GPx, p, lP, 0, DPx);
                hermite_deriv_first(GPy, p, lP, 0, DPy);
                hermite_deriv_first(GPz, p, lP, 0, DPz);

                const double theta2 = p * q / (p + q);
                HermiteR R;
                md_kernel_R(kernel, L, theta2, PO[0] - Qx, PO[1] - Qy, PO[2] - Qz,
                            tables, omega, r0, R);
                const double scale = 2.0 * std::pow(M_PI, 2.5) /
                                     (p * q * std::sqrt(p + q)) * ca * cb * cP;
                double *o = out.data();
                md_contract3(compP, compA, compB, DPx, EPy, EPz, Ex, Ey, Ez, R, scale, o + 0 * blk);
                md_contract3(compP, compA, compB, EPx, DPy, EPz, Ex, Ey, Ez, R, scale, o + 1 * blk);
                md_contract3(compP, compA, compB, EPx, EPy, DPz, Ex, Ey, Ez, R, scale, o + 2 * blk);
                md_contract3(compP, compA, compB, EPx, EPy, EPz, DAx, Ey, Ez, R, scale, o + 3 * blk);
                md_contract3(compP, compA, compB, EPx, EPy, EPz, Ex, DAy, Ez, R, scale, o + 4 * blk);
                md_contract3(compP, compA, compB, EPx, EPy, EPz, Ex, Ey, DAz, R, scale, o + 5 * blk);
            }
        }
    }
    // Translational invariance: dB = -(dP + dA).
    for (int c = 0; c < 3; ++c)
        for (size_t k = 0; k < blk; ++k)
            out[(6 + c) * blk + k] = -(out[c * blk + k] + out[(3 + c) * blk + k]);
}

// The 6 Cartesian first-derivative blocks of (P|Q) under `kernel`, layout
// [dP_x, dP_y, dP_z, dQ_x, dQ_y, dQ_z], each row-major [ncP][ncQ]. Q is a
// single Gaussian, written as the 3-center form with an s "partner" of
// exponent 0 at its own centre; dQ = -dP.
void compute_cart_eri2_deriv(const Shell &shP, const Shell &shQ, MdKernel kernel,
                             const TerfcTableSet *tables, double omega, double r0,
                             std::vector<double> &out) {
    const int lP = shP.contr[0].l, lQ = shQ.contr[0].l;
    const int L = lP + lQ + 1;
    if (L >= TERFC_DIMM) md_Ltot_overflow(L);
    const int ncP = ncart_of(lP), ncQ = ncart_of(lQ);
    const size_t blk = (size_t)ncP * ncQ;
    out.assign(6 * blk, 0.0);
    std::vector<std::array<int, 3>> compP, compQ, compS;
    cart_components(lP, compP);
    cart_components(lQ, compQ);
    cart_components(0, compS);
    const auto &PO = shP.O, &QO = shQ.O;
    for (size_t pp = 0; pp < shP.alpha.size(); ++pp) {
        const double p = shP.alpha[pp];
        const double cP = shP.contr[0].coeff[pp];
        HermiteE GPx, GPy, GPz;
        build_hermite_E(p, 0.0, PO[0], PO[0], lP + 1, 0, GPx);
        build_hermite_E(p, 0.0, PO[1], PO[1], lP + 1, 0, GPy);
        build_hermite_E(p, 0.0, PO[2], PO[2], lP + 1, 0, GPz);
        HermiteTab EPy, EPz, EPx, DPx, DPy, DPz;
        hermite_value_tab(GPx, lP, 0, EPx);
        hermite_value_tab(GPy, lP, 0, EPy);
        hermite_value_tab(GPz, lP, 0, EPz);
        hermite_deriv_first(GPx, p, lP, 0, DPx);
        hermite_deriv_first(GPy, p, lP, 0, DPy);
        hermite_deriv_first(GPz, p, lP, 0, DPz);
        for (size_t pq = 0; pq < shQ.alpha.size(); ++pq) {
            const double q = shQ.alpha[pq];
            const double cQ = shQ.contr[0].coeff[pq];
            HermiteE HQx, HQy, HQz;
            build_hermite_E(q, 0.0, QO[0], QO[0], lQ, 0, HQx);
            build_hermite_E(q, 0.0, QO[1], QO[1], lQ, 0, HQy);
            build_hermite_E(q, 0.0, QO[2], QO[2], lQ, 0, HQz);
            HermiteTab EQx, EQy, EQz;
            hermite_value_tab(HQx, lQ, 0, EQx);
            hermite_value_tab(HQy, lQ, 0, EQy);
            hermite_value_tab(HQz, lQ, 0, EQz);
            const double theta2 = p * q / (p + q);
            HermiteR R;
            md_kernel_R(kernel, L, theta2, PO[0] - QO[0], PO[1] - QO[1], PO[2] - QO[2],
                        tables, omega, r0, R);
            const double scale =
                2.0 * std::pow(M_PI, 2.5) / (p * q * std::sqrt(p + q)) * cP * cQ;
            double *o = out.data();
            // (P | Q s): the ket pair is Q with an s partner, so the ket table is
            // EQ(i, 0, t) and the B axis is the single s component.
            md_contract3(compP, compQ, compS, DPx, EPy, EPz, EQx, EQy, EQz, R, scale, o + 0 * blk);
            md_contract3(compP, compQ, compS, EPx, DPy, EPz, EQx, EQy, EQz, R, scale, o + 1 * blk);
            md_contract3(compP, compQ, compS, EPx, EPy, DPz, EQx, EQy, EQz, R, scale, o + 2 * blk);
        }
    }
    for (int c = 0; c < 3; ++c)
        for (size_t k = 0; k < blk; ++k) out[(3 + c) * blk + k] = -out[c * blk + k];
}

// --------------------------------------------------------------------------
//  Term-list form of the MD 3-center kernels (values and first derivatives).
//
//  These compute the same integrals as compute_cart_eri3 and
//  compute_cart_eri3_deriv above, which stay as the reference the tests
//  compare against. Three things change:
//
//  1. Each Cartesian component's Hermite expansion is gathered once into a
//     list of (coefficient, offset) terms, the offset being the flat index of
//     (t, u, v) in an R cube of stride L + 1. The index is linear in (t, u, v),
//     so R[t'+t, u'+u, v'+v] = R[off_P + off_K] and each integral is a double
//     loop over two short lists. Lists of the orbital pair are built once per
//     primitive pair, those of the aux shell once per call. The terms keep the
//     reference loop order and products.
//  2. terfc = Coulomb - terf is formed on the seeds of the R recurrence,
//     R^n_000 = (-2 theta)^n F_n - (-2 phi)^n G_n. The recurrence
//     R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X_PQ R^{n+1}_{t,u,v} is linear in
//     its seeds and does not involve the exponent, so one recurrence and one
//     contraction give the difference (the reference runs two full passes).
//  3. Scratch is thread-local and reused, so a call allocates only its output.
//
//  The value kernel also drops primitive triples that provably cannot matter
//  (`eri3_values`); the derivative kernel evaluates every triple.
// --------------------------------------------------------------------------
namespace md_terms {

// Test switch: route the production terf/terfc 3-center entry points through
// the reference kernels (scf_debug_md_use_reference). Off by default; a
// relaxed load per shell triple.
std::atomic<bool> use_reference{false};

struct Term {
    double c;
    int off;
};

// Term lists of a set of Cartesian components: component k owns
// terms[start[k] .. start[k + 1]).
struct TermLists {
    std::vector<Term> terms;
    std::vector<int> start;
    void reset() {
        terms.clear();
        start.assign(1, 0);
    }
    void close() { start.push_back((int)terms.size()); }
};

// Derivative of a 1-D E table built to (i + 1, j): 2a E^{i+1,j}_t - i E^{i-1,j}_t.
inline double e_deriv(const HermiteE &H, double a, int i, int j, int t) {
    double x = 2.0 * a * H.at(i + 1, j, t);
    if (i > 0) x -= i * H.at(i - 1, j, t);
    return x;
}

// One axis of a ket list: either the value table or its derivative.
struct KetAxis {
    const HermiteE *H;
    double a;     // exponent of the differentiated centre
    bool deriv;   // true: differentiate (one more Hermite order)
    inline int tmax(int i, int j) const { return i + j + (deriv ? 1 : 0); }
    inline double at(int i, int j, int t) const {
        return deriv ? e_deriv(*H, a, i, j, t) : H->at(i, j, t);
    }
};

// Ket (orbital pair) lists: one per (ia, ib), coefficient (ex ey ez) * (-1)^{t+u+v}.
void ket_lists(const std::vector<std::array<int, 3>> &compA,
               const std::vector<std::array<int, 3>> &compB, const KetAxis &X,
               const KetAxis &Y, const KetAxis &Z, int S, TermLists &out) {
    out.reset();
    for (const auto &ca : compA) {
        for (const auto &cb : compB) {
            const int ax = ca[0], ay = ca[1], az = ca[2];
            const int bx = cb[0], by = cb[1], bz = cb[2];
            for (int t = 0; t <= X.tmax(ax, bx); ++t) {
                const double ex = X.at(ax, bx, t);
                if (ex == 0.0) continue;
                for (int u = 0; u <= Y.tmax(ay, by); ++u) {
                    const double ey = Y.at(ay, by, u);
                    if (ey == 0.0) continue;
                    for (int v = 0; v <= Z.tmax(az, bz); ++v) {
                        const double ez = Z.at(az, bz, v);
                        if (ez == 0.0) continue;
                        const double sgn = ((t + u + v) & 1) ? -1.0 : 1.0;
                        out.terms.push_back({ex * ey * ez * sgn, (t * S + u) * S + v});
                    }
                }
            }
            out.close();
        }
    }
}

// Aux (single Gaussian) lists: one per component, coefficient e1 e2 e3.
void aux_lists(const std::vector<std::array<int, 3>> &compP, const KetAxis &X,
               const KetAxis &Y, const KetAxis &Z, int S, TermLists &out) {
    out.reset();
    for (const auto &cp : compP) {
        const int px = cp[0], py = cp[1], pz = cp[2];
        for (int t = 0; t <= X.tmax(px, 0); ++t) {
            const double e1 = X.at(px, 0, t);
            if (e1 == 0.0) continue;
            for (int u = 0; u <= Y.tmax(py, 0); ++u) {
                const double e2 = Y.at(py, 0, u);
                if (e2 == 0.0) continue;
                for (int v = 0; v <= Z.tmax(pz, 0); ++v) {
                    const double e3 = Z.at(pz, 0, v);
                    if (e3 == 0.0) continue;
                    out.terms.push_back({e1 * e2 * e3, (t * S + u) * S + v});
                }
            }
        }
        out.close();
    }
}

// out[ip][k] += scale * sum_{a in P[ip]} sum_{b in K[k]} c_a c_b R[off_a + off_b].
inline void contract(const TermLists &P, const TermLists &K, const double *R,
                     double scale, double *out) {
    const int nP = (int)P.start.size() - 1, nK = (int)K.start.size() - 1;
    const Term *pt = P.terms.data();
    const Term *kt = K.terms.data();
    for (int ip = 0; ip < nP; ++ip) {
        const int p0 = P.start[ip], p1 = P.start[ip + 1];
        double *o = out + (size_t)ip * nK;
        for (int k = 0; k < nK; ++k) {
            const int k0 = K.start[k], k1 = K.start[k + 1];
            double sum = 0.0;
            for (int a = p0; a < p1; ++a) {
                const double ca = pt[a].c;
                const double *Ra = R + pt[a].off;
                for (int b = k0; b < k1; ++b) sum += ca * kt[b].c * Ra[kt[b].off];
            }
            o[k] += scale * sum;
        }
    }
}

// Primitive screen (derivation and proof:
// book/src/04-operators/02-terf-table-engine.md, "Primitive screening";
// scripts/terf_primitive_screen_sympy.py).
//
// For a kernel with 0 <= K(r) <= 1/r (Coulomb, terf, terfc) and charges f, g,
//   |(f|K|g)| <= min(N_f V_g, V_f N_g),
// N >= int |h|, V = C N^(2/3) M^(1/3) >= sup of the potential of |h|,
// M >= sup |h|, C = (3/2)(4 pi / 3)^(1/3). Only the size of the kernel enters,
// never its derivatives. Cartesian monomials and libint2's real solid harmonics
// are both <= r^l, so one bound covers the block before and after the
// cart->pure transform.
struct ChargeNorms {
    double n = 0.0;   // N
    double v = 0.0;   // V
};

// N and V of sum_k c[k] rho^k exp(-q rho^2), k = 0..deg, c[k] >= 0.
ChargeNorms charge_norms(const double *c, int deg, double q) {
    // C = 2.41799..., rounded up to cover the rounding of this function.
    constexpr double C = 2.418;
    // Radial moments 2 pi Gamma((k+3)/2) q^-(k+3)/2 by m_k = m_{k-2} (k+1)/(2q).
    double m2 = std::pow(M_PI / q, 1.5);     // m_0
    double m1 = 2.0 * M_PI / (q * q);        // m_1
    double n = c[0] * m2, sup = c[0];
    for (int k = 1; k <= deg; ++k) {
        double mk = m1;
        if (k >= 2) {
            mk = m2 * (k + 1) / (2.0 * q);
            m2 = m1;
            m1 = mk;
        }
        if (c[k] == 0.0) continue;
        n += c[k] * mk;
        sup += c[k] * std::pow(k / (2.0 * M_E * q), 0.5 * k);
    }
    return {n, C * std::cbrt(n * n * sup)};
}

// Per-thread scratch of one kernel call.
struct Scratch {
    std::vector<double> Rn;                  // (L+1) levels of an (L+1)^3 cube
    HermiteE Ex, Ey, Ez;                     // orbital pair
    std::vector<ChargeNorms> auxn;           // |c_P| times the norms, per aux primitive
    std::vector<char> keep;                  // per aux primitive: triple survives
    TermLists kval, kd[3];                   // ket lists: value, d/dA_{x,y,z}
    std::vector<TermLists> pval, pd[3];      // aux lists per aux primitive
    std::vector<std::array<int, 3>> compP, compA, compB;
};

Scratch &scratch() {
    thread_local Scratch s;
    return s;
}

// R^0_{tuv} (stride L+1, t+u+v <= L) of `kernel` for one primitive triple,
// left in s.Rn[0 .. (L+1)^3). Same recurrence and arithmetic as
// build_hermite_R; entries with t+u+v > L are never written or read.
const double *kernel_R(MdKernel kernel, int L, double theta2, double PQx, double PQy,
                       double PQz, const TerfcTableSet *tables, double omega, double r0,
                       Scratch &s) {
    const int S = L + 1;
    const size_t dim = (size_t)S * S * S;
    if (s.Rn.size() < (size_t)S * dim) s.Rn.resize((size_t)S * dim);
    double *Rn = s.Rn.data();
    auto RI = [&](int n, int t, int u, int v) {
        return (size_t)n * dim + (size_t)(t * S + u) * S + v;
    };
    const double PQ2 = PQx * PQx + PQy * PQy + PQz * PQz;
    double F[TERFC_DIMM], G[TERFC_DIMM];
    if (L >= TERFC_DIMM) md_Ltot_overflow(L);
    double phi2 = 0.0;
    if (kernel == MdKernel::Coulomb || kernel == MdKernel::Terfc) {
        boys_upto(L, theta2 * PQ2, F);
    }
    if (kernel == MdKernel::Terf || kernel == MdKernel::Terfc) {
        if (!tables) throw std::invalid_argument("terf MD kernel: no table set");
        const double omega2 = omega * omega;
        phi2 = theta2 * omega2 / (theta2 + omega2);
        const double S_arg = phi2 * PQ2;
        const double r02 = r0 * r0;   // phi2 * r02, as compute_cart_eri3 forms s
        const double s_arg = phi2 * r02;
        const double phi_over_theta = std::sqrt(phi2 / theta2);
        if (!terf_aux(*tables, S_arg, s_arg, phi_over_theta, L, G)) md_Ltot_overflow(L);
    }
    double facC = 1.0, facT = 1.0;
    for (int n = 0; n <= L; ++n) {
        double seed;
        if (kernel == MdKernel::Coulomb) {
            seed = facC * F[n];
        } else if (kernel == MdKernel::Terf) {
            seed = facT * G[n];
        } else {
            seed = facC * F[n] - facT * G[n];
        }
        Rn[RI(n, 0, 0, 0)] = seed;
        facC *= (-2.0 * theta2);
        facT *= (-2.0 * phi2);
    }
    for (int tot = 1; tot <= L; ++tot) {
        for (int t = 0; t <= tot; ++t) {
            for (int u = 0; u <= tot - t; ++u) {
                const int v = tot - t - u;
                for (int n = 0; n <= L - tot; ++n) {
                    double val;
                    if (t > 0) {
                        val = PQx * Rn[RI(n + 1, t - 1, u, v)];
                        if (t > 1) val += (t - 1) * Rn[RI(n + 1, t - 2, u, v)];
                    } else if (u > 0) {
                        val = PQy * Rn[RI(n + 1, t, u - 1, v)];
                        if (u > 1) val += (u - 1) * Rn[RI(n + 1, t, u - 2, v)];
                    } else {
                        val = PQz * Rn[RI(n + 1, t, u, v - 1)];
                        if (v > 1) val += (v - 1) * Rn[RI(n + 1, t, u, v - 2)];
                    }
                    Rn[RI(n, t, u, v)] = val;
                }
            }
        }
    }
    return Rn;
}

// Cartesian (P|AB) values under `kernel`, row-major [ncP][ncA][ncB].
//
// `precision` is the largest absolute error the primitive screen may put into
// any one contracted integral, Cartesian or pure: a primitive triple is dropped
// when its bound, contraction coefficients included, is below precision / (number
// of primitive triples). 0 keeps every triple. The decision reads the three
// shells and `precision` only. Returns the number of triples evaluated.
int eri3_values(const Shell &shP, const Shell &shA, const Shell &shB, MdKernel kernel,
                const TerfcTableSet *tables, double omega, double r0, double precision,
                std::vector<double> &out) {
    Scratch &s = scratch();
    const int lP = shP.contr[0].l, lA = shA.contr[0].l, lB = shB.contr[0].l;
    const int L = lP + lA + lB;
    if (L >= TERFC_DIMM) md_Ltot_overflow(L);
    const int S = L + 1;
    cart_components(lP, s.compP);
    cart_components(lA, s.compA);
    cart_components(lB, s.compB);
    out.assign((size_t)s.compP.size() * s.compA.size() * s.compB.size(), 0.0);
    const auto &AO = shA.O, &BO = shB.O, &PO = shP.O;

    const size_t nprimP = shP.alpha.size();
    if (s.pval.size() < nprimP) s.pval.resize(nprimP);
    for (size_t pp = 0; pp < nprimP; ++pp) {
        const double p = shP.alpha[pp];
        HermiteE &Hx = s.Ex, &Hy = s.Ey, &Hz = s.Ez;   // reused, rebuilt below
        build_hermite_E(p, 0.0, PO[0], PO[0], lP, 0, Hx);
        build_hermite_E(p, 0.0, PO[1], PO[1], lP, 0, Hy);
        build_hermite_E(p, 0.0, PO[2], PO[2], lP, 0, Hz);
        aux_lists(s.compP, {&Hx, p, false}, {&Hy, p, false}, {&Hz, p, false}, S,
                  s.pval[pp]);
    }

    // !(x > 0) also sends a NaN precision to "keep everything".
    const double cut =
        !(precision > 0.0)
            ? 0.0
            : precision / ((double)nprimP * shA.alpha.size() * shB.alpha.size());
    s.keep.assign(nprimP, 1);
    double poly[TERFC_DIMM];   // coefficients of rho^k, k <= lA + lB or lP
    double AB = 0.0;
    if (cut > 0.0) {
        AB = std::sqrt((AO[0] - BO[0]) * (AO[0] - BO[0]) + (AO[1] - BO[1]) * (AO[1] - BO[1]) +
                       (AO[2] - BO[2]) * (AO[2] - BO[2]));
        std::fill(poly, poly + lP, 0.0);
        poly[lP] = 1.0;
        s.auxn.resize(nprimP);
        for (size_t pp = 0; pp < nprimP; ++pp) {
            ChargeNorms h = charge_norms(poly, lP, shP.alpha[pp]);
            const double c = std::fabs(shP.contr[0].coeff[pp]);
            s.auxn[pp] = {c * h.n, c * h.v};
        }
    }

    int evaluated = 0;
    for (size_t pa = 0; pa < shA.alpha.size(); ++pa) {
        const double a = shA.alpha[pa];
        const double ca = shA.contr[0].coeff[pa];
        for (size_t pb = 0; pb < shB.alpha.size(); ++pb) {
            const double b = shB.alpha[pb];
            const double cb = shB.contr[0].coeff[pb];
            const double q = a + b;
            const double Qx = (a * AO[0] + b * BO[0]) / q;
            const double Qy = (a * AO[1] + b * BO[1]) / q;
            const double Qz = (a * AO[2] + b * BO[2]) / q;
            const double cab = ca * cb;
            if (cut > 0.0) {
                // |g| <= exp(-mu AB^2) (rho + |QA|)^lA (rho + |QB|)^lB exp(-q rho^2).
                poly[0] = 1.0;
                int deg = 0;
                auto times_shifted = [&](double shift, int l) {
                    for (int i = 0; i < l; ++i) {
                        poly[deg + 1] = poly[deg];
                        for (int k = deg; k > 0; --k) poly[k] = shift * poly[k] + poly[k - 1];
                        poly[0] *= shift;
                        ++deg;
                    }
                };
                times_shifted(b / q * AB, lA);
                times_shifted(a / q * AB, lB);
                const ChargeNorms g = charge_norms(poly, deg, q);
                const double pre = std::fabs(cab) * std::exp(-a * b / q * AB * AB);
                bool any = false;
                for (size_t pp = 0; pp < nprimP; ++pp) {
                    const ChargeNorms &h = s.auxn[pp];
                    const double bound = pre * std::min(h.n * g.v, h.v * g.n);
                    s.keep[pp] = !(bound < cut);
                    any |= s.keep[pp] != 0;
                }
                if (!any) continue;   // the whole primitive pair, before its E tables
            }
            build_hermite_E(a, b, AO[0], BO[0], lA, lB, s.Ex);
            build_hermite_E(a, b, AO[1], BO[1], lA, lB, s.Ey);
            build_hermite_E(a, b, AO[2], BO[2], lA, lB, s.Ez);
            ket_lists(s.compA, s.compB, {&s.Ex, a, false}, {&s.Ey, a, false},
                      {&s.Ez, a, false}, S, s.kval);
            for (size_t pp = 0; pp < nprimP; ++pp) {
                if (!s.keep[pp]) continue;
                ++evaluated;
                const double p = shP.alpha[pp];
                const double cP = shP.contr[0].coeff[pp];
                const double theta2 = p * q / (p + q);
                const double *R = kernel_R(kernel, L, theta2, PO[0] - Qx, PO[1] - Qy,
                                           PO[2] - Qz, tables, omega, r0, s);
                const double pref = 2.0 * std::pow(M_PI, 2.5) / (p * q * std::sqrt(p + q));
                const double scale = pref * cab * cP;
                contract(s.pval[pp], s.kval, R, scale, out.data());
            }
        }
    }
    return evaluated;
}

// The 9 first-derivative blocks of (P|AB) under `kernel`, the layout of
// compute_cart_eri3_deriv: [dP, dA, dB] x [x, y, z], each [ncP][ncA][ncB].
void eri3_derivs(const Shell &shP, const Shell &shA, const Shell &shB, MdKernel kernel,
                 const TerfcTableSet *tables, double omega, double r0,
                 std::vector<double> &out) {
    Scratch &s = scratch();
    const int lP = shP.contr[0].l, lA = shA.contr[0].l, lB = shB.contr[0].l;
    const int L = lP + lA + lB + 1;
    if (L >= TERFC_DIMM) md_Ltot_overflow(L);
    const int S = L + 1;
    cart_components(lP, s.compP);
    cart_components(lA, s.compA);
    cart_components(lB, s.compB);
    const size_t blk = s.compP.size() * s.compA.size() * s.compB.size();
    out.assign(9 * blk, 0.0);
    const auto &AO = shA.O, &BO = shB.O, &PO = shP.O;

    const size_t nprimP = shP.alpha.size();
    if (s.pval.size() < nprimP) s.pval.resize(nprimP);
    for (int c = 0; c < 3; ++c)
        if (s.pd[c].size() < nprimP) s.pd[c].resize(nprimP);
    for (size_t pp = 0; pp < nprimP; ++pp) {
        const double p = shP.alpha[pp];
        HermiteE &Hx = s.Ex, &Hy = s.Ey, &Hz = s.Ez;
        build_hermite_E(p, 0.0, PO[0], PO[0], lP + 1, 0, Hx);
        build_hermite_E(p, 0.0, PO[1], PO[1], lP + 1, 0, Hy);
        build_hermite_E(p, 0.0, PO[2], PO[2], lP + 1, 0, Hz);
        const KetAxis vx{&Hx, p, false}, vy{&Hy, p, false}, vz{&Hz, p, false};
        const KetAxis dx{&Hx, p, true}, dy{&Hy, p, true}, dz{&Hz, p, true};
        aux_lists(s.compP, vx, vy, vz, S, s.pval[pp]);
        aux_lists(s.compP, dx, vy, vz, S, s.pd[0][pp]);
        aux_lists(s.compP, vx, dy, vz, S, s.pd[1][pp]);
        aux_lists(s.compP, vx, vy, dz, S, s.pd[2][pp]);
    }

    double *o = out.data();
    for (size_t pa = 0; pa < shA.alpha.size(); ++pa) {
        const double a = shA.alpha[pa];
        const double ca = shA.contr[0].coeff[pa];
        for (size_t pb = 0; pb < shB.alpha.size(); ++pb) {
            const double b = shB.alpha[pb];
            const double cb = shB.contr[0].coeff[pb];
            const double q = a + b;
            const double Qx = (a * AO[0] + b * BO[0]) / q;
            const double Qy = (a * AO[1] + b * BO[1]) / q;
            const double Qz = (a * AO[2] + b * BO[2]) / q;
            build_hermite_E(a, b, AO[0], BO[0], lA + 1, lB, s.Ex);
            build_hermite_E(a, b, AO[1], BO[1], lA + 1, lB, s.Ey);
            build_hermite_E(a, b, AO[2], BO[2], lA + 1, lB, s.Ez);
            const KetAxis vx{&s.Ex, a, false}, vy{&s.Ey, a, false}, vz{&s.Ez, a, false};
            const KetAxis dx{&s.Ex, a, true}, dy{&s.Ey, a, true}, dz{&s.Ez, a, true};
            ket_lists(s.compA, s.compB, vx, vy, vz, S, s.kval);
            ket_lists(s.compA, s.compB, dx, vy, vz, S, s.kd[0]);
            ket_lists(s.compA, s.compB, vx, dy, vz, S, s.kd[1]);
            ket_lists(s.compA, s.compB, vx, vy, dz, S, s.kd[2]);
            for (size_t pp = 0; pp < nprimP; ++pp) {
                const double p = shP.alpha[pp];
                const double cP = shP.contr[0].coeff[pp];
                const double theta2 = p * q / (p + q);
                const double *R = kernel_R(kernel, L, theta2, PO[0] - Qx, PO[1] - Qy,
                                           PO[2] - Qz, tables, omega, r0, s);
                const double scale = 2.0 * std::pow(M_PI, 2.5) /
                                     (p * q * std::sqrt(p + q)) * ca * cb * cP;
                for (int c = 0; c < 3; ++c) {
                    contract(s.pd[c][pp], s.kval, R, scale, o + c * blk);
                    contract(s.pval[pp], s.kd[c], R, scale, o + (3 + c) * blk);
                }
            }
        }
    }
    // Translational invariance: dB = -(dP + dA).
    for (int c = 0; c < 3; ++c)
        for (size_t k = 0; k < blk; ++k)
            out[(6 + c) * blk + k] = -(out[c * blk + k] + out[(3 + c) * blk + k]);
}

} // namespace md_terms

// 4-center quartet (a b | c d): both sides are GENUINE Gaussian pairs.
//
// compute_cart_eri3 is the special case of this routine in which the bra side
// is a degenerate pair (exponent 0.0 partner, same center twice, lB=0) -- the
// "phantom" aux Gaussian. Here both sides call the full 4-argument
// build_hermite_E, so the bra pair (A,B) has exponent p = a+b and Gaussian
// product center P, and the ket pair (C,D) has q = c+d and center Q.
//
// build_hermite_R is already general in Ltot -- it is called here with
// Ltot = lA+lB+lC+lD instead of lP+lA+lB, nothing else changes.
//
// Output layout row-major [ncA][ncB][ncC][ncD] (A slowest, D fastest), matching
// the eri3 convention of "bra index slowest".
//
// tables/r0/omega used only when use_boys==false (terf path).
// Returns false if every primitive contribution was screened out of the tables.
// True when a quartet's total angular momentum exceeds the m-depth stored in
// the terf tables (and the Fn stack buffer sized to match). Entry points call
// this BEFORE computing so they can return a negative status; compute_cart_eri4
// itself can only answer `false`, which means "screened" to its callers.
inline bool eri4_Ltot_exceeds_tables(const Shell &shA, const Shell &shB,
                                     const Shell &shC, const Shell &shD) {
    return shA.contr[0].l + shB.contr[0].l + shC.contr[0].l + shD.contr[0].l >=
           TERFC_DIMM;
}

bool compute_cart_eri4(const Shell &shA, const Shell &shB,
                       const Shell &shC, const Shell &shD,
                       const TerfcTableSet *tables, double omega, double r0,
                       bool use_boys, std::vector<double> &out_cart) {
    const int lA = shA.contr[0].l;
    const int lB = shB.contr[0].l;
    const int lC = shC.contr[0].l;
    const int lD = shD.contr[0].l;
    const int Ltot = lA + lB + lC + lD;
    const int ncA = ncart_of(lA), ncB = ncart_of(lB);
    const int ncC = ncart_of(lC), ncD = ncart_of(lD);
    out_cart.assign((size_t)ncA * ncB * ncC * ncD, 0.0);

    // Fn is a fixed-size stack buffer of TERFC_DIMM entries; a quartet whose
    // total angular momentum exceeds it would overrun. Callers MUST pre-check
    // with eri4_Ltot_exceeds_tables() and return a negative status, because the
    // `false` return here is indistinguishable from "fully screened" and would
    // otherwise hand back zeros for a quartet that is merely too high-L -- a
    // silently wrong Schwarz bound rather than an error. This is a belt-and-
    // braces stop, not the reporting path, and it throws rather than return
    // false for the same reason. (Ltot <= 23 covers l <= 5 on all four
    // shells. eri3/eri2 have the same guard: lP+lA+lB reaches 24 at l = 8.)
    if (Ltot >= TERFC_DIMM) md_Ltot_overflow(Ltot);

    std::vector<std::array<int, 3>> compA, compB, compC, compD;
    cart_components(lA, compA);
    cart_components(lB, compB);
    cart_components(lC, compC);
    cart_components(lD, compD);

    const auto &AO = shA.O;
    const auto &BO = shB.O;
    const auto &CO = shC.O;
    const auto &DO = shD.O;

    const double omega2 = omega * omega;
    const double r02 = r0 * r0;
    bool any = false;

    // Bra pair (a,b) -> p, P; ket pair (c,d) -> q, Q.
    for (size_t pa = 0; pa < shA.alpha.size(); ++pa) {
        const double a = shA.alpha[pa];
        const double ca = shA.contr[0].coeff[pa];
        for (size_t pb = 0; pb < shB.alpha.size(); ++pb) {
            const double b = shB.alpha[pb];
            const double cb = shB.contr[0].coeff[pb];
            const double p = a + b;
            const double Px = (a * AO[0] + b * BO[0]) / p;
            const double Py = (a * AO[1] + b * BO[1]) / p;
            const double Pz = (a * AO[2] + b * BO[2]) / p;
            // NOTE: the Gaussian-product factor exp(-(ab/p)|A-B|^2) is already
            // carried by the Hermite E-coefficients below; do NOT multiply it
            // in again here (same caveat as compute_cart_eri3).
            const double cab = ca * cb;

            // Hermite E-coefficients for the bra pair, hoisted out of the ket
            // loops exactly as eri3 hoists its obs-pair E's out of the aux loop.
            HermiteE Ex, Ey, Ez;
            build_hermite_E(a, b, AO[0], BO[0], lA, lB, Ex);
            build_hermite_E(a, b, AO[1], BO[1], lA, lB, Ey);
            build_hermite_E(a, b, AO[2], BO[2], lA, lB, Ez);

            for (size_t pc = 0; pc < shC.alpha.size(); ++pc) {
                const double c = shC.alpha[pc];
                const double cc = shC.contr[0].coeff[pc];
                for (size_t pd = 0; pd < shD.alpha.size(); ++pd) {
                    const double d = shD.alpha[pd];
                    const double cd = shD.contr[0].coeff[pd];
                    const double q = c + d;
                    const double Qx = (c * CO[0] + d * DO[0]) / q;
                    const double Qy = (c * CO[1] + d * DO[1]) / q;
                    const double Qz = (c * CO[2] + d * DO[2]) / q;
                    const double ccd = cc * cd;

                    HermiteE ECx, ECy, ECz;
                    build_hermite_E(c, d, CO[0], DO[0], lC, lD, ECx);
                    build_hermite_E(c, d, CO[1], DO[1], lC, lD, ECy);
                    build_hermite_E(c, d, CO[2], DO[2], lC, lD, ECz);

                    // theta2 = Coulomb reduced exponent (p q/(p+q)); phi2 folds
                    // in 1/omega^2 for the terf piece. Identical operator
                    // decomposition as eri3/eri2 -- see terf_aux().
                    const double theta2 = p * q / (p + q);
                    const double PQx = Px - Qx;
                    const double PQy = Py - Qy;
                    const double PQz = Pz - Qz;
                    const double PQ2 = PQx * PQx + PQy * PQy + PQz * PQz;

                    double alpha_R;             // reduced exponent for build_hermite_R
                    double Fn[TERFC_DIMM];      // Boys / terf-aux vector
                    if (use_boys) {
                        alpha_R = theta2;
                        boys_upto(Ltot, theta2 * PQ2 /* Boys T */, Fn);
                    } else {
                        // phi^2 = 1/(1/p + 1/q + 1/omega^2)
                        //       = theta2*omega2/(theta2+omega2)
                        const double phi2 = theta2 * omega2 / (theta2 + omega2);
                        const double S = phi2 * PQ2;
                        const double s = phi2 * r02;
                        const double phi_over_theta = std::sqrt(phi2 / theta2);
                        // terf_aux always succeeds (table interp, or exact
                        // series for far-field S > 20); the guard is defensive
                        // only. Skipping here would leave the full Coulomb
                        // value un-subtracted (terf -> 1/r at large r, NOT
                        // negligible).
                        if (!terf_aux(*tables, S, s, phi_over_theta, Ltot, Fn)) md_Ltot_overflow(Ltot);
                        alpha_R = phi2;
                    }

                    // Standard MD two-pair prefactor. eri3 uses the identical
                    // expression with its aux exponent playing the role of the
                    // bra pair exponent -- it is the p<->aux special case of
                    // this, so it carries over unchanged.
                    const double pref =
                        2.0 * std::pow(M_PI, 2.5) / (p * q * std::sqrt(p + q));
                    const double scale = pref * cab * ccd;

                    HermiteR R;
                    build_hermite_R(Ltot, alpha_R, PQx, PQy, PQz, Fn, R);
                    any = true;

                    // (a b | c d) = scale *
                    //   sum_{tuv} Eab_{tuv} * sum_{t'u'v'} Ecd_{t'u'v'}
                    //     * (-1)^{t'+u'+v'} * R_{t+t', u+u', v+v'}
                    //
                    // SIGN CONVENTION: the (-1)^{t'+u'+v'} belongs to the KET
                    // (C,D) side, i.e. the side that is SUBTRACTED in
                    // PQ = P - Q. Evidence: compute_cart_eri2 has genuine
                    // (phantom-pair) Hermite sets on both sides with the same
                    // PQ = P_bra - Q_ket convention, and puts the sign on the
                    // (tq,uq,vq) = Q indices; compute_cart_eri3 uses
                    // PQ = P_aux - Q_obspair and puts the sign on the obs-pair
                    // (t,u,v) indices -- again the subtracted side. Both agree,
                    // so the ket carries the sign here.
                    for (int ia = 0; ia < ncA; ++ia) {
                        const int ax = compA[ia][0], ay = compA[ia][1], az = compA[ia][2];
                        for (int ib = 0; ib < ncB; ++ib) {
                            const int bx = compB[ib][0], by = compB[ib][1], bz = compB[ib][2];
                            for (int ic = 0; ic < ncC; ++ic) {
                                const int cx = compC[ic][0], cy = compC[ic][1],
                                          cz = compC[ic][2];
                                for (int id = 0; id < ncD; ++id) {
                                    const int dx = compD[id][0], dy = compD[id][1],
                                              dz = compD[id][2];
                                    double sum = 0.0;
                                    for (int t = 0; t <= ax + bx; ++t) {
                                        const double ex = Ex.at(ax, bx, t);
                                        if (ex == 0.0) continue;
                                        for (int u = 0; u <= ay + by; ++u) {
                                            const double ey = Ey.at(ay, by, u);
                                            if (ey == 0.0) continue;
                                            for (int v = 0; v <= az + bz; ++v) {
                                                const double ez = Ez.at(az, bz, v);
                                                if (ez == 0.0) continue;
                                                const double eab = ex * ey * ez;
                                                for (int tc = 0; tc <= cx + dx; ++tc) {
                                                    const double ecx = ECx.at(cx, dx, tc);
                                                    if (ecx == 0.0) continue;
                                                    for (int uc = 0; uc <= cy + dy; ++uc) {
                                                        const double ecy =
                                                            ECy.at(cy, dy, uc);
                                                        if (ecy == 0.0) continue;
                                                        for (int vc = 0; vc <= cz + dz;
                                                             ++vc) {
                                                            const double ecz =
                                                                ECz.at(cz, dz, vc);
                                                            if (ecz == 0.0) continue;
                                                            const double ecd =
                                                                ecx * ecy * ecz;
                                                            const double sgn =
                                                                ((tc + uc + vc) & 1)
                                                                    ? -1.0
                                                                    : 1.0;
                                                            sum += eab * ecd * sgn *
                                                                   R.at(t + tc, u + uc,
                                                                        v + vc);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    out_cart[(((size_t)ia * ncB + ib) * ncC + ic) * ncD +
                                             id] += scale * sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return any;
}

// Apply libint2 cart->pure transform on one axis of a 3-index block.
// in_block: row-major [ncart_axis][rest]; out_block: [npure_axis][rest].
inline void tform_axis(int L, int rest, const std::vector<double> &in,
                       std::vector<double> &out) {
    if (L < 1) {  // s: pure == cartesian (identity). p and up: solid harmonics
                  // (libint orders p as m=-1,0,+1 = y,z,x, NOT the cart x,y,z).
        out = in;
        return;
    }
    const int npure = npure_of(L);
    out.assign((size_t)npure * rest, 0.0);
    const auto &coefs =
        libint2::solidharmonics::SolidHarmonicsCoefficients<double>::instance(L);
    for (int s = 0; s < npure; ++s) {
        const auto nc = coefs.nnz(s);
        const auto *cidx = coefs.row_idx(s);
        const auto *cval = coefs.row_values(s);
        for (int ic = 0; ic < nc; ++ic) {
            const int c = cidx[ic];
            const double w = cval[ic];
            const double *src = &in[(size_t)c * rest];
            double *dst = &out[(size_t)s * rest];
            for (int r = 0; r < rest; ++r) dst[r] += w * src[r];
        }
    }
}

// Transform a cartesian [ncP][ncA][ncB] block to pure [nP][nA][nB] matching
// libint's per-shell pure/cartesian flags and outer=P, then A, then B layout.
void transform_cart_to_pure3(const Shell &shP, const Shell &shA, const Shell &shB,
                             const std::vector<double> &cart,
                             std::vector<double> &pureout) {
    const int lP = shP.contr[0].l, lA = shA.contr[0].l, lB = shB.contr[0].l;
    const bool puP = shP.contr[0].pure, puA = shA.contr[0].pure,
               puB = shB.contr[0].pure;
    const int ncP = ncart_of(lP), ncA = ncart_of(lA), ncB = ncart_of(lB);
    const int nP = puP ? npure_of(lP) : ncP;
    const int nA = puA ? npure_of(lA) : ncA;
    const int nB = puB ? npure_of(lB) : ncB;

    // Transform B (last axis): treat [ncP*ncA][ncB] -> need per-row transform.
    // We transform axis-by-axis by reshaping. Do P (outer) first via tform_axis
    // with rest=ncA*ncB, then A with a strided pass, then B.
    std::vector<double> tmp1;  // after P transform: [nP][ncA][ncB]
    if (puP && lP >= 1) {
        tform_axis(lP, ncA * ncB, cart, tmp1);
    } else {
        tmp1 = cart;
    }
    // Transform A: block layout [nP][ncA][ncB]; for each p, transform middle.
    std::vector<double> tmp2;  // [nP][nA][ncB]
    if (puA && lA >= 1) {
        tmp2.assign((size_t)nP * nA * ncB, 0.0);
        std::vector<double> sub_in((size_t)ncA * ncB), sub_out;
        for (int ipp = 0; ipp < nP; ++ipp) {
            for (int i = 0; i < ncA * ncB; ++i)
                sub_in[i] = tmp1[((size_t)ipp * ncA * ncB) + i];
            tform_axis(lA, ncB, sub_in, sub_out);
            for (int i = 0; i < nA * ncB; ++i)
                tmp2[((size_t)ipp * nA * ncB) + i] = sub_out[i];
        }
    } else {
        tmp2 = tmp1;
    }
    // Transform B (last axis): [nP*nA][ncB] -> [nP*nA][nB].
    if (puB && lB >= 1) {
        pureout.assign((size_t)nP * nA * nB, 0.0);
        const int nrows = nP * nA;
        const auto &coefs =
            libint2::solidharmonics::SolidHarmonicsCoefficients<double>::instance(lB);
        for (int row = 0; row < nrows; ++row) {
            const double *src = &tmp2[(size_t)row * ncB];
            double *dst = &pureout[(size_t)row * nB];
            for (int s = 0; s < nB; ++s) {
                const auto nc = coefs.nnz(s);
                const auto *cidx = coefs.row_idx(s);
                const auto *cval = coefs.row_values(s);
                double acc = 0.0;
                for (int ic = 0; ic < nc; ++ic) acc += cval[ic] * src[cidx[ic]];
                dst[s] = acc;
            }
        }
    } else {
        pureout = tmp2;
    }
}

// 2-center: transform [ncP][ncQ] -> [nP][nQ].
void transform_cart_to_pure2(const Shell &shP, const Shell &shQ,
                             const std::vector<double> &cart,
                             std::vector<double> &pureout) {
    const int lP = shP.contr[0].l, lQ = shQ.contr[0].l;
    const bool puP = shP.contr[0].pure, puQ = shQ.contr[0].pure;
    const int ncP = ncart_of(lP), ncQ = ncart_of(lQ);
    const int nP = puP ? npure_of(lP) : ncP;
    const int nQ = puQ ? npure_of(lQ) : ncQ;
    std::vector<double> tmp1;  // [nP][ncQ]
    if (puP && lP >= 1) {
        tform_axis(lP, ncQ, cart, tmp1);
    } else {
        tmp1 = cart;
    }
    if (puQ && lQ >= 1) {
        pureout.assign((size_t)nP * nQ, 0.0);
        const auto &coefs =
            libint2::solidharmonics::SolidHarmonicsCoefficients<double>::instance(lQ);
        for (int row = 0; row < nP; ++row) {
            const double *src = &tmp1[(size_t)row * ncQ];
            double *dst = &pureout[(size_t)row * nQ];
            for (int s = 0; s < nQ; ++s) {
                const auto nc = coefs.nnz(s);
                const auto *cidx = coefs.row_idx(s);
                const auto *cval = coefs.row_values(s);
                double acc = 0.0;
                for (int ic = 0; ic < nc; ++ic) acc += cval[ic] * src[cidx[ic]];
                dst[s] = acc;
            }
        }
    } else {
        pureout = tmp1;
    }
}

// 4-center: transform [ncA][ncB][ncC][ncD] -> [nA][nB][nC][nD], axis by axis,
// matching each shell's own pure/cartesian flag. Same strategy as
// transform_cart_to_pure3, with one more middle axis.
void transform_cart_to_pure4(const Shell &shA, const Shell &shB,
                             const Shell &shC, const Shell &shD,
                             const std::vector<double> &cart,
                             std::vector<double> &pureout) {
    const int lA = shA.contr[0].l, lB = shB.contr[0].l;
    const int lC = shC.contr[0].l, lD = shD.contr[0].l;
    const bool puA = shA.contr[0].pure, puB = shB.contr[0].pure;
    const bool puC = shC.contr[0].pure, puD = shD.contr[0].pure;
    const int ncA = ncart_of(lA), ncB = ncart_of(lB);
    const int ncC = ncart_of(lC), ncD = ncart_of(lD);
    const int nA = puA ? npure_of(lA) : ncA;
    const int nB = puB ? npure_of(lB) : ncB;
    const int nC = puC ? npure_of(lC) : ncC;
    const int nD = puD ? npure_of(lD) : ncD;

    // Axis A (outermost): one tform_axis pass with rest = ncB*ncC*ncD.
    std::vector<double> tmp1;  // [nA][ncB][ncC][ncD]
    if (puA && lA >= 1) {
        tform_axis(lA, ncB * ncC * ncD, cart, tmp1);
    } else {
        tmp1 = cart;
    }

    // Axis B: for each of the nA outer blocks, transform [ncB][ncC*ncD].
    std::vector<double> tmp2;  // [nA][nB][ncC][ncD]
    if (puB && lB >= 1) {
        tmp2.assign((size_t)nA * nB * ncC * ncD, 0.0);
        std::vector<double> sub_in((size_t)ncB * ncC * ncD), sub_out;
        for (int ia = 0; ia < nA; ++ia) {
            for (int i = 0; i < ncB * ncC * ncD; ++i)
                sub_in[i] = tmp1[((size_t)ia * ncB * ncC * ncD) + i];
            tform_axis(lB, ncC * ncD, sub_in, sub_out);
            for (int i = 0; i < nB * ncC * ncD; ++i)
                tmp2[((size_t)ia * nB * ncC * ncD) + i] = sub_out[i];
        }
    } else {
        tmp2 = tmp1;
    }

    // Axis C: for each of the nA*nB outer blocks, transform [ncC][ncD].
    std::vector<double> tmp3;  // [nA][nB][nC][ncD]
    if (puC && lC >= 1) {
        tmp3.assign((size_t)nA * nB * nC * ncD, 0.0);
        std::vector<double> sub_in((size_t)ncC * ncD), sub_out;
        const int nouter = nA * nB;
        for (int ob = 0; ob < nouter; ++ob) {
            for (int i = 0; i < ncC * ncD; ++i)
                sub_in[i] = tmp2[((size_t)ob * ncC * ncD) + i];
            tform_axis(lC, ncD, sub_in, sub_out);
            for (int i = 0; i < nC * ncD; ++i)
                tmp3[((size_t)ob * nC * ncD) + i] = sub_out[i];
        }
    } else {
        tmp3 = tmp2;
    }

    // Axis D (innermost): [nA*nB*nC][ncD] -> [nA*nB*nC][nD].
    if (puD && lD >= 1) {
        pureout.assign((size_t)nA * nB * nC * nD, 0.0);
        const int nrows = nA * nB * nC;
        const auto &coefs =
            libint2::solidharmonics::SolidHarmonicsCoefficients<double>::instance(lD);
        for (int row = 0; row < nrows; ++row) {
            const double *src = &tmp3[(size_t)row * ncD];
            double *dst = &pureout[(size_t)row * nD];
            for (int s = 0; s < nD; ++s) {
                const auto nc = coefs.nnz(s);
                const auto *cidx = coefs.row_idx(s);
                const auto *cval = coefs.row_values(s);
                double acc = 0.0;
                for (int ic = 0; ic < nc; ++ic) acc += cval[ic] * src[cidx[ic]];
                dst[s] = acc;
            }
        }
    } else {
        pureout = tmp3;
    }
}

} // anonymous namespace

/* TEMP DEBUG (milestone validation only; remove before Task 2). Loads tables
 * from `dir` and returns poly-10 interp_G(S,s,m,n), or NaN if uncovered/failed. */
extern "C" double scf_terfc_debug_interp_G(const char *dir, double S, double s,
                                           int m, int n) {
    try {
        auto set = get_terfc_tables(table_dir_arg(dir));
        if (!set) return std::nan("");
        double out = 0.0;
        if (!interp_G(*set, S, s, m, n, out)) return std::nan("");
        return out;
    } catch (...) {
        return std::nan("");
    }
}

/* TEST-ONLY hook: evaluate G_{m,0}(S,s) via the SHIPPED far-field Poisson
 * series (terf_G_series — the exact code path terf_aux uses for out-of-table
 * (S,s)), so the Rust oracle-anchor tests exercise production code, not a
 * reimplementation. Returns NaN on invalid m or internal error (never
 * unwinds across the C ABI). */
extern "C" double scf_terfc_debug_series_G(double S, double s, int m) {
    try {
        if (m < 0 || m >= TERFC_DIMM) return std::nan("");
        double G[TERFC_DIMM];
        terf_G_series(S, s, m, G);
        return G[m];
    } catch (...) {
        return std::nan("");
    }
}

/* TEST-ONLY hook: evaluate G_{m,0}(S,s) via terf_G_tail -- the exact route
 * terf_aux takes for out-of-table (S,s) in production (FERRIC_TERF_TAIL unset),
 * including the s > TERF_TAIL_S_MAX log-space branch. Returns NaN on invalid m
 * or internal error (never unwinds across the C ABI). */
extern "C" double scf_terfc_debug_tail_G(double S, double s, int m) {
    try {
        if (m < 0 || m >= TERFC_DIMM) return std::nan("");
        double G[TERFC_DIMM];
        terf_G_tail(S, s, m, G);
        return G[m];
    } catch (...) {
        return std::nan("");
    }
}

/* TEMP DEBUG (milestone validation only; remove before Task 2). Computes the
 * Coulomb 3-center block (shP|sh1 sh2) via the SAME MD machinery the terfc path
 * uses (use_boys=true), so a comparison against libint's scf_compute_eri3
 * validates normalisation + cart->spherical ordering independently of the tables.
 * Writes nP*n1*n2 spherical doubles; returns n or negative on error. */
extern "C" int scf_terfc_debug_coulomb_eri3(const scf_basis *obs,
                                            const scf_basis *dfbs,
                                            int shP, int sh1, int sh2,
                                            double *out) {
    try {
        if (!obs || !dfbs || !out) return SCF_EINVAL;
        const Shell &shPsh = dfbs->bs[shP];
        const Shell &shAsh = obs->bs[sh1];
        const Shell &shBsh = obs->bs[sh2];
        if (eri3_Ltot_exceeds_tables(shPsh, shAsh, shBsh)) return SCF_EINVAL;
        std::vector<double> cart;
        md_terms::eri3_values(shPsh, shAsh, shBsh, MdKernel::Coulomb, nullptr, 0.0, 0.0,
                              /*precision=*/0.0, cart);
        int n = dfbs->nfunc[shP] * obs->nfunc[sh1] * obs->nfunc[sh2];
        std::vector<double> pureout;
        transform_cart_to_pure3(shPsh, shAsh, shBsh, cart, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

/* Validation hook: the 4-center MD path run with the plain Coulomb kernel
 * (use_boys=true, no tables), so it can be compared quartet-for-quartet against
 * libint2's own scf_compute_eri_quartet. This is THE check that validates the
 * new contraction -- the ket-side (-1)^(t+u+v) sign, the 2*pi^2.5/(p q sqrt(p+q))
 * prefactor, the [n1][n2][n3][n4] layout and the four-axis solid-harmonic
 * transform -- against an independent implementation. terf+terfc==coulomb cannot
 * do that job: both sides share this machinery, so an error cancels.
 * Writes n1*n2*n3*n4 doubles; returns that count, or a negative SCF_E* code. */
extern "C" int scf_debug_coulomb_eri4(const scf_basis *obs, int sh1, int sh2,
                                      int sh3, int sh4, double *out) {
    try {
        if (!obs || !out) return SCF_EINVAL;
        const Shell &shAsh = obs->bs[sh1];
        const Shell &shBsh = obs->bs[sh2];
        const Shell &shCsh = obs->bs[sh3];
        const Shell &shDsh = obs->bs[sh4];
        if (eri4_Ltot_exceeds_tables(shAsh, shBsh, shCsh, shDsh)) {
            return SCF_EINVAL;
        }
        const int n = obs->nfunc[sh1] * obs->nfunc[sh2] * obs->nfunc[sh3] *
                      obs->nfunc[sh4];
        std::vector<double> cart;
        const bool any = compute_cart_eri4(shAsh, shBsh, shCsh, shDsh, nullptr,
                                           0.0, 0.0, /*use_boys=*/true, cart);
        if (!any) {
            for (int i = 0; i < n; ++i) out[i] = 0.0;
            return n;  // genuinely screened; libint2 should agree it is ~0
        }
        std::vector<double> pureout;
        transform_cart_to_pure4(shAsh, shBsh, shCsh, shDsh, cart, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

/* TEMP DEBUG (milestone validation only; remove before Task 2). Returns the raw
 * pre-transform Cartesian terf block (use_boys=false) for (shP|sh1 sh2), so the
 * per-cart-component terf vs coulomb structure can be inspected. Writes
 * ncartP*ncartA*ncartB doubles; returns that count, or negative on error. The
 * `which`=0 -> coulomb cart, `which`=1 -> terf cart. r0/omega from args. */
/* --------------------------------------------------------------------------
 *  C ABI: terfc engine creation and compute.
 *
 *  Engine creation loads the four G_{m,n}(S,s) tables (process-global cache)
 *  and stashes r0/omega/precision/max_L + the table shared_ptr on scf_engine.
 *  The compute functions build the Cartesian OS integrals and apply libint2's
 *  solid-harmonic transform for byte-compatible spherical output.
 *
 *  Every function wraps its body in try/catch(...) and returns SCF_EINTERNAL on
 *  any C++ exception -- a throw must never unwind across the C ABI (UB).
 * -------------------------------------------------------------------------- */

extern "C" scf_engine *scf_engine_create_terfc_3center(double r0, double omega,
                                                       int max_nprim, int max_L,
                                                       double precision,
                                                       const char *table_dir) {
    (void)max_nprim;
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        auto tables = get_terfc_tables(table_dir_arg(table_dir));
        if (!tables) return nullptr;
        auto *out = new (std::nothrow) scf_engine{Engine()};
        if (!out) return nullptr;
        out->is_terfc = true;
        out->r0 = r0;
        out->omega = omega;
        out->precision = precision;
        out->max_L = max_L;
        out->terfc_tables = std::move(tables);
        return out;
    } catch (...) {
        return nullptr;
    }
}

extern "C" scf_engine *scf_engine_create_terfc_2center(double r0, double omega,
                                                       int max_nprim, int max_L,
                                                       double precision,
                                                       const char *table_dir) {
    // Same engine payload as the 3-center variant; the 2-center metric reuses
    // the identical table set and OS base (aux-aux instead of aux-obs pair).
    return scf_engine_create_terfc_3center(r0, omega, max_nprim, max_L, precision,
                                           table_dir);
}

extern "C" int scf_compute_terfc_eri3(scf_engine *eng, const scf_basis *obs,
                                      const scf_basis *dfbs,
                                      int shP, int sh1, int sh2, double *out) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables) return SCF_EINVAL;
        if (!obs || !dfbs || !out) return SCF_EINVAL;
        const Shell &shPsh = dfbs->bs[shP];
        const Shell &shAsh = obs->bs[sh1];
        const Shell &shBsh = obs->bs[sh2];

        // terfc = coulomb - terf. Both use the identical MD machinery (same
        // ordering, prefactor, normalisation, cart->pure transform), so the
        // subtraction is valid element-by-element in the Cartesian basis.
        if (eri3_Ltot_exceeds_tables(shPsh, shAsh, shBsh)) return SCF_EINVAL;
        // One MD pass with the difference formed on the R seeds
        // (md_terms::eri3_values); compute_cart_eri3 run twice and subtracted
        // is the reference (scf_debug_md_reference_eri3).
        if (md_terms::use_reference.load(std::memory_order_relaxed))
            return scf_debug_md_reference_eri3(eng, obs, dfbs, shP, sh1, sh2, out);
        std::vector<double> cart;
        md_terms::eri3_values(shPsh, shAsh, shBsh, MdKernel::Terfc,
                              eng->terfc_tables.get(), eng->omega, eng->r0,
                              eng->precision, cart);
        int n = dfbs->nfunc[shP] * obs->nfunc[sh1] * obs->nfunc[sh2];
        std::vector<double> pureout;
        transform_cart_to_pure3(shPsh, shAsh, shBsh, cart, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

extern "C" int scf_compute_terfc_eri2(scf_engine *eng, const scf_basis *dfbs,
                                      int shP, int shQ, double *out) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables) return SCF_EINVAL;
        if (!dfbs || !out) return SCF_EINVAL;
        const Shell &shPsh = dfbs->bs[shP];
        const Shell &shQsh = dfbs->bs[shQ];

        if (eri2_Ltot_exceeds_tables(shPsh, shQsh)) return SCF_EINVAL;
        std::vector<double> cart_coul, cart_terf;
        bool any_c = compute_cart_eri2(shPsh, shQsh, nullptr,
                                       eng->omega, eng->r0, /*use_boys=*/true,
                                       cart_coul);
        bool any_t = compute_cart_eri2(shPsh, shQsh, eng->terfc_tables.get(),
                                       eng->omega, eng->r0, /*use_boys=*/false,
                                       cart_terf);
        int nP = dfbs->nfunc[shP];
        int nQ = dfbs->nfunc[shQ];
        int n = nP * nQ;
        std::vector<double> cart(cart_coul.size(), 0.0);
        if (any_c) cart = cart_coul;
        if (any_t) {
            if (cart_terf.size() != cart.size()) return SCF_EINTERNAL;
            for (size_t i = 0; i < cart.size(); ++i) cart[i] -= cart_terf[i];
        }
        std::vector<double> pureout;
        transform_cart_to_pure2(shPsh, shQsh, cart, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

/* --------------------------------------------------------------------------
 *  C ABI: terf (tempered LR complement) engine creation and compute.
 *
 *  terf(r,r0)/r = erf-like LONG-RANGE piece of the exact tempered kernel:
 *      terf(r,r0)/r = (erf(w(r-r0)) + erf(w(r+r0))) / (2 r),  w = 1/(r0 sqrt2)
 *  identically the "cart_terf" Cartesian block already computed inside
 *  scf_compute_terfc_eri3/2 (terfc = coulomb - terf). This entry point
 *  returns that SAME block directly instead of subtracting it from Coulomb,
 *  so terf + terfc = coulomb holds at machine precision by construction
 *  (both share the identical table lookup / OS recurrence / cart->pure
 *  transform code path -- only the final combine differs).
 *
 *  Engine creation reuses scf_engine_create_terfc_3center's table-loading
 *  logic verbatim; only the is_terf_complement tag differs, so the SAME
 *  process-global table cache (get_terfc_tables) is shared between the terf
 *  and terfc engines for a given table_dir.
 * -------------------------------------------------------------------------- */

extern "C" scf_engine *scf_engine_create_terf_3center(double r0, double omega,
                                                      int max_nprim, int max_L,
                                                      double precision,
                                                      const char *table_dir) {
    scf_engine *eng = scf_engine_create_terfc_3center(r0, omega, max_nprim, max_L,
                                                       precision, table_dir);
    if (eng) eng->is_terf_complement = true;
    return eng;
}

extern "C" scf_engine *scf_engine_create_terf_2center(double r0, double omega,
                                                      int max_nprim, int max_L,
                                                      double precision,
                                                      const char *table_dir) {
    scf_engine *eng = scf_engine_create_terfc_2center(r0, omega, max_nprim, max_L,
                                                       precision, table_dir);
    if (eng) eng->is_terf_complement = true;
    return eng;
}

extern "C" int scf_compute_terf_eri3(scf_engine *eng, const scf_basis *obs,
                                     const scf_basis *dfbs,
                                     int shP, int sh1, int sh2, double *out) {
    try {
        if (!eng || !eng->is_terfc || !eng->is_terf_complement || !eng->terfc_tables) {
            return SCF_EINVAL;
        }
        if (!obs || !dfbs || !out) return SCF_EINVAL;
        const Shell &shPsh = dfbs->bs[shP];
        const Shell &shAsh = obs->bs[sh1];
        const Shell &shBsh = obs->bs[sh2];

        // terf is the SAME Cartesian block terfc subtracts from Coulomb --
        // return it directly (no combine), so terf + terfc = coulomb exactly.
        if (eri3_Ltot_exceeds_tables(shPsh, shAsh, shBsh)) return SCF_EINVAL;
        if (md_terms::use_reference.load(std::memory_order_relaxed))
            return scf_debug_md_reference_eri3(eng, obs, dfbs, shP, sh1, sh2, out);
        std::vector<double> cart_terf;
        md_terms::eri3_values(shPsh, shAsh, shBsh, MdKernel::Terf,
                              eng->terfc_tables.get(), eng->omega, eng->r0,
                              eng->precision, cart_terf);
        int n = dfbs->nfunc[shP] * obs->nfunc[sh1] * obs->nfunc[sh2];
        std::vector<double> pureout;
        transform_cart_to_pure3(shPsh, shAsh, shBsh, cart_terf, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

extern "C" int scf_compute_terfc_eri4(scf_engine *eng, const scf_basis *obs,
                                      int sh1, int sh2, int sh3, int sh4,
                                      double *out) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables) return SCF_EINVAL;
        if (!obs || !out) return SCF_EINVAL;
        // All four shells come from the orbital basis: a (PQ|PQ) Schwarz /
        // CSB quartet is drawn from ONE basis, so there is no dfbs argument.
        const Shell &shAsh = obs->bs[sh1];
        const Shell &shBsh = obs->bs[sh2];
        const Shell &shCsh = obs->bs[sh3];
        const Shell &shDsh = obs->bs[sh4];
        // Too-high total L is a refusal, not a screened block: returning zeros
        // here would understate a Schwarz/CSB bound instead of reporting a gap.
        if (eri4_Ltot_exceeds_tables(shAsh, shBsh, shCsh, shDsh)) {
            return SCF_EINVAL;
        }

        // terfc = coulomb - terf. Both use the identical MD machinery (same
        // ordering, prefactor, normalisation, cart->pure transform), so the
        // subtraction is valid element-by-element in the Cartesian basis.
        std::vector<double> cart_coul, cart_terf;
        bool any_c = compute_cart_eri4(shAsh, shBsh, shCsh, shDsh, nullptr,
                                       eng->omega, eng->r0, /*use_boys=*/true,
                                       cart_coul);
        bool any_t = compute_cart_eri4(shAsh, shBsh, shCsh, shDsh,
                                       eng->terfc_tables.get(), eng->omega,
                                       eng->r0, /*use_boys=*/false, cart_terf);
        int n1 = obs->nfunc[sh1];
        int n2 = obs->nfunc[sh2];
        int n3 = obs->nfunc[sh3];
        int n4 = obs->nfunc[sh4];
        int n = n1 * n2 * n3 * n4;
        if (!any_c && !any_t) {
            for (int i = 0; i < n; ++i) out[i] = 0.0;
            return 0;  // fully screened
        }
        // Form the Cartesian difference (terf may screen where Coulomb doesn't;
        // treat a screened piece as an all-zero block of the right size).
        std::vector<double> cart(cart_coul.size(), 0.0);
        if (any_c) cart = cart_coul;
        if (any_t) {
            if (cart_terf.size() != cart.size()) return SCF_EINTERNAL;
            for (size_t i = 0; i < cart.size(); ++i) cart[i] -= cart_terf[i];
        }
        std::vector<double> pureout;
        transform_cart_to_pure4(shAsh, shBsh, shCsh, shDsh, cart, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

extern "C" int scf_compute_terf_eri2(scf_engine *eng, const scf_basis *dfbs,
                                     int shP, int shQ, double *out) {
    try {
        if (!eng || !eng->is_terfc || !eng->is_terf_complement || !eng->terfc_tables) {
            return SCF_EINVAL;
        }
        if (!dfbs || !out) return SCF_EINVAL;
        const Shell &shPsh = dfbs->bs[shP];
        const Shell &shQsh = dfbs->bs[shQ];

        if (eri2_Ltot_exceeds_tables(shPsh, shQsh)) return SCF_EINVAL;
        std::vector<double> cart_terf;
        bool any_t = compute_cart_eri2(shPsh, shQsh, eng->terfc_tables.get(),
                                       eng->omega, eng->r0, /*use_boys=*/false,
                                       cart_terf);
        int nP = dfbs->nfunc[shP];
        int nQ = dfbs->nfunc[shQ];
        int n = nP * nQ;
        if (!any_t) {
            for (int i = 0; i < n; ++i) out[i] = 0.0;
            return 0;
        }
        std::vector<double> pureout;
        transform_cart_to_pure2(shPsh, shQsh, cart_terf, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

/* --------------------------------------------------------------------------
 *  C ABI: first nuclear derivatives of the terf / terfc table integrals.
 *
 *  compute_cart_eri3_deriv / compute_cart_eri2_deriv (the MD kernels above)
 *  followed by the solid-harmonic transform of each derivative block. The
 *  layout is libint2's: 3-center [dP, d1, d2] x [x, y, z], 2-center
 *  [dP, dQ] x [x, y, z], each block row-major and spherical where a shell is
 *  pure. The table engines never screen, so a successful call always writes
 *  every block.
 * -------------------------------------------------------------------------- */
namespace {

// `reference` selects compute_cart_eri3_deriv (the kernel md_terms::eri3_derivs
// is checked against) instead of md_terms::eri3_derivs.
int md_eri3_deriv_entry(MdKernel kernel, const TerfcTableSet *tables, double omega,
                        double r0, const scf_basis *obs, const scf_basis *dfbs,
                        int shP, int sh1, int sh2, double *out, int out_len,
                        bool reference = false) {
    if (!obs || !dfbs || !out) return SCF_EINVAL;
    if (shP < 0 || sh1 < 0 || sh2 < 0 || shP >= (int)dfbs->bs.size() ||
        sh1 >= (int)obs->bs.size() || sh2 >= (int)obs->bs.size()) {
        return SCF_EINVAL;
    }
    const Shell &sP = dfbs->bs[shP];
    const Shell &sA = obs->bs[sh1];
    const Shell &sB = obs->bs[sh2];
    // One unit more angular momentum than the values: refuse at the table depth.
    if (sP.contr[0].l + sA.contr[0].l + sB.contr[0].l + 1 >= TERFC_DIMM) return SCF_EINVAL;
    const int n = dfbs->nfunc[shP] * obs->nfunc[sh1] * obs->nfunc[sh2];
    if (out_len < 9 * n) return SCF_EINVAL;
    std::vector<double> cart;
    if (reference || md_terms::use_reference.load(std::memory_order_relaxed)) {
        compute_cart_eri3_deriv(sP, sA, sB, kernel, tables, omega, r0, cart);
    } else {
        md_terms::eri3_derivs(sP, sA, sB, kernel, tables, omega, r0, cart);
    }
    const size_t cblk = cart.size() / 9;
    std::vector<double> one(cblk), pure;
    for (int d = 0; d < 9; ++d) {
        std::copy(cart.begin() + d * cblk, cart.begin() + (d + 1) * cblk, one.begin());
        transform_cart_to_pure3(sP, sA, sB, one, pure);
        if ((int)pure.size() != n) return SCF_EINTERNAL;
        std::copy(pure.begin(), pure.end(), out + (size_t)d * n);
    }
    return 9 * n;
}

int md_eri2_deriv_entry(MdKernel kernel, const TerfcTableSet *tables, double omega,
                        double r0, const scf_basis *dfbs, int shP, int shQ,
                        double *out, int out_len) {
    if (!dfbs || !out) return SCF_EINVAL;
    if (shP < 0 || shQ < 0 || shP >= (int)dfbs->bs.size() || shQ >= (int)dfbs->bs.size()) {
        return SCF_EINVAL;
    }
    const Shell &sP = dfbs->bs[shP];
    const Shell &sQ = dfbs->bs[shQ];
    if (sP.contr[0].l + sQ.contr[0].l + 1 >= TERFC_DIMM) return SCF_EINVAL;
    const int n = dfbs->nfunc[shP] * dfbs->nfunc[shQ];
    if (out_len < 6 * n) return SCF_EINVAL;
    std::vector<double> cart;
    compute_cart_eri2_deriv(sP, sQ, kernel, tables, omega, r0, cart);
    const size_t cblk = cart.size() / 6;
    std::vector<double> one(cblk), pure;
    for (int d = 0; d < 6; ++d) {
        std::copy(cart.begin() + d * cblk, cart.begin() + (d + 1) * cblk, one.begin());
        transform_cart_to_pure2(sP, sQ, one, pure);
        if ((int)pure.size() != n) return SCF_EINTERNAL;
        std::copy(pure.begin(), pure.end(), out + (size_t)d * n);
    }
    return 6 * n;
}

} // anonymous namespace

extern "C" int scf_compute_terf_table_eri3_deriv(scf_engine *eng, const scf_basis *obs,
                                                 const scf_basis *dfbs, int shP, int sh1,
                                                 int sh2, double *out, int out_len) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables) return SCF_EINVAL;
        const MdKernel k = eng->is_terf_complement ? MdKernel::Terf : MdKernel::Terfc;
        return md_eri3_deriv_entry(k, eng->terfc_tables.get(), eng->omega, eng->r0, obs,
                                   dfbs, shP, sh1, sh2, out, out_len);
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

extern "C" int scf_compute_terf_table_eri2_deriv(scf_engine *eng, const scf_basis *dfbs,
                                                 int shP, int shQ, double *out,
                                                 int out_len) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables) return SCF_EINVAL;
        const MdKernel k = eng->is_terf_complement ? MdKernel::Terf : MdKernel::Terfc;
        return md_eri2_deriv_entry(k, eng->terfc_tables.get(), eng->omega, eng->r0, dfbs,
                                   shP, shQ, out, out_len);
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

extern "C" int scf_debug_md_coulomb_eri3_deriv(const scf_basis *obs, const scf_basis *dfbs,
                                               int shP, int sh1, int sh2, double *out,
                                               int out_len) {
    try {
        return md_eri3_deriv_entry(MdKernel::Coulomb, nullptr, 0.0, 0.0, obs, dfbs, shP,
                                   sh1, sh2, out, out_len);
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

extern "C" int scf_debug_md_coulomb_eri2_deriv(const scf_basis *dfbs, int shP, int shQ,
                                               double *out, int out_len) {
    try {
        return md_eri2_deriv_entry(MdKernel::Coulomb, nullptr, 0.0, 0.0, dfbs, shP, shQ,
                                   out, out_len);
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

// The reference MD kernels (compute_cart_eri3, run twice and subtracted for
// terfc, and compute_cart_eri3_deriv) on a terf/terfc table engine, for
// checking md_terms against them. Same layouts and return contracts as
// scf_compute_terf{,c}_eri3 and scf_compute_terf_table_eri3_deriv.
extern "C" int scf_debug_md_reference_eri3(scf_engine *eng, const scf_basis *obs,
                                           const scf_basis *dfbs, int shP, int sh1,
                                           int sh2, double *out) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables || !obs || !dfbs || !out)
            return SCF_EINVAL;
        if (shP < 0 || sh1 < 0 || sh2 < 0 || shP >= (int)dfbs->bs.size() ||
            sh1 >= (int)obs->bs.size() || sh2 >= (int)obs->bs.size())
            return SCF_EINVAL;
        const Shell &sP = dfbs->bs[shP];
        const Shell &sA = obs->bs[sh1];
        const Shell &sB = obs->bs[sh2];
        if (eri3_Ltot_exceeds_tables(sP, sA, sB)) return SCF_EINVAL;
        std::vector<double> cart, cart_terf;
        compute_cart_eri3(sP, sA, sB, eng->terfc_tables.get(), eng->omega, eng->r0,
                          /*use_boys=*/false, cart_terf);
        if (eng->is_terf_complement) {
            cart = cart_terf;
        } else {
            compute_cart_eri3(sP, sA, sB, nullptr, eng->omega, eng->r0,
                              /*use_boys=*/true, cart);
            for (size_t i = 0; i < cart.size(); ++i) cart[i] -= cart_terf[i];
        }
        const int n = dfbs->nfunc[shP] * obs->nfunc[sh1] * obs->nfunc[sh2];
        std::vector<double> pureout;
        transform_cart_to_pure3(sP, sA, sB, cart, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        std::copy(pureout.begin(), pureout.end(), out);
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

// Primitive triples the value kernel evaluates for one shell triple at the
// engine's precision; `total` receives the number there are.
extern "C" int scf_debug_md_eri3_prims(scf_engine *eng, const scf_basis *obs,
                                       const scf_basis *dfbs, int shP, int sh1, int sh2,
                                       int *total) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables || !obs || !dfbs || !total)
            return SCF_EINVAL;
        if (shP < 0 || sh1 < 0 || sh2 < 0 || shP >= (int)dfbs->bs.size() ||
            sh1 >= (int)obs->bs.size() || sh2 >= (int)obs->bs.size())
            return SCF_EINVAL;
        const Shell &sP = dfbs->bs[shP];
        const Shell &sA = obs->bs[sh1];
        const Shell &sB = obs->bs[sh2];
        if (eri3_Ltot_exceeds_tables(sP, sA, sB)) return SCF_EINVAL;
        *total = (int)(sP.alpha.size() * sA.alpha.size() * sB.alpha.size());
        std::vector<double> cart;
        return md_terms::eri3_values(
            sP, sA, sB, eng->is_terf_complement ? MdKernel::Terf : MdKernel::Terfc,
            eng->terfc_tables.get(), eng->omega, eng->r0, eng->precision, cart);
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

extern "C" int scf_debug_md_reference_eri3_deriv(scf_engine *eng, const scf_basis *obs,
                                                 const scf_basis *dfbs, int shP, int sh1,
                                                 int sh2, double *out, int out_len) {
    try {
        if (!eng || !eng->is_terfc || !eng->terfc_tables) return SCF_EINVAL;
        const MdKernel k = eng->is_terf_complement ? MdKernel::Terf : MdKernel::Terfc;
        return md_eri3_deriv_entry(k, eng->terfc_tables.get(), eng->omega, eng->r0, obs,
                                   dfbs, shP, sh1, sh2, out, out_len, /*reference=*/true);
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

// Process-wide test switch: nonzero routes scf_compute_terf{,c}_eri3 and
// scf_compute_terf_table_eri3_deriv through the reference kernels.
extern "C" void scf_debug_md_use_reference(int on) {
    md_terms::use_reference.store(on != 0, std::memory_order_relaxed);
}

extern "C" int scf_compute_terf_eri4(scf_engine *eng, const scf_basis *obs,
                                     int sh1, int sh2, int sh3, int sh4,
                                     double *out) {
    try {
        if (!eng || !eng->is_terfc || !eng->is_terf_complement || !eng->terfc_tables) {
            return SCF_EINVAL;
        }
        if (!obs || !out) return SCF_EINVAL;
        const Shell &shAsh = obs->bs[sh1];
        const Shell &shBsh = obs->bs[sh2];
        const Shell &shCsh = obs->bs[sh3];
        const Shell &shDsh = obs->bs[sh4];
        // Too-high total L is a refusal, not a screened block: returning zeros
        // here would understate a Schwarz/CSB bound instead of reporting a gap.
        if (eri4_Ltot_exceeds_tables(shAsh, shBsh, shCsh, shDsh)) {
            return SCF_EINVAL;
        }

        // terf is the SAME Cartesian block terfc subtracts from Coulomb --
        // return it directly (no combine), so terf + terfc = coulomb exactly.
        std::vector<double> cart_terf;
        bool any_t = compute_cart_eri4(shAsh, shBsh, shCsh, shDsh,
                                       eng->terfc_tables.get(), eng->omega,
                                       eng->r0, /*use_boys=*/false, cart_terf);
        int n1 = obs->nfunc[sh1];
        int n2 = obs->nfunc[sh2];
        int n3 = obs->nfunc[sh3];
        int n4 = obs->nfunc[sh4];
        int n = n1 * n2 * n3 * n4;
        if (!any_t) {
            for (int i = 0; i < n; ++i) out[i] = 0.0;
            return 0;  // fully screened
        }
        std::vector<double> pureout;
        transform_cart_to_pure4(shAsh, shBsh, shCsh, shDsh, cart_terf, pureout);
        if ((int)pureout.size() != n) return SCF_EINTERNAL;
        for (int i = 0; i < n; ++i) out[i] = pureout[i];
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}

/* Gate for STEP 1: terf_gm_eval_impl must reproduce terf_aux BIT-FOR-BIT when
 * fed libint2-convention arguments. Returns the number of (rho,T,omega,r0,m)
 * samples compared, or a negative SCF_E* code. `*mismatches` receives the count
 * of non-bit-identical values -- it MUST be 0. */
extern "C" int scf_terf_gm_eval_matches_terf_aux(const char *table_dir,
                                                 int *mismatches,
                                                 double *worst_abs_diff) {
    try {
        auto set = get_terfc_tables(table_dir_arg(table_dir));
        if (!set) return SCF_EINVAL;
        int compared = 0, bad = 0;
        double worst = 0.0;
        const int mmax = 8;
        double A[TERFC_DIMM], B[TERFC_DIMM];
        // Span the regimes that matter: table-covered and series-fallback, tight
        // and diffuse primitives, both curvature-linked and decoupled omega.
        for (double rho : {0.05, 0.25, 1.0, 4.0, 20.0, 100.0}) {
            for (double pq2 : {0.0, 0.01, 0.5, 2.0, 10.0, 50.0, 200.0}) {
                for (double r0 : {0.75, 1.0, 2.0, 4.0}) {
                    for (double wmul : {1.0, 2.0}) {
                        const double omega = wmul / (r0 * std::sqrt(2.0));
                        const double T = rho * pq2;
                        // reference: the existing production path
                        const double omega2 = omega * omega;
                        const double phi2 = rho * omega2 / (rho + omega2);
                        const double S = phi2 * pq2;
                        const double sarg = phi2 * r0 * r0;
                        const double pot = std::sqrt(phi2 / rho);
                        const bool ok_ref = terf_aux(*set, S, sarg, pot, mmax, A);
                        const bool ok_new =
                            terf_gm_eval_impl(*set, rho, T, mmax, omega, r0, B);
                        if (ok_ref != ok_new) { ++bad; continue; }
                        if (!ok_ref) continue;
                        for (int m = 0; m <= mmax; ++m) {
                            ++compared;
                            unsigned long long ba, bb;
                            std::memcpy(&ba, &A[m], 8);
                            std::memcpy(&bb, &B[m], 8);
                            if (ba != bb) {
                                ++bad;
                                const double d = std::fabs(A[m] - B[m]);
                                if (d > worst) worst = d;
                            }
                        }
                    }
                }
            }
        }
        if (mismatches) *mismatches = bad;
        if (worst_abs_diff) *worst_abs_diff = worst;
        return compared;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}


#ifdef FERRIC_LIBINT2_TERF
/* STEP 4: create a libint2 engine driving Operator::terf, so terf rides the
 * SAME generated recurrences as Coulomb/erfc instead of the hand-rolled MD
 * driver (which measured 25.4x slower than libint2 with no tables at all).
 *
 * `braket` selects 2-, 3- or 4-center: 2 -> xs_xs, 3 -> xs_xx, 4 -> xx_xx.
 * Loads the tables and installs the core-eval hook BEFORE the engine exists,
 * so no worker thread can race the first table load.
 *
 * max_L cap (#234). libint2 sizes its core evaluator for
 * mmax = braket_rank() * max_L + deriv_order (Engine::make_core_eval_pack)
 * and asks each primitive set for mmax = l0 + l1 + l2 + l3 + deriv_order,
 * where the unit shells of xs_* brakets carry l = 0. This engine is
 * deriv_order 0, so the worst mmax is braket * max_L: 2*max_L for xs_xs,
 * 3*max_L for xs_xx, 4*max_L for xx_xx. The tables and terf_aux's series
 * buffer hold m < TERFC_DIMM, so any max_L whose worst mmax reaches
 * TERFC_DIMM is refused here rather than allowed to read and write out of
 * bounds later (xx_xx: max_L <= 5, xs_xx: <= 7, xs_xs: <= 11). If derivative
 * engines are ever built on this path the bound becomes
 * (TERFC_DIMM - 1 - deriv_order) / braket.
 *
 * A max_L past what the linked libint2 was generated for
 * (scf_libint2_eri_max_l) is refused too, with its own status, instead of
 * surfacing as libint2's lmax_exceeded exception.
 *
 * `status` (may be null) receives SCF_OK on success; SCF_EINVAL for a bad
 * braket, max_nprim < 1, omega not finite and > 0, r0 not finite, or a max_L
 * outside [0, scf_terf_libint2_max_l]; SCF_ENOTIMPL for a max_L past
 * scf_libint2_eri_max_l; SCF_EUNSUPPORTED if the tables cannot be loaded;
 * SCF_EINTERNAL on any C++ exception. A non-OK status always comes with a
 * null return.
 */
extern "C" int scf_terf_libint2_max_l(int braket) {
    if (braket < 2 || braket > 4) return SCF_EINVAL;
    return (TERFC_DIMM - 1) / braket;   // deriv_order 0, see above
}

/* Largest max_L the linked libint2 can serve for a deriv-0 engine of
 * `braket` when EVERY shell may carry it (max_L is one number for all
 * centers). libint2 throws lmax_exceeded when max_L > LIBINT2_MAX_AM_<task>,
 * and the terf ctor first builds the engine at the default xx_xx braket
 * before set(bk), so the 4-center limit applies to every braket too. A
 * center-dependent build (2.13.1's 3eri) generates the bra (aux) center up
 * to LIBINT2_MAX_AM_<task> but the ket centers only up to
 * LIBINT2_MAX_AM_default; a ket shell past that ASSERTS ("null build function
 * ptr") at compute time instead of throwing, so the ket limit is the one
 * that counts. */
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri) && LIBINT2_CENTER_DEPENDENT_MAX_AM_3eri
#define FERRIC_TERF_3ERI_UNIFORM_MAX_AM std::min(LIBINT2_MAX_AM_3eri, LIBINT2_MAX_AM_default)
#else
#define FERRIC_TERF_3ERI_UNIFORM_MAX_AM LIBINT2_MAX_AM_3eri
#endif
#if defined(LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri) && LIBINT2_CENTER_DEPENDENT_MAX_AM_2eri
#define FERRIC_TERF_2ERI_UNIFORM_MAX_AM std::min(LIBINT2_MAX_AM_2eri, LIBINT2_MAX_AM_default)
#else
#define FERRIC_TERF_2ERI_UNIFORM_MAX_AM LIBINT2_MAX_AM_2eri
#endif
extern "C" int scf_libint2_eri_max_l(int braket) {
    switch (braket) {
        case 2: return std::min(LIBINT2_MAX_AM_eri, FERRIC_TERF_2ERI_UNIFORM_MAX_AM);
        case 3: return std::min(LIBINT2_MAX_AM_eri, FERRIC_TERF_3ERI_UNIFORM_MAX_AM);
        case 4: return LIBINT2_MAX_AM_eri;
        default: return SCF_EINVAL;
    }
}

extern "C" void scf_terf_libint2_inject_hook_fault(int on) {
    g_terf_hook_fault.store(on != 0, std::memory_order_relaxed);
}

extern "C" scf_engine *scf_engine_create_terf_libint2(double r0, double omega,
                                                      int braket, int max_nprim,
                                                      int max_L, double precision,
                                                      const char *table_dir,
                                                      int *status) {
    int st_local = SCF_OK;
    int &st = status ? *status : st_local;
    st = SCF_OK;
    const int max_l_allowed = scf_terf_libint2_max_l(braket);
    if (max_l_allowed < 0 || max_nprim < 1 || max_L < 0 || max_L > max_l_allowed ||
        !std::isfinite(omega) || !(omega > 0.0) || !std::isfinite(r0)) {
        st = SCF_EINVAL;
        return nullptr;
    }
    if (max_L > scf_libint2_eri_max_l(braket)) {
        st = SCF_ENOTIMPL;
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(libint_ctor_mutex);
    try {
        auto tables = get_terfc_tables(table_dir_arg(table_dir));
        if (!tables) {                     // tables missing => fail loudly
            st = SCF_EUNSUPPORTED;
            return nullptr;
        }
        // Install the hook ONCE per process. hook() is a plain (non-atomic)
        // function-pointer static in libint2's header; rewriting it on every
        // engine creation raced the reads libint2 makes from compute on other
        // threads' terf engines. The value never changes, and call_once's
        // completion happens-before any engine this or a later call returns.
        static std::once_flag terf_hook_once;
        std::call_once(terf_hook_once, [] {
            libint2::os_core_ints::terf_gm_eval<double>::hook() =
                &ferric_terf_libint2_hook;
        });

        libint2::BraKet bk;
        switch (braket) {
            case 2: bk = libint2::BraKet::xs_xs; break;
            case 3: bk = libint2::BraKet::xs_xx; break;
            case 4: bk = libint2::BraKet::xx_xx; break;
            default: st = SCF_EINVAL; return nullptr;
        }
        // NOTE: the 6th ctor arg is Params, NOT BraKet -- passing the BraKet
        // there silently mis-constructs and the engine fails. Follow the
        // working pattern used by scf_engine_create_3center: construct, then
        // .set(BraKet), then .set_params().
        auto *out = new (std::nothrow) scf_engine{
            Engine(libint2::Operator::terf, max_nprim, max_L, 0, precision)};
        if (!out) {
            st = SCF_EINTERNAL;
            return nullptr;
        }
        out->engine.set(bk);
        out->engine.set_params(std::array<double, 2>{{omega, r0}});
        // Both false: this engine is NOT the table-MD path. The compute
        // functions that branch on is_terfc must never see this handle --
        // it is driven through scf_compute_eri{2,3,_quartet} instead.
        out->is_terfc = false;
        out->is_terf_complement = false;
        out->r0 = r0;
        out->omega = omega;
        out->terfc_tables = std::move(tables);
        return out;
    } catch (...) {
        st = SCF_EINTERNAL;
        return nullptr;
    }
}
#endif

#ifdef FERRIC_LIBINT2_TERF
/* Test probe for the hook's own mmax guard (#234), the second line of defence
 * behind the max_L refusal above. With that refusal in place libint2 can no
 * longer hand the hook an over-deep mmax, so this calls the hook directly,
 * exactly as libint2's terf_gm_eval would. `Gm` must hold `gm_len >= mmax+1`
 * doubles (checked, so the probe itself never writes past the caller's
 * buffer). Returns SCF_OK if the hook evaluated, SCF_EINVAL if it refused
 * mmax, rho or omega (or the probe's own arguments are bad), SCF_EUNSUPPORTED
 * if the tables cannot be loaded or the hook returned false (it must not:
 * libint2 would zero-fill), SCF_EINTERNAL on any other exception. */
extern "C" int scf_terf_libint2_hook_probe(const char *table_dir, double rho,
                                           double T, int mmax, double omega,
                                           double r0, double *Gm, int gm_len) {
    try {
        if (!Gm || mmax < 0 || gm_len < mmax + 1) return SCF_EINVAL;
        auto set = get_terfc_tables(table_dir_arg(table_dir));
        if (!set) return SCF_EUNSUPPORTED;
        TerfHookTablesScope scope(set.get());   // what libint2's caller publishes
        try {
            return ferric_terf_libint2_hook(rho, T, mmax, omega, r0, Gm)
                       ? SCF_OK
                       : SCF_EUNSUPPORTED;
        } catch (const std::logic_error &) {   // out_of_range, invalid_argument
            return SCF_EINVAL;
        }
    } catch (...) {
        return SCF_EINTERNAL;
    }
}
#endif

#ifdef FERRIC_LIBINT2_TERF
/* STEP 4 accuracy gate: the libint2-native terf path vs the hand-rolled MD
 * path, on the SAME 3-index block. These will NOT be bit-identical (different
 * recurrence order), so the caller compares against a stated tolerance.
 * Writes max|libint2 - md| to *max_abs and max|.|/max|md| to *max_rel.
 * Returns the number of elements compared, or a negative SCF_E* code. */
extern "C" int scf_terf_libint2_vs_md_eri3(const scf_basis *obs,
                                           const scf_basis *dfbs,
                                           int shP, int sh1, int sh2,
                                           double r0, double omega,
                                           const char *table_dir,
                                           double *max_abs, double *max_rel) {
    try {
        if (!obs || !dfbs) return -100;
        const int nP = dfbs->nfunc[shP], n1 = obs->nfunc[sh1], n2 = obs->nfunc[sh2];
        const int n = nP * n1 * n2;
        std::vector<double> md(n, 0.0), li(n, 0.0);

        // --- MD path (existing production kernel) ---
        scf_engine *emd = scf_engine_create_terf_3center(
            r0, omega, std::max(obs->max_nprim, dfbs->max_nprim),
            std::max(obs->max_L, dfbs->max_L), 0.0, table_dir);
        if (!emd) return -101;   // MD engine ctor failed
        const int wmd = scf_compute_terf_eri3(emd, obs, dfbs, shP, sh1, sh2, md.data());
        scf_engine_destroy(emd);
        if (wmd < 0) return wmd;

        // --- libint2-native path ---
        scf_engine *eli = scf_engine_create_terf_libint2(
            r0, omega, 3, std::max(obs->max_nprim, dfbs->max_nprim),
            std::max(obs->max_L, dfbs->max_L), 0.0, table_dir, nullptr);
        if (!eli) return -102;   // libint2 terf engine ctor failed
        const int wli = scf_compute_eri3(eli, obs, dfbs, shP, sh1, sh2, li.data());
        scf_engine_destroy(eli);
        if (wli < 0) return wli;

        // Normalize by the block magnitude taken from BOTH sides, and skip
        // blocks that are entirely numerical noise. Without the floor, a block
        // whose largest element is ~1e-21 yields a meaningless ratio: that is
        // what made this gate report 2.287e1 while every physically
        // significant element agreed to 11 digits.
        double mabs = 0.0, scale = 0.0;
        for (int i = 0; i < n; ++i) {
            mabs = std::max(mabs, std::fabs(li[i] - md[i]));
            scale = std::max(scale, std::max(std::fabs(md[i]), std::fabs(li[i])));
        }
        if (scale < 1e-12) {   // nothing resolvable in this block
            if (max_abs) *max_abs = 0.0;
            if (max_rel) *max_rel = 0.0;
            return n;
        }
        if (ferric_getenv("FERRIC_TERF_DUMP")) {
            std::fprintf(stderr, "block (%d,%d,%d) n=%d  nP=%d n1=%d n2=%d\n",
                         shP, sh1, sh2, n, nP, n1, n2);
            for (int i = 0; i < n && i < 24; ++i) {
                const double r = (md[i] != 0.0) ? li[i] / md[i] : 0.0;
                std::fprintf(stderr, "  [%3d] md=% .10e  li=% .10e  li/md=% .6f\n",
                             i, md[i], li[i], r);
            }
        }
        if (max_abs) *max_abs = mabs;
        if (max_rel) *max_rel = mabs / scale;
        return n;
    } catch (...) {
        return SCF_EINTERNAL;
    }
}
#endif

/* How accurate is the K-point interpolation against the EXACT Poisson series?
 * The series (terf_G_series) is the reference the tables were generated from,
 * so this measures real error, not agreement with another approximation.
 * Sweeps (S,s) inside table coverage. Returns samples compared; writes the
 * worst relative error to *worst_rel. */
extern "C" int scf_terf_interp_accuracy(const char *table_dir, int mmax,
                                        double *worst_rel) {
    try {
        auto set = get_terfc_tables(table_dir_arg(table_dir));
        if (!set) return SCF_EINVAL;
        int n = 0; double worst = 0.0;
        double A[TERFC_DIMM], G[TERFC_DIMM];
        // Stay inside the finest tables' coverage (S<=4, s<=2) and off-node,
        // where interpolation error is largest.
        for (double S = 0.037; S < 4.0; S += 0.137) {
            for (double sv = 0.023; sv < 2.0; sv += 0.091) {
                if (!terf_aux(*set, S, sv, 1.0, mmax, A)) continue;
                terf_G_series(S, sv, mmax, G);
                for (int m = 0; m <= mmax; ++m) {
                    const double den = std::fabs(G[m]);
                    if (den < 1e-14) continue;      // no resolvable signal
                    const double rel = std::fabs(A[m] - G[m]) / den;
                    if (rel > worst) worst = rel;
                    ++n;
                }
            }
        }
        if (worst_rel) *worst_rel = worst;
        return n;
    } catch (...) { return SCF_EINTERNAL; }
}

extern "C" void scf_terf_series_counters(unsigned long long *tab,
                                         unsigned long long *ser) {
    if (tab) *tab = g_terf_tab;
    if (ser) *ser = g_terf_ser;
}
extern "C" void scf_terf_series_reset(void) { g_terf_tab = 0; g_terf_ser = 0; }

/* Accuracy + cost of the TAIL form against the exact Poisson series.
 *
 *   G_m(S,s) = F_m(S) - Delta_m(S,s),
 *   Delta_m  = sum_{i<=I} df(2i) Delta^m pmf_S(i) tail_s(i)
 *
 * The rearrangement is EXACT; what is truncated is only the super-exponentially
 * decaying tail_s, so the sum length is set by s and not by S. That is the whole
 * point: terf_G_series must carry S's Poisson support (N = S + 12 sqrt(S) + 60),
 * while the tail form needs I ~ s + 8 sqrt(s) + 16.
 *
 * WHAT THIS PROBE REPORTS, and why it splits G from Delta:
 *
 *  - worst_rel is measured on G over the curvature-constrained regime
 *    (s <= 0.5) plus the in-table/out-of-table S split, i.e. exactly where
 *    terf_G_tail is a legitimate drop-in for terf_G_series.
 *
 *  - worst_rel_delta is measured on Delta over the SAME sweep PLUS a large
 *    s = 20 point that exercises the adaptive I. Delta stays accurate there
 *    even though G does not: at large s, Delta converges onto F to all 16
 *    digits and G = F - Delta is pure cancellation. Since the quantity
 *    production consumes is the terfc auxiliary F - G == Delta, the accurate
 *    column is the one that matters. Reporting only G would understate the
 *    method exactly where it is strongest.
 *
 * The comparison is against terf_G_series (the object the tables were generated
 * from), NEVER against the interpolation tables -- the tables are the LESS
 * accurate object here (measured 1.1e-5 at m=8 on the S<=20 table, and 1.9e-4
 * on the terfc auxiliary where coulomb-terf cancels ~4 digits).
 */
extern "C" int scf_terf_tail_probe(int mmax, int reps,
                                   double *tail_ns, double *series_ns,
                                   double *worst_rel, int *worst_I,
                                   double *worst_rel_delta) {
    try {
        int n_compared = 0;
        if (mmax < 0 || mmax >= TERFC_DIMM) return SCF_EINVAL;
        double gser[TERFC_DIMM], gtail[TERFC_DIMM];
        double dser[TERFC_DIMM], dtail[TERFC_DIMM], F[TERFC_DIMM];

        // S spans BOTH the in-table region (S < 20) and the out-of-table region
        // (20 < S <= TERF_ASYMPTOTIC_S, where the series path is actually live).
        // Above TERF_ASYMPTOTIC_S both paths short-circuit to Boys and the
        // comparison is vacuous, so the sweep stops below it.
        const double Ss[] = {0.05, 0.5, 2.0, 7.0, 15.0, 19.5, 25.0, 35.0, 49.0};
        // s: the curvature-constrained values, plus 20.0 to exercise adaptive I.
        const double ss[] = {0.01, 0.1, 0.5, 20.0};
        const size_t nS = sizeof(Ss) / sizeof(Ss[0]);
        const size_t ns_ = sizeof(ss) / sizeof(ss[0]);

        double worstG = 0.0, worstD = 0.0;
        int wI = 0;
        for (size_t a = 0; a < nS; ++a) {
            for (size_t b = 0; b < ns_; ++b) {
                const double S = Ss[a], sv = ss[b];
                const int I = terf_tail_index(sv);
                if (I > wI) wI = I;

                terf_G_series(S, sv, mmax, gser);
                terf_G_tail(S, sv, mmax, gtail);
                boys_upto(mmax, S, F);
                terf_delta(S, sv, mmax, dtail);

                for (int m = 0; m <= mmax; ++m) {
                    // Delta from the SERIES side, for an apples-to-apples
                    // reference: F - G_series is the series' own terfc aux.
                    dser[m] = F[m] - gser[m];

                    // GUARD -- the REFERENCE is the fragile object here, not
                    // the candidate. F - G_series is itself a subtraction, and
                    // once Delta approaches F (large s) it loses every digit,
                    // so a ratio against it would measure the reference's
                    // cancellation, not terf_delta's error. Only compare where
                    // the reference retains signal: require Delta to be a
                    // resolvable fraction of F. (Independent long-double
                    // validation, which does NOT go through this subtraction,
                    // puts terf_delta at 2.1e-11 worst relative over the whole
                    // sweep INCLUDING s = 80 -- see terf_G_tail's note.)
                    const double denD = std::fabs(dser[m]);
                    const double scaleF = std::fabs(F[m]);
                    if (denD > 1e-300 && denD > 1e-3 * scaleF
                        && scaleF - denD > 1e-3 * scaleF)
                        worstD = std::max(worstD,
                                          std::fabs(dtail[m] - dser[m]) / denD);

                    // G is only claimed where it is conditioned: s <= 0.5.
                    // At s = 20 the subtraction F - Delta has no surviving
                    // digits and a ratio there would measure cancellation,
                    // not the method. See terf_G_tail's ACCURACY DOMAIN note.
                    if (sv > 0.5) continue;
                    const double denG = std::fabs(gser[m]);
                    if (denG < 1e-300) continue;
                    ++n_compared;
                    worstG = std::max(worstG,
                                      std::fabs(gtail[m] - gser[m]) / denG);
                }
            }
        }
        if (worst_rel)       *worst_rel = worstG;
        if (worst_rel_delta) *worst_rel_delta = worstD;
        if (worst_I)         *worst_I = wI;

        // --- timing: identical call pattern for both paths ------------------
        const double n = (double)reps * (double)nS * (double)ns_;
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            for (size_t a = 0; a < nS; ++a)
                for (size_t b = 0; b < ns_; ++b)
                    terf_G_series(Ss[a], ss[b], mmax, gser);
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            for (size_t a = 0; a < nS; ++a)
                for (size_t b = 0; b < ns_; ++b)
                    terf_G_tail(Ss[a], ss[b], mmax, gtail);
        auto t2 = std::chrono::steady_clock::now();
        if (series_ns) *series_ns = std::chrono::duration<double,std::nano>(t1-t0).count()/n;
        if (tail_ns)   *tail_ns   = std::chrono::duration<double,std::nano>(t2-t1).count()/n;
        // Return the NUMBER OF COMPARISONS, not a bare success flag: the Rust
        // gate's anti-inertness assertion needs to know the sweep actually ran.
        // A flag would let a probe that compared nothing report worst_rel == 0
        // and pass vacuously.
        return n_compared;
    } catch (...) { return SCF_EINTERNAL; }
}

/* Micro-benchmark + accuracy of the large-S asymptotic vs the exact series.
 *
 *   Phi_terf(S) -> 2*sqrt(scr)*F_0(scr*S),  scr = w^2/(rho+w^2)
 *
 * terf_G_series does 5 heap allocations and ~5 loops of length
 * N = S + 12*sqrt(S) + 60 per call; the asymptotic is ONE Boys call. This
 * measures both the speed ratio and the accuracy, so the tradeoff is data.
 * NOTE: terf_aux's (S,s) are already the REDUCED variables, and
 *   s = phi2*r0^2, S = phi2*PQ2 -- so scr*S == s*(PQ2/r0^2) is NOT available
 * here; the asymptotic must be expressed in (S,s) alone. Derivation:
 *   scr = w^2/(rho+w^2) = phi2/rho, and the table's G is already the
 *   phi-reduced auxiliary, so in reduced variables the erf anchor is just
 *   F_0(S) itself. Hence the asymptotic G_m -> F_m(S) as s -> small.
 * The probe below tests exactly that against the shipped series.
 */
extern "C" int scf_terf_asym_probe(int mmax, int reps,
                                   double *ser_ns, double *asym_ns,
                                   double *worst_rel) {
    try {
        double gser[TERFC_DIMM], gasy[TERFC_DIMM];
        // representative out-of-table points: S>20, s small (curvature-linked)
        const double Ss[] = {25, 50, 100, 200, 400};
        const double ss[] = {0.05, 0.2, 0.5};
        double worst = 0.0;
        // accuracy first -- per (S,s), so the crossover is chosen from data
        if (ferric_getenv("FERRIC_ASYM_DUMP")) {
            std::fprintf(stderr, "      S      s       worst rel err (m=0..%d)\n", mmax);
            for (double S : {20.,30.,50.,75.,100.,150.,200.,300.,400.,600.}) {
                for (double sv : {0.05,0.2,0.5,1.0}) {
                    terf_G_series(S, sv, mmax, gser);
                    boys_upto(mmax, S, gasy);
                    double w2 = 0.0;
                    for (int m = 0; m <= mmax; ++m) {
                        const double den = std::fabs(gser[m]);
                        if (den < 1e-300) continue;
                        w2 = std::max(w2, std::fabs(gasy[m]-gser[m])/den);
                    }
                    std::fprintf(stderr, "  %7.1f %5.2f   %.3e%s\n", S, sv, w2,
                                 w2 < 1e-13 ? "   <-- safe" : "");
                }
            }
        }
        for (double S : Ss) {
            for (double sv : ss) {
                terf_G_series(S, sv, mmax, gser);
                boys_upto(mmax, S, gasy);          // candidate asymptotic
                for (int m = 0; m <= mmax; ++m) {
                    const double den = std::fabs(gser[m]);
                    if (den < 1e-300) continue;
                    worst = std::max(worst, std::fabs(gasy[m]-gser[m])/den);
                }
            }
        }
        if (worst_rel) *worst_rel = worst;
        // timing
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            for (double S : Ss) for (double sv : ss) terf_G_series(S, sv, mmax, gser);
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            // The s loop is deliberately kept on the asymptotic side even
            // though boys_upto takes no s: the two paths must be timed over
            // the SAME number of calls or the ns/call comparison is not
            // like-for-like. `(void)sv` says "intentionally unused" rather
            // than leaving a -Wunused-variable warning in every build.
            for (double S : Ss) for (double sv : ss) { (void)sv; boys_upto(mmax, S, gasy); }
        auto t2 = std::chrono::steady_clock::now();
        // Derived from the arrays, not hardcoded. This was `reps * 15.0`,
        // which is right only while Ss and ss happen to be 5 x 3 -- editing
        // either array would have silently scaled every reported ns/call.
        const double n = (double)reps
                       * (double)(sizeof(Ss) / sizeof(Ss[0]))
                       * (double)(sizeof(ss) / sizeof(ss[0]));
        if (ser_ns)  *ser_ns  = std::chrono::duration<double,std::nano>(t1-t0).count()/n;
        if (asym_ns) *asym_ns = std::chrono::duration<double,std::nano>(t2-t1).count()/n;
        return 1;
    } catch (...) { return SCF_EINTERNAL; }
}


