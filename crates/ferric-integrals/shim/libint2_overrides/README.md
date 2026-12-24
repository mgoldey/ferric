# libint2 header overrides

Each `<version>/libint2/boys.h` here is a patched copy of that libint2 version's stock `include/libint2/boys.h`, and
`<version>/libint2-<version>-gmeval-no-copy.patch` is the exact diff from stock to that copy. `patch -p1` applied
inside an install prefix of that version reproduces the file byte for byte.

| Directory | Upstream | Stock `boys.h` sha256 | FNV-1a 64 (`build_support/boys_policy.rs`) |
|-----------|----------|-----------------------|----------------------|
| `2.7.2/` | `libint-2.7.2-mpqc4.tgz` | `880592b9026352c871c96877a43788edd22edb0b1057ab5a73657c40b3a61505` | `0x1d51ac52f2076ad8` |
| `2.13.1/` | conda-forge `libint-2.13.1-h83f5b4b_0.conda` (`scripts/install-libint.sh`) | `890ab0261a2be2517d3d4cedfd7d07e2a1c6be7b6f057dc7ea2ea418e17067c1` | `0x0f6f0c23194e18ad` |

Override sha256 (what `patch -p1` of the committed `.patch` onto the stock file reproduces): 2.7.2
`3a419864297b2d39b7f4a0b5edd54d2497b43b98ae40e0bac5c39c55506f93c9`, 2.13.1
`14c8bdfd4d8fb41e0c4e5091de1c45e84fe5f5840c6cdcfb1c40419a368f343e`.

Windows (MSVC) portability: both overrides map `posix_memalign` to `_aligned_malloc` under `_MSC_VER`, free the two
Chebyshev tables with the matching `posix_memfree` (`_aligned_free` there, `free` elsewhere) and spell `TennoGmEval`'s
alignment `std::max(sizeof(Real), (size_t)32)`. The 2.13.1 copy has this from upstream; the 2.7.2 copy carries the same
block (upstream fixed it after 2.7.2), so on Linux and macOS the 2.7.2 override compiles to the same calls as before.
2.7.2's `libint2/basis.h` (not overridden) also includes `<unistd.h>` unconditionally; under MSVC, `build.rs` supplies
a stub for it (`build_support/cxx_target.rs`, `MSVC_UNISTD_STUB`), so the stock export tarball needs no change.

The #433 fix is the same in both. The sections below describe it with the 2.7.2 names. The `TennoGmEval` table-edge
changes (issue #436, section "Third change") exist ONLY in the 2.7.2 override; 2.13.1 already has them in stock form.
The `eval_urr` overflow fix exists in both (#436 for 2.7.2, #439 for 2.13.1, section "Fourth change"). The small-`T`
Yukawa fix (#443, section "Fifth change") also exists in both. In 2.13.1, one evaluator,
`erfx_coulomb_gm_eval`, replaces `erfc_coulomb_gm_eval`. It serves `erfc_coulomb` (with lambda=0, sigma=1),
`erfx_coulomb`, and the 1-body `erfc_nuclear`/`erfx_nuclear`. `erf_coulomb_gm_eval` serves `erf_coulomb` and
`erf_nuclear`. The patch applies to both evaluators.

## What it fixes

For `Operator::erf_coulomb` and `Operator::erfc_coulomb`, `Engine::compute2` calls
`GenericGmEval<...>::eval` once per surviving primitive quartet. Stock `eval` does
`(GmEvalFunction(*this))(...)`, which copy-constructs the evaluator on every call:

- `erf_coulomb_gm_eval` and `erfc_coulomb_gm_eval` each hold a `shared_ptr` to the process-wide
  `FmEval_Chebyshev7::instance()` singleton. Each copy does an atomic increment and an atomic decrement on that
  singleton's control block, which is one cache line shared by every engine in every thread.
- `erfc_coulomb_gm_eval` also inherits a `std::vector` scratch (`CoreEvalScratch`), so each copy also does
  `operator new`, `memmove` and `operator delete`.

Measured on ferric (`examples/pbc_parallel_contention.rs`, 20000 calls, best of 3, i7-6800K): six threads in one
process inflate per-call time 3.28x (erfc 3-centre) and 4.07x (erfc Gaussian-nucleus hcore). Six separate
single-thread processes inflate it only 1.00-1.08x. The FP-only control inflates 1.13x. So the cost comes from state
shared inside the process.

## The change (boys.h only)

1. `detail::gm_eval_call_by_const_ref<F>` is a new trait, true only for `erf_coulomb_gm_eval` and
   `erfc_coulomb_gm_eval`.
2. `GenericGmEval::eval` dispatches on that trait. For those two evaluators it calls
   `static_cast<const GmEvalFunction&>(*this)(...)`, so there is no copy, no refcount change and no allocation.
   Every other evaluator (`delta`, `r12_xx_K<1>`) keeps the stock copy path unchanged.
3. `erfc_coulomb_gm_eval` no longer inherits `CoreEvalScratch`. Its `operator()` is `const` and uses a
   `Real[64]` stack buffer. `FmEval_Chebyshev7` rejects `mmax > 40`, so that buffer always suffices; a local
   `std::vector` fallback exists only for `LIBINT_USER_DEFINED_REAL` builds. The arithmetic is the stock sequence:
   the same `fm_eval_->eval` calls with the same arguments, the same copy into `Gm`, and the same loop. Only the
   buffer's address changes. `FmEval_Chebyshev7::eval` stores with unaligned stores (`convert`) or scalar stores,
   so alignment does not matter.
4. `erf_coulomb_gm_eval` was already `const` and needed no change.

Thread safety: the const call path only reads `fm_eval_`, whose pointee is immutable, and writes to the stack. It is
therefore race-free even if one `GenericGmEval` were shared by several engines. That sharing happens when you copy an
`Engine`, because its `core_eval_pack_` holds a `shared_ptr`.

Plain `Operator::coulomb` never goes through `GenericGmEval`: `FmEval_Chebyshev7::eval` is called through a const
pointer. It is untouched.

## Second change: `FmEval_Chebyshev7::eval` table edge (issue #433)

`eval` took the asymptotic branch only for `x > T_crit` (`T_crit = cheb_table_tmax = 117`) and interpolated
otherwise with `iv = int(x * 7)` into a table of `819 = 117 * 7` intervals (rows 0..=818). At `x == 117.0` exactly,
`iv == 819` reads the coefficients one row past the end of the `posix_memalign`'d table, i.e. uninitialised heap.
The override uses `x >= T_crit`. Every `x != 117.0` takes the same branch as before (bit-identical results); at
`x == 117.0` the asymptotic value replaces garbage. That value is what any `x > T_crit` already gets: its omitted
`e^-x/(2x)` term is about 1e-16 relative at m = 0 and 9e-17 at m = 40, below the roughly 4e-15 rounding of the
upward recursion.

### Exposure (who can hit it)

ANY integral family at ANY precision, conditional only on a Boys argument that is exactly `117.0` in floating point.
That is `rho * |PQ|^2` for the Coulomb kernel, and for erf/erfc both `T` and `T * omega^2/(omega^2 + rho)` are
evaluated. Generic geometries essentially never produce it; integer or round coordinates and exponents do, and so do
lattice shifts. A plain-libint counter-example with no ferric code involved: Coulomb 3-centre `(P|AA)`, `P` an s shell of
exponent 2 at the origin, `A` an s shell of exponent 1 at (9, 6, 0) Bohr. Then `rho` is exactly 1 and `|PQ|^2` exactly
117, so at precision 1e-14 and 1e-10 stock libint returns 4.6e-310 (default allocator) or -1.4e304 (`MALLOC_PERTURB_=1`)
where the patched header returns 0.218157161196848, the closed form. In the default allocator the excess memory is
usually zero, so the stock result is a silently wrong, plausible-looking number rather than an obvious failure.

The precision dependence seen on the original reproducer (garbage at 1e-20 and below, clean at 1e-14) is NOT a
property of the defect. It only says whether the one primitive quartet that hits 117.0 survives primitive screening:
that quartet's contribution was about 1e-17, so a coarse precision screened it away. Do not read "clean at 1e-14" as
"safe at 1e-14".

This is a libint2 defect (upstream `boys.h`, every version that ships `boys_cheb7_v2.h`: both 2.7.2 and 2.13.1 are
confirmed). A prefix whose `boys.h` is not one of the stock files above gets no override and MAY still read
uninitialised memory; build.rs warns that the fix is NOT applied, or fails under `FERRIC_REQUIRE_PATCHED_BOYS=1`.

### Evidence and its limits

- Tests: `crates/ferric-integrals/tests/boys_chebyshev_table_edge.rs` (direct evaluator pin via `scf_boys_fm`,
  exact-integer-geometry reproducer, point-site reproducer, allocator-fill sweep). `tests/boys_chebyshev_manifest.rs`
  is a PRINT-ONLY helper for before/after bit comparisons by hand, not a guard.
- Hit-count survey of existing tests (2026-10-16; an instrumented STOCK 2.13.1 build counting evaluations at exactly
  117.0, default allocator, 400 s timeout per binary): 256 test binaries of ferric-integrals, ferric-pbc, ferric-mp2,
  ferric-rpa; 218 passed, 26 failed with 0 hits (environmental: 25 re-run serially all pass, 0 hits), 12 timed out
  (rc=124): hirshfeld_symmetry, pbc_grad_rsgdf, pbc_kgrad, pbc_kpair_symmetry, pbc_krsh_rsgdf, pbc_kstress,
  pbc_kuxcstress, pbc_kxcgrad_hybrid, pbc_kxcstress, pbc_kxcstress_mgga, pbc_parallel_bitwise, pbc_sr_rotation. Of
  those 12, 3 were measured afterwards (per test: 39 tests, 0 hits); the issue does not name which. The one known real
  hit is the #421 ECP k-point test (80 evaluations at 117.0 per run; failing under `MALLOC_PERTURB_` 1 and 170 before
  the fix, passing after).
- Hit-count re-measurement of the 12 timed-out binaries (2026-10-19), per test. Build: scratch commit 48bb53d6 (local
  branch `scratch/boys-hits-433`, NOT merged) = origin/main 7249c86e plus a counter in the vendored 2.13.1 `boys.h`,
  compiled in only with `CXXFLAGS=-DFERRIC_BOYS_EDGE_COUNT`: an atomic count of `FmEval_Chebyshev7::eval` calls with
  `x == 117.0` exactly (taken before the `>=` branch), appended with the process argv to `$FERRIC_BOYS_HITS_FILE` at
  exit, so re-executed child processes are counted too. Release, default allocator, `cargo nextest run --test-threads
  1`, 1800 s cap per test, non-ignored tests. Positive controls on the same build: ferric-integrals
  `boys_chebyshev_table_edge` (evaluator pin 1 hit, integer-geometry reproducer 3, allocator sweep 45 per child) and
  the re-executed children of `pbc_kpoint_ecp_rotation`'s far-field reproducer (2 hits each). Result: every test
  passed and recorded 0 hits, 173 tests in all (tests, longest test in s): hirshfeld_symmetry (4, 195),
  pbc_grad_rsgdf (10, 72), pbc_kgrad (12, 171), pbc_kpair_symmetry (10, 118), pbc_krsh_rsgdf (13, 75), pbc_kstress
  (33, 100), pbc_kuxcstress (7, 74), pbc_kxcgrad_hybrid (16, 83), pbc_kxcstress (18, 37), pbc_kxcstress_mgga (10, 96),
  pbc_parallel_bitwise (25, 144), pbc_sr_rotation (15, 107). This covers non-ignored tests only; the `#[ignore]`d
  tests of these binaries were not counted.
- Perturbed-allocator survey (#433 "impact survey"; 2026-10-17 to 2026-10-19; VERDICT PROVISIONAL). It measures exit
  status under `MALLOC_PERTURB_` against each test's existing bars. It does NOT count evaluations at 117.0, so it does
  not show that any run evaluated a Boys argument at exactly 117.0 (the hit counts are the item above).
  - Scope: 71 of the 78 ferric-pbc test binaries (harnesses A-E, G, H), ferric-rpa `hirshfeld_symmetry`, and the
    molecular files of harnesses F, G and I. The 12 timed-out binaries are all covered at `MALLOC_PERTURB_=170` in
    some mode below. Of the other 7 ferric-pbc binaries, `pbc_kpoint_ecp_rotation` is covered by CI (next sentence),
    and six contain only `#[ignore]`d tests and were not perturbed: `pbc_forces_heavy_atoms` and the five
    `validation_*` files added after the survey began (krsh_force, kstress_followups, oshell_rsh, pbc_kuks_mgga,
    roks_rsh). `pbc_kpoint_ecp_rotation` (ferric-pbc) and the
    ferric-integrals `boys_chebyshev_table_edge` and `tenno_table_edge` are covered by the CI `malloc-perturb` job (1,
    170, 2). Observed on CI: each `nextest run --archive-file` invocation costs ~3.5-4 min of archive extraction
    regardless of the tests run; a per-binary loop (6 binaries x 3 values = 18 invocations) was cancelled at the 60
    min job limit, and the 3-binary version (9 invocations) took ~38 min. The job now makes 3 invocations (one per
    value, union filterset, per-binary PASS check); measured job wall time 35m46s (run 39199767707) and 31m07s (run
    39233925174).
  - Harness A, `MALLOC_PERTURB_=170`, whole binaries with `--include-ignored` (libtest-style, `--test-threads=1`),
    1800 s cap, release build, OPENBLAS_NUM_THREADS=1, 22 ferric-pbc binaries: the 15 under Harness D plus
    `pbc_kxcstress`, `pbc_grad_ecp_nucleus_scan`, `pbc_kuxcstress`, `pbc_kuxcstress_ro`, `pbc_kxcgrad`,
    `pbc_kxcstress_hybrid` and `pbc_kstress`. Result: 20 of 22 exit 0, 2 exit 124 (`pbc_kxcstress_hybrid`,
    `pbc_kstress`; inconclusive as whole binaries). The raw per-binary logs of this run are not retained, so its wall
    seconds are UNRECORDED / approximate and are not repeated here (the longest were roughly 25-28 min, unverified).
  - Harness B, `MALLOC_PERTURB_=170`, nextest, release build, non-ignored tests only, one test process at a time,
    1200 s cap per test: `pbc_kstress` (33 tests) and `pbc_kxcstress_hybrid` (11 tests), all 44 exit 0 (1-102 s and
    7-52 s per test; 670 s and 232 s totals). Their `#[ignore]`d tests were not run in this mode.
  - Harness C, `MALLOC_PERTURB_=170`, nextest, release build, non-ignored tests only (these binaries have no
    `#[ignore]`), `--test-threads 1`, 1200 s cap per binary: pbc_kpair_symmetry (10 tests, 214 s), pbc_krsh_rsgdf
    (13, 175 s), pbc_parallel_bitwise (25, 739 s), pbc_sr_rotation (15, 505 s), ferric-rpa hirshfeld_symmetry (4,
    161 s); all pass, rc=0.
  - Harness D, `MALLOC_PERTURB_=1`, nextest, release build, non-ignored tests only, `--test-threads 1`, 1200 s cap per
    binary: 15 of the 22 exit 0 (nextest summary, all tests passed): pbc_krsgdf (13 s), pbc_krsgdf_split (53),
    pbc_grad_ecp (29), pbc_grad_open (146), pbc_grad (20), pbc_grad_rsgdf_split (89), pbc_grad_ro (217),
    pbc_kxcgrad_mgga (96), pbc_stress (52), pbc_grad_rsgdf (214), pbc_kxcgrad_hybrid (373), pbc_kuxcgrad_ro (54),
    pbc_kgrad (524), pbc_kxcstress_mgga (1000), pbc_kuxcgrad (684). Harness D's `pbc_kxcstress_mgga` at 1000 s versus
    the 574 s of the earlier Harness A run is a different harness and box load, not a comparison.
  - Harness E, `MALLOC_PERTURB_=1`, `cargo test --release` (libtest, `RUST_TEST_THREADS=3`, `OPENBLAS_NUM_THREADS=1`),
    build of origin/main d3be28fc, the remaining 7 of the 22 binaries, non-ignored tests only unless stated; every
    binary exit 0 (libtest "test result: ok", 0 failed). Seconds are libtest's "finished in": pbc_kxcstress_hybrid (11
    passed, 123 s), pbc_kuxcstress_ro (7, 71), pbc_kuxcstress (7, 160), pbc_kxcgrad (13, 115), pbc_kxcstress (18,
    212), pbc_kstress (33, 322), pbc_grad_ecp_nucleus_scan (both `#[ignore]`d diagnostics run with `--ignored
    --test-threads=1`: 2 passed, 418 s). With harness D, all 22 binaries now have a passing run at both `=1` and
    `=170`; for `pbc_kstress` and `pbc_kxcstress_hybrid` the `=170` evidence is harness B (non-ignored tests only, one
    test process at a time), not a whole-binary exit 0 (harness A timed out on both). `#[ignore]`d tests: run at
    `=170` only (harness A, so not for those two binaries), except `pbc_grad_ecp_nucleus_scan`, whose ignored tests
    also ran at `=1` here.
  - Harness F, molecular attenuated (erfc) paths, same build and settings as E, `MALLOC_PERTURB_` 1 and 170, all exit
    0 with identical pass counts at both values: ferric-mp2 `--lib attenuated` (7 passed; the 2 `#[ignore]`d decane
    timing benchmarks not run), ferric-mp2 `validation_attenuated_mp2 --include-ignored` (3 passed, PySCF anchors +
    trivial-limit anchor), ferric-rpa `--lib rs_mp2_rpa` (9 passed), ferric-rpa `validation_rs_mp2_rpa
    --include-ignored` (3 passed), ferric-rpa `validation_attenuated_rpa --include-ignored` (4 passed); each
    under 9 s.
  - Harness G, same build and settings as E. At `MALLOC_PERTURB_` 1 and 170, all exit 0 with identical pass counts
    (non-ignored tests): ferric-mp2 `lmp2_direct_terfc_omega` (3 passed, 1 ignored), `lmp2_direct_terfc_schwarz` (1
    passed, 2 ignored; 24-25 s), ferric-rpa `mwe_rs_mp2_rpa_second_intermediate` (4 passed), ferric-pbc `pbc_kkeep` (4
    passed, 20-22 s), `pbc_kkeep_ks` (3 passed, 39-43 s). ferric-mp2 `gpu_rimp2_mixed_attenuated` is gated on the
    `gpu` and `test-seams` features and compiled to 0 tests in this build, so it is NOT exercised. At `=1`, the
    harness C binaries, all exit 0: pbc_kpair_symmetry (10 passed, 145 s), pbc_krsh_rsgdf (13, 175),
    pbc_parallel_bitwise (25, 366), pbc_sr_rotation (15, 364), ferric-rpa hirshfeld_symmetry (4, 184).
  - Harness H, the remaining ferric-pbc binaries (39 of the 40 binaries the earlier harnesses left unperturbed, i.e.
    all but `pbc_forces_heavy_atoms`, which has no non-ignored tests, plus pbc_krsh_force, pbc_kuks_mgga,
    pbc_oshell_rsh and pbc_roks_rsh, added after the survey began), non-ignored tests, release build of commit
    96e105ce (base dd5189b5, i.e. before #488), test binaries run directly (cwd crates/ferric-pbc,
    RUST_TEST_THREADS=3, OPENBLAS_NUM_THREADS=1), one binary at a time, 960 s cap per run, MALLOC_PERTURB_ 1 and 170.
    Entries are name (tests passed, wall seconds at =1/=170); every listed run exits 0 with the same pass count at
    both values: pbc_pair_symmetry (4, 48/49), pbc_kcorr (8, 6/6), pbc_rohf (13, 75/74), pbc_krsh (6, 43/44),
    pbc_hcore (9, 4/4), pbc_krsh_force (6, 82/80), pbc_grsh (9, 71/73), pbc_kuxcstress_ro_rsgdf (6, 78/81), pbc_rks
    (10, 34/34), pbc_oshell_rsh (7, 47/47), pbc_stage0 (6, 0/0), pbc_dense_aft_scf (5, 2/2), pbc_sr_rotation_k (11,
    66/66), pbc_kroks (7, 71/71), pbc_sr_rotation_kderiv (12, 149/147), pbc_lindep (5, 2/2), pbc_shifted_overlap (1,
    0/0), pbc_roks_rsh (6, 59/60), pbc_kuks (6, 91/87), pbc_timings (2, 2/2), pbc_memory_gates (7, 5/5), pbc_uks (7,
    51/53), pbc_drpa (8, 7/6), pbc_sr_deriv_frame (1, 0/0), pbc_mp2 (7, 6/6), pbc_krsh_more (2, 25/25), pbc_ecp (5,
    3/3), pbc_sr_screening (2, 9/7), pbc_kuks_mgga (7, 67/61), pbc_uhf (9, 5/5), pbc_kpoint_ecp (9, 91/86), pbc_krks
    (10, 149/156), pbc_kuhf (8, 12/12), pbc_rsgdf (9, 6/6), pbc_lmp2 (9, 3/2), pbc_auto_omega (7, 7/7), pbc_krhf (14,
    18/18), pbc_kks_open_ecp (9, 76/78), pbc_krks_shifted (6, 84/83), pbc_molecular_limit (1, 10/4),
    pbc_lr_force_bitwise (3, 40/30), pbc_rsgdf_split (7, 8/8), pbc_ucorr (9, 10/7). Totals: 43 binaries, 295
    non-ignored tests passed at each value, 0 failed, 0 timed out.
  - Harness I, `cargo test --release` as harness E, build of commit 98c57f3e (origin/main 7249c86e plus docs),
    `MALLOC_PERTURB_` 1 and 170, non-ignored tests, all exit 0 with the same pass count at both values (libtest
    "finished in", =1/=170): ferric-mp2 `att_vv10` (MP2-V, 30 passed, 11/12 s); ferric-rpa
    `attenuated_alpha_c6_probe` (3 passed, 7 ignored, 0.5/0.4 s); ferric-pbc `pbc_krsh_rsgdf` re-run on this build
    because #485 (51b70013) changed it after harness C/G (13 passed, 258/233 s). ferric-mp2 `att_vv10_scan` (1 test)
    also exits 0 at both values but returns early ("SKIP: FERRIC_TERF_TABLE_DIR not set"), so it exercised nothing.
    All elapsed times in harnesses A-I are local wall-clock on one developer box, not CI-runner measurements.
  - Interpretation (provisional): no allocator-dependent failure was seen in any run. Exit 0 against each test's
    existing bars is not proof of no uninitialised reads: the tests may not reach the table edge, and a
    perturbation-insensitive wrong answer inside a loose bar would pass.
  - Not perturbed (not exhaustive): every `#[ignore]`d test outside harness A and pbc_grad_ecp_nucleus_scan (harness
    E), including the six all-ignored ferric-pbc binaries named under Scope; `gpu_rimp2_mixed_attenuated` (needs the
    `gpu` feature); the fully `#[ignore]`d molecular files `validation_scs_mp2_2terfc` and `erfc_vs_terfc_timing`, the
    7 `#[ignore]`d tests of `attenuated_alpha_c6_probe`, `att_vv10_scan` without terfc tables (it skips), and the
    ferric-mp2 `terfc_*` scratch probes.
  - Status of #433 item 2: met for every non-ignored test of every ferric-pbc test binary (exit 0 at `MALLOC_PERTURB_`
    1 and 170; `pbc_kpoint_ecp_rotation` at 1, 170 and 2 in CI), for ferric-rpa `hirshfeld_symmetry`, and for the
    molecular attenuated suites of harnesses F, G and I. `#[ignore]`d tests are covered only as stated above.
- Not checked (unmet, #433): aarch64 and FMA-contracting builds (whether a given geometry lands on exactly 117.0
  depends on rounding, which is why the integer-geometry test exists).
- Not done (maintainer-owned): notifying upstream libint.

### Sibling defect: see the third change below (issue #436)

## Third change (2.7.2 only): `TennoGmEval` table edges and overflow (issue #436)

`TennoGmEval` is the evaluator behind `Operator::yukawa` and `Operator::slater_geminal` (libint2 `stg_x_coulomb`,
`stg`). `eval_yukawa` / `eval_slater` take the Chebyshev table for `T <= Tmax = 1024` and, for Yukawa, `U >= Umin`, with
`U = zeta^2 / (4 rho)`, `Umin = 1e-7`, `Umax = 1e3`. Four defects, found by the independent review of #433 and
reproduced here with a standalone probe under AddressSanitizer (`probe.cc`-style, `TennoGmEval::instance(m)->eval_yukawa`):

1. **T index.** `Tint = floor(log2(T))` with the table's octaves 0..=9 (the last is [512, 1024]). `T == 1024` exactly,
   and the doubles just below it whose `log2` rounds to 10 (1023.9999999999999 does), give `Tint == 10`:
   `one_over_2K[10]` and the coefficient block `c_[interval ...]` are read past their ends. ASan:
   stack-buffer-overflow in `interpolate_Gm`; a non-NDEBUG build aborts on the `assert(Tint < 10)`.
2. **U index.** Likewise `Uint = floor(log10(U / Umin))`: `U == 1000` and the two doubles below it
   (999.9999999999998, 999.9999999999999) give `Uint == 10`.
3. **NaN in `Gm[0]`.** The explicit `G_0` / `G_{-1}` form `exp(x*x - T) * erfc(x)` with `x = sqrt(U) +- sqrt(T)`:
   for `x` above ~26.5 `erfc(x)` is subnormal and then 0 while `exp(x*x - T)` overflows once `U + 2 sqrt(U T)`
   exceeds ~709.8, so the product is `inf * 0 = NaN`. This is not an edge: stock 2.7.2 returned NaN or inf
   for `Gm[0]` over the whole upper part of the nominal domain (measured, 184 of 12640 grid points; e.g. every T at
   U = 1000, and T = 562 at U = 158). The `T > Tmax` upward recursion (`eval_urr`) and the `T == 0` branch share the pattern.
4. **No `U` range check.** `U > Umax` was only an `assert` inside `interpolate_Gm` (and no check at all on the
   `T > Tmax` path); `eval_slater` also sent `T <= Tmax` with `U < Umin` to `interpolate_Gm`, where `Uint` is
   negative (index before the arrays).

### What the override does

* `Tint` and `Uint` are clamped with `std::min(..., 9)`. Only an index of 10 changes, to the last octave/decade at its
  upper end (`t = +0.5` / `u = +0.5`); every other argument keeps its index and its result bit for bit. libint 2.13.1
  fixes (1) and (2) by scaling the logarithm by `(1 - eps)`, which would also move `T = 2^k` and its ulp neighbours to
  the lower octave; the clamp is the smaller change.
* `exp_x2_erfc(x, x*x - T, -T)` returns the stock `exp(x*x - T) * erfc(x)` while `erfc(x)` is a normal number
  (bit-identical), and otherwise `exp(-T) * erfcx(x)` with the asymptotic series
  `erfcx(x) = (1 / (x sqrt(pi))) sum_n (-1)^n (2n-1)!! / (2 x^2)^n` truncated after n = 8 (first omitted term
  ~4e-21 at the switch point x = 26.5). The `T == 0` branch does the same with `G_{-1} = S / (2U)`, `G_0 = 1 - S`.
  Where the stock expression was a subnormal-precision value (erfc between 5e-324 and 2.2e-308) it is replaced by the
  accurate one, so those few points DO change: of the 12640 swept grid points, 211 differ from stock, all of them
  points where stock returned NaN/inf or such a degraded value (accuracy of the new values: see Evidence).
* `eval_yukawa` / `eval_slater` throw `std::invalid_argument` for `U > Umax` (or NaN) with `T <= Tmax` (above both
  limits the true value is exactly 0 and the upward recursion returns it), and `eval_slater` for
  `U < Umin` with `T <= Tmax`; stock either aborted (assert) or read out of range or returned NaN there. A throw inside
  an `Engine` compute is caught by the shim (`SCF_EINTERNAL`) and becomes a Rust panic carrying the status, the same
  path as every other libint exception. libint 2.13.1 instead falls back to a Gaussian fit of the kernel for these;
  2.7.2 has no such fit, so the override refuses rather than returning NaN. Revert these three `throw`s (and keep the
  rest) if a caller needs the NaN.

Not changed: `eval_yukawa` with `U < Umin` or `T > Tmax` still uses the upward recursion, which is unstable at small `T`
(garbage, or an assert abort at exactly `T == 0` in a non-NDEBUG build), as documented on `Operator::yukawa`.

### Evidence and its limits

* Tests: `crates/ferric-integrals/tests/tenno_table_edge.rs` (direct evaluator through `tenno_gm` against the defining
  integral by Gauss-Legendre, exact-integer engine reproducers for `T == 1024.0` and `U == 1000.0`, allocator-fill
  sweep under `MALLOC_PERTURB_` 1, 170, 2). On a build whose boys.h is not the patched 2.7.2 one they skip with a
  message (2.7.2 stock aborts); on 2.13.1 they run as version-independent regressions.
* To build and run the tests against 2.7.2 (the PyPI-wheel libint, `~/.local`) here: `LIBINT2_PREFIX=$HOME/.local
  CARGO_TARGET_DIR=<scratch> cargo test -p ferric-integrals --test tenno_table_edge`; build.rs then selects this
  directory by the stock hash and prints "libint2 2.7.2 boys.h override applied".
* Bit-identity (C++ sweeps against stock 2.7.2 headers, `-O2`, asserts on): `eval_yukawa`/`eval_slater` over
  T in {1e-6 ... 2000, every 2^k and its two ulp neighbours, 0, 1e5} x U in {1e-7 ... ~900, every 10^k and neighbours} x
  m <= 6, 12640 points: 12429 bit-identical to stock; 211 differ, comprising the 184 points where stock had a
  non-finite slot (now 0 non-finite) and the rest where stock's erfc was subnormal. Whole `Engine` 2-, 3- and 4-centre Yukawa and Slater blocks,
  s/p/d shells x 7 centres (same-centre, 9-6-0 integer, 5.5 along x ...) x zeta in {0.3, 1, 3, 10}, 28592 blocks:
  FNV-1a hash `25864f7f62d9114b` for stock, for the pre-#436 override and for this one, 0 non-finite values.
  Rust-side, `tenno_table_edge::sweep_child_prints_hashes` prints `SWEEP_HASH edge=bbf3ce42b1378db6
  engine=de36c9077af007c0 n=296` on 2.7.2+override (superseded after #443; current value in the Sixth change section) and, on stock 2.13.1 (before #439), `edge=2acf9250b8e24a57
  engine=0ed77033630946fd`; with the 2.13.1 override of #439 the `edge` hash is `b445e0973c928c4d` (its T = ulp(1024) points at U = 100..1000 were NaN on stock 2.13.1 and are now 0) and `engine` is unchanged (see the Fourth change).
* Accuracy of what changed. Points where stock was non-finite (184 of the 12640 grid points) are now finite and
  accurate: of the 210 changed grid points checked against a 500-digit mpmath evaluation, the largest absolute error
  is 4e-19 on the swept grid. That is NOT true of every changed point in general. `G_0 = pfac (erfc_k - erfc_l) /
  sqrt(T)` cancels at small `T`, and where stock was FINITE but `erfc_l` alone crossed to the series (`U` about
  700 to 720), the new value carries that cancellation: an independent dense scan (T in 1e-8..5, U in 690..720, 488
  points) found the largest absolute error on a changed point 3.9e-13 for `G_0` at T = 1e-6, U = 704.5 (stock there
  2.3e-13), and 12 points where the new value is worse than stock although stock was finite, by up to 9.7x (e.g.
  T = 1e-3, U = 703.5: new 1.87e-14, stock 7.1e-15). The same `exp(x*x)` rounding amplification (about `x^2 eps`)
  limits the unchanged stock-form branch: worst relative error of `Gm[0]` 4e-10 (T = 1e-6, U = 570). The set of
  switched points was deliberately NOT enlarged to chase these (the bit-identity set stays exactly "erfc subnormal").
  In the `T == 0` branch `G_0 = 1 - S` is evaluated as `y * tail(y)`, avoiding the 1.7e-14 to 6.8e-14 relative loss
  of `1 - S`; that code only runs where stock was non-finite or subnormal-precision, so it does not move the set.
* libint 2.13.1 has the same `T > Tmax` overflow in `eval_urr`; it is fixed in the 2.13.1 override (issue #439, section
  "Fourth change" below). Its table indices are clean at T == 1024 and U == 1000 (ASan/UBSan probe, both edges and one
  ulp each side).
* CI coverage gap: CI runs only the 2.13.1 build, so the 2.7.2-specific assertions of `tenno_table_edge` (guarded by
  `FERRIC_LIBINT2_BOYS_OVERRIDE`) are protected only by a manual run (`LIBINT2_PREFIX=$HOME/.local CARGO_TARGET_DIR=...
  cargo test -p ferric-integrals --test tenno_table_edge`). The cheap protection is a `wheels.yml` step inside the
  manylinux image (which has the 2.7.2 libint) running that same test.
* Follow-up, not in this change: the engine constructors could return a typed `Err` up front instead of the shim's
  `SCF_EINTERNAL` panic: compute `rho_min` from the smallest primitive exponents and return `Err` when
  `zeta^2 / (4 rho_min) > 1e3` on 2.7.2 builds.
* A standalone ASan/UBSan probe of the patched header over the edge set (`T` and `U` on, one ulp each side of, and away
  from the edges, both kernels, m <= 6) and the full safe grid is clean; the same probe against stock 2.7.2 aborts or
  reports the overflow at the first edge point.

## Fourth change (2.13.1 only): `TennoGmEval::eval_urr` overflow (issue #439)

libint 2.13.1 already guards the table indices (no #436 items 1, 2, 4: `U > Umax` falls back to a Gaussian fit of the
kernel, `T == 1024` / `U == 1000` are clean under ASan/UBSan) and `eval_G0_and_maybe_Gm1` (the `T <= Tmax`
path) returns `nullopt` and falls back to the Gaussian fit when `lambda^2 - T > 709`. What it does NOT guard is
`eval_urr`, the `T > Tmax` upward recursion (and `eval_yukawa` with `U < Umin`): it forms
`erfc_k = exp(kappa*kappa - T) * erfc(kappa)` and `erfc_l = exp(lambda*lambda - T) * erfc(lambda)`,
`kappa, lambda = sqrt(U) -+ sqrt(T)`, which is `inf * 0 = NaN` once `lambda*lambda - T = U + 2 sqrt(U T)` exceeds about
709.78 (`exp` overflows while `erfc(lambda)` is already 0). Both kernels, every `m` (the recursion propagates the NaN).

### The change

The same `exp_x2_erfc(x, x*x - T, -T)` helper as the 2.7.2 override (copied verbatim, with `erfcx_asymptotic`,
`erfcx_series`, `erfcx_series_tail`), used for `erfc_k` and `erfc_l` in `eval_urr` only: the stock product while
`erfc(x)` is a normal number (bit-identical), `exp(-T) * erfcx(x)` from the 8-term asymptotic series otherwise.
`eval_G0_and_maybe_Gm1` is untouched (its `lambda^2 - T > 709` check already routes to the Gaussian fit). Unlike the 2.7.2
override there are no new `throw`s (2.13.1 has its own fallback) and no index clamps.

### Evidence and its limits

* Reproduction, stock 2.13.1 headers (`~/.local/libint2-2.13.1`, `scripts/install-libint.sh`), standalone C++ probe,
  `-O2` and a non-NDEBUG `-O1` ASan/UBSan build, `TennoGmEval::eval_yukawa` / `eval_slater` over
  `T` in {0, 1e-6 ... 5000, 1e4, 1e5, every 2^k (k <= 17) and its two ulp neighbours} x `U` in {1e-7 ... 1e3 every
  quarter decade, every 10^k and neighbours, 50 ... 900} x `m <= 6`, both kernels, `zeta = 1`: 11680 points, 1390 with a
  non-finite slot. With `U > Umax` (1001 ... 1e8) and `T` up to 1e12 added: 12948 points, 2020 non-finite. Every one has
  `T > 1024`; no point with `T <= 1024` is non-finite. On this grid every point with `T > 1024` and
  `U + 2 sqrt(U T) >= 725` is NaN and every one below 690 is finite (no grid point lies between). The
  region is NOT only `U >= 100`: 568 of the 2020 points have `U < 100` (e.g. `U = 1`, `T = 131072`), since only
  `U + zeta R` matters (`U T = zeta^2 R^2 / 4`).
* Bit-identity, C++ evaluator sweep (above): of 12948 points, exactly the 2020 formerly non-finite points change
  (all now finite, 0 non-finite); 0 formerly finite points change. Whole `Engine` blocks (2-, 3-, 4-centre Yukawa and
  Slater, s/p/d shells x 7 centres x zeta in {0.3, 1, 3, 10}, 28592 blocks, FNV-1a over the values):
  `55f65bd5925d35ff` for stock 2.13.1, for the previous 2.13.1 override and for this one. With three far centres added
  ((90,10,0), (-120,0,30), (0,200,0) Bohr) and zeta in {1, 10, 30} (31260 blocks): stock and the previous override have
  51528 non-finite values (`f9c2cf2d9697d90a`), this override 0 (`c21f9e3c033cbad8`).
* Accuracy of the 2020 changed points against a 400-digit mpmath reference (closed form
  `sqrt(pi)/4 (e^{k^2-T} erfc k +- e^{l^2-T} erfc l)` + upward recursion at 400 digits, anchored on `mpmath.quad` for
  `T < 1e-3`): maximum absolute error 6.9e-247 (on this grid all true values are below 1e-230 and the largest the override returns is
  3.7e-234, from `exp(U - 2 sqrt(U T))`, because `e^-T` underflows to 0 for `T > 745`; an independent denser sweep
  reached 7.7e-230 (Yukawa) and 1.7e-228 (Slater, rho = 1), so the grid-independent statement is "below 1e-200", which
  is what the tests assert; the analytic ceiling is about e^-524, times zeta/(2 rho) for Slater). Largest relative error where
  both values exceed 1e-300: 1.3e-12 (300 slots; the Slater difference `G_{m-1} - G_m` cancels).
* ASan/UBSan (`-O1`, asserts on) over the patched header on the whole grid: clean.
* NOT addressed (recorded): `eval_yukawa` with `U < Umin` (1e-7) uses `eval_urr` at ANY `T` and the upward recursion is
  unstable at small `T`. Measured on 2.13.1 against the same reference (`zeta = 1`, `U` from 1e-14 to 1e-7):
  absolute error 1e-14 or better for `T >= 1` (FOR `m <= 6` ONLY), up to 2e-12 at `T = 0.5`, 6e-8 at 0.1, 0.2 at 0.01, 5e5 at 1e-3, 2e25 at 1e-6
  and 9e63 at 1e-12. `T == 0` exactly returns `false` from `eval_urr` and takes the Gaussian fit (3e-7 absolute error
  at `U = 1e-14`, 2e-12 at `U = 1e-8`); no assert fires at `T == 0` (non-NDEBUG, ASan) on 2.13.1. The Slater kernel
  with `U < Umin` is routed to the Gaussian fit (accurate to 5e-14 there). It was left alone in the #439 change; the Fifth change below (issue #443) fixes it. The error grows steeply with `m` (independent 600-digit check, `U` about 1e-14..1e-8, `T = 1`: 1e-15 for
  `m <= 6`, 6e-10 for `m <= 12`, 2.3 for `m <= 20`, 2e23 for `m <= 36`; `T = 3`: 1e-14 for `m <= 12`, 8e-9 for `m <= 20`;
  `T = 5`: 3e-13 for `m <= 20`, 0.3 for `m <= 36`; outputs violate `0 <= G_m <= 1/(2m+1)` up to `T` about 5.6 at high
  `m` and are inf/NaN at `T` about 1e-8, `m = 36`). d/f/g 4-centre derivative integrals reach `m` of 9 to 18, reachable
  from the library with `zeta` below about 0.01 to 0.1 and tight core primitives or collinear pairs. Fixed by the Fifth change.
* Not repaired in 2.13.1 (the 2.7.2 override does): the `T == 0` branch of `eval_G0_and_maybe_Gm1` loses precision
  for `U` in [704.6, 709], where `erfc(sqrt(U))` is subnormal: Slater `m = 0` abs 1.5e-12, rel 6e-8 at `U = 707.25`;
  Yukawa `m = 0` 5.7e-14 at `U = 692`. Documented only.
* Tests (`tenno_table_edge`): `nan_region_grid_is_finite_and_vanishingly_small`, `engine_far_pair_is_finite_on_the_override`,
  `large_u_plus_large_t_is_finite_on_the_override` (now on both overrides), `u_above_umax_is_rejected_only_below_tmax`
  (2.13.1 branch: Gaussian-fit fallback finite for `T <= Tmax`, exactly 0 for `T > Tmax`), and the allocator-fill sweep
  prints an extra `nanreg=` hash.
* How each path picks it up: build.rs hashes `<libint_root>/include/libint2/boys.h` (FNV-1a 64) and, for the stock
  2.13.1 file (the conda-forge `libint-2.13.1-h83f5b4b_0` header that `scripts/install-libint.sh` installs, which is what
  every `ci.yml` job uses), puts `shim/libint2_overrides/2.13.1` first on the shim include path. This change leaves the
  stock hash and the selection untouched, so every build that already got the #433 fix gets this one when the shim
  is recompiled (cargo reruns build.rs because `rerun-if-changed` covers the override `boys.h`). The PyPI wheels
  (`wheels.yml`, libint 2.7.2) are unaffected by this change. A conda-forge package build of ferric is not in this
  checkout (no `conda/` directory), so its path was not checked; if it compiles the shim against the same stock
  2.13.1 `boys.h` the override is selected the same way. A prefix whose `boys.h` is not byte-identical to a pinned stock file
  (distro libint, an unrecognised patched build) gets no override and keeps the NaN; build.rs prints a warning, or fails
  under `FERRIC_REQUIRE_PATCHED_BOYS=1` (see "How it is wired in").

## Only header code is affected

`Engine`, `GenericGmEval` and the evaluators are header-only (`__libint2_engine_inline`). They are instantiated in
`shim/shim.cc` and compiled with the shim's flags. `nm -C libint2.a` (2.7.2) and `nm -DC libint2.so` (2.13.1) show no `GenericGmEval`, `Engine` or
`*_gm_eval` symbols. The generated VRR/HRR kernels in `libint2.a` (2.7.2) or `libint2.so` (2.13.1) do not call the core evaluator,
so **the libint2 library does not need a rebuild**. Recompiling the shim picks the fix up.

## How it is wired in

`build.rs` (`libint2_boys_override`) hashes `<libint_root>/include/libint2/boys.h`, the single libint2 root the shim
compiles and links against. If the hash matches one of the stock files in the table, build.rs puts that version's
directory (`2.7.2/` or `2.13.1/`) **first** on the shim's include path, ahead of `<libint_root>/include`.
`engine.impl.h` includes `<libint2/boys.h>`, and the first `-I` wins. The override is a whole-file replacement, so
any other header gets no override. That covers other versions, differently patched prefixes, and distro builds. In
those cases the prefix's own header is used and cargo prints a warning. The one exception is the terf-patched 2.7.2
prefix (see "Sixth change"): its `boys.h` hash is listed separately (`TERF_BOYS_H_FNV1A64`) and it gets the 2.7.2
override with `-DFERRIC_LIBINT2_TERF_BOYS`. Setting `FERRIC_LIBINT2_STOCK_BOYS=1` forces the stock header for A/B timing. That variable is checked
for presence only: any value, including `0`, forces the stock header.

`FERRIC_REQUIRE_PATCHED_BOYS=1` turns every case where the override is not applied (unknown hash, unreadable
`boys.h`, or `FERRIC_LIBINT2_STOCK_BOYS`) into a build error. The message names the reason (for an unknown header, the
hash found and the known stock hashes), a remedy that fits it (point `LIBINT2_PREFIX` at a stock libint2, or unset
`FERRIC_LIBINT2_STOCK_BOYS`), and the opt-out. `FERRIC_ALLOW_UNPATCHED_BOYS=1` is that opt-out: it downgrades the error back to the warning. `ci.yml` (every
job), `wheels.yml` (both wheel builds and the `MALLOC_PERTURB_` job) and the `Dockerfile` set
`FERRIC_REQUIRE_PATCHED_BOYS=1`, because each installs a sha256-pinned libint2 whose `boys.h` is stock (conda-forge
2.13.1, or the `libint-2.7.2-ferric-small-1` export, whose `boys.h` has the stock 2.7.2 sha256 above). A new libint2
pin or a stale cache there therefore fails the build instead of silently dropping the fixes. A plain local or sdist
build does not set it, so a libint2 the table does not list (another version, a distro or from-source build, a
patched prefix other than the terf one) still builds with the warning. The decision is `build_support/boys_policy.rs`, shared by
`build.rs` and `tests/boys_override_policy.rs`; the test rebuilds each stock `boys.h` by reverse-applying the
committed `.patch` and checks it selects its override.

The terf patch adds `terf_gm_eval`, which also goes through `GenericGmEval`. Its evaluator in the 2.7.2 override (see
"Sixth change") is on the no-copy path. It has no S/s table-edge read: `terf_gm_eval` only calls a
hook into ferric's own `terf_aux` (`shim/shim.cc`), whose Lagrange window is clamped to `[0, N-K]`, so no read passes
the table end at `S == S_max` or `s == s_max`. The m axis is guarded in ferric, not here: `scf_engine_create_terf_libint2`
refuses a `max_L` whose `mmax` would reach `TERFC_DIMM`, and the hook throws on such an `mmax` (#234, PR #547).

`tests/boys_override_ci_config.rs` pins the CI side: ci.yml's workflow-level `env:`, each wheels.yml script that
exports `LIBINT2_PREFIX`, and the Dockerfile must set `FERRIC_REQUIRE_PATCHED_BOYS=1`, and none of them may set
`FERRIC_ALLOW_UNPATCHED_BOYS` or `FERRIC_LIBINT2_STOCK_BOYS`. The requirement is keyed on those files rather than on
`CI`/`GITHUB_ACTIONS`, which are also set when a downstream project's CI builds ferric's sdist against its own libint2.

License: libint is LGPL-3.0-or-later. This file keeps the upstream notice and adds a modification notice.

## Fifth change (both versions): Yukawa `U < Umin` at small `T` (issue #443)

`eval_yukawa` sends `U = zeta^2 / (4 rho) < Umin = 1e-7` to `eval_urr` at any `T`. That is the upward recursion
`G_{m+1} = [(2m+1) G_m + 2U G_{m-1} - e^-T] / (2T)`, which multiplies the rounding error of `G_0` by about
`prod (2m+1)/(2T)` (independent of `U`): O(1) at `m = 20`, `T = 1`, inf/NaN at `m = 36`, `T = 1e-8`, and
`G_m > 1/(2m+1)` up to `T` about 5.6 at high `m`. At `T == 0` 2.7.2 divides by zero and 2.13.1 takes a Gaussian fit
(3e-7 error at `U = 1e-14`). At `mmax == 0` there is no recursion, but the closed form `G_0 = pfac (erfc_k - erfc_l) /
sqrt(T)` loses digits like `1e-16 / sqrt(T)`: for coincident bra and ket centres, where rounding leaves `T` near 1e-32, it is
O(1) noise. Measured on libint 2.13.1: H2/STO-3G `(10|10)` at `zeta = 1e-8` differed from Coulomb by 4e-3 (expected 1e-8).

The override adds `yukawa_urr_unusable(T, U, mmax)` (`U < Umin` and `T < 0.5 mmax + 6`, or `T < 1e-2` at `mmax == 0`) and
`eval_yukawa_quadrature`, which evaluates `G_m = int_0^1 t^{2m} exp(U(1-t^-2) - T t^2) dt` by 24-point Gauss-Legendre
on graded panels (a ratio-4 ladder from `max(0.01 sqrt(U), 1e-20)` to 1e-3 for the `exp(-U/t^2)` boundary layer at
`t ~ sqrt(U)`, then 12 panels up to 1). Every term is positive, so there is no cancellation. Everywhere else
`eval_yukawa` is unchanged: `crates/ferric-integrals/tests/yukawa_urr_small_t.rs` compares the library with an in-binary port of the stock
recursion to 2e-15 relative on `U < Umin`, `T >= 0.5 mmax + 6` (or `T >= 1e-2` at `mmax == 0`), and independently against mpmath
(`REF_STOCK`, mmax 1..36, T from 0.7x the threshold to 1000: worst abs 3.7e-15, worst rel 6.3e-13, at the threshold for mmax = 36;
bars abs 1e-13 / rel 1e-11), and checks the `U >= Umin` table region against
50-digit values and the bounds `0 <= G_m <= 1/(2m+1)`. Those gate CI. A bit-level golden (FNV-1a of the same grid: `84f833f18f8c180e`, n=168859 on
2.13.1; `da400bb5bddb82a4`, n=55579 on 2.7.2, whose Tenno table stops at `mmax` 20) is `#[ignore]`d because libm and compiler
contraction change low bits on other machines; it was identical with the fallback disabled and enabled on the dev box. `eval_slater` is untouched (2.7.2 still throws for
`U < Umin`, `T <= Tmax`; 2.13.1 goes to its Gaussian fit).

Accuracy against 50-digit mpmath values (`U = 1e-14` and `1e-9`, `T` in 1e-8..20, `m <= 36`; the unmodified region is covered separately out to `T = 1000`, see above): at most 1e-15 absolute,
and `0 <= G_m <= 1/(2m+1)` holds. The test also checks the `U -> 0` limit `G_m -> F_m(T)` (Boys function), and
water/cc-pVDZ four-centre ERIs at `zeta = 1e-6` against Coulomb.

Cost of the quadrature path (2.13.1, per `eval_yukawa` call): about 8 to 13 microseconds, against about 90 ns for the old
recursion and 1 to 3.6 microseconds for the table. A small `zeta` (below about 0.07 for first-row cc-pVDZ) routes every
quartet through it, roughly 3 to 4 times slower than the table path. No production caller uses the Yukawa operator today.

## Sixth change (2.7.2, terf-patched prefixes only): `terf_gm_eval` without the per-call copy (issue #234)

Coverage is libint **2.7.2 only**. The tracked terf patch fails 3 of 3 hunks on 2.13.1's `boys.h`, so there is no
2.13.1 terf hash: a 2.13.1 terf prefix still gets no override (a warning by default, a build error under
`FERRIC_REQUIRE_PATCHED_BOYS=1`) and keeps every defect listed above. Porting the terf patch to 2.13.1 is a remaining
#234 item.

A `FERRIC_LIBINT2_TERF` build uses a libint 2.7.2 prefix with ferric's terf patches applied
(`2.7.2/libint2-terf-*.patch`, see `2.7.2/TERF_PATCHES.md`; verify with `scripts/check_libint_terf_patches.py`). The `boys.h` part of that patch adds `os_core_ints::terf_gm_eval`, which
derived from a `CoreEvalScratch` holding a `std::vector` (never used: the hook fills `Gm` directly) and had a
non-`const` `operator()`. Stock `GenericGmEval::eval` copied it per primitive quartet, i.e. one heap allocation and free
per call, and the prefix's `boys.h` was not hash-matched, so the override (and with it the erf/erfc copy fix and the
#433/#436/#443 fixes) was not applied either.

The change:

* `build_support/boys_policy.rs` lists the terf-patched 2.7.2 `boys.h` (stock 2.7.2 plus `2.7.2/libint2-terf-boys.h.patch`,
  a byte-identical copy of the wiki's `libint2-terf-boys.h.patch`; FNV-1a 64 `0xb793aeae3c7decd3`, sha256
  `fd1748b349c1d3b41924d11f5c85cdcf6c6bba2c004881645bb138a463e0dafd`) as `TERF_BOYS_H_FNV1A64`. For it build.rs puts
  `2.7.2/` first on the include path, like for stock 2.7.2, and also defines `FERRIC_LIBINT2_TERF_BOYS`.
* The 2.7.2 override defines `terf_gm_eval` only under `FERRIC_LIBINT2_TERF_BOYS` (three guarded blocks: `<array>`, the
  `gm_eval_call_by_const_ref` specialization, the evaluator). The evaluator is the terf patch's with no
  `CoreEvalScratch` base and a `const` `operator()`, and it is marked `gm_eval_call_by_const_ref`, so it is called
  through a const reference like erf/erfc. The hook signature and `hook()` are unchanged, so `shim.cc` needs no change.
  Without the define the guarded code is absent, so stock 2.7.2 builds compile the same code as before.
* The prefix's other terf headers (`engine.h`, `engine.impl.h`, `boys_fwd.h`) are used as installed; none of them
  depends on `CoreEvalScratch<terf_gm_eval>`.

The upstream fix for the copy (evaleev/libint PR #436, merged as 5e0dbeb7, fixing evaleev/libint#431) calls every
`GenericGmEval` evaluator through a const reference and moves the Boys scratch of the others to the stack
(`detail::FmStackScratch`). This override keeps its opt-in trait for 2.7.2 (stock 2.7.2 is frozen, so the override
cannot be dropped for it); the terf evaluator is `const` and stateless, so it also works unchanged under the upstream
scheme when the terf patch is rebased onto a libint that contains #436.

### Evidence and its limits

Builds compared (all `FERRIC_LIBINT2_TERF=1 --features libint2_terf`, release, same tree): **B0** the terf prefix with
its own header (`FERRIC_LIBINT2_STOCK_BOYS=1`, i.e. what every terf build got before this change); **B1** a copy of the
prefix whose `boys.h` is stock 2.7.2 + the terf evaluator + a plain backport of upstream #436 (unconditional const-ref
call, `FmStackScratch`), built without any override; **B2** the unmodified terf prefix with this override.

* Bit-identity. `terf_gm_eval_mapping` (3024 samples, 0 mismatches), `terf_libint2_vs_md` (132 blocks, worst rel
  2.870e-12, the same number in all three), `terf_libint2_max_l_guard` (9) and `terf_libint2_error_routing` (1) pass
  on B0, B1 and B2. The 10 `boys_chebyshev_manifest` hashes (erf/erfc/Coulomb 3-centre, metrics, lattice-shifted erfc
  hcore blocks) are identical on B0, B1, B2 and on stock 2.7.2 + this override (B3). The thread-scaling bench below
  hashes every integral of each sweep: Coulomb, erfc and terf hashes are identical on B0, B1 and B2 and across thread
  counts. `tenno_table_edge`'s `SWEEP_HASH` (edge `4fcc6a6048c00315`, engine `09af80b725d50a8c`) is the same on B2 and
  B3. A standalone probe of the erf, erfc, `r12_xx_K<1>` and terf (dummy hook) evaluators over mmax 0..24, five rho,
  five omega and nine T (117.0 itself excluded) gives the same hash with and without the B1 change; at exactly
  `T == 117.0` the unpatched header gave run-to-run different values (the #433 read), which is why it was excluded.
* #433 on terf prefixes: `boys_chebyshev_table_edge` crashes on B0 and B1 (stack overflow / SIGSEGV from the
  table-edge read; the test has no stock-header skip) and passes 6/6 on B2, as on stock 2.7.2 + override.
* Thread scaling (`tests/terf_libint2_thread_scaling.rs`, benzene cc-pVDZ / cc-pVDZ-RI, 54 x 144 shells, full
  `(P|mn)` sweep, every thread its own engine and the same work, 4 sweeps per thread, best of 3, B0/B1/B2 interleaved,
  two rounds, both heavy slots held, 2026-10-24). Inflation = per-thread time at n threads / at 1 thread (1.00 is
  perfect scaling), first round / second round:

  | op | build | 1 thread s/sweep | 2 | 4 | 6 threads |
  |----|-------|------------------|---|---|-----------|
  | Coulomb (control) | B0 | 0.280 / 0.282 | 1.03 / 1.02 | 1.05 / 1.03 | 1.09 / 1.06 |
  | Coulomb (control) | B2 | 0.280 / 0.276 | 1.03 / 1.05 | 1.03 / 1.05 | 1.13 / 1.12 |
  | erfc | B0 | 0.404 / 0.418 | 1.38 / 1.29 | 2.29 / 2.21 | **3.36 / 3.24** |
  | erfc | B1 | 0.343 / 0.341 | 1.01 / 1.03 | 1.03 / 1.03 | 1.09 / 1.06 |
  | erfc | B2 | 0.338 / 0.335 | 1.02 / 1.04 | 1.04 / 1.05 | 1.09 / 1.09 |
  | terf | B0 | 1.470 / 1.475 | 1.19 / 1.18 | 1.30 / 1.30 | 1.43 / 1.44 |
  | terf | B1 | 1.418 / 1.413 | 1.17 / 1.16 | 1.28 / 1.29 | 1.41 / 1.42 |
  | terf | B2 | 1.410 / 1.402 | 1.16 / 1.16 | 1.26 / 1.27 | 1.42 / 1.40 |

  erfc on a terf prefix had the full copy defect (3.3x at 6 threads, 1.8x aggregate speed-up) because no override was
  applied; B1 and B2 bring it to the Coulomb control. For terf the copy was NOT what limits scaling: removing it gains
  about 4% single-thread time and leaves the 6-thread inflation at ~1.4x. B1 (upstream-style) and B2 (this override)
  are indistinguishable on every row.
* What does limit terf (ferric-side, NOT fixed here): an experimental build B4 = B2 with `shim.cc`'s two per-call
  `__atomic_fetch_add` on the process-global `g_terf_tab` / `g_terf_ser` counters in `terf_aux` removed AND the hook's
  per-call `shared_ptr` copy of `g_terfc_tables` replaced by `.get()`. Interleaved with B2 (two more rounds, same
  settings): terf inflation at 2/4/6 threads 1.02-1.03 / 1.03-1.04 / **1.09** (B2: 1.16-1.17 / 1.26 / 1.38-1.39),
  1-thread 1.354-1.372 s vs 1.411 s, same integral hash. The two changes were made together, so their shares are not
  separated.
* `tests/boys_override_policy.rs` pins the selection (`terf_prefix_selects_the_2_7_2_override_with_the_terf_define`),
  that the terf hash collides with no stock or override hash, and that no terf code is compiled outside the guarded
  blocks. Mutants (terf branch returning `Override`, one digit of the terf hash, the evaluator's `#ifdef` removed) each
  fail exactly one of them; the unmutated file passes 13/13.
* Not checked: a 2.13.1 terf prefix (not covered, see the top of this section); a CI job (CI has no terf prefix, so `FERRIC_LIBINT2_TERF` builds are local only), and other molecules or
  bases for the scaling table.
