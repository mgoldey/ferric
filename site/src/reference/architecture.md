# Architecture

A Cargo workspace of focused crates, layered so that method crates depend on
integrals and core, not on each other.

```text
                          +------------------+
                          |   ferric-cli     |   TOML config -> most methods
                          +--------+---------+   (+ ferric-python: pyo3 bindings)
                                   |
   +-----------+-----------+-------+------+-----------+------------+
   |           |           |              |           |            |
+--v----+ +----v----+ +----v----+   +-----v----+ +----v-----+ +---v------+
|ferric | |ferric   | |ferric   |   |ferric    | |ferric    | |ferric    |
|-scf   | |-mp2     | |-dft     |   |-rpa      | |-gw       | |-cc       |
|RHF/UHF| |RI-MP2,  | |RKS/UKS/ |   |PDEP-RPA, | |G0W0,     | |CCD/CCSD/ |
|/ROHF, | |OO,att,  | |ROKS,    |   |U-PDEP,   | |COHSEX,   | |(T)       |
|KS-DFT,| |SCS,     | |libxc,   |   |response  | |evGW,     | +----------+
|DIIS,  | |2terfc,  | |Becke    |   |props,    | |U-GW      |
|MOM,AH,| |Laplace  | |grids,   |   |ESP/Hirsh/| +-----+----+
|cDFT,  | +----+----+ |VV10     |   |NPZ export|       |
|grads  |      |      +----+----+   +-----+----+       |
+---+---+      |           |              |            |
    |          +-----+-----+------+-------+------------+
    |                |     |      |
    |   +------------v--+ +v------v-----+   ferric-tensors (dense),
    |   |ferric-export | |ferric-      |   ferric-quadrature (Laplace/grid roots)
    |   |cube,NPZ,GTO  | |integrals    |   support crates
    |   +--------------+ |libint2 FFI  |
    |                    |shim/shim.cc |   Coulomb/erf/erfc, 1e/2e/3c/2c, derivs
    +--------+-----------+------+------+
             |                  |
        +----v------------------v----+
        |        ferric-core         |   Molecule, BasisSet, Shell, elements,
        |                            |   BSE-JSON / G94 parsers, bundled bases
        +----------------------------+
```

## Layers

**`ferric-core`**: molecular structure, basis sets, shells, elements, and the
BSE-JSON / Gaussian-94 parsers. Also the home of shared infrastructure:
configuration (`ConfigVar`), memory budgets (`MemoryPlan`), the BLAS-thread
hazard model, and MPI context.

**`ferric-integrals`**: the libint2 FFI and its C++ shim. Coulomb, erf, erfc,
Yukawa and Slater-geminal operators, fitted Gaussian geminals, and the
truncated terf/terfc kernels; 1-electron, 2-electron, 3-center and 2-center
integrals; first derivatives, and second derivatives for the Hessians. The shim wraps every libint2 call in `try`/`catch` and returns a
sentinel, so a C++ exception never unwinds across the FFI boundary.

**Method crates**: `ferric-scf`, `ferric-mp2`, `ferric-dft`, `ferric-rpa`,
`ferric-gw`, `ferric-cc`, `ferric-ci`, `ferric-tddft`, `ferric-pcm`,
`ferric-mm`, `ferric-xtb`, `ferric-d3` (Grimme D3(BJ) dispersion energy and
gradient, optional ATM three-body term), `ferric-md` (molecular dynamics
integrators and thermostats over any energy/gradient source; the SCF and MM
front ends are `ferric_scf::run_aimd` and `ferric_mm::run_ffmd`).

**Support**: `ferric-tensors` (the `einsum!` contraction macro),
`ferric-solve` (iterative solvers: the symmetric block Davidson),
`ferric-quadrature` (Lebedev grids, minimax Laplace roots), `ferric-export`
(cube files, NPZ, GTO evaluation).

**Interfaces**: `ferric-cli` (TOML-driven) and `ferric-python` (pyo3).

## Cross-cutting conventions

**Threading.** rayon owns outer parallelism; BLAS is pinned to one thread inside
any rayon worker, enforced at runtime rather than by convention. Throughput
across many jobs comes from many single-threaded processes, not one wide job.

**Determinism.** Reductions fold in a fixed ascending order independent of
thread count, so results are bit-identical across `RAYON_NUM_THREADS`. This is
pinned by tests. Another deterministic order, such as a tree-fold, would change
the bits, because floating-point addition is not associative.

**Memory.** `MemoryPlan` expresses what a path will allocate and when. An
allocation that exceeds the budget and has no spill-to-disk or recompute
fallback is refused before allocating, with a breakdown naming the dominant
term. The CLI installs one process-wide `MemoryPool` sized from the resolved
budget, and the large, size-dependent allocations reserve their bytes from it,
so two allocations alive at the same time cannot each claim the whole budget.
Every heavy Python entry point opens a scoped pool for the call (a nested
call or callback joins the open one); a Rust library caller that opens no
`PoolScope` has no pool, and each check then compares its own allocation with
the whole budget. Allocations that have a fallback spill to
disk or are recomputed instead of being refused, and basis-sized matrices, engines and
scratch are not charged (see
[Sharp bits](../using/sharp-bits.md#memory-budget_gb-does-not-cap-the-whole-process)).
Guards are tested in both directions: a starved budget must be refused (or
must fall back), and an ample budget must still run.

**Errors.** Methods return `Result`; iterative solvers additionally carry a
`converged` flag, since non-convergence is a result rather than an error.
Callers are expected to check it.
