# Architecture

Rules that every crate follows for threads, summation order, memory and errors.
[Design philosophy](./design-philosophy.md) says which crates there are, what
each one owns and how they depend on each other.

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
