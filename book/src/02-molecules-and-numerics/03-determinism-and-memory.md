# Determinism, threads and the memory budget {#determinism-and-memory}

<!-- status: edit; registry: none -->

Run the same input twice, once on 4 threads and once on 12. Should the
energies agree? To the last bit if `blas_threads = 1`, and to about
$10^{-13}$ Ha with the defaults, because the code adds its own sums in a
fixed order. Without that care they differ in the last digits, and
a test that compares the two runs sees a difference that has nothing to do
with the chemistry. A second class of failure is a job that the operating system
kills because two parts of the code each assumed they had all the memory.

Three rules of the code control these failures: how the threads are set up,
in what order a sum is added, and what happens when a job meets its memory
budget. This section states them once. A chapter that depends on one refers
back here.

| Setting | Default | CLI | Python | Environment |
|---|---|---|---|---|
| Serial-section BLAS threads | the smaller of the physical cores and the rayon pool size | `[parallel] blas_threads` | `ferric.set_blas_threads` | `FERRIC_BLAS_THREADS` |
| Rayon threads | every logical CPU | | | `RAYON_NUM_THREADS` |
| BLAS threads in parallel regions | 1 | | | `OPENBLAS_NUM_THREADS` |
| Memory budget | 0.8 × available RAM | `[memory] budget_gb` | keyword arguments where offered | `FERRIC_MEM_BUDGET_GB` |

| Entry point | Location |
|---|---|
| Threads | `ferric-core/src/blas_threads.rs::{init_threading,with_blas_threads,opt_in_blas_threads}` |
| Budget | `ferric-core/src/memory.rs::{resolve_budget_bytes,check_alloc}`, `ferric-core/src/memory/pool.rs::MemoryPool` |

## Two BLAS thread counts {#determinism-and-memory-blas-thread-counts}

Two libraries can start threads in ferric. rayon runs the parallel loops
that ferric writes itself. OpenBLAS runs the matrix products and
factorizations, both inside those loops and outside them. If both use every core at once, a 12-core
machine runs $12 \times 12$ threads on 12 cores. So the code gives each
library its own part of the run.

rayon owns the cores inside a parallel region (integrals, J and K builds, the
XC quadrature). OpenBLAS runs there at one thread. That count is the process
baseline: `ferric-core/src/blas_threads.rs::init_threading` sets it to one
unless the user set `OPENBLAS_NUM_THREADS`. A larger value multiplies rayon
threads by BLAS threads and oversubscribes the machine. That is a user
choice, and the code does not work around it. On Windows the baseline is always
one, and a larger value gets a warning.

Serial sections run outside any rayon region, where the cores would otherwise
idle: the per-iteration Fock diagonalization, the DIIS commutator and the
orthogonalizer and density products. They wrap their work in
`with_blas_threads(opt_in_blas_threads(), ..)`. The count comes from, highest
first,

| Order | Source |
|---|---|
| 1 | `[parallel] blas_threads` or `ferric.set_blas_threads` |
| 2 | `FERRIC_BLAS_THREADS` |
| 3 | the size of the rayon pool, so `RAYON_NUM_THREADS` is the one count a user sets |

Called from a rayon worker, the resolver returns 1. That covers a serial
section that runs as one task of a parallel region, such as the free-atom
SCFs of the SAD guess. `ferric-core/src/blas_threads.rs::opt_in_blas_threads_with`
is the guard and a call to the precedence:

<!-- excerpt: ferric-core/src/blas_threads.rs::opt_in_blas_threads_with -->
```rust
if rayon::current_thread_index().is_some() {
    return 1;                                  // inside a parallel region: rayon owns the cores
}
serial_width_with(get)                         // outside: the serial-section width
```

The precedence is in `ferric-core/src/blas_threads.rs::serial_width_with`:

<!-- excerpt: ferric-core/src/blas_threads.rs::serial_width_with -->
```rust
let explicit = EXPLICIT_SERIAL.load(Ordering::SeqCst);   // TOML / Python setting, 0 = unset
effective_blas_threads(resolve_serial_blas_threads(
    (explicit > 0).then_some(explicit),        // 1. explicit
    get,                                       // 2. FERRIC_BLAS_THREADS
    cached_physical_cores().min(rayon::current_num_threads()), // 3. default
))
```

`effective_blas_threads` clamps a request to the build's `MAX_THREADS`, with a
one-time warning, so the printed count is the count that runs. On Windows it
returns 1: OpenBLAS's thread server there hangs or crashes when two
calculations use it at once, so rayon does all the threading.

### Restoring the count

`with_blas_threads(n, f)` raises the count, runs `f`, and puts a count back.
Which count? The obvious choice, the value it saw on entry, fails when two
threads open scopes at once. OpenBLAS's count is process-global. Suppose
thread 1 raises it from 1 to 8, and thread 2 then enters and records 8 as its
entry value. Thread 1 exits and restores 1, then thread 2 exits and restores
8. Every later parallel region now runs OpenBLAS at 8 threads inside rayon.

So the outermost scope restores the process baseline recorded by
`init_threading`, not the value it saw on entry. A nested scope on the same
thread restores the count its enclosing scope set. From
`ferric-core/src/blas_threads.rs::with_blas_threads`:

<!-- excerpt: ferric-core/src/blas_threads.rs::with_blas_threads -->
```rust
let outer = SCOPE.with(|s| s.get());            // (nesting depth, count) on this thread
let restore_to = if outer.0 > 0 {
    outer.1                                     // nested: the enclosing scope's count
} else {
    let now = unsafe { openblas_get_num_threads() }.max(1);
    match BASELINE.compare_exchange(0, now, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => now,                           // first scope ever: record the baseline
        Err(b) => b,                            // otherwise: the recorded baseline
    }
};
let _restore = Restore(restore_to, outer);   // restores on drop, also on panic
SCOPE.with(|s| s.set((outer.0 + 1, n)));
set_count(n);
f()
```

The excerpt starts after the clamp and the debug assertion that `n > 1` is
never requested on a rayon worker, and the definition of the `Restore` guard
is removed. `set_count` changes OpenBLAS's process-wide count under one lock,
because two threads growing its worker pool at once corrupt it.

An OpenBLAS worker that runs out of work polls in `sched_yield` for a timeout,
about 75 ms by default, before it sleeps, and would compete with the rayon
workers that follow a serial section. At a baseline of 1, `init_threading`
shortens that timeout once at start-up (`WORKER_TIMEOUT_LOG2`), so the workers
sleep soon after the section ends. It leaves the timeout alone when
`OPENBLAS_THREAD_TIMEOUT` is set, and where OpenBLAS does not offer the two
entry points this needs, as on Windows; idle workers then poll for longer,
with the same results. The pool is never stopped after start-up.
Stopping it while another thread's call is still running on it would wait for
ever, and ferric cannot rule such a call out: the count is process-wide, so
any thread's BLAS call uses the workers while one thread has it raised. No
result changes, since every call splits its work by the requested count, not
the pool size.

**Stack size.** OpenBLAS's threaded LU (`dgetrf_parallel`) takes about
527 KiB of stack per frame and recurses, 4 frames deep at $n = 113$. That is
more than the 2 MiB that Rust gives a spawned thread, and the overflow
crashes the process. `init_threading` sets `RUST_MIN_STACK` to 64 MiB and
builds the global rayon pool with that stack. Rust reads `RUST_MIN_STACK`
once, at the first thread spawn, so `init_threading` must run before any
thread is spawned, and the CLI `main` and the Python module call it first.
Stack memory is reserved, not committed, until a thread touches it, so an
idle worker costs address space only.

## Bit-identical sums {#determinism-and-memory-bit-identical-sums}

Floating-point addition is not associative. In double precision,
$(10^{16} + 1) - 10^{16} = 0$ while $(10^{16} - 10^{16}) + 1 = 1$, because
$10^{16}+1$ is not representable and rounds to $10^{16}$. With terms of
ordinary size the difference is in the last bits. In both cases a sum
depends on the order of its terms.

A parallel reduction that combines partial sums in a tree has a tree shape
that depends on the worker count. Its result can therefore change with
`RAYON_NUM_THREADS`. Reductions that ferric writes itself fold in a fixed
ascending order that does not depend on the thread count. The remaining
dependence is the serial BLAS count, below.

The RI-MP2 energy (section @sec:closed-shell-ri-mp2) shows the pattern. Each occupied orbital
$i$ gets its own partial sums on some worker, the partials are handed back in
ascending $i$, and one thread adds them in order.
`ferric-mp2/src/rimp2.rs::spin_components_from_blocks` is the driver that
`ferric-mp2/src/rimp2.rs::spin_components_cpu_at_width` calls. It collects the
partials of every $i$ and adds them with `sum_pair_partials`; the partials
come from

<!-- excerpt: ferric-mp2/src/rimp2.rs::pair_partials_from_blocks -->
```rust
let mut partials = Vec::with_capacity(occ.len());
ferric_core::worker_width::ordered_waves(
    occ.len(),
    width.wave_len(G_I_WIDTH, occ.len()),    // tasks per wave
    |k| pair_partial(&pair_block, eps, dims, kappa, occ.start + k),   // (e_os_i, e_ss_i)
    |_, p| partials.push(p),                 // called in ascending i
);
partials
```

The parallel half is `ferric-core/src/exec/width.rs::ordered_waves`, a thin
wrapper of `ferric-core/src/exec/width.rs::try_ordered_waves`. It runs
the tasks in waves of at most `wave` at once, each wave a rayon fan-out, and
hands each wave's results to `consume` in index order:

<!-- excerpt: ferric-core/src/exec/width.rs::try_ordered_waves -->
```rust
while i0 < n {
    let i1 = i0.saturating_add(wave).min(n);
    let part: Vec<T> = (i0..i1)
        .into_par_iter()
        .map_init(&init, &task)          // init: one scratch per rayon task
        .collect::<Result<_, E>>()?;     // ordered by i
    for (k, r) in part.into_iter().enumerate() {
        consume(i0 + k, r);              // ascending i, whatever worker ran it
    }
    i0 = i1;
}
```

The wave length bounds how many per-$i$ blocks are alive at once. When the
memory budget holds a block for every worker of the pool, one wave covers all
$i$ and rayon balances the tasks. When it does not, the wave is the number of
blocks the budget holds (`ferric-core/src/exec/width.rs::WorkerWidth`). The
budget-derived width is computed from the problem size and the budget only,
never from the thread count, and the order in which the partials reach the sum
is the same at every wave length, so the energy has the same bits at any width
and any pool size.

The serial half is `ferric-mp2/src/rimp2.rs::sum_pair_partials`:

<!-- excerpt: ferric-mp2/src/rimp2.rs::sum_pair_partials -->
```rust
let mut e_os = 0.0;
let mut e_ss = 0.0;
for &(e_os_i, e_ss_i) in partials {      // serial, ascending i
    e_os += e_os_i;
    e_ss += e_ss_i;
}
```

A rayon `reduce` would be shorter and would change the bits with the worker
count. The cost of the
fixed order is one vector of `nocc` pairs and a serial loop over it. The MPI
path gathers every rank's partials into one list ordered by $i$ and calls
`sum_pair_partials` on it, so its total is added in the same order.

The contraction engine's row-banded matrix product gives the same bits for
every worker count. Its bands depend on the number of rows only, and each starts
on a multiple of 16 rows, so a band rounds like the whole product
(`ferric-tensors/src/einsum.rs`, test `row_banded_gemm_is_thread_count_independent`).
Section @sec:tensors-reproducibility explains the multiple.

The serial BLAS thread count is the one exception. OpenBLAS splits a product
or a factorization by its thread count and does not promise that two splits
round alike. With `blas_threads = 1` every BLAS call runs on one thread, and
results have the same bits at any `RAYON_NUM_THREADS` on one machine and one
build. One thread skips the row bands above; that they round like the whole
product is tested, not documented by OpenBLAS. Any other
value moves energies at the last bits; the user guide puts the usual size at
about $10^{-13}$ Ha, which is not a bound, since an iterative solver may stop
one iteration earlier or later. The default serial count is the smaller of the physical cores and
the rayon pool size (@sec:determinism-and-memory-blas-thread-counts), so
changing `RAYON_NUM_THREADS` below the core count changes both. OpenBLAS also chooses its kernels by CPU
model, so another CPU can change the last bits at any setting.

What "the same" means across machines is weaker. A different BLAS or CPU can
round differently, so a test that compares to a stored golden energy uses a
tolerance, and a committed value never depends on the machine that produced it.

## The memory budget {#determinism-and-memory-memory-budget}

A large calculation is limited by memory as often as by time. The worst
outcome is a job that starts, does part of its work, and is then killed by
the operating system. The budget
exists so that a job that cannot fit fails at the start with a message, or
takes a slower path that fits.

The budget is a ceiling on the **ledgered** allocations, in bytes. It resolves
once, with this precedence (`ferric-core/src/memory.rs::resolve_budget_bytes`):

| Order | Source |
|---|---|
| 1 | the explicit value: `[memory] budget_gb` or a keyword argument |
| 2 | `FERRIC_MEM_BUDGET_GB` |
| 3 | the legacy `FERRIC_OOC_BUDGET_GB` and `FERRIC_ERI3_BUDGET_GB` (the smaller wins) |
| 4 | $0.8\times$ the available memory (the cgroup limit and `MemAvailable` on Linux) |
| 5 | 2 GiB, with a one-time warning, when detection fails |

In step 4, the available memory is the smaller of the process's cgroup limit
and `MemAvailable`, and the factor 0.8 leaves headroom. It is read once per
process.

### What free memory may decide

Free memory differs from run to run, so it decides only whether a job is
admitted and where a tensor lives, and every storage tier gives the same bits.
A choice that can move a digit (the integral route, a precision, a subspace
size, the length of a summation block) is made from the problem shape and the
**numeric budget** (`ferric-core/src/memory.rs::resolve_numeric_budget`):
sources 1 to 3 of the table, else one fixed figure, `NOMINAL_BUDGET_BYTES`,
which is 8 GiB.

When the numeric choice does not fit the memory that is free, the run first
moves the tensor to disk or recomputes it. Only where that is impossible does
it take a smaller choice, and then it prints a warning and records it in the
certificate. The record names what was short. With a set budget that the rest of
the run has partly used, the budget was too small, and every run at that budget
makes the same choice. With no budget set, or in a process that shares its
memory with other calls, the choice was changed by live memory and may differ
next time. Where the scratch disk had no room, the record says that. A machine with much more memory than 8 GiB therefore needs
`budget_gb` to reach the routes that memory allows; a machine with less should
set a figure it holds.

Long sums are cut into blocks of a fixed length at fixed positions
(`ferric-core/src/memory/plan.rs::SumBlocks`). The budget sets how many blocks
are in memory at once, not where they are cut, so budgets that hold at least
one block give the same bits.

### Tensors on disk

A tensor that does not fit the budget need not refuse the job. It can be in
memory, on disk in an unlinked scratch file (random row access), streamed from
disk (read ahead, panel by panel), or streamed recomputed: not stored at all,
and regenerated panel by panel each time it is read. Two keys control it:

| Setting | Default | `[memory]` key | Python | Environment |
|---|---|---|---|---|
| Where movable tensors live | `auto` | `storage = "auto"`, `"memory"`, `"disk"` or `"recompute"` | `ferric.set_storage(storage=)` | `FERRIC_STORAGE` |
| Scratch directory | `$TMPDIR`, else `/tmp` | `scratch_dir = "/path"` | `ferric.set_storage(scratch_dir=)` | `FERRIC_SCRATCH_DIR` |

As for `budget_gb`, the explicit setting beats the environment, which beats the
default. `auto` moves tensors to disk only when the plan does not fit, and recomputes
the ones a method can regenerate when the scratch directory has no room;
`memory` never uses disk and refuses instead; `disk` moves every movable
tensor (the setting the tests use); `recompute` regenerates every recomputable
tensor and puts the other movable ones on disk. An unknown `storage` value, or a `scratch_dir` that does not
exist or is not a directory, is an error at start-up.

All four modes give identical bits. Every panel width and every summation
order is a function of the problem shape and the numeric budget only, never of the
tier or the thread count, and the tests compare disk against memory with
`f64::to_bits`.

A write to scratch keeps the partition from filling: it leaves free the larger
of 2 GB and 2% of the free space. A tensor that would eat into that margin is
refused before anything is written, with a message of this form:

```text
needs 12.40 GB of scratch disk in /tmp but only 13.10 GB is free there (a 2.00 GB margin
is kept so the write cannot fill the partition). Remedies: raise [memory] budget_gb /
FERRIC_MEM_BUDGET_GB so it stays in memory, or point scratch at a larger disk
([memory] scratch_dir / FERRIC_SCRATCH_DIR).
```

### One pool for the whole process

A ceiling alone is not enough. Suppose the budget is 4.72 GiB and two
allocations each check "do I fit in 4.72 GiB?". Each answer is yes, and the
process holds the sum. The module documentation of
`ferric-core/src/memory/pool.rs` records this case: a 27-atom def2-SVP B3LYP
RI-JK single point where the density-fitting tensor and the grid AO cache
each passed that check, and the process was killed at 6.04 GiB resident.

The CLI therefore installs one process-wide `MemoryPool` of the budget's
size. A large, size-dependent allocation reserves its bytes from the pool
before it allocates, and releases them when it is done. Two allocations alive
at once cannot each claim the whole budget: whichever asks second sees only
what the first left.

The reservation is one atomic compare-and-swap loop, in
`ferric-core/src/memory/pool.rs::MemoryPool::reserve`. The excerpt is the core of the
private `reserve_once` it calls, with the source comments, a lint attribute
and the error text removed:

<!-- excerpt: ferric-core/src/memory/pool.rs::MemoryPool::reserve_once -->
```rust
let outcome =
    self.inner
        .outstanding                                   // bytes currently reserved
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
            let next = cur.saturating_add(bytes);
            (next <= cap).then_some(next)              // commit only if it fits
        });
match outcome {
    Ok(prev) => Ok(self.debited(label, bytes, prev, false)), // peak, label, guard
    Err(cur) => Err(FerricError::MemoryExhausted(format!(
        // ... label, request, free bytes, shortfall, occupancy
    ))),
}
```

`fetch_update` retries if another thread changed `outstanding` in between,
so two rayon workers that each fit alone cannot both commit past the ceiling.
The returned `Reservation` credits the bytes back when it is dropped, which
lets a transient buffer inside an SCF iteration give its bytes back every
iteration.

What a request that does not fit does depends on the allocation:

| Allocation | If it does not fit |
|---|---|
| a tensor with a fallback (spill to disk, recompute, a packed layout) | takes the fallback, slower |
| a dense path with none | `check_alloc` refuses it before allocating, with a message naming the size and the budget |

The budget is not the process memory. Basis-sized matrices, integral engines
and per-thread scratch are not charged, so the resident size can exceed
`budget_gb`. The user guide's "sharp bits" page has the measured example.

**Budget-derived widths and results.** Where a block width comes from the
budget, the width can set the order of a floating-point sum. At an ample
budget the width is a constant. Two runs at different budgets can then differ
in the last digits, and two runs at one budget are bit-identical (section
@sec:closed-shell-ri-mp2 gives the RI-MP2 case).

## Known limits

Checked 2026-12-06.

- A Rust library caller that opens no `PoolScope` has no pool, so each check
  there compares its own allocation with the whole budget. The Python entry
  points each open a scoped pool for the call.
- `OPENBLAS_NUM_THREADS` above 1 is honored and oversubscribes rayon regions,
  except on Windows, where the count stays 1.

## Sources

| Source | Used for |
|---|---|
| `crates/ferric-core/src/blas_threads.rs` module documentation and code | sections @sec:determinism-and-memory-blas-thread-counts and the stack size |
| `crates/ferric-core/src/memory.rs`, `crates/ferric-core/src/memory/pool.rs` | section @sec:determinism-and-memory-memory-budget |
| `site/src/reference/architecture.md`, "Cross-cutting conventions" | the statements on determinism and the pool |
| `site/src/reference/input.md`, `[memory]` and `[parallel]` | the precedence tables |
| `site/src/using/sharp-bits.md` | what the budget does not cap |

Changes from the sources: the order of precedence is given as one table per
setting.
