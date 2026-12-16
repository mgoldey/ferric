# SCF memory at C40H82 wB97X/def2-SVP (rsh_sr_exchange="link")

Why `ferric.run_dft(mol, def2-svp, "HYB_GGA_XC_WB97X", rsh_sr_exchange="link",
screening="csb")` on C40H82 (970 AOs, 4476 def2-universal-jkfit functions) was
OOM-killed on the 15 GB box, measured on C8-C24 and extrapolated. C40 was not
run: the box is shared.

## How it was measured

- `memprobe.py N [--budget GB] [--variant V]`: one `run_dft` with a thread
  sampling, every 50 ms, `/proc/self/status` VmRSS, ferric's process memory
  pool (`ferric.ferric._memory_pool_state()`: outstanding bytes and the
  per-label occupancy report, i.e. which allocation holds what), and the
  process's memory cgroup (`usage`, `rss`, `dirty`, `writeback`). stderr is
  captured with timestamps (`FERRIC_OOC_TRACE=1` for the 3-index tier
  decisions). It aborts itself before the host or the cgroup runs out.
- `run_sweep.sh` / `run_sweep_trace.sh VARIANT "N..." "BUDGET..."`: the sweep
  (OPENBLAS/RAYON/OMP threads = 1); one JSON line per run in `sweep.jsonl`,
  full traces in `traces/`, stderr in `logs/`.
- `fit.py VARIANT BUDGET`: per pool label, the largest reservation per chain,
  fitted to `a * nbf^p` (last three points) and extrapolated to nbf 970;
  `occ.py TRACE`, `showtrace.py TRACE` print one run's phases.
- `repeat.py N --budget GB --calls K`: K `run_dft` calls in one process (the
  `prototypes/pao_df/lr_aux_scf.py` loop shape).
- Wheel: the shared `fer_aux` build (not modified). Fix branch built and tested
  with cargo only.

## Sizes

| chain | nbf | naux (jkfit) | LR raw (P\|mn) unpacked f64 | LR band packed f64 | packed f32 |
|---|---|---|---|---|---|
| C8  | 202 |  924 |  0.30 GB |  0.15 GB | 0.08 GB |
| C12 | 298 | 1368 |  0.97 |  0.49 | 0.24 |
| C16 | 394 | 1812 |  2.25 |  1.13 | 0.56 |
| C20 | 490 | 2256 |  4.33 |  2.17 | 1.09 |
| C24 | 586 | 2700 |  7.42 |  3.72 | 1.86 |
| C40 | 970 | 4476 | 33.69 | 16.86 | 8.43 |

## Per-phase memory (pool labels, GB; budget ample = 4 GB or auto)

The pool's reservations equal the closed forms to the MB, so the C40 column
for the DF tensors is arithmetic, not a fit.

| phase (pool label) | C8 | C12 | C16 | C20 | C24 | growth | C40 |
|---|---|---|---|---|---|---|---|
| LR erf raw (P\|mn), set-up only ("DF 3-index (P\|mn) in-core") | 0.30 | 0.97 | 2.25 | recomputed | 3.72 packed | nbf^3.0 | **33.7** (16.9 packed) |
| LR erf dressed band, whole SCF ("dressed B[P,mn] packed") | 0.15 | 0.49 | 1.13 | 2.17 | spilled | nbf^3.0 | **16.9** (f32 8.4) |
| XC grid AO cache ("KS-DFT grid AO cache") | 0.45 | 0.75 | 1.04 | 1.34 | 1.67 | nbf^1.2 | 3.0 |
| RI-J tensor, f32 pair-screened | 0.06 | 0.16 | 0.31 | 0.50 | 0.73 | nbf^2.2 | 2.2 |
| DF-K reduction band (per K build, transient) | 0.54 | 0.54 | 0.54 | 0.28 | 0.54 | <= budget/4 | 0.5 |
| LinK SR buffers, CSB bounds, DIIS (8 x F and error, 1 thread): no pool label; in the ~0.15 GB RSS-pool gap | - | - | - | - | - | nbf^2 | ~0.2 (estimate) |
| **peak RSS** | 0.77 | 1.58 | 3.54 | 4.44 | 4.26 | | wants ~51 at set-up, ~23 in the SCF |

C8-C16 columns: unset budget and `memory_budget_gb=4` gave identical
reservations. C20 and C24: `memory_budget_gb=4`, where the LR tensor no longer
fits (C20: raw recomputed in one dress-first stream, band in core; C24: raw
held packed, band spilled to disk and re-read every iteration, 775 s against
520 s for C20). The unset budget was not run past C16: it would have planned
against ~10 GB of a cgroup other jobs share.

- Set-up peak = LR raw + LR band held together while dressing (C16: 2.25 +
  1.13 = 3.39 GB pool, 3.54 GB RSS at t = 22 s); then raw is dropped and the
  SCF holds band + AO cache + RI-J + the K reduction band.
- Turning features off at C16, 4 GB (`traces/c16_*_4.json`): PBE 1.46 GB peak
  (AO cache + RI-J only); PBE0 2.66 (pair-major RI-JK 1.22 + AO cache);
  wB97X fitted SR+LR 3.97 (two bands, 2.26 GB); `link` 3.54; `link` + small
  grid (40/110) 3.54 (AO cache 1.04 -> 0.63 GB, but the peak is the LR
  set-up); `link` + `ri_k_precision="f32"` 2.99 (band 0.56 GB, energy within
  1e-8 Eh).
- **Dominant allocation: the long-range erf DF-K tensor** (raw 33.7 GB during
  set-up, dressed band 16.9 GB for the whole SCF at C40). Everything else at
  C40 is ~6 GB together. LinK buffers, DIIS and per-thread copies are noise at
  1 thread.

## Is `memory_budget_gb` honoured?

Yes, on this path. Every large allocation is a pool reservation, and when a
budget is short the code changes tier instead of overrunning: the LR raw is
recomputed in a dress-first stream (C20, 4 GB) or spilled (C16/C20, 1-2 GB),
the band spills, and the XC grid switches to recomputing its AO blocks.

| run | budget (GiB = GB) | pool peak | peak RSS |
|---|---|---|---|
| C12 | 1 (1.074) | 1.00 | 1.09 |
| C16 | 1 (1.074) | 1.00 | 1.05 |
| C20 | 1 (1.074) | 1.07 | 1.23 |
| C16 | 2 (2.147) | 2.10 | 1.94 |
| C20 | 2 (2.147) | 2.02 | 2.13 |
| C20 | 4 (4.295) | 4.29 | 4.44 |
| C24 | 4 (4.295) | 3.75 | 4.26 |

RSS exceeds the pool by ~0.15 GB (interpreter, libraries, small buffers), flat
in N, except while a spilled band is dressed (C24: 0.54 GB, below). C24 at 1
and 2 GB could not run: the spill partition had 4 GB free. Exceptions found:

1. **Freed heap outlives a call** (fixed on the branch below). glibc keeps
   freed sub-mmap-threshold blocks (AO batches, per-build scratch) in its
   arenas; nothing trims them when the budget is explicit. `repeat.py 12
   --budget 4 --calls 3`: RSS 0.76 GB after each call with nothing reserved,
   peak 1.54 GB on call 1 and 2.20 GB on calls 2 and 3. A loop over fitting
   bases at C40 would carry GBs from one call into the next.
2. The spill tier's double-buffered build is not a reservation (it is sized
   to the budget by construction, so it stays inside it, but beside other
   reservations it is not netted out). Harmless on this path, where it runs
   first.
3. The MINAO free-atom guess SCFs resolve their own (auto) budget, not the
   caller's (`[OOC build] ... nao=14 ... budget=11.45GB` with
   `memory_budget_gb=4`). Tiny tensors, so harmless.
4. The spilled-band dressing scratch (unpacked Q block, GEMM contribution,
   metric, accumulator) is planned but not reserved: C24 at 4 GB, RSS 4.26 GB
   with 3.72 GB reserved, and ferric's own warning "memory plan [DF dressing
   (spilled)]: peak 4.447 GB of 4.295 GB budget". Its plan for the SCF
   read-back also counts the raw tensor as resident (4.755 GB) after it was
   dropped, so that warning over-reports.
5. `df_j_aux=""` runs a DF pre-stage first and leaves 1.4 GB of free heap
   resident into the main SCF (C16: RSS 4.79 GB vs 3.39 GB pool, over the
   4.29 GB budget). Same cause as 1, within one call.

## Is the default derived from available RAM? Yes, and that is the bug

Unset, the budget is `0.8 x min(cgroup limit, MemAvailable)`, resolved when
the call starts. On this box every tool process (the other job, these probes,
cargo) runs in ONE cgroup-v1 memory cgroup with a 14.34 GB limit, and:

- the v1 branch of `detect_cgroup_limit_bytes` returned the **static**
  `memory.limit_in_bytes`; it never subtracted what the cgroup's other
  processes hold. The v2 branch already did that.
- host `MemAvailable` does not know about the cgroup either. Measured pool
  capacities on unset budgets: 11.47 GB (= 0.8 x 14.34, C12 run), 8.75 GB
  (C16 run); a probe at one moment read 10.73 GB while the cgroup's real room
  was 6.45 GB (limit 14.34 - usage 10.59 + inactive file 2.68).
- `dmesg` on this box holds three OOM kills, all `CONSTRAINT_MEMCG` in the
  tool cgroup, of python processes with anon RSS 8.1, 7.0 and 5.2 GB: the
  cgroup ran out, not the machine.

So the C40 run did what it was told: it planned for ~10-11 GB (its auto
budget), filled it (it wants 51 GB at set-up, 23 GB in the SCF), and with the
other job's 2-3 GB the cgroup crossed 14.34 GB. (Spill writes evict their own
page cache, `drop_page_cache`, so the spill files are not what filled it.)

## The fix: branch `fix/scf-memory-budget` (pushed, no PR)

Two commits on origin/main, ferric-core only, each with a test
(`cargo test -p ferric-core`, `cargo clippy -p ferric-core --all-targets
--locked -- -D warnings`, `cargo fmt --check` clean):

1. `fix(core): auto memory budget nets out other processes under a cgroup-v1
   limit` -- `cgroup_v1_room_at` walks the process's v1 memory cgroup and its
   ancestors like the v2 walk: room = limit - (usage - total_inactive_file -
   own RSS), tightest level wins. On this box: auto budget 10.73 GB before,
   5.16 GB after, at the same moment. Test:
   `cgroup_v1_room_is_the_tightest_level_net_of_other_processes` (synthetic
   tree). An explicit `memory_budget_gb` is not capped by it: on a shared
   box, pass one no larger than the cgroup's room.
2. `fix(core): hand the freed heap back when a Python entry point's pool scope
   closes` -- `PoolScope::drop` calls `malloc_trim(0)` when the outermost scope
   that installed the pool closes (~50 ms per GB). Test:
   `tests/release_free_heap.rs::closing_the_outermost_pool_scope_releases_the_freed_heap`.

## What C40 needs after the fix (proposals, not implemented)

With the fix the run gets a budget it can actually have (~5-6 GB here), and
then the LR tensor has to go to disk: raw 16.9 GB + band 16.9 GB of spill, on
a partition with **4 GB free** today (C24 at 1-2 GB already refused:
"3-index disk spill needs 3.72 GB in /tmp but only 4.21 GB is free"). So C40
on this box also needs one of:

- **A smaller LR fitting basis** (the `prototypes/lr_family` omega family):
  m0 (1610 fns) band 6.1 GB f64 / 3.0 GB f32, m1 (2578) 9.7 / 4.9 GB. With
  `ri_k_precision="f32"` that is the step that makes C40 fit in core.
- **Dress-first for the RSH LR fitter whenever raw would not be held**, not
  only when raw fits in memory alone. `dress_first_wanted` returns false when
  raw has no memory tier, so at C40 the raw tensor is spilled (16.9 GB written,
  then re-read per dressing pass) even when the band plus a 128-row stream
  fits; for the LR-only fitter (no RI-J sharing raw) recomputing raw once is
  never worse and needs no disk. With an f32 band (8.4 GB) and a ~10 GB budget
  that would keep C40 entirely in memory.
- An explicit `memory_budget_gb` and `TMPDIR` on a partition with room, if the
  spill is acceptable (every SCF iteration then re-reads the 16.9 GB band).

## Files

- `memprobe.py`, `run_sweep.sh`, `run_sweep_trace.sh`, `fit.py`, `occ.py`,
  `showtrace.py`, `repeat.py`
- `sweep.jsonl` (one summary per run), `traces/*.json`, `logs/*.log`,
  `logs/repeat_c12_4.log`
