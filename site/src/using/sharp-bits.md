# Sharp bits

Behaviour that differs from what you might expect. This page follows the pattern of JAX's "Sharp Bits": each
entry says what surprises people, why ferric does it that way, and what to do.

## Two BLAS thread counts: parallel regions and serial sections

**What happens:** ferric runs OpenBLAS at two different thread counts.
Inside parallel regions (integrals, J/K builds, the XC grid, frequency
quadrature) rayon owns the cores and OpenBLAS runs at 1 thread, unless
`OPENBLAS_NUM_THREADS` is set. Serial sections (the Fock diagonalization and
DIIS commutator every SCF iteration, the orthogonalizer, density GEMMs, other
dense linear algebra between parallel regions) run OpenBLAS at the
`[parallel] blas_threads` count, which defaults to the rayon thread count
(`RAYON_NUM_THREADS`, default every logical CPU). Python sets it with
`ferric.set_blas_threads(n)`; `FERRIC_BLAS_THREADS` sets it from the
environment.

**Why:** a serial section would otherwise leave every core but one idle. At
def2-SVP the per-iteration diagonalization and commutator were half of a PBE
SCF on a 64-carbon alkane before they were threaded.

Two effects beyond speed:

- Results depend on the serial thread count at the last bits. OpenBLAS splits
  a matrix product or a diagonalization by thread count and does not promise
  that two splits round alike, so two runs with different
  `RAYON_NUM_THREADS` (or `blas_threads`) typically differ by about 1e-13 Ha.
  That is a typical size, not a bound: an iterative solver can stop one
  iteration sooner or later, within its own threshold. Set
  `[parallel] blas_threads = 1` to remove this: every BLAS call then runs on
  one thread, and ferric's tests compare results bit for bit across thread
  counts. The guarantee is for one machine and one build. OpenBLAS picks its
  kernels by CPU model, so another CPU or another OpenBLAS can still change the
  last bits. The thread count never changes whether a job is refused, nor its
  method, precision or block sizes.
- `OPENBLAS_NUM_THREADS` above 1 makes every parallel region run rayon
  threads × BLAS threads. Once that exceeds the physical cores a job can slow
  by orders of magnitude (measured on benzene RI-JK RHF: 31 s at 1, timed out
  at 1800 s at 12). It does not crash: the thread stacks ferric sets are large
  enough for threaded LAPACK, LU included, on any thread.

**Do:** leave `OPENBLAS_NUM_THREADS` unset and set the machine's thread count
with `RAYON_NUM_THREADS` (the physical core count is usually best). For
throughput across many molecules, run many single-threaded processes
(`RAYON_NUM_THREADS=1`, which also gives one serial BLAS thread).

## `converged` is a flag, and it does not mean "ground state"

**What happens:** `run_rhf`, `run_uhf` and `run_rohf` return a result object
even when they hit `max_iter`; they do not raise. (`run_dft`, `run_ksdft` and the
correlated drivers behave differently: they raise if their reference SCF does
not converge.)

**Why:** a non-converged state is still useful for diagnosis, and raising would
discard it.

**Do:** check `result.converged` in Python, or `converged  = true` in CLI
output, before using any number, and treat `False` as "no result". `True` means
the SCF reached *a* stationary point, not necessarily the lowest one; open-shell
molecules especially can land on an excited solution. Comparing UHF with ROHF, or
a different starting guess, is a cheap check. See
[Python bindings](./python.md#check-converged-and-know-what-it-means).

## `energy_conv` is a sanity bound, not a target

**What happens:** setting `[scf] energy_conv` very tight (say `1e-10`) can make
an SCF run tens of iterations past a settled density, or never converge.

**Why:** convergence is driven by the density criterion (`density_conv`). The
energy change between iterations has a noise floor, and a tight energy bound can
sit below it, so it is met only by chance. For a closed-shell run with exact J
and K the floor comes from the incremental Fock update and its integral
screening (`integral_thresh`). ferric estimates it as
`0.0125 * integral_thresh * nbf^2.25 + 0.5 * eps * |E| * sqrt(nbf)` Ha. The
estimate against the measured RMS of the energy change once the density has
settled:

| system | nbf | estimated floor | measured RMS |
|---|---|---|---|
| water / cc-pVDZ | 24 | 1.6e-11 | 4.5e-12 |
| benzene / cc-pVDZ | 114 | 5.3e-10 | 1.4e-10 |
| alkane C48 / STO-3G | 338 | 6.1e-9 | 2.2e-9 |
| 71-atom drug-like molecule / STO-3G | 239 | 2.8e-9 | 1.9e-9 to 2.7e-9 |

The estimate is good to a factor of a few and errs high for large systems; it
was fitted on systems up to about 340 basis functions, and beyond that it is an
extrapolation. With density-fitted J (and in the open-shell solvers, which
rebuild J and K every iteration) only rounding remains, about
`0.5 * eps * |E| * sqrt(nbf)`: measured 3e-13 for benzene/cc-pVDZ with RI-JK and
1.3e-12 for alkane C20/6-31G with RI-JK. The CLI default is loose
(`1e-3`) by design.

**What ferric tells you:** when you set `energy_conv` below 0.3 times the
estimated floor, the CLI prints `warning: [scf] energy_conv ... is below the
estimated noise floor of dE ...` to stderr and the Python `run_rhf`, `run_uhf`
and `run_rohf` emit a `RuntimeWarning`, once, before the SCF starts. A default
`energy_conv` is never warned about. Nothing else changes: the threshold is not
clamped and the SCF stops exactly where it otherwise would. A run that ends
without converging on the `dE` criterion alone repeats the statement in
`RhfResult.convergence_summary`. No estimate is made for functionals (grid
noise), the LinK and COSX exchange builders, PCM / COSMO, polarizable embedding
or non-default `screening`: those runs get no warning, which is not a statement
that the tolerance is reachable. The `|E|` in the rounding term is estimated
from the nuclear charges (ECP cores removed, about 5 % for all-electron
molecules, 3.7x high for an iodine ECP case); the point-charge or field energy
of an embedding is not included.

A symptom of the same floor: with a large point-charge field (`point_charges=` on `run_rhf`'s closed-shell direct-J/K path) the number of SCF iterations can differ between two orderings of the same charges, because a change of a few ulps in the one-electron potential decides which iteration the `dE` test happens to pass. On rc7 a 6458-charge field took 64 iterations nearest-first and 111 in file order at `energy_conv=1e-10`. The potential itself changes only by roundoff (3e-15 to 1e-14 relative) and the converged energy by about 1e-12 Ha. ferric turns the incremental update off when `energy_conv < 1e4 * integral_thresh` or `density_conv < 1e3 * integral_thresh` (1e-8 and 1e-9 at the default `integral_thresh`), where all measured orders took 20 iterations; at the default `energy_conv` and `density_conv` every measured order took the same number (15 iterations on the field and orders tried; the tests do not assert iteration counts, so this is a measurement, not a guarantee for other fields). `run_uhf` and `run_rohf` use a separate open-shell incremental path and `run_dft`'s default RI-J does not use the direct incremental path: for those the order changes the potential by roundoff too, but iteration counts were not measured. ferric does not reorder the charges.

**Do:** tighten `density_conv`, not `energy_conv`.

## An energy is exact, an optimization is density-fitted

**What happens:** the last energy of a DFT or MP2-family optimization differs
from an energy run at the same geometry, by more for a larger molecule.

**Why:** an energy builds the SCF's J and K from exact four-centre integrals.
Optimizations, frequencies and MD with a functional, and the optimizations and
frequencies of the MP2 family, fit them (RI-JK) unless you say otherwise. The
difference is the fitting error: at PBE/STO-3G it is 0.28 kcal/mol for water,
1.16 for benzene and 9.5 for a 71-atom drug molecule. The CLI's run log says
when a run takes the fitted default, and the certificate lists the fits.

**Do:**

- Take the energies you compare from energy runs, all exact or all fitted.
- To fit an energy too, name `df_j_aux="def2-universal-jkfit"` and
  `df_k_aux="def2-universal-jkfit"` (MP2 family: `[scf] jk = "rijk"`, Python
  `scf_jk="rijk"`).
- To make an optimization exact, set both keys to `""` (MP2 family:
  `jk = "exact"`). `"exact"`, `"none"`, `"off"` and `"conventional"` mean the
  same as `""`.
- To compare with another code, match its fitting: PySCF's `density_fit()` and
  ORCA's default are fitted; PySCF without it and ORCA's `NORI` are exact.

## Units differ by interface and by accessor

| Quantity | Where | Unit |
|---|---|---|
| Molecule geometry input (`from_xyz`, `from_xyz_string`, `.xyz` files) | Python, CLI | Ångström |
| Coordinates inside the Rust library | Rust | Bohr |
| Attenuation ω: `[mp2] omega` (`att-rimp2`, `rs-mp2-rpa`), `[mp2] mp2v_omega` (`mp2-v`); `terf_omega=` of `run_rs_mp2_rpa`, `att_omega=` of `run_rimp2`, and `gdf_omega=` of the periodic drivers | CLI TOML, Python | Å⁻¹ |
| Double-hybrid ω: `[dft] omega` (`wb97x-l-v`) | CLI TOML | Bohr⁻¹ |
| `omega_ang=`, `omega_bohr=` of every `run_*` driver with an ω | Python | Å⁻¹, Bohr⁻¹ |
| `omega=` of the same drivers (kept for old scripts; it warns and names the unit) | Python | Å⁻¹, except `run_double_hybrid`: Bohr⁻¹ |
| `tune_omega` (bracket and result); `omega=` of `compute_eri3_mo` and `compute_metric_2c` | Python | Bohr⁻¹ |
| Range-separation ω | Rust configs | Bohr⁻¹ |
| `QmmmSystem(...)` coordinates | Python | Ångström |
| `QmmmSystem.point_charges()` | Python | Bohr |
| `QmmmSystem.link_atom_positions()` | Python | Ångström |
| Energies | everywhere | Hartree |

**Do:** check the docstring of any coordinate accessor before converting it.
Converting both QM/MM accessors "to be safe" makes one of them wrong by a
factor of 1.89.

## Energies take a `BasisSet`; geometry changes take a basis *name*

**What happens:** `run_rhf(mol, ferric.BasisSet.bundled("sto-3g"))` works, but
`run_optimize` wants the string `"sto-3g"`.

**Why:** entry points that move atoms (optimization, frequencies, saddle search)
build the basis themselves for each geometry, so they take its name.

**Do:** check the signature in [Python bindings](./python.md).

## Not everything is on the CLI

The CLI runs the `method.kind`s in the
[capability matrix](../reference/validation.md#cli-methodkind-matrix), with `task` = `energy`,
`optimize` or `frequencies`. It also has `[qmmm]`, `[cosmo]`, `[pcm]`,
`[external_potential]`, `[scf] stability_descent`, `[mp2] att_operator` and
`[dft] grid_prune`. These capabilities are Python-only:

| Capability | Python | What the CLI has instead |
|---|---|---|
| Transition-state search, IRC | `run_saddle`, `run_irc` | no `task` for either |
| QM/MM MM forces, full-system gradient and optimization, smeared charges, Thole polarization gradients, an MM force field | `run_qmmm`, `run_optimize_qmmm`, `QmmmSystem`, `MmTopology` | `[qmmm]` embeds the QM region in fixed point charges from a PQR file, with link atoms and boundary schemes; `polarizabilities_angstrom3` adds Thole polarizable sites to `task = "energy"` on `rhf`, `uhf` and `ksdft` |
| Electron-transfer couplings | `cdft_coupling` | nothing (`run_cdft` itself is `[cdft]`, `task = "energy"`) |

## Examples need the repository

`examples/*.toml` point at molecules under `testdata/`. Neither ships in the
wheel. Clone the repository and run
from its root; see [Installation](./installation.md#what-the-wheel-does-not-contain).

## Precision and approximation do not follow size or memory

RI-J and RI-K tensors are f64 unless you name f32 (`[scf] ri_j_precision`,
`ri_k_precision`, `[precision] mixed_kernels`), for a small molecule and a large
one, with much memory or little. A tensor that does not fit is spilled,
recomputed or replaced by Split-RI-J at the same precision and with the same
integrals left out; the run gets slower,
not different. Four-centre J and K (`eri = "auto"`) and the CASSCF integrals
(`integrals = "auto"`) are held in memory when they fit and computed directly
when they do not, with the same energy to rounding. A written
`[scf] integral_thresh` is kept as it is, and then the two differ by its error. One exception is the starting guess: when memory is very short a
guess stage can be dropped, with a warning, and an SCF that has several solutions
can then reach another one (see [below](#memory-budget_gb-does-not-cap-the-whole-process)). Energies of pure functionals moved by about 1e-7 Ha per atom when
f64 became the default for them too (December 2026); `ri_j_precision = "f32"`
gives the old numbers.

## `[memory] budget_gb` does not cap the whole process

**What happens:** a job's resident memory can exceed `budget_gb`, and a job
whose budget is too small usually still runs, slower, rather than failing.
Benzene PBE/def2-SVP with `budget_gb = 0.002` finishes with the same SCF
iterations, a peak RSS of 157 MB, and 11.2 s of wall time instead of 3.5 s.

**Why:** the CLI turns `budget_gb` (or, when unset, 0.8 × available RAM) into
one process-wide ledger. The large, size-dependent allocations reserve their
bytes from it before allocating: three-index RI tensors, the DFT grid's AO
cache, MO-transformed RI blocks, and the large tensors of the MP2, RPA, GW
and CC methods. Two such allocations alive at the same time therefore cannot
each claim the whole budget. Nothing else is charged: basis-sized matrices
(Fock, density, DIIS history), integral engines, BLAS and per-thread scratch,
allocator overhead. The spilled RI-JK path sizes its dressing and DF-K read-back
widths to the budget. Below a floor of about 200 aux rows for the dressing (raw
stream, one unpacked block and one GEMM result) and two DF-K chunks for the
read-back, a budget overshoots, with a warning naming the phase. The read-back is
sized for 8 workers; a run with more can overshoot by the extra per-worker
scratch, and says so.

When a charged allocation does not fit, the result depends on the allocation:

- The SCF's three-index tensor is stored whole when `n_aux × n_bf² × 8` bytes
  fit. When only the symmetric half (`n_aux × n_bf(n_bf+1)/2 × 8` bytes, plus
  64 unpacked aux rows of scratch) fits, it is kept in memory as that packed triangle
  and the RI-J build reads the packed rows directly. When even that does not
  fit, it is either spilled to a file in `$TMPDIR` (`/tmp` by default) and
  reread on every iteration, or recomputed on every iteration without
  writing anything. `auto` chooses between those two from a rate measured on
  the machine; `[scf] jk_storage` forces `memory`, `disk` or `direct`.
  Holding the K dressing to a small budget takes several passes over the raw
  tensor, and a run making many says so when a pass costs IO or integrals. The
  dressing and K are designed to be bitwise the same spilled or in core, and tests
  confirm that at `OPENBLAS_NUM_THREADS=1` on one OpenBLAS kernel (Haswell).
  Threaded BLAS moves bits, and other kernels are untested. J is a separate
  matter: which storage raw gets can follow the shared ledger, so J can differ by
  a few ulp between runs that charge the ledger differently.
- A dressed tensor that fits the budget but not beside the resident raw tensor
  spills instead of stopping the job, unless `jk_storage = "memory"`.
- A DF-guess pre-stage that is refused memory runs again with its integrals
  recomputed, which gives the same starting density. If that is refused too, it
  is abandoned with a warning and the SCF starts from its usual guess. That changes iterations and can select a
  different SCF solution, a larger effect than any bit-level one. An explicit
  `jk_storage = "memory"` that does not fit, and any memory failure under MPI, stop
  the job instead. A spill directory that is full also stops it, and
  `df_increments` has no fallback.
- The DFT grid AO cache is recomputed at every Fock build instead of stored.
  The energy is bit-identical. Under an explicit budget, XC takes its memory after
  the RI-J/K tensors, so it never pushes them out. An auto-detected budget first
  gives up 0.8 of the AO blocks XC expects to keep, so the raw tensor can drop to a
  packed or spilled tier while XC stays resident. If what is left cannot hold its per-build working
  set either, that set runs uncharged, a warning gives its size, and the run log
  records it. The job can exceed its budget by more than that figure, because
  other scratch is not charged either: danuglipron/def2-SVP warned of 0.46 GB and
  peaked 0.92 GB over a 15.3 GB budget. The working set scales with the thread
  count. The VV10 NLC cache has no fallback and is charged before RI-J/K, so a
  budget that cannot hold it alone stops the job before any integrals are built.
  It also leaves the MINAO guess's free-atom solves less room. If one runs out, that
  element's block of the guess is left zero, so the SCF starts from a partial MINAO
  guess rather than from hcore. If that was every element in the molecule, the density
  is zero and the first Fock matrix is hcore. A warning names the element and says
  which, the run log records it,
  and the SCF may take more iterations. Very near that limit, repeat runs of one
  input have differed in whether this happens. `jk_storage = "memory"` with a VV10 functional is held to the
  budget less the cache, so it refuses budgets that cannot hold the cache and the tensors together.
- An allocation with no fallback stops the job with an error naming it. For
  some methods this check comes after the SCF. Benzene RI-MP2/def2-SVP with
  `budget_gb = 0.001` completes the SCF, then exits with
  `RI-MP2 MO-side blocks ... requires 0.01 GB; budget is 0.00 GB`.

Some stages print a warning when resident memory passes 110% of the budget.
The warning never stops the run.

From Python, each call installs the same ledger for its duration, with
`memory_budget_gb=` (or the environment / auto-detected budget) as its
capacity, and removes it on return. Calls that overlap, a nested call from a
`fock_hook` or a call from another thread, share the first call's ledger. Two
checks also subtract the process's current RSS and allow 90% of the remainder:
the KS-DFT grid AO cache (store or recompute) and the UKS Newton/TRAH
f<sub>xc</sub> kernel's second grid cache. The f<sub>xc</sub> check subtracts
RSS in the CLI too. Arrays a call returns to Python are numpy's and are not
charged once the call returns.

**Do:** leave room below the machine's real limit for the uncharged part. On
a shared machine, also cap the process externally so a runaway job dies in
its own cgroup, for example with `scripts/ferric-limited -- ferric input.toml`
(defaults `MemoryMax=12G`, `MemoryHigh=10G`, no swap) or
`systemd-run --user --scope -p MemoryMax=12G -- ferric input.toml`.

## GPU offload is opt-in and may not help

The CUDA backend is not in the PyPI wheel; it needs a source build with the `gpu` feature (see [GPU (CUDA)](installation.md#gpu-cuda)), and even then it is off by default (`FERRIC_GPU=auto` or `[gpu] mode` turns it on). Consumer GeForce cards run FP64 at 1/32 of their FP32 rate or less, so offloading f64 contractions may be slower than the CPU once transfer time is counted; whether it helps depends on the card and the problem, and has to be measured on your own hardware.

The Kohn-Sham XC grid runs on the device only under `mode = "on"` (or `gpu = "on"` / `"mixed"`), never under `auto`: on a GTX 1080 with a 6-core host, a PBE/cc-pVDZ n-octane SCF loop took 1.9x as long with the device XC grid (whole run 4.83 s against 2.91 s, one run each; [measured timings](installation.md#measured-timings-gtx-1080)), so `auto` keeps it on the CPU rather than slowing every DFT run on a GPU box.

Device memory is a separate pool (`[gpu] memory_gb`); the host `[memory] budget_gb` is not reduced by it. A contraction that does not fit the device pool runs on the CPU and is counted, not refused. `FERRIC_GPU_TRACE=1` prints each fallback.

`[precision] mode = "mixed"` (or its deprecated alias `[gpu] precision = "mixed"`) changes the numbers as well as the speed: the audit line, `ferric.gpu_status()["precision"]` and each result's precision provenance record (`run_end.extra.precision` in the run log, `result.precision` in Python) say which precision a run used, and the per-kernel error map is on the [validation page](../reference/validation.md#mixed-precision-gpu-kernels). The one shipped mixed kernel is `rimp2-energy` (f32-resident `B_ov`; closed-shell and unrestricted RI-MP2 under the Coulomb, erfc and terfc operators); its measured energy errors are 3e-11 to 7e-9 Eh closed-shell Coulomb (total, with the OS and SS parts up to 5e-9 Eh each), 5e-10 to 1.4e-8 Eh unrestricted Coulomb (total, with the αα, ββ and αβ blocks up to 1.1e-8 Eh each) and 7e-11 to 6e-9 Eh for erfc and terfc on the systems listed there, graded as a measured error map, not Proven; a mixed run prints `precision mixed` in its `[ferric] gpu:` line, and its energies are not interchangeable with f64 results in a convergence or reference comparison. A tiny problem still pays the device upload when the mode is on, whatever the precision. `gpu = "mixed"` (or `[gpu] preset = "mixed"`) is `mode = "on"` plus `precision = "mixed"`, so it carries the same change in the numbers; a `mode` or `precision` setting that contradicts the preset is an error, not an override. A `mixed_kernels` list given next to a preset is kept as given instead of the preset's set (it may narrow it); a name this build does not ship is refused, and the opt-in `xc-vxc` and `dfk-occ` are admitted only when the list names them and `mode` resolves to `"on"` (so `gpu = "mixed"` with the list works, `auto-mixed` with it is an error).

## Implemented is not validated

A method listed on these pages exists and runs. How closely its numbers have
been checked against an independent reference differs a lot from method to
method. Look up the grade in [Capabilities and validation](../reference/validation.md)
before relying on a number.
