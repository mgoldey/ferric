# Run logs

Every ferric CLI run writes a machine-readable JSON Lines log, without being
asked.

The format is ferric's own; it is not QCSchema, and there is no QCSchema
exporter. Each record's `schema` field (currently `1`, on `run_start`) versions
this format.

```
$ ferric water-rhf.toml
[ferric] JSON run log: water-rhf.ferric.jsonl
...
```

## Why it is on by default

A result whose run left no artifact can't be checked, and stdout captures get
truncated. The run log keeps the record on disk whether or not anyone captured
stdout.

Opt out explicitly if you need to:

```toml
[output]
json = false          # no log
# json = "runs/a.jsonl"  # or put it somewhere specific
```

or from the command line:

```
ferric --no-json input.toml
ferric --json runs/benzene.jsonl input.toml
```

The default path is the input file's name with `.ferric.jsonl` in place of its
extension, written beside the input.

A log already at the path is never truncated. Running the same input again
(or restarting a killed job) moves the earlier log to `<path>.1`, then
`<path>.2`, and so on (a higher number is a more recent run), so the fixed
path always holds the newest run and every earlier record survives. Two
runs of one input started at the same time each get their own file. Remove
old logs yourself when you no longer need them.

A log never fails a calculation. If the path cannot be opened or the disk
fills, ferric warns once on stderr and the run continues.

## Format

One JSON object per line, written and flushed as it happens rather than
buffered to the end of the run, and synced to disk (`fsync`) when an SCF
converges and at `run_end`, so those records also survive a power loss or a
node crash. A job that is OOM-killed, hits a wall-clock limit, or is
Ctrl-C'd at iteration 90 of 100 leaves those 90 iterations on disk. Only the
final line may be truncated; everything before it parses.

```
jq -c 'select(.record=="scf_iter") | {iter, energy, dp_rms}' water-rhf.ferric.jsonl
```

Every record carries `record` (its type), `seq` (a gap-free counter, so a
missing record is detectable) and `t` (seconds since the run started).

### `run_start`

Written before any expensive work, so it survives a job killed in the first
iteration. Carries the ferric version, the git SHA the binary was built from
(`null` if the build had no checkout; a `-dirty` suffix means uncommitted
changes were compiled in), a UTC timestamp, the resolved config (including the
memory budget in effect, not the key as written; `ri_j_precision` as written
next to `ri_j_precision_resolved`, `ri_j_precision_source` and `ri_j_task`,
which say what an omitted value became and why) and the molecule.

### `scf_iter`

One per SCF iteration: `iter`, `energy`, `de`, `dp_rms`, `dp_max`, `err_max`,
and `grad_rms` where the solver forms one. `rung` says which ladder rung the
iteration belongs to. `method` is `rhf`/`uhf`/`rohf` or their KS counterparts
`rks`/`uks`/`roks`.

These are the quantities the solver already computes for its convergence
decision (see `scf_converged`); the log only reports them.

`dp_rms` and `dp_max` are `"inf"` on the first iteration of each SCF, before
there is a previous density to compare against. JSON has no infinity, so
non-finite values are written as the strings `"inf"`, `"-inf"` and `"NaN"`
rather than as `null`, which would make a NaN indistinguishable from a field
that was not reported.

### `guess_scf_iter`

Identical shape, but for the free-atom SCFs the SAD/MINAO initial guess runs
per element. They are real work and can fail, so they are logged, under a
different record type so that free oxygen's energy is never mistaken for the
molecule's.

### `ladder_rung`

One per convergence-ladder rung: `rung`, `tricks` (which accelerators it
enables), `iterations`, `exit`, `energy`, `converged` and `max_iter`.

`max_iter` is the rung's own cap. In the CLI, `kind = "rhf"` and
`kind = "ksdft"` run through a convergence ladder, and unless you define your
own `[[scf.ladder]]` rungs, the default ladder sets its own per-rung iteration
caps:

| `kind` | rung 0 | rungs 1–4 |
|---|---|---|
| `rhf` | 60 | 60 / 60 / 80 / 100 |
| `ksdft` | `[scf] max_iter` | 60 / 60 / 80 / 100 |

So for `rhf`, `[scf] max_iter` does not set the per-rung cap. A run that reports
"iterations = 100" is usually rung 4 using up its own budget, not a single
hundred-iteration SCF. The cap and the count are recorded together so the log
can't be misread that way.

### `ri_j_tensor`

One per SCF that builds an RI-J tensor: `aux` (the auxiliary basis),
`precision_requested` (`"f32"` or `"f64"`, the resolved `[scf] ri_j_precision`),
`precision_source` (why: `"explicit"`, `"mixed_kernels"` or `"default"`) and
`precision` (what the tensor was actually stored at; Split-RI-J reports f64). See
[RI-J tensor precision](../methods/scf.md#ri-j-tensor-precision).

### `three_index_tier_drop`

One per density-fitting tensor that no memory tier holds (a raw tensor
spilled to disk or recomputed every pass, or a dressed band spilled beside
what is already resident): `tensor`, `tier` (where it went), `bytes`,
`budget_bytes` and `reason` (`"budget"`, or `"pool"` when the budget would
have held it but the shared memory pool had no room). Such a run is slower,
not less accurate; the record says why afterwards. Raise `[memory] budget_gb`
or pin `[scf] jk_storage` to change it.

### `ri_j_auto_split` and `guess_ri_j_auto_split`

Under `jk_storage = "auto"`, an SCF whose RI-J tensor would not be held in
memory in any tier computes J by Split-RI-J instead (no stored J tensor), and
says so with one `ri_j_auto_split` record carrying the `reason`: the memory
budget, or the free memory (then also an `ri-jk-route` entry in the
certificate that says what was short). Only an f64 tensor is replaced, so the precision stays the same;
with `ri_j_precision = "f32"` the run keeps the f32 values
instead and logs `ri_j_f32_streamed`. A free-atom SCF of the
MINAO guess makes the same choice for its own tensor under a small budget, and
records it as `guess_ri_j_auto_split` (as its iterations are
`guess_scf_iter`), so `ri_j_auto_split` is only ever the decision of the SCF
whose energy is the run's answer.

### `lindep`

Written when the SCF dropped functions from a nearly linearly dependent basis,
and only then: `dropped`, `retained`, `n_basis`, `cutoff` (the overlap
eigenvalue below which a direction is dropped) and `smallest_kept_eigenvalue`.
See [Convergence](../methods/scf.md#convergence).

### `run_end`

The terminal record: `energy`, `converged`, `exit`, `wall_s`, `cpu_s` and
`peak_rss_bytes` (the high-water mark, not the RSS at exit).

For a post-SCF method the `energy` is the SCF reference, not the method's
total. `extra.energy_is` says which. Per-iteration records for MP2/RPA/CC/GW
are not implemented yet.

With `[scf] read_reference`, `extra.scf_iterations` is 0 (the iterations this
run took; for a file at a looser `density_conv` than the default 1e-8, the
iterations that continued it, also in `continued_iterations`) and `extra.scf_reference` records the file: `read`, `checksum`,
`file_iterations`, `file_energy_conv`, `file_density_conv`, `file_threads` (the saving run's rayon threads; `null` when unknown), `file_build` and `build_override_used`; `extra.scf_precision`
is the read reference's record (as the run that solved it wrote it), while
`extra.precision` covers only the kernels this run ran. A run with
`save_reference` writes a `scf_reference_saved` record with the path and
checksum.

A range-separated hybrid run with `[scf] rsh_lr_exchange = "cosx"` or
`"link"`, or with `rsh_lr_anchor`, adds `extra.rsh_lr`: `exchange`,
`anchored`, `exact_builds`, `cheap_builds`, `anchors` and
`failed_verifications` (see
[long-range exchange of range-separated hybrids](../methods/scf.md#long-range-exchange-of-range-separated-hybrids)).
The default route writes no `rsh_lr` key.

`run_end.extra.certificate` holds the validation certificate. Its measured
error and envelope warnings depend on the run's settings; see
[Certificates](../reference/validation.md#certificates).

Only `task = "energy"` and periodic `task = "optimize"` write `run_end`.
A molecular `task = "optimize"` and `task = "frequencies"` currently write
`run_start` and the SCF iteration records, but no `run_end`, `ladder_rung` or
`result`. A periodic `[cell]` optimization writes `run_end` (see below), also
when it stops at `max_steps` without converging; it writes none when it ends
in an error. Read the final geometry
and energy of an optimization from stdout. A finished `task = "frequencies"`
writes one `frequencies` record instead (below). A missing `run_end` in such a log
doesn't mean the run failed (MEASURED on `examples/h2-lda-opt.toml`,
2026-09-23).

### Precision provenance (`precision`)

`run_end.extra.precision` records which mixed-precision kernels the whole
run went through: every kernel, counted from the start of the run to
`run_end`, whichever code called it (the SCF, the method, and MP2 variants such
as SCS-MP2, SCS-MP2(2terfc), terfc `att-rimp2` and the double hybrids, which
carry no record of their own). `run_end.extra.scf_precision` is the SCF's own
record. A run that writes no `run_end` from the molecular dispatch (open-shell
`uhf`/`rohf` energies and their KS forms, `task = "optimize"`,
`task = "frequencies"`, `wb97x-l-v`, `b2plyp`, `dsd-pbep86`) writes the
whole-run record as a `precision` record instead. A `rimp2` run's
`result.components.precision` covers the MP2 correlation energy alone (closed
shell and unrestricted). The Python results carry
the same object as `RhfResult.precision`, `UhfResult.precision`,
`DftResult.precision`, `RiMp2Result.precision` and
`RiMp2Result.scf_precision`. An all-f64 run, which is every run that does not
set `[precision] mode = "mixed"` and builds no f32 RI-J tensor (`[scf]
ri_j_precision = "f32"`), says so explicitly:

```json
{"precision": "f64", "counter_scope": "process", "kernels": []}
```

Otherwise `kernels` has one entry per kernel that was allowed to run mixed
for that result, or that ran mixed:

| field | meaning |
|---|---|
| `kernel` | the kernel name (`rimp2-energy`, `xc-vxc`, `dfj-pack`, `dfk-occ`, `cosx-kern`, `dfj-f32`) |
| `requested` | `mixed` when `[precision]` allowed it (for `dfj-f32`: whenever it ran, since `[scf] ri_j_precision` requests it), `f64` when only a test seam ran it |
| `mode` | `mixed` when at least one call ran mixed, else `f64` (allowed, but nothing ran mixed) |
| `device` | where the mixed calls ran: `"cpu"`, or `{"ordinal", "name", "cc"}` of the CUDA device; `null` when `calls_mixed` is 0 |
| `calls_mixed` | calls that ran mixed: one RI-MP2 energy (per spin block when unrestricted), one XC potential pass, one RI-J or DF-K build, one COSX K build with f32 units |
| `calls_f64_fallback` | `{"device_f64", "f32_range", "cpu_f64"}`: calls, or parts of calls, that ran f64 instead (mixed kernel unavailable on the device, a value beyond the f32 range, or the whole call on the CPU) |
| `ladder` | for `xc-vxc`, `dfj-pack` and `dfk-occ`: `{"builds_mixed", "builds_total", "exit_rebuilt_f64"}` of the SCF precision ladder; `null` for the other kernels |
| `error_bound` | `{"kind": "none_computed", "why": ...}` for every kernel today. No kernel computes a per-run error bound yet; the `why` says what exists instead (the measured error maps on the [validation page](../reference/validation.md)). A computed bound would read `{"kind": "a_posteriori", "eh", "method"}`; a number is never invented |

`precision` is `mixed` when any kernel's `mode` is `mixed`. The counts are
process-wide counter differences over the call, which `counter_scope:
"process"` states in every record: two calculations running at the same time
in one Python process can see each other's counts; a sequential run is
exact. The record is observation only: an f64 energy is bit-identical
with or without it.

### `frequencies`

Written once by a finished `task = "frequencies"` run, which writes no
`run_end` or `result`. It carries the numbers the printout rounds, at full
precision:

| field | meaning |
|---|---|
| `hessian_source` | `analytic`, `analytic-moving-grid` or `finite-difference` |
| `energy` | energy at the input geometry, Hartree; with `[dft] dispersion` the corrected total, KS + dispersion |
| `correction_energy` | the dispersion part of `energy` (0 without `[dft] dispersion`) |
| `frequencies_cm1` | vibrational wavenumbers, cm⁻¹, ascending; negative = imaginary |
| `trans_rot_frequencies_cm1` | the projected-out translation/rotation modes (≈ 0, a diagnostic) |
| `asymmetry` | largest \|H_ij − H_ji\| of the raw Hessian, Hartree/Bohr² |
| `n_gradient_evaluations` | gradients the finite-difference Hessian took (0 when analytic) |
| `cartesian_hessian` | the Cartesian Hessian before mass-weighting, row-major 3N × 3N, Hartree/Bohr² |
| `thermochemistry` | RRHO thermochemistry: `temperature_k`, `pressure_pa`, `symmetry_number`, `symmetry_number_source` (`"detected"` or `"given"`), `rotor`, `rotational_constants_ghz`, `e0`, `zpe`, `n_imaginary_excluded`, `warnings`, and `electronic`/`translational`/`rotational`/`vibrational`/`total`, each `{energy, enthalpy, entropy, gibbs, cv, cp}` in Hartree and Hartree/K |
| `ir_intensities_km_mol` | IR intensity of each mode, km/mol, in the order of `frequencies_cm1`; `null` for the correlated kinds or with `ir_intensities = false` |
| `dipole_derivatives` | the dipole derivative ∂μ_a/∂R_i, row-major 3 × 3N, e (only with intensities) |
| `ir_sum_rule_residual` | max \|Σ_A ∂μ_a/∂R_{A,b} − Q δ_ab\|, e; `null` with external point charges (only with intensities) |

Non-finite floats are written as the strings `"NaN"`, `"inf"`, `"-inf"`, as
everywhere in the log.

### `result`

The number a correlated run was launched to produce, written once after the
method finishes. Plain SCF runs (`rhf`, `uhf`, `rohf`, `ksdft`) don't write
one, because for them `run_end.energy` is the answer.

| field | meaning |
|---|---|
| `kind` | the method that produced it, e.g. `"rimp2"`, `"ccsd"`, `"gw"` |
| `total` | the headline number a user would quote |
| `components` | the decomposition that makes `total` checkable — `e_corr`, `e_os`/`e_ss`, the reference energy, and whatever else the method defines |

`total` and `run_end.energy` are different numbers for every post-SCF
method. A `kind="rimp2"` run's `run_end.energy` is the RHF energy it was built
on; its `result.total` is the RI-MP2 total. Reading the wrong one gives an
uncorrelated answer without any error.

`components` exists because a total alone cannot be reconciled against a
reference implementation; the pieces show where a disagreement comes from.

### `result_unlogged`

A post-SCF method that isn't wired up to `result` yet writes this instead,
naming the `kind`. The methods that do write `result` are `rimp2`,
`oo-rimp2`, `att-rimp2`, `laplace-mp2`, `laplace-sos-mp2`, `scs-mp2`,
`scs-mp2-2terfc`, `mp3`, `ccsd`, `ccd`, `ccsd(t)`, `eom-ccsd`, `linlccd`, `drpa`, `mp2-v` and
`rs-mp2-rpa`. For `rimp2`, `drpa` and `linlccd` the record's `components`
carry `"local"`: `null` for the exact method, else `{"scheme", "eps",
"switch_ratio", "fock_screen", "lambda_boys", "keep_fraction",
"integral_direct"}` (`fock_screen` is its kappa, `null` when off). A local
`rs-mp2-rpa` record has the same key with the first five entries. A local `drpa`
record has `"diis_storage"`: where the DIIS history was, `"memory"` or `"disk"`
(`null` without DIIS). `"memory"` can be over the budget, when the scratch disk had
no room; the certificate then has a `memory-budget` warning. A `rimp2` record also carries
`"timings"`. A local `att-rimp2` record carries both keys under
`kind: "att-rimp2"`, and an exact `att-rimp2` record has neither key, so read
them with a default. `"timings"` is `null` for the exact method; for a local run, the per-stage
wall-clock seconds `{"t_spaces_s", "t_assembly_s", "t_solve_s",
"t_reference_s", "direct"}`, where `direct` is `null` in core and, with
`integral_direct = true`, every integral-direct assembly counter and timer
(`strip_rows_mean`/`_max`, `strip_cols_mean`/`_max`, `strip_bytes_total`,
`n_eri3_shell_triples`, `n_eri3_skipped`, `n_metric_shell_pairs`,
`virt_cand_mean`/`_max`, `t_maps_s`, `t_eri3_s`, `t_eri3_fill_thread_s`,
`t_eri3_eval_thread_s`, `t_eri3_scatter_thread_s`,
`t_eri3_transform_thread_s`, `t_eri3_setup_s`, `n_eri3_slabs`,
`transform_flops`, `transform_flops_own_support`, `n_eri3_integrals`,
`n_eri3_null_blocks`, `aux_major_task_bytes_max`, `aux_major_concurrency`,
`aux_major_in_flight_peak`, `aux_major_coeff_bytes`, `n_batches`, `batch_work_max_s`,
`batch_work_mean_s`, `t_metric_s`, `t_pairs_s`, `n_pair_groups`,
`n_distinct_occ_per_group`, `n_trsm`, `n_w_reused`, `own_w_bytes`,
`own_w_bytes_held`, `group_scratch_bytes_max`, `t_loc_s`, and the
pre-flight and stage-5 schedule: `memory_strips_bytes`,
`memory_metric_bytes`, `memory_stage3_scratch_bytes`,
`memory_pair_block_bytes`, `memory_pcg_vector_bytes`,
`memory_resident_peak_bytes`, `memory_exact` (a boolean: the pair-block and
PCG figures are exact at `eps = 0` and candidate bounds otherwise),
`group_concurrency` (the most domain groups a budget-sized wave let run at
once; 1 with several groups means the budget serialised the pair fits),
`group_scratch_bound_bytes`, `group_in_flight_peak` (groups measured in
flight at once) and `n_group_waves` (waves the budget split the groups
into; 1 when they all fit at once) and `n_groups_by_pair` (domain groups
whitened one pair at a time because the budget does not hold a whole
group's whitened strips), `n_strip_passes` (evaluations of the three-index
integrals: more than 1 where the budget does not hold the strips of all
orbitals during one pass) and `strips_on_disk` (whether the strips were on
scratch disk during the pair fits)). The
`*_thread_s` fields are summed over batch workers (thread-seconds), the
eval/scatter split is `null` unless it was measured, and `t_reference_s` is
`0` when the opt-in reference was off. `t_loc_s` is counted inside
`t_assembly_s`, so do not add it to the other stages. Timings are not
reproducible run to run.

Without it, a log with no `result` record could mean the method does not
record one yet, or that the run died before producing one. With it, a missing
record means the run failed.

## Example

A water/STO-3G RHF run, abridged:

```json
{"record":"run_start","schema":1,"seq":0,"t":0.002,"ferric_version":"0.1.0","git_sha":"396e0d61eded-dirty","timestamp":"2026-09-18T16:04:12Z","config":{"method":"rhf","basis":"sto-3g","max_iter":100,"density_conv":1e-7,"memory_budget_bytes":13018454425,"rayon_num_threads":12,"mpi_ranks":1},"molecule":{"formula":"H2O","n_atoms":3,"n_basis":7,"n_electrons":10,"charge":0,"multiplicity":1}}
{"record":"guess_scf_iter","seq":1,"t":0.014,"method":"uhf","iter":1,"energy":-0.4665818503784864,"dp_rms":"inf","dp_max":"inf","de":0.4665818503784864,"err_max":0.0,"grad_rms":null,"rung":0}
{"record":"scf_iter","seq":5,"t":0.017,"method":"rhf","iter":1,"energy":-74.68273456362847,"de":74.68273456362847,"dp_rms":"inf","dp_max":"inf","err_max":1.6088693243641559,"grad_rms":0.5469406324593924,"rung":0}
{"record":"scf_iter","seq":13,"t":0.019,"method":"rhf","iter":9,"energy":-74.9631468000391,"de":5.684341886080802e-14,"dp_rms":1.356320515468342e-10,"dp_max":4.726057323267696e-10,"err_max":3.5214886562329184e-14,"grad_rms":1.2777284834157483e-14,"rung":0}
{"record":"ladder_rung","seq":14,"t":0.019,"rung":0,"tricks":["diis"],"max_iter":60,"iterations":9,"exit":"Converged","energy":-74.9631468000391,"converged":true}
{"record":"run_end","seq":15,"t":0.019,"energy":-74.9631468000391,"converged":true,"exit":"Converged","wall_s":0.0189,"cpu_s":0.05,"peak_rss_bytes":128815104,"extra":{"method":"rhf","task":"energy","scf_iterations":9,"energy_is":"total","precision":{"precision":"f64","counter_scope":"process","kernels":[]}}}
```

## Periodic k-point stress

A periodic `[cell]` run with `kmesh` and `stress = true` adds
`extra.stress_hartree_per_bohr3` (the analytic 3×3 stress tensor
σ = (1/Ω) dE/dε of the converged SCF, rows and columns in the Cartesian x, y, z
of the lattice frame, full f64 precision), `extra.stress_gpa` (the same tensor
in GPa) and `extra.stress_unit = "hartree_per_bohr3"`. `run_end.energy` is the
total energy per cell. `run_start.config.stress` records the request; `run_end.extra`
also carries `stress_requested` and `scf_iterations`. If the SCF does not converge
the tensor is absent and `run_end` has `converged = false`, `exit = "not_converged"`;
a library error closes the log with `exit = "error"` and `extra.error`.

## Periodic geometry optimization

A periodic `[cell]` run with `task = "optimize"` (Gamma point or `kmesh`) adds
`extra.final_geometry_bohr` (the returned Cartesian positions in Bohr, flat
`[x0, y0, z0, x1, ...]`, full f64 precision) and
`extra.final_gradient_hartree_per_bohr` (the analytic gradient dE/dR per cell
evaluated at exactly that geometry, same layout). `run_end.energy` is the
energy per cell at that geometry. When the optimization ends in an error (a refusal or a non-converged SCF
step) the run exits with the error and writes no `run_end` record, so neither
key exists; an optimization that stops at `max_steps` without converging
still writes both (`run_end.converged = false`).

## Point-group-blocked runs

With `[scf] symmetry = true` the terminal record carries
`extra.symmetry = {point_group, max_symmetrization_shift_bohr, irrep_nelec, geometry}`.
`irrep_nelec` maps each irrep to its electron count in the converged state,
`geometry` is `"symmetrized"`, and `run_end.energy` is the energy of that
symmetrized geometry (it differs from the input geometry's by the effect of
`max_symmetrization_shift_bohr`, at most 1e-4 Bohr). Without the key there is
no `symmetry` field.

## Does it change the answer?

No. SCF energies are bit-identical (`f64::to_bits()`) with the log on and
off, asserted across RHF, RKS, UHF and ROHF in
`crates/ferric-scf/tests/runlog_bit_identity.rs`. Every value written is one
the solver had already computed for its own convergence decision, and nothing
is read back.

## Does it cost anything?

The per-record cost has not yet been measured on a quiet machine. Run
`scripts/bench-runlog-overhead.sh` to measure it; the script explains why the
emit path must be timed directly rather than by diffing whole-process wall
times, and what to compare the result against.

## Progress from Python

The Python API does not write a run log. A program that runs a solve
in-process (a workflow engine writing a heartbeat, a notebook) gets the same
per-iteration values through `ferric.on_progress`, a context manager that
hands each SCF iteration to a callable while the call is still running:

```python
import time
import ferric

def beat(ev):
    print(f"{time.strftime('%X')} {ev['method']} iter {ev['iter']} E={ev['energy']:.10f}")

with ferric.on_progress(beat):
    res = ferric.run_dft(mol, basis, functional="PBE0")
```

The callback gets a dict with the `scf_iter` fields above plus `event`
(`"scf_iteration"`). It covers the molecular SCF of every entry point that
runs its SCF on the calling thread, `run_rhf`, `run_uhf`, `run_rohf` and
`run_dft` among them, and only that thread, so solves running in parallel
threads each report to their own callback. The free-atom SCFs of the initial
guess (the log's `guess_scf_iter`) run on worker threads and are not reported.
A solve that the callback itself starts is not reported to it either; delivery
resumes when the callback returns. Post-SCF solvers (MP2, RPA, CC, GW) do not
report yet.

The callback runs between iterations on the solving thread, so keep it cheap.
If it raises, the calculation carries on and the first error is shown as a
`RuntimeWarning`. As with the log, observing never changes a result
(`crates/ferric-scf/tests/progress_observer.rs`). Rust callers use
`ferric_core::progress::ProgressScope` directly.
