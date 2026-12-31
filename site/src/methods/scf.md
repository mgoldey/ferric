# SCF and DFT

Ground-state self-consistent field methods, their nuclear gradients, and the
things built on them: geometry optimization, harmonic frequencies,
transition-state search, implicit solvation and dispersion correction. The
`[scf]` and `[dft]` keys are in [Input file](../reference/input.md#scf);
grades are on [Capabilities and validation](../reference/validation.md).

## Hartree–Fock

**What it is.** RHF (closed shell), UHF and ROHF (open shell), with DIIS,
Schwarz screening, and a choice of direct, LinK, density-fitted (RI-J / RI-K)
or seminumerical (COSX) Fock builds (see *Choosing how exchange is built*
below). The open-shell solvers add per-spin DIIS, a virtual-block level shift,
augmented-Hessian Newton, and **Maximum-Overlap-Method (MOM)** orbital tracking
for near-degenerate cases (Gilbert, Besley & Gill 2008). These exist because
specific systems failed without them.

**Run it.** `method.kind = "rhf"` / `"uhf"` / `"rohf"` (`examples/water-rhf.toml`,
`examples/h_uhf.toml`); Python `ferric.run_rhf`, `run_uhf`, `run_rohf`. Spin
and charge are set on the molecule (`Molecule.from_xyz(path, charge,
multiplicity)`), not on the solver call.

**Defaults.** Exact four-index J and K (no density fitting) unless
`[scf] df_j_aux` / `df_k_aux` are set. Convergence gates on the density:
`density_conv = 1e-6` by default; `energy_conv` (default 1e-3) is a sanity
bound, not the convergence target; a value below the estimated noise floor of the
energy change draws a warning (see [sharp bits](../using/sharp-bits.md)).
Every molecular run states the thresholds it used on the `setting` lines of the
certificate it prints (`scf convergence` on a correlated method's).

The stability of the solution is **not** checked by default: a converged SCF can
be a saddle point rather than a minimum, most often for open shells, stretched
bonds and transition metals. The certificate says so on its `stability` line.
Turn the check on with `[scf] check_stability = true`, or let
`stability_descent = true` (Python `stability_descent=True`) check it and follow
a saddle to a lower solution. ROHF has no check.

| Run | Default `density_conv` |
|---|---|
| SCF energies, and SCF optimizations and frequencies | 1e-6 |
| The reference SCF of a correlated energy (MP2, CC, RPA, GW, TDDFT, CAS methods, OP-MP3, double hybrids) | 1e-8 |
| The reference SCF of a correlated gradient: optimizing or taking frequencies with an MP2 kind, `rpa` or `pdep-rpa` | 1e-9 |
| Periodic SCF at the Gamma point | 1e-10 |

An HF or Kohn-Sham energy has an error of second order in the density change; a correlation
energy and its gradient are of first order in it. Largest error of the total
RI-MP2, CCSD and RPA energies of water, OH, NH2, H2CO and benzene (cc-pVDZ;
RPA on the closed shells only) against an SCF converged to 1e-10, with the
iterations each threshold adds to the 1e-6 run:

| `density_conv` | Largest error (Ha) | Extra iterations |
|---|---|---|
| 1e-6 | 6e-8 | 0 |
| 1e-7 | 5e-9 | 2 |
| 1e-8 | 2e-10 | 3 to 4 |

Set `density_conv = 1e-9`
(Python `scf_density_conv=1e-9`) on both runs when you compare a correlated
energy with the energy of an optimization step.

**Accuracy.** Proven (`rhf`, `uhf`, `rohf`).

## Kohn–Sham DFT

**What it is.** Kohn–Sham DFT through **libxc**: LDA, GGA, hybrid and
range-separated hybrid functionals (for example PBE, B3LYP, ωB97X-V), **VV10**
nonlocal correlation, the **SCAN / r2SCAN / TPSS** meta-GGAs (τ-dependent;
no density Laplacian), and the hybrid meta-GGAs **TPSSh, M06-2X, SCAN0,
r2SCAN0** and **ωB97M-V** (range-separated, with VV10).
Any libxc meta-GGA identifier (`MGGA_*`, `HYB_MGGA_*`) is accepted unless libxc
flags it as needing the density Laplacian (`XC_FLAGS_NEEDS_LAPLACIAN`, e.g.
SCAN-L, BR89), which is refused with a message naming that component. A hybrid meta-GGA
takes its exact-exchange fraction, and range separation if any, from libxc,
the same way the hybrid GGAs do. The solvers cover RKS, UKS and ROKS.

**Run it.** `method.kind = "ksdft"` with `[dft] functional = "PBE"`
(`examples/water-wb97xv.toml`, `examples/benzene-dfb3lyp.toml`); Python
`ferric.run_dft` or `run_ksdft`. The two Python entry points are **closed shell
(RKS) only**. In the CLI, `ksdft` on a molecule with multiplicity > 1 runs UKS,
and `kind = "uhf"`/`"rohf"` with `[dft] functional` run UKS/ROKS. Open-shell
KS is also the reference inside `rpa`, `pdep-rpa` and `gw` (`[rpa] xc` with
multiplicity > 1), and in Python through
`run_frequencies(reference="uhf", xc=...)` and QM/MM
(`run_qmmm(method="uks")`); see [Capabilities and validation](../reference/validation.md).

**Defaults.**

- Functional: LDA if `[dft] functional` is omitted.
- Grid: Becke partitioning of atom-centred Treutler–Ahlrichs radial ×
  Lebedev angular grids, up to **75 × 302** points per atom, **pruned** by
  default (`grid_prune = "nwchem-radial"`: NWChem angular regions, and 50
  radial shells for H and He, 66 for Li–Ne, 75 for heavier atoms) with a
  **1e-14 weight cutoff** (`grid_weight_cut`, ORCA's `WeightCut`), the class
  of PySCF's level-3 default. PBE0/def2-SVP energies are within 0.2 to
  3.5 µHa of a flat 150 × 974 grid on H2O, (H2O)2, benzene and (H2O)8, 12 µHa
  on aspirin and 26 µHa on caffeine (`benchmarks/xc-grid/`). Until Dec 2026
  the default was 75 × 110, off by up to 354 µHa on the same set (benzene);
  `grid_angular = 110` reproduces it.
- The flat grid is `grid_prune = "none"` with `grid_weight_cut = 0`.
  `"nwchem"` prunes the angular grid only (about 23% fewer points,
  `examples/water-pbe-pruned-grid.toml`); `"defgrid1"`–`"defgrid3"` are
  ORCA 6.1's DEFGRIDs, with their own sizes: fewer radial shells than the
  default (H 30/35/44, Li–Ne 38/44/53, Na–Ar 46/54/63 against 50/66/75) but
  more angular points (peak orders 194/302/590 for heavier atoms and 110/194/434
  for H and He, against 110). `defgrid2`, ORCA's default, moved PBE/def2-SVP
  energies by 1e-3 to 4e-3 Ha from the flat grid. Setting only some of the
  grid keys keeps the default's value for the others. Optimization,
  frequency (including the analytic moving-grid Hessian) and TDDFT runs use
  the grid the SCF ran on.
- A **meta-GGA** (SCAN, r2SCAN, TPSS, and hybrids such as TPSSh and M06-2X)
  has a finer default, **150 × 434** with the same pruning and weight cutoff,
  for energies, gradients, frequencies, TDDFT and an RPA or GW reference. Its
  τ-dependent integrand converges more slowly with the grid, above all with
  the radial shells: on water/6-31G the SCAN gradient on a pruned 75 × 110
  grid was 5.6e-4 Ha/Bohr from a 99 × 590 grid, and pruning alone, which thins
  the hydrogens' shells, made up more than half of it. An XC pass costs about
  three times that of 75 × 302. `grid_radial = 75` with `grid_angular = 302`
  is the grid of every other functional, and of a meta-GGA before Dec 2026.
  SCAN itself is not converged to 1e-4 eV in its excitation energies on any
  grid tried; r2SCAN is the smoother choice.
- J and K: **an energy uses exact four-centre J and K** unless you name a
  fit, for every functional and spin, as `rhf` does. Optimizations,
  frequencies and MD fit both on `def2-universal-jkfit`, and the run log says
  so. `df_j_aux` and `df_k_aux` name the fits
  ([Making it faster](#making-it-faster)). The fitting error grows with size:
  at PBE/STO-3G against exact J it was 0.28 kcal/mol for water, 1.16 for
  benzene and 9.5 for a 71-atom drug molecule.
- Meta-GGAs get an automatic 0.5 Ha virtual-block level shift (ramped to zero
  at convergence) when you set none, because τ amplifies grid noise and plain
  DIIS limit-cycles.

**Accuracy.** `ksdft` is Proven. SCAN/r2SCAN/TPSS energies are pinned against PySCF
(`ferric-scf/tests/dft_scan.rs`); the SCAN/r2SCAN closed-shell gradients against
PySCF with grid response (`dft_gradient_mgga.rs`). TPSS gradients have no
PySCF pin. Hybrid meta-GGA energies match PySCF to 1e-13..2e-13 Ha with
exact J/K on the flat 75 × 110 grid (TPSSh, M06-2X, SCAN0; H2O RKS, NH2 UKS,
TPSSh NH2 ROKS, cc-pVDZ) and wB97M-V to 6e-8 Ha with RI-J/K
(`dft_hybrid_mgga.rs`); their RKS and UKS gradients match PySCF with grid
response to 4e-8 Ha/Bohr and finite differences of ferric's energy to 1.4e-7
(TPSSh, M06-2X, 6-31G; `dft_gradient_hybrid_mgga.rs`). The response consumers
take the τ kernel plus the libxc fraction of exact exchange: the TPSSh internal
stability eigenvalue matches PySCF's dense orbital Hessian to 6e-9 (RKS H2O)
and 7e-10 Ha (UKS NH2), Newton lands on the DIIS energy, the MBD@rsSCS gradient's Z-vector
(TPSSh, RKS H2O/STO-3G) matches finite differences of the full SCF pipeline to
3.5e-9 Ha/Bohr, and TDA/Casida
excitations of water/6-31G match PySCF to 3e-7 eV (TPSSh) and 1e-6 eV
(M06-2X). Laplacian-dependent
meta-GGAs are refused, not approximated. Periodic (PBC) routes refuse hybrid
meta-GGAs. The
\\( V_{xc} \\), \\( f_{xc} \\), VV10, Becke-weight and gradient formulas are
derived in [DFT derivations](./dft-derivations.md).

### RI-J tensor precision

The RI-J three-index tensor is stored in **f64 by default**: for every task,
functional, system size, memory budget and device. **f32 is used only when you
name it** (`[scf] ri_j_precision = "f32"`; Python `ri_j_precision=`, or
`scf_ri_j_precision=` on drivers with more than one iterative stage; library
`RhfConfig::ri_j_precision`; or `dfj-f32` in `[precision] mixed_kernels`), and
then at every size. The precision is part of the method, so it does not change
under you as a molecule grows or a machine runs short of memory. (Until
December 2026 an energy with RI-J alone used f32 by default, and switched to
f64 where the f32 tensor did not fit.)

With f32 each integral is rounded to the
nearest f32 once; both RI-J contractions multiply the stored values by f64
vectors and accumulate in f64, and the fitted density, the metric solve and
J itself stay f64. The tensor takes half the memory. An explicit value
always wins, on every RI-JK tensor layout and MPI rank count (with
`"f32"` the pair-major tensor builds K and J comes from the f32 RI-J tensor
beside it). The one rule is `ferric_scf::df_j::resolve_ri_j_precision`.

Memory decides only where the tensor lives. The default RI-JK route holds one
pair-major tensor for J and K. When it does not fit, it stays and is kept in
bands of auxiliary rows, in memory, on disk or recomputed, on any number of MPI
ranks; J and K leave out the same shell pairs and the energy moves by rounding.
The run prints and records it. Without RI-K, or on the other tensor layouts, on
one rank, an f64 J tensor that does not fit the budget (8 GiB when none is set)
or the free memory is replaced by Split-RI-J, which stores no tensor: the same RI-J in f64, on the same shell
pairs, equal to rounding. Every tier leaves out the pairs `integral_thresh`
drops, in memory, on disk, recomputed or on a GPU. An f32 tensor that is not held (too
large, or `jk_storage` is `disk`/`direct`) is read from f64 rows, in memory, on
disk or recomputed, through the same rounding. Both print a notice. The
free-atom SCFs of the MINAO guess always use f64.

The SCF converges on the operator built from the rounded tensor, so the
energy carries a first-order error. Gradients, optimisation, Hessians and
frequencies **follow the SCF's precision**: they form the fitted density
from the same rounded integrals (derivative integrals stay f64), so they
are the gradient of the rounded-tensor energy with each integral's rounding
held fixed. The rounding itself is not a smooth function of the geometry:
moving an atom re-rounds every integral, so the f32 energy surface carries a
small jitter that no analytic gradient can follow. Measured by central finite
differences of the PBE/def2-SVP energy (SCF converged to 1e-10 Ha): at a
2e-3 Bohr step the f32 FD-minus-analytic gradient was up to 4.9e-5 Ha/Bohr
on water and 2.1e-4 Ha/Bohr on sulfamethoxazole, against 5e-7 and 9.5e-7 with
f64, i.e. an energy jitter of about 2e-7 Ha (water) and 9e-7 Ha
(sulfamethoxazole) between nearby geometries; at a 5e-3 Bohr step the f32
residual fell to 3.6e-6 and 2.2e-5 Ha/Bohr. That jitter is the size of the
optimiser's default energy-change criterion (1e-6 Ha), so do not name f32 for
geometry work or finite differences. The precision used and
why is recorded in the certificate (`ri-j` entry: "aux …, f64 tensor storage
(requested f64: default)"; the reason is `explicit`, `mixed_kernels` or
`default`), the run log (the
`run_start` header's `ri_j_precision_resolved` / `ri_j_precision_source` /
`ri_j_task`, a label, each `ri_j_tensor` record's `precision_source`, plus a
`dfj-f32` entry in the precision record) and `result.ri_j_precision` in
Python.

The f32 and f64 tensors of benzene/aug-cc-pVDZ (def2-universal-jkfit) give RHF
references 5.3e-6 Ha apart and rs-mp2-rpa totals 7.8e-6 Ha apart. In f64 the
same run agrees to 7e-13 Ha from a 0.12 GiB to an unset budget: only the last
bits follow the `jk_storage` tier.

Measured, def2-SVP, `def2-universal-jkfit`, default grid and thresholds,
f32 minus f64 (2026-11-07):

| system | atoms | ΔE (Ha) | ΔE / atom | max \|Δg\| (Ha/Bohr) | rms Δg | SCF iterations f64 / f32 |
|---|---|---|---|---|---|---|
| water, PBE | 3 | −1.00e-6 | −3.3e-7 | 6.7e-8 | 3.4e-8 | 9 / 9 |
| water, B3LYP | 3 | −1.00e-6 | −3.3e-7 | 6.7e-8 | 3.4e-8 | 8 / 8 |
| H2O⁺ doublet, UKS PBE | 3 | −1.09e-6 | −3.6e-7 | 8.5e-8 | 4.9e-8 | 8 / 8 |
| sulfamethoxazole, PBE | 28 | +2.57e-6 | +9.2e-8 | 3.0e-6 | 5.3e-7 | 15 / 15 |
| sulfamethoxazole, B3LYP | 28 | +2.51e-6 | +9.0e-8 | 3.1e-6 | 5.6e-7 | 13 / 13 |
| sulfamethoxazole⁺ doublet, UKS PBE | 28 | +2.50e-6 | +8.9e-8 | 2.6e-6 | 5.1e-7 | 20 / 20 |
| danuglipron, PBE | 71 | +5.37e-6 | +7.6e-8 | 2.2e-6 | 5.4e-7 | 16 / 16 |
| danuglipron, B3LYP (RIJCOSX, energy only) | 71 | +5.09e-6 | +7.2e-8 | — | — | 15 / 18 |

Δg is f32 minus f64 of the analytic gradient (each at its own converged
density). Cost, danuglipron PBE/def2-SVP, CLI, 6 threads, 3 runs each on a
quiet box: the SCF peak RSS fell from 6.44 to 4.50 GB and its wall time from
24.1 to 23.7 s (CPU time 110 to 102 s); a one-step optimisation (SCF +
gradient) peaked at 4.68 against 6.55 GB, with the same wall time (122 s). For danuglipron B3LYP the RI-JK tensors do not fit a 14 GB memory
cap, so it was run as RIJCOSX (`k_builder = "cosx"`), energy only.

The error is µEh-scale and roughly size-extensive (≈1e-7 Ha per atom on the
drug-sized molecules), two or more orders of magnitude below the RI-J
fitting error against exact Coulomb quoted above (4.5e-4 Ha for water,
1.5e-2 Ha for a 71-atom drug, PBE/STO-3G). At a fixed geometry it is
deterministic (reproduced bit for bit across runs). The SCF iteration count
was unchanged in seven of the eight runs; danuglipron B3LYP/RIJCOSX took 18
instead of 15. f32 rounding also breaks exact point-group degeneracy at the
1e-8 level (benzene/def2-SVP HF with RI-J: the e1g orbital pair split by
9.5e-9 Ha). Compare f32 and f64 results with each other only at this level,
and use `"f64"` when validating against an f64 reference code at tighter
bars, for finite differences of energies, and for symmetry-blocked work that
needs exact degeneracies.

### RI-K tensor storage

The RI-K (DF-K) builder keeps the metric-dressed three-index tensor
`B = M (P|μν)`, `MᵀM = V⁻¹`, for the whole SCF. `M` is the Cholesky `L⁻¹`
when the factor certifies that no metric eigenvalue lies near the `1e-10`
linear-dependence cut, and otherwise the truncated `V^{-1/2}` from an
eigendecomposition (which drops those modes); the two give the same K up to
rounding (about `1e-13` relative), and the Cholesky route is several times
cheaper to set up. `FERRIC_DFK_METRIC=eigh` forces the eigendecomposition; it
is a debug escape hatch for comparing the two routes, not a tuning option
(`auto`, the default, is the only other value; anything else is an error). That tensor is symmetric in its two orbital indices, and it is
now held as the **packed symmetric half** (`n_aux × n_bf(n_bf+1)/2`
elements) rather than the full square: half the memory at f64. Both K
contractions read only one triangle (the occupied path unpacks each
auxiliary row into the triangle its symmetric matrix product reads; the
density path unpacks a few rows at a time), so K is bit-for-bit the square
tensor's. `[scf] ri_k_precision` (Python `ri_k_precision=`, or
`scf_ri_k_precision=` on drivers with more than one iterative stage;
library `RhfConfig::ri_k_precision`) chooses the stored precision:

- `"f64"` (default): the packed f64 tensor. Energies, iteration counts and
  gradients are those of the former default bit for bit
  (`ferric-scf/tests/dfk_packed_storage.rs`).
- `"f32"`: each stored element rounded once to the nearest f32, a quarter of
  the former memory; the K contractions still run in f64. The SCF converges
  on the rounded operator, so the energy carries a first-order error,
  bracketed by the variational sandwich the tests check.

The rest of this section is about the runs that hold separate J and K tensors:
a named `jk_storage`, an f32 or device K, or a metric with near-null modes.
When J and K share one auxiliary basis, the raw tensor RI-J keeps is held
packed instead of unpacked whenever the unpacked one would not leave room
for the dressed band beside it. When even the packed raw tensor and the
dressed band do not fit `[memory] budget_gb` together but the band does
("dress first", `jk_storage = "auto"` or `"split"`, f64 RI-K, one rank,
Coulomb operator), the raw tensor is not held at all: its integrals are
computed once in 128-row blocks and dressed straight into the packed band
(the same matrix products in the same order, so K is bitwise unchanged).
J then gets its f32 tensor by a second pass over the integrals when
`ri_j_precision = "f32"` and it fits beside the band (bitwise the J the
shared tensor would have given), and Split-RI-J otherwise; a notice names
the route. A `[gpu]` mode that may build K on the device keeps the square
f64 tensor (the device upload reads it). A band that does not fit in memory
is still spilled (packed f64 on disk), with a notice when `"f32"` was asked
for.

Measured, def2-SVP, `def2-universal-jkfit`, `density_conv = 1e-8`, CLI,
f32 minus f64 RI-K storage (2026-11-08; RI-J f64 in both):

| system | ΔE (Ha) | SCF iterations f64 / f32 |
|---|---|---|
| water, B3LYP | −7.7e-9 | 10 / 10 |
| water, PBE0 | −9.6e-9 | 10 / 10 |
| water, CAM-B3LYP | +2.6e-9 | 11 / 11 |
| H2O⁺ doublet, UKS B3LYP | −6.5e-9 | 10 / 10 |
| sulfamethoxazole, B3LYP | +8.6e-8 | 19 / 19 |
| sulfamethoxazole, PBE0 | +1.08e-7 | 19 / 19 |
| sulfamethoxazole, CAM-B3LYP | +1.0e-8 | 19 / 19 |
| sulfamethoxazole triplet, UKS B3LYP | +8.6e-8 | 45 / 45 |
| water, HF / cc-pVDZ (RI-JK) | 2.1e-7 | — |

The error is an order of magnitude below the RI-J f32 error above, but it
has the same character: the rounding is re-drawn at every geometry, so the
f32 energy is not smooth at that level. The analytic gradient recomputes the
f64 integrals, so it is the gradient of the f64 functional at the f32 SCF's
density: 7.5e-9 Ha/Bohr from the f64 SCF's gradient on HF water/cc-pVDZ,
while a central finite difference of the f32 energy at h = 1e-3 Bohr missed it
by 2.0e-4 Ha/Bohr (f64: 1.3e-7). Removing that jitter needs an f64 energy
exit (the f64 functional evaluated once at the f32 density), which is not
implemented; this is why `"f32"` is opt-in. Use it for single points and
analytic-gradient work where the memory matters; keep `"f64"` for finite
differences of energies, energy-based line searches and tight scans. The
precision used is recorded in the certificate (`ri-k` entry: "aux …, f32
tensor storage"), the precision record (`dfk-f32`), the checkpoint route
and `result.ri_k_precision` in Python.

Memory and wall time, B3LYP, `[memory] budget_gb = 12` (12.88 GB), RI-J
f64 in every run, CLI, 6 threads, each run started with ≤ 1.5 busy cores
(2026-11-08; "before" is the square tensor, from the 2026-11-07 scaling
runs). "spills" means the dressed tensor was written to disk and the run was
stopped there (each iteration then re-reads it, about a minute of IO per
iteration for danuglipron):

| system (n_bf) | before: peak RSS, wall | `"f64"`: peak RSS, wall | `"f32"`: peak RSS, wall |
|---|---|---|---|
| C32H66 / 6-31G (420) | 11.3 GB, 61 s | 9.3 GB, 49-55 s | 8.1 GB, 48-75 s |
| C40H82 / 6-31G (524) | spills | 11.9 GB, 106-111 s | 12.9 GB, 116-129 s |
| C48H98 / 6-31G (628) | spills | spills | 13.4 GB, 224 s |
| C20H42 / def2-SVP (490) | 9.8 GB, 31 s | 8.2 GB, 30 s | 7.1 GB, 30 s |
| C24H50 / def2-SVP (586) | spills | 13.0 GB, 74 s | 11.2 GB, 56-65 s |
| C32H66 / def2-SVP (778) | spills | spills | spills |
| danuglipron / def2-SVP (724) | spills | spills | 12.1 GB, 174-177 s |

With `"f32"` the raw tensor may stay unpacked where `"f64"` packs it (the
smaller dressed band leaves room), which is why C40 / 6-31G peaks higher at
f32. Two runs peaked 0.1-0.5 GB above the 12.88 GB budget (C24 / def2-SVP
f64, C48 / 6-31G f32): the budget bounds the three-index tensors and their
scratch, not the whole process.

### Local RI-K (`ri_k_local`)

Off by default. `[scf] ri_k_local = <tol>` (a tolerance in Hartree, in
`(0, 1e-2]`; library `RhfConfig::with_ri_k_local`; the environment variable
`FERRIC_RI_K_LOCAL=<tol>` where no input or keyword reaches the set-up)
turns it on for the pair-major RI-K route: Hartree–Fock, global hybrids and
[range-separated hybrids](#range-separated-hybrids-under-ri_k_local), closed
and open shell. The f32 and device tiers are not covered and keep their
routes unchanged. With both the key and `FERRIC_RI_K_LOCAL` unset, K is the
dense route's bit for bit.

In Python the same value is `ri_k_local=` on `run_rhf`, `run_uhf`,
`run_rohf`, `run_dft`, `run_uks`, `run_roks` and `run_ksdft`, and
`scf_ri_k_local=` on the drivers that solve an SCF reference first: the
coupled-cluster, ADC(2), MP2, MP3, LinLCCD, RPA, GW, BSE, TDDFT, double-hybrid,
CDFT and ω-RI drivers, `run_optimize`, `run_optimize_uhf`,
`run_frequencies`, `run_saddle`, `run_irc`, `run_aimd` and
`run_optimize_qmmm`. A bad value raises `ValueError` before any integral.
`run_casci`, `run_casscf`, `run_nevpt2` and `run_opmp3` do not take it: their
references always use exact J/K.

When the key is set but an SCF does not build its exchange on the
pair-major route (exact or COSX K, a pure functional, a set-up that declined
the pair-major layout), the run prints
one warning per process that the setting had no effect there. Most
correlated drivers' references default to exact J/K, so they warn; pass
`scf_jk="rijk"` where the driver takes it to fit the reference. A DF
pre-SCF guess ahead of an exact reference does use the local route.
`FERRIC_RI_K_LOCAL` alone never warns. The `optimize` and `frequencies`
runs of the correlated methods re-solve their reference at each geometry;
their gradient does not differentiate the local truncation, so the CLI
refuses the key and Python refuses `scf_ri_k_local` there.

**What it does.** The occupied factor in `K = Σ_P (B_P C)(B_P C)ᵀ` is
replaced by the pivoted Cholesky factor `L` of the density, `C Cᵀ = L Lᵀ`
(Cholesky-decomposed densities, CDD). Its columns are as local as the
density, so each group of 16 Cholesky vectors half-transforms only the AO
functions with a Schwarz partner near it and reduces with one DSYRK over
those. The fit itself (Coulomb metric, global auxiliary index) is the dense
route's. The two approximations are dropping small elements of `L` and
dropping half-transformed columns whose norm bound is small.

**The error bound.** Each K build computes a rigorous bound `β` on
`|tr(P K) − tr(P K̃)|` from the column norms of `B` and the norms of the kept
and dropped parts of `L`, and takes the loosest of five truncation steps whose
`β ≤ tol`. Since the exchange energy is `−α tr(P K)` (closed shell) or
`−(α/2) Σ_σ tr(P_σ K_σ)` (open shell) with `α ≤ 1`, every build's
exchange-energy error at its density is at most `tol`. When no step meets
`tol` that build runs the dense K. The size and shape of the molecule do not
switch the route off, so a compact molecule can run slower than with the key
unset (`FERRIC_RI_K_LOCAL_DEBUG=1` prints each build's cost against the dense
one). The truncation step can differ along a scan, and the energy then moves by
less than `tol`. The bound covers the K of each build; the converged SCF energy moves by the same amount to first order, which is an empirical
statement, not a proven one. Newton steps and orbital stability analysis
that reuse the SCF's exchange builder see the same local K; the bound is on
the exchange energy, not on their Hessian eigenvalues, so check a marginal
stability verdict with both the key and `FERRIC_RI_K_LOCAL`
unset. Analytic SCF gradients (`with_gradient=True`, and the SCF
`optimize` and `frequencies` runs) differentiate the dense fitted exchange at
the local SCF's density, so they match the local energy only to the size of
its error; the bound says nothing about forces. Leave both the key and
`FERRIC_RI_K_LOCAL` unset for a tight optimization. A signed density (a guess or projector density split
into positive and negative parts) takes the dense K, since each part's bound
would be against that part, not the whole. On several MPI ranks the truncation is planned
from the auxiliary rows of all of them, so the bound and the energy are the
one-rank run's.

The bound is loose: the measured errors below sit four to six orders of
magnitude under it. It is also a bound on the whole molecule, not per atom,
so a larger system is held to a tighter step for the same `tol`.

Measured, PBE0 / def2-SVP / `def2-universal-jkfit`, water chains 2.85 Å
apart, `energy_conv = 1e-8`, `density_conv = 1e-7`, CLI, 4 threads, local
minus dense total energy (2026-12-22; whole-run wall times on a shared box,
so compare within a row; the `dense` entry predates the removal of a cost rule
that kept such builds dense):

| waters (atoms) | `tol` 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | dense wall | local wall (1e-6) |
|---|---|---|---|---|---|---|---|
| 16 (48) | 1.6e-8 | 4.0e-10 | 4.0e-10 | dense | 4.6e-13 | 7.8 s | 7.2 s |
| 24 (72) | 4.1e-8 | 5.3e-10 | 5.3e-10 | 1.8e-12 | 1.8e-12 | 21.0 s | 15.8 s |
| 32 (96) | 5.0e-8 | 7.7e-10 | 9.1e-12 | 9.1e-12 | 1.8e-12 | 53.4 s | 26.3 s |
| 48 (144) | 1.2e-9 | 1.2e-9 | 2.1e-11 | 1.8e-12 | < 1e-13 | 210 s | 64 s |

- **Extensivity.** At a fixed truncation step the error per water is
  constant: 2.2-2.5e-11 Ha per water from 48 to 144 atoms (the `1e-4`
  column).
- **Size consistency.** Cholesky vectors are grouped only within one
  connected piece of the Schwarz pair graph, so no group spans fragments
  too far apart to share a pair. Two 15-water chains (75 occupied orbitals
  each, not a multiple of the 16-vector group) 500 Å apart, `tol = 1e-3`,
  tight SCF convergence: local minus dense 2.866e-8 Ha against 2.867e-8 for
  twice one chain (1e-11 apart). At 60 Å they are 1.1e-9 apart (8.1e-9
  before the grouping change): the chains' own interaction shifts the
  density, and elements near the truncation thresholds move. The truncation
  step is chosen for the whole molecule, so two fragments together can take a
  tighter one than each alone. Every difference stays far inside `tol`; the
  route is size consistent to within its tolerance, not exactly.
- **Open shell.** The 16-water chain cation (UKS PBE0, doublet) at
  `tol = 1e-6`: −8.1e-9 Ha.
- **Range-separated hybrids.** See the next section.
- **Compact clusters.** In a 3×3×3 block of 27 waters (81 atoms) every
  group's support is most of the molecule, so there is nothing to save: leave
  the key unset.

The scaling gain is on extended systems: on these chains the reduction grows
about N² against the dense route's N⁴, so RI-K per iteration at 144 atoms
went from 14.5 s to 1.5 s in earlier same-box runs. The auxiliary index stays
global here; `ri_k_local_aux` (below) bounds it too.

**Related methods.** The closest published method is the LK exchange of
Aquilante, Pedersen & Lindh (2007, MOLCAS/OpenMolcas): Cholesky orbitals with
Cholesky or density-fitted integrals and per-element screening bounds. The
CDD factor and its locality are from Zienau, Clin, Doser & Ochsenfeld (2009),
and its use inside a density-fitted contraction from RI-CDD-MP2 (Maurer, Clin
& Ochsenfeld 2014). Local density fitting of the auxiliary index, which only
`ri_k_local_aux` does, is in Polly, Werner, Manby & Knowles (2004), Sodt, Subotnik
& Head-Gordon (2006) and Köppl & Werner (2016); occ-RI-K (Manzer et al. 2015)
and concentric atomic density fitting (CADF-K, Hollman, Schaefer & Valeev)
compress K in other ways. The attenuated (erfc) fitting metric (Jung, Sodt,
Gill & Head-Gordon 2005; used locally by Luenser, Schurkus & Ochsenfeld 2017)
was tested for this route and not used: at ω = 0.1-0.3 its fit coefficients
for HF exchange were no more local than the Coulomb metric's (cutting them at
8 Å cost about 8 mHa on a water chain).

### Range-separated hybrids under `ri_k_local`

A range-separated functional's exchange, `c_sr K[erfc(ωr)/r] + c_lr K[erf(ωr)/r]`,
is fitted by two tensors. With `ri_k_local` unset both are held aux-major, as
before, and nothing changes. Set, both are held pair-major and take the local
route.

- **The fit** is the default route's for each half. The `erfc` tensor is
  dressed with the certified Cholesky factor. The `erf` metric has near-null
  modes in every JK-fit basis, so its tensor is dressed with the kept
  eigenmodes (`λ^{-1/2} Uᵀ`, the same cut as before) and holds only those rows:
  77% of the auxiliary functions at ω = 0.3 on a water chain.
- **One tolerance.** Each half is held to `tol / max(1, |c_sr| + |c_lr|)`, so
  the two bounds, weighted by the functional's coefficients, add up to at most
  `tol`. As for the Coulomb route, the bound is rigorous for each K build at
  its density and covers the local truncation only: not the RI fit, and not
  the pair screen (`integral_thresh`; it moves K by about 2e-12 at the default).
- **The guess iteration** builds K from the guess density's eigenfactor, as
  the Coulomb route does, instead of through the `naux · n³` density path.
- **Short memory.** A pair-major tensor holds both triangles. When the two do
  not fit the memory budget together, half of each is kept, in memory, on disk
  or recomputed, and read a band of auxiliary rows at a time. The run prints and
  records it. The local route, its truncation and its bound are the same; the
  energy moves by rounding.
- **Several MPI ranks.** Each rank holds its share of the auxiliary rows of both
  tensors, whole or in bands. The truncation is planned from the rows of all
  ranks, so it is the one-rank run's.

Measured, ωB97X / def2-SVP / `def2-universal-jkfit`, same water chains,
`energy_conv = 1e-9`, CLI, 4 threads, 15 GB box (2026-12-22). Errors are
against the pair-major route run dense; the unset route differs from that
by up to 4e-10 Ha, which is the rounding of its `V^{-1/2}` dressing for `erf`
(reordering the atoms of a water dimer moves its K by 1.6e-10 relative, and
the kept-modes one by 7e-14).

| waters (atoms) | error, `tol` 1e-4 | error, 1e-6 | wall, unset | wall, pair-major dense | wall, 1e-6 |
|---|---|---|---|---|---|
| 16 (48) | 7.4e-9 | 2.6e-10 | 24 s | 9.4 s | 9.3 s |
| 24 (72) | 2.2e-8 | 6.3e-12 | 107 s | 32 s | 24 s |
| 32 (96) | 3.5e-8 | 7.5e-12 | 406 s (spills to disk) | 81 s | 38 s |
| 48 (144) | 1.3e-9 | 1.3e-11 | not run | 320 s | 91 s |

- **Extensivity.** The bound is on each build's exchange energy for the whole
  molecule, not per atom; in the table the converged total-energy error also
  stayed under `tol` as the chain grew, a measured result, not a proven one
  (see above). Per water, the error at `1e-6` is
  2.4-2.7e-13 Ha from 72 to 144 atoms (1.6e-11 at 48, one step looser). At
  `1e-4` it rises from 4.6e-10 at 48 atoms to 1.1e-9 at 96, then falls to
  2.7e-11 at 144, where the bound needed a tighter step.
- **Size consistency** holds to within the tolerance, as for the Coulomb
  route. A group never spans two separated fragments, so at the same schedule
  step the errors add: two 3-water chains 500 Å apart at `2e-3` move by twice
  what one moves at `1e-3`, to 2e-13 Ha. At one tolerance for both, the pair
  has twice the bound and can take a tighter step, so the changes can differ
  by up to the tolerance. Two 15-water chains 500 Å apart move by 3.07e-8 Ha
  at `1e-3` and 1.73e-8 at `1e-4`, against 3.12e-8 and 1.77e-8 for twice one,
  and by 9e-12 against 4.9e-10 at `1e-6`.
- **Other functionals**, 16 waters at `1e-6`: CAM-B3LYP 1.2e-10 Ha, HSE06
  1.3e-12 Ha. Open shell: the 12-water cation (UKS ωB97X, doublet) below 1e-12.
- **Compact clusters** get no locality gain: in an 18-water block (54 atoms)
  the dense K on the pair-major tensors took the run from 43 s to 22 s, from the
  layout and the guess iteration alone. A 27-water block (81 atoms) needs
  11.5 GB for the two tensors, did not fit, and ran as before (261 s unset,
  274 s set).

### Nearby auxiliary fits (`ri_k_local_aux`)

Off by default. `[scf] ri_k_local_aux = true` beside `ri_k_local = <tol>`
(library `RhfConfig::with_ri_k_local_aux`; `FERRIC_RI_K_LOCAL_AUX=1` with
`FERRIC_RI_K_LOCAL`) also makes the fit local. `false` turns it off whatever the
variable holds. Without a tolerance it is an error. It covers Hartree–Fock and global hybrids, closed and open shell, on one
MPI rank; range-separated hybrids keep the `ri_k_local` route.

**What it does.** Local RI-K still lets every group of density vectors meet
every auxiliary function. Here a group of up to five neighbouring Cholesky
vectors is fitted, in the Coulomb metric, with the auxiliary functions of a
domain around it only, and `K = Σ_g Z_gᵀ Z_g`. This is the local density
fitting of Polly, Werner, Manby & Knowles (2004) with Cholesky vectors of the
density in place of localized orbitals. An auxiliary atom's distance is counted
from the group's whole support, further by 1 Å for each factor of e that the
nearest support atom's weight lies below the largest. No three-index tensor of
the molecule is formed: the integrals each domain needs are kept while the
memory budget has room and recomputed beyond that. J is built separately, from a
stored tensor while that takes at most half the budget and by Split-RI-J beyond.

**The sign of the error is known.** A smaller domain is an orthogonal
projection of the same fit, so `K_global − K` and `K` are both positive
semidefinite. The energy therefore lies above the global fit's for every
density, up to the truncation bound below, and the collapse that robust
pair-atomic fits can suffer (Merlot et al. 2013) cannot happen.

**The size of the error is measured, not proven.** Half of `tol` goes to the
truncation of the density factor and carries a rigorous bound like the one
above. The other half goes to the fit, and that half is an estimate: with the
functions ordered by distance, each build knows exactly what every 1 Å shell of
its domains adds to the exchange energy, and takes the outermost 3 Å, scaled by
what an earlier, wider build of the same run measured, for what lies beyond. A
build whose estimate exceeds its half runs again with wider domains. The radius
is thus set by `tol` and not by the user. While the density still moves by more
than 0.01 (largest element) the fit may miss its half by up to 1000 times;
builds near convergence may not. If a rigorous bound matters more than the cost,
use `ri_k_local` alone.

**When to use it.** On long molecules, from about 48 waters in a chain. With the
key set, every size takes it. On a compact molecule a domain is most of the
molecule and this route is slower than the global fit (about six times per build
on a 3×3×3 block of 27 waters). An SCF that cannot take it (several MPI ranks, a
range-separated hybrid, f32 storage, exact or COSX exchange, or the second-order
runs below) uses the global fit and prints one warning per process.

Measured, PBE0 / def2-SVP / `def2-universal-jkfit`, water chains 2.85 Å apart,
`energy_conv = 1e-8`, `density_conv = 1e-7`, CLI, 4 threads, 15 GB of memory
(2026-12-22; whole-run wall times on a shared box: up to 64 waters the four runs
of a row were made one after another, and repeats at other times differ by up
to 25%; error against `ri_k_local` alone, whose own error is below 1e-10 Ha):

| waters (atoms) | `tol` 1e-5: `ri_k_local` alone | nearby | error | `tol` 1e-6: `ri_k_local` alone | nearby | error |
|---|---|---|---|---|---|---|
| 48 (144) | 51 s | 41 s | +4.8e-7 Ha | 59 s | 60 s | +4.8e-8 Ha |
| 64 (192) | 110 s | 73 s | +6.7e-7 Ha | 117 s | 116 s | +4.9e-8 Ha |
| 96 (288) | needs 230 GB of disk | 200-253 s | no reference | needs 230 GB of disk | 263 s | no reference |
| 128 (384) | not run | 428 s | no reference | not run | not run | not run |

The gain is the reach: K's integrals took 2.5 GB at 96 waters, where the global
fit's tensor does not fit. While that tensor fits in memory, `ri_k_local` alone
is as fast at `1e-6` and has the smaller error.

- **Scaling.** The exchange contraction is linear: with `tol` = 3e-7 Ha per
  water it takes 0.46, 0.96, 1.53 and 1.96 s per build at 32, 64, 96 and 128
  waters (N^1.05). At one `tol` for the whole molecule the domains widen
  slowly with it (N^1.3 from 48 to 128 waters at `1e-5`). Whole runs are not
  linear. Planning the groups (dense matrix products and the pivoted Cholesky
  factor) grows as N^2.4 and takes 0.9 s of a 3 s build at 128 waters;
  Split-RI-J is nearly quadratic and costs more than K from 96 waters on
  (11 s per build at 128); diagonalization is cubic.
- **Extensivity.** With `tol` = 3e-7 Ha per water the error per water is
  7.8e-9, 8.7e-9 and 1.05e-8 Ha at 16, 32 and 64 waters.
- **Size consistency.** A 14-water chain with an N₂ at its end has 77 occupied
  orbitals, which do not fill groups of five. Alone it loses 3.355e-7 Ha at
  `1e-5`; two of them at `2e-5` lose 6.712e-7 Ha 60 Å apart, twice that to
  2e-10 Ha, and 6.888e-7 Ha 14 Å apart. No group spans two pieces of the
  Schwarz pair graph. As for `ri_k_local`, additivity holds to within `tol` and
  not exactly: the tolerance and the radius are the whole molecule's.
- **Smoothness.** Moving one water of a 16-water chain by 0.2 Å in 0.02 Å steps
  at `tol = 1e-5` changes the error from 4.05e-7 to 3.96e-7 Ha, with no step
  above 3e-9 Ha.
- **Forces.** Analytic gradients and Hessians use the global fit, at its cost,
  on the nearby SCF's density, so they match the nearby energy only to the size
  of its error. On the 48-water chain (RHF/def2-SVP, `tol = 1e-5`, energy
  +2.3e-6 Ha) no gradient component moves by more than 1.4e-7 Ha/Bohr from the
  global fit's. Along one oxygen coordinate, central differences of the two
  energies differ from the two gradients by amounts 1.6e-7 Ha/Bohr apart.
  Nothing bounds this; set `ri_k_local_aux = false` for a tight optimization.
  RI-MP2-family gradients have not been measured with it. OO-RI-MP2's RI-JK
  reference takes the key; the others' take only `FERRIC_RI_K_LOCAL_AUX`. For
  these gradients set the key to `false` and unset the variable.
- **Open shell.** The 16-water chain cation (UKS PBE0, doublet) at
  `tol = 1e-5`: +2.5e-6 Ha, 79 iterations against 73.

Runs set to take Newton, augmented-Hessian or TRAH steps, or to check or descend
a stability, keep the `ri_k_local` route: their solvers need one linear
operator, and here every density picks its own domains.

## Dispersion correction: D3(BJ)

**What it is.** Grimme's D3 with Becke–Johnson damping, a post-SCF pairwise
correction, implemented natively in Rust: the two-body term, plus the
Axilrod–Teller–Muto three-body term when its scale `s9` is nonzero. `s9`
defaults to 0 (off), the reference default for a named functional
(simple-dftd3 without `--atm`).

**Run it.** `[dft] dispersion = "d3bj"` on `method.kind = "ksdft"`
(`examples/water-pbe-d3bj.toml`); `"d3bj(b3lyp)"` borrows another functional's
fitted damping parameters. Python: `run_dft(..., dispersion="d3bj")`, or
`ferric.d3bj_energy(mol, functional, s9=0.0)` for the correction alone;
`s9=1.0` adds the three-body term. The CLI and `run_dft(dispersion=...)` use
`s9 = 0`.

**Scope.** The damping parameters are fitted per functional, so the key is
refused on any method other than `ksdft`. Tabulated functionals, each equal
to simple-dftd3 1.6.0's rational-damping entry: BLYP, BP86, B97-D, PBE, PBE0,
revPBE, B3LYP, TPSS, TPSS0, B2PLYP, BHLYP, SCAN, r2SCAN, ωB97X. M06-2X has no
D3(BJ) fit (only zero-damping D3(0)) and is an error. The `wb97x` row is
ωB97X-D3(BJ) (Najibi and Goerigk, JCTC 14, 5725 (2018)): D3(BJ) fitted to
replace the VV10 term of ωB97X-V, so it belongs to ωB97X-V's functional
without VV10, not to the 2008 ωB97X (libxc `HYB_GGA_XC_WB97X`). It is not
ωB97X-D3 (Lin, Li, Mao and Chai, JCTC 9, 263 (2013)), a separate functional
fitted with zero damping, nor ωB97X-D (Chai and Head-Gordon, 2008).
ferric cannot run ωB97X-D3(BJ) as published: `functional = "wB97X-V"` with
`dispersion = "d3bj"` finds no `wb97x` row (the lookup uses the functional's
own name), and `dispersion = "d3bj(wb97x)"` adds D3(BJ) on top of the VV10
term instead of replacing it. ferric has no ωB97X-V-without-VV10 functional,
so the `wb97x` row is tabulated for comparison with simple-dftd3 only.
`task = "optimize"` works (the D3
gradient is implemented; `ferric-d3/tests/gradient_vs_fd.rs`), and so does
`task = "frequencies"` on RKS, UKS and ROKS: see
[Frequencies with dispersion](#frequencies-with-dispersion).

**Accuracy.** Energy and analytic gradient agree with simple-dftd3 1.6.0
with the three-body term off and on, on nine molecules from water to benzene
and CHBr3: 1.2e-13 Ha and 5.5e-13 Ha/Bohr on the totals, 2.6e-15 Ha on the
three-body part (`ferric-d3/tests/vs_reference_dftd3_atm.rs`). The three-body
term is 0.1% of the two-body energy at benzene and grows with size. Unlike
simple-dftd3, no real-space cutoff is applied (it drops triples beyond
40 Bohr), and the triple sum costs O(N³).

## Dispersion correction: MBD@rsSCS

**What it is.** The many-body dispersion energy of Ambrosetti et al. 2014
(range-separated self-consistent screening), added post-SCF. Its per-atom
inputs are Tkatchenko–Scheffler free-atom α, C6 and R_vdW scaled by Hirshfeld
volume ratios v_A / v_A^free of the converged SCF density; the free-atom
volumes come from live free-atom SCFs in the same basis. The free atom is
spherical and not spin-polarised, the convention of FHI-aims. It takes the
molecule's functional if that is semi-local, the parent of a hybrid (PBE for PBE0
and HSE06), or LDA where there is no parent. The output names it. It is solved
for the isolated atom: point charges, external fields, implicit
solvent, polarizable sites and cDFT constraints of the molecular run are not
applied to it. The
model itself is described under
[Polarizabilities and dispersion coefficients](./rpa-gw.md#polarizabilities-and-dispersion-coefficients).

**Run it.** `[dft] dispersion = "mbd"` on a Kohn–Sham SCF
(`examples/water-pbe-mbd.toml`) uses the β published for `[dft] functional`
(PBE 0.83, PBE0 0.85, HSE06 0.85); `"mbd(pbe0)"` uses another functional's β.
Any other functional is an error, not a default β. The printout gives
`E(KS-DFT)`, `E(MBD@rsSCS)` with β and the functional, and the corrected
total; the JSON run log's `run_end` record carries the corrected total as
`energy`, with `scf_energy` and a `dispersion` object (`model`, `params`,
`energy`, `beta`, `volume_ratios`) in `extra` (D3(BJ) runs log the same
object without `beta` and `volume_ratios`). UKS/ROKS energy runs, which write
no `run_end` record, write a `dispersion` record with the same fields. Python:
`run_dft(..., dispersion="mbd")`, which also reports `DftResult.volume_ratios`.

**Gradient.** `task = "optimize"` on an RKS, UKS or ROKS reference and
`run_dft(with_gradient=True)` add the exact analytic MBD@rsSCS gradient: the
explicit dependence on the nuclear positions, and the dependence through the
Hirshfeld volumes, including how the SCF density itself responds to the
displacement. That response is the orbital relaxation, obtained from one
coupled-perturbed Kohn–Sham (Z-vector) solve per gradient; it costs about as
much as a few SCF iterations. On a UKS reference the solve is coupled across
the α and β orbital rotations (Coulomb couples the spins; exchange and the XC
kernel are spin-resolved), and the orthonormality of each spin's occupied
orbitals enters separately. On a ROKS reference the solve runs over the three
rotation blocks of the shared orbitals (closed→virtual, open→virtual,
closed→open) with the exact restricted-open-shell orbital Hessian, and the
closed and open orbitals are kept orthonormal as one set, which adds a
closed–open cross term to the orthonormality contribution. The volumes are
integrated on a lattice anchored to the molecular centroid, and its motion is
part of the gradient. Against finite differences of the full SCF + MBD
calculation at 6-31G the gradient agrees to 6e-9 Hartree/Bohr for H2O with
PBE, PBE0, HSE06 and PBE with RI-J, and to 9e-10 for NH3; the orbital
relaxation alone is 1.0e-5 for H2O (11.5% of the largest MBD component). For
UKS doublets and a triplet (NH2, OH, O2 at 6-31G with PBE, PBE0 and HSE06) it
agrees to ≤ 1.9e-9, and to 6e-9 for OH with PBE + RI-J and PBE0 + RI-JK,
against an orbital relaxation of 3e-6–1e-5. For ROKS doublets and triplets
(HCO, NH2, CH2, O2 at 6-31G) it agrees to ≤ 2.1e-11 with PBE and PBE0, ≤ 4.5e-10
with HSE06 and 7.5e-9 for HCO with PBE + RI-J, against an orbital relaxation
of 2.7e-6–9.8e-6. For a linear radical whose state breaks the cylindrical
symmetry (²Π: OH, NO, CH), a rotation of the electrons about the molecular
axis is an orbital rotation that leaves the energy unchanged, so the orbital
Hessian has a null mode; only the anisotropy of the XC grid gives it a small
eigenvalue of either sign. The UKS and ROKS Z-vectors detect it on linear
molecules and solve on its complement, which is exact for a property that is
symmetric about the axis. On OH, NO and CH (STO-3G and 6-31G, PBE and PBE0)
the gradient agrees with finite differences of the full pipeline to
7e-12–5e-11 Hartree/Bohr. A state with any other negative or near-null
orbital-Hessian direction is still refused (the UKS-PBE CH state is a saddle
point and is refused). The relaxation term needs an LDA, GGA or hybrid-GGA
functional without VV10, no implicit solvation, polarizable embedding or cDFT
constraints, and integer aufbau occupation (no MOM). With COSX exchange the
overlap fit must be off (`cosx_overlap_fit = false`); the UKS-PBE0 + COSX
gradient on NH2/STO-3G agrees with finite differences of the full pipeline to
2.3e-11. Other setups are refused rather than given an
approximate gradient. Python's `run_dft` is closed-shell only; open-shell
frequencies with MBD@rsSCS run through the CLI or `run_frequencies`.

## Frequencies with dispersion

**What it is.** Harmonic frequencies on the dispersion-corrected surface
E(KS) + E(disp), on an RKS, UKS or ROKS reference.

D3(BJ) depends on the geometry only. Its Hessian is analytic
(`ferric_d3::d3bj_hessian`, derivation in `book/src/25-dispersion/01-d3bj.md#d3bj-hessian`). The run takes the Hessian route it would take without
dispersion and adds the D3(BJ) Hessian: under `hessian = "auto"`, the analytic
moving-grid KS Hessian (RKS or UKS; LDA, GGA, pure or global hybrid; ECPs
allowed) plus the D3(BJ) Hessian, with no gradient evaluations. Where no
analytic KS Hessian applies (ROKS, meta-GGA, VV10, range-separated hybrids),
`auto` differences the KS + D3(BJ) gradient. An explicit
`hessian = "analytic-moving-grid"` on one of those references is refused
before the SCF. The ATM three-body term (`s9 != 0`, Rust API only) has no
Hessian and is refused.

MBD@rsSCS follows the density. Its Hessian is the central difference of the
corrected analytic gradient: at each of the 6N displaced geometries the SCF
of that reference is converged, the KS gradient and the MBD gradient are
evaluated there, and their sum is differenced. The MBD gradient is the exact
one above, with the Z-vector of the reference solved (RKS, UKS or ROKS), so
the response of the Hirshfeld volumes to the displacement, through the SCF
density, is in the Hessian. With MBD, `[frequencies] hessian = "analytic"` and
`"analytic-moving-grid"` are errors and `"auto"` runs finite differences.

**Run it.** `[dft] dispersion` with `method.task = "frequencies"` on a KS
SCF: `ksdft`, or `rhf`/`uhf`/`rohf` with `[dft] functional`. The printout gives the corrected `energy`, `E(KS-DFT)`
and the dispersion energy at the input geometry, and the JSON run log gets a
`dispersion` record with the same fields as an energy run. Python:
`run_frequencies(mol, basis, xc="PBE", dispersion="d3bj")`, which reports
`.e_dispersion` and the corrected `.energy`; `reference="uhf"` or `"rohf"`
selects UKS or ROKS.

**Accuracy.** For PBE/STO-3G water, the D3(BJ) part of the Hessian agrees
with 4-point second differences of the D3(BJ) energy to 5.3e-9 Hartree/Bohr²
(largest element 1.9e-5), and the resulting frequencies with those of the KS
Hessian plus that independent D3 Hessian to 1e-5 cm⁻¹. The MBD@rsSCS part
agrees along three fixed directions with second differences of the full
SCF + MBD energy to 1.5e-6 Hartree/Bohr² (0.8% of the largest curvature, 2.0e-4).
That figure is set by noise in the energy differences, not by the Hessian
construction. A gradient without the orbital-relaxation term misses by 3.2e-5.
Dispersion leaves the Hessian's asymmetry (7.6e-6 Hartree/Bohr² for
PBE/6-31G water) and the projected translation/rotation modes (below 1e-4
cm⁻¹) where they are without it.

On open shells (PBE/STO-3G, bent NH2 doublet on UKS, HCO doublet on ROKS), the
D3(BJ) part agrees with 4-point second differences of the D3(BJ) energy to
3.7e-9 and 6.5e-9 Hartree/Bohr² and the frequencies to 9.4e-6 and 3.0e-5 cm⁻¹;
the D3 Hessian obeys the translational sum rule to 1e-11 and the rotational one
(with the D3 gradient) to 3e-9. The MBD@rsSCS part agrees along three fixed
directions with 5-point second differences of the full SCF + MBD energy to
≤ 4.8e-8 Hartree/Bohr² for UKS NH2 and CH2 (triplet) and ROKS HCO and CH2,
against curvatures of 6e-5–2e-4; without the orbital-relaxation term the
misses are 8.3e-7–1.6e-5. A correction that does nothing reproduces the plain
UKS or ROKS finite-difference Hessian bit for bit.

The shifts are small for a single molecule. For PBE/6-31G water at its
uncorrected PBE minimum (1594.35, 3500.27 and 3669.29 cm⁻¹), D3(BJ) shifts
the three modes by +0.006, −0.077 and −0.095 cm⁻¹, and MBD@rsSCS by +0.107,
−0.406 and −0.516 cm⁻¹.

## Scalar relativity: X2C-1e

`[scf] relativistic = "x2c1e"` (Python `relativistic="x2c1e"` on `run_rhf`,
`run_uhf`, `run_rohf`, `run_dft`/`run_ksdft`, `run_uks`, `run_roks`) replaces
`T + V` by the spin-free X2C-1e core Hamiltonian before the SCF: the
one-electron Dirac equation of the nuclear potential is decoupled in the
uncontracted basis (one shell per unique exponent and angular momentum) and
contracted back, with c = 137.03599967994 a.u. These are the settings of
PySCF `scf.RHF(mol).sfx2c1e()`. The two-electron interaction and property
operators stay nonrelativistic (no picture change), and the guesses (SAD,
MINAO, `basis2`) are nonrelativistic starting points only. The certificate
lists `x2c1e` among its approximations and grades the run Ungraded; post-SCF
certificates inherit it.

| Check | System | Result |
|---|---|---|
| Driver vs block (constant Fock hook `h_X2C − h_NR`, `E = Tr[D dH]`) | HBr / cc-pVDZ RHF; HBr⁺ UHF, ROHF, UKS/PBE | 4.6e-13 to 9.1e-13 Ha (bar 2e-10) |
| RHF vs PySCF `sfx2c1e()` | HBr, H2Se at cc-pVDZ and uncontracted cc-pVDZ | 6.7e-11 to 1.6e-10 Ha (bars 2.2e-10 to 2.3e-10); X2C shifts −21.9 to −32.0 Ha |
| RI-MP2 on the X2C reference vs PySCF DF-MP2 | HBr / cc-pVDZ, `cc-pvdz-ri` | E_corr within 1.3e-11 Ha; X2C moves E_corr by 1.3e-3 Ha |
| `None` | RHF, UKS, ROHF | energy bit-identical to the build without the option |

What runs on an X2C reference: the SCF energies above, and post-SCF energies
that read only the orbitals and orbital energies (CLI kinds `rimp2`,
`scs-mp2`, `ccsd`, `ccsd(t)`). What is refused, with a message naming
`relativistic = "x2c1e"`: analytic and finite-difference gradients, Hessians
and frequencies, CLI `task = "optimize"`/`"frequencies"`, Python
`with_gradient=True`, `run_optimize`/`run_frequencies(scf_relativistic=)`,
saddle and IRC searches, Z-vector relaxed gradients, orbital-optimized MP2
(it rebuilds the nonrelativistic core Hamiltonian), periodic cells, and CLI
kinds outside the list above (`casscf` and `nevpt2` rebuild `h`). An atom
carrying an ECP is an error: the ECP already holds the core's scalar
relativity.

## Implicit solvation

Two independent implementations. Both are threaded uniformly through RHF, UHF,
ROHF and the KS variants, and both leave the energy bit-identical to vacuum
when unset.

| Model | What it is | How to run it | Anchor |
|---|---|---|---|
| **IEF-PCM** (`ferric-pcm`) | Integral-equation PCM; modified Bondi radii (H 1.10 Å), atom-centred Lebedev spheres | CLI `[pcm] solvent = "water"` (or `epsilon`), energy runs of `rhf`, `uhf`, `rohf`, `ksdft`, `rpa` and `pdep-rpa` (`examples/water-pcm.toml`), and `task = "optimize"` for `rhf`, `uhf`, `rohf` and `ksdft`. Python `run_rhf(..., solvent=78.4)` or a solvent name; also `run_rpa` and `run_pdep_rpa`. | water / STO-3G, ε = 78.4: −3.813 vs PySCF IEF-PCM −3.8228 kcal/mol |
| **COSMO** (`ferric_scf::cosmo`) | Conductor-like screening | CLI `[cosmo] epsilon = 78.39` | water / cc-pVDZ, ε = 78.39: −5.955 vs PySCF COSMO −5.94 kcal/mol (`ferric-scf/tests/cosmo_water.rs`) |

Neither has cavitation, dispersion or repulsion terms. IEF-PCM has an
analytic nuclear gradient (`ferric_pcm::pcm_gradient`: the tessera-charge
potential term plus the S/D/area response term, switching-function
derivatives included; equations in `book/src/22-implicit-solvation/04-gradient.md#gradient-derivative`), added
to the RHF, UHF, ROHF and KS gradients whenever `RhfConfig.pcm` is set. It
matches PySCF IEF-PCM `nuc_grad_method()` to 7e-11 Ha/Bohr on PySCF's
302-point cavity and finite differences of the solvated SCF energy to
3e-7 Ha/Bohr. It needs the cavity built from the molecule (an injected
`PcmConfig::cavity` is refused). There is no PCM Hessian: frequencies with
`[pcm]` are refused. COSMO has no gradient term and no Hessian: every
analytic-gradient entry (the SCF gradient dispatchers, `optimize_geometry*`,
`optimize_qmmm`, finite-difference frequencies, and CLI `task = "optimize"` or
`"frequencies"` with `[cosmo]`) refuses a COSMO SCF with "COSMO has no analytic
gradient; use [pcm] ... or finite differences". COSMO is energy-only; use
`[pcm]` for geometry work. An unknown solvent name is an error, not a silent
vacuum.

## Gradients, optimization, frequencies, transition states

**Gradients.** Analytic nuclear gradients for RHF, UHF, ROHF and KS-DFT
(including meta-GGA, with grid response), checked against finite differences
and, for DFT, against PySCF. RI-MP2, SCS-MP2 and the attenuated
variants also have analytic gradients, on RHF and UHF references
([The MP2 family](./mp2.md)).

**Optimization.** `method.task = "optimize"` for `rhf`, `uhf`, `rohf`,
`ksdft`, `rimp2`, `scs-mp2`, `att-rimp2`, `scs-mp2-2terfc`, `oo-rimp2`, `rpa` and `pdep-rpa`
(`examples/h2_opt.toml`, `examples/h2-lda-opt.toml`); on an open-shell
molecule all of these but `rhf`, `oo-rimp2`, `rpa` and `pdep-rpa`. Python `ferric.run_optimize` covers
the same SCF and MP2 routes (`reference=`, `xc=`, `dispersion=`, `solvent=`,
`method="rimp2"`, `"scs-mp2"` (with `c_os=` / `c_ss=`) or `"oo-rimp2"`)
through the same library drivers. The SCS-MP2 gradient is the relaxed RI-MP2
gradient with the pair weight `(c_os + c_ss) t − c_ss t̄` in place of
`2t − t̄` (derivation in `book/src/15-correlated-gradients/02-rimp2-gradient.md#rimp2-gradient-scs-mp2`), checked against
finite differences of the SCS-MP2 energy.

**Harmonic frequencies.** `method.task = "frequencies"` for `rhf`, `uhf`,
`rohf` and `ksdft` (`examples/water-frequencies.toml`,
`examples/nh2-rohf-frequencies.toml`); Python
`ferric.run_frequencies(mol, basis_name, reference="rhf", xc=...)`. Mass-weighted,
translations and rotations projected out. The Hessian is:

- **Analytic** for closed-shell RHF and for UHF of any multiplicity, with
  exact four-centre J/K or with density-fitted J and/or K (`df_j_aux` /
  `df_k_aux`, Coulomb operator, no external potential on the fitted
  routes, a well-conditioned fitting metric), no solvent or polarizable
  embedding, and a basis up to f functions (RHF and UHF also with an ECP, on
  the fitted routes too, and with exact J/K also with fixed external point or
  smeared charges, or a uniform field),
  and for ROHF with exact four-centre J/K or RI-J / RI-K, an ECP allowed, no
  external potential and a basis up to f functions:
  one SCF plus a coupled-perturbed HF solve per nuclear coordinate (for UHF,
  one solve coupling the α and β orbital rotations; for ROHF, one solve over
  the closed-virtual, open-virtual and closed-open rotations). This
  needs a libint2 with second derivatives (the build
  `scripts/install-libint.sh` installs).
- **Analytic on the moving grid** for closed-shell Kohn-Sham (`ksdft`, or
  `rhf` with a functional) and UKS: LDA and GGA functionals, pure or global
  hybrid, exact or density-fitted J and K, Becke weight response included, so
  it is the Hessian of the surface the KS gradient differentiates. One SCF plus
  a coupled-perturbed KS solve (all nuclear coordinates solved together, one
  J/K integral pass per iteration).
- **Central finite differences of the analytic gradient** everywhere else
  (ROKS, meta-GGA, VV10, range-separated hybrids, KS with an
  external potential, `[dft] dispersion = "mbd"`, RI J/K with an
  external potential or an ill-conditioned fitting metric, solvent, polarizable
  embedding, g functions, ROHF with an external potential): 6N gradient
  evaluations. The displacement `[frequencies] delta` (default 5e-3 Bohr) is a
  real accuracy knob; the printed Hessian asymmetry, zero in exact arithmetic,
  is the check that it and the SCF thresholds suit the system.

`[frequencies] hessian` (Python `hessian=`) selects it: `"auto"` (default,
analytic where it applies, the moving-grid Hessian for closed-shell KS
and UKS),
`"analytic"` (the Hartree-Fock analytic Hessian; an error where it does not
apply, including every KS reference), `"analytic-moving-grid"` (the
KS one, RKS or UKS; an error where it does not apply) or `"fd"`. The output
names the one that ran (`Hessian = analytic`, `analytic-moving-grid` or
`finite-difference`; Python `.hessian_source`).

The moving-grid KS Hessian agrees with `"fd"` up to the finite-difference
error: ≤ 5e-7 cm⁻¹ against Richardson-extrapolated FD at a tight SCF
(`density_conv` 1e-11) on water / STO-3G, for one SCF plus a
coupled-perturbed KS solve instead of 6N gradients. Against the default
`"fd"` (step 5e-3 Bohr, default SCF), which `"auto"` ran for KS before, the
wavenumbers move by ≤ 0.071 cm⁻¹ (water / STO-3G, LDA, PBE, B3LYP). Under
`"auto"`, ROKS, meta-GGA, VV10, range-separated hybrids,
external potentials, `[dft] dispersion = "mbd"`, COSX, implicit solvent,
fractional occupations and MOM run finite differences; `"analytic-moving-grid"`
refuses them before the SCF. The size of the system does not enter: the
response keeps the orbitals on the grid (MOs × grid points × 4 for a GGA, 8
bytes each, per spin) in memory when the budget holds them, else on scratch
disk, else it recomputes them, and the Hessian has the same bits each way.

For UKS, `"auto"` takes the analytic Hessian at every size: measured
(def2-SVP, default grid, exact J/K, 6 cores, wall seconds including the SCF,
median of 3 where shown) it is 2.4 to 4.4 times faster than `"fd"`:

| radical | atoms | basis functions | PBE analytic / fd | B3LYP analytic / fd |
|---|---|---|---|---|
| NH2 | 3 | 24 | 0.96 / 3.38 | 1.09 / 4.42 |
| CH3 | 4 | 29 | 1.56 / 6.16 | 1.77 / 7.69 |
| C2H5 | 7 | 53 | 10.1 / 27.0 | 12.6 / 35.2 |
| C6H5 | 11 | 109 | 103 / 330 (1 run) | 156 / 407 (1 run) |
| C4H9 | 13 | 101 | 96.9 / 266 (1 run) | 137 / 331 (1 run) |
| C9H11 | 20 | 181 | 763 / 2628 (1 run each) | — |

There is no crossover to place: the finite-difference route never won.

The coupled-perturbed KS solve applies the XC kernel to the occupied-virtual
rotations directly and contracts every density of a block in one pass over the
RI-J tensor; for closed-shell RHF and RKS the fitted K of the CPHF/CPKS blocks
is formed from a factored occupied half-transform, so one tensor pass serves a
whole block. Measured on butane with PBE, interleaved A B B A A B, three
repetitions each: the Hessian took 43.1 s on def2-SVP and 106.0 s on def2-TZVP
before the XC kernel change and 19.4 s and 40.3 s after it; the frequencies
agree to the printed 0.01 cm⁻¹ in all six cases.

The choice is made before the SCF. An error the analytic path raises after the
SCF (for ROHF: the stored spin Fock matrices differing from those rebuilt from
the final densities by more than 1e-4 Ha, which a loose `density_conv` can
cause; a response solve that does not converge; non-positive orbital curvature;
a first-order rotation above 10 rad/Bohr) is returned as an error under
`"auto"` too, never retried with finite differences; the same holds for the
moving-grid KS Hessian (a non-converged SCF included), with one exception: a
UKS coupled-perturbed solve that fails (non-positive orbital curvature or no
convergence) makes `"auto"` run `"fd"` instead, with a warning. The measured
case is OH (²Π): its β π hole rotates about the bond at no energy cost, an
exact zero mode of the orbital Hessian, and the solve meets a curvature of
−1.9e-10; `"analytic-moving-grid"` still reports that error.

### Thermochemistry and IR intensities

Every frequency run also reports ideal-gas thermochemistry and, for the SCF
kinds, IR intensities.

**Thermochemistry.** The rigid-rotor / harmonic-oscillator model, with the
conventions of PySCF `hessian.thermo`: translational, rotational,
vibrational and electronic E, H, S and G, and the heat capacities, at
`[frequencies] temperature` (K, default 298.15) and `pressure` (Pa, default
101325, one atmosphere). Linear molecules use one rotational constant. The
electronic entropy is `R ln(2S+1)`. Imaginary modes are left out of the
vibrational terms with a warning. The masses are those of the frequency
calculation (isotope-averaged standard atomic weights); the constants are
CODATA 2018.

The rotational symmetry number σ lowers the entropy by `R ln σ` (1.38
cal/(mol K) for σ = 2) and raises G by `RT ln σ`. ferric counts the proper
rotations that map the geometry onto itself, for every point group: 2 for water
or CO2, 3 for NH3, 12 for CH4 and benzene. Atoms count as matched within 0.01
Bohr, and isotopes are told apart. The output prints the number and says that it
was detected. If a tolerance of 0.1 Bohr gives a larger number, the geometry is
probably not fully optimized, and a warning names both. `[frequencies]
symmetry_number` overrides the count.

Python: `fr = ferric.run_frequencies(...)`, then
`fr.thermo(temperature=298.15, pressure=101325.0)`, with `symmetry_number=` to
override the count (`ferric.rotational_symmetry_number(mol)` gives it alone),
returns a dict of the parts (Hartree and Hartree/K per molecule; the
`.pyi` lists the keys). The CLI prints a table and writes the same numbers
to the `thermochemistry` field of the run log's `frequencies` record.

Checked against PySCF's `thermo` on the same Hessian, geometry and masses
(RHF/STO-3G water at 298.15 K and at 500 K, 2e5 Pa; linear CO2; UHF OH
doublet): every E, H, TS and G term agrees to 8e-13 Hartree once PySCF's
constants are set to CODATA 2018. With PySCF's own CODATA 2014 constants the
difference is 8e-9 to 1.5e-8 Hartree, from k_B.

**IR intensities.** The harmonic intensity of each mode in km/mol, from the
dipole derivative along the normal mode. The dipole derivative comes from
the analytic nuclear gradient of SCFs solved in a uniform field of ±1e-3
a.u. (`dμ/dR = −∂²E/∂F∂R`): six extra SCF + gradient evaluations at any
molecule size, with the SCF density threshold capped at 1e-9. The CLI adds
an `IR (km/mol)` column and writes `ir_intensities_km_mol` and the dipole
derivatives to the run log (`[frequencies] ir_intensities = false` skips
them). Python: `fr.ir_intensities()`, computed on the first call.

This covers `rhf`, `uhf`, `rohf` and `ksdft` (RKS, UKS, ROKS). The correlated
kinds (`rimp2`, `scs-mp2`, `oo-rimp2`, `rpa`, `pdep-rpa`) have no dipole derivative
in ferric: the CLI leaves the column out, and `ir_intensities = true` is an
error. With `[dft] dispersion` the modes come from the corrected Hessian and
the dipole derivative from the SCF alone.

Checked against a second route, central differences of the SCF dipole along
every Cartesian displacement, with a bar built from each route's
Richardson truncation estimate and measured SCF-noise bounds. On water/6-31G
(RHF, PBE) and OH/6-31G (UHF, ROHF, UKS-PBE) the two routes give dipole
derivatives within 7.5e-6 to 1.5e-5 e of each other, against bars of 2.2e-5
to 3.3e-5 e; the intensities agree to 1e-3 km/mol on modes of 1.7 to 98
km/mol. The field route meets the translational sum rule to 3e-9 e.

**Transition states and IRC (Python only, closed shell).**
`ferric.run_saddle(mol, basis_name, xc=...)` searches for a first-order saddle
by P-RFO, using two finite-difference Hessians with Bofill updates between
them; it costs `2(6N + 1) + (n_steps + 1)` gradient evaluations and refuses to
start from a geometry with no negative mode. `hessian="analytic"` (or `"auto"`,
which falls back to finite differences where the analytic Hessian does not
apply) swaps in the analytic RHF Hessian (with `xc`, `"auto"` takes the
moving-grid KS Hessian), which needs no displaced gradients;
`"analytic"` raises for KS `xc`, point charges / an external field, ECPs or a
basis above the libint second-derivative limit, `delta=` is only valid with
`"fd"`, and `result.hessian_source` says which ran. The default is `"fd"`. `result.is_transition_state()`
requires both convergence and exactly one imaginary frequency.
`ferric.run_irc(mol, basis_name, result.imaginary_mode)` then follows the
reaction path both ways to show which minima the saddle connects (measured
about 71 gradients per branch on NH3 inversion). Both refuse
multiplicity ≠ 1.

## Making it faster

Every SCF energy uses exact four-centre J and K unless you name something
faster. Three choices replace them:

| Choice | CLI `[scf]` | Python `run_rhf`, `run_dft`, `run_uks`, ... | What changes |
|---|---|---|---|
| RI-JK | `df_j_aux = "def2-universal-jkfit"`, `df_k_aux = "def2-universal-jkfit"` | the same two keywords | J and K are density-fitted. The first thing to try, for a pure functional above all: it needs `df_j_aux` only. |
| COSX | `k_builder = "cosx"`; with `df_j_aux` named as well it is RIJCOSX | the same keywords | K on a grid. For large basis sets on systems too big for RI-JK. |
| LinK | `k_builder = "link"` | the same keyword | Exact K with distant pairs skipped. Faster than the default builder from about 8 waters on; below that the default's in-core integral store is faster. |

The MP2-family kinds take RI-JK and RIJCOSX as `[scf] jk = "rijk"` or
`"rijcosx"` (Python `scf_jk=`), which also picks the fitting set; see
[MP2](./mp2.md#making-it-faster).

n-decane / def2-SVP, 4 threads, one run each:

| Functional | exact J and K | RI-JK | energy difference |
|---|---:|---:|---:|
| PBE | 14.0 s | 3.9 s | 2.4e-4 Ha |
| PBE0 | 14.0 s | 5.2 s | 1.6e-4 Ha |

Use one choice for every energy you subtract. The fitting error is an error in
the total energy that grows with the molecule; much of it cancels between
similar structures, and none of it cancels between a fitted and an exact
energy.

A named builder always runs. A builder next to a named `df_k_aux` asks for two
exchange builders and is an error.

## Choosing how exchange is built

Four ways to build K, measured on this code.
Butane, one thread; TZ is def2-TZVP (184 functions), QZ is def2-QZVP (528).

| `[scf]` setting | What it is | Exact? | Scope |
|---|---|---|---|
| `k_builder = "direct"` *(default)* | Schwarz-screened direct four-centre J + K, from the in-core ERI store where `eri = "auto"` takes it | yes | all SCF types |
| `k_builder = "link"` | LinK: pair-list-screened direct K, with J in the same pass; runs only when named | yes (== direct to 9e-12 Ha, butane/def2-SVP) | RHF, UHF, ROHF |
| `df_j_aux` / `df_k_aux` | density-fitted J and K (RI-JK) | fitting error, grows with size (see *Kohn–Sham DFT* above) | all SCF types |
| `k_builder = "cosx"` | seminumerical (COSX) K on a grid; with `df_j_aux` named this is RIJCOSX | grid-dependent error, see below | RHF/UHF/ROHF and their Kohn–Sham variants, Coulomb operator only; analytic gradient for all six (see below) |
| `jk = "rijk"` | RI-J + RI-K for the reference SCF of an MP2-family kind, on `jk_aux` | fitting error, below the RI-MP2 fit error on the matched set (see *MP2*) | MP2-family kinds; the default for their optimizations and frequencies, whose gradient checks its peak memory against `[memory] budget_gb` first |

**Which route runs.** RHF, UHF and ROHF and their Kohn–Sham variants take
J and K from one decision, made from `df_j_aux`, `df_k_aux`, `k_builder`, the
functional's exact-exchange mix and the spin case. The run's `SCF J/K` line,
the JSON log and the certificate state the route that ran, and the certificate
lists LinK or COSX only when they actually run. An omitted key means the same
in the CLI and in Python, for a closed and an open shell:

| Run | omitted `df_j_aux` | omitted `df_k_aux` |
|---|---|---|
| any energy | four-centre J | exact K |
| Kohn–Sham optimization, frequencies, MD | RI-J on `def2-universal-jkfit` | RI-K on `def2-universal-jkfit`; with a `k_builder` named, that builder |
| Hartree–Fock optimization, frequencies, MD | four-centre J | exact K |

`""` selects the exact route anywhere, and a basis name such as
`def2-universal-jkfit` the fit on it. "Exact K" is the four-centre builder, or
the one `k_builder` names. A pure functional has no K. A range-separated hybrid
has two exchange bands, short and long range: a fit is a pair of fitters on one
basis, and exact K builds each band from four-centre integrals (its two passes
make an exact iteration cost more than a global hybrid's). J does not depend on
the range-separation parameter ω.

A geometry run and an energy of the same Kohn–Sham input therefore differ by
the fitting error. To compare them, name the same `df_j_aux` and `df_k_aux` in
both.

In Rust, `solve_rhf`, `solve_uhf` and `solve_rohf` build exact J and K when the
fields of `RhfConfig` are unset, for every functional; `with_ks_fits()` names
the fits of a Kohn–Sham optimization.
`omega` tuning accepts a named `df_j_aux`.

**Time for one exchange build** (seconds, butane, one thread):

| Builder | What the time covers | def2-TZVP | def2-QZVP |
|---|---|---:|---:|
| direct | J and K together (one integral sweep) | not measured | 400 |
| LinK | K | being re-measured | being re-measured |
| RI-JK | K | 0.05 | 0.43 |
| COSX | K | not measured | 90 |

**Time for a full SCF** (seconds, butane, one thread):

| Builder | def2-TZVP | def2-QZVP |
|---|---:|---:|
| direct | 98 | not measured |
| LinK | being re-measured | being re-measured |
| RI-JK | not measured | not measured |
| COSX | 358 | not measured |

**Threads.** COSX splits the grid into 1024-point blocks and each block
into four 256-point kernel tasks. It runs the tasks of several blocks in one
parallel region (about eight tasks per thread) and adds the blocks into K
in grid order. K is bitwise the same for every thread count. The COSX kernel
is most of the exchange build.

**Start.** A closed-shell RIJCOSX SCF starts from the density-fitted
pre-stage (`[scf] df_guess`), as the four-centre routes do: the fitted
iterations cost a small fraction of a COSX build, so fewer COSX builds
follow, at the same energy (water / cc-pVDZ at the default thresholds: 4
COSX builds after 10 fitted iterations instead of 10 COSX builds, energies
within 2e-12 Ha).

**Generally contracted bases.** cc-pVXZ stores its contraction columns as
separate shells over one exponent list, so the COSX kernel used to recompute
the shared primitive pairs once per column. The kernel now runs on the
contraction-rotated shells of `gc_rotation` (fewer primitives per column) and
transforms back; unscreened the result is unchanged to round-off. The pair
screen then runs on the rotated shells at 0.03 · `cosx_screen_thresh` /
‖T‖∞. The factor is measured, not derived: it is the largest of 1, 0.3, 0.1,
0.03 that left the rotated screen no looser than the unrotated one in both
the largest K element error and the exchange energy on every system tried
(converged RIJCOSX densities, errors against the unscreened build):

| System / basis | Unrotated screen, max\|ΔK\| / ΔE_K (Ha) | Rotated, 0.03 |
|---|---:|---:|
| butane / cc-pVDZ | 2.0e-7 / −1.3e-9 | 6.9e-9 / +2.4e-10 |
| benzene / cc-pVDZ | 5.2e-7 / −9.5e-9 | 1.1e-8 / −2.1e-10 |
| naphthalene / cc-pVDZ | 1.1e-6 / −2.9e-8 | 4.1e-8 / −2.6e-9 |
| (H2O)6 / cc-pVDZ | 1.1e-6 / +6.3e-9 | 1.2e-8 / −3.9e-10 |
| CCl4 / cc-pVDZ | 6.2e-8 / −4.0e-9 | 8.1e-9 / +3.1e-10 |
| acetate⁻ / cc-pVDZ | 1.1e-7 / −7.6e-10 | 3.4e-9 / −1.6e-10 |
| acetate⁻ / aug-cc-pVDZ | 1.2e-7 / +7.7e-10 | 3.4e-9 / −7.5e-11 |
| acetate⁻ / cc-pVTZ | 3.9e-7 / +3.1e-9 | 4.8e-9 / +7.9e-11 |
| benzene / cc-pVTZ | 8.5e-7 / +4.3e-8 | 8.9e-9 / −4.4e-11 |

The converged SCF energy moved by the same ΔE_K to three digits where both
were measured, with unchanged iteration counts. C12H26 / cc-pVDZ RIJCOSX,
6 threads, interleaved: 81 s (80.9–84.6 s, 3 runs) against 161 s (2 runs)
unrotated, in 4 COSX iterations against 7, with an SCF-grid energy 3.4e-9 Ha
from the unscreened build against −2.4e-7 for the unrotated screen; the
exchange kernel took 47 s on the SCF grid (125 s unrotated) and 25 s in the
final-grid pass. The unrotated runs were timed before the final-grid pass
followed `gc_rotation`, so their final pass ran on the rotated shells too; a
fully unrotated run is slower than 161 s. The final-grid pass now follows
`gc_rotation` as the iterations do. On a segmented basis (def2)
nothing changes.

**Convergence plateau.** With the unrotated pair screen, C12H26 / cc-pVDZ
RIJCOSX stalled at `dp_max` 1.5e-5, 1.4e-5, 1.0e-5 for three iterations
before passing the 1e-5 gate and took 7 iterations; the unscreened build
(`cosx_screen_thresh = 0.0`) and the rotated default converge in 4. The
stall comes from the density-dependent pair screen, not from the grid or from
f32 RI-J. It did not appear on the smaller systems above (acetate, its
aug-cc-pVDZ variant, (H2O)6: same iteration count screened or not).

**Energy error against exact exchange:**

| Builder | System / basis | Error |
|---|---|---:|
| LinK | butane / def2-SVP | 9e-12 Ha |
| COSX, default (sgx (35,194) + final pass on sgx (50,434)) | water / aug-cc-pVDZ | −1.4e-8 Ha |
| COSX, default | butane / def2-SVP | −6.1e-6 Ha |
| COSX, default | butane / def2-TZVP | +1.2e-6 Ha |
| COSX, final pass on sgx (50,302) (the default before 2026-12-19) | butane / def2-SVP | −3.4e-5 Ha |
| RIJCOSX, default (final pass with exact J), PBE0 | (H2O)₁₆ / def2-SVP | −2.7e-7 Ha (−0.02 µHa per water) |
| RIJCOSX without the exact-J term, PBE0 | (H2O)₁₆ / def2-SVP | −4.2e-4 Ha (−26 µHa per water; the RI-J fit) |
| COSX, flat (50,110) | water / cc-pVDZ | 5e-6 Ha |
| COSX, flat (50,110) | butane / def2-SVP | 1.7e-4 Ha |
| COSX, flat (50,110) | butane / def2-TZVP | 1.2e-4 Ha |
| RI-JK | — | not measured on these systems |

**Start with density fitting** whenever its three-index tensor fits in memory
(`n_aux × n_bf² × 8` bytes: 1 GB for butane/QZVP, 7 GB for octane/QZVP; half
that when stored as the packed symmetric triangle). When it does not fit, J is
built by Split-RI-J, which stores no tensor and on danuglipron PBE/def2-SVP
took 81 s for the whole SCF against 46 s with the tensor in memory and about
590 s spilling or recomputing it. With RI-K, half of the tensor J and K share is
kept, in memory if that fits, else on disk or recomputed each iteration. It is two to three orders of magnitude faster
per build than anything else here. Its error is a fitting error, not zero, and
it grows with system size.

**Direct J/K against PySCF.** The direct four-centre builder digests integrals
in shell-block tiles and streams its reduction. Measured with the same density,
a Schwarz threshold of 1e-12 and 12 threads (paired, mean of 3, ferric's
segmented shells in both codes), one J+K build took 5.20 s for octane /
cc-pVDZ against 9.47 s for PySCF `get_jk`, and 47.8 s for octane / cc-pVTZ
against 49.7 s. PySCF integrates cc-pVXZ sets as general contractions, which
libint2 cannot, so its gap to ferric's segmented-shell timing at those sets
is a property of the integral library, not of the digestion.

**Need exact exchange?** Direct or LinK; both are exact to the screening
threshold as *K builders* (butane/def2-SVP: `link` == direct to 9e-12 Ha).
For an SCF with exact J, LinK builds J and K in one integral pass: each quartet is computed once, as in the direct builder, but the ket
pairs come from LinK's significant-pair list and the exchange half of the
digest runs only where the exchange density key passes. It computes the same
quartets as the direct builder and gives the same energy to the screening
threshold, in less time. PBE0/def2-SVP water chains, exact J/K, 4 threads,
J/K time summed over the SCF:

| Waters | direct | LinK |
|---:|---:|---:|
| 8 | 4.8 s | 2.2 s |
| 16 | 11.4 s | 9.6 s |
| 24 | 28.8 s | 23.3 s |
| 32 | 60.5 s | 42.8 s |
| 48 | 123.2 s | 86.3 s |

Before the single pass, LinK ran beside a separate direct-J pass that
recomputed every exchange integral, and it was never faster than `direct`.
The single pass covers RHF/RKS and the open-shell solvers, UHF/UKS and
ROHF/ROKS (J of the total density, K of each spin; the exchange key is the
larger of the two spins' blocks), on segmented and contraction-rotated
(cc-pVXZ) shells alike; on rotated shells it uses the shared-primitive
kernel of `gc_kernel`, as the direct builder does. Measured the same way
(J/K time over the SCF, 4 threads): UKS on the `(H2O)_n⁺` doublet chain at
def2-SVP, 12.5 s against 6.7 s at 8 waters and 63.2 s against 49.7 s at 16;
RKS at cc-pVDZ, 3.8 s against 2.7 s at 8 waters and 13.0 s against 11.4 s at
16 (direct against LinK). The direct builder's in-core ERI store, which it
uses for small systems, is still faster below that: 0.3 s against 0.8 s for
four waters at cc-pVDZ. The exact short-range
exchange of a range-separated hybrid (`rsh_sr_exchange = "link"`) shares no
integrals with J, so LinK builds it alone.
LinK runs on the contraction-rotated shells of `gc_rotation` (cc-pVXZ and
similar; a segmented basis is unchanged), and after the first iterations it
builds K from the density change ΔD and adds it to the previous K, on the
same schedule as the direct builder's incremental build (a full rebuild every
8 iterations; on when the convergence targets are at least 10⁴ and 10³ times
`integral_thresh`, and `FERRIC_SCF_INCREMENTAL` forces it on or off). J,
built in the same pass or by the direct J builder beside it, follows the same
schedule. COSX always builds from the full
density: at its default screens K(D_last) + K(ΔD) does not reproduce K(D)
closely enough.
`k_builder` is honoured by UHF and ROHF as well as RHF: the open-shell solvers
build K_α and K_β from one builder instance, refreshing its density-dependent
state per spin. A named builder leaves K unfitted, and one next to a named
`df_k_aux` is an error. `link` beside four-centre J builds J and K in one pass;
beside a named `df_j_aux` it builds K alone. For a range-separated hybrid
`link` builds both bands. A builder is skipped, with a warning, only where it
has nothing to build: any of them for a pure functional, and `cosx` for a
range-separated one, whose exchange is then exact (`rsh_lr_exchange = "cosx"`
is COSX for the long-range band).

**RIJCOSX.** With `df_j_aux` named next to `k_builder = "cosx"`, J comes from
RI-J and K from COSX, as in ORCA's RIJCOSX and Psi4's DFDIRJ+COSX. With
`df_j_aux` omitted an energy keeps exact J beside COSX K. The two approximations add: on water/6-31G (HF) the
COSX error is 7.140e-6 Ha with exact J and 7.141e-6 Ha with RI-J, and the
cross term is second order (2.8–5.8 × the product of the two errors; 7.8e-10
Ha at the (50,110) grid, 2.3e-11 Ha at (75,302)). Gradients take J from the
RI-J derivative and K from the COSX derivative (FD agreement 1.7e-9 Ha/Bohr
RHF, 3.6e-9 UHF).

With the default final pass, a RIJCOSX energy reports four-centre J: after
the SCF converges, one J-only direct build on the converged density replaces
the fitted Coulomb energy, `ΔE_J = ½ (tr[D J_exact] − tr[D J_RI])`, which
also removes the f32 RI-J rounding. It is not self-consistent; the orbitals
stay those of the fitted J, so what remains is second order in the density
change. The record (`cosx_final_pass["delta_j"]` in Python, `delta_j` in
the run log) carries the term, and `cosx_final_pass = false` drops it with
the grid half. The reason is size: the Coulomb-metric fit always lowers the
energy, and on PBE0/def2-SVP water chains it was −26.3 µHa per water with
`def2-universal-jkfit` while COSX itself (exact J, default grids) was +0.03
µHa per water, so the fit was all of the RIJCOSX error. RI-JK hides most of
it because the RI-K fit error has the other sign (−1.8 µHa per water
together).

Error per water against exact J and exact K on the same XC grid
(PBE0/def2-SVP, chains spaced 2.85 Å, `def2-universal-jkfit`, 4 threads,
2026-12-19). "Before" is fitted J with the sgx (50,302) final grid; "after"
is the default now (exact-J term, sgx (50,434) final grid):

| n | atoms | RIJCOSX before (µHa) | RIJCOSX after (µHa) | RI-JK (µHa) | time before | time after |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | −28.40 | +0.006 | −5.82 | 0.17 s | 0.19 s |
| 4 | 12 | −26.74 | −0.010 | −2.62 | 2.50 s | 2.83 s |
| 16 | 48 | −26.31 | −0.017 | −1.84 | 23.0 s | 26.2 s |
| 48 | 144 | −26.25 | −0.019 | −1.66 | 279 s | 303 s |

COSX with exact J was +0.03 µHa per water at n = 16 with the old final grid,
and RI-J with exact K −26.3: the fit was the whole RIJCOSX error.

**COSX is for large basis sets on systems too big for RI-JK.** Its cost per
grid point barely moves with angular momentum while analytic exchange grows
roughly tenfold from SVP to QZVP, so it wins at high angular momentum, not at
large system size. Measured on one thread at the flat (50,110) grid:

- On butane, against exact direct exchange: at def2-TZVP the full COSX SCF is
  3.7× slower (358 s vs 98 s); at def2-QZVP the COSX K build takes 90 s,
  against about 400 s for the direct build's single J+K sweep, at a relative
  K error of 5.4e-5.
- On n-alkanes at def2-SVP, against LinK: slower at every size measured,
  1.59× (C20), 1.09× (C32) and 1.22× (C48), with no trend toward parity. At
  def2-TZVP on C20 it is faster (0.67×).

Below quadruple zeta it is the wrong tool unless RI-JK's three-index tensor
does not fit in memory.

A density-driven pair screen (on the product of the integral bound and the
local half-transformed density) keeps the K error below 2e-6 Ha at the default
threshold, and the half-transforms `D·X` and `X·Gᵀ` run over per-batch sparse
AO lists (`cosx_half_transform = "sparse"`, the default). At def2-SVP the K
build grows as N^1.29–N^1.32 between C20 and C48; that is one family of
molecules in one basis.

On the flat (50,110) grid COSX's energy error is about 5e-6 Ha on water/cc-pVDZ
(4.9e-6 in `cosx_k_anchors.rs`, 5.1e-6 in the ORCA comparison run),
1.7e-4 Ha on butane/def2-SVP and 1.2e-4 Ha on butane/def2-TZVP (against exact
exchange). ORCA 6.1.1's COSX at its own default grid gives 4.9e-6, 3.8e-5 and
1.3e-5 Ha on the same systems and bases with about half as many points: ORCA's
grids are pruned around a 194-point valence shell and it evaluates its final
energy once on a finer grid. ferric's default does the same (`cosx_grid`
pruning and `cosx_final_pass`, below). Refining the flat grid converges water to 3.4e-8 Ha,
but butane/def2-SVP stays at 3.4e-5 Ha at Lebedev-302 for every radial grid.
That residual is angular: an independent COSX (PySCF SGX, 75 radial shells) on
the same system goes from 5.5e-5 Ha at 302 points per shell to -8.5e-6 at 434
and 2.7e-6 at 590. ferric's COSX follows the same path at 75 radial shells:
-3.4e-5 at 302, -5.6e-6 at 434 and +1.8e-6 at 590, for 1.8x and 2.2x the
302-point wall time. Reaction energies cancel
most of the error (0.02 kcal/mol on an isodesmic alkane reaction at the flat
(50,110) grid); absolute energies do not. The knobs, all optional:

- `cosx_grid = { radial = 35, angular = 194, prune = "sgx" }` is the default;
  `{ radial = 50, angular = 110 }` is the flat grid. The angular order
  matters most: on butane/def2-TZVP the error falls from
  1.2e-4 Ha at 110 points per shell to 4.0e-6 Ha at 302, while going from 50
  to 100 radial shells changes it by 1e-6 or less. Cost grows with the number
  of points. `angular` takes any Lebedev order `grid_angular` does except the
  negative-weight rules 74, 230 and 266. `prune = "sgx"` prunes the grid the way ORCA's GridX and PySCF's SGX
  do: five radial regions per atom (NWChem boundaries on Bragg radii) with
  Lebedev orders from one row, picked by the peak `angular` — at 194 the
  regions get 26/50/110/194/110 points. ferric's pruned COSX energy equals
  PySCF SGX on the same grid to 1.8e-12 Ha. A table without `prune` is flat.
- `cosx_final_pass = true` (the default; `false` turns it off) re-evaluates exchange once on a
  larger grid at the converged density and reports that energy; the SCF-grid
  energy is printed and logged next to it. `cosx_final_grid` picks the grid
  (default `{ radial = 50, angular = 434, prune = "sgx" }`). The pass is not
  self-consistent, but it lands within 1.5e-7 Ha of an SCF converged on the
  final grid (table below). With RI-J on (RIJCOSX) the same pass also
  replaces the fitted Coulomb energy by the four-centre one on the converged
  density (one J-only direct build; see *RIJCOSX* above). It is energy-only:
  gradients, frequencies and the steps of an optimization run without it. An
  RHF, UHF, RKS or UKS optimization runs one more SCF, with the pass, at the
  geometry it ends on, and reports that energy: the one a single point at that
  geometry gives.
- `cosx_grid_schedule = false` (default). `true` runs the early SCF
  iterations on a coarse pruned `{ radial = 25, angular = 110, prune = "sgx" }`
  grid and switches to `cosx_grid` once the largest density-matrix change
  between iterations drops below 1e-3, restarting DIIS at the switch.
  Convergence is only accepted after a full iteration on `cosx_grid`, so the
  converged energy is the `cosx_grid` energy; the final pass is unchanged.
  On water/cc-pVDZ the coarse grid has 4062 points against 10866, and the
  scheduled SCF reaches the unscheduled energy to 1e-13 Ha in 15 iterations
  (8 coarse, 7 on `cosx_grid`) against 12. Its wall time has not been
  measured. RHF/UHF and their Kohn–Sham variants; ROHF refuses it.
- `cosx_overlap_fit = true` (default) applies the Izsák–Neese overlap
  correction. At the default grid it helps; on coarser grids it makes things
  worse, and its benefit depends strongly on the molecule (large on water,
  nil to negative on ethane), so the factor quoted in the literature does
  not carry over.
- `cosx_backend = "md3c1e"` (default) is the batched McMurchie–Davidson
  integral kernel. `"cosx-a"` is the per-point libint2 path, about three times
  slower and kept only as the cross-check the kernel is anchored against.
- `cosx_screen_thresh = 1e-7` (default) is the density-driven pair-screening
  threshold. `0.0` disables screening bit-identically; `1e-6` already fails a
  1e-6 Ha K-error bar on butane. Not available with the `"cosx-a"` backend.

Setting any `cosx_*` key without `k_builder = "cosx"`, or `k_builder = "cosx"`
together with a named `df_k_aux`, is an error.

**Which COSX grid.** Measured against exact exchange (exact J on both sides,
RHF, overlap fit on unless noted), one run each, six threads; times are whole
SCFs, indicative only. Errors, E − E_exact in Ha:

| System | atoms | flat (50,110) | sgx (35,194) | sgx (35,194) + final sgx (50,302), the default until 2026-12-19 | sgx (50,302) | sgx (50,194) | flat (50,194) | sgx (35,194), no fit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| water / aug-cc-pVDZ | 3 | +6.1e-6 | +1.9e-6 | −8.1e-9 | −8.1e-9 | +9.8e-7 | +1.6e-7 | +1.6e-6 |
| butane / def2-SVP | 14 | +1.7e-4 | +4.6e-5 | −3.4e-5 | −3.4e-5 | +4.1e-5 | +5.0e-5 | −2.7e-4 |
| butane / def2-TZVP | 14 | −1.2e-4 | −4.1e-5 | −4.3e-6 | −4.3e-6 | −3.2e-5 | −1.6e-5 | −1.2e-4 |
| benzene / def2-SVP | 12 | +8.2e-5 | −4.8e-5 | +5.6e-6 | +5.6e-6 | −4.8e-5 | −4.0e-5 | −8.8e-5 |
| sulfamethoxazole / def2-SVP | 28 | +2.5e-4 | −1.9e-5 | +2.2e-5 | +2.1e-5 | −2.3e-5 | −2.3e-5 | −1.9e-4 |
| methane / cc-pVDZ | 5 | +8.0e-6 | +9.2e-6 | +6.5e-7 | +6.5e-7 | +1.0e-5 | +5.1e-6 | −1.9e-4 |
| ethane / cc-pVDZ | 8 | +1.2e-4 | −4.3e-6 | −2.6e-6 | −2.6e-6 | −4.5e-6 | +1.7e-6 | −9.1e-5 |
| propane / cc-pVDZ | 11 | +1.2e-4 | +1.9e-5 | −1.0e-5 | −1.0e-5 | +1.8e-5 | +1.8e-5 | −7.0e-5 |
| C3H8 + CH4 → 2 C2H6, kcal/mol | | +0.074 | −0.023 | +0.003 | +0.003 | −0.024 | −0.012 | +0.052 |
| points per atom | | 5500 | 3545–3629 | 3545–3629 SCF, 8109–8214 final | 8109–8214 | 4996–5068 | 9700 | 3545–3629 |

Whole-SCF wall time relative to exact-K RHF on the same system (COSX is
slower than exact exchange at all of these sizes and bases; see above for
where it wins):

| System | exact K | flat (50,110) | sgx (35,194) | sgx (35,194) + final | sgx (50,302) |
|---|---:|---:|---:|---:|---:|
| water / aug-cc-pVDZ | 0.3 s | 15.7× | 10.1× | 12.8× | 21.7× |
| butane / def2-SVP | 2.6 s | 17.7× | 11.8× | 14.3× | 25.5× |
| butane / def2-TZVP | 19.0 s | 5.4× | 3.9× | 4.4× | 7.5× |
| benzene / def2-SVP | 3.2 s | 13.2× | 8.8× | 10.6× | 18.9× |
| sulfamethoxazole / def2-SVP | 78.7 s | 7.2× | 5.9× | 6.5× | 14.4× |
| methane / cc-pVDZ | 0.2 s | 27.0× | 20.5× | 22.5× | 40.2× |
| ethane / cc-pVDZ | 1.0 s | 18.7× | 12.7× | 15.8× | 28.7× |
| propane / cc-pVDZ | 3.6 s | 13.8× | 9.7× | 11.0× | 20.8× |

What the table shows:

- The pruned `sgx (35,194)` grid uses 0.65× the points of flat (50,110)
  and is more accurate on seven of the eight molecules, by 1.7× (benzene) to
  29× (ethane). On methane it is 1.15× worse (9.2e-6 against 8.0e-6 Ha).
  Geometry tasks (optimize, frequencies) use this grid, since they
  run without the final pass.
- The final pass on `sgx (50,302)` (the default until 2026-12-19) reproduces an SCF converged on that grid to
  4e-8 Ha on seven molecules and 1.5e-7 Ha on sulfamethoxazole, at 0.45–0.59×
  of that SCF's cost. Together with the pruned SCF grid it is more accurate
  than flat (50,110) on all eight molecules and on the reaction (0.003
  against 0.074 kcal/mol), and faster on all eight (0.80–0.91× flat
  (50,110)'s wall time). This pair was the default for energies until the
  434 peak below replaced it; ROHF/ROKS has no final pass and skips it with
  a note.
- The final pass's error is the final grid's own, and it is set by the
  peak angular order: on butane/def2-SVP, radial 50 → 75 moved it from
  −3.4e-5 to −3.2e-5 Ha, while peak 302 → 434 → 590 took it to −6.1e-6 and
  +1.0e-6 Ha. Measured 2026-12-19 on the same eight molecules (SCF grid sgx
  (35,194), HF, exact J; errors in Ha):

  | System | final sgx (50,302) | final sgx (50,434), default | final sgx (50,590) |
  |---|---:|---:|---:|
  | water / aug-cc-pVDZ | −8.1e-9 | −1.4e-8 | −1.7e-8 |
  | butane / def2-SVP | −3.4e-5 | −6.1e-6 | +1.0e-6 |
  | butane / def2-TZVP | −4.3e-6 | +1.2e-6 | +6.0e-7 |
  | benzene / def2-SVP | +5.6e-6 | −2.8e-6 | +5.6e-7 |
  | sulfamethoxazole / def2-SVP | +2.2e-5 | −1.0e-5 | −4.4e-6 |
  | methane / cc-pVDZ | +6.5e-7 | +1.9e-7 | +2.4e-8 |
  | ethane / cc-pVDZ | −2.6e-6 | +2.9e-7 | −1.0e-8 |
  | propane / cc-pVDZ | −1.0e-5 | −2.1e-6 | +7.7e-7 |
  | C3H8 + CH4 → 2 C2H6, kcal/mol | +0.003 | +0.002 | −0.0005 |
  | worst error per atom | 2.5 µHa | 0.44 µHa | 0.16 µHa |
  | final-grid points per atom | 8109–8214 | 12059–12201 | 17209–17387 |
  | whole SCF, butane / def2-SVP HF | 7.49 s | 8.18 s (+9%) | 9.02 s (+20%) |
  | whole SCF, (H2O)₁₆ / def2-SVP PBE0 RIJCOSX | 24.2 s | 25.9 s (+7%) | 28.9 s (+20%) |

  Times are medians of three, 4 threads. The 434 peak is the default: it
  meets a 0.5 µHa-per-atom bar on all eight for under a tenth more time.
  `cosx_final_grid = { radial = 50, angular = 590, prune = "sgx" }` buys
  another factor of about three for a fifth more time.
- More radial shells (35 → 50) at a 194 peak buy little; removing the
  pruning (flat 194) costs 2.7× the points for errors of the same size. The
  overlap fit helps on every molecule but water (1.8× to 21×; on water it is
  1.2× worse).

**COSX gradients.**

`task = "optimize"` and `task = "frequencies"` with
`k_builder = "cosx"` differentiate the COSX energy itself (grid-function,
ESP-integral and Becke-weight derivatives). With the default overlap fit the
fitted exchange is not variational in the orbitals, so the gradient adds an
orbital-response (Z-vector) term. The gradient is exact for RHF, RKS, UHF,
UKS, ROHF and ROKS with `cosx_overlap_fit = false`, and for RHF and UHF with
the default fit; measured against finite differences of the COSX energy it
agrees to 2e-9–4e-9 Ha/Bohr, on flat and pruned (`sgx`) grids alike, and with
RI-J (RIJCOSX). The open-shell exchange term is differentiated per spin; an
exact-exchange gradient paired with the same COSX energy misses those finite
differences by 4e-5–2e-4 Ha/Bohr (HO2 and NH2, B3LYP and ROHF, STO-3G). The
MBD@rsSCS gradient's orbital-response term on a UKS or ROKS reference uses the
same COSX derivative. The gradient differentiates the SCF-grid energy: with
`cosx_final_pass` the reported energy is the final-grid one, so gradients are
taken without the pass (an optimization adds it once, at its last geometry)
and a gradient of a final-pass result is refused (an
ORCA-style gradient evaluated on the final grid misses finite differences of
the final-grid energy by 4.6e-7–7.3e-7 Ha/Bohr on water/6-31G, so it is not
used). Refused for gradient tasks before the SCF runs: fitted COSX with a
Kohn–Sham functional (RKS, UKS, ROKS; the fitted energy's response needs the
nuclear derivative of the XC Fock matrix) and fitted COSX for ROHF (no
restricted-open-shell response).

### Long-range exchange of range-separated hybrids

A range-separated hybrid needs two exchange matrices, `K[erfc]` (short range)
and `K[erf]` (long range). An energy builds both exactly. A named `df_k_aux`,
or the default of an optimization, fits both on one basis. The keys of this
section mix the two on a closed shell; naming one leaves the other band on the
fitter, `df_k_aux` or `def2-universal-jkfit`. `rsh_sr_exchange = "link"`
(Python) builds the short-range band exactly. `[scf] rsh_lr_exchange` and `rsh_lr_anchor` (the same keywords on
Python `run_dft`) choose the long-range builder
(`ferric-scf/src/rsh_lr.rs`):

| Setting | Long-range `K[erf]` | Error against exact erf exchange |
|---|---|---|
| `rsh_lr_exchange = "fitted"` | erf RI-K fitter over `df_k_aux` | the fit error, 1.3e-10 Ha on water / 6-31G ωB97X |
| `rsh_lr_exchange = "cosx"` | COSX on the erf kernel, `cosx_grid` grid, no long-range RI-K tensor | the grid error: 8.6e-6 Ha at (20, 50), 2.0e-9 Ha at (60, 302) unpruned, same molecule |
| `rsh_lr_exchange = "link"` | exact erf LinK every iteration (CSB bounds under `screening = "csam"`) | none (the reference) |
| `rsh_lr_anchor = "link"` with `"cosx"` or `"fitted"` | the cheap builder, anchored to exact erf LinK | below 1e-13 Ha on water against `"link"`: two exact builds per SCF |

**The anchor.** With `K_c` the `rsh_lr_exchange` builder and `K_x` exact
erf LinK, the Fock matrix uses `K_x(D_r) + s K_c(δ/s)`, where `D_r` is the
anchor density, `δ = D - D_r` and `s = max|δ|`. (LinK also scales its density, but by
`max(1, max|D|)`, and scales its screening threshold to match; the anchor's
`s` puts `δ/s` at unit max norm so COSX screens it as a full density.) Until rms ΔD falls below `rsh_lr_anchor_threshold`
(default 1e-3), the cheap builder runs alone. At that point the first anchor
is set and DIIS restarts, because the Fock matrices it holds belong to another
operator. Only the response of `K_c` enters the SCF after that, so a crude
grid serves.

`K_c(δ)` rather than `K_c(D) - K_c(D_r)`: the two agree for a linear builder,
but COSX screens on `|D|`, so it is not linear. The difference of two
full-density builds carries screening noise that does not shrink as `D`
approaches `D_r`; in the prototypes the SCF then stalled at max|ΔD| 1e-5 to
2e-5, failed verification and re-anchored (C32H66: 5 to 6 exact builds and 26
iterations). `anchored_cosx_exchange_is_linear_in_the_distance_from_the_anchor`
in `crates/ferric-scf/src/rsh_lr.rs` checks the direct form and that the
difference form fails the same check.

The reported energy is the exact long-range energy at `D_r` plus its exact
first-order term in `δ`, with only the second-order term `tr(δ s K_c(δ/s))` from
the cheap builder
(`ferric-scf/src/rsh_lr.rs::anchored_energy_correction`). The plain trace
`tr(D K)` is first order in the COSX error, and COSX's bilinear form is not
exactly symmetric; that trace left 1.5e-8 Ha on C8H18 / def2-SVP.

When the SCF passes its own gate on an anchored Fock matrix, it does not stop.
It takes its step, and the next build is exact at the new density, which
becomes the new anchor; DIIS restarts there. The gate on that exact build
measures the anchored step that led to it, so the SCF takes one step from the
exact Fock matrix, and the first gate passed from the build after that on
stands. A failed gate there means only that the SCF has not settled on the new
anchor; it keeps iterating, and a passed gate starts another check only if the
density is then more than the anchor threshold (rms) from the anchor. After
three anchors every build is exact. (Counting the failed gate as a failed
check cost C32H66 two more exact builds: the first step after DIIS restarts is
a plain Roothaan step, larger than the gate.) No build repeats a density.
DIIS must restart at the check: with the stored anchored Fock matrices, DIIS
extrapolates back to the old anchor's fixed point and the gate passes there,
which left 1.3e-10 Ha on C8H18 / def2-SVP. The usual count is two exact builds,
the anchor and the check.
`DftResult.rsh_lr` (Python), the printout and the JSON `run_end.extra.rsh_lr`
(CLI; a `wb97x-l-v` run writes no `run_end` record and reports the counts of
its reference SCF on stdout only) report `exact_builds`, `cheap_builds`, `anchors` and
`failed_verifications` (gates failed after a check's exact build, while the SCF
settled on that anchor). Measurements on linear alkanes up to C64H130 are in
`prototypes/few_lr/RUNDFT.md` on the prototypes branch.

**Scope.** The non-default routes are closed-shell RKS energies. These are
refused with an error: gradients (no COSX or LinK erf gradient is wired),
`symmetry`, `stability_descent`, an open shell, and the response-based paths.
An anchor on `"link"` is refused too, because that builder is already exact.
`cosx_final_pass` and `cosx_grid_schedule` belong to `k_builder = "cosx"`; the
long-range COSX band has neither. A functional without range separation
builds its exchange as before with these keys set, but they are still
validated, and the combinations above (`with_gradient=True`, for instance)
are still refused. A checkpoint records them, and a file written before they
existed reads as the default.

### Compressed short-range exchange (`rsh_sr_ace`)

With `rsh_sr_exchange = "link"` the short-range band `K[erfc]` is built
exactly every iteration, which is most of the cost of a large range-separated
hybrid once the long range is anchored. `[scf] rsh_sr_ace = k` (the same
keyword on Python `run_dft`) builds it exactly once every `k` Fock builds and,
in between, uses a frozen low-rank operator compressed from the last exact one
(adaptively compressed exchange, Lin, JCTC 12, 2242 (2016);
`ferric-scf/src/rsh_sr_ace.rs`). It implies `rsh_sr_exchange = "link"` (an
explicit `"fitted"` is an error), and `k = 3` is the value measured.

**The operator.** An exact `K = K[erfc](D_n)` at `D_n = 2 C Cᵀ` gives
`W = K C` and `M = Cᵀ W`, and the Fock matrix of a frozen build uses

```text
K_ACE = W M⁻¹ Wᵀ,
```

which equals `K` on the occupied columns (`K_ACE C = K C`), is symmetric of
rank at most `nocc`, and is a lower bound of `K` (`K − K_ACE` is a Schur
complement). Only the `n × nocc` factor is stored. At the first build the
density is a guess, and `C` is its `nocc` natural orbitals. DIIS restarts at
every exact build, because Fock matrices from different operators do not
belong in one subspace (kept across refreshes they stalled the extrapolation
and cost 7 to 25 exact builds in the prototype).

**The check.** A converged gate on a frozen Fock matrix is not trusted. The
SCF rebuilds every frozen and anchored operator exactly at the current
density, takes one step from that exact Fock matrix and lets a gate passed
from the build after it stand, with the same protocol as the anchored
long-range route (above; one check serves both when `rsh_lr_anchor` is also
set). A failed gate there is counted and ends that check: the SCF iterates
on, and its next passed gate asks for a new exact build rather than standing
on the old one. When the long-range anchor's distance check starts a check,
the short range is rebuilt exactly on the same pass. After three failed
checks every build is exact (DIIS restarts once at the switch and then keeps
its history), so the fixed point is the exact-short-range SCF.
The energy of a frozen build is not the trace of `K_ACE`, which is not the
exact energy away from `D_n`: it is `−¼ c [tr(D_n K(D_n)) + 2 tr((D − D_n)
K_ACE)]`, exact at `D_n` with the exact first-order term and no
second-order one, and the energy of every exact build, the verifying one
included, is exact. A converged run can stop on a frozen build after its
check, so its reported energy is this model, with an error second order in
`D − D_n`. The orbitals and orbital energies a converged run returns
come from its last Fock matrix: when that is a frozen one, the
virtual-virtual exchange block is the compressed one.

**Not for the long-range band.** Compressing `K[erf]` needed 9 builds
against the 2 of the anchored route in the prototype, so there is no ACE
option for it; the long-range band stays on `rsh_lr_exchange` and
`rsh_lr_anchor`.

**Scope.** Closed-shell RKS energies, with a range-separated functional. A
refresh interval below 2, a functional that is not range-separated, an
explicit `rsh_sr_exchange = "fitted"`, `with_gradient=True`, `symmetry`,
`stability_descent`, an open shell and the response-based paths are errors.
The J build of an iteration is the route's own (RI-J or DirectJ): on this
route K is a separate pass from J. A checkpoint records the setting, and a
file written before it existed reads as off. `DftResult.rsh_lr`, the printout
and the JSON `run_end.extra.rsh_lr` report `sr_ace`, `sr_exact_builds` and
`sr_frozen_builds` beside the long-range counts.

**Measured** (wB97X/def2-SVP, COSX long range on the (10, 14) grid, CSB screening, `benchmarks/rsh-sr-ace/run.py`; linear alkanes of `testdata/molecules`, 4 threads on an otherwise idle 4-core box):

| molecule | route | wall (s) | CPU (s) | box load | iters | exact SR | frozen SR | exact LR | failed checks | dE vs exact (Eh) |
|---|---|---|---|---|---|---|---|---|---|---|
| alkane_8 | exact SR + exact LR every iteration | 22 | 75 | 2.7 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_8 | exact SR, LR anchored | 19 | 74 | 3.0 | 13 | 13 | 0 | 2 | 0 | -9.1e-13 |
| alkane_8 | SR ACE (k=3), LR anchored | 14 | 52 | 2.4 | 19 | 7 | 12 | 2 | 1 | -8.0e-12 |
| alkane_32 | exact SR + exact LR every iteration | 290 | 1146 | 4.0 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_32 | exact SR, LR anchored | 249 | 972 | 4.0 | 13 | 13 | 0 | 2 | 1 | +9.1e-12 |
| alkane_32 | SR ACE (k=3), LR anchored | 190 | 730 | 3.9 | 20 | 8 | 12 | 2 | 2 | +5.3e-11 |

The exact-every-iteration row is the reference for the energy difference. Runs used 4 threads on an otherwise idle 4-core box (load about 4 is the run itself). The anchored route needs 13 iterations where the exact one needs 10 because the SCF runs on the anchor until it is set, and the compressed route 19 to 20 because frozen builds converge more slowly per iteration; what it saves is exact short-range builds, 8 of the 20 iterations on C32 (2 failed checks, each followed by a new exact check build). On C32 the 13 exact SR builds of the anchored route become 8, and the wall time falls from 249 s to 190 s (CPU 972 s to 730 s), against 290 s (CPU 1146 s) for exact exchange every iteration, at an energy difference of 5e-11 Eh.

### In-core integrals (`[scf] eri`)

Below about 200 basis functions the whole set of AO integrals fits in a few
GB. With `[scf] eri = "incore"` (Python `eri=` / `scf_eri=`) the integrals of
the geometry are computed once, every shell quartet with no screening, and
stored as the packed lower triangle of the pair matrix (`P(P+1)/2` doubles
with `P = n(n+1)/2`, about `n⁴/8`: 0.17 GB at 114 functions, 0.57 GB at 154, and
1.68 GB for octane / cc-pVDZ, which `"auto"` takes at a 10 GB budget), charged to the `[memory]` budget. J is then one
matrix product per density and K a gathered matrix product, for any number
of densities, symmetric or not. The SCF, and the CPHF of the analytic
Hessian, the RI-MP2 Z-vector and the OO-MP2 loop that follow it on the same
geometry, all read the store. The store belongs to one geometry: each SCF
builds its own, and every use checks it against the atoms and basis it
serves.

`"auto"` (the default) takes the store when it needs at most a quarter of the numeric
budget and J and K are both exact four-centre (no RI, COSX, LinK or range
separation); otherwise, and under MPI, the build is direct. `"direct"` is the
screened direct build. It converges on a full build screened at 1e-13, not on
an increment, so its energy is the store's to rounding (5e-13 Ha for C₆H₁₄ and
C₁₂H₂₆ in def2-SVP), whichever of the two memory allows. When a stage after the
SCF needs the store's memory, `"auto"` gives the store up and later J/K builds
are direct at 1e-13 as well. An `integral_thresh` you write replaces 1e-13
everywhere. `"incore"` on a fitted or seminumerical route is an error. In-core
and direct J/K agree to a rounding bound derived from the summation length
(the largest measured ratio to that bound is 9e-3), and the in-core result
does not depend on the thread count.

On benzene / cc-pVDZ (12 threads) one direct J/K build takes 2.3 s; building
the store takes 1.1-2.2 s, and J + K from it 0.13 s. End to end, paired runs
(direct, in-core, in-core, direct, direct, in-core), wall and CPU (user +
system) seconds, mean ± sd of 3, 12 rayon threads, box load 5-13 from other
jobs:

| Run | direct wall | in-core wall | direct CPU | in-core CPU | wall ratio |
|---|---:|---:|---:|---:|---:|
| benzene / cc-pVDZ RHF energy | 9.43 ± 0.02 | 2.55 ± 0.01 | 103.5 ± 0.1 | 26.7 ± 0.2 | 3.7 |
| butane / cc-pVDZ RHF analytic frequencies | 58.3 ± 0.3 | 17.8 ± 0.2 | 624 ± 1 | 187 ± 1 | 3.3 |
| hexane / cc-pVDZ OO-RI-MP2 energy | 80.1 ± 0.5 | 25.2 ± 0.1 | 879 ± 2 | 258 ± 3 | 3.2 |

In the same window PySCF 2.13.1 (in-core by default at these sizes) took
0.52 ± 0.02 s wall (5.6 s CPU) for the benzene RHF and 39.9 ± 0.5 s wall
(188 s CPU) for the butane RHF and Hessian.

## Convergence

A few things worth knowing before debugging a stubborn SCF:

**Check `converged`.** These routines return a result whether or not they
converged; a non-converged SCF is a result with `converged = false`, not an
error. Downstream code that ignores the flag will happily consume a
half-converged density.

**Multiple solutions.** For systems like alkane chains, different
initial guesses converge to different SCF solutions, each in its own basin.
The guess picks the basin.

**Density-fitting has a noise floor.** DF-JK introduces an error floor that
makes energy-based convergence criteria below roughly 1e-9 meaningless; SCF
gates on the density RMS change instead.

**Near-linear-dependence.** Diffuse (aug-) basis sets on close-packed systems
can drive the overlap matrix near-singular; the canonical-orthogonalization
threshold (default 1e-6) is tunable via `FERRIC_LINDEP_THRESH`. When functions
are dropped, the output has a `lindep` line with the threshold, the number of
functions kept and dropped and the smallest overlap eigenvalue kept; the
certificate lists the same as a `lindep` approximation, the run log as a
[`lindep` record](../using/run-logs.md#lindep), and Python results have
`n_retained` and `n_dropped`.

### Reusing a reference SCF

The reference SCF is often half the cost of a correlated run or more. To
run several correlated methods on one reference, save it from the first run
and read it in the next:

```toml
# run 1: kind = "rimp2"
[scf]
save_reference = "water-ref.npz"
```

```toml
# run 2: kind = "ccsd", same molecule, basis and [scf] settings
[scf]
read_reference = "water-ref.npz"
```

The second run solves no SCF (`[ferric] SCF reference read from ...; no SCF
iterations run`; the run log's `run_end` has `scf_iterations = 0` and a
`scf_reference` entry with the file's checksum, iteration count, convergence
thresholds and the saving run's thread count, and the certificate gains the
route `scf reference: read from <file> (checksum ...)`). The correlated stage
gets the saved orbitals, orbital energies, densities and Fock matrices bit for
bit, so its energy is bitwise the one the saving run's reference gives. That
equals a fresh run's energy only when the fresh run would converge to the same
bits: the same convergence thresholds, thread count, in-core or direct ERI
route (`eri = "auto"` picks it from the memory budget), BLAS kernel and build.
The file is read only when it is the reference this run would solve: every
field of the checkpoint identity must match, and so must the route that
converges it. Anything else is refused with the differing fields named; the
file is never used as a guess instead. A file converged tighter than the run
asks is accepted (the run prints that it was), and then the results are those
of the tighter reference: on water / `rimp2`, 8.4e-10 Ha from a fresh run at
the default thresholds. Three things look like the same reference and are
not: the `rhf`/`ksdft` kinds converge through the convergence ladder and the
correlated kinds do not (so those kinds refuse the keys); the closed-shell
MP2-family kinds default to an RI-JK reference (`[scf] jk`) where `ccsd` and
the other kinds solve with exact J/K after a DF-guess pre-stage, so save from
`rimp2` with `jk = "exact"` to reuse the reference in `ccsd`; and
`df_guess = false` or `df_increments = true` is another route to another
reference. A reference with a COSX final-grid pass or polarizable embedding is
refused before the SCF, by both keys: the file stores neither. Only a file
from the same clean build is accepted unless `read_reference_other_build =
true`. Density-fitting tensors and other integrals are rebuilt by the
correlated stage, as in a fresh run. Keys and refusals:
[`[scf]`](../reference/input.md#scf).

To make a long correlated job restartable, name one file with
`reference_file` instead. When the file exists it is read exactly as
`read_reference` reads it; when it does not, the SCF is solved and saved
there, as `save_reference` does. A job killed in its correlated stage then
re-runs without solving the SCF again:

```toml
[scf]
reference_file = "water-ref.npz"
```

A file at that path that is not this run's reference is an error, as with
`read_reference`; it is never overwritten and the SCF is never solved in its
place. Move or delete the file to start over. A run that finds no file and
whose SCF does not converge writes nothing, so the next run solves again.
`reference_file` cannot be combined with `save_reference` or
`read_reference`, and, like `read_reference`, not with `check_stability` or
`stability_descent`.

In Python the same keys (`save_reference`, `read_reference`,
`reference_file`, `read_reference_other_build`) are keywords of `run_rimp2`
(exact energy), `run_ccsd`, `run_ccsd_t`, `run_eom_ccsd`, `run_scs_mp2`,
`run_scs_mp2_2terfc`, `run_attenuated_rimp2`, `run_terfc_rimp2`, `run_mp3`,
`run_mp2_v`, `run_laplace_mp2`, `run_laplace_sos_mp2`, `run_drpa`,
`run_linlccd`, `run_rs_mp2_rpa`, `run_pdep_rpa`, `run_omega_ri`, `run_gw`,
`run_u_gw` and `run_tddft`. The drivers that solve the same reference share
their files:

```python
ferric.run_rimp2(mol, obs, aux, save_reference="water-ref.npz")
ferric.run_ccsd(mol, obs, aux, read_reference="water-ref.npz")
ferric.run_mp3(mol, obs, aux, reference_file="water-ref.npz")
```

The closed-shell-only drivers (`run_eom_ccsd`, `run_mp3`, the
Laplace drivers, `run_drpa`, `run_linlccd`, `run_pdep_rpa`, `run_gw`) refuse a
file on an open-shell molecule.

Open-shell and Kohn-Sham references are stored too. `run_u_gw` stores its
UHF, ROHF, UKS or ROKS reference with both spin blocks (and the ROHF spin
Fock matrices), and `run_tddft` stores its UHF or UKS reference the same way.
The file's identity holds the reference type, the charge and multiplicity,
the functional, the DFT and VV10 grids and the range-separation omega, so a
file solved any other way is refused. `run_gw(xc=...)` and `run_tddft` with a
functional rebuild v_xc and the f_xc kernel from the read density, which
gives bitwise the fresh run's quasiparticle and excitation energies. Their
closed-shell Kohn-Sham reference converges through the level-shift ladder,
and the file stores only a reference the ladder's first rung converged. A
reference that needed a later rung (a level shift, ADIIS, a Newton tail or
Fermi smearing) is used for the run but not saved, with a warning, because a
read could not restore which rung's settings produced it.

The rules are the CLI's; a refusal raises `ferric.InputError` (a
`ValueError`). A Python file and a CLI file name different solve routes, so
neither reads the other.

Measured on sulfamethoxazole / cc-pVDZ (28 atoms, 297 functions),
`kind = "rimp2"` with its defaults (RI-JK reference, 15 SCF iterations), on
4 cores shared with other jobs (load 2.3 to 3) and an `opt-level = 2`
build (2026-11-24): a fresh run took 17.3 s and 18.3 s, the run that saved
the reference 18.9 s (the file is 2.8 MB), and a run reading it 5.3 s and
5.9 s, with the same RI-MP2 energy to the last bit.

### Density-fitted guess (`df_guess`)

A closed-shell SCF with a four-centre J or K build (or COSX exchange) first
runs a cheap density-fitted SCF on `def2-universal-jkfit` and starts from its
density (`[scf] df_guess`, on by default; Python `df_guess=`). From that
start the exact SCF typically needs 5 or 6 Fock builds instead of about 12
from the atomic guess.

Whether it runs, and where it stops, follow the input alone: never the size of
the molecule, the free memory or an estimate of what it costs. The fitted SCF
runs to the point where it stops improving, 25 iterations at most. When its
integrals do not fit in memory they are recomputed in every iteration, which
gives the same density more slowly.

A Kohn-Sham pre-stage integrates XC on a coarse 50 × 110 grid: the guess only
needs a starting density, and on the production grid its grid build and XC
were most of its cost.

Wall time per run, 4 threads, exact J and K:

| system | with the pre-stage | `df_guess = false` |
|---|---:|---:|
| (H2O)8, PBE0/def2-SVP | 4.98 s | 7.84 s |
| (H2O)16, PBE0/def2-SVP | 14.73 s | 21.29 s |
| benzene, HF/aug-cc-pVDZ | 5.82 s | 8.11 s |
| benzene, PBE0/aug-cc-pVDZ | 5.78 s | 7.01 s |
| benzene, PBE0/def2-TZVP | 8.30 s | 11.56 s |
| dodecane, HF/cc-pVDZ | 19.35 s | 35.45 s |
| dodecane, PBE0/def2-SVP | 15.81 s | 30.52 s |
| C24H50, HF/cc-pVDZ | 93.30 s | 181.57 s |
| ferrocene, PBE0/def2-SVP | 11.47 s | 22.68 s |
| Mo(CO)6, PBE0/def2-SVP (Mo ECP) | 7.44 s | 9.28 s |

The final energies agree within 5e-10 Ha. Ferrocene needs 22 exact iterations
from the atomic guess and 6 after the pre-stage. Water with both O-H bonds
stretched to 1.5x and N2 at 1.5x its bond length (HF and PBE0, def2-SVP/TZVP)
reach the same energy with and without it, in 5 or 6 exact iterations after it
against 10 to 12 without.

**When to turn it off.** Set `df_guess = false`

- for a long, sparse system in a small basis. Screening keeps its exact build
  cheap while the fitted exchange grows as N³ to N⁴, so the pre-stage costs
  more than it saves. Water chains in def2-SVP break even near 24 molecules.
  With the pre-stage on the full grid, 32 waters took 105 s against 79 s
  without it, and 48 waters 320 s against 187 s; the coarse grid narrows that;
- when you supply a good starting point another way (a reference file,
  `guess_basis`, a nearby geometry);
- when you time the exact SCF alone.

### Secondary-basis guess (Q-Chem `BASIS2`)

`[scf] guess_basis = "6-31g"` (Python `guess_basis="6-31g"` on `run_rhf`,
`run_uhf`, `run_rohf`, `run_dft`, `run_ksdft`) converges the same SCF
(method, functional, charge, multiplicity and settings) in the named basis
first, projects the result into the target basis, and starts the target SCF
from it. `guess_projection` picks how the projection is done:

- `"fock"` (default; Q-Chem `FOPPROJECTION`): the small-basis spin densities
  are projected, `D = P D_small Pᵀ` with `P = S_bb⁻¹ S_bs`, and the target
  Fock built at that density is diagonalised. Closed shell, that Fock build
  is the target SCF's first iteration. Open shell, the guess Fock is
  `h + J − K_σ` with no XC term, which is the form ferric's MINAO
  open-shell guess also uses.
- `"overlap"` (Q-Chem `OVPROJECTION`): the occupied MOs are mapped,
  `C = S_bb⁻¹ S_bs C_small`, and re-orthonormalised in the target metric. For
  ROHF, the doubly occupied block is orthonormalised first and the singly
  occupied block is made orthogonal to it.

`S_bb⁻¹` is the lindep-filtered pseudo-inverse from the canonical
orthogonalizer. A secondary basis missing an element, a mismatched ECP core
count, or projected occupied orbitals that are linearly dependent in the
target basis to double precision are errors; nearly dependent ones get a
warning. A secondary basis larger than the target is allowed, with
a warning. The guess is refused with `symmetry = true` and on periodic
systems. An explicit starting density or MOs take precedence, as they
do over `guess = "minao"`. With `guess_basis` set, `guess = "minao" | "sad" |
"hcore"` selects the starting point of the *secondary* SCF only; the target
starts from the projection. The dual-basis energy correction (Q-Chem
`DUAL_BASIS_ENERGY`) is not implemented.

**A secondary SCF that does not converge never stops the run.** The target
SCF then starts from its default guess, a warning is printed, and the report
says `converged = false`, why, and `used_as_guess = false`. Projecting the
unconverged last iterate was tried and rejected: on CN UHF/aug-cc-pVDZ with
an STO-3G secondary (which oscillates for 200 iterations), the target
started from it failed to converge as well, for both projections, while the
default guess converges in 22 iterations. The result reports the secondary
SCF's iterations, energy and convergence (Python: `result.guess_basis`). The
report is kept when a later stage supplies the final result: a stability
descent, a later ladder rung, or the exact stage after a DF pre-stage.

**Cost on re-solves.** Every solve without an explicit starting point runs
the secondary SCF again: each geometry of an optimization and each displaced
geometry of a finite-difference Hessian. A ladder's later rungs, the
stability descent's re-solves and the cDFT λ loop start from a carried
density or MOs, so they do not repeat it (cDFT builds the guess once, before
the λ loop).

**The guess can select the state.** The converged energy is *not*
guaranteed to equal the default-guess energy. Like any guess, it decides
which stationary state the SCF falls into, in either direction:

- NO UKS-PBE/aug-cc-pVDZ: MINAO −129.7833808133, BASIS2 −129.7833798480
  Ha. These are two states 0.97 µHa apart, and BASIS2 lands on the higher.
- He₂ at 0.3 Å RHF/aug-cc-pVTZ: BASIS2 and the core guess give
  −3.2458864766 Ha, while MINAO gives −3.2388590827 Ha. Here BASIS2 lands 7
  mHa *lower*.

Use `check_stability` (and `stability_descent`) when the state matters.

What it buys, measured in ferric (build 352eabab9, `density_conv` 1e-8;
target-SCF iterations, with the secondary SCF's own iterations listed
separately; converged energies agree to ≤ 3e-11 Ha in every row; wall times
were taken on a loaded machine and are not quoted):

| system | MINAO | hcore | BASIS2 fock | BASIS2 overlap | secondary SCF |
|---|---|---|---|---|---|
| NH₂ UHF 6-31G→aDZ | 14 | 18 (other state, +0.081 Ha) | 13 | 14 | 13 |
| NH₂ ROHF 6-31G→aDZ | 12 | – | 11 | 12 | 11 |
| CN UHF 6-31G→aDZ | 22 | no convergence in 200 | 15 | 16 | 24 |
| CN ROHF 6-31G→aDZ | 18 | – | 13 | 14 | 18 |
| O₂ UHF triplet 6-31G→aDZ | 12 | 14 | 10 | 11 | 11 |
| water dimer RHF 6-31G→aDZ | 14 | 17 | 13 | 13 | 13 |
| water dimer RHF 6-31G→aTZ | 14 | 17 | 14 | 14 | 13 |
| water dimer RHF cc-pVDZ→aTZ | 14 | 17 | 14 | 14 | 14 |

On closed shells the saving over MINAO is 0 to 1 target iterations, so there
is no wall-time win. On open-shell radicals it saves up to 7 target
iterations (CN), but the secondary SCF costs about as many iterations as it
saves, or more; they are cheap iterations in a small basis. The value is a
better starting point on hard open-shell cases, not a faster closed-shell
SCF. Fock projection beats overlap projection by 0 to 1 iterations.

## Screening

- **Schwarz** bounds on every 4-centre path, built so they can never
  underestimate (zero-valued table entries are floored; left unfloored, one
  such entry was measured to cost 1.5e-4 Ha)
- **LinK** (Ochsenfeld, White & Head-Gordon 1998) — exchange via
  significant-pair and density-pair lists; its scaling is being re-measured
- **QQR** (Maurer, Lambrecht & Ochsenfeld 2012) is implemented and
  validated as a bound but is *not* used in production: on LinK it screened
  only 0.009% more quartets than Schwarz at alkane_16 (measured against a
  LinK pair-list implementation that skipped quartets; not yet repeated on the
  current lists)
- **COSX** shell-pair screening uses a primitive-level Hölder bound that
  provably never underestimates; an overlap-based bound can underestimate,
  which silently corrupts K

## QM/MM embedding

QM/MM (electrostatic, polarizable and Gaussian-smeared embedding, link atoms,
boundary-charge schemes, and a `[qmmm]` CLI section that reads a PQR) has its
own page: [QM/MM](../using/qmmm.md), including [its CLI section](../using/qmmm.md#from-the-cli).

## Determinism

The Fock build's reduction folds partial matrices in a **strict ascending group
order**, independent of thread count and of the memory band width. Results are
bit-identical across `RAYON_NUM_THREADS`, a property pinned by tests.

A tree-fold reduction would be deterministic but would produce different
bits, since floating-point addition is not associative, so the sum must run
in ascending order.

## Cite

DIIS: Pulay 1980. MOM: Gilbert, Besley & Gill 2008. LinK: Ochsenfeld, White &
Head-Gordon 1998. COSX: Neese et al. 2009; overlap fit: Izsák & Neese 2011.
CSB/CSAM screening: Thompson & Ochsenfeld 2017. Local RI-K: Aquilante,
Pedersen & Lindh 2007 (LK); Zienau et al. 2009 and Maurer, Clin & Ochsenfeld
2014 (CDD); related local fitting work in the section above. DFT grids: Becke 1988,
Treutler & Ahlrichs 1995, Lebedev & Laikov 1999. Functionals through libxc
(Lehtola et al. 2018): PBE, B3LYP, ωB97X-V, SCAN, r2SCAN, VV10. D3(BJ): Grimme
et al. 2010, Grimme, Ehrlich & Goerigk 2011. IEF-PCM: Cancès, Mennucci &
Tomasi 1997; COSMO: Klamt & Schüürmann 1993. P-RFO: Banerjee et al. 1985;
Bofill 1994. Full entries in [References](../reference/references.md).
