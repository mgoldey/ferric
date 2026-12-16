# Beyond K: what limits a wB97X SCF once exchange is linear

wB97X/def2-SVP on all-anti alkanes, one thread (`OPENBLAS/RAYON/OMP_NUM_THREADS=1`), peak RSS
kept under 3 GB. Exchange is on its way to near-linear: exact short-range (SR, erfc) exchange
by LinK + CSB, a linear local fit for long-range (LR, erf) exchange (`lr_local_k`), and fewer
exact SR builds per SCF (`few_builds`). This directory measures everything else in an SCF
iteration, fits a scaling exponent to each piece, ranks ideas for the pieces that grow fastest,
and tests the most promising one.

## Verdict

- **Coulomb is the post-exchange bottleneck. It costs ~N^2 per build: the exponent is 2.1 from C64 to C96.**
  Past ~C40 only the split-RI-J tier fits in memory. That build takes 16 s at C40, 32 s at C64
  and 75 s at C96. At C64 it costs as much as the linear local LR exchange build (32 s), and by C96 it is ~1.5× that build (75 s against ~49 s extrapolated).
  Split RI-J has no tree, so its far field visits every (shell pair, aux atom) pair; only the
  constant per far term is small. The stored RI-J tensor is 15× faster per build (1.0 s at C40),
  but it grows as nbf^2.2 in both time and memory (2.1 GB at C40), so at these sizes it is not an
  option inside 3 GB.
- **The superlinear one-time steps come next, and they are already large.** Building the XC grid
  (Becke weights over all atom pairs, N^2.2–2.5) takes 70 s at C64 and 191 s at C96. That is more
  than all ten XC evaluations of the SCF together (59 s and 73 s). Two other one-time steps also
  grow superlinearly: hcore (N^2.6–3.4, 12 s at C64, 46 s at C96) and the RI metric Cholesky
  (5 s at C64, 14 s at C96).
- **Dense O(N³) linear algebra is small until ~5–15 k AOs.** At C96 diagonalization takes 5.6 s,
  Boys localization 9.9 s (needed only by the local exchange route) and the DIIS commutator about
  1.5 s (ferric forms one per iteration). Each goes as N^2.8–3.4, so these steps are the eventual wall, not today's.
- **XC evaluation is already linear** (N^0.6–1.4, 3.1 s at C40, 5.9 s at C64, 7.3 s at C96). Ideas that only
  make XC cheaper have nothing to gain asymptotically.
- **Best idea: ω-split electrostatics.** Pick a free ω_J (it does not have to be the functional's
  ω). Keep short-range J analytic and local. Put the long-range part of the NEUTRAL total charge
  (electrons plus nuclei) on one coarse grid, with analytic Gaussian smoothing and one isolated
  FFT per iteration. The feasibility test passed: the error is extensive at 1.1e-4 µEh per carbon
  (h = 1.0 bohr, C8 to C40), the work is linear (collocation) plus a negligible FFT, and the
  egg-box effect is ±0.0008 µEh at C8. Using the neutral source is essential. With the electrons
  alone, the error grows faster than N (−0.07, −0.13 and −0.32 µEh at C8, C12 and C20), because
  every charge error is multiplied by a potential that grows with the molecule. The SR half is
  linear: each shell pair has about 3400 SR partners at ω_J = 0.3 (2200 at 0.6), and that count is
  flat from C40 to C64. Still untested: a compiled collocation (the Python one is slow) and an SR J
  builder. Split RI-J refuses non-Coulomb operators.

## 1. Per-component cost and scaling

### How it was measured

- `rundft.py N PBE BUDGET` runs `ferric.run_dft` with `FERRIC_TIMING=1`, which prints ferric's
  own phase table, and `FERRIC_OOC_TRACE=1`. **PBE is used as "the SCF minus exchange".** It runs
  the same RI-J, grid, guess, DIIS and diagonalization as wB97X but builds no K. Logs are in
  `logs/pbe_c{8,12,20,40}.log`. A wB97X `rsh_sr_exchange="link"` run at C8 (below) shows where K
  sits. C40 used `memory_budget_gb=2.2`: the stored RI-J tensor (2.11 GB) fitted, the XC AO cache
  (2.4 GB) did not, so XC recomputed its AO blocks. Peak RSS was 3.07 GB (the per-build XC
  working set is uncharged, as ferric's own warning says). No run spilled to disk. C64 and larger
  were not run through `run_dft`.
- `comp.py N D.npy` times each piece at a fixed density with ferric's builders:
  `AoIntegrals.split_ri_j(def2-universal-jkfit).j(D)` (the tier `run_dft` switches to when the
  stored tensor does not fit), `xc_functional("HYB_GGA_XC_WB97X")` construction and `.eval(D)`,
  `ferric.boys_localize`, numpy `eigh` for the diagonalization and orthogonalizer, and a numpy
  DIIS. It runs with `FERRIC_MEM_BUDGET_GB=0.6`, so XC uses the same recompute tier at every
  size. Densities: converged PBE at C8–C40, and the projected STO-3G→def2-SVP density
  (`projected_density.py`, idempotent and about as local) at C40 (a check), C64 and C96. Output
  is in `comp.jsonl`; `fit.py` builds the tables.
- Exponent = the log–log slope against nao between neighbouring sizes. The machine was shared
  with two other single-thread jobs (load ~4 on 4 cores), so wall times carry ±20–30%.

### Fixed-density components (`comp.py`, s)

| component | C8 (202) | C12 (298) | C20 (490) | C40 (970) | C64 (1546) | C96 (2314) | exponents |
|---|---|---|---|---|---|---|---|
| split RI-J build | 0.865 | 1.57 | 4.24 | 16 | 31.8 | 74.8 | 1.53 → 2.00 → 1.95 → 1.47 → 2.12 |
| split RI-J setup (metric Cholesky) | 0.0769 | 0.11 | 0.339 | 2.1 | 5.22 | 14.5 | 0.93 → 2.26 → 2.67 → 1.95 → 2.53 |
| XC eval (recompute tier) | 0.35 | 0.956 | 1.55 | 3.1 | 5.85 | 7.33 | 2.59 → 0.97 → 1.02 → 1.36 → 0.56 |
| XC grid build (Becke) | 0.906 | 1.43 | 5.03 | 24.7 | 70.2 | 191 | 1.17 → 2.53 → 2.33 → 2.24 → 2.48 |
| diagonalization (X^T F X, eigh, back) | 0.00433 | 0.0154 | 0.0425 | 0.447 | 1.83 | 5.57 | 3.27 → 2.04 → 3.45 → 3.03 → 2.76 |
| DIIS, 8 commutators | 0.0122 | 0.0477 | 0.195 | 2.62 | 11.1 | 36.1 | 3.51 → 2.82 → 3.81 → 3.10 → 2.92 |
| Boys localization | 0.00547 | 0.0201 | 0.0593 | 0.617 | 2.84 | 9.91 | 3.35 → 2.17 → 3.43 → 3.27 → 3.10 |
| hcore (T + V_ne) | 0.0387 | 0.109 | 0.387 | 3.43 | 11.7 | 45.7 | 2.66 → 2.54 → 3.20 → 2.63 → 3.38 |
| S eigh | 0.00454 | 0.0079 | 0.0276 | 0.229 | 0.681 | 2.42 | 1.42 → 2.51 → 3.10 → 2.34 → 3.14 |

C40 with the projected density instead of the converged one: split RI-J 14.6 s (vs 16.0), XC 3.1 s (vs 3.1), diagonalization 0.43 s (vs 0.45). The density choice moves these numbers by less than the machine-load noise.

### ferric's own phase table (`run_dft` PBE, FERRIC_TIMING)

| ferric phase (PBE run_dft) | C8 (202) | C12 (298) | C20 (490) | C40 (970) | exponents |
|---|---|---|---|---|---|
| RI-J stored f32 tensor, per iteration | 0.0325 | 0.0812 | 0.223 | 1.04 | 2.36 → 2.04 → 2.25 |
| XC, per iteration | 0.337 | 0.611 | 1.3 | 3.64 | 1.53 → 1.52 → 1.50 |
| diagonalize, per iteration | 0.0074 | 0.014 | 0.0483 | 0.456 | 1.64 → 2.49 → 3.29 |
| DIIS commutator, per iteration | 0.00118 | 0.00191 | 0.00727 | 0.0866 | 1.23 → 2.69 → 3.63 |
| DIIS extrapolate, per iteration | 0.0011 | 0.0019 | 0.0042 | 0.0193 | 1.41 → 1.60 → 2.23 |
| guess (MINAO), once | 0.025 | 0.024 | 0.028 | 0.047 | -0.10 → 0.31 → 0.76 |
| RI-J tensor build, once | 0.821 | 1.95 | 5.77 | 26.5 | 2.22 → 2.18 → 2.23 |
| prepare (S, hcore, Schwarz), once | 0.028 | 0.099 | 0.373 | 4.02 | 3.25 → 2.67 → 3.48 |

(C40's XC is on the recompute tier and C8–C20's on the cached tier, so the XC exponent mixes
the two. The fixed-density row above keeps one tier throughout.) The XC grid build happens inside
`setup:prepare`/`ks:build-grids`. `FERRIC_TIMING` at C20 attributes 4.93 of its 5.25 s to
`xc:becke_grid`. In `ferric-dft/src/becke.rs` every grid point loops over all atom pairs.

### Where K sits (for scale; numbers from the sibling prototypes, same machine, 1 thread)

| per build, s | C8 | C20 | C40 | C64 | exponent (last interval) |
|---|---|---|---|---|---|
| SR exact LinK + CSB (erfc), `few_builds` | 9.8–15.8 | 53–96 | 134–170 | (~270, extrapolated) | 1.25 quartets, 1.34 wall (C20→C40) |
| LR local fit (lmo, t_m 1e-4), `lr_local_k` | 0.9 | 7.6 | 18.9 | 31.9 | 1.08 (C40→C64) |
| **J, split RI-J (this work)** | 0.87 | 4.2 | 16.0 | 31.8 | 2.1 (C64→C96; 74.8 s at C96) |
| J, stored f32 RI-J (memory nbf^2.2) | 0.03 | 0.22 | 1.04 | – (does not fit) | 2.25 |
| XC eval | 0.35 | 1.55 | 3.1 | 5.9 | 0.6–1.4 (7.3 s at C96) |
| diagonalization | 0.004 | 0.04 | 0.45 | 1.8 | 2.8–3.0 (5.6 s at C96) |
| Boys (local K needs it per iteration) | 0.005 | 0.06 | 0.62 | 2.8 | 3.1–3.3 (9.9 s at C96) |

wB97X `rsh_sr_exchange="link"` C8, ferric's own table: `fock_assembly`, which holds the exact SR K,
took 74.6 s over 10 iterations. `jk_build` (RI-J plus the fitted LR K) took 0.34 s, XC 4.1 s and
diagonalization 0.05 s. Exact SR exchange is 90% of the SCF.

### Which piece dominates, and when

The table below extrapolates power laws from the last measured interval. Treat it as a
projection, not a measurement.

- **Today (C40–C64), 1D:** exact SR K dominates while it is built every iteration. With the
  `few_builds` schedule (2 exact SR builds per SCF) and a cheap SR level costing about as much as
  the LR local fit, each remaining iteration at C64 is LR-K 32 + **J 32** + XC 6 + Boys 3 +
  diagonalization 2 s. **J is already the largest post-exchange term, and it grows fastest among
  the per-iteration pieces that matter today.** At C96 it reaches 75 s, while LR-K extrapolates
  to ~49 s: J has overtaken the linear local LR exchange between C64 and C96 (nao 1 500–2 300).
- **Diagonalization** (N^3, 1.8 s at C64) catches up with linear LR exchange near nao ~7 000 and
  with split RI-J near nao ~15 000.
- **Boys** (N^3.3, 2.8 s at C64) catches up with LR exchange near nao ~4 700, if a fresh
  localization is made every iteration.
- **The one-time XC grid build** (N^2.2) already costs more than the SCF's XC evaluations at C64.
  It overtakes a 10-iteration SCF's J (N^1.5–2) only slowly, but in a geometry optimization or MD
  run it is paid every step.
- **In 3D**, the prototypes measured exchange domains that keep growing to hundreds of waters
  (`lr_local_k`). Split RI-J's far-field fraction falls there too, so its N² term arrives later
  but with a larger near field. Untested here: no 3D component sweep was run.

## 2. Ideas, ranked

Criteria (the scorecard's): **extensive** (error per atom flat), **consistent** (A···B at
infinite separation = A + B), **one parameter with an exact limit**, **asymptotic scaling** first
and raw cost second. "Exists" means found in the crates. "Missing" means it would have to be
written.

| # | idea | replaces (measured exponent) | expected scaling | parameter → exact limit | extensive | consistent | exists in ferric | missing |
|---|---|---|---|---|---|---|---|---|
| 1 | **ω-split neutral electrostatics on one coarse grid** ("Gaussian-smoothed PME for molecules"): J, V_ne and V_nn split at a FREE ω_J. The SR halves stay analytic and local. LR: Gaussian-smoothed AO-pair densities and smoothed nuclei are collocated analytically on one uniform grid, with one isolated (Hockney) FFT per iteration, and the same collocation is applied as the adjoint for J_LR + V_ne,LR | split RI-J N^1.5→2.1; RI metric Cholesky N^2–2.7 (naux³ asymptotically); hcore V_ne N^2.6–3.4 | O(N) collocation + O(M log M) FFT (M ∝ box volume, so ∝ N for compact or 3D systems) + O(N) SR (SR partners/pair flat at C40→C64) | grid spacing h → 0 (the trapezoid on band-limited integrands converges exponentially). ω_J only moves cost between the halves; it is exact at any ω_J | **yes, measured**: 1.1e-4 µEh/C at h = 1.0, C8–C40 (neutral source). With electrons alone, NO (charge error × growing potential) | to the egg-box amplitude (±0.0008 µEh at C8, h = 1.0; ±2.2 µEh at h = 1.2) → exact as h → 0. Anchoring the grid to a global lattice removes the rigid-translation part | `lr_grid/lrgrid.py` (analytic smoothed collocation, Hockney FFT; Python); libint erf/erfc operators; `split_rij.rs` MD kernels and far-field tensors; `cfmm.rs` multipole machinery (gated, slow); erf/erfc point-charge md3c1e (COSX branch) | compiled collocation and gridding; an SR J builder for erfc (`SplitRiJ` refuses non-Coulomb), ideally a STORED local SR RI-J (the erfc 3-index tensor is sparse, so linear memory restores the stored tier's 15× speed); erf/erfc nuclear attraction in hcore; gradients |
| 2 | **One locality structure for the dense O(N³) algebra**: keep the LMOs between iterations (project the previous LMOs onto the new occupied space, then a domain-restricted Löwdin step) instead of a fresh Boys; update the density by curvy steps or occupied-virtual rotations restricted to the SAME domains (M_i, t_m) the local LR exchange uses; sparse DIIS commutator; sparse S^-1/2 by Newton–Schulz | diagonalization N^2.8–3.4; Boys N^3.1–3.3; DIIS commutator N^2.9–3.6; S eigh N^2.3–3.1 | O(N) for gapped systems | the exchange domain threshold t_m → 0 (dense limit = exact diagonalization), so ONE knob for K and the density | yes, gapped systems (truncation is per LMO domain) | yes: domains are built from per-atom quantities | `boys_localize` (dense Jacobi), LMO domains in `lr_local_k`, PAO machinery in `ferric-mp2`/`ferric-pbc` (local MP2) | sparse matrix layer, a projector-based LMO update, curvy-step or purification driver; no purification code anywhere in the crates |
| 3 | **Linear Becke partition**: neighbour lists, with only atoms whose cell function is not exactly 0 or 1 entering the product (the Stratmann–Scuseria–Frisch cutoff idea), shared with the CSB/LinK atom-pair lists | XC grid build N^2.2–2.5 (one-time; 191 s at C96 = 2.6× all SCF XC evaluations) | O(N) | none needed: the cutoff is exact for a partition whose cell function reaches exactly 0/1 (SSF), otherwise a 1e-14-style switch | yes | yes | `becke.rs` (all-pairs loop), `prune.rs` | the neighbour-list version; with SSF it changes the grid weights, so the reference energies shift at the grid-error level |
| 4 | **Fold J_LR into the XC digest** (a variant of 1): spread w_g ρ(r_g) from the DFT quadrature onto the coarse grid (NUFFT-style) and add v_J,LR(r_g) to v_xc before the one AO digestion | the second collocation pass of 1 | O(N) | XC grid + h. Two knobs (the XC grid error now enters J), which is why 1 ranks higher | expected yes with a neutral source | yes | XC batch digestion (`xc_batch.rs`) | point-to-grid spreading; v added in the digest |
| 5 | **Iteration count**: stitched-Fock guess plus the two-exact-build schedule (`few_builds`) | multiplies every per-iteration term (9 → 6 iterations) | same order, smaller constant | template size → full molecule | yes | yes (atom-pair blocks) | `few_builds/stitch.py`, `dm0=` | a fragment library or an on-the-fly template |
| 6 | Local XC screening tied to LMO domains | XC eval (already N^1.0–1.4) | O(N), as today | — | – | – | shell screening in `xc_batch.rs` | nothing worth adding: no asymptotic gain |
| 7 | Purification (SP2/TRS4) alone, without the shared domains | diagonalization N^3 | O(N) with sparse algebra | sparsity τ → 0 | yes (gapped) | yes | – | the whole sparse layer; error ∝ τ/gap. Ranked under 2 because 2 reuses a structure that exchange already pays for |
| 8 | CFMM / MARI-J (multipole tree for RI-J) | split RI-J N² | O(N) | multipole order and the well-separatedness criterion → exact | yes | yes | `cfmm.rs` (gated, a correctness reference, slower than direct J) | a performance build. Textbook. Kept as the fallback for 1 if collocation proves slow |

Why 1 leads: it attacks the piece that dominates the post-exchange iteration today (J), the
N^2 term behind it, and two superlinear one-time steps (the metric Cholesky and hcore's V_ne),
with one parameter. It is also the only idea that reuses the ω smoothing which already made LR
exchange tractable. Exchange needed nao·nocc grid solves, which is why `lr_grid` was refuted.
Coulomb needs one solve. Its pieces exist in the literature separately: Ewald and PME in
periodic codes, Fourier-transform Coulomb (Füsti-Molnár–Pulay) and GPW, which split by
plane-wave cutoff, and range-separated GDF (Ye–Berkelbach), which is periodic. The combination
here has not been tested in molecular Gaussian codes as far as LITERATURE.md shows: analytic ω
smoothing puts every pair on ONE coarse grid, core pairs included, with no multigrid levels and no
pseudopotentials; the neutral total charge is what makes the grid error extensive; and ω_J is
decoupled from the functional's ω.

## 3. Feasibility test: long-range Coulomb on one coarse grid (`jgrid.py`, `srj_count.py`)

**Set-up.** Fixed converged PBE densities, C8–C40. `jgrid.py` reuses `lr_grid/lrgrid.py`
(β = 0.307 smoothing, residual kernel erf(0.466 r)/r, Hockney 2× zero padding, margin 10 bohr,
collocation cut 1e-11). The cost per iteration is two collocation passes, one for ρ̃ and one for
J, with nothing stored (memory = the grid), plus one FFT. Two modes:

- **Electrons only:** E_J,LR = ½ tr(D J_erf), checked against ferric's exact four-centre
  `jk(D, "erf", 0.3)`.
- **Neutral (`--neutral`):** the nuclei are added as β-smoothed point charges, so the grid sees
  the neutral total charge. ferric has no erf nuclear-attraction integral to check against, so
  this mode is checked by self-convergence against h = 0.7. The electron-only mode confirms
  separately that the grid route converges to the exact J.

### Accuracy

| system | h | E_J,LR error vs exact, electrons only (µEh) | max abs ΔJ | neutral: error vs h = 0.7 (µEh) | neutral per carbon (µEh) |
|---|---|---|---|---|---|
| C8 | 1.2 | +1.440 | 1.5e-07 | +2.2191 | +0.27739 |
| C8 | 1.0 | -0.070 | 4.5e-08 | +0.0008 | +0.00009 |
| C12 | 1.2 | +2.163 | 1.5e-07 | +3.2185 | +0.26821 |
| C12 | 1.0 | -0.134 | 6.2e-08 | +0.0013 | +0.00011 |
| C20 | 1.2 | +3.198 | 1.4e-07 | +4.2895 | +0.21447 |
| C20 | 1.0 | -0.316 | 9.0e-08 | +0.0021 | +0.00011 |
| C40 | 1.2 | – (no exact ref) | – | +9.7581 | +0.24395 |
| C40 | 1.0 | – (no exact ref) | – | +0.0042 | +0.00011 |

- **The neutral source is extensive.** At h = 1.0 the error stays at 1.1e-4 µEh per carbon from
  C8 to C40 (0.004 µEh total at C40). At h = 1.2 it is ~0.24 µEh per carbon.
- **The electron-only source is not.** At h = 1.0 the error goes −0.07, −0.13, −0.32 µEh from C8
  to C20, i.e. −0.009, −0.011, −0.016 µEh per carbon. The grid misses electron charge
  (ΔN = −1.6e-8 at C8 to −3.8e-8 at C20, mostly the prototype's fitted AO normalization at ~1e-10
  relative), and that charge error is multiplied by the mean electron potential
  2E_J/N_e = 11.2, 13.6, 16.7 Eh, which grows with size (as log N in 1D, N^{2/3} in 3D).
  Including the nuclei cancels the potential, not the charge error. This is the design rule the
  test produced: **put the LR part of the whole neutral electrostatics on the grid, never J
  alone.**
- **Egg-box effect (size consistency).** At C8, shifting the grid origin by h/2 changes the
  neutral energy by −4.4 µEh at h = 1.2 (+2.22 → −2.15 vs the h = 0.7 reference) and by
  −0.0015 µEh at h = 1.0 (+0.00075 → −0.00075). A fragment's error therefore depends on where it
  sits on the grid, within ± that amplitude. At h ≤ 1.0 that is far below the µEh scale, and it
  vanishes as h → 0.

### Cost

| system | shell-pair blocks | points per block (h = 1.0) | grid points (h = 1.0) | Python collocation, 2 passes (s) | FFT (s) | split RI-J build (s) | exact `jk` erf (s) |
|---|---|---|---|---|---|---|---|
| C8 | 4460 | 9663 | 26650 | 14.4 | 0.015 | 0.9 | 7 |
| C12 | 7709 | 9147 | 33150 | 20.9 | 0.014 | 1.6 | 23 |
| C20 | 14205 | 8825 | 45500 | 32.4 | 0.010 | 4.2 | 62 |
| C40 | 30445 | 8619 | 76050 | 100.9 | 0.022 | 16.0 | – |

- The collocation work is linear in the significant shell pairs: blocks grow 4460 → 30445 from
  C8 to C40 (exponent 1.13 against nao), and the points per block are constant (~9 000 at
  h = 1.0, set by the smoothing width, not by the system). The FFT is negligible (0.02 s at C40
  on 76 k points, 8× padded).
- **The Python collocation is slow** (100 s at C40, against 16 s for split RI-J), so this test
  proves accuracy and work scaling, not speed. Work per pass is about
  blocks × points × nf² ≈ 30 445 × 8 600 × ~6 ≈ 1.6e9 multiply-adds at C40, which a compiled
  separable collocation (GPW codes reach ~1e9/s per core) would do in ~1–2 s per pass. That
  estimate is NOT measured.

### The short-range half (`srj_count.py`, a work model)

The model counts SR J shell quartets with an s-type bound (most diffuse primitive pair, largest
prefactor; τ = 1e-10). The bound is conservative and the counts are density-free, so they show
how the work grows, not how large it is.

| system | nao | shell pairs | ω_J | SR quartets | SR partners / pair | full-Coulomb quartets |
|---|---|---|---|---|---|---|
| C8 | 202 | 4434 | 0.3 | 5.8e+06 | 2615 | 9.83e+06 |
| C8 | 202 | 4434 | 0.6 | 4.27e+06 | 1925 | 9.83e+06 |
| C8 | 202 | 4434 | 1.0 | 3.52e+06 | 1589 | 9.83e+06 |
| C20 | 490 | 14111 | 0.3 | 2.29e+07 | 3249 | 9.96e+07 |
| C20 | 490 | 14111 | 0.6 | 1.5e+07 | 2126 | 9.96e+07 |
| C20 | 490 | 14111 | 1.0 | 1.2e+07 | 1695 | 9.96e+07 |
| C40 | 970 | 30231 | 0.3 | 5.15e+07 | 3404 | 4.57e+08 |
| C40 | 970 | 30231 | 0.6 | 3.29e+07 | 2175 | 4.57e+08 |
| C40 | 970 | 30231 | 1.0 | 2.6e+07 | 1721 | 4.57e+08 |
| C64 | 1546 | 49575 | 0.3 | 8.57e+07 | 3457 | 1.23e+09 |
| C64 | 1546 | 49575 | 0.6 | 5.43e+07 | 2192 | 1.23e+09 |
| C64 | 1546 | 49575 | 1.0 | 4.29e+07 | 1730 | 1.23e+09 |

- **The SR work is linear**: partners per shell pair are flat from C40 to C64 (3404 → 3457 at
  ω_J = 0.3), and SR quartets grow with exponent ~1.1, while full Coulomb grows as N_pairs².
- **The constant is large.** 26–86 million SR quartets at C40–C64 is the same order as exact SR
  exchange LinK (9.4e7 quartets at C40, 134–170 s). Four-centre SR J would therefore cost about
  as much as SR K. Raising ω_J from 0.3 to 1.0 removes only half the partners, because for
  diffuse pairs the cost comes from the overlapping charge clouds, not from the kernel's range.
  **The SR half should be a local, stored SR RI-J**: (P|erfc|μν) with P within range of the pair
  only (the same per-pair aux locality split RI-J already measures as "near"), and an erfc metric
  that is sparse. Not built here: split RI-J refuses non-Coulomb operators, and an erfc
  3-index block in Python would have taken the rest of the budget.

## Untested / open

- **A compiled collocation timing.** The ~1–2 s per pass at C40 is an estimate. The Python
  passes (100 s) are not representative.
- **The SR half as a local erfc RI-J**: accuracy (the robust-fit question again, now for
  Coulomb, where fitting errors are larger) and cost. The quartet model says it is linear, and
  nothing more.
- **The neutral mode's absolute accuracy** against an exact erf V_ne. ferric has no erf
  nuclear-attraction integral. Only self-convergence in h and the electron-only check against
  exact J were done.
- No SCF with the grid J, no gradients, no 3D system (water) in either the component sweep or the
  grid test, and no `run_dft` past C40 (memory: the C96 fixed-density sweep peaked at 2.87 GB with split RI-J and recomputed XC blocks).
- A cost model for idea 2 (dense → domain algebra) and idea 3 (linear Becke). Both are measured
  only as the problem: N^3 and N^2.2.
- Wall times were taken on a shared, loaded machine (±20–30%). The exponents come from
  neighbouring pairs, so a single noisy point moves one exponent by ~0.3.

## Files

| file | what |
|---|---|
| `env.sh` | thread pins, PYTHONPATH (the shared `fer_aux` wheel, `lr_grid`) |
| `rundft.py`, `run_pbe.sh`, `logs/pbe_c*.log` | `run_dft` PBE with ferric's phase table; saves the density to `.cache/` (gitignored by size) |
| `comp.py`, `run_comp.sh`, `comp.jsonl`, `fit.py` | fixed-density component sweep and the exponent tables |
| `projected_density.py` | C96 timing density (copy of `lr_local_k`'s, writing here; 1553 s STO-3G RHF) |
| `tables.py` | fills the README tables from the jsonl files |
| `xcsetup.py` | XC grid-build breakdown (`xc:becke_grid`) |
| `jgrid.py`, `run_jgrid.sh`, `jgrid.jsonl`, `jgrid_neutral.jsonl`, `jgrid_shift.jsonl` | the LR-Coulomb grid test |
| `srj_count.py`, `srj.jsonl` | SR J quartet model |
| `watchdog.sh` | kills a run above 2.9 GB RSS |
