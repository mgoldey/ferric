# Linear-cost local fit of long-range exchange (ω basis)

## Verdict

> **Update (SCF, 3D, size consistency — see "SCF, 3D water and size
> consistency" below):** in an SCF on alkanes the local K behaves exactly
> like the global fit (same iteration counts, energy within 0.01 µEh of an
> exact-LR SCF, domain flips harmless). In 3D it fails: in water clusters the
> domains do not saturate by 128 waters, the t_m = 1e-5 cut that held 1D to
> 1 µEh gives −2.8 µEh at 64 waters and grows faster than linearly, and the
> build is no faster than exact erf LinK. The 1D verdict below holds for
> chains only.

**It works, and the cost is linear in practice (1D).**

- **Accuracy.** The robust local fit of LR (erf, ω = 0.3) exchange builds K
  from `AoIntegrals.eri3_block` blocks. With one aux domain per LMO it
  reproduces the global ω fit to ≤ 0.005 µEh through C20. It is 0.77 µEh from
  exact erf K at C40, and −K stays negative semidefinite at every size.
- **Scaling.** The time exponent falls to **1.1** between C40 and C64. Exact
  erf LinK runs at 1.7–1.9, and the global ω fit at 3.3.
- **Speed (one thread).** The local build is **5–7× faster than exact erf
  LinK at C40** (19–30 s vs 139–195 s) and **10–14× faster at C64**
  (32–44 s vs 432 s).
- **Against the global ω fit.** For a fresh build, the local route wins from
  C8–C12. Per SCF iteration, with the global setup amortized, it wins from
  about C20 (nao ≈ 500). At C40 the global fit cannot run at all within a
  2 GB budget, because its dressed tensor is 12 GB.

**What it does not show:**

- **Large constant.** The domains are large even in 1D: each LMO needs the μ
  on 33–48 atoms and 600–800 aux functions. A 3D system will have far larger
  domains.
- **Truncation error.** The μ-truncation knob t_m gives an error of either
  sign, and it grows with N.
- **No SCF.** Nothing here was run in an SCF. Boys localization, which the
  route needs every iteration, scales as about N^3.4 in ferric and is not
  counted in the timings.
- **Noisy timings.** The machine was shared and loaded (load 4–6 on 4 cores).
  Repeated timings of the same build varied by up to ±30%.

The previous prototype, `lr_local_fit`, only measured accuracy. Two of its
claims needed correcting:

- **Its fit count was quadratic.** It fitted every (μ, i) pair, nao·nocc fits.
  A linear build must drop the μ that do not meet LMO i.
- **The drop is not free.** The erf kernel is smooth over the size of an
  orbital, so every part of φ_i's density counts with roughly the same weight.
  Dropping the μ with ⟨μ|φ_i⟩ < 1e-3 costs 9 µEh at C12. The cut has to go
  down to about 1e-5, roughly 12–15 bohr from the LMO.

## Method (`local_k.py`)

The test set is fixed RHF/def2-SVP densities: C4 and C20 from `lr_local_fit`,
and C8, C12 and C40 converged here. The occupied orbitals are Boys LMOs C with
centroids. The aux basis is `omega_basis` and the fit is robust (Dunlap):

    K = 2 Σ_i (X_iᵀ Cf_i + Cf_iᵀ X_i − Cf_iᵀ V Cf_i),   X_i[P, μ] = (P|μ i)

so `K_robust = K_exact − 2 Σ_i R_iᵀ R_i` (see `lr_local_fit/README.md`).

**Domains per LMO i:**

- **M_i.** The atoms A with max over μ on A of |(S C)_μi| ≥ t_m (`--tm`).
  ⟨μ|φ_i⟩ decays like the Mulliken populations. The raw coefficients do not:
  they keep ~1e-3 tails 20 bohr out, which cancel in the non-orthogonal basis.
- **λ range.** The AO-pair neighbours of μ, max |S_μλ| ≥ t_p (`--tc`, 1e-6).
  The orbital C is never truncated.
- **D_i.** The aux atoms within R = 6 bohr of M_i or of i's centroid.

**Fits:**

- `fit=pair` is `lr_local_fit`'s `mi_R6` scheme. Each (A ∈ M_i, i) is fitted
  in d(A, i) = the atoms within R of A or of the centroid, with one Cholesky
  per (A, i).
- `fit=lmo` is new here. All of (·, i) is fitted in D_i, with one Cholesky per
  LMO. It is a superset of every d(A, i), so it is at least as accurate and
  much cheaper to factor.

Both are robust, symmetric and bounded per LMO.

**Integrals (`mode=atom`).** There is one `eri3_block` call per μ-atom A:

- P on the union of the D_i that contain A,
- μ on A,
- λ on A's pair neighbours.

That block is contracted with every LMO that needs A. No integral is computed
twice. `mode=lmo` instead makes one call per LMO and recomputes the triples
the LMOs share. At C12 it took 34 s against 3.4 s.

The metric V is built once, at O(N²) cost: 0.07 s at C40.

**Dead ends** (earlier versions of `LocalK`, not reproducible with the final
script):

- **Truncating C by |C_λi|.** At C12, t = 3e-4 gave −3 µEh and t = 1e-3 gave
  +120 µEh, and |L| was still 32 of 38 atoms at 1e-4.
- **Choosing atoms by Mulliken population and refitting φ_i on them
  (Boughton–Pulay).** This was worse: +18 µEh at C12 even with a
  1 − ‖φ'‖² residual of 1e-5. Replacing φ_i by φ'_i is a first-order error.

## Results

The densities are RHF/def2-SVP. dE is in µEh against exact erf K from
`link_k(D, "erf", 0.3, thresh=1e-11, screening="csb")`. "min eig" is the
smallest λ of K c = λ S c. The exact K's value is 9.2e-5 at C8 and C12,
8.8e-5 at C20 and 8.9e-5 at C40.

### Reproduction of `lr_local_fit` (`check_C4.log`, `check_C20.log`)

| | C4 dE | C20 dE |
|---|---|---|
| lr_local_fit mi_R6 robust | 0.233 | 0.67 |
| this, fit=pair, no truncation (`--tc 0/1e-8 --tm 0`) | **0.233** | **0.671** |
| global ω fit (df_jk) | 0.212 | 0.486 |
| this, fit=lmo, no truncation | **0.212** | **0.486** |

`mode=lmo` and `mode=atom` agree to 1e-3 µEh.

### Accuracy with truncation (`time_C*.log`)

| C | global | pair t_m=1e-5 | pair 1e-4 | **lmo 1e-5** | lmo 1e-4 | min eig, all local |
|---|---|---|---|---|---|---|
| 8 | 0.245 | 0.320 | 0.346 | **0.245** | 0.271 | 9.06–9.11e-5 |
| 12 | 0.310 | 0.419 | 0.500 | **0.310** | 0.393 | 9.05–9.12e-5 |
| 20 | 0.486 | 0.676 | 0.670 | **0.491** | 0.489 | 8.71–8.80e-5 |
| 40 | – (12 GB) | 1.103 | 1.797 | **0.774** | 1.475 | 8.83–8.93e-5 |

**The t_m scan at C12** (pair fit; untruncated = 0.418):

| t_m | dE | change from untruncated |
|---|---|---|
| 1e-5 | 0.418 | 0 |
| 3e-5 | 0.467 | +0.05 |
| 1e-4 | 0.500 | +0.08 |
| 3e-4 | 0.682 | +0.26 |
| 1e-3 | 9.09 | +8.7 |
| 1e-2 | 1654 | +1654 |

**The truncation error has no fixed sign.** C20 at t_m = 3e-4 gave 0.395,
below the untruncated 0.671. At C40, t_m = 1e-4 adds about 0.7 µEh, so
**t_m = 1e-5 is needed for about 1 µEh at C40**.

**Positive semidefiniteness.** K stays PSD in every run: the min eig is never
negative and is within 1.5e-6 of the exact K's. So −K stays negative
semidefinite.

### Time of one LR K build (`summary.txt`)

One thread throughout (`RAYON_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`). Local
times are the faster of 2 builds. LMOs are given; localization is listed
separately below.

| C | nao | naux | exact link_k (s) | global setup + k(D) (s) | local pair 1e-4 (s) | local lmo 1e-4 (s) | local lmo 1e-5 (s) |
|---|---|---|---|---|---|---|---|
| 8 | 202 | 330 | 5.5 | 0.68 + 0.45 | 1.6 | 0.9 | 1.1 |
| 12 | 298 | 490 | 15.9 | 2.4 + 1.7 | 3.5 | 2.6 | 3.2 |
| 20 | 490 | 810 | 38.8 | 9.3 + 12.2 (spilled) | 10.9 | 7.6 | 9.5 |
| 40 | 970 | 1610 | 139–195 | refused / 12 GB | 29.5 | 18.9 | 30.3 |
| 64* | 1546 | 2570 | 432 | – | 44.1 | 31.9 | – |

\* The C64 and C40* timing runs use a cheaper density (`projected_density.py`):
converged RHF/STO-3G orbitals projected into def2-SVP and S-orthonormalized.
It is idempotent and about 10% more local than the real C40 density (|M| 30.6
vs 33.2 atoms). C40* gives exact 195 s, pair 25.8 s and lmo 19.3 s.

**Scaling exponents** (log–log slope against nao):

| method | C8→C40 | last interval |
|---|---|---|
| exact erf LinK | 2.0 | 1.9 (C20→C40); 1.7 (C40*→C64*) |
| global ω fit, setup + k | 3.3 (C8→C20) | – |
| local, pair fit | 1.9 | 1.45 (C20→C40); **1.15** (C40*→C64*) |
| local, lmo fit | 1.9 | 1.34 (C20→C40); **1.08** (C40*→C64*) |
| local flops / integral triples | – | 1.20 / 1.29 (C40*→C64*) |

The local slope falls with size until the domains stop growing at the chain
ends. At t_m = 1e-4, |M| goes 23 → 27 → 32 → 33 → 31 atoms and |D| goes
26 → 34 → 42 → 46 → 46. The per-atom integral block's P range, the union of
the D_i that contain A, spans about ±30 bohr, so it saturates only near C40.
Above C20 it is linear.

**Where the time goes.** At C40 with lmo 1e-4:

| part | time (s) | notes |
|---|---|---|
| `eri3_block` (Rust) | 12.4 | 0.33e9 AO-level triples, about 25 M/s |
| contraction | 1.9 | |
| fits | 2.7 | |
| K accumulation | 1.7 | |
| Python glue | 0.1 | |

The dense algebra runs at 25 GFLOP/s with the lmo fit. The pair fit runs at
13 GFLOP/s because it makes thousands of small Cholesky solves of about
600 functions.

**Python overhead does not dominate, even at C8.** The "other" time is
0.01–0.12 s (under 1%) and the numpy calls are large. The measured times are
therefore close to a compiled cost. The only gain from compiling would be
batching the pair fit's solves, about 13 → 25 GFLOP/s, which would save
about 4 s at C40.

**Integral counts against the global fit.** The global fit computes the unique
naux·nao(nao+1)/2 triples:

| | local (AO-level triples) | global | local share |
|---|---|---|---|
| C40 | 0.33e9 | 0.76e9 | 43% |
| C64* | 0.59e9 | 3.07e9 | 19% |

**Not in the build times:**

- **Boys localization:** 0.1 s (C20), 1.2 s (C40), 5.9 s (C64), about N^3.4.
- **Domain setup:** ≤ 0.65 s.

**Memory.** Peak RSS of the local route is 0.7 GB at C40 and C64. The global
fit's dressed (P|μν) tensor is 12 GB at C40. At C20 it is 1.56 GB, which
already spills under a 2 GB budget.

## Crossovers

- **Local vs exact erf LinK.** Local is faster at every size tested, already
  at C4 (0.17–0.26 s vs 0.7–1.1 s). The gap widens from 3–6× at C8 to
  5–7× at C40 and 10–14× at C64. At t_m = 1e-5, which is needed for about
  1 µEh at C40, it is 4.6×.
- **Local vs the global ω fit, fresh build** (3-index setup + k): the global
  fit is faster at C8 only against the pair fit (1.1 vs 1.6 s; the lmo fit
  is 0.9 s). Local wins from C12.
- **Local vs the global ω fit, per SCF iteration** (setup amortized, k(D)
  only): global takes 0.45, 1.7 and 12.2 s at C8, C12 and C20; local (lmo
  1e-4) takes 0.9, 2.6 and 7.6 s. The crossover is between C12 and C20, at
  nao ≈ 400.

  At C40 the global k(D) extrapolates to about 190 s, from 976 GFLOP at
  C20's rate, and needs a 12 GB tensor. The local route needs 19–30 s and
  0.7 GB.

  The local route could cache its integral blocks across iterations, since
  only C changes. That cache is O(N) but 2.6 GB at C40, and per-iteration
  cost would drop to about 6 s.

## Caveats

- **1D only.** Domains in 3D (a water box, a protein) hold many more atoms
  inside a 12–15 bohr M_i reach plus R = 6. Here |D_i| is already 600–800
  aux functions in a chain.
- **Every number is at a fixed density.** There was no SCF. The local K's
  domains depend on the LMOs, so the energy is not exactly variational in an
  SCF that re-localizes.
- **The real-density timings stop at C40.** C64 uses the projected density.
- **Global C40 was not run.** Its 12 GB dressed tensor would have to spill to
  a shared disk that had 4–8 GB free, and the run refused once when /tmp fell
  below its safety margin.

## Next

1. **Choose M_i by a residual instead of t_m.** The robust error of a dropped
   (μ, i) is (μi − fit | μi − fit). A per-LMO error budget would make the
   error controlled rather than sign-indefinite.
2. **Treat the dropped μ coarsely.** The erf kernel is smooth, so a monopole
   or the global small fit could carry the tail. That might allow
   t_m ≈ 1e-3, with |M| about 19 atoms instead of 33–48.
3. **Shrink the per-atom P range.** Use each (A, i)'s own D_i, not the union.
   The integral part is about 65% of the time.
4. **Cache integrals and localize cheaply.** Cache the integral blocks across
   SCF iterations and use a linear-scaling localizer, then run an SCF through
   a custom K callback.
5. **Measure 3D domain sizes.** Try a water cluster first; the 1D result does
   not predict 3D. (Done below: the domains are about 13× larger in aux
   count, and t_m = 1e-5 is not accurate enough in 3D.)

## SCF, 3D water and size consistency

Everything in this section uses the ω-family **level-1** aux basis
(`lr_family/family.py`, `family_basis(zs, 1)`: 9 functions on H, 46 on C/O),
not `omega_basis`, so "global" means the global level-1 fit. The local K is
`fit=lmo`, `mode=atom`, R = 6 bohr, t_p (`--tc`) = 1e-6. One thread, on a
shared machine at load 3–7, so times are ±30% or worse; ratios between runs
made at the same time are better than absolute numbers.

### 1. In the SCF (`scf_local.py`, `scf/`)

`scf_local.py` is few_builds' wB97X loop (`fb.System`: split-RI-J with
jkfit, exact SR K_erfc by LinK + CSB every iteration, V_xc from
`XcFunctional.eval`, DIIS(8)) with the LR K built three ways:

- **exact:** `link_k(D, "erf", 0.3, thresh=1e-11, screening="csb")`;
- **global:** the level-1 fit through `df_mo` (nothing naux·nao² stored);
- **local:** Boys LMOs of the current density every iteration, then the
  local K. `--warm` starts Boys from the previous LMOs rotated onto the new
  occupied space (Procrustes); cold starts from the canonical MOs.

All runs start from the same idempotent guess, 2CCᵀ of the MINAO guess'
top natural orbitals (`--purify`). The local K needs D = 2CCᵀ; from the raw,
non-idempotent MINAO density the local run took one more iteration to the
gate (10 vs 9, `scf/unpurified/`), only because its first Fock used a
different density. The loop runs to rms(ΔD) < 1e-8; "gate" is the first
iteration that passes ferric's gate (rms 1e-6, max 1e-5, |ΔE| 1e-3).

| system | LR K | gate | iters to 1e-8 | E_SCF − E_SCF(exact) | fixed-density error at the exact-SCF D |
|---|---|---|---|---|---|
| C8 (nao 202, naux 530) | exact | 9 | 12 | 0 (−315.3949212555) | 0 |
| | global level 1 | 9 | 12 | +0.0051 µEh | +0.0051 µEh |
| | local t_m 1e-5, cold / warm | 9 / 9 | 12 / 12 | +0.0047 µEh | +0.0047 µEh |
| C20 (nao 490, naux 1298) | exact | 9 | 12 | 0 (−786.6963034615) | 0 |
| | global level 1 | 9 | 12 | +0.0063 µEh | +0.0063 µEh |
| | local t_m 1e-5, cold / warm | 9 / 9 | 12 / 12 | +0.0103 µEh | +0.0105 µEh |
| | local t_m 1e-4, warm | 9 | 12 | +0.0071 µEh | +0.0048 µEh |

- **Same iterations.** Every variant passes the gate at iteration 9 and
  reaches 1e-8 at iteration 12. The local SCF's energies match the exact
  SCF's to 2.4e-8 Eh at every iteration; the trajectories are the same.
- **The converged error is the fixed-density error.** At t_m = 1e-5 the SCF
  error equals the error of the local K at the exact SCF density to 0.2 nEh
  (it is 0.2 nEh lower, as a variational energy should be). The density
  error is second order: E_exact at the local SCF's density is only 0.5 nEh
  above E_exact at its own.
- **At t_m = 1e-4 the SCF energy is 2.3 nEh above the same functional at the
  exact density.** A variational SCF would sit below it. This is the size of
  the domain noise and of the gap between the local Fock and the true
  gradient of the local energy (probe below); it is far below the fit error
  that matters (µEh).

**Domain flips.** LMOs are matched between iterations by largest overlap.
"Flipped" means M_i or D_i gained or lost an atom (C20, 81 LMOs):

| iteration | 2 | 3 | 4 | 5 | 6 | 7–12 |
|---|---|---|---|---|---|---|
| t_m 1e-5: LMOs with M_i changed / D_i changed | 76 / 66 | 10 / 6 | 36 / 24 | 16 / 16 | 6 / 4 | 0 / 0 |
| t_m 1e-4 | 61 / 58 | 10 / 4 | 9 / 4 | 0 / 0 | 0 / 0 | 0 / 0 |
| rms(ΔD) after the iteration | 5e-3 | 1.3e-3 | 1e-4 | 4e-5 | 1e-5 | ≤ 2.7e-6 |

The domains freeze once rms(ΔD) is about 1e-5, three iterations before the
gate. The flips that happen earlier leave no mark on DIIS: the error vector
and energies follow the exact run. Cold and warm Boys give the same LMOs
and the same energies to 2e-12 Eh; warm only cuts the Boys sweeps from 11–12
to 7 → 2. Boys takes 0.1 s per iteration at C20, so it does not matter here
(it is 82–197 s for 640 orbitals, below).

**Smoothness probe** (`--probe-at`, `scf/C20_probe_*.log`). At the converged
local density, E_local(D(ε)) along a random occupied–virtual rotation
(ε = ±1e-4 … ±2e-3). A random rotation is delocalized, so it flips many
domains: 9–78 of 81 LMOs change M_i relative to ε = 0 at t_m = 1e-5. Even so:

- dE is quadratic: dE/ε² = 8.98, 8.90, 8.89 and 8.88 Eh at |ε| = 1e-4,
  5e-4, 1e-3 and 2e-3.
- The odd part, (dE(+ε) − dE(−ε))/2, is +0.7, +0.8, −0.03 and −1.6 nEh. It
  does not grow with ε, so it is noise, not a gradient error. **The domain
  noise in the energy is about 1 nEh (0.001 µEh).**
- At t_m = 1e-4, probed off its own minimum, the Fock predicts a slope
  of −1.5e-5 Eh per unit ε. The odd part gives −1.0e-9, −0.3e-9, −1.6e-9
  and −18.5e-9 Eh at the four ε (the Fock's: −1.5, −7.6, −15 and −30 nEh).
  It is noisy at the few-nEh level, and the Fock is not exactly the energy's
  gradient.

**Cost per SCF iteration at C20** (LR part only, loaded machine): exact
101 s, global (`df_mo`, recomputing its integrals) 65 s, local 27–34 s.

### 2. 3D: water clusters (`water.py`, `local_k3d.py`, `radius.py`, `water/`)

**Geometry.** A simple-cubic lattice of rigid waters at liquid number
density (a = 3.104 Å), each randomly oriented (seed 0) with intermolecular
O···H ≥ 1.65 Å and H···H ≥ 1.9 Å. A cluster of n waters is the n nearest
the centre of an 8³ box, so the clusters are nested spheres. The outermost
atom is at 11.5, 15.7 and 19.6 bohr from the centre for n = 32, 64 and
128. It is not a liquid (6 neighbours at 3.10 Å, no H-bond network), but
the atom density is right, and that sets the domain size.

**Density.** Converged RHF/STO-3G orbitals projected into def2-SVP and
S-orthonormalized (`projected_density.py`'s recipe). The STO-3G HOMO–LUMO
gaps are 0.87, 0.79, 0.71 and 0.72 Eh at 8, 32, 64 and 128 waters.

**The projected density is too local, and more so in 3D than in the
chains.** Real RHF/def2-SVP densities were run at 16 and 32 waters (gaps
0.53 and 0.51 Eh):

| | \|M\| atoms, t_m 1e-5 | \|M\| atoms, t_m 1e-4 | log₁₀ q decay per bohr (8–11 bohr) | bulk \|M\| estimate (from 32 waters), 1e-5 |
|---|---|---|---|---|
| 16 waters, projected / real | 39.8 / 43.7 (+10%) | 28.1 / 31.9 (+14%) | | |
| 32 waters, projected / real | 59.4 / 73.7 (+24%) | 36.5 / 43.9 (+20%) | −0.28 / −0.20 | 181 / 326 atoms |

The 1D chains showed the same 10% at C40. In water at 32 waters, the
real density's ⟨μ|φ_i⟩ decays 30% more slowly, so the bulk domain
*volume* would be about 1.8× the projected one. **Every 3D domain size and
cost below is a lower bound.** The real-density bulk estimate is
|M| ≈ 300 atoms, |D| ≈ 750 atoms, ≈ 16 000 aux per LMO. It comes from a
32-water cluster only (8–11 bohr of decay data), so it is rough.

**`local_k3d.py`** is the same K as `LocalK.build(V, "atom", "lmo")`, checked
to 4e-15. local_k.py keeps every X_i at once (15.8 GB at 128 waters) and
makes one `eri3_block` per atom over the union of the D_i. Instead,
local_k3d.py splits the LMOs into spatially compact groups whose X_i fit a
budget (`--xgb 0.8` GB), runs the atom-blocked pass per group, and cuts each
block along λ to ≤ 0.25 GB. Integrals that two groups share are computed
twice. "Recompute" is the integral count over the unbatched count.

#### Domain sizes (same cuts as the 1D study; mean over all LMOs / the LMOs within 6 bohr of the centre)

| waters | atoms | nao | naux | t_m | \|M\| atoms all / core | \|D\| atoms all / core | \|D\| aux all / core | X, all LMOs |
|---|---|---|---|---|---|---|---|---|
| 16 | 48 | 384 | 1024 | 1e-5 | 39.8 / 45.0 | 47.1 / 47.9 | 1010 / 1023 | 0.21 GB |
| 32 | 96 | 768 | 2048 | 1e-5 | 59.4 / 78.8 | 85.3 / 94.2 | 1850 / 2017 | 1.1 GB |
| 64 | 192 | 1536 | 4096 | 1e-5 | 79.9 / 119.0 | 129.6 / 172.1 | 2802 / 3704 | 4.8 GB |
| 128 | 384 | 3072 | 8192 | 1e-5 | 95.9 / 156.4 | 171.8 / 280.6 | 3718 / 6066 | 15.8 GB |
| 128 | | | | 1e-4 | 51.1 / 75.9 | 111.4 / 187.2 | 2411 / 4065 | 5.5 GB |
| 128 | | | | 1e-6 | 163.6 / 266.7 | 249.2 / 354.9 | 5428 / 7648 | 39.4 GB |
| bulk estimate (projected D) | | | | 1e-5 | ≈ 160 | ≈ 480 | ≈ 10 000 | |
| 32, real RHF/SVP D | 96 | 768 | 2048 | 1e-5 | 73.7 / 86.9 | 90.3 / 94.7 | 1939 / 2030 | 1.5 GB |
| bulk estimate (real D, rough) | | | | 1e-5 | ≈ 300 | ≈ 750 | ≈ 16 000 | |
| C40 chain (1D, for scale) | 122 | 970 | 1610 | 1e-5 / 1e-4 | 33–48 | ≈ 46 | 600–800 | |

**The domains do not saturate by 128 waters.** The core LMOs' D_i still
grows from 64 to 128 waters (172 → 281 atoms) and still reaches the
surface. `radius.py` measures how fast ⟨μ|φ_i⟩ decays around a core LMO:

- log₁₀ q(A, i) falls 0.29–0.32 per bohr (median, 8–18 bohr). The spread
  about that is 0.63 decades.
- At t_m = 1e-5, the farthest M atom of a core LMO is at 15.0 bohr in the
  64 cluster (median) and 17.1 bohr in the 128 cluster. 94% of core LMOs
  reach the 128 cluster's surface.
- Integrating P(q ≥ t_m | d) over a bulk liquid's atom density gives
  |M| ≈ 160 atoms (55 waters) at 1e-5. The 64 and 128 clusters give 156 and
  164, and the 128 core LMOs already hold 156, so **M saturates near 128
  waters.**
- D_i pads M_i by R = 6 bohr: about 480 atoms (160 waters, ≈ 10 000 aux)
  per LMO. That number comes from a sphere model; a cluster big enough to
  contain it needs about 370 waters for the central LMO alone.

So in bulk water **each LMO fits in about 10 000 aux functions**, against
600–800 in a chain: 13× the size, and about 2000× the Cholesky work per
LMO. At t_m = 1e-4 the bulk |M| is about 77 atoms and |D| about 290 atoms
(≈ 6200 aux).

#### Accuracy (dE = E_LR(local) − E_LR(exact erf LinK), µEh, at the projected densities)

| waters | global level 1 | local t_m 1e-6 | 3e-6 | **1e-5** | 3e-5 | 1e-4 |
|---|---|---|---|---|---|---|
| 8 | +0.007 | +0.007 | | −0.005 | | −0.082 |
| 16 | +0.007 | +0.007 | | **−0.102** | | −0.752 |
| 16, real RHF/SVP density | | +0.009 | | +0.006 | | −0.199 |
| 32 | +0.006 | −0.010 | −0.102 | **−0.785** | −3.21 | −8.69 |
| 32, real RHF/SVP density | | | | −0.033 | | −2.18 |
| 64 | – | – | – | **−2.79** | – | −31.5 |

- **The truncation error grows faster than the cluster** at t_m = 1e-5:
  −0.10, −0.79 and −2.79 µEh at 16, 32 and 64 waters, a factor of 7.7 and
  then 3.5 per doubling. It will stay superlinear until the domains
  saturate. Per water it is −0.024 at 32 and −0.044 at 64. The chain's was
  0.006 per atom at C40, and constant.
- **It is negative,** below exact, as it was at t_m = 1e-4 in the chains.
  The global fit sits at +0.006–0.007 µEh at every size.
- **It converges to the global fit as t_m → 0:** at 32 waters, t_m = 1e-6
  gives −0.010 (global +0.006).
  - But at 32 waters t_m = 1e-6 already puts 83 of 96 atoms in M.
  - At 128 waters, t_m = 1e-6 has core LMOs with |M| = 267 and |D| = 355
    atoms out of 384, so the "local" fit there is a global fit per LMO.
- **t_m = 1e-4 is out:** −31.5 µEh at 64 waters.
- **The real density's smaller error at 32 waters (−0.033 µEh) is not a
  better cut.** Its domains already hold 74 of the 96 atoms, so less is
  truncated. The truncation error appears once the cluster outgrows the
  domain, and the real density's domains are larger. At 64+ waters it would
  follow the projected density's growth, shifted to larger clusters.

#### Time of one LR K build (one thread, s)

| waters | exact erf LinK | global level 1: df_jk setup + k(D) | local t_m 1e-5 (measured) | groups / recompute | local, unbatched (est.) | local t_m 1e-4 |
|---|---|---|---|---|---|---|
| 8 | 2.8–6.6 | 1.3 + 0.8 | 1.6 | 1 / 1.0 | 1.6 | 1.5 |
| 16 | 18.7 | 10.9 + 9.6 | 10.2 | 1 / 1.0 | 10.2 | 8.8 |
| 32 | 163–174 | 9.7 GB tensor: not run (`df_mo` route 456–542) | 107–163 | 2 / 2.0 | 78–113 | 54.5 |
| 64 | 746 | 77 GB tensor | 1726 | 8 / 7.0 | ≈ 560 | 822 (4 / 3.2) |
| 128 | 3313 | 620 GB tensor | not run | 30 / 13.2 (0.8 GB); 11 / 6.6 (2 GB) | ≈ 2800 (15.8 GB of X) | |

"Unbatched (est.)" removes the recompute: the measured integral and
contraction times are divided by the recompute factor, and fits and K are
kept as measured. At 128 waters nothing was built. That row is the counted
work at rates measured at 64 waters on the same machine:

- 16.5e9 AO-level triples at 20 M/s gives 810 s;
- 32 TFLOP of fits at 17 GFLOP/s gives 1870 s.

The same estimator gives the 32-water build to ±30%.

**Where the 3D build goes:** the fits. At 64 waters, `fit` + `kloc` is
370 s and the integrals are 173 s (unbatched). The fit work Σ|D_i|³/3 grows
from 0.9 TFLOP (32 waters) to 6.4 (64) and 32 (128). The bulk estimate is
about 1.7 TFLOP per water, or about 100 s per water at 17 GFLOP/s, for the
fits alone, once the domains saturate.

**Crossovers:**

- **Exact erf LinK.** At t_m = 1e-5 the local build wins only up to 32
  waters (by up to 1.6×), where the domains are nearly the whole cluster.
  There it is a global fit done LMO by LMO. At 64 waters, with a 4 GB peak, it is 2.3× slower
  than LinK (1726 vs 746 s). Unbatched it would be 1.3× faster, but that
  needs 4.8 GB of X.
- **At 128 waters.** Exact LinK takes 3313 s, N^2.15 from 64 waters. The
  local build is estimated at about 2800 s unbatched, which needs 15.8 GB of
  X. Within a 4 GB peak (2 GB groups, recompute 6.6) it is about 7300 s. So
  it is at best 1.2× faster and, within the memory budget, 2.2× slower,
  with an error that by extrapolation is several µEh.
- **The global level-1 fit.** It is as fast as the local build per
  iteration at 16 waters (9.6 vs 10.2 s), but its naux·nao² tensor leaves
  a 4 GB budget at about 24 waters.
- **Asymptotically.** In bulk the local fit's cost is linear at about 100
  s per water with the projected density. With the real density's larger
  D_i (about 16 000 aux) the Σ|D_i|³ fit work is about 4× that. Exact erf
  LinK would have to exceed that per water before the local route paid. It
  is about 12 s per water at 64 waters (26 s at 128), and it should level
  off too once its density matrix range is inside the cluster. **No crossover was found, and with
  t_m = 1e-5 the local error (µEh) is 100–1000× the global fit's.**

### 3. Size consistency (`sizecons.py`, `sizecons/`)

**Far apart, D_AB = D_A ⊕ D_B** (block-diagonal monomer densities, RHF/def2-SVP):

| | err(A) | err(B) | err(AB) | err(AB) − err(A) − err(B) |
|---|---|---|---|---|
| water···water 50 Å, local t_m 1e-5 and 1e-4 | +0.007765 | +0.007765 | +0.015530 | +2.9e-9 µEh |
| water···water 50 Å, global level 1 (`df_mo`) | +0.007782 | +0.007781 | +0.015569 | +5.4e-6 µEh |
| C8···C8 30 Å, local t_m 1e-5 | +0.004238 | +0.004238 | +0.008477 | 0 |
| C8···C8 30 Å, local t_m 1e-4 | +0.030070 | +0.030070 | +0.060139 | −7e-9 µEh |
| C8···C8 30 Å, global level 1 (`df_mo`) | +0.005068 | +0.004340 | +0.008945 | −4.6e-4 µEh |

**The local error is exactly additive.** Boys keeps every LMO on one
fragment, and no M_i or D_i crosses the gap. The ⊕ structure is then exact,
to the last digits. The global fit is additive only to its numerical floor:
its C8 monomer and the same monomer translated already differ by 7e-4 µEh.

**Water dimer scan** (O···O 3.0–16 Å along the lattice direction, each
point with its own RHF/def2-SVP density; `sizecons/scan.log`):

- **At t_m = 1e-5 the curve is smooth.**
  - The local error tracks the global fit's to ≤ 0.0005 µEh at every
    distance.
  - The non-additive part (err(AB) − both monomers') goes from −0.008 µEh
    at 3 Å to below 1e-4 µEh from 6.5 Å, and to below 1e-6 µEh from 12 Å,
    where the domains stop crossing.
  - The steps between neighbouring points are ≤ 0.001 µEh.
- **At t_m = 1e-4 it is not smooth.** Domain membership changes between
  4 and 6 Å, and the error jumps by +0.005, +0.007, −0.007, −0.016 and
  +0.020 µEh between neighbouring 0.25 Å points. That is a kinked binding
  curve at the 0.02 µEh level, harmless for energies, but a force-field-style
  discontinuity.

### Verdict of this section

1. **SCF: works.** The local K drops into the DIIS loop with no change:
   - It takes the same iterations as the global and the exact LR (gate 9,
     1e-8 at 12) at C8 and C20.
   - The converged error equals the fixed-density error (+0.010 µEh at
     C20).
   - Domain flips stop three iterations before the gate, and their energy
     noise is about 1 nEh.
   - Re-localizing every iteration costs nothing in 1D. Warm-started Boys
     only saves sweeps.
2. **3D: fails as built.**
   - The domains need about 10 000 aux functions per LMO in bulk water with
     the projected density (about 16 000 with a real one), and do not
     saturate by 128 waters.
   - t_m = 1e-5 costs −2.8 µEh at 64 waters, growing superlinearly.
   - The build is no faster than exact erf LinK at 64 waters under a 4 GB
     peak.
   - The route needs a much cheaper treatment of the μ beyond about 10 bohr
     (Next 1–2) before it can compete in 3D. Making 1D domains smaller is
     not enough.
3. **Size consistency: exact** for separated fragments. It is smooth at
   t_m = 1e-5 and kinked at 1e-4.

**Not tested:**

- an SCF in 3D;
- an SCF at C40+;
- real (non-projected) densities beyond 32 waters (at 32 the real density's
  |M| is 20–24% larger, its decay 30% slower);
- clusters large enough to contain a saturated D_i (about 370+ waters);
- the 128-water local build and its error;
- a liquid geometry (MD snapshot) instead of the lattice;
- multi-threaded times;
- gradients (the t_m = 1e-4 probe shows the local Fock is not exactly the
  energy's gradient).

## Files

- **Scripts:**
  - `local_k.py`: the method and its driver.
  - `timing.sh`: the final timing pass.
  - `summarize.py`: produces `summary.txt`.
  - `projected_density.py`: the C40/C64 timing densities.
  - `env.sh`: the environment settings. It needs a wheel of branch
    `feat/python-eri3-block`, which adds `AoIntegrals.eri3_block`.
  - `scf_local.py`: the wB97X SCF with exact / global / local LR K
    (`--warm`, `--purify`, `--at`, `--eval-at`, `--probe-at`). It imports
    `../few_builds/{fb,scf}.py` and `../lr_family/family.py`, so run it with
    those on `PYTHONPATH` (it adds them itself).
  - `scf/run_scf.sh`, `scf/run_scf2.sh`: the SCF runs in the order made.
  - `water.py`: the cluster geometries, the projected and the RHF/def2-SVP
    densities, and the dimer geometries.
  - `local_k3d.py`: the memory-bounded build, domain statistics, and exact
    and global references.
  - `radius.py`: the decay of ⟨μ|φ_i⟩ and the bulk domain estimate.
  - `water/recompute.py`: counts the recompute of the LMO grouping.
  - `water/global_dfjk.py`: the stored global fit at 8 and 16 waters.
  - `sizecons.py`: the `far` and `scan` size-consistency tests.
- **Outputs:**
  - `time_C{8,12,20,40}.{log,json}`, `time_proj_C{40,64}.{log,json}`,
    `check_C4.log`, `check_C20.log`.
  - `scf/*.{log,json}` (`scf/unpurified/` holds the first C8 runs, made from
    the raw MINAO guess).
  - `water/acc_*`, `water/stats_128*`, `water/radius_*`,
    `water/recompute_*`, `water/time_32.json`, `water/exact_*.json` (cached
    exact energies and times), `water/global_dfjk.*`, `water/dens.log`.
  - `sizecons/{far,scan}.log` and `sizecons/sizecons_{far,scan}.json`.
- **`.cache/`:** the C8, C12 and C40 RHF densities, converged with
  `../pao_df/dump_density.py`, the projected densities, the SCF densities and
  the water geometries and densities (75 MB at 128 waters). Not committed.
