# Linear-cost local fit of long-range exchange (ω basis)

## Verdict

**It works, and the cost is linear in practice.**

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
   not predict 3D.

## Files

- **Scripts:**
  - `local_k.py`: the method and its driver.
  - `timing.sh`: the final timing pass.
  - `summarize.py`: produces `summary.txt`.
  - `projected_density.py`: the C40/C64 timing densities.
  - `env.sh`: the environment settings. It needs a wheel of branch
    `feat/python-eri3-block`, which adds `AoIntegrals.eri3_block`.
- **Outputs:** `time_C{8,12,20,40}.{log,json}`,
  `time_proj_C{40,64}.{log,json}`, `check_C4.log`, `check_C20.log`.
- **`.cache/`:** the C8, C12 and C40 RHF densities, converged with
  `../pao_df/dump_density.py`, and the projected densities. Not committed.
