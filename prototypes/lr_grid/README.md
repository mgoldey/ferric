# Long-range (erf) exchange on a coarse uniform grid

Moonshot: compute wB97X's long-range exchange (erf(ωr)/r, ω = 0.3 bohr⁻¹) on a
coarse real-space grid with FFT Poisson solves instead of a density-fitted
3-index tensor. **Verdict: accurate, but refuted on cost.** The grid reaches
DF-level accuracy at h ≈ 1.0–1.2 bohr. One K build is still about 30× slower
than the trimmed DF K at C20 and 6× slower than the exact erf `jk`.

## Method (`lrgrid.py`)

- **Kernel split.** In k-space the erf kernel factors as
  `4π e^{-k²/4ω²}/k² = [e^{-k²/4β}]² · 4π e^{-k²/4ω_r²}/k²`, with
  `2/β + 1/ω_r² = 1/ω²`. So `(ij|erf_ω|ij) = (ρ̃_ij|erf_{ω_r}|ρ̃_ij)` exactly,
  where ρ̃ is ρ convolved with a normalized Gaussian of exponent β.
- **Analytic smoothing.** A Gaussian product of exponent p, once smoothed, has
  exponent `q = pβ/(p+β) ≤ β`. Every smoothed AO product, core ones included,
  is therefore band-limited. Each one is collocated analytically
  (McMurchie–Davidson; a smoothed Hermite Gaussian is a Hermite Gaussian of
  exponent q), separably per axis, on a local box. The raw product is never
  sampled. AO normalization and spherical order are fitted against
  `ferric.eval_ao_on_points` (residual < 1e-10). Check: the smoothed overlap
  summed on the h = 1.0 grid equals `S` to 2e-11.
- **Choice of β.** β minimizes `β + ω_r²`, the bandwidth of the trapezoid
  integrand: β = 0.307, ω_r = 0.466.
- **Isolated Poisson.** Hockney 2× zero padding with the smooth residual
  kernel erf(ω_r r)/r, sampled in real space. There is no singularity and no
  periodic images.
- **K and E.** `K_μν = 2 Σ_i ⟨ρ̃_μi|V[ρ̃_νi]⟩`, which costs nao·nocc Poisson
  solves. The energy route, `E = -Σ_ij (ρ̃_ij|ρ̃_ij)`, costs nocc²/2 solves.
- **Plain route.** β = ∞ samples raw AO products with the full erf kernel.

The density is a fixed converged wB97X/def2-SVP density (`pao_df/.lr_aux_cache`).
All timings are single-threaded. The exact and DF references were timed in the
same runs.

## Results

`E_K,LR = -1/4 tr(D K_erf(D))`. Errors are against ferric's exact erf `jk`.
"margin" is the vacuum padding in bohr.

| system | method | h (bohr) | grid pts | dE (µEh) | max abs dK | time | peak RSS |
|---|---|---|---|---|---|---|---|
| C4 | exact jk | | | 0 | 0 | 1.0 s | |
| C4 | DF jkfit (480) | | | 0.0002 | 2.1e-10 | 0.6 + 0.1 s | |
| C4 | DF trim≤1 (246) | | | 0.17 | 3.3e-7 | 0.1 + 0.0 s | |
| C4 | plain sampling, β=∞ | 1.0 / 0.7 / 0.5 | 13k–91k | -3e4 / -1e6 / +7e5 | | | |
| C4 | smoothed, margin 12 | 1.5 | 9.6k | -2.95 | 8.1e-6 | 14 s (K) | 0.4 GB |
| C4 | smoothed, margin 12 | 1.2 | 18k | 0.116 | 5.7e-8 | 25 s (K) | 0.9 GB |
| C4 | smoothed, margin 12 | 1.0 | 31k | <1e-4 | 1.1e-11 | 46 s (K) | 1.5 GB |
| C4 | smoothed, margin 8 | 1.0 | 13k | 0.21 | | | |
| C20 | exact jk | | | 0 | 0 | 72 s | |
| C20 | DF jkfit (2256) | | | 0.0012 | 2.5e-10 | 44 + 29 s | 6.5 GB (!) |
| C20 | DF trim≤1 (1158) | | | 0.26 | 2.3e-7 | 15 + 14 s | |
| C20 | smoothed E route, margin 10 | 1.2 | 27k | -0.27 | | 344 s | 0.9 GB own |
| C20 | smoothed K route, margin 10 | 1.2 | 27k | | | ~433 s/K + 17 s colloc | 1.2 GB |

K-route scaling at h = 1.2, margin 10 (`scaling.py`; the cost of one orbital
is measured and multiplied by nocc):

| n | nao | grid | K build | collocation pass | blocks if stored |
|---|---|---|---|---|---|
| C4 | 106 | 12k | 7 s | 1.8 s | 0.35 GB |
| C10 | 250 | 18k | 63 s | 6.7 s | 1.2 GB |
| C20 | 490 | 27k | 433 s | 16.5 s | 2.6 GB |
| C40 | 970 | 45k | 2530 s | 40 s | 5.5 GB |

From C20 to C40 the K build grows about 5.8×, roughly N^2.5. Peak memory at
C40 was 3.55 GB for one orbital's 351 MB R_i plus FFT work arrays.

### Does the Nyquist estimate predict h?

The prediction is that the relative error is about `exp(-π²/(4ω²h²))`. It
predicts 27 / 0.03 / 1e-5 µEh at h = 1.5 / 1.2 / 1.0. The measured values are
2.9 / 0.12 / <1e-4 µEh. So h ≈ 1.2 bohr (k_max = 2.6) is the right scale, and
the estimate is good to within about 10×.

### Locality (`locality.py`, C20, Boys orbitals)

To keep the per-orbital energy error at about 0.01 µEh (τ = 1e-6), 459–490 of
the 490 AOs must be kept, and the box shrinks only 2–3×. Smoothing plus Boys
tails make ρ̃_μi span the whole C20 chain, so locality does not help before
C40.

## Verdict

**Refuted as a replacement for the LR fit.**

- **Accuracy is excellent.** At h = 1.2 bohr the grid matches the trimmed DF:
  0.27 µEh at C20 and 5.7e-8 max dK at C4. At h = 1.0 it matches the full
  jkfit.
- **Analytic smoothing is essential.** Plain sampling of AO products is off
  by 30 mEh to 1 Eh, because the core cusps alias.
- **Cost loses for a structural reason.** The grid is a "fitting basis" of
  N_g points with N_g ≫ naux (27k against 1158 at C20). In addition, every
  (μ, i) pair needs its own padded FFT, and a padded FFT is 8 N_g points.
- **Memory is the only advantage.** Streaming needs O(nao·N_g) per orbital
  batch instead of the O(naux·nao²) tensor, but the compute is about 30× DF.

## Next experiment

The worthwhile part is the kernel identity: smoothing with exponent β plus a
residual erf(ω_r) kernel. Use it to shrink the DF aux basis instead of a grid.
Fit the β-smoothed pair densities, which are band-limited to q ≤ 0.31, with a
handful of diffuse Gaussians per atom (exponent ≤ ~0.3). The LR fit could then
need far fewer functions than trim≤1's 51%.

## Not tested

- SCF with a grid K.
- Martyna–Tuckerman (Hockney was used instead).
- Pipek–Mezey orbitals.
- Any β other than the optimal one.
- C40 accuracy: no density was cached, so C40 has timings only.
- The DF jkfit reference at C20 peaked at 6.5 GB, over the 3 GB budget. It ran
  once.

## Files

- `lrgrid.py`: the method.
- `t_overlap.py`: the collocation check.
- `run_c4.py`: energy and K accuracy with stored blocks.
- `run_big.py`: the C20 energy, streaming.
- `scaling.py`: timing for n = 4–40.
- `locality.py`: the Boys locality probe.
- `c20_h1.2.log`: the C20 run log.
- `env.sh`: the thread and path settings.

---

# Follow-up: a long-range fitting basis built from ω (`lr_basis.py`)

The grid experiment above left one useful result: the kernel identity. It
gives a fitting basis with no hand-picked exponents, and nothing in ferric
has to change.

## Why ω fixes the exponents

ferric fits erf RI-K in the erf metric. The fit is therefore a projection in
the inner product `⟨f|g⟩_erf = ∫ f̂* ĝ 4π e^{-k²/4ω²}/k² dk`.

This inner product is exactly the Coulomb inner product of `g∗f` and `g∗g`,
where `g` is a normalized Gaussian of exponent `b0 = 2ω²` (0.18 for ω = 0.3).
Smoothing maps a Gaussian of exponent `a` to one of exponent
`a' = a·b0/(a+b0) < b0`.

So the fit is a Coulomb fit of smoothed pair densities with smoothed aux
functions, and every object in it has a smoothed exponent in (0, b0). A tight
function of any exponent looks to the fit like a Gaussian of exponent ≈ b0
that carries its multipoles. That is why tight aux functions are redundant
for this fit.

The basis is chosen in the smoothed exponent:

- Smoothed exponents are even-tempered: `a'_k = b0·x0/r^k`.
- Each maps back to a raw exponent: `a_k = b0·x_k/(1−x_k)`.
- One setting for all elements: x0 = 0.9, r = 1.2. The raw exponents are
  1.62, 0.54, 0.30, 0.196, 0.138, so the largest is 2ω²·0.9/0.1 = 18ω² = 1.62.
- Shell counts are triangular, `n_l = k − l` for `l ≤ min(k−1, 3)`:
  - k = 2 for H: s², p¹ (5 functions).
  - k = 4 for Li–Ne: 4s3p2d1f (30 functions).
  - k = 5 from Na on: 5s4p3d2f (46 functions).
- Every shell is one spherical primitive.
- In ferric, the result is passed as `df_k_aux` through
  `BasisSet.from_bse_json` (`lr_basis.omega_basis`).

The settings came from fixed-density scans, kept in `scan2–4.log`:

- **x0.** 0.9 was the best of the tested values: 0.8 and 0.85 were worse in every
  row, and 0.95 was worse on butane and CH3Br.
- **r.** 1.2 was overall the best of the tested values: 1.15 or 1.25 helped
  one molecule and hurt others.
- **Spacing.** It must be dense in x. r = 2 is 10–50× worse at the same size.
- **Row rule.** It came from `per_element.py`. Br and Cl need one more
  function per l than C does; a g shell does not help.

## Results

SCF results are wB97X/def2-SVP with exact SR exchange (LinK+CSB). dE is the
energy change against the full def2-universal-jkfit LR fit. "frac" is the
fraction of the full set's functions. The comparison columns are copied from
`prototypes/pao_df/README.md`.

| molecule | ω recipe dE (µEh) @ frac | cut exp≤1 | CD 1e-6 | CD 1e-7 |
|---|---|---|---|---|
| butane | 0.211 @ 0.35 | 0.17 @ 0.51 | 0.02 @ 0.74 | 0.01 @ 0.77 |
| water | 0.058 @ 0.35 | 0.66 @ 0.45 | 0.18 @ 0.60 | 0.04 @ 0.69 |
| HCl | 0.035 @ 0.35 | 2.12 @ 0.36 | 0.98 @ 0.49 | 0.98 @ 0.49 |
| HF | 0.033 @ 0.37 | 1.10 @ 0.34 | 0.45 @ 0.49 | 0.25 @ 0.60 |
| CH3Br | 0.185 @ 0.23 | 1.60 @ 0.31 | 1.45 @ 0.37 | 0.34 @ 0.42 |
| sulfamethoxazole | 0.091 @ 0.38 | 0.16 @ 0.48 | 0.08 @ 0.57 | 0.03 @ 0.64 |
| C20H42 (fixed D, vs exact erf) | 0.486 @ 0.36 | 0.26 @ 0.51 | | |

Fixed density only, against the full fit (the cut≤1 SCF error is in
parentheses):

| molecule | dE @ frac (cut≤1) |
|---|---|
| CO2 | 0.017 @ 0.39 (0.07) |
| SO2 | 0.030 @ 0.38 (0.38) |
| PH3 | 0.145 @ 0.34 (1.92) |
| SiH4 | 0.225 @ 0.33 (1.15) |
| SiF4 | 0.033 @ 0.38 (0.71) |
| CCl4 | 0.063 @ 0.37 (1.01) |
| CS2 | 0.040 @ 0.37 (0.18) |
| GeH4 | 0.408 @ 0.20 (2.66) |
| HBr | 0.134 @ 0.18 (6.85) |
| Br2 | 0.274 @ 0.17 (5.60) |
| benzene | 0.267 @ 0.38 (0.05) |
| NH3 | 0.134 @ 0.34 (0.79) |
| H2S | 0.083 @ 0.34 (1.31) |

The SCF dE equals the fixed-density dE to the third decimal on all five small
molecules. The fit is variational, so the error is second order.

At C20 the recipe has 810 functions and its DF tensor is 0.78 GB packed. The
full jkfit has 2256 functions, and its DF object peaked at 6.5 GB.

## Verdict

**Promising: it meets the bar on every system tested.** The worst case is
0.49 µEh (C20), at 17–39% of the functions. Every exponent follows from ω,
and the shell counts follow from the element's row.

Against the exponent ≤ 1 cut:

- The recipe is smaller on 17 of 20 molecules. It is about 1.1× larger on
  HF and SiF4, where the cut keeps few F functions, and the same size on
  CCl4. It is more accurate on 17 of 20.
- Heavy atoms improve 10–50×: HBr goes from 6.85 to 0.13 µEh.
- Butane, benzene and C20 are the exceptions. The cut's 0.05–0.26 µEh beats the
  recipe's 0.21–0.49, but the cut needs about 1.4× more functions to get there.

Against the per-element CD at 1e-7, the recipe needs about half the functions
and stays inside the 1 µEh bar.

## Caveats and what was not tested

- **Error grows with size.** Butane is 0.21 µEh, C20 is 0.49 µEh, and C40
  was not run. If it keeps growing sub-linearly, C40 lands near 1 µEh.
  Making row 2 one d richer (4s3p3d1f) cut butane's error 3× (0.068 µEh at
  40%) and is the obvious knob.
- **One functional and one basis.** Only def2-SVP and ω = 0.3 were tested.
  That the same x0 and r carry over to other ω (the exponents scale with ω²)
  or to TZ/augmented AO bases is a prediction, not a measurement. Diffuse AO
  bases may need a smaller x at the bottom of the range.
- **Rows 4–5.** The row rule was set from Cl and Br. Ge is the only row-4
  atom tested; there are no row-5 tests and no ECP elements.
- **Timings were not measured.** The C20 DF build spilled to disk under the
  1.5 GB budget, so no speed claims are made.
- **No gradients.**

Files:

- `lr_basis.py`: the recipe and the scan driver.
- `recipe_test.py`: fixed-density or SCF tests.
- `recipe_c20.py`: the C20 test.
- `per_element.py`: the per-element attribution scan.
- `summarize.py`: tabulates the scan logs.
- Logs: `scan2.log`, `scan3.log`, `scan4.log`, `recipe_scf.log`,
  `recipe_c20.log`.
