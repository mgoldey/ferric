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
