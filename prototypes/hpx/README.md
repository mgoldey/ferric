# HPX: plane-wave Gram factorization of LR (erf) exchange, plus t-quadrature stage 0

This prototype tests idea #1 of `prototypes/BRAINSTORM_sideways.md` and stage 0 of idea #2.
The open problem it targets is LR exchange whose cost does not depend on the 3D domain size.
`lr_local_k` failed in water because the M_i reach is 12–17 bohr.

## Verdict

**HPX is killed.** Two of its three kill criteria fire, and the third does not protect it
beyond 32 waters.

| kill criterion (brainstorm #1) | fired? | measured |
|---|---|---|
| per-water error not flat within 2× from 8 to 32 waters at fixed (cell, k_max) | **yes** | P=40, k_max 2.5: 0.0023 → 0.0058 → 0.0106 µEh/water (4.6×). P=33: 0.126 → 0.186 → 0.248 (1.97×, just inside). Alkanes are flat: 0.89 / 1.05 / 0.95 µEh/CH2 at P=33. |
| 0.1 µEh/water needs l > 14 or N_k > 3000 | **yes** | Below 0.1 µEh/water at 32 waters takes P = 40 (exact radius ≈ l = 17.5 in the window's terms) and **8440 complex k-points** (16 879 real Gram factors) at k_max 2.5. W8 alone needs about 5000. |
| projected sparse compiled cost at 32 waters > 3× exact erf LinK | **borderline at 32 waters, yes in bulk** | Brainstorm's formula: 0.5× LinK. Explicit flops at t_m = 1e-5: 1.3× (K) / 0.85× (W = K C) at the dense-GEMM rate, and 3.6× / 2.4× at 10 GFLOP/s. But Y_k's domain is 76% of the W32 cluster. The bulk extrapolation is 5–15× LinK. |

**Why it fails.** The brainstorm's two hopes did not hold.

- **The window cannot be both positive and sharp.** The C∞ plateau window with τ = 2–3 bohr
  has a Fourier transform with −2 to −4% lobes, from k ≈ 0.36 onward. It also has a slowly
  decaying tail. So its k-sum does not even converge: it misses by 0.05–1.3 Eh at k_max = 3.
  A kernel that is PSD and equals erf(ωr)/r inside l needs a taper on the ω scale, about
  sqrt(ln 1/ε)/ω ≈ 8–10 bohr. That roughly doubles the cell and multiplies N_k by 3–4.
  The windowless spherical rule is not cheaper.
- **Y_k = M_k C has the same reach as ⟨μ|φ_i⟩.** HPX replaces the per-LMO fit by about 10⁴
  k-points, each needing a Σ_i |M_i|² Gram product over the same 12–17 bohr domain that
  killed `lr_local_k`. At t_m = 1e-5 (needed: 1e-4 already costs −2.7 µEh), |M_i| is 581 of
  768 AOs at 32 waters.

**What holds.**

- The factorization is correct: M_0 = S to 5e-15, and the sum converges to exact erf K
  (W32: +0.0075 µEh at P = 48, k_max 3).
- It is PSD with the sag kernel.
- It is exactly size consistent and translation invariant, to 2e-8 µEh (rounding).
- In 1D the error per CH2 is flat.

**Idea #2 stage 0 passes.** Gauss–Legendre in t over erf(ωr)/r = (2/√π)∫₀^ω e^{−t²r²}dt is
not the bottleneck:

| M | C8 | W8 |
|---|---|---|
| 6 | +0.029 µEh | +0.006 µEh |
| 7 | 3e-5 µEh | −1.5e-4 µEh |
| 8 and up | at the 5e-5 µEh noise floor | at the 5e-5 µEh noise floor |

The domain number that #2 stage 1 would be killed on is already in hand, though:
- n_dom = |M_i| at t_m 1e-5 is 581 AOs at W32 (the brainstorm assumed 100–250);
- `lr_local_k` measured it growing 44 → 74 atoms (+69%) from 16 to 32 waters (real density),
  against #2's 15% limit.

**Next step: stop the k- and t-quadrature Gram routes.**
1. Run #3 stage 0, the pair statistics.
   - `results_sparse.jsonl` already gives its W32 numbers: 80 partners per LMO at a per-pair
     energy cut of 1e-10 Eh, dropping −0.19 µEh in total, and 107 partners at 1e-11,
     dropping −0.015 µEh.
   - Run it on W64 to decide #3.
2. If #3 dies too, the remaining fit-free LR K route in 3D is exact erf LinK itself.

## Method

All energies are at fixed RHF/def2-SVP densities: LR exchange is
E_K = −¼ Σ D_μν D_λσ (μλ|erf_ω|νσ), with ω = 0.3.

Every density is a real RHF/def2-SVP density. None is projected:
- C8: `lr_local_k`;
- C20: `lr_family`;
- W16 and W32: `lr_local_k`'s nested water clusters;
- C32 and W8: computed here by `systems.py`, with the same recipe.

The exact reference is `AoIntegrals.jk(D, "erf", 0.3, thresh=1e-13)`. LinK is timed as
`link_k(D, "erf", 0.3, 1e-11, screening="csb")` on 2 threads. The two agree to 1e-9 Eh.

With D = C′C′ᵀ (any factor; LMOs only for the sparse projection) and Z_k = C′ᵀ M_k C′:

    E = −¼ ∫ A(s) v(s) d³s,  A(s) = ∫|γ(r, r+s)|² dr        (exchange-hole autocorrelation)
      = −1/(4P³) Σ_G mult·ṽ_P(G)·‖Z_G‖²     lattice, kernel periodized on a cube of side P
      = −1/(4(2π)³) Σ w ‖Z_k‖²             windowless: Gauss–Hermite in k × Lebedev

**Plane-wave matrices (`pw.py`).** Each AO is written as a combination of unnormalized
primitive Cartesian Gaussians.
- The shell transform is fitted against `eval_ao_on_points` (residual 1.4e-14), so ferric's
  ordering, normalization and pure-d convention come from ferric itself.
- ⟨g|e^{−ik·r}|g′⟩ factorizes per direction. Completing the square moves the product centre
  to P′ = P − ik/2p, and Obara–Saika moments are taken about P′.
- On a lattice the three 1D factors take only 2n_max + 1 values each, so they are tabulated
  once.

The measured checks:

| check | result |
|---|---|
| M_0 = S | 5.3e-15 |
| M_k of a translated molecule = e^{−ik·t} M_k | 8e-11 (xyz rounding) |
| ‖Z_0‖² = 4 n_occ | exact |
| per-k cost, W32 | 55 ms (n_q = 1248 primitives, dense GEMM) |

**Kernels (`kernel.py`).**
- `window`: W(r)·erf(ωr)/r. W is 1 for r < l, with a C∞ taper f(t)/(f(t)+f(1−t)) over τ,
  and the cell is P = 2(l + τ).
- `sag`: the Spencer–Alavi truncated Coulomb (1/r for r < R) convolved with the normalized
  Gaussian (exponent ω²) that turns 1/r into erf(ωr)/r.
  - Its transform is ṽ = 4π(1 − cos kR)/k² · e^{−k²/4ω²}, which is ≥ 0 by construction.
  - It satisfies v_sag ≤ erf(ωr)/r pointwise.
  - Its relative error at R − r = 4, 6, 8, 10 and 12 bohr is −4.5e-2, −5.5e-3, −3.4e-4,
    −1.1e-5 and −1.8e-7. That is the taper the ω scale forces.
- `sphere`: no window at all.
  - Radial: the positive half of a 2·n_rad-point Gauss–Hermite rule in k/2ω, since the 1/k²
    cancels the Jacobian.
  - Angular: Lebedev of degree ⌈2k·s_max⌉, halved by inversion symmetry.

## Step 1: kernel positivity (`results_kernel.jsonl`)

For the window kernel, min over k of the transform divided by its max. The target was ≥ −1e-14.

| l \ τ | 2.0 | 2.5 | 3.0 |
|---|---|---|---|
| 8 | −0.039 (first < 0 at k = 0.57) | −0.037 | −0.035 |
| 10 | −0.031 | −0.029 | −0.028 |
| 12 | −0.024 | −0.023 | −0.022 |
| 14 | −0.020 (k = 0.37) | −0.019 | −0.018 |

**The window fails, by 12 orders of magnitude.** Integrating by parts, the boundary term
−erf(ωl)·Ŵ′(k)/k² beats e^{−k²/4ω²} once k ≳ 1/l.

The negativity is not cosmetic. Its high-k tail, which comes from the taper rather than the
Gaussian, makes the lattice sum diverge from the exact energy. With P = 2(l + 2.5):

| system | P (l) | k_max 2.0 | k_max 3.0 |
|---|---|---|---|
| W8 | 21 (8) | −0.38 Eh | +0.20 Eh |
| W8 | 33 (14) | −0.34 Eh | +0.17 Eh |
| W32 | 33 (14) | −1.35 Eh | +0.69 Eh |
| C32 | 40 (17.5) | −0.16 Eh | −0.17 Eh |

Up to 12 248 of the G-vectors carry negative weights. The full set is in
`results_hpx.jsonl`, kernel=window.

**The sag kernel's** min/max is 1e-27 to 5e-28: zeros at cos kR = 1, and no negative values.

**Neither of the brainstorm's two variants helps.**
- A sharp PSD window is impossible at ω = 0.3. Positivity needs v_W − erf/r to have a
  transform bounded by e^{−k²/4ω²}/k², so it must be smooth on the 1/ω ≈ 3.3 bohr scale.
- The windowless spherical rule gives no saving (step 3).

## Step 3: error per unit against exact erf K (sag kernel, R = P/2; `results_hpx.jsonl`)

N_k counts half-space complex k-points. Each one is a distinct M_k; the number of real Gram
factors is 2N_k − 1. Errors are µEh per water, or per CH2 for the alkanes.

| P | k_max | N_k | W8 | W16 | W32 | C8 | C20 | C32 |
|---|---|---|---|---|---|---|---|---|
| 33 | 2.0 | 2473 | +2.23 | +2.29 | +2.36 | +2.25 | +2.40 | +2.31 |
| 33 | 2.5 | 4730 | +0.126 | +0.186 | **+0.248** | +0.887 | +1.045 | +0.950 |
| 33 | 3.0 | 8188 | +0.123 | +0.184 | +0.246 | +0.885 | +1.044 | +0.948 |
| 40 | 2.0 | 4355 | +2.25 | +2.25 | +2.25 | +1.48 | +1.49 | +1.48 |
| 40 | 2.5 | 8440 | +0.0023 | +0.0058 | **+0.0106** | +0.0325 | +0.0472 | +0.0382 |
| 40 | 3.0 | 14520 | +0.0013 | +0.0047 | +0.0096 | +0.0318 | +0.0466 | +0.0375 |
| 48 | 2.5 | 14520 | +0.0024 | +0.0024 | +0.0026 | +0.0031 | – | – |
| 48 | 3.0 | 25271 | +0.0000 | +0.0001 | +0.0002 | +0.0015 | – | – |

- **k_max.** 2.0 leaves +1.5 to +2.4 µEh per unit: the Gaussian tail e^{−k²/4ω²}. 2.5 leaves
  about 0.002 µEh per unit, and 3.0 is converged. Neither depends on size.
- **Cell P.** The P error per unit grows with cluster size in water, as A(s) fills in at
  s ≈ 8–14 bohr. W32 is still mostly surface, and A's range is not saturated. In the 1D
  chains it is flat. R = P/2 ± 2 trades the positive taper error against the negative
  image error; per-R rows are in the jsonl.
- **W32 total.** At P = 48 and k_max 3 it is +0.0075 µEh: the exact operator is recovered.
- **0.1 µEh/water.** Needs P ≈ 35–40 and k_max 2.5, so N_k ≈ 5500–8440.

**Windowless spherical rule (W8 only, `sph_*`).** Error in µEh/water against the number of
k-points:

| n_rad, s_max | N_k | µEh/water |
|---|---|---|
| 12, 7.5 | 1789 | −1.52 |
| 16, 7.5 | 2506 | −0.77 |
| 24, 7.5 | 3422 | −0.12 |
| 32, 7.5 | 4139 | −0.16 |
| 40, 7.5 | 4291 | −0.085 |
| 32, 10 | 7049 | −0.072 |
| 24, 5 | 1588 | −14.3 (angular under-resolution) |

It converges slowly and not monotonically. It is no better than the lattice: P = 33 gives
+0.126 at 4730, and P = 40 gives +0.0023 at 8440. Both rules approach the Nyquist count
vol(k-ball) × vol(A support)/(2π)³, and A's support is 15–20 bohr in water.

## Step 4: size consistency and translation (`additivity.py`, `results_consistency.jsonl`)

Setup: W8 on the sag kernel, P = 33, k_max 2.5.

| test | result |
|---|---|
| E(W8 + W8 at 50 bohr, generic direction) − 2E(W8) | **+1.8e-8 µEh** (exact jk: +7e-9 µEh) |
| E(W8 moved by a non-lattice (3.217, −1.734, 2.911) Å) − E(W8) | **−1.4e-8 µEh** |

Both are rounding on a −12.7 Eh sum. They hold by construction, for any k set: Z_AB is
block-diagonal, and ‖Z‖² is invariant under the phase e^{−ik·t}.

## Step 5: sparsity and projected cost at 32 waters (`sparse.py`, `results_sparse.jsonl`)

Inputs: Boys LMOs (converged, 0.9 s). M_i is the set of atoms with max_{μ∈A} |(SC)_μi| ≥ t_m,
which is `lr_local_k`'s definition. Y_k[:, i] is truncated to M_i on the P = 33,
k_max 2.5 set.

| t_m | mean / max \|M_i\| (AOs of 768) | ΔE from truncating Y (µEh, whole cluster) |
|---|---|---|
| 1e-4 | 332 / 625 | −2.74 |
| 1e-5 | **581** / 768 | −0.048 |
| 1e-6 | 725 / 768 | −0.0008 |

- **nnz(M_k)** at |M| ≥ 1e-10 is 1.7–2.0e5 of 5.9e5. It is flat in k, because the tight
  pairs' e^{−k²/4p} barely decays by k = 2.5.
- **LMO pairs (ij)** kept, judged by their energy Σ_k w|Z_ij|²:
  - cut 1e-9: 55 partners per LMO, −1.68 µEh dropped;
  - cut 1e-10: 80 partners, −0.19 µEh dropped;
  - cut 1e-11: 107 partners, −0.015 µEh dropped.

**Projected cost per complex k.**
- Two of the terms scale as 4·Σ_i|M_i|²: forming Y over M_i, and the Re(ỸỸᴴ) accumulation
  that builds K.
- 50·nnz(M_k) for evaluating M_k.
- The W = K C route that ACE needs replaces the accumulation by 8·Σ_i |M_i|·partners_i.

The table scales these to N_k = 8440, the set that meets 0.1 µEh/water at 32 waters. LinK
(erf, CSB 1e-11, 2 threads) takes **109 s** at 32 waters.

| t_m = 1e-5, N_k = 8440 | GFLOP | at 28 GFLOP/s (measured dense GEMM, 2 threads) | at 10 GFLOP/s (sparse) |
|---|---|---|---|
| K route | 3984 | 142 s = **1.3× LinK** | 398 s = **3.6×** |
| W = K C route | 2582 | 92 s = 0.85× | 258 s = 2.4× |
| brainstorm formula Σ_k[50·nnz + Σ_i\|M_i\|²] | 569 | – | 57 s = 0.52× |

At 32 waters the criterion fires or not depending on the flop rate assumed. It also measures
nothing sparse: the domains already cover 76% of the cluster.

**Bulk extrapolation.**
- `lr_local_k` estimated |M_i| ≈ 300 atoms (≈ 2400 AOs) for the real density in bulk.
- Y and K then cost about 2e12 flops per water at N_k = 8440: about 70 s per water at
  28 GFLOP/s, or 200 s at 10 GFLOP/s.
- Exact erf LinK is about 26 s per water on one thread at 128 waters (`lr_local_k`), so
  about 13 s on 2 threads, and still rising.
- So HPX is **about 5–15× slower than LinK in bulk**.
- The fixed cost is the same 12–17 bohr domain, now multiplied by about 10⁴ k-points instead
  of a |D_i|³ fit.

## Idea #2 stage 0: t-quadrature alone (`tquad.py`, `results_tquad.jsonl`)

ferric has no Gaussian-kernel ERIs: `jk` takes coulomb, erf and erfc only. So the
derivative identity d/dω[erf(ωr)/r] = (2/√π)e^{−ω²r²} gives E_M = Σ_m w_m E′(t_m) exactly.
- E(t) comes from `jk(erf, t, 1e-13)` at Chebyshev–Lobatto points on [0, ω], and is
  differentiated as a Chebyshev series.
- Checks:
  - 20 against 28 points: E′ differs by 1.5e-9 Eh, which sets the noise floor of about
    5e-5 µEh.
  - A 5-point finite difference agrees to 3e-9 Eh.
- Analytic, with no grid, so this is the quadrature error alone.

| M (Gauss–Legendre on [0, ω]) | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| C8, µEh | −5.11 | −0.389 | +0.029 | 3e-5 | 5e-5 | noise | noise | noise |
| W8, µEh | −2.52 | −0.019 | +0.006 | −1.5e-4 | −2e-5 | noise | noise | noise |

**Stage 0 passes.** Six nodes give 0.03 µEh and seven are exact at this precision, which is
better than the brainstorm's (ωR)^{2M}/(2M)! estimate. Stage 1, grid and flops, was not run.
Its n_dom criterion looks likely to fire, for the reasons given in the verdict.

## Files

- `systems.py`: geometries and cached densities. Missing ones are computed into `.cache/`;
  C32 RHF took 940 s.
- `pw.py`: plane-wave AO matrices (`PlaneWaveAO`, `iter_lattice`, `zz_lattice`).
- `kernel.py`: window, sag and erf transforms; the lattice and spherical k sets; the
  positivity scan (writes `results_kernel.jsonl`).
- `hpx.py`: the driver.
  - `exact NAME [--link]` writes the reference `.cache/exact_NAME.json`.
  - `lattice NAME P` and `sphere NAME NRAD SMAX` cache ‖Z_k‖².
- `analyze.py`: energies for any kernel from the cache. `analyze.py summary ...` writes
  `results_hpx.jsonl`.
- `additivity.py` (step 4), `sparse.py` (step 5), `tquad.py` (#2 stage 0).
- `queue1.sh` and `queue2.sh`: the exact run order. The logs are `*.log`.

Environment: `env.sh` (2 BLAS/rayon threads). The peak RSS was 1.6 GB, for W32 at P = 48.
The machine was shared at load 4–9, so times are ±30%.
