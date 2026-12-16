# ISDF / THC for long-range (erf) exchange

Moonshot: replace the DF fit of wB97X's long-range exchange (erf(ωr)/r, ω = 0.3,
def2-SVP) with interpolative separable density fitting on a small set of points r_k:
`φ_μ(r)φ_ν(r) ≈ Σ_k φ_μ(r_k)φ_ν(r_k) ζ_k(r)`, so that
`K = Φ [V ∘ (Φᵀ D Φ)] Φᵀ`. That needs no 3- or 4-index tensor per iteration. The hope was
that the smooth erf kernel would need only a few points per atom.

**Verdict: refuted.** The point count is not set by ω. It is set by the bandwidth
of the raw AO products, which the kernel never smooths. About 1 µEh needs ≥160 points
per atom (5–10× the jkfit aux count), and the error per atom gets worse from C4
to C10. At that size the per-iteration K is about 10× cheaper than exact. But the error
is still ~100× that of the trimmed DF, and getting V requires the 3-index fit
we wanted to avoid.

## Method (`isdf.py`)

- **Candidate points.** For each atom: log-spaced radii (0.03–9 bohr), Fibonacci
  spheres with 14/26/50 points (more with `--nang`), randomly rotated, Voronoi-pruned.
  That gives 450–1900 candidates per atom.
- **Fit.** With ζ free functions, the least-squares ζ does not depend on the metric. ISDF
  is then the pair-space projection `P (μν|λσ) P` with `P = X G⁺ Xᵀ`,
  `G = XᵀX = (ΦᵀΦ)∘(ΦᵀΦ)`. So `V = G⁺ H G⁺` with `H = Wᵀ W`,
  `W_P,k = Σ_μν B_P,μν φ_μ(r_k) φ_ν(r_k)`. B is ferric's erf-fitted jkfit tensor
  (`df_mo(..., operator="erf")`, 5e-4 µEh from exact). Every error below is ISDF against DF
  with the same B, so only the interpolation is measured. It is a best-case V.
- **Selection.**
  - `erf` greedy: add the candidate whose orthogonalized pair vector captures
    the most of B (`‖B x'‖²/‖x'‖²`). It is erf-aware and needs W for all candidates.
  - `l2w`: the standard ISDF choice, pivoted Cholesky of the quadrature-weighted G.
- **Energy.** `E_LR = −¼ tr(D K)` at a converged wB97X density (C4 and C20 from
  pao_df's cache; C10 computed here into `.cache/`).

## Results

Errors are ISDF − DF(jkfit). "ppa" is points per atom; C4 has 14 atoms and C10 has 32.
Fits use G⁺ with rcond 1e-12 unless marked QR.

| system | selection | candidates/atom | ppa | k | dE (µEh) | max abs dK |
|---|---|---|---|---|---|---|
| C4 | erf greedy | 450 | 20 / 40 / 60 | 280 / 560 / 840 | 27438 / 1369 / −90 | 2.4e-2 / 2.0e-3 / 5.6e-4 |
| C4 | erf greedy | 450 | 80 / 120 / 160 | 1120 / 1680 / 2240 | −87 / −69 / −40 | 3.1e-4 / 6.8e-5 / 4.5e-5 |
| C4 | erf greedy | 670 | 80 / 100 / 130 | | −101 / −49 / +5.6 | 1.8e-4 / 1.0e-4 / 5.1e-5 |
| C4 | erf greedy | 670 | 160 / 200 | 2240 / 2800 | +1.25 / +1.39 | 3.4e-5 / 3.0e-5 |
| C4 | erf greedy | 1900 | 60 / 100 / 160 | | −133 / +6.9 / −0.27 | 6.4e-4 / 5.4e-5 / 2.3e-5 |
| C4 | erf greedy, **QR fit** | 670 | 80 / 120 / 160 | | +30.8 / −0.46 / −1.27 | 1.8e-4 / 2.6e-5 / **4.3e-6** |
| C4 | l2w (standard) | 670 | 40 / 80 / 120 / 160 | | 48508 / −1502 / −70 / −10.4 | 2.6e-2 / 6.9e-4 / 7.1e-5 / 2.9e-5 |
| C10 | l2w (standard) | 650 | 40 / 80 / 120 / 160 | 1280 … 5120 | 131577 / −2667 / −106 / −66 | 3.0e-2 / 8.6e-4 / 1.1e-4 / 3.4e-5 |

For comparison, trimmed DF (trim≤1, from lr_grid) gives 0.17–0.26 µEh and 2–3e-7, and the
full jkfit gives 5e-4 µEh.

**Is the core to blame? No** (`hybrid.py`, C4, erf greedy, 40 ppa). Pairs that
contain a "tight" AO were kept exact, and only the remaining pairs were interpolated:

| tight AOs kept exact | dE at 20 / 30 / 40 ppa (µEh) |
|---|---|
| none | 2893 / −4883 / −1515 |
| 4 (C 1s, max exp > 100) | 2982 / −2730 / −504 |
| 26 (every AO with exp > 5) | −2148 / −2673 / −411 |

The interpolated block is then 80 diffuse AOs (exponents ≤ 0.8), and it still needs far
more than 40 ppa. The difficulty is generic. A rank-1 point product φ(r_k)φ(r_k)ᵀ must
reproduce `⟨μ|v_P|ν⟩` for every smooth erf potential v_P. That is a quadrature over the
AO products, whose bandwidth (exponents up to ~1.6 for d·d) is much larger than ω's.

**Occupied-pair ISDF** (`occ.py`, energy only, C4). It reaches 0.76 µEh at 140 points, but
there are only 153 occupied pairs, so this is no compression.

**Conditioning** (`cond.py`). cond(G) is about 1e25 at 80–160 ppa. The normal-equation fit
(the usual Hadamard trick) moves dE by tens of µEh as rcond changes. A QR fit on the
explicit nao² × k pair matrix is stable and gets max dK about 8× smaller (4.3e-6), but it
gives up the cheap G.

### Wall time, single thread (all runs on the same loaded 4-core machine)

| | C4 (nao 106) | C10 (nao 250) | C20 (nao 490) |
|---|---|---|---|
| exact erf `link_k` (CSB, 1e-11) | 0.73 s | 8.1 s | 34.8 s |
| exact erf `jk` | 0.77 s | 9.0 s | 45.3 s |
| ferric `df_jk` jkfit: build + k | 0.5 + 0.1 s (numpy K) | 7.2 + 2.1 s (numpy K) | 36.2 + 22.8 s (spilled at 2 GB) |
| ISDF K per iteration, 80 ppa | 0.014 s | 0.19 s | 0.85 s |
| ISDF K per iteration, 160 ppa | 0.07 s | 0.69 s | 3.16 s (V = 0.79 GB) |
| ISDF setup at 160 ppa: W for selected pts + V | 2.3 s | 34.6 + 24.6 s | not run (est. > 3 min) |
| ISDF selection, 160 ppa | 36 s (erf) | 195 s (l2w) | not run |

At C20 the ISDF K timings use random Φ and V of the right shape, so they measure cost only.
Peak RSS was 0.4–0.9 GB at C4 and 2.34 GB at C10 (B plus the Cholesky factor of 21k
candidates). C20 accuracy was not run: the full B is 4.3 GB.

## Verdict: refuted (for point-based THC of AO pairs)

- **Points per atom.** 1 µEh needs about 160 ppa at C4 even with the best selection
  and a QR fit. 0.1 µEh was never reached (best was −0.27 µEh at 160 ppa with 1900
  candidates/atom). From C4 to C10 at 160 ppa, max dK stays flat (3e-5) but dE grows from
  −10 to −66 µEh, so the energy error is not flat per atom.
- **Cost.** The per-iteration K really is cheap: about 3 s at C20 and 160 ppa, against
  35 s for LinK and 23 s for DF. But the accuracy is about 100× worse than trimmed DF.
  Getting V needs `Σ B_P,μν φ_μ φ_ν` (3-index) or a Poisson solve per ζ_k (lr_grid's cost
  problem), and the selection and the eigensolve add minutes. So the whole pipeline is not
  cheaper than DF for an SCF that rebuilds V at each geometry.
- **Strongest caveat.** V was taken from the jkfit DF tensor (a best case). A real
  V would add its own error.

## Next experiment

Points are the wrong interpolation vectors. Two directions remain:
1. **Least-squares THC with optimized vectors** a_k (not φ(r_k)), fitted by ALS to B in
   the erf metric. This tests whether rank-1 factors can be compressed at all below ~100 per atom.
2. **Keep the smoothing identity and drop separability.** Fit the β-smoothed pairs with a
   few diffuse Gaussians per atom (the lr_grid suggestion). Here that is a smaller DF basis,
   not THC.

## Missing ferric features

- A DFT/COSX grid exporter (points and weights). Candidates here are home-made.
- 3-index erf integrals contracted with point products, `Σ_μν (P|erf|μν) φ_μ(r_k) φ_ν(r_k)`
  (or `df_mo` returning only the diagonal p = q). Without one, W needs the full B
  (naux·nao², 4.3 GB at C20).
- A erf-kernel Poisson solve for functions given on atomic grids (V from ζ without DF).

## Not tested

C20 accuracy (B is too large), SCF with ISDF K, k-means point selection, an energy-weighted
selection, interpolation of β-smoothed products (that is not separable), and LS-THC.

## Files

- `isdf.py`: candidates, W, the two selections, V, K, and the density cache.
- `run.py`: ppa vs error.
- `hybrid.py`: tight AOs kept exact.
- `occ.py`: the occupied-pair probe.
- `cond.py`: the normal-equation vs QR fit.
- `time_c20.py`: timings.
- `*.log`: the runs behind the tables.
- `env.sh`: thread and path settings.
