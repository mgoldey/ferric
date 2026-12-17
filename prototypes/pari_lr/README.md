# Pair-atomic RI (PARI) for long-range exchange, ω basis, erf metric

## Verdict

**Accuracy: works, with one change to the hypothesis. Scaling: refuted.
PARI does not change the cost structure of the AO-direct LR K build.**

- **Pure PARI with the ω basis fails.** At C8 and C16 it is off by
  1.9–2.0 µEh per heavy atom (robust form), and its robust K goes
  indefinite. That matches `lr_local_fit`.
- **The failure is not "short-range parts".** It is the thin hydrogen
  set. The ω basis gives H only s²p¹. H–H products have about 10× the
  relative erf-metric residual of C–C products, and C–H products about
  3× (see the residual table below).
- **One more shell per l fixes it.** With k → k+1 on every element
  ("ω+1": H 3s2p1d, C 5s4p3d2f), pure pair-only PARI is within
  **≤ 0.075 µEh per heavy atom** on every molecule tested (robust form).
  That includes HBr and CH3Br. It is extensive: C8 0.042, C16 0.047,
  C32 0.054 µEh/heavy. −K stays negative semidefinite, the fit uses
  47–66 aux functions per pair, and the per-pair fit is a two-atom
  problem.
- **The base ω basis plus neighbours also passes.** Neighbours within
  r_c = 3–4 bohr give ≤ 0.18 µEh/heavy, at about 100–150 aux functions
  per pair.
- **The cost does not improve.** The build is a contraction over D, and
  its range is set by the AO density, not by the fit domain. In
  def2-SVP, |D_BE| is still about 1e-2 at 14 bohr and about 1e-3 at
  20 bohr. The build flop count tracks exact LinK's quartet count:
  about 1050–1270 flops per LinK shell quartet at every size, with the
  same exponent (N^2.0 → 1.5 → 1.2 from C16 to C96, against LinK's
  2.1 → 1.7 → 1.3). The best a compiled version could give is a
  constant factor of about 3×, which is an estimate and was not
  measured. Even that needs a direct variant, because the stored
  intermediate is 23 GB at C96.

## Method

The test conditions:

- wB97X LR part (erf, ω = 0.3), def2-SVP, closed shell.
- E_LR = −¼ tr(D K).
- Errors are against ferric's exact erf K: `jk` for the dense tests,
  `link_k(..., screening="csb")` for the sparse ones. They are never
  measured against a global fit.

The fit of an AO product (μ on A, λ on B):

    c^{μλ} = V_dd⁻¹ (d|μλ)    erf metric, d = dom(A,B)

The fit domains:

- `pari`: aux on {A, B}.
- `pari_rc`: aux on the atoms within r_c of A or B.
- `global`: every aux function, equal to `df_jk`.

There are two forms of the fitted K:

- **Plain:** K_μν = Σ D_λσ c^{μλ}ᵀ V c^{νσ}.
- **Robust (Dunlap):** (μλ|νσ) ≈ (μλ̃|νσ) + (μλ|νσ̃) − (μλ̃|νσ̃).
  With r the erf-metric residual, this gives:
  - **K_rob = K_exact − Δ,** where Δ_μν = Σ D_λσ (r_μλ|r_νσ).
  - **dE_rob = Σ_ij ‖r_ij‖² ≥ 0,** with i, j Boys LMOs and
    D = 2LLᵀ. The error is exactly second order and never negative.

**Error estimate.** The per-pair residual is

    ‖r_μλ‖² = (μλ|μλ) − (d|μλ)ᵀ V_dd⁻¹ (d|μλ)

The diagonal (μλ|μλ)_erf comes from a two-atom sub-molecule. Together
with the LMOs this gives a rigorous bound:

    dE_rob ≤ Σ_ij (|L_i|ᵀ R |L_j|)²,   R_μλ = ‖r_μλ‖

Basis variants (`pari_acc.py --extra k [--extra-h kH]`):

- **ω:** `lr_basis.omega_basis` as is: H s²p¹, C/N/O 4s3p2d1f, row 3+
  5s4p3d2f.
- **ω+1:** every element gets k → k+1, with the same x0 = 0.9 and
  r = 1.2, so the extra shells are more diffuse.

Densities:

- Accuracy runs use a converged wB97X/def2-SVP density (exact SR, jkfit
  LR), with Boys LMOs for the bound.
- Scaling runs use a timing density: STO-3G RHF projected into def2-SVP
  (`lr_local_k`'s recipe).

## Accuracy at fixed density (`pari_acc.py`, `acc*.log`, `acc.jsonl`)

Each cell gives:

- the robust dE in µEh, with dE per heavy atom in parentheses;
- the plain dE;
- the mean number of aux functions per pair, after the @.

### ω basis

| molecule | heavy | naux | global | pari | pari r3 | pari r4 | pari r5 | pari min eig(K,S) |
|---|---|---|---|---|---|---|---|---|
| water | 1 | 40 | 0.058 (0.058) / 0.06 @40 | 0.151 (0.151) / 7.79 @20 | 0.058 / 0.06 @40 | = r3 | = r3 | 9.8e-05 |
| HCl | 1 | 51 | 0.035 / 0.04 @51 | 0.058 (0.058) / 10.1 @34 | = global | = global | = global | 1.9e-04 |
| HBr | 1 | 51 | 0.134 / 0.13 @51 | 0.186 (0.186) / 13.4 @34 | = global | = global | = global | 3.3e-04 |
| CH3Br | 2 | 91 | 0.186 (0.093) / 0.19 | 1.003 (0.501) / 21.7 @30 | 0.352 (0.176) / 2.60 @52 | 0.201 (0.101) / −0.18 @72 | 0.186 (0.093) @91 | 7.0e-05 |
| water hexamer | 6 | 240 | 0.150 (0.025) / 0.15 | 1.919 (0.320) / 156 @25 | 0.414 (0.069) / 12.1 @72 | 0.401 (0.067) / 8.0 @72 | 0.306 (0.051) / 0.30 @92 | 7.4e-05 |
| C8H18 | 8 | 330 | 0.261 (0.033) / 0.26 | **15.4 (1.93)** / 277 @24 | 1.275 (0.159) / −0.09 @95 | 1.172 (0.146) / −0.62 @103 | 0.405 (0.051) / 0.30 @197 | **−4.9e-04** |
| C16H34 | 16 | 650 | 0.410 (0.026) / 0.41 | **32.6 (2.04)** / 589 @25 | 2.452 (0.153) / −0.42 @102 | 2.245 (0.140) / −1.17 @109 | 0.684 (0.043) / 0.57 @229 | **−9.5e-04** |
| sulfamethoxazole | 17 | 581 | 0.092 (0.005) / 0.09 | 5.96 (0.350) / 139 @40 | 0.756 (0.044) / 3.22 @129 | 0.624 (0.037) / 2.69 @147 | 0.260 (0.015) / 0.69 @261 | **−1.3e-03** |

The exact K's smallest eigenvalue (K c = λ S c) is 8–9e-5 in the
alkanes. A negative minimum eigenvalue means −K is not negative
semidefinite.

### ω+1 basis (one more shell per l everywhere; naux 1.6–1.9× the ω basis)

| molecule | heavy | naux | global | **pari** | pari r3 | pari r4 | pari min eig(K,S) |
|---|---|---|---|---|---|---|---|
| water | 1 | 74 | 0.003 / 0.00 | **0.004 (0.004)** / 0.01 @37 | = global | = global | 1.1e-04 |
| HCl | 1 | 76 | 0.003 / 0.00 | **0.003 (0.003)** / 0.02 @51 | = global | = global | 2.0e-04 |
| HBr | 1 | 76 | 0.042 / 0.04 | **0.075 (0.075)** / 0.16 @51 | = global | = global | 3.4e-04 |
| CH3Br | 2 | 150 | 0.018 / 0.02 | **0.123 (0.061)** / 0.95 @50 | 0.085 (0.042) @89 | 0.037 (0.018) @122 | 1.2e-04 |
| water hexamer | 6 | 444 | 0.005 / 0.01 | **0.051 (0.008)** / 1.88 @47 | 0.016 (0.003) @132 | 0.016 (0.003) @135 | 1.0e-04 |
| C8H18 | 8 | 620 | 0.001 / 0.00 | **0.337 (0.042)** / 6.45 @46 | 0.021 (0.003) @162 | 0.017 (0.002) @185 | 8.5e-05 |
| C16H34 | 16 | 1212 | 0.002 / 0.00 | **0.755 (0.047)** / 13.6 @47 | 0.043 (0.003) @173 | 0.034 (0.002) @193 | 8.4e-05 |
| sulfamethoxazole | 17 | 952 | 0.001 / 0.00 | **0.489 (0.029)** / 5.03 @66 | 0.026 (0.002) @205 | 0.019 (0.001) @236 | 4.8e-05 |

The sparse code (`pari_k.py`, projected density, t_K = 1e-7) gives the
following for pure PARI with ω+1:

| system | dE (µEh) | per heavy atom (µEh) |
|---|---|---|
| C16 | 0.60 | 0.038 |
| C32 | 1.74 | 0.054 |

Part of this is the t_K truncation. At t_K = 1e-8, C16 gives 0.31.

### Which knob matters (`acc_knobs.log`, `acc_extra.jsonl`, `acc_omega.jsonl`)

Robust pure PARI, dE in µEh, with the mean aux per pair in brackets:

| basis | C8 pari | water6 pari | C8 pari_r3 |
|---|---|---|---|
| ω | 15.4 [24] | 1.92 [25] | 1.28 [95] |
| ω, heavy atoms +1 (H unchanged) | 10.7 [34] | 1.53 [35] | 0.154 [139] |
| ω, H +1 only | 1.45 [36] | 0.197 [37] | 0.075 [119] |
| ω, H +2 only | 0.63 [58] | 0.156 [57] | 0.008 [161] |
| ω+1 (all) | 0.337 [46] | 0.051 [47] | 0.021 [162] |
| ω+2 (all) | 0.056 [77] | 0.010 [77] | 0.001 [248] |

- **Hydrogen is most of it.** H +1 alone gives a 10× gain at 1.5× the
  pair size. Making the heavy atoms richer does little for pure PARI.
- **Domain against basis density.** At equal pair size, a richer
  basis beats a wider domain. ω+1 pari reaches 0.34 µEh with 46
  functions per pair. ω pari_r3 needs 95 functions per pair and
  reaches 1.28 µEh.
- **The ω limit, C8 pure PARI per heavy atom:**

  | ω | per heavy atom (µEh) |
  |---|---|
  | 0.15 | 0.16 |
  | 0.3 | 1.9 |
  | 0.6 | 770 |
  | 1.0 | 16 500 |

  The global fit with the same recipe also breaks (310 µEh per heavy
  atom at ω = 0.6). The ω-scaled recipe, chosen at ω = 0.3, cannot
  resolve the AO products once the kernel is short-ranged.

### Per-pair residual: the error model (`pair_resid.py`, `pair_resid.log`)

A pure-PARI fit lives in the two-atom sub-molecule, so its residual is
a function of (Z_A, Z_B, R) only. The tables give the block-relative
residual, sqrt(Σ‖r‖² / Σ(μλ|μλ)), in the erf metric.

| pair | R (bohr) | ω | ω+1 |
|---|---|---|---|
| H–H | 1.0 / 2.0 / 4.0 / 8.0 | 1.8e-2 / 1.3e-2 / 2.7e-2 / 0.16 | 6.2e-4 / 1.1e-3 / 2.7e-3 / 3.5e-2 |
| C–H | 2.0 / 4.0 / 8.0 | 3.9e-3 / 8.6e-3 / 4.6e-2 | 5.7e-4 / 1.2e-3 / 1.7e-2 |
| C–C | 3.0 / 6.0 / 10.0 | 2.1e-3 / 6.0e-3 / 5.1e-2 | 5.1e-4 / 3.4e-3 / 3.4e-2 |
| O–H | 2.0 / 4.0 | 2.4e-3 / 4.6e-3 | 3.5e-4 / 8.2e-4 |
| Br–C | 3.0 / 6.0 | 1.3e-3 / 4.4e-3 | 1.1e-3 / 3.8e-3 |

The relative residual grows with R for every pair. The product's
centroid moves away from both atoms, so a far pair is poorly fitted
in relative terms, although it is small in absolute terms. This is the
part of the original hypothesis that holds: the erf blur keeps the
growth slow up to about 6 bohr.

The rigorous bound Σ_ij (|L_i|ᵀR|L_j|)² is 10–210× above the actual
robust dE, and the gap grows with size. It is useful as a flag (which
pairs, which elements), not as an error bar.

## Cost: sparse AO-direct robust PARI-K (`pari_k.py`, `scaling.log`, `scaling_c32.log`, `counts.jsonl`, `rrob.jsonl`)

**The algorithm (no LMOs).** Rewrite the robust K as K = Y + Yᵀ, with

    Y_μν = Σ_{λ∈B, P∈dom(A,B)} c^{AB}_{Pμλ} H^B_{Pλν}
    H^B  = Σ_{E} D_BE Z^E
    Z^E_{P,νσ} = (P|νσ) − ½(V c^{νσ})_P

Setup:

- One `eri3_block` per atom E.
- One `eri3_block` per atom B for the fits.
- The pair Cholesky factorizations.

Per build:

- Skinny GEMMs D_BE @ Z^E.
- c @ H for each atom pair.

**Screening.** The screening is LinK-style on atom blocks. A term
(AB|CE) with density block D_BE is kept when both
Q_AB·D_BE·Q_max ≥ t_K and Q_max·D_BE·Q_CE ≥ t_K, where Q is the erf
Schwarz factor. Operation counts come from the lists. A test checks
them against the executed GEMMs, and they agree exactly.

**Lists.** A geometric density range fails: r_D = 8 bohr costs
900 µEh at C8. The D lists must come from |D|.

Results for ω+1, pure PARI, robust, t_K = 1e-7, projected density.
Measured with one BLAS thread and plain numpy. LinK times use 2 rayon
threads.

| n | nao | naux | LinK erf quartets | LinK s | PARI build GFLOP (H+Y) | flops / LinK quartet | PARI build s (Python) | dE µEh | 3-index ints (robust + fit) | Z words | coef words | D-range atoms (mean) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C16 | 394 | 1212 | 3.90e7 | 10 | 49.7 | 1270 | 52 | 0.60 | 1.2e8 + 7.9e7 | 1.2e8 | 6.2e6 | 50 (all) |
| C32 | 778 | 2396 | 1.56e8 | 45 | 190 | 1220 | 247 | 1.74 | 5.2e8 + 1.9e8 | 5.2e8 (4.2 GB) | 1.4e7 | 92 |
| C64 | 1546 | 4764 | 4.82e8 | 127 | 525 | 1090 | – | – | 1.7e9 + 4.3e8 | 1.7e9 (14 GB) | 2.9e7 | 124 |
| C96 | 2314 | 7132 | 8.20e8 | 285 | 862 | 1050 | – | – | 2.9e9 + 6.6e8 | 2.9e9 (23 GB) | 4.5e7 | 135 |

Notes on the table:

- **C64 and C96 rows are counts only.** The stored Z does not fit in
  memory.
- **Exponents from C16 to C96.** The two exponents match within a
  tenth at each step.
  - LinK quartets: N^2.06, then 1.66, then 1.32.
  - PARI build flops: N^1.99, then 1.49, then 1.23.
- **The D range saturates.** It reaches about 135 atoms at C96 (about
  ±50 bohr along the chain), so both become linear only beyond about
  C100.
- **The fit itself is linear and small.** The coefficients are
  0.36 GB at C96. The fit costs 7 GFLOP, and the fit integrals are
  6.6e8.
- **t_K = 1e-8** raises the build by about 20–40% and halves the
  truncation error at C16.

**The near-field robust variant (`--r-rob`).** It uses X − ½Vc only for
aux atoms within r_rob of σ's atom and the plain ½Vc beyond. There
X ≈ Vc, so this costs little accuracy:

| variant | C16 dE (µEh) | C32 dE (µEh) |
|---|---|---|
| all robust | 0.60 | 1.74 |
| r_rob = 10 | 0.54 | 1.57 |
| r_rob = 6 | 1.27 | – |

With r_rob = 10 the robust 3-index integrals become linear: 1.4e8 at
C32, 2.9e8 at C64 and 4.5e8 at C96 (N^1.07). The 3-index work is then
local. **The contraction over D is not.**

**Speed.**

- **Python, measured.** One thread runs about 1 GFLOP/s: 52 s against
  LinK's 10 s at C16, and 247 s against 45 s at C32.
- **Compiled, estimated.** At 5–10 GFLOP/s per core, a compiled build
  would take about 90–170 core-seconds at C96. LinK takes
  285 s × 2 = 570 core-seconds.
- **The gain is a constant.** It is about 3–6× at equal scaling. It
  also needs a direct (recompute-Z) variant, because a stored Z is
  23 GB at C96. The recompute costs, per build, the near-field 3-index
  integrals plus 0.4 TFLOP of V·c at C96.

## Why the scaling does not improve

PARI makes the fit local. Each product sees two atoms. The fit, its
Cholesky factorizations and its coefficients are all O(N), with
small constants.

The exchange contraction Σ_λσ D_λσ (μλ|νσ) is not made local by the
fit. Its range is the range of D in the AO basis, multiplied by the
AO-pair range on both sides. That is the same structure exact LinK
screens, so the two have the same counts per density block and the
same exponent. The fitted integrals are cheaper per element than erf
quartets, and that is the whole gain.

The density-range problem would go away with occupied LMOs instead of
D. That is `lr_local_k`'s formulation, which is 5–14× faster than
LinK in 1D and fails in 3D. In that form, PARI coefficients would only
replace its per-LMO domain fit. The contraction domain would stay the
LMO's.

## Limits and what was not tested

- **Fixed density only.** No SCF was run. The robust K is exactly
  K_exact − PSD, and it stayed definite with ω+1, so an SCF should
  behave like the global fit. That is untested.
- **1D chains for scaling.** In 3D the D range and the pair range
  contain more atoms. The constant gets worse; the argument does not
  change.
- **Densities.** The scaling runs used a projected density. Its
  lists are within about 10% of the SCF density's at C16: D range
  50/50 atoms, Pn 31–33.
- **Timings were noisy.** A second job shared the machine for the
  first runs.
- **Basis and ω.** Only def2-SVP and ω = 0.3 were tested. ω+1 is
  1.6–1.9× the ω basis's size and about two thirds of
  def2-universal-jkfit at C16 (1212 against 1812). Global DF with ω+1
  is near exact (≤ 0.042 µEh).
- **The robust bound is loose.** It is 10–210× above the actual dE.

## What a ferric implementation would need

If ferric pursued this anyway, for example to get cheaper LR K
integrals inside a LinK-like loop, it would need:

1. **A batched `eri3_block`.** It should take many (aux atoms, left
   atoms, right atom) triples in one call, or an atom-pair-sparse
   (P|μν) iterator. The prototype makes one Python call per atom (and
   one more per atom for the fits).
2. **An atom-block erf metric, `eri2_block(aux, atoms_P, atoms_Q)`.**
   The prototype forms the whole naux² V (400 MB at C96). Only local
   blocks are read for the fits, but long-range blocks are read for
   V·c.
3. **The erf pair diagonal (μλ|μλ) per AO pair,** not only the
   shell-level Schwarz maximum. It is needed for the per-pair residual
   estimate. The prototype builds two-atom sub-molecules and calls
   `eri`.
4. **A Rust PARI-K builder.** It would hold per-pair Cholesky factors
   and coefficients, a LinK-style (Q·D·Q) block screen, the robust term
   only in the near field (r_rob ≈ 10 bohr), and the far field from
   V·c. It is not recommended, because the measured counts say it
   tracks LinK's scaling.

No ferric crate was changed.

## Files

- `pari_acc.py`: the dense accuracy test.
  - Schemes: global, pari and pari_rc, each plain and robust.
  - Options: the ω-basis density (`--extra`, `--extra-h`) and
    `--omega`.
  - It also computes the per-pair residuals and the bound.
- `pari_k.py`: the sparse AO-direct robust PARI-K, with operation
  counts. Options: `--count-only`, `--r-rob` and `--exact` (LinK).
- `pair_resid.py`: the two-atom residual table.
- `geom.py`, `water6.xyz`: the water hexamer, a compact 6-of-8 cubic
  lattice cluster at liquid density.
- `summarize.py`: builds the tables from the `.jsonl` files.
- Logs:
  - accuracy: `acc_base.log`, `acc_extra1.log`, `acc_c16.log`,
    `acc_knobs.log`;
  - pair residuals: `pair_resid.log`;
  - scaling: `scaling.log`, `scaling_c32.log`;
  - data: `*.jsonl`.
- `env.sh`: the thread and path settings. It uses the `fer_combo`
  wheel, which has `eri3_block` and `link_k`.
