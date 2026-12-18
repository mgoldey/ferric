# On-top pair basis-set correction (pair-CBS) -- overnight prototype

**Verdict: PARTIAL.** Two of the three GO criteria are met clearly, the third (reaction energies, >=3x) is missed
at 2.6x against the TZ/QZ CBS target (3.4x against the weaker DZ/TZ target; the bootstrap interval over 11 reactions is
[1.2, 5.6], so the data neither confirm nor exclude 3x). Details and caveats below; nothing here is tuned on the
held-out molecules except one disclosed feature-selection step (see "Honest caveats").

## What was built

Predict the CBS limit of the MP2 correlation energy **pair by pair from cc-pVDZ quantities only**:

    Delta e_ij = e_ij(CBS) - e_ij(DZ) = - c_type * Peff_ij * |e_ij(DZ)|^beta * exp(w . x_ij)
    Peff = P * (P + P0)^(alpha-1),    P_ij = int |phi_i(r)|^2 |phi_j(r)|^2 dr   (DZ localized orbitals)

* `c>0`, `alpha in [0.05,1.5]`, `beta in [0,1.5]`, `P0 in [1e-5,1e-1]`: monotone in `P`, strictly `<=0`, exactly `0` at
  `P=0`, and **linear in `P` for `P << P0`** (a bare `P^alpha` with a fitted `alpha~0.5` leaves ~1e-6 Eh at the 1e-29
  on-top density of molecules 50 A apart -- the size-consistency oracle caught this in the first version, hence `P0`).
* `x_ij` = pair-local features, standardized with training constants: larger/smaller orbital spread
  (`smax`, `smin`, sqrt of the orbital second central moment), `diag` (i==j), and soft nearest-atom nuclear charge of
  the two orbitals (`zmax`, `zmin`). Nothing molecule-level enters, so the molecular correction is a plain sum over
  pairs: **size-consistent by construction**. Pair types core-core / core-valence / valence-valence get separate
  parameter sets (3 x 9 numbers in total; `results/fit_tq.json`). Fit: log-linear bounded ridge start + raw-energy
  least squares (scipy), ~600 valence pairs.
* The fitted `beta` for the valence pairs is 0: `e_DZ` itself is not needed, the correction is cusp-intensity x
  orbital-size/charge shaped.
* Variants for ablation: `ours_noZ` (no nuclear-charge features), `ours_P_only` (only `P`, per type), `ours_noP`
  (**control**: same form with `alpha` pinned to 0, i.e. no on-top information; it also fails the 50 A oracle by 2e-5 Eh
  because nothing gates it at P=0), `ours_full_dist` (+ pair distance).

### Pipeline (all scripts in this directory)
| file | role |
|---|---|
| `geoms.py` | 31 hard-coded closed-shell geometries (approximate experimental/standard parameters written from memory, **not optimized**; every basis uses the same structure), train/test split, 11 reactions |
| `pairlib.py` | RHF + DF-MP2 (`cc-pVXZ-RI`), Boys localization, local pair energies, Becke/Lebedev grid, on-top `P_ij`, pair matching across bases |
| `run_labels.py` | labels for DZ/TZ/QZ for every molecule, cached in `results/cache/*.npz` (31 files, 0.6 MB) |
| `fit.py` | model + 3 baselines + ablations, test evaluation, leave-one-molecule-out; writes `results/fit_{tq,dt}.json` |
| `oracles.py` | size-consistency (H2O + CH4 at 50 A), P->0 limit, pair-sum identity |
| `make_tables.py` | `results/tables_{tq,dt}.md` |

### Definitions / decisions
* **Frozen core**: all-electron MP2 is computed and core (1s of Li..F) and valence occupied orbitals are localized
  *separately*, so the frozen-core MP2 energy is exactly the sum of the valence-valence pairs of the same calculation
  (pair type 2). **The headline numbers are frozen-core ("FC", valence pairs).** Core-core / core-valence pairs are
  fitted separately and reported as "AE", but their "CBS" is **not meaningful**: cc-pVXZ has no core-correlating
  functions, so TZ/QZ core-pair energies keep growing for reasons unrelated to the electron-electron cusp
  (DZ core pairs carry ~-5 mEh, the TQ values ~-80 mEh per molecule). The AE rows are a fit of that extrapolated trend, not a
  basis-set-limit prediction.
* **Labels**: pair level, Helgaker X^-3 with cc-pVTZ/cc-pVQZ for **all 31 molecules** (QZ was affordable for every one,
  up to C3H6 / CH3OCH3 at ~300 basis functions): `e_CBS = (64 e_Q - 27 e_T)/37`. A second target `dt` (DZ/TZ,
  `(27 e_T - 8 e_D)/19`) is run as a sensitivity (`results/fit_dt.json`); it is a worse CBS estimate. Same-spin/opposite-spin
  pair energies are stored too (`eos_*`, `ess_*`) and used by baseline B2b.
* **DF-MP2 everywhere** (RI with `cc-pVXZ-RI`, SCF in ferric's default J/K): labels are DF-MP2 consistently.
* **Pair matching across bases**: localization is done once in cc-pVDZ (Boys, core and valence blocks separately). The TZ/QZ canonical occupied
  orbitals are rotated by the orthogonal-Procrustes rotation that maximizes the grid overlap with the DZ localized orbitals
  (block-wise), so pair `(i,j)` is the same physical pair in every basis -- no centroid matching needed, and degenerate
  banana-bond/lone-pair ambiguities cannot flip pairs. Minimum overlap of any localized orbital between bases: **0.998**
  (`min_match` in the json). The localization scheme (Boys) remains a choice: pair energies depend on it.
  `boys_localize` with the default 200 iterations did not converge for CH3F (flat lone-pair directions), so `max_iter=3000` is used; all 31 molecules converged (no warnings), and any rotation within a flat manifold is as good since the Procrustes step ties TZ/QZ to the DZ choice.
* **On-top P** by grid quadrature (Becke partition, 75 radial Gauss-Chebyshev x 302 Lebedev points per atom): converged to 5-6 digits against (99,41); orbital normalization error <1e-5.
* **Same-spin variant** of `P` is not used: the same-spin on-top density vanishes by Pauli exclusion for closed-shell orbital products;
  the same-spin channel enters only via the OS/SS split of `e_DZ` in baseline B2b (not in our model; `beta -> 0`).
* **Split**: test = H2O, CH4, C2H4, CO, H2CO, CH3OH, HCN, HNC (8, never used in a fit); train = the other 23 (H2, LiH, LiF, BH3, HF, NH3, N2, F2, C2H2, CO2, N2O, C2H6, HCOOH, H2O2, N2H4, CH3NH2, CH3F, HNO, CH3CN, CH2NH, CH2CO, C3H6, CH3OCH3).
  **Reactions** (11, all species' CBS energies available) mix test and train species: only HCN->HNC consists entirely of test molecules; the others contain H2 (train) or C2H6/NH3/CO2/C2H2 (train).
  Because each reaction contains at least one test molecule, the error is dominated by held-out species, but it is not a strict hold-out.

### Baselines (all fit on the 23 training molecules)
1. **B1 global scaling** `Delta = s * E_corr(DZ)`, s=0.405 (FC).
2. **B2 / B2b Delta-MP2-style per pair-type scaling** without on-top features: `Delta_ij = s_type e_ij` (B2) and separate OS/SS scalings per type (B2b).
3. **B3 DBBSC-like global on-top correction**: `Delta E = -c * sum_ij P_ij` (ordered pairs; c=0.129, one number): a functional of the total on-top pair density only, no pair resolution.
   **This is a proxy, not DBBSC**: the real thing needs a range-separated hybrid reference, the local range-separation parameter mu(r) and an on-top-pair-density-dependent short-range correlation functional (PBE-ontop); ferric has none of these, and building them was out of scope for an overnight lane.

## Results (CBS = TZ/QZ pair-level X^-3; frozen-core energies; reproduce below)

### Held-out molecules, valence (frozen-core) correlation energy, CBS = tq

| mol | E_corr(DZ) | E_corr(CBS) | increment | raw DZ | B1 global scale | B2 type scale | B2b type OS/SS | B3 global on-top | **ours** |
|---|---|---|---|---|---|---|---|---|---|
| H2O | -0.20161 | -0.29836 | -96.8 mEh | +96.75 | +15.15 | +16.00 | +16.32 | +3.33 | +1.03 |
| CH4 | -0.16104 | -0.21867 | -57.6 mEh | +57.63 | -7.55 | -6.87 | -7.50 | +25.09 | +1.08 |
| C2H4 | -0.27518 | -0.37157 | -96.4 mEh | +96.39 | -15.00 | -13.83 | -14.16 | +44.70 | +4.02 |
| CO | -0.28685 | -0.39984 | -113.0 mEh | +112.99 | -3.12 | -1.90 | -1.12 | +8.47 | -0.79 |
| H2CO | -0.31686 | -0.44496 | -128.1 mEh | +128.10 | -0.16 | +1.19 | +1.60 | +16.61 | -0.33 |
| CH3OH | -0.33748 | -0.48174 | -144.3 mEh | +144.27 | +7.67 | +9.10 | +9.17 | +24.66 | +3.49 |
| HCN | -0.28423 | -0.38365 | -99.4 mEh | +99.43 | -15.62 | -14.42 | -13.86 | +35.57 | +2.79 |
| HNC | -0.27158 | -0.37101 | -99.4 mEh | +99.43 | -10.50 | -9.34 | -8.87 | +34.38 | +2.00 |

(errors = model - CBS in mEh; negative = over-corrected)


**Aggregate, test set, valence (frozen-core) pairs**

| method | MAE mEh | residual as % of CBS increment (pooled) | x better than B1 |
|---|---|---|---|
| raw DZ | 104.37 | 100.00% | 0.1 |
| B1 global scale | 9.35 | 8.95% | 1.0 |
| B2 type scale | 9.08 | 8.70% | 1.0 |
| B2b type OS/SS | 9.08 | 8.70% | 1.0 |
| B3 global on-top | 24.10 | 23.09% | 0.4 |
| **ours** | 1.94 | 1.86% | 4.8 |
| ours, no Z feature | 2.94 | 2.81% | 3.2 |
| CONTROL: ours with on-top P removed | 3.43 | 3.28% | 2.7 |
| ours, P only | 2.89 | 2.77% | 3.2 |
| ours + pair distance | 2.16 | 2.07% | 4.3 |

**Aggregate, test set, all-electron incl. core pairs (CAVEAT: see README)**

| method | MAE mEh | residual as % of CBS increment (pooled) | x better than B1 |
|---|---|---|---|
| raw DZ | 168.59 | 100.00% | 0.3 |
| B1 global scale | 58.00 | 34.40% | 1.0 |
| B2 type scale | 15.28 | 9.06% | 3.8 |
| B2b type OS/SS | 15.39 | 9.13% | 3.8 |
| B3 global on-top | 88.32 | 52.39% | 0.7 |
| **ours** | 1.71 | 1.01% | 34.0 |
| ours, no Z feature | 2.59 | 1.54% | 22.4 |
| CONTROL: ours with on-top P removed | 3.53 | 2.09% | 16.5 |
| ours, P only | 2.41 | 1.43% | 24.1 |
| ours + pair distance | 1.93 | 1.14% | 30.1 |

### Reaction energies (valence/FC), error vs CBS reaction energy, mEh

| reaction | CBS dE | raw DZ | B1 global scale | B2 type scale | B2b type OS/SS | B3 global on-top | **ours** |
|---|---|---|---|---|---|---|---|
| C2H4+H2->C2H6 | -2.78 | +2.35 | +2.18 | +2.18 | +2.36 | +0.44 | -1.33 |
| CO+H2->H2CO | -10.96 | +7.32 | +5.85 | +5.87 | +6.03 | +5.77 | +0.61 |
| H2CO+H2->CH3OH | -2.62 | +8.38 | +10.71 | +10.69 | +10.87 | +5.67 | +3.97 |
| CH3OH+H2->CH4+H2O | -1.12 | +2.33 | +2.82 | +2.81 | +2.95 | +1.38 | -1.22 |
| CO+3H2->CH4+H2O | -14.71 | +18.03 | +19.38 | +19.36 | +19.86 | +12.82 | +3.35 |
| HCN->HNC | +12.65 | +0.01 | +5.13 | +5.07 | +4.99 | -1.19 | -0.78 |
| HCN+3H2->CH4+NH3 | +3.91 | +12.12 | +18.60 | +18.53 | +18.85 | +6.58 | +1.08 |
| C2H4+2H2->2CH4 | +2.55 | +3.30 | +5.67 | +5.65 | +5.78 | +0.72 | -1.55 |
| CO+H2O->CO2+H2 | -15.83 | -4.21 | -12.32 | -12.23 | -11.87 | -3.95 | -9.94 |
| C2H2+H2->C2H4 (C2H2 train) | +5.72 | +0.82 | +3.47 | +3.44 | +3.47 | -0.82 | -1.33 |
| H2CO->CO+H2 (reverse of R2) | +10.96 | -7.32 | -5.85 | -5.87 | -6.03 | -5.77 | -0.61 |
| **MAE** | | **6.02** | **8.36** | **8.34** | **8.46** | **4.10** | **2.34** |

reaction-MAE improvement raw/ours = 2.57x (bootstrap over the 11 reactions, 95% CI [1.20, 5.56]); ours vs B1: 3.57x


### Leave-one-molecule-out (refit without the molecule), valence energy


**23 training molecules**

| method | mol MAE mEh | % of increment | reaction MAE (raw DZ) |
|---|---|---|---|
| B1_global_scale | 15.47 | 11.82% | n/a |
| B2_type_scale | 15.24 | 11.64% | n/a |
| B3_global_ontop | 37.30 | 28.50% | n/a |
| ours_full | 4.22 | 3.22% | n/a |
| ours_cusp_only | 4.22 | 3.22% | n/a |
| ours_noZ | 5.04 | 3.85% | n/a |
| ours_noP | 6.95 | 5.31% | n/a |
| ours_P_only | 6.73 | 5.14% | n/a |
| ours_full_dist | 4.24 | 3.24% | n/a |

**all 31 molecules (all 11 reactions)**

| method | mol MAE mEh | % of increment | reaction MAE (raw DZ) |
|---|---|---|---|
| B1_global_scale | 13.73 | 11.07% | 8.43 (6.02) |
| B2_type_scale | 13.48 | 10.87% | 8.53 (6.02) |
| B3_global_ontop | 32.39 | 26.11% | 4.05 (6.02) |
| ours_full | 3.52 | 2.84% | 2.62 (6.02) |
| ours_cusp_only | 3.52 | 2.84% | 2.62 (6.02) |
| ours_noZ | 4.37 | 3.52% | 3.85 (6.02) |
| ours_noP | 6.26 | 5.05% | 6.75 (6.02) |
| ours_P_only | 5.88 | 4.74% | 3.83 (6.02) |
| ours_full_dist | 3.59 | 2.89% | 3.18 (6.02) |

### Fitted parameters (ours_full; per pair type)

```
{
 "cc": {
  "logc": -5.5345265620625765,
  "alpha": 0.05000000000000001,
  "beta": 1.2947062578946936e-21,
  "logP0": -2.302585092994046,
  "smax": -0.2790959085833559,
  "smin": 0.13111548951983468,
  "diag": 0.32970639476152863,
  "zmax": -0.23138245724087653,
  "zmin": 0.11185285206755155
 },
 "cv": {
  "logc": 1.2121726853297974,
  "alpha": 0.29438992656345647,
  "beta": 0.5924372465634625,
  "logP0": -8.589681452249664,
  "smax": 0.01705694833249355,
  "smin": 0.2738845372559181,
  "diag": -0.0038103661500422424,
  "zmax": 0.16943893384710754,
  "zmin": 0.02185928157941057
 },
 "vv": {
  "logc": -2.8416688921642717,
  "alpha": 0.4935216026263965,
  "beta": 1.447297881272398e-16,
  "logP0": -5.009688616149957,
  "smax": -0.01187166859158179,
  "smin": 0.10351867042827935,
  "diag": -0.32459844251237424,
  "zmax": -0.017430943692458182,
  "zmin": -0.04731805218277215
 }
}
```

global scale s (FC) = 0.4048, (AE) = 0.6261; B3 c = 0.1291

P_dz/P_qz on vv pairs (P_qz>1e-3): {'mean': 1.003595589713072, 'min': 0.9625077274749178, 'max': 1.0571530057400857}

max |sum pair - canonical MP2| over all 31x3 calcs = 1.3e-14 Eh; min pair-matching overlap = 0.9980

## Success criteria

| criterion | result | status |
|---|---|---|
| residual DZ->CBS error after correction <= 5% of the CBS increment (test molecules, FC) | **1.86%** (MAE 1.94 mEh vs raw 104.4 mEh); LOMO train 3.2%, LOMO all 2.8% | PASS |
| >= 3x reaction-energy error improvement vs raw DZ | **2.57x** (MAE 2.34 vs 6.02 mEh); LOMO-all 2.3x; 3.4x against the DZ/TZ target; bootstrap 95% CI [1.2, 5.6] | **FAIL (marginal, inconclusive)** |
| beats global scaling by >= 2x | **4.8x** on total correlation energies (1.94 vs 9.35 mEh), **3.6x** on reactions (B1 is *worse* than raw DZ on reactions: 8.36 vs 6.02 mEh -- a global factor spoils error cancellation) | PASS |
| oracle: localized pair energies sum to canonical MP2 to 1e-9 | max |sum - E_can| over all 93 calculations = **1.3e-14 Eh** | PASS |
| oracle: size consistency at 50 A to 1e-8 | corrected dimer - monomers = **1.6e-9** (grid 99x41), 2.6e-9 (150x59) -- but **7.2e-8 with the 75x29 production grid** | PASS only with a finer grid (see below) |
| oracle: correction -> 0 for distant pairs | inter-molecular pairs: P ~ 1e-29, correction ~1e-29 Eh; analytic Delta(P=1e-3,1e-6,1e-12,1e-30,0)= -7.5e-4, -8.1e-7, -8.1e-13, -8.1e-31, 0 | PASS |

Size-consistency detail (`results/oracles_grid*.json`): the *model* is exactly additive over pairs; what differs between the
dimer and the two monomers is only the numerical value of `P` (the Becke partition changes with the second molecule, ~1e-5 relative
at 75x29). With a converged grid the corrected dimer equals the monomer sum to 1.6e-9 Eh; at the (cheaper) training grid the
discrepancy is 7e-8 -- a quadrature, not a modelling, error, but it means a production implementation must fix a converged grid.
The raw MP2 dimer - monomers is 1.2e-9 (dispersion tail + SCF convergence), so even the uncorrected calculation is at that level.

## What the numbers say

* The constrained, physics-shaped pair form works well for *absolute* basis-set errors: it removes 98% of the DZ->CBS correlation increment on
  held-out molecules, 4-5x better than the global/type scaling baselines, which stall at ~9% because the DZ->CBS ratio varies from 0.29 (H2) to 0.57 (HF, LiF) with
  the compactness of the pair (lone-pair-rich molecules need much more).
* The on-top density `P` is the most informative single feature (P alone: 2.8% on test, 5.1% LOMO; the control without any P: 3.3%/5.3%; baselines 8.7-11.6%) but it is **not sufficient by itself**:
  adding orbital spread/diag/nuclear-charge features brings 2.8% -> 1.9% (test), 5.1% -> 3.2% (LOMO-train). We therefore claim the *constrained form + P + orbital-size features*, not "P alone".
* The **small-basis `P` bias** raised in the brief: for HF *orbital-product* on-top densities `P_DZ / P_QZ` = 1.004 (range 0.96-1.06 over valence pairs with P_QZ>1e-3), i.e.
  essentially basis-converged; the underestimated quantity is the *correlated* pair on-top <delta(r12)>, which this model never computes. So the feature is not biased, and the model is
  not "absorbing" a bias; what the model absorbs is the unknown (basis-independent) relation between orbital-product overlap and the correlated cusp strength.
* Reaction energies remain the hard target: the basis-set error of a reaction is a ~1% *difference* of large pair sums, and the residual 2-4% pair-level scatter is of the same size.
  Largest single failure: CO + H2O -> CO2 + H2 (-9.9 mEh, worse than raw DZ's -4.2). CO2 is a *training* molecule and is still over-corrected in-sample by 9.6 mEh (4.8% of its increment; N2O: -14.9 mEh, 7.7%; HCOOH -4.6): the
  pair form under-fits molecules with two multiple bonds (many large same-signed banana-bond pair errors that add up over ~36 pairs). Training-set error is 2.9% pooled vs 1.9% on the test set, so this is underfitting of a pair class, not overfitting.
* DZ/TZ target (weaker CBS): reaction improvement 3.4x (MAE 1.91 vs 6.44 mEh), test 2.03% -- the model is not tuned to a particular extrapolation, but the
  reaction criterion's outcome moves by ~30% with the choice of CBS target, which shows how close to the threshold we are.

## Novelty positioning
Closest prior work: Irmler, Gallo & Grueneis (arXiv:2103.06788) -- pair-specific cusp-scaled MP2 basis error from the cusp, but with large-basis quantities.
DBBSC (Giner, Toulouse et al.) is a global density-based correction (baseline B3 only a proxy); Mester & Kallay Delta-MP2/LNO and MOB-ML have no cross-basis cusp features;
Holm et al. 2023 (GNN BSIE) predict totals. What was shown here: prediction from **DZ-only quantities** with a **constrained, exactly pair-additive form** that vanishes with the on-top density, at ~3% (LOMO)
remaining error on 31 small molecules. What was *not* shown: transfer beyond H, Li-F first-row closed-shell molecules near equilibrium; sensitivity to the localization scheme; larger/charged/open-shell systems; weakly bound complexes
(dispersion-type basis error is not cusp-like, and only a short-range intra-molecular regime is probed).

## Honest caveats
* **Feature selection used the test set indirectly.** After the first model (on-top + distance/spread) disappointed, the feature set (orbital spread max/min, diag, nuclear charge) was chosen with a quick leave-one-molecule-out
  exploration over *all 31* molecules (test included) -- an information leak. Re-checked afterwards with LOMO over the 23 *training* molecules only: ranking unchanged (full 3.2% < noZ 3.9% < P-only 5.1% < noP 5.3% < B2 11.6%), but the 1.86%/2.57x test numbers should be read with that in mind; the LOMO-train column is the clean estimate (3.2%).
* 31 molecules is small; the nuclear-charge feature is element-specific and cannot extrapolate beyond H, Li, B, C, N, O, F.
* Geometries are approximate and unoptimized; DF-MP2 not canonical; pair-level CBS from a 2-point TQ extrapolation (X^-3 is not exact for MP2 pair energies, esp. same-spin); pair energies depend on Boys localization.
* No optimizer-level confidence: single fit, no hyperparameter search apart from ridge lambda=1e-3 and the three P0 starts; the reaction set (11) has large sampling uncertainty (bootstrap CI above).
* The DBBSC comparison is a simple linear proxy, flagged above.

## Reproduce
```
source /home/user/ferric-ml/env.sh; export OPENBLAS_NUM_THREADS=2
cd reference/ml/pair-cbs
python run_labels.py              # ~25-35 min on a loaded 4-core box; writes results/cache/*.npz (shipped, 0.6 MB)
python fit.py                     # ~5 min (incl. LOMO); results/fit_tq.json   (TZ/QZ target)
python fit.py --cbs dt            #                    results/fit_dt.json   (DZ/TZ target)
python make_tables.py tq          # results/tables_tq.md   (tables above)
NRAD=99 NLEB=41 python oracles.py # size-consistency etc.; also NRAD=75 NLEB=29 and NRAD=150 NLEB=59
```

## Productizing in Rust (notes)
* Needed per molecule: (1) RHF + RI-MP2 amplitudes (exist; need `t_ij^ab` kept as an `o^2v^2` tensor, ~tens of MB here); (2) Boys localization of core and valence blocks (exists in ferric-python, runs on DZ
  only, the only basis-sensitive choice is its convergence on flat lone-pair directions -- fall back to fixed seed rotation); (3) local pair energies = two occupied-index rotations of the `o^2 v^2` amplitude and integral tensors,
  O(o^3 v^2) each, negligible vs MP2; (4) `P_ij`: the cheap route is the **existing DFT grid** (AO values on grid -> localized orbital values -> `rho_i^2` outer product, cost `N_grid o^2`);
  an analytic route needs the 4-center delta-operator integrals (mu nu | delta | lambda sigma) via Gaussian product, O(N^4) screened -- not worth it for a prototype; the correction needs P only to ~1e-4 relative.
  The grid must be fixed and converged (99x41 here) because quadrature noise at 75x29 broke the 1e-8 size-consistency bar; (5) evaluate the formula: ~27 parameters in a TOML.
* Total overhead: negligible next to the DZ MP2 itself; it also composes with local MP2 / DLPNO since it only needs pair energies and `P_ij`.
* Gradients are the open problem: they require the derivative of the grid-based `P_ij` w.r.t. nuclei (including Becke weights and the Boys rotation, which is a stationary functional so it drops out
  to first order except through the orthogonality constraint), and of the correction w.r.t. the pair amplitudes. Energy-only is the realistic first release; use as a single-point composite (`E = E_MP2/DZ + Delta`) on fixed geometries (reaction energies, benchmarks).
* Before shipping: (a) retrain on >= 200 molecules incl. 2nd row (Z feature) and non-covalent complexes with charge-transfer/dispersion pairs; (b) validate against the localization used (PM/IBO vs Boys); (c) replace the nuclear-charge feature by something not element-indexed
  (e.g. local orbital energy `F_ii` and its spread), since the Z feature is the one that cannot transfer; (d) decide the core-pair policy (recommend: frozen-core only, or add core-correlating basis functions so the labels mean something);
  (e) fix MP2 `P0`/`alpha` bounds from the data distribution after the larger training set.
