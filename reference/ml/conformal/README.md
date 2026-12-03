# Conformal, physically one-sided intervals for the pair-CBS correction (moonshot #17)

**Verdict: PARTIAL, and the stated numeric GO criterion is NOT met.**
Split-conformal wrapping gives valid *marginal* coverage at the molecule level (89.8% over 500 random splits, target 88-92%),
and the one-sided physical bound is free and never violated. But (i) the median interval is 2.3x (half-width) / 4.7x (full width) the
test MAE, not <= 2x; (ii) coverage is not conditional: a few molecules (BH3, N2O, C2H2, CO2) are essentially never covered;
(iii) reaction-energy intervals are 3.6-8.8x MAE wide with coverage 86% (split) / 10 of 11 (LORO); (iv) under a size shift
coverage collapses to 31%. Details, definitions and every number below come from scripts in this directory.

## What was done

Wrapped the pair-CBS model of `../pair-cbs/` (`ours_full`, DZ-only pair features -> CBS(TZ/QZ) correlation energy, frozen core,
31 molecules, labels reused from `../pair-cbs/results/cache`, nothing recomputed) in conformal prediction intervals for the true
CBS valence correlation energy. Model re-fits are cheap (0.6 s), so every experiment re-trains the model on the split's training molecules
(`base.py` imports `pair-cbs/fit.py` as a library).

* **Exchangeable unit = the molecule.** Splits are over molecules (14 train / 9 calibration / 8 test, 500 random splits, seed fixed). With
  n_cal = 9 and alpha = 0.10 the finite-sample guarantee is exactly 90% (k = ceil(10*0.9) = 9, i.e. the *largest* calibration score).
* **Molecule-level methods** (score = |model - CBS| of the molecule's total valence correlation energy): `abs` (plain split conformal),
  `norm` (locally adaptive, score / (|predicted correction| + eps)), `rel` (score / |E_DZ|), `npair` (score / number of valence pairs, an
  extensive size scale), `cqr` (conformalized quantile regression: linear quantile regression of the training error on |predicted correction|,
  tau = 0.05/0.95, then conformal correction; the QR is fit on in-sample training residuals, which conformalization repairs), and
  `naive` = Gaussian +-1.645 sigma from the in-sample training RMS (NOT conformal; shown to prove the point).
* **Pair-level methods** (score = |pair error|, pooled over the calibration molecules' pairs): `abs`, `norm`, Mondrian by pair class
  (`mond_diag`: i==j vs i!=j; `mond_het`: pair touches an N/O/F-like orbital). Pairs inside a molecule are correlated, so pair-level
  exchangeability is false; I report pair coverage AND the per-molecule distribution of pair coverage. Molecule-level Mondrian
  (by size/element class) is **infeasible** at this n: a cell needs >= 9 calibration molecules for a finite interval at 90%.
* **Physical one-sided bound.** The CBS correction to the valence correlation energy is negative, E_CBS <= E_DZ. Empirically this holds
  for all 702 valence pairs of all 31 molecules (largest pair correction -8.4e-5 Eh, never positive; TZ-DZ and QZ-TZ pair increments are
  also all negative). **This is empirical, not a theorem here**: the Hylleraas functional is variational only for a *nested* virtual space at a *fixed*
  HF reference; cc-pVXZ spaces are not nested subsets of each other, the HF orbitals move with the basis, DF is used, and the label is a TQ extrapolation.
  Intersection: interval upper end := min(upper, E_DZ) (pair level: min(upper, e_DZ)). Because the bound is true on the data the
  intersection can never cost coverage; it only shortens. I have **no** justified rigorous lower bound (MP2 is not variational), so
  intervals are only one-sidedly truncated.
* **Jackknife+ (exact, nested)**: for each of the 31 molecules, 30 leave-two-out fits (465 pair fits); interval from the jackknife+ rule
  (n = 30). This is the only way here to use ~30 calibration molecules without giving up the test molecule.
* **Reactions**: (a) 1353 balanced reactions enumerated over the 31 molecules (<= 2 species per side, coefficients 1..3) with LOMO errors,
  molecule-disjoint cal/test halves (reaction errors are linear combinations of molecule errors, so reactions sharing a species are NOT
  exchangeable; reported as a diagnostic, not a guarantee); (b) the 11 documented reactions of pair-cbs by leave-one-reaction-out
  conformal (n=10 -> the max) and by propagating molecule half-widths (sum |nu| q).
* **Shift**: fit and calibrate on a source set, test on held-out source molecules (ID) and on a shifted set: `element` (Li/B/F molecules
  never seen), `size` (>= 36 valence pairs; source <= 28), `unsat` (multiple-bond molecules; source saturated). 300 splits each.
  There are no second-row molecules in the data set (the model's Z feature cannot even represent them), so "first row -> second row"
  could NOT be tested; `element` is the closest available proxy and is weak (Li/B/F are *smaller* molecules with small absolute errors).

## How the GO criterion is read (important)

"Median width <= 2x MAE": for any symmetric interval of coverage 90% the *full* width is 2 q90(|err|). For a half-normal error
q90/MAE = 2.06, so the **full width is ~4x MAE for essentially any 90% interval around a point prediction**; the literal reading cannot be
met unless the error distribution is strongly skewed (q90 <= MAE). I therefore report both full-width/MAE and half-width/MAE; the
half-width reading (interval = prediction +- w, w <= 2 MAE) is the achievable one and is what I count as the GO test. Coverage and width
are measured on the same test molecules; MAE = mean |error| of the same test draws. Test MAE is 3.60 mEh here, not pair-cbs's 1.94, because
only 14 molecules train the model (pair-cbs uses 23).

## Results

## Molecule level, valence correlation energy, 500 random splits (14 train / 9 cal / 8 test), alpha=0.10

### model: ours_full   (test MAE 3.60 mEh over 4000 test-molecule draws)

| method | coverage % | 95% CI (molecule bootstrap) | 95% CI (pooled CP, optimistic) | median full width mEh | width/MAE | half-width/MAE | clipped by E<=E_DZ | worst-molecule cov % |
|---|---|---|---|---|---|---|---|---|
| naive | 87.2 | [77.3, 94.2] | [86.1, 88.2] | 14.06 | 3.91 | 1.95 | 3.1% | 0.0 |
| abs | 89.8 | [81.1, 96.1] | [88.8, 90.7] | 16.75 | 4.66 | 2.33 | 4.0% | 0.0 |
| norm | 89.8 | [80.5, 96.3] | [88.8, 90.7] | 17.02 | 4.73 | 2.37 | 0.0% | 0.0 |
| rel | 89.5 | [81.0, 95.8] | [88.6, 90.5] | 17.72 | 4.93 | 2.46 | 0.0% | 0.9 |
| npair | 89.2 | [80.6, 95.6] | [88.2, 90.1] | 19.26 | 5.35 | 2.68 | 0.0% | 5.3 |
| cqr | 90.1 | [82.1, 95.8] | [89.2, 91.1] | 19.80 | 5.50 | 2.75 | 1.0% | 5.4 |

### model: B1_global_scale   (test MAE 14.05 mEh over 4000 test-molecule draws)

| method | coverage % | 95% CI (molecule bootstrap) | 95% CI (pooled CP, optimistic) | median full width mEh | width/MAE | half-width/MAE | clipped by E<=E_DZ | worst-molecule cov % |
|---|---|---|---|---|---|---|---|---|
| naive | 87.0 | [76.5, 95.6] | [85.9, 88.0] | 55.33 | 3.94 | 1.97 | 7.1% | 0.0 |
| abs | 89.8 | [81.2, 96.6] | [88.8, 90.7] | 65.58 | 4.67 | 2.33 | 8.1% | 0.0 |
| norm | 90.3 | [81.6, 97.0] | [89.3, 91.2] | 77.17 | 5.49 | 2.75 | 0.1% | 0.0 |
| rel | 90.1 | [80.8, 97.0] | [89.2, 91.1] | 80.70 | 5.74 | 2.87 | 0.0% | 0.0 |
| npair | 89.7 | [80.8, 96.7] | [88.7, 90.6] | 100.11 | 7.12 | 3.56 | 0.1% | 5.9 |
| cqr | 88.9 | [80.7, 95.3] | [87.9, 89.9] | 71.52 | 5.09 | 2.54 | 5.3% | 2.4 |

## Pair level (valence pairs), ours_full

| method | pair coverage % | 95% CI (mol bootstrap) | median width mEh | pair MAE mEh | width/MAE | molecules with pair-cov<80% | <50% | summed half-widths -> mol cov % (width mEh) | RSS half-widths -> mol cov % (width mEh) |
|---|---|---|---|---|---|---|---|---|---|
| abs | 89.6 | [82.9, 91.8] | 1.611 | 0.356 | 4.52 | 23.4% | 2.8% | 98.2 (36.1) | 68.1 (7.7) |
| norm | 89.7 | [87.4, 95.6] | 2.712 | 0.356 | 7.62 | 21.2% | 0.1% | 99.9 (58.3) | 88.7 (14.5) |
| mond_diag | 89.6 | [83.1, 92.0] | 1.453 | 0.356 | 4.08 | 22.5% | 1.7% | 99.2 (34.6) | 68.3 (7.6) |
| mond_het | 89.9 | [81.5, 91.4] | 1.612 | 0.356 | 4.53 | 21.8% | 3.7% | 97.2 (36.8) | 68.8 (7.9) |
## Chemical-space shift (300 random train/cal splits per scenario), alpha=0.10, model ours_full

| scenario (train/cal/#ID-test/#shifted) | test set | MAE mEh | method | coverage % | 95% CI (mol bootstrap) | median full width mEh | width/MAE | half-width/MAE |
|---|---|---|---|---|---|---|---|---|
| element (12/9/4/6) | in-distribution | 3.97 | abs | 90.1 | [80.1, 97.3] | 20.25 | 5.11 | 2.55 |
| element (12/9/4/6) | in-distribution | 3.97 | norm | 90.0 | [80.9, 97.2] | 15.70 | 3.96 | 1.98 |
| element (12/9/4/6) | in-distribution | 3.97 | rel | 89.6 | [80.6, 96.7] | 15.91 | 4.01 | 2.01 |
| element (12/9/4/6) | in-distribution | 3.97 | npair | 89.0 | [80.2, 96.4] | 16.64 | 4.20 | 2.10 |
| element (12/9/4/6) | in-distribution | 3.97 | cqr | 91.1 | [81.8, 97.9] | 23.01 | 5.80 | 2.90 |
| element (12/9/4/6) | SHIFTED | 3.42 | abs | 92.4 | [83.5, 99.3] | 19.89 | 5.82 | 2.91 |
| element (12/9/4/6) | SHIFTED | 3.42 | norm | 75.8 | [45.1, 94.3] | 13.14 | 3.84 | 1.92 |
| element (12/9/4/6) | SHIFTED | 3.42 | rel | 64.8 | [37.8, 82.5] | 9.74 | 2.85 | 1.42 |
| element (12/9/4/6) | SHIFTED | 3.42 | npair | 62.1 | [35.3, 82.4] | 8.00 | 2.34 | 1.17 |
| element (12/9/4/6) | SHIFTED | 3.42 | cqr | 88.3 | [81.8, 94.9] | 21.45 | 6.27 | 3.14 |
| size (12/9/3/7) | in-distribution | 2.03 | abs | 89.7 | [83.1, 96.1] | 8.79 | 4.32 | 2.16 |
| size (12/9/3/7) | in-distribution | 2.03 | norm | 90.1 | [79.6, 97.2] | 11.32 | 5.57 | 2.79 |
| size (12/9/3/7) | in-distribution | 2.03 | rel | 90.7 | [80.5, 97.7] | 13.58 | 6.68 | 3.34 |
| size (12/9/3/7) | in-distribution | 2.03 | npair | 91.1 | [82.0, 97.8] | 15.54 | 7.65 | 3.82 |
| size (12/9/3/7) | in-distribution | 2.03 | cqr | 91.9 | [86.3, 96.4] | 10.50 | 5.16 | 2.58 |
| size (12/9/3/7) | SHIFTED | 8.99 | abs | 31.1 | [2.7, 71.3] | 8.79 | 0.98 | 0.49 |
| size (12/9/3/7) | SHIFTED | 8.99 | norm | 66.4 | [49.4, 85.2] | 19.53 | 2.17 | 1.09 |
| size (12/9/3/7) | SHIFTED | 8.99 | rel | 71.3 | [54.5, 88.0] | 28.17 | 3.13 | 1.57 |
| size (12/9/3/7) | SHIFTED | 8.99 | npair | 85.8 | [70.9, 98.2] | 46.46 | 5.17 | 2.58 |
| size (12/9/3/7) | SHIFTED | 8.99 | cqr | 47.9 | [21.4, 76.9] | 12.09 | 1.34 | 0.67 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | abs | 81.6 | [60.8, 97.6] | 16.77 | 3.06 | 1.53 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | norm | 89.3 | [78.8, 97.7] | 23.59 | 4.30 | 2.15 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | rel | 94.2 | [87.6, 99.3] | 30.34 | 5.53 | 2.77 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | npair | 95.3 | [90.8, 98.8] | 33.34 | 6.08 | 3.04 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | cqr | 83.3 | [61.9, 98.7] | 16.15 | 2.95 | 1.47 |

Pair-level (pooled split conformal, abs) coverage:

| scenario | ID | shifted |
|---|---|---|
| element | 88.5 | 78.4 [68.3, 87.6] |
| size | 89.0 | 92.8 [86.3, 97.6] |
| unsat | n/a | 90.1 [85.8, 93.7] |

Per-shifted-molecule coverage (molecule-level abs):

* element: BH3 98%, CH3F 85%, F2 73%, HF 99%, LiF 100%, LiH 100%
* size: C3H6 100%, CH2CO 8%, CH3CN 100%, CH3OCH3 9%, CO2 0%, HCOOH 1%, N2O 0%
* unsat: C2H2 79%, C2H4 96%, CH2CO 85%, CH2NH 100%, CH3CN 97%, CO 100%, CO2 4%, H2CO 100%, HCN 100%, HNC 100%, HNO 100%, N2 100%, N2O 0%
## Exact nested jackknife+ over all 31 molecules (each test molecule: 30 leave-two-out fits), alpha=0.10

LOMO MAE (molecule never seen) = 3.52 mEh

| method | covered | coverage % | 95% CP CI | median full width mEh | width/MAE | half-width/MAE | uncovered |
|---|---|---|---|---|---|---|---|
| jackplus_abs | 28/31 | 90.3 | [74.2, 98.0] | 11.81 | 3.35 | 1.68 | CO2, N2O, HCOOH |
| jackplus_norm | 28/31 | 90.3 | [74.2, 98.0] | 15.14 | 4.30 | 2.15 | BH3, C2H2, N2O |
| lomo_abs_naive | 28/31 | 90.3 | [74.2, 98.0] | 11.46 | 3.25 | 1.63 | CO2, N2O, HCOOH |

## Reactions (1353 enumerated balanced reactions, <=2 species per side, coefficients 1..3; LOMO errors)

Molecule-disjoint split: cal reactions have every species in a random 15-molecule half, test reactions every species in the other 16.

| method | splits | coverage mean % | sd over splits | 5-95% of split coverage | median full width mEh | MAE mEh | width/MAE | mean #cal / #test rxns |
|---|---|---|---|---|---|---|---|---|
| abs | 497 | 86.1 | 15.2 | [56.7, 100.0] | 42.96 | 9.23 | 4.66 | 64 / 87 |
| norm | 497 | 85.7 | 15.8 | [53.4, 100.0] | 33.60 | 9.23 | 3.64 | 64 / 87 |

## The 11 documented reactions (LOMO predictions)

LOMO reaction MAE 2.62 mEh (raw DZ 6.02).

| method | covered | 95% CP CI | median full width mEh | width/MAE |
|---|---|---|---|---|
| leave-one-reaction-out split conformal (n=10 -> max) | 10/11 | [59, 100] | 23.12 | 8.83 |
| propagated molecule half-widths (sum |nu| q_mol) | 11/11 | [72, 100] | 34.38 | 13.13 |

## Reading the tables

**Molecule level (main experiment).** Coverage of every conformal variant is 89.2-90.1%, inside 88-92%, as the theorem says. Honest CIs:
pooled Clopper-Pearson (e.g. `abs` [88.8, 90.7]) treats 4000 test draws as independent, but they are 31 molecules re-used across splits, so
it is optimistic; the molecule-cluster bootstrap ([81.1, 96.1]) is the defensible one. The naive in-sample Gaussian interval under-covers
(87.2%), which is the reason to use conformal at all. Plain `abs` is already about as sharp as anything: `norm`, `rel`, `npair`, `cqr` do
*not* help (4.7-5.5x MAE) because the model's error is not proportional to the size of its own correction or to molecule size in
distribution; it is molecule-specific (multiple-bond/lone-pair pair classes the 27-parameter form cannot express). The intersection with
E <= E_DZ shortens only 4% of `abs` intervals (it matters for small corrections and for the global-scale baseline, 8%), a negligible gain.
Conformal intervals around the weaker B1 baseline (global scaling) are 3.9x wider (65.6 vs 16.8 mEh), so the interval width is an honest
read-out of model quality, which is what one wants from it.

**Marginal is not conditional.** Per-molecule coverage under `norm` (n of times covered when in the test set): BH3 0%, N2O 30%, C2H2 50%, CO2 68%,
N2H4 80%, C2H4 84%, while 22 molecules sit at >= 97%. The split-to-split sd of the 8-molecule coverage is 13.9 points (binomial-only 10.6; the
rest is the Beta spread of the calibration quantile at n_cal = 9). The 90% is a promise about a *random* molecule, and the hard ones are
exactly the ones one most wants an interval for.

**Pair level.** Pooled pair coverage is also ~89.7% for all four variants, but it is not a molecule-level guarantee: 21-23% of test molecules have
< 80% pair coverage (an iid-pair reference would give almost none: binomial sd of coverage for ~20 pairs is 6.7 points; observed per-molecule sd 12.8),
i.e. pairs within a molecule fail together. Aggregating pair intervals to a molecule: summing half-widths is valid (98-99.9% coverage) but 36-58 mEh
wide (10-16x MAE); root-sum-square assuming independent pairs is 4-5x narrower and covers only 68-89%. So errors are positively correlated within a molecule,
and calibrating on the molecule total directly (16.8 mEh) is the right unit. `norm` fixes the worst pair-level clustering (molecules below 50% coverage: 0.1% vs 2.8%)
but is 1.7x wider.

**Jackknife+ with ~30 calibration molecules.** 28/31 covered (90.3%, CP CI [74, 98] — only 31 test molecules), uncovered CO2, N2O, HCOOH
(the doubly-multiple-bonded molecules pair-cbs already flagged). Median full width 11.8 mEh = 3.35x MAE, half-width 1.68x MAE: with a large
enough calibration set (n=30 rather than 9, where the max of 9 draws costs roughly 40% extra width, comparing different methods) the *half-width* GO reading is met on the point
estimate, but the evidence is 28/31 molecules and the CI on coverage is wide.

**Reactions.** Median interval full width is 3.6-4.7x the MAE of the enumerated reactions (coverage 86%, split-to-split sd 15 points; many
enumerated reactions are non-isodesmic and large-error, MAE 9.2 mEh, vs 2.6 for the documented 11). For the documented 11, leave-one-reaction-out gives
10/11 covered (CP CI [59, 100]) at 23.1 mEh (8.8x MAE; with n = 10 it is simply the maximum error of the other reactions); propagating molecule intervals covers 11/11
but at 13x MAE. The reaction MAE (2.6 mEh) is much smaller than a molecule's (3.5) because errors cancel, but a *guarantee* does
not inherit the cancellation, and with 11 reactions sharing H2/CO/CH3OH there is no exchangeable reaction sample to calibrate on. **Reaction criterion fails both
on coverage reliability and on width.**

**Shift.**  See the shift table. Failure modes are different per scenario and *not* what the per-molecule averages suggest:
* `size`: coverage of plain `abs` drops from 89.7% (ID) to **31%** on the 7 largest molecules (CO2, N2O, HCOOH, CH2CO, CH3OCH3 are covered 0-9% of the time), because error grows with size and the
  calibration molecules are smaller. Normalizing by an extensive scale restores most of it: `npair` 85.8% (CI [70.9, 98.2]) at 5.2x MAE; `rel` 71%, `norm` 66%, `cqr` 48%.
  So a size-aware score is a necessary ingredient, but even it is below 88%.
* `element` (Li/B/F): `abs` coverage is fine (92%) only because those molecules are *small* with small absolute errors, while every size/difficulty-adaptive score
  *breaks* (`norm` 76%, `rel` 65%, `npair` 62%): they shrink intervals for small molecules, but the unseen elements make the relative error large. F2 is covered only 73%. This is the
  expected failure of covariate-shift exchangeability and it is score-dependent.
* `unsat`: calibrated only on saturated molecules (9 train / 9 cal), `abs` covers 81.6% of the multiple-bond molecules, with CO2 4% and N2O 0%; `npair`/`rel` over-cover (94-95%) at 5.5-6.1x MAE.
No scenario gives 88-92% with width <= 2x MAE. A weighted-conformal (covariate-shift) correction was not attempted: with 6-13 shifted molecules there is nothing to estimate a density ratio from.

## Success criteria

| criterion | result | status |
|---|---|---|
| 90% molecule-energy intervals cover 88-92% out of sample | 89.2-90.1% (all variants, 500 splits, n_cal=9); jackknife+ 28/31 | PASS (marginal) |
| ... median width <= 2x MAE, half-width reading | 2.33x (`abs`), 2.37 (`norm`), 2.46-2.75 others (n_cal=9); 1.68x (jackknife+, n=30) | FAIL at n_cal=9, met by jackknife+ point estimate |
| ... median width <= 2x MAE, literal full-width reading | 4.66x (`abs`), 3.35x (jackknife+) | FAIL (essentially unattainable) |
| reaction energies cover 88-92% | enumerated 86.1% (sd 15 pts over splits); documented 10/11 (LORO) | FAIL / inconclusive |
| ... width <= 2x MAE | 3.6-4.7x (enumerated), 8.8x (documented, LORO), 13x (propagated) | FAIL |
| conformal (not naive) needed | naive 87.2% (and at least one molecule never covered) vs conformal 89.8% | confirmed |
| coverage under chemical-space shift | size 31%, element 62-92% by score, unsat 82-95% | degrades; no score is reliable |
| physical one-sided bound | valid on 702/702 pairs, 31/31 molecules; clips 4% of intervals; gain negligible | PASS (empirical) |

## Novelty position (search done 2026-12-03; verified = I read the search-hit snippet only, NOT the papers)

* Conformal prediction with machine-learned interatomic potentials exists: e.g. "Flexible Uncertainty Calibration for Machine-Learned Interatomic Potentials"
  ([arXiv:2510.00721](https://arxiv.org/abs/2510.00721), environment-dependent quantile, marginal coverage), "Adaptive Conformal Prediction for Quantum Machine Learning"
  ([arXiv:2511.18225](https://arxiv.org/html/2511.18225v2); the search result title is about quantum-computing hardware, probably not chemistry), and a
  multitask atomistic paper combining conformal methods with delta-learning and propagation of sets
  ([arXiv:2609.31384](https://arxiv.org/html/2609.31384v1), "Multivariate conformal uncertainty propagation in multitask atomistic simulation: Successes and pitfalls";
  by its title/snippet it already discusses conformal propagation, conservativeness and delta-learning, which is close to my reaction-by-propagation result).
  A 2026 paper on risk-controlled DFT selection ([arXiv:2610.19630](https://arxiv.org/pdf/2610.19630)) is reported to say its guarantee needs only exchangeability across molecule identities (same point I make).
* I found **no** hit on conformal intervals for basis-set-incompleteness corrections / CBS-limit MP2 correlation energies, or on intersecting conformal intervals with
  a physical one-sided bound of a delta-learned correction, in two searches. This is *absence of search hits, not a literature review*; I did not read the above papers and may be
  missing work. Under that caveat the application (BSIE correction, E_CBS <= E_DZ truncation, molecule-level vs pair-level exchangeability study) looks unpublished, but the
  *method* (split conformal, CQR, Mondrian, jackknife+, normalized scores) is standard and nothing here is a new conformal technique. Moonshot #17's own objection (statistics, not new physics) stands.

## Honest caveats

* 31 molecules is tiny: n_cal=9 leaves a 90% guarantee that rides on the largest of 9 scores; 500 "random splits" are re-draws of the same 31 molecules, so effective sample sizes
  for coverage CIs are ~31, not 4000 (hence the molecule bootstrap). The chemical space is H, Li-F closed-shell near-equilibrium; geometries unoptimized (see pair-cbs).
* The labels are a TQ X^-3 extrapolation: the intervals are for *that* target (the CBS label), not for the true complete-basis limit; the label's own error (~1-3 mEh per molecule) is inside the residuals.
* Features/hyperparameters of the pair-cbs model were selected with a leak noted in its README; all 31 molecules were used for that exploration. Here the model is re-trained per split from the same code, so the leak is inherited.
* Only the valence (frozen-core) energy is treated; core pairs have no meaningful CBS target (see pair-cbs).
* CQR here uses a single feature and in-sample training residuals for the quantile model; a better quantile model on a larger set could narrow it. `norm`/`rel`/`npair` are only three hand-picked difficulty scores.
* Shift scenarios are crude partitions of the same 31 molecules, with 9-12 training molecules; ID MAE inside them is a different model quality from the main experiment.

## What productizing in Rust would take

Nothing conformal needs ferric internals: it is a post-processing of (molecule total error) scores. Ship (1) a calibration file of per-molecule signed scores from the training/calibration molecules together
with the |predicted correction|, size and n_pairs they were computed with; (2) the quantile rule (`ceil((n+1)(1-alpha))`-th score, jackknife+ if leave-two-out models are stored) and truncation at E_DZ; (3) a refusal /
widening policy when a molecule's size or element set lies outside the calibration molecules' range (the shift experiments show the plain interval silently stops being valid: `npair`-normalization or
inflating by the size ratio is the minimum). It only makes sense after the correction itself is trained on >= 200 molecules including second row; with <= 31 molecules the interval is dominated by finite-sample
effects. The reaction-energy interval should be computed from the *full* error covariance of the species (not a sum of half-widths), which needs a calibration set of actual reaction energies.

## Reproduce

```
source /home/user/ferric-ml/env.sh; export OPENBLAS_NUM_THREADS=1
cd reference/ml/conformal
python run_fits.py all        # ~5 min on 2 procs: results/fits_{main,shift,jack}.pkl (git-ignored, 100 MB); labels from ../pair-cbs/results/cache
python analyze_main.py        # results/main.json, tables_main.md
python analyze_shift.py       # results/shift.json, tables_shift.md
python analyze_jack.py        # results/jack.json, tables_jack.md  (jackknife+ and reactions)
```
Files: `base.py` (loads pair-cbs, `predict`), `cp_lib.py` (conformal quantile, quantile regression, CIs), `mol_level.py` (molecule- and pair-level interval
construction, one-sided clip), `run_fits.py`, `analyze_*.py`.
