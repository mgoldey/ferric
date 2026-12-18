# Stochastic (T) with a learned control variate (moonshot #3): prototype

Status: research prototype, numpy only, nothing in `crates/` changed. Verdict: **PARTIAL** (details first, evidence below).

## Verdict

| question in the brief | answer |
|---|---|
| Is the estimator unbiased, with honest intervals? | **Yes** for every estimator below (cross-fitted: a control variate is never fit on a draw it corrects). Across all 544 (system, budget, estimator) cells the bias/sigma is distributed like noise (mean +0.03, 27 cells beyond 2 sigma = 5.1%, 2 beyond 3 sigma = 0.4%, max 3.2); the *same* control variate fit in-sample is biased (-0.098 +- 0.015 mEh, 6.7 sigma, (H2O)3, `results/negcontrol_3.log`), which is the size of the 0.1 mEh target. Empirical coverage of the nominal 95% Student-t interval over R = 200-300 repeats averages 0.93-0.95 for the estimators without a model and 0.91 (individual cells 0.78-0.97) for the learned-CV ones; the CV coverage improves with size (pooled over a system's CV cells: 0.87 / 0.88 / 0.92 / 0.93 / 0.94 for (H2O)1 / 2 / 3 / 4 / 5), i.e. it reaches the 93-97% band only from (H2O)4, see "Calibration". |
| Learned CV >= 10x variance cut beyond the best importance sampling alone? | **No.** Over the best a-priori-only baseline (`semi IS[tv]`; semistochastic, truncated-virtual importance function, no model) the cut of `semi IS[tv]+krr(cheap+tv)` is 0.3-2.0x on (H2O)3 (two geometries, 5-50% budgets), 1.7-6.6x on (H2O)4 (two geometries) and 4.3-6.2x on (H2O)5 (one geometry, 5-30%); the largest cut of any CV estimator over the best baseline at the same budget is 2.2x / 6.8x / 6.7x for (H2O)3 / (H2O)4 / (H2O)5. It *rises with size* but never reaches the brief's GO line (>=10x) and sits on the wrong side of the NO-GO line (<3x) on both (H2O)3 geometries and one (H2O)4 geometry. Over importance sampling with the pair-energy proxy only (the brief's "MP2-like proxy"), `IS[mp2]+krr(cheap)` (no truncated-virtual information at all) is 4-45x better at budgets of 10-50% on (H2O)3-5, and with the truncated-virtual feature up to ~134x. |
| 0.1 mEh at 95% CI with <= 10% of the triples on the largest system? | **No for 0.1 mEh, close for 0.3 mEh.** About 26% of the triples are needed for 0.1 mEh on (H2O)5 by the learned-CV estimators (22-37% across the (H2O)3-5 geometries), versus 27-47% (not reached within 30% on (H2O)5) for the best estimator without a learned model. 0.3 mEh needs about 10% on (H2O)5, 11-14% on (H2O)4, 14-21% on (H2O)3 for the learned-CV estimators, 14-27% (H2O)4 and 22% (H2O)5 for the best no-model estimator (`semi IS[tv]`). The fraction does fall with size for the CV estimators (table below), slowly. |
| Fraction falls from monomer to larger clusters? | Yes, for the learned-CV estimators and more slowly for the baselines. Fraction of the triples for a mean 95% half-width of 0.3 mEh, best CV estimator (`semi IS[tv]+krr(cheap+tv)`): 0.38 on (H2O)2, 0.17-0.21 on (H2O)3, 0.11-0.14 on (H2O)4, 0.10 on (H2O)5; the no-model `semi IS[tv]`: 0.32, 0.20-0.25, 0.14-0.27, 0.22. For 0.1 mEh the CV estimators need 0.31-0.37 ((H2O)3), 0.22-0.32 ((H2O)4), 0.26 ((H2O)5); (H2O)2 does not reach it within 50%. Geometry-to-geometry spread is as large as the size trend. |

What *did* work, and is not ML: **a truncated-virtual evaluation of e_ijk as the importance function** (virtual window of ceil(nv/4) orbitals per triple, 0.03-0.14 of the cost of a full e_ijk per triple, falling with size) cuts the variance of plain importance sampling by 5-10x relative to the pair-energy proxy for (H2O)2-5 (1.9x on the monomer), and a semistochastic split on top of it is the strongest estimator that has no learned model. The learned control variate then adds up to ~7x on top of that (0.3-6.6x depending on size, geometry and budget, see above). Whether the truncated-virtual proxy is new relative to Damour-Gallo-Scemama (2024) is **not** checked here (see Novelty).

Net: the statistical machinery (cross-fitted CV + coverage-checked interval) is sound and cheap, but on water clusters up to 5 monomers (120 basis functions, 20 active occupieds) the learned part is a 0.3-7x (typically 1-6x for (H2O)4-5) refinement of a good importance function, not a 100x method. Recommended next step is the multilevel variant (a second, larger truncation as the CV on a subsample), not a bigger regressor; see "What would change the verdict".

## What is in this directory

| file | role |
|---|---|
| `stt_core.py` | numpy closed-shell CCSD on ferric's own SCF reference and RI integrals (`run_ccsd` does not expose t1/t2, see `ferric.pyi` `CcResult`), plus the per-triple (T) kernel `Triples.e_ijk`, with an optional truncated virtual window |
| `geom.py` | seeded (H2O)n cluster generator (random orientations, O-O 2.7-3.0 A, not optimized) |
| `prep.py` | per system: CCSD, **every** unique-triple e_ijk (the exact population), truncated-virtual evaluations, cheap features, and the oracle check against `ferric.run_ccsd_t` |
| `stt_est.py` | the estimators: uniform / importance sampling / semistochastic / cross-fitted ridge and ridge+kernel-ridge control variates / adaptive two-stage / Poisson (exploratory) |
| `study2.py` | the study: R repeats per (estimator, budget), budgets matched at equal expected number of *distinct* evaluated triples |
| `report.py`, `summary.py`, `headline.py` | tables from `results/study_*.json` |
| `negcontrol.py` | in-sample vs cross-fit bias demonstration |
| `study.py`, `results/poisson/` | exploratory Poisson/Horvitz-Thompson family (superseded, see "Negative results") |
| `results/` | all raw numbers (JSON) and logs behind every table here |

## Method

### The sum and the oracle

Closed shell, RHF/RI-CCSD amplitudes t1 (i,a), t2 (i,j,a,b) in canonical orbitals, frozen O 1s. With
W^{ijk}_{abc} = P_{ia,jb,kc} [ sum_d (bd|ai) t_kj^{cd} - sum_l (ck|jl) t_il^{ab} ] and
V = W + t_i^a (jb|kc) + t_j^b (ia|kc) + t_k^c (ia|jb),

E_(T) = sum over ordered (i,j,k), (a,b,c) of (4 W_abc + W_bca + W_cab)(V_abc - V_cba) / (3 D_ijk^abc).

The summand is not permutation symmetric in (ijk), so `e_ijk` is defined as the average over the six orderings (W and V of a permuted triple are axis permutations of the same arrays, so this costs one W build), and E_(T) = sum over unique i<=j<=k of m_ijk e_ijk with multiplicity m = 6, 3, 1. **e_iii = 0 exactly by symmetry** (asserted |e_iii| < 1e-20 by the loader, ~1e-36 observed), so those triples are dropped from the population: N = C(n_occ+2, 3) - n_occ.

Oracle (all numbers from `results/logs/oracle_<n>.log`, ferric `run_ccsd_t`, cc-pVDZ / cc-pVDZ-RI, frozen_core = n):

| system | n_occ(active) | n_virt | basis fns | unique triples | max abs CCSD diff | abs (T) diff | needs <1e-8 |
|---|---|---|---|---|---|---|---|
| (H2O)1 | 4 | 19 | 24 | 20 | 2.6e-12 | 3.1e-11 | ok |
| (H2O)2 | 8 | 38 | 48 | 120 | 5.7e-10 | 2.3e-12 | ok |
| (H2O)3 | 12 | 57 | 72 | 364 | 3.2e-09 | 7.4e-11 | ok |
| (H2O)3 geom 2 | 12 | 57 | 72 | 364 | 5.3e-13 | 7.6e-12 | ok |
| (H2O)4 | 16 | 76 | 96 | 816 | 1.2e-11 | 1.3e-11 | ok |
| (H2O)4 geom 2 | 16 | 76 | 96 | 816 | 1.7e-11 | 1.3e-11 | ok |
| (H2O)5 | 20 | 95 | 120 | 1540 | 2.5e-11 | 1.9e-11 | ok |

The CCSD is a plain Jacobi+DIIS iteration of the closed-shell equations with ferric's orbitals (`run_ccsd(save_reference=...)` file) and the same RI factor (`AoIntegrals.df_mo` with the `-ri` auxiliary set), converged to 1e-11 in t. The (T) kernel is evaluated per triple with the formula above, so E_(T) is the sum of the cached e_ijk and equals ferric's number to 1e-11: the per-triple decomposition is exact, not an approximation. All "truth" in the study is this cached population, so every estimate is scored against the exact (T).

### Why sample canonical triples

Sampling is over triples of **canonical** occupied orbitals. (T) with non-canonical (localized) occupieds is not a sum of independent triple terms: the denominators couple triples through the off-diagonal occupied Fock matrix, so a localized-triple sum would need either an iterative treatment or a semicanonical block rotation, and its "oracle" would no longer be `run_ccsd_t`. Canonical triples keep the oracle exact and the estimator a plain finite sum. The price is that canonical orbitals are delocalized, so the sum is less sparse than a local-triples sum (pessimistic for the method). Localization is still used where it is free of consequence: Boys-localized occupieds (ferric `boys_localize`) give each canonical orbital a population-weighted centroid, and the population-weighted pair distances are one of the *features* of the control variate (they never enter the estimator, so they cannot bias it).

### Estimators (all unbiased; y_t = m_t e_t, E = sum_t y_t)

* **uniform / IS**: M iid draws with p_t = 0.9 q_t / sum(q) + 0.1 / N (defensive mixture), E_hat = mean(y_m / p_m), se = sd/sqrt(M), 95% Student-t(M-1) interval. Proxies fixed *before* sampling: `mp2` q = m (|e_ij e_ik e_jk|)^(1/3) from the converged CCSD pair energies (the cheap proxy the brief names; it uses CCSD rather than MP2 amplitudes, which are free here); `tv` q = m |e_ijk(truncated)| with the window of k = ceil(nv/4) virtuals (the k virtuals of largest weight, chosen per triple by the summed squared t2 rows/columns of its three pairs plus t1^2; the sums over d and l stay full). A second window, k = ceil(nv/8), is a second feature only.
* **semi** (semistochastic): triples with M_s p_t >= 1 (iterated, M_s = M - |D|) are evaluated exactly (set D depends on q only) and the remainder is sampled as above. Total evaluations ~ M. This is the stratified split of the brief with a deterministic stratum.
* **+ CV, cross-fitted** (K = 5): the M draws are randomly split into 5 folds; g_(-k) is fit on the distinct draws *outside* fold k and applied to fold k: u_m = sum_t g_(-k)[t] + (y_m - g_(-k)[m]) / p_m, E_hat = mean u. For a fixed draw m, conditional on the other folds g_(-k) is fixed and E[u_m] = sum_t y_t, hence E[E_hat] = E for **any** model and any features (the fit never sees the draw it corrects). The standard error is sd(u)/sqrt(M), i.e. it includes the fluctuation of sum g between folds. Models predict log|e| (ridge with leave-one-out lambda; "krr" adds an RBF kernel ridge fit on the ridge residual with leave-one-out (length scale, lambda)); g_t = m_t * (-exp(prediction)), prediction clipped to the training range +-1.5.
* Features (all symmetric functions of the triple, standardized with population statistics, no use of e): `cheap` (15) = sorted log|pair energy| (3), sorted log||tau_pair|| (3), sorted log (ij|ij) (3), sorted population-weighted Boys pair distances (3), e_i+e_j+e_k, log|eps_ii+eps_jj+eps_kk|, log sum||t1||; `tv` (17) = cheap + log|e_tv(k=nv/8)|, log|e_tv(k=nv/4)|; `tv2` = the last two.
* Notation in tables: `X+lin(F)` ridge, `X+krr(F)` ridge+kernel ridge, F in {cheap, cheap+tv, tv-only}; X = importance function; `semi` prefix = deterministic stratum.

### Cost accounting

Budgets are compared at equal **expected number of distinct full e_ijk evaluations** (the draw count M is calibrated analytically so duplicates, which are evaluated once, do not flatter or penalize a design). Anything that uses the truncated-virtual evaluations pays them for *all* N triples, measured per system in units of one full e_ijk (`c_tv`, wall time, numpy, single thread): 0.27 ((H2O)2), 0.11 and 0.12 ((H2O)3, two geometries), 0.054 and 0.059 ((H2O)4), 0.048 ((H2O)5); (H2O)1 is 1.5, i.e. the feature costs more than it saves there. Timings were taken on a machine at load ~20, so absolute seconds are noisy; the ratios are per-triple within one process. Tables say whether that cost is included.

## Results

All numbers: 17 estimators x 5 budgets (5, 10, 20, 30, 50% of the triples), R = 300 repeats; (H2O)5: R = 200 and budgets 5-30%; (H2O)4 geometry 2: budgets 10-30%; `results/study_<system>.json`, regenerated by the commands at the end. "var ratio" = ratio of empirical variances (sd^2 over R repeats); with R = 300 and heavy tails treat ratios within ~1.3x as equal.

### Scaling of the learned-CV gain (variance ratio, same expected number of evaluations)

| system | N | c_tv | budget | var(semi IS[tv]) / var(IS[tv]+krr) | var(semi IS[tv]) / var(semi IS[tv]+krr) | var(IS[mp2]) / var(IS[mp2]+krr(cheap)) | var(best baseline) / var(best CV) | pooled coverage of the 95% t-CI, all CV estimators |
|---|---|---|---|---|---|---|---|---|
| (H2O)2 | 112 | 0.267 | 5% | 0.0 | 0.0 | 0.8 | 0.2 (IS[tv] / semi IS[mp2]+lin(cheap+tv)) | 0.859 |
| (H2O)2 | 112 | 0.267 | 10% | 0.0 | 0.1 | 0.9 | 0.4 (IS[tv] / semi IS[tv]+lin(tv2)) | 0.876 |
| (H2O)2 | 112 | 0.267 | 20% | 0.3 | 0.2 | 2.3 | 0.8 (semi IS[tv] / semi IS[tv]+lin(tv2)) | 0.884 |
| (H2O)2 | 112 | 0.267 | 30% | 0.6 | 0.2 | 3.5 | 0.8 (semi IS[tv] / semi IS[tv]+lin(tv2)) | 0.900 |
| (H2O)2 | 112 | 0.267 | 50% | 0.8 | 0.4 | 8.5 | 0.8 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.900 |
| (H2O)3 | 352 | 0.108 | 5% | 0.5 | 0.7 | 0.5 | 1.0 (IS[tv] / semi IS[tv]+lin(tv2)) | 0.897 |
| (H2O)3 | 352 | 0.108 | 10% | 1.0 | 1.1 | 4.4 | 1.4 (semi IS[tv] / IS[tv]+lin(cheap+tv)) | 0.909 |
| (H2O)3 | 352 | 0.108 | 20% | 2.0 | 1.6 | 9.6 | 2.0 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.935 |
| (H2O)3 | 352 | 0.108 | 30% | 1.7 | 1.6 | 11.7 | 1.7 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.940 |
| (H2O)3 | 352 | 0.108 | 50% | 0.5 | 2.0 | 23.7 | 2.2 (semi IS[tv] / semi IS[tv]+lin(cheap+tv)) | 0.938 |
| (H2O)3_s2 | 352 | 0.120 | 5% | 0.0 | 0.3 | 1.2 | 1.1 (IS[tv] / IS[tv]+lin(tv2)) | 0.891 |
| (H2O)3_s2 | 352 | 0.120 | 10% | 1.6 | 0.4 | 4.2 | 1.6 (semi IS[tv] / IS[tv]+lin(cheap+tv)) | 0.903 |
| (H2O)3_s2 | 352 | 0.120 | 20% | 2.0 | 1.2 | 8.9 | 2.0 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.927 |
| (H2O)3_s2 | 352 | 0.120 | 30% | 1.4 | 1.3 | 15.4 | 1.4 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.934 |
| (H2O)3_s2 | 352 | 0.120 | 50% | 0.4 | 0.9 | 44.9 | 1.1 (semi IS[tv] / semi IS[tv]+lin(cheap+tv)) | 0.930 |
| (H2O)4 | 800 | 0.054 | 5% | 4.3 | 2.9 | 3.2 | 4.3 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.917 |
| (H2O)4 | 800 | 0.054 | 10% | 6.7 | 5.4 | 7.2 | 6.7 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.924 |
| (H2O)4 | 800 | 0.054 | 20% | 6.8 | 6.6 | 10.0 | 6.8 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.931 |
| (H2O)4 | 800 | 0.054 | 30% | 4.9 | 4.4 | 16.1 | 4.9 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.936 |
| (H2O)4 | 800 | 0.054 | 50% | 2.9 | 4.1 | 38.4 | 4.1 (semi IS[tv] / semi IS[tv]+krr(cheap+tv)) | 0.943 |
| (H2O)4_s2 | 800 | 0.059 | 10% | 2.7 | 1.7 | 9.5 | 2.7 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.927 |
| (H2O)4_s2 | 800 | 0.059 | 20% | 1.1 | 1.9 | 15.2 | 1.9 (semi IS[tv] / semi IS[tv]+krr(cheap+tv)) | 0.930 |
| (H2O)4_s2 | 800 | 0.059 | 30% | 0.6 | 1.9 | 20.9 | 2.1 (semi IS[tv] / semi IS[tv]+lin(cheap+tv)) | 0.939 |
| (H2O)5 | 1520 | 0.048 | 5% | 4.9 | 4.5 | 4.1 | 5.0 (semi IS[tv] / IS[tv]+lin(cheap+tv)) | 0.923 |
| (H2O)5 | 1520 | 0.048 | 10% | 6.7 | 6.2 | 5.5 | 6.7 (semi IS[tv] / IS[tv]+krr(cheap+tv)) | 0.940 |
| (H2O)5 | 1520 | 0.048 | 20% | 3.5 | 5.0 | 11.3 | 5.0 (semi IS[tv] / semi IS[tv]+krr(cheap+tv)) | 0.940 |
| (H2O)5 | 1520 | 0.048 | 30% | 2.4 | 4.3 | 19.3 | 4.3 (semi IS[tv] / semi IS[tv]+krr(cheap+tv)) | 0.943 |

The gain of the CV over `semi IS[tv]` grows with cluster size and is geometry dependent (the two (H2O)4 geometries differ by 2-3x, the two (H2O)3 geometries agree). It is *not* 10x anywhere. Against the pair-energy-proxy importance sampling alone, `IS[mp2]+krr(cheap)` (no truncated-virtual feature at all) is 4-134x better on (H2O)3-5.

### Accuracy at 20% of the triples: rmse / mean 95% half-width / coverage (mEh / mEh / -)

| estimator | (H2O)3, N=352 | (H2O)3 geom 2, N=352 | (H2O)4, N=800 | (H2O)4 geom 2, N=800 | (H2O)5, N=1520 |
|---|---|---|---|---|---|
| uniform | 2.119 / 4.164 / 0.91 | 2.452 / 4.805 / 0.91 | 2.087 / 4.000 / 0.92 | 2.967 / 5.690 / 0.92 | 2.520 / 4.859 / 0.96 |
| IS[mp2] | 0.881 / 1.816 / 0.96 | 0.926 / 1.774 / 0.93 | 0.853 / 1.736 / 0.96 | 0.862 / 1.655 / 0.95 | 0.866 / 1.648 / 0.94 |
| IS[tv] | 0.264 / 0.586 / 0.98 | 0.224 / 0.484 / 0.97 | 0.367 / 0.715 / 0.94 | 0.216 / 0.430 / 0.96 | 0.298 / 0.605 / 0.95 |
| semi IS[tv] | 0.208 / 0.409 / 0.95 | 0.149 / 0.289 / 0.94 | 0.272 / 0.506 / 0.92 | 0.084 / 0.168 / 0.95 | 0.168 / 0.354 / 0.96 |
| IS[mp2]+krr(cheap) | 0.284 / 0.585 / 0.97 | 0.309 / 0.541 / 0.93 | 0.269 / 0.463 / 0.90 | 0.222 / 0.413 / 0.94 | 0.258 / 0.409 / 0.87 |
| IS[tv]+krr(cheap+tv) | 0.145 / 0.280 / 0.94 | 0.108 / 0.190 / 0.91 | 0.104 / 0.184 / 0.91 | 0.081 / 0.161 / 0.94 | 0.090 / 0.161 / 0.93 |
| semi IS[tv]+lin(cheap+tv) | 0.179 / 0.305 / 0.91 | 0.144 / 0.237 / 0.88 | 0.123 / 0.233 / 0.93 | 0.074 / 0.125 / 0.87 | 0.079 / 0.155 / 0.96 |
| semi IS[tv]+krr(cheap+tv) | 0.164 / 0.308 / 0.92 | 0.137 / 0.240 / 0.91 | 0.106 / 0.197 / 0.93 | 0.062 / 0.119 / 0.92 | 0.075 / 0.145 / 0.95 |

### Fraction of all triples needed for the mean 95% half-width to reach a target (distinct evaluations / N; log-log interpolation between grid points, ">x" = not reached at the largest grid budget x)

0.1 mEh:

| estimator | (H2O)3 (N=352) | (H2O)3_s2 (N=352) | (H2O)4 (N=800) | (H2O)4_s2 (N=800) | (H2O)5 (N=1520) |
|---|---|---|---|---|---|
| uniform | >0.50 | >0.50 | >0.50 | >0.30 | >0.30 |
| IS[mp2] | >0.50 | >0.50 | >0.50 | >0.30 | >0.30 |
| IS[tv] | >0.50 | >0.50 | >0.50 | >0.30 | >0.30 |
| semi IS[tv] | 0.430 | 0.330 | 0.472 | 0.269 | >0.30 |
| IS[mp2]+krr(cheap) | >0.50 | >0.50 | >0.50 | >0.30 | >0.30 |
| IS[tv]+krr(cheap+tv) | 0.465 | 0.321 | 0.326 | >0.30 | >0.30 |
| semi IS[tv]+lin(cheap+tv) | 0.369 | 0.314 | 0.347 | 0.225 | 0.273 |
| semi IS[tv]+krr(cheap+tv) | 0.367 | 0.311 | 0.322 | 0.221 | 0.258 |

0.3 mEh:

| estimator | (H2O)2 (N=112) | (H2O)3 (N=352) | (H2O)3_s2 (N=352) | (H2O)4 (N=800) | (H2O)4_s2 (N=800) | (H2O)5 (N=1520) |
|---|---|---|---|---|---|---|
| uniform | >0.50 | >0.50 | >0.50 | >0.50 | >0.30 | >0.30 |
| IS[mp2] | >0.50 | >0.50 | >0.50 | >0.50 | >0.30 | >0.30 |
| IS[tv] | >0.50 | 0.414 | 0.329 | >0.50 | 0.293 | >0.30 |
| semi IS[tv] | 0.317 | 0.249 | 0.196 | 0.271 | 0.140 | 0.220 |
| IS[mp2]+krr(cheap) | 0.460 | 0.348 | 0.304 | 0.285 | 0.270 | 0.265 |
| IS[tv]+krr(cheap+tv) | 0.325 | 0.189 | 0.144 | 0.129 | 0.110 | 0.101 |
| semi IS[tv]+lin(cheap+tv) | 0.385 | 0.205 | 0.173 | 0.153 | 0.116 | 0.104 |
| semi IS[tv]+krr(cheap+tv) | 0.384 | 0.206 | 0.174 | 0.137 | 0.114 | 0.103 |

With the truncated-virtual evaluations charged at c_tv x N (adds 0.05 to the fractions of every tv-using estimator at (H2O)5, 0.11 at (H2O)3) the 0.3 mEh fractions for the best CV become 0.15 on (H2O)5 (see `results/report_need.md`).

### Calibration

Pooled over every budget and estimator of a system, mean empirical coverage of the nominal 95% t-interval (R = 200-300):

| system | estimators without a learned model | learned-CV estimators |
|---|---|---|
| (H2O)1 (N=16) | 0.945 | 0.874 |
| (H2O)2 (N=112) | 0.934 | 0.884 |
| (H2O)3 (N=352), geom 1 / 2 | 0.939 / 0.936 | 0.924 / 0.917 |
| (H2O)4 (N=800), geom 1 / 2 | 0.934 / 0.946 | 0.930 / 0.932 |
| (H2O)5 (N=1520) | 0.942 | 0.937 |

Binomial noise on a single cell is +-0.014 (R = 300) / +-0.017 (R = 200). The CV intervals are anti-conservative when the fit sees few points (small systems, small budgets) because the studentized statistic is heavy-tailed; they are about right once the training folds hold >~100 distinct draws. The per-cell numbers are in `results/study_*.json` (`cov_z`, `cov_t`); no recalibration (bootstrap, conformal) was attempted.

### Negative results and checks

* **In-sample fitting is biased.** `negcontrol.py`: the same ridge/KRR control variate fit on the draws it corrects, (H2O)3, M = 47 of 352 triples, R = 500: bias -0.098 +- 0.015 mEh (-6.7 sigma) for ridge and -0.095 +- 0.015 mEh (-6.4 sigma) for ridge+KRR; with 5-fold cross-fitting -0.013 +- 0.015 and +0.007 +- 0.018 mEh. On (H2O)4 (M = 117 of 800) the in-sample bias is only -1.4 sigma (the fit is less saturated), so the failure is real but size-dependent; cross-fitting is not optional at the sample sizes that matter.
* **Poisson (independent-inclusion) Horvitz-Thompson sampling is a bad fit for importance sampling here.** Variable sample size leaves the estimator uncentred: with a near-proportional proxy its variance does not go to zero, and it was 1.3-8x worse in variance than with-replacement sampling at similar or lower evaluation counts (`results/poisson/`, `study.py`, kept as exploratory; its CV gains versus Poisson IS (~4x) are mostly the centring effect and should not be read as the CV's gain).
* **Overfitting the feature set to one population.** The feature sets and K = 5 were chosen while looking at (H2O)2/(H2O)3 (seed 1). Held-out: (H2O)3 geometry 2, (H2O)4 both geometries, (H2O)5. The ridge with all 17 features is the most robust CV; the 2-feature `tv2` ridge is worse at larger N.
* One (H2O)5 triple has a positive e_ijk (+1.4e-11 Eh); the log-|e| models treat it as |e| (a sign mismatch on a 1e-11 term; unbiasedness is unaffected).

## Novelty position

Read against `/home/user/ferric-ml/moonshot-litcheck.md` (2026-12-03; items marked [V] there were verified through the arXiv API/Crossref by that check, nothing was re-verified here):

* Stochastic (T) with importance sampling and semistochastic buckets, an anytime unbiased estimate, ~0.5 mEh at ~10% of the cost: **Damour, Gallo, Scemama, arXiv:2405.16962 (2024) [V]**. This overlaps the `IS` and `semi` rows here. The litcheck could not confirm whether they use a control variate or a truncated-virtual proxy; their abstract (as summarized there) does not mention one. My `semi IS[tv]` rows are therefore *not* claimed as new.
* Semi-stochastic CC(P;Q) / moment expansions: Deustua-Shen-Piecuch (2017), arXiv:2102.10158, 2205.10707, 2107.10994 [V]; these select triples and add a deterministic correction, not an unbiased sampling estimator.
* Stochastic MP2 (Willow-Kim-Hirata 2012) [V]; semistochastic HCI (Sharma et al. 2017) [V]; Laplace-transform (T) (Constans-Ayala-Scuseria 2000) [U].
* Generic ML control variates (arXiv:2412.11257 [W], 2505.07719 [W]): not quantum chemistry.
* The litcheck found no sampled (T) with a learned control variate or an empirical coverage study. What this prototype adds, in that frame: (a) cross-fitted learned control variate for the finite (T) triple sum with the unbiasedness argument above and a measured in-sample-bias counterexample; (b) coverage-checked intervals for the final (T) against the exact oracle; (c) variance-vs-size scaling. Honest reading of the numbers: (a)-(c) are "possible and reasonably calibrated"; the *gain* of (a) is up to ~7x over a good proxy, so the contribution is a calibrated, assumption-free interval and a modest variance cut, not a new cost regime. Its trend with size (about 1-2x, 2-7x, 4-6x for (H2O)3, 4, 5) is the one result that could change that, and it rests on one to two geometries per size.
* Novelty is **partly checked**: the litcheck notes themselves recommend a deeper search; nothing outside that file was looked up.

## Caveats

1. Tiny systems. N <= 1540 triples, 20 active occupieds, cc-pVDZ, 120 basis functions; none is a regime where (T) is the bottleneck (at (H2O)5 numpy CCSD took ~200 s vs ~280 s for all 1540 full triples). Wall-time savings are therefore not demonstrated; the metric is the number of evaluated triples.
2. Generated geometries, not optimized, not S66/L7; one (H2O)5, two (H2O)3 and (H2O)4 geometries. The geometry-to-geometry spread of the CV gain at (H2O)4 (1.7-6.6x) is larger than the trend between sizes, so the "rises with size" statement has two data points per size at most.
3. Budgets are in distinct triples evaluated; training the CV is free here because the training data are the samples, but the CV's own overhead (SVD, KRR LOO grid: ~1-100 ms) and the features' cost (c_tv) are not zero; wall-time parity with a hand-tuned semistochastic code is untested.
4. "MP2-like proxy" is built from converged CCSD pair energies, not MP2 pair energies.
5. The model hyperparameters (lambda grid, KRR grid, mixture 0.1, window nv/4, K = 5) were fixed from (H2O)2/(H2O)3 seed 1 and never re-tuned per system; all other systems are held out in that sense, but "held out" is one-shot.
6. t-interval coverage is below 95% for the CV estimators at M below ~100 (heavy-tailed (y - g)/p terms); no bootstrap or conformal correction tried.
7. Closed-shell RHF only; the alternative of sampling local (non-canonical) triples was not attempted.

## What would change the verdict

* A second, larger truncation (k = nv/2) evaluated only on a subsample as a multilevel control variate (g = e_tv4 on all triples, + (e_tv_half - e_tv4) on a subsample, + (e - e_tv_half) on a smaller one): the existing CV mostly rediscovers the ratio e/e_tv4; a physically better predictor would help more than a better regressor.
* Systems where full (T) is the bottleneck (nocc >= 30, nv >= 200) and local-triples sampling.
* More geometries per size to separate trend from geometry spread.

## Productizing in Rust (ferric)

1. Expose the converged t1, t2 (and the RI factors) from `run_ccsd` as arrays, or a callback into the existing (T) driver; today only energies are returned.
2. Factor the existing (T) kernel (crates/ferric-correlation) into a per-(i,j,k) entry point with W/V workspaces and an optional virtual-window argument; the six-permutation symmetrization is one W build + axis permutations (as in `Triples.e_ijk`). Roughly the existing kernel with the outer triple loop made external: days, not weeks.
3. Sampler + cross-fit + ridge/KRR in `ndarray`/`faer` (the models are < 200x200 solves), seeded RNG, fixed-size draws; stopping rule on the CI half-width; output (estimate, se, n_evaluated, c_tv) and a certificate field saying "stochastic: unbiased, 95% t-interval, not a bound".
4. Parallelism: triples are embarrassingly parallel; the CV needs only the e values of drawn triples, so it fits the existing MPI/rayon layout.
5. Tests: the oracle (sum of all e_ijk equals `run_ccsd_t` to 1e-8), exact-population unbiasedness on a cached small system (bias/sigma over thousands of repeats), and a coverage test, all as in this directory.
6. The honest scope before investing: the learned part is worth up to ~7x over a truncated-virtual importance function; the truncated-virtual importance function (and the semistochastic split) is the larger win and may overlap Damour-Gallo-Scemama.

## Reproduce

```
source /home/user/ferric-ml/env.sh            # shared native build, 1 BLAS thread
cd reference/ml/stoch-t && mkdir -p cache results
for n in 1 2 3 4 5; do $PY prep.py $n > cache/prep_$n.log; done     # CCSD + all e_ijk + oracle; n=5 ~10 min, n=4 ~15 min
$PY prep.py 3 2; $PY prep.py 4 2                                       # second geometries (seed 2)
for n in 1 2 3 4; do $PY study2.py $n 300; done                         # R=300 repeats; (H2O)4 ~20 min
$PY study2.py 5 200 0.05 0.1 0.2 0.3; $PY study2.py 3_s2 300; $PY study2.py 4_s2 300 0.1 0.2 0.3
$PY negcontrol.py 3 0.1 500; $PY negcontrol.py 4 0.1 400
$PY summary.py 2 3 3_s2 4 4_s2 5; $PY headline.py 0.2 3 3_s2 4 4_s2 5; $PY report.py 1 2 3 4 5
```

`$PY` is `/usr/bin/python3` with `PYTHONPATH` from `env.sh`. `prep.py` writes only under `cache/` (not committed; the oracle numbers are in `results/logs/`).
