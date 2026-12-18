# Bracketed learned MP2 amplitudes (prototype)

Verdict: **PARTIAL.** The Hylleraas readout and the two-sided bracket are exact, verified, and tight, and the
bracket tracks the true error. A *pure* pair-descriptor ML correction of the first-order guess is a clear
**NO-GO** (it cannot fix a coupling error). A ridge model that learns weights on the first Jacobi terms meets the GO
numbers in and out of distribution, but it does not beat the cost of just solving MP2 (see "Honest limits").

Everything below is produced by scripts in this directory; numbers are copied from `summary.md`,
`results_oracles.json`, `timing.log`.

## Method

Orbitals: RHF/cc-pVDZ (exact JK SCF), DF integrals with cc-pVDZ-RI, **no frozen core**. Occupied orbitals are
Boys-localized (core and valence blocks localized separately, otherwise a core 1s mixes into valence and creates a
~1 Eh Fock coupling); virtuals stay canonical. Then the occupied Fock block `f` is non-diagonal and the
denominator operator couples pairs.

Closed-shell spin-adapted notation, `t[i,j,a,b]`, `g[i,j,a,b] = (ia|jb)`:

- Denominator operator (positive definite): `(F t)_ijab = (e_a+e_b) t_ijab - sum_k f_ki t_kjab - sum_k f_kj t_ikab`
  (virtual Fock diagonal `e_a`). Its spectrum is exactly the canonical one, `e_a+e_b-e_i'-e_j'`, so
  `Dmin = lambda_min(F) = 2(e_LUMO - e_HOMO)` is free and rigorous.
- Metric: `<x,y> = sum x_ijab (2 y_ijab - y_ijba)`. With `x = x_s + x_a` (symmetric/antisymmetric under a<->b),
  `<x,x> = |x_s|^2 + 3|x_a|^2 > 0`, symmetric, and it commutes with `F` (F treats a and b alike). This is the
  "symmetric positive-definite quadratic form" that the `2(ia|jb)-(ib|ja)` structure needs. `E2 = <g,t*>`.
- Residual `R[t] = g + F t`. MP2 equation: `R = 0`.
- Hylleraas functional `J[t] = <t,F t> + 2<g,t>`. Stationary at `F t = -g`, where `J = <g,t*> = E2`.
- With `d = t - t*`: `J[t] - E2 = <d,F d> = <R, F^-1 R> >= 0` (exact, quadratic in the amplitude error, J is an
  upper bound and a minimum). Since F and the metric commute and `F >= Dmin`:
  `J - <R,R>/Dmin <= E2 <= J`. Using the diagonal `P_ijab = e_a+e_b-f_ii-f_jj` as preconditioner (it also commutes
  with the metric): `J - <R,P^-1 R>/lam <= E2`, `lam = lambda_min(P^-1/2 F P^-1/2)`. `lam` is computed two ways:
  Lanczos (about 0.74-0.80 here; accurate, not a proof) and a Gershgorin radius bound (rigorous but only 0.18-0.40).
  Bracket width = the cost of one application of F to the guess.
- Gate: compute `J`, `R` for the ML guess (one F application). If the width is below tolerance, accept. Otherwise run
  preconditioned CG in the metric (each step is one F application and lowers J monotonically; the bracket is
  re-evaluated every step).

ML (numpy ridge, `mlamp.py`): `t_ij = sum_m s_m(ij) B_m,ij`, `s_m = 1 + phi_ij . theta_m`. `B_0 = t1 = -g/P` is the
semicanonical first-order guess, `B_m = P^-1 (off-diagonal Fock coupling of B_{m-1})` the Jacobi series. `phi` is a
quadratic feature map of pair descriptors: Boys-centroid distance, `exp(-r/2)`, `|f_ij|`, `f_ii+f_jj`, `i==j`, Fock
coupling load, mean denominator, plus (nb>1 only) `||B_1||/||B_0||` and `log||B_0||`. Loss = P-weighted metric norm of the
amplitude error (the diagonal part of the exact `J-E2`), solved in closed form from per-geometry normal equations,
ridge lambda chosen on 80 held-out training geometries. I predict *pair weights on pair-local blocks*, not full
amplitudes, because canonical-virtual indices are not transferable between molecules. `nb=1`: pure correction factor
on `t1`. `nb=3`: weights on `t1` and the first two Jacobi corrections.

Data (`gen_data.py`, `geoms.py`): Gaussian Cartesian displacements, sigma uniform in 0.03-0.06 A per coordinate
(rms/atom 0.05-0.10 A). Train: 200 each of water, methanol, ethane, (H2O)2 (800). Held-out distortions: 20 each (80).
OOD: propane (30), cyclic (H2O)3 hand-built, not optimized (30). 1.2 GB of cached `.npz` in
`/home/user/ferric-ml/lane-b/data` (not committed).

## Oracles (`oracles.py`, `results_oracles.json`; 258 geometries = every held/OOD + a 15% train sample)

| check | result |
|---|---|
| max abs(J[t_exact] - run_rimp2 mp2_corr) | 1.4e-14 Eh (required 1e-10) |
| max abs(g.t_exact - run_rimp2) / max abs(R[t_exact]) | 7.7e-15 Eh / 3.2e-16 |
| bracket contains E_RI-MP2, 3 perturbed amplitude sets (t1, exact+1% noise, exact+10% noise) per geometry | **774/774** for Dmin bound, Lanczos P-bound and Gershgorin P-bound |
| J[t_exact + eps delta] - E, eps = 1e-4..1e-1 (half decades), 9 geometries incl. propane and (H2O)3 | log-log slope 2.00000 +/- 1e-9, all errors >= 0 |
| `run_eval.py`: J >= E and E >= J-width, 840 (start, geometry) pairs on the test sets, both bounds | 0 violations |

## Accuracy and brackets (`summary.md`, 80 held-out + 60 OOD geometries; uEh = 1e-6 Eh)

Mean (max) abs error of J against `run_rimp2`; `jacobiN` = plain Jacobi with no ML (same number of F-couplings as
the ML model with that many terms: jacobi2 = B0+B1+B2 = same cost as ml3).

| set | t1 | jacobi1 | jacobi2 | ml1 (pure factor) | ml2 | ml3 |
|---|---|---|---|---|---|---|
| water (held) | 2200 | 102 | 17.7 | 2070 | 48.2 | **1.1** [1.5] |
| methanol (held) | 3769 | 158 | 21.4 | 3461 | 80.2 | **2.7** [3.7] |
| ethane (held) | 2428 | 67 | 4.7 | 2276 | 33.0 | **0.7** [1.0] |
| (H2O)2 (held) | 4443 | 196 | 31.6 | 4156 | 92.8 | **2.2** [2.8] |
| propane (OOD) | 3913 | 115 | 8.2 | 3720 | 63.4 | **1.7** [2.0] |
| (H2O)3 (OOD) | 7257 | 323 | 49.6 | 6775 | 158 | **4.5** [6.0] |

Bracket width (uEh) mean [max] for the ML guess `ml3`, Dmin bound / Lanczos P-bound / Gershgorin P-bound
(width / true error is 2.1-3.2 for Dmin, 1.4-1.6 for the P bound):

| set | Dmin | P (Lanczos) | P (Gershgorin) |
|---|---|---|---|
| water | 3.3 [4.4] | 1.7 [2.3] | 3.4 [4.8] |
| methanol | 7.5 [10.2] | 4.2 [6.0] | 15.9 [25.6] |
| ethane | 1.5 [2.1] | 1.0 [1.4] | 2.5 [2.9] |
| (H2O)2 | 7.1 [8.7] | 3.4 [4.3] | 7.6 [9.9] |
| propane (OOD) | 3.9 [4.5] | 2.5 [2.9] | 10.5 [15.2] |
| (H2O)3 (OOD) | 13.5 [18.2] | 6.8 [9.5] | 17.2 [25.5] |

For comparison the bare `t1` bracket is 5-21 mEh wide and `ml1` is within 8% of it.

Gate (median [max] number of extra F applications until the Dmin-bracket is below tolerance), for `ml3`: 0 [0] at 100 and 20 uEh for all sets;
at 10 uEh 0 [0] except methanol 0 [1] and (H2O)3 1 [1]. The true error is below 10 uEh with 0 iterations in all
140 geometries. From `t1` it needs 2 [3 for (H2O)3]. From `ml1`, 2 [3]. Per-start numbers in `summary.md`.

### GO criteria

| criterion | result |
|---|---|
| one-shot |J - E| <= 20 uEh in distribution (<= 10 interesting) | ml3: max 3.7 uEh. **met.** ml1: ~2-4 mEh, **failed**; ml2: 33-93 uEh, failed |
| bracket width <= 100 uEh | ml3: max 18 uEh (Dmin) incl. OOD. **met.** |
| bracket contains RI-MP2 | 100% (774/774 oracle + 840/840 eval) |
| quadratic scaling | slope 2.00000 |
| OOD flagged by wider bracket | **partial**: (H2O)3 width 13.5 uEh vs 1.5-7.5 in distribution, but propane, also OOD, gets 3.9 uEh, indistinguishable from in-distribution. The width tracks the actual error of the guess (ratio 2-3 or 1.5), not distributional novelty per se. Both OOD sets still land below 10 uEh with 0 or 1 iteration. |

## Honest limits

1. **ML adds little over Jacobi, and the coupling is the work.** `ml1`, a transferable per-pair factor on `t1`,
   improves `t1` by 6% (2.4 -> 2.28 mEh on ethane): the error is neglected coupling between pairs, not a pair-local
   scale, and a scalar from geometry/Fock descriptors cannot reproduce it. `ml3` works because its basis already
   contains two coupling applications; vs plain Jacobi at identical cost it improves 5-10x (1.1 vs 17.7 uEh on
   water). The model weights were trained on 4 small molecules and transfer to propane and the trimer without
   re-fitting, which is the transferable part, but the structural content is the Jacobi series.
2. **No gain over solving MP2 at this scale.** Timing (`timing.log`, numpy on 2 threads): building `g`
   (DF ovov) 130-220 ms; one residual+J 12-16 ms (propane/(H2O)3); the three Jacobi terms 14-31 ms; the exact
   semicanonical rotation solve 2-10 ms (it needs only the occupied rotation, because the virtual space is
   canonical and F's spectrum is known); PCG from `t1` to 1e-10 takes 5-6 iterations (~20 ms each). So with a
   full canonical virtual space the converged answer costs about as much as the residual that certifies the ML guess.
   The prototype demonstrates the *readout and certificate*; for plain MP2 it saves nothing.
3. **Dmin bound is not loose here** (2-3x the error), and the P-preconditioned bound with Lanczos `lam` is 1.4-1.6x.
   The Lanczos `lam` is accurate (tol 1e-8) but not a proof; the rigorous Gershgorin version is 2-4x wider than the Lanczos P-bound.
   The CG-based lower bound sequence was not separately tabulated beyond the gate table (the bound is re-evaluated at
   each PCG iterate; `gate.pcg`).
4. Test sets use the same SCF/localizer as training; no PAO/projected virtuals (virtuals are canonical, so the
   virtual-space dimension of the ML target never has to be made transferable). The (H2O)3 geometry is not optimized.
   Boys localization failures were not seen (`assert localized_converged` in `gen_data.py`).

## Novelty positioning

Closest work: DDCCSD (Townsend and Vogiatzis), DDCCNet (arXiv:2601.14073), MoLe (arXiv:2602.20232), and the
a posteriori error estimates for coupled cluster of Hassan, Maday and Wang (arXiv:2212.12788, 2311.00637). What is
here: the Hylleraas stationary readout of a *predicted* amplitude set (error quadratic, upper bound), plus a
computable two-sided bracket `[J - <R,P^-1R>/lam, J]` from one residual, used as a trust-or-iterate gate. For MP2
this is classical (Hylleraas 1930, Lowdin-style bounds, Temple/Weinstein); the relevant claim is only the combination
with an ML amplitude predictor. I did not test CCSD (where the gate would matter, since an iteration is expensive and there
is no cheap exact solve), only MP2, where the oracle exists.

## Rust productization notes

- `J[t]`, `R[t]` and the bracket are one application of F: contractions of `t` with `f_oo` and `f_vv`
  (o^3 v^2 + o^2 v^3), plus `<R,R>` and `<g,t>`; the existing local-MP2 residual machinery already has these.
  Keep `g` in the DF form `B_ia^P B_jb^P` (o^2 v^2 naux) and never store the pair-metric swap (it is a transpose in the dot).
- `Dmin` from the HOMO/LUMO gap is free (canonical energies are known before localization). `lam` should be the Gershgorin
  radius when a proof is needed, Lanczos (10-20 matvecs) for a tight estimate.
- The ML part is a ridge model over ~50 pair features, so inference is a few matvecs; weights are a small array.
  The weights `theta` (3 x 55) are not shipped here (re-fit by `run_eval.py`, training takes about a minute).
- Where it would pay: CCSD/CCD, where one amplitude iteration is o^2v^4 and the Lagrangian/Hylleraas-type functional for
  the ML guess needs only one residual; the same bracket machinery is not available there in a closed form (no
  guarantee of convexity), so that needs a separate derivation.

## Reproduce

```
source /home/user/ferric-ml/env.sh; export OPENBLAS_NUM_THREADS=2
cd reference/ml/amp-bracket
$PY gen_data.py /home/user/ferric-ml/lane-b/data          # ~10 min, 940 geometries
$PY oracles.py  /home/user/ferric-ml/lane-b/data results_oracles.json   # oracles.log
$PY run_eval.py /home/user/ferric-ml/lane-b/data results_eval.json      # eval.log, ~12 min
$PY summarize.py results_eval.json > summary.md
$PY timing.py x > timing.log
```
