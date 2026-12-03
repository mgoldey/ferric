# Goal-oriented approximation of tensor programs with adjoints (moonshot prototype)

**Verdict: PARTIAL.** Auxiliary compression is a near NO-GO (0.90–1.00× the best baseline at
10 µEh, against 0.6×). The knapsack allocation with the second-order certificate is 1.8× cheaper
(modelled FLOPs) than the best uniform policy at 1 and 10 µEh, with the realised error inside the
certificate: just under the 2× GO bar. The first-order-only certificate is NOT safe for the plan
(realised −41.5 µEh against a 10 µEh budget).

The idea (moonshot #4 in `reference/ml/moonshots/moonshot-brainstorm.md`): the adjoint
X̄ₙ = ∂E/∂Xₙ of every intermediate Xₙ of a traced tensor program prices any approximation of that
intermediate, δE ≈ ⟨X̄ₙ, δXₙ⟩ (plus ½δᵀHδ from jvp-of-vjp). Use it to (a) predict the energy error
of rank truncation / reduced precision / screening, (b) compress density-fitting tensors in the
adjoint-weighted metric instead of the Frobenius or NAF metric, (c) pick a per-intermediate
allocation of approximations (a knapsack) that minimises modelled FLOPs under an error budget.

Built on the adjoint machinery of `proto/ml-adjoint` (PR #742): `ferric.tensor_adjoint.vjp/jvp`
and `FixedPoint`.

## What was built (`reference/ml/adjoint-compile/`)

- `progs.py`: RI-MP2 (spatial) and spin-orbital MP3, LCCD and CCD written once as traced
  programs over orthonormalised DF tensors B. Every named intermediate ("site") carries an
  additive perturbation input; the VJP w.r.t. that input is the site's adjoint.
- LCCD/CCD are iterative: Λ is solved by DIIS over VJP programs and the adjoint is that of the
  Lagrangian E + Λᵀ R (total derivative). The naive fixed-amplitude partial is reported beside it.
- `Method.hessian_form`: ½δᵀHδ by jvp-of-vjp, agreeing with a finite second difference to ~1e-8 rel.
- `approx.py` (approximation kinds), `exp_a.py`, `exp_b.py`, `knapsack.py`, `report.py`.

Validation against ferric's native energies (H2O, cc-pVDZ, all electrons): traced RI-MP2 and MP3
match `run_mp3` to 1e-14; spin-orbital CCD matches `run_ccd` to 9e-12.

**The Lagrangian point** (H2O CCD): for a perturbation of B_vv the fixed-amplitude partial predicts
exactly 0.0 while the actual change is 4.1e-7 Eh; the Λ-based adjoint predicts it correctly. For
iterative methods the adjoint must be the Lagrangian's.

## (a) Predicted vs actual error

~400 random single-site approximations per case (mantissa rounding down to 3 bits, truncated SVD
of a random matricization, element screening, slab screening). Full table: `results/report.md`.

- Small perturbations (relative change < 1e-2): first-order R² = 0.994–0.999 in every case
  (MP2/MP3 on H2O, NH3, C2H4; LCCD on H2O 0.993).
- Large projector-type approximations (screening, rank cuts): first order overestimates (for an
  energy quadratic in the intermediate a projection's error is overestimated 2×, more with
  cancellation) and R² collapses (to −6.4 for H2O MP2 selected by actual |δE| < 1e-4).
- Adding the second-order term restores R² = 0.98–1.00 for MP3 and C2H4 MP2, but not for H2O and
  NH3 MP2 selected by predicted error (0.45–0.51); not investigated.
- Underestimates > 3×: 0–0.8% for MP3, 2–8% for MP2 (max 59× NH3, 919× C2H4, where the first-order
  prediction is near zero from sign cancellation of random rounding errors).

So the first-order certificate is trustworthy for small perturbations and conservative (an
overestimate) for large projections; near-zero first-order predictions are not safe.

## (b) Auxiliary compression: functions kept at fixed |δE|

One common reduced auxiliary space for all DF blocks; "kept" = the smallest k with |δE| ≤ tol for
every larger k scanned. NAF (Kállay 2014) is built from the ov block only, so for MP3/CCD
(which also need oo and vv blocks) the Frobenius eigenbasis of Σ_blocks B Bᵀ is the stronger
baseline. `oracle` ranks eigen-directions by exact single-direction removal.

| case | naux | frob | NAF | adjoint | adjoint / best baseline at 10 µEh | at 100 µEh |
|---|---|---|---|---|---|---|
| H2O MP2 | 84 | 50 | 50 | 48 | 0.96 | 1.05 |
| NH3 MP2 | 98 | 58 | 58 | 52 | 0.90 | 1.05 |
| C2H4 MP2 | 168 | 96 | 96 | 96 | 1.00 | 1.05 |
| H2O MP3 | 84 | 80 | 84 | 74 | 0.93 | 0.82 |
| NH3 MP3 | 98 | 88 | 98 | 86 | 0.98 | 0.85 |
| H2O CCD | 84 | 80 | 84 | 76 | 0.95 | 0.88 |
| NH3 CCD | 98 | 92 | 98 | 88 | 0.96 | 0.85 |

GO needed ≤ 0.6× NAF at 10 µEh; the measured ratio is 0.90–1.00 (0.88 vs NAF for H2O MP3), so
this criterion is a near NO-GO. The oracle (46 vs 48 for H2O MP2) shows the room for reordering
within these cc-pVDZ-RI auxiliary sets is small. The gain grows for the higher-order/iterative
methods at looser tolerance (0.82–0.88 at 100 µEh), where NAF's ov-only metric is the wrong one.

## (c) Knapsack vs best uniform policy (RI-MP3, H2O)

Options: per-block auxiliary rank, float32 per contraction stage, t1 screening or rank cut;
FLOPs from the IR's per-op counts (float32 counted at 0.5×, screening/low-rank multipliers
ASSUMED, not measured). Baseline: the cheapest uniform policy chosen by ACTUAL error (an oracle the
knapsack does not get). Exact program: 1.005e9 modelled FLOPs.

Results (`results/knapsack_H2O.json`; relative cost = modelled FLOPs / exact program):

| budget | policy | rel. cost, fp64 only | rel. cost, fp32 allowed | certificate (Eh) | realised δE (Eh) |
|---|---|---|---|---|---|
| 1 µEh | best uniform (oracle) | 0.940 | 0.470 | – | 2.1e-7 / 2.2e-7 |
| 1 µEh | knapsack, 1st order | 0.514 | 0.257 | 7.8e-7 | **1.2e-6 (exceeds)** |
| 1 µEh | knapsack, 1st+2nd order | 0.532 | 0.266 | 3.3e-8 / 4.6e-8 | 3.6e-8 / 3.8e-8 |
| 10 µEh | best uniform (oracle) | 0.868 | 0.434 | – | 5.1e-6 |
| 10 µEh | knapsack, 1st order | 0.496 | 0.248 | 6.2e-6 | **−4.2e-5 (4× over budget)** |
| 10 µEh | knapsack, 1st+2nd order | 0.489 | 0.244 | 9.0e-6 | −5.1e-6 |

- Savings over the best uniform policy with the second-order certificate: 0.940/0.532 = 1.77×
  and 0.868/0.489 = 1.78× (fp64 only), 1.77× and 1.78× with float32 allowed. GO was ≥ 2×.
- The plans keep different ranks per block (e.g. k_oo, k_ov, k_vv = 34, 59, 67 of 84 at 10 µEh)
  and rank-cut t1 to 50%, where the uniform policy has to keep all 84 auxiliary functions.
- The first-order certificate under-predicts the COMBINED plan: large projections are exactly
  the regime where (a) showed first order to be unreliable, and errors of several options do not
  simply add. The second-order certificate held in all four plans.
- Caveats specific to (c): the t1 rank-cut and screening cost multipliers and float32 = 0.5× are
  ASSUMED, not measured; one molecule (H2O); the uniform baseline is chosen with the actual error
  (an oracle), the knapsack only with predicted errors. NH3 was not run.
- Fix made while finishing: the Ring2 stage contracts B_oo with B_vv, which live in different
  reduced auxiliary bases; the cost model now contracts over min(k_oo, k_vv) after folding the
  k_oo × k_vv overlap into the larger block (the energy evaluation was already correct, since
  projections are applied in the full auxiliary space).


## Novelty (abstract-level literature check, `reference/ml/moonshots/moonshot-litcheck.md`)

The pieces exist: dual-weighted residual error estimation (Becker & Rannacher 2001), natural
auxiliary functions (Kállay 2014), mixed-precision CC (Pokhilko, Epifanovsky & Krylov 2018),
AD-driven precision tuning (ADAPT, Menon et al. 2018, not fetched). A unified adjoint-priced
allocation of rank/precision/screening and adjoint-weighted compression of DF tensors were not
found. The measurements here say the second does not pay on these basis sets.

## Caveats

- H2O, NH3, C2H4 in cc-pVDZ, all electrons, dense B, spin-orbital MP3/CCD: far below the sizes
  where compression matters.
- Wall times are meaningless (box load 16–24 on 4 cores); only modelled FLOPs are compared.
- The first-order certificate in (c) is a sum of absolute single-option errors, which assumes
  the options' errors add.

## Reproduce

```
source /home/user/ferric-ml/ms-adjoint-compile/env.sh; export PY
cd reference/ml/adjoint-compile
./run_a.sh; ./run_b.sh; ./run_a_cc.sh; $PY -u knapsack.py H2O   # knapsack ~4 min once results/knap_uniform_H2O.json is cached (~1 h)
python3 report.py > results/report.md
```
(env.sh puts a package copy with `tensor_adjoint.py` first on PYTHONPATH.)
