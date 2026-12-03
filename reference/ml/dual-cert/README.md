# Amortized dual certificates: rigorous FCI lower bounds from a predicted Lagrange multiplier

Branch `proto/ms-dual-cert`; moonshot idea #1. Everything here is Python/numpy against the shared ferric build
(`run_casci` = FCI oracle). No Rust was written. Reproduce with `run_all.sh` (commands for each number are given
inline; heavy reference SDP labels are cached in `/home/user/ferric-ml/ms-dual-cert/labels`).

**Verdict: PARTIAL.** The certificate mechanism works and is verified (a bound that is rigorous for *every* PSD
`Y`, one eigenproblem per Sz block, 0.3-20 ms). The *amortization* does not meet the pre-registered GO
thresholds on any of the four systems where a reference could be built: a transferred or regressed dual loses
1.5-10 mEh (H4, H6, LiH) to hundreds of mEh (H2O) of bound against the DQG optimum, versus an allowance of
`0.2 * gap + 1 mEh` (1.0-3.4 mEh across these systems; GO needs the loss <= that). Five polishing steps do not get within 0.2 mEh
(median 2.5 / 10.6 / 6.4 mEh on H4 / H6 / LiH, 114 on H2O). What does hold up is warm starting: a predicted dual cuts the number of
dual evaluations to reach 1 mEh of the DQG optimum, from about 2x (H6, worst case) to more than 100x (H4, LiH, often a handful of evaluations against ~1300 from a cold start). The DQG gap itself (the ceiling) is
1-14 mEh for H4/H6, 0.04 mEh for LiH, 1.3-4.7 mEh for H2O and at most 19 mEh for N2 (STO-3G).

## 1. What was built

`dualcert.py` is a spin-orbital implementation of the Lagrangian dual of the DQG v2RDM SDP, with Sz blocks
(aa, ab, bb) for `D` and `Q`, and (Delta Sz = 0, +1, -1) for `G`.

Notation: `Gamma[pqrs] = <a+_p a+_q a_s a_r>`, `D` its geminal matrix (p<q, r<s), `gamma_pr = <a+_p a_r> =
sum_k Gamma[pkrk]/(N-1)`, `E = E_core + tr(K D)` with `K = <pq||rs> + (h_pr d_qs - ...)/(N-1)` (antisymmetrised).

* two-hole `Q[pq,rs] = <a_p a_q a+_s a+_r> = d_pr d_qs - d_ps d_qr - d_qs g_rp + d_qr g_sp + d_ps g_rq - d_pr g_sq + Gamma[rspq]`
* particle-hole `G[pq,rs] = <a+_p a_q a+_s a_r> = d_qs gamma_pr - Gamma[psrq]`

For any PSD `Y_Q`, `Y_G` (the `D >= 0` cone is handled by the eigenvalue, so it needs no multiplier) and any
true N-electron (Na, Nb) state, `tr(K D) >= tr(K D) - <Y_Q,Q(D)> - <Y_G,G(D)>`, and every valid `D` is
block-diagonal PSD with fixed block traces `tau = (Na(Na-1)/2, Na Nb, Nb(Nb-1)/2)`. Hence

    E_FCI >= E_core - tr(Y_Q) + sum_b tau_b * lambda_min( M_b(Y) ),     M = K - A_Q^*(Y_Q) - A_G^*(Y_G)

with `A_Q^*(Y)` = [gamma-coefficient `-sum_q Y[pqrq]` pushed through the contraction, plus `Y^T`] and
`A_G^*(Y)` = [`sum_q Y[pq,rq]` through the contraction, plus a `-Y[ad,cb]`-type index permutation, antisymmetrised]
(`adjoint_matrix`). The per-block traces are what make this the DQG dual rather than a loose one (a single
`tau_total * lambda_min` would let all trace sit in the lowest block). The bound is concave and piecewise smooth
in `Y`; the supergradient is `(-Q(D*), -G(D*))` with `D* = sum_b tau_b v_b v_b^T` the lowest eigenvectors
(`supergradient`, `opt.smooth_value_grad` for the softmin variant).

Files: `dualcert.py` (bound, adjoint, forward maps, PSD projection, floating-point margin), `systems.py`
(ferric full-space CASCI -> spin-orbital Hamiltonian; Loewdin-AO frame), `refsdp.py` (cvxpy + Clarabel DQG
primal, linear maps built by *probing the forward maps*, independent of the adjoint algebra), `canon.py`
(canonical dual), `opt.py` (smoothed-min L-BFGS on Cholesky factors), `gen_labels.py`, `gen_canon.py`,
`transfer.py`, `predict.py`, `warmstart.py`, `fine.py`, `big_opt.py` (N2), tests `verify_maps.py`,
`test_fci_independent.py`, `test_validity.py`, `test_validity2.py`, `test_mutation.py`, `frame_ablation.py`,
`ceiling.py`, `timing.py`; outputs of every script are in `results/`.

## 2. Verification (the bound is a bound)

All commands: `/home/user/ferric-ml/ms-dual-cert/run.sh <script> <args>` from this directory (it sources
`env.sh`, `OPENBLAS_NUM_THREADS=1`); everything is also listed in `run_all.sh`.

| check | result | command |
|---|---|---|
| every formula (`gamma`, `Q`, `G`, `E=tr(KD)`, and the Lagrangian identity with random PSD `Y`) against Fock-space brute force, 6 spin orbitals, random Hamiltonian and random (2,1)-electron state | max error 6e-14 | `verify_maps.py` |
| independent dense FCI (Jordan-Wigner numpy) vs ferric `run_casci`, H4 1.0 A, in the MO and the Loewdin frame; exact `D, Q, G` PSD, `tr D` right | energies agree to 1e-12; min eigenvalues >= -3e-16 (G), +1e-6 (D,Q) | `test_fci_independent.py` |
| random PSD `Y` (ranks 1.0/0.1/0.02, scales 0.05-3, block/unblock, `Y_Q` or `Y_G` dropped), 3000 trials each | 0 violations; H4 max(bound - E_FCI) = -0.705 Eh, H6 -2.33 Eh | `test_validity.py H4 3000`, `H6 3000` |
| 3000 trials per case of PSD perturbations, rescalings, sign-perturbed-then-projected variants of the optimal dual (where a derivation bug would show first): H4 0.7/1.0/1.6, H6 1.0/1.8, LiH 1.6/2.6, H2O 1.0, N2 1.1 (27 000 bounds) | 0 violations; the closest any got to E_FCI is -1.6 mEh (H4 0.7); none reached E_DQG | `test_validity2.py SYS x 3000` |
| every bound in the transfer / prediction experiments (tens of thousands, all via `dc.bound`) | max(bound - E_FCI): H4 -1.9 mEh, H6 -11.8 mEh, LiH -0.58 mEh, H2O -56.8 mEh | `results/transfer_*.txt`, `predict_*.txt` |
| dual evaluated at the Y extracted from the reference SDP solver (PSD-projected) vs the independently computed primal optimum | agree to <= 0.08 mEh in every case (Clarabel reports `optimal_inaccurate` at 1e-7 tolerances); typical < 0.005 mEh | `ceiling.py` last column |

The primal-dual agreement is the strongest single evidence, because the primal maps were built by probing the
forward formulas, while the dual uses hand-derived adjoints. Honest limits: (i) sampling-based validity is a weak
detector by itself (a wrong adjoint evaluated off the optimum usually lands *below* E_FCI); `test_mutation.py`
shows that scaling any one adjoint term by 2% moves the dual at Y* away from the primal by 5 mEh to 27 Eh, except
that the `D_Q` term at x0.98 is not detected at the optimum (exactly zero change: complementary slackness), so the term-by-term
brute-force check (`verify_maps.py`) is what proves each term. (ii) Floating point: `certified_bound` subtracts
`10 m eps ||M||` per block; this is a margin, not interval arithmetic. A rigorous version would certify `M - lambda I >= 0`
by a Cholesky factorisation in interval or directed rounding. (iii) Every bound is for the (Na, Nb) sector in the
given finite basis (STO-3G, full space), not a CBS bound. (iv) STO-3G is spin-restricted closed shell here; open shells were not tried.

## 3. The ceiling: the DQG gap (E_FCI - E_DQG, mEh), from `results/ceiling.txt`

STO-3G, full space; `E_DQG` is the Clarabel primal optimum, and the dual at the solver's Y* is a certified bound
within 0.08 mEh of it. The Y=0 (P-only, with Sz-block traces) bound is hundreds of mEh to tens of Eh below FCI,
so the "P-to-DQG improvement" is huge and any recovered fraction of it is close to 1 (see section 6).

| system | geometry (A) | E_FCI (Eh) | E_FCI - E_DQG (mEh) |
|---|---|---|---|
| H4 chain (8 spin orb) | 0.7 / 1.0 / 1.6 | -2.1070 / -2.1664 / -1.9676 | 0.90 / 2.22 / 4.90 |
| H6 chain (12) | 0.8 / 1.0 / 1.6 / 1.8 | -3.2044 / -3.2361 / -2.9527 / -2.8876 | 5.61 / 8.13 / 13.99 / 12.99 |
| LiH (12) | 1.2 / 1.6 / 2.6 | -7.8524 / -7.8823 / -7.8174 | 0.041 / 0.036 / 0.035 |
| H2O, 104.5 deg (14) | OH 0.8 / 1.0 / 1.3 | -74.8830 / -75.0199 / -74.9488 | 1.30 / 2.32 / 4.70 |
| N2 (20) | 1.1 | -107.65412 | <= 19.3 (own optimiser, not converged against a reference SDP) |

The DQG gap is a property of the cone, not of the dual; amortization cannot reduce it. LiH is essentially
exact (frozen-core-like), which makes any absolute error look enormous relative to its gap. For N2 the
reference SDP was out of reach for cvxpy/Clarabel in the time available (7120 D parameters, 400x400 G blocks);
`big_opt.py N2 1.1 2500` (smoothed L-BFGS, 530 s) reaches a certified bound 19.33 mEh below FCI and was
still creeping, so 19.3 mEh is an upper limit on the N2 DQG gap, not a measurement of it.

Cost of one certified bound (adjoint assembly, three `eigh`, one thread, `results/timing.txt`): H4 0.3 ms,
H6 0.9, LiH 0.9, H2O 1.5, N2 19.9 ms. The reference SDP (cvxpy compile + Clarabel, 4 cores shared with other
lanes, load average ~18 so these are inflated) took 1 s, 125 s, 108 s, 426 s (H4, H6, LiH, H2O).

## 4. Why the dual is hard to transfer, and what fixed part of it

1. **The optimal dual is hugely non-unique.** `Y` has O(ng^2 + n^4) parameters, the part of `M` that matters
   (the D blocks) has O(ng^2): the Jacobian of `Y -> (M,const)` on H4 is 329 x 978 with rank 179, so 799
   directions of `Y` do nothing. The Clarabel `Y*` has Frobenius norm 2747 at H4 1.0 A, almost all of it
   null space, and jumps between neighbouring geometries; regressing it is hopeless. `canon.canonicalize`
   replaces it with the unique maximiser of `g(Y) - 1e-5 ||Y||_F^2` (Frobenius norm 2.5 at H4 1.0 A; loses 0.01-0.1 mEh). A *trace*
   penalty (an LP-like vertex) gave a non-smooth path (tr Y 11.9 -> 7.6 -> 9.7 across 0.05 A steps) and was
   discarded; the quadratic one is smooth (relative second difference of Y along the H4 path ~1%).
2. **Frame.** With canonical RHF MOs the dual is gauge-dependent: a naive reuse across geometries loses
   2052 mEh (H4, 1.0 -> 1.05 A); after aligning orbital signs it loses 230 mEh, the same as the Loewdin-AO frame (224 mEh)
   (`frame_ablation.py`). H4 has no orbital rotations to align beyond signs; Procrustes was not needed or tested for
   H2O. All reported numbers use the Loewdin frame.
3. **The bound is a kink, not a smooth function of Y.** Even the smooth canonical `Y` is first-order
   sensitive: `Y*(1.00 A)` evaluated at H4 1.01 A loses 46.7 mEh and at 1.02 A 92.3 mEh (linear in dR; the DQG gap is
   2.3 mEh), `results/fine_H4.txt`. A Y that is ~1% off in norm (the relative change of the canonical Y per 0.01 A) costs ~50 mEh. Interpolating the two outer
   points (1.00, 1.02) to 1.01 A, a second-order effect, loses 0.62 mEh. H2O is 4x steeper: `Y*(1.00 A)` at 1.01 / 1.02 A
   loses 176 / 348 mEh (gap 2.4), and interpolating 1.00 and 1.02 to 1.01 still loses 2.25 mEh (`results/fine_H2O.txt`).
   So the training grid needed for a mEh-level prediction is ~0.01-0.02 A in a 1-D path, i.e. dozens of SDP solves per Angstrom per degree of freedom. A bound within 1 mEh needs Y to roughly 0.02-0.03%.

## 5. Transfer, prediction and polishing (canonical duals, Loewdin frame)

`loss = E_DQG(B) - bound`, in mEh; GO needs `loss <= 0.2 * (E_FCI - E_DQG) + 1 mEh`. "polish n" is n L-BFGS
iterations on the softmin-smoothed (mu = 1e-3) dual from the predicted Y, evaluated with the exact bound.

**(b) Nearest-neighbour transfer** (`transfer.py`; medians over all (A,B) pairs; `results/transfer_*.txt`):

| system | dR | n pairs | median loss | max loss | polish 5 / 15 (median) | GO fraction |
|---|---|---|---|---|---|---|
| H4 (gap ~3) | 0.05 | 36 | 57.6 | 520 | 16.4 / 3.6 | 0 |
| H4 | 0.1 | 34 | 116 | 986 | 35.8 / 9.3 | 0 |
| H4 | 0.2 | 30 | 241 | 1775 | 89.6 / 29.9 | 0 |
| H6 (gap ~12) | 0.1 | 20 | 190 | 1615 | 110.7 / 32.5 | 0 |
| H6 | 0.2 | 18 | 385 | 2805 | 234.6 / 96.2 | 0 |
| LiH (gap 0.04) | 0.1 | 28 | 56.1 | 124 | 27.5 / 9.9 | 0 |
| LiH | 0.2 | 26 | 110 | 233 | 57.1 / 23.1 | 0 |
| H2O (gap ~2.7) | 0.1 | 10 | 1374 | 2492 | 815 / 450 | 0 |

Verdict for (b): NO-GO at the GO thresholds. The 0.1 A requirement of the brief is missed by 1-3 orders of magnitude.

**(c) Held-out geometry prediction** (`predict.py`; `results/predict_*.txt`). Models: kernel ridge (RBF) with length picked by
inner leave-one-out on the training set (`loo-gp`; the honest variant), Chebyshev polynomial regression, linear interpolation
of the two neighbours (`interp`), and kernel ridge with a fixed length of 4 grid steps (`gp4`; NOT chosen a priori: 2 and 4 grid steps were both tried and
reported, 4 is the better of the two on H4 and the same value was then reused everywhere, so `gp4` is optimistic; `gp2`/`gp4` live in `transfer.py`). Every prediction is PSD-projected.
Leave-one-out over interior geometries, all other geometries as training (H4: 18 points at 0.05 A; H6: 10 at
0.1 A; LiH: 14 at 0.1 A; H2O: 5 at 0.1 A):

| system | gap | loo-gp median / max | best poly (deg) median | interp median | gp4 median (GO frac) | polish 5 (loo-gp, median) |
|---|---|---|---|---|---|---|
| H4 | 2.96 | 3.49 / 15.4 | 5.86 (5) | 9.17 | 1.53 (0.59) | 2.54 |
| H6 | 11.9 | 10.0 / 54.9 | 13.2 (5) | 55.7 | 8.81 (0.00) | 10.6 |
| LiH | 0.04 | 5.84 / 17.6 | 11.2 (5) | 3.39 | 1.62 (0.31) | 6.38 |
| H2O | 2.7 | 320 / 735 | 201 (3) | 205 | 349 (0.00) | 114 |

Sparse training (4, 6, 9 equispaced points, test on interior points; same files): medians are 2.4-51 mEh for H4/H6/LiH
and 470-514 for H2O (only 4 points fit); only `sparse9-poly` on H4 (2.5 mEh) and LiH (2.4 mEh) come near the allowance (1.6 and 1.0 mEh).

Verdict for (c): NO-GO at the stated thresholds. The best configuration (H4, 18 training points spaced 0.05 A, a
hand-picked kernel length) reaches a 1.5 mEh median loss and meets the allowance on 59% of held-out points; the
procedure that does not peek (`loo-gp`) gets 3.5 mEh and 35%. Larger systems are worse, in line with the kink
slope growing with the size of Y (the canonical H2O dual has trace ~76 at 0.8 A).

**Polishing.** Five L-BFGS iterations from a predicted dual give median 2.5 (H4), 10.6 (H6), 6.4 (LiH), 114 mEh (H2O)
of loss, nowhere near the 0.2 mEh target (also not after 15 iterations: 1.8 / 6.5 / 2.2 / 52). First-order
polishing of a nonsmooth concave problem is slow (my cold start is itself unconverged after 2000 evaluations
on nearly every geometry). What a good start does buy (`warmstart.py`, GP with length 4 grid steps, 4 held-out geometries per system, count of
bound+gradient evaluations to reach within X of E_DQG, vs. the same optimiser from a cold start (Y = 1e-3 I),
`results/warmstart_*.txt`):

| system | start loss (mEh) | evals to 1 mEh, warm | evals to 1 mEh, cold | evals to 0.2 mEh, warm | cold |
|---|---|---|---|---|---|
| H4 (4 geoms) | 0.25-27 | 1-56 | 1270-1670 | 160-660 | none within 2000 (1 of 4 at 1677) |
| H6 (4 geoms) | 6-127 | 174-707 | 1670-2070 | 850-860 (two of four never) | none |
| LiH (4 geoms) | 0.7-56 | 1-97 | 910-1300 | 57-365 | none |
| H2O (4 geoms) | 56-800 | 340-690 | not reached in 2200 (stuck at 21-26 mEh) | not reached | not reached |

That is a 2x to more than 100x reduction in dual evaluations, but warm start is only as good as a first-order polisher. The
baseline reviewers will ask for is an interior-point SDP warm-started from a neighbouring geometry, which was not run
(interior-point methods do not warm start well, but a boundary-point method would).

## 6. Against the brief's thresholds

* **GO** ("one-shot transferred/predicted bound loses <= 20% of the DQG gap plus <= 1 mEh at dR = 0.1 A, and 5 polishing
  steps recover to <= 0.2 mEh"): not met on H4, H6, LiH or H2O, in either part. Not tested on N2 (no labels).
* **NO-GO** ("predicted duals worse than the trivial bound by less than half the P-to-DQG improvement"): not triggered,
  but nearly vacuously: Y=0 is 0.7 Eh (H4) to 81 Eh (H2O) below E_DQG, so the regression/interpolation predictors recover
  >= 91% of the P-to-DQG improvement (min over held-out predictions: H4 0.918, H6 0.913, LiH 0.954, H2O 0.989; sparse
  training sets: 0.898 / 0.953 / 0.958 / 0.990). Plain nearest-neighbour transfer does hit the NO-GO condition on H4 and H6:
  the worst pairs recover -1.45 and -0.21 of it (negative: worse than Y=0), the median is 0.84 / 0.87 (LiH 0.95, H2O 0.97).
  The criterion barely discriminates; the loss in mEh against the gap does, and that fails.
* **Overall PARTIAL**: certified bounds, amortized candidate duals that are always valid and always within a fraction of
  an Eh of the optimum for small systems, dense-data regression at 5-10 mEh; but "tight in one shot" fails.

## 7. Novelty position (literature check: `/home/user/ferric-ml/moonshot-litcheck.md`, abstracts only, written in parallel)

* "Dual feasible point gives a bound" is textbook SDP; Garrod-Percus 1964, Nakata 2001, Zhao 2004, Mazziotti 2004-2011 on the
  primal side. The dual as a weighted SOS / certificate for electronic Hamiltonians exists: Rubin, Low, DePrince,
  arXiv:2602.05069 (2026) (rigorous lower bounds, molecules and Fe-S; closest chemistry paper, not ML, not transfer).
* The amortization recipe (network predicts the dual, a completion layer makes it feasible, weak duality certifies it)
  is Qiu, Tanneau, Van Hentenryck, "Dual Conic Proxy for SDP relaxation of AC-OPF" (arXiv:2502.06978, 2025). So the
  mechanism is not new, only (to the check's knowledge) its use for molecular v2RDM lower bounds is.
* ML with v2RDM exists for other purposes (Jones et al. 2305.12061 energy correction; Delgado-Granados & Mazziotti
  2603.05524 learned vertex approximation) and lacks a rigor guarantee or is still a primal SDP.
* What this prototype adds is a *negative* finding about the chemistry transfer: the optimal dual is a high-sensitivity kink
  (section 4), a dual transferred from a geometry displaced by 1 A of bond-length loses ~4.7 Eh (linear in the displacement, H4), and regression at mEh accuracy needs roughly 0.03% relative error in Y. That should
  be stated alongside any claim of amortized DQG certificates. Not checked: the literature on the dual optimal face
  uniqueness for v2RDM (the min-norm canonicalisation may be known).

## 8. Caveats

* Everything is minimal basis, small molecules, 1-D geometry paths; no held-out *molecules* (the brief's reviewers' item iii).
* The reference SDP was solved to Clarabel's 1e-7 tolerances; `E_DQG` and the dual at the solver's Y* differ by up to 0.08 mEh.
  The canonical duals lose 0.01-0.1 mEh to the `1e-5 ||Y||^2` penalty, a floor in every "loss" above.
* `gp4`/`gp2` use a fixed kernel length (4 / 2 grid steps, picked by looking at H4); `loo-gp` chooses it by inner LOO. I report both and headline `loo-gp`; `warmstart.py` also uses `gp4`.
  The nearest-neighbour loss is dominated by the kink slope, not by how the canonical dual is chosen.
* `loo-poly4` and `loo-poly5` coincide on H2O (5 training points cannot fit degree 5).
* H2O has only 6 geometries at 0.1 A spacing, too coarse for its curvature.
* N2: validity tested only against E_FCI (plus 400 perturbations); no reference or transfer.
* One-spin-sector closed shells; D, Q, G only (no T1/T2, no generalized operators). Adding cones only tightens the bound.
* Own optimiser (smoothed L-BFGS) is weak (not converged cold after 2000 evaluations; ~0.1-0.3 mEh floor even warm). A spectral-bundle
  or boundary-point polisher is the obvious missing piece for the "5 polishing steps" claim, which I could not make with first-order steps.

## 9. Productizing in Rust

* Evaluation is cheap and needs only `K` (one-/two-electron integrals in the geminal basis) plus blocked eigenvalue solves: spin-adapt
  to singlet blocks (D: r(r+1)/2 and r(r-1)/2 instead of C(2r,2); G: r^2) and symmetry-block, then use a lowest-eigenpair
  Davidson from `ferric.solvers` instead of full `eigh`; the adjoint `A*(Y)` is a handful of tensor contractions that
  fit `tensor_program` (and its adjoint machinery gives `-Q(D*)` and `-G(D*)` for free).
* A rigorous certificate needs rounding-safe arithmetic (verify `M - lambda I` PSD by Cholesky in directed rounding or an interval
  enclosure of the lowest eigenvalue, plus conservative Y quantisation), not the eps-margin used here.
* The learned half would need a canonical dual (the penalty/min-norm step above, an SDP solve per training point), a regression
  model on blocked `Y` factors, and, per the results above, ~0.03%-accurate predictions or an in-loop spectral-bundle polisher.
  Without that the product is "ferric certifies an upper-bracket partner": `E_lower` from DQG duals via a short bundle solve, plus CASCI or HCI above it.

