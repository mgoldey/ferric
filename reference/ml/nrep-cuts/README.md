# Learned N-representability cuts (moonshot #7): can a few T2-type operators replace the T2 cone?

Branch `proto/ms-nrep-cuts` (on top of `proto/ms-dual-cert`). Python/numpy/cvxpy (Clarabel, SCS) against the shared ferric build
(`run_casci` = FCI oracle). No Rust. Everything below is produced by the scripts in this directory; heavy runs are cached in
`/home/user/ferric-ml/ms-nrep-cuts/cache*`, and logs/json are copied to `results/`.

## Verdict

**NO-GO for the idea as posed (greedy scalar cuts `<O+O> >= 0`), PARTIAL for the weaker "rank-m slice of the T2 cone" version.**

* T2 itself is enough: DQG+T2 closes 99.9-100 % of the DQG gap on H4 (residual <= 0.0005 mEh, i.e. solver noise) and 99 % on H6
  (8.2 mEh -> 0.08 mEh). So there is something worth approximating.
* But the useful content of T2 is **not low dimensional in the way the GO criterion needs.** Pre-registered GO: <= 5 % of the T2
  dimension recovers >= 80 % of the gap. Measured on H4 (1.0 A), with an *oracle* that knows the answer (directions taken from the
  optimal dual of the full DQG+T2 problem):
  * scalar cuts `<O+O> >= 0`: **0 % recovered with up to 224 of 432 directions (52 %)**, 68 % at 256 (59 %), 100 % at 320 (74 %).
    A realisable greedy "most negative eigenvector of T2 at the DQG optimum" recovers 0 % after 60 cuts. Verdict at the NO-GO line (> 30 %): NO-GO.
  * one PSD slice `V^T M V >= 0` per block, V = top-m dual directions: 80 % at m ~ 124 (29 % of 432) when all blocks are cut, and
    **87-99.9 % at m = 32-40 (7-9 % of 432; 14-18 % of one M matrix, 38-48 % of the single block that carries it)** when the best block
    (M1, Delta Na = 0) alone is sliced. This is between the GO (5 %) and NO-GO (30 %) lines: PARTIAL.
* Transfer (slice found at A, imposed at B, H4, m = 40): 0.67 / 0.65 at dR = +0.1 / -0.1 A, 0.40 at +0.2, 0.31 at -0.2, 0.09 at +0.4.
  GO (>= 60 %) only for |dR| <= 0.1 A, and only with a slice that is itself above the 5 % budget. A random m-dimensional slice recovers 0.
* Larger systems were not reachable with this stack for the full reference (Clarabel needs a dense (d(d+1)/2)^2 block per PSD cone: 6.8 GB
  at d = 306; SCS works); see section 5. H6: a single T2 block already closes 91 % of the gap, but low-rank slices of it up to m = 96 (32 % of the block) recover nothing.

## 1. What was built

* `nrep.py`: the T2-type cone as exact sparse linear maps of (D, Gamma3). Operators `B[p<q, r] = a+_p a+_q a_r`;
  `M1 = <B+ B>`, `M2 = <B B+>`, both >= 0 for any N-electron state, each linear in the 3-RDM `Gamma3[pqr,stu] = <a+p a+q a+r a_u a_t a_s>`.
  Entries come from a symbolic normal ordering of the 6-operator word (`normal_order`), evaluated as sparse gathers; Sz classes
  (Delta Na = -1, 0, 1, 2) are separate blocks. This is **not literally Zhao/Mazziotti's T2** (their T2 is a sum of two such matrices on a
  different layout); M1 and M2 each separately are valid, so this cone is at least as strong as theirs.
* Master SDP (`solve_master`): the dual-cert DQG primal (D, Q, G with Sz blocks) + free `Gamma3` tied to D by the **spin-resolved** partial trace
  `sum_{k in s} Gamma3[pqk,rsk] = (N_s - n_s(pq)) D[pq,rs]` (s = alpha, beta) + optional cuts / slices / full T2 blocks.
* `verify_t2.py`: maps vs Fock-space brute force (random (2,1) and (2,2) electron states on 6 spin orbitals): max error 3e-16, min eigenvalue of
  exact M1/M2 -7e-16, contraction residual 1e-16.
* Two pitfalls found (both would silently have produced garbage or solver failures):
  1. **State-independent null vectors.** On a fixed (Na,Nb) sector `N_b sum_{k in a} a+_p a+_k a_k - N_a sum_{k in b} a+_p a+_k a_k = 0`, one per spin
     orbital p (8 for H4), so M1/M2 have no interior and Clarabel stalls at iteration 1. They are removed analytically (`_build_nulls`): either the
     orthogonal complement (`NREP_REDUCE=orth`, used for H4) or by dropping one pivot coordinate each (`pivot`, sparse, used for H6). Checked numerically:
     an ensemble of 300 random sector states has nullity exactly 4 + 4 in M1/M2 and a reduced minimum eigenvalue of 0.06-0.13.
  2. With only the total-N contraction Clarabel fails on any PSD T2 block while SCS solves it; the spin-resolved contraction fixed Clarabel.
     It does not change the DQG optimum (H4: E_DQG with and without it agree to 5e-7 Eh).
* Scripts: `t2gap.py` (DQG / DQG+T2 reference), `cutgen.py` (greedy scalar/rank cuts from the T2 matrix at the current optimum),
  `oracle.py` (dual-direction sweeps: scalar cuts and PSD slices; `only` restricts to a block), `transfer.py` (slice from A imposed at B),
  `t2block.py` (DQG + one T2 block for bigger systems), `run.sh` / `run_scs.sh` (environment).

## 2. Reference gaps (mEh; E_FCI is the full-space `run_casci`)

`results/json/ref_*.json`; "T2" = full M1+M2, all classes, Clarabel (H4) or SCS (H6). Residuals of -0.0001 .. -0.0005 mEh mean the T2
energy is above FCI by <= 0.5 uEh: solver tolerance (status `optimal_inaccurate`), not a violation. No bound exceeded E_FCI by more than that
in any run (validity oracle: every energy in the logs).

| system | E_FCI - E_DQG | E_FCI - E_DQGT2 | DQG->T2 gain |
|---|---|---|---|
| H4 0.8 / 0.9 / 1.0 / 1.1 / 1.2 / 1.4 A | 1.289 / 1.734 / 2.215 / 2.709 / 3.211 / 4.187 | -0.0001 / -0.0001 / -0.0005 / 0.0000 / 0.0000 / -0.0003 | = DQG gap |
| H6 1.0 A (SCS 1e-5) | 8.209 | 0.080 | 8.128 |
| H6 1.0 A, one block only (M1, dNa = 0) | 8.126 (Clarabel DQG) | 0.713 | 7.413 (91 %) |

H4 STO-3G: T2 is exact to solver precision at all six geometries. LiH (DQG gap 0.04 mEh) and H2O (DQG gap 2.3 mEh, 1274-dimensional operator space,
classes ~480) were not run: LiH has nothing to recover, H2O's blocks are beyond what Clarabel can hold and SCS runs were not attempted in the time.
T2 solve times: H4 4-12 min (Clarabel, shared box), H6 7 min (SCS).

## 3. Cut generation (H4 1.0 A)

*Greedy scalar cuts* (`cutgen.py H4 1.0 1 60 scalar`, `results/cg_H4_1.0_s1.log`): at each round, solve the master, evaluate M1/M2 at the optimum, add
`c^T M c >= 0` for the most negative eigenvector. After 60 cuts the energy has not moved (frac 0.000) while 190-208 violated eigenvectors remain and the
worst eigenvalue drifts to -47. Reason: `Gamma3` is free apart from its partial trace, so one linear inequality in (D, Gamma3) is satisfied by moving Gamma3,
at no cost in D. A cut helps only when enough of them pin Gamma3 down. (The three-body variable is what makes this unlike classical
cutting planes in a 2-RDM-only problem.)

*Oracle directions* (`oracle.py`, directions = eigenvectors of the optimal multiplier `Y_k` of each T2 block, ranked by eigenvalue; "frac" = fraction of the
DQG->DQGT2 gap recovered; the multiplier from an interior-point solve has rank 348 of 432, 66 of 84 in the best block):

| m (of 432) | scalar cuts | one PSD slice per block |
|---|---|---|
| 96 | 0.000 | 0.000 |
| 100 / 108 / 116 / 124 | 0.000 | 0.209 / 0.590 / 0.719 / 0.807 |
| 128 / 144 / 160 / 192 | 0.000 | 0.830 / 0.870 / 0.906 / 0.978 |
| 224 / 256 / 320 | 0.000 / 0.680 / 1.000 | 1.000 |
| random directions, 64 | 0.000 | 0.000 |

Restricting to the single block M1 (dNa=0, 84 reduced dimensions; `results/or4_H4.log`, `or_scs_H4_blk.log`):

| m | 24 | 28 | 32 | 40 |
|---|---|---|---|---|
| PSD slice, Clarabel / SCS | 0.00 / 0.06 | - / 0.00 | 0.793 / 0.872 | 0.999 / 0.997 |
| scalar cuts | 0 | 0 | 0 | 0 |

The slice jumps from 0 to ~0.85 between 28 and 32 dimensions, i.e. it behaves like a threshold (enough linear conditions to pin Gamma3), not a smooth
tail. m >= 48 failed in Clarabel for slices (status FAILED), so the plateau beyond 40 is not measured there.
The directions here come from solving the full problem first, so this is a best case for any learned selector, not something a generator achieves.

## 4. Transfer (H4, slice of the M1 dNa=0 block, `transfer.py H4 1.0 ...`, `results/tr_H4_1.0.log`)

Recovered fraction of the DQG->DQGT2 gap at B (gap in mEh in brackets), slice from A = 1.0 A vs the slice found at B itself ("own") vs a random slice:

| B (dR) | m = 32 transfer / own | m = 40 transfer / own / random |
|---|---|---|
| 1.1 (+0.1) [2.71] | 0.27 / 0.69 | 0.67 / 1.00 / 0.00 |
| 0.9 (-0.1) [1.73] | 0.31 / 0.77 | 0.65 / 0.99 / 0.00 |
| 1.2 (+0.2) [3.21] | 0.00 / 0.61 | 0.40 / 1.00 / 0.00 |
| 0.8 (-0.2) [1.29] | 0.00 / 0.79 | 0.31 / 0.99 / 0.00 |
| 1.4 (+0.4) [4.19] | 0.00 / 0.45 | 0.09 / 1.00 / 0.00 |

Frame: symmetric-orthogonalised AO ("Loewdin") spin orbitals, as in dual-cert, so the operator coefficients are comparable across geometries. m = 56 failed (solver).
Every transferred slice is valid by construction (it is just an operator subspace); validity was also checked as bound <= E_FCI.
The loss of transfer with distance is the dual-cert story again (the useful subspace rotates with geometry).

## 5. Larger systems

Clarabel needs a dense Hessian block of size (d(d+1)/2)^2 per PSD cone: the H6 blocks (306 x 306) would need ~17 GB and were OOM-killed; the pivot
reduction plus SCS (tol 1e-5, so ~0.01 mEh noise) works. Results (`results/blk_H6_1.0.log`, `results/or_scs_H6_blk.log`):

* full T2 (M1+M2): 0.080 mEh above the bound, i.e. 99 % of the 8.2 mEh DQG gap;
* the single block M1 (dNa = 0) alone: 0.713 mEh, 91 % of the gap, in 107 s;
* slices of that block with the top-m dual directions (dual rank 78 of 300): m = 8 .. 96 recover 0.001 .. 0.009 (nothing; m = 128 was OOM-killed, so the threshold, if any, is above 32 % of the block); scalar cuts nothing.
* so on H6 the T2 content is concentrated in one block but a rank-<=96 slice of it does nothing: the H4 "40 dimensions" do not scale as a fixed number (or as a fixed 5-10 %).
  (The H6 sweep reuses the H4 pipeline with SCS; fractions carry ~0.01 noise.)

## 6. Novelty position (search done 2026-12-03; "verified" = I saw the title/abstract text in a search result, not that I read the paper)

* T2 / partial three-positivity as the route to chemical accuracy in v2RDM: Erdahl 1978 (T1/T2 origin, per the text of arXiv:1207.0541, verified second-hand);
  Mazziotti, "Variational two-electron reduced-density-matrix theory: partial 3-positivity conditions for N-representability", Phys. Rev. A 71, 062503 (2005)
  (verified via OSTI abstract; includes the T2 and lifting conditions); a companion on full 3-positivity (OSTI 20857689, verified abstract).
* Cost/failure of three-particle conditions: Li, Liebenthal, DePrince, arXiv:2109.14384 (verified abstract: failures persist under full 3POS); DePrince tutorial review,
  arXiv:2310.10746 (listed, not read).
* Closest "cut" literature found: arXiv:2611.11707, "Integer electron-count cuts in variational 2-RDM theory II" (title seen only: cutting planes added to the SDP, real-space pair-density
  representability; different cuts, not checked further). No hit for learned/greedy constraint generation over three-body operators for v2RDM or for transferring such cuts; absence from two
  web searches is weak evidence, not proof of novelty. Zhao et al. 2004 and the idea-1 related-work items are carried over from `moonshot-litcheck.md` and were **not re-verified** here.
* What this adds is negative and mechanistic: with the 3-RDM as a free lifted variable, scalar `<O+O> >= 0` cuts do nothing until the slice dimension is a sizeable fraction of the block (the slice
  threshold at ~38 % of one block on H4), so "a handful of learned operators" does not reproduce T2.

## 7. Caveats

* Minimal basis, closed-shell, 1-D geometry paths; H4 and H6 chains only, no molecules (LiH/H2O not run).
* Solver-accuracy bounds (Clarabel `optimal_inaccurate` ~ 1e-6 Eh; SCS 1e-5) are not rigorous certificates; the dual-cert style margin/Cholesky check was not applied to T2 slices.
* The oracle ranking uses the interior-point (max-rank) multiplier; a different dual in the optimal face (or a better selector) might need fewer directions. Not explored.
* "T2" here is M1/M2 on B = a+a+a; it is not Zhao's exact T2 matrix (see section 1).
* Percentages of "the T2 dimension" depend on the denominator: 432 = both matrices, all classes, after null removal; 224 = one operator space; 84 = the single block that matters.
* The cut-count criterion for scalar cuts is measured on one H4 geometry for the greedy and oracle runs; transfer on five geometries.

## 8. Productizing in Rust

A T2 block is an affine map of (D, Gamma3) with a few hundred nonzeros per row: `tensor_program` would assemble it, and a Davidson lowest-eigenpair separation
oracle replaces the dense `eigh`. But the measured structure says the win is not "a few cuts": either the full block (r^9) or a ~40-dimensional PSD slice found by a prior
full solve. The first-order spectral-bundle solver idea from dual-cert would be the way to make the slice cheap, and a transferable slice would need a geometry-conditioned
subspace (|dR| <= 0.1 A held at 65 %).

## Reproduce

```
run=/home/user/ferric-ml/ms-nrep-cuts   # run.sh / run_scs.sh in this directory set the paths
./run.sh verify_t2.py                                    # maps vs Fock space
./run.sh t2gap.py H4 1.0                                 # DQG, DQG+T2 (about 4 min)
./run.sh cutgen.py H4 1.0 1 60 scalar                    # greedy scalar cuts
./run.sh oracle.py H4 1.0 100,108,116,124,128,144,160,176,192,224,256,320,432 dual
./run.sh oracle.py H4 1.0 4,8,12,16,24,32,40,48 dual M1:1
./run.sh transfer.py H4 1.0 1.1,0.9,1.2,0.8,1.4 M1:1 32,40
./run_scs.sh t2block.py H6 1.0 1 ; ./run_scs.sh oracle.py H6 1.0 8,16,24,32,48,64,96,128 dual M1:1
```
