# Exact-constraint learned coupled cluster (prototype)

VERDICT: **PARTIAL** (see Verdict). All numbers below come from scripts in this directory.

## Method
Numpy spin-orbital CCSD in the T1-transformed picture (`lcc.py`), quadratic T2*T2 doubles terms split
into 5 classes (ladder, occ-dress, vir-dress, ring-direct, ring-exchange) with weights `w`.
All-ones = CCSD.

Two-electron exactness subspace (derived numerically, `nullspace.py`; rank 2 from random general
two-electron Hamiltonians, same rank from physical H2/HeH+/He in `physical_2e.py`):

    w_ladder = 2 w_occ - 1        w_vir = (w_ringdirect + w_ringexch)/2

Free coordinates beta = (w_occ, w_rd, w_rx): CCSD = (1,1,1). DCSD is taken as (1/2, 1, 0), i.e.
weights (0, 1/2, 1/2, 1, 0): no quadratic ladder, halved dress terms, direct ring only, exchange ring
removed. CAVEAT: this is my identification (the member with w_rx=0, w_occ=w_vir, w_rd=1), not a
bit comparison with an independent DCSD code; it is verified exact for 2 electrons.
Functional weights (`family.make_extra`): each free direction gets an orbital-invariant operator
phi(M)=M(M+s0)^-1 of the occupied/virtual amplitude-density matrices applied to that direction's
contribution; on 2 electrons that is a scalar times a combination that vanishes, so exactness is kept.

## Verification (reproduce: `python checks.py`, `python physical_2e.py`, `python nullspace.py`)
- w=1 vs ferric run_ccsd (RI ERIs, exact-SCF Fock, frozen core): H2O 1.0e-10, H2O x1.5 8.5e-10,
  NH3 1.2e-10, HF 9.8e-11 Eh; (T) vs run_ccsd_t within 2.3e-11..8.3e-11.
- CCSD and DCSD vs FCI on H2, HeH+, He (6-31G, 6-31G**, R up to 6 A): |error| < 3e-12 Eh.
- General 2-electron random Hamiltonians: CCSD - FCI ~1e-14.
- Orbital invariance (random occ-occ/vir-vir rotations), CCSD/DCSD/global/functional: <6e-12 Eh.
- Exact additivity of two non-interacting HF fragments with delocalised orbitals: |dE| <= 5e-12 all members.
- Real HF...HF at 50 A: dE = -6.5e-7 for CCSD itself (physical), other members differ from CCSD by 4e-8.

## Data
6-31G, frozen core, FCI = ferric run_casci in the same active space (virtuals dropped where needed:
N2 14, F2 12 orbitals; FCI up to 4M determinants). Train: H2O, HF, BH, N2, H4, H6 at 1.0/1.5/2.0 Re.
Held out: H2O 1.25/1.75/2.25/2.5, N2 1.25/1.75, CH2, NH3, C2, F2, H8. (`dataset.py`; `experiment.py`)

## Reproduce
`cd reference/ml/learned-cc; export OPENBLAS_NUM_THREADS=1` (ferric env as in COMMON.md), then
`python nullspace.py`, `python physical_2e.py`, `python checks.py results/main.json` (oracles,
invariance, extensivity), `python experiment.py` (FCI cache on first use is slow: N2/C2/H8 take
4-25 min per point; the fit+evaluation then takes ~50 min under load; writes `results/main.json`),
`python summarize.py` (tables below). Fit: soft-L1 least squares of E_method-E_FCI (mEh) over the 18
train points, finite-difference gradients with warm-started amplitudes.

## Results (mEh error vs FCI, same active space; "FAIL" = CC did not converge)
Fitted global weights (ladder, occ, vir, ring-d, ring-x) = (0.341, 0.671, 0.804, 1.173, 0.435)
(beta = (0.6705, 1.1726, 0.435)). Functional fit: beta=(0.275,0.731,0.184), gamma=(0.474,0.457,0.062),
s0=0.2 (s0 chosen by leave-one-molecule-out CV on train only, over {0.05, 0.2}; lam=3).

| set | CCSD | CCSD(T) | DCSD | global fit | functional |
|---|---|---|---|---|---|
| train MAE (18 pts) | 5.36 (1 FAIL) | 2.53 (1 FAIL) | 2.11 | 0.78 | 0.46 |
| held-out MAE, all 22 | 12.14 | 17.16 | 4.34 | 3.72 | 3.42 |
| held-out MAE, excluding C2 (secondary, chosen after seeing C2 is multireference) | 11.01 | 16.57 | 2.55 | 1.46 | 1.32 |

Non-parallelity error (max-min error over the curve, all points of the curve incl. train points):
H2O 14.4 / 44.9 / 4.4 / 2.9 / 4.4 (CCSD / (T) / DCSD / global / functional);
N2 CCSD and (T) n/a (the 2.0 Re point FAILs), DCSD 9.1, global 1.5, functional 4.5;
H8 119 / 138 / 5.6 / 3.9 / 0.9; H6 17.7 / 22.0 / 3.4 / 1.5 / 0.4; C2 40 / 52 / 47 / 46 / 46.
Per-point table: `python summarize.py` (saved in results/main.json).

Leave-one-molecule-out (fit never saw the molecule, whole curve evaluated):
H2O: MAE CCSD 5.4, (T) 10.2, DCSD 2.0, global 1.3, functional 0.8; NPE 14.4 / 44.9 / 4.4 / 4.2 / 2.6.
N2 : MAE CCSD 15.5 (1 FAIL), DCSD 5.8, global 4.3 with 2/5 points NOT CONVERGED, functional = global
(fit drove gamma to 0). So the out-of-molecule N2 result is a convergence failure, not a win.

## Verdict against the brief's criteria
- GO: held-out MAE <= 1/3 CCSD: global 3.72/12.14 = 0.31 PASS. <= 0.75 x DCSD: 3.72/4.34 = 0.86 FAIL
  (functional 0.79 FAIL). Excluding C2: 0.57 / 0.52 pass, but that exclusion is post hoc.
- NPE <= half of CCSD(T)'s on N2 and H2O: H2O passes by a wide margin (2.9 vs 44.9, global; (T) is
  badly wrong on the stretched side); on N2 the comparator CCSD/(T) did not converge at 2.0 Re and the
  leave-N2-out fit also failed to converge, so NOT demonstrated.
- STRONG GO (equilibrium within 0.5 mEh of CCSD(T)): FAIL (e.g. H2O -1.1, HF -1.3, N2 +1.3 vs (T)
  0.5/0.4/1.7). Global-fit weights trade equilibrium accuracy for stretched accuracy.
- NO-GO (nothing beats DCSD OOS by >10%): not triggered (global is 14% better overall, 43% excl. C2).
=> **PARTIAL.** A 3-parameter two-electron-exact, extensive, orbital-invariant family fit on 18 points
beats CCSD ~3x and DCSD modestly out of sample at identical cost, and is far better than CCSD(T) on
stretched/multi-bond curves (where (T) diverges: H8 -137, N2 -54, H2O -44 mEh). It does not reach
(T) accuracy at equilibrium and fails on strongly multireference C2 (all methods |err| > 20 mEh).
The amplitude-dependent functional is NOT shown to help: out-of-sample gain over the global fit is
8% (3.42 vs 3.72 mEh, likely within noise), its LOMO-CV error (3.2 mEh at best s0) is large, it collapsed
to zero on leave-N2-out, and with 18 points and 6 parameters over-fit risk is real.

## Novelty position
Per moonshot-litcheck.md: pCCSD (Huntington-Nooijen 2010), DCSD (Kats-Manby 2013 and follow-ups),
ACP/ACCD and SCS-type fitted variants are the prior art for hand/fit-parameterised quadratic-term
families; ML-for-CC work (DDCC, MoLe) predicts amplitudes/energies, not equation weights. The
literature check found no paper learning diagram weights or amplitude-dependent weights under
two-electron-exactness constraints, but that is "not found" (weakly verified), not "absent". Here the
global 3-parameter family is close to the pCCSD/DCSD design space (its main new content is the
numerical null-space derivation and fitting to FCI), so the novelty rests on the functional part,
which this prototype does not show to be useful.

## Caveats
- 6-31G only, small frozen-core spaces (some with highest virtuals dropped: N2 14, F2 12 orbitals);
  transfer to larger bases and to real reaction energies is untested; train set is only 6 systems.
- My DCSD = the symmetric member (0, 1/2, 1/2, 1, 0) of the exact family; not compared line-by-line with
  an independent DCSD code. Singles are treated via T1-dressed integrals; energy expression = CCSD's.
- Functional operator uses spin-orbital amplitude-density matrices (orbital-invariant, extensive; checked
  numerically, not proven for arbitrary s0). Only s0 in {0.05, 0.2}, lam=3 tried.
- CCSD failed to converge at N2 2.0 Re (DIIS, 200 its); CCSD(T) shares that failure. No other failures.
- The N2 2.0 Re training point (DCSD/global converged) and FCI Davidson convergence were not otherwise audited.
- Train and held-out sets share the same basis and bond-stretch families; "held-out" molecules (CH2, NH3,
  F2, H8) resemble training ones, C2 is the only truly different regime.

## Productizing in Rust
Spin-adapted closed-shell version of the five classes (the ladder/ring/dress contractions already exist in
ferric's CCSD; the weights multiply their outputs, ring-direct/exchange need the two spin-adapted ring
contractions separated), T1-dressed integrals as in the existing CCSD, weights as a config. Gradients/Lambda
via the existing FixedPoint adjoint. The functional variant additionally needs the occ/vir amplitude-density
matrix functions (small eigendecompositions) per iteration. Cost = CCSD. Before doing this: more training data
(larger bases, CCSDT references) and evidence that the functional beats the global fit.
