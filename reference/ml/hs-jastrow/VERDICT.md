## Verdict: PARTIAL, leaning NO-GO as a competitive method (GO for the machinery only)

Against the brief's literal gate (rank <= 4: >= 90 % at Re and >= 80 % at 2 Re for H6, H2O and N2, q <= 8):

| gate item | result | pass |
|---|---|---|
| H6 / STO-3G | 94.9 % (Re), 99.1 % (2 Re) | yes |
| H2O / STO-3G | 97.1 % (Re), 96.7 % (2 Re) | yes |
| N2 / STO-3G, spin-summed J, free Phi | **76.5 % (Re), 74.4 % (2 Re)**; even full-rank J reaches only 78.4 / 76.0 % | **no** (ceiling, not rank) |
| N2 / STO-3G with post-Jastrow rotation `e^K` | 92.2 % (Re), 96.7 % (2 Re) at r = 4 | yes (the larger ansatz) |
| H6 / 6-31G (n = 12) | **82.2 % (Re)**, 95.0 % (2 Re) at r = 4; with `e^K`: 85.5 / 97.3 (one start each, MAXITER 1200); r = 6: 93.1 / 97.2 | Re fails the 90 % line, with or without `e^K` |
| H2O / 6-31G | 87.2 % at r = 4, Re only, one under-converged start | no (inconclusive) |
| NO-GO line (< 75 % at Re) | not crossed (N2 r = 4: 76.5 %, margin 1.5 points) | |
| q <= 8 | 1e-6 Eh agreement with the brute-force ansatz at Re needs q = 5-8; **1e-8 needs q = 9-12**; N2 2 Re r = 3 not converged at q = 12 | partly |

Why this is not a GO even where the gate passes:

* The passing STO-3G cases are tiny (H6: 400 determinants, n = 6) and rank 4 of n = 6 is already two thirds of
  full rank. The only larger test (H6/6-31G, n = 12) shows the trend: rank 4 falls to 82 % at Re and ~rank n/2
  is needed for > 93 %. The required rank grows with n, so "r <= 4, ~100 parameters" is not supported.
* Not competitive with the standard methods on the same systems at equilibrium: CCSD recovers 99.6 / 99.8 / 97.5 %
  (H6 / H2O / N2 STO-3G) and 98.9 % (H6, H2O 6-31G) vs rank-4 J-S 94.9 / 97.1 / 76.5 and 82.2 / 87.2 %; CISD is also
  above J-S for all three. The one regime where it wins is 2 Re, but only against CISD (strict bound) and against
  CCSD/CCSD(T) that overshoot FCI by 3-14 % (so are not energies one can use) or fail to converge (N2).
* The Jastrow does nothing in the orbital basis of `Phi`; it works only in a localised basis and the result is
  basis dependent (canonical MOs: 0 %). Spin-summed number Jastrows cannot reach N2's pi-system correlation.
* The spin-resolved variant looks excellent at 2 Re (N2 96.9 % at rank 1) but that state has <S^2> = 2.89, so it is
  a symmetry-broken energy, not a singlet.
* The HS/NOCI evaluation itself works and is exact: it matches the FCI-basis evaluation to 1e-13 Eh and the
  brute-force ansatz to 1e-8-1e-11 Eh. But K = q^r reaches 729-20736 determinants for ranks 3-4 here, more than the
  FCI space of these toy problems, so no demonstrated advantage; the only advantage shown would be at large n
  (not measured).
* Novelty: not established (HS-decoupled Jastrow/Gutzwiller trial functions and orbital-space Jastrows exist;
  see Prior work). I found no prior *low-rank + deterministic GH/NOCI* molecular method, from a handful of web
  searches only.

What I would do next if continuing: (1) test H2O/6-31G and N2/6-31G (or cc-pVDZ) with a CAS-sized FCI, since
the minimal-basis wins do not predict the larger-basis behaviour; (2) optimise directly at fixed q (the finite-q
state is a valid NOCI variational ansatz with fewer than q^r effective degrees); (3) if the `rot` ansatz is the
interesting one, check it is not just a re-parametrised orbital-optimised method (test vs OO-CISD/OO-CCD).

### What productizing in Rust would take
A Rust version needs: batched complex Thouless/Lowdin transition-density kernels (K^2 pairs, each O(n^3) + J/K
builds from the integral tensor; exploiting that `S_KL` depends on node differences and node-reflection symmetry
(t -> -t is complex conjugation) halves the work), an analytic gradient through the NOCI energy for lam, v, C
(the brute-force gradients here give the formulas: cofactors of C and the diagonal D in the determinant basis map to
the HS sum), an optional orbital-rotation gradient from transition RDMs, and a `ferric-python` entry returning
`(E, parameters)`. On the evidence above I do not recommend doing it before the 6-31G / larger-basis questions in (1)
are answered; the cost is only worthwhile if rank stays <= 4 at n >> 12, which the H6/6-31G data argue against.

Reproduce the headline numbers: `cd reference/ml/hs-jastrow; source /home/user/ferric-ml/env.sh; $PY run_gate2.py data/x.jsonl H6:sto-3g H2O:sto-3g N2:sto-3g` (VARIANTS=hf,orb,rot), `$PY run_refs.py H6:sto-3g H2O:sto-3g N2:sto-3g`, `$PY run_hs.py data/hs.jsonl H6:sto-3g:1.0:3`, `python3 summarize.py; python3 make_tables.py; python3 build_readme.py`.
Caveats: the container restarted twice; the H6/6-31G `rot` rows are single-start and the H2O/6-31G row single-start 600 iterations. Results are lowest-found of L-BFGS local minima (lower bounds on what the ansatz can do); one geometry per system; CCSD uses density-fitted reference integrals; STO-3G/6-31G only; box was shared and loaded.
