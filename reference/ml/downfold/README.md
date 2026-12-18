# Transferable downfolded Hamiltonians (moonshot #5) -- WORK IN PROGRESS

Status: complete for the overnight budget. Verdict at the end.

## Prior art and novelty position

Verified = I opened the abstract page this session; unverified = recalled from memory / search snippet only.

* Liang, Kowalski, Yang, Bauman, "Effective many-body interactions in reduced-dimensionality spaces
  through neural network models", arXiv:2407.05536 (Phys. Rev. Research 6, 043287) -- VERIFIED (abstract).
  Neural networks learn CC-downfolded (DUCC-type) effective Hamiltonians in small ACTIVE spaces, trained on
  a few geometries of H2O and HF, interpolating/extrapolating in geometry. This is the closest prior work
  and it already covers "learn the dressing, run a solver in the small space". Follow-up "Tangent model",
  arXiv:2501.15792 -- snippet only, unverified.
* Zhang, Venturella, Chen, Zhu, arXiv:2606.12326 -- VERIFIED (abstract): transferable ML of Kohn-Sham
  Fock matrices with a minimal->large-basis "downfolding"; target is mean-field one-electron, not a
  correlated many-body operator.
* Reduced-basis ML Hamiltonians (arXiv:2504.01187) and an EPFL thesis on indirect learning of minimal-basis
  effective Hamiltonians -- search snippets only, UNVERIFIED.
* DUCC (Bauman, Kowalski et al., 2019-; J. Chem. Phys. 151, 014107 and later) , CT-F12 (Yanai, Shiozaki,
  JCP 136, 084107 (2012); Torheyden, Valeev 2008), canonical transformation theory (Yanai, Chan, JCP 124,
  194106 (2006)), DSRG (Evangelista 2014), density-based basis-set correction (Giner, Toulouse 2018),
  MOB-ML (Welborn, Cheng, Miller 2018): cited from memory, venues/years NOT re-verified here.

Novelty: NOT claimed for "learn a downfolded Hamiltonian" (Liang et al.). What may differ here is
(i) Q = the part of a larger ONE-PARTICLE BASIS outside P (basis-set incompleteness, not active-space
selection), (ii) a closed-form second-order (MP1-amplitude) generator instead of CC amplitudes, and
(iii) per-atom transferability. Whether (i)-(iii) are new was not established beyond the searches above.


## Method (what was actually built)

All code is numpy only, in this directory; everything is spin-orbital, exact integrals from
`ferric.AoIntegrals`, own RHF (matches `run_rhf` to 1e-12 Eh).

1. `nocomm.py`: a normal-ordered operator algebra (Wick product / commutator of operators with
   0..k-body parts, vacuum = the HF determinant, any output rank). Checked against dense Jordan-Wigner
   Fock-space matrices: `test_nocomm.py` gives AB and [A,B] errors of 2e-14 for random rank-0/1/2
   operators with 3- and 4-body output retained.
2. `lib.py`: spin-orbital CCSD (Stanton-Gauss) for a generic normal-ordered (e0, f, v) (non-diagonal f,
   f_ov != 0), checked against `ferric.run_ccsd`: 4e-7 Eh (STO-3G), 3e-6 (6-31G), 1.4e-4 (cc-pVDZ);
   the residual is ferric's RI auxiliary basis (`run_ccsd` needs one), mine uses exact integrals and
   is the reference everywhere below. `python3 t_ccsd.py`.
3. `downfold.py`: P = all occupied HF spin orbitals + the k lowest canonical virtuals of the large basis
   (DUCC-style, Fock-invariant); Q = remaining virtuals. sigma = T_ext - T_ext^+, with T_ext the
   amplitudes having at least one Q index (doubles; singles too when CCSD amplitudes are used).
   `MP1` amplitudes = first-order (closed form); `ccsd` = converged full-space CCSD amplitudes.
   H_eff = P [H + [H,s] + 1/2[[H,s],s] + ...] P, BCH to `nested` orders, truncated to two-body after
   every commutator (the HF-normal-ordered truncation = the cumulant closure of the brief).
   Then CCSD *in P* on (e0', f', v'), compared with full-space CCSD, same code, same integrals.
4. Sanity: e0'-e0 equals the external MP2 energy (nested>=2); on H2 (2 electrons, FCI exact)
   with exact amplitudes and the 3-body terms kept, FCI-in-P of H_eff reproduces full FCI to 0.001 mEh
   (`exp_3body.py`), so the algebra and the unitary decoupling are right.

Reproduce (from this directory, `source /home/user/ferric-ml/env.sh`):
`$PY exp_gate1.py h2o cc-pvdz 2,4,6,8,10 4`, `$PY exp_gate1.py hf cc-pvdz 1,3,6,8 4`,
`$PY exp_ablate.py h2o cc-pvdz 2,4,8`, `$PY exp_3body.py 6-31g 0.74 1,2 4`.

## Gate 1 results (non-learned), equilibrium geometries, cc-pVDZ, errors vs full CCSD in mEh

"gap" = E_full - E_P (CCSD in P with the bare Hamiltonian). "dMP2" = the composite baseline
CCSD(P) + [MP2(full) - MP2(P)], which a reader must compare against: it is free and is the
well-known composite scheme.  H_eff column = MP1 generator, BCH to 4th order (`nested=4`).

| system | k virt in P (of N) | gap | recovered by H_eff | H_eff error | dMP2 error |
|---|---|---|---|---|---|
| H2O | 2 (of 19) | 207.4 | 99.9% | +0.28 | +8.45 |
| H2O | 4 | 181.1 | 100.1% | -0.24 | +1.21 |
| H2O | 6 | 132.7 | 99.9% | +0.07 | +1.32 |
| H2O | 8 (6-31G size) | 104.9 | 99.8% | +0.23 | +2.82 |
| H2O | 10 | 93.8 | 99.6% | +0.40 | +2.99 |
| HF  | 1 (of 14) | 206.8 | 100.1% | -0.16 | +4.72 |
| HF  | 3 | 173.3 | 100.2% | -0.34 | -0.79 |
| HF  | 6 | 118.1 | 100.0% | +0.02 | +2.41 |
| HF  | 8 | 84.2 | 100.1% | -0.06 | +3.00 |

(log: `results_gate1_*.json`.)  Observations, all measured here:

* (a) of the brief (>=90% of the gap, error <= 1.5 mEh) is met for every k at equilibrium, by a wide margin,
  with the MP1 generator. The recovered-percent metric alone is weak: the free dMP2 composite already
  reaches 96-100% of the gap; the discriminating number is the absolute error, where H_eff is
  0.1-0.4 mEh against 1-8 mEh.
* Using converged CCSD amplitudes for sigma is WORSE (-2 to -5 mEh, overshoots): double counting between the
  external amplitudes and the CCSD solved in P. The MP1 generator is the better choice, not just the cheaper one.
* BCH order matters: nested=1 is wrong by ~2x the external MP2 energy (hundreds of mEh), nested=2 is
  within 1-3 mEh, nested 3-4 within 0.5 mEh; the series is not monotone (errors +-0.3 mEh between
  orders 3 and 4).
* Which part of the dressing carries the energy (`exp_ablate.py`, H2O): at k=2 the constant e0' alone gives
  -0.30 mEh, f' and v' add little; at k=4 and 8 e0' alone leaves -6 mEh and the two-body dressing is
  needed (e0'+f'+v' gives -0.24 / +0.23), so the learnable operator is not trivial for k>=4.

More molecules (same protocol, `logs/gate1_*.log`; N2 and NH3 re-run after a container restart with k as shown):

| system | k | gap | H_eff error (MP1, nested 4) | dMP2 error |
|---|---|---|---|---|
| NH3 | 3 (of 24) | 194.3 | +1.14 | +14.38 |
| NH3 | 6 | 160.5 | +0.29 | +5.88 |
| NH3 | 10 | 93.5 | +0.57 | +3.99 |
| N2  | 3 (of 23) | 234.4 | +2.15 | -8.75 |
| N2  | 7 | 192.6 | +0.15 | -7.80 |
| N2  | 11 | 101.7 | +1.58 | +5.85 |

N2 (triple bond, MP2 error vs CCSD already small here) misses the 1.5 mEh bar at k=3 and k=11; every other
equilibrium entry passes.

## Where it breaks: stretched water (`exp_ablate.py h2o_s ...`, O-H = 1.5 and 1.9 A, errors in mEh)

| geometry | k | H_eff e0'+f'+v' | dMP2 |
|---|---|---|---|
| O-H 1.5 A | 2 / 4 / 8 | +6.46 / +5.77 / +3.30 | -9.36 / -21.0 / -3.51 |
| O-H 1.9 A | 2 / 4 / 8 | +19.0 / +17.4 / +3.42 | -34.7 / -41.9 / -12.3 |

The RHF HOMO-LUMO gap is 0.06 Eh at 1.5 A: first-order amplitudes are not a good generator when the
reference is bad. The method fails the 1.5 mEh bar there (it still beats the composite baseline, but both are
useless); a perturbative generator cannot be expected to fix static correlation. Not tested: any
multireference solver in P (CASSCF/HCI), which was the "solver-agnostic" selling point.

## Three-body neglect (H2 / 6-31G, 2 electrons, FCI exact; `exp_3body.py 6-31g 0.74 1,2 4`)

Error of FCI-in-P with H_eff, vs full FCI (mEh), k=1 / k=2:

| generator | two-body H_eff | with 3-body terms kept |
|---|---|---|
| MP1 amplitudes | +1.51 / +1.24 | +1.72 / +1.43 |
| exact (CCSD = FCI) amplitudes | -0.48 / -0.42 | -0.001 / -0.000 |

So with exact amplitudes the three-body neglect is ~0.45 mEh on a 13-19 mEh gap; with MP1 amplitudes the
amplitude error (1.2-1.5 mEh, ~8% of the gap, for 2 electrons) dominates and keeping 3-body terms does
not help. This is a 2-electron system; I could not afford the 3-body tensors (n^6) for water.
Note the H2 MP1 error (8% of the gap) is much larger than for water (0.1-0.3%), so the water numbers
probably include a favourable cancellation between the second-order generator and the CCSD solve in P;
I did not isolate that.

## Gate 2: learning the dressing

Setup (`local.py`, `exp_learn_data.py`, `exp_learn.py`): C2v-deformed H2O (r, theta), cc-pVDZ,
k=2 (P = occupied + 2 virtuals = 7 orbitals, bare-P error ~205 mEh). P is given a local orthonormal basis:
the 7 minimal AOs (O 1s,2s,2p; H 1s) projected onto P and Loewdin-orthonormalised, so labels and phases
are continuous in geometry. H_eff and the bare H are converted to plain (non-normal-ordered) spatial
(const, h, (pq|rs)); dH = H_eff - H_bare. Ridge (closed form) from polynomial features of (r, theta) to every
element of (dconst, dh, dG), 10 training geometries, 4 interior held-out, 2 extrapolated.
Metric: energy of SCF+CCSD in P with H_bare + dH_pred minus the same with the true dH.

| features | held-out (4) learned-vs-true H_eff | extrapolated r=1.15 / 0.82 |
|---|---|---|
| linear, alpha 1e-6 | +0.09, +0.53, -0.15, -0.27 | -4.20 / -2.01 |
| quadratic, alpha 1e-6 | -0.009, +0.001, +0.011, -0.009 | -0.23 / +0.05 |
| quadratic, alpha 1e-3 | +0.05, +0.07, +0.06, -0.02 | -0.38 / -0.03 |

(mEh; `results_learn_k2.log`.) Relative error of the predicted dH vector: 0.1% (interior), 1.3% (extrapolation).

This passes the brief's 0.5 mEh test easily, but it is a WEAK test and should not be read as a result about
transferable models: it is a 6-parameter smooth interpolation over a 2-parameter family at one molecule,
the true bare H_P (which needs the big-basis orbitals) is used at test time, and the dressing was computed in
a basis defined from the full-basis HF. A real "run the small basis" workflow needs the bare small-basis
operator in the SAME local basis without ever solving the big basis; this was not built.

## Locality / transfer (stretch; `exp_dimer.py 6-31g 2.9`, water dimer, k=4, 6-31G, `results_dimer_631g.txt`)

* Largest |dh| element: 0.214 within a monomer, 0.034 across monomers (O..O 2.9 A). dG: 0.055 within a
  monomer, 0.008 for three-index-on-one-monomer blocks, 0.0006 for (AA|BB) blocks. Dressing is
  mostly local but the cross blocks are not negligible at hydrogen-bond distance.
* The dressing of a monomer embedded in the dimer differs from the isolated-monomer dressing by 6.6% (dh) and
  6.7% (dG) in relative norm.
* Energy: dimer CCSD in P with the TRUE dimer H_eff errs +2.86 mEh vs full dimer CCSD (the k=4 6-31G model
  space is simply small); replacing it by the sum of two isolated-monomer dressings (block diagonal) gives
  +3.65 mEh, i.e. 0.8 mEh extra (target 0.5): transfer of per-molecule dressings costs ~0.8 mEh on a
  7.5 mEh interaction energy, not a pass.
* H2O -> NH3 / HF transfer of atom blocks: NOT done.

## Verdict: PARTIAL (leaning GO for the non-learned operator, not shown for the learned/transferable part)

* Gate 1 (non-learned): PASS at equilibrium for H2O and HF (all k) and NH3; N2 is borderline (2/3 k pass);
  FAILS on stretched bonds. Error 0.1-0.5 mEh typical, vs 1-14 mEh for the free composite baseline
  CCSD(P)+MP2(full)-MP2(P). Real, but the strongest competitor (composite delta-MP2) is not far behind for
  large k, and the gate's "% of gap recovered" criterion is almost vacuous (>=96% by delta-MP2 alone).
* Gate 2 (learning): geometry-interpolation passes (<=0.01 mEh interior), extrapolation 0.2-0.4 mEh with
  quadratic features, but the test is easy (see caveats); atom/pair transfer is only partially tested
  (monomer->dimer: +0.8 mEh extra, over the 0.5 target).
* Novelty: weak. Liang/Kowalski/Yang/Bauman (arXiv:2407.05536, verified) already learn DUCC-downfolded
  effective interactions for H2O and HF across geometries. Open differentiators (basis-set Q instead of active-space
  Q; closed-form MP1 generator; per-atom transfer) were not shown to be new, only to work at this scale.
* Cost reality: building H_eff here needs the full big-basis HF + MP1 amplitudes + O(N^5-N^6) commutators
  (20-150 s per molecule in numpy), i.e. it is at least MP2 cost per training point. The payoff is only
  in a trained model that skips that. It was never shown that a model can predict dH for a molecule it was not
  trained on at all (new atom types or new bonding).

## What productizing in Rust would take

Reuse `ferric` integral transforms; implement the normal-ordered one/two-body commutator algebra as ~6
fixed einsum kernels (the generic Wick engine here enumerates them; extract them for [A2,B2]->{0,1,2}); an
anti-hermitian sigma from MP1 amplitudes (RI-MP2 amplitude machinery exists); a P-space solver on a generic
(e0,f,v) (the repo's CCSD assumes integrals from orbitals, so an FCIDUMP-style entry point is needed:
`ferric.fcidump` is the natural carrier; dressing is not 8-fold symmetric, so the format must tolerate that).
Then a learning pipeline on top; none of that is in this branch.

## Files

`nocomm.py`, `test_nocomm.py`, `lib.py`, `t_ccsd.py`, `downfold.py`, `downfold2.py` (projected-AO model
spaces; with a first-order P-Q Fock decoupling that diverged, "kappa=True": do not use; without it H2O
dz-projected P gave -0.2 mEh), `local.py`, `densefock.py`, `exp_*.py`, `results_*`, `logs/`.
Commit hash of the final state: see `git log`.
