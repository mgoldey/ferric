# Transferable downfolded Hamiltonians (moonshot #5) -- WORK IN PROGRESS

Status: gate 1 measured on H2O and HF (NH3, N2 running); gate 2 (learning) running. Verdict section is at the end and is updated last.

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
