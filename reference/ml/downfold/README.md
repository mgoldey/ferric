# Transferable downfolded Hamiltonians (moonshot #5) -- WORK IN PROGRESS

Status: gate 1 (non-learned second-order downfolding) measured; gate 2 (learning) pending.
Verdict: pending (this file is written incrementally; see git log for the last update).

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
