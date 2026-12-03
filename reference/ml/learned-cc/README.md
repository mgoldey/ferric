# Exact-constraint learned coupled cluster (prototype)

STATUS: write-up in progress; verdict section is filled in when the experiment finishes.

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
