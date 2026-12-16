# Frozen polarized atomic orbitals with density fitting: a Python prototype

A frozen-PAO SCF, the dual-basis correction back to the full basis, and
attenuated MP2 on the corrected orbitals, written in numpy on
`ferric.AoIntegrals`. It answers one question before any Rust is written: how
much accuracy does a fixed, atom-blocked, minimal-size orbital space cost, and
how much of it does one full-basis Fock build recover?

The timings here are numpy's and say nothing about ferric's speed. The
operation counts are what carries over.

## What you need

- A release build of the ferric Python bindings (`cargo build --release -p
  ferric-python`, see CONTRIBUTING.md), numpy, scipy, pytest.
- `AoIntegrals.overlap_with(other_basis)`, added for this prototype: the cross
  overlap between the large basis and STO-3G, which the minimal-basis PAO
  builders project through.

```
cd prototypes/pao_df
OPENBLAS_NUM_THREADS=1 python -m pytest -q test_pao_df.py
OPENBLAS_NUM_THREADS=1 python pao_df.py                  # the tables below
OPENBLAS_NUM_THREADS=1 python pao_df.py --extra 3        # +3 PAOs per atom
```

## The method

1. **Freeze the PAOs.** For each atom A, solve `M_A v = λ S_AA v` on A's own
   AO block and keep the `n_A` largest (`n_A` = 1 for H, 5 for C–Ne, 9 for
   Na–Ar, plus `--extra`). The coefficient matrix A (N × M) is block-diagonal
   by atom. `M_A` comes from one of three sources:
   - `projected`: atom A's own STO-3G functions projected into the large
     basis. No SCF at all.
   - `minimal`: the STO-3G RHF density as A's functions see it,
     `S_A,min P_min S_min,A`.
   - `oracle`: the converged full-basis density, `S_A P S_A`. Not a method,
     since it needs the answer. It was meant as a bound, and it is not one:
     the density's dominant directions on an atom are not the
     energy-optimal PAOs (see the results).

   `M_A` has rank about the minimal count for all three, so PAOs added with
   `--extra` are null-space directions of `M_A`, whatever `eigh` returns.
2. **Transform the fit once.** `B^P_pq = Σ A_μp A_νq B^P_μν` is
   `ints.df_mo(aux, A, A)`. Every exchange build after that costs
   `2 naux M² nocc` multiply-adds, against `2 naux N² nocc` in the AO basis.
3. **SCF in the PAO space** with DIIS (`df_rhf`, the same code that runs the
   full-basis reference).
4. **Correct to the full basis.** One full-basis Fock build of the PAO
   density, one diagonalization:
   `E_db = E[P0] + Tr[(P1 − P0) F[P0]]`. `E[P1]` costs one more Fock build and
   is variational.
5. **Attenuated MP2** (erfc(ωr)/r, ω = 0.42 Å⁻¹, correlation only) on the
   eigenvectors of `F[P0]`, without counterpoise.

## What the tests pin

- The numpy DF-RHF equals `ferric.run_rhf(scf_jk="rijk")` with the same
  fitting basis to 1e-8 Ha.
- With every AO kept as a PAO, the PAO SCF and the corrected energy equal the
  reference to 1e-8 Ha.
- `E[P0]` evaluated in the full basis equals the PAO-SCF energy to 1e-9 Ha,
  because the fit is linear in the orbital pair. `E[P1]` lies above the
  reference, and the correction lowers the energy.
- `att_mp2_correlation` on canonical orbitals equals
  `ferric.run_attenuated_rimp2` to 1e-8 Ha.

## Results

Measured 2026-12-09 with `python pao_df.py [--extra k]`, aug-cc-pVDZ,
def2-universal-jkfit for J/K, aug-cc-pVDZ-RIFIT for attenuated MP2. Errors
are against the full-basis DF-RHF with the same fit, in mEh. N is the AO
count, M the PAO count; (N/M)² is the factor one exchange build shrinks by.

### Minimal PAOs (`--extra 0`)

| molecule | N | M | (N/M)² | source | PAO | +DB | E[P1] | iterations (ref) |
|---|---|---|---|---|---|---|---|---|
| water | 41 | 7 | 34.3 | projected | 190.3 | 31.1 | 25.5 | 9 (15) |
| | | | | minimal | 355.2 | 71.8 | 26.8 | 8 |
| | | | | oracle | 182.3 | 24.3 | 5.2 | 7 |
| methane | 59 | 9 | 43.0 | projected | 44.0 | 7.6 | 1.6 | 11 (12) |
| | | | | minimal | 338.8 | 50.2 | 12.6 | 10 |
| | | | | oracle | 364.0 | 53.1 | 12.4 | 10 |
| h2co | 64 | 12 | 28.4 | projected | 226.0 | 33.2 | 21.0 | 16 (17) |
| benzene | 192 | 36 | 28.4 | projected | 315.7 | 67.0 | 20.2 | 12 (15) |
| | | | | minimal | 1609.7 | 67.7 | 66.6 | 11 |
| | | | | oracle | 1755.9 | 68.3 | 70.2 | 10 |

### Larger PAO sets, `projected` source

| molecule | extra | M | (N/M)² | PAO | +DB | E[P1] |
|---|---|---|---|---|---|---|
| water | 1 | 10 | 16.8 | 129.4 | 29.1 | 15.2 |
| | 2 | 13 | 9.9 | 105.6 | 23.9 | 10.6 |
| | 4 | 19 | 4.7 | 56.3 | 9.5 | 2.5 |
| | 6 | 25 | 2.7 | 41.7 | 7.8 | 2.0 |
| methane | 4 | 29 | 4.1 | 24.3 | 4.0 | 0.8 |
| | 6 | 39 | 2.3 | 10.7 | 1.7 | 0.4 |
| benzene | 2 | 60 | 10.2 | 256.1 | 53.3 | 16.8 |
| | 4 | 84 | 5.2 | 122.7 | 19.4 | 6.0 |
| | 6 | 108 | 3.2 | 74.4 | 7.6 | 2.2 |

### S22 water dimer interaction energy, kcal/mol, no counterpoise

| route | extra | E_int HF | E_int HF + attMP2 |
|---|---|---|---|
| full basis | | −3.811 | −5.052 |
| projected + DB | 0 | −4.793 | −6.757 |
| projected + DB | 2 | −4.283 | −5.894 |
| projected + DB | 4 | −5.205 | −6.827 |
| projected + DB | 6 | −5.444 | −6.745 |
| oracle + DB | 6 | −3.661 | −4.967 |

## Findings

1. **Frozen PAOs of minimal size are far too crude.** The PAO-space energy is
   0.04–1.8 Eh above the full-basis energy. The dual-basis step recovers most
   of that, but 8–70 mEh remain, and `E[P1]` (one more full Fock build) still
   leaves 2–70 mEh.
2. **The interaction energy does not survive.** `projected + DB` misses the
   water dimer by 0.8–1.8 kcal/mol at the HF + attMP2 level, against an
   attenuated-MP2 target accuracy of a few tenths, and the other sources swing
   wider (oracle at extra = 4: +4.6; minimal at extra = 6: −5.7). The error is
   not monotone in the PAO size (extra = 4 is worse than extra = 2): the dimer
   and its monomers get differently bad PAO spaces. Oracle at extra = 6 lands
   within 0.1 kcal/mol, but with 11 mEh left in the water monomer's total
   energy that is cancellation, not accuracy.
3. **The source with no SCF beats both density-shaped ones.** `projected` (STO-3G functions
   projected into the large basis) is the best source almost everywhere;
   shaping the PAOs by a density, even the exact one, makes them worse,
   because the occupied density says nothing about the virtual-valence and
   polarization directions the SCF needs.
4. **The full-basis step caps the speedup, not (N/M)².** The correction needs
   one full-basis Fock build (two for `E[P1]`), the PAO SCF takes about as many
   iterations as the full one (7–18 against 12–17), and the full-basis SCF
   needs ~15 builds. With exchange dominant, the best case is about
   15 / (1 + 15/(N/M)²) ≈ 10× for `+DB` and ≈ 6× for `E[P1]` at minimal size,
   at an accuracy no one would accept; at extra = 6, where the errors approach
   a few mEh, (N/M)² is only 2–3.

So the frozen, density-shaped PAO route does not work as built. The next
question was whether that is the PAO idea failing or the freezing.

## Optimized PAOs (`pao_opt.py`)

`pao_opt.py` makes the PAO coefficients variational, which is the PAO-SCF of Lee
and Head-Gordon. It minimizes the PAO-space SCF energy over each atom's block
of A with L-BFGS, starting from the `projected` PAOs and re-converging the
PAO-space SCF (warm-started) at every step. At a converged PAO-space SCF the
orbital coefficients are stationary, so the gradient needs no response:
`dE/dA = 2 (F A P' − S A W')`, masked to the atom blocks. A test checks it
against central differences to 1e-8.

```
OPENBLAS_NUM_THREADS=1 python pao_opt.py              # ~4 min: the tables below
```

Measured 2026-12-09, same bases and fits as above, errors in mEh:

| molecule | extra | M | (N/M)² | PAOs | PAO | +DB | E[P1] | evaluations |
|---|---|---|---|---|---|---|---|---|
| water | 0 | 7 | 34.3 | frozen | 190.3 | 31.1 | 25.5 | |
| | | | | optimized | 8.1 | 1.09 | 0.18 | 151 |
| water | 1 | 10 | 16.8 | optimized | 5.3 | 0.78 | 0.14 | 270 |
| nh3 | 0 | 8 | 39.1 | frozen | 123.2 | 25.0 | 11.8 | |
| | | | | optimized | 9.4 | 1.18 | 0.17 | 100 |
| methane | 0 | 9 | 43.0 | frozen | 44.0 | 7.6 | 1.6 | |
| | | | | optimized | 7.2 | 0.84 | 0.11 | 38 |
| h2co | 0 | 12 | 28.4 | frozen | 226.0 | 33.2 | 21.0 | |
| | | | | optimized | 13.3 | 1.62 | 0.27 | 251 |
| h2co | 1 | 16 | 16.0 | optimized | 5.3 | 0.67 | 0.11 | 522 (cap) |
| benzene | 0 | 36 | 28.4 | frozen | 315.7 | 67.0 | 20.2 | |
| | | | | optimized | 50.4 | 6.02 | 0.88 | 208 |
| benzene | 1 | 48 | 16.0 | optimized | 37.6 | 4.72 | 0.71 | 522 (cap) |

"(cap)" means L-BFGS stopped at 500 iterations short of `gtol`, so those rows
are upper bounds on what optimization reaches.

S22 water dimer, kcal/mol, no counterpoise:

| route | extra | E_int HF | E_int HF + attMP2 |
|---|---|---|---|
| full basis | | −3.811 | −5.052 |
| frozen + DB | 0 | −4.793 | −6.757 |
| optimized PAO only | 0 | −3.695 | |
| optimized + DB | 0 | −3.811 | −5.037 |
| optimized + DB | 1 | −3.806 | −5.070 |

## Findings, optimized PAOs

1. **Freezing was the failure, not the PAO idea.** Optimized minimal PAOs
   are 7–13 mEh above the full basis for the small molecules (50 mEh for
   benzene), against 44–316 mEh frozen. After the dual-basis step the error
   is about 1 mEh per heavy atom (0.8–1.6 mEh small molecules, 6 mEh benzene),
   and `E[P1]` is 0.1–0.9 mEh.
2. **Interaction energies survive at minimal size.** Optimized minimal PAOs
   plus the dual-basis step reproduce the water dimer's HF interaction energy
   to 0.001 kcal/mol and its HF + attMP2 interaction energy to 0.015 kcal/mol
   (0.018 at extra = 1), against 1.7 kcal/mol for the frozen route. The
   per-heavy-atom error of item 1 is roughly additive, so it cancels between
   dimer and monomers.
3. **Extra PAOs help little once optimized.** Going from minimal to extra = 1
   halves (N/M)² and cuts the `+DB` error by 22–59% (water 1.09 to 0.78,
   benzene 6.0 to 4.7 mEh).
4. **Optimizing them costs far more than the SCF it would replace.** Every
   evaluation needs a full-basis Fock build for the gradient, and it took
   38–522 evaluations (and 250–6800 warm-started PAO-space SCF iterations)
   against ~15 builds for a full-basis SCF. So `pao_opt.py` measures what
   optimized PAOs can do; it does not show a faster SCF.

What the data points to next:

- **Get optimized PAOs without optimizing them**: predict them from the local
  geometry (the PAO-ML route), or carry them along a trajectory or a scan and
  re-optimize rarely. With the ~1 mEh per heavy atom `+DB` errors above,
  that is where the (N/M)² ≈ 30 exchange saving could be collected.
- **Make the optimization cheap**: the gradient needs F A, which is a K build
  against a rank-nocc density in the full basis; an occ-RI-K or a
  semi-numerical K of that product, a better optimizer than L-BFGS from a
  poor start (most evaluations are spent far from the minimum), and fewer
  PAO-space SCF iterations per step (a coupled orbital/PAO step instead of a
  full re-solve) are the obvious levers.
- **Check size extensivity directly**: benzene's 6 mEh `+DB` is about
  1 mEh per carbon; an alkane series would show whether that stays linear
  and whether the interaction-energy cancellation holds for larger
  fragments.

## Alkane scaling (pao_scale.py)

All-anti CnH2n+2, aug-cc-pVDZ, def2-universal-jkfit. PAOs optimized once on C8, then
copied unchanged to longer chains by matching each atom's 3 Å environment.
Errors against full-basis RI-JK RHF, mEh per carbon:

| n | N | M | (N/M)² | PAO | +DB | E[P1] | PAO it |
|---|---|---|---|---|---|---|---|
| 8 | 346 | 58 | 35.6 | 9.497 | 1.178 | 0.179 | 17 |
| 12 | 510 | 86 | 35.2 | 9.610 | 1.189 | 0.180 | 22 |
| 16 | 674 | 114 | 35.0 | 9.665 | 1.194 | 0.180 | 25 |
| 24 | 1002 | 170 | 34.7 | 9.720 | 1.199 | 0.181 | 24 |

Re-optimizing the transferred PAOs (13–14 steps) changes the error by under
0.035 mEh per carbon, so the transfer is nearly free.

Wall time (s), 4-core, 15 GB machine. Full-basis J/K is ferric on all cores; PAO-space
K is dense numpy on one core:

| n | ref SCF (it) | 1 full J/K | PAO factor (once) | PAO K per it |
|---|---|---|---|---|
| 8 | 3.1 (14) | 1.07 | 1.07 | 0.014 |
| 12 | 10.2 (15) | 4.69 | 3.24 | 0.091 |
| 16 | 26.6 (15) | 36.89* | 12.98 | 0.267 |
| 24 | 779.0* (15) | 96.44* | 97.48 | 1.172 |

\* The 3-index tensor (3.3 GB at C16, 10.9 GB at C24) did not fit the memory budget
and spilled to disk, so these are IO-bound and not comparable with the in-core rows.

Findings:

- The error is size-extensive: about 1.19 mEh per carbon after the correction step,
  0.18 with E[P1], flat from C8 to C24.
- (N/M)² stays at about 35, so the exchange flop saving is a constant prefactor.
- PAO-space K per iteration grows as about N^3.7–3.9: dense DF-K is quartic, and the
  prototype does no screening. PAOs lower the prefactor, not the exponent.
- The PAO factor is about N^5 once memory-bounded batching starts recomputing
  integrals; in a real code it would be a one-pass N^4 transform.
- The route still needs two full-basis Fock builds (correction and E[P1]), and those
  dominate from C16 on. Without a cheaper correction, PAOs cap the saving.

## Screened correction step (pao_local.py)

The two full-basis Fock builds of the correction step (+DB, E[P1]) are replaced by
pieces whose cost grows linearly once their domains stop growing:

- J: ferric's Split-RI-J (`AoIntegrals.split_ri_j`, added for this; PR #775), no stored
  3-index tensor.
- K: local density fitting over Pipek-Mezey orbitals of the PAO SCF (localized in the
  PAO space, grouped per heavy atom). Each group fits with only the auxiliary functions
  within `fit` of its atoms (`AoIntegrals.df_mo_domain`, added for this; PR #776), and
  keeps AO rows and orbital tails within `ext`.

What did not work, kept because it decides the design:

- Cutting AO rows at the fitting radius (one domain for everything). E[P0] was right to
  1 µEh at 7 Å on C8, but the diagonalization collapsed (-36 mEh at 7 Å, -6 Eh at 5 Å).
  A truncated K is not bounded by the exact K, and the near-linearly-dependent diffuse
  functions of aug-cc-pVDZ (S eigenvalues down to 1e-5) turn the excess into states below
  the occupied ones. Applying local K only to the occupied orbitals collapses the same way.
- Restricting only the FIT keeps each orbital's fitted exchange a Coulomb projection of
  the full fit, so K_local <= K (smallest eigenvalue of the gap >= 0), and +DB tracks
  E[P0]. That is the scheme here; `ext` only has to reach where mu*i products vanish.

Alkanes, C8 PAOs transferred. Errors vs full-basis RI-JK RHF in mEh per carbon;
"screened - unscreened" in µEh; times in s (local K is numpy over ferric blocks, one
core for the numpy; full J/K is ferric on 4 cores; * = spilled to disk).

cc-pVDZ, fit 5 Å, ext 7 Å:

| n | N | domains | +DB | E[P1] | screened - unscreened +DB / E[P1] | 1 full J/K | Split-RI-J | local K | K per domain |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 202 | 8 | 1.841 | 0.321 | 0.5 / -24 | 0.24 | 0.60 | 3.5 | 0.44 |
| 12 | 298 | 12 | 1.865 | 0.318 | 1.9 / -118 | 1.00 | 1.32 | 8.6 | 0.72 |
| 16 | 394 | 16 | 1.876 | 0.316 | 3.3 / -219 | 3.15 | 2.33 | 13.9 | 0.87 |
| 24 | 586 | 24 | 1.888 | 0.315 | - | - | 3.77 | 22.4 | 0.93 |

aug-cc-pVDZ, fit 5 Å, ext 10 Å:

| n | N | domains | +DB | E[P1] | screened - unscreened +DB / E[P1] | 1 full J/K | Split-RI-J | local K | K per domain |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 346 | 8 | 1.178 | 0.180 | 4.0 / 5.8 | 1.09 | 1.05 | 9.1 | 1.14 |
| 12 | 510 | 12 | 1.190 | -0.501 | 6.1 / -8179 | 4.48 | 2.44 | 30.3 | 2.53 |
| 16 | 674 | 16 | 1.191 | -117.9 | -40 / -1.9e6 | 32.0* | 4.09 | 58.5 | 3.66 |
| 24 | 1002 | 24 | 1.187 | -3759 | - | 96.4* | 10.1 | 133.2 | 5.55 |

Findings:

- cc-pVDZ: +DB is screened to within 3.3 µEh. K per domain levels off at about 0.9 s,
  so local K grows as about N^1.2 from C16 to C24, against about N^4 for the full
  build; they cross near C30.
- aug-cc-pVDZ: +DB holds to 40 µEh at C16 (0.012 mEh per carbon at C24 against the
  unscreened 1.199). The 10 Å extension domains are still growing at C24 (43 atoms),
  so K per domain is not yet constant and the screened step is not cheaper anywhere
  in this range; the full build only looks comparable because it spills to disk.
- E[P1] is not screenable this way. Its local orbitals are P0's projected onto the
  full-basis occupied space, which carry large cancelling coefficients along the
  near-null diffuse directions; cutting their tails releases them (aug: -8 mEh at C12,
  then divergent). In cc-pVDZ the same cut costs up to -0.2 mEh. +DB, which needs no
  P1 orbitals, is the usable screened energy.
- The diffuse functions, not the method, set the domain size: 7 Å suffices in
  cc-pVDZ, 10 Å is not yet saturated in aug-cc-pVDZ.

### Screening the aug-cc-pVDZ extension domains by integral size

The 10 Å extension domains above are not saturated at C24, so the AO rows were
chosen by size instead: an atom stays in a group's domain when some AO on it has
|(S c)_mu,i| >= tau for one of the group's orbitals (`--screen`). Measured on a
mid-chain C16 group first:

- The rigorous Schwarz bound sum_nu Q_mu,nu |c_nu,i| is useless here: still 0.04 at
  8.8 Å, it kept every atom at any threshold. Taking absolute values discards the
  cancellation that makes mu*i small.
- The overlap |(S c)_mu,i| tracks the true fitted row norm ||B_.mu i|| within a factor
  of 2 at every distance, but not per AO: an AO whose overlap vanishes by symmetry
  had a row of 0.43. So the decision is per atom.
- The rows themselves decay slowly: 7e-2 at 5 Å, 4e-3 at 7.5 Å, 4e-4 at 10 Å. Even an
  oracle keeping rows with true norm >= 4e-4 keeps 504 of 674 rows and 45 of 50 atoms.

The series (+DB only; errors vs RI-JK RHF in mEh per carbon, screened minus unscreened in µEh):

| tau | n | E atoms | +DB | screened - unscreened | local K (s) | K per domain (s) |
|---|---|---|---|---|---|---|
| 1e-3 | 12 | 29.5 | 0.721 | -5623 | 18.9 | 1.57 |
| 1e-3 | 16 | 31.9 | -10.717 | -190580 | 26.3 | 1.64 |
| 1e-3 | 24 | 34.2 | -244.1 | - | 46.2 | 1.92 |
| 3e-4 | 12 | 31.0 | 1.149 | -479 | 17.6 | 1.47 |
| 3e-4 | 16 | 33.5 | 0.958 | -3776 | 28.9 | 1.80 |
| 3e-4 | 24 | 36.0 | 0.304 | - | 53.1 | 2.21 |

(10 Å distance cut for comparison: +DB 1.190 / 1.191 / 1.187, local K 30 / 59 / 133 s.)

Finding: screening makes the domains smaller and K 2.5x cheaper at C24, but +DB
collapses, and worse with chain length. Any cut that drops rows near 1e-3 lets the
truncated K exceed the exact K along the diffuse near-null directions, and the
diagonalization falls into them. In aug-cc-pVDZ the rows must be kept down to roughly
1e-4, which is about 10 Å. Making the correction cheap there needs either the
near-linear dependence removed before screening, or every row computed with the
screening done inside the integral code (so nothing is cut, only skipped when it is
truly zero), rather than domains.

### Removing the near-linear dependence locally first (`--lindep`)

`local_lindep_mask`: a local pivoted Cholesky of S. AOs are visited from compact to
diffuse (kinetic-energy diagonal); an AO is dropped when its squared residual against
the AOs already kept within 6 Å is below delta. The PAOs are restricted to the kept AOs,
and the PAO SCF, the correction and its diagonalization all run in the reduced basis.
"screened - unscreened" below is against the unscreened correction in the SAME reduced
basis, so it isolates the cut; +DB is against the full-basis reference, so it also
carries the basis lost.

Conditioning bought (smallest eigenvalue of S):

| | full | delta 1e-3 | delta 1e-2 | delta 3e-2 |
|---|---|---|---|---|
| C8 (346 AOs) | 1.0e-5 | 3.1e-5 (327 kept) | 4.0e-5 (303) | 3.9e-4 (278) |
| C16 (674 AOs) | 7.1e-7 | 2.1e-6 (633) | 2.5e-5 (585) | 2.6e-4 (535) |

aug-cc-pVDZ C12, fit 5 Å, +DB only meaningful (E[P1] diverges in every case):

| delta | AOs kept | cut | screened - unscreened (µEh) | +DB (mEh/C) | local K (s) |
|---|---|---|---|---|---|
| none | 510 | overlap 1e-3 | -5623 | 0.721 | 18.9 |
| 1e-2 | 444 | overlap 1e-3 | -16043 | 4.890 | 14.0 |
| 1e-2 | 444 | ext 8 Å | -157 | 6.214 | 16.6 |
| 1e-2 | 444 | ext 6 Å | -2.1e6 | collapsed | 10.2 |
| 3e-2 | 407 | overlap 1e-3 | -55 | 12.266 | 14.1 |
| 3e-2 | 407 | ext 8 Å | -7.5 | 12.270 | 14.6 |
| 3e-2 | 407 | ext 6 Å | -1.5e5 | collapsed | 9.6 |

Findings:

- It works in the sense intended: at delta 3e-2 the cuts that collapsed before become
  stable (overlap 1e-3: -5623 -> -55 µEh; 8 Å: -7.5 µEh). A 6 Å cut still collapses.
- It costs far more than it buys. Dropping AOs until the cut is safe (delta 3e-2, 20%
  of the AOs) raises the energy by about 11 mEh per carbon, ten times the whole
  PAO-route error (1.19 mEh per carbon). At delta 1e-2 it already costs about 4-5 mEh per
  carbon and the cut is still unsafe. The functions the pivoted Cholesky calls
  dependent still carry energy, so dropping AOs is the wrong way to remove the
  near-null space here.
- The local residual (against neighbours within 6 Å) overestimates the global one,
  and the conditioning grows slowly with delta, so the reduced S stays ill-conditioned
  (2.5e-5 at delta 1e-2) until a large fraction of the diffuse functions is gone.

### Exact exchange on the near-null directions of S

Full basis kept; V = eigenvectors of S with eigenvalue < theta. The cut K's V-V block
was replaced by the exact density-fitted V^T K V (cheap: `df_mo_batches(aux, V, C)`,
1-3 s). +DB error vs the unscreened correction, µEh:

| C12 cut | no fix | theta 1e-4 (22 dirs) | 1e-3 (62) | 1e-2 (113) |
|---|---|---|---|---|
| ext 6 Å | -6.9e7 | -1.27e7 | -1.13e7 | -1.12e7 |
| ext 8 Å | -975 | -955 | -954 | -953 |
| overlap 1e-3 | -5623 | -4695 | -4667 | -4660 |

The V-V block is not where the error lives. Diagnostic with the exact K also on the
cross terms (V against every other AO, which costs a full K's rows): 8 Å then holds to
11 µEh at theta 1e-2, but 6 Å is still -7.7 mEh. So repairing the near-null space
needs K V over all AO rows, as expensive as what it was meant to avoid. Negative.

## Correlation piece: amplitude-threshold local MP2 (pao_corr.py, lmp2_amp_scan.py)

ferric's Wang/Shen/Head-Gordon amplitude-threshold LMP2 (JCTC 19, 7577 (2023)) with
erfc(0.42/A r)/r, run on supplied orbitals through
`run_rimp2(local="amplitude-threshold", orbitals=(C, e), reference_energy=E)` (ferric PR #777).

**Threshold alone** (lmp2_amp_scan.py, HF orbitals, error vs exact att-RI-MP2, times exclude the SCF):

| basis | n | eps | err/C (uEh) | local s | exact s |
|---|---|---|---|---|---|
| cc-pVDZ | 8 | 1e-5 | 7.6 | 4.7 | 0.5 |
| cc-pVDZ | 12 | 1e-5 | 10.4 | 15.5 | 1.4 |
| cc-pVDZ | 16 | 1e-5 | 11.9 | 61.8 | 4.6 |
| cc-pVDZ | 12 | 1e-6 | 0.24 | 36.0 | 1.4 |
| cc-pVDZ | 16 | 1e-4 | 351 | 23.2 | 4.6 |
| aug-cc-pVDZ | 8 | 1e-5 | 22.7 | 18.1 | 1.2 |
| aug-cc-pVDZ | 12 | 1e-5 | 30.5 | 64.9 | 5.4 |
| aug-cc-pVDZ | 8 | 1e-6 | 0.39 | 32.3 | 1.2 |

eps = 1e-4 is far too loose for the attenuated operator; 1e-5 costs ~10 (cc) / ~30 (aug)
uEh per carbon, 1e-6 under 0.4. The 1e-6 runs past C12-C16 were killed for memory.

**Whole PAO route** (pao_corr.py, cc-pVDZ, C8 PAOs transferred; uEh per carbon vs
full-basis RI-JK RHF + exact att-RI-MP2):

| n | eps | HF part (+DB) | corr part | total | PAO+DB s | LMP2 s | full SCF s | exact MP2 s |
|---|---|---|---|---|---|---|---|---|
| 8 | 1e-5 | 1841 | 31.6 | 1873 | 1.0 | 4.7 | 0.8 | 0.3 |
| 8 | 1e-6 | 1841 | 24.2 | 1866 | 1.0 | 7.8 | 0.8 | 0.3 |
| 12 | 1e-5 | 1865 | 31.4 | 1896 | 4.0 | 13.8 | 2.3 | 1.2 |
| 12 | 1e-6 | 1865 | 21.5 | 1886 | 4.0 | 32.0 | 2.3 | 1.2 |
| 16 | 1e-5 | 1876 | 31.4 | 1908 | 10.5 | 25.0 | 5.5 | 3.9 |
| 16 | 1e-6 | 1876 | 20.1 | 1896 | 10.5 | 61.2 | 5.5 | 3.9 |
| 24 | 1e-5 | 1888 | 31.3 | 1919 | 57.9 | 73.8 | 18.2 | 25.8 |

- The correlation energy on the +DB orbitals is within ~20 uEh/C of the HF-orbital one
  (that is the 1e-6 column, where the threshold error is <0.3 uEh/C): the orbitals barely
  matter to the correlation; the reference's 1.8 mEh/C dominates, size-extensively.
- Cost: from C16 to C24 exact att-RI-MP2 grows as ~N^4.6 (3.9 -> 25.8 s), the local
  model at 1e-5 as ~N^2.7 (25 -> 74 s); extrapolated crossover near C32-C40. At 1e-6 the
  C24 solve needed 17.8 GB resident and was killed on this 15 GB machine.
- The PAO SCF + correction is still slower than ferric's own full-basis RI-JK SCF at these
  sizes (58 vs 18 s at C24): the numpy PAO-space K and the unscreened correction build.

## Option 1: screened full-basis steps after the PAO SCF (pao_refine.py)

cc-pVDZ, C8 PAOs transferred; each step = Split-RI-J + domain-local K (fit 5 A, AO rows
7 A) of the current density, one diagonalization. Errors in mEh per carbon vs full-basis
RI-JK RHF; dscr = screened - exact E[P_k] (uEh, total).

| n | k | E[P_k] | +DB of step k | dscr | cum s | ref SCF s |
|---|---|---|---|---|---|---|
| 12 | 0 | 12.57 | 1.865 | 9 | 10.8 | 3.8 |
| 12 | 1 | 0.318 | **0.049** | -126 | 17.8 | |
| 12 | 2 | -0.129 | -0.252 | -1873 | 25.0 | |
| 16 | 0 | 12.66 | 1.876 | 14 | 20.1 | 8.1 |
| 16 | 1 | 0.316 | **0.041** | -233 | 31.1 | |
| 16 | 2 | -0.219 | -0.434 | -4029 | 42.0 | |
| 24 | 0 | 12.74 | 1.888 | - | 62.9 | 24.9 |
| 24 | 1 | 0.315 | **0.034** | - | 82.5 | |
| 24 | 2 | -0.303 | -0.612 | - | 100.9 | |
| 24 | 3 | -6.04 | -302 | - | 119.2 | |

- One screened step is the sweet spot: its +DB estimate cuts the error 45x (1.88 ->
  0.034-0.049 mEh/C), size-extensively, for one more linear-cost build.
- Further steps collapse. The AO-row cut makes the local K larger than the exact one in
  some directions (no Loewner bound), the step-k orbitals (projected from the step-0
  local orbitals) grow tails past 7 A, and the next diagonalization feeds the error:
  dscr grows ~16x per step and goes variationally below the reference.

**PAOs as an SCF guess** (dm0 into ferric's full-basis RI-JK RHF, energy 1e-10 /
density 1e-8; ferric's default guess takes 14 iterations):

| n | dm0 from | iterations | dm0 SCF s | route s (guess + SCF) | default SCF s |
|---|---|---|---|---|---|
| 12 | PAO P0 | 12 | 2.4 | 5.7 | 3.8 |
| 12 | step 1 | 11 | 2.1 | 12.9 | 3.8 |
| 16 | PAO P0 | 12 | 5.4 | 15.1 | 8.1 |
| 24 | PAO P0 | 12 | 17.6 | 60.5 | 24.9 |
| 24 | step 1 | 11 | 16.5 | 79.4 | 24.9 |
| 24 | step 3 | 10 | 14.8 | 115.7 | 24.9 |

Not an efficient guess builder: a guess 1.9 mEh/C (or even 0.3) off saves 2-4 of 14
iterations, because DIIS from ferric's own guess already gains a roughly constant factor
per iteration and the tight density threshold sets the count; the PAO SCF costs more
than the iterations it saves.

### Stopping the multi-step collapse (cc-pVDZ, `pao_refine.py`)

**Re-localizing each step (`--relocalize`) does not help.** C12, 7 Å rows: after
three steps the error is -4.6 mEh/C (dscr -60.7 mEh), against -2.17 mEh/C
(dscr -28.3 mEh) without it. The orbital tails are not the cause.

**The AO-row extension radius is.** +DB error in mEh/C against full-basis RI-JK
RHF after k screened full-basis steps; dscr = screened - unscreened E[P_k] in µEh
(no unscreened reference at C32: its 3-index tensor does not fit the budget).

| ext | n | k=0 | k=1 | k=2 | k=3 | dscr at k=3 | step s |
|---|---|---|---|---|---|---|---|
| 7 Å | 24 | 1.888 | 0.034 | -0.61 | (collapses) | | 19.5 |
| 9 Å | 16 | 1.878 | 0.068 | -0.006 | -0.105 | -1,075 | 14.5 |
| 9 Å | 24 | 1.889 | 0.067 | -0.018 | -0.226 | -3,352 | 27 |
| 9 Å | 32 | 1.895 | 0.067 | -0.024 | -0.290 | | 40 |
| 11 Å | 16 | 1.878 | 0.069 | **0.0040** | -0.012 | -110 | 16.7 |
| 11 Å | 24 | 1.889 | 0.069 | **0.0026** | -0.027 | -364 | 32 |
| 11 Å | 32 | 1.895 | 0.069 | **0.0020** | -0.034 | | 50 |

- At 11 Å two steps are stable and size-extensive to C32 (a 40 Å chain, so the
  domains no longer cover the molecule): +DB error 0.002-0.004 mEh/C.
- A third step still drifts below the exact energy, and the drift grows with
  length (dscr -110 -> -364 µEh, C16 -> C24). Larger radii only postpone it; the
  cut K is not bounded by the exact K. Stop after two steps.
- The explicit MP1 singles on each step's orbitals ("+MP1 S") equal +DB from
  k=1 on, and differ by 0.014 mEh/C at k=0: the singles are already inside +DB.
- Cost: an 11 Å step costs 32 s at C24 and 50 s at C32 (about N^1.5), against
  25 s for ferric's whole 14-iteration RI-JK SCF at C24. The step is still the
  costly part: each domain refits integrals its neighbours already computed,
  and nothing is cached between steps.

## k-step dual basis vs MP1 + MP2 on the PAO reference (`pao_compare.py`)

S22 dimers, cc-pVDZ, def2-universal-jkfit / cc-pvdz-rifit, attenuated MP2
(erfc, omega 0.42/Å), no counterpoise. PAOs are optimized on each ISOLATED monomer
and transferred unchanged into the dimer (nothing optimized in the dimer).
Every full-basis build is unscreened, so these are method errors only.

- DB k: k full-basis steps from P0, then the dual-basis energy of F[P_k] and
  att-MP2 on its canonical orbitals (k + 1 builds).
- MP1+MP2: E[P0] + singles E_S + att-MP2 doubles on the PAO reference itself,
  semicanonical occupied/virtual blocks of F[P0] (one build).

HF + att-MP2 interaction-energy error vs canonical HF + att-MP2, kcal/mol:

| dimer | ref E_int | DB k=0 | DB k=1 | DB k=2 | MP1+MP2 |
|---|---|---|---|---|---|
| water | -7.278 | 0.141 | 0.048 | 0.003 | 0.232 |
| ammonia | -4.500 | 0.385 | 0.063 | 0.030 | 0.546 |
| methane | 0.006 | 0.006 | 0.000 | 0.000 | 0.014 |
| ethylene | -0.259 | 0.009 | -0.012 | -0.004 | -0.034 |
| benzene T | -0.732 | -0.044 | -0.020 | -0.005 | -0.196 |
| MAE | | 0.117 | 0.028 | 0.009 | 0.204 |

- The HF parts of DB k=0 and MP1+MP2 agree to 0.004 kcal/mol (E_S is the
  leading term of the dual-basis correction), so the whole difference is in
  the doubles: MP2 on the unrelaxed PAO reference is worse than MP2 on F[P0]'s
  canonical orbitals, by 0.09 kcal/mol on average and 0.15 on benzene T.
- Transferred PAOs do NOT cancel well in the polar dimers: k=0 misses water by
  0.14 and ammonia by 0.39 kcal/mol (the monomer PAOs cannot polarize toward
  the partner). One step fixes most of that; k=2 is within 0.03 everywhere.
- Absolute dimer error at k=2: 0.004-0.013 mEh (HF), 0.02-0.28 mEh (total).

## Related literature

Checked by web search (abstracts and index records; most full texts were not
reachable from this environment). Items marked UNVERIFIED could not be confirmed.

**Closest prior art**
- Lee & Head-Gordon, JCP 107, 9085 (1997), doi:10.1063/1.475199: PAO-SCF, the
  method optimized here (pao_opt.py). A follow-up (Comput. Chem. 2000,
  UNVERIFIED) adds a non-iterative second-order correction to the full basis.
- Mao, Horn, Mardirossian, T. Head-Gordon, Skylaris & M. Head-Gordon, JCP 145,
  044109 (2016), doi:10.1063/1.4959125: minimal adaptive basis per atom plus a
  dual-basis-style perturbative correction; DFPC = one full-basis density update
  and energy, close to our k=1. DFT only; whether HF or more steps were tried is
  UNVERIFIED.
- Schütt & VandeVondele, JCTC 14, 4168 (2018): PAO-ML, per-atom PAO transforms
  predicted from geometry (the ML version of our transferred PAOs).
- Berghold, Parrinello & Hutter, JCP 116, 1800 (2002), doi:10.1063/1.1431270:
  PAOs with linear-scaling density-matrix methods (CP2K).

**Dual basis**
- Liang & Head-Gordon, JPCA 108, 3206 (2004): dual-basis SCF, one large-basis step.
- Wolinski & Pulay, JCP 118, 9497 (2003), doi:10.1063/1.1562606; Steele, DiStasio,
  Shao, Kong & Head-Gordon, JCP 125, 074108 (2006), doi:10.1063/1.2234371
  (DB-RI-MP2); Steele & Head-Gordon, Mol. Phys. (2007),
  doi:10.1080/00268970701519754 (minimal 6-4G primary basis); Steele, DiStasio &
  Head-Gordon, JCTC 5, 1560 (2009), doi:10.1021/ct900058p (aug pairings, NCI).
  These run MP2 on the corrected Fock matrix's canonical orbitals and treat
  singles as small, consistent with pao_compare.py.
- Deng, Gilbert & Gill, JCP 130, 231101 (2009), doi:10.1063/1.3152864, and JCP
  133, 044116 (2010): HF perturbative corrections with quadratic error decay.
- Huhtasalo & Lehtola, arXiv:2611.34694 (2026): Fock-guided pruned dual bases;
  conclude current guess Fock matrices are not accurate enough.
- No study of iterating the dual-basis step (2+ full-basis builds) was found;
  the nearest is Q-Chem ALMO's "double Roothaan step" (not benchmarked here).

**Singles, attenuated MP2, local MP2**
- Ren, Tkatchenko, Rinke & Scheffler, PRL 106, 153003 (2011): singles for non-HF
  references.
- Goldey & Head-Gordon, JPCL 3, 3592 (2012) (attMP2, aDZ); Goldey, Dutoi &
  Head-Gordon, PCCP 15, 15869 (2013), doi:10.1039/C3CP51826D (aTZ, terfc). The
  omega used here (0.42/Å, erfc) has not been checked against those papers.
- Wang et al., JCTC 19, 7577 (2023), doi:10.1021/acs.jctc.3c00744 (ferric's
  amplitude-threshold LMP2); Wang, Ling, Shi, Shen, Wang, Liu, Li & Head-Gordon,
  JCTC 21, 10910 (2025). No local or attenuated combination was found.

**Diffuse functions and sparsity**
- Laqua, Dittmer & Head-Gordon, JCP 162, 184107 (2025), arXiv:2502.04631:
  diffuse functions destroy 1-PDM sparsity through the non-local S^-1; this is
  the published explanation of the aug-cc-pVDZ local-K collapse seen here.
  Suggests compact bases plus CABS singles.
- Powell & Valeev, arXiv:2512.06184 (2025): dual-basis CCSD(-F12), diffuse AOs
  only where correlation needs them.
- Khaliullin, Head-Gordon & Bell, JCP 124, 204105 (2006), doi:10.1063/1.2191500:
  ALMO/SCF-MI with Roothaan-step corrections.

**What looks new here** (no prior report found, not proof of absence): iterating
the dual-basis step and the ~30x error drop per step; transferred (not
re-optimized or learned) PAOs as the primary basis; attenuated MP2 on that
reference; the MP1-on-PAO vs MP2-on-relaxed comparison.

## PAO route on compiled DF-JK vs ferric's own truncated SCF (`pao_compiled.py`)

cc-pVDZ alkanes, def2-universal-jkfit, every build ferric's RI-J + RI-K
(`DfJk.k_occ`, PR #778), unscreened. Errors in mEh/C against the converged
ferric RI-JK RHF; "ferric" = `run_rhf` from its default guess stopped after b
iterations (wall time includes its setup).

| n | builds | Roothaan DB | DIIS DB (from P0) | PAO route s | ferric E | ferric s |
|---|---|---|---|---|---|---|
| 12 | 3 | 0.0038 | 0.0014 | 5.5 | 0.892 | 1.4 |
| 12 | 4 | 0.0003 | 0.0000 | 5.7 | 0.076 | 1.5 |
| 12 | 6 | | 0.0000 | 6.1 | 0.0001 | 1.7 |
| 16 | 4 | 0.0003 | 0.0000 | 15.7 | 0.072 | 3.2 |
| 16 | 6 | | 0.0000 | 16.7 | 0.0001 | 4.1 |
| 24 | 4 | 0.0003 | 0.0000 | 82.5 | 0.069 | 10.4 |
| 24 | 6 | | 0.0000 | 95.6 | 0.0000 | 12.3 |

- Without screening the steps never collapse, and DIIS scored with the
  dual-basis energy is the best use of each build.
- But ferric's own SCF, stopped after 6 iterations, is already within 1e-4
  mEh/C, at a quarter to an eighth of the PAO route's time: the PAO SCF (37 s
  at C24, dense numpy) and the Python DF-JK setup alone exceed ferric's whole
  run. The converged reference's 14 iterations are set by the 1e-8 density
  threshold, not by the energy.
- C24's 6.6 s per Python build against ~1 s per ferric iteration is the
  separate DfJk setup/memory path (not investigated). C32 did not finish.
- Verdict for cc-pVDZ: use ferric's SCF with a loose stopping rule, score it
  with the dual-basis energy, and run attenuated MP2 on the canonical orbitals
  of the last Fock matrix. The PAO reference only pays where a full build is
  far dearer than the PAO SCF (larger/augmented bases, trajectories), and only
  with a compiled PAO SCF and PAOs that need no per-molecule optimization.

## Brainstorm: range-separated routes (from here on, not the PAO route)

1. Kernel-bounded local exchange: K_sr = K[erfc(wr)/r] is local because the
   kernel is, whatever the density's sparsity (the aug-cc-pVDZ failure was a
   cut on full-Coulomb K, which relies on D being sparse; Laqua et al. 2025).
   K_lr is smooth and may take a small fit.
2. Dual-operator SCF: converge with K_sr only, then 1-2 full-exchange builds
   scored by the dual-basis energy.
3. One erfc 3-index tensor shared by K_sr (every iteration) and attenuated MP2.
4. Orbital-optimized attenuated MP2 (attenuation removes the long-range,
   small-gap pairs that make OO-MP2 overcorrelate).
5. Transfer fragment K_sr blocks instead of PAOs.

### 2. Dual-operator SCF (`dual_operator.py`)

cc-pVDZ, def2-universal-jkfit, ferric DF-JK. SR-HF converged with erfc
exchange at omega (1/Å), then b full-HF DIIS builds. Errors vs converged HF.

C8, mEh per carbon, E[P] / dual-basis energy:

| omega | b=1 | b=2 | b=3 |
|---|---|---|---|
| 0.42 | 0.496 / 0.074 | 0.041 / 0.0019 | 0.0045 / -0.0001 |
| 0.2 | 0.012 / 0.0020 | 0.0009 / 0.0001 | 0.0001 / 0.0000 |
| 0.1 | 0.0002 / 0.0000 | 0.0000 / 0.0000 | |

HF interaction energy error (dual-basis energy), kcal/mol, b=1: water 0.004,
ammonia 0.014 at omega 0.42; 0.000 at 0.2 and 0.1; all 0.000 from b=2.

- The SR-HF density is a far better reference than the PAO density: one
  full build gives 0.074 mEh/C at omega 0.42 (PAO: 1.86), 0.002 at 0.2.
  Ferric's own SCF from its guess needs 4-6 full builds for this.
- The long-range exchange is a small, smooth perturbation of the density.
  So the expensive non-local K is needed once or twice; everything else can
  run on a K that is local by construction (item 1 decides the cost).

### 1. Kernel-bounded local exchange (`kernel_local.py`): refuted in aug-cc-pVDZ

C8, aug-cc-pVDZ, omega 0.42/Å, converged HF density. Max |K_{mu nu}| per
AO-centre distance bin:

| Å | full K | K_sr | K_lr |
|---|---|---|---|
| 0-2 | 7.2 | 6.7 | 0.50 |
| 4-6 | 0.39 | 0.26 | 0.13 |
| 8-10 | 0.041 | 0.027 | 0.014 |
| 10-12 | 0.0026 | 0.0016 | 0.0010 |

K_sr is about 2/3 of K at every distance: the decay is set by the diffuse AO
PAIRS (several Å wide), not by the kernel (1/omega = 2.4 Å). Cutting K_sr
beyond R in an SR-HF SCF collapses like the full-Coulomb cut did (dE_sr
-1e10 µEh at 4 Å, -1e8 at 8 Å); only 10 Å is stable (+30 µEh, then 0.11 /
0.005 / 0.0003 mEh/C after 1/2/3 full builds). The kernel does not rescue
locality in an augmented basis; the basis does.

### 3. One erfc tensor for K_sr and attenuated MP2 (`shared_aux.py`)

At converged HF orbitals, omega 0.42/Å, C8:

| basis | aux for both | E_Ksr error | att-MP2 error | water dimer att-MP2 E_int error |
|---|---|---|---|---|
| cc-pVDZ | def2-universal-jkfit | (ref) | +0.38 mEh (0.05/C) | -0.003 kcal/mol |
| cc-pVDZ | cc-pvdz-rifit | +6.5 mEh | (ref) | (ref) |
| aug-cc-pVDZ | def2-universal-jkfit | (ref) | +0.51 mEh (0.06/C) | -0.005 kcal/mol |
| aug-cc-pVDZ | aug-cc-pvdz-rifit | +6.0 mEh | (ref) | (ref) |

Sharing works only with the JK fit: an RI fit is 6 mEh off for the SR
exchange, while the JK fit costs att-MP2 < 0.1 mEh/C and 0.005 kcal/mol in
E_int. The shared object is the erfc AO 3-index tensor; its half-transform
B^P_{mu i} feeds K_sr every iteration and B^P_{ia} once at the end.

### 5. Frozen intra-fragment K_sr from the monomers (`fragment_ksr.py`)

The dimer's short-range SCF reuses each monomer's converged K_sr block and
updates only the inter-fragment blocks; then b full-exchange builds scored with
the dual-basis energy. ω = 0.42 Å⁻¹, no counterpoise. HF E_int error, kcal/mol,
against the converged full-basis HF E_int.

| basis | dimer | free b=1 | frozen b=1 | free b=2 | frozen b=2 | free b=3 | frozen b=3 |
|---|---|---|---|---|---|---|---|
| cc-pVDZ | water | 0.004 | 0.059 | 0.000 | 0.009 | 0.000 | 0.001 |
| cc-pVDZ | ammonia | 0.014 | 0.006 | 0.000 | 0.001 | 0.000 | 0.000 |
| cc-pVDZ | methane | 0.007 | 0.007 | 0.001 | 0.001 | 0.000 | 0.000 |
| cc-pVDZ | ethylene | 0.006 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 |
| aug-cc-pVDZ | water | 0.006 | 0.082 | 0.005 | 0.008 | 0.000 | −0.005 |
| aug-cc-pVDZ | ammonia | 0.003 | 0.008 | 0.003 | 0.000 | 0.000 | −0.003 |
| aug-cc-pVDZ | methane | −0.001 | −0.007 | 0.000 | −0.001 | 0.000 | 0.000 |
| aug-cc-pVDZ | ethylene | −0.003 | −0.017 | 0.000 | −0.003 | 0.000 | −0.001 |

Freezing costs about one extra full build for the same accuracy, worst for the
polar water dimer (0.06–0.08 kcal/mol at b=1), where the monomer's own exchange
should respond to the partner. It saves only intra-fragment K_sr work in the
short-range stage, which is already the cheap stage, so it does not pay here.
It could matter for many-fragment clusters where the short-range SCF dominates.

### 4. Orbital-optimized attenuated MP2 (`oo_attmp2.py`)

Closed-shell Hylleraas functional with semicanonical H0, orbitals rotated by
exp(K) from canonical HF, gradient by JAX autodiff at stationary amplitudes
(finite-difference check agrees to 2e-8). Coulomb fit for the reference, erfc
(ω = 0.42 Å⁻¹) for the correlation; aug-cc-pVDZ, def2-universal-jkfit for both,
no counterpoise. E_int in kcal/mol.

| dimer | method | canonical | OO | OO shift |
|---|---|---|---|---|
| water | attMP2 | −5.057 | −5.123 | −0.067 |
| water | MP2 | −5.294 | −5.397 | −0.103 |
| ammonia | attMP2 | −2.937 | −2.980 | −0.043 |
| ammonia | MP2 | −3.424 | −3.514 | −0.090 |
| methane | attMP2 | −0.537 | −0.554 | −0.017 |
| methane | MP2 | −0.953 | −0.995 | −0.042 |

Orbital relaxation shifts attMP2 interaction energies by 0.02–0.07 kcal/mol,
about half to two thirds of the MP2 shift, and always in the binding
direction. Small, but not negligible against attMP2's fitted accuracy, and
ω was fitted with canonical orbitals: OO-attMP2 would need its own ω.
Cost: 14–20 L-BFGS iterations, each a full HF + attMP2 gradient, so it is a
benchmark tool here, not a route to cheaper SCF.

### Follow-up: short-range HF in cc-pVDZ, full exchange in aug-cc-pVDZ (`dual_basis_operator.py`)

Idea 1 showed short-range exchange is not sparser in aug-cc-pVDZ, so a
short-range SCF there is not cheaper per build. In cc-pVDZ it is local. So:
converge in the small basis, project the occupied orbitals into aug-cc-pVDZ,
then b full-exchange DIIS builds scored with the dual-basis energy. ω = 0.42 Å⁻¹.

C8, error in mEh per carbon:

| start | b=1 | b=2 | b=3 |
|---|---|---|---|
| full HF in cc-pVDZ | 0.184 | 0.0056 | 0.0001 |
| SR-HF in cc-pVDZ | 0.223 | 0.0029 | −0.0020 |
| SR-HF in aug-cc-pVDZ (idea 2) | 0.109 | 0.0050 | 0.0003 |

HF E_int error, kcal/mol:

| dimer | HF-small b=1 | b=2 | b=3 | SR-small b=1 | b=2 | b=3 | SR-big b=1 | b=2 | b=3 |
|---|---|---|---|---|---|---|---|---|---|
| water | −0.600 | −0.067 | 0.006 | −0.666 | −0.090 | −0.005 | 0.006 | 0.005 | 0.000 |
| ammonia | −0.667 | −0.115 | −0.006 | −0.728 | −0.138 | −0.011 | 0.003 | 0.003 | 0.000 |
| methane | 0.009 | 0.000 | 0.000 | 0.008 | −0.001 | 0.000 | −0.001 | 0.000 | 0.000 |
| ethylene | −0.080 | −0.011 | −0.001 | −0.090 | −0.014 | −0.001 | −0.003 | 0.000 | 0.000 |

- In the small basis, swapping full for short-range exchange costs almost
  nothing: the start is limited by the basis, not the operator.
- Both small-basis starts miss the diffuse polarization of polar dimers by
  0.6–0.7 kcal/mol after one augmented build and need three builds for
  ~0.01 kcal/mol; the augmented short-range start is there after one.
- So the diffuse functions must be in the SCF that the cheap stage converges.
  A short-range SCF in cc-pVDZ followed by three augmented builds is a valid
  route (three non-local builds instead of ~14), but only if those three are
  cheaper than the augmented short-range SCF they replace, which needs the
  augmented short-range exchange to be cheaper than full exchange: idea 1 says
  it is not.

### Follow-up: one Newton step with a cheap Hessian (`newton_response.py`)

Start: SR-HF in cc-pVDZ projected into aug-cc-pVDZ. One Newton step on the
orbital rotations, solved by preconditioned CG, then one full build for the
energy (two full augmented builds in all, like DIIS b=2). Water dimer, HF E_int
error, kcal/mol:

| Hessian coupling | E[P1] | dual-basis | CG iterations |
|---|---|---|---|
| none (orbital-energy diagonal) | −0.237 | −0.089 | 1 |
| Coulomb only | −0.257 | −0.093 | 8 |
| Coulomb + exchange (exact Newton) | −0.010 | 0.007 | 10 |

The missing diffuse polarization needs the exchange coupling: a Coulomb-only
response is no better than no coupling, and no better than DIIS b=2 (−0.090).
Exact Newton reaches 0.007 in one step but costs ~10 exchange builds inside
CG, more than the three DIIS builds that give 0.006. Not a saving.

### Follow-up: COSX exchange for the augmented builds (`AoIntegrals.cosx_k`, ferric PR #780)

One K build on a density, aug-cc-pVDZ alkanes, 4 threads; COSX on ferric's
default pruned sgx (35, 194) grid with overlap fit, RI-K from a prebuilt
def2-universal-jkfit tensor via `DfJk.k_occ`:

| n | nao | COSX | RI-K tensor build | RI-K per build |
|---|---|---|---|---|
| 8 | 346 | 21.3 s | 3.2 s | 0.30 s |
| 16 | 674 | 89.1 s | 24.0 s | 3.50 s |
| 24 | 1002 | 182.7 s | (does not fit with the other runs) | — |

- COSX grows as N^2.2 then N^1.8; RI-K per build as N^3.7 and its tensor as
  N^3.0. At C16 COSX is still 25x slower per build; extrapolated, the per-build
  crossover is near 4000 basis functions (C100+).
- Accuracy at C8 on the default grid: −0.10 mEh in the exchange energy,
  max |ΔK| 1e-3 against RI-K.
- What COSX buys here is memory, not time: the RI-K tensor (N²·naux) stops
  fitting this 15 GB machine near C24, and COSX stores nothing.
- Production `run_rhf` on aug C8: default 60.7 s (5 iterations), with the
  cc-pVDZ guess (`guess_basis`) 115.4 s (8 + 10 small), with COSX 301.9 s
  (7 iterations, −0.002 mEh/C).

So in the sizes reachable here the COSX route does not cut the cost of the
augmented builds; it only removes the memory wall. The route "SR-HF in
cc-pVDZ, then three augmented builds" would cost ~3 × 183 s at C24 with COSX.

### Follow-up: minimally augmented bases (`min_aug.py`)

ferric bundles neither, so `min_aug.py` builds them by definition and loads
them through `BasisSet.from_bse_json`: ma-def2-SVP (def2-SVP + one diffuse s and
p per heavy atom at 1/3 of the smallest exponent) and jun-cc-pVDZ (aug-cc-pVDZ
without the H diffuse and the heavy-atom diffuse d). aug-cc-pVDZ written and
read back the same way reproduces the bundled overlap spectrum exactly.

Smallest overlap eigenvalue:

| basis | C8 nao | C8 min eig(S) | C16 nao | C16 min eig(S) |
|---|---|---|---|---|
| cc-pVDZ | 202 | 1.2e-3 | 394 | 9.3e-4 |
| def2-SVP | 202 | 7.9e-4 | 394 | 6.2e-4 |
| ma-def2-SVP | 234 | 7.5e-5 | 458 | 1.9e-5 |
| jun-cc-pVDZ | 234 | 9.2e-5 | 458 | 3.5e-6 |
| def2-SVPD | 304 | 5.8e-5 | 592 | 3.2e-5 |
| aug-cc-pVDZ | 346 | 1.0e-5 | 674 | 7.1e-7 |

Distance-cut short-range exchange (`kernel_local.py`, C8, ω = 0.42 Å⁻¹; dE_sr is
cut minus uncut SR-HF energy in µEh, then the dual-basis error in mEh/C after b
full builds):

| basis | R (Å) | dE_sr | b=1 | b=2 | b=3 |
|---|---|---|---|---|---|
| cc-pVDZ | 4 | +2.3e6 | 146 | −16 | −0.46 |
| cc-pVDZ | 5 | 184 | 0.095 | 0.0023 | −0.0005 |
| cc-pVDZ | 6 | 13 | 0.073 | 0.0019 | −0.0001 |
| cc-pVDZ | 7 | −0.4 | 0.074 | 0.0019 | −0.0001 |
| ma-def2-SVP | 6 | −3.4e8 | 23 | −16 | 0.89 |
| ma-def2-SVP | 8 | −4.6e6 | 18 | −4.3 | 0.23 |
| ma-def2-SVP | 10 | 0 | 0.098 | 0.0039 | 0.0003 |
| jun-cc-pVDZ | 6 | −3.2e8 | −13 | −25 | 1.1 |
| jun-cc-pVDZ | 8 | −4.5e6 | 17 | −4.3 | 0.32 |
| jun-cc-pVDZ | 10 | 0 | 0.10 | 0.0042 | 0.0003 |

Minimal augmentation does not save local exchange: one diffuse s,p shell per
heavy atom collapses every cut below 10 Å exactly as full augmentation did,
while cc-pVDZ is stable from 5 Å. Conditioning improves 5-25x but stays two
orders of magnitude worse than cc-pVDZ, and the collapse tracks the extent of
the diffuse functions, not the overlap condition number.

Scaling the extra exponents (`ma-def2-svp@f`: f times the smallest def2-SVP
exponent instead of 1/3), same test:

| f | R (Å) | dE_sr (µEh) | b=1 | b=2 | b=3 |
|---|---|---|---|---|---|
| 0.5 | 5 | −1.1e8 | −71 | −59 | −0.09 |
| 0.5 | 6 | −8.7e7 | 58 | −14 | 0.67 |
| 0.5 | 8 | 6.2 | 0.096 | 0.0038 | 0.0002 |
| 0.7 | 5 | −4.6e7 | 67 | −37 | 1.3 |
| 0.7 | 6 | −2.1e7 | 85 | −12 | 0.22 |
| 0.7 | 8 | 0.2 | 0.085 | 0.0028 | 0.0000 |

Even an extra shell at 0.7 of the smallest exponent, hardly diffuse,
collapses 5-6 Å cuts that def2-SVP/cc-pVDZ survive. Less diffuse functions
move the safe radius in (10 Å at f = 1/3, 8 Å at 0.5 and 0.7), but at f = 0.7
the new shell nearly duplicates the outermost valence one, so near-linear
dependence alone suffices. The fragility is in the hard element-wise cut of
K (it is no longer positive semidefinite, and the SCF finds the near-null
directions where the cut error is largest), not specific to diffuse
functions; a cut that keeps K positive semidefinite in an orthogonalized
basis would be the next thing to try.

### Follow-up: PSD local exchange cut in a whitened basis (`psd_cut.py`)

K_sr = Σ_{Q,i} v_Qi v_Qiᵀ with v_Qi = B^Q_{·i} over Pipek–Mezey occupieds;
each vector is truncated to the atoms within R of orbital i's core atoms
(Mulliken population > 0.1), so the cut K is PSD by construction. The cut is
done in a whitened basis w = W v, and K_cut = M (Σ D w wᵀ D) Mᵀ with M Wᵀ = 1,
so the uncut K is exact (checked to 1e-13). aug-cc-pVDZ, ω = 0.42 Å⁻¹. dE_sr =
cut minus uncut SR-HF energy (µEh), then dual-basis error after b full builds
(mEh per carbon); the uncut route gives 0.109 / 0.005 / 0.0003 on C8.

| C | basis for the cut | R (Å) | dE_sr | b=1 | b=2 | b=3 |
|---|---|---|---|---|---|---|
| 4 | element-wise mask (old) | 3 | −2.2e9 | −4730 | −2236 | −359 |
| 4 | raw AO vectors (PSD) | 3 | −5.9e7 | −469 | −392 | 2.5 |
| 4 | Löwdin S^-1/2 | 3 | 4,604 | 0.144 | 0.0041 | −0.0007 |
| 8 | raw AO vectors (PSD) | 3 | −7.7e8 | −4524 | −42923 | −1742 |
| 8 | Löwdin | 3 | 28,676 | 0.160 | 0.0052 | −0.0006 |
| 8 | Löwdin | 4 | 7,159 | 0.126 | 0.0049 | −0.0002 |
| 8 | Löwdin | 6 | 3,293 | 0.110 | 0.0049 | 0.0003 |
| 8 | (S+1e-3)^-1/2 | 3 | 262,276 | 0.264 | 0.0082 | −0.0007 |
| 8 | (S+1e-3)^-1/2 | 4 | 101,761 | 0.149 | 0.0059 | −0.0001 |
| 8 | (S+1e-3)^-1/2 | 6 | 22,047 | 0.112 | 0.0048 | 0.0003 |
| 8 | (S+1e-2)^-1/2 | 3 | 623,666 | 0.603 | −0.0064 | −0.0054 |
| 8 | (S+1e-2)^-1/2 | 6 | 119,520 | 0.247 | 0.0043 | −0.0013 |
| 8 | (S+1e-1)^-1/2 | 3 | −1,497,860 | 10.7 | −6.4 | −0.71 |
| 8 | (S+1e-1)^-1/2 | 6 | 158,776 | 1.80 | −0.049 | −0.024 |

PSD alone does not help: the raw-AO truncation collapses as badly as the
mask. Whitening does: the Löwdin cut is stable at every R and its error is
erased by the full builds. But Löwdin is not local in aug-cc-pVDZ (C16,
max |S^-1/2| per 3 Å distance bin from 0 Å: 3e2, 1e2, 48, 18, 8.2, 2.0, 0.58),
and neither is the Cholesky whitening L^-1 (6-7 at 18-21 Å, either ordering).

Regularized whitening W = (S+τ)^-1/2, M = (S+τ)^1/2 localizes it:
max |W| at 15-18 Å is 0.58 (τ = 0), 3.3e-2 (1e-3), 1.8e-3 (1e-2), 1.2e-4
(1e-1), while M stays local for every τ (≤ 5e-5 beyond 12 Å). The price is the
cut error, amplified up to ~τ/λ_min in the near-null directions: τ = 1e-3 is
stable at every R and after one full build matches the uncut route (0.112 vs
0.109 at 6 Å); 1e-2 is stable but coarser; 1e-1 is unstable again. So τ ≈
1e-3 gives a local, stable short-range exchange in aug-cc-pVDZ for the
dual-operator route; whether dE_sr per carbon stays constant with chain
length at fixed R (true locality) is the next measurement.

Size test of (S+1e-3)^-1/2 at R = 4 Å (cut minus uncut SR-HF energy; DB error
in mEh per carbon after b full builds):

| C | min eig(S) | dE_sr (mEh) | per carbon | b=1 | b=2 |
|---|---|---|---|---|---|
| 4 | 2.5e-5 | 0.69 | 0.17 | 0.119 | 0.0038 |
| 8 | 1.0e-5 | 102 | 12.7 | 0.149 | 0.0059 |
| 12 | 2.4e-6 | 775 | 64.5 | 0.361 | 0.0158 |

Not size-consistent: the error per carbon follows the amplification bound
τ/λ_min (40, 100, 400), and λ_min falls as the chain grows. A fixed shift buys
locality only while the near-null directions stay shallow. C16 does not fit
in memory here (the reference's dense DF tensors alone are ~13 GB).
Next: damp the near-null directions, W = g (S+τ)^-1/2, M = g (S+τ)^1/2 with
g = S (S+η)^-1, whose amplification (λ+τ)λ/(λ+η)² is bounded independently
of λ_min (`damp@tau@eta`).

Damped whitening `damp@1e-3@1e-4` (τ = 1e-3, η = 1e-4). The R = 1000 Å row is
the damping alone (uncut); "cut only" = R 4 minus R 1000:

| C | R (Å) | dE_sr (mEh) | per carbon | b=1 | b=2 |
|---|---|---|---|---|---|
| 8 | 4 | 41.0 | 5.1 | 0.155 | 0.0042 |
| 8 | 1000 | 21.2 | 2.65 | 0.138 | 0.0042 |
| 12 | 4 | 131.7 | 11.0 | 0.160 | 0.0041 |
| 12 | 1000 | 31.7 | 2.64 | 0.141 | 0.0046 |

η = 1e-3 damps too much (C8: 189 mEh uncut, b=1 0.206).

- The damping error is size-consistent (2.65 → 2.64 mEh per carbon).
- The cut-only error still grows (2.5 → 8.3 mEh per carbon) but much less than
  with the plain shift (12.7 → 64.5); with η bounding the amplification at
  (1 + τ/η)/4 ≈ 2.75, the remaining growth is W's tail at τ = 1e-3.
- After the full builds the route is flat and close to uncut: b=1 0.155 →
  0.160, b=2 0.0042 → 0.0041 mEh per carbon (uncut route: 0.109 / 0.005).
- C16 does not fit (dense DF tensors).

## Short-range exchange screening count (`sr_screen_count.py`, `sr_screen_exact.py`)

Gate from a review: build an exact-erfc short-range K only if its surviving
exchange quartets are <= ~1/3 of Coulomb LinK's at ~60 atoms. def2-SVP, converged
RHF density, omega 0.42/A, term (mn|ls) D_ns kept above 1e-10, shell-level counts,
ratio = erfc / Coulomb survivors.

| Molecule | atoms | Schwarz bound | distance estimator (eps 1e-2 / 1e-6) | exact |
|---|---|---|---|---|
| butane | 14 | 0.994 | 0.993 / 0.994 | 0.968 |
| hexane | 20 | 0.987 | 0.972 / 0.984 | 0.895 |
| caffeine | 24 | 0.981 | 0.947 / 0.972 | - |
| icosane | 62 | 0.971 | 0.589 / 0.681 | - |
| danuglipron | 71 | 0.963 | 0.687 / 0.802 | - |

The estimator, min(Q^e Q^e, Q^c Q^c erfc(w R_eff)), dropped no exact survivor on
butane or hexane. AoIntegrals.jk (direct, 1e-10) erfc vs Coulomb: caffeine 2.1 vs
1.9 s, icosane 9.7 vs 9.4 s, danuglipron 35.2 vs 33.3 s.

Gate not met: 0.6-0.8 at 60-70 atoms, so at best 1.3-1.7x fewer K quartets before
paying for the long-range fit. Exchange is already local through D, and at the
bra-ket distances D allows the erfc kernel is close to Coulomb.

### Large systems: the ratio falls with size (corrects the conclusion above)

The 14–71 atom counts above were too small for screening to reach its asymptote.
`sr_screen_sparse.py` (exact Schwarz counts over all rows; the distance-aware
erfc-R bound on a stride sample of shell rows; "bulk" = shells on atoms within half
the maximum radius of the centroid) on converged def2-SVP RHF densities from
`dump_density.py` (direct ERIs, LinK), omega 0.42 1/A, t 1e-10. Ratio = erfc-R
survivors / Coulomb survivors:

| System | Atoms | Schwarz-only | erfc-R all | erfc-R bulk |
|---|---|---|---|---|
| icosane | 62 | 0.971 | 0.59 | - |
| C40 | 122 | 0.960 | 0.427 | 0.420 |
| C64 | 194 | 0.955 | 0.392 | 0.360 |
| C96 | 290 | 0.953 | 0.372 | 0.348 |
| water 3x3x3 (`water_box.py`) | 81 | 0.945 | 0.680 | 0.750 |
| water 4x4x4 | 192 | 0.932 | 0.458 | 0.559 |

- 1D: the bulk ratio is levelling off near 0.34, i.e. at the 1/3 gate. Coulomb
  survivors per bulk row stopped growing between C64 and C96 (density-matrix decay
  reached), so this is the asymptote, not a transient.
- 3D water: still falling at 192 atoms (bulk 0.75 -> 0.56); both counts per row are
  still growing, Coulomb faster (3x vs 2.3x). The 375-atom cluster density needs
  ~3-4 h of SCF, beyond one 2 h job here, so it is not measured.
- The Schwarz-only bound never helps (0.93-0.97): any gain needs the distance-aware
  bound inside the K build. erfc-R is an estimate validated (no exact survivor
  dropped) only on butane/hexane; at large size it is not checked against exact.

### Rigorous distance bound: CSB (Thompson & Ochsenfeld 2017), counted and timed

ferric already had CSB, `|(mu nu|lam sig)| <= min(Q Q, M_ml M_ns, M_ms M_nl)` with
`M = sqrt(max|(mu mu|lam lam)|)`, in its Rust screening (`[scf] screening = "csb"`).
PR #786 exposes it to Python: `AoIntegrals.csb_m()` and `AoIntegrals.jk(...,
screening="csb")`. `sr_screen_exact.py` checks the bound against exact quartets
(butane, hexane: max |exact|/bound = 1.000000 for coulomb and erfc, never above).

Survivor ratio, erfc / coulomb, bulk shells (`sr_screen_sparse.py`; CSB on both):

| System | Atoms | erfc-R estimate | CSB (rigorous) |
|---|---|---|---|
| C40 | 122 | 0.418 | 0.455 |
| C64 | 194 | 0.362 | 0.405 |
| C96 | 290 | 0.345 | 0.379 |
| water 3x3x3 | 81 | 0.750 | 0.923 |
| water 4x4x4 | 192 | 0.559 | 0.766 |

Direct J/K build time, `csb_k_time.py` (def2-SVP, omega 0.42 1/A, t 1e-10; noisy,
shared 4-core box):

| System | coulomb Schwarz | erfc Schwarz | erfc CSB | CSB speedup | erfc-CSB / coulomb |
|---|---|---|---|---|---|
| C40 | 62.0 s | 70.7 s | 41.6 s | 1.70x | 0.67 |
| C64 | 176.4 s | 185.6 s | 122.3 s | 1.52x | 0.69 |
| water 4x4x4 | 189.7 s | 195.8 s | 185.4 s | 1.06x | 0.98 |

max |K_csb - K_schwarz| <= 5.2e-11 everywhere. CSB on Coulomb drops nothing and costs
~8%.

- 1D: CSB is ~10% looser than the estimate and still reaches 0.38.
- 3D: CSB is much looser (0.77 vs 0.56 at 192 atoms): its M M term uses the diagonal
  (mu mu|lam lam) and ignores how weakly each pair overlaps, which in a 3D cluster is
  most pairs. A tighter rigorous 3D bound needs per-pair overlap (e.g. Gaussian
  envelopes of each charge distribution).
- Time tracks counts less well as N grows (C64: count 0.40, time 0.69): the direct
  loop visits every (s3 <= s1, s4) candidate per bra pair and only skips the
  integral, so the O(N^4) candidate walk is not removed. The time also includes SR J.
  Realizing the count needs a LinK-style sorted ket list per bra that breaks early on
  the CSB bound.

### LinK with CSB (`link_csb_time.py`, ferric PR #787)

K only (no J), LinK builder through `AoIntegrals.link_k`, def2-SVP converged
densities, ω = 0.42 Å⁻¹, thresh 1e-10, 1 BLAS thread, shared 4-core box.

| system | coulomb Schwarz | erfc Schwarz | erfc CSB | erfc CSB + rows | erfc CSB / coulomb (time) | (quartets) |
|---|---|---|---|---|---|---|
| C40 (122 atoms) | 26.4 s | 28.0 s | 15.5 s | 16.0 s | 0.59 | 0.46 |
| C64 (194 atoms) | 48.7 s | 52.3 s | 26.9 s | 25.4 s | 0.55 | 0.41 |
| water 4×4×4 (192 atoms) | 84.1 s | 116.9 s | 73.2 s | 69.6 s | 0.87 | 0.68 |

- In LinK the time follows the quartet count: the O(N⁴) candidate walk that hid
  the direct loop's CSB saving is gone. erfc + CSB is 1.8–1.9× faster than erfc
  + Schwarz in the chains and 1.6× in water.
- The quartet ratios match the survivor counts measured earlier (C40 0.46,
  C64 0.41), so the earlier counting was the right predictor.
- Coulomb gains nothing from CSB (≤1% fewer quartets).
- The ket-row prefilter skips 1.5–13 M rows but changes the time by ≤6%, inside
  the noise of this shared box (water coulomb even read slower with it on). The
  skipped rows were cheap to walk; the cost is the quartets computed, which the
  prefilter cannot change by construction. max|dK| between builds ≤ 5.2e-10.
- erfc quartets cost ~25% more each than Coulomb ones (C40: 0.20 vs 0.16 µs).

## How small can the long-range fitting basis be? (`lr_aux.py`, `lr_lowrank.py`)

wB97X/def2-SVP (ω = 0.3), converged exact-SR density, def2-universal-jkfit
with primitives above an exponent cut (and shells above `lmax`) dropped.
Exchange-energy error of the fit at fixed density, against exact erf / erfc K
(µEh; the erfc column fits the short-range band with the same basis):

| system | cut | lmax | naux | erf (LR) | erfc (SR) |
|---|---|---|---|---|---|
| C4 | all | – | 480 | 0.0003 | 22 |
| C4 | 1 | – | 246 | 0.17 | 8.3e5 |
| C4 | 0.6 | – | 182 | 9.3 | 1.1e6 |
| C20 | all | – | 2256 | 0.0013 | 112 |
| C20 | 3 | – | 1976 | 0.0029 | 1.5e6 |
| C20 | 1 | – | 1158 | 0.26 | 4.1e6 |
| C20 | 1 | 2 | 1018 | 2.8 | 4.1e6 |
| C20 | 0.6 | – | 838 | 14 | 5.5e6 |

- The LR band does not need the tight functions: cut = 1 keeps 51% of the
  aux basis at 0.26 µEh on 62 atoms (0.17 on 14), so the error grows far
  slower than the atom count. The same cut destroys the SR fit.
- Dropping f and higher shells costs more than dropping tight ones.
- Global low rank (`lr_lowrank.py`: Coulomb-fitted density, erf metric,
  top eigenmodes of V^-1/2 W V^-1/2) needs ~48% of naux on C4 for the same
  accuracy, starts from an 18.5 µEh full-rank error, and loses locality.
  Dropped.
- Energies at fixed density, not SCF energies. A 2x smaller LR tensor alone
  does not bring C40 into a 15 GB / 13 GB-disk container: RI-J's tensor is
  the same 16.9 GB.

### Trimmed long-range fitting basis in a whole SCF (`lr_aux_scf.py`)

wB97X/def2-SVP, short-range exchange exact (LinK + CSB), long-range exchange
fitted with `df_k_aux` = def2-universal-jkfit or a trimmed copy passed as a
`BasisSet` (ferric #790); the Coulomb fit stays full. 4 threads, shared box.

| LR fit basis | C4 fns | C4 dE (uEh) | C20 fns | C20 dE (uEh) | C20 wall (s) |
|---|---|---|---|---|---|
| full (bundled name) | 480 | 0 | 2256 | 0 | 110.5 |
| full, rebuilt from JSON | 480 | 0.00 | 2256 | -0.00 | 107.1 |
| exponent <= 1 | 246 | 0.17 | 1158 | 0.25 | 81.8 |
| exponent <= 1, l <= 2 | 218 | 2.37 | 1018 | 2.79 | 78.0 |
| exponent <= 0.6 | 182 | 9.34 | 838 | 14.00 | 79.1 |

Every run took 10 iterations. The SCF energy error equals the fixed-density
error (variational fit). Going from 14 to 62 atoms the exponent<=1 error moves
0.17 -> 0.25 uEh, far less than the atom count, so the error per atom falls.
Halving the LR basis cuts the whole C20 SCF by ~26% (110 -> 82 s); the
remaining time is the exact SR exchange, the Coulomb fit and the XC grid.

### The exponent cut across elements, and a kernel-chosen replacement

`lr_aux_elements.py` (log: `lr_aux_elements.log`): the exponent <= 1 cut's
SCF error is element- and environment-dependent: 6.9 uEh on HBr, 2.7 GeH4,
2.1 HCl, 0.66 water, but 0.05 benzene and 0.16 sulfamethoxazole (17 heavy
atoms). Neighbouring atoms' fit functions cover what each atom's cut drops,
so the error is not additive over atoms; isolated heavy atoms are the worst
case. Exponent <= 3 is exact everywhere (<= 0.01 uEh); <= 0.6 fails (22-650).

`lr_aux_cd.py` (log: `lr_aux_cd.log`): per-element pivoted Cholesky of the
erf metric, whole shells, one relative tolerance. Error (uEh) @ fraction kept:

| molecule | cut exp<=1 | CD 1e-5 | CD 1e-6 | CD 1e-7 |
|---|---|---|---|---|
| butane | 0.17 @ 0.51 | 0.50 @ 0.51 | 0.02 @ 0.74 | 0.01 @ 0.77 |
| water | 0.66 @ 0.45 | 4.92 @ 0.49 | 0.18 @ 0.60 | 0.04 @ 0.69 |
| HCl | 2.12 @ 0.36 | 32.6 @ 0.32 | 0.98 @ 0.49 | 0.98 @ 0.49 |
| HF | 1.10 @ 0.34 | 26.8 @ 0.41 | 0.45 @ 0.49 | 0.25 @ 0.60 |
| SiF4 | 0.71 @ 0.35 | 6.44 @ 0.35 | 0.87 @ 0.39 | 0.25 @ 0.49 |
| CH3Br | 1.60 @ 0.31 | 68.3 @ 0.27 | 1.45 @ 0.37 | 0.34 @ 0.42 |
| sulfamethoxazole | 0.16 @ 0.48 | 1.20 @ 0.43 | 0.08 @ 0.57 | 0.03 @ 0.64 |

Verdict: the Cholesky selection removes the per-element choice and bounds the
worst case (1e-7: every molecule <= 1 uEh), but at EQUAL size it compresses
no better than the exponent cut; at 1e-7 it keeps 42-77% of the functions.
It selects per atom, so it cannot use the neighbour coverage that makes the
cut look good in larger molecules.
