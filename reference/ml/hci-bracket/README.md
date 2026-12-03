# Two-sided energy brackets for selected CI (idea #9)

Branch `proto/ms-hci-bracket` (from `proto/hci-pt2`). Status: final. VERDICT: NO-GO (as a certificate), see the end.

## What was tested

A selected-CI wavefunction `psi` (energy `E = <H>`) gives a rigorous UPPER bound. The idea is to
add a rigorous LOWER bound from the variance `sigma^2 = <H^2> - E^2`, which HCI gets almost free
because it already forms `H|psi>` on the first-order interacting space:

* **Temple** (1928): `E0 >= E - sigma^2 / (rho - E)`, valid if `E < rho <= E1`.
* **Lehmann-Maehly** (Lehmann 1949, generalised Temple): from the `j` lowest Ritz vectors of a
  `k`-step Lanczos space started at `psi`, with `theta_j < rho <= E_j` (j-th excited, 0-based `E_j`
  is the (j+1)-th root), the eigenvalues `mu` of `B y = mu A y`, `A = diag(rho - theta)`,
  `B = <(H-rho) u_a | (H-rho) u_b>` give `E_i >= rho - mu_i`. `j=1,k=1` is Temple exactly (checked
  analytically in `lehmann()`); `j=1,k>1` is Temple on the Krylov-improved Ritz vector.
* **PM-style self-consistent chain** (after Pollak & Martinazzo, see "Novelty"): a bound for the
  level `m` obtained with a seed at root `m+1` is fed back as `rho` for level `m-1`, ... down to
  the ground state. My implementation is a plain recursion of the Lehmann bound above, NOT a
  transcription of their equations (I could not open the papers, see "Novelty"), so call it
  "PM-style".

All of these need a number `rho <= E1` (lowest root of the SAME Ms sector, here all
spatial/spin symmetries together because ferric's selected-CI prototype carries no point-group
labels), and that is where this idea lives or dies.

## Setup (what is, and is not, the HCI prototype)

* The HCI+PT2 prototype on `proto/hci-pt2` is Rust and the lane rules forbid `cargo`, so it was
  NOT run. I re-implemented the needed pieces in numpy on top of ferric's integrals
  (`fcidump.integrals` from the shared build): `fci_core.py` = exact full-space
  `sigma = H C` (Knowles-Handy, validated: symmetric to 1e-14 relative and FCI energy
  -76.11994842 for H2O equals `run_casci` -76.119948417, see "Verification").
* Because the FCI spaces are small (245k / 627k determinants) `H|psi>` is formed on the WHOLE space,
  so `sigma^2` is exact and identical to what HCI's first-order-space formation would give. The
  "selected space" is a mask on the FCI determinant grid.
* **Selection is NOT HCI's heat-bath rule.** I used a CIPSI-like rule on the exact `H|psi>`: add every
  determinant `a` outside the space with `(H psi)_a^2 / (E - H_aa) > delta` (denominator floored at
  -1e-3), repeat until stable, then lower `delta`. The bracket formulas are selection-agnostic (any
  subspace gives a valid upper bound and the bounds only use `psi`), but the numbers of determinants
  at a given error are not HCI's.
* PT2 is the Epstein-Nesbet sum `sum_{a not in S} (H psi)_a^2 / (E - H_aa)` over the full complement.
* Systems (6-31G, all with ferric exact-J/K RHF canonical orbitals, Ms=0 sector, no symmetry):
  * H2O (R_OH 0.958 A, 105.5 deg), 1 frozen core, 12 active orbitals, 4a4b, 245,025 dets.
  * N2 at 1.10 A (equilibrium) and 2.20 A (stretched stress test), 2 frozen cores, **only the lowest
    12 of the 16 remaining orbitals are active (top four virtuals dropped)**, 5a5b, 627,264 dets.
    A full 16-orbital N2 (19M dets) was out of reach of a numpy sigma. This is a deviation from the
    brief ("6-31G frozen core"); it makes the FCI oracle feasible.
  * C2 was not attempted (time).
* "% of eff." counts only determinants carrying weight (>1e-9) in the FCI ground state, i.e. the
  determinants that are not killed by spatial symmetry; the brief's "% of FCI space" is the plain
  fraction of all Ms=0 determinants.
* Oracle: the lowest 4 roots of the Ms=0 sector by Lanczos (scipy `eigsh`) on the full space.

## Reproduce

```bash
source /home/user/ferric-ml/env.sh
cd reference/ml/hci-bracket
nohup $PY run_study.py h2o      > logs/h2o.log 2>&1 &    # ~1.5 h on a shared core, resumable (cache/, results/)
nohup $PY run_study.py n2_1.10  > logs/n2.log 2>&1 &     # ~1 h for the rows shown (stopped at 2555 dets)
$PY run_study.py n2_2.20                                  # stress case (see below)
$PY weyl.py h2o                                           # ||PHQ|| of the last selected space
python3 make_tables.py h2o; python3 make_tables.py n2_1.10   # -> results/tables_*.md (full tables)
```
Raw per-size rows: `results/<system>.json`. Everything below is copied from those tables.

## Verification

* `sigma` symmetric (`<b|Ha> = <a|Hb>` to 1e-14 relative on random vectors); lowest root of the full space
  equals ferric `run_casci` for H2O (-76.11994842 vs -76.119948417).
* Every oracle-seeded bound (Temple, Lehmann j=1..3, chain) was checked against E_FCI at every size:
  H2O 72 bounds, N2 54 bounds, **0 violations** (they are mathematically guaranteed GIVEN a true E1; this is
  a check of the code, not of the idea). `lehmann()` reduces to Temple for j=1,k=1 (algebra in the code review above).
* The convergence of PT2 and E_var behaves like the HCI prototype (err_var+PT2 is 10-100x below err_var).

## Results (mEh; full tables in the appendix)

Temple with the ORACLE E1 (FCI second root of the Ms=0 sector; non-rigorous as a method, rigorous as a
formula given that input). H2O gap E1-E0 = 285.0 mEh, N2(1.10 A) gap = 295.4 mEh (both triplet-dominated):

| system | n_det | % FCI | err_var | err_var+PT2 | Temple width | width/err | PT2 position in bracket |
|---|---:|---:|---:|---:|---:|---:|---:|
| H2O | 443 | 0.18 | 5.215 | -0.218 | 103.3 | 19.8 | 0.95 |
| H2O | 1839 | 0.75 | 1.394 | +0.030 | 27.13 | 19.5 | 0.95 |
| H2O | 5507 | 2.25 | 0.276 | +0.009 | 6.093 | 22.1 | 0.96 |
| H2O | 8746 | 3.57 | 0.101 | +0.003 | 2.394 | 23.7 | 0.96 |
| H2O | 12387 | 5.06 | 0.039 | +0.001 | 0.983 | 24.9 | 0.96 |
| N2 1.10 A | 673 | 0.11 | 2.091 | -0.156 | 29.56 | 14.1 | 0.92 |
| N2 1.10 A | 1235 | 0.20 | 1.223 | -0.069 | 17.43 | 14.2 | 0.93 |
| N2 1.10 A | 2555 | 0.41 | 0.570 | -0.018 | 8.446 | 14.8 | 0.93 |

1. **Temple width is a fixed multiple (13-25x, growing slowly) of the true error at every size**, because
   `sigma^2/err` is roughly the mean excitation energy of the missing correlation (~5 Eh) and the gap is
   0.29 Eh. It crosses 1 mEh only at 5.06% of the H2O space (a hair above the 5% line) and has not
   reached 1 mEh for N2 in the rows I could afford (8.4 mEh at 0.41%). This fails the NO-GO test
   (width > 10x error everywhere) for Temple, and the GO test (<= 1 mEh at <= 5%) only just misses on H2O.
2. **Lehmann with a k-step Krylov vector (oracle E1)** tightens the absolute width a lot
   (H2O, 5507 dets: 6.09 -> 0.615 (k=2) -> 0.081 (k=3) -> 0.018 (k=4) -> 0.005 (k=5) mEh) but the ratio to
   the error of the upper bound theta1(k) stays 9-23x (H2O k=6: 10-11x; k=2: 12-23x, getting worse as the
   space grows). The price is that the k-th Krylov vector lives in the (k-1)-th interacting space:
   19% (k=2), 25% (k>=3, i.e. the whole symmetry-allowed space) of the H2O FCI space, 14%/25% for N2. In
   spaces this small H|psi> already touches 24% of the full space, so "<= 5% of the FCI space" cannot be
   met by anything beyond Temple, and the k>=3 numbers are a statement about full-space Lanczos, not selected CI.
3. **j=2,3 Lehmann and the PM-style chain were n/a at every size** (`theta_j(k) < rho = E_j` never held for
   k<=6: the second Ritz value of a Krylov space started at a near-ground psi sits above the third exact
   root, 27 mEh above E1 in H2O). So the self-consistent chain never ran in this setting.
4. **PT2 sits at 0.89-0.96 of the way from the lower to the upper end of the bracket**, i.e. the PT2-corrected
   energy is essentially at the top; the true energy is far inside the bracket's upper 4-10%. The bracket
   is a conservative error bar of ~15-25x the actual error, not an estimate.

### The lower bound on E1 (the weak spot)

* **Rigorous routes tried:** Weyl on the block split `D = PHP + QHQ` needs `||PHQ||`; measured 2.166 Eh for the
  8746-det H2O space against a gap of 0.285 Eh: useless (`weyl.py`). Lehmann for E1 itself needs a lower
  bound for E2, and so on without end; I found no cheap rigorous seed. So **no rigorous E1 lower bound was
  obtained; every number above that uses E1 uses the FCI oracle** and is labelled so.
* **Non-oracle seeds (T4 in the appendix, NOT rigorous):** rho = second root of H restricted to the selected
  space (an upper bound of E1, 91-1400 mEh too high). The resulting Temple bound was NOT violated at any size
  and is even tighter than the oracle one (H2O 12387 dets: -0.705 vs -0.943 mEh below E_FCI), because the
  sensitivity `dL/d rho = sigma^2/(rho-E)^2` is tiny. The Ritz-value seed of the Krylov space was violated
  8 of 60 times in H2O (<= 0.02 mEh above E_FCI) and once in N2. So a practical, unproven E1 estimate gives a
  usable-looking but uncertified bracket; it is not a certificate.
* **Stress case N2 at 2.20 A (cache/results kept, run stopped after 2 rows at 62 dets):** the Ms=0 gap E1-E0
  is only **5.0 mEh** (triplet nearly degenerate). Temple needs `E_var < E1`, i.e. err < 5 mEh; the first
  rows had err 101.7 mEh and Temple was invalid. A bracket at stretched geometries would need
  symmetry/spin-resolved E1 (singlet-only roots), not done here. Ms=0 without spin adaptation is a real
  handicap of this study: the E1 used is the triplet, not the singlet excitation of the same symmetry.

## Novelty position

Literature check (web search only, abstracts and snippets; the full papers were NOT readable, nature.com
and pmc.ncbi.nlm.nih.gov were not reachable from the sandbox, so the PM equations are re-derived/approximated, not copied):

* Verified: Martinazzo & Pollak, PNAS 117, 16181 (2020) (generalised Temple lower bound, Lanczos based);
  Pollak & Martinazzo, J. Chem. Phys. 152, 244110 (2020) (self-consistent lower bounds, a lower bound for one
  state used for the others, Lehmann-type for the first excited state from the Lanczos basis); JCTC 17, 1535
  (2021) (Coulombic systems); ACS Phys. Chem Au 2, 23 (2022) (atoms with correlated Gaussians); arXiv:2301.02827
  (few-electron atoms, sub-ppm); Sci. Rep. 2021 (comparison with Lehmann). All are applied to atoms and model
  potentials with explicit basis sets.
* Verified by search: I found NO paper applying PM/Temple/Lehmann bounds to heat-bath, CIPSI or other selected CI.
  This is absence of evidence from a short abstract-level search, not a proof of novelty. Variance
  extrapolation of selected CI (not a bound) is established practice and not tested here.
* Not verified: the exact PM formulas and their treatment of the top seed of the chain.

## What productizing in Rust would take

Variance is free from the HCI `H|psi>` (needs the full first-order space incl. the PT2 determinants: n_fo
was 24% of the H2O space, the PT2 list in the prototype). Temple then costs nothing, Lehmann k=2 needs
`H^2|psi>` (second-order space, orders of magnitude bigger than the first-order one beyond tiny systems).
The blocker is not engineering but a trustworthy E1 lower bound; without it the output could only be shipped as
`bracket_with_assumed_E1`, flagged non-rigorous, with a spin-/symmetry-resolved E1 estimate from a second
root of the selected H.

## Verdict: NO-GO (as a rigorous certificate); PARTIAL value as a labelled error bar

* NO-GO criterion met for the rigorous-in-spirit Temple bracket: width/err = 13-25x at every size, in both systems
  (>10x everywhere for Temple; Lehmann's ratio is 9-23x, borderline).
* GO criterion (<= 1 mEh, <= 5% of the FCI space, never violated) is not met by a method that needs no more than
  the first-order space: Temple reaches 0.98 mEh only at 5.06% (H2O) and with an ORACLE E1; anything tighter needs
  the k-th Krylov space (>= 19% of the space here).
* The never-violated property held for all oracle-seeded bounds (126 checks) but does not exist for any bound I
  could build without the oracle.
* Caveats: selection is CIPSI-like not HCI; N2 uses 12 of 16 non-core orbitals; Ms=0 sector, no symmetry, so E1 is
  a triplet; N2 reached only 0.41% of its space; C2 and a full 16-orbital N2 were not run; 6-31G spaces are so small
  that Krylov spaces fill the whole symmetric space (the Lehmann(k) cost argument would change in big spaces,
  where it is worse, not better).

## Appendix: full tables

### h2o: FCI space 245025 dets (Ms=0, no symmetry), 61411 of them carry weight in the FCI ground state (>1e-9); FCI roots -76.119948, -75.834964, -75.808044, -75.753338  (gap E1-E0 = 285.0 mEh)

**T1. Variational / PT2 / Temple (oracle E1).** err = E - E_FCI; width = E - L (mEh). `n_fo` = determinants in H|psi> (first-order space, what HCI touches).

| delta | n_det | % of FCI | % of eff. | n_fo % | err_var | var (Eh^2) | err_var+PT2 | Temple L-E_FCI | width | width/err | PT2 pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | 0.00 | 0.01 | 1.1 | 103.244 | 3.32e-01 | -14.813 | -1721.774 | 1825.018 | 17.7 | 0.94 |
| 0.001 | 43 | 0.02 | 0.07 | 2.9 | 59.145 | 1.79e-01 | -0.485 | -733.399 | 792.544 | 13.4 | 0.92 |
| 0.0003 | 118 | 0.05 | 0.19 | 4.4 | 25.154 | 8.58e-02 | 1.304 | -304.996 | 330.150 | 13.1 | 0.93 |
| 0.0001 | 192 | 0.08 | 0.31 | 5.1 | 13.167 | 5.38e-02 | 0.127 | -184.728 | 197.895 | 15.0 | 0.93 |
| 3e-05 | 286 | 0.12 | 0.47 | 5.8 | 7.661 | 4.04e-02 | -0.401 | -138.113 | 145.774 | 19.0 | 0.94 |
| 1e-05 | 443 | 0.18 | 0.72 | 8.9 | 5.215 | 2.89e-02 | -0.218 | -98.058 | 103.274 | 19.8 | 0.95 |
| 3e-06 | 982 | 0.40 | 1.60 | 13.9 | 2.748 | 1.50e-02 | -0.015 | -50.564 | 53.312 | 19.4 | 0.95 |
| 1e-06 | 1839 | 0.75 | 2.99 | 16.8 | 1.394 | 7.69e-03 | 0.030 | -25.735 | 27.129 | 19.5 | 0.95 |
| 3e-07 | 3322 | 1.36 | 5.41 | 19.7 | 0.633 | 3.70e-03 | 0.024 | -12.386 | 13.019 | 20.6 | 0.95 |
| 1e-07 | 5507 | 2.25 | 8.97 | 22.1 | 0.276 | 1.73e-03 | 0.009 | -5.817 | 6.093 | 22.1 | 0.96 |
| 3e-08 | 8746 | 3.57 | 14.24 | 23.5 | 0.101 | 6.82e-04 | 0.003 | -2.293 | 2.394 | 23.7 | 0.96 |
| 1e-08 | 12387 | 5.06 | 20.17 | 24.2 | 0.039 | 2.80e-04 | 0.001 | -0.943 | 0.983 | 24.9 | 0.96 |

PT2 pos = (E_var + PT2 - L)/(E_var - L): 0 = on the lower bound, 1 = on E_var, >1 above E_var (wrong sign), <0 below the lower bound.

**T2.1. Lehmann j=1 (Temple on the k-step Lanczos Ritz vector), seed rho = oracle E1.** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -132.882 / 144.444 (x12.5) | -32.418 / 35.567 (x11.3) | -9.891 / 10.906 (x10.7) | -3.762 / 4.199 (x9.6) | -1.697 / 1.886 (x10.0) |
| 0.001 | 43 | -90.536 / 98.864 (x11.9) | -28.146 / 30.801 (x11.6) | -9.667 / 10.631 (x11.0) | -3.480 / 3.876 (x9.8) | -1.539 / 1.730 (x9.1) |
| 0.0003 | 118 | -66.403 / 71.571 (x13.8) | -15.469 / 16.991 (x11.2) | -5.627 / 6.229 (x10.4) | -2.224 / 2.470 (x10.0) | -0.932 / 1.052 (x8.8) |
| 0.0001 | 192 | -36.640 / 39.747 (x12.8) | -9.921 / 10.817 (x12.1) | -2.894 / 3.252 (x9.1) | -1.431 / 1.598 (x9.6) | -0.638 / 0.718 (x8.9) |
| 3e-05 | 286 | -16.104 / 17.273 (x14.8) | -3.925 / 4.220 (x14.3) | -0.977 / 1.066 (x11.9) | -0.367 / 0.401 (x11.6) | -0.151 / 0.165 (x11.7) |
| 1e-05 | 443 | -9.054 / 9.670 (x15.7) | -1.889 / 2.039 (x13.5) | -0.510 / 0.561 (x11.1) | -0.202 / 0.223 (x10.9) | -0.084 / 0.093 (x10.3) |
| 3e-06 | 982 | -3.849 / 4.104 (x16.1) | -0.723 / 0.780 (x13.7) | -0.202 / 0.222 (x11.2) | -0.078 / 0.087 (x10.3) | -0.033 / 0.037 (x9.5) |
| 1e-06 | 1839 | -2.107 / 2.231 (x18.1) | -0.384 / 0.412 (x15.0) | -0.093 / 0.101 (x11.9) | -0.034 / 0.038 (x11.1) | -0.014 / 0.016 (x10.6) |
| 3e-07 | 3322 | -1.270 / 1.333 (x21.0) | -0.180 / 0.192 (x16.4) | -0.041 / 0.044 (x14.3) | -0.012 / 0.014 (x12.1) | -0.005 / 0.005 (x11.3) |
| 1e-07 | 5507 | -0.586 / 0.615 (x21.3) | -0.077 / 0.081 (x17.4) | -0.016 / 0.018 (x15.0) | -0.005 / 0.005 (x12.2) | -0.002 / 0.002 (x11.2) |
| 3e-08 | 8746 | -0.183 / 0.192 (x22.1) | -0.024 / 0.025 (x19.5) | -0.005 / 0.005 (x16.4) | -0.001 / 0.001 (x13.4) | -0.000 / 0.000 (x11.3) |
| 1e-08 | 12387 | -0.064 / 0.066 (x22.8) | -0.008 / 0.008 (x20.2) | -0.001 / 0.001 (x16.9) | -0.000 / 0.000 (x13.9) | -0.000 / 0.000 (x11.0) |
| support % (last row) | | 19.2 | 25.1 | 25.1 | 25.1 | 25.1 |

**T2.2. Lehmann j=2 (two lowest Ritz vectors), seed rho = oracle E2 (third root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 43 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 118 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 192 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 286 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 443 | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 982 | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1839 | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 3322 | n/a | n/a | n/a | n/a | n/a |
| 1e-07 | 5507 | n/a | n/a | n/a | n/a | n/a |
| 3e-08 | 8746 | n/a | n/a | n/a | n/a | n/a |
| 1e-08 | 12387 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 19.2 | 25.1 | 25.1 | 25.1 | 25.1 |

**T2.3. Lehmann j=3, seed rho = oracle E3 (fourth root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 43 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 118 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 192 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 286 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 443 | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 982 | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1839 | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 3322 | n/a | n/a | n/a | n/a | n/a |
| 1e-07 | 5507 | n/a | n/a | n/a | n/a | n/a |
| 3e-08 | 8746 | n/a | n/a | n/a | n/a | n/a |
| 1e-08 | 12387 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 19.2 | 25.1 | 25.1 | 25.1 | 25.1 |

**T3. PM-style self-consistent chain (seed at oracle E_{m+1}, chain down to level 1).** L - E_FCI (mEh).

| delta | n_det | m=2,k=3 | m=2,k=4 | m=2,k=6 | m=3,k=3 | m=3,k=4 | m=3,k=6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 43 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 118 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 192 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 286 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 443 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 982 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1839 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 3322 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-07 | 5507 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-08 | 8746 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-08 | 12387 | n/a | n/a | n/a | n/a | n/a | n/a |

**T4. Non-oracle seeds (NOT rigorous).** L - E_FCI (mEh); a positive entry = bound VIOLATED. S-seed: rho = 2nd root of H restricted to the selected space (an upper bound of E1). Ritz-seed: rho = 2nd Ritz value of the same k-step Krylov space.

| delta | n_det | Temple S-seed | LM k=3 S | LM k=6 S | LM k=3 Ritz | LM k=6 Ritz | E1 err of S seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -105.779 | -2.793 | -0.129 | -0.205 | -0.140 | 1405.1 |
| 0.001 | 43 | -57.412 | -2.806 | -0.118 | -0.418 | -0.120 | 1309.8 |
| 0.0003 | 118 | -48.320 | -2.522 | -0.131 | -0.051 | -0.067 | 907.7 |
| 0.0001 | 192 | -34.871 | -1.818 | -0.100 | -0.036 | -0.048 | 847.9 |
| 3e-05 | 286 | -82.029 | -2.327 | -0.089 | 0.005 | -0.010 | 173.4 |
| 1e-05 | 443 | -59.185 | -1.129 | -0.049 | 0.021 | -0.005 | 168.9 |
| 3e-06 | 982 | -31.284 | -0.442 | -0.020 | 0.008 | -0.001 | 159.9 |
| 1e-06 | 1839 | -16.473 | -0.244 | -0.009 | 0.003 | -0.001 | 147.0 |
| 3e-07 | 3322 | -8.369 | -0.121 | -0.003 | 0.001 | -0.000 | 126.9 |
| 1e-07 | 5507 | -4.100 | -0.054 | -0.001 | 0.000 | -0.000 | 111.7 |
| 3e-08 | 8746 | -1.686 | -0.018 | -0.000 | 0.000 | -0.000 | 96.9 |
| 1e-08 | 12387 | -0.705 | -0.006 | -0.000 | 0.000 | -0.000 | 91.2 |

violations among the 60 non-oracle entries above: 8

Oracle-seeded bounds checked: 72, violations: 0.


### n2_1.10: FCI space 627264 dets (Ms=0, no symmetry), 148538 of them carry weight in the FCI ground state (>1e-9); FCI roots -108.999941, -108.704522, -108.704218, -108.656845  (gap E1-E0 = 295.4 mEh)

**T1. Variational / PT2 / Temple (oracle E1).** err = E - E_FCI; width = E - L (mEh). `n_fo` = determinants in H|psi> (first-order space, what HCI touches).

| delta | n_det | % of FCI | % of eff. | n_fo % | err_var | var (Eh^2) | err_var+PT2 | Temple L-E_FCI | width | width/err | PT2 pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | 0.00 | 0.01 | 0.4 | 62.739 | 1.42e-01 | -7.125 | -547.803 | 610.542 | 9.7 | 0.89 |
| 0.001 | 28 | 0.00 | 0.02 | 1.0 | 41.304 | 1.00e-01 | -2.571 | -353.717 | 395.021 | 9.6 | 0.89 |
| 0.0003 | 67 | 0.01 | 0.05 | 1.9 | 23.561 | 5.95e-02 | -0.570 | -195.286 | 218.847 | 9.3 | 0.89 |
| 0.0001 | 139 | 0.02 | 0.09 | 2.9 | 13.070 | 3.50e-02 | -0.095 | -110.955 | 124.025 | 9.5 | 0.89 |
| 3e-05 | 260 | 0.04 | 0.18 | 3.7 | 5.573 | 1.85e-02 | -0.319 | -58.177 | 63.750 | 11.4 | 0.91 |
| 1e-05 | 376 | 0.06 | 0.25 | 4.6 | 3.538 | 1.34e-02 | -0.262 | -42.311 | 45.849 | 13.0 | 0.92 |
| 3e-06 | 673 | 0.11 | 0.45 | 7.1 | 2.091 | 8.67e-03 | -0.156 | -27.465 | 29.556 | 14.1 | 0.92 |
| 1e-06 | 1235 | 0.20 | 0.83 | 10.4 | 1.223 | 5.13e-03 | -0.069 | -16.209 | 17.432 | 14.2 | 0.93 |
| 3e-07 | 2555 | 0.41 | 1.72 | 14.1 | 0.570 | 2.49e-03 | -0.018 | -7.876 | 8.446 | 14.8 | 0.93 |

PT2 pos = (E_var + PT2 - L)/(E_var - L): 0 = on the lower bound, 1 = on E_var, >1 above E_var (wrong sign), <0 below the lower bound.

**T2.1. Lehmann j=1 (Temple on the k-step Lanczos Ritz vector), seed rho = oracle E1.** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -57.420 / 66.605 (x7.3) | -20.995 / 24.698 (x6.7) | -12.290 / 13.883 (x8.7) | -5.939 / 6.584 (x10.2) | -2.556 / 2.807 (x11.2) |
| 0.001 | 28 | -37.136 / 41.950 (x8.7) | -10.513 / 12.047 (x7.9) | -4.290 / 4.897 (x8.1) | -2.096 / 2.369 (x8.7) | -1.010 / 1.127 (x9.7) |
| 0.0003 | 67 | -28.275 / 31.705 (x9.2) | -8.439 / 9.408 (x9.7) | -2.921 / 3.264 (x9.5) | -1.200 / 1.350 (x9.0) | -0.585 / 0.654 (x9.5) |
| 0.0001 | 139 | -20.967 / 23.084 (x10.9) | -5.736 / 6.311 (x11.0) | -1.897 / 2.097 (x10.5) | -0.761 / 0.840 (x10.6) | -0.330 / 0.362 (x11.6) |
| 3e-05 | 260 | -9.916 / 10.901 (x11.1) | -2.872 / 3.148 (x11.4) | -0.952 / 1.046 (x11.2) | -0.363 / 0.398 (x11.4) | -0.143 / 0.156 (x11.4) |
| 1e-05 | 376 | -5.682 / 6.200 (x12.0) | -1.492 / 1.634 (x11.6) | -0.481 / 0.530 (x11.0) | -0.187 / 0.206 (x10.9) | -0.079 / 0.087 (x11.1) |
| 3e-06 | 673 | -3.155 / 3.405 (x13.6) | -0.694 / 0.751 (x13.1) | -0.188 / 0.205 (x11.8) | -0.066 / 0.072 (x10.8) | -0.027 / 0.030 (x10.5) |
| 1e-06 | 1235 | -1.627 / 1.759 (x13.3) | -0.339 / 0.367 (x12.9) | -0.087 / 0.096 (x11.6) | -0.029 / 0.032 (x10.2) | -0.012 / 0.013 (x9.6) |
| 3e-07 | 2555 | -0.690 / 0.742 (x14.2) | -0.139 / 0.149 (x14.1) | -0.035 / 0.038 (x12.3) | -0.011 / 0.013 (x10.6) | -0.005 / 0.005 (x9.9) |
| support % (last row) | | 13.7 | 24.8 | 24.9 | 24.9 | 24.9 |

**T2.2. Lehmann j=2 (two lowest Ritz vectors), seed rho = oracle E2 (third root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 28 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 67 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 139 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 260 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 376 | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 673 | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1235 | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 2555 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 13.7 | 24.8 | 24.9 | 24.9 | 24.9 |

**T2.3. Lehmann j=3, seed rho = oracle E3 (fourth root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 28 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 67 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 139 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 260 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 376 | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 673 | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1235 | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 2555 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 13.7 | 24.8 | 24.9 | 24.9 | 24.9 |

**T3. PM-style self-consistent chain (seed at oracle E_{m+1}, chain down to level 1).** L - E_FCI (mEh).

| delta | n_det | m=2,k=3 | m=2,k=4 | m=2,k=6 | m=3,k=3 | m=3,k=4 | m=3,k=6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 28 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 67 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 139 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 260 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 376 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 673 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1235 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 2555 | n/a | n/a | n/a | n/a | n/a | n/a |

**T4. Non-oracle seeds (NOT rigorous).** L - E_FCI (mEh); a positive entry = bound VIOLATED. S-seed: rho = 2nd root of H restricted to the selected space (an upper bound of E1). Ritz-seed: rho = 2nd Ritz value of the same k-step Krylov space.

| delta | n_det | Temple S-seed | LM k=3 S | LM k=6 S | LM k=3 Ritz | LM k=6 Ritz | E1 err of S seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -166.836 | -6.926 | -0.965 | 0.354 | -0.585 | 386.1 |
| 0.001 | 28 | -119.208 | -3.789 | -0.383 | -0.023 | -0.165 | 371.3 |
| 0.0003 | 67 | -69.120 | -3.200 | -0.222 | -0.247 | -0.072 | 370.1 |
| 0.0001 | 139 | -43.414 | -2.368 | -0.138 | -0.188 | -0.039 | 337.6 |
| 3e-05 | 260 | -23.932 | -1.195 | -0.059 | -0.049 | -0.015 | 336.4 |
| 1e-05 | 376 | -17.932 | -0.628 | -0.033 | -0.008 | -0.007 | 331.4 |
| 3e-06 | 673 | -11.973 | -0.302 | -0.011 | -0.005 | -0.002 | 323.1 |
| 1e-06 | 1235 | -7.190 | -0.149 | -0.005 | -0.002 | -0.001 | 315.3 |
| 3e-07 | 2555 | -3.582 | -0.063 | -0.002 | -0.001 | -0.000 | 304.9 |

violations among the 45 non-oracle entries above: 1

Oracle-seeded bounds checked: 54, violations: 0.


### n2_2.20: FCI space 627264 dets (Ms=0, no symmetry), 148270 of them carry weight in the FCI ground state (>1e-9); FCI roots -108.780382, -108.775431, -108.764798, -108.742289  (gap E1-E0 = 5.0 mEh)

**T1. Variational / PT2 / Temple (oracle E1).** err = E - E_FCI; width = E - L (mEh). `n_fo` = determinants in H|psi> (first-order space, what HCI touches).

| delta | n_det | % of FCI | % of eff. | n_fo % | err_var | var (Eh^2) | err_var+PT2 | Temple L-E_FCI | width | width/err | PT2 pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | 0.01 | 0.04 | 2.0 | 101.689 | 1.13e-01 | 41.308 | invalid (E >= E1) | - | - | - |
| 0.001 | 62 | 0.01 | 0.04 | 2.0 | 101.689 | 1.13e-01 | 41.308 | invalid (E >= E1) | - | - | - |

PT2 pos = (E_var + PT2 - L)/(E_var - L): 0 = on the lower bound, 1 = on E_var, >1 above E_var (wrong sign), <0 below the lower bound.

**T2.1. Lehmann j=1 (Temple on the k-step Lanczos Ritz vector), seed rho = oracle E1.** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 2.0 | 26.1 | 42.1 | 42.8 | 42.9 |

**T2.2. Lehmann j=2 (two lowest Ritz vectors), seed rho = oracle E2 (third root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 2.0 | 26.1 | 42.1 | 42.8 | 42.9 |

**T2.3. Lehmann j=3, seed rho = oracle E3 (fourth root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 2.0 | 26.1 | 42.1 | 42.8 | 42.9 |

**T3. PM-style self-consistent chain (seed at oracle E_{m+1}, chain down to level 1).** L - E_FCI (mEh).

| delta | n_det | m=2,k=3 | m=2,k=4 | m=2,k=6 | m=3,k=3 | m=3,k=4 | m=3,k=6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a | n/a |

**T4. Non-oracle seeds (NOT rigorous).** L - E_FCI (mEh); a positive entry = bound VIOLATED. S-seed: rho = 2nd root of H restricted to the selected space (an upper bound of E1). Ritz-seed: rho = 2nd Ritz value of the same k-step Krylov space.

| delta | n_det | Temple S-seed | LM k=3 S | LM k=6 S | LM k=3 Ritz | LM k=6 Ritz | E1 err of S seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | -1310.084 | -42.151 | -22.754 | 35.828 | 13.424 | 177.0 |
| 0.001 | 62 | -1310.084 | -42.151 | -22.754 | 35.828 | 13.424 | 177.0 |

violations among the 10 non-oracle entries above: 4

Oracle-seeded bounds checked: 2, violations: 2.
