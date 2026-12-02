# Comparison with Psi4 `tests/mp2f12-1` and `tests/dfmp2f12-1`

Source: psi4/psi4 master, `tests/mp2f12-1` and `tests/dfmp2f12-1` (`input.dat` and
`output.ref`, retrieved by the coordinator; the copies used are not committed). MP2-F12/3C(FIX),
SP fixed amplitudes, H2O, bohr geometry O 0 0 0.221664874; H 0 +-1.430900622 -0.886659498,
cc-pVDZ-F12, one frozen core, CABS = cc-pVDZ-F12 + cc-pVDZ-F12-OptRI (110 CABS functions,
158 RIBS), F12_BETA 1.0, geminal fitted by six Gaussians (`f12_cgtg`). ferric: exact Slater
geminal, gamma = 1.0, `[scf] jk = "exact"`, tight SCF, RI-MP2 with cc-pVDZ-RI.

| Quantity (Hartree) | ferric STG-6G | ferric exact Slater | Psi4 | STG-6G - Psi4 |
|---|---|---|---|---|
| SCF total | -76.0584885306 | same | -76.058488530572 | < 1e-10 |
| MP2 correlation (RI vs canonical) | -0.2411265524 | same | -0.241169492132 | +4.3e-5 |
| F12 pair functional | -0.0525375267 | -0.0524564874 | not printed | |
| coupling, first order | -0.0024300092 | -0.0025419142 | not printed | |
| coupling, second order (-C D^-1 C) | -0.0003619495 | -0.0003714910 | not printed | |
| F12 doubles | -0.0553294854 | -0.0553698926 | -0.055329485400 | < 1e-10 |
| CABS singles | -0.0032481492 | -0.0032481492 | -0.003248149381 | +2e-10 |
| MP2-F12 correlation | -0.2997041870 | -0.2997445942 | -0.299747126913 | +4.3e-5 (RI-MP2) |

`ferric-cli` with `[f12] geminal = "stg-6g"`: the doubles equal Psi4's to 1e-10 Ha and every pair of
Psi4's table (E_F12 singlet + triplet, pairs i <= j of the four active orbitals) agrees to 1e-9
(`ferric-mp2/tests/f12_pair_table.rs`, env F12_PAIRS=1, F12_GEMINAL=stg-6g):

    pair   ferric        Psi4
    2 2   -0.002752540  -0.002752539754
    2 3   -0.007205134  -0.007205133557
    2 4   -0.006627706  -0.006627706012
    2 5   -0.007980654  -0.007980653904
    3 3   -0.003929631  -0.003929631297
    3 4   -0.004896116  -0.004896115443
    3 5   -0.005502020  -0.005502020141
    4 4   -0.004780332  -0.004780332371
    4 5   -0.006360318  -0.006360318136
    5 5   -0.005295035  -0.005295034811

History of the 0.6 percent gap (3.3e-4 Ha) in the doubles: with the exact Slater geminal and the
first-order coupling only, the doubles were -0.0549984; the STG-6G fit moved them by only +3e-5, so the
gap was not the geminal. Reading Psi4's `B_Tilde` (psi4/src/psi4/f12/mp2.cc) showed that B is lowered
by sum_ab C_kl^ab C_mn^ab / D_ij^ab, the second-order term of eliminating the conventional amplitudes.
Adding it gives the table above. The exact Slater doubles are 4.0e-5 Ha (0.07 percent) below the STG-6G ones.

Psi4 manual example (TZ, DF; `testdata/molecules/water_psi4_manual_tz.xyz`, cc-pVTZ-F12, OptRI CABS, 1 frozen core,
beta 1, mp2_type df, df_basis_f12 aug-cc-pVTZ-RI; all Psi4 numbers DF, non-robust):
| | ferric exact STG-6G | exact Slater | robust DF Slater | Psi4 |
| SCF | -76.0590449584 | same | same | -76.059038661557 |
| MP2 corr | -0.2764453279 | same | same | -0.276433879145 |
| F12 doubles | -0.0259981124 | -0.0260228365 | -0.0260583031 | -0.026029803210 |
| CABS singles | -0.0009397862 | same | -0.0009382636 | -0.000938283352 |
| total | -76.3624281848 | -76.3624529090 | -76.3624868530 | -76.362440627264 |
Agreement at 1e-5 (totals), 3e-5 (doubles); not tight because Psi4 is DF in SCF, MP2 and F12 integrals.

Density-fitted `dfmp2f12-1` (aug-cc-pVDZ-RI as the fit, non-robust, MPQC4-compatible):
Psi4 doubles -0.055279195 (+5.03e-5 against its conventional), singles -0.003237759 (+1.04e-5).
ferric, robust fit with aug-cc-pVDZ-RI against ferric's exact Slater path (second-order term included):
doubles +5.57e-5, singles +1.03e-5 (singles -0.0032378639 against Psi4's -0.0032377589, 1.0e-7 apart,
although ferric's SCF there is four-centre and Psi4's is density-fitted). The doubles shift differs from
Psi4's +5.03e-5 by 5e-6 (the fit is robust here and not in Psi4, and the geminal differs).
