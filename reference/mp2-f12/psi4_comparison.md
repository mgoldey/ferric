# Comparison with Psi4 `tests/mp2f12-1` and `tests/dfmp2f12-1`

Source: psi4/psi4 master, `tests/mp2f12-1` and `tests/dfmp2f12-1` (`input.dat` and
`output.ref`, retrieved by the coordinator; the copies used are not committed). MP2-F12/3C(FIX),
SP fixed amplitudes, H2O, bohr geometry O 0 0 0.221664874; H 0 +-1.430900622 -0.886659498,
cc-pVDZ-F12, one frozen core, CABS = cc-pVDZ-F12 + cc-pVDZ-F12-OptRI (110 CABS functions,
158 RIBS), F12_BETA 1.0, geminal fitted by six Gaussians (`f12_cgtg`). ferric: exact Slater
geminal, gamma = 1.0, `[scf] jk = "exact"`, tight SCF, RI-MP2 with cc-pVDZ-RI.

| Quantity (Hartree) | ferric (exact Slater) | Psi4 | ferric - Psi4 |
|---|---|---|---|
| SCF total | -76.0584885306 | -76.058488530572 | < 1e-10 |
| MP2 correlation (RI vs canonical) | -0.2411265524 | -0.241169492132 | +4.3e-5 |
| F12 pair functional | -0.0524564874 | not printed | |
| coupling to the conventional doubles | -0.0025419142 | not printed | |
| F12 doubles | -0.0549984015 | -0.055329485400 | +3.3e-4 |
| CABS singles | -0.0032481492 | -0.003248149381 | +2e-10 |
| MP2-F12 correlation | -0.2993731031 | -0.299747126913 | +3.7e-4 |

Psi4 pair table (E_F12 singlet + triplet) against ferric's pair-functional energies, pairs
(i j) of the four active orbitals (before the coupling term was added; it lowers every pair):
2 2: -0.002753 / -0.002614; 2 3: -0.007205 / -0.006903; 5 5: -0.005295 / -0.004987.

Density-fitted `dfmp2f12-1` (aug-cc-pVDZ-RI as the fit, non-robust, MPQC4-compatible):
Psi4 doubles -0.055279195 (+5.03e-5 against its conventional), singles -0.003237759 (+1.04e-5).
ferric, robust fit with aug-cc-pVDZ-RI against ferric's exact path: doubles +5.10e-5, singles
+1.03e-5 (singles -0.0032378639 against Psi4's -0.0032377589, 1.0e-7 apart, although ferric's
SCF there is four-centre and Psi4's is density-fitted).

Interpretation (water, gamma = 1.0, the one case compared): the SCF and singles match to
roundoff, the doubles to 0.6 percent. The
Gaussian fit's moments differ from the Slater's (int r f dr: -11 percent, int r^2 f^2 dr:
-4 percent, int r^2 f'^2 dr: +3 percent), which is the expected size of the difference but
not demonstrated: the Gaussian-geminal integrals need libint2's G12 class, absent here.
