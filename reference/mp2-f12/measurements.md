# MP2-F12 (`[f12]` on `rimp2`): measurements

Written 2026-12-02 on commit `f3ec3e21a` plus the MP2-F12 change (branch
`approx-b`, uncommitted base `f3ec3e21a`). A shared 4-core node whose load
average was 13 to 17 during the timing runs, so wall times are inflated and
only the CPU seconds (user time of one process, 4 rayon threads) are
comparable.

Method: `method.kind = "rimp2"`, `[scf] jk = "exact"`, frozen core (1 orbital;
2 for N2), RI-MP2 auxiliary cc-pVDZ-RI / cc-pVTZ-RIFIT / cc-pVQZ-RIFIT,
`[f12] cabs = "cc-pvdz-f12-optri"`, gamma 0.9 (published value of
cc-pVDZ-F12). Geometries are the `testdata/molecules` files. Raw output:
`sweep_rimp2_f12_vs_conventional.json` (wall seconds in it are the loaded ones).

## Accuracy against the X^-3 extrapolation of conventional MP2

CBS(TQ) = (64 E_QZ - 27 E_TZ) / 37 on the RI-MP2 correlation energies. It is an
estimate, so each error below is against that estimate and not against an exact
limit.

| Molecule | MP2/DZ-F12 | F12 corr | MP2-F12/DZ-F12 | MP2/cc-pVDZ | MP2/cc-pVTZ | MP2/cc-pVQZ | CBS(TQ) | err F12 (mEh) | err QZ (mEh) | err TZ (mEh) |
|---|---|---|---|---|---|---|---|---|---|---|
| H2O | -0.24116 | -0.05069 | -0.29185 | -0.20170 | -0.26152 | -0.28286 | -0.29844 | 6.59 | 15.57 | 36.91 |
| NH3 | -0.21826 | -0.03993 | -0.25819 | -0.18663 | -0.23537 | -0.25181 | -0.26382 | 5.63 | 12.00 | 28.45 |
| HF | -0.24991 | -0.05859 | -0.30850 | -0.20163 | -0.27176 | -0.29751 | -0.31629 | 7.80 | 18.79 | 44.54 |
| CH4 | -0.18318 | -0.03113 | -0.21431 | -0.16116 | -0.19827 | -0.21008 | -0.21870 | 4.39 | 8.62 | 20.43 |
| N2 | -0.35253 | -0.05717 | -0.40970 | -0.30642 | -0.37368 | -0.39873 | -0.41700 | 7.30 | 18.27 | 43.32 |

MP2-F12/DZ-F12 recovers 97.5 to 98.2 percent of CBS(TQ), and its error is 2.0
to 2.5 times smaller than conventional quadruple zeta. A F12 error of 4 to 8 mEh
is measured here against the CBS(TQ) estimate; how much of it belongs to the
estimate and how much to the double-zeta orbital basis is not separated.

## Cost (water, cc-pVDZ-F12, frozen core)

| Run | CPU s (user) | Notes |
|---|---|---|
| RI-MP2/cc-pVQZ | 2.4 | wall 4.3 s on the loaded node |
| RI-MP2-F12/cc-pVDZ-F12, first version (per-element occupied contraction) | 21.3 | wall 45 s loaded |
| RI-MP2-F12/cc-pVDZ-F12, current (two-step contraction of the occupied indices, symmetry of the Coulomb and F families, occupied-only F^2 and Yukawa) | 9.3 | wall 15 s loaded; same energy to all printed digits |

The F12 run is about four times more expensive in CPU than conventional
quadruple zeta, because the geminal integrals (libint2 Slater kernels over all
RIBS pairs with two occupied indices) are dense and not density-fitted: the
time is in the integral stage (the intermediates take 0.1 s). The accuracy is
better than QZ, the cost is not, so as it stands the method pays only where
quadruple zeta is out of reach for another reason (memory, a method beyond
MP2 that has no quadruple-zeta run). A density-fitted geminal-integral stage is
the route to a wall-time win and is not built.

## Helium: 3C against the dense RI-limit reference (gamma 0.9, cc-pVDZ)

Maximum absolute gap between the 3C intermediates and the dense Q-projector
reference (`dense_intermediates`, all quantities by RI in the same RIBS):

| CABS source | CABS functions | max abs V gap | X gap | B gap | E_F12 3C (Ha) | E_F12 dense (Ha) |
|---|---|---|---|---|---|---|
| cc-pVDZ-RI | 9 | 1.09e-2 | 1.60e-3 | 1.65e-2 | -0.011646 | -0.005576 |
| cc-pVTZ-RIFIT | 27 | 4.53e-3 | 5.73e-4 | 5.96e-3 | -0.011476 | -0.008607 |
| cc-pVQZ-RIFIT | 46 | 2.28e-3 | 2.62e-4 | 2.72e-3 | -0.011325 | -0.009775 |
| even-tempered s..g, 12 per l (not bundled) | 300 | 8.0e-4 | 2.6e-5 | 1.75e-3 | -0.011240 | -0.010901 |

The 3C energy moves by 0.4 mEh across these sets; the dense reference by 5 mEh:
3C is the RI-insensitive form, and the dense reference is the slow-converging
one. The gaps shrink monotonically with the angular momentum of the CABS.
Helium MP2/cc-pVDZ is -0.025824 Ha; with the 3C correction -0.037149 Ha
(cc-pVQZ-RIFIT CABS), near the second-order limit of helium (about -0.0374 Ha,
quoted from memory, not asserted).

## Independent numpy implementation

`scripts/mp2_f12_sympy.py` checks the algebra. The Rust energies for the three
CABS sets above match a separate numpy contraction of the same equations
(fed with the same integral tensors) to 1e-11 Ha.

## What could not be measured

- Published MP2-F12 values: no network route to the literature (arxiv.org and
  psicode.org do not resolve in this session), and none is quoted from
  memory.
- PySCF `mp2f12_slow` (2.15.1, "under testing"): its libcint has no
  `int2e_stg` / `int2e_yp`, so it cannot run.
- cc-pVTZ-F12 and cc-pVQZ-F12 orbital bases and their OptRI sets are not
  bundled (only DZ-F12). The BSE site is blocked by the session proxy; the
  `basis_set_exchange` Python package has the orbital sets for H, He, B-Ne
  and the OptRI sets for the elements of DZ-F12 offline. They were not added:
  the bundle needs frozen fingerprints and provenance entries for each file.
- A converged complete-basis dense reference: the bundled auxiliary sets stop
  at g functions, so the dense and 3C values differ by the remaining RI error.
- Quiet-node timings.

## Reproducing the numpy port

```bash
mkdir /tmp/he && F12_DUMP=/tmp/he F12_XYZ=testdata/molecules/he_atom.xyz F12_OBS=cc-pvdz \
  F12_AUX=cc-pvqz-rifit F12_GAMMA=0.9 \
  cargo test --release -p ferric-mp2 --test f12_tensor_dump
python3 reference/mp2-f12/numpy_port/numpy_port.py /tmp/he
```

`numpy_port.py` forms the dense reference and the 3C V, X, B with einsum and prints the
pair-functional energy, the number the Rust unit test pins (-0.011382845954 Ha for
cc-pVQZ-RIFIT, gamma 0.9). It needs only numpy.

## Update 2026-12-02: singles, coupling, density fitting, Psi4 comparison

Everything above this heading was measured before the CABS singles and the coupling to the
conventional doubles were added; the numbers of the first three sections (accuracy table,
cost table, helium table) describe the pair functional only and are superseded by the book
section `book/src/10-mp2/12-mp2-f12.md#mp2-f12-measured`. Raw data of the new runs:

- `psi4_comparison.md`: water at the geometry of Psi4 `tests/mp2f12-1`, component by component.
- `sweep_f12_total_vs_cbs.json`: the five molecules with singles and coupling, exact and
  density-fitted (`cc-pvqz-rifit`), CPU and wall seconds.
- `df_fit_scan_water_dzf12.json`, `df_sizes_*.json`: density-fitting accuracy and cost.
- `cabs_scan_*.json`: the CABS source scan.

Correction (review fix): in `sweep_rimp2_f12_vs_conventional.json` the `tot` of the `|f12`
records was the SCF plus the conventional MP2 and left the F12 doubles out; it is now
`hf + mp2 + f12` (water -76.3503048154, the pair-functional total before the coupling and the
singles). The `|mp2` records are unchanged.

## Round 3: the second-order coupling and the Gaussian geminal

- `psi4_comparison.md` holds the water comparison: with `geminal = "stg-6g"` the doubles equal Psi4's
  to 1e-10 Ha and every pair of its table to 1e-9. The missing term behind the old 0.6 percent gap was
  the second-order `-C D^-1 C` lowering of B (Psi4's `B_Tilde`), not the geminal fit; the exact Slater
  doubles are 4.0e-5 Ha below the STG-6G ones.
- Re-run with the term (4 threads, ferric-cli of the commit that added it): `sweep_f12_total_vs_cbs.json`
  (five molecules, exact and density-fitted), `cabs_scan_*.json`, `df_fit_scan_water_dzf12.json`,
  `df_sizes_*.json`. Against the X^-3 CBS(TQ) extrapolation of RI-MP2 the MP2-F12/cc-pVDZ-F12 error is now
  water -0.66, NH3 -0.68, HF +0.03, CH4 -0.48, N2 -6.39 mEh (it was -0.24, -0.27, +0.42, -0.16, -5.63
  before the term: it lowers every molecule by 0.2 to 0.8 mEh). `sweep_rimp2_f12_vs_conventional.json`
  keeps the first-round pair-functional-only f12 records (its `tot` now includes them, see above).
- `cgtg_reference.py` (numpy only): the independent quadrature behind the Gaussian-geminal kernel tests.
- Psi4's manual example (TZ, DF) is compared in `psi4_comparison.md` at the 1e-5 level.
- Not done: the published-paper tables (Peterson/Adler/Werner 2008, Hill/Peterson/Knizia/Werner 2009) are
  paywalled (the publisher refuses automated clients), and Molpro's manual prints no energies, so the N2
  overshoot is not compared with a published value and stays open.

## Correction 2026-12-22: the N2 overshoot was the CABS singles

The errors above that include the singles compare MP2 correlation + doubles + singles with a CBS estimate of
the correlation energy. The singles correct Hartree-Fock, so they do not belong in that comparison. Without
them the errors against CBS(TQ) are water +2.58, NH3 +1.97, HF +3.52, CH4 +1.43, N2 -0.01 mEh.
Psi4 1.11, N2 (1.0977 A, frozen core 2): DF-MP2 correlation -0.3736350 (TZ), -0.3987125 (QZ), -0.4091055 (5Z),
QZ/5Z estimate -0.42001; HF -108.9808738 (cc-pVDZ-F12), -108.9927592 (5Z); MP2-F12/cc-pVDZ-F12 doubles
-0.0649400 at F12_BETA 0.9 and -0.0648121 at 1.0, singles -0.0063811.

Psi4's F12_BETA equals gamma at 1.0 only. HF molecule, cc-pVDZ-F12, one frozen core
(`psi4_gamma_check.py`): at 0.9 the doubles are -0.0628673895 with the geminal exp(-g r)/g (ferric, exact
Slater: -0.0628672184) and -0.0649390354 with exp(-g r) (Psi4: -0.0649390354).
