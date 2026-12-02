# Heat-bath selected CI with deterministic EN-PT2 (prototype)

Branch `proto/hci-pt2`. Code: `crates/ferric-ci/src/hci.rs`; tests:
`crates/ferric-ci/tests/hci.rs`; driver: `crates/ferric-ci/examples/hci_scan.rs`.
Method: Holmes, Tubman, Umrigar, JCTC 12, 3674 (2016) selection; deterministic
Epstein-Nesbet PT2 as in Sharma et al., JCTC 13, 1595 (2017). Raw outputs of the
runs below sit next to this file.

All numbers: 4 cores, `--profile test` (opt-level 2), exact-J/K RHF canonical
orbitals, `eps2 = eps1/100`, no spin completion unless stated, single
Ms=0 sector, no point-group symmetry. Energies in Ha. No external code was
available; FCI is ferric's own `run_cas_ci_on_integrals`.

## Commands

```bash
export LIBINT2_PREFIX=/opt/libint2 LIBXC_PREFIX=/opt/libxc LD_LIBRARY_PATH=/opt/libint2/lib:/opt/libxc/lib
cargo test -p ferric-ci --test hci -- --nocapture          # all anchors, ~1 s
cargo build --profile test -p ferric-ci --example hci_scan
H=target/debug/examples/hci_scan
G=reference/hci/geometries
# A: H10 chain STO-3G, full space 10e/10o (FCI 63504 dets)       -> h10_sto3g.txt
$H $G/h10_chain_0.95.xyz sto-3g 0 10 5 5 1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6 --fci --fit 3
# B: N2 r=2.20 A cc-pVDZ, 5a5b in 12 orbitals (FCI 627264 dets)   -> n2_2.20_ccpvdz_12o.txt
$H $G/n2_2.20.xyz cc-pvdz 2 12 5 5 1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6 --fci --fit 3
# C: same, 5a5b in 26 orbitals (all non-core MOs; FCI ~4.3e9 dets) -> n2_2.20_ccpvdz_26o.txt
$H $G/n2_2.20.xyz cc-pvdz 2 26 5 5 1e-3,3e-4,1e-4,3e-5,1e-5 --fit 3 --batches 2
```

## A. H10 / STO-3G (FCI feasible)

| eps1 | n_det | E_var - FCI | E_PT2 | E_var+E_PT2 - FCI | wall |
|---|---:|---:|---:|---:|---:|
| 1e-2 | 269 | +1.54e-2 | -1.22e-2 | +3.2e-3 | 0.0 s |
| 1e-3 | 2323 | +3.12e-3 | -2.61e-3 | +5.1e-4 | 0.1 s |
| 1e-4 | 13107 | +9.9e-5 | -8.8e-5 | +1.2e-5 | 0.8 s |
| 1e-5 | 29300 | +6.5e-7 | -6.1e-7 | +3.9e-8 | 1.8 s |
| 1e-6 | 31752 | -5e-14 | 0 | -5e-14 | 2.1 s |

FCI = -5.38768431 (ferric, 0.7 s). The space tops out at 31752 of 63504
determinants: symmetry-forbidden determinants are never connected to the
reference with a nonzero element, which also is what stops the loop.

## B. N2 2.20 A cc-pVDZ, 10e in 12 orbitals (FCI feasible: 627264 dets, 27.5 s)

| eps1 | n_det | E_var - FCI | E_PT2 | E_var+E_PT2 - FCI | wall |
|---|---:|---:|---:|---:|---:|
| 1e-3 | 8316 | +2.06e-3 | -1.92e-3 | +1.4e-4 | 0.4 s |
| 1e-4 | 36477 | +9.1e-5 | -8.6e-5 | +5.0e-6 | 2.4 s |
| 1e-5 | 100596 | +1.4e-6 | -1.4e-6 | +2.5e-8 | 9.7 s |
| 1e-6 | 147218 | +4e-9 | -4e-9 | -1e-11 | 11.7 s |

FCI = -108.79298207. 16% of the space gives 1.4e-6 variationally, 2.5e-8 with
PT2. Extrapolation from the three tight points (3e-6..1e-6): error -7e-10.
Extrapolation from the three LOOSE points (1e-3, 3e-4, 1e-4), the regime
case C is limited to: -5.8e-6 (3 points), +1.0e-6 (last 2), against a best
E_var+E_PT2 error of +5.0e-6 there. So extrapolation is no better than the
last PT2-corrected point at this level.

## C. Same system, 10e in 26 orbitals (beyond ferric's FCI)

| eps1 | n_det | E_var | E_PT2 | E_var+E_PT2 | <S^2> | wall | PT2 dets |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1e-3 | 40792 | -108.94790055 | -1.7204e-2 | -108.96510447 | 0.092 | 7.8 s | 5.3e6 |
| 3e-4 | 159424 | -108.95854690 | -8.2720e-3 | -108.96681891 | 0.013 | 41 s | 1.4e7 |
| 1e-4 | 662027 | -108.96408707 | -3.4343e-3 | -108.96752140 | 0.0089 | 282 s | 3.6e7 |

Linear extrapolation to E_PT2 -> 0: -108.96819 (3 points), -108.96802 (last
2). The two fits differ by 1.7e-4, and E_var+E_PT2 was still moving by 7e-4
between the last two points, so quote about -108.9682 +/- 2e-4 Ha, NOT a
converged number. It cannot be checked against FCI (not feasible) and I had no
independent code or literature value. Correlation beyond the 12-orbital window:
-0.1752 Ha vs its FCI. eps1 = 3e-5 was not run: the 1e-4 step already held
a 662k-det sparse H, 36M PT2 determinants and ~6 GB of the 15 GB, so the next
step (~2.5M dets) would exceed `max_h_nnz` or memory on this box.

## Correctness record (tests/hci.rs; 16 tests, 1.0 s total)

Passing: element-by-element agreement of `connections` with `general_element`
over every pair (max |d| 0); eps1=0 equals CAS-CI (random integrals, three
sectors incl. odd N_alpha, and N2 cc-pVDZ CAS(6,6): 1.4e-14); E_var equals the
lowest dense eigenvalue of the restricted H and E_PT2 equals brute force over
the dense complement (1e-17); the first pass is exactly {|H_a,ref| > eps1} and
the final space is closed (largest outside |H c| <= eps1); eps2 screening
error falls 2.7e-2 -> 1.5e-9; PT2 batches identical; E_var non-increasing in
eps1 and E_var+E_PT2 error < half of E_var error wherever E_var error >
1e-6 (H2O 6-31G, 8e/8o); S^2: 8.7e-5 without, 6e-24 with spin completion
(182 vs 132 dets, 6.8e-5 Ha lower).

Mutation ledger (kernel faults, `Fault`; all detected):

| fault | element max abs error | FCI-limit result |
|---|---:|---|
| SinglePhase | 4.06 | Davidson refuses (matrix unsymmetric); symmetrized dense: 5.76 Ha off |
| SingleExchangeSign | 1.36 | 2.01 Ha off |
| SameSpinDoublePhase | 1.14 | 1.35 Ha off |
| OppositeSpinPhase | 0.76 | Davidson refuses; symmetrized: 2.19 Ha off |
| SameSpinExchangeSign | 0.66 | 0.72 Ha off |
| OppositeSpinIntegral | 0.69 | 1.19 Ha off |

Source mutations applied by hand and reverted (all turned tests red): select
cutoff `eps1/ck -> eps1*ck` (4 tests), PT2 denominator sign (3), dropping the
transposition into old rows of the sparse H (11).

## Verdict: GO for a scoped productization, with blockers

Worth it: it reaches 1e-6 Ha of FCI with 16% of the determinants at 12
orbitals, and gives energies in 26-orbital windows (4e9 dets) that ferric's
CAS-CI cannot touch, in minutes. The core is small (one 1200-line file with
formatting; reuses `Davidson`, `diagonal_element`, string utilities) and the
exactness anchors are strong.

Blockers before CLI/Python exposure or HCI-SCF:

1. Memory: sparse H is stored explicitly (12 B/element) and the PT2 map
   holds all outside determinants. 660k dets / 36M PT2 dets used ~6 GB.
   Needs on-the-fly sigma or a screened/distributed H and a stochastic or
   semistochastic PT2 for anything past ~1M dets.
2. Spin: selection is not spin-adapted. <S^2> was 0.009 at 662k dets;
   spin completion fixes it (exactly) but costs ~40% more determinants at
   eps1 = 3e-3 on H2O. Needed for any CASSCF use.
3. HCI-SCF needs RDMs from a selected wavefunction (1-/2-RDM from the
   sparse expansion; none exist here), a reuse of the active-space
   transform per orbital step, and a stable root across macro-iterations.
4. No point-group symmetry: wasted determinants and no state labelling.
5. Extrapolation is only trustworthy when E_var+E_PT2 has flattened; at the
   26-orbital loosest points the uncertainty is ~2e-4 Ha, not "chemical-
   accuracy-safe" without tighter eps1.
6. Repo rules for a method: a book section and a sympy proof script
   (`scripts/<topic>_sympy.py` + `testdata/derivations/registry.json`) are
   not written; the `Fault` hook is a doc(hidden) config field that a
   productized version should move behind a test-only feature.
7. Not verified: absolute energies against any external code.
