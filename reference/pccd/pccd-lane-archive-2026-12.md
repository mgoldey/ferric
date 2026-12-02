# oo-pCCD lane (2026-12-02): archived measurements

Written 2026-12-02. This is a record of a prototype that was measured and NOT
productized. None of the code below is on `main`.

**Source.** Branch `archive/oo-pccd-2026-12`, commit `189aaf92a` (one commit
on top of `f3ec3e21a`). It adds `crates/ferric-ci/src/pccd.rs` (about 1450
lines): restricted closed-shell pCCD/AP1roG (Limacher et al., JCTC 9, 1394
(2013); Stein, Henderson, Scuseria, JCP 140, 214113 (2014)) with pair-basis
amplitude equations solved by Newton, Lambda equations, 1-/2-RDMs, the orbital
gradient `g_tp = 2(F_tp - F_pt)`, BFGS orbital optimization with `exp(kappa)`
rotations, a finite-difference-Jacobian Newton fallback, and a brute-force
seniority-zero DOCI used as an oracle. Tests: `crates/ferric-ci/tests/pccd.rs`
(12, fast) and `validation_pccd.rs` (2, `--ignored`).

**Verdict: NO-GO as a product; the code is correct.**

* Correctness held everywhere it could be checked: 2-electron systems give
  oo-pCCD = oo-DOCI = FCI to 1e-14; the residual equals its configuration-space
  projection; RDM energy equals amplitude energy; the orbital gradient equals a
  central finite difference to 1e-7; pCCD vs DOCI on H4/H6 is close but NOT
  equal (0.03-3 mEh at RHF orbitals, up to 10.8 mEh for H6 at 2.4 A), as
  expected. Eight injected mutations were each caught.
* Why not productize:
  1. The energy is non-variational with several stationary points. An RHF
     start often lands on a worse one at stretched geometries; the numbers
     below are the best of three starts, and that is not proven global
     (forward continuation alone ends 81-416 mEh above FCI on H10 at
     1.0-1.8 A, against 53-67 mEh for the best of three).
  2. Many runs stop on a flat energy, not on the 1e-6 gradient bar
     (`|g|` 1e-6 to 1e-5).
  3. No dynamic correlation. On N2/cc-pVDZ it is 150-245 mEh above
     NEVPT2(10,8) and does not beat CASSCF(6,6); on the H chains at
     1.0-1.8 A it is 40-85 mEh off, which is the seniority-zero limit, not
     the optimizer (oo-DOCI agrees where both reach the same branch).
  4. Where it is good (H chains at 2.6-3.0 A: 1-7 mEh, where restricted
     CCSD fails), a small CASSCF/NEVPT2 is the better production tool.
* What productizing would have needed: an exact orbital Hessian, density
  fitting and frozen core (the AO->MO transform is dense O(n nbas^4)),
  open-shell support, CLI/Python surface, and a pCCD-reference interface to
  NEVPT2 or tailored CC.

## Commands (on the archive branch)

```sh
export LIBINT2_PREFIX=/opt/libint2 LIBXC_PREFIX=/opt/libxc LD_LIBRARY_PATH=/opt/libint2/lib:/opt/libxc/lib
git checkout archive/oo-pccd-2026-12
cargo test -p ferric-ci --test pccd
cargo test -p ferric-ci --test validation_pccd --release -- --ignored --nocapture
cargo build --release -p ferric-ci --example pccd_measure
./target/release/examples/pccd_measure h8  > reference/pccd/h8.rows.txt    # ~15 s
./target/release/examples/pccd_measure h10 > reference/pccd/h10.rows.txt   # ~50 s
./target/release/examples/pccd_measure n2  > reference/pccd/n2.rows.txt    # ~4 min
```

The `*.rows.txt` files next to this note are the raw `ROW` lines (energies in
Eh) from those runs; the tables below are derived from them. 4 cores; wall
times are for the whole oo-pCCD protocol (all starts), not one run.

## Protocol

* Geometries: N2 cc-pVDZ R = 0.9 ... 3.0 A (8 points); H8 and H10 STO-3G linear chains,
  spacing 0.8 ... 3.0 A (7 points).
* oo-pCCD / oo-DOCI: start from RHF orbitals and from the previous (forward) and next
  (backward) geometry's converged orbitals+amplitudes (Lowdin-reorthonormalised with the new
  overlap). The lowest result of the starts is reported ("start" column), whether it
  ended on the gradient bar or on the energy-stability exit (`*` below).
  pCCD has several stationary points; the lowest is NOT guaranteed to be the global one.
* Convergence: `|g|max < 1e-6`. `*` = stopped by the energy-stability exit (dE < 1e-9 for 3
  iterations with |g| < 1e-2), i.e. a flat valley, `|g|` of order 1e-6..1e-5.
* References: FCI (`run_cas_ci`) for the H chains; for N2 the best available is
  SC-NEVPT2 on CASSCF(10,8) (2 core orbitals), so N2 errors are vs NEVPT2, not exact.
  CASSCF(6,6) uses 4 core orbitals. CAS energies were not computed for the H chains.
* CCSD is ferric's RI-CCSD (cc-pvdz-ri aux, all electrons), restricted; `nan` = it did not
  converge. Restricted CCSD overshooting and then failing to converge on stretched H chains
  is the known breakdown of RHF-based CCSD, not a ferric defect; its errors here also
  include the RI error, which the FCI reference does not have.
* oo-DOCI is not computed for N2 (C(28,7) ~ 1.2M determinants, dense solver limit 4000).
* NPE = max - min over the geometries of (E_method - E_reference).

### H8 (errors in mEh vs fci)

| R | RHF | CCSD | pCCD@RHF | oo-pCCD | oo-DOCI | CAS(6,6) | NEVPT2(6,6) | oo-pCCD its/evals | start | wall oo (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 93.8 | 0.7 | 64.3 | 38.7 | 38.7 | nan | nan | 11/11 | bwd | 0.00 |
| 1.0 | 133.2 | 1.1 | 98.6 | 43.7 | 43.7 | nan | nan | 13/13 | bwd | 0.00 |
| 1.4 | 272.9 | -2.5 | 225.0 | 49.6 | 49.9 | nan | nan | 43/55 | bwd | 0.00 |
| 1.8 | 504.5 | nan | 437.9 | 85.4 | 85.0 | nan | nan | 22/52* | bwd | 0.01 |
| 2.2 | 760.1 | -64.0 | 670.2 | 27.1 | 27.1 | nan | nan | 45/65 | fwd | 0.01 |
| 2.6 | 966.0 | -66.4 | 849.6 | 7.1 | 7.1 | nan | nan | 21/69* | fwd | 0.01 |
| 3.0 | 1106.7 | nan | 963.8 | 1.6 | 1.6 | nan | nan | 23/71* | fwd | 0.01 |

NPE (max-min of error over R, mEh): rhf 1013.0, pccd_rhf 899.5, oopccd 83.8, oodoci 83.4
(NPE undefined, NaN present: ccsd, cas66, nev66)

### H10 (errors in mEh vs fci)

| R | RHF | CCSD | pCCD@RHF | oo-pCCD | oo-DOCI | CAS(6,6) | NEVPT2(6,6) | oo-pCCD its/evals | start | wall oo (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.8 | 118.0 | 1.3 | 88.2 | 52.6 | 52.6 | nan | nan | 15/15 | bwd | 0.00 |
| 1.0 | 165.9 | 2.0 | 131.8 | 58.8 | 58.9 | nan | nan | 14/14* | bwd | 0.01 |
| 1.4 | 338.4 | -4.3 | 292.7 | 66.6 | 66.9 | nan | nan | 21/33* | bwd | 0.01 |
| 1.8 | 627.8 | nan | 565.4 | 46.2 | 254.6 | nan | nan | 21/45* | bwd | 0.01 |
| 2.2 | 948.4 | -151.8 | 863.8 | 17.9 | 72.0 | nan | nan | 52/107 | fwd | 0.05 |
| 2.6 | 1206.6 | -189.5 | 1094.9 | 5.0 | 18.1 | nan | nan | 28/85* | fwd | 0.09 |
| 3.0 | 1383.1 | nan | 1241.0 | 1.2 | 4.1 | nan | nan | 20/70* | fwd | 1.31 |

NPE (max-min of error over R, mEh): rhf 1265.1, pccd_rhf 1152.9, oopccd 65.4, oodoci 250.5
(NPE undefined, NaN present: ccsd, cas66, nev66)

### N2 (errors in mEh vs nev108)

| R | RHF | CCSD | pCCD@RHF | oo-pCCD | oo-DOCI | CAS(6,6) | NEVPT2(6,6) | oo-pCCD its/evals | start | wall oo (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.9 | 247.3 | -24.9 | 195.0 | 152.2 | nan | 152.0 | 2.5 | 186/189* | bwd | 2.44 |
| 1.0977 | 294.8 | -18.6 | 214.2 | 186.3 | nan | 158.9 | 2.8 | 77/78* | bwd | 4.22 |
| 1.3 | 352.6 | -8.7 | 241.6 | 203.6 | nan | 164.3 | 2.3 | 111/114* | rhf | 2.64 |
| 1.6 | 455.2 | 13.6 | 251.2 | 212.8 | nan | 168.3 | 0.6 | 68/73* | fwd | 2.04 |
| 2.0 | 619.1 | 37.5 | 284.3 | 216.9 | nan | 160.0 | -1.2 | 91/102* | fwd | 2.64 |
| 2.4 | 775.9 | -27.5 | 280.6 | 233.4 | nan | 151.5 | -2.6 | 46/63* | bwd | 5.80 |
| 2.7 | 864.6 | -60.3 | 274.6 | 241.2 | nan | 149.2 | -3.1 | 26/4200 | bwd | 44.94 |
| 3.0 | 931.3 | -75.2 | 285.3 | 244.8 | nan | 148.1 | -3.4 | 19/3810 | fwd | 45.80 |

NPE (max-min of error over R, mEh): rhf 684.0, ccsd 112.7, pccd_rhf 90.4, oopccd 92.7, cas66 20.2, nev66 6.1
(NPE undefined, NaN present: oodoci)

## Reading the numbers

* oo-pCCD gives NPE 65-84 mEh (H8/H10) vs 900-1150 mEh for pCCD at RHF orbitals; it is nearly exact at dissociation
  (1-7 mEh at 2.6-3.0 A) but poor at the intermediate 1.0-1.8 A region (40-85 mEh),
  where seniority-zero is the limit, not the optimiser (oo-DOCI agrees to < 1 mEh at
  the points where both found the same branch).
* oo-pCCD tracks oo-DOCI within 0.5 mEh on H8; on H10 at R=1.8 and 2.2 oo-DOCI landed on
  a worse stationary point (255 / 72 mEh), i.e. the optimiser, not the method, differs.
  The test file `validation_pccd.rs` (forward continuation only) shows the same
  stationary-point dependence: at R=1.0..1.8 it ends at 81-416 mEh vs the 53-67 mEh of
  the best-of-three-starts here. Reported energies are therefore upper-bounded "best found".
* N2/cc-pVDZ: oo-pCCD (all electrons, core included, no dynamic correlation) is 150-245 mEh
  above NEVPT2(10,8), and above CASSCF(6,6) by 0-100 mEh: it does not beat a small CAS
  here. NPE 93 mEh vs 113 for RI-CCSD (which converges at every geometry but turns over beyond 2.0 A) and
  6 mEh for NEVPT2(6,6). The CASSCF/NEVPT2 curves look sane (smooth, NEVPT2 within 6 mEh
  of each other across the curve) but the active-space orbital choice at stretched R was not
  inspected orbital by orbital.
* Cost: N2 oo-pCCD needed 20-200 iterations (energy evals up to 4200 where the Newton
  fallback with a finite-difference Jacobian engaged, R = 2.7 and 3.0: 45 s each).
  pCCD amplitudes at fixed orbitals: 3-5 Newton iterations, < 10 ms. The O(n nbas^4) AO->MO
  transform is the per-evaluation cost (not profiled separately).

## Not verified

* No PySCF available: everything was checked against ferric's own FCI/CASSCF/NEVPT2 and
  the exact limits (2-electron systems = FCI to 1e-14).
* N2 reference is NEVPT2, not FCI; CCSD is RI; no frozen core anywhere.
* "Lowest of several starts" is not proven global.
