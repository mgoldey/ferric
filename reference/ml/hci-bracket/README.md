# Two-sided energy brackets for selected CI (idea #9)

Branch `proto/ms-hci-bracket` (from `proto/hci-pt2`). Status: DRAFT, written incrementally
(final verdict section at the bottom is filled last).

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
