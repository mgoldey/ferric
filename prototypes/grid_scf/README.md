# Grid electrostatics in a full SCF (omega_J split)

`grid_scf.py`: closed-shell HF in def2-SVP with the electrostatics split by a free
`omega_J` (not the functional's omega). Short range analytic (exact 4c erfc J here, V_ne^SR =
V_ne - V_ne^LR with V_ne^LR from unit Gaussian charges of exponent omega_J^2 via eri3);
the long-range part of the whole NEUTRAL charge (electrons + nuclei) collocated on one
uniform grid (spacing h), one Hockney FFT, collocated back. Exchange is plain exact K:
the electrostatics are functional-independent. Modes `exact | split | grid`; `split`
(both halves analytic) reproduces exact to 1e-7 uEh, checking the bookkeeping.

## Results (errors vs exact HF, uEh)

| system | omega_J | h | error | per atom | iterations (exact) |
|---|---|---|---|---|---|
| C2 | 0.3 | 1.0 | 0.00017 | 2e-5 | 11 (11) |
| C4 | 0.3 | 1.0 / 1.2 / 1.5 | 0.00045 / 1.14 / 334 | 3.2e-5 / 0.081 / 24 | 13 (13) |
| C8 | 0.3 | 1.0 / 1.2 / 1.5 | 0.00079 / 2.25 / 709 | 3.0e-5 / 0.087 / 27 | 18 (18) |
| C8 | 0.2 | 1.5 / 2.0 | 0.0020 / 16.5 | 8e-5 / 0.63 | 18 (18) |
| C8 | 0.15 | 1.5 / 2.0 | 0.24 / 0.11 | 0.009 / 0.004 | 18 (18) |

- Iterations are identical in every run, even where the grid is far too coarse: the grid
  error is an energy offset, not a convergence problem.
- Extensive: per-atom error flat C4 -> C8 at every h.
- One knob with a clear limit: the error falls ~exp(-c/h^2) (1000x per 0.2 bohr at
  omega_J=0.3); a smaller omega_J halves the needed resolution (h=2.0 bohr at
  omega_J=0.15: 3,822 points for C8) at the price of a longer short range.
- Size consistency (C4 dimer, 20 bohr apart, vs 2 x C4): h=1.0: 0.00081 vs 0.00090
  (9e-5 uEh apart); h=1.2: 1.96 vs 2.28.
- Egg-box (grid shifted by h/4, h/2 on C4): h=1.0: +0.00045, +0.0000068, -0.00043;
  h=1.2: +1.14, +0.015, -1.11. At coarse h the error is mostly position-dependent
  (egg-box), which is also what the dimer mismatch is -- so size consistency holds to the
  egg-box amplitude, set by h.
- Timings mean nothing yet: the SR J is exact 4c and the collocation is Python.

## Short-range J by fitting (`srj_fit.py`, `srj_local.py`)

- Fit in the erfc metric (def2-universal-jkfit): -26 uEh per carbon (C4 -114, C8 -212,
  C16 -410), extensive, independent of omega_J (0.2/0.3/1.0) -- the usual RI-J error.
- NOT local as a global fit: the erfc metric decays (6e-13 by 30-60 bohr) but its inverse
  does not (C16: 0.007 of max at 30-60 bohr; condition number ~1e8 from the aux basis's
  near dependence, not the kernel). Atom-block-Jacobi PCG does not converge in 300
  iterations (C8 still -60 uEh, C16 -2300 uEh).
- Next: a LOCAL robust fit (each pair from nearby aux functions, Dunlap's robust energy):
  error second order, and every remaining contraction goes through the sparse erfc metric.

## Local robust SR-J fit (`srj_robust.py`): error of the LOCAL fit relative to the global fit

| r_dom (bohr) | C4 | C8 | C16 | per 3 atoms C4 / C8 / C16 | mean aux per pair (C16) |
|---|---|---|---|---|---|
| 0 | -189 | -418 | | | 68 (C8) |
| 4 | -7.1 | -18.8 | -40.7 | 1.53 / 2.17 / 2.44 | 300 |
| 6 | -0.69 | -4.7 | -11.5 | 0.15 / 0.55 / 0.69 | 862 |
| 8 | | | -1.63 | - / - / 0.10 | 1050 |
| 10 | -0.001 | -0.19 | | | 850 (C8) |

On top of the global fit's own -8.2 uEh/atom (C16 -410). The robust form is essential
(plain local fit: 1e3-1e5 uEh off); the Fock matrix is the exact derivative (D.J = 2E to
1e-12). Per-atom error approaches a constant from C8 to C16 (r=4: +13%), i.e. extensive
once domains saturate; r_dom -> infinity is the global fit. The cost problem: domains are
large (862 aux at r=6 in a CHAIN, of 1812) and will be far larger in 3D -- the same
domain-size wall the local LR exchange fit hit in water.

## The omega_J dial (C4 SCF, `omega_cost.jsonl`; SR counts from beyond_k/srj.jsonl)

| omega_J | h | error/atom (uEh) | grid points per pair | SR partners per pair (C20) |
|---|---|---|---|---|
| 0.3 | 1.0 | 3e-5 | 11,209 | 3,250 |
| 0.6 | 0.5 | -5e-5 | 32,377 | 2,130 |
| 1.0 | 0.3 | 2e-4 | 103,796 | 1,690 |

Equal accuracy needs h ~ 0.3/omega_J, and the collocation cost per pair grows ~omega_J^2.3
(a diffuse pair's box is set by its own exponent, not by the smoothing, so it does not
shrink with h), while the SR work falls only ~2x from 0.3 to 1.0. So raising omega_J is a
bad trade: keep omega_J small (0.15-0.3) and make the SHORT-RANGE half cheap. Iterations
are identical (13) at every setting.

## Multigrid does not help this split (`multigrid_count.py`, C20)

Each smoothed pair times the potential has bandwidth ~ q + wr^2 with wr >= omega_J, so no
pair can sit on a grid coarser than ~1/omega_J: every one of 14,719 pairs lands on the
finest level at every omega_J (0.15-1.0). Points per pair on one grid: 10.9k (0.15, h=2.0),
22.7k (0.3), 85.7k (0.6), 312k (1.0). The potential's bandwidth, not the density's, sets the
resolution -- so the small-omega_J choice stands.

## One short-range pass for J and K (omega_J = omega_K = 0.3; `srjk_work.py`, HF density)

| system | shell pairs | SR-K quartets (LinK, csb) | SR-J quartets (CSB bound x Dmax) | SR-J, Schwarz only | J/K | SR LinK K time |
|---|---|---|---|---|---|---|
| C8 | 4,496 | 7.8M (1,739/pair) | 14.5M (3,235/pair) | 14.6M | 1.86 | 9.2 s |
| C16 | 11,079 | 28.9M (2,611/pair) | 53.6M (4,839/pair) | 75.9M | 1.85 | 31 s |
| C32 | 24,231 | 71.5M (2,952/pair) | 132M (5,460/pair) | 341M | 1.85 | 101 s |

- With the rigorous CSB bound, SR-J work is a constant 1.85x SR-K work and both level off
  per pair (C16 -> C32: +13% J, +13% K): linear. With Schwarz alone (what `jk` uses), SR-J
  grows quadratically (341M at C32, 2.6x the CSB count), because for erfc Schwarz cannot
  see distance.
- So the whole route for wB97X is: ONE erfc pass (CSB-screened) giving SR-J and SR-K, the
  LR K fitted (omega-family), LR J + V_ne on the grid. Every piece linear in 1D.
- Missing in ferric: a CSB-screened J (and a fused J+K) for erfc.

## ferric already has the fused SR pass (`srjk_time.py`, HF density, omega=0.3)

`AoIntegrals.jk(D, operator="erfc", screening="csb")` (ferric #786) builds SR J and K in one
pass; identical to Schwarz screening to 1e-11.

| system | jk erfc, Schwarz | jk erfc, CSB (J+K) | LinK K only (csb) |
|---|---|---|---|
| C8 | 6.7 s | 6.4 s | 6.7 s |
| C16 | 33.4 s | 28.5 s | 26.6 s |
| C32 | 190.9 s | 91.4 s | 66.1 s |

C16 -> C32: Schwarz x5.7 (~N^2.5), CSB J+K x3.2 (~N^1.7), LinK K x2.5 (~N^1.3). So J+K
together cost 1.4x K alone at C32; no new builder is needed for the route, though the fused
pass scales a little worse than LinK (it is not density-screened per quartet the way LinK is).
