# A one-parameter convergent family for the long-range (erf) fit

Goal: replace `lr_grid/lr_basis.py`'s hand-set recipe (x0 = 0.9, r = 1.2, and a
shell-count table by element row) with a family that has ONE level parameter
whose limit is exact. Then test it against exact erf exchange, for size
extensivity, size consistency and cost scaling.

All runs are wB97X/def2-SVP with ω = 0.3 bohr⁻¹. Every error is the fitted
minus the EXACT erf exchange energy, `E = -1/4 tr(D K_erf(D))`, at one fixed
converged density. "Exact" means `link_k(operator="erf", thresh=1e-11,
screening="csb")`; on the chains it is also run at 1e-13. Errors are in µEh
and are positive when the fit is less negative than exact. "frac" is the
aux size as a fraction of def2-universal-jkfit.

**Verdict: works for accuracy, extensivity and consistency. Partial on
scaling.**

- The family converges to the numerical floor (about 1e-4 µEh) in two levels
  on every molecule tested.
- Its error is linear in chain length and size-consistent to 1e-4 relative.
- Level 1 holds C40 to 0.01 µEh.
- It is still a global DF. The fitted K costs about N^3.1–3.8 against exact
  erf LinK's falling N^2.2 → 1.9. Level 1 loses its per-iteration advantage
  near C40, and its tensor leaves the 3 GB budget at C20.

## The family (`family.py`, `family_basis(zs, n)`)

The fit is a Coulomb fit of pair densities smoothed with a Gaussian of
exponent `b0 = 2ω²` (lr_grid README). A raw exponent `a` maps to
`x = a/(a+b0) ∈ (0,1)`. The family uses a log grid in that smoothed
variable, `u = -ln x`.

For level n = 1, 2, 3, …:

| knob | rule |
|---|---|
| spacing | `u_k = (k + ½) h_n`, `h_n = H1/√n`, `H1 = ln 1.2` |
| top angular momentum | `L = 2·l_max(AO basis on that element) − 2 + n` |
| shells in channel l | `n_l = L + 2 − l` one-primitive spherical shells, on the n_l tightest grid points; raw `a = b0·x/(1−x)` |

- **Per-element input.** The only thing taken from the element is its AO
  l_max. There is no row table and no per-element constant, so the choice
  is per atom.
- **Level 1.** H gets 3s2p (9 functions). Every atom with d functions in
  def2-SVP gets 5s4p3d2f (46 functions); that covers C–F, Si–Cl, Ge and Br.
  The exponents are 1.886, 0.572, 0.312, 0.202 and 0.142.
- **Level 2.** H gets 4s3p2d; heavy atoms get 6s5p4d3f2g.
- **Limit.** As n → ∞, h → 0, l_max → ∞, the top exponent → ∞ and the
  depth `(L + 3/2)·h` grows like √n. In exact arithmetic the set becomes
  complete in the smoothed space.
- **Fixed design constants.** These were set once, never per molecule:
  - H1 = ln 1.2.
  - The √n coupling.
  - The offsets −2 in L and +2 in n_l.
  - Sensitivity: H1 = 0.15–0.22 changes level-1 errors by about 2× and
    level-2 errors by < 1e-3 (`h1_m1.log`).

### How the rule was found (`scan.log`, `variants.log`, `attribution.log`)

1. **Depth from the AO's most diffuse exponent** ("ao", `c_U·(-ln x(a_min))`).
   It starved O, because O's diffuse s is tighter. Water was 0.83 µEh where
   the recipe gives 0.06.
2. **Anchoring the top at x = 1** with the AO's tightest pair. This is
   10–100× worse. The x ≈ 0.85–0.9 region matters and x = 1 does not.
3. **A triangular channel count with step h** ("tri") is the recipe's
   structure. Its first version, `n_l = L + 1 − l` (= `M_RULE "0"` in the
   code), converges: 0.06–1.4, then 0.0002–0.02, then ≤ 0.0007 µEh at
   levels 1, 2 and 3.
4. **The first version was depth-starved.** On the chain, one extra
   diffuse shell per channel on C cuts C12 from 0.39 to 0.028 µEh for +16
   functions per C. More l does much less: +1 l on C gives 0.148 µEh.
5. **`n_l = L + 2 − l` is the adopted rule.** It is 10–100× better at
   level 1 for about 1.6× the size. Making the extra count grow with n
   (`M_RULE "n"`) buys nothing.

## 1. Convergence vs exact (`convergence_m1.log`, `breadth.log`)

Each cell is dE in µEh @ frac. The recipe is lr_grid's `omega_basis`.

| molecule | jkfit (vs exact) | recipe | level 1 | level 2 | level 3 | level 4 |
|---|---|---|---|---|---|---|
| water | 0.00017 | 0.0583 @0.35 | 0.0084 @0.57 | 0.00001 @1.12 | -0.00004 @1.94 | -0.00000 @3.09 |
| HF | 0.00015 | 0.0332 @0.37 | 0.0056 @0.58 | -0.00003 @1.08 | 0.00002 @1.82 | 0.00006 @2.83 |
| HCl | 0.00009 | 0.0354 @0.35 | 0.0263 @0.38 | 0.00003 @0.71 | -0.00005 @1.18 | -0.00001 @1.84 |
| CH3Br | 0.00050 | 0.1858 @0.23 | 0.0445 @0.30 | 0.00088 @0.58 | -0.00032 @0.99 | 0.00047 @1.56 |
| butane | 0.00018 | 0.2116 @0.35 | 0.0038 @0.57 | -0.00000 @1.15 | 0.00005 @2.02 | 0.00009 @3.24 |

- The error falls monotonically from level 1 to level 2, by 50× or more.
  Level 2 is already at the floor, and levels 3–4 scatter within ±5e-4 µEh
  around 0.
- **The floor is numerical, not the basis.** The negative values are below
  exact, which a variational fit cannot reach in exact arithmetic. The
  floor matches jkfit's own error vs exact (1e-4 to 5e-4 µEh). The exact
  reference's 1e-11 vs 1e-14 difference is only 3e-5 µEh (butane) and
  5e-6 µEh (CH3Br).
- **jkfit vs exact.** jkfit's |error| is ≤ 0.0009 µEh on all 19 small
  molecules and 0.0002 µEh on C4 and C8. Against exact, the recipe's error
  is therefore the same as its earlier error against jkfit, to 1e-3 µEh.

Breadth, at level 1 / level 2 (dE @ frac):

| molecule | level 1 / level 2 | molecule | level 1 / level 2 |
|---|---|---|---|
| CO2 | 0.0009 @0.60 / 0.0001 @1.05 | GeH4 | 0.1387 @0.24 / 0.0022 @0.51 |
| SO2 | 0.0077 @0.49 / 0.0005 @0.85 | HBr | 0.1026 @0.19 / 0.0008 @0.36 |
| PH3 | 0.0571 @0.40 / 0.0002 @0.82 | Br2 | 0.2490 @0.17 / 0.0025 @0.30 |
| SiH4 | 0.0358 @0.41 / 0.0013 @0.86 | benzene | 0.0035 @0.59 / 0.0002 @1.11 |
| SiF4 | 0.0036 @0.53 / 0.0006 @0.92 | NH3 | 0.0039 @0.56 / 0.0002 @1.14 |
| CCl4 | 0.0290 @0.39 / 0.0010 @0.68 | H2S | 0.0539 @0.39 / 0.0007 @0.77 |
| CS2 | 0.0091 @0.42 / 0.0004 @0.73 | sulfamethoxazole | 0.0060 @0.57 / 0.0029 @1.05 |

- Level 1 is ≤ 0.25 µEh everywhere and beats the recipe on all 19
  molecules. On H-rich organics it is about 1.6× the recipe's size. On Br
  and Ge it is the same size and 1–3× better.
- Level 2 is ≤ 0.003 µEh.
- **Level 2 exceeds jkfit's size on H-rich molecules.** It is a
  convergence check, not a production setting. Level 1 is the production
  level, and the step between levels is coarse (about 2× the functions).

## 2. Extensivity along the chain

Fixed converged wB97X densities, with the LR fit in that SCF set to the
recipe. The energy route here is `df_mo` (see `c40.py`). The exact reference
for the level rows is 1e-13; the recipe row is against 1e-11. The tables are
assembled from `chain_dfmo_t13.log`, `chain_dfmo.log` and `c40.log`.

| chain | atoms | first version, level 1 (n_l = L+1−l) | recipe | **level 1** | level 2 |
|---|---|---|---|---|---|
| C4 | 14 | 0.2455 | 0.2116 | 0.0036 | 0.0002 |
| C8 | 26 | 0.3055 | 0.2614 | 0.0051 | 0.0003 |
| C12 | 38 | 0.3920 | 0.3348 | 0.0065 | 0.0000 |
| C16 | 50 | 0.4808 | 0.4104 | 0.0083 | 0.0003 |
| C20 | 62 | 0.5699 | 0.4865 | 0.0060 | 0.0000 |
| C24 | 74 | 0.6591 | 0.5621 | 0.0097 | 0.0006 |
| C40 (RHF D) | 122 | 0.9135 | 0.7818 | 0.0097 | 0.0012 |

Increment per added CH2 (µEh):

| | C4→8 | C8→12 | C12→16 | C16→20 | C20→24 | C20→40 |
|---|---|---|---|---|---|---|
| first version, level 1 (wB97X D) | 0.0150 | 0.0216 | 0.0222 | 0.0223 | 0.0223 | |
| first version, level 1 (RHF D) | | 0.0197 (C12→20) | | | | 0.0197 |
| recipe (RHF D) | | 0.0168 (C12→20) | | | | 0.0169 |
| level 1 | 0.0004 | 0.0004 | 0.0005 | noise | noise | 0.0002 (RHF) |

- **The error is extensive.**
  - From C8 on, the error grows by a constant amount per CH2. For the
    recipe and the first version that is 0.017–0.022 µEh.
  - Error per atom falls toward that per-CH2 constant divided by 3, so
    0.0075 µEh per atom asymptotically. There is an end-group intercept of
    about 0.15 µEh, which is why per-atom error falls from C4 (0.0175).
  - The C20→C40 slope equals the C12→C20 slope to 3 digits (RHF densities,
    first version and recipe alike).
  - The "growth with chain length" seen in lr_grid is this intercept plus a
    constant slope. It is not super-linear.
  - For the recipe and the first version, the total crosses 1 µEh near
    C40–C45: the RHF density gives 0.91, and the wB97X-density equivalent is
    about 1.0. A fixed total bar like this is not intensive, so per-atom
    error is the meaningful bar.
- **The family's level 1 removes the slope.**
  - Its slope is about 0.0004 µEh/CH2, 50× smaller. From C16 on, the
    increments are inside the fit's numerical noise (±0.003 µEh, below).
  - C40 is 0.0097 µEh total, 8e-5 µEh per atom.
- **Which shells fixed it.** The answer is depth, i.e. one more diffuse
  shell per channel (`attribution.log`, first version, C4/C8/C12):

  | change to level 1 | per-CH2 increment, C8→12 (µEh) | C12 total (µEh) | naux at C12 |
  |---|---|---|---|
  | none | 0.0217 | 0.392 | 490 |
  | C: +1 l | 0.0077 | 0.148 | 598 |
  | H: +1 l | 0.0046 | 0.099 | 620 |
  | C: one more diffuse shell per channel | 0.0018 | 0.028 | 682 |
  | H: one more diffuse shell per channel | 0.0017 | 0.045 | 594 |
  | level 2 throughout | 0.0008 | 0.008 | 1024 |

  The adopted `n_l = L + 2 − l` builds that extra depth in for every element.

**Density used at C40.** A wB97X SCF at C40 does not fit: the LR tensor is
6.1 GB with the recipe, and the run was OOM-killed while spilling. C40
therefore uses pao_df's converged RHF/def2-SVP density (`pao_df/.big`). For
calibration, C12 and C20 were rerun at RHF densities (`rhf_cal.log`). The
errors are 9% smaller for the first version (0.3615 / 0.5189 vs 0.3920 /
0.5699), 0.0065 / 0.0061 for level 1 (vs 0.0065 / 0.0060), and the per-CH2
slope is constant at either density.

**Two routes to the fitted energy disagree at the 0.01 µEh level.**

- `df_jk(...).k(D)` is the SCF's K route (`chain_m1.log`, `timing.log`).
  For level 1 it gives 0.0037, 0.0043, 0.0068, 0.0094, 0.0103 and 0.0165
  µEh at C4–C24.
- `df_mo` with its regularized-eigh erf metric gives 0.0036, 0.0051, 0.0065,
  0.0083, 0.0060 and 0.0097.
- For level 2, df_jk gives 0.0010–0.0027 where df_mo gives ≤ 0.0006.
- So df_jk has a numerical floor of about 4e-5 µEh per atom, which grows
  with N. Below about 0.01 µEh total, the implementation dominates the
  error, not the basis.
- For the first version and the recipe, the two routes agree to 1e-4.

## 3. Size consistency (`consistency.py`, `consistency.log`)

Two waters 50 Å apart. "Block D" is the dimer density built as D_A ⊕ D_B
from the monomer density; the dimer's own SCF density differs from it by
max|dD| = 8e-7.

| basis | monomer | 2 × monomer | dimer (SCF D) | dimer (block D) | block − 2·mono |
|---|---|---|---|---|---|
| jkfit | 0.000166 | 0.000333 | 0.000410 | 0.000410 | +7.7e-5 |
| recipe | 0.058269 | 0.116539 | 0.116513 | 0.116512 | −2.6e-5 |
| level 1 | 0.008424 | 0.016848 | 0.016805 | 0.016805 | −4.2e-5 |
| level 2 | 0.000014 | 0.000029 | 0.000075 | 0.000075 | +4.6e-5 |
| level 3 | −0.000039 | −0.000077 | −0.000081 | −0.000081 | −3.6e-6 |

- The exact energy is additive to 1e-12.
- The fitted error is additive to ≤ 8e-5 µEh for every basis, jkfit
  included. That is the same numerical floor as in section 1; at level 1 it
  is 0.25% of the error.
- The global fit lets B's functions see A's residual at 50 Å, but the
  effect is below the floor.

## 4. Timing scaling (`timing.log`; single thread, exact and fitted back to back)

"Setup" is the df_jk build: the 3-index integrals, the erf metric and the
dressing, paid once per SCF. "K" is one K(D) build, paid every iteration.

| chain | nao | exact erf link_k | quartets | recipe naux | recipe setup | recipe K | level 1 naux | level 1 setup | level 1 K |
|---|---|---|---|---|---|---|---|---|---|
| C8 | 202 | 6.0 s | 7.2 M | 330 | 0.6 s | 0.45 s | 530 | 0.9 s | 0.8 s |
| C12 | 298 | 16.9 s | 18.8 M | 490 | 2.2 s | 1.8 s | 786 | 3.7 s | 2.7 s |
| C16 | 394 | 32.2 s | 35.1 M | 650 | 4.8 s | 5.3 s | 1042 | 9.1 s | 8.1 s |
| C20 | 490 | 49.7 s | 55.2 M | 810 | 9.5 s | 10.5 s | 1298 | 19.6 s* | 21.8 s* |
| C24 | 586 | 59.4 s | 78.4 M | 970 | 25.1 s* | 24.8 s* | 1554 | 32.0 s* | 39.0 s* |
| C40 | 970 | 355 s† | | 1610 | not run | not run | 2578 | not run | not run |

\* The dressed tensor (naux·nao², unpacked) spilled under the 3 GB budget.
† The C40 exact time comes from `c40.log`, measured under heavier load.

Local exponents:

| | C8→12 | C12→16 | C16→20 | C20→24 |
|---|---|---|---|---|
| exact link_k time | 2.55 | 2.24 | 1.94 | ~1.0 (load) |
| exact quartets | 2.36 | 2.16 | 2.03 | 1.93 |
| recipe K | 3.4 | 3.7 | 3.1 | |
| level 1 K | 3.0 | 3.8 | (spilled) | |

- **Exact erf LinK is heading to linear.** Its quartet exponent falls
  steadily, from 2.4 to 1.9.
- **The fitted K stays near N^3–4.** That is global DF:
  O(naux·nao²·nocc). Its memory is naux·nao² ∝ N³, so it leaves the 3 GB
  budget at C20 for level 1 and at C24 for the recipe. At C40 it needs
  12.1 GB (recipe) or 19.4 GB (level 1) unpacked.
- **Ratio of fitted K to exact per iteration.**
  - Recipe: 0.07 / 0.10 / 0.16 / 0.21 at C8 / C12 / C16 / C20.
  - Level 1: 0.13 / 0.16 / 0.25 / 0.44 at the same sizes.
  - Extrapolating at the measured exponent gap (about 1.2–1.5), level 1
    reaches parity with exact erf LinK near C40 and the recipe near C60–C80. That holds
    even if the tensor stayed in core, which it does not.
- **Scaling verdict.** The family makes the LR fit accurate and extensive
  with a single error knob. It does not change the cost class of a global
  DF. Accuracy at level 1 costs 1.6–2× the recipe's time.
- **Not a K route.** The `df_mo` energy route is cheap (C40 level 1: 136 s
  for E only), but it gives no K matrix, so it cannot drive an SCF.

The machine was shared throughout (load 3–6 on 4 cores, other sessions
building and running). Single-thread timings are good to roughly ±30%, so
read the exponents, not the seconds.

## Caveats (exact)

- **Not nested.** Changing n moves every grid point, so monotonic decrease
  with n is observed, not guaranteed. It held on all 24 molecules from
  level 1 to level 2. Levels 3–4 sit at the noise floor and scatter (CH3Br
  goes −0.0003 at level 3, then +0.0005 at level 4).
- **Depth barely moves at the tested levels.** It grows like √n only
  asymptotically. At n = 1–4 the most diffuse exponent on C is 0.142,
  0.174, 0.184 and 0.184. The levels tested therefore probe spacing and
  l_max, not depth.
  - Depth was the first version's bottleneck.
  - A diffuse AO basis (aug-) will likely need depth tied to its own a_min,
    which was untested here. An a_min-only depth rule failed for O on
    def2-SVP.
- **Design constants.** H1, the √n coupling and the L and n_l offsets were
  chosen once from 4 molecules plus C4–C12 and then frozen for the other 20
  tests. The family is one-parameter in use, not free of design choices.
- **Fixed density only.** No SCF was run with the family. lr_grid found
  that SCF dE equals fixed-density dE to 3 decimals for the recipe, which
  is expected because the robust fit's error is second order.
- **Reference densities differ by system.**
  - Small molecules: SCF with the jkfit LR fit.
  - C8–C24: SCF with the recipe LR fit.
  - C4: jkfit, for historical reasons.
  - C40: RHF (calibrated above).
- **Implementation noise.** df_jk and df_mo differ by up to 0.007 µEh at
  level 1 on C24. Claims below about 0.01 µEh total are about numerics,
  not the basis.
- **Scope.** Only def2-SVP and ω = 0.3 were tested. The rule should
  transfer to other ω, because everything is in units of b0 = 2ω², but
  that is not measured. Not tested: row 5, ECP elements, gradients, or a
  3D system (water clusters).
- **C40 is limited.** It has only an energy (df_mo route) and only the
  exact link_k timing. The fitted K at C40 was not timed, because it cannot
  run in core within 3 GB.

## Files

- `family.py`: the family (`family_basis`, `level`), the scan variants,
  reference caching (`Case`), and fixed-density errors vs exact.
- `make_refs.py`: reference densities (cached in `.cache/`, gitignored)
  and exact energies.
- `scan.py`, `levels.py`, `variants.py`, `attribution.py` →
  `scan.log`, `h1_m1.log`, `variants.log`, `attribution.log`: how the rule
  was found.
- `convergence.py` → `convergence_m1.log` (the adopted family) and
  `convergence_m0.log` (the first version).
- `breadth.py` → `breadth.log`.
- `chain.py` → `chain_small.log`, `chain_mid.log`, `chain_m1.log`,
  `chain_24.log`: the df_jk route.
- `dfmo.py`, `c40.py` → `chain_dfmo.log`, `chain_dfmo_t13.log`, `c40.log`:
  the df_mo route plus C40.
- `rhf_refs.py` → `rhf_cal.log`: the density-type calibration.
- `consistency.py` → `consistency.log`.
- `timing.py` → `timing.log`.
- `env.sh`: single-thread settings and PYTHONPATH.
