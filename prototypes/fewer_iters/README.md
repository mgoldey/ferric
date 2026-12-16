# Fewer full-accuracy Fock builds per SCF

wB97X/def2-SVP (ω = 0.3) closed-shell SCF. Earlier prototypes attacked the cost of
one Fock build. This one attacks how MANY full-accuracy builds an SCF needs.
`../few_builds` showed two levers on alkanes: a dual-level short-range (SR) exchange
schedule (9 → 2 exact SR-K builds) and a translation-stitched Fock guess (9 → 6
iterations). Here both are generalized, the cheap level is extended to the WHOLE
Fock matrix, and everything is measured on chains, a drug-like molecule and 3D
water. The criteria:

- **Extensive and consistent**: every choice is atom- or fragment-local, so A···B
  far apart behaves as A plus B.
- **One parameter whose limit is the exact SCF.**
- **Asymptotics**: the build count must not grow with system size. Raw timings
  come second.

## Verdict

**The number of full-accuracy Fock builds is solved, but their cost is not.**

**What works: anchored defect correction (DC) holds the count at 2.** Every
iteration runs on a cheap but complete Fock model. That model is corrected by the
exact Fock at one anchor density and checked by one exact build at the end. This
needs **2 full-accuracy builds** (anchor + verification, the floor of any verified
SCF here) at every size tested: C8, C12, C20, sulfamethoxazole, 8 and 16 waters.
The default guess needs 9–12. The answer is the exact SCF: |ΔE| ≤ 0.0001 µEh
against a 1e-9 reference, and every run passed ferric's gate on the exact Fock.

The count is set by one measurable number, q: the relative error of the cheap
model's Fock RESPONSE. q is a ratio of local quantities and did not move with size:

| cheap model | q | exact builds | sizes measured |
|---|---|---|---|
| `lite` | ≲ 1e-3 | 2 | C8 → C20, 8 → 16 waters |
| SR exchange frozen | 0.034–0.048 | 4 (sulfamethoxazole: 5) | C8, C12, C20, W8, W16 |

**What does not work yet: the cheap builds are not cheap.** The total number of
builds stays at the default iteration count + 1. A `lite` cheap build costs
r = 0.3 (C8) → 0.6 (W16) → 0.96 (C20) of an exact one, because its SR-exchange fit
is a dense N⁴ contraction while exact LinK + CSB SR exchange is near-linear
(measured directly at C20: the def2-svp-rifit SR fit takes 50.7 s, the exact LinK SR
build 49.1 s; at C8 it was 1.9 s against 11.6 s). In exact-build equivalents:

| | C8 | C12 | C20 | SMX | W8 | W16 |
|---|---|---|---|---|---|---|
| DC (`lite`) | 4.6–5.2 | 5.7 | 10.6 | 8.6 | 5.9 | 8.6 |
| default | 9 | 9 | 9 | 12 | 10 | 11 |

DC with `lite` is a net loss at C20. The scalable model (SR exchange frozen) costs 4
exact builds at every size, and its cheap build gets relatively cheaper with length
(r = 0.15 at C20), so it is the one DC variant that pays at the largest size: **7.5
exact-equivalents vs 9 at C20**. It does not pay on water or sulfamethoxazole
(10.3–13.6 vs 10–12), where SR exchange is a larger share of the response.

What would make DC pay is the cheap-builder problem `few_builds` already named,
now with a sharper spec. The cheap model needs an SR-exchange RESPONSE that scales
near-linearly and is accurate to ~3% of itself (SR exchange is only 3–5% of the
total Fock response). It also needs J, K_erf and V_xc pieces that are each ≲ 1e-3
of the total response.

**Guesses help less than expected, by a size-independent margin:**

- **Overlapping-fragment density** (any molecule; fragment radius R is the
  parameter, R → ∞ is the exact density; size-consistent by construction): 9 → 7
  iterations on C8, C12 and C20, 10 → 8 on 8 waters, 11 → 9 on 16 waters, but only
  12 → 11 on sulfamethoxazole, whose fragments cut aromatic rings. The
  saving is the same at every size. The cost of its fragment SCFs, counted in exact
  builds of the target, FALLS with size, because fragments are O(N) and a build is
  superlinear: 2.8 → 2.2 → 1.3 builds for C8 → C12 → C20, and 2.1 → 1.0 for 8 → 16
  waters. It breaks even at C20 and 16 waters and should pay beyond them. With DC on
  top, C20 needs 2 exact + 7 cheap builds.
- **Superposition of isolated-molecule densities** (R = 0 for water): nearly free
  (≤ 0.2 builds), 1 iteration fewer at 8 and 16 waters.
- **Minimal-basis SCF projected up:** saves 0–1.
- **ferric's own AURORA quasi-Newton:** 10 → 9 (C8, C12), 11 → 9 (W8), 14 → 10 on
  sulfamethoxazole, its largest saving and the system where the fragment guess helps
  least. It changes the step, not the guess, so it should stack with #1 and #2
  (untested together).


## Setup

### Operator (`fi.py`)

The **exact Fock build** (one "full-accuracy build") is the `few_builds` operator:

- J: split-RI-J with def2-universal-jkfit (ferric's default RI-J).
- K_erf: fitted, with def2-universal-jkfit trimmed to exponents ≤ 1 (`pao_df`;
  0.25 µEh at C20). It is used in every run, the reference included, only for
  memory and time.
- K_erfc: exact, LinK + CSB at 1e-12 (`rsh_sr_exchange="link"`).
- V_xc: run_dft's production grid (75×110, nwchem-radial).

The **cheap Fock models** are complete Fock matrices from cheaper pieces:

| model | J | K_erf | K_erfc | V_xc | scales as |
|---|---|---|---|---|---|
| `lite` | same RI-J | fit, jkfit exponents ≤ 0.3 | dense fit, def2-svp-rifit | production grid | N⁴ (the SR fit) |
| `litenosr` | same RI-J | fit, jkfit exponents ≤ 0.3 | frozen (no response) | production grid | the LR-fit and RI-J costs only |
| `fit` / `nosr` / `nok` (first round) | same | trim ≤ 1 / trim ≤ 1 / frozen | jkfit fit / frozen / frozen | coarse 40×50 flat grid | |
| `fitfx` / `nosrfx` | as `fit` / `nosr` | | | production grid | |

### SCF and counting (`scf2.py`)

- DIIS (8 vectors) with ferric's convergence gate (`rhf.rs::scf_converged`):
  rms(ΔD) < 1e-6, max(ΔD) < 1e-5 and |ΔE| < 1e-3.
- **Reference**: the all-exact loop from ferric's MINAO guess (captured through
  `fock_hook`), converged to rms(ΔD) < 1e-9 (`ref.py`). The iteration at which it
  first passes the gate is the "default" count. Every energy error is against this
  reference, so harness-vs-ferric operator offsets cancel.
- **Anchored defect correction (DC)**:
  1. Iterate on F_cheap until rms(ΔD) < 1e-4.
  2. Anchor there with ONE exact build (plus one cheap build at the same density).
  3. Iterate on the model F_m(D) = F_cheap(D) + [F_exact(D_a) − F_cheap(D_a)] until
     the gate passes.
  4. Verify with one exact build at the candidate: diagonalize F_exact and re-apply
     the gate. Pass → done, and the reported energy is E_exact(final D). Fail → that
     build is the new anchor (plus one cheap build), go to 3.

  Every exact build is counted, the verification included.
- **`+sh` (defect-shifted DIIS history)**: at an (re-)anchor the stored DIIS Fock
  matrices get the defect added and their commutator errors are recomputed, so DIIS
  continues instead of restarting from an empty subspace.
- **Exact-equivalent builds** = n_exact + n_cheap × (t_cheap / t_exact), with both
  times measured in the same process. The box was shared with 2–3 other jobs, so
  these ratios carry ±20% load noise. The build counts carry none.

Two facts frame every number below:

- **2 is the floor.** Starting from the converged density itself, the all-exact loop
  needs 2 builds: the |ΔE| gate needs two energies. DC's minimum is also 2 (anchor +
  verify).
- **Theory of DC's count.** One outer step maps the error δ to ≈ q·δ, where q is the
  relative error of the cheap model's response (the defect's derivative). So
  n_exact ≈ 1 + ⌈log(δ_a/τ) / log(1/q)⌉, with δ_a the error at the anchor and τ the
  gate. q is a ratio of local response errors, and δ_a and τ are max-norm, so the
  count should not grow with size, and for A···B it is the larger of A's and B's
  counts.

### Systems

| system | atoms | nao | default iterations (this loop, MINAO) | ferric `run_dft` default | s per exact build (shared box) |
|---|---|---|---|---|---|
| C8 | 26 | 202 | 9 | 10 | — |
| C12 | 38 | 298 | 9 | 10 | 21 |
| C20 | 62 | 490 | 9 | — | 62 |
| SMX | 28 | 297 | 12 | 14 | 27 |
| W8 | 24 | 192 | 10 | 11 | 7 |
| W16 | 48 | 384 | 11 | — | 45 |

The water clusters (`make_water.py`, `geom/`) are the 8 and 16 sites of a simple
cubic lattice nearest the centre of a 4×4×4 block, at a = 3.104 Å (1.00 g/cm³).
Each water is randomly oriented (seed 0) with no intermolecular O···H < 1.6 Å or
H···H < 1.7 Å.

## Results

### 1. The cheap model's response fidelity predicts the exact-build count (`resp.py`)

At the converged density D, with a perturbation δ = 1e-3 × the unit-rms direction
(D_MINAO − D_ref), each cheap piece's RESPONSE P(D+δ) − P(D) is compared with the
exact piece's. The table gives the error relative to the total exact Fock response
‖ΔF_exact‖. Times are one call at D.

| piece | C8 | C20 | SMX | W8 | W16 |
|---|---|---|---|---|---|
| exact J: share of the total response | 0.522 (1.6 s) | 0.511 (5.8 s) | 0.452 (3.0 s) | 0.744 (1.0 s) | 0.754 (4.1 s) |
| exact K_erf: share | 0.650 (1.6 s) | 0.654 (25.3 s) | 0.732 (4.5 s) | 0.577 (0.8 s) | 0.562 (8.9 s) |
| exact K_erfc: share | 0.034 (11.6 s) | 0.034 (49.0 s) | 0.048 (29.1 s) | 0.047 (5.2 s) | 0.045 (29.5 s) |
| exact V_xc: share | 0.046 (0.7 s) | 0.044 (1.7 s) | 0.056 (1.0 s) | 0.092 (0.3 s) | 0.089 (1.0 s) |
| J with def2-svp-rifit | 7.1e-04 (0.8 s) | 7.1e-04 (4.0 s) | 1.1e-03 (2.5 s) | 1.3e-03 (0.5 s) | 1.3e-03 (3.1 s) |
| K_erf fit, jkfit exp ≤ 0.3 (lite) | 5.5e-05 (0.4 s) | 3.6e-05 (4.2 s) | 3.0e-05 (1.6 s) | 4.0e-04 (0.2 s) | 3.2e-04 (2.2 s) |
| K_erfc fit, jkfit | 2.2e-05 (2.8 s) | 2.0e-05 (110.6 s) | 5.2e-05 (14.3 s) | 6.8e-05 (2.4 s) | 6.6e-05 (37.6 s) |
| K_erfc fit, def2-svp-rifit (lite) | 2.5e-05 (1.9 s) | 2.6e-05 (50.7 s) | 2.1e-04 (7.9 s) | 9.1e-05 (1.7 s) | 8.9e-05 (21.4 s) |
| K_erfc frozen (litenosr) | 3.4e-02 (0.0 s) | 3.4e-02 (0.0 s) | 4.8e-02 (0.0 s) | 4.7e-02 (0.0 s) | 4.5e-02 (0.0 s) |
| K_erfc LinK at 1e-8 | 1.6e-07 (6.2 s) | — | 2.5e-07 (10.6 s) | 2.2e-07 (3.0 s) | 2.3e-07 (8.1 s) |
| V_xc on 50×110 flat | 1.1e-04 (0.6 s) | — | — | 8.8e-04 (0.4 s) | — |
| V_xc on 40×50 flat (first round) | 2.9e-03 (0.2 s) | — | — | 2.7e-03 (0.3 s) | — |
| V_xc on 30×26 flat | 5.0e-03 (0.1 s) | — | — | 7.0e-03 (0.1 s) | — |

- **The SR-exchange response is only 3.4–4.8% of the total Fock response.** J and
  K_erf dominate, and largely cancel.
- **Freezing it gives q ≈ 0.034–0.048, and DC then needs 4–5 exact builds** (table
  2). One outer step shrinks the error ~20–25×, which matches the verification
  residuals in the logs: C8 `litenosr` 9.0e-5 → 4.0e-6 → 2.0e-7.
- **Every piece of the `lite` model is ≤ 1e-3 (fits ~1e-4), and DC then needs 2.**
- **A coarse XC grid (40×50, 2.9e-3) was enough to cost one extra exact build**
  (`fit`: 3 vs `fitfx`: 2 at C8). The threshold for 2 builds therefore lies near
  1e-3. XC on the production grid is cheap (~5% of a build), so the model keeps it.
- **A semilocal SR-exchange surrogate fails.** HJS-PBE's response (`GGA_X_HJS_PBE`;
  ferric returns zero for `LDA_X_ERF`) misses the exact SR-K response by 86%, or
  78% after the best scale factor. Exact exchange response is not semilocal at
  ω = 0.3.

### 2. Exact and cheap builds per SCF

"exact" counts every full-accuracy build, verification included. Log letters:
X exact iteration, c cheap pre-phase, A anchor, m model iteration, v/V failed/passed
verification. dE = E_exact(final density) − E_ref.

| system | start | mode | exact builds | cheap builds | total builds | log | exact-equivalent | default (all exact) | dE µEh |
|---|---|---|---|---|---|---|---|---|---|
| C8 | minao | dc:lite | 2 | 10 | 12 | `cccccAmmmmV` | 5.2 | 9 | +0.0000 |
| C8 | minao | dc:litenosr | 4 | 24 | 28 | `cccccAmmmmmmmvmmmmmvmmmmV` | 9.0 | 9 | +0.0002 |
| C8 | frag:2.6:D | dc:lite | 2 | 8 | 10 | `cccAmmmmV` | 4.9 | 9 | -0.0000 |
| C8 | minao | dc:lite+sh | 2 | 9 | 11 | `cccccAmmmV` | 5.0 | 9 | -0.0000 |
| C8 | minao | dc:litenosr+sh | 4 | 21 | 25 | `cccccAmmmmmmvmmmmmvmmV` | 8.5 | 9 | +0.0002 |
| C8 | basis:sto-3g | dc:lite | 2 | 9 | 11 | `cccccAmmmV` | 4.8 | 9 | +0.0000 |
| C12 | minao | dc:lite | 2 | 9 | 11 | `cccccAmmmV` | 5.7 | 9 | +0.0000 |
| C12 | minao | dc:litenosr | 4 | 25 | 29 | `cccccAmmmmmmmvmmmmmmvmmmmV` | 10.4 | 9 | +0.0002 |
| C12 | frag:2.6:D | dc:lite | 2 | 8 | 10 | `cccAmmmmV` | 4.9 | 9 | -0.0000 |
| C12 | basis:sto-3g | dc:lite | 2 | 9 | 11 | `cccccAmmmV` | 5.3 | 9 | +0.0000 |
| C20 | minao | dc:lite+sh | 2 | 9 | 11 | `cccccAmmmV` | 10.6 | 9 | +0.0000 |
| C20 | frag:2.6:D | dc:lite+sh | 2 | 7 | 9 | `cccAmmmV` | 8.1 | 9 | +0.0000 |
| C20 | minao | dc:litenosr+sh | 4 | 23 | 27 | `cccccAmmmmmmmvmmmmmmvmmV` | 7.5 | 9 | +0.0004 |
| SMX | minao | dc:lite | 2 | 14 | 16 | `ccccccAmmmmmmmV` | 8.6 | 12 | +0.0000 |
| SMX | minao | dc:litenosr | 5 | 34 | 39 | `cccccccAmmmmmmmmmvmmmmmmmvmmmmmvmmV` | 13.6 | 12 | +0.0002 |
| SMX | frag:2.6:D | dc:lite+sh | 2 | 12 | 14 | `cccccAmmmmmmV` | 6.6 | 12 | +0.0002 |
| W8 | minao | dc:lite | 2 | 10 | 12 | `cccccAmmmmV` | 5.9 | 10 | +0.0001 |
| W8 | minao | dc:litenosr | 4 | 26 | 30 | `ccccccAmmmmmmmmvmmmmmmvmmmV` | 10.3 | 10 | +0.0005 |
| W8 | frag:0:D | dc:lite | 2 | 10 | 12 | `cccccAmmmmV` | 5.8 | 10 | +0.0000 |
| W8 | frag:3.2:D | dc:lite | 2 | 9 | 11 | `cccAmmmmmV` | 5.4 | 10 | +0.0000 |
| W8 | basis:sto-3g | dc:lite | 2 | 11 | 13 | `ccccccAmmmmV` | 6.1 | 10 | +0.0000 |
| W16 | minao | dc:lite+sh | 2 | 11 | 13 | `cccccAmmmmmV` | 8.6 | 11 | +0.0000 |
| W16 | minao | dc:litenosr+sh | 4 | 25 | 29 | `cccccAmmmmmmmmvmmmmmmmvmmV` | 11.5 | 11 | +0.0007 |
| W16 | frag:0:D | dc:lite+sh | 2 | 10 | 12 | `cccccAmmmmV` | 8.0 | 11 | +0.0000 |
| W16 | frag:3.2:D | dc:lite+sh | 2 | 9 | 11 | `cccAmmmmmV` | 7.4 | 11 | +0.0000 |

Variants (first-round models, options and anchor positions; `+ms` multi-secant defect, `+g` anchor at the guess, `+kd` keep the unshifted DIIS history, `+lk<κ>` LinK on ΔD as the SR response):

| system | start | mode | exact builds | cheap builds | total builds | log | exact-equivalent | default (all exact) | dE µEh |
|---|---|---|---|---|---|---|---|---|---|
| C8 | minao | dc:nok | 9 | 49 | 58 | `ccccccAmmmmmmvmmmmmmmvmmmmmvmmmmmvmmmmvmmmmvmmvmmV` | 14.5 | 9 | +0.0002 |
| C8 | minao | dc:nosr | 4 | 24 | 28 | `cccccAmmmmmmmvmmmmmvmmmmV` | 7.6 | 9 | +0.0002 |
| C8 | minao | dc:nosr+ms | 4 | 23 | 27 | `cccccAmmmmmmmvmmmmmvmmmV` | 8.8 | 9 | +0.0000 |
| C8 | minao | dc:nosr+g | 5 | 26 | 31 | `AmmmmmmmmvmmmmmmmvmmmmmvmmV` | 11.1 | 9 | +0.0001 |
| C8 | minao | dc:nosr+g,ms | 5 | 26 | 31 | `AmmmmmmmmvmmmmmmmvmmmmmvmmV` | 11.3 | 9 | +0.0000 |
| C8 | minao | dc:fit | 3 | 15 | 18 | `cccccAmmmmmvmmmV` | 7.3 | 9 | -0.0000 |
| C8 | minao | dc:fit+ms | 3 | 15 | 18 | `cccccAmmmmmvmmmV` | 7.7 | 9 | -0.0000 |
| C8 | minao | dc:fitfx | 2 | 10 | 12 | `cccccAmmmmV` | 7.7 | 9 | -0.0000 |
| C8 | minao | dc:nosrfx | 4 | 24 | 28 | `cccccAmmmmmmmvmmmmmvmmmmV` | 12.2 | 9 | +0.0002 |
| C8 | minao | dc:nosr+kd | 7 | 36 | 43 | `cccccAmmmmmmmvmmmmmmmmmvmmvmmvmmvmmmV` | 16.8 | 9 | +0.0002 |
| C8 | minao | dc:fit+kd | 4 | 17 | 21 | `cccccAmmmmmvmmvmmV` | 9.3 | 9 | +0.0000 |
| C8 | minao | dc:lite+g | 3 | 13 | 16 | `AmmmmmmmmvmmmV` | 6.4 | 9 | +0.0000 |
| C8 | minao | dc:litenosr+sh,lk1e-3 | 3 | 20 | 23 | `cccccAmmmmmmmmvmmmmmV` | 8.0 | 9 | +0.0001 |
| C8 | minao | dc:litenosr+sh,lk1e-4 | 3 | 15 | 18 | `cccccAmmmmmmvmmV` | 7.1 | 9 | +0.0000 |
| C8 | minao | dc:lite+sh (anchor 0.001) | 2 | 9 | 11 | `ccccAmmmmV` | 4.6 | 9 | +0.0000 |
| C8 | minao | dc:lite+sh (anchor 0.01) | 2 | 9 | 11 | `ccAmmmmmmV` | 5.2 | 9 | +0.0000 |
| C12 | minao | dc:lite+g | 3 | 13 | 16 | `AmmmmmmmmvmmmV` | 7.0 | 9 | +0.0000 |
| SMX | minao | dc:lite+g | 3 | 17 | 20 | `AmmmmmmmmmmmvmmmmV` | 8.5 | 12 | +0.0001 |
| W8 | minao | dc:lite+g | 3 | 15 | 18 | `AmmmmmmmmmvmmmmV` | 7.5 | 10 | +0.0000 |
| W8 | minao | dc:lite+sh (anchor 0.001) | 2 | 10 | 12 | `ccccAmmmmmV` | 5.7 | 10 | +0.0000 |

### 3. Guesses (all-exact loop unless the mode says DC)

| system | guess | rms(D0 − D_ref) | guess cost (exact builds) | all-exact iterations | default | DC lite: exact + cheap |
|---|---|---|---|---|---|---|
| C8 | minao | 2.3e-02 | 0.0 | 9 | 9 | 2 + 10, 2 + 9 |
| C8 | frag:2.6:D | 4.1e-03 | 2.8 | 7 | 9 | 2 + 8 |
| C8 | frag:4.0:D | 1.9e-03 | 5.1 | 7 | 9 | — |
| C8 | basis:sto-3g | 9.4e-03 | 0.9 | 8 | 9 | 2 + 9 |
| C8 | basis:pcseg-0 | 7.1e-03 | 1.0 | 8 | 9 | — |
| C12 | minao | 1.9e-02 | 0.0 | 9 | 9 | 2 + 9 |
| C12 | frag:2.6:D | 3.9e-03 | 2.2 | 7 | 9 | 2 + 8 |
| C12 | basis:sto-3g | 8.1e-03 | 1.1 | 8 | 9 | 2 + 9 |
| C20 | minao | 1.5e-02 | 0.0 | 9 | 9 | 2 + 9 |
| C20 | frag:2.6:D | 3.3e-03 | 1.3 | 7 | 9 | 2 + 7 |
| SMX | minao | 2.2e-02 | 0.0 | 12 | 12 | 2 + 14 |
| SMX | frag:2.6:D | 5.5e-03 | 2.7 | 11 | 12 | 2 + 12 |
| W8 | minao | 2.2e-02 | 0.0 | 10 | 10 | 2 + 10 |
| W8 | frag:0:D | 6.9e-03 | 0.2 | 9 | 10 | 2 + 10 |
| W8 | frag:3.2:D | 2.2e-03 | 2.1 | 8 | 10 | 2 + 9 |
| W8 | basis:sto-3g | 1.7e-02 | 1.5 | 10 | 10 | 2 + 11 |
| W16 | minao | 1.6e-02 | 0.0 | 11 | 11 | 2 + 11 |
| W16 | frag:0:D | 4.7e-03 | 0.1 | 10 | 11 | 2 + 10 |
| W16 | frag:3.2:D | 1.5e-03 | 1.0 | 9 | 11 | 2 + 9 |

ferric's own solver (`ferric_native.py`: run_dft with its own RI-K operator,
convergence ladder and gate):

| system | default (MINAO) | aurora=True | guess_basis=sto-3g | dm0 = fragment density |
|---|---|---|---|---|
| C8 | 10 | 9 | 9 | 8 (frag:2.6:D) |
| C12 | 10 | 9 | 9 | 8 (frag:2.6:D) |
| SMX | 14 | 10 | 14 | 12 (frag:2.6:D) |
| W8 | 11 | 9 | 11 | 10 (frag:0:D) |

## Ideas, ranked

| # | idea | builds vs default (where measured) | extensive / consistent | parameter → limit | how the count scales | status |
|---|---|---|---|---|---|---|
| 1 | **DC with a complete cheap model (`lite`) + defect-shifted DIIS** | exact builds 2 vs 9–12 at every size; exact-equivalent 4.6–5.9 vs 9–10 up to C12/W8, 10.6 vs 9 at C20 | the converged answer is the exact SCF (verified); model choices are per element (aux basis) and per atom (grid), so q is local | the model's fidelity (aux size, grid) changes only the COST, never the answer; q → 0 gives 2 builds, the floor | exact builds flat (2) from C8 to C20 and 8 to 16 waters, as q predicts; cheap-build cost ∝ the dense SR fit (N⁴), so the saving shrinks with size | **works for the count; needs a scalable SR-response builder to pay** |
| 2 | Overlapping-fragment density guess (`frag:R:D`) | all-exact iterations 7 vs 9 (C8, C12, C20), 8 vs 10 (W8), 9 vs 11 (W16), 11 vs 12 (SMX); guess cost 2.8 / 2.2 / 1.3 builds (C8 / C12 / C20), 2.1 / 1.0 (W8 / W16) | consistent by construction (a fragment sees only atoms within R); D0(A···B) = D0(A) ⊕ D0(B) | R → ∞: each fragment is the whole molecule, D0 = the SCF density | saving flat in size (−2 at every size); cost O(N R³) against a superlinear build, so its cost in builds falls with N (break-even at C20 / 16 waters) | **works; pays from ~C20 / 16 waters on** |
| 3 | Superposition of isolated-molecule densities (`frag:0:D`, water) | 9 vs 10 (W8), 10 vs 11 (W16), cost ≤ 0.2 builds | exactly additive | the R = 0 end of #2 | flat | **works, nearly free; molecular clusters only** |
| 4 | DC with SR exchange frozen (`litenosr`) | exact 4 (C8, C12, C20, W8, W16), 5 (SMX); equivalents 8.5 / 10.4 / 7.5 (C8 / C12 / C20) vs 9, 10.3–13.6 vs 10–12 (water, SMX) | as #1 | as #1 | exact builds flat in size; every piece of the model is a ferric production piece already (RI-J, LR fit, XC), so its cost scales as they do; r falls to 0.15 at C20 | pays on the longest chain only (7.5 vs 9 at C20) |
| 5 | ferric AURORA (native) | 9 vs 10 (C8, C12), 9 vs 11 (W8), 10 vs 14 (SMX) | n/a (changes the path, not the answer) | none | flat on C8 → C12; largest gain on the hardest case (SMX) | in ferric already |
| 6 | Minimal-basis SCF projected up (`basis:sto-3g`) | 8 vs 9 (C8, C12), 10 vs 10 (W8); cost ~1 build | consistent (the small-basis SCF of A···B is A ⊕ B) | basis → target basis | flat | marginal |
| 7 | DC with LinK on ΔD as the SR response (`+lk`) | exact 3 (C8), equivalents 7.1 vs 9 | as #1 | κ (relative threshold) | scalable (LinK) but ~0.3 of a build per model iteration at C8 | partial; C8 only |

### What did not work (and why it matters)

- **Fock-block stitching for general fragments.** Assembling atom-pair blocks of
  fragment Fock matrices and zero-filling the pairs no fragment covers gave
  rms(ΔD) ≈ 14 at C8. This was still true after shifting each fragment Fock by its
  mid-gap (F − μS decays like D). Zeroed far blocks put O(0.01) errors into
  near-linearly-dependent directions of S, and those get occupied. `few_builds`'
  Fock stitch worked only because a translation template covered every pair.
  Assembling the DENSITY and taking its natural orbitals works.
- **Multi-secant defect** (learning the defect's response from every anchor):
  4 exact builds, as without it. The outer error has many components and each
  exact build adds one direction.
- **Anchoring at the guess** costs one extra exact build (δ_a large).
- **Keeping the unshifted DIIS history across an anchor** is much worse (7 exact
  builds with `nosr`): it mixes Fock matrices of two different models. Shifting the
  history by the defect (`+sh`) is what makes keeping it pay.
- **LinK on the density change ΔD** as the SR response (scalable, with a relative
  threshold κ·rms(ΔD), `link_delta.py`) is very accurate (7e-6 at κ = 1e-4) and
  linear in cost. It costs ~0.3 of a full build per model iteration at C8 and gave 3
  exact builds (7.1 equivalents vs 9). Its screen changes with ΔD every iteration,
  which slows the model's convergence near the gate.

## Not tested

- C40 and larger (this harness' C40 Fock needs > 3 GB and ~8 min per build; see
  `few_builds`). The flat counts from C8 to C20 and from 8 to 16 waters are the only
  evidence on asymptotics: two water sizes is thin for 3D.
- Small-gap or metallic systems, where q (the response error ratio) may not stay
  small.
- A near-linear-scaling cheap SR-exchange response accurate to ~3% of itself, which
  is all `lite` needs from it. Candidates: a local-domain erfc fit (`lr_local_k`
  infrastructure), or LinK on ΔD with a screen fixed per outer step so the model is
  exactly linear within the step.
- DC inside ferric's Rust driver (everything here is a Python loop over ferric
  pieces), and its interplay with ferric's convergence ladder, AURORA and TRAH.
- Gradients: the verification build is an exact Fock at the final density, which
  is what a gradient needs, but this was not checked.

## Files

| file | what |
|---|---|
| `fi.py` | exact and cheap Fock pieces for any xyz (counted, timed per component) |
| `scf2.py` | DIIS loop: all-exact, or DC with `secant`, `keep_diis`, `shift` (`+sh`) and `sr_delta` (LinK on ΔD) options |
| `guesses.py` | MINAO, small-basis projection, overlapping-fragment density/Fock assembly |
| `ref.py` | tight reference per system (`ref_<sys>.json`, densities in `.cache/`, not committed) |
| `exp.py` | guess × mode grid; rows in `results/<sys>.jsonl` |
| `resp.py`, `sr_aux.py`, `link_delta.py` | response fidelity and cost of cheap pieces (`results/resp_<sys>.json`) |
| `ferric_native.py` | ferric's own run_dft iteration counts (`results/ferric_native.jsonl`) |
| `summarize.py` | the tables above from the result files |
| `make_water.py`, `geom/` | water clusters |
| `run_refs.sh`, `run_sys.sh`, `chain*.sh` | the sequential run chains (one SCF process at a time; logs in `logs/`) |

Run with `. ./env.sh; $PY exp.py C8 --guesses minao frag:2.6:D --modes X dc:lite+sh`
(one thread everywhere).
