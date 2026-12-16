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

@@VERDICT@@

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
| `fit`, `nosr`, `nok` (first round) | same | trim ≤ 1 / frozen | jkfit fit / frozen | coarse 40×50 grid | |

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
@@SYSTEMS@@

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

@@RESP@@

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

@@DC@@

### 3. Guesses (all-exact loop unless the mode says DC)

@@GUESS@@

ferric's own solver (`ferric_native.py`: run_dft with its own RI-K operator,
convergence ladder and gate):

@@NATIVE@@

## Ideas, ranked

| # | idea | builds vs default (where measured) | extensive / consistent | parameter → limit | how the count scales | status |
|---|---|---|---|---|---|---|
@@RANK@@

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
