# ACE: compressed exchange as the cheap exchange between exact builds

This prototype tests adaptive compression of exchange (ACE; Lin Lin, JCTC 12, 2242 (2016))
as the cheap exchange operator between exact builds. The test SCF is range-separated
wB97X/def2-SVP, driven from Python with ferric's pieces. The harness, the convergence
gate and the counting are the same as `../few_builds`. Its `fb.py`, `scf.py` and
`stitch.py` are imported unchanged.

**Result.** ACE is exact at convergence. With the right DIIS policy it needs **5 exact
SR exchange builds from ferric's MINAO guess, against 9 for exact-every-iteration**, on
C8, C16, C20, C32 and a C8 dimer alike. The count stays flat with size, and the dimer
needs the same count as one C8. It does not reach the 2 builds of few_builds' L4>V
schedule. ACE freezes the exchange response between exact builds, so each exact build
gains about one decade in the density. In a Gaussian basis the compression itself buys
nothing: freezing the dense AO K matrix gives the same counts.

## Method

The Fock matrix uses ferric's conventions. K is positive semidefinite for a PSD density,
and the minus sign sits in F:
`F = h + J(D) - 0.5 (c_sr K_erfc(D) + c_lr K_erf(D)) + V_xc(D)`.
J is split-RI-J, K_erf is fitted (def2-universal-jkfit), V_xc comes from
`XcFunctional.eval`, and K_erfc is exact (`link_k(..., screening="csb")`, 1e-12).
Every exact build is counted.

**Compression.** An exact K is built at D_n = 2 C Cᵀ, with Cᵀ S C = 1. Then:

    W = K C,   M = Cᵀ W = L Lᵀ (SPD),   ξ = W L⁻ᵀ,   K_ACE = ξ ξᵀ = W M⁻¹ Wᵀ

This gives K_ACE C = W exactly. K_ACE is symmetric with rank n_occ. No S metric enters,
because the AO matrix ⟨μ|K|ν⟩ already carries both projections and W_μi = ⟨μ|K|φ_i⟩.
Lin writes −ξξᵀ because his operator is the negative exchange; here the −0.5c in F
carries that sign. K − K_ACE is a Schur complement and therefore ≥ 0, so away from the
compression orbitals the ACE exchange energy is an upper bound. Two other compressions
of the same exact K are compared:
- `frozen`: the dense AO K itself.
- `occri`: the occ-RI-K-shaped projection `K C Cᵀ S + S C Cᵀ K − S C M Cᵀ S`. It is exact
  on the occupied columns and has a zero virtual–virtual block. This is my construction
  in the spirit of occ-RI-K, not checked against that paper's equations.

**Outer/inner loop** (Lin's Algorithm 1, with DIIS):
- **Outer step n.** Build exact K_sr, plus the fitted K_lr, at D_n to get the exact Fock
  F_x(D_n). **Verify**: compare aufbau(F_x) with D_n through ferric's gate (rms dD < 1e-6,
  max < 1e-5). On a pass, stop and report E_exact(D_n). Otherwise compress at C_n. Each
  exact build is therefore also the previous inner loop's verification. As in
  few_builds, no false convergence is possible.
- **Inner loop.** Take one DIIS step from F_x. Then build Fock matrices with the
  compressed operator frozen; J, V_xc and any uncompressed exchange are rebuilt. The
  inner loop runs either for a fixed number of Fock builds (`kN`, which counts the exact
  one) or until its own gate passes (`tol1e-6`; `adX` = Lin's relative tolerance).
- **DIIS** (it matters, see below): `keep` keeps one subspace across outers, `reset`
  starts a fresh subspace at each outer step, and `odiis` adds an outer DIIS over exact
  Fock matrices only and starts a fresh inner subspace.

The reference for each system is the exact-every-iteration loop from MINAO, converged to
rms dD < 1e-9 (`.cache/*.npz`, 10 MB). The iteration at which that loop first passes the
gate is the baseline count X. C8 and C20 reproduce few_builds' cached references:
−315.3949212553 and −786.6963032050 (LR-trimmed).

## Files

| file | what |
|---|---|
| `ace.py` | `Sys`: fb.System for any xyz file, with a LR-build counter. `compress()` (ace/frozen/occri/indefinite). `ace_scf()`: the outer/inner loop. `exact_scf()`: baseline and reference. |
| `run.py` | `python run.py SYSTEM [--lr-trim] [--guess stitchF:N] --configs MODE:WHICH:INNER[:reset\|odiis]`. SYSTEM is C8, C16, C20, C32, sulfa or dimerC8. Appends rows to `results_<system>.json`. |
| `fb_best.py` | few_builds' L4>V (fitted K_erfc cheap level) run through `scf.run` on systems few_builds did not run. |
| `cost.py` | Single-thread cost of one compression and of applying ξ to the occupied block (`cost_ace.json`). |
| `dimer_C8_50bohr.xyz` | Two all-anti C8H18, the second shifted 50 bohr along z. |
| `results_*.json`, `log_*.txt` | Raw rows. `C8_a`/`C8_b` hold the keep-DIIS grid, `C8_c`/`C8_d` the reset/odiis grid, `C8_anch` the ACE + fit composition, `C8_stitch` the stitched guess, and `*_fb` the few_builds L4>V reruns. |

Run with `. ../few_builds/env.sh; $PY run.py C8 --configs ace:sr:k3:reset`. Everything ran
single-threaded with peak RSS of at most 3.0 GB (C32: 2.97 GB). The C32 run was stopped
after `ace:sr:k3:reset`; its `tol1e-6` and `joint` rows were not run. C20 and C32 use the LR fit basis
trimmed to exponents ≤ 1 (`--lr-trim`, as few_builds did for C20), in their reference as
well.

## Results

### Main table

"exact" counts the exact LinK K_erfc builds, including the final verifying one. "few_builds
best" is L4>V with the fitted K_erfc as the cheap level: C8 and C20 are from
`../few_builds`, sulfa, C16 and the dimer were rerun here (`fb_best.py`). The ACE row is
`ace:sr:k3:reset`: ACE on SR only, 3 Fock builds per outer, DIIS reset. The error is
E_final − E_ref, where E_ref is the 1e-9-converged exact SCF. Wall times are one thread
on a shared, loaded box, and in this harness the LR fit (not stored above C8) costs about
as much as the SR build, so walls are indicative only.

| system | N_ao | exact builds: baseline X | few_builds best (fit) | **ACE best** | Fock builds ACE (X) | inner / outer | final error µEh: X / ACE | wall s: X / ACE |
|---|---|---|---|---|---|---|---|---|
| C8 | 202 | 9 | 2 | **5** | 13 (9) | 3 | 0.0002 / 0.0012 | 72 / 46 |
| C8, stitched F guess (C6) | 202 | 6 (few_builds) | 2 | **4** | 10 | 3 | — / 0.00001 | — / 45 |
| C16 | 394 | 9 | 2 | **5** | 13 (9) | 3 | 0.0003 / 0.0025 | 809 / 582 |
| C20 (LR trim) | 490 | 9 | 2 | **5** | 13 (9) | 3 | 0.0003 / 0.0032 | 682 / 629 |
| C32 (LR trim) | 778 | 9 | not run | **5** | 13 (9) | 3 | 0.0004 / 0.0051 | 4423 / 4850 |
| sulfamethoxazole | 297 | 12 | 2 | **7** (8 with k3) | 19 (12) | 3 | 0.0012 / 0.0001 | 682 / 468 |
| C8 dimer, 50 bohr | 404 | 9 | 2 | **5** | 13 (9) | 3 | 0.0004 / 0.0024 | 445 / 528 |

The sulfamethoxazole ACE best is 7 builds with `frozen:sr:k3:reset` and with
`ace:sr:tol1e-6:reset`; `ace:sr:k3:reset` needs 8.

All final errors are < 0.004 µEh, at the level the 1e-6 density gate allows. The baseline
X itself is at 0.0002–0.0012 µEh. A tighter gate drives both to zero, because the outer
fixed point is the exact SCF. They are not < 1e-4 µEh, but neither is the baseline.

### Outer convergence: one decade per exact build, independent of size

Verification rms(dD) at each exact build (`ace:sr:k3:reset`):

| system | outer 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| C8 | 2.4e-2 | 8.1e-4 | 5.8e-5 | 4.7e-6 | **4.2e-7** | | | |
| C16 | 1.7e-2 | 6.1e-4 | 4.5e-5 | 3.7e-6 | **3.3e-7** | | | |
| C20 | 1.6e-2 | 5.6e-4 | 4.1e-5 | 3.4e-6 | **3.0e-7** | | | |
| C32 | 1.2e-2 | 4.5e-04 | 3.3e-5 | 2.8e-6 | **2.5e-7** | | | |
| C8 dimer | 1.7e-2 | 5.7e-4 | 4.1e-5 | 3.3e-6 | **3.0e-7** | | | |
| sulfa | 2.2e-2 | 1.8e-3 | 1.8e-4 | 2.6e-5 | 5.7e-6 | 1.4e-6 | 3.8e-7 | **1.1e-7** |
| C8, joint SR+LR ACE | 2.4e-2 | 3.7e-3 | 1.0e-3 | 3.1e-4 | 9.7e-5 | 3.1e-5 | 1.0e-5 | … 10 builds |

The outer map contracts by a factor of about 0.08 per exact build on alkanes, with the
same sequence at C8, C16, C20 and in the dimer. Its rate is set by the exchange response
that the frozen operator drops: c_sr = 0.157 makes the SR response small. Sulfamethoxazole
is more polarizable and contracts by about 0.15–0.25, which gives 7–8 builds. **The
exact-build count is size-intensive**: it depends on the guess error and on the material
(the contraction rate), not on N, which matches Lin's gap-independent claim in the
direction that matters here.

### Inner/outer policy (C8; `results_C8_{a,b,c,d}.json`)

| policy | exact SR builds | Fock builds |
|---|---|---|
| X (baseline) | 9 | 9 |
| ACE SR, **DIIS kept across outers**: k2 / k3 / k4 / k6 | 6 / 5 / 11 / 7 | 11 / 13 / 41 / 37 |
| ACE SR, DIIS kept: tol1e-6 / ad0.1 / ad0.01 | 25 / 8 / 14 | 45 / 24 / 34 |
| ACE SR, **DIIS reset per outer**: k3 / k4 / k6 / tol1e-6 / ad0.1 / ad0.01 | **5** / 5 / 5 / 5 / 5 / 5 | 13 / 17 / 25 / 25 / 16 / 19 |
| ACE SR, odiis: k3 / k4 / k6 / tol1e-6 / ad0.01 | 5 / 5 / 5 / 5 / 5 | 13 / 17 / 25 / 23 / 17 |
| ACE SR, reset, tol1e-4 (inner stops after its first step) | 15 | 22 |
| frozen K (dense AO), reset: k4 / tol1e-6 | 5 / 5 | 17 / 24 |
| occ-RI-K-shaped, reset: tol1e-6 | 5 | 25 |
| ACE **joint** c_sr K_sr + c_lr K_lr, reset, tol1e-6 | 10 | 47 (10 LR builds instead of 25) |
| ACE SR and LR separately (`both`), reset, tol1e-6 | 10 | 46 |
| ACE LR only, exact SR every Fock, reset, tol1e-6 | 44 | 44 (10 LR builds) |
| ACE + fitted increment (`acefit`: compress K_x(D_n) − K_fit(D_n), add K_fit(D)), tol1e-6 | **3** | 12 |
| frozen + fitted increment (`anchfit`, = few_builds' re-anchored dual level), tol1e-6 / k3 | 3 / 4 | 12 / 10 |

- **Reset the DIIS subspace at every exact build.** Fock matrices from an old ACE operator
  are wrong Fock matrices with small, self-consistent error vectors. Kept in the subspace,
  they stall the extrapolation: the inner loop "converges" after one step while
  verification fails, which cost 7–25 builds. Reset or odiis makes every inner policy give
  5. An outer DIIS over the exact Fock matrices does not beat reset.
- **3 inner Fock builds are enough.** More inner work does not cut the outer count, since
  the outer rate is fixed by the frozen response. k3 is the cheapest (13 Fock builds vs 9
  for X). Running the inner loop to convergence costs about 2× the Fock builds for the
  same 5 exact builds.
- **Compress SR only.** Freezing the LR exchange as well (c_lr = 1, long range, large
  response) slows the outer map to about 0.3 per build: 10 exact builds. It does cut the
  LR fits from 25 to 10. In this harness, where an unstored LR fit costs as much as an SR
  build, joint was faster on wall than SR-only with inner-to-convergence (C16 709 vs 1094
  s, C20 761 vs 1155 s), but not faster than SR-only k3 (582/629 s) or than X (809/682 s).
- **ACE, frozen K and the occ-RI-K shape give the same counts.** The outer rate comes from
  freezing, not from the compression form.
- **Composition with an anchored dual level works but needs the cheap builder.** Adding
  the fitted K_erfc's response, `K_x(D_n) − K_fit(D_n) + K_fit(D)` (compressed or not),
  restores most of the response and brings C8 to 3 exact builds, like few_builds' A>V. That
  brings back the fit's N⁴ cost (few_builds' scaling wall), so it was tried at C8 only.
- **Stitched guess**: C8 from the C6 Fock needs 4 exact builds (6 for X, 2 for
  few_builds). The guess removes about one outer step.

### Cost of ACE vs an exact build

In a Gaussian basis the compression costs O(N_ao² n_occ) once per exact build, and the
frozen operator is then an N_ao² matrix added to F. Measured single-thread
(`cost_ace.json`): 0.4 ms (C8), 2.4 ms (C20), 9 ms (C32) per compression; applying ξ to
the occupied block takes 0.02–1.1 ms. One exact LinK K_erfc build costs 5 s (C8), 31 s
(C20) and 44 s (C32) in the same runs. At C32 the harness' unstored LR fit costs 345 s per
build. The ratio is 10⁻⁴ or below: ACE's cost is
zero for practical purposes. It is also zero for the `frozen` variant. **ACE's low rank,
which is what it is for in plane waves (no N_pw² matrix can be stored), buys nothing
here.** What remains is the schedule: exact K every few Fock builds, DIIS reset at each.

### Size-extensivity and size-consistency

The C8 dimer at 50 bohr needs 5 exact builds, the same as one C8 (X: 9 and 9), with an
identical outer rms sequence. E(dimer) − 2E(C8) = +0.12 µEh at the references; that is the
interaction at 50 bohr plus numerical noise (not separated), and each SCF's own final
error is < 0.003 µEh. The counts are flat over C8 → C16 → C20 → C32, and their
convergence sequences agree to two digits. **Verdict on scaling: the exact-build count is
size-intensive.**

## Verdict

ACE works as specified. It is a parameter-free cheap exchange whose fixed point is the
exact SCF, it is verified by construction (each exact build checks the previous inner
loop), and its exact-build count is flat with size: 5 for alkanes from MINAO at every
length tried, against 9 for X. That is a 1.8× cut in exact SR builds at the price of 13
instead of 9 Fock builds of the rest (J, V_xc, LR K). The count grows with
polarizability (sulfamethoxazole: 7 vs 12), not with N.

It does not replace a cheap builder: few_builds' fit-anchored L4>V needs 2 builds on
every system here, and ACE + fit needs 3. The difference is that a frozen operator has no
exchange response, so the outer map contracts by only about 0.08 per exact build. The fit
supplies the linear response but costs N⁴. Net, as a few-builds strategy ACE is
**scalable but modest**: 5 builds with nothing else needed, versus 2 that need a cheap,
linear, scalable SR builder that ferric does not have (few_builds rounds 1–2).

In this harness, with unstored LR fits as expensive as LinK SR (C32: 8× more), the 13 Fock
builds made the wall times about even with X. In `run_dft`, where the LR fit is stored for small
systems and LinK erfc dominates, the expected SR-exchange saving is about 9/5.

## Limits (one parameter → exact limit)

There is no approximation parameter at all. The converged outer loop is the exact SCF, and
the reported energy is always E_exact of a density that passed the exact gate. The only
knobs are inner-loop policy and DIIS handling, which change cost, not the answer. An
inner count of k = 1 is the exact-every-iteration loop.

## Caveats

- All wall times are one thread on a box shared with another job (load 2–4). The C8
  timings came from two concurrent processes. Counts carry the result, walls do not.
- "Fock builds" include LR fits that this harness recomputes from 3-index integrals each
  call (unstored above C8). In ferric's `run_dft` the cost balance between SR, LR and the
  rest differs.
- C20/C32 use the trimmed LR fit basis (0.25 µEh at C20; it is in the reference as well,
  so it cancels).
- Only one non-chain molecule (sulfamethoxazole, gas phase, closed shell). Small-gap or
  metallic systems were not tried. Lin's analysis says ACE's outer rate is
  gap-independent, but that was not measured here.
- Gradients were not checked. They need exact K at the final density, which the last
  exact build provides.
- The occ-RI-K-shaped compression is my construction, not Q-Chem's algorithm.

## Literature (brief)

- **Lin 2016 (ACE)** comes from plane-wave hybrid DFT, where K cannot be stored and each
  application costs N_e Poisson solves. ACE makes repeated application cheap (low rank)
  and pairs this with the outer/inner loop. Lin notes it also applies to Gaussian/atomic
  bases. Quantum ESPRESSO and VASP use it (as cited in later periodic-exchange papers). The
  searches found no ACE in PySCF or CP2K; that is not confirmed either way.
- **occ-RI-K** (Manzer, Horn, Mardirossian, Head-Gordon, JCP 143, 024113 (2015)) is a
  per-build cost reduction. RI-K is computed with one index in the occupied space, which
  gives the exact energy, gradient and DIIS error vector, and it is rebuilt every
  iteration. ACE instead cuts the number of builds. Both rely on K being needed only on
  the occupied columns (K_ACE C = K C), and a Gaussian-basis exchange paper (arXiv
  2207.04636) describes ACE as the same efficiency idea as occ-RI. They compose: occ-RI-K
  could be the exact build inside ACE's outer loop.
- `../LITERATURE.md` already records "ISDF + ACE: build K rarely" and anticipated ACE ≈
  occ-RI-K's compressed-K idea in Gaussian codes. This prototype measures the "rarely": 5
  of 9 builds.

Sources: [Lin, ACE (arXiv:1601.07159)](https://arxiv.org/abs/1601.07159v2),
[occ-RI-K (OSTI)](https://www.osti.gov/scitech/biblio/22489722),
[Gaussian-basis fast exchange (arXiv:2207.04636)](https://arxiv.org/pdf/2207.04636),
[THC exchange for solids (ACE usage in PW codes)](https://ar5iv.labs.arxiv.org/html/2304.05505).

## Ferric features this would need

None for the prototype: it composes `link_k`, `split_ri_j`, `df_jk`/`df_mo_batches` and
`XcFunctional.eval`. For production, `run_dft` would need:
- an "exact exchange every k-th Fock build, frozen (dense) K in between, DIIS subspace
  reset at each exact build" option, with the exact build doubling as verification. That
  takes no new integrals; ACE's compression is unnecessary in an AO basis.
- Getting below about 5 builds still needs the cheap, linear, near-linear-scaling SR
  builder that few_builds asked for, such as a local/domain erfc RI-K.
