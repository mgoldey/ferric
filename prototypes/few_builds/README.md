# Few exact builds: an RSH SCF with 1–2 exact short-range exchange builds

wB97X/def2-SVP with the short-range exchange K_erfc built exactly (LinK + CSB)
and the long-range K_erf fitted is what `run_dft(rsh_sr_exchange="link",
screening="csb")` does every iteration. Earlier work attacked the cost per
exact build. This prototype attacks the NUMBER of exact builds, with two
levers measured separately:

1. **Better start**: stitch a converged short-chain density (or Fock) matrix
   onto a long chain, block by atom pair, and start the SCF there.
2. **Cheap intermediate iterations**: build most Fock matrices with a cheap
   K_erfc, either alone or as a dual-level update
   `K(D) ≈ K_exact(D_ref) + K_cheap(D − D_ref)`, with an exact build only to
   set the anchor `D_ref` and to verify the answer.

## Files

| file | what |
|---|---|
| `fb.py` | `System`: one-electron pieces, split-RI-J, fitted K_erf, `XcFunctional.eval` (ferric exposes the XC potential, so this is real wB97X, not an RSH-HF stand-in), exact K_erfc by `link_k(..., screening="csb")` (counted), cheap fitted K_erfc. ferric's MINAO guess captured through `fock_hook`. |
| `scf.py` | DIIS loop with the exact/cheap/anchored schedules and the exact verification step. |
| `stitch.py` | atom-pair block transfer between all-anti alkanes (two-carbon translation), natural-orbital purification. |
| `experiment.py` | guess × schedule grid; `python experiment.py N TEMPLATE [--cheap fit|link:THRESH] [--lr-trim]`. |
| `ferric_dm0.py` | lever 1 in ferric's own `run_dft` (dm0=). |
| `incr_cost.py` | is an incremental exact LinK build (of ΔD) already cheap? |
| `results_*.json`, `log_*.txt` | raw output of every run in the tables (`results_C8_fit.json` = C4 template, `_t6` = C6 template; C20 one file per run). |
| `.cache/` | tightly converged reference densities/Fock matrices (npz), reused as templates. |
| `run_c20.sh`, `run_c20b.sh` | the sequential C20 chain (one process at a time, ~2.3 GB peak each). |

Run with `. ./env.sh; $PY experiment.py 8 6` (1 thread everywhere).

## Method

- **Validation.** My loop on C4 from ferric's MINAO guess: 9 iterations,
  E = −158.2944032501 vs `run_dft` −158.2944030398 (10 iterations). The
  −0.21 µEh offset is the same at ferric's own converged density (−0.21 µEh),
  so it is an operator difference (split-RI-J vs ferric's DF-J/grid details),
  not convergence. Every error below is against MY loop's exact SCF converged
  to rms(ΔD) < 1e-9, so the offset cancels.
- **Convergence gate** = ferric's (`rhf.rs::scf_converged`): rms(ΔD) < 1e-6,
  max(ΔD) < 1e-5, |ΔE| < 1e-3 Eh.
- **Verification (no false convergence).** When the loop converges on an
  approximate operator, one exact build at the candidate density is made, its
  Fock diagonalized and the SAME gate re-applied. Pass → the reported energy is
  E_exact(D_final). Fail → that build becomes the anchor and the SCF goes on.
  Every exact build, including this one, is counted.
- **Cheap builder** (default): density-fitted K_erfc with def2-universal-jkfit
  (fixed-density error of E_x: 44.5 µEh at C8, 111.7 µEh at C20). Being exactly
  linear in D, the anchored update's error is the fit error on (D − D_ref) only.
  Also tried: LinK at a loose threshold (1e-6, 1e-7, 1e-8).
- **Schedules** (log letters: X exact, C cheap or anchored-cheap, A anchor build,
  V/v verification pass/fail):
  `X` exact every iteration (the baseline); `A>V` anchor at the guess; `A/k>V`
  re-anchor every k iterations; `C>V` cheap only, then verify;
  `L3>V`/`L4>V` cheap only until rms(ΔD) < 1e-3/1e-4, anchor there, verify at
  the end; `L4 noverify` same but stop on the anchored operator's own
  convergence (exact check computed as a diagnostic, NOT counted); `C noverify`
  cheap only (diagnostic as above).
- **C20**: the long-range fit uses def2-universal-jkfit trimmed to exponents ≤ 1
  (1158 functions; 0.25 µEh, `pao_df/lr_aux_scf.py`) in EVERY C20 run including
  the reference, only to make the harness fit memory and time. The SR question
  is untouched. C40 was not run (the harness' fitted pieces recompute
  3-index integrals each call; ~3× the C20 cost per build).

## Results

### Lever 1: stitched guesses

Guess quality (exact-K energy of the guess density, vs converged):

| target | template | MINAO | stitched D (natural orbitals) | stitched F (aufbau) |
|---|---|---|---|---|
| C8 | C4 | −2353 mEh | +14.4 mEh | +9704 mEh (broken) |
| C8 | C6 | −2353 mEh | +1.14 mEh | +0.145 mEh |
| C20 | C8 | −6459 mEh | +1.32 mEh | +0.034 mEh |

The template must contain every atom pair within the density/Fock range: C4
cannot supply the 3-bond C–C pairs at the shifted positions (Fock elements of
0.17 Eh left zero), which destroys the Fock stitch. From C6 up both work, and
the stitched Fock is the better guess.

Iterations to ferric's gate (exact builds every iteration):

| target | solver | MINAO | stitched D | stitched F |
|---|---|---|---|---|
| C8 (from C6) | ferric `run_dft` (dm0) | 10 | 8 | 7 |
| C8 (from C6) | my loop | 9 | 7 | 6 |
| C20 (from C8) | my loop | 9 | 6 | 6 |

Lever 1 alone: 9 → 6 exact builds (−33%), same at C8 and C20.

### Lever 2: cheap intermediate iterations (fitted K_erfc as the cheap builder)

Energy error = E_exact(final density) − E_ref, in µEh. "exact" counts every
LinK K_erfc build including the verification.

| system | guess | schedule | iterations | exact K builds | cheap builds | error µEh |
|---|---|---|---|---|---|---|
| C8 | MINAO | X (baseline) | 9 | 9 | 0 | 0.0002 |
| C8 | MINAO | C>V | 11 | 2 | 11 | 0.0000 |
| C8 | MINAO | A>V | 11 | 3 | 10 | 0.0000 |
| C8 | MINAO | A/4>V | 9 | 4 | 6 | 0.0000 |
| C8 | MINAO | A/3>V | 9 | 4 | 6 | 0.0000 |
| C8 | MINAO | **L3>V / L4>V** | 9 | **2** | 8 | 0.0000 |
| C8 | MINAO | L4 noverify | 9 | **1** | 8 | 0.0001 (diag: gate passes) |
| C8 | MINAO | C noverify | 9 | 0 (+1 to score) | 9 | 44.5 loop / 0.0005 rescored; gate FAILS |
| C8 | stitch D (C6) | X | 7 | 7 | 0 | 0.0001 |
| C8 | stitch D (C6) | A>V / L3>V / L4>V | 7 | 2 | 6 | 0.0000 |
| C8 | stitch D (C6) | L4 noverify | 7 | 1 | 6 | 0.0002 (diag: gate passes) |
| C8 | stitch F (C6) | X | 6 | 6 | 0 | 0.0001 |
| C8 | stitch F (C6) | **A>V / L4>V** | 6 | **2** | 5 | 0.0000 |
| C8 | stitch F (C6) | L4 noverify | 6 | 1 | 5 | 0.0007 (diag: gate passes) |
| C8 | stitch F (C6) | C noverify | 6 | 0 (+1 to score) | 6 | 0.0005 rescored; gate FAILS |
| C20 | MINAO | X (baseline) | 9 | 9 | 0 | 0.0003 |
| C20 | MINAO | **L4>V** | 9 | **2** | 8 | 0.0000 |
| C20 | stitch F (C8) | X | 6 | 6 | 0 | 0.0000 |
| C20 | stitch F (C8) | **L4>V** | 6 | **2** | 6 | 0.0000 |
| C20 | MINAO | C noverify | 9 | 0 (+1 to score) | 9 | 111.7 loop / 0.0013 rescored; gate FAILS |
| C20 | stitch F (C8) | C noverify | 6 | 0 (+1 to score) | 6 | 111.7 loop / 0.0013 rescored; gate FAILS |

(C4, MINAO: `C>V` needs ONE exact build — the cheap-converged density already
passes the exact gate, 0.0003 µEh.)

What the rows say:

- **Two exact builds are enough, at no iteration cost and no measurable energy
  error** (≤ 0.0001 µEh, C8 and C20): converge on the fitted K_erfc until
  rms(ΔD) < 1e-4 (or 1e-3), make ONE exact build there as the anchor, finish
  with `K_exact(D_ref) + K_fit(D − D_ref)`, verify with a second exact build.
  The verification passed first time in every L-schedule run. The iteration
  count equals the all-exact loop's.
- **Where the anchor goes matters.** Anchoring at the MINAO guess (`A>V`) costs
  a failed verification and +2 iterations (3 exact builds): D − D_ref stays
  large, so the fit error on it stays above the density gate. Periodic
  re-anchoring (`A/3`, `A/4`) spends 4 builds for nothing. Anchoring at a
  stitched guess is as good as a late anchor (the guess is already close).
- **Converging on the cheap operator alone and verifying (`C>V`) usually
  fails the first verification by a hair** (C8: the fit-error-shifted density
  is ~1e-6 rms off) and needs 2 more iterations: 2 exact builds and +2
  iterations, worse than L4>V.
- **One exact build is possible but unverified.** `L4 noverify` stops on the
  anchored operator: 1 exact build, error ≤ 0.0007 µEh, and the uncounted
  diagnostic shows the density also passes the exact gate. Without the second
  build you cannot know that, so it is a measured observation, not a
  procedure. `C noverify` + one exact energy evaluation gives the energy to
  0.0005 µEh (variational: the error is second order in the density error)
  but the density does not meet ferric's gate (max(ΔD) fails).
- **Combined**: stitched Fock guess + L4>V = 6 iterations and 2 exact builds,
  vs 9 and 9 from MINAO (C20).

### The cheap builder must be smooth, not just accurate

| cheap K_erfc | C8 E_x error at D_ref | cost vs exact (C8) | L4>V iterations / exact |
|---|---|---|---|
| fit, def2-universal-jkfit | 44.5 µEh | 0.13 s occ-factor, 0.7 s k(D) / 5.9 s | 9 / 2 |
| LinK thresh 1e-8 | 0.0 µEh | 0.67 | 9 / 2 |
| LinK thresh 1e-7 | −0.1 µEh | 0.44 | 11 / 3 |
| LinK thresh 1e-6 | −0.4 µEh | — | 43 / 11 (never settles) |

Loose LinK is 100× more ACCURATE in energy than the fit but much worse as a
cheap builder: its density-dependent screening is not linear and drops
elements of ΔD at the 1e-6 level, so the anchored SCF wanders at the density
gate and re-anchors over and over. The fit has a large but SMOOTH, LINEAR error
which the anchor removes. LinK at 1e-8 behaves but saves only 1.5×.

Incremental exact LinK (building ΔD between iterations) is not cheap either:
at C8 the last iterations' ΔD (max 2e-5) still need 56% of a full build's
quartets (`incr_cost.py`), so the count of exact builds is the right cost
measure.

### Time estimate

Measured single-thread costs per build (shared, loaded box; my harness):

| | C8 | C20 |
|---|---|---|
| exact K_erfc, LinK + CSB, 1e-12 | 5.9–6.2 s | 26–50 s (load dependent) |
| fitted K_erfc, occ factor from a stored tensor | 0.13 s (measured) | ~4.5 s (scaled by naux·nao²·nocc; NOT measured: the tensor is 4.3 GB) |
| everything else per Fock (J, K_erf, V_xc) | ~1.5 s | ~22 s in this harness |

SR exchange time per SCF ≈ n_exact × t_exact + n_cheap × t_cheap; the rest is
(Fock builds incl. verification) × the per-Fock remainder:

| system | route | SR exchange time | whole SCF (incl. J/K_erf/XC) |
|---|---|---|---|
| C8 | MINAO, X | 9 × 6.0 = 54 s | ≈ 68 s |
| C8 | MINAO, L4>V | 2 × 6.0 + 8 × 0.13 = 13 s (4.1×) | ≈ 28 s (2.4×) |
| C8 | stitch F, L4>V | 2 × 6.0 + 5 × 0.13 = 12.7 s | ≈ 23 s (2.9×) |
| C20 | MINAO, X | 9 × 30 = 270 s | ≈ 470 s |
| C20 | MINAO, L4>V | 2 × 30 + 9 × 4.5 = 100 s (2.7×) | ≈ 320 s (1.5×) |
| C20 | stitch F, L4>V | 2 × 30 + 7 × 4.5 = 92 s (2.9×) | ≈ 245 s (1.9×) |

## Verdict: promising, with one scaling wall

The NUMBER of exact SR exchange builds drops from 9–10 to 2 with no extra
iterations and no measurable energy error (< 0.001 µEh) at C8 and C20, and
the schedule is simple and verified (late anchor + exact check). Lever 2 is
the big one; lever 1 (stitched Fock guess) cuts the remaining iterations by a
third and helps both arms.

**Strongest caveat: the cheap builder used here does not scale.** A dense
fitted K_erfc costs ∝ naux·nao²·nocc (N⁴) and needs a naux·nao² tensor
(4.3 GB at C20, the same wall as the Coulomb fit), while LinK + CSB for the
short-range kernel is near linear. The ratio is ~45× at C8, ~7× (estimated)
at C20 and reaches 1 somewhere around C40 in def2-SVP. Past that the build
count saving is real but there is no cheap builder to spend it on. The loose-LinK
alternative is too noisy (above). Also: the C20 cheap-builder cost is an
estimate, not a measurement, and all timings come from a loaded shared box.

## Ferric features this needs

- A cheap, LINEAR, near-linear-scaling short-range exchange builder:
  `cosx_k` for `erfc` (today Coulomb only), or a local-domain RI-K for erfc
  (`df_mo_domain` exists for transforms but there is no stored/sparse erfc
  RI-K builder), or LinK with a density-independent (Schwarz × CSB only)
  screening option so a loose threshold stays linear in D.
- Inside `run_dft`: a dual-level SR exchange (`K_exact(D_ref) + K_cheap(D −
  D_ref)` with a late anchor and an exact verification pass), plus a `dm0`
  builder for fragment stitching. Neither needs new integrals.

## Not tested

- C40 and beyond (harness cost; the fitted pieces recompute integrals).
- Non-alkane systems: water clusters, conjugated/metallic systems with small
  gaps, where the fit error moves the density more and verification may fail
  more often; branched molecules where the translation stitch does not apply
  (needs a fragment/MIM-style guess).
- A cheap builder that is both smooth and scalable (none available, above).
- Coupling the stitched guess with ferric's DIIS internals (only `dm0`).
- Gradients: they need the exact K_erfc at the final density, which the
  verification build already provides, but this was not checked.

## Next experiment

Make the cheap builder scalable and keep it linear: a COSX K_erfc (or local
RI-K erfc) as the cheap level in the L4>V schedule on C40/C64 and a water
cluster, counting exact builds and verification failures. If COSX-erfc's
noise behaves like the fit (smooth, linear) and not like loose LinK, the
2-exact-build SCF carries to large systems.

## Round 2 (2026-12-16): COSX K_erfc as the cheap builder

The verdict above asked for a cheap builder that is LINEAR in D (the fit) and
near-linear in cost (LinK). ferric's COSX was Coulomb-only, so a feature branch
added the attenuated kernels: `AoIntegrals.cosx_k(D, operator="erfc",
omega=0.3, grid=..., overlap_fit=...)` (branch `feat/cosx-range-separated`:
md3c1e Boys-argument scaling for erf/erfc point charges, plus an
erfc-attenuated COSX pair bound). This section puts that into the L4>V
schedule unchanged.

### Files (round 2)

| file | what |
|---|---|
| `env_cosx.sh` | `env.sh` with the feature-branch wheel (`scratchpad/fer_cosx2`). |
| `scf.py` `CheapK(kind="cosx", grid, fit, direct)` | COSX erfc as the cheap level. `direct=False` (used everywhere below) builds the anchored increment as `K(D) - K(D_ref)` with `K(D_ref)` cached per anchor; `direct=True` as `K(D - D_ref)`. |
| `experiment.py --cheap cosx:R,A[,PRUNE][:nofit][:direct]` | as before; `log_C8_cosx_g{0,1,1b,2}.txt`, `log_C20_cosx_*.txt` |
| `cosx_cost.py` | per-build wall time (one process, back to back), fixed-density error and linearity of COSX erfc vs LinK erfc; `cost_C*.json`, `log_cost2_C*.txt` (`log_cost_C*.txt`: the first wheel, Coulomb pair bound) |
| `cosx_work.py` | load-independent work counts: LinK quartets, COSX kept (shell pair x point) and primitive-pair x point counts from `FERRIC_TIMING`; `work.jsonl`, `log_work_chain*.txt` |
| `probe40.py` | memory/time of one C40 Fock build in this harness (`log_probe40.txt`) |

Grids: g0 = (20, 50) flat, g1 = (25, 110) flat, g2 = (35, 194) sgx-pruned
(ferric's default COSX SCF grid), g3 = (50, 302) sgx. Overlap fit on.
Everything single-threaded; the box was shared with 2-5 other processes
(load 2-7 on 4 cores), so wall times are only compared within one process
run, back to back, and the work counts carry the scaling.

### Is COSX erfc linear enough? Yes, in the cached-difference form

Fixed-density energy error `-c_sr/4 tr(D (K_cosx - K_exact))` (c_sr = 0.1576),
µEh, at the converged density (C40: the C20 Fock stitched on, aufbau):

| grid | C8 | C20 | C40 | fit (round 1) |
|---|---|---|---|---|
| g0 (20, 50) | -894.9 | | | |
| g1 (25, 110) | 39.6 | 72.5 | 127.3 | C8 44.5, C20 111.7 |
| g2 (35, 194, sgx) | 20.1 | 59.0 | 123.7 | |
| g3 (50, 302, sgx) | -15.9 | | | |

The error is extensive (about 3 µEh per carbon on g1/g2). That matters only
as the cheap level's error on `D - D_ref`.

Linearity at fixed density: a late-SCF-sized symmetric `delta` (rms 1e-5,
shaped like the guess error; max|K_exact(delta)| = 7e-5 at C8, 1.1e-4 at C20)
and the increment built both ways, max abs error vs `K_exact(delta)`:

| | g1 diff form | g1 direct | g2 diff form | g2 direct |
|---|---|---|---|---|
| C8 | 2.6e-8 | 1.1e-6 | 1.8e-8 | 1.5e-6 |
| C20 | 4.1e-8 | 7.5e-7 | 2.7e-8 | 1.1e-6 |

COSX is linear in D except for its density-driven screen (`bound x max|D X|
>= 1e-7`) and the sparse `|D|` mask. Building `K(delta)` directly lets the
screen drop at the 1e-6 level, which is the loose-LinK failure. Building
`K(D) - K(D_ref)` with both at full density makes the two screens nearly the
same and leaves only the grid error on delta (2-4e-8, smooth). Every SCF row
below uses the difference form. It costs one full COSX build per iteration,
the same count as the direct form.

### SCF: 2 exact builds, like the fit; the grid error sets the iteration count

Same harness, gate and verification as round 1. Error vs the cached tight
exact SCF; "exact" counts every LinK build, verification included.

| system | guess | cheap | schedule | iterations | exact | cheap builds | error µEh |
|---|---|---|---|---|---|---|---|
| C8 | MINAO | — | X | 9 | 9 | 0 | 0.0002 |
| C8 | MINAO | COSX g0 | L4>V | 10 | 2 | 10 | 0.0000 |
| C8 | MINAO | COSX g1 | **L4>V** | **9** | **2** | 9 | 0.0000 |
| C8 | MINAO | COSX g2 | **L4>V** | **9** | **2** | 9 | 0.0000 |
| C8 | MINAO | COSX g0 | C>V | 13 | 2 | 14 | 0.0000 |
| C8 | MINAO | COSX g1 | C>V | 12 | 2 | 13 | 0.0000 |
| C8 | MINAO | COSX g2 | C>V | 11 | 2 | 12 | 0.0000 |
| C8 | MINAO | COSX g1 | L4 noverify | 9 | 1 | 9 | -0.0105 loop / 0.0000 exact at final (gate passes) |
| C8 | MINAO | COSX g2 | L4 noverify | 9 | 1 | 9 | 0.0010 loop / 0.0000 (gate passes) |
| C8 | MINAO | COSX g0 / g1 / g2 | C noverify | 9 | 0 (+1 to score) | 9 | -895.4 / 39.6 / 20.1 loop; 3.34 / 0.0395 / 0.0034 rescored; gate FAILS |
| C8 | stitch F (C6) | — | X | 6 | 6 | 0 | 0.0001 |
| C8 | stitch F (C6) | COSX g0 | L4>V | 8 | 2 | 8 | 0.0000 |
| C8 | stitch F (C6) | COSX g1 / g2 | **L4>V** | **6** | **2** | 6 | 0.0000 |
| C8 | stitch F (C6) | COSX g0 / g1 / g2 | C>V | 10 / 9 / 8 | 2 | 11 / 10 / 9 | 0.0000 |
| C8 | stitch F (C6) | COSX g1 / g2 | L4 noverify | 6 | 1 | 6 | 0.0000 exact at final (gate passes) |
| C20 | MINAO | COSX g1 | **L4>V** | **9** | **2** | 9 | 0.0000 |
| C20 | stitch F (C8) | COSX g1 | **L4>V** | **6** | **2** | 6 | 0.0000 |
| C20 | MINAO | COSX g2 | **L4>V** | **9** | **2** | 9 | 0.0000 |
| C20 | MINAO | COSX g0 | L4>V | 10 | 2 | 10 | 0.0000 |

Mean per-build wall time inside these SCF runs (exact LinK erfc / COSX erfc;
loaded box, so the ratio is the useful number): C8 g0 6.3 / 9.1 s, g1
6.9-8.0 / 22.6-30.6 s, g2 13.3 / 55 s; C20 stitched g1 36.1 / 76.4 s, g2
40.0 / 113.0 s, g0 34.0 / 35.2 s.

(`log_C8_cosx_g1.txt` ran on the first wheel, whose erfc screen used the
Coulomb pair bound. `log_C8_cosx_g1b.txt` repeats its MINAO L4>V and C>V rows
on the final wheel with identical results.)

What the rows say:

- **The hypothesis holds: COSX behaves like the fit, not like loose LinK.**
  L4>V needs 2 exact builds and passes verification first time, with
  iteration counts equal to the all-exact loop (9 MINAO, 6 stitched) on g1 and
  g2. Nothing wanders, unlike LinK at 1e-6 or 1e-7.
- **The cheap level's error costs iterations, not exact builds.** On g0
  (-895 µEh fixed-density error at C8, 20x g1) L4>V takes +1 iteration from
  MINAO (C8 and C20) and +2 from the stitched guess (C8), and C>V takes +1 per grid step coarser
  (11/12/13 for g2/g1/g0). The exact-build count stays at 2 everywhere.
- `C noverify` + one exact energy is variational as before (g2: 0.0034 µEh)
  but the density fails ferric's gate (max dD), so the verify build is needed.

### Cost: COSX erfc is NOT cheaper than exact LinK erfc

Per-build wall time, one thread, COSX and LinK back to back in one process
(LinK = `link_k(erfc, csb, 1e-12)`, the exact builder; COSX = `cosx_k(erfc)`
with the fit, default screen, final wheel). C8/C20: the converged density.
C40: the C20 Fock stitched on, aufbau.

| | LinK erfc | COSX g0 | COSX g1 | COSX g2 | COSX/LinK g0 | g1 | g2 |
|---|---|---|---|---|---|---|---|
| C8 (nao 202) | 9.8 / 15.8 / 11.0 s | 12.2 s | 44.1 s | 60.7 s | 1.25 | 2.8 | 5.5 |
| C20 (nao 490) | 53.5 / 67.2 / 96.3 s | 49.0 s | 148.0 s | 212.1 s | 0.92 | 2.2 | 2.2 |
| C40 (nao 970) | 133.6 / 170.3 s | 125.9 s | 310.4 s | 423.0 s | 0.94 | 1.8 | 2.5 |

(Each LinK time is from the same process as the COSX column it is divided
into. The spread of the LinK column is the load.)

Load-independent work, and the scaling exponents against nao:

| | LinK quartets | COSX g1 pairs/point | COSX g1 pair x points | COSX g0 pair x points |
|---|---|---|---|---|
| C8 | 7.85e6 | 2516 | 1.80e8 | 7.60e7 |
| C20 | 4.00e7 | 3573 | 6.09e8 | 2.77e8 |
| C40 | 9.40e7 | 3945 | 1.32e9 | 6.13e8 |
| exponent C8→C20 | 1.84 | | 1.38 | 1.46 |
| exponent C20→C40 | **1.25** | | **1.14** | **1.16** |

Wall-time exponents (same-process pairs, g0): LinK 1.92 → 1.34, COSX 1.57 →
1.38. COSX's kernel is 95-97% of its time (`FERRIC_TIMING`), so pair x point
counts track its cost.

- **Both builders are already near-linear at C20-C40 and COSX gains only
  ~0.1 in the exponent.** The COSX/LinK work ratio flattens (g1: 22.9 →
  15.2 → 14.1 work units per quartet) and the wall-time ratio falls ~7-20%
  per doubling. On g1 a crossover would need roughly 6x C40, far beyond
  anything else in this harness. g0 breaks even now, but costs 1-2 extra
  iterations.
- **SR exchange time per SCF (exact-build equivalents, C20 MINAO):** all-exact
  X = 9. L4>V with COSX = 2 + 9 x 2.2 = 21.8 (g1), or 2 + 10 x 0.92 = 11.2 (g0).
  With the fit (round 1 estimate) it was 2 + 9 x 0.15 = 3.4. **COSX makes the
  dual-level SCF slower than building K_erfc exactly every iteration.**
- Why: the erfc kernel (ω = 0.3) already makes LinK + CSB cheap (C40: 9.4e7
  quartets, 2.4e6 per carbon). COSX pays per grid point for every shell pair whose
  bound times `|D X|` passes 1e-7: about 2500-5000 pairs per point at 1000-2750
  points per atom, each costing an MD 3c1e evaluation (two Boys evaluations
  for erfc). Short range helps LinK's quartet count more than COSX's
  per-point pair count.
- The erfc-attenuated pair bound (feature branch, second commit) cut COSX
  pairs per point by 11% at C8 and 31% at C20 (Coulomb bound: 2836 → 2516 and
  5175 → 3573) at unchanged K (screened vs unscreened 2e-11). It is needed but
  not enough.
- Density matters for LinK's cost: on the MINAO guess LinK erfc at C40 computed
  5.5e6 quartets (23 s) against 9.4e7 on the stitched converged-like density.
  Timing a builder on a guess density flatters LinK.

### C40

The per-build costs above include C40. The C40 SCF was not run. This
harness needs 2.86 GB at setup (split-RI-J, XC functional, trimmed LR basis)
and was still in its first Fock build after more than 8 min at 2.99 GB RSS
(`log_probe40.txt`, the LR fit recomputes 3-index integrals each call). A
reference plus one L4>V run would take ~5-6 h above the 3 GB budget, and the
cost table already decides the question. The L4>V behaviour (2 exact builds)
held unchanged from C8 to C20 for both the fit and COSX.

### Verdict (round 2): linear yes, cheap no; COSX erfc is refuted as the cheap builder

COSX erfc confirms the linearity hypothesis. In the cached-difference form it
is a smooth, linear cheap level: 2 exact builds, iteration counts equal to the
all-exact loop on g1/g2, and < 0.001 µEh error at C8 and C20. Its grid error
shows up only as extra iterations on a too-coarse grid. It is not cheap.
Against exact LinK + CSB erfc it costs 1.8-2.8x per build on the coarsest
grid that keeps the iteration count (g1), and ~1x on one that costs 1-2
iterations (g0), from C8 to C40. Both scale as N^1.1-1.3 at C20-C40, so the
gap does not close in any useful size range. The few-builds schedule with COSX
does more SR work than exact-every-iteration.

The round-1 caveat therefore stands, with one candidate removed: the
dual-level schedule needs a cheap builder at least ~5x cheaper than exact
LinK erfc, linear in D, and near-linear in cost. Remaining candidates:

- **LinK with a density-INDEPENDENT screen** (Schwarz x CSB only, no
  `|D|` factor) at a loose threshold. It is linear in D by construction, and
  Its saving at 1e-7 to 1e-8 over 1e-12 has not been measured without the
  density factor, and is probably well short of 5x.
- **A local (domain) RI-K for erfc**: the round-1 fit was 0.15x LinK at C20
  but N⁴ globally. A domain-restricted erfc fit (pair domains bounded by the
  erfc range) keeps the fit's smoothness at bounded cost. This is the most
  promising candidate.
- Or stop at C20-size systems with the dense fit, where round 1's 2.7x on
  the SR exchange is real.

### Not tested (round 2)

- C40 SCF iterations/error (memory/time, above). C>V and the noverify schedules
  were not run at C20.
- 3D systems (water clusters), where COSX's per-point pair count grows
  faster than a chain's and LinK's SR advantage is larger. That would not
  help COSX.
- Multi-threaded builds: the COSX/LinK ratio was measured on one thread only.
- COSX with a looser density screen (1e-6) as the cheap level: cheaper, but
  the screen is exactly what makes the direct form nonlinear. The
  difference form might tolerate it. Not measured.
