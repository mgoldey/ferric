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
