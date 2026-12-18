# Fewer exact long-range exchange builds in the wB97X route

The wB97X/def2-SVP route of `../grid_scf/rsh_route.py` spends most of each Fock build on exact
erf LinK LR exchange (38/130/242 s of 63/193/366 s at C32/C64/C96). Three attempts to make one
LR build asymptotically cheaper failed (pari_lr, sep_kernel, dm_decay), and dm_decay showed the
density's reach saturates, so LinK LR K is already asymptotically linear. This prototype cuts the
NUMBER of exact LR builds per SCF instead, alone and together with the SR ACE schedule of `../ace`.

**Result.** The anchored dual level
`K_LR(D) ≈ K_LR,exact(D_r) + K_c(D) − K_c(D_r)` needs **2 exact LR builds per SCF instead of 8–9,
at C8, C32, C64 and in a C8 dimer at 50 bohr alike**, for one extra iteration. The final energy
equals the all-exact SCF to the 1e-6 density gate's floor (≤ 0.0012 µEh total, ≤ 0.00005 µEh per
heavy atom). The cheap level K_c can be very crude: an ω-derived fit basis with one or two shells
per l removed (fixed-density LR exchange error 0.07–14 mEh) works as well as the accurate one. Only
its response matters, the anchor removes its error. Combined with SR ACE (k = 3, DIIS reset), the
SCF needs **5 exact SR + 2 exact LR builds instead of 8 + 8**. ACE alone on the LR part does NOT
help (9 LR builds instead of 8): c_lr = 1 makes the frozen-out LR response too large.

Wall time per SCF: C32 656 → 386 s (LR anchored, stored fit) → 348 s (+ SR ACE), 1.9×; C64 1904 →
1256 → 1109 s, 1.7× (streamed fit: the stored one does not fit in memory at C64).

**Follow-up: COSX erf as the cheap level (ferric main, PR #794).** A crude seminumerical erf
exchange on a (10, 26) grid, applied DIRECTLY to the unit-scaled difference density, also gives
**2 exact LR builds at C8, C32, C64 and in the dimer**, costs 0.12–0.16 of an exact LinK build at
C32–C96, needs no stored tensor (RSS unchanged), and grows like LinK (N^1.4–1.5), so the ratio
stays flat with size instead of rising like the global fit's. Walls: C32 656 → 382 s (1.7×), C64
1904 → 1012 s (**1.9×**), with SR ACE C32 325 s (2.0×). The usual difference form
K_c(D) − K_c(D_r) FAILS with COSX (5–6 LR builds, 26 iterations): COSX screens on |D|, and that
screening adds ~2e-7 of non-linear noise to K that stalls the SCF at the max|ΔD| gate. See
"COSX erf as the cheap level" below.

## Method

Same Fock matrix, conventions, guess (STO-3G RHF projected to def2-SVP) and DIIS (commutator,
8 vectors) as rsh_route, which this harness imports (`few_lr.py: Engine(Route)`). Two exchange
schedules run independently:

| part | schedule | what is built each Fock build |
|---|---|---|
| LR K | `exact` | `link_k(D, "erf", 0.3, screening="csb")` (the reference) |
| | `ace` k | exact LR K at D_n compressed, `K_ACE = W M⁻¹ Wᵀ` (W = K C_n, M = C_nᵀ W), frozen for k Fock builds or until the gate passes |
| | `anch` L | cheap K_c(D) alone until rms(ΔD) < L; then ONE exact LR build there is the anchor D_r, and `K_ex(D_r) + K_c(D) − K_c(D_r)` to the end |
| SR K (+ SR J) | `exact` | fused erfc pass `jk(D, "erfc", 0.3, screening="csb")` |
| | `ace` k | SR K: ACE as above. The fused pass is skipped, so SR J comes from an anchored split-RI-J: `J^SR(D_s) + J_RI(D) − J_RI(D_s) − (M(D) − M(D_s))` (J_RI Coulomb with def2-universal-jkfit, M the grid's LR part), exact at D = D_s |

- **Verification** (as in few_builds/ace): when the gate passes (rms ΔD < 1e-6, max < 1e-5,
  |ΔE| < 1e-3, ferric's) on a Fock matrix with ANY approximated part, the next build is fully
  exact at the SAME density (one SR + one LR build, counted); aufbau(F_exact) is gated again. Pass →
  E_exact(D) is reported. Fail → every anchor/ACE operator is rebuilt from that build. So every
  reported energy is an exact-Fock energy of a density that passed the exact gate.
- **DIIS** is reset whenever an operator changes (anchor set, ACE rebuilt, verification).
- **Cheap levels** K_c (all exactly linear in D, built from C with D = 2CCᵀ):
  `dfk:e` = `df_jk(aux, "erf").k_occ` (stored tensor), `dfmo:e` = the same fit streamed by
  `df_mo_batches` (recomputes the 3-index integrals every call, memory-bounded), with
  aux = pari_lr's `omega_basis(extra=e)`: e = 0 is lr_grid's ω basis (C s4p3d2f1, H s2p1),
  e = 1 its "ω+1", e = −1 C s3p2d1 / H s1, e = −2 C s2p1 / H s1, e = −3 one s per atom.
  `mask:R:t` (`mask_cost.py`) = LinK erf of D truncated to atom pairs within R bohr.
- **Reference**: the all-exact loop continued to rms ΔD < 1e-9 (`--tight 1e-9`); its first gate
  pass is the baseline X. Error = E_final − E_ref.
- 2 rayon threads, 1 BLAS thread, `ulimit -v 12000000`, one job at a time on an otherwise idle box
  (load ~2). Walls are whole SCFs from the guess (set-up excluded: 0.4/7/35 s at C8/C32/C64).

## Files

| file | what |
|---|---|
| `few_lr.py` | harness: `Engine` (counted builders), `run()` (the schedules), CLI |
| `bench.py` | per-call cost of each piece at the guess density, plus each cheap level's fixed-density E_x error (`bench.jsonl`, `log_bench_C64.txt`) |
| `mask_cost.py` | masked-density LinK cost/error (`mask_cost.jsonl`) |
| `summarize.py` | the tables below from `results_*.jsonl` |
| `batch*.sh`, `chain*.sh`, `env.sh` | how the runs were launched |
| `results_{C8,dimerC8,C32,C64}.jsonl`, `log_*.txt` | raw rows (per-iteration logs inside each row) |

Log tags per Fock build: S/s exact/frozen SR, L exact LR, l frozen LR (ACE), c cheap LR alone,
a anchored LR.

## Results

### Build counts and errors

"Fock" counts every Fock build including the verification. Error in µEh vs the 1e-9 reference.

| system | schedule | Fock | exact SR | exact LR | cheap LR | error µEh | per heavy atom |
|---|---|---|---|---|---|---|---|
| C8 (nao 202) | X | 8 | 8 | 8 | 0 | +0.0003 | +0.00003 |
| | LR ACE k3 | 24 | 24 | 9 | 0 | +0.0002 | +0.00003 |
| | LR ACE, inner to the gate | 34 | 34 | 9 | 0 | +0.0002 | +0.00003 |
| | **LR anch dfk:0** (ω basis) | 9 | 9 | **2** | 9 | +0.0002 | +0.00002 |
| | LR anch dfk:1 / dfk:−1 / dfmo:−1 | 9 | 9 | **2** | 9 | +0.0002 | +0.00003 |
| | LR anch dfk:−2 | 10 | 10 | **2** | 10 | +0.0001 | +0.00002 |
| | LR anch dfk:−3 (1 s per atom) | 13 | 13 | 3 | 13 | +0.0002 | +0.00002 |
| | LR anch dfk:0, L = 1e-3 / 1e-2 | 9 | 9 | 2 | 9 | +0.0003 | +0.00004 |
| | SR ACE k3 + LR exact | 12 | 5 | 12 | 0 | +0.0003 | +0.00004 |
| | **SR ACE k3 + LR anch dfk:0 / dfk:−2** | 13 | **5** | **2** | 13 | +0.0002 / +0.0004 | +0.00002 / +0.00005 |
| | SR ACE k3 + LR ACE k3 | 23 | 9 | 9 | 0 | +0.0002 | +0.00002 |
| C8 dimer, 50 bohr (nao 404) | X | 8 | 8 | 8 | 0 | +0.0005 | +0.00003 |
| | LR anch dfk:−1 / dfk:−2 | 9 / 10 | 9 / 10 | **2** | 9 / 10 | +0.0004 / +0.0002 | +0.00003 / +0.00002 |
| | SR ACE k3 + LR exact | 12 | 5 | 12 | 0 | +0.0006 | +0.00004 |
| | SR ACE k3 + LR anch dfk:−1 / dfk:−2 | 13 | **5** | **2** | 13 | +0.0003 / +0.0009 | +0.00002 / +0.00005 |
| | LR ACE k3 | 24 | 24 | 9 | 0 | +0.0005 | +0.00003 |
| C32 (nao 778) | X | 8 | 8 | 8 | 0 | +0.0008 | +0.00003 |
| | LR anch dfk:−1 / dfk:−2 | 9 / 10 | 9 / 10 | **2** | 9 / 10 | +0.0006 / +0.0002 | +0.00002 / +0.00001 |
| | SR ACE k3 + LR exact | 12 | 5 | 12 | 0 | +0.0011 | +0.00003 |
| | SR ACE k3 + LR anch dfk:−1 / dfk:−2 | 13 | **5** | **2** | 13 | +0.0006 / +0.0012 | +0.00002 / +0.00004 |
| | LR ACE k3 | 24 | 24 | 9 | 0 | +0.0009 | +0.00003 |
| C64 (nao 1546) | X | 9 | 9 | 9 | 0 | +0.0000 | +0.00000 |
| | LR anch dfmo:−2 | 10 | 10 | **2** | 10 | +0.0004 | +0.00001 |
| | **SR ACE k3 + LR anch dfmo:−2** | 13 | **5** | **2** | 13 | +0.0014 | +0.00002 |
| | SR ACE k3 + LR exact | killed by a session restart after 2 iterations; not rerun (slower than X at C32) | | | | | |

- **2 exact LR builds, flat C8 → C32 → C64 and in the dimer** (the dimer needs exactly what one C8
  needs, with the same per-iteration rms sequence): one anchor, one verification. The verification
  passed first time in every anchored run.
- **The cheap level's accuracy barely matters.** Its fixed-density LR exchange error ranges from
  0.1 µEh (ω basis) through 66–178 µEh (ω−1) to 2.5–14 mEh (ω−2), and all give 2 builds, ω−2 at the
  cost of +1 iteration. Only one s per atom (ω−3) loses: 3 builds, 13 iterations. What the cheap
  level must supply is the LR exchange RESPONSE (it is exactly linear, so its error on D − D_r is
  smooth and the anchor removes the rest). The anchor point is not sensitive either: L = 1e-2,
  1e-3, 1e-4 all give 2.
- **ACE on LR fails, as in `../ace`**: frozen LR exchange has no response, c_lr = 1 makes that
  response large, and the outer map contracts only ~0.3 per exact build (rms at the exact builds
  C32: 7.7e-4, 1.9e-4, 5.1e-5, 1.5e-5, 4.2e-6, 1.4e-6, 4.6e-7), 9 LR builds against 8, and 3× the
  SR passes. ACE on SR (c_sr = 0.157) contracts ~0.05–0.08 per build, giving 5 SR builds at every
  size, as in `../ace`.
- **Both rarely**: SR ACE + LR anchored needs 5 SR and 2 LR exact builds, flat with size, for
  13 Fock builds instead of 8. SR ACE + LR ACE needs 9 + 9.

### Wall time per SCF (s, whole SCF from the guess; idle box, 2 threads)

| system | schedule | wall | exact SR | exact LR | cheap LR | RI-J | rest (grid, XC, diag) |
|---|---|---|---|---|---|---|---|
| C8 | X | 39 | 21 | 16 | 0 | 0 | 2 |
| | LR anch dfk:−1 | 33 (1.2×) | 25 | 5 | 0.1 | 0 | 3 |
| | SR ACE + LR anch dfk:0 | 25 (1.6×) | 12 | 4 | 0.3 | 4 | 5 |
| C32 | X | 656 | 252 | 390 | 0 | 0 | 14 |
| | LR anch dfk:−2 | 386 (1.7×) | 273 | 89 | 7 | 0 | 17 |
| | SR ACE + LR anch dfk:−2 | **348 (1.9×)** | 159 | 104 | 10 | 50 | 25 |
| | SR ACE + LR exact | 779 (0.84×) | 149 | 566 | 0 | 43 | 21 |
| C64 | X | 1904 | 635 | 1213 | 0 | 0 | 56 |
| | LR anch dfmo:−2 (streamed) | 1256 (1.5×) | 675 | 241 | 280 | 0 | 59 |
| | SR ACE + LR anch dfmo:−2 | **1109 (1.7×)** | 324 | 237 | 344 | 128 | 74 |

Per-call costs at the guess density (`bench.jsonl`, `log_bench_C64.txt`):

| | C8 | C32 | C64 |
|---|---|---|---|
| exact SR J+K (fused erfc, csb) | 2.8 s | 35.3 s | 71.2 s |
| exact LR K (erf LinK, csb) | 2.4 s | 49.3 s | 142.7 s |
| split-RI-J (jkfit) | 0.35 s | 3.1 s | 11.1 s |
| cheap dfk:−1 (stored; set-up) | 0.009 s (0.14) | 1.5 s (8.6) | does not fit |
| cheap dfk:−2 (stored; set-up) | 0.005 s (0.05) | 0.8 s (3.4) | does not fit (4.3 GB tensor, RSS already 7 GB) |
| cheap dfmo:−1 (streamed) | 0.12 s | 10.5 s | – |
| cheap dfmo:−2 (streamed) | 0.05 s | 4.0 s | 29.8 s |
| fixed-density E_x error dfk/dfmo −1 / −2 | 66 / 2489 µEh | 178 / 7329 µEh | – / 13784 µEh |

- At C32 the LR exchange time per SCF falls from 390 s to ~100 s; the SR erfc pass is then the
  largest piece, and SR ACE halves it (252 → 159 s) at the price of 13 split-RI-J builds (50 s) and
  13 Fock builds of everything else.
- SR ACE with LR exact is SLOWER (779 vs 656 s at C32): it adds 4 Fock builds, each of which pays a
  full exact LR build. SR ACE only pays once the LR part is cheap.
- **The cheap level is the wall at scale.** Every cheap level ferric offers is a global fit:
  `k_occ` is two naux·nao²·nocc stages (N⁴), the stored tensor is naux·nao²/2 (N³; 4.3 GB at C64
  with the 450-function ω−2 basis, and ~3× that transiently at set-up). The streamed `df_mo`
  variant is memory-bounded but recomputes the 3-index integrals every call: 30 s at C64 against
  143 s for exact LinK (4.8×), and N^2.9 from C32 to C64. Extrapolated (N^2.9 against LinK's
  ~N^1.5), one streamed cheap call costs as much as one exact LinK build near C200.
- A linear cheap level is not available: LinK of a distance-masked density (`mask_cost.py`, C16,
  1 thread) is still 54% of a full build at R = 10 bohr (−17 µEh) and 36% at R = 6 (35 mEh off),
  because at these sizes LinK's work is dominated by near pairs; loose-threshold LinK is not linear
  in D and makes the anchored SCF wander (few_builds).

## COSX erf as the cheap level (follow-up, ferric main 322c0016)

ferric main has `cosx_k(..., operator="erf", omega=0.3)` (PR #794). A wheel was built from
origin/main into the scratchpad (`env_main.sh`). It gives the same energies as the earlier wheel
(C8 reference identical, C32 first-iteration energy identical to 1e-10), so the earlier references
are reused. Grids are `(radial, angular)` with ferric's default pruning. Cheap level names:
`cosx:R:A` = difference form `K_c(D) − K_c(D_r)`, `cosx:R:A:d` = direct form
`s · K_c((D − D_r)/s)`, s = max|D − D_r|.

### Why the direct form

COSX is not exactly linear in D: it screens with the density. At C8 (10, 14),
`|K(D+P) − K(D) − K(P)|` = 1.9e-7 for a perturbation with |K(P)| = 7e-5. In the difference
form that error comes from the full density and does not shrink as D → D_r, so the anchored SCF
settles to rms ΔD ~1.5e-7 but max|ΔD| stays 1–2e-5. The verification fails, the SCF re-anchors,
and it repeats (C32 (10, 14): 6 LR builds, 26 iterations; (10, 26): 5 and 26; (15, 38): verification
failed at rms 2.3e-6, run stopped). Built directly from the unit-scaled difference, the screening
is relative to ΔD and the noise shrinks with it. This is the loose-LinK failure of few_builds, and
the fix is the scaling convention `link_k` already uses.

### Response accuracy (`resp.py`)

The metric is rel = ‖K_c(P) − K_ex(P)‖_F / ‖K_ex(P)‖_F for P = one SCF step from the guess
(difference and direct forms agree to 3 digits).

| cheap level | C8 rel | C32 rel | C8 exact LR builds |
|---|---|---|---|
| cosx (6, 14) | 4.2% | | 3 |
| cosx (10, 14) | 2.6% | | 2 |
| cosx (10, 26) | 0.96% | 1.05% | 2 |
| cosx (15, 38) / (15, 50) | – / 0.22% | 0.46% / 0.23% | |
| cosx (4, 6) | | | 7 (39 iterations) |
| fit ω−1 / ω−2 / ω−3 | 0.06% / 0.65% / 1.9% | – / 0.54% | 2 / 2 / 3 |

A response error of about 1–3% is enough. The 1-s-per-atom fit (1.9%) needed 3 builds and COSX
(10, 14) (2.6%) needed 2, so the rel metric is only a rough guide.

### Counts, error, wall (direct form)

| system | schedule | Fock | exact SR | exact LR | cheap | error µEh (per heavy) | wall s (vs X) | cheap time s |
|---|---|---|---|---|---|---|---|---|
| C8 | X | 8 | 8 | 8 | 0 | +0.0003 | 34 | |
| | LR anch cosx (10, 14) / (10, 26) | 10 | 10 | **2** | 8 | +0.0004 / +0.0001 | 31 / 32 | 2.7 / 4.8 |
| | LR anch cosx (6, 14) | 12 | 12 | 3 | 9 | +0.0002 | 37 | 2.0 |
| | SR ACE + LR anch cosx (10, 26) | 13 | **5** | **2** | 11 | +0.0002 | 27 | 6.6 |
| C8 dimer, 50 bohr | X | 8 | 8 | 8 | 0 | +0.0005 | 86 | |
| | LR anch cosx (10, 26) / (10, 14) | 10 | 10 | **2** | 8 | +0.0001 / +0.0007 | 76 / 77 | 12 / 7.5 |
| | SR ACE + LR anch cosx (10, 26) | 13 | **5** | **2** | 11 | +0.0004 | 67 | 17 |
| C32 | X | 8 | 8 | 8 | 0 | +0.0008 | 656 | |
| | LR anch cosx (10, 14) | 11 | 11 | **2** | 9 | +0.0005 (+0.00001) | 380 (1.7×) | 35 |
| | LR anch cosx (10, 26) | 10 | 10 | **2** | 8 | +0.0002 (+0.00001) | 382 (1.7×) | 55 |
| | LR anch cosx (15, 38) | 10 | 10 | **2** | 8 | +0.0001 | 443 (1.5×) | 109 |
| | **SR ACE + LR anch cosx (10, 26)** | 13 | **5** | **2** | 11 | +0.0008 (+0.00002) | **325 (2.0×)** | 75 |
| C64 | X | 9 | 9 | 9 | 0 | +0.0000 | 1904 | |
| | **LR anch cosx (10, 26)** | 10 | 10 | **2** | 8 | +0.0003 (+0.000005) | **1012 (1.9×)** | 144 |
| | LR anch cosx (10, 14) | 11 | 11 | **2** | 9 | +0.0009 (+0.00001) | 1032 (1.8×) | 96 |
| | SR ACE + LR anch cosx (10, 26) | 14 | 6 | 3 | 11 | +0.0011 (+0.00002) | 1097 (1.7×) | 206 |

- **The count stays at 2 exact LR builds at every size and in the dimer.** The dimer's counts are
  exactly one C8's.
- At C64, SR ACE + COSX (10, 26) failed its first verification by a hair (max|ΔD| 1.03e-5 against
  1e-5) and paid one more SR and LR build. The same schedule gave 5 + 2 at C8, C32 and in the
  dimer. The LR-only schedule is the safer one at this grid. The tighter (15, 38) grid or a 2×
  looser max gate on the approximate loop would cover it, but neither was run at C64.

### Cost per cheap call and scaling (`cosx_cost.py`, guess density, 2 threads)

| | C8 | C32 | C64 | C96 | exponent C32→C64 / C64→C96 |
|---|---|---|---|---|---|
| exact LR LinK (erf, csb) | 1.8 s | 36.2 s | 123.7 s | 221.9 s | 1.77 / 1.44 |
| cosx (10, 14) | 0.35 s (0.20) | 3.48 s (0.096) | 8.96 s (0.072) | 16.8 s (0.076) | 1.38 / 1.56 |
| cosx (10, 26) | 0.61 s (0.35) | 5.90 s (0.16) | 15.2 s (0.12) | 28.2 s (0.13) | 1.37 / 1.53 |
| streamed fit ω−2 (`df_mo`) | 0.05 s | 4.0 s | 29.8 s | – | 2.9 / – |
| fixed-density E_x error, cosx (10, 26) | −319 µEh | −1000 µEh | −1907 µEh | −2814 µEh | −30 µEh per heavy atom, extensive |

Ratios to LinK are in parentheses. COSX erf is not near-linear here: it grows N^1.4–1.6 in this
range, much like LinK. Its cost relative to LinK falls from C8 to C64 and then stays flat
(0.12–0.13 at C64–C96). So **the wall-time gain holds with size instead of shrinking**: per SCF the
LR part is 2 LinK + ~8 × 0.12 LinK ≈ 3 LinK-equivalents instead of 8–9. Memory stays flat (RSS
0.5–0.8 GB for the COSX call alone at C64–C96), and no tensor is stored. For C96 no SCF was run:
from the per-call costs, the X SCF needs ~9 × (120 + 222) s and the anchored COSX SCF
~10 × 120 + 2 × 222 + 8 × 28 s, about 2× faster.

## Size-consistency of the schedule

The C8 dimer at 50 bohr needs exactly the counts of one C8 in every schedule (2 LR; 5 SR + 2 LR;
9 LR for LR ACE), with the same iteration count. The counts are set by the contraction rate of the
outer map, which is a per-molecule property, and by the gate on the rms of ΔD. They do not grow from
C8 to C64.

## Parameters and limits

- `L` (rms ΔD at which the anchor is set; 1e-2 … 1e-4 all give 2) and the cheap basis (`extra`,
  ω+1 … ω−2 all give 2). Neither changes the answer: the reported energy is always an exact-Fock
  energy at a density that passed the exact gate.
- `k_sr` (SR ACE inner Fock builds per exact SR build, 3), DIIS reset on every operator change
  (`--no-reset` gave the same count for the anchored LR at C8; it is essential for ACE, see ../ace).
- The gate g (1e-6, ferric's) sets the final error; the verification makes false convergence
  impossible. Limits: `L → ∞` with the cheap level = 0 anchors at the first iteration; a cheap level
  equal to the exact builder, or `k = 1`, or g → 0 with re-anchoring every iteration recovers the
  exact-every-iteration SCF. Lowering g lowers the error of every schedule, since the fixed point
  of every schedule is the exact SCF.

## Verdict

**Works for the count, and with COSX erf as the cheap level, for the time.** The number of exact LR
builds drops from 8–9 to 2 at every size and in the dimer, with no measurable energy error
(≤ 0.00005 µEh per heavy atom). With SR ACE both exchange parts are rebuilt rarely: 5 + 2 instead of
8 + 8. The hypothesis that LR needs fewer exact builds than SR holds only with a cheap linear
response. Frozen LR (ACE) does worse than frozen SR. Anchored LR does better (2 LR builds against
SR ACE's 5). The cheap level may be very crude (about 1–3% response error).
- **Global fits:** N⁴ time and N³ memory, so their saving shrinks with size (1.7× at C64, streamed).
- **COSX erf on a (10, 26) grid, applied to the unit-scaled difference density:** costs
  0.12–0.13 of a LinK build from C64 to C96, stores nothing, and gives **1.9× per SCF at C64**
  (2.0× at C32 with SR ACE). That gain should hold at C96 (estimated ~2×).

What is left is the SR erfc pass (10 builds, or 5 with ACE) plus 2 exact LR builds. LinK-like
growth (N^1.4–1.5) of all three remains. COSX erf grows like LinK in this range, not
near-linearly, so a larger gain would need a cheaper LR response builder or fewer SR builds.

## Ferric feature gaps

1. **run_dft schedule**: an option "LR exchange anchored on a cheap fit" — exact LR K at the anchor
   and at the verification, `K_ex(D_r) + K_fit(D) − K_fit(D_r)` in between, re-anchor + DIIS reset
   on a failed verification — and the SR ACE option already proposed in `../ace` ("exact K every
   few steps, frozen in between, DIIS reset"). Both need the verified-convergence step.
2. **The cheap erf builder exists** (`cosx_k(..., operator="erf")`, main #794) and works as the
   anchored cheap level on a (10, 26) grid. Two gaps remain:
   - **Linearity.** COSX screens on |D|, so the anchored increment must be built from the
     unit-scaled difference density (as `link_k` scales). A run_dft option should do this
     internally, and an option to make the screen density-independent (fixed for one anchor) would
     make the difference form safe too.
   - **Grid set-up per call.** `cosx_k` rebuilds its grid on every call. A persistent COSX object
     (grid and screening data built once per SCF) would cut the per-call cost.

3. **A J-only erfc pass** (CSB-screened): while SR K is frozen, SR J still has to be built. The
   fused `jk` always builds both, so the prototype uses an anchored split-RI-J; a native J-only
   erfc builder would make the SR ACE cheap iterations exact in J.
4. Disk spill of `df_jk` refuses with 3.4 GB free on /tmp (needs TMPDIR or more budget).

## Caveats

- Alkanes only (plus the dimer). The water cluster run was not done (time); in `../ace`
  sulfamethoxazole needed 7 SR builds instead of 5, so more polarizable systems likely need more
  SR builds; the anchored LR should be less sensitive because it keeps the response.
- Walls are one run each; C8 timings carry noise of ~10%.
