# Anchored long-range exchange inside ferric's own `run_dft`

The few_lr schedule (README.md: exact long-range (erf) exchange at an anchor and at one check,
a crude cheap level in between) moved from the Python harness into ferric itself, on branch
`feat/rsh-lr-cosx` (PR against main). This directory's `rundft_*` files measure it through plain
`ferric.run_dft` calls: no harness, no hook, run_dft's own DIIS, gate and convergence ladder.

```python
ferric.run_dft(mol, bs, "HYB_GGA_XC_WB97X",
               rsh_sr_exchange="link", screening="csb",           # SR exact, as in every row
               rsh_lr_exchange="cosx", cosx_grid=(10, 14),         # cheap LR level
               rsh_lr_anchor="link", rsh_lr_anchor_threshold=1e-3) # anchored exact correction
```

The feature adds `rsh_lr_exchange = "fitted" | "cosx" | "link"` (default `"fitted"`, bit-identical
to before) and `rsh_lr_anchor = None | "link"` with `rsh_lr_anchor_threshold` (default 1e-3), to
Python `run_dft`, the CLI `[scf]` table and checkpoint identity. Closed-shell RKS energies only:
gradients, symmetry, open shell, stability analysis and response properties refuse it.

## What run_dft does with an anchor

```
K_lr(D) = K_x(D_r) + s K_c(δ / s),   δ = D − D_r,  s = max|δ|
```

- `K_c` is COSX erf on `cosx_grid` (or the erf fitter), `K_x` exact erf LinK (CSB bounds).
- Before the anchor, `K_c(D)` alone. The first build with incoming rms ΔD < L is exact; it sets
  `D_r` and DIIS restarts.
- `K_c` acts on the unit-scaled difference density (README "Why the direct form"): COSX screens
  on |D|, so `K_c(D) − K_c(D_r)` stalls the SCF near the anchor. ferric's unit test
  `anchored_cosx_exchange_is_linear_in_the_distance_from_the_anchor` measures the slope of
  `K_lr` at two step sizes (1e-3, 1e-6). The direct form agrees to 1e-11 of the slope's scale.
  The difference form misses by 7e-3 of it, and the test checks that it would.
- Energy: `−¼c[tr(D_r K_x(D_r)) + 2 tr(δ K_x(D_r)) + tr(δ K_c(δ))]`. It is exact at the anchor
  and to first order in δ. The plain trace `tr(D K)` is first order in the COSX error and left
  1.5e-8 Eh at C8.
- **Verification (look-ahead).** When run_dft's gate passes on an anchored Fock matrix, the SCF
  takes its step and the next build is exact at the new density. That build is the new anchor,
  and DIIS restarts. The SCF then iterates on that anchor, and the first gate passed after the
  exact build stands. A passed gate starts another check only if the density has moved more than
  L (rms) from the anchor. No density is built twice. After three anchors every build is exact.

### How the verification got there (C8, SR fitted then SR LinK; `rundft_results_v1..v5*.jsonl`)

| verification scheme | error vs exact LR every iteration (Eh) | iterations | exact LR |
|---|---|---|---|
| stop at the verified density | 1.4e-10 | | 2 |
| + variational correction `½tr(G(D)D)` style | 1.5e-8 (COSX form not symmetric) | | 2 |
| + second-order energy (above) | 6.3e-11 | | 2 |
| + one "polish" step on the new anchor | 3.5e-12 | 14 | 2 |
| look-ahead, no DIIS restart at the check | 1.3e-10 (DIIS extrapolates to the old anchor) | 13 | 2 |
| **look-ahead, DIIS restart at the check** | **0.9e-12** | **13** | **2** |
| same at C32, a failed post-check gate counted as a failed verification | 1.5e-11 | 15 | 4 |
| **same at C32, failed post-check gate iterates on (final)** | **7.2e-12** | **13** | **2** |

The "rebuild at the same density" scheme cost one whole extra Fock build: J, XC and the SR LinK
pass, at a density already built. The look-ahead scheme removes that build. After the check's
DIIS restart, the first step is a plain Roothaan step. At C32 that step is larger than the
1e-6 gate, so a failed gate there must not count as a failed check.

## Results (wB97X/def2-SVP, linear alkanes, SR = exact erfc LinK + CSB in every row)

2 threads; one SCF at a time on an otherwise idle 4-core box (the rows marked † shared it with
another agent's SCFs or with cargo builds, so their wall time is inflated).
Reference = exact erf LinK every iteration at run_dft's default criteria (density_conv 1e-6,
energy_conv 1e-3); "tight" = the same converged to density_conv 1e-9 / energy_conv 1e-11. The
spread default→tight is the size of the error that the convergence criteria themselves allow.

### Accuracy and counts

| system (nao) | route | iterations | exact LR | cheap LR | E − E(link) Eh | per heavy atom µEh | E − E(link, tight) Eh |
|---|---|---|---|---|---|---|---|
| C8 (202) | (A) fitted LR | 10 | 0 | 0 | +3.2e-10 | +4e-5 | |
| | (B) COSX erf (10, 14) | 10 | 0 | 10 | −4.33e-3 | −541 | |
| | link (reference) | 10 | 10 | 0 | 0 | 0 | +9.0e-12 |
| | link, tight | 15 | 15 | 0 | −9.0e-12 | −1.1e-6 | 0 |
| | **(C) anchored, L = 1e-3** | **13** | **2** | 11 | −0.9e-12 | −1.2e-7 | +8.1e-12 |
| | (C) anchored, L = 1e-4 | 13 | 2 | 11 | −2.8e-12 | −3.5e-7 | +6.2e-12 |
| C32 (778) | (A) fitted LR | fails: an 8.7 GB erf RI-K tensor does not fit in the 12 GB limit (spill to /tmp then OOM) | | | | | |
| | (B) COSX erf (10, 14) | 15 | 0 | 15 | −1.78e-2 | −556 | |
| | link (reference) | 10 | 10 | 0 | 0 | 0 | +5.9e-12 |
| | link, tight † | 15 | 15 | 0 | −5.9e-12 | −1.8e-7 | 0 |
| | **(C) anchored, L = 1e-3** | **13** | **2** | 11 | −7.2e-12 | −2.3e-7 | −1.3e-12 |
| | (C) anchored, L = 1e-4 | 14 | 2 | 12 | −0.4e-12 | −1.3e-8 | +5.5e-12 |
| C64 (1546) | (A) fitted LR | not run (the C32 tensor already does not fit) | | | | | |
| | (B) COSX erf (10, 14) | 17 | 0 | 17 | −3.58e-2 | −559 | |
| | link (reference) | 10 | 10 | 0 | 0 | 0 | −5.5e-12 |
| | link, tight † | 17 | 17 | 0 | +5.5e-12 | +8.5e-8 | 0 |
| | **(C) anchored, L = 1e-3** | **13** | **2** | 11 | +2.2e-11 | +3.4e-7 | +1.6e-11 |

Every anchored energy is within 1e-11 Eh of the exact-every-iteration reference at the same
criteria, and inside or near the default→tight spread of the reference itself (9e-12 at C8,
6e-12 at C32, 5.5e-12 at C64, where the anchored run is 1.6e-11 from tight, 3e-13 µEh per heavy
atom). It meets the 1e-8 Eh bar by three orders of magnitude.
The count is 2 exact LR builds at every size. The fitted LR route (A) is off by its fit error
(3.2e-10 at C8), which is larger than the anchored route's error.

### Time and memory

| system | route | wall s | CPU s | peak RSS GB | vs link |
|---|---|---|---|---|---|
| C8 | (A) fitted LR | 22.4 † | | 0.81 | |
| | (B) COSX erf | 23.4 | 46 | 0.59 | |
| | link | 36.6 | 73 | 0.58 | 1.0 |
| | **(C) anchored 1e-3** | **34.7** | 69 | 0.59 | 1.05× |
| C32 | (A) fitted LR | — (does not fit) | | > 12 | |
| | (B) COSX erf | 364.9 | 721 | 3.97 | |
| | link | 549.2 | 1094 | 3.91 | 1.0 |
| | **(C) anchored 1e-3** | **394.1** | 779 | 3.97 | **1.39×** |
| | (C) anchored 1e-4 | 412.3 | 815 | 3.98 | 1.33× |
| C64 | (B) COSX erf | 1096.7 † | 2158 | 7.42 | |
| | link | 1597.6 | 3144 | 7.30 | 1.0 |
| | link, tight (17 iterations) | 2840.4 † | 5632 | 7.32 | |
| | **(C) anchored 1e-3** | **1077.2** | 2091 | 7.43 | **1.48×** |

- At C8 the anchored route is no faster than link. With SR LinK in every route, each extra
  iteration costs a full SR erfc build (as much as an erf build at this size), and the anchored
  SCF takes 13 iterations against 10.
- From C32 on, the saved LR builds dominate. The anchored SCF costs about what (B) COSX alone
  costs (394 vs 365 s at C32), at the exact answer.
- Memory is the cheap level's: no erf RI-K tensor. COSX and link runs use the same RSS. The
  fitted default needs the tensor (8.7 GB at C32 with def2-universal-jkfit) and does not run
  in this box's limit.
- What is left per SCF is the SR erfc LinK pass every iteration (13 of them) plus 2 erf LinK
  builds. SR ACE (`rsh_sr_ace`, a separate branch stacked on this one) targets the first part.

COSX per-build cost in run_dft agrees with the standalone `AoIntegrals.cosx_k` (C32, (10, 14)
erf: 6.5 s CPU per build on a PBE density, the same on the unit-scaled difference density, so the
direct form costs nothing extra). Exact erf LinK on that density costs 75 s CPU (CSB, 1e-12).
The earlier impression that COSX was slower in run_dft came from timing on a box shared with
another agent's SCFs (load average 7–12 on 4 cores; rows †).

## Default switch: not made

An `"auto"` default (anchored COSX for range-separated hybrids) was considered and not made:

- **Accuracy**: passes. Within 1e-11 Eh of exact LR, closer than the fitted default (3e-10 at C8).
- **Not slower**: fails at small sizes. With SR fitted (the current default), C8 all-fitted is
  5.8 s against 12.1 s anchored (`rundft_results_v5_srfit.jsonl`): the fit is cheap at C8.
- **Silent fallback / memory**: anchored COSX needs no tensor and runs where the default cannot
  (C32 at 12 GB). However, the SR fitter of the default route has the same 8.7 GB tensor, so
  switching only the LR band does not make the default route fit at C32 either.
- A memory-triggered choice (anchored COSX when the erf RI-K tensor would spill) is the natural
  follow-up. It would need the SR band chosen the same way. The answer would then depend on the
  memory budget at the 1e-10 Eh level (the fit error).

## Files

- `rundft_bench.py`: one run_dft per process (`--route fitted|cosx|link|anchor`, `--cheap`,
  `--grid`, `--L`, `--tight`, `--sr`, `--budget`). Appends to `rundft_results.jsonl`.
  `scheme = "lookahead2"` marks the final verification scheme; rows without `scheme` and with
  `"lookahead"` came from earlier builds (see the verification table).
- `rundft_batch.sh`, `rundft_chain*.sh`: the run order. `rundft_log_C{8,32,64}.txt`: their output.
- `rundft_results_v1..v5*.jsonl`: the verification-scheme iterations at C8 (v5 with SR fitted).

## Caveats

- Linear alkanes only, one basis, one functional, 2 threads.
- At C64 the earlier attempt (05:29–05:36) was OOM-killed while another agent's SCF was resident,
  and that OOM also killed the other agent's run. The C64 rows here were measured alone on the box.
- The anchored energy is not variational. Gradients, response properties and stability analysis
  refuse the anchored route rather than use it.
