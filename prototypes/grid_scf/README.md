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

## Compiled grid (`ferric.GridLrCoulomb`, ferric PR #795; `grid_bench.py`)

`AoIntegrals.grid_lr_coulomb(omega, h, margin=10.0, eps=1e-11, memory_budget_gb=None)`
returns a set-up object; `.build(D) -> (M, E)` is `System.grid_lr` compiled (Rust,
rayon over primitive pairs, realfft/rustfft Hockney, no pair blocks stored: memory is the
grid). Against the Python prototype at the hcore density: ethane E 2e-12, max|dM| 3.5e-11;
butane E 4.9e-12, max|dM| 9.2e-11 (per-primitive boxes vs the prototype's union box).

One build at a fixed density (STO-3G HF projected to def2-SVP, cached), alkane_N
def2-SVP, 2 rayon threads, OPENBLAS_NUM_THREADS=1. Times in seconds, setup / build.

| N | nao | pairs | grid w0.3 h1.0 | grid w0.15 h2.0 | split RI-J | jk erfc w0.3 csb (J+K) |
|---|---|---|---|---|---|---|
| 8 | 202 | 4,460 | 0.014 / 0.128 | 0.004 / 0.064 | 0.046 / 0.557 | 5.11 |
| 16 | 394 | 10,957 | 0.021 / 0.223 | 0.012 / 0.174 | 0.192 / 1.686 | 17.5 |
| 32 | 778 | 23,949 | 0.041 / 0.576 | 0.026 / 0.344 | 0.808 / 5.339 | 60.0 |
| 64 | 1546 | 49,933 | 0.093 / 1.195 | 0.076 / 0.733 | 4.84 / 18.14 | 398 |
| 96 | 2314 | 75,917 | 0.142 / 1.906 | 0.106 / 1.133 | 15.25 / 37.60 | > ~1100 (killed) |

Fitted exponents of the build time (log-log least squares over N >= 16; last step in
parentheses): grid w0.3/h1.0 N^1.18 (1.15), grid w0.15/h2.0 N^1.05 (1.07), split RI-J
build N^1.73 (1.80) and its setup N^2.44 (2.83), jk erfc csb N^2.25 over C16-C64 (C32 ->
C64 step 2.73).

- Grid shapes at w0.3/h1.0: 41x26x25 ... 249x26x25 (only the chain axis grows); the stored
  grid is 1.2-6.9 MB, so process RSS is 0.09-0.25 GB at every size. Split RI-J peaks at
  2.05 GB at C96.
- The grid build is 0.6-2% of the short-range jk pass it pairs with at every size, so the
  LR J + V_ne^LR leg is no longer the bottleneck; the SR erfc pass is (and scales worse than
  its C8-C32 behaviour suggested: x6.6 from C32 to C64).
- The C96 jk run was stopped by the 30-minute background time limit after ~19 minutes on
  that call, so only a lower bound is given.
- jk C32 here (60 s) is faster than the 91 s in the table above: different density
  (projected vs converged HF) and thread settings, so compare within a table only.

### Full SCF, compiled vs Python grid (`grid_scf.py --compiled`)

C8 HF/def2-SVP, grid mode w0.3 h1.0: compiled E = -313.20931814279265, Python grid
E = -313.2093181428709 (diff 7.8e-11), 18 iterations each; total 137.7 s vs 185.5 s,
peak RSS 0.12 GB vs 1.64 GB. The Python grid mode stores every pair block and needs ~4-6 GB
at C16, over this machine's budget, so the C16/C32 comparison against the Python grid mode
was not run.

## The short-range J+K pass jumps at C64: candidate checks, not integrals (2026-12-16)

`srjk_step.py`, projected STO-3G density, def2-SVP, erfc ω = 0.3, 2 threads:

| N | nao | `link_k` erfc CSB (K) | `jk` erfc CSB (J+K) | ratio |
|---|---|---|---|---|
| 32 | 778 | 28.1 s | 43.3 s | 1.5 |
| 48 | 1162 | 46.6 s | 122.1 s | 2.6 |
| 64 | 1546 | 107.9 s | 528.1 s | 4.9 |

Earlier quartet counting put CSB-screened J survivors at ~1.85× LinK's K survivors, flat
per pair, so the growing gap is not integrals. `quartet_scatter::scatter_bra_pair_probed`
loops every surviving bra pair over ALL ket shell pairs `(s3 ≤ s1, s4)` and applies the
CSB test to each candidate: O(N) bra pairs × O(nsh²) kets = O(N³) checks. Pruning the
ket loop to shells near s1 or s2 in the M table (a necessary condition of the same test,
same iteration order, so bitwise-identical J and K) is being done as its own ferric PR.

### Fixed: CSB ket neighbour lists (ferric PR #796)

The jump above was the scatter checking every ket pair for every surviving bra
pair (O(N^3) bound checks). PR #796 builds, once per build, each shell's
Schwarz partners and the largest M from a shell to those partners, skips an s3
that fails both CSB products, and walks only partner s4. J/K are bitwise
identical (survivor counts equal); candidates at C64 fall 4.5e10 -> 2.8e9.

| | main jk | #796 jk | link_k | jk/LinK |
|---|---|---|---|---|
| C32 | 43.1 s | 32.0 s | ~28 s | 1.51 -> 1.19 |
| C48 | 122.1 s | 58.4 s | ~46 s | 2.63 -> 1.26 |
| C64 | 288.9 s | 82.9 s | ~70 s | 4.30 -> 1.17 |

C32 -> C64 the fused SR J+K now grows as N^1.4 (was N^2.7), the same as LinK K
alone. Shared box, back-to-back runs: expect noise. Raw: srjk_step_csbket.jsonl,
srjk_step_main.jsonl.

## The whole wB97X SCF from the scalable pieces (`rsh_route.py`, 2026-12-16/17)

`rsh_route.py` assembles the closed-shell wB97X/def2-SVP Fock matrix from ferric's pieces
(omega = omega_J = 0.3, ferric main + PR #795 + PR #796 merged locally, never pushed):

    F = T + V_ne^SR + J^SR + M_grid - 1/2 (c_sr K^SR + c_lr K^LR) + V_xc

| piece | call | notes |
|---|---|---|
| SR J + SR K | `jk(D, "erfc", 0.3, screening="csb")` | one fused pass (#796) |
| LR J + V_ne^LR | `grid_lr_coulomb(0.3, h=1.0).build(D)` | neutral charge on one grid (#795); V_ne^SR = V_ne - V_ne^LR with V_ne^LR analytic as in `grid_scf.py`, built per 16-atom chunk with `eri3_block` (#793) |
| LR K, `--lrk fit` | `df_jk(family_basis(level=1), "erf", 0.3).k(D)` | lr_family level 1 (C 5s4p3d2f, H 3s2p) |
| LR K, `--lrk link` | `link_k(D, "erf", 0.3, screening="csb")` | exact LinK |
| semi-local XC | `xc_functional("HYB_GGA_XC_WB97X").eval(D)` | run_dft's grid; `exchange_mix` = (0.157706, 1.0, 0.3) |

No ferric binding was missing: the XC evaluator (`AoIntegrals.xc_functional`) is already
in Python, so no new PR. DIIS on the commutator (8 vectors); convergence is run_dft's gate
(rms dD < 1e-6, max|dD| < 1e-5, |dE| < 1e-3, on the total density). Both the route and
run_dft start from the same STO-3G RHF density projected to def2-SVP (`dm0=`). Two rayon
threads, two BLAS threads.

### Validation at C8 (Eh)

| route | E | run_dft reference (same dm0) | E_ref | route - ref | iterations (ref) |
|---|---|---|---|---|---|
| LR K fit (level 1) | -315.394722763970 | 4c J, LinK SR K, LR K fit with the same level-1 basis | -315.394722765073 | **+1.1e-9** | 8 (9) |
| LR K exact (LinK) | -315.394722768814 | 4c J, LinK SR K, LR K fit with jkfit | -315.394722769592 | **+7.8e-10** | 8 (9) |
| | | run_dft defaults (RI-J and RI-K on jkfit) | -315.394876473974 | +1.5e-4 | (9) |

- The route agrees with the matched run_dft to 1e-9 Eh, four orders inside the 1e-5 target.
- Fixed-density attribution at the converged density: the grid's LR electrostatics vs the
  analytic split is +8.4e-10 Eh (that is most of the 1.1e-9 against the matched reference,
  which shares the fit); the level-1 LR K fit vs exact erf K is +4.8e-9 Eh. So against an
  all-exact wB97X the fit dominates; against the matched run_dft the grid does.
- The 1.5e-4 Eh gap to run_dft's defaults is run_dft's own RI-J (+ fitted SR K) error, not the
  route's: with 4c J and exact SR K, run_dft lands on the route.
- C32: route (exact LR K) -1257.996928546765 vs matched run_dft (fit LR K) -1257.996928527886:
  -1.9e-8, the level-1 fit error at C32 (route with the fit at iteration 7: +2.3e-8 above the
  exact-LR-K route at iteration 7, same sign and size). Iterations 8 (run_dft 9).

### Per-piece cost per Fock build (s), quiet machine

Fixed density (the projected guess), one Fock build, min of 2 (`--bench 2`,
`rsh_route_bench_quiet.jsonl`), LR K = exact LinK. C8-C64 ran on an idle box (load 1.4-2.9,
i.e. this run alone); C96 ran after another agent restarted (load 5-6), so its column reads
high.

| N | nao | SR J+K (erfc, csb) | grid LR J | LR K (erf LinK) | XC | total | set-up* | peak RSS |
|---|---|---|---|---|---|---|---|---|
| 8 | 202 | 2.21 | 0.07 | 1.77 | 0.17 | 4.2 | 1.2 | 0.54 GB |
| 32 | 778 | 23.7 | 0.35 | 38.4 | 0.90 | 63.3 | 6.2 | 2.51 GB |
| 64 | 1546 | 61.3 | 0.74 | 129.5 | 1.88 | 193.4 | 31.0 | 5.13 GB |
| 96 (load 5-6) | 2314 | 119.9 | 1.17 | 242.3 | 2.98 | 366.3 | 85.0 | 7.51 GB |

\* once per SCF: one-electron integrals, the XC grid, V_ne^LR by `eri3_block`, grid set-up.

Growth exponents (local, ln t ratio / ln N ratio):

| piece | C8 -> C32 | C32 -> C64 | C64 -> C96 (loaded) | fit C32-C96 |
|---|---|---|---|---|
| SR J+K | 1.71 | **1.37** | 1.65 | 1.48 |
| grid LR J | 1.11 | 1.09 | 1.14 | 1.10 |
| LR K (LinK erf) | 2.22 | **1.75** | 1.55 | 1.68 |
| XC | 1.22 | 1.07 | 1.14 | 1.09 |
| total | 1.95 | 1.61 | 1.58 | 1.55 |

Diagonalisation + DIIS (from the SCFs, noisy) is 1-5 s per iteration at C64-C96: not a factor yet.

### Full SCFs (shared machine, load 4-8)

| N | LR K | iterations (run_dft) | per-iteration median: SR / grid / LR K / XC / diag (s) | SCF wall | peak RSS | run_dft (matched) wall, RSS |
|---|---|---|---|---|---|---|
| 8 | fit | 8 (9) | 3.64 / 0.10 / 0.45 / 0.25 / 0.01 | 36 s | 0.86 GB | 55 s (defaults: 12 s) |
| 8 | LinK | 8 (9) | 3.82 / 0.11 / 3.14 / 0.25 / 0.01 | 59 s | 0.55 GB | 66 s |
| 32 | fit | 7 done, killed in 8 (see below) | 30.6 / 0.47 / 62.0 / 1.02 / 0.22 | - | 7.6 GB | 985 s, 9 it, 7.6 GB |
| 32 | LinK | 8 (9) | 57.8 / 0.84 / 105.4 / 2.19 / 1.12 | 1297 s | 2.6 GB | |
| 64 | LinK | 9 | 108.8 / 1.29 / 208.1 / 2.79 / 2.79 | 3236 s | 5.6 GB | not runnable (below) |
| 96 | LinK | 3 iterations only (timing) | 148.7 / 1.43 / 260.6 / 3.37 / 4.87 | (1273 s for 3) | 7.75 GB | not runnable |

Iterations stay at 8-9 from C8 to C64, as in run_dft. These timings carry 1.5-2x load noise
(the C32 SR pass took 24 s quiet and 30-73 s here), so the exponents come from the quiet
table above.

### What did not work

- **The fitted LR K does not scale and does not fit.** Level 1 costs 0.45 s at C8 and 37-62 s
  at C32 (N^3.2), against LinK erf's 1.8 / 38 s. `df_jk` keeps the raw packed tensor
  resident (5.0 GB at C32, naux 2066) and stores the dressed one as full squares
  (naux*nao^2, 10 GB), so at C32 it fits neither 15 GB of RAM nor the 6.5 GB free on /tmp
  (the spill needs 5.0 GB + a 2 GB margin). Spilled to /dev/shm instead, the SCF ran 7
  iterations and was OOM-killed (the box's shared memory cgroup) in the 8th; the kill also
  took one other process in that cgroup. At C64 the packed tensor alone is 39 GB.
  run_dft itself does C32 with this fit (raw recomputed once, not held; 7.6 GB peak) but
  not C64 (39 GB), and its jkfit defaults (naux 3588 at C32, 7140 at C64) are larger still,
  so **no run_dft reference exists at C64 or C96** on this machine.
- C96 was timed for 3 iterations, not converged (the SCF would take ~1 h of LR K alone).

### The next bottleneck

**LR exchange.** With exact LinK erf it is 1.6x the SR J+K pass at C32 and 2.0-2.1x at C64-C96 (129 s of
193 s per build at C64, quiet) and grows faster: N^1.75 from C32 to C64 against N^1.37 for
the fused SR pass, the grid LR J (N^1.1, under 1% of a build) and XC (N^1.1, 1%). The
fitted alternative breaks even with LinK erf around C32 and is N^3 in time and memory.
So the next piece to make near-linear is LR K: a local fit with bounded domains
(`lr_local_k`: ~N^1.1 in 1D) or an erf LinK that screens as hard as the erfc one.
Memory is a separate, linear wall: the XC functional object holds ~1.9 GB at C32 (the
route's 2.5 GB peak is mostly it; 7.5 GB at C96), and set-up (XC grid + V_ne^LR) reaches
85 s at C96.

Raw: `rsh_route.jsonl` (C8 validations, full SCFs, run_dft references, the partial C32 fit
run), `rsh_route_3it.jsonl` (3-iteration runs under load), `rsh_route_bench.jsonl` (the
same bench under load 6-7), `rsh_route_bench_quiet.jsonl` (the table above).
