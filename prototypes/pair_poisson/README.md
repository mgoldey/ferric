# Pair-Poisson LR exchange, stage 0: pair statistics and box sizes (no FFT)

This prototype runs stage 0 of idea #3 in `prototypes/BRAINSTORM_sideways.md`, "pair-Poisson
LR exchange on local boxes, applied through ACE / occ-RI-K". It measures, without building
any solver:

- how many LMO pairs each LMO needs;
- how large each pair's Hockney box must be;
- what all those boxes would cost against exact erf LinK.

Systems: W16, W32, W64 water clusters and C32 for 1D contrast. All use RHF/def2-SVP, Boys LMOs,
and ω = 0.3.

## Verdict

**#3 is killed at stage 0.** Kill criterion 1 fires. Criterion 2 does not fire for the
ρ-box variant, but the cost that criterion leaves out, collocation, is 10–70× exact LinK.

| kill criterion (brainstorm #3) | fired? | measured |
|---|---|---|
| pairs per LMO grow > 20% from W32 to W64, at the cut giving ≤ 0.05 µEh/water | **yes** | The cut tightens 1.8e-9 → 8.9e-10 → 6.3e-10 Eh. Partners per LMO at that cut go 38 → 56 → 74: **+32%** W32 → W64 (+45% W16 → W32). At a fixed 1e-10 cut: 54 → 80 → 104 (+30%). Interior LMOs (centroid within 6 bohr of the centre): 64 → 106 → **169** (+59%). Nothing saturates by 64 waters. |
| Σ(padded box points · log₂) × FFT rate > 746 s at W64 | **no** for ρ boxes; **borderline** for W boxes | Pairs e ≥ 1e-10, h = 1.0. Value cut 1e-8: 62 s (ρ boxes) and 198 s (W boxes) at the measured 1.0 ns/(N log₂N). Value cut 1e-10: 165 s and 364 s. At ferric's own Hockney rate (median 2.5 ns) these are 150 / 480 / 400 / **890 s**. |
| (not a listed criterion) projected spread + gather against exact erf LinK | – | W64, pairs e ≥ 1e-10, value cut 1e-8, h = 1.0. Collocation is 2450 s for the ρ route and 12 400 s for the W route, against **195 s** for exact erf LinK on 2 threads: **12.9× and 64×**. Even the FFTs alone (62 / 198 s) are 0.3× and 1.0× LinK. |

**Why it fails.** Measured on real Boys LMOs, the pair densities do not shrink below the
cluster.

- **Pair supports.** At a pointwise value cut of 1e-8, |φ_iφ_j| spans 22–28k bohr³ boxes,
  about 30 bohr a side. In W32 that is the whole cluster plus margin, and W64 boxes are no
  smaller (31.9 bohr). The 1e-8 support holds 170–240k Becke points per pair, a third of
  W16's grid.
- **Value cut needed.** The charged self pairs (ii) need the cut at ≲ 1e-10 for
  0.05 µEh/water, unless the dropped tail is corrected:
  - first-order loss at value cut 1e-6, 1e-8, 1e-10: 338, 6.9 and 0.107 µEh per water (W64);
  - 1e-10 boxes are 40–42 bohr a side.
- **W boxes.** The W = K C route that ACE needs must cover supp φ_i ∪ supp φ_j. That is
  41–54 bohr in water and 70–99 bohr in C32, the critique's "40-bohr boxes", confirmed.
- **Pair counts.** They are the same 12–17 bohr 3D reach that killed `lr_local_k` and HPX,
  seen from the pair side. 3D partner counts keep growing to at least 64 waters: interior
  LMOs reach 237 partners at a 1e-11 cut.

**Positive signals, none of them enough.**

- The FFT count is not what kills it. Σ N log N for ρ boxes stays inside 746 s at W64, and
  at 1.0 ns per N log₂N it is 0.3–0.8× LinK.
- The truncation error is controllable. The first-order loss of a value cut is almost
  entirely monopole, from the self pairs, and estimable. With it corrected, the rigorous
  second-order remainder (δ|v|δ) at value cut 1e-8 is ≤ 0.009 µEh/water at W64.
- C32 (1D) partner counts saturate (37 at the target cut, flat in C).

None of these rescue the 3D cost. The XC-grid spread and gather, which the brainstorm calls
"the variant to build", is the dominant term by 10–60×. Analytic AO-pair collocation (the
`lr_grid` route) would replace it with Σ_pairs (nnz AO pairs of ρ_ij) × box. `lr_grid`
already measured that as 30× DF for the global problem.

**Recommendation: stop #3.** As `hpx/README.md` anticipated, the fit-free LR-K route left in
3D is exact erf LinK itself:
- 195 s at W64 on 2 threads (this run, quiet box);
- the 746 s in the brainstorm is the 1-thread number on the projected density.

## Tables

### Pairs per LMO

e_ij = (ij|erf|ij). E_K = −Σ_ij e_ij over ordered pairs. Partners of i: #{j : e_ij ≥ cut},
including i itself. "Dropped" is −Σ e_ij below the cut, in µEh per water (per C for C32).

| system | nocc | partners at 1e-9 / 1e-10 / 1e-11 | interior LMOs, same cuts | dropped µEh/unit at 1e-9 / 1e-10 | cut for ≤ 0.05 µEh/unit → partners |
|---|---|---|---|---|---|
| W16 | 80 | 41.8 / 54.0 / 66.4 | 52 / 64 / 72 (20 LMOs) | −0.027 / −0.002 | 1.8e-9 → 38.4 |
| W32 | 160 | 54.7 / 79.7 / 109.9 | 79 / 106 / 131 (39) | −0.051 / −0.004 | 8.9e-10 → 55.8 |
| W64 | 320 (96 sampled) | 67.9 / 103.8 / 157.3 | 109 / 169 / 236 (9) | −0.070 / −0.006 | 6.3e-10 → **73.8** |
| C32 | 129 | 40.7 / 49.1 / 61.5 | 44 / 54 / 72 (19) | −0.010 / +0.001 | 3.5e-9 → 37.1 |

- W32 matches HPX's plane-wave estimate (55 / 80 / 107).
- At a 1e-11 cut the dropped sums are at LinK's noise. Even at LinK thresh 1e-12, single
  e_ij reach −1e-11.
- **The brainstorm's s-bound screen**, e_ij ≤ (2ω/√π)s_ij² with s_ij = ∫|φ_iφ_j| on the
  Becke grid, is rigorous but its median overestimate is 68–130×. At a 1e-10 cut it keeps
  76 / 137 / 211 partners (W16 / W32 / W64) instead of 54 / 80 / 104.

### Boxes and cost

Pairs with e ≥ 1e-10, h = 1.0 bohr. Box sides and points are means per unordered pair; times
are totals per K build on 2 threads.

- **FFT** is one r2c + multiply + c2r per unordered pair at 1.0 ns/(N log₂N).
- **Collocation** is spread plus gather with a separable G_β stencil (side 2m/h + 1) at
  10 GFLOP/s.
- **LinK** is exact erf link_k, CSB, thresh 1e-11, 2 threads. W32's 109 s was measured on a
  loaded box (hpx), W64's 195 s on a quiet one.

| system, value cut | pairs | ρ box side / points / padded | margin m | W box side / points | FFT ρ / W (s) | colloc ρ / W (s) | LinK (s) | (FFT + colloc) / LinK, ρ / W |
|---|---|---|---|---|---|---|---|---|
| W16, 1e-8 | 2 199 | 30.2 / 23k / 187k | 5.5 | 40.8 / 59k | 7.4 / 20 | 260 / 790 | 14 | 19× / 58× |
| W32, 1e-8 | 6 452 | 31.0 / 25k / 199k | 5.3 | 42.2 / 70k | 23 / 71 | 860 / 3 400 | 109 | 8.1× / 32× |
| W64, 1e-8 | 16 765 | 31.9 / 25k / 204k | 5.3 | 44.0 / 75k | 62 / 198 | 2 450 / 12 400 | 195 | **12.9× / 64×** |
| C32, 1e-8 | 3 231 | 40.4 / 25k / 198k | 5.7 | 74.1 / 81k | 12 / 42 | 600 / 1 800 | 112 | 5.5× / 16.6× |
| W64, 1e-10 | 16 765 | 41.7 / 63k / 504k | 6.5 | 53.1 / 132k | 165 / 364 | 13 400 / 42 900 | 195 | 70× / 222× |

At h = 1.2 and value cut 1e-8, W64 is 14.7k points per ρ box: FFT 34 / 110 s and
collocation 1 490 / 7 500 s. That is still 8× / 39× LinK.

### Value truncation (first-order energy lost, µEh per water; kept pairs e ≥ 1e-10)

| value cut | W16 | W32 | W64 | C32 (per C) | after correcting it: (δ\|v\|δ) bound, W64 |
|---|---|---|---|---|---|
| 1e-6 | 292 | 311 | 338 | 282 | 6.4 |
| 1e-8 | 5.3 | 6.0 | 6.9 | 3.6 | 0.009 |
| 1e-10 | 0.068 | 0.084 | 0.107 | 0.043 | 5e-6 |

More than 99% of it comes from the self pairs. Their dropped tail interacts with a unit
charge.

## Method

**Densities.**
- W16 and W32: `lr_local_k`, exact RHF/def2-SVP.
- C32: `hpx`.
- W64: new, `dens.py`.
  - A reboot killed a cold exact SCF after 2.5 h. The rerun starts from lr_local_k's
    STO-3G-projected density.
  - Stage 1 is direct exact J + COSX K, converged to density_conv 1e-6 in 5 460 s.
  - The exact LinK re-convergence (stage 2) was stopped for time, so **W64 uses the stage-1
    density**: E = −4861.77197 Eh, against an exact-SCF difference of the order of the COSX
    error (~1e-4 Eh).
  - The pair statistics depend on LMO tails through D. A ~1e-5 change in D moves them far
    less than the 30–60% growth measured.
- The default guess builds a 68 GB DF tensor at W64, so `dm0` is required.

**Pair energies (`pairs.py`).** e[:, j] = C_iᵀ K[C_j C_jᵀ] C_i, one LinK build of a rank-1
density per LMO (erf, CSB, thresh 1e-11).
- The sums reproduce exact erf K to +0.025, +0.10 and +0.13 µEh (W16, W32, C32).
- Against thresh 1e-12 (W16), 0.4% median per pair, and partners at 1e-10 change by 0.1.
- W64 builds 96 of 320 columns, about 40 s each. They are LMOs sorted by centroid distance
  from the centre and taken at even strides. A column is exact for its LMO.
- Checked on W32, a 48-column sample reproduces the full partner counts to 3% and the
  dropped sums to 3%.

**Supports and boxes (`boxes.py`).**
- φ_i is evaluated pointwise on a 0.5-bohr grid reaching 12 bohr beyond the atoms (no pair
  support touched the edge), never truncated by C.
- s_ij is computed on a pyscf level-3 Becke grid, the stand-in for ferric's XC grid
  (W64: 2.0M points).
- For each kept pair and value cut c:
  - the bounding box of {|φ_iφ_j| ≥ c};
  - the Becke points inside it;
  - the |ρ| mass outside it;
  - the first-order energy lost, 2(ρ_in|erf|ρ_out), with ρ_in as monopole + dipole about its
    centroid, summed over the tail on a stride-2 subgrid.
- **Smoothing margin.** From ρ̃ = G_β * ρ (β = 0.307, `lr_grid`):
  m = sqrt(ln(s_ij(β/π)^{3/2}/c)/β), which is 5–7 bohr.
- **Hockney box.** Snapped to a global lattice; padded points = Π 2n_a.
- **W box.** The bbox of {s_ij|φ_i| ≥ c} ∪ {s_ij|φ_j| ≥ c} plus m, because
  |u_ij| ≤ (2ω/√π)s_ij.

**FFT rate (`fftrate.py`, `results_fftrate.jsonl`).**
- scipy.fft (rfftn × kernel, irfftn, 2 workers) on 24³–96³: 0.89–1.14 ns per N log₂N.
- ferric's compiled Hockney (`grid_lr_coulomb(...).build` with eps = 1e6, so nothing is
  collocated) on the W16–W64 cluster grids: 0.9–7.9 ns, median 2.5, on the shared box.

**Cost (`cost.py`).**
- One solve per unordered pair (u_ij serves W_i and W_j).
- Spread is 2L³ flops per Becke point in supp(ρ_ij), with L = 2m/h + 1. Gather is 2L³ per
  Becke point of the W support (ρ support for the energy route), at 10 GFLOP/s, the sparse
  rate hpx assumed.
- Sampled columns are weighted: self pair 1, off-diagonal ½, times nocc/n_sampled.
- The per-LMO projection onto AOs, and evaluating φ on the grid, are not counted (both
  small).

## Files

- `dens.py`: the W64 density, two stages.
- `common.py`: shared systems, LMOs and constants.
- `pairs.py`: exact pair energies, with optional column sampling.
- `boxes.py`: supports, boxes and truncation.
- `fftrate.py`: FFT rates.
- `link.py`: the W64 LinK reference.
- `cost.py`: aggregates everything and appends to `results_pairs.jsonl`. Row kinds: `pairs`,
  `target_cut`, `bound_pairs`, `meta`, `boxes`. Each `boxes` row covers both routes and
  h = 1.0 / 1.2.
- `queue*.sh`: run order. Logs: `queue*.log`, `dens.log`, `cost.log`.

Environment: `env.sh` (2 BLAS/rayon threads). Peak RSS was 1.35 GB (W64 boxes). Box load
varied from 2 to 7, so times are ±30%.

Early in the run, a stacked-density `jk` test of mine ran the machine out of memory. Later
runs used `ulimit -v`.
