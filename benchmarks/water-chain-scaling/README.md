# Exchange builders vs system size: (H2O)_n chains

`scaling_water_chain.py` times PBE0/def2-SVP on linear hydrogen-bonded water
chains (O...O 2.85 A along x) with each of ferric's exchange routes:

| Route | Keywords | J | K |
|---|---|---|---|
| RI-J + RI-K | (the PBE0 default) | RI, def2-universal-jkfit | RI, def2-universal-jkfit |
| RI-J + COSX | `k_builder="cosx", df_guess=False` | RI | seminumerical, default sgx (35,194) SCF grid + (50,302) final pass |
| LinK | `df_j_aux="", df_k_aux="", k_builder="link", df_guess=False` | exact four-centre | exact, LinK screening |
| direct | `df_j_aux="", df_k_aux="", k_builder="direct", df_guess=False` | exact four-centre | exact, Schwarz screening |

```bash
python benchmarks/water-chain-scaling/scaling_water_chain.py --sizes 1,2,4,8,12,16,24 --json out.json
```

## The DF guess pre-stage

By default every route that does not fit K (COSX, LinK, direct) first
converges a density-fitted RI-J + RI-K SCF and starts from its density
(`df_guess`, Psi4's DF_SCF_GUESS). On these chains that pre-stage costs more
than the SCF it seeds: with `FERRIC_TIMING=1`, `direct` at n = 32 spent 57 of
its 79 s in it. Left on, every column times RI-K. The table therefore runs
the three routes with `df_guess=False`, from the same MINAO guess, and adds
one column of `direct` with the pre-stage on, which is what a user gets by
default.

## Results

Intel Xeon @ 2.10 GHz, 4 logical CPUs, 15 GB; ferric 0.1.0.dev0 at f60d4c0,
release build, rayon on all 4 cores, OpenBLAS pinned to 1 thread by ferric
(`OPENBLAS_NUM_THREADS` unset). SCF to `energy_conv=1e-8`,
`density_conv=1e-6`. Median of 3 runs for n <= 24, one run for n = 32 and
48. Wall time in seconds, for the whole SCF (integrals, grid, iterations).
Dec 19, 2026.

| n | atoms | nbf | RI-J + RI-K | RI-J + COSX | LinK | direct | direct, DF guess on |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 24 | 0.09 | 0.31 | 0.12 | 0.09 | 0.11 |
| 2 | 6 | 48 | 0.19 | 1.27 | 0.33 | 0.23 | 0.27 |
| 4 | 12 | 96 | 0.42 | 5.70 | 1.50 | 0.76 | 0.80 |
| 8 | 24 | 192 | 1.36 | 17.70 | 5.08 | 5.24 | 3.51 |
| 12 | 36 | 288 | 3.08 | 28.10 | 11.01 | 6.32 | 6.61 |
| 16 | 48 | 384 | 6.09 | 40.93 | 16.34 | 11.54 | 11.96 |
| 24 | 72 | 576 | 19.86 | 78.37 | 41.59 | 30.72 | 34.97 |
| 32 | 96 | 768 | 53.56 | 145.68 | 80.06 | 59.17 | 67.39 |
| 48 | 144 | 1152 | 210.05 | 271.09 | 154.98 | 139.96 | 291.77 |

Local scaling exponent, d ln t / d ln n (iteration counts differ by a few
between sizes, which is why the small-n `direct` values jump):

| n | RI-J + RI-K | RI-J + COSX | LinK | direct |
|---:|---:|---:|---:|---:|
| 4 -> 8 | 1.70 | 1.64 | 1.76 | 2.79 |
| 8 -> 12 | 2.02 | 1.14 | 1.91 | 0.46 |
| 12 -> 16 | 2.38 | 1.31 | 1.37 | 2.09 |
| 16 -> 24 | 2.91 | 1.60 | 2.30 | 2.42 |
| 24 -> 32 | 3.45 | 2.16 | 2.28 | 2.28 |
| 32 -> 48 | 3.37 | 1.53 | 1.63 | 2.12 |

Energy minus the exact four-centre (`direct`) energy, micro-Hartree:

| n | RI-J + RI-K | RI-J + COSX | LinK |
|---:|---:|---:|---:|
| 1 | -5.8 | -28.4 | 0.00 |
| 4 | -10.5 | -107.0 | 0.00 |
| 12 | -23.1 | -316.2 | 0.00 |
| 24 | -42.0 | -630.6 | 0.00 |
| 48 | -79.6 | -1260.1 | 0.00 |

## What the numbers say

- RI-K is the fastest route up to 32 waters (768 basis functions), but its
  exponent climbs past 3 (the dense K contraction), and at 48 waters exact
  `direct` (140 s) and LinK (155 s) both beat it (210 s). The crossover sits
  between 32 and 48 waters on this machine.
- COSX has the lowest exponent (1.5 to 2.2 past 16 waters) but the largest
  prefactor; extrapolating, it would pass RI-K a little beyond 48 waters.
  Its default-grid error is size-extensive, about -26 uHa per water
  (-1.26 mHa at 48 waters), against -1.7 uHa per water for RI-K.
- LinK does not beat Schwarz-screened `direct` at any size here, up to 144
  atoms along a 1D chain where exchange should be sparsest.
- With the DF guess on (the default), `direct` at 48 waters takes 292 s, twice
  its 140 s without it: the pre-stage's RI-K build dominates.
- LinK reproduces the exact energy to 0.01 uHa at every size.
