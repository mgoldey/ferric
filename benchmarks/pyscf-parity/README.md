# ferric vs PySCF: parity and wall time

`compare_pyscf.py` runs the same nine jobs in ferric and PySCF (H2O, (H2O)2
and benzene x RHF, PBE0 and RI-MP2, def2-SVP) with every energy-moving
setting matched, and reports |dE| in micro-Hartree and the wall time of each
code. `.github/workflows/pyscf-parity.yml` runs it nightly and on each
release with `--check`, which fails when a |dE| passes its threshold
(RHF 1 uHa, PBE0 15 uHa, RI-MP2 5 uHa).

```bash
python benchmarks/pyscf-parity/compare_pyscf.py --defaults --json parity.json
```

Needs the `ferric` extension (a release build or the wheel) and `pyscf>=2.10`
in the same environment.

## What is matched

| | ferric | PySCF |
|---|---|---|
| RHF | `run_rhf` default: exact four-centre J and K; `df_guess=False` | `scf.RHF` |
| PBE0 | `run_dft("pbe0", df_j_aux="", df_k_aux="", grid_radial=75, grid_angular=302, grid_prune="none")` | `dft.RKS(xc="pbe0")`, `grids.atom_grid=(75, 302)`, `grids.prune=None`, `grids.radii_adjust=becke_atomic_radii_adjust` |
| RI-MP2 | `run_rimp2(aux=def2-svp-rifit)`: four-centre RHF reference, all electrons correlated | `scf.RHF` then `DFMP2` with `auxbasis="def2-svp-ri"`, no frozen core |
| SCF convergence | `energy_conv=1e-10`, `density_conv=1e-8` | `conv_tol=1e-10`, `conv_tol_grad=1e-6` |

PBE0 is libxc `HYB_GGA_XC_PBEH` in both (libxc 7.0.0 in ferric). The grid
recipe (Treutler-Ahlrichs radial shells, Becke partition with Becke-1988
size adjustment, no pruning) is the one `scripts/gen_pyscf_hybrid_mgga_refs.py`
uses for the committed DFT references. `def2-svp-rifit` and PySCF's
`def2-svp-ri` are the same Weigend RI set.

Without the matching, a comparison of ferric's default PBE0 (density-fitted
J and K) with PySCF's default RKS (exact J/K, another grid), or of ferric's
RI-MP2 with PySCF's DF-MP2 on a `density_fit()` reference, measures those
choices rather than the implementations. The "defaults" table below shows
how large they are.

## Results

Machine: Intel Xeon @ 2.10 GHz, 4 logical CPUs, 15 GB, Ubuntu 24.04,
Python 3.11. ferric 0.1.0.dev0 at f60d4c0 (release build, libint2 2.13.1,
libxc 7.0.0, system OpenBLAS); PySCF 2.15.1 with numpy's scipy-openblas
0.3.31. Each code in its own process on all 4 cores: ferric with rayon over
4 threads and OpenBLAS pinned to 1 inside rayon regions (its default),
PySCF with `OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=4`. Wall time is the
median of 3 runs after one warm-up job and covers integrals, SCF and (for
MP2) the correlation step. Dec 19, 2026.

### Matched settings

| System | Method | ferric (Ha) | abs dE (uHa) | ferric (s) | PySCF (s) |
|:---|:---|---:|---:|---:|---:|
| H2O | RHF | -75.96096983 | 0.0000 | 0.04 | 0.05 |
| H2O | PBE0 | -76.27628330 | 0.0001 | 0.37 | 1.65 |
| H2O | RI-MP2 | -76.16452822 | 0.0004 | 0.07 | 0.06 |
| (H2O)2 | RHF | -151.93112512 | 0.0000 | 0.09 | 0.07 |
| (H2O)2 | PBE0 | -152.56554874 | 0.0001 | 0.96 | 3.82 |
| (H2O)2 | RI-MP2 | -152.34094243 | 0.0005 | 0.15 | 0.17 |
| Benzene | RHF | -230.53554833 | 0.0000 | 1.13 | 3.09 |
| Benzene | PBE0 | -231.80197849 | 0.0001 | 4.38 | 12.51 |
| Benzene | RI-MP2 | -231.33330698 | 0.0020 | 1.14 | 3.13 |

Every row agrees to 2 nano-Hartree or better, 500x inside the tightest
threshold. The thresholds stay where the pack put them; they leave room for
BLAS and thread-count differences on the CI runner.

### Each code's defaults (PBE0)

| System | ferric (Ha) | PySCF (Ha) | abs dE (uHa) | ferric (s) | PySCF (s) |
|:---|---:|---:|---:|---:|---:|
| H2O | -76.27628649 | -76.27628313 | 3.4 | 0.10 | 1.26 |
| (H2O)2 | -152.56559891 | -152.56554939 | 49.5 | 0.21 | 1.83 |
| Benzene | -231.80236941 | -231.80197563 | 393.8 | 0.72 | 7.33 |

ferric's default PBE0 density-fits J and K with def2-universal-jkfit on its
pruned 75x110 grid; PySCF's default RKS is exact J/K on grid level 3. These
rows time what each code does out of the box; their |dE| is the cost of those
different choices, not a parity measure. For benzene the 394 uHa splits as
-351 uHa from ferric's default grid (75x110 pruned, against the flat 75x302
of the matched run) and -40 uHa from fitting J and K; PySCF's level-3 grid
is within 3 uHa of the flat 75x302 one.

Raw output: `parity.json` from `--json` holds every run's wall time.
