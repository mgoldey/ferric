# Default XC grid

Why ferric's default Kohn-Sham grid is 75 x 302 (`nwchem-radial` pruning,
1e-14 weight cut) on the SSF partition (150 x 434 for a meta-GGA), what each costs, and why ferric's
Becke-partition PBE0 energies differ from PySCF's and Psi4's defaults by about
1 uHa per water even on a matched grid.

The first two tables below were measured on the Becke partition (the default
until Dec 2026), before the partition section.

## Grid error and cost

`grid_ladder.py`, PBE0/def2-SVP, ferric's default J/K (RI-J and RI-K with
def2-universal-jkfit), SCF energy 1e-10. Error is the energy minus the same
molecule on a flat, uncut 150 x 974 grid, in uHa. Every grid except defgrid3 is
`nwchem-radial` (50 radial shells for H, 66 for C-Ne).

| System | Atoms | 75x110 (old default) | 75x302 (new default) | 75x434 | defgrid3 |
|:---|---:|---:|---:|---:|---:|
| H2O | 3 | +2.35 | -0.24 | +0.04 | +0.09 |
| (H2O)2 | 6 | -40.46 | +0.86 | -0.02 | +0.18 |
| Benzene | 12 | -353.67 | -2.58 | +1.12 | -1.09 |
| (H2O)8 | 24 | +106.36 | -3.52 | -1.68 | -0.03 |
| Caffeine | 24 | +18.78 | -25.54 | +6.12 | -0.93 |
| Aspirin | 21 | +272.90 | +11.90 | +2.48 | +0.01 |

Caffeine's small 75x110 error is a cancellation; aspirin, of the same size, is
273 uHa off on that grid. The flat 75x302 grid sits within 0.2 uHa of the
pruned one on every row, and 99x302 matches 75x302 to 0.1 uHa on caffeine, so
the remaining error is angular.

SCF wall time, seconds, median of 3 after a warm-up (4 threads, Intel Xeon
@ 2.30 GHz VM). Aspirin's runs shared the machine with a build, so it has no
timing row.

| System | 75x110 (old) | 75x302 (new) | new / old | 75x434 | defgrid3 |
|:---|---:|---:|---:|---:|---:|
| H2O | 0.071 | 0.109 | 1.54 | 0.139 | 0.128 |
| (H2O)2 | 0.146 | 0.211 | 1.45 | 0.298 | 0.261 |
| Benzene | 0.538 | 0.974 | 1.81 | 1.142 | 1.161 |
| (H2O)8 | 1.248 | 2.013 | 1.61 | 2.516 | 2.292 |
| Caffeine | 4.034 | 6.296 | 1.56 | 7.563 | 7.396 |

Grid points (default weight cut):

| System | 75x110 (old) | 75x302 (new) | 75x434 | defgrid3 |
|:---|---:|---:|---:|---:|
| H2O | 13,914 | 32,808 | 45,846 | 39,418 |
| (H2O)2 | 27,423 | 64,652 | 90,188 | 77,928 |
| Benzene | 54,826 | 127,778 | 177,502 | 162,982 |
| (H2O)8 | 107,817 | 253,146 | 352,814 | 306,377 |
| Caffeine | 109,613 | 252,074 | 349,623 | 332,608 |

75 x 302 is the class of PySCF's level-3 default (H 50 x 302, C-Ne 75 x 302,
NWChem pruning). With exact J/K, ferric's new default is 0.2, 0.7 and 2.7 uHa
from PySCF's default on H2O, (H2O)2 and benzene (the old one: 2.4, 41 and
354 uHa). For tighter energies set `grid_angular = 434`, or
`grid_prune = "defgrid3"` (ORCA's DEFGRID3, which fixes its own sizes).

## Becke vs SSF partition

`grid_partition` chooses how the grid's points are shared among the atoms:
`"becke"` (Becke 1988) or `"ssf"` (Stratmann, Scuseria and Frisch, the
default). Both use Becke's atomic-size adjustment. ferric's SSF energies
match PySCF's `grids.becke_scheme = stratmann` (with
`radii_adjust = becke_atomic_radii_adjust`) to 1e-10 Ha on H2O, (H2O)2 and
benzene (PBE0/def2-SVP, exact J/K, flat 75 x 302), as its Becke ones match
`original_becke`.

PBE0/def2-SVP on the default 75 x 302 grid, ferric's default J/K; errors
against a flat 150 x 974 grid on the Becke partition, in uHa:

| System | Atoms | SSF - Becke | Becke error | SSF error |
|:---|---:|---:|---:|---:|
| H2O | 3 | +0.10 | -0.24 | -0.14 |
| (H2O)2 | 6 | +0.04 | +0.86 | +0.90 |
| Benzene | 12 | +2.61 | -2.58 | +0.03 |
| n-Butane, anti | 14 | +12.68 | +35.1 | +47.7 |
| n-Butane, gauche | 14 | +4.68 | +18.3 | +22.9 |
| Aspirin | 21 | +2.03 | +11.9 | +13.9 |
| (H2O)8 | 24 | +0.69 | -3.5 | -2.8 |
| Caffeine | 24 | -8.13 | -25.5 | -33.7 |
| (H2O)16 | 48 | +1.40 | | |
| (H2O)32 | 96 | +2.83 | | |

The switch moves each energy by less than the grid's own error. Relative
energies move less: the water dimer's binding energy (against its two
monomers at the dimer geometry) by 0.2 uHa, and butane's gauche-anti gap by
8.0 uHa (742 against 750 uHa; 766 on the fine grid). Analytic gradients move
by at most 1.5e-5 (water dimer, benzene) and 2.8e-5 Ha/Bohr (anti butane),
and the SSF gradient matches central finite differences (1e-3 Bohr) of the
SSF energy to 3.5e-7 Ha/Bohr on the water dimer, as the Becke gradient does.
Butane is RDKit ETKDG + MMFF (seed 3) with the C-C-C-C dihedral held at 180
and 65 degrees.

Grid-weight time (`FERRIC_TIMING=1`, `xc:becke_grid`), water chains, 4
threads, on a machine shared with a test run (absolute times are high; the
ratio is the point):

| Waters | Atoms | Grid | Becke (s) | SSF (s) |
|---:|---:|:---|---:|---:|
| 16 | 48 | default 75 x 302 | 1.98 | 0.37 |
| 16 | 48 | flat 75 x 302 | 3.15 | 0.62 |
| 32 | 96 | default 75 x 302 | 10.66 | 1.22 |
| 32 | 96 | flat 75 x 302 | 18.92 | 1.76 |

SSF's cells are exactly zero away from their atom, so each cell stops after
its factor with the atom nearest the point (#811's prescreen) and the cost
per point is about linear in the atom count.

## The ~1 uHa per water offset from PySCF and Psi4

`benchmarks/crosscode` found ferric's PBE0 on a chain of waters 2.85 A apart,
on a flat 75 x 302 grid in every code, 0.2, 1.2, 3.5, 8.2 and 17.6 uHa below
PySCF and Psi4 for 1, 2, 4, 8 and 16 waters (NWChem within 2.5 uHa of them).

The cause is the atomic-size adjustment of the Becke partition. ferric uses
Becke's own (chi = R_A / R_B with Bragg-Slater radii, PySCF's
`becke_atomic_radii_adjust`). PySCF's default, `treutler_atomic_radii_adjust`,
and Psi4's default use chi = sqrt(R_A / R_B), which moves the O-H boundary
less. `partition_adjust_pyscf.py` runs PySCF both ways (exact J/K):

| (H2O)n, flat 75x302 | PySCF, Becke adjustment | PySCF, Treutler adjustment (default) | ferric (exact J/K) |
|:---|---:|---:|---:|
| 1 | -76.2762517423 | -76.2762515073 | -76.27625174 |
| 2 | -152.5571006165 | -152.5570993918 | -152.55710062 |
| 4 | -305.1222776121 | -305.1222740701 | -305.12227761 |

(ferric's column is `benchmarks/crosscode`, printed to 1e-8.) With the Becke
adjustment PySCF reproduces ferric to 0.01 uHa, so the offset is the scheme,
not a defect. Neither scheme is the more accurate one. For (H2O)4 against the
200 x 1202 limit (-305.1222762420 Becke, -305.1222762455 Treutler), the Becke
partition is 1.37 uHa low on 75 x 302 and the Treutler one 2.18 uHa high; on
99 x 590 they are -0.09 and -0.03 uHa. ferric keeps Becke's adjustment: the
cDFT populations are defined on this partition (book section on the Becke
partition), and `benchmarks/crosscode` already matches it on the PySCF side.
The SSF partition uses the same Becke adjustment.

## Run

    RAYON_NUM_THREADS=4 python benchmarks/xc-grid/grid_ladder.py --json grid.json
    for xc in r2scan scan tpss; do
      python benchmarks/xc-grid/grid_ladder.py --functional $xc --reference-radial 200 \
        --grids 75x302,75x434,150x434 --systems "H2O,(H2O)2,Benzene" --json grid-$xc.json
    done
    python benchmarks/xc-grid/partition_adjust_pyscf.py --n 1,2,4 --ladder   # needs PySCF
