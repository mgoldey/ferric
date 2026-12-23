# Cross-code timings: ferric, PySCF, Psi4, NWChem

Water chain (H2O)_n, n = 1, 2, 4, 8, 16, the launch pack's geometry (one water
at the origin, copies 2.85 Å apart along x; the parity/scaling thread uses the
same chain). def2-SVP, 24 basis functions per water.

## Energy parity

`tools/compare.py` runs H2O, (H2O)2 and benzene x RHF, PBE0 and RI-MP2
(def2-SVP) in all four codes, with every energy-moving setting matched:

- RHF, PBE0 and the RI-MP2 reference: exact four-centre J and K.
- PBE0: a flat (unpruned) 75 x 302 grid on the Becke partition. ferric sets
  `grid_partition = "becke"` (its default is SSF); PySCF sets
  `radii_adjust = becke_atomic_radii_adjust`.
- RI-MP2: the def2-SVP RI fit set, all electrons correlated. NWChem does not
  ship that set, so its inputs carry it, and they run `task rimp2`.
- SCF: energy 1e-10 (NWChem's RHF: gradient 1e-8).

```bash
make parity                      # image build included; results in out/
```

It fails if a run fails or a code's energy differs from ferric's by more than
1 uHa (RHF), 15 uHa (PBE0) or 5 uHa (RI-MP2).
`.github/workflows/crosscode.yml` runs it on main, nightly and on each release,
then times water chains of n = 1, 2, 4 and 8 (`make ci-timings`). It uploads
every input and output as an artifact. A manual run can ask for n up to 32.

E(code) - E(ferric) in uHa (2026-12-22, the Docker image):

| System | Method | ferric (Ha) | pyscf | psi4 | nwchem |
|:---|:---|---:|---:|---:|---:|
| H2O | RHF | -75.96096983 | +0.0000 | +0.0000 | -0.0038 |
| (H2O)2 | RHF | -151.93112512 | +0.0000 | +0.0000 | -0.0067 |
| Benzene | RHF | -230.53554833 | +0.0000 | +0.0001 | -0.0117 |
| H2O | PBE0 | -76.27628330 | +0.0000 | +0.1298 | +0.0932 |
| (H2O)2 | PBE0 | -152.56554874 | -0.0002 | -0.5814 | -1.5406 |
| Benzene | PBE0 | -231.80197849 | -0.0001 | +3.0484 | -6.3301 |
| H2O | RI-MP2 | -76.16452822 | -0.0004 | +0.0001 | +0.0007 |
| (H2O)2 | RI-MP2 | -152.34094243 | -0.0006 | +0.0005 | +0.0019 |
| Benzene | RI-MP2 | -231.33330698 | +0.0018 | +0.0211 | +0.0059 |

## Setup

- Machine: 4-core Intel Xeon @ 2.30 GHz VM, 15 GB RAM, Ubuntu 24.04. Each run is
  one process with 4 threads (ferric `RAYON_NUM_THREADS=4`; PySCF and Psi4
  `OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=4`; NWChem 4 MPI ranks,
  1 thread each). Runs were sequential, never two at once.
- Versions: ferric 0.1.0rc15 (PyPI wheel, CLI), PySCF 2.15.1 (PyPI, its own
  scipy-openblas), Psi4 1.3.2 and NWChem 7.2.2 (Ubuntu packages, linked to
  Ubuntu's OpenBLAS 0.3.26 pthread build). The Ubuntu packages first ran on
  Netlib reference BLAS; those numbers were thrown away and rerun on OpenBLAS.
- Timing: wall time of the whole process, start-up included. Median of 3 runs
  when a run took under 20 s, one run otherwise.
- Matched settings: PBE0, flat 75 radial × 302 Lebedev grid in every code
  (no pruning), SCF energy 1e-8 and density 1e-7 (PySCF: energy 1e-8, gradient
  3e-5). Density fitting with def2-universal-JKFIT (Psi4's def2-svp-jkfit file
  is that set), MP2 fit def2-SVP-RI, all electrons correlated.
- Exact J/K is each code's usual exact route: ferric direct, PySCF in-core
  four-index, Psi4 PK (direct in the inputs for n ≥ 16, see the notes), NWChem direct. NWChem has no DF-K or def2-SVP-RI fit set
  in its library, so it appears only in the exact-J/K table.

## Results (2026-12-19)

### PBE0/def2-SVP, exact four-centre J/K

Wall time per run, seconds (whole process, 4 threads; median of 3 under 20 s):

| n | atoms | nbf | ferric | pyscf | psi4 | nwchem |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 24 | 0.37 | 1.88 | 0.81 | 0.69 |
| 2 | 6 | 48 | 0.93 | 3.61 | 1.16 | 0.96 |
| 4 | 12 | 96 | 2.34 | 9.50 | 3.87 | 2.00 |
| 8 | 24 | 192 | 7.42 | 24.49 | 19.38 | 5.32 |
| 16 | 48 | 384 | 20.34 | 63.55 | 513.24 | 16.59 |

Time relative to ferric (x slower):

| n | pyscf | psi4 | nwchem |
|---:|---:|---:|---:|
| 1 | 5.1 | 2.2 | 1.9 |
| 2 | 3.9 | 1.2 | 1.0 |
| 4 | 4.1 | 1.7 | 0.9 |
| 8 | 3.3 | 2.6 | 0.7 |
| 16 | 3.1 | 25.2 | 0.8 |

Local scaling exponent d ln t / d ln n:

| n | ferric | pyscf | psi4 | nwchem |
|---:|---:|---:|---:|---:|
| 1->2 | 1.34 | 0.94 | 0.52 | 0.48 |
| 2->4 | 1.33 | 1.40 | 1.74 | 1.05 |
| 4->8 | 1.66 | 1.37 | 2.33 | 1.42 |
| 8->16 | 1.46 | 1.38 | 4.73 | 1.64 |

Energy minus ferric's, µHa:

| n | ferric (Ha) | pyscf | psi4 | nwchem |
|---:|---:|---:|---:|---:|
| 1 | -76.27625174 | +0.2 | -0.2 | -0.1 |
| 2 | -152.55710062 | +1.2 | +1.0 | +0.9 |
| 4 | -305.12227761 | +3.5 | +3.5 | +3.3 |
| 8 | -610.25450910 | +8.2 | +8.3 | +7.1 |
| 16 | -1220.51972030 | +17.6 | +17.7 | +15.1 |

### PBE0/def2-SVP, J/K density-fitted (def2-universal-JKFIT)

Wall time per run, seconds (whole process, 4 threads; median of 3 under 20 s):

| n | atoms | nbf | ferric | pyscf | psi4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 24 | 0.23 | 1.91 | 0.89 |
| 2 | 6 | 48 | 0.55 | 3.68 | 1.30 |
| 4 | 12 | 96 | 1.44 | 10.21 | 3.81 |
| 8 | 24 | 192 | 3.76 | 26.03 | 14.48 |
| 16 | 48 | 384 | 12.13 | 71.89 | 47.47 |

Time relative to ferric (x slower):

| n | pyscf | psi4 |
|---:|---:|---:|
| 1 | 8.4 | 3.9 |
| 2 | 6.6 | 2.3 |
| 4 | 7.1 | 2.6 |
| 8 | 6.9 | 3.9 |
| 16 | 5.9 | 3.9 |

Local scaling exponent d ln t / d ln n:

| n | ferric | pyscf | psi4 |
|---:|---:|---:|---:|
| 1->2 | 1.28 | 0.94 | 0.55 |
| 2->4 | 1.38 | 1.47 | 1.55 |
| 4->8 | 1.38 | 1.35 | 1.93 |
| 8->16 | 1.69 | 1.47 | 1.71 |

Energy minus ferric's, µHa:

| n | ferric (Ha) | pyscf | psi4 |
|---:|---:|---:|---:|
| 1 | -76.27625756 | +0.2 | -0.2 |
| 2 | -152.55710770 | +1.2 | +1.0 |
| 4 | -305.12228807 | +3.5 | +3.5 |
| 8 | -610.25452592 | +8.2 | +8.3 |
| 16 | -1220.51974966 | +17.6 | +17.7 |

### RI-MP2/def2-SVP on DF-HF (all electrons)

Wall time per run, seconds (whole process, 4 threads; median of 3 under 20 s):

| n | atoms | nbf | ferric | pyscf | psi4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 24 | 0.09 | 0.69 | 0.81 |
| 2 | 6 | 48 | 0.11 | 0.73 | 1.09 |
| 4 | 12 | 96 | 0.21 | 2.78 | 1.86 |
| 8 | 24 | 192 | 0.96 | 6.34 | 5.50 |
| 16 | 48 | 384 | 9.90 | 34.41 | 27.28 |

Time relative to ferric (x slower):

| n | pyscf | psi4 |
|---:|---:|---:|
| 1 | 7.2 | 8.5 |
| 2 | 6.5 | 9.7 |
| 4 | 13.5 | 9.0 |
| 8 | 6.6 | 5.7 |
| 16 | 3.5 | 2.8 |

Local scaling exponent d ln t / d ln n:

| n | ferric | pyscf | psi4 |
|---:|---:|---:|---:|
| 1->2 | 0.24 | 0.08 | 0.43 |
| 2->4 | 0.88 | 1.94 | 0.77 |
| 4->8 | 2.22 | 1.19 | 1.56 |
| 8->16 | 3.36 | 2.44 | 2.31 |

Energy minus ferric's, µHa:

| n | ferric (Ha) | pyscf | psi4 |
|---:|---:|---:|---:|
| 1 | -76.16440682 | -0.0 | -0.0 |
| 2 | -152.33231838 | -0.1 | +0.0 |
| 4 | -304.67168451 | -0.0 | +0.0 |
| 8 | -609.35222375 | -0.1 | +0.1 |
| 16 | -1218.71401375 | -0.2 | +0.1 |


## NWChem rerun, exact J/K (2026-12-20)

A second side-by-side run of exact-integral PBE0 against NWChem, after the
one-pass LinK J/K build and the exact J/K fold (#812 and #816). ferric was
built from source at the head of #816 (stacked on #812), with libint2 2.13.1,
libxc 7.0.0 and Ubuntu's OpenBLAS. Same VM class as above (4-core Xeon
@ 2.30 GHz, 15 GB), runs one at a time, interleaved between the codes.

Inputs: `inputs/pbe0-exact-link/ferric/` (the exact inputs plus
`k_builder = "link"` and `df_guess = false`) and `inputs/pbe0-exact/nwchem/`.
Every run is in `results-nwchem-rerun.json`.

| Water chain | ferric, LinK, no DF pre-stage (s) | NWChem 7.2.2 (s) | ferric, defaults (s) |
|---|---:|---:|---:|
| (H2O)16, 48 atoms, 384 bf | 14.45 (14.28, 14.45, 14.75) | 15.91 (15.75, 15.91, 18.27) | 16.92 |
| (H2O)32, 96 atoms, 768 bf | 56.63 (55.34, 56.63, 56.92) | 57.46 (56.05, 57.46, 58.17) | 86.76 |

Median first, then every run. "Defaults" is `inputs/pbe0-exact/ferric/`
on the same build: `direct` exchange and the density-fitted pre-stage, one
run each.

- At 48 atoms ferric was faster in every run, by about 9% at the median.
- At 96 atoms the two are level: the run ranges overlap.
- ferric screens at Schwarz 1e-12 and takes 12 SCF iterations; NWChem sets
  its Schwarz threshold to 1e-9 from the energy target and takes 10.
- Energies: ferric -2441.0504461 Ha, NWChem -2441.0504151 Ha at 96 atoms
  (31 µHa, the grid difference noted above).
- A run of the same comparison on another VM of the same class by the
  Fock-build work measured 62.9 s against 68.2 s at 96 atoms; machine-to-machine
  spread is of that order, so compare codes on one machine.

To repeat it with a source build of ferric (see "Reproducing" below):
`FERRIC_BIN=/path/to/ferric python3 tools/run_nwchem_compare.py inputs rerun.json pbe0-exact-link`.

## NWChem rerun with `k_builder = "link"` and the DF-guess cost check (2026-12-20)

#819 made the DF-guess pre-stage skip itself when it would not pay. The same
comparison on a local merge of #812, #816 and #819, alternating with NWChem on
the same VM. That development build ran LinK for `inputs/pbe0-exact/ferric/`,
which does not name a builder; no release does. These timings are therefore
those of `k_builder = "link"`, which a current build needs in the input. Every run is in `results-nwchem-defaults.json`.

| Water chain | ferric, `k_builder = "link"` (s) | NWChem 7.2.2 (s) |
|---|---:|---:|
| (H2O)16, 48 atoms | 13.19 (12.83, 13.19, 15.51) | 16.16 (15.99, 16.16, 20.03) |
| (H2O)32, 96 atoms | 57.30 (55.28, 57.30, 58.13) | 61.37 (60.93, 61.37, 61.40) |

ferric was faster in every run at both sizes. At 48 atoms it runs
the density-fitted pre-stage (12 fitted iterations) and then 5 exact ones;
at 96 atoms it skips the pre-stage (estimated work ratio 608, above the
skip threshold of 500) and runs 12 exact iterations. Energies are those of
the runs above. NWChem ran about 4 s slower here than in the previous
section on the same inputs, so only same-session comparisons count.

ferric's 96-atom input is `inputs/pbe0-exact/ferric/w32.toml`, the same
settings as the smaller exact inputs. To repeat it, add `k_builder = "link"`
to `[scf]` in those inputs (the `pbe0-exact-link` inputs also turn the
pre-stage off):
`FERRIC_BIN=/path/to/ferric python3 tools/run_nwchem_compare.py inputs defaults.json`.

## Notes on the numbers

- **Psi4 exact J/K at n = 16 is not representative.** With 12 GB requested it
  was killed for lack of memory; at 6 GB Psi4 switched from in-core PK to its
  out-of-core reordering PK and took 513 s. Its n ≤ 8 numbers are in-core.
  The committed Psi4 exact inputs for n ≥ 16 now ask for `scf_type direct`
  instead (at n = 32 PK needs about 350 GB of disk), so they no longer
  reproduce that 513 s; no direct timing is recorded here yet.
- **DFT energies:** on the same nominal 75 × 302 grid, PySCF, Psi4 and NWChem
  agree with each other to about 2.5 µHa at 48 atoms, and ferric is about
  1.1 µHa per water lower (17.6 µHa at n = 16). Turning off ferric's grid
  weight cutoff changes nothing (n = 4: same energy to 1e-10 Ha), so the
  difference is in the grid construction itself (radial mapping or Becke
  partition), not a bug in J/K. RI-MP2 energies agree within 0.2 µHa.
- **RI-MP2 scaling:** ferric is 6 to 13 times faster than PySCF and Psi4
  through n = 8, but its time grows faster from n = 8 to 16 (exponent 3.4
  against 2.3 to 2.4), so the lead falls to about 3× at 48 atoms.
- **Exact J/K:** NWChem's direct SCF is the fastest exact route from 12 atoms
  up (0.7 to 0.9 of ferric's time). ferric's own default for KS-DFT is RI-J +
  RI-K, the DF table.

## Reproducing

1. ferric. The 2026-12-19 tables used the PyPI wheel:
   `pip install ferric==0.1.0rc15` puts the `ferric` CLI on the path. The two
   NWChem reruns used a source build with the commits named in each section
   (or `main` once #812, #816 and #819 have merged), built as the top-level
   README says: `scripts/install-libint.sh ~/.local/libint2-2.13.1`,
   `export LIBINT2_PREFIX=~/.local/libint2-2.13.1`, `cargo build --release`;
   then `FERRIC_BIN=target/release/ferric`.
2. PySCF 2.15.1: `pip install pyscf==2.15.1`; set `PYSCF_PY` to that Python.
3. Psi4 1.3.2 and NWChem 7.2.2 on Ubuntu 24.04:
   `apt install psi4 nwchem libopenblas0-pthread`. Check with
   `update-alternatives --display libblas.so.3-x86_64-linux-gnu` that
   OpenBLAS, not the reference BLAS, is selected. NWChem runs under
   `mpirun -np 4` with `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`.
4. From this folder, regenerate the inputs if you like (`python3 tools/gen_inputs.py inputs`
   writes exactly the files committed here), then run
   `python3 tools/run_timings.py` for the scaling tables and
   `python3 tools/run_nwchem_compare.py` for the two NWChem reruns. Each run is one
   process with 4 threads, and nothing else should run at the same time.
5. Compare against `results.json`, `results-nwchem-rerun.json` and
   `results-nwchem-defaults.json`. Only timings from one machine and one
   session compare; energies should agree to the digits recorded.

### In Docker

`Dockerfile` and `Makefile` here package the same harness. The image differs
from the setup above in one way that matters for the tables: Psi4 is 1.11 from
conda-forge (linked to MKL), not Ubuntu's 1.3.2 on OpenBLAS, so its Psi4
timings are a different series from the 2026-12-19 ones. NWChem is Ubuntu
24.04's package and PySCF is the version pinned in `uv.lock`.

- `make extract-ferric` builds the `ferric-payload` stage of the repository's
  top-level `Dockerfile` and writes the ferric binary, libint2 and libxc into
  `ferric/`. `JOBS=n` caps the compile jobs.
- `make build` builds the harness image around that payload.
- `make smoke` runs every code on one water with one thread (seconds).
- `make benchmarks` runs the full set. `THREADS`, `NS`, `CASES`, `CODES`,
  `RESULTS` and `TIMEOUT` (seconds per run, default 7200) are make variables.
  A run that fails or times out is recorded with `"ok": false` and is run
  again the next time; a finished row is skipped.

The container runs as the calling user with an 8 GB `/dev/shm` (NWChem at 96
atoms aborts in Docker's default 64 MB).

Run outputs (ferric's `.jsonl` event logs, NWChem scratch files, `.log` and
`.out` files, `logs/`) land beside the inputs and are ignored by git.

## Files

- `inputs/<case>/<code>/w<n>.*`: one input per code, case and size (n = 1 to
  16 for every case; `pbe0-exact` also has n = 32, 96 atoms, for every code;
  `pbe0-exact-link` is ferric only, n = 16 and 32), written by
  `tools/gen_inputs.py` (rerunning it reproduces this folder exactly). ferric
  `.toml` + `.xyz` (`ferric w8.toml`), PySCF `.py`, Psi4 `.in`
  (`psi4 -n 4 w8.in w8.out`), NWChem `.nw` (`mpirun -np 4 nwchem w8.nw`).
- ORCA (`.inp`), Q-Chem (`.qcin`) and Gaussian (`.gjf`, exact J/K only) inputs
  are written for the same cases but were **not run**: those codes need
  registration or a license. Their keywords follow each code's manual and have
  not been checked against a run.
- `results.json`: every timing and energy behind the tables.
- `python3 tools/run_timings.py inputs results.json CASES CODES NS --repeat-under 20`
  runs them (`FERRIC_BIN`, `PYSCF_PY` and `PSI4_CMD` override the commands; on
  Ubuntu 24.04 with a newer default Python, `PSI4_CMD="python3.12 /usr/bin/psi4"`).
  It skips rows already in the results file.
- `python3 tools/run_nwchem_compare.py inputs out.json [pbe0-exact|pbe0-exact-link]`
  runs the two NWChem reruns: 48 and 96 atoms, 3 rounds, ferric then NWChem
  in each round (`FERRIC_BIN` and `NWCHEM_CMD` override the commands).
- `python3 tools/summarize.py results.json` prints the timing tables.
- `inputs/parity/<method>/<code>/`: the energy-parity inputs, also written by
  `tools/gen_inputs.py`; `python3 -m unittest discover -s tools` checks that
  the committed files match it. `tools/compare.py inputs OUTDIR` keeps each
  run's inputs and outputs under `OUTDIR/runs/`.

The PySCF inputs here differ from the ones that ran only in layout (imports
first, unused imports removed, the `gto.M` call split over lines, for lint);
the calculations are the same. `INTERNAL_SECONDS` in their output now starts
after the imports.
