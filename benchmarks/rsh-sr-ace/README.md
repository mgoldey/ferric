# Compressed short-range exchange benchmark

`run.py MOLECULE {exact|anchor|ace} [--k K]` runs wB97X/def2-SVP on
`testdata/molecules/MOLECULE.xyz` and appends one record to `results.jsonl`
(wall, CPU, box load, iterations, energy, build counts). `table.md` is the
table in the PR and in `site/src/reference/scf-options.md`.

**Measured** (wB97X/def2-SVP, COSX long range on the (10, 14) grid, CSB screening, `benchmarks/rsh-sr-ace/run.py`; linear alkanes of `testdata/molecules`, 4 threads on an otherwise idle 4-core box):

| molecule | route | wall (s) | CPU (s) | box load | iters | exact SR | frozen SR | exact LR | failed checks | dE vs exact (Eh) |
|---|---|---|---|---|---|---|---|---|---|---|
| alkane_8 | exact SR + exact LR every iteration | 22 | 75 | 2.7 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_8 | exact SR, LR anchored | 19 | 74 | 3.0 | 13 | 13 | 0 | 2 | 0 | -9.1e-13 |
| alkane_8 | SR ACE (k=3), LR anchored | 14 | 52 | 2.4 | 19 | 7 | 12 | 2 | 1 | -8.0e-12 |
| alkane_32 | exact SR + exact LR every iteration | 290 | 1146 | 4.0 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_32 | exact SR, LR anchored | 249 | 972 | 4.0 | 13 | 13 | 0 | 2 | 1 | +9.1e-12 |
| alkane_32 | SR ACE (k=3), LR anchored | 190 | 730 | 3.9 | 20 | 8 | 12 | 2 | 2 | +5.3e-11 |

The exact-every-iteration row is the reference for the energy difference. Runs used 4 threads on an otherwise idle 4-core box (load about 4 is the run itself). The anchored route needs 13 iterations where the exact one needs 10 because the SCF runs on the anchor until it is set, and the compressed route 19 to 20 because frozen builds converge more slowly per iteration; what it saves is exact short-range builds, 8 of the 20 iterations on C32 (2 failed checks, each followed by a new exact check build). On C32 the 13 exact SR builds of the anchored route become 8, and the wall time falls from 249 s to 190 s (CPU 972 s to 730 s), against 290 s (CPU 1146 s) for exact exchange every iteration, at an energy difference of 5e-11 Eh.
