# Compressed short-range exchange benchmark

`run.py MOLECULE {exact|anchor|ace} [--k K]` runs wB97X/def2-SVP on
`testdata/molecules/MOLECULE.xyz` and appends one record to `results.jsonl`
(wall, CPU, box load, iterations, energy, build counts). `table.md` is the
table in the PR and in `site/src/methods/scf.md`.

**Measured** (wB97X/def2-SVP, COSX long range on the (10, 14) grid, CSB screening, `benchmarks/rsh-sr-ace/run.py`; linear alkanes of `testdata/molecules`, 4-core box shared with other jobs, so wall times carry the box load and CPU time is the steadier column):

| molecule | route | wall (s) | CPU (s) | box load | iters | exact SR | frozen SR | exact LR | failed checks | dE vs exact (Eh) |
|---|---|---|---|---|---|---|---|---|---|---|
| alkane_8 | exact SR + exact LR every iteration | 85 | 75 | 9.4 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_8 | exact SR, LR anchored | 89 | 75 | 9.1 | 14 | 14 | 0 | 2 | 0 | -5.0e-12 |
| alkane_8 | SR ACE (k=3), LR anchored | 86 | 60 | 10.7 | 20 | 7 | 13 | 5 | 1 | -8.6e-12 |
| alkane_32 | exact SR + exact LR every iteration | 1136 | 1091 | 6.8 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_32 | exact SR, LR anchored | 708 | 819 | 8.1 | 14 | 14 | 0 | 2 | 0 | -1.8e-12 |
| alkane_32 | SR ACE (k=3), LR anchored | 385 | 586 | 4.0 | 19 | 7 | 12 | 2 | 0 | +5.0e-10 |

The exact-every-iteration row is the reference for the energy difference. The anchored route needs 14 iterations where the exact one needs 10 because the SCF runs on the anchor until it is set, and the compressed route 19 to 20 because frozen builds converge more slowly per iteration; what it saves is exact builds, 7 of the 19 iterations being exact short-range builds on C32. The C8 run spent one failed check (5 exact long-range builds); the C32 run none. The 14 exact SR builds of the anchored route become 7, and the wall time of C32 falls from 708 s to 385 s (CPU 819 s to 586 s) at an energy difference of 5e-10 Eh.
