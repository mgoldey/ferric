| molecule | route | wall (s) | CPU (s) | box load | iters | exact SR | frozen SR | exact LR | failed checks | dE vs exact (Eh) |
|---|---|---|---|---|---|---|---|---|---|---|
| alkane_8 | exact SR + exact LR every iteration | 22 | 75 | 2.7 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_8 | exact SR, LR anchored | 19 | 74 | 3.0 | 13 | 13 | 0 | 2 | 0 | -9.1e-13 |
| alkane_8 | SR ACE (k=3), LR anchored | 14 | 52 | 2.4 | 19 | 7 | 12 | 2 | 1 | -8.0e-12 |
| alkane_32 | exact SR + exact LR every iteration | 290 | 1146 | 4.0 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_32 | exact SR, LR anchored | 249 | 972 | 4.0 | 13 | 13 | 0 | 2 | 1 | +9.1e-12 |
| alkane_32 | SR ACE (k=3), LR anchored | 190 | 730 | 3.9 | 20 | 8 | 12 | 2 | 2 | +5.3e-11 |
