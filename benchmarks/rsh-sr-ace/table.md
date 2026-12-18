| molecule | route | wall (s) | CPU (s) | box load | iters | exact SR | frozen SR | exact LR | failed checks | dE vs exact (Eh) |
|---|---|---|---|---|---|---|---|---|---|---|
| alkane_8 | exact SR + exact LR every iteration | 85 | 75 | 9.4 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_8 | exact SR, LR anchored | 89 | 75 | 9.1 | 14 | 14 | 0 | 2 | 0 | -5.0e-12 |
| alkane_8 | SR ACE (k=3), LR anchored | 86 | 60 | 10.7 | 20 | 7 | 13 | 5 | 1 | -8.6e-12 |
| alkane_32 | exact SR + exact LR every iteration | 1136 | 1091 | 6.8 | 10 | 10 | 0 | 10 | 0 | +0.0e+00 |
| alkane_32 | exact SR, LR anchored | 708 | 819 | 8.1 | 14 | 14 | 0 | 2 | 0 | -1.8e-12 |
| alkane_32 | SR ACE (k=3), LR anchored | 385 | 586 | 4.0 | 19 | 7 | 12 | 2 | 0 | +5.0e-10 |
