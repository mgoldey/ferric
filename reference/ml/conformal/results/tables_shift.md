## Chemical-space shift (300 random train/cal splits per scenario), alpha=0.10, model ours_full

| scenario (train/cal/#ID-test/#shifted) | test set | MAE mEh | method | coverage % | 95% CI (mol bootstrap) | median full width mEh | width/MAE | half-width/MAE |
|---|---|---|---|---|---|---|---|---|
| element (12/9/4/6) | in-distribution | 3.97 | abs | 90.1 | [80.1, 97.3] | 20.25 | 5.11 | 2.55 |
| element (12/9/4/6) | in-distribution | 3.97 | norm | 90.0 | [80.9, 97.2] | 15.70 | 3.96 | 1.98 |
| element (12/9/4/6) | in-distribution | 3.97 | rel | 89.6 | [80.6, 96.7] | 15.91 | 4.01 | 2.01 |
| element (12/9/4/6) | in-distribution | 3.97 | npair | 89.0 | [80.2, 96.4] | 16.64 | 4.20 | 2.10 |
| element (12/9/4/6) | in-distribution | 3.97 | cqr | 91.1 | [81.8, 97.9] | 23.01 | 5.80 | 2.90 |
| element (12/9/4/6) | SHIFTED | 3.42 | abs | 92.4 | [83.5, 99.3] | 19.89 | 5.82 | 2.91 |
| element (12/9/4/6) | SHIFTED | 3.42 | norm | 75.8 | [45.1, 94.3] | 13.14 | 3.84 | 1.92 |
| element (12/9/4/6) | SHIFTED | 3.42 | rel | 64.8 | [37.8, 82.5] | 9.74 | 2.85 | 1.42 |
| element (12/9/4/6) | SHIFTED | 3.42 | npair | 62.1 | [35.3, 82.4] | 8.00 | 2.34 | 1.17 |
| element (12/9/4/6) | SHIFTED | 3.42 | cqr | 88.3 | [81.8, 94.9] | 21.45 | 6.27 | 3.14 |
| size (12/9/3/7) | in-distribution | 2.03 | abs | 89.7 | [83.1, 96.1] | 8.79 | 4.32 | 2.16 |
| size (12/9/3/7) | in-distribution | 2.03 | norm | 90.1 | [79.6, 97.2] | 11.32 | 5.57 | 2.79 |
| size (12/9/3/7) | in-distribution | 2.03 | rel | 90.7 | [80.5, 97.7] | 13.58 | 6.68 | 3.34 |
| size (12/9/3/7) | in-distribution | 2.03 | npair | 91.1 | [82.0, 97.8] | 15.54 | 7.65 | 3.82 |
| size (12/9/3/7) | in-distribution | 2.03 | cqr | 91.9 | [86.3, 96.4] | 10.50 | 5.16 | 2.58 |
| size (12/9/3/7) | SHIFTED | 8.99 | abs | 31.1 | [2.7, 71.3] | 8.79 | 0.98 | 0.49 |
| size (12/9/3/7) | SHIFTED | 8.99 | norm | 66.4 | [49.4, 85.2] | 19.53 | 2.17 | 1.09 |
| size (12/9/3/7) | SHIFTED | 8.99 | rel | 71.3 | [54.5, 88.0] | 28.17 | 3.13 | 1.57 |
| size (12/9/3/7) | SHIFTED | 8.99 | npair | 85.8 | [70.9, 98.2] | 46.46 | 5.17 | 2.58 |
| size (12/9/3/7) | SHIFTED | 8.99 | cqr | 47.9 | [21.4, 76.9] | 12.09 | 1.34 | 0.67 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | abs | 81.6 | [60.8, 97.6] | 16.77 | 3.06 | 1.53 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | norm | 89.3 | [78.8, 97.7] | 23.59 | 4.30 | 2.15 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | rel | 94.2 | [87.6, 99.3] | 30.34 | 5.53 | 2.77 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | npair | 95.3 | [90.8, 98.8] | 33.34 | 6.08 | 3.04 |
| unsat (9/9/0/13) | SHIFTED | 5.48 | cqr | 83.3 | [61.9, 98.7] | 16.15 | 2.95 | 1.47 |

Pair-level (pooled split conformal, abs) coverage:

| scenario | ID | shifted |
|---|---|---|
| element | 88.5 | 78.4 [68.3, 87.6] |
| size | 89.0 | 92.8 [86.3, 97.6] |
| unsat | n/a | 90.1 [85.8, 93.7] |

Per-shifted-molecule coverage (molecule-level abs):

* element: BH3 98%, CH3F 85%, F2 73%, HF 99%, LiF 100%, LiH 100%
* size: C3H6 100%, CH2CO 8%, CH3CN 100%, CH3OCH3 9%, CO2 0%, HCOOH 1%, N2O 0%
* unsat: C2H2 79%, C2H4 96%, CH2CO 85%, CH2NH 100%, CH3CN 97%, CO 100%, CO2 4%, H2CO 100%, HCN 100%, HNC 100%, HNO 100%, N2 100%, N2O 0%
