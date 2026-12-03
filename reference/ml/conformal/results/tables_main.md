## Molecule level, valence correlation energy, 500 random splits (14 train / 9 cal / 8 test), alpha=0.10

### model: ours_full   (test MAE 3.60 mEh over 4000 test-molecule draws)

| method | coverage % | 95% CI (molecule bootstrap) | 95% CI (pooled CP, optimistic) | median full width mEh | width/MAE | half-width/MAE | clipped by E<=E_DZ | worst-molecule cov % |
|---|---|---|---|---|---|---|---|---|
| naive | 87.2 | [77.3, 94.2] | [86.1, 88.2] | 14.06 | 3.91 | 1.95 | 3.1% | 0.0 |
| abs | 89.8 | [81.1, 96.1] | [88.8, 90.7] | 16.75 | 4.66 | 2.33 | 4.0% | 0.0 |
| norm | 89.8 | [80.5, 96.3] | [88.8, 90.7] | 17.02 | 4.73 | 2.37 | 0.0% | 0.0 |
| rel | 89.5 | [81.0, 95.8] | [88.6, 90.5] | 17.72 | 4.93 | 2.46 | 0.0% | 0.9 |
| npair | 89.2 | [80.6, 95.6] | [88.2, 90.1] | 19.26 | 5.35 | 2.68 | 0.0% | 5.3 |
| cqr | 90.1 | [82.1, 95.8] | [89.2, 91.1] | 19.80 | 5.50 | 2.75 | 1.0% | 5.4 |

### model: B1_global_scale   (test MAE 14.05 mEh over 4000 test-molecule draws)

| method | coverage % | 95% CI (molecule bootstrap) | 95% CI (pooled CP, optimistic) | median full width mEh | width/MAE | half-width/MAE | clipped by E<=E_DZ | worst-molecule cov % |
|---|---|---|---|---|---|---|---|---|
| naive | 87.0 | [76.5, 95.6] | [85.9, 88.0] | 55.33 | 3.94 | 1.97 | 7.1% | 0.0 |
| abs | 89.8 | [81.2, 96.6] | [88.8, 90.7] | 65.58 | 4.67 | 2.33 | 8.1% | 0.0 |
| norm | 90.3 | [81.6, 97.0] | [89.3, 91.2] | 77.17 | 5.49 | 2.75 | 0.1% | 0.0 |
| rel | 90.1 | [80.8, 97.0] | [89.2, 91.1] | 80.70 | 5.74 | 2.87 | 0.0% | 0.0 |
| npair | 89.7 | [80.8, 96.7] | [88.7, 90.6] | 100.11 | 7.12 | 3.56 | 0.1% | 5.9 |
| cqr | 88.9 | [80.7, 95.3] | [87.9, 89.9] | 71.52 | 5.09 | 2.54 | 5.3% | 2.4 |

## Pair level (valence pairs), ours_full

| method | pair coverage % | 95% CI (mol bootstrap) | median width mEh | pair MAE mEh | width/MAE | molecules with pair-cov<80% | <50% | summed half-widths -> mol cov % (width mEh) | RSS half-widths -> mol cov % (width mEh) |
|---|---|---|---|---|---|---|---|---|---|
| abs | 89.6 | [82.9, 91.8] | 1.611 | 0.356 | 4.52 | 23.4% | 2.8% | 98.2 (36.1) | 68.1 (7.7) |
| norm | 89.7 | [87.4, 95.6] | 2.712 | 0.356 | 7.62 | 21.2% | 0.1% | 99.9 (58.3) | 88.7 (14.5) |
| mond_diag | 89.6 | [83.1, 92.0] | 1.453 | 0.356 | 4.08 | 22.5% | 1.7% | 99.2 (34.6) | 68.3 (7.6) |
| mond_het | 89.9 | [81.5, 91.4] | 1.612 | 0.356 | 4.53 | 21.8% | 3.7% | 97.2 (36.8) | 68.8 (7.9) |
