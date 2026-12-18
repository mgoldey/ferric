### Held-out molecules, valence (frozen-core) correlation energy, CBS = dt

| mol | E_corr(DZ) | E_corr(CBS) | increment | raw DZ | B1 global scale | B2 type scale | B2b type OS/SS | B3 global on-top | **ours** |
|---|---|---|---|---|---|---|---|---|---|
| H2O | -0.20161 | -0.28663 | -85.0 mEh | +85.02 | +13.42 | +14.52 | +14.62 | +3.29 | +0.41 |
| CH4 | -0.16104 | -0.21388 | -52.8 mEh | +52.84 | -4.35 | -3.47 | -3.67 | +24.37 | +1.63 |
| C2H4 | -0.27518 | -0.36138 | -86.2 mEh | +86.19 | -11.54 | -10.03 | -10.14 | +40.98 | +3.60 |
| CO | -0.28685 | -0.38383 | -97.0 mEh | +96.98 | -4.89 | -3.32 | -3.08 | +5.54 | -1.62 |
| H2CO | -0.31686 | -0.42878 | -111.9 mEh | +111.92 | -0.61 | +1.12 | +1.25 | +14.39 | -0.43 |
| CH3OH | -0.33748 | -0.46528 | -127.8 mEh | +127.80 | +7.94 | +9.79 | +9.81 | +23.16 | +3.20 |
| HCN | -0.28423 | -0.37080 | -86.6 mEh | +86.57 | -14.37 | -12.81 | -12.64 | +30.71 | +2.29 |
| HNC | -0.27158 | -0.35828 | -86.7 mEh | +86.70 | -9.75 | -8.26 | -8.12 | +29.79 | +1.76 |

(errors = model - CBS in mEh; negative = over-corrected)


**Aggregate, test set, valence (frozen-core) pairs**

| method | MAE mEh | residual as % of CBS increment (pooled) | x better than B1 |
|---|---|---|---|
| raw DZ | 91.75 | 100.00% | 0.1 |
| B1 global scale | 8.36 | 9.11% | 1.0 |
| B2 type scale | 7.92 | 8.63% | 1.1 |
| B2b type OS/SS | 7.92 | 8.63% | 1.1 |
| B3 global on-top | 21.53 | 23.46% | 0.4 |
| **ours** | 1.87 | 2.03% | 4.5 |
| ours, no Z feature | 3.24 | 3.53% | 2.6 |
| CONTROL: ours with on-top P removed | 3.30 | 3.59% | 2.5 |
| ours, P only | 3.10 | 3.38% | 2.7 |
| ours + pair distance | 1.97 | 2.15% | 4.2 |

**Aggregate, test set, all-electron incl. core pairs (CAVEAT: see README)**

| method | MAE mEh | residual as % of CBS increment (pooled) | x better than B1 |
|---|---|---|---|
| raw DZ | 120.95 | 100.00% | 0.2 |
| B1 global scale | 24.31 | 20.10% | 1.0 |
| B2 type scale | 8.67 | 7.16% | 2.8 |
| B2b type OS/SS | 8.73 | 7.22% | 2.8 |
| B3 global on-top | 50.72 | 41.94% | 0.5 |
| **ours** | 1.89 | 1.56% | 12.9 |
| ours, no Z feature | 3.21 | 2.65% | 7.6 |
| CONTROL: ours with on-top P removed | 3.62 | 2.99% | 6.7 |
| ours, P only | 3.55 | 2.94% | 6.8 |
| ours + pair distance | 1.98 | 1.64% | 12.3 |

### Reaction energies (valence/FC), error vs CBS reaction energy, mEh

| reaction | CBS dE | raw DZ | B1 global scale | B2 type scale | B2b type OS/SS | B3 global on-top | **ours** |
|---|---|---|---|---|---|---|---|
| C2H4+H2->C2H6 | -3.30 | +2.87 | +2.72 | +2.72 | +2.78 | +1.20 | -1.05 |
| CO+H2->H2CO | -11.04 | +7.40 | +6.11 | +6.13 | +6.18 | +6.04 | +0.68 |
| H2CO+H2->CH3OH | -2.58 | +8.34 | +10.39 | +10.36 | +10.41 | +5.97 | +3.11 |
| CH3OH+H2->CH4+H2O | -1.32 | +2.53 | +2.95 | +2.95 | +2.99 | +1.70 | -1.67 |
| CO+3H2->CH4+H2O | -14.95 | +18.27 | +19.45 | +19.43 | +19.59 | +13.71 | +2.11 |
| HCN->HNC | +12.53 | +0.13 | +4.62 | +4.55 | +4.52 | -0.92 | -0.53 |
| HCN+3H2->CH4+NH3 | +3.03 | +13.00 | +18.69 | +18.60 | +18.70 | +8.16 | +0.01 |
| C2H4+2H2->2CH4 | +1.43 | +4.42 | +6.50 | +6.47 | +6.51 | +2.16 | -1.36 |
| CO+H2O->CO2+H2 | -15.06 | -4.98 | -12.09 | -11.98 | -11.87 | -4.75 | -8.16 |
| C2H2+H2->C2H4 (C2H2 train) | +5.08 | +1.46 | +3.79 | +3.75 | +3.76 | +0.03 | -1.64 |
| H2CO->CO+H2 (reverse of R2) | +11.04 | -7.40 | -6.11 | -6.13 | -6.18 | -6.04 | -0.68 |
| **MAE** | | **6.44** | **8.49** | **8.46** | **8.50** | **4.61** | **1.91** |

reaction-MAE improvement raw/ours = 3.37x (bootstrap over the 11 reactions, 95% CI [1.58, 8.05]); ours vs B1: 4.45x


### Leave-one-molecule-out (refit without the molecule), valence energy


**23 training molecules**

| method | mol MAE mEh | % of increment | reaction MAE (raw DZ) |
|---|---|---|---|
| B1_global_scale | 13.15 | 11.44% | n/a |
| B2_type_scale | 12.67 | 11.02% | n/a |
| B3_global_ontop | 33.22 | 28.89% | n/a |
| ours_full | 3.94 | 3.43% | n/a |
| ours_cusp_only | 3.94 | 3.43% | n/a |
| ours_noZ | 5.72 | 4.97% | n/a |
| ours_noP | 6.24 | 5.43% | n/a |
| ours_P_only | 6.64 | 5.78% | n/a |
| ours_full_dist | 4.00 | 3.47% | n/a |

**all 31 molecules (all 11 reactions)**

| method | mol MAE mEh | % of increment | reaction MAE (raw DZ) |
|---|---|---|---|
| B1_global_scale | 11.65 | 10.69% | 8.60 (6.44) |
| B2_type_scale | 11.30 | 10.37% | 8.68 (6.44) |
| B3_global_ontop | 29.06 | 26.66% | 4.61 (6.44) |
| ours_full | 3.31 | 3.04% | 2.18 (6.44) |
| ours_cusp_only | 3.31 | 3.04% | 2.18 (6.44) |
| ours_noZ | 4.90 | 4.49% | 3.80 (6.44) |
| ours_noP | 5.72 | 5.25% | 5.75 (6.44) |
| ours_P_only | 5.85 | 5.37% | 4.21 (6.44) |
| ours_full_dist | 3.38 | 3.10% | 2.40 (6.44) |

### Fitted parameters (ours_full; per pair type)

```
{
 "cc": {
  "logc": 5.610366112045456,
  "alpha": 0.7082252875507635,
  "beta": 0.5980356464678962,
  "logP0": -8.875269996450111,
  "smax": 0.5188091737997911,
  "smin": 0.6412140483006223,
  "diag": 0.4462802110064059,
  "zmax": -0.22873073834224103,
  "zmin": 0.10579954926164249
 },
 "cv": {
  "logc": 1.1860366346042037,
  "alpha": 0.28521854996806373,
  "beta": 0.6220591543832816,
  "logP0": -9.908633762355025,
  "smax": 0.041099099416894644,
  "smin": 0.33261022882360963,
  "diag": -0.0001783763672164912,
  "zmax": 0.18823518913736012,
  "zmin": 0.005598179538287382
 },
 "vv": {
  "logc": -2.8408117500760466,
  "alpha": 0.5319377144462023,
  "beta": 7.126643317533247e-16,
  "logP0": -5.196501231427286,
  "smax": 0.003187080592022433,
  "smin": 0.08450886229883804,
  "diag": -0.3672468588335135,
  "zmax": -0.036641288923598185,
  "zmin": -0.06477706292853724
 }
}
```

global scale s (FC) = 0.3552, (AE) = 0.4530; B3 c = 0.1129

P_dz/P_qz on vv pairs (P_qz>1e-3): {'mean': 1.003595589713072, 'min': 0.9625077274749178, 'max': 1.0571530057400857}

max |sum pair - canonical MP2| over all 31x3 calcs = 1.3e-14 Eh; min pair-matching overlap = 0.9980