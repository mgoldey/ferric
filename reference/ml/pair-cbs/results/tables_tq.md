### Held-out molecules, valence (frozen-core) correlation energy, CBS = tq

| mol | E_corr(DZ) | E_corr(CBS) | increment | raw DZ | B1 global scale | B2 type scale | B2b type OS/SS | B3 global on-top | **ours** |
|---|---|---|---|---|---|---|---|---|---|
| H2O | -0.20161 | -0.29836 | -96.8 mEh | +96.75 | +15.15 | +16.00 | +16.32 | +3.33 | +1.03 |
| CH4 | -0.16104 | -0.21867 | -57.6 mEh | +57.63 | -7.55 | -6.87 | -7.50 | +25.09 | +1.08 |
| C2H4 | -0.27518 | -0.37157 | -96.4 mEh | +96.39 | -15.00 | -13.83 | -14.16 | +44.70 | +4.02 |
| CO | -0.28685 | -0.39984 | -113.0 mEh | +112.99 | -3.12 | -1.90 | -1.12 | +8.47 | -0.79 |
| H2CO | -0.31686 | -0.44496 | -128.1 mEh | +128.10 | -0.16 | +1.19 | +1.60 | +16.61 | -0.33 |
| CH3OH | -0.33748 | -0.48174 | -144.3 mEh | +144.27 | +7.67 | +9.10 | +9.17 | +24.66 | +3.49 |
| HCN | -0.28423 | -0.38365 | -99.4 mEh | +99.43 | -15.62 | -14.42 | -13.86 | +35.57 | +2.79 |
| HNC | -0.27158 | -0.37101 | -99.4 mEh | +99.43 | -10.50 | -9.34 | -8.87 | +34.38 | +2.00 |

(errors = model - CBS in mEh; negative = over-corrected)


**Aggregate, test set, valence (frozen-core) pairs**

| method | MAE mEh | residual as % of CBS increment (pooled) | x better than B1 |
|---|---|---|---|
| raw DZ | 104.37 | 100.00% | 0.1 |
| B1 global scale | 9.35 | 8.95% | 1.0 |
| B2 type scale | 9.08 | 8.70% | 1.0 |
| B2b type OS/SS | 9.08 | 8.70% | 1.0 |
| B3 global on-top | 24.10 | 23.09% | 0.4 |
| **ours** | 1.94 | 1.86% | 4.8 |
| ours, no Z feature | 2.94 | 2.81% | 3.2 |
| CONTROL: ours with on-top P removed | 3.43 | 3.28% | 2.7 |
| ours, P only | 2.89 | 2.77% | 3.2 |
| ours + pair distance | 2.16 | 2.07% | 4.3 |

**Aggregate, test set, all-electron incl. core pairs (CAVEAT: see README)**

| method | MAE mEh | residual as % of CBS increment (pooled) | x better than B1 |
|---|---|---|---|
| raw DZ | 168.59 | 100.00% | 0.3 |
| B1 global scale | 58.00 | 34.40% | 1.0 |
| B2 type scale | 15.28 | 9.06% | 3.8 |
| B2b type OS/SS | 15.39 | 9.13% | 3.8 |
| B3 global on-top | 88.32 | 52.39% | 0.7 |
| **ours** | 1.71 | 1.01% | 34.0 |
| ours, no Z feature | 2.59 | 1.54% | 22.4 |
| CONTROL: ours with on-top P removed | 3.53 | 2.09% | 16.5 |
| ours, P only | 2.41 | 1.43% | 24.1 |
| ours + pair distance | 1.93 | 1.14% | 30.1 |

### Reaction energies (valence/FC), error vs CBS reaction energy, mEh

| reaction | CBS dE | raw DZ | B1 global scale | B2 type scale | B2b type OS/SS | B3 global on-top | **ours** |
|---|---|---|---|---|---|---|---|
| C2H4+H2->C2H6 | -2.78 | +2.35 | +2.18 | +2.18 | +2.36 | +0.44 | -1.33 |
| CO+H2->H2CO | -10.96 | +7.32 | +5.85 | +5.87 | +6.03 | +5.77 | +0.61 |
| H2CO+H2->CH3OH | -2.62 | +8.38 | +10.71 | +10.69 | +10.87 | +5.67 | +3.97 |
| CH3OH+H2->CH4+H2O | -1.12 | +2.33 | +2.82 | +2.81 | +2.95 | +1.38 | -1.22 |
| CO+3H2->CH4+H2O | -14.71 | +18.03 | +19.38 | +19.36 | +19.86 | +12.82 | +3.35 |
| HCN->HNC | +12.65 | +0.01 | +5.13 | +5.07 | +4.99 | -1.19 | -0.78 |
| HCN+3H2->CH4+NH3 | +3.91 | +12.12 | +18.60 | +18.53 | +18.85 | +6.58 | +1.08 |
| C2H4+2H2->2CH4 | +2.55 | +3.30 | +5.67 | +5.65 | +5.78 | +0.72 | -1.55 |
| CO+H2O->CO2+H2 | -15.83 | -4.21 | -12.32 | -12.23 | -11.87 | -3.95 | -9.94 |
| C2H2+H2->C2H4 (C2H2 train) | +5.72 | +0.82 | +3.47 | +3.44 | +3.47 | -0.82 | -1.33 |
| H2CO->CO+H2 (reverse of R2) | +10.96 | -7.32 | -5.85 | -5.87 | -6.03 | -5.77 | -0.61 |
| **MAE** | | **6.02** | **8.36** | **8.34** | **8.46** | **4.10** | **2.34** |

reaction-MAE improvement raw/ours = 2.57x (bootstrap over the 11 reactions, 95% CI [1.20, 5.56]); ours vs B1: 3.57x


### Leave-one-molecule-out (refit without the molecule), valence energy


**23 training molecules**

| method | mol MAE mEh | % of increment | reaction MAE (raw DZ) |
|---|---|---|---|
| B1_global_scale | 15.47 | 11.82% | n/a |
| B2_type_scale | 15.24 | 11.64% | n/a |
| B3_global_ontop | 37.30 | 28.50% | n/a |
| ours_full | 4.22 | 3.22% | n/a |
| ours_cusp_only | 4.22 | 3.22% | n/a |
| ours_noZ | 5.04 | 3.85% | n/a |
| ours_noP | 6.95 | 5.31% | n/a |
| ours_P_only | 6.73 | 5.14% | n/a |
| ours_full_dist | 4.24 | 3.24% | n/a |

**all 31 molecules (all 11 reactions)**

| method | mol MAE mEh | % of increment | reaction MAE (raw DZ) |
|---|---|---|---|
| B1_global_scale | 13.73 | 11.07% | 8.43 (6.02) |
| B2_type_scale | 13.48 | 10.87% | 8.53 (6.02) |
| B3_global_ontop | 32.39 | 26.11% | 4.05 (6.02) |
| ours_full | 3.52 | 2.84% | 2.62 (6.02) |
| ours_cusp_only | 3.52 | 2.84% | 2.62 (6.02) |
| ours_noZ | 4.37 | 3.52% | 3.85 (6.02) |
| ours_noP | 6.26 | 5.05% | 6.75 (6.02) |
| ours_P_only | 5.88 | 4.74% | 3.83 (6.02) |
| ours_full_dist | 3.59 | 2.89% | 3.18 (6.02) |

### Fitted parameters (ours_full; per pair type)

```
{
 "cc": {
  "logc": -5.5345265620625765,
  "alpha": 0.05000000000000001,
  "beta": 1.2947062578946936e-21,
  "logP0": -2.302585092994046,
  "smax": -0.2790959085833559,
  "smin": 0.13111548951983468,
  "diag": 0.32970639476152863,
  "zmax": -0.23138245724087653,
  "zmin": 0.11185285206755155
 },
 "cv": {
  "logc": 1.2121726853297974,
  "alpha": 0.29438992656345647,
  "beta": 0.5924372465634625,
  "logP0": -8.589681452249664,
  "smax": 0.01705694833249355,
  "smin": 0.2738845372559181,
  "diag": -0.0038103661500422424,
  "zmax": 0.16943893384710754,
  "zmin": 0.02185928157941057
 },
 "vv": {
  "logc": -2.8416688921642717,
  "alpha": 0.4935216026263965,
  "beta": 1.447297881272398e-16,
  "logP0": -5.009688616149957,
  "smax": -0.01187166859158179,
  "smin": 0.10351867042827935,
  "diag": -0.32459844251237424,
  "zmax": -0.017430943692458182,
  "zmin": -0.04731805218277215
 }
}
```

global scale s (FC) = 0.4048, (AE) = 0.6261; B3 c = 0.1291

P_dz/P_qz on vv pairs (P_qz>1e-3): {'mean': 1.003595589713072, 'min': 0.9625077274749178, 'max': 1.0571530057400857}

max |sum pair - canonical MP2| over all 31x3 calcs = 1.3e-14 Eh; min pair-matching overlap = 0.9980