### T1. Errors vs FCI (mEh), by subset

**held-out all** (n=45)

| method | MAE | median | RMS | max | MAE / MP2.5 MAE | median / MP2.5 median |
|---|---:|---:|---:|---:|---:|---:|
| MP2 | 64.5 | 34.1 | 105.9 | 485 | 1.17 | 1.15 |
| MP2.5 | 55.1 | 29.6 | 110.5 | 623 | 1.00 | 1.00 |
| MP3 | 88.4 | 21.5 | 284.3 | 1731 | 1.60 | 0.73 |
| [0/1] Pade (geometric, MP3 data) | 43.8 | 12.2 | 105.4 | 582 | 0.79 | 0.41 |
| kappa-MP2, kappa=1.1 | 108.3 | 85.7 | 146.0 | 386 | 1.97 | 2.90 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 64.6 | 35.1 | 100.6 | 424 | 1.17 | 1.19 |
| scaled MP2, one global c | 81.8 | 26.2 | 205.3 | 1077 | 1.49 | 0.89 |
| scaled MP3, one global w | 123.6 | 12.2 | 473.2 | 2883 | 2.24 | 0.41 |
| pole-removal MP3, only E3/E2 feature | 33.7 | 12.0 | 64.1 | 217 | 0.61 | 0.40 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 32.4 | 6.5 | 81.5 | 444 | 0.59 | 0.22 |
| MP4 | 100.5 | 8.1 | 477.7 | 3114 | 1.83 | 0.28 |
| [1/1] Pade (MP4 data) | 36.6 | 7.1 | 75.7 | 351 | 0.67 | 0.24 |
| Goodson-style quadratic approximant (E0-E4) | 598.6 | 8.9 | 2448.5 | 13958 | 10.87 | 0.30 |
| **learned pole-removal MP4** | 53.2 | 4.2 | 207.3 | 1302 | 0.97 | 0.14 |

**held-out equilibrium** (n=13)

| method | MAE | median | RMS | max | MAE / MP2.5 MAE | median / MP2.5 median |
|---|---:|---:|---:|---:|---:|---:|
| MP2 | 14.2 | 11.9 | 16.7 | 29 | 1.13 | 1.47 |
| MP2.5 | 12.7 | 8.1 | 17.4 | 50 | 1.00 | 1.00 |
| MP3 | 11.1 | 4.9 | 21.6 | 75 | 0.87 | 0.61 |
| [0/1] Pade (geometric, MP3 data) | 7.3 | 2.1 | 18.6 | 66 | 0.58 | 0.27 |
| kappa-MP2, kappa=1.1 | 29.2 | 17.7 | 41.7 | 125 | 2.31 | 2.19 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 14.3 | 11.9 | 16.8 | 29 | 1.13 | 1.47 |
| scaled MP2, one global c | 21.8 | 3.8 | 39.0 | 98 | 1.72 | 0.47 |
| scaled MP3, one global w | 9.5 | 0.8 | 28.2 | 101 | 0.75 | 0.10 |
| pole-removal MP3, only E3/E2 feature | 8.4 | 2.9 | 20.5 | 73 | 0.67 | 0.36 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 5.7 | 2.4 | 12.2 | 42 | 0.45 | 0.30 |
| MP4 | 2.9 | 1.7 | 4.2 | 13 | 0.23 | 0.21 |
| [1/1] Pade (MP4 data) | 4.8 | 0.4 | 13.2 | 47 | 0.38 | 0.05 |
| Goodson-style quadratic approximant (E0-E4) | 4.7 | 0.4 | 13.0 | 46 | 0.37 | 0.04 |
| **learned pole-removal MP4** | 4.0 | 1.2 | 10.1 | 36 | 0.32 | 0.14 |

**held-out stretched** (n=32)

| method | MAE | median | RMS | max | MAE / MP2.5 MAE | median / MP2.5 median |
|---|---:|---:|---:|---:|---:|---:|
| MP2 | 84.9 | 53.4 | 125.1 | 485 | 1.17 | 1.18 |
| MP2.5 | 72.3 | 45.2 | 130.5 | 623 | 1.00 | 1.00 |
| MP3 | 119.8 | 36.4 | 336.8 | 1731 | 1.66 | 0.81 |
| [0/1] Pade (geometric, MP3 data) | 58.6 | 23.5 | 124.4 | 582 | 0.81 | 0.52 |
| kappa-MP2, kappa=1.1 | 140.4 | 124.5 | 171.1 | 386 | 1.94 | 2.75 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 85.0 | 58.9 | 118.9 | 424 | 1.18 | 1.30 |
| scaled MP2, one global c | 106.2 | 35.4 | 242.2 | 1077 | 1.47 | 0.78 |
| scaled MP3, one global w | 169.9 | 15.5 | 560.8 | 2883 | 2.35 | 0.34 |
| pole-removal MP3, only E3/E2 feature | 43.9 | 18.3 | 74.9 | 217 | 0.61 | 0.40 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 43.2 | 13.1 | 96.4 | 444 | 0.60 | 0.29 |
| MP4 | 140.2 | 10.9 | 566.5 | 3114 | 1.94 | 0.24 |
| [1/1] Pade (MP4 data) | 49.5 | 18.9 | 89.4 | 351 | 0.69 | 0.42 |
| Goodson-style quadratic approximant (E0-E4) | 839.8 | 21.2 | 2903.6 | 13958 | 11.62 | 0.47 |
| **learned pole-removal MP4** | 73.2 | 10.9 | 245.7 | 1302 | 1.01 | 0.24 |

**ALL out-of-fold (LOMO)** (n=85)

| method | MAE | median | RMS | max | MAE / MP2.5 MAE | median / MP2.5 median |
|---|---:|---:|---:|---:|---:|---:|
| MP2 | 60.8 | 36.5 | 93.4 | 485 | 1.23 | 1.22 |
| MP2.5 | 49.6 | 29.9 | 89.7 | 623 | 1.00 | 1.00 |
| MP3 | 61.9 | 20.8 | 209.6 | 1731 | 1.25 | 0.70 |
| [0/1] Pade (geometric, MP3 data) | 41.7 | 10.3 | 98.1 | 582 | 0.84 | 0.34 |
| kappa-MP2, kappa=1.1 | 106.3 | 72.9 | 144.0 | 409 | 2.15 | 2.44 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 61.5 | 37.8 | 91.1 | 424 | 1.24 | 1.26 |
| scaled MP2, one global c | 68.8 | 35.4 | 145.3 | 981 | 1.39 | 1.18 |
| scaled MP3, one global w | 97.8 | 36.3 | 356.1 | 2957 | 1.97 | 1.21 |
| pole-removal MP3, only E3/E2 feature | 35.5 | 11.2 | 78.0 | 443 | 0.72 | 0.37 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 24.6 | 6.8 | 60.1 | 429 | 0.50 | 0.23 |
| MP4 | 61.6 | 7.4 | 348.3 | 3114 | 1.24 | 0.25 |
| [1/1] Pade (MP4 data) | 35.0 | 5.8 | 70.6 | 351 | 0.71 | 0.19 |
| Goodson-style quadratic approximant (E0-E4) | 656.4 | 8.9 | 2827.5 | 18022 | 13.24 | 0.30 |
| **learned pole-removal MP4** | 36.4 | 5.9 | 153.3 | 1312 | 0.73 | 0.20 |

### T2. Split by the sign of E3/E2 (observable at MP3 level)

**held-out, E3/E2>0 (same-sign)** (n=35)

| method | MAE | median | max | MAE / MP2.5 MAE |
|---|---:|---:|---:|---:|
| MP2 | 54.3 | 36.5 | 190 | 1.33 |
| MP2.5 | 40.7 | 29.6 | 142 | 1.00 |
| MP3 | 28.6 | 18.4 | 107 | 0.70 |
| [0/1] Pade (geometric, MP3 data) | 34.0 | 8.6 | 582 | 0.84 |
| kappa-MP2, kappa=1.1 | 100.2 | 85.7 | 354 | 2.46 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 57.5 | 40.9 | 193 | 1.41 |
| scaled MP2, one global c | 22.2 | 14.3 | 94 | 0.55 |
| scaled MP3, one global w | 16.7 | 7.6 | 172 | 0.41 |
| pole-removal MP3, only E3/E2 feature | 20.2 | 7.6 | 217 | 0.49 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 16.0 | 3.3 | 116 | 0.39 |
| MP4 | 12.7 | 8.1 | 139 | 0.31 |
| [1/1] Pade (MP4 data) | 29.0 | 3.2 | 351 | 0.71 |
| Goodson-style quadratic approximant (E0-E4) | 752.0 | 4.0 | 13958 | 18.47 |
| **learned pole-removal MP4** | 10.2 | 3.8 | 113 | 0.25 |

**held-out, E3/E2<0 (oscillating)** (n=10)

| method | MAE | median | max | MAE / MP2.5 MAE |
|---|---:|---:|---:|---:|
| MP2 | 100.0 | 29.1 | 485 | 0.95 |
| MP2.5 | 105.3 | 37.4 | 623 | 1.00 |
| MP3 | 297.6 | 60.6 | 1731 | 2.83 |
| [0/1] Pade (geometric, MP3 data) | 77.7 | 47.6 | 283 | 0.74 |
| kappa-MP2, kappa=1.1 | 136.7 | 98.1 | 386 | 1.30 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 89.6 | 25.1 | 424 | 0.85 |
| scaled MP2, one global c | 290.3 | 137.9 | 1077 | 2.76 |
| scaled MP3, one global w | 497.6 | 94.4 | 2883 | 4.73 |
| pole-removal MP3, only E3/E2 feature | 80.9 | 56.0 | 212 | 0.77 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 89.8 | 24.0 | 444 | 0.85 |
| MP4 | 408.0 | 9.8 | 3114 | 3.88 |
| [1/1] Pade (MP4 data) | 63.4 | 35.9 | 211 | 0.60 |
| Goodson-style quadratic approximant (E0-E4) | 61.4 | 34.8 | 202 | 0.58 |
| **learned pole-removal MP4** | 203.7 | 27.5 | 1302 | 1.93 |

**ALL LOMO, E3/E2>0** (n=70)

| method | MAE | median | max | MAE / MP2.5 MAE |
|---|---:|---:|---:|---:|
| MP2 | 57.9 | 40.9 | 254 | 1.38 |
| MP2.5 | 41.9 | 31.2 | 181 | 1.00 |
| MP3 | 27.8 | 18.8 | 137 | 0.66 |
| [0/1] Pade (geometric, MP3 data) | 35.6 | 6.9 | 582 | 0.85 |
| kappa-MP2, kappa=1.1 | 103.3 | 75.1 | 409 | 2.46 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 60.1 | 42.9 | 258 | 1.44 |
| scaled MP2, one global c | 50.0 | 35.7 | 233 | 1.19 |
| scaled MP3, one global w | 46.7 | 35.0 | 204 | 1.12 |
| pole-removal MP3, only E3/E2 feature | 22.1 | 8.9 | 241 | 0.53 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 13.6 | 3.9 | 133 | 0.33 |
| MP4 | 13.1 | 7.1 | 139 | 0.31 |
| [1/1] Pade (MP4 data) | 30.9 | 3.3 | 351 | 0.74 |
| Goodson-style quadratic approximant (E0-E4) | 785.7 | 4.2 | 18022 | 18.75 |
| **learned pole-removal MP4** | 13.0 | 5.0 | 129 | 0.31 |

**ALL LOMO, E3/E2<0** (n=15)

| method | MAE | median | max | MAE / MP2.5 MAE |
|---|---:|---:|---:|---:|
| MP2 | 74.4 | 24.6 | 485 | 0.87 |
| MP2.5 | 85.3 | 25.5 | 623 | 1.00 |
| MP3 | 220.9 | 46.3 | 1731 | 2.59 |
| [0/1] Pade (geometric, MP3 data) | 70.5 | 29.0 | 283 | 0.83 |
| kappa-MP2, kappa=1.1 | 120.7 | 70.9 | 386 | 1.42 |
| kappa-MP2, kappa fitted on train (hit grid edge = MP2) | 67.7 | 12.6 | 424 | 0.79 |
| scaled MP2, one global c | 156.6 | 30.1 | 981 | 1.84 |
| scaled MP3, one global w | 336.3 | 37.6 | 2957 | 3.94 |
| pole-removal MP3, only E3/E2 feature | 97.9 | 48.3 | 443 | 1.15 |
| **learned pole-removal MP3 (E2,E3 + descriptors)** | 75.8 | 30.1 | 429 | 0.89 |
| MP4 | 288.2 | 12.7 | 3114 | 3.38 |
| [1/1] Pade (MP4 data) | 54.5 | 24.8 | 211 | 0.64 |
| Goodson-style quadratic approximant (E0-E4) | 52.9 | 23.5 | 202 | 0.62 |
| **learned pole-removal MP4** | 145.7 | 25.6 | 1312 | 1.71 |

### T3. Ablations / two-stage variant (held-out, fixed split)

| variant | MAE | median | max | MAE / MP2.5 MAE |
|---|---:|---:|---:|---:|
| ABL scaled MP2 (global c) | 81.8 | 26.2 | 1077 | 1.49 |
| ABL scaled MP3 (global w, no descriptors) | 123.6 | 12.2 | 2883 | 2.24 |
| ABL pole-removal MP3, only E3/E2 | 33.7 | 12.0 | 217 | 0.61 |
| ABL pole-removal MP3, only gap+t2 (no series ratio) | 60.5 | 8.4 | 1080 | 1.10 |
| LEARNED pole-removal MP3 (end-to-end) | 32.4 | 6.5 | 444 | 0.59 |
| series-pole rho (MP3, from 20 orders) | 79.9 | 20.1 | 1018 | 1.45 |
| LEARNED pole-removal MP3 (two-stage: predicted Re(1/s)) | 191.2 | 18.2 | 6495 | 3.47 |
| ABL scaled MP4 (global rho, no descriptors) | 57.9 | 13.3 | 1521 | 1.05 |
| LEARNED pole-removal MP4 (end-to-end) | 53.2 | 4.2 | 1302 | 0.97 |
| LEARNED pole-removal MP4 (two-stage: predicted Re(1/s)) | 107.3 | 13.4 | 1853 | 1.95 |

### T4. Robustness

* 40 random molecule-level splits (1/3 held out): learned-MP3 MAE / MP2.5 MAE, p10/p50/p90 = 0.32 / 0.55 / 0.68; fraction of splits with ratio <= 1/3: 0.15.
* same, median-error ratio: p10/p50/p90 = 0.11 / 0.22 / 0.37; fraction <= 1/3: 0.82.
* ridge sweep on the fixed split (held-out MAE / MP2.5 MAE): 0.01: 0.59, 0.1: 0.59, 0.3: 0.59, 1.0: 0.58, 3.0: 0.55, 10.0: 0.51.
* stage 1 (descriptors -> series-derived Re(1/s)), held-out: R^2 = -3.2, MAE = 1.01.
* series-derived Re(1/s) vs the energy-optimal rho* (the one pole that makes MP3-level pole-removal exact): correlation 0.41, median |difference| 0.22, n=73.

### T5. Dominant-singularity classification (from the exact 20-term series; [M/M] Pade poles, M=5..9)

| class | convergent | divergent | total | median E3/E2 | median FCI/MP2 |
|---|---:|---:|---:|---:|---:|
| back-door, complex pair | 3 | 4 | 7 | -0.42 | 0.88 |
| back-door, real | 5 | 7 | 12 | -0.00 | 1.16 |
| front-door, complex pair | 37 | 5 | 42 | 0.45 | 1.77 |
| front-door, real | 24 | 0 | 24 | 0.31 | 1.50 |

Dominant singularity vs bond stretch (|s|, arg in degrees; equilibrium -> most stretched):

| system | stretch factors | |s| | arg (deg) |
|---|---|---|---|
| H2O/sto3g | 1, 1.25, 1.5, 1.75, 2 | 2.07, 2.03, 1.61, 1.46, 1.11 | 13, 53, 25, 29, 35 |
| NH3/sto3g | 1, 1.5, 2 | 2.04, 1.36, 1.12 | 5, 19, 136 |
| CH4/sto3g | 1, 1.5, 2 | 2.14, 2.22, 0.83 | 9, 15, 167 |
| HF/sto3g | 1, 1.5, 2 | 2.40, 1.69, 1.15 | 16, 32, 44 |
| N2/sto3g | 1, 1.25, 1.5, 1.75, 2 | 1.98, 1.26, 0.70, 0.44, 0.31 | 7, 128, 135, 139, 141 |
| CO/sto3g | 1, 1.5 | 1.26, 0.37 | 166, 180 |
| LiH/sto3g | 1, 1.5, 2, 3 | 1.48, 1.36, 1.26, 0.58 | 3, 11, 38, 59 |
| BH3/sto3g | 1, 1.5, 2 | 1.96, 1.71, 1.21 | 0, 27, 38 |
| BH/sto3g | 1, 1.5, 2 | 1.58, 1.57, 1.18 | 17, 22, 38 |
| F2/sto3g | 1, 1.25, 1.5 | 1.32, 1.26, 0.84 | 0, 44, 53 |
| C2/sto3g | 1, 1.5, 2 | 1.23, 0.77, 0.68 | 147, 180, 115 |
| H4/sto3g | 1, 1.5, 2, 2.5 | 2.12, 1.54, 1.12, 0.82 | 20, 32, 39, 48 |
| H6/sto3g | 1, 1.5, 2 | 1.76, 1.47, 1.04 | 17, 33, 38 |
| H8/sto3g | 1, 1.5, 2 | 1.63, 1.41, 0.99 | 16, 31, 38 |
| BeH2/sto3g | 1, 1.5, 2 | 1.67, 1.42, 1.20 | 0, 6, 36 |
| HCl/sto3g | 1, 1.5, 2 | 2.43, 1.57, 1.01 | 16, 29, 40 |
| LiF/sto3g | 1, 1.5, 2 | 0.35, 0.27, 0.29 | 180, 180, 180 |
| HCN/sto3g | 1, 1.5 | 1.06, 0.54 | 180, 164 |
| CH2/sto3g | 1, 1.5, 2 | 1.27, 1.94, 1.17 | 3, 22, 37 |
| HF/6-31g | 1, 1.5, 2 | 1.73, 1.83, 1.41 | 180, 16, 24 |
| LiH/6-31g | 1, 1.5, 2, 3 | 1.50, 1.37, 1.09, 0.82 | 0, 9, 12, 27 |
| BH/6-31g | 1, 1.5, 2 | 1.62, 1.61, 1.33 | 17, 19, 22 |
| H2/6-31g | 1, 1.5, 2, 3 | 2.42, 1.93, 1.57, 1.14 | 17, 21, 24, 35 |
| H4/6-31g | 1, 1.5, 2 | 1.93, 1.61, 1.26 | 24, 22, 28 |
| H6/6-31g | 1, 1.5, 2 | 1.72, 1.53, 1.19 | 9, 21, 29 |
| H2O/6-31g* | 1, 1.5, 2 | 1.77, 2.08, 1.43 | 180, 8, 23 |

### T6. Per-system errors vs FCI (pred - FCI, mEh) -- every point

`H` = held-out molecule. Learned columns use the model fit on the TRAIN molecules (for H rows these are true predictions; for train rows in-sample). Class = dominant singularity.

| system | | FCI corr | MP2 | MP2.5 | MP3 | [0/1] | learn MP3 | MP4 | [1/1] | quad | learn MP4 | class (|s|) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H2O/sto3g x1 | H | -49.4 | 14.0 | 9.2 | 4.4 | 0.8 | -1.6 | 1.5 | 0.2 | 0.2 | -1.4 | front-door, real (2.07) |
| H2O/sto3g x1.25 | H | -89.1 | 28.7 | 19.6 | 10.6 | 2.9 | 0.3 | 4.3 | 1.0 | 0.9 | -0.3 | front-door, complex pair (2.03) |
| H2O/sto3g x1.5 | H | -149.4 | 51.3 | 36.4 | 21.5 | 8.6 | 10.9 | 10.1 | 3.0 | 2.7 | 4.5 | front-door, complex pair (1.61) |
| H2O/sto3g x1.75 | H | -230.5 | 79.7 | 58.5 | 37.3 | 20.7 | 36.2 | 19.0 | 5.2 | 4.5 | 15.9 | front-door, complex pair (1.46) |
| H2O/sto3g x2 | H | -326.1 | 107.1 | 81.3 | 55.5 | 39.7 | 71.2 | 26.6 | -10.3 | -14.3 | 29.6 | front-door, complex pair (1.11) |
| NH3/sto3g x1 |  | -64.9 | 17.9 | 11.8 | 5.7 | 1.4 | -2.1 | 2.0 | 0.4 | 0.3 | -2.2 | front-door, real (2.04) |
| NH3/sto3g x1.5 |  | -196.0 | 65.9 | 50.2 | 34.4 | 24.3 | 27.2 | 17.6 | -1.7 | -3.0 | 10.6 | front-door, complex pair (1.36) |
| NH3/sto3g x2 |  | -453.0 | 165.9 | 151.3 | 136.7 | 133.4 | 149.2 | 40.7 | 178.7 | 9199 | 35.5 | back-door, complex pair (1.12) |
| CH4/sto3g x1 | H | -78.5 | 22.7 | 15.2 | 7.7 | 2.1 | -0.2 | 2.8 | 0.4 | 0.4 | -3.8 | front-door, real (2.14) |
| CH4/sto3g x1.5 | H | -211.8 | 70.7 | 53.1 | 35.6 | 23.9 | 25.7 | 15.2 | -12.9 | -15.9 | 4.2 | front-door, real (2.22) |
| CH4/sto3g x2 | H | -457.1 | 176.6 | 141.7 | 106.7 | 83.6 | 115.9 | 8.9 | 351.3 | 3319 | 6.2 | back-door, real (0.83) |
| HF/sto3g x1 | H | -25.8 | 8.5 | 5.7 | 3.0 | 0.4 | -1.2 | 1.0 | 0.0 | 0.0 | -1.0 | front-door, real (2.40) |
| HF/sto3g x1.5 | H | -81.8 | 35.1 | 24.6 | 14.0 | -3.6 | -0.5 | 4.5 | -3.2 | -3.4 | 0.4 | front-door, complex pair (1.69) |
| HF/sto3g x2 | H | -175.6 | 76.2 | 46.9 | 17.5 | -67.8 | -1.2 | -10.8 | -37.0 | -38.2 | -6.4 | front-door, complex pair (1.15) |
| N2/sto3g x1 | H | -156.6 | 3.0 | 5.6 | 8.2 | 8.1 | 6.5 | 3.5 | 5.7 | 5.5 | 2.4 | front-door, real (1.98) |
| N2/sto3g x1.25 | H | -253.7 | -33.5 | 6.4 | 46.3 | 29.0 | -7.1 | 4.4 | 18.9 | 18.7 | 10.7 | back-door, complex pair (1.26) |
| N2/sto3g x1.5 | H | -381.0 | -120.0 | 49.2 | 218.5 | 82.0 | -89.5 | -87.3 | 57.8 | 56.8 | 87.7 | back-door, complex pair (0.70) |
| N2/sto3g x1.75 | H | -537.2 | -262.9 | 225.3 | 713.4 | 176.8 | -245.0 | -726.8 | 131.5 | 127.9 | 438.3 | back-door, complex pair (0.44) |
| N2/sto3g x2 | H | -690.7 | -484.7 | 623.3 | 1731 | 283.3 | -444.1 | -3114 | 210.8 | 202.0 | 1302 | back-door, complex pair (0.31) |
| CO/sto3g x1 |  | -138.5 | 10.4 | 12.5 | 14.5 | 14.4 | 13.6 | -5.1 | 11.1 | 10.7 | -5.3 | back-door, real (1.26) |
| CO/sto3g x1.5 |  | -273.0 | 82.8 | 107.1 | 131.3 | 121.4 | 103.6 | -95.0 | 91.4 | 90.4 | -17.0 | back-door, real (0.37) |
| LiH/sto3g x1 | H | -20.1 | 7.5 | 5.2 | 2.9 | 0.4 | -2.4 | 1.2 | 0.2 | 0.1 | 0.8 | front-door, real (1.48) |
| LiH/sto3g x1.5 | H | -46.6 | 21.8 | 16.0 | 10.2 | 0.0 | -2.9 | 4.7 | -0.4 | -2.2 | 3.9 | front-door, real (1.36) |
| LiH/sto3g x2 | H | -102.7 | 49.8 | 34.5 | 19.2 | -23.0 | -2.1 | 2.1 | -19.2 | -40.1 | 1.1 | front-door, complex pair (1.26) |
| LiH/sto3g x3 | H | -192.0 | 25.9 | -39.3 | -104.5 | -581.9 | 7.7 | -139.5 | -152.3 | -239.8 | -113.1 | front-door, complex pair (0.58) |
| BH3/sto3g x1 | H | -52.9 | 16.8 | 11.2 | 5.7 | 0.7 | -4.9 | 2.0 | 0.2 | 0.1 | -1.2 | front-door, real (1.96) |
| BH3/sto3g x1.5 | H | -147.7 | 59.0 | 42.4 | 25.7 | 5.7 | 0.3 | 10.6 | -1.9 | -3.2 | 0.6 | front-door, complex pair (1.71) |
| BH3/sto3g x2 | H | -336.4 | 149.4 | 102.7 | 56.1 | -36.8 | 51.0 | 0.8 | -79.8 | -111.3 | 11.4 | front-door, complex pair (1.21) |
| BH/sto3g x1 |  | -56.9 | 27.8 | 21.1 | 14.3 | 2.5 | -6.7 | 7.4 | 0.2 | -0.4 | 2.4 | front-door, complex pair (1.58) |
| BH/sto3g x1.5 |  | -93.0 | 44.3 | 32.6 | 20.8 | -0.9 | -0.8 | 9.4 | -1.6 | -3.2 | 5.1 | front-door, complex pair (1.57) |
| BH/sto3g x2 |  | -158.1 | 74.1 | 52.2 | 30.4 | -17.3 | 24.6 | 6.6 | -21.7 | -30.3 | 10.5 | front-door, complex pair (1.18) |
| F2/sto3g x1 |  | -82.2 | 29.9 | 20.1 | 10.3 | -1.4 | -0.5 | 3.1 | -1.2 | -1.2 | -0.3 | front-door, real (1.32) |
| F2/sto3g x1.25 |  | -181.1 | 71.7 | 43.5 | 15.4 | -44.4 | -0.4 | -7.7 | -23.6 | -23.9 | -5.0 | front-door, complex pair (1.26) |
| F2/sto3g x1.5 |  | -285.2 | 90.2 | 25.4 | -39.4 | -297.0 | -21.5 | -85.2 | -110.3 | -111.8 | -60.3 | front-door, complex pair (0.84) |
| C2/sto3g x1 | H | -267.7 | 24.7 | 49.8 | 74.8 | 66.2 | 42.4 | 12.7 | 47.1 | 46.1 | 36.1 | back-door, complex pair (1.23) |
| C2/sto3g x1.5 | H | -220.3 | 36.5 | 29.1 | 21.8 | 20.5 | 28.8 | 19.3 | 18.9 | 18.8 | 20.2 | back-door, real (0.77) |
| C2/sto3g x2 | H | -382.9 | -34.1 | 53.1 | 140.3 | 88.9 | -22.3 | 122.1 | 123.8 | 120.4 | 136.5 | back-door, complex pair (0.68) |
| H4/sto3g x1 |  | -56.1 | 20.6 | 14.3 | 7.9 | 0.8 | -1.2 | 3.0 | -0.1 | -0.4 | -0.7 | front-door, complex pair (2.12) |
| H4/sto3g x1.5 |  | -129.5 | 60.0 | 43.2 | 26.4 | -4.8 | 0.4 | 10.0 | -5.8 | -9.6 | 3.2 | front-door, complex pair (1.54) |
| H4/sto3g x2 |  | -257.6 | 127.0 | 87.5 | 48.0 | -73.1 | 4.3 | 3.5 | -53.9 | -96.4 | -4.9 | front-door, complex pair (1.12) |
| H4/sto3g x2.5 |  | -397.9 | 173.1 | 92.3 | 11.4 | -402.7 | -11.5 | -81.3 | -205.9 | -448.5 | -84.5 | front-door, complex pair (0.82) |
| H6/sto3g x1 | H | -83.8 | 29.3 | 20.4 | 11.5 | 2.9 | -0.9 | 4.6 | 0.1 | -0.1 | 0.9 | front-door, real (1.76) |
| H6/sto3g x1.5 | H | -189.9 | 87.3 | 63.7 | 40.2 | 0.5 | 0.3 | 16.6 | -7.1 | -11.4 | 9.4 | front-door, complex pair (1.47) |
| H6/sto3g x2 | H | -381.1 | 190.3 | 134.0 | 77.8 | -83.6 | -5.3 | 11.4 | -84.0 | -143.8 | -1.3 | front-door, complex pair (1.04) |
| H8/sto3g x1 |  | -111.7 | 37.5 | 26.2 | 14.9 | 5.1 | -0.6 | 6.1 | 0.5 | 0.2 | 2.6 | front-door, real (1.63) |
| H8/sto3g x1.5 |  | -250.0 | 114.1 | 84.2 | 54.2 | 7.0 | -0.3 | 23.8 | -7.7 | -12.6 | 16.5 | front-door, complex pair (1.41) |
| H8/sto3g x2 |  | -504.5 | 253.7 | 181.1 | 108.5 | -91.2 | -19.9 | 20.7 | -114.2 | -189.4 | 3.1 | front-door, complex pair (0.99) |
| BeH2/sto3g x1 | H | -34.9 | 11.9 | 8.1 | 4.3 | 0.6 | -3.3 | 1.7 | 0.3 | 0.2 | -0.3 | front-door, real (1.67) |
| BeH2/sto3g x1.5 | H | -91.5 | 40.8 | 29.6 | 18.4 | 0.5 | -2.4 | 8.1 | -0.4 | -2.0 | 2.5 | front-door, real (1.42) |
| BeH2/sto3g x2 | H | -232.4 | 119.8 | 86.9 | 54.1 | -38.0 | 41.9 | 15.9 | -37.1 | -74.9 | 23.2 | front-door, complex pair (1.20) |
| HCl/sto3g x1 |  | -19.0 | 6.2 | 4.2 | 2.2 | 0.4 | -1.2 | 0.8 | -0.0 | -0.0 | -0.3 | front-door, real (2.43) |
| HCl/sto3g x1.5 |  | -61.7 | 27.9 | 20.3 | 12.7 | 0.2 | 0.1 | 4.8 | -3.4 | -3.6 | 3.5 | front-door, complex pair (1.57) |
| HCl/sto3g x2 |  | -141.8 | 65.7 | 44.1 | 22.5 | -34.3 | 11.8 | -6.9 | -69.1 | -74.0 | 3.6 | front-door, complex pair (1.01) |
| LiF/sto3g x1 |  | -71.9 | 12.5 | 19.4 | 26.3 | 23.7 | 20.9 | -22.1 | 15.6 | 15.5 | -8.1 | back-door, real (0.35) |
| LiF/sto3g x1.5 |  | -97.5 | 40.9 | 38.1 | 35.2 | 34.6 | 34.8 | -3.9 | 41.8 | 18022 | -10.2 | back-door, real (0.27) |
| LiF/sto3g x2 |  | -158.7 | 67.4 | 44.2 | 21.0 | -27.0 | -4.1 | -17.4 | -201.3 | -227.0 | -7.0 | back-door, real (0.29) |
| HCN/sto3g x1 |  | -165.2 | 12.1 | 11.9 | 11.7 | 11.7 | 11.8 | 5.1 | 12.2 | 11.1 | -14.5 | back-door, real (1.06) |
| HCN/sto3g x1.5 |  | -374.7 | 8.9 | 85.4 | 162.0 | 116.8 | 36.5 | -120.1 | 62.8 | 60.9 | 22.1 | back-door, real (0.54) |
| CH2/sto3g x1 |  | -60.1 | 24.7 | 18.3 | 12.0 | 4.8 | -3.4 | 6.7 | 2.9 | 2.8 | 3.4 | front-door, real (1.27) |
| CH2/sto3g x1.5 |  | -141.2 | 58.3 | 42.1 | 25.9 | 5.2 | 2.1 | 11.8 | 0.7 | -0.2 | 5.0 | front-door, complex pair (1.94) |
| CH2/sto3g x2 |  | -294.8 | 116.5 | 83.2 | 49.9 | 10.3 | 52.6 | 13.2 | -31.8 | -41.1 | 12.3 | front-door, complex pair (1.17) |
| Ne/6-31g x1 |  | -115.1 | 1.8 | 2.5 | 3.1 | 3.1 | 2.8 | -0.1 | 2.2 | 2.0 | -4.7 | back-door, real (2.84) |
| HF/6-31g x1 | H | -131.4 | 3.7 | 4.3 | 4.9 | 4.9 | 4.9 | 0.6 | 4.0 | 3.6 | -0.6 | back-door, real (1.73) |
| HF/6-31g x1.5 | H | -160.2 | 8.8 | 10.3 | 11.7 | 11.7 | 10.9 | 2.4 | 9.5 | 8.9 | 3.2 | front-door, real (1.83) |
| HF/6-31g x2 | H | -202.8 | 24.6 | 25.5 | 26.5 | 26.5 | 25.6 | 7.0 | 24.8 | 23.5 | 18.9 | front-door, complex pair (1.41) |
| LiH/6-31g x1 | H | -18.7 | 6.4 | 4.5 | 2.7 | 1.1 | -1.8 | 1.3 | 0.5 | 0.4 | 1.0 | front-door, real (1.50) |
| LiH/6-31g x1.5 | H | -27.8 | 12.2 | 9.4 | 6.6 | 3.4 | -1.2 | 3.8 | 1.1 | 0.5 | 3.3 | front-door, real (1.37) |
| LiH/6-31g x2 | H | -46.5 | 25.3 | 21.0 | 16.7 | 10.8 | 6.7 | 11.1 | 0.4 | -6.1 | 11.2 | front-door, real (1.09) |
| LiH/6-31g x3 | H | -101.3 | 55.4 | 46.8 | 38.2 | 27.7 | 41.8 | 8.5 | 79.5 | 287.6 | 21.2 | front-door, complex pair (0.82) |
| BH/6-31g x1 |  | -62.6 | 24.8 | 18.1 | 11.4 | 4.1 | -3.7 | 5.6 | 1.2 | 0.8 | 3.0 | front-door, real (1.62) |
| BH/6-31g x1.5 |  | -79.8 | 33.8 | 25.0 | 16.1 | 4.9 | 0.4 | 7.6 | 0.0 | -0.9 | 5.3 | front-door, complex pair (1.61) |
| BH/6-31g x2 |  | -106.4 | 49.4 | 37.5 | 25.6 | 8.5 | 12.6 | 12.5 | -3.6 | -6.8 | 12.7 | front-door, complex pair (1.33) |
| H2/6-31g x1 |  | -24.9 | 7.5 | 4.9 | 2.3 | 0.1 | -1.5 | 0.7 | 0.0 | -0.1 | -0.8 | front-door, real (2.42) |
| H2/6-31g x1.5 |  | -36.0 | 14.0 | 10.0 | 5.9 | 1.1 | -0.2 | 2.5 | -0.0 | -0.5 | 0.2 | front-door, complex pair (1.93) |
| H2/6-31g x2 |  | -55.5 | 26.3 | 19.7 | 13.0 | 2.0 | 3.6 | 6.0 | -1.8 | -4.8 | 3.3 | front-door, complex pair (1.57) |
| H2/6-31g x3 |  | -118.6 | 62.6 | 45.6 | 28.6 | -24.1 | 19.2 | 6.6 | -33.0 | -118.9 | 8.0 | front-door, complex pair (1.14) |
| H4/6-31g x1 |  | -59.7 | 18.6 | 12.7 | 6.8 | 2.1 | -0.9 | 2.6 | 0.4 | 0.2 | 0.3 | front-door, complex pair (1.93) |
| H4/6-31g x1.5 |  | -93.1 | 40.2 | 29.9 | 19.7 | 6.9 | 3.6 | 9.6 | -0.3 | -2.0 | 6.4 | front-door, complex pair (1.61) |
| H4/6-31g x2 |  | -155.7 | 80.0 | 61.5 | 43.1 | 7.9 | 13.2 | 20.6 | -14.4 | -30.1 | 16.7 | front-door, complex pair (1.26) |
| H6/6-31g x1 | H | -92.1 | 27.1 | 18.5 | 9.9 | 3.8 | -0.9 | 3.9 | 0.6 | 0.4 | 1.5 | front-door, real (1.72) |
| H6/6-31g x1.5 | H | -139.3 | 58.4 | 43.7 | 29.0 | 12.2 | 4.6 | 14.5 | 0.6 | -1.2 | 11.3 | front-door, complex pair (1.53) |
| H6/6-31g x2 | H | -231.0 | 117.9 | 91.4 | 64.9 | 18.3 | 15.2 | 32.6 | -18.4 | -35.8 | 27.7 | front-door, complex pair (1.19) |
| H2O/6-31g* x1 | H | -89.0 | 9.7 | 6.8 | 3.8 | 3.4 | 2.9 | 0.6 | -3.5 | -4.0 | -1.2 | back-door, real (1.77) |
| H2O/6-31g* x1.5 | H | -154.3 | 21.5 | 18.4 | 15.3 | 15.0 | 16.1 | 5.2 | 31.2 | 7980 | 2.0 | front-door, real (2.08) |
| H2O/6-31g* x2 | H | -240.2 | 51.3 | 49.1 | 46.8 | 46.7 | 48.6 | 18.2 | 52.2 | 13958 | 12.4 | front-door, complex pair (1.43) |

### T7. Dropped points

* HF/sto3g x2.5: RHF not converged
* CO/sto3g x2: overlap 0.093
* F2/sto3g x2: overlap 0.000
* HCN/sto3g x2: overlap 0.144

Held-out molecules: BH3, BeH2, C2, CH4, H2O, H6, HF, LiH, N2. Train molecules: BH, CH2, CO, F2, H2, H4, H8, HCN, HCl, LiF, NH3, Ne.
