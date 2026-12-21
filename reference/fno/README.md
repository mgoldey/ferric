# FNO + ΔMP2 for CCSD(T): measurements

Measured on the commit that added `ferric-cc/src/fno.rs` (branch `approx-a`), release build, 4 cores shared with other
jobs, frozen core `auto`, RI integrals with the matching `-ri` auxiliary basis, exact-integral RHF. Every error is
against ferric's own untruncated CCSD(T) on the same reference (PySCF was not used). Energies are total CCSD(T)
correlation energies including ΔMP2; errors are `FNO − canonical` in mHa, so a negative number means the truncated run
recovered more correlation than the canonical one. Occupations are spin-summed natural occupations of the MP2 virtual
density; `ret` is `[cc] fno_retained`, `thr` is `[cc] fno_threshold`.

Reproduce with `python3 reference/fno/measure.py`: `accuracy [system ...]` (runs ferric, writes `reference/fno/runs/`),
`stages` (CCSD and (T) stage times from `FERRIC_TIMING`), `summary reference/fno/accuracy_cc-pvtz.jsonl` and
`reaction reference/fno/accuracy_cc-pvtz.jsonl`. Raw results: `accuracy_cc-pvtz.jsonl`, `cc_stage_times.jsonl`.

## Total-energy error, cc-pVTZ (virtuals kept / error in mHa)

| system | nv | thr 1e-5 | thr 1e-4 | thr 3e-4 | ret 0.999 | ret 0.995 | ret 0.99 |
|---|---|---|---|---|---|---|---|
| H2 | 27 | 22 / -0.06 | 9 / -1.06 | 5 / -2.02 | 23 / -0.05 | 19 / -0.22 | 15 / -0.45 |
| HF | 39 | 37 / +0.00 | 28 / -0.04 | 20 / +1.21 | 33 / -0.05 | 28 / -0.04 | 24 / +0.22 |
| H2O | 53 | 49 / -0.02 | 31 / -0.47 | 25 / -0.34 | 44 / -0.15 | 35 / -0.38 | 29 / -0.48 |
| NH3 | 67 | 63 / -0.03 | 36 / -1.10 | 25 / -1.09 | 56 / -0.23 | 43 / -0.87 | 36 / -1.10 |
| N2 | 53 | 52 / +0.00 | 46 / -0.17 | 29 / +0.72 | 47 / -0.12 | 40 / -0.10 | 34 / +0.65 |
| H2CO | 80 | 77 / -0.02 | 54 / -0.76 | 38 / -0.32 | 68 / -0.22 | 54 / -0.76 | 46 / -1.00 |
| CH3OH | 107 | 102 / -0.03 | 61 / -1.67 | 44 / -1.39 | 90 / -0.30 | 70 / -1.23 | 59 / -1.77 |
| C2H4 | 108 | 101 / -0.08 | 63 / -1.84 | 41 / -2.41 | 90 / -0.38 | 69 / -1.53 | 57 / -2.33 |
| C2H6 | 135 | 126 / -0.09 | 72 / -2.96 | 49 / -3.75 | 114 / -0.39 | 88 / -1.85 | 73 / -2.90 |

Over the nine systems:

| criterion | mean abs error | max abs error | mean abs error without ΔMP2 | kept fraction: mean (min to max, sd) |
|---|---|---|---|---|
| thr 1e-5 | 0.039 | 0.090 | 0.15 | 0.93 (0.81 to 0.98, 0.045) |
| thr 1e-4 | 1.121 | 2.962 | 6.07 | 0.60 (0.33 to 0.87, 0.138) |
| thr 3e-4 | 1.473 | 3.753 | 21.06 | 0.41 (0.19 to 0.55, 0.101) |
| ret 0.999 | 0.208 | 0.387 | 0.94 | 0.85 (0.83 to 0.89, 0.016) |
| ret 0.995 | 0.777 | 1.854 | 4.76 | 0.68 (0.64 to 0.75, 0.037) |
| ret 0.99 | 1.210 | 2.900 | 9.67 | 0.57 (0.53 to 0.64, 0.036) |

At a matched kept fraction the two criteria are equally accurate (thr 1e-4 keeps 0.60 with mean error 1.12 mHa and max
2.96; ret 0.99 keeps 0.57 with 1.21 and 2.90). The retained fraction fixes how many virtuals are kept; the absolute
threshold does not (0.33 to 0.87 for 1e-4). The error grows with system size (C2H6 is the worst row throughout).

## (T) scaling, rejected

Scaling E(T) from the kept space by E_MP2(full)/E_MP2(kept), or by the ratio of the ΔMP2-corrected CCSD correlation to
the uncorrected one, makes the total error larger, because the ΔMP2-corrected total is already over-correlated at
cc-pVTZ. Mean abs error over the nine systems (plain / MP2-scaled / CCSD-scaled): ret 0.999 0.208 / 0.252 / 0.250,
ret 0.995 0.777 / 0.985 / 0.976, ret 0.99 1.210 / 1.410 / 1.394. Not kept.

## Reaction energy, C2H4 + H2 → C2H6, cc-pVTZ (kcal/mol)

Canonical CCSD(T) −39.667.

| criterion | reaction energy | error |
|---|---|---|
| thr 1e-5 | -39.634 | +0.033 |
| thr 1e-4 | -39.703 | -0.036 |
| thr 3e-4 | -39.242 | +0.425 |
| ret 0.999 | -39.643 | +0.024 |
| ret 0.995 | -39.732 | -0.065 |
| ret 0.99 | -39.744 | -0.077 |

## Cost of the correlated stages (CCSD plus (T), seconds; `FERRIC_TIMING` stage totals)

Taken while a build of the same checkout ran on the other cores, so the ratios are indicative, not tight. The wall time
of a whole run also contains the SCF and the integral setup, which FNO does not touch. Error is `FNO − canonical` in mHa.

| system | criterion | virtuals kept | CCSD | (T) | sum | speed-up | error |
|---|---|---|---|---|---|---|---|
| C2H6 cc-pVTZ | canonical | 135 | 73.9 | 15.7 | 89.6 | 1.0 | 0 |
| C2H6 cc-pVTZ | ret 0.999 | 114 | 41.2 | 6.5 | 47.7 | 1.9 | -0.39 |
| C2H6 cc-pVTZ | ret 0.995 | 88 | 16.1 | 2.5 | 18.7 | 4.8 | -1.85 |
| C2H6 cc-pVTZ | ret 0.99 | 73 | 8.7 | 1.2 | 9.9 | 9.1 | -2.90 |
| benzene cc-pVDZ | canonical | 93 | 69.5 | 23.4 | 92.9 | 1.0 | 0 |
| benzene cc-pVDZ | ret 0.999 | 87 | 54.4 | 22.0 | 76.4 | 1.2 | +0.13 |
| benzene cc-pVDZ | ret 0.995 | 77 | 48.3 | 13.7 | 62.0 | 1.5 | +0.96 |
| benzene cc-pVDZ | ret 0.99 | 70 | 38.4 | 12.1 | 50.5 | 1.8 | +2.68 |
| furan cc-pVDZ | canonical | 72 | 32.1 | 5.8 | 37.9 | 1.0 | 0 |
| furan cc-pVDZ | ret 0.999 | 68 | 19.6 | 4.6 | 24.2 | 1.6 | +0.17 |
| furan cc-pVDZ | ret 0.995 | 60 | 17.0 | 3.9 | 20.9 | 1.8 | +1.02 |
| furan cc-pVDZ | ret 0.99 | 55 | 14.2 | 2.9 | 17.2 | 2.2 | +2.28 |

At cc-pVDZ few virtuals are removable and the sign of the error is the opposite of cc-pVTZ (ΔMP2 under-corrects).
