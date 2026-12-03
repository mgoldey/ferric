## Exact nested jackknife+ over all 31 molecules (each test molecule: 30 leave-two-out fits), alpha=0.10

LOMO MAE (molecule never seen) = 3.52 mEh

| method | covered | coverage % | 95% CP CI | median full width mEh | width/MAE | half-width/MAE | uncovered |
|---|---|---|---|---|---|---|---|
| jackplus_abs | 28/31 | 90.3 | [74.2, 98.0] | 11.81 | 3.35 | 1.68 | CO2, N2O, HCOOH |
| jackplus_norm | 28/31 | 90.3 | [74.2, 98.0] | 15.14 | 4.30 | 2.15 | BH3, C2H2, N2O |
| lomo_abs_naive | 28/31 | 90.3 | [74.2, 98.0] | 11.46 | 3.25 | 1.63 | CO2, N2O, HCOOH |

## Reactions (1353 enumerated balanced reactions, <=2 species per side, coefficients 1..3; LOMO errors)

Molecule-disjoint split: cal reactions have every species in a random 15-molecule half, test reactions every species in the other 16.

| method | splits | coverage mean % | sd over splits | 5-95% of split coverage | median full width mEh | MAE mEh | width/MAE | mean #cal / #test rxns |
|---|---|---|---|---|---|---|---|---|
| abs | 497 | 86.1 | 15.2 | [56.7, 100.0] | 42.96 | 9.23 | 4.66 | 64 / 87 |
| norm | 497 | 85.7 | 15.8 | [53.4, 100.0] | 33.60 | 9.23 | 3.64 | 64 / 87 |

## The 11 documented reactions (LOMO predictions)

LOMO reaction MAE 2.62 mEh (raw DZ 6.02).

| method | covered | 95% CP CI | median full width mEh | width/MAE |
|---|---|---|---|---|
| leave-one-reaction-out split conformal (n=10 -> max) | 10/11 | [59, 100] | 23.12 | 8.83 |
| propagated molecule half-widths (sum |nu| q_mol) | 11/11 | [72, 100] | 34.38 | 13.13 |
