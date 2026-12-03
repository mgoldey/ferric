### h2o: FCI space 245025 dets (Ms=0, no symmetry), 61411 of them carry weight in the FCI ground state (>1e-9); FCI roots -76.119948, -75.834964, -75.808044, -75.753338  (gap E1-E0 = 285.0 mEh)

**T1. Variational / PT2 / Temple (oracle E1).** err = E - E_FCI; width = E - L (mEh). `n_fo` = determinants in H|psi> (first-order space, what HCI touches).

| delta | n_det | % of FCI | % of eff. | n_fo % | err_var | var (Eh^2) | err_var+PT2 | Temple L-E_FCI | width | width/err | PT2 pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | 0.00 | 0.01 | 1.1 | 103.244 | 3.32e-01 | -14.813 | -1721.774 | 1825.018 | 17.7 | 0.94 |
| 0.001 | 43 | 0.02 | 0.07 | 2.9 | 59.145 | 1.79e-01 | -0.485 | -733.399 | 792.544 | 13.4 | 0.92 |
| 0.0003 | 118 | 0.05 | 0.19 | 4.4 | 25.154 | 8.58e-02 | 1.304 | -304.996 | 330.150 | 13.1 | 0.93 |
| 0.0001 | 192 | 0.08 | 0.31 | 5.1 | 13.167 | 5.38e-02 | 0.127 | -184.728 | 197.895 | 15.0 | 0.93 |
| 3e-05 | 286 | 0.12 | 0.47 | 5.8 | 7.661 | 4.04e-02 | -0.401 | -138.113 | 145.774 | 19.0 | 0.94 |
| 1e-05 | 443 | 0.18 | 0.72 | 8.9 | 5.215 | 2.89e-02 | -0.218 | -98.058 | 103.274 | 19.8 | 0.95 |

PT2 pos = (E_var + PT2 - L)/(E_var - L): 0 = on the lower bound, 1 = on E_var, >1 above E_var (wrong sign), <0 below the lower bound.

**T2.1. Lehmann j=1 (Temple on the k-step Lanczos Ritz vector), seed rho = oracle E1.** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -132.882 / 144.444 (x12.5) | -32.418 / 35.567 (x11.3) | -9.891 / 10.906 (x10.7) | -3.762 / 4.199 (x9.6) | -1.697 / 1.886 (x10.0) |
| 0.001 | 43 | -90.536 / 98.864 (x11.9) | -28.146 / 30.801 (x11.6) | -9.667 / 10.631 (x11.0) | -3.480 / 3.876 (x9.8) | -1.539 / 1.730 (x9.1) |
| 0.0003 | 118 | -66.403 / 71.571 (x13.8) | -15.469 / 16.991 (x11.2) | -5.627 / 6.229 (x10.4) | -2.224 / 2.470 (x10.0) | -0.932 / 1.052 (x8.8) |
| 0.0001 | 192 | -36.640 / 39.747 (x12.8) | -9.921 / 10.817 (x12.1) | -2.894 / 3.252 (x9.1) | -1.431 / 1.598 (x9.6) | -0.638 / 0.718 (x8.9) |
| 3e-05 | 286 | -16.104 / 17.273 (x14.8) | -3.925 / 4.220 (x14.3) | -0.977 / 1.066 (x11.9) | -0.367 / 0.401 (x11.6) | -0.151 / 0.165 (x11.7) |
| 1e-05 | 443 | -9.054 / 9.670 (x15.7) | -1.889 / 2.039 (x13.5) | -0.510 / 0.561 (x11.1) | -0.202 / 0.223 (x10.9) | -0.084 / 0.093 (x10.3) |
| support % (last row) | | 8.7 | 24.2 | 25.1 | 25.1 | 25.1 |

**T2.2. Lehmann j=2 (two lowest Ritz vectors), seed rho = oracle E2 (third root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 43 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 118 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 192 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 286 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 443 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 8.7 | 24.2 | 25.1 | 25.1 | 25.1 |

**T2.3. Lehmann j=3, seed rho = oracle E3 (fourth root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 43 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 118 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 192 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 286 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 443 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 8.7 | 24.2 | 25.1 | 25.1 | 25.1 |

**T3. PM-style self-consistent chain (seed at oracle E_{m+1}, chain down to level 1).** L - E_FCI (mEh).

| delta | n_det | m=2,k=3 | m=2,k=4 | m=2,k=6 | m=3,k=3 | m=3,k=4 | m=3,k=6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 43 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 118 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 192 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 286 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 443 | n/a | n/a | n/a | n/a | n/a | n/a |

**T4. Non-oracle seeds (NOT rigorous).** L - E_FCI (mEh); a positive entry = bound VIOLATED. S-seed: rho = 2nd root of H restricted to the selected space (an upper bound of E1). Ritz-seed: rho = 2nd Ritz value of the same k-step Krylov space.

| delta | n_det | Temple S-seed | LM k=3 S | LM k=6 S | LM k=3 Ritz | LM k=6 Ritz | E1 err of S seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -105.779 | -2.793 | -0.129 | -0.205 | -0.140 | 1405.1 |
| 0.001 | 43 | -57.412 | -2.806 | -0.118 | -0.418 | -0.120 | 1309.8 |
| 0.0003 | 118 | -48.320 | -2.522 | -0.131 | -0.051 | -0.067 | 907.7 |
| 0.0001 | 192 | -34.871 | -1.818 | -0.100 | -0.036 | -0.048 | 847.9 |
| 3e-05 | 286 | -82.029 | -2.327 | -0.089 | 0.005 | -0.010 | 173.4 |
| 1e-05 | 443 | -59.185 | -1.129 | -0.049 | 0.021 | -0.005 | 168.9 |

violations among the 30 non-oracle entries above: 2

Oracle-seeded bounds checked: 36, violations: 0.
