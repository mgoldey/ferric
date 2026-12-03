### n2_1.10: FCI space 627264 dets (Ms=0, no symmetry), 148538 of them carry weight in the FCI ground state (>1e-9); FCI roots -108.999941, -108.704522, -108.704218, -108.656845  (gap E1-E0 = 295.4 mEh)

**T1. Variational / PT2 / Temple (oracle E1).** err = E - E_FCI; width = E - L (mEh). `n_fo` = determinants in H|psi> (first-order space, what HCI touches).

| delta | n_det | % of FCI | % of eff. | n_fo % | err_var | var (Eh^2) | err_var+PT2 | Temple L-E_FCI | width | width/err | PT2 pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | 0.00 | 0.01 | 0.4 | 62.739 | 1.42e-01 | -7.125 | -547.803 | 610.542 | 9.7 | 0.89 |
| 0.001 | 28 | 0.00 | 0.02 | 1.0 | 41.304 | 1.00e-01 | -2.571 | -353.717 | 395.021 | 9.6 | 0.89 |
| 0.0003 | 67 | 0.01 | 0.05 | 1.9 | 23.561 | 5.95e-02 | -0.570 | -195.286 | 218.847 | 9.3 | 0.89 |
| 0.0001 | 139 | 0.02 | 0.09 | 2.9 | 13.070 | 3.50e-02 | -0.095 | -110.955 | 124.025 | 9.5 | 0.89 |
| 3e-05 | 260 | 0.04 | 0.18 | 3.7 | 5.573 | 1.85e-02 | -0.319 | -58.177 | 63.750 | 11.4 | 0.91 |
| 1e-05 | 376 | 0.06 | 0.25 | 4.6 | 3.538 | 1.34e-02 | -0.262 | -42.311 | 45.849 | 13.0 | 0.92 |
| 3e-06 | 673 | 0.11 | 0.45 | 7.1 | 2.091 | 8.67e-03 | -0.156 | -27.465 | 29.556 | 14.1 | 0.92 |
| 1e-06 | 1235 | 0.20 | 0.83 | 10.4 | 1.223 | 5.13e-03 | -0.069 | -16.209 | 17.432 | 14.2 | 0.93 |
| 3e-07 | 2555 | 0.41 | 1.72 | 14.1 | 0.570 | 2.49e-03 | -0.018 | -7.876 | 8.446 | 14.8 | 0.93 |

PT2 pos = (E_var + PT2 - L)/(E_var - L): 0 = on the lower bound, 1 = on E_var, >1 above E_var (wrong sign), <0 below the lower bound.

**T2.1. Lehmann j=1 (Temple on the k-step Lanczos Ritz vector), seed rho = oracle E1.** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -57.420 / 66.605 (x7.3) | -20.995 / 24.698 (x6.7) | -12.290 / 13.883 (x8.7) | -5.939 / 6.584 (x10.2) | -2.556 / 2.807 (x11.2) |
| 0.001 | 28 | -37.136 / 41.950 (x8.7) | -10.513 / 12.047 (x7.9) | -4.290 / 4.897 (x8.1) | -2.096 / 2.369 (x8.7) | -1.010 / 1.127 (x9.7) |
| 0.0003 | 67 | -28.275 / 31.705 (x9.2) | -8.439 / 9.408 (x9.7) | -2.921 / 3.264 (x9.5) | -1.200 / 1.350 (x9.0) | -0.585 / 0.654 (x9.5) |
| 0.0001 | 139 | -20.967 / 23.084 (x10.9) | -5.736 / 6.311 (x11.0) | -1.897 / 2.097 (x10.5) | -0.761 / 0.840 (x10.6) | -0.330 / 0.362 (x11.6) |
| 3e-05 | 260 | -9.916 / 10.901 (x11.1) | -2.872 / 3.148 (x11.4) | -0.952 / 1.046 (x11.2) | -0.363 / 0.398 (x11.4) | -0.143 / 0.156 (x11.4) |
| 1e-05 | 376 | -5.682 / 6.200 (x12.0) | -1.492 / 1.634 (x11.6) | -0.481 / 0.530 (x11.0) | -0.187 / 0.206 (x10.9) | -0.079 / 0.087 (x11.1) |
| 3e-06 | 673 | -3.155 / 3.405 (x13.6) | -0.694 / 0.751 (x13.1) | -0.188 / 0.205 (x11.8) | -0.066 / 0.072 (x10.8) | -0.027 / 0.030 (x10.5) |
| 1e-06 | 1235 | -1.627 / 1.759 (x13.3) | -0.339 / 0.367 (x12.9) | -0.087 / 0.096 (x11.6) | -0.029 / 0.032 (x10.2) | -0.012 / 0.013 (x9.6) |
| 3e-07 | 2555 | -0.690 / 0.742 (x14.2) | -0.139 / 0.149 (x14.1) | -0.035 / 0.038 (x12.3) | -0.011 / 0.013 (x10.6) | -0.005 / 0.005 (x9.9) |
| support % (last row) | | 13.7 | 24.8 | 24.9 | 24.9 | 24.9 |

**T2.2. Lehmann j=2 (two lowest Ritz vectors), seed rho = oracle E2 (third root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 28 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 67 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 139 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 260 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 376 | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 673 | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1235 | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 2555 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 13.7 | 24.8 | 24.9 | 24.9 | 24.9 |

**T2.3. Lehmann j=3, seed rho = oracle E3 (fourth root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 28 | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 67 | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 139 | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 260 | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 376 | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 673 | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1235 | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 2555 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 13.7 | 24.8 | 24.9 | 24.9 | 24.9 |

**T3. PM-style self-consistent chain (seed at oracle E_{m+1}, chain down to level 1).** L - E_FCI (mEh).

| delta | n_det | m=2,k=3 | m=2,k=4 | m=2,k=6 | m=3,k=3 | m=3,k=4 | m=3,k=6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 28 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0003 | 67 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.0001 | 139 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-05 | 260 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-05 | 376 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-06 | 673 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1e-06 | 1235 | n/a | n/a | n/a | n/a | n/a | n/a |
| 3e-07 | 2555 | n/a | n/a | n/a | n/a | n/a | n/a |

**T4. Non-oracle seeds (NOT rigorous).** L - E_FCI (mEh); a positive entry = bound VIOLATED. S-seed: rho = 2nd root of H restricted to the selected space (an upper bound of E1). Ritz-seed: rho = 2nd Ritz value of the same k-step Krylov space.

| delta | n_det | Temple S-seed | LM k=3 S | LM k=6 S | LM k=3 Ritz | LM k=6 Ritz | E1 err of S seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 9 | -166.836 | -6.926 | -0.965 | 0.354 | -0.585 | 386.1 |
| 0.001 | 28 | -119.208 | -3.789 | -0.383 | -0.023 | -0.165 | 371.3 |
| 0.0003 | 67 | -69.120 | -3.200 | -0.222 | -0.247 | -0.072 | 370.1 |
| 0.0001 | 139 | -43.414 | -2.368 | -0.138 | -0.188 | -0.039 | 337.6 |
| 3e-05 | 260 | -23.932 | -1.195 | -0.059 | -0.049 | -0.015 | 336.4 |
| 1e-05 | 376 | -17.932 | -0.628 | -0.033 | -0.008 | -0.007 | 331.4 |
| 3e-06 | 673 | -11.973 | -0.302 | -0.011 | -0.005 | -0.002 | 323.1 |
| 1e-06 | 1235 | -7.190 | -0.149 | -0.005 | -0.002 | -0.001 | 315.3 |
| 3e-07 | 2555 | -3.582 | -0.063 | -0.002 | -0.001 | -0.000 | 304.9 |

violations among the 45 non-oracle entries above: 1

Oracle-seeded bounds checked: 54, violations: 0.
