### n2_2.20: FCI space 627264 dets (Ms=0, no symmetry), 148270 of them carry weight in the FCI ground state (>1e-9); FCI roots -108.780382, -108.775431, -108.764798, -108.742289  (gap E1-E0 = 5.0 mEh)

**T1. Variational / PT2 / Temple (oracle E1).** err = E - E_FCI; width = E - L (mEh). `n_fo` = determinants in H|psi> (first-order space, what HCI touches).

| delta | n_det | % of FCI | % of eff. | n_fo % | err_var | var (Eh^2) | err_var+PT2 | Temple L-E_FCI | width | width/err | PT2 pos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | 0.01 | 0.04 | 2.0 | 101.689 | 1.13e-01 | 41.308 | invalid (E >= E1) | - | - | - |
| 0.001 | 62 | 0.01 | 0.04 | 2.0 | 101.689 | 1.13e-01 | 41.308 | invalid (E >= E1) | - | - | - |

PT2 pos = (E_var + PT2 - L)/(E_var - L): 0 = on the lower bound, 1 = on E_var, >1 above E_var (wrong sign), <0 below the lower bound.

**T2.1. Lehmann j=1 (Temple on the k-step Lanczos Ritz vector), seed rho = oracle E1.** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 2.0 | 26.1 | 42.1 | 42.8 | 42.9 |

**T2.2. Lehmann j=2 (two lowest Ritz vectors), seed rho = oracle E2 (third root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 2.0 | 26.1 | 42.1 | 42.8 | 42.9 |

**T2.3. Lehmann j=3, seed rho = oracle E3 (fourth root).** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.

| delta | n_det | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a |
| support % (last row) | | 2.0 | 26.1 | 42.1 | 42.8 | 42.9 |

**T3. PM-style self-consistent chain (seed at oracle E_{m+1}, chain down to level 1).** L - E_FCI (mEh).

| delta | n_det | m=2,k=3 | m=2,k=4 | m=2,k=6 | m=3,k=3 | m=3,k=4 | m=3,k=6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0.001 | 62 | n/a | n/a | n/a | n/a | n/a | n/a |

**T4. Non-oracle seeds (NOT rigorous).** L - E_FCI (mEh); a positive entry = bound VIOLATED. S-seed: rho = 2nd root of H restricted to the selected space (an upper bound of E1). Ritz-seed: rho = 2nd Ritz value of the same k-step Krylov space.

| delta | n_det | Temple S-seed | LM k=3 S | LM k=6 S | LM k=3 Ritz | LM k=6 Ritz | E1 err of S seed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | 62 | -1310.084 | -42.151 | -22.754 | 35.828 | 13.424 | 177.0 |
| 0.001 | 62 | -1310.084 | -42.151 | -22.754 | 35.828 | 13.424 | 177.0 |

violations among the 10 non-oracle entries above: 4

Oracle-seeded bounds checked: 2, violations: 2.
