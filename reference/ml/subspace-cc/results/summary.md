
### h2o_stretch (30 test points; errors are E_method - E_CCSD(converged), mEh)
| K | max err: nearest | interp c0 (1 build) | Galerkin, Lambda | Galerkin, no Lambda | builds Newton-FD (full conv) | builds to <0.1 mEh | builds Broyden-warm (full) | CCSD(DIIS) builds to <0.1 mEh, nearest guess / MP2 guess | \|F\|<1e-5 stop: builds, max err |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 8.669 | 0.0929 | 0.00137 | 0.00253 | 5.0 | 1.0 | 5.2 | 3.8 / 4.0 | 2.7, 0.00746 |
| 4 | 5.505 | 0.0084 | 0.00002 | 0.00011 | 6.0 | 1.0 | 4.1 | 3.7 / 4.0 | 1.0, 0.00840 |
| 5 | 4.289 | 0.0013 | 0.00000 | 0.00001 | 6.6 | 1.0 | 4.7 | 3.5 / 4.0 | 1.0, 0.00131 |
| 6 | 3.120 | 0.0001 | 0.00001 | 0.00001 | 7.1 | 1.0 | 1.9 | 3.4 / 4.0 | 1.0, 0.00010 |

Certificate / true error (converged Galerkin solution; points with |true| > 1 nEh):
| K | n | exact-Lambda: median, min..max, frac within 3x | cheap (1 Jacobi step on interpolated Lambda): median, min..max, frac within 3x |
|---|---|---|---|
| 3 | 30 | 1.00, 1.00..1.00, 100% | 0.82, 0.80..0.83, 100% |
| 4 | 26 | 1.00, 1.00..1.00, 100% | 0.79, 0.77..0.81, 100% |
| 5 | 2 | 1.00, 1.00..1.00, 100% | 1.00, 1.00..1.00, 100% |
| 6 | 4 | 1.00, 1.00..1.00, 100% | 1.00, 1.00..1.00, 100% |

### h2o_bend (30 test points; errors are E_method - E_CCSD(converged), mEh)
| K | max err: nearest | interp c0 (1 build) | Galerkin, Lambda | Galerkin, no Lambda | builds Newton-FD (full conv) | builds to <0.1 mEh | builds Broyden-warm (full) | CCSD(DIIS) builds to <0.1 mEh, nearest guess / MP2 guess | \|F\|<1e-5 stop: builds, max err |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 0.596 | 0.0175 | 0.00077 | 0.00063 | 5.0 | 1.0 | 3.4 | 1.7 / 4.0 | 1.4, 0.01032 |
| 4 | 0.463 | 0.0145 | 0.00001 | 0.00009 | 6.0 | 1.0 | 3.1 | 1.6 / 4.0 | 1.3, 0.01001 |
| 5 | 0.339 | 0.0015 | 0.00000 | 0.00000 | 6.6 | 1.0 | 1.9 | 1.4 / 4.0 | 1.0, 0.00149 |
| 6 | 0.274 | 0.0002 | 0.00001 | 0.00001 | 7.8 | 1.0 | 2.0 | 1.4 / 4.0 | 1.0, 0.00018 |

Certificate / true error (converged Galerkin solution; points with |true| > 1 nEh):
| K | n | exact-Lambda: median, min..max, frac within 3x | cheap (1 Jacobi step on interpolated Lambda): median, min..max, frac within 3x |
|---|---|---|---|
| 3 | 30 | 1.00, 1.00..1.00, 100% | 0.84, 0.84..0.85, 100% |
| 4 | 18 | 1.00, 1.00..1.00, 100% | 0.79, 0.78..0.79, 100% |
| 5 | 2 | 1.00, 1.00..1.00, 100% | 1.00, 1.00..1.00, 100% |
| 6 | 1 | 1.00, 1.00..1.00, 100% | 1.00, 1.00..1.00, 100% |

### h2o_2d (30 test points; errors are E_method - E_CCSD(converged), mEh)
| K | max err: nearest | interp c0 (1 build) | Galerkin, Lambda | Galerkin, no Lambda | builds Newton-FD (full conv) | builds to <0.1 mEh | builds Broyden-warm (full) | CCSD(DIIS) builds to <0.1 mEh, nearest guess / MP2 guess | \|F\|<1e-5 stop: builds, max err |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 10.024 | 0.7174 | 0.06941 | 0.07073 | 7.1 | 3.7 | 4.4 | 3.8 / 4.0 | 2.5, 0.07196 |
| 4 | 8.317 | 0.5991 | 0.04992 | 0.05284 | 9.3 | 5.7 | 5.2 | 3.6 / 4.0 | 2.8, 0.05412 |
| 5 | 9.731 | 0.2650 | 0.00255 | 0.00402 | 9.8 | 3.0 | 6.1 | 3.7 / 4.0 | 3.3, 0.00727 |
| 6 | 4.753 | 0.0467 | 0.00374 | 0.00459 | 8.2 | 1.0 | 6.2 | 3.6 / 4.0 | 2.6, 0.00690 |
| 8 | 8.142 | 0.0566 | 0.00008 | 0.00023 | 10.0 | 1.0 | 5.2 | 3.6 / 4.0 | 1.8, 0.00524 |

Certificate / true error (converged Galerkin solution; points with |true| > 1 nEh):
| K | n | exact-Lambda: median, min..max, frac within 3x | cheap (1 Jacobi step on interpolated Lambda): median, min..max, frac within 3x |
|---|---|---|---|
| 3 | 30 | 1.00, 0.99..1.00, 100% | 0.82, 0.76..0.85, 100% |
| 4 | 30 | 1.00, 0.99..1.00, 100% | 0.83, 0.80..0.86, 100% |
| 5 | 30 | 1.00, 0.98..1.00, 100% | 0.81, 0.77..0.88, 100% |
| 6 | 30 | 1.00, 0.98..1.00, 100% | 0.86, 0.81..0.89, 100% |
| 8 | 30 | 1.00, 0.99..1.00, 100% | 0.82, 0.80..0.84, 100% |

### n2_stretch (30 test points; errors are E_method - E_CCSD(converged), mEh)
| K | max err: nearest | interp c0 (1 build) | Galerkin, Lambda | Galerkin, no Lambda | builds Newton-FD (full conv) | builds to <0.1 mEh | builds Broyden-warm (full) | CCSD(DIIS) builds to <0.1 mEh, nearest guess / MP2 guess | \|F\|<1e-5 stop: builds, max err |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 14.172 | 0.0493 | 0.00120 | 0.00068 | 5.0 | 1.0 | 5.9 | 4.1 / 5.5 | 3.3, 0.00884 |
| 4 | 8.769 | 0.0069 | 0.00001 | 0.00021 | 6.0 | 1.0 | 4.8 | 3.8 / 5.5 | 1.0, 0.00691 |
| 5 | 6.709 | 0.0027 | 0.00000 | 0.00003 | 6.6 | 1.0 | 2.4 | 3.7 / 5.5 | 1.0, 0.00268 |
| 6 | 4.858 | 0.0001 | 0.00001 | 0.00001 | 7.1 | 1.0 | 1.9 | 3.6 / 5.5 | 1.0, 0.00009 |

Certificate / true error (converged Galerkin solution; points with |true| > 1 nEh):
| K | n | exact-Lambda: median, min..max, frac within 3x | cheap (1 Jacobi step on interpolated Lambda): median, min..max, frac within 3x |
|---|---|---|---|
| 3 | 30 | 1.00, 1.00..1.01, 100% | 0.79, 0.74..0.83, 100% |
| 4 | 20 | 1.00, 1.00..1.01, 100% | 0.77, 0.74..0.80, 100% |
| 5 | 0 | all errors < 1 nEh | |
| 6 | 4 | 1.00, 1.00..1.00, 100% | 1.00, 1.00..1.00, 100% |

### h2o_wide (30 test points; errors are E_method - E_CCSD(converged), mEh)
| K | max err: nearest | interp c0 (1 build) | Galerkin, Lambda | Galerkin, no Lambda | builds Newton-FD (full conv) | builds to <0.1 mEh | builds Broyden-warm (full) | CCSD(DIIS) builds to <0.1 mEh, nearest guess / MP2 guess | \|F\|<1e-5 stop: builds, max err |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 31.788 | 1.3806 | 0.25674 | 0.20811 | 8.5 | nan | 7.5 | 5.0 / 5.3 | 5.2, 0.25672 |
| 4 | 21.875 | 0.1765 | 0.01127 | 0.01008 | 7.8 | 2.0 | 16.7 | 4.7 / 5.3 | 11.1, 0.01307 |
| 5 | 17.478 | 0.0566 | 0.00112 | 0.00087 | 6.8 | 1.0 | 19.4 | 4.4 / 5.3 | 11.0, 0.00803 |
| 6 | 12.817 | 0.0286 | 0.00006 | 0.00083 | 8.0 | 1.0 | 21.4 | 4.5 / 5.3 | 7.1, 0.00825 |

Certificate / true error (converged Galerkin solution; points with |true| > 1 nEh):
| K | n | exact-Lambda: median, min..max, frac within 3x | cheap (1 Jacobi step on interpolated Lambda): median, min..max, frac within 3x |
|---|---|---|---|
| 3 | 30 | 1.00, 1.00..1.03, 100% | 0.72, 0.63..0.82, 100% |
| 4 | 30 | 1.00, 1.00..1.02, 100% | 0.74, 0.59..0.83, 100% |
| 5 | 28 | 1.00, 1.00..1.00, 100% | 0.78, 0.68..0.83, 100% |
| 6 | 23 | 1.00, 0.98..1.00, 100% | 0.77, 0.72..0.81, 100% |

### h2o_stretch_ccpvdz (10 test points; errors are E_method - E_CCSD(converged), mEh)
| K | max err: nearest | interp c0 (1 build) | Galerkin, Lambda | Galerkin, no Lambda | builds Newton-FD (full conv) | builds to <0.1 mEh | builds Broyden-warm (full) | CCSD(DIIS) builds to <0.1 mEh, nearest guess / MP2 guess | \|F\|<1e-5 stop: builds, max err |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 12.563 | 0.7662 | 0.02931 | 0.02810 | 8.2 | 3.8 | 5.9 | 4.2 / 4.0 | 3.3, 0.03097 |
| 4 | 7.117 | 0.1737 | 0.00076 | 0.00084 | 6.0 | 4.0 | 9.0 | 3.7 / 4.0 | 6.7, 0.00758 |
| 5 | 4.337 | 0.0473 | 0.00001 | 0.00005 | 5.8 | 1.0 | 13.2 | 3.3 / 4.0 | 5.1, 0.00614 |

Certificate / true error (converged Galerkin solution; points with |true| > 1 nEh):
| K | n | exact-Lambda: median, min..max, frac within 3x | cheap (1 Jacobi step on interpolated Lambda): median, min..max, frac within 3x |
|---|---|---|---|
| 3 | 10 | 1.00, 1.00..1.00, 100% | 0.88, 0.87..0.88, 100% |
| 4 | 10 | 1.00, 1.00..1.00, 100% | 0.86, 0.85..0.88, 100% |
| 5 | 6 | 1.00, 1.00..1.00, 100% | 0.87, 0.86..0.88, 100% |

### orbital-alignment ablation (K=4; max |err| mEh over 30 test points: interp c0 / Galerkin(Lambda))
| scan | Procrustes (polar) | localized (Boys + pairing) | sign flips only | none |
|---|---|---|---|---|
| h2o_stretch | 0.008 / 0.0000 | 0.008 / 0.0000 | 71.877 / 52.8412 | 147.421 / 158.2335 |
| n2_stretch | 0.007 / 0.0000 | 116.618 / 43.3504 | 215.663 / 229.1438 | n/a |

### one-build bivariational energy: E(T(c0)) + <Lambda(c0)|R(T(c0))> (no Galerkin solve)
| scan | K | max err of E(T(c0)) mEh | max err after adding the certificate mEh | cert/true error median (range), points with |err|>1 uEh within 3x |
|---|---|---|---|---|
| h2o_stretch | 3 | 0.0929 | 0.00204 | 1.00 (0.98..1.04), 30/30 |
| h2o_stretch | 4 | 0.0084 | 0.00004 | 1.00 (1.00..1.01), 26/26 |
| h2o_stretch | 5 | 0.0013 | 0.00000 | 1.00 (1.00..1.00), 8/8 |
| h2o_bend | 3 | 0.0175 | 0.00089 | 0.96 (0.73..1.00), 25/25 |
| h2o_bend | 4 | 0.0145 | 0.00001 | 1.00 (1.00..1.00), 30/30 |
| h2o_bend | 5 | 0.0015 | 0.00000 | 1.00 (1.00..1.00), 4/4 |
| h2o_2d | 3 | 0.7174 | 0.11190 | 0.95 (0.37..4.04), 29/30 |
| h2o_2d | 4 | 0.5991 | 0.07023 | 0.91 (0.87..0.98), 30/30 |
| h2o_2d | 5 | 0.2650 | 0.01720 | 0.99 (0.90..1.07), 30/30 |
| h2o_2d | 6 | 0.0467 | 0.00587 | 1.04 (-0.25..2.34), 29/30 |
| h2o_2d | 8 | 0.0566 | 0.00031 | 0.99 (0.96..1.02), 28/28 |
| n2_stretch | 3 | 0.0493 | 0.00134 | 1.00 (0.98..1.16), 29/29 |
| n2_stretch | 4 | 0.0069 | 0.00001 | 1.00 (1.00..1.00), 15/15 |
| n2_stretch | 5 | 0.0027 | 0.00000 | 1.00 (1.00..1.00), 11/11 |
| h2o_stretch_ccpvdz | 3 | 0.7662 | 0.08724 | 0.88 (0.55..1.67), 10/10 |
| h2o_stretch_ccpvdz | 4 | 0.1737 | 0.00459 | 1.01 (0.99..1.05), 10/10 |
| h2o_stretch_ccpvdz | 5 | 0.0473 | 0.00017 | 1.00 (1.00..1.01), 8/8 |

### alchemical N2->CO, interp (mEh)
| K | max err nearest | c0 | Galerkin(Lambda) | Galerkin(no Lambda) | error at last point (lam=0.98) c0 / Galerkin | builds | cert exact-L frac within 3x | cheap |
|---|---|---|---|---|---|---|---|---|
| 3 | 9.296 | 0.0607 | 0.0057 | 0.0135 | -0.0062 / 0.0002 | 6.5 | 100% | 100% |
| 4 | 6.373 | 0.0222 | 0.0001 | 0.0008 | -0.0064 / 0.0000 | 6.0 | 100% | 100% |
| 5 | 4.926 | 0.0037 | 0.0000 | 0.0002 | -0.0015 / 0.0000 | 6.6 | n/a | n/a |

### alchemical N2->CO, extrap (mEh)
| K | max err nearest | c0 | Galerkin(Lambda) | Galerkin(no Lambda) | error at last point (lam=1.0=CO) c0 / Galerkin | builds | cert exact-L frac within 3x | cheap |
|---|---|---|---|---|---|---|---|---|
| 3 | 8.412 | 0.0144 | 0.0554 | 0.1515 | 0.0144 / 0.0554 | 8.1 | 100% | 100% |
| 4 | 8.412 | 0.1290 | 0.0040 | 0.0118 | 0.1290 / 0.0040 | 7.3 | 100% | 100% |
| 5 | 8.412 | 0.0382 | 0.0002 | 0.0006 | 0.0382 / 0.0002 | 7.0 | 100% | 100% |
| 6 | 8.412 | 0.0159 | 0.0000 | 0.0022 | 0.0159 / 0.0000 | 8.0 | 100% | 100% |
