# Local (block-diagonal) fit of long-range exchange with the ω basis

## Idea

The ω-derived LR fit basis (`prototypes/lr_grid/lr_basis.py:omega_basis`) is
accurate to <0.5 µEh, but the fit is global: every pair density sees every aux
function through V⁻¹ (erf metric). Can each pair density be fitted with only
the aux functions on a local domain, and does the domain stay bounded?

## Method (`local_fit.py`, `domain_size.py`)

wB97X/def2-SVP, ω = 0.3, fixed converged density, closed shell, D = 2CCᵀ with
Boys-localized occupied orbitals C. E_LR = −¼ tr(D K). Each scheme is a fit
coefficient tensor Cf[P, μ, i]. The exact half-transformed integrals
X = (P|μi) come from `eri3` contracted in numpy.

- `global`: Cf = V⁻¹X. This reproduces ferric's `df_jk(...).k` to 1e-4 µEh.
- `pari`: the AO pair (μ∈A, λ∈B) is fitted with the aux on A∪B, then λ→i.
- `pari_R`: the same, with the aux on atoms within R bohr of A or B.
- `mi_R`: (μ, i) is fitted with the aux on atoms within R of A(μ) or the Boys
  centroid of i.

There are two forms of the fitted K:

- **Plain:** K = 2 Σᵢ Cfᵢᵀ V Cfᵢ.
- **Robust (Dunlap):** K = 2 Σᵢ (XᵢᵀCfᵢ + CfᵢᵀXᵢ − CfᵢᵀVCfᵢ).

What the robust form does, exactly: (a|b) − [(a|b̃) + (ã|b) − (ã|b̃)] =
(a−ã|b−b̃). So **K_robust = K_exact − 2 Σᵢ RᵢᵀRᵢ**, where R is the erf-metric
residual of the fit. That has two consequences:

- K_robust is symmetric, and its energy is always above the exact one
  (dE ≥ 0, quadratic in the residual).
- K_robust is K_exact minus a positive semidefinite matrix. The smallest
  eigenvalue of the exact K (K c = λ S c) is only about 9e-5, so a large
  residual can make −K lose negative semidefiniteness.

The plain K is a Gram matrix, so it is always PSD. Its energy error has no
fixed sign and is first order in the residual.

## Results (dE in µEh vs exact erf K; "vs glob" is against the global ω fit)

| scheme | form | C4 dE (vs glob) | C20 dE (vs glob) | sulfameth. dE (vs glob) | C20 max\|ΔK\| | min eig(K,S) C20 | aux/pair C20 mean/max |
|---|---|---|---|---|---|---|---|
| exact | – | 0 | 0 | 0 | – | 8.8e-5 | – |
| global | – | 0.212 | 0.485 | 0.092 | 3.8e-7 | 8.8e-5 | 810 |
| pari | plain | 123 | 745 | 139 | 1.1e-4 | 2.0e-4 | 26 / 60 |
| pari | robust | 6.9 | 41.1 | 5.96 | 2.9e-5 | **−1.1e-3 (indefinite)** | 26 / 60 |
| pari_R4 | plain | −0.39 (−0.60) | −1.45 (−1.94) | 2.69 | 5.2e-6 | 9.4e-5 | 111 / 200 |
| pari_R4 | robust | 0.64 (0.42) | 2.78 (2.30) | 0.62 (0.53) | 1.7e-6 | 7.6e-5 | 111 / 200 |
| pari_R6 | plain | 0.18 (−0.04) | 0.62 (0.14) | 0.24 (0.15) | 8.5e-7 | 8.8e-5 | 315 / 400 |
| pari_R6 | robust | 0.24 (0.03) | 0.68 (0.20) | 0.19 (0.10) | 6.0e-7 | 8.7e-5 | 315 / 400 |
| pari_R8 | robust | 0.22 (0.00) | 0.57 (0.09) | – | 4.6e-7 | 8.7e-5 | 386 / 560 |
| mi_R4 | robust | 0.47 (0.25) | 1.76 (1.27) | 0.59 (0.50) | 9.9e-7 | 8.4e-5 | 157 / 240 |
| mi_R6 | robust | 0.23 (0.02) | 0.67 (0.19) | 0.18 (0.09) | 5.3e-7 | 8.7e-5 | 333 / 420 |
| mi_R8 | robust | 0.21 (0.00) | 0.57 (0.08) | – | 4.7e-7 | 8.7e-5 | 411 / 560 |
| mi_R10 | robust | – | 0.52 (0.04) | – | 4.1e-7 | 8.8e-5 | 500 / 720 |

- **Water and HCl.** The domains cover the whole molecule from R4 on. Pure
  PARI is 7.8 / 10.1 µEh plain and 0.15 / 0.06 µEh robust.
- **The `mi` schemes.** Plain and robust agree to within 0.1 µEh here, so
  only the robust rows are listed (see `c20.log`).
- **Domain counts.** The aux/pair numbers in the table are averaged over
  every pair whose integrals are above 1e-13. `domain_size.py` counts only
  pairs closer than 6 bohr, which is geometry alone, at R6:

  | molecule | naux | aux/pair (mean / max) |
  |---|---|---|
  | C4 | 170 | 158 / 170 |
  | C10 | 410 | 216 / 280 |
  | C20 | 810 | 232 / 280 |
  | C40 | 1610 | 240 / 280 |

  **So the domain is bounded:** it stops growing after about C10. At R4 the
  maximum is 170.

## Verdict: works, but unclear whether it pays

The idea is not refuted.

- **What works.** Robust extended domains (R ≥ 6 bohr) are within 0.2 µEh of
  the global ω fit on C20 and within 0.7 µEh of the exact K. They keep −K
  semidefinite, and the per-pair domain stops growing with chain length. Pure
  PARI fails: 41 µEh robust at C20, an indefinite K, and 745 µEh plain.
- **Large constant.** The ω basis is diffuse by construction: its smoothed
  exponents are ≤ 2ω², and its raw exponents go down to 0.14. A domain that
  converges therefore spans about 6 bohr, which is 230–280 aux functions per
  pair in a 1D chain. That is 35% of C20's whole basis and 17% of C40's. In
  3D (a water box or a protein) a 6-bohr sphere holds many more atoms, so the
  crossover lies at much larger systems.
- **The error is extensive.** At fixed R, the local error against the global
  fit grows about linearly with size:
  - R6: 0.03 → 0.20 µEh from C4 to C20.
  - R4: 0.42 → 2.30 µEh.

  On top of the global basis error (0.49 µEh at C20), C40 at R6 would land
  near 1.3 µEh. A fixed per-molecule tolerance needs R to grow slowly with
  size.

**Strongest caveat:** only fixed-density energies were measured. There was no
SCF, no timings, and the largest system was a 1D chain.

## Next experiment

1. **C40 at R6/R8.** Check that the local error grows linearly, about
   0.01 µEh per CH2.
2. **A 3D system** such as a water cluster. Count the domain sizes and see
   whether the local fit is ever smaller than the global one.
3. **Choose domains by residual instead of distance.** Grow each domain until
   its fit residual ‖Rᵢ‖ in the erf metric falls below a threshold. That
   residual is exactly the robust energy error, so it gives a rigorous
   per-pair error budget.
4. **A robust-local SCF** through a custom K callback.

## Missing ferric features

- **`eri3` restricted to aux atoms and AO-atom blocks.** This prototype holds
  the full 1.56 GB C20 tensor; peak RSS was 2.44 GB.
- **A `df_mo_domain` variant that returns coefficients.** It would return the
  fit coefficients V_dd⁻¹(P|pq), or the raw (P|pq), instead of the
  domain-dressed B. B from different domains cannot be contracted together,
  and the robust form needs the raw integrals. For this reason
  `df_mo_domain` was not used.
- **A batched many-domain call.**

## Files

- `local_fit.py`: all the schemes.
- `domain_size.py`: domain counts from geometry alone.
- Logs: `c4.log`, `c20.log`, `water.log`, `hcl.log`, `sulfamethoxazole.log`,
  `domain_size.log`.
- `env.sh`: the environment settings.
- `.cache/`: water, HCl and sulfamethoxazole densities.
