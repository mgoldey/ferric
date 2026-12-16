# Stochastic correction to a cheap long-range exchange fit (control variate)

wB97X/def2-SVP, ω = 0.3, c_LR = 1, linear alkanes C4H10 (14 atoms, nocc 17,
nao 106) and C20H42 (62 atoms, nocc 81, nao 490). The long-range (erf) exchange is
density-fitted with def2-universal-jkfit ("full") or a copy trimmed to exponents
≤ 1 (`c1`), ≤ 0.6 (`c06`), ≤ 0.45, ≤ 0.3 (`c03`), ≤ 0.1 (`c01`), built with
`../pao_df/lr_aux.py:trimmed`. Measured 2026-12-16, one thread, shared box.

## Idea

E_LR ≈ E_cheap + (E_fine − E_cheap), with E_cheap a deterministic cheap fit and the
bracket estimated with random vectors. E_LR = −¼ tr(D K(D)) = −Σ_ij (ij|ij).

## Estimators (`energy.py`, `kmat.py`)

All are unbiased for the fine fit. One "vector" costs ≈ naux·n² multiply-adds
contracted from AO three-index integrals (P|mn) (b^P_m = Σ_n (P|mn) z_n), the same
as ONE occupied orbital of the deterministic fit, which costs naux·n²·nocc for the
energy and ≈ 2·naux·n²·nocc for K. So a stochastic scheme pays off only with fewer
vectors than nocc × (naux saved)/(naux used per vector).

- `orb1`: z = C η, η Rademacher over occupied orbitals; X = −Σ_P,i (B^P_iz)².
  K-matrix form: K ≈ (2/Ns) Σ_s Σ_P b^P b^Pᵀ.
- `orb2`: two independent vectors, X = −Σ_P (B^P_zz')² (Neuhauser/Baer/Rabani style).
- `sri`: stochastic RI, Rademacher over the aux index.
- `probeK`: `orb1` on Boys orbitals split into K colour classes by position along the
  chain, random signs inside a class (randomized probing); K vectors per draw.
- `X fine-cheap`: control variate, E_cheap + X_fine(η) − X_cheap(η), same η.

B^P_ij is formed once only to MEASURE variances quickly (validation shortcut); each
variance was checked against 8-draw repeated trials (the columns agree to ~10%).
Fixed seeds throughout.

## Results

Deterministic fit errors (µEh, vs exact erf exchange; reproduces `../pao_df`):

| | full | c1 | c06 | c045 | c03 | c01 |
|---|---|---|---|---|---|---|
| C4 naux / err | 480 / 0.000 | 246 / 0.17 | 182 / 9.3 | 178 / 26 | 82 / 1345 | 22 / 1.1e5 |
| C20 naux / err | 2256 / 0.001 | 1158 / 0.26 | 838 / 14 | 818 / 38 | 402 / 2103 | 102 / 5.5e5 |

### Energy: σ₁ = standard error with ONE vector (µEh); Ns for a given error = (σ₁/target)²

| estimator (orbitals) | C4 σ₁ | C20 σ₁ | C20 vectors for 10 µEh | for 1 µEh |
|---|---|---|---|---|
| `orb1` no CV (canonical) | 7 176 | 16 797 | 2.8e6 | 2.8e8 |
| `orb1` no CV (Boys) | 72 815 | 159 863 | 2.6e8 | 2.6e10 |
| `orb2` no CV | 5.4e6 | 1.5e7 | 4.6e12 | – |
| `sri` no CV | 4.2e6 | 1.4e7 | 2.0e12 | – |
| `orb1` full−c03 (canonical) | 66 | 113 | 128 | 12 780 |
| `orb1` full−c03 (Boys) | 115 | 96 | 92 | 9 219 |
| `probe8` full−c03 (Boys, 8 vec/draw) | 37 | 26 | 53 | 5 341 |
| `probe16` full−c03 (Boys) | – | 15 | 37 | 3 733 |
| `orb1` full−c06 (Boys) | 1.32 | 1.18 | 1 | 1.4 |
| `probe4` full−c06 (Boys, 4 vec/draw) | 0.33 | 0.33 | 4 | 4 |
| `orb1` c1−c06 / c1−c03 | same as full−… to 2% | | | |

Per atom (σ₁/atoms, CV full−c03, Boys): C4 8.2, C20 1.5 µEh/atom. The CV residual's
σ₁ does NOT grow from C4 to C20 (115 → 96), and neither does the K noise below,
because the trimmed fit's error is concentrated at the chain ends (deterministic c03
error = 2·625 µEh per CH3 end + 47 per CH2, solved from the two sizes). Without the
CV, σ₁ grows ~√N (canonical 7.2 → 16.8 mEh). Two chain lengths only, one topology.

### Cost at C20, energy, in units of naux·n² (deterministic c1 = 1158·81 = 93 798)

| scheme | error | cost | / c1 |
|---|---|---|---|
| c1 deterministic | 0.26 µEh | 93 798 | 1.00 |
| c06 det + 1–2 vectors (fine c1) | ~1.2 µEh σ + 0.26 bias | 70 600 | 0.75 |
| c03 det + 92 vectors | 10 µEh σ | 176 300 | 1.88 |
| c03 det + 9 216 vectors | 1 µEh σ | 1.4e7 | 154 |

Break-even vector counts: c03 → 39 vectors, c06 → 13 vectors at C20 (8.5 and 2.5 at C4).

### K matrix (`kmat.py`, part A): noise in the occupied–virtual Fock block

|dF_ai|_F with F = −½ K, mean of 6–8 trials (deterministic cheap-fit error in brackets):

| | Ns | C4 raw | C4 CV full−c03 [1.7e-4] | C20 raw | C20 CV full−c03 [1.6e-4] | C20 CV full−c06 [2.7e-6] |
|---|---|---|---|---|---|---|
| | 1 | 0.33 | 4.3e-4 | 0.94 | 4.3e-4 | 4.7e-6 |
| | 4 | 0.17 | 2.1e-4 | 0.48 | 2.2e-4 | 2.5e-6 |
| | 16 | 0.088 | 1.1e-4 | 0.24 | 1.1e-4 | 1.3e-6 |

Raw stochastic K is useless (Fock noise 0.2–0.9 Eh). With the CV the noise floor is
above the bias it corrects until Ns ≈ 10, and stays at 1e-4 (c03) or 1e-6 (c06):
an SCF with it cannot converge an orbital gradient below that. Frozen-SCF test
(part B, C4: F = F_other − ½K(D), DIIS, fresh vectors every iteration) is stable
(no divergence) but the stochastic vectors buy nothing: the density error only
enters the energy at SECOND order.

### What actually works: crude-fit SCF + one fine LR energy (`onepass.py`, real SCF)

Real `run_dft` with `df_k_aux` = cheap trim, then E += E_LR,fine[D] − E_LR,cheap[D]
evaluated once at the converged density (deterministic control variate, Ns → nocc):

| system | fine | cheap | SCF error | after one correction | iterations | SCF wall (1 thread) |
|---|---|---|---|---|---|---|
| C4 | full | c06 (182) | 9.34 µEh | 0.0001 µEh | 10 / 10 | 14 s / 16 s |
| C4 | full | c03 (82) | 1345 µEh | 0.046 µEh | 10 / 10 | 14 s / 16 s |
| C4 | full | c01 (22) | 0.108 Eh | 108 µEh | 10 / 10 | 12 s / 16 s |
| C20 | c1 | c06 (838) | 13.7 µEh | −0.002 µEh | 10 / 10 | 388 s / 425 s |
| C20 | c1 | c03 (402) | 2103 µEh | 0.035 µEh | 10 / 10 | 306 s / 425 s |

The correction itself took 10 s at C20 (Python, streamed `df_mo`), one energy-only
evaluation ≈ half of one fine K build. LR-fit work over a 10-iteration SCF, in K-build
units: c03 SCF + one full energy = 0.44× of a c1 SCF, 0.23× of a full-basis SCF.

## Verdict

**Stochastic control variate: refuted as a speedup** at these sizes. Good news: with
the CV the variance does not grow C4 → C20, so it is not a scaling dead end. Bad
news: the prefactor. A cheap model crude enough to save real work (c03, 18% of the
aux functions) leaves a residual with σ₁ ≈ 100 µEh per vector, i.e. ~100 vectors
for 10 µEh and ~10⁴ for 1 µEh, against a break-even of 39 at C20. A cheap model good
enough for 1–2 vectors (c06, 37%) saves ≤ 25% of one energy evaluation over c1. Raw
stochastic exchange (orb1/orb2/sRI) is 4–12 orders of magnitude off. In an SCF the
stochastic K adds noise ≥ the bias it removes for Ns < 10 and is not needed at all.

**The deterministic limit of the same control variate is the real result:** converge
the SCF with the exponent ≤ 0.3 trim (1.3–2.1 mEh off) and add ONE fine LR energy at
the end: 0.035–0.046 µEh, 10 iterations unchanged, 28% less whole-SCF wall time at C20
than the c1 SCF in this (single-thread, shared-box) setting; one run each, so the
wall-time ratio is indicative only. The density error is variational
(second order), so the fit only needs to be accurate once.

Strongest caveat: gradients. The corrected energy is not variational in the cheap
SCF, so forces need a Z-vector (CPKS) solve with the fine-minus-cheap K, or a
Lagrangian; untested. Also only linear alkanes, two sizes, one basis.

Not tested: 3D/compact systems (where σ₁ would grow with N), larger orbital bases,
correlated sampling across SCF iterations, stochastic SR exchange, timing of a
stochastic kernel in Rust (all costs here are multiply-add counts, and an
integral-DIRECT stochastic contraction would pay the full (P|mn) integral cost per
batch of vectors, which may dominate).

## Next experiment

`onepass.py` for C40 / a 3D cluster (water box) with c03 or c01+l-restricted trims,
plus the energy gradient: does the Z-vector for the fine−cheap correction cost less
than running the fine fit in the SCF? If yes, ferric needs a `df_k_aux_final` (fit
used for the final energy only) option in `run_dft`.

## Files

- `setup.py`: caches F, orbitals, exact K, B^P_mi per fit (`$LRS_CACHE`, default scratchpad).
- `energy.py`: energy estimators (`--n 4|20 --basis can|loc --raw`); `res_C*_*.json`.
- `kmat.py`: K-matrix noise (part a) and frozen SCF with stochastic K (part b); `kmatA_*.log`.
- `onepass.py`: real SCF with a crude LR fit + one fine LR energy; `onepass_C20.log`.

No ferric feature was missing. `df_mo(aux, eye, C)` on the full aux basis at C20 needed
> 7 GB (OOM-killed); `df_mo_batches(..., max_gb=1)` did it in 66 s.
