# How far does the density matrix reach, and does a change of basis shorten it?

Question: the AO-direct long-range exchange contraction `K_μν = Σ_λσ D_λσ (μλ|νσ)` has its range set
by `D` (`pari_lr`: |D| ≈ 1e-2 at 14 bohr in def2-SVP alkanes; a geometric cut at 8 bohr cost 900 µEh
at C8). Would `D` be shorter-ranged, or saturate, in an orthogonalised or localised representation,
so that long-range exchange gets cheaper?

## Verdict

**No. Nothing here makes the long-range exchange contraction cheaper.** Orthogonalised bases shorten
the range of `D` by 20–55 % at equal accuracy, but the transformed basis functions are 6–8× wider than AOs, and that
costs more than the shorter `D` saves.

1. **AO `D` already saturates.** The reach of |D| > t is the same at C32 and C64: 37 bohr at 1e-4 and
   61 bohr at 1e-6, in a 76 and a 152 bohr chain. Elements per row above 1e-6 grow 397 → 453 (+14 %)
   for twice the atoms. Only at 1e-8 does AO `D` still creep (75 → 87 bohr, 570 → 726 per row). So
   "does not saturate" is a statement about molecules shorter than about 2R(t), and R(1e-6) = 61 bohr is
   nearly as long as C32. The cost is the size of the saturated range, not the lack of one. The one place a representation
   saturates where AO `D` does not is 1e-8: the Löwdin and Löwdin-basis-LMO reaches are flat (64 and 62
   bohr, C32 → C64) while AO `D` goes 75 → 87. That is a threshold two to three decades below what the
   energy needs (the equal-error thresholds below are 3e-6 for AO and 3e-5 for Löwdin).
2. **No representation changes the decay law, only its offset.** All of them decay about
   exponentially: 12–13 bohr per decade for AO `D`, 9–11 for Löwdin, Cholesky and the Löwdin-basis
   LMO coefficients (4.1 vs 5.4 bohr per e-fold). At equal energy error (|dE_LR| ≤ 0.05 µEh per heavy
   atom, C64) the reach is 59 bohr for AO `D`, 31 for Löwdin, 38 for Cholesky, 47 for AO-basis LMO
   coefficients and 26 for Löwdin-basis LMO coefficients, and the kept elements per row are 384, 285,
   346, 367 and 255. The gain in element count is 4–34 %, not a change in scaling.
3. **The catch is bigger than the gain.** At amplitude 1e-6 an AO is 5.9 bohr wide (mean, sampled on a
   grid). A Löwdin function is 37 bohr wide at C32 and C64 (31 at C16), a Cholesky function 47 at C64,
   an AO-basis LMO 31. A pair of whitened functions is therefore "significant" for 1137 (Löwdin) or 1266
   (Cholesky) partners at C64 against 224 for AOs. A work model that counts, per kept `D` element, the
   significant pairs on each side gives **3.3× (C16), 9× (C32), 19× (C64) the AO cost for Löwdin and
   3.3×, 9×, 28× for Cholesky**. The simpler range sum, `D` reach + 2 × function extent, is 71 bohr for
   AOs and 106 (Löwdin), 132 (Cholesky) and 110 (LMO) at C64. Neither measure favours the whitened route.
4. **The truncated `D` is not sparse back in the AO basis.** Dropping elements below 1e-5…1e-4 in the
   Löwdin or Cholesky basis and transforming back gives an AO matrix with *more* elements above 1e-6
   (530–630 per row at C64 vs 453) and a longer reach (71–80 bohr vs 61). The shorter range can only
   be used with integrals over the whitened functions, which is the catch in point 3.
5. **The localised-orbital route is worse, not better.** At the same accuracy a Boys LMO still has
   ~370 AO coefficients above 1e-5 (reach 47 bohr from its centroid), because the tail is controlled by
   the same slow decay. The LMO form `K = Σ_i Σ_{λσ ∈ dom(i)} C_λi C_σi (μλ|νσ)` revisits each (λσ)
   pair once per LMO that contains it; the work model gives 65× the AO cost at C64. The Löwdin-basis
   LMO coefficients are the most compact object found (26 bohr, 255 per row) but are again Löwdin
   functions, with their width.
6. **The Cholesky basis is not more local than Löwdin here.** I went in expecting it to be (the
   whitening work in `pao_df` called Löwdin non-local in aug-cc-pVDZ; its follow-up measured the
   Cholesky L^-1 as non-local too, 6–7 at 18–21 Å). In def2-SVP |L^-T| is 2–18× larger than |S^-1/2|
   beyond 4 bohr (0.16 vs 0.03 at 24–28 bohr, 1.0e-3 vs 5.5e-5 at 52–56 bohr), its functions are
   wider (47 vs 37 bohr at C64), and it depends on the atom order (C16, 1e-4: 1.5 µEh along the
   chain axis, 12.3 µEh in file order).

What this does not rule out: a *different* object than a global orthogonalisation, such as the
distance-based domains already tried (`lr_local_k`, `pari_lr`), a regularised whitening (S+τ)^-1/2, which `pao_df` found local but with a
τ/λ_min error amplification (not re-measured here), or an LMO basis with integrals screened per orbital
pair. This note only shows that changing basis does not move the long-range
`D` range for free.

## Setup

- Densities: converged **RHF**/def2-SVP total AO densities, ferric `run_rhf(eri="direct",
  k_builder="link")`, `density_conv=1e-6` (so noise ~1e-7 in elements), `tr(DS)` = N checked.
  Alkanes C16/C32/C64 from `testdata/molecules/alkane_*.xyz` (extended chains, 76 bohr for C32);
  water clusters of 16 and 32 molecules from the `lr_local_k` lattice (liquid density, random
  orientations; geometries copied to `geom/`); cc-pVDZ for C16 only.
- Representations of the same `D` (`dm_decay.py`):
  `ao` D; `lowdin` S^½ D S^½; `chol` Lᵀ D L with S = L Lᵀ, AOs ordered atom by atom along the
  principal axis (alkanes) or a Morton curve (water); `lmo` the Boys-localised occupied coefficients
  C (`D = 2 C Cᵀ`, ferric `boys_localize`, centroids from dipole integrals); `lmo_orth` S^½ C.
- Distances: atom–atom for the first three; atom to LMO centroid for the LMO matrices.
- Error: drop elements with |P| < t in the representation, transform back, symmetrise, and take
  `dE = E_LR[D'] − E_LR[D]` with `E_LR = −¼ tr(D K[D])`, `K` = exact erf (ω = 0.3) exchange from
  `AoIntegrals.link_k(..., operator="erf", screening="csb")`. With `ΔD = D' − D`:
  `dE = −¼ (2 tr(ΔD K[D]) + tr(ΔD K[ΔD]))`. One build of `K[D]` serves every threshold; the second-order
  term is one LinK build of the small matrix ΔD (`thresh` 1e-10) and is only built at some thresholds
  (starred entries are first-order only). The decomposition was checked against a full rebuild of
  `K[D']` for every case at C16 (at the five build thresholds, agreement ≤ 3e-4 µEh over the 27 entries above 1e-3 µEh in `results/alkane_16_def2-svp.json`).
- Function extent: for each transformed function `f_k = Σ_μ φ_μ T_μk` (or an LMO), the largest
  distance from its centre (the atom of the originating AO, or the centroid) of a grid point where
  |f_k| > ε, using `eval_ao_on_points` on a 0.7 bohr grid (0.9 at C64) with a 12 bohr margin. That is
  a lower bound on the true extent; a union-of-terms upper bound (each AO term `|T_μk| |φ_μ|` kept
  separately, cancellation ignored) is in the extents table and is 1–41 % larger.
- Work model: a pair of functions (k, l) is significant if `|c_k − c_l| ≤ e_k + e_l` (extents at
  1e-6); `n_k` = significant partners of k. Work(t) = Σ over kept elements (l,s) of `n_l n_s`. The LMO
  route uses Σ_i (Σ_{λ ∈ dom(i)} n_λ)². This is a ratio estimate, not a quartet count.

## Results

### 1. Max |element| against distance (1-bohr bins, shown in 4-bohr windows)

C64, def2-SVP (the C16 and C32 tables have the same first 40 bohr; `results/tables.md` has all
molecules). Only the distance range containing elements is shown:

| d (bohr) | AO D | Lowdin | Cholesky (axis) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|
| 0-4 | 2.1e+00 | 2.0e+00 | 2.0e+00 | 1.0e+00 | 9.9e-01 |
| 4-8 | 1.2e-01 | 1.1e-01 | 3.3e-01 | 9.2e-02 | 3.0e-02 |
| 8-12 | 4.9e-02 | 1.8e-02 | 2.5e-02 | 4.6e-02 | 8.7e-03 |
| 12-16 | 1.3e-02 | 5.1e-03 | 5.8e-03 | 1.1e-02 | 2.2e-03 |
| 16-20 | 5.4e-03 | 2.2e-03 | 2.5e-03 | 5.3e-03 | 5.0e-04 |
| 20-24 | 2.2e-03 | 7.2e-04 | 6.8e-04 | 1.9e-03 | 2.1e-04 |
| 24-28 | 9.7e-04 | 1.8e-04 | 1.9e-04 | 9.5e-04 | 7.8e-05 |
| 28-32 | 8.5e-04 | 9.2e-05 | 9.7e-05 | 6.9e-04 | 2.4e-05 |
| 32-36 | 3.9e-04 | 2.7e-05 | 3.4e-05 | 1.9e-04 | 6.2e-06 |
| 36-40 | 1.1e-04 | 8.2e-06 | 1.5e-05 | 1.0e-04 | 2.3e-06 |
| 40-44 | 6.9e-05 | 4.6e-06 | 5.9e-06 | 5.9e-05 | 9.0e-07 |
| 44-48 | 4.7e-05 | 1.6e-06 | 1.9e-06 | 1.7e-05 | 3.1e-07 |
| 48-52 | 9.4e-06 | 4.6e-07 | 8.2e-07 | 8.4e-06 | 1.8e-07 |
| 52-56 | 8.9e-06 | 1.5e-07 | 2.7e-07 | 5.2e-06 | 7.1e-08 |
| 56-60 | 6.9e-06 | 4.8e-08 | 1.4e-07 | 2.1e-06 | 2.1e-08 |
| 60-64 | 1.6e-06 | 2.1e-08 | 7.1e-08 | 7.1e-07 | 1.3e-08 |

Water, 32 molecules, 2-bohr windows (the cluster is 23 bohr across):

| d (bohr) | AO D | Lowdin | Cholesky (morton) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|
| 0-2 | 2.1e+00 | 2.0e+00 | 2.0e+00 | 1.0e+00 | 9.9e-01 |
| 2-4 | 6.4e-02 | 1.2e-01 | 3.5e-01 | 9.9e-02 | 1.6e-01 |
| 4-6 | 1.4e-01 | 1.6e-01 | 4.8e-01 | 8.0e-02 | 9.1e-02 |
| 6-8 | 3.5e-02 | 3.9e-02 | 1.6e-01 | 5.3e-02 | 4.3e-02 |
| 8-10 | 2.3e-02 | 1.3e-02 | 1.2e-01 | 2.2e-02 | 7.8e-03 |
| 10-12 | 9.4e-03 | 7.0e-03 | 5.2e-02 | 9.4e-03 | 2.7e-03 |
| 12-14 | 5.4e-03 | 1.7e-03 | 2.1e-02 | 5.0e-03 | 1.1e-03 |
| 14-16 | 2.6e-03 | 4.0e-04 | 1.3e-02 | 3.0e-03 | 2.9e-04 |
| 16-18 | 1.4e-03 | 5.9e-04 | 2.1e-03 | 1.4e-03 | 1.2e-04 |
| 18-20 | 4.6e-04 | 1.6e-04 | 1.1e-03 | 4.8e-04 | 6.4e-05 |
| 20-22 | 1.5e-04 | 4.3e-05 | 1.7e-04 | 1.2e-04 | 2.0e-05 |
| 22-24 | 2.4e-05 | 3.7e-06 | 1.4e-05 | 2.0e-05 | 1.9e-06 |

The locality of the transforms themselves (max |T| per distance window, `backtransform.py`):

alkane_32: max |T| per 4-bohr atom-atom distance window

| d (bohr) | lowdin S^-1/2 | cholesky L^-T | S itself |
|---|---|---|---|
| 0-4 | 1.7e+01 | 9.5e+00 | 1.0e+00 |
| 4-8 | 2.6e+00 | 7.5e+00 | 4.5e-01 |
| 8-12 | 5.9e-01 | 2.8e+00 | 1.8e-02 |
| 12-16 | 6.9e-01 | 1.6e+00 | 1.6e-04 |
| 16-20 | 3.4e-01 | 8.9e-01 | 1.4e-07 |
| 20-24 | 4.7e-02 | 4.6e-01 | 4.2e-12 |
| 24-28 | 3.1e-02 | 1.6e-01 | 8.2e-18 |
| 28-32 | 2.5e-02 | 1.0e-01 | 7.2e-22 |
| 32-36 | 1.1e-02 | 4.6e-02 | 1.7e-28 |
| 36-40 | 1.3e-03 | 2.3e-02 | 3.9e-37 |
| 40-44 | 1.8e-03 | 1.4e-02 | 1.4e-43 |
| 44-48 | 1.2e-03 | 5.7e-03 | 2.2e-52 |
| 48-52 | 3.8e-04 | 2.6e-03 | 5.8e-64 |
| 52-56 | 5.3e-05 | 1.0e-03 | 1.0e-76 |
| 56-60 | 8.5e-05 | 5.6e-04 | 2.8e-85 |
| 60-64 | 4.3e-05 | 2.9e-04 | 5.7e-98 |
| 64-68 | 7.6e-06 | 1.3e-04 | 1.2e-113 |
| 68-72 | 6.5e-06 | 9.9e-05 | 1.3e-124 |
| 72-76 | 1.9e-06 | 1.7e-05 | 1.8e-139 |
| 76-80 | 7.9e-09 | 1.2e-06 | 3.6e-155 |

alkane_32: AO elements of the back-transformed truncated D' (per row above 1e-6 / 1e-8, reach bohr)

| D | per row 1e-6 | reach 1e-6 | per row 1e-8 | reach 1e-8 |
|---|---|---|---|---|
| AO D | 397 | 61 | 570 | 75 |
| lowdin t=1e-05 | 457 | 68 | 602 | 75 |
| lowdin t=3e-05 | 464 | 64 | 607 | 76 |
| lowdin t=0.0001 | 460 | 71 | 610 | 75 |
| chol t=1e-05 | 496 | 73 | 706 | 76 |
| chol t=3e-05 | 512 | 71 | 707 | 76 |
| chol t=0.0001 | 535 | 71 | 717 | 76 |

alkane_64: max |T| per 4-bohr atom-atom distance window

| d (bohr) | lowdin S^-1/2 | cholesky L^-T | S itself |
|---|---|---|---|
| 0-4 | 1.7e+01 | 9.5e+00 | 1.0e+00 |
| 4-8 | 2.6e+00 | 7.5e+00 | 4.5e-01 |
| 8-12 | 5.9e-01 | 2.8e+00 | 1.8e-02 |
| 12-16 | 6.9e-01 | 1.6e+00 | 1.6e-04 |
| 16-20 | 3.4e-01 | 8.9e-01 | 1.4e-07 |
| 20-24 | 4.7e-02 | 4.6e-01 | 4.2e-12 |
| 24-28 | 3.1e-02 | 1.6e-01 | 8.2e-18 |
| 28-32 | 2.5e-02 | 1.0e-01 | 7.2e-22 |
| 32-36 | 1.1e-02 | 4.6e-02 | 1.7e-28 |
| 36-40 | 1.3e-03 | 2.3e-02 | 3.9e-37 |
| 40-44 | 1.8e-03 | 1.4e-02 | 1.4e-43 |
| 44-48 | 1.2e-03 | 5.7e-03 | 2.2e-52 |
| 48-52 | 3.8e-04 | 2.6e-03 | 5.8e-64 |
| 52-56 | 5.5e-05 | 1.1e-03 | 1.0e-76 |
| 56-60 | 9.4e-05 | 5.6e-04 | 2.8e-85 |
| 60-64 | 5.5e-05 | 2.9e-04 | 5.7e-98 |
| 64-68 | 1.2e-05 | 1.4e-04 | 1.2e-113 |
| 68-72 | 7.3e-06 | 1.1e-04 | 1.3e-124 |
| 72-76 | 4.8e-06 | 3.1e-05 | 1.8e-139 |
| 76-80 | 2.5e-06 | 1.4e-05 | 4.3e-158 |
| 80-84 | 1.6e-06 | 1.5e-05 | 2.0e-170 |
| 84-88 | 3.4e-07 | 5.1e-06 | 3.7e-188 |
| 88-92 | 2.5e-07 | 1.8e-06 | 1.0e-209 |
| 92-96 | 1.0e-07 | 7.6e-07 | 1.9e-232 |
| 96-100 | 5.7e-08 | 7.8e-07 | 6.1e-248 |
| 100-104 | 2.1e-08 | 2.2e-07 | 7.8e-269 |
| 104-108 | 1.3e-08 | 9.5e-08 | 1.7e-294 |
| 108-112 | 1.1e-08 | 7.6e-08 | 2.3e-311 |
| 112-116 | 1.9e-09 | 3.9e-08 | 0.0e+00 |
| 116-120 | 8.8e-10 | 9.4e-09 | 0.0e+00 |
| 120-124 | 1.2e-09 | 8.7e-09 | 0.0e+00 |
| 124-128 | 4.5e-10 | 4.6e-09 | 0.0e+00 |
| 128-132 | 9.4e-11 | 1.8e-09 | 0.0e+00 |
| 132-136 | 5.0e-11 | 5.4e-10 | 0.0e+00 |
| 136-140 | 5.2e-11 | 4.4e-10 | 0.0e+00 |
| 140-144 | 1.4e-11 | 2.3e-10 | 0.0e+00 |
| 144-148 | 3.4e-12 | 6.3e-11 | 0.0e+00 |
| 148-152 | 3.0e-12 | 2.9e-11 | 0.0e+00 |

alkane_64: AO elements of the back-transformed truncated D' (per row above 1e-6 / 1e-8, reach bohr)

| D | per row 1e-6 | reach 1e-6 | per row 1e-8 | reach 1e-8 |
|---|---|---|---|---|
| AO D | 453 | 61 | 726 | 87 |
| lowdin t=1e-05 | 530 | 71 | 786 | 97 |
| lowdin t=3e-05 | 540 | 75 | 800 | 94 |
| lowdin t=0.0001 | 537 | 80 | 810 | 101 |
| chol t=1e-05 | 585 | 80 | 943 | 101 |
| chol t=3e-05 | 600 | 80 | 940 | 104 |
| chol t=0.0001 | 628 | 80 | 962 | 106 |

water_32: max |T| per 4-bohr atom-atom distance window

| d (bohr) | lowdin S^-1/2 | cholesky L^-T | S itself |
|---|---|---|---|
| 0-4 | 4.2e+00 | 3.3e+00 | 1.0e+00 |
| 4-8 | 9.9e-01 | 2.0e+00 | 3.8e-01 |
| 8-12 | 2.3e-01 | 5.4e-01 | 2.0e-02 |
| 12-16 | 4.5e-02 | 1.2e-01 | 1.5e-04 |
| 16-20 | 2.0e-02 | 3.5e-02 | 1.6e-07 |
| 20-24 | 1.1e-03 | 4.6e-03 | 2.4e-11 |

water_32: AO elements of the back-transformed truncated D' (per row above 1e-6 / 1e-8, reach bohr)

| D | per row 1e-6 | reach 1e-6 | per row 1e-8 | reach 1e-8 |
|---|---|---|---|---|
| AO D | 641 | 23 | 764 | 23 |
| lowdin t=1e-05 | 696 | 23 | 767 | 23 |
| lowdin t=3e-05 | 704 | 23 | 767 | 23 |
| lowdin t=0.0001 | 709 | 23 | 767 | 23 |
| chol t=1e-05 | 714 | 23 | 767 | 23 |
| chol t=3e-05 | 731 | 23 | 768 | 23 |
| chol t=0.0001 | 740 | 23 | 768 | 23 |

### 2. Counts above 1e-4, 1e-6, 1e-8

Mean elements per row (per orbital for the LMO columns), max per row in brackets, then the
reach in bohr (largest distance of an element above the threshold):

Elements above 1e-04: mean per row (max per row), reach in bohr

| system | nao | AO D | Lowdin | Cholesky (axis) | Cholesky (input order) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|---|---|
| alkane_16 | 394 | 148 (298), 35 | 194 (300), 26 | 194 (321), 26 | 195 (299), 35 | 178 (264), 34 | 184 (274), 22 |
| alkane_32 | 778 | 169 (398), 37 | 217 (337), 26 | 218 (350), 26 | - | 202 (297), 36 | 202 (282), 22 |
| alkane_64 | 1546 | 179 (397), 37 | 229 (337), 26 | 231 (350), 26 | - | 213 (298), 36 | 211 (282), 22 |

Elements above 1e-06: mean per row (max per row), reach in bohr

| system | nao | AO D | Lowdin | Cholesky (axis) | Cholesky (input order) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|---|---|
| alkane_16 | 394 | 292 (391), 39 | 311 (392), 39 | 311 (394), 39 | 317 (393), 39 | 330 (388), 38 | 312 (386), 38 |
| alkane_32 | 778 | 397 (633), 61 | 411 (638), 45 | 418 (675), 47 | - | 458 (622), 59 | 394 (566), 39 |
| alkane_64 | 1546 | 453 (802), 61 | 460 (643), 45 | 472 (682), 47 | - | 525 (657), 59 | 434 (570), 39 |

Elements above 1e-08: mean per row (max per row), reach in bohr

| system | nao | AO D | Lowdin | Cholesky (axis) | Cholesky (input order) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|---|---|
| alkane_16 | 394 | 334 (394), 39 | 337 (394), 39 | 336 (394), 39 | 337 (394), 39 | 360 (394), 38 | 359 (394), 38 |
| alkane_32 | 778 | 570 (775), 75 | 568 (770), 64 | 579 (776), 71 | - | 639 (769), 74 | 587 (758), 62 |
| alkane_64 | 1546 | 726 (1182), 87 | 700 (992), 64 | 725 (1072), 68 | - | 828 (1101), 84 | 711 (912), 62 |

Elements above 1e-04: mean per row (max per row), reach in bohr

| system | nao | AO D | Lowdin | Cholesky (axis) | Cholesky (morton) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|---|---|
| water_16 | 384 | 153 (302), 19 | 164 (301), 18 | 214 (348), 18 | 207 (354), 18 | 162 (280), 18 | 146 (270), 17 |
| water_32 | 768 | 218 (540), 22 | 212 (501), 18 | - | 312 (640), 20 | 227 (420), 21 | 185 (366), 17 |

Elements above 1e-06: mean per row (max per row), reach in bohr

| system | nao | AO D | Lowdin | Cholesky (axis) | Cholesky (morton) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|---|---|
| water_16 | 384 | 350 (384), 19 | 358 (384), 19 | 372 (384), 19 | 371 (384), 19 | 364 (383), 20 | 351 (384), 20 |
| water_32 | 768 | 641 (766), 23 | 652 (764), 23 | - | 710 (767), 23 | 669 (765), 22 | 626 (755), 22 |

Elements above 1e-08: mean per row (max per row), reach in bohr

| system | nao | AO D | Lowdin | Cholesky (axis) | Cholesky (morton) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|---|---|
| water_16 | 384 | 383 (384), 19 | 384 (384), 19 | 384 (384), 19 | 384 (384), 19 | 384 (384), 20 | 384 (384), 20 |
| water_32 | 768 | 764 (768), 23 | 765 (768), 23 | - | 767 (768), 23 | 766 (768), 22 | 764 (768), 22 |

Growth of the count above 1e-6 per row:

| rep | alkane_16 | alkane_32 | alkane_64 | last/first | per-atom-count ratio |
|---|---|---|---|---|---|
| AO D | 292 | 397 | 453 | 1.55 | 0.40 |
| Lowdin | 311 | 411 | 460 | 1.48 | 0.38 |
| Cholesky (axis) | 311 | 418 | 472 | 1.52 | 0.39 |
| LMO C (AO coef.) | 330 | 458 | 525 | 1.59 | 0.41 |
| LMO S^1/2 C | 312 | 394 | 434 | 1.39 | 0.36 |

| rep | water_16 | water_32 | last/first | per-atom-count ratio |
|---|---|---|---|---|
| AO D | 350 | 641 | 1.83 | 0.92 |
| Lowdin | 358 | 652 | 1.82 | 0.91 |
| Cholesky (morton) | 371 | 710 | 1.92 | 0.96 |
| LMO C (AO coef.) | 364 | 669 | 1.84 | 0.92 |
| LMO S^1/2 C | 351 | 626 | 1.78 | 0.89 |

Reach against molecule length (bohr):

| rep | alkane_16 1e-04 | alkane_32 1e-04 | alkane_64 1e-04 | alkane_16 1e-06 | alkane_32 1e-06 | alkane_64 1e-06 | alkane_16 1e-08 | alkane_32 1e-08 | alkane_64 1e-08 |
|---|---|---|---|---|---|---|---|---|---|
| AO D | 35 | 37 | 37 | 39 | 61 | 61 | 39 | 75 | 87 |
| Lowdin | 26 | 26 | 26 | 39 | 45 | 45 | 39 | 64 | 64 |
| Cholesky (axis) | 26 | 26 | 26 | 39 | 47 | 47 | 39 | 71 | 68 |
| LMO C (AO coef.) | 34 | 36 | 36 | 38 | 59 | 59 | 38 | 74 | 84 |
| LMO S^1/2 C | 22 | 22 | 22 | 38 | 39 | 39 | 38 | 62 | 62 |
| (molecule length) | 39 | 76 | 152 | 39 | 76 | 152 | 39 | 76 | 152 |

| rep | water_16 1e-04 | water_32 1e-04 | water_16 1e-06 | water_32 1e-06 | water_16 1e-08 | water_32 1e-08 |
|---|---|---|---|---|---|---|
| AO D | 19 | 22 | 19 | 23 | 19 | 23 |
| Lowdin | 18 | 18 | 19 | 23 | 19 | 23 |
| Cholesky (morton) | 18 | 20 | 19 | 23 | 19 | 23 |
| LMO C (AO coef.) | 18 | 21 | 20 | 22 | 20 | 22 |
| LMO S^1/2 C | 17 | 17 | 20 | 22 | 20 | 22 |
| (molecule length) | 19 | 23 | 19 | 23 | 19 | 23 |

Read across the alkane rows: every column grows by 1.4–1.6× from C16 to C64 while the atom count
grows 3.9×, and from C32 to C64 by 1.1–1.15×. The C16 → C32 growth is mostly the molecule
outgrowing the range. The water rows grow almost linearly with size (per-atom-count ratio ≈ 0.9)
because the 23 bohr cluster is smaller than every reach: saturation in 3D is **not** tested here.

### 3. Truncation error in the exact LR exchange energy

dE_LR (µEh) when elements below t are dropped; the fraction of elements kept is in brackets; `*` =
first-order term only.

C64 (RHF/def2-SVP):

alkane_64 (64 heavy atoms, E_LR = -80.045190 Eh): dE_LR in uEh (kept fraction of elements)

| t | AO D | Lowdin | Cholesky (axis) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|
| 1e-03 | -2.1e+04* (0.05) | +2.66e+03* (0.08) | +2.48e+03* (0.08) | +9.1e+03* (0.07) | +2.77e+03* (0.08) |
| 3e-04 | +4.28e+03* (0.08) | +79.2* (0.11) | +115* (0.12) | +646* (0.10) | +321* (0.11) |
| 1e-04 | +271 (0.12) | +11.1 (0.15) | +4.38 (0.15) | +144 (0.14) | +11.9 (0.14) |
| 3e-05 | -95.3* (0.15) | +2.07* (0.18) | +3.6* (0.19) | +6.29* (0.19) | +2.92* (0.16) |
| 1e-05 | -25.4 (0.20) | -0.0242 (0.22) | +0.38 (0.22) | -1.14 (0.24) | +0.137 (0.20) |
| 3e-06 | -0.227* (0.25) | +0.00872 (0.26) | +0.0603* (0.27) | -0.016* (0.29) | +0.0165* (0.24) |
| 1e-06 | -0.0137* (0.29) | -0.00151 (0.30) | +0.00278 (0.31) | -0.00559 (0.34) | +0.00448 (0.28) |
| 1e-07 | -0.000543 (0.38) | +0.000129 (0.38) | -4.45e-05 (0.39) | -1.75e-05 (0.44) | -0.000112 (0.37) |
| 1e-08 | -6.51e-07 (0.47) | +5.86e-07 (0.45) | +4.9e-07 (0.47) | +3.34e-07 (0.54) | +9.49e-07 (0.46) |

Water 32:

water_32 (32 heavy atoms, E_LR = -50.951888 Eh): dE_LR in uEh (kept fraction of elements)

| t | AO D | Lowdin | Cholesky (morton) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|
| 1e-03 | +7.27e+03* (0.09) | +1.65e+03* (0.11) | +3.05e+03* (0.16) | -1.12e+03* (0.10) | +1.73e+03* (0.09) |
| 3e-04 | +515 (0.18) | +109 (0.18) | +238 (0.27) | -184 (0.18) | +108 (0.16) |
| 1e-04 | +21.8 (0.28) | +11.7 (0.28) | +27 (0.41) | -39 (0.30) | +17.4 (0.24) |
| 3e-05 | -7.52 (0.43) | +0.995 (0.41) | +2.17 (0.57) | -1.03 (0.45) | +2.12 (0.37) |
| 1e-05 | -0.127 (0.57) | +0.0971 (0.56) | +0.156 (0.72) | +0.19 (0.60) | +0.265 (0.52) |
| 3e-06 | +0.00791 (0.72) | +0.0219* (0.73) | +0.00991 (0.85) | -0.00229 (0.76) | +0.0307* (0.69) |
| 1e-06 | -0.0158 (0.83) | +0.000378 (0.85) | +0.000469 (0.92) | +0.00545 (0.87) | +0.00169 (0.82) |
| 1e-07 | -6.98e-05 (0.96) | -1.95e-07 (0.97) | +1.13e-05 (0.99) | +0.000168 (0.98) | +1.08e-07 (0.96) |
| 1e-08 | +2.22e-06 (1.00) | -5.9e-08 (1.00) | +3.45e-07 (1.00) | +5.36e-07 (1.00) | +1.61e-07 (0.99) |

C16 (all entries have the second-order term, checked against full rebuilds; `Cholesky (input
order)` is the file order of AOs, to show the ordering matters):

alkane_16 (16 heavy atoms, E_LR = -20.235138 Eh): dE_LR in uEh (kept fraction of elements)

| t | AO D | Lowdin | Cholesky (axis) | Cholesky (input order) | LMO C (AO coef.) | LMO S^1/2 C |
|---|---|---|---|---|---|---|
| 1e-03 | -818 (0.18) | +373 (0.29) | +330 (0.30) | +891 (0.26) | +1.73e+03 (0.23) | +337 (0.28) |
| 3e-04 | +1.04e+03 (0.28) | +4.98 (0.40) | +17.1 (0.40) | +92.5 (0.38) | +117 (0.35) | +43.2 (0.38) |
| 1e-04 | +76 (0.38) | +2.98 (0.49) | +1.48 (0.49) | +12.3 (0.49) | -0.0804 (0.45) | +2.4 (0.47) |
| 3e-05 | -3.16 (0.48) | +0.344 (0.59) | +0.411 (0.59) | +1.2 (0.61) | +1.08 (0.57) | +0.281 (0.55) |
| 1e-05 | -2.91 (0.58) | +0.0058 (0.67) | +0.0312 (0.67) | +0.0627 (0.69) | -0.132 (0.68) | +0.0327 (0.64) |
| 3e-06 | +0.0808 (0.67) | -0.000147 (0.74) | -0.000385 (0.74) | -0.000355 (0.76) | -0.00617 (0.78) | +0.000252 (0.72) |
| 1e-06 | -0.00862 (0.74) | +0.00085 (0.79) | +0.000178 (0.79) | +0.00229 (0.81) | -0.00359 (0.84) | +0.000253 (0.79) |
| 1e-07 | +0.000916 (0.82) | -7.77e-06 (0.84) | -1.99e-06 (0.84) | -7.66e-06 (0.85) | -6.88e-06 (0.90) | -2.93e-06 (0.89) |
| 1e-08 | -8.88e-05 (0.85) | -4.44e-09 (0.85) | +2.3e-07 (0.85) | -1.36e-08 (0.86) | -2.4e-10 (0.91) | -2.01e-08 (0.91) |

The errors are not monotone because elements have both signs (AO `D` at C64: −95 µEh at 3e-5, but
+271 µEh at 1e-4).

The energies at equal accuracy. For each representation, the loosest threshold of the sweep whose
|dE| stays ≤ 0.05 µEh per heavy atom at it and at every tighter threshold (the sweep is in half
decades, so the choice is coarse):

alkane_16: loosest drop threshold with |dE| <= 0.05 uEh per heavy atom (0.80 uEh total)

| rep | t | kept/row (mean) | reach (bohr) | extent@1e-6 mean (bohr) | pairs/function | work vs AO |
|---|---|---|---|---|---|---|
| AO D | 3e-06 | 264 | 39 | 5.9 | 196 | 1.00 |
| Lowdin | 3e-05 | 232 | 31 | 31.1 | 394 | 3.33 |
| Cholesky (axis) | 3e-05 | 232 | 33 | 26.5 | 394 | 3.33 |
| Cholesky (input order) | 1e-05 | 274 | 37 | 28.6 | 394 | 3.93 |
| LMO C (AO coef.) | 1e-05 | 269 | 38 | 29.3 | - | 48.78 |
| LMO S^1/2 C | 3e-05 | 217 | 26 | - | - | 118.26 |

alkane_32: loosest drop threshold with |dE| <= 0.05 uEh per heavy atom (1.60 uEh total)

| rep | t | kept/row (mean) | reach (bohr) | extent@1e-6 mean (bohr) | pairs/function | work vs AO |
|---|---|---|---|---|---|---|
| AO D | 3e-06 | 343 | 59 | 5.9 | 216 | 1.00 |
| Lowdin | 3e-05 | 267 | 31 | 37.1 | 769 | 9.04 |
| Cholesky (axis) | 3e-05 | 270 | 33 | 39.1 | 765 | 9.09 |
| LMO C (AO coef.) | 1e-05 | 334 | 47 | 31.4 | - | 60.31 |
| LMO S^1/2 C | 3e-05 | 242 | 26 | - | - | 351.53 |

alkane_64: loosest drop threshold with |dE| <= 0.05 uEh per heavy atom (3.20 uEh total)

| rep | t | kept/row (mean) | reach (bohr) | extent@1e-6 mean (bohr) | pairs/function | work vs AO |
|---|---|---|---|---|---|---|
| AO D | 3e-06 | 384 | 59 | 5.9 | 224 | 1.00 |
| Lowdin | 3e-05 | 285 | 31 | 37.3 | 1137 | 18.66 |
| Cholesky (axis) | 1e-05 | 346 | 38 | 46.8 | 1266 | 28.02 |
| LMO C (AO coef.) | 1e-05 | 367 | 47 | 31.3 | - | 65.02 |
| LMO S^1/2 C | 3e-05 | 255 | 26 | - | - | 764.19 |

water_16: loosest drop threshold with |dE| <= 0.05 uEh per heavy atom (0.80 uEh total)

| rep | t | kept/row (mean) | reach (bohr) | extent@1e-6 mean (bohr) | pairs/function | work vs AO |
|---|---|---|---|---|---|---|
| AO D | 3e-05 | 216 | 19 | 5.0 | 204 | 1.00 |
| Lowdin | 3e-05 | 226 | 19 | 20.4 | 384 | 3.16 |
| Cholesky (axis) | 3e-05 | 277 | 19 | 19.4 | 384 | 3.86 |
| Cholesky (morton) | 3e-05 | 271 | 19 | 19.5 | 384 | 3.77 |
| LMO C (AO coef.) | 1e-04 | 162 | 18 | 19.2 | - | 32.09 |
| LMO S^1/2 C | 3e-05 | 209 | 18 | - | - | 140.61 |

water_32: loosest drop threshold with |dE| <= 0.05 uEh per heavy atom (1.60 uEh total)

| rep | t | kept/row (mean) | reach (bohr) | extent@1e-6 mean (bohr) | pairs/function | work vs AO |
|---|---|---|---|---|---|---|
| AO D | 1e-05 | 441 | 23 | 5.0 | 278 | 1.00 |
| Lowdin | 3e-05 | 317 | 20 | 22.8 | 768 | 4.49 |
| Cholesky (morton) | 1e-05 | 552 | 22 | 22.3 | 768 | 7.82 |
| LMO C (AO coef.) | 3e-05 | 345 | 21 | 21.4 | - | 71.22 |
| LMO S^1/2 C | 1e-05 | 397 | 20 | - | - | 517.09 |

alkane_16 (cc-pvdz): loosest drop threshold with |dE| <= 0.05 uEh per heavy atom (0.80 uEh total)

| rep | t | kept/row (mean) | reach (bohr) | extent@1e-6 mean (bohr) | pairs/function | work vs AO |
|---|---|---|---|---|---|---|
| AO D | 3e-06 | 276 | 39 | 7.2 | 235 | 1.00 |
| Lowdin | 1e-04 | 185 | 26 | 32.4 | 394 | 1.78 |
| Cholesky (axis) | 3e-05 | 234 | 33 | 26.7 | 394 | 2.25 |
| LMO C (AO coef.) | 3e-05 | 230 | 35 | 29.9 | - | 35.67 |
| LMO S^1/2 C | 3e-05 | 217 | 26 | - | - | 78.98 |

`work vs AO` is the work model above, relative to the AO row of the same molecule; the LMO rows are the
LMO-route formula and are not comparable in detail, only in order of magnitude.

### 4. The catch: how wide are the transformed functions?

Extent = distance from the function's centre at which its amplitude drops below ε (mean / max over
functions, bohr). `pairs/function` is the mean number of significant partners at ε = 1e-6.

| system | rep | extent@1e-4 mean/max | extent@1e-6 mean/max | extent@1e-8 mean/max | union bound@1e-6 mean | pairs/function |
|---|---|---|---|---|---|---|
| alkane_16 | AO D | 4.8 / 7.8 | 5.9 / 9.9 | 6.8 / 11.6 | - | 196 |
| alkane_16 | Lowdin | 16.9 / 35.5 | 31.1 / 42.3 | 35.7 / 45.4 | 32.8 | 394 |
| alkane_16 | Cholesky (axis) | 21.9 / 38.9 | 26.5 / 44.1 | 28.8 / 46.9 | 26.8 | 394 |
| alkane_16 | Cholesky (input order) | 23.4 / 37.9 | 28.6 / 44.5 | 31.1 / 47.2 | 29.4 | 394 |
| alkane_16 | LMO C (AO coef.) | 14.1 / 20.5 | 29.3 / 38.1 | 35.3 / 44.6 | 32.1 | - |
| alkane_32 | AO D | 4.8 / 7.8 | 5.9 / 9.9 | 6.8 / 11.6 | - | 216 |
| alkane_32 | Lowdin | 17.2 / 35.6 | 37.1 / 57.0 | 54.7 / 78.0 | 47.2 | 769 |
| alkane_32 | Cholesky (axis) | 26.4 / 42.6 | 39.1 / 68.5 | 45.0 / 80.4 | 41.9 | 765 |
| alkane_32 | LMO C (AO coef.) | 14.0 / 20.2 | 31.4 / 38.1 | 51.4 / 60.2 | 44.3 | - |
| alkane_64 | AO D | 4.8 / 7.8 | 5.9 / 9.9 | 6.8 / 11.6 | - | 224 |
| alkane_64 | Lowdin | 16.8 / 35.5 | 37.3 / 58.5 | 59.8 / 82.4 | 49.8 | 1137 |
| alkane_64 | Cholesky (axis) | 28.3 / 42.5 | 46.8 / 68.3 | 61.7 / 92.2 | 55.5 | 1266 |
| alkane_64 | LMO C (AO coef.) | 13.9 / 20.3 | 31.3 / 38.0 | 52.9 / 60.6 | 45.5 | - |
| water_16 | AO D | 4.1 / 7.7 | 5.0 / 9.9 | 5.8 / 11.6 | - | 204 |
| water_16 | Lowdin | 13.9 / 19.8 | 20.4 / 24.9 | 23.4 / 27.3 | 20.6 | 384 |
| water_16 | Cholesky (axis) | 15.1 / 22.5 | 19.4 / 25.8 | 21.8 / 28.0 | 19.5 | 384 |
| water_16 | Cholesky (morton) | 15.1 / 21.8 | 19.5 / 25.6 | 21.9 / 27.9 | 19.6 | 384 |
| water_16 | LMO C (AO coef.) | 11.9 / 14.9 | 19.2 / 23.3 | 22.6 / 26.8 | 19.5 | - |
| water_32 | AO D | 4.1 / 7.7 | 5.0 / 9.9 | 5.8 / 11.6 | - | 278 |
| water_32 | Lowdin | 14.6 / 21.9 | 22.8 / 26.9 | 26.3 / 30.1 | 23.1 | 768 |
| water_32 | Cholesky (morton) | 16.7 / 24.2 | 22.3 / 28.3 | 24.9 / 31.0 | 22.4 | 768 |
| water_32 | LMO C (AO coef.) | 12.1 / 16.1 | 21.4 / 25.1 | 25.6 / 28.7 | 22.0 | - |
| alkane_16 (cc-pvdz) | AO D | 5.7 / 7.8 | 7.2 / 9.9 | 8.4 / 11.6 | - | 235 |
| alkane_16 (cc-pvdz) | Lowdin | 18.3 / 35.5 | 32.4 / 44.0 | 36.4 / 46.8 | 33.6 | 394 |
| alkane_16 (cc-pvdz) | Cholesky (axis) | 22.1 / 40.6 | 26.7 / 45.4 | 28.9 / 47.6 | 26.9 | 394 |
| alkane_16 (cc-pvdz) | LMO C (AO coef.) | 14.0 / 20.5 | 29.9 / 38.6 | 35.4 / 44.6 | 32.0 | - |

The AO extent is the same at every size, as it must be. The Löwdin extent at 1e-6 is flat from C32 to
C64 (37.1 → 37.3 bohr), the Cholesky one is still growing (39.1 → 46.8), and at 1e-8 both grow
(Löwdin 54.7 → 59.8). The pair count per function
therefore keeps rising with size where the AO count is flat (216 → 224), which is why the work
ratio grows from 3.3 to 19.

## Limits

- **RHF, not wB97X, densities.** A DFT density is not measured and its range may differ. The extents of
  the transformed functions (point 3) are properties of S, not of D, so that half of the argument does
  not depend on the density.
- **Molecules.** 1D chains (C16, C32, C64, extended) and lattice water clusters up to 32 molecules.
  The water clusters (23 bohr) are smaller than the reach at every threshold, so the 3D range, the
  3D saturation and the 3D work ratio were not measured. 64 waters RHF/def2-SVP did not fit the time
  (the 32-molecule SCF took 23 minutes with 2 cores under load); the `lr_local_k` water_128 geometry has
  no density. A 3D saturation test needs 100+ waters.
- **Basis.** def2-SVP; cc-pVDZ only at C16, where the picture is the same (matched error: AO 276
  elements per row, Löwdin 185; extents 7.2 vs 32.4 bohr; work 1.8×) but the C16 chain is shorter than
  the reach, so only the offset is visible. Diffuse (aug-) bases, where `pao_df` saw the
  whitening problems, were not run.
- **The error is a fixed-density error in E_LR**, not an SCF energy error. A truncated K inside an SCF
  is non-variational and can be worse (see `pao_df` for the PSD analysis); dropping elements by
  value here is also not the same as a distance cutoff.
- **Half-decade threshold lattice and a 0.05 µEh/heavy-atom target.** The "matched" row counts jump by
  a factor of 3 in threshold between neighbours. A different target moves each representation along
  its own curve.
- **Extents and the work model are estimates.** Sampled extents are a lower bound; the union bound is
  higher (the table gives both). The pair rule `|c_k − c_l| ≤ e_k + e_l` ignores the erf-metric decay
  between bra and ket and the CSB bound, uses one amplitude threshold (1e-6) for every function, and
  assigns a whitened function the atom of its original AO as centre. It gives ratios, not quartet
  counts (the AO LinK quartet counts for `K[D]` are 3.9e7 at C16 and 1.5e8 at C32). No kernel for
  integrals over whitened functions exists here, so nothing was timed.
- **Cholesky ordering matters** and only two orderings were tried (principal axis, Morton). Pivoted
  or fragment-wise Cholesky was not.
- **Boys, not Pipek–Mezey,** localisation; LMO distances are to the Boys centroid.

## Reproduce

```
./scf_queue.sh            # RHF densities into .cache/ (hours; C64 ~1 h, water_32 ~25 min)
./analysis_queue.sh       # dm_decay.py for each molecule -> results/*.json, logs/
# C64 was run as: dm_decay.py alkane_64 .../alkane_64.xyz --errors --spacing 0.9 --build 1e-4 1e-5 \
#                 --reps ao lowdin chol lmo lmo_orth
# cc-pVDZ C16:     dump_density.py ... cc-pvdz, then dm_decay.py alkane_16 ... --basis cc-pvdz
python backtransform.py alkane_64 ../../testdata/molecules/alkane_64.xyz
python gen_readme.py      # README.md from README.tmpl.md + results/
python report.py          # all tables -> stdout (results/tables.md)
```

`run.sh` sets `OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2` and `ulimit -v 6000000` (`RT=1` for one Rayon
thread). Files: `dm_decay.py` (measurement), `backtransform.py` (transform locality, back-transformed
sparsity), `report.py`/`gen_readme.py`, `dump_density.py` (from `pao_df`), `results/` (JSON per molecule,
`tables.md`), `logs/`, `geom/` (water clusters).
