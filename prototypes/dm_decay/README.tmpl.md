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

{{binned_c64}}

Water, 32 molecules, 2-bohr windows (the cluster is 23 bohr across):

{{binned_w32}}

The locality of the transforms themselves (max |T| per distance window, `backtransform.py`):

{{backtransform}}

### 2. Counts above 1e-4, 1e-6, 1e-8

Mean elements per row (per orbital for the LMO columns), max per row in brackets, then the
reach in bohr (largest distance of an element above the threshold):

{{counts_alk}}

{{counts_wat}}

Growth of the count above 1e-6 per row:

{{growth}}

Reach against molecule length (bohr):

{{reach}}

Read across the alkane rows: every column grows by 1.4–1.6× from C16 to C64 while the atom count
grows 3.9×, and from C32 to C64 by 1.1–1.15×. The C16 → C32 growth is mostly the molecule
outgrowing the range. The water rows grow almost linearly with size (per-atom-count ratio ≈ 0.9)
because the 23 bohr cluster is smaller than every reach: saturation in 3D is **not** tested here.

### 3. Truncation error in the exact LR exchange energy

dE_LR (µEh) when elements below t are dropped; the fraction of elements kept is in brackets; `*` =
first-order term only.

C64 (RHF/def2-SVP):

{{errors_c64}}

Water 32:

{{errors_w32}}

C16 (all entries have the second-order term, checked against full rebuilds; `Cholesky (input
order)` is the file order of AOs, to show the ordering matters):

{{errors_c16}}

The errors are not monotone because elements have both signs (AO `D` at C64: −95 µEh at 3e-5, but
+271 µEh at 1e-4).

The energies at equal accuracy. For each representation, the loosest threshold of the sweep whose
|dE| stays ≤ 0.05 µEh per heavy atom at it and at every tighter threshold (the sweep is in half
decades, so the choice is coarse):

{{matched}}

`work vs AO` is the work model above, relative to the AO row of the same molecule; the LMO rows are the
LMO-route formula and are not comparable in detail, only in order of magnitude.

### 4. The catch: how wide are the transformed functions?

Extent = distance from the function's centre at which its amplitude drops below ε (mean / max over
functions, bohr). `pairs/function` is the mean number of significant partners at ε = 1e-6.

{{extents}}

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
