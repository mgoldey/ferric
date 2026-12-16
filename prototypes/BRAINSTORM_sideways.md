# ferric SCF brainstorm: orthogonal directions after LinK+CSB, grid LR-J and the ω-family fit

Scope: these ideas were proposed through 14 lenses. Each lens is a point of view named after a person's field. No real person proposed or endorsed any of them. Eight of the lenses come from chemistry and physics (Ochsenfeld, Neese, Pulay, Lin Lin, Hutter/VandeVondele, Head-Gordon, Scuseria, Valeev). Six come from mathematics (Greengard, Martinsson, Hackbusch, Oseledets, Trefethen, Benzi). Every idea then went through an adversarial critique against `prototypes/SCORECARD.md` and the prototype READMEs. Scores are out of 10 and come from that critique. Nothing below has been run.

There are two framing facts.

- **ACE sets the bar for cheap exchange.** Any "cheap SR exchange model between exact builds" must beat ACE's measured 5 exact SR builds, whose inner cost is about 0 (`ace/log_C20.txt`). Four shortlisted ideas (5–8) fall in this class.
- **The open problem is LR exchange in 3D.** The ω-family fit is accurate but global (N^3.1–3.8, 19 GB at C40). `lr_local_k` fails in water because the M_i reach is 12–17 bohr and domains hold about 10 000 aux per LMO. The best new ideas skip fitting altogether. They write K_erf as a sum of positive-weight Gram products, which keeps −K negative semidefinite by construction.

---

## Shortlist

### 1. HPX: plane-wave factorization of LR exchange with a windowed kernel (score 7)

**Pitch.** K_erf = Σ_k w_k Re[(M_k C)(M_k C)ᴴ]. Analytic Gaussian Fourier transforms replace the fit. The number of k-points depends on the length of the exchange hole, not on the size of the molecule.

**Lenses.** Trefethen and Benzi. It absorbs the "per-factor k-quadrature" member from the same cluster.

**Mechanism.**
- Exchange is the kernel times D in k-space. M_k,μν = ⟨μ|e^{−ik·r}|ν⟩ is closed-form for Gaussians, and M_0 = S.
- Window the erf kernel to a radius l set a priori by the decay of D (Benzi–Boito–Razouk bounds), then periodize it on a cell P ≥ 2(l + τ). The lattice sum is then exact inside the window. The error beyond l is weighted by |D|².
- With weights w_k ∝ (v·W)^(k) ≥ 0, −K is NSD.
- **Critique fix.** The proposed Wendland window cannot work, because no compactly supported positive-definite function has a plateau. Use a C∞ plateau cutoff (1 on |r| < l, taper τ ≈ 2–3 bohr) and check (v·W)^ ≥ 0 numerically on the radial transform, as Spencer–Alavi do.
- **Alternative with no window.** Use one global spherical rule: Gauss nodes for the e^{−k²/4ω²} weight, where the 1/k² cancels the Jacobian, times Lebedev nodes with degree tapered as L(k) ≈ 2k·s_max. Its weights are positive and every factor shares it, so each M_k is computed once.

**Parameter → limit.** l → ∞ and k_max → ∞ (or the radial and Lebedev orders → ∞) give exact erf exchange. This is the exact operator, not the ω-fit. Both parameters are a priori, from the gap and from ω and the taper. There is no per-element choice.

**Extensivity and consistency.**
- Extensive: likely. It must be shown flat per water.
- Consistent: yes. It is exactly translation-invariant, because the phases cancel inside each Gram product. It is also additive for separated fragments.

**Expected scaling.**
- N_k is intensive: about 500–3000 real points for l = 8–14 bohr at ω = 0.3.
- Each M_k is sparse on the overlap pattern, and Y_k = M_k C_LMO is sparse, so a build is O(N) with a constant that does not depend on the erf range.
- The dense prototype costs 2·nao²·nocc·N_k.
- Cost grows as ω³ through k_max³.

**Closest prior work.**
- Periodic LR exchange in G-space with analytic AO-pair FTs: PySCF RSJK (Sun, arXiv 2012.07929), Ye–Berkelbach RSGDF, Sun et al. arXiv 2306.12764 (Gauss–Hermite × angular).
- Spencer–Alavi truncated Coulomb.
- ONETEP truncated-kernel exchange.
- **New here:** a molecular cell sized to the exchange hole, and sparse Y_k with no grid and no fit.

**First experiment.**
1. Dense numpy on cached wB97X/def2-SVP densities of C8/C20/C32 and 8/16/32 waters, with Boys LMOs.
2. Build the C∞-window kernel and check min (v_W)^ ≥ −1e-14·max.
3. Build M_k analytically and check M_0 = S.
4. Sweep l ∈ {8, 10, 12, 14} and k_max ∈ {2.0, 2.5, 3.0}. Report N_k and the error per CH2 and per water against `jk(D,'erf',0.3)`.
5. Run a dimer at 50 bohr (additivity to 1e-8 µEh) and a non-lattice translation (invariance).

**Kill** if any of these holds:
- the per-water error is not flat within 2× from 8 to 32 waters at fixed (l, k_max);
- 0.1 µEh/water needs l > 14 or N_k > 3000;
- the projected sparse compiled cost Σ_k [nnz(M_k)·50 + Σ_i |M_i|²] at 32 waters exceeds 3× exact erf LinK.

**ferric features.**
- Not needed for the prototype: numpy M_k from `BasisSet.shells`.
- Later PR: `AoIntegrals.plane_wave_matrices(kpts)` on the overlap pattern, batched over k, plus a fused Σ_k w_k (M_k C)(M_k C)ᵀ accumulator that never stores Y_k. The spherical variant also needs ferric's Lebedev tables exposed.

### 2. Half-kernel t-quadrature Gram exchange on scale-adapted grids (score 6.5)

**Pitch.** Write erf(ωr)/r as an integral of Gaussians over t, and split each Gaussian into two half-kernels. LR K then becomes GEMMs over smoothed products on uniform boxes, with no Poisson solve, no FFT and no fit.

**Lens.** Oseledets.

**Mechanism.**
- erf(ωr)/r = (2/√π)∫₀^ω e^{−t²r²} dt, discretized by Gauss–Legendre over M nodes.
- By the Gaussian semigroup, e^{−t²|r₁−r₂|²} = c_t ∫ g(r₁−s) g(s−r₂) ds with g of exponent 2t². Hence (μk|e^{−t²r₁₂²}|νk) = c_t ∫ u_μk(s) u_νk(s) ds, where u = g * (φ_μ φ_k) is a closed-form Hermite Gaussian band-limited by 2t².
- A trapezoid rule on a box with spacing ∝ 1/t_m gives K^LR = Σ_k Σ_m w_m c_m h_m³ B_k B_kᵀ, with B_k[μ,s] = Σ_λ C_λk u_μλ(s).
- The weights are positive, so every term is PSD.
- The kernel acts only across an LMO's own diameter (ω·r_max ≈ 3–6). Gauss–Legendre therefore converges roughly as (ωR)^{2M}/(2M)!, about 1e-12 at M = 12. This is exactly the regime where the refuted small-r Taylor series (`lr_multipole`) diverged.

**Parameter → limit.** Each knob has a spectral or geometric limit: M → ∞; h_m → 0, with trapezoid error ~exp(−π²/(a h²)); box margin → ∞; domain threshold → 0. Together they give exact erf K.

**Extensivity and consistency.** Extensive: likely. Consistent: yes, if the boxes are anchored consistently.

**Expected scaling.** O(N_occ · n_dom² · P) with n_dom ≈ 100–250 AOs in 3D SVP. The critique's realistic P is about 5e4 per LMO at M = 12, so roughly 1e12 flop at 64 waters, against 746 s for erf LinK. The real risk is that collocating every smoothed pair on every LMO box costs 10–50× the GEMM. The fix is a lab-fixed lattice per t-node: collocate each pair once, then gather per LMO. With that change, n_dom² growth in TZVP (about 10×) becomes the next risk.

**Relation to idea 1.** This is the real-space dual of HPX: Gaussian kernel nodes in t and s instead of plane waves in k. Both are positive-weight Gram factorizations, and they share reference data and kill structure.

**Closest prior work.**
- `lr_grid` (same smoothing, then a Poisson solve; refuted on cost).
- Khoromskaia/Khoromskij range-separated tensor format.
- Rakhuba–Oseledets arXiv 1508.07632.
- Badreddine–Chollet–Grigori arXiv 2210.13069.
- Beylkin–Monzón sums of Gaussians.
- **New here:** the per-LMO Gram/GEMM form.

**First experiment.**
- **Stage 0 (minutes, C8).** Compute E_K,LR from the M-node t-quadrature alone on a fine grid (h = 0.6), M ∈ {6, 8, 12}, against `link_k(erf, 1e-11)`. This separates quadrature error from grid error.
- **Stage 1 (16/32 waters).** Build B_k two ways: per-LMO box collocation, and a lab-fixed lattice per node. Count all flops, collocation included. Sweep h₀ ∈ {1.2, 1.0} and margin c ∈ {3, 4}.

**Kill** if any of these holds:
- |ΔE| > 1 µEh at 32 waters, or ΔE per water grows from 16 to 32;
- total flops > 0.3× erf LinK at matched accuracy;
- mean n_dom grows > 15% from 16 to 32 waters.

Repeat the last check once in def2-TZVP.

**ferric features.**
- Not needed for the prototype: `eval_ao_on_points`, `boys_localize` and `link_k` erf exist.
- Later: a separable smoothed Hermite-Gaussian box-collocation kernel in Rust, which generalizes the PR #795 collocation, and batched GEMM.

### 3. Pair-Poisson LR exchange on local boxes, applied through ACE / occ-RI-K (score 6)

**Pitch.** Reuse the ω_J Hockney machinery per significant LMO pair, on small boxes. W = K C feeds ACE, and no 3-index tensor exists.

**Lenses.** Neese, Lin Lin, Hutter/VandeVondele. This merges three members. The XC-grid-spread variant is the one to build.

**Mechanism.**
- Use the smoothing identity erf_ω = G_β ∘ erf_{ω_r} ∘ G_β from `lr_grid`.
- For each significant pair (ij), evaluate φ_i and φ_j pointwise on the Becke grid and truncate by value. This avoids the raw-C tail-cancellation dead end that `lr_local_k` recorded (+120 µEh when C was truncated by |C|).
- Spread the result to a local uniform box at h ≈ 1.0–1.2. Run one isolated-boundary Hockney FFT per box, which handles the charged i = j term exactly. Gather back to form W.
- Build the AO operator by occ-RI-K or ACE, both exact on occupied columns, so the fixed point is unchanged.
- Each pair dropped by a (ρ_ij|erf|ρ_ij) bound contributes an error of one sign.

**Parameter → limit.** h → 0 (exp(−c/h²), measured for grid J); pair threshold → 0; box margin → ∞; XC grid level → complete. Together they give exact erf K.

**Extensivity and consistency.** Both likely. Boxes must be anchored to one global lattice or to the pair, so that egg-box effects stay consistent.

**Expected scaling.** O(N_pairs × box FFT), linear. Critique corrections:
- 3D water has 50–200 partner pairs per LMO, not 10–40.
- The W route needs boxes covering supp(φ_j), not only supp(ρ_ij), which can mean 40-bohr boxes.
- A direct G_β stencil costs about 1e8 flops per pair unless NUFFT-style deconvolution is used.

Mitigation to test in the same run: solve on supp(ρ_ij) + m, and represent u_ij beyond the box by its multipole expansion, where it is smooth.

**Closest prior work.**
- SeA (Ko, …, DiStasio, JCTC 2023, arXiv 2208.06097): this algorithm in plane waves, 8–26× on 64 waters.
- Wu–Selloni–Car PRB 2009.
- CONQUEST pair Poisson.
- Carnimeo–Baroni–Giannozzi SCDM-ACE.
- **New here:** ω-smoothing of all-electron Gaussian pair densities, which allows a coarse h with no pseudopotential.

**First experiment.**
- **Stage 0 (no FFT).** On cached D for W16/W32/W64, with Boys and SCDM LMOs:
  - compute s_ij = ∫|φ_iφ_j| on a medium XC grid;
  - report pairs per LMO and the dropped-energy bound Σ(2ω/√π)s_ij²;
  - report box volumes for supp(ρ_ij) and for supp(φ_j) at a 1e-5 mass cut.
- **Kill at stage 0** if pairs per LMO grow > 20% from W32 to W64 at the threshold that gives ≤ 0.05 µEh/water, or if Σ(padded box points · log) × the measured grid_scf FFT rate exceeds 746 s at W64.
- **Stage 1 (W8/C8).** Single-pair spread plus Hockney against analytic collocation (`lr_grid`). Kill if a medium XC grid cannot reach 1e-3 µEh per pair, because then quadrature, not h, sets the floor.

**ferric features.**
- Needed: export of the molecular XC grid as (points, weights, home atom); pyscf `gen_grid` can stand in meanwhile.
- Needed: a PR #795 grid-J entry that takes an arbitrary nonsymmetric "density", a smoothing ω and an explicit box, with no neutral-molecule assumption.
- Later: batched spread → Hockney → gather, and an ACE hook in `run_dft` (`fock_hook` already allows one).

### 4. Skeleton LinK: interpolative decomposition of far-field erf quartets in AO-pair space (score 5)

**Pitch.** Compress far-field erf exchange by choosing actual AO products as skeletons per atom, then compute only r_A × r_B skeleton quartets.

**Lens.** Martinsson.

**Mechanism.**
- Per atom A, sample the erf potentials of all its significant AO-pair densities on a set of target points and take a column-pivoted QR / ID: ρ_{P_A} ≈ T_A ρ_{S_A}.
- For a far atom pair, (μλ|νσ) ≈ T_A (s|t) T_Bᵀ. Contract through T_A, D and T_B in the cheapest order.
- Near pairs stay with LinK+CSB.

**Critique fix.** A proxy-surface certificate fails at ω = 0.3. The smoothed source leaks past the shell as exp(−ω²(R₀−a)²), which would push "far" beyond 30 bohr. The rank is set by the kernel's band limit (k_max·a, estimated 40–150), not by distance. So the samples must cover a volume of target points, not a surface.

**Parameter → limit.** ID tolerance → 0 makes T_A exact on the sampled far field. R₀ → ∞ moves every pair into exact LinK. Either limit gives exact erf LinK.

**Extensivity and consistency.** Extensive: likely. Consistent: yes, because the decomposition is per atom.

**Expected scaling.** O(N) like LinK. The far-pair contraction costs about 2e7 flops per atom pair in 3D SVP, so the realistic saving is 2–5× on the far share and less in TZVP. If the measured rank does not depend on R₀, drop the near/far split and test the method as an all-pair skeleton fit. That form sits close to the atomic-CD aux, which the scorecard records as "works, not smaller".

**Closest prior work.**
- H2-ERI / H2Pack (Xing, Huang, Chow) for Coulomb.
- Martinsson–Rokhlin proxy ID.
- Kernel-independent FMM.
- `pao_df/lr_aux_cd.py`.

**First experiment.**
- On cached D for 16/32 waters and C16/C32, per atom: erf potentials of P_A on random volume points at R₀ … R₀ + 12 bohr, R₀ ∈ {4, 6, 8}. Take the pivoted-QR rank at 1e-4 and 1e-6.
- Replace exact far blocks and record ΔE = −¼ tr(D ΔK) and the true contraction flops including D.

**Kill** if any of these holds:
- r_A/|P_A| > 0.15 at ≤ 0.1 µEh/atom;
- far flops > 0.3× LinK's far-pair flops at 32 waters;
- ΔE per atom grows from 16 to 32 waters.

**ferric features.**
- Needed: a batched erf potential of the AO pairs of one atom at points.
- Needed: an erf quartet kernel over arbitrary pair lists; `ao2mo` slices can stand in.
- Needed: a near/far atom-pair split option on erf `link_k`.

### 5. Secant multi-anchor defect correction (score 5)

**Pitch.** Apply DIIS or Anderson to the exact-minus-cheap Fock defect, with atom-local coefficients, so that a cheap model with no exchange response at all still needs only about 3 exact builds.

**Lens.** Pulay.

**Mechanism.**
- Store each exact build's defect ΔF_k = F_x(D_k) − F_c(D_k) and its step ΔD_k.
- Model F_m(D) = F_c(D) + ΔF_a + Σ_k a_k (ΔF_k − ΔF_a), with a_k from a least-squares projection of D − D_a onto span{ΔD_k}.
- Solve per atom (Tikhonov-regularized, m ≤ 3) and blend off-diagonal blocks as (a_A + a_B)/2.
- The cheap level is grid J + V_xc only.

**Parameter → limit.** The converged answer is always the exact SCF, because ferric's gate is re-checked by an exact build. Depth m and coefficient locality change only the cost. m = 0 is plain DC, and global coefficients are the R → ∞ limit.

**Extensivity and consistency.** Both likely (atom-local coefficients).

**Expected scaling.** The overhead is O(N·m²). The payoff is bounded by the 2-build floor: at most 1–2 exact builds saved against litenosr's 4. The cheap build still contains the XC build, so t_cheap/t_exact may exceed 0.25 at C32+.

**Closest prior work.**
- Pulay DIIS.
- Anderson/Broyden multisecant.
- Lin's ACE with Anderson on the operator (Hu–Lin–Yang PC-DIIS 2017).
- The existing `+sh` defect-shifted DIIS in `fewer_iters`.

**First experiment.** In `fewer_iters/scf2.py` with cheap = `nosr` and `litenosr` on C8/C20/W8/W16/SMX, compare plain DC+sh, global secant (m = 2, 3) and atom-local secant.

**Kill** if any of these holds:
- atom-local secant does not save ≥ 1 exact build at every size;
- it is worse than global secant anywhere;
- its build count rises from W8 to W16;
- t_cheap/t_exact > 0.25 at C20.

**ferric features.** None. Everything needed is in the existing harness, plus `ao_atoms()`.

### 6. Attenuated SR response as the cheap model (score 5)

**Pitch.** Model ΔK_SR(ΔD) with a more strongly attenuated exact operator erfc(ω_c r), ω_c > ω, plus the exact r⁰ Taylor term of the band that was dropped.

**Lens.** Head-Gordon.

**Mechanism.**
- ΔK_SR ≈ K_erfc(ω_c)[ΔD] + β·(2(ω_c−ω)/√π)·S ΔD S, built by LinK+CSB on the shrinking ΔD.
- The cut radius is about 4.5/ω_c, so in 3D the survivors should fall as (ω/ω_c)³ if the kernel range limits them.

**Critique warnings.**
- The constant term overshoots beyond r ≈ 1/ω_c, so β becomes a fitted constant. Fit it once on C8 and freeze it everywhere.
- Survivors on ΔD may be limited by the decay of the density, not by the kernel's range.
- The bar is the existing `+lk` path (LinK on ΔD at the same ω), which has about two decades of slack still unused in κ.

**Parameter → limit.** ω_c → ω gives the exact response. The converged answer is exact for any ω_c.

**Extensivity and consistency.** Extensive: likely. Consistent: yes.

**Expected scaling.** O(N) cheap builds with a smaller prefactor, if the kernel range controls the survivor count.

**Closest prior work.**
- CASE (Adamson–Dombroski–Gill 1996).
- Attenuated MP2.
- Dual-basis SCF (Steele et al. 2006).
- `fewer_iters` `+lk`.

**First experiment.** Response only, no SCF, using the `link_delta.py` setup on C8/C20/W8/W16 at δ = 1e-3 and 1e-5:
- Arm A: exact operator at κ ∈ {1e-4, 1e-3, 1e-2, 3e-2}.
- Arm B: ω_c ∈ {0.45, 0.6, 0.9} at κ = 1e-4, with β ∈ {0, 1, β*}.
- Plot q_total against quartets and against wall time.

**Kill** if any of these holds:
- at q_total = 1e-3 on W16, arm B does not need ≥ 2× fewer quartets and ≥ 1.5× less wall time than A;
- B's q changes by > 20% from C8 to C20 or from W8 to W16.

**ferric features.** Confirm that the CSB/LinK density screen accepts an indefinite ΔD (it should use |ΔD|). A survivor counter returned by `link_k`.

### 7. ADMM auxiliary-basis SR exchange as the cheap level of DC (score 5)

**Pitch.** Compute the cheap SR exchange in a per-element contracted auxiliary basis. The basis comes from one eigenvalue threshold on free-atom SR-exchange-weighted eigenvectors, not a hand-picked cut.

**Lens.** Hutter/VandeVondele.

**Mechanism.** D̂ = A D Aᵀ (ADMM2), and K_c = Q̃ᵀ K^χ_erfc(D̂) Q̃. Drop the SR-GGA difference term. The critique notes that q already has slack: COSX g0 at −895 µEh still needed only 2 exact builds. The term would also add two XC evaluations per cheap iteration, and ferric has no SR-only HJS exchange.

**Critique warning.** The eigenvector basis is a general contraction over all primitives of each l: 7 s primitives for C in def2-SVP, against an average of about 2.3. LinK cost scales with primitive quartets, so this basis can cost more than the primary basis. In practice any saving then comes only from dropping the d shell, which is the hand cut the user rejects.

**Parameter → limit.** τ → 0 gives χ = the primary basis and K_c = K exact. The answer is exact at any τ.

**Extensivity and consistency.** Extensive: likely. Consistent: yes.

**Expected scaling.** Linear like LinK. The prefactor depends on primitive quartets, not on the function count.

**Closest prior work.**
- Guidon–Hutter–VandeVondele 2010.
- Merlot et al. 2014.
- CP2K ADMM.
- Dual-basis SCF.
- **New here:** using ADMM only as the response model inside an exact-converging DC.

**First experiment.** Measure cost before accuracy. Build χ at τ ∈ {1e-2, 1e-3} as BSE JSON in two forms:
- (a) natural general contractions;
- (b) the same span with primitives pruned by weight.

Time `link_k(erfc, csb)` on χ at D̂ against exact LinK on C20 and (H2O)16, back to back in one process, and record primitive-quartet counts.

**Kill** if no τ gives a cheap/exact ratio ≤ 0.25 while keeping a d-like function per heavy atom. If it survives, run `few_builds` L4>V and kill if it needs > 3 exact builds or > 5 exact-build equivalents at C20.

**ferric features.** None. `BasisSet.from_bse_json` and `overlap_with` exist.

### 8. Anchor-frozen-mask LinK, conditional on stored integrals (score 5)

**Pitch.** At each exact anchor, freeze the significant quartet list. The cheap level is then an exactly linear, fixed sparse map K_M(D − D_ref) with no re-screening wander.

**Lens.** Ochsenfeld.

**Mechanism.** F(D) = F_exact(D_ref) + K_M(D − D_ref). The mask weight must be max(|D_ref|, |ΔD bound|), because a dropped quartet's error is QQ|ΔD|.

**Critique warnings.**
- Without stored integrals a frozen mask saves only what loose LinK saves: 0.67 of exact at 1e-8 and 0.44 at 1e-7. That gives about 5.5 exact-build equivalents, which loses to ACE's 5.
- With stored fp32 integrals, memory is O(N) but about 60–150 MB per carbon, so about 6 GB at C96 and about 5× more in TZVP or 3D.
- No mask exists before the first anchor. A MINAO-derived mask drops quartets the final density needs, so realistically 3 exact builds are needed, not 2.

**Parameter → limit.** τ_m → τ, anchoring every iteration, or fp64 storage each give exact builds. The converged energy is exact at any τ_m.

**Extensivity and consistency.** Yes and yes.

**Expected scaling.** The quartet count is O(N), and memory is O(N) with a large prefactor.

**Closest prior work.**
- ONX incremental Fock builds (1997).
- PreLinK (2013).
- i-sn-LinK mixed precision (2021).
- Semi-direct SCF.

**First experiment.** Bounds only. Count |M(τ_m)| at τ_m ∈ {1e-6, 1e-7, 1e-8} with the max-weighting on C20, stitched C40 and 32 waters. Convert to fp32 bytes, and time a scipy sparse contraction over a stored C8 list against `link_k` erfc.

**Kill** if any of these holds:
- the 32-water store exceeds 8 GB at a τ_m that leaves the iteration count unchanged;
- total SR cost is not ≥ 1.5× below ACE's 5 exact-build equivalents at C20.

**ferric features.** A `link_k` mode that returns the quartet mask and one that evaluates a given mask. Optionally fp32 shell-pair block storage and a sparse contraction kernel.

---

## Orthogonality map

| # | Idea | SCF cost attacked | Grid LR Coulomb (ω_J) | LinK+CSB SR K | ω-family LR fit | ACE |
|---|---|---|---|---|---|---|
| 1 | HPX plane-wave Gram | LR exchange (3D) | independent | independent | **replaces** | feeds (W = K C per outer step) |
| 2 | t-quadrature Gram | LR exchange (3D), LR memory | shares the smoothed-collocation kernel | independent | **replaces** | feeds |
| 3 | Pair-Poisson boxes | LR exchange (3D), 3-index memory | reuses the Hockney kernel | independent | **replaces** | **requires** (occ-RI/ACE form) |
| 4 | Skeleton LinK | far field of erf LinK | independent | LinK is its near field | alternative to the fit | feeds |
| 5 | Secant DC | exact-build count | grid J is the cheap level | exact anchors | used inside anchors | composes (Anderson on the defect or the ACE operator) |
| 6 | Attenuated SR response | exact SR-K builds | — | runs LinK at ω_c | — | competes, or stacks as the ΔD response term |
| 7 | ADMM cheap level | exact SR-K builds | — | runs LinK on the χ basis | an erf variant could serve as cheap LR | competes, or stacks |
| 8 | Frozen-mask LinK | exact SR-K builds | — | its mask comes from LinK | — | competes; wins only with stored integrals |

Ideas 1–3 are mutually alternative ways to do fit-free LR K. They share stage-0 data: cached densities, pair and domain statistics, and erf LinK references. Ideas 6–8 compete for the same slot as ACE. Only idea 5 is orthogonal to everything.

---

## Killed in critique

- **Moment-constrained robust local LR fit (CDD and tail-fix variants)** (2): Misdiagnoses the 3D failure. The growth is in the dropped-μ set M_i, not in fit residuals, and k·a ≈ 1–2 at ω = 0.3 is the wall that killed `lr_multipole`.
- **Moment-constrained LMO-pair fit with Hellmann–Feynman occ-RI Fock** (4): W still needs the M_j reach of 12–17 bohr, and the functional is not invariant to occ–occ rotations. Its only useful remnant is pair fits computed at ACE outer steps.
- **LR-COSX with moment-fitted quadrature** (4): Moment fitting is overdetermined (nbf²·C(L+3,3) equations for nbf² unknowns). The error is dominated by sharp core products in the r-quadrature.
- **Local ISDF/THC of SR exchange** (3.5): erfc keeps the 1/r singularity, so it is more sensitive to sharp products than `lr_isdf`, not less. Its V^sr route is the N⁴ dense erfc fit.
- **Pole expansion + selected inversion (PEXSI-type)** (3.5): Diagonalization is 5.6 s at C96. Fock fronts in 3D are dense at every reachable size, and the crossover is at more than 10k AOs.
- **Zolotarev + skeletonized nested dissection** (4): The separator slab is most of the system at ≤ 128 waters, so ranks measured there say nothing about the asymptotic exponent.
- **Warm-started Zolotarev + HSS** (3): Warm start has no mechanism. ΔF is full rank, and selected inversion needs a fresh factorization each time.
- **SCDM in place of Boys** (2.5): Already published in AO form (Fuemmeler–Damle–DiStasio 2021). It cannot shrink 3D domains, and Boys (9.9 s at C96) is not the blocker.
- **ω-ladder multilevel summation for J and V_ne** (4.5, near miss): About 10M tile FFT points per carbon at L = 7–8. The analytic erfc top shrinks at most 4–5× (SR-J partners fall only 1.9× from ω = 0.3 to 1.0). Test A, counting quartets against ω_L, would settle it in minutes if wanted.
- **Gaussian-geminal t-quadrature with 4-index integrals** (2): LinK survivors are limited by the D range, not the kernel's range, so low nodes screen like erf. The erf(ω_s r)/r remainder is left unsolved. This differs from shortlist #2, which avoids 4-index integrals entirely.
- **Erf-metric per-domain ISDF** (4): Hits the same 3D domain wall as `lr_local_k`, and its setup cost was dominant in `lr_isdf`.
- **Soft-pair XC on the ω_J grid** (2): At h = 1.0, p_c ≈ 0.13–0.27, and no def2-SVP pair qualifies. The XC N^2.2 comes from the Becke all-atom-pair loop.
- **FTC split by pair exponent for SR J** (1.5): Same p_c problem. Diffuse-pair quartets are still needed for K in the fused pass.
- **Two-level complementary aux (coarse global + local residual)** (4): The coarse 3-index tensor with diffuse P is dense (N³, about 11 GB at C96), and CABS orthogonalization delocalizes the residual.
- **Pair-natural auxiliaries** (4): Diagonal pairs carry charge and about 99% of E_LR, so W inherits the M_i reach. Compressing one pair density is rank 1 and saves only the small solve.
- **H²/CLR erf-metric global fit** (4): Compresses V, which is not the cost. The cost is B and V⁻¹B, and the truncation error is amplified by cond(V).
- **Fast direct solver on the augmented erf system** (2): The number of selected entries equals the erf LinK quartet count, and each costs more than an integral.
- **Fitted-XC (ADFT) cheap model** (1): XC evaluation is already linear (7.3 s at C96). The N^2.2 Becke build is still paid at every anchor.
- **Second-kind shifted metric** (2): λ > 0 can only raise the error at a fixed domain. ℓ(λ) is pinned near 1/ω, and λ = 0 is the already-measured `pari_R`.
- **Muffin-tin + uniform interstitial XC** (2): The interstitial contains 1s tails and needs h ≈ 0.1 bohr, which is 8–15× the Becke points. The target can already be fixed with SSF.
- **H² ghost-centre proxy tail for the local fit** (4): The one-centre proxy expansion hits ω·r ≈ 1 (residual about 0.3 at L = 2), and the μ side is unchanged.
- **H-matrix Newton–Schulz sign iteration for D and S^−1/2** (3): Block-sparse already wins for gapped systems. The crossover is at 1e4–1e5 nbf, and diagonalization is not a bottleneck.
- **H-matrix orbital Hessian** (3): The SR-exchange response sits in the near blocks, a costly 4-index object. Far-field compression helps only the Coulomb part, which was never the problem.
- **Heat-kernel contact asymptotics for the erfc tail** (2.5): k²/4T² ≈ 10–100 for tight products. The measured HJS-PBE miss of 86% shows that SR-K response is not local.
- **Tucker-cross XC** (1.5): XC evaluation is already linear, and the N^2.2 is the Becke loop.
- **Smoothed-side maxvol skeleton on the fixed-rank manifold** (3.5): The rank is about the Nyquist count of the box, so a fixed band-limited grid does the same without depending on D.
- **Per-factor k-quadrature** (6, merged): Per-factor k-sets make the pair FTs unshareable. The fix is a global k-set, which turns it into HPX (#1).
- **Moving exchange split Ω_K** (1.5): SR survivors fall only as Ω^−0.6 (measured with `beyond_k` `srj_count`) while quadrature cost grows as Ω³.
- **PCG robust fit with a certified energy-norm error** (2.5): The erf metric and the RHS have 1/R tails, so Krylov iterates are dense and the method is O(N²). The survivable piece, PCG instead of Cholesky for the global fit, is known (Grajciar 2015).
- **Wendland Schur-product tapering of D** (1.5): Wendland functions are not flat at the origin, so the electron loss is first order and extensive, and super-extensive in J. Few_builds' wander comes from value screening, not from D truncation.

**Not scored.** The critique inputs had no verdict for these six clusters. They need a pass before they can be ranked:
- distance-switched LR exchange (erf near field, Coulomb multipole far field, rigorous erfc tail bound);
- anchored linear-response XC on a coarse grid;
- domain-local Brillouin/PAO pseudo-diagonalization;
- band-pass erf decomposition (three-band split, attenuation ladder);
- Chebyshev kernel-interpolation H² for exact erf exchange, which is close to #4 and to the "fixed band-limited grid" argument above;
- per-pole Combes–Thomas local resolvents.

---

## Recommended order

1. **HPX (#1) first, with t-quadrature Gram (#2) stage 0 in the same harness.** Both directly attack the open problem: fit-free LR exchange whose cost does not depend on the 3D domain size. Both are PSD by construction and need no ferric changes to prototype. HPX does not even need LMOs in its dense form. Start with the window positivity check and the error-per-water flatness test on 8/16/32 waters; it is cheap. Its output is K or W, which plugs straight into the ACE scaffold already running, so a pass composes with ACE immediately.

2. **The shared pair-statistics pass (stage 0 of #3), run alongside.** It takes minutes, involves no FFT, and uses the cached W16/W32/W64 densities. It decides #3 by itself and also gives the n_dom and sparsity numbers that #1's sparse projection and #2's n_dom kill criterion need.

3. **Cheap-SR-model ideas (#5–#8): wait for ACE and the CSB ket-pruning fix.** ACE's final exact-build count is the bar they must beat. The pruning fix changes the LinK cost that every quartet-count kill criterion compares against. After both land:
   - run #6's response-only arm comparison (no SCF);
   - run #5's secant on the defect, which is the only one of the four that composes with ACE rather than competing with it.

   Skip #8 unless the stored-integral memory count passes.

**Separate housekeeping.** Several critiques independently traced the XC grid build's N^2.2–2.5 to the all-atom-pair loop in `ferric-dft/src/becke.rs`. A neighbour-listed SSF partition, already in ferric-pbc, should make it O(N) at grid-error accuracy. That is a proven method, not a research direction, so it belongs as its own PR rather than a prototype. Diagonalization (5.6 s at C96) does not yet justify the pole and H-matrix work.

