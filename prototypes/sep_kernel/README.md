# sep_kernel: separable Gaussian-sum LR kernel with low-rank 1D factors

The question is whether long-range (erf) exchange can be built from x/y/z-separable pieces.
The identity is erf(ωr)/r = (2/√π)∫₀^ω e^{−t²r²} dt. A t-quadrature turns the kernel into a
sum of Gaussians, and each Gaussian factorizes into x, y and z. The 4-index LR integrals then
become Σ_k w_k Π_d I^{(k,d)}. If each 1D two-electron factor I^{(k,d)} has low numerical rank
that does not grow with system size, K could be built by contracting three 1D factorizations.
All tests use ω = 0.3 bohr⁻¹ and def2-SVP.

## Verdict

**Refuted at question 2.** The quadrature is fine: about 19–35 Gaussians reach 1e-8 relative
error pointwise to 100 bohr, and 7–8 reach the energy-level accuracy already measured in
`hpx`. The 1D factor, however, has a rank that grows linearly with the molecule's extent along
that direction:

- At t = ω and 1e-8, the chain-axis rank is 47, 84 and 159 for C16, C32 and C64. That is about
  1.0 per bohr, and the slope is ∝ t.
- In water clusters all three directions grow. The 3D product rank r_x·r_y·r_z at t = ω grows
  like the bounding volume: 15 456, 26 100 and 33 635 for W16, W32 and W64.
- That is 4.7–8.5× the def2-universal-jkfit auxiliary count for the same system.

So the separable representation is a uniform-resolution basis (about one function per bohr per
direction at t = ω). In effect it is a coarse grid in disguise, and the rank count is exactly
the Landau–Pollak/Slepian count of a Gaussian-band-limited signal on length L. Used globally,
it is a density-fitting basis 4–8× larger than jkfit, so the K build inherits RI-K's N⁴. Used
locally, it reduces to the local smoothed-grid routes `lr_grid`, `hpx` (t-quadrature stage 1)
and `pair_poisson`, which are already refuted or shelved. Question 3 (operation counts) was not
run, as instructed; a dense estimate is given below.

**Novelty: none for the core idea.** Badreddine, Chollet and Grigori (arXiv 2210.13069, 2022)
already use this method for the long-range erf two-electron tensor. They apply Gauss–Legendre in
t, x/y/z separability of each Gaussian, Chebyshev interpolation of the 1D factors, and SVD/KR
compression. Their tests use molecules of up to 250 basis functions and the long-range Coulomb
matrix. Khoromskaia and Khoromskij's tensor-structured Hartree–Fock does the same for full 1/r
exchange on 3D Cartesian grids. Using it specifically for the LR K of large range-separated
hybrid calculations has not been published as far as this search found. The measurement here
explains why: the rank is extensive.

## Q1: quadrature points (`quad.py`, `quad_r100.py`, `quad.log`, `quad_r100.log`)

The target is the maximum pointwise relative error of the Gaussian sum against erf(ωr)/r. It is
measured on r ∈ [0, R] using 6000 linear plus 2000 geometric points (4000 + 1000 at R = 100).
Each entry is the smallest number of Gaussians that reaches the tolerance. "+tail" rules add a
moment tail for t < t₀, with up to three terms: a constant kernel (charge × charge), r₁₂², and
r₁₂⁴.

| R (bohr) | tol | GL in t (= GL in s, t = ωs) | GL in u, s = u² | log grid (GL in ln s) + tail | fitted exp-sum (upper bound) |
|---|---|---|---|---|---|
| 20 | 1e-6 | 12 | 14 | 14 | 6 |
| 20 | 1e-8 | 14 | 17 | 21 | 10 |
| 20 | 1e-10 | 16 | 21 | 28 | 16 |
| 50 | 1e-6 | 20 | 22 | 21 | 9 |
| 50 | 1e-8 | 25 | 27 | 29 | 16 |
| 50 | 1e-10 | 28 | 32 | 38 | – |
| **100** | 1e-6 | 29 | 28 | 24 | 12 |
| **100** | **1e-8** | **35** | **35** | **35** | **19** |
| 100 | 1e-10 | 42 | 42 | 47 | not run (fit too slow; > 19) |

Notes on the rules:
- The substitution t = ωs is only a rescale, so plain Gauss–Legendre on [0, ω] is the baseline.
  GL clusters nodes at the endpoints, and that is enough for the narrow e^{−t²r²} peak at t → 0.
- Log grids do not beat GL here. Unlike 1/r, the erf part has no r → 0 singularity, so the
  t → ∞ end that makes 1/r need a log grid does not exist.
- The trapezoid in ln s (`log_tr`) never reached 1e-6 within 80 nodes, because the integrand is
  not periodic at s = 1.
- The fitted column comes from a positive-weight least-squares fit started from the log grid
  (`quad.opt_fit`, not true minimax), so it is an upper bound on the optimal count.
- The Braess–Hackbusch rate for 1/x on [1, R′], ~16·exp(−π²k/ln 8R′) with R′ = ωR_max = 30,
  predicts about 12 terms for 1e-8. The fitted 19 is consistent with that order.

**Do small-t terms reduce to multipoles?** Yes:
- Every log-grid optimum chose the full three-term moment tail below t₀ = ω·e^{−3.5…−5.5}
  (t₀ ≈ 0.001–0.009).
- In Q2, the 1D rank at t ≤ 0.005 is 3–9 (9 only for the 152-bohr C64 chain at t = 0.005,
  where t·L ≈ 0.76): polynomials of degree ≤ 2–8 in each direction.
- Below t ≈ 0.005 the terms are therefore charge, dipole and second-moment (r²) couplings of the
  pair densities.
- Above that, they are not multipoles over a 100-bohr molecule.

**For energies**, the r range is cut off by the density matrix, not by 100 bohr. `hpx`'s
t-quadrature stage 0 found 7 GL nodes exact to 3e-5 µEh at C8 and W8. The quadrature is
therefore never the bottleneck: about 8 nodes cover the energy and 19–35 the kernel pointwise.

## Q2: rank of the 1D factor (`rank1d.py`, `results_rank.jsonl`, `summarize_rank.py`)

The 1D factor is I^{(t,d)}_{ab} = ∫∫ ρ_a(x₁) e^{−t²(x₁−x₂)²} ρ_b(x₂).
- a and b run over every distinct 1D primitive-pair density ρ = (x−A)^i e^{−α(x−A)²}
  (x−B)^j e^{−β(x−B)²} along direction d that occurs in a 3D primitive pair with overlap
  prefactor > 1e-12.
- Cartesian powers 0..l are used; the spherical span is the same.
- The pair counts are in the table (1 000–113 000 per direction).

How the rank is computed:
- The factor is exact through the Gaussian semigroup:
  e^{−T(x₁−x₂)²} = √(4T/π) ∫ g(x₁−s) g(s−x₂) ds, with g(z) = e^{−2Tz²}.
- Hence I = √(4T/π)·U Uᵀ, where U[a, s] = (g ∗ ρ_a)(s) is closed form and smooth.
- Rows are scaled to diag(I) = 1. A rank-r truncation then errs by at most λ_{r+1} in every
  entry, relative to √(I_aa I_bb). The rank is the number of eigenvalues above tol.
- Every entry was re-run at half the s-spacing and agrees, so the grid does not limit the rank.

Validation (`validate.py`): Π_d I^{(t,d)} integrated over t with 40 GL nodes reproduces pyscf's
erf ERIs (`with_range_coulomb(0.3)`, decontracted def2-SVP, Cartesian, water dimer). Over 143
random primitive quartets the maximum normalized difference is 1.95e-12 (median 2e-15).

**Rank at tol 1e-8.** "ext" is the extent in bohr along that direction.

| system | dir | ext | 1D pairs | t=0.3 | 0.2 | 0.1 | 0.05 | 0.02 | 0.005 | 0.001 |
|---|---|---|---|---|---|---|---|---|---|---|
| water6 | x | 8.4 | 4 400 | 17 | 13 | 9 | 7 | 6 | 4 | 4 |
| W16 | z | 18.9 | 18 175 | 28 | 20 | 13 | 9 | 7 | 5 | 4 |
| W32 | x | 21.0 | 45 034 | 30 | 22 | 14 | 10 | 7 | 5 | 4 |
| W64 | x | 25.3 | 110 220 | 35 | 25 | 16 | 11 | 8 | 5 | 4 |
| C16 | x (chain) | 38.7 | 25 992 | 47 | 34 | 20 | 13 | 9 | 6 | 4 |
| C32 | x (chain) | 76.4 | 55 080 | 84 | 59 | 33 | 20 | 12 | 7 | 5 |
| C64 | x (chain) | 151.7 | 113 256 | 159 | 110 | 59 | 33 | 17 | 9 | 6 |
| C16/C32/C64 | y | 4.1 | 2 301 | 14 | 11 | 8 | 6 | 5 | 4 | 3 |
| C16/C32/C64 | z | 3.4 | 1 042 | 12 | 10 | 7 | 6 | 5 | 4 | 3 |

The tables for every direction at 1e-6, 1e-8 and 1e-10 are printed by `summarize_rank.py`.

Rank growth along the chain from C32 to C64, in rank per bohr:

| tol | t=0.3 | 0.2 | 0.1 | 0.05 | 0.02 |
|---|---|---|---|---|---|
| 1e-6 | 0.89 | 0.62 | 0.32 | 0.16 | 0.08 |
| 1e-8 | 0.99 | 0.68 | 0.35 | 0.17 | 0.07 |
| 1e-10 | 1.08 | 0.72 | 0.37 | 0.19 | 0.08 |

What the growth means:
- The rank is linear in length, with a slope ≈ 3.3·t per bohr at 1e-8.
- It depends only weakly (√log) on the tolerance.
- This matches the degrees-of-freedom count of a function band-limited by the factor's Fourier
  symbol e^{−k²/4t²}: L·2t√ln(1/ε)/π = 2.7·t·L at 1e-8.
- The narrow directions (y, z of the alkanes) stay at 12–14, as expected.

**The 3D product rank r_x r_y r_z** is the number of separable functions per t-node:

| system | N_ao | jkfit aux | t = 0.3, 1e-6 | t = 0.3, 1e-8 | t = 0.3, 1e-10 | t = 0.1, 1e-8 | t = 0.02, 1e-8 |
|---|---|---|---|---|---|---|---|
| W16 | 384 | 1 808 | 10 080 | 15 456 | 21 762 | 1 716 | 252 |
| W32 | 768 | 3 616 | 17 576 | 26 100 | 35 937 | 2 744 | 343 |
| W64 | 1 536 | 7 232 | 22 599 | 33 635 | 45 084 | 3 136 | 392 |
| C16 | 394 | 1 812 | 4 620 | 7 896 | 12 480 | 1 120 | 225 |
| C32 | 778 | 3 588 | 8 360 | 14 112 | 22 080 | 1 848 | 300 |
| C64 | 1 546 | 7 140 | 15 730 | 26 712 | 41 520 | 3 304 | 425 |

The product rank grows linearly in N in both geometries. In the 64-water cluster it is still
growing with the bounding volume: the cluster is not yet bulk, and the ratio to jkfit falls from
8.5 to 4.7 only because the fixed ±9/√(2t²) margin is amortized. Only the small-t nodes
(t·L ≲ 1) have nearly constant rank, and those are the multipole terms of Q1.

## Q3: not run (Q2 failed)

A dense estimate shows the size of the problem. Take the occupied form
K_μν = Σ_k Σ_i Σ_g W^{k,i}_{μg} W^{k,i}_{νg}, with W = V C and g running over the
r_x r_y r_z product functions. Its contraction costs 2·n_occ·N_ao²·N_g flops for the t = ω node
alone, which at W64 is 2·320·1536²·33 635 ≈ 5e13. A whole K build would be about 1000 s at
50 GFLOP/s, against exact erf LinK's 195 s.

Making it cheaper requires locality in g. Each pair (μ,i) would touch only the g near it, which
turns the representation into a local Gaussian-smoothed grid at about 1 bohr spacing. That is
the setting of `hpx` t-quadrature stage 1 (n_dom = 581 AOs at W32) and `lr_local_k` (3D domains
too large), so it gives no new route.

## Literature check

**(a) Separated / tensor-structured exchange in Gaussian bases.**
- Khoromskaia, "Computation of the Hartree–Fock exchange by the tensor-structured methods",
  CMAM 10 (2010), doi:10.2478/cmam-2010-0012.
- Khoromskaia, Andrae and Khoromskij, MPI-MIS preprint 4/2012 (Fock operator in a general
  basis).
- Khoromskaia, "Black-box Hartree–Fock solver by tensor numerical methods", MPI-MIS preprint
  90/2013.
- The review: Khoromskaia and Khoromskij, PCCP 17 (2015), arXiv 1504.06289.

These papers use canonical/Tucker separated formats on 3D Cartesian grids for Gaussian-basis
HF. They note that the density's rank grows, and they use canonical-to-Tucker reduction. This is
the same structure as here, with the grid made explicit.

**(b) Exponential or Gaussian-quadrature splitting of erf or 1/r.**
- Beylkin–Monzón and Braess–Hackbusch exponential sums for 1/r.
- Gauss–Legendre Gaussian expansions of 1/r for exact exchange in the nuclear-physics HFODD code
  (arXiv 0903.1020).
- A 51-term Hackbusch fit of 1/r to below 1e-9 (arXiv 2303.11370).
- A Remez sum-of-Gaussians fit of erfc for screened exchange holes (arXiv 1210.8233).
- Gill and coworkers' resolutions of the Coulomb operator, which use spherical Bessel functions
  rather than Gaussians.

**(c) LR part of range-separated hybrids specifically.**
- Badreddine, Chollet and Grigori, "Factorized structure of the long-range two-electron integrals
  tensor and its application in quantum chemistry", arXiv 2210.13069.
- They write erf(ω‖x−y‖)/‖x−y‖ through the same t-integral with Gauss–Legendre nodes. They use
  the x/y/z product of each Gaussian, 2D Chebyshev interpolation of the 1D kernel, SVD/Khatri–Rao
  compression and an FMM alternative.
- Their test systems are NH₃, CO₂ and glycine-sized peptides (N_b ≤ 250, cc-pVDZ), and they
  report the long-range Coulomb matrix and compression rates, not large-system exchange.
- Their compression rates are 75–86% at N_b = 175. The rank-versus-length behaviour measured
  here is what limits that scheme in larger systems.

**Novelty:** none for the method. The new content here is the measurement: the separable rank
is extensive (≈ 3.3·t rank per bohr per direction at 1e-8), so the scheme cannot beat LinK in 3D.

## Tunable parameters

- **t-quadrature:** about 8 GL nodes reach the energy level (hpx); 35 GL nodes or about 19
  fitted Gaussians reach 1e-8 pointwise to 100 bohr. Nodes below t ≈ 0.005 can be replaced by a
  three-term moment tail (charge, r², r⁴).
- **Rank tolerance:** 1e-6 to 1e-10 changes the rank by about ±15%. The √log dependence offers
  no rescue.
- **Pair cut:** 1e-12 overlap prefactor. This sets only which 1D pair densities enter; the rank
  is set by extent, not by pair count.

## Limits

- Ranks are for primitive 1D pair densities. Contraction mixes primitives across all three
  directions, so a contracted pair's 3D rank is not lower than the primitive product rank.
- The rank is a global measure over the whole molecule. A hierarchical (block-local) rank is
  bounded per window, but that is the local-grid method of Q3, not new.
- No ferric code was used beyond the bundled geometries. pyscf provided the basis data and the
  erf ERI cross-check.
- **ferric feature gap:** ferric's `jk` takes only Coulomb, erf and erfc kernels. It has no
  general Gaussian-kernel (e^{−t²r²}) ERI, which a production version of any t-quadrature route
  would need. The `hpx` README noted the same gap.

## Files

- `quad.py`: the quadrature rules and sweep for R = 20, 50 and 100. The full sweep is slow
  because of the fits, so its output is the table rows in `quad.log`.
- `quad_r100.py`: a faster run at R = 100 only (`quad_r100.log`, `results_quad_r100.jsonl`).
- `rank1d.py`: the 1D rank measurement (`results_rank.jsonl`, `rank.log`).
- `summarize_rank.py`: prints the rank tables.
- `validate.py`: the separable form against pyscf erf ERIs.

Environment: 1 BLAS thread, single process, peak RSS below 1 GB. The whole rank sweep (7 systems, 7 t values,
h and h/2) took about 5 minutes; C64 along the chain took 41 s.
