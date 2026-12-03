# Subspace-projected coupled cluster across geometry and nuclear charge (prototype, idea #8)

VERDICT: **GO on the brainstorm's accuracy, certificate and alchemical criteria; PARTIAL on the speed claim**
(see Verdict). Every number below comes from a script in this directory; `results/summary.md` is the
machine-generated table dump, `results/*.json` the raw per-point data.

## What was built
Reuses `../learned-cc/lcc.py` (numpy spin-orbital T1-dressed CCSD, verified against ferric `run_ccsd`
to 1e-9) with the same exact-ERI / frozen-core setup (`sscc.Problem`; 6-31G, 1 frozen core for H2O,
2 for N2; cc-pVDZ for one H2O scan). Oracle at every test point = converged CCSD of the same
equations (not FCI, not (T)): the question is how well the subspace reproduces CCSD.

| file | role |
|---|---|
| `ad.py`, `sscc.py:res_ad` | 100-line reverse-mode autodiff over einsum; the CCSD residual re-written for it (matches `lcc.residuals` to 4e-15) |
| `sscc.py:lagr_grad/solve_lambda` | CCSD **Lambda** equations as `dL/dT = 0`, L = E + <Lambda\|R>, Jacobi+DIIS on the AD gradient |
| `sscc.py:procrustes_rotations/transport` | snapshot amplitudes -> new orbital frame: per-block (occ, virt) orthogonal Procrustes (polar factor of C_k^T S_new C_new) applied to T1/T2 |
| `sscc.py:galerkin` | K x K Newton on `F_j(c) = <Lambda_j\|R(sum_k c_k T_k)> = 0` (Jacobian by forward differences along the K snapshot directions, or Broyden from the previous scan point); `mode="amp"` projects on T_j instead (ablation) |
| `sscc.py:cardinal` | start vector c0(x): Lagrange polynomial (1D) / cubic-RBF + linear (2D) cardinal weights, c0(x_k)=e_k |
| `experiment.py`, `cert_c0.py`, `alch_experiment.py`, `alch.py`, `summarize.py`, `timing.py`, `checks.py` | drivers |

## Verification (`python checks.py`, output in `checks.out`)
1. AD residual == `lcc.residuals` (w=1): 3.6e-15 (E), 3e-17 (R1), 1.1e-16 (R2).
2. AD gradient of L vs central finite differences along a random direction: 5.7e-10 abs.
3. **Lambda is correct**: for a random one-body perturbation V of the MO Hamiltonian (orbitals frozen),
   dE/dlam of converged CCSD by finite differences = 0.177417313 (lam=1e-4) vs the Lagrangian
   first-order formula with the solved Lambda 0.177417596 (diff 2.8e-7, scales as lam^2: 2.8e-5 at 1e-3);
   with Lambda=0 the difference is 6.9e-2. |dL/dT| at the solution 2.2e-10.
4. Transport: H2O r+0.01 A: T2 rms difference to the new converged T2 drops 4.3e-3 -> 5.3e-5 after
   Procrustes; E(transported T) is 0.79 mEh from converged vs 120 mEh without transport.
5. Alchemical setup: at lam=0 my own RHF+frozen-core path reproduces ferric N2 6-31G CCSD E_corr to 7e-11.

## Method notes
* Pairing is the standard one: `<L|R> = sum L1 R1 + 1/4 sum L2 R2` over full antisymmetric tensors.
* **Anything in span(Lambda_j) has zero Galerkin pairing with R(T*)**, so the Galerkin solution cannot
  certify itself: with the left subspace Lambda~ = sum d_j Lambda_j, `Lambda~ . R(T*) = sum d_j F_j = 0`.
  A certificate needs a Lambda outside the span. Two were tried, both for the error `E_exact - E(T*)`:
  * `exactL`: Lambda from the converged CCSD at the test point (validates the theory, not usable);
  * `cheap`: Lambda(c) = sum c_k Lambda_k, then **one Jacobi step of the Lambda equations at T*** (one reverse sweep,
    about 3 builds), certificate = <Lambda_cheap | R(T*)>.
* **Finding that was not in the brief: the bivariational (Lagrangian) energy at the interpolated point is
  already the product.** With `T(c0) = sum c0_k T_k`, `Lambda(c0) = sum c0_k Lambda_k` and ONE residual
  build, `E_L = E(T(c0)) + <Lambda(c0)|R(T(c0))>` is second order in both errors (`cert_c0.py`); its
  correction term is also the error certificate for E(T(c0)). No Galerkin solve is needed.


## Experiments (reproduce: `export OPENBLAS_NUM_THREADS=1; source /home/user/ferric-ml/env.sh`, then from this directory)
`python checks.py`; `python experiment.py <scan> K...` for scan in h2o_stretch (0.85-1.25 A, 104.52 deg),
h2o_bend (85-125 deg, r=0.9572), h2o_2d (r 0.88-1.12 x angle 95-115, 6x5 grid; snapshots at corners/centre),
n2_stretch (1.00-1.30 A), h2o_wide (0.80-1.80 A, beyond the brief), h2o_stretch_ccpvdz (10 points);
`python experiment.py h2o_stretch 4 sign|none|loc` (alignment ablations); `python cert_c0.py <scan> K...`;
`python alch_experiment.py`; `python timing.py`; `python summarize.py > results/summary.md`.
30 test points per scan (cc-pVDZ: 10), strictly inside the snapshot range except the alchemical extrapolation.
Snapshots (T and Lambda) cached under /home/user/ferric-ml/ms-subspace-cc/cache.
Errors are `E_method - E_CCSD(converged)` in mEh; "builds" = residual evaluations (one E+R1+R2 build).

## Headline numbers (max |error| over the 30 test points, mEh; full tables in the appendix)
| system | K=3 | K=4 | K=5 |
|---|---|---|---|
| H2O stretch: nearest snapshot / c0 interpolation (1 build) / Galerkin | 8.7 / 0.093 / 0.0014 | 5.5 / 0.0084 / 0.00002 | 4.3 / 0.0013 / 0.00000 |
| H2O bend | 0.60 / 0.018 / 0.0008 | 0.46 / 0.015 / 0.00001 | 0.34 / 0.0015 / 0.00000 |
| H2O 2D (r x angle) | 10.0 / 0.72 / 0.069 | 8.3 / 0.60 / 0.050 | 9.7 / 0.27 / 0.0026 |
| N2 stretch | 14.2 / 0.049 / 0.0012 | 8.8 / 0.0069 / 0.00001 | 6.7 / 0.0027 / 0.00000 |
| H2O stretch cc-pVDZ (10 pts) | 12.6 / 0.77 / 0.029 | 7.1 / 0.17 / 0.0008 | 4.3 / 0.047 / 0.00001 |
| H2O wide 0.8-1.8 A | 31.8 / 1.38 / 0.26 | 21.9 / 0.18 / 0.011 | 17.5 / 0.057 / 0.0011 |
| N2 -> CO, extrapolation lam<=0.75 -> (0.75, 1.0] (CO is the last point) | 8.4 / 0.014 / 0.055 | 8.4 / 0.13 / 0.0040 | 8.4 / 0.038 / 0.0002 |
| N2 -> CO, interpolation lam in (0,1), 6-31G | 9.3 / 0.061 / 0.0057 | 6.4 / 0.022 / 0.0001 | 4.9 / 0.0037 / 0.00003 |

(K=6 values and the Lambda-vs-amplitude Galerkin columns are in the appendix.) Cost per test point:
* conventional CCSD (DIIS) from the transported nearest snapshot needs 3.3-4.2 builds to be within
  0.1 mEh, 13-18 to converge residual 1e-9 (from MP2: 4-5.5 and 13-18);
* c0 interpolation: 1 build (it is the energy evaluation itself);
* Galerkin, Newton with finite-difference Jacobian: 5-10 builds to full convergence (K+1 per step);
  the first iterate within 0.1 mEh is the c0 point (1 build) except in 2D K=3..5 (3-6 builds) and wide/cc-pVDZ K=3,4;
* Galerkin, Broyden with the Jacobian carried over from the previous scan point: 2-6 builds on 6-31G
  but 13-21 on cc-pVDZ K=5 and wide scans (the carried Jacobian goes stale). Not robust: do not rely on it;
* one-build Lagrangian energy `E(T(c0)) + <Lambda(c0)|R(T(c0))>`: max error 0.002 / 0.00004 mEh (H2O stretch K=3/4),
  0.0009 / 0.00001 (bend), 0.11 / 0.07 / 0.017 (2D K=3/4/5), 0.0013 / 0.00001 (N2), 0.087 / 0.0046 / 0.00017 (cc-pVDZ K=3/4/5).

## Certificate (does <Lambda,R> track the true error?)
* At the converged Galerkin solution the exact-Lambda certificate `<Lambda_*|R(T*)>` equals `E_exact - E(T*)` to
  within 0-4% (median ratio 1.00 in every scan, 100% of points with |err| > 1 nEh inside 3x): the
  second-order bivariational statement holds numerically.
* The usable cheap certificate (interpolated Lambda + one Jacobi step) is within 3x at 100% of points
  (median 0.72-0.88: it under-estimates by 12-28%, never by 3x) on H2O stretch/bend/2D, N2, wide and cc-pVDZ; below ~1e-9
  Eh it is noise-dominated and is not meaningful (K>=5 on 6-31G rows with n < 5 points).
* The one-build certificate `<Lambda(c0)|R(T(c0))>` (no Galerkin) is within 3x at 29/30 (2D K=3), 30/30 (2D K=4,5),
  29/30 (2D K=6, one sign flip: ratio -0.25) and 100% elsewhere; median 0.88-1.04 (cc-pVDZ K=3: range 0.55..1.67).
* What does NOT work: certifying inside the Galerkin span (identically zero), see Method notes.
* Caveat: this tests the *interpolation regime*, where errors are tiny and second order is exact-ish; the
  certificate was not stress-tested on a failing subspace (wide K=3 error 0.26 mEh has ratio 0.72, still fine).

## Ablations
* Lambda vs amplitude projection (`<T_j|R>`): similar accuracy; Lambda is better on most rows (e.g. N2 K=4
  0.00001 vs 0.0002; alchemical extrapolation K=3 0.055 vs 0.15, K=5 0.0002 vs 0.0006; 2D K=8 0.00008 vs 0.00023)
  but worse in a few (H2O bend K=3 0.00077 vs 0.00063; wide K=3,5 0.26/0.0011 vs 0.21/0.0009; N2 K=3 0.0012 vs 0.0007).
  The Lambda projection is therefore not what buys the accuracy; Lambda earns its keep in the certificate/Lagrangian energy.
* Galerkin is not always better than plain interpolation: alchemical extrapolation K=3 (0.055 vs 0.014 for c0) and K=4 is better (0.004 vs 0.13).
* Orbital transport (K=4, max error c0 / Galerkin, mEh): Procrustes 0.008 / 0.00002 (H2O), 0.007 / 0.00001 (N2); localized-orbital
  pairing (Boys + Hungarian, `localized_rotations`) identical on H2O (0.008 / 0.00002) but **fails on N2: 117 / 43 mEh**
  (degenerate pi bonds localize arbitrarily, so the pairing is discontinuous; I did not try to repair it);
  sign flips of canonical orbitals only: 72 / 53 (H2O), 216 / 229 (N2); no alignment: 147 / 158 (H2O).
  Since the polar factor is covariant under independent orthogonal rotations of both frames, localizing and then taking the polar
  factor would equal canonical Procrustes; only the discrete-pairing variant differs. Orbital-frame transport is the
  fragile step in principle (the brainstorm's objection), but block-Procrustes was continuous in every scan here.

## Timings (`python timing.py`, shared machine, indicative)
H2O 6-31G: SCF+AO2MO 0.22 s, full CCSD 0.16 s (16 iterations), one residual build 6.7 ms, transport 0.8 ms.
N2: SCF+AO2MO 0.23 s, full CCSD 0.93 s (18 iterations), one build 39 ms. So in these tiny bases the per-point
wall time saved is only the CCSD part: about 2x for H2O and about 4x for N2 (c0 + Lagrangian energy = 1 build);
integrals/SCF are untouched, exactly the strongest objection of the brainstorm. Lambda from the AD solver costs ~1 s (H2O 6-31G)
and ~25 s (H2O cc-pVDZ) per snapshot, paid once.

## Novelty position / literature
Checked by web search 2026-12-03 (verified = the arXiv/abstract page was opened or the search result stated authors+title):
* Frame, He, Ipsen, Lee, Lee, Rrapaj, "Eigenvector continuation with subspace learning", PRL 121, 032501 (2018), arXiv:1711.07090. **Verified.**
  (Note: my brief's guessed author list was off; these are the authors on the PRL.)
* Ekstrom & Hagen, "Global sensitivity analysis of bulk properties of an atomic nucleus", PRL 123, 252501 (2019), arXiv:1910.02922. **Verified**:
  introduces subspace-projected coupled cluster (SP-CC) as non-Hermitian eigenvector continuation, nuclear physics (16O, 1% RMS error vs full CC).
  I read only the abstract/summary; whether they use left-hand states in the projection is **not verified**.
* Mejuto-Zaera & Kemper, "Quantum eigenvector continuation for chemistry applications", Electron. Struct. (2023), arXiv:2305.00060. **Verified title/scope from search**:
  EC for molecular potential energy surfaces in a quantum-computing setting (not coupled cluster, as far as the search snippet shows; not read in full).
* Rath & Booth, "Interpolating many-body wave functions for accelerated molecular dynamics on the near-exact electronic surface", arXiv:2402.11097 (2024; the
  abstract page lists Nat. Commun. 2025 -- publication venue taken from that page, not independently checked). **Verified** abstract: wavefunction interpolation for MD, not CC amplitudes.
* **Closest prior art, not named in the brief:** Schrader & Kvaal, "Accelerated coupled cluster calculations with Procrustes orbital interpolation", arXiv:2212.07928
  (v2 Mar 2023; the page links DOI 10.1063/5.0141145, journal not confirmed). **Verified abstract**: CCSD cluster operator written as a linear combination of
  cluster operators from sample geometries after Procrustes orbital alignment, Gaussian-process weights, used as an initial guess for CCSD. The abstract does not mention
  Lambda, a Galerkin projection, a certificate or nuclear-charge variation (absent from the abstract does not prove absent from the paper).
  Consequence: my `c0` column (amplitude interpolation with Procrustes transport) is essentially their idea with Lagrange/RBF weights in place of a GP; it is NOT new.
* The CCSD Lagrangian / bivariational functional (Arponen; Helgaker-Jorgensen Lambda formalism) is textbook; I did not search for it. What I could not find in the searches
  is molecular SP-CC with a Lambda-based Galerkin projection, a one-build Lagrangian-energy certificate from interpolated T and Lambda, or alchemical (nuclear-charge) snapshots.
  "Possibly open" stands, with the caveat that three or four searches are not a literature review.

## Verdict against the brainstorm's criteria
GO required: max error <= 0.1 mEh over the interpolation range with K <= 5 and <= 3 residual builds per point; certificate within 3x; N2 snapshots predict CO within 1 mEh.
* Accuracy: met with K=3 on H2O stretch (0.0014 Galerkin / 0.002 with the one-build Lagrangian energy), bend, N2 and cc-pVDZ (0.029); H2O 2D needs K=4 (0.05) or the Galerkin at K=3 (0.069 mEh, 3.7 builds to reach <0.1 with FD Newton). **PASS.**
* Builds: the one-build Lagrangian energy meets the 0.1 mEh target at K>=3 on all 1D scans and K=3,4 in 2D (0.11 at K=3 is marginal; K=4 gives 0.07); Galerkin to convergence takes 5-10 builds
  with an FD Jacobian (fails <=3) unless one stops at the c0 iterate or uses the loose `|F|<1e-5` stop (1-3.3 builds on the 6-31G scans except h2o_wide where it is 5-11, up to 6.7 on cc-pVDZ K=4). **PASS only via the Lagrangian/c0 route.**
* Certificate: median 0.72-1.04, all points inside 3x except 2 points (2D K=3 and K=6) for the one-build version. **PASS** (interpolation regime only).
* Alchemical: N2 snapshots at lam in [0, 0.75] predict CO within 0.055 (K=3), 0.004 (K=4), 0.0002 (K=5), 0.00001 (K=6) mEh by Galerkin; c0 alone 0.014-0.13. **PASS** (same basis on both centres, fixed R=1.12 A,
  frozen 1s cores, E_corr only; HF reference is recomputed exactly at each lam, which is cheap and part of the per-point cost).
Overall **GO on the stated criteria**, with these honest limits on what it shows:
1. The speed claim is PARTIAL: ~4x fewer residual builds than DIIS-CCSD from a good guess to reach 0.1 mEh and >10x to reach the 1e-3 mEh level, but SCF + integral transformation per point is untouched
   and, at 6-31G sizes, comparable to the CCSD solve it replaces (see timings). No benchmark in a basis where CCSD dominates (cc-pVTZ+) was run.
2. The headline is the cheap Lagrangian energy; the K x K Galerkin Newton solve adds cost and robustness problems (Broyden stale-Jacobian blow-ups, non-monotone vs c0 in one alchemical row) for gains that are only needed when c0 is poor.
3. Not tested: stretched/multireference regimes (H2O to 1.8 A works but still single-reference RHF), (T), open shells, gradients/forces, basis larger than cc-pVDZ, any model-free comparison with FCI, MD along a trajectory.
4. Every oracle is CCSD of the same equations; "error" is subspace error, not CCSD error.
5. Test points sit on the same line/grid as the training points (1D scans) or the grid between corner snapshots (2D); no out-of-plane geometry was tried.

## Productizing in Rust would take
* ferric already has run_ccsd (RI, spatial-orbital, frozen core); needed: expose converged T1/T2 and a spin-adapted Lambda solver (the Lambda equations are the missing piece; AD here was a shortcut and
  its cost is ~3 forward builds per J^T product, so a hand-coded or generated Lambda solve is required for production).
* Orbital transport: C_k^T S C_new per block + polar (SVD of an o x o and v x v matrix), O(n^3), negligible. Needs an active-space convention that keeps the same orbitals in/out of the frozen core and virtual cut at every geometry.
* Snapshot store: T2 and Lambda2 per snapshot (o^2 v^2 doubles each); the one-build certificate evaluates E and R2 once, then two contractions.
* Alchemical: nuclear attraction operator is affine in Z so the Hamiltonian is cheap to build for fractional charges; ferric's Molecule has no fractional nuclear charge, so this needs an AoIntegrals hook (here done via ghost-atom V_A, V_B).
* An RHF restart/guess for the new point (the HF orbitals themselves can be interpolated the same way) would cut the integrals/SCF half of the cost.

## Appendix: machine-generated tables (`python summarize.py`)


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
