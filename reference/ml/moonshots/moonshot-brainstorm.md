# Moonshot method brainstorm for ferric (2026-12-03)

Scope: high-risk / high-payoff method ideas, each with a decisive test that fits one night
(Python/numpy/scipy, 4 cores, 15 GB, 3-5 h per lane, molecules of ~10-100 basis functions).

Grounding in what ferric exposes (checked in `crates/ferric-python/python/ferric/ferric.pyi`):

- FCI oracle for small systems: `run_casci(mol, basis, n_active=<all>, n_elec_active=...)` returns
  `e_total`, `ci_vector` (alpha-strings x beta-strings), `dm1`, `dm2`, `h_active`, `eri_active`.
  Practical ceiling tonight: ~12-14 orbitals with 8-10 electrons (1e5-1e6 determinants).
- `AoIntegrals` (overlap, kinetic, eri, eri3, eri2), `compute_eri3_mo`, `boys_localize`,
  `eval_mo_on_points`, `run_ccsd`, `run_ccsd_t`, `run_casscf`, `run_nevpt2`.
- `ferric.mo.Reference`, `ThreeIndex`, `tensor_program` (traced IR, `to_rust`), `tensor_adjoint`
  (vjp/jvp/FixedPoint), `solvers` (davidson, Diis, solve_linear).
- pyscf is NOT installed. Every oracle below is ferric-native (full-space CASCI = FCI, run_ccsd_t)
  or a hand-written dense reference at tiny size.

Not re-proposed (already tried): F12, transcorrelation, THC, ph-AFQMC, HCI+PT2, oo-pCCD, on-top
basis-set correction, Hylleraas-bracketed ML MP2 amplitudes, adjoint IR machinery itself.

Prior-work notes are from memory; anything marked (?) should be checked before a novelty claim.

Scores: M = moonshot (payoff x surprise), F = feasibility of a decisive result tonight.

---

## 1. Amortized dual certificates: rigorous FCI lower bounds from a predicted Lagrange multiplier  (M 9, F 6)

**Mechanism.** Write the electronic energy as `E = tr(K D)` with `D` the 2-RDM in the antisymmetric
geminal basis (dimension `C(2r,2)`) and `K` the reduced Hamiltonian. For any N-representable `D`,
the maps `Q(D)` (two-hole) and `G(D)` (particle-hole) are affine in `D` and positive semidefinite.
Hence for ANY PSD matrices `Y_Q, Y_G`:

    E_FCI >= min_{D >= 0, tr D = N(N-1)/2} [ tr(K D) - tr(Y_Q Q(D)) - tr(Y_G G(D)) ]
           = c(Y) + N(N-1)/2 * lambda_min( K - A_Q*(Y_Q) - A_G*(Y_G) )

where `A*` are the adjoints of the linear parts and `c(Y)` collects the constants. This is the
Lagrangian dual of the DQG variational-2RDM SDP, but the key observation is that the bound is
rigorous for every PSD `Y`, optimal or not. So an ML model (or a transfer from a neighbouring
geometry) that outputs `Y = L L^T` yields a certified lower bound for the cost of ONE symmetric
eigenvalue problem of size `C(2r,2)`: no SDP solve at inference. The bound is concave in `Y`, so
it can also be polished by a few (sub)gradient steps using the lowest eigenvector. Further cones
(T1, T2, or learned generalized operators `O = sum c a+ a+ a`, each giving `<O+ O> >= 0`) slot in
the same way and can only tighten it. Pair with any variational upper bound (HCI variational
energy, CASCI) to get a two-sided rigorous bracket on E_FCI in the given basis.

**Why a big deal.** Rigorous lower bounds are the missing half of quantum chemistry; v2RDM gives
them but costs an r^6 SDP with hundreds of iterations. An amortized dual turns it into a one-shot
certificate, and makes "ML with a guarantee" literal: a bad prediction gives a loose bound, never
a wrong one. Lower bounds on energy differences, basis-set-independent certification of any
method's output, and automatic strong-correlation detection (bracket width) follow.

**Strongest objection.** DQG bounds are loose for molecules beyond minimal bases (10-30 mEh without
T2), and looseness is in the cone, not the dual, so amortization cannot fix it. T2 costs r^9. Also
the optimal dual may be non-smooth in geometry (degenerate lowest eigenvalue at the optimum is
generic for SDP duals), hurting transfer.

**Decisive experiment.** Systems: H4, H6 chain/ring, LiH, H2O, N2 in STO-3G (r <= 10; geminal dim
<= 190, G dim 400). (a) Implement the bound function and its supergradient; maximize over `Y` with
L-BFGS-on-Cholesky or a bundle method; oracle 1: bound <= FCI always (run_casci full space), to
1e-8; oracle 2: at convergence matches a reference SDP (pip `cvxpy`+SCS, tiny) to 1e-4 Eh.
(b) Transfer: take `Y*` from geometry A, evaluate the one-shot bound at geometry B (bond changed
by 0.05, 0.1, 0.2 A; MOs aligned by Procrustes or use a symmetric-orthogonalized AO basis so `Y`
is orbital-frame-stable). (c) Ridge/kernel regression of `L` entries over 8-10 geometries,
predict held-out.
GO: one-shot transferred/predicted bound loses <= 20% of the (E_FCI - E_DQG) gap plus <= 1 mEh at
dR = 0.1 A, and 5 polishing steps recover to <= 0.2 mEh of the optimal DQG bound.
NO-GO: predicted duals give bounds worse than a trivial bound (e.g. `Y = 0`, i.e. P-only) by less
than half the P-to-DQG improvement. Report the DQG gap itself honestly; it sets the ceiling.

**Closest prior work.** v2RDM / N-representability: Garrod-Percus 1964, Nakata 2001, Mazziotti
2004-2012 (boundary-point SDP), Zhao et al. 2004 (T1/T2). "Dual-feasible gives a bound" is
textbook SDP; ML-predicted dual certificates appear in optimization (learning-to-certify, neural
SOS) but I know of no use for electronic lower bounds (?). Quantum many-body bootstrap (Han,
Hartnoll, Kruthoff 2020; Kull et al. 2022-24 lower bounds for lattice models) is the nearest
relative.

---

## 2. Exact-constraint learned coupled cluster: "DM21 for CC diagrams"  (M 8, F 8)

**Mechanism.** pCCSD (Huntington-Nooijen) and distinguishable-cluster DCSD (Kats-Manby) showed
that re-weighting the quadratic doubles terms of CCSD, inside the subspace that stays exact for
two electrons, size-extensive and orbital-invariant, beats CCSD and sometimes rivals CCSD(T), and
survives bond breaking where CCSD fails. Generalize: write the doubles residual as

    R = R_lin(t) + sum_d w_d * Q_d(t,t),    d in {ladder, ring, ring-exchange, occ-dress, vir-dress, ...}

with the weight vector constrained to the affine subspace `C w = c` that keeps two-electron
exactness (found numerically: evaluate each `Q_d` on 2-electron systems, take the null space).
Then let the free coordinates be (i) global constants fit to FCI, and (ii) invariant functionals
of the amplitudes, e.g. `w = w0 + w1 * s/(1+s)` with `s` a local pair-correlation strength (norm
of the pair's t2 block in a localized basis, or a natural-occupation deviation). Every member of
the family is exact for 2 electrons and extensive by construction; learning only moves within it.
Fit on FCI for small molecules at equilibrium and stretched geometries. Gradients w.r.t. weights
come from the existing FixedPoint adjoint.

**Why a big deal.** An N^6 iterative method (same cost as CCSD, no triples) with near-CCSD(T)
equilibrium accuracy and qualitatively correct bond breaking would displace CCSD as the default
iterative step and remove the N^7 (T). Unlike ML energy corrections it is a wavefunction-type
method with all CC machinery (gradients via Lambda, EOM) intact.

**Strongest objection.** The two-parameter pCCSD family has been scanned by hand; maybe DCSD is
already near-optimal and amplitude-dependent weights only overfit. Amplitude-dependent weights
can break orbital invariance or extensivity unless `s` is built carefully (use per-localized-pair
quantities and check extensivity numerically).

**Decisive experiment.** Spin-orbital CCSD in numpy with the quadratic T2 terms split into separate
einsums (6-31G, frozen core; <= 26 spin orbitals). Oracles: weights = 1 reproduces `run_ccsd` to
1e-8; every candidate reproduces FCI for H2, HeH+, He (1e-8) and is extensive (E(A...B at 50 A) =
E(A)+E(B) to 1e-7). Train: H2O, HF, BH, N2, H4/H6 at 1.0, 1.5, 2.0 x Re (FCI by full CASCI, cc-pVDZ
not needed). Test (never seen): CH2 singlet, NH3, C2 or CO, F2, H2O symmetric stretch to 2.5 Re,
H8 chain.
GO: held-out MAE vs FCI <= 1/3 of CCSD's AND <= DCSD's by a 25% margin, with non-parallelity
error on the N2 and H2O curves <= half of CCSD(T)'s. STRONG GO: equilibrium MAE within 0.5 mEh of
CCSD(T). NO-GO: nothing in the family beats DCSD out of sample by > 10%.

**Closest prior work.** Huntington & Nooijen 2010 (pCCSD); Kats & Manby 2013 (DCSD); Paldus ACP-D45
/ACCD; Bartlett-Musial "addition by subtraction" 2006; Rishi-Perera-Bartlett 2017-19 on DC-type
methods. ML: Townsend & Vogiatzis 2019 (predict amplitudes), ML-scaled SCS-type methods. A
learned, amplitude-dependent, constraint-preserving diagram functional: not known to me (?).

---

## 3. Unbiased ML: stochastic (T) with a learned control variate and a statistical certificate  (M 7, F 8)

**Mechanism.** `E_(T) = sum_{i<=j<=k} e_ijk`, each `e_ijk` costing O(v^4). Estimate the sum by
importance sampling triples with probability `p_ijk` and correct with a control variate `g_ijk`
that is cheap for ALL triples:

    E_hat = sum_all g_ijk + (1/M) sum_{m=1..M} (e_m - g_m) / p_m ,   Var ~ Var[(e-g)/p] / M

The estimator is unbiased for any `g` and `p`; ML only reduces variance. `g` = regression on cheap
invariant features of the orbital triple (pair energies e_ij, e_ik, e_jk; exchange integrals K_ij;
orbital energies; localized-orbital distances; a truncated-virtual (first few PNO/NO) evaluation
of e_ijk), trained on the fly from the first samples (leave-one-fold-out to keep unbiasedness).
`p` proportional to |g| + floor. Output: E_(T) with a CLT confidence interval; stop when the
interval is under tolerance. The same template applies to MP3/CCSD pair sums, MBE-FCI increments,
and PT2 over external determinants.

**Why a big deal.** (T) is the N^7 wall of the gold standard. If |e - g| is 10-30x smaller than
|e| the cost drops by 100-1000x at fixed error, with a guaranteed-honest error bar, and no
locality thresholds (PNO/LNO errors are biases; this is noise). A generic "learn the cheap part,
sample the remainder" pattern is a clean way to use ML inside certified quantum chemistry: the
earlier Hylleraas experiment found ML useless as a bound-tightener, but as a variance reducer the
requirement is only correlation, not accuracy.

**Strongest objection.** e_ijk are heavy-tailed and already well predicted by simple proxies
(importance sampling alone may give most of the gain); for small molecules nearly all triples
matter so M ~ all. The win may only appear at sizes beyond tonight's test.

**Decisive experiment.** Hand-written spin-adapted (T) per-triple in numpy from converged CCSD
amplitudes (own numpy CCSD if `run_ccsd` does not expose t1/t2); oracle: sum equals `run_ccsd_t`
to 1e-8. Systems: (H2O)2 and (H2O)3 / n-butane / benzene in 6-31G or cc-pVDZ with Boys-localized
occupieds (20-100 basis functions; nocc 8-21 so 120-1800 unique triples). Compare variance at
fixed M for: uniform; importance sampling with an MP2-pair proxy; + linear control variate; +
kernel-ridge control variate; + truncated-virtual evaluation as a feature.
GO: learned control variate cuts variance >= 10x beyond the best importance sampling alone, and
reaches 0.1 mEh (95% CI, empirical coverage 93-97% over 200 repeats) with <= 10% of triples on
the largest system, with the fraction falling as the system grows (measure monomer->trimer).
NO-GO: gain over plain importance sampling < 3x.

**Closest prior work.** Semi-stochastic CC(P;Q) (Deustua, Shen, Piecuch 2017); stochastic (T)
variants (Sharma group ~2024 (?); Lesiuk (?)); semistochastic HCI PT2 (Sharma et al. 2017);
Laplace (T) (Constans, Ayala, Scuseria 2000); control variates with ML in MC generally (neural
control variates, Mueller 2020). ML control variate for (T) with on-the-fly cross-fitting: not
known to me (?).

---

## 4. Goal-oriented approximate compilation: adjoint-weighted rank/precision/screening allocation  (M 6, F 9)

**Mechanism.** For a traced tensor program computing E with intermediates `X_n`, the adjoints
`Xbar_n = dE/dX_n` (already available, including through Lambda fixed points) give the first-order
energy effect of ANY perturbation of an intermediate: `dE ~ <Xbar_n, dX_n>`. Each approximation
(truncate a DF/Cholesky/SVD factor to rank k, evaluate a contraction in float32, drop screened
blocks, replace a virtual space by a projected one) has a computable or boundable `dX_n`. So the
compiler solves a knapsack: minimize FLOPs/memory subject to `sum_n |<Xbar_n, dX_n>| <= tol`,
choosing the approximation per contraction, and for low-rank choices it picks the factor that is
optimal in the ADJOINT-WEIGHTED norm (generalized SVD of `X` with metric `Xbar`), not Frobenius.
The certificate is the dual-weighted-residual estimate plus a second-order remainder bound from a
jvp-of-vjp.

**Why a big deal.** Today's reduced-cost methods hand-tune one threshold per approximation and
measure error empirically. This would make "energy tolerance" the only user knob for every method
expressed in the IR, and should find allocations no human picks (e.g. float32 + rank 30% for the
ladder term, full precision for singles). Goal-weighted auxiliary compression should beat
natural-auxiliary-function truncation at equal error.

**Strongest objection.** Kallay's NAFs and FNO/PNO truncations are already roughly goal-oriented
(they use MP2 densities); first-order estimates fail exactly where savings are largest (large
perturbations); nonlinear iterative programs make cost models messy.

**Decisive experiment.** MP3 and CCSD doubles programs via `tensor_program` on H2O/NH3/C2H4 in
cc-pVDZ (24-48 basis functions). (a) Predicted vs actual dE for ~200 random single-site
approximations (rank cuts, float32 casts): require R^2 >= 0.95 and no underestimate > 3x for
|dE| < 1e-4. (b) Aux-space compression of `B_ia^P`: Frobenius-SVD vs NAF-style vs adjoint-weighted;
measure aux count at |dE| = 10 uEh. (c) Knapsack allocation at tol 1 and 10 uEh vs best uniform
threshold.
GO: adjoint-weighted needs <= 0.6x the aux functions of NAF at equal error, OR knapsack saves
>= 2x FLOPs vs best uniform threshold at 10 uEh with realized error within 2x of the certificate.
NO-GO: < 1.2x on both.

**Closest prior work.** Dual-weighted residual / goal-oriented adaptivity (Becker & Rannacher
2001); NAF (Kallay 2014); FNO, PNO; mixed-precision CC (Pokhilko, Epifanovsky, Krylov 2018);
adjoint-based precision tuning (ADAPT, Menon et al. 2018). Unified adjoint-driven approximate
compilation for correlation methods: not known to me (?).

---

## 5. Transferable downfolded Hamiltonians: run the small basis, get the big-basis answer  (M 8, F 5)

**Mechanism.** Partition a TZ-quality one-particle space into a compact "model" space P (DZ- or
minimal-size, atom-localized) and the rest Q. Build a Hermitian effective Hamiltonian in P by a
second-order canonical transformation `H_eff = P e^{-s} H e^{s} P`, `s = sum (t - t+)` with
external amplitudes from first-order equations, truncated to two-body with cumulant closure. Claim
to test: in an atom-centered orthogonalized P basis the dressing `dH = H_eff - PHP` is short-ranged
and smooth, hence learnable per atom / atom-pair, so a model can emit `dH` directly and ANY solver
(CCSD(T), HCI, CASSCF) run in P returns Q-inclusive energies.

**Why a big deal.** Basis-set incompleteness costs 10-100x in every correlated method. A
solver-agnostic learned operator correction is stronger than energy-level delta-learning: it
carries to excited states, properties and strong correlation. It generalizes the earlier on-top
correction from a scalar to an operator.

**Strongest objection.** Three-body terms from the transformation are not negligible; second
order may not reach chemical accuracy; F12 theory already does the short-range part analytically.

**Decisive experiment.** H2O, HF, N2, NH3: P = 6-31G-size space spanned inside cc-pVDZ/cc-pVTZ
(projected), Q = complement. Oracle target: CCSD (and FCI where possible) in the full space.
(a) FCI/CCSD on `H_eff` recovers what fraction of E(full) - E(P)? (b) locality: norm of dH blocks
vs inter-atomic distance; (c) ridge model over 10 H2O geometries, held-out geometry, then transfer
H2O-trained atom blocks to NH3/HF-like O-H/N-H? (stretch goal).
GO: (a) >= 90% of the gap with error <= 1.5 mEh, and (c) predicted dH costs <= 0.5 mEh extra.
NO-GO: (a) < 70%.

**Closest prior work.** DUCC downfolding (Bauman, Kowalski 2019-); canonical transcorrelation F12
(Yanai & Shiozaki 2012); DSRG (Evangelista 2014); density-based basis-set correction (Giner,
Toulouse 2018); MOB-ML (Welborn, Cheng, Miller 2018).

---

## 6. Deterministic variational Jastrow-Slater in orbital space via low-rank Hubbard-Stratonovich quadrature  (M 7, F 6)

**Mechanism.** In a localized orthonormal basis take `|Psi> = exp(-1/2 sum_pq J_pq n_p n_q) |Phi>`.
Factor `J = sum_{g=1..r} lambda_g v_g v_g^T` with small r. Each factor is linearized exactly by a
Gauss-Hermite HS quadrature: `exp(-lambda (v.n)^2 / 2) = sum_q w_q exp(i x_q sqrt(lambda) v.n)`,
and an exponential of a one-body operator maps a determinant to a determinant (Thouless). So
`|Psi> = sum_{K = q^r} W_K |Phi_K>`, a structured non-orthogonal expansion whose energy is a true
variational upper bound, evaluated deterministically by NOCI matrix elements, with only
O(r * n + orbital) parameters and exact gradients. No Monte Carlo noise.

**Why a big deal.** A polynomial-cost, noise-free, variational, strongly-correlation-capable ansatz
with ~100 parameters; also a superior trial state for the existing ph-AFQMC prototype and an upper
bound to pair with idea 1's lower bound.

**Strongest objection.** K = q^r explodes (q=6, r=4 gives 1296 determinants, K^2 matrix elements);
number-Jastrows in orbital space recover maybe 60-85% of correlation; the quadrature needs many
nodes when lambda is large.

**Decisive experiment.** H6 chain, H2O, N2 (STO-3G and 6-31G, Boys/Lowdin basis). First do the
cheap expressivity test by brute force in the FCI determinant basis (apply exp(J) exactly, optimize
J and orbitals by L-BFGS): fraction of FCI correlation energy vs rank r = 1..6. Then implement the
HS/NOCI evaluation for r <= 3 and confirm it matches brute force to 1e-8 (quadrature convergence).
GO: rank <= 4 recovers >= 90% of correlation energy at equilibrium and >= 80% at 2x Re for all
three, with q <= 8. NO-GO: < 75% at equilibrium.

**Closest prior work.** Neuscamman JAGP 2012-13; Mahajan & Sharma orbital-space VMC 2019;
Jastrow-AGP on quantum computers (Khamoshi, Scuseria 2021); Res-HF (Fukutome 1988), NOCI. HS used
to evaluate a variational Jastrow deterministically: not sure this exists (?).

---

## 7. Learned N-representability cuts: positivity conditions as a trainable, always-valid layer  (M 8, F 4)

**Mechanism.** Any operator `O` gives a valid necessary condition `<O+ O> >= 0`. Standard cones fix
the operator space (P, Q, G, T1, T2). Instead parametrize a small set of three-body-type operators
`O_k = sum c^k_{pqr} a+_p a+_q a_r` and learn `c` (per atom-environment, in a local basis) to
maximize the dual bound of idea 1. A learned rank-m subset of the T2 cone costs r^6 m instead of
r^9 while aiming to capture most of T2's tightening. Validity is unconditional.

**Why a big deal.** T2 is what makes v2RDM chemically accurate and is what makes it unaffordable.
A transferable 1% slice of T2 that recovers most of its effect would make certified lower bounds
practical.

**Strongest objection.** The important T2 directions may not be low-dimensional or transferable;
optimization over `c` is non-convex.

**Decisive experiment.** Depends on idea 1's code. H4/H6/LiH/H2O STO-3G: compute the DQG and
DQG+T2 bounds (reference via SCS); greedy "most violated" cut generation from the eigenvectors of
the T2 matrix evaluated at the DQG optimum; count cuts needed.
GO: <= 5% of the T2 dimension recovers >= 80% of the DQG->DQGT2 gap, and cuts from geometry A give
>= 60% at geometry B. NO-GO: need > 30%.

**Closest prior work.** Zhao et al. 2004; Mazziotti 2012 (complete conditions); cutting-plane SDP;
Mazziotti's partial 3-positivity work (?).

---

## 8. Subspace-projected coupled cluster across geometry and nuclear charge, with Lambda-residual certificate  (M 6, F 7)

**Mechanism.** Eigenvector continuation for a non-variational method: take K snapshot amplitude
sets `T_k` (and `Lambda_k`) at training geometries, transported to the current orbital frame by
Procrustes-aligned localized orbitals, and solve the CC equations Galerkin-projected on the
snapshot span: find `c` with `<Lambda_j| R(sum_k c_k T_k)> = 0`. Energy error is certified to
second order by the bivariational functional, `dE ~ <Lambda, R>`. Extend the parameter from
geometry to nuclear charges (alchemical) so one set of snapshots covers iso-electronic families.

**Why a big deal.** CCSD(T)-quality PES/MD at a few residual evaluations per point; alchemical
version gives chemical-space scans from a handful of reference calculations.

**Strongest objection.** Integrals are not affine in geometry, so each new point still costs
integral transformation + K residual builds; the saving over DIIS-converged CCSD with a good guess
may be only 3-5x. Orbital-frame transport can be discontinuous.

**Decisive experiment.** H2O symmetric stretch + bend and N2 stretch, 6-31G/cc-pVDZ; K = 3..6
snapshots; 30 test points. Oracle: converged CCSD at each point.
GO: max error <= 0.1 mEh over the interpolation range with K <= 5 and <= 3 residual builds per
point; certificate within 3x of true error. Alchemical: N2 snapshots at fractional charges predict
CO within 1 mEh (same basis on both centres).

**Closest prior work.** Eigenvector continuation (Frame et al. 2018); SP-CC in nuclear physics
(Ekstrom & Hagen 2019); Mejuto-Zaera & Kemper 2023; Rath & Booth 2024-25 (variational wavefunction
interpolation for MD). Molecular SP-CC with Lambda certificate: possibly open (?).

---

## 9. Two-sided energy brackets from HCI: Pollak-Martinazzo / Lehmann lower bounds on the selected space  (M 5, F 8)

**Mechanism.** HCI already forms `H|psi>` on the first-order interacting space, so the variance
`sigma^2 = <H^2> - E^2` is exact and nearly free. Temple: `E0 >= E - sigma^2/(E1_lb - E)`.
Pollak-Martinazzo self-consistent bounds and Lehmann-Maehly with a short Lanczos recursion tighten
this by orders of magnitude. Output: `[E_lb, E_var]` bracketing E_FCI, with the PT2 estimate inside.

**Why a big deal.** Turns HCI+PT2's heuristic extrapolation into a certificate; complements idea 1
(different mechanism, converges to zero width as the space grows).

**Strongest objection.** Needs a lower bound on the first excited state of the same symmetry (not
rigorous without extra work); variance-based bounds converge as sqrt of the energy error, so the
bracket may be 10-100x wider than the true error.

**Decisive experiment.** H2O, N2, C2 6-31G frozen core (FCI oracle). Bracket width vs number of
determinants; compare Temple, PM, Lehmann(k=2..6).
GO: width <= 1 mEh with <= 5% of the FCI space, bound never violated. NO-GO: width > 10x true error
at every size.

**Closest prior work.** Temple 1928; Weinstein 1934; Lehmann 1949; Pollak & Martinazzo 2019-21;
variance extrapolation in DMRG/NQS.

---

## 10. Variational coupled cluster through tensor cross interpolation of exp(T)|0>  (M 7, F 4)

**Mechanism.** The amplitude of determinant `n` under `exp(T1+T2)|0>` is a cheap-ish function for
low excitation rank. Tensor cross interpolation builds an MPS of the wavefunction from adaptively
sampled amplitudes; with the Hamiltonian as an MPO the Rayleigh quotient gives the VARIATIONAL CC
energy, normally exponentially hard, and the MPS can then be relaxed (a DMRG warm start that
inherits CC's dynamic correlation).

**Why a big deal.** Makes CC variational (an upper bound) and bridges CC and DMRG.

**Strongest objection.** High-rank amplitudes of exp(T2) cost combinatorially; bond dimension for
dynamic correlation in large virtual spaces is big.

**Decisive experiment.** In full determinant space (<= 1e5 dets) build exp(T)|0> exactly from CCSD
amplitudes; compute its Rayleigh quotient (compare with CCSD and FCI) and the SVD bond dimensions
along a localized-orbital chain for 1e-4 Eh.
GO: variational energy within 1 mEh of CCSD and max bond dimension <= 200 for H2O/N2 6-31G.

**Closest prior work.** Van Voorhis & Head-Gordon 2000 (VCC); Cooper & Knowles 2010; TCI (Oseledets
2010; Nunez Fernandez et al. 2022-24); CC-to-MPS conversions (?).

---

## 11. Higher-order alchemical derivatives of correlated energies by nested adjoints  (M 6, F 6)

**Mechanism.** `E(Z)` Taylor-expanded in nuclear charges at fixed basis; orders 1-4 from nested
jvp/vjp through HF + CC fixed points. One reference molecule predicts all iso-electronic
neighbours (N2 -> CO -> BF, benzene -> azaborines) and gives gradients for continuous optimization
in chemical space.

**Why big.** Combinatorial chemical space at near-zero marginal cost with CC accuracy.
**Objection.** Radius of convergence, and the basis must sit on all sites (ghost-type basis errors).
**Experiment.** N2 -> CO, BF in a common uncontracted basis; oracle = direct CCSD.
GO: order-3 error <= 2 mEh for dZ = 1, order-4 <= 0.5 mEh.
**Prior.** APDFT (von Rudorff & von Lilienfeld 2020), Balawender, Geerlings; mostly finite
differences beyond low order.

---

## 12. Differentiable, environment-adaptive basis sets with an amortizer  (M 5, F 4)

**Mechanism.** Exponent scale factors and polarization exponents per atom as functions of the
local environment, optimized variationally (HF) or through the adjoint (correlated), amortized by
a small regressor. Variational optimization means each adaptation is a guaranteed improvement.
**Objection.** Charge-dependent bases (Grimme q-vSZP 2023), DQC (Kasim 2021), and floating
Gaussians exist; needs exponent derivatives of integrals (finite differences only tonight).
**Experiment.** 10 small molecules; one scale per shell on DZ; GO if >= 50% of the DZ->TZ HF gap and
>= 30% of the MP2 correlation gap is recovered and the regressor keeps 80% of that out of sample.

---

## 13. Stochastic-approximation coupled cluster with sketched ladders  (M 6, F 5)

**Mechanism.** Replace the O(o^2 v^4) particle-particle ladder in each CCSD iteration by an unbiased
random-projection estimate (sketch the composite `cd` index with a structured/tensor sketch), and
run Robbins-Monro/Polyak-averaged fixed-point iteration; control variate = last exact ladder.
**Objection.** Nonlinearity turns noise into bias; variance may force sketch size ~ full.
**Experiment.** H2O/N2 cc-pVDZ; GO if energy within 0.1 mEh with ladder cost <= 20% and no bias
at 3 sigma over 20 seeds. **Prior.** sRI-MP2/CC2 (Neuhauser, Baer, Rabani; Takeshita 2017), FRI
(Greene, Webber, Weare, Berkelbach 2019-22), stochastic CC (Thom 2010).

---

## 14. Causal-by-construction learned self-energy  (M 6, F 5)

**Mechanism.** Parametrize `Sigma(w) = V+ (w - D)^-1 V` with learned couplings `V` and auxiliary
energies `D` from local orbital features; this form is causal and satisfies positivity/sum rules
for any parameters. Train so the Dyson solution reproduces CCSD(T)/EOM IPs and Galitskii-Migdal
energies. **Objection.** Venturella/Zhu 2024 ML Green's functions and Booth's moment-conserving
AGF2/GW cover much of this. **Experiment.** Fit small auxiliary sets to ADC(2)/EOM targets on 10
molecules; GO if IP MAE <= 0.1 eV out of sample with <= 2 auxiliaries per orbital.

---

## 15. Low-rank backflow determinants, exactly enumerated  (M 6, F 6)

**Mechanism.** `psi(n) = det[ Phi0 + sum_nu W[:, :, nu] n_nu ]` restricted to occupied rows, with W
low-rank (CP). Gradients via `d log det = tr(M^-1 dM)`; exact enumeration over the FCI space
removes sampling noise, isolating expressivity per parameter. **Objection.** Neural backflow (Luo &
Clark 2019), hidden-fermion states (Moreno 2022), Liu & Clark 2024 already explore it with NNs.
**Experiment.** N2/H2O/H8 STO-3G..6-31G; GO if CP rank <= 4 reaches 99% correlation at eq and 97%
stretched with fewer parameters than CCSD.

---

## 16. Learned resummation of the MP series from its singularity structure  (M 5, F 7)

**Mechanism.** Predict the dominant singularity of `E(lambda)` from cheap descriptors (gap, largest
t2, MP2/MP3 ratio), conformally map it away, and resum MP2+MP3(+MP4) by a constrained quadratic
Pade. **Objection.** MP2.5, kappa-regularization and Goodson's approximants are strong baselines.
**Experiment.** MPn to n=6 from FCI-space recursion on 15 small systems; GO if resummed MP3 error
<= 1/3 of MP2.5's on held-out systems including stretched bonds.
**Prior.** Goodson 2000-12; Marie, Burton, Loos 2021; Lee & Head-Gordon 2018.

---

## 17. Conformal, physically one-sided uncertainty for delta-learned corrections  (M 4, F 9)

**Mechanism.** Wrap any ML correction (e.g. the on-top basis-set model) in split-conformal
intervals, intersected with rigorous one-sided bounds (variational upper bound, idea 1/9 lower
bound). Guaranteed marginal coverage, physically truncated. **Objection.** Statistics, not new
physics; exchangeability breaks under chemical-space shift. **Experiment.** On the existing on-top
dataset: GO if 90% intervals cover 88-92% out of sample with median width <= 2x the MAE.

---

## 18. Rank-structured CI with transferable string subspaces  (M 5, F 7)

**Mechanism.** The FCI matrix `C[alpha, beta]` is numerically low rank. Randomized range finding
on sigma-builds gives the dominant alpha/beta string subspaces; test whether those subspaces
transfer across geometries (so FCI at a new geometry is a rank-k problem from the start).
**Objection.** Rank-reduced FCI exists (Fales, Hohenstein, Martinez 2018; Koch & Dalgaard 1992).
**Experiment.** `ci_vector` SVD along N2/H2O stretches; GO if rank for 0.1 mEh is <= 5% of the
string dimension and a subspace from neighbouring geometries keeps the error <= 0.3 mEh.

---

# Ranking and recommendation

Ranking key: surprise if positive x decisiveness tonight x diversity of mechanism.

| Rank | Idea | M | F | Why |
|---|---|---|---|---|
| 1 | #1 Amortized dual certificates (rigorous lower bounds) | 9 | 6 | New kind of guarantee; bound function is ~200 lines; unconditional validity makes the test clean |
| 2 | #2 Exact-constraint learned CC diagram functional | 8 | 8 | Small code, FCI oracle available, positive result directly useful |
| 3 | #3 ML control-variate stochastic (T) | 7 | 8 | Unbiased by construction; variance ratio is an unambiguous metric |
| 4 | #4 Goal-oriented approximate compilation | 6 | 9 | Builds on the GO adjoint machinery; high odds of a concrete win |
| Alt A | #5 Transferable downfolded Hamiltonians | 8 | 5 | Biggest payoff, but first gate (2-body truncation accuracy) is uncertain |
| Alt B | #6 HS-quadrature variational Jastrow-Slater | 7 | 6 | Expressivity gate is cheap in the FCI basis |

Dependencies: #7 reuses #1's code and is the natural follow-up if #1 is GO but the DQG gap is the
limiter. #9 pairs with #1 to make full brackets. #17 can wrap anything that survives.
