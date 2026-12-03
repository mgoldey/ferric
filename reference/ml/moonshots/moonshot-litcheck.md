# Literature check of moonshot ideas #1-#4 (2026-12-03)

Method: arXiv API (title/authors/year/abstract read directly), Crossref (DOIs), and web search.
Tags: [V] = existence verified this session via arXiv API or Crossref; [W] = seen only in web-search
results (title/authors plausible, not independently fetched); [U] = from memory, NOT verified.
Limits: web search is coarse; absence of a hit is weak evidence. Abstracts only, no full texts read.
No paper below was read in full, so "what it does" claims are from abstracts.

---------------------------------------------------------------------------------------------

## #1 Amortized dual certificates for FCI lower bounds -- verdict: PARTLY DONE (chemistry piece NOVEL)

Pieces that exist:
- Dual of v2RDM gives lower bound for any dual-feasible point: textbook SDP; the SOS/dual view is
  explicit in Rubin-Low-DePrince 2026.
- The EXACT method (network predicts dual variables, differentiable dual completion makes the
  output dual feasible, so weak duality gives a valid lower bound without solving the SDP) exists
  for AC-OPF SDP relaxations: Qiu, Tanneau, Van Hentenryck 2025. So the *amortization recipe* is
  not new; its use for electronic-structure energies is.
- ML + v2RDM exists but for different purposes (energy refinement, learned set boundary), not
  certificates.

Closest papers:
1. Rubin, Low, DePrince, "Near-frustration-free electronic structure Hamiltonian representations
   and lower bound certificates", arXiv:2602.05069 (2026) [V]. Weighted SOS ansatz = dual of v2RDM;
   rigorous lower bounds on molecules and Fe-S clusters. Purpose: gap amplification / block-encoding,
   not ML or transfer. Closest chemistry paper; read in full before writing.
2. Qiu, Tanneau, Van Hentenryck, "Dual Conic Proxy for Semidefinite Relaxation of AC Optimal Power
   Flow", arXiv:2502.06978 (2025) [W; id and title appeared in search; not fetched]. Direct template
   of the recipe.
3. Delgado-Granados, Mazziotti, "Direct Variational Calculation of 2-RDMs via Semidefinite Machine
   Learning", arXiv:2603.05524 (2026) [V]. Learns vertex approximation to N-representable set (input
   convex NN + SDP); tightens the primal; not a dual certificate, still solves an SDP.
4. Jones, Li, DePrince, Vogiatzis, "Data-driven refinement of electronic energies from 2RDM theory",
   arXiv:2305.12061 (2023) [V]. ML on T1/T2 violation features to correct v2RDM energies. Loses the
   rigor guarantee (an ML correction, not a bound).
5. Requena et al., "Certificates of quantum many-body properties assisted by machine learning",
   arXiv:2103.03830 (2021; Phys. Rev. Research 5, 013097 per search result [W]) [V]. ML to find
   better certificates/relaxation bounds for many-body problems; not v2RDM molecules.
6. Han, "Quantum Many-body Bootstrap", arXiv:2006.06002 (2020) [V]; Han-Hartnoll-Kruthoff,
   "Bootstrapping Matrix Quantum Mechanics", arXiv:2004.10212 (2020) [V]; Kull, Schuch, Dive,
   Navascues, "Lower bounding ground-state energies of local Hamiltonians through the RG",
   arXiv:2212.03014 (2022) [V]. Lattice bootstrap lower bounds; no learned duals.
Background (v2RDM): Nakata et al., JCP 114, 8282 (2001), doi:10.1063/1.1360199 [V]; Zhao et al.,
JCP 120, 2095 (2004), doi:10.1063/1.1636721 [V]; Mazziotti PRL 93, 213001 (2004),
doi:10.1103/physrevlett.93.213001 [V] and PRL 106, 083001 (2011), doi:10.1103/physrevlett.106.083001
[V]; Mazziotti dual-cone, arXiv:2103.17155 (2021) [V]. Fukuda/Nakata SDPA-based work: [U] not checked.
Related ML-for-SDP: Krivachy et al., "Fast semidefinite programming with feedforward neural
networks", arXiv:2011.05785 [V] (network outputs primal/dual feasible points for feasibility SDPs);
Fioretto et al., "Lagrangian duality for constrained deep learning", arXiv:2001.09394 [V].

What would still be novel: (a) amortized/transferred dual for molecular DQG(+T) bounds, with a
dual-completion layer that guarantees feasibility so the bound is certified; (b) geometry transfer
of Y and the polishing-step analysis; (c) bracket [bound, variational energy] as an uncertainty
diagnostic. Novelty is in the application and transfer study, not the mechanism. Pitch it as
"dual conic proxy for v2RDM", citing Qiu et al. up front.

Bar for a paper: (i) compare against solving DQG(+T1/T2) exactly (SDPA/SCS/boundary-point) in time and
bound quality; (ii) real molecules beyond STO-3G (cc-pVDZ, active spaces) where the DQG gap is
meaningful; (iii) held-out geometries AND held-out molecules; (iv) report fraction of the
P->DQG(T2) improvement retained; (v) show the bound is useful, e.g. bracketing relative energies
tighter than the DQG gap. Expect reviewers to ask why not just solve the SDP warm-started from a
neighbouring geometry (a trivial baseline you must beat on wall time).

Pitfalls:
- DQG-only gap is large (tens of mEh) and is a property of the cone, not the dual: amortization
  cannot fix it. T1/T2 raise the cost; the Rubin paper's finding that dropping generators badly
  degrades bounds (abstract-level) is consistent with this.
- Dual is non-unique/non-smooth in geometry; regress a canonical object (e.g. dual of a
  symmetry-adapted, orbital-frame-stable basis).
- Rigor is relative to floating point: certify with a shifted Y (make it strictly PSD) and a
  rigorous eigenvalue lower bound (e.g. subtract a residual-based slack), else "certified" is
  overclaimed.
- Bound is for the finite basis, not CBS; say so.
- Known failures of v2RDM at dissociation into fractional charges (Nakata-Braams-Fukuda 2006,
  doi:10.1063/1.2406073 [V]) are a bound-looseness regime, not dual-quality.

---------------------------------------------------------------------------------------------

## #2 Learned coupled cluster with exact-constraint diagram weights -- verdict: PARTLY DONE (core constrained-family + learned amplitude-dependent weights appears NOVEL, weakly verified)

Pieces that exist:
- Hand/fit parameterized quadratic-term families: pCCSD, DCSD/DCD, ACP/ACCD-type, CEPA,
  SCS-CCSD, singlet-paired CCD, "addition by subtraction", linearized variants.
- ML for CC: predicts amplitudes or energies (DDCC, DDCCNet, MoLe, kernel regression hybrid
  schemes), not learned diagram weights inside the equations.
- I found NO paper (searches 2x, arXiv + web) that learns diagram weights, let alone
  amplitude-dependent ones, constrained to two-electron exactness. Treat as "not found", not "absent".

Closest papers:
1. Huntington, Nooijen, "pCCSD: Parameterized coupled-cluster theory with single and double
   excitations", JCP 133, 184109 (2010), doi:10.1063/1.3494113 [V]. Plus Huntington, Hansen, Neese,
   JCP 136, 124116 (2012), doi:10.1063/1.3682325 [V] (parameterized CCSD with local PNO).
2. Kats, Manby, "The distinguishable cluster approximation", JCP 139, 021102 (2013),
   doi:10.1063/1.4813481 / arXiv:1305.7451 [V]. Follow-ups: Kats-Koehn arXiv:1903.06932 [V]
   (triples), Schraivogel-Kats arXiv:2401.11935 [V], Rickert-Usvyat-Kats arXiv:2408.16681 [V],
   Wu-Kats arXiv:2608.20915 [V] (OO quasi-variational DCD, 2026).
3. Bintrim, Ransford, Carter-Fenk, "The Dose Makes the Poison: ... Linearized Coupled Cluster",
   arXiv:2602.02149 (2026) [V]. Addition-by-subtraction, perturbative diagram steps: shows the
   diagram-selection design space is still actively hand-explored.
4. Pathirage, Vogiatzis, "DDCCNet", arXiv:2601.14073 (2026) [V] and Agarawal et al.,
   arXiv:2109.05969 (2021) [V]: ML predicts amplitudes (energy-from-amplitudes), not equations.
5. Burger et al., "MoLe-Lambda", arXiv:2605.29622 (2026) [V]: predicts T and Lambda from HF orbitals.
6. Paldus ACP / Gdanitz-Ahlrichs ACPF, Chem. Phys. Lett. 143, 413 (1988)-type lineage:
   doi:10.1016/0009-2614(88)87388-3 [V] (ACPF); Paldus ACP-D45 originals [U]. Bartlett-Musial 2006
   "addition by subtraction" [U]; Rishi-Perera-Bartlett [U] (only an unrelated 2020 paper [V]
   was found: arXiv:2008.00336). Scuseria singlet-paired CCD: Garza et al. arXiv:1510.05988 [V] is
   an application paper; the originating method papers [U].
7. Spin-component scaling of CCSD fit to reference data (Takatani et al., 2008, per PubMed hit
   [W], doi [U]).

What would still be novel: amplitude/locality-dependent weight functionals inside a family that is
provably 2-electron exact, size-extensive and invariant, fit by differentiating through the CC
fixed point to FCI; plus the null-space construction of the constraint subspace. If you cannot
find a competitor in a deeper search (Google Scholar, "parameterized CC machine learning
functional"), the framing "DM21 for CC" is defensible.

Bar for a paper: beat DCSD AND pCCSD AND SCS/ACP-type tuned variants out of sample, on
standard sets: GMTKN55 subsets (reaction/barrier/NCI energies), W4-11 atomization energies,
bond-dissociation curves (N2, F2, H2O stretch, C2), non-parallelity error (NPE) of
potential curves; must match CCSD(T) or approach it at CCSD cost. Report transfer to larger
basis sets and to open-shell/radicals if claimed. Compare to ML-delta approaches (delta-learned
CCSD(T)-from-CCSD) as a baseline.

Pitfalls:
- Overfitting: tiny FCI-able training set (<=26 spin orbitals) vs. production (TZ, 20+ atoms).
  Weights fit on 6-31G/FCI may not transfer to larger bases (DCSD's good transferability is the
  bar to beat). Consider training on CCSDT or CCSDTQ-quality references for bigger systems.
- Amplitude-dependent weights risk orbital-invariance and size-extensivity violations; test
  numerically on non-interacting fragments AND under orbital rotations.
- Two-electron exactness is necessary, not sufficient; pCCSD/DCSD tuned on little data already
  captures much; the marginal gain may be small (this is the NO-GO case in the brainstorm).
- Loss of CC machinery (Lambda, gradients, EOM) if the modified equations are non-variational:
  derive Lambda by adjoints; this is available in ferric (FixedPoint vjp).
- Singular behavior at strong correlation: amplitude-dependent weights could regularize it, but
  also introduce multiple solutions.

---------------------------------------------------------------------------------------------

## #3 Unbiased stochastic (T) with ML control variate -- verdict: PARTLY DONE (stochastic (T) with importance sampling exists; learned control variate and CI protocol appear NOVEL)

Pieces that exist:
- Semi-stochastic (T) with importance sampling and anytime unbiased estimate, ~0.5 mEh at ~10% cost:
  Damour, Gallo, Scemama 2024.
- Monte Carlo/moment-expansion CC(P;Q): selects triples stochastically then adds a deterministic
  correction (not an unbiased sampling estimator of (T)).
- Stochastic MP2: Willow, Kim, Hirata 2012.
- Generic ML/neural control variates in statistics (not chemistry).

Closest papers:
1. Damour, Gallo, Scemama, "Stochastically accelerated perturbative triples correction in coupled
   cluster calculations", arXiv:2405.16962 (2024) [V]. Nearest competitor. Check whether it
   already uses a control variate or fits a proxy; abstract says importance sampling and
   semi-stochastic buckets.
2. Deustua, Shen, Piecuch, "Converging high-level coupled-cluster energetics by Monte Carlo
   sampling and moment expansions", PRL 119, 223003 (2017), doi:10.1103/physrevlett.119.223003 [V];
   JCP 154, 164103-type follow-up doi:10.1063/5.0045468 [V] (arXiv:2102.10158); Chakraborty et al.
   arXiv:2205.10707 [V]; Gururangan et al. arXiv:2107.10994 [V].
3. Willow, Kim, Hirata, "Stochastic evaluation of second-order many-body perturbation energies",
   JCP 137, 204122 (2012), doi:10.1063/1.4768697 [V]; Willow, Zhang, Valeev (explicitly correlated
   stochastic MP2) doi:10.1063/1.4862255 [V].
4. Sharma, Holmes, Jeanmairet, Alavi, Umrigar, "Semistochastic HCI", JCTC 13, 1595 (2017),
   doi:10.1021/acs.jctc.6b01028 [V].
5. Generic ML control variates: "Prediction-Enhanced Monte Carlo", arXiv:2412.11257 [W];
   "Training neural control variates using correlated configurations", arXiv:2505.07719 [W]
   (statistical-physics setting). Fine as method citations; neither is about quantum chemistry.
6. Laplace-transform (T) (Constans-Ayala-Scuseria 2000) [U]; ML-delta CCSD(T) for MLIPs
   (e.g. arXiv:2508.13391 [V]) is a different goal (energy surrogate, no unbiasedness).
Not found: any sampled (T) with a learned control variate or empirical CI coverage study; AFQMC
control variates with ML [none found in my searches; deeper search recommended].

What would still be novel: (a) cross-fitted learned control variate with exact unbiasedness
proof for the finite-sum estimator; (b) coverage-validated CIs for the final (T); (c) variance
vs system-size scaling showing the sampled fraction falling; (d) the template applied to other
orbital-triple sums (MP3, CCSD pair sums, PT2 over determinants).

Bar for a paper: compare against Damour et al.'s importance sampling at equal wall time on
large systems (>=100 basis functions, ideally 300+; nocc>=30), with S66/L7 or
water-cluster benchmark energies; report cost including training the control variate; show
absolute error <=0.1 mEh or kcal/mol-level on interaction energies; against DLPNO-(T)
(whose error is a bias) at equal cost. Needs to beat a strong non-ML baseline: importance sampling
with a good proxy, plus the simple stratified/semi-stochastic split.

Pitfalls:
- If control variate fitting reuses the same samples, bias appears; use cross-fitting/split
  samples and prove it.
- Heavy-tailed e_ijk: sample variance estimates and CLT intervals can be badly calibrated at small
  M; use bootstrap/t-intervals and verify coverage empirically (the brainstorm already asks for it).
- Total effort must include features: computing truncated-virtual evaluations may cost nearly
  the same as the exact e_ijk; the gain is real only if proxy cost << exact cost.
- Importance sampling alone may already give most of the gain (NO-GO tripwire at 3x).
- Gains appear only at sizes where the (T) cost is a genuine bottleneck; tiny molecules show no benefit.

---------------------------------------------------------------------------------------------

## #4 Goal-oriented (adjoint-weighted) approximate compilation of contraction programs -- verdict: PARTLY DONE in pieces; the unified compiler and adjoint-weighted SVD of DF tensors appear NOVEL

Pieces that exist:
- Dual-weighted residual theory (Becker-Rannacher 2001); CC Lagrangian/Lambda as the adjoint, with
  rigorous CC error analysis (Rohwedder-Schneider; Schneider; Faulstich et al.) [W for arXiv ids
  1804.08134, 1802.05699, 2212.12788 which appeared in search results; not fetched].
- Lagrangians with PNO truncation corrections in local-correlation gradients (a DLPNO-MP2 gradient
  thesis [W]); MP2-based PNO truncation corrections; PNO/complete-PNO-space extrapolation
  (Altun, Neese, Bistoni, JCTC 2020 [W]).
- NAF cost reduction for DF (Kallay 2014).
- AD-based floating point precision tuning (ADAPT) in HPC generally; mixed precision in CC.
- AD/sensitivity-driven truncation in tensor networks and quantum chemistry specifically for
  "adjoint-weighted SVD of DF tensors": nothing found.

Closest papers:
1. Becker, Rannacher, "An optimal control approach to a posteriori error estimation in finite
   element methods", Acta Numerica 10, 1 (2001), doi:10.1017/s0962492901000010 [V].
2. Kallay, "A systematic way for the cost reduction of density fitting methods", JCP 141, 244113
   (2014), doi:10.1063/1.4905005 [V]. NAF built from the MP2 density: goal-weighted in spirit
   (per brainstorm's objection), but weights are an MP2 density, not the target's adjoint.
3. Pokhilko, Epifanovsky, Krylov, "Double precision is not needed for many-body calculations:
   emergent conventional wisdom", JCTC 14, 4088 (2018), doi:10.1021/acs.jctc.8b00321 [V]; DePrince
   mixed-precision CC [U].
4. Menon et al., "ADAPT: Algorithmic differentiation applied to floating-point precision tuning",
   SC'18 (acm doi 10.5555/3291656.3291720 [W]). AD sensitivity to assign per-variable precision:
   the precision half of the idea exists in HPC.
5. Dawson, Ozaki, Domke, Nakajima, "Reducing Numerical Precision Requirements in Quantum Chemistry
   Calculations", arXiv:2407.13299 (2024) [V]. Precision-requirement study for density-matrix kernel.
6. Rank-reduced / THC CC and automatic gradient derivation for THC methods (JCP 155, 024108,
   2021 [W]; Hohenstein-type papers [U]); Tensor hypercontraction of CCD amplitudes,
   arXiv:2611.26871 [W].
Not found: "goal-oriented compression" of DF tensors with adjoint weights; Lagrangian-guided
PNO threshold allocation as a knapsack; DWR-style error certificates for contraction compilers.

What would still be novel: adjoint-weighted (generalized-SVD) compression of B_ia^P and the unified
rank/precision/screening knapsack with a first-order-plus-remainder certificate, expressed on an
IR. The ADAPT/precision half and the DWR half each exist separately; the combination for
correlated methods is not found.

Bar for a paper: show equal-error cost reductions against NAF, FNO, PNO and standard Cholesky/DF
thresholds on realistic systems (e.g. S22/S66, ~50-150 atoms-level where it matters, not 24-48
basis functions), for CCSD/(T) energies and also derivative/property goals. Show certificate
tightness across large perturbations, demonstrate speedups wall-clock (not just FLOP counts), and
compare against ADAPT-style tuning, learned thresholds and SVD/NAF variants. Interaction energies
(small differences of large numbers) are the stress test: per-system first-order estimates must
survive error cancellation.

Pitfalls:
- First-order DWR estimates are unreliable exactly where savings are largest; add second-order or
  a posteriori check (jvp-of-vjp).
- Perturbations of one intermediate affect others through iterative fixed points; adjoint of the
  converged solution is fine (Lambda), but the approximated program has its OWN solution; the
  error is not purely first order.
- Non-smooth operations (screening, SVD rank cut) are not differentiable; estimate via finite
  perturbation of the intermediate, not derivative.
- Per-system adjoints cost about as much as a Lambda solve: for production the allocation must
  be predicted cheaply (e.g. on a fragment/lower method), otherwise no net saving.
- Small test molecules (24-48 basis functions) will overstate or understate savings; the scaling
  with size is the real result.

---------------------------------------------------------------------------------------------

## Summary table

| # | Idea | Verdict | Closest competitor |
|---|------|---------|--------------------|
| 1 | amortized v2RDM dual certificates | PARTLY DONE (recipe from OPF; chemistry novel) | Qiu et al. 2502.06978; Rubin-Low-DePrince 2602.05069 |
| 2 | learned constrained CC weights | PARTLY DONE; core likely NOVEL | pCCSD (Huntington-Nooijen), DCSD (Kats-Manby) |
| 3 | ML control variate for stochastic (T) | PARTLY DONE; control variate + CI NOVEL | Damour-Gallo-Scemama 2405.16962 |
| 4 | adjoint-weighted approximate compilation | PARTLY DONE; unified scheme NOVEL | Becker-Rannacher; NAF; ADAPT |

Search caveats: arXiv API search is literal and returned nothing for many valid queries; web search
is US-only and snippet-based. Run a Google Scholar / Semantic Scholar pass on "dual proxy v2RDM",
"learned CCSD diagram scaling", and "control variate (T)" before any novelty claim in a manuscript.
