# Deterministic variational Jastrow-Slater in orbital space (HS quadrature) -- moonshot #6


## Question

Take `|Psi> = exp(-1/2 sum_pq J_pq n_p n_q) |Phi>` with `n_p = n_p,alpha + n_p,beta` the spin-summed
occupation of a *fixed local orthonormal orbital* `p`, `Phi` a single Slater determinant, and `J`
restricted to rank `r` (`J = sum_g lam_g v_g v_g^T`). Is it (1) expressive enough, and (2) can a rank-`r`
factor be linearised by Hubbard-Stratonovich (HS) Gauss-Hermite quadrature into `q^r` non-orthogonal
determinants and evaluated *deterministically* by NOCI/Wick, giving a noise-free variational energy?

Brief's gate (moonshot-brainstorm.md, #6): GO = rank <= 4 recovers >= 90 % of the correlation energy at
equilibrium and >= 80 % at 2 Re for H6, H2O and N2, with q <= 8. NO-GO = < 75 % at equilibrium.

## Method (what is actually implemented, `reference/ml/hs-jastrow/`)

* `hsj_systems.py`: geometry, active-space integrals and the FCI energy from `ferric.run_casci`
  (`h_active`, `eri_active`; core frozen as ferric does: H2O 1 core, N2 2 core, H6 none), then a rotation
  of the active MOs to a local orthonormal basis (Foster-Boys via `ferric.boys_localize` by default,
  Lowdin-AO as a check, canonical MOs as a control).
* `hsj_core.py`: exact determinant-space machinery (own string tables, Knowles-Handy sigma, verified against
  ferric's FCI to 1e-14) and the model `psi = [U_K] D(J) Phi(C)` with **analytic gradients** for
  J (rank-r `V diag(lam) V^T` or full), the free determinant orbitals `C` (cofactor formula over all
  alpha/beta minors) and an optional post-Jastrow one-body rotation `U_K = exp(K)` (RDM-based gradient and
  adjoint Frechet derivative of expm). All gradients checked against finite differences (<= 2e-9).
  The energy is the Rayleigh quotient of an explicit vector, hence a strict upper bound on E_FCI.
* `hsj_opt.py`, `run_gate.py`, `run_gate2.py`: L-BFGS with random multistart (+ rank continuation in
  `run_gate2.py`). Because every number is a Rayleigh quotient, the reported value is the lowest found.
* `hsj_hs.py`, `run_hs.py`: HS/Gauss-Hermite expansion and generalised-Wick NOCI energy.
* `hsj_ref.py`, `run_refs.py`: CISD (own, same integrals), CCSD and CCSD(T) from `ferric.run_ccsd[_t]`.

### What a diagonal-in-orbital-basis Jastrow can and cannot do

* `D(J)` is *diagonal* in the determinant basis of the orbitals in which `n_p` is defined. If `Phi` is a
  single determinant **of those same orbitals**, `D Phi = c Phi`: the Jastrow does nothing. So the Jastrow
  must live in a basis *different* from `Phi`'s orbitals: here `J` is local (Boys/Lowdin) and `Phi` is a
  delocalised determinant (HF, or optimised). It then acts as a reweighting of the
  occupation-number patterns of the localised orbitals (charge fluctuations: a Gutzwiller/Hubbard-type
  correlator), and it can produce *only* amplitudes that are a smooth function (`exp` of a quadratic form
  of `n`) times a determinant. It cannot create a sign structure that `Phi` lacks.
* Measured control (section Results, "basis dependence"): in the canonical-MO basis the optimiser finds no
  improvement over HF for H2O at any rank, and 13.9 % for H6 only at full rank; in a local basis the same
  full-rank J gives 98.8-99 %. The basis in which J is diagonal *is* the ansatz.
* A one-body linear term `exp(sum mu_p n_p)` is redundant (absorbed in the non-unitary `Phi` orbitals);
  `n_p^2 != n_p` for spatial orbitals so diagonal `J_pp` is a Gutzwiller-type on-site term.
* `e^K e^{-J} Phi` ("rot") is a genuinely larger family: the Jastrow basis is rotated relative to the
  Hamiltonian. It is also a determinant-preserving operation in the HS expansion, so it costs nothing extra.
* Spin: `n_p` spin-summed keeps singlet closed-shell `Phi` a singlet. The optional "spin" ansatz adds a second
  Jastrow on the magnetisation `m_p = n_p,alpha - n_p,beta` (equivalent to separate same-/opposite-spin J).

## Prior work / novelty position

Searched 2026-12-03 (web search only; abstracts and snippets read, not the full papers: marked accordingly).

| work | relevance | status |
|---|---|---|
| Neuscamman, "The Jastrow antisymmetric geminal power in Hilbert space" (arXiv:1308.5297) and "Size consistency error in the antisymmetric geminal power wave function can be completely removed" (arXiv:1206.3556) | Jastrow factors on occupation numbers of *localised* orbitals acting on an AGP, i.e. exactly a Hilbert-space (orbital-occupation) Jastrow-Slater-type state; evaluated by VMC, not by quadrature | verified exists (abstract/snippet read); details of cost claims not independently checked |
| Mahajan & Sharma, "Symmetry projected Jastrow mean-field wavefunction in variational Monte Carlo" (arXiv:1902.07690) | Jastrow in orbital space on a symmetry-projected mean field, VMC with sampling | verified exists (abstract read) |
| "Auxiliary-field based trial wave functions in quantum Monte Carlo calculations" (arXiv:1604.00345) | decouples a two-body Jastrow/Gutzwiller into one-body projectors coupled to auxiliary fields => multi-determinant trial function; sampling of important determinants; one-band Hubbard | verified exists (abstract read); author list not checked |
| "Gutzwiller wave function on a quantum computer using a discrete Hubbard-Stratonovich transformation" (arXiv:2201.11381) | same HS trick (discrete) to write Gutzwiller as a linear combination of unitaries | verified exists (title/snippet only) |
| Levy, Morales, Zhang, "Automatic order detection and restoration through systematically improvable variational wave functions" (arXiv:2308.08594) | variational states made of optimised AFQMC-type projectors built on auxiliary fields, Hubbard model | verified exists (abstract read); energy evaluation method not confirmed |
| Khamoshi, Dutta, Scuseria, state preparation of AGP without number projection (arXiv:2301.09586) and the earlier AGP-correlator papers (arXiv:2008.06138, 2012.02377) | "layer of unitary Jastrow acting on a single Slater determinant" on a quantum computer; there it is a unitary (phase) Jastrow, not a Hermitian-exponent damping | verified exists (snippets) |
| Scuseria group projected HF / Hartree-Fock-Bogoliubov, NOCI, Res-HF (Fukutome) | non-orthogonal-determinant machinery and the Wick formulas used here (standard: Lowdin/Thouless) | textbook; not individually searched/verified |

Position: **the HS linearisation of a number-Jastrow into non-orthogonal determinants is not new**
(1604.00345, 2201.11381, AFQMC trial-state work). Orbital-space (Hilbert-space) Jastrow factors are not new
(Neuscamman). What I did not find in the searches (absence of evidence from a handful of web queries, not a
proof) is the specific combination: a *low-rank* orbital-number Jastrow, *deterministic* Gauss-Hermite
expansion, and NOCI evaluation as a noise-free variational molecular method, with the rank/quadrature scaling
measured. Treat "novel" as unestablished; the contribution here is the measurement, not a claimed first.

## Results

All percentages are `100 (E - E_HF) / (E_FCI - E_HF)` in the same active space (frozen core as ferric: H2O 1,
N2 2, H6 none). Geometries: H6 linear chain, 0.9 A spacing (Re) and 1.8 A (2 Re); H2O r_OH 0.9572 A, 104.52 deg
(2 Re = both bonds doubled); N2 1.098 A (Re) and 2.196 A. The Jastrow basis is Boys-localised active orbitals.
Reproduce: `cd reference/ml/hs-jastrow; source /home/user/ferric-ml/env.sh; $PY run_gate2.py data/OUT.jsonl SYS:BASIS`
(env `VARIANTS=hf,orb,rot,spin RANKS=1,2,3,4,6,full SCALES=1.0,2.0`), then `python3 summarize.py`.
Raw data: `data/gate*.jsonl` (the min energy over all runs of a cell is reported; every run is a Rayleigh quotient).

Ansatz names: **hf** = `Phi` fixed to the RHF determinant, only J optimised; **orb** = `Phi` orbitals free
(restricted, closed-shell singlet); **rot** = orb plus a post-Jastrow orbital rotation `e^K` (still a restricted
singlet); **spin** = orb plus a second rank-r Jastrow on `m_p = n_p,alpha - n_p,beta` (NOT S^2-symmetric, see caveats).

### Expressivity vs rank (% of correlation energy, spin-summed number Jastrow)

| system | basis | R/Re | ansatz | r=1 | r=2 | r=3 | r=4 | r=5 | r=6 | r=full |
|---|---|---|---|---|---|---|---|---|---|---|
| H2O | 6-31g | 1 | orb |  | 0.5 | 85.8 | 87.2 |  |  |  |
| H2O | sto-3g | 1 | hf | 59.5 | 88.8 | 94.1 | 96.9 | 96.9 | 98.7 | 98.7 |
| H2O | sto-3g | 1 | orb | 60.1 | 90.0 | 94.6 | 97.1 | 98.9 | 98.9 | 98.9 |
| H2O | sto-3g | 1 | rot | 80.0 | 92.8 | 95.8 | 97.3 | 97.4 | 99.2 | 99.2 |
| H2O | sto-3g | 1 | spin | 90.3 | 97.1 | 98.9 | 98.9 |  |  | 98.9 |
| H2O | sto-3g | 2 | hf | 80.8 | 82.2 | 95.4 | 96.3 | 96.4 | 96.4 | 96.4 |
| H2O | sto-3g | 2 | orb | 83.3 | 96.2 | 96.5 | 96.7 | 96.8 | 96.8 | 96.8 |
| H2O | sto-3g | 2 | rot | 91.6 | 99.7 | 99.8 | 99.8 | 99.8 | 99.8 | 99.8 |
| H2O | sto-3g | 2 | spin | 97.8 | 98.2 | 98.2 | 98.3 |  |  | 98.3 |
| H6 | 6-31g | 1 | orb | 27.2 | 51.9 | 75.7 | 82.2 |  | 93.1 | 97.2 |
| H6 | 6-31g | 1 | rot |  | 57.9 |  | 85.5 |  |  |  |
| H6 | 6-31g | 2 | orb | 31.8 | 61.7 | 93.5 | 95.0 |  | 97.2 | 98.0 |
| H6 | 6-31g | 2 | rot |  | 89.3 |  | 97.3 |  |  |  |
| H6 | sto-3g | 1 | hf | 31.5 | 62.1 | 90.5 | 92.0 | 93.2 | 93.2 | 93.2 |
| H6 | sto-3g | 1 | orb | 31.8 | 62.6 | 91.1 | 94.9 | 98.8 | 98.8 | 98.8 |
| H6 | sto-3g | 1 | rot | 67.2 | 81.5 | 94.9 | 97.7 | 99.7 | 99.7 | 99.7 |
| H6 | sto-3g | 1 | spin | 69.2 | 95.4 | 95.9 | 98.9 |  |  | 98.9 |
| H6 | sto-3g | 2 | hf | 71.1 | 85.2 | 98.2 | 98.6 | 99.0 | 99.0 | 99.0 |
| H6 | sto-3g | 2 | orb | 73.9 | 89.4 | 89.4 | 99.1 | 99.1 | 99.9 | 99.9 |
| H6 | sto-3g | 2 | rot | 77.5 | 93.1 | 97.7 | 99.9 | 97.7 | 100.0 | 100.0 |
| H6 | sto-3g | 2 | spin | 91.6 | 98.5 | 100.0 | 100.0 |  |  | 100.0 |
| N2 | sto-3g | 1 | hf | 68.6 | 72.0 | 75.4 | 76.3 | 77.4 | 77.9 | 78.2 |
| N2 | sto-3g | 1 | orb | 68.8 | 72.1 | 75.5 | 76.5 | 77.7 | 78.1 | 78.4 |
| N2 | sto-3g | 1 | rot | 82.0 | 89.5 | 92.2 | 92.2 | 93.2 | 93.7 | 94.1 |
| N2 | sto-3g | 1 | spin | 73.2 | 78.5 | 80.5 | 82.1 |  |  | 82.2 |
| N2 | sto-3g | 2 | hf | 69.9 | 71.4 | 73.3 | 74.2 | 74.9 | 75.5 | 76.0 |
| N2 | sto-3g | 2 | orb | 70.4 | 71.7 | 73.3 | 74.4 | 75.0 | 75.5 | 76.0 |
| N2 | sto-3g | 2 | rot | 75.0 | 96.6 | 96.7 | 96.7 | 96.7 | 96.7 | 97.1 |
| N2 | sto-3g | 2 | spin | 96.9 | 97.2 | 97.3 | 97.7 |  |  | 97.8 |


Cells are lowest-found; a few cells are not monotone in rank (e.g. H6 2Re orb r=3 = r=2, N2 rot 2Re r=3..6 flat); these are local-minimum
artefacts of the L-BFGS multistart, not physics. A larger family cannot be worse, so read each cell as a lower bound
on what the ansatz can do (H2O/6-31G r=2 = 0.5 % is such a stuck run).

### Gate summary, rank <= 4, vs CISD / CCSD / CCSD(T) (same systems)

| system | basis | R/Re | J-S rank4 (orb) | J-S rank4 +K (rot) | J-S full-rank (orb) | J-S full-rank +K | CISD | CCSD | CCSD(T) |
|---|---|---|---|---|---|---|---|---|---|
| H2O | 6-31g | 1 | 87.2 | - | - | - | 95.0 | 98.9 | 99.6 |
| H2O | 6-31g | 2 | - | - | - | - | 81.8 | 96.6 | 101.7 |
| H2O | sto-3g | 1 | 97.1 | 97.3 | 98.9 | 99.2 | 98.6 | 99.8 | 99.9 |
| H2O | sto-3g | 2 | 96.7 | 99.8 | 96.8 | 99.8 | 83.3 | 102.9 | 103.4 |
| H6 | 6-31g | 1 | 82.2 | 85.5 | 97.2 | - | 95.9 | 98.9 | 99.8 |
| H6 | 6-31g | 2 | 95.0 | 97.3 | 98.0 | - | 78.7 | 103.3 | 105.0 |
| H6 | sto-3g | 1 | 94.9 | 97.7 | 98.8 | 99.7 | 96.7 | 99.6 | 99.9 |
| H6 | sto-3g | 2 | 99.1 | 99.9 | 99.9 | 100.0 | 74.7 | 113.2 | 114.1 |
| N2 | sto-3g | 1 | 76.5 | 92.2 | 78.4 | 94.1 | 92.1 | 97.5 | 98.6 |
| N2 | sto-3g | 2 | 74.4 | 96.7 | 76.0 | 97.1 | 68.0 | - | - |


CCSD/CCSD(T) are ferric's (`run_ccsd_t`, RI reference with `def2-universal-jkfit`, so ~1e-5-1e-4 Eh density-fitting
error vs exact integrals; N2 2Re CCSD did not converge). Values above 100 % are not variational: CCSD/CCSD(T) at 2 Re
overshoot FCI; the Jastrow-Slater numbers are strict upper bounds. CISD is exact on the same integrals.

### Basis dependence control (is "local" doing the work?)

H6/STO-3G, Phi free, 10 starts with large orbital noise: canonical-MO J basis 0.0 % (r=2), 0.0 % (r=3), 13.9 %
(full) vs Boys 62.6 / 91.1 / 98.8 %, Lowdin 63.0 / 91.4 / 99.0 %. H2O/STO-3G: MO basis 0.0 / 0.0 / 0.0 %, Boys
90.0 / 94.6 / 98.9 %. (`basis_control.py`, output in `data/basis_control.txt`; default-noise runs in `data/gate2_basis_mo.jsonl`,
`data/gate2_basis_lowdin.jsonl`.) Caveat: "0.0" means HF is an exact stationary point
the optimiser never left in 10 starts, not a proof that no better point exists.

### Spin-resolved Jastrow and <S^2>

`data/spin_check.txt`: spin ansatz H6/Re rank 2 <S^2> = 0.003 (91.9 %), N2/Re rank 2 0.008, H2O/Re rank 2 7e-5, but
**N2 at 2Re rank 1: <S^2> = 2.89 for the 96.9 %**: the m-channel Jastrow broke spin symmetry (UHF-like). Those
"spin" numbers at stretched geometry are not singlet energies; I do not count them toward the gate.

### HS/Gauss-Hermite quadrature and NOCI (phase 2)

Implemented in `hsj_hs.py`: every factor `exp(-lam/2 (v.n)^2)` (either sign of lam) becomes `q` Gauss-Hermite nodes
whose operators `exp(i sqrt(lam) t v.n)` / `exp(sqrt(-lam) t v.n)` are one-body and *diagonal in the local basis*,
so each node is just a row-scaled orbital matrix `diag(d_K) C`: K = q^r non-orthogonal complex determinants and
the energy is generalised Wick/Lowdin (`S_KL = det(X^dag Y)^2`, transition density `Y (X^dag Y)^-1 X^dag`, J and K
builds batched). Verification (command: `python run_hs.py data/hs_sto3g.jsonl H6:sto-3g:1.0:3 ...`):

1. NOCI energy equals the energy of the same quadrature state expanded in the FCI basis (`fci_amplitudes` +
   sigma) to <= 1e-13 Eh for every case (column last: this proves the Wick/NOCI formulas, independent of q).
2. The quadrature state converges to the exact brute-force state; q needed for the energy to agree with the
   brute-force `D Phi` energy:

| system | R/Re | rank | brute % | max sqrt|lam|*range(v.n) | q for |dE|<1e-4 | <1e-6 | <1e-8 | K at 1e-8 | max |NOCI - FCI-space| |
|---|---|---|---|---|---|---|---|---|---|
| H6 | 1 | 2 | 62.6 | 2.37 | 6 | 8 | 12 | 144 | 7.1e-15 |
| H6 | 1 | 3 | 91.1 | 4.46 | 5 | 7 | 9 | 729 | 3.6e-15 |
| H6 | 2 | 3 | 98.0 | 7.34 | 8 | 9 | 12 | 1728 | 5.3e-15 |
| H2O | 1 | 3 | 94.6 | 2.10 | 5 | 7 | 9 | 729 | 2.8e-14 |
| N2 | 1 | 3 | 75.5 | 3.18 | 5 | 7 | 10 | 1000 | 8.5e-14 |
| H6 | 1 | 4 | 94.9 | 4.31 | 7 | 8 | 12 | 20736 | 5.3e-15 |
| H2O | 1 | 4 | 97.1 | 2.14 | 4 | 5 | 7 | 2401 | 0.0e+00 |
| N2 | 2 | 3 | 73.3 | 7.39 | 9 | >12 | >12 | >12 | 4.3e-14 |


`max sqrt|lam| range(v.n)` is the width the Gaussian has to resolve; q grows with it (N2 2Re rank 3 is not
converged to 1e-6 at q=12). Any finite q is itself a valid variational state (E_q >= E_FCI always), so the
"verify to 1e-8" is about reproducing the *brute-force* ansatz, not about being variational. The brief's
"q <= 8" is met for ~1e-6 Eh agreement at equilibrium (rank 3: q = 7; H2O rank 4: q = 5) but **not** for 1e-8
(rank 3 needs q = 9-12, H6 rank 4 q = 12) and not at 2Re for N2.

Cost model: K = q^r determinants, K^2 pair evaluations at O(n^3 + n^4) each (J/K builds); measured 4.2 s for
K = 1000 (n=6, numpy, one core). Honest note: for these toy systems K (up to 20736) is *larger than the FCI
dimension* (400 determinants for H6/STO-3G), so the quadrature route has no advantage here; the claim is
scaling in n at fixed (q, r), which was not measured beyond n = 12 (no case where FCI is unaffordable was run).
No exploitation of the structure that `S_KL` depends only on node differences was attempted.

## Verdict: PARTIAL, leaning NO-GO as a competitive method (GO for the machinery only)

Against the brief's literal gate (rank <= 4: >= 90 % at Re and >= 80 % at 2 Re for H6, H2O and N2, q <= 8):

| gate item | result | pass |
|---|---|---|
| H6 / STO-3G | 94.9 % (Re), 99.1 % (2 Re) | yes |
| H2O / STO-3G | 97.1 % (Re), 96.7 % (2 Re) | yes |
| N2 / STO-3G, spin-summed J, free Phi | **76.5 % (Re), 74.4 % (2 Re)**; even full-rank J reaches only 78.4 / 76.0 % | **no** (ceiling, not rank) |
| N2 / STO-3G with post-Jastrow rotation `e^K` | 92.2 % (Re), 96.7 % (2 Re) at r = 4 | yes (the larger ansatz) |
| H6 / 6-31G (n = 12) | **82.2 % (Re)**, 95.0 % (2 Re) at r = 4; with `e^K`: 85.5 / 97.3 (one start each, MAXITER 1200); r = 6: 93.1 / 97.2 | Re fails the 90 % line, with or without `e^K` |
| H2O / 6-31G | 87.2 % at r = 4, Re only, one under-converged start | no (inconclusive) |
| NO-GO line (< 75 % at Re) | not crossed (N2 r = 4: 76.5 %, margin 1.5 points) | |
| q <= 8 | 1e-6 Eh agreement with the brute-force ansatz at Re needs q = 5-8; **1e-8 needs q = 9-12**; N2 2 Re r = 3 not converged at q = 12 | partly |

Why this is not a GO even where the gate passes:

* The passing STO-3G cases are tiny (H6: 400 determinants, n = 6) and rank 4 of n = 6 is already two thirds of
  full rank. The only larger test (H6/6-31G, n = 12) shows the trend: rank 4 falls to 82 % at Re and ~rank n/2
  is needed for > 93 %. The required rank grows with n, so "r <= 4, ~100 parameters" is not supported.
* Not competitive with the standard methods on the same systems at equilibrium: CCSD recovers 99.6 / 99.8 / 97.5 %
  (H6 / H2O / N2 STO-3G) and 98.9 % (H6, H2O 6-31G) vs rank-4 J-S 94.9 / 97.1 / 76.5 and 82.2 / 87.2 %; CISD is also
  above J-S for all three. The one regime where it wins is 2 Re, but only against CISD (strict bound) and against
  CCSD/CCSD(T) that overshoot FCI by 3-14 % (so are not energies one can use) or fail to converge (N2).
* The Jastrow does nothing in the orbital basis of `Phi`; it works only in a localised basis and the result is
  basis dependent (canonical MOs: 0 %). Spin-summed number Jastrows cannot reach N2's pi-system correlation.
* The spin-resolved variant looks excellent at 2 Re (N2 96.9 % at rank 1) but that state has <S^2> = 2.89, so it is
  a symmetry-broken energy, not a singlet.
* The HS/NOCI evaluation itself works and is exact: it matches the FCI-basis evaluation to 1e-13 Eh and the
  brute-force ansatz to 1e-8-1e-11 Eh. But K = q^r reaches 729-20736 determinants for ranks 3-4 here, more than the
  FCI space of these toy problems, so no demonstrated advantage; the only advantage shown would be at large n
  (not measured).
* Novelty: not established (HS-decoupled Jastrow/Gutzwiller trial functions and orbital-space Jastrows exist;
  see Prior work). I found no prior *low-rank + deterministic GH/NOCI* molecular method, from a handful of web
  searches only.

What I would do next if continuing: (1) test H2O/6-31G and N2/6-31G (or cc-pVDZ) with a CAS-sized FCI, since
the minimal-basis wins do not predict the larger-basis behaviour; (2) optimise directly at fixed q (the finite-q
state is a valid NOCI variational ansatz with fewer than q^r effective degrees); (3) if the `rot` ansatz is the
interesting one, check it is not just a re-parametrised orbital-optimised method (test vs OO-CISD/OO-CCD).

### What productizing in Rust would take
A Rust version needs: batched complex Thouless/Lowdin transition-density kernels (K^2 pairs, each O(n^3) + J/K
builds from the integral tensor; exploiting that `S_KL` depends on node differences and node-reflection symmetry
(t -> -t is complex conjugation) halves the work), an analytic gradient through the NOCI energy for lam, v, C
(the brute-force gradients here give the formulas: cofactors of C and the diagonal D in the determinant basis map to
the HS sum), an optional orbital-rotation gradient from transition RDMs, and a `ferric-python` entry returning
`(E, parameters)`. On the evidence above I do not recommend doing it before the 6-31G / larger-basis questions in (1)
are answered; the cost is only worthwhile if rank stays <= 4 at n >> 12, which the H6/6-31G data argue against.

Reproduce the headline numbers: `cd reference/ml/hs-jastrow; source /home/user/ferric-ml/env.sh; $PY run_gate2.py data/x.jsonl H6:sto-3g H2O:sto-3g N2:sto-3g` (VARIANTS=hf,orb,rot), `$PY run_refs.py H6:sto-3g H2O:sto-3g N2:sto-3g`, `$PY run_hs.py data/hs.jsonl H6:sto-3g:1.0:3`, `python3 summarize.py; python3 make_tables.py; python3 build_readme.py`.
Caveats: the container restarted twice; the H6/6-31G `rot` rows are single-start and the H2O/6-31G row single-start 600 iterations. Results are lowest-found of L-BFGS local minima (lower bounds on what the ansatz can do); one geometry per system; CCSD uses density-fitted reference integrals; STO-3G/6-31G only; box was shared and loaded.

