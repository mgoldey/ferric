# Deterministic variational Jastrow-Slater in orbital space (HS quadrature) -- moonshot #6

STATUS: draft written incrementally; verdict and tables at the bottom are filled from `data/*.jsonl`.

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
