# Implicit solvation in the response {#td-pcm}

<!-- status: ready; registry: tddft -->

A dye in water absorbs at a different wavelength from the same dye in the gas
phase. Two things change. The solvent's reaction field polarizes the ground
state, so the orbitals and orbital energies are those of the solvated
molecule. And when the molecule absorbs, its charge density moves; the
solvent answers that movement with a polarization of its own, which acts
back on the transition. An anion such as a phenolate feels both strongly.
This section adds the second effect to $\mathbf A$ and $\mathbf B$, with the
IEF-PCM model of chapter @sec:implicit-solvation, in its linear-response
form.

| Symbol | Meaning | Code name |
|---|---|---|
| $L^k_{\mu\nu}$ | $\langle\mu|\phi_k|\nu\rangle$, the potential integral of tessera $k$ ($1/r$ or $\operatorname{erf}(\xi_k r)/r$) | `ferric-pcm/src/response.rs::tessera_mo_potentials` |
| $L_\sigma[k, ia]$ | $(C_{i\sigma}^{\mathsf T} L^k C_{a\sigma})$ | `PcmKernel::l` |
| $Q_{\rm sym}$ | $\tfrac12(K^{-1}R + (K^{-1}R)^{\mathsf T})$ at the response dielectric | `ferric-pcm/src/response.rs::response_matrix` |
| $\varepsilon$, $\varepsilon_\infty$ | static and optical dielectric constants | `PcmConfig::epsilon`, `PcmSolvation::Nonequilibrium` |

| Entry point | Location |
|---|---|
| Rust | `ferric-tddft/src/tddft.rs::run_tddft` with `TddftConfig::pcm` (`ferric-tddft/src/pcm.rs::TddftPcm`) |
| Python | `run_tddft(..., solvent=..., pcm_solvation=..., pcm_eps_optical=...)` |

## The PCM kernel {#pcm-kernel}

Start from the IEF-PCM energy of a density $D$ (section
@sec:ief-operators-symmetrized-solve). The solute potential at the tesserae
is $v_k(D) = v_k^{\rm nuc} - \sum_{\mu\nu} D_{\mu\nu} L^k_{\mu\nu}$, the
charges are $q = Q v$ with $Q = K^{-1}R$, and

$$ E_{\rm pcm}(D) = \tfrac12\, v(D)^{\mathsf T} Q\, v(D) . $$

The response matrices are the orbital-energy differences plus the derivative
of the Fock matrix with respect to the density (section
@sec:response-matrices). The PCM part of the Fock matrix is
$V^{\rm pcm} = \partial E_{\rm pcm}/\partial D$. Differentiate the quadratic
form once. Only the symmetric part of $Q$ survives, since
$x^{\mathsf T} Q y + y^{\mathsf T} Q x = x^{\mathsf T}(Q + Q^{\mathsf T}) y$:

$$ V^{\rm pcm}_{\mu\nu} = -\sum_k (Q_{\rm sym} v)_k\, L^k_{\mu\nu} , $$

the reaction-field operator of section @sec:reaction-field. $v$ is affine
in $D$, so the second derivative is a constant matrix:

$$ \frac{\partial V^{\rm pcm}_{\mu\nu}}{\partial D_{\lambda\sigma}} = \sum_{kl} L^k_{\mu\nu}\,(Q_{\rm sym})_{kl}\,L^l_{\lambda\sigma} . $$

Write it in the particle-hole basis of each spin. With
$L_\sigma[k, ia] = (C_{i\sigma}^{\mathsf T} L^k C_{a\sigma})$ the term is
$M_{\sigma\tau} = L_\sigma^{\mathsf T} Q_{\rm sym} L_\tau$. It has no spin
label of its own, because the tesserae see the total density, exactly like
the Coulomb term $(ia|jb)$. So it enters where the Coulomb term does. In
spin orbitals $A_{ia\sigma,jb\tau}$ and $B_{ia\sigma,jb\tau}$ both gain
$M_{\sigma\tau}$. $L^k$ is symmetric, so $(ia|Q|bj) = (ia|Q|jb)$ and $\mathbf
B$ takes the same block as $\mathbf A$. Spin-adapt as in section
@sec:triplets-spin-blocks: $M_{\alpha\alpha} = M_{\alpha\beta} = M$ on a
closed shell, so

$$ \mathbf A^{S} \mathrel{+}= 2M,\quad \mathbf B^{S} \mathrel{+}= 2M,\qquad
\mathbf A^{T},\ \mathbf B^{T}\ \text{unchanged},\qquad
\mathbf A^{U}_{\sigma\tau},\ \mathbf B^{U}_{\sigma\tau} \mathrel{+}= L_\sigma^{\mathsf T} Q_{\rm sym} L_\tau . \label{eq:td-pcm-kernel} $$

The factor 2 of the singlet is the Coulomb factor `coulomb_factor`. A triplet
moves the $\alpha$ and $\beta$ densities in opposite directions; the total
density does not move, so the solvent does not answer. On an unrestricted
reference the cross-spin blocks are present, as for $(ia\alpha|jb\beta)$.

Check the limits. At $\varepsilon = 1$, $f(\varepsilon) = (\varepsilon-1)/(\varepsilon+1) = 0$, so $R = 0$ and
$Q_{\rm sym} = 0$: the term vanishes and the ground-state reaction field
too, which is vacuum. For a conductor, $f = 1$ and $Q$ is symmetric
without the symmetrization (section @sec:ief-operators-symmetrized-solve).

### Equilibrium and nonequilibrium

Which dielectric constant goes into $Q_{\rm sym}$? A vertical excitation
takes about a femtosecond. The solvent's electrons follow it; its nuclei,
which orient the solvent dipoles, do not. The fast part of the polarization
is the optical response, $\varepsilon_\infty = n^2$ with $n$ the refractive
index. So for absorption the kernel uses $\varepsilon_\infty$ while the
reference keeps the static reaction field at $\varepsilon$: the
nonequilibrium linear response. The equilibrium variant uses $\varepsilon$
in both places; it describes a solvent that relaxes fully to the transition
density, which is the regime of a long-lived excited state, not of
absorption. The default is nonequilibrium. For water,
$\varepsilon = 78.4$ and $\varepsilon_\infty = 1.3328^2 = 1.7764$.

The code builds $Q_{\rm sym}$ once per run, at the response dielectric, on
the reference's cavity:

<!-- excerpt: ferric-pcm/src/response.rs::response_matrix -->
```rust
let q = k_inv.dot(&self.r);
Ok(0.5 * (&q + &q.t()))
```

and the dense block over the spin-stacked $(ia)$ space:

<!-- excerpt: ferric-tddft/src/pcm.rs::dense -->
```rust
let ql: Vec<Array2<f64>> = self.l.iter().map(|l| self.q.dot(l)).collect();
// ...
let blk = ls.t().dot(qlt);
```

- `PcmKernel::apply` is the matrix-free product used by Davidson:
  $w = \sum_\tau L_\tau x_\tau$, then $L_\sigma^{\mathsf T}(Q_{\rm sym} w)$.
  Its cost per block of $n$ vectors is $O(n_{\rm tess}\, n_o n_v\, n)$, below
  the RI Coulomb product's $O(n_{\rm aux}\, n_o n_v\, n)$ for any cavity
  smaller than the auxiliary basis.
- $L_\sigma$ is held in memory, $n_{\rm tess} \times n_o n_v$ doubles, and
  charged to the run's memory plan with $Q_{\rm sym}$.
- A restricted triplet run builds no PCM kernel: its coefficient is 0.

### What the term does

Formaldehyde / 6-31G / B3LYP in water (TDA singlets, PySCF cavity, 278
tesserae; `testdata/reference/validation/tddft_pcm/formaldehyde_6-31g.json`),
lowest five roots compared index by index. Solvating only the reference
raises them by 0.08 to 0.42 eV. The nonequilibrium kernel term then lowers
them by 0.008 to 0.15 eV, and the equilibrium term, which screens the
transition density with $\varepsilon$ instead of $\varepsilon_\infty$, by
0.02 to 0.30 eV. The term is the solvent's screening of the transition
density's own Coulomb energy $2(ia|jb)$, so its size follows the
transition's charge displacement.

### What is proven and what is not

> **Verified equation @eq:td-pcm-kernel** · the PCM term of $\mathbf A$ and $\mathbf B$
>
> Symbolically, the Hessian of $\tfrac12 v^{\mathsf T}Qv$ is
> $L^{\mathsf T}Q_{\rm sym}L$ and its gradient is the SCF's reaction-field
> operator; the singlet takes $2M$ and the triplet $0$; $Q_{\rm sym}$ vanishes at
> $\varepsilon = 1$. Numerically, the finite-difference derivative of the
> transcribed SCF operator along restricted and unrestricted transition
> densities equals the transcribed block, cross-spin terms included.
>
> | | |
> |---|---|
> | Proof | `scripts/tddft_pcm_sympy.py`, claims P1, P2, P3, P4, P5 |
> | Negative control | $L^{\mathsf T} Q L$ unsymmetrized is not the Hessian (P1); the runner drops the symmetrization (P4a fails), sets the singlet factor to 1 (P4b) or the triplet factor to 2 (P2), and drops the cross-spin blocks (P5) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-tddft/src/pcm.rs::dense`, `ferric-pcm/src/response.rs::response_matrix`, `ferric-pcm/src/response.rs::tessera_mo_potentials` |
> | Code test | `check_case` in `crates/ferric-tddft/tests/validation_tddft_pcm.rs` (against PySCF `TDSCFWithSolvent`, nonequilibrium and equilibrium, TDA and Casida, RKS singlets and triplets, UHF/UKS) |
>
> <!-- verified: id=td.pcm.kernel; script=scripts/tddft_pcm_sympy.py; claim=P1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-tddft/src/pcm.rs::dense; rust_test=ferric-tddft/tests/validation_tddft_pcm.rs::check_case; registry=tddft -->

The proof does not cover the tessera integrals themselves:
`mo_potentials_reproduce_the_scf_electronic_potential` in
`ferric-pcm/src/response.rs` ties $L$ to the SCF's own potential routine
for both probe kinds, and the PySCF anchor ties both to PySCF's integrals.

### Limits

- Linear response only. The state-specific (corrected linear-response)
  correction, which re-equilibrates the solvent's fast polarization to the
  excited-state density, is not computed; nor are excited-state gradients
  in solvent.
- The cavity, radii and discretization are the ground-state model's: no
  separate excited-state cavity.
- `ScfResult` does not record its solvent, so `run_tddft` cannot check that
  the reference was converged with `TddftPcm::pcm`; the Python binding sets
  both from one `solvent=` value.
- The CLI refuses `[pcm]` on `tda` and `tddft`; the Python entry point is
  the only frontend.
