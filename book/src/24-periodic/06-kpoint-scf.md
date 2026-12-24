# k-point Hartree-Fock and Kohn-Sham {#kpoint-scf}

<!-- status: edit; registry: pbc-hf, pbc-ks, pbc-kro-fock -->

A Gamma-point calculation treats the cell as if every copy of every orbital
had the same sign in every cell. That is exact only when the cell is large
enough that the bands are flat. A crystal's Hamiltonian commutes with lattice
translations, so by Bloch's theorem its orbitals can be labelled by a crystal
momentum $k$, and orbitals with different $k$ do not mix: one infinite
problem becomes one finite problem at each $k$. A $k$-point mesh samples
$N_k$ of them, each with its own complex Fock matrix, coupled to the others
through the Coulomb and exchange terms.

Section @sec:kpoint-scf-bloch-functions-mesh-supercell derives the mesh, the matrices and the identity that tests
the $k$-point code: a Gamma-centred mesh is the Gamma calculation of the
$\operatorname{diag}(N)$ supercell, term by term, per primitive cell. @sec:kpoint-scf-algorithm
gives the SCF, @sec:kpoint-scf-options to @sec:kpoint-scf-sources the options, anchors, limits and sources.

| Symbol | Meaning | Code name |
|---|---|---|
| $k$, $k'$ | mesh points | `KPointMesh::kpts` |
| $N_k$ | mesh size | `nk` |
| $q = k' - k$ | momentum transfer of an exchange pair | `q` class |
| $\chi_{\mu k}$ | Bloch AO | |
| $D(k)$ | density, $2C_o(k)C_o(k)^{\mathsf H}$ | `dms[k]` |
| $v_M$ | Madelung constant of the $\operatorname{diag}(N)$ supercell | `KPointMesh::madelung` |

| Entry point | Location |
|---|---|
| Mesh | `ferric-pbc/src/kpts.rs::{monkhorst_pack,madelung}` |
| RHF | `ferric-pbc/src/kscf.rs::{solve_krhf,solve_k_closed_shell}` |
| UHF | `ferric-pbc/src/kuscf.rs::solve_kuhf` |
| ROHF | `ferric-pbc/src/kroks.rs::solve_krohf` |
| ROKS | `ferric-pbc/src/kroks.rs::solve_kroks` |
| RKS | `ferric-pbc/src/kdft.rs::solve_krks` |
| UKS | `ferric-pbc/src/kuks.rs::solve_kuks` |
| CLI | `[cell] kmesh = [n1, n2, n3]` with `method.kind` `rhf`, `uhf`, `rohf` or `ksdft` |
| Python | `run_rhf_kpts`, `run_uhf_kpts`, `run_rohf_kpts`, `run_rks_kpts`, `run_uks_kpts`, `run_roks_kpts` |

## Bloch functions, the mesh and the supercell {#kpoint-scf-bloch-functions-mesh-supercell}

**The mesh.** A mesh $N_1\times N_2\times N_3$ (`ferric-pbc/src/kpts.rs::monkhorst_pack`,
PySCF `cell.make_kpts`) has fractional points $f_i = \mathrm{num}_i/(2N_i)$
along $\mathbf b_i$, with integer numerators

$$ \mathrm{num}_i = 2m_i \ \text{(Gamma-centred)}, \qquad \mathrm{num}_i = 2m_i + 1 - N_i \ \text{(Monkhorst–Pack)}, \qquad m_i = 0, \dots, N_i - 1 . $$

For odd $N_i$ the two are the same set modulo the reciprocal lattice. For
even $N_i$ the Monkhorst–Pack set is shifted by half a step and does not
contain $\Gamma$.

**Bloch AOs.** Build one function per AO and per $k$ by summing the copies
with a phase:

$$
\chi_{\mu k}(\mathbf r) = \sum_{\mathbf L}e^{ik\cdot\mathbf L}\phi_\mu(\mathbf r - \mathbf L) .
$$

Translating $\chi_{\mu k}$ by a lattice vector multiplies it by a phase, which
is Bloch's theorem for a basis function. Now take the overlap of two of them
over a Born–von Kármán supercell of $N_k$ cells. Write $\mathbf L' = \mathbf L + \mathbf M$
and use translation invariance,
$\langle\mu_{\mathbf L}|\nu_{\mathbf L+\mathbf M}\rangle = \langle\mu_0|\nu_{\mathbf M}\rangle$:

$$ \langle\chi_{\mu k}|\chi_{\nu k'}\rangle = \sum_{\mathbf L}e^{i(k'-k)\cdot\mathbf L}\sum_{\mathbf M}e^{ik'\cdot\mathbf M}\langle\mu_0|\nu_{\mathbf M}\rangle = N_k\,\delta_{kk'}\,S_{\mu\nu}(k') . $$

The sum over $\mathbf L$ of the mesh phase is $N_k\delta_{kk'}$ (claim `mesh`
of the proof below). Every one-electron matrix is block-diagonal in $k$ the
same way:

$$ S_{\mu\nu}(k) = \sum_{\mathbf L}e^{ik\cdot\mathbf L}\langle\mu_0|\nu_{\mathbf L}\rangle , $$

and $h(k)$ likewise. Real AOs give real lattice blocks, so
$X(-k) = X(k)^*$ for every one-particle matrix. The code computes every
phase from the integer $\sum_i\mathrm{num}_in_iD/(2N_i) \bmod D$,
$D = \prod_i 2N_i$, because $k\cdot\mathbf L = 2\pi$ times that integer over
$D$. The reduction is exact, so $X(-k) = X(k)^*$ holds bit for bit.

> **Verified equation {#eq:pbc-kscf-mesh}** · the mesh and its phases
>
> The Gamma-centred and Monkhorst-Pack numerators give the PySCF fractional
> points; for odd $N$ the two meshes are the same set modulo the reciprocal
> lattice. Phases built from the integer numerators satisfy
> $X(-k) = X(k)^*$ for every one-particle matrix.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_kpoint_corr_sympy.py`, claim `mesh` |
> | Negative control | none in the script; the code test pins the points to PySCF |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kpts.rs::monkhorst_pack` |
> | Code test | `monkhorst_pack_points_and_mesh_madelung_match_pyscf` in `crates/ferric-pbc/tests/pbc_krhf.rs` |
>
> <!-- verified: id=pbc.kscf.mesh; script=scripts/pbc_kpoint_corr_sympy.py; claim=mesh; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kpts.rs::monkhorst_pack; rust_test=ferric-pbc/tests/pbc_krhf.rs::monkhorst_pack_points_and_mesh_madelung_match_pyscf; registry=pbc-hf -->

**Pair densities carry momentum.** The two-electron terms contract pair
densities $\chi^*_{\mu k}\chi_{\nu k'}$. Translate one by $\mathbf L$ and it
picks up $e^{i(k'-k)\cdot\mathbf L}$. Its Fourier transform is therefore
nonzero only on $\mathbf K = \mathbf G + q$, $q = k' - k$:

$$ P^{k'}_{\mu\nu}(\mathbf K) = \sum_{\mathbf L}e^{ik'\cdot\mathbf L}\int\phi_\mu\,\phi_\nu(\cdot - \mathbf L)\,e^{-i\mathbf K\cdot\mathbf r} , $$

the transform of section @sec:pair-ft with a phase in the image sum
(`ferric-pbc/src/kdense_aft.rs::build`). Only the ket's image sum carries a
phase: the bra's Bloch sum has been removed by translation invariance, as in
the overlap above, which leaves the factor $N_k\delta$ of the mesh identity. Coulomb pairs a function with its
own $k$, so $q = 0$ and the kernel is taken at $\mathbf G$. Exchange pairs
$k$ with every $k'$, so the kernel is taken at $\mathbf G + q$. The only term
dropped is $\mathbf K = 0$.

**Energy and Fock matrix.** With orbitals normalized per cell and
$D(k) = 2C_o(k)C_o(k)^{\mathsf H}$ (`ferric-pbc/src/kscf.rs::solve_k_closed_shell`):

$$
\begin{aligned}
F(k) &= h(k) + J(k) - \tfrac12K(k), \\
J_{\mu\nu}(k) &= \frac{1}{N_k}\sum_{k'}\frac{1}{\Omega}\sum_{\mathbf G\neq0}v(\mathbf G)\,
 P^{k}_{\mu\nu}(\mathbf G)\sum_{\lambda\sigma}P^{k'}_{\lambda\sigma}(\mathbf G)^*D_{\lambda\sigma}(k'), \\
K_{\mu\nu}(k) &= \frac{1}{N_k}\sum_{k'}\frac{1}{\Omega}\sum_{\mathbf K\in\mathbf G+q,\ \mathbf K\neq0}
 v(\mathbf K)\sum_{\lambda\sigma}P^{k'}_{\mu\lambda}(\mathbf K)P^{k'}_{\nu\sigma}(\mathbf K)^*D_{\lambda\sigma}(k')
 + v_M\,S(k)D(k)S(k), \\
E/\text{cell} &= \frac{1}{N_k}\sum_k\tfrac12\operatorname{Re}\operatorname{tr}\big[(h(k) + F(k))D(k)\big] + E_{nn}.
\end{aligned}
$$

Every $1/N_k$ is an average over the mesh: the density at $k'$ contributes
to the potential at $k$ with weight $1/N_k$, and the energy per cell is the
mesh average of the per-$k$ traces. The Madelung term is the exception. $v_M$
is the constant of the $\operatorname{diag}(N)$ supercell
(`ferric-pbc/src/kpts.rs::madelung`), added at every $k$ with no $1/N_k$
(PySCF `_ewald_exxdiv_for_G0`). The supercell is the cell whose $\Gamma$
calculation the mesh reproduces, so the probe charge of section @sec:exchange-divergence has the
supercell's images.

**The mesh is the supercell.** For a Gamma-centred mesh, $\{\mathbf G + q\}$ is
the reciprocal lattice of the $\operatorname{diag}(N)$ supercell. Build the
supercell density

$$ D^\text{sc}_{(\mu\mathbf L_1),(\nu\mathbf L_2)} = \frac{1}{N_k}\sum_k e^{ik\cdot(\mathbf L_1 - \mathbf L_2)}D_{\mu\nu}(k) . $$

Then the $J$, $K$ and energy above are, term by term, the Gamma ones of the
supercell per cell, and
$X(k) = \sum_{\mathbf L}e^{ik\cdot\mathbf L}X^\text{sc}_{(\mu0),(\nu\mathbf L)}$
maps the supercell Fock matrix to $F(k)$. A shifted mesh is a
twisted-boundary supercell and has no such anchor.

The anchor in numbers, from the `4cd32d995` build: H2/STO-3G in a 5 Bohr cubic
cell on a $1\times1\times3$ Gamma-centred mesh, against the tripled cell at
$\Gamma$, per primitive cell. The two agree to $5\times10^{-14}$ Ha under both
`exxdiv` conventions:

```python
import ferric

BOHR = 0.529177210903
basis = ferric.BasisSet.bundled("sto-3g")
a = 5.0 * BOHR
prim = ferric.Molecule.from_xyz_string("2\nH2\nH 0 0 0\nH 0 0 0.74\n")
lat = [[a, 0, 0], [0, a, 0], [0, 0, a]]
sc_xyz = "6\nH2x3\n" + "".join(f"H 0 0 {i * a:.10f}\nH 0 0 {i * a + 0.74:.10f}\n" for i in range(3))
sc = ferric.Molecule.from_xyz_string(sc_xyz)
lat3 = [[a, 0, 0], [0, a, 0], [0, 0, 3 * a]]
for exx in ("ewald", "none"):
    k = ferric.run_rhf_kpts(prim, lat, basis, (1, 1, 3), exxdiv=exx)
    g = ferric.run_rhf_gamma(sc, lat3, basis, exxdiv=exx)
    print(f"exxdiv={exx:5s}  E(1x1x3 mesh)/cell={k.energy:.12f}  "
          f"E(supercell)/3={g.energy / 3:.12f}  diff={k.energy - g.energy / 3:.2e}")
```

```text
exxdiv=ewald  E(1x1x3 mesh)/cell=-1.228803447495  E(supercell)/3=-1.228803447495  diff=-4.95e-14
exxdiv=none   E(1x1x3 mesh)/cell=-1.077069004631  E(supercell)/3=-1.077069004631  diff=-4.91e-14
```

**Check the Gamma limit.** With $N_k = 1$ the only point is $k = 0$, every
phase is 1, $q = 0$, $v_M$ is the cell's own constant, and the formulas are
those of sections @sec:exchange-divergence and @sec:rsgdf. The force and stress tests in sections @sec:forces
and @sec:stress use this: a one-point mesh must give the Gamma numbers.

> **Verified equation {#eq:pbc-kscf-supercell}** · the closed-shell k-mesh is the Gamma supercell
>
> $J(k)$ with the kernel at $\mathbf G$, $K(k)$ with the kernel at
> $\mathbf G + q$ and the factor $1/N_k$, the Madelung term
> $v_MS(k)D(k)S(k)$ with no $1/N_k$, and the two-electron energy
> $N_k^{-1}\sum_k\tfrac12\operatorname{Re}\operatorname{tr}[(J - \tfrac12K)(k)D(k)]$
> reproduce the supercell's Gamma $J$, $K$ and two-electron energy per cell.
> The one-electron term maps the same way through
> $X(k) = \sum_{\mathbf L}e^{ik\cdot\mathbf L}X^\text{sc}_{(\mu0),(\nu\mathbf L)}$
> (claim `mesh`).
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_kpoint_corr_sympy.py`, claim `krhf-supercell` |
> | Negative control | the runner's two mutations: the Madelung term divided by $N_k$, and the exchange kernel taken at $\mathbf G$ instead of $\mathbf G + q$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kscf.rs::solve_k_closed_shell` |
> | Code test | `h2_1x1x3_mesh_is_the_gamma_supercell` in `crates/ferric-pbc/tests/pbc_krhf.rs` |
>
> <!-- verified: id=pbc.kscf.supercell; script=scripts/pbc_kpoint_corr_sympy.py; claim=krhf-supercell; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kscf.rs::solve_k_closed_shell; rust_test=ferric-pbc/tests/pbc_krhf.rs::h2_1x1x3_mesh_is_the_gamma_supercell; registry=pbc-hf -->

The proof script works in one dimension with s Gaussians. The $k$-point
bookkeeping it checks (Bloch phases, the momentum transfer $q$, the $1/N_k$
normalizations, the Madelung constant per $k$) does not depend on the
dimension.

**Open shells.** Per spin, $D_\sigma(k) = C_{\sigma,o}C_{\sigma,o}^{\mathsf H}$
and (`ferric-pbc/src/kuscf.rs::solve_kuhf`)

$$
F_\sigma(k) = h(k) + J[D_\alpha + D_\beta]{}(k) - K[D_\sigma]{}(k),\qquad
E/\text{cell} = \frac{1}{N_k}\sum_{k,\sigma}\tfrac12\operatorname{Re}\operatorname{tr}\big[(h + F_\sigma)D_\sigma\big] + E_{nn},
$$

where $K[D_\sigma]$ carries $v_MSD_\sigma S$ with coefficient 1: the builder is
linear in the density, and there is no per-spin $\tfrac12$. Occupations are a
global aufbau per spin over the whole mesh. ROHF and ROKS combine the same
per-spin Fock matrices into the Guest–Saunders (Roothaan) effective Fock on
one orbital set: at Gamma through `ferric_scf::rohf`, on a mesh in
`ferric-pbc/src/kroks.rs::solve_krohf` (PySCF `get_roothaan_fock`). The
effective Fock matrix couples the closed, open and virtual blocks of one
orbital set (verified equation @eq:scf-rohf-gradient). On a mesh that coupling is formed per $k$
from $F_\alpha(k)$ and $F_\beta(k)$ in the MO basis of that $k$; the
occupations, which decide which orbitals are closed, open or virtual, come
from one filling of all $k$ together. Section @sec:kpoint-scf-rohf derives this.

> **Verified equation {#eq:pbc-kscf-uhf}** · the open-shell k-mesh is the Gamma supercell
>
> Per spin, $F_\sigma(k) = h + J[D_\alpha + D_\beta] - K[D_\sigma]$ with the
> Madelung term at coefficient 1 inside $K[D_\sigma]$, and the per-spin
> energy sum, reproduce the supercell's unrestricted Gamma energy.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_kpoint_corr_sympy.py`, claim `kuhf-supercell` |
> | Negative control | the `krhf-supercell` mutations act on the shared builder |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kuscf.rs::solve_kuhf` |
> | Code test | `tri_triplet_1x1x3_is_the_gamma_supercell_uhf` in `crates/ferric-pbc/tests/pbc_kuhf.rs` |
>
> <!-- verified: id=pbc.kscf.uhf; script=scripts/pbc_kpoint_corr_sympy.py; claim=kuhf-supercell; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kuscf.rs::solve_kuhf; rust_test=ferric-pbc/tests/pbc_kuhf.rs::tri_triplet_1x1x3_is_the_gamma_supercell_uhf; registry=pbc-hf -->

The Madelung shift of the occupied levels, which explains why `none` and
`ewald` share their densities, is box @eq:pbc-exxdiv-level-shift in section @sec:exchange-divergence. Per spin the
energy moves by $-v_M(N_\alpha + N_\beta)/2$.

**Kohn–Sham.** With an exact-exchange fraction $a$
(`ferric-pbc/src/kscf.rs::solve_krks_injected`):

$$
F(k) = h(k) + J(k) - \tfrac a2K(k) + V_{xc}(k),\qquad
E/\text{cell} = \frac{1}{N_k}\sum_k\operatorname{Re}\operatorname{tr}\big[D(k)\big(h + \tfrac12J - \tfrac a4K\big)(k)\big] + E_{xc} + E_{nn},
$$

$$
\rho(\mathbf r) = \frac{1}{N_k}\sum_k\sum_{\mu\nu}D_{\mu\nu}(k)\,\chi_{\mu k}(\mathbf r)\chi_{\nu k}(\mathbf r)^*,\qquad
V_{xc}(k)_{\mu\nu} = \int_\text{cell}\chi_{\mu k}^*\,v_\rho\,\chi_{\nu k} + \text{(GGA terms)} .
$$

$V_{xc}(k)$ is the $D(k)$ derivative of $E_{xc}$ times $N_k$, the same
convention as $h$, $J$ and $K$. The injected $K$ carries the Madelung term,
so it is scaled by $a$ with the rest of the exchange. The GGA terms need
$\nabla\chi_{\mu k}$. In this gauge,
$\chi_{\mu k}(\mathbf r) = \sum_{\mathbf L}e^{ik\cdot\mathbf L}\phi_\mu(\mathbf r - \mathbf L)$,
the phase does not depend on $\mathbf r$, so
$\nabla\chi_{\mu k} = \sum_{\mathbf L}e^{ik\cdot\mathbf L}\nabla\phi_\mu(\mathbf r - \mathbf L)$
with no extra $ik$ term; the molecular GGA and meta-GGA kernels apply to the
Bloch sums unchanged. UKS and ROKS use the per-spin densities and the
open-shell Fock matrices above, with $V_{xc,\sigma}(k)$ added per spin
(`ferric-pbc/src/kuks.rs::solve_kuks`, `ferric-pbc/src/kroks.rs::solve_kroks`).

**The cell integral.** The grid is the molecular atom-centred grid on the
cell's atoms only, each point weighted by its home atom's partition weight
evaluated in the infinite crystal, with every image atom within a cutoff $D$
of the point as a competitor (`ferric-pbc/src/dft.rs::PeriodicGrid`; SSF by
default). Write $w_{A,\mathbf L}$ for the weight of image $A + \mathbf L$.
Translation covariance gives $w_{A,\mathbf L}(\mathbf r) = w_{A,0}(\mathbf r - \mathbf L)$
and the weights sum to one over all atoms and images. For a lattice-periodic
$f$,

$$ \int_\text{cell}f = \sum_{\mathbf L}\sum_{A\in\text{cell}}\int_\text{cell}w_{A,\mathbf L}f = \sum_{A\in\text{cell}}\int_{\mathbb R^3}w_{A,0}\,f , $$

because the translated cells tile space and $f$ is periodic (@eq:pbc-xc-cell-integral). So the full
atomic grid of each cell atom, with no cut at the cell boundary, integrates
over one cell. The cutoff $D$ keeps an exact partition of unity only when
every point has an atom within $D$, so `PeriodicGrid::build` refuses a $D$
below a bound on the covering radius. The range-separated exchange $K$ of a
CAM hybrid uses the kernel of section @sec:exchange-divergence. Section
@sec:periodic-xc derives the quadrature, $V_{xc}(k)$ and the partition-weight
derivatives in the force and stress, and section @sec:periodic-xc-mgga the
meta-GGA $\tau$ terms.

## Restricted open shells on a mesh {#kpoint-scf-rohf}

ROHF and ROKS use one orbital set for both spins: at each $k$, closed orbitals $c$
(occupied twice), open ones $o$ (occupied by $\alpha$) and virtual ones $v$. The energy is
the unrestricted functional $E[D_\alpha, D_\beta]$ of this section on

$$ D_\beta(k) = C_cC_c^{\mathsf H},\qquad D_\alpha(k) = C_cC_c^{\mathsf H} + C_oC_o^{\mathsf H},\qquad C(k)^{\mathsf H}S(k)C(k) = 1 . $$

Section @sec:energy-functionals treats the molecular case with real orbitals. Here the
orbitals are complex, there is one set per $k$, and the number of closed and open
levels can differ from one $k$ to the next. This subsection derives the
stationarity condition, the matrix whose eigenvectors satisfy it, and the
energy-weighted density of the force and stress.

| Symbol | Code |
|---|---|
| $F_\alpha(k)$, $F_\beta(k)$ | `fa[k]`, `fb[k]` |
| $P_c$, $P_o$, $P_v$ | `pc`, `po`, `pv` |
| $F_\text{eff}(k)$ | `ferric-pbc/src/kroks.rs::roothaan_fock_k` |
| occupation labels 2, 1, 0 | `ferric-pbc/src/kroks.rs::roothaan_occupations` |
| $g$ | `ferric-pbc/src/kuxcgrad.rs::ro_orbital_gradient_k` |

**The gradient.** An allowed variation keeps $C^{\mathsf H}SC = 1$. Write it as
$C(k) \to C(k)e^{\kappa(k)}$ with $\kappa^{\mathsf H} = -\kappa$. The Fock matrices carry the
normalization $\delta E = N_k^{-1}\sum_{k\sigma}\operatorname{Re}\operatorname{tr}[F_\sigma\,\delta D_\sigma]$.
With $f_\sigma = C^{\mathsf H}F_\sigma C$ and $n_\sigma$ the diagonal matrix of
occupations, $\delta D_\sigma = C[\kappa, n_\sigma]C^{\mathsf H}$ and

$$ \delta E = \frac1{N_k}\sum_{k\sigma}\operatorname{Re}\sum_{pq}(f_\sigma)_{qp}\,\kappa_{pq}(n_{\sigma q} - n_{\sigma p}) . $$

A pair contributes for the spins in which $p$ and $q$ are occupied differently:
both for $vc$, only $\alpha$ for $vo$, only $\beta$ for $oc$. The terms $pq$ and $qp$ are complex
conjugates, so

$$ \delta E = \frac2{N_k}\sum_k\operatorname{Re}\sum_{pq}\kappa_{pq}^*g_{pq},\qquad
g_{vc} = (f_\alpha + f_\beta)_{vc},\quad g_{vo} = (f_\alpha)_{vo},\quad g_{oc} = (f_\beta)_{oc} . \label{eq:pbc-kro-gradient} $$

**No gradient between different $k$.** A general rotation of the crystal's orbitals also mixes
$k$ with $k'$. Its first-order term contains $\langle\psi_{pk}|F_\sigma|\psi_{qk'}\rangle$. The
densities are lattice-periodic, so $F_\sigma$ commutes with the translations and that
element is 0. $g(k) = 0$ at every $k$ is therefore the condition for the whole crystal.
This says nothing about the second order: a stationary state with the periodicity of the cell
can be unstable against one with a longer period.

**The effective matrix.** We want a Hermitian matrix that has $g$ in its off-diagonal
blocks. The projectors are $P_c = D_\beta S$, $P_o = (D_\alpha - D_\beta)S$ and
$P_v = 1 - D_\alpha S$. On an orbital, $P_cC = C\operatorname{diag}(1_c, 0, 0)$ and so on, because
$C^{\mathsf H}SC = 1$. With $F_c = \tfrac12(F_\alpha + F_\beta)$ the code forms

$$ F_\text{eff} = M + M^{\mathsf H},\qquad
M = \tfrac12\sum_{x\in\{c,o,v\}}P_x^{\mathsf H}F_cP_x + P_o^{\mathsf H}F_\beta P_c + P_o^{\mathsf H}F_\alpha P_v + P_v^{\mathsf H}F_cP_c . \label{eq:pbc-kro-feff} $$

Every term places one Fock matrix in one block, so

| $C^{\mathsf H}F_\text{eff}C$ | $c$ | $o$ | $v$ |
|---|---|---|---|
| $c$ | $F_c$ | $F_\beta$ | $F_c$ |
| $o$ | $F_\beta$ | $F_c$ | $F_\alpha$ |
| $v$ | $F_c$ | $F_\alpha$ | $F_c$ |

If the orbitals of $D_\alpha$, $D_\beta$ are eigenvectors of $F_\text{eff}(k)$, the off-diagonal
blocks vanish and $g(k) = 0$. The converse holds up to rotations within each class, which change
neither the densities nor the energy. The adjoint, not the transpose, appears in $M$: away
from $k = 0$ and the zone-boundary points the matrices are complex.

**The convergence measure.** The DIIS error is the commutator with the total density. In
the MO basis the total density is $\operatorname{diag}(2, 1, 0)$, so element $pq$ of
$[f_\text{eff}, n]$ is $(f_\text{eff})_{pq}(n_q - n_p)$: the factor is 2 on $vc$ and 1 on
$vo$ and $oc$. With the block table this is $g - g^{\mathsf H}$ exactly, with no reweighting.

**The mesh is the supercell.** The projectors, $F_\sigma$ and $S$ of the supercell are block
diagonal in $k$, and @eq:pbc-kro-feff contains products and adjoints only. So the supercell's
effective matrix is block diagonal with blocks $F_\text{eff}(k)$. The same is not true of an
occupation made $k$ by $k$: the supercell fills its lowest levels wherever they are.

**Occupation.** The code sorts the levels of all $k$ together. The $N_\beta N_k$ lowest
eigenvalues of $F_\text{eff}$ become closed and the next $(N_\alpha - N_\beta)N_k$ become open
(`OpenOrbitalRule::RoothaanOrder`, the default). PySCF's `KROHF.get_occ` orders the levels
above the closed ones by $\varepsilon^\alpha = c^{\mathsf H}F_\alpha c$ instead; that is
`OpenOrbitalRule::AlphaEnergy`, and on some meshes it alternates between two states
(`alpha_energy_rule_is_pyscf_get_occ_including_its_cycle` in
`crates/ferric-pbc/tests/pbc_kroks.rs`). The eigenvalues of $F_\text{eff}$ depend on the choice $F_c$ of the diagonal
blocks, so this filling is a rule and not a consequence of the variational principle. The
energy of a given fixed point does not depend on the choice; which fixed point is reached can.

**The Madelung term.** With `exxdiv = ewald`, $F_\sigma$ contains $-\alpha v_MSD_\sigma S$, which is
$-\alpha v_Mn_\sigma$ in the MO basis. It is diagonal, so no off-diagonal block changes, and the
orbitals are those of `none`. The diagonal of $F_\text{eff}$ moves by $-\alpha v_M$ for closed,
$-\tfrac12\alpha v_M$ for open and 0 for virtual levels. $\varepsilon^\alpha$ of an open level moves by
$-\alpha v_M$. So the shift favours the levels that are already occupied, which is why the staged
start of section @sec:exchange-divergence is the default here too.

> **Verified equation {#eq:pbc-kro-fock}** · the effective Fock matrix on a mesh
>
> For complex Hermitian Fock matrices, $C^{\mathsf H}F_\text{eff}C$ has the block table and its commutator with
> $D_\alpha + D_\beta$ is $g - g^{\mathsf H}$ (symbolic). On a four-point mesh with 2, 1, 0, 1 closed and
> 0, 1, 2, 1 open levels, @eq:pbc-kro-gradient is the derivative of the energy per cell, rotations
> between different $k$ have none, and the supercell's effective matrix is the Bloch sum of $F_\text{eff}(k)$. The coded iteration with
> the global occupation converges to $|g| < 10^{-11}$ with those unequal counts, and
> small rotations of that state raise the energy.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_kro_fock_sympy.py`, claims `kro-blocks`, `kro-gradient`, `kro-supercell`, `kro-fixed-point`, `kro-madelung` |
> | Negative control | the runner puts $F_\alpha$ in the closed–open block, drops the $\tfrac12$ of one diagonal block, and occupies the closed levels $k$ by $k$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kroks.rs::roothaan_fock_k`, `ferric-pbc/src/kroks.rs::roothaan_occupations` |
> | Code test | `k_mesh_is_the_gamma_supercell`, `pyscf_krohf_kroks_pins` in `crates/ferric-pbc/tests/pbc_kroks.rs` |
>
> <!-- verified: id=pbc.kro.fock; script=scripts/pbc_kro_fock_sympy.py; claim=kro-fixed-point; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kroks.rs::roothaan_fock_k; rust_test=ferric-pbc/tests/pbc_kroks.rs::k_mesh_is_the_gamma_supercell; registry=pbc-kro-fock -->

<!-- excerpt: ferric-pbc/src/kroks.rs::roothaan_fock_k -->
```rust
let fc = (fa + fb).mapv(|z| z * 0.5);
let pc = db.dot(s);
let po = (da - db).dot(s);
let pv = Array2::<Complex64>::eye(n) - da.dot(s);
let (pc_h, po_h, pv_h) = (herm_t(&pc), herm_t(&po), herm_t(&pv));
let mut f = pc_h.dot(&fc).dot(&pc).mapv(|z| z * 0.5);
f = f + po_h.dot(&fc).dot(&po).mapv(|z| z * 0.5);
f = f + pv_h.dot(&fc).dot(&pv).mapv(|z| z * 0.5);
f = f + po_h.dot(fb).dot(&pc);
f = f + po_h.dot(fa).dot(&pv);
f = f + pv_h.dot(&fc).dot(&pc);
let fh = herm_t(&f);
f + fh
```

**The energy-weighted density.** The force and stress need the response of the energy to
$\delta S(k)$. Orthonormality is restored by
$\delta C = -\tfrac12C(C^{\mathsf H}\delta S\,C)$ plus a unitary rotation, and at $g = 0$ the rotation costs
nothing. With $Q = CC^{\mathsf H} = S^{-1}$,

$$ \delta D_\sigma = -\tfrac12\big(Q\,\delta S\,D_\sigma + D_\sigma\,\delta S\,Q\big),\qquad
\delta E = -\frac1{N_k}\sum_{k\sigma}\operatorname{Re}\operatorname{tr}\big[D_\sigma F_\sigma Q\,\delta S\big] . $$

Split $Q = D_\alpha + C_vC_v^{\mathsf H}$. The virtual part collects $(f_\alpha + f_\beta)_{cv}$ and
$(f_\alpha)_{ov}$, which are zero at $g = 0$. What is left is

$$ \delta E = -\frac1{N_k}\sum_k\operatorname{Re}\operatorname{tr}\big[W_\text{RO}\,\delta S\big],\qquad
W_\text{RO} = \operatorname{sym}\big(D_\alpha F_\alpha D_\alpha + D_\alpha F_\beta D_\beta\big), \label{eq:pbc-kro-w} $$

with $\operatorname{sym}$ the Hermitian part. This replaces $\sum_\sigma D_\sigma F_\sigma D_\sigma$ of
the unrestricted force. The two differ by the open–closed block of $F_\beta$,

$$ W_\text{RO} - \sum_\sigma D_\sigma F_\sigma D_\sigma = \tfrac12\big[C_o(f_\beta)_{oc}C_c^{\mathsf H} + \text{h.c.}\big], $$

which is zero at convergence. $F_\text{eff}$ must not appear in $W$: its diagonal blocks are
a choice, and $W$ is not. Because the derivation uses $g = 0$, the force code computes $g$ and refuses a
state above `ferric-pbc/src/grad.rs::RO_ORBITAL_GRADIENT_TOL`.

> **Verified equation {#eq:pbc-kro-weighted}** · the restricted open-shell energy-weighted density
>
> At the converged state of the box above, @eq:pbc-kro-w is the derivative of the energy
> per cell with respect to the overlap matrices at every $k$, to $10^{-10}$. At
> arbitrary orbitals $W_\text{RO}$ differs from $\sum_\sigma D_\sigma F_\sigma D_\sigma$ by half
> the closed–open $\beta$ block, to $10^{-12}$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_kro_fock_sympy.py`, claim `kro-overlap` |
> | Negative control | the runner replaces $D_\alpha F_\beta D_\beta$ by $D_\beta F_\beta D_\beta$, which the identity detects |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kuxcgrad.rs::kpoint_roks_gradient` |
> | Code test | `w_ro_mutants_and_the_fock_guard`, `ro_force_matches_fd` in `crates/ferric-pbc/tests/pbc_kuxcgrad_ro.rs` |
>
> <!-- verified: id=pbc.kro.weighted; script=scripts/pbc_kro_fock_sympy.py; claim=kro-overlap; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kuxcgrad.rs::kpoint_roks_gradient; rust_test=ferric-pbc/tests/pbc_kuxcgrad_ro.rs::ro_force_matches_fd; registry=pbc-kro-fock -->

**What is not proven.** The proof's crystal has random translation-invariant integrals; the
integrals themselves are the subject of the earlier sections. No statement is made that the
iteration converges, or that its fixed point is the global minimum.

## The algorithm {#kpoint-scf-algorithm}

| Step | What | Function |
|---|---|---|
| 1 | mesh, phases, supercell Madelung constant | `ferric-pbc/src/kpts.rs::{monkhorst_pack,madelung}` |
| 2 | $S(k)$, $h(k)$, orthogonalizer: eigenvectors of $S(k)$ with eigenvalue $\ge$ `lindep` ($10^{-6}$), scaled by $\lambda^{-1/2}$ | `ferric-pbc/src/kscf.rs::complex_canonical_orthogonalizer` |
| 3 | $J(k)$, $K(k)$ from the pair transforms (dense) or the $k$-point fit (`rsgdf`) | `ferric-pbc/src/kdense_aft.rs::build`, `ferric-pbc/src/rsgdf/kpoint.rs::KRsGdf` |
| 4 | diagonalize one of each $\{k, -k\}$; $C(-k) = C(k)^*$, $\varepsilon(-k) = \varepsilon(k)$ | `ferric-pbc/src/kscf.rs::diagonalize_all` |
| 5 | occupy the $N_kN_e/2$ lowest levels over the whole mesh (PySCF `KRHF.get_occ`); a converged gap below `min_gap` is an error | `ferric-pbc/src/kscf.rs::aufbau` |
| 6 | DIIS on $X^{\mathsf H}(FDS - SDF)X$ stacked over $k$, Gram $\operatorname{Re}\sum_k\langle e_i, e_j\rangle$, real weights | method `step` of `ferric-pbc/src/kscf.rs::KDiis` |

Step 4 halves the diagonalizations: $F(-k) = F(k)^*$, so the eigenvectors at
$-k$ are the conjugates of those at $k$. Step 5 fills levels over the whole
mesh, not per $k$, so two points can hold different numbers of occupied
levels; the correlation methods of section @sec:mp2-drpa refuse such a reference.

The energy is assembled in one loop of
`ferric-pbc/src/kscf.rs::solve_k_closed_shell`:

<!-- excerpt: ferric-pbc/src/kscf.rs::solve_k_closed_shell -->
```rust
        let mut e_elec = 0.0;
        for k in 0..nk {
            let hf = &inj.h[k] + &f_nox[k];
            // Re tr[(h + F) D] = Re Σ_mn (h+F)_mn D_nm
            let mut tr = 0.0;
            for m in 0..n {
                for nu in 0..n {
                    tr += (hf[(m, nu)] * dm[k][(nu, m)]).re;
                }
            }
            e_elec += 0.5 * tr;
        }
        let energy = e_elec * inv_nk + e_xc + inj.vnn;
```

| Symbol | Code |
|---|---|
| $h(k) + F(k)$, $F$ without $V_{xc}$ | `hf` (`f_nox`) |
| $E_{xc}$ (0 for HF) | `e_xc` |
| $D(k)$ | `dm[k]` |
| $N_k^{-1}$ | `inv_nk` |
| $E_{nn}$ | `inj.vnn` |

The Fock matrix in the trace has no $V_{xc}$: for Kohn–Sham,
$\tfrac12\operatorname{tr}[(h + F_\text{no xc})D]$ is the
$h + \tfrac12J - \tfrac a4K$ part of the energy, and $E_{xc}$ is added as a
number.

## Options {#kpoint-scf-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `[cell] kmesh`, `kmesh=` | three positive integers | none (Gamma point) | the mesh |
| `[cell] centring` | `"gamma"`, `"mp"` | `"gamma"` | Gamma-centred or Monkhorst-Pack; only the Gamma-centred mesh has the supercell anchor |
| `[cell] exxdiv` | `"ewald"`, `"none"` | `"ewald"` | the Madelung term of section @sec:exchange-divergence |
| `[cell] ewald_start` | `"staged"`, `"direct"` | `"staged"` | open shells: converge with `none`, then restart with `ewald` |
| `[cell] jk` | `"dense"`, `"rsgdf"` | `"dense"` | section @sec:rsgdf |
| `min_gap` (`KScfConfig`) | Ha | $10^{-6}$ | a converged HOMO–LUMO gap on the mesh below it is an error |

## Numerical anchors {#kpoint-scf-numerical-anchors}

| Quantity | Bar | Test |
|---|---|---|
| $1\times1\times3$ and $2\times2\times2$ meshes against the explicit supercell, both `exxdiv` | $10^{-11}$ Ha | `crates/ferric-pbc/tests/pbc_krhf.rs` `h2_1x1x3_mesh_is_the_gamma_supercell`, `h2_2x2x2_mesh_is_the_gamma_supercell` |
| PySCF `KRHF` with AFTDF | $10^{-9}$ Ha | `h2_1x1x2_matches_pinned_pyscf_krhf_aftdf` |
| exchange kernel without the $q$ shift, a phase sign flip, the primitive-cell Madelung constant | each detected | `mutant_kernel_without_q_shift_is_caught`, `mutant_phase_sign_in_pair_ft_is_caught`, `mutant_primitive_madelung_is_caught_and_leaves_exxdiv_none_exact` |
| time reversal and Hermiticity of the Bloch matrices | | `bloch_convention_time_reversal_and_hermiticity` |

## Limits {#kpoint-scf-limits}

- Insulators only: the global aufbau refuses a converged gap below
  `min_gap` ($10^{-6}$ Ha). There is no smearing.
- A shifted (Monkhorst-Pack, even $N$) mesh is a twisted-boundary supercell
  and has no supercell anchor; it is pinned to PySCF instead
  (`h2_shifted_mp_1x1x2_matches_pinned_pyscf_krhf_aftdf` in
  `crates/ferric-pbc/tests/pbc_krhf.rs`; `shifted_mesh_triclinic_krks_matches_pinned_pyscf`
  and `shifted_mesh_cubic_krks_matches_pinned_pyscf` in
  `crates/ferric-pbc/tests/pbc_krks_shifted.rs`).

## Sources {#kpoint-scf-sources}

| Source | What it gives |
|---|---|
| `scripts/pbc_kpoint_corr_sympy.py`, `scripts/pbc_kro_fock_sympy.py` | the proofs |
| C. C. J. Roothaan, *Rev. Mod. Phys.* **32**, 179 (1960); M. F. Guest and V. R. Saunders, *Mol. Phys.* **28**, 819 (1974) | the restricted open-shell equations and the choice of the effective matrix |
| PySCF `pyscf.pbc.scf.khf` | the conventions (`get_occ`, `_ewald_exxdiv_for_G0`) |
