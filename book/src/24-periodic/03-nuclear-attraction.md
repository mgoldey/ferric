# Ewald-split nuclear attraction {#nuclear-attraction}

<!-- status: ready; registry: pbc-ewald-pairft-stress, pbc-ecp -->

An electron in a crystal is attracted by every nucleus in every cell, and
that sum has the problem of section @sec:ewald: it diverges, here with the
opposite sign to the electron repulsion. In a neutral cell the two
divergences are the same $\mathbf G = 0$ term with opposite signs, so ferric
drops $\mathbf G = 0$ from both. What is left is evaluated with the same
Ewald split as the nuclear repulsion: a short-range erfc part in real space
through the three-centre integral engine, a long-range part in reciprocal
space through the pair transform of section @sec:pair-ft, and one constant that
removes the $\mathbf G = 0$ average the real-space part carries.

Section @sec:nuclear-attraction-three-parts-matrix derives the three parts and shows that their sum does not
depend on the split; @sec:nuclear-attraction-algorithm gives the algorithm and the code, @sec:nuclear-attraction-numerical-anchors the
anchors.

| Symbol | Meaning | Code name |
|---|---|---|
| $V_\text{SR}$, $V_\text{LR}$, $V_\text{G0}$ | the three parts | `periodic_hcore` |
| $\eta$ | the nuclear split | `PeriodicHcoreConfig::omega` |
| $c_0 = \pi/(\eta^2\Omega)$ | the $\mathbf G = 0$ constant | `c0` |
| $\zeta = 10^{16}$ | exponent of the Gaussian nuclei in $V_\text{SR}$ | `GAUSSIAN_NUCLEUS_EXPONENT` |
| $S^\text{latt}_{\mu\nu} = P_{\mu\nu}(0)$ | lattice overlap | `s` |

| Entry point | Location |
|---|---|
| Rust | `ferric-pbc/src/hcore.rs::{periodic_hcore,reciprocal_nuclear}` |
| Oracle | `ferric-pbc/src/hcore.rs::pure_aft_nuclear` ($\eta \to \infty$) |
| $k$-points | `crates/ferric-pbc/src/hcore/kpoint.rs` |

## Three parts, one matrix {#nuclear-attraction-three-parts-matrix}

The nuclear attraction of the AO pair $\mu\nu$ is

$$ V = V_\text{SR}(\eta) + V_\text{LR}(\eta) + V_\text{G0}(\eta) . $$

**The short-range part.** Split each nucleus's $1/r$ as in section @sec:ewald and
keep the erfc piece in real space:

$$ V_\text{SR} = -\sum_{\mathbf L}\sum_{C,\mathbf M} Z_C \Big\langle \mu_0 \Big| \frac{\operatorname{erfc}(\eta|\mathbf r - \mathbf R_C - \mathbf M|)} {|\mathbf r - \mathbf R_C - \mathbf M|}\Big| \nu_{\mathbf L}\Big\rangle . $$

The sum over $\mathbf L$ places the partner function in every cell; the sum
over $\mathbf M$ places every nucleus $C$ in every cell. Both are short
because erfc decays as a Gaussian.

**The long-range part.** The erf piece of all the nuclei is a smooth
periodic potential. Poisson summation over $\mathbf M$, with the transform of
section @sec:ewald, writes it as a Fourier series:

$$ \phi_\text{LR}(\mathbf r) = \frac{1}{\Omega}\sum_{\mathbf G}\frac{4\pi}{G^2}e^{-G^2/4\eta^2}\,S(\mathbf G)\,e^{i\mathbf G\cdot\mathbf r}, \qquad S(\mathbf G) = \sum_CZ_Ce^{-i\mathbf G\cdot\mathbf R_C} . $$

Integrate it against the lattice-summed pair density
$\sum_{\mathbf L}\phi_\mu\phi_{\nu,\mathbf L}$. For real AOs,
$\int\phi_\mu\phi_{\nu\mathbf L}\,e^{+i\mathbf G\cdot\mathbf r} = P_{\mu\nu}(\mathbf G)^*$,
so each $\mathbf G$ contributes $-\Omega^{-1}v_\eta(G)P^*_{\mu\nu}S$. The
terms at $\mathbf G$ and $-\mathbf G$ are complex conjugates, and their sum
is twice the real part. Drop $\mathbf G = 0$:

$$ V_\text{LR} = -\frac{1}{\Omega}\sum_{\mathbf G\neq 0}\frac{4\pi}{G^2}e^{-G^2/4\eta^2} \operatorname{Re}\big[P^*_{\mu\nu}(\mathbf G)\,S(\mathbf G)\big] . $$

**Per $\mathbf G \neq 0$, the two parts add to the bare kernel.** The
transform of the erfc kernel is

$$
\int\frac{\operatorname{erfc}(\eta r)}{r}e^{-i\mathbf G\cdot\mathbf r}d^3r
 = \frac{4\pi}{G^2}\big(1 - e^{-G^2/4\eta^2}\big) .
$$

Add the erf transform $(4\pi/G^2)e^{-G^2/4\eta^2}$: the Gaussian factors
cancel and the sum is the bare $4\pi/G^2$. So per $\mathbf G \neq 0$,
$V_\text{SR} + V_\text{LR}$ is the bare $-4\pi Z/(\Omega G^2)$ kernel, for
every $\eta$.

> **Verified equation {#eq:pbc-hcore-split}** · the erfc and erf parts add to the bare kernel
>
> $\operatorname{FT}[\operatorname{erfc}(\eta r)/r] = (4\pi/G^2)(1 - e^{-G^2/4\eta^2})$,
> so per $\mathbf G \neq 0$ the short- and long-range parts are the bare
> $-4\pi Z/(\Omega G^2)$ kernel.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ewald_pairft_stress_sympy.py`, part S3, claim `hcore-split` |
> | Negative control | none in the script; the code test checks that $V_\text{G0}$ is visible |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/hcore.rs::reciprocal_nuclear` |
> | Code test | `periodic_hcore_is_omega_independent_triclinic_sp` in `crates/ferric-pbc/tests/pbc_hcore.rs` |
>
> <!-- verified: id=pbc.hcore.split; script=scripts/pbc_ewald_pairft_stress_sympy.py; claim=hcore-split; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/hcore.rs::reciprocal_nuclear; rust_test=ferric-pbc/tests/pbc_hcore.rs::periodic_hcore_is_omega_independent_triclinic_sp; registry=pbc-ewald-pairft-stress -->

**At $\mathbf G = 0$, the real-space part carries an average.** The erfc
transform is finite at $G \to 0$:

$$ \lim_{G\to 0}\frac{4\pi}{G^2}\big(1 - e^{-G^2/4\eta^2}\big) = \int\frac{\operatorname{erfc}(\eta r)}{r}\,d^3r = \frac{\pi}{\eta^2} . $$

The real-space sum is a full lattice sum, so it contains this term: a
constant potential $-\pi Z_\text{tot}/(\eta^2\Omega)$, which acts on the
pair as that constant times the overlap. The convention of the chapter drops
$\mathbf G = 0$, so this average has to come out again:

$$ V_\text{G0} = +\frac{\pi Z_\text{tot}}{\eta^2\Omega}\,S^\text{latt}_{\mu\nu} = c_0Z_\text{tot}S^\text{latt}_{\mu\nu} . $$

With it, $V$ is independent of $\eta$ and equals the pure reciprocal-space
attraction with $\mathbf G = 0$ dropped. That is the convention that cancels
against the same term of $J$ in a neutral cell. It is the same constant
$c_0$ as the background of section @sec:ewald and the subtraction of section @sec:rsgdf.

> **Verified equation {#eq:pbc-hcore-g0}** · the $\mathbf G = 0$ constant
>
> $\int\operatorname{erfc}(\eta r)/r\,d^3r = \pi/\eta^2$, so the real-space
> erfc sum carries the average $-\pi Z_\text{tot}/(\eta^2\Omega)$ times the
> overlap, which $V_\text{G0} = +c_0Z_\text{tot}S$ removes; the total is the
> pure reciprocal attraction with $\mathbf G = 0$ dropped.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ewald_pairft_stress_sympy.py`, part S3, claim `hcore-g0` |
> | Negative control | none in the script |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/hcore.rs::periodic_hcore` |
> | Code test | `periodic_hcore_is_omega_independent_triclinic_sp` in `crates/ferric-pbc/tests/pbc_hcore.rs` |
>
> <!-- verified: id=pbc.hcore.g0; script=scripts/pbc_ewald_pairft_stress_sympy.py; claim=hcore-g0; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/hcore.rs::periodic_hcore; rust_test=ferric-pbc/tests/pbc_hcore.rs::periodic_hcore_is_omega_independent_triclinic_sp; registry=pbc-ewald-pairft-stress -->

**Check the limit $\eta \to \infty$.** The erfc part shrinks to nothing,
$c_0 \to 0$, and the Gaussian damping $e^{-G^2/4\eta^2}$ goes to 1. What is
left is the pure reciprocal sum
$-(1/\Omega)\sum_{\mathbf G\neq0}(4\pi/G^2)\operatorname{Re}[P^*S]$. That is
the oracle `pure_aft_nuclear`: no libint2, no real-space sum and no
$\mathbf G = 0$ bookkeeping, a construction independent of the split one.
The test compares the split $V$ at three values of $\eta$ with it.

**Gaussian nuclei.** The short-range part needs
$\langle\mu|\operatorname{erfc}(\eta r_C)/r_C|\nu\rangle$ for a point
nucleus. libint2's `erf_nuclear` and `erfc_nuclear` kernels are wrong in
libint2 2.7.2, the version ferric builds against, so ferric does not use them
(the workaround stays correct whatever a later version does). Each
nucleus is instead a unit-normalized s Gaussian of exponent
$\zeta = 10^{16}$ (PySCF's `fakemol_for_charges` value), and the integral
comes from the ordinary erfc three-centre engine, with the nucleus translated
by $\mathbf M$ and the partner by $\mathbf L$
(`Engine::compute_eri3_shifted`). A Gaussian charge has potential
$\operatorname{erf}(\sqrt\zeta r)/r$, which differs from $1/r$ only within
about $1/\sqrt\zeta$ of the nucleus. For a pair density $\rho$ the error is

$$ Z\int\rho\,\frac{\operatorname{erfc}(\sqrt\zeta r)}{r} \approx Z\rho(\mathbf R_C)\int\frac{\operatorname{erfc}(\sqrt\zeta r)}{r}\,d^3r = \frac{\pi Z\rho(\mathbf R_C)}{\zeta}, $$

by the same integral as above with $\eta = \sqrt\zeta$. The module
documentation evaluates it for an O 1s AO ($\rho(0) \approx Z^3/\pi \approx 163$):
$4\times10^3/\zeta$, which is $4\times10^{-13}$ Ha at $\zeta = 10^{16}$.

**Overlap and kinetic energy need no split.** The other two one-electron
matrices are lattice sums of ordinary integrals,

$$ S_{\mu\nu} = \sum_{\mathbf L}\langle\mu_0|\nu_{\mathbf L}\rangle, \qquad T_{\mu\nu} = \sum_{\mathbf L}\langle\mu_0|-\tfrac12\nabla^2|\nu_{\mathbf L}\rangle . $$

Both integrands are products of two Gaussians, so each term falls as
$e^{-\alpha\beta|\mathbf A - \mathbf B - \mathbf L|^2/p}$ and the sum over
$\mathbf L$ converges absolutely after a few shells. Only the Coulomb
operators, which reach to infinity, need the Ewald treatment.

**Which charge.** Every $Z_C$ on this page, in $S(\mathbf G)$, $Z_\text{tot}$
and the real-space sum, is the effective charge `Atom::effective_z`,
$Z_C - n^\text{core}_C$, when the basis carries an ECP. The next subsection
adds the ECP's own operator.

## Effective core potentials {#nuclear-attraction-ecp}

An ECP replaces the core electrons of atom $C$ by a charge reduction and a
short-range operator $U_C$ (section @sec:ecp gives the molecular form). In a
crystal the operator sits on every image $\mathbf R_C + \mathbf M$
of every ECP atom, and the one-electron matrix gains

$$ V^{\mathbf L}_{\mu\nu} = \sum_{C,\mathbf M}\langle\mu_0|U_C(\mathbf r - \mathbf R_C - \mathbf M)|\nu_{\mathbf L}\rangle, \qquad V_\text{ECP}(k) = \sum_{\mathbf L}e^{ik\cdot\mathbf L}V^{\mathbf L} . \label{eq:pbc-ecp-bloch} $$

Every radial term of $U_C$ is a Gaussian $r^{n-2}e^{-\zeta r^2}$, so the
double sum over $\mathbf L$ and $\mathbf M$ converges like the overlap and
touches neither $\mathbf G = 0$ nor the Madelung constant. Two properties
follow from the image sum alone, and both are the code's anchors:

- **Translation.** Shifting the whole crystal by $-\mathbf L$ maps the pair
  $(\mu_0, \nu_{\mathbf L})$ to $(\mu_{-\mathbf L}, \nu_0)$ and permutes the
  centres, so $V^{-\mathbf L} = (V^{\mathbf L})^{\mathsf T}$. With a real
  basis, $V_\text{ECP}(k)$ is Hermitian and $V_\text{ECP}(-k) = V_\text{ECP}(k)^*$.
- **Unfolding.** On an $N$-point mesh, the Bloch matrices are the block
  diagonal of the supercell's Gamma matrix in the Bloch basis: the
  supercell matrix between home cell $0$ and cell $\mathbf T$ is the sum of
  $V^{\mathbf T + N\mathbf L'}$ over supercell translations $\mathbf L'$, and
  $\tfrac1N\sum_ke^{-ik\cdot\mathbf T}V_\text{ECP}(k)$ returns exactly that.

The trivial limit is the box: in a cell much larger than every $U_C$ only
$\mathbf L = \mathbf M = 0$ survive, and $V_\text{ECP}$ is the molecular
matrix. The effective charge is the one point of failure: a bare $Z$ applied
to both sides of the mesh-supercell comparison passes it, so
`ferric-pbc/src/ecp.rs::check_ecp_applied` refuses a cell whose molecule has
not been through `Molecule::apply_ecp`.

| Quantity | Reference | Test |
|---|---|---|
| 40-Bohr box | the molecular ECP matrix | `crates/ferric-pbc/tests/pbc_ecp.rs` `big_box_periodic_ecp_is_the_molecular_ecp` |
| Hermiticity, $V(-k) = V(k)^*$, unfolding on $1\times1\times3$ | the supercell Gamma $V_\text{ECP}$, $10^{-12}$ | `bloch_sum_is_hermitian_and_unfolds_to_the_supercell_gamma_ecp` |
| $k$-mesh energy per cell | the supercell energy per cell, $10^{-11}$ | `kmesh_rhf_with_ecp_equals_supercell` |
| bare-$Z$ cell | a typed error | `apply_ecp_guard_refuses_a_bare_z_cell` |

The Rust entry points are `ferric-pbc/src/ecp.rs::{periodic_ecp_images,periodic_ecp_gradient,periodic_ecp_strain}`.

> **Verified equation {#eq:pbc-ecp-lattice}** · the image sum and its Bloch matrices
>
> On a triclinic cell with two ECP atoms, an sp shell on each, a local term
> and $l = 0, 1$ projectors, the blocks of @eq:pbc-ecp-bloch satisfy
> $V^{-\mathbf L} = (V^{\mathbf L})^{\mathsf T}$, $V_\text{ECP}(k)$ is
> Hermitian with $V_\text{ECP}(-k) = V_\text{ECP}(k)^*$, and the inverse
> transform over a three-point mesh is the Gamma matrix of the explicit
> $1\times1\times3$ supercell, to $10^{-12}$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ecp_sympy.py`, claims `ecp-bloch`, `ecp-kernel` |
> | Negative control | the runner drops the factor $2l + 1$ of the projector sum, which quadrature over the spheres detects |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/ecp.rs::periodic_ecp_images` |
> | Code test | `bloch_sum_is_hermitian_and_unfolds_to_the_supercell_gamma_ecp` in `crates/ferric-pbc/tests/pbc_ecp.rs` |
>
> <!-- verified: id=pbc.ecp.lattice; script=scripts/pbc_ecp_sympy.py; claim=ecp-bloch; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/ecp.rs::periodic_ecp_images; rust_test=ferric-pbc/tests/pbc_ecp.rs::bloch_sum_is_hermitian_and_unfolds_to_the_supercell_gamma_ecp; registry=pbc-ecp -->

### Which triples are kept {#nuclear-attraction-ecp-screen}

A triple is a home shell $a$, a ket shell $b$ in cell $\mathbf L$ and an ECP
centre $u$ in cell $\mathbf M$. The code keeps it when a rigorous upper bound of
its elements reaches `precision`. Let $R_A$ and $R_B$ be the distances of
the two shells from the ECP centre, and use polar coordinates about that
centre. A term $d\,r^{n-2}e^{-\zeta r^2}$ gives
$d\int r^ne^{-\zeta r^2}A(r)\,dr$, where the angular part $A(r)$ is the
sphere integral of $\varphi_a\varphi_b$ for the local term and
$\sum_m\langle\varphi_a|lm\rangle\langle lm|\varphi_b\rangle$ for a projected one.

**The angular part.** By the Cauchy–Schwarz inequality over $m$ and Bessel's
inequality for the projector, $|A(r)|$ is at most the product of the two
norms on the sphere, in both cases. Each norm is at most $\sqrt{4\pi}$ times
the largest value, so $|A(r)| \le 4\pi\sup|\varphi_a|\sup|\varphi_b|$.

**The largest value on a sphere.** A normalized solid-harmonic shell at
distance $s$ from its own centre is at most
$\kappa_l\sum_i|c_iN_i|s^le^{-\alpha_is^2}$, with
$\kappa_l = \sqrt{(2l+1)/4\pi}$ from the addition theorem. On the sphere of
radius $r$, $s \ge |r - R_A|$. The power is absorbed by giving away a share
$\epsilon = 0.1$ of the exponent,

$$ s^le^{-\epsilon\alpha s^2} \le Q_l(\alpha) = \Big(\frac{l}{2e\epsilon\alpha}\Big)^{l/2}, $$

which is the maximum over $s$ (at $s^2 = l/2\epsilon\alpha$). What is left is a
Gaussian with exponent $\alpha' = (1-\epsilon)\alpha_\text{min}$, or
$\alpha_\text{min}$ itself for $l = 0$. The power $r^n$ is absorbed into $\zeta'$
the same way.

**The radial integral.** Completing the square,

$$ \zeta'r^2 + \alpha'(r - R_A)^2 + \beta'(r - R_B)^2 = p(r - r_0)^2 + K,\qquad
K = \frac{\alpha'\beta'(R_A - R_B)^2 + \alpha'\zeta'R_A^2 + \beta'\zeta'R_B^2}{p}, $$

with $p = \alpha' + \beta' + \zeta'$. The Gaussian integral over $r \ge 0$ is at
most $\sqrt{\pi/p}$. Collecting the factors, with $P = \kappa_l\sum_i|c_iN_i|Q_l(\alpha_i)$,

$$ |\langle a|U_u|b\rangle| \le P_aP_b\sum_t4\pi|d_t|Q_{n_t}(\zeta_t)\sqrt{\frac{\pi}{p_t}}\,e^{-K_t} . \label{eq:pbc-ecp-screen} $$

Two properties matter. The bound is symmetric in $a$ and $b$, so a triple and
its transpose are kept together, and $V^{-\mathbf L} = (V^{\mathbf L})^{\mathsf T}$
survives the truncation. And $K \ge \alpha'\zeta'R_A^2/(\alpha' + \zeta')$, which bounds the radius
at which candidate images are listed.

**No factor $e^{-\mu|\mathbf A - \mathbf B - \mathbf L|^2}$ appears.** For a
local potential the product of two Gaussians decays with their
separation. A projected term is not a product: bra and ket meet only through
the radius $r$. Two shells on opposite sides of the centre, at the same
distance, overlap in $r$ completely. For $\alpha = \beta = 1$, $\zeta = 0.1$ and
$R_A = R_B = 3$ Bohr, the $l = 0$ element is $3.6\times10^{-3}$ and the pair
factor is $1.5\times10^{-8}$. A screen with the pair factor would drop it.

The bound holds for one triple. The error of the sum is at most the number of
dropped triples times `precision`, not `precision`.

> **Verified equation {#eq:pbc-ecp-bound}** · the screen of the ECP triples
>
> $K$ is the minimum over $r$ and $Q_l$ the maximum over $s$ (symbolic), and
> $K - \alpha'\zeta'R_A^2/(\alpha'+\zeta')$ is a square times a positive factor. For
> 60 random triples with s and p shells, $n = 0, 1, 2$, local and projected,
> quadrature gives elements below @eq:pbc-ecp-screen; the largest is 0.27 of its
> bound.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ecp_sympy.py`, claim `ecp-screen` |
> | Negative control | the runner replaces $K$ by the pair exponent, which the antipodal triple violates |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/ecp.rs::radial_k` |
> | Code test | `ecp_lattice_sum_converges_like_a_gaussian_in_the_cutoff` in `crates/ferric-pbc/tests/pbc_ecp.rs` |
>
> <!-- verified: id=pbc.ecp.screen; script=scripts/pbc_ecp_sympy.py; claim=ecp-screen; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/ecp.rs::radial_k; rust_test=ferric-pbc/tests/pbc_ecp.rs::ecp_lattice_sum_converges_like_a_gaussian_in_the_cutoff; registry=pbc-ecp -->

### Energy, force and strain {#nuclear-attraction-ecp-derivatives}

**The energy as a real image sum.** The energy per cell is
$E_\text{ECP} = N_k^{-1}\sum_k\operatorname{tr}[D(k)V_\text{ECP}(k)]$ with the total
density $D = D_\alpha + D_\beta$; the operator does not depend on spin, so
all spin cases share it. Insert @eq:pbc-ecp-bloch. The blocks are real and the
energy is real, so

$$ E_\text{ECP} = \sum_{\mathbf L}\sum_{\mu\nu}W^{\mathbf L}_{\mu\nu}V^{\mathbf L}_{\mu\nu},\qquad
W^{\mathbf L}_{\mu\nu} = \operatorname{Re}\frac1{N_k}\sum_ke^{ik\cdot\mathbf L}D_{\nu\mu}(k) . \label{eq:pbc-ecp-weight} $$

At Gamma $W^{\mathbf L} = D$ for every $\mathbf L$. On a mesh $W^{\mathbf L}$
depends on $\mathbf L$ only through its integer coordinates modulo the mesh,
so the code stores one real matrix per residue (`EcpWeights::Residue`). Neither
$D$ nor the phase depends on the nuclear positions at fixed orbitals, so
every derivative below acts on $V^{\mathbf L}$ alone. The change of the
orbitals is in the energy-weighted density of section @sec:forces.

**One triple has three moving centres.** They are $\mathbf A$ (home bra),
$\mathbf B' = \mathbf R_B + \mathbf L$ (ket image) and
$\mathbf X = \mathbf R_C + \mathbf M$ (ECP image). The element depends on their
differences only: translating all three together leaves the integral unchanged. So

$$ \partial_{\mathbf A} + \partial_{\mathbf B'} + \partial_{\mathbf X} = 0, $$

and the derivative by the ECP centre, projector included, is minus the sum of
the two shell derivatives of section @sec:ecp-derivatives.

**Force.** Atom $A$ moves with all its images, so each triple contributes once
for every centre that belongs to $A$:

$$ \frac{\partial E_\text{ECP}}{\partial\mathbf R_A} = \sum_{\mathbf L}\sum_{C,\mathbf M}\sum_{\mu\nu}W^{\mathbf L}_{\mu\nu}
\big[\delta_{A,\mu}\partial_{\mathbf A} + \delta_{A,\nu}\partial_{\mathbf B'} - \delta_{A,C}(\partial_{\mathbf A} + \partial_{\mathbf B'})\big]
\langle\mu_0|U_C|\nu_{\mathbf L}\rangle . \label{eq:pbc-ecp-force} $$

The sum over $A$ is zero triple by triple. That identity therefore
detects a wrong centre term, but not a missing image.

**Strain.** A strain maps every centre $\mathbf Y \to (1 + \varepsilon)\mathbf Y$,
images included, since the integers of $\mathbf L$ and $\mathbf M$ are fixed.
The basis functions and the ECP are carried rigidly: neither exponents nor
projectors are strained. A $k$-point has fixed fractional coordinates, so
$k\cdot\mathbf L$ and $W^{\mathbf L}$ do not change. There is no volume factor. The
chain rule gives

$$ \frac{dE_\text{ECP}}{d\varepsilon_{ab}} = \sum_{\mathbf L}\sum_{C,\mathbf M}\sum_{\mu\nu}W^{\mathbf L}_{\mu\nu}
\big[\partial_{A,a}A_b + \partial_{B',a}(R_B + L)_b + \partial_{X,a}(R_C + M)_b\big]\langle\mu_0|U_C|\nu_{\mathbf L}\rangle . \label{eq:pbc-ecp-strain} $$

By the translation identity a shift of the origin adds
zero, and the bracket equals $\partial_{A,a}(A - X)_b + \partial_{B',a}(B' - X)_b$.
The sum runs over the energy's kept triples, so it is the derivative of the
energy that was computed; the force and stress builders compare the two triple
counts and refuse a mismatch.

> **Verified equation {#eq:pbc-ecp-derivatives}** · the ECP energy weight, force and strain
>
> With random complex Hermitian $D(k)$ on a Gamma-centred and a shifted
> three-point mesh, @eq:pbc-ecp-weight reproduces the Bloch trace to $10^{-12}$, and
> @eq:pbc-ecp-force and @eq:pbc-ecp-strain equal complex-step derivatives of
> the energy per cell to $10^{-11}$, for both atoms and all nine strain
> components. The net force is zero and the strain does not depend on the
> origin.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ecp_sympy.py`, claims `ecp-weight`, `ecp-force`, `ecp-strain` |
> | Negative control | the runner reverses the phase of the weight, gives the centre derivative the wrong sign, and weights the ket derivative without $\mathbf L$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/ecp.rs::{periodic_ecp_gradient,periodic_ecp_strain}` |
> | Code test | `ecp_strain_at_fixed_density_matches_fd_hi_1x1x3`, `ecp_force_at_fixed_density_matches_fd_hi_1x1x3` in `crates/ferric-pbc/tests/pbc_kpoint_ecp.rs` |
>
> <!-- verified: id=pbc.ecp.derivatives; script=scripts/pbc_ecp_sympy.py; claim=ecp-strain; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/ecp.rs::{periodic_ecp_gradient,periodic_ecp_strain}; rust_test=ferric-pbc/tests/pbc_kpoint_ecp.rs::ecp_strain_at_fixed_density_matches_fd_hi_1x1x3; registry=pbc-ecp -->

The strain sum of one orbital image is this loop
(`wb` and `wk` are the bra and ket derivatives times the weight):

<!-- excerpt: ferric-pbc/src/ecp.rs::ecp_strain_image -->
```rust
                for b in 0..3 {
                    out[x][b] += wb * a[b] + wk * (bp[b] + lk[b]);
                }
// ...
            let xp = plan.sites[u].pos;
            for b in 0..3 {
                out[x][b] += csign * s * xp[b];
            }
```

`a`, `bp`, `lk` and `xp` are $\mathbf A$, $\mathbf R_B$, $\mathbf L$ and
$\mathbf R_C + \mathbf M$; `csign` is 1 outside the mutation tests, and `s` is the
centre derivative, already minus the sum of the other two.

The proof's integrals are s and p primitives with radial power $r^0$. The
identities of this section are linear in the elements and use translation
invariance only, so contractions and higher $l$ add nothing to them. The integrals
themselves are the subject of section @sec:ecp.

## The algorithm {#nuclear-attraction-algorithm}

| Step | Quantity | Cost |
|---|---|---|
| 1 | $S$, $T$ by lattice-summed shifted one-electron blocks; $V_\text{ECP}$ by (@eq:pbc-ecp-bloch) when the basis has one | $N_\text{shell}^2N_{\mathbf L}$ |
| 2 | $V_\text{SR}$: erfc three-centre integrals of $\langle\mu_0|\cdot|\nu_{\mathbf L}\rangle$ with Gaussian nuclei at $\mathbf R_C + \mathbf M$, screened per triplet | $N_\text{shell}^2N_{\mathbf L}N_\text{nuc}$ |
| 3 | $V_\text{LR}$ on the half $\mathbf G$ sphere (weight 2): $-(2/\Omega)\sum v_\eta(\mathbf G)\operatorname{Re}[P^*_{\mu\nu}S(\mathbf G)]$ | $N_\text{pair}N_{\mathbf G}$ |
| 4 | $V_\text{G0} = c_0Z_\text{tot}S$ | $n_\text{ao}^2$ |

Step 3 is the closure that `ferric-pbc/src/hcore.rs::reciprocal_nuclear`
hands to the chunked pair transform, once per $\mathbf G$ of a chunk:

<!-- excerpt: ferric-pbc/src/hcore.rs::reciprocal_nuclear -->
```rust
                let g2 = gvec[0] * gvec[0] + gvec[1] * gvec[1] + gvec[2] * gvec[2];
                let mut kern = 4.0 * PI / g2;
                if let Some(w) = omega {
                    kern *= (-g2 / (4.0 * w * w)).exp();
                }
                // S(G) = Σ_C Z_C e^{−iG·R_C}
                let (mut sre, mut sim) = (0.0_f64, 0.0_f64);
                for (zc, r) in z.iter().zip(&pos) {
                    let ph = gvec[0] * r[0] + gvec[1] * r[1] + gvec[2] * r[2];
                    sre += zc * ph.cos();
                    sim -= zc * ph.sin();
                }
                let f = -2.0 / vol * kern;
                for m in 0..n {
                    for k in 0..n {
                        let pz = p[[m, k, g]];
                        // Re[conj(P) S] = P.re S.re + P.im S.im
                        v[(m, k)] += f * (pz.re * sre + pz.im * sim);
                    }
                }
```

| Code | Equation |
|---|---|
| `kern` | $v_\eta(G) = (4\pi/G^2)e^{-G^2/4\eta^2}$; `omega = None` gives the undamped oracle kernel |
| `sre`, `sim` | $\operatorname{Re}S(\mathbf G)$, $\operatorname{Im}S(\mathbf G)$ |
| `f` | $-2/\Omega$ times the kernel: the half-sphere weight 2 and the attraction sign |
| `pz` | $P_{\mu\nu}(\mathbf G)$ from section @sec:pair-ft |

Step 4 is two lines of `ferric-pbc/src/hcore.rs::periodic_hcore_impl`:

<!-- excerpt: ferric-pbc/src/hcore.rs::periodic_hcore_impl -->
```rust
    let c0 = PI / (omega * omega * cell.volume());
    let v_g0 = (c0 * ztot) * &s;
```

**Why split at all?** The oracle needs no split, but its $\mathbf G$ sphere
must resolve the steepest product exponent, $|\mathbf G| \le 2\sqrt{p_\text{max}\ln(1/\epsilon)}$,
where $p_\text{max}$ is twice the largest exponent. With the split, the
steep part of each pair is handled in real space and the sphere only has to
resolve $e^{-G^2/4\eta^2}$: $|\mathbf G| \le \min(2\eta, 2\sqrt{p_\text{max}})\sqrt{\ln(1/\epsilon)}$.

**The default split.** $\eta = \min(2.5\sqrt\pi/\Omega^{1/3}, \eta_\text{cap})$
(`ferric-pbc/src/hcore.rs::default_hcore_omega`; `site/src/methods/pbc.md`).
Any value gives the same matrix up to truncation; the rule only moves cost
between the real-space triplets and the $\mathbf G$ sphere. The cap
$\eta_\text{cap} = \eta_\text{gdf}\sqrt{\ln(1/p_\text{gdf})/\ln(1/\epsilon)}$,
with the RS-GDF defaults $\eta_\text{gdf} = 1$ and $p_\text{gdf} = 10^{-13}$,
is 0.9636 at $\epsilon = 10^{-14}$. It keeps every nuclear-attraction
$\mathbf G$ inside the sphere that the density fit of section @sec:rsgdf already
walks. A run that sets its own `gdf_omega` caps with that value instead.

## Numerical anchors {#nuclear-attraction-numerical-anchors}

| Quantity | Reference | Test |
|---|---|---|
| $V(\eta)$ at three $\eta$ | the pure-AFT oracle `pure_aft_nuclear` | `crates/ferric-pbc/tests/pbc_hcore.rs` `periodic_hcore_is_omega_independent_triclinic_sp` |
| a unit-normalized s pair density centred on the nucleus | the closed form $V_\text{erf} = -(2/\sqrt\pi)(1/\eta^2 + 1/p + 1/\zeta)^{-1/2}$ | `single_s_primitive_matches_closed_form` |
| erf + erfc on a Gaussian nucleus (`ferric-pbc/src/hcore.rs::gaussian_nucleus_attraction`) | the point nucleus | `gaussian_nucleus_erf_plus_erfc_is_point_nuclear` |
| H$_2$/STO-3G at $a = 4$ | the Python prototype | `periodic_hcore_matches_prototype_h2_sto3g_a4` |

## Sources {#nuclear-attraction-sources}

| Source | What it gives |
|---|---|
| `scripts/pbc_ewald_pairft_stress_sympy.py`, part S3 | the proof of the split |
| `scripts/pbc_ecp_sympy.py` | the proof of the ECP terms |
| Q. Sun *et al.*, *J. Chem. Phys.* **153**, 024109 (2020) | PySCF's periodic conventions |
