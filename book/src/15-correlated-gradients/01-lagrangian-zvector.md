# Lagrangians and the Z-vector equation {#lagrangian-zvector}

<!-- status: ready; registry: ri-mp2-gradient -->

Move a nucleus and the Hartree–Fock orbitals change shape: they follow the
basis functions and re-mix to stay self-consistent. The Hartree–Fock energy
does not notice the re-mixing at first order, because the orbitals already
minimize it. The MP2 energy does notice. It is computed from those orbitals
but was never minimized with respect to them, so a small orbital rotation
changes it at first order. A correlated gradient therefore needs the orbital
response, and the direct route costs one coupled-perturbed solve per nuclear
coordinate, $3N_{\mathrm{at}}$ in all (section @sec:hf-hessian solves exactly those for
the Hartree–Fock Hessian).

The Z-vector replaces those $3N_{\mathrm{at}}$ solves by one. The orbital
conditions enter a Lagrangian with multipliers, the multipliers solve one
linear equation that does not depend on the coordinate, and the gradient
becomes a contraction of densities with derivative integrals. Every
correlated gradient in this chapter (RI-MP2, SCS-MP2, RI-dRPA) and the MP2
relaxed dipole solve the same equation. The Kohn–Sham variant of section
@sec:ks-zvector differs in the Hessian, not in the idea.

| Index | Range | Code name |
|---|---|---|
| $i, j$ | occupied, including frozen core in the response | `0..nocc_total` |
| $a, b$ | virtual | `0..nvir` |
| $p, q$ | all MOs | |
| $x$ | one nuclear coordinate | |

| Entry point | Location |
|---|---|
| Rust | `ferric-mp2/src/zvector.rs::{solve_zvector,build_relaxed_density_ao}` |
| Used by | `ferric-mp2/src/gradient.rs::{rimp2_gradient_analytical,relaxed_ri_gradient}`, `ferric-rpa/src/gradient_analytic.rs::rpa_analytic_gradient`, `ferric-mp2/src/cpks_polar.rs::static_relaxed_density_ao` |

## The Lagrangian {#lagrangian-zvector-lagrangian}

Start with the cost of the direct route. Write the orbitals as the
reference orbitals rotated by $\kappa_{ai}$, to first order
$\delta\mathbf C_i = \sum_a\mathbf C_a\kappa_{ai}$ and
$\delta\mathbf C_a = -\sum_i\mathbf C_i\kappa_{ai}$. The energy depends on the
coordinate $x$ explicitly (through the integrals) and through the rotation
$\kappa(x)$ that keeps the Brillouin condition $F_{ai} = 0$ true at every
geometry. The chain rule gives

$$ \frac{dE}{dx} = \frac{\partial E}{\partial x} + \sum_{ai}\frac{\partial E}{\partial\kappa_{ai}}\frac{d\kappa_{ai}}{dx} . $$

For Hartree–Fock the second term is zero, since $\partial E/\partial\kappa = 0$
at the SCF solution. For MP2 it is not. To find $d\kappa/dx$, differentiate
$F_{ai}(x, \kappa(x)) = 0$ with respect to $x$. With the orbital Hessian
$H_{ai,bj} = \partial F_{ai}/\partial\kappa_{bj}$,

$$ H\,\frac{d\kappa}{dx} = -\frac{\partial F}{\partial x} . $$

That is one linear solve per coordinate. Now substitute
$d\kappa/dx = -H^{-1}\,\partial F/\partial x$ into the chain rule and move
$H^{-1}$ onto the other factor:

$$ \sum_{ai}\frac{\partial E}{\partial\kappa_{ai}}\frac{d\kappa_{ai}}{dx}
 = -\Big(\frac{\partial E}{\partial\kappa}\Big)^{\mathsf T}H^{-1}\frac{\partial F}{\partial x}
 = z^{\mathsf T}\frac{\partial F}{\partial x}, \qquad H^{\mathsf T}z = -\frac{\partial E}{\partial\kappa} . $$

The vector $z$ depends on $\partial E/\partial\kappa$ and $H$, and on no
coordinate. One solve for $z$ serves all $3N_{\mathrm{at}}$ coordinates. This
is the Z-vector trick of Handy and Schaefer.

The Lagrangian packages the same argument and adds orthonormality. Let
$E(\mathbf C)$ be the total energy as a function of the orbitals. The
orbitals are fixed by the Brillouin condition $F_{ai} = 0$ and by
orthonormality $\mathbf C^{\mathsf T}\mathbf S\mathbf C = \mathbf 1$. Define

$$ \mathcal L(x, \mathbf C, z, W) = E(x, \mathbf C) + \sum_{ai} z_{ai}\,F_{ai}(x, \mathbf C) - \sum_{pq} W_{pq}\big[(\mathbf C^{\mathsf T}\mathbf S\mathbf C)_{pq} - \delta_{pq}\big] . \label{eq:lagrangian-zvector-1} $$

At the reference orbitals both constraints vanish, so $\mathcal L = E$. If
$z$ and $W$ are chosen so that $\partial\mathcal L/\partial\mathbf C = 0$,
the implicit dependence of $\mathbf C$ on $x$ drops out of $d\mathcal L/dx$,
and the total derivative is the explicit one:

$$ \frac{dE}{dx} = \frac{\partial\mathcal L}{\partial x}\bigg|_{\mathbf C, z, W} . \label{eq:lagrangian-zvector-2} $$

The conditions $\partial\mathcal L/\partial\mathbf C = 0$ split by rotation
type. Stationarity in the occupied–virtual rotations is the Z-vector equation
(section @sec:lagrangian-zvector-z-vector-equation-ferric). Stationarity in the remaining rotations and in
orthonormality gives $W$, the energy-weighted density, with no further solve.
The coordinate enters (@eq:lagrangian-zvector-2) only through derivative integrals: $h'$, $S'$,
the two-electron integrals and, for RI methods, the fitting integrals.

Check the limit where the method adds nothing. If $E$ is the Hartree–Fock
energy itself, $\partial E/\partial\kappa_{ai}$ is a multiple of $F_{ai}$,
which is zero, so $z = 0$ and (@eq:lagrangian-zvector-2) is the Hartree–Fock gradient of
section @sec:hf-gradient. Section @sec:oo-rimp2-gradient uses the same argument for OO-MP2, whose
orbitals make the correlated energy stationary.

## The Z-vector equation in ferric {#lagrangian-zvector-z-vector-equation-ferric}

For a closed-shell RHF reference and the four-center $J$ and $K$, the
equation solved by `ferric-mp2/src/zvector.rs::solve_zvector` is

$$ \Delta_i^a\,z_{ai} + \tfrac12\Big[\mathbf C_v^{\mathsf T}\big(4J - K - K^{\mathsf T}\big)[D^z]\,\mathbf C_o\Big]_{ai} = -X_{ai}, \qquad D^z = \sum_{ai} z_{ai}\big(\mathbf C_a\mathbf C_i^{\mathsf T} + \mathbf C_i\mathbf C_a^{\mathsf T}\big), \label{eq:zvec-hessian-product} $$

with $\Delta_i^a = \varepsilon_a - \varepsilon_i$. Read it term by term:

- $\Delta_i^a z_{ai}$ is the diagonal of the orbital Hessian, the cost of
  promoting an electron from $i$ to $a$ in canonical orbitals.
- The bracket is the Coulomb and exchange response of the Fock matrix to the
  density change $D^z$ that the rotation $z$ would cause. It is the
  orbital Hessian $\Delta_i^a\delta_{ab}\delta_{ij} + 4(ai|bj) - (ab|ij) - (aj|bi)$
  applied to $z$, built from one $J$ and one $K$ of a density instead of from
  MO integrals.
- $X_{ai}$ is $\tfrac12\,\partial E/\partial\kappa_{ai}$ of the correlated
  method, with $\partial E/\partial\kappa$ the derivative of section
  @sec:lagrangian-zvector-lagrangian. A closed-shell rotation moves both spins, and the code
  keeps PySCF's normalization of `Xvo`. Section @sec:rimp2-gradient gives
  $X$ for RI-MP2, and section @sec:rpa-gradient for RI-dRPA. It runs over
  every occupied orbital, including frozen core.

The Hessian is the closed-shell $A + B$ of real orbital rotations (section
@sec:second-order-orbital-gradient-hessian derives the same matrix for the second-order SCF). It is symmetric, so
$H^{\mathsf T}z = H z$ and the transpose in section @sec:lagrangian-zvector-lagrangian does not change the
equation.

Compare with $H^{\mathsf T}z = -\partial E/\partial\kappa$ of that section. The
diagonal $\Delta_i^a$ and the bracket are $\partial F_{ai}/\partial\kappa_{bj}$
for the rotation above, so the code's $H$ is the $H$ of the Lagrangian, and
with $X = \tfrac12\,\partial E/\partial\kappa$ the multiplier of $F_{ai}$ in
(@eq:lagrangian-zvector-1) is $2z_{ai}$. Because $F$ is symmetric, the
constraint term is then

$$ \sum_{ai}2z_{ai}F_{ai} = \sum_{ai}z_{ai}(F_{ai} + F_{ia}) = \operatorname{Tr}[D^zF] , $$

which is why the relaxed density below carries $z$, not $2z$, on both
off-diagonal blocks. Every $z$ in this chapter is this one, except the
$\bar z$ of section @sec:rpa-gradient-orbital-response and the $Z$ of section
@sec:ks-zvector; the convention table of chapter @sec:correlated-gradients
gives the factors.
> **Verified equation @eq:zvec-hessian-product** · the Hessian product
>
> The vo block of $(4J - K - K^{\mathsf T})[D^z]$ is twice
> $\sum_{bj}[4(ai|bj) - (ab|ij) - (aj|bi)]z_{bj}$, so the code's factor
> $\tfrac12$ gives the closed-shell orbital Hessian.
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 5 |
> | Negative control | the runner's mutation $(4J - K - K^{\mathsf T}) \to (4J - K)$ turns claim 5 red; its mutation of the coupling factor $\tfrac12 \to 1$ in `scripts/mp2_gradient_sympy.py` turns part G red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/zvector.rs::{compute_az_product,az_product_with_jk,solve_zvector_timed}` |
> | Code test | `test_zvector_converges` in `crates/ferric-mp2/src/zvector.rs` |
>
> <!-- verified: id=zvec.hessian-product; script=scripts/mp2_variant_identities.py; claim=5; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/zvector.rs::{compute_az_product,az_product_with_jk,solve_zvector_timed}; rust_test=ferric-mp2/src/zvector.rs::test_zvector_converges; registry=ri-mp2-gradient -->

### The solver {#lagrangian-zvector-solver}

The start is $z = -X/\Delta$, the solution with the two-electron coupling
switched off. Each iteration forms the Hessian product, the residual
$r = -X - \Delta z - Az$, and a Jacobi update $(-X - Az)/\Delta$, extrapolated
by DIIS with eight vectors and the residual as error. It stops when
$\max|r| < 10^{-8}$. After 50 iterations without that, the gradient path
refuses the result (`ZvectorSolution::require_converged`).

The iteration body of `ferric-mp2/src/zvector.rs::solve_zvector_with_imat`
starts with the Hessian product:

<!-- excerpt: ferric-mp2/src/zvector.rs::solve_zvector_with_imat -->
```rust
let (az2, jz, kz) = az_product_with_jk(
    c,
    &z,
    jk,
    &zorb,
    (pool.as_ref(), half.as_ref()),   // four-centre engines, or the fitted B C_o
    budget_bytes,
)?;
let az = 0.5 * &az2;
```

| Symbol | Code |
|---|---|
| $(4J - K - K^{\mathsf T})[D^z]_{vo}$ | `az2` |
| the Hessian coupling in (@eq:zvec-hessian-product) | `az` |
| $J[D^z], K[D^z]$ | `jz`, `kz` |

The rest of the loop body forms the residual and the Jacobi update. It is
shown here with the loops over $a$ and $i$, the trace output, the
converged-return branch and the guard against a gap below $10^{-12}$
removed:

```rust
let denom = eps[nocc_total + a] - eps[i];                  // Δ_i^a
residual[(a, i)] = rhs[(a, i)] - denom * z[(a, i)] - az[(a, i)];   // r = −X − Δz − Az
// ...
z_new[(a, i)] = (rhs[(a, i)] - az[(a, i)]) / denom;        // Jacobi: (−X − Az)/Δ
// ...
z = diis.step(&z_new, &residual);                          // DIIS, error vector r
```

Here `rhs` already holds $-X$. The code builds it with the minus sign so that
the loop solves $\Delta z + Az = \mathrm{rhs}$ and returns the same $z$ as
PySCF's CPHF driver, element for element.

**Three details that change results.**

- The density $D^z$ is scaled by a power of two before the $J$ and $K$
  build, so that the integral screening sees a unit-scale density. A power
  of two is exact in floating point, so only the screening changes. Without
  it, the screening threshold is absolute and discards a growing share of the
  coupling as $z$ shrinks.
- On the density-fitted route, $J[D^z]$ and $K[D^z]$ are built from a
  factor of $D^z$, not from $D^z$ itself. The response density has rank at
  most $n_o$: $D^z = XC_o^{\mathsf T} + C_oX^{\mathsf T}$ with
  $X = C_v z$ (`response_factor`). The solver forms the half-transformed
  fitted tensor $\sum_\nu B^P_{\mu\nu}C_{\nu i}$ once per solve
  (`ResponseJk::occupied_half_transform`), and each iteration contracts it
  with $X$ (`ResponseJk::jk_factored`). $K$ then costs
  $O(N_{\mathrm{aux}}N^2n_o)$ per build instead of
  $O(N_{\mathrm{aux}}N^3)$, and equals the density-path $K$ to rounding.
  The four-centre route builds from $D^z$. The U-RI-MP2 Z-vector does the
  same once per spin; OO-RI-MP2, whose response density has full rank, does
  not. Section @sec:lagrangian-zvector-factored-k derives the factored form.
- The $J$ and $K$ of the converged $z$ are returned with the solution
  (`corr_jk`). The gradient assembly needs $J$ and $K$ of the relaxed
  correlation density, and by linearity those are the right-hand side's
  $J$, $K$ of the unrelaxed density plus these. No further $J$ or $K$ is
  built after the Z-vector.

### The factored response exchange {#lagrangian-zvector-factored-k}

Each Z-vector iteration needs $J$ and $K$ of one response density. On the
fitted route the density path forms $\sum_PB^PDB^P$ with two $n\times n$
products per auxiliary function. The response density has a known factor,
so the code never forms those products.

Expand the rotation density over its two halves:

$$ D^z = \sum_{ai}z_{ai}\big(\mathbf C_a\mathbf C_i^{\mathsf T} + \mathbf C_i\mathbf C_a^{\mathsf T}\big) = XC_o^{\mathsf T} + C_oX^{\mathsf T}, \qquad X = C_vz . $$

$X$ is $n\times n_o$ and so is $C_o$, the block of every occupied orbital,
frozen core included. Neither is orthonormal in the AO metric and the two
are unrelated: $D^z$ is a sum of two rank-$n_o$ products, not one symmetric
product $YY^{\mathsf T}$.

The fitted exchange is

$$ K[D]_{\mu\nu} = \sum_{PQ}\sum_{\lambda\sigma}(\mu\lambda\vert P)(V^{-1})_{PQ}(Q\vert\nu\sigma)D_{\lambda\sigma} = \sum_P(B^PDB^P)_{\mu\nu}, \qquad B^P = \sum_QM_{PQ}(Q\vert\cdot\,\cdot), \quad M^{\mathsf T}M = V^{-1}, $$

with $M = L^{-1}$ from $V = LL^{\mathsf T}$ or the symmetric $V^{-1/2}$;
each $B^P$ is symmetric. Substitute the first half of $D^z$ and regroup:
$B^PXC_o^{\mathsf T}B^P = (B^PX)(B^PC_o)^{\mathsf T}$, using
$B^{P\,\mathsf T} = B^P$. The second half is the transpose of the first.
Sum over $P$:

$$ K[D^z] = G + G^{\mathsf T}, \qquad G = \sum_P(B^PX)(L^P)^{\mathsf T}, \qquad L^P = B^PC_o . \label{eq:zvec-factored-k} $$

Section @sec:hf-hessian-factored-ri-k derives the same identity for the CPHF
blocks of the Hessian. `ferric-scf/src/response_jk.rs::occupied_half_transform`
builds $L^P$ once per solve. `ferric-scf/src/response_jk.rs::jk_factored`
then forms $J$ by RI-J on $D^z$ (the solve $Vc = \gamma$) and $K$ by
`ferric-scf/src/df_k/response.rs::build_factored_many`, which accumulates
$G^{\mathsf T} = \sum_PL^P(B^PX)^{\mathsf T}$ and returns $G + G^{\mathsf T}$.

Now contract with the MO coefficients. With
$(pq\vert rs) = \sum_P(\mathbf C^{\mathsf T}B^P\mathbf C)_{pq}(\mathbf C^{\mathsf T}B^P\mathbf C)_{rs}$
the fitted MO integrals, each half of $D^z$ gives one integral:

$$ [\mathbf C^{\mathsf T}J[D^z]\mathbf C]_{ai} = 2\sum_{bj}(ai\vert bj)z_{bj}, \qquad [\mathbf C^{\mathsf T}K[D^z]\mathbf C]_{ai} = [\mathbf C^{\mathsf T}K[D^z]^{\mathsf T}\mathbf C]_{ai} = \sum_{bj}\big[(ab\vert ij) + (aj\vert bi)\big]z_{bj} . $$

The closed-shell code forms $4J - K - K^{\mathsf T}$ and halves the vo
block, which gives the coupling of (@eq:zvec-hessian-product):

$$ \tfrac12\big[\mathbf C^{\mathsf T}(4J - K - K^{\mathsf T})[D^z]\,\mathbf C\big]_{ai} = \sum_{bj}\big[4(ai\vert bj) - (ab\vert ij) - (aj\vert bi)\big]z_{bj} . \label{eq:zvec-factored-closed} $$

Both terms of (@eq:zvec-factored-k) matter here. With $G$ in place of
$G + G^{\mathsf T}$, $K + K^{\mathsf T}$ becomes the true $K$, half the
exchange coupling.

The U-RI-MP2 solve (`ferric-mp2/src/u_rimp2_gradient.rs::solve_u_zvector`)
builds one factor per spin, $X_\sigma = C_{\sigma,v}z^\sigma$ with
$L^P_\sigma = B^PC_{\sigma,o}$, and
`ferric-mp2/src/u_rimp2_gradient.rs::veff_vo` applies
$J[D^z_\alpha] + J[D^z_\beta] - K[D^z_\sigma]$ with no factor $\tfrac12$:

$$ \big[\mathbf C_\sigma^{\mathsf T}\big(J[D^z_\alpha] + J[D^z_\beta] - K[D^z_\sigma]\big)\mathbf C_\sigma\big]_{ai} = \sum_\tau\sum_{bj}2(a_\sigma i_\sigma\vert b_\tau j_\tau)z^\tau_{bj} - \sum_{bj}\big[(ab\vert ij) + (aj\vert bi)\big]_{\sigma\sigma}z^\sigma_{bj} . \label{eq:zvec-factored-open} $$

Check the closed-shell limit: with $\mathbf C_\alpha = \mathbf C_\beta$ and
$z^\alpha = z^\beta = z$ the two $J$ terms add to $4(ai\vert bj)$, and
(@eq:zvec-factored-open) is (@eq:zvec-factored-closed).

Both solves scale $z$ by $s^{-1}$, $s = 2^{\lceil\log_2\max\vert z\vert\rceil}$
(`ferric-scf/src/rhf/pooled_jk.rs::pow2_normalizer`, one $s$ for both spins), before
forming $X$, and multiply the product and the returned $J$, $K$ by $s$. A
power of two is exact in floating point, so the returned matrices are $J$
and $K$ of the unscaled $D^z$.

<!-- excerpt: ferric-mp2/src/zvector.rs::az_product_with_jk -->
```rust
let x = response_factor(c, z, inv_scale, orb);   // X = C_v z / s
jk.jk_factored(half, &x)?                        // J[D^z], K = G + Gᵀ
// ...
let az_ao = 4.0 * &jz - &kz - &kz.t();           // 4J − K − Kᵀ
```

The per-iteration cost of $K$ is $4N_{\mathrm{aux}}n^2n_o$ flops: one
symmetric product $B^PX$ and one product with $L^{P\,\mathsf T}$ per
auxiliary function. $L^P$ holds $N_{\mathrm{aux}}nn_o$ doubles;
when the pool cannot hold them, `occupied_half_transform` answers `None` and
the solve keeps the density path.

> **Verified equation @eq:zvec-factored-k** · the factored response exchange of the Z-vector
>
> For symmetric $B^P = \sum_QM_{PQ}(Q\vert\cdot\,\cdot)$ with $M = L^{-1}$,
> $G + G^{\mathsf T}$ of (@eq:zvec-factored-k) equals the $V^{-1}$
> contraction of $D^z = XC_o^{\mathsf T} + C_oX^{\mathsf T}$ for unrelated
> $X$ and $C_o$ (claim Z1, in symbols). The closed-shell product
> (@eq:zvec-factored-closed) and the open-shell coupling
> (@eq:zvec-factored-open) hold in symbols for non-orthogonal orbitals (claims
> Z2, Z3). Against the explicit four-index fitted tensor (built with
> $V^{-1}$, never through a factor) they hold numerically for both
> dressings, $n_o < n$ and $n_o = n$, the power-of-two scale and both spins,
> and the open-shell coupling reduces to the closed-shell one (claims N1 to
> N4).
>
> | | |
> |---|---|
> | Proof | `scripts/zvector_factored_k_sympy.py`, claims Z1 to Z3 and N1 to N4 |
> | Negative control | the runner's mutations: $G$ in place of $G + G^{\mathsf T}$ (Z1 fails), $L^P = B^PX$ in place of $B^PC_o$ (Z2 fails), the closed-shell $\tfrac12 \to 1$ (Z2 fails), $C_o$ shifted by one orbital (N2 fails), the $\beta$ exchange from the $\alpha$ occupied block (Z3 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/response_jk.rs::jk_factored`, `ferric-scf/src/df_k/response.rs::build_factored_many`, `ferric-mp2/src/zvector.rs::az_product_with_jk`, `ferric-mp2/src/u_rimp2_gradient.rs::{solve_u_zvector,veff_vo}` |
> | Code test | `factored_response_jk_is_the_density_path_to_rounding` in `crates/ferric-scf/src/response_jk.rs` |
>
> <!-- verified: id=zvec.factored-k; script=scripts/zvector_factored_k_sympy.py; claim=Z1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/response_jk.rs::jk_factored,ferric-scf/src/df_k/response.rs::build_factored_many,ferric-mp2/src/zvector.rs::az_product_with_jk,ferric-mp2/src/u_rimp2_gradient.rs::{solve_u_zvector,veff_vo}; rust_test=ferric-scf/src/response_jk.rs::factored_response_jk_is_the_density_path_to_rounding; registry=ri-mp2-gradient -->

The proof works on arbitrary symmetric $B^P$. That the code's tensor is
$\sum_QM_{PQ}(Q\vert\cdot\,\cdot)$, in every storage tier and chunk order,
is held by the Rust tests: the response-$J$/$K$ test above, and
`crates/ferric-mp2/tests/zvector_factored_k.rs`, which compares closed- and
open-shell gradients on the factored and density paths.

## The relaxed density {#lagrangian-zvector-relaxed-density}

With $z$ known, the relaxed one-particle density is the unrelaxed
correlation density plus $z$ on both off-diagonal blocks. Why is that the
right density for properties? Take a one-electron perturbation
$h \to h + \lambda R$. By (@eq:lagrangian-zvector-2), $dE/d\lambda$ is the explicit derivative of
$\mathcal L$, and $\lambda$ enters $\mathcal L$ only through $h$: in the
Hartree–Fock energy, in the Fock matrix that sets the orbital energies of the
MP2 denominators, and in the constraint term $z_{ai}F_{ai}$. In each place $h$ enters through its
matrix elements, so each derivative is a sum of elements of $R$ with fixed
weights, and $dE/d\lambda$ is a trace of $R$ with one density that collects
all three. That density is the relaxed density, and its contraction
with any one-electron operator is the first derivative of the energy with
respect to that operator. It is the density for properties (section @sec:mp2-polarizability)
as well as gradients.

The $z$ block is what distinguishes it from the unrelaxed density. The
unrelaxed density answers "how does the energy change if the orbitals are
held fixed?" The $z$ block adds the change from the orbitals relaxing in
response to the perturbation.

> **Verified equation {#eq:zvec-relaxed-density}** · the relaxed density is the energy derivative
>
> For $h \to h + \lambda R$,
> $dE/d\lambda = \operatorname{Tr}[(D^{\mathrm{HF}} + D^{\mathrm{corr}}_{\mathrm{rel}})R]$,
> with $D^{\mathrm{corr}}_{\mathrm{rel}}$ built by the code's Z-vector, for MP2
> and SCS-MP2, with and without a frozen core.
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_gradient_sympy.py`, part G (G1) |
> | Negative control | the runner's mutations of part G (Hessian factor, the sign of $I_{ai}$, the SCS weight, the $\zeta$ weight) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/zvector.rs::{solve_zvector,correlation_density_mo}`, `ferric-mp2/src/cpks_polar.rs::static_relaxed_density_ao` |
>
> <!-- verified: id=zvec.relaxed-density; script=scripts/mp2_gradient_sympy.py; claim=G; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/zvector.rs::{solve_zvector,correlation_density_mo}, ferric-mp2/src/cpks_polar.rs::static_relaxed_density_ao; rust_test=ferric-mp2/tests/cpks_polar.rs::cpks_static_relaxed_dipole_vs_pyscf; registry=ri-mp2-gradient -->

Three functions build this density. The gradient assembles it inside its
Lagrangian (section @sec:rimp2-gradient), through
`ferric-mp2/src/zvector.rs::correlation_density_mo`: $P + P^{\mathsf T}$ on the
active occupied and virtual blocks, the frozen core–active block, and $z$ on
both off-diagonal blocks. The polarizability path and the Rust test of the
box use `ferric-mp2/src/cpks_polar.rs::static_relaxed_density_ao`, which
returns $2\delta_{ij} + P + P^{\mathsf T}$ and $z$ in the AO basis for a
reference without a frozen core. The third,
`ferric-mp2/src/zvector.rs::build_relaxed_density_ao`, adds
$2\delta_{ij} + p_{ij}$, $p_{ab}$ and $z$ for the blocks $p$ it is given and
does not symmetrize: pass it $P + P^{\mathsf T}$ of (@eq:rimp2-gradient-1)
to get the density of the box. Passed the one-sided $P$, it returns a
correlation density whose diagonal blocks are half the right ones.

## Options {#lagrangian-zvector-options}

| Option | Default | Effect |
|---|---|---|
| `ZvectorControls` (library) | tolerance $10^{-8}$, 50 iterations | the stop rule above |
| `FERRIC_ZVEC_TRACE` | off | prints the residual per iteration |

## Sources {#lagrangian-zvector-sources}

| Source | What it gives |
|---|---|
| `scripts/mp2_variant_identities.py`, claim 5 | the Hessian factor |
| `scripts/mp2_gradient_sympy.py`, part G | the relaxed density and the assembled gradient |
| `scripts/zvector_factored_k_sympy.py`, claims Z1 to Z3, N1 to N4 | the factored response $J$ and $K$, closed and open shell |

**Known limits (2026-11-15).** `solve_zvector` takes a closed-shell
reference only. The unrestricted RI-MP2 gradients solve their own coupled
two-spin Z-vector (section @sec:u-rimp2-gradient). There is no unrestricted
OO-RI-MP2 gradient (section @sec:oo-rimp2-gradient).
