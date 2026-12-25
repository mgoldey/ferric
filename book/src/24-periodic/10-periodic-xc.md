# Exchange and correlation on a periodic grid {#periodic-xc}

<!-- status: edit; registry: pbc-ks, pbc-mgga -->

The semilocal exchange-correlation energy of a crystal is an integral over one
cell of a function of the density. A molecular code already has a grid for such
integrals: spheres of points around each nucleus, with a weight function that
divides space among the atoms. In a crystal the spheres of one cell overlap
the atoms of the neighbouring cells, so two questions need an answer. Which
atoms compete for a point? And how does a set of full atomic spheres, which
fills more than one cell, integrate over exactly one?

This section answers both, then differentiates the resulting sum:

1. the grid and why it integrates one cell (@sec:periodic-xc-one-cell);
2. the partition weight and its derivative with respect to each image atom
   (@sec:periodic-xc-weight-derivative);
3. $E_{xc}$ and $V_{xc}(k)$ from Bloch orbitals (@sec:periodic-xc-potential);
4. the force (@sec:periodic-xc-force) and the strain derivative
   (@sec:periodic-xc-strain) of $E_{xc}$;
5. the terms a meta-GGA adds to each (@sec:periodic-xc-mgga).

| Symbol | Meaning | Code name |
|---|---|---|
| $g$, $H(g)$ | grid point, its home atom in the cell | `home_atom` |
| $\boldsymbol\delta_g$, $w^\text{rl}_g$ | offset from the home atom, radial times Lebedev weight | `w_rl` |
| $\mathbf X_K = \mathbf R_{a(K)} + \mathbf L_K$ | image atom $K$ of cell atom $a(K)$ | `nb[k].xyz`, `nb_cell[k]` |
| $w_{A,\mathbf L}(\mathbf r)$ | partition weight of image $A + \mathbf L$ | |
| $W_g = w^\text{rl}_g\,w_{H(g),0}(\mathbf r_g)$ | the point's final weight | `weight` |
| $D$, $W$ | neighbour cutoff and taper width | `neighbour_cutoff`, `neighbour_switch` |
| $e(\rho_\alpha, \rho_\beta, \sigma_{\alpha\alpha}, \sigma_{\alpha\beta}, \sigma_{\beta\beta})$ | XC energy per volume, $\rho\,\varepsilon_{xc}$ | `eps` |
| $\phi_{\mu k}$ | Bloch AO, $\sum_{\mathbf L}e^{ik\cdot\mathbf L}\chi_\mu(\mathbf r - \mathbf R_\mu - \mathbf L)$ | `chi[k]` |
| $\mathbf c^\sigma$ | GGA vector $2v_{\sigma\sigma}\nabla\rho_\sigma + v_{\alpha\beta}\nabla\rho_{\sigma'}$ | `c` |

| Entry point | Location |
|---|---|
| Grid | `ferric-pbc/src/dft.rs::PeriodicGrid` |
| Weight and derivative | `ferric-dft/src/becke.rs::{partition_weight_over,partition_weight_over_and_grad}` |
| Energy and potential, Gamma | `ferric-pbc/src/dft.rs::PeriodicXc` |
| Energy and potential, $k$ mesh | `ferric-pbc/src/kdft.rs::KPeriodicXc` |
| Force | `ferric-pbc/src/grad.rs::xc_gradient`, `ferric-pbc/src/kxcgrad.rs::kpoint_rks_gradient`, `ferric-pbc/src/kuxcgrad.rs::kpoint_uks_gradient` |
| Strain | `ferric-pbc/src/stress.rs::xc_stress`, `ferric-pbc/src/kxcstress.rs::kpoint_rks_stress`, `ferric-pbc/src/kuxcstress.rs::kpoint_uks_stress` |

## One cell from whole atomic spheres {#periodic-xc-one-cell}

Give every atom of the infinite crystal a weight function, with

$$ \sum_{A\in\text{cell}}\sum_{\mathbf L}w_{A,\mathbf L}(\mathbf r) = 1, \qquad w_{A,\mathbf L}(\mathbf r) = w_{A,0}(\mathbf r - \mathbf L) . \label{eq:pbc-xc-partition} $$

The first is the partition of unity. The second is translation covariance: the
weights depend only on where the atoms are relative to the point, and the
crystal looks the same from $\mathbf r$ and from $\mathbf r - \mathbf L$. Insert
the 1 under the cell integral of a lattice-periodic $f$, use covariance, and use
$f(\mathbf r) = f(\mathbf r - \mathbf L)$:

$$
\int_\text{cell}f\,d\mathbf r
 = \sum_A\sum_{\mathbf L}\int_\text{cell}w_{A,0}(\mathbf r - \mathbf L)f(\mathbf r - \mathbf L)\,d\mathbf r
 = \sum_A\sum_{\mathbf L}\int_{\text{cell}-\mathbf L}w_{A,0}f\,d\mathbf r
 = \sum_A\int_{\mathbb R^3}w_{A,0}\,f\,d\mathbf r .
$$

The last step is the tiling: the translated cells cover all space once. So the
integral over one cell is the sum over the cell's atoms of integrals over all
space, and each of those is done by one atom-centred grid. Nothing is cut at a
cell face. The grid energy is

$$ E_{xc} = \sum_gW_g\,e(\mathbf r_g), \qquad \mathbf r_g = \mathbf R_{H(g)} + \boldsymbol\delta_g, \qquad W_g = w^\text{rl}_g\,w_{H(g),0}(\mathbf r_g) . \label{eq:pbc-xc-energy} $$

There is no factor $\Omega$ and no $1/N_k$: the weights carry the volume.

**Which atoms compete.** The weight of an atom at $\mathbf r$ is a ratio
$P_A/\sum_BP_B$ of cell functions (section @sec:grids-becke-partition), and the
list of atoms must end somewhere. The simplest rule takes every image atom within
a distance $D$ **of the point**. The choice of centre matters. With this rule the
list depends on $\mathbf r$ alone, so all the homes that see the point use the
same denominator, and @eq:pbc-xc-partition holds exactly at any $D$ for which the
list is not empty. A list drawn around the home atom, or around the cell, would
give different denominators for different homes, and the weights would no longer
sum to one.

The list is never empty when $D$ is at least the covering radius of the atom
lattice, $\max_{\mathbf r}\min_{A,\mathbf L}|\mathbf r - \mathbf R_A - \mathbf L|$.
`ferric-pbc/src/dft.rs::covering_radius_bound` bounds that radius from above and
the build refuses a smaller $D$. The default list has no $D$ (below).

> **Verified equation {#eq:pbc-xc-cell-integral}** · whole atomic spheres integrate one cell
>
> With the neighbour list drawn around the point,
> $\sum_{A\in\text{cell}}\int_{\mathbb R^3}w_{A,0}f = \int_\text{cell}f$
> for an arbitrary lattice-periodic $f$. On a one-dimensional two-atom crystal
> with size-adjusted SSF weights the two sides are equal in exact rational
> arithmetic, for the hard mask and for the tapered one. A $D$ below the
> covering radius breaks the equality.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_xc_sympy.py`, claim `cell-integral` |
> | Negative control | the runner draws the list around the cell's origin; the claim itself requires the short $D$ to fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/dft.rs::generate_points` |
> | Code test | `grid_integrates_lattice_density_and_overlap` in `crates/ferric-pbc/tests/pbc_rks.rs` |
>
> <!-- verified: id=pbc.xc.cell-integral; script=scripts/pbc_xc_sympy.py; claim=cell-integral; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/dft.rs::generate_points; rust_test=ferric-pbc/tests/pbc_rks.rs::grid_integrates_lattice_density_and_overlap; registry=pbc-ks -->

**When $D$ stops mattering.** A partition of unity is not yet the partition of
the infinite crystal. The SSF step function is exactly 0 or 1 outside
$|\nu| < 0.64$, so far atoms can drop out exactly, and we can ask how far is
far. Let $C$ be the atom nearest the point, at distance $d_C$, and $B$ another
at $d_B$. The triangle inequality $R_{BC} \le d_B + d_C$ gives

$$ \mu_{BC} = \frac{d_B - d_C}{R_{BC}} \ge \frac{d_B - d_C}{d_B + d_C}, $$

so $\nu_{BC} \ge 0.64$, and with it $P_B = 0$, once $d_B \ge \kappa d_C$ with

$$ \kappa = \frac{1 + m}{1 - m}, \qquad m + a_{BC}(1 - m^2) = 0.64 . $$

For equal radii $m = 0.64$ and $\kappa = 41/9 = 4.56$. The size adjustment
is least favourable at its clip $a_{BC} = -\tfrac12$, where $\kappa = 9.6$.

So an atom beyond $\kappa d_C$ has no weight of its own. That does not make it
irrelevant. It is still a factor $s_{EB}$ in the cell function of every other
atom $E$, and $s_{EB} = 1$ needs $d_B \ge \kappa d_E$, not $\kappa d_C$. An
atom $E$ takes part when $d_E < \kappa d_C$, so what is sufficient is
$d_B \ge \kappa^2d_C$. The difference is not only formal. Put three equal atoms
on a line through the point at distances 1 (the nearest), 2.2 on the other side,
and 4.6 beyond the first. The third has weight 0, since $4.6 > 4.56$, but
leaving it out moves the weight of the first by $1.8\times10^{-3}$. In crystals
the error of a list cut at $\kappa d_C$ is as large: up to
$1.6\times10^{-3}$ on the 4 Bohr H$_2$ cell and $1.4\times10^{-3}$ on
primitive diamond.

A ball of radius $\kappa^2d_C$ would be sufficient but wasteful: up to 92 times
$d_C$ for Li and H. The default grid finds the smaller list at every point
(`ferric-dft/src/becke.rs::SsfReach::support`): the atoms within reach of having
weight, then every atom whose factor in the cell function of an atom that does
have weight is not exactly 1. The weights are then those of the infinite crystal
to rounding ($3\times10^{-16}$ against a list twice as far, on eight cells from
diamond to a 25 Bohr box of water), so they are as smooth in the atomic
positions as the step function itself. Cell functions below $10^{-24}$ of the
nearest atom's are counted as zero. A typical point of a dense cell needs 100 to
200 images; one in the middle of a 40 Bohr vacuum gap needs several thousand.

> **Verified equation {#eq:pbc-xc-ssf-support}** · where the SSF weights stop depending on the list
>
> An atom at $d_B \ge \kappa d_\text{min}$ has zero SSF weight, with
> $\kappa = 41/9$ for equal radii and 9.6 at the clipped size adjustment.
> Dropping it from the list can still change the other weights; dropping an atom
> beyond $\kappa$ times the distance of every contributing atom cannot.
> $\kappa^2d_\text{min}$ is therefore always far enough.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_xc_sympy.py`, claim `ssf-support` |
> | Negative control | the claim itself requires the atom at $4.6\,d_\text{min}$ to move a weight |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-dft/src/becke.rs::SsfReach` |
> | Code test | `support_weights_are_those_of_a_converged_list` in `crates/ferric-pbc/src/dft.rs` |
>
> <!-- verified: id=pbc.xc.ssf-support; script=scripts/pbc_xc_sympy.py; claim=ssf-support; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-dft/src/becke.rs::SsfReach; rust_test=ferric-pbc/src/dft.rs::support_weights_are_those_of_a_converged_list; registry=pbc-ks -->

**The cutoff and the taper.** The key `neighbour_cutoff = D` replaces the exact
list by every image within $D$ of the point. Below the support a weight then jumps when an image
crosses $D$ from a point, and so does the energy. The key
`neighbour_switch = W` replaces the mask by a presence $f_C = f(d_C)$ that falls
smoothly from 1 at $D - W$ to 0 at $D$:

$$ f = t^3(10 - 15t + 6t^2),\quad t = \frac{D - d}{W}, \qquad
P_B = f_B\prod_{C\ne B}\big[1 - f_C(1 - s_{BC})\big] . \label{eq:pbc-xc-taper} $$

An atom with $f = 1$ enters as before. One with $f = 0$ has $P = 0$ and
contributes a factor 1 to every other atom, so it is absent. The list still
depends on $\mathbf r$ alone, so @eq:pbc-xc-partition is still exact, provided the
fully present zone $D - W$ covers space. $W = 0$ is the hard mask. Becke's cell
functions have no compact support, so that partition always uses a mask.

**The uniform grid.** The alternative `ferric-pbc/src/dft.rs::PeriodicGrid::uniform`
takes points at fixed fractional coordinates with weight $\Omega/N$. It has no
partition and no home atoms.

## The derivative of a weight {#periodic-xc-weight-derivative}

Section @sec:grids-becke-partition differentiates a molecular Becke weight. The
periodic kernel differs in three ways: the atoms are images, the step function
is SSF, and its zeros are exact. Write $\mathbf u_B = (\mathbf r - \mathbf X_B)/d_B$
and $\hat{\mathbf e}_{BC} = (\mathbf X_B - \mathbf X_C)/R_{BC}$. At fixed
$\mathbf r$,

$$
\frac{\partial\mu_{BC}}{\partial\mathbf X_B} = -\frac{\mathbf u_B + \mu_{BC}\hat{\mathbf e}_{BC}}{R_{BC}},\qquad
\frac{\partial\mu_{BC}}{\partial\mathbf X_C} = \frac{\mathbf u_C + \mu_{BC}\hat{\mathbf e}_{BC}}{R_{BC}},\qquad
\frac{\partial s_{BC}}{\partial\mu_{BC}} = -\tfrac12g'(\nu)(1 - 2a_{BC}\mu_{BC}) .
$$

The SSF slope follows from its polynomial with $m = \nu/a$, $a = 0.64$:

$$ g'(\nu) = \frac{35 - 105m^2 + 105m^4 - 35m^6}{16a} = \frac{35(1 - m^2)^3}{16a} . $$

It has a triple zero at $m = \pm1$, so $g'$, $g''$ and $g'''$ are continuous there.
For the taper, $df/dd = -30t^2(1 - t)^2/W$, and $f$ is twice continuously
differentiable at both ends.

Now differentiate the product in @eq:pbc-xc-taper with
$t_{BC} = 1 - f_C(1 - s_{BC})$. The presence moves too:
$\partial f_C/\partial\mathbf X_C = -f'(d_C)\mathbf u_C$. So

$$
\frac{\partial P_B}{\partial\mathbf X} = \frac{\partial f_B}{\partial\mathbf X}\prod_Ct_{BC}
 + f_B\sum_C\Big(\prod_{C'\ne C}t_{BC'}\Big)\Big[f_C\frac{\partial s_{BC}}{\partial\mathbf X} - (1 - s_{BC})\frac{\partial f_C}{\partial\mathbf X}\Big],
$$

$$
\frac{\partial w_A}{\partial\mathbf X_K} = \frac{1}{\sum_BP_B}\Big[\frac{\partial P_A}{\partial\mathbf X_K} - w_A\sum_B\frac{\partial P_B}{\partial\mathbf X_K}\Big] . \label{eq:pbc-xc-dweight}
$$

The excluded product must not be computed as $P_B/t_{BC}$: with SSF both can be
exactly 0. The code multiplies the factors before $C$ (a prefix product) by
those after it (a suffix product). When two factors of $P_B$ vanish, every
excluded product does, and the row is skipped.

> **Verified equation {#eq:pbc-xc-weight-derivative}** · the derivative of a partition weight with respect to every image atom
>
> On a triclinic crystal with three elements, one pair of which has the clipped
> size adjustment, @eq:pbc-xc-dweight assembled with prefix and suffix products
> equals the exact derivative for SSF, Becke and tapered SSF weights (largest
> element 1.99 Bohr$^{-1}$, difference $1.3\times10^{-15}$), and the weights of
> all homes at a point sum to 1. The slopes of $g$, of the taper and of
> $\nu(\mu)$ are proved symbolically (claim `smoothing-slopes`).
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_xc_sympy.py`, claims `weight-derivative`, `smoothing-slopes` |
> | Negative control | the runner drops the slope $1 - 2a\mu$ of the size adjustment |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-dft/src/becke.rs::partition_weight_over_and_grad`, `ferric-dft/src/becke.rs::switched_weight` |
> | Code test | `partition_weight_derivative_matches_fd`, `switched_partition_derivative_matches_fd` in `crates/ferric-dft/src/becke.rs` |
>
> <!-- verified: id=pbc.xc.weight-derivative; script=scripts/pbc_xc_sympy.py; claim=weight-derivative; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-dft/src/becke.rs::partition_weight_over_and_grad; rust_test=ferric-dft/src/becke.rs::partition_weight_derivative_matches_fd; registry=pbc-ks -->

"Exact derivative" here and below means a complex step. For an analytic
function, $f(x + ih) = f(x) + ihf'(x) + O(h^2)$, so $\operatorname{Im}f(x + ih)/h$
is $f'(x)$ with an error of order $h^2$ and no subtraction. With $h = 10^{-30}$
the error is far below rounding. The branches (which atoms are in the list,
whether $\nu$ has passed 0.64) are decided by the real part, so the step
differentiates at frozen lists, which is what the code does.

## The energy and potential from Bloch orbitals {#periodic-xc-potential}

Take the densities of section @sec:kpoint-scf, per spin:

$$ \rho_\sigma = \frac1{N_k}\sum_k\sum_{\mu\nu}D^\sigma_{\mu\nu}(k)\,\phi_{\mu k}\phi_{\nu k}^*,\qquad
\nabla\rho_\sigma = \frac2{N_k}\sum_k\operatorname{Re}\sum_{\mu\nu}D^\sigma_{\mu\nu}(k)\,\nabla\phi_{\mu k}\,\phi_{\nu k}^* . $$

Each is lattice-periodic, because the phase that $\phi_{\mu k}$ picks up under a
translation cancels against that of $\phi_{\nu k}^*$. So the previous section's
quadrature applies. The gradient acts on $\chi_\mu(\mathbf r - \mathbf R_\mu - \mathbf L)$
only: the phase $e^{ik\cdot\mathbf L}$ is a constant, and no $ik$ term appears.
The factor 2 with the real part is the product rule: the term with
$\nabla\phi_\nu^*$ is the complex conjugate of the other after exchanging $\mu$
and $\nu$, since $D(k)$ is Hermitian.

Change $D^\sigma(k)$ by a Hermitian $\delta D(k)$. With $v_{\rho\sigma} = \partial e/\partial\rho_\sigma$
and $v_{\sigma\sigma'} = \partial e/\partial\sigma_{\sigma\sigma'}$, where
$\sigma_{\sigma\sigma'} = \nabla\rho_\sigma\cdot\nabla\rho_{\sigma'}$,

$$ \delta e = \sum_\sigma\big[v_{\rho\sigma}\,\delta\rho_\sigma + \mathbf c^\sigma\cdot\delta\nabla\rho_\sigma\big],\qquad
\mathbf c^\alpha = 2v_{\alpha\alpha}\nabla\rho_\alpha + v_{\alpha\beta}\nabla\rho_\beta , \label{eq:pbc-xc-c-vector} $$

and $\mathbf c^\beta$ with the labels exchanged. The same-spin term has a 2
because $\sigma_{\alpha\alpha}$ is a square; the cross term does not. A closed
shell uses the total density, and $\mathbf c = 2v_\sigma\nabla\rho$. Collect the
coefficient of $\delta D_{\mu\nu}$ and write the result as

$$ \delta E_{xc} = \frac1{N_k}\sum_{k,\sigma}\operatorname{Re}\operatorname{tr}\big[V^\sigma_{xc}(k)\,\delta D^\sigma(k)\big], $$

$$ V^\sigma_{xc}(k)_{\mu\nu} = \sum_gW_g\Big[v_{\rho\sigma}\,\phi_{\mu k}^*\phi_{\nu k}
 + \mathbf c^\sigma\cdot\big(\phi_{\mu k}^*\nabla\phi_{\nu k} + \nabla\phi_{\mu k}^*\,\phi_{\nu k}\big)\Big] . \label{eq:pbc-xc-vxc} $$

The conjugate sits on the first index because the trace pairs $V_{\nu\mu}$ with
$\delta D_{\mu\nu}$, which multiplies $\phi_\mu\phi_\nu^*$. The $1/N_k$ stays with
the sum over $k$, so $V_{xc}(k)$ has the normalization of $h(k)$, $J(k)$ and
$K(k)$.

**Check the Gamma limit.** At $k = 0$ and $N_k = 1$ the AOs are real and
@eq:pbc-xc-vxc is the molecular matrix element of section @sec:vxc with
lattice-summed AOs. That is why `PeriodicXc` calls the molecular kernels.

> **Verified equation {#eq:pbc-xc-potential}** · $V_{xc}(k)$ is $N_k$ times the derivative of $E_{xc}$
>
> For a closed-shell and a spin-polarized GGA with every derivative nonzero, on
> a mesh containing a pair $k \ne -k$, the change of $E_{xc}$ along a random
> Hermitian $\delta D(k)$ equals
> $N_k^{-1}\sum_k\operatorname{Re}\operatorname{tr}[V_{xc}(k)\delta D(k)]$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_xc_sympy.py`, claim `vxc-bloch` |
> | Negative control | the runner drops $v_{\alpha\beta}\nabla\rho_\beta$ from $\mathbf c^\alpha$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kxcgrad.rs::chunk_vxc`, `ferric-pbc/src/kdft.rs::KPeriodicXc` |
> | Code test | `uniform_grid_rks_matches_pinned_pyscf_uniform` in `crates/ferric-pbc/tests/pbc_rks.rs` |
>
> <!-- verified: id=pbc.xc.potential; script=scripts/pbc_xc_sympy.py; claim=vxc-bloch; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kxcgrad.rs::chunk_vxc; rust_test=ferric-pbc/tests/pbc_rks.rs::uniform_grid_rks_matches_pinned_pyscf_uniform; registry=pbc-ks -->

## The force {#periodic-xc-force}

Hold $D(k)$ fixed and move cell atom $A$, with all its images. Three things in
@eq:pbc-xc-energy change: the AOs centred on $A$, the points homed on $A$, and the
weights of every point near an image of $A$.

**X1, the orbitals at a fixed grid.** The phases do not depend on the atoms, so
$\partial\phi_{\mu k}/\partial R_{A,j} = -\partial_j\phi_{\mu k}$ for $\mu \in A$ and 0
otherwise. Vary $\rho$: both the $\mu$ and the $\nu$ factor contribute. The two
are complex conjugates, again because $D(k)$ is Hermitian, so keep one and
double its real part. With $p_{\mu k} = \sum_\nu D_{\mu\nu}(k)\phi_{\nu k}^*$ and
$m^i_{\mu k} = \sum_\nu D_{\mu\nu}(k)(\partial_i\phi_{\nu k})^*$,

$$ \frac{\partial\rho}{\partial R_{A,j}} = -\frac2{N_k}\sum_k\operatorname{Re}\sum_{\mu\in A}\partial_j\phi_{\mu k}\,p_{\mu k},\qquad
\frac{\partial(\partial_i\rho)}{\partial R_{A,j}} = -\frac2{N_k}\sum_k\operatorname{Re}\sum_{\mu\in A}\big[\partial_i\partial_j\phi_{\mu k}\,p_{\mu k} + \partial_j\phi_{\mu k}\,m^i_{\mu k}\big] . $$

Multiply by the kernel and the weight to get one vector per point and atom:

$$ a_{g,A,j} = W_g\sum_\sigma\Big[v_{\rho\sigma}\frac{\partial\rho_\sigma}{\partial R_{A,j}} + \sum_ic^\sigma_i\frac{\partial(\partial_i\rho_\sigma)}{\partial R_{A,j}}\Big],
\qquad \text{X1}_A = \sum_ga_{g,A} . \label{eq:pbc-xc-x1} $$

**X3, the motion of the points.** Moving a point by $\mathbf d$ changes $e$ by
$\mathbf d\cdot\nabla e$. No new derivative is needed. If the point and every
atom move together, the density at the point does not change, so
$W_g\nabla e(\mathbf r_g) = -\sum_Ca_{g,C}$. The points homed on $A$ move with it:

$$ \text{X3}_A = -\sum_{g:H(g)=A}\sum_Ca_{g,C} . $$

**X4, the weights.** Atom $A$ moves all its images, so the derivatives
@eq:pbc-xc-dweight fold onto the cell atom. If $A$ is the home atom the point moves
too, and the invariance of $w$ under a common translation gives
$\nabla_{\mathbf r}w = -\sum_K\partial w/\partial\mathbf X_K$:

$$ \frac{dW_g}{d\mathbf R_A} = w^\text{rl}_g\Big[\sum_{K:a(K)=A}\frac{\partial w}{\partial\mathbf X_K} - \delta_{A,H(g)}\sum_K\frac{\partial w}{\partial\mathbf X_K}\Big],
\qquad \text{X4}_A = \sum_ge(\mathbf r_g)\frac{dW_g}{d\mathbf R_A} . \label{eq:pbc-xc-x4} $$

The force on the XC energy is X1 + X3 + X4.

**Check: no net force.** Sum over $A$. X3 cancels X1, since each point has one home.
The bracket in @eq:pbc-xc-x4 sums to zero. So the total vanishes point by
point, at any grid size. Leaving out X3 or X4 leaves a net force the size of the
quadrature error.

On the uniform grid the points and weights do not follow the atoms. X3 and X4
are zero, and X1 alone is the derivative.

> **Verified equation {#eq:pbc-xc-force}** · the XC force is X1 + X3 + X4
>
> For the closed-shell and the polarized GGA on a mesh with complex Bloch
> orbitals, X1 + X3 + X4 equals the exact derivative of $E_{xc}$ at fixed $D(k)$
> for every atom and direction (largest component 10.6, difference
> $7\times10^{-15}$), and the net force is zero to rounding. On the uniform grid
> X1 alone is the derivative. The one-sided sums behind X1 are proved symbolically
> (claim `ao-variation`).
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_xc_sympy.py`, claims `xc-force`, `ao-variation` |
> | Negative control | the runner reverses the sign of X3, and drops the home point's motion from X4 |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/grad.rs::xc_gradient`, `ferric-pbc/src/dft.rs::build_response_grid`, `ferric-pbc/src/kxcgrad.rs::kpoint_rks_gradient` |
> | Code test | `pbe_force_matches_fd_dense_and_rsgdf`, `uniform_grid_force_has_no_grid_terms_and_matches_fd` in `crates/ferric-pbc/tests/pbc_kxcgrad.rs` |
>
> <!-- verified: id=pbc.xc.force; script=scripts/pbc_xc_sympy.py; claim=xc-force; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/grad.rs::xc_gradient; rust_test=ferric-pbc/tests/pbc_kxcgrad.rs::pbe_force_matches_fd_dense_and_rsgdf; registry=pbc-ks -->

The fold of @eq:pbc-xc-x4 is the closure of
`ferric-pbc/src/dft.rs::build_response_grid`:

<!-- excerpt: ferric-pbc/src/dft.rs::build_response_grid -->
```rust
            for (k, dk) in dw.iter().enumerate() {
                for x in 0..3 {
                    out[nb_cell[k]][x] += w_rl * dk[x]; // image k onto its cell atom
                    tot[x] += dk[x];
                }
            }
            for x in 0..3 {
                out[home][x] -= w_rl * tot[x]; // the point rides on its home atom
            }
```

The total KS force adds the terms of section @sec:forces, with $V_{xc}$ inside the
Fock matrix of the Pulay term. The orbital response needs no other change,
because $V_{xc}(k)$ is the exact derivative of the same grid sum
(@eq:pbc-xc-potential).

## The strain derivative {#periodic-xc-strain}

Strain the lattice and the atoms, $\mathbf X \to (1 + \varepsilon)\mathbf X$, as in
section @sec:stress-strain-moves. The phase $k\cdot\mathbf L$ is invariant at fixed
fractional $k$. What happens to a grid point has to be decided, and ferric lets
the sphere ride on its atom without deforming:

$$ \mathbf r_g = (1 + \varepsilon)\mathbf O_g + \boldsymbol\delta_g,\qquad \mathbf O_g = \mathbf R_{H(g)} . $$

The radial and angular weights $w^\text{rl}_g$ then stay constant. The vector from
an image to the point is $\mathbf r_g - \mathbf X_K$, and its strain derivative is
$\hat{\mathbf x}_a(\mathbf O_g - \mathbf X_K)_b$: the anchor appears, not the point.
So an AO and its gradient change by first moments over the images,

$$ m^{ab}_{\mu k} = \frac{d\phi_{\mu k}}{d\varepsilon_{ab}} = \sum_{\mathbf L}e^{ik\cdot\mathbf L}\,\partial_a\chi_\mu(\mathbf r_g - \mathbf X_{\mu\mathbf L})(\mathbf O_g - \mathbf X_{\mu\mathbf L})_b,\qquad
m^{i,ab}_{\mu k} = \sum_{\mathbf L}e^{ik\cdot\mathbf L}\,\partial_i\partial_a\chi_\mu\,(\mathbf O_g - \mathbf X_{\mu\mathbf L})_b . \label{eq:pbc-xc-moments} $$

The second is $d(\partial_i\phi_{\mu k})/d\varepsilon_{ab}$. There is no further term
from $\partial_i$ itself, because $\partial_i\chi$ is a fixed function evaluated at a
moved argument. A formulation in strained coordinates differs:
there the metric of $\nabla$ changes. The moments cannot be assembled from
$\nabla\phi$ after the lattice sum, since each image has its own lever arm.

The AO part is X1 with $-\partial_j\phi$ replaced by $m^{ab}$, and the point motion is
already inside it:

$$ \Big(\frac{dE_{xc}}{d\varepsilon_{ab}}\Big)_\text{AO} = \frac2{N_k}\sum_{g,\sigma,k}W_g\operatorname{Re}\sum_\mu\Big[v_{\rho\sigma}m^{ab}_{\mu k}\,p^\sigma_{\mu k} + \sum_ic^\sigma_i\big(m^{i,ab}_{\mu k}\,p^\sigma_{\mu k} + m^{ab}_{\mu k}\,m^{i,\sigma}_{\mu k}\big)\Big] . \label{eq:pbc-xc-strain-ao} $$

The weight depends on the vectors between the images and the point. Add the motion
of the images, $\varepsilon\mathbf X_K$, and of the point, $\varepsilon\mathbf O_g$, and use
$\nabla_{\mathbf r}w = -\sum_K\partial w/\partial\mathbf X_K$ again:

$$ \frac{dW_g}{d\varepsilon_{ab}} = w^\text{rl}_g\sum_K\frac{\partial w}{\partial X_{K,a}}(\mathbf X_K - \mathbf O_g)_b,\qquad
\Big(\frac{dE_{xc}}{d\varepsilon_{ab}}\Big)_\text{weight} = \sum_ge(\mathbf r_g)\frac{dW_g}{d\varepsilon_{ab}} . \label{eq:pbc-xc-strain-weight} $$

Here the sum is over images and not over cell atoms, so the fold of the force
cannot be reused.

**Where is the volume term?** A plane-wave XC stress has $\delta_{ab}E_{xc}$ from the
volume element. On the atom-centred grid it is hidden in the weights: stretching
the crystal moves the competing atoms apart, and the weights grow to fill the new
volume. On the uniform grid it is explicit. There every point is its own anchor,
$\mathbf O_g = \mathbf r_g$, and $W_g = \Omega/N$ gives

$$ \frac{dW_g}{d\varepsilon_{ab}} = \delta_{ab}W_g . $$

> **Verified equation {#eq:pbc-xc-strain}** · the XC strain derivative
>
> @eq:pbc-xc-strain-ao plus @eq:pbc-xc-strain-weight equals the exact strain derivative
> of $E_{xc}$ at fixed $D(k)$ and frozen integer lists, for all nine components, for
> the closed-shell and the polarized GGA: on the atom-centred grid with the home
> atom as anchor, and on the uniform grid with the point as anchor and
> $dW_g = \delta_{ab}W_g$ (largest component 8.1, difference $4\times10^{-15}$).
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_xc_sympy.py`, claims `xc-strain`, `ao-variation` |
> | Negative control | the runner anchors an atom-grid point at itself, and drops the uniform grid's volume response |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/stress.rs::xc_stress`, `ferric-pbc/src/dft.rs::build_strain_grid`, `ferric-pbc/src/kxcstress.rs::strain_points_for` |
> | Code test | `atom_grid_pbe_stress_matches_fd_all_nine_antisymmetric_part_included` in `crates/ferric-pbc/tests/pbc_kxcstress.rs` |
>
> <!-- verified: id=pbc.xc.strain; script=scripts/pbc_xc_sympy.py; claim=xc-strain; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/stress.rs::xc_stress; rust_test=ferric-pbc/tests/pbc_kxcstress.rs::atom_grid_pbe_stress_matches_fd_all_nine_antisymmetric_part_included; registry=pbc-ks -->

**The stress is not symmetric on the atom grid.** The Lebedev offsets
$\boldsymbol\delta_g$ are fixed in the laboratory. A rotation of the crystal turns the
atoms but not the spheres, so the grid energy is not invariant under it, and
$\sigma_{ab} - \sigma_{ba}$ is the size of the quadrature error. That is a property
of the energy and not an error in its derivative. A cell optimizer uses the
symmetric part.

## Meta-GGA: the kinetic-energy density {#periodic-xc-mgga}

A meta-GGA adds one argument per spin,

$$ \tau_\sigma = \frac{1}{2N_k}\sum_k\sum_i\sum_{\mu\nu}D^\sigma_{\mu\nu}(k)\,\partial_i\phi_{\mu k}(\partial_i\phi_{\nu k})^* , \label{eq:pbc-xc-tau} $$

and $e$ becomes $e(\rho, \sigma, \tau)$ with $v_{\tau\sigma} = \partial e/\partial\tau_\sigma$.
$\tau_\sigma$ is real because $D^\sigma(k)$ is Hermitian, and lattice-periodic for the reason
$\rho_\sigma$ is. The gradient acts on the full Bloch function, so $\tau$ contains the
kinetic energy of the crystal momentum. A closed shell uses the total $D$ and the total
$\tau$.

Everything in the previous three sections stands, with $e$, $v_\rho$ and $v_\sigma$ now
evaluated at $\tau$. Each step gains one term.

**The potential.** $\tau_\sigma$ is linear in $D^\sigma$. The coefficient of
$\delta D_{\mu\nu}$ is $\tfrac12W_gv_{\tau\sigma}\sum_i\partial_i\phi_\mu(\partial_i\phi_\nu)^*$, so

$$ V^{\tau,\sigma}(k)_{\mu\nu} = \sum_g\tfrac12W_g\,v_{\tau\sigma}\sum_i(\partial_i\phi_{\mu k})^*\,\partial_i\phi_{\nu k} \label{eq:pbc-xc-vtau} $$

is added to $V^\sigma_{xc}(k)$. It is the derivative with respect to the density
matrix, which is what the SCF needs; $\delta E/\delta\rho(\mathbf r)$ is never formed.

**The force.** An atom move changes $\partial_i\phi_\mu$ by $-\partial_j\partial_i\phi_\mu$ for
$\mu \in A$. Both factors of @eq:pbc-xc-tau vary, and the two terms are complex
conjugates. The doubling meets the $\tfrac12$:

$$ \frac{\partial\tau_\sigma}{\partial R_{A,j}} = -\frac1{N_k}\sum_k\operatorname{Re}\sum_{\mu\in A}\sum_i\partial_j\partial_i\phi_{\mu k}\,m^{i,\sigma}_{\mu k} . \label{eq:pbc-xc-tau-force} $$

The prefactor is $-1$ where that of $\rho$ is $-2$. No new AO quantity is needed: the
GGA already evaluates the AO Hessian and $m^i$. $W_gv_{\tau\sigma}\,\partial\tau_\sigma/\partial R_{A,j}$
joins $a_{g,A,j}$ of @eq:pbc-xc-x1. X3 is minus the sum of $a_{g,A}$ over the atoms, and
translation invariance holds for $\tau$ as for $\rho$, so X3 picks up the motion of $\tau$ at
the point with no $\nabla\tau$ evaluated. X4 uses $e$ and has no change.

**The strain.** $d(\partial_i\phi_\mu)/d\varepsilon_{ab}$ is the second moment of
@eq:pbc-xc-moments. The same cancellation gives

$$ \frac{d\tau_\sigma}{d\varepsilon_{ab}} = \frac1{N_k}\sum_k\operatorname{Re}\sum_\mu\sum_i m^{i,ab}_{\mu k}\,m^{i,\sigma}_{\mu k} , \label{eq:pbc-xc-tau-strain} $$

and $\sum_gW_gv_{\tau\sigma}\,d\tau_\sigma/d\varepsilon_{ab}$ joins @eq:pbc-xc-strain-ao. The weight
response does not change.

**Check against a homogeneous system.** Scale lengths by $1 + \lambda$, that is
$\varepsilon = \lambda\,1$, on the uniform grid. There $\mathbf O_g = \mathbf r_g$, and for a plane wave
of fixed fractional $k$ the Bloch function keeps its value while its gradient falls as
$1 - \lambda$. So $d\tau/d\lambda = -2\tau$ at a fixed number of waves in the cell. In Gaussians
the exponent is fixed instead and the change enters through the moments; the proof covers that
case.

**Spin.** $\tau_\alpha$ and $\tau_\beta$ enter $e$ separately, and each spin's terms use its own
$v_{\tau\sigma}$ and $D^\sigma$. For $D^\alpha = D^\beta$ any exchange of the two labels has
no effect, so a closed-shell comparison cannot detect one. The proof and the
polarized tests use $D^\alpha \ne D^\beta$. ROKS uses the same terms on its two spin
densities.

> **Verified equation {#eq:pbc-xc-mgga}** · the $\tau$ terms of the potential, force and strain
>
> For a closed-shell $e(\rho, \sigma, \tau)$ and a polarized one with a
> $\tau_\alpha\tau_\beta$ term, on complex Bloch orbitals: $V_{xc}(k) + V^\tau(k)$ is $N_k$ times the
> derivative of $E_{xc}$, X1 + X3 + X4 with @eq:pbc-xc-tau-force is its derivative with
> respect to every atom, and the AO and weight terms with @eq:pbc-xc-tau-strain are its nine
> strain derivatives on both grids, all to $10^{-14}$. The one-sided form of
> $\partial\tau$ is proved symbolically (claim `tau-variation`).
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_xc_sympy.py`, claims `mgga-vxc-bloch`, `mgga-force`, `mgga-strain`, `tau-variation` |
> | Negative control | the runner drops the $\tfrac12$ of $V^\tau$, gives the force term the prefactor $-2$, and doubles the strain term |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kxcgrad.rs::{chunk_tau,add_vtau}`, `ferric-pbc/src/kuxcgrad.rs::kpoint_uks_gradient`, `ferric-pbc/src/kxcstress.rs::kpoint_rks_stress` |
> | Code test | `fixed_density_xc_force_matches_fd_of_exc` in `crates/ferric-pbc/tests/pbc_kxcgrad_mgga.rs`, `polarized_fixed_density_xc_stress_matches_fd` in `crates/ferric-pbc/tests/pbc_kuxc_mgga.rs` |
>
> <!-- verified: id=pbc.xc.mgga; script=scripts/pbc_xc_sympy.py; claim=mgga-force; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kxcgrad.rs::{chunk_tau,add_vtau}; rust_test=ferric-pbc/tests/pbc_kxcgrad_mgga.rs::fixed_density_xc_force_matches_fd_of_exc; registry=pbc-mgga -->

**Gamma.** The Gamma energy evaluates @eq:pbc-xc-tau with real AOs
(`ferric-pbc/src/dft.rs::PeriodicXc`). The Gamma force and stress are the mesh
code on a $1\times1\times1$ mesh (`ferric-pbc/src/gamma_mgga.rs`). Exact exchange in a hybrid
meta-GGA is linear in the energy and adds the terms of sections @sec:forces and
@sec:exchange-divergence-rsh-derivatives.

## What is proven and what is not {#periodic-xc-limits}

The proof's functional is invented, with every derivative nonzero, and its grid has
five arbitrary points per atom. The identities hold for any functional, points and
weights, so neither has to be physical. The proof does not cover these:

- The density floor. Below it the code sets $v_\rho$, $v_\sigma$ and $v_\tau$ to zero while the
  energy keeps libxc's value, so the potential and the derivatives omit the
  contribution of those points.
- The AO extent screen (`ao_threshold`, $10^{-15}$).
- An image crossing the hard cutoff $D$. The energy steps there, and no derivative
  describes a step. The taper removes it.
- Quadrature error, which is measured, not derived: the table in the module
  documentation of `crates/ferric-pbc/src/dft.rs` and the tests of
  `crates/ferric-pbc/tests/pbc_rks.rs`.

## Sources {#periodic-xc-sources}

| Source | What it gives |
|---|---|
| `scripts/pbc_xc_sympy.py` | the proof |
| A. D. Becke, *J. Chem. Phys.* **88**, 2547 (1988) | the fuzzy-cell partition |
| R. E. Stratmann, G. E. Scuseria and M. J. Frisch, *Chem. Phys. Lett.* **257**, 213 (1996) | the SSF step function |
| section @sec:grids-becke-partition | the molecular weights and their derivative |
