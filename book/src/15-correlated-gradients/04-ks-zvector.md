# Kohn–Sham Z-vector for post-SCF corrections {#ks-zvector}

<!-- status: ready; registry: ks-zvector, ks-zvector-null-mode -->

A many-body dispersion energy evaluated from a converged Kohn–Sham density
has the same problem as MP2 on Hartree–Fock orbitals. It depends on the
orbitals through the density, but the orbitals were chosen to minimize the
Kohn–Sham energy, not the dispersion energy. When a nucleus moves, the
orbitals relax, the density changes, and the dispersion energy changes with
it at first order. Its gradient needs the same orbital relaxation term as a
correlated method, with the Kohn–Sham orbital Hessian in place of the
Hartree–Fock one.

ferric provides it as one module, `ferric-scf/src/zvector_ks.rs`, for RKS, UKS and
ROKS references. Its only production caller is the MBD@rsSCS gradient of
section @sec:mbd, where $Q$ is the MBD energy and $V$ its derivative with
respect to the density through the Hirshfeld volumes. The
derivation is section @sec:ks-zvector-equations, and the proof is `scripts/ks_zvector_sympy.py`.

| Symbol | Meaning | Code name |
|---|---|---|
| $Q(R, D)$ | the post-SCF quantity | |
| $V$ | $\partial Q/\partial D$ in the AO basis, symmetric | `v_ao` |
| $H$ | KS orbital Hessian, the Jacobian of $F_{ai} = 0$ | the Hessian product |
| $Z$ | the multipliers | `z` |
| $g(D, W)$ | the SCF gradient expression at density $D$ and energy-weighted density $W$ | `ks_gradient_closed_for_density` |

| Entry point | Location |
|---|---|
| Rust | `ferric-scf/src/zvector_ks.rs::{relaxation_gradient_closed,relaxation_gradient_unrestricted,relaxation_gradient_roks}` |
| Caller | `crates/ferric-rpa/src/dispersion/mbd_scf.rs` (MBD@rsSCS exact gradient) |
| CLI, Python | through `[dft] dispersion = "mbd"` with `task = "optimize"`, and `run_dft(dispersion="mbd", with_gradient=True)` |

## The equations {#ks-zvector-equations}

### The split {#ks-zvector-split}

The total derivative splits into a fixed-orbital part, which the caller
supplies, and the relaxation:

$$ \frac{dQ}{dR} = \frac{\partial Q}{\partial R}\bigg|_{\text{occupied orbitals fixed}} + \sum_{ai}Z_{ai}\frac{\partial F_{ai}}{\partial R}, \qquad H Z = -4V_{vo}, \quad V_{vo} = \mathbf C_v^{\mathsf T}V\mathbf C_o . \label{eq:ks-zvector-1} $$

"Fixed" means the occupied orbitals follow their basis functions and stay
orthonormal, $\delta\mathbf C_o = -\tfrac12\mathbf C_o S^x_{oo}$, and the
virtual space follows as the orthogonal complement. Along that path the
Brillouin condition is not kept, so the orbitals must also rotate by some
$\kappa^x$, and that rotation is what the relaxation term accounts for.

Written out, the caller's part is

$$ \frac{\partial Q}{\partial x}\bigg|_D + \operatorname{tr}\big[V\,\delta D^{\mathrm{fix}}\big], \qquad \delta D^{\mathrm{fix}} = -\tfrac12\,DS^xD \quad \text{(RKS)} . $$

The RKS form follows from $\delta\mathbf C_o = -\tfrac12\mathbf C_oS^x_{oo}$:
$\delta D = 2(\delta\mathbf C_o\mathbf C_o^{\mathsf T} + \mathbf C_o\delta\mathbf C_o^{\mathsf T}) = -2\mathbf C_oS^x_{oo}\mathbf C_o^{\mathsf T}$,
and $-\tfrac12DS^xD = -\tfrac12\cdot4\,\mathbf C_o(\mathbf C_o^{\mathsf T}S^x\mathbf C_o)\mathbf C_o^{\mathsf T}$
is the same matrix. The module supplies the second term of (@eq:ks-zvector-1) from one
linear solve.

Why one solve? The orbitals rotate as $\mathbf C \leftarrow \mathbf C\,U(\kappa)$ with
$\kappa_{ai}$ stored, and the Brillouin condition holds at every geometry. So
along $x$

$$ \partial_xF_{ai}\big|_{\mathrm{fix}} + (H\kappa^x)_{ai} = 0, \qquad H_{ai,bj} = \frac{\partial F_{ai}}{\partial\kappa_{bj}} . $$

Write the rotation part of $dQ$ as $c\,\kappa\cdot V_{vo}$, with $c$ the
occupation factor (4 for RKS, below). Substitute $\kappa^x = -H^{-1}\partial_xF$
and move $H^{-1}$ to the left, which is allowed because $H$ is symmetric:
$c\,V\cdot\kappa^x = -c\,V\cdot H^{-1}\partial_xF = Z\cdot\partial_xF$ with
$HZ = -c\,V_{vo}$.

Where does the factor 4 come from? It is the closed-shell occupation. A
rotation $\kappa$ changes the density $D = 2\mathbf C_o\mathbf C_o^{\mathsf T}$
by $2\mathbf C(\kappa + \kappa^{\mathsf T})\mathbf C^{\mathsf T}$, where
$\kappa + \kappa^{\mathsf T}$ has $\kappa_{ai}$ in both off-diagonal corners.
Contract with the symmetric $V$: $dQ = \operatorname{Tr}[V\,\delta D] = 4\sum\kappa_{ai}V_{ai}$.
The same count gives $dE = 4\sum\kappa_{ai}F_{ai}$. Then the argument of section
@sec:lagrangian-zvector-lagrangian, with $\partial Q/\partial\kappa = 4V_{vo}$ and $H$ symmetric, gives
$HZ = -4V_{vo}$.

### The Hessian and $f_{xc}$ {#ks-zvector-hessian-fxc}

The Hessian product applied to a trial $x$ is

$$ (Hx)_{ai} = (F_{vv}x - xF_{oo})_{ai} + \big(\mathbf C_v^{\mathsf T}\,\delta F[\delta D(x)]\,\mathbf C_o\big)_{ai}, \qquad \delta F[\delta D] = \delta J - \tfrac12\big(c_{\mathrm{sr}}\delta K_{\mathrm{sr}} + c_{\mathrm{lr}}\delta K_{\mathrm{lr}}\big) + \delta V_{xc} , $$

with $\delta D(x) = 2(\mathbf C_vx\mathbf C_o^{\mathsf T} + \text{h.c.})$, the
density change of a rotation $x$ counted above.
The first term is the orbital-energy difference in a non-canonical
representation. The second is the response of the Kohn–Sham Fock matrix to
the density change: the Coulomb response, the exact-exchange response scaled
by the functional's short- and long-range fractions, and the XC response
$\delta V_{xc}$. For a closed shell $\delta V_{xc}$ is the spin kernel
$f_{xc}$ applied to $\delta D_\alpha = \delta D_\beta = \tfrac12\delta D$. The
$f_{xc}$ term is what distinguishes this Hessian from the Hartree–Fock one of
section @sec:lagrangian-zvector. It carries the second derivative of the XC functional, so the
kernel for a GGA includes the $\sigma = |\nabla\rho|^2$ couplings and the
kernel for a τ-only meta-GGA the $\tau$ couplings.

### The contraction without new derivative integrals {#ks-zvector-contraction-fd}

The relaxation term needs $\partial F_{ai}/\partial R$, which would normally
need new derivative integrals. The code avoids them. Since
$F_{ai} = \tfrac14\partial E/\partial\kappa_{ai}$, contract with $Z$ and
exchange the order of the two derivatives. The derivative along $Z$ is a
derivative in $t$ at orbitals rotated by $tZ$, and the nuclear derivative of
$E$ along the fixed path is the ordinary SCF gradient expression $g(D, W)$:

$$ \sum_{ai}Z_{ai}\frac{\partial F_{ai}}{\partial R} = \frac14\,\frac{d}{dt}\,g\big(D(t),\; W + t\,\dot W\big)\Big|_{t=0}, \qquad \delta D_Z = 2(\mathbf C_vZ\mathbf C_o^{\mathsf T} + \mathbf C_oZ^{\mathsf T}\mathbf C_v^{\mathsf T}), \label{eq:ks-zvector-contraction} $$

with $\dot D(0) = \delta D_Z$, $\dot W = \tfrac12(\delta D_ZFD + DF\delta D_Z + D\,\delta F\,D)$ and
$\delta F$ the response Fock matrix of $\delta D_Z$. $\dot W$ is the
derivative of $W = \tfrac12DFD$ by the product rule. $g$ is linear in $W$, so
$W + t\dot W$ is exact to the order needed.

Why is $W = \tfrac12DF[D]D$ the energy-weighted density of the fixed path?
The energy changes along that path through $\operatorname{tr}(F\,\delta D^{\mathrm{fix}})$,
and by the cyclic trace

$$ \operatorname{tr}\big(F\,\delta D^{\mathrm{fix}}\big) = -\tfrac12\operatorname{tr}\big(F\,DS^xD\big) = -\operatorname{tr}\big(S^xW\big) $$

for any projector $D$ of this form. That is the overlap term of the SCF
gradient expression.

The exchange of derivatives is taken at $t = 0$, but $g$ is evaluated at
$t \ne 0$. For $t \ne 0$ the fixed path of the rotated orbitals differs from
the rotated fixed path by an occupied-virtual rotation of order $t$. Its
energy gradient is itself of order $t$, so its contribution is $O(t^2)$ and
the $t$-derivative at $t = 0$ is unchanged.

The code takes a central difference in $t$ of the SCF gradient routine
itself, with $D(t)$ built from occupied orbitals rotated by $tZ$ and
re-orthonormalized:

$$ D(t) = 2\,\mathbf C_o(t)\mathbf C_o(t)^{\mathsf T}, \qquad \mathbf C_o(t) = (\mathbf C_o + t\,\mathbf C_vZ)\,(\mathbf 1 + t^2Z^{\mathsf T}Z)^{-1/2} . $$

That is an exact projector, positive semidefinite, which the fitted-exchange
gradient needs; $D \pm t\,\delta D_Z$ is not. The projector has an odd $t^3$
term, $-t^3(\mathbf C_vZZ^{\mathsf T}Z\mathbf C_o^{\mathsf T} + \text{h.c.})$, from
the $(\mathbf 1 + t^2Z^{\mathsf T}Z)^{-1/2}$ factor, and its even $t^2$ term
enters the bilinear two-electron part. So the central difference carries an
$O(t^2)$ error in every part of $g$, not only the XC part. At the chosen
step, $t\max|\delta D_Z| = 10^{-4}$ (`T_SCALE`), it is about $10^{-8}$
relative.

The contraction uses the same routine, $J/K$ route and XC grid response as
the SCF gradient, so it differentiates exactly the energy the SCF converged.

<!-- excerpt: ferric-scf/src/zvector_ks.rs::relaxation_gradient_closed -->
```rust
let rhs = -4.0 * cv.t().dot(v_ao).dot(&co);
```

| Symbol | Code |
|---|---|
| $-4V_{vo}$ | `rhs` |
| $V$ | `v_ao` |
| $\mathbf C_v, \mathbf C_o$ | `cv`, `co` |

After the solve, the contraction is three lines of the same function:

<!-- excerpt: ferric-scf/src/zvector_ks.rs::relaxation_gradient_closed -->
```rust
let gp = g_at(1.0)?;
let gm = g_at(-1.0)?;
0.25 * (&gp - &gm) / (2.0 * t)
```

| Code | Equation |
|---|---|
| `g_at(±1.0)` | $g\big(D(\pm t), W \pm t\dot W\big)$ from `ks_gradient_closed_for_density` |
| `0.25 * (&gp - &gm) / (2.0 * t)` | $\tfrac14$ times the central difference of (@eq:ks-zvector-contraction) |

> **Verified equation @eq:ks-zvector-1** · the Z-vector relaxation term
>
> For RKS, the caller's fixed-orbital part plus $\sum Z_{ai}\,\partial F_{ai}/\partial x$,
> with $HZ = -4V_{vo}$ and $\partial F_{ai}/\partial x$ taken along the explicit
> fixed path, equals a Richardson difference of $Q$ with the SCF re-solved, on
> a model with $x$-dependent $S$, $h$, factorized integrals and an LDA-type XC
> kernel. At $Q = E_{\rm SCF}$ the right-hand side vanishes and $Z = 0$.
>
> | | |
> |---|---|
> | Proof | `scripts/ks_zvector_sympy.py`, claims Z0 and Z1 |
> | Negative control | the runner changes $-4V_{vo}$ to $-2V_{vo}$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/zvector_ks.rs::relaxation_gradient_closed` |
> | Code test | `mbd_exact_gradient_matches_fd_of_full_scf_pipeline` in `crates/ferric-rpa/tests/mbd_scf_gradient.rs` |
>
> <!-- verified: id=ks.zvector; script=scripts/ks_zvector_sympy.py; claim=Z1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/zvector_ks.rs::relaxation_gradient_closed; rust_test=ferric-rpa/tests/mbd_scf_gradient.rs::mbd_exact_gradient_matches_fd_of_full_scf_pipeline; registry=ks-zvector -->

The limit in the box's last sentence is the exactness anchor: with
$Q = E_{\mathrm{SCF}}$, $V_{vo} = F_{vo} = 0$ at convergence, so $Z = 0$ and
the caller's part alone is the SCF gradient.

> **Verified equation @eq:ks-zvector-contraction** · the contraction by a central difference
>
> $\tfrac14[g(+t) - g(-t)]/(2t)$ at the rotated projector and $W + t\dot W$
> equals $\sum Z_{ai}\,\partial F_{ai}/\partial x$; halving $t$ divides the
> error by 4, with and without the XC term.
>
> | | |
> |---|---|
> | Proof | `scripts/ks_zvector_sympy.py`, claim Z2 |
> | Negative control | the runner changes the factor $\tfrac14$ to $\tfrac12$, and drops $D\,\delta F\,D$ from $\dot W$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/zvector_ks.rs::relaxation_gradient_closed` |
>
> <!-- verified: id=ks.zvector.contraction; script=scripts/ks_zvector_sympy.py; claim=Z2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/zvector_ks.rs::relaxation_gradient_closed; rust_test=ferric-rpa/tests/mbd_scf_gradient.rs::mbd_exact_gradient_matches_fd_of_full_scf_pipeline; registry=ks-zvector -->

## Open shells {#ks-zvector-open-shells}

The occupation factor changes with the reference.

### UKS {#ks-zvector-uks}

UKS has unit occupations,
so a rotation in spin $\sigma$ changes $D_\sigma$ by
$\mathbf C_{\sigma v}x^\sigma\mathbf C_{\sigma o}^{\mathsf T} + \text{h.c.}$ and
$dE = 2\sum_\sigma\kappa^\sigma\cdot F^\sigma_{vo}$. The right-hand side is
$-2V^\sigma_{vo}$ per spin and the contraction factor is $\tfrac12$. The two
spins couple through $\delta J$ of the total density change; $\delta K$ and
$f_{xc}$ are spin-resolved. For $\alpha = \beta$ each spin block is half the
closed-shell $Z$ and the relaxation is the RKS one.

In full, with $D_\sigma = \mathbf C_{\sigma o}\mathbf C_{\sigma o}^{\mathsf T}$ and
$Q$ a function of $D_\alpha + D_\beta$:

$$ (Hx)^\sigma = F^\sigma_{vv}x^\sigma - x^\sigma F^\sigma_{oo} + \mathbf C_{\sigma v}^{\mathsf T}\,\delta F_\sigma[\delta D_\alpha, \delta D_\beta]\,\mathbf C_{\sigma o}, \qquad HZ^\sigma = -2V^\sigma_{vo}, \label{eq:ks-zvector-uks} $$

$$ \delta F_\sigma = \delta J[\delta D_\alpha + \delta D_\beta] - \big(c_{\mathrm{sr}}\delta K_{\mathrm{sr}} + c_{\mathrm{lr}}\delta K_{\mathrm{lr}}\big)[\delta D_\sigma] + \delta V^\sigma_{xc} . $$

The exchange term carries no $\tfrac12$ here: the closed-shell $\tfrac12$
came from $\delta D_\sigma = \tfrac12\delta D$, and each spin now carries its
own density. With unit occupations the fixed path gives
$\delta D^{\mathrm{fix}}_\sigma = -D_\sigma S^xD_\sigma$, and the same
cyclic-trace argument gives

$$ W = \sum_\sigma D_\sigma F_\sigma D_\sigma, \qquad \dot W = \sum_\sigma\big(\delta D_\sigma F_\sigma D_\sigma + D_\sigma F_\sigma\,\delta D_\sigma + D_\sigma\,\delta F_\sigma\,D_\sigma\big) . $$

The contraction is $\tfrac12\,d/dt$ of
`ferric-scf/src/ks_gradient.rs::ks_gradient_uks_for_density` at the rotated
projectors of each spin, built as in the closed shell with occupation 1.

### ROKS {#ks-zvector-roks}

ROKS has one set of orbitals split into closed, open and virtual blocks.
Three rotation blocks change the densities: $\kappa_{vc}$ moves both spins,
$\kappa_{vo}$ only $\alpha$, $\kappa_{oc}$ only $\beta$. Since $\kappa_{vc}$
moves both spins of $D_{\mathrm{total}}$, its block of the right-hand side
carries the closed-shell factor 4 and the other two carry 2. The fixed path
re-orthonormalizes closed and open orbitals as one set, which gives the
caller's part a closed–open cross term,
$\delta D^{\mathrm{fix}}_\beta = -P_cS^xP_c - \tfrac12(P_oS^xP_c + P_cS^xP_o)$.
That cross term is part of the derivative because $V_{co} \ne 0$.

In full: one orbital set $\mathbf C = (\mathbf C_c|\mathbf C_o|\mathbf C_v)$,
projectors $P_x = \mathbf C_x\mathbf C_x^{\mathsf T}$, and
$D_\alpha = P_c + P_o$, $D_\beta = P_c$. The energy changes as

$$ dE = 2\big(\kappa_{vc}\cdot g_{vc} + \kappa_{vo}\cdot g_{vo} + \kappa_{oc}\cdot g_{oc}\big), \qquad g_{vc} = (F_\alpha + F_\beta)_{vc}, \quad g_{vo} = F_{\alpha,vo}, \quad g_{oc} = F_{\beta,oc}, $$

with $F_\alpha$, $F_\beta$ the MO spin Fock matrices. The Hessian is written
with the stationarity conditions inserted so that it comes out symmetric. With
$F^+ = F_\alpha + F_\beta$ and $G_{vc} = \tfrac12(F_\beta - F_\alpha)_{vc}$:

$$ \begin{aligned}
(Hx)_{vc} &= F^+_{vv}x_{vc} - x_{vc}F^+_{cc} + F_{\beta,vo}x_{oc} - x_{vo}F_{\alpha,oc} + \mathbf C_v^{\mathsf T}(\delta F_\alpha + \delta F_\beta)\mathbf C_c,\\
(Hx)_{vo} &= F_{\alpha,vv}x_{vo} - x_{vo}F_{\alpha,oo} + G_{vc}x_{oc}^{\mathsf T} - x_{vc}F_{\alpha,oc}^{\mathsf T} + \mathbf C_v^{\mathsf T}\delta F_\alpha\mathbf C_o,\\
(Hx)_{oc} &= F_{\beta,oo}x_{oc} - x_{oc}F_{\beta,cc} + F_{\beta,vo}^{\mathsf T}x_{vc} + x_{vo}^{\mathsf T}G_{vc} + \mathbf C_o^{\mathsf T}\delta F_\beta\mathbf C_c,
\end{aligned} \label{eq:ks-zvector-roks} $$

where $\delta F_\sigma$ is the response spin Fock matrix of the trial densities

$$ \delta D_\alpha = \mathbf C_vx_{vc}\mathbf C_c^{\mathsf T} + \mathbf C_vx_{vo}\mathbf C_o^{\mathsf T} + \text{h.c.}, \qquad \delta D_\beta = \mathbf C_vx_{vc}\mathbf C_c^{\mathsf T} + \mathbf C_ox_{oc}\mathbf C_c^{\mathsf T} + \text{h.c.} $$

(`ferric-scf/src/zvector_ks.rs::RoksBlocks`, its methods `densities` and
`product`). The fixed path gives
$\delta D^{\mathrm{fix}}_\alpha = -D_\alpha S^xD_\alpha$ and the
$\delta D^{\mathrm{fix}}_\beta$ above, and for the energy the same path gives

$$ W = D_\alpha F_\alpha D_\alpha + P_cF_\beta P_c + \tfrac12\big(P_cF_\beta P_o + P_oF_\beta P_c\big) . \label{eq:ks-zvector-roks-w} $$

The cross term vanishes at convergence, since
$P_cF_\beta P_o = \mathbf C_cF_{\beta,co}\mathbf C_o^{\mathsf T}$ and
$F_{\beta,oc} = 0$, but its derivative does not. So $\dot W$ differentiates
every term, with $\delta P_c = \delta D_\beta$ and
$\delta P_o = \delta D_\alpha - \delta D_\beta$
(`ferric-scf/src/zvector_ks.rs::roks_energy_weighted_density_derivative`).

The contraction is $\tfrac12[g(+t) - g(-t)]/(2t)$ of
`ferric-scf/src/ks_gradient.rs::ks_gradient_roks_for_density` at the
orbitals $\mathbf C\,(\mathbf 1 - t\kappa/2)^{-1}(\mathbf 1 + t\kappa/2)$, with
$\kappa$ the antisymmetric generator of the three $Z$ blocks. This Cayley
rotation (`ferric-core/src/orbital_rotation.rs::cayley_rotation`) is exactly orthogonal,
equals $\mathbf 1 + t\kappa + O(t^2)$, and its inverse is its value at $-t$.

> **Verified equation {#eq:ks-zvector-open-shell}** · the UKS and ROKS blocks of (@eq:ks-zvector-uks), (@eq:ks-zvector-roks) and (@eq:ks-zvector-roks-w)
>
> UKS with $HZ^\sigma = -2V^\sigma_{vo}$ and the factor $\tfrac12$, and ROKS
> with $HZ = -(4V_{vc}, 2V_{vo}, 2V_{oc})$, the three-block product and the
> closed-open cross term of the fixed path, each against a Richardson
> difference of $Q$ with the SCF re-solved; $\alpha = \beta$ reproduces RKS.
>
> | | |
> |---|---|
> | Proof | `scripts/ks_zvector_sympy.py`, claims Z3 and Z4 |
> | Negative control | the runner changes the UKS $-2V_{vo}$ to $-4V_{vo}$, the ROKS $4V_{vc}$ to $2V_{vc}$, and drops the cross term of $\dot W$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/zvector_ks.rs::{relaxation_gradient_unrestricted,relaxation_gradient_roks}` |
> | Code test | `roks_path_on_a_closed_shell_reproduces_the_closed_shell_gradient` in `crates/ferric-rpa/tests/mbd_scf_gradient_roks.rs` |
>
> <!-- verified: id=ks.zvector.open-shell; script=scripts/ks_zvector_sympy.py; claim=Z4; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/zvector_ks.rs::{relaxation_gradient_unrestricted,relaxation_gradient_roks}; rust_test=ferric-rpa/tests/mbd_scf_gradient_roks.rs::roks_path_on_a_closed_shell_reproduces_the_closed_shell_gradient; registry=ks-zvector -->

## The solver {#ks-zvector-solver}

Preconditioned conjugate gradient with the orbital-energy gap as
preconditioner, started from $\mathrm{rhs}/\mathrm{gap}$, converged when
$\max|r| \le 10^{-10}\max|\mathrm{rhs}|$
(`ferric-scf/src/zvector_ks.rs::CG_REL_TOL`), with an error after 200
iterations (`ferric-scf/src/zvector_ks.rs::CG_MAX_ITER`). The gap is
$F_{aa} - F_{ii}$ per spin for RKS and UKS. For ROKS it is the diagonal of
each block: $F^+_{vv} - F^+_{cc}$ for $vc$, $F_{\alpha,vv} - F_{\alpha,oo}$ for
$vo$ and $F_{\beta,oo} - F_{\beta,cc}$ for $oc$. A non-positive gap is
refused: the reference is then not an aufbau minimum.

Each step tests the curvature along the search direction $p$ against the
preconditioner metric $M$ (`ferric-scf/src/zvector_ks.rs::pcg_curvature_ok`).
A step with $p\cdot Hp > 10^{-12}\,p\cdot Mp$ proceeds. A step with
$p\cdot Hp \le 10^{-12}\,p\cdot Mp$ is accepted as the rounding floor of the
Hessian product if $\max|r| \le 10^{-8}\max|\mathrm{rhs}|$
(`ferric-scf/src/zvector_ks.rs::CG_FLOOR_TOL`); the result then reports
`stopped_at_floor` and carries a relative error of order
$\max|r|/\max|\mathrm{rhs}|$. Otherwise it is an error: negative curvature
means $H$ is indefinite and the SCF is not a minimum, zero curvature means
PCG stalled. The floor case was measured on UKS OH / STO-3G PBE, where
$p\cdot Hp = -8.4\times10^{-19}$ against $p\cdot Mp = 1.1\times10^{-16}$.

The Hessian product uses exact four-center $J$ and $K$ even when the SCF
fitted them, with the XC kernel $f_{xc}$ for LDA, GGA, hybrid,
range-separated hybrid and τ-only meta-GGA functionals. The contraction
(@eq:ks-zvector-contraction) uses the SCF's own route (RI-J, fitted or COSX exchange). The
response operator is linear, so it is applied to $\delta D/\max|\delta D|$
and rescaled: the $J/K$ builders screen against an absolute threshold, and
the trial densities are small.

| Reference | Rotations | Right-hand side | Contraction factor |
|---|---|---|---|
| RKS | $vo$ | $-4V_{vo}$ | $\tfrac14$ |
| UKS | $vo$ per spin, coupled through $\delta J$ of the total density | $-2V_{vo}$ per spin | $\tfrac12$ |
| ROKS | $vc$, $vo$, $oc$ | $-(4V_{vc}, 2V_{vo}, 2V_{oc})$ | $\tfrac12$ |

## The axis-rotation null mode {#ks-zvector-null-mode}

Take the OH radical. Three electrons sit in its two π orbitals, so one spin
fills $\pi_x$ and leaves $\pi_y$ empty. Any other direction around the axis
would do as well, and the energy is the same for all of them. The
Kohn–Sham state is one point on a circle of equal-energy states. Moving
along the circle is an occupied–virtual rotation, and it costs nothing, so
the orbital Hessian has a zero eigenvalue. The equation $HZ = b$ then has
either no solution or infinitely many. This section shows that the
relaxation term is still well defined, and why the solver may drop the
mode.

### The mode {#ks-zvector-null-mode-generator}

Let $\mathbf n$ be the axis and $\Lambda = (\mathbf n\times\mathbf r)\cdot\nabla$ the
generator of a rotation of the electrons about it, with $\mathbf r$ measured
from a nucleus on the axis. Every nucleus lies on the axis, so $\Lambda$ maps
each AO shell onto itself:

$$ \Lambda\chi_\mu = \sum_\nu G_{\mu\nu}\chi_\nu . $$

`ferric-scf/src/zvector_ks.rs::axis_rotation_generator` fits each shell block of
$G$ to AO values and gradients on a sphere, and refuses a fit residual above
$10^{-10}$. A rotated orbital $\Lambda\psi_i = \sum_\mu C_{\mu i}\Lambda\chi_\mu$
has the coefficients $\delta\mathbf C = G^{\mathsf T}\mathbf C$. Write them in the
MO basis, $\delta\mathbf C = \mathbf C\kappa$, and multiply by
$\mathbf C^{\mathsf T}S$:

$$ \kappa = \mathbf C^{\mathsf T}SG^{\mathsf T}\mathbf C . $$

$\Lambda$ is anti-Hermitian, $\langle\Lambda\chi_\mu|\chi_\nu\rangle = -\langle\chi_\mu|\Lambda\chi_\nu\rangle$,
which reads $GS = -SG^{\mathsf T}$. So $\kappa$ is antisymmetric, as a rotation
must be. Its density-changing blocks, stacked and normalized, are the mode

$$ u_{pq} \propto \big(\mathbf C_p^{\mathsf T}SG^{\mathsf T}\mathbf C_q\big), \qquad pq = vo \text{ per spin (UKS)}, \quad vc,\ vo,\ oc \text{ (ROKS)} . \label{eq:ks-zvector-null-mode} $$

It is absent when every occupied π orbital has its partner occupied, or in a
Σ state: the rotation then mixes occupied orbitals only.
`ferric-scf/src/zvector_ks.rs::axis_rotation_mode` returns none if
$\max|u|$ before normalization is below $10^{-8}$.

### Three zeros {#ks-zvector-null-mode-zeros}

**$Hu = 0$.** Rotate the converged orbitals by an angle $\theta$. The energy
functional is invariant, so the rotated orbitals are converged too:
$F_{ai}(\theta) = 0$ for every $\theta$. Differentiate at $\theta = 0$. The
occupied–occupied and virtual–virtual parts of $\kappa$ mix elements of
$F_{ai}$ among themselves, and those are zero. What is left is the
occupied–virtual part, $(Hu)_{ai} = 0$.

**$b\cdot u = 0$.** The right-hand side is $b = -cV_{vo}$, and
$c\,\kappa\cdot V_{vo}$ is the change of $Q$ under $\kappa$. A property that is
invariant under the rotation, such as the MBD energy, does not change. So
$b$ is orthogonal to $u$, and $HZ = b$ has solutions $Z_\perp + \beta u$ with
any $\beta$.

**$u\cdot\partial_xF = 0$.** By $F_{ai} = c^{-1}\partial E/\partial\kappa_{ai}$, this
product is $c^{-1}\,\partial_\theta\partial_xE$, the change of a force
component of the SCF energy when the electrons turn about the axis. For a
displacement $x$ along the axis the molecule stays linear, $E$ does not
depend on $\theta$ at any $x$, and the derivative vanishes. For a displacement
perpendicular to the axis, turning the electrons by $\theta$ is the same as
turning the displacement by $-\theta$. The force along
$(\cos\theta, -\sin\theta)$ is $g_x\cos\theta - g_y\sin\theta$, so the derivative is
$-g_y$, the other perpendicular force. A state with real π orbitals keeps
the two mirror planes through the axis, one containing the occupied orbital
and one perpendicular to it. They make both perpendicular forces zero.

With the three zeros the relaxation term does not depend on $\beta$:

$$ (Z_\perp + \beta u)\cdot\partial_xF = Z_\perp\cdot\partial_xF . $$

The same holds on the other side of the argument. The orbital response
$H\kappa^x = -\partial_xF$ is fixed only up to a multiple of $u$, a turn of the
state about the axis, and $Q$ does not see it. The solver takes $\beta = 0$.

### The projected solve {#ks-zvector-null-mode-projected}

With $P = \mathbf 1 - uu^{\mathsf T}$ the solver treats

$$ PHP\,Z = Pb, \qquad PZ = Z . $$

`ferric-scf/src/zvector_ks.rs::project_out` acts on the right-hand side, on
every Hessian product and on every preconditioned residual. All conjugate
gradient vectors then stay in the range of $P$, where $PHP$ is positive
definite if $u$ is the only null mode, and the effective preconditioner
$PM^{-1}P$ is symmetric.

<!-- excerpt: ferric-scf/src/zvector_ks.rs::project_out -->
```rust
let d = inner_blocks(u, x); // u . x
for (xk, uk) in x.iter_mut().zip(u) {
    xk.scaled_add(-d, uk); // x - (u . x) u
}
```

### When the symmetry is only approximate {#ks-zvector-null-mode-approximate}

The XC grid is not invariant under a rotation, so the computed energy has a
slightly uneven circle. What does the projection then cost? Split the space
into $u$ and its complement:

$$ H = \begin{pmatrix}\lambda & w^{\mathsf T}\\ w & A\end{pmatrix}, \qquad b = \begin{pmatrix}\beta_u\\ b_\perp\end{pmatrix}, \qquad \partial_xF = \begin{pmatrix}\varphi\\ f_\perp\end{pmatrix} . $$

The projected solve gives $b_\perp\cdot A^{-1}f_\perp$. Eliminate the
complement from the full equation, and the difference is one term with the
Schur complement of $A$ in the denominator:

$$ b\cdot H^{-1}\partial_xF - b_\perp\cdot A^{-1}f_\perp = \frac{\big(\beta_u - w\cdot A^{-1}b_\perp\big)\big(\varphi - w\cdot A^{-1}f_\perp\big)}{\lambda - w\cdot A^{-1}w} . \label{eq:ks-zvector-null-schur} $$

Let the breaking be of size $\eta$. The three zeros make $\lambda$, $w$,
$\beta_u$ and $\varphi$ all of order $\eta$. The numerator is of order
$\eta^2$ and the denominator of order $\eta$, so the dropped term is of order
$\eta$ whatever the sign of $\lambda$. The full solve would keep a ratio of two
grid errors and, for $\lambda < 0$, conjugate gradient would stop with the
curvature error.

(@eq:ks-zvector-null-schur) also shows when projection would be wrong. If the
property is not invariant, $\beta_u$ is of order one and the dropped term
grows as $\varphi/\lambda$, a ratio of two grid errors.
`ferric-scf/src/zvector_ks.rs::accept_null_mode` therefore makes two tests:

| Test | Constant | Outcome |
|---|---|---|
| $\lvert u\cdot Hu/u\cdot Mu\rvert < 0.05$, $M$ the gap preconditioner | `ferric-scf/src/zvector_ks.rs::NULL_RAYLEIGH_TOL` | else $u$ is an ordinary direction and nothing is projected |
| $\lvert b\cdot u\rvert/\lVert b\rVert \le 10^{-3}$ | `ferric-scf/src/zvector_ks.rs::NULL_RHS_TOL` | else an error: the derivative is not determined by the Z-vector equation |

The diagnostics are returned as
`ferric-scf/src/zvector_ks.rs::NullModeDiagnostics`. The open-shell solvers
do this. The closed-shell solve has no such projection, so a closed-shell
reference with a near-null mode ends in the curvature error.

> **Verified equations @eq:ks-zvector-null-mode and @eq:ks-zvector-null-schur** · the null mode and its projection
>
> A model of σ functions and $(x, y)$ π pairs with exactly invariant
> integrals and one π electron, UKS and ROKS: $Hu = 0$, $b\cdot u = 0$, and
> $u\cdot\partial_xF = 0$ for the stretch and both bends. The caller's part plus
> the projected relaxation equals a Richardson difference of $Q$ with the SCF
> re-solved. (@eq:ks-zvector-null-schur) and its order in $\eta$ hold in
> symbols, and a symmetry-breaking term in the ROKS model shows the linear
> error. A property that is not invariant exceeds the overlap bar.
>
> | | |
> |---|---|
> | Proof | `scripts/ks_zvector_sympy.py`, claim Z5 |
> | Negative control | the runner builds the mode without the overlap matrix, and flips the sign of the Schur term |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/zvector_ks.rs::{axis_rotation_mode,accept_null_mode,project_out,solve_relaxation}` |
> | Code test | `projected_z_has_no_null_mode_component` in `crates/ferric-scf/src/zvector_ks.rs` |
>
> <!-- verified: id=ks.zvector.null-mode; script=scripts/ks_zvector_sympy.py; claim=Z5; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/zvector_ks.rs::{axis_rotation_mode,accept_null_mode,project_out,solve_relaxation}; rust_test=ferric-scf/src/zvector_ks.rs::projected_z_has_no_null_mode_component; registry=ks-zvector-null-mode -->

The proof covers the algebra. It does not cover the value $0.05$, which rests
on the measurements of section @sec:ks-zvector-proven, or the fitted $G$ of a real basis, which the
code checks by its own residual.

## Refused inputs {#ks-zvector-refused-inputs}

Each refusal returns a reason rather than an approximate answer
(`unsupported_reason`, `unsupported_reason_unrestricted`,
`unsupported_reason_roks`):

| Input | Why |
|---|---|
| HF reference (no functional) | the module is KS only |
| VV10 | no VV10 kernel in the Hessian |
| an `xc_omega` override | not threaded into the Hessian |
| COSMO, PCM, polarizable embedding, cDFT | their response is not in $H$ |
| fractional occupation, smearing | the density is not a projector |
| an unconverged SCF | $F_{ai} \ne 0$, so the term is not a derivative |
| MOM spin densities (UKS) | not the aufbau projectors of the MOs |

## Numerical anchors {#ks-zvector-numerical-anchors}

From `site/src/reference/validation.md` (the MBD@rsSCS gradient rows and the
meta-GGA response row). Each compares the exact gradient with a central
finite difference ($h = 10^{-3}$ unless stated) of the full SCF + MBD
pipeline.

| Reference | Systems | Exact gradient vs FD (Ha/Bohr) | Tests |
|---|---|---|---|
| RKS | H2O / STO-3G PBE; H2O / 6-31G (PBE, PBE0, HSE06, PBE + RI-J); NH3 / 6-31G | $8.0\times10^{-10}$; $\le 3.5\times10^{-9}$; $2.0\times10^{-10}$ | `crates/ferric-rpa/tests/mbd_scf_gradient.rs` |
| UKS | NH2, OH, O2 / 6-31G (PBE, PBE0, HSE06) | $\le 1.9\times10^{-9}$ (exact $J/K$) | `crates/ferric-rpa/tests/mbd_scf_gradient_uks.rs` |
| ROKS | HCO, NH2, CH2, O2 / 6-31G | $\le 2.1\times10^{-11}$ (PBE, PBE0) | `crates/ferric-rpa/tests/mbd_scf_gradient_roks.rs` |
| τ-only meta-GGA (r2SCAN) | water, NH2, HCO, CH2 / STO-3G | $8.0\times10^{-10}$ RKS, $1.1\times10^{-11}$ UKS, $2.0\times10^{-11}$ ROKS | the same three |

The relaxation term alone (of size $10^{-6}$ to $10^{-5}$ Ha/Bohr on these
systems) agrees with the difference of the relaxed and unrelaxed finite
differences to $\le 3.5\times10^{-9}$ (RKS). The relaxation is two to
three orders of magnitude larger than that agreement, so the tests resolve
it. Run through the UKS or ROKS path, a closed shell reproduces
the RKS gradient to $3.0\times10^{-14}$ and $2.7\times10^{-14}$.

### What is proven and what is not {#ks-zvector-proven}

`scripts/ks_zvector_sympy.py` holds six claims:

| Claim | What it checks |
|---|---|
| Z0 | the occupation factors in symbols, and the anchor $Q = E_{\mathrm{SCF}}$: $V_{vo} = F_{vo} = 0$ gives $Z = 0$, and the caller's part alone equals the finite difference of the energy |
| Z1 | the RKS relaxation with $\partial_xF_{ai}$ taken along the explicit fixed path, plus the caller's part, against a Richardson difference of $Q$ with the SCF re-solved, with and without an XC kernel |
| Z2 | the coded central-difference contraction against the same $\sum Z\cdot\partial_xF$, and its $O(t^2)$ error, with and without XC |
| Z3 | the UKS solve and contraction against the finite difference, and the $\alpha = \beta$ limit |
| Z4 | the ROKS three-block solve, the symmetry of the transcribed product, and the contraction against the finite difference, with the closed-open cross term of the fixed path as a negative control |
| Z5 | the axis-rotation null mode of section @sec:ks-zvector-null-mode: the three zeros, the projected solve for UKS and ROKS, and the first-order error under broken symmetry |

The null-mode threshold rests on measurements recorded in the code
(`ferric-scf/src/zvector_ks.rs::NULL_RAYLEIGH_TOL`). On OH, CH and NO at
STO-3G, 6-31G and cc-pVDZ the axis-rotation mode has gap-metric Rayleigh
quotients from $+9.9\times10^{-3}$ to $-7.7\times10^{-5}$ ($9.9\times10^{-3}$
for OH UKS-PBE / STO-3G on the default (75,110) grid, $-7.7\times10^{-5}$ on
(75,302), $-3.5\times10^{-3}$ for OH / cc-pVDZ). The rest of the spectrum is
at least $0.57$ in magnitude on every minimum; the smallest other value
measured is $0.127$, the negative second mode of the CH UKS saddle. The
threshold $0.05$ sits 5 times above the first and 2.5 times below the
second. The softest eigenvector is the axis rotation to $|\cos| \ge 0.99999$.
The grid lifts the exact continuum zero only through its anisotropy, so the
sign of the quotient is grid noise. Claim Z5 proves the projection on a
model. On real molecules it is tested by the `degenerate_somo_investigation`
module of `crates/ferric-scf/src/zvector_ks.rs`:
`axis_mode_is_the_softest_hessian_direction`,
`projected_z_has_no_null_mode_component` and
`non_axisymmetric_property_is_refused`; the measurement itself is the
ignored test `measure_open_shell_hessian_null_mode`.

## Sources {#ks-zvector-sources}

| Source | What it gives |
|---|---|
| `scripts/ks_zvector_sympy.py`, claims Z0 to Z5 | the proofs |
| module documentation of `crates/ferric-scf/src/zvector_ks.rs` | the scope and refusals |
| section @sec:lagrangian-zvector | the Lagrangian argument |

**Known limits (2026-11-15).** One production caller (MBD@rsSCS). HF references, VV10, solvation, embedding and
cDFT are refused.
