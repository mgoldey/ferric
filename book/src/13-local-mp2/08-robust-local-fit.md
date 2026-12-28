# A local fit without steps {#lmp2-robust-local-fit}

<!-- status: edit; registry: local-mp2 -->

*Notation follows section @sec:integral-direct: $V_{PQ} = (P|Q)$ is the metric,
$B_i$ the integrals $(P|ia)$ of occupied orbital $i$ with one column per virtual,
and $V^{-1}B_i$ the coefficients of the global fit.*

The integral-direct path (section @sec:integral-direct) fits each occupied orbital in the
functions near it. The simplest local fit takes the functions within a radius of either
orbital of a pair. When the atoms move and one of them crosses the radius, its functions
enter or leave at once, and the energy steps. This section calls it the sharp fit and derives one in
which the functions fade.

The plan is: the fit with a penalty, the robust integrals and their error, the
product the code needs, the comparison with the sharp fit, how smooth the
energy is, the limits, fitting functions that are nearly dependent, and what
changes for the screens and for dRPA.

The code is `ferric-mp2/src/robust_fit.rs`. The window runs from `aux_radius` to 1.3
times it (`FitWindow::around`). It has no key of its own, and it stays open where
`switch_ratio = 1` makes the other cutoffs sharp.

| Symbol | Meaning |
|---|---|
| $r_1 < r_2$ | the ends of the window, measured from the centre of an occupied orbital |
| $r_{iA}$ | the distance from the centre of $i$ to atom $A$ |
| $s$ | $x^3(10 - 15x + 6x^2)$ of $x = (r_{iA} - r_1)/(r_2 - r_1)$, clamped to $[0,1]$ |
| $u = s^2$ | the penalty weight: 0 up to $r_1$, 1 from $r_2$ on |
| $D_i$, $I_i$ | the functions with $u < 1$ and those with $u = 0$, for orbital $i$ |
| $V_0$ | $V$ without the elements between different shells |

## The fit with a penalty {#lmp2-robust-local-fit-equations}

Each occupied orbital has one fit, whatever its partner. For the density
$\rho = \phi_i\phi_a$ with integrals $b$, minimize the self-interaction of the error plus a
penalty on the functions in the window:

$$ \mathcal L(c) = \Big(\rho - \sum_P c_P\chi_P \Big| \rho - \sum_P c_P\chi_P\Big) + c^{\mathsf T}\Phi_i c, \qquad \Phi_i = \frac{u}{1-u}\,V_0 . \label{eq:lmp2-rlf-goal} $$

$u$ is the same for all functions of an atom, so $\Phi_i$ is symmetric and
positive semidefinite. Up to $r_1$ there is no penalty. Towards $r_2$ it grows without
bound and drives the coefficient to zero.

Expand the first term to $(\rho|\rho) - 2c^{\mathsf T}b + c^{\mathsf T}Vc$ and set the
derivative to zero: $(V + \Phi_i)\,c = b$. The penalty is infinite at $u = 1$, so the
code cannot solve this form. Substitute $c = \gamma y$ with the diagonal
$\gamma = \sqrt{1-u}$ and multiply by $\gamma$ from the left. Since $u$ is constant on
each block of $V_0$, $\gamma\Phi_i\gamma = u V_0$, and with all virtuals side by side

$$ c_i = \gamma\,\big(\gamma V\gamma + u V_0\big)^{-1}\gamma\,B_i . \label{eq:lmp2-rlf-scaled} $$

Every element is finite for $0 \le u \le 1$. Check the end: at $u = 1$ the row reads
$V_0 y = 0$, so the function has the coefficient zero, and leaving it out of the
matrix changes nothing. The matrix covers $D_i$ only.

> **Verified equation @eq:lmp2-rlf-scaled** · the scaled equations
>
> In symbols for one whole function and one with the penalty: the solution of the scaled equations is the stationary point of (@eq:lmp2-rlf-goal), and the coefficient is 0 at $u = 1$.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `penalty` |
> | Negative control | the runner drops the factor $u$ of the penalty matrix |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit.rs::FitFrame` |
> | Code test | `the_integrals_are_the_robust_ones` in `crates/ferric-mp2/src/robust_fit.rs` |
>
> <!-- verified: id=lmp2.robust-local-fit.penalty; script=scripts/lmp2_robust_local_fit_sympy.py; claim=penalty; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit.rs::FitFrame; registry=local-mp2 -->

Why whole shell blocks in $V_0$? A diagonal element $(P|P)$ of a cartesian $d$
function depends on the direction of the axes, and so would a penalty made
from it. The block of a shell turns with the shell. For spherical functions the
block is a multiple of the unit matrix, and the two choices agree.

> **Verified equation @eq:lmp2-rlf-goal** · the penalty does not depend on the axes
>
> A general mixing of the three functions of a shell leaves $J$ unchanged with $V_0$ made of whole shell blocks. With the plain diagonal of $V$ it changes $J$.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `rotation` |
> | Negative control | the runner replaces the shell blocks by the diagonal |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit.rs::FitFrame` |
>
> <!-- verified: id=lmp2.robust-local-fit.rotation; script=scripts/lmp2_robust_local_fit_sympy.py; claim=rotation; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit.rs::FitFrame; registry=local-mp2 -->

## The robust integrals {#lmp2-robust-local-fit-robust}

Orbitals $i$ and $j$ now have different fits, so $c_i^{\mathsf T}Vc_j$ is no longer the
best use of the coefficients. Take Dunlap's form (section
@sec:robust-fit-robust-form) with the metric of the operator that $J$ uses:

$$ J_{ij} = c_i^{\mathsf T}B_j + B_i^{\mathsf T}c_j - c_i^{\mathsf T}Vc_j . \label{eq:lmp2-rlf-robust} $$

Write $\delta_i = V^{-1}B_i - c_i$ for the distance from the global fit. Substitute
$c_i = V^{-1}B_i - \delta_i$ in all three terms. The terms without $\delta$ add up to
$B_i^{\mathsf T}V^{-1}B_j$. Those with one $\delta$ cancel: $\delta_i^{\mathsf T}B_j$
appears with $-1$ from the first term and $+1$ from the last. One term is left:

$$ B_i^{\mathsf T}V^{-1}B_j - J_{ij} = \delta_i^{\mathsf T}V\delta_j . \label{eq:lmp2-rlf-error} $$

The error is a product of two fit errors. It holds for any coefficients, so an error of
the linear solver also enters twice. Without the robust form, $c_i^{\mathsf T}Vc_j$
differs from the global integral by $\delta_i^{\mathsf T}B_j + B_i^{\mathsf T}\delta_j$ to first order.

> **Verified equation @eq:lmp2-rlf-error** · the error is a product of two fit errors
>
> In symbols for any coefficients $c_i$ and $c_j$. In numbers, halving the errors of the coefficients divides the error of $J$ by 4.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `second-order` |
> | Negative control | the runner halves the last term of (@eq:lmp2-rlf-robust) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit.rs::partner_integrals` |
> | Code test | `the_integrals_are_the_robust_ones` in `crates/ferric-mp2/src/robust_fit.rs` |
> | On a molecule | `the_blocks_of_a_molecule_are_the_robust_fit_by_explicit_inverse` in `crates/ferric-mp2/src/lmp2_direct.rs` |
>
> <!-- verified: id=lmp2.robust-local-fit.second-order; script=scripts/lmp2_robust_local_fit_sympy.py; claim=second-order; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit.rs::partner_integrals; registry=local-mp2 -->

The energy moves by $2\langle t^\star, \delta J\rangle$ to first order in the
integrals (@eq:lmp2-map-value), so it is second order in the fit errors too. Its sign is not
fixed.

## One product for each pair {#lmp2-robust-local-fit-products}

Equation (@eq:lmp2-rlf-robust) has three products over different sets of functions. Define
the residual $R_i = B_i - Vc_i$ on all functions and collect the terms with $c_j$:

$$ J_{ij} = c_i^{\mathsf T}B_j + R_i^{\mathsf T}c_j, \qquad R_i = \begin{cases} 0 & \text{on } I_i,\\ \Phi_i c_i & \text{on } D_i\setminus I_i,\\ B_i - Vc_i & \text{elsewhere.}\end{cases} \label{eq:lmp2-rlf-panel} $$

The first two cases are the fit equations $(V+\Phi_i)c_i = B_i$, read row by row. The first
product runs over $D_i$. The second needs $D_j\setminus I_i$ only, because $R_i$ is zero on $I_i$.
Where $D_j$ covers the window of $i$, both products have rows. There $R_i = \Phi_ic_i$, so
those rows of the second product move into the first:

$$ J_{ij} = \sum_{P\in D_i} c_{P,i}^{\mathsf T}\,\big(B_j + \Phi_i c_j\big)_P + \sum_{P\in D_j\setminus D_i} R_{P,i}^{\mathsf T}\,c_{P,j} . \label{eq:lmp2-rlf-one} $$

Every function of $D_i\cup D_j$ now appears once, and the pair is a single matrix product
of that height, as in the sharp fit. Close to $r_2$ the factor $u/(1-u)$ in $\Phi_i$ is
large and $c_i$ is small in proportion to $1-u$. The rounding error is that of
$R_i^{\mathsf T}c_j$, which stays finite.

For $i = j$ insert $B_i = (V+\Phi_i)c_i$ on $D_i$: $J_{ii} = c_i^{\mathsf T}(V + 2\Phi_i)c_i$,
which is symmetric and has no negative eigenvalue.

The two orders of a pair give transposed blocks in exact arithmetic. In
floating-point numbers the choice matters at rounding, so the code has to fix one
order, $i < j$, and take the other block as its transpose.

> **Verified equation @eq:lmp2-rlf-one** · one product on the union of the domains
>
> On a metric of shells with three and with one function, with whole functions, functions in the window and functions outside it: the two forms (@eq:lmp2-rlf-panel) and (@eq:lmp2-rlf-one) give (@eq:lmp2-rlf-robust), the residual has the stated form, and $J_{ii}$ is $c_i^{\mathsf T}(V + 2\Phi_i)c_i$, which has no negative eigenvalue.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `panel` |
> | Negative control | the runner sets the residual to zero in the window too |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit.rs::partner_integrals` |
> | Code test | `the_integrals_are_the_robust_ones` in `crates/ferric-mp2/src/robust_fit.rs` |
>
> <!-- verified: id=lmp2.robust-local-fit.panel; script=scripts/lmp2_robust_local_fit_sympy.py; claim=panel; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit.rs::partner_integrals; registry=local-mp2 -->

## Compared with the sharp fit {#lmp2-robust-local-fit-own}

Let $\bar c$ be a sharp fit of $i$ in the functions within $r_1$, the set $I_i$. It is one
of the trial vectors of (@eq:lmp2-rlf-goal), and its penalty is zero. The minimum is not above it. In
terms of $\delta$ the first term of $\mathcal L$ is a constant plus $\delta^{\mathsf T}V\delta$, so for each
combination of virtuals

$$ \delta_i^{\mathsf T}V\delta_i \ \le\ \delta_i^{\mathsf T}V\delta_i + c_i^{\mathsf T}\Phi_ic_i \ \le\ \bar\delta_i^{\mathsf T}V\bar\delta_i . \label{eq:lmp2-rlf-own} $$

The inequality is one between matrices. By (@eq:lmp2-rlf-error) these matrices are the
errors of $J_{ii}$. With $r_1$ equal to the radius of the sharp fit, no fitted $(ia|ia)$ is
further from the global one than before.

For $i\ne j$ there is no such statement. The sharp fit gives both orbitals the union
of the two domains, and the robust fit gives each its own. The Schwarz inequality
bounds an element by $\sqrt{\smash[b]{(\delta_{ia}|\delta_{ia})(\delta_{jb}|\delta_{jb})}}$, the errors of
the two same-orbital elements. Whether a window is at least as exact as a sharp radius in
the energy has to be measured.

> **Verified equation @eq:lmp2-rlf-own** · the error of a same-orbital block
>
> In numbers: the difference of the two error matrices has no negative eigenvalue, and the traces differ.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `own-domain` |
> | Negative control | the runner gives the sharp fit the functions of the window as well |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit.rs::FitFrame` |
>
> <!-- verified: id=lmp2.robust-local-fit.own-domain; script=scripts/lmp2_robust_local_fit_sympy.py; claim=own-domain; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit.rs::FitFrame; registry=local-mp2 -->

## How smooth the energy is {#lmp2-robust-local-fit-smooth}

Take one shell that leaves, and eliminate the other functions of the fit. What is left is
its own metric block $\Sigma$, reduced by the others, its block $V_0$ and its reduced
integrals $y$. With $\omega = 1 - u$ the inverse of its block of $V + \Phi_i$ is

$$ \Big(\Sigma + \frac{1-\omega}{\omega}V_0\Big)^{-1} = \omega\,\big(\omega\Sigma + (1-\omega)V_0\big)^{-1}, \qquad \omega \simeq 20\,\Big(\frac{r_2 - r}{r_2 - r_1}\Big)^3 \ \text{near } r_2 . \label{eq:lmp2-rlf-fade} $$

The right side is an analytic function of $\omega$ near 0, because $V_0$ has an inverse.
So are the coefficients and the integrals. The derivatives of the energy then follow those of
$\omega$. At the outer end its first and second derivatives by the distance are zero, and the third jumps
by $120/(r_2-r_1)^3$. At the inner end $u \simeq 100\,x^6$, and five derivatives are
continuous.

The energy, the forces and the second derivatives are therefore continuous as an atom crosses
the window. The third derivative jumps at $r_2$. The amplitude cutoff of section
@sec:lmp2-smooth-cutoff has the same property.

This needs the centres of the orbitals to move smoothly. Two equally good
localizations still give two energies.

> **Verified equation @eq:lmp2-rlf-fade** · how a function leaves
>
> In symbols for one function that leaves beside one that stays, with the derivatives of $1-u$ at the outer end and the leading term of $u$ at the inner end.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `smooth` |
> | Negative control | the runner uses $u = s$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/cutoff.rs::smoothstep` |
>
> <!-- verified: id=lmp2.robust-local-fit.smooth; script=scripts/lmp2_robust_local_fit_sympy.py; claim=smooth; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/cutoff.rs::smoothstep; registry=local-mp2 -->

## The limits {#lmp2-robust-local-fit-limits}

- **Large radius.** If $r_1$ is beyond the farthest atom, $u = 0$ everywhere. Then $c_i = V^{-1}B_i$, $R_i = 0$, and
  $J_{ij} = B_i^{\mathsf T}V^{-1}B_j$: the global fit, to rounding (check `global` of the
  proof script).
- **Closed window.** For $r_2 \to r_1$ each orbital has a sharp domain of its own. This is
  not the sharp fit, which has one domain
  per pair, and the energy steps again.
- **No atom within $r_2$.** There are no functions, and the integrals are zero. The code refuses
  such a radius.

## Nearly dependent fitting functions {#lmp2-robust-local-fit-dependence}

Scale the functions so that $V_0 = 1$, and let $M = \gamma V\gamma + u$ be the matrix of
(@eq:lmp2-rlf-scaled) on $D_i$. For any vector $x$, with $\lambda$ the smallest eigenvalue of the scaled metric,
$x^{\mathsf T}M x \ge \lambda\,|\gamma x|^2 + |\sqrt u\,x|^2 = \sum_P (\lambda(1-u_P) + u_P)\,x_P^2$.
The average eigenvalue of a matrix with ones on its diagonal is 1, so $\lambda \le 1$ and each
factor is at least $\lambda$. The same steps bound $M$ from above:

$$ \lambda_{\min}(V) \ \le\ \lambda(M) \ \le\ \lambda_{\max}(V) . \label{eq:lmp2-rlf-condition} $$

The local matrix is never worse conditioned than the global metric in these units. A
Cholesky factorization that works for the global fit works here, and the code removes no function
by a rank or a pivot: such a choice would bring the steps back.

What happens when one of two nearly equal functions fades? Their joint coefficient moves to
the one that stays. For two equal functions with penalties $\Phi_1$ and $\Phi_2$ the pair
acts as one function with $1/\Phi = 1/\Phi_1 + 1/\Phi_2$, so nothing happens to $J$ while one of
them is whole. A metric that is singular among the whole functions still fails, as it does in the
global fit.

> **Verified equation @eq:lmp2-rlf-condition** · the fit matrix is no worse conditioned than the metric
>
> In numbers for 20 metrics with random penalties. A copy of a function that fades beside its original moves $J$ by rounding only.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `condition` |
> | Negative control | the runner leaves the penalty out of the fit matrix |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit.rs::FitFrame` |
>
> <!-- verified: id=lmp2.robust-local-fit.condition; script=scripts/lmp2_robust_local_fit_sympy.py; claim=condition; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit.rs::FitFrame; registry=local-mp2 -->

## What changes for the screens and for dRPA {#lmp2-robust-local-fit-uses}

**The empty-pair proof.** Section @sec:integral-direct-pair-skip leaves out pairs whose
integrals are all below the cutoff. Apply the Schwarz inequality to each shell $S$ of
the two sums of (@eq:lmp2-rlf-one):

$$ |J_{ia,jb}| \le \sum_{S\subset D_i} |c_{S,ia}|\,\big(|B_{S,jb}| + |\Phi_{i,S}|\,|c_{S,jb}|\big) + \sum_{S\subset D_j\setminus D_i} |R_{S,ia}|\,|c_{S,jb}| . \label{eq:lmp2-rlf-bound} $$

$|\Phi_{i,S}|$ is the Frobenius norm of the penalty block of the shell. It needs no eigenvalue of the metric and holds for every operator. The code takes
the largest norm over the virtuals for each factor, so a pair costs one sum over shells.

> **Verified equation @eq:lmp2-rlf-bound** · the shell-wise bound of the integrals of a pair
>
> In numbers on 40 metrics, half of them with the integrals of $j$ on functions outside the domain of $i$ only. The largest element reaches 0.72 of its bound.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_robust_local_fit_sympy.py`, check `bound` |
> | Negative control | the runner leaves out the residual |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit.rs::FitNorms` |
> | Code test | `pair_skip_is_bitwise_and_its_audit_holds_under_erfc` in `crates/ferric-mp2/src/lmp2_direct.rs` |
>
> <!-- verified: id=lmp2.robust-local-fit.bound; script=scripts/lmp2_robust_local_fit_sympy.py; claim=bound; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit.rs::FitNorms; registry=local-mp2 -->

**A positive matrix.** The global integrals form a positive semidefinite matrix over all pairs.
The robust ones are that matrix minus $\delta^{\mathsf T}V\delta$, so an eigenvalue can
be negative, but not below $-\lVert\delta^{\mathsf T}V\delta\rVert$. The local MP2 equations
do not use the sign. The ring equations of dRPA (chapter @sec:rpa) need
$(\epsilon_a - \epsilon_i)\,\delta_{ij}\delta_{ab} + 4J_{ia,jb}$ to be positive definite. That holds as long
as $4\lVert\delta^{\mathsf T}V\delta\rVert$ is below the smallest $\epsilon_a - \epsilon_i$.

## Local fit of the long range {#lmp2-robust-local-fit-long-range}

The long-range dRPA of `rs-mp2-rpa` with formulation `lr-rings` needs the factor
$b_{ia} = F\,(P|\mathrm{erf}|ia)$ of the long-range operator in the small fitting set
(`lr_aux_threshold`), with $V$ the erf metric of that set and $F$ its metric factor
($F V F^{\mathsf T} = 1$ up to the faded modes). The global fit gives
$b = F V\,V^{-1}B = FB$. The local fit replaces $V^{-1}B_i$ of each Boys-localized
occupied $i$ by the coefficients of the penalty fit of this section,

$$ c_i = g\,(g V g + u V_0)^{-1} g B_i, \qquad b_i = F V c_i, \label{eq:lmp2-rlf-lr} $$

on the shells of the small set, with the window $r_1$ to $r_2$ in Å measured from the
centre of $i$ (setting `lr_local_fit = (r_1, r_2)`; the window of the Coulomb fit keeps its
ratio 1.3). With $u = 0$ everywhere, (@eq:lmp2-rlf-lr) is $FB$: a window that holds the
whole set returns the global factor, which the test `a_window_that_holds_every_shell_is_the_global_fit` checks to 1e-9 Ha.
The occupied index is then rotated back to the canonical orbitals ($t = C_{\mathrm{can}}^{\mathsf T} S\, C_{\mathrm{loc}}$),
because the dRPA energy of the dense route is written for canonical orbital energies.
The second-order term is read from the same $b$, so the error of the fit is the same in
$\mathrm{dRPA}[\mathrm{lr}]$ and $\mathrm{dMP2}[\mathrm{lr}]$ and cancels in their difference.
The coefficients are handed on behind `ferric_mp2::local_fit_factor::OccupiedCoefficients`.

Measured (def2-SVP, frozen core, erf 0.673 Å$^{-1}$, small set 1e-2, error against the global fit of the same small set,
dRPA and $\delta$ in µEh): octane, window 4 to 7 Å, $+1.263$ and $-0.023$; window 3 to 5 Å, $+2.73$ and $+0.69$.
Butane, window 2 to 3 Å, $+25.96$ and $-3.96$. A numpy implementation on the same set
(`/home/matt/qc/results/local_rpa/rust/ref_fit.py`) agrees to 0.1 µEh. Check of the identities: `scripts/lr_local_fit_sympy.py`.

## Local response of the long range {#lmp2-robust-local-fit-response}

With the local fit the dRPA of the long range can be made local too, and without a solve. Take the
coefficients $c_j$ of the Boys-localized occupied orbitals (rows: the aux functions of the fit domain
of $j$, columns: the canonical virtuals), $F_{ij}$ the Fock matrix in them, and $d = \epsilon_a - \epsilon_i$ the
excitation energies, in $[d_{\min}, d_{\max}]$. The kernel of the response function has an
exponential sum

$$ \frac{d}{d^2+\omega^2} \approx \sum_k g_k(\omega)\, e^{-d\tau_k}, \label{eq:lmp2-rlf-kernel} $$

with times $\tau_k$ from a least-squares fit over $d$ and the frequencies of the run
(`ferric-rpa/src/time_quadrature.rs`). It starts at 12 times, is measured against the energy
the error enters (the weight of each frequency of the quadrature times the largest kernel there), and adds two
times until its largest relative error is below $3\cdot10^{-5}$ (12 times for the chains here; the whole propagator then adds at most $3\cdot10^{-10}$ Ha to the dense response of the same fit at C8 and C12, where $10^{-6}$ needed 14 to 16 times); the error is printed with the counts
(`kernel_error`). A ridge of $10^{-7}$ on the weights keeps them near 1: unregularized least squares gave
weights of $3\cdot 10^{8}$, whose cancellation cost $2\cdot 10^{-8}$ Ha. With $\mu = (\epsilon_{\text{HOMO}} + \epsilon_{\text{LUMO}})/2$ the response function at time $\tau$ is

$$ \chi(\tau) = 4\sum_i Y_iY_i^{\mathsf T}, \qquad Y_i = \sum_j O_{ij}\, c_j\, e^{-(\epsilon_a-\mu)\tau/2},
\qquad O = e^{(F-\mu)\tau/2}\circ f(R_{ij}), \label{eq:lmp2-rlf-time} $$

the occupied propagator in the localized basis (all of $F$, not only its diagonal), times a fade
$f = 1 - s\big((R-r_1)/(r_2-r_1)\big)$ of the distance of the two centres ($s$ the smoothstep of this section; `lr_propagator = [r1, r2]`, 8 to 10 Å
the measured choice). Without the fade $O O^{\mathsf T} = e^{(F-\mu)\tau}$, so $\sum_i Y_iY_i^{\mathsf T}$ is
the exponential sum of the response function exactly. $\chi(i\omega) = \sum_k g_k(\omega)\chi(\tau_k)$ holds
for every frequency from the same $\chi(\tau_k)$; then $\chi = 4\,W T W^{\mathsf T}$ with $W = FV$ of the metric
factor, and the ring and the second-order term of the same $\chi$ follow from its eigenvalues, as in the dense route. Everything is real,
$\chi(\tau)$ is positive, and a solve is nowhere needed.

$Y_i$ holds only the aux functions of the domains of the orbitals $j$ with $f > 0$. One worker makes the $N\times N$ sum
$S_k = \sum_i Y_iY_i^{\mathsf T}$ of one time (the sums of all times are never held per worker), so the bits
cannot depend on the thread count. The orbitals are ordered along the principal axis of their centres and taken in blocks of 16;
the coefficients are stored once per segment (a run of aux functions that the same orbitals are fitted on, an atom's shells) as a matrix
$[J_s,\ P_s n_{\text{vir}}]$, and $Y$ of a block of orbitals is one product $O_k[\text{block}, J_s]\,C_s$ per segment. Then one symmetric
rank-$k$ product ($R_i\times n_{\text{vir}}$ into $R_i\times R_i$, the virtual factor applied while the rows are gathered) per orbital
adds its part to $S_k$ in whole ranges of a segment. The log-determinants of the frequencies run as tiles too.
With the propagator whole the energies are those of the dense response to 1e-9 Ha; the fade adds (def2-SVP, frozen core, erf 0.673 Å$^{-1}$,
small set 1e-2, fit 4 to 7 Å, 8 to 10 Å fade, uEh, dRPA / delta, on top of the dense response of the same fit) $-0.003 / +0.001$ for octane and
$-0.011 / +0.004$ for dodecane, equal to the numpy prototype (`tau.py`) to 1e-9 Ha. Code: `ferric-rpa/src/lr_local_response.rs`.

Time of the small-set long range on one node, 6 threads (alkane chains, def2-SVP, frozen core, fit 4 to 7 Å, fade 8 to 10 Å, 12 times).
The dRPA part is the response and its log-determinants; the dense columns are the dense response of the same fit and the global
(dense) fit (Gflop of the dense column implied by its measured 230 Gflop/s). Peak RSS is of the whole test run, SCF included.

| chain | fit, local / dense, s | dRPA part, local / dense, s | sum, local / dense, s | local Gflop | local Gflop/s | dense Gflop, implied | peak RSS, GB |
|---|---|---|---|---|---|---|---|
| C16 | 0.5 / 0.7 | 0.5 / 0.4 | 1.0 / 1.1 | 34 | 67 | 92 | 0.26 |
| C24 | 1.3 / 2.5 | 1.4 / 1.6 | 2.7 / 4.1 | 118 | 84 | 370 | 0.50 |
| C32 | 2.6 / 5.8 | 2.4 / 4.6 | 5.0 / 10.4 | 254 | 106 | 1060 | 0.92 |
| C48 | 7.5 / 28.0 | 6.1 / 20.9 | 13.6 / 48.9 | 682 | 112 | 4800 | 2.5 |

The local route wins from C24 on in the sum, and from C32 in each part (measured). At C48 the dRPA part needs 6 times fewer operations at half the rate of the dense GEMMs; the
symmetric rank-$k$ products take 60 % of its time, the products that make $Y$ 35 %, the grid and the log-determinants under 5 %.

The integrals of the fits are made by the aux-major pass of the integral-direct local MP2 (`ferric-mp2/src/lmp2_direct/fit_strips.rs`): per aux atom only the
occupieds whose domain holds it are transformed, only the shell triples that have an AO shell of their supports are evaluated, and the
values go straight into the rows of the domains, so the array of all aux functions times all occupieds and virtuals is never held (it was transformed once per band of the budget,
and four fifths of it were thrown away). Two cuts are fixed: the part of an orbital on an atom below a norm of $10^{-5}$ and the shell triples whose Schwarz bound
is below $10^{-6}$, both smooth (switches of the integral-direct code); they move ring and delta of dodecane by $1\cdot10^{-9}$ and $2\cdot10^{-10}$ Ha
(`the_cuts_of_the_fit_integrals_are_below_1e_8_ha`) and of C48 by $5\cdot10^{-9}$ and $1\cdot10^{-9}$ Ha. Split of the fit (s) at C32 before and after: AO integrals 2.1 and
transform 2.6 (two bands at 3 GB), now 2.0 together; Boys 0.3, fit dressing 0.2, per-occupied solves 0.1 unchanged. At C48 after: Boys 1.2, dressing 0.6, integrals and transforms 5.4, solves 0.3.

