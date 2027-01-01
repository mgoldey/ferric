# A local form with matched subtraction {#matched-local}

<!-- status: edit; registry: rs-mp2-rpa-matched-local -->

Local MP2 drops distant pairs of orbitals because they correlate weakly. In
the formulation `lr-rings` of section @sec:two-formulations the direct long-range part of
MP2 is subtracted again, because the dRPA replaces it. For a distant pair
that part is nearly all of the MP2 energy. So there are two ways to make the
second-order terms local. If the MP2 energy is truncated and the subtraction
is complete, a dropped pair leaves its whole long-range energy behind as an
error. If both are truncated in the same way, that energy is missing from
both terms and cancels. This section derives the error of the second choice,
the matched subtraction, and says where the cancellation stops.

The plan is: the energy on a kept set, its error, the size of what remains,
the changes that spoil the second order, the jump when a pair leaves, and a
cutoff without that jump.

The driver is `ferric-rpa/src/rs_mp2_rpa_matched.rs::rs_mp2_lr_rpa_matched_on`
(`[local] subtraction = "matched"`, Python `local_matched_eps=`). The pieces are
in `ferric-mp2/src/local_pairs.rs::PairSystem` and, in Python,
`LocalizedSpaces`, `LocalPairs` and `PairBlocks`. The local route of
`ferric-rpa/src/rs_mp2_rpa_local.rs::rs_mp2_lr_rpa_local_on` is a different
approximation: it gives each operator its own kept set and truncates the dRPA
too.

| Symbol | Meaning | In the code |
|---|---|---|
| $\mathcal A$, $\mathcal S$ | the local MP2 operator (@eq:amplitude-lmp2-1) and the swap $a \leftrightarrow b$ | `ferric-mp2/src/local_pairs.rs::matvec`, `ferric-mp2/src/local_pairs.rs::swap` |
| $J_x$ | $(ia\vert jb)_x$ in the localized basis, $x \in \{\mathrm C, s, l\}$ for Coulomb, short and long range | `ferric-mp2/src/local_pairs.rs::values_of_operator` |
| $K$, $D$ | the kept elements $(i,j,a,b)$ and the dropped ones | the pattern of a `PairSystem` |
| $t_x$, $t_x(K)$ | $\mathcal A^{-1}J_x$, and $\mathcal A_{KK}^{-1}J_{x,K}$ with zeros on $D$ | `ferric-mp2/src/local_pairs.rs::solve` |
| $d_x$ | $t_x - t_x(K)$, the missing amplitude | |

The amplitudes here carry no minus sign, as `solve` returns them. The
amplitudes of section @sec:amplitude-lmp2 are $-t_{\mathrm C}$. The split is
$J_{\mathrm C} = J_s + J_l$. $K$ is closed under $\mathcal S$ and under the
pair exchange $(i,a) \leftrightarrow (j,b)$; `PairSystem` refuses any other pattern.

## The energy on one kept set {#matched-local-energy}

`lr-rings` is $E_{\mathrm{MP2}}[\mathrm C] - 2E_{\mathrm{OS}}[\mathrm{lr}] + E_{\mathrm{dRPA}}[\mathrm{lr}]$
(@eq:two-formulations-1). Write its first two terms with amplitudes, and
solve for both sets of amplitudes on the same $K$:

$$ E_{\mathrm{MP2}}[\mathrm C]{}(K) = -\langle(2-\mathcal S)\,t_{\mathrm C}(K),\,J_{\mathrm C}\rangle, \qquad E_{\mathrm{dMP2}}[\mathrm{lr}]{}(K) = -2\,\langle t_l(K),\,J_l\rangle, \label{eq:matched-local-terms} $$

$$ E^{\mathrm{lr\text{-}rings}}_c(K) = E_{\mathrm{MP2}}[\mathrm C]{}(K) - E_{\mathrm{dMP2}}[\mathrm{lr}]{}(K) + E_{\mathrm{dRPA}}[\mathrm{lr}] . \label{eq:matched-local-energy} $$

The dRPA term has no kept set: it is that of `lr-rings` without a local
approximation. (With erf, `[rpa] trunc_thresh` above its default 0 still drops modes of
its response, and changes the energy, with or without the local form.) The subtraction has no $\mathcal S$: the
second-order ring is direct only (@eq:rsrpa-ring2-2eos), so the long-range
second-order exchange stays in the energy.

Check the limit. If $K$ holds every element, both terms are invariant under
rotations of the localized orbitals. In canonical orbitals $\mathcal A$ is
$\Delta_{ij}^{ab}$ and (@eq:matched-local-terms) gives
$E_{\mathrm{MP2}}[\mathrm C]$ and $2E_{\mathrm{OS}}[\mathrm{lr}]$ of
(@eq:cross-term-1).

$J_l$ enters as a right-hand side and as the vector it is contracted with.
The linear system needs $\mathcal A_{KK}$ positive definite, which follows
from the orbital gap. It never needs a positive definite long-range kernel,
so (@eq:matched-local-terms) holds for terf, with $J_l$ formed as Coulomb
minus terfc (section @sec:two-formulations-terf-signed).

## The error {#matched-local-error}

Let $\mathcal G = \mathcal A^{-1} - \mathcal A_{KK}^{-1}$, the second inverse
padded with zeros, so that $d_x = \mathcal GJ_x$. Three facts are enough.

1. $\mathcal G\mathcal A\mathcal G = \mathcal G$. Multiply out: with
   $\mathcal P$ the projector on $K$ and $\mathcal B$ the padded inverse,
   $\mathcal B\mathcal A\mathcal B = \mathcal B$, so
   $\mathcal G\mathcal A\mathcal G = \mathcal A^{-1} - 2\mathcal B + \mathcal B = \mathcal G$.
2. $\mathcal S$ commutes with $\mathcal A$. It commutes with $\mathcal P$
   because $K$ is swap-closed. So it commutes with $\mathcal G$.
3. Therefore $\langle J_x, \mathcal GJ_y\rangle = \langle\mathcal GJ_x, \mathcal A\,\mathcal GJ_y\rangle = \langle d_x, \mathcal A\,d_y\rangle$.

Apply this to each term. The missing energy is

$$ e_{\mathrm C} = E_{\mathrm{MP2}}[\mathrm C]{}(K) - E_{\mathrm{MP2}}[\mathrm C] = \langle(2-\mathcal S)\,d_{\mathrm C},\,\mathcal A\,d_{\mathrm C}\rangle \ge 0, \qquad e_l = E_{\mathrm{dMP2}}[\mathrm{lr}]{}(K) - E_{\mathrm{dMP2}}[\mathrm{lr}] = 2\,\langle d_l,\,\mathcal A\,d_l\rangle \ge 0 . $$

The first is the truncation error (@eq:lmp2-combined-truncation-error) in
other symbols. Now put $d_{\mathrm C} = d_s + d_l$ into $e_{\mathrm C}$ and
subtract $e_l$. The direct part of $e_{\mathrm C}$ contains
$2\langle d_l, \mathcal A d_l\rangle$, which is exactly $e_l$:

$$ E^{\mathrm{lr\text{-}rings}}_c(K) - E^{\mathrm{lr\text{-}rings}}_c = e_{\mathrm C} - e_l = 2\,\langle d_s, \mathcal A\,d_s\rangle + 4\,\langle d_s, \mathcal A\,d_l\rangle - \langle\mathcal S\,d_{\mathrm C}, \mathcal A\,d_{\mathrm C}\rangle . \label{eq:matched-local-error} $$

What remains is the direct short-range error, the cross error with one
short-range and one long-range factor, and the exchange error. With the
complete subtraction the error is $e_{\mathrm C}$, long-range term included.

> **Verified equation @eq:matched-local-error** · the error of the matched subtraction
>
> $\mathcal G\mathcal A\mathcal G = \mathcal G$ and $\mathcal S\mathcal G = \mathcal G\mathcal S$ in symbols
> for one pair, two virtuals and generic Fock elements with the exchange
> couple dropped, and the polarization step in symbols. On a model with
> 3 occupied and 4 virtual orbitals, random orbital rotations and three kept
> sets, the energy differences computed from (@eq:matched-local-terms) equal
> the right-hand side. The complete set gives the canonical sums. All of it
> holds again for an indefinite $J_l$.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_matched_local_sympy.py`, checks `galerkin-error`, `matched-algebra`, `complete-set`, `matched-error`, `indefinite-lr` |
> | Negative control | the runner counts the direct ring energy once instead of twice, and drops the cross term from the error form; each turns its check red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/local_pairs.rs::{PairSystem,solve}` |
>
> <!-- verified: id=rsrpa.matched-local.error; script=scripts/rs_mp2_rpa_matched_local_sympy.py; claim=matched-error; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/local_pairs.rs::{PairSystem,solve}; registry=rs-mp2-rpa-matched-local -->

**It is second order.** Every term of (@eq:matched-local-error) is a product
of two missing amplitudes. $t_x(K)$ is the best approximation to $t_x$ on $K$
in the norm $\lVert x\rVert_{\mathcal A} = \langle x, \mathcal A x\rangle^{1/2}$, so
$\lVert d_x\rVert_{\mathcal A} \le \lVert t_{x,D}\rVert_{\mathcal A}$, the norm of the exact
amplitudes on the dropped elements. If those shrink by a factor $\eta$, the
error shrinks by $\eta^2$.

**It has no sign.** $e_{\mathrm C}$ and $e_l$ are both non-negative, so

$$ -e_l \;\le\; E^{\mathrm{lr\text{-}rings}}_c(K) - E^{\mathrm{lr\text{-}rings}}_c \;\le\; e_{\mathrm C} . $$

The variational upper bound of local MP2 is lost. The matched error is the
smaller one in magnitude exactly when $e_l < 2e_{\mathrm C}$. Since
$2 - \mathcal S$ has eigenvalues 1 and 3,
$e_{\mathrm C} \ge \lVert d_{\mathrm C}\rVert_{\mathcal A}^2$, while
$e_l = 2\lVert d_l\rVert_{\mathcal A}^2$. So
$\lVert d_l\rVert_{\mathcal A} < \lVert d_{\mathrm C}\rVert_{\mathcal A}$ is
sufficient: the missing long-range amplitude has to be the smaller of the
two. The script's model with an indefinite $J_l$ larger than $J_{\mathrm C}$
violates it, and there the matched error is the larger one.

## The size of the cross and exchange terms {#matched-local-size}

$\mathcal S$ is orthogonal and commutes with $\mathcal A$, so
$\lVert\mathcal S x\rVert_{\mathcal A} = \lVert x\rVert_{\mathcal A}$. The Cauchy–Schwarz
inequality then bounds each term of (@eq:matched-local-error):

$$ \big|4\langle d_s, \mathcal A d_l\rangle\big| \le 4\,\lVert d_s\rVert_{\mathcal A}\lVert d_l\rVert_{\mathcal A}, \qquad \big|\langle\mathcal S d_{\mathrm C}, \mathcal A d_{\mathrm C}\rangle\big| \le \lVert d_{\mathrm C}\rVert_{\mathcal A}^2 . $$

The exchange term is at most half of the direct Coulomb term
$2\lVert d_{\mathrm C}\rVert_{\mathcal A}^2$. It reaches that size when the dropped
amplitudes are symmetric in $a$ and $b$, as they are for a diagonal pair
$i = j$. So inside a molecule, where the dropped elements belong to near
pairs, the exchange error does not cancel and nothing here makes it small.
The cross term is usually the larger of the first two, since
$\lVert d_l\rVert_{\mathcal A}$ exceeds $\lVert d_s\rVert_{\mathcal A}$ for distant
elements.

The same split gives the size of the energy that the local solve has to
recover. With $(x|y) = \langle J_x, \mathcal A^{-1}J_y\rangle$ and all elements kept,

$$ E_{\mathrm{MP2}}[\mathrm C] - E_{\mathrm{dMP2}}[\mathrm{lr}] = E_{\mathrm{MP2}}[\mathrm{sr}] - 4\,(s|l) + 2\,(\mathcal Ss|l) + (\mathcal Sl|l) . \label{eq:matched-local-size} $$

The second and third terms are the cross term $X$ of (@eq:cross-term-2), and
the last is the long-range exchange. $|(\mathcal Ss|l)|$ and $|(s|l)|$ are at
most $(s|s)^{1/2}(l|l)^{1/2}$, and $|(\mathcal Sl|l)| \le (l|l)$.

> **Verified equation @eq:matched-local-size** · the second-order terms that stay local
>
> On the model with all elements kept, the sum of the four terms equals the
> energy from (@eq:matched-local-terms), and each inner product obeys its bound.
> The bounds on the error terms hold on all three kept sets.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_matched_local_sympy.py`, checks `second-order-size`, `bracket` |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/local_pairs.rs::{PairSystem,solve}` |
>
> <!-- verified: id=rsrpa.matched-local.size; script=scripts/rs_mp2_rpa_matched_local_sympy.py; claim=second-order-size; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/local_pairs.rs::{PairSystem,solve}; registry=rs-mp2-rpa-matched-local -->

**Two distant fragments.** Let $i, a$ sit on one fragment and $j, b$ on the
other, a distance $R$ apart. The integral is a dipole-dipole coupling,
$J_{\mathrm C} \sim R^{-3}$. The short-range part carries the tail of its
kernel: $e^{-\omega^2R^2}$ for erfc and $e^{-\omega^2(R-r_0)^2}$ for terfc,
times powers of $R$. The swapped integral $(ib|ja)$ needs orbitals of the two
fragments to overlap, and it decays exponentially. Drop the pair. The
complete subtraction leaves the direct error $2J_{\mathrm C}^2/\Delta \sim R^{-6}$.
The matched one leaves $2(J_{\mathrm C}^2 - J_l^2)/\Delta = 2J_s(J_{\mathrm C} + J_l)/\Delta$,
which decays with the short-range kernel, and an exchange error that decays
with the overlap. The pair keeps its dispersion energy, since
$E_{\mathrm{dRPA}}[\mathrm{lr}]$ was not masked.

> **Verified claim** · a dropped pair of distant dipoles
>
> For two dipoles on one axis and $\omega = 1$, $R^6$ times the direct error
> of the complete subtraction is constant, and $R^6$ times that of the
> matched one tends to 0. The limit is symbolic for erfc, through the bound
> $\operatorname{erfc}(R) < e^{-R^2}/(R\sqrt\pi)$. The ratio of the two errors falls below
> $10^{-15}$ at $R = 8$ for erfc and for terfc with $r_0 = 1$.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_matched_local_sympy.py`, check `far-pair` |
> | Negative control | the runner gives terfc the wrong switching distance |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/local_pairs.rs::values_of_operator` |
>
> <!-- verified: id=rsrpa.matched-local.far-pair; script=scripts/rs_mp2_rpa_matched_local_sympy.py; claim=far-pair; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/local_pairs.rs::values_of_operator; registry=rs-mp2-rpa-matched-local -->

The model treats the orbital products as point dipoles. A product
$\phi_i\phi_a$ with a finite width smears the kernel and lowers the effective
$\omega$, so with diffuse functions the Gaussian tail starts further out.

## Where the error is not second order {#matched-local-first-order}

- **A kept set that is not swap-closed.** Fact 2 fails, and a term linear in
  the dropped amplitudes appears, as in section
  @sec:amplitude-lmp2-amplitude-equations-energy.
- **Approximate integrals.** Change the kept integrals by $D_{\mathrm C}$ and
  $D_l$, for example with a local fitting domain. The matched energy moves by
  $-2\langle(2-\mathcal S)t_{\mathrm C}(K), D_{\mathrm C}\rangle + 4\langle t_l(K), D_l\rangle$
  to first order. The two parts cancel only where the two operators have the
  same integral error, and never in the exchange part. The global fit of each
  operator changes the limit that the local energy converges to. It does not
  change (@eq:matched-local-error).
- **Unconverged amplitudes in the linear formula.** With a solver error
  $\delta$ the energies (@eq:matched-local-terms) are off by order $\delta$. The
  Hylleraas form (@eq:lmp2-hylleraas) of each term,
  $-\langle(2-\mathcal S)t_{\mathrm C}, 2J_{\mathrm C} - \mathcal A t_{\mathrm C}\rangle$ and
  $-2\langle t_l, 2J_l - \mathcal A t_l\rangle$, is off by order $\delta^2$.
- **A form that contracts different operators.** The second-order part of `lr-rings` can
  also be written with short-range amplitudes,
  $-\langle t_s, w\rangle + \langle t_l, \mathcal SJ_l\rangle$ with
  $w = (2-\mathcal S)J_{\mathrm C} + (2-\mathcal S)J_l$. On a kept set the
  error of its first term is $\langle d_s, \mathcal A\,\mathcal Gw\rangle$. If the set is
  chosen where $t_s$ is small, $\mathcal Gw$ is not small there, and the error
  is linear in the dropped $t_s$.

A different kept set for each operator keeps both errors second order but
gives up the cancellation: with $K$ for the Coulomb term and $K'$ for the
long-range term, $e_l(K) - e_l(K')$ is left over. The complete subtraction is
the case where $K'$ holds everything.

> **Verified claim** · the orders of the error
>
> With the dropped amplitudes scaled by $\eta$, the matched error divided by
> $\eta^2$ is constant from $\eta = 1$ to $10^{-2}$ on a swap-closed set. With
> one member of an exchange couple removed, the error divided by $\eta$ tends
> to a nonzero constant. The slope in the integral error, the linear error of
> the short-range form and the remainder for two kept sets match the
> expressions above.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_matched_local_sympy.py`, checks `second-order`, `open-set-linear`, `integral-linear`, `short-range-form`, `unmatched-sets` |
> | Negative control | the runner makes the kept set of `second-order` one-sided |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/local_pairs.rs::{PairSystem,solve}`, `ferric-mp2/src/ragged.rs::check_swap_closed` |
>
> <!-- verified: id=rsrpa.matched-local.orders; script=scripts/rs_mp2_rpa_matched_local_sympy.py; claim=second-order; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/local_pairs.rs::{PairSystem,solve},ferric-mp2/src/ragged.rs::check_swap_closed; registry=rs-mp2-rpa-matched-local -->

## The jump when elements leave {#matched-local-jump}

A threshold decides $K$ at each geometry. When a set of elements $e$ crosses
it, the energy jumps. The derivation of (@eq:matched-local-error) applies with
$K$ in the place of the full space and $K \setminus e$ in the place of $K$.
With $x_e$ the elements $e$ of $t_x(K)$ and
$\mathcal Z = \mathcal A_{ee} - \mathcal A_{e,K\setminus e}\,\mathcal A_{K\setminus e,K\setminus e}^{-1}\,\mathcal A_{K\setminus e,e}$,

$$ E^{\mathrm{lr\text{-}rings}}_c(K \setminus e) - E^{\mathrm{lr\text{-}rings}}_c(K) = 2\,\langle s_e, \mathcal Z\,(\mathrm C_e + l_e)\rangle - \langle\mathcal S\,\mathrm C_e, \mathcal Z\,\mathrm C_e\rangle . \label{eq:matched-local-jump} $$

For one distant pair the jump therefore decays with the short-range kernel
and with the orbital overlap, while the complete subtraction jumps by
$2\langle\mathrm C_e, \mathcal Z\,\mathrm C_e\rangle \sim R^{-6}$ less its exchange part. The
jump is smaller, not zero. Elements inside a near pair have an exchange term
and a cross term of full size, and only a tighter threshold reduces their
jumps.

> **Verified equation @eq:matched-local-jump** · the energy change when elements leave the kept set
>
> On the model, removing the elements between two nested kept sets changes
> the matched energy by the right-hand side.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_matched_local_sympy.py`, check `element-jump` |
> | Negative control | the runner uses $\mathcal A_{ee}$ in the place of $\mathcal Z$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/local_pairs.rs::{PairSystem,with_threshold}` |
>
> <!-- verified: id=rsrpa.matched-local.jump; script=scripts/rs_mp2_rpa_matched_local_sympy.py; claim=element-jump; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/local_pairs.rs::{PairSystem,with_threshold}; registry=rs-mp2-rpa-matched-local -->

## A cutoff without the jump {#matched-local-switch}

Give every element a weight $w \in [0,1]$ instead of a yes or no. Let $W$ be
the diagonal matrix of the weights and $\mathcal D$ the diagonal of $\mathcal A$.
Solve

$$ \big[W\mathcal A W + (1 - W^2)\,\mathcal D\big]\,y_x = W J_x, \qquad t_x(W) = W y_x , \label{eq:matched-local-switch} $$

and put $t_x(W)$ in the place of $t_x(K)$ in (@eq:matched-local-terms). An
element with $w = 0$ has its own equation $\mathcal D y = 0$, so it is gone. An
element with $w = 1$ has its equation of before. With weights 0 and 1 only this
is the solution on the kept set, and with all weights 1 it is the exact one.
This is the smooth cutoff of the other local methods (section
@sec:lmp2-smooth-cutoff). It has one difference here: both operators
take the same weights.

The matrix is positive definite, because
$\langle y, W\mathcal A W y\rangle \ge 0$ and the second term is positive
wherever $w < 1$. Its elements are polynomials in $w$, so the energy is as
smooth as the weights are. They come from the Coulomb integrals by
(@eq:smooth-cutoff-weight), with $x = (ia|jb)_{\mathrm C}$ and $y = (ib|ja)_{\mathrm C}$:
an element is whole where the larger of the two reaches $\epsilon$, gone where it
is at most $\epsilon/\rho$, and $w$ has two continuous derivatives in between. The
default is $\rho = 2$. $w$ is the same for $(a,b)$ and $(b,a)$, so $W$ commutes
with $\mathcal S$. Hard virtuals of nearly equal energy share their weights as in
section @sec:lmp2-smooth-cutoff-near-levels. The Fock-propagated screen and the
gate on the occupied couplings are not used: the mask reads the bare integrals.

**The error is second order in the amplitudes below the cutoff.** On the
elements with $w > 0$, multiply (@eq:matched-local-switch) by $W^{-1}$:

$$ \big(\mathcal A + \Pi\big)\,t_x(W) = J_x, \qquad \Pi = \frac{1 - W^2}{W^2}\,\mathcal D \ge 0 . $$

This is the form the solver uses: $\Pi$ is its level shift, added to the
denominators of the kept elements. The cutoff is a penalty on the amplitudes that
grows without limit as $w$ goes to 0. Put $\mathcal G_W = \mathcal A^{-1} - (\mathcal A + \Pi)^{-1}$ in the
place of $\mathcal G$. It is symmetric, has no negative eigenvalue and commutes
with $\mathcal S$, and these are the facts the error formula used. So

$$ E^{\mathrm{lr\text{-}rings}}_c(W) - E^{\mathrm{lr\text{-}rings}}_c = 2\,\langle J_s, \mathcal G_W J_s\rangle + 4\,\langle J_s, \mathcal G_W J_l\rangle - \langle\mathcal S J_{\mathrm C}, \mathcal G_W J_{\mathrm C}\rangle , \label{eq:matched-local-switch-error} $$

$$ \langle J_x, \mathcal G_W J_x\rangle = \lVert t_x - t_x(W)\rVert_{\mathcal A}^2 + \langle t_x(W), \Pi\,t_x(W)\rangle . $$

The second term is new. It is the price of the partial weights, and it is linear
in the missing amplitude $t_x - t_x(W)$: with one element and
$\mathcal A = \mathcal D = J_x = 1$, both the missing amplitude and the left side are
$1 - w^2$. What is small is the partial amplitude itself. Let $D$ be the
elements with $w < 1$. $\Pi$ is zero on the others, so the left side is at most
that of the sharp mask that drops $D$, and

$$ \langle J_x, \mathcal G_W J_x\rangle \le \lVert t_{x,D}\rVert_{\mathcal A}^2 . $$

By the Cauchy–Schwarz inequality for $\mathcal G_W$ every term of
(@eq:matched-local-switch-error) is then of second order in the exact amplitudes
on $D$. For each
operator $x$ alone the left side is at most that of the sharp mask at the same
$\epsilon$, which has $w = 0$ wherever the switch has $w < 1$: the switch keeps
the elements between $\epsilon/\rho$ and $\epsilon$ in part. (Weights shared by
hard virtuals of nearly equal energy can make small exceptions.) The matched error
(@eq:matched-local-switch-error) is a combination of such terms with both signs,
so the same does not follow for it.

The error of the solver is another matter. Both energies are evaluated in the
Hylleraas form $\langle t, 2J_x - (\mathcal A + \Pi)\,t\rangle$, so an unconverged $t$ enters
with the square of its distance from $t_x(W)$. The preconditioner is the shifted
denominator, as in local MP2.

> **Verified equation @eq:matched-local-switch-error** · the error and the smoothness of the switched cutoff
>
> On the model with a third of the elements off and a third partial, the
> energies from (@eq:matched-local-switch) differ from the exact ones by the
> right-hand side, $\mathcal G_W$ has the stated properties, and the elements
> with weight 0 have $y = 0$ exactly. The second line and the bound by $t_{x,D}$
> hold, the error of one element is $1 - w^2$ in symbols, and weights of 0
> and 1 give the amplitudes on the kept set. The ends of $s$ are symbolic. When
> one exchange couple passes the threshold, the energy of the hard cutoff jumps
> by an amount that does not depend on the distance $\delta$ to the threshold,
> and the energy of the switched one changes in proportion to $\delta$, there and
> at $\epsilon/\rho$, where the couple is dropped.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_matched_local_sympy.py`, checks `switch-error`, `switch-order`, `switch-smooth` |
> | Negative control | the runner replaces $1 - W^2$ by $1 - W$, and $s(u)$ by $u$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/cutoff.rs::Cutoff`, `ferric-mp2/src/local_pairs.rs::{PairSystem,from_spaces,solve}`, `ferric-rpa/src/rs_mp2_rpa_matched.rs::rs_mp2_lr_rpa_matched_on` |
>
> <!-- verified: id=rsrpa.matched-local.switch; script=scripts/rs_mp2_rpa_matched_local_sympy.py; claim=switch-error; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/cutoff.rs::Cutoff,ferric-mp2/src/local_pairs.rs::{PairSystem,from_spaces,solve},ferric-rpa/src/rs_mp2_rpa_matched.rs::rs_mp2_lr_rpa_matched_on; registry=rs-mp2-rpa-matched-local -->

The weights remove the steps that the cutoff makes. They do not remove a step
of the localized orbitals themselves, where two localizations of one molecule
are equally good and the orbitals jump from one to the other.

Nor do they remove a step of the hard virtuals where these are picked by rank.
That happens when the SCF dropped linearly dependent functions, and when the
fixed hard functions of the atoms cannot be built or are linearly dependent in
the molecule (section @sec:amplitude-lmp2-hard-virtuals). Two functions can then
change rank along a path, and the energy at $\epsilon > 0$ can step whatever the weights.
The run prints a warning.

## What is proven and what is not {#matched-local-proven}

The identities hold for any reference whose Fock matrix has a gap and no
occupied-virtual block, and for any split $J_{\mathrm C} = J_s + J_l$ of the
integrals. With erf each operator has its own fit, so $J_s$ here is defined as
$J_{\mathrm C} - J_l$ and differs from the fitted erfc integrals by the
fitting errors.

The derivation gives no threshold. It bounds the error through missing
amplitudes, which a calculation does not know.

Nor does it promise a gain. Measured on linear alkanes in def2-SVP with erf at
$0.673\,\text{Å}^{-1}$ and $\rho = 2$, the local run takes more CPU time than the
exact one up to C16H34 (105 s with an error of 4.9 mEh at $\varepsilon = 10^{-4}$,
226 s with 0.17 mEh at $10^{-5}$, exact 85 s). At C24H50 it is faster at $10^{-4}$
only (354 s with 7.9 mEh, 735 s with 0.28 mEh at $10^{-5}$, exact 425 s).

## Sources

| Source | Used for |
|---|---|
| section @sec:amplitude-lmp2-combined-p1 | the error of one Galerkin energy |
| section @sec:cross-term-drpa-starts | the second-order ring |
| `scripts/rs_mp2_rpa_matched_local_sympy.py` | the verified boxes |
| `crates/ferric-mp2/src/local_pairs.rs` | the pattern rules and the sign of `solve` |
