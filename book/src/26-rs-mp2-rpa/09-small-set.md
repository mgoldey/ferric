# A smaller fitting set for the long range {#small-set}

<!-- status: edit; registry: rs-mp2-rpa-small-set -->

MP2 + LR rings of section @sec:two-formulations (`formulation = "lr-rings"`) is MP2
plus the long-range dRPA less its second order. That dRPA sees the long-range interaction only. That
interaction is smooth, so it hardly acts on the tight functions of the fitting
set and on those of high angular momentum. The cost of a dRPA grows with the
square and the cube of the number of fitting functions. This section says which
functions the long range needs, what leaving out the others costs, and how to
fit an interaction that is not positive definite in the smaller set.

The plan is: why the repulsion of a function is damped, the choice of the
shells, the error of the energy, and the terf long range.

The setting is `[mp2] lr_aux_threshold` (Python `lr_aux_threshold=`). The
choice is in `ferric-core/src/basis/shell_choice.rs::choose` and
`ferric-integrals/src/long_range_aux.rs::long_range_auxiliary` (Python
`BasisSet.long_range_aux`), the terf fit in
`ferric-mo/src/metric_factor.rs::CrossDressing`. Both long-range terms of `lr-rings`,
$E_{\mathrm{dRPA}}[\mathrm{lr}]$ and the $2E_{\mathrm{OS}}[\mathrm{lr}]$ that is
subtracted from it (@eq:two-formulations-1), use the smaller set. Every
Coulomb and short-range number keeps the full one.

| Symbol | Meaning | In the code |
|---|---|---|
| $\tau$ | the threshold | `lr_aux_threshold` |
| $\mathbf V$ | $(P\vert\operatorname{erf}(\omega r)/r\vert Q)$ | the metric of `fit_operator` |
| $\mathbf V_{\mathrm t}$ | $(P\vert\operatorname{terf}\vert Q)$ | |
| $\mathbf W$ | a matrix with $\mathbf W\mathbf V\mathbf W^{\mathsf T} = \mathbf 1$ | `ferric-mo/src/metric.rs::faded_inverse_sqrt` |
| $\mathbf M$ | $\mathbf W\mathbf V_{\mathrm t}\mathbf W^{\mathsf T}$ | `ferric-mo/src/metric_factor.rs::CrossDressing` |

## The repulsion of one function {#small-set-damping}

The Fourier transform of $r^l e^{-pr^2}Y_{lm}$ is a constant times
$k^l e^{-k^2/4p}\,Y_{lm}(\hat k)$. The erf interaction is the Coulomb one times
$e^{-k^2/4\omega^2}$. Both self-repulsions are Gaussian integrals over $k^{2l}$,
and their ratio is

$$ \frac{(P|\operatorname{erf}|P)}{(P|P)} = \left(\frac{\omega^2}{\omega^2 + p/2}\right)^{l+1/2} . \label{eq:small-set-damping} $$

A function with $p \gg \omega^2$ or with a large $l$ has next to no
long-range repulsion. What it adds to a long-range integral is small too,
because an integral between two charges is at most the geometric mean of their
self-repulsions.

> **Verified equation @eq:small-set-damping** · the long-range share of a function's self-repulsion
>
> The ratio of the two momentum integrals equals the right-hand side for
> $l = 0$ to 5, symbolically.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_small_set_sympy.py`, check `damping` |
> | Negative control | the runner changes the damping exponent |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-core/src/basis/shell_choice.rs::choose` |
>
> <!-- verified: id=rsrpa.small-set.damping; script=scripts/rs_mp2_rpa_small_set_sympy.py; claim=damping; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-core/src/basis/shell_choice.rs::choose; registry=rs-mp2-rpa-small-set -->

## The choice of the shells {#small-set-choice}

Small self-repulsion is not the whole criterion: two functions of nearly the
same shape are not both needed. So the choice goes element by element through
the one-centre block of $\mathbf V$, with every function scaled to unit
*Coulomb* self-repulsion. A pivoted Cholesky decomposition takes the function
with the largest residual

$$ d_P = V_{PP} - \sum_{Q,Q' \in \text{kept}} V_{PQ}\,\big[\mathbf V_{\text{kept}}^{-1}\big]_{QQ'}V_{Q'P} \label{eq:small-set-residual} $$

until every $d_P \le \tau$. $d_P$ is the long-range self-repulsion of what the
kept functions of the same atom cannot represent of $P$. Every shell with a
taken function is kept whole.

Whole shells make the choice independent of the orientation. The interaction is
isotropic, so for spherical shells the one-centre block is zero between
different $(l, m)$ and has the same radial part for all $m$. After a whole shell is eliminated the residual is again the
same number for every $m$. Rotating the axes mixes the members of a shell and
nothing else, and the energy does not change under a rotation. A Cartesian $d$
shell also holds an $s$ function and couples to the $s$ shells. It is still
kept or dropped whole, and the choice is still made in one fixed frame.

The choice reads the element, the fitting set, $\omega$ and $\tau$. It does not
read the geometry. So the set does not change along a path. It does change with $\omega$, and with $r_0$
through $\omega$. Where a shell enters, a scan over $\omega$ or $r_0$ jumps by the
error that the shell removes. For dodecane, C₁₂H₂₆, def2-SVP with def2-svp-rifit,
frozen core, $\tau = 10^{-2}$, both sets at the same $\omega$ or $r_0$:

| Scan | Where | Functions | Jump of the energy, µ$E_h$ | Jump of the long-range dRPA, µ$E_h$ |
|---|---|---|---|---|
| erf | $\omega = 0.5626$ Å⁻¹ | 212 to 224 | 0.4 | 4.3 |
| erf | $\omega = 0.6380$ Å⁻¹ | 224 to 250 | 1.1 | 11 |
| erf | $\omega = 0.7132$ Å⁻¹ | 250 to 286 | 4.0 | 38 |
| erf | $\omega = 0.7358$ Å⁻¹ | 286 to 416 | 1.3 | 14 |
| terf | $r_0 = 0.6254$ Å | 560 to 638 | 2.4 | 19 |
| terf | $r_0 = 0.8051$ Å | 476 to 560 | 0.4 | 1.8 |
| terf | $r_0 = 0.8491$ Å | 416 to 476 | 1.2 | 8.1 |

A smaller $\tau$ makes the jumps smaller. For a derivative in $\omega$ or $r_0$, or a
scan finer than that, use the full set.

> **Verified equation @eq:small-set-residual** · whole shells and the one-centre blocks
>
> The angular integrals of all pairs of real spherical harmonics with $l \le 3$
> are zero or one. Eliminating two $p$ shells from a third with symbolic
> radial parts leaves one number times the unit matrix.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_small_set_sympy.py`, checks `shell-residual`, `angular-blocks` |
> | Negative control | the runner makes the interaction depend on the direction of $k$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-core/src/basis/shell_choice.rs::choose`, `ferric-integrals/src/long_range_aux.rs::long_range_auxiliary` |
>
> <!-- verified: id=rsrpa.small-set.choice; script=scripts/rs_mp2_rpa_small_set_sympy.py; claim=shell-residual; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-core/src/basis/shell_choice.rs::choose,ferric-integrals/src/long_range_aux.rs::long_range_auxiliary; registry=rs-mp2-rpa-small-set -->

## The error {#small-set-error}

Take the erf long range first, and a fit that keeps every mode of the kept
functions whole. (The fade of near-null modes adds an error of its own; see
section @sec:small-set-proven.) That fit is the best one in the norm of
$\mathbf V$. Write an orbital product as its fit in the full set, with
coefficients $c$. The fit in the smaller set replaces the dropped functions by
their projections on the kept ones, and

$$ (ia|jb)_{\text{full}} - (ia|jb)_{\text{small}} = \sum_{P,Q \in \text{dropped}} c^{ia}_P\,S_{PQ}\,c^{jb}_Q , \label{eq:small-set-projection} $$

with $\mathbf S$ the Schur complement of the kept block in $\mathbf V$, the
long-range repulsion of the residuals. $\mathbf S$ has no negative eigenvalue.
Its diagonal is at most $\tau$ in the scale of the choice, because kept
functions on other atoms can only lower a residual. The integral error is
quadratic in the residuals.

The dRPA energy falls when its interaction grows, so with erf the smaller set
gives a dRPA energy that is not negative enough. In `lr-rings` part of that error
cancels. The correction is
$\Delta E_{\mathrm{dRPA}}[\mathrm{lr}] = E_{\mathrm{dRPA}}[\mathrm{lr}] - 2E_{\mathrm{OS}}[\mathrm{lr}]\,$,
with $2E_{\mathrm{OS}}$ negative, and it starts at third order in the
interaction. For one mode with gap $\Delta$ and interaction $k$ the derivatives are

$$ \frac{\mathrm dE_{\mathrm{dRPA}}}{\mathrm dk} = -\frac{k}{2\Delta} + \ldots, \qquad \frac{\mathrm d\,\Delta E_{\mathrm{dRPA}}}{\mathrm dk} = \frac{3k^2}{4\Delta^2} + \ldots . \label{eq:small-set-order} $$

An error in the integrals enters the correction multiplied by one more power
of the interaction, and with the other sign. This works only if both terms use
the same set. With the full set in the second-order term the whole dRPA error
would stay.

> **Verified equation @eq:small-set-projection** · the integrals in a part of the set
>
> Nine Gaussian charges with closed-form erf integrals, five of them kept, and
> seven random densities: the difference of the fitted integrals is the
> right-hand side and has no negative eigenvalue.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_small_set_sympy.py`, check `projection` |
> | Negative control | the runner leaves out the projection in $\mathbf S$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa` |
> | Code test | `errors_and_sizes_are_those_of_the_reference` in `crates/ferric-rpa/tests/rs_mp2_rpa_small_set.rs` |
>
> <!-- verified: id=rsrpa.small-set.projection; script=scripts/rs_mp2_rpa_small_set_sympy.py; claim=projection; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa; rust_test=ferric-rpa/tests/rs_mp2_rpa_small_set.rs::errors_and_sizes_are_those_of_the_reference; registry=rs-mp2-rpa-small-set -->

> **Verified equation @eq:small-set-order** · the order of the error in the dRPA and in the `lr-rings` correction
>
> The one-mode expansions are symbolic. On a model with eight excitations, an
> interaction and its error scaled together by $\lambda$ change the dRPA energy
> as $\lambda^2$ and the correction as $\lambda^3$, and a smaller positive
> interaction always gives a less negative dRPA energy.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_small_set_sympy.py`, checks `delta-order`, `one-mode`, `ring-sign` |
> | Negative control | the runner keeps the full interaction in the second-order term |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa` |
>
> <!-- verified: id=rsrpa.small-set.order; script=scripts/rs_mp2_rpa_small_set_sympy.py; claim=delta-order; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa; registry=rs-mp2-rpa-small-set -->

## The terf long range {#small-set-terf}

In the full set ferric forms the terf long range as Coulomb minus terfc
(section @sec:two-formulations-terf-signed). In a small set that is not
possible: terfc needs the tight functions. The metric of terf itself is no way
out either. It has eigenvalues of both signs, and along a path one of them can
pass through zero. A fit in that metric divides by it.

The erf interaction of the same $\omega$ gives a way. Its transform and that of
terf differ by one factor:

$$ \int \frac{\operatorname{terf}(r)}{r}\,e^{-i\mathbf k\cdot\mathbf r}\,\mathrm d\mathbf r = \frac{4\pi}{k^2}\,e^{-k^2/4\omega^2}\cos(kr_0) . \label{eq:small-set-terf-transform} $$

The first two factors are the transform of $\operatorname{erf}(\omega r)/r$.
Fit the densities in the positive definite metric $\mathbf V$, and let terf act
between the fitted densities:

$$ (ia|jb)_{\mathrm{lr}} \approx \sum_{XY} B_{X,ia}\,M_{XY}\,B_{Y,jb}, \qquad \mathbf B = \mathbf W\,(P|\operatorname{erf}|ia), \quad \mathbf M = \mathbf W\mathbf V_{\mathrm t}\mathbf W^{\mathsf T} . \label{eq:small-set-terf-fit} $$

Because $|\cos(kr_0)| \le 1$, the terf repulsion of any density is at most its
erf repulsion in magnitude. The eigenvalues $\lambda$ of $\mathbf M$ are the
ratios of the two, so $-1 \le \lambda \le 1$ in every basis and at every
geometry. Nothing is divided by a small number. With
$\mathbf M = \mathbf U\operatorname{diag}(\lambda)\,\mathbf U^{\mathsf T}$ the rows
$|\lambda|^{1/2}\,\mathbf U^{\mathsf T}\mathbf B$ are a signed factor with one row per
fitting function: the rows with $\lambda > 0$ count positive and the others
negative. The signed determinant of section @sec:two-formulations-terf-signed
takes it as it stands, with half the rows of the Coulomb-minus-terfc factor.

The fit minimizes the erf repulsion of the residual, not the terf one. So the
terf integrals are off by an amount linear in the residual, where the erf ones
are off quadratically. For the same reason the error has no sign and need not
fall at every step of $\tau$. As $\tau \to 0$ the energies
approach those of this fit in the full set. These differ from the ones of the
Coulomb-minus-terfc fit by the incompleteness of the full set.

> **Verified equation @eq:small-set-terf-transform** · terf is erf times $\cos(kr_0)$ in momentum space
>
> By parts, the transform is $4\pi/k^2$ times the cosine transform of
> $\operatorname{terf}'(r)$, two Gaussians at $\pm r_0$. Symbolic.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_small_set_sympy.py`, check `terf-transform` |
> | Negative control | the runner doubles $r_0$ in the cosine |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-integrals/src/long_range_aux.rs::fit_operator` |
>
> <!-- verified: id=rsrpa.small-set.terf-transform; script=scripts/rs_mp2_rpa_small_set_sympy.py; claim=terf-transform; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-integrals/src/long_range_aux.rs::fit_operator; registry=rs-mp2-rpa-small-set -->

> **Verified equation @eq:small-set-terf-fit** · the bounded kernel and its signed factor
>
> For 120 sets of nine Gaussian charges, with closed-form integrals, the
> eigenvalues of $\mathbf M$ lie in $[-1, 1]$ and take both signs. The two parts
> of the factor give the kernel back. On a scan of the distance between two
> groups of charges the terf metric changes the sign of its determinant. The
> fit in that metric then jumps, while the energy of
> (@eq:small-set-terf-fit) stays below the erf repulsion and moves evenly.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_small_set_sympy.py`, checks `terf-bounded`, `signed-split`, `own-metric-pole` |
> | Negative control | the runner adds the negative rows, and scales the terf metric by 2 |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mo/src/metric_factor.rs::CrossDressing` |
> | Code test | `a_cross_dressing_gives_the_kernel_back_and_is_bounded` in `crates/ferric-mo/src/metric_factor.rs` |
>
> <!-- verified: id=rsrpa.small-set.terf-fit; script=scripts/rs_mp2_rpa_small_set_sympy.py; claim=terf-bounded; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mo/src/metric_factor.rs::CrossDressing; rust_test=ferric-mo/src/metric_factor.rs::a_cross_dressing_gives_the_kernel_back_and_is_bounded; registry=rs-mp2-rpa-small-set -->

## What is proven and what is not {#small-set-proven}

The identities hold for every fitting set, $\omega$, $r_0$ and $\tau$, as long as
$\mathbf V$ can be inverted and no mode is faded. The choice on one centre does not bound the
eigenvalues of many centres. Where many atoms are close, or $\omega$ is small,
some come near zero. Dropping them below a limit, as ferric does for erf in the
full set at $10^{-10}$, makes the energy step where one crosses it. So in the
smaller set a mode with eigenvalue $v$ enters $\mathbf W$ with $s(v)\,v^{-1/2}$:

$$ s = t^3(10 - 15t + 6t^2), \qquad t = \log_{10}\frac{v}{10^{-10}} \ \text{ held between 0 and 1} . \label{eq:small-set-fade} $$

It is whole from $10^{-9}$, gone at $10^{-10}$, and $s$ has two continuous
derivatives. $\mathbf W^{\mathsf T}\mathbf W$ is then a function of $\mathbf V$
without a step, also where eigenvalues meet, and so are the energies. The code
is `ferric-mo/src/metric.rs::faded_inverse_sqrt`.

@eq:small-set-projection does not count what the fade removes. With erf a faded
mode gives $s^2$ of its part of the fitted repulsion. For a density $\mathbf b$
whose part along the mode is $b_v$ the loss is $(1 - s^2)\,b_v^2/v$, and it too
lowers the repulsion. With terf, $\mathbf W^{\mathsf T}\mathbf W$ stands on both
sides of the kernel, so the term between two modes $u$ and $w$ enters with
$s_u^2 s_w^2$. Such terms can have either sign, and the fade can move the terf
repulsion either way.

> **Verified equation @eq:small-set-fade** · a near-null mode leaves without a step
>
> $s$ is 0 and 1 at its ends and its first two derivatives vanish there,
> symbolically. On a metric whose smallest eigenvalue falls through the window
> the fitted repulsion of a density moves evenly, where a hard limit steps.
>
> | | |
> |---|---|
> | Proof | `scripts/rs_mp2_rpa_small_set_sympy.py`, check `fade` |
> | Negative control | the runner changes one coefficient of the polynomial |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mo/src/metric.rs::faded_inverse_sqrt` |
> | Code test | `a_faded_metric_has_no_step_at_a_small_eigenvalue` in `crates/ferric-mo/src/metric.rs` |
>
> <!-- verified: id=rsrpa.small-set.fade; script=scripts/rs_mp2_rpa_small_set_sympy.py; claim=fade; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mo/src/metric.rs::faded_inverse_sqrt; rust_test=ferric-mo/src/metric.rs::a_faded_metric_has_no_step_at_a_small_eigenvalue; registry=rs-mp2-rpa-small-set -->

How much this matters was measured at fixed orbitals, by moving $\omega$ until an
eigenvalue passes $10^{-10}$. For eight H₂ in a row, 1 Å apart, aug-cc-pVDZ with
aug-cc-pvdz-rifit, $\tau = 10^{-2}$, 64 functions and $\omega = 0.2134$ Å⁻¹, a hard
limit steps the terf dRPA by $1.7\cdot10^{-10}\,E_h$ and the energy by
$5\cdot10^{-12}\,E_h$. With the fade no step is left
(`a_metric_eigenvalue_that_vanishes_leaves_no_step` in
`crates/ferric-rpa/tests/rs_mp2_rpa_small_set.rs`). At $\tau = 10^{-2}$ and
$\omega \ge 0.42$ Å⁻¹ the smallest eigenvalue is above $10^{-9}$ for the alkanes up
to C₁₂H₂₆ (def2-SVP) and five S22 dimers (aug-cc-pVDZ), so nothing is faded there.

The diagonal of $\mathbf S$ is at most $\tau$, but the derivation does not turn that
into a bound on an energy, because the coefficients $c$ in
(@eq:small-set-projection) are not known beforehand. Which $\tau$ is small
enough is measured. The user guide has the numbers.

MP2 + LR + mixed rings (`formulation = "mixed-rings"`) has no
long-range term. Its two rings are Coulomb and short-range,
and both need the full set, so the setting is refused there.

## A local fit and a local response {#small-set-local}

In the small set the occupied coefficients of the long range can be fitted locally and the
response made local too. The keys, all in `[mp2]` and read by `rs-mp2-rpa` with `lr_aux_threshold`
and formulation `"lr-rings"` (erf, closed shell) only, are

| Key (Python) | Meaning |
|---|---|
| `lr_local_fit = [inner, outer]` (`lr_local_fit=`) | Å. Each shell is whole within `inner` of the centre of a Boys orbital and absent beyond `outer`. |
| `lr_coupling = [inner, outer]` (`lr_coupling=`) | Å. The occupied coupling fades over this window. Needs `lr_local_fit` and `lr_spread`. |
| `lr_spread = [inner, outer]` (`lr_spread=`) | Å. The weight of an orbital in the response of the functions of an atom fades over this window. |

They are off unless named and not read under `[local]`. Without `lr_local_fit` the spread cut is
refused: on chains its response function has eigenvalues below $-1$. Windows of 4 to 7 Å for the fit,
4 to 6 Å for the coupling and 7 to 9 Å for the spread are the ones measured; narrower spread windows (5 to 7 Å)
cost 80 to 170 µEh on chains. The derivation and the numbers are in section @sec:lmp2-robust-local-fit-long-range and
@sec:lmp2-robust-local-fit-response. The local response did less work than the dense one only
where the chain is long: see the counts there.

## Sources

| Source | Used for |
|---|---|
| section @sec:two-formulations | the formulation `lr-rings` and the signed long range |
| section @sec:atomic-cholesky | pivoted Cholesky choices on one centre |
| `scripts/rs_mp2_rpa_small_set_sympy.py` | the verified boxes |
