# The long-range rings in imaginary time {#imaginary-time}

<!-- status: edit; registry: rs-mp2-rpa-imaginary-time, rpa-imaginary-time -->

The formulation `lr-rings` of section @sec:two-formulations needs the long-range
dRPA energy and its second-order term. Section @sec:small-set computes both in a small
fitting set. The dRPA of section @sec:drpa-three-ways then costs one log-determinant
per imaginary frequency of a matrix that holds every occupied-virtual pair. For a long
molecule that is the bottleneck: the number of operations grows with the fourth power of
the length. Most of it is work on pairs of orbitals that are far apart and do not
couple. The long-range interaction itself is long-ranged, but the response of the
non-interacting electrons is not: a charge fluctuation at one place is made from an
occupied orbital near it, and it reaches another place only through the occupied
orbitals between.

This section makes that response local. It fits the occupied part of the integrals
locally, writes the response function in imaginary time, where the gap
$\varepsilon_a - \varepsilon_i$ separates into a factor for $i$ and a factor for $a$, and
cuts the occupied propagator at a distance. The result is the same energy up to a
measured error. The local products, the largest part of the work, grow with the square of the length; a few steps with a
small prefactor stay cubic (section @sec:imaginary-time-measured has the measured growth).

The plan: the kernel in imaginary time, the response function as a sum of squares, the
occupied propagator and its fade, the local fit, the way back to frequencies, the time
grid, the cuts of the integrals, the algorithm with its operation counts, what was
measured, and the limits.

| Symbol | Meaning | In the code |
|---|---|---|
| $P, Q$ | functions of the small fitting set, $n$ of them | `naux` |
| $i, j, k$ | active occupied orbitals ($n_o$), localized unless said | `no` |
| $a$ | canonical virtual orbitals ($n_v$) | `nv` |
| $\Delta_{ia}$ | $\varepsilon_a - \varepsilon_i$ | |
| $\omega_m$, $w_m$ | imaginary frequencies and quadrature weights, $J$ of them | `FrequencyGrid` |
| $\tau_k$, $g_k(\omega)$ | the $K$ times and the weights of the exponential sum | `TimeGrid::{times,weights}` |
| $\mathbf V$, $\mathbf F$, $\mathbf W = \mathbf F\mathbf V$ | the erf metric of the small set, its factor with $\mathbf F\mathbf V\mathbf F^{\mathsf T} = \mathbf 1$, and the dressing | `dress` |
| $\mathbf b_{ia}$, $\mathbf c_i$ | the factor of the pair $ia$ (a vector over $P$) and the fit coefficients of $i$ (rows $P$, columns $a$), $\mathbf b_i = \mathbf W\mathbf c_i$ | |
| $\mathbf\Pi(i\omega)$ | the response function of section @sec:drpa-three-ways, $\mathbf\Pi = -\tilde{\boldsymbol\chi}_0\mathbf v$ | `chi` |
| $\boldsymbol\chi(\tau)$ | its imaginary-time form, $n \times n$ | |
| $\mu$ | a shift of the exponents, $(\varepsilon_{\mathrm{HOMO}} + \varepsilon_{\mathrm{LUMO}})/2$ | `mu` |
| $\mathbf F_{oo}$, $\mathbf O$ | the Fock matrix of the localized occupieds and the half propagator $e^{(\mathbf F_{oo} - \mu)\tau/2}$ | `f_oo`, `o` |
| $R_{ij}$, $f$ | the distance of the centres of $i$ and $j$ and the fade | `fade` |
| $d$, $m_i$, $p_i$ | functions in a fit domain, functions in the reach of $i$, orbitals within the fade of $i$ | |
| $\mathbf Y_i$ | the factor of orbital $i$ at time $\tau$ | `y` |

| Entry point | Location |
|---|---|
| Rust, local response | `ferric-rpa/src/lr_local_response.rs::{local_ring,local_terms}` |
| Rust, time grid | `ferric-rpa/src/time_quadrature.rs::{time_grid,fixed_time_grid}` |
| Rust, local fit | `ferric-rpa/src/lr_local_fit.rs::with_local_fit`, `ferric-mp2/src/local_fit_factor.rs::{LocalFit,dress}` |
| Rust, integrals of the fits | `ferric-mp2/src/lmp2_direct/fit_strips.rs::fit_strips` |
| CLI | `[mp2] lr_aux_threshold`, `lr_local_fit = [inner, outer]`, `lr_propagator = [inner, outer]` with `method.kind = "rs-mp2-rpa"` (`examples/full/rs-mp2-rpa.toml`) |
| Python | `run_rs_mp2_rpa(lr_aux_threshold=, lr_local_fit=(inner, outer), lr_propagator=(inner, outer))`; the pieces `local_fit` and `dress_local_fit` |

## What is computed {#imaginary-time-what}

For the erf long range of `lr-rings`, closed shell, the energy that enters is

$$ \delta = E_{\mathrm{dRPA}}[\mathrm{lr}] - 2E_{\mathrm{OS}}[\mathrm{lr}] , $$

with both terms from one factor $\mathbf b$ (section @sec:small-set-error). The uncut
route fits $\mathbf b = \mathbf F\mathbf B$ globally, with $\mathbf B$ the integrals
$(P|\operatorname{erf}|ia)$, and builds $\mathbf\Pi(i\omega) = 4\mathbf b\,\mathrm{diag}(\Delta/(\omega^2 + \Delta^2))\,\mathbf b^{\mathsf T}$ at each of $J$
frequencies (@eq:drpa-three-ways-3). The product costs of the order of $n^2 n_o n_v$ operations per
frequency, and the fit $\mathbf F\mathbf B$ costs the same order once.

Two things prevent a local form in that expression. The fit of $\mathbf b$ uses every
function of the set for every orbital. The gap $\Delta_{ia}$ couples the occupied and the
virtual index of the same pair, so no sum over $i$ can be restricted to the orbitals near a place.
Imaginary time removes the second obstacle, and a local fit the first.

## The kernel in imaginary time {#imaginary-time-kernel}

For $\Delta > 0$ the kernel of (@eq:drpa-three-ways-3) is a cosine transform:

$$ \frac{\Delta}{\omega^2 + \Delta^2} = \int_0^\infty e^{-\Delta\tau}\cos(\omega\tau)\,\mathrm d\tau . \label{eq:imaginary-time-kernel} $$

The exponential carries the gap and the cosine the frequency. Put the integral over $\tau$ in
front of the sum over pairs. With

$$ \boldsymbol\chi(\tau) = 4\sum_{ia}\mathbf b_{ia}\mathbf b_{ia}^{\mathsf T}\,e^{-\Delta_{ia}\tau}, \qquad \mathbf\Pi(i\omega) = \int_0^\infty\cos(\omega\tau)\,\boldsymbol\chi(\tau)\,\mathrm d\tau . \label{eq:imaginary-time-chi} $$

The factor 4 is the one of (@eq:drpa-three-ways-3). Two of it is the spin sum. The other
two is the sum over the two time orderings: the correlation function of the pair is
even in $\tau$ and decays as $e^{-\Delta|\tau|}$, and its transform over the whole axis is twice the cosine
transform over the half axis.

Check at $\omega \to 0$: $\Delta/(\omega^2 + \Delta^2) \to 1/\Delta$, and $\int_0^\infty e^{-\Delta\tau}\mathrm d\tau = 1/\Delta$.

The integral over $\tau$ is replaced by a sum over $K$ times whose weights depend on the
frequency:

$$ \frac{\Delta}{\omega^2 + \Delta^2} \approx \sum_{k=1}^{K} g_k(\omega)\,e^{-\Delta\tau_k}, \qquad \mathbf\Pi(i\omega) \approx \sum_k g_k(\omega)\,\boldsymbol\chi(\tau_k) . \label{eq:imaginary-time-expsum} $$

The times are the same for every frequency. So the $K$ matrices $\boldsymbol\chi(\tau_k)$ are made
once and combined $J$ times. The choice of $\tau_k$ and $g_k$ is in section @sec:imaginary-time-grid.

> **Verified equation @eq:imaginary-time-kernel** · the kernel is the cosine transform
>
> The integral of $e^{-d t}\cos(wt)$ over $t \in (0,\infty)$ is $d/(d^2 + w^2)$, symbolically.
> With $K$ of 12 to 20 geometric times and a ridge, a linear least squares gives the kernel to
> below $10^{-4}$ in the relative error $|\Delta|\,d$ over a range of gaps and 20 frequencies, and the error falls
> as times are added.
>
> | | |
> |---|---|
> | Proof | `scripts/lr_local_fit_sympy.py`, checks `kernel-transform`, `exp-sum` |
> | Negative control | the runner replaces the cosine by a sine, and shortens the longest time by a factor of 100 |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/time_quadrature.rs::time_grid` |
> | Code test | `the_grid_holds_the_kernel_of_an_alkane_range` in `crates/ferric-rpa/src/time_quadrature.rs` |
>
> <!-- verified: id=rsrpa.imaginary-time.kernel; script=scripts/lr_local_fit_sympy.py; claim=kernel-transform; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/time_quadrature.rs::time_grid; rust_test=ferric-rpa/src/time_quadrature.rs::the_grid_holds_the_kernel_of_an_alkane_range; registry=rs-mp2-rpa-imaginary-time -->

## The response function as a sum of squares {#imaginary-time-response}

The exponential of a gap is a product, $e^{-\Delta_{ia}\tau} = e^{(\varepsilon_i - \mu)\tau}\,e^{-(\varepsilon_a - \mu)\tau}$.
Here $\mu$ is any number. It adds $-\mu\tau$ in the first factor and $+\mu\tau$ in the second, so it drops out. Give each
factor to one side of the outer product by taking its square root:

$$ \mathbf y_{ia} = \mathbf b_{ia}\,e^{(\varepsilon_i - \mu)\tau/2}\,e^{-(\varepsilon_a - \mu)\tau/2}, \qquad \boldsymbol\chi(\tau) = 4\sum_{ia}\mathbf y_{ia}\mathbf y_{ia}^{\mathsf T} = 4\sum_i\mathbf Y_i\mathbf Y_i^{\mathsf T} , \label{eq:imaginary-time-y-can} $$

where $\mathbf Y_i$ has the vectors $\mathbf y_{ia}$ as its columns. Take $\mu$ between the HOMO and the LUMO, the midpoint
$(\varepsilon_{\mathrm{HOMO}} + \varepsilon_{\mathrm{LUMO}})/2$. Then $\varepsilon_i - \mu < 0$ and $\varepsilon_a - \mu > 0$, both factors are
at most 1 at every $\tau$, and the midpoint balances their sizes. The value of $\mu$ changes no number
of the result.

$\boldsymbol\chi(\tau)$ is a sum of outer products with positive coefficients, so it is positive
semidefinite for every $\tau$. Its quadratic form is $\mathbf x^{\mathsf T}\boldsymbol\chi\mathbf x = 4\sum_{ia}(\mathbf x\cdot\mathbf y_{ia})^2 \ge 0$.
The weights $g_k(\omega)$ of (@eq:imaginary-time-expsum) need not be positive, so
$\mathbf\Pi(i\omega)$ is positive semidefinite up to the error of the exponential sum. The code stops with an error if an
eigenvalue of $\mathbf\Pi$ reaches $-1$.

**Localized occupieds.** The sum over $i$ is a trace over the occupied space and does not depend on the orbitals that
span it. Let $\mathbf Z$ rotate the canonical occupieds to the localized ones, $\mathbf F_{oo} = \mathbf Z\,\mathrm{diag}(\varepsilon_i)\,\mathbf Z^{\mathsf T}$, and
$\mathbf b_i^{\mathrm{can}} = \sum_j Z_{ji}\mathbf b_j$ with $j$ localized. Then

$$ \sum_i e^{(\varepsilon_i - \mu)\tau}\,\mathbf b_i^{\mathrm{can}}\otimes\mathbf b_i^{\mathrm{can}} = \sum_{jk}\big[\mathbf Z\,e^{(\mathrm{diag}\,\varepsilon - \mu)\tau}\mathbf Z^{\mathsf T}\big]_{jk}\,\mathbf b_j\otimes\mathbf b_k = \sum_{jk}\big[e^{(\mathbf F_{oo} - \mu)\tau}\big]_{jk}\,\mathbf b_j\otimes\mathbf b_k . $$

The matrix $\mathbf O = e^{(\mathbf F_{oo} - \mu)\tau/2}$ is symmetric, so $\mathbf O\mathbf O^{\mathsf T} = e^{(\mathbf F_{oo} - \mu)\tau}$. Write the product
as a sum of squares again:

$$ \mathbf Y_i = \sum_j O_{ij}\,\mathbf b_j\,e^{-(\varepsilon_a - \mu)\tau/2}, \qquad \boldsymbol\chi(\tau) = 4\sum_i\mathbf Y_i\mathbf Y_i^{\mathsf T}, \qquad \mathbf O = e^{(\mathbf F_{oo} - \mu)\tau/2} . \label{eq:imaginary-time-y-loc} $$

The whole of $\mathbf F_{oo}$ enters, not its diagonal: the off-diagonal elements are the hopping of a hole between
localized orbitals, and a diagonal propagator gives a different $\boldsymbol\chi$. Each of the two factors of
$\mathbf O\mathbf O^{\mathsf T}$ carries half the exponent. That is what makes the sum a sum of squares. A cut applied to
$\mathbf O$ before the product (section @sec:imaginary-time-fade) leaves it a sum of squares and so positive. A cut applied to
$e^{(\mathbf F_{oo} - \mu)\tau}$ does not.

In the code $\mathbf Y_i$ is made from the fit coefficients $\mathbf c_j$ and the dressing is applied once at the end, because
$\mathbf b_j = \mathbf W\mathbf c_j$: $\boldsymbol\chi = 4\,\mathbf W\big(\sum_i\mathbf Y^c_i\mathbf Y^{c\,\mathsf T}_i\big)\mathbf W^{\mathsf T}$. This
is the matrix $\mathbf S_k = \sum_i\mathbf Y^c_i\mathbf Y^{c\,\mathsf T}_i$ of time $\tau_k$ in section @sec:imaginary-time-algorithm.

> **Verified equation @eq:imaginary-time-y-loc** · the localized sum of squares is the canonical response function
>
> $\mathbf O\mathbf O^{\mathsf T} = e^{\mathbf M}$ for $\mathbf O = e^{\mathbf M/2}$ with a symmetric $\mathbf M$, symbolically. On a case with
> two localized occupieds (rotation with $\cos\theta = 3/5$), two virtuals and two auxiliary functions,
> in exact rationals and symbolic in $\tau$, $4\sum_i\mathbf Y_i\mathbf Y_i^{\mathsf T}$ with the full $\mathbf F_{oo}$ equals
> $4\sum_{ia}\mathbf b_{ia}\mathbf b_{ia}^{\mathsf T}e^{-\Delta_{ia}\tau}$ of the canonical orbitals, and $\mu$ is absent from it. With the diagonal of
> $\mathbf F_{oo}$ alone the two differ.
>
> | | |
> |---|---|
> | Proof | `scripts/lr_local_fit_sympy.py`, checks `canonical`, `mu-drops`, `half-propagator` |
> | Negative control | the runner takes the diagonal of $\mathbf F_{oo}$, flips the sign of the exponent of the virtual factor, and drops the half of $\mathbf M/2$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/lr_local_response.rs::{propagators,local_ring}` |
> | Code test | `a_wide_local_response_is_the_dense_response` in `crates/ferric-rpa/tests/rs_mp2_rpa_local_fit.rs` |
>
> <!-- verified: id=rsrpa.imaginary-time.sum-of-squares; script=scripts/lr_local_fit_sympy.py; claim=canonical; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/lr_local_response.rs::{propagators,local_ring}; rust_test=ferric-rpa/tests/rs_mp2_rpa_local_fit.rs::a_wide_local_response_is_the_dense_response; registry=rs-mp2-rpa-imaginary-time -->

## The occupied propagator and why it decays {#imaginary-time-propagator}

$\mathbf O_{ij}$ is the amplitude for a hole to go from the orbital $j$ to the orbital $i$ in the
imaginary time $\tau/2$. It is the exponential of a matrix that is local: the Fock matrix in
localized orbitals falls off with the distance of the centres. Take first a matrix $\mathbf A$ with
$A_{ij} = 0$ for $|i - j| > m$ (a band of width $m$). The power $\mathbf A^n$ has a band of width $nm$, so
$(\mathbf A^n)_{ij} = 0$ for $n < |i - j|/m$. The series of the exponential starts at order
$\lceil r/m\rceil$ for the element at distance $r$, and

$$ \big|[e^{\mathbf A}]_{ij}\big| \le \sum_{n \ge \lceil r/m\rceil}\frac{\lVert\mathbf A\rVert^n}{n!}, \qquad r = |i - j| . \label{eq:imaginary-time-decay} $$

The tail of the exponential series falls faster than any exponential of $r$. The Fock matrix
has no band: its elements beyond a distance are small but not zero, and the bound does not hold for it. Its exponential
falls off no faster than the matrix itself in general. That $\mathbf O_{ij}$ is small at a distance is therefore an
observation here and not a result of the bound. In the banded case the norm grows with $\tau$, which is why the distance at which
$\mathbf O_{ij}$ can be dropped depends on the times that carry weight. The measured error of the cut at a
fixed distance is in section @sec:imaginary-time-fade.

> **Verified equation @eq:imaginary-time-decay** · the elements of the exponential of a banded matrix
>
> For a random symmetric tridiagonal matrix of 40 rows, the element of $e^{\mathbf A}$ at each distance $r = 1$ to 13 is below the
> tail of the series from order $r$. For a full matrix of the same size it is not.
>
> | | |
> |---|---|
> | Proof | `scripts/lr_local_fit_sympy.py`, check `decay` |
> | Negative control | the runner fills the matrix |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/lr_local_response.rs::propagators` |
>
> <!-- verified: id=rsrpa.imaginary-time.decay; script=scripts/lr_local_fit_sympy.py; claim=decay; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/lr_local_response.rs::propagators; registry=rs-mp2-rpa-imaginary-time -->

## The fade {#imaginary-time-fade}

The propagator is multiplied element by element by a fade of the distance of the two orbital
centres:

$$ \tilde O_{ij} = O_{ij}\,f(R_{ij}), \qquad f = 1 - s\!\left(\frac{R - r_1}{r_2 - r_1}\right), \qquad s(x) = x^3(10 - 15x + 6x^2) . \label{eq:imaginary-time-fade} $$

$f$ is 1 up to $r_1$ and 0 from $r_2$ on. $s$ has two zero derivatives at both ends, so $f$ joins its
ends with two continuous derivatives and the energy has no step where a centre crosses the window
(`ferric-mp2/src/cutoff.rs::smoothstep`). The setting is `lr_propagator = [r1, r2]` in Å. The window 8 to 10 Å is the measured choice.

**What it approximates.** $\mathbf Y_i$ keeps the terms $j$ with $f(R_{ij}) > 0$, so it holds the fit
coefficients of the orbitals within $r_2$ of $i$ only. The response function omits the part of the
sum in which the hole on $i$ comes from an orbital farther than the fade. Write the cut factor as
$\tilde{\mathbf Y}_i = \mathbf Y_i - \delta\mathbf Y_i$, with $\delta\mathbf Y_i$ the omitted terms. The change of $\boldsymbol\chi$ is
$-4\sum_i(\mathbf Y_i\,\delta\mathbf Y_i^{\mathsf T} + \delta\mathbf Y_i\,\mathbf Y_i^{\mathsf T}) + 4\sum_i\delta\mathbf Y_i\,\delta\mathbf Y_i^{\mathsf T}$,
first order in the omitted part. With the window wide enough to hold every pair, $f = 1$ and the
dense response is returned: the test `a_wide_local_response_is_the_dense_response` checks it to
$10^{-9}$ Ha.

**How far the window can be pulled in** depends on the interaction and the basis, so here is a second measurement,
with the whole Coulomb interaction and a global fit: octane, 6-31G with cc-pVDZ-RI, carbon 1s frozen, 12 times, in
numpy (`examples/python/imaginary_time_rpa_from_blocks.py`). The energy against the same numpy route with no fade:

| Fade window, Å | Mean orbitals within reach, of 25 | Error, µEh |
|---|---|---|
| 2 to 4 | 14.2 | $+153.4$ |
| 4 to 6 | 20.4 | $+0.76$ |
| 6 to 8 | 23.5 | $-0.025$ |
| 8 to 10 | 25.0 | $-0.004$ |

Beyond 6 Å the largest $|O_{ij}|$, relative to $\sqrt{O_{ii}O_{jj}}$, is $9\times10^{-4}$ at $\tau = 1$, $4\times10^{-3}$ at
$\tau = 3$ and $2\times10^{-2}$ at $\tau = 8$. The propagator spreads with $\tau$, but at long times $\mathbf Y_i$ is small,
because it also carries the decay with the gap.

**Why on the half propagator.** $\tilde{\mathbf O}$ enters $\mathbf Y_i$, and $\boldsymbol\chi$ is then still a sum of
squares, positive semidefinite whatever $f$ is. Cutting the whole propagator,
$f(R)\,[\mathbf O\mathbf O^{\mathsf T}]_{ij}$, would not keep that: a truncated exponential can
have a negative eigenvalue.

> **Verified equation @eq:imaginary-time-fade** · the fade is smooth and keeps $\boldsymbol\chi$ positive
>
> $1 - s$ is 1 and 0 at the ends and its first two derivatives vanish there, symbolically. On a chain
> of 12 sites, $\tilde{\mathbf O}\tilde{\mathbf O}^{\mathsf T}$ with the cut on $\mathbf O$ has no negative eigenvalue, and the cut on
> $\mathbf O\mathbf O^{\mathsf T}$ has one.
>
> | | |
> |---|---|
> | Proof | `scripts/lr_local_fit_sympy.py`, checks `fade-smooth`, `positive` |
> | Negative control | the runner changes a coefficient of $s$, and cuts the whole propagator |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/lr_local_response.rs::{fade,plan}`, `ferric-mp2/src/cutoff.rs::smoothstep` |
> | Code test | `no_step_where_atoms_cross_the_propagator_fade` in `crates/ferric-rpa/tests/rs_mp2_rpa_local_fit.rs` |
>
> <!-- verified: id=rsrpa.imaginary-time.fade; script=scripts/lr_local_fit_sympy.py; claim=fade-smooth; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/lr_local_response.rs::{fade,plan},ferric-mp2/src/cutoff.rs::smoothstep; rust_test=ferric-rpa/tests/rs_mp2_rpa_local_fit.rs::no_step_where_atoms_cross_the_propagator_fade; registry=rs-mp2-rpa-imaginary-time -->

**Measured error of the fade.** The fade alone is measured on top of the dense response of the
same local fit (straight alkanes, def2-SVP, def2-svp-rifit, frozen core, erf 0.673 Å$^{-1}$,
`lr_aux_threshold` 1e-2, fit 4 to 7 Å, fade 8 to 10 Å). In µEh, dRPA and $\delta$:

| Chain | dRPA | $\delta$ |
|---|---|---|
| C8 | $-0.0033$ | $+0.0013$ |
| C12 | $-0.0107$ | $+0.0044$ |

The fade alone at C12, 0.0107 µEh, is more than two orders of magnitude below the error of the whole route at C16, 3.5 µEh
(section @sec:imaginary-time-measured).

## The local fit {#imaginary-time-fit}

The factor of the long range is $\mathbf b = \mathbf F\mathbf B$ in the uncut route, since $\mathbf b = \mathbf F\mathbf V\,\mathbf V^{-1}\mathbf B$. Each
column block of $\mathbf V^{-1}\mathbf B$ belongs to one occupied orbital. The local fit replaces it, for each
Boys-localized orbital $i$, by the penalty fit of section @sec:lmp2-robust-local-fit with the
erf metric of the small set:

$$ \mathbf c_i = \mathbf g\,(\mathbf g\mathbf V\mathbf g + u\mathbf V_0)^{-1}\mathbf g\,\mathbf B_i, \qquad \mathbf b_i = \mathbf F\mathbf V\,\mathbf c_i = \mathbf W\mathbf c_i . \label{eq:imaginary-time-fit} $$

The shells of the set within $r_1$ of the centre of $i$ are fitted whole ($u = 0$), those beyond $r_2$ are
absent ($u = 1$, $g = 0$, coefficient 0), and between the two the penalty $u = s^2$ rises
smoothly. The window is `lr_local_fit = [r1, r2]` in Å. A window of 4 to 7 Å is the measured choice. $\mathbf V_0$ is $\mathbf V$ without the elements between different
shells, so the diagonal shell blocks of the fit matrix are those of $\mathbf V$.

Three limits fix the equation. With $u = 0$ everywhere it is $\mathbf c_i = \mathbf V^{-1}\mathbf B_i$ and
$\mathbf V\mathbf c_i = \mathbf B_i$, so a window that holds the whole set returns $\mathbf F\mathbf B$ (the test
`a_window_that_holds_every_shell_is_the_global_fit`, $10^{-9}$ Ha). A shell with $u = 1$ drops out and
the rest is fitted alone. The diagonal blocks of the fit matrix are those of $\mathbf V$ whatever $u$ is.

> **Verified equation @eq:imaginary-time-fit** · the three limits of the penalty fit
>
> On a symmetric $3 \times 3$ metric with symbolic entries: at $u = 0$, $\mathbf c = \mathbf V^{-1}\mathbf B$ and $\mathbf V\mathbf c = \mathbf B$; the
> diagonal block of $\mathbf g\mathbf V\mathbf g + u\mathbf V_0$ is $V_{PP}$; at $u = 1$ for one shell, its coefficient is 0 and the others are the fit on
> the remaining shells.
>
> | | |
> |---|---|
> | Proof | `scripts/lr_local_fit_sympy.py`, checks `fit-global`, `fit-block`, `fit-outside` |
> | Negative control | the runner adds the unit matrix to the fit matrix, replaces $\mathbf V_0$ by the unit matrix, and lets the outside shell keep half of its weight |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/lr_local_fit.rs::with_local_fit`, `ferric-mp2/src/local_fit_factor.rs::{LocalFit,dress}` |
> | Code test | `a_window_that_holds_every_shell_is_the_global_fit` in `crates/ferric-rpa/tests/rs_mp2_rpa_local_fit.rs` |
>
> <!-- verified: id=rsrpa.imaginary-time.fit; script=scripts/lr_local_fit_sympy.py; claim=fit-global; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/lr_local_fit.rs::with_local_fit,ferric-mp2/src/local_fit_factor.rs::{LocalFit,dress}; rust_test=ferric-rpa/tests/rs_mp2_rpa_local_fit.rs::a_window_that_holds_every_shell_is_the_global_fit; registry=rs-mp2-rpa-imaginary-time -->

Both terms of $\delta$ read the same $\mathbf b$, so the error of the fit is in
$E_{\mathrm{dRPA}}[\mathrm{lr}]$ and in $2E_{\mathrm{OS}}[\mathrm{lr}]$ and largely cancels in their difference
(section @sec:small-set-error). With `lr_local_fit` alone, the occupied index of $\mathbf b$ is rotated back to the canonical orbitals,
$\mathbf t = \mathbf C_{\mathrm{can}}^{\mathsf T}\mathbf S\mathbf C_{\mathrm{loc}}$, and the dense route of
section @sec:drpa-three-ways runs on it. With `lr_propagator` as well, the localized $\mathbf c_j$ go straight into
(@eq:imaginary-time-y-loc), and the second-order term of section @sec:imaginary-time-frequencies is that of the same $\boldsymbol\chi$.

## Back to frequencies {#imaginary-time-frequencies}

At each frequency $\omega_m$ the weights of (@eq:imaginary-time-expsum) combine the $K$ sums
$\mathbf S_k$ of the coefficients into $\mathbf T_m = \sum_k g_k(\omega_m)\,\mathbf S_k$, and

$$ \mathbf\Pi(i\omega_m) = 4\,\mathbf W\mathbf T_m\mathbf W^{\mathsf T} . $$

The ring and its second-order term follow from the eigenvalues $\lambda$ of $\mathbf\Pi$ as in the dense route of section @sec:drpa-three-ways-imaginary-frequency:

$$ E_{\mathrm{dRPA}}[\mathrm{lr}] = \frac{1}{2\pi}\sum_m w_m\sum_\xi\big[\ln(1 + \lambda_\xi) - \lambda_\xi\big], \qquad 2E_{\mathrm{OS}}[\mathrm{lr}] = -\frac{1}{2\pi}\sum_m w_m\,\frac12\sum_\xi\lambda_\xi^2 . \label{eq:imaginary-time-second} $$

The second-order term is the $n = 2$ term of the series of the logarithm, $-\tfrac12\operatorname{tr}\mathbf\Pi^2$, which integrates to
$2E_{\mathrm{OS}}$ (section @sec:drpa-three-ways-imaginary-frequency). It comes from the same $\mathbf\Pi$ as the ring. A mismatch between
two routes cannot enter it.

Check on one mode with gap $\Delta$ and $K = 2b^2$: $\Pi = 2K\Delta/(\omega^2 + \Delta^2)$, the integral of $\ln(1 + \Pi) - \Pi$ over $2\pi$ is
$\tfrac12(\Omega - \Delta - K)$ with $\Omega = \sqrt{\Delta(\Delta + 2K)}$, the plasmon form.

> **Verified equation @eq:imaginary-time-second** · the frequency route is the time route, with its second-order term
>
> On the exact-rational case of the box above, symbolic in $\omega$: the cosine transform of
> $\boldsymbol\chi(\tau)$ is $\mathbf\Pi(i\omega)$ with the prefactor 4. The integral of $-\tfrac12\operatorname{tr}\mathbf\Pi^2$ over
> $\omega$ divided by $2\pi$ is $-2\sum_{ia,jb}(ia|jb)^2/(\Delta_{ia} + \Delta_{jb})$. For one mode the ring is
> $\tfrac12(\Omega - \Delta - K)$ (mpmath, three cases).
>
> | | |
> |---|---|
> | Proof | `scripts/lr_local_fit_sympy.py`, checks `frequency-time`, `second-order`, `one-mode-ring` |
> | Negative control | the runner halves the prefactor of $\boldsymbol\chi(\tau)$, doubles the second-order term, and drops the $2$ of $2\pi$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/lr_local_response.rs::{frequency_terms,log_dets}` |
> | Code test | `the_ring_alone_is_the_ring_of_the_run` in `crates/ferric-rpa/tests/rs_mp2_rpa_local_fit.rs` |
>
> <!-- verified: id=rsrpa.imaginary-time.second-order; script=scripts/lr_local_fit_sympy.py; claim=frequency-time; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/lr_local_response.rs::{frequency_terms,log_dets}; rust_test=ferric-rpa/tests/rs_mp2_rpa_local_fit.rs::the_ring_alone_is_the_ring_of_the_run; registry=rs-mp2-rpa-imaginary-time -->

## The time grid and its error bound {#imaginary-time-grid}

The excitation energies of the problem lie in $[d_{\min}, d_{\max}]$, from the lowest virtual
minus the highest occupied to the highest virtual minus the lowest active occupied. The grid
depends on this range and on the frequencies of the run, not on the orbitals. The times are found by
least squares on the relative error $|\Delta|\,d$ of the exponential sum over a log-spaced set of 400 gaps in the range
and over all frequencies. The error between two of these gaps is not looked at, so the largest one is that of the set and not a
proved bound for every gap. The error at a frequency is weighted by the sensitivity of the energy to the kernel
there, the weight of the quadrature node times the largest kernel. The weights
$g_k(\omega_m)$ come from a linear least squares at each frequency for the times of the moment, and the times from a
Levenberg-Marquardt search. `time_grid` starts at 12 times and adds two until the largest relative error is
below $3\cdot10^{-5}$ (`KERNEL_BOUND`). Above 30 times it refuses the run with the range and the error in the message.
The number of times and the error are printed with the windows of the run (`imaginary-time grid: 12 times, kernel error ...`) and
carried in the certificate and the run log (`local_long_range`). The chains of section @sec:imaginary-time-measured need 12 times.

**The printed error is weighted.** The error `kernel_error` (the bound above) is not the plain $|\Delta|\,d$. The target of each
frequency $\omega_m$ is scaled by $s_m/s_{\max}$ with $s_m = w_m \max_d d/(d^2 + \omega_m^2)$, the weight of the node times the
largest kernel there, so that `kernel_error` is the largest of $(s_m/s_{\max})\,|\Delta_m(d)|\,d$. At the heaviest frequency it is the
relative error itself. A frequency of less weight can have a relative error larger by $s_{\max}/s_m$, which enters the energy
with that weight. The bound $\epsilon$ in the next paragraph is the relative error of the frequency it is read at.

**What the bound means.** If $|\Delta(d)|\,d \le \epsilon$ at every gap $d$ of the molecule for the error $\Delta(d)$ of the sum, which
the set of 400 gaps makes likely but does not prove, then
$-\epsilon/d \le \Delta(d) \le \epsilon/d$ for each gap. Every pair adds a positive outer product, so the error
of $\mathbf\Pi$ is bounded in the order of positive matrices by the static response:

$$ -\epsilon\,\mathbf\Pi(0) \preceq \delta\mathbf\Pi(i\omega) \preceq \epsilon\,\mathbf\Pi(0), \qquad \mathbf\Pi(0) = 4\sum_{ia}\frac{\mathbf b_{ia}\mathbf b_{ia}^{\mathsf T}}{\Delta_{ia}} . \label{eq:imaginary-time-bound} $$

So an eigenvalue of $\mathbf\Pi(i\omega)$ moves by at most $\epsilon$ times the largest eigenvalue of $\mathbf\Pi(0)$ (Weyl), and the error of the energy is, to first order,
that times the derivative $-\lambda/(1 + \lambda)$ of the integrand, summed over the weighted frequencies.

**The ridge.** The exponentials of the grid are nearly dependent, and an unregularized least squares gives weights
of very different signs and large size, whose sum cancels. Rows $10^{-7}\,\mathbf 1$ are added to the least squares
(`RIDGE`, relative to the scaled kernel, whose size is 1). They keep the weights small at the price of a
somewhat larger error of the fit, which the bound above then counts. The check below prints both.

> **Verified equation @eq:imaginary-time-bound** · the error of the sum bounds the error of $\mathbf\Pi$
>
> For 20 random sets of 40 pairs and 6 auxiliary functions and an error with $|\Delta|\,d \le \epsilon$, both $\epsilon\,\mathbf\Pi(0) \mp \delta\mathbf\Pi$ are
> positive semidefinite. A ridge of $10^{-7}$ makes the largest weight of 16 geometric times smaller by more than a factor of 100
> (see the box on the kernel).
>
> | | |
> |---|---|
> | Proof | `scripts/lr_local_fit_sympy.py`, checks `grid-bound`, `exp-sum` |
> | Negative control | the runner makes the error three times larger than the bound |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/time_quadrature.rs::{time_grid,fixed_time_grid}` |
> | Code test | `a_small_gap_adds_times_and_a_bad_range_is_refused` in `crates/ferric-rpa/src/time_quadrature.rs` |
>
> <!-- verified: id=rsrpa.imaginary-time.grid-bound; script=scripts/lr_local_fit_sympy.py; claim=grid-bound; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/time_quadrature.rs::{time_grid,fixed_time_grid}; rust_test=ferric-rpa/src/time_quadrature.rs::a_small_gap_adds_times_and_a_bad_range_is_refused; registry=rs-mp2-rpa-imaginary-time -->

## The two cuts of the integrals {#imaginary-time-cuts}

The integrals $(P|ia)$ of the fit are made only for the functions $P$ of the fit domain of $i$, by the
aux-major pass of the integral-direct local MP2 (`ferric-mp2/src/lmp2_direct/fit_strips.rs::fit_strips`). Per auxiliary atom
only the occupieds whose domain holds it are transformed, only the shell triples that have an AO shell of
their supports are evaluated, and the values go straight into the rows of the domains. The array of all
auxiliary functions times all occupieds and virtuals is never held.

Two cuts are fixed in `ferric-rpa/src/lr_local_fit.rs::STRIP_CUTS`. A part of an orbital on an atom whose norm is below
$10^{-7}$ is not read, and a shell triple whose Schwarz bound is below $10^{-9}$ is not evaluated. Both are
smooth switches of the integral-direct code. They are far below what a large fitting set needs because the metric of a small set has
small eigenvalues, which amplify the error of an integral: with the cuts $10^{-5}$ and $10^{-6}$, a window that held every
shell was off by 22 $\mu$Ha in octane at `lr_aux_threshold` $10^{-4}$, and $\delta$ by 23 and 175 $\mu$Ha at $10^{-6}$ and $10^{-7}$ (omega 0.42 Å$^{-1}$,
one frozen 1s orbital per carbon). With $10^{-7}$ and $10^{-9}$ the window that holds every shell is the global fit to $10^{-9}$ Ha at
`lr_aux_threshold` $10^{-2}$, $10^{-4}$, $10^{-6}$ and $10^{-7}$ (`a_wide_window_is_the_global_fit_at_small_thresholds`, butane at all four, octane
measured to $10^{-13}$ Ha). At C12 the cuts move the ring and $\delta$ by less than $10^{-12}$ Ha
(`the_cuts_of_the_fit_integrals_are_below_1e_8_ha` holds both below $10^{-8}$ Ha). With both
set to zero the pass reproduces the uncut integrals to rounding (an element test on random coefficients).

## The algorithm {#imaginary-time-algorithm}

With $d$ functions in a fit domain, $m_i$ functions in the reach of orbital $i$ (the union of the domains of the $p_i$ orbitals
within the fade), $K$ times and $J$ frequencies. At fixed windows $d$, $m_i$ and $p_i$ do not grow with the molecule, while
$n$, $n_o$ and $n_v$ grow with its length $N$.

| Step | Work | Operations | Growth | Code |
|---|---|---|---|---|
| 1 | Boys localization of the active occupieds, $\mathbf F_{oo}$ | $n_o^3$ per sweep | $N^3$, small prefactor | `with_local_fit` |
| 2 | metric $\mathbf V$ of the small set, factor $\mathbf F$, $\mathbf W = \mathbf F\mathbf V$ | $n^3$ | $N^3$, small prefactor | `ferric-mo/src/omega_ri.rs::fit_dressing` |
| 3 | integrals $(P\mid ia)$ on the fit domains | $n_o\,d\,n_v$ elements, a fixed work each | $N^2$ | `fit_strips` |
| 4 | fit coefficients, one solve per orbital | $n_o(d^3 + d^2 n_v)$ | $N^2$ | `LocalFit::new` |
| 5 | time grid | fixed grid of 400 gaps, $K$ exponentials | independent of $N$ | `time_grid` |
| 6 | propagators $\tilde{\mathbf O}_k$ of all times | $\approx 2Kn_o^3$ | $N^3$, small prefactor | `propagators` |
| 7 | $\mathbf Y$ of a block of 16 orbitals, one product per segment of aux functions | $\approx 2K\,n_o\,p\,d\,n_v$ | $N^2$ | `TimeWork::block_products` |
| 8 | $\mathbf Y_i\mathbf Y_i^{\mathsf T}$, one symmetric rank-$n_v$ product per orbital and time | $K\,n_o\,m^2 n_v$ | $N^2$ | `TimeWork::time_sum` |
| 9 | add each product into $\mathbf S_k$ | $K\,n_o\,m^2$ additions | $N$ | `TimeWork::scatter` |
| 10 | per frequency: $\mathbf T_m = \sum_k g_k\mathbf S_k$ ($2Kn^2$), $\mathbf\Pi = 4\mathbf W\mathbf T_m\mathbf W^{\mathsf T}$ ($\approx 4n^3$), eigenvalues of $\mathbf\Pi$ ($O(n^3)$) | $J\,(4n^3 + O(n^3))$ | $N^3$, small prefactor | `frequency_terms` |
| 11 | ring and second-order term from the eigenvalues | $J\,n$ | $N$ | `log_dets` |

The uncut route costs of the order of $n^2 n_o n_v$ in its fit and $J\,n^2 n_o n_v$ in its dRPA, which is $N^4$. Steps 7 and 8 carry
the virtual index $n_v$ in every product and do not shrink with the molecule, so the local route is $N^2$ at best.
Steps 1, 2, 6 and 10 are cubic in $N$. The counted operations of the whole local route grow more slowly than that in the measured range
(section @sec:imaginary-time-measured).

One worker makes the whole matrix $\mathbf S_k$ of one time and no sum over times is held per worker, so the
bits do not depend on the thread count (the test `the_local_response_has_the_same_bits_at_any_thread_count`). The orbitals
are ordered along the principal axis of their centres and taken in blocks of 16. The
coefficients are stored once per segment (a run of auxiliary functions that exactly the same orbitals are
fitted on, usually the functions of one atom) as a matrix with the orbitals of the segment as rows, so that $\mathbf Y$ of a
block is one product $\tilde{\mathbf O}_k[\text{block}, J_s]\,\mathbf C_s$ per segment, with the virtual factor applied when the rows are gathered.

## What is measured {#imaginary-time-measured}

Single runs, 6 threads, memory budget 9 GB, straight alkanes, def2-SVP with def2-svp-rifit,
`lr_aux_threshold` 1e-2, erf $\omega = 0.673$ Å$^{-1}$, one frozen 1s orbital per carbon, local fit 4 to 7 Å,
fade 8 to 10 Å, 12 times. "Local" is the route of this section. "Uncut" is the same small set with the
global fit and the dense response. The SCF before it (minutes at C48, exact J/K) and the MP2 half are not in these times.
Seconds, fit / dRPA / sum:

| Chain | Local, s | Uncut, s | Local, Gflop |
|---|---|---|---|
| C16 | 0.5 / 0.5 / 1.0 | 0.3 / 0.3 / 0.6 | 26.5 |
| C24 | 1.1 / 1.0 / 2.1 | 1.1 / 1.3 / 2.4 | 89.9 |
| C32 | 2.2 / 2.0 / 4.2 | 3.4 / 3.5 / 6.9 | 193.0 |
| C48 | 6.1 / 5.3 / 11.4 | 10.5 / 15.3 / 25.8 | 520.2 |

The local route is slower at C16, about even at C24 and faster from C32 on, in the fit and in the dRPA part. At C48 it is
2.3 times faster in the sum. From C32 to C48 the sum grows as $N^{2.5}$ for the local route and as $N^{3.3}$ for the uncut
one, and the counted operations of the local route as $N^{2.4}$.

Error of the local route against the uncut one, local minus uncut, in µEh, dRPA / $\delta$ (with
$\delta = E_{\mathrm{dRPA}}[\mathrm{lr}] - 2E_{\mathrm{OS}}[\mathrm{lr}]$, the part that enters the energy):

| Chain | dRPA | $\delta$ |
|---|---|---|
| C16 | $+3.5$ | $-0.13$ |
| C24 | $+5.8$ | $-0.24$ |
| C32 | $+8.1$ | $-0.35$ |
| C48 | $+12.7$ | $-0.57$ |

The error grows linearly with the length, by about 0.22 to 0.26 µEh of dRPA per carbon atom: each
orbital adds an error of the same size. The fade alone is 0.0107 µEh at C12 (section
@sec:imaginary-time-fade), so the error is that of the fit window. The error of the ring and the error of its second-order term have opposite signs, and the
energy sees $\delta$: 0.57 µEh of the 12.7 at C48.

Tests of the code: a window that holds every shell and a fade that holds every pair give the dense numbers to $10^{-9}$ Ha, the
energy has no step where an atom crosses either window, and the response has the same bits on any number of threads. The
proof script checks the identities of this section on small exact cases and each check turns red under the mutation
named in its box.

## The whole Coulomb interaction {#imaginary-time-full-range}

Nothing in the response function refers to the range of the interaction. The interaction enters through
$(P\mid ia)$ and the metric $\mathbf V$, and the equations hold for any positive operator. With the Coulomb
operator, the full fitting set and no $\delta$ they give the full-range dRPA energy of section
@sec:drpa-three-ways (`ferric-rpa/src/imaginary_time.rs::imaginary_time_rpa_on`; `run_imaginary_time_rpa`,
`[mp2] rpa_route = "imaginary-time"`).

Without a window the occupied orbitals stay canonical, the coefficients are the global factor $\mathbf B$ in place of the
local fit, and $\mathbf W = \mathbf 1$. The time grid is then the only error. The full-range energy is about ten times a long-range one, so this route
asks for a kernel error of $10^{-6}$ (`FULL_RANGE_TARGET`); a range of gaps too wide for it with 30 times keeps the best grid below `KERNEL_BOUND`, and the output prints the error reached. With `local_fit` the penalty fit of
section @sec:imaginary-time-fit is made with the Coulomb metric, and `propagator` is the fade of section @sec:imaginary-time-fade.

**The fit window has to be wider** than the 4 to 7 Å of the long range. Octane, def2-SVP with def2-svp-rifit, one frozen 1s orbital per
carbon, against the log-determinant route (dRPA $-1.40948$ Ha):

| Fit window, Å | Error, µEh |
|---|---|
| 4 to 7 | $+25.07$ |
| 6 to 9 | $+2.21$ |
| 8 to 11 | $+0.10$ |
| 6 to 9, and fade 8 to 10 | $+2.20$ |

There is no second-order term to cancel part of the error here: the whole ring energy is the result.

**Work and time.** Straight alkanes with the same settings, windows 6 to 9 and 8 to 10 Å. The operations of the local route
at C16 and C24 are counted by the run. The others are formulas evaluated with the number of orbitals and functions inside the windows of the geometry:

| Chain | Log-determinant, Gflop | Local, Gflop | Local minus log-determinant, µEh |
|---|---|---|---|
| C16 | 987 | 468 | $+8.8$ |
| C24 | 4818 | 1673 | $+15.4$ |
| C32 | 14986 | 3403 | $+22.0$ |
| C48 | 74090 | 9832 | not run |

Fewer operations are not yet less time: the local route does many small products, and up to C32 it took about as long as
the log-determinant (single runs, 6 threads, on a machine shared with other jobs). Longer chains are not timed. The error grows by about 0.6 to 0.7 µEh per carbon. The products of section @sec:imaginary-time-algorithm are the same, but the full set has about four times as many
functions as the small one, so the determinants ($J\,(4n^3 + O(n^3))$, step 10) weigh more.

The tests in `crates/ferric-rpa/tests/imaginary_time.rs` compare the route without windows with the log-determinant
(water with and without a frozen core, NH$_3$, benzene, N$_2$ with every electron), wide windows with the route without windows, and the two windows on octane.

## Limits {#imaginary-time-limits}

- **All canonical virtuals stay.** Every $\mathbf Y_i$ has $n_v$ columns, and $n_v$ grows with the
  molecule, so the cost cannot fall below $N^2$ here. A local virtual space would be a separate method. The
  atomic-orbital form of the same time sum, section @sec:laplace-ao-chi0, carries both indices as sparse density matrices. It is not built.
- **Erf and closed shells only** for the long range; the Coulomb form is closed-shell too. The terf long range, `mixed-rings`, an open-shell reference and `[local]` are refused by name.
  `lr_propagator` without `lr_local_fit` is refused, and `lr_local_fit` without `lr_aux_threshold` too.
- **Straight chains were measured.** The windows hold a fixed number of orbitals and functions in a chain. In a compact
  molecule of the same number of atoms more orbitals lie within 7 and 10 Å of each one, so $d$, $m_i$ and $p_i$ are
  larger, and the crossover moves to larger molecules. For chains the local route is faster from about
  24 carbons. For a compact molecule it is not measured.
- **The error grows with the number of orbitals.** It is linear in the length (table above). It was measured at one pair of
  windows only, 4 to 7 Å for the fit and 8 to 10 Å for the fade. The dependence on the windows is not tabulated here.
- **A gap is needed.** $\mu$ lies between the HOMO and the LUMO, and the grid needs $0 < d_{\min}$. The run stops with an
  error for a reference without a gap, and for a response function with an eigenvalue at or below $-1$.
- **The grid may need more than 12 times.** A small gap or a wide range of energies adds times, up to 30, and
  then the run is refused with the range and the error.

## Difference from the Laplace form {#imaginary-time-laplace}

Section @sec:laplace-ao-chi0 writes the same kernel as a Laplace transform, $\Delta/(u^2 + \Delta^2) = \int_0^\infty e^{-\Delta t}\cos(ut)\,\mathrm dt$, and
the dielectric matrix as a sum over minimax-Laplace nodes. The identities are the same. The two differ in the following.

| | section @sec:laplace-ao-chi0 | this section |
|---|---|---|
| nodes and weights | minimax-Laplace nodes for $1/x$ on the gap range, weights $4w_l\cos(ut_l)$ | times and weights fitted to the kernel and to the frequencies of the run, with a printed error |
| high frequencies | falls back to the dense kernel where $u\,t_{\max} > \pi/2$ | no fallback: the weights belong to each frequency |
| orbitals | canonical, $\mathbf X^{(l)}$ with all pairs | localized occupieds, the propagator $e^{(\mathbf F_{oo} - \mu)\tau/2}$ with its off-diagonal elements, cut by a fade |
| fit | global fit in the large set | local fit in the small set |
| what is saved | nothing in the molecular-orbital form; the saving needs AO sparsity, not built | the sum over $i$ restricted to orbitals within the fade, $N^2$ in the measured range |
| entry | `run_laplace_rpa`, `rpa_route = "laplace"` | `lr_local_fit`, `lr_propagator` of `rs-mp2-rpa`; `run_imaginary_time_rpa`, `rpa_route = "imaginary-time"` |

## Sources

| Source | Used for |
|---|---|
| section @sec:drpa-three-ways | the response function, the log-determinant, the second-order term |
| section @sec:laplace-ao-chi0 | the Laplace form of the kernel; Kaltak, Klimeš and Kresse, J. Chem. Theory Comput. 10, 2498 (2014), cited there |
| section @sec:small-set | the small fitting set and the error of the long range |
| section @sec:lmp2-robust-local-fit | the penalty fit and its window |
| `scripts/lr_local_fit_sympy.py` | the verified boxes |
| `examples/python/imaginary_time_rpa_from_blocks.py` | the time grid, the sum of squares and the fade in numpy on ferric's integrals |
