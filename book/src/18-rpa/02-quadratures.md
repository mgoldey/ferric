# Imaginary-frequency quadratures {#quadratures}

<!-- status: ready; registry: pdep-rpa -->

The frequency form of the RPA energy (@eq:drpa-three-ways-4) is an integral over the whole
half-line $u \in [0, \infty)$. The integrand is smooth, largest near
$u = 0$, changes on the scale of the orbital-energy gaps, and falls as
$u^{-4}$ at large $u$ (section @sec:drpa-three-ways-imaginary-frequency). Each node costs one dielectric
matrix and one factorization, so the grid has to capture the integral with
a few dozen points or fewer. Every frequency-route RPA energy in ferric (sections
@sec:drpa-three-ways, @sec:pdep, @sec:open-shell-dielectric), the GW self-energy and the dynamic polarizabilities use
the grids of this section.

The plan: the grids mapped from a finite interval (@sec:quadratures-rule), the
elliptic rule that follows the orbital energies and carries an error estimate
(@sec:quadratures-elliptic), the defaults and how they were chosen
(@sec:quadratures-defaults), then anchors and sources.

| Symbol | Meaning | Code name |
|---|---|---|
| $u$ | imaginary frequency, Hartree | `omega` in the code |
| $u_k, w_k$ | nodes and weights; $w_k$ includes the Jacobian | `freqs`, `weights` |
| $u_0$ | scale of the map, Hartree | `u0` |
| $n$ | number of nodes | `n_points` |
| $[a, b]$ | interval holding the excitation energies, Hartree | `RangeEstimate::range` |
| $\eta$ | largest relative error of the elliptic rule on $[a, b]$ | `EllipticRule::error_bound`, `RangeEstimate::relative_error` |

The code names the imaginary frequency `omega`. The book writes $u$, so that
$\omega$ stays the range-separation parameter (chapter @sec:notation, section @sec:notation-attenuated-coulomb-operators).

| Entry point | Location |
|---|---|
| Rust | `ferric-rpa/src/quadrature.rs::build_quadrature`; `ferric-quadrature/src/frequency.rs::{gauss_legendre_nodes,chebyshev_tan_nodes}`, `ferric-quadrature/src/gauss_legendre.rs::gauss_legendre`, `ferric-quadrature/src/elliptic.rs::EllipticRule` |
| CLI | `[rpa] quadrature`, `n_quad`, `u0` |
| Python | `quadrature=`, `n_quad=`, `u0=` of `run_pdep_rpa`, `run_gw` and the other frequency-route functions; `elliptic_quadrature(n_quad, emin, emax)` returns the nodes, weights and bound, `gauss_legendre(n)` and `gauss_legendre_frequency(n, u0)` the Gauss–Legendre rule on $[-1, 1]$ and on $[0, \infty)$ |

## The rule {#quadratures-rule}

$$ \int_0^\infty f(u)\,du \approx \sum_{k=1}^{n} w_k\,f(u_k), \qquad E_c = \frac{1}{2\pi}\sum_k w_k\,S(u_k) . \label{eq:rpa-quad-mapped-weights} $$

A Gaussian rule lives on a finite interval. The three grids of this section map a rule on
$x \in (-1, 1)$ to $u \in (0, \infty)$ and multiply each weight by the
Jacobian $du/dx$ at its node. The weights returned by `build_quadrature`
already carry that Jacobian. `build_quadrature` picks the grid with a `match`
on `QuadratureConfig.scheme`, a `QuadratureScheme`; the configuration string
is parsed by `ferric-rpa/src/config.rs::QuadratureScheme` (its
`parse_config_str`), which accepts the forms in the first column below,
case-insensitive, and returns an error for any other string instead of
falling back to Gauss–Legendre.

| Scheme (`[rpa] quadrature`) | Nodes | Weights | Function |
|---|---|---|---|
| Gauss–Legendre (`gauss-legendre`, `gl`) | $u_k = u_0\,\dfrac{1 + x_k}{1 - x_k}$, $x_k$ Gauss–Legendre on $(-1, 1)$ | $w_k^{\mathrm{GL}}\,\dfrac{2u_0}{(1 - x_k)^2}$ | `gauss_legendre_nodes` |
| MiniMax (`minimax`, `mm`) | Gauss–Legendre map with $u_0 = 0.3$ ($n \le 8$), 0.4 ($9 \le n \le 16$), 0.5 ($n > 16$); the user $u_0$ is ignored | as Gauss–Legendre | `build_quadrature`, `tabulated_u0` |
| Chebyshev–Tan (`chebyshev-tan`, `chebyshev`, `ct`) | $u_k = u_0\tan\big(\pi(1 + x_k)/4\big)$, $x_k = \cos\theta_k$, $\theta_k = \pi k/(n+1)$ | $\dfrac{\pi}{n+1}\sin\theta_k\,\dfrac{u_0\pi}{4}\sec^2\!\Big(\dfrac{\pi(1 + x_k)}{4}\Big)$ | `chebyshev_tan_nodes` |

**The Gauss–Legendre map.** Differentiate $u = u_0(1 + x)/(1 - x)$ by the
quotient rule: $du/dx = u_0\big[(1 - x) + (1 + x)\big]/(1 - x)^2 = 2u_0/(1 - x)^2$.
The midpoint $x = 0$ maps to $u = u_0$.
The rule on $(-1, 1)$ comes from
`ferric-quadrature/src/gauss_legendre.rs::gauss_legendre`: Newton's method on
the three-term recurrence of the Legendre polynomial $P_n$, started from
$x^{(0)} = \cos\big(\pi(4i + 3)/(4n + 2)\big)$ for the $i$-th root. The
weight is $w^{\mathrm{GL}} = 2/\big((1 - x^2)P_n'(x)^2\big)$, which at a root
equals $2(1 - x^2)/\big(nP_{n-1}(x)\big)^2$. The last two steps and the weight
use twice the working precision, because the rounding of the recurrence would
otherwise cost the weights two to three digits at 50 points. The nodes are then
the exact ones rounded to double. The Gauss–Legendre nodes are
symmetric about $x = 0$, so half of the nodes lie below $u_0$ and half
above. $u_0$ is the frequency that splits the grid in two.

The mapped rule integrates exactly every $f$ whose pull-back
$f(u(x))\,du/dx$ is a polynomial in $x$ of degree $\le 2n - 1$. An example
is $f(u) = x(u)^m\,2u_0/(u + u_0)^2$ with $x(u) = (u - u_0)/(u + u_0)$: since
$1 - x = 2u_0/(u + u_0)$, $du/dx = (u + u_0)^2/(2u_0)$ and the pull-back is
$x^m$, integrated exactly for $m \le 2n - 1$. Check the
tail. Near $x = 1$, $u \approx 2u_0/(1 - x)$, and the pull-back of an
integrand falling as $u^{-4}$ is proportional to $(1 - x)^2$. It goes to
zero smoothly at the end of the interval, so the mapped rule meets no
singularity at $x = 1$.

**MiniMax** is not a minimax grid. It is the Gauss–Legendre map with $u_0$
taken from the three values of
`ferric-rpa/src/quadrature.rs::tabulated_u0`; their origin is not
documented. The name is kept because it is the configuration string. The
minimax grids ferric does have are the Laplace grids of section
@sec:laplace-mp2-quadrature, which the Laplace $\chi_0$ backend of section
@sec:laplace-ao-chi0 uses. The configured $u_0$ is
not read: `QuadratureScheme::honours_u0` is false for MiniMax, and callers
use it to warn instead of dropping a user setting silently.

**Chebyshev–Tan** (Eshuis, Yarkony and Furche, J. Chem. Phys. 132, 234114 (2010)) starts from Chebyshev
nodes of the second kind. Its weight is the Chebyshev-2 weight
$\frac{\pi}{n+1}\sin^2\theta_k$, times $1/\sqrt{1 - x_k^2} = 1/\sin\theta_k$,
times the Jacobian $\frac{u_0\pi}{4}\sec^2\frac{\pi(1 + x_k)}{4}$.
Substitute $x = \cos\theta$ and the rule is the trapezoid rule in $\theta$
with step $h = \pi/(n + 1)$ applied to $g(\theta) = \sin\theta\,F(\cos\theta)$,
where $F(x) = f(u(x))\,du/dx$ is the pull-back; the endpoints carry zero
weight. By the Euler–Maclaurin formula the trapezoid error starts at
$\tfrac{h^2}{12}\big[g'(\pi) - g'(0)\big] = -\tfrac{h^2}{12}\big[F(1) + F(-1)\big]$,
which is not zero in general, so the error on a smooth integrand falls as
$n^{-2}$. For the Lorentzian $f = u_0/(u_0^2 + u^2)$ the
Jacobian cancels $f$ exactly: with $u = u_0\tan\phi$, $f = 1/(u_0\sec^2\phi)$,
so $f\,du/dx = \pi/4$. The rule is then $\frac{\pi^2}{4(n+1)}\sum_k\sin\theta_k$, and
the sum of sines gives the closed form the tests use,

$$ \sum_k w_k f(u_k) = \frac{\pi}{4}\,\frac{\pi}{n+1}\cot\frac{\pi}{2(n+1)} \quad\text{at every } n . $$

Expand $h\cot(h/2) = 2 - h^2/6 + O(h^4)$: the rule gives
$\pi/2 - \pi h^2/24$, and the Euler–Maclaurin term with $F = \pi/4$ is the
same $-\pi h^2/24$.

Its largest node is at $k = 1$. Rewrite the tangent as a cotangent of the
complementary angle,
$\tan\frac{\pi(1 + \cos\theta)}{4} = \cot\frac{\pi(1 - \cos\theta)}{4} = \cot\big(\tfrac\pi2\sin^2\tfrac\theta2\big)$,
which gives $u_0\cot\big(\tfrac\pi2\sin^2\tfrac{\pi}{2(n+1)}\big)$. That is
about 0.4 of the Gauss–Legendre map's largest node at the same $(n, u_0)$: 57
against 145 Hartree at $n = 20$, $u_0 = 0.5$. Both grow as $n^2$.

These three grids depend only on $(n, u_0)$ and the scheme, not on the
molecule's orbital energies. The elliptic rule below does.

The Gauss–Legendre map in the code, unchanged:

<!-- excerpt: ferric-quadrature/src/frequency.rs::gauss_legendre_nodes -->
```rust
let (x, w) = gauss_legendre(n);
let freqs: Vec<f64> = x.iter().map(|&xi| u0 * (1.0 + xi) / (1.0 - xi)).collect();
let weights: Vec<f64> = x
    .iter()
    .zip(w.iter())
    .map(|(&xi, &wi)| wi * 2.0 * u0 / (1.0 - xi).powi(2))
    .collect();
```

| Symbol | Code |
|---|---|
| $x_k, w_k^{\mathrm{GL}}$ | `x`, `w` |
| $u_k$ | `freqs` |
| $w_k = w_k^{\mathrm{GL}}\,du/dx$ | `weights` |

> **Verified equation @eq:rpa-quad-mapped-weights** · the mapped weights
>
> The Gauss–Legendre and Chebyshev–Tan weights are the rule's weights times
> the Jacobian $du/dx$ of the map; Chebyshev–Tan is the trapezoid rule in
> $\theta$. The mapped Gauss–Legendre rule integrates exactly every $f$ whose
> pull-back $f(u(x))\,du/dx$ is a polynomial of degree $\le 2n - 1$, and
> MiniMax is the Gauss–Legendre map at the tabulated $u_0$.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_quadrature_sympy.py`, claims Q1 (Jacobians), Q2 (trapezoid form), Q3 (exactness anchor), Q4 (Lorentzian closed form, $n^{-2}$), Q5 (closed-form RPA integrands), Q6 (MiniMax) |
> | Negative control | the pull-back of degree $2n$ must miss; the runner drops the factor 2 of the Gauss–Legendre Jacobian, squares $\sin\theta$ in the Chebyshev–Tan weight, doubles its $u_0\pi/4$, and changes the MiniMax table |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-quadrature/src/frequency.rs::{gauss_legendre_nodes,chebyshev_tan_nodes}`, `ferric-rpa/src/quadrature.rs::build_quadrature` |
> | Code test | `chebyshev_tan_lorentzian_at_a_equals_u0_matches_closed_form` in `crates/ferric-quadrature/src/frequency.rs` |
>
> <!-- verified: id=rpa.quad.mapped-weights; script=scripts/rpa_quadrature_sympy.py; claim=Q3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-quadrature/src/frequency.rs::{gauss_legendre_nodes,chebyshev_tan_nodes},ferric-rpa/src/quadrature.rs::build_quadrature; rust_test=ferric-quadrature/src/frequency.rs::chebyshev_tan_lorentzian_at_a_equals_u0_matches_closed_form; registry=pdep-rpa -->

The proof does not cover the half-below-$u_0$ split, the tail pull-back or
the largest-node formula written out above; the last is pinned by the test
`chebyshev_tan_largest_node_matches_closed_form`.

## The elliptic rule {#quadratures-elliptic}

The dRPA integrand is a sum of simple pieces. Write
$\Delta_s$ for the orbital-energy differences and $\Omega_s$ for the dRPA
excitation energies. Section @sec:drpa-three-ways gives
$\det(\mathbf 1 + \boldsymbol\Pi(iu)) = \prod_s (u^2 + \Omega_s^2)/(u^2 + \Delta_s^2)$, and
$\ln\frac{u^2 + \Omega^2}{u^2 + \Delta^2} = \int_\Delta^\Omega \frac{2x\,dx}{u^2 + x^2}$.
The trace is a sum of $\Delta_s/(u^2 + \Delta_s^2)$. So a rule that integrates

$$ f_e(u) = \frac{e}{u^2 + e^2}, \qquad \int_0^\infty f_e\,du = \frac{\pi}{2}, $$

well for every $e$ in an interval $[a, b]$ that holds all the $\Delta_s$ and
$\Omega_s$ integrates the energy well. The substitution is the one of Hale,
Higham and Trefethen ("Computing $A^\alpha$, $\log(A)$, and related
matrix functions by contour integrals", SIAM J. Numer. Anal. 46, 2505–2523, 2008).

**The nodes.** Let $k = a/b$, $k' = \sqrt{1 - k^2}$, and let $K$ and $K'$ be
the complete elliptic integrals of the moduli $k$ and $k'$. All Jacobi functions
below have modulus $k'$. Set $u = a\,\mathrm{sc}(t)$ with $t \in [0, K')$, where
$\mathrm{sc} = \mathrm{sn}/\mathrm{cn}$ and $du/dt = a\,\mathrm{dn}/\mathrm{cn}^2$.
Apply the midpoint rule in $t$:

$$ t_j = \Big(j - \tfrac12\Big)\frac{K'}{n}, \qquad u_j = a\,\mathrm{sc}(t_j), \qquad w_j = \frac{K'}{n}\,\frac{a\,\mathrm{dn}(t_j)}{\mathrm{cn}^2(t_j)} . $$

Since $\mathrm{sc}(K' - t) = 1/(k\,\mathrm{sc}(t))$, the nodes come in pairs
$u_j\,u_{n+1-j} = ab$. The code computes the lower half and mirrors it.

**The error.** The pull-back of $f_e$ is

$$ g(t) = \frac{e\,a\,\mathrm{dn}(t)}{a^2\,\mathrm{sn}^2(t) + e^2\,\mathrm{cn}^2(t)} . $$

It is even and has period $2K'$. Under $t \to t + 2iK$, $\mathrm{sn}$ is
unchanged while $\mathrm{cn}$ and $\mathrm{dn}$ change sign, so $g$ changes
sign. Its poles are at $u = \pm ie$. Because
$\mathrm{sc}(y + iK) = i/\mathrm{dn}(y)$, the pole $u = ie$ sits at
$t = \pm y + iK$, where $\mathrm{dn}(y) = a/e$ fixes one $y \in [0, K']$ for each
$e \in [a, b]$. The distance of the poles from the real axis is $K$ whatever
$e$ is. That is the point of the substitution.

Let $c_m = \int_0^{2K'} g(t)\,e^{-i\pi m t/K'}\,dt$. Integrate around the
rectangle $[0, 2K'] \times [0, 2iK]$. The vertical sides cancel by periodicity.
The top side gives $e^{2\pi mK/K'}c_m$, with the same sign as the bottom because
$g$ changed sign. Each of the two poles has residue $1/(2i)$, since a residue
does not change under a substitution. Therefore

$$ c_m\big(1 + e^{2\pi mK/K'}\big) = 2\pi\,e^{\pi mK/K'}\cos\frac{\pi m y}{K'}
\quad\Longrightarrow\quad \frac{c_m}{c_0} = \frac{\cos(\pi m y/K')}{\cosh(\pi mK/K')} . $$

The $n$ midpoints on $[0, K']$ and their mirror images are a $2n$-point
midpoint rule over a period. It picks up the coefficients whose index is a multiple
of $2n$, with alternating sign. The relative error is

$$ \frac{2}{\pi}\sum_j w_j f_e(u_j) - 1 = 2\sum_{l \ge 1} (-1)^l\,\frac{\cos(2\pi n l y/K')}{\cosh(l X)}, \qquad
\eta = \frac{4}{e^X - 1}, \quad X = \frac{2\pi n K}{K'} . \label{eq:rpa-quad-elliptic} $$

The bound $\eta$ follows from $\cosh z \ge e^z/2$ and the geometric series. It
holds for every $e \in [a, b]$. At $e = a$, where $y = 0$, the error is
$-\eta$ up to a relative correction of order $e^{-X}$, so the bound is tight.
Compare $n^{-2}$ for Chebyshev–Tan: here each point multiplies the error by
$e^{-2\pi K/K'}$, and $K'/K$ is about $\tfrac2\pi\ln(4b/a)$ for $b \gg a$.

**The dRPA energy.** Take a closed shell and let
$T_1 = \sum_{ia,P}(B^P_{ia})^2$. The trace part of $E_c$ integrates to $-T_1$, and
the logarithm to $\tfrac12\sum_s(\Omega_s - \Delta_s)$. The kernel is positive,
so in ascending order $\Omega_s \ge \Delta_s$. Then the logarithm's part is a
positive combination of the $f_e$ and misses by at most
$\eta\cdot\tfrac12\sum_s(\Omega_s - \Delta_s) = \eta(E_c + T_1) \le \eta T_1$,
because $E_c \le 0$. The trace misses by at most $\eta T_1$. Together,

$$ |\delta E_c| \le 2\eta\sum_{ia,P}(B^P_{ia})^2 , $$

and $\eta\sum_\sigma\sum_{ia,P}(B^P_{ia\sigma})^2$ with one term per spin for an open shell.

**The interval.** `ferric-rpa/src/quadrature.rs::excitation_range` takes $a$ as
the smallest $\Delta$ over all spins, which is a rigorous lower end for a
positive kernel, and $b$ as twice the largest $\Delta$. The upper end is a choice.
What it needs follows from the static dielectric matrix. The $\Omega_s^2$ are the
eigenvalues of $\mathbf D^2 + 4\,\mathbf D^{1/2}\mathbf B^{\mathsf T}\mathbf B\,\mathbf D^{1/2}$ with
$\mathbf D$ the diagonal matrix of the $\Delta_s$, and
$\boldsymbol\Pi(0) = 4\,\mathbf B\mathbf D^{-1}\mathbf B^{\mathsf T}$ gives
$4\,\mathbf B\mathbf D\mathbf B^{\mathsf T} \le \Delta_{\max}^2\,\boldsymbol\Pi(0)$. Therefore

$$ \Omega_{\max} \le \Delta_{\max}\sqrt{\lambda_{\max}\big(\tilde{\boldsymbol\varepsilon}(0)\big)}, \qquad \tilde{\boldsymbol\varepsilon}(0) = \mathbf 1 + \boldsymbol\Pi(0), $$

and $b = 2\Delta_{\max}$ covers every excitation when no eigenvalue of
$\tilde{\boldsymbol\varepsilon}(0)$ exceeds 4 (claim Q10 of
`scripts/rpa_quadrature_sympy.py`). The run does not test that condition, because
the grid is chosen before $\boldsymbol\Pi$ exists, so it prints $\eta$ as an
estimate. The condition is sufficient, not necessary: the top excitation lies
at most about 3% above $\Delta_{\max}$ in the systems of the next section.

Two cases leave the lower end open as well. The long-range terf kernel is not
positive, so an excitation may drop below $a$. A reference with an occupied
orbital above a virtual one has negative $\Delta$; the interval then covers the
magnitudes, and the run warns.

| Symbol | Code |
|---|---|
| $k$, $K'/n$ | `k`, `step` in `EllipticRule::new` |
| $\mathrm{sc}(t)$, $\mathrm{dn}(t)/\mathrm{cn}^2(t)$ | `sc_and_slope` (descending Landen steps) |
| $u_j$, $w_j$ | `nodes`, `weights` |
| $\eta$ | `error_bound` |

> **Verified equation @eq:rpa-quad-elliptic** · the error of the elliptic rule
>
> The $n$-point rule on $[a, b]$ integrates $e/(u^2 + e^2)$ with the relative
> error of the cosine series for every $e \in [a, b]$, and that error never exceeds $\eta$.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_quadrature_sympy.py`, claims Q7 (map, mirror image, periods), Q8 (error series and bound), Q9 (dRPA energies of random positive kernels inside $2\eta\sum B^2$), Q10 (the top excitation) |
> | Negative control | the runner drops a factor of the mirrored weight and halves the bound; both turn Q8 red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-quadrature/src/elliptic.rs::{EllipticRule,error_bound}` |
> | Code test | `the_error_bound_holds_and_is_attained` in `crates/ferric-quadrature/src/elliptic.rs` |
>
> <!-- verified: id=rpa.quad.elliptic; script=scripts/rpa_quadrature_sympy.py; claim=Q8; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-quadrature/src/elliptic.rs::{EllipticRule,error_bound}; rust_test=ferric-quadrature/src/elliptic.rs::the_error_bound_holds_and_is_attained; registry=pdep-rpa -->

## Defaults {#quadratures-defaults}

| What is integrated | Scheme | $n$ | $u_0$ |
|---|---|---|---|
| every RPA correlation energy and gradient: `rpa`, `pdep-rpa`, `rs-mp2-rpa`, `drpa` | elliptic | 20 | not read |
| the GW self-energy: `gw`, `bse-tda` | Gauss–Legendre | 48 | 1 |
| $\alpha(iu)$ and $C_6$ | Gauss–Legendre | 20 | 0.5 |

The defaults are the same from the CLI, Python and the Rust library, and for
energies and gradients. The table is the doc comment of `QuadratureConfig` in
`crates/ferric-rpa/src/config.rs`, pinned by its test `default_quadratures`.
A run prints its grid on a `Frequency grid` line; for the elliptic rule the line
gives $[a, b]$ and $\eta$. Naming `u0` without `quadrature` selects Gauss–Legendre, the map
that $u_0$ scales. `n_quad` alone keeps the elliptic rule for the RPA kinds.

**Why 20 points for the RPA energies.** The error $\eta$ of (@eq:rpa-quad-elliptic)
falls by a factor $e^{-2\pi K/K'}$ per point, and $K'/K$ grows only with the
logarithm of $b/a$. At 20 points it is
$2\times10^{-10}$ for $b/a = 10^3$, $3\times10^{-8}$ at $10^4$ and
$9\times10^{-7}$ at $10^5$. A core orbital, or a tight function above it,
raises $b$; a small gap lowers $a$. A run with $\eta > 10^{-6}$ prints a
warning that names `n_quad`.

A Gauss–Legendre grid at fixed $u_0$ has no such estimate, and it fails where
the range is wide. The errors below are against the plasmon formula on the
same integrals, from a numpy implementation on PySCF density-fitted integrals
(Hartree, every electron correlated).

| System | $b/a$ | Gauss–Legendre 20 | Gauss–Legendre 48 | Elliptic 20 | Estimate, elliptic 20 |
|---|---|---|---|---|---|
| LiH / cc-pVTZ | 47 | $1.8\times10^{-8}$ | $1\times10^{-13}$ | $-5\times10^{-15}$ | $5\times10^{-16}$ |
| H2O / cc-pVDZ | 73 | $-3.4\times10^{-6}$ | $-5.0\times10^{-11}$ | $-2\times10^{-13}$ | $2\times10^{-14}$ |
| Ne / cc-pVQZ | 120 | $1.1\times10^{-4}$ | $-1.3\times10^{-5}$ | $6\times10^{-14}$ | $1.3\times10^{-12}$ |
| H2O / aug-cc-pVTZ | 135 | $2.0\times10^{-5}$ | $-1.2\times10^{-8}$ | $-7\times10^{-13}$ | $1.4\times10^{-12}$ |
| H2S / cc-pVTZ | 383 | $7.5\times10^{-7}$ | $-6.8\times10^{-8}$ | $-4\times10^{-13}$ | $9\times10^{-11}$ |
| HBr / cc-pVTZ | 1820 | $4.9\times10^{-5}$ | $1.9\times10^{-7}$ | $-5.3\times10^{-10}$ | $1.2\times10^{-8}$ |

Differences near $10^{-13}$ are rounding, which the estimate does not include.
`drpa_frequency_quadrature_convergence_table` in
`crates/ferric-rpa/tests/validation_drpa_frequency.rs` prints the elliptic
rule at 4 to 48 points against independent plasmon references and asserts the
default order.

**The gradient uses the energy's grid.** The analytic gradient differentiates
the energy at fixed nodes. The elliptic nodes move with the orbital energies,
and that motion is left out: section @sec:rpa-gradient-options-scope.

**Why GW has its own grid.** $\Sigma^c$ integrates its kernel exactly against
$W$ interpolated on mapped Gauss–Legendre nodes (section
@sec:correlation-self-energy), and the error formula (@eq:rpa-quad-elliptic) covers
the energy integrand, not $\Sigma^c$. The default is 48 points at $u_0 = 1$.
The table gives its error in the G0W0 quasiparticle energies beside that of the
grids used before, 40 points for `gw` and 20 for `bse-tda`, both at $u_0 = 0.5$.
Every run is full rank and is compared with 120 points at $u_0 = 1.5$. Each entry
is the largest error in meV over the core states / over the valence and lowest
virtual states; 0 stands for less than $5\times10^{-6}$ meV.

| System, starting point | 40 at 0.5 (old `gw`) | 20 at 0.5 (old `bse-tda`) | 48 at 1 (default) |
|---|---|---|---|
| H2O / cc-pVDZ, PBE | 0.0086 / 0.0003 | 0.649 / 0.052 | 0.00005 / 0 |
| NH3 / cc-pVDZ, PBE | 0.0017 / 0.0001 | 0.383 / 0.019 | 0.00001 / 0 |
| CO / cc-pVDZ, PBE | 0.0062 / 0.0005 | 0.457 / 0.097 | 0.00004 / 0 |
| LiH / cc-pVDZ, PBE | 0 / 0 | 0.0005 / 0.0043 | 0 / 0 |
| Ne / cc-pVDZ, PBE | 0.0280 / 0.0010 | 0.565 / 0.560 | 0.0010 / 0.00003 |
| C2H4 / cc-pVDZ, PBE | 0.0003 / 0.0003 | 1232 / 0.057 | 0 / 0 |
| HCl / cc-pVDZ, PBE | 0.0432 / 0.0011 | 2.11 / 0.129 | 0.0014 / 0.00001 |
| CH2O / cc-pVDZ, PBE | 0.0033 / 0.0002 | 1876 / 3315 | 0.00002 / 0 |
| H2O / aug-cc-pVDZ, PBE | 0.0036 / 0.0001 | 0.256 / 0.018 | 0.00002 / 0 |
| HCl / cc-pVTZ, PBE | 0.0409 / 0.0007 | 24500 / 1780 | 0.0002 / 0.00001 |
| H2O / cc-pVDZ, HF | 0.0015 / 0.0005 | 0.127 / 0.019 | 0.00001 / 0 |
| NH3 / cc-pVDZ, HF | 0.00005 / 0.00002 | 0.065 / 0.040 | 0 / 0 |
| CO / cc-pVDZ, HF | 0.0015 / 0.0004 | 0.120 / 0.023 | 0.00001 / 0 |
| LiH / cc-pVDZ, HF | 0 / 0 | 0.00002 / 0.00001 | 0 / 0 |
| Ne / cc-pVDZ, HF | 0.0008 / 0.0009 | 0.020 / 0.890 | 0.0001 / 0.0001 |
| C2H4 / cc-pVDZ, HF | 0.0002 / 0.0002 | 0.020 / 0.021 | 0 / 0 |
| HCl / cc-pVDZ, HF | 0.0156 / 0.0029 | 0.026 / 0.006 | 0.00004 / 0.00001 |
| CH2O / cc-pVDZ, HF | 0.0015 / 0.0002 | 0.118 / 0.021 | 0.00001 / 0 |

The default is never worse than either, with one exception at the level of
rounding: LiH from PBE, $4\times10^{-7}$ against $1\times10^{-8}$ meV at 40 points.
The errors of electronvolts at 20 points are quasiparticle roots the coarse
grid places elsewhere. The two values are a pair: `n_quad` without `u0` runs at
$u_0 = 0.5$. Naming `"elliptic"` for `gw` or `bse-tda` is an error.

**$\alpha(iu)$ and $C_6$.** A pair coefficient multiplies the polarizabilities
of two molecules at the same nodes, so their grid cannot depend on the
molecule. `QuadratureConfig::range_free` replaces the elliptic rule by
Gauss–Legendre at $u_0 = 0.5$ with the same number of points.

The same convergence on the Python side, from the `4cd32d995` build: the
full-rank energy of water / cc-pVDZ against the number of nodes, for
Gauss–Legendre and the Chebyshev-tan map, measured from a 96-node
Gauss–Legendre run rather than from a plasmon reference.

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

ref = ferric.run_pdep_rpa(mol, bs, aux, trunc_thresh=0.0, quadrature="gauss-legendre",
                          n_quad=96, u0=0.5).e_rpa
for scheme in ["gauss-legendre", "chebyshev-tan"]:
    for n in [8, 16, 20, 24, 32, 48]:
        e = ferric.run_pdep_rpa(mol, bs, aux, trunc_thresh=0.0, quadrature=scheme,
                                n_quad=n, u0=0.5).e_rpa
        print(f"{scheme:15s} n={n:3d}  E_c={e:.12f}  E_c - E_c(GL,96)={e - ref:+.2e}")
```

```text
gauss-legendre  n=  8  E_c=-0.231575889119  E_c - E_c(GL,96)=-3.56e-04
gauss-legendre  n= 16  E_c=-0.231216905891  E_c - E_c(GL,96)=+2.64e-06
gauss-legendre  n= 20  E_c=-0.231222968832  E_c - E_c(GL,96)=-3.42e-06
gauss-legendre  n= 24  E_c=-0.231219460920  E_c - E_c(GL,96)=+8.58e-08
gauss-legendre  n= 32  E_c=-0.231219560226  E_c - E_c(GL,96)=-1.35e-08
gauss-legendre  n= 48  E_c=-0.231219546798  E_c - E_c(GL,96)=-5.02e-11
chebyshev-tan   n=  8  E_c=-0.230166783977  E_c - E_c(GL,96)=+1.05e-03
chebyshev-tan   n= 16  E_c=-0.231058388538  E_c - E_c(GL,96)=+1.61e-04
chebyshev-tan   n= 20  E_c=-0.231106247016  E_c - E_c(GL,96)=+1.13e-04
chebyshev-tan   n= 24  E_c=-0.231147674088  E_c - E_c(GL,96)=+7.19e-05
chebyshev-tan   n= 32  E_c=-0.231179296600  E_c - E_c(GL,96)=+4.03e-05
chebyshev-tan   n= 48  E_c=-0.231201208737  E_c - E_c(GL,96)=+1.83e-05
```

The 20-node Gauss–Legendre grid misses by $-3.4\times10^{-6}$ Ha
here, more than the 16-node grid ($+2.6\times10^{-6}$), because the error
changes sign between 16 and 24 nodes. Chebyshev–Tan at 48 nodes is still
worse than Gauss–Legendre at 16. On the dense backend there is no reason to
choose Chebyshev–Tan; it exists for the Laplace backend (section
@sec:laplace-ao-chi0-grid).

**The Laplace backend.** The
choice of $u_0$ and scheme for the Laplace $\chi_0$ backend is in section
@sec:laplace-ao-chi0-grid.

## Numerical anchors {#quadratures-numerical-anchors}

| Quantity | Value | Source |
|---|---|---|
| Chebyshev–Tan Lorentzian closed form, $u_0 \in \{0.2, 0.5, 1.3\}$, $n \in \{1, 4, 14, 20, 64\}$ | $10^{-13}$ | `chebyshev_tan_lorentzian_at_a_equals_u0_matches_closed_form` in `crates/ferric-quadrature/src/frequency.rs` |
| Chebyshev–Tan error per doubling of $n$: $\int_0^\infty a/(a^2 + u^2)\,du = \pi/2$ at $u_0 = 0.5$, $a \in \{0.3, 3\}$, $n = 20 \to 40 \to 80$ | ratio 3.5 to 4.5 | `chebyshev_tan_lorentzian_error_falls_as_n_to_the_minus_two` |
| Chebyshev–Tan largest node against its closed form; ratio to the Gauss–Legendre largest node | $10^{-12}$ relative; ratio in 0.3 to 0.5 | `chebyshev_tan_largest_node_matches_closed_form` |
| RPA correlation energy, H2O / cc-pVDZ: Chebyshev–Tan ($n = 20$, $u_0 = 0.5$) with the Laplace $\chi_0$ backend against Gauss–Legendre with the dense backend | within $5\times10^{-4}$ Ha | `closed_shell_rpa_laplace_chebyshev_matches_dense_h2o` in `crates/ferric-rpa/tests/u_pdep_rpa.rs` |
| Elliptic rule: relative error on $f_e$ over the whole interval, $b/a$ from 1.5 to $10^5$, $n$ from 1 to 21 | at most $\eta$, plus $10^{-13}$ | `the_error_bound_holds_and_is_attained` in `crates/ferric-quadrature/src/elliptic.rs` |
| Exact dRPA, 20 elliptic nodes, against an independent plasmon dRPA | bar $3\times10^{-10}$ Ha plus rounding | `crates/ferric-rpa/tests/validation_drpa_frequency.rs` |

A ratio of 4 per doubling is the $n^{-2}$ law; the test allows 3.5 to 4.5.

Claim Q5 of `scripts/rpa_quadrature_sympy.py` integrates two closed forms
with every scheme: $\int_0^\infty a/(a^2 + u^2)\,du = \pi/2$ and the one-mode
dRPA integral $\tfrac12\big(\sqrt{\Delta(\Delta + 2b)} - \Delta - b\big)$, the
latter reproduced to rounding by Gauss–Legendre at 48 nodes. Claim Q6 checks
that MiniMax returns the Gauss–Legendre map at the tabulated $u_0$ whatever
$u_0$ is configured.

## Sources {#quadratures-sources}

| Source | What it gives |
|---|---|
| `scripts/rpa_quadrature_sympy.py`, claims Q1 to Q10 | the proof |
| `crates/ferric-rpa/src/config.rs` | the defaults table |

**Known limits (2026-12-24).** The printed error covers the quadrature of the
dRPA energy. It is an estimate: it does not cover rounding, an excitation above
the interval, or a kernel that is not positive. The Gauss–Legendre, MiniMax and Chebyshev–Tan grids
carry no estimate, and the same $(n, u_0)$ is used for a small-gap and a large-gap
molecule. The GW grid was chosen on small molecules of light atoms; its error on
core states of heavy atoms is not measured.
