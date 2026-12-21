# Long-range electrostatics on a grid {#grid-lr-coulomb}

<!-- status: edit; registry: none -->

The Coulomb matrix of a large molecule is mostly long range: a charge cloud
on one end of a chain feels the clouds on the other end only through their
smooth fields. A smooth field does not need Gaussian integrals. It can be
sampled on a coarse uniform grid and solved with a fast Fourier transform.
The difficulty is the short range, where the density has cusps and core
functions that no coarse grid can hold. So split the kernel at a free
parameter $\omega_J$: the short-range part $\mathrm{erfc}(\omega_J r)/r$
stays with an analytic integral builder, and the long-range part
$\mathrm{erf}(\omega_J r)/r$ goes on the grid.

`GridLrCoulomb` builds that long-range part for the whole neutral charge,
electrons and nuclei together, in time close to linear in the size of the
molecule. The plan:

1. Write the long-range energy of the neutral charge and its derivative.
2. Factor the erf kernel so that every orbital product becomes smooth.
3. Collocate the smoothed products analytically, convolve once with
   Hockney's free-space FFT, and integrate back.
4. Say why the cost is linear, and what is stored.

| Symbol | Meaning | Code name |
|---|---|---|
| $\omega$ | split parameter $\omega_J$ (Bohr$^{-1}$), not a functional's $\omega$ | `omega` |
| $\beta$ | exponent of the smoothing Gaussian | `beta`, `optimal_beta` |
| $\omega_r$ | parameter of the residual kernel | `wr`, `residual_omega` |
| $h$ | grid spacing (bohr) | `UniformGrid::h` |
| $\tilde\rho$ | smoothed density on the grid | `density_on_grid` |
| $M$ | $\partial E_{\rm LR}/\partial D$ | `GridLrBuild::matrix` |

| Entry point | Location |
|---|---|
| Rust | `ferric-scf/src/grid_lr.rs::{GridLrCoulomb,GridLrBuild,UniformGrid,optimal_beta,residual_omega}` |
| Python | `AoIntegrals.grid_lr_coulomb(omega, h, margin=10.0, eps=1e-11, memory_budget_gb=None)`, then `.build(D)` returning `(M, E)` |
| CLI | none |

## The long-range energy of a neutral charge {#grid-lr-coulomb-energy}

Write the total charge as point nuclei minus the electron density,
$\rho_{\rm tot} = \sum_A Z_A\,\delta(\mathbf r - \mathbf R_A) - \rho$, with
$\rho(\mathbf r) = \sum_{\mu\nu} D_{\mu\nu}\chi_\mu\chi_\nu$. Its long-range
electrostatic energy is

$$ E_{\rm LR} = \tfrac12 \langle \rho_{\rm tot} | \mathrm{erf}_\omega | \rho_{\rm tot} \rangle - \sum_A Z_A^2 \frac{\omega}{\sqrt\pi} = \tfrac12 D\cdot J^{\rm LR}[D] + D\cdot V_{\rm ne}^{\rm LR} + E_{\rm nn}^{\rm LR} . \label{eq:grid-lr-energy} $$

The last term of the first form removes each nucleus's interaction with
itself. The erf kernel makes it finite: $\mathrm{erf}(\omega r)/r \to
2\omega/\sqrt\pi$ as $r \to 0$, so a point charge $Z$ carries
$\tfrac12 Z^2\cdot 2\omega/\sqrt\pi$. What is left is the electron-electron,
electron-nuclear and nuclear-nuclear long-range terms. $E_{\rm LR}$ is a
quadratic form in $D$, so

$$ M = \frac{\partial E_{\rm LR}}{\partial D} = J^{\rm LR}[D] + V_{\rm ne}^{\rm LR} . $$

Why put the nuclei on the same grid as the electrons? Then one convolution
gives all three long-range terms, and the nuclei need no long-range integral
of their own. The source is also neutral, so its potential far from the
molecule falls off faster than either part's.

Together with the analytic short range, $J^{\rm SR}[D] + V_{\rm ne}^{\rm SR}
+ M = J[D] + V_{\rm ne}$, up to the grid error. Check the limit
$\omega \to 0$: $\mathrm{erf}(\omega r)/r \to 0$, $M \to 0$ and the short
range is the whole Coulomb operator.

## Smoothing the products {#grid-lr-coulomb-smoothing}

In reciprocal space the erf kernel is
$\widehat{\mathrm{erf}_\omega}(k) = 4\pi e^{-k^2/4\omega^2}/k^2$. Split the
Gaussian factor into two:

$$ \frac{4\pi e^{-k^2/4\omega^2}}{k^2} = \big[e^{-k^2/4\beta}\big]^2 \, \frac{4\pi e^{-k^2/4\omega_r^2}}{k^2}, \qquad \frac{2}{\beta} + \frac{1}{\omega_r^2} = \frac{1}{\omega^2} . \label{eq:grid-lr-split} $$

The exponents add: $k^2(2/4\beta + 1/4\omega_r^2) = k^2/4\omega^2$. The
factor $e^{-k^2/4\beta}$ is the transform of the normalized Gaussian
$g_\beta(\mathbf r) = (\beta/\pi)^{3/2}e^{-\beta r^2}$. Put one factor on
each side of the bracket:

$$ \langle \rho_{\rm tot} | \mathrm{erf}_\omega | \rho_{\rm tot} \rangle = \langle \tilde\rho_{\rm tot} | \mathrm{erf}_{\omega_r} | \tilde\rho_{\rm tot} \rangle, \qquad \tilde\rho_{\rm tot} = g_\beta * \rho_{\rm tot} . $$

Check the limit $\beta \to \infty$: no smoothing, and (@eq:grid-lr-split)
gives $\omega_r = \omega$. A finite $\beta$ needs $\beta > 2\omega^2$
(`ferric-scf/src/grid_lr.rs::residual_omega` returns `None` otherwise).

Which $\beta$? The smoothed density has Fourier content up to about
$e^{-k^2/4\beta}$ and the residual kernel up to $e^{-k^2/4\omega_r^2}$, so
the grid must resolve $\beta + \omega_r^2$.
`ferric-scf/src/grid_lr.rs::optimal_beta` minimizes it. Substitute
$\omega_r^2 = \beta\omega^2/(\beta - 2\omega^2)$ and set the derivative to
zero:

$$ 1 - \frac{2\omega^4}{(\beta - 2\omega^2)^2} = 0 \quad\Rightarrow\quad \beta = (2 + \sqrt2)\,\omega^2 = \sqrt2(1+\sqrt2)\,\omega^2 . $$

The other root, $(2 - \sqrt2)\omega^2$, is below $2\omega^2$.

Now smooth one orbital product. Per axis a Gaussian of exponent $p$ convolved
with the normalized Gaussian of exponent $\beta$ is

$$ \int e^{-p x^2}\sqrt{\beta/\pi}\, e^{-\beta(u - x)^2}\,dx = s\, e^{-q u^2}, \qquad q = \frac{p\beta}{p + \beta}, \quad s = \sqrt{\frac{\beta}{p+\beta}} . $$

So every smoothed product has exponent $q < \beta$, core products included:
the smoothing caps the bandwidth whatever $p$ is. In McMurchie–Davidson form
a product of exponent $p$ centred at $P$ is $\sum_t E_t\Lambda_t$, with
Hermite Gaussians $\Lambda_t = \partial_P^t e^{-p(x-P)^2}$. Convolution
commutes with $\partial_P$, and with $u = x - P$, $\partial_P = -\partial_u$:

$$ \tilde\Lambda_t(u) = (-\partial_u)^t\, s\,e^{-q u^2} = s\, q^{t/2} H_t(\sqrt q\, u)\, e^{-q u^2} , \label{eq:grid-lr-hermite} $$

with $H_t$ the physicists' Hermite polynomial. The smoothed product is known
in closed form, so it is evaluated at the grid points, never sampled from the
sharp product. The nuclei are smoothed the same way: a nucleus becomes
$Z_A g_\beta(\mathbf r - \mathbf R_A)$. The self-energy term of
(@eq:grid-lr-energy) keeps $\omega$, not $\omega_r$, because the smoothed
self-interaction under $\mathrm{erf}_{\omega_r}$ equals the point one under
$\mathrm{erf}_\omega$.

The code evaluates (@eq:grid-lr-hermite) per axis with the Hermite recursion
$H_{t+1} = 2yH_t - 2tH_{t-1}$, in
`ferric-scf/src/grid_lr.rs::hermite_gauss_axes`:

<!-- excerpt: ferric-scf/src/grid_lr.rs::hermite_gauss_axes -->
```rust
let u = grid.coord(d, pp.lo[d] + i) - pp.center[d]; // u = x - P
let y = sq * u;                                     // sqrt(q) u
let g = pp.s * (-pp.q * u * u).exp();               // s e^{-q u^2}
let (mut hm1, mut h0) = (0.0, 1.0);                 // H_{-1}, H_0
let mut qt = 1.0;                                   // q^{t/2}
for t in 0..=l {
    out[t * n + i] = qt * h0 * g;                   // s q^{t/2} H_t e^{-q u^2}
    let hp1 = 2.0 * y * h0 - 2.0 * t as f64 * hm1;  // H_{t+1}
    hm1 = h0;
    h0 = hp1;
    qt *= sq;
}
```

The density pass contracts the density into the Hermite coefficients first,
$G_{tuv} = \sum_{ij} D^{\rm cart}_{ij}E_tE_uE_v$ per primitive pair, so the
grid work is $(L+1)$ multiply-adds per box point and axis. The matrix pass is
its mirror image: $M_{\mu\nu} = -h^3\sum_g \tilde\rho_{\mu\nu}(g)V(g)$, with
the potential integrated against the Hermite functions axis by axis.

## One free-space convolution {#grid-lr-coulomb-hockney}

The residual kernel $\mathrm{erf}(\omega_r r)/r$ is smooth, so on the grid
the potential is the discrete convolution

$$ V(g) = h^3 \sum_{g'} K(g - g')\,\mathrm{src}(g'), \qquad \mathrm{src} = \sum_A Z_A g_\beta(\cdot - \mathbf R_A) - \tilde\rho . $$

A molecule is not periodic, so this sum is aperiodic. An FFT computes a
periodic (circular) sum. Hockney's method makes the two equal on the grid:
pad every axis with zeros to at least twice its length, and fill the kernel
array with $K$ at the minimum-image distance
$\min(m, N - m)\,h$ along each axis. Then no source point reaches a target
point through a periodic image, and the circular convolution of the padded
arrays restricted to the original grid is the aperiodic sum, exactly. The
padded lengths are rounded up to 2,3,5,7-smooth sizes for the FFT. At
$r = 0$ the kernel takes its limit $2\omega_r/\sqrt\pi$.

So the convolution adds no error of its own. The discretization error is the
trapezoid rule on spacing $h$ applied to a band-limited integrand, and it
falls like $e^{-c/h^2}$. The other two errors are separate: `margin` bounds
the box, and `eps` screens primitive pairs. As $h \to 0$ the result converges
to the margin-truncated, screened value.

The energy is $E = \tfrac12 h^3\langle\mathrm{src}, V\rangle - \sum_A
Z_A^2\omega/\sqrt\pi$. Here is the build,
`ferric-scf/src/grid_lr.rs::GridLrCoulomb`'s `build`, with the argument and
budget checks removed:

<!-- excerpt: ferric-scf/src/grid_lr.rs::GridLrCoulomb::build -->
```rust
let rho = self.density_on_grid(d);                       // smoothed electrons
let h3 = self.grid.h.powi(3);
let electrons = compensated_sum_with_abs(rho.iter().copied()).0 * h3; // charge check
let src: Vec<f64> = self.nuclei.iter().zip(&rho).map(|(n, r)| n - r).collect(); // nuclei - electrons
drop(rho);
let v = self.conv.potential(&src);                       // Hockney convolution
let sv = compensated_sum_with_abs(src.iter().zip(&v).map(|(s, v)| s * v)).0; // <src, V>
let energy = 0.5 * h3 * sv - self.self_energy;           // E_LR
let matrix = self.matrix_from_potential(&v);             // M = J^LR + V_ne^LR
```

Points about it:

- **The two sums are compensated** and run in grid order, so they do not depend
  on the thread count.
- **The nuclei are fixed.** The smoothed nuclei are sampled once, at set-up,
  and stored; each build reads them.
- **The real FFT skips empty lines.** In the forward transform only the lines
  that hold data are transformed along the first two passes; the padding is
  zero there.
- **The DC and Nyquist bins are made real** before the inverse real FFT,
  dropping rounding-level imaginary parts.

## Screening, and why $M$ is exact {#grid-lr-coulomb-screening}

A primitive pair is dropped when
$|c_ac_b|\,e^{-\mu R^2}(\pi/p)^{3/2} < 10^{-2}\varepsilon$. A kept pair is
collocated on a box around its centre of radius
$\sqrt{\ln(\mathrm{pref}/\varepsilon)/q} + \tfrac34(l_a+l_b)/\sqrt q$,
clipped to the grid, outside which its smoothed value is below $\varepsilon$
times a polynomial factor. The rule depends on the geometry and the basis,
never on $D$. So $E$ stays a quadratic form in $D$, and $M$ is its exact
derivative at any screening: the Rust test
`matrix_is_the_exact_derivative_of_the_energy` checks
$E(D+\delta X) - E(D-\delta X) = 2\delta\langle M, X\rangle$ to $10^{-10}$
relative. A screen that read $D$ would make $M$ differ from the derivative
of $E$.

## Why the cost is linear {#grid-lr-coulomb-scaling}

Count the work of one build.

- **Collocation.** The overlap screen keeps $O(N)$ primitive pairs in a
  molecule of $N$ atoms, and each pair's box depends on its own exponents and
  on $\varepsilon$, not on $N$. Both passes are $O(N)$.
- **Convolution.** The grid covers the molecule plus a fixed margin, so its
  volume grows like the molecule's. For a chain only the chain axis grows.
  The FFT is $O(n\log n)$ in the number of padded points $n$.

So a build is $O(N)$ up to the logarithm. In PR #795 (def2-SVP alkanes, a
fixed density, two threads) a log-log fit over $N \ge 16$ gave
$N^{1.18}$ at $\omega = 0.3$, $h = 1.0$ and $N^{1.05}$ at $\omega = 0.15$,
$h = 2.0$; the split RI-J build of section @sec:ri-j-ri-k-split-ri-j-split-ri-j
grew as $N^{1.73}$. At C96 (2314 functions) one grid build took 1.9 s and
1.1 s, the split RI-J build 37.6 s.

## Design choices {#grid-lr-coulomb-design}

- **Recompute, do not store.** Both passes recompute the collocated pair
  functions every build. Memory is the stored grids (smoothed nuclei and the
  transformed kernel, 1.2 to 6.9 MB from C8 to C96 at $h = 1.0$) plus
  per-thread accumulators. The Python prototype stored every pair block: on a
  C8 HF SCF the compiled build matched it to 7.8e-11 Eh in the same 18
  iterations at 0.12 GB peak RSS, against 1.64 GB (PR #795).
- **Analytic collocation.** Sampling the sharp product and smoothing on the
  grid would need a grid fine enough for core functions. Evaluating
  (@eq:grid-lr-hermite) at the points needs only one fine enough for
  exponent $q < \beta$.
- **Small $\omega$.** The grid must resolve about $\beta + \omega_r^2
  \propto \omega^2$, so the spacing needed scales like $1/\omega$: the
  binding's docstring gives $h \approx 0.3/\omega$ for about $10^{-4}$ µEh per
  atom. A small $\omega$ lets the grid be coarse and pushes more work into
  the short range.
- **Memory accounting.** Set-up and every build are admitted against the
  budget and the process memory pool before allocating
  (`GridLrCoulomb::build_bytes` counts a build's scratch). Each build charges
  the stored grids to its own call's pool; between builds they are not
  charged to other calls, as with the `DfJk` and `SplitRiJ` objects of the
  Python bindings.
- **Refusals.** Non-finite or non-positive $\omega$, $h$ or $\varepsilon$; an
  $\omega$ whose $\beta$ or $\omega_r$ is not finite and positive; a negative
  or non-finite margin; a shell above $l = 4$ (collocation uses `md3c1e`'s
  tables, which stop there); a grid axis or padded grid above
  `MAX_PADDED_POINTS` ($2^{31}$), checked before any cast.

## Numerical anchors {#grid-lr-coulomb-numerical-anchors}

| What | Test | Bar |
|---|---|---|
| against libint2 long-range terms (4-centre erf $J$, 3-centre Coulomb against Gaussian charges for $V_{\rm ne}$, closed-form $E_{\rm nn}$), ethane / def2-SVP, $\omega = 0.3$, $h$ = 1.5, 1.2, 1.0; the error falls with $h$ | `crates/ferric-scf/tests/grid_lr.rs` (`converges_to_the_exact_long_range_terms`) | 1e-4, 1e-6, 2e-9 (measured $\lvert\Delta E\rvert$ 2.2e-5, 1.8e-7, 1.9e-10 in PR #795) |
| $M$ is the exact derivative of $E$ | same file, `matrix_is_the_exact_derivative_of_the_energy` | 1e-10 relative |
| refusals and the memory budget | same file, `refuses_bad_parameters`, `respects_the_memory_budget`, `a_build_is_budgeted_with_the_stored_grids`; `crates/ferric-scf/tests/grid_lr_pool.rs` | must refuse |
| the $\beta$/$\omega_r$ split, grid centring, padding, Hockney against the direct $O(n^2)$ sum, the Hermite closed forms | unit tests in `crates/ferric-scf/src/grid_lr.rs` | per test |
| agreement with the Python prototype (frozen in `crates/ferric-python/tests/data/grid_lr_prototype.json`), ethane and butane | `crates/ferric-python/tests/test_grid_lr_coulomb.py` (`test_matches_the_python_prototype`) | E 1e-10, M 3e-10 |
| the same convergence from Python, built from `jk(D, operator="erf")` and `eri3` | same file, `test_converges_to_the_exact_long_range_terms` | as the Rust test |

The factorization (@eq:grid-lr-split), the optimal $\beta$, the smoothed
Gaussian and (@eq:grid-lr-hermite) for $t \le 3$ were checked with sympy for
this section; no committed proof script covers them.

## Sources

- R. W. Hockney and J. W. Eastwood, *Computer Simulation Using Particles*
  (McGraw-Hill, 1981): the zero-padded free-space convolution.
- L. E. McMurchie and E. R. Davidson, *J. Comput. Phys.* **26**, 218 (1978):
  the Hermite expansion of Gaussian products.
