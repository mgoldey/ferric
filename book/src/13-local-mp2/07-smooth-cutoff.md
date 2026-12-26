# The threshold as a smooth cutoff {#lmp2-smooth-cutoff}

<!-- status: edit; registry: local-mp2 -->

*Notation follows section @sec:amplitude-lmp2: $J$ is the integral vector
$(ia|jb)$, $\mathcal A$ the Fock superoperator, $\mathcal S$ the swap
$a\leftrightarrow b$ within a pair, $\mathcal W = 2 - \mathcal S$, and
$\langle\cdot,\cdot\rangle$ the sum over all amplitudes. $\mathcal D$ is the
diagonal of $\mathcal A$, $K$ the set of kept amplitudes.*

A threshold $\varepsilon$ that keeps or drops each amplitude gives an energy
with steps. When the atoms move and one integral passes $\varepsilon$, one
amplitude enters or leaves, and the energy changes by its share at once. A
geometry optimization, a force from energy differences and a potential curve
all see that step. This section replaces the yes or no by a weight. It covers
local MP2, local OP-MP3, local LinLCCD and local dRPA, which share the pattern
and the solver.

The plan is: the weight, hard virtuals of nearly equal energy, the equations
with the weight, the energy bound, what changes in the mask certificate, and the
products of amplitudes in dRPA.

| Symbol | Meaning | In the code |
|---|---|---|
| $\varepsilon$, $\rho$ | the threshold and the switch ratio | `ferric-mp2/src/cutoff.rs::Cutoff` |
| $w$ | the weight of an element, 0 to 1 | `ferric-mp2/src/cutoff.rs::Cutoff` |
| $K$ | the averages over hard virtuals close in energy | `ferric-mp2/src/near_levels.rs::NearLevels` |
| $\mathcal C$ | the level shift, diagonal | `ferric-mp2/src/ragged.rs::Denominators` |

## The weight {#lmp2-smooth-cutoff-weight}

Every element gets a weight between 0 and 1:

$$ w = s\!\left(\frac{\ln(\rho\, m/\varepsilon)}{\ln\rho - \tfrac1p\ln 2}\right), \qquad m = \big[\tfrac12(|x|^p + |y|^p)\big]^{1/p}, \qquad s(u) = u^3(10 - 15u + 6u^2), \label{eq:smooth-cutoff-weight} $$

with $x = (ia|jb)$, $y = (ib|ja)$, $u$ clamped to $[0,1]$ and $p = 8$ (for
$\rho < 2$, $p = 8\ln 2/\ln\rho$). The sharp mask of section
@sec:amplitude-lmp2 tests the larger of $|x|$ and $|y|$. $m$ is a stand-in for it
without a kink at $|x| = |y|$, and $\max(|x|,|y|)/2^{1/p} \le m \le \max(|x|,|y|)$.
So the two ends are those of the larger integral:

- $\max(|x|,|y|) \ge \varepsilon$: the element is whole. Every element that
  the sharp mask at $\varepsilon$ keeps counts in full.
- $\max(|x|,|y|) \le \varepsilon/\rho$: the element is gone.

The cutoff thus fades below $\varepsilon$ and takes nothing from the elements above
it. The default is $\rho = 2$, and $\rho = 1$ is the sharp mask at $\varepsilon$. At
$\varepsilon = 0$ every weight is 1. What has to find the elements or be small
beside the truncation error reads the lower edge $\varepsilon/\rho$
(`Cutoff::floor`): the bounds that skip pairs and virtuals, the Fock-propagated
screen, the pair-local fits, the near set of the mask certificate and the stop of the dRPA solver.

> **Verified equation @eq:smooth-cutoff-weight** · a window below the threshold
>
> For $\rho$ from 1.01 to 20 and any ratio of the two integrals, the weight is 1
> where the larger is at or above $\varepsilon$ and 0 where it is at or below
> $\varepsilon/\rho$. Its second derivative has no jump at $|x| = |y|$.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, check `weight-window` |
> | Negative control | the runner uses $p = 2$, the root mean square, whose window is wrong |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/cutoff.rs::Cutoff` |
> | Rust test | `ferric-mp2/src/cutoff.rs::the_window_lies_below_eps` |
>
> <!-- verified: id=lmp2.smooth-cutoff.weight; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=weight-window; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/cutoff.rs::Cutoff; registry=local-mp2; rust_test=ferric-mp2/src/cutoff.rs::the_window_lies_below_eps -->

The Fock-propagated screen (section @sec:amplitude-lmp2-fock-screen), on by
default in all of these methods, keeps an
element also for the size of its dressed integral over $\kappa$. Each of the two
quantities gives a weight, $w_1$ and $w_2$, and the element gets

$$ w = 1 - (1 - w_1)(1 - w_2) . \label{eq:smooth-cutoff-union} $$

It is 0 where both screens drop the element and 1 where either keeps it whole.
The larger of $w_1$ and $w_2$ would do the same at the ends, but it has a kink
where the two are equal.

## Hard virtuals of nearly equal energy {#lmp2-smooth-cutoff-near-levels}

The hard virtuals of an atom are the eigenvectors of its Fock block (section
@sec:amplitude-lmp2-hard-virtuals). Where two eigenvalues are equal, nothing
fixes the rotation of the two orbitals: turning the molecule picks another pair.
Next to such a geometry the eigenvectors are fixed, but they turn by up to 90
degrees while the atoms move by almost nothing. The integrals of each orbital turn
along, so weights read from single elements would step there. The space of
the pair does not move, and a mean square over the pair is the same for every
rotation. So the weights read, in the place of $(ia|jb)^2$ and of the squared
dressed integral, the average

$$ \bar g_{ab}^2 = \sum_{a'b'} K_{aa'}K_{bb'}\,g_{a'b'}^2, \qquad K_{aa'} = \frac{k_{aa'}}{\sum_c k_{ac}}, \qquad k_{aa'} = 1 - s\!\left(\frac{|\epsilon_a-\epsilon_{a'}|}{\delta}\right), \label{eq:smooth-cutoff-near} $$

with the $s$ of the weight, $\epsilon_a = F_{aa}$ and $\delta = 0.1$ Ha. $k$ is 0
between hard virtuals of different atoms and between a hard and a valence
virtual, and $K$ is the identity for the valence virtuals. Equal energies give
constant $K$ inside the set, so $\bar g$ does not see a rotation of it. Orbitals
further apart than $\delta$ have weights of their own, and in between $K$ is as
smooth as the energies. The rows of $K$ sum to 1, so $\varepsilon$ keeps its
meaning. A sharp mask ($\rho = 1$) does not use $K$.

The assembly finds candidates from the bound $|g_{ab}| \le q_a p_b$ before it
forms the integrals. $\bar g$ has the same bound with $\bar q_a = (\sum_{a'}
K_{aa'}q_{a'}^2)^{1/2}$ in the place of $q$, and the bound of the dressed integral,
a sum of such products, becomes the sum of their averages. The virtuals that
$\bar g$ of a candidate reads are added to the candidates.

> **Verified equation @eq:smooth-cutoff-near** · weights that do not see a rotation of equal energies
>
> In symbols, the average does not change when a pair of equal energies turns,
> with one or both virtuals of the element in the pair. For two orbitals that
> nearly cross over a path length $c$, the averaged gate changes by $O(c)$ and
> that of a single orbital by $O(1)$. The bounds hold on random factors.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, checks `near-rotation`, `near-lift`, `near-bound` |
> | Negative control | the runner averages over one of the two virtuals only, and over none |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/near_levels.rs::NearLevels` |
> | Rust test | `ferric-mp2/src/hard_set_tests.rs::a_degenerate_pair_does_not_open_the_truncated_energy` |
>
> <!-- verified: id=lmp2.smooth-cutoff.near; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=near-rotation; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/near_levels.rs::NearLevels; registry=local-mp2; rust_test=ferric-mp2/src/hard_set_tests.rs::a_degenerate_pair_does_not_open_the_truncated_energy -->

## The equations {#lmp2-smooth-cutoff-equations}

Let $W$ be the diagonal matrix of the weights, and put $t = Wy$ with

$$ \big[W\mathcal A W + (1 - W^2)\,\mathcal D\big]\,y = -WJ . $$

An element with $w = 0$ has its own equation $\mathcal D y = 0$, so it is gone.
With all weights 1 this is the equation of section @sec:amplitude-lmp2. The
matrix is positive definite and its elements are polynomials in $w$, so $y$ and
the energy are as smooth as the weights. $s$ has two zero derivatives at both
ends, so these have two continuous derivatives. On the elements with $w > 0$,
multiply by $W^{-1}$ from the left and write $t$:

$$ (\mathcal A + \mathcal C)\,t = -J, \qquad \mathcal C = \mathcal D\,\frac{1 - w^2}{w^2} \ge 0 . \label{eq:smooth-cutoff-shift} $$

This is the equation of section @sec:amplitude-lmp2 with a level shift on the
diagonal. Elements with $w = 1$ have none. For an element about to leave, take
its row alone: $t \to -w^2J/\mathcal D$, and its energy is $w^2$ times that of
the free amplitude. Both go to 0, and so does what the element contributes to
the rows of its neighbours. It leaves without a step.

The code stores the shift of the elements with $0 < w < 1$ and adds it to the
matrix-vector product and to the denominators. The rest of the solver does not
change. The diagonal of the operator is $\mathcal D/w^2$, so the preconditioned
system stays as well conditioned as before.

> **Verified equation @eq:smooth-cutoff-shift** · the switched equations as a level shift
>
> In symbols, for one element coupled to another: the row of the switched
> system is $w$ times the row of (@eq:smooth-cutoff-shift), the amplitude of a
> lone element is $-w^2J/\mathcal D$, and its limit at $w = 0$ is 0. The weight
> (@eq:smooth-cutoff-union) has the stated end values and no kink where
> $w_1 = w_2$.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, checks `shift-form`, `shift-limit`, `union` |
> | Negative control | the runner uses the shift $\mathcal D(1/w - 1)$, and the larger weight in the place of the union |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/ragged.rs::pair_blocks_gated`, `ferric-mp2/src/cutoff.rs::level_shift` |
>
> <!-- verified: id=lmp2.smooth-cutoff.shift; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=shift-form; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/ragged.rs::pair_blocks_gated,ferric-mp2/src/cutoff.rs::level_shift; registry=local-mp2 -->

## The energy is still an upper bound {#lmp2-smooth-cutoff-bound}

$t$ minimizes the Hylleraas functional with $\mathcal A + \mathcal C$ in the
place of $\mathcal A$ over the amplitudes on $K = \{w > 0\}$. The weights are
equal for $(a,b)$ and $(b,a)$, so $\mathcal C$ commutes with $\mathcal S$, and
$\langle\mathcal Wx, \mathcal Cx\rangle \ge 0$ for every $x$ because the
eigenvalues of $\mathcal W$ are 1 and 3. The functional is therefore nowhere
below the unshifted one, and equal to it on the elements with $w = 1$. Those
contain every element with an integral of size $\varepsilon$ or more:

$$ E^{*} \;\le\; E_{\mathrm{sharp}}(\{w > 0\}) \;\le\; E_w \;\le\; E_{\mathrm{sharp}}(\varepsilon) \;\le\; 0 . $$

So in the same orbitals the error is never larger than with the sharp mask at the
same $\varepsilon$. The average of @eq:smooth-cutoff-near is the one exception: an
element of an averaged group can count in part although its own integral is above
$\varepsilon$. The price of the smoothness is the work on the elements between
$\varepsilon/\rho$ and $\varepsilon$. dRPA and LinLCCD have no such bound; their
errors are measured below.

$\mathcal A + \mathcal C \ge \mathcal A$ also keeps the lower bound on the
smallest eigenvalue, so the bound (@eq:lmp2-cg-bound) on the solver error holds.

## The mask certificate {#lmp2-smooth-cutoff-certificate}

The certificate of section @sec:lmp2-mask-certificate needs only a vector $t$ of
the whole space and its residual $R = J + \mathcal At$, without the shift. On a
kept element the solution has $R = -\mathcal Ct$, not 0. The reported energy is
the unshifted functional at $t$ plus the energy of the shift:

$$ E_w - E^{*} = \sigma + \langle\mathcal W R, \mathcal A^{-1}R\rangle, \qquad \sigma = \langle\mathcal Wt, \mathcal Ct\rangle \ge 0 . \label{eq:smooth-cutoff-certificate} $$

$\sigma$ is known exactly. It is added to the upper bound, the lower bound and
the estimate. The second term is bounded as before. Its lower bound comes from a
line search along $-R/\mathcal D$, which now includes the shifted elements.

> **Verified equation @eq:smooth-cutoff-certificate** · the bound and the certificate with a level shift
>
> On a model with 3 occupied and 4 virtual orbitals, generic Fock matrices, and
> more than a fifth of the elements each off and partial: the energies are in the
> stated order, $R = -\mathcal Ct$ on the kept elements, the error equals the
> right-hand side, and $\sigma$ plus the line search is below it.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, checks `upper-bound`, `certificate`, `line-search` |
> | Negative control | the runner leaves $\sigma$ out of the error, and counts it twice in the lower bound |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_mask_certificate.rs::mask_certificate` |
> | Rust test | `ferric-mp2/tests/smooth_cutoff.rs::the_mask_certificate_brackets_a_smooth_run` |
>
> <!-- verified: id=lmp2.smooth-cutoff.certificate; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=certificate; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_mask_certificate.rs::mask_certificate; registry=local-mp2; rust_test=ferric-mp2/tests/smooth_cutoff.rs::the_mask_certificate_brackets_a_smooth_run -->

## Products of amplitudes: dRPA {#lmp2-smooth-cutoff-ring}

The Riccati equation of local dRPA (section @sec:local-drpa) has terms that
are products over a shared occupied-virtual pair. They read $B = 2J$ and the
intermediate $B + B\mathbf T$ on the pattern, and those do not go to 0 when an
element leaves: a factor of size $\varepsilon$ would vanish from every product
it enters. So the factors carry the weight too, and with $\circ$ the element-wise
product the residual on the pattern is

$$ \mathbf R = B + F(\mathbf T) + \mathcal C\circ\mathbf T + (w\circ B)\,\mathbf T + \mathbf T\,\big[w\circ(B + (w\circ B)\,\mathbf T)\big] . \label{eq:smooth-cutoff-ring} $$

$F$ is the Fock part. The first $B$ is the driver of the element itself. Its
effect goes to 0 through $\mathcal C$, and it stays whole. The energy
$\tfrac12\langle\mathbf T, B\rangle$ is smooth because $\mathbf T$ is. With all
weights 1 this is the exact equation. dRPA has no upper bound to lose.

The ladder products of LinLCCD read only $t$, and the second solve of OP-MP3
uses the symmetric $\mathcal A + \mathcal C$ of the first. Neither needs more.

> **Verified equation @eq:smooth-cutoff-ring** · the ring products without a step
>
> On the same model, one couple of elements and its mirror pass the threshold at
> a distance $\pm\delta$. The energy of the sharp mask changes by an amount that
> does not depend on $\delta$, and that of (@eq:smooth-cutoff-ring) goes to 0
> with $\delta$. With all weights 1 the solution satisfies the untruncated
> Riccati equation.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, checks `ring-step`, `ring-exact` |
> | Negative control | the runner leaves the weight off the first ring product |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/drpa_amplitude.rs::residual` |
> | Rust test | `ferric-mp2/tests/smooth_cutoff.rs::local_drpa_does_not_step` |
>
> <!-- verified: id=lmp2.smooth-cutoff.ring; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=ring-step; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/drpa_amplitude.rs::residual; registry=local-mp2; rust_test=ferric-mp2/tests/smooth_cutoff.rs::local_drpa_does_not_step -->

## Measured {#lmp2-smooth-cutoff-measured}

**Steps.** The water dimer of S22, 6-31G with cc-pvdz-ri, $\varepsilon = 10^{-3}$
Ha, all electrons. One molecule moves in 21 steps of 0.002 Å. The table gives
the largest distance of the energies from a fitted quartic (2026-12-26; the
tests in the last column print it):

| Method | sharp mask (Ha) | smooth, $\rho = 2$ (Ha) | Test |
|---|---|---|---|
| local MP2, in core and integral-direct | $2.1\times10^{-6}$ | $6.6\times10^{-10}$ | `ferric-mp2/tests/smooth_cutoff.rs` |
| local MP2, plain mask | $5.5\times10^{-6}$ | $3.3\times10^{-8}$ | same |
| local dRPA | $3.7\times10^{-7}$ | $3.2\times10^{-9}$ | same |
| local OP-MP3 | $2.0\times10^{-6}$ | $2.4\times10^{-9}$ | same |
| local LinLCCD (full) | $1.6\times10^{-6}$ | $1.6\times10^{-9}$ | `ferric-cc/tests/linlccd_amplitude.rs` |
| rs-mp2-rpa, separate operators, `coupled-rings` | $2.4\times10^{-6}$ | $1.7\times10^{-9}$ | `ferric-rpa/tests/rs_mp2_rpa_local.rs` |

The integral-direct run has its maps opened so far that they drop nothing.

**The occupied orbitals.** Two neighbouring plain Boys orbitals can have a large
Fock element, 0.30 Ha in ethane. It drives amplitudes whose integral and
Fock-dressed integral are both near $\varepsilon/2$, and such an amplitude can enter and
leave within 0.01 Å. The λ-Boys orbitals of section
@sec:amplitude-lmp2-lambda-boys reduce that element to 0.10 Ha. Largest fourth
difference of the energy along the C-C stretch of ethane, cc-pVDZ,
$\varepsilon = 10^{-4}$, $\rho = 2$ (2026-12-26). A smooth curve loses up to a factor
$10^4$ from the first step to the second, less where a feature is narrower than the
first step:

| Method | step | plain Boys (Ha) | λ-Boys (Ha) |
|---|---|---|---|
| local dRPA | 0.01 Å, 1.46 to 1.62 Å | $1.1\times10^{-6}$ | $3.9\times10^{-7}$ |
| local dRPA | 0.001 Å, 1.515 to 1.545 Å | $6.2\times10^{-10}$ | $2.7\times10^{-9}$ |
| local MP2 | 0.01 Å, 1.46 to 1.62 Å | $4.7\times10^{-5}$ | $9.6\times10^{-7}$ |
| local MP2 | 0.001 Å, 1.515 to 1.545 Å | $2.2\times10^{-5}$ | $3.8\times10^{-10}$ |
| local LinLCCD (hh), 6-31G | 0.01 Å, 1.46 to 1.62 Å | $2.0\times10^{-4}$ | $1.2\times10^{-7}$ |

The dRPA value with λ-Boys orbitals in the fine step is a curve: one amplitude fades
over 0.01 Å. At $\varepsilon = 2\times10^{-4}$, whose window ends at $10^{-4}$, plain Boys
orbitals give dRPA $2.1\times10^{-5}$ Ha in the fine step and λ-Boys orbitals
$1.4\times10^{-10}$ (`local_drpa_is_smooth_along_the_ethane_stretch`).

**Torsions.** The central bond turns by 41 steps of 0.05° around 153° (n-butane,
6-31G, $\varepsilon = 10^{-4}$). The largest fourth difference is $4.5\times10^{-6}$ Ha
with the sharp mask and $3.8\times10^{-9}$ with the defaults in local MP2, and
$2.1\times10^{-6}$ and $5.3\times10^{-8}$ Ha in local dRPA (2026-12-26).

**The error and the kept set at the same threshold.** Local MP2, all electrons,
both with the Fock screen and λ-Boys orbitals, errors against $\varepsilon = 0$
(2026-12-26). The water dimer is the first geometry of the scan above, the alkanes
are cc-pVDZ:

| System | $\varepsilon$ | error, sharp (Ha) | error, smooth (Ha) | kept, sharp | kept, smooth |
|---|---|---|---|---|---|
| water dimer | $10^{-3}$ | $4.3\times10^{-4}$ | $2.8\times10^{-4}$ | 17.1% | 26.1% |
| water dimer | $10^{-4}$ | $5.0\times10^{-6}$ | $2.8\times10^{-6}$ | 50.8% | 67.6% |
| water dimer | $10^{-5}$ | $2.1\times10^{-8}$ | $4.9\times10^{-9}$ | 75.6% | 88.1% |
| n-butane | $10^{-3}$ | $2.0\times10^{-2}$ | $1.6\times10^{-2}$ | 3.6% | 7.4% |
| n-butane | $10^{-4}$ | $6.5\times10^{-4}$ | $4.2\times10^{-4}$ | 24.5% | 36.7% |
| n-octane | $10^{-3}$ | $5.2\times10^{-2}$ | $4.2\times10^{-2}$ | 0.6% | 1.3% |
| n-octane | $10^{-4}$ | $2.7\times10^{-3}$ | $2.0\times10^{-3}$ | 5.0% | 8.4% |

The larger kept set is the price: its work, and in local dRPA also its memory.

**The sharp settings.** $\rho = 1$ (`switch_ratio = 1`) is only the mask. dRPA,
LinLCCD and rs-mp2-rpa used it with `fock_screen = false` and `lambda_boys = 0`, and
dRPA then stopped at $0.1\,\varepsilon$ (Python `eps_rtol_factor=0.1`). The hard
virtuals of section @sec:amplitude-lmp2-hard-virtuals have no key, so older
energies at $\varepsilon > 0$ are not restored. At $\varepsilon = 0$ the choice
does not matter, unless the distance maps of the integral-direct path cut the hard
virtuals: n-octane, 6-31G, moved by $8.6\times10^{-8}$ Ha
(`ferric-mp2/tests/lmp2_assembly_pin.rs`). The periodic gamma-point LMP2 has
$\rho = 2$ as its default too.

**Equal energies.** Ammonia with three N-H bonds of 1 Å, cc-pVDZ, in four
orientations: the energies agree to $3\times10^{-15}$ Ha. With a weight for each
orbital alone they differ by $1.2\times10^{-5}$ Ha at $\varepsilon = 3\times10^{-3}$ and
$3.3\times10^{-7}$ at $3\times10^{-4}$, both with $\rho = 3$. Along a path that passes this geometry at 0.0005 Å
in steps of 0.002 Å, the distance from a quartic is $2.6\times10^{-7}$ Ha with
the average and $3.5\times10^{-5}$ without (2026-12-26,
`ferric-mp2/src/hard_set_tests.rs`).

For n-butane and n-octane in cc-pVDZ see the recovery table of section
@sec:amplitude-lmp2-lambda-boys.

## What can still step {#lmp2-smooth-cutoff-scope}

- **The maps of the integral-direct path** (section @sec:integral-direct): the
  fitting radius, the virtual radius and the orbital tail cutoff are sharp and on
  by default there.
- **The optional pair gate** (@eq:amplitude-lmp2-4) and the optional local fits.
  They are off unless named.
- **The hard virtuals where they are picked by rank**: after the SCF dropped
  linearly dependent functions, and in the periodic code (section
  @sec:amplitude-lmp2-hard-virtuals).
- **The localized occupied orbitals**, if two localizations are equally good.
- **Amplitudes driven by the occupied couplings, an open defect.** The screen reads
  the couplings between virtual orbitals only. λ-Boys orbitals make the occupied
  ones smaller, not zero. On the C-C stretch of ethane (cc-pVDZ) at
  $\varepsilon = 2\times10^{-5}$ the local MP2 energy rises by $4\times10^{-7}$ Ha at 1.49 Å
  and falls back within 0.02 Å (not at $10^{-5}$, where these amplitudes are whole). It is continuous, but too fast for a geometry
  optimizer that works at that size. Torsions of n-butane and butadiene (6-31G,
  $\varepsilon = 10^{-4}$) had features of 0.05 to 0.4 μHa over about a degree with a
  window of the same width at twice the size; their cause was not traced. In a prototype a dressed integral that also
  reads the occupied couplings removes the ethane feature.
- **The PNO methods** (section @sec:pno-dlpno), which have their own thresholds.

## Sources

| Source | Used for |
|---|---|
| section @sec:lmp2-mask-certificate | the error as a quadratic form |
| `scripts/lmp2_smooth_cutoff_sympy.py` | the verified boxes |
