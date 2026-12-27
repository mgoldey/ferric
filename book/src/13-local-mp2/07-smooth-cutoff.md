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
quantities gives a weight, $w_1$ and $w_2$. The occupied Fock couplings (next
section) give a third, $w_3$. The element gets

$$ w = 1 - \prod_k (1 - w_k) . \label{eq:smooth-cutoff-union} $$

It is 0 where all screens drop the element and 1 where one of them keeps it whole.
The largest $w_k$ would do the same at the ends, but it has a kink
where two are equal.

## The occupied couplings {#lmp2-smooth-cutoff-occupied}

Localized occupied orbitals have Fock elements $F_{ik}$ between them. They drive
amplitudes whose own integral and whose integral dressed with the virtual
couplings both pass 0 at about the same geometry. Such an element would leave
and come back within a few thousandths of an Å. The third gate sees it:

$$ o^{ij}_{ab} = \frac{n^{ij}_{ab}}{\kappa\,\mathcal D^{ij}_{ab}}, \qquad n^{ij} = \sum_{k\ne i} F_{ik}J^{kj} + \sum_{k\ne j}F_{kj}J^{ik} = U_i^{\mathsf T}B_j + B_i^{\mathsf T}U_j, \qquad U_i = \sum_{k\ne i}F_{ik}B_k . \label{eq:smooth-cutoff-occupied} $$

$n/\mathcal D$ is what these couplings add to the residual at the first
amplitudes $-J/\mathcal D$, with the denominator of $(i,j)$ for all the pairs in
the sum. That makes $n$ a product of three-index columns: $U_i$ is the factor of
the orbital $\sum_{k\ne i}F_{ik}\phi_k$, so the integral-direct path forms it as
one more occupied orbital, with the fitting domain of $i$. The gate comes with
the Fock screen and uses its $\kappa$. A sharp mask ($\rho = 1$) does not use it.

$o^{ij}_{ab} = o^{ji}_{ba}$, and $m$ does not change when $x$ and $y$ swap, so the
weight and the level shift are the same for $(ij,ab)$ and $(ji,ba)$. The solver
that stores one half of the pairs relies on that. The bound
$|o_{ab}| \le u_{ia}q_{jb} + q_{ia}u_{jb}$ holds, with $q$ the
norms of the columns of $B$ and $u$ those of $U$ over the least denominator.

The first form of $n$ mixes no virtuals. The in-core path therefore forms it for
all pairs at once on a block of virtuals by a block of virtuals, and has the
weights, and with them the candidates of this gate, before the pairs are built. It
keeps the integrals of as many of these tiles as the memory budget holds and makes
the others a second time, from the same products and so with the same bits.

> **Verified equation @eq:smooth-cutoff-occupied** · the gate on the occupied couplings
>
> On the model of the certificate below, with a common occupied energy: the gate
> is the occupied off-diagonal part of $\mathcal A$ applied to $-J/\mathcal D$,
> over $-\mathcal D$; the factor form gives the same $n$; $n$ has the pair
> symmetry and not the virtual one; and the bound holds on every element.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, checks `occupied-gate`, `occupied-swap`, `occupied-bound` |
> | Negative control | the runner flips the sign of the couplings, and reads those of the first occupied only |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/ragged.rs::occupied_gate` |
> | Rust test | `ferric-mp2/tests/smooth_cutoff.rs::amplitudes_of_the_occupied_couplings_do_not_leave_with_a_step` |
>
> <!-- verified: id=lmp2.smooth-cutoff.occupied; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=occupied-gate; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/ragged.rs::occupied_gate; registry=local-mp2; rust_test=ferric-mp2/tests/smooth_cutoff.rs::amplitudes_of_the_occupied_couplings_do_not_leave_with_a_step -->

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

## The maps of the integral-direct path {#lmp2-smooth-cutoff-maps}

The integral-direct path (section @sec:integral-direct) drops whole pieces before
any amplitude is known. Each of these maps gets a window at a fixed ratio of its
key. $s$ is the function of the weight, and a sharp mask ($\rho = 1$) has sharp
maps.

**Orbital tails** (`ao_tail`, $\tau$). The coefficients of an orbital on one atom
are multiplied by a weight that reads their norm:

$$ \tilde C_{\mu p} = w_{Ap}\,C_{\mu p}, \quad \mu \in A, \qquad w_{Ap} = s\!\left(\frac{\ln(3n_{Ap}/\tau)}{\ln 3}\right), \qquad n_{Ap}^2 = \sum_{\mu\in A} C_{\mu p}^2 . \label{eq:smooth-cutoff-tail} $$

The integrals are those of the orbitals $\tilde C$ in every place where the path
transforms them, the dressed occupieds included. A part is whole from $n_{Ap} = \tau$ on and gone at $\tau/3$. The norm is never
below the largest coefficient of a shell of the atom, which the sharp map compares
with $\tau$, so every shell the sharp map reads is whole. The norm runs over the whole
atom and not over a shell, so it does not change when the functions of the atom
turn with the frame or mix between shells of one angular momentum.

> **Verified equation @eq:smooth-cutoff-tail** · a weight that does not see the frame of the atom
>
> In symbols, $n_{Ap}$ does not change under an orthogonal mixing of the atom's
> functions; the largest coefficient, which the sharp map reads, does.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, check `tail-norm` |
> | Negative control | the runner reads the largest coefficient |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_direct/smooth_maps.rs::without_tails` |
> | Rust test | `ferric-mp2/tests/smooth_cutoff.rs::the_orbital_tails_do_not_step` |
>
> <!-- verified: id=lmp2.smooth-cutoff.tail; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=tail-norm; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_direct/smooth_maps.rs::without_tails; registry=local-mp2; rust_test=ferric-mp2/tests/smooth_cutoff.rs::the_orbital_tails_do_not_step -->

**The skip of shell triples** (`schwarz_skip`, $\sigma$). The integrals
$(P\vert\mu\nu)$ of a shell triple are multiplied by
$s(\ln(2\beta/\sigma)/\ln 2)$, and not evaluated where that is 0 (at $\beta \le \sigma/2$). $\beta$ bounds
what one of them adds to a transformed integral:

$$ \beta = \Big[\sum_{P}(P\vert P)\Big]^{1/2} \Big[\sum_{\mu\nu}(\mu\nu\vert\mu\nu)\Big]^{1/2} \Big[1 + (r^o_\mu r^v_\nu + r^v_\mu r^o_\nu)^2\Big]^{1/2}, \qquad (r^o_\mu)^2 = \sum_{\mu,i} C_{\mu i}^2 . \label{eq:smooth-cutoff-skip} $$

The sums run over the functions of the shells, $r^v$ is $r^o$ for the virtuals.
The bound of the sharp map takes the largest element of each set and
$\max(1, \cdot)$. Those have kinks, and they turn with the frame. $\beta$ is
never below it, so every triple the sharp map keeps is whole.

> **Verified equation @eq:smooth-cutoff-skip** · a smooth bound of a shell triple
>
> On random factors: every transformed contribution
> $|(C_{\mu i}C_{\nu a} + C_{\nu i}C_{\mu a})(P\vert\mu\nu)|$ is at most $\beta$, and
> so is the sharp bound. In symbols, the sum of a diagonal does not change under an
> orthogonal mixing of the functions of a shell.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, check `skip-bound` |
> | Negative control | the runner leaves out one of the two orientations |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_direct/smooth_maps.rs::smooth_triple_factors` |
> | Rust test | `ferric-mp2/tests/smooth_cutoff.rs::the_shell_triple_skip_does_not_step` |
>
> <!-- verified: id=lmp2.smooth-cutoff.skip; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=skip-bound; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_direct/smooth_maps.rs::smooth_triple_factors; registry=local-mp2; rust_test=ferric-mp2/tests/smooth_cutoff.rs::the_shell_triple_skip_does_not_step -->

**The virtual radius** (`virt_radius`, $R$). A virtual $a$ belongs to the pair
$(i,j)$ if its centroid is within $R' = R/0.9$ of that of $i$ or of $j$. With the distance
$r_{ia}$, the weight of the element gets two more factors:

$$ w \to w\,h_a h_b, \qquad h_a = 1 - (1 - s_{ia})(1 - s_{ja}), \qquad s_{ia} = s\!\left(\frac{R' - r_{ia}}{R' - R}\right) . \label{eq:smooth-cutoff-radius} $$

$h_a$ is 1 up to $R$ from either centroid and 0 from $R'$ on. The window lies outside
$R$, so every element of the sharp radius is whole: the space of the sharp radius is
part of the smooth one, and since the energy is variational it is not higher. In
n-decane (6-31G, all amplitudes, default $R$) the error is $3.7\times10^{-8}$ Ha
against $8.7\times10^{-8}$ Ha for the sharp radius. A window inside $R$, from $0.9\,R$
to $R$, gives $1.9\times10^{-7}$ Ha. $h_ah_b$ is the same for
$(b,a)$, and for $(j,i)$, so the level shift stays symmetric and the
energy an upper bound. This also holds at $\varepsilon = 0$, where the other weight
is 1: with a radius set, that limit is not the full amplitude space.

> **Verified equation @eq:smooth-cutoff-radius** · the factor of a distance domain
>
> In symbols, $h_a$ is 0 where both distances are $R'$ or more and 1 where one is
> $R$ or less, and it has two continuous derivatives at both ends. On the
> model of the certificate, one couple of elements leaves without a step as a
> virtual passes $R'$. An energy with weight 1 on a set of elements is not above that of
> the sharp mask on that set, whatever the other weights.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_smooth_cutoff_sympy.py`, checks `reach`, `reach-step`, `reach-below` |
> | Negative control | the runner takes $s_{ia}s_{ja}$ in the place of $h_a$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_direct/smooth_maps.rs::pair_reach` |
> | Rust test | `ferric-mp2/tests/smooth_cutoff.rs::the_virtual_radius_does_not_step` |
>
> <!-- verified: id=lmp2.smooth-cutoff.radius; script=scripts/lmp2_smooth_cutoff_sympy.py; claim=reach; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_direct/smooth_maps.rs::pair_reach; registry=local-mp2; rust_test=ferric-mp2/tests/smooth_cutoff.rs::the_virtual_radius_does_not_step -->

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

**The occupied couplings.** Two neighbouring plain Boys orbitals can have a large
Fock element, 0.30 Ha in ethane. The λ-Boys orbitals of section
@sec:amplitude-lmp2-lambda-boys reduce it to 0.10 Ha. The amplitudes that such an
element drives are what the gate of section @sec:lmp2-smooth-cutoff-occupied keeps.
Largest fourth difference of the energy along the C-C stretch of ethane, cc-pVDZ, all
electrons (2026-12-26, `energies_along_paths` in `ferric-mp2/tests/smooth_cutoff.rs`).
The first three rows have a step of 0.01 Å, where the curvature of the smooth error itself
shows; the others have 0.001 Å:

| Method, path | $\varepsilon$ | sharp mask, λ-Boys (Ha) | $\rho = 2$, plain Boys (Ha) | $\rho = 2$, λ-Boys (Ha) |
|---|---|---|---|---|
| local MP2, 1.46 to 1.62 Å | $10^{-4}$ | $1.1\times10^{-5}$ | $2.2\times10^{-7}$ | $2.1\times10^{-7}$ |
| local dRPA, 1.46 to 1.62 Å | $10^{-4}$ | $2.4\times10^{-6}$ | $4.0\times10^{-7}$ | $3.8\times10^{-7}$ |
| local LinLCCD (hh), 6-31G, 1.46 to 1.62 Å | $10^{-4}$ | $2.5\times10^{-6}$ | $2.6\times10^{-7}$ | $1.2\times10^{-7}$ |
| local MP2, 1.515 to 1.545 Å | $10^{-4}$ | $2.9\times10^{-6}$ | $2.3\times10^{-10}$ | $1.9\times10^{-10}$ |
| local dRPA, 1.515 to 1.545 Å | $10^{-4}$ | $1.4\times10^{-6}$ | $3.6\times10^{-11}$ | $3.4\times10^{-11}$ |
| local MP2, 1.475 to 1.505 Å | $2\times10^{-5}$ | $1.6\times10^{-6}$ | $2.7\times10^{-9}$ | $7.4\times10^{-10}$ |

With the gate plain Boys orbitals are as smooth as λ-Boys ones. Their error is larger:
$4.2\times10^{-5}$ against $2.2\times10^{-5}$ Ha in local MP2 at 1.53 Å and
$\varepsilon = 10^{-4}$. Without the gate the local MP2 error rises from 140 to 548 nHa
and falls back between 1.481 and 1.497 Å at $\varepsilon = 2\times10^{-5}$ (dense
model). With it the error stays between 124 and 133 nHa from 1.475 to 1.505 Å.

What is left is not a step. The truncation error varies smoothly along a path, and the
switch has a jump in its third derivative at the two ends of the window.

**Torsions.** The central bond turns by 41 steps of 0.05° around 153° (n-butane,
6-31G, $\varepsilon = 10^{-4}$). The largest fourth difference is $4.5\times10^{-6}$ Ha
with the sharp mask and $2.8\times10^{-10}$ with the defaults in local MP2, and
$2.1\times10^{-6}$ and $1.0\times10^{-9}$ Ha in local dRPA (2026-12-26).

**The error and the kept set at the same threshold.** Local MP2, all electrons,
both with the Fock screen and λ-Boys orbitals, errors against $\varepsilon = 0$
(2026-12-26). The water dimer is the first geometry of the scan above, the alkanes
are cc-pVDZ:

| System | $\varepsilon$ | error, sharp (Ha) | error, smooth (Ha) | kept, sharp | kept, smooth |
|---|---|---|---|---|---|
| water dimer | $10^{-3}$ | $4.3\times10^{-4}$ | $2.8\times10^{-4}$ | 17.1% | 26.1% |
| water dimer | $10^{-4}$ | $5.0\times10^{-6}$ | $2.6\times10^{-6}$ | 50.8% | 67.7% |
| water dimer | $10^{-5}$ | $2.1\times10^{-8}$ | $2.5\times10^{-9}$ | 75.6% | 88.2% |
| n-butane | $10^{-3}$ | $2.0\times10^{-2}$ | $1.6\times10^{-2}$ | 3.6% | 7.4% |
| n-butane | $10^{-4}$ | $6.5\times10^{-4}$ | $4.1\times10^{-4}$ | 24.5% | 36.7% |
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

- **The fitting radius of the integral-direct path** (`aux_radius`, section
  @sec:integral-direct-domain-local-fit). It is sharp and on by default there. On
  n-hexane (6-31G, default 10 Bohr) an atom that enters the domain of a pair changes
  the local MP2 energy by up to $2\times10^{-6}$ Ha (prototype, 2026-12-26).
  Section @sec:lmp2-robust-local-fit derives a fit without this step; the code does
  not have it yet.
- **The optional pair gate** (@eq:amplitude-lmp2-4) and the optional local fits.
  They are off unless named.
- **The hard virtuals where they are picked by rank**: after the SCF dropped
  linearly dependent functions, and in the periodic code (section
  @sec:amplitude-lmp2-hard-virtuals).
- **The localized occupied orbitals**, if two localizations are equally good.
- **The PNO methods** (section @sec:pno-dlpno), which have their own thresholds.

## Sources

| Source | Used for |
|---|---|
| section @sec:lmp2-mask-certificate | the error as a quadratic form |
| `scripts/lmp2_smooth_cutoff_sympy.py` | the verified boxes |
