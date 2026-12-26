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

$$ w = s\!\left(\frac{\ln(g/\varepsilon)}{\ln\rho}\right), \qquad g^2 = \tfrac12\big[(ia|jb)^2 + (ib|ja)^2\big], \qquad s(u) = u^3(10 - 15u + 6u^2), $$

with $u$ clamped to $[0,1]$. An element is gone for $g \le \varepsilon$ and
whole for $g \ge \rho\,\varepsilon$. The default is $\rho = 2$. $\rho = 1$ is
the sharp mask of section @sec:amplitude-lmp2, which tests the larger of the
two integrals in the place of $g$. So the kept set is the same for every
$\rho > 1$, and another one for $\rho = 1$: an element with
$|(ia|jb)| = 1.3\,\varepsilon$ and $(ib|ja) = 0$ passes the sharp test and has
$g = 0.92\,\varepsilon$. At $\varepsilon = 0$ every weight is 1.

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

$o^{ij}_{ab} = o^{ji}_{ba}$, and $g$ is an rms over the virtual swap, so the
weight and the level shift are the same for $(ij,ab)$ and $(ji,ba)$. The solver
that stores one half of the pairs relies on that. Before any integral is formed,
$|o_{ab}| \le u_{ia}q_{jb} + q_{ia}u_{jb}$ finds the candidates, with $q$ the
norms of the columns of $B$ and $u$ those of $U$ over the least denominator.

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
below the unshifted one, and equal to it on the elements with $w = 1$:

$$ E^{*} \;\le\; E_{\mathrm{sharp}}(\{w > 0\}) \;\le\; E_w \;\le\; E_{\mathrm{sharp}}(\{w = 1\}) \;\le\; 0 . $$

The error is larger than with a sharp mask at the same $\varepsilon$. It
is the price of the smoothness: the elements between $\varepsilon$ and
$\rho\,\varepsilon$ count in part. For the accuracy of a
sharp mask at $\varepsilon$, use a smaller $\varepsilon$ here, down to
$\varepsilon/\rho$.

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

$$ \tilde C_{\mu p} = w_{Ap}\,C_{\mu p}, \quad \mu \in A, \qquad w_{Ap} = s\!\left(\frac{\ln(n_{Ap}/\tau)}{\ln 3}\right), \qquad n_{Ap}^2 = \sum_{\mu\in A} C_{\mu p}^2 . \label{eq:smooth-cutoff-tail} $$

The integrals are those of the orbitals $\tilde C$ in every place where the path
transforms them, the dressed occupieds included. The norm runs over the whole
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
$s(\ln(\beta/\sigma)/\ln 2)$, and not evaluated where that is 0. $\beta$ bounds
what one of them adds to a transformed integral:

$$ \beta = \Big[\sum_{P}(P\vert P)\Big]^{1/2} \Big[\sum_{\mu\nu}(\mu\nu\vert\mu\nu)\Big]^{1/2} \Big[1 + (r^o_\mu r^v_\nu + r^v_\mu r^o_\nu)^2\Big]^{1/2}, \qquad (r^o_\mu)^2 = \sum_{\mu,i} C_{\mu i}^2 . \label{eq:smooth-cutoff-skip} $$

The sums run over the functions of the shells, $r^v$ is $r^o$ for the virtuals.
The bound of the sharp map takes the largest element of each set and
$\max(1, \cdot)$. Those have kinks, and they turn with the frame. $\beta$ is
never below it.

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
| local MP2, in core and integral-direct | $2.1\times10^{-6}$ | $9.8\times10^{-10}$ | `ferric-mp2/tests/smooth_cutoff.rs` |
| local MP2, plain mask | $5.5\times10^{-6}$ | $3.2\times10^{-9}$ | same |
| local dRPA | $3.7\times10^{-7}$ | $3.3\times10^{-9}$ | same |
| local OP-MP3 | $2.0\times10^{-6}$ | $2.9\times10^{-10}$ | same |
| local LinLCCD (full) | $1.6\times10^{-6}$ | $9.5\times10^{-10}$ | `ferric-cc/tests/linlccd_amplitude.rs` |
| rs-mp2-rpa, separate operators, `coupled-rings` | $2.4\times10^{-6}$ | $1.8\times10^{-9}$ | `ferric-rpa/tests/rs_mp2_rpa_local.rs` |

The integral-direct run has its maps opened so far that they drop nothing.

**The occupied orbitals.** Two neighbouring plain Boys orbitals can have a large
Fock element, 0.30 Ha in ethane. It drives amplitudes whose integral and
Fock-dressed integral are both near $\varepsilon$, and such an amplitude can enter and
leave within 0.01 Å. The λ-Boys orbitals of section
@sec:amplitude-lmp2-lambda-boys reduce that element to 0.10 Ha. Largest fourth
difference of the energy along the C-C stretch of ethane, cc-pVDZ,
$\varepsilon = 10^{-4}$, $\rho = 2$ (2026-12-26). A smooth curve loses a factor
$10^4$ from the first step to the second:

| Method | step | plain Boys (Ha) | λ-Boys (Ha) |
|---|---|---|---|
| local dRPA | 0.01 Å, 1.46 to 1.62 Å | $9.8\times10^{-5}$ | $9.8\times10^{-7}$ |
| local dRPA | 0.001 Å, 1.515 to 1.545 Å | $1.3\times10^{-5}$ | $1.2\times10^{-10}$ |
| local MP2 | 0.01 Å, 1.46 to 1.62 Å | $1.3\times10^{-4}$ | $2.0\times10^{-6}$ |
| local MP2 | 0.001 Å, 1.515 to 1.545 Å | $1.1\times10^{-6}$ | $1.7\times10^{-10}$ |
| local LinLCCD (hh), 6-31G | 0.01 Å, 1.46 to 1.62 Å | $1.0\times10^{-4}$ | $8.3\times10^{-7}$ |

**Torsions.** The central bond turns by 41 steps of 0.05° around 153° (n-butane,
6-31G, $\varepsilon = 10^{-4}$). The largest fourth difference is $4.5\times10^{-6}$ Ha
with the sharp mask and $2.1\times10^{-9}$ with the defaults in local MP2, and
$2.1\times10^{-6}$ and $3.1\times10^{-8}$ Ha in local dRPA (2026-12-26).

**The price.** The error of the default local MP2 for the first geometry of the
water scan, against $\varepsilon = 0$:

| $\varepsilon$ | sharp (Ha) | smooth (Ha) | kept, sharp | kept, smooth |
|---|---|---|---|---|
| $10^{-3}$ | $4.3\times10^{-4}$ | $9.6\times10^{-4}$ | 17.1% | 16.6% |
| $10^{-4}$ | $5.0\times10^{-6}$ | $2.0\times10^{-5}$ | 50.8% | 52.4% |
| $10^{-5}$ | $2.1\times10^{-8}$ | $8.7\times10^{-8}$ | 75.6% | 83.5% |

At equal error the smooth cutoff keeps more elements than the sharp mask. All
electrons, def2-SVP, both with the Fock screen and λ-Boys orbitals; the errors are
against $\varepsilon = 0$ and the smooth values are interpolated between half
decades (2026-12-26):

| System | Method | sharp $\varepsilon$ | error (Ha) | kept, sharp | kept, smooth | ratio |
|---|---|---|---|---|---|---|
| n-butane | local MP2 | $10^{-3}$ | $2.0\times10^{-2}$ | 3.5% | 5.9% | 1.68 |
| n-butane | local MP2 | $10^{-4}$ | $6.3\times10^{-4}$ | 24.3% | 32.1% | 1.32 |
| n-butane | local dRPA | $10^{-3}$ | $5.2\times10^{-3}$ | 7.2% | 10.8% | 1.51 |
| n-butane | local dRPA | $10^{-4}$ | $1.1\times10^{-4}$ | 35.0% | 43.3% | 1.24 |
| 8 waters | local MP2 | $10^{-3}$ | $1.5\times10^{-2}$ | 0.23% | 0.37% | 1.63 |
| 8 waters | local MP2 | $10^{-4}$ | $8.0\times10^{-4}$ | 1.8% | 2.7% | 1.51 |
| 8 waters | local dRPA | $10^{-3}$ | $4.9\times10^{-3}$ | 0.43% | 0.69% | 1.62 |

The smooth $\varepsilon$ that matches is 1.7 to 2.0 times smaller. At the same
$\varepsilon$ the error is 2 to 4 times larger in most cases. LinLCCD (hh) of
ammonia, cc-pVDZ, at $10^{-5}$ is worse: $9.1\times10^{-8}$ Ha against
$2.7\times10^{-9}$ with the sharp mask, no Fock screen, plain Boys orbitals and
hard virtuals picked by rank, 34 times.

**The sharp settings.** $\rho = 1$ (`switch_ratio = 1`) is only the mask. dRPA,
LinLCCD and rs-mp2-rpa used it with `fock_screen = false` and `lambda_boys = 0`, and
dRPA stopped at $0.1\,\varepsilon$ (Python `eps_rtol_factor=0.1`). The hard
virtuals of section @sec:amplitude-lmp2-hard-virtuals have no key, so older
energies at $\varepsilon > 0$ are not restored. At $\varepsilon = 0$ the choice
does not matter, unless the distance maps of the integral-direct path cut the hard
virtuals: n-octane, 6-31G, moved by $8.6\times10^{-8}$ Ha
(`ferric-mp2/tests/lmp2_assembly_pin.rs`). The periodic gamma-point LMP2 has
$\rho = 2$ as its default too.

**Equal energies.** Ammonia with three N-H bonds of 1 Å, cc-pVDZ, in four
orientations: the energies agree to $3\times10^{-15}$ Ha. With a weight for each
orbital alone they differ by $1.1\times10^{-5}$ Ha at $\varepsilon = 10^{-3}$ and
$4.4\times10^{-7}$ at $10^{-4}$ with $\rho = 3$. Along a path that passes this geometry at 0.0005 Å
in steps of 0.002 Å, the distance from a quartic is $2.2\times10^{-7}$ Ha with
the average and $3.1\times10^{-5}$ without (2026-12-26,
`ferric-mp2/src/hard_set_tests.rs`).

For n-butane and n-octane in cc-pVDZ see the recovery table of section
@sec:amplitude-lmp2-lambda-boys.

## What can still step {#lmp2-smooth-cutoff-scope}

- **The fitting radius of the integral-direct path** (`aux_radius`, section
  @sec:integral-direct-domain-local-fit). It is sharp and on by default there. On
  n-hexane (6-31G, default 10 Bohr) an atom that enters the domain of a pair changes
  the local MP2 energy by up to $2\times10^{-6}$ Ha (prototype, 2026-12-26).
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
