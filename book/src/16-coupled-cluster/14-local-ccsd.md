# Local CCSD and linearized CCSD on an amplitude threshold {#local-ccsd}

<!-- status: edit; registry: ccsd-local -->

The pair excitations of local CCD act on orbitals that Hartree–Fock fixed. The
single excitations of CCSD let those orbitals relax in the field of the
correlated pairs. Local CCSD adds them to local CCD (section @sec:local-ccd)
with the same mask on the doubles. Local linearized CCSD (LCCSD) keeps only the
terms of order 0 and 1 in the amplitudes (section @sec:closed-shell-lccsd); it is
also known as CEPA(0).

The plan: put the singles into the three-index factors, so that the doubles
equation is the one of local CCD; add the singles equation; take the
linear part; then choose which singles to keep.

ferric runs local LCCSD (`ferric-cc/src/lccsd_amplitude.rs`, Python
`run_lccsd`). It has no local CCSD in Rust. The equations of both run in
`scripts/local_ccsd_proto.py`, on dense masked arrays.

| Symbol | Meaning |
|---|---|
| $i, j, k, l$ / $a, b, c, d$ | active localized occupied / localized virtual orbitals |
| $t_i^a$; $T_{ia,jb} = t_{ij}^{ab}$ | singles; doubles as a compound matrix |
| $\tilde T$, $V$, $\tilde V$, $J$, $U = 2T - \tilde T$, $S$, $\mathcal P$ | as in section @sec:local-ccd-equations |
| $B^P_{pq}$ | RI factors, $(pq\vert rs) = \sum_P B^P_{pq}B^P_{rs}$ |

## The equations {#local-ccsd-equations}

**Dress the factors.** $\hat T_1$ is a one-electron operator, so
$e^{-\hat T_1}\hat He^{\hat T_1}$ is again a one- and two-electron Hamiltonian.
Its integrals are those of $\hat H$ with every creation index $a$ replaced by
$a - \sum_k t_k^a k$ and every annihilation index $i$ by $i + \sum_c t_i^c c$, as
in CC2 (section @sec:cc2-equations). Applied to one factor,

$$
\begin{aligned}
\hat B_{ki} &= B_{ki} + \textstyle\sum_c B_{kc}t_i^c, &
\hat B_{ac} &= B_{ac} - \textstyle\sum_k t_k^aB_{kc}, \\
\hat B_{ai} &= B_{ai} + \textstyle\sum_c\hat B_{ac}t_i^c - \sum_k t_k^aB_{ki}, &
\hat B_{kc} &= B_{kc}.
\end{aligned} \label{eq:local-ccsd-dressing}
$$

**Dress the Fock matrix.** The density of the singles adds a Coulomb and an
exchange field to $f$. With $g^P = \sum_{kc}B^P_{kc}t_k^c$,

$$ G_{pq} = f_{pq} + \sum_P\Big[2g^PB^P_{pq} - \sum_{kc}B^P_{pc}\,t_k^c\,B^P_{kq}\Big], \label{eq:local-ccsd-fock} $$

and $\hat f$ follows from $G$ by the rule of (@eq:local-ccsd-dressing):
$\hat f_{kc} = G_{kc}$, $\hat f_{ki} = G_{ki} + \sum_cG_{kc}t_i^c$, and so on.
$f_{ia} = 0$, but $\hat f_{ai}$ and $\hat f_{kc}$ are not zero.

**The doubles.** CCSD is CCD of the dressed Hamiltonian. The residual
of local CCD (@eq:local-ccd-residual) therefore holds with dressed integrals in
the places the dressing reaches:

$$
\begin{aligned}
R &= \hat V + \hat F(T) + \widehat{\mathrm{HH}}(T) + \widehat{\mathrm{PP}}(T)
 + \mathcal P\big\{W_1U - W_2T - S(W_2\tilde T)\big\}, \\
W_1 &= \hat K + \tfrac12\big(M - T\tilde V\big), \qquad
W_2 = \hat J - \tfrac12\tilde T\tilde V, \qquad M = UV, \\
\hat V_{ia,jb} &= (ai|bj)^{\wedge}, \qquad
\hat K_{ia,kc} = (ai|kc)^{\wedge}, \qquad
\hat J_{ia,kc} = (ki|ac)^{\wedge} .
\end{aligned} \label{eq:local-ccsd-doubles}
$$

$\hat F(T)$ is (@eq:local-ccd-fock) with the matrices
$\hat f_{ac} - \sum_kM_{ka,kc}$ and $\hat f_{ki} + \sum_cM_{ic,kc}$, and the
ladders are those of (@eq:local-ccd-ladders) with $(ki|lj)^{\wedge}$ and
$(ac|bd)^{\wedge}$. $V$ and $\tilde V$ inside $M$, $W_1$, $W_2$ and the hole-hole
dressing stay bare, because both of their pairs are $(kc)$.

**The singles.** With
$Y^P_{ia} = \sum_{kc}U_{ia,kc}B^P_{kc}$ the two terms with three
virtual or three occupied labels need no four-index integral:

$$ R_i^a = \hat f_{ai} + \sum_{kc}U_{ia,kc}\hat f_{kc} + \sum_{Pc}\hat B^P_{ac}Y^P_{ic} - \sum_{Pk}\hat B^P_{ki}Y^P_{ka} . \label{eq:local-ccsd-singles} $$

These are the steps of CC2, with the iterated $T$ in the place of its
explicit doubles (`ferric-cc/src/cc2.rs::cc2_on`). At $t_i^a = 0$ the singles
residual is $\sum_{Pc}B_{ac}Y_{ic} - \sum_{Pk}B_{ki}Y_{ka}$: the doubles drive
the singles, so $t_i^a$ starts at second order.

**The energy** is

$$ E_c = \sum_{ia,jb}V_{ia,jb}U_{ia,jb} + 2\sum_P(g^P)^2 - \sum_{P,kl}M^P_{kl}M^P_{lk}, \qquad M^P_{kl} = \sum_cB^P_{kc}t_l^c . \label{eq:local-ccsd-energy} $$

**The linear part.** Keep the terms of order 0 and 1 in $(t_1, T)$. Only the
first-order part of $\hat B_{ai}$ survives,
$\delta B_{ia} = \sum_cB_{ac}t_i^c - \sum_kt_k^aB_{ki}$, and

$$
\begin{aligned}
R &= V + F(T) + \mathrm{HH}_0(T) + \mathrm{PP}(T)
 + \mathcal P\Big\{\textstyle\sum_P\delta B^P_{ia}B^P_{jb} + VU - JT - S(J\tilde T)\Big\}, \\
R_i^a &= \textstyle\sum_cf_{ac}t_i^c - \sum_kf_{ki}t_k^a
 + \sum_{kc}\big[2(ia|kc) - (ki|ac)\big]t_k^c
 + \sum_{Pc}B^P_{ac}Y^P_{ic} - \sum_{Pk}B^P_{ki}Y^P_{ka}, \\
E_c &= \textstyle\sum V_{ia,jb}U_{ia,jb},
\end{aligned} \label{eq:local-ccsd-linear}
$$

with the bare hole-hole coefficients in $\mathrm{HH}_0$. Without the singles and
the braces this is LinLCCD.

> **Verified equation {#eq:local-ccsd-residuals}** · the factor form is closed-shell CCSD in localized orbitals
>
> With random non-diagonal $f_{oo}$ and $f_{vv}$, the residuals
> (@eq:local-ccsd-singles) and (@eq:local-ccsd-doubles) equal the brute-force
> projections $\langle\Phi_\mu|e^{-\hat T}\hat He^{\hat T}|\Phi_0\rangle$,
> $\hat T = \hat T_1 + \hat T_2$, and (@eq:local-ccsd-energy) the brute-force
> energy. The dressing (@eq:local-ccsd-dressing) holds in symbols. The linear
> equations (@eq:local-ccsd-linear) equal, in symbols for the amplitudes and the
> Fock matrix, the terms of (@eq:cc-rccsd-singles) and (@eq:cc-rccsd-doubles)
> that are linear in the amplitudes, and in exact rational numbers the
> first-order part of the CCSD residuals.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_local_ccsd_sympy.py`, checks `dressing`, `linear-terms`, `linear-part`, `singles`, `doubles`, `energy`, `ladder-split`, `ccd-limit` |
> | Negative control | the runner's mutations: the sign in $\hat B_{ac}$, the exchange part of the linear singles coupling, the weight of the hole term of $R_i^a$, bare $V$ for $\hat K$, the exchange term of the singles energy |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/ccsd_closed_shell.rs::{ccsd_closed_shell}` |
> | Code test | `ccsd_spin_adapted_matches_df_reference` in `crates/ferric-cc/tests/validation_cc.rs` |
>
> <!-- verified: id=cc.local-ccsd.residuals; script=scripts/cc_local_ccsd_sympy.py; claim=singles; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/ccsd_closed_shell.rs::{ccsd_closed_shell}; rust_test=ferric-cc/tests/validation_cc.rs::ccsd_spin_adapted_matches_df_reference; registry=ccsd-local -->

## The particle ladder keeps its symmetric factor {#local-ccsd-ladder}

$\hat B_{ac}$ is not symmetric in $a, c$, so storing it would double the
particle-particle factors, and it changes in every iteration. Multiply the
dressing out instead:

$$ \widehat{\mathrm{PP}}_{ij}^{ab} = \mathrm{PP}_{ij}^{ab} - \Big(\sum_kt_k^aZ_{ij}^{kb} + (ia\leftrightarrow jb)\Big) + \sum_{kl}t_k^at_l^bG_{kl,ij}, \label{eq:local-ccsd-ladder} $$

$$ Z_{ij}^{kb} = \sum_{cd}(kc|bd)\,t_{ij}^{cd}, \qquad G_{kl,ij} = \sum_{cd}(kc|ld)\,t_{ij}^{cd} . $$

The first term is the ladder of local LinLCCD on its stored factors. $G$ is the
dressing that the hole-hole ladder of local CCD already forms. $Z$ is the
one new contraction; it uses $B_{kc}$ in the fit domain of the pair (check
`ladder-split`).

## What is approximated {#local-ccsd-mask}

**Doubles.** The mask, the smooth cutoff and the pair domains of the
intermediates are those of local CCD (sections @sec:local-ccd-mask and
@sec:local-ccd-domains), read from the bare integrals. $\hat K$ and $\hat J$ are
kept on the same pair domains as $V$ and $J$.

**Singles.** The singles have no integral to test: their driver is zero in the
Hartree–Fock orbitals. There are at most $N_\mathrm{occ}N_\mathrm{virt}$ of them,
far fewer than doubles, so a second threshold would save little
storage and would add an error that does not fall with $\varepsilon$. They are
kept on a domain instead: $t_i^a$ for every virtual $a$ in the domain of the
diagonal pair $(i,i)$, with the weight $w_a^{(ii)}$ of the next paragraph. The singles equation is solved with the level shift
(@eq:smooth-cutoff-shift) at that weight, $\mathcal D = f_{aa} - f_{ii}$, so a
virtual enters the domain with no step. At $\varepsilon = 0$ every single is
there.

**The weight of a virtual in a pair domain** is the union of the weights of its
elements,

$$ w_a^{(ik)} = 1 - \prod_b(1 - w_{iakb})(1 - w_{ibka}), \label{eq:local-ccsd-domain-weight} $$

in the form of (@eq:smooth-cutoff-union). It is 1 where one element is whole and
0 where all are gone, as the largest weight of section @sec:local-ccd-domains is.
The largest weight has a kink where two elements have the same weight; the union
has none.

**The integrals that multiply the singles.** In the linear equations,
$(ia|kc)$ and $(ki|ac)$ are the blocks of the ring terms, on the pair domains
with their weights. $(ac|jb)$ is cut in the same way, with $c$ in the domain of
the pair $(i,j)$:

$$ X_{ij}^{ab} = \sum_{c}(ac\vert jb)\,w_c^{(ij)}\,t_i^c - \sum_k t_k^a\,(ki\vert jb), \label{eq:local-ccsd-external} $$

and the doubles receive $\mathcal P X$. The singles residual receives the
transpose of the same map applied to $U$, so the cut keeps the linear operator
symmetric. Without it a pair would need fit factors for every virtual that any
orbital keeps. The sum over $k$ has no cut of its own. All three cuts are gone at
$\varepsilon = 0$.

> **Verified equation @eq:local-ccsd-external** · the cut couplings are transposes
>
> With pair domains that are smaller than the virtual space and weights between 0
> and 1, the operator of the linear equations stays symmetric, and the domains
> change it.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_local_ccsd_sympy.py`, check `domain-coupling` |
> | Negative control | the runner's mutation: no weight on the singles side |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/singles_coupling.rs::{SinglesCoupling}` |
> | Code test | `it_is_the_dense_sum_and_its_own_transpose` in `crates/ferric-mp2/src/singles_coupling.rs` |
>
> <!-- verified: id=cc.local-ccsd.domain-coupling; script=scripts/cc_local_ccsd_sympy.py; claim=domain-coupling; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/singles_coupling.rs::{SinglesCoupling}; rust_test=ferric-mp2/src/singles_coupling.rs::it_is_the_dense_sum_and_its_own_transpose; registry=ccsd-local -->

The cut changes the LCCSD energy of butane (6-31G, cc-pVDZ-RI, 1s frozen, sharp
mask) by $+21$, $+2.6$ and $-0.06$ in $10^{-6}$ Ha at $\varepsilon = 10^{-3}$,
$3\times10^{-4}$ and $10^{-4}$. The mask on the doubles loses 9900, 2400 and 490.

**How large the error is.** Prototype, sharp mask, all singles, no cut on the
integrals that multiply them, 6-31G with the cc-pVDZ-RI auxiliary basis, carbon 1s frozen. The error is the difference from the same
method at $\varepsilon = 0$.

| Molecule | $\varepsilon$ | Kept doubles | CCSD error (mHa) | LCCSD error (mHa) |
|---|---|---|---|---|
| C₄H₁₀ | $10^{-3}$ | 0.076 | 9.35 | 9.94 |
| C₄H₁₀ | $3\times10^{-4}$ | 0.241 | 2.15 | 2.37 |
| C₄H₁₀ | $10^{-4}$ | 0.475 | 0.43 | 0.49 |
| C₄H₁₀ | $3\times10^{-5}$ | 0.734 | 0.08 | 0.09 |
| C₆H₁₄ | $10^{-3}$ | 0.028 | 17.10 | 18.21 |
| C₆H₁₄ | $3\times10^{-4}$ | 0.097 | 4.52 | 4.96 |
| C₆H₁₄ | $10^{-4}$ | 0.217 | 1.08 | 1.21 |
| C₆H₁₄ | $3\times10^{-5}$ | 0.413 | 0.20 | 0.23 |
| C₈H₁₈ | $10^{-3}$ | 0.013 | 24.85 | 26.47 |
| C₈H₁₈ | $3\times10^{-4}$ | 0.047 | 6.91 | 7.58 |
| C₈H₁₈ | $10^{-4}$ | 0.111 | 1.74 | 1.96 |
| C₆H₈ (polyene) | $10^{-3}$ | 0.046 | 12.32 | 14.22 |
| C₆H₈ (polyene) | $3\times10^{-4}$ | 0.123 | 2.59 | 3.10 |
| C₆H₈ (polyene) | $10^{-4}$ | 0.233 | 0.56 | 0.68 |
| C₆H₈ (polyene) | $3\times10^{-5}$ | 0.382 | 0.11 | 0.13 |

At $\varepsilon = 0$ the prototype agrees with PySCF's RI-CCSD, and with the
linear part of PySCF's own amplitude update, within $7\times10^{-11}$ Ha for
water and methane (cc-pVDZ) and butane (6-31G), all electrons correlated. With
conventional integrals it agrees with Psi4's `ccsd` and `cepa(0)` within
$7\times10^{-11}$ Ha for water and methane.

**How much the choice of singles costs.** Butane, CCSD; the column is the energy
lost beside keeping every single, in $10^{-6}$ Ha.

| $\varepsilon$ | Domain of $(i,i)$ | $\lvert t_i^a\rvert > 10^{-4}$ | $\lvert t_i^a\rvert > 10^{-3}$ |
|---|---|---|---|
| $10^{-3}$ | 21 | 39 | 286 |
| $3\times10^{-4}$ | 0.4 | 46 | 368 |
| $10^{-4}$ | 0.04 | 49 | 434 |
| $3\times10^{-5}$ | 0 | 52 | 450 |

The domain loses less than 0.3 percent of what the doubles mask loses, at every
$\varepsilon$, here and for the polyene. A threshold on the singles leaves an
error of its own that stays when $\varepsilon$ falls.

**No steps.** On a scan of the water dimer (6-31G, O–O distance changed by up to
0.04 Å), with the smooth cutoff and the singles on their domain, the fourth
difference of the energy falls more than 5 times when the interval is halved,
for intervals of $5\times10^{-4}$ Å and less. A step would not fall. At
$1.25\times10^{-4}$ Å and $\varepsilon = 10^{-4}$ it is at most
$3\times10^{-10}$ Ha; with the sharp mask it stays at $5\times10^{-7}$ to
$10^{-6}$ Ha. At this $\varepsilon$ the smooth curve has one narrow feature, a few
thousandths of an Å wide, with fourth differences up to $2\times10^{-7}$ Ha at an
interval of $10^{-3}$ Å. The prototype leaves out the gate on the occupied
couplings (section @sec:lmp2-smooth-cutoff-occupied), which is there for
amplitudes that leave and return within such a distance.


**The linear method has a bound.** Write $x = (t_1, T)$, $\mathcal A$ for the
linear operator of (@eq:local-ccsd-linear) and $\mathcal G$ for the weight 2 on
singles and $2 - S$ on doubles. $\mathcal G\mathcal A$ is symmetric, so the
equations are the stationary condition of

$$ \mathcal F(x) = 2\langle V, \mathcal GT\rangle + \langle x, \mathcal G\mathcal Ax\rangle, \label{eq:local-ccsd-functional} $$

and $\mathcal F$ at the solution is the energy. A mask that is closed under
$a\leftrightarrow b$ commutes with $\mathcal G$, so the projected equations are
the stationary condition of $\mathcal F$ on the kept amplitudes. Where
$\mathcal G\mathcal A$ is positive definite the solution is the minimum: the
masked energy lies above the full one and falls as amplitudes or singles are
added. This bound holds for a mask on the amplitudes with full intermediates. The pair
domains of the intermediates are a second truncation, outside the bound. CCSD is
not linear and has no such bound.

> **Verified equation @eq:local-ccsd-functional** · masked linearized CCSD is variational
>
> On the model of the box above, $\mathcal G\mathcal A$ is symmetric and
> positive definite, and along nested swap-closed doubles masks with nested
> singles sets the energy of the projected equations never rises and ends at the
> full one.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_local_ccsd_sympy.py`, checks `symmetric`, `mask-bound` |
> | Negative control | the runner's mutation: weight 1 in place of 2 on the singles |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/ragged.rs::{apply_pattern}`, the projection on the mask |
>
> <!-- verified: id=cc.local-ccsd.functional; script=scripts/cc_local_ccsd_sympy.py; claim=symmetric; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/ragged.rs::{apply_pattern}; registry=ccsd-local -->

## What is reused and what is new {#local-ccsd-cost}

$P$ is the number of kept pairs, $n$ the size of a pair domain, $m$ the number of
fit functions of a pair, $q$ the number of pairs that share an occupied orbital. For
a long chain $n$, $m$ and $q$ become constant and $P$ grows with the size.

| Term | Existing piece | Cost per iteration |
|---|---|---|
| $F(T)$ with $\hat f$ | pair-coupled Fock product, new matrices | $Pn^3 + Pqn^2$ |
| $\mathrm{PP}(T)$, bare | `ferric-mp2/src/ladders.rs::apply_ladder_operator_into` | $Pmn^3$ in two products, $Pmn^4$ forming $(ac\vert bd)$ |
| $\mathrm{HH}$ with $(ki\vert lj)^{\wedge} + G$ | the same, listed coefficients | $Pq^2n^2$ |
| $M$, $T\tilde V$, $\tilde T\tilde V$, $W_1U$, $W_2T$, $W_2\tilde T$ | `ferric-mp2/src/ragged.rs::ring_product` | $6Pqn^3$ |
| $\hat V$, $\hat K$, $\hat J$ on the pair domains | pair fits of local CCD, rebuilt in each iteration | $Pmn^2$ |
| $\hat B_{ki}$, $\hat B_{ai}$; $Z$ and its $t_k^a$ | new | $Pmqn^2$ |
| $Y$ and the two products with it | new; the steps of CC2 | $Pmn^2$ |
| $G_{pq}$ | new; one Coulomb and one exchange build on the density of $t_1$ | that of a Fock build |

LCCSD needs $F$, the bare ladders, the three products $VU$, $JT$ and $J\tilde T$,
$\delta B$ and $Y$, and nothing is rebuilt but $\delta B$.

**The particle ladder of a pair** can be applied in two ways. Forming
$(ac|bd)$ from its factors costs $mn^4$ per pair. Applying the factors in turn,

$$ \mathrm{PP}_{ij} = \sum_P B^P\,(t_{ij}B^{P\mathsf T}), $$

is two matrix products of $mn^3$ each, with the same factors and so the same
approximation. The table above has the second. The function named there forms
$(ac|bd)$. With dressed factors the same two products also carry the $t_1$ terms.

**Counts** on n-alkanes: 6-31G with cc-pVDZ-RI, carbon 1s frozen, sharp mask, fit
functions within 10 Bohr of either occupied orbital. The Fock products and the
build of $G_{pq}$ are left out on both sides.

| Kept doubles | C₈ | C₁₂ | C₁₆ | C₂₄ |
|---|---|---|---|---|
| $\varepsilon = 10^{-3}$ | 0.0133 | 0.0044 | 0.0020 | 0.0006 |
| $\varepsilon = 10^{-4}$ | 0.111 | 0.039 | 0.018 | 0.0058 |
| $\varepsilon = 10^{-5}$ | 0.383 | 0.157 | 0.076 | 0.026 |

The canonical side is the cheapest canonical form in operations: a stored, pair-packed
$(ac|bd)$, with $\tfrac14N_\mathrm{occ}^2N_\mathrm{virt}^4$ multiply-adds for the
ladder, $6(N_\mathrm{occ}N_\mathrm{virt})^3$ for the ring products and
$N_\mathrm{occ}^4N_\mathrm{virt}^2$ for the hole ladder (half of the last two for
LCCSD). Multiply-adds of one iteration, canonical over local:

| Method | $\varepsilon$ | Local ladder | C₈ | C₁₂ | C₁₆ | C₂₄ |
|---|---|---|---|---|---|---|
| CCSD | $10^{-3}$ | $(ac\vert bd)$ formed | 0.67 | 3.5 | 13 | 83 |
| CCSD | $10^{-3}$ | two products | 6.7 | 34 | 118 | 778 |
| CCSD | $10^{-4}$ | $(ac\vert bd)$ formed | 0.035 | 0.14 | 0.45 | 2.8 |
| CCSD | $10^{-4}$ | two products | 0.68 | 2.8 | 9.1 | 52 |
| CCSD | $10^{-5}$ | $(ac\vert bd)$ formed | 0.0092 | 0.02 | 0.051 | 0.27 |
| CCSD | $10^{-5}$ | two products | 0.22 | 0.58 | 1.6 | 8 |
| LCCSD | $10^{-3}$ | $(ac\vert bd)$ formed | 0.38 | 2 | 7.3 | 48 |
| LCCSD | $10^{-3}$ | two products | 5.3 | 29 | 106 | 706 |
| LCCSD | $10^{-4}$ | $(ac\vert bd)$ formed | 0.02 | 0.078 | 0.26 | 1.6 |
| LCCSD | $10^{-4}$ | two products | 0.49 | 2.1 | 7.3 | 46 |
| LCCSD | $10^{-5}$ | $(ac\vert bd)$ formed | 0.0052 | 0.011 | 0.028 | 0.15 |
| LCCSD | $10^{-5}$ | two products | 0.16 | 0.42 | 1.2 | 6.4 |

The canonical ladder in two products costs
$N_\mathrm{aux}N_\mathrm{occ}^2N_\mathrm{virt}^3$. That is $4N_\mathrm{aux}/N_\mathrm{virt}$
times the stored form, about 37 times here. It needs no $N_\mathrm{virt}^4$ storage.
Against it:

| Method | $\varepsilon$ | Both ladders | C₈ | C₁₂ | C₁₆ | C₂₄ |
|---|---|---|---|---|---|---|
| CCSD | $10^{-3}$ | two products | 32 | 163 | 570 | 3771 |
| CCSD | $10^{-4}$ | two products | 3.3 | 14 | 44 | 252 |
| CCSD | $10^{-5}$ | two products | 1.1 | 2.8 | 7.6 | 39 |
| LCCSD | $10^{-3}$ | two products | 42 | 231 | 844 | 5615 |
| LCCSD | $10^{-4}$ | two products | 3.9 | 17 | 58 | 363 |
| LCCSD | $10^{-5}$ | two products | 1.3 | 3.3 | 9.3 | 51 |

With two products the particle ladder is still the largest term: 53 to 68 percent
of a local CCSD iteration, and 86 to 88 percent for LCCSD. In CCSD the dressing by
$t_1$ of the particle factors is next, 12 to 36 percent, growing with the chain. Its
count takes every orbital that shares a pair with $i$ or $j$, an upper bound.

## The integral-direct route {#local-ccsd-direct}

`amplitude_lccsd_direct_on` takes the integrals from the pair fits of local CCD
(section @sec:local-ccd-direct). The fit of a pair then also gives $B_{ia}$ and
$B_{ja}$ on the pair's virtuals, stored beside its $B_{ac}$, and $(ki|jb)$ and
$(kj|ib)$ for the occupied orbitals $k$ that the pair gate couples to $i$ and to
$j$. The factors are in memory or on scratch disk, with the same energy. On disk
they are read twice in an iteration: once for the ladder and once for
(@eq:local-ccsd-external). With every locality map at its no-op limit the route
gives the in-core energy.

## Measured times of LCCSD {#local-ccsd-times}

n-Alkanes, 6-31G with cc-pVDZ-RI, carbon 1s frozen, smooth cutoff, three threads. The
error is against canonical LCCSD (section @sec:closed-shell-lccsd) in the same basis
sets. The wall time includes the SCF. The machine ran other jobs (load 17 to 25 on 12
hardware threads); repeats of canonical CCSD differed by a factor of 1.9 for C₄ and
1.4 for C₈, so smaller differences in the table mean nothing.

| System | Method | $\varepsilon$ | Route | Kept doubles | Error / $10^{-3}$ Ha | Iterations | Wall / s | Peak / GB |
|---|---|---|---|---|---|---|---|---|
| C₄H₁₀ | canonical LCCSD | | | 1 | 0 | 14 | 5.4 | 0.17 |
| C₄H₁₀ | local LCCSD | $10^{-4}$ | direct | 0.708 | 0.107 | 28 | 36.7 | 0.12 |
| C₄H₁₀ | local LCCSD | $10^{-4}$ | in core | 0.708 | 0.107 | 28 | 26.2 | 0.13 |
| C₄H₁₀ | local LCCSD | $10^{-5}$ | direct | 0.979 | 0.0005 | 31 | 39.8 | 0.13 |
| C₄H₁₀ | local LCCSD | $10^{-5}$ | in core | 0.979 | 0.0005 | 31 | 31.8 | 0.14 |
| C₄H₁₀ | canonical CCSD | | | 1 | | 14 | 6.0, 11.4 | 0.18 |
| C₈H₁₈ | canonical LCCSD | | | 1 | 0 | 15 | 78.8 | 1.3 |
| C₈H₁₈ | local LCCSD | $10^{-4}$ | direct | 0.200 | 0.661 | 29 | 320 | 0.75 |
| C₈H₁₈ | local LCCSD | $10^{-4}$ | in core | 0.200 | 0.661 | 29 | 415 | 0.52 |
| C₈H₁₈ | local LCCSD | $10^{-5}$ | direct | 0.550 | 0.015 | 31 | 925 | 0.84 |
| C₈H₁₈ | local LCCSD | $10^{-5}$ | in core | 0.550 | 0.015 | 31 | 752 | 0.71 |
| C₈H₁₈ | canonical CCSD | | | 1 | | 15 | 120, 166 | 1.5 |
| C₁₂H₂₆ | canonical LCCSD | | | 1 | 0 | 15 | 488 | 4.8 |
| C₁₂H₂₆ | local LCCSD | $10^{-4}$ | direct | 0.073 | 1.287 | 29 | 885 | 2.1 |
| C₁₂H₂₆ | local LCCSD | $10^{-4}$ | in core | 0.073 | 1.287 | 29 | 1107 | 1.2 |
| C₁₂H₂₆ | local LCCSD | $10^{-5}$ | direct | 0.246 | 0.043 | 31 | 4499 | 3.2 |
| C₁₂H₂₆ | local LCCSD | $10^{-5}$ | in core | | not run | | | |
| C₁₂H₂₆ | canonical CCSD | | | 1 | | 15 | 1199 | 4.9 |

Canonical LCCSD is faster in every row. Local LCCSD at $10^{-4}$, direct, takes 6.8, 4.1
and 1.8 times its wall time for C₄, C₈ and C₁₂. At $10^{-5}$, direct, the factors
are 7.4, 11.7 and 9.2.

**The two solvers stop on different tests.** The canonical one stops when the energy
changes by less than $10^{-9}$ Ha between iterations, the local one when the norm of the
residual falls below $10^{-9}$ of that of the driver. The next table gives the
distance of the energy from that of a tighter run of the same solver (canonical: an
energy change of $10^{-13}$ Ha; local: residual $10^{-10}$ for C₄, $10^{-9}$ for C₈), at
$\varepsilon = 10^{-4}$, direct. The times leave out the SCF and were taken at loads
between 24 and 62, so they compare only within one system.

| System | Solver | Bar | Iterations | Energy from converged / Ha | Time / s |
|---|---|---|---|---|---|
| C₄H₁₀ | canonical | energy $10^{-9}$ | 14 | $3\times10^{-10}$ | 4.9 |
| C₄H₁₀ | local | residual $10^{-9}$ | 28 | $10^{-11}$ | 42.3 |
| C₄H₁₀ | local | residual $10^{-7}$ | 21 | $5\times10^{-10}$ | 20.3 |
| C₄H₁₀ | local | residual $10^{-6}$ | 17 | $2\times10^{-8}$ | 27.7 |
| C₈H₁₈ | canonical | energy $10^{-9}$ | 15 | $10^{-10}$ | 110.5 |
| C₈H₁₈ | local | residual $10^{-9}$ | 29 | the reference | 571.3 |
| C₈H₁₈ | local | residual $10^{-7}$ | 21 | $7\times10^{-10}$ | 362.8 |

At a residual of $10^{-7}$ both solvers are within $10^{-9}$ Ha, and local LCCSD takes 4.1
and 3.3 times the canonical time for C₄ and C₈. It needs a quarter fewer iterations
than at the default, less than the factor 1.8 by which it trails for C₁₂.

## What is proven and what is not {#local-ccsd-proven}

The boxes cover the equations. They do not say how large the error is at
$\varepsilon > 0$; the errors above are measurements on small molecules in a small
basis. The costs are operation counts unless a table says it is a timing. Local
CCSD is not implemented in ferric and has not been timed.
