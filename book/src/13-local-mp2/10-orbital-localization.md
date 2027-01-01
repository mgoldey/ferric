# Orbital localization {#orbital-localization}

<!-- status: ready; registry: orbital-localization -->

Canonical orbitals spread over the whole molecule. A rotation among the
occupied orbitals changes no energy, so you may pick the rotation that puts
each orbital on a bond or a lone pair. Local correlation methods need that:
two orbitals far apart then contribute almost nothing together. Chemists use
the same orbitals to read bonding.

There are several definitions of "local". Ferric keeps them behind one entry
point, `ferric_mo::localize::localize`, and `ferric.localize` in Python.

## One functional {#orbital-localization-functional}

Let $C$ hold $n$ orthonormal orbitals and let $U$ be orthogonal. The new
orbitals are $CU$. Four of the schemes maximize

$$F(U) = \sum_k w_k \sum_i \big(Q^k_{ii}\big)^p,
\qquad Q^k \to U^{\mathsf T} Q^k U$$ {#eq:orbital-localization-1}

for symmetric operators $Q^k$ in the orbital basis. The schemes differ in the
operators.

| Scheme | Operators $Q^k$ | $p$ |
|---|---|---|
| Foster-Boys | $\langle i\lvert x\rvert j\rangle$, $y$, $z$ | 2 |
| Pipek-Mezey | one population matrix per atom | 2 |
| Intrinsic bond orbitals | one population matrix per atom, over intrinsic atomic orbitals | 4 (or 2) |
| Edmiston-Ruedenberg | one RI factor $B^P_{ij}$ per auxiliary function | 2 |

λ-Boys (@amplitude-lmp2-lambda-boys) adds the Fock block with weight λ. The
periodic Berghold-Resta localization uses the real and imaginary parts of the
phase operators. Both run on the same code.

## One plane rotation {#orbital-localization-rotation}

A sweep visits every pair $i<j$ and replaces
$i' = c\,i + s\,j$, $j' = -s\,i + c\,j$ with $c=\cos\theta$, $s=\sin\theta$.
Only $Q_{ii}$ and $Q_{jj}$ change in the sum. Write
$m = (Q_{ii}+Q_{jj})/2$ and $d = (Q_{ii}-Q_{jj})/2$. Then

$$Q'_{ii} = m + d\cos 2\theta + Q_{ij}\sin 2\theta, \qquad
Q'_{jj} = m - d\cos 2\theta - Q_{ij}\sin 2\theta.$$ {#eq:orbital-localization-2}

For $p=2$, square both and add. Expand the squares of the cosine and sine
into the double angle:

$$F(\theta) = \text{const} + a\cos 4\theta + b\sin 4\theta,$$ {#eq:orbital-localization-3}

$$a = \sum_k w_k\big(d_k^2 - (Q^k_{ij})^2\big), \qquad
b = \sum_k w_k\, 2 d_k Q^k_{ij}.$$ {#eq:orbital-localization-4}

The maximum of (@eq:orbital-localization-3) is at
$4\theta = \operatorname{atan2}(b, a)$. No step lowers $F$. The other root of
the stationary condition is the minimum, the most delocalized pair.

For $p=4$ (Knizia 2013) the pair functional has a second frequency. The code
takes the angle of the one-frequency function with the same first and second
derivatives at $\theta=0$, $F'(0)=2b$ and $F''(0)=-8a$:

$$a = \sum_k w_k\Big(Q_{ii}^4 + Q_{jj}^4 - 6\,(Q_{ii}^2+Q_{jj}^2)Q_{ij}^2
- Q_{ii}Q_{jj}(Q_{ii}^2+Q_{jj}^2)\Big),$$ {#eq:orbital-localization-5}

$$b = \sum_k w_k\, 4 Q_{ij}\big(Q_{ii}^3 - Q_{jj}^3\big),$$ {#eq:orbital-localization-6}

with the superscript $k$ dropped from $Q$. A converged sweep has every angle
zero, so every $b$ is zero and the orbitals are a stationary point.

`localize::jacobi::sweep` is this loop. It runs on one thread in a fixed pair
order, so the orbitals do not depend on the thread count. A sweep of the
schemes other than Boys has converged when the largest angle is below
`angle_tol`. Running out of sweeps is an error.

A stationary point need not be the global maximum. When the Foster-Boys
sweeps stall, the Newton stage that takes over checks the lowest curvature and
climbs away from saddle points (@amplitude-lmp2-lambda-boys-newton). A result
the sweeps converge on is not checked, and the other schemes have no such
check at all.

## The operators {#orbital-localization-operators}

**Populations.** With overlap $S$ and $\mathcal A$ the functions on atom $A$,
Mulliken populations are

$$Q^A_{ij} = \tfrac12 \sum_{\mu\in\mathcal A}
\big(C_{\mu i}(SC)_{\mu j} + C_{\mu j}(SC)_{\mu i}\big).$$ {#eq:orbital-localization-7}

Löwdin populations are $X_{\mathcal A}^{\mathsf T}X_{\mathcal A}$ with
$X = S^{1/2}C$. Both sum over atoms to $C^{\mathsf T}SC = 1$.
`localize::operators::atomic_populations` builds them.

**Intrinsic atomic orbitals.** Mulliken and Löwdin populations lose their
meaning as the basis grows. Knizia's intrinsic atomic orbitals (IAOs) do
not. Let $B_2$ be the minimal basis, STO-3G without any core an ECP
replaces, and let $P_{12} = S_{11}^{-1}S_{12}$ project it into the orbital
basis. Project the occupied orbitals $C$ down to $B_2$ and back,

$$\tilde C = \mathrm{orth}\big(P_{12}\,S_{22}^{-1}S_{21}\,C\big),$$ {#eq:orbital-localization-8}

where $\mathrm{orth}$ is symmetric orthonormalization in $S_{11}$. With the
projectors $O = CC^{\mathsf T}S_{11}$ and
$\tilde O = \tilde C\tilde C^{\mathsf T}S_{11}$,

$$A = \mathrm{orth}\Big(\big[O\tilde O + (1-O)(1-\tilde O)\big]P_{12}\Big).$$ {#eq:orbital-localization-9}

The columns of $A$ span the occupied orbitals exactly, so populations over
them again sum to 1. `localize::operators::intrinsic_atomic_orbitals` builds
$A$ and `iao_populations` the matrices. It refuses orbitals outside the span
of $A$, such as hard virtuals.

**Self-repulsion.** Edmiston-Ruedenberg maximizes
$\sum_i (ii\vert ii)$. With the RI factors of (@factorization-and-metric-factorization),
$(ii\vert ii) = \sum_P (B^P_{ii})^2$, which is (@eq:orbital-localization-1)
with one operator per auxiliary function. `localize::operators::ri_factors`
builds $B^P$. Each pair rotation costs $O(N_{\text{aux}}\,n)$, so a sweep
costs $O(N_{\text{aux}}\,n^3)$.

## Cholesky orbitals {#orbital-localization-cholesky}

Aquilante and coworkers (2006) skip the optimization. A pivoted Cholesky
decomposition of the density $D = CC^{\mathsf T}$ gives $LL^{\mathsf T} = D$
with $L$ of $n$ columns. $L$ spans the columns of $C$, so $L = CQ$, and
$L^{\mathsf T}SL = Q^{\mathsf T}Q$ with $LL^{\mathsf T}=D$ forces
$Q^{\mathsf T}Q = 1$. The orbitals follow from the pivot order alone. They
are less compact than optimized ones. `localize::cholesky::cholesky_localize`
runs it, on the same pivoted Cholesky that picks the hard virtuals of local
MP2.

## Ethylene {#orbital-localization-ethylene}

The double bond of ethylene tells the schemes apart. Foster-Boys and Edmiston-Ruedenberg return two equivalent bent bonds, one on each side of the molecular plane. Pipek-Mezey and IBO return a $\sigma$ and a $\pi$ bond.

![The two C-C orbitals of ethylene, cc-pVDZ, in the xz plane, which holds the C-C axis and the pi direction. One scheme per column. Solid and dashed lines are the two signs; open circles are atoms outside the plane. Script: book/src/figures/13-local-mp2/orbital_localization.py](../figures/13-local-mp2/orbital_localization.svg)

![The same orbitals as isosurfaces, in the same order: Foster-Boys, Pipek-Mezey, IBO, Edmiston-Ruedenberg](../figures/13-local-mp2/orbital_localization_3d.png)

## Checks {#orbital-localization-checks}

`scripts/orbital_localization_sympy.py` proves
(@eq:orbital-localization-3) to (@eq:orbital-localization-6), the IAO span of
(@eq:orbital-localization-9) and the Cholesky rotation.
