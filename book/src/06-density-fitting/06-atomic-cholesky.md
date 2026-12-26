# Auxiliary sets from the orbital basis (aCD, acCD) {#atomic-cholesky}

<!-- status: edit; registry: none -->

A fitting basis has to span products of orbital functions. Published sets
such as `cc-pvdz-ri` are optimized for one orbital basis and one purpose,
exchange or correlation, and some orbital bases and elements have none.
Atomic Cholesky decomposition builds the set from the orbital basis. It
takes the products of the orbital shells on one atom and keeps the ones the
Coulomb metric needs. One threshold sets the accuracy.

The plan: write the products by angular momentum, compute their Coulomb
integrals in closed form, pick products by a pivoted Cholesky decomposition,
and shorten their contractions.

| Entry point | Location |
|---|---|
| Rust | `ferric-core/src/basis/acd.rs::generate` |
| Input file | any fitting-basis key spelled `"acd"` or `"accd"`, with `[basis] aux_threshold`; `ferric-cli/src/acd_aux.rs::resolve` |
| Python | `BasisSet.generate_aux` |

## The candidate products {#atomic-cholesky-products}

Take two shells on one centre with angular momenta $l_a$ and $l_b$. A product
of two of their primitives is

$$ r^{l_a}e^{-ar^2}Y_{l_am_a}\; r^{l_b}e^{-br^2}Y_{l_bm_b}
 = r^{l}e^{-(a+b)r^2}\,Y_{l_am_a}Y_{l_bm_b}, \qquad l = l_a + l_b . $$

The product of the two spherical harmonics contains only channels $L$ with
$|l_a-l_b| \le L \le l$ and $L \equiv l \pmod 2$. A Cartesian shell of
angular momentum $l$ with the radial part $r^le^{-(a+b)r^2}$ holds $r^l$
times $Y_{LM}$ for $L = l, l-2, \dots$, so it holds every product of the two
shells. ferric adds one such shell per picked product, with all its
components. The set therefore does not depend on the axes. When one shell is
an s shell and the other a spherical one, only $L = l$ occurs and the
auxiliary shell is spherical.

## The metric in closed form {#atomic-cholesky-metric}

The Coulomb operator is a scalar, so two one-centre functions interact only
when $L$ and $M$ agree. Write

$$ J^L_{ij}(p,q) = \iint \frac{r_1^{L+2i}e^{-pr_1^2}Y_{LM}(1)\;r_2^{L+2j}e^{-qr_2^2}Y_{LM}(2)}{r_{12}}\,d1\,d2 . $$

**Equal powers.** Start from $i = j = 0$ in momentum space. The transform of
$r^Le^{-pr^2}Y_{LM}$ is
$(\pi/p)^{3/2}(k/2p)^Le^{-k^2/4p}Y_{LM}$ up to a phase, and the Coulomb kernel
is $4\pi/k^2$. The remaining integral is
$\int_0^\infty k^{2L}e^{-k^2(p+q)/4pq}\,dk$, a Gamma function. Collect the
powers of $p$ and $q$:

$$ J^L_{00}(p,q) = \frac{\pi}{2}\,\frac{\Gamma(L+\tfrac12)}{p\,q\,(p+q)^{L+1/2}} . $$

For $L = 0$ and two unit charges it is the known repulsion
$2\sqrt{pq/\pi(p+q)}$.

**Higher powers.** A factor $r^2$ is $-\partial/\partial p$. Apply it $i$
times in $p$ and $j$ times in $q$, and use the product rule on
$p^{-1}(p+q)^{-L-1/2}$ and on $q^{-1}(p+q)^{-L-1/2}$:

$$ J^L_{ij}(p,q) = \frac{\pi}{2}\sum_{s=0}^{i}\sum_{t=0}^{j}\frac{i!}{s!}\,\frac{j!}{t!}\;
\frac{\Gamma(L+s+t+\tfrac12)}{p^{\,i-s+1}\,q^{\,j-t+1}\,(p+q)^{L+s+t+1/2}} . \label{eq:atomic-cholesky-radial} $$

Every term is positive, so no digits cancel. The code needs no integral
library to build the metric.

**The size of a product.** Sum the self-energies of all component products of
two shells. The angular factors sum to

$$ w_L = \sum_{m_am_bM}\langle Y_{LM}|Y_{l_am_a}Y_{l_bm_b}\rangle^2
 = \frac{(2l_a+1)(2l_b+1)}{4\pi}\,\langle l_a0\,l_b0|L0\rangle^2 , \label{eq:atomic-cholesky-weight} $$

and the summed self-energy is $\sum_L w_L R_L$ with $R_L$ the radial
self-energy in channel $L$. All terms are positive, so this sum is an upper
bound of the self-energy of each single product. A Cartesian orbital shell
contributes one term per spherical part it contains.

## Picking the products {#atomic-cholesky-selection}

Let $R_L(k)$ be the part of product $k$ in channel $L$ that the set does not
span yet. At the start it is the whole self-energy. Each step takes the
product with the largest $\sum_L w_LR_L(k)$, adds its shell to the set, and
projects that shell out of every other product in each channel it holds:

$$ R_L(k) \leftarrow R_L(k) - v_k^2, \qquad
v_k = \frac{(k|q)_L - \sum_n u^n_k u^n_q}{\sqrt{R_L(q)}} , $$

with $q$ the pivot and $u^n$ the vectors of the earlier pivots. This is a
pivoted Cholesky decomposition per channel, with one pivot order for all of
them. It stops when the largest sum is at most the threshold $\tau$. Then

$$ (ab|ab) - \sum_{PQ}(ab|P)\,[V^{-1}]_{PQ}\,(Q|ab) \le \tau
\label{eq:atomic-cholesky-bound} $$

holds for every product $ab$ of two orbital functions on the atom. The left
side is the self-energy the fit leaves out, and the Schwarz inequality turns it into a
bound on every one-centre integral: the fitted $(ab|cd)$ is off by at most
$\tau$.

<!-- excerpt: ferric-core/src/basis/acd.rs::select -->
```rust
        match first_largest(summed.iter().copied()) {
            // the largest sum_L w_L R_L is still above the threshold
            Some((k, largest)) if largest > threshold => {
                for c in products.list[k].channels() {
                    // R_L -= v^2 in every channel the new shell holds
                    channels[c as usize].eliminate(k, || products.column(k, c));
                }
                kept.push(k);
            }
            _ => return kept,
        }
```

- `first_largest` treats values within a relative $10^{-10}$ as equal and
  takes the first, so rounding does not decide between two products.
- The set is made per element. The geometry, the other elements and the
  number of threads do not enter.

## Shorter contractions (acCD) {#atomic-cholesky-compact}

An aCD shell holds every primitive product, 45 of them for the longest
contraction of oxygen in cc-pVDZ. Many are nearly dependent. acCD keeps the
functions and refits each in fewer primitives.

Take the picked products of one pair $(l_a, l_b)$ and all primitives of that
pair. The metric of the primitives is $A = \sum_L w_LJ^L$. Pick primitives by
a pivoted Cholesky decomposition of $A$, and carry the overlaps of the
products along. With $y_n$ the overlap of a product $f$ with the $n$-th
orthonormal vector, the part of $f$ left over is

$$ \lVert f\rVert^2 - \sum_n y_n^2 . $$

The decomposition stops when this is at most $0.2\,\tau$ for every picked
product. The coefficients solve $\mathcal L^{\mathsf T}c = y$, with
$\mathcal L$ the Cholesky factor in pivot order; they are the least-squares
coefficients in the metric $A$. The bound (@eq:atomic-cholesky-bound) is
that of aCD. In an acCD set a picked product keeps at most $0.2\,\tau$
outside, and another product keeps its aCD residual plus what the refitted
functions lack; on oxygen the sum stays within $1.2\,\tau$. A product whose
own contraction is no longer than the refit keeps it unchanged. So does a
product whose refit runs out of independent primitives, to rounding, before
it meets $0.2\,\tau$; that happens only near the lowest threshold.

## What the threshold does not cover {#atomic-cholesky-limits}

The bound (@eq:atomic-cholesky-bound) holds for two functions on the same
atom. A product of functions on two atoms is fitted by the auxiliary
functions of both, and part of it stays outside for any threshold. The errors
of J, of K and of the correlation energy of a molecule therefore fall with
$\tau$ to a floor set by the orbital basis; J and K err in opposite
directions, so their sum need not fall steadily. For cc-pVDZ, def2-SVP and
larger sets the floor is of the order of the error of a published set or below
it. For a minimal basis such as STO-3G
it is mHa, because its few products span little; use a published set there.

## Design choices {#atomic-cholesky-design}

- **Method.** The definitions are those of Aquilante, Lindh and Pedersen,
  *J. Chem. Phys.* **127**, 114107 (2007) for aCD and Aquilante, Gagliardi,
  Pedersen and Lindh, *J. Chem. Phys.* **130**, 154107 (2009) for acCD.
- **Whole-shell pivots.** ferric removes the whole shell of a pivot from the
  residual at once and compares summed residuals. A decomposition over single
  components keeps the shell of each surviving component and can keep more.
- **Core potentials.** The products come from the orbital shells the basis
  has. With a core potential those are the valence shells, and the generated
  set carries no potential.
- **Angular momentum.** Products reach $2l_{\max}$. A picked product above
  the limit of the linked libint2 is an error that names the element, the
  basis and both numbers. Leaving it out would break
  (@eq:atomic-cholesky-bound).
- **Cartesian shells.** A product of two shells with $l > 0$ holds the lower
  channels $l - 2, l - 4, \dots$ too, so its auxiliary shell is Cartesian.
  A libint2 generated for spherical auxiliary functions only cannot take it.
  The one in the published ferric wheels is, so generated sets do not work
  there yet: `ferric-integrals/src/capability.rs::generate_auxiliary` refuses
  them by name. Keeping only the top channel would break
  (@eq:atomic-cholesky-bound).
- **Derivatives.** The exponents and coefficients do not depend on the
  geometry, so the gradients of a published set apply unchanged.

## What is proven and what is not {#atomic-cholesky-proven}

> **Verified equation @eq:atomic-cholesky-radial** · one-centre Coulomb integral of two radial powers
>
> | | |
> |---|---|
> | Proof | `scripts/acd_auxiliary_sympy.py`, claim 2; claim 1 is the momentum-space integral for $L = 0$ to $5$, claim 3 the double radial integral by quadrature |
> | Negative control | the runner shifts the Gamma function by one and requires a red run |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-core/src/basis/acd.rs::RadialCoulomb` |
>
> <!-- verified: id=df.acd.radial; script=scripts/acd_auxiliary_sympy.py; claim=2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-core/src/basis/acd.rs::RadialCoulomb -->

> **Verified equation @eq:atomic-cholesky-weight** · summed angular weight of a channel
>
> | | |
> |---|---|
> | Proof | `scripts/acd_auxiliary_sympy.py`, claim 4, exact Gaunt coefficients for $l_a, l_b \le 3$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-core/src/basis/acd.rs::channel_weights` |
>
> <!-- verified: id=df.acd.weight; script=scripts/acd_auxiliary_sympy.py; claim=4; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-core/src/basis/acd.rs::channel_weights -->

Claim 5 checks the residual and the coefficients of the acCD fit against a
direct solve. The bound (@eq:atomic-cholesky-bound) is tested on libint2
integrals of an oxygen atom, and the energies and gradients on molecules, in
`crates/ferric-python/tests/test_generated_aux.py`.
