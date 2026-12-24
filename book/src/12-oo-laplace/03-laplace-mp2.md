# Laplace RI-MP2 and Laplace SOS-MP2 {#laplace-mp2}

<!-- status: ready; registry: laplace-mp2, laplace-sos-mp2 -->

*Notation follows chapter @sec:notation. $t$ is the Laplace variable (chapter @sec:oo-laplace).*

Every MP2 term divides by $\Delta_{ij}^{ab} = (\varepsilon_a - \varepsilon_i) + (\varepsilon_b - \varepsilon_j)$,
a sum of two pair energies, while the fitted numerator is a product of an
$(i,a)$ factor and a $(j,b)$ factor (section @sec:closed-shell-ri-mp2-density-fitting-making-affordable). The sum ties the two
pairs together, which is why RI-MP2 visits every $(ia,jb)$ combination. An
exponential turns the sum into a product,
$e^{-t\Delta} = e^{-t(\varepsilon_a - \varepsilon_i)}\,e^{-t(\varepsilon_b - \varepsilon_j)}$,
so writing $1/\Delta$ as an integral of $e^{-t\Delta}$ over $t$ splits every
term at each $t$. A quadrature of three to seven points then turns the
energy into a few RI-MP2-like contractions with weighted factors, and the
opposite-spin energy no longer needs any object that carries both pairs.
The price is a quadrature error, and one pass over the factors per point.

The code uses the rewrite in two ways:

- **Exactly**, in the MO and AO bases (this section). It is the graded
  method.
- **Truncated**, with localized orbitals (section @sec:local-laplace-sos).

Both kinds are energy only. `laplace-mp2` is closed shell (RHF). `laplace-sos-mp2`
also takes open shells in its default MO formulation (@sec:laplace-mp2-open-shell).

The plan:

1. Build the quadrature for $1/x$ and bound its error (@sec:laplace-mp2-quadrature).
2. Factorize the energy at fixed $t$, in the MO basis (@sec:laplace-mp2-factorized-energy) and in the
   AO basis (@sec:laplace-mp2-ao-form-coulomb-term).
3. Drop the same-spin term and see what that saves (@sec:laplace-mp2-sos-mp2).
4. Write the opposite-spin energy for two spins (@sec:laplace-mp2-open-shell).
5. Read the algorithm, the kernel, the memory rules and the anchors.

| Index | Range | Code name |
|---|---|---|
| $i, j$; $a, b$ | active occupied; virtual | `0..nocc` offset `frozen_core`; `0..nvir` offset `nocc_total` |
| $\mu, \nu$; $P, Q$ | AO; auxiliary | `0..nbas`; `0..naux` |
| $k$ | quadrature point | `points`, `weights` of `LaplaceMp2` |

| Entry point | Location |
|---|---|
| Rust | `ferric-mp2/src/laplace.rs::laplace_ri_mp2` (full MP2); `ferric-mp2/src/laplace.rs::laplace_sos_mp2`, `laplace_sos_mp2_with_basis` (SOS) |
| CLI | `method.kind = "laplace-mp2"` (`examples/water-laplace-rimp2.toml`); `method.kind = "laplace-sos-mp2"` (`examples/water-laplace-sos-mp2.toml`); keys `n_quad`, `frozen_core`, `c_os`, `sos_formulation`, `domain_cutoff_bohr` in `[mp2]`, `[memory] budget_gb` |
| Python | `run_laplace_mp2`, `run_laplace_sos_mp2` (`crates/ferric-python/python/ferric/ferric.pyi`) |

## The quadrature {#laplace-mp2-quadrature}

For $x > 0$, integrate the exponential: $\int_0^\infty e^{-tx}\,dt = \big[-e^{-tx}/x\big]_0^\infty = 1/x$.
Replace the integral by a sum over $n_q$ points:

$$ \frac1x = \int_0^\infty e^{-tx}\,dt \;\approx\; \sum_{k=1}^{n_q} w_k\,e^{-t_kx}, \qquad x \in [y_{\min}, y_{\max}] . \label{eq:laplace-identity} $$

The rule has to serve every denominator at once, and the denominators
fill a whole interval. The **minimax** rule chooses the $n_q$ nodes and
$n_q$ weights to minimize the largest error over that interval.

**The tables.** The nodes and weights come from the tables of Takatsuka,
Ten-no and Hackbusch, for $1/y$ on $[1, R]$
(`ferric-quadrature/src/minimax.rs::select_minimax_points`). ferric
fits no minimax rule itself: it selects a precomputed entry at run time.
Each entry gives
exponents $\tau_k$ and weights $\omega_k$ that minimize

$$ \delta(R) = \max_{y\in[1,R]}\Big|\frac1y - \sum_k\omega_ke^{-\tau_ky}\Big| . $$

The error curve of a minimax fit alternates in sign, with $2n_q + 1$ extrema
of equal size $\delta(R)$. Every shipped entry shows this. For example, the
$n_q = 7$ entry with $R = 50$ has $\delta = 3.1\times10^{-6}$. The script
below counts 169 and 17 extrema for the two smallest-$R$ entries of
$n_q = 7$, where $\delta$ is below $10^{-7}$. Those counts come from the
count, not the fit. On the 200 001-point grid the step-to-step change of
the error near an extremum falls to the $10^{-16}$ rounding of the f64
evaluation, so the sign test picks up spurious changes. The tables carry 17
significant digits, and the same two curves evaluated in 40-digit
arithmetic on 20 001 points have 15 extrema each.

**The rescaling.** The tables cover $[1, R]$, and the problem needs
$[y_{\min}, y_{\max}]$. Substitute $x = y_{\min}\,y$:

$$ \frac1x = \frac1{y_{\min}}\cdot\frac1y \approx \sum_k\frac{\omega_k}{y_{\min}}\,e^{-\tau_k x/y_{\min}} . $$

So `LaplaceQuadrature::new` sets

$$ R = \frac{y_{\max}}{y_{\min}}, \qquad t_k = \frac{\tau_k}{y_{\min}}, \qquad w_k = \frac{\omega_k}{y_{\min}} . \label{eq:laplace-mp2-2} $$

The same substitution scales the error: the largest absolute error of the
rescaled rule on $[y_{\min}, R\,y_{\min}]$ is $\delta(R)/y_{\min}$. The
relative error $x\,\lvert 1/x - \sum_kw_ke^{-t_kx}\rvert$ is largest at the
top of the interval, where it reaches $R\,\delta(R)$. Only the ratio $R$
decides which table entry is needed.

Both claims can be checked from the tables alone. The script below needs
numpy and the source tree, not the extension; it reads `minimax.rs` at the
`589b50832` commit, counts the extrema of each error curve on a fine grid,
and compares the rescaled error with $1/y_{\min}$ for $y_{\min} = 0.37$.
The two smallest-$R$ entries of $n_q = 7$ show the counting artifact:

```python
# Standalone: needs only numpy and the ferric source tree (reads crates/ferric-quadrature/src/minimax.rs).
import re
import numpy as np

src = open("crates/ferric-quadrature/src/minimax.rs").read()

def table(name):
    blk = src.split(f"static {name}")[1].split("];\n\n")[0]
    num = lambda s: np.array([float(x) for x in re.findall(r"[0-9.]+e[+-]\d+", s)])
    return [(float(r), num(t), num(w))
            for r, t, w in re.findall(r"\(\s*([0-9.e+-]+),\s*&\[(.*?)\],\s*&\[(.*?)\],\s*\)", blk, re.S)]

for name, nq in (("MINIMAX_K3", 3), ("MINIMAX_K5", 5), ("MINIMAX_K7", 7)):
    for R, tau, om in table(name):
        y = np.geomspace(1.0, R, 200001)
        err = 1.0 / y - (om[None, :] * np.exp(-np.outer(y, tau))).sum(1)
        d = np.diff(err)
        ext = np.r_[0, np.where(np.sign(d[1:]) != np.sign(d[:-1]))[0] + 1, len(err) - 1]
        print(f"n_q={nq} R={R:7.1f} delta={abs(err).max():.2e} extrema={len(ext)} (expect {2*nq+1})")

R, tau, om = table("MINIMAX_K7")[3]
ymin = 0.37
x = np.geomspace(ymin, R * ymin, 20001)
e_x = abs(1 / x - (om / ymin * np.exp(-np.outer(x, tau / ymin))).sum(1)).max()
y = x / ymin
e_y = abs(1 / y - (om * np.exp(-np.outer(y, tau))).sum(1)).max()
print(f"rescaled max error / table max error = {e_x / e_y:.6f}  (1/y_min = {1 / ymin:.6f})")
```

```text
n_q=3 R=    5.0 delta=1.50e-04 extrema=7 (expect 7)
n_q=3 R=   10.0 delta=7.15e-04 extrema=7 (expect 7)
n_q=3 R=   20.0 delta=1.82e-03 extrema=7 (expect 7)
n_q=3 R=   50.0 delta=3.66e-03 extrema=7 (expect 7)
n_q=3 R=  100.0 delta=4.79e-03 extrema=7 (expect 7)
n_q=5 R=    5.0 delta=2.54e-07 extrema=11 (expect 11)
n_q=5 R=   10.0 delta=4.24e-06 extrema=11 (expect 11)
n_q=5 R=   20.0 delta=2.52e-05 extrema=11 (expect 11)
n_q=5 R=   50.0 delta=1.11e-04 extrema=11 (expect 11)
n_q=5 R=  100.0 delta=2.27e-04 extrema=11 (expect 11)
n_q=5 R=  500.0 delta=5.52e-04 extrema=11 (expect 11)
n_q=5 R= 1000.0 delta=6.38e-04 extrema=11 (expect 11)
n_q=7 R=    5.0 delta=4.01e-10 extrema=169 (expect 15)
n_q=7 R=   10.0 delta=2.34e-08 extrema=17 (expect 15)
n_q=7 R=   20.0 delta=3.25e-07 extrema=15 (expect 15)
n_q=7 R=   50.0 delta=3.12e-06 extrema=15 (expect 15)
n_q=7 R=  100.0 delta=9.84e-06 extrema=15 (expect 15)
n_q=7 R=  500.0 delta=4.84e-05 extrema=15 (expect 15)
n_q=7 R= 1000.0 delta=7.15e-05 extrema=15 (expect 15)
rescaled max error / table max error = 2.702703  (1/y_min = 2.702703)
```

**The range.** Every closed-shell driver sets

$$ y_{\min} = 2(\varepsilon_{\mathrm{LUMO}} - \varepsilon_{\mathrm{HOMO}}), \qquad y_{\max} = 2(\varepsilon_{n_{\mathrm{mo}}} - \varepsilon_1) . $$

The smallest denominator excites two electrons from the HOMO into the
LUMO, which gives $y_{\min}$. No denominator exceeds twice the full orbital
energy spread, which gives $y_{\max}$. $n_{\mathrm{mo}}$ counts the orbitals
the SCF retained: the columns padded in for dropped linear dependences carry
no orbital. $\varepsilon_1$ is the lowest orbital
energy, a frozen-core orbital when `frozen_core > 0`. The range is then
wider than the active $\Delta_{ij}^{ab}$ need, which is safe.

**The error in the energy.** Take $E_{\mathrm{OS}} = -\sum(ia|jb)^2/\Delta$.
Every numerator is non-negative, so the triangle inequality bounds the
quadrature error of $E_{\mathrm{OS}}$ by

$$ \big|E_{\mathrm{OS}}^{\mathrm{quad}} - E_{\mathrm{OS}}\big| \le \frac{\delta(R_{\mathrm{tab}})}{y_{\min}}\sum_{ijab}(ia|jb)^2 , $$

provided every $\Delta_{ij}^{ab}$ lies in the fitted range
$[y_{\min}, R_{\mathrm{tab}}\,y_{\min}]$ of the chosen table entry. A small gap
makes $y_{\min}$ small and loosens the bound. A wide orbital spectrum makes
$R$ large and forces a table entry with a larger $\delta$.

The rules for the table:

- `n_quad` must be 3, 5 or 7. Any other value is an error, not a rounding.
- The table entry used is the first with
  $R_{\mathrm{tab}} \ge 0.99\,R$. An entry up to 1% short of the true range
  is accepted, to absorb round-off. Denominators in that last 1% lie outside
  the fitted range, and the bound above does not cover them.
- $R$ beyond the largest entry is an error. The largest entry is 100 for
  `n_quad` = 3 and 1000 for 5 and 7.
- The CLI default is `n_quad` = 7.

> **Verified equation @eq:laplace-identity** · Laplace identity
>
> $\int_0^\infty e^{-tx}dt = 1/x$ for $x > 0$. The energy assembled from
> (@eq:laplace-factorization), integrated over $t$ by an adaptive quadrature, equals the
> brute-force spin-orbital MP2 energy (to about $2\times10^{-15}$ on the
> script's model).
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_family_sympy.py`, part F |
> | Negative control | the half-exponent of $B(t)$ changed from $\tfrac12$ to 1 must fail ("FAIL F") |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/laplace.rs::weighted_b_mo` |
> | Code test | `laplace_mp2_h2o_ccpvdz_vs_pyscf_dfmp2` in `crates/ferric-mp2/tests/validation_laplace_mp2.rs` (and its four siblings): the production energy against exact DF-MP2 and against a quadrature-isolated numpy reference (section @sec:laplace-mp2-anchors) |
>
> <!-- verified: id=laplace.identity; script=scripts/mp2_family_sympy.py; claim=F; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/laplace.rs::weighted_b_mo; rust_test=ferric-mp2/tests/validation_laplace_mp2.rs::laplace_mp2_h2o_ccpvdz_vs_pyscf_dfmp2 -->

The proof covers the exact integral. The minimax weights are tabulated data
and no committed script proves them. Their error in the energy is measured
instead (section @sec:laplace-mp2-anchors). The equioscillation, the $\delta = 3.1\times10^{-6}$
figure and the rescaled error $\delta/y_{\min}$ above were checked
numerically on the tables in `minimax.rs` for this section.

## The factorized energy {#laplace-mp2-factorized-energy}

At a fixed $t$, split the exponential:
$e^{-t\Delta_{ij}^{ab}} = e^{-t(\varepsilon_a - \varepsilon_i)}\,e^{-t(\varepsilon_b - \varepsilon_j)}$.
Give half of each pair's factor to each fitted factor $B^P_{ia}$ of (@eq:closed-shell-ri-mp2-4).
Then a product $B^P_{ia}(t)B^P_{ia}(t)$ carries the whole factor
$e^{-t(\varepsilon_a - \varepsilon_i)}$:

$$ B^P_{ia}(t) = B^P_{ia}\,e^{-t(\varepsilon_a - \varepsilon_i)/2}, \qquad J_{PQ}(t) = \sum_{ia} B^P_{ia}(t)B^Q_{ia}(t), \qquad G_{PQ}[i,j]{}(t) = \sum_a B^P_{ia}(t)\,B^Q_{ja}(t). $$

Now expand the two sums of (@eq:closed-shell-ri-mp2-3) at fixed $t$.

- **The Coulomb term.** Write $(ia|jb)^2 = \sum_{PQ}B^P_{ia}B^P_{jb}B^Q_{ia}B^Q_{jb}$
  and attach the exponentials. The $(i,a)$ factors collect into $J_{PQ}(t)$
  and the $(j,b)$ factors into a second copy of it:
  $\sum_{ijab}(ia|jb)^2e^{-t\Delta} = \sum_{PQ}J_{PQ}(t)^2$.
- **The exchange term.** In $(ia|jb)(ib|ja)$ the occupied index $i$ meets
  $a$ in the first integral and $b$ in the second. Collect the sum over $a$
  first: it pairs $i$ with $j$ through $a$, which is $G_{PQ}[i,j]$. The sum
  over $b$ gives $G_{PQ}[j,i]$. So
  $\sum_{ijab}(ia|jb)(ib|ja)e^{-t\Delta} = \sum_{PQ}\sum_{ij}G_{PQ}[i,j]\,G_{PQ}[j,i]$.

Integrate over $t$ with the rule (@eq:laplace-identity):

$$ E^{(2)} \approx -\sum_k w_k\Big[\,2\sum_{PQ}J_{PQ}(t_k)^2 - \sum_{PQ}\sum_{ij} G_{PQ}[i,j]{}(t_k)\,G_{PQ}[j,i]{}(t_k)\Big], \qquad E_{\mathrm{OS}} \approx -\sum_k w_k\sum_{PQ}J_{PQ}(t_k)^2 . \label{eq:laplace-factorization} $$

In the split of (@eq:mp2-cs-spin-adaptation), $E_{\mathrm{OS}}$ is the $J^2$ term and
$E_{\mathrm{SS}}$ is $J^2$ minus the $G\cdot G$ term.

Check the limit $t = 0$. All exponentials are 1, $B(0) = B$, and
$\sum_{PQ}J_{PQ}(0)^2 = \sum_{ijab}(ia|jb)^2$: the numerator of
$E_{\mathrm{OS}}$ summed without its denominator. The Laplace weights then
supply $1/\Delta$ point by point.

> **Verified equation @eq:laplace-factorization** · factorization at fixed $t$
>
> At any fixed $t$ and for any coefficients,
> $\sum_{PQ}J_{PQ}(t)^2 = \sum_{ijab}(ia|jb)^2e^{-t\Delta_{ij}^{ab}}$ and
> $\sum_{PQ}\sum_{ij}G_{PQ}[i,j]G_{PQ}[j,i] = \sum_{ijab}(ia|jb)(ib|ja)e^{-t\Delta_{ij}^{ab}}$.
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 3 |
> | Negative control | the half-exponent $-\tfrac12t \to -t$ must fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/laplace_os.rs::add_gram_lower`, `ferric-mp2/src/laplace_os.rs::lower_dot`, `ferric-mp2/src/laplace.rs::laplace_exchange_energy` |
> | Code test | `laplace_mp2_h2o_ccpvdz_vs_pyscf_dfmp2` in `crates/ferric-mp2/tests/validation_laplace_mp2.rs`: the MO energy, Coulomb and exchange, against the quadrature-isolated numpy reference, at most $3.1\times10^{-11}$ Ha |
>
> <!-- verified: id=laplace.factorization; script=scripts/mp2_variant_identities.py; claim=3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/laplace_os.rs::add_gram_lower, ferric-mp2/src/laplace_os.rs::lower_dot, ferric-mp2/src/laplace.rs::laplace_exchange_energy; rust_test=ferric-mp2/tests/validation_laplace_mp2.rs::laplace_mp2_h2o_ccpvdz_vs_pyscf_dfmp2 -->

## The AO form of the Coulomb term {#laplace-mp2-ao-form-coulomb-term}

$J_{PQ}(t)$ can be computed without MO factors at all. Expand
$B^P_{ia} = \sum_{\mu\nu}C_{\mu i}B^P_{\mu\nu}C_{\nu a}$ in
$J_{PQ}(t) = \sum_{ia}B^P_{ia}B^Q_{ia}e^{t\varepsilon_i}e^{-t\varepsilon_a}$.
The sum over $i$ now meets only two coefficients and one exponential, and so
does the sum over $a$. Do those sums first. They define the occupied and
virtual **pseudo-densities**:

$$ \underline P(t) = \sum_i C_{\cdot i}\,e^{+t\varepsilon_i}\,C_{\cdot i}^{\mathsf T}, \qquad \underline Q(t) = \sum_a C_{\cdot a}\,e^{-t\varepsilon_a}\,C_{\cdot a}^{\mathsf T}, \qquad J_{PQ}(t) = \operatorname{Tr}\big[B^P\,\underline P(t)\,B^Q\,\underline Q(t)\big], \label{eq:laplace-ao-trace} $$

with $B^P_{\mu\nu}$ the dressed AO factor. They are underlined here to keep
them apart from the auxiliary index $P$ and the MP2 density.

At $t = 0$ and with no frozen core, $\underline P(0) = C_oC_o^{\mathsf T}$ is
half the Hartree–Fock density, hence the name. At $t > 0$ each orbital is
weighted by its own exponential. The AO form is the one a reduced-scaling
method would sparsify (section @sec:local-laplace-sos); as written here it is dense.
The same factorization, with the Laplace variable read as an imaginary
time, splits the independent-particle
polarizability $\chi_0(iu)$ of RPA into occupied and virtual products
(section @sec:laplace-ao-chi0). That formulation reaches $\mathcal O(N^3)$
only with AO sparsity; `crates/ferric-rpa/src/ao_rpa.rs` implements the
MO-basis version, which keeps the dense $\mathcal O(N^4)$ scaling.

`build_pseudo_density_occ` and `build_pseudo_density_vir` form the
pseudo-densities, and `laplace_ao_coulomb_energy` forms the trace in panels
of $\mu$ rows.

The exchange term has no AO trace of this shape. The script's negative
control shows that the natural candidate
$\sum_{PQ}\operatorname{Tr}(B^P\underline P B^Q\underline Q B^Q\underline P B^P\underline Q)$
is not it: it contracts the wrong index pairs. The AO path therefore still
forms the exchange term from the MO factors $B(t)$.

> **Verified equation @eq:laplace-ao-trace** · AO trace of the Coulomb term
>
> $\operatorname{Tr}[B^P\underline P(t)B^Q\underline Q(t)] = J_{PQ}(t)$
> elementwise.
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 3 |
> | Negative control | the four-factor AO trace used as the exchange term must differ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/laplace.rs::laplace_ao_coulomb_energy`, `build_pseudo_density_occ`, `build_pseudo_density_vir` |
> | Code test | `laplace_mp2_h2o_ccpvdz_vs_pyscf_dfmp2` in `crates/ferric-mp2/tests/validation_laplace_mp2.rs`: the AO energy against the MO energy on the same grid, at most $3.4\times10^{-13}$ Ha |
>
> <!-- verified: id=laplace.ao-trace; script=scripts/mp2_variant_identities.py; claim=3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/laplace.rs::laplace_ao_coulomb_energy; rust_test=ferric-mp2/tests/validation_laplace_mp2.rs::laplace_mp2_h2o_ccpvdz_vs_pyscf_dfmp2 -->

## SOS-MP2 {#laplace-mp2-sos-mp2}

Section @sec:closed-shell-ri-mp2-energy-splits showed that about three quarters of the MP2 correlation
energy of water is opposite-spin. Scaled opposite-spin MP2 keeps only that
part and scales it:

$$ E_{\mathrm{SOS}} = c_{\mathrm{OS}}\,E_{\mathrm{OS}}, \qquad c_{\mathrm{OS}} = 1.3 \text{ by default (Jung, Lochan, Dutoi, Head-Gordon)}. \label{eq:laplace-mp2-5} $$

There is no $c_{\mathrm{SS}}$, by design. Dropping the same-spin term is what
lets the denominator factorize into independent $(i,a)$ and $(j,b)$
contractions. Compare the two intermediates of @sec:laplace-mp2-factorized-energy:

- In the opposite-spin numerator $(ia|jb)^2$, the $(i,a)$ and $(j,b)$
  pairings match the split of $e^{-t\Delta}$. The intermediate $J_{PQ}(t)$
  carries no orbital index at all. Forming it from $B(t)$, an
  $N_{\mathrm{aux}}\times n_on_v$ matrix, takes of order
  $N_{\mathrm{aux}}^2n_on_v$ multiply-adds per point: fourth order.
- In the same-spin exchange product $(ia|jb)(ib|ja)$ the pairings cross.
  $i$ shares $a$ with $j$, so the intermediate $G_{PQ}[i,j]$ keeps both
  occupied indices. Forming it takes of order $N_{\mathrm{aux}}^2n_o^2n_v$
  multiply-adds per point:
  fifth order, like RI-MP2 itself. No change to the denominator undoes the
  crossing, because it is in the numerator. Over $n_q$ points that is
  $n_qN_{\mathrm{aux}}/n_v$ times the canonical $n_o^2n_v^2N_{\mathrm{aux}}$,
  about 30 for water in cc-pVDZ at $n_q = 7$ ($N_{\mathrm{aux}} = 84$,
  $n_v = 19$). The kind `laplace-mp2` is therefore not a faster MP2. It is
  the quadrature and AO-against-MO anchor for the SOS energy.

So the SOS energy is the part of MP2 whose Laplace form costs less than the
canonical sum. Two input rules follow:

- The CLI warns if `[mp2] c_ss` is set.
- A non-finite $c_{\mathrm{OS}}$ is an error.

Check the limit $c_{\mathrm{OS}} = 1$. Then $E_{\mathrm{SOS}} = E_{\mathrm{OS}}$,
and the Laplace result must reproduce the opposite-spin energy of
`scs_mp2` to within the quadrature error. Section @sec:laplace-mp2-anchors gives the measured
agreement.

For water in cc-pVDZ (the `4cd32d995` build) the error against the
canonical RI value falls from $3.72\times10^{-4}$ to $4.94\times10^{-8}$ Ha
as `n_quad` goes from 3 to 7:

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

ref = ferric.run_scs_mp2(mol, bs, aux, c_os=1.0, c_ss=1.0).e_os
print(f"E_OS (canonical RI) = {ref:.10f}")
for n in (3, 5, 7):
    r = ferric.run_laplace_sos_mp2(mol, bs, aux, c_os=1.0, n_quad=n)
    print(f"n_quad={n}: E_OS = {r.e_os:.10f}  error = {r.e_os - ref:+.2e}")
```

```text
E_OS (canonical RI) = -0.1524402134
n_quad=3: E_OS = -0.1528123255  error = -3.72e-04
n_quad=5: E_OS = -0.1524478828  error = -7.67e-06
n_quad=7: E_OS = -0.1524402628  error = -4.94e-08
```

## Two spins {#laplace-mp2-open-shell}

For an unrestricted reference the opposite-spin energy pairs an $\alpha$
excitation $(i,a)$ with a $\beta$ excitation $(j,b)$. Each spin has its own
orbitals and orbital energies, marked by a bar for $\beta$:

$$ E_{\mathrm{OS}} = -\sum_{ia}\sum_{\bar\jmath\bar b}\frac{(ia|\bar\jmath\bar b)^2}{x_{i\bar\jmath}^{a\bar b}}, \qquad x_{i\bar\jmath}^{a\bar b} = (\varepsilon_a - \varepsilon_i) + (\varepsilon_{\bar b} - \varepsilon_{\bar\jmath}) . $$

**The factorization.** The auxiliary functions do not carry a spin, so
$(ia|\bar\jmath\bar b) = \sum_P B^P_{ia}B^P_{\bar\jmath\bar b}$. Write the square with
two auxiliary indices and split $e^{-tx}$ over the two excitations, as in
@sec:laplace-mp2-factorized-energy:

$$ \sum_{ia\bar\jmath\bar b}(ia|\bar\jmath\bar b)^2e^{-tx} = \sum_{PQ}\Big[\sum_{ia}B^P_{ia}B^Q_{ia}e^{-t(\varepsilon_a-\varepsilon_i)}\Big]\Big[\sum_{\bar\jmath\bar b}B^P_{\bar\jmath\bar b}B^Q_{\bar\jmath\bar b}e^{-t(\varepsilon_{\bar b}-\varepsilon_{\bar\jmath})}\Big] . $$

The brackets are the matrix $J$ of each spin, so

$$ E_{\mathrm{OS}} \approx -\sum_k w_k\sum_{PQ}J^\alpha_{PQ}(t_k)\,J^\beta_{PQ}(t_k) . \label{eq:laplace-open-shell} $$

With equal spins this is $-\sum_kw_k\sum_{PQ}J_{PQ}^2$ of
(@eq:laplace-factorization). The code has one kernel with a list of spins: one
entry for a closed shell, two for an open one. Each spin adds one contraction
of the cost of $J$; nothing couples the two spins before the final trace.

**The range.** The grid must cover every $x_{i\bar\jmath}^{a\bar b}$. For spin
$\sigma$ let $g_\sigma = \min_a\varepsilon_a - \max_i\varepsilon_i$ and
$W_\sigma = \max_a\varepsilon_a - \min_i\varepsilon_i$, so that
$g_\sigma \le \varepsilon_a - \varepsilon_i \le W_\sigma$ with both ends attained. The two
excitations are chosen independently, so their sum has the extremes

$$ y_{\min} = g_\alpha + g_\beta, \qquad y_{\max} = W_\alpha + W_\beta , \label{eq:laplace-open-shell-range} $$

both attained as well. The range $[2g_\alpha, 2W_\alpha]$ of one spin is the
wrong one. If $g_\beta < g_\alpha$ the smallest denominator is
$2g_\alpha - (g_\alpha - g_\beta)$, below its lower end, and those terms, the
largest of the sum, are integrated with weights that were not fitted there.
For a closed shell (@eq:laplace-open-shell-range) is the range of
@sec:laplace-mp2-quadrature. A reference with $y_{\min} \le 0$, an occupied
orbital above a virtual one, is refused: $1/x$ has no such expansion there.

**An empty channel.** If one spin has no occupied or no virtual orbital
(the hydrogen atom), the sum is empty and $E_{\mathrm{OS}} = 0$.

**References.** A UHF reference is used as it is. An ROHF reference is first
rotated to the semi-canonical orbitals of each spin
(`ferric_scf::semicanonical::unrestricted_reference`), because the formula
needs each spin's Fock matrix diagonal within the occupied and within the
virtual space. There the occupied-virtual block $f^\sigma_{ia}$ does not
vanish, and second-order perturbation theory has the further singles term
$\sum_\sigma\sum_{ia}|f^\sigma_{ia}|^2/(\varepsilon_i - \varepsilon_a)$
(`ferric_scf::singles::rohf_singles_energy`). It is part of the total energy, is
reported apart from $c_{\mathrm{OS}}E_{\mathrm{OS}}$, and is not scaled:
$c_{\mathrm{OS}}$ was fitted for closed-shell and unrestricted opposite-spin
energies.

The `ao`, `ao-sparse` and `local` formulations are closed shell and refuse
an open-shell reference.

> **Verified equation @eq:laplace-open-shell** · opposite-spin energy of two spins
>
> At fixed $t$ and for any factors and orbital energies of two spins of
> different size, $\sum_{PQ}J^\alpha_{PQ}J^\beta_{PQ} = \sum(ia|\bar\jmath\bar b)^2e^{-tx}$.
>
> | | |
> |---|---|
> | Proof | `scripts/laplace_open_shell_sos_sympy.py`, checks 1 to 4 |
> | Negative control | $J^\beta$ replaced by $J^\alpha$ gives a different polynomial; the sign of the virtual exponent changed must fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/laplace_os.rs::opposite_spin_energy` |
> | Code test | `the_kernel_is_the_four_index_sum_at_any_tier_panel_and_wave` and `uhf_matches_the_opposite_spin_u_ri_mp2_energy_and_converges` in `crates/ferric-mp2/src/laplace_os.rs` |
>
> <!-- verified: id=laplace.open-shell; script=scripts/laplace_open_shell_sos_sympy.py; claim=mixed-spin-factorization; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/laplace_os.rs::opposite_spin_energy; rust_test=ferric-mp2/src/laplace_os.rs::uhf_matches_the_opposite_spin_u_ri_mp2_energy_and_converges -->

> **Verified equation @eq:laplace-open-shell-range** · range of the mixed-spin denominators
>
> $g_\alpha + g_\beta \le x \le W_\alpha + W_\beta$, with equality at the frontier
> and at the outermost orbitals.
>
> | | |
> |---|---|
> | Proof | `scripts/laplace_open_shell_sos_sympy.py`, checks 5 to 7 |
> | Negative control | twice the range of the $\alpha$ spin misses denominators, and its grid breaks the energy bound of @sec:laplace-mp2-quadrature that the mixed-spin grid satisfies |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/laplace_os.rs::opposite_spin_range` |
> | Code test | `the_range_spans_the_mixed_spin_denominators` in `crates/ferric-mp2/src/laplace_os.rs` |
>
> <!-- verified: id=laplace.open-shell.range; script=scripts/laplace_open_shell_sos_sympy.py; claim=range-enumerated; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/laplace_os.rs::opposite_spin_range; rust_test=ferric-mp2/src/laplace_os.rs::the_range_spans_the_mixed_spin_denominators -->

## The algorithm {#laplace-mp2-algorithm}

| Step | Quantity | Function |
|---|---|---|
| 1 | $y_{\min}$, $y_{\max}$, the grid (@eq:laplace-mp2-2, @eq:laplace-open-shell-range) | `opposite_spin_range`, `LaplaceQuadrature::new` |
| 2 | $V$, $M = L^{-1}$ | `coulomb_metric_2c`, `cholesky_inverse_sqrt` |
| 3 | full MP2, MO path: dressed $B^P_{ia}$ in occupied panels | `ov_pair_blocks_only` |
| 3 (SOS) | $B^P_{ia}$ of each spin in occupied panels, one pass over the AO integrals when they fit | `ov_panels` |
| 3′ | AO path: dressed $B^P_{\mu\nu}$, stored sparse (threshold $10^{-12}$) | `compute_ao`, `compute_sos_ao` |
| 4 | full MP2, MO path: per occupied pair, $(ia\|jb)$ against $D_{ij}^{ab}$ | `compute_mo_spin` |
| 4 (SOS) | per panel and point: the panel's share of $J^\sigma(t_k)$; then the trace (@eq:laplace-open-shell) | `accumulate_j`, `lower_dot` |
| 4′ | AO path, per point: $\underline P(t_k)$, $\underline Q(t_k)$, the trace (@eq:laplace-ao-trace), and (full MP2) $\sum G\cdot G$ | `laplace_ao_coulomb_energy`, `laplace_exchange_energy` |
| 5 | $-\sum_k w_k(\ldots)$ | per-point terms collected, then summed in point order |

Which path each entry point takes:

| Entry | Coulomb term | Exchange term |
|---|---|---|
| `laplace-mp2` (`laplace_ri_mp2` → `compute_mo_spin`) | MO, per pair | MO, per pair |
| `laplace-sos-mp2`, `mo` (default), closed or open shell | MO $J^\sigma = B^\sigma(t)B^\sigma(t)^{\mathsf T}$ (`compute_sos_mo`) | none |
| `laplace-sos-mp2`, `ao` | AO trace (`compute_sos_ao(.., None)`) | none |
| `LaplaceMp2::compute_ao` (`laplace_lmp2` with a cutoff) | AO trace (@eq:laplace-ao-trace) | MO $G\cdot G$; library and tests, the AO side of the MO ≡ AO checks |

Only the scaling depends on $t$. $B^P_{ia}$ is built once (step 3); each
point rescales a copy by a diagonal factor, which takes $n_o + n_v$
exponentials and one pass over the tensor, before the contractions of
step 4. The SOS kernel rescales a few occupied orbitals at a time, so its copy
stays near the size of $J$.

## The kernel {#laplace-mp2-kernel}

At fixed nodes the sum over $k$ can move inside the sum over orbitals. The
full MP2 energy is then the RI-MP2 pair energy with $1/\Delta$ replaced by
its quadrature,

$$ D_{ij}^{ab} = \sum_k w_k\, e^{t_k(\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b)}, \qquad
E = -\sum_{ijab} D_{ij}^{ab}\,(ia|jb)\,[2(ia|jb) - (ib|ja)] . $$

`ferric-mp2/src/laplace.rs::LaplaceMp2::compute_mo_spin` evaluates it in the
occupied-pair loop of RI-MP2: one block $(ia|jb)$ per pair serves every
quadrature point, and no copy of $B^P_{ia}$ is made. Its inner loop over
$b$, for one pair and one $a$ (`denominators` holds $D_{ij}^{ab}$):

```rust
for ((&g_ab, &g_ba), d) in g.row(a).iter().zip(g.column(a)).zip(&denominators) {
    os_ij += d * g_ab * g_ab;            // D (ia|jb)^2
    ss_ij += d * g_ab * (g_ab - g_ba);   // D (ia|jb) [(ia|jb) - (ib|ja)]
}
```

Pairs $i<j$ count twice. The occupied orbitals are added in ascending order,
so the energy has the same bits on any number of threads.

The SOS energy, `ferric-mp2/src/laplace_os.rs::opposite_spin_energy`, has no exchange
term and keeps the factorized form, so nothing needs all of $B(t)$ at once. It reads the
factors a panel of occupied orbitals at a time and adds each panel to $J^\sigma(t_k)$ of
every point in flight. The per-point terms are added on one thread in point order, for
the reason of section @sec:pair-kernel-parallel-loop-fixed-summation. The core of
`accumulate_j` is `add_gram_lower`, one GEMM per block of 128 columns, rows on and below
the diagonal only:

```rust
general_mat_mul(
    1.0,
    &b.slice(s![q0.., ..]),               // B^P_ia(t_k), P >= q0
    &b.slice(s![q0..q0 + n, ..]).t(),     // B^Q_ia(t_k), Q in the block
    1.0,                                  // added to the earlier panels
    &mut tile.slice_mut(s![q0.., ..]),    // J^sigma_PQ(t_k)
);
```

and after the last panel the energy takes `lower_dot` of the first and the
last spin's matrix, which for a closed shell are the same one:

```rust
for (j, &w) in js.iter().zip(ws) {
    energy -= w * lower_dot(&j[0], &j[j.len() - 1]);   // -w_k J^alpha . J^beta
}
```

`compute_ao` and `compute_sos_ao` collect the per-point terms and add them on
one thread in point order, for the reason of
section @sec:pair-kernel-parallel-loop-fixed-summation. The block widths do
not depend on `RAYON_NUM_THREADS`, so with `[parallel] blas_threads = 1` the SOS
energy is bit-identical across thread counts, which
`crates/ferric-cli/tests/thread_count_determinism.rs` checks in separate
processes.

Three points about it:

- **The half exponent.** `weighted_b_mo` multiplies by
  $e^{t\varepsilon_i/2}e^{-t\varepsilon_a/2}$, the outer product of a per-occupied
  and a per-virtual vector. Each $J$ element is a product of two $B(t)$, so
  the halves recombine into $e^{-t(\varepsilon_a - \varepsilon_i)}$. The
  negative control of verified equation @eq:laplace-identity changes this $\tfrac12$ to 1.
- **The symmetric $J$.** `add_gram_lower` forms only the lower triangle of
  $J^\sigma = B^\sigma(t)B^\sigma(t)^{\mathsf T}$, and `lower_dot` counts each
  off-diagonal product of $J^\alpha$ and $J^\beta$ twice.
- **The exchange blocks.** `laplace_exchange_energy` reads `b_t` as an
  $(N_{\mathrm{aux}}n_o)\times n_v$ matrix $X$. It forms
  $Y = X_{\mathrm{blk}}X^{\mathsf T}$ in blocks of whole auxiliary indices $P$,
  so that each $n_o\times n_o$ block $G_{PQ}$ lies inside one $Y$ block.

## Reproducibility and memory {#laplace-mp2-reproducibility-memory}

- **Fixed blocking.** The $J$ lower triangle is built in fixed blocks of
  `J_COL_BLOCK` = 128 columns, and the block sums are folded in order.
  The per-task memory share is the budget divided by the compile-time
  constant `NOMINAL_TASK_WORKERS` = 8, not by the live pool size. Block
  widths do not depend on `RAYON_NUM_THREADS`, so the Laplace contractions
  add no thread-count dependence. With `[parallel] blas_threads = 1` every
  bit of the energy is then thread-independent, which
  `crates/ferric-mp2/tests/laplace_energy_is_thread_independent.rs` checks.
  With the default serial BLAS count, the pool size, the metric factor and
  the SCF move in the last bits with the pool size (section
  @sec:determinism-and-memory-blas-thread-counts).
- **Wide pools.** A pool wider than 8 can exceed the budget by
  $n_{\mathrm{workers}}/8$. The code warns when that happens
  (`warn_if_task_workers_exceed_nominal`). The per-task share has a
  64 MiB floor (`MIN_PER_TASK`), which depends on nothing ambient.
- **SOS, MO path.** The factors of all spins, $N_{\mathrm{aux}}\sum_\sigma
  n_o^\sigma n_v^\sigma$ numbers, are kept in memory when they fit beside one point's
  matrices, else on scratch disk or recomputed from the AO integrals, in panels
  of occupied orbitals. Each point in flight holds
  $N_{\mathrm{aux}}^2$ per spin and a weighted copy of about the same size. A tight
  budget lowers the number of points in flight, and each further group of
  points reads the factors again. The panel height follows the shapes and
  the budget, so memory, disk and recompute give the same bits. The dense AO
  tensor is never required; the AO source spills when it does not fit.
- **Full MP2, MO path.** It holds $B_{ov}$ ($N_{\mathrm{aux}}n_on_v$) in
  memory, on scratch disk or recomputed, as `[memory] storage` and the budget
  say, and $n_on_v^2$ per worker.
- **AO path.** It holds two $N_{\mathrm{aux}}N^2$ tensors at once, plus the
  sparsified copy. It fails fast when `laplace_dressing_peak_bytes` exceeds
  the budget. Every point reads the whole tensor, so it has no disk or
  recomputed form, and says so under `storage = "disk"` or `"recompute"`.
- **Choosing a path.** The AO peak grows as $N_{\mathrm{aux}}N^2$ against
  $N_{\mathrm{aux}}n_on_v$ for `mo`. For `laplace-sos-mp2` the two give the
  same energy (section @sec:laplace-mp2-anchors), so `mo` is the path to use when memory is
  short. The kind `laplace-mp2` always takes the MO
  path.

## Anchors {#laplace-mp2-anchors}

| Check | Reference | Agreement | Test |
|---|---|---|---|
| `laplace-mp2`, five systems, $R$ = 19.0 to 45.7, `n_quad` = 7 | exact DF-MP2 (PySCF `DFMP2`) | the minimax quadrature error, at most $2.2\times10^{-7}$ Ha (H2O/aug-cc-pVDZ), bar $2\times10^{-6}$ | `laplace_mp2_*_vs_pyscf_dfmp2` in `crates/ferric-mp2/tests/validation_laplace_mp2.rs` |
| same five systems | quadrature-isolated reference: a dense numpy $(i,a,j,b)$ sum on PySCF fitted integrals with $1/\Delta$ replaced by the same minimax nodes, rescaled as in (@eq:laplace-mp2-2) | at most $3.1\times10^{-11}$ Ha | same tests |
| MO against AO, same grid | — | at most $3.4\times10^{-13}$ Ha | same tests |
| `laplace-sos-mp2` $E_{\mathrm{OS}}$, five closed-shell systems, all electrons | PySCF `DFMP2` `e_corr_os`, same auxiliary basis | the quadrature error, at most $1.4\times10^{-7}$ Ha at `n_quad` = 7 | `sos_mp2_*_vs_pyscf_dfmp2` in `crates/ferric-mp2/tests/validation_sos_mp2.rs` |
| SOS, MO against AO | — | $1.6\times10^{-14}$ measured, bar $10^{-10}$ | same tests |

<!-- figures: site/src/reference/validation.md rows "laplace-mp2", "laplace-sos-mp2"; crates/ferric-mp2/tests/validation_laplace_mp2.rs module doc table (MEASURED 2026-10-03); crates/ferric-mp2/tests/validation_sos_mp2.rs module doc -->

The rows separate two sources of error. The first row compares with exact
DF-MP2, so it measures the quadrature error and any implementation error
together. The second row uses the same quadrature in an independent numpy
code, so it isolates the implementation. `validation_laplace_mp2.rs`
asserts the second row so that a disagreement with DF-MP2 can be
attributed. Its "vs exact DF-MP2" column reproduces each system's
independently computed quadrature error to the last printed digit. The MO
and AO rows compare two independent constructions of the same number.

The test's negative controls are recorded mutations:

| Mutation | Error produced | Bar |
|---|---|---|
| drop one weight | $1.30\times10^{-2}$ | $10^{-9}$ |
| take $y_{\max}$ from $\varepsilon_{\mathrm{HOMO}}$ | $1.31\times10^{-3}$ | $10^{-9}$ |
| frozen core off by one | $2.46\times10^{-3}$ | $10^{-9}$ |

Each produces an error far above its bar against the quadrature-isolated
reference.

Both kinds are graded Proven. For SOS the grade covers the `mo` and `ao`
formulations on RHF references only. Frozen core is not covered by the PySCF reference.

**Known limits (2026-11-15).**

- Only `n_quad` = 3, 5, 7 are tabulated. There is no error-controlled choice
  of the number of points.
- $y_{\max}$ includes frozen-core energies, which widens $R$.
- Open shells: MO formulation only. There is no
  external reference for them; the test compares with U-RI-MP2.
- The AO path is dense; no reduced scaling has been measured for it.
- `build_pseudo_density_occ` and `build_pseudo_density_vir` are scalar
  triple loops, not GEMMs.

## Sources

| Source | Used for |
|---|---|
| `scripts/laplace_open_shell_sos_sympy.py` | verified equations @eq:laplace-open-shell, @eq:laplace-open-shell-range |
| `scripts/mp2_family_sympy.py`, part F; `scripts/mp2_variant_identities.py`, claim 3 | verified equations @eq:laplace-identity, @eq:laplace-factorization, @eq:laplace-ao-trace |
| M. Häser and J. Almlöf, J. Chem. Phys. 96, 489 (1992) (as listed in `site/src/reference/references.md`) | the Laplace-transformed denominator |
| A. Takatsuka, S. Ten-no and W. Hackbusch, J. Chem. Phys. 129, 044112 (2008) | the minimax tables |
| Y. Jung, R. C. Lochan, A. D. Dutoi and M. Head-Gordon, J. Chem. Phys. 121, 9793 (2004) | SOS-MP2 and $c_{\mathrm{OS}} = 1.3$ |
| `site/src/reference/validation.md`; the two validation test files | the anchor figures |

Changes from the sources:

- The pseudo-densities are underlined.
- The quadrature range is stated with the frozen-core caveat and the 1%
  table slack.
- The minimax error statements (equioscillation, $\delta/y_{\min}$, the
  energy bound) and the per-point operation counts of @sec:laplace-mp2-sos-mp2
  were checked numerically for this section.
- The `local` formulation is treated in full in section @sec:local-laplace-sos.
