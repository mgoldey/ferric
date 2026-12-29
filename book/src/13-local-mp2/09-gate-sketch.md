# Integrals of the occupied gate by estimated norm {#lmp2-gate-sketch}

<!-- status: edit; registry: local-mp2 -->

*Notation follows section @sec:lmp2-robust-local-fit: $c_i$ are the coefficients of the fit of
occupied orbital $i$, $D_i$ its functions, $\Phi_i$ the penalty, $R_i$ the residual and
$J_{kj}$ the matrix $(ka|jb)$ with one row per virtual $a$ of $k$. The number
$\varepsilon/\rho$ is the size of an integral at which the smooth cutoff ends (section
@sec:lmp2-smooth-cutoff).*

The gate of section @sec:lmp2-smooth-cutoff-occupied reads the integrals of all pairs that share
an occupied orbital, on every virtual in reach. In a long molecule most of them are far below the
cutoff: their two densities are far apart, or a virtual is far from its orbital. Making them costs
more than everything else in the integral-direct path. This section
finds the rows and columns of each $J_{kj}$ that are worth making, at a cost that is small beside
the integrals themselves.

The plan is: the estimate and its cost, how sure it is, what is made and read, and what a missed
row does to the energy.

| Symbol | Meaning | In the code |
|---|---|---|
| $G$ | one row per virtual, $m = 8$ columns of normal random numbers | `ferric-mp2/src/robust_fit/sketch.rs::gaussians` |
| $\tau$ | $0.1\,\varepsilon/\rho$, the cut on the norm of a row or column | `ferric-mp2/src/lmp2_direct/robust.rs::UNREAD` |
| $4\tau$ | the cut on the largest norm of a pair | `ferric-mp2/src/lmp2_direct/robust.rs::PAIR_MADE` |

At the default $\rho = 2$, $\tau = 0.05\,\varepsilon$ and $4\tau = \varepsilon/5$.

## Norms from a product with random numbers {#lmp2-gate-sketch-norms}

Let $x$ be row $a$ of $J_{kj}$ and $n = |x|$. The numbers $z_c = \sum_b x_b G_{bc}$ are sums of
independent normal numbers, so each one is normal with the variance $\sum_b x_b^2 = n^2$. The mean of their
squares therefore estimates $n^2$:

$$ \tilde n^2 = \frac1m\sum_{c=1}^m (J_{kj}G)_{ac}^2, \qquad \langle\tilde n^2\rangle = n^2, \qquad \operatorname{var}\tilde n^2 = \frac{2n^4}{m} . \label{eq:lmp2-gs-mean} $$

With $m = 8$ the standard deviation of $\tilde n^2$ is half of $n^2$. That is enough to tell a row at
$\tau$ from one at $10\,\tau$. The columns come from $J_{kj}^{\mathsf T}G$ in the same way.

> **Verified equation @eq:lmp2-gs-mean** · the mean and the variance of the estimate
>
> In symbols, from the second and fourth moments of a normal number.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_gate_sketch_sympy.py`, check `mean` |
> | Negative control | the runner divides by $m+1$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit/sketch.rs::PairSketch` |
> | Code test | `the_estimates_are_those_of_the_integrals_of_a_molecule` in `crates/ferric-mp2/src/robust_fit/sketch.rs` |
>
> <!-- verified: id=lmp2.gate-sketch.mean; script=scripts/lmp2_gate_sketch_sympy.py; claim=mean; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit/sketch.rs::PairSketch; registry=local-mp2 -->

$J_{kj}$ itself is not needed. Multiply (@eq:lmp2-rlf-one) by $G$ from the right, and its
transpose likewise. Write $W_k$ for $\Phi_kc_k$ on the window of $k$, $R_k$ outside $D_k$ and 0 on the
functions without a penalty:

$$ J_{kj}G = \sum_{P\in D_k} c_{P,k}^{\mathsf T}\big(B_jG + \Phi_kc_jG\big)_P + \sum_{P\in D_j\setminus D_k} R_{P,k}^{\mathsf T}(c_jG)_P, \qquad J_{kj}^{\mathsf T}G = B_j^{\mathsf T}(c_kG) + c_j^{\mathsf T}(W_kG) . \label{eq:lmp2-gs-factors} $$

Each occupied orbital needs three small matrices once: $B_jG$, $c_jG$ and $W_jG$, with 8 columns each. For
a given $k$ those of all partners $j$ stand side by side, and one wide matrix product
gives the row estimates of all its pairs. The columns take a second one. For each pair the 8
columns replace the virtuals of $j$, of which there are hundreds.

> **Verified equation @eq:lmp2-gs-factors** · the estimate from the factors
>
> In numbers, for fits with whole functions, functions in the window and functions outside.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_gate_sketch_sympy.py`, check `factors` |
> | Negative control | the runner leaves the penalty out |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit/sketch.rs::PairSketch` |
> | Code test | `the_estimates_are_those_of_the_integrals_of_a_molecule` in `crates/ferric-mp2/src/robust_fit/sketch.rs` |
>
> <!-- verified: id=lmp2.gate-sketch.factors; script=scripts/lmp2_gate_sketch_sympy.py; claim=factors; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit/sketch.rs::PairSketch; registry=local-mp2 -->

$G$ is a fixed function of the index of the virtual and of the column. It has no seed and no state, so
the same input gives the same rows on any number of threads and wherever the fits are stored.
The sums over $b$ run over the virtuals in reach of $j$ alone, and those of the columns over the
virtuals in reach of $k$. So the choice for a pair follows from its two orbitals, and not from the pairs
that the pair gate or a division over MPI ranks leaves.

The estimate does depend on the sign of each virtual, because a sign multiplies one row of $G$. The
norm does not. A localization leaves the signs to rounding, so each virtual gets the sign that makes its
largest AO coefficient positive (`ferric-mp2/src/lmp2_amplitude.rs::fix_signs`). Other signs make
another choice of rows near the cut. In C$_6$H$_{14}$ (6-31G, cc-pVDZ-RI) four sets of signs give energies within
$2.3\times10^{-6}$ Ha at $\varepsilon = 10^{-2}$, $2.1\times10^{-8}$ Ha at $10^{-3}$ and
$4\times10^{-10}$ Ha at $10^{-4}$. That is the size of a step if a sign changes along a path.

The index of a virtual has the same effect. The virtuals are numbered along a curve through cells of space, and
one whose centre crosses the border of a cell can get another number and with it another row of $G$. No label
that stays with a valence virtual along a path is known to the code, so the choice of rows can change
there. The step is of the size of that from a sign.

Why normal numbers? Signs $\pm1$ are cheaper to make and have a smaller
variance. But a symmetric molecule has rows with two equal elements. Two signs cancel them with the chance $1/2$ in
each column, so all 8 estimates are 0 in one row out of 256, whatever its size (check `signs` of the
proof script). Two normal numbers never cancel exactly.

## How often a row is missed {#lmp2-gate-sketch-chance}

A row is missed if its norm $n$ is above $\tau$ and its estimate is not. The sum of the squares of 8 normal
numbers has a known distribution. With $x = 4(\tau/n)^2$ the chance is

$$ p = 1 - e^{-x}\Big(1 + x + \frac{x^2}{2} + \frac{x^3}{6}\Big) \ \le\ \frac{x^4}{24} = \frac{32}{3}\Big(\frac{\tau}{n}\Big)^8 . \label{eq:lmp2-gs-miss} $$

A row at twice the cut is missed in 2% of the cases, one at 10 times the cut in $10^{-7}$ of
them, and one at 42 times the cut in $1.1\times10^{-12}$.

> **Verified equation @eq:lmp2-gs-miss** · the chance to miss a row
>
> In symbols from the density of the sum of squares, and by 200000 samples at $n = 2\tau$.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_gate_sketch_sympy.py`, check `miss` |
> | Negative control | the runner uses 4 columns |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/robust_fit/sketch.rs::SKETCH` |
>
> <!-- verified: id=lmp2.gate-sketch.miss; script=scripts/lmp2_gate_sketch_sympy.py; claim=miss; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/robust_fit/sketch.rs::SKETCH; registry=local-mp2 -->

## What is made and what is read {#lmp2-gate-sketch-made}

1. A pair is left out if all its estimates, of rows and of columns, are below $4\tau$.
2. In the other pairs the rows and the columns with estimates above $\tau$ are made, in one
   product of the fits. If no column is above $\tau$, all columns in reach are made, and if no row is, all rows. These integrals are those of section @sec:lmp2-robust-local-fit to rounding. All
   others count as zero, in the gate and in the amplitudes.
3. The gate forms $n_{ij} = \sum_k F_{ik}J_{kj} + J_{ik}F_{kj}$ on a block of virtuals by a block. With
   $m_{kj}$ the largest element of $J_{kj}$ there, every element obeys

$$ |n_{ij}| \ \le\ \sum_k |F_{ik}|\,m_{kj} + m_{ik}\,|F_{kj}| . \label{eq:lmp2-gs-screen} $$

If the right side is below $\kappa\varepsilon/\rho$ times the smallest denominator of the block, every weight of this gate is
zero there, and the block of that pair is not formed. This step is a bound and drops nothing. The
blocks that are formed read every $J_{kj}$ with a kept row and a kept column there. A cut on
$m_{kj}$ would make the energy depend on the width of the blocks, which follows from the memory
budget.

A tile, one block by one block, stores only the pairs that it has integrals or couplings of
(`ferric-mp2/src/occupied_weights.rs::Tiles`). With the pair gate, an occupied orbital has a fixed
number of these. For C$_{32}$H$_{66}$ and C$_{48}$H$_{98}$ (6-31G, cc-pVDZ-RI,
$\varepsilon = 10^{-4}$, `gate_cal = 5.6`, blocks of 16 virtuals) all tiles together hold 0.50 and
0.81 GB and their products take 2.0 and 3.3 Gflop: the 1.2th power of the length. All ordered pairs
of occupied orbitals would be 6.7 and 33 GB.

> **Verified equation @eq:lmp2-gs-screen** · the bound of the couplings on a block
>
> In numbers for 50 random sets of integrals over three orders of magnitude.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_gate_sketch_sympy.py`, check `screen` |
> | Negative control | the runner leaves out the second sum |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/occupied_weights.rs::GateInput` |
>
> <!-- verified: id=lmp2.gate-sketch.screen; script=scripts/lmp2_gate_sketch_sympy.py; claim=screen; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/occupied_weights.rs::GateInput; registry=local-mp2 -->

An element in a row with a norm below $\tau$ is at least 10 times smaller than the end of the cutoff, so its
own size gives it no weight. It could still have one from the gate, or from the
virtual couplings of the Fock-propagated screen (section @sec:amplitude-lmp2-fock-screen).

The unit of work is one pair on its rows and columns. It is the same whether the integrals stay in memory,
go to scratch disk or are made again for every reader, and so are their bits.

## What a missed row costs {#lmp2-gate-sketch-cost}

Take the energy with the first amplitudes, $-J/\mathcal D$. A pair $i<j$ stands for both orders, and
$x = (ia|jb)$ and $y = (ib|ja)$ enter together:

$$ -\mathcal D\,e = 2x(2x - y) + 2y(2y - x), \qquad 2\,(x^2+y^2) \ \le\ -\mathcal D\,e \ \le\ 6\,(x^2+y^2) . \label{eq:lmp2-gs-cost} $$

If a row of $J$ and its exchange partners are missing, with the norm $n$ together, the energy changes by at most
$6n^2/\mathcal D_{\min}$. If the partners are there, with the norm $n'$, the change is at most
$(4n^2 + 4nn')/\mathcal D_{\min}$.

> **Verified equation @eq:lmp2-gs-cost** · the share of two exchange partners
>
> In symbols: the two eigenvalues of the quadratic form are 2 and 6.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_gate_sketch_sympy.py`, check `cost` |
> | Negative control | the runner flips the sign of the exchange integral |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_direct/robust.rs::UNREAD` |
>
> <!-- verified: id=lmp2.gate-sketch.cost; script=scripts/lmp2_gate_sketch_sympy.py; claim=cost; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_direct/robust.rs::UNREAD; registry=local-mp2 -->

At $\varepsilon = 10^{-4}$ the cut is $\tau = 5\times10^{-6}$. For $10^{-7}$ Ha with a denominator of 2.6 Ha the
norm of a missed row has to be 42 times the cut. There are two ways to miss such a row:

- **By the row cut**, in a pair that is made: the chance is $1.1\times10^{-12}$ for each such row.
- **With its whole pair**, which is left out only if every estimate of its rows and of its columns is below $4\tau$.
  A row at $42\,\tau$ is 10.5 times that cut, and its own estimate is below it with the chance $7\times10^{-8}$. The
  columns have to be missed too.

A row that is made still needs its columns. For a row spread evenly over $c$ columns, each of them has the norm
$42\,\tau/\sqrt c$. If the row is the only large one in its pair, all column estimates come from the same row of
$G$ and are missed together. The chances are

| $c$ | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| the pair is left out | $5\times10^{-15}$ | $1\times10^{-12}$ | $2\times10^{-10}$ | $1\times10^{-8}$ |
| no column of the row is above $\tau$ | $1\times10^{-12}$ | $3\times10^{-10}$ | $7\times10^{-8}$ | $2\times10^{-5}$ |

The second case does not lose the row: where a pair has a large estimate but no column above $\tau$, every column is
made, and likewise every row. With 400 columns that case would be common (1.4%). If another row
of the pair has columns of its own, those of the first one can still be missed with the chance in the second line.
At 64 columns the elements are $5\,\tau$, half the size where the cutoff ends, and their own size gives them no
weight.

The first line of the table takes the estimate of the row and that of the column as independent, with the chance
$7\times10^{-8}$ each. An element $(a, a)$ on the diagonal that is the whole of its row and of its column has
the same row of $G$ in both estimates, and they are missed together: the pair is then left out with the chance
$7\times10^{-8}$, not $5\times10^{-15}$. For an element $(a, b)$ with $a \ne b$ the two rows of $G$ differ, and the first line holds.
What such a miss costs is a separate number: at most about $10^{-7}$ Ha for a row at $42\,\tau$, by the estimate above.

These are estimates and not bounds: they take $G$ as random although it is fixed, they use the
first amplitudes, and they leave out what a missing row changes in the weights of other elements.

Energy with the estimates minus that with every integral, n-alkanes, 6-31G with cc-pVDZ-RI, frozen
carbon cores, no pair gate, defaults otherwise (2026-12-27):

| Molecule | $\varepsilon$ | difference (Ha) |
|---|---|---|
| C$_8$H$_{18}$ | $10^{-4}$ | $2.6\times10^{-10}$ |
| C$_{16}$H$_{34}$ | $10^{-4}$ | $1.1\times10^{-9}$ |
| C$_{24}$H$_{50}$ | $10^{-4}$ | $-5\times10^{-12}$ |

## Turning it off {#lmp2-gate-sketch-exact}

`exact_gate = true` in `[local]`, or `exact_gate=True` in Python, makes every integral on the virtuals in reach. The tests compare
with it. The estimates are used only where the gate exists. With $\varepsilon = 0$, `switch_ratio = 1` or
`fock_screen = false` there is none, and every integral is made. The in-core path, local dRPA and local
LinLCCD make every integral too.
