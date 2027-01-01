# Significant pair lists {#pair-lists}

<!-- status: edit; registry: none -->

Exchange couples two charge clouds through the density matrix. The element
$K_{\mu\lambda}$ collects $(\mu\nu|\lambda\sigma)\,D_{\nu\sigma}$ over $\nu$
and $\sigma$. The integral is negligible unless $\chi_\mu$ sits near
$\chi_\nu$ and $\chi_\lambda$ near $\chi_\sigma$, and in a molecule with a
gap $D_{\nu\sigma}$ decays with the distance between $\nu$ and $\sigma$. So
for each $\mu$ only the $\lambda$ near it contribute, and the number of
quartets that matter grows linearly with the size of the molecule. LinK
builds exchange in time linear in system size by walking only shell pairs
that can matter.

Two lists supply those pairs: one from the geometry, built once, and one from
the density, rebuilt every SCF iteration. The plan: derive the condition each
list tests, then read how `LinkK` combines them with a per-quartet screen.

| Entry point | Location |
|---|---|
| Rust | `ferric-scf/src/pairs.rs::{SignificantPairs,DensityPairs,intersect_sorted}` |
| Consumer | `ferric-scf/src/link_k.rs::LinkK` |
| CSB ket lists of the direct build | `ferric-scf/src/quartet_scatter.rs::{CsbScreen,scatter_bra_pair}` |

## Geometry pairs {#pair-lists-geometry-pairs}

A quartet $(ij|kl)$ is computed only if $Q_{ij}Q_{kl}|D| \ge \tau$ for the
density element it multiplies, where $\tau$ is the threshold. To get a
condition on the pair $(i, j)$ alone, replace the other two factors by their
largest values, $Q_{kl} \le Q_{\max}$ and $|D| \le D_{\max}$. A pair can
contribute only if

$$ Q_{ij}\,Q_{\max}\,D_{\max} \ge \tau . $$

`ferric-scf/src/pairs.rs::SignificantPairs::build` keeps the pairs with

$$ Q_{ij}\, Q_{\max} > \tau, \qquad Q_{\max} = \max_{kl} Q_{kl} , $$

the density-free test of PySCF's `q_cond`. It is the necessary condition only
when $D_{\max} \le 1$, and section @sec:pair-lists-open-point-geometry-list
shows that this fails for every closed-shell molecule.

The pair factor is read back from the bound as
$Q_{ij} = \texttt{estimate}(i, j, i, j)^{1/2}$, so the list works with any
`Bound`. Here is the test, with the row loop elided and comments added:

```rust
let q = |i: usize, j: usize| bound.estimate(i, j, i, j).sqrt(); // Q_ij from (ij|ij)
let q_max = (0..nshells)
    .flat_map(|i| (0..nshells).map(move |j| (i, j)))
    .map(|(i, j)| q(i, j))
    .fold(0.0f64, f64::max);                                     // Q_max over all pairs
// ... for each i, for each j in 0..nshells ...
if q(i, j) * q_max > threshold {                                 // Q_ij Q_max > tau
    row.push(j);
}
```

Each row is sorted ascending because $j$ runs in order.

## Density pairs {#pair-lists-density-pairs}

A density block $D_{j\sigma}$ enters exchange only through quartets
$(ij|\sigma l)$, each bounded by $Q_{ij}Q_{\sigma l}|D_{j\sigma}|$. The bra
pair contains $j$ and the ket pair contains $\sigma$. With
$q_{\max}(x) = \max_y Q_{xy}$, the largest factor of any pair containing
$x$, we have $Q_{ij} \le q_{\max}(j)$ and $Q_{\sigma l} \le q_{\max}(\sigma)$.
A block can contribute only if

$$ \max|D_{j\sigma}|\; q_{\max}(j)\; q_{\max}(\sigma) > \tau , $$

where the maximum runs over the elements of the shell block. It is the
tightest necessary condition at pair granularity
(`ferric-scf/src/pairs.rs::DensityPairs::build`):

```rust
if dmax * qmax[j] * qmax[sigma] > threshold {  // max|D_{j sigma}| q_max(j) q_max(sigma) > tau
    row.push(sigma);
}
```

It prunes little. $q_{\max}(x)$ is the shell's own factor $Q_{xx}$ (12 of 12
shells on water and 54 of 54 on butane, def2-SVP, from PySCF diagonals
checked for this section), which lies between 0.60 and 2.19. The product
$q_{\max}(j)q_{\max}(\sigma)$ is therefore of order one for every pair, and
the test asks only whether the density block is above about $\tau$. Tightening the list does not help, because the
bound is attained. Let $i^*$ and $l^*$ be the partners that realize
$q_{\max}(j)$ and $q_{\max}(\sigma)$. The quartet $(i^*j|\sigma l^*)$ has
exactly the Schwarz estimate $q_{\max}(j)\,q_{\max}(\sigma)\max|D_{j\sigma}|$,
so any smaller pair-level test would drop it while its estimate is above
$\tau$. The locality is recovered per
quartet, where `ferric-scf/src/link_k.rs::LinkK`'s `build` screens on the
density blocks of the four shells in hand (`DensityScreen::FourPairK`). The
list bounds the ket loop; the quartet screen bounds the work.

Both lists are sorted ascending. `pairs.rs` also provides `intersect_sorted`,
a linear merge intersection of two sorted slices. The ket loop of `LinkK`
merges the density lists inline (below) and does not call it.

## How LinK uses the lists {#pair-lists-link-uses-lists}

| Step | List | Bound |
|---|---|---|
| 1 | bra pairs $(i, j)$, $j \le i$, from `SignificantPairs` | $Q_{ij}Q_{\max} > \tau$ |
| 2 | ket shells $k$: the union of the density partners of $i$ and of $j$ from `DensityPairs` | $\max\vert D_{xk}\vert\, q_{\max}(x)\, q_{\max}(k) > \tau$ for $x = i$ or $j$ |
| 3 | ket partners $l$ of $k$ from `SignificantPairs` | $Q_{kl}Q_{\max} > \tau$ |
| 4 | each quartet | Schwarz (or the `Bound` in use) times the four-pair density key, $\ge \tau$ |

Why a union in step 2? A quartet $(ij|kl)$ feeds $K$ through the four
exchange blocks $D_{ik}$, $D_{il}$, $D_{jk}$ and $D_{jl}$ (the 8-fold
permutational images of $K_{\mu\lambda} \mathrel{+}= (\mu\nu|\lambda\sigma)D_{\nu\sigma}$).
A ket shell $k$ is needed whenever $D_{ik}$ or $D_{jk}$ is significant, and
both orderings of the ket pair are visited, which covers $D_{il}$ and $D_{jl}$.
The four-pair density key of step 4 is the largest of the shell-blocked
$\max|D|$ over those four blocks.

Here is the inner loop of `LinkK`'s `build`, with the merge walk, the
canonical-ordering and deduplication checks and the scatter elided:

```rust
let dp_ish = dp.partners(ish);                   // density partners of i
let dp_jsh = dp.partners(jsh);                   // density partners of j
// ... sorted-merge walk: each ksh in dp_ish ∪ dp_jsh, once ...
for &lsh in self.sp.partners(ksh) {              // geometry partners of k
    // ... order to (cs1 cs2|cs3 cs4); skip unless this (ish, jsh) owns it ...
    if self.bound.estimate(cs1, cs2, cs3, cs4)   // Q_12 Q_34 (or CSB, QQR)
        * screen.dmax(cs1, cs2, cs3, cs4)        // max(d13, d14, d23, d24)
        < thresh
    {
        continue;
    }
    if let Some(q) = engine.compute_quartet(self.prep, cs1, cs2, cs3, cs4) {
        // ... k_local[(mu, la)] += d[(nu, sg)] * v, and the permutational images ...
    }
}
```

Three points about it:

- **The work unit is a bra pair.** The significant $(i, j)$ pairs with
  $j \le i$ are the parallel tasks, so each task carries the $k, l$ loops for
  one bra pair.
- **Each quartet has one owner.** After ordering to $(cs_1 cs_2|cs_3 cs_4)$,
  only the task whose bra pair is $(cs_1, cs_2)$ computes it, and a bit set
  over $(cs_3, cs_4)$ removes repeats within the task.
- **The key uses four pairings, not six.** A builder that also forms J from
  the same integral needs $D_{12}$ and $D_{34}$ in its key. LinK builds K
  only, so it can screen on the four exchange blocks and skip more.

The lists use the same threshold as the per-quartet screen. A pair a list
drops is then one no surviving quartet could need, so the lists change the
cost and not the result. At threshold $0$ every pair with a positive bound is
kept, which is the trivial limit
(`crates/ferric-scf/tests/screening_exactness.rs`).

## Ket lists for the CSB direct build {#pair-lists-csb-ket-lists}

The direct J/K builders (section @sec:direct-and-incremental) have no
density lists. For each surviving bra pair $(s_1, s_2)$ the scatter,
`ferric-scf/src/quartet_scatter.rs::scatter_bra_pair`, visits every
canonical ket $(s_3, s_4)$ with $s_3 \le s_1$ and applies the per-quartet
test to each. Under `screening = "csb"` and an erfc kernel the quartets that
pass grow linearly with the molecule, but the candidates checked grow as
$O(N)$ bra pairs times $O(n_{\rm sh}^2)$ kets, $O(N^3)$ in all. On def2-SVP
alkanes at $\mathrm{erfc}(0.3)$ the checks, not the integrals, became the
cost: the J+K build took 4.30 times LinK's $K$ time at C64 (PR #796).

`ferric-scf/src/quartet_scatter.rs::CsbScreen` removes the candidates that
cannot pass. It is built once per build from the same $Q$, $M$, density
table $d$ and threshold $\tau$ that the scatter receives. Write
$Q_{\max}$, $M_{\max}$ and $D$ for the largest entries of $Q$, $M$ and the
density table. Two lists:

$$ \mathrm{pairs}(b) = \{\, c \le b : Q_{\max}\,Q_{bc}\,D \ge \tau \,\}, \qquad W(a, b) = \max_{c \in \mathrm{pairs}(b)} M_{ac} . $$

For each bra pair, a third shell $s_3$ is skipped outright unless

$$ M_{s_1s_3}\,W(s_2, s_3)\,D \ge \tau \quad\text{and}\quad W(s_1, s_3)\,M_{s_2s_3}\,D \ge \tau , $$

and otherwise only $s_4 \in \mathrm{pairs}(s_3)$ with $s_4 \le s_{4,\max}$ is
visited, in ascending order. The per-quartet test, the CSB minimum times the
density key, is unchanged and still decides.

### Why the lists drop nothing the test keeps

The test keeps a quartet when $\min(Q_{12}Q_{34}, M_{13}M_{24},
M_{14}M_{23})\cdot d_{\max} \ge \tau$, where $d_{\max} \le D$. A kept quartet
satisfies all three products against $\tau$, so:

1. From the $QQ$ term and $Q_{12} \le Q_{\max}$:
   $Q_{\max}Q_{34}D \ge Q_{12}Q_{34}d_{\max} \ge \tau$. So $s_4 \in
   \mathrm{pairs}(s_3)$.
2. Since $s_4 \in \mathrm{pairs}(s_3)$, $M_{24} \le W(s_2, s_3)$ and
   $M_{14} \le W(s_1, s_3)$ by the definition of $W$. From the two $MM$ terms:
   $M_{13}W(s_2, s_3)D \ge M_{13}M_{24}d_{\max} \ge \tau$ and
   $W(s_1, s_3)M_{23}D \ge M_{14}M_{23}d_{\max} \ge \tau$.

Both conditions are necessary, so the lists only skip candidates the test
would skip. The code makes the same argument in floating point. Every
operand is non-negative and IEEE rounding is monotone, so
$a \le a'$ and $b \le b'$ give $\mathrm{fl}(ab) \le \mathrm{fl}(a'b')$; each
inequality above holds with every product rounded as the code rounds it
(`fl(fl(Qmax·Q[s3,c])·D) >= thresh` and so on, in the type documentation of
`CsbScreen`).

That argument needs guards, and `CsbScreen::new` checks them first: every
entry of $Q$, $M$ and the density table finite and $\ge 0$;
$\mathrm{fl}(\mathrm{fl}(Q_{\max}^2)D)$ and $\mathrm{fl}(\mathrm{fl}(M_{\max}^2)D)$
finite; and $\tau > 0$. If any guard fails there are no lists, and the walk
is the full one.

### Why a test on one $M$ entry cannot prune

Under erfc, $M_{ac} = |(aa|cc)|^{1/2}$ of two distant shells should be tiny.
libint2 forms the erfc integral as Coulomb minus erf, and the cancellation
leaves $(aa|cc)$ at the $10^{-18}$ roundoff level, so the computed $M$ sits
near $10^{-9}$ (C12H26 / STO-3G, $\mathrm{erfc}(1.0)$, in `CsbScreen`'s
documentation). A test of one entry times $M_{\max} \approx 1$ then keeps
every shell at $\tau = 10^{-10}$. What prunes is the product of two small
entries, a ket pair with both shells far from the bra, and Schwarz removes
the ket pairs that straddle (one shell near, one far), since $Q_{34}$ decays
with the overlap of $s_3$ and $s_4$. The lists use both, as the test does.

### The code

The $s_3$ test and the $s_4$ list of one bra pair,
`ferric-scf/src/quartet_scatter.rs::BraKets::s4s`:

<!-- excerpt: ferric-scf/src/quartet_scatter.rs::BraKets::s4s -->
```rust
let (d, t) = (self.lists.d_max, self.thresh);
let near = (self.m1[s3] * self.w2[s3]) * d >= t && (self.w1[s3] * self.m2[s3]) * d >= t; // condition 2
if !near {
    return KetShells(Some(&[]));                                    // skip this s3
}
let k = self.lists;
let all = &k.pairs[k.start[s3]..k.start[s3 + 1]];                   // pairs(s3), ascending
KetShells(Some(&all[..all.partition_point(|&c| c <= s4max)]))      // s4 <= s4max
```

Points about it:

- **The order is the canonical one.** The kept $(s_3, s_4)$ come in the same
  ascending order as the full loop, and nothing before the per-quartet test
  has an effect. So the quartets computed, their order, and J and K are bit
  for bit those of the full walk.
- **Without an $M$ table nothing changes.** Plain Schwarz (no `CsbScreen`)
  takes the canonical loop: position $i$ is shell $i$. CSAM is not touched.
- **Cost of the lists.** `pairs` is built once per build; $W$ is an
  $n_{\rm sh}\times n_{\rm sh}$ table, as large as $M$. The $s_3$ test is two
  products per shell, $O(n_{\rm sh})$ per bra pair, and the candidates left
  are the ket pairs near the bra, bounded per bra pair as the molecule grows.
- **Callers.** Every builder that passes an $M$ table: `DirectJK` (closed and
  open shell), `DirectJ`, `DirectK`, and in `rhf/pooled_jk.rs` `build_jk_with_pool`,
  the response walk, the multi-density walk and the serial test oracle. LinK
  has its own loop (section @sec:pair-lists-link-uses-lists).
- **A screen built for other inputs is refused.** In debug builds the
  scatter checks that the `CsbScreen` was built for its own $Q$ table,
  density table and threshold.

### Measured

From PR #796: alkanes, def2-SVP, $\mathrm{erfc}(0.3)$, projected STO-3G
density, two threads, `AoIntegrals.jk(..., screening="csb")`. The before and
after columns are back-to-back runs on a shared machine.

| | candidates before | candidates after | survivors |
|---|---|---|---|
| C32 | 2.91e9 | 6.56e8 | 76,287,951 |
| C64 | 4.50e10 | 2.81e9 | 167,768,049 |

| | J+K before | J+K after | LinK K | J+K / LinK |
|---|---|---|---|---|
| C32 (778 functions) | 43.1 s | 32.0 s | 27–29 s | 1.51 → 1.19 |
| C48 (1162) | 122.1 s | 58.4 s | 46 s | 2.63 → 1.26 |
| C64 (1546) | 288.9 s | 82.9 s | 67–71 s | 4.30 → 1.17 |

The survivors are identical before and after. The fused short-range J+K now
costs about 1.2 times LinK's K alone at every size.

## The J-only direct build {#pair-lists-j-only}

`AoIntegrals.j(D, operator, omega, thresh, hermi=, screening=)` builds the
Coulomb matrix alone, for a caller that holds exchange frozen (for example an
ACE-compressed short-range $K$) and rebuilds only $J$ each iteration. It is
`DirectJ` (the SCF's J builder beside RI-K, LinK or COSX) behind
`DirectJ::with_j_pair_screen`, with no exchange digest and no exchange
accumulators. `j` and not a `want=("j",)` argument on `jk`: `jk` returns a
pair and takes `screening` for a single symmetric density only, while `j`
returns one array and takes every screening kind for stacks and `hermi`.

**The screen.** In a quartet $(s_1 s_2 | s_3 s_4)$ the Coulomb contraction
reads $D_{s_3 s_4}$ (into $J_{s_1 s_2}$) and $D_{s_1 s_2}$ (into
$J_{s_3 s_4}$), and nothing else. The fused J+K sweep screens by
$\max(d_{12}, d_{34}, d_{13}, d_{14}, d_{23}, d_{24})$ because it digests
both; the J-only key (`DensityScreen::JPair`) is $\max(d_{12}, d_{34})$. The
quartet is skipped when $B \cdot \max(d_{12}, d_{34}) < \tau$, with $B$ the
Schwarz product $Q_{12}Q_{34}$ or, for `screening="csb"`, the smallest of it
and the CSB products (section @sec:pair-lists-csb-ket-lists). The CSB ket
lists are unchanged: they assume only that the density factor is at most the
largest table entry. A `debug_assert` refuses the key beside any
K-accumulating mode, as `FourPairK` is refused beside any J-accumulating one.

**Error limit.** The screen bounds each skipped quartet's ERI-times-density
product below $\tau$, rigorously for `screening="schwarz"` and `"csb"`; with
`"csam"` the bound is a non-rigorous estimate. It does not bound a $J$
element's accumulated error: that sums such products over the skipped quartets
touching the element, times the shell-block size and the symmetry multiplicity
of the scatter, a worst case that grows with the number of skipped quartets.
The tests pin the measured error at $10^{-10}$ against `jk`'s $J$ and the dense
contraction at $\tau = 10^{-12}$. The 8-fold symmetry is the combined builder's:
each unique quartet is computed once, scattered to the eight index orders of
$J$. A SIGINT during the walk raises ("Interrupted by user") instead of
returning the partial matrix.

**Cost.** One integral pass per density (a stack is that many passes, one set
of screening tables and engines reused), against one pass for `jk`'s stack.

### Measured

`AoIntegrals.j` against `jk` (J discarded), same density, `thresh=1e-12`,
`screening="csb"`, def2-SVP alkanes, two threads, on a shared box whose load
average was 8 on 4 cores. Density: STO-3G RHF projected to def2-SVP and
Löwdin-orthonormalised. Wall times are contended and noisy (the C64 erfc run
reads 82 s against 77 s for `jk`); the table gives process CPU time, the
steadier figure.

| | $n_{\rm ao}$ | operator | CPU `j` | CPU `jk` | `j`/`jk` | max\|J - J$_{\rm jk}$\| |
|---|---|---|---|---|---|---|
| C8 | 202 | erfc 0.3 | 3.9 s | 4.4 s | 0.89 | 7.4e-11 |
| C32 | 778 | erfc 0.3 | 38.1 s | 47.7 s | 0.80 | 7.2e-11 |
| C64 | 1546 | erfc 0.3 | 86.1 s | 118.2 s | 0.73 | 7.2e-11 |
| C8 | 202 | coulomb | 3.3 s | 3.8 s | 0.87 | 1.6e-10 |
| C32 | 778 | coulomb | 74.2 s | 86.5 s | 0.86 | 1.7e-10 |
| C64 | 1546 | coulomb | 290.1 s | 393.5 s | 0.74 | 1.7e-10 |

Growth of CPU time with $n_{\rm ao}$ (C32 to C64): erfc 1.19 for `j`, 1.32
for `jk`; coulomb 1.99 for `j`, 2.21 for `jk` (C8 to C64: 1.52 and 1.62; 2.20
and 2.28; C8 is mostly fixed set-up).

The J-only build is 20 to 27 % cheaper at C32 to C64, not several times
cheaper. It computes the same shell quartets as `jk` to within the density
key's difference, and the integral evaluation, not the exchange digestion,
dominates a quartet's cost; what `j` removes is the exchange digest and
its accumulators.

## An open point in the geometry list {#pair-lists-open-point-geometry-list}

The geometry list drops the density factor, which is the necessary condition
only when every density element satisfies $|D| \le 1$
(section @sec:pair-lists-geometry-pairs). With the closed-shell density
$D = 2CC^{\mathsf T}$ that fails in every molecule: $\max|D| = 2.14$ on water
and $2.08$ on butane (def2-SVP, PySCF, on the core $s$ functions). So the
list is stricter than the necessary condition by a factor of about 2 in
every run: a pair with $\tau/D_{\max} < Q_{ij}Q_{\max} \le \tau$ is dropped
although a quartet through it can pass the per-quartet screen. The effect on
$K$ has not been measured: no committed test compares LinK with and without
the factor $D_{\max}$ in this test. The LinK anchors below, including the
threshold sweep on alkane_8, pass on the systems they run.

Two callers of `LinkK` close the gap themselves, and the SCF's own
`k_builder = "link"` does not. Python's `AoIntegrals.link_k` and the exact
short-range exchange of a range-separated SCF
(`ferric-scf/src/fock_assembly.rs::exact_sr_k`) build $s\,K[D/s]$ at
threshold $\tau/s$ with $s = \max(1, \max|D|)$. The per-quartet test is the
same as on $D$ at $\tau$, and the list on $D/s$ is a necessary condition,
since $\max|D/s| \le 1$ (section @sec:hybrids-exact-sr-exchange). A density
with $\max|D| \le 1$ is built as given. The test
`test_link_k_pair_list_sees_the_density_scale` in
`crates/ferric-python/tests/test_ao_integrals.py` uses one helium $s$ shell
with $D = [[2]]$ and a threshold between $e = (ss|ss)$ and $2e$: without the
scaling the only pair fails $e > \tau$ and $K = 0$; with it $K = 2e$.

## Numerical anchors {#pair-lists-numerical-anchors}

| What | Test | Bar |
|---|---|---|
| LinK SCF energy against direct | `crates/ferric-scf/tests/link_scf_anchor.rs` | per test |
| LinK K at a threshold sweep against the dense K (alkane_8, Schwarz and QQR) | `crates/ferric-scf/tests/screening_exactness.rs` | per test |
| the screen is reachable: some quartets are skipped | `crates/ferric-scf/tests/link_screen_reachability.rs` | per test |
| `intersect_sorted` | unit tests in `crates/ferric-scf/src/pairs.rs` | exact |
| CSB ket lists: J and K equal bit for bit with and without the lists, survivor and computed counts equal, candidates down by more than a third (C12H26 / STO-3G, $\mathrm{erfc}(1.0)$, J+K and K only; measured 1,325,900 to 749,666) | `crates/ferric-scf/src/quartet_scatter.rs` unit test `csb_ket_lists_are_bit_identical_and_prune` | `to_bits()` equal |
| J-only build equals an unscreened build, for coulomb, erf and erfc, Schwarz and CSB (far water dimer, def2-SVP) | `crates/ferric-scf/tests/direct_j_pair_screen.rs` | 1e-10 |
| the J-only key computes no more quartets than the six-pairing key, strictly fewer on an inter-monomer density | same file, `j_pair_screen_drops_quartets_kept_only_by_exchange_blocks` | per test |
| `AoIntegrals.j` equals `jk`'s J and the dense contraction (operators, screenings, stacks, `hermi`, far dimer) | `crates/ferric-python/tests/test_j_only.py` | 1e-10 |
| CSB ket-list guards: a non-finite or negative table, or $\tau \le 0$, gives no lists | same file, `csb_ket_lists_need_finite_nonnegative_tables` | per test |

## Sources

- C. Ochsenfeld, C. A. White and M. Head-Gordon, *J. Chem. Phys.* **109**,
  1663 (1998).
