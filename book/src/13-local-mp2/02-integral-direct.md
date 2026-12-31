# The integral-direct path {#integral-direct}

<!-- status: ready; registry: local-mp2 -->

The method of section @sec:amplitude-lmp2 builds the global three-index tensor, of shape
$(N_{\mathrm{aux}}, n_on_v)$, before it truncates anything. That tensor is
$O(N^3)$ in memory, whitening it is $O(N^4)$, and the Gram product that
turns it into pair integrals, $J_{ij} = \tilde B_i^{\mathsf T}\tilde B_j$
for every pair, is $O(N^5)$ in time. Dropping amplitudes afterwards cannot reduce a cost that has already
been paid. Yet a charge distribution $\phi_i\phi_a$ from a localized pair
lives near $i$ and $a$, and only auxiliary functions nearby can describe
it. The integral-direct path uses this. It evaluates only the three-index
integrals that the retained pairs need, half-transforms them into one small
strip per occupied orbital, and fits each occupied orbital in a local auxiliary basis.
The solve and the energy are the unchanged ragged machinery of section
@sec:amplitude-lmp2.

The section derives the local fit (@sec:integral-direct-domain-local-fit), walks through the stages and
the truncation each locality map makes (@sec:integral-direct-algorithm-each-map-truncates), and then states the
exactness anchor, the cost of the stages and what is measured.

The fit identities are machine-checked below. The locality maps are
definitions, not equations, and the trivial-limit tests check them.

| Symbol | Meaning | Code name |
|---|---|---|
| $D_i$ | auxiliary fit domain of occupied $i$: aux shells closer to its Boys centroid than the outer end of the window that starts at `aux_radius` | `fit_dom` |
| $V_i$ | virtual domain of $i$: virtuals within `virt_radius` of its centroid | `virt_dom` |
| $\tilde D_i,\ \tilde V_i$ | unions over $i$'s surviving partners | strip rows and columns |
| $C_{ij} = V_i\cup V_j$ | candidate virtuals of a pair | `pair_cands` |
| $A_i$ | strip of occupied $i$: the raw $(P\vert ia)$ for $P\in\tilde D_i$, $a\in\tilde V_i$ | `Strip` |
| $c_i$, $R_i$ | the coefficients and the residual of the local fit of $i$ (section @sec:lmp2-robust-local-fit) | `FitFrame` |

| Entry point | Location |
|---|---|
| Rust | `ferric-mp2/src/lmp2_direct.rs::amplitude_lmp2_direct`, `ferric-mp2/src/lmp2_direct.rs::assemble_ragged_direct_local` |
| CLI | `[local] scheme = "amplitude-threshold"`, `eps`, `integral_direct = true`, with `aux_radius`, `virt_radius`, `ao_tail`, `schwarz_skip`, `eri3_pass`, `batch_merge`, `gate_cal`, `virt_schwarz_kappa`, `pair_skip`, `fock_screen` (`examples/alkane8-rimp2-local-direct.toml`) |
| Python | `run_rimp2(..., local="amplitude-threshold", eps=..., integral_direct=True)` |

## The domain-local fit {#integral-direct-domain-local-fit}

Density fitting (section @sec:closed-shell-ri-mp2) expands $\phi_i\phi_a$ in the auxiliary
functions. The best coefficients in the metric of the operator are
$c = V^{-1}A$, where $A_{P,a} = (P\vert ia)$ and $V_{PQ} = (P\vert Q)$. With all
functions, the integrals of a pair are a product of two whitened strips:

$$ J_{ia,jb} = \sum_{PQ} (P\vert ia)\,[V^{-1}]_{PQ}\,(Q\vert jb) = (W_i^{\mathsf T}W_j)_{ab}, \qquad V = LL^{\mathsf T},\quad W_k = L^{-1}A_k . \label{eq:lmp2-domain-fit} $$

The right-hand form follows in one line: $V^{-1} = L^{-\mathsf T}L^{-1}$, and each
$L^{-1}$ goes with its strip. This path never builds these global strips. It fits each
occupied orbital in the functions near it.

> **Verified equation @eq:lmp2-domain-fit** · the whitened Gram product and the robust form
>
> With $V = LL^{\mathsf T}$ for a generic lower-triangular $3\times3$ factor,
> $W_i^{\mathsf T}W_j = A_i^{\mathsf T}V^{-1}A_j$ in symbols (claim L1), and
> the robust form $A_i^{\mathsf T}c_j + c_i^{\mathsf T}A_j - c_i^{\mathsf T}Vc_j$ with $c = V^{-1}A$ equals
> the Gram form (claim L2), so Dunlap's correction cancels where both orbitals are
> fitted in the same functions.
>
> | | |
> |---|---|
> | Proof | `scripts/local_mp2_fit_pno_sympy.py`, claims L1 and L2 |
> | Negative control | the runner replaces $W_i^{\mathsf T}W_j$ by $W_i^{\mathsf T}W_i$ (claim L1 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_amplitude.rs::whiten_b` (in core) |
> | Code test | `trivial_limit_matches_global_domain_fit_and_canonical` in `crates/ferric-mp2/tests/lmp2_direct.rs` |
>
> <!-- verified: id=lmp2.domain-fit; script=scripts/local_mp2_fit_pno_sympy.py; claim=L1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_amplitude.rs::whiten_b; rust_test=ferric-mp2/tests/lmp2_direct.rs::trivial_limit_matches_global_domain_fit_and_canonical -->

**One fit for each occupied orbital.** Orbital $i$ has the functions of all shells
closer to its centre than $r_2 = 1.3\,r_1$, where $r_1$ is `aux_radius`. Between $r_1$ and
$r_2$ a penalty on the coefficients grows without bound, so a function that crosses
$r_2$ has already left the fit and the energy has no step. The integrals of a pair are
Dunlap's robust form of the two fits. Section @sec:lmp2-robust-local-fit derives the
equations, their error and their limits. The result is one product on the functions of
both domains:

$$ J_{ij} = \sum_{P\in D_i} c_{P,i}^{\mathsf T}\,\big(A_j + \Phi_i c_j\big)_P + \sum_{P\in D_j\setminus D_i} R_{P,i}^{\mathsf T}\,c_{P,j} . $$

The fit of an orbital does not depend on its partner. One solve per orbital serves all
its pairs as long as the fits stay in memory or on disk; where neither holds them they are
solved again (**In less memory**, below). The integrals of a pair do not depend on which other
pairs there are.

**What the restriction does to the values.** A fit in fewer functions
describes each density less completely. For a diagonal element of a sharp domain $D$ this has a
sign. Write $\bar D$ for the auxiliary functions outside $D$, $S$ for the
Schur complement $V_{\bar D\bar D} - V_{\bar DD}V_{DD}^{-1}V_{D\bar D}$ and
$y = A_{\bar D} - V_{\bar DD}V_{DD}^{-1}A_D$. Block elimination of $V$ gives

$$ A^{\mathsf T}V^{-1}A - A_D^{\mathsf T}V_{DD}^{-1}A_D = y^{\mathsf T}S^{-1}y \ \ge\ 0 , \label{eq:lmp2-aux-restriction} $$

because $S$ is positive definite. So each fitted $(ia\vert ia)$ can only
fall when the domain shrinks. The same holds for the fit with the penalty: its
error lies between zero and that of the sharp fit in the functions within $r_1$
(@eq:lmp2-rlf-own). Off-diagonal elements have no such sign, and
neither has the energy error. The fit radius changes $J$ values, so the
one-sided argument of @sec:amplitude-lmp2-amplitude-equations-energy does not cover it.

> **Verified equation @eq:lmp2-aux-restriction** · restricting the fit domain lowers each fitted diagonal
>
> The block-elimination identity in symbols for a generic symmetric
> $3\times3$ metric with a two-function domain, and numerically on a $4+3$
> block with two densities, where the left side is also positive
> semidefinite (claim L6).
>
> | | |
> |---|---|
> | Proof | `scripts/local_mp2_fit_pno_sympy.py`, claim L6 |
> | Negative control | the runner drops $V_{\bar DD}V_{DD}^{-1}A_D$ from $y$ (claim L6 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_direct/robust.rs::schwarz_screen` (the fitted diagonal in one domain) |
>
> <!-- verified: id=lmp2.aux-restriction; script=scripts/local_mp2_fit_pno_sympy.py; claim=L6; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_direct/robust.rs::schwarz_screen; registry=local-mp2 -->

**The code.** `ferric-mp2/src/robust_fit.rs::FitStore` holds the coefficients of every
orbital on its domain and its residual on the shells that its later partners have
beside. `ferric-mp2/src/robust_fit.rs::partner_integrals` forms the product for one
orbital and up to eight partners. `ferric-mp2/src/lmp2_direct/robust.rs::pair_slots`
runs the stage: the fits, the bounds of section @sec:integral-direct-pair-skip, the
occupied gate, then the blocks of all pairs.

**The occupied gate** of the smooth cutoff (section @sec:lmp2-smooth-cutoff-occupied)
needs the integrals of all pairs of an orbital at once, coupled by the occupied Fock
matrix. By default only the rows and columns with an estimated norm that matters are made (section
@sec:lmp2-gate-sketch), once and before the gate, which then reads them in tiles: the pairs with
integrals on two blocks of virtuals. They stay in memory, go to scratch disk, or are made again for
every tile and pair, as the budget allows. With `exact_gate = true` every integral on the virtuals
in reach is made, tile by tile. Tiles that fit in the
budget are then kept for the pairs, and the others are made a second time. A pair that the
distance gate dropped counts as zero there, and so does an integral with a virtual that is out of reach
of both orbitals. The blocks of virtuals follow from the shapes and
the budget. The strips and the fits count there with their bytes wherever they are, so
the storage does not change the blocks.

**In less memory.** Three things can leave memory. Where they are does not change a bit of
the integrals; building the strips in parts changes them by rounding:

- *The strips.* If all of them fit in the budget, one pass over the integrals builds
  them. If not, they are built in parts of at most half the budget, and each part goes to scratch
  disk. This changes the energy by rounding, since the slabs of the integrals are cut
  differently. The run prints it, and the results have `n_strip_passes` and `strips_on_disk`.
- *The fits.* They are kept in memory or on disk. If neither takes them, the integrals of the
  pairs, which the default gate makes first in any case, are made first and kept in their place: the fits of as many occupied orbitals $i$ as the
  budget holds stay, those of the later orbitals $j$ go past them one at a time, and
  $J_{ij}$, $j\ge i$, is made with the products of the tiles. Then the strips of these $i$ go. A
  fit is made once for every such block of orbitals up to its own
  (`ferric-mp2/src/lmp2_direct/pair_rows.rs`). If the budget does not hold the integrals
  either, each fit is made again whenever a pair or a tile reads it, which takes many times as
  long. The results have `fits_kept`, `fit_bytes` and `n_fit_solves`, and the run warns if a fit
  is made more than once.
- *The tiles*, as above.

Under `storage = "memory"`, or if the scratch disk has no room or fails, the strips, or the
integrals in their place where those are not larger, stay in memory over the budget, with a
warning in the output and in the certificate.
In an MPI run the ranks may differ. If one goes over its budget, the first rank of
each node prints it with that rank's figures, and the record of every rank has it.
`strips_on_disk` is true if any rank had strips on disk.

## The algorithm and what each map truncates {#integral-direct-algorithm-each-map-truncates}

| Stage | Work | Function |
|---|---|---|
| 1 | the pair gate of section @sec:amplitude-lmp2-algorithm (on by default, `gate_cal = 40`), giving surviving pairs and per-occupied partner lists | `ferric-mp2/src/lmp2_amplitude.rs::pair_gate_keep` |
| 2 | the maps: $D_i$, $V_i$ and each orbital's AO-shell support (`ao_tail`, on the norm of the coefficients per atom) | `ferric-mp2/src/lmp2_direct.rs::build_locality_maps` |
| 3 | occupieds grouped by nearest atom to their Boys centroid; per batch, evaluate only the $(\mu\nu\vert P)$ shell triples needed and half-transform into per-occupied strips $A_i$ over $\tilde D_i\times\tilde V_i$ | `ferric-mp2/src/lmp2_direct.rs::collect_strips`, `ferric-mp2/src/lmp2_direct.rs::eval_batch` |
| 4 | the metric, only for $(P\vert Q)$ shell pairs of a strip row and a function of the same orbital's fit domain. The fit and its residual read no other element | `ferric-mp2/src/lmp2_direct.rs::strips_and_metric` |
| 5 | one fit per occupied, the occupied gate from tiles, then per pair $J_{ij}$, the Eq-8 mask and the Fock-propagated screen, the `PairBlock` | `ferric-mp2/src/lmp2_direct/robust.rs::pair_slots` |
| 6 | PCG, tolerance policy and Hylleraas energy, unchanged | section @sec:amplitude-lmp2 |

**Strips.** The integrals of a pair $(i,j)$ and the residuals of its fits read rows
$D_i\cup D_j$ and columns $V_i\cup V_j$ from the two strips $A_i$ and $A_j$. So a strip must cover
the union over all of an orbital's partners, $\tilde D_i\times\tilde V_i$,
and then one strip serves every pair that $i$ belongs to. The strips are
raw: they hold the same values as the global tensor, only for
the rows and columns that survive.

**Two kinds of map.** As in @sec:amplitude-lmp2-options-change-equation, a map either removes amplitudes and
leaves every kept $J$ value alone, or it changes the $J$ values.

- *Pattern maps* can only raise the energy relative to the same run without
  them, up to the solver error of @sec:amplitude-lmp2-accurate-solve, because $E_H$ is then minimized
  over fewer amplitudes on a swap-closed pattern.
  - The pair gate (`gate_cal`), as in section @sec:amplitude-lmp2-algorithm.
  - The virtual domains (`virt_radius`). The candidate set
    $C_{ij} = V_i\cup V_j$ restricts rows and columns of pair $(i,j)$ alike,
    so the pattern stays swap-closed, and selecting columns of the two
    fits leaves each kept product unchanged.
  - The candidate screen (`virt_schwarz_kappa` $=\kappa$). With $\varepsilon > 0$
    it removes $a$ from $C_{ij}$ unless $q_{ia}q^{\max}_j \ge \kappa\varepsilon$
    or $q_{ja}q^{\max}_i \ge \kappa\varepsilon$, where
    $q_{ia} = \sqrt{A_{ia}^{\mathsf T}V_{D_iD_i}^{-1}A_{ia}}$ is the fitted
    diagonal in $i$'s own domain. On a global Gram fit it is the exact
    Cauchy–Schwarz screen of @sec:amplitude-lmp2-algorithm for $\kappa \le 1$. On the domain-local fit
    it is not a proven bound. It was measured escape-free at
    $\kappa \le 1$, both operators, on C8 only (provisional). A
    $\kappa$ above 1 drops elements that would pass the Eq-8 test. It
    bounds the bare integrals only, so it is refused with the Fock screen on
    (section @sec:amplitude-lmp2-fock-screen-candidates); set
    `fock_screen = false` to use it.
- *Value maps* change the integrals, and their energy error has no proven
  sign.
  - The auxiliary domains (`aux_radius`), @sec:integral-direct-domain-local-fit.
  - The AO support (`ao_tail`). The part of an orbital on one atom fades out
    as the norm of its coefficients there falls from the threshold to a
    third of it (section @sec:lmp2-smooth-cutoff-maps). The half transform
    uses the reduced coefficients, alike in both strips of a pair. The Fock
    blocks are untouched. With `switch_ratio = 1` a shell is read if its
    largest $\lvert C\rvert$ is at least the threshold, and left out if not.
  - The triple cut (`schwarz_skip`). By default it is a smooth cutoff on the
    bound of (@eq:smooth-cutoff-skip): a triple whose bound is between half
    the threshold and the threshold enters with a weight. With
    `switch_ratio = 1` a batch triple is skipped when
    $\sqrt{\max(P\vert P)}\,Q(\mu\nu)\,w(\mu\nu)$ falls below the
    threshold, with $Q(\mu\nu) = \sqrt{(\mu\nu\vert\mu\nu)}$, both
    factors from the run's operator, and
    $w(\mu\nu) = \max\bigl(1,\ c^{o}_{\mu} c^{v}_{\nu} + c^{o}_{\nu} c^{v}_{\mu}\bigr)$,
    where $c^{o}$ and $c^{v}$ are the largest $\lvert C\rvert$ on the shell
    over the active occupieds and over the virtuals. A stored triple enters
    $(P\vert ia)$ as $(C_{\mu i}C_{\nu a} + C_{\nu i}C_{\mu a})(P\vert\mu\nu)$,
    so the cut bounds each skipped function triple's contribution to
    every transformed entry, not only the raw integral. The bound is per
    function pair: a skipped shell block adds up to $n_\mu n_\nu$ such
    terms to one entry, and the sum over all skipped triples is not
    bounded, so the threshold is calibrated by measurement. The aux factor is the
    maximum over the shell, so the cut stays conservative at shell
    granularity. The floor at 1 keeps the cut no looser than a cut on the
    raw integral.

    A cut on the raw integral alone ($w = 1$) is not a bound on what the
    integral feeds. In a near-linearly-dependent basis the localized
    virtuals carry large, cancelling coefficients: in n-C$_{12}$H$_{26}$ /
    aug-cc-pVDZ the largest $\lvert C_v\rvert$ is 119, and that cut moved
    $E_\text{corr}$ by $-91$ mHa, to 79 mHa below canonical RI-MP2. With
    the weight it moves $E_\text{corr}$ by about $10^{-6}$ Ha (measured
    2026-11-25; `schwarz_cut_bounds_the_transformed_entries`,
    `production_schwarz_cut_is_harmless_in_a_diffuse_basis`).

The pair candidates of stage 5 come from `ferric-mp2/src/lmp2_direct.rs::pair_candidates`.
The body of its per-pair closure, unchanged except for the
comments:

```rust
let cij = sorted_union([virt_dom[i].iter().copied(), virt_dom[j].iter().copied()]); // C_ij = V_i ∪ V_j
match (qvirt, kappa_eps) {
    (Some((q, qmax)), Some(th)) => cij                         // κ screen on, th = κ ε
        .into_iter()
        .filter(|&a| {
            let qia = q[i][strips[i].col_pos[a]];               // q_ia
            let qja = q[j][strips[j].col_pos[a]];               // q_ja
            qia * qmax[j] >= th || qja * qmax[i] >= th          // keep a if either bound reaches κ ε
        })
        .collect(),
    _ => cij,                                                   // screen off or ε = 0
}
```

The screen only ever shrinks $V_i\cup V_j$. So every candidate still lies
in both strips' columns, and a missing column position is a construction
error that panics.

**Variants of stage 3.** Two passes build the same strips to round-off.
The production pass (`Eri3Pass::AuxMajor`, CLI `[local] eri3_pass =
"aux-major"`) runs over the auxiliary shells, each with the union of the
supports that need it, so each needed triple is evaluated once. The other
(`Eri3Pass::Batches`, `eri3_pass = "batches"`) evaluates per occupied batch,
so a triple that neighbouring batches also need is evaluated once per batch.
`batch_merge` belongs to that second pass: it merges several nearest-atom
batches along the molecule's long axis, which evaluates fewer triples at
the cost of larger scratch slabs, and agrees with $k=1$ to the
float-reassociation floor, not bitwise, because the per-occupied transform
runs over a larger batch union. The aux-major pass has no batches, so it runs
at `batch_merge = 1` and a larger explicit value is an error that says to set
`eri3_pass = "batches"`; choosing `batches` without `batch_merge` uses 4.

Measured against the batches pass at merge 4 (release, 6 cores, 6-31G /
cc-pVDZ-RI, ε = 1e-4, production maps, 2 repeats; energies identical to 12
digits, peak resident set unchanged):

| alkane | stage 3, batches → aux-major | LMP2 wall | shell triples |
|---|---|---|---|
| C12 | 1.35 → 0.27 s | 3.20 → 2.14 s | 11.2 M → 1.2 M |
| C20 | 5.17 → 1.19 s | 13.5 → 9.4 s | 41.8 M → 3.4 M |
| C32 | 15.6 → 5.6 s | 50.2 → 39.0 s | 122 M → 8.9 M |

A task of the aux-major pass holds the shells of one atom, or a part of them that needs no more memory
than the largest shell alone. They serve the same occupieds, so the second half-transform of an occupied is
one product for all of them. With one product per shell, of about 3 functions, most of its time went into
repacking the virtual coefficients. For C$_{48}$H$_{98}$ (6-31G, cc-pVDZ-RI, ε = 1e-4, `gate_cal = 5.6`, 6 threads, 2026-12-27)
stage 3 takes 6.3 s so, and 10.6 s with a task per shell. The work of the transform still grows
faster than the molecule at these lengths: the virtuals of all partners of an occupied reach all 420 basis
functions in C$_{32}$H$_{66}$ and 598 of 628 in C$_{48}$H$_{98}$.

Under the MPI rank stripe (2 ranks, C20) aux-major also wins, 11.5-12.9 s
against 16.9-18.6 s.

## How the two kinds of map combine at ε = 0 {#integral-direct-map-errors-eps0}

At $\varepsilon = 0$ the Eq-8 mask keeps every amplitude. Any difference
from canonical RI-MP2 then comes from the maps. A pattern map and a value map
leave different fingerprints on the energy, and with both on, the two errors
do not add.

Write the Hylleraas functional as $E(t) = 2\langle t, J\rangle + \langle t, \mathcal A t\rangle$,
with $\mathcal A$ the positive definite Fock superoperator of @sec:amplitude-lmp2
and $J$ the fitted pair integrals. The exchange weight $2-\mathcal S$ of
(@eq:lmp2-hylleraas) is absorbed into the inner product: it commutes with
$\mathcal A$ and with a swap-closed projection, so it changes no step
below. Its minimum is $E^\star = -\langle J, \mathcal A^{-1}J\rangle$
at $t^\star = -\mathcal A^{-1}J$.

**A pattern map.** Split the amplitudes into a kept block $K$ and a dropped
block $D$, solve on $K$ only, $t_K = -\mathcal A_{KK}^{-1}J_K$, and eliminate
the $D$ block of $\mathcal A$. With
$S = \mathcal A_{DD} - \mathcal A_{DK}\mathcal A_{KK}^{-1}\mathcal A_{KD}$,

$$ E_K - E^\star = t^{\star\mathsf T}_D\, S\, t^\star_D \ \ge\ 0 . \label{eq:lmp2-map-pattern} $$

$S$ is positive definite because $\mathcal A$ is, so the error of
`virt_radius` is never negative. It is second order in the dropped exact
amplitudes. Check the limit: with nothing dropped, $D$ is empty and the error
is zero.

**A value map.** `aux_radius`, `ao_tail` and `schwarz_skip` replace $J$ by
$J + \delta J$ and leave the pattern and $\mathcal A$ alone. `ao_tail` reduces
coefficients only inside the strip transform; the Fock blocks use the full
orbitals. Expand $E^\star(J+\delta J) = -\langle J+\delta J, \mathcal A^{-1}(J+\delta J)\rangle$
and use $t^\star = -\mathcal A^{-1}J$:

$$ E^\star(J + \delta J) - E^\star(J) = 2\langle t^\star, \delta J\rangle - \langle \delta J, \mathcal A^{-1}\delta J\rangle . \label{eq:lmp2-map-value} $$

The leading term is linear in $\delta J$ and has the sign of
$\langle t^\star, \delta J\rangle$, which no map controls. A negative
$\varepsilon = 0$ error therefore comes from a value map. Truncating an
orbital's AO expansion also leaves the occupied and virtual spaces of the
strips no longer orthogonal, so a fitted $(ia)$ density can carry a small
net charge (the mechanism of section @sec:local-laplace-sos-truncations).
Three things bound it here. The cut is on coefficient magnitude, not
distance, so only small coefficients go. The damage is confined to $J$:
the Fock blocks and the mask use the full orbitals. And `probe_tail_mass`
reports the coefficient mass each orbital loses. Its measured size is the
`ao_tail` row of the table below.

**Both on.** Solve the restricted problem with the perturbed integrals and
subtract $E^\star$. Adding and subtracting $E_K(J)$ splits the result into
(@eq:lmp2-map-pattern) and (@eq:lmp2-map-value) restricted to $K$:

$$ E_K(J + \delta J) - E^\star = t^{\star\mathsf T}_D S\, t^\star_D + 2\langle t_K, \delta J_K\rangle - \langle \delta J_K, \mathcal A_{KK}^{-1}\delta J_K\rangle . \label{eq:lmp2-map-both} $$

The value map is charged only on the kept block, and against $t_K$, not
$t^\star_K$. So the error with both maps on is not the sum of the two errors
measured one map at a time. A small combined error can be a positive pattern
error cancelling a value error of the other sign. Such a cancellation depends
on the geometry, so it does not carry over from one conformer to the next.
To attribute an error, switch one map on at a time from the trivial limit,
and also switch one map off at a time from the production setting. The
ignored probe `probe_map_ablation` in `crates/ferric-mp2/tests/lmp2_map_ablation.rs`
does both, and `probe_tail_mass` reports the coefficient mass `ao_tail` drops
per orbital.

> **Verified equations @eq:lmp2-map-pattern, @eq:lmp2-map-value and @eq:lmp2-map-both** · how pattern and value maps enter the energy
>
> On a generic symmetric $2+1$ block, $E_K - E^\star$ equals the Schur form
> (claim 1). On a generic $3\times3$ model the value-map expansion is exact
> through both orders (claim 2). On the $2+1$ block, both maps together give
> the kept-block form (claim 3). A random rational positive definite model
> checks all three by brute-force solves. It finds value-map errors of both
> signs and a combined error that differs from the one-at-a-time sum.
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_direct_maps_sympy.py`, claims 1, 2 and 3 |
> | Negative control | the runner flips the sign of the Schur coupling term (claim 1 fails), drops the quadratic term (claim 2 fails), and charges the value map on $t^\star_K$ (claim 3 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_direct.rs::{build_locality_maps,pair_candidates}` |
> | Code test | `trivial_maps_match_canonical_aconf20_sto3g` in `crates/ferric-mp2/tests/lmp2_map_ablation.rs` |
>
> <!-- verified: id=lmp2.direct-maps; script=scripts/lmp2_direct_maps_sympy.py; claim=1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_direct.rs::{build_locality_maps,pair_candidates}; rust_test=ferric-mp2/tests/lmp2_map_ablation.rs::trivial_maps_match_canonical_aconf20_sto3g -->

The proof covers the algebra of a fixed $\mathcal A$ and $J$. It does not
bound the size of $\delta J$ for any map. The sizes come from measurement.
Measured 2026-11-17 (provisional) with `probe_map_ablation`, 6-31G with
cc-pVDZ-RI at $\varepsilon = 0$, one map on at a time from the trivial
limit, error against canonical RI-MP2 in Ha:

| Map | n-C$_{20}$H$_{42}$, extended | A202, a folded C$_{20}$H$_{42}$ conformer | adamantane |
|---|---|---|---|
| `ao_tail` $10^{-3}$ | $-1.4\times10^{-4}$ | $+9.4\times10^{-5}$ | $-4.55\times10^{-5}$ |
| `virt_radius` 12 Bohr | $+9.7\times10^{-5}$ | $+2.5\times10^{-5}$ | |
| `aux_radius` 10 Bohr | about $10^{-6}$ | | |
| `schwarz_skip` $10^{-5}$ (unweighted cut, before 2026-11-25) | about $10^{-7}$ | | |

`virt_radius`, a pattern map, is positive in every column, as
(@eq:lmp2-map-pattern) requires. `ao_tail`, a value map, changes sign with
the geometry. The two cancel on the extended chain and add on the folded
conformer, which put up to 0.38 kJ/mol into the conformer energies of 13
ACONF20 conformers. At `virt_radius` 20 Bohr and `ao_tail` $10^{-4}$ that
error is 0.0031 kJ/mol, which is why those are the defaults.

## The exactness anchor and the artifact hypothesis {#integral-direct-exactness-anchor-artifact-hypothesis}

The repository's experimental protocol requires both of these to be stated
before any sweep is run, and the module documentation of `lmp2_direct.rs`
records them that way.

**Trivial limit.** Set every map to a no-op: `virt_radius = None`,
`ao_tail = 0`, `aux_radius` at least $10^5$ Bohr, no gate,
`schwarz_skip = 0`, and $\varepsilon = 0$. Then the energy must reproduce
the global-tensor domain-fit path of the same radius, and canonical RI-MP2,
to the CG tolerance. The test has one mutation arm per map, so each map is
shown to change the energy when it is broken.

n-Butane in cc-pVDZ shows the trivial limit and then the default maps
(run 2026-12-25 with the sharp mask, otherwise at the defaults: λ-Boys λ = 10, Fock screen κ = 1 on both paths). Python has no way to pass `virt_radius = None`, so
the first run keeps the 20 Bohr default; butane is 10.5 Bohr between its
farthest atoms, so that radius drops nothing. The trivial run matches exact
RI-MP2 to $1.5\times10^{-9}$ Ha, the default solver tolerance. With the default maps (`virt_radius` 20,
`ao_tail` $10^{-4}$) the direct recovery agrees with the in-core one to
$2\times10^{-4}$ percentage points at each $\varepsilon$:

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/alkane_4.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

exact = ferric.run_rimp2(mol, bs, aux, frozen_core=0).mp2_corr
trivial = ferric.run_rimp2(mol, bs, aux, frozen_core=0, local="amplitude-threshold", eps=0.0,
                           integral_direct=True, aux_radius=1e5, ao_tail=0.0, schwarz_skip=0.0,
                           batch_merge=1).mp2_corr
print(f"exact {exact:.12f}  direct trivial maps {trivial:.12f}  diff {trivial - exact:+.2e} Ha")
for eps in (1e-5, 1e-4, 1e-3):
    incore = ferric.run_rimp2(mol, bs, aux, frozen_core=0, local="amplitude-threshold", eps=eps,
                              switch_ratio=1.0).mp2_corr
    direct = ferric.run_rimp2(mol, bs, aux, frozen_core=0, local="amplitude-threshold", eps=eps,
                              switch_ratio=1.0, integral_direct=True).mp2_corr
    print(f"eps={eps:7.0e}  in-core {100 * incore / exact:8.4f}%  direct (default maps) {100 * direct / exact:8.4f}%")
```

```text
exact -0.599645228144  direct trivial maps -0.599645226635  diff +1.51e-09 Ha
eps=  1e-05  in-core  99.9990%  direct (default maps)  99.9991%
eps=  1e-04  in-core  99.8919%  direct (default maps)  99.8920%
eps=  1e-03  in-core  96.6138%  direct (default maps)  96.6138%
```

**Artifact hypothesis.** The two outcomes of a size sweep are predicted in
advance:

- If the locality is real, then at fixed radii and thresholds the extra
  error against the $\varepsilon$-only path stays flat per CH$_2$ as an
  alkane grows (it is size-extensive), and the strip sizes saturate past
  the onset.
- If a map is mis-constructed by mixing two orbital index sets, exactness
  will instead demand radii that track the molecular diameter. A domain
  mask that mixed two index sets did this in an AO-sparse Laplace
  implementation (section @sec:local-laplace-sos).

The two predictions differ, so the sweep can tell them apart. Measured
2026-09-05 at the earlier maps (virtual radius 12 Bohr, AO tail
$10^{-3}$; provisional): the strip maxima are flat from C16 to C32 (1092
rows and 127 columns with erfc), the pair domains are flat, and the strip
means still grow by about 6% per 12 carbons. That is the first prediction,
with the union tail not yet past the onset at C32. At the current maps the
extra error is $+0.9$ to $+3.2\times10^{-6}$ Ha from C12 to C20 (section
@sec:amplitude-lmp2-fock-screen-default): it grows with the chain, as a
size-extensive error must, and three sizes are too few to test whether the
amount per CH$_2$ is constant.

## Proving a pair empty {#integral-direct-pair-skip}

With an attenuated operator most distant pairs end empty: every element of
the fitted $J_{ij}$ falls below $\varepsilon$, the mask keeps nothing, and the
pair adds nothing to the energy. The skip leaves those pairs out before their product
is made, by proof: it bounds every element that the retention test reads, and drops the pair only
when the bound is below the threshold. The mask would have removed every element of such a pair.

**The bound.** The retention test of a pair reads
$g = s\,J_{ia,jb}$ for $a,b\in C_{ij}$, with $s$ the spin-scale of the mask,
and, with the Fock screen on, the dressed gate $\tilde g$ of section
@sec:amplitude-lmp2-fock-screen, compared with $\kappa\varepsilon$. The integrals are
bounded shell by shell from the largest column norm of each fit, each residual and each strip on
each auxiliary shell (@eq:lmp2-rlf-bound). These norms are taken from the
arrays that the product reads. So the bound covers `ao_tail` and `schwarz_skip` with no
term of its own, and it needs no eigenvalue of the metric. The code adds a relative slack
of $10^{-9}$ for the rounding of both sides, which is relative to the same sum.

**The Fock-dressed gate.** If every element obeys $\lvert g_{cb}\rvert\le
G$, the dressed gate $\tilde g = g + F't_0 + t_0F'$ with $t_0 = -g/\Delta$
obeys

$$ \lvert\tilde g_{ab}\rvert \le G\,(1 + w_a + w_b) \le G\,(1 + 2w_{\max}), \label{eq:lmp2-pair-skip-dressed} $$

where $w_a = \sum_{c\neq a}\max(\lvert F_{ac}\rvert,\lvert
F_{ca}\rvert)/D_c$ over the full virtual space and $D_c = f_{cc} + \min
f_{vv} - 2\max f_{oo}$. These are the weights of
`ferric-mp2/src/ragged.rs::fock_bound_weights` at a unit Schwarz factor,
and the test is `ferric-mp2/src/ragged.rs::fock_bound_keeps` on a constant
factor $\sqrt G$, the same function the κ screen uses. A pair is skipped
when $G\le\varepsilon$ and $G(1+2w_{\max})\le\kappa\varepsilon$.
The computed $D_c$ is the smaller of the two rounding orders the two gate
builders use for $f_{aa}+f_{cc}-f_{ii}-f_{jj}$, so it is never above the
denominator either gate computes. The orders differ by a factor of 2 only
when the gap is at the rounding scale.

**The code.** `ferric-mp2/src/lmp2_direct/robust.rs::pair_bounds` takes the norms once for each occupied
and bounds every pair this rank makes with `ferric-mp2/src/robust_fit.rs::FitNorms`. The
cost of a pair is one sum over the shells.

- With the occupied gate on, a pair is left out only if that gate gives it no
  weight either.
- The occupied gate reads the integrals of all pairs. There a pair counts as zero if the
  bound is below $10^{-16}$, which is under the rounding of the sums.
- `pair_skip = "audit"` makes every pair and records the largest ratio of a computed
  element to its bound. Zero violations mean something only when
  `pair_skip_audit_n`, the number of pairs compared, is not zero.

**Why only attenuated operators by default.** The bound holds for every operator the
fit takes. It is below the threshold early only where the strips have a short tail. For erfc the Fourier transform
$4\pi(1-e^{-k^2/4\omega^2})/k^2$ is positive, so the metric is positive
definite and the fit has a minimum (claim 1 of the proof). terfc keeps
that property; terf does not and is refused. `pair_skip = "auto"`, the default,
turns the skip on for erfc and terfc and off for Coulomb.

> **Verified equation @eq:lmp2-pair-skip-dressed** · the bound of the dressed gate
>
> The Fourier transform of the erfc kernel in symbols (claim 1), and the bound of the
> dressed gate on random Fock matrices and pair blocks, half of them with every element
> at the bound (claim 2).
>
> | | |
> |---|---|
> | Proof | `scripts/lmp2_attenuated_pair_skip_sympy.py`, claims 1 and 2 |
> | Negative control | the runner drops the Fock weights (claim 2 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/lmp2_pair_skip.rs::{unit_fock_weight,proved_empty}` |
> | Code test | `pair_skip_is_bitwise_and_its_audit_holds_under_erfc` in `crates/ferric-mp2/src/lmp2_direct.rs` |
>
> <!-- verified: id=lmp2.pair-skip; script=scripts/lmp2_attenuated_pair_skip_sympy.py; claim=2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/lmp2_pair_skip.rs::{unit_fock_weight,proved_empty}; registry=local-mp2 -->

**Where the skip can run.** terfc needs the interpolation tables at
`FERRIC_TERF_TABLE_DIR`; without them the run errors before the skip
starts. `schwarz_skip` is refused for terfc outside the box where its
Schwarz bound was validated, $r_0\in[0.3, 2.5]$ Å and $r_0\omega \le 8.9$
(`ferric-integrals/src/schwarz.rs::TERFC_SCHWARZ_R0_ANG`), so a terfc run
with $r_0 < 0.3$ Å needs `schwarz_skip = 0`.

## Memory and determinism {#integral-direct-memory-determinism}

- The peak three-index working set is the strips. It is reported as
  `DirectStats::strip_bytes_total`, with mean and maximum strip rows and
  columns (`strip_rows_mean`, `strip_cols_max`). The strip sizes are the
  locality claim, so the code reports them rather than leaving them to be
  inferred.
- The stage-3 integral slabs of the batch pass have one cap per node
  (`DirectConfig::slab_budget_bytes`, 64 MiB by default), shared by the
  batch workers. Each worker slabs under the cap divided by the number of
  workers and counts every buffer the half-transform holds beside the
  integrals, so the co-resident slabs never exceed it; a per-worker budget
  would not bound the total. Under an MPI stripe each rank takes the cap
  divided by the ranks on its node (all ranks when the launcher does not
  say), so the node's slabs do not grow with the rank count. The slab size
  changes the strips only at round-off. Smaller slabs cost no time: at
  C20 (6-31G, 6 threads) stage 3 took 4.9–5.9 s at every cap from 1 MiB to 2 GiB, while its
  resident set fell from 2.3 GB at 2 GiB to 0.35 GB at 64 MiB.
- `DirectConfig::scratch_budget_bytes` (2 GiB by default) is the cap of the
  other stage-3 scratch, the aux-major pass. It also bounds the slab
  cap from above.
- The opt-in exact reference still forms the global tensor. Only the
  reference makes a run not reduced-cost.
- The early memory check of every local method
  (section @sec:amplitude-lmp2-reproducibility-memory) runs here too, before
  the localization and, from the CLI, before the SCF. This path forms no
  global tensor, so that check charges only the localized spaces; the strips,
  metric blocks and pair blocks depend on the locality maps and are charged
  by the path's own pre-flight once the maps exist, before any integral.

## Options that change the equation {#integral-direct-options-change-equation}

| Option | Trivial limit | CLI default | Effect |
|---|---|---|---|
| `aux_radius` | at least $10^5$ Bohr (global fit) | 10.0 Bohr | fit domain of each occupied: whole up to this distance, gone at 1.3 times it (section @sec:lmp2-robust-local-fit). The window stays open at `switch_ratio = 1` |
| `virt_radius` | all virtuals | 20.0 Bohr | virtual domain on dipole centroids: whole up to this distance, gone from it over 0.9 on (section @sec:lmp2-smooth-cutoff-maps) |
| `ao_tail` | 0.0 keeps every shell | 1e-4 | the part of an orbital on an atom is whole from this norm of its coefficients on and gone below a third of it |
| `schwarz_skip` | 0.0 evaluates every triple (bit-identical to a run without the cut) | 1e-5 | Cauchy–Schwarz cut on batch triples: smooth by default, whole from this bound (@eq:smooth-cutoff-skip) on and not evaluated below half of it; with `switch_ratio = 1` a triple is skipped where $\sqrt{\max(P\vert P)}\,Q(\mu\nu)\,w(\mu\nu) <$ the threshold, with both factors from the run's operator and $w$ the orbital-coefficient weight above |
| `gate_cal` | `"off"` | 40 | the pair gate of equation @eq:amplitude-lmp2-4; inert at $\varepsilon = 0$ |
| `virt_schwarz_kappa` | none (off) | none | $\varepsilon$-linked virtual-candidate screen: keep $a$ if $q_{ia}q^{\max}_j \ge \kappa\varepsilon$ or the mirror |
| `fock_screen` | `false` (plain Eq-8 mask) | `true` (κ = 1) | the Fock-propagated screen of section @sec:amplitude-lmp2-fock-screen; inert at $\varepsilon = 0$ |
| `batch_merge` | 1 | 1 (aux-major); 4 if `eri3_pass = "batches"` | batches merged per integral pass; only the batches pass has batches |
| `eri3_pass` | batches | aux-major | stage-3 integral pass |
| `pair_skip` | `"off"` | `"auto"` (on for erfc and terfc, off for Coulomb) | skips, by proof, pairs whose retained set is empty (section @sec:integral-direct-pair-skip); the energy is bitwise unchanged, so it changes the cost, never the equation |

The first six rows, `batch_merge` and `eri3_pass` are fields of
`ferric-mp2/src/lmp2_direct.rs::DirectConfig`. `gate_cal` and `fock_screen`
are fields of `ferric-mp2/src/lmp2_amplitude.rs::AmplitudeLmp2Config`
(`pair_gate_cal`, `fock_screen`), whose Rust default is `None` for both;
`AmplitudeLmp2Config::production_direct()` holds the CLI defaults.
The `DirectConfig` defaults are the trivial limits of its rows except
`aux_radius_bohr`, which defaults to 10.0 Bohr as in the CLI. They differ from the CLI defaults for `virt_radius`, `ao_tail`,
`schwarz_skip`, `batch_merge` and `eri3_pass`. `DirectConfig::production()` holds the
CLI defaults, and the CLI `[local]` section and Python
`run_rimp2(integral_direct=True)` both build their configs from it, so the
two entry points cannot drift apart. The CLI defaults are in
`site/src/reference/input.md`, section `[local]`.

## What is measured {#integral-direct-measured}

| Check | Reference | Agreement | Test |
|---|---|---|---|
| $\varepsilon = 0$, trivial maps, integral-direct: H2O, n-butane / cc-pVDZ, 6-31G (cc-pvdz-ri) | PySCF `DFMP2`, same auxiliary basis | at most $1.38\times10^{-11}$ Ha over the 24 comparisons of the validation page, bar $10^{-10}$ Ha | `crates/ferric-mp2/tests/validation_lmp2_amplitude.rs`, `crates/ferric-mp2/tests/lmp2_direct.rs` |
| finite $\varepsilon$, n-butane / cc-pVDZ | PySCF `DFMP2` | recovers 99.999%, 99.89%, 96.6% at $\varepsilon = 10^{-5}$, $10^{-4}$, $10^{-3}$ at the default maps (virtual radius 20 Bohr, AO tail 1e-4, no pair gate, Fock screen κ = 1), against 99.999%, 99.89%, 96.6% in core (λ-Boys, λ = 10, Fock screen κ = 1 on both) | same |

<!-- figures: site/src/reference/validation.md "Local RI-MP2 (`rimp2` with `[local] scheme = \"amplitude-threshold\"`)" -->

On this molecule the integral-direct defaults and the in-core path, both
with the Fock screen, agree to 0.001 percentage points at $\varepsilon =
10^{-5}$, $10^{-4}$, $10^{-3}$ (all electrons; 2026-11-18).

**Cost and scaling (provisional).** On n-alkanes C20, C32 and C48 (6-31G
with cc-pVDZ-RI, frozen carbon cores, a calibrated pair gate of 0.7 for
Coulomb and 0.02 for erfc with $\omega = 1.0$ Bohr$^{-1}$, every other map at its
default, Fock screen $\kappa = 1$ and λ-Boys $\lambda = 10$; 2026-11-18),
the correlation stage (assembly and solve) grew as about $N^{1.45}$ with
the Coulomb kernel and $N^{1.35}$ with the erfc kernel at $\varepsilon =
10^{-4}$, and as $N^{1.61}$ and $N^{1.55}$ at $\varepsilon = 10^{-3}$,
fitted to the three sizes. The slope falls from the first size interval to
the second (Coulomb at $10^{-4}$: 1.56 from C20 to C32, 1.31 from C32 to
C48), so the large-$N$ exponent is not settled. With the Fock screen and
λ-Boys both off, the time is between 2% higher and 13% lower at each size
(3 to 9% lower at C48), with no trend in $N$; one repeat per point
resolves the exponent to about $\pm 0.1$, and the two settings do not
differ by more than that. These exponents replace the ones measured
2026-09-07 at the earlier maps ($N^{1.24}$ erfc, $N^{1.39}$ to $N^{1.40}$
Coulomb, with a crossover against canonical RI-MP2 near C20); those
describe the earlier maps only, and no crossover has been measured at the
current defaults.

The limits of that measurement:

- It is a fit to **three points** on **one family of molecules in one
  basis**. It is not shown to be linear.
- It is not measured on three-dimensional or diffuse systems.
- It excludes the dense $O(N^3)$ VV-HV virtual-space build (`t_spaces_s`),
  whose cost the fitted exponents do not cover. `virtual_space = "local"`
  (section @sec:amplitude-lmp2-algorithm, step 2) is the opt-in build that
  removes the dense steps; it is not part of this measurement.

Local MP2 without `integral_direct` still builds the global tensor and
makes no scaling claim. The measurement runs the CLI (`rimp2` and
`att-rimp2` with `[local] integral_direct = true`).

## Sources

| Source | Used for |
|---|---|
| `crates/ferric-mp2/src/lmp2_direct.rs` module documentation, `DirectConfig` | the pipeline, the maps, the exactness anchor and the artifact hypothesis |
| `crates/ferric-mp2/tests/lmp2_map_ablation.rs` (`probe_map_ablation`), measured 2026-11-17 | the per-map $\varepsilon = 0$ errors |
| `scripts/local_mp2_fit_pno_sympy.py`, claims L1, L2, L6 | verified equations @eq:lmp2-domain-fit and @eq:lmp2-aux-restriction |
| `crates/ferric-mp2/src/robust_fit.rs`, `crates/ferric-mp2/src/lmp2_direct/robust.rs` | the fits, the tiles and the pairs |
| `scripts/lmp2_direct_maps_sympy.py`, claims 1 to 3 | verified equations @eq:lmp2-map-pattern, @eq:lmp2-map-value, @eq:lmp2-map-both |
| `scripts/lmp2_attenuated_pair_skip_sympy.py`, claims 1 and 2 | verified equation @eq:lmp2-pair-skip-dressed |
| `crates/ferric-mp2/src/lmp2_pair_skip.rs`, `crates/ferric-mp2/src/lmp2_direct/robust.rs::pair_bounds` | the pair skip and its audit |
| `crates/ferric-mp2/tests/lmp2_map_ablation.rs` | the $\varepsilon = 0$ anchors at octane and C$_{20}$H$_{42}$ size, and the ablation probes |
| `site/src/methods/mp2.md`, "Exact and local MP2" | the user-facing description and the measured scaling |
| `site/src/reference/input.md`, `[local]` | the CLI defaults |
| `site/src/reference/validation.md` | the anchor row and the known limits |
