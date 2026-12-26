# Local coupled cluster: amplitude threshold and DLPNO {#local-cc}

<!-- status: edit; registry: linlccd, linlccd-local, ccsd-t -->

In a localized basis most coupled-cluster amplitudes of a large molecule
connect orbitals that are far apart, and their driving integrals are close
to zero. Two local approximations sit on top of the canonical solvers of
this chapter to exploit that. The amplitude threshold, the `[local]` section
of `linlccd`, keeps the amplitudes whose driving integral exceeds $\epsilon$
and solves the spatial LinLCCD equations of section @sec:linlccd on that pattern.
The DLPNO pieces, all library-only, compress the virtual space per pair
instead: a LinLCCD(hh) iteration closed in pair natural orbitals, a pair
screen with a PNO energy for CCSD, and a triple screen with triple natural
orbitals for (T).

Each approximation has a trivial limit in which it reproduces the canonical
method, and that limit is how each is anchored. The section takes them in
order:

1. the amplitude threshold (@sec:local-cc-amplitude-threshold-linlccd);
2. DLPNO-LinLCCD(hh) (@sec:local-cc-dlpno-linlccd-hh), the CCSD pair screen (@sec:local-cc-dlpno-ccsd-pair-screen) and the (T)
   triple screen (@sec:local-cc-dlpno-t-triple-screen);
3. the trivial limits and the measured errors (@sec:local-cc-trivial-limits, @sec:local-cc-numerical-anchors).

| Entry point | Location |
|---|---|
| Rust | `ferric-cc/src/linlccd_amplitude.rs::{amplitude_linlccd,amplitude_linlccd_direct}`, `ferric-cc/src/dlpno_linlccd.rs::dlpno_linlccd_hh`, `ferric-cc/src/dlpno_ccsd_virtual.rs::pno_ccsd_energy`, `ferric-cc/src/dlpno_ccsd_t.rs::{triple_is_retained,screened_triple_energy}` |
| CLI | `method.kind = "linlccd"` with `[local] scheme = "amplitude-threshold"`, `eps` (`examples/water-linlccd-local.toml`); the DLPNO pieces have no CLI kind |
| Python | `run_linlccd(local="amplitude-threshold", eps=)` |

## Amplitude-threshold LinLCCD {#local-cc-amplitude-threshold-linlccd}

`linlccd_amplitude.rs` works closed shell, in λ-Boys-localized occupied
orbitals and VV-HV localized virtuals (`ferric_mp2::lmp2_amplitude`, section
@sec:amplitude-lmp2). The amplitude pattern keeps $(i,a,j,b)$ if and only if

$$|(ia|jb)| > \epsilon \quad\text{or}\quad |(ib|ja)| > \epsilon .$$

The test is the swap-closed one of `ferric_mp2::lmp2_amplitude`: the energy
pairs $T_{iajb}$ with $T_{ibja}$, so the pattern keeps both or neither. By
default the elements between $\epsilon/2$ and $\epsilon$ also stay, with the level
shift of section @sec:lmp2-smooth-cutoff, so that none leaves with a step in the energy;
`switch_ratio = 1` is the sharp test alone.

**The masked solve.** The spatial equations of section @sec:linlccd are solved on
the pattern by pattern-projected conjugate gradient on the ragged per-pair
blocks (`ferric-cc/src/linlccd_amplitude.rs::linlccd_masked_solve`):

- the Fock part acts in the localized basis, where it is not diagonal;
- the hh ladder is a gather over source pairs with coefficient $(ik|jl)$;
- for `Full`, the pp block $\sum_P B^P_{ac} B^P_{bd}$ is restricted to each
  pair's virtual domain.

The energy is the linear form $\sum (ia|jb)(2T - \tilde T)$ over the
pattern, with $\tilde T_{iajb} = T_{ibja}$. Its error is therefore first
order in the CG residual, and the residual tolerance is tight
(`cg_rtol` default $10^{-11}$).

**Memory.** Before the localization and any integral (and, from the CLI,
before the SCF) the run takes the early memory check of every local method
(section @sec:amplitude-lmp2-reproducibility-memory). Beside the shared
planes it charges the dense ladder blocks this driver has no streaming
fallback for (`LocalLinLccdMemory`): the AO three-index tensor
$N_{\mathrm{aux}}n_{\mathrm{bas}}^2$ while the ladder integrals are built,
the hh Gram $n_o^4$, and for `Full` the whitened $N_{\mathrm{aux}}n_v^2$
block. The same planes are debited from the memory pool when they are
built.
The solve streams its output pair by pair, and its vectors follow the same
rule as local MP2's: all in memory, or all but the search direction on
scratch disk when the budget beside the ladder blocks and the pair blocks is
short, with the same bits.

**The trivial limit.** $\epsilon = 0$ keeps every amplitude, the masked
equations are the full spatial equations, and the solve reproduces exact
LinLCCD of the same variant.

**The pair gate.** The optional integral-free pair gate (`pair_gate_cal`,
direct path only) drops pair $(i,j)$, $i\ne j$, before any integral is
formed, when

$$ c\,(s_i s_j)^3/R_{ij}^6 < 10^{-2}\epsilon , $$

with $s$ the orbital spreads and $R_{ij}$ the distance between the orbital
centres. The $R^{-6}$ is the decay of the dispersion interaction between two
distant localized pairs.

> **Verified equation {#eq:cc-local-amplitude-spatial}** · the spatial equations the masked solve uses
>
> The spatial closed-shell LinLCCD equations, with hole–hole coefficient
> $(ik|jl)$ and energy $\sum(ia|jb)(2T_{iajb} - T_{ibja})$, give the
> spin-orbital energy and amplitudes for all three variants. At
> $\epsilon = 0$ the pattern is complete and `linlccd_masked_solve` solves
> exactly these equations.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`, claims 6 and 7 |
> | Negative control | claim 7: $(ij|kl)$ for $(ik|jl)$ in the spatial hh term |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/linlccd_amplitude.rs::{linlccd_masked_solve,amplitude_linlccd}` |
> | Code test | `amplitude_linlccd_nh3_ccpvdz_vs_numpy` in `crates/ferric-cc/tests/validation_linlccd_amplitude.rs` |
>
> <!-- verified: id=cc.local.amplitude-spatial; script=scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py; claim=6; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/linlccd_amplitude.rs::{linlccd_masked_solve,amplitude_linlccd}; rust_test=ferric-cc/tests/validation_linlccd_amplitude.rs::amplitude_linlccd_nh3_ccpvdz_vs_numpy; registry=linlccd -->

### What the mask costs {#local-cc-mask-error}

The box covers $\epsilon = 0$. What happens at finite $\epsilon$? The masked
energy is never below the exact one, and the error is quadratic in what is
dropped. Both follow from one identity.

Collect the amplitudes into a vector $T$ and the driving integrals into
$b = (ia|jb)$. The equations are linear, $AT = -b$, with

$$ (AT)_{iajb} = \sum_c\big(f_{ac}T_{icjb} + f_{bc}T_{iajc}\big) - \sum_k\big(f_{ik}T_{kajb} + f_{jk}T_{iakb}\big) + \sum_{kl}(ik|jl)T_{kalb} + \sum_{cd}(ac|bd)T_{icjd} . $$

Three properties of $A$ are needed.

1. *Symmetric.* $f$ is, and $(ik|jl) = (ki|lj)$.
2. *It commutes with the exchange swap* $S$, $(ST)_{iajb} = T_{ibja}$. The
   Fock terms on $a$ and $b$ trade places, the occupied terms do not touch the
   virtual labels, and $(ac|bd) = (bd|ac)$. The energy is
   $E = \langle b, GT\rangle$ with $G = 2 - S$. The eigenvalues of $S$ are
   $\pm1$, so those of $G$ are 1 and 3.
3. *Positive.* The Fock part is $\varepsilon_a + \varepsilon_b - \varepsilon_i - \varepsilon_j$
   in canonical orbitals. As a matrix from $(k,l)$ to $(i,j)$, the ladder
   $(ik|jl)$ is the operator $1/r_{12}$ between products
   $\varphi_i(1)\varphi_j(2)$ and $\varphi_k(1)\varphi_l(2)$, and a positive multiplicative
   operator is positive in any basis. The same holds for $(ac|bd)$. So
   $A \ge \Delta_{\min}$, the smallest pair gap.

Let $P$ project onto the pattern and $Q = 1 - P$. The masked solve is
$PAPT_P = -Pb$ with $T_P = PT_P$: the matrix-vector product reads amplitudes that are zero off
the pattern and drops what falls outside it. Because the pattern is
swap-closed, $P$ commutes with $G$. Its residual lives outside the pattern,

$$ r = b + AT_P = Q(b + AT_P), \qquad T_P - T_0 = A^{-1}r . $$

Subtract the two energies and use $b = -AT_0$ and the symmetry of $GA$:

$$ E(P) - E(0) = \langle b, GA^{-1}r\rangle = -\langle T_0, Gr\rangle = \langle T_P - T_0, Gr\rangle - \langle T_P, Gr\rangle . $$

The last term vanishes: $T_P$ is on the pattern, $Gr$ is off it. What is left
is

$$ E(P) - E(0) = \langle r, GA^{-1}r\rangle \ge 0 . \label{eq:cc-local-mask-error} $$

$G$ and $A^{-1}$ commute and are both positive, which gives the sign. The
truncated energy lies above the exact one for every variant, every threshold
and every swap-closed pattern, the pair gate's included. Two bounds follow:

$$ E(P) - E(0) \le \langle QT_0, GA\,QT_0\rangle, \qquad E(P) - E(0) \le \frac{3\lVert r\rVert^2}{\Delta_{\min}} . $$

The first says that the error is second order in the dropped exact
amplitudes: the masked energy is the minimum of a quadratic form over the
pattern, and $PT_0$ is a trial point. The second needs no exact solution. It
is the local-MP2 argument of @sec:amplitude-lmp2-amplitude-equations-energy
with the ladders in $A$.

Two conditions limit the statement. The positivity of the ladders is exact
for exact integrals; a fitted $\sum_PB^P_{ik}B^P_{jl}$ is not of the form
$1/r_{12}$ in the pair $(i,j)$, so with RI it holds up to the fitting error.
The energy in the code is the linear form, so an unconverged
solve adds an error first order in the CG residual, of either sign.

**The pair gate** is an estimate. Two neutral charge fluctuations interact
as dipoles, so $(ia|jb)\propto R^{-3}$ and the pair energy
$(ia|jb)^2/\Delta\propto R^{-6}$. Its coefficient is a product of two
polarizabilities, and a polarizability scales like a volume, here $s^3$. The
gate compares this pair energy, times the calibration $c$, with
$10^{-2}\epsilon$, while the mask compares one integral with $\epsilon$. A gated pair
can therefore hold integrals up to about
$\tfrac1{10}\sqrt{\epsilon\Delta}$, which is above $\epsilon$ when
$\epsilon < 10^{-2}\Delta$: the gate can drop amplitudes the mask would keep.
The error still has the sign of (@eq:cc-local-mask-error).

> **Verified equation @eq:cc-local-mask-error** · the error of the amplitude mask
>
> On 12 random models with non-diagonal Fock blocks, both ladders of a positive
> interaction and random thresholds, the masked energy minus the exact one
> equals $\langle r, GA^{-1}r\rangle$ to $3.0\times10^{-16}$ relative and is
> positive, and both bounds hold. A pattern that is not swap-closed violates
> the identity. For three amplitudes with one dropped it holds symbolically.
>
> | | |
> |---|---|
> | Proof | `scripts/local_amplitude_mask_sympy.py`, checks `operator-structure`, `mask-error-identity`, `mask-error-bounds`, `mask-open-pattern`, `hylleraas-symbolic` |
> | Negative control | the runner leaves $G$ out of the right-hand side and flips the sign of the pp ladder; each turns its check red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/linlccd_amplitude.rs::linlccd_masked_solve`, `ferric-mp2/src/ladders.rs::apply_ladders_into` |
> | Code test | `finite_eps_error_is_one_sided_and_monotone_nh3_ccpvdz` in `crates/ferric-cc/tests/validation_linlccd_amplitude.rs` |
>
> <!-- verified: id=cc.local.mask-error; script=scripts/local_amplitude_mask_sympy.py; claim=mask-error-identity; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/linlccd_amplitude.rs::linlccd_masked_solve, ferric-mp2/src/ladders.rs::apply_ladders_into; rust_test=ferric-cc/tests/validation_linlccd_amplitude.rs::finite_eps_error_is_one_sided_and_monotone_nh3_ccpvdz; registry=linlccd-local -->

## DLPNO-LinLCCD(hh) {#local-cc-dlpno-linlccd-hh}

`ferric-cc/src/dlpno_linlccd.rs::dlpno_linlccd_hh` closes the LinLCCD(hh)
iteration in per-pair PNO bases. The pair natural orbitals of pair $(i,j)$
are the virtual combinations its MP2 amplitudes occupy; keeping only the
strongly occupied ones gives each pair a small virtual space of its own.
All indices are spatial, and each pair is stored once, $i\le j$; the
closed-shell symmetry $t_{ji}^{ab}=t_{ij}^{ba}$ makes the other orientation
its transpose.

The integrals $(ia|jb)$ of one pair are formed, compressed to the pair's
basis and dropped (`ferric_mo::ov_pairs::ov_pair_blocks`, from $B^P_{ia}$ on
the tensor store), so no array of size $n_o^2n_v^2$ is formed at any point.

**PNOs.** From the MP2 amplitudes
$t_{ij}^{ab} = -(ia|jb)/\Delta_{ij}^{ab}$, each retained pair
gets the pair density (`ferric_mo::local_pno::pno_for_pair`)

$$D^{ij} = T^{ij} T^{ij\,\mathsf T} + T^{ij\,\mathsf T} T^{ij},\qquad (T^{ij})_{ab} = t_{ij}^{ab},$$

and keeps the eigenvectors with $|n| \ge t_{\mathrm{cut,pno}}$
(`local_pno.rs`); if none survives, the largest one is kept. $D^{ij}$
carries no $1/(1+\delta_{ij})$ normalization and uses $T$ where ORCA uses
$\tilde T = 2T - T^{\mathsf T}$, so $t_{\mathrm{cut,pno}}$
values are not interchangeable with ORCA's `TCutPNO`.

**Semicanonicalization.** The kept columns $Q_{ij}$ do not diagonalize the
Fock operator. Diagonalize its projection,
$F^{ij} = Q_{ij}^{\mathsf T}\,\mathrm{diag}(\varepsilon_v)\,Q_{ij}$, and
rotate, $\tilde Q_{ij} = Q_{ij} U$. This gives PNO energies
$\tilde\varepsilon^{ij}_{\tilde a}$ (`PairPnoBasis::build`,
`dlpno_ccsd_virtual.rs`), so the Fock part of the pair's equations is
diagonal again and the Jacobi update applies. The denominators are
$\tilde\Delta^{ij}_{\tilde a\tilde b} = \tilde\varepsilon^{ij}_{\tilde a}+\tilde\varepsilon^{ij}_{\tilde b}-\varepsilon_i-\varepsilon_j$
(formed as they are used, never stored).

**Iteration.** The hole–hole ladder couples pair $(i,j)$ to every pair
$(k,l)$, whose amplitude lives in a different PNO basis. Express
$t^{kl}$ in the canonical virtuals,
$\tilde Q_{kl}\tilde t^{kl}\tilde Q_{kl}^{\mathsf T}$, and project both
virtual indices onto pair $(i,j)$'s basis. With the overlap
$S^{ij,kl} = \tilde Q_{ij}^{\mathsf T}\tilde Q_{kl}$ (`pair_overlap`,
`dlpno_ccsd_kernel.rs`) this is $S^{ij,kl}\,\tilde t^{kl}\,(S^{ij,kl})^{\mathsf T}$,
and the iteration is

$$\tilde R^{ij} = \tilde V^{ij} + \sum_{k\le l} S^{ij,kl}\Big[(ik|jl)\,\tilde t^{kl} + (1-\delta_{kl})(il|jk)\,\tilde t^{kl\,\mathsf T}\Big]\,(S^{ij,kl})^{\mathsf T},\qquad
\tilde t^{ij} \leftarrow -\tilde R^{ij} / \tilde\Delta^{ij},$$

$$E_c = \sum_{i\le j} (2-\delta_{ij}) \sum_{\tilde a\tilde b} \tilde V^{ij}_{\tilde a\tilde b}\big(2\tilde t^{ij}_{\tilde a\tilde b}-\tilde t^{ij}_{\tilde b\tilde a}\big),\qquad \tilde V^{ij} = \tilde Q_{ij}^{\mathsf T}\,(ia|jb)\,\tilde Q_{ij}.$$

The second term in the bracket is the $(l,k)$ orientation of a stored pair.

> **Derivation.** Start from the spatial hh-only equations (section
> @sec:local-cc),
> $-\Delta_{ij}^{ab}t_{ij}^{ab} = (ia|jb)+\sum_{kl}(ik|jl)\,t_{kl}^{ab}$, whose
> virtual indices are spectators of the sum.
>
> 1. Fold the ordered sum onto $k\le l$: for $k<l$ the term $(l,k)$ is
>    $(il|jk)\,t_{lk}^{ab} = (il|jk)\,t_{kl}^{ba}$, the coefficient with $k,l$
>    exchanged times the transposed matrix.
> 2. Multiply by $\tilde Q_{ij}^{\mathsf T}$ and $\tilde Q_{ij}$. The Fock
>    part becomes $\varepsilon_i+\varepsilon_j-\tilde\varepsilon^{ij}_{\tilde a}-\tilde\varepsilon^{ij}_{\tilde b}$
>    because $\tilde Q_{ij}$ diagonalizes the projected virtual Fock matrix.
> 3. Insert $t^{kl} = \tilde Q_{kl}\tilde t^{kl}\tilde Q_{kl}^{\mathsf T}$;
>    each virtual index picks up one $S^{ij,kl}$.
> 4. In the energy the $(j,i)$ term equals the $(i,j)$ term under
>    $a\leftrightarrow b$, hence the weight $2-\delta_{ij}$.
>
> Step 3 is exact when $\tilde Q_{kl}$ is square; otherwise it is the
> truncation.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`, claim 10 |
> | Negative control | claim 10: the $(l,k)$ orientation without its transpose |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/dlpno_linlccd.rs::{pno_hh_ladder,dlpno_linlccd_hh}` |
> | Code test | `stage2_closed_iteration_reproduces_the_spin_orbital_solver` in `crates/ferric-cc/src/dlpno_linlccd.rs` |

**The trivial limit.** At $t_{\mathrm{cut,pno}} = 0$ every $\tilde Q_{ij}$
is square and orthogonal, so every $S^{ij,kl}$ is orthogonal, the projection
loses nothing, and the iteration reproduces `linlccd(.., Hh)`.

**Memory.** The largest object is the cache of all $S^{ij,kl}$,
$(\sum_{i\le j} n^{ij}_{\rm PNO})^2$ numbers. It and the DIIS history are held in
memory, on scratch disk or (the overlaps) recomputed, by `[memory] storage`
and the budget, with the same energy to the bit.

## DLPNO-CCSD pair screen and PNO energy {#local-cc-dlpno-ccsd-pair-screen}

**Pair lists** (`ferric_mp2`). Two criteria build the retained pairs
$i\le j$; diagonal pairs are always kept:

- distance (`pair_domains::build_pair_domains`, `pair_domains.rs`): keep
  $(i,j)$ if $|\mathbf r_i - \mathbf r_j| \le R_{\mathrm{pair}}$ (Boys
  centres, Bohr);
- estimated MP2 pair energy (`pair_energy_screen`): keep $(i,j)$ if
  $|e_{ij}| \ge T_{\mathrm{cut,pairs}}$, with
  $e_{ij} = -(2-\delta_{ij})\sum_{ab} (2(ia|jb) - (ib|ja))(ia|jb)/\Delta_{ij}^{ab}$.

$e_{ij}$ is the pair's share of the closed-shell MP2 energy (@eq:closed-shell-ri-mp2-3), with the
factor $2-\delta_{ij}$ counting the $(i,j)$ and $(j,i)$ terms of an
off-diagonal pair together.

`dlpno_ccsd::apply_pair_mask` (`dlpno_ccsd.rs`) zeroes $t_{ij}$ and $t_{ji}$
of every screened pair in the closed-shell CCSD amplitudes; with complete
domains it is the identity.

**PNO basis** (`ferric-cc/src/dlpno_ccsd_virtual.rs::pno_ccsd_energy`): the
same `pno_for_pair` criterion on the closed-shell spatial $T^{ij}$, the same
semicanonicalization, and the closed-shell energy

$$ E = \sum_{ij}\sum_{\tilde a\tilde b}\tilde\tau^{ij}_{\tilde a\tilde b}\big(2\tilde g^{ij}_{\tilde a\tilde b} - \tilde x^{ij}_{\tilde a\tilde b}\big), $$

with $g_{ab} = (ia|jb)$ and $x_{ab} = (ib|ja)$ rotated by $\tilde Q_{ij}$.
It is the energy of section @sec:closed-shell-ccsd with each pair's virtual indices in its own
basis. `dlpno_ccsd_kernel.rs` evaluates individual residual contractions in
PNO bases with $S$ inserted; a closed PNO-basis CCSD iteration does not
exist.

## DLPNO-(T) triple screen and TNOs {#local-cc-dlpno-t-triple-screen}

**Triple list** (`dlpno_ccsd_t.rs`). A banded triple $i\le j\le k$ is kept
if any two indices coincide, or else if all three pairwise Boys distances
are $\le R_{\mathrm{triple}}$ (`triple_is_retained`). The predicate depends
only on the multiset $\{i,j,k\}$, so the retained triples keep the dense
weights $m\in\{1,3,6\}$ of section @sec:triples-closed-shell-t, and

$$E_{(T)} = \tfrac13\sum_{\text{kept}} m\, f(i,j,k)$$

(`screened_triple_energy`). Only $m=6$ triples can be screened.

> **Verified equation {#eq:cc-local-triple-banding}** · the occupied banding of the triple screen
>
> On random closed-shell amplitudes and integrals, the per-triple sum
> $f(i,j,k)$ is invariant over the six orderings of its labels, and the
> $m$-weighted sum over $i\le j\le k$ divided by 3 equals the unrestricted
> sum over 3. A predicate on the multiset $\{i,j,k\}$ therefore keeps or
> drops a whole orbit of orderings, and the dense weights stay valid on the
> retained triples.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`, claims 2 and 3 |
> | Negative control | claim 5: unit weights and the spin-orbital banding |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/dlpno_ccsd_t.rs::{screened_triple_energy,triple_is_retained,occ_triple_multiplicity}` |
> | Code test | `complete_domains_reproduce_the_unrestricted_count` in `crates/ferric-cc/src/dlpno_ccsd_t.rs` |
>
> <!-- verified: id=cc.local.triple-banding; script=scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py; claim=3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/dlpno_ccsd_t.rs::{screened_triple_energy,triple_is_retained,occ_triple_multiplicity}; rust_test=ferric-cc/src/dlpno_ccsd_t.rs::complete_domains_reproduce_the_unrestricted_count; registry=ccsd-t -->

**TNOs** (`dlpno_ccsd_t_virtual.rs`). A triple needs one virtual space that
serves all three of its pairs. Each constituent pair
$(p,q)\subset\{i,j,k\}$ gets a PNO basis $P^{pq}$ at $t_{\mathrm{cut,tno}}$
(the same `pno_for_pair` criterion). The union of their spans is the range
of the projector sum

$$M^{ijk} = \sum_{(p,q)} P^{pq} P^{pq\,\mathsf T},$$

and the code takes the eigenvectors with eigenvalue $> 10^{-8}$
(`UNION_RANK_TOL`). A direction orthogonal to every $P^{pq}$ has eigenvalue
0. A direction inside the union has a positive eigenvalue, but it need not
be large: two one-dimensional subspaces at angle $\theta$ give eigenvalues
$1\pm\cos\theta$. The cut therefore drops a direction of the union only when
two PNO sets nearly coincide. The pairs are summed in sorted order, so the
basis is bit-identical for all orderings of $(i,j,k)$. The union is then
semicanonicalized as for PNOs, and the per-triple $-\sum \tilde W V/\Delta$
is evaluated with every virtual index (free and summed) projected onto that
basis (`dlpno_ccsd_t_kernel::triple_contribution_in_tno`). The kernel
returns the unweighted $f(i,j,k)$; $m$ and the divisor 3 are applied only in
`screened_triple_energy`.

**The trivial limit.** At $t_{\mathrm{cut,tno}} = 0$ every $P^{pq}$ is
square and orthogonal, $M^{ijk}$ is a multiple of the identity, every
transform is square orthogonal, and the dense $f$ is recovered.

## Trivial limits {#local-cc-trivial-limits}

Each approximation is checked first where it does nothing.

| Approximation | Trivial limit | Test |
|---|---|---|
| amplitude threshold | $\epsilon = 0$ keeps every amplitude | `crates/ferric-cc/tests/validation_linlccd_amplitude.rs` |
| DLPNO-LinLCCD(hh) | $t_{\rm cut,pno} = 0$: every $S^{ij,kl}$ orthogonal | `stage1_hh_ladder_is_exact_at_zero_truncation` in `crates/ferric-cc/src/dlpno_linlccd.rs` |
| DLPNO-CCSD pair mask | complete domains: the mask is the identity | `complete_mask_leaves_ccsd_energy_bit_identical` in `crates/ferric-cc/tests/dlpno_ccsd_energy.rs` |
| DLPNO-(T) screen | infinite cutoff: every triple kept | `screened_energy_is_identity_when_complete` in `crates/ferric-cc/src/dlpno_ccsd_t.rs` |

Each also has a test that the approximation is not inert at a finite
cutoff (`stage1_truncation_changes_the_ladder`, `screening_is_not_inert`,
`screening_changes_the_energy`). A limit test alone would pass for an
approximation that was never applied; the pair of tests rules that out.

## Numerical anchors {#local-cc-numerical-anchors}

| Quantity | Systems | Error | Test |
|---|---|---|---|
| amplitude-threshold LinLCCD at $\epsilon = 0$ vs numpy exact solves | H2O, NH3 / 6-31G, cc-pVDZ | $\le 4.4\times10^{-13}$ (drivers-only), $2.8\times10^{-13}$ (hh), $2.0\times10^{-13}$ Ha (full) | `crates/ferric-cc/tests/validation_linlccd_amplitude.rs` |
| the integral-direct path at $\epsilon = 0$ | same | $\le 3.0\times10^{-13}$ Ha | `crates/ferric-cc/tests/validation_linlccd_amplitude.rs` |
| error at finite $\epsilon$, hh | NH3 / cc-pVDZ | $+1.6\times10^{-13}$ ($10^{-6}$), $+2.7\times10^{-9}$ ($10^{-5}$), $+1.07\times10^{-5}$ Ha ($10^{-4}$) | `finite_eps_error_is_one_sided_and_monotone_nh3_ccpvdz` in `crates/ferric-cc/tests/validation_linlccd_amplitude.rs` |

The finite-$\epsilon$ errors are positive, as (@eq:cc-local-mask-error)
requires, and grow by three to four orders of magnitude per decade of
$\epsilon$ on this system.

The DLPNO pieces carry no row in the validation page: there is no
DLPNO-CCSD or DLPNO-(T) energy driver, only the screens, the PNO energy and
the kernels above.

## Sources {#local-cc-sources}

| Source | What it gives |
|---|---|
| `site/src/methods/cc.md`, "Local LinLCCD" | the user guide of the `[local]` path |
| `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py` | claims 2, 3, 6 and 7 |
| `scripts/local_amplitude_mask_sympy.py` | the error of the mask |

**Known limits (2026-11-15).** Closed shell and energy only. The PNO
iteration of DLPNO-LinLCCD(hh), the TNO union and the pair screen have no
proof script; their evidence is the trivial-limit and non-inertness tests.
No DLPNO piece has a CLI kind or a Python binding, and no speedup is claimed
for any of them.
