# Local CCD on an amplitude threshold {#local-ccd}

<!-- status: edit; registry: ccd-local -->

CCD adds to LinLCCD the ring term, in which one excited pair polarizes
another, and the four quadratic terms, in which two pair excitations act at
once. In a localized basis most of these couplings join orbitals that are far
apart. Local CCD keeps the amplitudes of the pattern that local MP2, local
dRPA and local LinLCCD use, and solves the CCD equations projected on it.

| Index | Range | Code name |
|---|---|---|
| $i, j, k, l$ | active localized occupied orbitals | `0..no` |
| $a, b, c, d$ | localized virtual orbitals | `0..nv` |
| $(ia)$ | compound pair index | `i*nv + a` |

## The equations {#local-ccd-equations}

**Start from closed-shell CCSD.** Set $t_1 = 0$ in the equations of section
@sec:closed-shell-ccsd-equations. The singles equations drop, and in the
doubles equation $\tau = t$. Localized orbitals are not canonical: $f_{ij}$
and $f_{ab}$ are full, $f_{ia}$ is zero. The Fock diagonal can no longer
be moved into a denominator, so the Fock term is

$$ F(T)_{ij}^{ab} = \sum_c\big(f_{ac}t_{ij}^{cb} + f_{bc}t_{ij}^{ac}\big) - \sum_k\big(f_{ik}t_{kj}^{ab} + f_{jk}t_{ik}^{ab}\big), \label{eq:local-ccd-fock} $$

as in local MP2 (section @sec:amplitude-lmp2).

**Compound matrices.** Every quantity with two occupied and two virtual
labels is a matrix over the pair index $(ia)$:

$$
\begin{aligned}
T_{ia,jb} &= t_{ij}^{ab}, & \tilde T_{ia,jb} &= t_{ij}^{ba}, &
V_{ia,jb} &= (ia|jb), & \tilde V_{ia,jb} &= (ib|ja), \\
J_{ia,jb} &= (ij|ab), & U &= 2T - \tilde T, &
S(X)_{ia,jb} &= X_{ib,ja}, & \mathcal P X &= X + X^{\rm T}.
\end{aligned}
$$

$\mathcal P$ is the permutation $(ia)\leftrightarrow(jb)$ of section
@sec:closed-shell-ccsd-equations, written as a transpose.

**The ring intermediates.** At $t_1 = 0$ the two-body intermediates
(@eq:cc-rccsd-two-body) are

$$
\begin{aligned}
W_{akic} &= (kc|ai) + \sum_{ld}(ld|kc)\big(t_{il}^{ad} - \tfrac12t_{il}^{da}\big) - \tfrac12\sum_{ld}(lc|kd)\,t_{il}^{ad}, \\
W_{akci} &= (ki|ac) - \tfrac12\sum_{ld}(lc|kd)\,t_{il}^{da}.
\end{aligned}
$$

Both are matrices at $[ia,kc]$. Read off each sum as a matrix product:
$\sum_{ld}t_{il}^{ad}(ld|kc) = (TV)_{ia,kc}$,
$\sum_{ld}t_{il}^{da}(ld|kc) = (\tilde TV)_{ia,kc}$ and
$(lc|kd) = \tilde V_{ld,kc}$. So

$$
\begin{aligned}
W_1 &\equiv W_{akic} = V + (T - \tfrac12\tilde T)V - \tfrac12 T\tilde V = V + \tfrac12\big(M - T\tilde V\big), \qquad M = UV, \\
W_2 &\equiv W_{akci} = J - \tfrac12\tilde T\tilde V .
\end{aligned} \label{eq:local-ccd-w}
$$

**The one-body intermediates are partial traces of $M$.** From
(@eq:cc-rccsd-one-body),
$F_{ac} = -\sum_{kld}(kc|ld)\,[2t_{kl}^{ad} - t_{kl}^{da}]$ and
$F_{ki} = \sum_{lcd}(kc|ld)\,[2t_{il}^{cd} - t_{il}^{dc}]$, so

$$ F_{ac} = -\sum_k M_{ka,kc}, \qquad F_{ki} = \sum_c M_{ic,kc}. \label{eq:local-ccd-one-body} $$

**The ring terms.** The ring sum of (@eq:cc-rccsd-doubles) is
$\sum_{kc}(2W_{akic} - W_{akci})t_{kj}^{cb} - \sum_{kc}W_{akic}t_{kj}^{bc} - \sum_{kc}W_{bkci}t_{kj}^{ac}$.
The first two pieces together are $W_1(2T - \tilde T) - W_2T$, and the third
is $S(W_2\tilde T)$. With the one-body terms,

$$ Q = \mathcal P\Big\{ F_{vv}\star T - T\star F_{oo} + W_1U - W_2T - S(W_2\tilde T)\Big\}, \label{eq:local-ccd-ring} $$

where $(F_{vv}\star T)_{ia,jb} = \sum_c F_{ac}t_{ij}^{cb}$ and
$(T\star F_{oo})_{ia,jb} = \sum_k F_{ki}t_{kj}^{ab}$.

**The ladders.** The hole-hole ladder has a bare and a dressed coefficient,
and the particle-particle ladder stays bare:

$$
\begin{aligned}
\mathrm{HH}_{ij}^{ab} &= \sum_{kl}\Big[(ki|lj) + \sum_{cd}(kc|ld)\,t_{ij}^{cd}\Big]t_{kl}^{ab}, \\
\mathrm{PP}_{ij}^{ab} &= \sum_{cd}(ac|bd)\,t_{ij}^{cd}.
\end{aligned} \label{eq:local-ccd-ladders}
$$

With a truncated pattern the hole-hole coefficient is read only for a kept
pair $(i,j)$ and a source pair $(k,l)$ whose patterns share an element
$(a,b)$: $t_{kl}^{ab}$ is zero off the pattern of $(k,l)$, and
$\mathrm{HH}_{ij}^{ab}$ is kept only on that of $(i,j)$. ferric holds $(ik|jl)$
and its dressing for those combinations only, so their memory follows the
number of kept pairs and not $N_\mathrm{occ}^4$. Nothing is screened; at
$\varepsilon = 0$ every source pair is held for every pair $i \le j$.

**The residual and the energy.**

$$ R = V + F(T) + \mathrm{HH}(T) + \mathrm{PP}(T) + Q(T) = 0, \qquad
E_c = \sum_{ia,jb}V_{ia,jb}\,U_{ia,jb}. \label{eq:local-ccd-residual} $$

Without $Q$ and the dressed part of HH this is LinLCCD (section
@sec:linlccd). The ring terms that are linear in $T$ are those with $W_1 = V$
and $W_2 = J$.

**The cost.** Five products of compound matrices carry every term beyond
LinLCCD: $UV$, $T\tilde V$, $\tilde T\tilde V$, $W_1U$, and $W_2$ with $T$
and $\tilde T$. The dressed HH coefficient adds $\sum_{cd}(kc|ld)t_{ij}^{cd}$.
These are the products local dRPA forms on its pair blocks.

> **Verified equation {#eq:local-ccd-compound}** · the compound form is closed-shell CCD in localized orbitals
>
> With symbolic amplitudes and integrals, the ring part (@eq:local-ccd-ring)
> equals the ring terms of the closed-shell intermediates at $t_1 = 0$. With
> random non-diagonal $f_{oo}$ and $f_{vv}$, the residual
> (@eq:local-ccd-residual) equals the brute-force projection
> $\langle\Phi_{ij}^{ab}|e^{-\hat T_2}\hat He^{\hat T_2}|\Phi_0\rangle$ and the
> energy equals the brute-force energy.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_local_ccd_sympy.py`, checks `symbolic-ring`, `residual`, `energy` |
> | Negative control | the runner's mutations: the $\tfrac12$ of $W_1$, the sign of $W_2$ and of $F_{vv}$, the labels of the HH dressing, the 2 of $U$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/ccsd_closed_shell.rs::{ccsd_closed_shell}` |
> | Code test | `ccsd_spin_adapted_matches_df_reference` in `crates/ferric-cc/tests/validation_cc.rs` |
>
> <!-- verified: id=cc.local-ccd.compound; script=scripts/cc_local_ccd_sympy.py; claim=residual; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/ccsd_closed_shell.rs::{ccsd_closed_shell}; rust_test=ferric-cc/tests/validation_cc.rs::ccsd_spin_adapted_matches_df_reference; registry=ccd-local -->

## The mask {#local-ccd-mask}

The pattern keeps $(i,a,j,b)$ under the test of local MP2,

$$ |(ia|jb)| > \epsilon \quad\text{or}\quad |(ib|ja)| > \epsilon, $$

with the Fock-propagated screen and the smooth cutoff of section
@sec:lmp2-smooth-cutoff. It is closed under $(ia)\leftrightarrow(jb)$ and
under $a\leftrightarrow b$. Let $P$ project on it. Local CCD solves

$$ P\,R(PT) = 0, \qquad E_c = \sum V\,U \text{ over the pattern.} \label{eq:local-ccd-masked} $$

$R$ keeps $R_{ia,jb} = R_{jb,ia}$ on a swap-closed pattern, so the projected
equations are as many as the unknowns (check `mask-symmetry` of the script).
At $\epsilon = 0$ the pattern is complete and these are the canonical CCD
equations in a rotated basis, so the energy is the canonical CCD energy. That
holds on the in-core route. The direct route (section @sec:local-ccd-direct)
has maps of its own, and they stay active at $\epsilon = 0$.

## Pair domains for the intermediates {#local-ccd-domains}

The mask acts on the amplitudes and the residual. The intermediates of
@eq:local-ccd-w and @eq:local-ccd-one-body are products of pair blocks, and
their own blocks are kept on pair domains: the virtual orbitals $a$ for which
the pair $(i,k)$ holds any amplitude of the pattern. The products then run
block by block over the intermediate orbital, as in local MP2 and local dRPA.
This is a second approximation, separate from the mask, and it vanishes with
it: at $\epsilon = 0$ every domain is complete.

Under the smooth cutoff a virtual orbital enters a domain with the union of the
weights of its amplitudes,

$$ w_a^{(ik)} = 1 - \prod_{b}\big(1 - w_{iakb}\big)\big(1 - w_{ibka}\big), $$

and the intermediate blocks carry that weight. It is 0 for a virtual with no
amplitude, 1 as soon as one amplitude has weight 1, and as smooth in the
geometry as the amplitude weights, so the energy does not step when a domain
grows. The largest weight in its place would put a kink in the energy where two
weights cross. `ferric-cc/src/ccd_amplitude.rs::{amplitude_ccd}` runs
these equations; `crates/ferric-cc/tests/ccd_amplitude.rs` holds the
canonical limit and the scan.

## Integral-direct route {#local-ccd-direct}

The direct route never forms the global $(P|ia)$, $(P|ab)$ or AO three-index
tensors. The pattern and $V$ on it come from the per-occupied strips of direct
local MP2, $(ik|jl)$ from a pass over the occupied orbitals, and each pair's
$(ia|jb)$, $(ij|ab)$ and $(ac|bd)$ from one fit in the auxiliary functions
within a radius of its two occupied orbitals. This fit is a further
approximation; it goes to the global RI as the radius grows. The virtual
radius, the AO tail and the Schwarz skip of direct local MP2 act here too. So
$\epsilon = 0$ gives the canonical CCD energy only when all four truncate and
screen nothing; with any of them active the certificate is not graded.

The ladder block is not stored. With $V_{DD} = LL^{\mathsf T}$ over the auxiliary
functions $D$ of the fit,

$$ (ac|bd) \approx \sum_R B^R_{ac} B^R_{bd}, \qquad B^R_{ac} = \sum_{P \in D} (L^{-1})_{RP}\,(P|ac). $$

$B$ depends on a pair only through $D$, so it is kept once for all pairs with
the same $D$, one row per unordered couple $\{a,c\}$ that one of them reads.
A pair holds the row numbers of its couples and gathers them each time the
ladder is applied. $(ac|bd)$ is not formed either. The sum is reordered as

$$ \mathrm{PP}_{ij}^{ab} = \sum_{Rd} Y_{a,Rd}\,B^R_{bd}, \qquad Y_{a,Rd} = \sum_c B^R_{ac}\,t_{ij}^{cd}, $$

which is two matrix products for each run of 64 auxiliary functions. A pair
with $n$ virtuals then takes $2N n^3$ multiply-adds for $N$ fit functions,
instead of $(N+1)\,n^4$, and a worker holds $3\cdot 64\,n^2$ numbers of
factors and intermediate instead of $n^4$ of block. The run length is fixed,
so it depends on neither the thread count nor the memory budget. The in-core
route applies its whitened $B_{vv}$ the same way, with the global auxiliary
basis. Local LinLCCD stores and applies its ladders the same way.

The factors $B$ are in memory when the memory budget holds them beside the rest
of the solve. Otherwise they are written to scratch disk, one row per fit
domain, and each iteration reads them back a panel of domains at a time; the
numbers read are the numbers written, so the energy does not depend on where
they are. `[memory] storage` can ask for either place, and `local["pp_factors"]`
says which one the run used. The run is refused only when the budget does not
hold it with the factors on disk either.
`ferric-cc/src/ccd_amplitude.rs::{amplitude_ccd_direct_on}`,
`ferric-mp2/src/lmp2_direct.rs::{PpFitted}`.

## What is proven and what is not {#local-ccd-proven}

The box covers the equations. It does not say how large the error is at
$\epsilon > 0$. The CCD residual is not linear, so the positive-definite
error identity of local LinLCCD (section @sec:local-cc-mask-error) does not
carry over, and the sign of the mask error is not fixed.
