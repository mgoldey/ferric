# Unrestricted CCSD and CCSD(T) {#uccsd}

<!-- status: ready; registry: u-ccsd, u-ccsd-t, u-ccsd-update-amps -->

In an open-shell molecule the α and β electrons feel different exchange
fields, and a UHF reference gives them different orbitals, so the
closed-shell spin adaptation of sections @sec:closed-shell-ccsd and @sec:triples does not apply. Spin
is still conserved: a spin-orbital amplitude vanishes unless each
electron keeps its spin. The spin-blocked solver keeps only the five nonzero
amplitude blocks and the integral blocks they touch. The CLI kinds `ccsd`
and `ccsd(t)`, and Python `run_ccsd` and `run_ccsd_t`, take this route for a
molecule with multiplicity > 1.

The spin-orbital solver of sections @sec:ccd-ccsd-spin-orbital and @sec:triples is the cross-check. Fed
the same UHF orbitals as one α-then-β spin-orbital space, it has no spin
bookkeeping at all. The section derives the blocks (@sec:uccsd-equations) and the
residual (@sec:uccsd-update-amps), lays out the loop (@sec:uccsd-algorithm) and lists what is anchored (@sec:uccsd-numerical-anchors).

| Symbol | Meaning | Code name |
|---|---|---|
| $i,j,a,b$ | α occupied, α virtual | lower case in `ein` specs |
| $I,J,A,B$ | β occupied, β virtual | upper case in `ein` specs |
| $t_i^a$, $t_I^A$ | singles per spin | `t1a`, `t1b` |
| $t_{ij}^{ab}$, $t_{IJ}^{AB}$ | same-spin doubles, antisymmetric in each pair | `t2aa`, `t2bb` |
| $t_{iJ}^{aB}$ | opposite-spin doubles, $t_{i\alpha J\beta}^{a\alpha B\beta}$ | `t2ab` |
| $B^P_{pq,\sigma}$ | dressed RI factors of spin $\sigma$ | `URiBlocks` |
| $n_\beta$ | number of β occupied indices in a (T) triple | class aaa, aab, abb, bbb |
| $w(n_\beta)$ | (T) class weight | `CLASS_WEIGHTS` |

| Entry point | Location |
|---|---|
| Rust | `ferric-cc/src/u_ccsd.rs::u_ccsd`, `ferric-cc/src/u_ccsd_t.rs::u_ccsd_t` |
| Cross-check | `ferric-cc/src/ccsd.rs::ccsd_uhf_spin_orbital`, `ferric-cc/src/ccsd_t.rs::ccsd_t_uhf_spin_orbital` |
| CLI | `method.kind = "ccsd"` or `"ccsd(t)"` with `multiplicity > 1`, `task = "energy"` |
| Python | `run_ccsd`, `run_ccsd_t` (open-shell molecule) |

## The equations {#uccsd-equations}

**The amplitude blocks.** With lower-case indices α and upper-case β, the
nonzero amplitudes are

$$t_i^a,\quad t_I^A,\quad t_{ij}^{ab},\quad t_{iJ}^{aB} = t_{i\alpha J\beta}^{a\alpha B\beta},\quad t_{IJ}^{AB}.$$

`t2aa` and `t2bb` are antisymmetric in $(i,j)$ and in $(a,b)$. These are
PySCF's `uccsd` conventions. The other mixed-spin spin-orbital elements
follow from antisymmetry: swapping the two particle labels, or the two hole
labels, changes the sign.

| spins of $(q,r,s,e)$ | $t_{qr}^{se}$ |
|---|---|
| $\alpha\alpha\alpha\alpha$ | $t_{qr}^{se}$ (`t2aa`) |
| $\beta\beta\beta\beta$ | $t_{QR}^{SE}$ (`t2bb`) |
| $\alpha\beta\alpha\beta$ | $t_{qR}^{sE}$ |
| $\alpha\beta\beta\alpha$ | $-t_{qR}^{eS}$ |
| $\beta\alpha\alpha\beta$ | $-t_{rQ}^{sE}$ |
| $\beta\alpha\beta\alpha$ | $t_{rQ}^{eS}$ |

Every other spin pattern is zero.

**Integrals.** Each spin has its own dressed RI factors $B^P_{pq,\sigma}$
over its active occupied and virtual orbitals (`URiBlocks`), so $(pq|rs)$
with $p,q$ of spin $\sigma$ and $r,s$ of spin $\tau$ is
$\sum_P B^P_{pq,\sigma}B^P_{rs,\tau}$. A chemist integral is zero unless each
bra and each ket pair shares a spin, and

$$\langle pq\|rs\rangle = (pr|qs)\,\delta_{\sigma_p\sigma_r}\delta_{\sigma_q\sigma_s} - (ps|qr)\,\delta_{\sigma_p\sigma_s}\delta_{\sigma_q\sigma_r} .$$

`UEris` holds the blocks of PySCF's `_ChemistsERIs` for UCCSD with at most two
virtual indices. The four $(kd|ac)$ blocks and the three pp-ladder blocks go
through the tensor store (@sec:uccsd-algorithm). The Fock matrix is taken as
diagonal with $f_{ia} = 0$, which holds at a UHF stationary point only.

**Amplitude equations.** The residuals are the spin-orbital CCSD residuals
of section @sec:ccd-ccsd-spin-orbital with every index restricted to the spin-allowed blocks.
`update_amps` evaluates them in the factorization of PySCF
`uccsd.update_amps` (with $f_{ia}=0$). Section @sec:uccsd-update-amps derives
that factorization block by block. The update is $t \leftarrow r/(-\Delta)$
with the per-spin denominators, and DIIS runs on all five blocks jointly.

**Energy.** With $\tau_{ij}^{ab} = t_{ij}^{ab} + t_i^at_j^b - t_j^at_i^b$
the spin-orbital energy $\tfrac14\sum\langle ij\|ab\rangle\tau_{ij}^{ab}$
splits by the spins of $(i,j)$. For two α electrons the integral is
$(ia|jb)-(ib|ja)$, and its antisymmetry in $a,b$ turns the two singles
products of $\tau$ into twice one of them. For one α and one β electron the
exchange half is zero, and the four spin orderings
($i\alpha J\beta$ or $J\beta i\alpha$, times the two placements of $a,B$)
each give a quarter of the same sum:

$$
\begin{aligned}
E_{\alpha\alpha} &= \tfrac14\sum_{ijab}\big[(ia|jb)-(ib|ja)\big]t_{ij}^{ab}
 + \tfrac12\sum_{ijab}\big[(ia|jb)-(ib|ja)\big]t_i^at_j^b, \\
E_{\alpha\beta} &= \sum_{iJaB}(ia|JB)\big(t_{iJ}^{aB} + t_i^at_J^B\big),
\end{aligned}
$$

and $E_{\beta\beta}$ is $E_{\alpha\alpha}$ with β blocks. The αβ term
already counts both $(i\alpha,J\beta)$ and $(J\beta,i\alpha)$ orderings.

<!-- excerpt: ferric-cc/src/u_ccsd.rs::energy -->
```rust
    let same = |t1: &ArrayD<f64>, t2: &ArrayD<f64>, ovov: &ArrayD<f64>| {
        0.25 * ein0("ijab,iajb->", &[t2, ovov]) - 0.25 * ein0("ijab,ibja->", &[t2, ovov])
            + 0.5 * ein0("ia,jb,iajb->", &[t1, t1, ovov])
            - 0.5 * ein0("ia,jb,ibja->", &[t1, t1, ovov])
    };
    let e_aa = same(&t.t1a, &t.t2aa, &e.ovov);
    let e_bb = same(&t.t1b, &t.t2bb, &e.ovov_b);
    let e_ab = ein0("iJaB,iaJB->", &[&t.t2ab, &e.ov_ov])
        + ein0("ia,JB,iaJB->", &[&t.t1a, &t.t1b, &e.ov_ov]);
```

- `same` is $E_{\alpha\alpha}$ term by term, applied once to the α blocks
  and once to the β blocks.
- `ovov` holds $(ia|jb)$ at `[i,a,j,b]`; the spec `ibja` reads the same
  block as $(ib|ja)$ without a transpose.
- `ov_ov` is the mixed block $(ia|JB)$, $\sum_P B^P_{ia,\alpha}B^P_{JB,\beta}$.

> **Verified equation {#eq:cc-u-energy-split}** · the CCSD energy split
>
> $E_{\alpha\alpha} + E_{\alpha\beta} + E_{\beta\beta}$, with the
> $\alpha\beta$ term counting both spin orderings once, equals the dense
> spin-orbital $\tfrac14\sum\langle ij\|ab\rangle\tau_{ij}^{ab}$ on the same
> random blocks. Claim 4 checks the closed-shell limit: RHF orbitals for
> both spins give $E_{\alpha\alpha} = E_{\beta\beta}$, aaa $=$ bbb and
> aab $=$ abb.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_uccsd_spin_blocks_sympy.py`, claims 3 and 4 |
> | Negative control | claim 5 (a dropped exchange term, a dropped $t_I^A$); the runner's mutation dropping the same-spin exchange term |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/u_ccsd.rs::{energy,update_amps,u_ccsd}` |
> | Code test | `closed_shell_through_uhf_matches_closed_shell` in `crates/ferric-cc/tests/uccsd_anchors.rs` |
>
> <!-- verified: id=cc.u.energy-split; script=scripts/cc_uccsd_spin_blocks_sympy.py; claim=3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/u_ccsd.rs::{energy,update_amps,u_ccsd}; rust_test=ferric-cc/tests/uccsd_anchors.rs::closed_shell_through_uhf_matches_closed_shell; registry=u-ccsd -->

**(T).** `u_ccsd_t` evaluates the spin-orbital formula of section @sec:triples-spin-orbital-t on
the spin blocks. The summand $f = (W+V)W/\Delta$ is invariant under any
permutation of $(i,j,k)$ and, separately, any permutation of $(a,b,c)$. It
vanishes unless the occupied and virtual triples carry the same spins, and
unless $i,j,k$ are distinct. Classify the occupied triple by its number of β
indices, $n_\beta = 0,1,2,3$ (classes aaa, aab, abb, bbb). For each class
the loop visits canonical occupied triples ($i<j<k$ within one spin) and one
canonical virtual spin layout (α positions first), with each same-spin
virtual index running over its full range:

| class | occupied loop | virtual layout | weight |
|---|---|---|---|
| aaa | $i<j<k$ | $(\alpha,\alpha,\alpha)$ | $1/6$ |
| aab | $i<j$, $K$ | $(\alpha,\alpha,\beta)$ | $1/2$ |
| abb | $i$, $J<K$ | $(\alpha,\beta,\beta)$ | $1/2$ |
| bbb | $I<J<K$ | $(\beta,\beta,\beta)$ | $1/6$ |

**The weights.** Count how many terms of the fully ordered sum each visited
term stands for. A canonical occupied triple stands for its $3!$ orderings.
The virtual labels already run over their full ranges within each spin, so
they cover the orderings among same-spin positions; what the canonical
layout does not cover is where the $n_\beta$ β labels sit among the three
positions, $\binom{3}{n_\beta}$ choices. The fully ordered sum carries
$\tfrac1{36}$, so

$$w(n_\beta) = \frac{3!\binom{3}{n_\beta}}{36},$$

which is $\tfrac{6}{36} = \tfrac16$ for aaa and bbb and $\tfrac{18}{36} = \tfrac12$
for aab and abb. Then $E_{(T)} = -\sum_{\text{class}} w \sum_{\text{canonical}} (W+V)W/\Delta$.
The closed-shell check: with RHF orbitals for both spins, aaa $=$ bbb and
aab $=$ abb.

The constant in `ferric-cc/src/u_ccsd_t.rs::CLASS_WEIGHTS`, in class order
aaa, aab, abb, bbb:

```rust
pub(crate) const CLASS_WEIGHTS: [f64; 4] = [1.0 / 6.0, 0.5, 0.5, 1.0 / 6.0];
```

For each occupied triple the kernel builds $W$ and $V$ of section
@sec:triples block by block: a
term enters only when the spins of its $t_2$ element (table above) and its
integral both match, and $P(i/jk)P(a/bc)$ acts on the three occupied labels
and on the three virtual positions with their spins. The loop runs over
canonical triples of all four classes in parallel and folds them serially in
a fixed order. The class energies are reported.

> **Verified equation {#eq:cc-ut-class-weights}** · the (T) class weights
>
> $w(n_\beta) = 3!\binom{3}{n_\beta}/36$ is $1/6, 1/2, 1/2, 1/6$. A
> brute-force count of ordered spin-orbital triples equals the sum over
> classes of canonical triples times $3!\binom{3}{n_\beta}$.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_uccsd_spin_blocks_sympy.py`, claim 1 |
> | Negative control | claim 5 (an aab weight of $1/6$ fails); the runner's mutation `W_AAB = 1.0 / 6.0` |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/u_ccsd_t.rs::{CLASS_WEIGHTS,u_ccsd_t}` |
> | Code test | `oh_spin_blocked_matches_spin_orbital` in `crates/ferric-cc/tests/uccsd_anchors.rs` (each class against the spin-orbital (T)) |
>
> <!-- verified: id=cc.ut.class-weights; script=scripts/cc_uccsd_spin_blocks_sympy.py; claim=1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/u_ccsd_t.rs::{CLASS_WEIGHTS,u_ccsd_t}; rust_test=ferric-cc/tests/uccsd_anchors.rs::oh_spin_blocked_matches_spin_orbital; registry=u-ccsd-t -->

> **Verified equation {#eq:cc-ut-classes}** · spin-blocked (T) per class
>
> On random spin-blocked amplitudes and per-spin RI factors with unequal α
> and β spaces ($n_o = 4, 3$; $n_v = 3, 4$), the spin-blocked (T) of each
> class, built with the $t_2$ sign table, equals the dense spin-orbital (T)
> restricted to that class, to $1.2\times10^{-16}$ relative. Every class is
> nonzero on these sizes.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_uccsd_spin_blocks_sympy.py`, claim 2 |
> | Negative control | claim 5; the runner's mutations: aab weight $1/6$, a dropped sign in the $t_2$ table |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/u_ccsd_t.rs::u_ccsd_t` |
> | Code test | `nh2_spin_blocked_matches_spin_orbital` in `crates/ferric-cc/tests/uccsd_anchors.rs` |
>
> <!-- verified: id=cc.ut.classes; script=scripts/cc_uccsd_spin_blocks_sympy.py; claim=2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/u_ccsd_t.rs::u_ccsd_t; rust_test=ferric-cc/tests/uccsd_anchors.rs::nh2_spin_blocked_matches_spin_orbital; registry=u-ccsd-t -->

The spin blocks and the (T) classes on the OH doublet in cc-pVDZ with a UHF
reference, from the `4cd32d995` build. The three CCSD blocks add up to the
correlation energy and the four weighted classes to $E_{(T)}$:

```python
# OH doublet / cc-pVDZ: UCCSD(T) on a UHF reference, with the CCSD energy split
# into aa / ab / bb and the (T) energy into its four classes (already weighted
# by CLASS_WEIGHTS); the parts sum to the totals.
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/oh.xyz", charge=0, multiplicity=2)
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")
r = ferric.run_ccsd_t(mol, bs, aux)
s = r.spin_components
print("reference:", r.reference)
print(f"E_aa + E_ab + E_bb = {s['e_aa']:.10f} + {s['e_ab']:.10f} + {s['e_bb']:.10f}"
      f" = {s['e_aa'] + s['e_ab'] + s['e_bb']:.10f}  (E_c = {r.correlation_energy:.10f})")
t = [s[k] for k in ("t_aaa", "t_aab", "t_abb", "t_bbb")]
print("(T) classes aaa, aab, abb, bbb:", ", ".join(f"{x:.3e}" for x in t))
print(f"sum = {sum(t):.10f}  (E_(T) = {r.t_correction:.10f})")
```

```text
UCCSD converged in 14 iterations. E_corr = -0.1656309503 (last step 8.6e-9)
reference: uhf
E_aa + E_ab + E_bb = -0.0239666105 + -0.1307179709 + -0.0109463689 = -0.1656309503  (E_c = -0.1656309503)
(T) classes aaa, aab, abb, bbb: -4.003e-05, -1.033e-03, -6.709e-04, -9.353e-06
sum = -0.0017530834  (E_(T) = -0.0017530834)
```

**Frozen core.** `frozen_core` drops the lowest `frozen_core` orbitals of
each spin, as `rimp2::active_occ` does for U-RI-MP2.

**Two limits.**

- Closed-shell molecule, RHF orbitals given to both spins: $t_{ij}^{ab}$
  (`t2aa`) $= t_{iJ}^{aB} - t_{iJ}^{bA}$, the same-spin block of section
  @sec:closed-shell-ccsd. Then $E_{\alpha\alpha} = E_{\beta\beta}$, aaa $=$ bbb and
  aab $=$ abb, and the CCSD energy, $t_{iJ}^{aB}$ and $E_{(T)}$ equal those
  of `ccsd_closed_shell` and `ccsd_t_closed_shell`.
- On the same UHF orbitals, the spin-orbital solver of `ccsd.rs` and
  `ccsd_t.rs`, fed the α-then-β spin-orbital space
  (`ccsd_uhf_spin_orbital`, `ccsd_t_uhf_spin_orbital`), has no spin
  bookkeeping and must give the same amplitudes, energy and (T) classes.

**What the proofs cover.** `scripts/cc_uccsd_spin_blocks_sympy.py` proves
the class weights with sympy and a brute-force count (claim 1). On random
spin-blocked amplitudes and per-spin RI factors with unequal α and β spaces
it checks that the transcribed spin-blocked (T) equals the dense
spin-orbital (T) per class (claim 2), that the energy split above equals the
dense spin-orbital energy (claim 3) and the closed-shell limit (claim 4).
Claim 5 shows that an aab weight of $1/6$, a wrong sign in the $t_2$ table,
swapped α/β virtual energies, a dropped $t_I^A$ and a dropped exchange term
each fail. `scripts/cc_uccsd_update_amps_sympy.py` proves the `update_amps`
residual (section @sec:uccsd-update-amps). In Rust, `tests/uccsd_anchors.rs`
runs both limits above and `tests/validation_uccsd.rs` compares with PySCF
DF-UCCSD and UCCSD(T). The two Rust solvers share the per-spin RI factors
and orbital energies, so a fault in those inputs is caught only by the PySCF
comparison.

## The residual, spin block by spin block {#uccsd-update-amps}

`ferric-cc/src/u_ccsd.rs::update_amps` evaluates the residuals $r$ of section
@sec:ccd-ccsd-spin-orbital without ever forming a spin-orbital tensor. This section goes from
the spin-orbital form to the coded form in four steps: the spin sums, the
one-body intermediates, the ring intermediates, and the ladders. Same-spin
integrals keep the notation $\langle pq\|rs\rangle$. Opposite-spin ones are
chemist integrals $(pq|RS)$. Every equation has a partner with α and β
exchanged, which is not repeated.

### Two rules for the spin sums {#uccsd-spin-sums}

Take a spin-orbital sum over an index pair, such as
$\tfrac12\sum_{ef}\tau_{ij}^{ef}\langle mn\|ef\rangle$.

- **Same-spin pair.** Both $e$ and $f$ run over one spin and the factor stays
  $\tfrac12$.
- **Mixed pair.** Two placements contribute, $(e, F)$ and $(F, e)$. Exchanging
  both the amplitude's and the integral's last two labels changes the sign
  twice, so the placements are equal and $\tfrac12$ becomes 1. Only the direct
  integral survives, since the exchange integral $(mF|Ne)$ is zero.

The spin table above gives the sign of each amplitude. The two dressed
amplitudes become

$$ \tau_{iJ}^{aB} = t_{iJ}^{aB} + t_i^at_J^B, \qquad \tilde\tau_{iJ}^{aB} = t_{iJ}^{aB} + \tfrac12t_i^at_J^B , $$

because $t_J^a = 0$ removes the exchange product.

### The one-body intermediates {#uccsd-f-blocks}

Apply the rules to $F_{mi}$, $F_{ae}$ and $F_{me}$ with all free indices α:

$$ \begin{aligned}
F_{mi} ={}& \sum_{ne}t_n^e\langle mn\|ie\rangle + \sum_{NE}t_N^E(mi|NE) + \tfrac12\sum_{nef}\tilde\tau_{in}^{ef}\langle mn\|ef\rangle + \sum_{NeF}\tilde\tau_{iN}^{eF}(me|NF),\\
F_{ae} ={}& \sum_{mf}t_m^f\langle ma\|fe\rangle + \sum_{MF}t_M^F(MF|ae) - \tfrac12\sum_{mnf}\tilde\tau_{mn}^{af}\langle mn\|ef\rangle - \sum_{mNF}\tilde\tau_{mN}^{aF}(me|NF),\\
F_{me} ={}& \sum_{nf}t_n^f\langle mn\|ef\rangle + \sum_{NF}t_N^F(me|NF).
\end{aligned} \label{eq:uccsd-f-blocks} $$

A one-body quantity conserves spin, so $F_{mI}$, $F_{aE}$ and $F_{mE}$ are
zero.

### The six ring blocks {#uccsd-w-blocks}

The ring vertex $W_{mbej}$ takes a particle–hole pair $(e, m)$ into a pair
$(b, j)$. It conserves spin, which leaves six patterns. In two of them all
four spins agree. In two more, $(m, e)$ share one spin and $(b, j)$ the other:
the pair moves from one spin to the other through a direct integral. In the
last two, $(m, j)$ share a spin and $(b, e)$ the other: the pair itself is
spin-flipped, and only an exchange integral connects it.

$$ \begin{aligned}
W_{mbej} ={}& \langle mb\|ej\rangle + \sum_ft_j^f\langle mb\|ef\rangle - \sum_nt_n^b\langle mn\|ej\rangle \\
 &- \sum_{nf}\big(\tfrac12t_{jn}^{fb} + t_j^ft_n^b\big)\langle mn\|ef\rangle + \tfrac12\sum_{NF}t_{jN}^{bF}(me|NF),\\
W_{mBeJ} ={}& (me|JB) + \sum_Ft_J^F(me|BF) - \sum_Nt_N^B(me|NJ) \\
 &- \sum_{NF}\big(\tfrac12t_{JN}^{FB} + t_J^Ft_N^B\big)(me|NF) + \tfrac12\sum_{nf}t_{nJ}^{fB}\langle mn\|ef\rangle,\\
W_{mBEj} ={}& -(mj|BE) - \sum_ft_j^f(mf|BE) + \sum_Nt_N^B(mj|NE) \\
 &+ \sum_{fN}\big(\tfrac12t_{jN}^{fB} + t_j^ft_N^B\big)(mf|NE).
\end{aligned} \label{eq:uccsd-w-blocks} $$

Where do the signs of the last terms come from? In $W_{mbej}$ the term
$-\tfrac12t_{jn}^{fb}\langle mn\|ef\rangle$ also runs over a β pair $(N, F)$. The
amplitude $t_{jN}^{Fb}$ has the spins $\alpha\beta\beta\alpha$, which the table
gives as $-t_{jN}^{bF}$, so the term is $+\tfrac12t_{jN}^{bF}(me|NF)$. The same
row of the table makes the last sum of $W_{mBeJ}$ positive. In $W_{mBEj}$ every
integral is an exchange one, $\langle mB\|Ej\rangle = -(mj|BE)$, and the whole
block changes sign. There is a single sum over pairs $(f, N)$, and the
$\tfrac12$ stays: $nf$ is not a pair of like indices, so nothing is counted
twice.

| Block | Spins of $(m,b,e,j)$ | Code name |
|---|---|---|
| $W_{mbej}$ | $\alpha\alpha\alpha\alpha$ | `wovvo` |
| $W_{MBEJ}$ | $\beta\beta\beta\beta$ | `w_ovvo_b` |
| $W_{mBeJ}$ | $\alpha\beta\alpha\beta$ | `wo_vv_o` |
| $W_{mBEj}$ | $\alpha\beta\beta\alpha$ | `wo_vvo_x` |
| $W_{MbEj}$ | $\beta\alpha\beta\alpha$ | `w_ovv_o` |
| $W_{MbeJ}$ | $\beta\alpha\alpha\beta$ | `w_ovvo_x` |

### The ladders {#uccsd-ladders}

The two spin-orbital ladders are $\tfrac12\sum\tau_{mn}^{ab}W_{mnij}$ and
$\tfrac12\sum\tau_{ij}^{ef}W_{abef}$. Each $W$ holds the same quartic piece with
a factor $\tfrac14$, and $\tfrac12\cdot\tfrac14 + \tfrac12\cdot\tfrac14 = \tfrac12\cdot\tfrac12$.
The code puts both into the hole ladder:

$$ \begin{aligned}
\bar W_{mnij} &= \langle mn\|ij\rangle + P(ij)\sum_et_j^e\langle mn\|ie\rangle + \tfrac12\sum_{ef}\tau_{ij}^{ef}\langle mn\|ef\rangle,\\
\bar W_{mNiJ} &= (mi|NJ) + \sum_Et_J^E(mi|NE) + \sum_et_i^e(me|NJ) + \sum_{eF}\tau_{iJ}^{eF}(me|NF).
\end{aligned} \label{eq:uccsd-hole-ladder} $$

The particle ladder is then left with bare integrals, which come straight
from the store, and the singles term of $W_{abef}$. That term needs one more
$n_o^3n_v^3$ sum over the $(kd|ac)$ blocks:

$$ L_{ij}^{ab} = \sum_{m<n}\tau_{mn}^{ab}\bar W_{mnij} + \sum_{e<f}\langle ab\|ef\rangle\tau_{ij}^{ef} - \tfrac12P(ab)\sum_{mef}t_m^b\langle am\|ef\rangle\tau_{ij}^{ef}, $$

$$ L_{iJ}^{aB} = \sum_{mN}\tau_{mN}^{aB}\bar W_{mNiJ} + \sum_{eF}(ae|BF)\tau_{iJ}^{eF} - \sum_{meF}t_m^a(me|BF)\tau_{iJ}^{eF} - \sum_{MeF}t_M^B(ae|MF)\tau_{iJ}^{eF} . $$

The sums over $m<n$ and $e<f$ replace $\tfrac12$ of the full ones, since both
factors are antisymmetric. `ferric-cc/src/u_ccsd.rs::strict_hole_operand` forms
$\bar W_{mnij}$ on the strict pairs.

### The residuals {#uccsd-residual-blocks}

Collect the terms. For the singles,

$$ \begin{aligned}
r_i^a ={}& \sum_et_i^eF_{ae} - \sum_mt_m^aF_{mi} + \sum_{me}t_{im}^{ae}F_{me} + \sum_{ME}t_{iM}^{aE}F_{ME} - \sum_{nf}t_n^f\langle na\|if\rangle + \sum_{NF}t_N^F(ia|NF) \\
 &- \tfrac12\sum_{mef}t_{im}^{ef}\langle ma\|ef\rangle + \sum_{MeF}t_{iM}^{eF}(ae|MF) - \tfrac12\sum_{mne}t_{mn}^{ae}\langle nm\|ei\rangle - \sum_{nME}t_{nM}^{aE}(ni|ME) .
\end{aligned} \label{eq:uccsd-r1} $$

For the doubles write $\check F_{be} = F_{be} - \tfrac12\sum_mt_m^bF_{me}$ and
$\check F_{mj} = F_{mj} + \tfrac12\sum_et_j^eF_{me}$. The same-spin block is

$$ \begin{aligned}
r_{ij}^{ab} ={}& \langle ij\|ab\rangle + P(ab)\sum_et_{ij}^{ae}\check F_{be} - P(ij)\sum_mt_{im}^{ab}\check F_{mj} + L_{ij}^{ab} \\
 &+ P(ij)P(ab)\Big[\sum_{me}t_{im}^{ae}W_{mbej} + \sum_{ME}t_{iM}^{aE}W_{MbEj} - \sum_{me}t_i^et_m^a\langle mb\|ej\rangle\Big] \\
 &+ P(ij)\sum_et_i^e\langle ab\|ej\rangle - P(ab)\sum_mt_m^a\langle mb\|ij\rangle ,
\end{aligned} \label{eq:uccsd-r2-same} $$

with one extra ring, in which the intermediate pair $(M, E)$ has the other
spin. In the mixed block the antisymmetrizer $P(ij)P(ab)$ no longer maps the
block onto itself. Its four images are four different contractions, and two
of them allow both spins for the pair in between. That gives six rings:

$$ \begin{aligned}
r_{iJ}^{aB} ={}& (ia|JB) + \sum_Et_{iJ}^{aE}\check F_{BE} + \sum_et_{iJ}^{eB}\check F_{ae} - \sum_Mt_{iM}^{aB}\check F_{MJ} - \sum_mt_{mJ}^{aB}\check F_{mi} + L_{iJ}^{aB} \\
 &+ \sum_{me}t_{im}^{ae}W_{mBeJ} + \sum_{ME}t_{iM}^{aE}W_{MBEJ} + \sum_{Me}t_{iM}^{eB}W_{MaeJ} \\
 &+ \sum_{ME}t_{JM}^{BE}W_{MaEi} + \sum_{me}t_{mJ}^{eB}W_{maei} + \sum_{mE}t_{mJ}^{aE}W_{mBEi} \\
 &- \sum_mt_m^a\Big[\sum_et_i^e(me|JB) + \sum_Et_J^E(mi|BE)\Big] - \sum_Mt_M^B\Big[\sum_Et_J^E(ia|ME) + \sum_et_i^e(MJ|ae)\Big] \\
 &+ \sum_et_i^e(ae|JB) + \sum_Et_J^E(ia|BE) - \sum_mt_m^a(mi|JB) - \sum_Mt_M^B(ia|MJ) .
\end{aligned} \label{eq:uccsd-r2-mixed} $$

The six rings in the code, in the order of the equation:

<!-- excerpt: ferric-cc/src/u_ccsd.rs::update_amps -->
```rust
u2ab += &ein("imae,mBeJ->iJaB", &[t2aa, &wo_vv_o]);   // t_im^ae W_mBeJ
u2ab += &ein("iMaE,MBEJ->iJaB", &[t2ab, &w_ovvo_b]);  // t_iM^aE W_MBEJ
u2ab += &ein("iMeA,MbeJ->iJbA", &[t2ab, &w_ovvo_x]);  // t_iM^eB W_MaeJ
u2ab += &ein("IMAE,MbEj->jIbA", &[t2bb, &w_ovv_o]);   // t_JM^BE W_MaEi
u2ab += &ein("mIeA,mbej->jIbA", &[t2ab, &wovvo]);     // t_mJ^eB W_maei
u2ab += &ein("mIaE,mBEj->jIaB", &[t2ab, &wo_vvo_x]);  // t_mJ^aE W_mBEi
```

- **Same-spin prefactors.** The code collects `u2aa` and `u2bb` without
  $P(ij)P(ab)$ and applies
  `ferric-cc/src/u_ccsd.rs::asym_oovv` to `0.5 * u2aa` at the end. A term
  under $P(ij)P(ab)$ therefore enters with a factor 2, such as
  `2.0 * ein("imae,mbej->ijab", ...)`. A term under one $P$ is already
  antisymmetric in its other pair, so the antisymmetrizer counts it twice and
  it enters with 1. The driver is antisymmetric in both and enters with
  $\tfrac12$.
- **The ladders** are formed on strict pairs, antisymmetric already, and are
  added after the antisymmetrizer.
- **The $(kd|ac)$ blocks** are read once per iteration.
  `ferric-cc/src/u_ccsd.rs::same_spin_sweep` adds all their terms, in $F_{ae}$,
  $W$, $r_1$ and $r_2$, from that one pass.
- **Frozen core.** The occupied indices run over active orbitals only. The
  integrals over frozen orbitals enter through the orbital energies alone.

**Closed-shell limit.** With equal spaces and
$t_{ij}^{ab} = t_{iJ}^{aB} - t_{iJ}^{bA}$ on input, the output satisfies the
same relation and $r_i^a = r_I^A$.

> **Verified equations @eq:uccsd-f-blocks, @eq:uccsd-w-blocks, @eq:uccsd-hole-ladder, @eq:uccsd-r1, @eq:uccsd-r2-same and @eq:uccsd-r2-mixed** · the per-spin factorization of `update_amps`
>
> A transcription of `update_amps`, contraction by contraction, against the
> spin-orbital intermediates and residuals of (@eq:cc-ccsd-spin-orbital) on the
> α-then-β expansion of the same random amplitudes and RI factors, with
> unequal α and β spaces ($n_o = 3, 2$; $n_v = 2, 3$). The inputs are
> integers and every coefficient is a power of $\tfrac12$, so the arithmetic
> has no rounding and the two sides must agree to the bit. They do: the six
> $F$ blocks, the six $W$ blocks, the three hole operands and all five
> residual blocks. The reference is zero on every spin-forbidden block.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_uccsd_update_amps_sympy.py`, checks `f-blocks`, `w-blocks`, `hole-operand`, `t1-residual`, `t2-residual`, `closed-shell` |
> | Negative control | the runner's mutations: a sign in $W_{mBeJ}$, a halved opposite-spin ring, $\tfrac14$ in $\bar W$, a dropped $F_{me}$ shift, the weight of $\tilde\tau$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/u_ccsd.rs::{update_amps,same_spin_sweep,strict_hole_operand,asym_oovv}` |
> | Code test | `nh2_spin_blocked_matches_spin_orbital` in `crates/ferric-cc/tests/uccsd_anchors.rs` |
>
> <!-- verified: id=cc.u.update-amps; script=scripts/cc_uccsd_update_amps_sympy.py; claim=t2-residual; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/u_ccsd.rs::{update_amps,same_spin_sweep,strict_hole_operand,asym_oovv}; rust_test=ferric-cc/tests/uccsd_anchors.rs::nh2_spin_blocked_matches_spin_orbital; registry=u-ccsd-update-amps -->

## The algorithm {#uccsd-algorithm}

| Step | Quantity | Cost | Function |
|---|---|---|---|
| 1 | UHF with exact J/K; refuse a restricted, ROHF or Kohn-Sham reference | | `solve_uhf`, `uhf_counts` |
| 2 | dressed $B^P_{pq,\sigma}$ over active occupied and all virtual orbitals of each spin | $N_{\rm aux}n^2$ per spin | `URiBlocks::build` |
| 3 | chemist blocks of PySCF `_ChemistsERIs`; $(kd\|ac)$ and the pp-ladder rows on the store | $N_{\rm aux}n_v^4$, per iteration when recomputed | `UEris` |
| 4 | residuals in the factorization of PySCF `uccsd.update_amps`, $f_{ia} = 0$ | $n_o^2n_v^4$ | `update_amps` |
| 5 | $t \leftarrow r/(-\Delta)$, DIIS on all five blocks jointly | | `solve` |
| 6 | $E_{\alpha\alpha}$, $E_{\alpha\beta}$, $E_{\beta\beta}$ | $n_o^2n_v^2$ | `energy` |
| 7 | (T): canonical occupied triples of the four classes in parallel, folded serially in a fixed order | $n_o^3n_v^4$ | `u_ccsd_t` |

**Memory.** The pp ladder runs over packed pairs: for the antisymmetric
same-spin $\tau$ the sum over $c<d$ of $(ac|bd)-(ad|bc)$ is the full sum of
$(ac|bd)$, so a same-spin block has $(n_v(n_v-1)/2)^2$ elements and the mixed
one $(n_v^\alpha n_v^\beta)^2$. `u_ccsd_plan` keeps every tensor in memory when
that fits. Otherwise the DIIS history goes to disk, then the $(kd|ac)$ blocks
to disk or to a rebuild from the RI factors, then the ladder blocks to a
rebuild (the RI ladder), in panels whose width follows from the shape and the
budget. Each iteration reads a block once. The three tiers give the same bits.
(T) plans its $(te|up)$ integrals the same way (`u_ccsd_t_plan`) and visits
the occupied triples in tiles when they are out of memory.

## Numerical anchors {#uccsd-numerical-anchors}

| Quantity | Systems | Error | Bar | Test |
|---|---|---|---|---|
| E_UHF vs stability-followed PySCF UHF | OH, NH2, O2 triplet / cc-pVDZ | $\le 5.4\times10^{-13}$ Ha | $3\times10^{-11}$ Ha | `crates/ferric-cc/tests/validation_uccsd.rs` |
| E_CCSD and each αα / αβ / ββ block vs PySCF DF-UCCSD (aux cc-pVDZ-RI), frozen core 0 and 1 | same | $\le 3.4\times10^{-11}$ Ha | $2\times10^{-10}$ Ha | `crates/ferric-cc/tests/validation_uccsd.rs` |
| E_(T) and each class vs PySCF `uccsd_t` | same | $\le 2.2\times10^{-12}$ Ha | $2\times10^{-11}$ Ha | `crates/ferric-cc/tests/validation_uccsd.rs` |
| memory, disk and recompute tiers of CCSD(T) | OH / cc-pVTZ, frozen core 1 | not recorded | same bits | `crates/ferric-cc/tests/open_shell_stores.rs` |
| spin-blocked vs spin-orbital: energy | OH (frozen core 0, 1), NH2, CH3 / 6-31G | $\le 1.1\times10^{-11}$ Ha | $10^{-10}$ Ha | `crates/ferric-cc/tests/uccsd_anchors.rs` |
| spin-blocked vs spin-orbital: each (T) class | same | $\le 2.3\times10^{-13}$ Ha | $10^{-10}$ Ha | `crates/ferric-cc/tests/uccsd_anchors.rs` |
| spin-blocked vs spin-orbital: each amplitude block | same | $\le 2.3\times10^{-10}$ | $10^{-6}$ | `crates/ferric-cc/tests/uccsd_anchors.rs` |
| closed shell through the UHF route vs `ccsd_closed_shell` and `ccsd_t_closed_shell` | H2O / 6-31G, frozen core 0, 1 | $\le 1.3\times10^{-13}$ Ha | $10^{-10}$ Ha | `crates/ferric-cc/tests/uccsd_anchors.rs` |

The PySCF references come from `scripts/validation/gen_uccsd.py`
(`testdata/reference/validation/uccsd/`). It builds DF-UCCSD on the same
aux basis and checks the built aux set. The spin split and the (T) classes
come from the `uccsd_t_slow` formulas, each summed back to PySCF's total to
$10^{-10}$ Ha.

**Recorded mutations**, each failing on an assertion: a dropped
$t_{iJ}^{aB}$ ring term ($1.1\times10^{-2}$ Ha), an aab weight of $1/6$
($2.2\times10^{-4}$ Ha), an α orbital energy on a β (T) index
($6.2\times10^{-6}$ Ha) and a dropped $t_I^A$ ($1.6\times10^{-4}$ Ha) fail
the spin-orbital comparison. The two Rust solvers share the RI factors and
orbital energies. So giving the α virtual block the β orbital energies
passes the spin-orbital comparison; only the PySCF test catches it
($2.3\times10^{-3}$ Ha). That test is `#[ignore]`d as a validation test, so the default suite
cannot see this fault.

## Sources {#uccsd-sources}

| Source | What it gives |
|---|---|
| PySCF `cc/uccsd.py::update_amps`, `cc/uccsd_t_slow.py` | the residual factorization and the per-class (T) reference |
| `scripts/cc_uccsd_spin_blocks_sympy.py` | claims 1–5 |
| `scripts/cc_uccsd_update_amps_sympy.py` | the per-spin residual against the spin-orbital one |
| `scripts/validation/gen_uccsd.py` | the PySCF DF-UCCSD and UCCSD(T) references |

**Known limits (2026-12-21).** UHF reference only. ROHF orbitals, raw or
semicanonicalized, and Kohn-Sham orbitals are refused, because their
$f_{ia}\ne 0$ terms are not implemented. Energy
only: there is no UCCSD nuclear gradient, so `optimize` and `frequencies`
refuse an open-shell `ccsd` or `ccsd(t)`. The `[cc] ladder` choice of
section @sec:closed-shell-ccsd does not apply: the plan picks the route, and
the CLI and Python refuse a ladder other than `"auto"`. `ccd` and `eom-ccsd`
have no open-shell route. The PySCF comparison is an ignored test and runs
only on request.
