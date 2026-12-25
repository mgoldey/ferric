# LinLCCD and LinLCCD(hh) {#linlccd}

<!-- status: ready; registry: linlccd -->

MP2 divides each pair's driving integral by the orbital-energy gap, so it
diverges as the gap closes. Coupled cluster at first order in $\hat T_2$
(LinCCD) does no better, and Carter-Fenk traces that divergence to the
exchange part of the ring and crossed-ring terms, not to small denominators
as such (module documentation of `linlccd.rs`). Linearized ladder CCD keeps
only the driver, the Fock term and the ladders of the CCD residual of
section @sec:ccd-ccsd-spin-orbital, so the amplitude equations are linear, and LinLCCD(hh) keeps
only the hole–hole ladder, which costs $O(n_o^4n_v^2)$ and never forms the
$n_v^4$ block. It is the correlation half of the ωB97X-L-V double hybrid
(section @sec:wb97x-l-v) and a CLI kind of its own.

| Index | Range | Code name |
|---|---|---|
| $i, j, k, l$ / $a, b, c, d$ | occupied / virtual (spin orbitals in the spin-orbital solver) | `0..2*no`, `0..2*nv` |
| $T_{iajb}$ | spatial amplitude, $= t_{i\alpha j\beta}^{a\alpha b\beta}$ | closed-shell form |

| Entry point | Location |
|---|---|
| Rust | `ferric-cc/src/linlccd.rs::{linlccd,LadderVariant,linlccd_spin_orbital}`, `ferric-cc/src/linlccd_closed_shell.rs::cs_linlccd_plan`, `ferric-cc/src/linlccd_u.rs::u_linlccd`, `ferric-cc/src/linlccd_exact.rs::linlccd_exact` |
| CLI | `method.kind = "linlccd"`, `[mp2] linlccd_variant`, `[mp2] linlccd_integrals` (`examples/water-linlccd.toml`) |
| Python | `run_linlccd(variant=)` |

## The equations {#linlccd-equations}

**From CCD to LinLCCD.** Start from the CCD residual of section @sec:ccd-ccsd-spin-orbital and
delete the ring term (in spin orbitals it holds the rings and crossed rings
together) and the four quadratic terms (the products of two pair
excitations). What is left is the driver, the Fock part $\Delta t$ and the two ladders,
equation 7 of Carter-Fenk, JPCA 129, 7251 (2025):

$$0 = \langle ij\|ab\rangle + \Delta_{ij}^{ab}\, t_{ij}^{ab}
+ \tfrac12 \sum_{kl}\langle kl\|ij\rangle\, t_{kl}^{ab}
+ \tfrac12 \sum_{cd}\langle ab\|cd\rangle\, t_{ij}^{cd}.$$

Every term is linear in $t$, so the amplitudes solve one linear system.
`LadderVariant` (`linlccd.rs`) selects the ladder terms:

| Variant | Terms kept | Blocks built |
|---|---|---|
| `DriversOnly` | driver + Fock (= MP2 amplitude equations) | OOVV |
| `Hh`: LinLCCD(hh), eq. 14 | + hole–hole ladder; $O(n_o^4 n_v^2)$ | OOVV, OOOO |
| `Full`: LinLCCD | + particle–particle ladder; $O(n_o^2 n_v^4)$ | OOVV, OOOO, VVVV |

The hh truncation is the absence of the pp term: `Hh` never forms the VVVV
block (`needs_vvvv`, `linlccd.rs`).

**Why the hh ladder stays finite.** Move the hole–hole term to the left,
next to the Fock part. With $\Delta_{ij}^{ab} = \varepsilon_a + \varepsilon_b - \varepsilon_i - \varepsilon_j$
the equation reads

$$ (\varepsilon_a + \varepsilon_b)\,t_{ij}^{ab} - \Big[(\varepsilon_i + \varepsilon_j)\,t_{ij}^{ab} - \tfrac12\sum_{kl}\langle kl\|ij\rangle\,t_{kl}^{ab}\Big] = -\langle ij\|ab\rangle , \label{eq:linlccd-hh-dressed} $$

so the hole–hole term acts as an amplitude-independent operator on the
occupied pair, $f_{ik}\delta_{jl} + \delta_{ik}f_{jl} - \tfrac12\langle kl\|ij\rangle$.
Its diagonal is lowered by $\langle ij\|ij\rangle = J_{ij} - K_{ij} > 0$, so its
eigenvalues $\tilde\eta_{ij}$ lie below $\varepsilon_i + \varepsilon_j$
because two holes repel. The paper's eq. 15 writes the
result as $(\varepsilon_a + \varepsilon_b - \tilde\eta_{ij})\,\tilde t_{ij}^{ab} = -\tilde v_{ij}^{ab}$:
the hh ladder widens the effective gap. ferric solves the equations
self-consistently, as the paper's implementation does, and does not
diagonalize the $n_o^2\times n_o^2$ hh operator; the dressed form is the
interpretation. The module documentation also records that LinLCCD(hh) is
size-consistent, size-extensive and orbital-invariant.

**Limits.**

- `DriversOnly` is the MP2 amplitude equation, so it reproduces RI-MP2. The
  solver starts from the MP2 guess, which is already its answer.
- `Full` is not exact for two electrons, unlike CCSD (section @sec:ccd-ccsd-spin-orbital): it
  drops the ring terms, and on H2/cc-pVDZ it recovers about half of the CCD
  correlation energy (`scripts/validation/gen_linlccd.py`, quoted in the
  documentation of `LadderVariant::Full`).

The first limit and the size of the other two variants on water in
cc-pVDZ, from the `4cd32d995` build. `drivers-only` matches RI-MP2 to every
printed digit, and each ladder makes the correlation energy less negative:

```python
# Water/cc-pVDZ: LinLCCD drivers-only against RI-MP2 (the same amplitude
# equation), then LinLCCD(hh) and full LinLCCD.
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")
mp2 = ferric.run_rimp2(mol, bs, aux)
print(f"RI-MP2            {mp2.mp2_corr:.12f}")
for v in ("drivers-only", "hh", "full"):
    d = ferric.run_linlccd(mol, bs, aux, variant=v)
    print(f"LinLCCD {v:12s} {d['e_corr']:.12f}")
```

```text
RI-MP2            -0.204033457073
LinLCCD drivers-only -0.204033457073
LinLCCD hh           -0.174085345751
LinLCCD full         -0.151102450394
```

**Spin-orbital solver** (`ferric-cc/src/linlccd.rs::linlccd_spin_orbital` and
`linlccd_exact.rs`, restricted orbitals; `linlccd_u.rs`, unrestricted). The
closed-shell default is the spatial solver of section
@sec:linlccd-closed-shell-ri; the restricted spin-orbital routes are its
oracle and the exact-integral reference. With canonical orbitals the Fock part is $\Delta t$, so the
solver is the CCD loop with terms removed: Jacobi iteration with DIIS on
$t \leftarrow -r/\Delta$, starting from the MP2 guess
$t = -\langle ij\|ab\rangle/\Delta$, where $r$ is the non-Fock part of the
residual, as in section @sec:ccd-ccsd-spin-orbital:

$$r_{ij}^{ab} = \langle ij\|ab\rangle + \tfrac12\sum_{kl}\langle kl\|ij\rangle t_{kl}^{ab}
+ \tfrac12\sum_{cd} t_{ij}^{cd}\langle ab\|cd\rangle\ (\text{Full only}),$$

$$E_c = \tfrac14\sum_{ijab}\langle ij\|ab\rangle\, t_{ij}^{ab}.$$

The residual in `ferric-cc/src/linlccd.rs::solve_spin_orbital` (the loop
both restricted spin-orbital routes share), verbatim:

<!-- excerpt: ferric-cc/src/linlccd.rs::solve_spin_orbital -->
```rust
        let mut r = v_oovv.clone();

        // hh ladder: 0.5 <kl||ij> t_klab
        if let Some(oooo) = &oooo {
            let x: ArrayD<f64> = einsum!("klij,klab->ijab", oooo, &t_t);
            r = r + 0.5 * x;
        }
        // pp ladder: 0.5 <ab||cd> t_ijcd   (Full only)
        if let Some(vvvv) = &vvvv {
            let x: ArrayD<f64> = einsum!("ijcd,abcd->ijab", &t_t, vvvv);
            r = r + 0.5 * x;
        }
```

- The terms are the CCD ones of `ccd_spinorbital` with the same signs and
  factors, so LinLCCD is CCD minus terms.
- The integral blocks are `Option`s. `oooo_t` exists for `Hh` and `Full`,
  `vvvv_t` only for `Full`, so the variant decides at setup which blocks are
  built, and the loop never branches on the variant name.
- The hh contraction runs over $k,l$ for each $(i,j)$ and all $(a,b)$:
  $n_o^4n_v^2$ in spin orbitals.

`linlccd_u.rs` builds the same blocks from per-spin orbitals
(`ferric_mp2::spinorbital_u`). A slot where one spin has fewer orbitals than
the other gets $\varepsilon_i = 10^6$, $\varepsilon_a = -10^6$, so its zero
integrals give a zero amplitude without a $0/0$. A raw ROHF reference is
rejected; it must be semicanonicalized first. `linlccd_exact.rs` solves the
same equations from exact four-centre integrals.

**Spatial closed-shell form** (`linlccd_amplitude.rs`, module doc). Write
$T_{iajb} = t_{i\alpha j\beta}^{a\alpha b\beta}$, the opposite-spin block.
Take the hole–hole term for that block. The sum over spin orbitals $k,l$
has two spin orderings. With $k$ α and $l$ β the integral is $(ki|lj)$ and
the amplitude $T_{kalb}$. With $k$ β and $l$ α the integral is
$-(kj|li)$ and the amplitude $-T_{lakb}$; relabel $k\leftrightarrow l$ and
it equals the first. The two orderings cancel the $\tfrac12$, and the pp
ladder goes the same way. The result, with the energy in the form (@eq:so-cc-amplitude-expansion):

$$0 = (ia|jb) + \Delta_{ij}^{ab} T_{iajb} + \sum_{kl}(ik|jl)\, T_{kalb} + \sum_{cd}(ac|bd)\, T_{icjd},\qquad
E_c = \sum_{iajb}(ia|jb)\,(2T_{iajb} - T_{ibja}).$$

It gives the same $E_c$ and amplitudes as the spin-orbital equations for all
three variants (`scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`,
claim 6). The hole–hole coefficient is $(ik|jl)$: hole $i$ pairs with $k$
and $j$ with $l$. Writing $(ij|kl)$ instead is the negative control of claim
7 (section @sec:local-cc).

> **Verified equation {#eq:cc-linlccd-spin-adaptation}** · the spatial form is the spin-orbital form
>
> On random 8-fold-symmetric RI integrals, the spin-orbital LinLCCD of
> `linlccd.rs` is solved as one dense linear system in $(2n_o)^2(2n_v)^2$
> unknowns, and the spatial closed-shell equations as another in
> $n_o^2n_v^2$. For all three variants the correlation energies agree, and
> $T_{iajb}$ equals the $\alpha\beta$ block $t_{i\alpha j\beta}^{a\alpha b\beta}$
> of the spin-orbital solution.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`, claim 6 |
> | Negative control | the runner's mutation: the closed-shell energy with $(2T_{iajb} - T_{ibja})$ replaced |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/linlccd.rs::linlccd`, `ferric-cc/src/linlccd_amplitude.rs::amplitude_linlccd` |
> | Code test | `linlccd_hh_h2o_ccpvdz_vs_numpy` in `crates/ferric-cc/tests/validation_linlccd.rs` |
>
> <!-- verified: id=cc.linlccd.spin-adaptation; script=scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py; claim=6; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/linlccd.rs::linlccd; rust_test=ferric-cc/tests/validation_linlccd.rs::linlccd_hh_h2o_ccpvdz_vs_numpy; registry=linlccd -->

The box covers the two forms against each other. The Rust tests compare both
with an independent numpy linear solve on PySCF density-fitted integrals,
and with the ladder off with PySCF `DFMP2`. The ωB97X-L-V scaling of the same
equations is section @sec:wb97x-l-v.

## The closed-shell RI solver {#linlccd-closed-shell-ri}

`linlccd` (the CLI and Python default, `[mp2] linlccd_integrals = "ri"`)
solves the spatial equations above on an RHF reference, with every integral
from the dressed RI factors of `[mp2] auxbasis`,
$B^P_{pq} = \sum_Q (pq|Q)\,[V^{-1/2}]_{QP}$, so $(pq|rs) = \sum_P B^P_{pq}B^P_{rs}$
(`ferric_mp2::mo_transform::DressedRi`, the blocks RI-MP2 uses). The code
stores the amplitude at $[i,j,a,b]$: $T_{ij}^{ab} = T_{iajb}$. LinLCCD has
no ring or crossed-ring term, so the driver, the Fock part and the two
ladders are everything there is to adapt; the ring-retaining closed-shell
LCCD/CEPA(0) is a different method (`ferric-mp2/src/lccd_cepa0.rs`).

**The amplitude symmetry.** The spin-orbital amplitude is antisymmetric in
$i\leftrightarrow j$ and in $a\leftrightarrow b$ separately. Swapping both
in the $\alpha\beta$ block gives $t_{j\beta i\alpha}^{b\beta a\alpha} =
t_{i\alpha j\beta}^{a\alpha b\beta}$, and relabelling the spins (the
reference is closed shell) maps that to $t_{j\alpha i\beta}^{b\alpha a\beta}$, so
$T_{ij}^{ab} = T_{ji}^{ba}$. The residual keeps the symmetry, because the
driver $(ia|jb)$, $\Delta_{ij}^{ab}$ and both ladder kernels are invariant
under the joint swap, and so does every DIIS combination. The pp ladder
below reads only $i\le j$ and relies on it.

**Working equations.** With $D_{ij}^{ab} = \varepsilon_i + \varepsilon_j -
\varepsilon_a - \varepsilon_b = -\Delta_{ij}^{ab}$ the equation is the fixed
point of $T \leftarrow R/D$ with

$$R_{ij}^{ab} = (ia|jb) + \sum_{kl} W_{ij,kl}\,T_{kl}^{ab}
+ \sum_{cd}(ac|bd)\,T_{ij}^{cd},\qquad W_{ij,kl} = (ik|jl) = \sum_P B^P_{ik}B^P_{jl}.$$

- $(ia|jb) = \sum_P B^P_{ia}B^P_{jb}$ is one GEMM per panel of $i$ (an eighth
  of them), built once.
- The hh ladder of `full` is one GEMM per iteration: $W$ as an $n_o^2\times n_o^2$
  matrix times $T$ as $n_o^2\times n_v^2$, accumulated into $R$ in place,
  $n_o^4n_v^2$ flops. $W$ ($n_o^4$) is built once from $B_{oo}$.
- The pp ladder is the closed-shell CCSD particle–particle machinery of
  `ferric-cc/src/ri_ladder.rs` at $t_1 = 0$ (the pair-packed part lives in
  `ferric-tensors/src/contract/ladder.rs`, shared with OP-MP3). Split $T$ and
  $W_{abcd} = (ac|bd)$ into parts symmetric and antisymmetric under
  $c\leftrightarrow d$: $\tau^\pm_{ij,cd} = \tfrac12(T_{ij}^{cd}\pm T_{ij}^{dc})$,
  $W^\pm_{ab,cd} = \tfrac12(W_{abcd}\pm W_{abdc})$. The cross terms vanish, so
  $Z = \sum_{cd}W_{abcd}T_{ij}^{cd} = Z^+ + Z^-$ with $Z^\pm = \sum_{cd}W^\pm\tau^\pm$.
  $Z^+$ is symmetric in $(i,j)$ and in $(a,b)$, $Z^-$ antisymmetric in both
  (from $W_{abcd} = W_{badc}$ and $T_{ij}^{ab} = T_{ji}^{ba}$), so each is one
  GEMM over packed pairs $i\le j$, $a\le b$, $c\le d$ ($Z^-$: strict), the
  off-diagonal $c<d$ weight 2 folded into the packed rows
  $C^+_{ab,cd} = W_{abcd} + W_{abdc}$ ($c<d$), $W_{abcc}$ ($c=d$) and
  $C^-_{ab,cd} = W_{abcd} - W_{abdc}$: about $n_o^2n_v^4/4$ flops.
  The route is `CcConfig::ladder`, resolved as for CCSD:
  `contract::ladder::packed_dense_ladder` over the resident packed rows
  (`packed_vacbd`, $n_v^2\cdot n_v(n_v+1)/2$, built from $B_{vv}$ one $a$ at
  a time, so no $n_v^4$ chemist block exists), or
  `contract::ladder::ri_ladder_contract_bare`, which never holds them and rebuilds
  $W_{abcd} = \sum_P B^P_{ac}B^P_{bd}$ in pair-packed $a$-panels of width
  $b$ every iteration ($\approx N_{\rm aux}n_v^4/2$ flops, panel
  $n_v^2(bn_v - b(b-1)/2)$ elements). Contracting each pair instead through
  $X^P_{ij,ad} = \sum_c B^P_{ac}T_{ij}^{cd}$ costs $2N_{\rm aux}n_o^2n_v^3$,
  more than the panel rebuild once $n_o^2 > n_v/4$.
- $E_c = \sum_{ijab}(ia|jb)\,(2T_{ij}^{ab} - T_{ij}^{ba})$
  (`ferric-cc/src/linlccd_hh_direct.rs::pair_energies`).

> **Verified equation {#eq:cc-linlccd-closed-shell-ri}** · the closed-shell RI working equations are the spin-orbital LinLCCD
>
> On the random RI integrals of claim 6, the transcribed closed-shell
> solver (integrals from $B$; hh as the $W\,T$ GEMM; pp through the packed
> $C^\pm$, $\tau^\pm$ split with $W_{abcd}$ rebuilt from $B$; Jacobi to the
> fixed point) gives the spin-orbital energy and the $\alpha\beta$ amplitude
> block for all three variants, and the packed pp ladder equals
> $\sum_{cd}(ac|bd)T_{ij}^{cd}$ on a random pair-symmetric $T$.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`, claim 8 |
> | Negative control | $C^+$ without $W_{abdc}$; the runner's mutation $C^- = W_{abcd} + W_{abdc}$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/linlccd_closed_shell.rs::cs_linlccd`, `ferric-tensors/src/contract/ladder.rs::ri_ladder_contract_bare` |
> | Code test | `closed_shell_matches_spin_orbital_every_variant` in `crates/ferric-cc/tests/linlccd_closed_shell.rs` |
>
> <!-- verified: id=cc.linlccd.closed-shell-ri; script=scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py; claim=8; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/linlccd_closed_shell.rs::cs_linlccd; rust_test=ferric-cc/tests/linlccd_closed_shell.rs::closed_shell_matches_spin_orbital_every_variant; registry=linlccd -->

### The direct solution for hh {#linlccd-hh-direct}

Without the pp ladder the working equation couples only the occupied pairs:
each $(a,b)$ is a linear system of its own, and all of them share one matrix,

$$\sum_{kl}\bigl[M_{ij,kl} - (\varepsilon_a+\varepsilon_b)\,\delta_{ij,kl}\bigr]T_{kl}^{ab} = (ia|jb),\qquad
M_{ij,kl} = (\varepsilon_i+\varepsilon_j)\,\delta_{ij,kl} - (ik|jl).$$

$M$ is symmetric. With $M = U\lambda U^T$ the solution is

$$T^{ab}_{ij} = \sum_\kappa U_{ij,\kappa}\,
\frac{\sum_{kl}U_{kl,\kappa}\,(ka|lb)}{\lambda_\kappa - \varepsilon_a - \varepsilon_b}.$$

`hh` is solved this way (`ferric-cc/src/linlccd_hh_direct.rs::solve`): one
eigendecomposition of size $n_o^2$ and two $n_o^4n_v^2$ GEMMs, where an
iteration spends one such GEMM per step. `drivers-only` has diagonal $M$ and
is $T = (ia|jb)/D$. There is no convergence threshold: `max_iter` and
`energy_conv` are read by `full` only. The solution is the ground-state one
while every denominator is negative, $\lambda_{\max} < 2\varepsilon_{\rm LUMO}$;
otherwise the run stops with an error.

The $(a,b)$ are independent, so $(ia|jb)$ is formed from $B_{ov}$, solved and
dropped for a panel of virtuals $a$ at a time. The energy stays inside a
panel because $T_{ij}^{ba} = T_{ji}^{ab}$.

> **Verified equation {#eq:cc-linlccd-hh-direct}** · the eigenvector solution is the spin-orbital LinLCCD(hh)
>
> On the random RI integrals of claim 6, the transcribed direct solution
> gives the spin-orbital energy and $\alpha\beta$ amplitudes for `hh` and
> `drivers-only` at every panel height.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`, claim 9 |
> | Negative control | $(ij\|kl)$ for $(ik\|jl)$ in $M$; the runner's mutation of the exchange part of the energy |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/linlccd_hh_direct.rs::solve` |
> | Code test | `closed_shell_matches_spin_orbital_every_variant` in `crates/ferric-cc/tests/linlccd_closed_shell.rs` |
>
> <!-- verified: id=cc.linlccd.hh-direct; script=scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py; claim=9; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/linlccd_hh_direct.rs::solve; rust_test=ferric-cc/tests/linlccd_closed_shell.rs::closed_shell_matches_spin_orbital_every_variant; registry=linlccd -->

**Memory.** The direct solution holds $T$ ($n_o^2n_v^2$, the result), $B_{ov}$,
$U$ ($n_o^4$) and the panel buffers: three arrays of $n_o^2\,n_v$ times the
panel height, or two of the size of $T$ when one panel holds every virtual.
One panel holds every virtual when the memory budget allows it, which is the
fastest on several threads; a smaller budget halves the height until it fits,
the last digits of the energy change with it, and the run says so. At $n_o = 30$, $n_v = 900$ that runs in 8 GB, 5.8 GB of it $T$.

For `full`, every $n_o^2n_v^2$ tensor is 16 times smaller than its
spin-orbital counterpart, no antisymmetrized block is stored, and `Full`
holds at most the packed rows (about $n_v^4/2$ against $(2n_v)^4 = 16n_v^4$),
or under the RI route none. The plan
(`ferric-cc/src/linlccd_closed_shell.rs::cs_linlccd_memory_plan`) then charges as resident
$T$, $R$ and $(ia|jb)$ ($3n_o^2n_v^2$), $W$ ($n_o^4$), the pp operand and the
DIIS history ($2n\,n_o^2n_v^2$ for depth $n$); as transients the setup
(`eri3_ao` and the dressed blocks), the build of $(ia|jb)$ and the ladder
scratch. The denominators are formed as $R$ is divided by them, the ladders
are added into $R$, and the DIIS step writes its extrapolant over $R$ with the
error in the old $T$, so none of them needs an array of its own.

The DIIS history, $(ia|jb)$ (read once per iteration) and the RI route's
$B_{vv}$ (read once per ladder block) leave memory for scratch disk in that
order when they do not fit. `cs_linlccd_plan` takes the dense pp route if it
fits with any of them out, else the RI route; it shortens the DIIS history,
down to plain Jacobi with none (a warning says so), only when even that does
not fit, and refuses below that. The CLI makes the same decision from the
shapes before the SCF.

For every variant the AO tensor `eri3_ao` moves to scratch disk, or is
recomputed in rows, when the setup does not fit beside it or
`[memory] storage` says so. The energy has the same bits wherever the tensors
of a given plan live.

## The algorithm {#linlccd-algorithm}

| Step | Quantity | Cost | Function |
|---|---|---|---|
| 1 | RHF; $B^P_{ov}$, $B^P_{oo}$ (hh), $B^P_{vv}$ (`Full`) | $N_{\rm aux}N^2n$ | `cs_linlccd` |
| 2 | $(ia|jb)$, $W_{ij,kl}$; for `Full` the packed $(ac|bd)$ rows (dense route) | $N_{\rm aux}n_o^2n_v^2$ | `cs_linlccd` |
| 3 | `hh`, `drivers-only`: the direct solution and $E_c$, by panels of $a$; done | $n_o^6 + 2n_o^4n_v^2$ (hh) | `ferric-cc/src/linlccd_hh_direct.rs::solve` |
| 3 | `full`: MP2 guess $T = (ia|jb)/D$ | | |
| 4 | residual: driver, hh GEMM and the packed pp ladder | $n_o^4n_v^2$ (hh), $n_o^2n_v^4/4$ (+ $N_{\rm aux}n_v^4/2$ RI route) (pp) | `add_ladders` |
| 5 | $T \leftarrow R/D$ with DIIS (depth from the plan) until the energy changes by less than `energy_conv` | | `cs_linlccd` |
| 6 | $E_c = \sum(ia|jb)(2T_{ij}^{ab} - T_{ij}^{ba})$ | | `ferric-cc/src/linlccd_hh_direct.rs::pair_energies` |

Unlike `ccd`, whose stopping threshold is fixed, `full` `linlccd` reads
`CcConfig::energy_conv`.

## Options {#linlccd-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `[mp2] linlccd_variant`, `variant=` | `hh`, `drivers-only`, `full` | `hh` | ladder terms kept; unknown spellings are errors |
| `[mp2] linlccd_integrals` | `ri`, `exact` | `ri` | closed-shell RI solver, or the exact-integral spin-orbital reference (`linlccd_exact`; no `[local]`); unknown spellings are errors |
| `[mp2] auxbasis`, `auxbasis` | basis name | | RI basis of the integrals |
| `[mp2] frozen_core`, `frozen_core=` | integer | 0 | frozen occupied orbitals |
| `[local]` section, `local=`, `eps=` | see section @sec:local-cc | exact | amplitude-threshold approximation |

`drivers-only` is the MP2 amplitude equation, so it reproduces RI-MP2.

## Numerical anchors {#linlccd-numerical-anchors}

| Quantity | Systems | Error | Test |
|---|---|---|---|
| LinLCCD(hh) vs a numpy linear solve on PySCF DF integrals | H2O, NH3 (RHF) / 6-31G, cc-pVDZ | $\le 4.4\times10^{-13}$ Ha | `crates/ferric-cc/tests/validation_linlccd.rs` |
| the same, unrestricted | OH (UHF) / 6-31G, cc-pVDZ | $1.2\times10^{-12}$ Ha | `crates/ferric-cc/tests/validation_linlccd.rs` |
| ladder off vs RI-MP2 | same | $1.1\times10^{-16}$ | `crates/ferric-cc/tests/validation_linlccd.rs` |
| exact canonical LinLCCD, every variant | H2O, NH3 / 6-31G, cc-pVDZ | $\le 4.4\times10^{-13}$ Ha | `crates/ferric-cc/tests/validation_linlccd_amplitude.rs` |
| closed-shell RI vs spin-orbital RI, same integrals, every variant | H2O / cc-pVDZ, cc-pvdz-ri, all electrons | $\le 1.0\times10^{-12}$ Ha ($T$: $\le 3.1\times10^{-12}$) | `crates/ferric-cc/tests/linlccd_closed_shell.rs` |
| closed-shell `drivers-only` vs RI-MP2 | H2O / aug-cc-pVDZ, aug-cc-pvdz-ri, fc 1 | $5.6\times10^{-16}$ Ha | `crates/ferric-cc/tests/linlccd_closed_shell.rs` |
| RI error (vs `linlccd_exact`): drivers-only, hh, full | H2O / cc-pVDZ, cc-pvdz-ri, all electrons | $+1.50\times10^{-5}$, $+8.8\times10^{-6}$, $-3.78\times10^{-5}$ Ha | `crates/ferric-cc/tests/linlccd_closed_shell.rs` |
| RI and dense pp-ladder routes of `Full` | H2O / cc-pVDZ | $0$ (printed to $10^{-14}$) | `crates/ferric-cc/tests/linlccd_closed_shell.rs` |

The `full` RI error is 2.5 times that of MP2 because the fitted
virtual–virtual densities of $(ac|bd)$ enter it. The spin-orbital RI solver
gives the same number, so this comes from the fit, not from the spin
adaptation. Pinned closed-shell RI correlation energies (aug-cc-pVDZ,
aug-cc-pvdz-ri, no counterpoise, `energy_conv` $10^{-12}$): water (fc 1)
hh $-0.185422138132$, full $-0.159910240191$; the S22 water dimer (fc 2) hh
$-0.373523392127$, full $-0.322374699957$ Ha.

Planned peaks at the S22 formic acid dimer shape (aug-cc-pVDZ,
aug-cc-pvdz-ri, fc 6: $n_o = 18$, $n_v = 150$, $N_{\rm aux} = 524$, DIIS 6;
`s22_formic_acid_dimer_plan_peaks`):

| Variant | spin-orbital RI | closed-shell RI |
|---|---|---|
| `hh` | 17.88 GB | 0.19 GB |
| `full` | 147.45 GB | 3.03 GB (dense pp rows), 1.04 GB (RI pp route, block 1) |

## Open shell {#linlccd-hh-direct-open-shell}

`u_linlccd` solves the same equations in spin blocks, which the ladders do not
mix. The same-spin amplitudes are stored over pairs $i<j$, $a<b$ and the mixed
block $t_{iJ}^{aB}$ whole, about a tenth of the spin-orbital tensor.

For `hh` and `drivers-only` each block has the form of
section @sec:linlccd-hh-direct. For equal spins the integrals and amplitudes are
antisymmetric in each pair, so
$\tfrac12\sum_{kl}\langle ij\|kl\rangle t_{kl}^{ab} = \sum_{k<l}\langle ij\|kl\rangle t_{kl}^{ab}$
and

$$\sum_{\kappa}\bigl[(\varepsilon_{ij}-\varepsilon_{ab})\,\delta_{ij,\kappa} - W_{ij,\kappa}\bigr]\,t_\kappa^{ab} = V_{ij}^{ab},
\qquad \varepsilon_{pq} = \varepsilon_p+\varepsilon_q,$$

| Block | Pairs | $W_{ij,kl}$ | $V_{ij}^{ab}$ |
|---|---|---|---|
| $\alpha\alpha$, $\beta\beta$ | $i<j$, $a<b$ | $(ik|jl)-(il|jk)$ | $(ia|jb)-(ib|ja)$ |
| $\alpha\beta$ | all | $(ik|JL)$ | $(ia|JB)$ |

and $E_c=\sum V\,t$ over the stored pairs. One kernel serves both, and the
closed shell (`ferric-cc/src/linlccd_hh_direct.rs::solve_spin_block`): one
eigendecomposition per block, then $V$ formed, solved and dropped a panel of
$a$ at a time. The exchange part needs no other panel, since
$(ib|ja) = (ja|ib)$ has the same $a$. It holds the amplitudes, $B_{ov}$ and one
block's panel buffers; at $n_o=30$, $n_v=350$ in each spin and
$N_{\rm aux}=1500$, 1.6 GB and the buffers. A block whose highest $\lambda$
reaches the lowest $\varepsilon_a+\varepsilon_b$ is refused.

> **Verified equation {#eq:cc-linlccd-hh-direct-open}** · the three directly solved blocks are the spin-orbital LinLCCD(hh)
>
> On random RI integrals with different orbitals and occupations per spin, the
> transcribed block solutions give the energy and amplitudes of a dense
> spin-orbital solve at every panel height.
>
> | | |
> |---|---|
> | Proof | `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py`, claim 11 |
> | Negative control | the same-spin $W$ without its exchange; the runner's mutation of the sign of $(ib\|ja)$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-cc/src/linlccd_hh_direct.rs::solve_spin_block` |
> | Code test | `uhf_doublet_solves_the_spin_orbital_equations` in `ferric-cc/src/linlccd_u.rs` |
>
> <!-- verified: id=cc.linlccd.hh-direct-open; script=scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py; claim=11; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/linlccd_hh_direct.rs::solve_spin_block; rust_test=ferric-cc/src/linlccd_u.rs::uhf_doublet_solves_the_spin_orbital_equations; registry=linlccd -->

`full` iterates with DIIS. Its hh operands are resident. The pp operands, $(ac|bd)-(ad|bc)$ over
$a<b$, $c<d$ per spin and $(ac|BD)$, are held when they fit and otherwise
rebuilt from $B^P_{vv}$ a panel of rows at a time
(`ferric-cc/src/linlccd_u.rs::u_linlccd_plan`). Singles are omitted: for a
semicanonicalized ROHF reference $f_{ia}\ne 0$ and their first-order energy is
not included.

## Sources {#linlccd-sources}

| Source | What it gives |
|---|---|
| Carter-Fenk, JPCA 129, 7251 (2025), eqs. 7 and 14 | the method and the hh truncation |
| `scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py` | claims 6, 8, 9 and 11 |

**Known limits (2026-12-22).** The CLI and Python reach the open-shell
solver `u_linlccd` through `u_linlccd_on` for the variants `hh` and
`drivers-only` on a converged UHF reference (the two with a PySCF and numpy
reference test); the open-shell `full` has only a recorded value and is not
exposed, and the closed-shell RI solver refuses an unrestricted reference. The exact-integral route
(`linlccd_integrals = "exact"`) is reachable from the CLI and the library,
not from Python. LinLCCD keeps no ring terms by design; the ring-retaining
linearized doubles is CEPA(0). No program we can run
implements LinLCCD(hh), so the energy anchors are an independent numpy
solve; the only cross-program number is the Be₂ bond energy of section
@sec:wb97x-l-v.
