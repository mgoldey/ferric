# Orbital-partitioned Padé MP3 {#opmp3}

<!-- status: ready; registry: opmp3 -->

The Møller–Plesset series can oscillate or diverge, and MP3 overshoots
where MP2 already overshoots. The scalar Padé $E_2^2/(E_2 - E_3)$ tames it
by treating the series as geometric, but it is not size-consistent: two
molecules far apart do not get the sum of their energies. OP-MP3 (Bystrom,
Berkelbach and Hait, arXiv:2609.25330) applies the Padé to matrices instead:
the second- and third-order energies are written as traces of symmetric
matrices over occupied spin orbitals, and the resummation is a matrix
function of those, which keeps two non-interacting fragments separate.

The amplitudes are the spin-blocked ones of section @sec:mp3-spin-blocked-unrestricted-mp3; this section
adds the matrices (@sec:opmp3-occupied-space-matrices), the Padé and the models (@sec:opmp3-matrix-pad-models), the
reference (@sec:opmp3-reference), and what is anchored (@sec:opmp3-anchored).

| Symbol | Meaning | Code name |
|---|---|---|
| $c^{(1)}, c^{(2)}$ | first- and second-order doubles, spin blocked ($\alpha\alpha$, $\beta\beta$, $\alpha\beta$ stored $[i,J,a,B]$) | `UMp3Result::{c1,c2}` |
| $K$ | $\langle ij\Vert ab\rangle$ ($\alpha\alpha$, $\beta\beta$), $(ia\vert JB)$ ($\alpha\beta$) | `UMp3Result::ints` |
| $W^{(n)}_\sigma$ | occupied-space matrix of order $n$, spin $\sigma$; SS and OS channels | `WChannels::{ss,os}` |
| $\mathcal P(A,B)$ | matrix Padé $A(A-B)^{-1}A$ | `pade` |
| $x$, $x_{ss}$, $x_{os}$ | scale on $W^{(3)}$; same- and opposite-spin scales | `x_ss` |
| $E_{\mathrm{NBS}}$ | non-Brillouin singles energy | `e_nbs` |

| Entry point | Location |
|---|---|
| Rust | `ferric-mp2/src/opmp3_driver.rs::{run_opmp3,opmp3_on,opmp3_on_route,opmp3_preflight}`; closed-shell RI route in `ferric-mp2/src/opmp3_closed_shell.rs::cs_opmp3_w`; matrices and models in `ferric-mp2/src/opmp3.rs::{w_channels,pade,op_mp3,sop_mp3,ssd_opmp3}`; reference in `ferric-mp2/src/opmp3_reference.rs::opmp3_reference` |
| CLI | `method.kind = "opmp3"` with `[opmp3] reference` (`examples/oh-opmp3-pbe0.toml`) |
| Python | `run_opmp3(reference=, x_ss=, auxbasis=)` |

## The occupied-space matrices {#opmp3-occupied-space-matrices}

The energy $E^{(n)} = \tfrac14\sum t^{(n-1)}_{ijab}\langle ij\Vert ab\rangle$
is a sum over occupied pairs. Leave one occupied index of each pair open
and the energy becomes a matrix over occupied orbitals, whose trace gives
back $E^{(n)}$. In spin orbitals, with the amplitudes $t^{(1)} = c^{(1)}$
and $t^{(2)} = c^{(2)}$,

$$ W^{(n)}_{ij} = \tfrac18\sum_{kab}\Big(t^{(n-1)}_{ikab}\langle jk\Vert ab\rangle + t^{(n-1)}_{jkab}\langle ik\Vert ab\rangle\Big), \qquad \operatorname{Tr}W^{(n)} = E^{(n)} . \label{eq:opmp3-w-trace} $$

The trace follows by setting $i = j$: both halves become
$\tfrac18\sum_{ikab}t_{ikab}\langle ik\Vert ab\rangle$, and together they
are $\tfrac14\sum t\,\langle\cdot\Vert\cdot\rangle = E^{(n)}$. The
symmetrization $(i \leftrightarrow j)$ makes $W$ symmetric, which the Padé
of @sec:opmp3-matrix-pad-models needs.

Spin is conserved along the pair, so $W$ has no $\alpha\beta$ block. Each
spin block splits by the spin of the summed $k$ into a same-spin (SS) and
an opposite-spin (OS) channel, which in the stored blocks of section @sec:mp3-spin-blocked-unrestricted-mp3
read

$$ W^{SS}_{\sigma,ij} = \tfrac18\sum_{kab\in\sigma}c^{\sigma\sigma}_{ikab}K^{\sigma\sigma}_{jkab} + (i\leftrightarrow j), $$
$$ W^{OS}_{\alpha,ij} = \tfrac14\sum_{KaB}c^{\alpha\beta}_{iKaB}K^{\alpha\beta}_{jKaB} + (i\leftrightarrow j), \qquad W^{OS}_{\beta,IJ} = \tfrac14\sum_{kaB}c^{\alpha\beta}_{kIaB}K^{\alpha\beta}_{kJaB} + (I\leftrightarrow J). \label{eq:opmp3-w-channels} $$

The OS prefactor is $\tfrac14$ because, with $k$ of the other spin, the two
orderings $(a\bar B)$ and $(\bar B a)$ of the virtual pair map onto the one
stored $\alpha\beta$ block with the same sign, which doubles the
$\tfrac18$. The traces are the channel
energies of (@eq:mp3-u-spin-blocks): $\operatorname{Tr}W^{SS} = E_{\alpha\alpha} + E_{\beta\beta}$
and $\operatorname{Tr}W^{OS} = E_{\alpha\beta}$, half of it in each spin's OS
block.

The code builds the four blocks in one expression of
`ferric-mp2/src/opmp3.rs::w_channels`:

<!-- excerpt: ferric-mp2/src/opmp3.rs::w_channels -->
```rust
WChannels {
    ss: [same(&c.aa, &k.aa), same(&c.bb, &k.bb)],
    os: [
        symmetrized_contraction(&c.ab, &k.ab, 0.25),
        symmetrized_contraction(&beta_first(&c.ab), &beta_first(&k.ab), 0.25),
    ],
}
```

| Symbol | Code |
|---|---|
| $f\,(Y + Y^{\mathsf T})$, $Y_{ij} = \sum_{\text{rest}}c_{i,\text{rest}}K_{j,\text{rest}}$ | `symmetrized_contraction(c, k, f)` |
| $\tfrac18$ SS, $\tfrac14$ OS | `0.125` inside `same`, `0.25` |
| $c^{\alpha\beta}_{kIaB}$ read with $I$ first | `beta_first` (axes $[1,0,2,3]$) |

A spin with fewer than two occupied orbitals has no same-spin pair; its
$W^{SS}$ is set to exact zeros, since its $c^{\sigma\sigma}_{iiab}$ vanish only
to rounding.

> **Verified equation @eq:opmp3-w-channels** · the SS/OS split of (@eq:opmp3-w-trace)
>
> In a spin-orbital model whose amplitudes and integrals are independent
> symbols, constrained only by antisymmetry and spin conservation, the
> $k$-in-$\bar\sigma$ part of each spin block of (@eq:opmp3-w-trace) equals the OS form of
> (@eq:opmp3-w-channels) with the $\tfrac14$ prefactor and the plain $\alpha\beta$ integrals;
> the $k$-in-$\sigma$ part equals the SS form; the $\alpha\beta$ block of $W$ is
> zero; and the traces are the `u_mp3` channel energies.
>
> | | |
> |---|---|
> | Proof | `scripts/opmp3_identities_sympy.py`, checks a1–a4 (claim a3) |
> | Negative control | mutation `os_eighth` ($\tfrac18$ on the OS channel) turns a3 and a4 red; `w_unsymmetrized` turns a2–a4 red |
> | Runner | `crates/ferric-python/tests/test_opmp3_identities_sympy.py` |
> | Code | `ferric-mp2/src/opmp3.rs::w_channels` |
> | Code test | `eq18_channels_equal_the_k_spin_split_of_spin_orbital_eq11a` in `crates/ferric-mp2/tests/opmp3.rs` (OH UHF: the blocks expanded to full spin-orbital tensors) |
>
> <!-- verified: id=opmp3.w.channels; script=scripts/opmp3_identities_sympy.py; claim=a3; runner=crates/ferric-python/tests/test_opmp3_identities_sympy.py; code=ferric-mp2/src/opmp3.rs::{w_channels,symmetrized_contraction,beta_first}; rust_test=ferric-mp2/tests/opmp3.rs::eq18_channels_equal_the_k_spin_split_of_spin_orbital_eq11a; registry=opmp3 -->

> **Verified equation @eq:opmp3-w-trace** · $\operatorname{Tr}W^{(n)} = E^{(n)}$
>
> Symbolically, $\operatorname{Tr}W = \tfrac14\sum c\,\langle ij\Vert ab\rangle$
> for any antisymmetric amplitudes (check d1). Numerically, on a random
> antisymmetrized Hamiltonian in six spin orbitals with three occupied,
> $\operatorname{Tr}W^{(2)}$ and $\operatorname{Tr}W^{(3)}$ built from $c^{(1)}$ and
> $c^{(2)}$ equal the brute-force Rayleigh–Schrödinger $E_2$ and
> $E_3 = \langle\psi_1|V - E_1|\psi_1\rangle$ in the 20-determinant space to
> $10^{-12}$ relative (check d2), an independent route.
>
> | | |
> |---|---|
> | Proof | `scripts/opmp3_identities_sympy.py`, checks d1, d2 (claim d2) |
> | Negative control | mutation `w_unsymmetrized` (the $(i\leftrightarrow j)$ half dropped) turns d1 and d2 red |
> | Runner | `crates/ferric-python/tests/test_opmp3_identities_sympy.py` |
> | Code | `ferric-mp2/src/opmp3.rs::{w_matrices,WChannels}` |
> | Code test | `series_limit_equals_mp3_and_traces_equal_channel_energies` in `crates/ferric-mp2/tests/opmp3.rs` |
>
> <!-- verified: id=opmp3.w.trace; script=scripts/opmp3_identities_sympy.py; claim=d2; runner=crates/ferric-python/tests/test_opmp3_identities_sympy.py; code=ferric-mp2/src/opmp3.rs::{w_matrices,WChannels}; rust_test=ferric-mp2/tests/opmp3.rs::series_limit_equals_mp3_and_traces_equal_channel_energies; registry=opmp3 -->

## The matrix Padé and the models {#opmp3-matrix-pad-models}

Start from the scalar Padé. Write the series with a counting parameter
$z$, $E_2 + zE_3 + \dots$, and expand the Padé in $z$:

$$ \frac{E_2^2}{E_2 - zE_3} = \frac{E_2}{1 - zE_3/E_2} = E_2 + zE_3 + z^2\frac{E_3^2}{E_2} + z^3\frac{E_3^3}{E_2^2} + \dots $$

It reproduces the first two orders and continues them as a geometric series
with ratio $E_3/E_2$. The matrix version replaces $E_2$ and $E_3$ by the
matrices whose traces they are. For symmetric $A = W^{(2)}$ and
$B = xW^{(3)}$,

$$ \mathcal P(A,B) = A\,(A-B)^{-1}A, \qquad \operatorname{Tr}\mathcal P(A,zB) = \operatorname{Tr}A + z\operatorname{Tr}B + z^2\operatorname{Tr}\big[BA^{-1}B\big] + O(z^3) . \label{eq:opmp3-pade} $$

To get the expansion, factor $A - zB = A(1 - zA^{-1}B)$, invert as a
Neumann series, $(A - zB)^{-1} = A^{-1} + zA^{-1}BA^{-1} + z^2A^{-1}BA^{-1}BA^{-1} + \dots$,
and multiply by $A$ on both sides. The first two Taylor coefficients of the
trace are $E^{(2)}$ and $E^{(3)}$, so the series limit of every model is
MP3.

Check the limits. At $B = 0$, $\mathcal P(A, 0) = AA^{-1}A = A$: the resummation
with no third-order term is MP2. For a $1\times 1$ block $\mathcal P$ is the scalar
Padé $a^2/(a-b)$; for commuting $A$ and $B$ each common eigenvector gets it.

Why does the matrix form fix size consistency? For two fragments far apart
every occupied orbital sits on one of them, and $W$ has no elements
between orbitals on different fragments: $A$ and $B$ are block diagonal.
Inverses and products of block-diagonal matrices are block diagonal, so
$\mathcal P$ is the block-diagonal
matrix of each fragment's own $\mathcal P$, and its trace is the sum of the
fragments' traces. The scalar Padé of the summed traces is not, since
$(a_1+a_2)^2/(a_1+a_2-b_1-b_2) \ne a_1^2/(a_1-b_1)+a_2^2/(a_2-b_2)$ in
general. ferric keeps it (P-MP3) as the negative control.

The code diagonalizes the symmetrized $A - B = V\Lambda V^{\mathsf T}$, so
$(A-B)^{-1} = V\Lambda^{-1}V^{\mathsf T}$, and forms
$\mathcal P = (AV)\Lambda^{-1}(AV)^{\mathsf T}$ from
`ferric-mp2/src/opmp3.rs::pade`:

<!-- excerpt: ferric-mp2/src/opmp3.rs::pade -->
```rust
let av = ak.dot(&v);
let mut scaled = av.clone();
for (mut col, &l) in scaled.columns_mut().into_iter().zip(lam.iter()) {
    col /= l;
}
let pk = scaled.dot(&av.t());
```

| Symbol | Code |
|---|---|
| $A$ on its non-zero rows | `ak` |
| $V$, $\Lambda$ | `v`, `lam` (from `eigh` of $\tfrac12[(A-B) + (A-B)^{\mathsf T}]$) |
| $\mathcal P$ on the kept rows | `pk` |

Rows on which $A$ is identically zero (a channel with no pairs) are left
out, so $\mathcal P(0,0) = 0$. An eigenvalue of $A - B$ below $10^{-12}\max|\lambda|$
is a singular denominator and returns an error.

The models are traces over both spins. OP-MP3 resums each spin's full
$W$; SOP-MP3 resums the same-spin and opposite-spin channels separately,
each with its own scale on $W^{(3)}$; SSD-OPMP3 damps only the same-spin
third order:

$$ E_c^{\text{OP-MP3}(x)} = \sum_\sigma\operatorname{Tr}\mathcal P\big(W^{(2)}_\sigma,\;xW^{(3)}_\sigma\big), \qquad W_\sigma = W^{SS}_\sigma + W^{OS}_\sigma , $$
$$ E_c^{\text{SOP-MP3}(x_{ss},x_{os})} = \sum_\sigma\Big[\operatorname{Tr}\mathcal P\big(W^{(2),SS}_\sigma, x_{ss}W^{(3),SS}_\sigma\big) + \operatorname{Tr}\mathcal P\big(W^{(2),OS}_\sigma, x_{os}W^{(3),OS}_\sigma\big)\Big], \qquad E_c^{\text{SSD-OPMP3}(x_{ss})} = E_c^{\text{SOP-MP3}(x_{ss},1)} . \label{eq:opmp3-4} $$

`Opmp3Models::evaluate` reports MP2 ($\operatorname{Tr}W^{(2)}$), MP3, the
scalar Padé (P-MP3), OP-MP3 and SOP-MP3 at $x = 1$, and SSD-OPMP3 at the
run's $x_{ss}$. Unless the input sets it, $x_{ss}$ is the value the paper
prints under each reference in its Figure 3 (`PAPER_X_SS`):

| Reference | hf | pbe0 | pbe | spw92 | r2scan | wb97x-v | wb97m-v | koomp2 |
|---|---|---|---|---|---|---|---|---|
| $x_{ss}$ | 0 | 0.50 | 0.70 | 0.75 | 0.60 | 0.50 | 0.50 | 0.45 |

The paper rounds each fitted value to a multiple of 0.05. Two are set by
hand: the HF fit is negative ($-0.164$) and is set to 0, and the ωB97X-V
fit ($0.470$) is set to 0.5 to match the other hybrids. A reference with no
printed value and no explicit `x_ss` is an error.

> **Verified equation @eq:opmp3-pade** · Padé series, scalar limit, size consistency
>
> For symbolic symmetric $2\times2$ $A$, $B$, $\mathcal P(A,zB) = A + zB + z^2BA^{-1}B + O(z^3)$
> element by element (b1); the $1\times1$ case is $a^2/(a-b)$ (b2); commuting
> blocks give the per-eigenvalue scalar Padé (b3). For a block-diagonal pair
> $\operatorname{Tr}\mathcal P$ is the sum of the blocks' traces (c1), while the scalar
> Padé of the summed traces is not (c2: $-8/3$ against $-3$ on the
> counterexample $A_1 = A_2 = -1$, $B_1 = -\tfrac12$, $B_2 = 0$), except for
> identical copies (c3). Numerically, $\operatorname{Tr}\mathcal P$ equals the paper's
> eigen route $\sum_i(S^{-1}AS)_{ii}/(1-\zeta_i)$, $\zeta = \operatorname{eig}(A^{-1}B)$,
> to $10^{-12}$ (check N).
>
> | | |
> |---|---|
> | Proof | `scripts/opmp3_identities_sympy.py`, checks b1–b3, c1–c3, N (claim b1) |
> | Negative control | `pade_swapped` ($(A-B)A^{-1}(A-B)$) turns b1–b3 and N red; `scalar_in_block` turns b1, b3, c1 and N red |
> | Runner | `crates/ferric-python/tests/test_opmp3_identities_sympy.py` |
> | Code | `ferric-mp2/src/opmp3.rs::{pade,pade_trace,op_mp3,sop_mp3,ssd_opmp3,scalar_pade}` |
> | Code test | `pade_taylor_coefficients_are_e2_e3_and_the_second_order_term` and `models_are_size_consistent_and_the_scalar_pade_is_not` in `crates/ferric-mp2/tests/opmp3.rs` |
>
> <!-- verified: id=opmp3.pade; script=scripts/opmp3_identities_sympy.py; claim=b1; runner=crates/ferric-python/tests/test_opmp3_identities_sympy.py; code=ferric-mp2/src/opmp3.rs::{pade,pade_trace,op_mp3,sop_mp3,ssd_opmp3,scalar_pade}; rust_test=ferric-mp2/tests/opmp3.rs::pade_taylor_coefficients_are_e2_e3_and_the_second_order_term; registry=opmp3 -->

Every model on an HF reference for water in cc-pVDZ, from the `589b50832`
build. The run uses exact four-centre integrals, so its MP2 and MP3 differ
from the RI values of section @sec:mp3, by 0.015 mEh (MP2) and 0.095 mEh (MP3). The traces of
$W^{(2)}$ and $W^{(3)}$ reproduce the MP2 and MP3 rows:

```python
import numpy as np
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")

r = ferric.run_opmp3(mol, bs, reference="hf")          # exact four-centre integrals, x_ss = 0 for HF
print(f"E_HF[rho] {r.e_hf:.8f}  E_NBS {r.e_nbs:.3e}  x_ss {r.x_ss}")
for model, e in r.correlation.items():
    print(f"  {model:10s} {e:.8f} Ha")
w2, w3 = r.w(2), r.w(3)
tr2 = sum(np.trace(m) for m in w2.values())
tr3 = sum(np.trace(m) for m in w3.values())
print(f"Tr W2 {tr2:.8f}  Tr W3 {tr3:.8f}  Tr W2 + Tr W3 {tr2 + tr3:.8f}")
```

```text
E_HF[rho] -76.02676800  E_NBS -6.200e-29  x_ss 0.0
  mp2        -0.20404841 Ha
  mp3        -0.21083219 Ha
  p-mp3      -0.21106548 Ha
  op-mp3     -0.21139968 Ha
  sop-mp3    -0.21211404 Ha
  ssd-opmp3  -0.21559413 Ha
Tr W2 -0.20404841  Tr W3 -0.00678378  Tr W2 + Tr W3 -0.21083219
```

SSD-OPMP3 gives the largest correlation energy of the six because the HF
reference uses $x_{ss} = 0$. The same-spin channel then stays at its MP2
value, which drops the positive same-spin third order, and only the
opposite-spin channel is resummed.

## The reference {#opmp3-reference}

The reference may be Hartree–Fock or Kohn–Sham, but the perturbation
theory is always built on the Hartree–Fock Fock operator of the reference
density. The SCF supplies the orbitals and the density; the Fock operator
of the denominators and of $E_{\mathrm{NBS}}$ is the Hartree–Fock one built
from that density. From the converged spin densities $D_\sigma$,

$$ F_\sigma = h + J[D_\alpha + D_\beta] - K[D_\sigma], \qquad E_{\mathrm{HF}}[\rho] = E_{nn} + \tfrac12\sum_\sigma\operatorname{Tr}\big[D_\sigma(h + F_\sigma)\big], $$
$$ E_{\mathrm{NBS}} = \sum_\sigma\sum_{i\,\text{active},\,a}\frac{(F^\sigma_{ia})^2}{\varepsilon_{i\sigma} - \varepsilon_{a\sigma}}, \qquad E = E_{\mathrm{HF}}[\rho] + E_{\mathrm{NBS}} + E_c . \label{eq:opmp3-5} $$

$h$ is the SCF's own one-electron operator, including ECP and X2C terms
when the SCF used them. The occupied and virtual blocks
of each $F_\sigma$ are diagonalized separately in the SCF orbitals
(semicanonicalization), which leaves the density and $E_{\mathrm{HF}}[\rho]$
unchanged and gives the orbital energies of the denominators of (@eq:mp3-u-spin-blocks);
what remains of $F^\sigma_{ia}$ enters through $E_{\mathrm{NBS}}$. The driver
runs RHF or RKS for a singlet and ROHF or ROKS otherwise, with exact
$J$ and $K$ and an unconverged SCF as an error; `opmp3_on` also
takes a converged UHF, for which $F^\sigma_{ia} = 0$ and $E_{\mathrm{NBS}} = 0$.
The amplitude stage uses exact four-centre integrals by default, or RI when
an auxiliary basis is given.

$E_{\mathrm{NBS}}$ is second-order perturbation theory for the single
excitations: $\langle\Phi_i^a|H|0\rangle = F^\sigma_{ia}$ in the
semicanonical basis, squared and divided by the orbital-energy gap, which
is negative. Frozen-core orbitals are left out. The loop of
`SemicanonicalSpin::singles_energy` starts at the first active orbital:

<!-- excerpt: ferric-mp2/src/opmp3_reference.rs::singles_energy -->
```rust
for i in first..self.nocc {
    for (a, &f) in self.f_ov.row(i).iter().enumerate() {
        e += f * f / (self.eps[i] - self.eps[self.nocc + a]);
    }
}
```

> **Verified equation @eq:opmp3-5** · reference energy and non-Brillouin singles
>
> A random antisymmetrized Hamiltonian in 6 spin orbitals (3 occupied) is
> built so that the Fock operator of the reference determinant is diagonal
> in the occupied and virtual blocks and has a random $F_{ia}$ block. In the
> 20-determinant space, $\langle 0|H|0\rangle = \tfrac12\sum_i(h_{ii} + F_{ii})$
> (e1), and brute-force Rayleigh–Schrödinger $E_2$ equals
> $E_{\mathrm{NBS}} + \operatorname{Tr}W^{(2)}$ (e2). On this model
> $E_{\mathrm{NBS}} = -3.0\times10^{-2}$ Ha, about half of $E_2$, so a wrong
> singles term cannot hide.
>
> | | |
> |---|---|
> | Proof | `scripts/opmp3_identities_sympy.py`, checks e1, e2 (claim e2) |
> | Negative control | mutation `nbs_gap_flipped` ($\varepsilon_a - \varepsilon_i$ in the denominator) turns e2 red |
> | Runner | `crates/ferric-python/tests/test_opmp3_identities_sympy.py` |
> | Code | `ferric-mp2/src/opmp3_reference.rs::{opmp3_reference,singles_energy}` |
> | Code test | `reference_path_rebuilds_e_hf_and_e_nbs_and_matches_pyscf_rohf` in `crates/ferric-mp2/tests/opmp3.rs` |
>
> <!-- verified: id=opmp3.reference; script=scripts/opmp3_identities_sympy.py; claim=e2; runner=crates/ferric-python/tests/test_opmp3_identities_sympy.py; code=ferric-mp2/src/opmp3_reference.rs::{opmp3_reference,singles_energy}; rust_test=ferric-mp2/tests/opmp3.rs::reference_path_rebuilds_e_hf_and_e_nbs_and_matches_pyscf_rohf; registry=opmp3 -->

The model has no frozen core; the loop above skips frozen orbitals by its
start index. The same quantities are also checked against independent
codes: PySCF's ROHF $E_2$ and $E_3$ channels on OH, and the Q-Chem 6.4
values of the paper's own tests for $E_{\mathrm{HF}}[\rho]$, $E_{\mathrm{NBS}}$,
$\operatorname{Tr}W^{(2)}$ and $\operatorname{Tr}W^{(3)}$ (table below).

## The closed-shell RI route {#opmp3-closed-shell-ri}

Everything above is written for the spin-blocked amplitudes, which hold
three $o^2v^2$ blocks for each of $K$, $c^{(1)}$ and $c^{(2)}$. A closed-shell
reference does not need them. For RHF, and for RKS, the Hartree–Fock Fock
matrices of (@eq:opmp3-5) are the same for both spins because $D_\alpha = D_\beta$, so the
semicanonical orbitals and energies are too, and every spin block is fixed
by the opposite-spin one. Write $T_{ij}^{ab} = c^{\alpha\beta}_{iJaB}$ for that block
and $D_{ij}^{ab} = \varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b$. Then
$c^{\alpha\alpha}_{ijab} = c^{\beta\beta}_{ijab} = T_{ij}^{ab} - T_{ij}^{ba}$,
$T_{ij}^{ab} = T_{ji}^{ba}$, and the $\alpha\beta$ residual of the spin-blocked
MP3 of section @sec:mp3-spin-blocked-unrestricted-mp3 becomes, after the $\alpha\alpha$ and $\beta\beta$ amplitudes are
replaced by $T - T^{ba}$ and the ring terms are collected,

$$ T^{(1)}_{ij,ab} = \frac{(ia|jb)}{D_{ij}^{ab}}, \qquad R_{ij}^{ab} = \sum_{cd}(ac|bd)\,T_{ij}^{cd} + \sum_{kl}(ik|jl)\,T_{kl}^{ab} + Z_{ia,jb} + Z_{jb,ia}, \qquad T^{(2)} = \frac{R[T^{(1)}]}{D}, $$
$$ Z_{ia,jb} = \sum_{kc}\big[2(kc|jb) - (kj|bc)\big]T_{ik}^{ac} - \sum_{kc}(kc|jb)\,T_{ik}^{ca} - \sum_{kc}(ki|bc)\,T_{kj}^{ac} . \label{eq:opmp3-cs-residual} $$

The first two sums of $Z$ are the direct rings (the $\alpha\alpha$ amplitude
contributes $2T - T^{ca}$ against $(kc|jb)$, the $\alpha\beta$ one $-T$
against $(kj|bc)$); the third is the $\alpha\beta$ exchange ring
$-\sum_{kC}(ki|BC)\,t_{kJaC}$. Its partner $-\sum_{Kc}(KJ|ac)\,t_{iKcB}$ is the
third term of $Z_{jb,ia}$ by the pair symmetry of $T$. These are the ring
terms of the closed-shell LCCD of `ferric-mp2/src/lccd_cepa0.rs` (whose
residual is MP3's with the driver $(ia|jb)$ and the Fock term moved to the
other side).

The W matrices of (@eq:opmp3-w-channels) need only $T$ and $(ja|kb)$. With
$k$ of the same spin, $\tfrac18\sum c^{\sigma\sigma}K^{\sigma\sigma}$ doubles over
the antisymmetry of $K^{\sigma\sigma}$; with $k$ of the other spin it is the OS
form as it stands:

$$ Y^{OS}_{ij} = \sum_{kab}T_{ik}^{ab}(ja|kb), \quad Y^{SS}_{ij} = \sum_{kab}\big(T_{ik}^{ab} - T_{ik}^{ba}\big)(ja|kb), \quad W^{OS}_\sigma = \tfrac14\big(Y^{OS} + Y^{OS\mathsf T}\big), \quad W^{SS}_\sigma = \tfrac14\big(Y^{SS} + Y^{SS\mathsf T}\big), \label{eq:opmp3-cs-w} $$

for both $\sigma$, from $T^{(1)}$ for $W^{(2)}$ and $T^{(2)}$ for $W^{(3)}$. The
channel energies are $E_{\alpha\alpha} = E_{\beta\beta} = \tfrac12\operatorname{Tr}Y^{SS}$ and
$E_{\alpha\beta} = \operatorname{Tr}Y^{OS}$. Every model of @sec:opmp3-matrix-pad-models is a function of these
four matrices per order, so the route changes nothing downstream; with one
occupied orbital $W^{SS}$ is set to exact zeros, as in the spin-blocked code.

Every integral comes from the dressed RI factors
$B^P_{pq}$, $(pq|rs) = \sum_P B^P_{pq}B^P_{rs}$, and no $o^2v^2$ integral tensor or
$v^4$ block is formed:

- $T^{(1)}$ and the $(ja|kb)$ of (@eq:opmp3-cs-w) are rebuilt one $k$ at a time,
  $K_k = B_{ov}^{\mathsf T}B_{ov}[:,k,:]$ ($o v \times v$).
- The pp ladder is the pair-packed RI panel contraction of
  `ferric-tensors/src/contract/ladder.rs`, the one closed-shell CCSD and LinLCCD
  use (section @sec:linlccd-closed-shell-ri), in blocks of a fixed number of packed
  pairs $a \le b$, each block one pass over $B_{vv}$. The block size is the
  first memory knob: the largest the budget admits.
- The hh ladder is a GEMM of $(ik|jl)$ at $[(ij),(kl)]$ ($o^4$) into $R$, one
  per panel of $T^{(1)}$ read.
- The rings run one $k$ at a time with $g_k = (kc|jb)$, $J_k = (kj|bc)$ and
  $M_k = 2g_k - J_k$, each $v\times ov$. For each $i$, $X = T_{ik}M_k - T_{ik}^{\mathsf T}g_k$
  holds the two direct rings of $Z_{ia,\cdot}$ and $C = T_{ki}J_k$ the exchange
  ring of $Z_{\cdot\, b,\cdot}$; both go into $R$ doubled, and the pair
  symmetrization $\tfrac12(R + R^{\rm swap})$,
  $R^{\rm swap}_{ij,ab} = R_{ji,ba}$, turns $2Z_{ia,jb}$ into $Z_{ia,jb} + Z_{jb,ia}$
  (the ladders are already pair symmetric). It is applied, with the division
  by $D$, as $W^{(3)}$ reads each column of $T^{(2)}$, so neither the
  symmetrized $R$ nor $T^{(2)}$ is stored. Three $v\times v\times ov$ GEMMs
  per $(i,k)$, $6o^3v^3$ flops.

The body of the ring loop, for one $k$ and a panel `r` of first indices of
$R$, `ferric-mp2/src/opmp3_closed_shell.rs::ring_k_terms`:

<!-- excerpt: ferric-mp2/src/opmp3_closed_shell.rs::ring_k_terms -->
```rust
if r.columns_of(Fixed::First(i)).is_some() {
    with_pair_slab(t1, (no, nv), (i, k), buf, |tik| {
        let mut x = Array2::zeros((nv, no * nv));
        gemm_acc(1.0, tik, kern.m.view(), &mut x.view_mut());
        gemm_acc(-1.0, tik.t(), kern.g.view(), &mut x.view_mut());
        r.add(Fixed::First(i), false, 2.0, x.view());
    })?;
}
let (l0, l1) = r.range;
with_pair_slab(t1, (no, nv), (k, i), buf, |tki| {
    let mut c = Array2::zeros((nv, (l1 - l0) * nv));
    let j = kern.j.slice(s![.., l0 * nv..l1 * nv]);
    gemm_acc(1.0, tki, j, &mut c.view_mut());
    r.add(Fixed::Second(i), false, -2.0, c.view());
})?;
```

| Symbol | Code |
|---|---|
| $T_{ik}$, $T_{ki}$ ($v\times v$ slabs $[a,c]$) | `tik`, `tki` from `with_pair_slab(t1, (no, nv), (i, k), ..)`, `(k, i)` |
| $g_k$, $J_k$, $M_k$ | `g`, `j`, `m` of `RingKernels` |
| $2X$ into $R_{i\,\cdot}$, $-2C$ into $R_{\cdot\, i}$ | `SlabPanel::add` at `Fixed::First(i)` with 2, at `Fixed::Second(i)` with −2 |

MP3 is this route stopped early:
`ferric-mp2/src/opmp3_closed_shell.rs::cs_mp3_energies` takes
$E^{(3)} = \sum R\,T^{(1)}$ panel by panel, so it stores no $R$ and forms no $W$.

Two $o^2v^2$ tensors exist, $T^{(1)}$ and $R$, next to $B_{oo}$, $B_{ov}$ and
$B_{vv}$; the plan `cs_opmp3_memory_plan` charges each stage's co-resident set.
When they do not all fit, tensors move to scratch disk in a fixed order:
$T^{(1)}$ first; then $R$, formed a panel of first indices $i$ at a time with
the pp ladder kept packed over $a \le b$ beside it; last $B_{vv}$, which is
recomputed from the integrals when the disk has no room either. The panel
widths follow from the molecule and the budget alone, so the energy has the
same bits wherever the tensors live. For the uracil dimer of S22 in
aug-cc-pVDZ (16 frozen core, aug-cc-pVDZ-RIFIT: $o = 42$, $v = 382$, 440 basis
and 1336 auxiliary functions) the closed-shell route needs 7.09 GB to keep
everything in memory and 1.42 GB at its minimum; the spin-blocked route needs
9.97 GB and 0.81 GB. For the adenine-thymine pairs ($o = 49$, $v = 468$) the
minimum is 2.74 GB, set by the packed $\tau^\pm$. A closed-shell reference
with RI integrals takes this route by default; open shells and exact
integrals take the spin-blocked one, which is also its test oracle. The CLI
checks the route's minimum before the SCF.

> **Verified equation @eq:opmp3-cs-residual** · the closed-shell residual and W matrices are the spin-orbital ones
>
> With every spatial integral an independent symbol (8-fold symmetry only)
> and rational orbital energies, two occupied and two virtual orbitals: the
> closed-shell $R$ of (@eq:opmp3-cs-residual) equals the $\alpha\beta$ block of the
> spin-orbital MP3 residual and $R_{ij}^{ab} - R_{ij}^{ba}$ its $\alpha\alpha$ block
> (C1); (@eq:opmp3-cs-w) from $T^{(1)}$ and from $T^{(2)}$ equals the $k$-spin split of
> the spin-orbital $W^{(2)}$ and $W^{(3)}$ for both spins (C2, C3); and the
> traces are the channel energies (C4). All are exact polynomial identities.
>
> | | |
> |---|---|
> | Proof | `scripts/opmp3_closed_shell_sympy.py`, claims C1–C4 (claim C1) |
> | Negative control | `ring_no_swap` (no $Z_{jb,ia}$) and `drop_exchange` turn C1 and C3 red; `ss_unsymmetrized` turns the SS checks of C2–C4 red |
> | Runner | `crates/ferric-python/tests/test_opmp3_closed_shell_sympy.py` |
> | Code | `ferric-mp2/src/opmp3_closed_shell.rs::{cs_opmp3_w,ring_k_terms,symmetrize_pairs,YAccumulator}` |
> | Code test | `water_hf_frozen_core_closed_shell_equals_spin_blocked` in `crates/ferric-mp2/tests/opmp3_closed_shell.rs` (every model, both channels and every W element against the spin-blocked route, 1e-10 Eh) |
>
> <!-- verified: id=opmp3.closed-shell-ri; script=scripts/opmp3_closed_shell_sympy.py; claim=C1; runner=crates/ferric-python/tests/test_opmp3_closed_shell_sympy.py; code=ferric-mp2/src/opmp3_closed_shell.rs::{cs_opmp3_w,ring_k_terms,symmetrize_pairs,YAccumulator}; rust_test=ferric-mp2/tests/opmp3_closed_shell.rs::water_hf_frozen_core_closed_shell_equals_spin_blocked; registry=opmp3 -->

## What is anchored {#opmp3-anchored}

| Quantity | Systems | Agreement | Bar | Test |
|---|---|---|---|---|
| $\operatorname{Tr}W^{(2)} + \operatorname{Tr}W^{(3)}$ vs MP2 + MP3 of `mp3.rs` (RI); channel traces vs `u_mp3` channel energies | H2O RHF, OH UHF | rounding | 1e-12 Ha (traces), 1e-10 Ha (vs `mp3.rs`) | `crates/ferric-mp2/tests/opmp3.rs` |
| Taylor coefficients of OP-MP3($x$): $E_2$, $E_3$, $\sum_\sigma\operatorname{Tr}W_3W_2^{-1}W_3$ | H2O | central-difference truncation | derived in the test | `crates/ferric-mp2/tests/opmp3.rs` |
| size consistency: every model additive, the scalar Padé not | N2 ⋯ CH4 at 100 Å / cc-pVDZ | SCF floor | 1e-9 Ha; scalar Padé must miss by > 1e-6 | `crates/ferric-mp2/tests/opmp3.rs` |
| closed-shell RI route vs the spin-blocked RI route: every model, $E_2$ and $E_3$ channels, every element of $W^{(2)}$, $W^{(3)}$ | H2O HF (all electron, frozen core), H2O PBE0, He / cc-pVDZ, cc-pVDZ-RI | rounding | 1e-10 Ha | `crates/ferric-mp2/tests/opmp3_closed_shell.rs` |
| reference path: $E_{\mathrm{HF}}[\rho]$, $E_{\mathrm{NBS}}$ (zero for RHF, UHF), ROHF $E_2$, $E_3$ channels vs PySCF | OH / cc-pVDZ | | derived in the test | `crates/ferric-mp2/tests/opmp3.rs` |
| $E_{\mathrm{HF}}[\rho]$, $E_{\mathrm{NBS}}$, $\operatorname{Tr}W^{(2)}$ (SS, OS), $\operatorname{Tr}W^{(3)}$ vs Q-Chem 6.4 | CH2 ³B1, CH3, CN, HCO, H2O, He, H / cc-pVDZ; HF and PBE0 references | HF: printed digits; PBE0: grid difference | half the last printed digit (HF); 1e-5 / 1e-4 Ha (PBE0) | `crates/ferric-mp2/tests/opmp3_qchem.rs` |
| resummation on the paper's own $W$ matrices vs its per-reaction W4-17 TAE errors | 12 reactions, HF, PBE0, κOOMP2 references | printed 1e-6 kcal/mol | 1e-5 kcal/mol | `crates/ferric-mp2/tests/opmp3_paper.rs` |

The grade in `site/src/reference/validation.md` is Smoke: no committed test
pins an end-to-end OP-MP3 total against an independent code. The rows above
pin every ingredient of the total. What Proven needs is one OP-MP3 or
SSD-OPMP3 total energy from Q-Chem on one molecule, compared in a test.

## Known limits {#opmp3-limits}

- Energy only: no gradient.
- The reference is exact-$J/K$ only. Open shells and exact integrals hold the
  spin-blocked MP3 tensors of section @sec:mp3-spin-blocked-unrestricted-mp3 and their memory peak;
  closed shells with RI hold two $o^2v^2$ tensors (@sec:opmp3-closed-shell-ri), still more
  than fits a few GB at S22 dimer size in aug-cc-pVDZ.
- `PAPER_OP_MP3_X` (0.7890, the paper's fitted OP-MP3 scale on κOOMP2
  references) is defined in `opmp3.rs` but no run uses it: OP-MP3 is always
  reported at $x = 1$.

## Sources {#opmp3-sources}

| Source | Used for |
|---|---|
| Bystrom, Berkelbach and Hait, arXiv:2609.25330 | the method, Eqs. 11a, 13, 14, 18–22, the $x_{ss}$ values of Figure 3 |
| `crates/ferric-mp2/src/opmp3.rs`, `opmp3_reference.rs`, `opmp3_driver.rs`, `opmp3_closed_shell.rs` | implementation |
| `scripts/opmp3_identities_sympy.py`, `scripts/opmp3_closed_shell_sympy.py` | proofs |
| `crates/ferric-mp2/tests/opmp3.rs`, `opmp3_qchem.rs`, `opmp3_paper.rs`, `opmp3_closed_shell.rs` | anchors |
