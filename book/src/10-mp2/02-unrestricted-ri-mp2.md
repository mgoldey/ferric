# Unrestricted RI-MP2 {#unrestricted-ri-mp2}

<!-- status: ready; registry: u-ri-mp2 -->

A radical such as OH has one more $\alpha$ electron than $\beta$. Exchange
acts only between electrons of the same spin, so an $\alpha$ electron and a
$\beta$ electron feel different Fock operators, and UHF gives them
different spatial orbitals. Section @sec:closed-shell-ri-mp2 relied on one set of spatial
orbitals for both spins, so it does not apply. Unrestricted RI-MP2 (UMP2)
keeps the two sets apart and sums the correlation energy in three spin
blocks. The UHF determinant need not be an eigenfunction of $\hat S^2$,
and UMP2 inherits that spin contamination: MP2 "cannot be recommended for
open shell systems when there is significant spin contamination"
(dissertation, chapter 5, section 5.1).

| Entry point | Location |
|---|---|
| Rust | `ferric-mp2/src/u_rimp2.rs::u_ri_mp2` |
| CLI | `method.kind = "rimp2"` on a molecule with multiplicity > 1; UHF reference, or ROHF with `[mp2] reference = "rohf"` |
| Python | `run_rimp2` (an open-shell molecule runs UMP2; `reference="rohf"` selects ROHF orbitals; `result.reference` says which) |

Index convention: $i, j, a, b$ are $\alpha$ orbitals and
$\bar\imath, \bar\jmath, \bar a, \bar b$ are $\beta$ orbitals. The code names
the $\beta$ indices with capitals (`I`, `J`, `A`, `B`). The factors
$B^P_{ia}$ of (@eq:closed-shell-ri-mp2-4) are built once per spin, each from its own orbitals,
with one shared auxiliary metric.

## The energy {#unrestricted-ri-mp2-energy}

Start again from the spin-orbital energy (@eq:closed-shell-ri-mp2-1), now with per-spin
canonical orbitals. The operator $1/r_{12}$ does not act on spin, so
$\langle ij|ab\rangle = (ia|jb)$ is nonzero only when $i$ and $a$ have the
same spin, and $j$ and $b$ have the same spin. Split the sum by the spins of
the two occupied orbitals.

**Both $\alpha$.** Both virtuals must be $\alpha$ too, and both the direct
and the exchange integral survive. The antisymmetrized integral is

$$ K_{ijab} = (ia|jb) - (ib|ja) , $$

and the block keeps the $\tfrac14$ of (@eq:closed-shell-ri-mp2-1). The $\beta\beta$ block is the
same with every index barred.

**One $\alpha$, one $\beta$.** Take $i$ to be $\alpha$ and $\bar\jmath$ to
be $\beta$. The exchange integral $(i\bar b|\bar\jmath a)$ would need $i$
and $\bar b$ to share a spin, so it vanishes. The direct term survives when
the virtuals are $(a, \bar b)$. When they are $(\bar b, a)$, only the
exchange term survives, and it squares to the same number. So this ordering
of the occupied pair gives $\tfrac14 \cdot 2 \sum (ia|\bar\jmath\bar b)^2/\Delta$.
The ordering with the $\beta$ orbital first gives the same again, which
cancels the $\tfrac14$.

Collect the blocks:

$$ E^{(2)} = E_{\alpha\alpha} + E_{\beta\beta} + E_{\alpha\beta}, \label{eq:unrestricted-ri-mp2-1} $$

$$ E_{\alpha\alpha} = -\frac14 \sum_{ijab} \frac{\big[(ia|jb) - (ib|ja)\big]^2}{\Delta_{ij}^{ab}}, \qquad E_{\alpha\beta} = -\sum_{i\bar\jmath a\bar b} \frac{(ia|\bar\jmath\bar b)^2}{\Delta_{i\bar\jmath}^{a\bar b}} , \label{eq:mp2-u-spin-blocks} $$

and $E_{\beta\beta}$ is $E_{\alpha\alpha}$ with every index barred. Each
denominator uses the orbital energies of the spins it names:
$\Delta_{i\bar\jmath}^{a\bar b} = \varepsilon_a + \varepsilon_{\bar b} - \varepsilon_i - \varepsilon_{\bar\jmath}$.

The factor $\tfrac14$ in $E_{\alpha\alpha}$ counts each antisymmetrized
pair four times: once per ordering of $(i,j)$ and once per ordering of
$(a,b)$. The sum over $i<j$, $a<b$ without the $\tfrac14$ is the same
number. The opposite-spin block has no exchange integral and no double
counting.

Check the closed-shell limit. Give both spins the same orbitals. The
opposite-spin block is then $E_{\mathrm{OS}}$ of (@eq:mp2-cs-spin-adaptation) term by term. The
two same-spin blocks add to

$$ E_{\alpha\alpha} + E_{\beta\beta} = -\frac12 \sum_{ijab} \frac{(ia|jb)^2 - 2(ia|jb)(ib|ja) + (ib|ja)^2}{\Delta_{ij}^{ab}} . $$

Relabel $a \leftrightarrow b$ in the last term. The denominator does not
change, and $(ib|ja)^2$ becomes $(ia|jb)^2$. The bracket becomes
$2(ia|jb)^2 - 2(ia|jb)(ib|ja)$, and the sum is $E_{\mathrm{SS}}$ of (@eq:mp2-cs-spin-adaptation).
So the grouping

$$ E_{\mathrm{SS}} = E_{\alpha\alpha} + E_{\beta\beta}, \qquad E_{\mathrm{OS}} = E_{\alpha\beta} $$

carries over to open shells, and the SCS weights of section @sec:scs-and-kappa apply to
UMP2 unchanged.

> **Verified equation @eq:mp2-u-spin-blocks** · unrestricted MP2 spin blocks
>
> The three blocks of (@eq:mp2-u-spin-blocks) sum to the spin-orbital energy (@eq:closed-shell-ri-mp2-1), and the
> $\tfrac14$ sum over all $(i,j,a,b)$ of $K_{ijab}^2/\Delta$, with
> $K_{ijab} = (ia|jb) - (ib|ja)$, equals
> $\sum_{i<j,\,a<b} |\langle ij\|ab\rangle|^2/\Delta$.
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 2 (numerical, the three blocks); `scripts/mp2_family_sympy.py`, part B (symbolic, the quarter factor) |
> | Negative control | the runner sets the same-spin kernel's scale to 1/2 in claim 2, and the quarter to 1/2 in part B, and requires each to fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/u_rimp2.rs::same_spin_block_energy`, `ferric-mp2/src/u_rimp2.rs::opposite_spin_block_energy` |
>
> <!-- verified: id=mp2.u.spin-blocks; script=scripts/mp2_variant_identities.py; claim=2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/u_rimp2.rs::same_spin_block_energy, ferric-mp2/src/u_rimp2.rs::opposite_spin_block_energy; rust_test=ferric-mp2/tests/validation_u_rimp2.rs::u_rimp2_oh_ccpvdz_vs_pyscf_dfump2; registry=u-ri-mp2 -->

Here are the spin blocks for the OH radical in cc-pVDZ, from the
`4cd32d995` build. `run_rimp2` picks the UHF reference from the multiplicity,
and `run_scs_mp2` with both weights at 1 returns the two groups of the split
above:

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/oh.xyz", charge=0, multiplicity=2)
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

r = ferric.run_rimp2(mol, bs, aux)
print("reference:", r.reference)
print("E_UHF       = %.10f" % r.rhf_energy)
print("E_c(UMP2)   = %.10f" % r.mp2_corr)

# c_os = c_ss = 1: plain UMP2, split into E_OS = E_ab and E_SS = E_aa + E_bb
s = ferric.run_scs_mp2(mol, bs, aux, c_os=1.0, c_ss=1.0)
print("E_OS = E_ab        = %.10f" % s.e_os)
print("E_SS = E_aa + E_bb = %.10f" % s.e_ss)
print("sum               = %.10f" % (s.e_os + s.e_ss))
print("OS fraction       = %.3f" % (s.e_os / (s.e_os + s.e_ss)))
```

```text
reference: UHF
E_UHF       = -75.3938460335
E_c(UMP2)   = -0.1509932727
E_OS = E_ab        = -0.1141556258
E_SS = E_aa + E_bb = -0.0368376469
sum               = -0.1509932727
OS fraction       = 0.756
```

## How the code evaluates it {#unrestricted-ri-mp2-code-evaluates}

The same-spin kernel uses the symmetry of $K$ under the joint swap
$(i,a) \leftrightarrow (j,b)$:

$$ K_{jiba} = (jb|ia) - (ja|ib) = (ia|jb) - (ib|ja) = K_{ijab} , $$

using $(pq|rs) = (rs|pq)$ for real orbitals. The denominator is symmetric
under the same swap. So the $(j,i)$ block equals the $(i,j)$ block, as in
equation (@eq:mp2-cs-unique-pairs). The kernel loops over $j \ge i$ and weights the
off-diagonal pairs by 2, which halves the work. This is
`ferric-mp2/src/u_rimp2.rs::same_spin_block_energy` with the destructuring
of the spin channel removed and the comments replaced:

```rust
let eps_i = eps[first_occ + i];
let mut energy_i = 0.0;
for j in i..nocc {                                   // unique pairs j >= i
    let fac = if i == j { 1.0 } else { 2.0 };        // (j,i) block equals (i,j)
    let jcol = (j - i) * nvir;
    let eps_j = eps[first_occ + j];
    let mut energy_ij = 0.0;
    for a in 0..nvir {
        let eps_a = eps[nocc_total + a];
        for b_idx in 0..nvir {
            let eps_b = eps[nocc_total + b_idx];
            let g_ab = g_i[(a, jcol + b_idx)]; // (ia|jb)
            let g_ba = g_i[(b_idx, jcol + a)]; // (ib|ja)
            let k = g_ab - g_ba;                         // K_ijab
            let denom = eps_i + eps_j - eps_a - eps_b;   // -Delta
            let t_val = k / denom;                       // -K/Delta
            energy_ij += t_val * k;                      // -K^2/Delta
        }
    }
    energy_i += fac * energy_ij;
}
0.25 * energy_i                                      // the 1/4 of E_aa
```

The block `g_i` is built as in section @sec:closed-shell-ri-mp2-algorithm, one wide product
per $i$. The sign convention is the one of section @sec:closed-shell-ri-mp2: `denom` is
$-\Delta$, and the explicit minus of (@eq:mp2-u-spin-blocks) is absent.

`ferric-mp2/src/u_rimp2.rs::opposite_spin_block_energy` has no such
symmetry. Its two indices belong to different spins, $(i, \bar\jmath)$ and
$(\bar\jmath, i)$ are not the same pair, and the loop runs over every
$i$ and every $\bar\jmath$. Its block is
$G^{(i)}_{a,\bar\jmath\bar b} = \sum_P B^P_{ia} B^P_{\bar\jmath\bar b}$, a
product of an $\alpha$ factor and a $\beta$ factor.

| Step | What happens |
|---|---|
| Reference check | a restricted (RHF) result is an error; use section @sec:closed-shell-ri-mp2 |
| ROHF or ROKS input | semicanonicalized first: the occupied–occupied and virtual–virtual blocks of each spin's Fock matrix are diagonalized (`ferric_scf::semicanonical::unrestricted_reference`) |
| Frozen core | the same number of core orbitals is dropped in each spin |
| Memory | one admission check on the MO-side tensors of both spins before the intermediates are built |
| Output | `URiMp2Components` with the $\alpha\alpha$, $\beta\beta$ and $\alpha\beta$ energies |

Why semicanonicalize? The energy (@eq:mp2-u-spin-blocks) assumes that the occupied and the
virtual blocks of each spin's Fock matrix are diagonal, so that every
denominator is a difference of orbital energies. ROHF orbitals diagonalize
one effective Fock operator, not the separate $\alpha$ and $\beta$ Fock
matrices. Rotating within the occupied and within the
virtual space of each spin makes the two blocks diagonal and leaves the
reference determinant unchanged.

The rotation does not remove the occupied–virtual block, which adds a
singles term to the second-order energy (section
@sec:unrestricted-ri-mp2-singles). `URiMp2Result::e_singles` reports it
beside the doubles `mp2_corr`, and `total_energy` includes both.

The frozen-core count applies to both spins, so a count larger than
$n_o^\beta$ is an error even when it fits in $n_o^\alpha$.

## The singles of an ROHF reference {#unrestricted-ri-mp2-singles}

ROHF gives both spins the same spatial orbitals, so the determinant is a
spin eigenfunction and the contamination of UHF is absent. The price is
that the orbitals are optimal for neither spin alone. The $\alpha$ Fock
operator still couples occupied $\alpha$ orbitals to virtual ones, and
perturbation theory picks up the energy of that relaxation at second order.

Let $f^\sigma$ be the Fock matrix of spin $\sigma$ built from the ROHF
densities,
$f^\sigma = h + J[D_\alpha + D_\beta] - K[D_\sigma]$. In semicanonical
orbitals its occupied and virtual blocks are diagonal, with the orbital
energies $\varepsilon^\sigma$ on the diagonal, and its block
$f^\sigma_{ia}$ is not zero. Take these diagonal blocks as the
zeroth-order Hamiltonian,

$$ H_0 = \sum_\sigma\Big(\sum_i \varepsilon^\sigma_i\, a^\dagger_{i\sigma}a_{i\sigma} + \sum_a \varepsilon^\sigma_a\, a^\dagger_{a\sigma}a_{a\sigma}\Big) , $$

and everything else, $f^\sigma_{ia}$ included, as the perturbation. The
reference determinant $|0\rangle$ and every excited determinant are
eigenfunctions of $H_0$. The second-order energy is then a sum over excited
determinants $K$,

$$ E^{(2)} = \sum_{K \neq 0} \frac{|\langle K|H|0\rangle|^2}{E^0_0 - E^0_K} . $$

$H$ contains at most two-electron operators, so only single and double
excitations contribute. Each term belongs to one determinant, so the
singles and the doubles add without a cross term. The doubles give
(@eq:mp2-u-spin-blocks) as before. For a single excitation
$i\sigma \to a\sigma$ the matrix element is

$$ \langle \Phi_{i\sigma}^{a\sigma}|H|0\rangle = h_{ai} + \sum_{\tau}\sum_{k \in \tau} (ai|kk) - \sum_{k \in \sigma} (ak|ki) = f^\sigma_{ai} , $$

and $H_0$ changes by $\varepsilon^\sigma_a - \varepsilon^\sigma_i$. So

$$ E_{\mathrm S} = \sum_\sigma \sum_{ia} \frac{|f^\sigma_{ia}|^2}{\varepsilon^\sigma_i - \varepsilon^\sigma_a} , \qquad E^{(2)} = E_{\mathrm S} + E_{\alpha\alpha} + E_{\beta\beta} + E_{\alpha\beta} . \label{eq:rohf-singles} $$

$E_{\mathrm S}$ is negative when every occupied energy lies below every
virtual one. Check the UHF limit: Brillouin's theorem makes
$f^\sigma_{ia} = 0$, so $E_{\mathrm S} = 0$ and (@eq:unrestricted-ri-mp2-1)
is the whole second-order energy.

**The sum does not depend on the orbitals chosen inside each space.** For
arbitrary orthonormal occupied and virtual orbitals of one spin, define

$$ A_{ia,jb} = \delta_{ij} f_{ab} - \delta_{ab} f_{ij} , \qquad J[t] = 2\sum_{ia} f_{ia} t_{ia} + \sum_{ia,jb} t_{ia} A_{ia,jb} t_{jb} . $$

$J$ is stationary at $A t = -f$, where its value is

$$ E_{\mathrm S} = -\, f^{\mathsf T} A^{-1} f . \label{eq:rohf-singles-invariant} $$

In semicanonical orbitals $A$ is diagonal with entries
$\varepsilon_a - \varepsilon_i$, and (@eq:rohf-singles-invariant) becomes
(@eq:rohf-singles). Skipping the semicanonicalization and dividing by
differences of the diagonal elements of $f^\sigma$ gives a different
number.

**No correlation operator appears in $E_{\mathrm S}$.** It contains the mean
field of the reference, built with $1/r_{12}$, and orbital energies. This
fixes what the variants of MP2 do with it:

- Attenuated MP2 (section @sec:attenuated-mp2) replaces the operator in
  the doubles. The first-order singles amplitudes are unchanged, so
  $E_{\mathrm S}$ enters unattenuated. At $\omega \to 0$ the total is that
  of ROHF-MP2.
- Spin-component scaling (section @sec:scs-and-kappa) weights pairs of
  electrons by their relative spin. $E_{\mathrm S}$ is a one-electron term
  and belongs to neither class, so it enters with weight one. At
  $c_{\mathrm{OS}} = c_{\mathrm{SS}} = 1$ the total is that of ROHF-MP2.
- A ring sum such as direct RPA resums double excitations, and its energy
  starts at second order in the two-electron integrals. The same
  $E_{\mathrm S}$ stands beside it on an ROHF reference.
- A Kohn–Sham reference gets no singles term. The double hybrids (section
  @sec:double-hybrids) are defined by an energy expression without one, and
  `ferric-mp2/src/double_hybrid.rs::u_mp2_double_hybrid` refuses ROHF and
  ROKS orbitals.

That the attenuated and the scaled methods carry $E_{\mathrm S}$ this way is
ferric's definition, chosen to keep those limits. Their published
parameters were fitted to closed-shell systems, where the term is zero.

`ferric-scf/src/singles.rs::singles_energy` semicanonicalizes each spin and
sums (@eq:rohf-singles) with

<!-- excerpt: ferric-scf/src/singles.rs::spin_singles_energy -->
```rust
for i in frozen_core..nocc {                          // active i of this spin
    for (a, &f) in f_ov.row(i).iter().enumerate() {   // f_ia
        if f != 0.0 {
            e += f * f / (eps[i] - eps[nocc + a]);    // |f_ia|^2 / (e_i - e_a)
        }
    }
}
```

`ferric-scf/src/singles.rs::rohf_singles_energy` applies it to the spin Fock
matrices an ROHF result stores, and returns no value for any other
reference. OP-MP3 uses the same sum for its $E_{\mathrm{NBS}}$
(@eq:opmp3-5).

> **Verified equation @eq:rohf-singles** · singles of a restricted open-shell determinant
>
> For random Hamiltonians in 4 spatial orbitals with 2 $\alpha$ and 1
> $\beta$ electrons in common orbitals, the full Hamiltonian is applied to
> the reference by second quantization on bit strings. The matrix elements
> of the single excitations equal $f^\sigma_{ia}$ (S2a), and the
> brute-force $E^{(2)}$ equals $E_{\mathrm S}$ plus the three doubles
> blocks (S2b), with both spin parts of $E_{\mathrm S}$ nonzero (S2c). The
> sum equals (@eq:rohf-singles-invariant) solved in the common orbitals
> (S2d), and symbolically so under rational rotations (S1). With another
> two-electron operator in the doubles $E_{\mathrm S}$ is unchanged (S3).
> At a converged UHF determinant it vanishes (S4).
>
> | | |
> |---|---|
> | Proof | `scripts/rohf_singles_sympy.py`, checks S1 to S4 (claim S2) |
> | Negative control | reversed gap turns S2b red; no exchange in $f$ turns S2a red; undiagonalized blocks turn S2d red; $f$ built from the operator of the doubles turns S3 red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/singles.rs::{spin_singles_energy,singles_energy}` |
> | Code test | `rohf_singles_match_the_orbital_invariant_form` in `crates/ferric-scf/src/singles.rs` |
>
> <!-- verified: id=mp2.rohf-singles; script=scripts/rohf_singles_sympy.py; claim=S2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/singles.rs::{spin_singles_energy,singles_energy}; rust_test=ferric-scf/src/singles.rs::rohf_singles_match_the_orbital_invariant_form; registry=u-ri-mp2 -->

## What is anchored {#unrestricted-ri-mp2-anchored}

| Quantity | Systems | Agreement | Bar | Test |
|---|---|---|---|---|
| UMP2 correlation energy vs PySCF `DFUMP2` | OH, CH3, NH2, O2, HO2 / cc-pVDZ | ≤ 9.2e-10 Ha (HO2), ≤ 5.8e-11 Ha elsewhere | 1e-8 Ha | `crates/ferric-mp2/tests/validation_u_rimp2.rs` |
| UHF energy, same runs | as above | ≤ 2.8e-12 Ha | 3e-11 Ha | as above |
| U-MP2 doubles on a semicanonical ROHF reference vs numpy UMP2 | OH, CH3 / cc-pVDZ | ≤ 8.7e-12 Ha | 1e-10 Ha | `crates/ferric-gw/tests/validation_rohf_reference.rs` |
| ROHF singles, and doubles + singles, vs numpy on PySCF's ROHF orbitals (singles −2.7249e-3 Ha OH, −2.4330e-3 Ha CH3) | as above | within the bar | 1e-9 Ha | as above |

Figures from `site/src/reference/validation.md`.

## Known limits {#unrestricted-ri-mp2-limits}

- κ-regularization (section @sec:scs-and-kappa) is closed-shell only on the CLI and in
  Python; `[mp2] kappa` on an open-shell molecule is refused.
- An ROHF reference is for energies only: the gradient, optimization and
  frequencies assume a UHF stationary point and refuse it. The CLI and Python
  offer it for `rimp2`; the attenuated and scaled methods take one from Rust.
- The local (amplitude-threshold) scheme of `[local]` is closed-shell only.

## Sources {#unrestricted-ri-mp2-sources}

| Source | Used for |
|---|---|
| section @sec:spin-adaptation | the spin-orbital to spatial-orbital reduction the spin blocks follow |
| `crates/ferric-mp2/src/u_rimp2.rs` | kernels, reference handling, frozen core |
| `scripts/rohf_singles_sympy.py` | the ROHF singles |
| `scripts/mp2_variant_identities.py` claim 2, `scripts/mp2_family_sympy.py` part B | verified boxes |
| Goldey dissertation, chapter 5, section 5.1 | the spin-contamination caveat |
| `site/src/reference/validation.md` | anchors |
