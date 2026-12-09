# Frozen natural orbitals with a ΔMP2 correction {#fno}

<!-- status: edit; registry: fno-ccsd -->

CCSD spends its time in the particle–particle ladder, which costs $O(n_o^2n_v^4)$, and (T) costs $O(n_o^3n_v^4)$. Both are dominated by
the number of virtual orbitals $n_v$, and a large basis adds many virtuals that hold almost no correlation: functions that describe
the region far from every electron pair, or that duplicate directions the other virtuals already cover. Dropping them would cut the cost by a power of
the fraction kept, but a plain truncation in orbital energy removes real correlation energy and the error does not shrink
smoothly with the basis.

Frozen natural orbitals (FNOs) choose the virtuals to drop by their weight in the first-order wavefunction instead of their energy. You rotate the
active virtuals into the natural orbitals of the MP2 virtual density, keep those with large occupation, run CCSD(T) in the kept space, and add back the
correlation energy that MP2 assigns to the dropped space. ferric implements this as an opt-in truncation of `ccsd` and `ccsd(t)`
(`[cc] fno_threshold` or `[cc] fno_retained`). With the criterion at its exact limit the result is the canonical method.

The section derives the MP2 energy and virtual density in the closed-shell RI form (@sec:fno-mp2-density), the truncation and the
semicanonical rotation (@sec:fno-truncation), the ΔMP2 correction and its sign (@sec:fno-delta), and then gives the measured accuracy and cost
(@sec:fno-measurements).

| Symbol | Meaning | Code name |
|---|---|---|
| $i,j$ | active occupied orbitals, $n_o$ of them (frozen core excluded) | `no` |
| $a,b,c$ | active canonical virtual orbitals, $n_v$ of them | `nv` |
| $K^{ij}_{ab} = (ia\vert jb)$ | RI integral block of a pair | `pair_k` |
| $\Delta^{ij}_{ab} = \varepsilon_a+\varepsilon_b-\varepsilon_i-\varepsilon_j > 0$ | denominator, as in chapter @sec:coupled-cluster | `d = e_ij - ev[a] - ev[b]` is $-\Delta$ |
| $t^{ij}_{ab} = -K^{ij}_{ab}/\Delta^{ij}_{ab}$ | first-order amplitude | `t` in `fno_reference` |
| $P_{ab}$ | spin-summed virtual MP2 density | `p_vv` |
| $n_p$, $U$ | natural occupations and orbitals of $P$ | `occ_asc`, `nos` |
| $W$, $\tilde\varepsilon$ | semicanonical rotation in the kept space and its orbital energies | `w`, `eps_kept` |

| Entry point | Location |
|---|---|
| Rust | `ferric-cc/src/fno.rs::fno_reference`, `ferric-cc/src/fno.rs::fno_reference_raw` |
| CLI | `method.kind = "ccsd"` or `"ccsd(t)"` with `[cc] fno_threshold = x` or `[cc] fno_retained = f` |
| Python | `run_ccsd(fno_threshold=, fno_retained=)`, `run_ccsd_t(fno_threshold=, fno_retained=)` |

## The MP2 energy and virtual density {#fno-mp2-density}

Indices $i,j$ run over the active occupied orbitals and $a,b,c$ over the active virtuals. Orbitals are spatial, the reference is closed-shell canonical
Hartree–Fock, and integrals are the RI integrals $(ia|jb)=\sum_P B^P_{ia}B^P_{jb}$ of section @sec:closed-shell-ri-mp2. The closed-shell
MP2 energy is the spin-adapted form of the spin-orbital sum $-\tfrac14\sum |\langle IJ\Vert AB\rangle|^2/\Delta$:

$$ E^{(2)} = -\sum_{ij}\sum_{ab} \frac{K^{ij}_{ab}\,\big(2K^{ij}_{ab} - K^{ij}_{ba}\big)}{\Delta^{ij}_{ab}} . \label{eq:fno-mp2-energy} $$

In the code the denominator is stored as $-\Delta$, so `pair_energy` sums $K(2K-K^{\mathsf T})/(-\Delta)$ and returns $E^{(2)}$ directly.

<!-- excerpt: ferric-cc/src/fno.rs::pair_energy -->
```rust
fn pair_energy(k: &Array2<f64>, e_ij: f64, ev: &[f64]) -> f64 {
    let n = ev.len();
    let mut e = 0.0;
    for a in 0..n {
        for b in 0..n {
            e += k[[a, b]] * (2.0 * k[[a, b]] - k[[b, a]]) / (e_ij - ev[a] - ev[b]);
        }
    }
    e
}
```

Each pair $(i,j)$ costs one GEMM $K^{ij}=B_i^{\mathsf T}B_j$ of size $n_v\times N_{\mathrm{aux}}\times n_v$. The loop in `fno_reference` runs over $i$ in parallel and visits every
$j$.

> **Verified equation @eq:fno-mp2-energy** · closed-shell MP2 from spin orbitals
>
> The spatial sum (@eq:fno-mp2-energy) equals the dense spin-orbital sum $\tfrac14\sum_{IJAB}|\langle IJ\Vert AB\rangle|^2/(-\Delta)$ with
> $\langle IJ\Vert AB\rangle=(IA|JB)-(IB|JA)$, symbolically for one occupied and two virtual orbitals and numerically for random RI factors.
>
> | | |
> |---|---|
> | Proof | `scripts/fno_mp2_sympy.py`, claims 1 and 2 |
> | Negative control | dropping the exchange term $K^{\mathsf T}$ from the energy must fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
>
> <!-- verified: id=fno.mp2-energy; script=scripts/fno_mp2_sympy.py; claim=2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/fno.rs::pair_energy; rust_test=ferric-cc/src/fno.rs::truncation_anchors_hold; registry=fno-ccsd -->

The virtual block of the first-order one-particle density follows from the first-order wavefunction. In spin orbitals,
$\gamma_{AB}=\tfrac12\sum_{IJC}t^{IJ}_{AC}t^{IJ}_{BC}$ with $t^{IJ}_{AB}=-\langle IJ\Vert AB\rangle/\Delta$, and the spin-summed spatial density is the
$\alpha\alpha$ block plus the $\beta\beta$ block. A spin orbital is $(i\sigma)$; the spin-orbital amplitude in terms of the spatial one is

$$ t^{i\sigma\,j\tau}_{a\sigma'\,b\tau'} = \delta_{\sigma\sigma'}\delta_{\tau\tau'}\,t^{ij}_{ab} - \delta_{\sigma\tau'}\delta_{\tau\sigma'}\,t^{ij}_{ba} . $$

For $A=a\alpha$ and $B=b\alpha$ three spin assignments of $(I,J,C)$ survive. For $(\alpha\alpha\alpha)$ the amplitude is $t^{ij}_{ac}-t^{ij}_{ca}$. For
$(\alpha\beta\beta)$ it is $t^{ij}_{ac}$. For $(\beta\alpha\beta)$ it is $-t^{ij}_{ca}$. All others vanish. Adding the three products,

$$ \gamma_{a\alpha,b\alpha} = \tfrac12\sum_{ijc}\Big[(t_{ac}-t_{ca})(t_{bc}-t_{cb}) + t_{ac}t_{bc} + t_{ca}t_{cb}\Big]
= \sum_{ijc}\big(2t^{ij}_{ac}t^{ij}_{bc} - t^{ij}_{ca}t^{ij}_{bc}\big), $$

where the last step uses $t^{ij}_{ab}=t^{ji}_{ba}$ to equate $\sum_{ij}t^{ij}_{ca}t^{ij}_{cb}$ with $\sum_{ij}t^{ij}_{ac}t^{ij}_{bc}$ and
$\sum_{ij}t^{ij}_{ac}t^{ij}_{cb}$ with $\sum_{ij}t^{ij}_{ca}t^{ij}_{bc}$. The $\beta\beta$ block is equal, so the spin-summed density is

$$ P_{ab} = 2\sum_{ij}\sum_{c} \big(2\,t^{ij}_{ac} - t^{ij}_{ca}\big)\,t^{ij}_{bc} . \label{eq:fno-density} $$

The factor 2 from the spin sum makes the eigenvalues occupation numbers on the scale of a spin-summed density, and the trace

$$ \operatorname{tr}P = 2\sum_{ij,ab} t^{ij}_{ab}\,\big(2t^{ij}_{ab}-t^{ij}_{ba}\big) $$

twice the first-order norm: each double excitation moves two electrons into the virtual space. Limit: $P$ is positive semidefinite, because it is the spin-orbital density, a sum of squares.

The loop in `fno_reference` forms $t=K/(-\Delta)$ for each pair and accumulates $(2t-t^{\mathsf T})\,t^{\mathsf T}$, $O(n_o^2n_v^3)$ in total, cheap beside the CCSD it
serves. The result is symmetrized once, because the two orderings of $(i,j)$ accumulate in different orders.

> **Verified equation @eq:fno-density** · virtual density from spin orbitals
>
> The spatial density (@eq:fno-density) equals the $\alpha\alpha$ plus $\beta\beta$ block of the dense spin-orbital density
> $\tfrac12\sum t^{IJ}_{AC}t^{IJ}_{BC}$ to $10^{-12}$, its trace equals twice the first-order norm, and its smallest eigenvalue is nonnegative.
>
> | | |
> |---|---|
> | Proof | `scripts/fno_mp2_sympy.py`, claim 2 |
> | Negative control | omitting the exchange term in $2t-t^{\mathsf T}$ changes the density and its trace; the runner requires the claim to fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
>
> <!-- verified: id=fno.density; script=scripts/fno_mp2_sympy.py; claim=2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/fno.rs::fno_reference; rust_test=ferric-cc/src/fno.rs::truncation_anchors_hold; registry=fno-ccsd -->

## Truncation and the semicanonical rotation {#fno-truncation}

Diagonalize $P=U\,\mathrm{diag}(n_p)\,U^{\mathsf T}$ with orthonormal $U$ ($n_v\times n_v$, `eigh_dc`). Each column of $U$ is a natural virtual orbital, and
$n_p$ is its occupation. Two criteria choose the kept set $\mathcal K$:

- **Occupation threshold** $\tau$: keep the orbitals with $n_p\ge\tau$ (`FnoCriterion::Occupation`). $\tau=0$ keeps all.
- **Retained fraction** $f$: keep the fewest orbitals, largest occupation first, with $\sum_{p\in\mathcal K}n_p\ge f\sum_p n_p$ (`FnoCriterion::Retained`). $f=1$ keeps all.

The retained fraction is a property of the molecule's own occupation spectrum, so it transfers between basis sets more evenly than an absolute
cutoff (@sec:fno-measurements).

> **Verified equation {#eq:fno-retained-rule}** · the two selection rules
>
> The retained-fraction rule keeps the smallest set whose occupations sum to at least $f$ times the total, and the dropped occupations sum to
> $\operatorname{tr}P-\operatorname{tr}(U_{\mathcal K}^{\mathsf T}PU_{\mathcal K})$.
>
> | | |
> |---|---|
> | Proof | `scripts/fno_mp2_sympy.py`, claim 5 (minimality by counting, trace identity) |
> | Negative control | none specific: the rule is an integer search, checked by counting |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
>
> <!-- verified: id=fno.retained-rule; script=scripts/fno_mp2_sympy.py; claim=5; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/fno.rs::fno_reference; rust_test=ferric-cc/src/fno.rs::retained_fraction_and_threshold_select_what_they_say; registry=fno-ccsd -->

The kept natural orbitals are not eigenvectors of the Fock matrix, and the CC code assumes a diagonal one: its denominators are orbital-energy differences. We
rotate inside the kept space. With $F_{\mathcal K}=U_{\mathcal K}^{\mathsf T}\,\mathrm{diag}(\varepsilon_a)\,U_{\mathcal K}$ (the occupied-virtual Fock block vanishes
for canonical Hartree–Fock),

$$ F_{\mathcal K}W = W\,\mathrm{diag}(\tilde\varepsilon), \qquad C_v' = C_v\,U_{\mathcal K}\,W . \label{eq:fno-semicanonical} $$

The semicanonical orbitals $C_v'$ and energies $\tilde\varepsilon$ replace the active virtuals in the SCF result handed to `ccsd_closed_shell` and
`ccsd_t_closed_shell`, followed by zero columns up to the basis size (the padding the solvers already use for dropped linear dependences). The occupied
orbitals are unchanged, so (T) also runs on semicanonical virtuals and its denominators are diagonal.

Limit: with every orbital kept, $U_{\mathcal K}$ is a full orthogonal matrix, and $UW$ rotates the virtuals among themselves in a way that diagonalizes the
virtual Fock block, which it already was. The rotated space is the same space, so every amplitude equation and the MP2 energy are invariant.

> **Verified equation @eq:fno-semicanonical** · exact limit
>
> With every natural orbital kept and the Fock matrix rediagonalized, the MP2 energy equals the canonical one to $10^{-11}$, so $\Delta\mathrm{MP2}=0$.
>
> | | |
> |---|---|
> | Proof | `scripts/fno_mp2_sympy.py`, claim 3 |
> | Negative control | replacing the rediagonalization with the diagonal of $F_{\mathcal K}$ changes the energy by $0.3$ in the proof's random case; the runner requires the claim to fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
>
> <!-- verified: id=fno.exact-limit; script=scripts/fno_mp2_sympy.py; claim=3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/fno.rs::fno_reference; rust_test=ferric-cc/src/fno.rs::exact_limit_reproduces_canonical_ccsd_and_mp2; registry=fno-ccsd -->

## The ΔMP2 correction {#fno-delta}

Let $E^{(2)}_{\mathcal K}$ be the MP2 energy (@eq:fno-mp2-energy) evaluated in the kept semicanonical space, with
$K'^{ij}=(U_{\mathcal K}W)^{\mathsf T}K^{ij}(U_{\mathcal K}W)$ and denominators from $\tilde\varepsilon$. The correction and the corrected energy are

$$ \Delta\mathrm{MP2} = E^{(2)} - E^{(2)}_{\mathcal K}, \qquad E_{\mathrm{CCSD}} \approx E_{\mathrm{CCSD}}[\mathcal K] + \Delta\mathrm{MP2}, \qquad E_{(\mathrm T)} \approx E_{(\mathrm T)}[\mathcal K] . \label{eq:fno-delta} $$

`fno_reference` runs a second pass over the pairs to form $E^{(2)}_{\mathcal K}$ and returns $\Delta\mathrm{MP2}$ in `FnoResult::delta_mp2`. The (T) correction gets no
correction term.

**Sign.** Second-order energy is the minimum of the Hylleraas functional

$$ J[t] = 2\sum K\,(2t-t^{\mathsf T}) + \sum (2t-t^{\mathsf T})\,\Delta\,t $$

over amplitudes $t$, summed over pairs and virtual indices. Amplitudes confined to the kept space form a subset of the full space, and in the semicanonical
basis the amplitudes $K'/(-\Delta')$ are the minimum of $J$ inside that subset. So $E^{(2)}_{\mathcal K}\ge E^{(2)}$ and $\Delta\mathrm{MP2}\le 0$: the correction always adds
correlation energy.

> **Verified equation @eq:fno-delta** · bound and independent route
>
> $E^{(2)}_{\mathcal K}$ from $K'=(UW)^{\mathsf T}K(UW)$ equals the dense spin-orbital MP2 energy built from the rotated factors $B\,UW$; it equals $J$ at its stationary
> point; random perturbations of the amplitudes inside the kept space raise $J$; and $\Delta\mathrm{MP2}\le0$.
>
> | | |
> |---|---|
> | Proof | `scripts/fno_mp2_sympy.py`, claim 4 |
> | Negative control | the energy without its exchange term (claim 2 and the spin-orbital route of claim 4 fail) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
>
> <!-- verified: id=fno.subspace-bound; script=scripts/fno_mp2_sympy.py; claim=4; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-cc/src/fno.rs::fno_reference; rust_test=ferric-cc/src/fno.rs::truncation_anchors_hold; registry=fno-ccsd -->

What the correction does not do: it restores the dropped space at the MP2 level, and CCSD correlation in that space differs from MP2 (@sec:fno-measurements). It also moves
none of the (T) energy that the dropped orbitals would have contributed.

## Measured accuracy and cost {#fno-measurements}

Every number comes from `reference/fno/` (scripts, raw results and the full table). The reference is ferric's own canonical CCSD(T) on the same SCF,
RI integrals and frozen core; PySCF was not used. Errors are $E_{\mathrm{FNO}}-E_{\mathrm{canonical}}$ in the total correlation energy including ΔMP2, in mHa
(1 mHa = 0.63 kcal/mol). The frozen-core water, ammonia, methanol, formaldehyde, ethylene, ethane, HF, N₂ and H₂ are all cc-pVTZ.

**Which criterion.** The retained fraction fixes the share of the MP2 virtual occupation that is kept, not the share of virtual orbitals: at $f=0.99$ the kept orbital fraction still ranges from 0.53 to 0.64, so $f$ does not guarantee a given cost. It varies far less across molecules than with the absolute threshold, whose kept fraction at $10^{-4}$ ranges from 0.33 to 0.87.

| criterion | mean abs error | max abs error | virtuals kept: mean (min to max) |
|---|---|---|---|
| occupation $10^{-5}$ | 0.039 | 0.090 | 0.93 (0.81 to 0.98) |
| occupation $10^{-4}$ | 1.121 | 2.962 | 0.60 (0.33 to 0.87) |
| occupation $3\times10^{-4}$ | 1.473 | 3.753 | 0.41 (0.19 to 0.55) |
| retained 0.999 | 0.208 | 0.387 | 0.85 (0.83 to 0.89) |
| retained 0.995 | 0.777 | 1.854 | 0.68 (0.64 to 0.75) |
| retained 0.99 | 1.210 | 2.900 | 0.57 (0.53 to 0.64) |

At a matched kept fraction the two are equally accurate (occupation $10^{-4}$ keeps 0.60 with mean 1.12 mHa; retained 0.99 keeps 0.57 with 1.21 mHa). The retained fraction
is the criterion to use because, over these nine molecules, its kept fraction (and so its cost) varied far less than the threshold's: a spread of 0.11 against 0.54. That is a measured spread on this set, not a guarantee for other molecules or bases. ferric has no default: the key is opt-in.

**Error per system** (retained fraction, cc-pVTZ, mHa):

| system | $n_v$ | 0.999 | 0.995 | 0.99 |
|---|---|---|---|---|
| H₂ | 27 | -0.05 | -0.22 | -0.45 |
| HF | 39 | -0.05 | -0.04 | +0.22 |
| H₂O | 53 | -0.15 | -0.38 | -0.48 |
| N₂ | 53 | -0.12 | -0.10 | +0.65 |
| NH₃ | 67 | -0.23 | -0.87 | -1.10 |
| H₂CO | 80 | -0.22 | -0.76 | -1.00 |
| CH₃OH | 107 | -0.30 | -1.23 | -1.77 |
| C₂H₄ | 108 | -0.38 | -1.53 | -2.33 |
| C₂H₆ | 135 | -0.39 | -1.85 | -2.90 |

The error is extensive: it grows with the size of the molecule. Without ΔMP2 the mean absolute error is 0.94, 4.76 and 9.67 mHa for the three fractions, so the
correction removes 78% to 88% of it. At cc-pVTZ the corrected energy is mostly over-correlated, because CCSD recovers less of the dropped space than MP2 does; the exceptions are HF and N₂ at retained 0.99 (+0.22 and +0.65 mHa).
At cc-pVDZ the sign reverses: benzene gives +0.13, +0.96 and +2.68 mHa and furan +0.17, +1.02 and +2.28 mHa for the three fractions.

**Relative energies.** The hydrogenation C₂H₄ + H₂ → C₂H₆ at cc-pVTZ is $-39.667$ kcal/mol canonical. The error is $+0.024$, $-0.065$ and $-0.077$ kcal/mol for retained 0.999, 0.995 and 0.99,
and $+0.033$ and $-0.036$ for occupation $10^{-5}$ and $10^{-4}$, an order of magnitude below the total-energy errors, because the dropped-space errors of the two sides cancel.
The one bad row is occupation $3\times10^{-4}$, which gives $+0.425$ kcal/mol.

**Cost.** The correlated stages (CCSD plus (T)), from the `FERRIC_TIMING` totals while another build ran on the shared cores, so the ratios are indicative:

| system | canonical (s) | retained 0.999 | 0.995 | 0.99 |
|---|---|---|---|---|
| C₂H₆ cc-pVTZ, $n_v=135$ | 89.6 | 47.7 (1.9×) | 18.7 (4.8×) | 9.9 (9.1×) |
| benzene cc-pVDZ, $n_v=93$ | 92.9 | 76.4 (1.2×) | 62.0 (1.5×) | 50.5 (1.8×) |
| furan cc-pVDZ, $n_v=72$ | 37.9 | 24.2 (1.6×) | 20.9 (1.8×) | 17.2 (2.2×) |

The saving needs removable virtuals: it is large at triple zeta and modest at double zeta. A whole run also contains the SCF and integral setup, which this does not shorten.

**Scaling (T).** Multiplying $E_{(\mathrm T)}[\mathcal K]$ by $E^{(2)}/E^{(2)}_{\mathcal K}$, or by the ratio of the corrected to the uncorrected CCSD energy, was tested on the nine systems and
rejected: mean absolute errors for retained 0.999, 0.995 and 0.99 rise from 0.208, 0.777 and 1.210 mHa to 0.252, 0.985 and 1.410 mHa, because the corrected energy is already over-correlated.

**Reading the numbers.** Retained 0.999 costs about 0.2 mHa (0.13 kcal/mol) on average. Retained 0.995 costs about 0.8 mHa and, at triple zeta, 3 to 5 times less time in the correlated stages.
These are errors on total energies of molecules with up to 18 electrons; check a relative energy of your own before using a looser fraction.

## Design choices {#fno-design}

- **Opt-in.** Without `[cc] fno_threshold` or `fno_retained` nothing changes: no code path of `ccsd_closed_shell` or `ccsd_t_closed_shell` is touched, because the truncation
  is a different `ScfResult` handed to them.
- **Truncate in the reference, not in the solver.** The CC drivers size their virtual space from the nonzero MO columns. A truncated reference needs no change to them, and the
  EOM and (T) code see the same semicanonical space.
- **Two passes over the pairs instead of storing amplitudes.** The first pass needs the density, the second needs the kept-space energy, which depends on the density's
  eigenvectors. Storing $t$ costs $n_o^2n_v^2$ numbers (1.1 GB at $n_o=40$, $n_v=300$); recomputing $K$ costs one more GEMM per pair, a small fraction of the CCSD it precedes.
- **No (T) scaling.** Scaling $E_{(\mathrm T)}[\mathcal K]$ by the MP2 or CCSD recovery ratio was tested and rejected; the measurement is in the table above.
- **Frozen core before FNO.** `[mp2] frozen_core` is applied first, and the natural orbitals are those of the active occupied space only.

## What is proven and what is not {#fno-proven}

The boxes above certify the algebra: the spin adaptation of the energy and density, the exact limit, the subspace bound and the selection rules, each against a spin-orbital or
brute-force route in `scripts/fno_mp2_sympy.py`. The Rust anchors in `ferric-cc/src/fno.rs` tests check the code path: the MP2 energy equals `ferric_mp2` RI-MP2, the exact limit reproduces
canonical CCSD, and the truncated MP2 energy equals RI-MP2 evaluated on the truncated reference. Nothing bounds the error of the truncated CCSD(T) energy itself: it is measured, not proven.

## Sources {#fno-sources}

| Source | What it gives |
|---|---|
| Taube and Bartlett, Collect. Czech. Chem. Commun. 70, 837 (2005) | frozen natural orbitals from the MP2 virtual density |
| DePrince and Sherrill, J. Chem. Theory Comput. 9, 293 (2013) | the retained-occupation criterion and ΔMP2 in density-fitted FNO-CCSD(T) |
| `scripts/fno_mp2_sympy.py` | claims 1 to 6 |
