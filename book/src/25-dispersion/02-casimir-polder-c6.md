# Casimir–Polder $C_6$ from dynamic polarizabilities {#casimir-polder-c6}

<!-- status: ready; registry: rpa-polarizability-c6, ts-volume-ratio -->

D3 reads its $C_6$ from a table. Where does a $C_6$ come from in the first
place? Two neutral fragments $A$ and $B$ far apart attract as
$-C_6^{AB}/R^6$, and that coefficient measures how easily each fragment's
charge fluctuates, at every frequency, not only how much it polarizes in a
static field. The Casimir–Polder formula makes this exact: $C_6^{AB}$ is an
integral over imaginary frequency of the two dynamic polarizabilities.
ferric evaluates that integral for per-atom polarizabilities from three
sources: the Tkatchenko–Scheffler single pole, the direct-RPA response itself
(PDEP-RPA), and the full-range self-consistently screened TS model of section
@sec:mbd.

The coefficients are exported as data (section @sec:polarizability-pdep-c6); no energy in ferric
sums them. The plan: the integral and its pole form (@sec:casimir-polder-c6-casimir-polder-integral), the three
sources of $\alpha^A(iu)$ (@sec:casimir-polder-c6-three-sources), the direct-RPA per-atom kernel
(@sec:casimir-polder-c6-direct-rpa-per-atom), then the algorithm, options and anchors.

| Symbol | Meaning | Code name |
|---|---|---|
| $A, B$ | atoms | `a`, `b` |
| $u_k, w_k$ | frequency node and weight (section @sec:quadratures) | `freqs`, `weights` |
| $\alpha^A_{ij}(iu)$ | per-atom polarizability tensor | `DynamicPolarizability::per_atom[a][k]` |
| $\bar\alpha = \tfrac13\operatorname{tr}\alpha$ | isotropic average | `iso[a][k]` |
| $g_{ia}(u)$, $\boldsymbol\Gamma = \operatorname{diag}(g_{ia})$ | $\Delta_i^a/(u^2 + (\Delta_i^a)^2)$ | `Frequency::weights`, `g` |
| $\varrho_A = v_A/v_A^{\mathrm{free}}$ | Hirshfeld volume ratio | `volume_ratios` |

| Entry point | Location |
|---|---|
| Rust | `ferric-rpa/src/dispersion.rs::{casimir_polder_c6,ts_dynamic_polarizability,pdep_dynamic_polarizability}`, `ferric-rpa/src/dispersion/mbd.rs::mbd_dynamic_polarizability` |
| CLI | `method.kind = "pdep-rpa"` with `[rpa] export_npz`, `compute_c6`, `c6_source = "ts" \| "pdep" \| "mbd"`, `c6_partition` |
| Python | `run_pdep_rpa(..., properties=True, c6_source=..., c6_partition=...)`; arrays `c6_iso`, `c6_aniso`, `c6_molecular_iso` on the result |

## The Casimir–Polder integral {#casimir-polder-c6-casimir-polder-integral}

Start with the pole form of a polarizability. A response function is a sum
over excitations $n$ with energies $\Omega_n$ and strengths $f_n$, and on
the imaginary axis it is real and smooth:
$\alpha(iu) = \sum_n f_n/(\Omega_n^2 + u^2)$. London's second-order
dispersion coefficient is a sum over pairs of excitations, one on each
fragment, (@eq:disp-c6-pole-sum) below. Its energy denominator contains
$\Omega_m + \Omega_n$, which does not factorize into an $A$ part and a $B$
part. The identity

$$ \int_0^\infty\frac{du}{(\Omega_m^2 + u^2)(\Omega_n^2 + u^2)} = \frac{\pi}{2\,\Omega_m\Omega_n(\Omega_m + \Omega_n)} $$

turns it into an integral whose integrand does factorize, one pole from
each fragment. Multiply by $\tfrac3\pi f^A_mf^B_n$, sum over $m$ and $n$,
and pull the sums inside the integral. The sums are the two
polarizabilities, and the result is the Casimir–Polder formula with its
quadrature on the nodes $u_k$:

$$ C_6^{AB} = \frac{3}{\pi}\int_0^\infty \bar\alpha^A(iu)\,\bar\alpha^B(iu)\,du \approx \frac{3}{\pi}\sum_k w_k\,\bar\alpha^A(iu_k)\,\bar\alpha^B(iu_k) . \label{eq:casimir-polder-c6-1} $$

The closed double sum is

$$ C_6^{AB} = \frac32\sum_{mn}\frac{f^A_m f^B_n}{\Omega_m\Omega_n(\Omega_m + \Omega_n)} . \label{eq:disp-c6-pole-sum} $$

Check it on one pole per atom. Write
$\bar\alpha_A(iu) = \bar\alpha_A/(1 + (u/\omega_A)^2) = \bar\alpha_A\omega_A^2/(\omega_A^2 + u^2)$,
so $f_A = \bar\alpha_A\omega_A^2$ and $\Omega_A = \omega_A$. Substitute into
(@eq:disp-c6-pole-sum) and cancel one power of each frequency. The result is the London formula

$$ C_6^{AB} = \frac32\,\frac{\bar\alpha_A\bar\alpha_B\,\omega_A\omega_B}{\omega_A + \omega_B} . $$

For two identical atoms it is $C_{6,A} = \tfrac34\bar\alpha_A^2\omega_A$, so
an atom's static polarizability and homonuclear $C_6$ fix its frequency,
$\omega_A = \tfrac43 C_{6,A}/\bar\alpha_A^2$. Section @sec:casimir-polder-c6-three-sources uses exactly
this.

> **Verified equation @eq:disp-c6-pole-sum** · the pole double sum
>
> $C_6$ from the coded kernel (@eq:disp-c6-kernel-vs-casida) on a 200-point grid equals the analytic
> double sum over the dRPA excitations of a random closed-shell model.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_c6_polarizability_sympy.py`, check `c6-pole-sum` |
> | Negative control | the prefactor $3/\pi \to 3/(2\pi)$ turns `c6-quadrature-converged` red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/dispersion.rs::casimir_polder_c6` |
> | Code test | `pdep_c6_molecular_n2_aug_cc_pvdz_vs_numpy` in `crates/ferric-rpa/tests/validation_pdep_c6.rs` |
>
> <!-- verified: id=disp.c6.pole-sum; script=scripts/rpa_c6_polarizability_sympy.py; claim=c6-pole-sum; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/dispersion.rs::casimir_polder_c6; rust_test=ferric-rpa/tests/validation_pdep_c6.rs::pdep_c6_molecular_n2_aug_cc_pvdz_vs_numpy; registry=rpa-polarizability-c6 -->

`casimir_polder_c6` forms three things from the per-atom tensors on the
grid. The isotropic pair matrix is (@eq:casimir-polder-c6-1) for every ordered pair, including
$A = B$. Its core, unchanged:

<!-- excerpt: ferric-rpa/src/dispersion.rs::casimir_polder_c6 -->
```rust
let mut s_iso = 0.0;
for k in 0..nfreq {
    s_iso += dyn_pol.weights[k] * iso[a][k] * iso[b][k];
}
iso_row[b] = pref * s_iso;
```

`pref` is $3/\pi$ and `iso[a][k]` is $\bar\alpha^A(iu_k)$. The rows are
independent, so the function runs them in parallel over `a`; each pair
writes its own cells, and the result equals the serial loop.

The anisotropic coefficient is element-wise,
$C^{AB}_{6,ij} = \frac3\pi\sum_k w_k\,\alpha^A_{ij}(iu_k)\,\alpha^B_{ij}(iu_k)$,
not a tensor contraction (section @sec:polarizability-pdep-c6). It is a per-component descriptor:
it does not transform as a tensor under rotation, and $\tfrac13\operatorname{tr}$
of it equals $C_6^{AB}$ only when both tensors are isotropic (the unit test
`casimir_polder_single_pole_analytic` in `crates/ferric-rpa/src/dispersion.rs`
asserts that relation on an isotropic single pole). The molecular $C_{6,\mathrm{mol}}$
comes from the molecular $\bar\alpha(iu)$. When the molecular tensor is the
sum of the per-atom ones, expand the square of the sum: the molecular
coefficient is then exactly the sum of the full pair matrix,
$\sum_{A,B}C_6^{AB}$. Once charge transfer between atoms is present
(@sec:casimir-polder-c6-direct-rpa-per-atom) it is not. When no molecular tensor was filled in, the function
returns the pair sum.

## Three sources of $\alpha^A(iu)$ {#casimir-polder-c6-three-sources}

| `c6_source` | $\alpha^A(iu)$ | Function |
|---|---|---|
| `ts` (default) | single pole $\bar\alpha_A/(1 + (u/\omega_A)^2)$ with $\bar\alpha_A = \varrho_A\alpha^{\mathrm{free}}$, $C_{6,A} = \varrho_A^2C_6^{\mathrm{free}}$, $\omega_A = \tfrac43C_{6,A}/\bar\alpha_A^2$; the static per-atom tensor supplies only the shape (@eq:ml-c6-ts-pole) | `ts_dynamic_polarizability`, `mbd::ts_atom_params` |
| `pdep` | the direct-RPA per-atom response (@eq:casimir-polder-c6-3) at each node | `pdep_dynamic_polarizability` |
| `mbd` | the TS poles screened by full-range coupled dipoles (section @sec:mbd-full-range-screening) | `mbd_dynamic_polarizability` |

The Tkatchenko–Scheffler (TS) model starts from a free atom and asks how much
the molecule has squeezed it. The measure is the Hirshfeld volume ratio
$\varrho_A = v_A/v_A^{\mathrm{free}}$, where $v_A = \int w_A\rho\,|\mathbf r - \mathbf R_A|^3$ weights the
density by the atom's Hirshfeld share. Polarizability scales like a volume,
so $\bar\alpha_A = \varrho_A\alpha^{\mathrm{free}}$, and $C_6$ is a product of two
polarizabilities, so $C_{6,A} = \varrho_A^2C_6^{\mathrm{free}}$. Sections @sec:mbd and
@sec:polarizability-pdep-c6 start from this oscillator. The frequency then
follows from the homonuclear London identity of @sec:casimir-polder-c6-casimir-polder-integral, and the single pole
is the whole frequency dependence. The tensor is $\bar\alpha_A(iu)$ times
the static per-atom tensor normalized to unit isotropic average (an
isotropic shape when that average is below $10^{-12}$). Only the shape comes
from the molecular calculation. The TS atoms are independent oscillators,
so the molecular tensor is the sum of the per-atom ones.

Where do the free-atom numbers come from? $\alpha^{\mathrm{free}}$ and
$C_6^{\mathrm{free}}$ are Tkatchenko and Scheffler (PRL 102, 073005 (2009),
Table I) for $Z \le 18$ and Gould and Bučko (JCTC 12, 3603 (2016)) for
$Z = 19$–$54$, except Pd. Gould and Bučko's Pd is not the closed-shell
$4d^{10}$ ground state; ferric takes $\alpha = 26.14$ a.u. from Jerabek,
Schwerdtfeger and Nagle (PRA 98, 012508 (2018)) and $C_6 = 157.5$ a.u. from
V. V. Gobre, *Efficient modelling of linear electronic polarization in
materials using atomic response functions*, PhD thesis, Technische
Universität Berlin (2016), Table A.1 (the `C6(TS)` column of libMBD's
`vdw-params.csv`). Any other element ($Z > 54$) is a hard error. $v_A^{\mathrm{free}}$ has no
table at all. It
comes only from a live free-atom SCF in the molecule's basis
(section @sec:casimir-polder-c6-volume-ratio says which free atom),
integrated on the same atom-centred Becke–Lebedev quadrature as the
molecular volumes, so the ratio compares like with like. If that SCF fails,
or gives a volume that is not positive, TS $C_6$ is skipped with a
warning. The volume ratios are always
Hirshfeld, whatever `c6_partition` says, because TS was parametrized with
Hirshfeld volumes.

The three sources give different coefficients for the same molecule. Here
are the molecular and pair $C_6$ of water at RHF/cc-pVDZ from each, from the
`589b50832` build:

```python
# Standalone; run from the ferric repo root with OPENBLAS_NUM_THREADS=1.
import numpy as np
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")
for src in ("ts", "pdep", "mbd"):
    r = ferric.run_pdep_rpa(mol, bs, aux, properties=True, c6_source=src)
    c6 = np.asarray(r.c6_iso)
    print(f"{src:4s} C6_mol = {r.c6_molecular_iso:.4f}  sum of pair C6 = {c6.sum():.4f}  "
          f"C6(O,O) = {c6[0, 0]:.4f}  C6(O,H) = {c6[0, 1]:.4f}  C6(H,H') = {c6[1, 2]:.4f}  "
          f"gaps = {r.property_gaps}")
# For ts and mbd the molecular alpha is the atom sum, so C6_mol equals the sum of
# the full pair matrix; for pdep the difference is the charge-transfer response.
```

```text
ts   C6_mol = 45.3824  sum of pair C6 = 45.3824  C6(O,O) = 14.9166  C6(O,H) = 5.4738  C6(H,H') = 2.1426  gaps = []
pdep C6_mol = 11.5138  sum of pair C6 = 5.9400  C6(O,O) = 2.6284  C6(O,H) = 0.6572  C6(H,H') = 0.1707  gaps = []
mbd  C6_mol = 41.2501  sum of pair C6 = 41.2501  C6(O,O) = 15.7118  C6(O,H) = 4.8248  C6(H,H') = 1.5598  gaps = []
```

These numbers come from builds with spin-polarised free atoms; the `ts` and
`mbd` ones are lower with the spherical atom of the next section.

For `ts` and `mbd` the molecular tensor is the atom sum, so $C_{6,\mathrm{mol}}$
equals the sum of the pair matrix to every printed digit. For `pdep` it does
not: the pair sum is 5.94 a.u. and the molecular value 11.51 a.u., and the
difference is the charge-transfer response that no atom owns
(@sec:casimir-polder-c6-direct-rpa-per-atom). The `pdep` numbers are also far
below the TS ones. TS scales tabulated free-atom values, while `pdep` is the
RPA response of this basis, and cc-pVDZ has no diffuse functions. With
aug-cc-pVDZ and aug-cc-pVDZ-RI (same script, `3f612e0b3` build) the `pdep`
molecular $C_6$ doubles to 24.55 a.u. (pair sum 14.72 a.u.) while `ts` moves
to 51.98 a.u., so the ratio falls from 3.9 to 2.1: about half of the gap at
cc-pVDZ is the missing diffuse functions.

### The volume ratio {#casimir-polder-c6-volume-ratio}

Which parts of the TS scaling are identities, and which are assumptions?
Start from one assumption: the polarizability of an atom in a molecule is
proportional to its volume, $\bar\alpha_A = \varrho_A\alpha^{\mathrm{free}}_A$,
and its frequency is that of the free atom. The rest follows.

The single pole at frequency $\omega_A$ with
$\omega_A = \tfrac43C_{6,A}/\bar\alpha_A^2$ keeps its frequency only if
$C_{6,A} = \varrho_A^2C^{\mathrm{free}}_{6,A}$. Put two such poles in the
Casimir–Polder integral. Each polarizability carries one factor of its own
ratio and the frequencies do not move, so for every pair

$$ C_6^{AB} = \varrho_A\varrho_B\,C^{AB}_{6,\mathrm{free}} = \frac{2\,C_{6,A}C_{6,B}}{\dfrac{\bar\alpha_B}{\bar\alpha_A}C_{6,A} + \dfrac{\bar\alpha_A}{\bar\alpha_B}C_{6,B}} . \label{eq:ts-volume-ratio} $$

The second form is the first with the frequencies written through the
homonuclear coefficients. The radius of @sec:mbd-atomic-oscillators scales as
$\varrho_A^{1/3}$ for a geometric reason: stretch a density by $s$ at fixed
norm, $\rho_s(\mathbf r) = s^{-3}\rho(\mathbf r/s)$, and
$\int\rho_s\,r^3 = s^3\int\rho\,r^3$.

The assumption itself is not an identity. One electron in the field of a
charge $Z$ shows it. The first-order function in a unit field along $z$ is
$-(r/Z^2 + r^2/2Z)\cos\theta\,\varphi_0$, so $\alpha = \tfrac92Z^{-4}$. The
volume is $v = \tfrac{15}2Z^{-3}$. Along this family
$\alpha\propto v^{4/3}$, not $v$, and the frequency moves with $Z$. The
linear law is an empirical choice of the TS model.

**Which free atom.** The ratio needs a convention: a real carbon atom is a
spin-polarised triplet and is not round. ferric takes the convention of
FHI-aims, "the radially symmetric, non-spinpolarized free atom". Each
$(n,l)$ shell of the ground-state configuration keeps its $q_{nl}$ electrons,
spread evenly over the $2l+1$ orbitals and both spins, so carbon has a third of
an electron in every 2p spin orbital:

$$ \rho(\mathbf r) = \sum_{nl}\frac{q_{nl}}{2l+1}\sum_m|\varphi_{nl}(r)Y_{lm}|^2 = \sum_{nl}\frac{q_{nl}}{4\pi}\varphi_{nl}(r)^2 , \qquad \bar{\mathbf F}_l = \frac1{2l+1}\sum_m\mathbf F_{lm,lm} . $$

The density is round because $\sum_m|Y_{lm}|^2 = (2l+1)/4\pi$. The radial
orbitals of channel $l$ solve $\bar{\mathbf F}_l\mathbf c = \varepsilon\mathbf
S_l\mathbf c$ with the averaged Kohn–Sham matrix, because the first-order
energy change of a change $\delta\mathbf P$ of the radial density matrix is
$\operatorname{tr}\bar{\mathbf F}_l\,\delta\mathbf P$. The electrons of a shell
never depend on orbital energies, so no smearing is needed.
`SphericalFreeAtom` gives both the proatom of the Hirshfeld weights and
$v^{\mathrm{free}}$. The Hirshfeld charges and the partition of the direct-RPA
polarizability keep the spin-polarised ground-state atom
(`scf_proatom_provider`).

The atom uses the molecule's functional when that is semi-local. For hybrids the
codes disagree:

| Code | Free atom of a hybrid run |
|---|---|
| FHI-aims | the manual gives LDA (keyword `valence`), and elsewhere says that the choice varies between hybrids and is documented only in the source (keyword `atomic_solver_xc`); both passages are about the atom behind the minimal basis and the initial density, and the TS and MBD sections name no functional |
| Quantum ESPRESSO | the atomic density in the pseudopotential file, so the functional the file was made with (`tsvdw.f90`) |
| libmbd's PySCF interface | the hybrid itself; Hartree–Fock is refused |

ferric takes the semi-local parent where there is one, and LDA for Hartree–Fock
and for hybrids without a parent (`free_atom_functional`):

| Run | Free atom |
|---|---|
| PBE0, HSE03, HSE06, SRSH-PBE | PBE |
| B3LYP, CAM-B3LYP, B2PLYP | BLYP |
| TPSSh; SCAN0; r$^2$SCAN0 | TPSS; SCAN; r$^2$SCAN |
| M06-2X, $\omega$B97 family, DSD double hybrids, Hartree–Fock | LDA |

The output names the functional of the free atoms. The choice moves the molecular
TS $C_6$ (a.u., aug-cc-pVDZ) by this much:

| Run | LDA atom | parent's atom (ferric) | the hybrid's own atom |
|---|---|---|---|
| PBE0, H$_2$O | 38.40 | 39.53 | 37.85 |
| PBE0, CH$_3$OH | 193.1 | 197.6 | 184.7 |
| PBE0, C$_6$H$_6$ | 1718.5 | 1741.7 | 1605.9 |
| HSE06, H$_2$O | 38.39 | 39.53 | 38.28 |
| HSE06, C$_6$H$_6$ | 1718.4 | 1741.7 | 1622.6 |
| B3LYP, H$_2$O | 39.77 | 39.87 | 38.70 |
| B3LYP, C$_6$H$_6$ | 1734.2 | 1721.1 | 1619.2 |

LDA or parent is a matter of 1–3%. The hybrid's own atom is 3–8% below the
parent's. The PBE0 MBD energies of these molecules move by at most 0.5% between
LDA and parent.

How much does the convention matter? At the PBE basis limit the free H atom has
10.49 Bohr³; spin-polarised it has 8.67 (Q-Chem's manual quotes 8.68 for its
spin-polarised atom, 10.32 for FHI-aims and 10.39 for Quantum ESPRESSO). C moves
by 7% and O by 1% in aug-cc-pVDZ. Volume ratios against those in libmbd's test
data, which are FHI-aims', in PBE/aug-cc-pVDZ:

| Molecule | spin-polarised atoms, mean deviation | spherical atoms, mean deviation | MBD energy with libmbd's / spin-polarised / spherical ratios ($10^{-3}$ Ha) |
|---|---|---|---|
| methanol | +7.0% | −2.4% | −1.5246 / −1.5415 / −1.5176 |
| peptide fragment | +6.3% | −2.3% | −6.185 / −6.302 / −6.143 |
| peptide–methanol dimer | +6.2% | −2.1% | −10.199 / −10.465 / −10.102 |
| benzene | +4.8% | −3.4% | −7.865 / −8.003 / −7.768 |

The MBD part of the peptide–methanol interaction energy is −1.562 kcal/mol with
libmbd's ratios, −1.645 with spin-polarised atoms and −1.532 with spherical
ones. In aug-cc-pVTZ the methanol deviations are 7.3% and 1.6%.

The spherical atom is the convention of the other codes. It is not better for
every molecule. Against the experimental oscillator-strength values (DOSD) the
molecular TS $C_6$ (a.u.) of H$_2$ and CH$_4$ gets worse, and that of H$_2$O and
C$_6$H$_6$ better:

| PBE/aug-cc-pVDZ | DOSD | spin-polarised | spherical |
|---|---|---|---|
| H$_2$ | 12.1 | 9.17 (−24%) | 6.28 (−48%) |
| CH$_4$ | 129.7 | 136.77 (+5%) | 110.32 (−15%) |
| H$_2$O | 45.3 | 49.14 (+8%) | 42.47 (−6%) |
| C$_6$H$_6$ | 1765 | 1993.6 (+13%) | 1748.0 (−1%) |

These numbers are from an independent PySCF program. It gives the water volume
ratios of libmbd's own test (0.95199 and 0.54979, PBE/def2-SVP) to every digit.
ferric still differs from
FHI-aims in four ways. It solves the atom in the Gaussian basis of the molecule
and not on a radial grid. It has no confining potential. Its LDA is Slater
exchange with VWN5 correlation and not PW92 (at most $5.2\times10^{-4}$ of the
volume). Relativity enters only through an effective core potential or
`relativistic = "x2c1e"`.

**What the ratio of an isolated atom is.** It is 1 when the atom in the
"molecule" has the density of the free atom: a closed-shell atom with a
semi-local functional. A spin-polarised H atom has $8.67/10.49 = 0.83$. The
weight is $w_A = p_A/\sum_Cp_C$, which for one atom is 1 whatever its proatom
density $p$ is. That matters because the code uses two proatoms. The molecular
volumes use the spherical free atom. The free-atom volume
(`live_free_atom_volume`) falls back to one Slater
function, $p(r) = Z\xi^3e^{-2\xi r}/\pi$ with $\xi$ the inverse Bragg–Slater
radius. Both give $\int\rho\,r^3$.

The denominator has no floor, only a guard against $0/0$ at the smallest
normal double. A floor $\epsilon$ cuts the tail where $p < \epsilon$, and
$r^3\rho$ still samples that region. For hydrogen, $\xi = 2.12$ Bohr$^{-1}$
makes $p$ much more compact than the atom, and it falls below
$\epsilon = 10^{-12}$ at

$$ r_\epsilon = \frac1{2\xi}\ln\frac{Z\xi^3}{\pi\epsilon} = 6.79\ \text{Bohr} . $$

The free volume would lose its tail there and the molecular one, with its SCF
proatoms, would not (spin-polarised atoms):

| Free hydrogen atom | $v^{\mathrm{free}}$ | low by, with $\epsilon = 10^{-12}$ |
|---|---|---|
| exact $1s$ density | 7.5 | 0.86% |
| UHF / aug-cc-pVDZ | 7.5790 | 0.60% |
| UHF / cc-pVDZ | 7.3040 | 0.12% |
| PBE / aug-cc-pVDZ | 8.7637 | 4.0% |

The TS hydrogen polarizability would be high by the same fraction and its
$C_6$ by twice that.

The integral must also reach far enough. The quadrature is the 75-shell
Treutler–Ahlrichs radial rule with 590 Lebedev points per shell. Its shell
radii are proportional to an element's scale, and every atom of the molecule
takes the largest one, because the Becke cell of a compact atom holds part of a
diffuse neighbour's tail. In LiH, H's own scale would end its shells near 18
Bohr and leave the Li volume 0.14% low in aug-cc-pVDZ; with the common scale it
is within $3\times10^{-6}$ of 300 shells. The number of points is the same.
The scale depends on the elements and not on the geometry, so the volumes stay
smooth. MBD@rsSCS uses the same volumes (@sec:mbd-gradient-scf-density).

How much do these two errors matter? It depends on how diffuse the free atom
is, and they do not cancel in the ratio, because the atom in the molecule is
compact. This is the error a floor of $10^{-12}$ and a box ending 6 Bohr from
the nucleus make in the volumes (spin-polarised atoms, PBE):

| Volume | Cause | cc-pVDZ | aug-cc-pVDZ |
|---|---|---|---|
| free H | floor, compact proatom | −0.12% | −4.0% |
| free H | 6 Bohr box | −0.06% | −3.0% |
| free C | 6 Bohr box | −0.02% | −2.3% |
| free O | 6 Bohr box | $-7\times10^{-8}$ | −0.83% |
| free Li | 6 Bohr box | −23% | −24% |
| H in H$_2$ | floor, SCF proatom | $-7\times10^{-8}$ | $-6\times10^{-7}$ |
| H in H$_2$ | 6 Bohr box | −0.03% | −1.1% |
| C in CH$_4$ | 6 Bohr box | $-9\times10^{-7}$ | −0.14% |
| Li in LiH | 6 Bohr box | −8.6% | −8.0% |

ferric had both until December 2026. The floor alone raised the TS $C_6$ of
H$_2$ by 8.5% in aug-cc-pVDZ and by 0.24% in cc-pVDZ. The box changed the MBD
energy of LiH/cc-pVDZ from $-2.34\times10^{-4}$ to $-1.92\times10^{-4}$ Ha;
boxes ending at 8, 10, 12 and 14 Bohr give $-2.276$, $-2.333$, $-2.343$ and
$-2.344\times10^{-4}$ Ha.

> **Verified equation @eq:ts-volume-ratio** · the volume scaling, and where it is a model
>
> The coded $\omega_A$ does not depend on $\varrho_A$, the pole integral gives
> both forms of $C_6^{AB}$, a stretched density has $s^3$ times the volume, and
> the first-order function solves its equation, all symbolically. The
> isolated-atom volume and ratio for the exact hydrogen density are integrated
> at 25 digits. For the spherical atom the density is shown to be round for
> $l\le3$, and the averaged matrix to be the gradient of the energy.
>
> | | |
> |---|---|
> | Proof | `scripts/ts_volume_ratio_sympy.py`, checks `frequency-unchanged`, `combination-rule`, `volume-scales-as-cube`, `hydrogenic-exponent`, `slater-norm`, `isolated-atom`, `spherical-shell`, `averaged-fock` |
> | Negative control | the runner scales $C_6$ by $\varrho$, weights by $r^2$, drops the $r^2/2Z$ term, adds a floor of $10^{-12}$ to the weight, puts a shell into its $m=0$ orbital, takes the $m=0$ block for the averaged matrix; each turns its check red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/dispersion/mbd.rs::ts_atom_params`, `ferric-rpa/src/dispersion/mbd_rsscs.rs::ts_params_from_volume_ratios`, `ferric-rpa/src/dispersion/mbd_scf.rs::live_free_atom_volume` |
> | Code test | `ts_dynamic_round_trip_c6` in `crates/ferric-rpa/src/dispersion.rs` |
>
> <!-- verified: id=disp.ts.volume-ratio; script=scripts/ts_volume_ratio_sympy.py; claim=frequency-unchanged; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/dispersion/mbd.rs::ts_atom_params, ferric-rpa/src/dispersion/mbd_rsscs.rs::ts_params_from_volume_ratios, ferric-rpa/src/dispersion/mbd_scf.rs::live_free_atom_volume; rust_test=ferric-rpa/src/dispersion.rs::ts_dynamic_round_trip_c6; registry=ts-volume-ratio -->

## The direct-RPA per-atom polarizability {#casimir-polder-c6-direct-rpa-per-atom}

The TS pole is a model. The `pdep` source computes $\alpha^A(iu)$ from the
same direct-RPA response that screens the correlation energy in chapter @sec:rpa.
The question is how to give each atom its share of a molecular response.
ferric uses the Krishtal–Senet–Van Alsenoy intrinsic polarizability (JCP
125, 034312 (2006)): the bra is the atom-weighted dipole
$m^A_d = w_A(\mathbf r)(r - R_A)_d$ of a Becke or Hirshfeld partition
(section @sec:atomic-partitions), the ket the molecular dipole $\mu_j$:

$$ \alpha^A_{dj}(iu) = \langle m^A_d|\,\mathbf R(iu)\,|\mu_j\rangle, \qquad \mathbf R = \big(\tfrac14\boldsymbol\Gamma^{-1} + \mathbf K\big)^{-1}, \quad \boldsymbol\Gamma = \operatorname{diag}(g_{ia}), \quad \mathbf K = \tilde{\mathbf B}^{\mathsf T}\tilde{\mathbf B}, \label{eq:casimir-polder-c6-3} $$

with $\tilde B^P_{ia}$ the dressed RI factor (section @sec:factorization-and-metric) and the vectors
$m^A_{d,ia} = \langle i|m^A_d|a\rangle$, $\mu_{j,ia} = \langle i|r_j|a\rangle$.

Is this the usual singlet response? Substitute
$\boldsymbol\Gamma^{-1} = (u^2 + \boldsymbol\Delta^2)\boldsymbol\Delta^{-1}$ and
factor out $\boldsymbol\Delta^{-1}$:
$\mathbf R = 4\,[\boldsymbol\Delta(\boldsymbol\Delta + 4\mathbf K) + u^2]^{-1}\boldsymbol\Delta$,
the direct-RPA response of section @sec:polarizabilities-from-dielectric-modes. The 4 is 2 for spin and 2 for the
pair of poles.

$\mathbf R$ is an $n_on_v\times n_on_v$ inverse, too large to form. The
Woodbury identity moves it into the auxiliary basis. With
$\mathbf A = \tfrac14\boldsymbol\Gamma^{-1}$, $\mathbf A^{-1} = 4\boldsymbol\Gamma$ and
$\mathbf K = \tilde{\mathbf B}^{\mathsf T}\mathbf 1\tilde{\mathbf B}$,

$$ \mathbf R = 4\boldsymbol\Gamma - 4\boldsymbol\Gamma\tilde{\mathbf B}^{\mathsf T}\big(\mathbf 1 + 4\tilde{\mathbf B}\boldsymbol\Gamma\tilde{\mathbf B}^{\mathsf T}\big)^{-1}\tilde{\mathbf B}\,4\boldsymbol\Gamma . $$

Sandwich it between $m^A_d$ and $\mu_j$ and use that $\boldsymbol\Gamma$ is
diagonal, so $\boldsymbol\Gamma\mu_j = g\circ\mu_j$:

$$ \alpha^A_{dj}(iu) = 4\,m^A_d\cdot(g\circ\mu_j) - 16\,\big(\tilde{\mathbf B}(g\circ m^A_d)\big)^{\mathsf T}\,\tilde{\boldsymbol\varepsilon}^{-1}\,\big(\tilde{\mathbf B}(g\circ\mu_j)\big), \qquad \tilde{\boldsymbol\varepsilon} = \mathbf 1 + 4\tilde{\mathbf B}\boldsymbol\Gamma\tilde{\mathbf B}^{\mathsf T}, \label{eq:disp-c6-kernel-vs-casida} $$

the same dielectric matrix as the dRPA energy (@eq:drpa-three-ways-3). The first term is the
bare, unscreened response; the second is the screening by the other
electrons. The 16 is the outer 4 times the 4 of the dielectric.

Check the static limit. At $u = 0$, $g_{ia} = 1/\Delta_i^a$, and (@eq:disp-c6-kernel-vs-casida) is
the static per-atom tensor that section @sec:atomic-partitions exports. The dynamic and static
paths share one definition, so the dynamic value at $u = 0$ equals the
static one. The code then symmetrizes each tensor,
$\alpha^A \to \tfrac12(\alpha^A + \alpha^{A\mathsf T})$.

> **Verified equation @eq:disp-c6-kernel-vs-casida** · the aux-basis kernel is the dRPA response
>
> The coded kernel equals the independent sum over closed-shell dRPA (Casida)
> excitations, $\alpha(iu) = \sum_n f_n/(\Omega_n^2 + u^2)$ with
> $\Omega_n^2$ the eigenvalues of $\Delta^{1/2}(\Delta + 4K)\Delta^{1/2}$,
> on a random model; its static form is the $u \to 0$ limit.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_c6_polarizability_sympy.py`, checks `kernel-vs-casida` and `static-limit` |
> | Negative control | screening term $16 \to 4$ turns `kernel-vs-casida` red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/properties/per_atom.rs::closed_per_atom_alpha` |
> | Code test | `pdep_c6_per_atom_becke_h2o_aug_cc_pvdz_vs_numpy` in `crates/ferric-rpa/tests/validation_pdep_c6.rs` |
>
> <!-- verified: id=disp.c6.kernel-vs-casida; script=scripts/rpa_c6_polarizability_sympy.py; claim=kernel-vs-casida; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/properties/per_atom.rs::closed_per_atom_alpha; rust_test=ferric-rpa/tests/validation_pdep_c6.rs::pdep_c6_per_atom_becke_h2o_aug_cc_pvdz_vs_numpy; registry=rpa-polarizability-c6 -->

The Casida check in the box also gives the pole strengths of (@eq:disp-c6-pole-sum) for
this source,
$f_n = 4\,(m^{\mathsf T}\boldsymbol\Delta^{1/2}\mathbf Z_n)(\mathbf Z_n^{\mathsf T}\boldsymbol\Delta^{1/2}\mu)$
with $\mathbf Z_n$ the eigenvectors of
$\boldsymbol\Delta^{1/2}(\boldsymbol\Delta + 4\mathbf K)\boldsymbol\Delta^{1/2}$.

### Reading the kernel {#casimir-polder-c6-reading-kernel}

`ferric-rpa/src/properties/per_atom.rs::closed_per_atom_alpha` builds
$\tilde{\boldsymbol\varepsilon}$ once per node and solves it for the three
molecular right-hand sides before it touches any atom. The per-atom loop is
then cheap. Its body, unchanged:

<!-- excerpt: ferric-rpa/src/properties/per_atom.rs::closed_per_atom_alpha -->
```rust
for d in 0..3 {
    let w_ai = b_ov.dot(&(&atom[d] * &g));
    for j in 0..3 {
        let bare = atom[d].dot(&mu_g[j]);
        let coupled = w_ai.dot(&y_mol[j]);
        tensor[d][j] = 4.0 * bare - 16.0 * coupled;
    }
}
```

| Symbol | Code |
|---|---|
| $m^A_d$, $g$ | `atom[d]`, `g` |
| $g\circ\mu_j$ | `mu_g[j]` |
| $\tilde{\mathbf B}(g\circ m^A_d)$ | `w_ai` |
| $\tilde{\boldsymbol\varepsilon}^{-1}\tilde{\mathbf B}(g\circ\mu_j)$ | `y_mol[j]`, one solve per direction (`solve_dielectric_3`) |

Why put the atom on the bra and the molecule on the ket? The solve sits on
the ket side, so the three molecular solves serve every atom: three
$N_{\mathrm{aux}}$-sized solves per node instead of three per atom.

The partition weights sum to one, so the bras sum to
$\sum_A m^A_d = \mu_d - \sum_A R_{A,d}w_A$. By linearity of (@eq:casimir-polder-c6-3) in the
bra, the charge-transfer remainder
$\alpha_{\mathrm{CT}} = \alpha_{\mathrm{mol}} - \sum_A\alpha^A$ is
$\operatorname{sym}\langle\sum_A R_Aw_A|\mathbf R|\mu\rangle$: the response
of the field-induced charge flow between atoms (check `ct-sum-rule` of the
same script). It is what makes the `pdep` molecular $C_6$ differ from the
pair sum.

## The algorithm {#casimir-polder-c6-algorithm}

| Step | Quantity | Cost | Function |
|---|---|---|---|
| 1 | RHF; $\tilde B^P_{ia}$; the partition's $m^A_d$ and $\mu_j$ in the $ov$ space | as PDEP-RPA | `pdep_dynamic_polarizability` |
| 2 | per node $u_k$ (parallel over nodes): $\tilde{\boldsymbol\varepsilon}(iu_k)$, three solves, (@eq:disp-c6-kernel-vs-casida) for every atom | $N_{\mathrm{aux}}^2n_on_v + N_{\mathrm{aux}}^3 + N_{\mathrm{atom}}N_{\mathrm{aux}}n_on_v$ | `closed_per_atom_alpha` |
| 3 | molecular $\alpha(iu_k)$ from the lab-frame dipole | $N_{\mathrm{aux}}n_on_v$ | `ferric-rpa/src/properties.rs::molecular_dynamic_polarizability` |
| 4 | (@eq:casimir-polder-c6-1) for every pair, element-wise tensors, molecular $C_6$ | $N_{\mathrm{atom}}^2 n_u$ | `casimir_polder_c6` |

The TS source skips steps 1–3 apart from the static tensor and the volumes.
The grid must be the same for every molecule, so it is not the elliptic rule of
the RPA energies: it is 20-point Gauss–Legendre with $u_0 = 0.5$ by default,
and `n_quad` sets its size (section @sec:quadratures-defaults). On the single-pole model with
$\omega_{A,B} \approx 0.43\ E_h$ it reproduces the London value to
$3\times10^{-14}$ relative (`scripts/rpa_c6_polarizability_sympy.py`, check
`c6-default-grid`); the mapped rule converges geometrically on this
rational integrand.

## Options {#casimir-polder-c6-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `[rpa] c6_source`, `c6_source=` | `ts`, `pdep`, `mbd` | `ts` | the source of $\alpha^A(iu)$ |
| `[rpa] c6_partition`, `c6_partition=` | `becke`, `hirshfeld` | `hirshfeld` for `pdep`, `becke` otherwise | the bra $m^A_d$; TS volume ratios are Hirshfeld whatever this says |
| `[rpa] n_quad`, `quadrature`, `u0` | section @sec:quadratures | 20, Gauss–Legendre, 0.5 | the nodes of (@eq:casimir-polder-c6-1) |

An open-shell reference with `pdep` and `hirshfeld` falls back to the Becke
partition, which has the per-spin branch. An unknown `c6_source` or
`c6_partition` string is an error.

## Numerical anchors {#casimir-polder-c6-numerical-anchors}

From `site/src/reference/validation.md` (rows "Dynamic α(iω) and
Casimir–Polder C6" and "TS C6 and MBD@TS").

| Quantity | Systems | Reference | Error |
|---|---|---|---|
| molecular $\alpha(iu)$, $C_6$ | H2O, N2 / aug-cc-pVDZ | numpy Casida sum on PySCF integrals, same orbitals | $4.9\times10^{-14}$, $6.2\times10^{-14}$ rel. |
| per-atom Becke $\alpha^A(iu)$ | same | same | $3.4\times10^{-14}$ rel. |
| TS $\bar\alpha_A$, $\omega_A$, pair and molecular $C_6$ | H2O, CO, CH3OH, CH4, benzene | pymbd 0.15.0 given the same volume ratios | $\le 7.5\times10^{-16}$ rel. |

The proofs cover the identities (@eq:disp-c6-pole-sum)–(@eq:disp-c6-kernel-vs-casida) on random models, and
(@eq:ts-volume-ratio) covers the volume scaling. The free-atom tables and the
partitions are checked against the references in this table, not by a proof
script.

## Known limits (2026-11-15) {#casimir-polder-c6-limits}

- The Hirshfeld per-atom path is closed-shell only (open shells fall back to
  Becke).
- TS and MBD cover $Z \le 54$. An element outside the table, a failed
  free-atom SCF or a non-positive free volume is an error or a skipped
  coefficient with a warning; no value is substituted.
- These coefficients feed exports and analysis; no dispersion energy in
  ferric sums $-C_6^{AB}/R^6$ from them.

## Sources {#casimir-polder-c6-sources}

| Source | Used for |
|---|---|
| FHI-aims manual, keywords `valence` and `atomic_solver_xc`; Quantum ESPRESSO `Modules/tsvdw.f90`; libmbd `src/pymbd/pyscf.py`; Q-Chem manual, Tkatchenko–Scheffler section | the convention of the free atom, its functional, published free volumes |
| `crates/ferric-scf/src/properties/spherical_atom.rs` | the free atom |
| section @sec:polarizabilities-from-dielectric-modes-dielectric-form | (@eq:casimir-polder-c6-1)–(@eq:disp-c6-kernel-vs-casida) |
| `crates/ferric-rpa/src/dispersion.rs`, `crates/ferric-rpa/src/properties/per_atom.rs`, `crates/ferric-rpa/src/dispersion/free_atom_ref.rs`, `crates/ferric-rpa/src/property_bundle.rs` | the loops, the free-atom data, the TS volume ratios |
| `scripts/rpa_c6_polarizability_sympy.py`, `scripts/ts_volume_ratio_sympy.py` | verified boxes |
| book section @sec:polarizability-pdep-c6 | the exported arrays and their conventions |

This section writes the imaginary frequency $u$, the orbital-energy gap
$\Delta_i^a$ and the TS frequency $\omega_A$, as the code does.
