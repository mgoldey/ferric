# ferric Python Bindings API Guide

This directory contains the PyO3 Python bindings for the `ferric` quantum chemistry engine. The compiled library exposes the Rust kernels to Python, returning inputs and outputs as native Python types and `numpy` arrays.

---

## 1. Class Reference

### `ferric.Molecule`
Represents the molecular system, storing atoms and coordinates.

* **`from_xyz(path: str) -> Molecule`** *(Static Method)*:
  Loads geometry from a standard `.xyz` file. Coordinates are converted internally to Bohr.
* **`from_xyz_string(s: str, charge: int = 0, multiplicity: int = 1) -> Molecule`** *(Static Method)*:
  Parses geometry directly from a string buffer.
* **`nuclear_repulsion(self) -> float`**:
  Returns the nuclear-nuclear repulsion energy (Hartree).
* **`natoms(self) -> int`**:
  Returns the number of atoms in the molecule.
* **`nelec(self) -> int`**:
  Returns the total number of electrons.
* **`auto_frozen_core(self, basis_set: BasisSet = None) -> int`**:
  Core orbitals the standard small-core convention freezes for this molecule --
  the number `frozen_core="auto"` resolves to. Pass the orbital basis of the run
  you are asking about and an ECP is accounted for (iodine under def2-ECP: 9,
  not 23); omit it for the all-electron count. Ghost centers contribute 0.

---

### `ferric.BasisSet`
Represents basis sets definitions used in orbital and auxiliary fitting.

* **`bundled(name: str) -> BasisSet`** *(Static Method)*:
  Retrieves a bundled basis set from the repository assets. Examples: `"sto-3g"`, `"cc-pvdz"`, `"cc-pvdz-ri"`, `"def2-svp"`, `"def2-svp-rifit"`.

---

### `ferric.RhfResult`
Returned by Restricted Hartree-Fock calculations.

* **`energy`** *(float)*: Total converged energy (electronic + nuclear repulsion) in Hartree.
* **`converged`** *(bool)*: Whether SCF iterations converged.
* **`iterations`** *(int)*: Number of iterations performed.
* **`density(self) -> numpy.ndarray`**:
  Returns the converged AO-basis density matrix as a 2D float64 `numpy` array of shape `(nbasis, nbasis)`.
* **`orbital_energies(self) -> numpy.ndarray`**:
  Returns the orbital energies (Fock matrix eigenvalues) as a 1D float64 `numpy` array of shape `(nbasis,)`.

---

### `ferric.PdepRpaResult`
Returned by PDEP-RPA calculations.

* **`total_energy`** *(float)*: Converged SCF energy + RPA correlation energy (Hartree).
* **`rhf_energy`** *(float)*: Reference SCF energy (Hartree).
* **`e_rpa`** *(float)*: RPA correlation energy (Hartree, negative).
* **`n_eigenpotentials`** *(int)*: Number of eigenpotentials retained after static truncation.
* **`eigenvalues_static`** *(numpy.ndarray)*:
  Static dielectric eigenvalues $\lambda_\alpha(0)$ as a 1D float64 `numpy` array of shape `(M,)` (sorted descending).
* **`eigenpotentials`** *(numpy.ndarray)*:
  PDEP eigenpotential coefficients in the auxiliary basis (shape `(naux, M)`): column $\alpha$ holds $c_\alpha^P$ with $V_\alpha(r) = \sum_P c_\alpha^P \chi_P(r)$. The columns are orthonormal in the auxiliary Coulomb metric $V_{PQ} = (P|Q)$ ($c^\top V c = I$), not in the plain dot product, and $c^\top (V + \Pi) c = \mathrm{diag}(\lambda_\alpha(0))$ with $\Pi$ the static polarizability in the auxiliary basis.
* **`quad_freqs`** *(numpy.ndarray)*:
  Imaginary frequency points $\omega_k$ used in the integration.
* **`quad_weights`** *(numpy.ndarray)*:
  Quadrature weights $w_k$ used in the integration.
* **`eigenvalues_freq`** *(numpy.ndarray)*:
  Frequency-dependent eigenvalues $\lambda_\alpha(i\omega_k)$ as a 2D float64 `numpy` array of shape `(N_quad, M)`.
* **`save_scree_plot(self, path: str, title: str = None)`**:
  Saves a log-scale plot of the static dielectric eigenvalue deviations $|\lambda_\alpha(0) - 1|$ against $\alpha$ to the specified path. Requires `matplotlib` to be installed in the Python environment.

---

## 2. Solver Functions

The optional `k_builder` argument accepted by the RHF-based solvers takes
`"direct"` (default), `"link"` (LinK, exact) or `"cosx"` (seminumerical
exchange, Coulomb operator only; the `cosx_grid`, `cosx_overlap_fit`,
`cosx_final_pass` and `cosx_final_grid` arguments of the SCF calls set its grid
and fit; `run_rohf` and `run_roks` have no final-grid pass: the default one is
skipped, and `cosx_final_pass=True` or a `cosx_final_grid` raises). The RHF, UHF,
ROHF, UKS and ROKS solvers all take it. `"direct"` and `"link"` act only on exact
J/K: while density fitting is active, which is the default with a functional,
they are ignored with a warning, so also pass `df_j_aux="none"` and
`df_k_aux="none"`. See the book's *Choosing how
exchange is built* for when each pays.

The optional `frozen_core` argument accepted by the correlated solvers takes an
orbital count, or `"auto"` for the standard small core of the molecule at hand
(`Molecule.auto_frozen_core`, which is also what the CLI's
`[mp2] frozen_core = "auto"` resolves to); `"none"` and `0` are the same thing,
and so are `True`/`False` and `"auto"`/`"none"`. Omitting it correlates every
occupied orbital, which is the default. Anything else raises before an integral
is computed rather than quietly reading as 0. `"auto"` is resolved against the
molecule and basis of that call with the ECP applied, so the count follows a
basis change instead of being a number you maintain by hand.

* **`run_rhf(mol: Molecule, basis_set: BasisSet, max_iter: int = None, energy_conv: float = None, k_builder: str = None) -> RhfResult`**:
  Runs a Restricted Hartree-Fock calculation.
* **`run_optimize(mol: Molecule, basis_name: str, max_steps: int = None, e_conv: float = None) -> OptimizeResult`**:
  Runs a BFGS geometry optimization using analytical RHF nuclear gradients.
* **`run_rimp2(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, frozen_core: int | str = None, k_builder: str = None) -> RiMp2Result`**:
  Runs a Resolution-of-Identity MP2 calculation.
* **`run_laplace_mp2(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, n_quad: int = None, frozen_core: int | str = None, k_builder: str = None) -> LaplaceMp2Result`**:
  Runs a Laplace-transformed RI-MP2 calculation.
* **`run_attenuated_rimp2(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, omega: float = None, frozen_core: int | str = None, k_builder: str = None) -> AttenuatedMp2Result`**:
  Runs an erfc-attenuated RI-MP2 calculation. `omega` is the range-separation parameter in Å⁻¹ (default 0.420); the MP2 operator is erfc(ω·r)/r.
* **`run_scs_mp2(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, c_os: float = None, c_ss: float = None, frozen_core: int | str = None, k_builder: str = None) -> ScsMp2Result`**:
  Runs Spin-Component Scaled MP2.
* **`run_ccsd_t(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, frozen_core: int | str = None, k_builder: str = None) -> CcResult`**:
  Runs Coupled Cluster CCSD(T) correlation calculations.
* **`run_eom_ccsd(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, n_roots: int = 5, conv_tol: float = 1e-6, max_iter: int = 100, max_space: int = None, frozen_core: int | str = None, k_builder: str = None, memory_budget_gb: float = None, ladder: str = "auto") -> EomCcsdResult`**:
  Runs EE-EOM-CCSD singlet excitation energies (right eigenvectors) on the spin-adapted closed-shell CCSD.
* **`run_uhf`, `run_rohf`, `run_uks`, `run_roks`** (`mol, basis_set, ...`):
  Open-shell SCF (unrestricted and restricted-open Hartree-Fock and Kohn-Sham); the multiplicity comes from the `Molecule`. `run_optimize_uhf` optimizes on a UHF reference. Correlated open-shell calls include `run_rimp2`, `run_ccsd`, `run_ccsd_t`, `run_mp3`, `run_u_pdep_rpa`, `run_u_gw` and `run_u_rpax`.
* **Other entry points** (see `ferric.pyi` for signatures): `run_dft`, `run_ksdft`, `run_cdft`, `run_frequencies`, `run_saddle`, `run_irc`, `run_ccsd`, `run_ccd`, `run_mp3`, `run_opmp3`, `run_oo_rimp2`, `run_adc2`, `run_adc3`, `run_gw`, `run_bse_tda`, `run_bse_full`, `run_tddft`, `run_drpa`, `run_rpax`, `run_double_hybrid`, `run_casci`, `run_casscf`, `run_nevpt2`, and the periodic `run_*_gamma` / `run_*_kpts` drivers.
* **`run_pdep_rpa(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, frozen_core: int | str = None, n_quad: int = None, quadrature: str = None, u0: float = None, trunc_thresh: float = None, eigensolver_conv_thresh: float = None, run_diagnostics: bool = False, k_builder: str = None) -> PdepRpaResult`**:
  Runs PDEP-RPA calculations. `eigensolver_conv_thresh` is ignored and prints a warning: the static dielectric matrix is diagonalized by one dense eigh with no convergence threshold (`warn_unused_conv_thresh` in `crates/ferric-python/src/lib.rs`).

---

## 3. Basic Example

```python
import ferric

# 1. Load molecule
mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")

# 2. Load orbital and auxiliary bases
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

# 3. Run PDEP-RPA
rpa = ferric.run_pdep_rpa(
    mol, bs, aux, 
    trunc_thresh=1e-4, 
    quadrature="minimax", 
    n_quad=30
)

print(f"Converged RPA total: {rpa.total_energy:.8f} Ha")
print(f"RPA correlation:     {rpa.e_rpa:.8f} Ha")
print(f"Kept eigenmodes:     {rpa.n_eigenpotentials}")

# 4. Generate scree plot diagnostic
rpa.save_scree_plot("water_rpa_scree.png")
```

---

## 4. Optional Python modules

Pure-Python helpers under `ferric.*` (not part of the compiled API; their optional dependencies are imported lazily):

* **`ferric.rdkit`**: `from_rdkit`, `from_smiles`, `to_rdkit` (RDKit `Mol` <-> `Molecule`; `pip install "ferric[rdkit]"`).
* **`ferric.units`**: `BOHR_TO_ANGSTROM`, `ANGSTROM_TO_BOHR`, `HARTREE_TO_EV`, `HARTREE_TO_KCAL_MOL`, `HARTREE_TO_KJ_MOL` (the Rust crates' values).
* **`ferric.serialize`**: `to_dict`, `to_json`, `molecule_from_dict`, `read_run_log` (plain-data views of molecules and results, read through the explicit `RESULT_SCHEMA`; the CLI JSON Lines run log).
* **`ferric.qcschema`**: `run`, `molecule_from_qcschema`, `molecule_to_qcschema`.
* **`ferric.mlip`**: `write_extxyz`, `write_asedb`, `frames`, `to_atoms` (QCSchema results or `FerricCalculator` atoms -> extended XYZ / ASE database, eV and eV/Angstrom, plus stress in eV/Angstrom^3 for periodic cells, level-of-theory metadata; writing needs `pip install "ferric[ase]"`).
* **`ferric.ase`** (`pip install "ferric[ase]"`) and **`ferric.viz`** (py3Dmol): ASE calculator and 3-D views.

## 5. Range-separated hybrids at scale

A range-separated hybrid (ωB97X, CAM-B3LYP, ...) splits exchange into a
short-range band, `erfc(ω r)/r`, and a long-range band, `erf(ω r)/r`. By
default `run_dft` density-fits both bands on `df_k_aux`
(`def2-universal-jkfit`). On a large molecule three choices set the cost:

| Keyword | Values | What it changes |
|---|---|---|
| `screening` | `"schwarz"` (default), `"csb"`, `"csam"` | the bound that decides which shell quartets the four-centre builds compute |
| `rsh_sr_exchange` | `"fitted"` (default), `"link"` | `"link"` builds the short-range band exactly with LinK each iteration; only the long-range band is fitted |
| `rsh_lr_exchange` | `"fitted"` (default), `"cosx"`, `"link"` | the long-range band: fitted, COSX on the erf kernel on `cosx_grid` (no long-range RI-K tensor), or exact LinK each iteration |
| `rsh_lr_anchor`, `rsh_lr_anchor_threshold` | `None` (default), `"link"`; `1e-3` | anchors the long-range builder to exact erf LinK: two exact builds per SCF; the energy is exact at the anchor and through first order in `D - D_r`, with the second-order term from the cheap builder (`DftResult.rsh_lr` has the counts) |
| `rsh_sr_ace` | `None` (default), an integer `k >= 2` | compresses the exact short-range exchange (implies `rsh_sr_exchange="link"`): one exact erfc LinK build every `k` Fock builds and a frozen rank-`nocc` operator in between, with the converged gate re-checked against an exact Fock matrix; the short-range energy is exact at each refresh and a first-order model about it in between, which is what a run stopping on a frozen build reports (`DftResult.rsh_lr` has `sr_exact_builds` and `sr_frozen_builds`) |
| `df_j_aux`, `df_k_aux` | a bundled name, or a `BasisSet` | the fitting basis; a `BasisSet` object is used as the basis itself |

### Worked example: ωB97X on an alkane

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/alkane_20.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
XC = "HYB_GGA_XC_WB97X"  # omega = 0.3 Bohr^-1

# 1. Exact short-range exchange (LinK), screened by CSB; long range fitted.
res = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb")

# 2. Your own fitting basis, from a Basis Set Exchange JSON file. Under
#    rsh_sr_exchange="link", df_k_aux fits only the long-range band.
my_fit = ferric.BasisSet.from_bse_json("my-jkfit.json")
res_fit = ferric.run_dft(
    mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=my_fit
)

# A BasisSet equal to a bundled set is that set: this is the same run as res.
jkfit = ferric.BasisSet.bundled("def2-universal-jkfit")
res_same = ferric.run_dft(
    mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=jkfit
)

# 3. The same builds as numpy blocks, for prototyping (omega in Bohr^-1).
ints = ferric.AoIntegrals(mol, bs)
D = res.density()
J, K = ints.jk(D, "erfc", 0.3, 1e-10, screening="csb")
K_sr, stats = ints.link_k(D, "erfc", 0.3, 1e-10, screening="csb")
print(stats["quartets"])
```

`df_j_aux` is left at its default, so Coulomb keeps the default fitting
basis. The example's output is not shown here because it was not run for this
guide.

### Choosing `screening`

The Schwarz bound `Q_ij Q_kl` does not see attenuation: an erfc quartet gets
almost the same bound as a Coulomb one, even when the bra and the ket are far
apart and the integral is near zero. The combined Schwarz bound (CSB,
Thompson and Ochsenfeld, J. Chem. Phys. 147, 144101 (2017)) takes
`min(Q_ij Q_kl, M_ik M_jl, M_il M_jk)` with `M = sqrt(max |(μμ|νν)|)`
(`AoIntegrals.csb_m()`). The `M` terms fall with the bra-ket distance. CSB is
rigorous for `coulomb`, `erf` and `erfc`, and it is never looser than
Schwarz. So:

- Use `"csb"` for short-range (erfc) builds. That is where it saves work.
- For Coulomb builds CSB changes little: PR #787 measured Coulomb exchange
  as unchanged by it.
- `"csam"` is an estimate, not a bound: it can fall below a true integral.
  `jk` and `link_k` refuse it for erfc. With `rsh_sr_exchange="link"`,
  `run_dft` accepts it and builds the exact short-range band with CSB
  instead. Under the default `rsh_sr_exchange="fitted"` both exchange bands
  are fitted and no four-centre short-range band is built.

Accuracy: the screen is density-weighted. A quartet is skipped when its
bound times the largest density element it multiplies falls below the
threshold, so the threshold limits each dropped contribution to the
matrix, not each dropped integral, and is not a global error bound by
itself. The tests pin it: `jk(screening="csb")`
matches the dense contraction to 1e-9 (two waters 9 Å apart, Coulomb and
erfc), `link_k(screening="csb")` matches it to 1e-8 (octane, erfc), and in an
SCF `test_rsh_exact_sr.py` requires the CSB and Schwarz energies to agree to
1e-8 Eh.

Measured cost (K only, LinK, def2-SVP converged densities, erfc ω = 0.42 Å⁻¹,
threshold 1e-10, 1 BLAS thread, shared 4-core machine; from PR #787):

| System | Coulomb, Schwarz | erfc, Schwarz | erfc, CSB |
|---|---|---|---|
| C40H82 | 26.4 s / 167 M quartets | 28.0 s / 161 M | 15.5 s / 77 M |
| C64H130 | 48.7 s / 316 M | 52.3 s / 304 M | 26.9 s / 130 M |
| (H2O)64 cube | 84.1 s / 562 M | 116.9 s / 528 M | 73.2 s / 381 M |

With LinK the time follows the quartet count. Erfc exchange with CSB is
1.6 to 1.9 times faster than with Schwarz, and faster than Coulomb exchange.
These are LinK timings; PR #787 did not time the direct `jk` build.

Limits:

- `jk(screening=...)`: a non-default value works only for a single
  symmetric density (`hermi=1`, shape `(nao, nao)`). A stacked or
  non-symmetric density raises `InputError`; that build screens with
  Schwarz.
- `j(D, ...)` is the J-only build (`jk`'s J without any exchange work, for a
  caller that holds K frozen). It takes `screening=` (`"csb"` included) for
  stacks and every `hermi`; a stack is one pass per density.
- CSB is refused for terf and terfc operators.
- In a 3-D cluster CSB removes fewer quartets than in a chain (the water
  row of the table: 381 M of 528 M kept, against 130 M of 304 M on C64).

### `rsh_sr_exchange="link"`

The short-range exchange is built exactly with LinK every iteration, at the
SCF's `integral_thresh` (default 1e-12), screened by `screening`. Only the
long-range band is fitted, so the run holds one RI-K tensor instead of two.
The analytic gradient differentiates this mixed energy.

- On water / 6-31G ωB97X the energy moves by 7.7 µEh from the all-fitted
  route (measured in PR #789). That is the short-range fit error the route
  removes. `wb97x_exact_sr_energy_and_gradient_match_fd` in
  `crates/ferric-scf/tests/df_jk_gradient.rs` checks only that the move is
  between 1e-9 and 1e-4 Eh.
- Closed-shell RKS only. UKS, ROKS, stability analysis, Hessians and response
  properties raise. Use `"fitted"` there.
- Python only: there is no CLI TOML key yet.
- Pair it with `screening="csb"`. With `"schwarz"` the short-range build
  costs about as much as a Coulomb one (table above).
- The density is scaled before the LinK build: LinK's pair list ignores the
  density, which is safe only for `max|D| <= 1`, so the build runs on `D/s`
  at `thresh/s` with `s = max(1, max|D|)` and is scaled back. `link_k` does
  the same.

### A custom fitting basis

Every `df_j_aux` / `df_k_aux` keyword takes a bundled name or a `BasisSet`
(`BasisSet.bundled`, `BasisSet.from_bse_json`). The SCF config carries the
basis itself, so the SCF, gradients, Hessians, response and checkpoints all
fit with the same set.

- A `BasisSet` with the same shells as a bundled set is that set:
  `df_k_aux=BasisSet.bundled("def2-universal-jkfit")` gives the same run as
  the name.
- Any other set is recorded as `<name>#<fingerprint>`, and a checkpoint
  embeds it. A reference file saved with a custom set is read back only by a
  call with the same set.
- An unknown name raises `BasisError` (a `ValueError`) before any integral
  is computed. A wrong type raises `TypeError`.
- Not yet: `jk_auxbasis` (`run_optimize` and the MP2 drivers) takes a name
  only.

### Long-range electrostatics on a grid

`AoIntegrals.grid_lr_coulomb(omega, h, margin=10.0, eps=1e-11,
memory_budget_gb=None)` sets up a `GridLrCoulomb` once per geometry. Its
`build(D)` returns `(M, E)` for one symmetric AO density `D`:

- `M = J^LR[D] + V_ne^LR`, an `(nao, nao)` matrix, equal to `dE/dD`;
- `E = ½ D·J^LR[D] + D·V_ne^LR + E_nn^LR`, in Hartree.

"LR" is the `erf(ω r)/r` part of the Coulomb kernel. The build treats the
electrons and the nuclei together, as one neutral charge, on one uniform
grid.

#### The ω_J split

Split the Coulomb kernel at a free parameter `ω_J`:

```
1/r = erfc(ω_J r)/r + erf(ω_J r)/r
```

The grid builds the long-range half. You build the short-range half
analytically: `J^SR` from `jk(D, "erfc", ω_J, screening="csb")`,
`V_ne^SR = V_ne - V_ne^LR` and `E_nn^SR = E_nn - E_nn^LR`. Then

```
J[D] + V_ne = J^SR[D] + V_ne^SR + M
```

`ω_J` is not the ω of a range-separated functional. It only says where the
electrostatics are cut, and the sum does not depend on it (up to the grid
error). A small `ω_J` lets the grid be coarse and makes the short range long;
a large one does the opposite.

There is no Python block for `V_ne^LR` alone. The test
`crates/ferric-python/tests/test_grid_lr_coulomb.py` (`_exact_lr`) builds it
from `eri3` against a unit Gaussian charge of exponent `ω_J²` on each
nucleus, whose potential is `erf(ω_J r)/r`. The example below does the same.

```python
import json
import math

import numpy as np
from scipy.special import erf, erfc

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/alkane_8.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
ints = ferric.AoIntegrals(mol, bs)
D = ferric.run_rhf(mol, bs).density()  # any symmetric AO density
omega = 0.3  # omega_J, Bohr^-1

# Long range: electrons and nuclei on one grid of spacing h (bohr).
grid = ints.grid_lr_coulomb(omega, 1.0)  # once per geometry
M, E_lr = grid.build(D)  # once per density

# Short range: J^SR from one CSB-screened erfc pass ...
J_sr = ints.jk(D, "erfc", omega, 1e-12, screening="csb")[0]

# ... V_ne^LR from unit Gaussian charges of exponent omega^2 on the nuclei ...
z = np.array(mol.atomic_numbers(), float)
r = np.array(mol.coords_bohr())
shell = {"function_type": "gto", "region": "", "angular_momentum": [0],
         "exponents": [repr(omega**2)], "coefficients": [["1.0"]]}
with open("charges.json", "w") as f:
    json.dump({"name": "unit-charges",
               "elements": {str(int(e)): {"electron_shells": [shell]}
                            for e in sorted(set(z))}}, f)
e3 = np.asarray(ints.eri3(ferric.BasisSet.from_bse_json("charges.json")))
charge = 2**0.75 * (math.pi / omega**2) ** 0.75  # integral of the unit s function
V_lr = -np.einsum("a,amn->mn", z, e3) / charge
V_sr = np.asarray(ints.nuclear()) - V_lr

# ... and the nuclear repulsion's short-range part.
iu = np.triu_indices(len(z), 1)
rr = np.linalg.norm(r[:, None] - r[None], axis=-1)[iu]
E_nn_sr = float(((z[:, None] * z[None])[iu] * erfc(omega * rr) / rr).sum())

# Full Coulomb terms: the matrix J + V_ne and the energy that goes with it.
F_coul = J_sr + V_sr + M
E_coul = float(np.vdot(D, 0.5 * J_sr + V_sr)) + E_nn_sr + E_lr
```

The output is not shown here because the example was not run for this
guide.

#### Parameters, accuracy and cost

| Parameter | Unit | Meaning |
|---|---|---|
| `omega` | bohr⁻¹ | `ω_J`, where the kernel is split |
| `h` | bohr | grid spacing; controls the discretization error only |
| `margin` | bohr | how far the grid reaches beyond the outermost nuclei; controls the truncation of the density at the grid's edge |
| `eps` | | screening of primitive pairs: a pair is collocated where its smoothed value exceeds `eps` |
| `memory_budget_gb` | GiB | budget for set-up and builds; default `FERRIC_MEM_BUDGET_GB` or the detected budget |

The three errors are separate. As `h → 0` the result converges to the
`margin`-truncated, `eps`-screened value, not to the exact one. The
discretization error falls like `exp(-c/h²)`. The tests pin it against the
exact long-range terms on ethane / def2-SVP at `ω_J = 0.3`: energy and
matrix within 1e-4, 1e-6 and 2e-9 at `h` = 1.5, 1.2 and 1.0 bohr (measured
in PR #795: |ΔE| = 2.2e-5, 1.8e-7, 1.9e-10). A rule of thumb from the
binding's docstring: `h ≈ 0.3/ω_J` gives about 1e-4 µEh per atom with the
defaults. A smaller `ω_J` therefore allows a coarser grid.

Cost, from PR #795 (one build at a fixed density, def2-SVP alkanes, 2 threads,
`OPENBLAS_NUM_THREADS=1`; set-up / build in seconds):

| N | nao | grid ω_J 0.3, h 1.0 | grid ω_J 0.15, h 2.0 | split RI-J |
|---|---|---|---|---|
| 8 | 202 | 0.014 / 0.128 | 0.004 / 0.064 | 0.046 / 0.557 |
| 32 | 778 | 0.041 / 0.576 | 0.026 / 0.344 | 0.808 / 5.339 |
| 96 | 2314 | 0.142 / 1.906 | 0.106 / 1.133 | 15.25 / 37.60 |

Over N ≥ 16 the build time grows as N^1.18 (ω_J 0.3, h 1.0) and N^1.05
(ω_J 0.15, h 2.0), against N^1.73 for the split RI-J build. The grid is not
the expensive part of the split: in the same runs the grid build was 0.6–2%
of the short-range `jk` pass it pairs with.

#### Memory and limits

- No pair data is stored. The object holds two grids, the smoothed nuclei
  and the transformed kernel: 1.2–6.9 MB from C8 to C96 at `h` = 1.0
  (PR #795).
- Set-up and every build are admitted against `memory_budget_gb` and the
  process memory pool before allocating; a refusal raises
  `MemoryBudgetError`. Each build charges the stored grids to its own call's
  pool. Between builds the stored grids are not charged to other calls, the
  same as the `df_jk` and `split_ri_j` objects.
- `D` must be symmetric and `(nao, nao)`.
- Refused with `InputError`: a non-positive or non-finite `omega`, `h` or
  `eps`, a negative or non-finite `margin`, and a grid too large to index (an
  axis or the padded grid above 2³¹ points). A shell above l = 4 raises
  `UnsupportedError`.
- Nuclear charges are the basis's effective ones: ECP cores are removed and
  ghost atoms carry no charge.

## 6. Errors

Every exception ferric raises for a failed computation derives from
`ferric.FerricError` **and** from the builtin class it raised before the
hierarchy existed, so `except RuntimeError` / `except ValueError` /
`except NotImplementedError` handlers keep working and messages are unchanged.

| class | also | meaning |
|---|---|---|
| `ConvergenceError` | `RuntimeError` | a typed non-convergence (`ScfConvergence`, `Convergence`): SCF, CC, a response solver, the orbital optimisation |
| `BasisError` | `InputError`, `RuntimeError` | an unknown, unparsable or non-covering basis set / ECP (also a `ValueError`: `BasisSet.bundled` raised that, the `run_*` drivers `RuntimeError`) |
| `NumericalError` | `RuntimeError` | a typed linear-algebra failure (`Lapack`) |
| `MemoryBudgetError` | `RuntimeError` | a typed memory refusal (`MemoryExhausted`) |
| `UnsupportedError` | `NotImplementedError` | a valid option combination the method does not implement (`Unsupported`) |
| `InputError` | `ValueError` | an invalid argument or option value |
| `ComputationError` | `RuntimeError` | any other failure that carries no type |

The classes follow the *typed* failure the Rust code returns, not the topic. A
failure still returned as untyped text is a `ComputationError` even when it
is "really" a convergence or memory problem (the pre-flight memory check in
`ferric-core` is one, an unknown functional another), so
`except ferric.ComputationError` is **not** "all runtime failures": catch
`RuntimeError` for that, or `FerricError` for everything ferric raises on
purpose.

```python
try:
    ferric.run_frequencies(mol, "def2-svp", scf_max_iter=20)
except ferric.ConvergenceError:
    ...  # retry with a level shift
except ferric.InputError:
    ...  # fix the call
```

Things to know when upgrading:

- `type(e).__name__` and the traceback's first token change
  (`ValueError: ...` is now `ferric.InputError: ...`). The message after it
  is the same text. Code that compares the class name or parses the
  traceback line must be updated; `isinstance` and `except` are unaffected.
- A failure that carries `FerricError::Unsupported` and was raised through a
  plain `RuntimeError` (the local OP-MP3 refusals in `run_opmp3`, for
  example) is now an `UnsupportedError`, so `except NotImplementedError`
  (including the handlers in `ferric.ase`) now catches it. It is still a
  `RuntimeError`.
- A bad auxiliary basis from a driver is a `BasisError`, which is also a
  `ValueError`: `except ValueError` now catches it.
- `ferric.qcschema.run` classifies by these classes (see its docstring): a
  driver basis failure is `input_error` (it was `execution_error`).

What stays plain (not in the hierarchy): `TypeError` from argument
conversion; `configure_gpu` / `configure_precision` and the GPU settings
helpers, `set_blas_threads` and the libint test hook (plain `ValueError` /
`RuntimeError`); `Molecule.from_xyz`'s `OSError` for a missing file and the MD
writers' `OSError`; `NotImplementedError` from the symmetry-frame accessors
(`density`, `mo_coefficients`, `gradient` of a `symmetry=True` result);
exceptions raised by pure-Python helpers (`ferric.ase`, `ferric.serialize`,
...); and Rust panics (`pyo3_runtime.PanicException`). The periodic drivers
map `General` and `MemoryExhausted` refusals to `InputError`, as they raised
`ValueError` before.

See `ARCHITECTURE.md` ("Errors") for the mapping from the Rust `FerricError`
variants and the rule for method authors.
