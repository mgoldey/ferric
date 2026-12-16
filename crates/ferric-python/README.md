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
exchange, Coulomb operator only; uses the CLI defaults for grid, overlap fit
and kernel; those knobs are not exposed in Python). All three are
honoured by the RHF, UHF and ROHF solvers. See the book's *Choosing how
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
* **`run_pdep_rpa(mol: Molecule, basis_set: BasisSet, auxbasis: BasisSet, frozen_core: int | str = None, n_quad: int = None, quadrature: str = None, u0: float = None, trunc_thresh: float = None, eigensolver_conv_thresh: float = None, run_diagnostics: bool = False, k_builder: str = None) -> PdepRpaResult`**:
  Runs PDEP-RPA calculations.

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
* **`ferric.mlip`**: `write_extxyz`, `write_asedb`, `frames`, `to_atoms` (QCSchema results or `FerricCalculator` atoms -> extended XYZ / ASE database, eV and eV/Angstrom, level-of-theory metadata; writing needs `pip install "ferric[ase]"`).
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
| `df_j_aux`, `df_k_aux` | a bundled name, or a `BasisSet` | the fitting basis; a `BasisSet` object is used as the basis itself |

### Worked example: ωB97X on an alkane

```python
import json

import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/alkane_20.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
XC = "HYB_GGA_XC_WB97X"  # omega = 0.3 Bohr^-1

# 1. Exact short-range exchange (LinK), screened by CSB; long range fitted.
res = ferric.run_dft(mol, bs, XC, rsh_sr_exchange="link", screening="csb")


# 2. A smaller long-range fitting basis: def2-universal-jkfit without the
#    primitives tighter than exponent 1 (an example cut, see the limits below).
def trimmed_jkfit(path, cut=1.0):
    full = ferric.BasisSet.bundled("def2-universal-jkfit")
    elements = {}
    for z in full.elements():
        shells = []
        for l, _pure, exps, coefs in full.shells(z):
            keep = [(e, c) for e, c in zip(exps, coefs) if e <= cut]
            if keep:
                shells.append({
                    "function_type": "gto_spherical",
                    "angular_momentum": [l],
                    "exponents": [repr(e) for e, _ in keep],
                    "coefficients": [[repr(c) for _, c in keep]],
                })
        if shells:
            elements[str(z)] = {"electron_shells": shells}
    with open(path, "w") as f:
        json.dump({"name": "jkfit-cut1", "elements": elements}, f)
    return ferric.BasisSet.from_bse_json(path)


lr_fit = trimmed_jkfit("jkfit-cut1.json")
res_small = ferric.run_dft(
    mol, bs, XC, rsh_sr_exchange="link", screening="csb", df_k_aux=lr_fit
)
print(res.total_energy, res_small.total_energy)

# 3. The same builds as numpy blocks, for prototyping (omega in Bohr^-1).
ints = ferric.AoIntegrals(mol, bs)
D = res.density()
J, K = ints.jk(D, "erfc", 0.3, 1e-10, screening="csb")
K_sr, stats = ints.link_k(D, "erfc", 0.3, 1e-10, screening="csb")
print(stats["quartets"])
```

`df_j_aux` is left at its default, so Coulomb keeps the full fitting basis.
Under `rsh_sr_exchange="link"` the `df_k_aux` basis fits only the long-range
band. The example's output is not shown here because it was not run for this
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
- For Coulomb builds CSB changes little. With LinK it drops at most 1% of the
  quartets; in the direct `jk` build it dropped none and cost about 8% more
  (prototype study below).
- `"csam"` is an estimate, not a bound: it can fall below a true integral.
  `jk` and `link_k` refuse it for erfc. `run_dft` accepts it and builds the
  short-range band with CSB instead.

Accuracy: CSB drops only quartets below the threshold, so the result moves
by no more than the screening error. On a converged density the largest
`|K_csb - K_schwarz|` was 5.2e-11 (direct `jk`, C40, C64 and a 192-atom
water cluster, def2-SVP, ω = 0.42 Å⁻¹, threshold 1e-10). In an SCF,
`test_rsh_exact_sr.py` requires the CSB and Schwarz energies to agree to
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
The direct `jk` build gains less: on the same systems (J and K, erfc, CSB
against Schwarz) it was 1.70x faster on C40, 1.52x on C64 and 1.06x on the
water cluster. The direct loop still walks every ket candidate and skips
only the integral. These direct-build numbers and the 5.2e-11 above come
from the short-range exchange prototype study (`prototypes/pao_df/README.md`
on the `ccr-9f91f068-2enito` branch), not from a test.

Limits:

- `jk(screening=...)`: a non-default value works only for a single
  symmetric density (`hermi=1`, shape `(nao, nao)`). A stacked or
  non-symmetric density raises `InputError`; that build screens with
  Schwarz.
- CSB is refused for terf and terfc operators.
- In 3-D clusters CSB is looser than in chains: the `M` terms use the
  diagonal `(μμ|λλ)` and ignore how weakly each pair overlaps.

### `rsh_sr_exchange="link"`

The short-range exchange is built exactly with LinK every iteration, at the
SCF's `integral_thresh` (default 1e-12), screened by `screening`. Only the
long-range band is fitted, so the run holds one RI-K tensor instead of two.
The analytic gradient differentiates this mixed energy.

- On water / 6-31G ωB97X the energy moves by 7.7 µEh from the all-fitted
  route (PR #789; pinned by `wb97x_exact_sr_energy_and_gradient_match_fd` in
  `crates/ferric-scf/tests/df_jk_gradient.rs`). That is the short-range fit
  error the route removes.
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
- Any other set is recorded as `<name>#<fingerprint>`, and a checkpoint or
  reference file embeds it. A reference file saved with a custom set is read
  back only by a call with the same set.
- An unknown name raises `BasisError` (a `ValueError`) before any integral
  is computed. A wrong type raises `TypeError`.
- Not yet: `jk_auxbasis` (`run_optimize` and the MP2 drivers) takes a name
  only.

How small can the long-range basis be? In the prototype study above
(wB97X/def2-SVP, exact short range, full Coulomb fit), the exponent <= 1 cut
of `def2-universal-jkfit` kept 1158 of 2256 functions on C20H42, moved the
SCF energy by 0.25 µEh and cut the SCF from 110.5 s to 81.8 s. The error
depends on the element: the same cut gave 6.9 µEh on HBr and 2.1 µEh on HCl.
The same cut ruins a short-range fit, so trim `df_k_aux` only together with
`rsh_sr_exchange="link"`. Check a trimmed set against the full one on your
own molecules before you rely on it.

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
