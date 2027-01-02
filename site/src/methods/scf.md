# SCF and DFT

Hartree–Fock and Kohn–Sham DFT, and what is built on them: dispersion,
relativity, solvation, gradients, optimization, frequencies and transition
states. The `[scf]` and `[dft]` keys are in [Input file](../reference/input.md#scf);
grades are on [Capabilities and validation](../reference/validation.md).
Options that trade speed, memory and accuracy are on
[SCF speed, memory and accuracy options](../reference/scf-options.md).

## A minimal run

From Python, with no input files:

<!-- doctest -->
```python
import ferric

water = ferric.Molecule.from_xyz_string(
    """3
water
O   0.000000   0.000000   0.117790
H   0.000000   0.755453  -0.471161
H   0.000000  -0.755453  -0.471161
""",
    0,
    1,
)  # charge 0, spin multiplicity 1
basis = ferric.BasisSet.bundled("sto-3g")

hf = ferric.run_rhf(water, basis)
ks = ferric.run_dft(water, basis, functional="PBE")
print(hf.converged, f"{hf.energy:.10f}")
print(ks.converged, f"{ks.total_energy:.10f}")
```

```text
True -74.9631468000
True -75.2257707286
```

The same Kohn–Sham run for the command line, with the geometry in `water.xyz`:

```toml
[molecule]
xyz = "water.xyz"

[basis]
name = "sto-3g"

[method]
kind = "ksdft"

[dft]
functional = "PBE"
```

Run it with `ferric water.toml`. Use `kind = "rhf"` and drop `[dft]` for
Hartree–Fock. Read `converged` before you use any number (see
[When it does not converge](#when-it-does-not-converge)).

## Hartree–Fock

**What it is.** RHF (closed shell), UHF and ROHF (open shell), with DIIS,
Schwarz screening, and a choice of direct, LinK, density-fitted (RI-J / RI-K)
or seminumerical (COSX) Fock builds (see
[Choosing how exchange is built](../reference/scf-options.md#choosing-how-exchange-is-built)). The open-shell solvers add per-spin DIIS, a virtual-block level shift,
augmented-Hessian Newton, and **Maximum-Overlap-Method (MOM)** orbital tracking
for near-degenerate cases (Gilbert, Besley & Gill 2008). These exist because
specific systems failed without them.

**Run it.** `method.kind = "rhf"` / `"uhf"` / `"rohf"` (`examples/water-rhf.toml`,
`examples/h_uhf.toml`); Python `ferric.run_rhf`, `run_uhf`, `run_rohf`. Spin
and charge are set on the molecule (`Molecule.from_xyz(path, charge,
multiplicity)`), not on the solver call.

**Defaults.** Exact four-index J and K (no density fitting) unless
`[scf] df_j_aux` / `df_k_aux` are set. Convergence gates on the density:
`density_conv = 1e-6` by default; `energy_conv` (default 1e-3) is a sanity
bound, not the convergence target; a value below the estimated noise floor of the
energy change draws a warning (see [sharp bits](../using/sharp-bits.md)).
Every molecular run states the thresholds it used on the `setting` lines of the
certificate it prints (`scf convergence` on a correlated method's).

The stability of the solution is **not** checked by default: a converged SCF can
be a saddle point rather than a minimum, most often for open shells, stretched
bonds and transition metals. The certificate says so on its `stability` line.
Turn the check on with `[scf] check_stability = true`, or let
`stability_descent = true` (Python `stability_descent=True`) check it and follow
a saddle to a lower solution. ROHF has no check.

| Run | Default `density_conv` |
|---|---|
| SCF energies, and SCF optimizations and frequencies | 1e-6 |
| The reference SCF of a correlated energy (MP2, CC, RPA, GW, TDDFT, CAS methods, OP-MP3, double hybrids) | 1e-8 |
| The reference SCF of a correlated gradient: optimizing or taking frequencies with an MP2 kind, `rpa` or `pdep-rpa` | 1e-9 |
| Periodic SCF at the Gamma point | 1e-10 |

An HF or Kohn-Sham energy has an error of second order in the density change; a correlation
energy and its gradient are of first order in it. Largest error of the total
RI-MP2, CCSD and RPA energies of water, OH, NH2, H2CO and benzene (cc-pVDZ;
RPA on the closed shells only) against an SCF converged to 1e-10, with the
iterations each threshold adds to the 1e-6 run:

| `density_conv` | Largest error (Ha) | Extra iterations |
|---|---|---|
| 1e-6 | 6e-8 | 0 |
| 1e-7 | 5e-9 | 2 |
| 1e-8 | 2e-10 | 3 to 4 |

Set `density_conv = 1e-9`
(Python `scf_density_conv=1e-9`) on both runs when you compare a correlated
energy with the energy of an optimization step.

**Accuracy.** Proven (`rhf`, `uhf`, `rohf`).

## Kohn–Sham DFT

**What it is.** Kohn–Sham DFT through **libxc**: LDA, GGA, hybrid and
range-separated hybrid functionals (for example PBE, B3LYP, ωB97X-V), **VV10**
nonlocal correlation, the **SCAN / r2SCAN / TPSS** meta-GGAs (τ-dependent;
no density Laplacian), and the hybrid meta-GGAs **TPSSh, M06-2X, SCAN0,
r2SCAN0** and **ωB97M-V** (range-separated, with VV10).
Any libxc meta-GGA identifier (`MGGA_*`, `HYB_MGGA_*`) is accepted unless libxc
flags it as needing the density Laplacian (`XC_FLAGS_NEEDS_LAPLACIAN`, e.g.
SCAN-L, BR89), which is refused with a message naming that component. A hybrid meta-GGA
takes its exact-exchange fraction, and range separation if any, from libxc,
the same way the hybrid GGAs do. The solvers cover RKS, UKS and ROKS.

**Run it.** `method.kind = "ksdft"` with `[dft] functional = "PBE"`
(`examples/water-wb97xv.toml`, `examples/benzene-dfb3lyp.toml`); Python
`ferric.run_dft` or `run_ksdft`. The two Python entry points are **closed shell
(RKS) only**. In the CLI, `ksdft` on a molecule with multiplicity > 1 runs UKS,
and `kind = "uhf"`/`"rohf"` with `[dft] functional` run UKS/ROKS. Open-shell
KS is also the reference inside `rpa`, `pdep-rpa` and `gw` (`[rpa] xc` with
multiplicity > 1), and in Python through
`run_frequencies(reference="uhf", xc=...)` and QM/MM
(`run_qmmm(method="uks")`); see [Capabilities and validation](../reference/validation.md).

**Defaults.**

- Functional: none. It is required: `ksdft`, `run_dft` and `run_ksdft` refuse
  to run without one.
- Grid: Becke partitioning of atom-centred Treutler–Ahlrichs radial ×
  Lebedev angular grids, up to **75 × 302** points per atom, **pruned** by
  default (`grid_prune = "nwchem-radial"`: NWChem angular regions, and 50
  radial shells for H and He, 66 for Li–Ne, 75 for heavier atoms) with a
  **1e-14 weight cutoff** (`grid_weight_cut`, ORCA's `WeightCut`), the class
  of PySCF's level-3 default. PBE0/def2-SVP energies are within 0.2 to
  3.5 µHa of a flat 150 × 974 grid on H2O, (H2O)2, benzene and (H2O)8, 12 µHa
  on aspirin and 26 µHa on caffeine (`benchmarks/xc-grid/`). Until Dec 2026
  the default was 75 × 110, off by up to 354 µHa on the same set (benzene);
  `grid_angular = 110` reproduces it.
- The flat grid is `grid_prune = "none"` with `grid_weight_cut = 0`.
  `"nwchem"` prunes the angular grid only (about 23% fewer points,
  `examples/water-pbe-pruned-grid.toml`); `"defgrid1"`–`"defgrid3"` are
  ORCA 6.1's DEFGRIDs, with their own sizes: fewer radial shells than the
  default (H 30/35/44, Li–Ne 38/44/53, Na–Ar 46/54/63 against 50/66/75) but
  more angular points (peak orders 194/302/590 for heavier atoms and 110/194/434
  for H and He, against 110). `defgrid2`, ORCA's default, moved PBE/def2-SVP
  energies by 1e-3 to 4e-3 Ha from the flat grid. Setting only some of the
  grid keys keeps the default's value for the others. Optimization,
  frequency (including the analytic moving-grid Hessian) and TDDFT runs use
  the grid the SCF ran on.
- A **meta-GGA** (SCAN, r2SCAN, TPSS, and hybrids such as TPSSh and M06-2X)
  has a finer default, **150 × 434** with the same pruning and weight cutoff,
  for energies, gradients, frequencies, TDDFT and an RPA or GW reference. Its
  τ-dependent integrand converges more slowly with the grid, above all with
  the radial shells: on water/6-31G the SCAN gradient on a pruned 75 × 110
  grid was 5.6e-4 Ha/Bohr from a 99 × 590 grid, and pruning alone, which thins
  the hydrogens' shells, made up more than half of it. An XC pass costs about
  three times that of 75 × 302. `grid_radial = 75` with `grid_angular = 302`
  is the grid of every other functional, and of a meta-GGA before Dec 2026.
  SCAN itself is not converged to 1e-4 eV in its excitation energies on any
  grid tried; r2SCAN is the smoother choice.
- J and K: **an energy uses exact four-centre J and K** unless you name a
  fit, for every functional and spin, as `rhf` does. Optimizations,
  frequencies and MD fit both on `def2-universal-jkfit`, and the run log says
  so. `df_j_aux` and `df_k_aux` name the fits
  ([Making it faster](#making-it-faster)). The fitting error grows with size:
  at PBE/STO-3G against exact J it was 0.28 kcal/mol for water, 1.16 for
  benzene and 9.5 for a 71-atom drug molecule.
- Meta-GGAs get an automatic 0.5 Ha virtual-block level shift (ramped to zero
  at convergence) when you set none, because τ amplifies grid noise and plain
  DIIS limit-cycles.

The RI-J tensor is f64 unless you name f32
([RI-J tensor precision](../reference/scf-options.md#ri-j-tensor-precision)).

**Accuracy.** `ksdft` is Proven. SCAN/r2SCAN/TPSS energies are pinned against
PySCF; TPSS gradients have no PySCF pin
([what was compared](../reference/scf-options.md#kohnsham-reference-checks)). Laplacian-dependent
meta-GGAs are refused, not approximated. Periodic (PBC) routes refuse hybrid
meta-GGAs. The
\\( V_{xc} \\), \\( f_{xc} \\), VV10, Becke-weight and gradient formulas are
derived in [DFT derivations](./dft-derivations.md).

## Choosing settings

- **Functional.** Name it in `[dft] functional`; there is no default.
  [Choosing a method](../using/choosing-a-method.md) says
  which method suits a task and how far it is validated.
- **Dispersion.** Semilocal and most hybrid functionals miss London dispersion.
  Add `dispersion = "d3bj"` or `"mbd"` (below).
- **Basis.** Name it in `[basis] name`. Correlated methods and fits need a
  matching auxiliary basis
  ([pairs](../using/choosing-a-method.md#pairing-an-orbital-basis-with-its-auxiliary-basis)).
- **Grid.** Keep the default. Refine it (`grid_radial`, `grid_angular`) to test
  grid sensitivity. SCAN is not converged on any grid tried for excitation
  energies; prefer r2SCAN.
- **Density fitting.** Energies use exact J and K unless you name `df_j_aux` or
  `df_k_aux`. Fit when the SCF is too slow, and use one choice for every energy
  you subtract ([Making it faster](#making-it-faster)).

## Dispersion correction: D3(BJ)

**What it is.** Grimme's D3 with Becke–Johnson damping, a post-SCF pairwise
correction, implemented natively in Rust: the two-body term, plus the
Axilrod–Teller–Muto three-body term when its scale `s9` is nonzero. `s9`
defaults to 0 (off), the reference default for a named functional
(simple-dftd3 without `--atm`).

**Run it.** `[dft] dispersion = "d3bj"` on `method.kind = "ksdft"`
(`examples/water-pbe-d3bj.toml`); `"d3bj(b3lyp)"` borrows another functional's
fitted damping parameters. Python: `run_dft(..., dispersion="d3bj")`, or
`ferric.d3bj_energy(mol, functional, s9=0.0)` for the correction alone;
`s9=1.0` adds the three-body term. The CLI and `run_dft(dispersion=...)` use
`s9 = 0`.

**Scope.** The damping parameters are fitted per functional, so the key is
refused on any method other than `ksdft`. Tabulated functionals, each equal
to simple-dftd3 1.6.0's rational-damping entry: BLYP, BP86, B97-D, PBE, PBE0,
revPBE, B3LYP, TPSS, TPSS0, B2PLYP, BHLYP, SCAN, r2SCAN, ωB97X. M06-2X has no
D3(BJ) fit (only zero-damping D3(0)) and is an error. The `wb97x` row is
ωB97X-D3(BJ) (Najibi and Goerigk, JCTC 14, 5725 (2018)): D3(BJ) fitted to
replace the VV10 term of ωB97X-V, so it belongs to ωB97X-V's functional
without VV10, not to the 2008 ωB97X (libxc `HYB_GGA_XC_WB97X`). It is not
ωB97X-D3 (Lin, Li, Mao and Chai, JCTC 9, 263 (2013)), a separate functional
fitted with zero damping, nor ωB97X-D (Chai and Head-Gordon, 2008).
ferric cannot run ωB97X-D3(BJ) as published: `functional = "wB97X-V"` with
`dispersion = "d3bj"` finds no `wb97x` row (the lookup uses the functional's
own name), and `dispersion = "d3bj(wb97x)"` adds D3(BJ) on top of the VV10
term instead of replacing it. ferric has no ωB97X-V-without-VV10 functional,
so the `wb97x` row is tabulated for comparison with simple-dftd3 only.
`task = "optimize"` works (the D3
gradient is implemented; `ferric-d3/tests/gradient_vs_fd.rs`), and so does
`task = "frequencies"` on RKS, UKS and ROKS: see
[Frequencies with dispersion](#frequencies-with-dispersion).

**Accuracy.** Energy and analytic gradient agree with simple-dftd3 1.6.0
with the three-body term off and on, on nine molecules from water to benzene
and CHBr3: 1.2e-13 Ha and 5.5e-13 Ha/Bohr on the totals, 2.6e-15 Ha on the
three-body part (`ferric-d3/tests/vs_reference_dftd3_atm.rs`). The three-body
term is 0.1% of the two-body energy at benzene and grows with size. Unlike
simple-dftd3, no real-space cutoff is applied (it drops triples beyond
40 Bohr), and the triple sum costs O(N³).

## Dispersion correction: MBD@rsSCS

**What it is.** The many-body dispersion energy of Ambrosetti et al. 2014
(range-separated self-consistent screening), added post-SCF. Its per-atom
inputs are Tkatchenko–Scheffler free-atom α, C6 and R_vdW scaled by Hirshfeld
volume ratios v_A / v_A^free of the converged SCF density; the free-atom
volumes come from live free-atom SCFs in the same basis. The free atom is
spherical and not spin-polarised, the convention of FHI-aims. It takes the
molecule's functional if that is semi-local, the parent of a hybrid (PBE for PBE0
and HSE06), or LDA where there is no parent. The output names it. It is solved
for the isolated atom: point charges, external fields, implicit
solvent, polarizable sites and cDFT constraints of the molecular run are not
applied to it. The
model itself is described under
[Polarizabilities and dispersion coefficients](./rpa-gw.md#polarizabilities-and-dispersion-coefficients).

**Run it.** `[dft] dispersion = "mbd"` on a Kohn–Sham SCF
(`examples/water-pbe-mbd.toml`) uses the β published for `[dft] functional`
(PBE 0.83, PBE0 0.85, HSE06 0.85); `"mbd(pbe0)"` uses another functional's β.
Any other functional is an error, not a default β. The printout gives
`E(KS-DFT)`, `E(MBD@rsSCS)` with β and the functional, and the corrected
total; the JSON run log's `run_end` record carries the corrected total as
`energy`, with `scf_energy` and a `dispersion` object (`model`, `params`,
`energy`, `beta`, `volume_ratios`) in `extra` (D3(BJ) runs log the same
object without `beta` and `volume_ratios`). UKS/ROKS energy runs, which write
no `run_end` record, write a `dispersion` record with the same fields. Python:
`run_dft(..., dispersion="mbd")`, which also reports `DftResult.volume_ratios`.

**Gradient.** `task = "optimize"` on an RKS, UKS or ROKS reference and
`run_dft(with_gradient=True)` add the exact analytic MBD@rsSCS gradient: the
explicit dependence on the nuclear positions, and the dependence through the
Hirshfeld volumes, including how the SCF density itself responds to the
displacement. That response is the orbital relaxation, obtained from one
coupled-perturbed Kohn–Sham (Z-vector) solve per gradient; it costs about as
much as a few SCF iterations. On a UKS reference the solve is coupled across
the α and β orbital rotations (Coulomb couples the spins; exchange and the XC
kernel are spin-resolved), and the orthonormality of each spin's occupied
orbitals enters separately. On a ROKS reference the solve runs over the three
rotation blocks of the shared orbitals (closed→virtual, open→virtual,
closed→open) with the exact restricted-open-shell orbital Hessian, and the
closed and open orbitals are kept orthonormal as one set, which adds a
closed–open cross term to the orthonormality contribution. The volumes are
integrated on a lattice anchored to the molecular centroid, and its motion is
part of the gradient.

Against finite differences of the full SCF + MBD calculation at 6-31G, the
gradient error is at most 7.5e-9 Hartree/Bohr
([table](../reference/scf-options.md#mbdrsscs-gradient-checks)).

For a linear radical whose state breaks the cylindrical
symmetry (²Π: OH, NO, CH), a rotation of the electrons about the molecular
axis is an orbital rotation that leaves the energy unchanged, so the orbital
Hessian has a null mode; only the anisotropy of the XC grid gives it a small
eigenvalue of either sign. The UKS and ROKS Z-vectors detect it on linear
molecules and solve on its complement, which is exact for a property that is
symmetric about the axis. A state with any other negative or near-null
orbital-Hessian direction is still refused (the UKS-PBE CH state is a saddle
point and is refused). The relaxation term needs an LDA, GGA or hybrid-GGA
functional without VV10, no implicit solvation, polarizable embedding or cDFT
constraints, and integer aufbau occupation (no MOM). With COSX exchange the
overlap fit must be off (`cosx_overlap_fit = false`); the UKS-PBE0 + COSX
gradient on NH2/STO-3G agrees with finite differences of the full pipeline to
2.3e-11. Other setups are refused rather than given an
approximate gradient. Python's `run_dft` is closed-shell only; open-shell
frequencies with MBD@rsSCS run through the CLI or `run_frequencies`.

## Frequencies with dispersion

**What it is.** Harmonic frequencies on the dispersion-corrected surface
E(KS) + E(disp), on an RKS, UKS or ROKS reference.

D3(BJ) depends on the geometry only. Its Hessian is analytic
(`ferric_d3::d3bj_hessian`, derivation in `book/src/25-dispersion/01-d3bj.md#d3bj-hessian`). The run takes the Hessian route it would take without
dispersion and adds the D3(BJ) Hessian: under `hessian = "auto"`, the analytic
moving-grid KS Hessian (RKS or UKS; LDA, GGA, pure or global hybrid; ECPs
allowed) plus the D3(BJ) Hessian, with no gradient evaluations. Where no
analytic KS Hessian applies (ROKS, meta-GGA, VV10, range-separated hybrids),
`auto` differences the KS + D3(BJ) gradient. An explicit
`hessian = "analytic-moving-grid"` on one of those references is refused
before the SCF. The ATM three-body term (`s9 != 0`, Rust API only) has no
Hessian and is refused.

MBD@rsSCS follows the density. Its Hessian is the central difference of the
corrected analytic gradient: at each of the 6N displaced geometries the SCF
of that reference is converged, the KS gradient and the MBD gradient are
evaluated there, and their sum is differenced. The MBD gradient is the exact
one above, with the Z-vector of the reference solved (RKS, UKS or ROKS), so
the response of the Hirshfeld volumes to the displacement, through the SCF
density, is in the Hessian. With MBD, `[frequencies] hessian = "analytic"` and
`"analytic-moving-grid"` are errors and `"auto"` runs finite differences.

**Run it.** `[dft] dispersion` with `method.task = "frequencies"` on a KS
SCF: `ksdft`, or `rhf`/`uhf`/`rohf` with `[dft] functional`. The printout gives the corrected `energy`, `E(KS-DFT)`
and the dispersion energy at the input geometry, and the JSON run log gets a
`dispersion` record with the same fields as an energy run. Python:
`run_frequencies(mol, basis, xc="PBE", dispersion="d3bj")`, which reports
`.e_dispersion` and the corrected `.energy`; `reference="uhf"` or `"rohf"`
selects UKS or ROKS.

**Accuracy.** Each part of the Hessian agrees with second differences of its
own energy ([figures](../reference/scf-options.md#dispersion-hessian-checks)).

The shifts are small for a single molecule. For PBE/6-31G water at its
uncorrected PBE minimum (1594.35, 3500.27 and 3669.29 cm⁻¹), D3(BJ) shifts
the three modes by +0.006, −0.077 and −0.095 cm⁻¹, and MBD@rsSCS by +0.107,
−0.406 and −0.516 cm⁻¹.

## Scalar relativity: X2C-1e

`[scf] relativistic = "x2c1e"` (Python `relativistic="x2c1e"` on `run_rhf`,
`run_uhf`, `run_rohf`, `run_dft`/`run_ksdft`, `run_uks`, `run_roks`) replaces
`T + V` by the spin-free X2C-1e core Hamiltonian before the SCF: the
one-electron Dirac equation of the nuclear potential is decoupled in the
uncontracted basis (one shell per unique exponent and angular momentum) and
contracted back, with c = 137.03599967994 a.u. These are the settings of
PySCF `scf.RHF(mol).sfx2c1e()`. The two-electron interaction and property
operators stay nonrelativistic (no picture change), and the guesses (SAD,
MINAO, `basis2`) are nonrelativistic starting points only. The certificate
lists `x2c1e` among its approximations and grades the run Ungraded; post-SCF
certificates inherit it.

It matches PySCF `sfx2c1e()` to 1.6e-10 Ha or better for RHF
([checks](../reference/scf-options.md#x2c-1e-checks)).

What runs on an X2C reference: the SCF energies above, and post-SCF energies
that read only the orbitals and orbital energies (CLI kinds `rimp2`,
`scs-mp2`, `ccsd`, `ccsd(t)`). What is refused, with a message naming
`relativistic = "x2c1e"`: analytic and finite-difference gradients, Hessians
and frequencies, CLI `task = "optimize"`/`"frequencies"`, Python
`with_gradient=True`, `run_optimize`/`run_frequencies(scf_relativistic=)`,
saddle and IRC searches, Z-vector relaxed gradients, orbital-optimized MP2
(it rebuilds the nonrelativistic core Hamiltonian), periodic cells, and CLI
kinds outside the list above (`casscf` and `nevpt2` rebuild `h`). An atom
carrying an ECP is an error: the ECP already holds the core's scalar
relativity.

## Implicit solvation

Two independent implementations. Both are threaded uniformly through RHF, UHF,
ROHF and the KS variants, and both leave the energy bit-identical to vacuum
when unset.

| Model | What it is | How to run it | Anchor |
|---|---|---|---|
| **IEF-PCM** (`ferric-pcm`) | Integral-equation PCM; modified Bondi radii (H 1.10 Å), atom-centred Lebedev spheres | CLI `[pcm] solvent = "water"` (or `epsilon`), energy runs of `rhf`, `uhf`, `rohf`, `ksdft`, `rpa` and `pdep-rpa` (`examples/water-pcm.toml`), and `task = "optimize"` for `rhf`, `uhf`, `rohf` and `ksdft`. Python `run_rhf(..., solvent=78.4)` or a solvent name; also `run_rpa` and `run_pdep_rpa`. | water / STO-3G, ε = 78.4: −3.813 vs PySCF IEF-PCM −3.8228 kcal/mol |
| **COSMO** (`ferric_scf::cosmo`) | Conductor-like screening | CLI `[cosmo] epsilon = 78.39` | water / cc-pVDZ, ε = 78.39: −5.955 vs PySCF COSMO −5.94 kcal/mol (`ferric-scf/tests/cosmo_water.rs`) |

Neither has cavitation, dispersion or repulsion terms. IEF-PCM has an
analytic nuclear gradient (`ferric_pcm::pcm_gradient`: the tessera-charge
potential term plus the S/D/area response term, switching-function
derivatives included; equations in `book/src/22-implicit-solvation/04-gradient.md#gradient-derivative`), added
to the RHF, UHF, ROHF and KS gradients whenever `RhfConfig.pcm` is set. It
matches PySCF IEF-PCM `nuc_grad_method()` to 7e-11 Ha/Bohr on PySCF's
302-point cavity and finite differences of the solvated SCF energy to
3e-7 Ha/Bohr. It needs the cavity built from the molecule (an injected
`PcmConfig::cavity` is refused). There is no PCM Hessian: frequencies with
`[pcm]` are refused. COSMO has no gradient term and no Hessian: every
analytic-gradient entry (the SCF gradient dispatchers, `optimize_geometry*`,
`optimize_qmmm`, finite-difference frequencies, and CLI `task = "optimize"` or
`"frequencies"` with `[cosmo]`) refuses a COSMO SCF with "COSMO has no analytic
gradient; use [pcm] ... or finite differences". COSMO is energy-only; use
`[pcm]` for geometry work. An unknown solvent name is an error, not a silent
vacuum.

## QM/MM embedding

QM/MM (electrostatic, polarizable and Gaussian-smeared embedding, link atoms,
boundary-charge schemes, and a `[qmmm]` CLI section that reads a PQR) has its
own page: [QM/MM](../using/qmmm.md), including [its CLI section](../using/qmmm.md#from-the-cli).

## Gradients, optimization, frequencies, transition states

**Gradients.** Analytic nuclear gradients for RHF, UHF, ROHF and KS-DFT
(including meta-GGA, with grid response), checked against finite differences
and, for DFT, against PySCF. RI-MP2, SCS-MP2 and the attenuated
variants also have analytic gradients, on RHF and UHF references
([The MP2 family](./mp2.md)).

**Optimization.** `method.task = "optimize"` for `rhf`, `uhf`, `rohf`,
`ksdft`, `rimp2`, `scs-mp2`, `att-rimp2`, `scs-mp2-2terfc`, `oo-rimp2`, `rpa` and `pdep-rpa`
(`examples/h2_opt.toml`, `examples/h2-lda-opt.toml`); on an open-shell
molecule all of these but `rhf`, `oo-rimp2`, `rpa` and `pdep-rpa`. Python `ferric.run_optimize` covers
the same SCF and MP2 routes (`reference=`, `xc=`, `dispersion=`, `solvent=`,
`method="rimp2"`, `"scs-mp2"` (with `c_os=` / `c_ss=`) or `"oo-rimp2"`)
through the same library drivers. The SCS-MP2 gradient is the relaxed RI-MP2
gradient with the pair weight `(c_os + c_ss) t − c_ss t̄` in place of
`2t − t̄` (derivation in `book/src/15-correlated-gradients/02-rimp2-gradient.md#rimp2-gradient-scs-mp2`), checked against
finite differences of the SCS-MP2 energy.

**Harmonic frequencies.** `method.task = "frequencies"` for `rhf`, `uhf`,
`rohf` and `ksdft` (`examples/water-frequencies.toml`,
`examples/nh2-rohf-frequencies.toml`); Python
`ferric.run_frequencies(mol, basis_name, reference="rhf", xc=...)`. Mass-weighted,
translations and rotations projected out. The Hessian is:

- **Analytic** for closed-shell RHF and for UHF of any multiplicity, with
  exact four-centre J/K or with density-fitted J and/or K (`df_j_aux` /
  `df_k_aux`, Coulomb operator, no external potential on the fitted
  routes, a well-conditioned fitting metric), no solvent or polarizable
  embedding, and a basis up to f functions (RHF and UHF also with an ECP, on
  the fitted routes too, and with exact J/K also with fixed external point or
  smeared charges, or a uniform field),
  and for ROHF with exact four-centre J/K or RI-J / RI-K, an ECP allowed, no
  external potential and a basis up to f functions:
  one SCF plus a coupled-perturbed HF solve per nuclear coordinate (for UHF,
  one solve coupling the α and β orbital rotations; for ROHF, one solve over
  the closed-virtual, open-virtual and closed-open rotations). This
  needs a libint2 with second derivatives (the build
  `scripts/install-libint.sh` installs).
- **Analytic on the moving grid** for closed-shell Kohn-Sham (`ksdft`, or
  `rhf` with a functional) and UKS: LDA and GGA functionals, pure or global
  hybrid, exact or density-fitted J and K, Becke weight response included, so
  it is the Hessian of the surface the KS gradient differentiates. One SCF plus
  a coupled-perturbed KS solve (all nuclear coordinates solved together, one
  J/K integral pass per iteration).
- **Central finite differences of the analytic gradient** everywhere else
  (ROKS, meta-GGA, VV10, range-separated hybrids, KS with an
  external potential, `[dft] dispersion = "mbd"`, RI J/K with an
  external potential or an ill-conditioned fitting metric, solvent, polarizable
  embedding, g functions, ROHF with an external potential): 6N gradient
  evaluations. The displacement `[frequencies] delta` (default 5e-3 Bohr) is a
  real accuracy knob; the printed Hessian asymmetry, zero in exact arithmetic,
  is the check that it and the SCF thresholds suit the system.

`[frequencies] hessian` (Python `hessian=`) selects it: `"auto"` (default,
analytic where it applies, the moving-grid Hessian for closed-shell KS
and UKS),
`"analytic"` (the Hartree-Fock analytic Hessian; an error where it does not
apply, including every KS reference), `"analytic-moving-grid"` (the
KS one, RKS or UKS; an error where it does not apply) or `"fd"`. The output
names the one that ran (`Hessian = analytic`, `analytic-moving-grid` or
`finite-difference`; Python `.hessian_source`).

The moving-grid KS Hessian agrees with `"fd"` up to the finite-difference
error ([checks](../reference/scf-options.md#moving-grid-hessian-checks)). Under
`"auto"`, ROKS, meta-GGA, VV10, range-separated hybrids,
external potentials, `[dft] dispersion = "mbd"`, COSX, implicit solvent,
fractional occupations and MOM run finite differences; `"analytic-moving-grid"`
refuses them before the SCF. The size of the system does not enter: the
response keeps the orbitals on the grid (MOs × grid points × 4 for a GGA, 8
bytes each, per spin) in memory when the budget holds them, else on scratch
disk, else it recomputes them, and the Hessian has the same bits each way.

For UKS, `"auto"` takes the analytic Hessian at every size: it was 2.4 to 4.4
times faster than `"fd"` on the radicals measured
([Analytic Hessian cost](../reference/scf-options.md#analytic-hessian-cost)).

The choice is made before the SCF. An error the analytic path raises after the
SCF (for ROHF: the stored spin Fock matrices differing from those rebuilt from
the final densities by more than 1e-4 Ha, which a loose `density_conv` can
cause; a response solve that does not converge; non-positive orbital curvature;
a first-order rotation above 10 rad/Bohr) is returned as an error under
`"auto"` too, never retried with finite differences; the same holds for the
moving-grid KS Hessian (a non-converged SCF included), with one exception: a
UKS coupled-perturbed solve that fails (non-positive orbital curvature or no
convergence) makes `"auto"` run `"fd"` instead, with a warning. The measured
case is OH (²Π): its β π hole rotates about the bond at no energy cost, an
exact zero mode of the orbital Hessian, and the solve meets a curvature of
−1.9e-10; `"analytic-moving-grid"` still reports that error.

### Thermochemistry and IR intensities

Every frequency run also reports ideal-gas thermochemistry and, for the SCF
kinds, IR intensities.

**Thermochemistry.** The rigid-rotor / harmonic-oscillator model, with the
conventions of PySCF `hessian.thermo`: translational, rotational,
vibrational and electronic E, H, S and G, and the heat capacities, at
`[frequencies] temperature` (K, default 298.15) and `pressure` (Pa, default
101325, one atmosphere). Linear molecules use one rotational constant. The
electronic entropy is `R ln(2S+1)`. Imaginary modes are left out of the
vibrational terms with a warning. The masses are those of the frequency
calculation (isotope-averaged standard atomic weights); the constants are
CODATA 2018.

The rotational symmetry number σ lowers the entropy by `R ln σ` (1.38
cal/(mol K) for σ = 2) and raises G by `RT ln σ`. ferric counts the proper
rotations that map the geometry onto itself, for every point group: 2 for water
or CO2, 3 for NH3, 12 for CH4 and benzene. Atoms count as matched within 0.01
Bohr, and isotopes are told apart. The output prints the number and says that it
was detected. If a tolerance of 0.1 Bohr gives a larger number, the geometry is
probably not fully optimized, and a warning names both. `[frequencies]
symmetry_number` overrides the count.

Python: `fr = ferric.run_frequencies(...)`, then
`fr.thermo(temperature=298.15, pressure=101325.0)`, with `symmetry_number=` to
override the count (`ferric.rotational_symmetry_number(mol)` gives it alone),
returns a dict of the parts (Hartree and Hartree/K per molecule; the
`.pyi` lists the keys). The CLI prints a table and writes the same numbers
to the `thermochemistry` field of the run log's `frequencies` record.

The terms agree with PySCF's `thermo`
([checks](../reference/scf-options.md#thermochemistry-and-ir-checks)).

**IR intensities.** The harmonic intensity of each mode in km/mol, from the
dipole derivative along the normal mode. The dipole derivative comes from
the analytic nuclear gradient of SCFs solved in a uniform field of ±1e-3
a.u. (`dμ/dR = −∂²E/∂F∂R`): six extra SCF + gradient evaluations at any
molecule size, with the SCF density threshold capped at 1e-9. The CLI adds
an `IR (km/mol)` column and writes `ir_intensities_km_mol` and the dipole
derivatives to the run log (`[frequencies] ir_intensities = false` skips
them). Python: `fr.ir_intensities()`, computed on the first call.

This covers `rhf`, `uhf`, `rohf` and `ksdft` (RKS, UKS, ROKS). The correlated
kinds (`rimp2`, `scs-mp2`, `oo-rimp2`, `rpa`, `pdep-rpa`) have no dipole derivative
in ferric: the CLI leaves the column out, and `ir_intensities = true` is an
error. With `[dft] dispersion` the modes come from the corrected Hessian and
the dipole derivative from the SCF alone.

The dipole derivatives were checked against a second route
([checks](../reference/scf-options.md#thermochemistry-and-ir-checks)).

**Transition states and IRC (Python only, closed shell).**
`ferric.run_saddle(mol, basis_name, xc=...)` searches for a first-order saddle
by P-RFO, using two finite-difference Hessians with Bofill updates between
them; it costs `2(6N + 1) + (n_steps + 1)` gradient evaluations and refuses to
start from a geometry with no negative mode. `hessian="analytic"` (or `"auto"`,
which falls back to finite differences where the analytic Hessian does not
apply) swaps in the analytic RHF Hessian (with `xc`, `"auto"` takes the
moving-grid KS Hessian), which needs no displaced gradients;
`"analytic"` raises for KS `xc`, point charges / an external field, ECPs or a
basis above the libint second-derivative limit, `delta=` is only valid with
`"fd"`, and `result.hessian_source` says which ran. The default is `"fd"`. `result.is_transition_state()`
requires both convergence and exactly one imaginary frequency.
`ferric.run_irc(mol, basis_name, result.imaginary_mode)` then follows the
reaction path both ways to show which minima the saddle connects (measured
about 71 gradients per branch on NH3 inversion). Both refuse
multiplicity ≠ 1.

<a id="convergence"></a>

## When it does not converge

### Check `converged` first

A non-converged SCF has a plausible, wrong energy. What you get depends on the
call:

| Call | On a non-converged SCF |
|---|---|
| Python `run_rhf` | returns the result with `converged = False` and a `RuntimeWarning`; see `unmet_criteria` and `convergence_summary` |
| Python `run_uhf`, `run_rohf`, `run_dft`, `run_ksdft`, `run_uks`, `run_roks` and the correlated drivers | raises |
| CLI `rhf` and `ksdft`, closed shell | prints `warning: SCF did not fully converge` and still reports the energy, with `converged  = false` |
| CLI `uhf`, `rohf`, open-shell `ksdft` and correlated kinds | stops with an error |

### What runs automatically

Python `run_dft` and `run_ksdft`, and the CLI's closed-shell `rhf` and `ksdft`,
walk a ladder of up to five attempts. Each later rung starts from the density
of the one before:

1. your settings;
2. ADIIS, then Pulay DIIS;
3. the same with a level shift of at least 0.5 Ha;
4. a larger level shift (1.0 Ha if you set none) and a second-order (SOSCF) tail;
5. a level shift of at least 0.5 Ha, Fermi smearing of 0.01 Ha and the SOSCF
   tail.

The log names each rung (`[scf-ladder] rung 2/4`, counting from 0). A result
from the last rung has fractional occupations; the certificate lists `smearing`.

Your `max_iter` is the cap of the first rung only. The later rungs have their
own caps (60, 60, 80 and 100 iterations), so a small `max_iter` does not stop
the run early. Your `level_shift` applies to the first two rungs; the later ones
use it or the value above, whichever is larger. To control every rung, write
your own `[[scf.ladder]]` ([rungs](../reference/input.md#scfladder-rungs)).

Python `run_rhf`, `run_uhf` and `run_rohf` make one attempt with your settings.

### What to try

Find the symptom. The cheapest changes come first. Names are the `[scf]` keys;
Python takes the same keywords where the notes do not limit them.

| Symptom | Try | Notes |
|---|---|---|
| Still improving at the cap | raise `max_iter` (default 200) | |
| Oscillates or diverges | `level_shift = 0.2` (Hartree, default 0) | raises the virtual orbitals; ramped off at convergence. 0.2 is a useful start for OH-like doublets. A meta-GGA with no `level_shift` gets 0.5 |
| Oscillates far from convergence | `diis = "adiis"` or `"ediis"` | closed shell: CLI and `run_rhf` |
| Occupied set flips between iterations | `mom_after_iter = 5` (default 0, off) | pins the occupation by orbital overlap; the result need not be the lowest (aufbau) state. Open and closed shell |
| Stalls near the solution | `soscf = true`, or `trah_trigger = 0.01` | TRAH takes fewer iterations and more wall time (`rhf`, `uhf`). Neither runs for a range-separated functional; TRAH also skips meta-GGAs |
| Near-degenerate frontier orbitals (transition-metal dimers) | `smearing_sigma = 0.01` (Hartree) | closed shell: CLI and `run_rhf`; occupations become fractional, so the energy is not that of an integer-occupation state |
| Bad start | `guess = "minao"` (default; `"sad"` is the same) or `"hcore"`; `guess_basis = "6-31g"` ([details](../reference/scf-options.md#secondary-basis-guess-q-chem-basis2)); Python `dm0=` | the guess can change which state you reach |

`run_uhf(mom_after_iter=k)` cannot hold a non-aufbau starting occupation such
as a core hole; use `mom_reference="initial"`
([Python bindings](../using/python.md)). There is no damping key.

### Converged, but to what?

- **A saddle point.** Stability is not checked by default. Set
  `check_stability = true` to be warned, or `stability_descent = true` to follow
  the saddle downhill (see [Hartree–Fock](#hartreefock)).
- **Multiple solutions.** For systems like alkane chains, different initial
  guesses converge to different SCF solutions, each in its own basin. The guess
  picks the basin. On open shells, compare UHF with ROHF, or a second guess.
- **Density fitting has a noise floor.** DF-JK introduces an error floor that
  makes energy-based convergence criteria below roughly 1e-9 meaningless; the
  SCF gates on the density RMS change instead. Tighten `density_conv`, not
  `energy_conv` ([sharp bits](../using/sharp-bits.md#energy_conv-is-a-sanity-bound-not-a-target)).
- **Near-linear-dependence.** Diffuse (aug-) basis sets on close-packed systems
  can drive the overlap matrix near-singular; the canonical-orthogonalization
  threshold (default 1e-6) is tunable via `FERRIC_LINDEP_THRESH`. When functions
  are dropped, the output has a `lindep` line with the threshold, the number of
  functions kept and dropped and the smallest overlap eigenvalue kept; the
  certificate lists the same as a `lindep` approximation, the run log as a
  [`lindep` record](../using/run-logs.md#lindep), and Python results have
  `n_retained` and `n_dropped`.

## Making it faster

Every SCF energy uses exact four-centre J and K unless you name something
faster. Three choices replace them:

| Choice | CLI `[scf]` | Python `run_rhf`, `run_dft`, `run_uks`, ... | What changes |
|---|---|---|---|
| RI-JK | `df_j_aux = "def2-universal-jkfit"`, `df_k_aux = "def2-universal-jkfit"` | the same two keywords | J and K are density-fitted. The first thing to try, for a pure functional above all: it needs `df_j_aux` only. |
| COSX | `k_builder = "cosx"`; with `df_j_aux` named as well it is RIJCOSX | the same keywords | K on a grid. For large basis sets on systems too big for RI-JK. |
| LinK | `k_builder = "link"` | the same keyword | Exact K with distant pairs skipped. Faster than the default builder from about 8 waters on; below that the default's in-core integral store is faster. |

The MP2-family kinds take RI-JK and RIJCOSX as `[scf] jk = "rijk"` or
`"rijcosx"` (Python `scf_jk=`), which also picks the fitting set; see
[MP2](./mp2.md#making-it-faster).

n-decane / def2-SVP, 4 threads, one run each:

| Functional | exact J and K | RI-JK | energy difference |
|---|---:|---:|---:|
| PBE | 14.0 s | 3.9 s | 2.4e-4 Ha |
| PBE0 | 14.0 s | 5.2 s | 1.6e-4 Ha |

Use one choice for every energy you subtract. The fitting error is an error in
the total energy that grows with the molecule; much of it cancels between
similar structures, and none of it cancels between a fitted and an exact
energy.

A named builder always runs. A builder next to a named `df_k_aux` asks for two
exchange builders and is an error.

When an SCF is too slow, try these in order:

1. RI-JK (`df_j_aux`, and `df_k_aux` for a functional with exact exchange).
2. `k_builder`: `link` for large sparse molecules, COSX for large basis sets
   ([Choosing how exchange is built](../reference/scf-options.md#choosing-how-exchange-is-built)).
3. `save_reference` or `reference_file` when several correlated runs share one
   SCF ([Reusing a reference SCF](../reference/scf-options.md#reusing-a-reference-scf)).
4. `ri_k_local` on large, extended systems
   ([Local RI-K](../reference/scf-options.md#local-ri-k-ri_k_local)).

Lowering tensor precision (`ri_j_precision`, `ri_k_precision`) saves memory,
not much time, and adds jitter to the energy surface. Read
[RI-J tensor precision](../reference/scf-options.md#ri-j-tensor-precision)
first. Do not name f32 for geometry work or finite differences.

## Cite

DIIS: Pulay 1980. MOM: Gilbert, Besley & Gill 2008. LinK: Ochsenfeld, White &
Head-Gordon 1998. COSX: Neese et al. 2009; overlap fit: Izsák & Neese 2011.
CSB/CSAM screening: Thompson & Ochsenfeld 2017. Local RI-K: Aquilante,
Pedersen & Lindh 2007 (LK); Zienau et al. 2009 and Maurer, Clin & Ochsenfeld
2014 (CDD); related local fitting work in
[Local RI-K](../reference/scf-options.md#local-ri-k-ri_k_local). DFT grids: Becke 1988,
Treutler & Ahlrichs 1995, Lebedev & Laikov 1999. Functionals through libxc
(Lehtola et al. 2018): PBE, B3LYP, ωB97X-V, SCAN, r2SCAN, VV10. D3(BJ): Grimme
et al. 2010, Grimme, Ehrlich & Goerigk 2011. IEF-PCM: Cancès, Mennucci &
Tomasi 1997; COSMO: Klamt & Schüürmann 1993. P-RFO: Banerjee et al. 1985;
Bofill 1994. Full entries in [References](../reference/references.md).

## Moved to SCF options

These sections are now on
[SCF speed, memory and accuracy options](../reference/scf-options.md):

- <a id="ri-j-tensor-precision"></a>[RI-J tensor precision](../reference/scf-options.md#ri-j-tensor-precision)
- <a id="ri-k-tensor-storage"></a>[RI-K tensor storage](../reference/scf-options.md#ri-k-tensor-storage)
- <a id="local-ri-k-ri_k_local"></a>[Local RI-K (`ri_k_local`)](../reference/scf-options.md#local-ri-k-ri_k_local)
- <a id="range-separated-hybrids-under-ri_k_local"></a>[Range-separated hybrids under `ri_k_local`](../reference/scf-options.md#range-separated-hybrids-under-ri_k_local)
- <a id="nearby-auxiliary-fits-ri_k_local_aux"></a>[Nearby auxiliary fits (`ri_k_local_aux`)](../reference/scf-options.md#nearby-auxiliary-fits-ri_k_local_aux)
- <a id="choosing-how-exchange-is-built"></a>[Choosing how exchange is built](../reference/scf-options.md#choosing-how-exchange-is-built)
- <a id="long-range-exchange-of-range-separated-hybrids"></a>[Long-range exchange of range-separated hybrids](../reference/scf-options.md#long-range-exchange-of-range-separated-hybrids)
- <a id="compressed-short-range-exchange-rsh_sr_ace"></a>[Compressed short-range exchange (`rsh_sr_ace`)](../reference/scf-options.md#compressed-short-range-exchange-rsh_sr_ace)
- <a id="in-core-integrals-scf-eri"></a>[In-core integrals (`[scf] eri`)](../reference/scf-options.md#in-core-integrals-scf-eri)
- <a id="reusing-a-reference-scf"></a>[Reusing a reference SCF](../reference/scf-options.md#reusing-a-reference-scf)
- <a id="density-fitted-guess-df_guess"></a>[Density-fitted guess (`df_guess`)](../reference/scf-options.md#density-fitted-guess-df_guess)
- <a id="secondary-basis-guess-q-chem-basis2"></a>[Secondary-basis guess (Q-Chem `BASIS2`)](../reference/scf-options.md#secondary-basis-guess-q-chem-basis2)
- <a id="screening"></a>[Screening](../reference/scf-options.md#screening)
- <a id="determinism"></a>[Determinism](../reference/scf-options.md#determinism)
