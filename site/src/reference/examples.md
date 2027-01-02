# Examples

`examples/` has four sets of input files and a folder of Python scripts:

| Folder | What it holds |
|---|---|
| `examples/methods/<kind>/` | The shortest input of each `method.kind` (`minimal.toml`), plus `open-shell.toml`, `optimize.toml` and `frequencies.toml` where the kind supports them, and the same number from Python (`python.py`). H<sub>2</sub>, water or OH; seconds each. |
| `examples/approximations/<name>/` | Each approximation beside its exact partner (`exact.toml`), with the measured energy difference in the comment. |
| `examples/full/` | Every key of every section written out at its default: one file per `method.kind`, and `<name>+<feature>.toml` files with a feature switched on ([Fully specified examples](./input.md#fully-specified-examples)). |
| `examples/*.toml` | 106 larger or more special inputs, listed below. |
| `examples/python/` | Methods built from `AoIntegrals` blocks ([Python bindings](../using/python.md#building-blocks)), and a check of periodic Hartree–Fock forces and stress. |

`examples/integrations/` (two scripts) is not indexed here, and the notebooks
in `examples/notebooks/` are listed in [Learn](../learn.md). To start on a method, copy its `minimal.toml`. Run a file
from the repository root:

```bash
cargo run --release --bin ferric -- examples/methods/rhf/minimal.toml
```

Run them all, or only the small ones, with a pass/fail summary:

```bash
make -C examples
make -C examples small     # methods/ and approximations/
make -C examples python    # the Python scripts; needs `import ferric`
```

`examples/Makefile` lists its options at the top. An example passes when ferric
exits without an error and, if `examples/expected.txt` has a row for it, prints
that number within the row's tolerance. Every file in `methods/` and
`approximations/` and every Python script has a row. The rows are ferric's own regression values; for
the error against other programs see
[Capabilities and validation](./validation.md).

`approximations/generated-fit/approximate` and `full/rimp2+accd` use a fitting
basis generated from the orbital basis. The published wheels cannot run them
yet, because their libint2 has only spherical auxiliary functions. ferric
refuses the two inputs there, and `make` reports them as skipped.

## What CI checks

Every pull request that touches more than documentation runs all inputs in
`methods/` and `approximations/` and all Python scripts, and compares each with
its row. The larger inputs run once a week, without a comparison.

These tests run in `crates/ferric-cli`:

- `all_shipped_examples_parse` loads every TOML file below `examples/` through
  the strict parser and checks that its `[molecule] xyz` file exists. It runs no
  calculation.
- `every_method_kind_has_its_small_examples` requires the folder of each
  `method.kind`, with the variants that kind supports.
- `every_small_example_has_an_expected_energy` requires a row of
  `examples/expected.txt` for each small input.
- `full_examples_together_write_every_key` fails when an input key appears in no
  file of `examples/full/`.
- `full_examples_anchor.rs` runs each file of `examples/full/` and the minimal
  input in its header, and requires identical run logs.

Four of the larger examples are also executed by integration tests in
`crates/ferric-cli/tests/`:

| Example | Test | What the test asserts |
|---|---|---|
| `water-rhf.toml` | `epistemic_warning.rs`, `verbose_trace.rs`, `qmmm_reports_the_pqr_as_its_geometry.rs` | The run completes and prints no `[warning]` grade line. |
| `water-tdhf-static-alpha.toml` | `epistemic_warning.rs` | The Smoke-grade warning goes to stderr and not to stdout. |
| `water-qmmm.toml` | `qmmm_reports_the_pqr_as_its_geometry.rs` | The embedded energy `-74.9653197421` appears in the output. |
| `water-rhf-md.toml` | `md_task.rs` | The run writes 21 trajectory frames and 21 CSV rows, and the conserved energy stays within 5e-5 Hartree of its start (measured 1.8e-5). |

Every other number in the "Reference in header" column below is copied
verbatim from that file's comment block, and CI does not re-check it. Where
the header cites a Rust test as the reference, that test is the check.

## Examples that need extra setup

- `water-mp2v.toml`, `water-scs-mp2-2terfc.toml`, `water-attmp2-terfc.toml`
  and any `rs-mp2-rpa` run with `attenuator = "terf"` need the terf interpolation tables
  ([how to get them](../using/installation.md#the-terf-and-terfc-tables)). Without them these runs stop with an error.
- `benzene-dfb3lyp-mpi.toml` is an ordinary input; its header gives the
  `--features mpi` build and the `mpirun` launch line.

## SCF and DFT

See [SCF and DFT](../methods/scf.md).

| File | System / basis | `kind` / `task` | Reference in header | Notes |
|---|---|---|---|---|
| `water-rhf.toml` | H2O / STO-3G | `rhf` / energy | — | `water-qmmm.toml`'s header gives this geometry's energy as −74.9631468000. The file is commented to demonstrate `screening`. |
| `water-rhf-cuest.toml` | H2O / cc-pVDZ | `rhf` / energy | — | `[gpu] backend = "cuest"`: SCF integrals on an NVIDIA GPU through cuEST. Needs a `--features cuest` build and an sm_80+ GPU. |
| `benzene-rhf.toml` | benzene / cc-pVDZ | `rhf` | — | Exact 4-index J/K. |
| `benzene-rhf-rijk.toml` | benzene / cc-pVDZ | `rhf` | — | RI-JK (`def2-universal-jkfit`). |
| `water-rhf-cosx.toml` | H2O / cc-pVDZ | `rhf` | "E(COSX) − E(direct) is reported in crates/ferric-scf/tests/cosx_scf.rs" | COSX exchange. |
| `water-rhf-symmetry.toml` | H2O / STO-3G | `rhf` + `[scf] symmetry` | — | Point-group-blocked RHF (C2v); `irrep_nelec` shown commented. |
| `h_uhf.toml` | H atom / STO-3G, doublet | `uhf` | — | |
| `h2_opt.toml` | stretched H2 / STO-3G | `rhf` / optimize | — | |
| `water-frequencies.toml` | H2O / STO-3G | `rhf` / frequencies | — | Finite-difference Hessian (`hessian = "fd"`). Check `Hessian asymmetry`. |
| `water-rhf-md.toml` | H2O / STO-3G | `rhf` / md | "stays within 1.8e-5 Hartree of its start" (the conserved column) | Twenty NVE velocity Verlet steps of 0.25 fs from 300 K Maxwell-Boltzmann velocities; writes `water-rhf-md.md.xyz` and `.md.csv`. See [Molecular dynamics](../using/md.md). Run by `crates/ferric-cli/tests/md_task.rs`. |
| `nh2-rohf-frequencies.toml` | NH2 doublet / cc-pVDZ | `rohf` / frequencies | `crates/ferric-scf/tests/validation_rohf_hessian.rs` | Analytic ROHF Hessian. |
| `benzene-dfb3lyp.toml` | benzene / def2-SVP | `ksdft` B3LYP | — | RI-JK is on automatically for `ksdft`. |
| `benzene-dfb3lyp-mpi.toml` | benzene / cc-pVDZ | `ksdft` B3LYP | — | Run under `mpirun` with the MPI build (see its header). |
| `water-wb97xv.toml` | H2O / cc-pVDZ | `ksdft` wB97X-V | — | |
| `water-wb97x-anchored-lr.toml` | H2O / 6-31G | `ksdft` wB97X | "2 exact (erf LinK)" builds, energy equal to `rsh_lr_exchange = "link"` within 1e-8 Ha | Long-range exchange by COSX anchored to exact LinK. Run by `crates/ferric-cli/tests/rsh_lr_cli.rs`. |
| `water-wb97x-sr-ace.toml` | H2O / 6-31G | `ksdft` wB97X | "compressed, refresh every 3 builds" with fewer exact erfc LinK builds than SCF iterations, energy equal to the exact short-range every iteration within 1e-8 Ha | Short-range exchange by adaptively compressed exchange between exact LinK builds. Run by `crates/ferric-cli/tests/rsh_sr_ace_cli.rs`. |
| `water-pbe-d3bj.toml` | H2O / cc-pVDZ | `ksdft` PBE + D3(BJ) | — | Prints E(KS-DFT) and E(D3BJ) separately. |
| `water-pbe-mbd.toml` | H2O / cc-pVDZ | `ksdft` PBE + MBD@rsSCS | — | Prints E(KS-DFT) and E(MBD@rsSCS) separately. |
| `water-pbe-pruned-grid.toml` | H2O / cc-pVDZ | `ksdft` PBE / energy | "removes ~23% of the grid points" (at 75×110) | Validated in `crates/ferric-dft/tests/grid_prune_live_scf.rs`. |
| `h2-lda-opt.toml` | H2 / STO-3G | `ksdft` LDA / optimize | — | |
| `water-qmmm.toml` | H2O + Na⁺ (PQR) / STO-3G | `rhf` + `[qmmm]` | "vacuum −74.9629466809, embedded −74.9653197421, i.e. −1.489 kcal/mol from the ion at 4 A. Verified against `ferric.run_rhf(point_charges=...)` to all 10 digits." | The vacuum number is at the PQR geometry, not the xyz. The embedded number is asserted by a test. |
| `water-qmmm-thole.toml` | H2O + 3 polarizable MM sites (PQR) / STO-3G | `rhf` + `[qmmm]` with `polarizabilities_angstrom3` | "E = -75.02570291 Ha, E_pol = -0.06596986 Ha" (the PySCF-based prototype, `testdata/reference/water_sto-3g_pe_three_sites.json`) | Thole-damped induced dipoles, `thole_a = 2.1304`. The CLI energy equals `run_qmmm` bit for bit (`test_cli_cdft_thole.py`). |
| `lih-cdft-charge.toml` | LiH / def2-SVP | `uhf` + `[cdft]` | — | Li population held at 2.2 electrons (`kind = "charge"`). The `cdft_uhf.rs` configuration. |
| `lih-plus-cdft-spin.toml` | LiH⁺ doublet / def2-SVP | `uhf` + `[cdft]` | — | N<sub>α</sub> − N<sub>β</sub> on Li held at 0.45 (`kind = "spin"`). |
| `henep-cdft.toml` | HeNe⁺ doublet / def2-SVP | `uhf` + `[cdft]` | "E = -130.4021906 Ha, lambda = -2.754 Ha per electron" | The state pinned by `cdft_outer_loop.rs`: h-core start, level shift 0.5, descent off, flat 99 × 302 Becke grid. |
| `water-pcm.toml` | H2O / STO-3G | `rhf` + `[pcm]` | — | IEF-PCM water (`solvent = "water"`, ε = 78.4). |
| `water-rhf-smeared-charge.toml` | H2O / STO-3G | `rhf` + `[external_potential]` | — | One Gaussian-smeared charge (`width`, Bohr) and one point charge. |
| `hbr-x2c-rhf.toml` | HBr / cc-pVDZ | `rhf` + `[scf] relativistic = "x2c1e"` | — | Spin-free X2C-1e core Hamiltonian; energy only, Ungraded. PySCF `sfx2c1e()` gives −2597.626993 Ha (testdata/reference/x2c_scf_sfx2c1e.json; the agreement is asserted in crates/ferric-scf/tests/x2c_scf.rs). |
| `o2-uhf-stability-descent.toml` | O2 triplet / STO-3G | `uhf` | "the descent follows the downhill eigenvector to the UHF minimum (-147.63530 Ha)" | `[scf] stability_descent = true`. |
| `water-cation-uhf-initial-mom.toml` | H2O+ doublet / STO-3G | `uhf` | — | `[scf] mom_reference = "initial"`: initial MOM holds the starting guess's occupied block. |
| `h2-cell-rhf.toml` | H2 / STO-3G, 4 Bohr cubic cell | `rhf` + `[cell]`, Gamma point | — | Periodic, dense J/K, `exxdiv = "ewald"`. |
| `h2-cell-kpts-rhf.toml` | H2 / STO-3G, 4 Bohr cubic cell | `rhf` + `[cell]`, 2×2×2 k-mesh | — | Periodic k-point RHF, dense J/K. |
| `h2-cell-kpts-ksdft.toml` | H2 / STO-3G, 4 Bohr cubic cell | `ksdft` + `[cell]`, 1×1×2 k-mesh | PBE0 | Periodic k-point closed-shell KS-DFT, dense J/K. |
| `h2-cell-kpts-rhf-stress.toml` | H2 / STO-3G, 4 Bohr cubic cell | `rhf` + `[cell]`, 1×1×2 shifted (`centring = "mp"`) k-mesh, `stress = true` | — | Analytic k-point stress (Hartree/Bohr³ and GPa, also in the run log's `run_end`), dense J/K. |
| `h2-cell-kpts-rhf-opt.toml` | stretched H2 / STO-3G, 4 Å cubic cell | `rhf` + `[cell]` 1×1×3 k-mesh / optimize | — | k-point atom relaxation at a fixed lattice, analytic k-point force, dense J/K. |
| `h2-cell-kpts-rks-opt.toml` | stretched H2 / STO-3G, 4 Å cubic cell | `ksdft` + `[cell]` 1×1×3 k-mesh / optimize | PBE0 | k-point atom relaxation at a fixed lattice, analytic k-point Kohn-Sham force (global hybrid), dense J/K. |
| `h-cell-kpts-uks.toml` | H atom doublet / STO-3G, 4 Bohr cubic cell | `uhf` + `[dft]` + `[cell]`, 1×1×2 k-mesh | PBE | Periodic k-point open-shell Kohn-Sham (UKS), dense J/K; `rohf` gives ROKS/ROHF at a mesh. |
| `h2-cell-rks-opt.toml` | stretched H2 / STO-3G, 4 Å cubic cell | `ksdft` PBE + `[cell]` / optimize | — | Gamma-point atom relaxation at a fixed lattice, analytic periodic force, dense J/K. |
| `he-cell-kpts-relax.toml` | He crystal, STO-3G, sheared cell | `ksdft` LDA + `[cell]` 2×2×2 k-mesh / optimize | LDA | Variable-cell relaxation at 20 GPa (`[optimize] cell = "full"`, `pressure`, `stress_thresh`): the lattice relaxes with the atoms along the analytic stress, one SCF per step, dense J/K, smooth XC grid taper. |

## MP2 family

See [The MP2 family](../methods/mp2.md).

| File | System / basis | `kind` | Reference in header | Notes |
|---|---|---|---|---|
| `water-rimp2.toml` | H2O / cc-pVDZ | `rimp2` | — | All-electron. |
| `water-rimp2-frozen-core.toml` | H2O / cc-pVDZ | `rimp2` | Expected log line: "`[ferric] frozen core: 1 orbital(s) frozen from [mp2] frozen_core = "auto"`" | |
| `water-rimp2-rijk.toml` | H2O / cc-pVDZ | `rimp2` | — | RI-JK reference SCF (`[scf] jk = "rijk"`, `jk_aux = "def2-universal-jkfit"`); the MP2 RI aux stays `cc-pvdz-ri`. |
| `water-rimp2-local.toml` | H2O / 6-31G | `rimp2` + `[local]` | — | Amplitude-threshold local MP2, `eps = 1e-4`. Sets `reference = true`, so it also computes the exact RI-MP2 and prints the local error against it (off by default). |
| `alkane8-rimp2-local-direct.toml` | octane / 6-31G | `rimp2` + `[local]` | — | Integral-direct local MP2 (`integral_direct = true`), every locality map at its default. |
| `water-drpa.toml` | H2O / 6-31G | `drpa` | — | Exact dRPA (no `[local]`). |
| `water-drpa-local.toml` | H2O / 6-31G | `drpa` + `[local]` | — | Amplitude-threshold dRPA, `eps = 1e-4`, `reference = true` (prints the error against the canonical plasmon dRPA). A comment shows the `eps_sweep` form. |
| `water-mp3.toml` | H2O / cc-pVDZ | `mp3` | — | |
| `oh-opmp3-pbe0.toml` | OH / cc-pVDZ | `opmp3` | — | SSD-OPMP3 on a ROKS/PBE0 reference at the paper's x_ss = 0.5; exact integrals. Smoke grade. |
| `butane-local-opmp3-pbe0.toml` | butane / 6-31G | `opmp3` + `[local]` | — | Amplitude-threshold local OP-MP3 on an RKS/PBE0 reference (RI integrals, `eps = 1e-5`). Sets `reference = true`, so it also runs the canonical OP-MP3 and prints the local error. |
| `water-oo-rimp2.toml` | H2O / cc-pVDZ | `oo-rimp2` | — | Proven (narrow) grade. |
| `water-attmp2.toml` | H2O / aug-cc-pVDZ | `att-rimp2` | — | ω = 0.420 Å⁻¹. |
| `water-attmp2-terfc.toml` | H2O / aug-cc-pVDZ | `att-rimp2` | — | `att_operator = "terfc"`, `att_r0` = 1.05 Å (the aug-cc-pVDZ table value, set explicitly). Needs the terf tables. |
| `alkane8-attmp2-terfc-local-direct.toml` | C8H18 / 6-31G | `att-rimp2` | `[local]` | Integral-direct amplitude-threshold LMP2 with a decoupled terfc seam (`att_omega`, r0·ω = 4). Needs the terf tables. |
| `water-scs-mp2.toml` | H2O / cc-pVDZ | `scs-mp2` | — | Grimme coefficients (defaults). |
| `water-scs-mp2-2terfc.toml` | H2O / cc-pVDZ | `scs-mp2-2terfc` | — | aTZ-fit r0 = 0.75/1.05 Å set explicitly (cc-pVDZ has no fit of its own). Needs the terf tables. |
| `water-laplace-rimp2.toml` | H2O / cc-pVDZ | `laplace-mp2` | — | |
| `water-omega-ri-mp2.toml` | H2O / cc-pVDZ | `rimp2` | — | omega-RI fit, `[ri] metric = "erfc"`, ω = 0.1 Bohr⁻¹ |
| `water-omega-ri-cdd-mp2.toml` | H2O / cc-pVDZ | `laplace-mp2` | — | omega-RI-CDD-MP2 with the paper's screens |
| `water-omega-ri-rpa.toml` | H2O / cc-pVDZ | `rpa` | — | omega-RI RPA, energy only |
| `water-laplace-sos-mp2.toml` | H2O / cc-pVDZ | `laplace-sos-mp2` | — | |
| `oh-laplace-sos-mp2.toml` | OH doublet / cc-pVDZ | `laplace-sos-mp2` | — | Open shell on a UHF reference. |
| `water-mp2v.toml` | H2O / aug-cc-pVDZ | `mp2-v` | — | The header warns that aDZ is outside the fitted basis. Needs the terf tables. |
| `water-rs-mp2-rpa.toml` | H2O / aug-cc-pVDZ | `rs-mp2-rpa` | — | Proven grade; prints a notice that the ω choice is unbenchmarked. |
| `water-rs-mp2-rpa-scan.toml` | H2O / aug-cc-pVDZ | `rs-mp2-rpa` | — | Three ω and both formulations in one job (`omega_scan`, `formulations`). |

## Coupled cluster and double hybrids

See [Coupled cluster](../methods/cc.md) and
[RPA and GW § double hybrids](../methods/rpa-gw.md).

| File | System / basis | `kind` | Reference in header | Notes |
|---|---|---|---|---|
| `water-ccsd.toml` | H2O / cc-pVDZ | `ccsd` | "PySCF CCSD run on the same density-fitted integrals gives E_corr = -0.2135061893 Ha" | All electrons, aux `cc-pvdz-ri`. |
| `water-linlccd.toml` | H2O / 6-31G | `linlccd` | — | Exact LinLCCD(hh). |
| `water-linlccd-local.toml` | H2O / 6-31G | `linlccd` + `[local]` | — | Amplitude-threshold LinLCCD(hh), `eps = 1e-4`. |
| `water-ccd.toml` | H2O / STO-3G | `ccd` | — | |
| `water-ccsd-t.toml` | H2O / STO-3G | `ccsd(t)` | — | Prints the CCSD correlation energy, the (T) correction and the total. |
| `water-eom-ccsd.toml` | H2O / cc-pVDZ | `eom-ccsd` | "PySCF EOMEESinglet run on the same density-fitted integrals gives the lowest root omega = 0.2999479405 Ha" | Five lowest singlets, all electrons, aux `cc-pvdz-ri`. |
| `water-wb97xlv.toml` | H2O / 6-31G | `wb97x-l-v` | — | λ = 0.6, ω = 0.1 Bohr⁻¹ (published values). Proven (narrow) grade. |
| `water-dsd-pbep86.toml` | H2O / cc-pVDZ | `dsd-pbep86` | — | Proven grade (Kozuch and Martin 2013, no dispersion); same notice as `water-b2plyp.toml`. |
| `nh2-b2plyp.toml` | NH2 doublet / cc-pVDZ | `b2plyp` | — | UKS reference with unrestricted RI-MP2 spin components (energy only). |
| `nh2-dsd-pbep86-d3bj.toml` | NH2 doublet / cc-pVDZ | `dsd-pbep86` + `[dft] dispersion = "d3bj"` | — | The DSD-PBEP86-D3(BJ) refit set on a UKS reference. |
| `water-b2plyp.toml` | H2O / cc-pVDZ | `b2plyp` | — | Proven grade; prints a notice that the default grid is outside the evidence. Aux `cc-pvdz-rifit` (an alias of `cc-pvdz-ri`). |

## Multireference

See [CAS-CI and CASSCF](../methods/ci.md).

| File | System / basis | `kind` | Reference in header | Notes |
|---|---|---|---|---|
| `water-casscf.toml` | H2O / 6-31G | `casscf` | "PySCF mcscf.CASSCF on ferric's AO integrals gives E = -76.0369690965 Ha" | CAS(4,4) above 3 core orbitals, canonical orbitals on return. |
| `o2-casscf-triplet.toml` | O2 / 6-31G | `casscf` | "PySCF mcscf.CASSCF on ferric's AO integrals gives E = -149.6367298537 Ha" | The triplet as the lowest M_s = 1 root of CAS(8,6), `n_elec_active = [5, 3]`, from the closed-shell RHF. |
| `n2-nevpt2.toml` | N2 / 6-31G | `nevpt2` | — | SC-NEVPT2 on a CAS(6,6) CASSCF reference; prints the eight class energies. |

## RPA, C6 and properties

See [RPA and GW](../methods/rpa-gw.md).

| File | System / basis | `kind` | Reference in header | Notes |
|---|---|---|---|---|
| `water-pdep-rpa.toml` | H2O / cc-pVDZ | `pdep-rpa` | — | Writes eigenpotential cube files. |
| `h2o-pdep-rpa-props.toml` | H2O / cc-pVDZ | `pdep-rpa` | — | NPZ export. |
| `benzene-pdep-rpa.toml` | benzene / def2-SVP | `pdep-rpa` | — | RI-JK SCF. |
| `benzene-pdep-rpa-export.toml` | benzene / cc-pVDZ | `pdep-rpa` | — | Exports cube files. |
| `water-c6-pdep.toml` | H2O / aug-cc-pVTZ | `pdep-rpa`, `c6_source = "pdep"` | "DOSD molecular reference (Meath/Toulouse): C6(H2O–H2O) = 45.3 a.u." | Compare the printed "molecular C6" line against it, not the sum of the NPZ `c6_iso` entries. Writes to `/tmp`. |
| `argon-c6-rpa-pbe.toml` | Ar / aug-cc-pVTZ | `pdep-rpa` @PBE | "C6(Ar-Ar) = 56.4 a.u. vs DOSD 64.3 (-12%); the full He/Ne/Ar sweep gives mean \|err\| 8.9% at RPA@PBE — vs 39% at RPA@HF" | Writes to `/tmp`. |
| `water-tdhf-static-alpha.toml` | H2O / cc-pVDZ | `tdhf-static-polarizability` @PBE | "alpha_iso = 5.20 a.u. … against the DOSD reference 9.64 a.u.: 46% LOW" | Sets `[gw] scissor = 0.36` Ha; at `scissor = 0` the run is refused (negative α diagonal). Static α only. Executed by a test (for the warning only). |

## GW and BSE

| File | System / basis | `kind` | Reference in header | Notes |
|---|---|---|---|---|
| `water-g0w0-pbe.toml` | H2O / cc-pVDZ | `gw` G0W0@PBE | "HOMO IP should match … PySCF gw_ac reference (11.1714 eV) to <0.1 eV" (`crates/ferric-gw/tests/g0w0_pbe_h2o.rs`) | |
| `oh-ugw.toml` | OH doublet / cc-pVDZ | `gw` U-G0W0@UHF | "alpha-HOMO IP in the ~13-14 eV window, bracketing experiment 13.02 eV" (`crates/ferric-gw/tests/oh_u_g0w0.rs`) | |
| `oh-ugw-rohf.toml` | OH doublet / cc-pVDZ | `gw` U-G0W0@ROHF | — | `[gw] reference = "rohf"`. |
| `water-bse-tda.toml` | H2O / cc-pVDZ | `bse-tda` | "Measured via this exact TOML (2026-12-24): 8.4574 eV", against a PySCF-integral cross-check of 8.46 eV and a sanity window of [5, 12] eV | |
| `water-augccpvdz-bse-tda.toml` | H2O / aug-cc-pVDZ | `bse-tda` | Literature: "aug-cc-pVDZ CCSDT Delta_Evert = 9.279 eV, f = 0.058; CBS TBE = 7.71+-0.02 eV, f = 0.052+-0.001" | No ferric number is recorded. |
| `h2co-bse-tda.toml` | H2CO / cc-pVDZ | `bse-tda` | — | Pilot run. The lowest state is dark (f ≈ 0). |
| `c2h4-bse-tda.toml` | C2H4 / cc-pVDZ | `bse-tda` | — | Pilot run. |
| `formaldehyde-bse-tda-augdz.toml` | H2CO (QUESTDB geometry) / aug-cc-pVDZ | `bse-tda` | Literature: "lowest singlet 1^1A2 (n->pi*, symmetry-forbidden) at 3.966 eV (QUESTDB TBE…)" | The template for the Thiel-set files below. |
| `acetaldehyde-bse-tda-augdz.toml`, `butadiene-bse-tda-augdz.toml`, `cyclopropene-bse-tda-augdz.toml`, `ethylene-bse-tda-augdz.toml`, `furan-bse-tda-augdz.toml`, `glyoxal-bse-tda-augdz.toml`, `pyrazine-bse-tda-augdz.toml`, `pyridine-bse-tda-augdz.toml`, `pyrimidine-bse-tda-augdz.toml` | QUESTDB Thiel-set molecules / aug-cc-pVDZ | `bse-tda` | — | Same setup as the formaldehyde file. The reference values are in `testdata/reference/thiel_set_subset.json`. |

## TDDFT

| File | System / basis | `kind` | Reference in header | Notes |
|---|---|---|---|---|
| `water-tda.toml` | H2O / cc-pVDZ | `tda` (CIS, 5 roots) | — | Default aux `cc-pvdz-rifit` (an alias of `cc-pvdz-ri`). |
| `water-tddft-pbe.toml` | H2O / cc-pVDZ | `tddft` @PBE (5 roots) | — | Includes the f_xc kernel. |
| `water-tddft-cam-b3lyp-triplet.toml` | H2O / 6-31G | `tddft` @CAM-B3LYP, `spin = "triplet"` (5 roots) | — | Range-separated exchange (erf-metric RI) and the triplet kernel. |
| `nh2-tddft-uks.toml` | NH2 / 6-31G | `tddft` @B3LYP on a UKS reference (6 roots) | — | Spin-conserving unrestricted response; prints the reference and per-root ⟨S²⟩. |
| `water-rt-tddft.toml` | H2O / STO-3G | `rt-tddft` @PBE0, delta kick | — | 100 au of real-time propagation; add `[rt] csv` and `spectrum_csv` to write the time series and the spectrum. |

See also [Capabilities and validation](./validation.md) for the grade of
each `kind` and its evidence, and [Input reference](./input.md) for every key.
