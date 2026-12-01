# Periodic systems

ferric runs 3-D periodic Gaussian-basis calculations through the
`ferric-pbc` crate. Conventions follow PySCF `pyscf.pbc`: Ewald nuclear
repulsion with a neutralising background, the dropped-G = 0 Coulomb
convention, and the Madelung exchange correction (`exxdiv = "ewald"`).
Energies are Hartree per cell. The equations, with code and test
cross-references, are in the periodic chapter of the ferric book,
`book/src/24-periodic/`; the identities are
checked by `scripts/pbc_ewald_pairft_stress_sympy.py`.

## What runs

| | Gamma point | k-point mesh (`kmesh`) |
|---|---|---|
| SCF | RHF, UHF, ROHF | RHF, UHF, ROHF |
| Kohn-Sham | RKS, UKS, ROKS: LDA, GGA, global hybrids; range-separated (CAM) GGA hybrids; SCAN / r2SCAN / TPSS, the SCAN0 / TPSSh / M06-2X / r2SCAN0 hybrid meta-GGAs and the range-separated meta-GGA `HYB_MGGA_XC_LC_TMLYP` on the routes listed in [the input reference](../reference/input.md#cell) | RKS, UKS, ROKS with the same families (per-route functional limits in the input reference) |
| Correlation | MP2, dRPA on the RHF reference (open-shell UMP2 / URPA library-only) | MP2, dRPA on the RHF reference |
| Nuclear forces | analytic, every SCF route; CLI `task = "optimize"` (atoms move, lattice fixed) | analytic; CLI `task = "optimize"` |
| Stress | analytic, Python `with_stress=True` | analytic, Python `with_stress=True` and CLI `[cell] stress = true` |
| ECPs | yes | yes |

Meshes are Gamma-centred (`centring = "gamma"`) or shifted Monkhorst-Pack
(`"mp"`). The exchange divergence uses the Gamma Madelung constant, or for a
mesh that of the `diag(N)` supercell.

## Two-electron builders

- `jk = "dense"` (default): a dense pure-AFT `nao⁴` ERI tensor. It is a
  correctness oracle for toy cells, hard-capped by `max_eri_gb` (default
  0.5 GiB; range-separated hybrids need 40 `nao⁴` bytes).
- `jk = "rsgdf"`: range-separated Gaussian density fitting (PySCF RS-GDF
  conventions). Requires an auxiliary basis (`auxbasis`, e.g.
  `"cc-pvdz-ri"`) and is bounded by the unified memory budget
  (`[memory] budget_gb` / `memory_budget_gb`). Options: `gdf_omega` (the fit's
  Ewald split), `range_split` (forces and stress on every Gamma and k-point route for LDA, GGA, global-hybrid functionals and the pure meta-GGAs SCAN / r2SCAN / TPSS at any lambda; the Gamma stress of plain ROHF and of non-range-separated, non-meta-GGA ROKS is the routed 1×1×1 k-point stress on the SCF's own fit; a hybrid meta-GGA with a split is refused), `sr_column_rotation`.

The nuclear attraction is split at its own `omega` (default
`min(2.5 √π/Ω^{1/3}, ω_cap)`); any value gives the same energy up to
truncation.

## Entry points

**CLI.** Add a `[cell]` section (`lattice`, `unit`, optional `kmesh`,
`exxdiv`, `jk`, …) to an input file; `method.kind` is `rhf`, `uhf`, `rohf`,
`ksdft`, `rimp2` (periodic MP2) or `pdep-rpa` (periodic dRPA). Full key list:
[Input file, `[cell]`](../reference/input.md#cell). Examples:
`examples/h2-cell-rhf.toml`, `examples/h2-cell-kpts-rhf.toml`,
`examples/h2-cell-kpts-rhf-stress.toml`, `examples/h2-cell-rks-opt.toml`.

**Python.** Coordinates and lattice rows in Å, `omega`/`gdf_omega` in Å⁻¹:

- Gamma point: `run_rhf_gamma`, `run_uhf_gamma`, `run_rohf_gamma`,
  `run_rks_gamma`, `run_uks_gamma`, `run_roks_gamma`, `run_mp2_gamma`,
  `run_drpa_gamma`.
- k-point mesh: `run_rhf_kpts`, `run_uhf_kpts`, `run_rohf_kpts`,
  `run_rks_kpts`, `run_uks_kpts`, `run_roks_kpts`, `run_mp2_kpts`,
  `run_drpa_kpts`.
- `auto_gdf_omega` chooses an RS-GDF split.

SCF drivers take `with_gradient` / `with_stress`; results expose
`energy`, `e_nuc` (Ewald), `madelung`, `gradient()` (Hartree/Bohr per cell)
and `stress()` (`σ = (1/Ω) dE/dε`, Hartree/Bohr³, not symmetrised; pressure
`−tr σ/3`). Signatures and refusals are in `ferric.pyi`.

```python
import ferric
mol = ferric.Molecule.from_xyz("testdata/molecules/h2.xyz")
a = 4.0 * 0.529177210903  # 4 Bohr cube, in Angstrom
res = ferric.run_rhf_gamma(
    mol, [[a, 0, 0], [0, a, 0], [0, 0, a]],
    ferric.BasisSet.bundled("sto-3g"), exxdiv="ewald", with_stress=True,
)
print(res.energy, res.stress())
```

## Limits

- 3-D periodicity only; no slabs, wires or 2-D Coulomb truncation.
- Charged cells are an error.
- No lattice-vector relaxation: `task = "optimize"` moves atoms at a fixed
  lattice. `task = "frequencies"` is an error.
- The CLI `stress = true` runs at the Gamma point as well as with `kmesh`,
  through the same library gates as Python `with_stress=True` (at the
  Gamma point the plain ROHF and the non-range-separated, non-meta-GGA ROKS
  stress on RS-GDF J/K runs as the 1×1×1 k-point stress on the SCF's own fit,
  like the ROKS SCAN / r2SCAN / TPSS stress; the k-mesh stress runs).
- The dense AFT builder is toy-scale by construction (memory `8 nao⁴` bytes,
  G count growing as `Ω p_max^{3/2}`); production-size cells need
  `jk = "rsgdf"`.
- VV10 is refused on every periodic derivative path; per-functional and
  per-route support for forces and stress is listed in
  [the input reference](../reference/input.md#cell) and
  [Capabilities and validation](../reference/validation.md).
- Open-shell SCAN / r2SCAN / TPSS forces and stress (UKS and ROKS) run at a
  k-mesh on either `jk`. At the Gamma point the open-shell SCAN / r2SCAN / TPSS
  energy, forces and stress run on either `jk` (the 1×1×1 k-point derivative on
  the Gamma SCF, `gamma_mgga::gamma_{uks,roks}_mgga_*`; on `jk = "rsgdf"` the
  `_jk` entries rebuild the `k = 0` RS-GDF fit from the SCF's own aux basis and
  config and differentiate it as the J, and the Fock guard refuses an SCF whose
  J is not that fit); a range-split RS-GDF J is differentiated for the pure meta-GGAs too
  (finite-difference anchored, lambda 1 and 2); the closed-shell SCAN0 / TPSSh
  hybrids are differentiated on a split too (#731), any other hybrid meta-GGA
  and the range-separated LC-TMLYP with a split are refused by name (no anchor). The
  closed-shell Gamma SCAN / r2SCAN / TPSS force and stress run on either `jk`.
  The SCAN0 / TPSSh hybrid meta-GGAs have a force and stress on every spin
  (RKS, UKS, ROKS) and either `jk`, at a k-mesh and at the Gamma point (#731:
  finite-difference anchored, with the exchange-derivative and tau mutants; open
  shell the per-spin `a K[D_sigma]` exchange derivative of the global hybrid with
  the per-spin tau terms of the pure meta-GGA). With a `range_split` they are
  anchored closed shell only (open shell they are refused: no split anchor). The
  range-separated meta-GGA LC-TMLYP has a force and stress on either `jk`, closed
  and open shell, k-point and Gamma, except the open-shell Gamma route on RS-GDF
  (its open-shell Gamma energy is dense-AFT only). M06-2X and r2SCAN0 are
  closed-shell energies only (PySCF-pinned, #731: no derivative, no open-shell
  energy).
  The Gamma-point ROKS range-separated stress (HSE06 / CAM-B3LYP) runs on
  either `jk` (`gamma_rsh::gamma_roks_rsh_stress`, the 1×1×1 k-point ROKS
  stress on the SCF's own exchange), and so does the Gamma ROKS meta-GGA stress
  (`gamma_mgga::gamma_roks_mgga_stress_jk`); the plain Gamma ROHF and the
  LDA / GGA / global-hybrid ROKS stress on RS-GDF is the same route
  (`gamma_mgga::gamma_rohf_stress_jk` / `gamma_roks_stress_jk`; on the dense-AFT
  J the native Gamma entry runs). At a k-mesh every libxc range-separated GGA hybrid (wB97X
  included) has a force and stress; at the Gamma point only HSE06 and
  CAM-B3LYP do.
- Open-shell forces and stress refuse a non-stationary SCF state rather than
  return a number: ROHF/ROKS orbital gradient above 1e-5 Ha, UKS spin
  commutator above 1e-5 Ha (k-point), a stored Fock that differs from the
  rebuilt one by more than 1e-8 Ha, or SCF k-points that are not the mesh's.
  Converge the SCF tighter (`density_conv` 1e-10 is FD-grade). Derivation and
  the full list of tolerances: `book/src/24-periodic/07-forces.md#forces-refusal-gates`.
- Gamma-point local MP2 is library-only and its default pair gate keeps
  every pair below a volume onset.
