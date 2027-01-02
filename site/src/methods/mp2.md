# The MP2 family

The largest method family here. Every variant is density-fitted (RI): each
needs an orbital basis and a matching RI auxiliary basis (`[mp2] auxbasis`, or
the `auxbasis` argument in Python). Formal cost is O(N⁵) for the RI-MP2
transformation. Grades per `method.kind` are on
[Capabilities and validation](../reference/validation.md). The `[mp2]` keys are in
[Input file](../reference/input.md#mp2). The working equations of every
variant on this page (spin factors, frozen core, operator and unit
conventions), with the code path behind each, are in
the MP2 chapter of the ferric book,
[`book/src/10-mp2/`](https://matthew.thegoldeys.com/ferric/book/10-mp2/index.html);
the identities it relies on are checked by
[`scripts/mp2_variant_identities.py`](https://github.com/mgoldey/ferric/blob/main/scripts/mp2_variant_identities.py).

## RI-MP2

**What it is.** Second-order Møller–Plesset theory on an RHF reference (UHF
for an open shell, below) with 3-centre/2-centre density fitting. Canonical (non-RI) MP2 is also implemented,
for cross-validation, not production.

**MP2-F12 (`[f12]`).** `kind = "rimp2"` with a `[f12]` section adds the
explicitly correlated correction: approximation 3C, fixed SP amplitudes, the
exact Slater geminal (libint2 `stg` and `stg_x_coulomb`, no Gaussian fit), the
coupling of the F12 pair functions to the conventional doubles, the CABS singles
correction, and the complementary basis of `ferric-mp2/src/f12.rs::build_cabs`. It is
closed shell and energy only, all-electron unless `[mp2] frozen_core` is set; the reference SCF is the four-centre
`jk = "exact"` and `[f12] cabs` names the auxiliary set, for example
`cc-pvdz-f12-optri` with the orbital basis `cc-pvdz-f12` (the `cc-pvtz-f12` and
`cc-pvqz-f12` sets and their OptRI sets are bundled too). The exponent `gamma` defaults to
the published value of the F12 orbital basis (0.9, 1.0, 1.1 for DZ, TZ, QZ), and
`df_aux` density-fits the geminal integrals (robust fit). The run prints the RI-MP2
energy, the `F12 corr` (doubles), the `CABS singles`, the `MP2-F12 corr` and
`Total (RI-MP2-F12)`. For water at the geometry of Psi4's `tests/mp2f12-1` the CABS
singles agree with Psi4 to 2e-10 Ha, and with `geminal = "stg-6g"` (Psi4's six-Gaussian
correlation factor) the doubles agree to 1e-10 Ha and every pair of its table to 1e-9; the default exact
Slater geminal is 4e-5 Ha (0.07 percent) from that. The MP2-F12/cc-pVDZ-F12 correlation energy (gamma 0.9,
the matching cc-pVDZ-F12-OptRI CABS, frozen core, without the CABS singles) lands 0 to 3.5 mEh above the cc-pVTZ/cc-pVQZ $X^{-3}$
extrapolation of the RI-MP2 correlation energy for H2O, NH3, HF, CH4 and N2, against 9 to 19 mEh for RI-MP2/cc-pVQZ.
The singles correct the Hartree-Fock basis error and are not part of the correlation energy, although the
`MP2-F12 corr` line includes them; they depend on the CABS (a RIFIT CABS moves the water singles by about 3 mEh).
No published MP2-F12 value was available to compare with. Water in cc-pVDZ-F12 costs 8.9 s of CPU with exact integrals and 1.7 s with
`df_aux = "cc-pvtz-rifit"` (RI-MP2/cc-pVQZ: 2.4 s); dimethyl ether 760 s against 36 s. The
STG-6G geminal has exact four-index integrals only (about 52 s for the water above). The certificate grade
is capped at Smoke, or at Proven (narrow) for the STG-6G geminal with exact integrals.
Derivation and proof: `book/src/10-mp2/12-mp2-f12.md#mp2-f12`. Measurements:
`reference/mp2-f12/`. Python: `run_rimp2(f12_cabs=, f12_gamma=, f12_df_aux=, f12_geminal=)`.

**Open shells.** `rimp2` and `oo-rimp2` accept an open-shell molecule
(`multiplicity > 1`) from the CLI for `task = "energy"`, and `rimp2` also for
`task = "optimize"`: they solve the same plain UHF that `kind = "uhf"` runs,
then take unrestricted RI-MP2 (UMP2, as PySCF `mp.MP2(uhf)`) or unrestricted
OO-RI-MP2. `[mp2] kappa` is refused on an open shell. From Python,
`run_rimp2` does the same (UHF + UMP2 when `multiplicity > 1`;
`result.reference` says which, and `kappa` raises), and `run_oo_rimp2` runs the
unrestricted OO-RI-MP2 (energy only: `with_gradient=True` raises).

**ROHF-MP2.** `[mp2] reference = "rohf"` (Python `run_rimp2(reference="rohf")`)
runs the open-shell `rimp2` energy on ROHF orbitals, which avoids the spin
contamination of UHF. Each spin's orbitals are semicanonicalized first. The
occupied-virtual Fock block of a spin does not vanish on ROHF orbitals, so the
second-order energy has a singles term, `Σ f_ia² / (ε_i − ε_a)`; it is printed
as `E(singles)` (`result.e_singles`) beside the doubles and is part of the
total. Derivation in
`book/src/10-mp2/02-unrestricted-ri-mp2.md#unrestricted-ri-mp2-singles`. The
route is energy only.

**Open-shell geometry optimization.** `kind = "rimp2"`, `task = "optimize"` on
an open-shell molecule, and Python `run_optimize(method="rimp2")` on one (or
with `reference="uhf"`), optimize on the UHF + U-RI-MP2 surface with an
analytic gradient: the per-spin Lagrangian of the closed-shell gradient, a
coupled UHF Z-vector and one RI-response channel per spin (derivation in
`book/src/15-correlated-gradients/07-u-rimp2-gradient.md#u-rimp2-gradient-energy-weights`). Frozen core applies to both spins. An
omitted `[scf] jk` gives the RI-JK reference on the matched JK-fit set, as
for the closed-shell optimization, and the fitted gradient checks its peak
memory first; `jk = "exact"` gives the four-centre reference. A ROHF
reference is refused (`reference="rohf"` in Python): its gradient needs the
ROHF Z-vector and the semicanonicalization response, which are not built.
`scs-mp2` runs the same way, on the same gradient with the same-spin and
opposite-spin products weighted by `c_ss` and `c_os`. `oo-rimp2` optimizes
closed shells only. The open-shell kinds have no analytic Hessian;
`task = "frequencies"` takes central differences of the gradient. The
gradient matches a finite difference of the U-RI-MP2 energy on OH, NH2 and O2
in 6-31G on both routes, and a closed-shell molecule written as a UHF gives
the restricted gradient (see the [anchors](../reference/validation.md#anchors));
PySCF has no density-fitted UMP2 gradient to compare against. Both unrestricted methods are validated on the CH3 doublet at
cc-pVDZ: U-RI-MP2 against ORCA `RI-MP2 NoRI`, U-OO-RI-MP2 against an
independent numpy OO-RI-MP2 (see the
[anchors](../reference/validation.md#anchors)).

**Open-shell attenuated, SCS and RS-MP2 + LR-RPA energies.** `att-rimp2`
(erfc and terfc), `scs-mp2`, `scs-mp2-2terfc` and `rs-mp2-rpa` take a UHF
reference when `multiplicity > 1`. So do Python
`run_attenuated_rimp2`, `run_terfc_rimp2`, `run_scs_mp2`,
`run_scs_mp2_2terfc` and `run_rs_mp2_rpa`; `result.reference` says which. The
opposite-spin component is the αβ block of U-RI-MP2 and the same-spin
component is the αα plus ββ blocks, under the kind's operator. `rs-mp2-rpa`
uses the spin-summed U-dRPA, and subtracts its second-order term
$E_{\alpha\beta} + \tfrac12(D_{\alpha\alpha} + D_{\beta\beta})$, not
$2E_{\alpha\beta}$ (derivations in `book/src/10-mp2/04-attenuated-mp2.md#attenuated-mp2` and
`book/src/26-rs-mp2-rpa/04-two-formulations.md#two-formulations`). The QQR-3
screened `att-rimp2` build is closed shell
only, and so is the Boys-screened χ₀ of `rs-mp2-rpa`. The values match PySCF
`DFUMP2` and `URPA` and a numpy route on OH, NH2 and O2 at cc-pVDZ
(`crates/ferric-rpa/tests/validation_u_attenuated_pyscf.rs`).

**Open-shell attenuated gradient.** `att-rimp2` with erfc has an analytic
gradient on a UHF reference: `task = "optimize"` and `"frequencies"` (central
differences of the gradient) at `multiplicity > 1`, and Python
`run_optimize(method="att-rimp2")` with `reference="uhf"` (the default for an
open shell). It is the U-RI-MP2 gradient with erfc in the correlation pieces
and Coulomb in the reference's terms (`book/src/15-correlated-gradients/07-u-rimp2-gradient.md#u-rimp2-gradient-attenuated-erfc-variant`).
Open-shell terfc (`att_operator = "terfc"`) and `scs-mp2-2terfc` have the same
analytic gradient on a UHF (`book/src/15-correlated-gradients/07-u-rimp2-gradient.md#u-rimp2-gradient-terfc-scs-mp2-2terfc`). The other
open-shell kinds above stay energy only.
The gradient matches finite differences of ferric's own energy on OH and NH2
and of PySCF's UHF + DF-UMP2 energy on an erfc fit (see the
[anchors](../reference/validation.md#anchors)).

`laplace-sos-mp2` and `run_laplace_sos_mp2` take a UHF reference when
`multiplicity > 1`, for the energy and in the `mo` formulation only.

`mp3` and `run_mp3` also take a UHF reference, energy only
([below](#orbital-optimized-mp2-and-mp3)). `laplace-mp2` and `run_laplace_mp2` are closed shell only. `mp2-v` switches to a UHF reference
when `multiplicity > 1` (energy only), and so does Python `run_mp2_v`; both warn
that its parameters were fitted on closed-shell dimers only.

**The reference SCF: exact, RI-JK or RIJCOSX.** The `auxbasis` above fits the
correlation step only. The reference SCF is a separate choice, `scf_jk` on
every MP2-family Python driver (`[scf] jk` in the CLI, task `energy`, and
`optimize` for `rimp2`, `scs-mp2` and `oo-rimp2`):
`"exact"` (four-centre J and K), `"rijk"` (RI-J + RI-K) or `"rijcosx"`
(RI-J + COSX K). The fitted modes use `jk_auxbasis` (`[scf] jk_aux`), a JK-fit
basis. It is never the MP2 `auxbasis`, because an MP2-fit set used for K costs
mHa.

With the setting omitted, every energy uses the exact reference, closed and
open shell, in the CLI and in Python. The optimizations and frequencies of
`rimp2`, `scs-mp2`, `oo-rimp2`, `att-rimp2` and `scs-mp2-2terfc` default to
`"rijk"`, unless the input sets a key only the four-centre route reads
(`k_builder`, `eri`, `screening`, `df_increments`, `df_guess = true`,
`df_guess_aux`). A `"rijk"` or `"rijcosx"` without a named set uses the JK-fit
set matched to the orbital basis, whether you wrote the mode out or it is the
default: `cc-pvtz-jkfit` for cc-pVDZ and cc-pVTZ, `cc-pvqz-jkfit` for cc-pVQZ,
`aug-cc-pvXz-jkfit` for aug-cc-pVXZ, `def2-universal-jkfit` for every other
basis. The run prints `Reference SCF J/K:` with the route, its aux set and why
it was chosen, and the certificate lists the fit as `scf ri-j` and `scf ri-k`
with the aux set (an optimization's `gradient` line names the RI-JK
reference). Every Python result echoes `scf_jk` and `jk_auxbasis`.

An energy and an optimization of the same input therefore differ by the
fitting error of the reference. Name `jk` in both to compare them.

**Memory of the fitted gradient.** The gradient on an RI-JK reference keeps
the reference's RI-J and RI-K tensors for the Z-vector and differentiates the
fitted two-electron energy of the full-rank relaxed density, whose exchange
intermediates are several times the RI-J tensor. Its peak is a multiple of
the four-centre route's at the same size (measured below). Before the
reference SCF it declares that peak from the shapes
(`ferric_mp2::gradient_memory`, model in
`book/src/15-correlated-gradients/02-rimp2-gradient.md#rimp2-gradient-fitted-peak-memory`) and
stops with the per-term breakdown when it exceeds `[memory] budget_gb`
(Python `memory_budget_gb`; unset, the auto-detected budget). Raise the
budget or set `jk = "exact"`.

On the matched set the fitted reference moves the RI-MP2 total energy by
less than the RI-MP2 fit error itself. Closed-shell n-alkanes against the
four-centre reference:

| System | Basis (functions) | JK aux | ΔE(HF) | ΔE(corr) | ΔE(total) | max \|Δg\| | RI-MP2 fit error |
|---|---|---|---|---|---|---|---|
| propane | cc-pVTZ (202), fc | def2-universal-jkfit | +29.8 | +70.0 | +99.8 | 37.5 | +90.8 |
| | | cc-pvtz-jkfit | +15.4 | +48.8 | +64.2 | 10.1 | |
| hexane | cc-pVDZ (154) | def2-universal-jkfit | +19.1 | +93.3 | +112 | 11.3 | |
| | | cc-pvtz-jkfit | +26.9 | +29.4 | +56.3 | 7.4 | |
| octane | cc-pVDZ (202) | def2-universal-jkfit | +31.7 | +123 | +155 | 11.1 | +280 (23.2) |
| | | cc-pvtz-jkfit | +39.1 | +39.1 | +78.2 | 7.6 | |
| dodecane | cc-pVDZ (298) | def2-universal-jkfit | +56.4 | +184 | +240 | 11.1 | |
| | | cc-pvtz-jkfit | +63.6 | +58.5 | +122 | 7.6 | |
| octane | cc-pVTZ (492), fc | def2-universal-jkfit | +104 | +171 | +275 | — | |
| | | cc-pvtz-jkfit | +62.6 | +127 | +189 | — | |

ΔE in µHa and max |Δg| in µHa/Bohr, f64 RI-J, fitted minus four-centre. The
RI-MP2 fit error is PySCF DF-MP2 minus conventional MP2 at the same orbitals
(energy, and in parentheses the largest gradient component); ferric's
four-centre RI-MP2 matches PySCF DF-MP2 to 6e-8 Ha on both systems. The
matched set halves the total shift relative to def2-universal-jkfit and stays
below the fit error; both shifts are positive, so they add: on propane/cc-pVTZ
the deviation from conventional MP2 grows from 91 to 155 µHa. Named
f32 RI-J storage (`ri_j_precision = "f32"`) moves the fitted octane energy by 2.7 µHa (cc-pVDZ)
and 3.9 µHa (cc-pVTZ), toward the four-centre value. On butane/cc-pVDZ
`jk = "rijk"` moves `rimp2`, `scs-mp2`, `att-rimp2`, `laplace-sos-mp2` and
`oo-rimp2` alike, by +30 to +32 µHa.

An unknown mode, `jk_auxbasis` with `"exact"`, or a `k_builder` the mode would
override is an error. A
`jk_auxbasis` whose name lacks "jkfit" draws a warning. `oo-rimp2` accepts
`"exact"` and `"rijk"`: orbital optimisation rebuilds J/K at every orbital step
on the reference's own route, so under `"rijk"` its HF energy, orbital steps
and analytic gradient all use the RI-JK fit; `"rijcosx"` is refused (COSX
exchange has no OO route). The unrestricted OO-RI-MP2 of an open-shell
molecule follows an RI-JK reference the same way, per spin. In the CLI a fitted
reference cannot be combined with `[scf] df_increments` (an exact-J/K scheme)
or an explicit `df_guess = true`, and it skips the default DF-guess
pre-stage. At aug-cc-pVTZ
the four-centre SCF is most of an MP2 single point, so name a fitted reference
for interaction-energy benchmarks. The fitting error is small and
largely cancels in a counterpoise-corrected interaction energy. Measured with
PySCF DF-MP2 (frozen core, `aug-cc-pvXz-ri` for MP2) on the S66 water dimer:

| Basis | JK aux | ΔE_total(dimer) | ΔIE (CP) |
|---|---|---|---|
| aug-cc-pVDZ | def2-universal-jkfit | +98 µHa | +0.0059 kcal/mol |
| aug-cc-pVDZ | aug-cc-pvdz-jkfit | +58 µHa | +0.0001 kcal/mol |
| aug-cc-pVTZ | def2-universal-jkfit | +69 µHa | +0.0043 kcal/mol |
| aug-cc-pVTZ | cc-pvtz-jkfit | +78 µHa | +0.0026 kcal/mol |
| aug-cc-pVTZ | aug-cc-pvtz-jkfit | +63 µHa | <0.00001 kcal/mol |

**Run it.** `method.kind = "rimp2"` (`examples/water-rimp2.toml`,
`examples/water-rimp2-frozen-core.toml`); Python `ferric.run_rimp2(mol, bs, aux)`.

**Accuracy.** Proven. RI-MP2 is size-extensive to 2e-12 Ha for a
well-separated dimer against twice the monomer
(`ferric-mp2/tests/rimp2_size_extensivity.rs`, which asserts 1e-7).

**Knobs.** `frozen_core` defaults to 0 (all electrons correlated). Several
published parameterizations below assume frozen core, so set it when you use
them. An omitted `auxbasis` is the RI set matched to the orbital basis; with
none bundled (STO-3G, the Pople and pcseg sets) or one that lacks
an element of the molecule, it is `cc-pvdz-ri` with a warning that names better
choices. The CLI and the Python drivers follow the same rule, and
`ferric.matched_ri_auxbasis("cc-pvtz")` returns the matched name.

### Making it faster

The reference SCF is usually the larger part of an RI-MP2 energy, so start
there. Each of these is a choice you name:

| Choice | CLI | Python `run_rimp2` | What changes |
|---|---|---|---|
| RI-JK reference | `[scf] jk = "rijk"` | `scf_jk="rijk"` | The SCF's J and K are fitted on the matched JK-fit set. |
| RIJCOSX reference | `[scf] jk = "rijcosx"` | `scf_jk="rijcosx"` | J is fitted and K built on a grid. For large basis sets where the RI-JK tensors do not fit in memory. |
| LinK reference | `[scf] k_builder = "link"` | `k_builder="link"` | Still exact; faster on long systems. |
| Frozen core | `[mp2] frozen_core = "auto"` | `frozen_core="auto"` | The core electrons are left out of the correlation. This is a different energy, not an approximation to the all-electron one: use it on every species you compare. |

n-decane / def2-SVP RI-MP2, 4 threads, one run each: 8.0 s with the exact
reference and 3.2 s with `jk = "rijk"`, a total energy 2.4e-4 Ha apart.

`jk_aux` (Python `jk_auxbasis`) names another JK-fit set. Use one reference for
every energy you subtract. [SCF: Making it faster](./scf.md#making-it-faster)
has the same choices for Hartree–Fock and DFT.

## Attenuated MP2

**What it is.** MP2 with the Coulomb operator in the correlation energy
replaced by a short-range one. Two forms are implemented:

- **erfc**: \\( \mathrm{erfc}(\omega r)/r \\), which is \\( 1/r \\) at short
  range and decays to zero beyond roughly \\( 1/\omega \\).
- **terfc**: a short-range operator that is Coulombic inside a cutoff radius
  \\( r_0 \\) and attenuated outside it, with a controlled curvature
  (Dutoi & Head-Gordon 2008). It needs interpolation tables:
  `pip install "ferric[terf]"`, or see
  [The terf and terfc tables](../using/installation.md#the-terf-and-terfc-tables).
  Without them the run errors rather than substituting another operator.

**Why.** MP2's error for non-covalent interactions has two parts that partly
cancel in small basis sets: basis-set superposition error, and an error in the
long-range part of the correlation energy. Attenuation removes the long-range
part, so attenuated MP2 has no long-range dispersion:
its asymptotic \\( C_6 \\) is zero. The method works in the basis and on the
systems it was fitted for; MP2-V (below) adds long-range dispersion back
through VV10.

**Parameterization.** The attenuation parameters are fitted, and each fit belongs to one basis. The aug-cc-pVTZ sets that ferric ships as
defaults were fitted on S66 without counterpoise and with frozen core
(the fits are recorded in `crates/ferric-mp2/src/parameter_fit.rs` and stated in `crates/ferric-mp2/src/scs.rs`):

| Variant | Parameters | Basis of the fit | Source |
|---|---|---|---|
| erfc | ω; ferric's default is 0.420 Å⁻¹, recorded in the code as the dissertation's erfc optimum | aug-cc-pVDZ in the 2012 paper | Goldey & Head-Gordon 2012 |
| terfc | one cutoff \\( r_0 \\) per basis set (table below); omitted `att_r0` / `r0` takes the tabulated value | S66-trained, no counterpoise, per basis | Goldey & Head-Gordon, Chem. Phys. Lett. 608, 249 (2014); dissertation Tables 6.2 and 6.4 |
| SCS-MP2(2terfc) | \\( r_0(1) \\) = 0.75 Å, \\( r_0(2) \\) = 1.05 Å, c<sub>OS</sub> = 1.27, c<sub>SS</sub> = 4.05 | aug-cc-pVTZ, no counterpoise, frozen core | Goldey & Head-Gordon 2014 |
| MP2-V | \\( r_0 \\) = 1.00 Å, b = 11.0, C = 0.0089, terfc | aug-cc-pVTZ, no counterpoise, frozen core | Goldey, Belzunces & Head-Gordon 2015 |

Running a fitted variant in another basis, with counterpoise, or with
`frozen_core = 0` (the default) is extrapolation outside the fit. The run goes
ahead and prints a warning that names the basis or the frozen core that differs:
in the CLI for every task, in Python as a `RuntimeWarning`. The warning is about
ferric's default parameters, so naming them yourself (`omega`, `att_r0`, or all
four of the 2terfc model) turns it off; MP2-V always warns. For erfc only the
basis is checked, because the 2012 paper does not state its core treatment.

**Default terfc \\( r_0 \\) by basis.** With `att_operator = "terfc"` and no
`att_r0` (Python `run_terfc_rimp2` without `r0`), the run uses the S66-optimal
\\( r_0 \\) of its basis set and prints one line naming the value and its
source. An explicit `att_r0` / `r0` always wins. A basis not in the table is
an error that asks for an explicit \\( r_0 \\); there is no fallback value.
Names resolve through the basis registry, so `6-31G(d)` and `6-31G*` hit the
same row. The table lives in `crates/ferric-mp2/src/terfc_r0.rs` (the calendar
sets of the paper are not bundled and have no row).

| Basis | \\( r_0 \\) (Å) | Basis | \\( r_0 \\) (Å) |
|---|---|---|---|
| cc-pVDZ | 1.55 | 6-31G* | 1.75 |
| aug-cc-pVDZ | 1.05 | 6-31+G* | 1.45 |
| cc-pVTZ | 1.50 | 6-31++G** | 1.35 |
| aug-cc-pVTZ | 1.35 | 6-311++G** | 1.35 |
| cc-pVQZ | 1.55 | def2-SVPD | 0.75 |
| aug-cc-pVQZ | 1.50 | def2-TZVPD | 1.30 |
| | | def2-TZVPPD | 1.35 |

SCS-MP2(2terfc) is a four-parameter model fitted in aug-cc-pVTZ only, so its
defaults (\\( r_0(1) \\) = 0.75 Å, \\( r_0(2) \\) = 1.05 Å, c<sub>OS</sub> = 1.27,
c<sub>SS</sub> = 4.05) apply to aug-cc-pVTZ alone. In any other basis
`scs-mp2-2terfc` / `run_scs_mp2_2terfc` is an error unless `r0_bonded` and
`r0_nonbonded` are set; c<sub>OS</sub> and c<sub>SS</sub> are also aTZ-fit values
and keep those defaults only with a printed note. The erfc \\( \\omega \\) and
MP2-V defaults are not basis-aware.

**Run it.**

| Variant | `method.kind` | Example | Python |
|---|---|---|---|
| erfc | `att-rimp2` | `examples/water-attmp2.toml` | `run_attenuated_rimp2(..., omega_ang=0.420)` (Å⁻¹) |
| terfc | `att-rimp2` with `[mp2] att_operator = "terfc"`, `att_r0` (Å) | `examples/water-attmp2-terfc.toml` | `run_terfc_rimp2(..., r0=...)` |
| SCS-MP2 (Grimme) | `scs-mp2` | `examples/water-scs-mp2.toml` | `run_scs_mp2(..., c_os=, c_ss=)` |
| SCS-MP2(2terfc) | `scs-mp2-2terfc` | `examples/water-scs-mp2-2terfc.toml` | `run_scs_mp2_2terfc(...)` |
| MP2-V | `mp2-v` | `examples/water-mp2v.toml` | `run_mp2_v(...)` |

ω is in Å⁻¹ in the CLI and Python and in Bohr⁻¹ in the Rust API. The SCS-MP2
defaults are Grimme's c<sub>OS</sub> = 1.2, c<sub>SS</sub> = 0.333.

**Gradients.** `att-rimp2` has an analytic gradient with both operators, so
`task = "optimize"` and `"frequencies"` work, as do Python
`run_optimize(method="att-rimp2")` and `run_frequencies(method="att-rimp2")`.
Both run on an RHF or a UHF reference. terfc is `[mp2] att_operator =
"terfc"` (Python `att_operator="terfc"` with `r0=` in Å).
`scs-mp2-2terfc` has an analytic gradient too, on an RHF or a UHF: the two
terfc terms share one Z-vector. Python takes `method="scs-mp2-2terfc"` with
`r0_bonded=`, `r0_nonbonded=` (Å), `c_os=` and `c_ss=`. The terf and terfc
derivative integrals come from the interpolation tables, so a terfc gradient
needs the tables too. `mp2-v` has no gradient. Derivations:
`book/src/15-correlated-gradients/02-rimp2-gradient.md#rimp2-gradient-attenuated-erfc-ri-mp2` (erfc), §9.5 (terfc), §9.6
(SCS-MP2(2terfc)), §15.1 (open-shell erfc), §15.2 (open-shell terfc and
SCS-MP2(2terfc)).

**Accuracy.** `att-rimp2`, `scs-mp2` and `scs-mp2-2terfc` are Proven (the erfc
energy is pinned against PySCF/libcint in
`testdata/reference/h2o_cc-pvdz_attenuated-rimp2-erfc0p420.json`). `mp2-v`'s
implementation is Proven (narrow): the damped VV10 half, the terfc-attenuated MP2
half and the erfc control each match an independent PySCF/numpy reference. Its
parameterization is unbenchmarked: there is no published MP2-V total energy to
compare with, only an aug-cc-pVTZ S66 subset run (n=5, H-bonded/mixed, S66x8 geometry, no CP-anchored reference), and ferric evaluates the VV10 term on the converged HF
density (the post-HF variant) on its own 50×50 grid rather than SG-1. Read the header of `examples/water-mp2v.toml` before quoting a number.

**Fitting metric.** Each attenuated energy fits its integrals in the metric
of the same operator, \\( (P|\hat w|Q) \\), so the fit is variational for
that operator. Robust (Dunlap) fitting is required only when the metric
operator differs from the integral operator.

**The range split is not additive.** MP2 is quadratic in the integrals, so
the erfc and erf energies at the same ω do not sum to the Coulomb MP2 energy;
the difference is the short-range × long-range cross term. RS-MP2 + LR-RPA
(below) is built on it.

## RS-MP2 + LR-RPA

**What it is.** Short-range MP2 plus long-range direct RPA: the attenuated-MP2
idea with the missing long-range correlation supplied by response rather than
by a fitted dispersion term. Two formulations:

- MP2 + LR rings, `lr-rings` (default): \\( E_{MP2}[\text{Coulomb}] + (E_{dRPA}[\text{erf}] - 2E_{OS}[\text{erf}]) \\), one dRPA call.
- MP2 + LR + mixed rings, `mixed-rings`: \\( E_{MP2}[\text{Coulomb}] + \Delta dRPA[\text{Coulomb}] - \Delta dRPA[\text{erfc}] \\), two dRPA calls; includes the mixed short/long-range ring diagrams.

The plain sum of the two parts, SR-MP2 + LR-dRPA (`split`), misses the second-order
terms that mix the two ranges. An `lr-rings` run prints it as a diagnostic, and
Python returns it as `result.e_corr_split`; it cannot be selected.
`result.formulation` is the name of the formulation. The earlier names `delta-lr`,
`coupled-rings` and `e_corr_naive` keep working.

**Run it.** `method.kind = "rs-mp2-rpa"` (`examples/water-rs-mp2-rpa.toml`,
`[mp2] formulation`); Python `run_rs_mp2_rpa(..., omega_ang=0.420, formulation="lr-rings")`.
`attenuator = "terf"` needs the [terf tables](../using/installation.md#the-terf-and-terfc-tables).

**Scanning ω.** `omega_scan` and `formulations` run several points in one job
(`examples/water-rs-mp2-rpa-scan.toml`): the SCF and the ω-independent
Coulomb stage (MP2 spin components, and for `mixed-rings` the Coulomb dRPA)
run once, and each ω adds only its erf and erfc intermediates, shared between
the two formulations. Each (ω, formulation) result equals a separate
single-ω run bit for bit, and peak memory does not grow with the number of
points. Python takes lists: `run_rs_mp2_rpa(..., omega_ang=[0.2, 0.42, 0.673],
formulation=["lr-rings", "mixed-rings"])` returns a list of results,
ω-major.

**Local second order.** `[local] scheme = "amplitude-threshold"` with `eps`
and `subtraction = "matched"` (Python `local_matched_eps=`) solves the MP2
energy and the subtracted long-range second-order term in localized orbitals,
on one set of kept elements. A dropped distant pair then loses only its
short-range and exchange energy, because its long-range energy is missing from
both terms and the dRPA has no such mask. With erf, `[rpa] trunc_thresh` still
truncates the response of the dRPA where it is set above its default 0. The cutoff
is smooth (`switch_ratio`), so an amplitude that leaves the kept set makes no step
in the energy. `eps = 0` with `trunc_thresh = 0` gives the energy of the run without `[local]`.
The localized virtual orbitals are chosen by a ranking at each geometry. Where two
candidates change places along a path, a run with `eps > 0` can still make a small
step; it shrinks with `eps` and is absent at `eps = 0`.
Closed shell only, erf or terf, `lr-rings` only. `mixed-rings`, `rings = "all"`,
scans and the keys `lr_aux_threshold`, `lr_local_fit` and `lr_propagator` are
refused. `frozen_core` works as without `[local]`. The error has no sign, and a finite `eps` is
ungraded on the certificate.

It is not a speed-up at small sizes. For linear alkanes (def2-SVP with
def2-svp-rifit, erf at 0.673 1/Angstrom, frozen core), CPU seconds after the SCF
and error against the run without `[local]`:

| Alkane | Exact | `eps = 1e-4` | `eps = 1e-5` |
|---|---|---|---|
| C10H22 | 14 s | 31 s, 2.7 mEh | 67 s, 0.08 mEh |
| C16H34 | 85 s | 105 s, 4.9 mEh | 226 s, 0.17 mEh |
| C24H50 | 425 s | 354 s, 7.9 mEh | 735 s, 0.28 mEh |

The error grows with the size of the molecule at a fixed `eps`.

The memory need at `eps > 0` depends on how many amplitudes are kept, so it is
checked once more when they are known. The pair integrals and the solver's
vectors go to scratch disk when the budget asks, with the same bits in the
result. A budget that does not hold the part that stays in memory
is refused before the solve. This refusal
is of `subtraction = "matched"` only: in-core local MP2 (`[local]` with
`rimp2`, `att-rimp2`, and the per-range subtraction here) warns when its solve
goes over the budget, and runs on with the same energy.

**Fewer fitting functions for the long range.** `[mp2] lr_aux_threshold = 1e-2`
(Python `lr_aux_threshold=1e-2`) computes the long-range dRPA and the
second-order term subtracted from it in part of the fitting set. The long-range
interaction is smooth, so it hardly acts on tight functions and on high angular
momenta. The Coulomb and short-range MP2 keep the full set. The key is off unless set.
It works with `formulation = "lr-rings"` (MP2 plus the long-range dRPA less its
second order), closed and open shell, erf and terf, and in scans.
`"mixed-rings"` and `[local]` refuse it.

Functions kept per atom, and the errors against the full set (24.7 functions per
atom), for dodecane, C₁₂H₂₆, in def2-SVP with def2-svp-rifit and a frozen core.
These are total energies of one molecule, without counterpoise correction:

| Split | `lr_aux_threshold` | Functions per atom | Error of the energy, µEh | Error of the long-range dRPA alone, µEh |
|---|---|---|---|---|
| erf, ω = 0.42 Å⁻¹ (default) | 1e-2 | 5.6 | −0.01 | +0.20 |
| erf, ω = 0.42 Å⁻¹ (default) | 1e-3 | 6.6 | −0.01 | +0.09 |
| terf, r0 = 1.6828 Å (default) | 1e-2 | 5.6 | +0.01 | −0.33 |
| terf, r0 = 1.6828 Å (default) | 1e-3 | 6.6 | +0.02 | −0.36 |
| erf, ω = 0.673 Å⁻¹ | 3e-2 | 5.6 | −9.96 | +85.45 |
| erf, ω = 0.673 Å⁻¹ | 1e-2 | 6.6 | −2.75 | +26.68 |
| erf, ω = 0.673 Å⁻¹ | 3e-3 | 12.5 | −0.02 | +0.30 |
| terf, r0 = 0.73 Å | 3e-2 | 10.9 | +7.11 | −43.09 |
| terf, r0 = 0.73 Å | 1e-2 | 14.7 | +0.47 | −1.01 |
| terf, r0 = 0.73 Å | 3e-3 | 16.8 | +0.24 | −1.11 |

The last column is the error of a number that has nothing to cancel it: the
printed long-range dRPA, and the split form (SR-MP2 plus long-range dRPA), which
the output prints as `E_corr (split)`. Use a smaller threshold if you read those.

For counterpoise-corrected interaction energies of S22 dimers in aug-cc-pVDZ with
aug-cc-pvdz-rifit the errors at 1e-2 are below. "Four small dimers" are ammonia,
water, methane and ethene, with 33 to 39 functions per atom in the full set, and
the errors are the largest of the four. The parallel-displaced benzene dimer has
47.5 functions per atom in the full set.

| Dimers | Split | Functions per atom | Error of the energy, kcal/mol | Error of the long-range dRPA alone, kcal/mol |
|---|---|---|---|---|
| four small dimers | the default erf or terf split | about 10 | below 0.00001 | 0.00002 |
| four small dimers | erf, ω = 0.673 Å⁻¹ | 13 to 15 | 0.00001 | 0.00004 |
| four small dimers | terf, r0 = 0.73 Å | 19 to 20 | 0.00002 | 0.00007 |
| benzene dimer | the default erf or terf split | 10.0 | below 0.00001 | 0.00001 |
| benzene dimer | erf, ω = 0.673 Å⁻¹ | 17.5 | below 0.00001 | below 0.00001 |
| benzene dimer | terf, r0 = 0.73 Å | 21.5 | 0.00001 | 0.00013 |

**A local fit and a local response for long chains.** Two more keys, `[mp2] lr_local_fit = [4.0, 7.0]`
and `[mp2] lr_propagator = [8.0, 10.0]` (Å; Python `lr_local_fit=(4.0, 7.0)` and `lr_propagator=(8.0, 10.0)`),
make the long-range dRPA local. Both are off unless named. They need `lr_aux_threshold`,
`formulation = "lr-rings"`, the erf split and a closed-shell reference; `terf`, `mixed-rings`, an open-shell
reference and `[local]` refuse them. `lr_propagator` needs `lr_local_fit`, and it refuses `[rpa] trunc_thresh`
above zero (the response does not truncate); `[rpa] n_quad`, `quadrature` and `u0` set its frequency grid.

`lr_local_fit` fits the occupied coefficients of the long range in the small set, each shell whole within
`inner` of the centre of a Boys-localized orbital and absent beyond `outer`. `lr_propagator` computes the
dRPA in imaginary time with the occupied propagator faded between its two numbers. The printout, the run log and the certificate carry both
windows, the number of times and the error of the time grid (the relative error of the exponential sum, each frequency scaled by
its weight in the energy).

Together they make the long-range part faster for straight chains beyond about 24 carbons. For a compact molecule of the same size they
have not been measured. Straight alkanes, def2-SVP with def2-svp-rifit, `lr_aux_threshold` 1e-2, erf
0.673 Å⁻¹, one frozen 1s orbital per carbon, 6 threads, 9 GB. The times are the fit and the long-range
dRPA, without the SCF and the MP2 half:

| Chain | With both keys, s | Without, s | Error of the long-range dRPA, µEh | Error of the part that enters the energy, µEh |
|---|---|---|---|---|
| C16 | 1.0 | 0.6 | +3.5 | −0.13 |
| C24 | 2.1 | 2.4 | +5.8 | −0.24 |
| C32 | 4.2 | 6.9 | +8.1 | −0.35 |
| C48 | 11.4 | 25.8 | +12.7 | −0.57 |

The part that enters the energy is the long-range dRPA minus its second-order term. The error grows
linearly with the length. From C32 to C48 the time grows as N^2.5 with the keys and N^3.3 without them.
The derivation is in the book page "The long-range rings in imaginary time".

So 1e-2 serves the default splits and the shorter ones above. The work of the
frequency loop falls with the square of the number of functions.

The two long-range terms are wrong in nearly the same way, so most of the error
cancels in the energy. The output, the run log and the certificate say how many
functions were kept; `result.long_range_ri` does in Python, and
`BasisSet.long_range_aux` returns the set. The set is chosen per element from
the fitting set, ω (or r0) and the threshold, never from the geometry. So the
energy does not depend on the orientation, and the set makes no step along a
path of geometries. Near-null combinations of functions fade out of the fit
smoothly, so they make none either.

The set does change with ω or r0. In a scan over them the energy jumps where a
shell enters. For dodecane as above at 1e-2, erf scans from 0.55 to 0.75 Å⁻¹ and
terf scans from 0.6 to 0.95 Å jump by 0.4 to 4 µEh in the energy, and by 2 to
38 µEh in the long-range dRPA alone. A smaller threshold makes the jumps smaller.
For derivatives in ω or r0 use the full set.

With terf the long range is fitted in the erf metric of the same ω. As the
threshold falls the energy then approaches that fit, not the Coulomb-minus-terfc
fit of a run without the key; the two differ by the incompleteness of the
fitting set. The derivation is in
`book/src/26-rs-mp2-rpa/09-small-set.md`.

**Accuracy.** Smoke. The ω→0 and ω→∞ limits reduce exactly to MP2 and to
MP2 plus the full-Coulomb dRPA less its second order; numbers at production ω are not established on new systems.

## Orbital-optimized MP2 and MP3

**OO-RI-MP2** (`oo-rimp2`, `examples/water-oo-rimp2.toml`, `run_oo_rimp2`):
orbitals optimized for the MP2 Lagrangian, with a level-shifted Newton step,
orbital DIIS, Cayley rotations and backtracking. Proven (narrow): the energy
matches an independent numpy OO-RI-MP2 to 7.5e-13 Ha (H2O, NH3, UHF CH3 at
cc-pVDZ), and the closed-shell analytic gradient matches a finite difference of
its own energy to 8e-9 Ha/Bohr. ORCA 6.1.1's OO-RI-MP2 stops 3.7e-8 to
7.0e-8 Ha above the same minimum, so it is only a loose cross-check. On an
RI-JK reference (`scf_jk = "rijk"`) the orbital steps, the HF energy and the
gradient all use the reference's fit: the gradient matches a finite
difference of the fitted energy to 1.2e-8 Ha/Bohr (H2O / STO-3G), and at the
end of a water optimization the analytic gradient matches the fitted
energy's finite difference to the stencil's h² error (3.1e-7 at h = 1e-3,
7.7e-8 at h = 5e-4) while missing the four-centre energy's by 2.0e-5.

A memory budget the orbital optimization does not fit is refused before the SCF,
for closed and open shells; the least one admitted runs, with the AO integrals
streamed and, in an open shell, the SCF's in-core ERI store replaced by direct J/K
where it is in the way (printed and recorded). Only a store named with
`[scf] eri = "incore"` stays, and can still end the run after the SCF.

**MP3** (`mp3`, `examples/water-mp3.toml`, `run_mp3`): spin-orbital
third-order Møller–Plesset through the `einsum!` framework. Proven.
An open-shell molecule (`multiplicity > 1`, energy only) runs the spin-blocked
RI U-MP3 (`ferric_mp2::u_mp3::u_mp3_on`, `examples/full/mp3-open-shell.toml`)
on a converged UHF reference, held against PySCF per spin channel in
`crates/ferric-mp2/tests/u_mp3.rs`; ROHF and Kohn-Sham orbitals are refused by
name, and the memory plan is checked before the SCF.

## OP-MP3

**OP-MP3, SOP-MP3 and SSD-OPMP3** (`opmp3`, `examples/oh-opmp3-pbe0.toml`,
`run_opmp3`): the orbital-partitioned Padé resummation of MP3 of Bystrom,
Berkelbach and Hait (arXiv:2609.25330). The second- and third-order pair
energies are collected into occupied-orbital matrices W⁽²⁾ and W⁽³⁾, split into
same-spin and opposite-spin channels, and resummed as
Tr W⁽²⁾(W⁽²⁾ − xW⁽³⁾)⁻¹W⁽²⁾. SSD-OPMP3 damps the same-spin third order by the
`x_ss` the paper prints for each reference (HF 0, PBE0 0.5, PBE 0.7, r²SCAN
0.6, …). The reference is RHF/ROHF or RKS/ROKS; the perturbation theory is
built on the HF Fock operator of its density, with semicanonical orbitals and
the non-Brillouin singles energy, and every total is E_HF[ρ] + E_NBS + E_c.
Exact integrals by default (`[opmp3] integrals = "ri"` with `auxbasis`
otherwise); energy only. Smoke: the resummation reproduces the paper's
per-reaction W4-17 errors from its own W matrices, and the reference path is
compared with the paper's Q-Chem values (see the
[validation page](../reference/validation.md)). Derivation:
`book/src/10-mp2/11-opmp3.md#opmp3`.

**Local OP-MP3** (`opmp3` with [`[local]`](../reference/input.md#local)
`scheme = "amplitude-threshold"`, `examples/butane-local-opmp3-pbe0.toml`,
`run_opmp3(local="amplitude-threshold", eps=...)`): both amplitude orders
are solved on one amplitude pattern, the local MP2 pattern of the same `eps`
(λ-Boys occupied orbitals, VV-HV virtuals, the Fock-propagated screen and the
smooth cutoff `switch_ratio`, all
built against the HF Fock of the reference density), so W⁽²⁾ and W⁽³⁾ come from
the same truncation and E⁽³⁾ obeys the 2n+1 identity on it. Closed shell,
RI integrals, energy only. With `eps = 0` it reproduces the canonical OP-MP3
to round-off for HF and PBE0 references (`crates/ferric-mp2/tests/local_opmp3.rs`).
The third-order residual is still built densely, so this is not a
reduced-cost method yet. Derivation:
`book/src/13-local-mp2/04-local-opmp3.md#local-opmp3`.

## Laplace formulations

**RI-Laplace MP2** (`laplace-mp2`, `examples/water-laplace-rimp2.toml`,
`run_laplace_mp2`): RI-MP2 with the energy denominator replaced by its Laplace
quadrature, in the MO basis. It costs what RI-MP2 costs and is the correctness
reference for the Laplace formulations.

**Laplace SOS-MP2** (`laplace-sos-mp2`, `examples/water-laplace-sos-mp2.toml`,
`run_laplace_sos_mp2`): opposite-spin-only MP2 (Jung et al. 2004,
c<sub>OS</sub> = 1.3 by default) with a minimax Laplace quadrature
(`n_quad` must be 3, 5 or 7; anything else is an error). There is
no c<sub>SS</sub>: dropping the same-spin term is what lets the denominator
factorize. With c<sub>OS</sub> = 1.0 it reproduces the opposite-spin component
of RI-MP2 to quadrature error, and it matches PySCF `DFMP2`'s opposite-spin
energy at the same aux basis (see the validation page).

An open shell (`examples/oh-laplace-sos-mp2.toml`) runs on UHF: each
quadrature point needs one auxiliary-basis matrix per spin, and E<sub>OS</sub>
is the αβ block of U-RI-MP2 to quadrature error. The quadrature covers the
denominators ε<sub>a</sub> + ε<sub>b</sub> − ε<sub>i</sub> − ε<sub>j</sub> with
one excitation of each spin. The `mo` formulation keeps the three-index
factors in memory when the budget allows, and otherwise on disk or recomputed.
In Rust a ROHF reference is accepted too: it runs on its semi-canonical
orbitals, and its singles energy, which `c_os` does not scale, is part of the
total (`SosMp2Result::e_singles`).
Derivation: `book/src/12-oo-laplace/03-laplace-mp2.md#laplace-mp2-open-shell`.

There are four formulations (`sos_formulation`); an open shell takes `mo` only:

- `mo` (default) and `ao` are both exact and agree to round-off; this is the graded method.
- `ao-sparse` restricts each Boys-localized orbital's pseudo-density to an AO
  domain of radius `domain_cutoff_bohr` (required, no default). Approximate.
- `local` keeps, for each Boys-localized orbital, the localized virtuals within
  `domain_cutoff_bohr` (required, no default). Approximate; see below.

**What is measured for `ao-sparse`:**

- Against the exact AO path on n-alkanes (cc-pVDZ, c<sub>OS</sub> = 1,
  `n_quad` = 7, 2026-07-28), chemical accuracy (absolute error below 1.6 mHa)
  needs a domain radius of 3, 3, 3, 4, 5 and 5 Bohr for C2, C4, C6, C8, C10
  and C12. The diameter grows fivefold over that
  series, so radius/diameter falls from 0.52 to 0.17.
- In the STO-3G tests, a 12 Bohr domain that is exact for butane (10.5 Bohr
  across) is also exact for octane (19.9 Bohr across), and a 4 Bohr domain on
  butane is already within 0.1%.
- A 71-atom drug molecule (danuglipron, 31.3 Bohr across, STO-3G) is within
  0.05% at 4 Bohr.

The test `sos_ao_sparse_truncation_radius_is_transferable_across_sizes` in
`crates/ferric-mp2/src/laplace.rs` pins the STO-3G butane/octane comparison:
at 12 Bohr butane is exact (relative error below 1e-9) and octane is
within 1e-6, and octane at 3 Bohr is worse than at 12 Bohr. The
4 Bohr butane figure and the danuglipron run (recorded in the test's doc
comment) are measurements, not assertions. The alkane sweep is kept in the project's working notes.

**How to read it (provisional):** the radius needed grows, but far more slowly
than the molecule. That points to a finite decay length rather than strict
saturation: no single radius is shown to suffice at every size.

**What is not claimed for `ao-sparse`:** any speedup. The domains discard
contributions, but every tensor and loop stays `naux·nbas²`, so the cutoff
changes the energy and not the cost. Measured on C20H42/6-31G at 8 Bohr: 44-47 s
for the SOS stage and 12.6 GB peak, against 5.4 s and 2.0 GB for `mo`.

**`local`** (`sos_formulation = "local"`, `domain_cutoff_bohr` required) is the
approximate variant whose radius sets the cost. Boys-localized occupied
orbitals are paired with VV-HV localized virtuals (the space the amplitude-
threshold local MP2 uses). Each occupied orbital keeps the virtuals whose
centroid lies within the radius. That sets the inner dimension of the dense
`naux × |T| × naux` Gram product per quadrature point (`|T|` instead of
`nocc·nvir`), and the memory, `naux·|T|`. The aux metric stays the global
Coulomb metric, so the cost is still cubic. A vacuous radius reproduces `mo`
to 1e-15 (`sos_local_infinite_cutoff_reproduces_mo`).

Measured on n-alkanes (6-31G / cc-pVDZ-RI, frozen core, `n_quad` = 7,
2026-11-08, one run per point):

| | C20 | C32 | C40 | C48 |
|---|---|---|---|---|
| `local` 8 Bohr, relative error | 9.9e-4 | 1.07e-3 | 1.09e-3 | 1.11e-3 |
| `local` 10 Bohr, relative error | 1.6e-4 | 1.7e-4 | 1.8e-4 | 1.8e-4 |
| `local` 8 Bohr, `|T|`/(`nocc·nvir`) | 0.28 | 0.18 | 0.15 | 0.12 |
| `local` 8 Bohr, SOS stage (s) / peak RSS (GB), 2026-11-21 | 5.2 / 1.1 | 15.9 / 1.0 | 27.4 / 1.5 | 43.3 / 2.1 |
| `mo`, SOS stage (s) / peak RSS (GB) | 5.4 / 2.0 | 88.9 / 5.9 | 71.6 / 11.0 | killed above 15 GB |

The relative error at a fixed radius stays flat with size, and the per-orbital
virtual domain is saturated (about 54 virtuals at 8 Bohr from C20 on). `|T|`
falls relative to `nocc·nvir` roughly as 1/N. The `local` timings
(2026-11-21) are the mean of two runs that agree to 1%, at 4 threads, with
the metric whitened by one Cholesky and a triangular solve; the SOS stage
grows as N^2.5 from C32 to C48 against the basis size (N^2.53 from C40 to
C48). The C20 entry and the `mo` row are single runs from 2026-11-08 (the
`mo` C32 run is slower than C40, so at least one of those runs is
disturbed). At C48 the `mo` path did not fit in 15 GB, while `local` peaked
at 2.1 GB (process peak, SCF included).

Two constructions were measured to FAIL and are not used. Keeping the virtual
side in AOs and cutting its index by distance overestimated |E_OS| by 8.6% to
0.6% at 6 to 10 Bohr (C12H26/6-31G). Cutting any orbital's AO expansion by
distance breaks occupied/virtual orthogonality, and the resulting charge
couples through the Coulomb tail. `local` therefore drops only whole
(occupied, virtual) pairs, and chooses the AO neighbourhood of the integrals by
Schwarz significance. STO-3G hid the failure.

## Exact and local MP2

`method.kind = "rimp2"` is the method; it is computed exactly unless a
[`[local]`](../reference/input.md#local) section asks for a local
approximation (see
[Exact and local correlation](./index.md#exact-and-local-correlation)).
The local approximation is closed shell and energy only.

**Amplitude-threshold local MP2** (`examples/water-rimp2-local.toml`;
`[local] scheme = "amplitude-threshold"`, `eps = 1e-4`; Python
`run_rimp2(..., local="amplitude-threshold", eps=1e-4)`): the
single-threshold local MP2 of Wang, Aldossary, Shi, Liu, Li & Head-Gordon
(2023), with localized virtuals and per-pair domain-local RI fits. `eps` has
no default: it is part of the model. `eps = 0` reproduces RI-MP2 exactly; a
finite `eps` carries a one-sided truncation error that grows faster than
linearly in `eps`.

The cutoff is smooth. Integrals from `eps` on are whole, those up to
`eps / switch_ratio` (default 2) are dropped, and in between the amplitude is
damped by a level shift that grows without limit towards the lower end, so an amplitude
leaves without a step in the energy as the atoms move. The energy stays an upper
bound of RI-MP2, and at the same `eps` its error is no larger than that of the sharp
mask: on n-butane / cc-pVDZ it recovers 99.9995%, 99.93% and 97.4% of the
correlation energy at `eps` = 1e-5, 1e-4 and 1e-3, where the sharp mask recovers
99.999%, 99.89% and 96.6%. `switch_ratio = 1` is the sharp mask of the paper; numbers in this section
that name no switch ratio were measured with it. On the integral-direct path
`virt_radius`, `ao_tail` and `schwarz_skip` are smooth cutoffs too, and `aux_radius` is
the start of a window in which the fitting functions fade, also at `switch_ratio = 1`.
Book sections 13.7 and 13.8 have the derivations.

The error need not reach zero as `eps` shrinks: the
retention test reads integrals only, and an amplitude driven by the Fock
coupling to kept ones but sitting on a zero integral is never kept. On
adamantane/6-31G the error stays at 2.4e-7 Ha at `eps = 1e-8` with 99.998% of
amplitudes kept. The Fock-propagated screen also keeps the amplitudes whose
one-step Fock-dressed integral exceeds `eps`, which removes this floor. It is on by
default in the CLI and Python, in core and integral-direct (`[local] fock_screen`,
default `true`; Python `fock_screen=`), and `false` keeps the plain integral mask.
Local dRPA, LinLCCD, OP-MP3 and the local runs of `rs-mp2-rpa` use it too.
The Rust library default of local MP2 (`AmplitudeLmp2Config::fock_screen = None`)
uses the plain mask. Measured on 6-31G n-alkanes C12–C32, naphthalene, adamantane and the
ACONF20 conformers, the screen lowers the truncation error at every `eps` tried on
both paths (by 34–49% at `1e-4`, by 62–99.6% at `1e-6` and below). Integral-direct it
costs 6–9% more wall time on C24 and C32 and 0.3–0.7 GB more peak memory; in core
6–10% on C24. At equal error it is cheaper than the plain mask in core (cost
ratio 0.74–0.98); integral-direct the ratio is 0.85–1.03, just above 1 on C24
and C32 at `eps = 1e-4`
(book chapter 13, "On by default in the CLI and Python" and "The in-core path").
Every printout and run-log record of a local run states `eps` and the
fraction of amplitudes kept.

The amplitude equations are solved by preconditioned conjugate gradients, and
the stop is set by an energy target, 1e-7 Ha by default. The energy is the
stationary Hylleraas form, so its solver error is second order in the residual.
Using that form with a loose stop comes from the method's authors: Wang et al.
(JCTC 19, 7577, 2023; Eq. 10 and Sec. 3.1) stop at an absolute `‖r‖ < 2.5·√eps`,
and the 2025 follow-up (ChemRxiv preprint of JCTC 21, 10910) at `5·√eps`. ferric
stops on a per-run bound instead, `3‖PJ‖²·relres²/λ_min` with
`λ_min ≥ 2(ε_LUMO − ε_HOMO)`. The solve runs to the relative residual that puts
the bound at a quarter of the target, never above 1e-4 and never below 1e-11.
The bound holds for the true residual, up to rounding, so it is then evaluated
on `‖J + At‖` from the energy's own matvec, not on the solver's recursive
residual; if it exceeds the target, the solve continues from where it stopped
to a tighter tolerance, never past 1e-11. With no positive orbital gap the bound
is undefined and the solve runs at 1e-11 from the start. Running out of
iterations before the tolerance being sought, first or tighter, stops the run
with an error; `cg_max_iter` and an explicit `cg_rtol` are fields of the Rust
`AmplitudeLmp2Config`, not CLI or Python options.

The target is `[local] cg_energy_target` (CLI, `rimp2` / `att-rimp2`),
`cg_energy_target=` (Python `run_rimp2`) or
`AmplitudeLmp2Config::cg_energy_target` (Rust, a `CgEnergyTarget`): an energy in
Hartree, or `"strict"` (`CgEnergyTarget::Strict`) for the rule ferric used
before. That rule is a relative residual of 1e-6, continued while the bound
exceeds 1e-10 Ha, and it reproduces those runs bit for bit; the certificate's
`cg_rtol_source` is `strict` under it and `energy-bound` under a
target. On C8–C16 n-alkanes / cc-pVDZ at ε = 1e-4 … 1e-5 the default takes 8–9
PCG iterations where `"strict"` takes 11–13, cuts the solve time by 1.3–1.4x,
and moves the correlation energy by at most 3.4e-9 Ha (the bound over-estimates
that by 7.0–7.5x), against an ε truncation error of 0.07–6.8 mEh. Use
`"strict"` to compare with canonical RI-MP2 at `eps = 0` below the 1e-8 Ha level.

The certificate (`result.local` in Python, `"local"` in the CLI JSON) records
`cg_rtol`, `cg_rtol_source`, `cg_tightened`, `cg_relres`, `cg_true_relres`,
`cg_energy_error_bound`, `cg_energy_error_target` and `cg_energy_target_met`, and
`solver_warnings` says if a converged solve did not meet the target, because the
target needs more than the 1e-11 floor or the true residual drifted from the
recursive one. The bound limits solver error
only, not the truncation error of `eps`.

The exact RI-MP2 reference that measures that error is opt-in. It is a
full canonical RI-MP2 and forms the global `(naux, nocc·nvir)` tensor, so a
run with it switched on is not reduced-cost. In the CLI, `[local] reference =
true` computes it and prints the local error against it; without it the
output reads
`E_corr(canonical RI)  = not computed (opt-in: set [local] reference = true)`
and the run log's `e_corr_canonical_ri` is null. In Python,
`compute_reference=True` computes it; by default
`result.local["e_corr_canonical_ri"]` is `None`.

**Integral-direct local MP2** (`[local] integral_direct = true`,
`examples/alkane8-rimp2-local-direct.toml`; Python `integral_direct=True`) is
the reduced-cost path. Its correlation assembly never forms the global
3-index tensor; only the opt-in reference does. Locality comes from an
integral-free pair gate (`gate_cal`, on by default at 40, `"off"` keeps every pair), per-occupied auxiliary-fit and virtual
domains (`aux_radius`, `virt_radius`), and truncation of each orbital's AO
support (`ao_tail`). Each occupied orbital has one local fit, and the integrals of a pair
are the robust ones of its two fits, whose error is a product of the two fit errors. With every map at its trivial setting it reproduces the
global 3-index path and canonical RI-MP2 (`tests/lmp2_direct.rs`).

**What is measured for the integral-direct local MP2** (n-alkanes C20,
C32 and C48, 6-31G with cc-pVDZ-RI, 2026-11-18, CLI `rimp2` and
`att-rimp2` with `[local] integral_direct = true`). The runs froze the
carbon cores (`frozen_core` = number of carbons) and calibrated the pair
gate (0.7 Coulomb, 0.02 erfc with ω = 1.0); every other map was at its
default (`virt_radius` 20, `ao_tail` 1e-4, Fock screen κ = 1, λ-Boys
λ = 10). The defaults are all-electron with a stricter pair gate (`gate_cal = 40`). Timings are the
correlation stage (assembly + solve) and exclude the canonical reference.
They also exclude the VV-HV virtual-space build (`t_spaces_s` in the JSON
log and the Python `local` dict), a dense O(N³) step whose cost the fitted
exponents below do not cover:

- Correlation-stage cost grows as about N<sup>1.45</sup> with Coulomb and
  N<sup>1.35</sup> with erfc at `eps = 1e-4`, and N<sup>1.61</sup> and
  N<sup>1.55</sup> at `eps = 1e-3`, fitted to the three sizes.
- The slope falls from C20→C32 to C32→C48 (Coulomb, `eps = 1e-4`: 1.56 then
  1.31), so the large-N exponent is not settled.
- The Fock screen and λ-Boys together cost 0–10% of the correlation stage
  at each size, with no trend in N. One repeat per point resolves the
  exponent to about ±0.1, and the exponents with and without them do not
  differ by more than that.

**How to read it (provisional):** sub-quadratic on this series, but the fit
has three points on one family of molecules in one basis. It is not shown
to be linear, and it is not measured on 3-D or diffuse systems.

**Schwarz triple cut (`schwarz_skip`, default `1e-5`)** applies to the Coulomb, erfc and
terfc kernels alike. By default it is a smooth cutoff: a shell triple is whole where its
bound is at least `schwarz_skip`, enters with a weight down to half of it, and is not
evaluated below that. The bound takes sums over the functions of the shells
(book section 13.7), so it has no kinks. With `switch_ratio = 1` a triple is skipped when
`sqrt(max (P|P)) * sqrt(max (ab|ab)) * w(ab) < schwarz_skip`, both factors from the run's own
operator, where `w(ab) = max(1, c_occ(a) c_vir(b) + c_occ(b) c_vir(a))` and `c_occ`, `c_vir`
are the largest orbital coefficients on each shell. The smooth bound is never below this one,
so what the sharp cut keeps is whole in the smooth one. In both, the weight bounds what a skipped triple
does to the transformed `(P|ia)`, not only its raw value; before 2026-11-25 the cut had no
weight, and in diffuse bases (aug-cc-pVDZ n-C12H26, virtual coefficients up to 119) it
put the energy 79 mHa below canonical RI-MP2. `schwarz_skip = 0` evaluates every triple. For terfc the factors come from the
table engine's own diagonals and carry a 1e-5 relative inflation for table error, and the
cut is only available inside the checked box: orbital shells up to g, r0 between 0.3 and
2.5 Å and r0·ω ≤ 8.9 (outside it the run errors and names `schwarz_skip = 0.0`). Measured
for terfc (n-alkanes, 6-31G with cc-pVDZ-RI, `eps = 5e-5`, default maps, plain Schwarz,
2026-10-11, a loaded machine so ratios only, order alternated, two repeats; measured with
the unweighted cut, which the weight can only make tighter, so these speedups are upper bounds
until re-measured):

| System | operator | wall vs `schwarz_skip = 0` at `1e-6` | at `1e-5` | energy change at `1e-5` |
|---|---|---|---|---|
| C12 | linked (r0 = 1.0 Å, r0·ω = 0.707) | 2.3–2.5× faster | 2.7× | 1.5e-7 relative |
| C12 | NCP (r0 = 0.991 Å, ω = 1.3663 Å⁻¹) | 2.4–2.5× | 2.6–2.9× | 3.6e-8 |
| C16 | linked | 3.3–3.5× | 3.5–3.8× | 1.7e-7 |
| C16 | NCP | 3.1–3.9× | 3.3–4.1× | 3.6e-8 |

At `1e-5` the cut skips 55% of the shell triples at C12 and 67% at C16 (51% and 63% at `1e-6`). The pair gate
(`gate_cal = 0.7`) leaves the C12 result unchanged. At `1e-6` the energy changes by
1e-10 (C12 linked) to 1.8e-9 (C16 NCP).

### The mask certificate

`[local] mask_certificate = true` (Python `mask_certificate=True`) computes
an error certificate for the amplitude mask after the in-core local solve.
The run prints it and logs it as `local.mask_certificate`:

| Field | Meaning |
|---|---|
| `lower_bound`, `upper_bound` | lower and upper bound on the mask error `E_P - E*` (Ha, both ≥ 0) |
| `error_estimate` | point estimate of the same error (not a bound) |
| `e_corr_interval_lo`, `e_corr_interval_hi` | the interval on `E*` they give |
| `e_corr_corrected` | `e_corr - error_estimate` |
| `n_kept`, `n_near`, `n_far` | kept amplitudes, and the dropped ones split at `tau = eps` |
| `t_s` | the certificate's own cost (s) |

If the certificate does not fit in memory after the solve, the run keeps its
energy and exits normally, with a warning on stderr. `local.mask_certificate`
is then `null` and `local.mask_certificate_not_computed` says what was needed
and what was free. A run whose budget is already too small for the certificate
before the SCF is refused, and the message says if `mask_certificate = false`
would fit.

**What it bounds.** `E*` is the energy of the unmasked solve on the same
integrals: on the in-core path, the canonical RI-MP2 correlation energy.
The upper bound also covers the PCG solver's error. The inequalities are
proven in exact arithmetic; the run evaluates them in double precision and
does not add a bound on that rounding, so do not read meaning into the last
digits or into a zero-width interval. The printed ends are rounded outward.
**It does not see the
RI fit error** against exact four-index integrals, and it is not available
on the integral-direct path (`integral_direct = true` is refused), whose
locality maps change the integrals themselves. The domain-fit options
(`fit_radius_bohr`, `aux_tail_frac`) are refused for the same reason.

Measured on butane and benzene, 6-31G with cc-pVDZ-RI, frozen core
(`crates/ferric-mp2/tests/lmp2_mask_certificate.rs`, 2026-11-19): on the
plain integral mask the estimate is 0.91–0.96 of the true error and the
upper bound 1.09–1.92 of it. With the Fock screen (the default) the
remaining error is smaller and less concentrated near the threshold, so the
estimate drops to 0.19–0.65 of the error and the upper bound rises to 4–8×.
The certificate costs about 0.1 s on these molecules. On octane and
naphthalene (ε = 1e-3 to 1e-7) every bound encloses the error, the upper
bound is 1.25–9.3× the error, and the certificate costs 0.45–1.5× the
masked solve. Those timings are from 2026-11-19 with the strict PCG stop
(`cg_energy_target = "strict"`); the default stop solves in fewer iterations,
so the certificate is a larger share of the run there. The derivation
and the full tables are in the theory book (§lmp2-mask-certificate).

### Local VV-HV build

Both local MP2 paths build the VV-HV localized virtuals the same way by
default (`[local] virtual_space = "dense"`): a dense O(N³) construction.
`virtual_space = "local"` (Python `virtual_space="local"`) selects an opt-in
threshold-sparse build of the same construction (`ferric_mp2::vvhv_local`).
Atom-group block-sparse products replace each dense global step:

- domain-local solves for the projected minimal functions;
- the occupied projector from the block-sparse density;
- a purified spectral projector for the valence space;
- Newton-Schulz Löwdin, and a heap-ordered pivoted Cholesky for the valence start;
- per-atom Fock blocks and screened Boys;
- a final re-projection and re-orthonormalization.

Thresholds (see [`[local]`](../reference/input.md#local)):

- `virtual_tau` (span-critical steps): default 1e-9;
- `virtual_tau_loose` (basis-choice steps): default 1e-6;
- `virtual_solve_radius`: default 30 Bohr;
- `virtual_boys_tau`: default 1e-8.

Every run prints one line that names the build, gives its thresholds and
sparsity counters (local build only), and states what share of the
correlation time went into building the localized spaces. The run log and
the Python `local` dict carry the same fields (`virtual_space`,
`virtual_space_log`, `virtual_space_local`).

**Exactness.** With every threshold at zero, one global projected-minimal
solve (no `virtual_solve_radius` cut) and the dense build's valence starting
basis, the local build reproduces the dense build. The dense valence start is
a library-only option; the CLI and Python always use the local start. Measured on
water, C4 and C8 (6-31G):

- the same hard virtuals;
- columns within 1e-12;
- energies within 1e-14 at `eps` 0 and 1e-4.

Each stage has a mutation test that breaks this. The local valence start
(purification) reaches the same Boys maximum, but its columns differ from
the dense build's by up to 7e-10, the imprint of Boys's convergence
tolerance. That changes energies by 1e-13.

<!-- pending: re-measure at virt_radius=20/ao_tail=1e-4 --> **Defaults (n-alkanes C8–C32, 6-31G/cc-pVDZ-RI, `eps` = 1e-4, production
maps).** The local build moves the energy by 4e-13 (C8), 3e-10 (C16),
1.6e-7 (C24) and 5.8e-8 (C32) Ha against the dense build. That is at most
1.6e-5 of the `eps` truncation error itself (2.5e-3 to 1.4e-2 Ha). The
construction check stays at 7e-10 or below.

`virtual_tau` = 1e-8 fails the 1e-8 construction check at C16 and C24
(1.3e-7 and 2.2e-7), which is why the default is 1e-9. Most of the C24/C32
shift comes from the 30 Bohr solve radius; with a global solve it is 4e-11
at C24.

<!-- pending: re-measure at virt_radius=20/ao_tail=1e-4 --> **What it costs, measured** (2026-11-06; integral-direct local MP2 on
n-alkanes, 6-31G/cc-pVDZ-RI, Coulomb, `eps` = 1e-3, production maps, carbon
cores frozen; benchmark `bench_scaling_decisive` with
`FERRIC_LMP2_VIRTUAL_SPACE`; release build, OPENBLAS_NUM_THREADS=1,
RAYON_NUM_THREADS=6; 3 repeats, median [range]; each repeat started only
with at most 1.5 busy cores on the box):

| C | build | t_spaces s | t_loc s | t_corr s | peak RSS GiB |
|---|---|---|---|---|---|
| 32 | dense | 0.35 [0.34–0.36] | 0.19 | 9.8 [9.6–10.5] | 3.2 |
| 32 | local | 0.74 [0.72–0.83] | 0.20 | 9.6 [9.6–10.0] | 3.2 |
| 48 | dense | 1.36 [1.34–1.36] | 0.71 | 15.9 [15.5–16.6] | 3.7 |
| 48 | local | 1.78 [1.73–1.81] | 0.71 | 16.2 [15.7–16.4] | 3.6 |
| 64 | dense | 3.13 [3.10–3.14] | 1.63 | 23.5 [23.4–23.6] | 4.2 |
| 64 | local | 2.89 [2.88–2.97] | 1.68 | 23.8 [23.2–24.4] | 4.3 |
| 96 | dense | 9.58 [9.53–9.74] | 5.16 | 44.5 [44.0–44.6] | 5.3 |
| 96 | local | 5.58 [5.57–5.62] | 4.95 | 40.1 [39.9–40.2] | 4.7 |

`t_spaces` is the VV-HV build and its check; `t_loc` (the occupied Boys
and the localized Fock blocks) does not change with the build. The two
builds' energies agree to within 4.1e-9 Ha. The local build multiplies its block
products over 6 rayon threads, while the dense build's BLAS calls run on
one thread here: compare the single-thread figures below before reading
these wall times as a per-core speed-up. With RAYON_NUM_THREADS=1 (one
run each), `t_spaces` is 3.36 s (dense) against 3.54 s (local) at C64, and
10.3 s against 6.5 s at C96.

Counters of the local build, C32 → C96:

- Newton-Schulz (9/10/2), purification (12-14) and Boys (9 sweeps)
  iteration counts are flat.
- Kept blocks per atom group are still rising (4.7k, 5.9k, 6.6k, 7.4k).
- The C_v block-row fill only starts to fall (mean 1.00, 0.99, 0.89, 0.69).

So these sizes are at the onset of sparsity, not past it. They support no
scaling order.

**Local MP2 without `integral_direct` makes no scaling claim.** Its assembly
is pair-local (no dense J is formed), but it still builds the global 3-index
tensor. Use it as the reference implementation and for small systems.

## Cite

RI-MP2 auxiliary sets: Weigend et al. 1998. SCS-MP2: Grimme 2003. SOS-MP2:
Jung et al. 2004. OO-MP2: Lochan & Head-Gordon 2007; Bozkaya et al. 2011.
Laplace MP2: Häser & Almlöf 1992. Attenuated MP2: Goldey & Head-Gordon 2012;
terfc: Dutoi & Head-Gordon 2008, Goldey, Dutoi & Head-Gordon 2013;
SCS-MP2(2terfc): Goldey & Head-Gordon 2014; MP2-V: Goldey, Belzunces &
Head-Gordon 2015. LMP2: Wang et al. 2023. Robust fitting: Dunlap 2000. Full
entries in [References](../reference/references.md).
