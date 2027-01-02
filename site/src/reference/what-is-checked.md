# How far can I trust a result?

Find your `method.kind` below. "Checked" means a committed test compares
ferric with an independent program, a published value or an exact result. The
check covers the implementation, on small test systems; a correct
implementation can still be the wrong method for your molecule.

## Grades

| Grade | Meaning |
|---|---|
| Proven | Agrees with an independent reference at a stated tolerance. |
| Proven (narrow) | The same, for a limited class of systems or kind of reference. |
| Smoke | Runs, and some pieces are checked. The headline number has no tight independent reference; do not quote it as a reference value. |
| Spike | Not yet compared with any reference code. No `method.kind` has this grade. |
| Stub | No validating test, or a placeholder. No `method.kind` has this grade. |
| not graded | No grade is recorded; treat the result as unproven. |

## Energies and properties, by `method.kind`

A grade is for the exact method on a molecule. Local, F12 and similar options
are graded separately. In the tables, DF means density-fitted integrals,
and numpy means a separate numpy script for the same equations.

### SCF and DFT

| `method.kind` | Grade | Compared with | Main limit |
|---|---|---|---|
| `rhf`, `uhf`, `rohf`, `ksdft` | Proven | PySCF | The SCF may converge to a saddle point; stability is not checked by default. |

### Correlated ground-state energies

| `method.kind` | Grade | Compared with | Main limit |
|---|---|---|---|
| `rimp2`, `mp3`, `scs-mp2` | Proven | PySCF, numpy | Finite `[local]` thresholds in `rimp2` are not validated. |
| `att-rimp2` | Proven | numpy on PySCF integrals | The grade is for the energy, not the gradient. |
| `laplace-mp2`, `laplace-sos-mp2` | Proven | numpy, PySCF | Open-shell `laplace-sos-mp2` is checked only against ferric. Its `ao-sparse` and `local` forms are not graded. |
| `b2plyp`, `dsd-pbep86` | Proven | PySCF | The tests use a coarser XC grid than the CLI default. |
| `ccsd` | Proven | PySCF, same DF integrals | Open shells and frozen natural orbitals are outside this grade's anchor. |
| `ccd`, `ccsd(t)` | Proven (narrow) | PySCF, same DF integrals | Tested on a few small molecules. |
| `cc2` | Proven (narrow) | Psi4 | Three molecules in one basis. |
| `oo-rimp2` | Proven (narrow) | numpy | The gradient is not covered with a frozen core. |
| `mp2-v`, `scs-mp2-2terfc` | Proven (narrow) | PySCF, numpy | Fitted parameters are barely benchmarked. |
| `casscf`, `nevpt2` | Proven | PySCF | One state only. `nevpt2` on a CAS-CI reference is not graded. |
| `opmp3` | Smoke | The method paper's data | No test compares a whole total energy with another code. |

### RPA and related

| `method.kind` | Grade | Compared with | Main limit |
|---|---|---|---|
| `rpa`, `pdep-rpa` | Proven | numpy, PySCF | Small molecules of light elements. |
| `rs-mp2-rpa` | Proven | PySCF | The choice of range-separation ω is not benchmarked. |
| `drpa`, `linlccd`, `rpax` | Proven (narrow) | numpy, exact limits | No other code implements `linlccd`. |
| `wb97x-l-v` | Proven (narrow) | PySCF, numpy, a published value | The CLI runs closed shells only. |

### Excited states and response

| `method.kind` | Grade | Compared with | Main limit |
|---|---|---|---|
| `tda`, `tddft` | Proven (narrow) | PySCF | Some untested functionals drop to Smoke. |
| `eom-ccsd`, `adc2` | Proven (narrow) | PySCF | Closed-shell singlets only. `adc2` gives no oscillator strengths; those of `eom-ccsd` are optional and tested on very small molecules. |
| `gw` | Proven (narrow) | PySCF, exact pole sums | Says nothing about agreement with experiment. |
| `bse-tda` | Smoke | numpy | Compared only with quasiparticle energies held equal. |
| `tdhf-static-polarizability` | Smoke | numpy, PySCF | Static only; the physics is not established. |
| `rt-tddft` | Smoke | A PySCF-based propagation | Only H2 and water in STO-3G. |

## Geometry optimization and frequencies

These have their own grades, which can be lower than the energy's.

| Task | Proven | Proven (narrow) |
|---|---|---|
| `optimize` | `rhf`, `uhf`, `rohf`, `ksdft`, `rimp2`, `rpa`, `pdep-rpa` | `scs-mp2`, `att-rimp2`, `scs-mp2-2terfc`, `oo-rimp2` |
| `frequencies` | `rhf`, `uhf`, `rohf`, `ksdft` | `rimp2`, `rpa`, `pdep-rpa` |

Open-shell `rimp2` optimization is narrower than its row: that gradient is
checked only against ferric's own energies, because PySCF has no matching one. Any task
and kind not in this table is not graded. SCF-level optimizations are compared
with PySCF: bond lengths agree to 2.6e-6 Bohr on the molecules tested.

## What has no grade

- Periodic (`[cell]`) runs. Many routes are compared with PySCF, but the
  certificate says not graded.
- QM/MM: `run_qmmm` and `run_optimize_qmmm` certificates are ungraded.
- Python functions with no `method.kind` of their own, such as `run_saddle`,
  `run_cdft`, `run_aimd` and `run_adc3`.
- Relativistic (X2C) runs, unconverged runs, and `[local]` runs at a finite
  threshold.

Solvent is different: an SCF run with IEF-PCM keeps the method's grade, and
its measured error is still the vacuum test's. The
[solvation rows](./validation.md#anchors) say what was compared.

## Known failures to watch for

- Do not use TDHF/RPAx for C6 coefficients. The recorded value is about 63%
  low, at a small basis that has not been re-tested.
- `tdhf-static-polarizability` for water at cc-pVDZ is 46% below experiment
  (DOSD). The result depends strongly on the basis and scissor shift.
- SCAN excitation energies are not grid-converged: the default grid is off by
  3.6e-3 eV.
- The COSX exchange builder is not always faster. On n-alkanes with def2-SVP it
  is 1.09 to 1.59 times slower than the LinK builder.

See [all known limits](./validation.md#known-limits-and-negatives).

## See the grade of your own run

The certificate records the grade, approximations and warnings of one run. The
CLI prints it as a `certificate` block. In Python, read `result.certificate`:

<!-- doctest -->
```python
import ferric

water = ferric.Molecule.from_xyz_string("""3
water
O   0.000000   0.000000   0.117790
H   0.000000   0.755453  -0.471161
H   0.000000  -0.755453  -0.471161
""", 0, 1)
result = ferric.run_rhf(water, ferric.BasisSet.bundled("sto-3g"))

cert = result.certificate
print(result.converged, cert["grade"])
print(cert["measured_error"]["value"], cert["measured_error"]["reference"])
```

<!-- doctest-output -->
```text
True proven
1.8e-12 PySCF 2.13.1
```

Python spells the grades `proven`, `proven_narrow`, `smoke` and `ungraded`.
`measured_error` is the test's agreement, not an error bar for your molecule.
Read `cert["warnings"]` too: it flags elements or basis sets the anchor test
did not run.

The full [Capabilities and validation](./validation.md) page has the evidence:
the [matrix](./validation.md#cli-methodkind-matrix), the
[tests and tolerances](./validation.md#anchors) and the
[certificate rules](./validation.md#certificates).
