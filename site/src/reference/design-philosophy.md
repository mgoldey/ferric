# Design philosophy

This page says what each part of the ferric repository owns, why the lines
between the parts are where they are, and where a new piece belongs. It is for
someone who has cloned the repository and wants to change it. To run a
calculation, start with [Your first calculation](../using/quickstart.md).

## The ideas

**A method supplies shapes and producers; the machinery is shared.** A
correlated method says which orbitals and operators it needs and how one panel
of a tensor is computed. The tensor store, the contractions and the iterative
solvers are common code. An improvement to a shared piece then reaches every
method that uses it.

**Each kind of thing has one home.** Eigensolvers, linear solvers and DIIS are
in `ferric-solve`. Stored tensors, ladders and contractions are in
`ferric-tensors`. Integrals are in `ferric-integrals`, grids and functionals in
`ferric-dft`.

**Exact by default, approximate by name.** An energy uses exact four-centre
Coulomb and exchange, for Hartree–Fock, DFT and correlated references alike,
until the input names density fitting, COSX or another approximation. Geometry
optimization, frequencies and molecular dynamics fit J and K by default for
Kohn–Sham references, and optimization and frequencies do so for the MP2
family. RI methods, such as `rimp2`, carry their fitting in the name. When
several ways to compute a number are possible, the project prefers an exact one
to a bit-reproducible one, and a bit-reproducible one to a stochastic one.

**The machine does not choose the approximation.** Memory, system size, core
count and device do not change the approximation or the precision. Two
algorithms for the same quantity may replace each other when one does not fit.
The switch is printed and recorded.

**Memory is planned before it is allocated.** Large buffers are charged to one
pool first. Keeping a tensor in memory, streaming it from disk and recomputing
it are equal routes to the same numbers, to rounding. Panels are as wide as the budget
allows, because one large matrix product is faster than many small ones. Disk
traffic moves whole panels, and MPI ranks exchange coarse ones.

**Every setting acts, is refused, or warns.** An unknown key is an error. A key
that the chosen method cannot honour is an error or a warning.

**A result says how far to trust it.** Each energy comes with a
[certificate](./validation.md): a validation grade, the measured error of the
nearest reference test, the approximations and routes used, and warnings.

**A method arrives with its evidence.** That means a derivation in the
[book](https://matthew.thegoldeys.com/ferric/book/index.html), a sympy script that
checks it, and tests against an independent reference. Every quoted number
names its method, its basis and its reference.

**Python and the command line are front ends.** Both turn user input into the
same options and call the same Rust code, so an omitted setting means the same
thing in both. Shared Rust pieces get Python bindings, so that a new method can
be prototyped in Python on the real integrals and solvers first.

Some of these rules are not met everywhere.
[Boundaries not yet met](#boundaries-not-yet-met) lists the known cases.

## The repository

| Folder | What is in it |
|---|---|
| `crates/` | All the Rust code, and the Python package under `crates/ferric-python/python/` |
| `book/` | Derivations: one LaTeX-in-Markdown page per piece of theory, with numbered equations that the code cites |
| `site/` | This documentation |
| `docs/` | One page, on ferric and the packages built on it |
| `examples/` | Input files, notebooks and Python scripts; `examples/full/` holds one fully written-out input per method |
| `testdata/` | Reference values (JSON), molecules, planted errors for testing the tests, and the registry that ties methods to derivations |
| `scripts/` | CI checks, sympy proofs (`*_sympy.py`), generators of reference values (`gen_*.py`) |
| `benchmarks/` | Timing harness and comparisons with other codes |
| `terf-tables/` | The Python package that carries the interpolation tables of the terf and terfc operators |
| `prototypes/`, `reference/` | Python prototypes and literature notes; nothing here is shipped |
| `packaging/`, `plugins/` | conda-forge recipe; Avogadro plugin |

## The crates

An arrow points from a crate to one it is built on. No crate depends on one
drawn above it, except in tests: `ferric-dft` has `ferric-scf`, and `ferric-cc`
and `ferric-tddft` have `ferric-gw`, as dev-dependencies.

```text
front ends    ferric-python -----> ferric-cli       ferric (Rust facade)
                    |                  |                    |
                    +------------------+--------------------+
                                       v
on top of               ferric-gw          ferric-pbc
RPA                         |                   |
                            +---------+---------+
                                      v
correlated   ferric-rpa     ferric-cc     ferric-ci     ferric-tddft
methods           |             |             |               |
                  +-------------+-------------+---------------+
                                       v
MP2                     ferric-mp2              |
                            |                   |
                            v                   |
orbitals, files         ferric-mo          ferric-export
                            |                   |
                            +----------+--------+
                                       v
mean field                        ferric-scf
                                       |
             +-----------+-------------+-----------+--------------+
             v           v             v           v              v
models   ferric-dft  ferric-pcm    ferric-mm  ferric-cuest        |
             |           |             |           |              |
             +-----+-----+             v           |              |
                   |               ferric-md       |              |
                   v                   |           |              v
pieces   ferric-integrals              |           |        ferric-solve
                   |                   |           |              |
                   +-------------------|-----------|--------------+
                   v                   |           |
numerics     ferric-tensors            |           |
             ferric-quadrature         |           |
                   |                   |           |
                   v                   v           v
base     ferric-core
```

The diagram leaves out direct links that skip a level, and these small crates:
`ferric-d3`, which needs only `ferric-core`, and `ferric-xtb`, which needs no
other crate unless its `xtb` feature is on (then `ferric-core` and
`ferric-scf`); the front ends use both;
`ferric-build-info`, used by the front ends; `ferric-einsum-spec` and
`ferric-tensor-macro`, under `ferric-tensors`; and the test helpers in
`ferric-testkit`. `ferric-solve` does not use `ferric-quadrature`. Each
`Cargo.toml` has the full list, and `scripts/check_crate_layers.py` the order of
the layers.

### Base

| Crate | Owns | Must not contain | Why |
|---|---|---|---|
| `ferric-core` | Molecules, basis sets, errors, units, the memory budget and pool, threads and MPI, the certificate, the table of supported methods | Integrals, solvers, any method | Almost every crate depends on it, so it depends on none of them |
| `ferric-build-info` | Version, commit and build state | Anything else | Its build script reads git, and only what embeds it is rebuilt |
| `ferric-einsum-spec`, `ferric-tensor-macro` | The grammar of a contraction string, and the `einsum!` macro | Numerics | A Rust procedural macro needs its own crate; the grammar is shared with the run-time parser |
| `ferric-tensors` | Labelled tensors, contraction, ladders, the tensor store (memory, disk or recompute), tensors spread over MPI ranks | Knowledge of orbitals or methods | A store that knew its method could not be shared |

### Pieces

| Crate | Owns | Must not contain | Why |
|---|---|---|---|
| `ferric-solve` | Davidson, Casida, Lanczos, augmented Hessian, conjugate gradients, GMRES, DIIS | What the operator means | The caller passes the operator, preconditioner, start vectors and settings |
| `ferric-quadrature` | Gauss–Legendre, Chebyshev, minimax Laplace and elliptic frequency rules, Lebedev grids | Molecules' grids, integrands | Rules are pure tables and formulas |
| `ferric-integrals` | The libint2 interface, all two-electron operators, derivatives, screening bounds, three-index blocks, ECPs, orbitals on a grid | Densities, Fock matrices | All C++ calls stay behind one boundary, where exceptions are caught |

### Physics models without an SCF loop

| Crate | Owns | Must not contain | Why |
|---|---|---|---|
| `ferric-dft` | The libxc interface, molecular grids, density on the grid, V_xc and its derivatives, VV10 | The SCF loop | The same grid code serves SCF, gradients, TDDFT and periodic cells |
| `ferric-pcm` | Polarizable continuum: cavity, surface matrices, solver | The SCF loop | The solvent response is also used by TDDFT and BSE |
| `ferric-md` | Integrators and thermostats | A source of forces | Any code that returns forces can drive it |
| `ferric-mm` | Force-field energies and gradients | Parameter assignment, electrons | Parameters come from the user or OpenMM |
| `ferric-d3` | D3(BJ) dispersion | Electronic structure | It needs only the geometry |
| `ferric-cuest`, `ferric-xtb` | Optional interfaces to NVIDIA cuEST and to GFN-xTB | Anything the default build needs | A default build links neither library |

### Methods

| Crate | Owns | Must not contain | Why |
|---|---|---|---|
| `ferric-scf` | RHF, UHF, ROHF and Kohn–Sham; J and K builders; gradients and Hessians; geometry tasks; QM/MM; the meaning of omitted J/K settings | Correlation methods | Every molecular method starts from its result |
| `ferric-mo` | Orbital transforms, metric factors, dressed three-index factors, Boys localization, pair domains and pair natural orbitals | Energies | Every correlated method builds on them, and none should depend on another method for them |
| `ferric-mp2` | The MP2 family, MP3, double hybrids, local MP2 | Coupled cluster, RPA | Its amplitudes and local spaces also serve RPA, coupled cluster and the periodic code; see [below](#boundaries-not-yet-met) |
| `ferric-cc` | CCD, CCSD, (T), EOM-CCSD, ADC, linearized and local variants | RPA, GW | Methods beside each other stay independent |
| `ferric-ci` | CAS-CI, CASSCF, NEVPT2, selected CI | Coupled cluster, RPA | As above |
| `ferric-tddft` | TDA, TDDFT, transition properties | GW and BSE | As above |
| `ferric-rt` | Real-time propagation of the density under an external field | Linear-response solvers | It takes a Hamiltonian at a density and time, so another one can be propagated |
| `ferric-rpa` | RPA correlation, range-separated MP2+RPA, C6 coefficients and polarizabilities | Quasiparticle energies | GW builds on its screened interaction |
| `ferric-gw` | G0W0, evGW, COHSEX, BSE | RPA energies | As above |
| `ferric-pbc` | Periodic cells: lattice sums, SCF, MP2, RPA, forces, stress | Molecular drivers | Lattice sums need their own integrals and memory plans |
| `ferric-export` | Cube and NPZ files | Computation of new quantities | File formats change for their own reasons |

### Front ends and test support

| Crate | Owns | Must not contain | Why |
|---|---|---|---|
| `ferric-cli` | The input file, the method table, printing, exit codes | Defaults of a method, chemistry | Python users would not get them |
| `ferric-python` | Bindings, Python exceptions, adapters for ASE, QCSchema, RDKit and OpenMM | Defaults of a method, chemistry | Command-line users would not get them |
| `ferric` | Re-exports for Rust users | Code | A single dependency for a Rust program |
| `ferric-testkit` | Helpers shared by tests | Anything shipped | It is a development dependency only |

## One calculation, from input to certificate

Take `method.kind = "rimp2"` on the command line.

1. **Read.** `ferric_cli::try_run` parses the TOML file into a `Config`. Unknown
   keys stop the run here.
2. **Look up.** The table in `crates/ferric-cli/src/methods.rs` has one entry
   per method kind: its tasks, what it refuses, and the function that runs it.
   Impossible combinations stop here, before any integral. An input with a
   `[cell]` section leaves for the periodic driver.
3. **Prepare.** `PreparedSystem` in `ferric-scf` holds the molecule with its
   effective core potentials, the basis and the screening bounds. It is built
   once and then only borrowed.
4. **Budget.** The memory budget becomes one process-wide pool.
5. **Lower the options.** `ferric_scf::options` turns `[scf]` into solver
   settings. `ferric_scf::scf_jk::defaults` decides what an omitted J/K setting
   means.
6. **Check the correlation step.** A method that can already tell that its
   correlation step cannot fit stops the run before the SCF.
7. **Solve.** `ferric-scf` converges the reference. `ferric-mp2` checks that the
   reference belongs to this system, transforms the integrals and computes the
   energy.
8. **Certify.** The certificate is filled from the settings used, the routes
   taken and the validation tables, then printed and written to the run log.

From Python, `ferric.run_rimp2(mol, basis)` replaces steps 1 and
2 by keyword arguments. It opens a memory pool for the call, then follows steps
3 to 7 through the same Rust functions, with the Python lock released. The
result object carries the certificate as `.certificate()`.

## Where does my change go?

| Change | Goes in | Also needed |
|---|---|---|
| A functional libxc has | Nothing to write: the name is passed to libxc | A reference value in `testdata/reference/` and a row on the [validation page](./validation.md) |
| A functional libxc lacks | `ferric-dft`, like `srsh.rs` | A derivation, and the kernel if TDDFT or Hessians are to work |
| An integral or operator | `ferric-integrals`: the C++ shim or a Rust kernel, then `operator.rs` | A screening bound, a comparison with an independent evaluation, a Python binding |
| A solver | `ferric-solve` | A Python binding; methods pass an operator to it |
| A contraction or storage pattern | `ferric-tensors` | A test that memory, disk and recompute give equal bits; a Python binding |
| A correlated method | The method crate of its family; a new crate only for a new family | A Python prototype first, a derivation, a sympy script, registry and validation entries, an entry in `methods.rs`, a binding, an example |
| An option | The options type of the method crate, with its default there | A key in `ferric-cli`, a keyword in `ferric-python`, the [input reference](./input.md) |
| A test | `tests/` of the crate that owns the code; Python tests in `crates/ferric-python/tests/` | A stated tolerance and where it comes from |
| A reference value | `testdata/reference/`, with its generator in `scripts/gen_*.py` | The program, version, method and basis that produced it |
| A page for users | `site/src/`, and a line in `SUMMARY.md` | Input blocks that parse |
| A derivation | `book/src/` | A `*_sympy.py` script and an entry in `testdata/derivations/registry.json` |

[CONTRIBUTING.md](https://github.com/mgoldey/ferric/blob/main/CONTRIBUTING.md)
has the build and test commands.
[ARCHITECTURE.md](https://github.com/mgoldey/ferric/blob/main/ARCHITECTURE.md)
has the code conventions: options types, signatures, errors.

## Boundaries that a check enforces

| Boundary | Check |
|---|---|
| Test helpers do not ship | `scripts/check_testkit_dev_only.py` |
| The Python package does not import the packages built on it | `test_python_does_not_import_above.py` |
| Ordinary dependencies between crates do not form a circle | Cargo |
| A crate depends only on crates below it; an exception inside a layer is listed with its reason | `scripts/check_crate_layers.py` |
| A front end does not write a method's default as a number | `scripts/tests/test_front_end_defaults.py` |
| The CLI's method table and the core list of methods agree | A compile-time assertion in `methods.rs`, and `method_kinds_are_listed.rs` |
| Every accepted input key is documented, and no other | `input_reference_documents_exactly_the_accepted_keys` in `config_doc_tests.rs` |
| Input blocks in the documentation parse | `every_toml_block_in_the_docs_parses`, same file |
| Each SCF knob is offered or refused by every Python SCF entry point | `test_scf_entry_point_surface.py` |
| Python signatures and defaults do not change by accident | `test_api_snapshot.py` |
| The type stub lists every binding | `test_pyi_covers_every_binding.py` |
| New code does not read the core count or the free memory | `scripts/thread_count_ratchet.py`; known reads are listed with a reason |
| RHF, RI-MP2 and Laplace SOS-MP2 energies do not depend on the core count | `thread_count_determinism.rs`: equal bits with one BLAS thread, last-digit drift otherwise |
| Every method has a derivation and a proof, or is listed as `external`: its equations are in another program that ferric calls (today xTB) | `test_derivation_registry.py`; the list of gaps is empty |
| The certificate's grades match the validation page | A unit test in `ferric-core`, and `grades_match_cli_warnings.rs` |
| Functions do not gain long argument lists | Clippy and `scripts/too_many_arguments_ratchet.py` |

The Python tests named here are in `crates/ferric-python/tests/`.

## Boundaries not yet met

- **RPA, coupled cluster and the periodic code depend on `ferric-mp2`** for
  amplitudes, local spaces and energies. The orbital transforms, metric factors
  and pair domains they share are in `ferric-mo`.
- **`ferric-python` depends on `ferric-cli`** for more than the `ferric`
  command: the local-correlation settings, the frozen-core setting, reference
  files, resuming a geometry task and the scratch-directory checks.
- **`ferric-pbc` uses the tensor store in part.** The fitted tensor of a Gamma
  energy lives in memory, on disk or recomputed, like any other. Forces, stress,
  k-point meshes and the dense integrals keep theirs in memory, in the crate's
  own ledger, and refuse what does not fit.
- **No check covers whether a shared Rust piece has a Python binding.**
- **Orbital localizers exist more than once**: `ferric-mo` has one for
  molecules and `ferric-pbc` one for periodic cells.
- **Free memory can still move a last digit** in a few routes when no budget is
  set, because a sum runs in another order or stored integrals replace computed
  ones. Those runs print and record it. Setting `[memory] budget_gb` avoids it.
- **Several source files are longer than 3000 lines**, which makes their parts
  hard to find.
