# Changelog

Notable changes to ferric, by release. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A release's section
is headed `## [<version>] - YYYY-MM-DD`, with the version exactly as in its
tag without the `v` (`0.1.0rc13` for `v0.1.0rc13`). That section becomes the
"Changes" part of the tag's GitHub release (`scripts/release_notes.py`). A tag
without a section is released with GitHub's list of merged pull requests.

A pull request that changes a result, a default, an input key or the Python API
adds an entry under Unreleased.

Releases up to 0.1.0rc12 predate this file; their GitHub release pages list
the files only.

## [Unreleased]

### Added

- `QmmmResult.scf_energy`: the embedded SCF energy without the force-field terms.
- Local CCD: amplitude-threshold closed-shell CCD (`ferric_cc::ccd_amplitude`,
  Python `run_ccd(local='amplitude-threshold', eps=...)`), in core and
  integral-direct. Not available from the command line. The hole-hole
  coefficients are held only where the ladder reads them, not as a dense
  `N_occ^4` array.
- Closed-shell linearized CCSD (LCCSD), also called CEPA(0), in the solver of
  closed-shell CCSD (`ferric_cc::ccsd_closed_shell::lccsd_closed_shell`, Python
  `run_lccsd`).
- Local linearized CCSD on an amplitude threshold (`ferric_cc::lccsd_amplitude`,
  Python `run_lccsd(local='amplitude-threshold', eps=...)`), in core and
  integral-direct. With `eps=0` every amplitude is kept.
  A single is kept on the domain of its orbital's diagonal pair, without a
  threshold of its own. Neither is available from the command line.
  `LocalPairs.singles_coupling` has its coupling of the singles and doubles.
- Python `run_drpa`, `run_linlccd` and `run_ccd` can take the integral-direct
  local route, with stage timings. The direct LinLCCD and CCD routes keep one
  fitted particle-particle factor for all the pairs with the same auxiliary
  domain. Both count it, and what building it holds, against the memory budget
  before building it. Local CCD, direct LinLCCD and `LocalPairs.ring_product`
  refuse a run that does not fit, and `run_drpa` no longer charges the direct
  route for the global RI factor it does not build. The certificates of direct local
  MP2, dRPA, LinLCCD and CCD runs record the maps, the virtual radius among
  them, and are `not graded` when a map truncates or screens. Integral-direct
  `run_drpa` refuses pair blocks the memory budget cannot hold, and the
  canonical reference of `compute_reference=True` is checked against the budget
  before it is built.
- The direct local routes are held to the memory budget more closely: direct
  LinLCCD refuses a run whose solve does not fit, the ladder workers stay within
  the run's budget, the integral blocks kept while the pair fits run are taken
  from the fitting scratch, and `run_drpa`'s `memory_budget_gb` bounds its pair
  blocks also inside a larger pool.
- The particle-particle factors of direct local CCD and direct local LinLCCD go
  to scratch disk when the memory budget does not hold them, with the same
  energy. `local["pp_factors"]` says where they were.
- `LocalPairs.ring_product` in Python, and `scripts/local_scaling.py` for
  time, memory and error sweeps over methods, localization schemes and `eps`.
- **EOM-CCSD oscillator strengths.** `[eom] properties = true` or `run_eom_ccsd(..., properties=True)` solves
  the CCSD Lambda equations and the left eigenvectors of the closed-shell singlet roots, and reports
  `oscillator_strengths` (length gauge), `transition_dipoles` (`<0|r|n>`), `transition_dipoles_left`
  (`<n|r|0>`), the left vectors and the unrelaxed CCSD ground-state dipole.
- **Real-time electron dynamics.** `method.kind = "rt-tddft"` with an `[rt]` section, `run_rt_tddft` and the
  `ferric-rt` crate propagate a closed-shell Hartree-Fock or Kohn-Sham (LDA, GGA, global hybrid) density in time
  under a delta kick, a continuous wave or a Gaussian pulse, with fixed nuclei and exact four-centre J and K. A
  kick run gives an absorption spectrum. `density_cubes` writes the density to cube files during the run, from
  a second thread. Grade Smoke. Meta-GGAs, range-separated and double hybrids, open
  shells and density fitting are refused.
- **One home for orbital localization, with five schemes** (`ferric_mo::localize`, Python
  `ferric.localize`): Foster-Boys, Pipek-Mezey (Mulliken or Löwdin), intrinsic bond orbitals,
  Edmiston-Ruedenberg and Cholesky. λ-Boys, the periodic Berghold localization and local MP2's screened
  virtual Boys use the same Jacobi sweep. Only Foster-Boys tests for a saddle point, and only when its sweeps
  stall and the Newton stage takes over; a result the sweeps converge on is not tested. IBO builds its
  intrinsic atomic orbitals from STO-3G, not MINAO.
- **The occupied localization of the local methods is a setting**: `[local] localization`
  (Python `localization=`) takes `boys` (the default, unchanged), `pipek-mezey`,
  `pipek-mezey-lowdin`, `ibo` or `cholesky` for local MP2, dRPA, LinLCCD and OP-MP3, and
  `ferric.LocalizedSpaces(c_occ=...)` takes your own orbitals. `lambda_boys` belongs to Boys.
  The errors at a finite `eps` were measured with the default only.
- Python also gains `ferric.jacobi_localize`, `ferric.intrinsic_atomic_orbitals` and
  `ferric.write_orbital_cubes`, and `ferric.viz` draws orbitals in Jupyter (`view_orbitals`,
  `show_orbitals`, `plot_orbital_slices`, `orbital_table`, `orbital_labels`). The notebook is
  `examples/notebooks/07_orbital_localization.ipynb`.
- **CC2 ground-state energies.** `method.kind = "cc2"` and `run_cc2`: closed-shell RI-CC2 at
  RI-MP2's cost per iteration, with the doubles never stored. The correlation energies of H2O, OH⁻ and N2 /
  cc-pVDZ match Psi4's exact-integral CC2 to 2.9e-6 Ha with def2-QZVPP-RIFIT.
- **ADC(2) from the command line.** `method.kind = "adc2"` with an `[adc2]` section (`n_roots`, `conv_tol`,
  `omega_tol`, `max_iter`, `max_newton`, `max_space`) runs what `run_adc2` runs. The method now has a
  grade, Proven (narrow).
- **RPA energies under their own names.** `run_rpa` (closed shell) and `run_u_rpa` (UHF or ROHF)
  compute the full-rank direct RPA energy, with no dielectric eigenmodes and no PDEP keywords, and return an
  `RpaResult`. `route=` is `"log-det"` (default, the frequency integral), `"laplace"` / `"laplace:N"` (an
  approximation: the energy denominator as a sum of 3, 5 or 7 exponentials) or `"plasmon"` (from the RPA excitation energies, for
  small molecules; refused before the SCF over the memory budget). `run_laplace_rpa` and `run_plasmon_rpa` are
  the last two by name. `run_optimize` and `run_frequencies` accept `method="rpa"`, and
  `method.kind = "rpa"` is the same on the command line: energies (closed and open shell, periodic), gradients and
  frequencies. `run_pdep_rpa`, `run_u_pdep_rpa` and `pdep-rpa` stay, for the eigenmodes, their truncation
  and their exports.
- **RPA in diagrams.** The RPA guide and the book draw and explain the ring diagrams: how to read them, the
  two second-order diagrams, the ring series and the screened interaction.
- **Full-range direct RPA in imaginary time.** `run_imaginary_time_rpa`, `run_rpa(route="imaginary-time")`
  and `[mp2] rpa_route = "imaginary-time"` for `method.kind = "drpa"`. Two windows, off unless named, make it
  local: `local_fit` (`rpa_local_fit`) and `propagator` (`rpa_propagator`), in Å. With 6–9 and 8–10 Å the
  energy of a C32 chain moves by 22 µHa (def2-SVP). Up to that size the local route takes about as long as the default;
  longer chains are not timed. Closed shell.
  `rpa_route` also gives the command line the `laplace` and `plasmon` routes.
- **`chi0_backend=` on `run_pdep_rpa` and `run_u_pdep_rpa`**: `"dense"` (default) or `"laplace[:N]"`. An
  energy-only run with the Laplace denominator no longer needs the static eigensolve, and the certificate
  lists the denominator as an approximation.
- **A notebook on what RPA correlation adds to Hartree-Fock.** `examples/notebooks/06_rpa_from_first_principles.ipynb`
  computes the dRPA energy of water in numpy and checks it against ferric, draws the charge patterns that
  respond most, shows why the screening is summed to all orders, and plots two argon atoms with and without
  the correlation.
- **A notebook that writes Hartree-Fock by hand.** `examples/notebooks/08_hartree_fock_by_hand.ipynb` builds
  the SCF loop of water in numpy from ferric's integrals, adds DIIS where plain iteration oscillates, and
  compares RHF with UHF as H2 is pulled apart.
- **A local fit and a local response for the long range of `rs-mp2-rpa`.** Two keys in `[mp2]`, both
  off unless named. Both are read by `method.kind = "rs-mp2-rpa"` with `formulation = "lr-rings"`, the erf
  long range, a closed-shell reference and `lr_aux_threshold` (the small fitting set); `mixed-rings`, terf,
  an open-shell reference and `[local]` refuse them.
  - `lr_local_fit = [inner, outer]` (Å; Python `lr_local_fit=(inner, outer)`) fits the occupied
    coefficients of the long range locally in the small set. Each shell is whole within `inner` of the
    centre of a Boys orbital and absent beyond `outer`, with a penalty between, so the energy has no step
    as atoms move. 4 to 7 is the measured choice. A window that holds every shell is the global fit to
    1e-9 Ha.
  - `lr_propagator = [inner, outer]` (Å; Python `lr_propagator=(inner, outer)`) makes the dRPA response
    local too and solve-free. The response function is a sum of positive ones in imaginary time (12 times
    or more, the error of the exponential sum printed), with the occupied propagator faded over the
    window; 8 to 10 is the measured choice. It needs `lr_local_fit` and is refused without it. The
    second-order term subtracted from the ring is that of the same response. The result has
    the number of times and their kernel error (the relative error of the exponential sum, each frequency
    scaled by its weight in the energy) in the printout, the certificate and the run log
    (`local_long_range`, with both windows), and the counted operations in `lr.local_response` of the
    Rust result.

  Together they make the long-range part faster for straight chains beyond about 24 carbons. Straight alkanes, def2-SVP, `lr_aux_threshold`
  1e-2, erf 0.673 Å⁻¹, 6 threads: the fit and the dRPA part together take 11.4 s at C48 against 25.8 s
  without the keys (2.3 times), the time grows as N^2.5 against N^3.3 from C32 to C48, and the
  energy part that enters, dRPA minus its second order, differs by 0.57 µEh. At C16 the
  uncut route is faster. Python pieces: `local_fit` and `dress_local_fit`. Book: "The long-range rings in
  imaginary time".

### Changed

- `run_qmmm` with `mm_topology=` returns the QM/MM total as `energy`: the
  embedded SCF energy plus the force-field terms, as `run_optimize_qmmm` already
  did, so `full_gradient()` is the derivative of `energy`. It used to leave the
  force-field terms out. Code that added `mm_energy["total"]` to `energy` must
  stop, or read `scf_energy`. Runs without `mm_topology` are unchanged.

- A command-line `rhf` run without `[[scf.ladder]]` tables uses `[scf] max_iter`
  (default 200) and `level_shift` on its first attempt, as `ksdft` already did.
  Both were ignored: the first attempt always had 60 iterations and no shift. A
  run that converged within 60 iterations without a shift set is unchanged.
  Rust: `default_ladder` and `default_ladder_from` change the same way.

- Drivers-only local LinLCCD, which is never refused for memory, prints and records when its pair solve goes
  over the memory budget.

- Local CCD under the smooth cutoff weights a virtual orbital in a pair domain by the union
  `1 - prod(1 - w)` of its amplitude weights, not by the largest of them, which put a kink in the energy.
  Energies with `switch_ratio > 1` and `eps > 0` change; a sharp mask and `eps = 0` give what they gave.

- The particle-particle ladder of the local amplitude methods (local CCD and local LinLCCD, in core and
  integral-direct) is applied from the fitted factors, `Y = B·T` then `R += Y·Bᵀ` in runs of 64 auxiliary
  functions, instead of forming `(ac|bd)` for each pair at every iteration. The approximation is the same and the
  energies agree to rounding. A worker holds less memory.

- **The Laplace χ₀ (`Chi0Backend::Laplace`) has no steps.** It changed abruptly to the exact denominator at high
  frequency and from one node table to the next, up to 1e-3 Ha with 3 points and 1e-6 Ha with 7. Both changes are
  now gradual, so energies with it move by up to that much.
- **Output names PDEP only when it is used.** A `pdep-rpa` energy that computes no dielectric eigenmodes (the
  default: no truncation, no export) prints `RPA/<basis>`, not `PDEP-RPA/<basis>`, has no `Eigenpotentials kept` line,
  and its certificate says `rpa`. The energy is unchanged, and the run log keeps the kind of the input.
- **Python 3.11 is the oldest supported version.** The wheels are tagged `cp311-abi3` and install on CPython
  3.11 to 3.13; pip keeps 0.1.0rc16 on Python 3.10. The bindings are built with `pyo3` 0.29, which has the
  fixes for two security advisories. A `TypeError` for a wrong argument now names the argument in a note under
  the message instead of inside it.
- **The local fit of `integral_direct` has no step at `aux_radius`.** An auxiliary
  function that crossed the radius took its part of the integrals along at once
  (up to 6e-6 Ha in n-hexane at the default 10 Bohr). Now each occupied orbital has one fit, in which a
  penalty on the functions grows from `aux_radius` to 1.3 times it until they are gone, and
  the integrals of a pair are the robust ones of its two fits, whose error is
  a product of the two fit errors. Energies of `integral_direct` change by a part of
  the error of the local fit. The window stays open at `switch_ratio = 1`. The
  results `n_pair_groups`, `n_distinct_occ_per_group`, `n_trsm`, `n_w_reused`,
  `n_groups_by_pair`, `own_w_bytes` and the `group_*` ones are gone with the fits per group of pairs; new ones are
  `n_fit_solves`, `fit_bytes`, `fits_kept`, `n_pairs_here`, `n_pair_waves`, `pair_products_at_once`,
  `pair_scratch_bytes_max` and `pair_fit_s`. Book section 13.8 has the derivation.
  Not changed: the full virtual ladder of the integral-direct LinLCCD (Rust only) still
  cuts sharply at `aux_radius`, with a step of 2.7e-8 Ha in n-hexane (6-31G, `eps = 1e-3`,
  one carbon crossing), and so do the optional in-core local fits.
- **`integral_direct` local MP2 leaves out distant pairs by default.** The pair gate
  `[local] gate_cal`, and Python `run_rimp2(gate_cal=)`, is 40 where it was off. `"off"` keeps
  every pair, as before. On 6 threads (6-31G, cc-pvdz-ri, `eps = 1e-4`, frozen core) C32H66 takes 11.6 s after
  the SCF in place of 14.8 s, with the energy 1.5e-9 Ha higher; C48H98 takes 25.7 s. A pair of the kinds
  measured costs at most about 1e-7 Ha at `eps = 1e-4`; this is no bound (book section 13.1). The
  certificate warns below 40 and no longer for every gated run. In-core local MP2,
  local dRPA, local LinLCCD and `rs-mp2-rpa` keep their defaults.
- **`integral_direct` local MP2 makes only the integrals of its occupied gate that matter.**
  The norms of the rows and columns of each pair's integrals are estimated from a
  product with fixed random numbers, and those below a tenth of the end of the cutoff
  are not made. The estimate is no bound. The chance to miss a row that costs 1e-7 Ha is about
  1e-12 in a pair that is made, up to 1e-8 with a whole
  pair of up to 64 equal columns, and 7e-8 for a diagonal element that is the whole of its row and column, whose
  two estimates are missed together (book section 13.9). The energy changes by up to 1.1e-9 Ha in C8, C16 and C24
  alkanes (6-31G, cc-pvdz-ri, `eps = 1e-4`, frozen core). The gate of C24 takes 3.7 s
  instead of 17.6 s on 2 threads. `[local] exact_gate = true`, or Python
  `run_rimp2(exact_gate=True)`, makes every integral as before. In-core local MP2, local
  dRPA and local LinLCCD are unchanged. The gate stores only the pairs that have integrals
  on a block, and the shells of one atom share their second half-transform. With `gate_cal = 5.6` on 6
  threads, C48H98 takes 20 s after the SCF. Before the last two changes it took 30 s. New in Python:
  `sketch_pair_integrals` and `sketch_gaussians`.
- **New names for the two `rs-mp2-rpa` formulations.** `[mp2] formulation` and
  `formulations`, and Python `run_rs_mp2_rpa(formulation=)`, take `lr-rings` (MP2 +
  LR rings, the default) and `mixed-rings` (MP2 + LR + mixed rings). The output, the
  run log, the certificate and the new Python `result.formulation` print these names.
  The earlier names `delta-lr` and `coupled-rings` stay accepted and give the same
  energies. The diagnostic sum SR-MP2 + LR-dRPA is `split`: the output line is
  `E_corr (split)` and the Python field `e_corr_split`, with `e_corr_naive` kept as
  another name for it. The output lines of the energies are now `E_corr (lr-rings)` and
  `E_corr (mixed-rings)`; they were `E_corr Δ-form (B)` and `E_corr coupled (T)`. In Rust the
  variants are `RsMp2RpaFormulation::LrRings` and `MixedRings`, the field is
  `e_corr_split`, and `e_corr_naive()` returns it.
- **The smooth cutoff of the local methods also reads the occupied Fock couplings.**
  Localized occupied orbitals have Fock elements between them, and some amplitudes
  come from those alone. The cutoff did not see them, and they left within a few
  thousandths of an Angstrom: the local MP2 energy of ethane rose and fell by 4e-7 Ha
  around a C-C bond of 1.49 Angstrom (cc-pVDZ, `eps = 2e-5`). A third gate, part of
  `fock_screen`, now keeps them. It needs a second three-index factor. Where memory
  does not hold it, it is built in pieces, or goes to scratch disk under
  `integral_direct` (never with `storage = "memory"`). Where the disk is full too,
  the run goes on over the memory budget and says so. `switch_ratio = 1`, `fock_screen = false` and `eps = 0` give the
  same energies as before. Python: `occupied_couplings`.
  It costs time. Whole `rimp2` runs, Hartree-Fock included, 6-31G with cc-pvdz-ri,
  `eps = 1e-4`, frozen core, 4 threads, in seconds, the smallest of 3 runs (C8, C16)
  or 2 (C24) on a machine with other work, before and after all the changes of the
  local methods in this list:

  | Alkane, route | total, before | total, now | pair assembly, before | pair assembly, now | error against RI-MP2, before | error, now |
  |---|---|---|---|---|---|---|
  | C8, in core | 2.08 | 2.10 | 0.23 | 0.31 | 1.00 mHa | 0.65 mHa |
  | C8, integral-direct | 2.16 | 2.44 | 0.31 | 0.62 | 1.00 | 0.65 |
  | C8, ordinary RI-MP2 | 1.68 | 1.69 | | | 0 | 0 |
  | C16, in core | 12.61 | 13.88 | 2.20 | 3.66 | 2.80 | 1.88 |
  | C16, integral-direct | 12.95 | 15.18 | 2.51 | 4.97 | 2.79 | 1.88 |
  | C16, ordinary RI-MP2 | 10.95 | 10.91 | | | 0 | 0 |
  | C24, in core | 36.24 | 44.74 | 10.59 | 19.54 | 4.60 | 3.11 |
  | C24, integral-direct | 36.11 | 46.00 | 10.49 | 20.90 | 4.59 | 3.11 |
  | C24, ordinary RI-MP2 | 30.78 | 30.53 | | | 0 | 0 |

  The slowdown grows with size over these three points. At C16 the gate is most of it;
  C24 was not timed without the gate. Local MP2 is slower than ordinary RI-MP2 in every
  row, before and now. A cheaper route to the same gate is being written.
- **`virt_radius` of the integral-direct local methods is a smooth cutoff.** A
  virtual that left the domain of a pair took its amplitudes along at once (7e-9 Ha
  in n-decane at the default 20 Bohr). Now they fade out between `virt_radius` and
  `virt_radius / 0.9`, at `eps = 0` too. Everything the sharp radius kept is still
  whole, and the error falls: from 8.7e-8 to 3.7e-8 Ha in n-decane (6-31G). `switch_ratio = 1` gives the sharp radius.
- **`schwarz_skip` of the integral-direct local methods is a smooth cutoff.** A shell
  triple whose bound lies between half of `schwarz_skip` and `schwarz_skip` enters with a weight,
  and the bound has no kinks. The steps were 6e-9 Ha in n-butane at 1e-5.
  `switch_ratio = 1` gives the sharp cut. Python: `flavor="trace"` of `ShellBounds`.
- **`ao_tail` of the integral-direct local methods is a smooth cutoff.** A shell left
  an orbital when its largest coefficient passed `ao_tail`, and the energy stepped:
  by up to 3.3e-7 Ha along the C-C stretch of n-butane in aug-cc-pVDZ. Now the part of
  an orbital on one atom fades out between `ao_tail` and `ao_tail / 3`, read from the
  norm of its coefficients there. `switch_ratio = 1` gives the sharp maps. Rust:
  `DirectConfig::smooth_maps`. Python: `switch_weight`.
- **Local MP2 stores one block per orbital pair.** The integrals and amplitudes of
  the pairs (i, j) and (j, i) are transposes, so one block serves both. The level
  shift of the smooth cutoff is stored once for (a, b) and (b, a), and the memory
  check counts it. The pair blocks and the solver's vectors take about half the
  memory, and the solve takes about 40% fewer operations. Local LinLCCD, OP-MP3 and
  the periodic gamma-point LMP2 use the same storage; local dRPA uses it for the
  integrals only. Energies move in the last bits. Results report `matvec_path = "halved"` always: the gather
  plan and the paths `"planned"` and `"indexed"` are gone. `LocalPairs.solve` solves
  a right-hand side without the symmetry in two parts.
- **Local dRPA needs less memory.** Beside the DIIS history the solve holds four
  copies of the amplitudes at a time. It counted seven, and five more for a DIIS
  step. The products run on as many threads as the memory budget has room for. The
  memory check counts the level shifts and the work space of one thread. The energy
  does not change.
- **The DIIS history of the local dRPA can go to scratch disk.** It holds 16 copies of
  the amplitudes, now of the kept ones only and not of the zeros around them. Where the memory budget does not hold them, they are kept on disk
  and the energy has the same bits. The run prints it and results have it as
  `diis_storage`. Where the disk has no room either, or fails when it is written, the history
  stays in memory and the run goes on over the budget, with a warning in the output and in the certificate.
  `[memory] storage = "memory"` forbids the disk: such a run is refused when the copies
  do not fit, and the message names the key. One case needs more memory than before:
  three waters 21 Bohr apart (6-31G) at `eps = 0` with `storage = "memory"` need 13.15 MB
  instead of 8.80, by count, so a budget between the two is now refused. With the
  default `storage = "auto"` they need less than before.
- **The hard virtuals of the local methods no longer jump between geometries.** They
  were atomic orbitals picked by rank, and when two changed places along a path the
  energy at `eps > 0` stepped: water in cc-pVDZ does so at O-H bonds of 0.96 and
  0.97 Angstrom. Now each atom gives the part of its own basis outside its minimal
  functions, a fixed set. Energies at `eps > 0` change by a few percent of the
  truncation error, in either direction, and no longer depend on the orientation of
  the molecule. Energies at `eps = 0` do not change without distance maps; with
  those of `integral_direct` n-octane / 6-31G moves by 8.6e-8 Ha. No key selects the
  old hard virtuals. The ranked choice remains in the periodic code, and where the SCF
  dropped linearly dependent functions or the fixed set is linearly dependent; such a
  run warns that its energy at `eps > 0` can step.
  The local dRPA solve now stops at 0.003 `eps / switch_ratio` instead of 0.1 `eps`, because its
  solver error had become a larger share of the smaller truncation error.
- **The local methods with an amplitude threshold use a smooth cutoff.** Local MP2,
  dRPA, LinLCCD, OP-MP3 and the local runs of `rs-mp2-rpa` used to keep or drop each
  amplitude at `eps`, and the energy stepped when an amplitude passed it as the
  atoms moved. Now an amplitude at or above `eps` counts in full, as before, and
  below it is damped to zero at `eps / switch_ratio`, with `switch_ratio = 2` by
  default. So more amplitudes are kept at the same `eps` and the truncation error is
  smaller: on n-butane / 6-31G at `eps = 1e-4`, 1.8e-4 to 1.0e-4 Ha in local MP2 and
  1.6e-4 to 1.5e-5 Ha in dRPA. In local MP2 the old error is an upper limit of the
  new one in the same orbitals.
  In OP-MP3 the errors of the second and third order can cancel, and a total error can
  grow: water / 6-31G at `eps = 1e-3`, 2.7e-6 to 5.1e-6 Ha. It fell in the other 23 of
  24 cases compared (water, ammonia, ethane, n-butane, `eps` 1e-2 to 1e-4).
  `switch_ratio = 1` (`[local]`, Python `switch_ratio=`, Rust `switch_ratio`) is the
  sharp mask. The other old settings are `fock_screen = false` and `lambda_boys = 0`
  for dRPA, LinLCCD and `rs-mp2-rpa`, and Python `eps_rtol_factor=0.1` for dRPA; the
  old hard virtuals have no key, so old energies are not restored. The periodic
  gamma-point LMP2 (Rust only) has the same new default. `eps = 0` is exact as before. The local
  MP2 energy is still an upper bound of RI-MP2, and the mask certificate includes the
  damping.
  Local dRPA, LinLCCD and the local runs of `rs-mp2-rpa` now also keep an amplitude
  whose integral is small and whose Fock-dressed integral is not, as local MP2 does
  (`fock_screen`, default on; `false` for the integrals alone).
  These methods now also use the λ-Boys occupied orbitals of local MP2 (`lambda_boys`,
  default 10; 0 gives the plain Boys orbitals used before). If that optimiser misses
  its target, these three methods go on with the orbitals it reached and print a
  warning, which is also in the certificate. With plain Boys orbitals
  the dRPA energy of ethane (cc-pVDZ, `eps = 1e-4`) rose and fell back by 4e-5 Ha
  within 0.01 Angstrom of the C-C bond. On n-octane / 6-31G the dRPA error at the
  new defaults is 2.0e-6, 1.3e-4 and 4.6e-3 Ha at `eps` = 1e-5, 1e-4 and 1e-3
  (3.9e-5, 5.5e-4 and 1.0e-2 Ha before).
  Hard virtuals of one atom within 0.1 Ha of each other share the integral size that
  the cutoff reads. Where two have equal energies their rotation is arbitrary, and the
  energy of ammonia at its threefold geometry (cc-pVDZ, `eps = 1e-3`) would depend on
  the orientation of the molecule by 1e-5 Ha without this; it agrees to 1e-14 Ha.
- **Local dRPA, LinLCCD, OP-MP3 and `rs-mp2-rpa` results record `switch_ratio`,
  `fock_screen` and `lambda_boys`** in the `local` record of the run log, in the
  Python results and in the certificate.
- **The early memory check of local dRPA at `eps = 0` no longer asks for the ring
  plan**, which the solve can do without.
- **The exact four-centre tensor uses the SCF's integral precision, 1e-20 (was
  1e-14).** This moves CASSCF, NEVPT2, exact-integral MP2, MP3 and LinLCCD, and
  RPAx on exact integrals. The dense CASSCF energy of octane/STO-3G was
  5.7e-10 Ha off the unscreened one and is now 6e-14 Ha off; the correlation
  energies measured move by at most 6e-12 Ha. Forming the tensor takes 16 to
  27% more CPU time. `[scf] eri_precision` (`FERRIC_ERI_PRECISION`) sets it for
  these methods too. MP2-F12 takes the same default and moves by at most
  8e-12 Ha.
- **Gradients, Hessians and polarizabilities use that precision as well (was
  1e-14).** The four-centre derivatives of the HF and hybrid gradients and
  Hessians and the response equations of the MP2 gradients and polarizabilities
  now read the one shared value. On n-butane/cc-pVDZ the HF gradient was
  7.6e-12 Ha/Bohr and the HF polarizability 6.6e-11 a.u. off the unscreened ones;
  both now agree with them to rounding.
- **`[memory] storage` and `scratch_dir` act on Gamma-point periodic runs with
  `jk = "rsgdf"`** (they had no effect, with a warning). The fitted tensor of an
  energy lives in memory, on disk or recomputed, with the same bits, and the
  certificate names where it went. With too little memory it leaves memory by
  itself. Forces, stress, k-point meshes and `jk = "dense"` keep theirs in memory,
  and warn that a named `scratch_dir` does nothing for them. As in the molecular
  methods, `storage = "disk"` with too little free space in the scratch directory
  is refused; such a periodic run used to ignore the key. The message gives the
  space needed and free, and the remedies: another `scratch_dir`, or no `storage`
  key.
- **Rust: the orbital transforms, metric and three-index factors, Boys
  localization, pair domains and pair natural orbitals moved from `ferric-mp2` to
  the new crate `ferric-mo`.** `ferric-mp2` does not re-export them. The input
  file and the Python API are unchanged.
- **The reference SCF of a correlated energy converges its density to 1e-8 (was
  1e-6).** This is the default of every kind but `rhf`, `uhf`, `rohf` and
  `ksdft`, in the CLI and Python. The energies of these methods are of first
  order in the density error: total RI-MP2, CCSD and RPA energies of five small
  molecules were off by up to 6e-8 Ha at 1e-6 and are within 2e-10 Ha at 1e-8,
  for 3 to 4 more iterations. `[scf] density_conv` (Python `scf_density_conv`)
  still sets it. A reference file saved at a looser threshold is still accepted
  at the default: the SCF continues from it. An SCF that spends all its
  iterations between the two values still gives its correlated energy: with
  `density_conv` left out, the run warns with the value it reached and the
  certificate records it. With `density_conv` named, missing it is an error.
- **`ferric.solvers` runs the Rust solvers.** `davidson`, `davidson_rpa`,
  `solve_linear` and `Diis` keep their interface and now need the extension
  module. `davidson_rpa` measures a residual as
  `sqrt((|r+|^2 + |r-|^2)/2)` of the normalized root and skips roots with
  `omega^2 <= 1e-10`; a callable preconditioner of `solve_linear` gets one
  column at a time; `Diis` leaves a linearly dependent entry out of a step
  instead of dropping it. With a tight `max_space` the number of iterations of
  `davidson_rpa` changes either way.
- **TS and MBD free atoms are spherical and not spin-polarised, as in FHI-aims.**
  Both the Hirshfeld weights and the free volumes of the ratios use them. TS C6
  and MBD@rsSCS energies change; there is no setting for the old convention. The
  switch is for agreement with the other codes. **Against experiment (DOSD) H2 and
  CH4 get worse**: 9.17 to 6.28 a.u. for 12.1, and 136.8 to 110.3 for 129.7. H2O
  and benzene get better: 49.1 to 42.5 for 45.3, and 1994 to 1748 for 1765. A
  hybrid takes the atom of its semi-local parent (PBE for PBE0 and HSE06, BLYP for
  B3LYP); Hartree-Fock and hybrids without a parent take the LDA atom. The output
  names the atom's functional (Python: `free_atom_functional` of `DftResult` and
  `PdepRpaResult`). Hirshfeld charges and the RPA polarizability partition keep the
  spin-polarised atoms. In aug-cc-pVDZ (PySCF prototype; the old column already
  has the converged volumes of the next entry):

  | | TS C6 old (a.u.) | new | E_MBD old (1e-4 Ha) | new |
  |---|---|---|---|---|
  | H2, PBE | 9.17 | 6.28 | -0.894 | -0.801 |
  | H2O, PBE | 49.14 | 42.47 | -2.463 | -2.409 |
  | CH4, PBE | 136.77 | 110.32 | -9.530 | -9.611 |
  | C6H6, PBE | 1993.6 | 1748.0 | -79.82 | -77.48 |
  | H2, PBE0 | 8.69 | 5.95 | -0.799 | -0.713 |
  | H2O, PBE0 | 45.61 | 39.53 | -2.152 | -2.101 |
  | CH4, PBE0 | 132.46 | 107.01 | -8.221 | -8.281 |
  | CH3OH, PBE0 | 229.5 | 197.6 | -13.31 | -13.10 |
  | C6H6, PBE0 | 1984.4 | 1741.7 | -69.72 | -67.69 |
- **TS and MBD volume ratios are converged in the density tail, and smooth.** The
  Hirshfeld volumes of the molecule and of the free atoms come from one
  atom-centred grid. Before, a density floor cut the free hydrogen atom (4% of
  its volume in PBE/aug-cc-pVDZ, 0.1% in cc-pVDZ), a box ending 6 Bohr from the
  atoms cut the MBD volumes (free Li 24%), and that box made steps of about
  1e-7 Ha in the MBD energy as atoms moved.
- **RI-J keeps the same shell pairs wherever its integrals live.** The tensor
  held in memory dropped the pairs `integral_thresh` screens; on disk,
  recomputed, on a GPU or shared with RI-K it kept them all, and Split-RI-J,
  which `jk_storage = "auto"` takes when memory is short, dropped more. All now
  keep the pairs of the tensor held in memory. Split-RI-J's far-field form is
  used where its error is below one rounding (it was 1e-14 relative). J moves
  by up to about 1e-11 at the default threshold.
- **RI-JK keeps the same shell pairs in every memory state.** The default route
  screened K's pairs (`integral_thresh`) only while its tensor fitted; short
  memory changed to tensors that hold every pair, which moved K by about 2e-12
  at the default. The tensor is now kept in bands of auxiliary rows instead, in
  memory, on disk or recomputed.
- **RI-J gradients leave out the pairs the energy left out.** A gradient that
  read the tensor the SCF kept did so already; one that recomputed the
  integrals, because memory did not keep it, used every pair. Both now
  differentiate the screened energy and agree to rounding (they differed by
  terms below `integral_thresh`). The threshold is saved in checkpoints.
- **Short memory no longer drops the local exchange route.** With `ri_k_local`
  set, RI-K tensors that did not fit fell back to the untruncated exchange. The
  local route now keeps its tensor in bands of auxiliary rows, in memory, on
  disk or recomputed, with the same truncation and bound.
- **Several MPI ranks no longer drop or tighten the local exchange route.** A
  range-separated hybrid with `ri_k_local` ran the untruncated exchange on more
  than one rank; each rank now holds its share of the two tensors. The
  truncation, there and for the other hybrids, is planned from the auxiliary
  rows of all ranks, so it is the one-rank run's.
- **CASSCF with `integrals = "auto"` gives one energy at every memory budget.**
  When the dense integrals do not fit it computes them directly, now at a
  Schwarz threshold of 1e-13 (was 1e-12), which leaves the energy the dense
  one's to rounding. `integrals = "direct"` keeps its 1e-12 default.
- **A direct SCF ends at the in-core store's energy.** With four-centre J and K
  and no `integral_thresh` written, the build an SCF converges on is a full one
  screened at 1e-13 (it was an increment at 1e-12, or for open shells a full
  build at 1e-12). `eri = "auto"`, which takes the store or the direct build by
  memory, therefore gives one energy: C6H14 and C12H26 in def2-SVP moved from
  1.0e-10 and 3.6e-10 Ha to 5e-13 Ha from the store. Four-centre J/K builds
  after such an SCF (response, Z-vector, stability, OO-MP2) are screened at
  1e-13 too, also when the store was given up for their memory. A written
  `integral_thresh`, 1e-12 included, is kept in every build.
- **Meta-GGA ground states run on a 150 x 434 grid (was 75 x 302).** SCAN,
  r2SCAN, TPSS and their hybrids now have one default grid, the one TDDFT
  already used, in the SCF, its gradient and Hessian, RPA/GW references and
  TDDFT, in Rust, the CLI and Python. Their energies move by the error of the
  old grid and an XC pass costs about three times as much; `grid_radial = 75`
  with `grid_angular = 302` gives the old numbers. A single grid key on a
  meta-GGA now keeps the other keys at that default (before: at 75 x 302).
  Periodic runs keep their own grid. A checkpoint of a meta-GGA SCF on the old
  default grid does not match the new one.
- **Constrained DFT takes the `[dft]` grid keys, and a grid size keeps the
  default scheme.** `[cdft] grid_radial` / `grid_angular` (Python `run_cdft`)
  used to switch to a flat Becke grid with no weight cutoff; they now give the
  default pruning, cutoff and partition at that size, an unset size is the
  functional's default (was 99 / 302), and `grid_prune`, `grid_weight_cut` and
  `grid_partition` act. `"none"`, `0` and `"becke"` give the old grid. With no
  grid key nothing changes.
- **VV10 sums every pair of grid points.** It dropped pairs more than about
  40 Bohr apart on molecules longer than about 80 Bohr, which put a small step
  in the energy of fragments pulled apart. Shorter molecules keep their numbers
  bit for bit; a long one moves by under about 1e-8 Ha and its VV10 pass costs
  the full pair sum. `Vv10Screen`, `compute_vv10_screened` and
  `vv10_energy_on_density_screened` (Rust), which nothing used, are removed.
- **`ks_gradient_closed`, `ks_gradient_uks` and `ks_gradient_roks` (Rust)
  differentiate the grid the SCF ran on**, which the SCF result now records
  (`ScfResult::xc_grids`). They used the default grid whatever the SCF ran on,
  so after an SCF on another grid they missed the gradient of its energy by up
  to ~3e-4 Ha/Bohr. The CLI and Python already passed the SCF's grid. The GW
  `V_xc` correction takes its grid from the same record.
- **TDDFT from Rust takes its kernel grid from the reference SCF.**
  `TddftConfig::grid` and `TdaDftConfig::grid` are now `Option`s; unset, the
  kernel runs on the grid the SCF recorded. They defaulted to 75 x 302 for every
  functional, so a meta-GGA response, or one after an SCF on a set grid, could
  run on another grid than its reference. `TddftResult::grid` reports the grid.
  The CLI and Python already passed the SCF's grid.
- **`hessian = "auto"` stays analytic for RKS and UKS at any size.** It fell to
  finite differences when the response's basis functions on the grid took more
  than 2 GiB, and `"analytic-moving-grid"` refused such a system. The response
  now keeps molecular orbitals on the grid in memory, on scratch disk or
  recomputed, as the memory budget allows, with the same bits each way.
- **DFT Hessians in GPU builds build many Coulomb matrices in one pass** where
  no device takes the build; they built one at a time.
- **SC-NEVPT2 no longer depends on the thread count when orbitals are
  degenerate.** The strongly contracted energy depends on how degenerate core or
  virtual orbitals are oriented inside their group, and that was left to the
  eigensolver: N2 / 6-31G CAS(6,6) moved by up to 1.8e-7 Ha with the number of
  BLAS threads, all of it in `Srs`. Degenerate orbitals now lie along the
  molecule's own symmetry axes, as in PySCF with `symmetry=True`.
  `examples/n2-nevpt2.toml` gives -109.0832800045 Ha (was -109.0832798283 to
  -109.0832800042). Molecules without degenerate orbitals are unchanged.
  `run_casscf(canonicalize=True)` orients its core and virtual orbitals the same
  way, and Python has the step as `canonical_orbitals`.
  A square or a hexagon has two kinds of symmetry axes, through the atoms and
  through the bond midpoints. The geometry now picks the kind, so the energy
  does not depend on the orientation of the molecule or on rounding of its
  coordinates; square cyclobutadiene / 6-31G CAS(4,4) moved by 4.5e-5 Ha. Where
  a distortion lifts a degeneracy, the limit of the strongly contracted energy
  can still depend on the direction of the distortion: that belongs to the
  method.
- **Thermochemistry counts the rotational symmetry number from the geometry.**
  It was 1 unless set. Water now has 2, which raises G by RT ln 2 and lowers the
  rotational entropy by 1.38 cal/mol/K. The number is printed; an explicit
  `symmetry_number` still wins. `ferric.rotational_symmetry_number(mol, tol=)`
  returns it alone.
- **A COSX geometry optimization ends with the final-grid pass of a single
  point**, so its last energy is the one a single point at that geometry prints.
- **`omega=` in the Python drivers warns and states its unit.** `omega_ang`
  (1/Angstrom) and `omega_bohr` (1/Bohr) name it; the old name keeps its value.
- **`FerricCalculator` warns when it falls back to STO-3G** because no basis was
  named.
- **The "parameters used outside their fit" notice covers `att-rimp2` and
  `scs-mp2-2terfc`** when their defaults are used with another basis. Named
  parameters get no notice.
- **One frequency rule for every RPA energy and gradient, with a printed error
  estimate.** `pdep-rpa`, `rs-mp2-rpa`, `drpa`, their gradients and the Python
  drivers use 20 points of an elliptic midpoint rule placed on the range of the
  orbital-energy differences (`quadrature = "elliptic"`). They used 20, 16 or 48
  Gauss-Legendre points at `u0 = 0.5` depending on the kind and task, with no
  error estimate: 20 points missed water/cc-pVDZ by 3.4e-6 Ha, and 48 points
  all-electron Ne/cc-pVQZ by 1.3e-5 Ha. The run prints the grid and the estimated error and
  warns above 1e-6. `u0` without `quadrature` selects Gauss-Legendre; an input
  that names only `n_quad` now runs the elliptic rule with that many points.
- **RPA, GW and BSE are full rank by default.** An unset `trunc_thresh` is 0 for
  every kind and task, `gradient = "fd"` included; it was 1e-4 except for
  `rs-mp2-rpa`, `drpa` and the analytic gradient. Name `trunc_thresh = 1e-4` for the old
  runs.
- **Full-rank GW and BSE need less memory than the truncated default did.** The
  three-index tensor is rotated to the dielectric modes in place instead of
  copied, and the inverse dielectric matrices go to scratch disk, one frequency
  at a time, when they do not fit. The result has the same bits on either tier.
  The matrix-free BSE solver keeps one set of factors instead of two.
- **GW and BSE share one default grid**: Gauss-Legendre with 48 points at
  `u0 = 1`. GW used 40 and `bse-tda` 20 points at `u0 = 0.5`, which missed core
  states by up to 0.04 meV and by several eV, respectively. `n_quad` without
  `u0` still runs at `u0 = 0.5`.
- **`chi0_sparsity = "auto"` no longer screens.** It switched to the
  Boys-screened χ₀ at 30 atoms, so the approximation depended on the size of the
  molecule. It now runs dense and warns; `"boys"` asks for the screening.
- **Open-shell `pdep-rpa`, `gw` and `mp2-v` honour `[scf] mom_after_iter`.** They
  overwrote it with 5; unset, the UHF is now the one the `uhf` kind solves.
  `mom_after_iter = 5` restores the old reference. Python `run_u_gw` and
  `run_u_pdep_rpa` take `scf_mom_after_iter=`.
- **Every energy builds J and K exactly unless you name a fit.** The CLI fitted
  the reference SCF of closed-shell MP2-family, `pdep-rpa`, `gw`, `bse-tda`,
  `tda`, `tddft`, `rs-mp2-rpa`, `tdhf-static-polarizability` and all `ksdft`
  energies; Python fitted `run_dft`, `run_ksdft`, `run_uks`, `run_roks`,
  `run_rs_mp2_rpa`, `run_double_hybrid` and the Kohn-Sham references of GW,
  TDDFT and QM/MM. An omitted setting now means the same in both, for closed
  and open shells: exact for an energy, density-fitted for Kohn-Sham and
  MP2-family optimizations and frequencies and for Kohn-Sham MD (the run log
  says so). Water/cc-pVDZ `rimp2` from the CLI: -76.2307900547 to
  -76.2308014530 Ha. The old energies come back with `df_j_aux` and `df_k_aux`
  = `"def2-universal-jkfit"`, or `[scf] jk = "rijk"` (`scf_jk="rijk"`) in the
  MP2 family, and are several times faster on larger molecules: see "Making it
  faster" on the SCF page. `ferric.default_scf_jk` returns the rule.
- **The integrals an SCF keeps in memory no longer count against the stage
  after it.** With `eri = "auto"` the four-centre integrals stayed charged to
  the memory budget, so MP3, OP-MP3, RPAx, CASSCF, NEVPT2 and the
  coupled-cluster methods needed up to the size of those integrals more than
  they do now. The stage plans with the whole budget, and the integrals go
  when it needs their memory. J and K built after that are direct, the same to
  rounding, and the run records it.
- **Rust: unset `df_j_aux` and `df_k_aux` are exact in every solver.**
  `solve_rhf` fitted both when a functional was set, and all three solvers
  fitted the exchange of a range-separated one. `RhfConfig::with_ks_fits()`
  names those fits. `resolve_jk_route` and `scf_jk_route` lose the argument
  that told closed and open shells apart.
- **Range-separated hybrids can run without fitting.** Exact short- and
  long-range exchange now exists for closed and open shells and is the default
  of an energy; `df_k_aux = ""` used to be refused.
- **`jk = "rijk"` written out uses the JK-fit set matched to the orbital
  basis**, as the omitted default did; it used `def2-universal-jkfit`.
- **An omitted `auxbasis` is the RI set matched to the orbital basis**, not
  always `cc-pvdz-ri`. Water RI-MP2 correlation in aug-cc-pVTZ: -0.2847706637
  to -0.2835586784 Ha. Where none is bundled, or it lacks an element,
  `cc-pvdz-ri` stays, with a warning that names larger sets. In Python
  `auxbasis` is optional for every correlated energy by the same rule; before a
  required argument (`run_drpa_scan`, `run_mp2_v_scan`, `run_omega_ri`,
  `run_tdhf_static_polarizability`) it takes `None`. The ASE calculator follows
  it too.
  `ferric.matched_ri_auxbasis` and `ferric.matched_jk_auxbasis` name the sets.
- **A named `k_builder` runs.** `link` next to a fitted J, or on a
  range-separated functional, was ignored with a warning. A builder next to a
  named `df_k_aux` is an error. RIJCOSX on a functional now needs `df_j_aux`
  named; without it J is exact.
- **A missing functional is an error.** `kind = "ksdft"`, `run_dft` and
  `run_ksdft` ran LDA.
- **The starting guess follows the input only.** The DF-guess pre-stage no
  longer reads a cost estimate or the free memory: it runs wherever it applies
  (see `df_guess`), and recomputes its integrals when they do not fit. Long,
  sparse systems in small bases, where it was skipped, are slower with it: 48
  waters in def2-SVP took 320 s against 187 s with `df_guess = false`, measured
  with the pre-stage on the full grid. The `df_guess_cost` run-log record is
  gone.
- **`ri_j_precision` and `ri_k_precision` warn when the SCF fits no J or K.**
- **The RI-J tensor is f64 unless f32 is named.** An energy with RI-J alone (a
  pure or range-separated functional, RIJCOSX) stored it in f32 by default, and
  a tensor that did not fit memory changed to Split-RI-J in f64, so the energy
  could move by up to ~1e-5 Ha with the size of the molecule or the free memory.
  An unset `ri_j_precision` is now f64 for every task, functional, size, budget
  and device, in Rust, the CLI and Python. Energies of those runs move by about
  1e-7 Ha per atom, and the stored tensor takes twice the memory. `ri_j_precision
  = "f32"`, or `dfj-f32` in `[precision] mixed_kernels` (which used to change
  nothing), asks for f32 and gets it at every size and under every
  `jk_storage` tier, `disk` and `direct` included.
- **A named f32 RI-K stays f32 under `[gpu] mode = "auto"`.** From 512 basis
  functions on, a run with a GPU computed it in f64 instead. The size gate now
  decides only where an f64 K runs; `mode = "on"` still builds K in f64 on the
  device and says so.
- **MPI: a set memory budget is per rank in RI-MP2 too.** Distributed RI-MP2
  divided the budget among the ranks of a node once more: with a set budget each
  rank planned with the figure divided by the ranks, with an automatic one with
  the node's memory divided twice. Each rank now uses up to the full set figure
  (`[memory] budget_gb`, `FERRIC_MEM_BUDGET_GB`), as every other method does. If
  you set a total for the node, divide it by the ranks per node. The CLI under
  `mpirun` now also prints the warning that the ranks' set budgets exceed the
  node's memory; it was skipped there.
- **The automatic memory budget in a memory-limited cgroup counts more of the
  page cache as free.** Besides the inactive file cache, half of the active cache
  that no process has mapped and half of the reclaimable slab now count as room,
  so a budget no longer falls to a fraction of the free memory because files were
  read before. It stays within 0.8 of the kernel's `MemAvailable`. A set budget
  (`memory_budget_gb`, `[memory] budget_gb`, `FERRIC_MEM_BUDGET_GB`) is unchanged.
- **Tensors on scratch disk are read ahead and written behind.** One disk thread
  reads the next panel and writes the last one while a panel is computed, in the
  two panels each such tensor is already charged. The local MP2 solver moves its
  vectors a panel at a time instead of a pair block at a time.
- **ADC(2) multiplies its stored doubles tensor by a block of trial vectors at
  once.** Energies change at rounding level. A memory budget too small for one
  block of occupied orbitals halves the block, and the run says so.
- **The CLI refuses `[scf] ri_k_local` with a correlated `task = "optimize"` or
  `"frequencies"`.** The per-geometry SCFs of those runs do not carry the key;
  it used to be ignored with a warning. Python already refused
  `scf_ri_k_local` there.
- **The CLI refuses a key the run does not read**, such as `[mp2] c_os` with
  `rimp2` or `[mp2] auxbasis` with `pdep-rpa` (its key is `[rpa] auxbasis`), and
  names the run that reads it. Most were ignored silently. An unread key written
  at its default value has no effect: the run warns and goes on.
- **OO-MP2 whose orbital gradient cannot fit the memory budget is refused before
  the SCF** (`oo-rimp2`, `run_oo_rimp2`), not after it. Between that limit and an
  ample budget, the fitted J/K builders now leave the gradient its room, so runs
  that stopped in their first gradient finish.
- **Correlated methods refuse a reference with fractional occupations**
  (`smearing_sigma`), and those that need a positive gap (RPA, GW, BSE,
  closed-shell TDDFT, Laplace and local MP2, MP2 gradients and polarizabilities)
  refuse one without it. MP2, MP3 and coupled cluster run without a gap and warn
  about small or negative denominators; open-shell TDDFT runs and warns.
- **A closed-shell SCF gradient is refused when the converged occupations are
  fractional.** It took the lowest orbitals as fully occupied, which is not the
  derivative of the energy there. Smearing or maximum overlap with whole
  occupations runs as before.
- **ADC(3) counts the Davidson's block of trial vectors in its memory check.**
  The vectors beside the subspace were allocated uncounted. A job whose product
  is its largest working set now needs a larger `[memory] budget_gb` than the
  old check asked for (water/cc-pVDZ, one frozen core orbital, ten roots: 15.6 MB
  instead of 13.8 MB, with 15.5 MB measured on the heap); the run itself holds
  less than before.
- **Closed-shell CCSD, CCD, CCSD(T) and EOM-CCSD refuse an unconverged or
  Kohn-Sham reference.** They drop the `f_ia` terms, so an SCF that stopped at
  `max_iter` gave a correlation energy on non-stationary orbitals and the CLI
  exited successfully; UCCSD already refused it. They now return the
  `ScfConvergence` error (the CLI prints `SCF did not converge` and exits
  non-zero), and a Kohn-Sham result passed from the Rust API is an error as
  for UCCSD (the spin-orbital `ccsd` and `ccsd_t` included). The same
  unconverged-reference refusal now applies to closed-shell LinLCCD (RI, spin-
  orbital, amplitude-threshold and DLPNO-hh routes; the exact-integral route
  already refused), ADC(2), ADC(3) and the FNO truncation, which printed an energy on
  an unconverged SCF without a warning; Python already refused it through
  `into_converged`. LinLCCD still takes a Kohn-Sham reference. The DLPNO-CCSD
  and DLPNO-CCSD(T) modules have no driver that takes an SCF result.
- **`run_rs_mp2_rpa` refuses a scalar for the other attenuator.** `omega` with
  `attenuator="terf"`, and `r0` or `terf_omega` with `"erf"`, are a
  `ValueError` as the list forms already were; they used to be ignored and
  returned the energy of the default split.
- **MPI: a failing rank no longer strands the others.** An error while one
  rank builds the f32 RI-J tensor (`DfJ::new_with_precision_on`) and a stack
  charge or projection refused on one rank in `run_g0w0_mpi` now go through
  the agreement the other ranks enter, so every rank returns an error. Neither
  of these two MPI fixes has a fault-injection test: no fault site sits inside
  the f32 build or the GW stack charge and projection.

- **MP2 on a ROHF reference includes the singles energy.** `u_ri_mp2`,
  `attenuated_ri_mp2`, `scs_mp2`, `scs_mp2_2terfc` and `u_att_mp2_vv10` on a
  ROHF result add `Σ f_ia² / (ε_i − ε_a)` to `total_energy` and report it as
  `e_singles`; `mp2_corr` stays the doubles. UHF and RHF totals are unchanged.
  `u_mp2_double_hybrid` refuses ROKS and ROHF orbitals, and the RI-MP2
  gradients refuse Kohn-Sham and semicanonicalized ROHF references.

- **LinK builds J and K in one pass.** With `k_builder = "link"` (`[scf]
  k_builder`, Python `k_builder="link"`), an SCF with exact four-centre J no
  longer runs a direct J pass beside LinK's exchange: one walk computes the
  direct builder's quartets once and digests exchange only where its key
  passes. Energies match the direct builder to about 1e-10 Eh. LinK runs only
  when it is named; an unset `k_builder` is the combined direct builder, or
  the in-core ERI store where `eri = "auto"` takes it.
- **Faster exact J/K builds, same bits.** The pair digest folds only the
  rows each reduction group wrote, and the Schwarz-screened direct walk
  visits only ket pairs that can pass the screen: J/K time over a 96-atom
  PBE0/def2-SVP SCF 59.9 s to 46.9 s, energies unchanged bit for bit.
- **`eri = "auto"` skips the in-core store on sparse systems.** The store
  is taken only when at least 35% of the integrals pass the Schwarz screen;
  (H2O)8 / def2-SVP (16%) now runs direct, 7.5 s to 5.0 s.

### Added

- **Fitting basis sets generated from the orbital basis.** A fitting-basis key
  set to `"accd"` or `"acd"` builds the auxiliary set by atomic Cholesky
  decomposition for the elements of the molecule, to `[basis] aux_threshold`
  (default 1e-5 Ha). It serves J, K and correlation and needs no published
  set, also for elements with a core potential. Elements whose products need
  more angular momentum than the linked libint2 has (g functions, with its
  limit l = 7) are refused by name. **The published wheels cannot use generated
  sets yet**: the set has Cartesian shells and their libint2 has only spherical
  auxiliary functions, so the input is refused with a message. The output and the certificate state the
  set, its threshold and its size. In Python:
  `BasisSet.generate_aux(basis_set, mol, kind="accd", aux_threshold=1e-5)`, and
  `BasisSet.name`. No run uses a generated set unless it is named; the warning
  about an orbital basis without a matched fitting set now mentions it.
- **Local second order for `rs-mp2-rpa` with the full long-range dRPA.**
  `[local] subtraction = "matched"` (Python `local_matched_eps=`) solves the MP2
  energy and the subtracted long-range second-order term in localized orbitals
  on one set of kept amplitudes, so a dropped distant pair loses only its
  short-range and exchange energy. The long-range dRPA has no amplitude mask;
  with erf, `[rpa] trunc_thresh` still truncates its response where it is set
  above 0. It takes the erf and the terf split, closed shell and formulation
  `lr-rings`, and refuses `rings = "all"` and the keys of the smaller long-range
  fitting set. The cutoff is that of the other local kinds (`switch_ratio`,
  Python `local_switch_ratio=`), so an amplitude that leaves the kept set makes
  no step in the energy; `eps = 0` gives the energy of the run without
  `[local]`. Off unless named. **It is not a speed-up at small sizes**: for
  linear alkanes in def2-SVP with erf it takes more CPU time than the exact run
  up to C16H34 (105 s with an error of 4.9 mEh at `eps = 1e-4`, 226 s with
  0.17 mEh at 1e-5, exact 85 s), and at C24H50 less only at 1e-4 (354 s with
  7.9 mEh, exact 425 s). In Python, `LocalPairs.from_factor` and
  `from_operator` take `switch_ratio=`.
- **In-core local MP2 whose pair solve goes over the memory budget says so**: a
  warning before the solve gives the need, with the RI factor held beside it, and
  the budget. The run goes on and gives the same energy.
- **Fewer fitting functions for the long range of `rs-mp2-rpa`.**
  `[mp2] lr_aux_threshold` (Python `lr_aux_threshold=`) computes the long-range
  dRPA of `formulation = "lr-rings"` and the second-order term
  subtracted from it in the shells of the fitting set that the long-range
  interaction needs. The Coulomb and short-range MP2 keep the full set. It takes
  erf and terf, closed and open shell, and scans. The set is chosen per element,
  never per geometry, and near-null modes of the fit
  fade out, so the smaller set makes no step in the energy as atoms move.
  (`[rpa] trunc_thresh` above its default 0 drops response modes at a limit and
  can make one, with either set.) In a scan over omega or r0 the energy
  jumps where a shell enters. The output, the run log and the certificate record the
  threshold and the number of functions. Off unless named; a run
  without the key gives the same numbers as before. In Python,
  `BasisSet.long_range_aux` returns the set, `MetricFactor.through_erf` the terf
  factor in it, and `result.long_range_ri` what a run kept.
- **A Cartesian fitting set no longer aborts the process** where libint2 has
  only spherical auxiliary functions, as in the published wheels, and neither
  does an auxiliary shell above the library's angular-momentum limit: both are
  errors. `ferric --version` and
  `ferric.build_info()["libint_spherical_aux_only"]` state the limit.
- 2- and 3-centre integral engines allocate for the contractions they compute
  instead of the fourth power of the longest one, so long auxiliary
  contractions no longer take gigabytes.
- **Python bindings of shared numerical pieces**:
  `davidson_symmetric_extended`, `davidson_nonsymmetric_from`,
  `davidson_casida_from` and their `DavidsonSettings`, `dense_symmetric`, `pcg_block`, `pcg_with`,
  `gauss_legendre`, `gauss_legendre_frequency`, `boys_function`, `becke_weights`, `SsfReach`,
  `lowdin_orthonormalize`, `cayley_rotation`, `grouped_deterministic_sum` and
  `redistribute`.
- **The certificate states the SCF convergence thresholds** a molecular run used,
  and whether the stability of the SCF solution was checked.
- **TDA reports the roots at or below zero that it leaves out**, in
  `TddftResult.nonpositive_roots`, a warning and the certificate. The excitation
  energies are still the lowest positive roots.
  BSE-TDA (`BseResult.nonpositive_roots`) and ADC(2)
  (`Adc2Result.nonpositive_roots`) report them the same way.
- **The Avogadro plugin names its density fit.** Its Kohn-Sham runs fit J and K in
  def2-universal-jkfit to stay inside Avogadro's time limits, and the log says so.
- **`run_optimize` takes `g_max_thresh`, `g_rms_thresh` and `trust_radius`.**
- **`run_oo_rimp2` and `run_mp2_v` accept open-shell molecules** in Python.
- **`ferric.mlip.write_extxyz` takes `energy_key`, `forces_key` and `stress_key`**,
  for example `REF_energy`, `REF_forces` and `REF_stress` for MACE.
- **`elliptic_quadrature(n_quad, emin, emax)`** in Python: the points, weights and
  error bound of the RPA frequency rule.
- **Stress labels in the ML training-data export.** `ferric.mlip` writes the
  stress a `FerricCalculator` has cached for a periodic cell to extended XYZ and
  ASE databases (eV/Angstrom^3, ASE's Voigt order and sign, `stress_unit` in the
  metadata; `Frame.stress` in Python). It is never computed by the export. A
  frame without a stress is written as before.
- **Dropped basis functions are reported.** An SCF in a nearly linearly
  dependent basis drops functions; it now says so: a `lindep` output line
  (threshold, functions kept and dropped, smallest overlap eigenvalue kept), a
  `lindep` run-log record, a `lindep` entry among the certificate's
  approximations, and `n_retained` / `n_dropped` on the Python `RhfResult`,
  `UhfResult` and `DftResult`. Nothing is added when every function is kept.
- **ROHF-MP2 from the CLI and Python.** `[mp2] reference = "rohf"` and
  `run_rimp2(reference="rohf")` run open-shell `rimp2` energies on ROHF
  orbitals; the block `ferric.singles_energy` gives one spin's singles term.
- **Open-shell SCS-MP2 gradient.** `scs-mp2` takes `task = "optimize"` and
  `"frequencies"` at `multiplicity > 1` on a UHF reference, as does
  `run_optimize` / `run_frequencies(method="scs-mp2")`.

- **Local RI-K, opt-in, with a stated error bound (`[scf] ri_k_local`).**
  Set to a tolerance in Hartree (`(0, 1e-2]`; library
  `RhfConfig::with_ri_k_local`; Python `ri_k_local=` on `run_rhf`, `run_uhf`,
  `run_rohf`, `run_dft`, `run_uks`, `run_roks` and `run_ksdft`, and
  `scf_ri_k_local=` on the drivers that solve an SCF reference first; or
  `FERRIC_RI_K_LOCAL=<tol>`), the pair-major
  RI-K route (HF and global hybrids, closed and open shell) builds K from the
  pivoted Cholesky factor of the density, whose columns are local, so each
  group of vectors half-transforms and reduces only the AO functions near it
  (the LK idea of Aquilante, Pedersen & Lindh 2007, with Ochsenfeld's CDD
  factor). The fit is unchanged. Each build computes a rigorous bound on its
  exchange-energy error and takes the loosest truncation within `tol`; a
  build that cannot meet it runs the dense K. The route acts at every size
  (no cost rule turns it off), so leave it unset on compact molecules. Off
  by default: with the key and `FERRIC_RI_K_LOCAL` unset, K is bit for bit
  the dense route's. PBE0 /
  def2-SVP / def2-universal-jkfit water chains, 4 threads, `tol = 1e-6`:
  144 atoms 210 s -> 64 s, energy within 1.8e-12 Ha of the dense route;
  error per water constant with chain length. Size consistent to within
  `tol`, not exactly: Cholesky vectors are grouped within one fragment, so
  two 15-water chains 500 Å apart match twice one to 1e-11 Ha at `1e-3`. An
  explicit setting that an SCF cannot use (exact or COSX K, a pure
  functional) prints one warning per process;
  the CLI refuses the key, and Python `scf_ri_k_local`, on correlated
  `optimize` and `frequencies` runs, whose per-geometry SCFs do not carry it.
  See *SCF: Local RI-K* for the bound, the measured errors per tolerance and
  the related methods.
- **Local RI-K for range-separated hybrids, under the same `ri_k_local`.** Set,
  the short-range (`erfc`) and long-range (`erf`) fitted exchange are held as
  pair-major tensors and take the local route, sharing the one tolerance
  according to the functional's coefficients. The fit is unchanged; the `erf`
  tensor holds only its metric's kept modes, and the guess iteration goes
  through the density's eigenfactor. Unset, on several MPI ranks, or when the
  two tensors do not fit the memory budget together, the aux-major route runs
  as before. ωB97X / def2-SVP water chains, 4 threads, `tol = 1e-6`: 72 atoms
  107 s -> 24 s, 96 atoms 406 s -> 38 s, energies within 1.3e-11 Ha of the
  dense pair-major route up to 144 atoms.

- **Nearby auxiliary fits for local RI-K, opt-in (`[scf] ri_k_local_aux`).**
  With `ri_k_local` set, `true` (library `RhfConfig::with_ri_k_local_aux`;
  Python `ri_k_local_aux=` on `run_rhf`, `run_uhf`, `run_rohf`, `run_dft`,
  `run_uks`, `run_roks` and `run_ksdft`; or `FERRIC_RI_K_LOCAL_AUX=1`) fits
  each group of density vectors with the auxiliary functions near it only
  (local density fitting, Polly et al. 2004, on Cholesky vectors) and forms no
  three-index tensor of the molecule for K. The energy never falls below the
  global fit's by more than the bound on the density's truncation. Half of the
  tolerance is that bound, which is rigorous; the other half is held against a
  measured estimate of the fit's loss, which is not. PBE0 / def2-SVP water
  chains, 4 threads, 15 GB of memory: 288 atoms in 263 s at `tol = 1e-6`, where
  the global fit needs 230 GB of disk. At 192 atoms 110 s -> 73 s at `1e-5`
  (+6.7e-7 Ha) and no gain at `1e-6`. It acts at every
  size and is slower than the global fit on compact molecules; a run that cannot
  take it says so once.
  See *SCF: Nearby auxiliary fits*.

- **Route capability table and up-front refusals.** The method-kind route
  lists the CLI checks (gradient, open-shell, IEF-PCM and X2C-1e kinds) moved
  unchanged into `ferric_core::capability`, the one table the CLI and the
  Python bindings both read. `ferric.check_route(kind, task=, multiplicity=,
  solvent=, relativistic=)` raises `UnsupportedError` naming the refused axis
  and every kind that runs the whole combination; `ferric.route_capabilities()`
  returns the table. The CLI now refuses `optimize` / `frequencies` for every
  kind without a nuclear gradient in its config check, before the basis is
  loaded (it used to wait for the optimizer dispatch for all but five).
- **GW and BSE memory pre-flight.** `run_gw`, `run_bse_tda`, `run_bse_full`
  and the CLI `"gw"` / `"bse-tda"` kinds size `b_full` (beside the
  full-rank inverse-dielectric stack when `trunc_thresh = 0`) and the dense
  BSE `(ia)` matrices from the bases before the reference SCF, and refuse
  with `MemoryBudgetError` naming what would fit (`solver="davidson"`, a
  larger `frozen_core`, a smaller basis, a larger budget). The same
  inequalities the guards evaluate after the SCF, the screening and (BSE) an
  all-MO G0W0, with the basis-function count in place of the MO count. A
  `qp_mos` window past the last basis function is refused before the SCF too.
- **Integration examples.** `examples/integrations/rdkit_rerank.py` re-ranks
  RDKit ETKDG/MMFF94 conformers with `run_dft` single points, handing each
  conformer over through `ferric.rdkit.from_rdkit(mol, conf_id=...)`, and
  prints the Spearman rank correlation between the two orderings.
  `examples/integrations/pes_scan_marimo.py` is a reactive marimo notebook
  (PEP 723 header) that scans the water bending angle with RI-MP2 (and its
  RHF reference) and PBE0. `crates/ferric/examples/rust_native_scf.rs` runs
  RHF, RI-MP2 and PBE0 through the `ferric` facade crate alone; the new
  `crates/ferric/tests/facade_native_scf.rs` runs the same path against
  PySCF reference energies, so the example cannot silently break.

- **Compressed short-range exchange for range-separated hybrids.**
  `run_dft(..., rsh_sr_ace=k)` and `[scf] rsh_sr_ace = k` (default off) build
  the exact short-range (erfc) LinK exchange once every `k` Fock builds
  and, between those, use a frozen adaptively compressed operator
  `W M⁻¹ Wᵀ` (`W = K C`, `M = Cᵀ W`) from the last exact build; DIIS restarts
  at each exact build. A passed convergence gate is verified with every
  frozen and anchored operator rebuilt exactly at the current density (the
  anchored long-range check serves both), and after three failed checks all
  builds are exact. The short-range energy is exact at each refresh
  density and, between refreshes, a first-order model about the last one
  (error second order in the distance from it); a converged SCF may stop on
  a frozen build after its check, so the reported energy is that model
  there (within 1e-9 Eh of exact on C8 and C32). It
  implies `rsh_sr_exchange="link"` and combines with `rsh_lr_anchor`; there
  is no compression of the long-range band. Closed-shell RKS energies only:
  gradients, symmetry, open shells and non-range-separated functionals are
  refused. `DftResult.rsh_lr` and `run_end.extra.rsh_lr` add `sr_ace`,
  `sr_exact_builds` and `sr_frozen_builds`. Checkpoints record the setting
  (a file from before reads as off). The default is unchanged bit for bit.
- **Long-range exchange routes for range-separated hybrids.** `run_dft(...,
  rsh_lr_exchange="fitted"|"cosx"|"link", rsh_lr_anchor=None|"link",
  rsh_lr_anchor_threshold=None)` (the threshold applies only with an anchor,
  default 1e-3 there) and the same `[scf]` keys in the CLI choose
  how the long-range (erf) exchange of a closed-shell RKS energy is built.
  `"cosx"` uses COSX on the erf kernel on the `cosx_grid` grid and builds no
  long-range RI-K tensor; `"link"` uses exact erf LinK every iteration. The
  anchor builds the Fock matrix from `K_x(D_r) + s K_c(δ/s)`, with `K_c`
  the chosen builder applied to the difference density `δ = D - D_r`
  (scaled by `s = max|δ|`; COSX screens on `|D|`, so `K_c(D) - K_c(D_r)`
  carries noise that stalls the SCF near the anchor) and `K_x` exact erf
  LinK at an anchor density `D_r`, set once rms ΔD falls below the
  threshold. When the SCF passes its
  own gate, it takes its step as usual, builds the next Fock matrix exactly
  (the new anchor, DIIS restarts) and stops at the gate passed on the build
  after that (a failed gate there means the SCF keeps iterating on the new
  anchor; it is checked again only if it moves more than the anchor
  threshold away).
  The reported energy is exact at the anchor and through first order in
  `δ`; the second-order term `-c/4 tr(δ s K_c(δ/s))` comes from the cheap
  builder: on C8H18/def2-SVP it is within 9e-12 Ha of exact
  long-range exchange every iteration at the same criteria, at two exact
  builds per SCF. `DftResult.rsh_lr` and the CLI's JSON
  `run_end.extra.rsh_lr` give the build counts (a `wb97x-l-v` run, which
  writes no `run_end` record, prints them with its reference SCF) (`ferric.serialize.to_dict` of
  a `DftResult` gains an `rsh_lr` key, `null` unless a non-default route ran,
  like `cosx_final_pass`). The short-range band stays as
  `rsh_sr_exchange` sets it. The default (`"fitted"`, no anchor) is
  unchanged bit for bit, and so is every non-range-separated functional.
  Checkpoints record both settings; a file from before this change reads as
  the default. Refused under the non-default routes: `with_gradient=True`,
  `symmetry=True`, `stability_descent=True`, open-shell and stability or
  response paths, and an anchor on `"link"`.
- **Linear, reusable COSX exchange.** `ferric_scf::cosx_k::CosxK::
  build_unit_scaled` builds `s K[D/s]`, `s = max|D|`, so the absolute screens
  (pair bound, `eps_d`) see a unit-scale density: `K[cD] = cK[D]` to rounding,
  and a difference density is screened on its own scale (`K[D+P] - K[D] - K[P]`
  was ~2e-7 at C8, grid (10, 14), for a 7e-5 response, which stalled a
  dual-level SCF near `max|dD|` 1e-5). `AoIntegrals.cosx_k(..., unit_scale=True)`
  opts into it (the default, `unit_scale=False`, is the SCF's absolute screen,
  so existing `cosx_k` results are unchanged), and
  `AoIntegrals.cosx_builder(grid=, operator=, omega=, cache_gb=)` returns a
  `CosxK` whose `.k(D, unit_scale=False)` (a matrix or a stack) reuses the grid, pair bounds,
  overlap-fit factor and, up to `cache_gb`, the AO values on the grid
  (`CosxK::set_basis_cache_bytes`), returning exactly what `cosx_k` does.
  Additivity of the map stays at the screen's error; an exactly linear fixed
  screen is not implemented. SCF drivers are unchanged.
- **J-only direct build.** `AoIntegrals.j(D, operator="coulomb"|"erf"|"erfc",
  omega=None, thresh=1e-12, *, hermi=1, screening="schwarz")` builds the
  Coulomb matrix alone, with no exchange work, for a caller that holds
  exchange frozen (for example an ACE-compressed short-range K) and rebuilds
  only J. It reuses the SCF's `DirectJ` behind a Coulomb-only density screen:
  a quartet is skipped when its Schwarz or CSB bound times
  `max(|D12|, |D34|)`, the two density blocks the Coulomb contraction reads,
  is below `thresh` (`DensityScreen::JPair`; `jk` also includes the four
  exchange blocks). `screening="csb"` (with its ket lists), a stack
  `(k, nao, nao)` (k passes) and every `hermi` work, unlike `jk`'s
  `screening=`, which takes a single symmetric density only. `j(D)` equals
  `jk(D)[0]` to the screening error; the tests pin 1e-10 at `thresh=1e-12`
  for each operator and screening. The SCF's own `DirectJ` is unchanged (the
  Coulomb-only key is opt-in: `DirectJ::with_j_pair_screen`).
- **Range-separated COSX exchange.** `AoIntegrals.cosx_k(D, *,
  operator="coulomb"|"erf"|"erfc", omega=None, ...)` builds the
  seminumerical exchange of the attenuated kernels `erf(ωr)/r` and
  `erfc(ωr)/r` (spelled as `link_k`'s), still with no RI tensor. The md3c1e
  point-charge integrals take the kernel (`ferric_integrals::md3c1e::
  PointKernel`, a Boys-argument scaling); `ferric_scf::cosx_k::CosxConfig::
  operator` carries it in Rust. The overlap fit is unchanged; for erfc the
  pair screen uses an erfc-attenuated bound (`ferric_integrals::cosx_screen::
  PairBounds::attenuate_erfc`), so pairs beyond the short range are dropped.
  The SCF drivers and the COSX gradient still accept Coulomb only. The default
  (Coulomb) path is unchanged.
- **Long-range electrostatics on a grid.** `AoIntegrals.grid_lr_coulomb(omega,
  h, margin=10.0, eps=1e-11)` returns a `GridLrCoulomb` whose `build(D)` gives
  `(M, E)`: the erf(omega r)/r part of the whole neutral charge's
  electrostatics, `M = J^LR[D] + V_ne^LR` (= dE/dD) and `E` including
  `E_nn^LR` (Rust: `ferric_scf::grid_lr::GridLrCoulomb`). Each AO pair
  product, smoothed by a Gaussian that the erf kernel factorizes into, is
  collocated analytically (McMurchie-Davidson) on a uniform grid of spacing
  `h`; the smooth residual kernel is one isolated (Hockney) FFT convolution.
  Both passes run in parallel over shell pairs and store no pair data; set-up
  and builds are admitted against `memory_budget_gb` and the process memory
  pool (`MemoryBudgetError`). Reducing `h` reduces the discretization error
  only; `margin` and `eps` control the separate truncation and screening
  errors. With the defaults on ethane (def2-SVP, omega = 0.3) the energy is
  within 2e-5, 2e-7 and 2e-10 Eh of the exact long-range terms at h = 1.5,
  1.2 and 1.0 bohr. New dependencies: `realfft` 3.5.1 (MIT) and `rustfft` 6.4.1 (MIT OR
  Apache-2.0).
- **3-index integral blocks from Python.** `AoIntegrals.eri3_block(aux,
  aux_atoms, ao_atoms_left, ao_atoms_right=None, operator=..., omega=...)`
  returns `(eri, aux_index, left_index, right_index)`: the raw (P|μν) for the
  aux functions on `aux_atoms` and the AOs on the two atom lists, equal to
  `eri3(aux)[np.ix_(aux_index, left_index, right_index)]`. Only the block's
  shell triples are computed (`ferric_integrals::threeindex::
  eri3_shell_block`), so local-fitting prototypes no longer build the whole
  naux·nao² tensor to slice it.
- **Custom fitting bases.** Every Python `df_j_aux` / `df_k_aux` keyword
  also takes a `BasisSet` object, used as the fitting basis itself (for
  example a trimmed set from `BasisSet.from_bse_json`). The SCF config now
  carries the basis rather than its name (`ferric_scf::FitBasis`), so the
  SCF, gradients, Hessians, response and checkpoints all fit with the same
  set; a checkpoint embeds a set that is not bundled. A `BasisSet` equal to a
  bundled one is that bundled set and gives the identical run. An unknown
  fitting-basis name now raises `ValueError` (CLI: an error naming the key)
  when the input is read, not at the first fit.
- **Open-shell PDEP-RPA from Python.** `run_u_pdep_rpa(mol, basis, aux, *,
  reference="uhf"|"rohf", dm0=None, ...)`: the CLI's open-shell `pdep-rpa`
  (`ferric_rpa::run_u_pdep_rpa`) with `run_pdep_rpa`'s quadrature and
  truncation keywords. `dm0=(D_alpha, D_beta)` starts the reference from the
  caller's converged spin densities (a solution found with another guess);
  the reference-file keywords and `df_j_aux` / `df_k_aux` work as on
  `run_u_gw`. A closed-shell molecule equals `run_pdep_rpa`; OH matches
  PySCF U-RI-RPA.
- **RI-JK references for GW.** `run_gw` / `run_u_gw` take keyword-only
  `df_j_aux` / `df_k_aux` (run_rhf's spellings, checked before the SCF), so
  the reference SCF can be the GW100 harness's RI-JK one and a reference file
  saved from an RI-JK SCF can be read. Unset keeps today's references.

- **Direct RPA excitations.** `run_tddft(..., kernel="hartree")` (alias
  `"drpa"`; `TddftConfig::kernel`): the time-dependent Hartree response,
  `A = de + 2(ia|jb)`, `B = 2(ia|jb)`, no exact exchange and no f_xc, on an HF
  or KS reference, TDA and Casida, closed-shell singlets. Matches PySCF
  (`get_ab` with a zero functional) to 5.3e-6 eV on water and formaldehyde /
  6-31G, HF and PBE. `TddftResult.kernel` reports it.
- **Full (non-Tamm-Dancoff) BSE.** `run_bse_full` (Rust `run_bse_full`): the
  coupled A/B singlet problem on the G0W0@HF quasiparticles of `run_bse_tda`,
  which is unchanged. `BseResult.method` is `"tda"` or `"full"`. Matches an
  independent numpy BSE on the same quasiparticle energies to 1.8e-10 Ha; no
  comparison with a published BSE code, so its certificate is ungraded.
- **BSE on a Kohn-Sham starting point.** `run_bse_tda` and `run_bse_full` take
  `xc=` (e.g. `"pbe0"`, and `scf_ri_j_precision`): G0W0@KS quasiparticle energies
  (the Sigma_x - v_mf shift of `run_gw(xc=)`, exact-exchange part of a hybrid
  included) on the KS orbitals with the RPA screening on the KS energies; Rust
  `run_bse_tda_ks_on` / `run_bse_full_ks_on`. The `xc=None` route is unchanged.
  It is a different approximation from the HF route, not a refinement of it, and
  its certificate is ungraded: the quasiparticle energies match PySCF `gw_ac`
  (1.3e-9 Ha, H2O / cc-pVDZ PBE0) and the spectrum matches an independent numpy
  BSE on the same quasiparticle energies (8e-11 Ha in Omega); no comparison with
  a published BSE code, and one small system.
- **Matrix-free BSE.** `run_bse_tda` and `run_bse_full` take `solver="davidson"`
  (`n_roots`, `davidson_conv_tol`, `davidson_max_iter`; Rust
  `BseSolver::Davidson`, `run_bse_solver_on`): a block Davidson solve for the
  lowest roots that never forms the `(nocc*nvir)^2` matrices. The Coulomb term
  runs through the RI factors and the screened exchange through the same
  factors plus the PDEP modes (`trunc_thresh` truncates them), so memory follows
  `(N_aux + N_pdep) * nmo^2`; the dense `eigh` route (the default) is unchanged.
  The lowest roots and oscillator strengths match the dense solver to 3e-13 Ha
  (TDA and full, HF and PBE0 starting points, truncated and full PDEP, H2O /
  cc-pVDZ). `BseResult` gains `solver`, `iterations` and `residuals`. The
  Davidson solver moved from `ferric-tddft` to `ferric-core` (re-exported from
  `ferric_tddft::davidson`).
- **PCM response in BSE.** `run_bse_tda` and `run_bse_full` take `solvent=`,
  `pcm_solvation`, `pcm_eps_optical`, `pcm_lebedev_order` (as `run_tddft`; Rust
  `BseOptions::pcm`, `BsePcm`): the reference SCF is solvated and the singlet
  IEF-PCM response term of the TDDFT kernel (`2 L^T Q L` in A and B, optical
  dielectric by default) is added to the BSE kernel, dense or `solver="davidson"`.
  The solvent enters nowhere else: the G0W0 self-energy and the screened direct
  term carry none, so this is the exchange-like local-field part of a PCM
  response and not a state-specific PCM-GW/BSE. No BSE+PCM result is compared
  with another code (the certificate says so); the term lowers every TDA root,
  the equilibrium response more than the nonequilibrium one, a unit dielectric
  reproduces the vacuum kernel, and the dense and Davidson routes agree to
  1e-13 Ha. `BseResult.pcm_response_epsilon` reports it.
- **State-specific solvent in BSE.** `run_bse_tda` and `run_bse_full` take
  `pcm_state_specific=True` (Rust `BsePcm::with_state_specific`; needs
  `solvent=`) to put the solvent where the local-field term above leaves it out:
  a diagonal polarisation self-energy shift of every orbital of the window
  (`eps_qp += Z * Sigma_pol`, `Sigma_pol = -r_pp/2` occupied and `+r_pp/2`
  virtual, `r_pp = L_pp^T Q L_pp`; both shrink the gap) and the solvent's
  screening of the electron-hole attraction (`-L^T Q L` on `(ab|ij)` in A and
  `(ib|aj)` in B), at the response dielectric. Before the Z weighting of the
  quasiparticle shifts (the identity is exact for `Z = 1`; the driver applies
  `Z_p` to each orbital's `Sigma_pol` and not to the direct term) they are the
  polarisation energy of the exciton's difference density, which the tests check
  against `1/2 V^T Q V` from the orbital densities to 1e-12 Ha. Dense and
  Davidson routes agree to 1e-14 Ha, the shifts carry one Z per orbital across
  the two response dielectrics, a unit dielectric reproduces the run without it,
  and the equilibrium response shrinks the quasiparticle gap more than the
  nonequilibrium one. The direct term is matrix-free (`Q L_oo`, `L_vv` and, for
  the full problem, `Q L_ov` planes, charged to the memory pool). It is a
  diagonal-in-orbitals approximation: no off-diagonal self-energy, no frequency
  dependence of the solvent response, and the reference's ground-state reaction
  field is not subtracted from the orbital energies it already shifts; no BSE
  result with it is compared with another code and the certificate says so.
  `BseResult.pcm_state_specific` says which model ran.
  `ferric_pcm::tessera_mo_potential_blocks` returns several `(C_l, C_r)` blocks
  in one sweep of the tessera AO matrices, written in place.
- **Full static COHSEX solvent self-energy in BSE.** `pcm_full_self_energy=True`
  (Rust `BsePcm::with_full_self_energy`; needs `pcm_state_specific=True`)
  replaces each orbital's `n = p` polarisation self-energy by the full static
  COHSEX direct sum over the window's orbitals,
  `Sigma_p = (sum_a r_pa - sum_i r_pi) / 2` with `r_pn = L_pn^T Q L_pn`
  (screened exchange plus Coulomb hole). The direct kernel term was already the
  full pair sum and is unchanged. The sums are built in column blocks beside the
  existing planes, and the unit tests rebuild every `r_pn` from an independent
  AO sweep (1e-12 Ha). `BseResult.pcm_full_self_energy` says which ran, and
  the certificate records `pcm-full-cohsex`. There is no solute screening of the
  reaction field, and the Coulomb-hole sum depends on the basis.

### Changed

- **The default Kohn-Sham grid is now 75 x 302 on the SSF partition (was
  75 x 110 on the Becke partition).** Every KS path with no grid set (SCF,
  gradients, Hessians, response, TDDFT; the CLI with no `[dft]` grid keys,
  Python with the `grid_*` keywords `None`) changes in two ways:
  - **Grid:** peak Lebedev order 302 instead of 110, still `nwchem-radial`
    pruned with the 1e-14 weight cut: the class of PySCF's level-3 default.
  - **Partition:** Stratmann-Scuseria-Frisch (SSF) cells instead of Becke's.
    Both use Becke's atomic-size adjustment. SSF cells are exactly zero away
    from their atom, so the grid weights cost about O(atoms) per point: 9x
    faster for 32 waters (96 atoms, 10.7 s to 1.2 s on the default grid,
    18.9 s to 1.8 s on a flat 75 x 302 grid). PySCF with
    `grids.becke_scheme = stratmann` and `radii_adjust =
    becke_atomic_radii_adjust` matches it to 1e-10 Ha.

  **Absolute energies change.** PBE0/def2-SVP, new default minus old default,
  with the part due to the partition alone (on the new grid):

  | System | Atoms | Total shift (uHa) | Partition alone (uHa) | New default's error (uHa) | Old default's error (uHa) |
  |:---|---:|---:|---:|---:|---:|
  | H2O | 3 | -2.5 | +0.1 | -0.1 | +2.4 |
  | (H2O)2 | 6 | +41.4 | +0.0 | +0.9 | -40.5 |
  | Benzene | 12 | +353.7 | +2.6 | +0.0 | -353.7 |
  | n-Butane, anti | 14 | -1067.1 | +12.7 | +47.7 | +1114.8 |
  | n-Butane, gauche | 14 | -536.8 | +4.7 | +22.9 | +559.7 |
  | Aspirin | 21 | -259.0 | +2.0 | +13.9 | +272.9 |
  | (H2O)8 | 24 | -109.2 | +0.7 | -2.8 | +106.4 |
  | Caffeine | 24 | -52.4 | -8.1 | -33.7 | +18.8 |

  Errors are against a flat 150 x 974 grid. The partition alone moves each
  energy by less than the grid's own error (also +1.4 and +2.8 uHa on chains
  of 16 and 32 waters). **Relative energies** move far less than absolute
  ones: from the partition, the water dimer's binding energy by 0.2 uHa and
  butane's gauche-anti gap by 8 uHa (0.005 kcal/mol). The grid matters more:
  that gap reads 211 uHa on the old default, 742 on the new one and 766 on
  the 150 x 974 grid. **Gradients** move by at most
  2.8e-5 Ha/Bohr from the partition (water dimer, benzene, anti butane),
  against 3e-4 to 6e-4 Ha/Bohr between two grids; the analytic SSF
  gradient matches finite differences as the Becke one does (3.5e-7 Ha/Bohr
  at 1e-3 Bohr steps on the water dimer). **Rotational variance** is about
  the same: the energy's spread over five random orientations on the new
  default is 22.5 uHa (Becke) and 26.5 uHa (SSF) for benzene, 0.7 and 0.9 uHa
  for the water dimer. SCF wall time rises 1.4x to 1.8x for the larger grid,
  less the weight savings. The double-hybrid notice now quotes 5.9e-5 Ha
  (B2PLYP) and 4.6e-5 Ha (DSD-PBEP86) as the shift of the default from the
  flat 75 x 110 grid their PySCF validation runs on.

  **To get the old behaviour back**, set the grid and the partition
  explicitly: in Python `grid_angular=110, grid_partition="becke"`; in the
  CLI `[dft] grid_angular = 110` and `grid_partition = "becke"`; in Rust
  `AtomicGridConfig::production_v0()`. Either key alone restores that half.
  `grid_partition` (`"ssf"` | `"becke"`) is new and works on every KS path
  that takes the other grid keys; analysis grids (cDFT populations,
  Hirshfeld volumes) and the VV10 grid stay on the Becke partition.
- **COSX energies are more accurate by default.** The final pass now
  replaces RI-J's fitted Coulomb energy by four-centre J on the converged
  density when J is fitted (RIJCOSX), and its grid is
  `{ radial = 50, angular = 434, prune = "sgx" }` (was 302). On PBE0/def2-SVP
  water chains the RIJCOSX error against exact J and K went from −26.3 to
  −0.02 µHa per water; COSX itself was already +0.03 µHa per water, so the
  error was the Coulomb fit. On eight molecules (HF) the worst final-grid
  error went from 2.5 to 0.44 µHa per atom (butane/def2-SVP −3.4e-5 →
  −6.1e-6 Ha). Cost: one J-only direct build plus +7–9% whole-SCF wall time.
  Both halves are energy-only, like the pass itself; gradients and geometry
  tasks are unchanged. `cosx_final_pass` gains `delta_k` and `delta_j` (the
  two corrections; `delta_j` is `None` without RI-J) in Python and the run
  log. `cosx_final_pass = false` restores the SCF-grid, fitted-J energy.
- **The SCF exit no longer requires the largest density change to be below
  10 × `density_conv`.** It stops on the RMS density change and the energy
  change alone, as NWChem and PySCF do, which saves a Fock build or two per
  SCF: PBE0/def2-SVP (H2O)32 now stops after 10 iterations instead of 12
  (59.6 s to 51.6 s, 4 threads) at the same energy to 1e-10 Eh. The old test is
  available as `[scf] density_max_conv` (library `ScfOptions` /
  `RhfConfig::density_max_conv`); `10 × density_conv` reproduces the old
  gate. Checkpoints written before this change report their gate as
  `10 × density_conv`.

### Performance

- **Direct J/K: low-`l` quartets of segmented bases without libint2.** On
  the unrotated direct walk (segmented bases such as def2-SVP), quartets of
  s and Cartesian p shells with `l1 + l2 + l3 + l4 <= 2` are computed by a
  Rust Obara-Saika kernel from shell-pair data built once per builder
  (`ferric_integrals::seg_kernel`): 3x libint2 per quartet on `(ss|ss)` and
  the one-p classes, 1.6x on `L = 2`. PBE0/def2-SVP, 48-atom water chain,
  exact J/K without the DF pre-stage: 16.5 s to 14.9 s on 4 cores, energy
  unchanged to 1e-10 Ha. Integrals agree with libint2 to `1e-13 |I| + 1e-15`.
  `FERRIC_SEG_KERNEL=off` (or `DirectJK::with_seg_kernel(false)`) restores
  libint2 for every quartet.
- **RI-MP2 / DF: the packed in-core `(P|mn)` build packs in parallel.** The
  lower-triangle packing ran serially; on a 96-atom water chain
  (def2-SVP-RIFIT, 768 bf) the `3c AO (P|mn)` phase drops from 6.3 s to
  3.3 s, bitwise the same tensor.
- **The Linux wheel's OpenBLAS runs AVX-512 kernels on CPUs that have them.**
  It is built with runtime dispatch between two kernel sets, Haswell (AVX2)
  and SkylakeX (AVX-512), the list NumPy and SciPy ship; before, it ran the
  Haswell set on every CPU. On a 4-core AVX-512 Xeon, RI-MP2 on a 48-atom
  water chain takes 7.4 s instead of 9.5 s, with the same energy. AMD Zen 4
  executes AVX-512 at AVX2 width, so expect little change there (not
  measured). The minimum CPU is unchanged (AVX2 and FMA). Do not set
  `OPENBLAS_CORETYPE=Haswell` on an AMD CPU with AVX-512 (Zen 4 or later):
  the AVX2 set's DGEMM crashed on some Zen 4 and Zen 5 CI hosts, while the
  set the library picks by itself passed on all of them. The bundled OpenBLAS
  0.3.27 also carries a backport of OpenBLAS #6235 (threaded SYRK and POTRF
  wrote past their work area for large N), and AMD Excavator CPUs keep the
  Haswell set (without a patch the new dispatch would give them the SSE3
  Prescott set).

### Fixed

- `ferric.localize` and `jacobi_localize` no longer fail to converge where the pair sweeps creep, such as
  among the inner orbitals of chlorine (chloromethane, Pipek-Mezey: 6822 sweeps needed, 500 allowed).
  Edmiston-Ruedenberg failed this way on every molecule with sulfur or chlorine tried. When the sweeps
  run out, the second-order finish that Foster-Boys had now runs for every scheme. Runs whose sweeps
  converged before are unchanged, apart from rounding for intrinsic bond orbitals at `power=4`, whose
  pair angle is computed without cancellation: nearly identical core orbitals used to make it noise.
  A `max_sweeps` too small to converge is therefore no longer an error by itself.
- Vibrational frequencies of a nearly linear molecule (HCN or CO2 from a force
  field or an optimizer) no longer fail with "translation/rotation subspace has
  rank 6, expected 5" when the molecule lies along no Cartesian axis.
- **Degenerate EOM-CCSD roots could return one eigenvector twice.** A degenerate pair that LAPACK reported as
  complex with a rounding-sized imaginary part gave both roots the same vector (`r1`, `r2`). Energies were
  unaffected.
- **RHF and UHF no longer accept a state that does not fill its lowest orbitals.** With H2 stretched to 8-12 Å,
  both electrons could end up on one atom and the result was returned as converged, up to 0.37 Ha above the
  RHF energy, with only a printed warning. Such a state is now refused; the SCF restarts from the average of
  the two densities it was alternating between, and reports non-convergence if that does not help. Runs that used
  to finish with the "not a stationary point" warning may now report that they did not converge.
  The convergence report counts the refusals and names `aufbau_occupation` as the unmet criterion. Occupations the
  caller chose (MOM, smearing, fractional occupation, `irrep_nelec`, also per spin) are not checked.
- **CAS-CI and CASSCF return the lowest root of their `(n_alpha, n_beta)`
  sector.** The CI solve started from the lowest determinant only and could
  converge to a higher state of that determinant's symmetry without a sign of
  it. CASSCF(4,4)/6-31G of square cyclobutadiene gave the triplet,
  -153.62220796 Ha, or the singlet, -153.64245821 Ha, depending on how the
  molecule was turned; it now gives the singlet. A second solve that also starts
  from a dense vector looks for a lower root. CASSCF makes this check at its
  first and at its converged orbitals and follows the root in between; if the
  last check finds a lower root, the optimization goes on with it. SC-NEVPT2 and
  selected CI check in the same way. Selected CI returns the lowest state of its
  final space; determinants that never couple to its reference, such as those of
  another symmetry, still do not enter that space. The CASSCF certificate records
  how often the state changed, and the warning of an unconverged run says so
  (Python `CasScfResult.root_changes`).
- **Open-shell OO-MP2 no longer stops after the SCF at a budget its first check
  admitted.** It runs from the least budget the check accepts, which is smaller
  than the least one that used to finish. `eri = "incore"` can still stop there.
- **A tensor placement narrowed by a small set budget is recorded as that**, not
  as "changed by live memory".
- **`ferric.mlip.frames` converts ASE `Atoms` from ASE's unit constants to
  ferric's.**
- **RPAx takes the memory it is charged.** Beside the stored matrices, a run held
  19 matrices of the size of the excitation space and was charged for 10. It now
  frees each one after its last use, holds 8 and is charged for 8, so an `rpax`
  run needs a smaller budget than before. Energies are unchanged. In Rust,
  `RingProblem::energies_within` (SOSEX, SO1, SO2, RPAx-I, RPAx-II, RPAX2) now
  charges the stored matrices too, so its smallest budget is larger.
- **Open-shell RPAx no longer refuses radicals because of fitting error or SCF
  noise.** `A - B` and `A + B` of a UHF reference both have zero modes (the spin
  rotation of every radical, the pi hole of OH), and the run was refused or not
  by the sign of a 1e-5 Eh error in them. Eigenvalues within 1e-4 Eh of zero are
  now set to exactly zero in both matrices; the run prints, and the results
  carry, how many, how large and their overlap. OH/STO-3G and NH2/cc-pVDZ with
  cc-pvdz-ri now run. Energies that existed before move by at most 0.3 uEh. An
  eigenvalue below -1e-4 Eh is still refused as an instability.
- **SO2 and SO1 are refused where they have no unique value.** When `A - B` and
  `A + B` of the channel they use share a zero mode, its amplitude depends on how
  the zero is reached: SO2 of OH/STO-3G spans 47 mEh. The refusal says so. dRPA,
  SOSEX, RPAx, RPAx-I, RPAx-II and RPAX2 are not affected.
- **Open-shell SCF with fitted exchange on a GPU: the exchange tensor keeps its
  f64 copy.** The build for the starting guess ran outside the mixed-precision
  ladder and uploaded the tensor in f32 only, so the ladder's f64 exchange builds
  could not use the device. Converged energies are unchanged to rounding.

- **A failed write of a scratch file stops the run.** An error while the
  written pages of a disk-backed tensor went to disk (a full disk, an I/O
  error) was ignored, and the lost rows then read back as zeros, so the run
  went on with a wrong tensor. The first such error is now kept and returned by
  every later read and write of that file and by the call that ends its write
  phase. Linux only: elsewhere the pages are not written back explicitly.

- **RI-K with nearby auxiliary fits (`[scf] ri_k_local_aux`): tight memory no
  longer changes the fit in open-shell runs.** Making room for one spin's
  metric factors threw away the other spin's fitting domains too, and the next
  build chose new ones from the density of that iteration. Only the factors go
  now. The option is off by default.

- **GW with a frozen core on Kohn–Sham orbitals.** The shift Σx − v_xc took
  the exchange self-energy Σx from the active orbitals only and v_xc from the
  whole density, so the exchange with the core was missing. G0W0, evGW₀, evGW
  and COHSEX quasiparticle energies with `frozen_core > 0` on a DFT reference
  (closed shell, open shell and MPI) were too high: in the references for
  cc-pVDZ with the O 1s frozen, by 0.73 eV on the HOMO and 0.39 eV on the LUMO
  of water with G0W0@PBE, 0.76 and 0.36 eV with G0W0@PBE0, and by 0.70 eV on
  the α HOMO of OH with U-G0W0@UKS/PBE. Recompute such numbers. Results on
  Hartree–Fock orbitals, which have no such shift, and all-electron results
  were right and do not change. Σx now sums every occupied orbital; the core
  stays frozen in the polarizability, W and Σc.
- **Reported Σx with a frozen core.** `GwResult.sigma_x`, `UGwResult.sigma_x_a`
  and `sigma_x_b`, and the Σx column of the CLI table now include the exchange
  with the frozen orbitals on every reference, Hartree–Fock too, where they
  held the active orbitals' part (0.030 Ha short on the HOMO of water /
  cc-pVDZ). In Rust, `sigma_x_diag` returns a `Result` and refuses a tensor
  from `build_full_b` with a frozen core; use `build_window_b`.
- **BSE with a frozen core.** `run_bse_tda`, `run_bse_full` and the CLI
  `"bse-tda"` kind stopped with "qp_mos index 0 is in the frozen-core block"
  whenever `frozen_core > 0`; they now run, with `xc=` as well. The frozen
  orbitals are absent from W, from the self-energy sum and from the `(ia)`
  space, and get no quasiparticle energy: `BseResult.eps_qp[p]` is orbital
  `frozen_core + p`. Compared with an independent numpy BSE for water /
  cc-pVDZ with the O 1s frozen, TDA and full, on HF and PBE orbitals. In Rust
  a `PdepRpaConfig::frozen_core` that differs from the BSE's is refused.
- **Local correlation on π systems: Boys localization no longer stops at 200
  sweeps.** Local MP2, OP-MP3, dRPA and LinLCCD failed with "Boys
  localization did not converge in 200 sweeps" when a soft direction made the
  Jacobi sweeps creep (valence virtuals of the pyrazine dimer, aug-cc-pVDZ).
  Runs that miss the sweep limit are now finished by the second-order solver
  the λ-Boys occupieds use, and the result is checked to be a maximum. Runs
  whose sweeps converge are unchanged bit for bit. The Boys-screened RPA
  intermediates use the same solver, and Python has it as
  `boys_localize_with`.
- **Local correlation runs on ECP basis sets.** Local MP2, OP-MP3, LinLCCD
  and dRPA refused atoms with an effective core potential; the minimal basis
  behind their valence virtuals now leaves out the core the potential
  replaces (elements up to Xe).
- **Calculations in several Python threads no longer hang or crash.** At
  the default BLAS settings two calculations running at once could wait for
  ever, or crash, in OpenBLAS's worker pool: ferric stopped the pool after
  each serial section, while the other calculation could still be using it,
  and two threads could resize it at the same time. The pool now stays up,
  its idle workers sleep soon after each serial section, and resizes take
  turns. On Windows ferric now always runs OpenBLAS at one thread,
  because OpenBLAS's own thread server hangs or crashes there with two
  callers; serial sections are slower for it.
- **Open-shell SCF that stalls under DIIS now turns on a level shift.** A
  default UHF/UKS run whose DIIS error stops falling (the running minimum of
  `err_max` over five iterations not below 0.9x that of the five before)
  shifts the virtual orbitals by 0.5 Eh for the rest of the solve, ramped
  down with `err_max` like `level_shift`, so the converged state is the
  unshifted one. A PBE0/def2-SVP (H2O)32+ chain did not converge in 200
  iterations and now converges in 128. A run whose DIIS error keeps falling
  is unchanged; one that stalls and recovers by itself can take a few more
  iterations ((H2O)16+: 65 to 69, same energy). It stays off when the input
  sets its own aid (`level_shift`, `soscf`, `trah_trigger`, MOM, smearing,
  fractional occupation), and for cDFT, symmetry-blocked and periodic runs.
  An explicit `level_shift = 0` switches it off.

- **The auto memory budget under a cgroup-v1 limit ignored the cgroup's other
  processes.** It read the static `memory.limit_in_bytes`, so a job sharing a
  v1 cgroup with others budgeted 0.8 x the whole limit (or of the host's
  `MemAvailable`, which counts memory the cgroup cannot give) and could be
  killed by the cgroup's OOM killer. The v1 branch now walks the cgroup and its
  ancestors like the v2 one: the room is the limit less what the others hold,
  less page cache that is not inactive. An explicit `memory_budget_gb` /
  `[memory] budget_gb` / `FERRIC_MEM_BUDGET_GB` is unchanged.
- **A cgroup with no room left got the 2 GiB fallback budget.** A detected
  reading of zero (v1 or v2: neighbours filled the cgroup) was treated as a
  failed detection. The auto budget is now floored at 256 MiB
  (`MIN_AUTO_BUDGET_BYTES`) instead, so budget-aware code batches or refuses
  rather than planning for memory the cgroup does not have. The 2 GiB fallback
  is kept for detection that fails outright.
- **Freed heap outlived a Python call.** glibc keeps freed blocks below its
  mmap threshold (the XC grid's AO batches, per-build scratch) in its arenas,
  and with an explicit `memory_budget_gb` no budget gate trimmed them, so the
  next `run_*` call in the same process held them beside its own budget
  (C12H26 wB97X/def2-SVP at `memory_budget_gb=4`: peak 1.54 GB, then 2.20 GB).
  Closing the outermost memory-pool scope (the end of each Python entry point)
  now hands the free heap back (`malloc_trim`, ~50 ms per GB).

### Changed

- **A Kohn-Sham DF-guess pre-stage integrates XC on a coarse 50 x 110 grid.**

## [0.1.0rc13] - 2026-12-08

Everything merged since 0.1.0rc12 (2026-11-16), by pull request.

### Added

- **Molecular dynamics.** Ab initio (AIMD) and force-field (FFMD) dynamics
  (#672).
- **Excited states.** ADC(2) (#764). TDDFT in fixed point charges and in
  IEF-PCM (linear-response PCM), state character analysis, and SRSH-PBE
  (#756, #758).
- **RPA with exchange.** SOSEX, RPAx-I, RPAx-II, RPAX2, SO1 and SO2 in
  `ferric-rpa` (#763).
- **ω-RI fits.** ω-RI-MP2, ω-RI-CDD-(SOS-)MP2 and ω-RI RPA (#688).
- **Coupled cluster.** Opt-in frozen natural orbitals for CCSD(T) with a
  ΔMP2 correction (#735).
- **Local correlation.** Local OP-MP3 on the local-MP2 maps (#674). MPI for
  the integral-direct local MP2 (#712).
- **Attenuated MP2 gradients.** Analytic gradients, `optimize` and
  `frequencies` for terfc-attenuated RI-MP2 (closed and open shell) and
  SCS-MP2(2terfc) (#669).
- **Periodic systems.** Cell relaxation driven by the analytic stress
  (`[optimize] cell`, #733). Gamma-point stress in the CLI (#728).
  Derivatives for range-separated hybrids, open-shell TPSS, wB97X, ROKS
  meta-GGA and hybrid meta-GGAs (SCAN0, TPSSh), plus LC-TMLYP, and M06-2X
  and r2SCAN0 energies (#729, #732). k-point ROKS meta-GGA force and stress,
  and the k-MP2 q=0 head (#679).
- **MPI.** SCF, KS-DFT, RI-MP2 and local MP2 distributed over ranks (#726).
- **GPU.** SCF on NVIDIA cuEST: `[gpu] backend = "cuest"` for RHF, UHF, RKS
  and UKS energies, validated on an RTX 3080 Ti (#720, #723).
- **Python method-development layer.** Solvers, tensor contraction,
  `ferric.mo`, streamed density fitting, general J/K, compiled tensor
  programs and MPI (#727).
- **Python bindings.** X2C correlated drivers, wB97X-L-V, more result
  getters and shipped type stubs (#721). An in-process SCF progress hook,
  `ferric.on_progress` (#761). `ferric.mlip` training-data export (#675). A
  QCSchema properties driver, with `calcinfo_nbasis` for every method
  (#678). An exception hierarchy rooted in the existing classes (#700).
- **Reference files.** `[scf] save_reference` / `read_reference` for the
  correlated reference SCF (#711), from Python too (#713). The keywords are
  also wired on `run_tddft`, `run_u_gw`, `run_omega_ri` and `run_gw` with a
  KS reference (#762).
- **SCF options.** `[scf] jk_digest`, a bra-pair-local digest for the direct
  J/K builders (#717, #718), and `[scf] gc_kernel`, a shared-primitive
  kernel for generally contracted shells (#719).

### Changed

- **CASSCF follows instabilities by default** (`[cas] stability = "follow"`;
  `check` and `off` opt out). It costs 1.1x to 6x the unchecked time, and up
  to 18x when a saddle is followed (#762).
- **The memory budget is the pool.** An SCF under a budget that is too small
  refuses first with a typed error. When the pool cannot hold a tensor's
  in-core tier, the run takes the smaller tier (packed or spilled) and
  proceeds (#762).
- **Pair-major RI-JK is the default**, and exact J/K runs pre-stage a
  density-fitted guess (#722). Geometry drivers pre-stage it too; LinK
  builds incremental density-difference exchange; `gc_kernel` defaults to
  `auto` (#762).
- **Local MP2 defaults.** The in-core Fock screen and λ-Boys localization
  are on by default (#670, #671). The integral-direct path is aux-major by
  default, batches its pair fits and skips pairs provably for attenuated
  operators (#716).
- **`run_tddft(solvent=..., read_reference=...)` together is refused**
  (#762). `[cosmo]` under `tda` / `tddft` is refused (#757). A PCM response
  on a reference converged in a different solvent is refused; the SCF result
  records its solvent (#759).
- **The pure-functional k-point force builds only the q=0 fit class**
  (#762).
- **Wheels.** One abi3 wheel per platform and variant, smoke-tested on
  CPython 3.10 to 3.13 (#677). The PyPI wheel is back under the 100 MiB cap
  (#715).
- **Result and input classes are frozen**, SCF results are shared rather
  than copied, and serialization has an explicit schema (#697, #702).
- **One SCF options lowering** serves the CLI and every Python SCF entry
  point, which closes keyword drift between them (#676, #681, #690).
- **CLI run functions return errors**; the process exits only at the top
  (#698).
- **A GitHub release carries the tag's changelog section.** The release
  notes gain a "Changes" part, taken from this file by
  `scripts/release_notes.py`, ahead of the file list and the libint2 source
  links. The sdist and Linux wheel builds run the same script first on a tag,
  so a release with no dated section fails before anything is published
  (#765).

### Performance

Same box, before and after (#762 unless a number names another pull
request):

| Case | Before | After |
|---|---|---|
| UHF Newton + stability | 64.1 s | 10.7 s |
| G0W0 | 5.43 s | 1.51 s |
| LinK, C12/cc-pVDZ | 87.6 s | 34.7 s |
| CAM-B3LYP at 1.24 GiB, C12 | 103 to 140 s | 18.5 s |
| Gamma-point PBE, water | 2.4 s | 0.7 s |
| k-point PBE cell-relax step, 2x2x2 | 147.5 s | 58.9 s |
| COSMO, butane RHF | 48.7 to 51.5 s | 2.96 to 3.12 s |
| Thole embedding, water + 300 sites | 3.19 to 3.38 s | 1.45 to 1.56 s |
| Open-shell TDDFT, hexyl TDA PBE | 60.7 to 65.6 s | 7.6 to 13.1 s |
| RI-MP2 gradient, octane | 37.3 to 45.0 s | 24.7 to 25.7 s |
| CASSCF(8,8) water, 6 threads | 13.3 to 13.9 s | 2.18 to 2.25 s |

- Direct J/K rotates generally contracted columns: 2.2x to 2.4x per build
  on cc-pVXZ (#709), extended to response, stability, CPHF and gradients
  (#714).
- DF-K dresses with a certified Cholesky factor of the metric (#705).
- A term-list kernel for the terf / terfc three-centre integrals and their
  derivatives (#669).
- The KS gradient screens exact zeros of the Becke weight derivative (#707).
- **One-electron setup skips far shell pairs.** `overlap`, `kinetic`,
  `nuclear` and `nuclear_with_external` bound each shell pair's block
  (`ferric_integrals::pair_screen`) and skip pairs under `1e-30`; libint2's
  one-body engine screens nothing, so `V` was `N^3` (about 3.0 in the measured
  exponent). On linear alkanes in def2-SVP, `V` at C128 (3082 functions) goes
  from 26.4 s to 3.2 s, exponent 3.0 to 2.1. Kept blocks are bit-identical.
  `*_with_threshold` variants take the threshold (`0.0` = unscreened). The
  default is far below the engines' `1e-14` because any cutoff decouples atoms
  beyond some distance: at `1e-14`, H2 in STO-3G at 11 Å lost all coupling and
  RHF fell to a localized ionic state. At `1e-30` that happens beyond about
  15 Å in minimal bases.

### Fixed

- **Python correlated drivers did not apply the basis set's ECP**, which
  gave wrong answers on ECP elements (#682). Hirshfeld and MBD on ECP atoms
  are fixed too (#696).
- **terf long-range integrals** (#670).
- **EDIIS** -1/4 factor and the Thole same-molecule exclusion are corrected
  (#683).
- **A NaN in local correlation** (#674), and a Schwarz cut that was wrong
  for diffuse basis sets in integral-direct local MP2 (#716).
- **Property bindings panicked** on mismatched results (#696).
- **The DF memory tier was admitted on the budget alone** and then refused
  by the pool, which could leave a free-atom guess block zero under a tiny
  budget. Direct J/K admission was not monotone in the pool size (#762).
- **The DF gradient used an explicit inverse of the metric**, which made
  finite-difference Hessians 100x worse; it is now a triangular solve
  (#762).
- **Grid evaluators panicked on shells above g** (#762).
- **CASSCF from a symmetric start** returned a saddle or the minimum
  depending on round-off (#762).
- **Four MPI hazards** where one rank could fail before a collective call
  (Hessian, CPHF block, frequencies, Python multi-density J/K) (#762).
- **Run logs were truncated on rerun**, NPZ and cube exports were not
  atomic, and `FERRIC_DF_LAYOUT` was missing from the SCF checkpoint
  identity (#762).
- **Memory under- and over-charges** in RPA, GW, properties, dispersion,
  local MP2 and the RI-MP2 gradient (#706, #762), and a DFT heap-budget
  error (#722).
- **A fitted functional's parameters were dropped on an omega override**
  (#757).
- **The release PDF of the book builds** (#668).
