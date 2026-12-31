# Shared intermediates across the two kernels {#shared-intermediates}

<!-- status: edit; registry: rs-mp2-rpa -->

The expensive step of both kernels is the same: transforming the
three-index integrals of one operator to the occupied–virtual block and
dressing them with the metric. MP2 and the dRPA then read the same tensor.
The driver builds it once per operator and hands it to both kernels. This
section describes that sharing, the memory it costs, and the tests that pin
it.

| Symbol | Meaning | Code name |
|---|---|---|
| $\tilde B^P_{ia}[v]$ | metric-dressed three-index tensor of operator $v$, $\tilde{\mathbf B} = \mathbf F\,(Q|ia)_v$ with $\mathbf F\mathbf V_v\mathbf F^{\mathsf T} = \mathbf 1$ | `RpaIntermediates::{b_ov,v_inv_sqrt}` |
| $N_{\mathrm{aux}}, n_o, n_v$ | auxiliary functions, active occupied, virtual orbitals | `naux`, `nocc`, `nvir` |

| Function | Role |
|---|---|
| `ferric-mo/src/intermediates.rs::compute_rpa_intermediates` | builds $\tilde{\mathbf B}[v]$: the aux-blocked $(Q|ia)_v$ transform and the metric factor of section @sec:two-formulations-code |
| `ferric-mp2/src/rimp2.rs::spin_components_from_b_ov` | $E_{\mathrm{OS}}[v]$, $E_{\mathrm{SS}}[v]$ from $(ia|jb)_v = \sum_P\tilde B^P_{ia}\tilde B^P_{jb}$ |
| `ferric-rpa/src/lib.rs::run_pdep_rpa_from_intermediates` | $E_{\mathrm{dRPA}}[v]$ from the dielectric matrix (@eq:drpa-three-ways-3) built on the same $\tilde{\mathbf B}$ |

## One transform per operator, and the ω-independent stage {#shared-intermediates-transform-per-operator-omega}

The driver (`rs_mp2_lr_rpa_scan`; `rs_mp2_lr_rpa` is its one-point case)
builds each operator's tensor once and hands it to every kernel that needs
that operator. Every term of (@eq:two-formulations-1) and
(@eq:two-formulations-2) is a functional of one operator's integrals, and
the Coulomb operator does not depend on $\omega$, so the Coulomb tensor is
built once per run, not once per point.

| Stage | Tensor | Used for | Built |
|---|---|---|---|
| ω-independent | $\tilde{\mathbf B}[\mathrm C]$ | $E_{\mathrm{MP2}}[v]$; $E_{\mathrm{dRPA}}[v]$ only when `mixed-rings` is requested | once per run |
| per ω, long range (erf only) | $\tilde{\mathbf B}[\mathrm{lr}]$ | $E_{\mathrm{OS}}[\mathrm{lr}]$ always; $E_{\mathrm{dRPA}}[\mathrm{lr}]$ only when `lr-rings` is requested | once per ω |
| per ω, short range | $\tilde{\mathbf B}[\mathrm{sr}]$ | spin components always; $E_{\mathrm{dRPA}}[\mathrm{sr}]$ only when `mixed-rings` is requested | once per ω |

A run over $n_\omega$ points therefore performs $1 + 2n_\omega$ transforms,
whether it asks for one formulation or both. With the terf attenuator it
performs $1 + n_\omega$: the long range is $\tilde{\mathbf B}[\mathrm C]$ and
$\tilde{\mathbf B}[\mathrm{sr}]$ with signature $(+,-)$
(section @sec:factorization-and-metric-signed), so the Coulomb tensor stays
resident for the whole run and no terf tensor is built. Both formulations at one
$\omega$ share the per-ω tensors.

Sharing changes no number: the MP2 components and the dRPA energy of an
operator see the same fitted integrals whether or not the tensor is shared.
That is also why the second-order cancellation of section @sec:cross-term-rule holds for
any fit: $2E_{\mathrm{OS}}[v]$ and the second-order ring of $E_{\mathrm{dRPA}}[v]$
are built from one $\tilde{\mathbf B}[v]$.

| Test | What it pins |
|---|---|
| `mixed_rings_fusion_is_bit_identical` (`crates/ferric-rpa/src/rs_mp2_rpa.rs`) | the `mixed-rings` energy for H2 at $\omega = 0.42$ Bohr⁻¹ from independent `ri_mp2_spin_components` and `run_pdep_rpa` calls agrees with the shared path to $10^{-10}$ Ha (the name says bit-identical; the assertion is the $10^{-10}$ bar) |
| `scan_is_bitwise_the_single_omega_calls_{water,water_dimer,terf}` (`crates/ferric-rpa/tests/rs_mp2_rpa_scan.rs`) | every field of every scan point equals a separate single-ω call, bit for bit, for both formulations, erf and terf |
| `t_carries_the_independently_computed_coulomb_drpa` (same file) | the once-built Coulomb dRPA of `mixed-rings` equals an independent `run_pdep_rpa` / `ri_mp2_spin_components` evaluation |

## Memory {#shared-intermediates-memory}

Each tensor lives in its own block and is dropped before the next is
built, so at most one $\tilde{\mathbf B}$ is resident at a time, for any
number of $\omega$ points (two with terf: the held Coulomb tensor and the
current terfc one). With an open-shell reference each operator's tensor is a
pair, one per spin, on the tensor store (below). Each closed-shell operator's set runs three phases on top
of the planes it keeps throughout, the metric buffers and one
$\tilde{\mathbf B}$:

| Phase | Holds besides the persistent planes | Code |
|---|---|---|
| build | the AO tensor $(Q|\mu\nu)_v$ at its storage tier, and one stream chunk | `compute_rpa_intermediates` |
| spin | the per-worker $n_o n_v^2$ pair blocks | `spin_components_from_b_ov` |
| dRPA | the per-worker frequency scratch, and the static eigensolve planes only on the eigenbasis route (a truncating threshold, the Laplace or Boys-screened $\chi_0$) | `energy_from_intermediates_panelled` |

The AO tensor is dropped when $\tilde{\mathbf B}$ is built, before the
other two phases. The pre-flight charge is the persistent planes plus the
largest phase:

$$ \texttt{scan\_peak\_bytes}(\text{shape}, n_\omega, b) = P + \max(\text{build}, \text{spin}, \text{dRPA}) \quad \text{for all } n_\omega. \label{eq:shared-intermediates-1} $$

The AO tensor takes the tier `ThreeIndexSource::build` picks at the budget
$b - P - \text{chunk}$, and the driver hands the build that budget. The
tier is in core when the tensor fits, the packed triangle when that fits,
and a disk spill (two blocks resident) otherwise. The charge is the tier's
resident bytes, so a run whose in-core tensor does not fit is admitted and
spills. The tier is the same for every operator, every $\omega$ and both
formulations, since they share one shape.

With terf, `ferric-rpa/src/budget.rs::with_signed_lr` adds the held Coulomb tensor to $P$
(and re-plans the AO tier at the smaller budget left), and charges the
signed log-determinant's per-worker scratch, a $2N_{\mathrm{aux}}$-row panel
and a $(2N_{\mathrm{aux}})^2$ matrix, as its own phase: it forms no static
eigenbasis, so the eigensolve planes are not beside it. `scan_peak_bytes`
takes no configuration: it charges the default one (erf, nothing truncated,
so the dRPA runs on the aux-basis log-det route and holds no eigensolve
planes) and leaves terf out; `scan_charge_for` and the driver charge the
configuration they run.

Under a set budget (a config field, a kwarg or `FERRIC_MEM_BUDGET_GB`; an
auto-detected one leaves the loops at full width) the frequency panel is
sized against what the budget leaves beside the planes resident through the
dRPA, not against the whole budget
(`ferric-rpa/src/budget.rs::panel_budget_beside`, which hands the loop an
allowance for its per-worker scratch alone): $P$, the held Coulomb tensor
with terf, and the eigensolve planes for the eigenbasis loop; $P$ and the
held tensor for the signed loop. Sizing it against the whole budget put a
panelled run's charge at the budget plus those planes, so every run that
needed a narrower panel was refused. The driver hands each loop the
allowance it charged. When the planes alone reach the budget the driver
refuses before any allocation and names them (`check_scan_resident`).

With an open-shell reference the plan is
`ferric-rpa/src/u_b_ov_store.rs::UStorePlan`. It charges both spins' factors
at the tier each takes (memory, disk or recomputed; with terf the held Coulomb
pair leaves memory first) and beside them the largest of three stages: the
fill (the metric and its factor, one MO chunk, the AO source at what is left),
the pair loop (one worker's $g_i$, more when they fit), and the dRPA (one
matrix per frequency of a batch, $(2N_{\mathrm{aux}})^2$ for a signed factor,
and the scaled panels). A PDEP-truncated or GPU run keeps the dense
factors and the phase charge of `ferric-rpa/src/budget.rs::scan_charge_unrestricted`, whose
eigenbasis loop runs at full width. The scan's dRPA calls run with `need_inv_dielectric_freq` and
`run_diagnostics` off: both are side outputs the scan never reports.

Known gaps, recorded as follow-ups: the per-frequency `eigvalsh_dc` copy and
workspace (about $m^2$ per worker) of the dense and Laplace eigenvalue loops
is not in the frequency scratch charge; and the full-basis RI-dRPA
diagnostic (`diagnostics::ri_drpa_energy`, `run_diagnostics = true` on the
PDEP-RPA, energy-route and MPI drivers) sizes its workers against the whole
resolved budget, not what the run's resident planes leave. On the RI-J side,
the f32 conversion of a raw tensor that is not held counts no stream
buffers: the spill read-ahead or recompute block of `for_each_packed_block`
is soft-charged and sized by the source's own block, and an upper bound
independent of the source would decline f32 on the dress-first route.

| Test | What it pins |
|---|---|
| `preflight_estimate_is_independent_of_the_number_of_points` (`crates/ferric-rpa/tests/rs_mp2_rpa_scan.rs`) | (@eq:shared-intermediates-1) at 1, 5 and 50 points; the estimate covers the build and dRPA phases and is tensor-sized |
| `the_charge_follows_the_tier_the_build_takes` (`crates/ferric-rpa/tests/rs_mp2_rpa_spill_tier.rs`) | in core, packed and spill are each reachable on the water dimer, each charge fits its budget, the build takes the planned tier, and the run is admitted |
| `panel_is_sized_beside_the_resident_planes`, `resident_planes_over_budget_refuse_clearly`, `an_environment_budget_sizes_the_panel`, `open_shell_charge_is_full_width_and_signed_panel_is_sized_beside` (`crates/ferric-rpa/src/rs_mp2_rpa.rs`) | a budget the whole-budget panel overshoots fits with the panel sized beside the planes (erf and terf); an ample budget keeps the full width and the same charge; planes at or over the budget refuse with the parts named (the held terf tensor included); an environment budget narrows the panel and an auto-detected one does not; the open-shell charge is full width and its signed panel fits its allowance |
| `rs_mp2_rpa_energies_do_not_depend_on_the_budget` (`crates/ferric-rpa/tests/rs_mp2_rpa_budget_independence.rs`) | on one reference, every energy of both formulations at budgets down to the smallest admitted one (narrowed panel, packed or spilled AO tier) agrees with the ample run to $10^{-10}$ Ha |
| `ample_budget_is_bitwise_the_in_core_path` (same file) | at an ample budget both formulations equal the public pieces called at the full budget, bit for bit |
| `packed_and_spilled_match_in_core_within_the_reduction_order_bar` (same file) | both formulations at two $\omega$ agree with the in-core run within a bar derived from the summation order of the $\tilde{\mathbf B}$ stream |

Only the summation order of $\tilde{\mathbf B} = \mathbf F\,(Q|ia)$ depends
on the tier. Two orders of a floating-point sum of $n$ terms $x_k$ differ by
at most $2\gamma_n\sum_k|x_k|$, with $\gamma_n = n\mathbf u/(1 - n\mathbf u)$
and $\mathbf u$ the unit round-off, so elementwise

$$ |\delta\tilde{\mathbf B}| \le 2\gamma_{N_{\mathrm{aux}}}\,|\mathbf F|\,|(Q|ia)| . $$

The energy bar of `packed_and_spilled_match_in_core_within_the_reduction_order_bar`,
for both formulations, is derived from this bound.

The check runs before any large allocation, so a job whose budget does not
fit even a spilled tensor is refused at the start rather than killed part
way.

After each tensor is built, `warn_if_rss_over` compares the resident memory
with the budget and prints one line if it is more than 10% over. It never
stops the run.

## Known limits (2026-11-17)

- The fusion test covers `mixed-rings` on H2 only. The scan tests compare
  both formulations with separate single-$\omega$ calls bit for bit, and
  `crates/ferric-rpa/tests/validation_rs_mp2_rpa.rs` compares every
  `lr-rings` component with a numpy assembly, but no test compares its shared path with
  independent `ri_mp2_spin_components` and `run_pdep_rpa` calls inside
  ferric.
- With erf, `lr-rings` builds the short-range tensor only for the reported
  `e_sr_mp2` and `e_corr_split`, and `mixed-rings` builds the long-range
  one only for `e_lr_mp2` and `e_dmp2_lr`. Neither enters the returned
  energy. With terf the terfc tensor enters both energies, and no
  long-range tensor is built.

## Sources

| Source | Used for |
|---|---|
| `crates/ferric-rpa/src/rs_mp2_rpa.rs::{scan_impl,scan_peak_bytes}`, the comments at the pre-flight gate and at `inter_of` | @sec:shared-intermediates-transform-per-operator-omega, @sec:shared-intermediates-memory |
| `crates/ferric-rpa/src/budget.rs::scan_charge`, `crates/ferric-integrals/src/three_index_source.rs::planned_residency` | @sec:shared-intermediates-memory |
| `crates/ferric-mo/src/intermediates.rs::RpaIntermediates` | the tensor and its metric factor |
| tests named above | the anchors |
