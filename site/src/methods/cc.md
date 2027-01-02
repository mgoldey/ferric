# Coupled cluster

"RI-CC" here means the two-electron integrals in the amplitude equations come
from density fitting (three-centre B tensors from an RI auxiliary basis), not
from exact four-centre integrals. Everything below needs an orbital basis and
an RI auxiliary basis. Formal cost is O(N⁶) for CCSD and O(N⁷) for (T).

## CCSD and CCSD(T)

**What it is.** RI-CCSD and the perturbative triples correction (T), in two
implementations:

- **Spin-adapted, closed shell** (`ccsd_closed_shell`, `ccsd_t_closed_shell`):
  amplitudes over spatial orbitals, the algorithm PySCF's `cc.CCSD` uses. This
  is what both the CLI and Python run for an RHF reference. Its VVVV block is
  16× smaller than the spin-orbital one; measured about 8–10× faster than the
  spin-orbital CCSD at cc-pVDZ, and the (T) step 8.7–41× faster (H2O/aug-cc-pVDZ
  and ethane/cc-pVDZ, 12 threads). The (T) loop runs over virtual triples
  a ≤ b ≤ c with [n<sub>o</sub>,n<sub>o</sub>,n<sub>o</sub>] blocks, as PySCF's
  `ccsd_t.c` does. Measured 2026-11-14, 12 threads, 3 interleaved runs each:
  the (T) loop takes 6.2–6.8 s on butane/cc-pVDZ and 86–93 s on hexane/cc-pVDZ.
  PySCF 2.13 takes 9.4 s and 110 s for the same (T) step on the same machine.
- **Spin-orbital** (`ccsd`, `ccsd_t`): built from the same RHF spatial
  orbitals and kept as the cross-check of the spin-adapted solvers. The
  library also feeds it UHF spin orbitals (`ccsd_uhf_spin_orbital`,
  `ccsd_t_uhf_spin_orbital`) as the cross-check of the spin-blocked solvers
  below; no CLI kind runs it. Its (T) streams one occupied triple at a time,
  so memory is O(n<sub>o</sub>·n<sub>v</sub>³)-class rather than the dense
  six-index tensor.
- **Spin-blocked, UHF reference** (`u_ccsd`, `u_ccsd_t`): the CLI `ccsd`
  and `ccsd(t)` kinds and Python `run_ccsd` / `run_ccsd_t` run it when the
  molecule has multiplicity > 1, for `task = "energy"` only. It solves a UHF
  reference with exact J/K, then CCSD on the five amplitude blocks t1a, t1b,
  t2aa, t2ab, t2bb, and prints E_CCSD split into αα, αβ and ββ. Its (T)
  streams over canonical occupied triples in four spin classes (aaa, aab,
  abb, bbb) and prints each class. `[mp2] frozen_core` (Python
  `frozen_core`) drops the lowest orbitals of each spin. When the
  memory budget does not hold its VVVV and OVVV blocks, the solver moves them
  to scratch disk or rebuilds them from the RI factors each iteration; an
  explicit `[cc] ladder` other than `"auto"` is an error. Equations:
  `book/src/16-coupled-cluster/08-uccsd.md#uccsd-equations`.

There is no open-shell CCD or EOM-CCSD, and no ROHF-reference CCSD: ROHF
orbitals are refused.

LinLCCD takes an open-shell molecule too (`kind = "linlccd"` with
`multiplicity > 1`, Python `run_linlccd`; energy only): the spin-blocked RI
solver `ferric_cc::linlccd_u::u_linlccd_on` on a converged UHF reference,
variants `hh` (default) and `drivers-only` (= U-RI-MP2), which are checked
against PySCF and an independent numpy solve (OH / 6-31G and cc-pVDZ,
`crates/ferric-cc/tests/validation_linlccd.rs`). `full`, `linlccd_integrals =
"exact"` and `[local]` are closed-shell only and refused for an open shell
(the open-shell `full` has no independent reference). ROHF and Kohn-Sham
orbitals are refused by name; the memory plan is checked before the SCF.

CCSD, CCD, CCSD(T) and EOM-CCSD leave out the occupied-virtual Fock terms, so
every one of them, closed shell and open shell, refuses an SCF that stopped at
its iteration limit (an `SCF did not converge` error and a non-zero exit, not an
energy) and a Kohn-Sham reference. Closed-shell LinLCCD takes a Kohn-Sham
reference on purpose (`wb97x-l-v`).

**Run it.**

- CCSD: `method.kind = "ccsd"` (`examples/water-ccsd.toml`, water/cc-pVDZ); Python
  `ferric.run_ccsd(mol, bs, aux)`.
- CCSD(T): `method.kind = "ccsd(t)"` (`examples/water-ccsd-t.toml`); Python
  `ferric.run_ccsd_t(mol, bs, aux)`.
- CCD: `method.kind = "ccd"` (`examples/water-ccd.toml`); Python `ferric.run_ccd(mol, bs, aux)`.
  It runs the spin-adapted CCSD solver with no singles, so the ladder choice
  below applies to it.
- Linearized CCSD (LCCSD), also called CEPA(0): Python `ferric.run_lccsd(mol, bs, aux)`.
  It is CCSD without the terms of second and higher order in the amplitudes, in the
  same solver. Closed shell and energy only, and not available from the command
  line. It agrees with the linear part of PySCF's RI-CCSD to 1e-8 Ha for water and
  methane in cc-pVDZ.
- `ccsd` and `ccsd(t)` with `multiplicity > 1` run UCCSD / UCCSD(T) on a
  UHF reference (energy only; Python: an open-shell `Molecule`). `ccd`
  refuses `multiplicity > 1`.

**Aux basis.** The RI error is not negligible at CC accuracy: on water /
cc-pVDZ with `cc-pvdz-ri`, RI-CCSD differs from exact-integral CCSD by about
1.3e-4 Ha. Choose the aux basis for the accuracy you need.

**Accuracy.** `ccsd` is Proven.

| Quantity | System / basis | Reference | Agreement | Pinned by |
|---|---|---|---|---|
| CCSD correlation energy | H2 / STO-3G | exact-integral numpy | −0.02052453 Ha | `ferric-cc/src/ccsd.rs::test_ccsd_h2_sto3g` |
| Closed-shell (T) | H2O / cc-pVDZ | PySCF `ccsd_t()` | ~1e-6 Ha (test asserts 1e-4) | `ferric-cc/src/ccsd_t_closed_shell.rs::closed_shell_t_h2o_ccpvdz_matches_pyscf` |
| Streaming vs dense spin-orbital (T) | H2O / cc-pVDZ | ferric's former dense path | 5e-16 Ha | `ferric-cc/src/ccsd_t.rs::streaming_matches_dense_h2o_ccpvdz` |

**Limits.** Energies only. The reference is RHF for a closed shell and UHF for
an open shell; ROHF orbitals are refused. The spin-adapted (T) rejects
spin-orbital amplitudes with a typed error rather than mixing conventions.

## Particle-particle ladder: dense or RI

The particle–particle ladder Σ<sub>cd</sub> W<sub>abcd</sub> τ<sub>ij</sub><sup>cd</sup>
of closed-shell CCSD can be evaluated two ways, chosen by `[cc] ladder`
(Python `run_ccsd(ladder=)` / `run_ccsd_t(ladder=)`):

- **`dense`** holds the packed (ac|bd) rows in core:
  ½·n<sub>v</sub>³(n<sub>v</sub>+1) numbers, about half an n<sub>v</sub>⁴
  buffer (254 MB at n<sub>v</sub> = 89). Setup builds them from the RI
  3-index tensors one virtual index a at a time, so no n<sub>v</sub>⁴ buffer
  exists at any point. The t1 terms of W<sub>abcd</sub> are contracted with
  τ separately, so W<sub>abcd</sub> is never formed.
- **`ri`** never holds that block. It rebuilds the packed (ac|bd) rows from
  the RI 3-index tensors every iteration, a<sub>blk</sub> values of the first
  virtual index at a time: at most a<sub>blk</sub>·n<sub>v</sub>³ numbers
  (pairs b ≥ a only, so a full-width panel is about the size of the dense
  block), narrower when the budget requires. The t1 terms are the ones the
  dense route uses. It is the same algebra over the same tensors, so the two
  energies agree to round-off (tested to 1e-10 Ha).
- **`auto`** (the default) runs `dense` whenever its packed block fits the
  budget and `ri` otherwise, so it is never refused where `ri` would run.
  When it falls back to `ri` it says so on stderr. The route taken is
  printed (`ladder = dense (auto)`), logged, and returned
  (`CcResult::ladder_route`; Python `CcResult.ladder_route`).

Before `auto` gives up the dense block, it moves two other tensors out of
memory: first the DIIS history, then the n<sub>o</sub>·n<sub>v</sub>³
integrals (ia|bc). Both go to scratch disk; with no room there, (ia|bc) is
rebuilt from the RI tensors in panels instead. Every term that needs (ia|bc)
is formed in one pass over it per iteration, so a run on disk reads
8·n<sub>o</sub>·n<sub>v</sub>³ bytes per iteration. The energy has the same
bits wherever these tensors live. `[memory] storage = "memory"` forbids the
move; `dense` then needs everything in memory at once.

The other closed-shell methods here follow the same setting. The (T) triples
read (ia|bc) in blocks of virtual triples, so a block is read once and serves
many triples. LinLCCD (exact and local), DLPNO-LinLCCD and the FNO truncation
move the AO three-index tensor of their setup. LinLCCD(hh) needs no iterations
and solves its amplitudes a panel of virtuals at a time; what stays in memory
is the amplitude array itself, 8·n<sub>o</sub>²·n<sub>v</sub>² bytes.

Both routes contract over packed pairs. Because τ<sub>ij</sub><sup>cd</sup> =
τ<sub>ji</sub><sup>dc</sup> and W<sub>abcd</sub> = W<sub>badc</sub>, the
ladder splits into one GEMM over the pairs a ≤ b, c ≤ d, i ≤ j that are
symmetric under the swaps and one over the antisymmetric pairs a < b, c < d,
i < j, about a quarter of the unpacked n<sub>o</sub>²n<sub>v</sub>⁴ cost
(derivation in the book, chapter 16, closed-shell CCSD).

**Reproducibility.** Under `auto`, a closed-shell CCSD job whose dense plan
exceeds the memory budget runs on the RI ladder instead of being refused.
`auto` decides against `[memory] budget_gb`, or a fixed 8 GiB when it is not
set, so free memory does not change the route; a run whose free memory does not
hold that route takes another and says so. The energies agree to round-off
either way; the time does not. Set the budget on a large machine to reach the
faster dense route for larger systems.

The table below was measured on 2026-12-06, before the RI route stopped
rebuilding the t1 terms and before (ia|bc) could leave memory; the present
RI step does about half the integral work it shows. Butane/cc-pVDZ (n<sub>v</sub> = 89, cc-pvdz-ri,
12 CCSD iterations), `RAYON_NUM_THREADS=6`, `OPENBLAS_NUM_THREADS=1`,
`FERRIC_TIMING=1`, CLI, three runs per route interleaved, under the box
lease (no cargo build running). RI ran at full block width (a<sub>blk</sub> =
n<sub>v</sub>, the default-budget choice). Medians, with the range of the
three runs; "CCSD" is the sum of the timed CCSD phases (setup and
iterations), wall time includes the RHF.

| Route | pp-ladder step, all iterations | CCSD | Wall | Peak RSS |
|---|---|---|---|---|
| dense | 1.31 s (1.28–1.33) | 13.9 s (13.8–13.9) | 14.8 s (14.7–14.8) | 1.87 GB |
| RI | 4.72 s (4.65–4.76) | 17.1 s (17.0–17.3) | 18.0 s (17.9–18.1) | 1.71 GB |

RI at full width saves little memory, because its panel is about the size of
the dense block. It saves memory when the budget narrows its panels, which is
when `auto` takes it. Both routes are bit-identical at any thread count, and
a narrow RI block still runs in parallel (its rows are cut into a fixed
number of jobs). What has to stay in memory is the RI 3-index tensors, about
seventeen n<sub>o</sub>²·n<sub>v</sub>² tensors and, on the dense route, the
packed block.

## Frozen natural orbitals with a ΔMP2 correction

`[cc] fno_retained = f` (or `fno_threshold = t`; Python `run_ccsd(fno_retained=)`, `run_ccsd_t(fno_retained=)`) is an opt-in truncation of the closed-shell CCSD and
CCSD(T) virtual space. ferric builds the MP2 virtual density, diagonalizes it, keeps the natural orbitals that hold the fraction `f` of the total virtual occupation
(or whose occupation is at least `t`), semicanonicalizes them, runs CCSD and (T) in that space, and adds the second-order correction
ΔMP2 = E<sub>MP2</sub>(all virtuals) − E<sub>MP2</sub>(kept) to the CCSD correlation energy. The (T) energy is the one from the kept space. It is not an exact method:
`f = 1` (or `t = 0`) reproduces the canonical energy to round-off and anything else is an approximation, which the run prints, logs and writes into its certificate
(`fno`, with no CCSD anchor).

Measured against ferric's own canonical CCSD(T) at cc-pVTZ over nine molecules (H₂, HF, H₂O, N₂, NH₃, H₂CO, CH₃OH, C₂H₄, C₂H₆; frozen core; full table in `reference/fno/`):

| `fno_retained` | virtuals kept | mean / max abs total-energy error | CCSD+(T) stage time, C₂H₆ |
|---|---|---|---|
| `0.999` | 83% to 89% | 0.21 / 0.39 mHa | 1.9× faster |
| `0.995` | 64% to 75% | 0.78 / 1.85 mHa | 4.8× faster |
| `0.99` | 53% to 64% | 1.21 / 2.90 mHa | 9.1× faster |

ΔMP2 cuts the error of the plain truncated CCSD(T) by a factor of 4 to 8 (mean 0.94, 4.76 and 9.67 mHa without it). The hydrogenation energy of C₂H₄ + H₂ → C₂H₆ changes by
0.02 to 0.08 kcal/mol for these three fractions. The error grows with molecule size, and at cc-pVDZ the saving is small (1.2× to 2.2× on benzene and furan) because few
virtuals can be dropped. Scaling the (T) energy by an MP2 or CCSD ratio was tested and made the error larger. The derivation and the sympy proof are in the
[book section](https://github.com/mgoldey/ferric/blob/main/book/src/16-coupled-cluster/09-fno.md) and `scripts/fno_mp2_sympy.py`.

## EOM-CCSD excitation energies

**What it is.** Equation-of-motion CCSD for excited states (EE-EOM-CCSD):
the lowest eigenvalues of the similarity-transformed Hamiltonian
H̄ = e<sup>−T</sup> H e<sup>T</sup> − E<sub>CC</sub> in the space of singly
and doubly excited singlets, on top of the closed-shell RI-CCSD ground state.
H̄ is not symmetric, so the roots come from a non-symmetric Davidson solver
(`ferric_solve::davidson_nonsymmetric`) that keeps every Ritz pair real, applies an Olsen
correction, and starts from unit vectors with a small dense part, so roots in
any point-group irrep are reachable. With `properties` the CCSD Lambda
equations and the left eigenvectors are solved too, for transition dipoles and
oscillator strengths.

**Run it.** `method.kind = "eom-ccsd"` with an optional [`[eom]`](../reference/input.md#eom)
section (`examples/water-eom-ccsd.toml`); Python
`ferric.run_eom_ccsd(mol, bs, aux, n_roots=5)`, which returns the excitation
energies, each root's residual and singles weight, and `r1(k)` / `r2(k)`.
`properties=True` (`[eom] properties = true`) adds `oscillator_strengths`,
`transition_dipoles` (`<0|r|n>`), `transition_dipoles_left` (`<n|r|0>`),
`ground_state_dipole` and `l1(k)` / `l2(k)`.
Closed shell only; refuses `multiplicity > 1`.

**Accuracy.** `eom-ccsd` is Proven (narrow): singlets, closed shell, all
electrons.

| Quantity | System / basis | Reference | Agreement | Pinned by |
|---|---|---|---|---|
| Lowest five singlet ω | H2O, C2H4 / cc-pVDZ (cc-pVDZ-RI) | PySCF `EOMEESinglet` on the same DF integrals | ≤ 2.9e-10 Ha | `ferric-cc/tests/validation_eom_ccsd.rs` |
| Singles block at t = 0 | H2O / 6-31G | CIS (`ferric_gw::bse::run_cis_tda`) | 3.6e-14 Ha | `ferric-cc/tests/eom_ccsd_anchors.rs` |
| Davidson roots | H2 / 6-31G; H2O / 6-31G through subspace collapses | dense H̄ diagonalized by LAPACK | ≤ 1.0e-12 Ha | `ferric-cc/tests/eom_ccsd_anchors.rs` |
| EOM product | H2, H2O / 6-31G, exact integrals | exact CC Jacobian ∂Ω/∂t of PySCF's RCCSD residual (5-point stencil, exact for the quartic residual) | 8.5e-14 relative to ‖σ‖ ≈ 150 | `scripts/prototypes/eom_ccsd_proto.py` |

At water / cc-pVDZ (`examples/water-eom-ccsd.toml`) the lowest singlet is
0.29995 Ha (8.162 eV). The density-fitting error of the ground state carries
into ω: choose the aux basis for the accuracy you need.

**Limits.** Singlets only (no triplets, no spin-flip, no open-shell
reference); oscillator strengths in the length gauge only, no excited-state
properties, and an unrelaxed ground-state dipole; no point-group symmetry, so roots of every irrep are mixed in
the requested count. A target root still complex (a near-degenerate pair)
when `max_iter` runs out is an error, as is an unconverged one.

**Memory and cost.** The EOM product needs the same integral blocks as one
CCSD iteration, plus the Davidson subspace (2 × `max_space` vectors of
length n<sub>o</sub>n<sub>v</sub> + n<sub>o</sub>n<sub>v</sub>(n<sub>o</sub>n<sub>v</sub>+1)/2).
The n<sub>v</sub>⁴ `(ae|bf)` block is held when the memory plan fits the
budget; otherwise it is rebuilt from the RI tensors in panels on every product,
the same choice as the CCSD [ladder](#particle-particle-ladder-dense-or-ri).
A job whose plan cannot fit is refused before the EOM step. Each product
costs about one CCSD iteration.

## CC2 ground-state energy

**What it is.** CC2 (Christiansen, Koch and Jørgensen, Chem. Phys. Lett. 243, 409
(1995)) keeps the CCSD equation for the single excitations and takes the doubles to
first order, so a pair amplitude is the MP2 one in integrals dressed by the
singles. The singles relax the orbitals; the energy is otherwise close to
MP2's. ferric solves it for a closed-shell RHF reference with RI integrals.

**Run it.** `method.kind = "cc2"` (`examples/full/cc2.toml`), with the aux basis and the
frozen core in `[mp2]`; Python `ferric.run_cc2(mol, bs, aux)`, which returns the CC2
and MP2 correlation energies, the total energy and the singles `t1`. Closed shell only;
refuses `multiplicity > 1`.

**Accuracy.** `cc2` is Proven (narrow): three molecules, one basis.

| Quantity | System / basis | Reference | Agreement | Pinned by |
|---|---|---|---|---|
| Correlation energy | H2O (frozen core 0 and 1), OH⁻, N2 (frozen core 2) / cc-pVDZ (def2-QZVPP-RIFIT) | Psi4 1.11 CC2, exact integrals | ≤ 2.9e-6 Ha, the fitting error | `ferric-cc/tests/cc2_anchors.rs` |
| Singles equation and energy | H2O / 6-31G | the four-index equations on the same fitted integrals | residual 5e-10 Ha, energy to round-off | `ferric-cc/tests/cc2_anchors.rs` |
| Working equations | five-orbital model | the projected definition on all determinants | round-off | `scripts/cc_cc2_sympy.py` |

**Limits.** Ground-state energy only: no gradient, no properties and no CC2 excitation
energies (ADC(2), below, is the symmetric relative of the CC2 response). Like
MP2, CC2 is not meant for molecules with a small gap or strong static correlation.

**Memory and cost.** An iteration costs O(n<sub>o</sub>²n<sub>v</sub>²n<sub>aux</sub>), and the
singles of water / cc-pVDZ converge in eight. The doubles are formed for a few occupied orbitals at a
time and never stored; the largest array is the n<sub>aux</sub>n<sub>v</sub>² RI
block. The derivation is
[book section 16.12](https://github.com/mgoldey/ferric/blob/main/book/src/16-coupled-cluster/12-cc2.md).

## Strict ADC(2) excitation energies

**What it is.** The second-order algebraic diagrammatic construction of the
polarization propagator, strict ADC(2), for singlet excitations of a
closed-shell RHF reference with RI integrals. The singles block is CIS plus
second-order terms built from the MP1 amplitudes (the symmetric part of the
CC2 Jacobian at t<sub>1</sub> = 0); the doubles block is the orbital-energy
difference, so the doubles are folded into a frequency-dependent singles
matrix. Each root is found by Newton iteration on an eigenvalue of that
matrix, with the symmetric Davidson solver of TDA-TDDFT inside. The matrix is
symmetric, unlike the EOM-CCSD one.

**Run it.** `method.kind = "adc2"` with an optional
[`[adc2]`](../reference/input.md#adc2) section (`examples/full/adc2.toml`); Python
`ferric.run_adc2(mol, bs, aux, n_roots=5)`, which returns the excitation
energies, each root's residual, singles weight and Newton step count, the
MP2 correlation energy of the same amplitudes, and `x1(k)`. Closed shell
only; refuses `multiplicity > 1`.

**Accuracy.** `adc2` is Proven (narrow): singlets, closed shell, all
electrons, water only.

| Quantity | System / basis | Reference | Agreement | Pinned by |
|---|---|---|---|---|
| Lowest four singlet ω and E<sub>MP2</sub> | H2O / cc-pVDZ (cc-pVDZ-RI) | PySCF DF-ADC(2), `adc/test/test_radc/test_ee_df_H2O.py` | ≤ 6.0e-8 Ha (ω), 1.2e-10 Ha (E<sub>MP2</sub>) | `ferric-cc/tests/adc2_anchors.rs` |
| Singles block | H2O / 6-31G | ½(A + Aᵀ) of ferric's EOM-CCSD singles block at t<sub>1</sub> = 0, t<sub>2</sub> = MP1 | 3.6e-15 Ha | `ferric-cc/tests/adc2_anchors.rs` |
| Folded Newton roots and singles weights | H2O / 6-31G | the whole singles+doubles matrix diagonalized by LAPACK | ≤ 1.7e-12 Ha | `ferric-cc/tests/adc2_anchors.rs` |
| Singles block, coupling and metric | five-orbital model | spin-orbital ADC(2) matrix from second-quantized operators | round-off | `scripts/cc_adc2_singlets_sympy.py` |

At water / cc-pVDZ (`testdata/molecules/validation/h2o.xyz`) the lowest
singlet is 0.29630 Ha (8.06 eV), against 0.29995 Ha for EOM-CCSD on the same
geometry.

**Limits.** Singlets only, closed shell only; no transition moments, so no
oscillator strengths; no spin-component-scaled variants; no ADC(2)-x (ADC(3)
is the next section). A root whose Newton or Davidson iteration does not converge is an
error, as is an ω within 1e-6 Ha of a doubles energy.

**Memory and cost.** Each product costs O(n<sub>o</sub>²n<sub>v</sub>²n<sub>aux</sub>),
the RI-CC2 scaling, and holds three n<sub>o</sub>²n<sub>v</sub>² arrays while it
runs; the MP1 amplitudes (one n<sub>o</sub>²n<sub>v</sub>² array) and the RI
factors stay resident. The memory plan is checked before the build. The
derivation is [book section 16.10](https://github.com/mgoldey/ferric/blob/main/book/src/16-coupled-cluster/10-adc2.md).

## Strict ADC(3) excitation energies

**What it is.** The third-order algebraic diagrammatic construction of the
polarization propagator, strict ADC(3), for singlet excitations of a
closed-shell RHF reference with RI integrals. The singles block goes to third
order and the singles–doubles coupling to second. The doubles block gains the
first-order ring and ladder interactions, so it is no longer diagonal: the
doubles could still be folded into the singles through the resolvent
(ω − M₂₂)⁻¹, but not with ADC(2)'s cheap diagonal
denominators. The roots come from a non-symmetric
Davidson over the whole singles+doubles space, EOM-CCSD's solver. The equations
are PySCF's (`pyscf/adc/radc_ee.py`), carried into Rust by
`scripts/gen_adc3_terms.py`, one call per contraction.

**Run it.** Python only: `ferric.run_adc3(mol, bs, aux, n_roots=5)`. It returns
the excitation energies, each root's residual and singles weight (PySCF's
normalization), the Davidson iteration and product counts, the MP2
correlation energy and `x1(k)`. Closed shell only; refuses
`multiplicity > 1`. There is no CLI kind.

**Accuracy.** Not graded (no row in the
[validation matrix](../reference/validation.md)). The equations are derived in
book section 16.11, and `scripts/cc_adc3_singlets_sympy.py` checks every coded
term against the definition of ADC(3) in determinant space, by block and order.
The compiled code is pinned by agreement with PySCF on the same integrals:

| Quantity | System / basis | Reference | Agreement | Pinned by |
|---|---|---|---|---|
| Lowest five singlet ω | H2O / 6-31G (cc-pVDZ-RI) | PySCF RADC `adc(3)` on like-for-like DF integrals, whole matrix diagonalized | ≤ 1.6e-10 Ha | `ferric-cc/tests/adc3_anchors.rs` |
| Lowest five singlet ω | H2O / cc-pVDZ (cc-pVDZ-RI) | the same, PySCF's Davidson | ≤ 9.7e-10 Ha | `ferric-cc/tests/validation_adc3.rs` (validation tier) |
| Third-order singles block less its zeroth order | both | the same | trace ≤ 1.3e-10, norm ≤ 2.2e-11 | `ferric-cc/tests/adc3_anchors.rs` (6-31G), `ferric-cc/tests/validation_adc3.rs` (cc-pVDZ, validation tier) |

The agreement column gives the measured differences. The tests enforce
looser bars: 1e-7 Ha on each ω and 1e-9 on the trace and norm.

On the same water / cc-pVDZ geometry the lowest singlet is 0.30455 Ha
(8.29 eV), against 0.29630 Ha for ADC(2) and 0.29995 Ha for EOM-CCSD.

**When to use it.** In Loos and Jacquemin's benchmark (arXiv:1912.04806),
ADC(3) is less accurate than ADC(2) for valence states (mean absolute error
0.23 eV against 0.13) and slightly better for Rydberg states (0.18 against
0.22). The average of the two excitation energies does better than either
(0.07 and 0.09 eV).

**Limits.** Singlets only, closed shell only; no oscillator strengths; no
triplets. An unconverged Davidson root is an error. `n_roots` may be as large
as the number of singlet singles and doubles; more is refused. Roots with a
small singles weight are double excitations, which strict ADC(3) treats to
first order only.

**Memory and cost.** Every integral block is held densely, including
n<sub>v</sub>⁴ for `vvvv`, and each Davidson vector holds
the n<sub>o</sub>²n<sub>v</sub>²/2 distinct singlet doubles. Each product costs
O(n<sub>o</sub>²n<sub>v</sub>⁴), the order of one EOM-CCSD product. The memory
plan is checked before the build. Water / cc-pVDZ takes 1.4 s for five roots.
The method is described in
[book section 16.11](https://github.com/mgoldey/ferric/blob/main/book/src/16-coupled-cluster/11-adc3.md).

## LinLCCD and ωB97X-L-V

**LinLCCD(hh)** is linearized coupled-cluster doubles with the hole–hole ladder
kept to all orders, closed shell only. The ladder keeps the correlation energy
finite as the HOMO–LUMO gap closes, where MP2 diverges.
`method.kind = "linlccd"` (`examples/water-linlccd.toml`). Proven (narrow):
no other quantum chemistry code implements LinLCCD(hh), so its energy is
checked against an independent numpy solve of the same equations on PySCF
density-fitted integrals (H2O and NH3 through the closed-shell path, and UHF
OH through the open-shell path; agreement ≤1.2e-12 Ha). With
the ladder off it reduces exactly to RI-MP2, and with exact integrals its
driver terms reproduce canonical MP2.

`[mp2] linlccd_variant` (Python `run_linlccd(variant=...)`) selects the
method's ladder terms: `hh` (default), `drivers-only` (no ladder, equal to
RI-MP2) or `full` (hole–hole plus particle–particle). Every variant is
computed without a local approximation by default. All three variants
match an independent numpy solve on the same density-fitted integrals
(H2O and NH3, 6-31G and cc-pVDZ, ≤ 4.4e-13 Ha); `drivers-only` also matches
PySCF `DFMP2`.

`[mp2] linlccd_integrals` selects the solver. `ri` (default) is a
closed-shell, spin-adapted solver in spatial orbitals with every integral
from the RI factors of `[mp2] auxbasis`: no antisymmetrized block is stored,
the amplitudes are 16 times smaller than in spin orbitals, and the `full`
particle–particle ladder runs through closed-shell CCSD's packed-pair ladder
(the packed `(ac|bd)` rows when the memory budget holds them, else rebuilt
from the RI factors in panels, the same energy). The DIIS history shrinks
to what the budget holds rather than refusing the run. At the S22 formic
acid dimer in aug-cc-pVDZ the planned peak of `hh` falls from 17.9 GB (the
earlier spin-orbital solver) to about 1.3 GB. `exact` solves the same
equations in spin orbitals from exact four-centre integrals, the reference
for the RI error; it is for small systems only.

**Local LinLCCD.** With `[local] scheme = "amplitude-threshold"` and `eps`
(`examples/water-linlccd-local.toml`; Python
`run_linlccd(..., local="amplitude-threshold", eps=1e-4)`) the same variant
is solved in the Boys-localized basis with the pair amplitudes of small integrals
dropped (see [Exact and local correlation](./index.md#exact-and-local-correlation)).
Those from `eps` on count in full, and the cutoff is smooth down to
`eps / switch_ratio` (default 2; 1 is a sharp mask at `eps`).
An amplitude whose integral is small stays if its Fock-dressed integral exceeds
`eps` (`fock_screen`, default `true`), and the occupied orbitals are λ-Boys orbitals
(`lambda_boys`, default 10), both as in [local MP2](./mp2.md).
`eps` has no default and is printed and logged with the kept fraction;
`eps = 0` reproduces the exact LinLCCD of the same variant and the numpy
reference (≤ 4.4e-13 Ha, every variant), which is how the local path is
anchored. `[local] reference = true` also runs the exact
LinLCCD and prints the local error. Closed shell and energy only.

**Local LCCSD.** `run_lccsd(mol, bs, aux, local="amplitude-threshold", eps=1e-4)`
is linearized CCSD on local LinLCCD's mask of the doubles. The singles have no
threshold: `t_i^a` is kept where `a` is in the domain of the pair `(i, i)`.
In core, `eps = 0` keeps every amplitude and agrees with canonical LCCSD to
1e-8 Ha. `integral_direct=True` and the localization arguments are those of
`run_ccd`; on the direct route `eps = 0` alone does not switch off the maps
(`aux_radius`, `virt_radius`, `ao_tail`, `schwarz_skip`), which must also
truncate and screen nothing for that agreement.

**ωB97X-L-V** is a double-hybrid functional that uses short-range LinLCCD(hh)
instead of MP2 for its correlation term. It converges its own ωB97X-L
Kohn–Sham reference (a non-converged reference is an error), then adds the
LinLCCD(hh) correction on those orbitals. `method.kind = "wb97x-l-v"`
(`examples/water-wb97xlv.toml`). `[dft] lambda` and `omega` override the
published 0.6 and 0.1 Bohr⁻¹; omitting them gives the published values.
λ enters the amplitude equations as well as the energy (the paper's eqn 22), so
the correlation term is quadratic in λ at leading order. Validated against PySCF
with the published parameters plus a numpy LinLCCD(hh) on water and OH, and
against the paper's Be₂ bond energy (2.3 kcal/mol; ferric 2.299).

## MP2-based double hybrids

**B2PLYP** and **DSD-PBEP86**: a KS reference with weighted exchange and
correlation components, plus scaled (SCS-)RI-MP2 correlation.
`method.kind = "b2plyp"` / `"dsd-pbep86"` (`examples/water-b2plyp.toml`);
Python `ferric.run_double_hybrid(mol, bs, aux, kind="b2plyp")`.

**B2PLYP is Proven** (Grimme 2006 parameters: 0.53 HF, 0.47 B88, 0.73 LYP,
0.27 PT2): the total energy matches PySCF built from the definition to
1.3e-11 Ha on H2O, NH3 and CH4 (cc-pVDZ, def2-SVP), at the flat (75, 110) grid
and f64 RI-J storage. The CLI runs a different default grid (pruned 75 × 302), so
a default run carries no anchor. The default grid shifts the total by up to
5.9e-5 Ha on those molecules (4.6e-5 Ha for DSD-PBEP86), measured when the RI-J
tensor was stored in f32, which is about 1e-6 Ha of it.

**DSD-PBEP86 is Proven** as the no-dispersion set of Kozuch and Martin 2013
(0.72 HF, 0.28 PBE exchange, 0.44 P86 correlation, c_os = 0.51, c_ss = 0.36; the
"DSD-PBEP86" of Psi4): the total energy matches PySCF built from that
definition at the same settings as B2PLYP (`examples/water-dsd-pbep86.toml`).
The 2011 DSD-PBEP86-D2 set is not available. Earlier ferric releases used 0.69 HF, 0.31 PBE, c_os = 0.56,
c_ss = 0.29, a set that is none of the published ones; energies shift by
mHa against those.

**D3(BJ) sets.** `[dft] dispersion = "d3bj"` (Python `dispersion="d3bj"`) on
`b2plyp` or `dsd-pbep86` selects the kind's own published D3(BJ) set and adds its
D3(BJ) energy. B2PLYP-D3(BJ) keeps B2PLYP's coefficients and takes the B2PLYP row
of Goerigk and Grimme 2011. DSD-PBEP86-D3(BJ) is the refit set of Kozuch and
Martin 2013 as a whole (0.69 HF, 0.31 PBE, 0.44 P86, c_os = 0.52, c_ss = 0.22;
D3(BJ) s6 = 0.48, a1 = 0, s8 = 0, a2 = 5.6; checked against Psi4's
`dh_functionals.py`), not the no-dispersion set plus a D3 term. A named
functional (`d3bj(pbe)`) and `mbd` are errors for a double hybrid.
(`examples/nh2-dsd-pbep86-d3bj.toml`.)

**Open shell.** With `multiplicity > 1` (CLI) or `mol.multiplicity > 1` /
`unrestricted=True` (Python) both kinds converge a UKS reference with the
double hybrid's functional and add `c_os E_αβ + c_ss (E_αα + E_ββ)` of the
unrestricted RI-MP2 on its orbitals (`examples/nh2-b2plyp.toml`). Energy only:
there is no nuclear gradient, so `optimize` and `frequencies` are errors, and
`wb97x-l-v` stays closed shell. The singlet UKS route equals the RKS route to
1e-13 Ha (water, cc-pVDZ, both PT2 frozen-core settings). Against PySCF
(`dft.UKS` + `mp.dfump2.DFUMP2` with the spin components scaled, same grid, fits
and stable state) the NH2 and CH3 doublets at cc-pVDZ and def2-SVP, three SCF
sets, frozen core 0 and 1, agree to at most 3.1e-13 (E_KS), 7.6e-11 (E_OS),
1.8e-11 (E_SS) and 3.2e-11 Ha (total); the D3(BJ) energy equals simple-dftd3's to
3.6e-16 Ha. The open-shell runs have no CLI default-grid measurement, so a default
run carries no anchor.

## Implementation

The equations each solver implements, with the function behind each, are in
the coupled-cluster chapter of the ferric book,
[`book/src/16-coupled-cluster/`](https://github.com/mgoldey/ferric/tree/main/book/src/16-coupled-cluster).

All contractions go through `einsum!`, a macro that maps tensor
contractions onto BLAS3 GEMMs. The permutation copies that feed those GEMMs are
parallelized, because for a strided permutation the copy can dominate the
contraction it feeds: measured at 47% at n<sub>v</sub> = 40 and 70% at
n<sub>v</sub> = 80. The copies are bit-identical regardless of thread count,
since a permutation writes each output element once; a test pins this.

## Memory

The amplitude tensors dominate and grow as
\\( n_o^2 n_v^2 \\), or \\( (2n_o)^2 (2n_v)^2 \\) in the spin-orbital
drivers. Memory budgets are enforced: an oversized job is refused with a
breakdown naming the dominant term instead of being OOM-killed partway through.

## Cite

CCSD: Scuseria, Janssen & Schaefer 1988; spin-adapted closed-shell CCSD
equations: Hirata et al. 2004. (T): Raghavachari et al. 1989; closed-shell
(T) algorithm: Rendell, Lee & Komornicki 1991. EOM-CCSD: Stanton & Bartlett 1993; Davidson correction: Olsen, Jørgensen & Simons 1990. LinLCCD(hh): Carter-Fenk 2025.
ωB97X-L-V: Ransford & Carter-Fenk 2026. B2PLYP: Grimme 2006. DSD-PBEP86:
Kozuch & Martin 2013. Review: Bartlett & Musiał 2007. Full entries in
[References](../reference/references.md).
