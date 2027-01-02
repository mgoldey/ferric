# RPA, GW and excited states

Methods built on the density–density response function: RPA correlation
energies, GW quasiparticle energies, BSE and TDDFT excitations, and
polarizabilities and \\( C_6 \\) coefficients. All need an RI auxiliary basis
(`[rpa] auxbasis`). The `[rpa]`, `[gw]` and `[tddft]` keys are in
[Input file](../reference/input.md#rpa); grades are on
[Capabilities and validation](../reference/validation.md).

## What PDEP does in ferric

The independent-particle response \\( \chi_0(i\omega) \\) is built in the RI
auxiliary basis from the three-centre B tensors, as an explicit
(Adler–Wiser) sum over every occupied–virtual pair \\( ia \\), weighted by
\\( 4\varepsilon_{ia}/(\omega^2 + \varepsilon_{ia}^2) \\)
(`sternheimer::dielectric_matrix`). **The sum over empty states is still
there.**

**PDEP** (projective dielectric eigenpotentials) then works in the
eigenbasis of the static dielectric matrix in that RI space. Eigenpotentials
whose eigenvalue is within `trunc_thresh` of 1 carry almost no screening. The
default, 0, keeps every one. A positive `trunc_thresh`, for example 1e-4, drops
them, so the frequency-dependent work runs in a smaller basis and the energy
moves by an amount that depends on the threshold. That compression, not the
removal of the empty-state sum, is what PDEP contributes here.

Without truncation the modes are not needed for the energy.
`method.kind = "rpa"` computes it directly, and so does a `pdep-rpa` run at its
defaults with no export, which is then printed and certified as RPA. With
every mode kept the eigenbasis is a full rotation of the RI space, the
log-det and the trace are invariant under it, and ferric evaluates them in
the RI space directly (the "aux-basis log-det" route, named in the log and
the certificate). A positive `trunc_thresh` keeps the eigensolve.

### The frequency grid

Every RPA correlation energy and gradient (`rpa`, `pdep-rpa`, `rs-mp2-rpa`, `drpa`;
closed and open shell) uses one rule: 20 points of an elliptic midpoint rule
placed on the range of the reference's orbital-energy differences. Its error
on that range has a closed form, and the run prints it as an estimate:

```text
Frequency grid: 20 elliptic points on excitation energies ... to ... Eh, estimated relative error ...
```

The energy error is about that number times the sum of squares of the fitted
(ia|P) integrals, counted per spin, or less. It is an estimate and not a bound:
the range ends at twice the largest orbital-energy difference, and a strongly
screened system could have an excitation above that. With `terf` attenuation the
interaction is not positive, and an excitation could also lie below the range.
The estimate is about 2e-10 when the largest
difference is a thousand times the smallest, 3e-8 at ten thousand and 9e-7 at a
hundred thousand; above 1e-6 the run warns. Raise `[rpa] n_quad` to lower it.
`quadrature = "gauss-legendre"` with `n_quad` and `u0` gives the
fixed grid that other codes use, which has no estimate: 48 points miss all-electron
Ne/cc-pVQZ by 1.3e-5 Eh where the elliptic rule at 20 points is converged. The
derivation is in the
[book](https://matthew.thegoldeys.com/ferric/book/18-rpa/02-quadratures.html#quadratures-elliptic);
Python `ferric.elliptic_quadrature(n_quad, emin, emax)` returns the nodes,
weights and the largest relative error for energies in `[emin, emax]`.

GW and BSE need another grid for the self-energy: Gauss–Legendre with 48 points
at `u0 = 1`. Polarizabilities at imaginary frequency and C6 use 20 points at
`u0 = 0.5`, the same for every molecule, because pairs of molecules are combined.

### Response modes as real-space densities

Each dielectric eigenvector is a set of auxiliary-basis coefficients
\\( c_{P\alpha} \\), and the function
\\( \rho_\alpha(\mathbf r) = \sum_P c_{P\alpha} \chi_P(\mathbf r) \\) is a
**charge density**, not a potential. The coefficients solve
\\( (V + \Pi)\,c_\alpha = \lambda_\alpha V c_\alpha \\) with
\\( V_{PQ} = (P|Q) \\), \\( \Pi = (P|ia)\,\tfrac{4\Delta_{ia}}{\Delta_{ia}^2+\omega^2}\,(ia|Q) \\)
and \\( c_\alpha^\top V c_\alpha = 1 \\) (unit Coulomb self-energy). Read
\\( \rho_\alpha \\) as electron density added to the molecule. Its Hartree
potential \\( \delta V_\alpha = \int \rho_\alpha(\mathbf r')/|\mathbf r-\mathbf r'|\,d\mathbf r' \\)
is the perturbation, and the independent-electron density it induces,
Coulomb-fitted in the same basis, is \\( -(\lambda_\alpha - 1)\rho_\alpha \\).
With full RPA screening, \\( \rho_\alpha \\) is reduced to
\\( \rho_\alpha/\lambda_\alpha \\). The perturbing potential is the Coulomb
potential of \\( \rho_\alpha \\), so drawing \\( \sum_P c_{P\alpha}\chi_P \\)
shows the density, not the potential. The PDEP eigenpotentials
(`PdepRpaResult.eigenpotentials`, the `[rpa] export_eigpot_prefix` cubes and
the NPZ `pdep_eigenvectors`) are the same coefficients at \\( \omega = 0 \\).

`ferric.response_modes(mol, basis, auxbasis, result, n_modes=10, omega=0.0)`
returns the leading modes of the closed-shell dielectric at imaginary
frequency \\( i\omega \\) (Hartree; 0 is static), by a dense eigensolve on an
RHF or RKS result. `ferric.write_response_mode_cube(path, mol, auxbasis,
modes, index)` writes one as a Gaussian cube file, scaled to
\\( \int\rho_\alpha^2\,d\mathbf r = 1 \\) by default so isovalues compare with
an orbital's (`normalization="coulomb"` writes the stored coefficients). The
Avogadro plugin draws the same modes in its Orbitals panel (Extensions >
ferric > Response Modes).

`ResponseModes.field_couplings` \\( s_{\alpha d} \\) is the Coulomb overlap of
mode \\( \alpha \\) with the uncoupled density a unit field along \\( d \\)
induces. Summed over every mode,
\\( \alpha(i\omega) = \alpha_\text{bare} - \sum_\alpha s_\alpha s_\alpha^\top/\lambda_\alpha \\)
is the RPA polarizability (`polarizability_from_modes()`; with fewer modes,
its truncation). For water/cc-pVDZ with cc-pVDZ-RI, the mode sum equals
`pdep_polarizability_static` to \\( 4\times10^{-15} \\) a.u., and the
8 leading of 84 modes carry 95% of the screening trace.

## RPA in diagrams

RPA is easiest to see as pictures. A diagram is a term of the energy, and it is built from four parts:

![An upward line is an electron in an empty orbital, a downward line a hole in an occupied orbital, a dashed line one Coulomb interaction, and a bubble a pair that is created and destroyed.](figures/diagram_parts.svg)

A bubble is the independent-particle response \\( \chi_0 \\): something disturbs the electrons at one
end, an electron moves from orbital \\( i \\) to orbital \\( a \\), and the density change is felt at the other end.

**Second order.** Two electrons in different places polarize each other: the interaction creates two
pairs, and a second interaction destroys them. There are two ways to join the lines.

![Two second-order diagrams. Direct: two bubbles joined by two interactions. Exchange: the hole lines cross, which leaves one closed loop.](figures/diagram_second_order.svg)

In the direct diagram each pair is destroyed where it was created. At long range this is the
dispersion attraction. In the exchange diagram the electrons trade places. MP2 has both. Direct RPA keeps only the first,
which is why `run_rpa` differs from MP2 already at second order.

**All orders.** In a molecule the first pair also disturbs other electrons, which disturb others in turn.
Those terms are longer rings, and RPA adds up every one of them:

![The RPA energy as a sum of rings with two, three, four and more bubbles, with weights minus one half, plus one third, minus one quarter.](figures/diagram_ring_series.svg)

\\( \Pi = -\chi_0 v \\) is one bubble with one interaction. A ring of \\( n \\) bubbles is \\( \operatorname{tr}\Pi^n \\),
integrated over imaginary frequency and divided by \\( 2\pi \\). The \\( 1/n \\) is there because a ring has no first bubble, and
the signs alternate: the ring of three takes back part of what the ring of two gained. That is
screening. MP2 stops at the first ring, so it binds large polarizable systems too strongly.

ferric does not add the rings one at a time. The series is that of a logarithm, and the whole sum is

\\[ E_c^{\mathrm{dRPA}} = \frac{1}{2\pi}\int_0^\infty \big[\ln\det(1 + \Pi(iu)) - \operatorname{tr}\Pi(iu)\big]\,du . \\]

The logarithm is right even where the ring series diverges, which happens as soon as one
eigenvalue of \\( \Pi \\) is above 1.

**The screened interaction.** Cut a ring open at one interaction. What is left is a chain:

![The screened interaction W is the sum of the bare interaction and chains with one, two and more bubbles.](figures/diagram_screened.svg)

The sum of all chains is \\( W = (1 + \Pi)^{-1} \\) applied to \\( v \\): the Coulomb interaction as the other electrons let it through.
\\( 1 + \Pi \\) is the dielectric matrix, the one whose eigenvectors PDEP uses. [GW](#gw) puts this \\( W \\) in
place of \\( v \\) in the exchange energy of an orbital.

The derivations are in the book, [section 18.1](https://matthew.thegoldeys.com/ferric/book/18-rpa/01-drpa-three-ways.html).

## RPA correlation energy

**What it is.** Direct RPA (dRPA) correlation from the dielectric eigenvalues
on an imaginary-frequency quadrature.

- **Energy only**: Python `ferric.run_rpa` (closed shell) and
  `ferric.run_u_rpa` (UHF or ROHF), CLI `method.kind = "drpa"` (closed
  shell) or `"rpa"`. No dielectric eigenmodes are computed and nothing is truncated.
  `route=` (CLI `[mp2] rpa_route` of `drpa`) picks how. `"log-det"` (default),
  `"imaginary-time"` and `"plasmon"` (from the RPA excitation energies, for
  small molecules) give the same energy. `"laplace"` approximates the energy
  denominator by a sum of 7, 5 or 3 exponentials: the error against `log-det`
  is 2e-4 Ha for water / 6-31G with 3 points and 1e-5 Ha for HBr / def2-SVP with
  7. It is no faster, and serves to check that approximation. `run_laplace_rpa`, `run_imaginary_time_rpa`
  and `run_plasmon_rpa` are the last three by name.
- **Imaginary time, with local windows**: `route="imaginary-time"` builds the
  response at a few imaginary times (12 to 30, as many as the range of gaps needs) as a sum of
  squares over localized occupied orbitals. Alone it is a check of the other
  routes and is slower. Two named approximations make it local, both off by
  default: `local_fit=(6, 9)` (Å; CLI `rpa_local_fit`) fits each orbital on the
  auxiliary shells near it, and `propagator=(8, 10)` (CLI `rpa_propagator`)
  leaves out pairs of distant occupied orbitals. Both fade smoothly, so the
  energy has no step. On straight alkanes in def2-SVP
  these windows change the energy by about 0.6 µHa per carbon (22 µHa at C32).
  Up to 32 carbons the local route took about as long as `log-det`; it needs
  fewer operations as the chain grows, and longer chains have not been timed.
  Closed shell only. The derivation is in the book,
  [section 26.10](https://matthew.thegoldeys.com/ferric/book/26-rs-mp2-rpa/10-imaginary-time.html),
  and step by step in numpy in
  [`examples/python/imaginary_time_rpa_from_blocks.py`](https://github.com/mgoldey/ferric/blob/main/examples/python/imaginary_time_rpa_from_blocks.py).
- **RPA**, closed and open shell: `method.kind = "rpa"`, with gradients and
  frequencies for a closed shell. With `multiplicity > 1` (`task = "energy"`) the
  CLI solves UHF, or UKS with `[rpa] xc`, and sums the response over spins.
  Python: `ferric.run_rpa` and `ferric.run_u_rpa`. Proven.
- **PDEP-RPA**, closed shell, in the eigenmodes of the dielectric response:
  `method.kind = "pdep-rpa"`
  (`examples/water-pdep-rpa.toml`); Python `ferric.run_pdep_rpa`, which also
  returns the CLI's `[rpa]` property bundle (see
  [PDEP-RPA properties](../using/python.md#pdep-rpa-properties-and-the-npz-bundle)). Proven.
- **U-PDEP-RPA**, open shell over a spin-summed dielectric. From the CLI, set
  `method.kind = "pdep-rpa"` with `multiplicity > 1` and `task = "energy"`: the
  CLI solves UHF (UKS with `[rpa] xc`) with the `[scf]` settings and runs
  U-PDEP-RPA on it. From Python, `ferric.run_u_pdep_rpa(mol, basis, aux)` runs
  the same code (`reference="uhf"` or `"rohf"`; Python `run_pdep_rpa` stays
  closed shell). It solves the reference itself, or starts from the caller's
  converged spin densities with `dm0=(D_alpha, D_beta)` (taken from a
  `run_uhf` / `run_rohf` result) to stay on a solution found with another
  guess; `df_j_aux` / `df_k_aux` give an RI-JK reference.
  The library (`ferric_rpa::run_u_pdep_rpa`) also accepts a ROHF (or ROKS)
  reference, which it semi-canonicalizes first: each spin uses the orbitals and
  energies of its own Fock matrix, diagonalized in its occupied and virtual
  blocks (see the [anchors](../reference/validation.md#anchors)).
  It runs the `Dense` (default) and `Projected` eigensolvers, PDEP truncation
  (`trunc_thresh`), the Dense and Laplace χ₀ backends and `run_diagnostics`
  (full-basis U-RI-dRPA check). It refuses `chi0_sparsity = "boys"`: the
  Boys-screened χ₀ is closed shell only.
- **Attenuated RPA**: short-range correlation with an erfc operator.
- **RS-MP2 + LR-RPA**: short-range MP2 plus long-range dRPA, on the
  [MP2 page](./mp2.md#rs-mp2--lr-rpa).

The static dielectric matrix is diagonalized once, in full, by a dense
eigensolver; `trunc_thresh` drops modes after that. Geometry optimization with `rpa` or `pdep-rpa` is supported
(`task = "optimize"`) on a closed-shell RHF reference.
The nuclear gradient comes from `[rpa] gradient`: `"analytic"` is
the RI-dRPA gradient with Z-vector relaxed densities, the derivative of
the n-point quadrature sum at fixed frequencies (one RHF, one frequency loop, one CPHF solve), and
`"fd"` takes three-point finite differences of the RHF plus RPA energy. Unset,
the analytic gradient runs whenever it applies (closed shell, all-electron or
frozen core, Coulomb operator, `trunc_thresh = 0`, dense `chi0_sparsity`, the
defaults); otherwise the run uses finite differences
and the printed note and the certificate's `gradient` entry give the reason.
An explicit `"analytic"` with a truncating `trunc_thresh` is an error. On
distorted H2O, NH3 and CH4 / cc-pVDZ with cc-pVDZ-RI at n = 16 the analytic
gradient takes 0.6 s against 2.6 to 5.3 s for the finite-difference one, and
the two differ by at most 5.6e-8 Ha/Bohr, within the finite-difference
truncation (h = 5e-4 against h = 2.5e-4 differ by 4.2e-8 at most). On
n-hexane / cc-pVDZ at n = 20 it took 38.4 s against 1556.6 s, and the two
gradients differ by at most 2.25e-8 Ha/Bohr (one run each, one BLAS thread,
loaded box).

Python takes the same route: `run_optimize(mol, basis, method="rpa",
auxbasis=..., rpa_gradient="analytic" | "fd")` with the same default and the
same refusal, and `run_frequencies(..., method="rpa")` differences that
gradient (`6 N_atoms` gradients). `method="pdep-rpa"` also reads `trunc_thresh`. The keys are in the
[input reference](../reference/input.md).

## Exact and local dRPA

**What it is.** `method.kind = "drpa"` is dRPA@HF, closed shell, energy
only. It is **exact by default**: nothing is truncated
(`examples/water-drpa.toml`). Without `[local]` the CLI integrates
ln det(1 + Π(iω)) − tr Π(iω) over imaginary frequency in the dressed
auxiliary basis with [the 20-point elliptic rule](#the-frequency-grid), with no static
eigensolve (the "aux-basis log-det" route; the log and the certificate name
it). Python `ferric.run_rpa` runs the same route, and
`ferric.run_drpa` without `local` runs the drCCD Riccati
equations in the Boys-localized basis instead. The frequency route, the
Riccati solve and the canonical plasmon formula are algorithms for the same
exact dRPA; see [What is validated](../reference/validation.md) for the
measured agreement. Proven (narrow).

**Which exact algorithm.** The Riccati solve holds a ring-product plan of
no³·nv² numbers, `no` times the size of the amplitudes, so it is the
small-system path: C12 thrashed and was then killed for memory. The
frequency route holds the dressed (P|ia) tensor, the aux metric and one
naux × naux dielectric per worker, so the CLI's exact `drpa` reaches the
sizes `rpa` does. A run that cannot fit the memory budget is refused
before the SCF.

**The local approximation** (`[local] scheme = "amplitude-threshold"` with
`eps`, `examples/water-drpa-local.toml`; Python
`run_drpa(..., local="amplitude-threshold", eps=1e-4)`) drops pair amplitudes
whose localized `|2(ia|jb)|` is small. Those from `eps` on count in full, and
below it the cutoff is smooth down to `eps / switch_ratio` (default 2), in the
amplitudes and in the ring products, so the energy is continuous as the atoms move; `switch_ratio = 1` is the sharp mask.
An element whose integral is small stays if its Fock-dressed integral exceeds `eps`
(`fock_screen`, default `true`), and the occupied orbitals are λ-Boys orbitals
(`lambda_boys`, default 10), both as in [local MP2](./mp2.md). `eps` has no default and
is printed and logged with the kept fraction; `eps = 0` is the exact method.
The error is second order in what is dropped, but dRPA is not variational and
its sign is not proven. It is positive (less correlation) at every point measured, which is a
measurement, not a guarantee, and grows faster than linearly in `eps`: on
n-octane / 6-31G it is 2.0e-8, 2.1e-6, 1.3e-4 and 4.6e-3 Ha at `eps` = 1e-6,
1e-5, 1e-4 and 1e-3, keeping 91%, 66%, 29% and 7% of the amplitudes; with a
sharp mask on the integrals alone and plain Boys orbitals it is 7.2e-7, 2.2e-5, 5.2e-4 and 9.8e-3 Ha
(measured with the solver stopped at relative residual 1e-12). By default the
CLI and Python stop the local solve at relative residual max(1e-12, 0.003·`eps`/`switch_ratio`)
(Python `eps_rtol_factor=`, 0 to disable the link; the CLI has no key for it); on water / 6-31G
that solver error is 1.8e-9 Ha at `eps` = 1e-4, where the truncation error is zero
to rounding, so compare with the exact limit at `eps_rtol_factor=0`. `[local] reference = true`
(Python `compute_reference=True`) also computes the canonical plasmon dRPA and
prints the error against it. `[local] eps_sweep` (Python `run_drpa_scan`)
evaluates several `eps` on one SCF and one localized assembly. Proven
(narrow) through its exact limit.

**What is measured** (n-alkanes, 6-31G / cc-pVDZ-RI, frozen carbon cores,
Coulomb, single thread, sharp mask; local error against the plasmon formula, PDEP error
against full-rank PDEP at 32 quadrature points). The fraction of the
truncated object retained at 1 kcal/mol error:

| Size | Local dRPA (amplitudes kept) | PDEP (modes kept) |
|---|---|---|
| C4 | 23.3% | 17.9% |
| C8 | 10.0% | 21.5% |
| C12 | 4.9% | 22.6% |
| C16 | 2.8% | 23.3% |

The amplitude threshold compresses more as the molecule grows, and PDEP's
fraction stays flat. The two fractions are of different objects (no²nv²
amplitudes against naux modes), so this is not a cost comparison. In wall
time at a matched error of about 1 kcal/mol (reference off), truncated PDEP
stays about 8× faster from C4 to C16 (C16: 165.7 s local at
`eps = 1e-4` against about 21 s PDEP), and both grow at the same rate in that
range. **No speedup over PDEP is claimed for local dRPA.**

## RPA with exchange

**What it is.** `ferric_rpa::run_rpa_variants` evaluates seven RPA
correlation energies on one SCF reference: dRPA, SOSEX, RPAx-I, RPAx-II,
RPAX2 and the Szabo–Ostlund variants SO1 and SO2. Every one is a choice of
the kernel that fixes the ring amplitudes and of the interaction they are
contracted with (Ángyán et al. 2011; Toulouse et al. 2011):

| Variant | Ring amplitudes from | Energy |
|---|---|---|
| dRPA | direct kernel `K` | ½ tr(¹K ¹T_d) |
| SOSEX | direct kernel | ½ tr(¹B ¹T_d), with ¹B = 2(ia\|jb) − (ib\|ja) |
| RPAx-II | exchange kernel, singlet and triplet | ¼ tr(¹B ¹T_x) + ¾ tr(³B ³T_x) (ring CCD) |
| SO1 | exchange kernel | ½ tr(¹B (¹T_x − ³T_x)) |
| SO2 | exchange kernel, singlet | ½ tr(¹K ¹T_x) |
| RPAX2 | kernel ¹B in both A and B | ½ tr(¹K ¹T) (Heßelmann 2012) |
| RPAx-I | exchange kernel, coupling-constant integrated | ½ ∫₀¹ dα tr[(¹Q_α − 1) ¹K] |

Second order, dRPA gives direct MP2 and every other variant gives MP2. A
UHF, UKS or ROHF reference uses the spin-orbital form, where the spin-flip
excitations enter RPAx-II; SO1 is closed shell only. The set is a Rust API.

RPAx-II alone is the TDHF-kernel (McLachlan–Ball) RPAx energy,
½[E_pl(singlet) + 3 E_pl(triplet)] with E_pl = ½(ΣΩ − tr A) per channel, and
has its own entry points: `ferric_rpa::run_rpax`, the CLI kind `rpax`
(Coulomb; RHF, or UHF for `multiplicity > 1`, energy only) and Python
`run_rpax(mol, basis_set, auxbasis, rhf, frozen_core=None, operator=None)` for
a closed-shell RHF result and `run_u_rpax(mol, basis_set, auxbasis, ...)` for a
UHF reference it solves itself (spin-conserving and spin-flip channels; ROHF
and Kohn-Sham orbitals are refused by name, the memory plan is checked before
the SCF; `examples/full/rpax-open-shell.toml`). `run_rpax`'s `operator` is `"coulomb"`,
`("erf"|"erfc", omega)` or `("terf"|"terfc", omega, r0)`. J, J′ and X′ come
from one factorization: RI in the `[mp2] auxbasis` (the CLI's route and the
default use), or exact four-centre integrals with Python `auxbasis=None`
(nbas⁴ memory; Coulomb, erf, erfc). On water / 6-31G the RI error of RPAx
is within a factor of two of RI-MP2's. Each reports both
channels' plasmon and second-order terms and their smallest Ω²; a channel
with Ω² ≤ 0 has no energy and the run says so. The weighted second-order
term is RI-MP2 (the unweighted sum would be twice MP2); see the book,
section "RPA with exchange: the TDHF-kernel plasmon energy".

```toml
[molecule]
xyz = "testdata/molecules/water.xyz"

[basis]
name = "6-31g"

[method]
kind = "rpax"

[mp2]
auxbasis = "cc-pvdz-ri"
frozen_core = 1
```

**What it costs.** Each channel is a dense eigenproblem of dimension
`no·nv` (doubled for the unrestricted spin-conserving block), O(N⁶) time and
(no·nv)² memory, and the exchange blocks (ij\|ab) come from the RI factors in
o²v²·naux. It is a reference implementation for atoms and small molecules,
refused before it outgrows the memory budget. The production dRPA routes
above do not carry over: the exchange kernel is not separable in the
auxiliary basis.

**Stability.** Every result lists, per channel, the smallest eigenvalues of
A − B and A + B. A variant whose channel has a negative one (an RPA
instability) is reported as unavailable with that reason, not as a number.
dRPA and SOSEX share one channel with A − B = Δ and A + B = Δ + 2K, so they
are real whenever the orbital gaps are positive. Eigenvalues within 1e-4 Eh
of zero are zero modes of a symmetry-broken reference (the spin rotation of
an open-shell UHF, a rotation among degenerate open-shell orbitals). They
are set to exactly zero in both matrices, so fitting error and SCF noise do not
decide whether a radical runs; the result carries their number, size and
overlap and a note. RPAx-I's coupling-constant integrand is singular at α = 1
there, so compare `coupling_points`. Where A − B and A + B have a zero mode
together, its amplitude depends on how the zero is reached (47 mEh in SO2 for
OH/STO-3G): SO2 is refused when the singlet or spin-conserving channel has one,
SO1 when the triplet has. The energies of RPAx and RPAx-II do not depend on it.

**What is validated.** dRPA equals PySCF's plasmon value on water/6-31G
(both frozen-core settings) to 3e-10 Eh and the in-crate plasmon formula to
1e-11; MP2 equals RI-MP2 and U-RI-MP2 to 1e-10; a spin-symmetric UHF gives
the restricted energies; OH/cc-pVDZ U-dRPA matches PySCF U-RI-RPA. A
brute-force spin-orbital construction checks the open-shell index maps, and
the λ → 0 limits check the second-order terms (`tests/rpa_exchange_variants.rs`
and the module's unit tests). Proven (narrow) for dRPA and MP2; the exchange
variants rest on those identities and on the literature formulas, with no
external numeric reference.

**What is measured** (2026-12-07,
`examples/rpa_variants_compare.rs`, cc-pVQZ / cc-pVQZ-RI, all electrons;
CCSD(T) from the CLI on the same basis; exact correlation energies are the
complete-basis nonrelativistic values of Chakravorty et al. 1993; ionization
energies from NIST). Correlation energies in mEh:

| | dRPA | SOSEX | RPAx-I | RPAx-II | RPAX2 | SO1 | SO2 | CCSD(T) | Exact |
|---|---|---|---|---|---|---|---|---|---|
| He | −63.4 | −31.7 | −39.0 | −48.9 | −33.4 | −46.7 | −42.5 | −41.0 | −42.0 |
| Be | −80.8 | −41.2 | −58.6 | unstable | −44.3 | unstable | −72.7 | −67.2 | −94.3 |
| Ne | −409.3 | −265.0 | −304.8 | −387.8 | −274.5 | −352.2 | −325.2 | −333.5 | −390.5 |
| He⁺ | −16.9 | 0 | 0 | 0 | 0 | | 0 | 0 | 0 |

dRPA keeps a one-electron self-correlation error (He⁺) that every exchange
variant removes. The RHF of Be has a triplet instability (min eig(A + B) =
−9.6e-3 Eh), so RPAx-II and SO1 have no energy there. First ionization
energies in eV:

| | HF | dRPA | SOSEX | RPAx-I | RPAx-II | RPAX2 | SO2 | CCSD(T) | Expt |
|---|---|---|---|---|---|---|---|---|---|
| He | 23.45 | 24.72 | 24.31 | 24.51 | 24.78 | 24.36 | 24.61 | 24.56 | 24.59 |
| Be | 8.04 | 8.94 | 8.70 | 9.11 | unstable | 8.76 | 9.47 | 9.30 | 9.32 |
| Ne | 19.66 | 21.36 | 21.07 | 21.33 | unstable | 21.13 | 22.89 | 21.49 | 21.56 |

The UHF of Ne⁺ has a spin-flip eigenvalue of −1.1e-3 Eh that tightening the
SCF does not move, so its RPAx-II is unavailable. On H2/cc-pVTZ the RHF
triplet channel goes unstable between 1.0 and 1.5 Å, and from there only the
direct and singlet-exchange variants have energies; every variant then
underbinds against FCI, SO2 least (+46 mEh at 4 Å against dRPA's +94).

## GW

The equations and conventions of this section, the BSE-TDA and the RPAx
polarizability, with the code paths and tests behind each, are in
the GW chapter of the ferric book,
[`book/src/20-gw-bse/`](https://matthew.thegoldeys.com/ferric/book/20-gw-bse/index.html);
the identities it relies on are checked by
[`scripts/gw_self_energy_sympy.py`](https://github.com/mgoldey/ferric/blob/main/scripts/gw_self_energy_sympy.py).

**What it is.** Quasiparticle energies from the GW self-energy: **G0W0**,
**COHSEX**, **evGW0** and **evGW**, closed shell, plus unrestricted **U-GW**.
The starting point is HF by default or a KS functional (`[rpa] xc`). From a
KS starting point the static term Σx − v_xc enters the G0W0, evGW₀ and evGW
quasiparticle equation (for U-GW, each spin's own equation with that spin's
v_xc), so Σc is evaluated at the shifted root; COHSEX and U-COHSEX, which are
static, add it to the quasiparticle energy. `[gw] frozen_core` freezes the
lowest occupied orbitals in the polarizability, W and Σc; Σx always sums every
occupied orbital, because v_xc is that of the whole density.

**Run it.** `method.kind = "gw"` with `[gw] method = "g0w0"`
(`examples/water-g0w0-pbe.toml`, open shell `examples/oh-ugw.toml`); Python
`ferric.run_gw`, `run_u_gw`. The open-shell reference is UHF by default;
`[gw] reference = "rohf"` (Python `run_u_gw(reference="rohf")`) uses ROHF
instead, or ROKS with `[rpa] xc` (`examples/oh-ugw-rohf.toml`), semi-canonicalized
per spin as for U-PDEP-RPA. Both Python drivers take keyword-only `df_j_aux` /
`df_k_aux` for an RI-JK reference SCF (for example `"def2-universal-jkfit"`,
as the GW100 harness uses); a reference file saved from such an SCF is read
back only by a call naming the same aux bases.

**Accuracy.** Proven (narrow). At matched settings (`[rpa] n_quad = 100`,
`u0 = 0.5`, `trunc_thresh = 0`) G0W0@HF matches PySCF `gw_ac` to ≤1.6e-7 Ha. Against
the grid-free dRPA pole sum, G0W0@HF and G0W0@PBE agree to ≤1.8e-8 Ha,
U-G0W0@UKS to ≤2.7e-8 Ha and U-G0W0@UHF to ≤1.2e-5 Ha (table below). Every driver, closed and open shell, integrates
the Σc frequency kernel exactly against the interpolated W (product
integration) whenever the frequency grid is the scaled Gauss–Legendre rule;
other grids fall back to the plain sum. The plain sum cannot resolve the
kernel for states away from the frontier or close to the per-spin Fermi
level (the OH β HOMO and LUMO sit 0.015 Ha away); PySCF `gw_ac`/`ugw_ac`
carry that error. The defaults are Gauss–Legendre `n_quad = 48` at `u0 = 1`,
full rank (`trunc_thresh = 0`) and, for evGW₀/evGW, `ev_conv_thresh = 1e-4` Ha.
`n_quad` without `u0` runs at `u0 = 0.5`. At the defaults the HOMO and LUMO are
held within 1 meV of the matched settings. On G0W0@HF and G0W0@PBE for eight
small molecules the grid misses valence states by at most 0.0001 meV and core
states by at most 0.002 meV, against 120 points. Σc is taken to the real axis by contour
deformation with the real-frequency W (`[gw] qp_continuation = "contour"`,
Python `qp_continuation=`, the default for every reference), which is within
3e-9 Ha of the exact real-axis roots on every validation set, HF and KS,
closed and open shell. The PySCF comparisons above pin the Thiele–Padé
continuation (`"pade"`), because PySCF `gw_ac` is one. Thiele through the
exact Σc(iω) is 45 meV off the exact real-axis root on H2O@PBE HOMO−2,
0.3–0.5 eV on 2s-like valence states, and on KS references up to 0.24 eV
(NH2@UKS) for states within 0.6 Ha of ε_F; `"hybrid"` (Thiele near ε_F
unless the fit amplifies node noise by more than 1e6, contour deformation
elsewhere) catches only 7 of the 22 such states off by more than 1 meV.
At the default window contour deformation costs no measurable memory and
up to 20–30 % of the run time (benzene/cc-pVDZ@PBE, 6.5–7.0 s against
5.4–5.5 s; within the scatter on water); solving every MO costs more
(water@PBE, 24 MOs: 3.4 s against 0.4 s) and reports the core and far
virtual states that have no root of weight above one half as unconverged. When the quasiparticle equation has several roots near the solution
and Newton fails (NH2 α HOMO), ferric returns the root with the largest
spectral weight. U-evGW₀, U-evGW and U-COHSEX on a KS reference, and any
ROKS reference, are not compared, and such runs warn.
These are numerical errors against ferric's own matched-settings result,
not the method's error against experiment.

| Quantity | System / basis | Reference | Pinned by |
|---|---|---|---|
| G0W0@HF, G0W0@PBE, U-G0W0@UHF, ECP, COHSEX, evGW₀, evGW quasiparticle energies (HOMO−2 to LUMO+2) | H2O, NH3, N2, OH, CH3, NH2, O2, CH2, I2, Xe, Ag2 / cc-pVDZ, aug-cc-pVDZ(-PP) | PySCF `gw_ac`/`ugw_ac` at matched settings (`[rpa] n_quad = 100`, `trunc_thresh = 0`); see [What is validated](../reference/validation.md) | `ferric-gw/tests/validation_gw.rs` |
| G0W0@PBE HOMO IP | H2O / cc-pVDZ | PySCF `gw_ac`, 11.1714 eV; asserted to <0.1 eV | `ferric-gw/tests/g0w0_pbe_h2o.rs` |
| U-G0W0@UKS/PBE quasiparticle energies, Σx − v_xc inside each spin's equation | OH, CH3, NH2 / cc-pVDZ | grid-free U-dRPA pole sum at the Padé nodes, continued and solved in numpy with ferric's root rule: ≤2.7e-8 Ha on every orbital; the U-G0W0@UHF rows use the same reference (≤1.2e-5 Ha) | `ferric-gw/tests/validation_gw.rs`, `validation_gw_defaults.rs` |
| G0W0@PBE, G0W0@PBE0, COHSEX@PBE (H2O), U-G0W0@UKS/PBE and U-COHSEX@UKS/PBE (OH) with the O 1s frozen | H2O, OH / cc-pVDZ | the same pole sum over the active orbitals, with Σx over every occupied orbital; numpy COHSEX | `ferric-gw/tests/validation_gw.rs`, `gw_hybrid_reference.rs` |
| Zero shift when v_xc is the exchange, for any frozen core (G0W0, evGW₀, evGW, COHSEX, closed and open shell) | H2O / 6-31G, OH / STO-3G | internal: equal to the run without a shift to 1e-9 Ha (evGW₀ and evGW 3e-5 Ha) | `ferric-gw/tests/gw_frozen_core_exchange.rs` |
| Σx − v_xc placement in U-GW (inside the quasiparticle equation; none for a UHF reference) | OH / STO-3G | internal: shifted residual, bit-identity of the no-shift path | `ferric-gw/tests/u_gw_ks_shift.rs` |
| U-G0W0@UHF α-HOMO IP | OH / cc-pVDZ | ~13–14 eV window, brackets experiment 13.02 eV | `ferric-gw/tests/oh_u_g0w0.rs` |

**Limits.** The quasiparticle equation is solved by a Newton root search on
the self-energy, which is fragile near \\( \Sigma_c \\) poles. Runs report
whether each root and each eigenvalue-self-consistency loop converged, and warn
when one did not; check those flags.

## BSE-TDA

**What it is.** Bethe–Salpeter excitation energies in the Tamm–Dancoff
approximation on top of G0W0@HF quasiparticle energies, closed shell.

**Run it.** `method.kind = "bse-tda"` (`examples/water-bse-tda.toml`, and a set
of `*-bse-tda-augdz.toml` examples for small organics); Python
`ferric.run_bse_tda`.

**Memory.** The GW step holds one tensor of naux·nmo² numbers. With Python's
`solver="davidson"` the excitation step reads that same tensor beside a small
subspace, and moves it to scratch disk when the two do not fit the budget or
`[memory] storage` says so. The tier changes no digit of the result.

**Accuracy.** Smoke. Given the same quasiparticle energies, the lowest five
singlet excitation energies match an independent numpy BSE-TDA (PySCF
density-fitted integrals, static RPA W) to 1.8e-10 Ha and their oscillator
strengths to 2.6e-9, for H2O at cc-pVDZ and aug-cc-pVDZ and NH3 and CH2O at
cc-pVDZ. The quasiparticle energies come from the internal G0W0@HF,
whose agreement with PySCF is recorded at `[rpa] n_quad = 100`, `u0 = 0.5` and
`trunc_thresh = 0`; the defaults are those of `gw`. The core and high-virtual quasiparticle energies are
ill-conditioned, which moves the lowest five excitations by at most
2.2e-7 Ha.

**Frozen core.** `[gw] frozen_core` (Python `frozen_core=`) removes the lowest
occupied orbitals from the polarizability behind W, from the sum over states
of the self-energy and from the particle–hole space; the SCF stays
all-electron. A frozen orbital gets no quasiparticle energy, so `eps_qp[p]` is
orbital `frozen_core + p`. Freezing the O 1s of water / cc-pVDZ raises the
lowest five singlets by 0.08 to 0.10 mHa in the reference calculation. The
tests cover that one system, with one frozen orbital, on HF orbitals and (in
Python, `xc=`) on PBE orbitals.

## TDDFT and TDA

**What it is.** Linear-response excitations in the Tamm–Dancoff approximation
(TDA, which is CIS for an HF reference) and the full Casida equations, on a
restricted (RHF/RKS) or unrestricted (UHF/UKS) reference.

**Run it.** `method.kind = "tda"` or `"tddft"` with `[tddft] n_roots` and
optionally `xc` (`examples/water-tda.toml`, `examples/water-tddft-pbe.toml`); Python
`ferric.run_tddft(mol, bs, aux, functional=..., method="tda")` or
`method="casida"`.

**Solver.** `[tddft] solver` (Python `solver=`) is `"dense"` (A and B as
nocc·nvir square matrices, full diagonalization, one f_xc kernel application
per (jb) column), `"davidson"` (matrix-free block Davidson: RI Coulomb, RI
exchange and one batched f_xc application per block of trial vectors) or
`"auto"` (dense up to nocc·nvir = 200, Davidson above; the default). Every
root carries its residual in the printout, the result and the certificate;
a Davidson root that does not converge is an error. Both solvers pass the
same PySCF comparisons below.

**Scope.** On a closed-shell reference, singlet or triplet excitations
(`[tddft] spin = "singlet" | "triplet"`, Python `spin=`; default singlet).
An open-shell molecule runs on a UHF/UKS reference (see **Open shells**
below).
With a DFT reference the \\( (ia|f_{xc}|jb) \\) XC-kernel term is included;
with no functional the result is CIS/TDHF. τ-only meta-GGAs (SCAN, r2SCAN,
TPSS) take the τ kernel; VV10 functionals are refused.

**Range-separated hybrids.** A functional such as `HYB_GGA_XC_CAM_B3LYP` or
`HYB_GGA_XC_WB97X` takes its short-range and long-range exact-exchange
fractions \\(c_{sr}\\) and \\(c_{lr}\\) and the range-separation parameter
\\(\omega\\) from libxc. The response exchange is
\\(c_{sr}(pq|rs) + (c_{lr}-c_{sr})(pq|rs)_\omega\\), where the second term uses a second
set of RI tensors for \\(\mathrm{erf}(\omega r)/r\\). Those tensors are fitted in the erf
metric, so the fit error is second order in the erf-norm residual of the
quantity being fitted (`book/src/19-tddft/04-rsh.md#rsh-split`). The printout and
`TddftResult` report `c_sr` (as `c_hf`), `c_lr` and `omega`. A `[tddft] c_hf`
override on a range-separated functional is refused.

**Triplets.** `spin = "triplet"` drops the Coulomb term and uses the
\\(f_{\alpha\alpha} - f_{\alpha\beta}\\) kernel. Oscillator strengths are exactly 0. A
triplet Casida problem with \\(\Omega^2 < 0\\) (a triplet instability of the
reference, e.g. RHF ethylene) is an error. TDA still returns its positive roots.

**Negative TDA roots.** The excitation energies are the lowest positive roots.
A TDA root at or below zero, singlet, triplet or open shell, is left out of them
and reported: a warning, the certificate, and `TddftResult.nonpositive_roots`
(Hartree). A negative one means the reference is not the lowest SCF solution, so
check it with the SCF stability analysis before using the other roots. The dense
solver lists every such root; the Davidson solver lists the ones it meets, as
unconverged upper bounds. OH (²Π) has a root near zero, the rotation between its
two degenerate components, which can come out on either side.
BSE-TDA (`BseResult.nonpositive_roots`) and ADC(2)
(`Adc2Result.nonpositive_roots`) report them the same way; the dense BSE solver,
which returns every root, keeps them in `omega` as well.

**Open shells.** A molecule with `multiplicity > 1` runs on a UHF (no
functional) or UKS reference (`examples/nh2-tddft-uks.toml`; Python
`run_tddft` picks it with `reference="auto"`). The response space is the
α and β occupied→virtual pairs; A and B couple them through the Coulomb
term and the α-β block of the spin-resolved f<sub>xc</sub> kernel, and
exact exchange acts within each spin (`book/src/19-tddft/06-unrestricted.md#unrestricted-spin-problem`).
Every functional class the closed-shell route takes works here, including
range-separated hybrids, τ-only meta-GGAs and hybrid meta-GGAs (TPSSh,
M06-2X). The roots are spin-conserving and not spin-adapted, so there is no
singlet/triplet label: the printout and `TddftResult.s2` give
\\(\langle S^2\rangle\\) of each root and of the reference (§11; for Casida, of
the renormalized X part). `[tddft] spin = "triplet"` on an open shell is
refused, and so is an ROHF/ROKS reference: its Roothaan-coupled Fock
operator is not the stationarity condition this response linearizes. A
closed-shell molecule forced through the unrestricted route (Python
`reference="unrestricted"`) gives the restricted singlets and triplets
together.
The f<sub>xc</sub> products of the unrestricted response use the screened
spin-polarized kernel of the UKS SCF's Newton step: libxc is evaluated once
at the reference, and grid batches on which a shell's value and gradient
fall below the SCF screen (1e-10) skip that shell. Without the screen the
products equal the dense kernel's to round-off; at the screen the roots move
by less than 1e-12 Ha.

**Fixed external charges.** Python `run_tddft(point_charges=,
smeared_charges=)` takes the `(q, x, y, z)` and `(q, x, y, z, width)` tuples
of `run_rhf`, in Bohr. The CLI reads `[external_potential]` point and
smeared charges and the MM charges of `[qmmm]`. The charges enter the
reference SCF's core Hamiltonian; A and B have no core-Hamiltonian term, so
the response is unchanged and the charges act through the orbitals and
orbital energies (`book/src/19-tddft/01-response.md#response-external-charges`).
This gives the electrochromic shift of a chromophore in a fixed field, for
example the partial charges of a binding pocket or a solvent snapshot. The
charges do not respond to the excitation: there is no polarizable response
term for them. A
`QmmmSystem` goes in as `run_tddft(sys.qm_molecule(), ...,
point_charges=sys.point_charges(), smeared_charges=sys.smeared_charges())`;
its Thole sites are not included. The roots match PySCF `qmmm.mm_charge` to
the same 2e-5 eV bar as the vacuum comparisons (see
[validation](../reference/validation.md#anchors)).

**State character.** `TddftResult.transition_dipoles` gives `<0|r|n>` per
root (a.u., origin 0; the sign is the root's arbitrary phase) and
`dominant_pairs` up to three `(spin, i, a, weight)` pairs per root with weight
`X_ia² − Y_ia²` above 0.1 (`spin` is `"alpha"`/`"beta"` on an unrestricted
reference). `run_tddft(amplitudes=True)` also keeps `x_amplitudes` and
`y_amplitudes`. The dipoles match PySCF `td.transition_dipole()` up to sign to
9.2e-7 a.u. on formaldehyde and NH2 / 6-31G (HF, B3LYP, CAM-B3LYP, TDA and
Casida; `validation_tddft_character.rs`); the weights of each root sum to 1.

**Transition-dipole direction does not label a state.** For an elongated
chromophore every root is polarised along the long molecular axis, so the
angle between a root's dipole and a reference dipole carries almost no
information.
Measured on the push-pull dye HBC530 in a stacked RNA cluster (B3LYP/TDA/def2-SVP,
14 roots, against the isolated dye's bright state): every one of the 14 roots
has `|cos θ| ≥ 0.70`, and the five largest are 1.00, 1.00, 1.00, 0.99 and
0.98. A matcher built on `|cos θ|` alone accepts every root of such a dye.

The discriminator is the dipole magnitude relative to the reference. In
the same spectrum, as a fraction of the isolated bright state's `|μ_ref|²`,
root 1 carries 0.693 and every other root at most 0.099. Direction is still
worth keeping as a cheap filter, since a root polarised across the molecule
is not the same state; the decision belongs to the magnitude.

**Atom-resolved character.** `run_tddft(atom_character="mulliken")` (or
`"lowdin"`, or a list of both) adds `TddftResult.hole_weights` and
`particle_weights`, `(n_roots, n_atoms)` arrays in the molecule's atom order.
Row `n` of `hole_weights` is the share of root `n`'s hole density on each atom,
and of `particle_weights` its particle density; each row sums to 1. A caller
asks "does root 5 sit on atoms 0 to 29?" by summing a slice, with no second
SCF. `atom_partition` reports which analysis ran, and `None` means the run was
not asked for one.

A list of schemes comes out of one response solve. The analyses read the
converged amplitudes, so the second one is another partition pass, not a
second solve, and each array equals a separate single-scheme run's bit for bit
(`validation_tddft_atom_character.rs`). Use it to compare the two partitions on
a system where the solve is the expensive part. A repeated scheme is ignored,
and `hole_weights` is the first scheme asked for.

The weights answer a question oscillator strengths cannot. On a stacked dye and
nucleobase cluster the roots that inherit a dye's bright state can carry a
large share of their hole on the partner: 45.8 % for the Pepper dye HBC485
stacked on nucleobases (B3LYP/TDA/def2-SVP), so what looks like one bright
state is a mixed local and charge-transfer manifold. Summing `hole_weights` and
`particle_weights` over the dye's atoms is what shows it.

```python
r = ferric.run_tddft(mol, bs, aux, functional="B3LYP", n_roots=14,
                     atom_character=["mulliken", "lowdin"])
mulliken = r.hole_weights_by_partition["mulliken"]
lowdin = r.hole_weights_by_partition["lowdin"]
```

| Field | Meaning |
|---|---|
| `hole_weights[n, A]` | share of root `n`'s hole on atom `A`, for the first scheme asked for |
| `particle_weights[n, A]` | share of root `n`'s particle on atom `A`, same scheme |
| `hole_weights_by_partition` | `{scheme: hole_weights}` for every scheme asked for |
| `particle_weights_by_partition` | `{scheme: particle_weights}` |
| `atom_partition` | the first scheme, or `None` |
| `atom_partitions` | every scheme in the order asked for; empty without the option |

The root's hole and particle one-particle matrices are
`T^h_ij = Σ_a (X_ia X_ja − Y_ia Y_ja)` and
`T^p_ab = Σ_i (X_ia X_ib − Y_ia Y_ib)`, whose traces are the pair weights of
the root; each is taken to the AO basis as `D = C T Cᵀ` and divided over the
atoms. Both partitions are conventions and not observables: an atom owns no
part of a molecular orbital. Mulliken (`Σ_{μ∈A} (D S)_{μμ}`) splits an
overlap density evenly between its two centres and can give a negative weight
to an individual atom in a diffuse basis; Löwdin
(`Σ_{μ∈A} (S^{1/2} D S^{1/2})_{μμ}`) is less basis-set-sensitive and costs one
`S^{1/2}`. The two sum to 1 either way, so they differ only in how they share
out the same total. The option is opt-in because it costs the AO overlap, that
`S^{1/2}` for Löwdin, and `O(nbasis · nmo²)` per root after the roots have
converged. Measured on the DFHBI phenolate (27 atoms, def2-SVP, 297 basis
functions, B3LYP/TDA, 10 roots, 4 threads): 0.018 s for Mulliken and 0.043 s
for Löwdin, against 73 s for the run. The weights match a PySCF construction
from the same amplitudes to 4.1e-7 per atom on formaldehyde / 6-31G and on
formaldehyde plus ethylene 8 Å apart (dense solves 6.5e-8; the Davidson runs
carry their looser residuals)
(see [validation](../reference/validation.md#anchors)). Roots closer than
10 meV are excluded from that comparison: inside a degenerate subspace the
individual roots are an arbitrary rotation, so their per-atom character is not
defined root by root.

**Memory.** `run_tddft(memory_budget_gb=)` (CLI `[memory] budget_gb`) caps
the response's declared allocations. A run whose plan exceeds the ceiling is
refused with `MemoryBudgetError` and a per-term breakdown before the first
large allocation: `build_b_tensors` declares the RI tensors and calls the gate
before the MO-basis transform runs, so an over-large job fails in seconds
instead of climbing until it is killed. Without the argument the ceiling is the
resolved default (`FERRIC_MEM_BUDGET_GB`, a cgroup limit, or total RAM), which
on a large host is no constraint at all. The budget binds the dense
`(ia, jb)` matrices or the Davidson subspace, the RI 3-index build and the
f_xc grid values; it does not bind the reference SCF.

`TddftResult.memory_projected_peak_gb` reports what the plan declared and
`memory_plan` the breakdown, so a launcher can size `n_workers × peak`. The
certificate carries the same under `memory`.

**That number is a lower bound on the process peak, not a prediction of it.**
It counts the reservations the response declares and nothing else: not the
reference SCF's residency, not the integral engine's buffers, not allocator
overhead. MEASURED 2026-11-27, fractal3, 16 threads, B3LYP/TDA with the
Davidson solver, peak RSS from `VmHWM`:

| system | atoms | nbf | roots | declared | peak RSS | RSS / declared | wall |
|---|---|---|---|---|---|---|---|
| benzene / def2-SVP | 12 | 114 | 14 | 0.247 GB | 0.746 GB | 3.0 | 1.9 s |
| DFHBI phenolate / def2-SVP | 27 | 297 | 6 | 1.829 GB | 3.537 GB | 1.9 | 15 s |
| DFHBI phenolate / def2-SVP | 27 | 297 | 14 | 1.863 GB | 3.879 GB | 2.1 | 24 s |
| DFHBI phenolate / def2-SVP | 27 | 297 | 28 | 1.924 GB | 4.576 GB | 2.4 | 37 s |
| DFHBI phenolate / def2-TZVP | 27 | 612 | 14 | 6.727 GB | 10.310 GB | 1.5 | 92 s |
| C20H42 / def2-SVP | 62 | 490 | 14 | 6.792 GB | 12.010 GB | 1.8 | 114 s |

Read three things off that table.

- **Size a launcher with the declared peak times 2 to 3**, not with the
  declared peak. The ratio is 1.5 to 3.0 over this range and falls as the
  system grows, because the fixed cost of the SCF and the integral engine is a
  smaller share of a larger total.
- **The root count barely moves the declared peak and does move the real
  one.** From 6 to 28 roots the declaration grows 5 % (1.829 to 1.924 GB) while
  peak RSS grows 29 % (3.537 to 4.576 GB): the dominant declared terms, the RI
  tensors and the f_xc MO values on the grid, do not depend on the root count,
  and the Davidson subspace and its per-iteration scratch are not declared
  term by term. Budget by basis size; expect the roots to cost extra on top.
- **Basis size is what drives it, not atom count.** 62 atoms at def2-SVP
  (490 basis functions) and 27 atoms at def2-TZVP (612) declare 6.79 and
  6.73 GB, within 1 % of each other. Over this range the declared peak goes
  roughly as `nbf²·²`, so doubling the basis is a four- to five-fold cost. A
  job sized by atom count alone will be wrong whenever the heavy-atom fraction
  or the basis changes: a 96-atom dye-and-nucleobase cluster at def2-SVP has
  been measured at 63.6 GB of resident memory and still climbing, where the
  atom count alone suggests twice the 62-atom alkane above.

The practical recipe: run one representative system, read
`memory_projected_peak_gb`, multiply by 2.5, and pass that as
`memory_budget_gb` for the series so that an outlier fails fast rather than
taking the host down.

**Implicit solvent (IEF-PCM).** Python `run_tddft(solvent="water")` (a name or a
dielectric constant, as in `run_dft`) converges the reference SCF with the
static-dielectric reaction field and adds the solvent polarisation induced by
each transition density to A and B, where the Coulomb term sits
(`book/src/19-tddft/07-pcm.md#pcm-kernel`). `pcm_solvation="nonequilibrium"`
(default, for vertical absorption) builds that term at the optical dielectric
`pcm_eps_optical` (n² of a named solvent; water 1.3328² = 1.776; a numeric
`solvent` needs it); `"equilibrium"` uses the static one. TDA and Casida,
singlets and triplets (no kernel term), RHF/RKS and UHF/UKS, HF, GGA, hybrid
and range-separated functionals. On PySCF's cavity the roots match PySCF
`TDSCFWithSolvent` to the 2e-5 eV bar; on ferric's own cavity the solvent
shift matches PySCF's to 0.6 meV on formaldehyde (see
[validation](../reference/validation.md#anchors)). Linear response only: no
state-specific correction. The CLI refuses `[pcm]` on `tda` and `tddft`.

**Screened range-separated hybrid (SRSH).** The functional name
`SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)` (or `beta=` in place of `eps=`)
is the PBE-based SRSH: exact exchange \\(\alpha\\) at short range and
\\(\alpha + \beta = 1/\varepsilon\\) at long range, the HJS ωPBE semilocal
split and PBE correlation (`book/src/19-tddft/08-srsh.md#srsh-def`). It is
accepted wherever a functional name is resolved (`run_dft`, `run_uks`,
`run_tddft`), and every path (SCF exact exchange, the libxc
complement, the response exchange and f<sub>xc</sub>) reads the same three
numbers from the name. The ε in the name screens the functional; it is
independent of the PCM `solvent=` and `pcm_eps_optical=`, so SRSH in PCM sets
both. On formaldehyde, 4-formylphenolate and NH2 / 6-31G the roots match
PySCF (the functional assembled from `RSH`, `GGA_X_PBE`, `GGA_X_HJS_PBE` and
`GGA_C_PBE`) to at most 3.9e-7 eV in vacuum and in IEF-PCM (see
[validation](../reference/validation.md#anchors)). A malformed name is an
error. ω is not tuned for you: tune it (for example by the J² condition on
ΔSCF ionization energies) and write the result into the name.

Grade: Proven (narrow): water, formaldehyde and NH3 at 6-31G and
aug-cc-pVDZ with HF, LDA, PBE and B3LYP match PySCF `TDA`/`TDDFT` to at most
4.0e-6 eV on the reference's flat 75 × 110 grid, test bar 1e-3 eV (2e-5 eV for
B3LYP/aug-cc-pVDZ), and so does water/6-31G r2SCAN (`ferric-tddft/tests/validation_tddft.rs`). Range-separated
hybrids (CAM-B3LYP, ωB97X) and triplets (HF, LDA, PBE, B3LYP, r2SCAN,
CAM-B3LYP, ωB97X) match PySCF `get_ab` on water, C2H4 and benzene at 6-31G
on the flat 75 × 110 grid to at most 4.4e-7 eV, bar 2e-5 eV
(`ferric-tddft/tests/validation_tddft_rsh.rs`). The reference matches the
response RI (both operators), the range-separated SCF fit and the grid, so
the residual is SCF convergence. Any other range-separated functional, and
a triplet on any other functional, is certified Smoke. On UHF/UKS references
(HF, LDA, PBE, B3LYP, r2SCAN, TPSSh, CAM-B3LYP) NH2 and O2 at 6-31G, and OH
on UHF (TDA), match PySCF `tdscf.uhf.get_ab` to at most 5.0e-7 eV, with
\\(\langle S^2\rangle\\) per root within 2.5e-7
(`ferric-tddft/tests/validation_tddft_open_shell.rs`); any other functional on
an unrestricted reference is certified Smoke.

**Meta-GGA response needs a finer grid.** A TDA/TDDFT run on a meta-GGA
(SCAN, r2SCAN, TPSS) runs its reference SCF and its f_xc kernel on the
[meta-GGA default grid](scf.md), 150 × 434 with `nwchem-radial` pruning and
1e-14 weight cut, as the ground state does. Every other functional keeps
75 × 302. A `[dft]` grid key (Python: a `grid_*` kwarg) replaces its own value.
The run prints the grid it used (CLI: the `TDDFT grid` line; Python:
`TddftResult.grid`).

On the same grid, ferric and PySCF agree: fed ferric's own coordinates and
weights, PySCF reproduces ferric's r2SCAN excitation energies to 6e-8 eV and
its SCF energy to 1e-12 Ha. The grid itself is the error. Largest deviation
of the five lowest TDA roots from a flat 150 × 590 grid (Casida roots follow the
same pattern), every grid on the Becke partition, where 75 × 110 was the
production grid until Dec 2026:

| Grid (`nwchem-radial` unless noted) | Points (water) | r2SCAN water/6-31G | r2SCAN water/aug-cc-pVDZ | r2SCAN H2CO/6-31G | r2SCAN H2S/6-31G | SCAN water/6-31G |
|---|---|---|---|---|---|---|
| 75 × 110 (production until Dec 2026) | 13 914 | 2.1e-3 | 1.0e-3 | 3.9e-3 | 5.5e-3 | 4.2e-2 |
| 99 × 302 | 43 044 | 3.9e-4 | 2.0e-4 | 5.0e-4 | 3.9e-4 | 1.7e-2 |
| 99 × 302, `nwchem` (angular only) | 58 720 | 3.5e-4 | 1.5e-4 | 3.5e-4 | 3.8e-4 | 1.2e-2 |
| 99 × 434 | 60 102 | 8.4e-4 | 2.1e-4 | 3.2e-4 | 4.0e-4 | 3.5e-2 |
| 150 × 302 | 65 326 | 1.6e-4 | 2.2e-5 | 2.8e-4 | 9.8e-5 | 4.2e-3 |
| **150 × 434 (meta-GGA default)** | **91 216** | **9.2e-5** | **5.5e-6** | **1.0e-4** | **4.2e-5** | **3.6e-3** |
| 150 × 590 | 105 186 | 9.9e-5 | 3.6e-6 | 6.7e-5 | 8.6e-6 | 3.5e-3 |
| flat 200 × 590 (reference check) | 354 000 | 2.4e-5 | 4.2e-6 | 2.7e-5 | 4.1e-5 | 1.2e-3 |

All values in eV. 150 × 434 is the smallest grid tested with every r2SCAN
case at or below 1e-4 eV (H2CO: 9.96e-5 TDA, 1.02e-4 Casida); the margin is
comparable to the reference's own distance from flat 200 × 590 (2-4e-5 eV).

Today's grids use the SSF partition. For water r2SCAN, against flat 200 × 974
(whose Becke and SSF partitions agree to 6.4e-7 eV; flat 150 × 590 is 4.1e-5 eV
from it at 6-31G), the 150 × 434 default is 7.8e-5 eV (6-31G) and 1.0e-5 eV
(aug-cc-pVDZ) off, and the production 75 × 302 grid 1.4e-3 and 7.6e-4 eV.

PBE on that 75 × 110 grid is 4.4e-4 eV from flat 150 × 590, and radial
pruning moves it by 1.6e-7 eV. For r2SCAN the radial shells its
pruning removes from H (50) and O (66) shift the roots; the radial count matters
more than the angular order (99 × 434 is worse than 99 × 302). SCAN is not
grid-converged even at flat 150 × 590 (1.2e-3 eV from 200 × 590), so no grid
here gets its roots to 1e-4 eV; the 150 × 434 default is 3.6e-3 eV from
flat 150 × 590. Compare codes only on the same grid.

## Polarizabilities and dispersion coefficients

**What exists.** Static molecular and atom-partitioned polarizabilities,
Casimir–Polder \\( C_6 \\) coefficients from per-atom dynamic
polarizabilities \\( \alpha^A(i\omega) \\), and many-body dispersion (MBD).
Three sources feed the \\( C_6 \\) contraction (`[rpa] c6_source`):

- `ts`: the Tkatchenko–Scheffler single-pole model (default).
- `mbd`: self-consistent dipole screening of the TS polarizabilities. This is
  the full-range screening of Tkatchenko et al. 2012 (Gaussian-damped dipole
  tensor, no Fermi range separation), not the range-separated screening of
  MBD@rsSCS.
- `pdep`: dynamic PDEP-RPA polarizabilities (`examples/water-c6-pdep.toml`,
  `examples/argon-c6-rpa-pbe.toml`).

**MBD@rsSCS dispersion energy.** `ferric.mbd_rsscs_energy(mol, volume_ratios,
functional=... | beta=...)` (Rust: `ferric_rpa::dispersion::mbd_rsscs_energy`)
computes the MBD@rsSCS energy of Ambrosetti et al. 2014 for a finite molecule,
standalone (no SCF). Inputs are per-atom Hirshfeld volume ratios, which scale
the free-atom α, C6 and R_vdW (Z = 1–54). The polarizabilities are screened
with the short-range part (1 − f) of the Gaussian-damped dipole tensor on
libMBD's 15-point imaginary-frequency grid; the energy couples the screened
oscillators through the long-range part f of the bare dipole tensor, with
the Fermi function f(R) = 1/(1 + exp(−6(R/(β(R_A + R_B)) − 1))). β is
functional dependent: PBE 0.83, PBE0 and HSE06 0.85; any other functional
needs an explicit `beta`. It returns the energy and the screened α₀, C6,
R_vdW and ω per atom, and raises on a polarization catastrophe (a
non-positive coupled-oscillator eigenvalue). No periodic systems. As a
dispersion correction on a Kohn–Sham SCF it is `[dft] dispersion = "mbd"` /
`run_dft(dispersion="mbd")`, which take the volume ratios from the converged
density (reported as `DftResult.volume_ratios`) and add the energy and its
analytic gradient (see [SCF and DFT](./scf.md#dispersion-correction-mbdrsscs)).

The `argon-c6-rpa-pbe.toml` header records C6(Ar–Ar) = 56.4 a.u. at
RPA@PBE/aug-cc-pVTZ against the DOSD value 64.3 (−12%). **Which of TS and
PDEP-RPA gives better molecular \\( C_6 \\) is not established.**

Use an augmented basis for any polarizability or \\( C_6 \\): without diffuse
functions the dipole response is badly underestimated.

**TDHF/RPAx \\( C_6 \\) is a measured negative.** \\( C_6 \\) built on the
RPAx@PBE kernel stays about 63% low regardless of the gap. Its static
polarizability is not established either: at a physical scissor (0.36 Ha)
water/cc-pVDZ gives an isotropic α of 5.20 a.u. against the DOSD 9.64 a.u.
(−46%). The 9.24 a.u. quoted in the example's header comes from
`scissor = 0`, where the tensor has a negative diagonal component, and that
setting is refused. `method.kind = "tdhf-static-polarizability"` computes
static α only. It needs a KS reference (`[rpa] xc`), and at the default
`[gw] scissor = 0` it can hit an excitonic instability, which is reported as
an error rather than a negative α; `examples/water-tdhf-static-alpha.toml`
sets `scissor = 0.36` Ha to avoid it.

## Cite

RPA with exchange: Ángyán, Liu, Toulouse & Jansen 2011 (RPAx-I, RPAx-II);
Toulouse, Zhu, Savin, Jansen & Ángyán 2011 (SOSEX, SO1, SO2); Heßelmann
2012 (RPAX2); Szabo & Ostlund 1977; atomic correlation energies:
Chakravorty et al. 1993. PDEP: Wilson, Gygi & Galli 2008. RI-RPA quadrature: Eshuis, Yarkony & Furche
2010; minimax grids: Kaltak, Klimeš & Kresse 2014. GW: Hedin 1965; GW100:
van Setten et al. 2015. TDDFT review: Dreuw & Head-Gordon 2005. TS:
Tkatchenko & Scheffler 2009; MBD: Tkatchenko et al. 2012; MBD@rsSCS: Ambrosetti
et al. 2014. Full entries in
[References](../reference/references.md).
