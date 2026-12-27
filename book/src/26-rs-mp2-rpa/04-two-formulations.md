# The two formulations in the code {#two-formulations}

<!-- status: ready; registry: rs-mp2-rpa, u-rs-mp2-rpa -->

MP2 lets every pair of electrons interact once through a ring of two
particle–hole excitations, and it does so without screening. Two
polarizable fragments far apart then correlate too strongly, because the
medium between them never weakens the interaction. The dRPA screens the
interaction by summing rings of every length. `rs_mp2_lr_rpa` keeps
full-Coulomb MP2, exchange and cross term included, and adds dRPA rings
beyond second order. Its two formulations differ in which of those rings
they keep.

The plan:

1. write both energies and check their second and third orders
   (@sec:two-formulations-energies) and their limits (@sec:two-formulations-limits);
2. explain the terf long range, which has no positive definite kernel
   (@sec:two-formulations-terf);
3. read the code, a run on water, the options and the anchors.

| Entry point | Location |
|---|---|
| Rust | `ferric-rpa/src/rs_mp2_rpa.rs::{rs_mp2_lr_rpa,RsMp2RpaFormulation,RsMp2RpaConfig,RsMp2RpaResult}` |
| CLI | `method.kind = "rs-mp2-rpa"` with `[mp2] formulation`, `omega`, `attenuator`, `r0`, `terf_omega`, `frozen_core`, `auxbasis` (`examples/water-rs-mp2-rpa.toml`) |
| Python | `run_rs_mp2_rpa(mol, basis_set, auxbasis, omega_ang=, formulation=, attenuator=, r0=, terf_omega=, frozen_core=)` |

## The energies {#two-formulations-energies}

With the components (@eq:cross-term-1) and $\Delta E_{\mathrm{dRPA}}[v] = E_{\mathrm{dRPA}}[v] - 2E_{\mathrm{OS}}[v]$,

$$ E^{\mathrm{lr\text{-}rings}}_c = E_{\mathrm{MP2}}[\mathrm C] + \Delta E_{\mathrm{dRPA}}[\mathrm{lr}] \qquad (\texttt{lr-rings}, \text{ default}), \label{eq:two-formulations-1} $$

$$ E^{\mathrm{mixed\text{-}rings}}_c = E_{\mathrm{MP2}}[\mathrm C] + \Delta E_{\mathrm{dRPA}}[\mathrm C] - \Delta E_{\mathrm{dRPA}}[\mathrm{sr}] \qquad (\texttt{mixed-rings}). \label{eq:two-formulations-2} $$

The first is MP2 + LR rings. It replaces the long-range direct rings of MP2
with their dRPA resummation. The second is MP2 + LR + mixed rings. It
screens every ring with the full operator and then removes the screening
from the purely short-range rings. Each bracket uses one operator's fitted
integrals for both of its terms. With erf every $E_{\mathrm{dRPA}}$ is a
full-rank PDEP evaluation (section @sec:pdep; `trunc_thresh` is 0 by
default). With terf, $E_{\mathrm{dRPA}}[\mathrm{lr}]$ of `lr-rings` is the signed
log-determinant of section @sec:two-formulations-terf, and the two dRPA
energies are PDEP evaluations with Coulomb and terfc.

Scale every integral by $\lambda$. Both energies then have the
second-order term $E_{\mathrm{MP2}}[\mathrm C]$, exchange and the cross term
$X$ included, because each bracket starts at third order (section
@sec:cross-term-rule). At third order, from (@eq:cross-term-3),

$$ E^{\mathrm{lr\text{-}rings}\,(3)}_c = E^{(3)}_{\mathrm{dRPA}}[\mathrm{lr}], \qquad E^{\mathrm{mixed\text{-}rings}\,(3)}_c = E^{(3)}_{\mathrm{dRPA}}[\mathrm C] - E^{(3)}_{\mathrm{dRPA}}[\mathrm{sr}] . \label{eq:rsrpa-forms-orders} $$

In one mode, write $k = k_s + k_l$ and use (@eq:rsrpa-one-mode-series):

$$ E^{\mathrm{mixed\text{-}rings}\,(3)}_c - E^{\mathrm{lr\text{-}rings}\,(3)}_c = \frac{(k_s + k_l)^3 - k_s^3 - k_l^3}{4\Delta^2} = \frac{3k_sk_l(k_s + k_l)}{4\Delta^2} : \label{eq:rsrpa-forms-one-mode} $$

these are the third-order rings with both short- and long-range
interactions. `mixed-rings` keeps them and `lr-rings` drops them. Neither formulation keeps the
purely short-range rings beyond second order. The direct part of the cross term $X$ of (@eq:cross-term-2)
is the second-order ring with one short-range and one long-range
interaction; the mixed rings of `mixed-rings` are that coloring at third order and
beyond.

The boxes that follow check this classification at orders 2 and 3. It holds at
every order $n$, for the following reason. The $n$th-order ring energy
$P_n(\mathbf K)$ of the recursion (@eq:cross-term-3) is a homogeneous
polynomial of degree $n$ in the entries of $\mathbf K$. Expand
$P_n(\mathbf K_{\mathrm{sr}} + \mathbf K_{\mathrm{lr}})$ into its $2^n$
colorings, one range per interaction. Exactly one coloring has every
interaction short-range, and it equals $P_n(\mathbf K_{\mathrm{sr}})$; exactly
one has every interaction long-range, and it equals
$P_n(\mathbf K_{\mathrm{lr}})$. The order-$n$ term of `mixed-rings`,
$P_n(\mathbf K_{\mathrm C}) - P_n(\mathbf K_{\mathrm{sr}})$, is therefore every
coloring except the pure short-range one, and that of `lr-rings`, $P_n(\mathbf K_{\mathrm{lr}})$,
is the pure long-range one alone. `scripts/rs_mp2_rpa_ring_orders.py`
checks the one-mode form of this statement through fifth order; it is not a
registered proof and binds no box.

The two corrections therefore live on different scales at the same
$\omega$. By (@eq:rsrpa-forms-one-mode), `mixed-rings` − `lr-rings` is first order in $k_l$
($3k_s^2k_l/4\Delta^2$ at leading order), while the correction of `lr-rings` itself,
$k_l^3/(4\Delta^2)$, is third order. In the water run of section
@sec:two-formulations-run, at the one default $\omega = 0.420$ Å$^{-1}$,
the correction of `lr-rings` is 2.48 µHa and that of `mixed-rings` is 2.16 mHa, a factor of 870. A
`mixed-rings` run at the default $\omega$ is not an `lr-rings` run with more rings
added: it moves the energy about three orders of magnitude further. An
$\omega$ chosen for one formulation is therefore not a sensible choice for
the other. The code keeps one default for both (section @sec:two-formulations-options), and neither
value is benchmarked in ferric (section @sec:two-formulations-known-limits).

> **Verified equation @eq:rsrpa-forms-orders** · second order is full MP2; the third-order rings of each formulation
>
> On the many-mode model of section @sec:cross-term with $\mathbf K_{\mathrm C} = \mathbf K_{\mathrm{sr}} + \mathbf K_{\mathrm{lr}}$,
> the $\lambda^2$ Taylor coefficients of the transcribed (@eq:two-formulations-1) and (@eq:two-formulations-2),
> taken by a Cauchy integral of the plasmon energy, equal
> $E_{\mathrm{MP2}}[\mathrm C]$ to $10^{-12}$ relative; the $\lambda^3$
> coefficients equal $E^{(3)}[\mathrm{lr}]$ and $E^{(3)}[\mathrm C] - E^{(3)}[\mathrm{sr}]$
> from the ring recursion (@eq:cross-term-3) to $10^{-11}$, and their difference is not
> zero.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_rs_mp2_rpa_sympy.py`, checks `b-form-second-order`, `t-form-second-order`, `b-form-third-order`, `t-form-third-order`, `mixed-rings-nonzero` |
> | Negative control | the runner subtracts $E_{\mathrm{OS}}[\mathrm{lr}]$ once instead of twice in `lr-rings`, and drops the $2E_{\mathrm{OS}}[\mathrm{sr}]$ that `mixed-rings` adds back; each turns its second-order check red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa` |
> | Code test | `rs_mp2_rpa_h2o_cc_pvdz_vs_pyscf` in `crates/ferric-rpa/tests/validation_rs_mp2_rpa_pyscf.rs` |
>
> <!-- verified: id=rsrpa.forms.orders; script=scripts/rpa_rs_mp2_rpa_sympy.py; claim=b-form-second-order; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa; rust_test=ferric-rpa/tests/validation_rs_mp2_rpa_pyscf.rs::rs_mp2_rpa_h2o_cc_pvdz_vs_pyscf; registry=rs-mp2-rpa -->

> **Verified equation @eq:rsrpa-forms-one-mode** · the mixed rings in one mode
>
> With $E_{\mathrm{dRPA}}(k)$ of (@eq:rsrpa-one-mode-series), the $\lambda^3$ term of `lr-rings` is
> $k_l^3/(4\Delta^2)$, that of `mixed-rings` is $\big((k_s + k_l)^3 - k_s^3\big)/(4\Delta^2)$,
> and `mixed-rings` − `lr-rings` is $3k_sk_l(k_s + k_l)/(4\Delta^2)$, symbolically.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_rs_mp2_rpa_sympy.py`, checks `one-mode-b-second`, `one-mode-b-third`, `one-mode-t-third`, `one-mode-t-minus-b` |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/rs_mp2_rpa.rs::RsMp2RpaFormulation` |
>
> <!-- verified: id=rsrpa.forms.one-mode; script=scripts/rpa_rs_mp2_rpa_sympy.py; claim=one-mode-t-minus-b; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/rs_mp2_rpa.rs::RsMp2RpaFormulation; registry=rs-mp2-rpa -->

## The limits {#two-formulations-limits}

As $\omega \to 0$ the erf operator vanishes: $v_{\mathrm{lr}} = 0$ and
$v_{\mathrm{sr}} = 1/r$. Then $\Delta E_{\mathrm{dRPA}}[\mathrm{lr}] = 0$ in
`lr-rings` and the two brackets of `mixed-rings` cancel. As $\omega \to \infty$,
$v_{\mathrm{sr}} = 0$. So

$$ \lim_{\omega\to0} E^{\mathrm{lr\text{-}rings}}_c = \lim_{\omega\to0} E^{\mathrm{mixed\text{-}rings}}_c = E_{\mathrm{MP2}}[\mathrm C], \qquad \lim_{\omega\to\infty} E^{\mathrm{lr\text{-}rings}}_c = \lim_{\omega\to\infty} E^{\mathrm{mixed\text{-}rings}}_c = E_{\mathrm{MP2}}[\mathrm C] + \Delta E_{\mathrm{dRPA}}[\mathrm C] : \label{eq:rsrpa-forms-limits} $$

MP2 at one end, and MP2 with every ring beyond second order screened at the
other.

The terf attenuator satisfies the same split identity, so it has the same
limits with the direction reversed: $\omega = 1/(r_0\sqrt2)$, so a large
$r_0$ gives MP2 and a small $r_0$ gives MP2 + ΔdRPA.

> **Verified limits** · $\omega \to 0$ and $\omega \to \infty$
>
> On the model, removing the long-range factor gives $E_{\mathrm{MP2}}[\mathrm C]$
> from both transcriptions, and removing the short-range factor gives
> $E_{\mathrm{MP2}}[\mathrm C] + E_{\mathrm{dRPA}}[\mathrm C] - 2E_{\mathrm{OS}}[\mathrm C]$,
> to $10^{-14}$.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_rs_mp2_rpa_sympy.py`, checks `omega-to-zero`, `omega-to-infinity` |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa` |
> | Code test | `omega_to_zero_reduces_to_mp2`, `omega_to_infinity_is_mp2_plus_delta_drpa`, `mixed_rings_omega_to_zero_reduces_to_mp2`, `mixed_rings_omega_to_infinity_is_mp2_plus_delta_drpa`, `terf_large_r0_reduces_to_mp2`, `terf_small_r0_is_mp2_plus_delta_drpa` in `crates/ferric-rpa/src/rs_mp2_rpa.rs` (H2; the terf tests skip without the interpolation tables) |
>
> <!-- verified: id=rsrpa.forms.limits; script=scripts/rpa_rs_mp2_rpa_sympy.py; claim=omega-to-infinity; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa; rust_test=ferric-rpa/src/rs_mp2_rpa.rs::omega_to_infinity_is_mp2_plus_delta_drpa; registry=rs-mp2-rpa -->

The terf tests reach their limits at different distances. On H2 / cc-pVDZ,
built from the `1fa635be6` sources, `lr-rings` equals RI-MP2 to $8.2\times10^{-13}$ Ha
and `mixed-rings` to $2.1\times10^{-9}$ Ha at $r_0 = 20$ Bohr. At $r_0 = 0.05$ Bohr, the
smallest the tables reach, `lr-rings` is $-1.79\times10^{-4}$ Ha and `mixed-rings`
$-7.1\times10^{-9}$ Ha from MP2 + ΔdRPA[C], inside the test's
$5\times10^{-4}$ Ha bar. The residual is the finite range of terf at
$\omega \approx 14$ Bohr⁻¹, the same truncation the erf test removes with
$\omega = 200$ Bohr⁻¹.

## The terf long range {#two-formulations-terf}

### Why the terf kernel is not positive definite {#two-formulations-terf-indefinite}

A Coulomb-like kernel is positive definite when every nonzero charge
distribution has positive self-interaction through it. Coulomb, erf, erfc
and terfc pass. terf fails, and a two-charge picture shows why. Put $+q$ at
the origin and $-q$ at distance $r$. With a kernel $w$ that is finite at
zero separation, the self-interaction is

$$ (\rho|w|\rho) = q^2\big[2w(0) - 2w(r)\big], $$

negative as soon as $w(r) > w(0)$. The erf kernel $\operatorname{erf}(\omega r)/r$
is largest at $r = 0$. The terf kernel switches on near $r = r_0$ instead
(@eq:erf-terf-2): for $r_0\omega > 1/\sqrt2$ its curvature at the origin,
$\tau_3$ of (@eq:op-terf-curvature-constraint), is positive, and it rises to
a maximum at $1.26$ to $1.39\,r_0$ for $r_0\omega = 1$, 2 and 4. At $r_0\omega = 2$, $w(0) = 0.041/r_0$ and
$w(r_0) = 0.500/r_0$, so the pair at separation $r_0$ has interaction
$-0.917\,q^2/r_0$. At $r_0\omega = 1/\sqrt2$ the maximum sits at the origin
and the two-charge argument does not apply, but the Fourier transform
$\cos(kr_0)\,e^{-k^2/4\omega^2}$ is still negative at $kr_0 = \pi$ (section
@sec:erf-terf-properties-decide-integrals-used), so the kernel is
indefinite for every finite $r_0$ and $\omega$. A density modulated at
wavelength near $2r_0$ lowers its energy through terf.

> **Verified claim** · the two-charge interaction of the terf kernel
>
> With $W(r) = \operatorname{terf}(r)/r$, $W(0) = (2\omega/\sqrt\pi)\,e^{-\omega^2r_0^2}$
> and $W(r_0) = \operatorname{erf}(2\omega r_0)/(2r_0)$ symbolically. The pair
> interaction $2W(0) - 2W(r_0)$ is $-0.165$, $-0.917$ and $-1.000\,q^2/r_0$ at
> $r_0\omega = 1$, 2 and 4, and $+0.013\,q^2/r_0$ at $1/\sqrt2$. The
> maximum of $W$ lies at $1.32$, $1.39$ and $1.26\,r_0$ for $r_0\omega = 1$,
> 2 and 4. The momentum-space integral of
> $\cos(kr_0)e^{-k^2/4\omega^2}$, which uses no real-space kernel, reproduces
> the pair interaction to $3\times10^{-22}$, and the transform is negative at
> $kr_0 = \pi$ for every $\omega$ and $r_0$ tried.
>
> | | |
> |---|---|
> | Proof | `scripts/terf_kernel_sign_sympy.py`, checks `two-charge`, `two-charge-fourier` |
> | Negative control | the first error function takes $r + r_0$; the transform loses its cosine; each turns its check red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa` |
>
> <!-- verified: id=rsrpa.terf-two-charge; script=scripts/terf_kernel_sign_sympy.py; claim=two-charge; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/rs_mp2_rpa.rs::rs_mp2_lr_rpa; registry=rs-mp2-rpa -->

What does that do to the fit? The metric $V_{\mathrm t} = (P|\operatorname{terf}|Q)$
inherits the sign. On Ne$_2$ at 3.6 Å with aug-cc-pVDZ-RIFIT and
$r_0 = 1.35$ Å, 68, 78 and 70 of its 144 eigenvalues are negative at
$r_0\omega = 1/\sqrt2$, 2 and 4 (`testdata/reference/ne2_terf_signed_fit.json`).
An indefinite matrix has no real $M$ with $M^{\mathsf T}M = V_{\mathrm t}^{-1}$,
so the factorization (@eq:factorization-and-metric-1) does not exist. A
factor built from the positive eigenvalues alone describes a different,
positive definite kernel (section @sec:factorization-and-metric-signed).

### The signed factor {#two-formulations-terf-signed}

ferric never fits terf. It fits Coulomb and terfc, both positive definite,
each by Cholesky in its own metric, and takes the difference. That is
(@eq:factorization-and-metric-signed): a factor with $2N_{\mathrm{aux}}$ rows and
signature $\boldsymbol\Sigma = \operatorname{diag}(\mathbf 1, -\mathbf 1)$.
Three properties make it the right construction.

- Each fit is the stationary fit of its own positive definite kernel, so
  each error is second order in its own residual (section
  @sec:factorization-and-metric-factorization).
- For a density in the auxiliary span it reproduces $d^{\mathsf T}V_{\mathrm t}d$
  exactly, negative modes included.
- The split is exact on the fitted integrals,
  $(ia|jb)_{\mathrm{lr}} = (ia|jb)_{\mathrm C} - (ia|jb)_{\mathrm{sr}}$, so
  (@eq:cross-term-2) holds exactly for them, and the long-range MP2
  components and the long-range dRPA of `lr-rings` share one set of integrals with the
  Coulomb and terfc ones.

MP2 needs only the integrals: `ferric-mo/src/pair_blocks.rs::signed_pair_block`
forms each pair block with two GEMMs. The dRPA energy needs a determinant.
Sylvester's identity (@eq:factorization-and-metric-signed-sylvester) moves it
from the excitation space to the $2N_{\mathrm{aux}}$-dimensional space,
with $\boldsymbol\Sigma$ inside. $\boldsymbol\Sigma\mathbf B\chi_0\mathbf B^{\mathsf T}$
is not symmetric, so `ferric-rpa/src/energy.rs::eval_signed_trace_log_summands`
takes its log-determinant by LU. The frequency integral equals the plasmon
energy of the indefinite kernel while the determinant stays positive at
every frequency. In one mode that is the condition under which the square
root of (@eq:rsrpa-one-mode-series) is real, $k > -\Delta/2$: a negative
coupling stronger than that makes the reference unstable, and the LU routine
refuses the nonpositive determinant.

### The sign of the long-range correction {#two-formulations-terf-sign}

In one mode the bracket $\Delta E_{\mathrm{dRPA}}(k) = E_{\mathrm{dRPA}}(k) + k^2/(4\Delta)$
has the sign of $k$ for every $k > -\Delta/2$. With
$s = \sqrt{1 + 2k/\Delta}$, which is positive exactly on that range,
$k = \Delta(s-1)(s+1)/2$ and the bracket is
$\Delta\,(s-1)^3(s+3)/16$, so its sign is that of $s - 1$, which is that of $k$.
A positive coupling, the only kind a positive definite kernel has, gives a
positive bracket: the higher rings screen and weaken the correlation. A
negative mode gives a negative bracket: the higher rings deepen it. The
terf kernel has negative modes, so the correction of `lr-rings` with terf need not have
the screening sign. The one-mode model shows how the sign can flip; it does
not predict the many-mode sign.

> **Verified claim** · the sign of the one-mode bracket
>
> $\tfrac12\big(\sqrt{\Delta(\Delta+2k)} - \Delta - k\big) + k^2/(4\Delta)$
> equals $\Delta(s-1)^3(s+3)/16$ symbolically, and a scan over
> $-\Delta/2 < k \le 5\Delta$ finds the sign of $k$. The frequency integral
> $\frac1{2\pi}\int_0^\infty[\ln(1+p) - p]\,d\omega$ with
> $p = 2\Delta k/(\Delta^2 + \omega^2)$ equals the closed form to $10^{-19}$ at
> seven couplings from $-0.45\Delta$ to $5\Delta$. At $k \le -\Delta/2$ the
> determinant $1 + p(0)$ is nonpositive.
>
> | | |
> |---|---|
> | Proof | `scripts/terf_kernel_sign_sympy.py`, checks `one-mode-sign`, `one-mode-integral` |
> | Negative control | the shift $k^2/(2\Delta)$ replaces $k^2/(4\Delta)$; the check turns red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/energy.rs::eval_signed_trace_log_summands` |
>
> <!-- verified: id=rsrpa.terf-one-mode-sign; script=scripts/terf_kernel_sign_sympy.py; claim=one-mode-sign; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/energy.rs::eval_signed_trace_log_summands; registry=rs-mp2-rpa -->

The measurement is the counterpoise interaction energy of $\Delta E_{\mathrm{dRPA}}[\mathrm{lr}]$
on Ne$_2$ at 3.6 Å, aug-cc-pVDZ / aug-cc-pVDZ-RIFIT, $r_0 = 1.35$ Å, in µHa.
Every column comes from one run of
`terf_lr_matches_independent_constructions_ne2`
(`crates/ferric-rpa/tests/terf_signed_fit.rs`), built from the `1fa635be6`
sources. The ferric column is `rs_mp2_lr_rpa`; the other four are the
constructions the test builds from the raw integrals
(`scripts/gen_terf_signed_fit_refs.py` records them in
`testdata/reference/ne2_terf_signed_fit.json`):

| $r_0\omega$ | ferric | Coulomb RI − terfc RI | signed pseudo-inverse of $V_{\mathrm t}$ | Coulomb-fitted densities, $V_{\mathrm t}$ between | positive eigenvalues of $V_{\mathrm t}$ only |
|---|---|---|---|---|---|
| 2 | −3.1143 | −3.1141 | −3.1141 | −3.1965 | +23.6172 |
| 4 | −5.3226 | −5.3226 | −5.3217 | −5.5193 | +82.9808 |

The same quantity with the full Coulomb operator, from the JSON file, is
$+9.56$ µHa. ferric and the next three constructions agree to within
0.20 µHa, inside the test's 0.5 µHa bar; ferric's dimer and monomer
$E_{\mathrm{MP2}}$ pieces equal Coulomb RI − terfc RI to $2\times10^{-16}$ Ha. The positive-subspace fit misses by 27 and 88 µHa
and has the opposite sign: it computes the interaction under the positive
part of the kernel alone.

Interpretation, on this one system: with terf, the long-range correction of `lr-rings`
binds Ne$_2$ more strongly, where the Coulomb ring correction binds it less.
That sign belongs to the kernel, since three independent fits give it. No
benchmark yet says whether it helps or hurts accuracy.

### What the code refuses, and why {#two-formulations-terf-refusals}

- **A terf metric factor.** `ferric-mo/src/metric.rs::metric_inverse_sqrt`
  returns an error for terf: an indefinite metric has no inverse square root.
- **PDEP truncation with `lr-rings` and terf** (`trunc_thresh > 0`). Truncation keeps
  the leading modes of a symmetric static dielectric matrix. The signed
  log-determinant forms no symmetric matrix and no eigenvalues, so there is
  nothing to truncate.
- **The Laplace $\chi_0$ backend with `lr-rings` and terf.** The signed route
  implements one $\chi_0$: dense, with the exact energy denominator at each
  frequency.
- **The Boys-screened $\chi_0$ with `lr-rings` and terf.** The signed route has no
  screened build.
- **The inverse dielectric with `lr-rings` and terf** (`need_inv_dielectric_freq`).
  The signed route returns only the per-frequency energy summands.
- **A nonpositive determinant** at any frequency, in
  `eval_signed_trace_log_summands`: its logarithm is not real and the
  plasmon formula does not hold there.
- **Schwarz screening of terf integrals** (section
  @sec:erf-terf-properties-decide-integrals-used): a kernel that is not
  positive definite has no Cauchy–Schwarz bound.

The first five refusals come from `refuse_unsupported_signed_drpa`, which
runs only when `lr-rings` is requested with terf, before any integral is built. Four
of them are option refusals (`trunc_thresh`, the Laplace $\chi_0$, the
Boys-screened $\chi_0$, `need_inv_dielectric_freq`) and return
`FerricError::Unsupported { feature, reason }`: `feature` names the option as
the caller set it, `reason` gives the cause and the supported alternative
(`trunc_thresh = 0`, dense $\chi_0$). `crates/ferric-rpa/tests/terf_refusals.rs`
triggers each on a closed-shell reference, and truncation also on an
open-shell one, and shows that erf
with `lr-rings` and terf with `mixed-rings` take the same options. `mixed-rings` with terf needs none of them:
its dRPA energies use Coulomb and terfc. The CLI reads `trunc_thresh`
and the grid keys (`n_quad`, `quadrature`, `u0`) from `[rpa]` for `rs-mp2-rpa`; the
others are reachable from Rust through `RsMp2RpaConfig::drpa` only. The Python
binding maps `Unsupported` to `NotImplementedError`.

## In the code {#two-formulations-code}

Both energies are one sum, $E_{\mathrm{MP2}}[\mathrm C] + \sum_k s_k\,
\Delta E_{\mathrm{dRPA}}[r_k]$, and the code stores the terms rather than
two hand-written arms. `RsMp2RpaFormulation::terms` lists the
$(r_k, s_k)$:

<!-- excerpt: ferric-rpa/src/rs_mp2_rpa.rs::terms -->
```rust
Self::LrRings => &[(Range::Lr, 1.0)],
Self::MixedRings => &[(Range::Full, 1.0), (Range::Sr, -1.0)],
```

`Rings::assemble` applies them to one operator set's pieces:

<!-- excerpt: ferric-rpa/src/rs_mp2_rpa.rs::assemble -->
```rust
let mut e_corr = full.e_mp2;
// ...
for &(range, sign) in formulation.terms() {
    let delta = self.delta(range);
    e_corr += sign * delta;
```

- `Range::Full`, `Range::Lr` and `Range::Sr` are $\mathrm C$, lr and sr.
  `self.delta(range)` is $\Delta E_{\mathrm{dRPA}}[r]$ of
  (@eq:two-formulations-2): the ring energy of that range minus its `dmp2`.
  `full.e_mp2` is $E_{\mathrm{MP2}}[\mathrm C]$, so the `lr-rings` sum is
  (@eq:two-formulations-1).
- `dmp2` is $2E_{\mathrm{OS}}$ for a closed-shell reference and $d$ of
  (@eq:rsrpa-open-shell-d) for an open-shell one; `assemble` does not know
  which.
- A scan computes a range's ring energy only if a requested formulation has a
  term on it (`ranges_needed`). The lr term also fills `e_drpa_lr` and the
  diagnostic `e_corr_split` $= E_{\mathrm{MP2}}[\mathrm{sr}] +
  E_{\mathrm{dRPA}}[\mathrm{lr}]$ (@eq:cross-term-6); the C and sr terms fill
  the two brackets `e_delta_drpa_full` and `e_delta_drpa_sr`.
- With terf, the lr `parts` come from the signed MP2 kernel
  `ferric-mp2/src/rimp2.rs::spin_components_from_signed_b_ov` and the lr ring
  energy from `ferric-rpa/src/energy.rs::signed_drpa_energy`; the assembly is
  the same.

| Symbol | Code |
|---|---|
| $E_{\mathrm{MP2}}[v]$, $2E_{\mathrm{OS}}[v]$ | `self.terms[range]` `.e_mp2`, `.dmp2` |
| $E_{\mathrm{dRPA}}[\mathrm{lr}]$, $[\mathrm C]$, $[\mathrm{sr}]$ | `self.terms[range].ring` for `Range::Lr`, `Range::Full`, `Range::Sr` |
| $v_{\mathrm{lr}}$, $v_{\mathrm{sr}}$ | `Operator::erf(ω)`, `Operator::erfc(ω)`, or `terf(r0)`, `terfc(r0)` (with `terf_omega`: `terf_with_omega`, `terfc_with_omega`) |

Every call computes the MP2 components of all three operators, so the
result always carries `e_mp2_full`, `e_sr_mp2`, `e_lr_mp2` and
`e_dmp2_lr` $= 2E_{\mathrm{OS}}[\mathrm{lr}]$. `lr-rings` makes one dRPA evaluation,
`mixed-rings` two.

**RI.** Coulomb, erfc and terfc are each fitted in their own metric by
Cholesky; erf by a symmetric $V^{-1/2}$ from an eigendecomposition with
modes below $10^{-10}$ dropped (`ferric-mo/src/metric.rs::metric_inverse_sqrt`).
For erf the fitted $(ia|jb)_{\mathrm C}$ is therefore not exactly
$(ia|jb)_{\mathrm{sr}} + (ia|jb)_{\mathrm{lr}}$, and the decomposition
(@eq:rsrpa-forms-orders)–(@eq:rsrpa-forms-one-mode), which compares
operators, holds up to the fitting differences. For terf the split is exact
on the fitted integrals (section @sec:two-formulations-terf-signed). Second
order is unaffected either way: each bracket of (@eq:two-formulations-1) and
(@eq:two-formulations-2) uses one operator's integrals, so it starts at
third order for any fit.

## A run on water {#two-formulations-run}

Water in cc-pVDZ, both formulations and both attenuators at their defaults,
from the `4cd32d995` build, on the exact-J/K reference the anchors use. The
`os.environ` line points at the repository's `terf-tables/`:

```python
import os

os.environ.setdefault("FERRIC_TERF_TABLE_DIR", "terf-tables")  # the terf and terfc interpolation tables
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

for att in ("erf", "terf"):                    # erf at omega = 0.420 A^-1; terf at r0 = 1.6828 A
    b, t = (ferric.run_rs_mp2_rpa(mol, bs, aux, attenuator=att, formulation=f, scf_jk="exact")
            for f in ("lr-rings", "mixed-rings"))
    print(f"{att:4s}  E_MP2[C] = {b.e_mp2_full:.8f}  E_MP2[lr] = {b.e_lr_mp2:.8f}  2E_OS[lr] = {b.e_dmp2_lr:.8f}")
    print(f"      lr-rings: E_dRPA[lr] = {b.e_drpa_lr:.8f}  E_c = {b.e_corr:.8f}  split = {b.e_corr_split:.8f}")
    print(f"      mixed-rings: dRPA[C] - 2E_OS[C] = {t.e_delta_drpa_full:.8f}  dRPA[sr] - 2E_OS[sr] = {t.e_delta_drpa_sr:.8f}  E_c = {t.e_corr:.8f}")
```

```text
erf   E_MP2[C] = -0.20403346  E_MP2[lr] = -0.00014733  2E_OS[lr] = -0.00019046
      lr-rings: E_dRPA[lr] = -0.00018798  E_c = -0.20403098  split = -0.19883623
      mixed-rings: dRPA[C] - 2E_OS[C] = 0.07366088  dRPA[sr] - 2E_OS[sr] = 0.07150210  E_c = -0.20187468
terf  E_MP2[C] = -0.20403346  E_MP2[lr] = -0.00000244  2E_OS[lr] = -0.00000318
      lr-rings: E_dRPA[lr] = -0.00000318  E_c = -0.20403345  split = -0.20407882
      mixed-rings: dRPA[C] - 2E_OS[C] = 0.07366088  dRPA[sr] - 2E_OS[sr] = 0.07373945  E_c = -0.20411203
```

With erf, `lr-rings` lies 2.48 µHa above MP2 and `mixed-rings` 2.16 mHa above it; the
`split` sum (@eq:cross-term-6) lies 5.20 mHa above, the cross term and the
long-range exchange it drops. With terf at the default $r_0 = 3.18$ Bohr
the long-range MP2 energy is only 2.4 µHa, so `lr-rings` is within 0.01 µHa of MP2.
`mixed-rings` is 78.6 µHa below MP2 there: its short-range bracket is larger than its
Coulomb one.

## Options {#two-formulations-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `formulation` | `"lr-rings"`, `"mixed-rings"` | `"lr-rings"` | (@eq:two-formulations-1) or (@eq:two-formulations-2) |
| `omega` | positive, Å⁻¹ at the CLI and Python (Bohr⁻¹ in Rust) | 0.420 Å⁻¹ = 0.222 Bohr⁻¹ | erf/erfc split; ignored with terf |
| `attenuator` | `"erf"`, `"terf"` | `"erf"` | operator shape; terf needs the interpolation tables (`FERRIC_TERF_TABLE_DIR`) |
| `r0` | positive, Å (Bohr in Rust) | 3.18 Bohr, so that $1/(r_0\sqrt2) \approx 0.222$ Bohr⁻¹ | terf length |
| `terf_omega` | positive, Å⁻¹ | unset: $\omega = 1/(r_0\sqrt2)$ | terf sharpness decoupled from $r_0$ |
| `frozen_core` | integer | 0 | applied to every MP2 and dRPA call |

The dRPA runs at full rank by default (`RsMp2RpaConfig::drpa`, a
`PdepRpaConfig` with `trunc_thresh = 0`). Every dRPA term runs on the elliptic
grid of section @sec:quadratures-elliptic, built once from the orbital energies.
The CLI reads `trunc_thresh`, `n_quad`, `quadrature` and `u0` from `[rpa]`. The choice of
$\omega$ is not benchmarked, and the CLI prints a notice saying so. The
validation page says the same in more detail: ACONF ties RI-MP2 at
$\omega \le 0.3$ Å$^{-1}$, and the aug-cc-pVTZ criterion was met only
marginally on one small subset. One default serves both formulations,
although at a given $\omega$ their corrections differ by orders of magnitude
(section @sec:two-formulations-energies).

## Open shell {#two-formulations-open-shell}

With `multiplicity > 1`, `kind = "rs-mp2-rpa"` and `run_rs_mp2_rpa` take a
UHF reference (energies only), or a ROHF one semi-canonicalized per spin.
`rs_mp2_lr_rpa` then takes `scan_impl_unrestricted`. Each operator builds one pair of spin
intermediates in one aux basis. The pair feeds the unrestricted MP2 blocks
and the spin-summed dRPA, $\boldsymbol\epsilon = \mathbf 1 + \boldsymbol\Pi_\alpha + \boldsymbol\Pi_\beta$.
The subtracted second-order term is not $2E_{\mathrm{OS}}$. It is

$$ d = E_{\alpha\beta} + \tfrac12\big(E^{\mathrm d}_{\alpha\alpha} + E^{\mathrm d}_{\beta\beta}\big), \qquad E^{\mathrm d}_{\sigma\sigma} = -\sum_{ijab\in\sigma}\frac{(ia|jb)^2}{\Delta_{ij}^{ab}}, \label{eq:rsrpa-open-shell-d} $$

the direct part of spin-orbital MP2. It equals $2E_{\mathrm{OS}}$ only when the two
spins have the same orbitals. With $d$ in place of $2E_{\mathrm{OS}}$, both forms
again equal $E_{\mathrm{MP2}}[\mathrm C]$ through second order.

The code names: per operator $v$, `ferric-mp2/src/u_rimp2.rs::u_ri_mp2_from_parts`
gives the U-MP2 blocks $E_{\alpha\alpha}$, $E_{\beta\beta}$, $E_{\alpha\beta}$
from the spin pair $B_\sigma[v]$, and `ferric-rpa/src/lib.rs::u_pdep_rpa_from_intermediates`
gives the spin-summed dRPA of section @sec:open-shell-dielectric.
$E^{\mathrm d}_{\sigma\sigma}$ is the $E_{\mathrm{OS}}$ of the closed-shell kernel
`ferric-mp2/src/rimp2.rs::spin_components_from_b_ov` run on spin $\sigma$'s
$B$ and orbital energies, and `ferric-rpa/src/rs_mp2_rpa.rs::open_shell_parts`
forms $d$ from the three blocks.
With terf the long range uses the signed factor per spin:
`ferric-mp2/src/u_rimp2.rs::u_ri_mp2_signed_from_parts` for the U-MP2 blocks,
the signed closed-shell kernel for $E^{\mathrm d}_{\sigma\sigma}$, and
`signed_drpa_energy` with one channel per spin (prefactor 2 each) for the
dRPA. The two energies are the closed-shell ones with $2E_{\mathrm{OS}}$ replaced by $d$:

$$ E^{\mathrm{lr\text{-}rings}}_c = E_{\mathrm{MP2}}[\mathrm C] + E_{\mathrm{dRPA}}[\mathrm{lr}] - d[\mathrm{lr}], \qquad
E^{\mathrm{mixed\text{-}rings}}_c = E_{\mathrm{MP2}}[\mathrm C] + \big(E_{\mathrm{dRPA}}[\mathrm C] - d[\mathrm C]\big) - \big(E_{\mathrm{dRPA}}[\mathrm{sr}] - d[\mathrm{sr}]\big), $$

with $d[v]$ of (@eq:rsrpa-open-shell-d) built from the integrals of operator $v$.

Why $d$? Expand the dRPA integrand to second order in the integrals:
$\ln(1 + x) - x = -x^2/2 + O(x^3)$, so
$E^{(2)} = -\frac{1}{4\pi}\int_0^\infty\operatorname{tr}\boldsymbol\Pi^2\,du$.
With $\boldsymbol\Pi = \boldsymbol\Pi_\alpha + \boldsymbol\Pi_\beta$ and the
prefactor 2 per spin,

$$ \operatorname{tr}\boldsymbol\Pi^2 = \sum_{\sigma\tau}\sum_{ia\in\sigma}\sum_{jb\in\tau}\frac{4\,\Delta_{ia}\Delta_{jb}\,(ia|jb)^2}{(u^2 + \Delta_{ia}^2)(u^2 + \Delta_{jb}^2)}, \qquad \int_0^\infty\frac{\Delta_1\Delta_2\,du}{(u^2 + \Delta_1^2)(u^2 + \Delta_2^2)} = \frac{\pi}{2(\Delta_1 + \Delta_2)} . $$

So $E^{(2)} = -\tfrac12\sum_{\sigma\tau}\sum(ia|jb)^2/(\Delta_{ia} + \Delta_{jb})$.
The $\alpha\alpha$ and $\beta\beta$ terms give
$\tfrac12E^{\mathrm d}_{\alpha\alpha} + \tfrac12E^{\mathrm d}_{\beta\beta}$; the
$\alpha\beta$ and $\beta\alpha$ terms together give $E_{\alpha\beta}$. That
sum is $d$, the direct (no-exchange) part of the spin-orbital MP2 energy,
$-\tfrac12\sum_{ijab}\langle ij|ab\rangle^2/\Delta_{ij}^{ab}$.

$2E_{\alpha\beta}$ equals $d$ only when
$E^{\mathrm d}_{\alpha\alpha} = E^{\mathrm d}_{\beta\beta} = E_{\alpha\beta}$,
which holds when the two spins have the same orbitals. Check the singlet
limit: run through the UHF path, $d = 2E_{\mathrm{OS}}$, the U-dRPA equals the
closed-shell dRPA (prefactors $2 + 2 = 4$), and every open-shell result
equals the restricted one. Every bracket again starts at third order, so both
forms equal the open-shell
$E_{\mathrm{MP2}}[\mathrm C] = E_{\alpha\alpha} + E_{\beta\beta} + E_{\alpha\beta}$
through second order, and the limits are (@eq:rsrpa-forms-limits) with
$d[\mathrm C]$ in place of $2E_{\mathrm{OS}}[\mathrm C]$ inside
$\Delta E_{\mathrm{dRPA}}[\mathrm C]$.

> **Verified equation @eq:rsrpa-open-shell-d** · the open-shell second-order ring
>
> On a random open-shell model ($\alpha$: 3 occupied, 3 virtual; $\beta$: 2
> occupied, 4 virtual; RI factors of rank 6 and 5), the $\lambda^2$
> coefficient of the spin-orbital plasmon energy, taken by a Cauchy integral,
> equals $d$ to $10^{-12}$ relative, and $2E_{\alpha\beta}$ misses it by more
> than $10^3$ times that bar. The frequency integral and the spin-block sum
> are checked symbolically; the `lr-rings` and `mixed-rings` forms reach $E_{\mathrm{MP2}}[\mathrm C]$
> at second order, and the singlet limit gives $d = 2E_{\mathrm{OS}}$.
>
> | | |
> |---|---|
> | Proof | `scripts/u_attenuated_sympy.py`, checks `u-ring2-equals-dmp2`, `ring2-spin-blocks`, `freq-integral`, `2eab-misses-open-shell`, `u-b-form-second-order`, `u-t-form-second-order`, `u-limits`, `singlet-dmp2` |
> | Negative control | the runner replaces $d$ by $2E_{\alpha\beta}$; `u-ring2-equals-dmp2` turns red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/rs_mp2_rpa.rs::open_shell_parts` |
> | Code test | `unrestricted_dmp2_is_the_second_order_of_the_udrpa` in `crates/ferric-rpa/src/rs_mp2_rpa.rs` |
>
> <!-- verified: id=rsrpa.open-shell-d; script=scripts/u_attenuated_sympy.py; claim=u-ring2-equals-dmp2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/rs_mp2_rpa.rs::open_shell_parts; rust_test=ferric-rpa/src/rs_mp2_rpa.rs::unrestricted_dmp2_is_the_second_order_of_the_udrpa; registry=u-rs-mp2-rpa -->

On a ROHF reference the singles energy of section
@sec:open-shell-dielectric-singles is added to the total. Both forms start
from the full second-order energy, so it belongs there once: it contains no
two-electron operator to split and is the same number at every $\omega$ and
$r_0$. `RsMp2RpaResult::e_singles` holds it, and `e_corr` stays without it.

The two spins' factors of one operator, and with terf the Coulomb pair held
beside the terfc one, are decided together on the tensor store
(`ferric-rpa/src/u_b_ov_store.rs::UStorePlan`, section
@sec:shared-intermediates-memory). The erf and terf scans can share one run
(`rs_mp2_lr_rpa_erf_terf_scan`): the terf points are computed first, while the
Coulomb pair is held, and it is dropped before the first erf point. The
results are bitwise those of the two separate scans when the budget leaves
the panels whole.
On OH, NH2 and O2
at cc-pVDZ the `mixed-rings` form matches PySCF (`DFUMP2` + `URPA`) to ≤ 1.5e-13 Ha.
Using $2E_{\alpha\beta}$ instead moves `mixed-rings` by 1.9e-4 to 3.4e-3 Ha. The `lr-rings` form
needs the erf fit, whose metric PySCF factors differently, so it is checked
against numpy on ferric's integrals (≤ 7e-14 Ha). The Boys-screened $\chi_0$
is closed shell only.

## Anchors {#two-formulations-anchors}

From `site/src/reference/validation.md` (rs-mp2-rpa is graded Proven for an
RHF reference; the open-shell row of that page is an anchor, outside the
`rs-mp2-rpa` certificate scope):

| Check | Systems | Result |
|---|---|---|
| `lr-rings` and `mixed-rings` `e_corr` vs PySCF's own `DFMP2` and `gw.rpa.RPA` per operator, default $\omega$ | H2O, C2H4, water dimer / cc-pVDZ, aug-cc-pVDZ; 20 and 40 points | $\le 2.0\times10^{-12}$ Ha; components $\le 5.5\times10^{-11}$ Ha, the erf metric shift |
| every component vs a numpy assembly on the same fitted integrals | H2O, NH3 / cc-pVDZ; H2O / aug-cc-pVDZ; $\omega$ = 0.222, 0.42 Bohr⁻¹ | $\le 4.7\times10^{-11}$ Ha |
| $\omega \to 0$ and $\omega \to \infty$ limits | same | to $4.3\times10^{-11}$ Ha |

The grade covers an RHF reference with exact J and K, the erf attenuator at
the default $\omega$, either formulation, frozen core 0, `trunc_thresh` 0 or
below, the dense eigensolver, the dense $\chi_0$ backend and sparsity, and
either the default elliptic grid or Gauss–Legendre with $u_0 = 0.5$ and 20 or 40
points. Runs with
PDEP truncation (`trunc_thresh` above 0) are outside this scope.
The terf split is checked by its limits and, for the long range of `lr-rings`, by the
Ne$_2$ comparison of section @sec:two-formulations-terf-sign; the grade does
not cover it.

## Known limits (2026-11-17) {#two-formulations-known-limits}

- Energy only, no gradient. The closed-shell RHF path is the one most of
  this section derives; the open-shell path is in section
  @sec:two-formulations-open-shell.
- No benchmark selects $\omega$ or $r_0$.
- `lr-rings` with terf is compared against independent fits on one system, Ne$_2$
  at one geometry, $r_0 = 1.35$ Å and $r_0\omega \in \{2, 4\}$. The
  open-shell terf `lr-rings` path (`open_shell_signed_parts`) is checked on one
  molecule in the large-$r_0$ limit only: OH / UHF at $r_0 = 10$ and 20 Bohr
  reaches U-RI-MP2 to $10^{-10}$ Ha
  (`open_shell_terf_b_tends_to_ump2_at_large_r0` in
  `crates/ferric-rpa/tests/terf_open_shell_anchor.rs`), against a measured
  floor of the signed log-determinant of $2.7\times10^{-12}$ Ha. No
  molecular test resolves its third-order bracket. Its signed
  log-determinant is also checked on a random model
  (`signed_logdet_matches_plasmon_open_shell` in
  `crates/ferric-rpa/src/energy.rs`).
- Two refusals of section @sec:two-formulations-terf-refusals have no
  test: the terf metric factor in `metric_inverse_sqrt` and the
  nonpositive determinant. `signed_logdet_refuses_a_nonpositive_gap`
  (`crates/ferric-rpa/src/energy.rs`) tests a different refusal, a
  nonpositive orbital gap. The four option refusals are tested in
  `crates/ferric-rpa/tests/terf_refusals.rs`, and the Schwarz refusal by
  `schwarz_and_csb_refuse_terf_as_invalid_not_unimplemented`
  (`crates/ferric-integrals/tests/operator_positivity_gate.rs`).
- No test compares the shared path of `lr-rings` with independent
  `ri_mp2_spin_components` and `run_pdep_rpa` calls inside ferric (section
  @sec:shared-intermediates).

## Sources

| Source | Used for |
|---|---|
| section @sec:cross-term-split-energy | (@eq:two-formulations-1)–(@eq:rsrpa-forms-one-mode), the limits |
| `crates/ferric-rpa/src/rs_mp2_rpa.rs` (`Rings::assemble`, `refuse_unsupported_signed_drpa`, `RsMp2RpaConfig`, `RsMp2RpaResult`) | @sec:two-formulations-code, @sec:two-formulations-terf-refusals, @sec:two-formulations-options |
| `crates/ferric-mo/src/metric.rs::metric_inverse_sqrt` | the RI paragraph |
| section @sec:factorization-and-metric-signed, `scripts/rpa_terf_signed_fit_sympy.py` | @sec:two-formulations-terf-signed |
| `crates/ferric-rpa/tests/terf_signed_fit.rs`, `testdata/reference/ne2_terf_signed_fit.json` | the Ne$_2$ table |
| `scripts/rpa_rs_mp2_rpa_sympy.py` | the verified boxes |
| `scripts/terf_kernel_sign_sympy.py` | the two verified claims of @sec:two-formulations-terf-indefinite and @sec:two-formulations-terf-sign |
| `crates/ferric-rpa/tests/terf_refusals.rs` | @sec:two-formulations-terf-refusals |
| `site/src/reference/validation.md` | @sec:two-formulations-anchors |

The script writes the denominator as the negative $D$; this section uses
$\Delta$ (section @sec:cross-term). `scripts/terf_kernel_sign_sympy.py` checks the two-charge interaction and the
sign rule of the one-mode bracket with this section's $\Delta$ and $k$.
