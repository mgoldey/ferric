# Analytic continuation and the quasiparticle equation {#continuation-and-qp-equation}

<!-- status: ready; registry: gw -->

A quasiparticle energy is a real number: the energy $E$ at which an added or
removed electron, dressed by the response of the others, propagates without
decaying. Section @sec:correlation-self-energy evaluates $\Sigma^c$ only at complex energies. The
bridge is analytic continuation: sample $\Sigma^c$ on the imaginary line
$z_k = \epsilon_F + iu_k$, fit a rational function through the samples, and
evaluate that function and its slope at real energies. A Newton iteration on
it then finds the root of the quasiparticle equation.

The plan:

1. Choose the line and the nodes, and fit a Thiele continued fraction
   (section @sec:continuation-and-qp-equation-continuation).
2. Write the quasiparticle equation, linearize it to get $Z$, and solve it by
   Newton with a fallback (section @sec:continuation-and-qp-equation-quasiparticle-equation).
3. Look at the options and limits, of which the continuation is the largest
   (section @sec:continuation-and-qp-equation-options-limits).

| Symbol | Meaning | Code name |
|---|---|---|
| $\epsilon_F$ | mid-gap of the active mean-field spectrum | `ef`, `fermi_level` |
| $z_k$ | continuation nodes, 18 by default | `pade_support_omegas` |
| $C_N(z)$ | the Thiele continued fraction | `PadeCF` |
| $\delta_p$ | static shift, $0$ (HF) or $\Sigma^x_p - v^{xc}_p$ (KS) | `static_shift` |
| $Z_p$ | renormalization factor | `z_renorm` |

| Entry point | Location |
|---|---|
| Rust | `ferric-gw/src/pade.rs::{fit,eval,deriv_real}`, `ferric-gw/src/sigma.rs::{solve_qp_for_mo,solve_qp_for_mo_with,qp_root_by_weight}` |
| Options | `[gw] pade_npts`, `qp_newton_damp`, `qp_mos` |

## The continuation {#continuation-and-qp-equation-continuation}

**The line.** $\Sigma^c_p$ is sampled on the Fermi-shifted imaginary axis
$z_k = \epsilon_F + iu_k$, with
$\epsilon_F = \tfrac12(\epsilon_{\rm HOMO} + \epsilon_{\rm LUMO})$ of the
active mean-field spectrum (`ferric-gw/src/sigma.rs::fermi_level`). The line
has to cross the real axis inside the gap, because the sign of
$\mathrm{Re}(z - \epsilon_q)$ decides which states count as occupied
(section @sec:correlation-self-energy-frequency-integral).

**The nodes.** The default is 18 nodes (`GwConfig.pade_npts`), chosen by
`ferric-gw/src/sigma.rs::pade_node_indices`, a port of PySCF's `_get_ac_idx`,
from the 101-point grid $\{0\}\cup\mathrm{GL}(100, u_0 = 0.5)$
(`pade_support_omegas`). The rule: take 18 steps that fall linearly from 1
to $2/3$, scale them so that they sum to 101, accumulate them, shift the
running sum so that it starts at index 1, and round. The indices are 1, 8,
14, 20, 27, 33, 39, 44, 50, 56, 61, 66, 72, 77, 81, 86, 91 and 95, so the
nodes thin out toward high frequency. The test
`sigma::tests::pade_node_indices_matches_pyscf_get_ac_idx` pins that list. The
nodes are independent of the grid on which $W$ was integrated: $\Sigma^c(z)$ is
a closed-form function of $z$ once $W$ is fixed, and the nodes are where it
is sampled.

**Why a rational function.** Section @sec:correlation-self-energy shows that $\Sigma^c$ is a sum of
simple poles, $s/(z - \text{pole})$. A sum of poles is a rational function,
so a rational interpolant can reproduce it. What the code samples is
the product-rule approximation to it, accurate to the node errors of section
@sec:correlation-self-energy-product-integration.

**The Thiele continued fraction.** Write the interpolant as

$$ C_N(z) = \cfrac{a_1}{1 + \cfrac{a_2(z - z_1)}{1 + \cfrac{a_3(z-z_2)}{1 + \cdots}}} . $$

To find the coefficients, define a chain of functions by
$g_1(z) = f(z)$ and $g_{\ell-1}(z) = a_{\ell-1}/\big(1 + (z - z_{\ell-1})\,g_\ell(z)\big)$
with $a_\ell = g_\ell(z_\ell)$. Solve that definition for $g_\ell$:

$$ g_1(z_k) = f(z_k), \qquad g_\ell(z_k) = \frac{g_{\ell-1}(z_{\ell-1}) - g_{\ell-1}(z_k)}{(z_k - z_{\ell-1})\,g_{\ell-1}(z_k)}, \qquad a_\ell = g_\ell(z_\ell) . $$

Each row of the table needs only the previous row, so
`ferric-gw/src/pade.rs::fit` keeps two rolling buffers. At $z = z_k$ every
factor $(z - z_k)$ deeper than level $k$ vanishes, so $C_N$ passes through
its nodes. The fraction is evaluated bottom-up, from the innermost level out,
in `ferric-gw/src/pade.rs::eval`:

<!-- excerpt: ferric-gw/src/pade.rs::eval -->
```rust
        let mut acc = Complex64::new(1.0, 0.0);
        for p in (1..n).rev() {
            // acc <- 1 + a_p (z - z_{p-1}) / acc
            acc = Complex64::new(1.0, 0.0) + self.coeffs[p] * (z - self.z[p - 1]) / acc;
        }
        self.coeffs[0] / acc
```

**What exact arithmetic says.** The sympy script runs a line-for-line port of
`fit` and `eval` in exact rationals. $C_N$ interpolates its $N$ nodes. It
reproduces a rational function of type $[L/M]$ identically in $z$ once
$N \ge L + M + 1$. So a single-pole $\Sigma^c$ of two states, type $[1/2]$, is
continued exactly from 4 imaginary-axis nodes to the real axis. One surplus
node gives $a_N = 0$. A second drives the next denominator to exactly zero,
which `fit` refuses with an `Err` instead of emitting NaN
(`pade::tests::fit_errors_on_repeated_support_node`). The other unit tests
are `pade::tests::interpolation_identity`, `shifted_nodes_far_eval_matches_exact`
and `pole_reproduction`.

> **Verified equation {#eq:gw-pade-thiele}** · the Thiele continued fraction, in exact arithmetic
>
> A line-for-line port of `PadeCF::fit` and `eval` in exact rationals
> interpolates its nodes; it reproduces a rational function of type $[L/M]$
> identically in $z$ once the node count reaches $L+M+1$ (a single-pole
> $\Sigma^c$ of two states, type $[1/2]$, from four nodes); one surplus node
> gives a zero coefficient and a second makes the next denominator exactly
> zero, which `fit` refuses with an error rather than a NaN.
>
> | | |
> |---|---|
> | Proof | `scripts/gw_self_energy_sympy.py`, claim 6 |
> | Negative control | three nodes, one short of the type, must not reproduce the function |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-gw/src/pade.rs::{fit,eval}` |
> | Code test | `interpolation_identity` in `crates/ferric-gw/src/pade.rs` |
>
> <!-- verified: id=gw.pade.thiele; script=scripts/gw_self_energy_sympy.py; claim=6; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-gw/src/pade.rs::{fit,eval}; rust_test=ferric-gw/src/pade.rs::interpolation_identity; registry=gw -->

**What real arithmetic gives.** The exact $\Sigma^c$ is a rational function
with $n_{\rm act}\,n_on_v$ poles, one per state $q$ and RPA excitation, far
above 18. So 18 nodes give an approximation, not a reconstruction. The measured
sensitivity, 0.97 meV on the H2O@PBE HOMO between 16 and 18 nodes, is
recorded in the module doc of `crates/ferric-gw/tests/validation_gw.rs`.

**The slope.** The quasiparticle equation also needs
$\partial_E\,\Sigma^c$ on the real axis. `ferric-gw/src/pade.rs::deriv_real`
takes a four-point central difference of $C_N$ with $h = 0.05$ Ha:

$$ C'(E) \approx \frac{-C(E+2h) + 8C(E+h) - 8C(E-h) + C(E-2h)}{12h} . $$

It is exact for polynomials through degree 4, and its error is
$-h^4C^{(5)}/30$.

> **Verified equation {#eq:gw-pade-stencil}** · the four-point derivative stencil
>
> The central stencil of `deriv_real` with $h = 0.05$ Ha is exact through
> degree 4 and has error $-h^4f^{(5)}/30$.
>
> | | |
> |---|---|
> | Proof | `scripts/gw_self_energy_sympy.py`, claim 5 |
> | Negative control | the degree-5 monomial must show the stated error, not zero |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-gw/src/pade.rs::deriv_real` |
>
> <!-- verified: id=gw.pade.stencil; script=scripts/gw_self_energy_sympy.py; claim=5; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-gw/src/pade.rs::deriv_real; registry=gw -->

## The quasiparticle equation {#continuation-and-qp-equation-quasiparticle-equation}

**The equation.** The quasiparticle Green's function of state $p$ is
$G(E) = [E - \epsilon_p - \delta_p - \Sigma^c_p(E)]^{-1}$. Its poles are the
quasiparticle energies. On the real axis the code solves for the zero of the
inverse:

$$ f(E) = E - \epsilon_p - \delta_p - \mathrm{Re}\,C_N(E) = 0, \qquad \delta_p = \begin{cases} 0 & \text{HF reference} \\ \Sigma^x_p - v^{xc}_p & \text{KS reference} \end{cases} $$

with $v^{xc}_p$ from `ferric-gw/src/vxc_mo.rs::vxc_diagonal_mo`, the same
`add_xc` path as the SCF's KS Fock (section @sec:ri-factors-and-exchange-ks-reference-changes).
For a hybrid functional $v^{xc}_p$ also carries the exact exchange of that
Fock matrix (section @sec:continuation-and-qp-equation-hybrid-references).

**The static shift belongs inside.** $\delta_p$ is part of $f$, so $\Sigma^c$
is evaluated at the shifted root. Adding $\delta_p$ after an unshifted solve
evaluates $\Sigma^c$ at the wrong energy. On the open-shell @PBE cases that
lands 0.38 to 0.96 eV away, and `crates/ferric-gw/tests/validation_gw.rs`
requires ferric to miss that number.

**Linearize.** Expand $\Sigma^c$ to first order about the mean-field energy,
$\Sigma^c(E) \approx \Sigma^c(\epsilon_p) + \Sigma^{c\prime}(\epsilon_p)\,(E - \epsilon_p)$,
put it into $f(E) = 0$ and solve for $E$:

$$ E_0 = \epsilon_p + Z_p\big(\Sigma^c_p(\epsilon_p) + \delta_p\big), \qquad Z_p = \left[1 - \partial_E \mathrm{Re}\,\Sigma^c_p(E)\right]^{-1}_{E=\epsilon_p} . $$

$f'(E) = 1 - \Sigma^{c\prime}(E)$, so $E_0$ is exactly one undamped Newton step
on $f$ from $\epsilon_p$.

**Check the limits.** With no correlation, $\Sigma^c = 0$, $Z = 1$ and
$E = \epsilon_p + \delta_p$: the Koopmans energy on a Hartree–Fock reference.
For the exact $\Sigma^c$, a sum of poles with nonnegative weights $s$
(section @sec:correlation-self-energy-frequency-integral), each term has slope $-s/(E - \text{pole})^2 \le 0$ on the
real axis. So $1 - \Sigma^{c\prime} \ge 1$ and $0 < Z \le 1$. $Z$ is the
fraction of the spectral weight the quasiparticle peak keeps; the rest goes
to satellites. The code clamps $Z_p$ to $[0, 1.5]$. A value pinned at 0 or
1.5 means the unclamped $Z$ of the Padé model was far outside the physical
range, a near-pole or a wrong-sign slope at $\epsilon_p$, and section @sec:bse-tda uses that
as a flag. A value in $(1, 1.5)$ is also unphysical, but it passes the clamp
and is not flagged.

**$Z$ is evaluated at the mean-field energy.** `GwResult.z_factor` is
$Z_p$ at $\epsilon_p$, the linearization point, not at the converged root.

G0W0@HF for water / cc-pVDZ, from the `589b50832` build, at the matched
settings of the validation tables. Every $Z$ lies in $(0, 1]$, and the
$Z$ printed is the one at $\epsilon_p$.

```python
# Water / cc-pVDZ G0W0@HF: Koopmans energies against quasiparticle energies, with Sigma_x, Sigma_c and Z.
import ferric

HA_EV = 27.211386245988
mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

# Matched settings of the validation tables (n_quad = 100, u0 = 0.5, trunc_thresh = 0).
r = ferric.run_gw(mol, bs, aux, method="g0w0", n_quad=100, u0=0.5, trunc_thresh=0.0)
print(" MO   eps_HF(eV)  eps_QP(eV)  Sigma_x(eV) Sigma_c(eV)   Z    converged")
for k, mo in enumerate(r.mo_indices):
    print(f"{mo:3d} {r.eps_mf[k]*HA_EV:11.4f} {r.eps_qp[k]*HA_EV:11.4f} "
          f"{r.sigma_x[k]*HA_EV:11.4f} {r.sigma_c[k]*HA_EV:11.4f} "
          f"{r.z_factor[k]:6.3f}  {r.qp_converged[k]}")
```

```text
 MO   eps_HF(eV)  eps_QP(eV)  Sigma_x(eV) Sigma_c(eV)   Z    converged
  2    -18.9990    -18.5312    -24.6776      0.4678  0.953  True
  3    -15.4359    -14.4566    -26.3257      0.9793  0.950  True
  4    -13.4218    -12.1600    -27.0142      1.2618  0.949  True
  5      5.0444      4.7034     -2.6009     -0.3410  0.989  True
  6      6.9717      6.6555     -2.5337     -0.3162  0.988  True
  7     21.4290     20.3167     -5.5093     -1.1123  0.969  True
```

**Newton.** From $E_0$, iterate
$E_{k+1} = E_k - d\,f(E_k)/f'(E_k)$ with $f' = 1 - \partial_E\mathrm{Re}\,\Sigma^c$.
The damping $d$ is `qp_newton_damp` clamped to $[0.1, 1]$. The loop takes at
most 30 steps, converges when $|\text{step}| < 10^{-7}$ Ha, and stops
unconverged if $|f'| < 10^{-3}$. That needs $\Sigma^{c\prime} \approx 1$.
The exact $\Sigma^c$ has slope $\le 0$ on the real axis, so $f' \ge 1$, and
near a pole of positive weight $f'$ is large, not small. A small $|f'|$
therefore marks a spurious feature of $C_N$: a pole of negative weight, or a
complex pole close to the real axis. For a single-pole $\Sigma$ the
quasiparticle equation has two roots, the quasiparticle and a satellite, and
undamped Newton converges quadratically to the quasiparticle root when the
start $E_0$ lies on its side of the pole. At a root $E^*$,
$Z(E^*) = 1/(1-\Sigma'(E^*))$ is the residue of the quasiparticle pole of
$G$.

The Newton loop, `ferric-gw/src/sigma.rs::qp_newton` (shared by the Thiele
and contour paths of `ferric-gw/src/sigma.rs::solve_qp_from_screened`; `sigma`
returns $\Sigma_c$ and its slope at a real energy):

<!-- excerpt: ferric-gw/src/sigma.rs::qp_newton -->
```rust
    for _ in 0..30 {
        let (sc, dsc) = sigma(eps_curr)?;
        // QP residual: ε − ε_mf − static_shift − Σc(ε) = 0.
        let f = eps_curr - eps_m_mf - static_shift - sc;
        let fprime = 1.0 - dsc;
        if fprime.abs() < 1e-3 {
            break;
        }
        let step = -damp * f / fprime;
        eps_curr += step;
        if step.abs() < 1e-7 {
            converged = true;
            break;
        }
    }
```

| Symbol | Variable |
|---|---|
| $E_k$ | `eps_curr` |
| $\epsilon_p$ | `eps_m_mf` |
| $\delta_p$ | `static_shift` |
| $\mathrm{Re}\,C_N(E_k)$ | `sc` |
| $f(E_k)$, $f'(E_k)$ | `f`, `fprime` |
| $d$ | `damp`, from `qp_newton_damp` clamped to $[0.1, 1]$ |

> **Verified equation {#eq:gw-qp-equation}** · the linearized start and the Newton iteration
>
> The linearized quasiparticle energy $\epsilon + Z(\Sigma(\epsilon)+\delta)$,
> with $Z = 1/(1-\Sigma'(\epsilon))$, is exactly one undamped Newton step of
> $f$ from $\epsilon$; $Z$ at a root is the residue of the quasiparticle pole
> of $G(E) = [E-\epsilon-\delta-\Sigma(E)]^{-1}$; and Newton on a
> single-pole $\Sigma$ converges quadratically to the exact root.
>
> | | |
> |---|---|
> | Proof | `scripts/gw_self_energy_sympy.py`, claim 4 |
> | Negative control | none separate: Newton is compared with the roots of an independent symbolic solve, and the quadratic-convergence ratio is bounded |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-gw/src/sigma.rs::solve_qp_for_mo_with` |
> | Code test | `qp_newton_converges_for_a_mild_self_energy` in `crates/ferric-gw/src/sigma.rs` |
>
> <!-- verified: id=gw.qp-equation; script=scripts/gw_self_energy_sympy.py; claim=4; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-gw/src/sigma.rs::solve_qp_for_mo_with; rust_test=ferric-gw/src/sigma.rs::qp_newton_converges_for_a_mild_self_energy; registry=gw -->

**The fallback.** Newton from the linearized start can wander when the
quasiparticle equation has several roots close together. Only then does
`ferric-gw/src/sigma.rs::qp_root_by_weight` run. It samples $f$ at 4001
points in $\epsilon_p + \delta_p \pm 1$ Ha, takes every sign change with
$|f| < 0.5$ on both sides (a sign change with large $|f|$ is a pole of $C_N$,
not a root), refines each root by bisection, and returns the one of largest
weight $Z \in (0, 1]$: the quasiparticle, by definition. The example is the
$\alpha$ HOMO of NH2/cc-pVDZ in U-G0W0@UKS. Newton fails there at every
$n_{\rm quad}$. On the exact real axis the equation has roots at −11.81 eV
($Z$ 0.62) and −10.09 eV ($Z$ 0.24), and the fallback gives −11.802 eV at
every $n_{\rm quad} \ge 30$. A state with no root of weight in $(0, 1]$ is
left unsolved: `GwResult.qp_converged` records it, and `run_gw` warns
(`warn_gw_unconverged`).

## Contour deformation for states far from the Fermi level {#continuation-and-qp-equation-contour-deformation}

**The problem.** The continued fraction $C_N$ is fitted on a line that sits
at $\mathrm{Re}\,z = \epsilon_F$. For a state near $\epsilon_F$ the real
energy at which $C_N$ is read is close to that line, and the reading is
stable. For a state a hartree or more away, $C_N$ is read far from every
node, between the real poles of $\Sigma^c_p$ (the satellites at
$\epsilon_i - \Omega_s$ and $\epsilon_a + \Omega_s$), and the value depends
on the last digits of the node values. Measured on OH, CH3 and H2O in
cc-pVDZ (G0W0@(RO)HF, `scripts/prototypes/gw_continuation_proto.py`): a
random relative change of $10^{-13}$ in the 18 node values moves the
quasiparticle energy by $A\times10^{-13}$ Ha, with $A \le 9\times10^{5}$ for every
state within 0.6 Ha of $\epsilon_F$ and $A$ = $10^{7}$ to $10^{12}$ beyond
1 Ha. More nodes, other node grids, Padé averaging over node subsets and
AAA rational least squares all leave $A \ge 10^{7}$ beyond 1 Ha (the table
at the end of this section). The amplification belongs to continuation
itself: the data on the line do not determine the function between nearby
real poles. Contour deformation needs no continuation of $\Sigma^c$.

**Status.** `crates/ferric-gw/src/contour.rs` implements the method for
G0W0, evGW₀ and evGW, closed and open shell. `[gw] qp_continuation` (Python
`qp_continuation=`) selects the continuation: `"contour"`, the default, uses
contour deformation for every state; `"hybrid"` applies the gate of
(@eq:gw-cd-gate); `"pade"` keeps the Thiele fraction for every state. BSE and
the TDHF static polarizability always use `"pade"`. The prototype
measurements below led to the choices; the Rust measurements follow them, and
section @sec:continuation-and-qp-equation-options-limits gives why contour
deformation is the default and what it costs.

**The derivation.** Section @sec:correlation-self-energy-frequency-integral
showed that the imaginary-axis integral

$$ I_p(z) = -\frac{1}{\pi}\sum_q \int_0^\infty du'\; W_{pq}(iu')\,\frac{z - \epsilon_q}{(z - \epsilon_q)^2 + u'^2} $$

is the GW self-energy while $\mathrm{Re}\,z$ lies in the gap, and a
different function outside it: it counts state $q$ as occupied when
$\mathrm{Re}(z - \epsilon_q) > 0$. Evaluate it at a real energy $x$ above
$\epsilon_F$. Every virtual state with $\epsilon_F < \epsilon_a < x$ is then
counted as occupied. Below $\epsilon_F$, every occupied state with
$x < \epsilon_i < \epsilon_F$ is counted as virtual. Contour deformation
adds back what the rotated contour passed over: the residues of $G$ at those
states. The result is

$$ \Sigma^c_p(x) = I_p(x) + R_p(x), \qquad R_p(x) = \sum_{a:\ \epsilon_F < \epsilon_a < x} W_{pa}(x - \epsilon_a) \;-\; \sum_{i:\ x < \epsilon_i < \epsilon_F} W_{pi}(\epsilon_i - x) , \label{eq:gw-cd-residues} $$

with $W_{pq}(\nu)$ the screened element at the real frequency $\nu$.

Check it on one pole. Take $W_{pq}(iu) = -2\Omega s/(u^2+\Omega^2)$. At a
real energy with $a = x - \epsilon_q \ne 0$ the integral is
$I = s\,\mathrm{sgn}(a)/(|a| + \Omega)$. Continue $W$ to the real axis by
$u^2 \to -\nu^2$:

$$ W(\nu) = \frac{2\Omega s}{\nu^2 - \Omega^2} . $$

For a virtual $q$ crossed by $x$ ($a > 0$), $I = s/(a+\Omega)$ and the
residue adds $W(a)$:

$$ \frac{s}{a+\Omega} + \frac{2\Omega s}{(a-\Omega)(a+\Omega)} = \frac{s}{a - \Omega} , $$

the exact pole $s/(x - \epsilon_q - \Omega)$ of a virtual state. For an
occupied $q$ crossed from above ($a < 0$), $I = s/(a - \Omega)$ and the
residue subtracts $W(-a)$:

$$ \frac{s}{a-\Omega} - \frac{2\Omega s}{(a-\Omega)(a+\Omega)} = \frac{s}{a + \Omega} , $$

the exact occupied pole. A state that $x$ does not cross needs no residue:
$I$ alone already has the right sign. Since every RPA $W$ is a sum of such
poles, (@eq:gw-cd-residues) is exact for the full $W$.

Is the sum continuous as $x$ crosses $\epsilon_q$? $I$ jumps by
$2s/\Omega = -W(0)$ there, and the residue of a virtual $q$ switches on with
the value $W(0)$; for an occupied $q$ the residue $-W(0)$ switches off. The
two cancel.

**The real-frequency $W$.** In the PDEP basis the imaginary-axis code
forms $\tilde W(iu) = \tilde\epsilon(iu)^{-1} - I$ with
$\tilde\epsilon = I + \tilde\Pi$ and
$\tilde\Pi_{\alpha\beta}(iu) = c\sum_{ia} Y_{\alpha,ia} Y_{\beta,ia}\,
\Delta_{ia}/(\Delta_{ia}^2 + u^2)$ ($c = 4$ closed shell, 2 per spin;
`ferric-rpa/src/energy.rs::eval_inv_dielectric_matrices`). The same
expression at $u^2 = -\nu^2$ is the real-frequency dielectric matrix, so one
routine taking the signed $u^2$ serves both axes:

$$ W_{pq}(\nu) = M_{pq}^{\mathsf T}\left[\tilde\epsilon(\nu)^{-1} - I\right] M_{pq}, \qquad \tilde\Pi_{\alpha\beta}(\nu) = c\sum_{ia} \frac{Y_{\alpha,ia}Y_{\beta,ia}\,\Delta_{ia}}{\Delta_{ia}^2 - \nu^2} . $$

It costs what one frequency of the imaginary-axis build costs:
$O(n_{ov}M^2)$ for $\tilde\Pi$ and $O(M^3)$ for the inverse.

**The integral at a real energy.** $I_p(x)$ is
`ferric-gw/src/sigma.rs::sigma_c_at_z_product` at $z = x$. The kernel
identity of section @sec:correlation-self-energy-product-integration holds
for real $a$: $x_1 = (a - iu_0)/(a + iu_0)$ then lies on the unit circle and
`ProductQuadrature::cauchy` integrates it as before. Only $a = 0$ exactly
(the energy equal to a propagator energy) is singular, a set of measure zero
that the sum (@eq:gw-cd-residues) makes continuous.

> **Verified equation @eq:gw-cd-residues** · the residue decomposition
>
> For a single-pole $W$, $I(x) + R(x)$ equals the exact G0W0 pole in all
> four cases (virtual or occupied state, crossed or not), symbolically; the
> occupied residue with the opposite sign does not. $I + R$ is continuous at
> $x = \epsilon_q$. The product rule at a real energy plus the residues
> reproduces the pole sum to $10^{-14}$ for states 0.55 to 4.2 Ha from
> $\epsilon_F$, including a residue frequency above the first RPA pole.
> The PDEP-type solve for $W(\nu)$ equals the Casida pole sum at real and
> imaginary frequencies to $10^{-30}$; the prefactor 2 instead of 4 does not.
> The product rule's $I_n$ tends to $\mp\mathcal P(-1)/2$ at
> $x \to \epsilon_n^\pm$ (the log difference symbolically, and a 50-digit
> 12-node rule at $a = \pm10^{-12}$), which the residue offset $c_n$
> cancels.
>
> | | |
> |---|---|
> | Proof | `scripts/gw_contour_deformation_sympy.py`, claims CD1 to CD4 and CD6 |
> | Negative control | the flipped occupied residue sign (CD1); prefactor 2 (CD2); the flipped log-jump sign (CD6) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-gw/src/sigma.rs::product_kernel_term`, `ferric-gw/src/contour.rs::value_slope`, `ferric-gw/src/contour.rs::screened` |
>
> <!-- verified: id=gw.cd.residues; script=scripts/gw_contour_deformation_sympy.py; claim=CD1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-gw/src/sigma.rs::product_kernel_term, ferric-gw/src/contour.rs::value_slope, ferric-gw/src/contour.rs::screened; registry=gw -->

**The quasiparticle equation on the real axis.** The CD $\Sigma^c_p(x)$
has the real poles of the exact self-energy, so the four-point stencil with
$h = 0.05$ Ha of `deriv_real` would straddle them. The Rust code
(`ferric-gw/src/contour.rs::solve_qp_contour`) runs the Newton iteration the Thiele path
uses (`ferric-gw/src/sigma.rs::qp_newton`: linearized start, at most 30 steps, a step
below $10^{-7}$ Ha).

*The residue offset.* The product rule integrates the polynomial
$\mathcal P$ that interpolates $W(i\omega')$ at the nodes, not $W$ itself.
At $x \to \epsilon_n^\pm$ both $x_1$ and $x_2 = 1/x_1$ tend to $-1$
($\omega' = 0$) and the two logarithms of the Cauchy formula differ by
$\mp i\pi$, so the product-rule $I_n$ tends to $\mp\mathcal P(-1)/2$ and
jumps by $-\mathcal P(-1) = -\tilde W_{pn}(i0)$, the interpolant at zero
frequency, where the exact $I_n$ jumps by $-W_{pn}(0)$ (claim CD3). A
residue $W_{pn}(\nu)$ alone would leave a step of
$c_n = \tilde W_{pn}(i0) - W_{pn}(0)$ in $\Sigma^c$ at every propagator
energy: $10^{-13}$ Ha at 100 nodes, but $\sim 10^{-5}$ Ha at the 8 to 16
nodes of a production run. A root that lands on a propagator energy, which
evGW₀ reaches by self-consistency, was then a step and not a zero of the QP
equation (the OH/STO-3G evGW₀ case of `u_gw_ks_shift.rs` missed its
residual by $3\times10^{-5}$ Ha). Each residue therefore carries $c_n$
(`ferric-gw/src/contour.rs::residue_offset`, one $W(0)$ build per state
$n$), which makes $\Sigma^c$ continuous at $\epsilon_n$ by construction
and vanishes as the quadrature converges. At $x = \epsilon_n$ exactly the
term is the one-sided limit $\pm\tilde W_{pn}(i0)/2$.

The slope of $\Sigma^c$ is the analytic $dW/d\nu$ of
each residue plus a central difference of $I_n$ with $h = 10^{-5}$ Ha;
within $2h$ of a propagator energy that difference is one-sided, on the
side where the residue is off, because $I_n$ jumps there. A root is accepted when its weight
exceeds one half: the weights of the roots of a pole-sum QP equation add up
to one, so at most one root passes, and it is the root of largest weight.
If Newton's root does not pass, the code scans $\epsilon_p + \delta_p \pm 1$
Ha at 401 points (`ferric-gw/src/sigma.rs::qp_root_brackets`, shared with the Thiele
path), keeps the brackets where $f$ rises through zero, and bisects them in
order of increasing secant slope until one passes. A state with no such root,
or one that spends `contour_max_w_evals` real-frequency $W$ builds (default
20000), is reported unconverged. The prototype takes the
slope by a central difference with $h = 10^{-6}$ Ha, runs Newton from the
linearized start to a step below $10^{-9}$ Ha (the product rule's
barycentric/plain branch switch leaves jumps of order $10^{-10}$ that a
tighter step cannot resolve), and accepts the root when Newton converges with
$Z \ge 0.8$. The start $x = \epsilon_p$ is itself a propagator energy, where
the Cauchy kernel is singular; the prototype shifts it by $2\times10^{-10}$
Ha, and a port should take the one-sided limit $\pm W_{pp}(0)/2$ of that term. Otherwise it takes the root of largest weight $Z \in (0, 1]$ in
$\epsilon_p \pm 1$ Ha, the rule of `ferric-gw/src/sigma.rs::qp_root_by_weight`,
with one addition: a bracket whose bisected midpoint has
$|f| > 10^{-8}$ is a pole of $\Sigma^c$, not a root. On exact data this
rule reproduces the largest-weight exact root of every state of the three
molecules (states with split weight, $Z$ = 0.34 to 0.88, included).

**Where to switch.** Inside the conditioned region the continuation is
well conditioned and costs no real-frequency $W$. The hybrid continuation
keeps the Thiele fraction for a state only when two tests pass, and uses CD
otherwise:

$$ \text{CD if}\quad |\epsilon_p - \epsilon_F| > X \quad\text{or}\quad A > A_{\max},
\qquad A = Z\left(\tfrac12\sum_k |g_k f_k|^2\right)^{1/2}, \label{eq:gw-cd-gate} $$

with $g_k = \partial C_N(x)/\partial f_k$ at the Thiele root $x$. The
factor $\tfrac12$ is the variance of the real part of a circular complex
perturbation, so $A$ is the root-mean-square response of the QP energy to
relative node noise of unit size, the quantity the prototype measured with
random draws; $g_k$ comes from forward-mode differentiation of the Thiele
recursion, $O(N^3)$ for all $k$ (`thiele_sensitivity` in the prototype,
`ferric-gw/src/pade.rs::PadeCF::node_sensitivity` in the code). The code takes $|Z|$
where the prototype took $Z$: a root of negative slope is no better
conditioned. $Z$ is the fraction's own slope at the root, a central
difference with $h = 10^{-6}$ Ha (`ferric-gw/src/contour.rs::pade_amplification`).
Over 240 (state, grid) pairs the estimate is within a factor 0.27 to 590 of
the drawn $A$, median 1.1.

The constants come from the measurements. $u = 10^{-15}$ is the node floor
(QP shifts between equivalent builds fit $A\times10^{-15}$ Ha), and
$\tau = 10^{-9}$ Ha is one decade below the tightest QP comparison in the
suite ($10^{-8}$ Ha), so $A_{\max} = \tau/u = 10^{6}$. $X$ is the largest
distance below which every measured state has $A \le A_{\max}$: $0.646$ Ha
(CH3 $\beta$ MO 1, $A = 2\times10^{5}$); the first state above $A_{\max}$
sits at $0.701$ Ha (CH3 $\alpha$ MO 8, $4\times10^{6}$). $X = 0.6$ Ha
rounds that down and is the window the open-shell test already uses.

Why both tests? $A$ alone misses a state that is stable because it is
biased: OH $\alpha$ MO 7 at 1.28 Ha on the 20-point grid has
$A = 5\times10^{5}$ and a Thiele error of $4\times10^{-5}$ Ha. The distance
alone misses a molecule whose amplification rises closer to $\epsilon_F$
than on this set, since $A$ is not monotone in $d$ (CH3 $\alpha$ MO 1 at
0.85 Ha has $4\times10^{8}$, H2O MO 7 at 0.94 Ha $2\times10^{7}$). A
single fitted line is no substitute: the line
$\log_{10}A \le c_0 + c_1 d + r$ that bounds every measured state
($c_0 = 1.13$, $c_1 = 7.36$, $r = 2.07$ over $d < 1.2$ Ha, n_quad = 100)
gives $X = (\log_{10}A_{\max} - c_0 - r)/c_1 = 0.38$ Ha, which would move
states with $A \approx 10^{3}$ to CD for nothing. On the prototype set
every state with $d \le 0.6$ Ha has $A < A_{\max}$ on both grids, so the
rule changes no QP energy inside the window.

> **Verified equation @eq:gw-cd-gate** · the amplification in the gate
>
> For circular complex noise $\xi$, $E[(\mathrm{Re}\,c\,\xi)^2] = |c|^2/2$,
> so $A$ in (@eq:gw-cd-gate) is the root-mean-square response that random
> draws measure; the forward-mode $g_k$ equals an 80-digit central difference of
> the same continued fraction.
>
> | | |
> |---|---|
> | Proof | `scripts/gw_contour_deformation_sympy.py`, claim CD5 |
> | Negative control | none separate: both checks compare with an independent route |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-gw/src/pade.rs::node_sensitivity`, `ferric-gw/src/contour.rs::pade_amplification`, `ferric-gw/src/sigma.rs::solve_qp_from_screened` |
>
> <!-- verified: id=gw.cd.gate; script=scripts/gw_contour_deformation_sympy.py; claim=CD5; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-gw/src/pade.rs::node_sensitivity, ferric-gw/src/contour.rs::pade_amplification, ferric-gw/src/sigma.rs::solve_qp_from_screened; registry=gw -->

**What the candidates measured.** OH (both spins), CH3 (both spins) and H2O,
cc-pVDZ / cc-pvdz-ri, every state (115 with $d < 5$ Ha, plus the 1s cores).
$A_{\rm node}$: rms response to $10^{-13}$ relative noise on the data the
method consumes; $A_{\rm in}$: the same with the noise on $L_{pq}$ and
$\epsilon$, everything recomputed; error: QP minus the largest-weight root of
the exact real-axis Casida pole sum on the same $L_{pq}$. Data: ferric's
product rule at n_quad = 100 (the emulation matches ferric's QP energies to
$\le 8\times10^{-10}$ Ha inside 0.6 Ha). Bands: $d < 0.6$ / $0.6$ to $1.5$ /
$> 1.5$ Ha.

| Method | $A_{\rm node}$ in / mid / far | $A_{\rm in}$ in / mid / far | error (Ha) in / mid / far | cost per state |
|---|---|---|---|---|
| Thiele, 18 nodes (current) | $2\times10^{5}$ / $4\times10^{10}$ / $2\times10^{12}$ | $5\times10^{3}$ / $3\times10^{8}$ / $2\times10^{12}$ | $5\times10^{-9}$ / $6\times10^{-3}$ / $0.2$ | 18 $\Sigma(iu)$ |
| Thiele, 24 nodes | $2\times10^{5}$ / $4\times10^{10}$ / $7\times10^{12}$ | $3\times10^{5}$ / $8\times10^{9}$ / $8\times10^{12}$ | $3\times10^{-8}$ / $4\times10^{-3}$ / $0.2$ | 24 $\Sigma(iu)$ |
| Thiele, 32 nodes | $2\times10^{5}$ / $3\times10^{10}$ / $3\times10^{11}$ | $3\times10^{3}$ / $6\times10^{10}$ / $10^{11}$ | $2\times10^{-10}$ / $2\times10^{-3}$ / $0.1$ | 32 $\Sigma(iu)$ |
| Thiele, 18 GL nodes | $3\times10^{5}$ / $3\times10^{10}$ / $3\times10^{12}$ | $4\times10^{3}$ / $10^{9}$ / $4\times10^{12}$ | $9\times10^{-9}$ / $6\times10^{-3}$ / $0.4$ | 18 $\Sigma(iu)$ |
| Thiele, 32 GL nodes | $2\times10^{5}$ / $5\times10^{10}$ / $6\times10^{11}$ | $4\times10^{4}$ / $2\times10^{10}$ / $2\times10^{11}$ | $2\times10^{-10}$ / $3\times10^{-3}$ / $0.1$ | 32 $\Sigma(iu)$ |
| Schott averaging (72 fits) | $2\times10^{5}$ / $10^{10}$ / $7\times10^{11}$ | $10^{4}$ / $3\times10^{9}$ / $3\times10^{11}$ | $2\times10^{-8}$ / $4\times10^{-3}$ / $0.1$ | 101 $\Sigma(iu)$, 72 fits |
| AAA + Froissart cleanup | $7\times10^{5}$ / $2\times10^{10}$ / $8\times10^{12}$ | $6\times10^{4}$ / $5\times10^{9}$ / $3\times10^{12}$ | $4\times10^{-9}$ / $10^{-3}$ / $0.2$ | 101 $\Sigma(iu)$ |
| CD, residue $W$ continued | $9$ / $8\times10^{9}$ / $10^{14}$ | $0.8$ / $10^{9}$ / $3\times10^{12}$ | $2\times10^{-14}$ / $5\times10^{-5}$ / $3\times10^{-2}$ | $\Sigma(x)$ per step |
| CD, real-frequency $W$ | $10^{-2}$ / $5\times10^{-2}$ / $3\times10^{-2}$ | $0.8$ / $1$ / $20$ | $2\times10^{-14}$ / $2\times10^{-14}$ / $3\times10^{-14}$ | 12 / 55 / $2.5\times10^{4}$ $W(\nu)$, median |

One $W(\nu)$ costs one frequency of the imaginary-axis build. The far-band
CD cost is the largest-weight scan: beyond 1.5 Ha Newton lands at $Z < 0.8$
for 47 of 59 states (split weight), and the scan over $\pm1$ Ha evaluates
$\Sigma$ at about $10^{3}$ energies. Newton alone costs 10 to 100.

At n_quad = 20 (the open-shell test's grid) every method, CD included, sits
$\sim2\times10^{-7}$ Ha from the exact root inside 0.6 Ha and CD reaches
$3\times10^{-6}$ Ha far out: that is the $W$ quadrature
(node error $2.9\times10^{-4}$ Ha at 20 points, $8\times10^{-13}$ at 100),
not the continuation. More nodes, a different grid, averaging and AAA buy
accuracy near $\epsilon_F$ (AAA: $3\times10^{-12}$ Ha on exact data) but no
conditioning beyond 0.6 Ha. CD with the residue $W$ itself continued from
the imaginary axis (cdwac) inherits the same amplification once the residue
frequency passes the first RPA pole.

**The Rust code against the exact roots.** The anchor builds the pole sum
of the same projected $W$ independently (an eigendecomposition of the Casida
matrix of $K = 2Y$, or $K_\sigma = \sqrt2\,Y_\sigma$ per spin side by side
for UHF) and finds each state's root of weight above one half by its own
scan (`tests/contour_deformation.rs`,
`contour_qp_roots_are_the_pole_sum_roots_{closed,open}_shell`). Measured
2026-12-08, G0W0@HF, cc-pVDZ / cc-pvdz-ri, `trunc_thresh` $10^{-4}$, a
100-point $W$ rule, every MO:

| System | max $\lvert$CD $-$ exact$\rvert$ | Thiele: inside / outside 0.6 Ha | states with no root of $Z > 1/2$ |
|---|---|---|---|
| H2O, RHF | $2.7\times10^{-13}$ | $3.7\times10^{-9}$ / $8.4\times10^{-2}$ | 7 of 24, all reported unconverged |
| OH, UHF $\alpha$ | $2.6\times10^{-13}$ | $1.8\times10^{-10}$ / $1.2\times10^{-1}$ | 4 of 19 |
| OH, UHF $\beta$ | $2.0\times10^{-13}$ | $1.4\times10^{-9}$ / $1.3\times10^{-2}$ | 5 of 19 |

Under `"hybrid"` every state inside 0.6 Ha keeps the Thiele bits and every
state outside it gets the contour bits; no state inside the window had
$A > A_{\max}$. With the window removed, the $A$ test alone sent
exactly the same states to CD on these two molecules.

The validation sets carry the exact real-axis roots of PySCF's pole-sum
$\Sigma^c$ (`exact/real_axis_top_roots`), so the same check runs at the
golden settings (`*_contour_vs_exact_real_axis_roots` in
`crates/ferric-gw/tests/validation_gw.rs`; HOMO−2 … LUMO+2, n_quad = 100,
`trunc_thresh` 0). Measured 2026-12-08, worst $\lvert\cdot -
\text{exact}\rvert$ in Ha over the states with a root of $Z > 1/2$:

| Reference | systems | contour | Thiele, inside 0.6 Ha | hybrid, inside 0.6 Ha |
|---|---|---|---|---|
| HF | H2O, NH3, N2 (cc-pVDZ, aug-cc-pVDZ); I2, Xe, Ag2 (aug-cc-pVDZ-PP) | $1.5\times10^{-9}$ | $9.3\times10^{-6}$ (Ag2; $\le 2.6\times10^{-8}$ otherwise) | the same |
| PBE | H2O (cc-pVDZ, aug-cc-pVDZ), N2 | $1.3\times10^{-9}$ | $3.3\times10^{-3}$ | $3.3\times10^{-3}$ |
| UKS PBE | OH, CH3, NH2 (cc-pVDZ), both spins | $3.0\times10^{-9}$ | $8.9\times10^{-3}$ | $7.1\times10^{-3}$ |

The contour column is the $W$ quadrature and SCF floor; the bar is each
block's golden bar ($10^{-6}$ Ha and the ECP and UKS bars). The golden
values are Thiele continuations (PySCF `gw_ac`, and the pole sum continued
the same way), so those tests pin `"pade"`; the default, `"contour"`, is
held to the exact roots by the tests above. The default moves every golden
state by the Thiele error in the last two columns, onto the exact root: for
example H2O/cc-pVDZ@HF LUMO+2 by $+2.4\times10^{-7}$ Ha, N2@HF LUMO+2 by
$-3.7\times10^{-8}$, H2O@PBE LUMO+2 by $-9.6\times10^{-3}$, OH@UKS
$\alpha$ LUMO+2 by $-1.7\times10^{-2}$.

**What is proven and what is not.** The identities are proven for a sum of
RPA poles, which is every $W$ the code builds. The prototype measures
conditioning and accuracy on three small molecules in one basis, and the
validation sets above add KS references and aug-cc-pVDZ; neither covers
large basis sets or PDEP truncation
($\texttt{trunc\_thresh} > 0$), where $\tilde W(\nu)$ is the projected
matrix and the CD answer is exact for that projection, not for the full RI
$W$.

## The algorithm {#continuation-and-qp-equation-algorithm}

| Step | Quantity | Cost | Function |
|---|---|---|---|
| 1 | $\epsilon_F$ and the 18 node frequencies | $O(1)$ | `fermi_level`, `pade_support_omegas` |
| 2 | $\Sigma^c(\epsilon_F + iu_k)$ at the nodes, product-integrated | section @sec:correlation-self-energy | `sigma_c_at_z_product` |
| 3 | Thiele fit | $O(N^2)$, $N$ = nodes | `PadeCF::fit` |
| 4 | $Z_p$ at $\epsilon_p$, clamped to $[0, 1.5]$; linearized start | $O(N)$ | `solve_qp_for_mo_with` |
| 5 | Newton, at most 30 steps, stops on $\lvert\text{step}\rvert < 10^{-7}$ Ha or $\lvert f'\rvert < 10^{-3}$ | $O(N)$ per step | `solve_qp_for_mo_with` |
| 6 | if Newton did not converge: the root of largest weight $Z\in(0,1]$ in $\epsilon_p+\delta_p\pm1$ Ha (4001 samples) | $4001\,O(N)$ | `qp_root_by_weight` |
| 7 | contour (default): always, steps 2 to 6 are skipped; hybrid: the gate (@eq:gw-cd-gate) before step 2 (distance) and after step 6 (amplification). The state is then solved by contour deformation | one $W(\nu)$ per crossed propagator energy per $\Sigma^c$ evaluation | `solve_qp_from_screened`, `solve_qp_contour` |

## Options and limits {#continuation-and-qp-equation-options-limits}

| Option | Effect |
|---|---|
| `pade_npts` | number of continuation nodes (default 18) |
| `qp_newton_damp` | damping of the Newton step, clamped to $[0.1, 1]$ |
| `qp_mos` | absolute MO range for which the QP energy is solved; default HOMO−2 … LUMO+2 (`default_qp_range`; open shell: around $\max(n_\alpha, n_\beta)$) |
| `qp_continuation` | `"contour"` (default), `"hybrid"` or `"pade"`, see section @sec:continuation-and-qp-equation-contour-deformation; anything else is an error. Except under `"pade"` the dressed RI tensor also holds every occupied row. Contour deformation needs a scaled Gauss–Legendre $W$ quadrature (`[rpa] quadrature = "gauss-legendre"`, the default, or `"minimax"`): `"contour"` and `"hybrid"` refuse any other (use `"pade"` there) |
| `contour_max_w_evals` | real-frequency $W$ builds allowed per contour-solved state (default 20000); a state that reaches it is reported unconverged |

**Why contour deformation is the default (2026-12-08).** The exact
$\Sigma^c$ has $n_{\rm act}\,n_on_v$ poles, so 18 nodes give an
approximation, not a reconstruction. On HF references the Thiele error
within 0.6 Ha of $\epsilon_F$ is $10^{-8}$ Ha or less (Ag2: $10^{-5}$). On
KS references it is not: against the exact real-axis roots the in-window
Thiele value is off by up to $3.3\times10^{-3}$ Ha (90 meV,
H2O/aug-cc-pVDZ@PBE HOMO−2) closed shell and $8.9\times10^{-3}$ Ha
(0.24 eV, NH2@UKS) open shell, at states 0.15 to 0.6 Ha from $\epsilon_F$
with $Z$ = 0.62 to 0.87; the HOMO and LUMO stay within 1.3 meV. The
amplification test of `"hybrid"` does not catch this: it measures how the
fit amplifies noise, and these are bias, so `"hybrid"` sends only 7 of the
22 in-window states off by more than 1 meV to CD. The golden tests cannot
see the bias either, because their references are Thiele continuations of
the same $\Sigma^c$. Contour deformation is within $3\times10^{-9}$ Ha of
the exact real-axis roots on every validation set, HF and KS, closed and
open shell (the table above), so `"contour"` is the default for every
reference. `"hybrid"` and `"pade"` stay selectable; BSE and the TDHF static
polarizability keep `"pade"`.

**What it costs.** Measured 2026-12-08: `run_gw` end to end (SCF, PDEP,
GW) at `n_quad = 40`, $u_0 = 0.5$ and `trunc_thresh = 1e-4` (not the
defaults, which are 28 points at $u_0 = 1.5$ and full rank), the window
HOMO−2 … LUMO+2, cc-pVDZ / cc-pvdz-ri, one process per run, two runs each,
`OPENBLAS_NUM_THREADS=1`, the rayon pool at its default, under a timing
lease. Peak RSS is the process's `ru_maxrss`.

| System | reference | `pade` (s) | `hybrid` (s) | `contour` (s) | peak RSS, all three (MB) |
|---|---|---|---|---|---|
| H2O | HF | 0.34, 0.46 | 0.36, 0.42 | 0.46, 0.48 | 112 |
| H2O | PBE | 0.45, 0.50 | 0.47, 0.43 | 0.40, 0.50 | 82–97 |
| benzene | HF | 8.2, 5.9 | 6.4, 6.9 | 7.0, 6.3 | 556 |
| benzene | PBE | 5.4, 5.5 | 5.5, 5.7 | 6.5, 7.0 | 472–485 |
| H2O, all 24 MOs | PBE | 0.37 | 3.0 | 3.4 | 81–84 |

On the default window contour deformation costs no more than the run's
own scatter on H2O and about 1 to 1.5 s (20 to 30 %) on benzene@PBE; the
occupied rows it adds to the dressed RI tensor do not show in the peak
RSS. The cost lies in the states far from $\epsilon_F$: over every MO of
H2O@PBE the continuation takes about 3 s against 0.4 s for Thiele, and 11
of the 24 states (the core and the far virtuals) have no root of weight
above one half and are reported unconverged, where Thiele returns a value
for each (the O 1s at $-20.29$ Ha, against $-19.55$ Ha by contour
deformation). The same H2O@PBE window shows the in-window bias: HOMO−1
moves by $2.6\times10^{-4}$ Ha (7 meV) between `hybrid` and `contour`.

**Known limits (2026-12-08).** A state with no root of weight above one
half, or one that reaches `contour_max_w_evals`, is reported unconverged;
the unconverged-state warning is the signal to look at.

## Numerical anchors {#continuation-and-qp-equation-numerical-anchors}

From `site/src/reference/validation.md` (`gw` row and G0W0 anchors), at
`n_quad = 100`, `trunc_thresh = 0`:

| Quantity | Reference | Error | Test |
|---|---|---|---|
| G0W0@HF QP energies, HOMO−2 … LUMO+2 | PySCF `gw_ac` | $\le 1.6\times10^{-7}$ Ha | `g0w0_hf_{h2o,nh3,n2}_vs_pyscf_gw_ac` in `crates/ferric-gw/tests/validation_gw.rs` |
| G0W0@HF with ECPs | grid-free dRPA pole sum | $\le 8.0\times10^{-10}$ Ha | `g0w0_hf_ecp_{i2,xe,ag2}_vs_pyscf_gw_ac` |
| G0W0@PBE | grid-free dRPA pole sum | $\le 1.8\times10^{-8}$ Ha | `g0w0_pbe_{h2o,n2}_vs_pyscf_gw_ac` |
| G0W0@HF with ECPs | PySCF `gw_ac` | $\le 2.5\times10^{-6}$ Ha | the site's `gw` row |
| G0W0@HF with a frozen core, H2O | PySCF `gw_ac` frozen-core reference | bar $10^{-6}$ Ha (`TOL_QP`) | `g0w0_hf_frozen_core_h2o_vs_pyscf_gw_ac` |
| G0W0@PBE with a frozen core, H2O | grid-free dRPA pole sum over the active orbitals, $\Sigma^x$ over every occupied one | bar $10^{-6}$ Ha (`TOL_QP_PBE`) | `gw_pbe_frozen_core_h2o_vs_pole_sum_and_numpy` |
| Newton solve on model self-energies, and the unconverged flag | closed form | unit tests | `sigma::tests::{qp_newton_converges_for_a_mild_self_energy,qp_newton_flags_nonconvergence_when_iteration_budget_exhausted}` |
| G0W0@HF by contour deformation, every MO (H2O RHF; OH UHF, both spins) | the pole sum of the same projected $W$, real-axis roots of $Z > 1/2$ | $\le 2.7\times10^{-13}$ Ha (bar $10^{-10}$) | `contour_qp_roots_are_the_pole_sum_roots_{closed,open}_shell` in `crates/ferric-gw/tests/contour_deformation.rs` |
| G0W0@PBE water smoke test | | | `crates/ferric-gw/tests/g0w0_pbe_h2o.rs` |

A benchmark against experiment measures the method, not the
implementation, so it carries no pinned tolerance. For GW100, G0W0@HF gives
a mean absolute error of 0.353 eV at aug-cc-pVDZ and 0.491 eV at
aug-cc-pVTZ. The error grows with the basis because G0W0@HF overbinds: the
mean signed error is +0.07 eV at aug-cc-pVDZ and +0.38 eV at aug-cc-pVTZ,
and the smaller basis hides part of it by error cancellation. These numbers
are kept in the project's working notes, not in a test or a committed file.
The algebra of this chapter is exact. The numerical error budget is the
$W$ quadrature, the 18-node Padé extrapolation (largest for KS references,
whose $\epsilon_{\rm HOMO}$ lies far from $\epsilon_F$), the RI basis, and
the PDEP truncation when it is enabled.

## Sources {#continuation-and-qp-equation-sources}

| Source | What it gives |
|---|---|
| `scripts/gw_self_energy_sympy.py`, claims 4, 5, 6 | the proofs |
| `scripts/gw_contour_deformation_sympy.py`, claims CD1 to CD6; `scripts/prototypes/gw_continuation_proto.py` | contour deformation: proofs and the prototype measurements |
| Golze, Wilhelm, van Setten and Rinke, *J. Chem. Theory Comput.* **14**, 4856 (2018) | contour deformation for molecular core and deep states |
| Schott, Locht, Lundgren *et al.*, *Phys. Rev. B* **93**, 075104 (2016) | Padé averaging over node subsets |
| Nakatsukasa, Sète and Trefethen, *SIAM J. Sci. Comput.* **40**, A1494 (2018) | the AAA rational approximation |
| Vidberg and Serene, *J. Low Temp. Phys.* **29**, 179 (1977) | Thiele–Padé continuation |
| Zhu and Chan, *J. Chem. Theory Comput.* **17**, 727 (2021) | the `gw_ac` conventions matched here |
| Wilhelm, Golze, Talirz *et al.*, *J. Phys. Chem. Lett.* **9**, 306 (2018) | analytic-continuation G0W0 for molecules |
| van Setten *et al.*, *J. Chem. Theory Comput.* **11**, 5665 (2015) | the GW100 benchmark set |
