# Global and range-separated hybrids; tuning $\omega$ {#hybrids}

<!-- status: ready; registry: ks-hybrid-rsh, ks-omega-tuning -->

Exact exchange is the Hartree–Fock exchange energy evaluated with the
Kohn–Sham orbitals. It is not a function of the density at one point: it
couples every pair of points through the Coulomb kernel. A hybrid functional
replaces a fraction of the semilocal exchange by exact exchange. A
range-separated hybrid (RSH) uses one fraction when two electrons are close
and another when they are far apart, with the switch set by a parameter
$\omega$.

The plan: in @sec:hybrids-exact-exchange, split the Coulomb operator by distance, map libxc's
parameters onto ferric's two fractions, and show that the exchange part of
the Fock matrix is the derivative of the exchange energy; in @sec:hybrids-tuning, choose
$\omega$ per molecule by the ionization-potential condition. libxc
supplies the semilocal part and the fractions; the SCF builds the exact
exchange itself.

| Symbol | Meaning | Code name |
|---|---|---|
| $a$ | global exact-exchange fraction | `b3lyp_mix` (the field name is historical; it holds any functional's fraction) |
| $c_{\rm sr}, c_{\rm lr}, \omega$ | short- and long-range fractions, range separation (Bohr$^{-1}$) | `CamCoeffs { c_sr, c_lr, omega }`, `KMix` |
| $K[\mathrm{erfc}]$, $K[\mathrm{erf}]$ | exchange matrices of the two attenuated kernels | `k_sr`, `k_lr` |
| $J(\omega)$ | tuning objective | `OmegaEval::j` |

| Entry point | Location |
|---|---|
| Rust | `ferric-dft/src/libxc.rs::cam_coefficients`, `ferric-scf/src/fock_assembly.rs::{subtract_rsh_exchange,build_rsh_dfk_pair,subtract_rsh_exchange_sr_exact,exact_sr_k,exact_link_k}`, `ferric-scf/src/rsh_response.rs::exchange_response`, `ferric-scf/src/omega_tuning.rs::tune_omega`, `ferric-scf/src/rsh_lr.rs::RshLr` |
| CLI | `[dft] functional`, `[scf] rsh_lr_exchange`, `rsh_lr_anchor`, `rsh_sr_ace` |
| Python | `run_dft(functional=..., rsh_sr_exchange=..., rsh_lr_exchange=..., rsh_lr_anchor=..., rsh_sr_ace=..., screening=...)`, `tune_omega` |

## Exact exchange {#hybrids-exact-exchange}

**Splitting the operator.** Write the Coulomb operator as a Gaussian
integral,

$$ \frac1r = \frac{2}{\sqrt\pi}\int_0^\infty e^{-t^2r^2}\,dt , $$

and cut the integral at $t = \omega$. Substitute $u = tr$ in the lower part:
$\tfrac{2}{\sqrt\pi}\int_0^\omega e^{-t^2r^2}\,dt = \tfrac1r\,\tfrac{2}{\sqrt\pi}\int_0^{\omega r}e^{-u^2}\,du = \mathrm{erf}(\omega r)/r$.
The upper part is the rest, $\mathrm{erfc}(\omega r)/r$, since
$\mathrm{erf} + \mathrm{erfc} = 1$:

$$ \frac1r = \frac{\mathrm{erfc}(\omega r)}{r} + \frac{\mathrm{erf}(\omega r)}{r} . $$

The two pieces have different ranges. $\mathrm{erf}(\omega r)/r$ is finite at
$r = 0$ (it tends to $2\omega/\sqrt\pi$) and becomes $1/r$ at large $r$: it is
the long-range part. $\mathrm{erfc}(\omega r)/r$ is $1/r$ at short range and
decays like a Gaussian beyond $r \approx 1/\omega$: it is the short-range
part. $\omega$ is in Bohr$^{-1}$ on this page and in `tune_omega`, which
takes its bracket and returns $\omega^*$ in Bohr$^{-1}$. The attenuated MP2
methods of chapter @sec:mp2 take their user-facing $\omega$ in Å$^{-1}$, so
the two conventions can meet in one input; 1 Bohr$^{-1}$ is 1.8897 Å$^{-1}$.

**ferric's form.** The CAM form of Yanai, Tew and Handy writes the
exact-exchange kernel as $[a + b\,\mathrm{erf}(\omega r)]/r$ and gives the
rest, $[1 - a - b\,\mathrm{erf}(\omega r)]/r$, to the semilocal exchange; the
two sum to $1/r$. ferric writes every exact-exchange kernel as

$$ v_x^{\rm HF}(r) = c_{\rm sr}\,\frac{\mathrm{erfc}(\omega r)}{r} + c_{\rm lr}\,\frac{\mathrm{erf}(\omega r)}{r} . $$

As $r \to 0$ the kernel is $c_{\rm sr}/r$, so $c_{\rm sr}$ is the
exact-exchange fraction at short range; as $r \to \infty$ it is
$c_{\rm lr}/r$. Matching the Yanai form at the two ends gives
$c_{\rm sr} = a$ and $c_{\rm lr} = a + b$.

Check the limits in $\omega$. As $\omega \to 0$, $\mathrm{erf}(\omega r) \to 0$
and the kernel is $c_{\rm sr}/r$ at every distance: a global hybrid with
fraction $c_{\rm sr}$. As $\omega \to \infty$ the kernel is $c_{\rm lr}/r$. A
global hybrid is $c_{\rm sr} = c_{\rm lr} = a$, for which the kernel is
$a/r$ whatever $\omega$ is.

**libxc's convention.** libxc's `xc_hyb_cam_coef` returns $(\omega, \alpha, \beta)$
for the kernel $\alpha/r + \beta\,\mathrm{erfc}(\omega r)/r$: `cam_alpha`
multiplies the full-range operator and `cam_beta` the short-range one.
Substitute $1/r = \mathrm{erfc}/r + \mathrm{erf}/r$ into the $\alpha$ term
and collect:

$$ \frac{\alpha}{r} + \beta\,\frac{\mathrm{erfc}(\omega r)}{r} = (\alpha + \beta)\,\frac{\mathrm{erfc}(\omega r)}{r} + \alpha\,\frac{\mathrm{erf}(\omega r)}{r}, \qquad c_{\rm sr} = \alpha + \beta,\qquad c_{\rm lr} = \alpha . $$

That is the whole of `ferric-dft/src/libxc.rs::cam_coefficients` after the
FFI call:

<!-- excerpt: ferric-dft/src/libxc.rs::cam_coefficients -->
```rust
Some(CamCoeffs {
    omega,
    c_sr: alpha + beta,
    c_lr: alpha,
})
```

A functional with $\omega = 0$ has no `CamCoeffs`. Its global fraction $a$
is `xc_hyb_exx_coef` (`XcFunctional::exact_exchange_mix`, stored in
`XcDef::b3lyp_mix`). PySCF's `dft.libxc.rsh_coeff` returns
$(\omega, c_{\rm lr}, c_{\rm sr} - c_{\rm lr})$, the same split. The sign of
`cam_beta` tells the families apart: $\beta < 0$ means more exact exchange at
long range, $\beta > 0$ more at short range.

| Functional | libxc $(\alpha, \beta, \omega)$ | $c_{\rm sr}$ | $c_{\rm lr}$ | Kind |
|---|---|---|---|---|
| ωB97X | $(1, -0.842294, 0.3)$ | 0.157706 | 1 | long-range corrected |
| ωB97X-V | $(1, -0.833, 0.3)$ | 0.167 | 1 | long-range corrected |
| CAM-B3LYP | $(0.65, -0.46, 0.33)$ | 0.19 | 0.65 | Coulomb attenuated |
| LC-ωPBE | $(1, -1, 0.4)$ | 0 | 1 | long-range only |
| HSE06 | $(0, 0.25, 0.11)$ | 0.25 | 0 | screened (short-range only) |
| B3LYP, PBE0 | $\omega = 0$, $a = 0.2$, $0.25$ | $a$ | $a$ | global hybrid |

libxc's semilocal energy and potential for these functionals already carry
the complementary semilocal exchange, scaled, and for an RSH attenuated by
the matching short- or long-range factor. So ferric adds only the exact
exchange.

> **Verified equation {#eq:ks-rsh-libxc-map}** · the libxc map and the operator split
>
> The CAM split sums to $1/r$; libxc's $(\alpha, \beta)$ give
> $c_{\rm sr} = \alpha + \beta$, $c_{\rm lr} = \alpha$, and Yanai's $(a, b)$
> give $c_{\rm sr} = a$, $c_{\rm lr} = a + b$; numerically, on four s-type
> Gaussians the closed-form erf integrals equal quadrature of
> $1/r = (2/\sqrt\pi)\int_0^\infty e^{-t^2r^2}dt$ on $[0, \omega]$, and
> $K_{\rm tot}$ equals a K built on the CAM kernel directly.
>
> | | |
> |---|---|
> | Proof | `scripts/dft_hybrid_rsh_sympy.py`, claims A1, A2, B1, B3 |
> | Negative control | the runner swaps the libxc map to $(\alpha, \alpha + \beta)$ (C1, the published-fraction table, fails) and swaps the erf and erfc exchange matrices (B3 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-dft/src/libxc.rs::cam_coefficients`, `ferric-scf/src/fock_assembly.rs::subtract_rsh_exchange` |
> | Code test | `crates/ferric-scf/tests/validation_ks_energies.rs` (HSE06 and ωB97X-V against PySCF) |
>
> <!-- verified: id=ks.rsh.libxc-map; script=scripts/dft_hybrid_rsh_sympy.py; claim=A2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-dft/src/libxc.rs::cam_coefficients; registry=ks-hybrid-rsh -->

The script also checks the limits $\omega \to \infty$ (the erf integrals
become Coulomb integrals) and $\omega \to 0$ (they vanish), and that the
libxc values in the table map to the published short- and long-range
fractions.

**Mixing coefficients.** The SCF needs three numbers: the two fractions and
$\omega$. `ferric-dft/src/libxc.rs::k_mix_from_xc_def` (and `KsXc::k_mix`,
`KsXcUks::k_mix` in `ferric-dft/src/ks.rs`) turns a definition into
`ferric-dft/src/xc_trait.rs::KMix`:

<!-- excerpt: ferric-dft/src/libxc.rs::k_mix_from_xc_def -->
```rust
if let Some(cam) = xc.cam {
    KMix {
        sr: cam.c_sr,
        lr: cam.c_lr,
        omega: cam.omega,
    }
} else if let Some(mix) = xc.b3lyp_mix {
    KMix {
        sr: mix,
        lr: mix,
        omega: 0.0,
    }
} else {
    KMix {
        sr: 0.0,
        lr: 0.0,
        omega: 0.0,
    }
}
```

That is $(c_{\rm sr}, c_{\rm lr}, \omega)$ for an RSH, $(a, a, 0)$ for a
global hybrid and $(0, 0, 0)$ for a pure functional. Hartree–Fock, with no
functional, is $(1, 1, 0)$. A meta-GGA built from several libxc components
(`metagga_def_from_handles`) sums the components' `xc_hyb_exx_coef` into one
global $a$ (M06-2X: 0.54 from the exchange component, 0 from correlation),
takes `CamCoeffs` from at most one component, and refuses a definition that
has both. `xc_def_from_name_nspin_omega` overrides $\omega$ in every
component's `_omega` parameter and in `CamCoeffs.omega` together, and leaves
$\alpha$ and $\beta$ unchanged.

**Exchange matrices.** For an AO density $D$ and a kernel $v$,

$$ K[v]{(D)}_{\mu\nu} = \sum_{\lambda\sigma}(\mu\lambda|v|\nu\sigma)D_{\lambda\sigma}, \qquad J(D)_{\mu\nu} = \sum_{\lambda\sigma}(\mu\nu|\lambda\sigma)D_{\lambda\sigma} . $$

The exchange matrix the SCF subtracts is

$$ K_{\rm tot}(D) = c_{\rm sr}\,K[\mathrm{erfc}]{(D)} + c_{\rm lr}\,K[\mathrm{erf}]{(D)} . $$

For $\omega > 0$ the two matrices come from two density-fitting builders over
the same auxiliary basis (`config.df_k_aux`, default `def2-universal-jkfit`),
one per operator: `ferric-scf/src/fock_assembly.rs::build_rsh_dfk_pair`
builds them with `Operator::erfc(ω)` and `Operator::erf(ω)`. For
$\omega = 0$, $K_{\rm tot} = a\,K[1/r]$ from whichever K builder the run
selected.

**The closed-shell energy and its derivative.** With $D$ the total density,
$D = 2C_{\rm occ}C_{\rm occ}^{\mathsf T}$,

$$ E_x^{\rm HF} = -\tfrac14\,\mathrm{Tr}[D\,K_{\rm tot}(D)] = -\tfrac14\sum_{\mu\nu\lambda\sigma}D_{\mu\nu}(\mu\lambda|v|\nu\sigma)D_{\lambda\sigma} . $$

Differentiate with respect to $D_{\mu\nu}$. Each $D$ gives one term. For real
orbitals $(\mu\lambda|v|\nu\sigma) = (\lambda\mu|v|\sigma\nu)$, which is the
swap $(\mu\nu)\leftrightarrow(\lambda\sigma)$, so the two terms are equal:

$$ \frac{\mathrm dE_x^{\rm HF}}{\mathrm dD} = -\tfrac12K_{\rm tot}(D), \qquad F = h + J(D) - \tfrac12 K_{\rm tot}(D) + V_{xc} . $$

The exchange part of $F$ is the derivative of the exchange energy, for both
kernels at once, because $K_{\rm tot}$ is linear in $D$ and each kernel has
the symmetry.

**Open shell.** With per-spin densities
$D^\sigma = C^\sigma_{\rm occ}C^{\sigma\,\mathsf T}_{\rm occ}$
(`ferric-scf/src/uhf.rs::solve_uhf`, `ferric-scf/src/rohf.rs::solve_rohf`),

$$ E_x^{\rm HF} = -\tfrac12\sum_\sigma \mathrm{Tr}[D^\sigma K_{\rm tot}(D^\sigma)], \qquad F_\sigma = h + J(D^\alpha + D^\beta) - K_{\rm tot}(D^\sigma) + V_{xc}^\sigma . $$

The same argument gives $-K_{\rm tot}(D^\sigma)$: the $\tfrac12$ doubles to 1.
ROHF assembles the same $F_\alpha$ and $F_\beta$ and then couples them into its
Roothaan operator. With $D^\alpha = D^\beta = D/2$, both the energy and
$F_\sigma$ equal the closed-shell ones.

> **Verified equation {#eq:ks-rsh-exchange-derivative}** · the exchange part of $F$ is the derivative of $E_x$
>
> $\mathrm dE_x/\mathrm dD = -\tfrac12K_{\rm tot}(D)$ (closed shell) and
> $-K_{\rm tot}(D^\sigma)$ per spin (open shell), symbolically with generic
> 8-fold-symmetric integrals for both kernels; numerically by central
> differences of the total electronic energy for RHF with an RSH, a global
> hybrid and HF, and for UHF with an RSH; the open-shell form reduces to the
> closed-shell one at $D^\alpha = D^\beta = D/2$.
>
> | | |
> |---|---|
> | Proof | `scripts/dft_hybrid_rsh_sympy.py`, claims A3, B4, B5 |
> | Negative control | the runner doubles the energy trace (B4 fails), and changes the exchange factor of $F$ to $\tfrac14$ (closed shell) or $\tfrac12$ (per spin), each failing B5 |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/fock_assembly.rs::subtract_rsh_exchange` |
>
> <!-- verified: id=ks.rsh.exchange-derivative; script=scripts/dft_hybrid_rsh_sympy.py; claim=A3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/fock_assembly.rs::subtract_rsh_exchange; registry=ks-hybrid-rsh -->

The total energy follows section @sec:ks-equations-scf-iteration: one- and two-electron energy from
the Fock matrix before $V_{xc}$ is added, then $E_{xc}$ from the grid,

$$ E = \tfrac12\mathrm{Tr}[D(h + F_{\rm no\,xc})] + E_{xc} + E_{nn} = \mathrm{Tr}[Dh] + \tfrac12\mathrm{Tr}[DJ] - \tfrac14\mathrm{Tr}[D K_{\rm tot}] + E_{xc} + E_{nn}, $$

with $F_{\rm no\,xc} = h + J - \tfrac12 K_{\rm tot}$; open shell,
$\tfrac12\sum_\sigma\mathrm{Tr}[D^\sigma(h + F_{\sigma,\rm no\,xc})]$.

In the code, the last three lines of
`ferric-scf/src/fock_assembly.rs::subtract_rsh_exchange` form $K_{\rm tot}$
in place and subtract it:

<!-- excerpt: ferric-scf/src/fock_assembly.rs::subtract_rsh_exchange -->
```rust
k_sr *= c_sr;
k_sr.scaled_add(c_lr, &k_lr);
f.scaled_add(-eff_scale, &k_sr);
```

| Symbol | Code |
|---|---|
| $c_{\rm sr}K[\mathrm{erfc}] + c_{\rm lr}K[\mathrm{erf}]$ | `k_sr` after the first two lines |
| $\tfrac12$ (closed shell) or 1 (per spin) | `eff_scale` |

Two points about the function:

- **The occupation factor goes on the scale.** When the occupied MO
  coefficients are at hand, both K matrices are built from $C_{\rm occ}$ by
  the cheaper DF-K half-transform, which returns K for
  $C_{\rm occ}C_{\rm occ}^{\mathsf T}$. K is linear in $D$, so the factor 2 of
  the closed-shell density goes into `eff_scale` instead of into $C$. Scaling
  by an exact power of two avoids a $\sqrt2$ rounding on the coefficients.
- **No temporary for $K_{\rm tot}$.** The three in-place lines have the same
  element-wise association as forming $K_{\rm tot}$ and then subtracting it.

The response methods (stability, Newton, Z-vector, TDDFT) build the same
combination from the same pair of fitters for a density perturbation
(`exchange_response`), with the Fock's own sign and factor applied by the
caller.

### Exact short-range exchange {#hybrids-exact-sr-exchange}

By default both bands come from fitters. `rsh_sr_exchange = "link"`
(`ferric-scf/src/fock_assembly.rs::RshSrExchange`, Python
`run_dft(rsh_sr_exchange="link")`, no CLI key yet) builds $K[\mathrm{erfc}]$
exactly with LinK every iteration and keeps only $K[\mathrm{erf}]$ fitted:

$$ F \mathrel{-}= \tfrac12\big(c_{\rm sr}K[\mathrm{erfc}]_{\rm LinK} + c_{\rm lr}K[\mathrm{erf}]_{\rm fit}\big) . $$

Why is the short-range band the one to build exactly? Its kernel dies at
distances of order $1/\omega$, so a distance-aware bound can skip most of its
quartets. The combined Schwarz bound of section @sec:schwarz-combined-schwarz-bound
is such a bound and is valid for erfc; Schwarz alone does not see the
attenuation (section @sec:schwarz). The long-range band has no such
sparsity, and its fit needs only the diffuse part of the auxiliary basis.

`ferric-scf/src/driver.rs::rsh_exchange` sets the route up once per geometry.
It builds the erf fitter alone (`ferric-scf/src/fock_assembly.rs::build_rsh_lr_dfk`),
against the whole memory budget, and the erfc bounds with `config.screening`;
`ScfEnv.sr_exact` holds the bounds. CSAM is replaced by CSB for these bounds,
because CSAM is not defined for erfc. Each iteration
`ferric-scf/src/fock_assembly.rs::subtract_rsh_exchange_sr_exact` subtracts
both bands, and the short-range one comes from
`ferric-scf/src/fock_assembly.rs::exact_sr_k`, which is
`ferric-scf/src/fock_assembly.rs::exact_link_k` with `op = Operator::erfc(ω)`
(the anchored long-range route of `ferric-scf/src/rsh_lr.rs` calls it with
`Operator::erf(ω)`):

<!-- excerpt: ferric-scf/src/fock_assembly.rs::exact_link_k -->
```rust
let s = d.iter().fold(1.0_f64, |m, x| m.max(x.abs()));          // s = max(1, max|D|)
let bound = crate::screening::LinkBound::SchwarzRef(bounds);    // erfc Schwarz or CSB
let mut link = crate::link_k::LinkK::new(ctx, prep, &bound, op, thresh / s, budget); // tau / s
let mut k = Array2::<f64>::zeros(d.raw_dim());
let quartets = link.build(&(d / s), &mut k)?;                   // K[op](D / s)
k *= s;                                                         // s K(D / s) = K(D)
Ok((k, quartets))
```

Three points about it:

- **The density is scaled.** LinK's geometry pair list ignores the density
  and is a necessary condition only for $\max|D| \le 1$
  (section @sec:pair-lists-open-point-geometry-list). With $s = \max(1, \max|D|)$
  the per-quartet test on $D/s$ at $\tau/s$ is the test on $D$ at $\tau$,
  since both sides carry one factor $1/s$. The pair list on $D/s$ is then a
  necessary condition, because $\max|D/s| \le 1$. $K$ is linear in $D$, so
  $sK[D/s] = K[D]$. For $\max|D| \le 1$, $s = 1$ and the build is unchanged.
- **The threshold is the SCF's.** `sr.thresh` is `integral_thresh`
  (default `1e-12`), the threshold of the other four-centre builds.
- **The quartet count is returned.** The SCF adds it to its
  `computed_quartets` total, which also counts any direct-J quartets, so the
  erfc quartets are included in that total rather than reported separately.

What else must hold:

- **The default route is untouched.** `"fitted"` builds the SR/LR fitter
  pair as before; `test_fitted_is_the_default` requires the same energy bit
  for bit.
- **Paths that need the short-range fitter refuse.** UKS and ROKS
  (`ferric-scf/src/driver.rs::refuse_exact_sr`, called from the open-shell
  drivers), stability analysis (same function) and the Z-vector response
  (`ferric-scf/src/zvector_ks.rs::exact_sr_route`) refuse. The first two
  messages name `"fitted"` as the way out. Without the refusal `rsh_response` would find no SR fitter
  and the matvec would take the plain Coulomb kernel without saying so.
- **The gradient differentiates the same mixed energy.** The route records
  `DfJkRoute.rsh_sr_exact` (`ferric-scf/src/result.rs::DfJkRoute`, also in
  checkpoints), and `ferric-scf/src/df_gradient.rs::routed_two_electron_gradient`
  takes the exact four-centre derivative for the erfc band and the fitted one
  for the erf band.

Measured in the pull request that added the route (#789): on water / 6-31G
ωB97X the energy moves 7.7 µEh from the all-fitted route, which is the
short-range fit error; the analytic gradient matches finite differences to
1.5e-7. Standalone LinK timings of the short-range build are in
section @sec:schwarz-csb-consumers.

With `DERIV_CROSSCHECK=1` and PySCF and ferric importable, the proof script
also checks PySCF's `rsh_coeff`, ferric's `XcFunctional.exchange_mix`, and
ferric's `AoIntegrals.veff` energy against its potential by central
differences (ωB97X-V, CAM-B3LYP, HSE06 on H$_2$/STO-3G).

## Tuning $\omega$ {#hybrids-tuning}

A range-separated functional ships with one published $\omega$. Tuning
picks $\omega$ per molecule instead, by asking that the exact condition
$\varepsilon_{\rm HOMO} = -\mathrm{IP}$ of (generalized) Kohn–Sham theory
hold: the HOMO energy should equal minus the ionization potential computed
from two total energies. For a closed-shell neutral molecule and
its doublet cation at the same geometry, basis and grid,

$$ J(\omega) = \varepsilon_{\rm HOMO}(N;\omega) + E(N-1;\omega) - E(N;\omega), \label{eq:hybrids-1} $$

and `ferric-scf/src/omega_tuning.rs::tune_omega` minimizes $\lvert J\rvert$
by golden-section search. $E(N-1) - E(N)$ is the ΔSCF ionization potential,
so $J = 0$ means $\varepsilon_{\rm HOMO} = -\mathrm{IP}$.

Equation (@eq:hybrids-1) is the ionization-potential condition of Stein, Kronik and
Baer.

**What $J$ measures.** Let $E(N-1+n)$ be the energy with $n$ electrons in the
HOMO and every orbital optimal at each $n$. For orthonormal orbitals with
occupations $n_i$, the derivative of the energy at fixed orbitals is
$\partial E/\partial n_k = \varepsilon_k$: one term from $n_kh_{kk}$, and two
equal halves from the symmetric two-electron part. The orbitals are
stationary, so their relaxation does not add to the first derivative. Hence
$\varepsilon_{\rm HOMO}(n) = dE/dn$, and integrating from the cation to the
neutral molecule

$$ E(N) - E(N-1) = \int_0^1\varepsilon_{\rm HOMO}(n)\,dn, \qquad J = \int_0^1\big[\varepsilon_{\rm HOMO}(1) - \varepsilon_{\rm HOMO}(n)\big]\,dn . \label{eq:hybrids-tuning-curvature} $$

$J$ is therefore a measure of how far $E$ is from a straight line in the
electron number. It is zero when $E$ is linear, as it is for the exact
functional, and $\tfrac12\,d^2E/dn^2$ when the curvature is constant.
Semilocal functionals are usually convex, $J > 0$.

Hartree–Fock lies on the other side. Freeze its orbitals and remove spin
orbital $k$. The one-electron term $h_{kk}$ and the pair terms
$\sum_j\langle kj\|kj\rangle$ leave the energy, which is
$E(N-1) - E(N) = -\varepsilon_k$ and $J = 0$. Letting the cation relax can only
lower $E(N-1)$, so $J \le 0$. A functional whose exact exchange grows with
$\omega$ goes from the first behaviour towards the second, and the root in
between is the tuned $\omega$. The search does not check that the bracket
holds a root.

| Step | What | Function |
|---|---|---|
| 1 | bracket $[\omega_{\rm lo}, \omega_{\rm hi}] = [0.1, 1.0]$ Bohr$^{-1}$ | `OmegaTuneConfig::default` |
| 2 | at each $\omega$: RKS of the neutral, UKS of the doublet cation, both with `xc_omega` set (a functional without an $\omega$ parameter is an error) | `tune_omega` |
| 3 | exact $J$ in both states unless an RI-J auxiliary set is given | |
| 4 | cation internal stability (on by default): a saddle at the returned $\omega^*$ is an error naming $\omega$ and $\lambda_{\min}$ | `check_cation_stability` |
| 5 | branch check: the cation's spin-population asymmetry against the nearest evaluated $\omega$ (tolerance $10^{-7}$) | `branch_tol` |
| 6 | golden section to $\omega$ tolerance $5\times10^{-3}$, at most 24 evaluations | |

**Why the stability and branch checks.** $J(\omega)$ is a curve only if
every point is the same electronic state. The doublet cation of a symmetric
molecule can have two: the hole shared over symmetry-equivalent centres, or
localized on one of them. Which one an independent SCF reaches depends on
its guess, and golden section visits $\omega$ out of order, so independent
solves can assemble $J$ from two branches. Step 5 flags a jump in the
spin-population asymmetry. Step 4 runs the UKS orbital Hessian on every
cation (section @sec:stability), because a cation that is an internal saddle can have a
smooth $J$ and $\langle S^2\rangle$; only the Hessian's lowest eigenvalue
changes sign.

Water with ωB97X-V in def2-SVP, from the `589b50832` build, sorted by
$\omega$. The search makes 13 evaluations and returns the evaluated point
with the smallest $\lvert J\rvert$. For this functional the build skips
step 4 with a warning on stderr: ωB97X-V carries VV10, and the VV10
response (`ferric-dft/src/vv10.rs::Vv10Response`) is not wired into the
orbital Hessian.

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("def2-svp")

res = ferric.tune_omega(mol, bs, "wB97X-V")
print("omega* =", res["omega"], " J =", res["j"], " evaluations:", len(res["evals"]))
for e in sorted(res["evals"], key=lambda e: e["omega"]):
    print(f"  omega={e['omega']:.5f}  eps_HOMO={e['eps_homo']:.6f}  J={e['j']:+.3e}")
```

```text
omega* = 0.5057647468726341  J = -0.00016734847345856174  evaluations: 13
  omega=0.31246  eps_HOMO=-0.406423  J=+4.869e-02
  omega=0.44377  eps_HOMO=-0.444084  J=+1.326e-02
  omega=0.47477  eps_HOMO=-0.451253  J=+6.306e-03
  omega=0.49392  eps_HOMO=-0.455392  J=+2.251e-03
  omega=0.50124  eps_HOMO=-0.456917  J=+7.484e-04
  omega=0.50404  eps_HOMO=-0.457492  J=+1.813e-04
  omega=0.50576  eps_HOMO=-0.457845  J=-1.673e-04
  omega=0.50683  eps_HOMO=-0.458062  J=-3.821e-04
  omega=0.50856  eps_HOMO=-0.458412  J=-7.285e-04
  omega=0.51308  eps_HOMO=-0.459321  J=-1.629e-03
  omega=0.52492  eps_HOMO=-0.461648  J=-3.942e-03
  omega=0.57508  eps_HOMO=-0.470704  J=-1.306e-02
  omega=0.65623  eps_HOMO=-0.482924  J=-2.573e-02
```

Golden section keeps a bracket and two interior points at the fractions
$1 - \varphi^{-1}$ and $\varphi^{-1}$ of it, $\varphi^{-1} = 0.618\ldots$
(`INVPHI`). Each step discards the end next to the worse point and reuses
the other interior point, so one new evaluation shrinks the bracket by
$\varphi^{-1}$. From the default bracket of width 0.9 to the tolerance
$5\times10^{-3}$ takes 11 steps after the first two evaluations, 13
evaluations in all, well inside the cap of 24. The function returns the
evaluated $\omega$ with the smallest $\lvert J\rvert$, not the midpoint of the
final bracket. This is one step of the loop in `golden_section`, which
`tune_omega` calls, unchanged:

<!-- excerpt: ferric-scf/src/omega_tuning.rs::golden_section -->
```rust
if fc < fd {
    b = d;
    d = c;
    fd = fc;
    c = b - (b - a) * INVPHI;
    fc = f(c)?;
} else {
    a = c;
    c = d;
    fc = fd;
    d = a + (b - a) * INVPHI;
    fd = f(d)?;
}
```

Here `f` runs the two SCFs at one $\omega$ and returns $\lvert J\rvert$; `c`
and `d` are the interior points, and `fc`, `fd` their values. When
$\lvert J(c)\rvert < \lvert J(d)\rvert$ the minimum lies in $[a, d]$, so $b$
moves to $d$, the old $c$ becomes the new $d$, and only the new $c$ costs an
evaluation.

Why can the other point be reused? With $q = \varphi^{-1}$ the points are
$c = b - q(b - a)$ and $d = a + q(b - a)$. After $b \leftarrow d$ the new upper
point is $a + q(d - a) = a + q^2(b - a)$, and $q^2 = 1 - q$ makes it $c$. The
other branch is its mirror image. The width after $k$ steps is $0.9\,q^k$, below
$5\times10^{-3}$ first at $k = 11$ ($4.5\times10^{-3}$).

If $\lvert J\rvert$ has one minimum in the bracket, the minimum stays inside
$[a, b]$, and so does the best point evaluated. The error of $\omega^*$ is
therefore below the tolerance. `converged` is true when both hold: the bracket
is narrower than `omega_tol`, and $J$ changes sign over the evaluations.
Otherwise the best point is still returned, and `search_warning` says why:

- *No root in the bracket.* $\lvert J\rvert$ falls towards one end, or has a
  minimum above zero, and the search ends there with $J$ of one sign
  everywhere. Widen the bracket. A root closer than `omega_tol` to an end can
  give the same warning, with a small $\lvert J\rvert$.
- *Too few evaluations.* The bracket is still wider than `omega_tol` after
  `max_evals`. The default bracket and tolerance need 13; the default cap is
  24.

> **Verified equation @eq:hybrids-tuning-curvature** · the condition and the search
>
> The slope, the integral and the frozen-orbital result hold symbolically, the
> second for a general quartic $E(n)$. The transcribed loop
> reproduces the 13 values of $\omega$ in the water table and
> $\omega^* = 0.5057647468726$. On 400 random functions with one root the
> largest error of $\omega^*$ is $8.6\times10^{-4}$ (bar $5\times10^{-3}$).
>
> | | |
> |---|---|
> | Proof | `scripts/omega_tuning_sympy.py`, checks `orbital-energy-is-slope`, `curvature`, `koopmans-frozen`, `golden-ratio`, `search-steps`, `best-in-bracket`, `no-root`, `cap-flag` |
> | Negative control | the runner flips the sign of $\varepsilon_{\rm HOMO}$, uses 0.6 for `INVPHI`, swaps the branches, drops the exchange integrals, ignores the sign of $J$, ignores the final width; each turns its check red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-scf/src/omega_tuning.rs::{eval_j_seeded,tune_omega}` |
> | Code test | `omega_star_h2o_wb97xv_vs_pyscf` in `crates/ferric-scf/tests/validation_rsh_omega.rs` |
>
> <!-- verified: id=ks.omega-tuning; script=scripts/omega_tuning_sympy.py; claim=curvature; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-scf/src/omega_tuning.rs::{eval_j_seeded,tune_omega}; rust_test=ferric-scf/tests/validation_rsh_omega.rs::omega_star_h2o_wb97xv_vs_pyscf; registry=ks-omega-tuning -->

Continuation (seeding each solve from the nearest evaluated $\omega$) is
off by default: it leaves $\omega^*$ bit-identical on H2O and NH3, and moves
$J$ only by SCF stopping noise. For a VV10 functional the cation stability
cannot be analysed (the VV10 response is not wired into the orbital
Hessian), and the result says so.

## Options {#hybrids-options}

| Option | Effect |
|---|---|
| `RhfConfig::xc_omega` (Rust only; `tune_omega` sets it per evaluation) | overrides $\omega$ in every component's `_omega` parameter and in `CamCoeffs` together; $\alpha$, $\beta$ unchanged |
| `[scf] k_builder` | for $\omega > 0$ the two K matrices come from DF-K over `df_k_aux` (default `def2-universal-jkfit`) |
| `rsh_sr_exchange = "link"` (Python `run_dft` only) | $K[\mathrm{erfc}]$ exactly by LinK, $K[\mathrm{erf}]$ fitted over `df_k_aux`; closed-shell RKS only (section @sec:hybrids-exact-sr-exchange) |
| `screening = "csb"` | the bound of that LinK build; `"csam"` falls back to CSB for it |
| `rsh_lr_exchange = "cosx"` / `"link"` (Python `run_dft`, CLI `[scf]`) | $K[\mathrm{erf}]$ by COSX on the erf kernel (no long-range RI-K tensor) or exactly by LinK every iteration; closed-shell RKS energies only |
| `rsh_lr_anchor = "link"`, `rsh_lr_anchor_threshold` | $K[\mathrm{erf}] \approx K_x(D_r) + s\,K_c(\delta/s)$, $\delta = D - D_r$, $s = \max\lvert\delta\rvert$ (the cheap builder on the difference density, since COSX is not linear in $D$), with one exact LinK build at an anchor density and one after the SCF gate first passes; the energy is exact at the anchor and through first order in $\delta$, with the second-order term $-\tfrac{c}{4}\mathrm{tr}(\delta\, s\,K_c(\delta/s))$ from the cheap builder (`ferric-scf/src/rsh_lr.rs`) |
| `rsh_sr_ace = k` (Python `run_dft`, CLI `[scf]`) | $K[\mathrm{erfc}]$ exact every $k$-th Fock build and a frozen compressed operator $W M^{-1} W^{\mathsf T}$ ($W = KC$, $M = C^{\mathsf T}W$) between; DIIS restarts at each exact build, a passed gate is re-checked with exact operators; implies `rsh_sr_exchange = "link"`; closed-shell RKS energies only (`ferric-scf/src/rsh_sr_ace.rs`) |
| `tune_omega(continuation=, branch_tol=, check_cation_stability=)` | as above |

## Numerical anchors {#hybrids-numerical-anchors}

| Quantity | Value | Source |
|---|---|---|
| HSE06 RKS energy vs PySCF | $4.2\times10^{-12}$ Ha | `crates/ferric-scf/tests/validation_ks_energies.rs` |
| ωB97X-V UKS energy vs PySCF | $6\times10^{-6}$ Ha (DF-K metrics differ) | the same |
| tuning, H2O and NH3 / def2-SVP, ωB97X-V: $\varepsilon_{\rm HOMO}$, IP, $J$, $\omega^*$ vs PySCF | $\le 6.7\times10^{-6}$ Ha, $\le 8.8\times10^{-7}$ Ha, $\le 6.3\times10^{-6}$ Ha, $\le 2.8\times10^{-5}$ Bohr$^{-1}$ | `crates/ferric-scf/tests/validation_rsh_omega.rs` |
| exact short-range route, water / 6-31G ωB97X: energy moves off the fitted route, analytic gradient vs finite differences; UKS refuses | analytic vs FD 1.5e-7 (#789) | `crates/ferric-scf/tests/df_jk_gradient.rs` (`wb97x_exact_sr_energy_and_gradient_match_fd`, `uks_refuses_exact_sr`) |
| exact short-range route from Python: moves the energy ($10^{-9}$ to $10^{-4}$ Ha), CSB equals Schwarz to $10^{-8}$ Ha, `"fitted"` is the default bit for bit | per test | `crates/ferric-python/tests/test_rsh_exact_sr.py` |
| cation $\lambda_{\min}$ vs PySCF | $\le 2.3\times10^{-8}$ Ha/rad², sign matches at all 13 points | `crates/ferric-scf/tests/validation_rsh_cation_stability.rs` |

## Sources {#hybrids-sources}

| Source | What it gives |
|---|---|
| `crates/ferric-scf/src/omega_tuning.rs` module documentation | the cation-branch problem and the measurements behind the defaults |
| Yanai, Tew and Handy, Chem. Phys. Lett. 393, 51 (2004) | the CAM form |
| Stein, Kronik and Baer, J. Am. Chem. Soc. 131, 2818 (2009) | the tuning condition |
