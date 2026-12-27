# Ring amplitudes with a threshold: local dRPA {#local-drpa}

<!-- status: verify; registry: drpa, drpa-local -->

In Boys-localized orbitals each occupied orbital sits on a bond or a lone
pair, and each local virtual sits near some atom. Two particle-hole
fluctuations far apart interact weakly, so most elements of the ring
coupling $K_{ia,jb} = 2(ia|jb)$ are small, as in local MP2 (section @sec:amplitude-lmp2).
The local approximation drops the amplitudes whose coupling element is below
a threshold $\varepsilon$ and solves the Riccati equation (@eq:drpa-three-ways-2) on the
pattern that is left. At $\varepsilon = 0$ nothing is dropped and the energy
is exact dRPA. At finite $\varepsilon$ it is an approximation whose error has
an exact expression but no guaranteed sign.

The plan: the masked equation (@sec:local-drpa-masked-riccati-equation) and its error (@sec:local-drpa-error-identity), the
algorithm (@sec:local-drpa-algorithm), then options and the measured error map.

| Index | Range | Code name |
|---|---|---|
| $i, j$ | λ-Boys-localized active occupied orbitals | |
| $a, b$ | localized virtuals (projected valence virtuals and hard virtuals, as in local MP2) | |
| $\varepsilon$ | amplitude threshold, Hartree | `eps` |

| Entry point | Location |
|---|---|
| Rust | `ferric-mp2/src/drpa_amplitude.rs::{amplitude_drpa,amplitude_drpa_direct,amplitude_drpa_scan,riccati_masked_solve}` |
| CLI | `method.kind = "drpa"` with `[local] scheme = "amplitude-threshold"` and `eps` or `eps_sweep` (`examples/water-drpa-local.toml`) |
| Python | `run_drpa(local="amplitude-threshold", eps=...)`, `run_drpa_scan(eps_list=...)` |

## The masked Riccati equation {#local-drpa-masked-riccati-equation}

In the localized basis $K_{ia,jb} = 2(ia|jb)$ is symmetric under
$(ia) \leftrightarrow (jb)$. The kept pattern is

$$ \mathcal M = \{(ia, jb) : |K_{ia,jb}| > \varepsilon\}, $$

closed under the swap because $\mathbf K$ is symmetric. This is the sharp mask,
`switch_ratio = 1`. By default the elements between $\varepsilon/2$ and
$\varepsilon$ stay too, with a level shift, and the factors of the ring products carry
the same weights: the equation is (@eq:smooth-cutoff-ring) of section
@sec:lmp2-smooth-cutoff, and the rest of this section holds with it. Also by
default an element with $\lvert K_{ia,jb}\rvert \le \varepsilon$ stays when its
Fock-dressed value exceeds $\varepsilon$, the screen of section
@sec:amplitude-lmp2-fock-screen (`fock_screen`). The occupied orbitals are the
λ-Boys orbitals of section @sec:amplitude-lmp2-lambda-boys (`lambda_boys`, default
10). The amplitudes are
restricted to $\mathcal M$, and the diagonally preconditioned fixed point of
section @sec:drpa-three-ways is projected onto $\mathcal M$ after each step:

$$ \mathbf T \leftarrow P_{\mathcal M}\Big[\mathbf T - \mathbf R(\mathbf T)/\bar{\mathbf D}\Big], \qquad E_c(\varepsilon) = \tfrac12\sum_{(ia,jb)\in\mathcal M}K_{ia,jb}T_{ia,jb} . \label{eq:rpa-drpa-local-mask} $$

$P_{\mathcal M}$ is the `apply_pattern` call in the loop of section
@sec:drpa-three-ways-ring-amplitudes. It zeroes both the residual and the
update outside the pattern, so the dropped amplitudes are exactly zero and
the Riccati equation holds on the kept ones to the stopping tolerance. The ring products $\mathbf K\mathbf T$, $\mathbf T\mathbf K$ and
$\mathbf T\mathbf K\mathbf T$ run over a ragged (per-pair) storage of the
kept blocks. An integral-free distance gate can drop whole occupied pairs
before assembly (`pair_gate_cal`).

Check the trivial limit. At $\varepsilon = 0$ the code keeps every element,
zeros included (it tests `cfg.eps == 0.0 || x.abs() > cfg.eps`), so $P_{\mathcal M}$
does nothing and (@eq:rpa-drpa-local-mask) is the unmasked iteration of (@eq:drpa-three-ways-2).

The energy sum of the code runs over the pattern only. From
`ferric-mp2/src/drpa_amplitude.rs::masked_energy`, unchanged:

<!-- excerpt: ferric-mp2/src/drpa_amplitude.rs::masked_energy -->
```rust
let mut e_corr = 0.0;
for (of, t) in pairs.iter().zip(t) {
    let pat = rg.pairs[of.p].pat.iter();
    for ((&on, b), t) in pat.zip(of.of_pairs(rg)).zip(t) {
        if on {
            e_corr += 0.5 * b * t;
        }
    }
}
```

| Code | Equation |
|---|---|
| `of`, `rg.pairs[of.p]` | ordered occupied pair $(i, j)$ and its stored block |
| `on` | $(ia, jb) \in \mathcal M$, over $a$ and $b$ in the pair's virtual domains |
| `b`, `t` | $K_{ia,jb}$, $T_{ia,jb}$ |

### The error of the mask {#local-drpa-error-identity}

The residual the code drives to zero, with $\mathbf D$ the matrix
$f_{ab}\delta_{ij} - f_{ij}\delta_{ab}$, is

$$ \mathbf R(\mathbf T) = \mathbf K + \mathbf D\mathbf T + \mathbf T\mathbf D + \mathbf K\mathbf T + \mathbf T\mathbf K + \mathbf T\mathbf K\mathbf T . $$

Let $\mathbf T_0$ solve $\mathbf R = 0$, let $\mathbf T_\varepsilon$ be the
masked solution, and write $\boldsymbol\delta = \mathbf T_0 - \mathbf T_\varepsilon$.
$\mathbf R$ is quadratic, so its expansion about $\mathbf T_\varepsilon$ stops
at second order:

$$ 0 = \mathbf R(\mathbf T_\varepsilon) + \mathbf L\boldsymbol\delta + \boldsymbol\delta\mathbf L^{\mathsf T} + \boldsymbol\delta\mathbf K\boldsymbol\delta, \qquad \mathbf L = \mathbf D + \mathbf K + \mathbf T_\varepsilon\mathbf K . $$

The energy error is $-\tfrac12\langle\mathbf K, \boldsymbol\delta\rangle$. To
express it through the residual, define the adjoint matrix
$\boldsymbol\Lambda$ by

$$ \mathbf L^{\mathsf T}\boldsymbol\Lambda + \boldsymbol\Lambda\mathbf L = \tfrac12\mathbf K . $$

Then $\tfrac12\langle\mathbf K, \boldsymbol\delta\rangle = \langle\boldsymbol\Lambda, \mathbf L\boldsymbol\delta + \boldsymbol\delta\mathbf L^{\mathsf T}\rangle$.
Insert the expansion. $\mathbf R(\mathbf T_\varepsilon)$ is zero on the
pattern, so only the dropped elements remain:

$$ E_c(\varepsilon) - E_c(0) = \sum_{\notin\mathcal M}\Lambda_{ia,jb}\,R_{ia,jb}(\mathbf T_\varepsilon) + \langle\boldsymbol\Lambda, \boldsymbol\delta\mathbf K\boldsymbol\delta\rangle . \label{eq:rpa-drpa-local-error} $$

This is exact. Read its two terms.

- *The second is not negative.* $\mathbf K$ is positive semidefinite, and so
  is $\boldsymbol\delta\mathbf K\boldsymbol\delta$. When the eigenvalues of
  $\mathbf L$ have positive real parts, as they do at a stable solution,
  the Lyapunov equation makes $\boldsymbol\Lambda$ positive semidefinite too.
- *The first is a product of two small numbers.* On a dropped element
  $\mathbf R$ is $K_{ia,jb}$ plus ring terms, and $\boldsymbol\Lambda$ is
  $K_{ia,jb}/(2\Delta_{ij}^{ab})$ plus ring terms.

So the error is second order in what is dropped, as in local MP2, although
dRPA is not variational in the amplitudes. To lowest order it is

$$ E_c(\varepsilon) - E_c(0) \approx \sum_{\notin\mathcal M}\frac{K_{ia,jb}^2}{2\Delta_{ij}^{ab}} > 0 , $$

of size at most (dropped count)$\,\times\,\varepsilon^2/(2\Delta_{\min})$.
It grows faster than linearly in $\varepsilon$, because the count grows too.

What differs from local MP2 is the sign. In (@eq:cc-local-mask-error) both
factors are the same residual. Here $\Lambda$ and $R$ are not proportional.
With all pair gaps equal to $\Delta$ and $\mathbf k = P_{\mathcal M}\mathbf K$,
through third order in $\mathbf K$,

$$ E_c(\varepsilon) - E_c(0) = \frac1{2\Delta}\sum_{\notin\mathcal M}\Big[\mathbf K - \frac2\Delta\mathbf K\mathbf K\Big]\Big[\mathbf K - \frac1\Delta(\mathbf K\mathbf k + \mathbf k\mathbf K)\Big] . $$

The two brackets nearly agree. When a direct coupling almost cancels against
the ring terms, one can change sign before the other. A model does it:

$$ \mathbf K = \begin{pmatrix}0.3 & 0.2 & 0.045\\ 0.2 & 0.3 & 0.2\\ 0.045 & 0.2 & 0.3\end{pmatrix}, \qquad \mathbf D = 0.3\,\mathbf 1 , $$

with the element 0.045 dropped, gives an energy *below* the exact one by
$1.8\times10^{-4}$ of it. $\mathbf K$ is positive definite and the
reference is stable. So no sign can be promised, but a negative
error needs a dropped element that the rings nearly cancel, where the error is
small.

An unconverged solve leaves a residual on the pattern as well. It enters the
same formula with the weight $\Lambda$ on the pattern, which is not small: a
solver error is first order.

> **Verified equation @eq:rpa-drpa-local-error** · the error of the masked Riccati energy
>
> The expansion of $\mathbf R$ holds with noncommuting symbols. On 20
> random models with non-diagonal $\mathbf D$ the identity holds to
> $4.0\times10^{-15}$ relative and its second term is positive. Halving the
> dropped couplings between two blocks divides the error by 4.000. The
> equal-gap form holds symbolically for a $3\times3$ model through third order,
> and the negative error above is reproduced.
>
> | | |
> |---|---|
> | Proof | `scripts/local_amplitude_mask_sympy.py`, checks `riccati-expansion`, `riccati-error-identity`, `riccati-error-order`, `riccati-equal-gaps`, `riccati-sign`; the $\varepsilon = 0$ limit in `scripts/rpa_drpa_pdep_sympy.py`, check `riccati-vs-definition` |
> | Negative control | the runner drops $\mathbf T\mathbf K\mathbf T$ from the residual and counts $\mathbf K\mathbf T$ twice; each turns its check red |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/drpa_amplitude.rs::riccati_masked_solve` |
> | Code test | `drpa_amplitude_eps_sweep_alkane_8_631g` in `crates/ferric-mp2/tests/validation_drpa_amplitude.rs` |
>
> <!-- verified: id=rpa.drpa.local-error; script=scripts/local_amplitude_mask_sympy.py; claim=riccati-error-identity; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/drpa_amplitude.rs::riccati_masked_solve; rust_test=ferric-mp2/tests/validation_drpa_amplitude.rs::drpa_amplitude_eps_sweep_alkane_8_631g; registry=drpa-local -->

## The algorithm {#local-drpa-algorithm}

| Step | Quantity | Function |
|---|---|---|
| 1 | RHF; λ-Boys-localized occupied orbitals; projected valence virtuals and hard virtuals | shared with local MP2 (`ferric-mp2/src/lmp2_amplitude.rs::build_vvhv`) |
| 2 | $K$ blocks in the localized basis, assembled from the global three-index tensor (`amplitude_drpa`) or integral-direct (`amplitude_drpa_direct`) | `assemble_ragged_direct`, `assemble_ragged_direct_local` |
| 3 | the pattern $\mathcal M$ | in `riccati_masked_solve` |
| 4 | preconditioned fixed point, optional DIIS on the increment, stop at $\lVert\mathbf R\rVert/\lVert\mathbf K\rVert < \max(10^{-12}, c\,\varepsilon)$ with $c$ = `eps_rtol_factor`, error after 500 iterations | `riccati_masked_solve` |
| 5 | optionally the canonical plasmon energy, for the error printout | `canonical_plasmon_drpa` |

The CLI uses the global-tensor assembly (`amplitude_drpa`). The
integral-direct assembly is a library entry point for this method; both feed
the same `riccati_masked_solve`. `eps_sweep` and `run_drpa_scan` reuse one
SCF and one localized assembly across thresholds.

Before step 1's localization (and, from the CLI and `run_drpa`, before the
SCF) the run takes the early memory check of every local method
(section @sec:amplitude-lmp2-reproducibility-memory). At $\varepsilon = 0$,
the smallest $\varepsilon$ of a sweep, it charges the full pair space and the
Riccati working sets (`exact_riccati_least_bytes`), without the
ring-product plan, which the solve leaves out when it does not fit, and with the
DIIS history on scratch disk. That
is how an exact solve that cannot fit is refused before any integral; at $\varepsilon > 0$ those scale with the
pattern and the solve charges them itself (`LocalDrpaMemory`).

The solve holds four copies of the amplitudes at a time, plus the ring-product
plan, or one copy of $\mathbf K$ in its place. A DIIS subspace of $s$ steps adds
$2s$ copies of the kept amplitudes, those of past steps and their increments. Where the memory budget
does not hold them, they go to scratch disk (`ferric-solve/src/diis.rs::Diis`),
are read and written as whole vectors or in chunks of 8 MB, and give the same
energy bit for bit. The choice follows from the sizes and the budget, the run
prints it, and the results record it as `diis_storage`. `[memory] storage`
overrides it. If the disk has no room either, or fails when it is written, the history stays in
memory with the same bits and the run goes on over the budget, with a warning in the output and in the certificate.

With DIIS on, the solver checks the residual a second time on the
extrapolated amplitudes it returns, and stops with an error if they fail the
tolerance that the pre-extrapolation iterate passed.

## Options {#local-drpa-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `[local] eps`, `eps=` | $\ge 0$ | none, required | the threshold; 0 is exact |
| `[local] eps_sweep`, `run_drpa_scan(eps_list=)` | list | | several thresholds on one SCF |
| `[local] reference`, `compute_reference=` | bool | false | also compute the canonical plasmon energy and print the error |
| `diis=` | integer, 0 off | 8 (Python, CLI) | DIIS subspace |
| `eps_rtol_factor=` | float | 0.003 (Python, and fixed in the CLI, which has no key for it); off in the library | stop at relative residual $\max(10^{-12}, c\,\varepsilon/\rho)$, $\rho$ the `switch_ratio`; 0 disables the link, leaving $10^{-12}$ |

`[local]` on a kind other than `rimp2`, `drpa` and `linlccd`, or a stray key,
is an error. `eps` has no default because it is part of the model, like the
basis set. At finite $\varepsilon$ the stopping tolerance is part of the
result too, and it does have a default: the energy carries a solver error
of the order of $c\,\varepsilon$ times the residual-to-energy sensitivity,
which the water example below shows can exceed the truncation error.

## Numerical anchors {#local-drpa-numerical-anchors}

From `site/src/reference/validation.md` (the `drpa` row and its anchors) and
`crates/ferric-mp2/tests/validation_drpa_amplitude.rs`.

**Exact limit.** At $\varepsilon = 0$ the Riccati solve, the integral-direct
route and the in-crate plasmon reference match an independent numpy plasmon
dRPA on PySCF integrals to $\le 3.0\times10^{-11}$ Ha (H2, H2O, n-butane,
n-octane; frozen cores 0, 1 and 4).

**Finite threshold.** n-octane / 6-31G (cc-pVDZ-RI), carbon cores frozen,
against the external $\varepsilon = 0$ reference, with the stopping
tolerance fixed at $10^{-12}$ (no link to $\varepsilon$) and the sharp mask (`switch_ratio = 1`), so the differences
are truncation error alone. There is no external finite-$\varepsilon$
reference.

| $\varepsilon$ | $E_c(\varepsilon) - E_{\mathrm{ref}}$ (Ha) | amplitudes kept |
|---|---|---|
| $10^{-6}$ | $+7.2\times10^{-7}$ | 81% |
| $10^{-5}$ | $+2.2\times10^{-5}$ | 49% |
| $10^{-4}$ | $+5.2\times10^{-4}$ | 17% |
| $10^{-3}$ | $+9.8\times10^{-3}$ | 2.8% |

The error is positive (less correlation) at every threshold measured and
grows faster than linearly in $\varepsilon$ over this range: each tenfold
step in $\varepsilon$ multiplies it by 19 to 30. The kept fraction falls
quickly over the same range, so each step drops more amplitudes as well as
larger ones. That is one molecule in one basis; the test asserts only the
sign and the monotonic growth. With the default smooth cutoff the errors are
$2.0\times10^{-8}$, $2.1\times10^{-6}$, $1.3\times10^{-4}$ and
$4.6\times10^{-3}$ Ha at the same thresholds. The positive sign is what the
leading term of (@eq:rpa-drpa-local-error) gives; the identity allows either.

A smaller case you can run in seconds (output of 2026-12-26):
`run_drpa_scan` sweeps $\varepsilon$ on one SCF of water / 6-31G (oxygen
core frozen), with the stopping tolerance fixed at $10^{-12}$
(`eps_rtol_factor=0.0`) so that the difference is the truncation error
alone, and the solver's final relative residual printed beside it.

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("6-31g")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

eps_list = [0.0, 1e-5, 1e-4, 2e-4, 3e-4, 1e-3]
rows = ferric.run_drpa_scan(mol, bs, aux, eps_list=eps_list, frozen_core=1, eps_rtol_factor=0.0,
                             switch_ratio=1.0, fock_screen=False, lambda_boys=0.0)
e0 = rows[0]["e_corr"]
for eps, r in zip(eps_list, rows):
    print(f"eps={eps:.0e}  E_c - E_c(0)={r['e_corr'] - e0:+.2e}  kept={r['keep_fraction']:.4f}  relres={r['relres']:.1e}")
```

```text
eps=0e+00  E_c - E_c(0)=+0.00e+00  kept=1.0000  relres=1.5e-13
eps=1e-05  E_c - E_c(0)=-2.78e-17  kept=0.9219  relres=1.5e-13
eps=1e-04  E_c - E_c(0)=+1.20e-08  kept=0.9141  relres=1.7e-13
eps=2e-04  E_c - E_c(0)=+2.42e-07  kept=0.9062  relres=1.7e-13
eps=3e-04  E_c - E_c(0)=+2.42e-07  kept=0.9062  relres=1.7e-13
eps=1e-03  E_c - E_c(0)=+4.59e-06  kept=0.8594  relres=1.9e-13
```

The kept patterns are nested, so an equal kept fraction means the same
pattern. At $10^{-5}$ the mask drops 80 of 1024 amplitudes, whose coupling
elements vanish, and the energy is exact to rounding. The first threshold
in the list that drops a nonzero amplitude is $10^{-4}$, with an error of
$+1.2\times10^{-8}$ Ha; at $10^{-3}$ it is $+4.6\times10^{-6}$ Ha, positive
as on n-octane. These rows are the plain sharp mask. With the defaults (smooth
cutoff, Fock screen, λ-Boys orbitals) the pattern keeps 97.7% and the error is zero
to rounding at every $\varepsilon$ of the list. With the default
`eps_rtol_factor=0.003` that scan stops at relative residual
$\max(10^{-12}, 0.003\,\varepsilon/2)$, and the solver error
($1.8\times10^{-9}$ Ha at $10^{-4}$) is all of the error there. Compare a local
run with its exact limit only at a tolerance tight enough that the
difference stops moving.

## Sources {#local-drpa-sources}

| Source | What it gives |
|---|---|
| `site/src/methods/rpa-gw.md`, "Exact and local dRPA" | the user guide |
| `crates/ferric-mp2/tests/validation_drpa_amplitude.rs` | the anchors and the threshold sweep |
| module documentation of `crates/ferric-mp2/src/drpa_amplitude.rs` | the mask, the assembly paths |

**Known limits (2026-11-15).** Closed shell, HF reference, energy only. No
scaling claim: the CLI assembly builds the global three-index tensor.
