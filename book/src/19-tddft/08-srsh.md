# Screened range-separated hybrids {#srsh}

<!-- status: ready; registry: tddft -->

A range-separated hybrid puts a fixed fraction of exact exchange at long
range, $c_{\rm lr} = 1$ for the long-range-corrected forms. In a dielectric
the electron–hole interaction at long range is screened by $1/\varepsilon$,
so a functional meant for a solvated or condensed molecule should carry
$c_{\rm lr} = 1/\varepsilon$ instead. The screened range-separated hybrid
(SRSH) does this inside the functional. It is a ground-state functional: the
SCF, the semilocal complement and the response kernel all carry the same
three parameters. This section defines it, gives the libxc functional
ferric evaluates it through, and lists the paths that must receive the
parameters.

| Symbol | Meaning | Code name |
|---|---|---|
| $\alpha$ | short-range exact-exchange fraction | `SrshParams::alpha` |
| $\alpha + \beta$ | long-range exact-exchange fraction; $1/\varepsilon_{\rm LR}$ in the screened form | `SrshParams::c_lr` |
| $\omega$ | range-separation parameter (Bohr⁻¹) | `SrshParams::omega` |
| $a, b$ | libxc CAM coefficients `_alpha`, `_beta` ($c_{\rm lr} = a$, $c_{\rm sr} = a + b$) | `SrshParams::libxc_ext_params` |

| Entry point | Location |
|---|---|
| Name | `SRSH-PBE(alpha=…, eps=…, omega=…)` or `SRSH-PBE(alpha=…, beta=…, omega=…)` wherever a functional name is accepted |
| Rust | `ferric-dft/src/srsh.rs::parse_srsh_name`, `ferric-dft/src/srsh.rs::srsh_pbe_def` |
| Python | `run_dft(functional=...)`, `run_uks(functional=...)`, `run_tddft(functional=...)` |

## The functional {#srsh-def}

Partition the Coulomb operator with the error function and give exact
exchange a fraction that runs from $\alpha$ at short range to $\alpha + \beta$
at long range:

$$ \frac1r = \frac{\alpha + \beta\,\operatorname{erf}(\omega r)}{r}
+ \frac{1 - \alpha - \beta\,\operatorname{erf}(\omega r)}{r} . $$

The first term is treated with exact (HF) exchange, the second with
semilocal exchange. Use $\operatorname{erf} = 1 - \operatorname{erfc}$ to
write each part as a short-range (erfc) and a long-range (erf) piece:

$$ E_{xc}^{\rm SRSH} = \alpha E_x^{\rm HF,SR} + (1-\alpha) E_x^{\rm DFA,SR}
+ (\alpha+\beta) E_x^{\rm HF,LR} + (1-\alpha-\beta) E_x^{\rm DFA,LR}
+ E_c^{\rm DFA} . \label{eq:srsh-energy} $$

The screened form fixes $\alpha + \beta = 1/\varepsilon_{\rm LR}$. ferric's
DFA is PBE, with the short-range part of PBE exchange in the
Henderson–Janesko–Scuseria model (libxc `GGA_X_HJS_PBE`, the ωPBE of
LRC-ωPBEh) and full PBE correlation.

In libxc's CAM convention the exact-exchange operator is
$a/r + b\,\operatorname{erfc}(\omega r)/r$, so $c_{\rm lr} = a$ and
$c_{\rm sr} = a + b$. Matching short and long range gives

$$ a = \alpha + \beta, \qquad b = -\beta . \label{eq:srsh-libxc} $$

Write the semilocal exchange of equation @eq:srsh-energy with
$E_x^{\rm DFA,LR} = E_x^{\rm PBE} - E_x^{\rm DFA,SR}$:

$$ (1-\alpha) E_x^{\rm SR} + (1-\alpha-\beta)(E_x^{\rm PBE} - E_x^{\rm SR})
= (1-\alpha-\beta) E_x^{\rm PBE} + \beta E_x^{\rm SR} = (1 - a) E_x^{\rm PBE} - b\,E_x^{\rm SR} . $$

The right-hand side is the semilocal part of libxc `HYB_GGA_XC_CAM_PBEH` at
external parameters $(a, b, \omega)$. ferric therefore resolves an SRSH name
to that functional with `_alpha` $= \alpha+\beta$, `_beta` $= -\beta$,
`_omega` $= \omega$, then reads libxc's CAM coefficients back and refuses
the definition unless they equal $(\alpha, \alpha+\beta, \omega)$
(`ferric-dft/src/srsh.rs::srsh_pbe_def`).

> **Verified: the libxc mapping and the semilocal complement**
>
> | | |
> |---|---|
> | Proof | `scripts/srsh_sympy.py`, claims S1, S2, S3, S4 |
> | Negative control | the runner sets `_beta` $= +\beta$ (S1 fails) or drops the $\beta$ term from the complement (S2 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-dft/src/srsh.rs::srsh_pbe_def` |
> | Code test | `cam_pbeh_is_the_srsh_complement` in `ferric-dft/src/srsh.rs` (libxc pointwise, three parameter sets) |
>
> <!-- verified: id=dft.srsh.def; script=scripts/srsh_sympy.py; claim=S1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-dft/src/srsh.rs::srsh_pbe_def; rust_test=ferric-dft/src/srsh.rs::cam_pbeh_is_the_srsh_complement; registry=tddft -->

Check the limits (claim S3). With $\beta = 0$ the exact-exchange fraction
is $\alpha$ at every range and the functional is the global hybrid
$\alpha E_x^{\rm HF} + (1-\alpha) E_x^{\rm PBE} + E_c^{\rm PBE}$: PBE0 at
$\alpha = 1/4$. With $\alpha + \beta = 1$ it is the long-range-corrected
LRC-ωPBEh with short-range fraction $\alpha$. With $\varepsilon \to \infty$,
$\alpha + \beta \to 0$ and only short-range exact exchange remains, the
HSE-type screened hybrid.

Other libxc CAM functionals are not offered with changed coefficients.
`HYB_GGA_XC_LRC_WPBEH` with non-default `_alpha` and `_beta` reports the
requested CAM coefficients but evaluates a different semilocal part
(`lrc_wpbeh_ext_params_are_not_the_srsh_form` in `ferric-dft/src/srsh.rs`
pins this). A coefficient override that reaches only the exact exchange
would be a silent model change.

## Where the parameters go {#srsh-paths}

The name is the only carrier. Every consumer resolves the functional from
the name through `ferric-dft/src/libxc.rs::xc_def_from_name_nspin`, so it
receives one definition with the three numbers:

| Path | What it reads |
|---|---|
| SCF exact exchange | $c_{\rm sr}, c_{\rm lr}, \omega$ from `XcDef::cam` (`ferric-dft/src/libxc.rs::k_mix_from_xc_def`) |
| SCF semilocal exchange-correlation | the libxc handle with its external parameters, replayed on every per-thread clone |
| TDA/TDDFT exchange | the same CAM coefficients, through `ferric-dft/src/lr_kernel.rs::resolve_response_xc` (section @sec:rsh-split) |
| f_xc kernel | the spin-polarized libxc handle of the same name |
| PCM | the solvated reference SCF and the PCM response term of section @sec:pcm-kernel, both unchanged; the dielectric that screens the functional is the user's $\varepsilon_{\rm LR}$, independent of the PCM $\varepsilon$ and $\varepsilon_\infty$ |

An `xc_omega` override (ω tuning) replaces $\omega$ only. It starts from the
external parameters already applied, so $\alpha$ and $\beta$ survive
(`ferric-dft/src/libxc.rs::xc_def_from_name_nspin_omega`; claim S4 and
`omega_override_keeps_alpha_and_beta`).

The anchor is PySCF with the functional assembled from its parts,
`RSH(a; b; ω) + (1-a) GGA_X_PBE - b GGA_X_HJS_PBE, GGA_C_PBE`, so the
reference does not use libxc's `CAM_PBEH` external-parameter code
(`check_vacuum`, `check_case` and `check_beta_shift` in
`crates/ferric-tddft/tests/validation_tddft_pcm.rs`). `check_beta_shift`
tests each path separately: ferric with $\beta + 0.05$ must reproduce PySCF's
shifted roots, and an SCF converged at $\beta + 0.05$ with the response at
$\beta$ (or the reverse) must miss both references. Measured
(formaldehyde, 4-formylphenolate, NH2 / 6-31G, gas and nonequilibrium PCM):
the shift moves the roots by 0.009 to 0.055 eV, and either mismatch misses
by 0.23 to 0.27 eV.

Source mutations (applied and reverted, 2026-11-28), each failing
`formaldehyde_srsh_vacuum`:

| Mutation | Effect |
|---|---|
| `XcDef::cam` at libxc's stock `CAM_PBEH` coefficients (SCF and response exact exchange) | SCF energy off by 5.8 Ha |
| the libxc handle at stock parameters, CAM coefficients kept (SCF and kernel semilocal part) | SCF energy off by 5.7 Ha |
| `resolve_response_xc` resolves the stock functional (response only) | SCF unchanged (6.3e-10 Ha), roots off by 1.3 eV |

## Validation matrix {#srsh-validation}

The 6-31G anchor above fixes one parameter point. The matrix
(`srsh_matrix_*` in `crates/ferric-tddft/tests/validation_tddft_pcm.rs`,
references from `scripts/validation/gen_tddft_srsh_refs.py`, pre-registered
2026-11-29) widens it in basis, charge and spin, element and size, and over
the parameter box, at the same bars (2e-5 eV per root, 1e-6 Ha, oscillator
strengths 1e-4 + 1e-3 f on isolated roots). Each point runs the SCF energy,
TDA and Casida singlets, RKS triplets and UKS roots, in vacuum and in IEF-PCM
(water; nonequilibrium and equilibrium) on PySCF's injected cavity.

| Points | α | α + β | ω |
|---|---|---|---|
| A (anchor) | 0.35 | 1/37.5 | 0.192 |
| C1 to C8 (corners) | 0, 0.5 | 1, 1/78.4 | 0.1, 0.4 |
| E1, E2, E3 | 0.2, 0.35, 0.2 | 0.5, 0.5, 1/37.5 | 0.2, 0.1, 0.4 |
| B0 (global-hybrid limit) | 0.35 | 0.35 | 0.2 |
| S0 (no long-range exchange) | 0.25 | 0 | 0.11 |
| P (production-like) | 0.35 | 1/37.22 | 0.18 |

| Molecule | Basis | Points | Worst root (eV) |
|---|---|---|---|
| formaldehyde | aug-cc-pVDZ | A, C1-C8, E1-E3, B0, S0 | 8.4e-6 (C2) |
| methaniminium (cation) | aug-cc-pVDZ | A, C2, C7 | 2.2e-7 |
| O2 (UKS triplet) | aug-cc-pVDZ | A, C1, C8 | 5.9e-8 |
| thiophene | def2-TZVP | A, C4, C5 | 4.8e-7 |
| chlorobenzene | def2-SVPD | A, C3, C6 | 4.8e-7 |
| thiophene•+ (UKS doublet) | def2-SVPD | A, E1 | 3.9e-7 |
| CH3Br | def2-TZVP | A, E3 | 5.4e-8 (PySCF 2.13, libxc 7.0.0; see below) |
| trans-azobenzene | def2-SVPD | A | 7.2e-8 |
| 4-amino-4'-nitroazobenzene | def2-SVPD | P | 2.5e-7 |

The small molecules use the dense reference (PySCF `get_ab` with ferric's
RI over cc-pvdz-ri). The azo dyes use PySCF's own Davidson
(`TDSCFWithSolvent`) on the density-fitted reference with
def2-universal-jkfit as the response aux on both sides; that route is checked
against ferric on formaldehyde/def2-SVPD first (2.3e-7 eV). The chromophores
run a reduced path set for cost: singlet TDA and Casida in vacuum and
nonequilibrium PCM, equilibrium TDA, triplet TDA. The certificate grades
`SRSH-PBE(...)` Proven (narrow) inside α ∈ [0, 0.5], α + β ∈ [0, 1],
ω ∈ [0.1, 0.4] (`SRSH_VALIDATED_ALPHA`, `SRSH_VALIDATED_OMEGA` in
`ferric-tddft/src/certificate.rs`) and Smoke outside.

Two findings. **libxc version.** `GGA_X_HJS_PBE` switches to a small-s
expansion below a reduced-gradient threshold, and the threshold moved between
libxc 7.0 (s ≈ 4.8e-3, ferric's pinned build) and 7.1 (s ≈ 6.9e-3, PySCF
2.15's): in the band between them f_xc differs by up to 1e-4 relative. A
CH3Br/def2-TZVP reference generated with PySCF 2.15 (libxc 7.1.2) therefore
missed ferric by 1.5e-4 eV on one triplet root against the 2e-5 bar. The
reference is now generated with PySCF 2.13 (libxc 7.0.0, the release ferric
pins) and agrees to 3.0e-8 and 5.4e-8 eV at the two points; the other
references were not affected. The bar is not loosened: each reference
records its libxc version and the test names the mismatch when it fails.
Anyone comparing SRSH-PBE across codes at the 1e-5 eV level must match the
libxc release, and bumping ferric's libxc pin needs the CH3Br reference (and
the HSE06 SCF references) regenerated together. **HJS-PBE is not the α + β = 0 limit.** libxc's
`HYB_GGA_XC_HJS_PBE` has the SRSH coefficients at α = 0.25, β = −0.25, but
builds its full-range semilocal exchange from HJS at ω = 0 instead of PBE;
the two differ by 3.4e-5 Ha on formaldehyde/6-31G
(`hjs_pbe_is_not_the_alpha_plus_beta_zero_limit` pins it). Point S0 anchors
that edge to PySCF instead. The ε = 1 limits do equal LRC-ωPBEh and LRC-ωPBE
by name, and β = 0 equals PBE0, to zero difference in roots
(`tests/srsh_limits.rs`).

### Limits

- PBE form only. Another base functional needs its own verified
  complement.
- Validated envelope: the bases, charge and spin states and the parameter
  box of [the matrix](#srsh-validation). Larger ω, α > 0.5, ECP elements
  (no case beyond Br), and the full Casida/triplet path set on the
  chromophores have no reference.
- The dielectric in the name is a number the user chooses. ferric does not
  derive it from the PCM settings and does not tune $\omega$ in solvent on
  its own; `tune_omega` tunes the IP condition only.
- `ScfResult` does not record its functional. A Rust caller who converges
  the SCF with one SRSH name and runs `run_tddft` with another gets a
  mismatched response; the Python `run_tddft` sets both from one
  `functional=`.
