# The stress tensor {#stress}

<!-- status: edit; registry: pbc-ewald-pairft-stress, pbc-stress, pbc-stress-xc-ecp-rsgdf -->

The force asks how the energy changes when one atom moves. The stress asks
how it changes when the whole cell is deformed: the lattice vectors and the
atoms are strained together, with fractional coordinates and Miller indices
fixed. It is the quantity a lattice optimizer would follow, and its trace
gives the pressure. ferric computes it analytically. The CLI uses it to relax
the lattice (section @sec:stress-lattice-relaxation); Python returns it and the
optimizer around it is the caller's.

A strain touches every term of the periodic energy in one of three ways:
through the volume $\Omega$, through $G^2$ in a reciprocal kernel, or through
a real-space distance or pair separation. Section @sec:stress-strain-moves derives how those
three quantities move; @sec:stress-ewald-energy-madelung-constant applies it to the Ewald energy and the
Madelung constant, @sec:stress-pair-transform-under-strain to the pair transform, and @sec:stress-assembling-electronic-stress assembles the
electronic stress. The overlap-coupled terms reuse the force machinery of
section @sec:forces.

| Symbol | Meaning | Code name |
|---|---|---|
| $\varepsilon_{ab}$ | homogeneous strain, $\mathbf r \to (1 + \varepsilon)\mathbf r$ | |
| $\sigma_{ab} = \Omega^{-1}dE/d\varepsilon_{ab}$ | stress, Hartree/Bohr$^3$, not symmetrized | `stress()` |
| $p = -\operatorname{tr}\sigma/3$ | pressure | |
| $k(G^2) = e^{-G^2/4\eta^2}/G^2$ | Ewald LR kernel | `k` |

| Entry point | Location |
|---|---|
| Ewald strain | `ferric-pbc/src/ewald.rs::{ewald_nuclear_strain,madelung_strain}` |
| Pair-transform strain | `ferric-pbc/src/pair_ft.rs::pair_ft_strain_chunked` |
| Gamma assembly | `ferric-pbc/src/stress.rs::gamma_rhf_stress` and siblings |
| $k$-point assembly | `ferric-pbc/src/kstress.rs::kpoint_rhf_stress` and siblings |
| Python | `with_stress=True` on the SCF entry points |
| CLI | `[cell] stress = true`, at the Gamma point or with `kmesh` |
| Lattice relaxation | `[optimize] cell`, `ferric-pbc/src/cellopt.rs::CellCoords` |

## What a strain moves {#stress-strain-moves}

Strain every lattice row and every atom, $\mathbf r \to (1 + \varepsilon)\mathbf r$.
Three consequences follow to first order in $\varepsilon$.

**The volume.** $\Omega \to \Omega\det(1 + \varepsilon)$, and
$\det(1 + \varepsilon) = 1 + \operatorname{tr}\varepsilon + O(\varepsilon^2)$, so

$$ \frac{d\Omega}{d\varepsilon_{ab}} = \Omega\,\delta_{ab} . $$

**The reciprocal vectors.** $\mathbf a_i\cdot\mathbf b_j = 2\pi\delta_{ij}$
must survive the strain, so $\mathbf G \to (1 + \varepsilon)^{-\mathsf T}\mathbf G \approx (1 - \varepsilon^{\mathsf T})\mathbf G$
at a fixed Miller index. Then $G_c \to G_c - \varepsilon_{dc}G_d$, and

$$ \frac{dG^2}{d\varepsilon_{ab}} = -2G_aG_b . $$

**A distance.** A separation vector strains like a position,
$d_c \to d_c + \varepsilon_{cd}d_d$, so $|\mathbf d|^2$ gains
$2d_c\varepsilon_{cd}d_d$ and

$$ \frac{d|\mathbf d|}{d\varepsilon_{ab}} = \frac{d_ad_b}{|\mathbf d|} . $$

**What does not move.** A phase $\mathbf G\cdot\mathbf X$ becomes
$\mathbf G^{\mathsf T}(1 + \varepsilon)^{-1}(1 + \varepsilon)\mathbf X = \mathbf G\cdot\mathbf X$.
So the structure factor $S(\mathbf G) = \sum_AZ_Ae^{-i\mathbf G\cdot\mathbf R_A}$
and every phase in a pair transform are strain-invariant.

With these, any reciprocal-space energy
$E = \Omega^{-1}\sum_{\mathbf G}v(G^2)\Phi(\mathbf G)$ differentiates by the
product rule:

$$
\frac{dE}{d\varepsilon_{ab}} = -\delta_{ab}E
 + \frac{1}{\Omega}\sum_{\mathbf G}\Big[v'(G^2)\,(-2G_aG_b)\,\Phi + v\,\frac{d\Phi}{d\varepsilon_{ab}}\Big] .
$$

The first term is the $1/\Omega$; it puts $-E$ on the diagonal. Every
periodic stress term below has this shape.

## The Ewald energy and the Madelung constant {#stress-ewald-energy-madelung-constant}

Apply the three rules to the four Ewald parts of section @sec:ewald.

**Short range.** $E_\text{SR} = \tfrac12\sum'Z_iZ_jf(d)$ with
$f(d) = \operatorname{erfc}(\eta d)/d$. The chain rule and the distance
rule give

$$ \frac{dE_\text{SR}}{d\varepsilon_{ab}} = \tfrac12\sum{}'Z_iZ_jf'(d)\frac{d_ad_b}{d},\qquad
f'(d) = -\frac{\operatorname{erfc}(\eta d)}{d^2} - \frac{2\eta}{\sqrt\pi}\frac{e^{-\eta^2d^2}}{d} . $$

It has the virial form: a pair force $f'$ times the outer product of the
separation.

**Long range.** $E_\text{LR} = (2\pi/\Omega)\sum_{\mathbf G\neq0}|S(\mathbf G)|^2k(G^2)$.
$S$ does not move, so only the volume and the kernel do. The derivative of
$k(x) = e^{-x/4\eta^2}/x$ with respect to $x = G^2$ is

$$ k'(G^2) = -k\Big(\frac{1}{4\eta^2} + \frac{1}{G^2}\Big), $$

and the product rule gives

$$ \frac{dE_\text{LR}}{d\varepsilon_{ab}} = -\delta_{ab}E_\text{LR}
 + \frac{2\pi}{\Omega}\sum_{\mathbf G\neq0}|S(\mathbf G)|^2\,k'(G^2)\,(-2G_aG_b) . $$

**Background and self.** $E_\text{bg} = -\pi Q^2/(2\Omega\eta^2)$ depends on
the cell only through $1/\Omega$, so its derivative is
$-\delta_{ab}E_\text{bg}$. $E_\text{self} = -(\eta/\sqrt\pi)\sum Z^2$ does
not depend on the cell, so its derivative is zero.

**Check: η-independence.** $E_{nn}$ does not depend on $\eta$ at any strain,
so neither does its strain derivative. The individual parts do. The code
test evaluates the total at $\eta = 1$ and $2.3$ and requires agreement to
$10^{-10}$.

**The Madelung constant.** $v_M = -2E$ of one unit charge in its neutralizing
background (section @sec:ewald), so $dv_M/d\varepsilon = -2$ times the strain of
that one-charge Ewald sum (`madelung_strain`). There is an independent check.
$v_M$ has units of inverse length and depends on nothing but the lattice, so
it is homogeneous of degree $-1$: scaling every length by $\lambda$ gives
$v_M/\lambda$. An isotropic strain $\varepsilon = t\,\mathbb 1$ is that
scaling with $\lambda = 1 + t$, and
$\frac{d}{dt}\big[v_M/(1 + t)\big]_{t=0} = -v_M$ is the trace:

$$ \operatorname{tr}\frac{dv_M}{d\varepsilon} = -v_M . $$

**What `exxdiv` does to the pressure.** With `exxdiv = ewald` the energy has
the Madelung term $-\tfrac\alpha2v_M\sum_\sigma\operatorname{tr}(D_\sigma SD_\sigma S)$.
The densities are the same as with `none` (section @sec:exchange-divergence), and the part of its
strain derivative that goes through $S$ cancels against the shift inside $W$
exactly as in the force (section @sec:forces-madelung-term-cancels). What remains is the derivative of
$v_M$ at $\operatorname{tr}(D_\sigma SD_\sigma S) = N_\sigma$:

$$ \sigma^\text{ewald} - \sigma^\text{none} = -\frac{\alpha N}{2\Omega}\frac{dv_M}{d\varepsilon},\qquad
p^\text{ewald} - p^\text{none} = -\frac{\alpha N v_M}{6\Omega}, $$

the second from the Euler identity. The test
`h2_rhf_ewald_minus_none_is_the_madelung_strain` checks the stress
difference against the Madelung strain term to $10^{-9}$.

> **Verified equation {#eq:pbc-stress-ewald}** · the Ewald strain
>
> The SR virial, the LR term $-\delta_{ab}E_\text{LR}$ plus the $G^2$
> derivative of the kernel, and $-\delta_{ab}E_\text{bg}$ equal central
> finite differences of a pure-Python Ewald at frozen index sets.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ewald_pairft_stress_sympy.py`, claim `ewald-strain` |
> | Negative control | the runner's mutation: the $1/G^2$ term dropped from $k'$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/ewald.rs::ewald_nuclear_strain` |
> | Code test | `ewald_strain_matches_fd_is_omega_independent_and_madelung_is_homogeneous` in `crates/ferric-pbc/tests/pbc_stress.rs` |
>
> <!-- verified: id=pbc.stress.ewald; script=scripts/pbc_ewald_pairft_stress_sympy.py; claim=ewald-strain; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/ewald.rs::ewald_nuclear_strain; rust_test=ferric-pbc/tests/pbc_stress.rs::ewald_strain_matches_fd_is_omega_independent_and_madelung_is_homogeneous; registry=pbc-ewald-pairft-stress -->

> **Verified equation {#eq:pbc-stress-madelung}** · the Madelung constant is homogeneous
>
> $v_M$ is homogeneous of degree $-1$ in lengths, so
> $\operatorname{tr}\,dv_M/d\varepsilon = -v_M$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ewald_pairft_stress_sympy.py`, claim `madelung-euler` |
> | Negative control | none in the script |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/ewald.rs::madelung_strain` |
> | Code test | `h2_rhf_ewald_minus_none_is_the_madelung_strain` in `crates/ferric-pbc/tests/pbc_stress.rs` |
>
> <!-- verified: id=pbc.stress.madelung; script=scripts/pbc_ewald_pairft_stress_sympy.py; claim=madelung-euler; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/ewald.rs::madelung_strain; rust_test=ferric-pbc/tests/pbc_stress.rs::h2_rhf_ewald_minus_none_is_the_madelung_strain; registry=pbc-ewald-pairft-stress -->

The long-range strain is this part of
`ferric-pbc/src/ewald.rs::ewald_point_charges_strain`, inside the loop over
$\mathbf G$ and after it:

<!-- excerpt: ferric-pbc/src/ewald.rs::ewald_point_charges_strain -->
```rust
        let s2 = re * re + im * im;
        let k = (-g2 / (4.0 * omega * omega)).exp() / g2;
        e_lr.add(k * s2);
        let kp = -k * (1.0 / (4.0 * omega * omega) + 1.0 / g2);
        let f = s2 * kp * -2.0;
        for a in 0..3 {
            for b in 0..3 {
                lr_g[a][b].add(f * g[a] * g[b]);
            }
        }
    }
    let e_lr = tp_vol * e_lr.value();
    let mut lr = fold9(&lr_g);
    for (a, row) in lr.iter_mut().enumerate() {
        for v in row.iter_mut() {
            *v *= tp_vol;
        }
        row[a] -= e_lr;
    }
```

| Code | Equation |
|---|---|
| `s2` | $\lvert S(\mathbf G)\rvert^2$ |
| `k`, `kp` | $k(G^2)$, $k'(G^2)$ |
| `f * g[a] * g[b]` | $\lvert S\rvert^2k'(-2G_aG_b)$ |
| `tp_vol` | $2\pi/\Omega$ |
| `row[a] -= e_lr` | $-\delta_{ab}E_\text{LR}$ |

The energy and its strain are accumulated in the same pass, so the
$-\delta_{ab}E_\text{LR}$ term uses exactly the energy that was summed. Both
go through Neumaier sums, as the energy does.

## The pair transform under strain {#stress-pair-transform-under-strain}

For one primitive pair, the transform of section @sec:pair-ft is a product of three
factors: the Hermite polynomial $\prod_d\sum_tE_t(-iG_d)^t$, whose $E$
coefficients depend on the separation $\mathbf A - \mathbf B'$ (with
$\mathbf B'$ the image centre) and on the exponents; the Gaussian
$e^{-G^2/4p}$; and the phase $e^{-i\mathbf G\cdot\mathbf P_c}$. Differentiate
each:

- The phase is invariant (@sec:stress-strain-moves).
- The Gaussian: $\frac{d}{d\varepsilon_{ab}}e^{-G^2/4p} = -\frac{1}{4p}(-2G_aG_b)e^{-G^2/4p}$,
  which gives $\frac{G_aG_b}{2p}P$.
- The polynomial through $\mathbf G$: $dG_c/d\varepsilon_{ab} = -\delta_{cb}G_a$,
  so it gives $-G_aP^g_b$, with $P^g_b$ the $G_b$-derivative of the
  polynomial factor times the Gaussian, the phase and the prefactor.
- The separation: $d(\mathbf A - \mathbf B')_c/d\varepsilon_{ab} = \delta_{ca}(\mathbf A - \mathbf B')_b$.
  The bra-centre derivative $Q_a = \partial P/\partial A_a$ contains the
  separation derivative and the motion of $\mathbf P_c = (\alpha\mathbf A + \beta\mathbf B')/p$
  in the phase, $-iG_a(\alpha/p)P$. The phase does not move under strain, so
  that piece is removed: $Q_a + iG_a(\alpha/p)P$.

Together:

$$
\frac{dP}{d\varepsilon_{ab}} = \Big[Q_a + iG_a\frac{\alpha}{p}P\Big](\mathbf A - \mathbf B')_b
 + \frac{G_aG_b}{2p}P - G_aP^g_b .
$$

> **Verified equation {#eq:pbc-stress-pairft}** · the strain derivative of a pair transform
>
> $dP/d\varepsilon_{ab} = [Q_a + iG_a(\alpha/p)P](\mathbf A - \mathbf B')_b
> + G_aG_bP/(2p) - G_aP^g_b$ equals the direct derivative of the strained
> closed form for s|s and p$_x$|s at exact rational points.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ewald_pairft_stress_sympy.py`, claim `pairft-strain` |
> | Negative control | none in the script; the code test compares against finite differences at fixed Miller index |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/pair_ft.rs::pair_ft_strain_chunked` |
> | Code test | `pair_ft_strain_matches_fd_at_fixed_miller_index` in `crates/ferric-pbc/tests/pbc_stress.rs` |
>
> <!-- verified: id=pbc.stress.pairft; script=scripts/pbc_ewald_pairft_stress_sympy.py; claim=pairft-strain; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/pair_ft.rs::pair_ft_strain_chunked; rust_test=ferric-pbc/tests/pbc_stress.rs::pair_ft_strain_matches_fd_at_fixed_miller_index; registry=pbc-ewald-pairft-stress -->

## Assembling the electronic stress {#stress-assembling-electronic-stress}

| Step | Term | Function |
|---|---|---|
| 1 | Ewald nuclear strain | `ferric-pbc/src/ewald.rs::ewald_nuclear_strain` |
| 2 | each reciprocal energy: $-\delta_{ab}E + \Omega^{-1}\sum_{\mathbf G}[v'(-2G_aG_b)\Phi + v\,d\Phi]$, with $d\Phi$ from the pair-transform strain | `ferric-pbc/src/pair_ft.rs::pair_ft_strain_chunked` |
| 3 | overlap-coupled terms: the force's matrix $M$ contracted with per-image pair vectors | `ferric-pbc/src/stress.rs::gamma_rhf_stress` |
| 4 | Madelung: $-\tfrac\alpha2\sum_\sigma\operatorname{tr}(D_\sigma SD_\sigma S)\,dv_M/d\varepsilon$ | `ferric-pbc/src/ewald.rs::madelung_strain` |
| 5 | XC, ECP and RS-GDF terms | `ferric-pbc/src/stress.rs::xc_stress`, `ferric-pbc/src/stress.rs::ecp_strain_term`; XC in section @sec:periodic-xc-strain, ECP in section @sec:nuclear-attraction-ecp-derivatives, RS-GDF in section @sec:stress-rsgdf |

Step 3 is the force's $M$ (Pulay, the $c_0Z_\text{tot}$ term and the Madelung
$S$ term) with a different derivative of $S$: an overlap element between a
function at $\mathbf A$ and an image at $\mathbf B + \mathbf L$ depends on the
separation $\mathbf A - \mathbf B - \mathbf L$, which strains by the
distance rule. The $\mathbf G = 0$ energy $c_0Z_\text{tot}\operatorname{tr}(DS)$
also depends on the volume through $c_0 = \pi/(\eta^2\Omega)$; at
$\operatorname{tr}(DS) = N$ that adds $-\delta_{ab}c_0Z_\text{tot}N$ (its $S$
part is in $M$).

**Frozen index sets.** Every truncated sum (real-space images, $\mathbf G$
spheres, screened triplets) is frozen as integer indices at the reference
cell (`Cell::strained`). Re-selecting the sphere at the strained cell would
add or drop vectors at the cutoff, a step change in the energy that no
derivative describes. With the sets frozen, the stress is the exact
derivative of the energy that was computed. The same reasoning makes the
finite-difference anchors clean: they strain a frozen cell.

**Steps 2 and 3 at fixed density.** Write each reciprocal energy as
$E = \Omega^{-1}\sum_{\mathbf G}v(G^2)\Phi(\mathbf G)$, with $\Phi$ a
bilinear form in the pair transforms: $\tfrac12|\rho|^2$ for Coulomb,
$-\tfrac\alpha2\sum_\sigma\sum D^\sigma D^\sigma\operatorname{Re}[P^*P]$ for
exchange, and $-\operatorname{Re}[\rho^*S(\mathbf G)]$ for the long-range
nuclear attraction. Three things move: $\Omega^{-1}$ gives $-\delta_{ab}E$;
$G^2$ moves by $-2G_aG_b$; and $\Phi$ moves through $dP/d\varepsilon$
(@eq:pbc-stress-pairft), while the structure factor $S(\mathbf G)$ does not,
because its phases are strain-invariant. So

$$ \frac{dE}{d\varepsilon_{ab}} = -\delta_{ab}E + \frac1\Omega\sum_{\mathbf G}\Big[v'(G^2)(-2G_aG_b)\Phi + v\,\frac{d\Phi}{d\varepsilon_{ab}}\Big], \qquad v' = -\frac{v}{G^2}\ \text{(bare)},\quad v' = -v_\eta\Big(\frac1{G^2} + \frac1{4\eta^2}\Big)\ \text{(Ewald LR)} . \label{eq:pbc-stress-reciprocal} $$

The overlap-coupled energy
$c_0Z_\text{tot}\operatorname{tr}(DS) - \tfrac\alpha2v_M\sum_\sigma\operatorname{tr}(D_\sigma SD_\sigma S)$
gives $\sum M\,dS/d\varepsilon$ with the force's
$M = c_0Z_\text{tot}D - \alpha v_M\sum_\sigma D_\sigma SD_\sigma$ (its Pulay
part $-W$ comes from the orthonormality constraint, as for the force), plus
$-\delta_{ab}c_0Z_\text{tot}\operatorname{tr}(DS)$ from $c_0 \propto \Omega^{-1}$.
For s functions $dS/d\varepsilon$ is the $\mathbf G = 0$ case of
@eq:pbc-stress-pairft. The Madelung constant's own strain is step 4.

> **Verified equation {#eq:pbc-stress-fixed-density}** · the reciprocal and overlap stress at fixed density
>
> On a triclinic cell with two atoms, s Gaussians and unrelated spin
> densities $D_\alpha \neq D_\beta$, the Coulomb, exchange and long-range
> nuclear terms of @eq:pbc-stress-reciprocal, the overlap terms through
> $M$ and the $c_0$ volume term reproduce all nine components of a central
> strain difference of the fixed-density energy at frozen index sets
> (largest component 0.75 Ha, residual $7\times10^{-10}$ Ha). The
> short-range erfc attraction and the Madelung strain are outside the model.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_force_sympy.py`, claim `stress-fixed-density` |
> | Negative control | the runner's mutation drops the $c_0$ volume term |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/stress.rs::gamma_uhf_stress` |
> | Code test | `h2_rhf_stress_matches_fd_of_own_energy_all_nine_both_exxdiv` in `crates/ferric-pbc/tests/pbc_stress.rs` |
>
> <!-- verified: id=pbc.stress.fixed-density; script=scripts/pbc_force_sympy.py; claim=stress-fixed-density; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/stress.rs::gamma_uhf_stress; rust_test=ferric-pbc/tests/pbc_stress.rs::h2_rhf_stress_matches_fd_of_own_energy_all_nine_both_exxdiv; registry=pbc-stress -->

**Step 5.** Section @sec:periodic-xc-strain derives the XC strain, in which the
grid points and weights move with the atoms and the cell (@eq:pbc-xc-strain).
Section @sec:nuclear-attraction-ecp-derivatives derives the ECP strain
(@eq:pbc-ecp-strain). Section @sec:stress-rsgdf derives the strain of the fitted
two-electron energy.

## The fitted two-electron stress {#stress-rsgdf}

With `jk = "rsgdf"` the two-electron energy is a function of the fit tensors
$J2(q)$ and $J3(q, k')$ of section @sec:rsgdf. The stress needs two things: how
that energy responds to a change of the tensors, and how the tensors
respond to a strain. The first is the same for a force and a stress. The
second is worked out here term by term, for the unsplit build and the range
split of section @sec:rsgdf-options-equivalence. The XC and ECP parts of step 5 are in
sections @sec:periodic-xc-strain and @sec:nuclear-attraction-ecp-derivatives.

| Symbol | Code |
|---|---|
| $Z^{k'}_P$, $W_m(q)$ | the weights of `ferric-pbc/src/rsgdf/kpoint/kderiv.rs::kpoint_fit_strain`; $Y$, $W_m$ at Gamma |
| $v_\text{LR}$, $v_\text{SR}$ | `w_LR`, `w_SR` |
| $q^c$, $S_{ss}$ | the kept charges and the overlap of the smooth pieces; $q$ and 0 unsplit |

**Weights.** Write $k = k' - q$, $\rho_P = N_k^{-1}\sum_k\operatorname{tr}[J3_P(0, k)D(k)]$
and $f(s) = 1/s$ above `lindep`, 0 below. The energy per cell with a fraction
$\alpha$ of exchange is

$$ E = \sum_q\operatorname{tr}[f(J2)H]\,(q),\qquad
H_{PQ}(q) = \tfrac12\delta_{q0}\rho_P\rho_Q^* - \frac{\alpha}{2N_k^2}\sum_{k'\sigma}\operatorname{tr}\big[J3_PD_\sigma(k')J3_Q^{\mathsf H}D_\sigma(k)\big] . $$

Vary $J3$. $H$ contains it twice, and the two variations are complex conjugates of each
other, so with $T_Q = \sum_\sigma D_\sigma(k')J3_Q^{\mathsf H}D_\sigma(k)$ and
$c = f(J2)\rho$,

$$ dE = \operatorname{Re}\sum_{qk'P}\operatorname{tr}\big[Z^{k'}_P\,dJ3_P\big] + \operatorname{Re}\sum_q\operatorname{tr}\big[W_m\,dJ2\big],\qquad
Z^{k'}_P = -\frac{\alpha}{N_k^2}\sum_Qf^*_{PQ}T_Q + \delta_{q0}\frac{c_P^*}{N_k}D(k') . \label{eq:pbc-stress-fit-weights} $$

The metric weight is the complex form of the one in section @sec:forces:
$W_m = U\big(L\circ U^{\mathsf H}HU\big)U^{\mathsf H}$, with the divided differences $L$ of
$f$ at the eigenvalues of $J2(q)$, the kept–dropped ones included. At
$N_k = 1$ and real orbitals $Z$ is $Y$ of @eq:pbc-grad-rsgdf.

**What a strain moves.** Atoms, auxiliary centres and images move as
$\mathbf r\to(1+\varepsilon)\mathbf r$, and $\mathbf K = \mathbf G + q$ as
$\mathbf K\to\mathbf K - \varepsilon^{\mathsf T}\mathbf K$ at fixed integers and fixed
fractional $q$. Every phase $k'\cdot\mathbf L$, $q\cdot\mathbf T$ and
$\mathbf K\cdot\mathbf R$ is therefore unchanged, and so are $Z$ and $W_m$ at
fixed density. Four kinds of term remain.

*Real-space sums.* A triplet depends on the relative positions of $\mathbf A$,
$\mathbf B' = \mathbf R_B + \mathbf L$ and $\mathbf C' = \mathbf R_P + \mathbf T$. Taking the
origin at $\mathbf C'$ removes the third derivative:

$$ \frac{d}{d\varepsilon_{ab}}(\mu_0\nu_{\mathbf L}|P_{\mathbf T}) = \partial_{A,a}(A - C')_b + \partial_{B',a}(B' - C')_b,\qquad
\frac{d}{d\varepsilon_{ab}}(P_0|Q_{\mathbf T}) = \partial_{P,a}(C_P - C_Q - T)_b . $$

With a range split these run over the kept calls and the compact pieces only.

*The reciprocal kernel.* Each reciprocal term is
$\Omega^{-1}\sum_{\mathbf K}v(K^2)\Phi(\mathbf K)$. As in @eq:pbc-stress-reciprocal its strain is
$-\delta_{ab}$ times the term, plus $-2K_aK_bv'\Phi$, plus $v\,d\Phi$. The
long-range slope is the one there. For the moved blocks

$$ \frac{dv_\text{SR}}{dK^2} = -\frac{v_\text{SR}}{K^2} + \frac{v_\text{LR}}{4\eta^2} . \label{eq:pbc-stress-sr-slope} $$

The volume term covers every reciprocal sum, the
smooth-pair one included.

*The transforms.* The pair transform strains by @eq:pbc-stress-pairft. An auxiliary
function is $e^{-i\mathbf K\cdot\mathbf C}\,\mathcal Y(\mathbf K)e^{-K^2/4\alpha}$ with a
solid harmonic $\mathcal Y$; the phase is fixed and only the shape moves:

$$ \frac{dX}{d\varepsilon_{ab}} = \frac{K_aK_b}{2\alpha}X - K_a\,\frac{\partial\mathcal Y}{\partial K_b}\,e^{-K^2/4\alpha}e^{-i\mathbf K\cdot\mathbf C} . \label{eq:pbc-stress-aux-ft} $$

$X^c$, $X^s$ and $P^{ss}$ strain by the same formulas on their own primitives.

*The $\mathbf K = 0$ terms at $q = 0$.* The charges are fixed numbers and
$c_0\propto\Omega^{-1}$. From $J2 \mathrel{-}= c_0q^cq^{c\mathsf T}$ comes
$+\delta_{ab}c_0\,q^{c\mathsf T}W_mq^c$. No atom displacement
changes this term, so the forces cannot test it. From
$J3 \mathrel{-}= c_0(S - S_{ss})q^{c\mathsf T}$ come a volume term and an overlap
virial. With $M_{g0}(k) = -c_0\sum_Pq^c_PZ^k_P$ they are

$$ -\delta_{ab}\operatorname{Re}\sum_k\operatorname{tr}\big[M_{g0}(S - S_{ss})\big]
 + \operatorname{Re}\sum_k\operatorname{tr}\Big[M_{g0}\frac{d(S - S_{ss})}{d\varepsilon_{ab}}\Big] . \label{eq:pbc-stress-fit-g0} $$

The column rotation adds nothing new: $T$ does not depend on the
geometry, so the real-space virial is evaluated on the rotated shells with the
weight $T^{\mathsf T}ZT$ (section @sec:rsgdf-options-equivalence).

**Check the limit.** With $\lambda = 0$ no primitive is smooth,
$X^s = P^{ss} = S_{ss} = 0$ and $q^c = q$, and every formula becomes the unsplit
one. At $\lambda = 1$ the energies agree to the screening
precision, and so do the stresses.

> **Verified equation {#eq:pbc-stress-rsgdf}** · the strain and force of the fitted energy
>
> For random complex tensors on three $k$-points, two spins and one metric
> eigenvalue below the cut, @eq:pbc-stress-fit-weights reproduces the derivative of
> the fitted energy to $10^{-10}$ relative. On a triclinic crystal with contracted s
> shells and a $1\times1\times3$ mesh, the assembled strain equals the
> derivative of the fitted energy along a random strain, unsplit and split, to
> $10^{-10}$ Ha, and the force along a random displacement. The shape
> derivatives @eq:pbc-stress-aux-ft for $l = 0, 1, 2$ and the slope
> @eq:pbc-stress-sr-slope are symbolic.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsgdf_strain_sympy.py`, claims `strain-shapes`, `fit-derivative`, `fit-strain`, `fit-force` |
> | Negative control | the runner drops the kept–dropped divided differences, the $v_\text{SR}$ slope, the metric's $\mathbf K = 0$ volume term, the volume term of the smooth pairs, and $\mathbf L$ in the ket virial |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf/strain.rs::fit_strain`, `ferric-pbc/src/rsgdf/kpoint/kderiv.rs::kpoint_fit_strain` |
> | Code test | `h2_1x1x3_split_stress_matches_fd_of_own_k_energy_all_nine` in `crates/ferric-pbc/tests/pbc_kstress.rs`, `h2_rsgdf_rhf_stress_matches_fd_and_catches_fit_mutants` in `crates/ferric-pbc/tests/pbc_stress.rs` |
>
> <!-- verified: id=pbc.stress.rsgdf; script=scripts/pbc_rsgdf_strain_sympy.py; claim=fit-strain; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf/kpoint/kderiv.rs::kpoint_fit_strain; rust_test=ferric-pbc/tests/pbc_kstress.rs::h2_1x1x3_split_stress_matches_fd_of_own_k_energy_all_nine; registry=pbc-stress-xc-ecp-rsgdf -->

The slope of @eq:pbc-stress-sr-slope is one line of
`ferric-pbc/src/rsgdf/split/kstrain.rs::k_kernel_slopes`:

<!-- excerpt: ferric-pbc/src/rsgdf/split/kstrain.rs::k_kernel_slopes -->
```rust
    let d_lr = -w_lr * (1.0 / k2 + inv4w2);
// ...
        -w_sr / k2 + w_lr * inv4w2
```

The assembled derivative is proved with s functions. Higher angular momentum
enters through the one-centre shapes, which are symbolic here, and through the
pair-transform and integral derivatives of sections @sec:stress-pair-transform-under-strain and
@sec:rsgdf, which this proof does not repeat.

## Options {#stress-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `with_stress=` (Python) | `True`, `False` | `False` | Gamma point or mesh |
| `[cell] stress` (CLI) | `true`, `false` | `false` | prints the stress; Gamma point or `kmesh` |

## Numerical anchors {#stress-numerical-anchors}

| Quantity | Bar | Test |
|---|---|---|
| Ewald strain against finite differences; at $\eta = 1$ and $2.3$; Euler identity | $10^{-8}$; $10^{-10}$; $10^{-12}$ | `crates/ferric-pbc/tests/pbc_stress.rs` `ewald_strain_matches_fd_is_omega_independent_and_madelung_is_homogeneous` |
| H2 RHF stress, all nine components, both `exxdiv` | $10^{-7}$ Ha/Bohr$^3$ against finite differences of ferric's own energy | `h2_rhf_stress_matches_fd_of_own_energy_all_nine_both_exxdiv` |
| `ewald` minus `none` stress equals the Madelung strain term | $10^{-9}$ | `h2_rhf_ewald_minus_none_is_the_madelung_strain` |
| pressure against finite differences of an isotropic scaling (a consistency check, not independent of the nine-component anchor) | $10^{-9}$ | `h2_rhf_pressure_matches_isotropic_scaling` |
| one-point mesh stress against the Gamma stress | | `crates/ferric-pbc/tests/pbc_kstress.rs` `one_point_mesh_rhf_stress_is_the_gamma_stress` |
| each stress mutant (listed below) misses finite differences on at least one component | the FD anchor of the row above | `crates/ferric-pbc/tests/pbc_stress.rs` `h2_fd_anchor_catches_each_mutant` |

The mutants are the variants of `ferric-pbc/src/stress.rs::StressMutation`:

- with `exxdiv = none`: `NoPulay`, `FtNoCentres`, `GUnstrained`,
  `NoVolume`, `NoEwaldLr`, `NoEwaldBg`, `NoC0Volume`, `NoSrImages`;
- with `exxdiv = ewald`: `NoMadelung`, `MadelungS`.

The volume-only mutants are diagonal by construction.

The scripted proof of the Ewald strain (part S5 of
`scripts/pbc_ewald_pairft_stress_sympy.py`) agrees with central finite
differences of a pure-Python Ewald sum at frozen index sets to
$1.5\times10^{-10}$, and with the Euler identity to $10^{-12}$. The
$k$-point, open-shell, hybrid and meta-GGA stresses are tested in
`crates/ferric-pbc/tests/pbc_kstress.rs` and the `validation_*stress*.rs`
files of `crates/ferric-pbc/tests/`.

## Lattice relaxation {#stress-lattice-relaxation}

The stress is the gradient a lattice optimizer follows. This section derives
the variable-cell gradient the CLI optimizer uses (`[optimize] cell = "full"`
or `"isotropic"`), and says what is held fixed so that the energy the stress
differentiates is a smooth surface.

**Coordinates.** Take the initial lattice $A_0$ (rows $\mathbf a^0_i$) as the
reference and deform it by $F = 1 + e$ with $e$ symmetric. A symmetric strain
has six degrees of freedom and no rigid rotation, which the energy cannot see.
The lattice rows and the atoms are

$$ \mathbf a_i = F\mathbf a^0_i,\qquad \mathbf r_A = F\tilde{\mathbf r}_A , $$

so $\tilde{\mathbf r}$ is the reference-frame position and the fractional
coordinates are those of $\tilde{\mathbf r}$ in $A_0$. The optimizer vector is
$x = [\tilde{\mathbf r}, x_\text{cell}]$ with $x_\text{cell}$ the strain times
$L = \Omega_0^{1/3}$ (diagonal $Le_{aa}$, off-diagonal $\sqrt2\,Le_{ab}$, so the
Frobenius norm of $e$ is the Euclidean norm of the degrees of freedom). A cell
coordinate is then a length: a trust radius or a gradient threshold means the
same displacement or force for an atom and for the cell.

**Gradient.** At the current $F$ a change $dF$ acts as the strain
$\varepsilon = dF\,F^{-1}$ (the lattice $(1 + \varepsilon)F\mathbf a^0_i =
(F + dF)\mathbf a^0_i$, the atoms likewise at fixed $\tilde{\mathbf r}$: the
fractional coordinates stay fixed, which is what the stress differentiates). With
$dE/d\varepsilon_{ab} = \Omega\sigma_{ab}$,

$$ dE = \Omega\sum_{ab}\sigma_{ab}(dF\,F^{-1})_{ab}
 \quad\Rightarrow\quad \frac{dE}{dF} = \Omega\,\sigma F^{-\mathsf T}. $$

With an external pressure $P$ the quantity minimized is the enthalpy
$H = E + P\Omega$, $\Omega = \Omega_0\det F$, and $d\Omega/dF = \Omega F^{-\mathsf T}$:

$$ \frac{dH}{dF} = \Omega\,(\sigma + P\,\mathbb 1)F^{-\mathsf T},\qquad
   \frac{dH}{d\tilde{\mathbf r}} = F^{\mathsf T}\frac{dE}{d\mathbf r}. $$

The second is the chain rule of $\mathbf r = F\tilde{\mathbf r}$: the force is in
the deformed frame. $F^{-\mathsf T}$ and $F^{\mathsf T}$ are invertible, so the
full-cell stationary point is $\operatorname{sym}\sigma = -P\mathbb 1$ and $dE/d\mathbf r = 0$ whatever $F$ is;
they set the metric of the path, and the tests below show the optimizer's
gradient is the true gradient of $H$, not only that it vanishes in the right
place. A symmetric $e$ sends the matrix $G = dH/dF$ onto the degrees of
freedom as $G_{aa}$ and $G_{ab} + G_{ba}$ ($a<b$), then divides by $L$ (and by
$\sqrt2$ for the off-diagonals). The isotropic mode, $F = (1 + e)\mathbb 1$, has
one degree of freedom with the trace

$$ \frac{dH}{de} = \sum_a \frac{dH}{dF_{aa}} = \frac{\Omega\,\operatorname{tr}(\sigma + P\mathbb 1)}{1 + e}, $$

because $F^{-\mathsf T} = \mathbb 1/(1 + e)$. Its stationary point is only the
pressure, $\operatorname{tr}\sigma/3 = -P$: a fixed shape cannot relieve
deviatoric stress, so an isotropic relaxation does not establish
$\sigma = -P\mathbb 1$ (at 20 GPa, $\sigma = \operatorname{diag}(-19, -20, -21)$ GPa
is converged).

**One SCF per step.** The force and the stress both start from the same
retained SCF (the J/K object `KRetained`, or the Gamma `GradJk`), so a step runs
one SCF at the deformed cell (`Cell::new` with the new lattice) and asks it for
$E$, $dE/d\mathbf r$ and $\sigma$ together. The BFGS driver is the one atoms
use; the stress adds one more convergence test after the energy and gradient
tests have passed, below `stress_thresh` (GPa, default 0.1): the full mode tests
$\max|\operatorname{sym}\sigma + P\mathbb 1|$, the isotropic mode
$|\operatorname{tr}\sigma/3 + P|$ (each mode tests the residual it can drive
to zero).

**Smoothness.** The surface the stress differentiates is the energy at FROZEN
index sets (section @sec:stress-assembling-electronic-stress). A cell
optimization builds a new cell at every step, so it also needs the energy of one
fixed-numerical-model family. Everything the setup sizes from the cell is held
at the initial cell: the nuclear-attraction split $\omega$ (it was a function of
the cell volume), the RS-GDF $\omega$ (including `"auto"`, resolved once), the
basis and the aux basis (placed on the atoms), the XC grid settings, and the
$k$ mesh, which is defined in fractional coordinates and so follows the cell. What the
library selects by distance at each deformed cell is the image lists and
$\mathbf G$ spheres of the lattice sums, at precision targets of $10^{-8}$ to
$10^{-14}$, and the Ewald parameter of $E_{nn}$. Re-selecting a G vector at the
cutoff steps the energy by an amount of the order of that target
(section @sec:stress-assembling-electronic-stress), which is far below the
optimizer's energy test ($10^{-6}$ Hartree) and the finite-difference noise the
stress is checked against; `crates/ferric-cli/tests/periodic_cell_relax.rs`
`energy_along_a_strain_path_has_no_step` measures it along a strain path at the
step sizes the optimizer takes, and shows the analytic stress is the slope of
that same surface.

**What is checked.** The composite gradient is a few matrix products; its test
is that it is the gradient of the enthalpy it claims to be. In
`crates/ferric-pbc/tests/pbc_cellopt.rs` it equals central finite differences
of a smooth analytic pair-potential crystal with a known virial stress, on a
triclinic cell at strains of 15 %, with $P\ne0$, in both modes, and each of four
deliberate defects (the sign of $\sigma$, $F^{-\mathsf T}$ dropped, the pressure
term dropped, the atom gradient not mapped by $F^{\mathsf T}$) misses it by more
than $10^{-4}$. Through the CLI, `periodic_cell_relax.rs` repeats it with
ferric's own energies: finite differences of single-point `task = "energy"`
runs at deformed cells against the gradient the optimizer followed, then the
stationarity of a relaxed cell, and the same defects through the binary.

**Initial Hessian.** BFGS starts from an inverse Hessian. An atom coordinate
gets 1 (as the fixed-lattice optimizer). A cell coordinate $x = Le$ has the
curvature $d^2H/dx^2 = \Omega_0 C/L^2 = CL$ for an elastic constant $C$, so it
gets the Newton value $1/(CL)$ with an assumed $C = 100$ GPa, the order of the bulk
modulus of an ionic or covalent solid. With the identity a solid would start
two orders of magnitude too stiff and creep: measured on a He crystal at 20 GPa
(a soft case, $C$ of order 20 GPa), the identity left the stress residual at
0.2 GPa after 60 steps. A softer crystal still takes more steps while BFGS learns
it.

**Limits.** The initial cell Hessian assumes a stiffness (above), and a soft shear
mode can leave `stress_thresh` unmet for many steps after the gradient thresholds
are. In the small cells tried here, Gamma-point relaxations of molecular
crystals (H$_2$, LiH) found no minimum: one $k$ point of a small cell samples
only the band bottom, which lowered the energy at every volume. A large enough
supercell folds the primitive cell's $k$ points onto $\Gamma$, so this is a
statement about sampling, not about the Gamma point: check $k$-point (or
supercell) convergence of the relaxed cell. Atoms cannot be frozen while the cell moves. There is no Python
driver: `with_stress=True` is the stress.

## Limits {#stress-limits}

- The CLI Gamma-point stress runs the same library entries as Python
  `with_stress=True` and the same gates. The Gamma ROHF and ROKS stress on
  RS-GDF J/K has no native entry; it is the 1x1x1 $k$-point stress on the SCF's
  own fit for every functional (plain ROHF, LDA / GGA / global-hybrid ROKS, the
  range-separated and the SCAN / r2SCAN / TPSS ROKS), which rebuilds the fit
  from the SCF's aux basis and config, refuses an SCF whose J is not that fit
  and charges the fit to the budget. It refuses, by name and keeping the
  library's wording, the closed-shell M06-2X / r2SCAN0 stress (they are
  energies only; the SCAN0 / TPSSh stress runs on every spin and either J/K,
  and LC-TMLYP's closed shell on either J/K and open shell on the dense-AFT
  J/K), and any open-shell Gamma meta-GGA but SCAN / r2SCAN / TPSS, SCAN0 /
  TPSSh and LC-TMLYP (open-shell and closed-shell SCAN / r2SCAN / TPSS run on
  either J/K).
- VV10 is refused. Per-functional support is listed in the `stress` row of
  the `[cell]` table in `site/src/reference/input.md`.

## Sources {#stress-sources}

| Source | What it gives |
|---|---|
| `scripts/pbc_ewald_pairft_stress_sympy.py` | the proof (S5) |
| `scripts/pbc_rsgdf_strain_sympy.py` | the proof of the fitted two-electron stress |
| O. H. Nielsen and R. M. Martin, *Phys. Rev. B* **32**, 3780 (1985) | the stress theorem |
