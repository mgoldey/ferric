# The exchange divergence {#exchange-divergence}

<!-- status: ready; registry: pbc-hf, pbc-rsh -->

Dropping $\mathbf G = 0$ is exact for the Coulomb energy of a neutral cell:
the electronic and nuclear divergences cancel. Exchange has no such partner,
because each electron's exchange hole holds one unit of charge, so its
$\mathbf G = 0$ term has nothing to cancel against. In the infinite crystal
that term is integrable, but a finite sampling of it (one cell at $\Gamma$,
or a mesh) misses a finite piece that vanishes only as $1/L$ in the cell or
supercell size. The Madelung correction adds that piece back for a probe
charge in a uniform background, and the error then falls as $L^{-3}$.

Section @sec:exchange-divergence-exchange-diverges shows where the missing piece comes from, @sec:exchange-divergence-term-does derives what
the correction does to the energy and the orbitals, @sec:exchange-divergence-rsh and
@sec:exchange-divergence-rsh-derivatives treat range-separated exchange and its force and
strain, and @sec:exchange-divergence-options to @sec:exchange-divergence-sources
give the options, anchors and sources.

| Symbol | Meaning | Code name |
|---|---|---|
| $v_M$ | Madelung constant of the cell, or of the $\operatorname{diag}(N)$ supercell for a mesh | `madelung`, `KPointMesh::madelung` |
| `exxdiv` | `"ewald"` (correction on) or `"none"` | `ExxDiv::{Ewald,None}` |
| $\alpha$ | exact-exchange fraction, 1 for HF | `exact_exchange` |

| Entry point | Location |
|---|---|
| Rust | `ferric-pbc/src/kpts.rs::madelung`, `ferric-pbc/src/ewald.rs::madelung_constant` |
| K builders that carry the term | `ferric-pbc/src/rsgdf.rs::k_builder`, `ferric-pbc/src/kdense_aft.rs::build` |
| CLI | `[cell] exxdiv = "ewald"` (default) or `"none"` |
| Python | `exxdiv=` on every periodic SCF entry point |

## Why exchange diverges {#exchange-divergence-exchange-diverges}

**The dense integrals.** The simplest periodic electron repulsion puts all of
the Coulomb operator in reciprocal space, with the pair transforms of section
@sec:pair-ft and $\mathbf G = 0$ dropped:

$$
(\mu\nu|\lambda\sigma) = \frac{1}{\Omega}\sum_{\mathbf G\neq 0}\frac{4\pi}{G^2}
 \operatorname{Re}\big[P^*_{\mu\nu}(\mathbf G)P_{\lambda\sigma}(\mathbf G)\big].
$$

`crates/ferric-pbc/src/dense_aft.rs` stores this tensor. It
holds $8n_\text{ao}^4$ bytes and its $\mathbf G$ count grows as
$\Omega p_\text{max}^{3/2}$, so it is a correctness oracle for toy cells,
never a production builder. Its size is capped by `max_eri_gb` (default
512 MiB, `DEFAULT_DENSE_AFT_MAX_BYTES`, about $n_\text{ao} = 90$), and a
tensor over the cap is an error, not a warning.

**Coulomb.** $J$ contracts the pair $\lambda\sigma$ with the total density.
The $\mathbf G = 0$ component of $\sum_{\lambda\sigma}D_{\lambda\sigma}P_{\lambda\sigma}(0)$
is $\operatorname{tr}(DS)$, the number of electrons per cell. The nuclear
attraction of section @sec:nuclear-attraction drops the matching $\mathbf G = 0$ term of the
nuclei, and in a neutral cell the two are equal and opposite. Dropping both
is exact.

**Exchange.** $K_{\mu\nu} = \sum_{\lambda\sigma}(\mu\lambda|\nu\sigma)D_{\lambda\sigma}$
on the total density, and $F = h + J - \tfrac12K$. In orbitals, the exchange
energy contains $(ii|ii)$, the interaction of $|\phi_i|^2$ with itself. That
density holds one electron, so its $\mathbf G = 0$ component is 1, and no
other term of the energy has the opposite $\mathbf G = 0$ charge. Dropping
it is not exact.

**Why the missing piece is finite and shrinks as $1/L$.** In the infinite
crystal, the exchange pair densities of section @sec:kpoint-scf carry crystal momentum
$q$, and the kernel near the singularity is $4\pi/q^2$. Averaged over the
Brillouin zone this is finite, because in three dimensions

$$ \int_{|q| < q_0}\frac{4\pi}{q^2}\,d^3q = 16\pi^2q_0 . $$

A mesh of $N_k$ points samples the average at points and drops the one at
$q = 0$. The region it stands for has volume $V_\text{BZ}/N_k$, a radius
$q_0 \propto N_k^{-1/3}$, and so a contribution proportional to $q_0$. With
$L$ the edge of the supercell the mesh represents, $q_0 \propto 1/L$: the
error of `exxdiv = none` falls only as $1/L$. A Gamma calculation is the
$N_k = 1$ case, with $L$ the cell itself.

**The correction.** `exxdiv = ewald` treats each exchange hole as a point
probe charge in a uniform background and adds the Ewald energy that charge
has with its own images. This is PySCF's `exxdiv='ewald'`. It is one term in
the exchange builder,

$$ K \mathrel{+}= v_M\,SDS , $$

with $v_M$ the Madelung constant of section @sec:ewald. The point-charge part of
the missing piece is then restored; what remains depends on the shape of the
hole and falls as $L^{-3}$.

## What the term does {#exchange-divergence-term-does}

**The energy shift.** The energy is $\tfrac12\operatorname{tr}[(h + F)D]$, so
the $-\tfrac12K$ in $F$ contributes $-\tfrac14\operatorname{tr}(KD)$. Insert the
new term:

$$ \Delta E = -\tfrac14v_M\operatorname{tr}(SDSD) . $$

A closed-shell density is idempotent in the $S$ metric, $DSD = 2D$. Then
$\operatorname{tr}(SDSD) = 2\operatorname{tr}(SD) = 2N$, and

$$
\Delta E = -\tfrac14 v_M \operatorname{tr}(DSDS) = -\tfrac12 N v_M,
\qquad
\frac{\partial\Delta E}{\partial D} = -\tfrac12 v_M SDS .
$$

Read it per electron: $-v_M/2$ is the Ewald energy of one unit charge with
its images and background (the definition of $v_M$ in section @sec:ewald). Each
electron's exchange hole receives that energy once.

> **Verified equation {#eq:pbc-exxdiv-energy-shift}** · the closed-shell energy shift
>
> For an idempotent closed-shell density, $DSD = 2D$, so
> $\Delta E = -\tfrac14v_M\operatorname{tr}(DSDS) = -\tfrac12Nv_M$ and
> $\partial\Delta E/\partial D = -\tfrac12v_MSDS$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ewald_pairft_stress_sympy.py`, part S4, claim `exxdiv-shift` |
> | Negative control | the runner's mutation: $-\tfrac12$ in place of $-\tfrac14$ in $\Delta E$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf.rs::k_builder` |
> | Code test | `h2_rhf_ewald_minus_none_is_the_madelung_strain` in `crates/ferric-pbc/tests/pbc_stress.rs` |
>
> <!-- verified: id=pbc.exxdiv.energy-shift; script=scripts/pbc_ewald_pairft_stress_sympy.py; claim=exxdiv-shift; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf.rs::k_builder; rust_test=ferric-pbc/tests/pbc_stress.rs::h2_rhf_ewald_minus_none_is_the_madelung_strain; registry=pbc-hf -->

**The orbitals do not move.** Take $S$-orthonormal orbitals $C$ at any $k$,
$C^{\mathsf H}SC = 1$, with $D = 2C_oC_o^{\mathsf H}$. Then
$C^{\mathsf H}SC_o$ is the occupied block of the unit matrix, and the Fock
term $-\tfrac12v_MSDS$ in the MO basis is

$$ C^{\mathsf H}\big(-\tfrac12v_MSDS\big)C = -v_M\operatorname{diag}(1_\text{occ}, 0_\text{virt}) . $$

It is diagonal: every occupied level moves down by $v_M$, every virtual
level stays, and the eigenvectors do not change. The energy per cell moves
by $-v_MN_e/2$.

> **Verified equation {#eq:pbc-exxdiv-level-shift}** · the occupied levels move, the orbitals do not
>
> For S-orthonormal orbitals at any $k$,
> $C^{\mathsf H}(-\tfrac12v_MSDS)C = -v_M\operatorname{diag}(1_\text{occ}, 0_\text{virt})$,
> and the energy per cell moves by $-v_MN_e/2$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_kpoint_corr_sympy.py`, claim `madelung-shift` |
> | Negative control | the runner's mutation: the Madelung term divided by $N_k$ (fails `krhf-supercell`) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kpts.rs::madelung`, `ferric-pbc/src/kdense_aft.rs::build` |
> | Code test | `mutant_primitive_madelung_is_caught_and_leaves_exxdiv_none_exact` in `crates/ferric-pbc/tests/pbc_krhf.rs` |
>
> <!-- verified: id=pbc.exxdiv.level-shift; script=scripts/pbc_kpoint_corr_sympy.py; claim=madelung-shift; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kpts.rs::madelung; rust_test=ferric-pbc/tests/pbc_krhf.rs::mutant_primitive_madelung_is_caught_and_leaves_exxdiv_none_exact; registry=pbc-hf -->

**Open shells and Kohn–Sham.** The builder is linear in the density it is
given. Per spin it carries $v_MSD_\sigma S$ with coefficient 1, and the energy
term is $-\tfrac{\alpha v_M}{2}\sum_\sigma\operatorname{tr}(D_\sigma SD_\sigma S)$,
with $\alpha$ the exact-exchange fraction (1 for HF). The occupied levels of
each spin move by $-v_M$ (times $\alpha$ in Kohn–Sham), and the energy by
$-\alpha v_M(N_\alpha + N_\beta)/2$. The closed-shell shortcut on the total
density, $-\tfrac{\alpha v_M}{4}\operatorname{tr}(DSDS)$, equals it only for
$D_\alpha = D_\beta$; on an open shell it adds
$-\tfrac{\alpha v_M}{2}\operatorname{tr}(D_\alpha SD_\beta S)$. Section
@sec:forces shows where the difference shows up in the force. The RS-GDF
builders of section @sec:rsgdf use the same constant.

**Range-separated hybrids.** Only here in the chapter is
$\omega$ a range-separation parameter (chapter @sec:operators), not the
Ewald split. A CAM hybrid's exact-exchange kernel is

$$ v(\mathbf G) = \frac{4\pi}{G^2}\Big[c_\text{sr} + (c_\text{lr} - c_\text{sr})\,e^{-G^2/4\omega^2}\Big], $$

with $c_\text{sr}$ and $c_\text{lr}$ the exact-exchange fractions at short
and long range. The missing $\mathbf G = 0$ piece is linear in the kernel,
so the probe-charge constant is the same combination of the constants of its
two kernels. The bare $4\pi/G^2$ gives $v_M$. The erf kernel
$(4\pi/G^2)e^{-G^2/4\omega^2}$ gives the probe charge's own erf potential
with its images and background, sign reversed:

$$ v_M^\text{LR}(\omega) = \frac{2\omega}{\sqrt\pi} - \frac{4\pi}{\Omega}\sum_{\mathbf G\neq0}\frac{e^{-G^2/4\omega^2}}{G^2}, \qquad v_M^\text{RSH} = c_\text{sr}v_M + (c_\text{lr} - c_\text{sr})\,v_M^\text{LR}(\omega) . $$

The first term is the self value $\lim_{r\to0}\operatorname{erf}(\omega r)/r$.
Read against the Ewald sum of section @sec:ewald at $\eta = \omega$, the
remainder $v_M - v_M^\text{LR}(\omega)$ is the real-space erfc part,
$\pi/(\omega^2\Omega) - \sum_{\mathbf L\neq0}\operatorname{erfc}(\omega L)/L$,
which vanishes as $\omega \to \infty$; then $v_M^\text{RSH} \to c_\text{lr}v_M$, the
global-hybrid constant. On a mesh the lattice is the $\operatorname{diag}(N)$
supercell's (`ferric-pbc/src/rsh.rs::kpoint_madelung`; the constant is
`ferric-pbc/src/rsh.rs::madelung_lr`). Section @sec:exchange-divergence-rsh derives the kernel and
its derivatives.

> **Verified equation {#eq:pbc-exxdiv-rsh-madelung}** · the range-separated Madelung constant
>
> The reciprocal-space $v_M^\text{LR}(\omega)$ plus the real-space erfc
> constant equals $v_M$ on a triclinic cell at $\omega = 0.3, 0.8, 1.5$, to
> $10^{-11}$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_ewald_pairft_stress_sympy.py`, part S4, claim `rsh-madelung` |
> | Negative control | the runner's mutation: the real-space constant without its background $\pi/(\omega^2\Omega)$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsh.rs::madelung_lr` |
>
> <!-- verified: id=pbc.exxdiv.rsh-madelung; script=scripts/pbc_ewald_pairft_stress_sympy.py; claim=rsh-madelung; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsh.rs::madelung_lr; registry=pbc-ewald-pairft-stress -->

The consequences, each proven here or in section @sec:kpoint-scf:

| Consequence | Where |
|---|---|
| At fixed orbitals every occupied level moves by $-v_M$ (times $\alpha$ in Kohn–Sham), virtual levels and orbitals do not move; $\Delta E = -\alpha v_MN_e/2$ per cell | Verified equations @eq:pbc-exxdiv-energy-shift and @eq:pbc-exxdiv-level-shift |
| On a mesh, the constant is the supercell's and is added at every $k$ with no $1/N_k$ | Verified equation @eq:pbc-kscf-supercell |
| Per spin it is $v_MSD_\sigma S$ with coefficient 1; the total-density form is wrong for open shells | Verified equations @eq:pbc-kscf-uhf and @eq:pbc-grad-madelung |

**Why open shells start without the term.** Because the orbitals do not
move, `none` and `ewald` share their stationary densities. But the shift
changes which states are self-consistent under aufbau. A state with a hole
shallower than $v_M$ below the Fermi level can be self-consistent under
`ewald` only. The open-shell drivers therefore converge with `none` first and
continue with `ewald` (`EwaldStart::Staged`, the default), and report each
spin's gap against $v_M$. The $k$-point UHF module documentation records a
prototype measurement behind the default, on a triclinic four-hydrogen s+p
triplet, where a direct `ewald` start stopped above the staged energy on the
$1\times1\times1$ and $1\times1\times2$ meshes; no test pins that trap.

**The code.** In the RS-GDF exchange builder the term is the last step of
every build. These are the last lines of the method `build_untimed` of
`ferric-pbc/src/rsgdf.rs::RsGdfK`, with the shape check, the choice of route
and the return value removed:

<!-- excerpt: ferric-pbc/src/rsgdf.rs::RsGdfK::build_untimed -->
```rust
match factor {
    Some((xp, xm)) => exchange_aux_grouped_factor(&self.gdf.b, &xp, &xm, n, k)?,
    None => {
        self.gdf.check_exchange_scratch()?;
        exchange_aux_grouped(&self.gdf.b, d, n, k)?;
    }
}
if self.madelung != 0.0 {
    let sds = self.gdf.s.dot(d).dot(&self.gdf.s);
    k.scaled_add(self.madelung, &sds);
}
```

Both arms form the fitted $\sum_\kappa B_\kappa DB_\kappa^{\mathsf T}$ of section
@sec:rsgdf: `exchange_aux_grouped` from $D$, `exchange_aux_grouped_factor`
from a factor of it (section @sec:rsgdf). `madelung` is $v_M$ for `ewald`
and 0 for `none`, and the term is added from $D$ on both routes. The builder
does not override the trait's occupied-orbital path, which rebuilds
$D = CC^{\mathsf T}$ and calls this function, so the term is kept there
too; a test guards that (`k_builders_keep_madelung_on_the_occupied_path` in
`crates/ferric-pbc/tests/pbc_uhf.rs`).

## Range-separated exchange {#exchange-divergence-rsh}

This subsection derives the attenuated kernel, says how it changes the
$\mathbf K = 0$ treatment, and differentiates the result. Exchange energies are
per cell and per spin density; a range-separated $K$ carries its fractions
inside, so the SCF scales it by 1.

| Symbol | Code |
|---|---|
| $\omega$, $c_\text{sr}$, $c_\text{lr}$ | `RshParams` in `ferric-pbc/src/rsh.rs` |
| $f(K^2)$, $f'(K^2)$ | `kernel_factor`, `kernel_factor_slope` |
| $dv/dK^2$ | `kernel_slope` |
| $v_M^\text{LR}(\omega)$ and its strain | `ferric-pbc/src/rsh.rs::madelung_lr`, `ferric-pbc/src/rsh.rs::madelung_lr_strain` |

**The kernel.** The exchange operator is
$v(r) = c_\text{sr}\operatorname{erfc}(\omega r)/r + c_\text{lr}\operatorname{erf}(\omega r)/r$.
Write the erf part as an integral over Gaussians, transform each Gaussian, and
do the integral over the width:

$$
\frac{\operatorname{erf}(\omega r)}{r} = \frac{2}{\sqrt\pi}\int_0^\omega e^{-r^2t^2}dt
\;\longrightarrow\;
\frac{2}{\sqrt\pi}\int_0^\omega\Big(\frac{\pi}{t^2}\Big)^{3/2}e^{-K^2/4t^2}dt = \frac{4\pi}{K^2}e^{-K^2/4\omega^2} .
$$

The erfc part is the bare kernel minus this, so

$$ v(\mathbf K) = \frac{4\pi}{K^2}f(K^2),\qquad f(K^2) = c_\text{sr} + (c_\text{lr} - c_\text{sr})e^{-K^2/4\omega^2} . \label{eq:pbc-rsh-kernel} $$

The kernel multiplies the pair transforms, which do not change. Section
@sec:kpoint-scf's exchange matrix keeps its form with $4\pi/K^2 \to v(\mathbf K)$,
on a mesh with $\mathbf K = \mathbf G + k' - k$. $J$ keeps the bare kernel.

**What is dropped at $\mathbf K = 0$.** The two parts behave differently. The erf
part diverges as $4\pi/K^2$. The erfc part has the finite limit

$$ \lim_{K\to0}\frac{4\pi}{K^2}\big(1 - e^{-K^2/4\omega^2}\big) = \frac{\pi}{\omega^2} . $$

The code drops $\mathbf K = 0$ from both, also with `exxdiv = none`, as PySCF
does. So `none` leaves out a finite, computable number for a screened hybrid, and
HSE06 with `exxdiv = none` converges with the mesh as $1/N_k$, the volume that the
missing point stands for.

**What the constant puts back.** From the box above (@eq:pbc-exxdiv-rsh-madelung),
the short-range constant is

$$ v_M - v_M^\text{LR}(\omega) = \frac{\pi}{\omega^2\Omega} - \sum_{\mathbf L\neq0}\frac{\operatorname{erfc}(\omega L)}{L} . \label{eq:pbc-rsh-sr-constant} $$

The first term is the dropped point exactly: a hole of unit charge, kernel
$\pi/\omega^2$, one point of the $\mathbf K$ sum with weight $1/\Omega$. The second
removes the hole's screened interaction with its periodic images, which the
sum at the remaining $\mathbf K$ includes. It is exponentially small once the
supercell edge exceeds a few $1/\omega$. So for a screened hybrid the
probe-charge correction and "keep the $\mathbf K = 0$ term" agree on a dense mesh.
On a mesh $\Omega$ and $\mathbf L$ belong to the $\operatorname{diag}(N)$ supercell.

**The energy.** With $D_\sigma(k)$ the spin densities and
$v_M^\text{RSH} = c_\text{sr}v_M + (c_\text{lr} - c_\text{sr})v_M^\text{LR}(\omega)$,

$$
E_x = -\frac{1}{2\Omega N_k^2}\sum_\sigma\sum_{kk'}\sum_{\mathbf K\neq0}v(\mathbf K)
 \operatorname{tr}\big[P^{k'}(\mathbf K)D_\sigma(k')P^{k'}(\mathbf K)^{\mathsf H}D_\sigma(k)\big]
 - \frac{v_M^\text{RSH}}{2N_k}\sum_{\sigma k}\operatorname{tr}\big[D_\sigma SD_\sigma S\big] . \label{eq:pbc-rsh-energy}
$$

Three limits. With $c_\text{sr} = c_\text{lr} = c$, $f = c$ and
$v_M^\text{RSH} = cv_M$: a global hybrid. As $\omega\to\infty$ the kernel tends to
$c_\text{lr}4\pi/K^2$, and as $\omega\to0$ to $c_\text{sr}4\pi/K^2$. In the second
limit $v_M^\text{LR} \to -4\pi/\Omega\sum e^{-G^2/4\omega^2}/G^2 + 2\omega/\sqrt\pi \to 0$, so the
constant follows.

> **Verified equation {#eq:pbc-rsh-exchange}** · attenuated exchange on a mesh
>
> The Fourier transform of $c_\text{sr}\operatorname{erfc}(\omega r)/r + c_\text{lr}\operatorname{erf}(\omega r)/r$
> is @eq:pbc-rsh-kernel, with the limits above. On a triclinic s+p cell with two
> different spin densities, @eq:pbc-rsh-energy on a $1\times1\times3$ mesh is one third
> of the Gamma exchange energy of the supercell, for a short-range, a long-range and a
> mixed kernel, to $10^{-11}$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsh_sympy.py`, claims `rsh-kernel`, `rsh-probe`, `rsh-supercell` |
> | Negative control | the runner uses the primitive cell's constant on the mesh, and drops $\pi/(\omega^2\Omega)$ from @eq:pbc-rsh-sr-constant |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsh.rs::RshParams`, `ferric-pbc/src/kdense_aft.rs::KDenseAftEri` |
> | Code test | `rsh_k_mesh_is_the_supercell`, `rsh_krks_matches_pinned_pyscf` in `crates/ferric-pbc/tests/pbc_krsh.rs` |
>
> <!-- verified: id=pbc.rsh.exchange; script=scripts/pbc_rsh_sympy.py; claim=rsh-supercell; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsh.rs::RshParams; rust_test=ferric-pbc/tests/pbc_krsh.rs::rsh_k_mesh_is_the_supercell; registry=pbc-rsh -->

**On RS-GDF.** The builder does not fit $v$ as one kernel. It uses linearity,

$$ K = c_\text{sr}K[1/r] + (c_\text{lr} - c_\text{sr})K[\operatorname{erf}(\omega r)/r] + v_M^\text{RSH}SDS , $$

takes $K[1/r]$ from the fit of section @sec:rsgdf, and fits the erf kernel
separately (`ferric-pbc/src/rsgdf/kpoint/klr.rs::build_attenuated`). That second
fit is @eq:pbc-krsgdf-fit with $v \to (4\pi/K^2)e^{-K^2/4\omega^2}$. The Gaussian ends the sum at
$K = 2\omega\sqrt{\ln(1/\epsilon)}$, so there is no real-space part and no $c_0$
subtraction. Each fit is variational in its own kernel. Their combination is not when
$c_\text{lr} < c_\text{sr}$, because the second one enters with a minus sign.

## Derivatives of range-separated exchange {#exchange-divergence-rsh-derivatives}

**The force.** Neither $v(\mathbf K)$ nor $v_M^\text{RSH}$ depends on the atoms.
Differentiate @eq:pbc-rsh-energy at fixed $D_\sigma(k)$. With
$Y^{k'} = \sum_\sigma D_\sigma(k')P^{k'}(\mathbf K)^{\mathsf H}D_\sigma(k'-q)$ and
$q = k' - k$,

$$
\frac{\partial E_x}{\partial R_{A,x}} = -\frac{1}{\Omega N_k^2}\sum_{q}\sum_{\mathbf K\neq0}v(\mathbf K)\operatorname{Re}\sum_{k'}\operatorname{tr}\Big[\frac{\partial P^{k'}}{\partial R_{A,x}}Y^{k'}\Big]
 - \frac{v_M^\text{RSH}}{N_k}\sum_{\sigma k}\operatorname{Re}\operatorname{tr}\Big[\frac{\partial S}{\partial R_{A,x}}D_\sigma SD_\sigma\Big] . \label{eq:pbc-rsh-force}
$$

The factor 2 from the two $P$ slots cancels the $\tfrac12$, as for the bare
kernel. The derivative of $P^{k'}$ splits into bra and ket. The bra part is the
raised and lowered Gaussian. The ket part follows from moving both centres
together, $\partial_BP = -iK_xP - \partial_AP$, which holds at every $\mathbf K$. The
shortcut $\partial_BP_{\mu\nu} = \partial_AP_{\nu\mu}$ of the Gamma force needs $P$ to be
symmetric, and at $\mathbf K = \mathbf G + q$ it is not. The bare-kernel force with
$v \to v\,f$ and the mixed constant is therefore the whole change.

On RS-GDF, @eq:pbc-grad-rsgdf holds for any $J2$ and $J3$. The force is that
equation once with the plain fit scaled by $c_\text{sr}$ and once with the
attenuated fit scaled by $c_\text{lr} - c_\text{sr}$.

**The strain.** At a fixed Miller index and fractional $k$,
$\mathbf K \to (1 + \varepsilon)^{-\mathsf T}\mathbf K$, so $dK^2/d\varepsilon_{ab} = -2K_aK_b$.
The kernel now has two $K$-dependent factors:

$$
\frac{dv}{dK^2} = -\frac{v}{K^2} + \frac{4\pi}{K^2}f'(K^2),\qquad
f'(K^2) = -\frac{c_\text{lr} - c_\text{sr}}{4\omega^2}\,e^{-K^2/4\omega^2} . \label{eq:pbc-rsh-slope}
$$

$\omega$ is a property of the functional and does not strain. With
$\Phi = \sum_{k'}\operatorname{Re}\operatorname{tr}[P^{k'}Y^{k'}]$, the reciprocal part of the energy
changes by

$$
\Big(\frac{dE_x}{d\varepsilon_{ab}}\Big)_{\mathbf K\neq0} = -\frac{1}{2\Omega N_k^2}\sum_{q,\mathbf K}\Big[-2K_aK_b\frac{dv}{dK^2}\Phi + v\frac{d\Phi}{d\varepsilon_{ab}}\Big] - \delta_{ab}E_x^{\mathbf K\neq0} ,
$$

the last term from $1/\Omega$. $d\Phi$ takes the strained pair transform. Its two
centres move by $\varepsilon\mathbf A$ and $\varepsilon\mathbf B$ and its wave vector by
$dK_b = -K_a$. Add the three, with $\partial P/\partial K_b = -i\langle r_b\rangle$:

$$ \frac{dP^{k'}}{d\varepsilon_{ab}} = \sum_{\mathbf L}e^{ik'\cdot\mathbf L}\Big[\frac{\partial P_{\mathbf L}}{\partial A_a}(\mathbf A - \mathbf B_{\mathbf L})_b + iK_a\big\langle(\mathbf r - \mathbf B_{\mathbf L})_b\big\rangle_{\mathbf L}\Big] . $$

Only differences from the ket centre appear, so the origin has dropped out.

The constant strains with the same two weights. Differentiate
$2\omega/\sqrt\pi - (4\pi/\Omega)\sum g(G^2)$, $g = e^{-G^2/4\omega^2}/G^2$. The self term is
constant, $1/\Omega$ gives $+\delta_{ab}$, and the shape gives $-2G_aG_bg'$ with the
overall minus sign:

$$
\frac{dv_M^\text{LR}}{d\varepsilon_{ab}} = \frac{4\pi}{\Omega}\Big[\delta_{ab}\sum_{\mathbf G\neq0}g + 2\sum_{\mathbf G\neq0}g'(G^2)\,G_aG_b\Big],\qquad
\frac{dv_M^\text{RSH}}{d\varepsilon_{ab}} = c_\text{sr}\frac{dv_M}{d\varepsilon_{ab}} + (c_\text{lr} - c_\text{sr})\frac{dv_M^\text{LR}}{d\varepsilon_{ab}} . \label{eq:pbc-rsh-madelung-strain}
$$

$v_M$ is homogeneous of degree $-1$ in the lattice (@eq:pbc-stress-madelung), so its
trace is $-v_M$. $v_M^\text{LR}(\omega)$ is not, because $\omega$ sets a second length.
The constant enters the stress as
$-(2N_k)^{-1}\sum_{\sigma k}\operatorname{tr}[D_\sigma SD_\sigma S]\,dv_M^\text{RSH}/d\varepsilon_{ab}$, and the strain of
$S$ goes with the overlap terms of section @sec:stress-assembling-electronic-stress.

> **Verified equation {#eq:pbc-rsh-derivatives}** · force and strain of attenuated exchange
>
> At fixed spin densities on a $1\times1\times3$ mesh, @eq:pbc-rsh-force for every
> atom and direction, and the kernel slope, pair-transform, volume, overlap and
> Madelung strain terms for all nine components, equal the exact derivatives of
> @eq:pbc-rsh-energy for a short-range, a long-range and a mixed kernel (largest
> differences $4\times10^{-15}$ and $1.4\times10^{-13}$, on derivatives of 1.4 and
> 49). The coded strain of $v_M^\text{RSH}$ is the exact one to $10^{-15}$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsh_sympy.py`, claims `rsh-force`, `rsh-strain`, `rsh-madelung-strain` |
> | Negative control | the runner drops $f'$ from the slope, drops the volume term of the Madelung strain, and exchanges the two fractions in the coded force |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/kgrad.rs::rsh_kernel`, `ferric-pbc/src/kstress.rs::dense_two_electron_strain`, `ferric-pbc/src/rsh.rs::madelung_lr_strain` |
> | Code test | `cam_b3lyp_force_matches_fd` in `crates/ferric-pbc/tests/pbc_krsh_force.rs`, `cam_b3lyp_stress_matches_fd` in `crates/ferric-pbc/tests/pbc_krsh_stress.rs` |
>
> <!-- verified: id=pbc.rsh.derivatives; script=scripts/pbc_rsh_sympy.py; claim=rsh-strain; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/kstress.rs::dense_two_electron_strain; rust_test=ferric-pbc/tests/pbc_krsh_stress.rs::cam_b3lyp_stress_matches_fd; registry=pbc-rsh -->

The kernel and its slope are two short functions:

<!-- excerpt: ferric-pbc/src/rsh.rs::RshParams::kernel_slope -->
```rust
let v = 4.0 * PI / k2 * self.kernel_factor(k2);
-v / k2 + 4.0 * PI / k2 * self.kernel_factor_slope(k2)
```

**Gamma.** The Gamma-point routes call this code on a $1\times1\times1$ mesh
(`ferric-pbc/src/gamma_rsh.rs::GammaRshExchange`), where $q = 0$, the supercell is
the cell, and $D(0)$ and $K(0)$ are real.

**What is not proven.** The script uses the dense reciprocal sum. The attenuated
RS-GDF fit is that sum projected on the auxiliary set, by the equations of section
@sec:rsgdf with another kernel, and it is compared with the dense one in
`crates/ferric-pbc/tests/pbc_krsh_rsgdf.rs`. The Gaussian cut and the K sphere
are truncations, not part of the derivation.

## Options {#exchange-divergence-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `[cell] exxdiv`, `exxdiv=` | `"ewald"`, `"none"` (strict) | `"ewald"` | adds $v_MSDS$ to every exchange build |
| `[cell] ewald_start`, `ewald_start=` (open-shell routes) | `"staged"`, `"direct"` | `"staged"` | converge with `none` first, then `ewald` |

Correlation methods read the reference's `exxdiv` as a stated input, because
the occupied orbital energies differ by $v_M$ between the two (section @sec:mp2-drpa).

## Numerical anchors {#exchange-divergence-numerical-anchors}

| Quantity | Test |
|---|---|
| $E_\text{none} - E_\text{ewald} - n_\text{occ}v_M$ on the $k$-point supercell anchors, $< 10^{-11}$ | `crates/ferric-pbc/tests/pbc_krhf.rs` (inside `supercell_anchor`) |
| PySCF energies with both `exxdiv` values | `crates/ferric-pbc/tests/pbc_dense_aft_scf.rs` |
| `ewald` minus `none` stress equals the Madelung strain term | `crates/ferric-pbc/tests/pbc_stress.rs` `h2_rhf_ewald_minus_none_is_the_madelung_strain` |

## Sources {#exchange-divergence-sources}

| Source | What it gives |
|---|---|
| sections @sec:exchange-divergence-exchange-diverges and @sec:kpoint-scf | the correction and its per-spin and per-$k$ forms |
| `scripts/pbc_ewald_pairft_stress_sympy.py` part S4, `scripts/pbc_kpoint_corr_sympy.py`, `scripts/pbc_rsh_sympy.py` | the proofs |
| J. Paier, R. Hirschl, M. Marsman, G. Kresse, *J. Chem. Phys.* **122**, 234102 (2005) | the probe-charge correction |
