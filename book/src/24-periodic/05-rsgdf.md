# Range-separated Gaussian density fitting for J and K {#rsgdf}

<!-- status: ready; registry: pbc-hf, pbc-rsgdf-options -->

The dense builder of section @sec:exchange-divergence stores $n_\text{ao}^4$ Coulomb integrals and
sums a $\mathbf G$ sphere that grows with the cell volume and the steepest
exponent, so it is a correctness oracle for toy cells. Production cells use
`jk = "rsgdf"`: the density fitting of chapter @sec:density-fitting, with every pair density
expanded in an auxiliary Gaussian basis, and the Ewald split of section @sec:ewald
applied to the two- and three-index integrals. The fit keeps the convention
that drops $\mathbf G = 0$, so it fits the same kernel the energy uses.

Section @sec:rsgdf-fitted-integrals derives the integrals, the fit and the two builders;
@sec:rsgdf-algorithm gives the algorithm and the code; @sec:rsgdf-reproducibility-memory to @sec:rsgdf-sources cover
reproducibility, options, anchors and sources.

| Symbol | Meaning | Code name |
|---|---|---|
| $\mu\nu$, $\lambda\sigma$ | orbital AO pairs, flattened `m*nao + n` | |
| $P, Q$ | auxiliary functions (pure shells only) | `naux` |
| $X_P(\mathbf G)$ | Fourier transform of $\chi_P$ | `aux_ft` |
| $J2$, $J3$ | metric and three-index integrals in the $\mathbf G = 0$-dropped kernel | `j2`, `j3` |
| $q_P$ | charge $\int\chi_P$ | `q` |
| $\eta$ | the fit's Ewald split | `RsGdfConfig::omega`, `gdf_omega` |
| $B_{\kappa,\mu\nu}$ | fitted factor; $\kappa$ runs over the kept metric eigenvectors | `RsGdf::b` |

| Entry point | Location |
|---|---|
| Rust, Gamma | `ferric-pbc/src/rsgdf.rs::{subtract_g0,MetricSolve,j_builder,k_builder}` |
| Rust, $k$-points | `ferric-pbc/src/rsgdf/kpoint.rs::KRsGdf` |
| Split chooser | `ferric-pbc/src/rsgdf/auto_omega.rs::half_sphere_g_count`; Python `auto_gdf_omega` |
| CLI | `[cell] jk = "rsgdf"` with `auxbasis` |
| Python | `jk="rsgdf", auxbasis=...` on every periodic entry point |

## The fitted integrals {#rsgdf-fitted-integrals}

**What is fitted.** The goal is
$I_{\mu\nu,\lambda\sigma} \approx \sum_\kappa B_{\kappa,\mu\nu}B_{\kappa,\lambda\sigma}$, in
the PySCF RSGDF conventions (`crates/ferric-pbc/src/rsgdf.rs`). Every fitted
quantity uses the energy's kernel, $v(\mathbf G) = 4\pi/G^2$ with
$\mathbf G = 0$ dropped. With $X_P$ the transform of $\chi_P$ and $P_{\mu\nu}$
the pair transform of section @sec:pair-ft, the metric and the three-index integrals
are

$$
J2_{PQ} = \frac{1}{\Omega}\sum_{\mathbf G\neq0}v(\mathbf G)\,X_P^*(\mathbf G)X_Q(\mathbf G),\qquad
J3_{\mu\nu,P} = \frac{1}{\Omega}\sum_{\mathbf G\neq0}v(\mathbf G)\,P_{\mu\nu}^*(\mathbf G)X_P(\mathbf G).
$$

**Evaluation by an Ewald split.** Neither sum is evaluated as written: a
compact auxiliary function or a tight orbital pair would need a huge
$\mathbf G$ sphere. Split $1/r = \operatorname{erfc}(\eta r)/r + \operatorname{erf}(\eta r)/r$
(the code's `omega`, PySCF's `omega` of the fit), evaluate the erfc part in
real space and the erf part in reciprocal space:

$$
\begin{aligned}
J2_{PQ} &= \sum_{\mathbf T}(P_0|Q_{\mathbf T})_{\operatorname{erfc}}
 + \frac{1}{\Omega}\sum_{\mathbf G\neq0}\frac{4\pi}{G^2}e^{-G^2/4\eta^2}X_P^*X_Q
 - c_0\,q_Pq_Q, \\
J3_{\mu\nu,P} &= \sum_{\mathbf L,\mathbf T}(\mu_0\nu_{\mathbf L}|P_{\mathbf T})_{\operatorname{erfc}}
 + \frac{1}{\Omega}\sum_{\mathbf G\neq0}\frac{4\pi}{G^2}e^{-G^2/4\eta^2}P_{\mu\nu}^*X_P
 - c_0\,S_{\mu\nu}\,q_P,
\end{aligned}
$$

with $c_0 = \pi/(\eta^2\Omega)$, $q_P = \int\chi_P = X_P(0)$ and
$S_{\mu\nu} = P_{\mu\nu}(0)$ the lattice overlap. The last terms come from
the same argument as $V_\text{G0}$ in section @sec:nuclear-attraction. The real-space erfc sums
(libint2 erfc integrals on translated shells,
`Engine::compute_eri2_shifted` and `compute_eri3_shifted`) are full lattice
sums, so they contain the $\mathbf G = 0$ term of the erfc kernel,
$\int\operatorname{erfc}(\eta r)/r\,d^3r = \pi/\eta^2$, times the two charges.
For $J2$ the charges are $q_P$ and $q_Q$. For $J3$ they are $q_P$ and the
charge of the lattice-summed pair, $S_{\mu\nu}$. `subtract_g0` removes both,
and it is the one place the convention lives. Per $\mathbf G \neq 0$ the erfc
and erf pieces add to the bare kernel (verified equation @eq:pbc-hcore-split), so $J2$ and
$J3$ do not depend on $\eta$ up to truncation.

**The erfc integral of two Gaussian charges.** The screen of the real-space
walk needs the size of one erfc term. For two unit Gaussian charges of
exponents $a$ and $b$ at distance $d$, the Coulomb interaction is
$\operatorname{erf}(\gamma d)/d$ with $1/\gamma^2 = 1/a + 1/b$: the widths add.
The erf operator is Coulomb with one more Gaussian smearing, so it adds
$1/\eta^2$. The erfc interaction is the difference:

$$
\frac{\operatorname{erf}(\gamma d) - \operatorname{erf}(\gamma_\eta d)}{d},\qquad
\frac{1}{\gamma^2} = \frac1a + \frac1b,\quad
\frac{1}{\gamma_\eta^2} = \frac1a + \frac1b + \frac{1}{\eta^2} .
$$

Check two limits. At $d = 0$ it is $2(\gamma - \gamma_\eta)/\sqrt\pi$, finite.
At $\eta \to \infty$, $\gamma_\eta \to \gamma$ and it vanishes: all of the
interaction has moved to reciprocal space. The per-triplet screen of
`rsgdf.rs` is built on a bound of this Gaussian form.

> **Verified equation {#eq:pbc-rsgdf-split}** · the Ewald-split fit integrals
>
> On s Gaussians in a triclinic cell, $J2$ and $J3$ assembled as erfc
> real-space sums plus the long-range reciprocal sums minus $c_0q_Pq_Q$ and
> $c_0S_{\mu\nu}q_P$ equal the pure $\mathbf G \neq 0$ reciprocal sums at
> $\eta = 1.0$ and $1.6$, relative to $10^{-10}$. The erfc pair interaction,
> its $d \to 0$ limit and $\int\operatorname{erfc}(\eta r)/r = \pi/\eta^2$ are
> checked symbolically and by quadrature.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsgdf_sympy.py`, claims `erfc-pair`, `split-j2`, `split-j3` |
> | Negative control | the runner's mutation: the three-index subtraction $c_0S_{\mu\nu}q_P$ dropped (the code's `G0Handling::MetricOnlyMutant`) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf.rs::subtract_g0` |
> | Code test | `fitted_eri_is_omega_independent` in `crates/ferric-pbc/tests/pbc_rsgdf.rs` |
>
> <!-- verified: id=pbc.rsgdf.split; script=scripts/pbc_rsgdf_sympy.py; claim=split-j3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf.rs::subtract_g0; rust_test=ferric-pbc/tests/pbc_rsgdf.rs::fitted_eri_is_omega_independent; registry=pbc-hf -->

**The fit.** Diagonalize the metric, $J2 = UsU^{\mathsf T}$. Drop the
eigenvalues $s_\kappa \le$ `lindep` (default $10^{-10}$, PySCF
`LINEAR_DEP_THR`) and count them; never invert them
(`MetricSolve::new`):

$$
W = U_\text{kept}\,s_\text{kept}^{-1/2},\qquad B = (J3\,W)^{\mathsf T} .
$$

Multiply out: $B^{\mathsf T}B = J3\,WW^{\mathsf T}J3^{\mathsf T}$, and
$WW^{\mathsf T} = U_\text{kept}s_\text{kept}^{-1}U_\text{kept}^{\mathsf T}$ is
the pseudo-inverse $J2^{+}$ over the kept space. So

$$ B^{\mathsf T}B = J3\,J2^{+}J3^{\mathsf T} , $$

the same-kernel fit of section @sec:factorization-and-metric, here in the periodic kernel.

**Why the fit is variational.** $I$, $J2$ and $J3$ are Gram matrices of one
positive kernel (pair densities with pair densities, auxiliaries with
auxiliaries, pairs with auxiliaries). So the block matrix
$\begin{pmatrix}I & J3\\ J3^{\mathsf T} & J2\end{pmatrix}$ is positive
semidefinite, and the fitting error $I - B^{\mathsf T}B$ is its Schur
complement: positive semidefinite too. For any density $d$,
$d^{\mathsf T}B^{\mathsf T}Bd \le d^{\mathsf T}Id$: the fitted Coulomb energy
never exceeds the exact one in the kernel the energy uses. A charged
auxiliary function needs no compensating charge, because the only divergent
term, $\mathbf G = 0$, is absent from $I$, $J2$ and $J3$ alike.

**Check the trivial limit.** When the auxiliary functions span the pair
densities, $J3$ and $J2$ describe the same space as $I$ and the fit is exact,
$B^{\mathsf T}B = I$. The code test compares the fitted ERI with the dense
tensor of section @sec:exchange-divergence in that limit.

> **Verified equation {#eq:pbc-rsgdf-fit}** · the robust fit is variational and exact in the trivial limit
>
> $B = (J3\,U_\text{kept}s_\text{kept}^{-1/2})^{\mathsf T}$ gives
> $B^{\mathsf T}B = J3\,J2^{+}J3^{\mathsf T}$; the fitting error
> $I - B^{\mathsf T}B$ is positive semidefinite with charged auxiliary
> functions; when the auxiliary set is the pair densities,
> $B^{\mathsf T}B = I$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsgdf_sympy.py`, claims `fit-psd`, `fit-trivial` |
> | Negative control | the runner's mutation: eigenvectors scaled by $1/s$ instead of $1/\sqrt s$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf.rs::MetricSolve::new` |
> | Code test | `rsgdf_matches_dense_aft_in_the_trivial_limit` in `crates/ferric-pbc/tests/pbc_rsgdf.rs` |
>
> <!-- verified: id=pbc.rsgdf.fit; script=scripts/pbc_rsgdf_sympy.py; claim=fit-trivial; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf.rs::MetricSolve::new; rust_test=ferric-pbc/tests/pbc_rsgdf.rs::rsgdf_matches_dense_aft_in_the_trivial_limit; registry=pbc-hf -->

**J and K from one factor.** Insert the fitted ERI into $J$ and $K$ and
group the sums. With $B_\kappa$ the $(n_\text{ao}, n_\text{ao})$ slice of row $\kappa$:

$$
J_{\mu\nu} = \sum_\kappa B_{\kappa,\mu\nu}\sum_{\lambda\sigma}B_{\kappa,\lambda\sigma}D_{\lambda\sigma},\qquad
K = \sum_\kappa B_\kappa\,D\,B_\kappa^{\mathsf T} + v_M\,SDS ,
$$

with the Madelung term of section @sec:exchange-divergence for `exxdiv = ewald`. $J$ is two
matrix–vector products, $B^{\mathsf T}(Bd)$. $K$ is a sum over $\kappa$ of
$n_\text{ao}$-square matrix products. One $B$ serves both builders (`RsGdfJ`,
`RsGdfK`), so the fitted ERI stays a single positive semidefinite
$B^{\mathsf T}B$. The exchange sum runs over 24 fixed auxiliary groups
(`EXCHANGE_AUX_GROUPS`), so every bit of $K$ depends on $N_\text{aux}$ alone,
not on the thread count.

**K from a factor of the density.** The SCF hands `RsGdfK` a density, not
orbitals. The Gamma builder factors it by an eigendecomposition,
$D = X_+X_+^{\mathsf T} - X_-X_-^{\mathsf T}$ with $X_\pm = V\sqrt{|\lambda|}$
over the eigenvalues of each sign above $10^{-11}\max|\lambda|$, and forms
$K = \sum_\kappa\big[(B_\kappa X_+)(B_\kappa X_+)^{\mathsf T} - (B_\kappa X_-)(B_\kappa X_-)^{\mathsf T}\big]$
over the same fixed groups. For $r$ kept columns this costs about
$4N_\text{aux}n_\text{ao}^2r$ against $4N_\text{aux}n_\text{ao}^3$, and a
density built from $n_\text{occ}$ orbitals has $r = n_\text{occ}$. The
builder takes the density route instead when $D$ is not symmetric to
rounding, the eigendecomposition fails, more than $3n_\text{ao}/4$ columns are
kept, or the factor's scratch does not fit the budget. The Madelung term is
added from $D$ on both routes. The two routes give the same $K$ by the
identity of the molecular signed-factor route, claim N5 of
`scripts/scf_jk_builders_sympy.py` (section @sec:ri-j-ri-k-split-ri-j), with
$B_\kappa$ in place of $B^P$.

> **Verified equation {#eq:pbc-rsgdf-jk}** · J and K from one factor
>
> $J = B^{\mathsf T}(Bd)$ and $K = \sum_\kappa B_\kappa DB_\kappa^{\mathsf T}$ are the
> Coulomb and exchange contractions of the fitted ERI $\sum_\kappa B_\kappa B_\kappa^{\mathsf T}$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsgdf_sympy.py`, claim `fit-jk` |
> | Negative control | none in the script |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf.rs::{j_builder,k_builder}` |
> | Code test | `rhf_energy_is_rsgdf_omega_independent_and_the_build_follows_omega` in `crates/ferric-pbc/tests/pbc_rsgdf.rs` |
>
> <!-- verified: id=pbc.rsgdf.jk; script=scripts/pbc_rsgdf_sympy.py; claim=fit-jk; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf.rs::{j_builder,k_builder}; rust_test=ferric-pbc/tests/pbc_rsgdf.rs::rhf_energy_is_rsgdf_omega_independent_and_the_build_follows_omega; registry=pbc-hf -->

**At a $k$-point mesh.** `ferric-pbc/src/rsgdf/kpoint.rs::KRsGdf` fits each
momentum-transfer class $q = k' - k$ separately. The Bloch pair density
$P^{k'}_{\mu\nu}(\mathbf K)$ at $\mathbf K = \mathbf G + q$ (section
@sec:kpoint-scf) is fitted in the $q$-Bloch auxiliary set
$X^q_P = \sum_{\mathbf T}e^{iq\cdot\mathbf T}\chi_P(\mathbf r - \mathbf T)$.
The fit tensors are the Gamma ones with the sum moved to the shifted lattice:

$$
J2_{PQ}(q) = \frac1\Omega\sum_{\substack{\mathbf K = \mathbf G + q\\ \mathbf K\neq0}}v(\mathbf K)\,X_P^*(\mathbf K)X_Q(\mathbf K),\qquad
J3_{\mu\nu,P}(k', q) = \frac1\Omega\sum_{\substack{\mathbf K = \mathbf G + q\\ \mathbf K\neq0}}v(\mathbf K)\,P^{k'*}_{\mu\nu}(\mathbf K)X_P(\mathbf K),
\label{eq:pbc-krsgdf-fit}
$$

with $X_P$ the transform of one auxiliary function, as at Gamma. Three
consequences follow from the shifted sum.

- **Only $q = 0$ subtracts $c_0$.** The excluded $\mathbf K = 0$ lies on the
  shifted lattice only when $q = 0$; the real-space erfc sums of every other
  $q$ have no $\mathbf G = 0$ average to remove.
- **Time reversal.** For real functions $X_P(-\mathbf K) = X_P(\mathbf K)^*$,
  and $\mathbf K\to-\mathbf K$ maps $\mathbf G + q$ onto $\mathbf G - q$, so
  $J2(-q) = J2(q)^*$; only one of each $(q, -q)$ is built.
- **The mesh fit is the supercell fit.** Write the supercell's Gamma $J2$ and
  $J3$ in the Bloch basis: phases $e^{-iq_1\cdot\mathbf T_1}e^{iq_2\cdot\mathbf T_2}$
  on the auxiliary images, $e^{ik\cdot\mathbf L_1}e^{-ik'\cdot\mathbf L_2}$ on
  the orbital images. The sum over each image index is $N\delta$ of a lattice
  condition (the mesh identity of section @sec:kpoint-scf), so the transformed
  $J2$ is $N\,J2(q)$ on the diagonal $q_1 = q_2 = q$ and zero elsewhere, and
  the transformed $J3$ is $N\,J3(k', q)$ when $q = k' - k$ and zero otherwise.
  A unitary change of basis that block-diagonalizes both tensors commutes
  with the fit: the supercell metric's spectrum is the union of the per-$q$
  spectra, one `lindep` cut means the same thing in both, and
  $J3\,J2^+J3^{\mathsf H}$ is assembled block by block.

The real-space erfc integrals do not depend on $q$ or $k$: the Gamma walk is
computed once, binned by $(\mathbf L \bmod N, \mathbf T \bmod N)$, and each
$(q, k')$ is a phase contraction of the bins. The per-$q$ metric is Hermitian,
$J2(q) = UsU^{\mathsf H}$, cut as at Gamma.

> **Verified equation {#eq:pbc-krsgdf-block-diagonal}** · the $k$-point fit is the supercell fit
>
> On a one-dimensional three-point mesh with s orbitals and charged s
> auxiliary functions, the Bloch-transformed supercell $J2$ and $J3$ equal
> $N\,J2(q)$ and $N\,J3(k', q)$ of (@eq:pbc-krsgdf-fit) on the
> $q = k' - k$ blocks and vanish off them, to $10^{-13}$;
> $J2(-q) = J2(q)^*$; the supercell metric spectrum is the union of the
> per-$q$ spectra.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_kpoint_corr_sympy.py`, claim `krsgdf-block-diagonal` |
> | Negative control | the runner's mutations: the conjugate dropped from the pair transform in $J3$, or from the auxiliary transform in $J2$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf/kpoint.rs::KRsGdf` |
>
> <!-- verified: id=pbc.rsgdf.kpoint; script=scripts/pbc_kpoint_corr_sympy.py; claim=krsgdf-block-diagonal; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf/kpoint.rs::KRsGdf; registry=pbc-hf -->

The Rust tests in `crates/ferric-pbc/tests/pbc_krsgdf.rs` compare the mesh
build with the supercell's Gamma build.

**The automatic split.** Every $\eta$ gives the same fit up to the screening
precision (verified equation @eq:pbc-rsgdf-split), so `gdf_omega = "auto"` is
a cost decision and cannot change the energy beyond that precision. The
real-space triplet count falls with $\eta$ and is counted by the build's own
walk. The reciprocal side is the number of half-sphere $\mathbf G$ vectors
inside $G_\text{cut} = 2\eta\sqrt{\ln(1/p)}$, with $p$ the precision: half
the ball of that radius times the reciprocal-lattice density
$\Omega/(2\pi)^3$,

$$ N_{\mathbf G}(\eta) = \tfrac12\cdot\tfrac43\pi G_\text{cut}^3\cdot\frac{\Omega}{(2\pi)^3} = \frac{\Omega\,\big(2\eta\sqrt{\ln(1/p)}\big)^3}{12\pi^2} , $$

which grows as $\eta^3$. The chooser minimizes the predicted sum of the two
costs over a fixed candidate set and leaves the default only for a predicted
saving of at least 10% (`AUTO_OMEGA_SWITCH_MARGIN`). Its trivial limit is the
default: when no candidate beats the margin, the build is the default one bit
for bit (`explicit_default_omega_is_the_default_build_bit_for_bit` in
`crates/ferric-pbc/tests/pbc_auto_omega.rs`). The cost constants are
calibrated for the Gamma energy build only; the $k$-point and derivative
builds refuse `"auto"`.

> **Verified equation {#eq:pbc-rsgdf-auto-gcount}** · the half-sphere $\mathbf G$ count
>
> Half the ball of radius $2\eta\sqrt{\ln(1/p)}$ times $\Omega/(2\pi)^3$ is
> $\Omega(2\eta\sqrt{\ln(1/p)})^3/(12\pi^2)$, and it agrees with a direct
> count on a triclinic lattice to 0.4% at $\eta = 1, 1.4, 2$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsgdf_sympy.py`, claim `auto-omega-gcount` |
> | Negative control | the runner's mutation: the full ball counted in place of the half sphere |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf/auto_omega.rs::half_sphere_g_count` |
> | Code test | `g_count_formula_tracks_the_build` in `crates/ferric-pbc/tests/pbc_auto_omega.rs` |
>
> <!-- verified: id=pbc.rsgdf.auto-gcount; script=scripts/pbc_rsgdf_sympy.py; claim=auto-omega-gcount; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf/auto_omega.rs::half_sphere_g_count; rust_test=ferric-pbc/tests/pbc_auto_omega.rs::g_count_formula_tracks_the_build; registry=pbc-hf -->

### Two options that leave the fit unchanged {#rsgdf-options-equivalence}

The short-range real-space walk over $(\mathbf L, \mathbf T)$ is the expensive part of the
build when the basis has diffuse functions. Two options reduce it.
`range_split` moves the blocks with a diffuse factor into the $\mathbf G$ sum
that is already there. `sr_column_rotation` shortens the contractions the walk
sees. Neither changes $J2$ or $J3$ beyond the screening precision, and this
subsection derives why. Below, $v = v_\text{LR} + v_\text{SR}$ with
$v_\text{LR}(K) = (4\pi/K^2)e^{-K^2/4\eta^2}$, and formulas are written at
$\mathbf K = \mathbf G + q$ so that they hold at Gamma ($q = 0$) and on a mesh.
The three-index tensor follows the code's $k$-point convention,
$J3_{\mu\nu,P} = \Omega^{-1}\sum_{\mathbf K}v\,X_P^*P_{\mu\nu}$, the complex conjugate
of @eq:pbc-krsgdf-fit.

**The partition.** Split every contraction by exponent, $\chi = \chi^c + \chi^s$.
An orbital primitive is smooth when $a \le \lambda\eta^2/2$ and an auxiliary one
when $\alpha \le \lambda\eta^2$. The pair and the auxiliary index expand to

$$ \chi_\mu\chi_\nu X_P = \underbrace{(\chi_\mu\chi_\nu - \chi^s_\mu\chi^s_\nu)X^c_P}_{\text{kept in real space}}
 + \underbrace{\chi^s_\mu\chi^s_\nu X^c_P + \chi_\mu\chi_\nu X^s_P}_{\text{moved}} . $$

The kept pair is two ordinary contracted products,
$\chi_\mu\chi_\nu - \chi^s_\mu\chi^s_\nu = \chi_\mu\chi^c_\nu + \chi^c_\mu\chi^s_\nu$,
so it costs two integral calls and no new integral code.

**Why no new $\mathbf K$ is needed.** A product of a pair of total exponent $p$ and
an auxiliary primitive $\alpha$ has a transform proportional to
$e^{-K^2(1/p + 1/\alpha)/4}$. In a moved block either $\alpha \le \lambda\eta^2$ or
$p = a + b \le \lambda\eta^2$. For $\lambda \le 1$ both give
$1/p + 1/\alpha \ge 1/\eta^2$, so the product falls at least as fast as
$e^{-K^2/4\eta^2}$, which is what fixed the radius $2\eta\sqrt{\ln(1/\epsilon)}$ of
the long-range sphere. For $\lambda > 1$ the bound fails and the moved
blocks are truncated by that sphere: the split energy then drifts from the
unsplit one. The force and stress stay the derivatives of the split energy.

**The moved blocks in reciprocal space.** By Poisson summation the
real-space sum of a block with phases $e^{ik'\cdot\mathbf L}e^{-iq\cdot\mathbf T}$ is
$\Omega^{-1}\sum_{\mathbf K}v_\text{SR}(\mathbf K)X^*P$ over all $\mathbf K = \mathbf G + q$. The kernel is at
$|\mathbf G + q|$, not at $|\mathbf G|$. Adding the moved blocks to the long-range part,

$$ J3_{\mu\nu,P} = \text{SR}^\text{kept}_{\mu\nu,P}
 + \frac1\Omega\sum_{\mathbf K\neq0}\Big[(v_\text{LR}X_P + v_\text{SR}X^s_P)^*P_{\mu\nu} + v_\text{SR}X^{c*}_PP^{ss}_{\mu\nu}\Big]
 - \delta_{q0}\,c_0\,(S - S_{ss})_{\mu\nu}\,q^c_P, \label{eq:pbc-rsgdf-split-j3} $$

$$ J2_{PQ} = \sum_{\mathbf T}e^{iq\cdot\mathbf T}(P^c_0|Q^c_{\mathbf T})_{\operatorname{erfc}}
 + \frac1\Omega\sum_{\mathbf K\neq0}\Big[v_\text{LR}X_P^*X_Q + v_\text{SR}\big(X^{s*}_PX_Q + X^{c*}_PX^s_Q\big)\Big]
 - \delta_{q0}\,c_0\,q^c_Pq^c_Q . \label{eq:pbc-rsgdf-split-j2} $$

The metric bracket is $vX_P^*X_Q - v_\text{SR}X^{c*}_PX^c_Q$ written without the
cancellation.

**The $\mathbf K = 0$ term.** The target drops $\mathbf K = 0$ from every block. A
moved block is a sum over $\mathbf K \neq 0$ and already obeys this. A kept block is
a full real-space sum and contains its own average, $c_0$ times its two charges.
The kept charges are $S - S_{ss}$ and $q^c$. So the subtraction takes those,
and the full $S$ and $q$ would remove a term that is not there. The term exists at
$q = 0$ only. There $v_\text{SR}\to\pi/\eta^2$ is finite as $K\to0$; it is
dropped by convention, not because it diverges.

**The normalization of a piece.** libint rescales every contraction it receives
to unit self-overlap. For unit primitives of angular momentum $l$,

$$ s(X) = \sum_{pq\in X}c_pc_q\Big(\frac{2\sqrt{a_pa_q}}{a_p + a_q}\Big)^{l+3/2}, $$

so the parent carries $s(\text{parent})^{-1/2}$ and the piece
$s(\text{piece})^{-1/2}$. The piece of the parent is
$f = \sqrt{s(\text{piece})/s(\text{parent})}$ times the function libint returns. Integrals and their
derivatives are scaled by $f$, which does not depend on the geometry. The
transforms use the raw coefficients and need no factor.

> **Verified equation {#eq:pbc-rsgdf-range-split}** · the range split gives the same fit
>
> With contracted s shells on a triclinic cell, @eq:pbc-rsgdf-split-j3 and
> @eq:pbc-rsgdf-split-j2 at $\lambda = 1$, on the unsplit sphere for
> $\epsilon = 10^{-14}$, equal the pure reciprocal sums to $10^{-11}$ at $q = 0$ and at two
> $q \neq 0$. At $\lambda = 12$ the same sphere leaves an error near $10^{-7}$. The
> partition, the metric grouping and the criterion are proved symbolically, and
> $s(X)$ for $l = 0, 1, 2$.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsgdf_options_sympy.py`, claims `split-algebra`, `split-factor`, `split-tensors`, `split-lambda` |
> | Negative control | the runner subtracts the full $S$, keeps the smooth–smooth pair in real space as well, uses $v_\text{SR}(\lvert\mathbf G\rvert)$ at $q \neq 0$, and drops $f$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-pbc/src/rsgdf/split.rs::RangeSplit` |
> | Code test | `split_matches_unsplit_on_the_triclinic_cell` in `crates/ferric-pbc/tests/pbc_rsgdf_split.rs` |
>
> <!-- verified: id=pbc.rsgdf.range-split; script=scripts/pbc_rsgdf_options_sympy.py; claim=split-tensors; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-pbc/src/rsgdf/split.rs::RangeSplit; rust_test=ferric-pbc/tests/pbc_rsgdf_split.rs::split_matches_unsplit_on_the_triclinic_cell; registry=pbc-rsgdf-options -->

**The column rotation.** Correlation-consistent bases contract one list of
primitives into several columns, and the most diffuse primitive is also a
function of its own. Let column $k$ contain the primitives $Q$, each of which is
the only primitive of another shell $s(q)$ of the same atom. Remove them from
column $k$, giving coefficients $c'_k$. Nothing is lost, because the
removed parts are multiples of the single functions:

$$ \chi_k = T_{kk}\chi'_k + \sum_{q\in Q}T_{ks(q)}\chi_{s(q)},\qquad
T_{kk} = \sqrt{\frac{s(c'_k)}{s(c_k)}},\quad
T_{ks} = \frac{c_{kq}}{c_{sq}}\sqrt{\frac{s(c_s)}{s(c_k)}} . \label{eq:pbc-rsgdf-rotation} $$

The square roots convert between libint's normalizations. $T$ is the identity on
every other shell and acts alike on every $m$ component.

The short-range sums are bilinear in the two orbitals and $T$ is real and does
not depend on the images, the $k$-point or the geometry. So it commutes with
every phase sum and

$$ J3^\text{SR}_{\mu\nu,P} = \sum_{mn}T_{\mu m}T_{\nu n}J3'^{\,\text{SR}}_{mn,P},\qquad
\sum_{\mu\nu}W_{\mu\nu}\,\partial J3^\text{SR}_{\mu\nu,P} = \sum_{mn}(T^{\mathsf T}WT)_{mn}\,\partial J3'^{\,\text{SR}}_{mn,P} . $$

The first is the back-transform of the energy build. The second is what the force
and stress builds use: they transform the weight and never a derivative block.
The range split is linear in the coefficients over fixed primitives, so it can be
applied to the rotated shells unchanged. In the usual case a rotated column is wholly
compact or wholly smooth, and one of the two kept calls drops out. Only the
kept set of the screen differs between the two walks, so they agree to the
screening precision and not bit for bit. A column whose $T_{kk}$ is too small or
$|T_{ks}|$ too large is left alone (`COLUMN_ROTATION_MIN_DIAG`,
`COLUMN_ROTATION_MAX_COEF`).

> **Verified equation {#eq:pbc-rsgdf-column-rotation}** · the column rotation is exact
>
> @eq:pbc-rsgdf-rotation reproduces the parent functions for $l = 0, 1, 2$. On the
> crystal of the box above, the rotated short-range sums, back-transformed,
> are the parent ones to $10^{-12}$, with and without the range split and at every
> $q$, and a weight $W$ on the parent sums gives the same trace as
> $T^{\mathsf T}WT$ on the rotated ones.
>
> | | |
> |---|---|
> | Proof | `scripts/pbc_rsgdf_options_sympy.py`, claims `rotation-map`, `rotation-tensors` |
> | Negative control | the runner drops the normalization ratio from $T_{ks}$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-integrals/src/contraction_rotation.rs::{rotated_row,AoTranspose}` |
> | Code test | `rotated_sr_blocks_back_transform_to_the_parent_basis` in `crates/ferric-pbc/tests/pbc_sr_rotation.rs` |
>
> <!-- verified: id=pbc.rsgdf.column-rotation; script=scripts/pbc_rsgdf_options_sympy.py; claim=rotation-tensors; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-integrals/src/contraction_rotation.rs::{rotated_row,AoTranspose}; rust_test=ferric-pbc/tests/pbc_sr_rotation.rs::rotated_sr_blocks_back_transform_to_the_parent_basis; registry=pbc-rsgdf-options -->

## The algorithm {#rsgdf-algorithm}

| Step | Quantity | Cost | Function |
|---|---|---|---|
| 1 | SR metric: $\sum_{\mathbf T}(P_0|Q_{\mathbf T})_{\operatorname{erfc}}$ | $N_\text{aux}^2N_{\mathbf T}$ | `Engine::compute_eri2_shifted` |
| 2 | SR three-index: $\sum_{\mathbf L,\mathbf T}(\mu_0\nu_{\mathbf L}|P_{\mathbf T})_{\operatorname{erfc}}$, screened per triplet, each unordered shell pair once | $N_\text{pair}N_{\mathbf L}N_\text{aux}N_{\mathbf T}$ | the SR walk in `rsgdf.rs` |
| 3 | LR on the half $\mathbf G$ sphere, chunked: aux and pair transforms, GEMMs | $n_\text{ao}^2N_\text{aux}N_{\mathbf G}$ | `aux_ft`, `pair_ft_chunked` |
| 4 | $\mathbf G = 0$: $J2 \mathrel{-}= c_0qq^{\mathsf T}$, $J3 \mathrel{-}= c_0Sq^{\mathsf T}$ | $n_\text{ao}^2N_\text{aux}$ | `subtract_g0` |
| 5 | $J2 = UsU^{\mathsf T}$, keep $s >$ `lindep`, $B = (J3\,W)^{\mathsf T}$ | $N_\text{aux}^3 + n_\text{ao}^2N_\text{aux}^2$ | `MetricSolve::new` |
| 6 | per SCF iteration: $J$, $K$ from $B$, plus $v_MSDS$ | $n_\text{ao}^2N_\text{aux}r$ through the density factor ($n_\text{ao}^3N_\text{aux}$ on the density route) | `RsGdfJ`, `RsGdfK` |

The $\mathbf G = 0$ bookkeeping is one function, `subtract_g0`, made of a metric
half and a three-index half:

<!-- excerpt: ferric-pbc/src/rsgdf.rs::subtract_g0_metric -->
```rust
for (p, qp) in q.iter().enumerate() {
    for (r, qr) in q.iter().enumerate() {
        j2[(p, r)] -= c0 * qp * qr;
    }
}
```

<!-- excerpt: ferric-pbc/src/rsgdf.rs::subtract_g0_three -->
```rust
for (mn, smn) in s_flat.iter().enumerate() {
    for (p, qp) in q.iter().enumerate() {
        j3[(mn, p)] -= c0 * smn * qp;
    }
}
```

| Symbol | Code |
|---|---|
| $c_0 = \pi/(\eta^2\Omega)$ | `c0` |
| $q_P$ | `q[p]` |
| $S_{\mu\nu}$ | `s_flat[mn]` |
| production / mutants | `mode` (`G0Handling::Consistent` in production) |

Production runs both.
`G0Handling::MetricOnlyMutant` skips the three-index subtraction and
`G0Handling::NeitherMutant` skips both; the anchors of @sec:rsgdf-numerical-anchors detect each.

The fit is this part of `ferric-pbc/src/rsgdf.rs::MetricSolve::new`:

<!-- excerpt: ferric-pbc/src/rsgdf.rs::MetricSolve::new -->
```rust
let keep: Vec<usize> = (0..naux).filter(|&k| evals[k] > lindep).collect();
if keep.is_empty() {
    return Err(FerricError::General(format!(
        "RsGdf: every metric eigenvalue is <= lindep {lindep:e} (max {:e}); the aux basis \
         has no fitting power in the G = 0-dropped kernel",
        evals[naux - 1]
    )));
}
let mut w = Array2::<f64>::zeros((naux, keep.len()));
for (c, &k) in keep.iter().enumerate() {
    let sc = 1.0 / evals[k].sqrt();
    for r in 0..naux {
        w[(r, c)] = evecs[(r, k)] * sc;
    }
}
```

$B$ is then summed over windows of auxiliary functions
(`ferric-pbc/src/rsgdf/fit.rs::accumulate_b`), so all of $J3$ need not exist at
once.

| Code | Equation |
|---|---|
| `evals`, `evecs` | $s$, $U$ of $J2 = UsU^{\mathsf T}$ |
| `keep` | the eigenvalues $s_\kappa >$ `lindep` |
| `w` | $W = U_\text{kept}s_\text{kept}^{-1/2}$ |

An auxiliary basis with no eigenvalue above `lindep` has no fitting power in
the $\mathbf G = 0$-dropped kernel, and the build stops with that message.

## Reproducibility and memory {#rsgdf-reproducibility-memory}

- The SR three-index walk evaluates each unordered shell pair once and copies
  the block into both orderings, so $J3_\text{SR}$ is exactly symmetric and
  every element is owned by one task: the build is bitwise identical at any
  thread count (`rsgdf_rhf_energy_is_bitwise_across_threads` and
  `krsgdf_exchange_is_bitwise_across_threads_and_within_rounding_of_serial` in
  `crates/ferric-pbc/tests/pbc_parallel_bitwise.rs`). The symmetry is a lattice translation,
  $(\nu_0\mu_{\mathbf L}|P_{\mathbf T}) = (\mu_0\nu_{-\mathbf L}|P_{\mathbf T-\mathbf L})$.
- Exchange is summed over 24 fixed auxiliary groups (`EXCHANGE_AUX_GROUPS`),
  so $K$ depends on $N_\text{aux}$ only.
- Every buffer that grows with the lattice, the $\mathbf G$ sphere or
  $N_\text{aux}n_\text{ao}^2$ is reserved on the memory ledger before it is
  allocated. $B$ is $8N_\text{aux}n_\text{ao}^2$ bytes. A Gamma-point energy
  keeps it in memory when it fits, else on scratch disk, else recomputes it a
  panel at a time (`ferric-pbc/src/rsgdf/fit.rs`), with the same bits. The
  k-point fit and the fit of a force or stress stay in memory.
- The metric is never Cholesky- or LU-factored: diffuse auxiliary functions in
  a small cell make it near-singular, and the eigenvalue cut is the stable
  solve. The number of dropped eigenvalues is reported. This is also why the
  molecular `DfJ`/`DfK` builders are not reused: both recompute a molecular
  metric, and `DfJ` inverts it with LU.
- The auxiliary basis must have pure (solid-harmonic) shells above $l = 1$;
  a Cartesian one is refused. Fitting sets generated from the orbital basis
  (@sec:atomic-cholesky) are for molecules and are refused too.

## Options {#rsgdf-options}

| Option | Values | Default | Effect |
|---|---|---|---|
| `[cell] jk`, `jk=` | `"dense"`, `"rsgdf"` | `"dense"` | the J/K builder |
| `[cell] auxbasis`, `auxbasis=` | basis name, e.g. `"cc-pvdz-ri"` | none (required for `rsgdf`) | the fitting basis |
| `[cell] gdf_omega`, `gdf_omega=` | positive, in `unit`$^{-1}$, or `"auto"` | 1 Bohr$^{-1}$ | the fit's $\eta$; any value gives the same energy to the fitting precision, and moves work between the real-space and reciprocal sums |
| `[cell] range_split` | `false`, `true` ($\lambda = 1$), or $\lambda > 0$ | `false` | moves the short-range blocks whose transform converges in the long-range sphere into $\mathbf G$ space; Gamma point or `kmesh`; forces and stress on every route `ferric_pbc::rsgdf::split_gate` anchors (all SCF routes, LDA / GGA / global hybrids, any $\lambda$; not a meta-GGA, not the Gamma stress of plain, non-range-separated ROHF / ROKS); with a range-separated hybrid it partitions the full-Coulomb fit of the exchange (the erf-attenuated fit has no short-range sum) |
| `[cell] sr_column_rotation` | `true`, `false` | on with `rsgdf` | evaluates the SR walk on column-rotated general contractions, back-transformed exactly |
| `[memory] budget_gb`, `memory_budget_gb=` | GB | auto | the ledger |

## Numerical anchors {#rsgdf-numerical-anchors}

| Quantity | Bar | Test |
|---|---|---|
| fitted ERI against the dense AFT tensor when the auxiliary set spans the pairs | $10^{-10}$, energies $10^{-10}$ Ha | `crates/ferric-pbc/tests/pbc_rsgdf.rs` `rsgdf_matches_dense_aft_in_the_trivial_limit` |
| the two $\mathbf G = 0$ mutants are detected | above $10^{-2}$ and $10^{-3}$ | `g0_mutants_and_incomplete_aux_fail_the_anchor` |
| fitted ERI at different $\eta$ | $10^{-9}$ | `fitted_eri_is_omega_independent` |

## Sources {#rsgdf-sources}

| Source | What it gives |
|---|---|
| `scripts/pbc_rsgdf_sympy.py`, `scripts/pbc_rsgdf_options_sympy.py` | the proofs |
| H. Ye and T. C. Berkelbach, *J. Chem. Phys.* **154**, 131104 (2021) | range-separated GDF |
| B. I. Dunlap, *J. Mol. Struct. THEOCHEM* **529**, 37 (2000) | the robust fit |
