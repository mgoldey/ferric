# The screened interaction on the imaginary axis; PDEP as $W$ {#screened-interaction}

<!-- status: ready; registry: gw -->

Put a test charge into a molecule. The electrons polarize around it, and the
induced charge partly cancels the field of the test charge far away. The
interaction that a second charge feels is the bare Coulomb interaction
weakened by that response. This is the screened interaction $W$: the bare
interaction divided by the dielectric function. The response takes time to
build, so $W$ depends on frequency.

Chapter @sec:rpa builds the dielectric matrix to compute the RPA energy. GW needs
its inverse. Section @sec:pdep diagonalizes the static dielectric matrix to find
the projective dielectric eigenpotentials (PDEP). The GW code uses that
eigenbasis as a fixed basis in which to build $W$ at every frequency.

| Symbol | Meaning | Code name |
|---|---|---|
| $\Pi_{PQ}(iu)$, $\tilde{\boldsymbol\varepsilon}(iu)$ | independent-particle response and dielectric matrix | `ferric-rpa/src/sternheimer.rs::dielectric_matrix_from_projection` |
| $\lambda_\xi(0)$, $U_\xi$ | static eigenvalues and (dressed) eigenvectors | `PdepRpaResult::{eigenvalues_static, eigenpotentials}` |
| $w_\xi = 1/\lambda_\xi(0) - 1$ | static weights | `static_weights` |
| $\tilde W_d(iu_k)$ | $N_{\rm pdep}\times N_{\rm pdep}$ matrix per node | `PdepRpaResult::inv_dielectric_freq` |
| $B^\xi_{pq}$ | $B$ projected on mode $\xi$ | `Projection`, from `projection` |
| $W_{pq}(iu_k)$ | screened matrix element | `screened_elements` |

| Entry point | Location |
|---|---|
| Rust | `ferric-gw/src/w_pdep.rs::{redress_eigenpotentials,redress_with_check,static_weights}`, `ferric-gw/src/cohsex.rs::project_b_into_pdep` |
| Frequency stack | `ferric-rpa/src/energy.rs::eval_inv_dielectric_matrices` |
| Options | `[rpa] n_quad`, `trunc_thresh`, `quadrature`, `u0` |

## The dielectric matrix and its single-pole structure {#screened-interaction-dielectric-matrix-single-pole}

**The bare interaction is the identity.** In the dressed auxiliary basis of
section @sec:ri-factors-and-exchange the Coulomb integral is $(pq|rs) = \sum_P B^P_{pq}\,1\,B^P_{rs}$.
The matrix between the two $B$ factors is the bare interaction, and it is the
unit matrix. Every screened quantity below is a matrix in the same place.

**The response.** The closed-shell independent-particle response and the
dielectric matrix are (equation @eq:pdep-1)

$$ \Pi_{PQ}(iu) = 4 \sum_{ia} B^P_{ia}B^Q_{ia}\,\frac{\Delta_i^a}{u^2 + (\Delta_i^a)^2}, \qquad \tilde{\boldsymbol\varepsilon}(iu) = \mathbf 1 + \Pi(iu), \qquad \Delta_i^a = \epsilon_a - \epsilon_i . $$

The prefactor 4 is 2 for spin times 2 for the resonant and antiresonant
terms (`ferric-rpa/src/sternheimer.rs::build_scale_factors`,
`dielectric_matrix_from_projection`). $\Pi(iu)$ is positive semidefinite on
the imaginary axis.

**The screened interaction.** $W$ is the bare interaction divided by the
dielectric matrix. The bare interaction is $\mathbf 1$, so
$\tilde W = \tilde{\boldsymbol\varepsilon}^{-1}$. Multiply
$\tilde{\boldsymbol\varepsilon}\tilde W = \mathbf 1$ out and move $\Pi\tilde W$
to the right:

$$ \tilde W = \mathbf 1 - \Pi\,\tilde W . $$

This is the Dyson equation $W = v + v\chi_0W$ in the dressed basis, with
$v = \mathbf 1$ and $\chi_0 = -\Pi$: chapter @sec:rpa defines $\Pi$
positive, and the density response $\chi_0$ is negative. The static bare part $\mathbf 1$ of
$\tilde W$ gives the exchange self-energy $\Sigma^x$ of section @sec:ri-factors-and-exchange. The code
carries only the dynamic part:

$$ \tilde W_d(iu) = \tilde{\boldsymbol\varepsilon}^{-1}(iu) - \mathbf 1 = -\Pi(iu)\,\big[\mathbf 1 + \Pi(iu)\big]^{-1} . $$

**Check two limits.** With no response, $\Pi = 0$, $\tilde W_d = 0$: the
correlation self-energy vanishes and GW reduces to the exchange of section
@sec:ri-factors-and-exchange ($W \to v$). For a weak response, $\tilde W_d \approx -\Pi$ to first
order: screening lowers the interaction. In general
$\tilde{\boldsymbol\varepsilon} \ge \mathbf 1$, so
$\tilde{\boldsymbol\varepsilon}^{-1} \le \mathbf 1$ and $\tilde W_d$ is
negative semidefinite on the imaginary axis. It is zero on any auxiliary
direction that no particle–hole pair couples to: $\Pi$ has rank at most
$n_on_v$, and on its null space $\tilde W_d = 0$.

**One particle–hole pair.** Take one $(ia)$ pair with $B^P_{ia} = b$ and
$\Delta_i^a = e$. Then $\Pi = 4b^2e/(u^2+e^2)$ is a scalar, and

$$ \tilde W_d(iu) = -\frac{\Pi}{1+\Pi} = -\frac{4b^2 e}{u^2 + e^2 + 4b^2 e} = -\frac{2\Omega s}{u^2 + \Omega^2}, \qquad \Omega^2 = e(e + 4b^2), \quad s = \frac{2b^2e}{\Omega} . $$

Compare with the singlet direct-RPA matrices of one pair, $\mathbf A = e + 2K$
and $\mathbf B = 2K$ with $K = b^2$. Their product is
$(\mathbf A-\mathbf B)(\mathbf A+\mathbf B) = e(e+4b^2) = \Omega^2$: the pole
of $W$ sits at the direct-RPA excitation energy (section @sec:drpa-three-ways-plasmon-formula). In general
$W$ is a sum of such poles, one per RPA excitation $n$:

$$ \tilde W_d(iu) = -\sum_n \frac{2\Omega_n\,\rho_n\rho_n^{\mathsf T}}{u^2+\Omega_n^2}, \qquad \rho_n = \sqrt2\,B_{ov}(X+Y)_n . $$

Here $B_{ov}$ is the $N_{\rm aux}\times n_on_v$ block of $B$, and $(X+Y)_n$
is the direct-RPA eigenvector normalized to $X^{\mathsf T}X - Y^{\mathsf T}Y = 1$
(section @sec:response-tda-casida-reduction). In that normalization
$\rho_n\rho_n^{\mathsf T}$ is the strength $s$ of the one-pair case: one pair
has $(X+Y)^2 = e/\Omega$, so $\rho^2 = 2b^2e/\Omega = s$. A numpy check on
a random five-function, four-pair model reproduces
$-\Pi(\mathbf 1+\Pi)^{-1}$ from this pole sum to $10^{-16}$.

> **Verified equation {#eq:gw-single-pole-w}** · one particle–hole pair gives a single-pole $W$
>
> With the closed-shell prefactor 4, $\tilde\varepsilon^{-1} - 1$ of one pair
> $(ia)$ with $B^P_{ia} = b$ and $\Delta_i^a = e$ is
> $-2\Omega s/(u^2+\Omega^2)$, with $\Omega^2 = e(e+4b^2) = (\mathbf A-\mathbf B)(\mathbf A+\mathbf B)$
> of singlet direct RPA. The unrestricted per-spin prefactor 2 reproduces it
> when $\alpha = \beta$; one spin alone does not.
>
> | | |
> |---|---|
> | Proof | `scripts/gw_self_energy_sympy.py`, claim 1 |
> | Negative control | prefactor 2 on one spin only is not the closed-shell pole; the runner turns the first spin's prefactor into 1 |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/sternheimer.rs::build_scale_factors`, `ferric-rpa/src/energy.rs::eval_inv_dielectric_matrices` |
> | Code test | `g0w0_hf_h2o_vs_pyscf_gw_ac` in `crates/ferric-gw/tests/validation_gw.rs` (end to end through $W$) |
>
> <!-- verified: id=gw.single-pole-w; script=scripts/gw_self_energy_sympy.py; claim=1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/sternheimer.rs::build_scale_factors; rust_test=ferric-gw/tests/validation_gw.rs::g0w0_hf_h2o_vs_pyscf_gw_ac; registry=gw -->

The one-pair model is the analytic reference for sections @sec:correlation-self-energy to @sec:continuation-and-qp-equation: its
$W(iu)$ is a single Lorentzian, so the frequency integral of the self-energy
has a closed form.

## PDEP as the basis for $W$ {#screened-interaction-pdep-basis}

**The fixed basis.** Diagonalize the static matrix,
$\tilde{\boldsymbol\varepsilon}(0)\,U_\xi = \lambda_\xi(0)\,U_\xi$. The GW code
works in the fixed eigenbasis $\{U_\xi\}$. At every quadrature node it builds
the *full* $N_{\rm pdep}\times N_{\rm pdep}$ matrix

$$ \tilde W_d(iu_k) = \big[U^{\mathsf T}\tilde{\boldsymbol\varepsilon}(iu_k)\,U\big]^{-1} - \mathbf 1 $$

(`ferric-rpa/src/energy.rs::eval_inv_dielectric_matrices`, stored in
`PdepRpaResult.inv_dielectric_freq`). At $u = 0$ the matrix is diagonal, with
the static weights

$$ w_\xi = \frac{1}{\lambda_\xi(0)} - 1 $$

(`ferric-gw/src/w_pdep.rs::static_weights`). A mode with $\lambda_\xi(0)$
close to 1 is a potential the molecule barely screens, and its weight is
close to 0.

**Redressing.** The PDEP step of chapter @sec:rpa returns its eigenpotentials in
raw auxiliary coefficients. A vector $U$ in a dressed basis, whose functions
are $\tilde\chi_P = \sum_Q (M_{\rm pdep})_{PQ}\chi_Q$, expands as
$\sum_P U_P\tilde\chi_P = \sum_Q (M_{\rm pdep}^{\mathsf T}U)_Q\chi_Q$, so
its raw coefficients are $c = M_{\rm pdep}^{\mathsf T}U$. The GW code needs
the vectors in the dressed basis of its own $B$, so
`ferric-gw/src/w_pdep.rs::redress_eigenpotentials` solves
$M^{\mathsf T}\hat U = c$. When $M = L^{-1}$ (Coulomb and erfc) the solve is
triangular. When $M$ is the symmetric $V^{-1/2}$ of the erf operator, it is an
eigendecomposition pseudo-inverse that drops the null modes. Any other shape
of $M$ is an error. `redress_with_check` returns the largest deviation of
$\|\hat U_\xi\|^2$ from 1, and `run_gw` prints it. The tests are in
`crates/ferric-gw/tests/redress_recovers_dressed_eigenvectors.rs`.

**Projection.** Every self-energy and kernel contraction uses $B$ rotated
into the mode basis:

$$ B^\xi_{pq} = \sum_P \hat U^P_\xi\, B^P_{pq} . $$

At full rank $\hat U$ is square and orthonormal, so this only rotates the
auxiliary index, and $B$ itself is no longer needed: every contraction that
sums over the auxiliary index gives the same value from $B^\xi$.
`ferric-gw/src/mo_b.rs::MoB::rotate_to` overwrites $B$ with $B^\xi$ a block of
columns at a time, and there is no second tensor. With fewer modes than
$N_{\rm aux}$, `ferric-gw/src/cohsex.rs::project_b_into_pdep` makes
$N_{\rm pdep}\,n_{\rm act}^2$ doubles beside $B$, one GEMM over the whole
active square and a hard memory charge (`guard_m_proj`). Either is redone in
every evGW iteration.

**Check completeness.** For a complete orthonormal $\hat U$, insert
$\sum_\xi \hat U_\xi\hat U_\xi^{\mathsf T} = \mathbf 1$ between the two $B$
factors of $(pq|rs)$. The result is
$\sum_\xi B^\xi_{pq}B^\xi_{rs} = (pq|rs)$. The static screened integral then
splits into bare and dynamic parts,

$$ (pq|rs) + \sum_\xi w_\xi B^\xi_{pq}B^\xi_{rs} = \sum_\xi \lambda_\xi(0)^{-1} B^\xi_{pq}B^\xi_{rs} , $$

because $1 + w_\xi = \lambda_\xi(0)^{-1}$. A truncated $\hat U$ does not
satisfy the first identity. The code always uses the left-hand form, with the
bare part from the sum over the full auxiliary index, so it stays correct when
modes are dropped.

> **Verified equation {#eq:gw-pdep-complete}** · a complete PDEP basis reproduces the bare integrals, and the screened kernel is its weighted sum
>
> For a complete orthonormal $\hat U$,
> $\sum_\xi B^\xi_{pq}B^\xi_{rs} = (pq|rs)$, so
> $(pq|rs) + \sum_\xi w_\xi B^\xi_{pq}B^\xi_{rs} = \sum_\xi\lambda_\xi(0)^{-1}B^\xi_{pq}B^\xi_{rs}$.
> A truncated $\hat U$ does not satisfy the first identity.
>
> | | |
> |---|---|
> | Proof | `scripts/gw_self_energy_sympy.py`, claim 8 |
> | Negative control | a two-mode truncation of a three-mode exact rational basis must miss $(pq|rs)$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-gw/src/cohsex.rs::project_b_into_pdep`, `ferric-gw/src/w_pdep.rs::static_weights` |
> | Code test | `coulomb_redress_recovers_dressed_eigenvectors_and_matches_prefix_pipeline` in `crates/ferric-gw/tests/redress_recovers_dressed_eigenvectors.rs` |
>
> <!-- verified: id=gw.pdep-complete; script=scripts/gw_self_energy_sympy.py; claim=8; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-gw/src/cohsex.rs::project_b_into_pdep; rust_test=ferric-gw/tests/redress_recovers_dressed_eigenvectors.rs::coulomb_redress_recovers_dressed_eigenvectors_and_matches_prefix_pipeline; registry=gw -->

**The screened matrix element.** The self-energy of state $p$ needs, for each
state $q$ and node $k$, the dynamic interaction of the pair density
$\phi_p\phi_q$ with itself. In the mode basis that is a quadratic form:

$$ W_{pq}(iu_k) = \sum_{\xi\eta} B^\xi_{pq}\,[\tilde W_d(iu_k)]_{\xi\eta}\,B^\eta_{pq} . $$

For fixed $p$, collect $B^\xi_{pq}$ into a matrix $V$ of shape
$N_{\rm pdep}\times n_{\rm act}$. Then all $q$ at one node come from one
GEMM, $\tilde W_d(iu_k)\,V$, followed by a column-wise dot product with $V$.
The code puts the $V$ of several states $p$ side by side, so one GEMM serves
them all. This is the loop of `ferric-gw/src/sigma.rs::screened_rows_by`, which
`screened_elements_rows` calls once the memory of a batch is reserved:

<!-- excerpt: ferric-gw/src/sigma.rs::screened_rows_by -->
```rust
for k in 0..n_quad {
    let wt = w_tilde.node(k)?;
    // wv = W_k V, shape (m_modes, ncols), ncols = states in the batch * n_act
    ferric_core::linalg::par_gemm_into(1.0, &wt.view(), &v.view(), 0.0, wv.view_mut());
    drop(wt);
    col.fill(0.0); // (ncols,)
    for (v, wv) in v.rows().into_iter().zip(wv.rows()) {
        ndarray::Zip::from(&mut col)
            .and(v)
            .and(wv)
            .for_each(|c, &a, &b| *c += a * b); // one mode xi, all columns
    }
    w.column_mut(k).assign(&col);
}
```

| Code | Equation |
|---|---|
| `wt` | $\tilde W_d(iu_k)$ |
| `v` | $B^\xi_{pq}$, all $\xi$ and $q$, for the states $p$ of the batch |
| `wv` | $\sum_\eta[\tilde W_d(iu_k)]_{\xi\eta}B^\eta_{pq}$ |
| `col` | $W_{pq}(iu_k)$ for all $q$ |

## The algorithm {#screened-interaction-algorithm}

| Step | Quantity | Cost | Function |
|---|---|---|---|
| 1 | PDEP-RPA run: static modes and, at each node $u_k$, the full $\tilde W_d(iu_k)$ | chapter @sec:rpa, plus $N_{\rm pdep}^3$ per node for the inverse | `run_pdep_rpa`, `eval_inv_dielectric_matrices` |
| 2 | redress $U$ into the dressed basis of $B$ | $N_{\rm aux}^2N_{\rm pdep}$ | `redress_with_check` |
| 3 | $B^\xi_{pq}$ | $N_{\rm pdep}N_{\rm aux}n_{\rm act}^2$ | `MoB::rotate_to`, `projection` |
| 4 | per state $p$ and node $k$: $W_{pq}(iu_k) = (B^{\bullet}_{pq})^{\mathsf T}\tilde W_d(iu_k)B^{\bullet}_{pq}$ for all $q$ | one GEMM per node and batch of states, $N_{\rm pdep}^2n_{\rm act}$ per state | `screened_elements_rows` |

**Why the full matrix at every node.** Chapter @sec:rpa also computes the
per-frequency scalar eigenvalues $\lambda_\xi(iu)$ for the energy. Those live
in a $u$-dependent rotated eigenbasis, so they are valid only for
basis-invariant traces such as the RPA energy. The self-energy contracts
$\tilde W_d$ with specific $B^\xi_{pq}$ vectors in the fixed static basis, so it
needs the full matrix in that basis. The diagonal form
$\sum_\xi\big(1/\lambda_\xi(iu_k) - 1\big)$ is therefore never formed for
$\Sigma^c$.

## Options that change the equation {#screened-interaction-options-change-equation}

The only GW-specific use of PDEP is the basis $\{\hat U_\xi\}$ above.
`run_gw` and `run_u_gw` force the inverse-dielectric stack on
(`need_inv_dielectric_freq = true`, through `with_inv_dielectric`). The stack
holds one $N_{\rm pdep}^2$ matrix per frequency. When it does not fit beside $B$
in the memory budget it is kept on scratch disk and read one frequency at a time
(`ferric-rpa/src/inverse_dielectric.rs::InverseDielectric`), with the same bits.

| Option | Effect on $W$ |
|---|---|
| `trunc_thresh` | drops modes with $\lambda_\xi(0)$ within the threshold of 1, which removes their rows of $B^\xi_{pq}$ and of $\tilde W_d$; $\Sigma^x$ is unchanged because it uses the full $B$ |
| `n_quad`, `quadrature`, `u0` | the frequency grid of the $\tilde W_d$ stack; the self-energy integral is evaluated on it |
| `frozen_core` | must agree between $W$ and $\Sigma$; the CLI passes `[gw] frozen_core` to both |

**Known limits (2026-11-15).** Every external comparison in the validation
tables runs at `trunc_thresh = 0`, where the PDEP basis is the full RI
dielectric eigenbasis and $W$ is the ordinary RI $W$. Truncated GW is not
validated. The defaults are full rank too, with 28 points at $u_0 = 1.5$
(section @sec:quadratures-defaults); there the HOMO
and LUMO are held within 1 meV of the matched settings
(`g0w0_pbe_{h2o,nh3,ch2o}_defaults_within_bar`, `hf_starts_h2o_defaults_within_bar`
and `u_g0w0_uhf_oh_defaults_within_bar` in
`crates/ferric-gw/tests/validation_gw_defaults.rs`).

## Sources {#screened-interaction-sources}

| Source | What it gives |
|---|---|
| `scripts/gw_self_energy_sympy.py`, claims 1 and 8 | the proofs |
| Wilson, Gygi and Galli, *Phys. Rev. B* **78**, 113303 (2008) | PDEP |
