# Response matrices, TDA and the Casida equations {#response}

<!-- status: ready; registry: tddft -->

An excited state of a closed-shell molecule is, to first approximation, an
electron moved from an occupied orbital $i$ to a virtual orbital $a$. The
moved electron leaves a hole behind and the two attract; the other
electrons rearrange around both. So the excitation energy is the orbital
gap $\varepsilon_a - \varepsilon_i$ plus couplings between the different
$i \to a$ moves. Linear response collects those couplings in two
$d\times d$ matrices, $d = n_on_v$. $\mathbf A$ couples one excitation to
another. $\mathbf B$ couples an excitation to a de-excitation: the
perturbed ground state is not the bare reference determinant, so the field
can also take an electron from $a$ back to $i$.

The plan:

1. Write $\mathbf A$ and $\mathbf B$ in spatial orbitals (section @sec:response-matrices).
2. Derive the Casida eigenproblem from the response equations, reduce it to
   a symmetric one, and drop $\mathbf B$ to get the Tamm–Dancoff
   approximation (section @sec:response-tda-casida-reduction).
3. Solve it without forming the matrices (section @sec:response-matrix-free-solvers).

The Tamm–Dancoff approximation (TDA) solves with $\mathbf A$ alone; full
response (Casida) keeps $\mathbf B$. On an HF reference the two are CIS and
TDHF.

| Symbol | Meaning | Code name |
|---|---|---|
| $ia$ | compound index, `i * nvir + a` | `ia` |
| $\Delta_i^a$ | $\varepsilon_a - \varepsilon_i$ | the diagonal of `a`, `diag` |
| $c_J$ | Coulomb coefficient, 2 singlet, 0 triplet | `coulomb_factor` |
| $c_{\rm sr}, c_{\rm lr}, \omega$ | exact-exchange fractions and range-separation parameter | `ExchangeMix` |
| $\nu$ | frequency of a driving field | |
| $K_{ia,jb}$ | XC kernel block | added by `add_fxc_block` |
| $B^P_{pq}$ | Coulomb-metric RI tensors ($ov$, $oo$, $vv$) | `RiTensors { b_ov, .. }` |
| $\Omega_n$, $X_n$, $(X+Y)_n$ | excitation energy and amplitudes | `omega`, `amplitudes` |

| Entry point | Location |
|---|---|
| Rust | `ferric-tddft/src/tddft.rs::{run_tddft,build_a_matrix,build_b_matrix,solve_tda,solve_casida}`, `ferric-solve/src/response.rs::davidson_tda`, `ferric-solve/src/casida.rs::davidson_casida` |
| CLI | `method.kind = "tda"` or `"tddft"`, `[tddft]` section |
| Python | `run_tddft(method="tda" \| "casida")` |

## The matrices {#response-matrices}

Indices $i, j$ run over the doubly occupied and $a, b$ over the virtual
spatial orbitals of a restricted reference. The orbitals are real, so the
chemists'-notation integrals carry no complex conjugates and
$(pq|rs) = (qp|rs)$. For a singlet excitation the matrices are

$$ A_{ia,jb} = \delta_{ij}\delta_{ab}\Delta_i^a + 2(ia|jb) - c_{\rm HF}(ij|ab) + K_{ia,jb},\qquad
B_{ia,jb} = 2(ia|jb) - c_{\rm HF}(ib|ja) + K_{ia,jb}. \label{eq:td-matrices-spin-adaptation} $$

Read the terms of $\mathbf A$ one at a time.

- $\Delta_i^a = \varepsilon_a - \varepsilon_i$ is the cost of the move with
  every other electron frozen. It sits on the diagonal only.
- $2(ia|jb)$ is the Coulomb interaction of the transition densities
  $\phi_i\phi_a$ and $\phi_j\phi_b$. A singlet moves both spins together,
  so this term counts once for each spin.
- $-c_{\rm HF}(ij|ab)$ is exact exchange between the moved electron and its
  hole, weighted by the exact-exchange fraction: 1 for HF, the functional's
  global fraction for a hybrid, 0 for LDA, GGA and meta-GGA.
- $K_{ia,jb} = (ia|f_{\alpha\alpha}+f_{\alpha\beta}|jb)$ is the response of
  the exchange-correlation potential, the singlet kernel block of section
  @sec:fxc-singlet-triplet-block. It is zero for an HF reference. For an
  LDA the bracket is the integral
  $\int\phi_i\phi_a\,(f_{\alpha\alpha}+f_{\alpha\beta})\,\phi_j\phi_b\,d\mathbf r$
  with $f_{\sigma\tau} = \partial^2 e/\partial\rho_\sigma\partial\rho_\tau$;
  a GGA or meta-GGA adds the gradient and $\tau$ terms of section @sec:fxc.

Where does the 2 come from? In spin orbitals each excitation carries a spin
label, $ia\alpha$ or $ia\beta$. The Coulomb integral couples $ia\alpha$ to
$jb\alpha$ and to $jb\beta$ alike, since the Coulomb operator sees the total
density. Exchange couples only equal spins. A singlet has
$X_{ia\alpha} = X_{ia\beta}$, so its matrix is the sum of the $\alpha\alpha$
and $\alpha\beta$ blocks: the Coulomb term appears twice and the exchange
once. Section @sec:triplets does this in full and gets the triplet from the
difference.

$\mathbf B$ has the same Coulomb and kernel terms; only the exchange
integral changes. The derivation produces $(ia|bj)$ and $(ib|aj)$ in
$\mathbf B$; for real orbitals they equal $(ia|jb)$ and $(ib|ja)$. The same
block $K$ goes into both matrices.

Every integral is fitted in the Coulomb metric,
$(pq|rs) \approx \sum_P B^P_{pq}B^P_{rs}$ with
$B^P_{pq} = \sum_Q M_{PQ}(Q|pq)$, where $M^{\mathsf T}M = V^{-1}$ and
$V_{PQ} = (P|Q)$ over the auxiliary basis.
`ferric-mp2/src/rimp2.rs::metric_inverse_sqrt` returns the inverse Cholesky
factor for the Coulomb metric, and
`ferric-mp2/src/rimp2.rs::stream_dressed_mo_band` forms the MO blocks. The driver builds three of
them, $B_{ov}$, $B_{oo}$ and $B_{vv}$. The Coulomb part of both matrices is
then $2\,B_{ov}^{\mathsf T}B_{ov}$. The exchange in $\mathbf A$ is read from
$B_{oo}^{\mathsf T}B_{vv}$, and the exchange in $\mathbf B$ is the
$(ib, ja)$ element of the same $B_{ov}^{\mathsf T}B_{ov}$ that gives the
Coulomb term.

`ferric-tddft/src/tddft.rs::build_a_matrix` writes $\mathbf A$ in that
order. This is its body without the signature; `c_j` is $c_J$, 2 here:

<!-- excerpt: ferric-tddft/src/tddft.rs::build_a_matrix -->
```rust
// Diagonal: orbital energy differences
for i in 0..nocc {
    for a_idx in 0..nvir {
        let ia = i * nvir + a_idx;
        a[(ia, ia)] = eps[nocc + a_idx] - eps[i];
    }
}

// Coulomb: c_J (ia|jb) = c_J B_ovᵀ B_ov.
if c_j != 0.0 {
    let coulomb = ri.b_ov.t().dot(&ri.b_ov);
    a += &(c_j * &coulomb);
}
if mix.c_sr != 0.0 {
    subtract_exchange_a(&mut a, ri.tensors(), nocc, nvir, mix.c_sr)?;
}
if let (Some(lr), Some(dc)) = (ri.lr.as_deref(), mix.long_range()) {
    subtract_exchange_a(&mut a, lr.tensors(), nocc, nvir, dc)?;
}
```

| Lines | Term of equation @eq:td-matrices-spin-adaptation |
|---|---|
| the double loop | $\delta_{ij}\delta_{ab}\Delta_i^a$; `eps` holds occupied then virtual energies |
| `c_j * B_ovᵀ B_ov` | $2(ia|jb)$ |
| `subtract_exchange_a(.., mix.c_sr)` | $-c_{\rm HF}(ij|ab)$; for a global hybrid $c_{\rm sr} = c_{\rm HF}$ |
| the `lr` branch | the long-range exchange of a range-separated hybrid (section @sec:rsh); absent otherwise |

The kernel is not here. `ferric-tddft/src/tddft.rs::add_fxc_block` adds the
one block $K$ to $\mathbf A$ and, for Casida, to $\mathbf B$ after both are
built. In `ferric-tddft/src/tddft.rs::build_b_matrix` the exchange
subtraction reads the transposed index pair of the Coulomb product:

<!-- excerpt: ferric-tddft/src/tddft.rs::subtract_exchange_b -->
```rust
let ib = i * nvir + b_idx;
let ja = j * nvir + a_idx;
b[(ia, jb)] -= coef * k_ov[(ib, ja)];
```

Here `k_ov` is $B_{ov}^{\mathsf T}B_{ov}$, so `k_ov[(ib, ja)]` is
$(ib|ja)$. No second integral set is needed for $\mathbf B$.

> **Verified equation @eq:td-matrices-spin-adaptation** · the singlet matrices are the spin adaptation of the spin-orbital ones
>
> Symbolically, $U = \tfrac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ on
> the spin index block-diagonalizes the closed-shell spin-orbital $\mathbf A$
> and $\mathbf B$ into singlet ($c_J = 2$, kernel $f_{\alpha\alpha}+f_{\alpha\beta}$)
> and triplet ($c_J = 0$, kernel $f_{\alpha\alpha}-f_{\alpha\beta}$) blocks.
> Numerically, on a random closed-shell model with RI tensors for Coulomb and
> erf and a grid kernel, the spin-orbital $\mathbf A$ and $\mathbf B$ built
> from the textbook definition equal, after $U$, the code's singlet and
> triplet blocks for HF, a global hybrid and an RSH; and for an HF model,
> $\langle\Phi_i^a|H - E_0|\Phi_j^b\rangle$ evaluated over Jordan–Wigner
> determinants equals the spin-orbital $\mathbf A$ elementwise.
>
> | | |
> |---|---|
> | Proof | `scripts/tddft_response_sympy.py`, claims A1, B1, B2 |
> | Negative control | the runner sets the singlet `coulomb_factor` to 1 and reads $(ia|jb)$ for the $\mathbf B$ exchange (B1 fails both times) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-tddft/src/tddft.rs::{build_a_matrix,build_b_matrix,coulomb_factor}` |
> | Code test | `crates/ferric-tddft/tests/validation_tddft.rs` (against PySCF `TDA` and `TDDFT`) |
>
> <!-- verified: id=td.matrices.spin-adaptation; script=scripts/tddft_response_sympy.py; claim=B1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-tddft/src/tddft.rs::build_a_matrix; rust_test=ferric-tddft/tests/validation_tddft.rs::tda_matches_the_validated_library_tda_path; registry=tddft -->

## TDA and the Casida reduction {#response-tda-casida-reduction}

### From the response to an eigenproblem {#response-eigenproblem}

Perturb the reference with a real one-electron operator oscillating at
frequency $\nu$, with occupied–virtual elements $v_{ia}$. To first order
the density changes by amplitudes $X_{ia}$ on the $i\to a$ products and
$Y_{ia}$ on the $a\to i$ products, and linear response gives them as the
solution of

$$ \left[\begin{pmatrix}\mathbf A & \mathbf B\\ \mathbf B & \mathbf A\end{pmatrix}
- \nu\begin{pmatrix}1 & 0\\ 0 & -1\end{pmatrix}\right]\begin{pmatrix}X\\ Y\end{pmatrix}
= -\begin{pmatrix}v\\ v\end{pmatrix} . $$

For most $\nu$ this has a finite solution. It fails to have one where the
matrix on the left is singular, and there the response diverges. Setting
$v = 0$ and asking for a nonzero solution gives those frequencies:

$$ \begin{pmatrix}\mathbf A & \mathbf B\\ \mathbf B & \mathbf A\end{pmatrix}\begin{pmatrix}X\\ Y\end{pmatrix}
= \Omega\begin{pmatrix}1 & 0\\ 0 & -1\end{pmatrix}\begin{pmatrix}X\\ Y\end{pmatrix} \label{eq:response-2} $$

Equation @eq:response-2 is the Casida equation. Its positive roots $\Omega_n$ are the
excitation energies.

The matrix on the right is not the identity, so equation @eq:response-2 is not a
symmetric eigenproblem. Add and subtract its two block rows:

$$ (\mathbf A+\mathbf B)(X+Y) = \Omega(X-Y),\qquad (\mathbf A-\mathbf B)(X-Y) = \Omega(X+Y). $$

Take $X-Y = (\mathbf A+\mathbf B)(X+Y)/\Omega$ from the first, substitute it
into the second and multiply by $\Omega$:

$$ (\mathbf A-\mathbf B)(\mathbf A+\mathbf B)(X+Y) = \Omega^2(X+Y). $$

The product of two symmetric matrices is not symmetric either. When
$\mathbf A-\mathbf B$ is positive definite it has a symmetric square root
$T = (\mathbf A-\mathbf B)^{1/2}$. Write $X+Y = c\,TZ$, multiply on the
left by $T^{-1}$, and the problem becomes symmetric:

$$ T(\mathbf A+\mathbf B)T\,Z = \Omega^2 Z,\qquad T = (\mathbf A-\mathbf B)^{1/2},\qquad
(X+Y)_n = \Omega_n^{-1/2}\,TZ_n . \label{eq:td-casida-reduction} $$

The factor $c = \Omega_n^{-1/2}$ comes from the normalization. Excited states
in response theory are normalized to $|X|^2 - |Y|^2 = 1$. Expand it with the
first row-sum equation and $M = T(\mathbf A+\mathbf B)T$:

$$ |X|^2-|Y|^2 = (X+Y)^{\mathsf T}(X-Y) = \frac{(X+Y)^{\mathsf T}(\mathbf A+\mathbf B)(X+Y)}{\Omega}
= \frac{c^2\,Z^{\mathsf T}MZ}{\Omega} = c^2\,\Omega $$

for unit $Z$. So $c^2 = 1/\Omega$.

Check the scalar case, one excitation with $\mathbf A = a$ and
$\mathbf B = b$. The roots of equation @eq:response-2 are
$\pm\sqrt{(a-b)(a+b)} = \pm\sqrt{a^2 - b^2}$. With $b = 0$ the root is $a$,
the TDA value. For small $b$ it is $a - b^2/(2a)$ to second order, below
the TDA root: coupling to the de-excitation lowers the excitation energy.

`ferric-tddft/src/tddft.rs::solve_casida` builds $T$ from the
eigendecomposition of $\mathbf A-\mathbf B$, then forms the symmetric
matrix and diagonalizes it:

<!-- excerpt: ferric-tddft/src/tddft.rs::solve_casida -->
```rust
// M = (A−B)^{1/2} (A+B) (A−B)^{1/2}
let m = amb_sqrt.dot(&a_plus_b).dot(&amb_sqrt);
```

The columns it returns are $(X+Y)_n$: `amb_sqrt.dot(&z)` scaled column by
column by $1/\sqrt{\Omega_n}$.

> **Verified equation @eq:td-casida-reduction** · the Casida reduction and its normalization
>
> Symbolically, for the scalar case the eigenvalues of
> $\begin{pmatrix}a&b\\-b&-a\end{pmatrix}$ are $\pm\sqrt{(a-b)(a+b)}$ and
> $X+Y = \Omega^{-1/2}\sqrt{a-b}\,z$ gives $X^2 - Y^2 = 1$. Numerically, the
> positive eigenvalues of the full non-Hermitian matrix equal the code's
> $\Omega$, its eigenvector normalized to $X\cdot X - Y\cdot Y = 1$ gives the
> code's $X+Y$ up to sign, and the TDA roots are the $X$-block roots with
> $\mathbf B = 0$.
>
> | | |
> |---|---|
> | Proof | `scripts/tddft_response_sympy.py`, claims A3, B3, B4 |
> | Negative control | the runner scales $X+Y$ by $1/\Omega$ instead of $\Omega^{-1/2}$ in `solve_casida` (B4 fails) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-tddft/src/tddft.rs::{solve_tda,solve_casida}` |
> | Code test | `casida_matches_dense_solve` in `crates/ferric-solve/tests/casida.rs`; `crates/ferric-tddft/tests/validation_tddft.rs` |
>
> <!-- verified: id=td.casida.reduction; script=scripts/tddft_response_sympy.py; claim=B4; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-tddft/src/tddft.rs::solve_casida; rust_test=ferric-solve/tests/casida.rs::casida_matches_dense_solve; registry=tddft -->

### What the roots mean {#response-roots-meaning}

The same reduction solves the driven problem. Add and subtract its rows
and eliminate $X-Y$:

$$ \big[(\mathbf A+\mathbf B) - \nu^2(\mathbf A-\mathbf B)^{-1}\big]{(X+Y)} = -2v . $$

Put $X+Y = Tz$ and multiply on the left by $T$; this gives
$(M - \nu^2)z = -2Tv$. Expand $z$ in the eigenvectors $Z_n$ of $M$, and
use $TZ_n = \Omega_n^{1/2}(X+Y)_n$ from equation @eq:td-casida-reduction:

$$ v\cdot(X+Y) = \sum_n \frac{2\,\Omega_n\,\big(v\cdot(X+Y)_n\big)^2}{\nu^2 - \Omega_n^2} . $$

The left side is proportional to the first-order change of the expectation
value of the perturbation, and the right side writes it as a sum over
states. Each root contributes a pole at $\nu = \pm\Omega_n$, with a
weight set by how strongly the perturbation couples to $(X+Y)_n$. When $v$
is a dipole operator, the weight is set by the transition dipole of
section @sec:oscillator-strengths. At $\nu = 0$ the sum is
$-2\,v^{\mathsf T}(\mathbf A+\mathbf B)^{-1}v$, the static response. At
canonical orbitals $\mathbf A + \mathbf B$ is the RHF Hessian product
$\mathbf H$ of section @sec:second-order-orbital-gradient-hessian, with the
same $4(ai|bj)$ and exchange terms. That section stores a quarter of the
true derivative, so the second derivative of the energy along a real
rotation $\kappa$ is $4\,\kappa^{\mathsf T}(\mathbf A+\mathbf B)\kappa$.

The positive-definiteness conditions have a meaning too. $T$ is symmetric
and invertible, so $M = T(\mathbf A+\mathbf B)T$ is congruent to
$\mathbf A+\mathbf B$, and by Sylvester's law of inertia the two have the
same number of negative eigenvalues. A negative $\Omega^2$ therefore means
$\mathbf A+\mathbf B$ has a negative eigenvalue: the reference is a saddle
point of the energy, the instability that section @sec:stability detects. ferric
treats both cases as errors. A negative eigenvalue of
$\mathbf A-\mathbf B$, or an $\Omega^2$ below $-10^{-10}$ Ha$^2$, is an
instability of the reference, and the run stops; the root is not clamped
to zero. The other cut is on $\Omega$ itself. The dense Casida path maps
an $\Omega^2$ between $-10^{-10}$ Ha$^2$ and 0 to $\Omega = 0$, and both
solvers return the lowest `n_roots` values of $\Omega$ above $10^{-10}$ Ha,
in ascending order (`ferric-tddft/src/tddft.rs::lowest_positive_roots`).
A root with $\Omega \le 10^{-10}$ Ha, a zero mode of the reference, is
dropped from the list without an error.

### The Tamm–Dancoff approximation {#response-tamm-dancoff}

Set $\mathbf B = 0$. Equation @eq:response-2 splits into $\mathbf AX = \Omega X$ and
$\mathbf AY = -\Omega Y$, and the excitation block is the Hermitian
eigenproblem

$$ \mathbf A\,X_n = \Omega_n X_n,\qquad X_n^{\mathsf T}X_n = 1 . $$

`ferric-tddft/src/tddft.rs::solve_tda` diagonalizes the dense $\mathbf A$.
For an HF reference ($c_{\rm HF} = 1$, $K = 0$), $\mathbf A$ is the CIS
Hamiltonian minus the reference energy, and TDA is CIS.

TDA drops the de-excitation coupling. It is cheaper, one symmetric
diagonalization in place of two, and it never needs $\mathbf A-\mathbf B$ to
be positive definite, so it runs on references where Casida fails. The
cost is the $\mathbf B$ shift of each root, $-b^2/(2a)$ in the scalar case.

An eigenvalue of $\mathbf A$ can be negative. Since
$\mathbf A = \tfrac12[(\mathbf A+\mathbf B)+(\mathbf A-\mathbf B)]$, one of the two
stability matrices then has a negative eigenvalue, and the reference is not a
minimum. ferric returns the lowest `n_roots` eigenvalues above $10^{-10}$ Ha and
reports the others in `TddftResult.nonpositive_roots` with a warning.

TDA and Casida side by side for water / 6-31G, from the `589b50832` build,
at HF (CIS and TDHF), PBE and B3LYP. Every Casida root lies below its TDA
partner, by 0.003 to 0.09 eV. At B3LYP the second and third roots change
order between the two: the bright one ($f \approx 0.1$) is the third TDA
root and the second Casida root. The printed difference subtracts roots by
index, so for those two lines it compares different states. Paired by
state, the dark root moves by $-0.005$ eV and the bright one by $-0.081$
eV.

The snippets fit the response integrals in `cc-pvdz-ri`, an MP2 fitting
set. Nothing ties the auxiliary basis to the family of the orbital basis;
the CLI uses `cc-pvdz-rifit` (the same set) when `[mp2] auxbasis` is
unset.

```python
import ferric

HA_TO_EV = 27.211386245988
mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("6-31g")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

for functional in (None, "PBE", "B3LYP"):
    tda = ferric.run_tddft(mol, bs, aux, functional=functional, n_roots=5, method="tda")
    cas = ferric.run_tddft(mol, bs, aux, functional=functional, n_roots=5, method="casida")
    label = functional or "HF (CIS / TDHF)"
    print(label)
    for n in range(5):
        e_t = tda.excitation_energies[n] * HA_TO_EV
        e_c = cas.excitation_energies[n] * HA_TO_EV
        print(f"  root {n + 1}: TDA {e_t:9.5f} eV  Casida {e_c:9.5f} eV  "
              f"Casida - TDA {e_c - e_t:+.5f} eV  "
              f"f(TDA) {tda.oscillator_strengths[n]:.5f}  f(Casida) {cas.oscillator_strengths[n]:.5f}")
```

```text
HF (CIS / TDHF)
  root 1: TDA   9.40529 eV  Casida   9.34854 eV  Casida - TDA -0.05675 eV  f(TDA) 0.01503  f(Casida) 0.01456
  root 2: TDA  11.34728 eV  Casida  11.27372 eV  Casida - TDA -0.07356 eV  f(TDA) 0.00000  f(Casida) 0.00000
  root 3: TDA  11.87564 eV  Casida  11.79286 eV  Casida - TDA -0.08277 eV  f(TDA) 0.12122  f(Casida) 0.11301
  root 4: TDA  13.95825 eV  Casida  13.86799 eV  Casida - TDA -0.09026 eV  f(TDA) 0.10455  f(Casida) 0.09618
  root 5: TDA  15.50651 eV  Casida  15.45368 eV  Casida - TDA -0.05283 eV  f(TDA) 0.47123  f(Casida) 0.44163
PBE
  root 1: TDA   7.53950 eV  Casida   7.51906 eV  Casida - TDA -0.02044 eV  f(TDA) 0.01227  f(Casida) 0.01164
  root 2: TDA   9.68326 eV  Casida   9.59501 eV  Casida - TDA -0.08825 eV  f(TDA) 0.10769  f(Casida) 0.09779
  root 3: TDA   9.73256 eV  Casida   9.72987 eV  Casida - TDA -0.00270 eV  f(TDA) 0.00000  f(Casida) 0.00000
  root 4: TDA  12.22189 eV  Casida  12.15415 eV  Casida - TDA -0.06774 eV  f(TDA) 0.09875  f(Casida) 0.09006
  root 5: TDA  14.72545 eV  Casida  14.64695 eV  Casida - TDA -0.07851 eV  f(TDA) 0.45631  f(Casida) 0.39791
B3LYP
  root 1: TDA   7.82610 eV  Casida   7.80519 eV  Casida - TDA -0.02090 eV  f(TDA) 0.01221  f(Casida) 0.01157
  root 2: TDA   9.95555 eV  Casida   9.93123 eV  Casida - TDA -0.02432 eV  f(TDA) 0.00000  f(Casida) 0.09675
  root 3: TDA  10.01225 eV  Casida   9.95087 eV  Casida - TDA -0.06139 eV  f(TDA) 0.10640  f(Casida) 0.00000
  root 4: TDA  12.45036 eV  Casida  12.39400 eV  Casida - TDA -0.05636 eV  f(TDA) 0.09492  f(Casida) 0.08685
  root 5: TDA  14.80836 eV  Casida  14.74155 eV  Casida - TDA -0.06682 eV  f(TDA) 0.46594  f(Casida) 0.41112
```

## The matrix-free solvers {#response-matrix-free-solvers}

The dense path holds $\mathbf A$, $\mathbf B$, $\mathbf A\pm\mathbf B$, $T$
and $M$, all $d\times d$ with $d = n_on_v$. Memory grows as $N^4$ and each
`eigh` as $N^6$; Casida performs two. Before it allocates, the memory plan
counts the co-resident $d^2$ matrices and the RI tensors, and a run over
budget is an error.

The Davidson solvers (`ferric-solve/src/response.rs` for TDA,
`ferric-solve/src/casida.rs` for Casida) hold only a subspace. They need products by $\mathbf A$ (TDA) or by
$\mathbf A\pm\mathbf B$ (Casida), which `matvec.rs` supplies for a closed
shell and the unrestricted operator for an open shell (section @sec:unrestricted). The
preconditioner is the diagonal $D_{ia} = \Delta_i^a$.

`TddftSolver::Auto` keeps the dense path when $d \le 200$
(`ferric-tddft/src/tddft.rs::AUTO_DENSE_MAX_DIM`) or $4n_{\rm roots} \ge d$, and runs Davidson
otherwise. The settings `dense` and `davidson` force one.

### TDA {#response-davidson-tda}

Rayleigh–Ritz on an orthonormal subspace $V$ diagonalizes
$H = V^{\mathsf T}\mathbf AV$ and gives Ritz pairs $(\theta, x = Vy)$ with
residual $r = \mathbf Ax - \theta x$. The correction added to the subspace
is Olsen's,

$$ t = Pr - \epsilon Px,\qquad P = (\theta - D)^{-1},\qquad \epsilon = \frac{x^{\mathsf T}Pr}{x^{\mathsf T}Px}, \label{eq:response-4} $$

with $\epsilon$ chosen so that
$x^{\mathsf T}t = x^{\mathsf T}Pr - \epsilon\,x^{\mathsf T}Px = 0$.

Why not the plain $Pr$? Where $\mathbf A$ is close to diagonal on the
support of $x$, $\mathbf Ax \approx Dx$, so $r \approx (D - \theta)x$ and
$Pr = (\theta - D)^{-1}r \approx -x$. The new direction is then almost the
Ritz vector the subspace already holds, and the solver stalls. Removing the
$x$ part first keeps the step in the complement. `ferric-solve/src/precond.rs::olsen_correction` is the
equation:

<!-- excerpt: ferric-solve/src/precond.rs::olsen_correction -->
```rust
let mut px = x.to_vec();
zip_apply(r, diag, |t, d| *t /= floored(theta - d));
zip_apply(&mut px, diag, |t, d| *t /= floored(theta - d));
let den = LaneDot::dot(x, &px);
let eps = LaneDot::dot(x, r) / den;
if den.is_finite() && den != 0.0 && eps.is_finite() {
    zip_apply(r, &px, |t, p| *t -= eps * p);
```

`r` holds $r$ on entry, $Pr$ after the second line and $t$ at the end.
`floored` keeps $|\theta - D|$ at least `PRECOND_FLOOR`, and
$\epsilon$ is skipped when $x^{\mathsf T}Px$ is not finite or vanishes.

> **Verified equation {#eq:td-davidson-olsen}** · Olsen's correction is orthogonal to the Ritz vector
>
> $t = Pr - \epsilon Px$ with $\epsilon = x^{\mathsf T}Pr/x^{\mathsf T}Px$ has $x^{\mathsf T}t = 0$.
>
> | | |
> |---|---|
> | Proof | `scripts/tddft_response_sympy.py`, claim olsen |
> | Negative control | the plain $Pr$ has a component along $x$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-solve/src/precond.rs::olsen_correction` |
> | Code test | `tda_matches_dense_eigh` in `crates/ferric-solve/tests/response.rs` |
>
> <!-- verified: id=td.davidson.olsen; script=scripts/tddft_response_sympy.py; claim=olsen; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-solve/src/precond.rs::olsen_correction; rust_test=ferric-solve/tests/response.rs::tda_matches_dense_eigh; registry=tddft -->

### Casida {#response-davidson-casida}

One subspace $V$ carries both $X+Y$ and $X-Y$. Project the two products,
$M_\pm = V^{\mathsf T}(\mathbf A\pm\mathbf B)V$, and write the subspace
coefficients of $X+Y$ and $X-Y$ as $u$ and $v$. The Galerkin conditions are
the two row-sum equations of section @sec:response-tda-casida-reduction in the subspace,
$M_+u = \Omega v$ and $M_-v = \Omega u$, so $M_-M_+u = \Omega^2u$. Put
$L = M_-^{1/2}$ and $u = Lz$ to get the subspace image of equation @eq:td-casida-reduction,

$$ LM_+L\,z = \Omega^2z,\qquad u = \Omega^{-1/2}Lz,\qquad v = M_+u/\Omega . \label{eq:response-5} $$

For unit $z$,
$u^{\mathsf T}v = z^{\mathsf T}LM_+Lz/\Omega^2 = 1$, which is the
normalization $(X+Y)\cdot(X-Y) = 1$ of section @sec:response-tda-casida-reduction. In
`ferric-solve/src/casida.rs::casida_ritz`:

<!-- excerpt: ferric-solve/src/casida.rs::casida_ritz -->
```rust
let om = omega_sq[j].sqrt();
let u = half.dot(&z.column(j)) / om.sqrt();
let v = plus.dot(&u) / om;
```

`half` is $L$ and `plus` is $M_+$. A non-positive eigenvalue of $M_-$ or a
negative $\Omega^2$ is an RPA instability and an error, as on the dense
path.

> **Verified equation {#eq:td-davidson-casida-ritz}** · the Casida subspace solution
>
> $u = \Omega^{-1/2}Lz$ and $v = M_+u/\Omega$ with $LM_+Lz = \Omega^2z$ and $|z| = 1$ satisfy $M_+u = \Omega v$, $M_-v = \Omega u$ and $u^{\mathsf T}v = 1$; on the full space $\Omega$ are the positive roots of $\begin{pmatrix}\mathbf A&\mathbf B\\-\mathbf B&-\mathbf A\end{pmatrix}$ and $u = X+Y$.
>
> | | |
> |---|---|
> | Proof | `scripts/tddft_response_sympy.py`, claim casidaritz |
> | Negative control | scaling $u$ by $1/\Omega$ instead of $\Omega^{-1/2}$ fails (recorded mutation) |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-solve/src/casida.rs::casida_ritz` |
> | Code test | `casida_matches_dense_solve` in `crates/ferric-solve/tests/casida.rs` |
>
> <!-- verified: id=td.davidson.casida-ritz; script=scripts/tddft_response_sympy.py; claim=casidaritz; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-solve/src/casida.rs::casida_ritz; rust_test=ferric-solve/tests/casida.rs::casida_matches_dense_solve; registry=tddft -->

The residuals are the two row-sum equations,

$$ r_+ = (\mathbf A+\mathbf B)(X+Y) - \Omega(X-Y),\qquad
r_- = (\mathbf A-\mathbf B)(X-Y) - \Omega(X+Y), $$

and the reported residual is
$\sqrt{(\lVert r_+\rVert^2 + \lVert r_-\rVert^2)/2}$. That is the residual of
equation @eq:response-2 itself: its $X$ and $Y$ rows are $r_X = (r_+ + r_-)/2$ and
$r_Y = (r_+ - r_-)/2$, and
$\lVert r_X\rVert^2 + \lVert r_Y\rVert^2 = (\lVert r_+\rVert^2 + \lVert r_-\rVert^2)/2$.
The corrections solve the per-element model
$\begin{pmatrix}D & -\Omega\\ -\Omega & D\end{pmatrix}\delta = -r$ with the
Olsen projection against $q = (X-Y;\,X+Y)$
(`ferric-solve/src/casida.rs::casida_correction`), and both
$\delta_+$ and $\delta_-$ join the subspace.

### Guesses and stopping {#response-guesses-stopping}

The guesses are unit vectors on the lowest
$\max(2n_{\rm roots}, n_{\rm roots}+8)$ diagonal elements, extended over any
element tied with the last within $10^{-8}$ Ha, so a degenerate pair is
never split. Each guess gets a small deterministic dense part so that the
subspace reaches every point-group irrep
(`ferric-core/src/davidson.rs::{guess_indices,guess_vectors}`). The targets are the lowest $n_{\rm roots}$ Ritz values
above $10^{-10}$ Ha, the dense path's cut.

| Setting | Default |
|---|---|
| guesses | lowest $\max(2n_{\rm roots}, n_{\rm roots}+8)$ diagonal elements, plus any tied with the last, each with a small dense part |
| `conv_tol` | $10^{-6}$ on the residual norm |
| `max_iter` | 100; an unconverged root is an error |
| subspace before collapse | $\max(n_{\rm guess} + 10n_{\rm roots}, 50)$ |

The two boxes above prove the algebra of the correction and of the
subspace solution. Whether the solvers converge to the right roots is
tested against the dense solve: `tda_matches_dense_eigh` and
`root_in_a_block_no_start_vector_touches_is_found` in
`crates/ferric-solve/tests/response.rs` for TDA, and
`casida_matches_dense_solve`, `root_in_a_block_no_guess_touches_is_found`,
`unconverged_root_is_an_error` and
`non_positive_a_minus_b_is_an_rpa_instability` in
`crates/ferric-solve/tests/casida.rs` for Casida. The range-separated, triplet and
open-shell validation tests run both solvers against PySCF.

## Fixed external charges {#response-external-charges}

A dye bound in an RNA pocket, or a snapshot of a solvated molecule, sits in
the electrostatic field of its surroundings. Represent the surroundings by
fixed classical charges $q_K$ at $\mathbf R_K$. The field polarizes the
ground-state orbitals and moves the excitation energies: the
electrochromic shift. How much of the response problem changes?

The charges add one operator to the core Hamiltonian,

$$ h'_{\mu\nu} = h_{\mu\nu} + \sum_K q_K\,\langle\mu|\,\frac{-\operatorname{erf}(|\mathbf r-\mathbf R_K|/w_K)}{|\mathbf r-\mathbf R_K|}\,|\nu\rangle, \label{eq:td-external-hcore} $$

with $w_K \to 0$ for a point charge ($\operatorname{erf} \to 1$) and
$w_K > 0$ for a Gaussian-smeared charge of density
$q_K(\pi w_K^2)^{-3/2}e^{-|\mathbf r-\mathbf R_K|^2/w_K^2}$. The reference
SCF converges $F[D] = h' + G[D] + V_{\rm xc}[D]$ with it.

$\mathbf A$ and $\mathbf B$ are the orbital-energy differences plus the
derivative of the Fock matrix with respect to the density:
$A_{ia,jb} = \delta_{ij}\delta_{ab}\Delta_i^a + \partial F_{ia}/\partial P_{jb}$.
The operator in (@eq:td-external-hcore) does not depend on $D$, so its
derivative is zero. The Coulomb, exchange and kernel terms of
(@eq:td-matrices-spin-adaptation) keep their form. The charges reach the
roots through two places only: $\Delta_i^a$, and the orbitals in which every
integral of $\mathbf A$ and $\mathbf B$ is written. The transition dipoles
$\langle i|\mathbf r|a\rangle$ stay origin-independent, since $i$ and $a$ are
still orthogonal.

The code therefore changes nothing in the response.
`ferric-scf/src/x2c.rs::reference_hcore` folds `RhfConfig::external_potential`
into the core Hamiltonian through
`ferric-integrals/src/oneelectron.rs::hcore_ecp_with_external`, once, before
the SCF loop (`ferric-scf/src/driver.rs::prepare`), for RHF, RKS, UHF and UKS
alike. `run_tddft` reads only the converged orbitals and orbital energies.
The XC grid stays atom-centred; the charges carry no grid points, on either
side of the validation.

Two consequences follow. First, an absent potential, an empty one and one
of zero charges give the same roots bit for bit. Second, the model has no
environment response: the charges do not polarize when the molecule is
excited. A polarizable embedding or a continuum solvent adds an
environment term to $\mathbf A$ and $\mathbf B$, and neither is built here.

The Python keywords are `run_tddft(point_charges=, smeared_charges=)`, in
Bohr, the tuples of `run_rhf`. The CLI reads the `[external_potential]`
section or the MM charges of `[qmmm]` into the same reference SCF. The
anchors are `crates/ferric-tddft/tests/validation_tddft_embedded.rs` against
PySCF `qmmm.mm_charge`.

## Running it {#response-running-it}

The CLI kinds are `tda` and `tddft` (Casida). The functional goes in the
`[tddft]` section, and the reference SCF is converged with it. From
`examples/water-tddft-cam-b3lyp-triplet.toml`:

```toml
# Lowest five triplet Casida roots of water on a CAM-B3LYP reference.
# The long-range exchange uses an erf-metric RI tensor set.
[molecule]
xyz = "testdata/molecules/water.xyz"

[basis]
name = "6-31g"

[method]
kind = "tddft"

[tddft]
n_roots = 5
xc = "HYB_GGA_XC_CAM_B3LYP"
spin = "triplet"
```

`examples/water-tda.toml` (CIS), `examples/water-tddft-pbe.toml` and
`examples/nh2-tddft-uks.toml` (an open-shell UKS reference, chosen by
`multiplicity = 2`) are the other three. The keys of `[tddft]`
(`ferric-cli/src/config.rs::TddftCfg`), with their Python equivalents in
`run_tddft`:

| Key | Python | Default | Meaning |
|---|---|---|---|
| `n_roots` | `n_roots` | 3 | number of roots |
| `xc` | `functional` | absent: HF reference (CIS or TDHF) | reference functional; sets the exact exchange and the kernel (section @sec:kernel) |
| `c_hf` | none | the functional's fraction | override of a global hybrid's exact-exchange fraction; refused on HF and on range-separated hybrids |
| `solver` | `solver` | `"auto"` | `"dense"`, `"davidson"` or `"auto"` (dense for $d \le 200$) |
| `spin` | `spin` | `"singlet"` | `"singlet"` or `"triplet"` (section @sec:triplets) |
| method kind | `method` | `"tda"` in Python | `tda` or `tddft` in the CLI; `"tda"` or `"casida"` in Python |
| multiplicity | `reference` | `"auto"` | a multiplicity above 1 runs the unrestricted problem (section @sec:unrestricted); Python can also force `"unrestricted"` on a closed shell |

Elsewhere in the configuration: the auxiliary basis is `[mp2] auxbasis`
(default `cc-pvdz-rifit`), the grid is the `[dft]` grid keys (the Python
`grid_*` arguments), and `[memory] budget_gb` bounds the dense matrices.
The Davidson settings (`conv_tol` $10^{-6}$, `max_iter` 100) are library
defaults, `DavidsonSettings`, with no CLI or Python key.

## Numerical anchors {#response-numerical-anchors}

From `site/src/reference/validation.md`, "TDA and Casida TDDFT excitation energies".

| Quantity | Value | Test |
|---|---|---|
| lowest five roots vs PySCF, HF | $\le 2\times10^{-6}$ eV | `water_631g_hf`, `water_augdz_hf`, `h2co_631g_hf` and the other HF cases in `crates/ferric-tddft/tests/validation_tddft.rs` |
| LDA, PBE | $\le 1.2\times10^{-5}$ eV | `water_631g_lda`, `water_631g_pbe` and the other LDA and PBE cases, same file |
| B3LYP, default pruned grid (grid error) | $\le 8.1\times10^{-4}$ eV | `water_631g_b3lyp`, `water_augdz_b3lyp` and the other B3LYP cases |
| B3LYP, the reference's flat grid | $\le 2.8\times10^{-6}$ eV | `water_augdz_b3lyp_same_grid_tda_keeps_the_density_tail`, `h2co_augdz_b3lyp_same_grid_tda_keeps_the_density_tail` |
| r2SCAN, water/6-31G, flat 75 × 110 grid on both sides (implementation error at a fixed grid) | $2.1\times10^{-6}$ eV | `water_631g_r2scan` |
| hybrid meta-GGAs TPSSh and M06-2X, water/6-31G, flat 75 × 110 grid | below the file's bar, $10^{-3}$ eV | `water_631g_tpssh`, `water_631g_m062x` |

The test names are generated by the `validation_case!` macro of that file;
each calls `check_case` for one molecule, basis and functional.

The B3LYP rows differ by grid alone; section @sec:kernel-grid-sensitivity explains why.

Two more anchors sit inside the library. `ferric-gw/src/tddft.rs::run_tda_dft`
is an earlier, library-only implementation of closed-shell singlet TDA,
written before this crate and validated against PySCF on its own. It shares
the kernel block and nothing else, so it is kept as an independent
construction: `tda_matches_the_validated_library_tda_path` requires the two
to agree, and with $K = 0$ and $c_{\rm HF} = 1$ both reduce to CIS. The prototype
`scripts/proto_tddft.py` builds the TDA and Casida matrices by hand from
PySCF integrals and compares them with PySCF `tdscf` on water/cc-pVDZ.

## Sources {#response-sources}

| Source | What it gives |
|---|---|
| section @sec:fxc-linearized-potential | the kernel block $K$ (section @sec:fxc) |
| M. E. Casida, in *Recent Advances in Density Functional Methods, Part I*, ed. D. P. Chong (World Scientific, 1995), p. 155 | the linear-response equations and the $(\mathbf A-\mathbf B)^{1/2}(\mathbf A+\mathbf B)(\mathbf A-\mathbf B)^{1/2}$ form |
| R. Bauernschmitt and R. Ahlrichs, *Chem. Phys. Lett.* **256**, 454 (1996) | the adiabatic TDDFT working equations with hybrid functionals |
| S. Hirata and M. Head-Gordon, *Chem. Phys. Lett.* **314**, 291 (1999) | the Tamm–Dancoff approximation in TDDFT |
| R. E. Stratmann, G. E. Scuseria and M. J. Frisch, *J. Chem. Phys.* **109**, 8218 (1998) | the Davidson solver for the Casida problem |
| E. R. Davidson, *J. Comput. Phys.* **17**, 87 (1975) | the subspace method |
| J. Olsen, P. Jørgensen and J. Simons, *Chem. Phys. Lett.* **169**, 463 (1990) | the correction vector of equation @eq:td-davidson-olsen |
