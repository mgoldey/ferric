# The Laplace form of $\chi_0$ {#laplace-ao-chi0}

<!-- status: ready; registry: pdep-rpa, rpa-laplace -->

The response kernel $\Delta/(u^2 + \Delta^2)$ in (@eq:pdep-1) couples every
occupied-virtual pair to the frequency through the gap
$\Delta_i^a = \varepsilon_a - \varepsilon_i$, which depends on $i$ and $a$
together. Written as an integral over imaginary time, the kernel factors
into a piece for $i$ times a piece for $a$. That separation is the first step
towards an atomic-orbital, reduced-scaling $\chi_0$, the same step Laplace
MP2 takes for its denominator (section @sec:laplace-mp2). ferric has the
molecular-orbital half of that construction, which costs what the dense form
does. The AO half, where the scaling would change, is not built. The backend has no row in the
validation table and is not graded: its anchors (section
@sec:laplace-ao-chi0-numerical-anchors) are test tolerances of
$5\times10^{-3}$ relative and $5\times10^{-4}$ Ha.

The plan: the Laplace form of the kernel and the dielectric built from it
(@sec:laplace-ao-chi0-laplace-form-kernel), the choice of the frequency grid for it
(@sec:laplace-ao-chi0-grid), the requirements the code enforces
(@sec:laplace-ao-chi0-requirements-code-enforces), then anchors and sources.

| Symbol | Meaning | Code name |
|---|---|---|
| $t_l, w_l$ | minimax-Laplace nodes and weights for $1/x$ on the gap range | `LaplaceQuadrature` |
| $t_{\max}$ | largest Laplace node | `t_max` |
| $n_{\mathrm L}$ | number of Laplace nodes | |
| $u$ | imaginary frequency | `omega` |
| $n$ | number of imaginary-frequency nodes (section @sec:quadratures) | `n_points` |

| Entry point | Location |
|---|---|
| Rust, Laplace $\chi_0$ | `ferric-rpa/src/laplace_chi0.rs::{dielectric_matrix_laplace,dielectric_matrix_laplace_into,build_laplace_for_gaps}`, selected by `Chi0Backend::Laplace` |
| Python | `run_laplace_rpa`, `run_rpa(route="laplace:N")`, `run_u_rpa(route="laplace:N")`; `run_pdep_rpa(chi0_backend="laplace:N")` |
| CLI | `[mp2] rpa_route = "laplace:N"` with `method.kind = "drpa"` |

## The Laplace form of the kernel {#laplace-ao-chi0-laplace-form-kernel}

For $\Delta > 0$, integrate $e^{-(\Delta + iu)t}$ over $t \in [0, \infty)$:
the result is $1/(\Delta + iu)$. Its real part is
$\Delta/(u^2 + \Delta^2)$, and the real part of $e^{-iut}$ is $\cos(ut)$. So

$$ \frac{\Delta}{u^2 + \Delta^2} = \int_0^\infty e^{-\Delta t}\cos(ut)\,dt \approx \sum_l w_l\cos(ut_l)\,e^{-t_l\Delta} . \label{eq:laplace-ao-chi0-1} $$

Split each exponential in half, $e^{-t\Delta} = (e^{-t\Delta/2})^2$, and give
one half to each side of the product. The projected dielectric matrix of
(@eq:pdep-4) becomes a sum of symmetric terms, one per Laplace node:

$$ \tilde{\boldsymbol\varepsilon}_U(iu) - \mathbf 1 \approx \sum_l 4w_l\cos(ut_l)\;\mathbf X^{(l)}\mathbf X^{(l)\mathsf T}, \qquad X^{(l)}_{\xi,ia} = Y_{\xi,ia}\,e^{-t_l\Delta_i^a/2} . \label{eq:rpa-chi0-laplace} $$

**The nodes.** They are the minimax-Laplace nodes for $1/x$ on
$[\Delta_{\min}, \Delta_{\max}]$, the same tables as Laplace MP2 scaled by
$1/\Delta_{\min}$, with $n_{\mathrm L} \in \{3, 5, 7\}$. Why the scaling works: the table
gives $r^{\mathrm{tab}}(y) \approx 1/y$ on $[1, R]$. Put
$r(x) = r^{\mathrm{tab}}(x/\Delta_{\min})/\Delta_{\min}$, which is the table
with $t_l = t_l^{\mathrm{tab}}/\Delta_{\min}$ and
$w_l = w_l^{\mathrm{tab}}/\Delta_{\min}$. Then
$r(x) \approx (\Delta_{\min}/x)/\Delta_{\min} = 1/x$ on
$[\Delta_{\min}, R\,\Delta_{\min}]$, with the table's relative error. Here
$R = \Delta_{\max}/\Delta_{\min}$ and there is one gap per pair, so no
factor 2 as in Laplace MP2.

`build_laplace_for_gaps` takes the gap range from the orbital energies,

$$ \Delta_{\min} = \varepsilon_{\mathrm{LUMO}} - \varepsilon_{\mathrm{HOMO}}, \qquad \Delta_{\max} = \max_a\varepsilon_a - \min_i\varepsilon_i , $$

and takes the first table entry with $R_{\mathrm{tab}} \ge R$. A change of entry
changes the approximation, by up to $10^{-3}$ Ha in the energy with 3 nodes, so it is
spread out: for $R$ between $R_{\mathrm{tab}}/1.5$ and $R_{\mathrm{tab}}$ the kernel is
mixed with that of the next entry, up to all of it, with the smoothstep below in
$\ln R$. An $R$ more than 1% beyond the last entry of the table is an error, as is an
untabulated $n_{\mathrm L}$.

**What the code computes.** The coded sum is
$\operatorname{Re}r(\Delta + iu)$ with $r(x) = \sum_lw_le^{-t_lx} \approx 1/x$:
the $1/x$ approximant at a complex argument, not a quadrature of the cosine
integral. Expand $e^{-t_l(\Delta + iu)} = e^{-t_l\Delta}\big(\cos(ut_l) - i\sin(ut_l)\big)$
and take the real part: the result is the sum in (@eq:laplace-ao-chi0-1). It is the
minimax approximant at $u = 0$ and is not controlled at large $u\,t_l$, where
the cosine oscillates across the nodes. So the code fades from the node sum to the
dense kernel as $u\,t_{\max}$ goes from $\pi/4$ to $\pi/2$:

$$ k(\Delta, u) = (1 - f)\sum_l w_l\cos(ut_l)\,e^{-t_l\Delta} + f\,\frac{\Delta}{u^2 + \Delta^2}, \qquad f = S\!\left(\frac{u\,t_{\max} - \pi/4}{\pi/4}\right), $$

with $S(x) = x^3(10 - 15x + 6x^2)$ clamped to $[0, 1]$, whose first two derivatives
vanish at both ends. A sharp change at $\pi/2$ would put a step in the energy as atoms
move, because $t_{\max}$ follows the smallest gap. Wherever the node sum has weight,
every $u\,t_l \le \pi/2$, so $k \ge 0$.

The nodes are summed per pair first, $s_{ia}^2 = 4\,k(\Delta_i^a, u)$, and one product
then gives $\mathbf 1 + \mathbf Y\operatorname{diag}(s^2)\mathbf Y^{\mathsf T}$, as in the dense
path. The core of `ferric-rpa/src/laplace_chi0.rs::LaplaceKernel`, for one table:

```rust
let t_max = q.points.iter().copied().fold(0.0_f64, f64::max);
let dense = smoothstep((omega * t_max - FRAC_PI_4) / (FRAC_PI_2 - FRAC_PI_4)); // f
if dense >= 1.0 {
    return exact;                                                             // Δ/(u² + Δ²)
}
let nodes = q.points.iter().zip(&q.weights);
let sum: f64 = nodes
    .map(|(&t, &w)| w * (omega * t).cos() * (-t * e).exp())                   // w cos(u t) e^{−tΔ}
    .sum();
dense * exact + (1.0 - dense) * sum
```

**Open shell** (`dielectric_matrix_laplace_unrestricted`). Each spin gets its own
nodes on its own gap range. The per-spin prefactor is 2, the pole pair alone, as in
(@eq:open-shell-dielectric-1):

$$ \mathbf V^{\mathsf T}\tilde{\boldsymbol\varepsilon}^{\mathrm u}(iu)\mathbf V = \mathbf 1 + \sum_\sigma\mathbf Y^{\sigma}\operatorname{diag}\big(2k_\sigma(\Delta^\sigma, u)\big)\mathbf Y^{\sigma\mathsf T} . $$

An empty $\beta$ channel (no $\beta$ occupied orbital) contributes nothing. With
identical channels the two prefactors 2 sum to the closed-shell 4.

**Where it is used.** In `run_pdep_rpa` the Laplace kernel enters the
frequency loop (`ferric-rpa/src/energy.rs::eval_eigenvalues_at_frequencies_laplace`,
the eigenvalues of the projected matrix at each node) and the static
eigensolve, `Dense` or `Projected`. With the Boys-screened $\chi_0$ the static
eigensolve builds $\tilde{\boldsymbol\varepsilon}(0)$ from the screened tiles
instead. In `run_u_pdep_rpa` the Laplace kernel enters both the
static eigensolve and the frequency loop. The closed-shell inverse-dielectric
stack is built only on the dense backend.

**Where the factorization leads.** In this molecular-orbital form nothing is
saved: the cost is that of the dense path. The point of the form is
that $e^{-t\Delta_i^a} = e^{t\varepsilon_i}e^{-t\varepsilon_a}$ factorizes, so
a sum over $ia$ can be carried as two pseudo-densities
$\underline P_{\mu\nu}(t) = \sum_i C_{\mu i}e^{t\varepsilon_i}C_{\nu i}$ and
$\overline P_{\mu\nu}(t) = \sum_a C_{\mu a}e^{-t\varepsilon_a}C_{\nu a}$, which
are sparse for large molecules (Kaltak, Klimeš and Kresse, J. Chem. Theory
Comput. 10, 2498 (2014)). The formulation reaches $\mathcal O(N^3)$ only
with that AO sparsity (atom-pair cutoffs on the orbital coefficients through
local orbitals), which is not built.

> **Verified equation @eq:rpa-chi0-laplace** · the Laplace dielectric
>
> (@eq:laplace-ao-chi0-1) symbolically; the coded dielectric equals
> $\mathbf 1 + 4Y\operatorname{diag}(\operatorname{Re}r(\Delta + iu))Y^{\mathsf T}$
> to rounding, and at $u = 0$ it differs from the dense dielectric by exactly
> $4Y\operatorname{diag}(r(\Delta) - 1/\Delta)Y^{\mathsf T}$; the kernel error is
> bounded by the minimax table's on $[1, R]$; above $u\,t_{\max} = \pi/2$ the
> result is the dense dielectric, up to $\pi/4$ it is the node sum, and $S$ joins them
> with two continuous derivatives. The proof does not bound the energy error; that is
> the Rust test below.
>
> | | |
> |---|---|
> | Proof | `scripts/rpa_laplace_chi0_sympy.py`, claims L1 (identity), L2 (gap scaling), L3 (dielectric), L4 (kernel error), L5 (fade), L6 (open-shell prefactor) |
> | Negative control | the runner halves the prefactor 4, halves the exponent of the node sum, scales the nodes by $\Delta_{\min}$ instead of $1/\Delta_{\min}$, moves the end of the fade to $\pi$, and doubles the open-shell prefactor |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/laplace_chi0.rs::{LaplaceKernel,scale_factors,dielectric_matrix_laplace_into,dielectric_matrix_laplace_unrestricted,build_laplace_for_gaps}` |
> | Code test | `h2o_ccpvdz_laplace_matches_dense_at_static` in `crates/ferric-rpa/tests/laplace_chi0.rs` (elementwise, relative $5\times10^{-3}$); `closed_shell_rpa_laplace_chebyshev_matches_dense_h2o` in `crates/ferric-rpa/tests/u_pdep_rpa.rs` ($5\times10^{-4}$ Ha) |
>
> <!-- verified: id=rpa.chi0.laplace; script=scripts/rpa_laplace_chi0_sympy.py; claim=L3; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/laplace_chi0.rs::{LaplaceKernel,scale_factors,dielectric_matrix_laplace_into,dielectric_matrix_laplace_unrestricted,build_laplace_for_gaps}; rust_test=ferric-rpa/tests/laplace_chi0.rs::h2o_ccpvdz_laplace_matches_dense_at_static; registry=pdep-rpa -->

## Choosing the frequency grid {#laplace-ao-chi0-grid}

The backend is the dense kernel at any frequency node with
$u\,t_{\max} > \pi/2$, so the imaginary-frequency grid of section
@sec:quadratures decides how many nodes take the Laplace path. The default
elliptic rule places half of its nodes above $\sqrt{ab}$, so name a mapped grid
for this backend. A smaller $u_0$ moves nodes to smaller $u$,
so it keeps more of them on the Laplace path.
`CHEBYSHEV_TAN_RECOMMENDED_U0 = 0.2` is calibrated for that backend only, and
costs a coarser high-frequency tail.

At equal $(n, u_0)$, Chebyshev–Tan and Gauss–Legendre send about the same
number of nodes to the fallback, and which sends more depends on $t_{\max}$.
At $n = 20$:

| $t_{\max}$ | $u_0$ | Nodes on the Laplace path, Chebyshev–Tan | Gauss–Legendre |
|---|---|---|---|
| $\approx 1.5$ (H2O / cc-pVDZ) | 0.2 | 16 | 15 |
| $\approx 1.5$ (H2O / cc-pVDZ) | 0.5 | 13 | 12 |

At $t_{\max} = 2\pi$ the order reverses: Chebyshev–Tan sends one node more to
the fallback, 13 against 12 at $u_0 = 0.5$. Lowering $u_0$ moves more nodes
onto the Laplace path than the choice of scheme does.

## Requirements the code enforces {#laplace-ao-chi0-requirements-code-enforces}

| Requirement | Why | Where |
|---|---|---|
| canonical orbital energies | $\Delta_i^a = \varepsilon_a - \varepsilon_i$ is a per-pair scalar only in a Fock-diagonal basis | debug assertion in `build_e_ia` (`crates/ferric-rpa/src/laplace_chi0.rs`) |
| $n_{\mathrm L} \in \{3, 5, 7\}$ | only those minimax tables exist; other sizes are an error, not a silent fallback | `LaplaceQuadrature::new` |

## Numerical anchors {#laplace-ao-chi0-numerical-anchors}

| Quantity | Value | Source |
|---|---|---|
| Laplace vs dense $\tilde{\boldsymbol\varepsilon}(0)$, H2O / cc-pVDZ | relative $< 5\times10^{-3}$ elementwise | `crates/ferric-rpa/tests/laplace_chi0.rs` |
| RPA energy, Chebyshev–Tan + Laplace vs Gauss–Legendre + dense, H2O / cc-pVDZ | $< 5\times10^{-4}$ Ha | `crates/ferric-rpa/tests/u_pdep_rpa.rs` |

These are tolerances of tests, not graded accuracy; the backend has no
validation row.

## Sources {#laplace-ao-chi0-sources}

| Source | What it gives |
|---|---|
| `scripts/rpa_laplace_chi0_sympy.py`, claims L1 to L6 | the proof |
| section @sec:laplace-mp2-quadrature | the node tables |
| module documentation of `crates/ferric-rpa/src/laplace_chi0.rs` | the Laplace form and its scope |
| Kaltak, Klimeš and Kresse, J. Chem. Theory Comput. 10, 2498 (2014) | imaginary-time and Laplace transformations for low-scaling RPA |

**Known limits.** No reduced-scaling claim: the
Laplace form is dense. `ferric-rpa/src/ao_rpa.rs::ao_rpa_correlation_energy`
builds the occupied and virtual pseudo-densities and an imaginary-time
$\chi_0$ from them, but contracts them densely; no test checks its energy
against the dense route, so this page does not derive it.
