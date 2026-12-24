# Closed-shell RI-MP2 energy {#closed-shell-ri-mp2}

<!-- status: ready; registry: ri-mp2 -->

Hartree–Fock gives each electron the *average* field of all the others.
Real electrons do better than that: they avoid each other at each
instant. MP2 is the lowest-order correction that captures this. It is
second-order perturbation theory, with Hartree–Fock as the starting point.

This section builds closed-shell RI-MP2 from the textbook formula to the
loop in the code. Almost everything in chapters @sec:mp2 to @sec:local-mp2 starts here:
spin-component scaling, attenuation, orbital optimization, the Laplace
forms and local MP2 all reuse this pair loop and these fitted integrals.

The plan has three steps:

1. Write the energy in spin orbitals, where it is short.
2. Sum out spin, which leaves two physically different pieces.
3. Make the integrals cheap with density fitting, and look at the code that
   does it.

Notation:

| Symbol | Meaning | In the code |
|---|---|---|
| $i, j$ | occupied spatial orbitals (active, i.e. after frozen core) | `0..nocc`, shifted by `first_occ` into `eps` |
| $a, b$ | virtual spatial orbitals | `0..nvir`, shifted by `nocc_total` into `eps` |
| $\mu, \nu$ | atomic orbitals | `0..nbas` |
| $P, Q$ | auxiliary (fitting) functions | `0..naux` |
| $\Delta_{ij}^{ab}$ | $\varepsilon_a + \varepsilon_b - \varepsilon_i - \varepsilon_j > 0$; the energy carries an explicit minus sign | `denom` $= -\Delta_{ij}^{ab}$ |
| $M$ | dressing matrix, $M^{\mathsf T}M = V^{-1}$ | `v_inv_sqrt` (built as `l_inv`) |

Entry points: Rust `ferric-mp2/src/rimp2.rs::ri_mp2`, CLI `method.kind = "rimp2"`,
Python `ferric.run_rimp2`.

## The energy, and why it splits in two {#closed-shell-ri-mp2-energy-splits}

Start with spin orbitals and canonical Hartree–Fock orbitals. Second-order
perturbation theory says to promote two electrons, $ij \to ab$, ask how
strongly the Hamiltonian connects that double excitation to the ground
state, square it, and divide by what the excitation costs:

$$ E^{(2)} = -\frac14 \sum_{ijab} \frac{|\langle ij\|ab\rangle|^2}{\Delta_{ij}^{ab}}, \qquad \Delta_{ij}^{ab} = \varepsilon_a + \varepsilon_b - \varepsilon_i - \varepsilon_j . \label{eq:closed-shell-ri-mp2-1} $$

Every term is negative, because $\Delta > 0$ for a ground state with a gap.
So MP2 always lowers the energy, and a small gap makes the correction
diverge as $1/\Delta$. That is why MP2 fails for stretched bonds and small-gap
systems (section @sec:scs-and-kappa regularizes it).

The $\tfrac14$ is bookkeeping. The antisymmetrized integral
$\langle ij\|ab\rangle = \langle ij|ab\rangle - \langle ij|ba\rangle$ is the
same term counted four ways ($i \leftrightarrow j$, $a \leftrightarrow b$).

A closed-shell reference has every spatial orbital doubly occupied, so we
should not pay for spin. Give each of the four electrons a spin label and
see what survives.

**Opposite spins** ($i\alpha, j\beta \to a\alpha, b\beta$). Spin has to be
conserved electron by electron, so the exchange half
$\langle ij|ba\rangle$ would need $i\alpha \to b\beta$, which is zero. Only
the direct integral is left. In chemists' notation that is $(ia|jb)$.

**Same spins** ($i\alpha, j\alpha \to a\alpha, b\alpha$). Both halves
survive, so the integral is $(ia|jb) - (ib|ja)$.

Add up the spin cases; section @sec:spin-adaptation does the count that
cancels the $\tfrac14$ (@eq:so-mp2-spin-adaptation). The result:

$$ E_{\mathrm{OS}} = -\sum_{ijab} \frac{(ia|jb)^2}{\Delta_{ij}^{ab}}, \qquad E_{\mathrm{SS}} = -\sum_{ijab} \frac{(ia|jb)\,\big[(ia|jb) - (ib|ja)\big]}{\Delta_{ij}^{ab}} . \label{eq:mp2-cs-spin-adaptation} $$

$$ E^{(2)} = E_{\mathrm{OS}} + E_{\mathrm{SS}} = -\sum_{ijab} \frac{(ia|jb)\,\big[\,2(ia|jb) - (ib|ja)\,\big]}{\Delta_{ij}^{ab}} . \label{eq:closed-shell-ri-mp2-3} $$

Why is $E_{\mathrm{SS}}$ smaller? The minus sign in
$(ia|jb) - (ib|ja)$ is the Pauli principle at work. Two same-spin electrons
already avoid each other in Hartree–Fock: that is the exchange hole. So
there is less left for correlation to fix. Opposite-spin electrons get no
such help from Hartree–Fock, so they carry most of the correlation energy.

Here is water in cc-pVDZ (cc-pVDZ-RI fitting basis, from the
`a410529d0` build):

```python
import ferric

mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
bs = ferric.BasisSet.bundled("cc-pvdz")
aux = ferric.BasisSet.bundled("cc-pvdz-ri")

# c_os = c_ss = 1 is plain MP2, split into its two pieces
r = ferric.run_scs_mp2(mol, bs, aux, c_os=1.0, c_ss=1.0)
print(r.e_os, r.e_ss, r.e_os + r.e_ss)
# -0.15244  -0.05159  -0.20403   (Hartree)
```

About three quarters of the correlation energy is opposite-spin. SCS-MP2
is built on this split: MP2 overestimates one component relative to the
other, so it scales them separately: $c_{\mathrm{OS}}E_{\mathrm{OS}} + c_{\mathrm{SS}}E_{\mathrm{SS}}$
(section @sec:scs-and-kappa); the code returns both in
`ferric-mp2/src/rimp2.rs::SpinComponents`. It also explains why SOS-MP2
(section @sec:laplace-mp2) can drop $E_{\mathrm{SS}}$ altogether and buy a
cheaper algorithm with it.

> **Verified equation @eq:mp2-cs-spin-adaptation** · spin adaptation of the MP2 energy
>
> The spatial sums $E_{\mathrm{OS}}$ and $E_{\mathrm{SS}}$ of (@eq:mp2-cs-spin-adaptation) equal the
> opposite-spin and same-spin parts of the spin-orbital sum (@eq:closed-shell-ri-mp2-1), and their
> sum equals (@eq:closed-shell-ri-mp2-1).
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 1 |
> | Negative control | $E_{\mathrm{SS}}$ without the exchange term must differ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/rimp2.rs::pair_energy` |
>
> <!-- verified: id=mp2.cs.spin-adaptation; script=scripts/mp2_variant_identities.py; claim=1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/rimp2.rs::pair_energy; registry=ri-mp2 -->

Equation (@eq:mp2-cs-spin-adaptation) is the code almost word for word:
`ferric-mp2/src/rimp2.rs::pair_energy` evaluates it one pair $(i, j)$ at a
time. The kernel and what each line computes are in "The pair kernel" under
section @sec:closed-shell-ri-mp2-algorithm, after the integrals it reads have
been built.

## Density fitting: making $(ia|jb)$ affordable {#closed-shell-ri-mp2-density-fitting-making-affordable}

The loop above needs $(ia|jb)$ for every $i, j, a, b$. Building those from
four-center AO integrals means storing $N^4$ numbers and running an $O(N^5)$
transformation. For anything bigger than a small molecule, that is where
the time and memory go.

The fix rests on one observation. $(ia|jb)$ is the Coulomb interaction of
two *charge distributions*, $\rho_{ia} = \phi_i\phi_a$ and
$\rho_{jb} = \phi_j\phi_b$. Expand each distribution in an auxiliary basis
of atom-centered functions $\chi_P$, built for exactly this job, and the
four-index object factors into two three-index ones:

$$ (ia|jb) \approx \sum_P B^P_{ia} B^P_{jb}, \qquad B^P_{ia} = \sum_Q M_{PQ}\,(Q|ia), \qquad M^{\mathsf T}M = V^{-1}, \qquad V_{PQ} = (P|Q) . \label{eq:closed-shell-ri-mp2-4} $$

Term by term:
- $(Q|ia)$ is how much $\rho_{ia}$ "looks like" $\chi_Q$, measured with the
  Coulomb operator;
- $V^{-1}$ undoes the double counting from the $\chi$'s overlapping each
  other;
- $B$ is the result, a "dressed" factor that you contract like a matrix.

Density fitting does not change the scaling. The dissertation says: "the
fundamental fifth-order scaling is not ameliorated" (ch. 4, after Eq. 4.5). The last contraction is still
$O(n_o^2 n_v^2 N_{\mathrm{aux}})$. What changes is the prefactor and the
storage: no $N^4$ integrals, and the expensive step becomes a large matrix
multiply (BLAS3), which runs near peak FLOP rate.

### Why the code uses Cholesky and not $V^{-1/2}$

Most papers write $M = V^{-1/2}$, the symmetric inverse square root. But look
at where $M$ enters: only through $B^{\mathsf T}B = (ia|P)\,M^{\mathsf T}M\,(Q|jb)$.
*Any* $M$ with $M^{\mathsf T}M = V^{-1}$ gives the same energy, up to rounding.
So the code uses the cheapest one.

That's a Cholesky factor. Write $V = LL^{\mathsf T}$ and take $M = L^{-1}$:

$$ M^{\mathsf T}M = L^{-\mathsf T}L^{-1} = (LL^{\mathsf T})^{-1} = V^{-1}. \checkmark $$

One factorization ($N_{\mathrm{aux}}^3/3$ flops) replaces an
eigendecomposition. In the code it is
`ferric-mp2/src/rimp2.rs::cholesky_inverse_sqrt`: a LAPACK Cholesky
factorization $V = LL^{\mathsf T}$ (lower triangle), then the LAPACK
triangular inverse that gives $L^{-1}$
(`ferric-core/src/linalg.rs::cholesky_inverse_lower`, `dpotrf` then `dtrtri`;
0.4 s for the 4060-function cc-pVDZ-RI metric of C48H98 at 4 threads). The
comment says why $L^{-1}$ is enough:

<!-- excerpt: ferric-mp2/src/rimp2.rs::cholesky_inverse_sqrt -->
```rust
// V^{-1/2} = L^{-1}, so that B = L^{-1} (Q|ia) and B^T B = (ia|P) V^{-1} (Q|jb).
with_blas_threads(opt_in_blas_threads(), || {
    ferric_core::linalg::cholesky_inverse_lower(v)
})
```

Cholesky also checks the input: it fails if $V$ is not
positive definite. For the Coulomb operator that can't happen with a sound
basis and correct integrals. So when it does fail, ferric stops instead of
quietly fitting with a broken metric.

The long-range erf operator (chapter @sec:operators) gives a metric that
loses rank in a Coulomb-fitted auxiliary basis. For it,
`ferric-mp2/src/rimp2.rs::metric_inverse_sqrt` switches to an
eigendecomposition that drops the tiny eigenvalues
(`ferric-mp2/src/rimp2.rs::eigh_inverse_sqrt`). Using that path for the
Coulomb metric would hide exactly the errors the Cholesky check catches.
A terf metric is refused with an error: the terf kernel is not positive
definite, so its metric is indefinite and has no inverse square root, and a
terf interaction is formed instead as Coulomb RI minus terfc RI.

> **Verified equation {#eq:df-quadratic-error}** · the fitting error is quadratic
>
> With the same operator in the metric and the three-index integrals, the
> error of (@eq:closed-shell-ri-mp2-4) is the self-interaction of the fitting residuals:
>
> $$ (ia|jb) - \sum_P B^P_{ia}B^P_{jb} = (\delta_{ia}|\delta_{jb}), \qquad \delta_{ia} = \phi_i\phi_a - \sum_{PQ} \chi_P\,V^{-1}_{PQ}\,(Q|ia) . $$
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 8 (also: the residual is orthogonal to every $\chi_P$, and the diagonal error is not negative) |
> | Negative control | a metric in a second operator must break the identity; the runner replaces $V$ by the overlap $\chi^{\mathsf T}\chi$ in the residual and requires the claim to fail |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/rimp2.rs::cholesky_inverse_sqrt` |
>
> <!-- verified: id=df.quadratic-error; script=scripts/mp2_variant_identities.py; claim=8; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/rimp2.rs::cholesky_inverse_sqrt; registry=ri-mp2 -->

Why is it quadratic? The fitted density is the projection of
$\phi_i\phi_a$ onto the auxiliary space in the Coulomb inner product
$(f|g)$, so the residual is orthogonal to every auxiliary function:
$(\chi_P|\delta_{ia}) = (P|ia) - \sum_{QR} V_{PQ}V^{-1}_{QR}(R|ia) = 0$.
Write $\phi_i\phi_a = \tilde\rho_{ia} + \delta_{ia}$ with $\tilde\rho_{ia}$ the
fitted density, and expand
$(ia|jb) = (\tilde\rho_{ia}|\tilde\rho_{jb}) + (\tilde\rho_{ia}|\delta_{jb}) + (\delta_{ia}|\tilde\rho_{jb}) + (\delta_{ia}|\delta_{jb})$.
The two middle terms vanish by the orthogonality, and the first is
$\sum_{PQ}(ia|P)V^{-1}_{PQ}(Q|jb) = \sum_P B^P_{ia}B^P_{jb}$, which leaves
(@eq:df-quadratic-error). The same argument holds for any operator used in
both places (erfc or terfc, section @sec:attenuated-mp2). It is the reason the
metric and the three-index integrals share one operator. A different metric
operator (`RiMp2Config::metric_op`) breaks the orthogonality and makes the
error first order; the code keeps it as a measurement option, not a default.

## The algorithm {#closed-shell-ri-mp2-algorithm}

Equations (@eq:mp2-cs-spin-adaptation) and (@eq:closed-shell-ri-mp2-4) say what to compute. The order of the
contractions decides what it costs and how much memory it takes. The
dissertation's shared-memory algorithm (chapter 4, Table 4.1) has four
steps. The code keeps the four steps and changes where each intermediate
lives. In the dissertation's table $n_o$, $n_v$, $N$ and $N_{\mathrm{aux}}$
are called $O$, $V$, $N$ and $X$.

| Step | Quantity | Cost | Function |
|---|---|---|---|
| 1 | $V_{PQ} = (P\vert Q)$, then $M$ | $N_{\mathrm{aux}}^3$ | `ferric-integrals/src/threeindex.rs::coulomb_metric_2c`, `ferric-mp2/src/rimp2.rs::metric_inverse_sqrt` |
| 2 | $(P\vert ia) = \sum_{\mu\nu} C_{\mu i}\,(P\vert \mu\nu)\,C_{\nu a}$ | $N_{\mathrm{aux}} N^2 n_o + N_{\mathrm{aux}} N n_o n_v$ | `ferric-mp2/src/rimp2.rs::stream_dressed_mo_band` |
| 3 | $B^P_{ia} = \sum_Q M_{PQ}\,(Q\vert ia)$ | $N_{\mathrm{aux}}^2 n_o n_v$ | same function, same pass |
| 4 | $(ia\vert jb) = \sum_P B^P_{ia}B^P_{jb}$ and the energy | $\tfrac12 n_o(n_o+1)\,n_v^2 N_{\mathrm{aux}}$ | `ferric-mp2/src/rimp2.rs::spin_components_cpu_at_width` (the GEMM), `ferric-mp2/src/rimp2.rs::pair_partial` (the pair loop), `ferric-mp2/src/rimp2.rs::pair_energy` |

The driver that calls them in order is
`ferric-mp2/src/rimp2.rs::ri_mp2_spin_components`.

Read the cost column from the top. Step 1 is cubic in the auxiliary basis
and independent of the orbitals. Step 2 is the usual two-index transform,
done once per auxiliary function. Step 4 is the $O(N^5)$ step of @sec:closed-shell-ri-mp2-density-fitting-making-affordable:
one product over $P$ for every unique pair $(i,j)$ and every $(a,b)$.

### Steps 2 and 3 are one pass

The raw AO integrals $(P|\mu\nu)$ arrive in blocks of auxiliary functions
from a `ferric-integrals/src/three_index_source.rs::ThreeIndexSource`. For
each chunk of auxiliary rows the code does two matrix products per row,
$C_o^{\mathsf T}(P|\mu\nu)$ and then $\cdot\,C_v$. It then adds the chunk's
contribution to every row of $B$ with one matrix product against the
matching columns of $M$:

$$ B \mathrel{+}= M_{[:,\,\text{chunk}]}\;(\text{chunk}|ia) . $$

Why is this a sum over chunks? Write (@eq:closed-shell-ri-mp2-4) as
$B^P_{ia} = \sum_Q M_{PQ}(Q|ia)$ and split the sum over $Q$ into the
chunks. Each chunk adds its own partial sum to every $P$.

Only the output $B$, of $N_{\mathrm{aux}} n_o n_v$ doubles, and one chunk
are held. The undressed $(P|ia)$ tensor is never stored whole. The
dissertation's algorithm wrote $(ia|P)$ and then $B$ to disk in separate
functions (its Functions 2 and 3). Here $B$ stays in memory, and the raw AO
tensor is the quantity that goes to disk when it does not fit the memory
budget.

### Step 4 is batched over $i$

For each occupied $i$, one matrix product forms every integral that $i$
needs:

$$ G^{(i)}_{a,\,jb} = \sum_P B^P_{ia} B^P_{jb}, \qquad j \ge i . $$

The GEMM is a closure in
`ferric-mp2/src/rimp2.rs::spin_components_cpu_at_width`; the pair
loop that consumes it is `ferric-mp2/src/rimp2.rs::pair_partial`,
reached through `ferric-mp2/src/rimp2.rs::spin_components_from_blocks`.
The closure builds $G^{(i)}$ from the $j \ge i$ tail of $B$:

<!-- excerpt: ferric-mp2/src/rimp2.rs::spin_components_cpu_at_width -->
```rust
let b_i = b_ov.slice(ndarray::s![.., i * nvir..(i + 1) * nvir]);
let b_tail = b_ov.slice(ndarray::s![.., i * nvir..]);
pair_block(&b_i, &b_tail, (i, nvir))
```

`pair_block` is $B_i^T B$, one matrix product per block of whole orbitals $j$.
`pair_partial` calls it once per occupied $i$ (`pair_block(i)`) and hands the
block to `ferric-mp2/src/rimp2.rs::pair_partial_of_block`, which weights each pair:

<!-- excerpt: ferric-mp2/src/rimp2.rs::pair_partial_of_block -->
```rust
let (mut e_os_i, mut e_ss_i) = (0.0, 0.0);
for j in i..nocc {
    // Symmetry weight: off-diagonal pairs stand in for their mirror.
    let fac = if i == j { 1.0 } else { 2.0 };
    let (e_os_ij, e_ss_ij) = pair_energy(g_i, i, j, nvir, eps, first_occ, nocc_total, kappa);
    e_os_i += fac * e_os_ij;
    e_ss_i += fac * e_ss_ij;
}
(e_os_i, e_ss_i)
```

| Code | Equation |
|---|---|
| `b_i` | $B^P_{ia}$ for the one $i$, all $a$ |
| `b_tail` | $B^P_{jb}$ for $j \ge i$ |
| `g_i` | $G^{(i)}_{a,jb} = (ia\vert jb)$, $j \ge i$ |
| `fac` | the weight of (@eq:mp2-cs-unique-pairs): 1 on the diagonal, 2 off it |
| `(e_os_i, e_ss_i)` | the partial sums of one $i$ task; the $i$ tasks run in parallel waves and the partials are added in order of $i$ |

Three points about this loop:

- **The product has a wide shape on purpose.** Each `g_i` is
  $n_v \times N_{\mathrm{aux}}$ times $N_{\mathrm{aux}} \times (n_o - i)n_v$.
  The dissertation batched over the occupied index for the same reason:
  "the number of virtual orbitals, $V$, is significantly larger than that of
  the occupied orbitals, $O$" (chapter 4, section 4.2). A batch over a
  virtual index would give many narrow products instead.
- **The occupied index is also the parallel index.** Each $i$ is one task,
  and BLAS runs single-threaded inside it. The tasks run in waves
  (`ferric-core/src/exec/width.rs::ordered_waves`) whose length is the number
  of $G^{(i)}$ blocks the memory budget holds, capped at the pool size.
  A molecule with fewer occupied orbitals than cores would leave cores idle,
  so the energy route that reads occupied panels
  (`ferric-mp2/src/mo_factors.rs::ov_pair_tile_loop_signed`) cuts each
  $G^{(i)}$ into tiles, one per block of the pair grid
  (`ferric-mp2/src/mo_factors.rs::pair_tiles`: blocks of whole $j$ with at
  least 256 columns), and fans the GEMMs and the pair arithmetic out over
  `(i, block)`. A tile returns the value of each of its pairs and
  `ferric-mp2/src/rimp2.rs::PairSums` adds them in ascending $j$, so the sums
  are those of the loop over whole $G^{(i)}$. The tiles are the blocks the
  GEMMs already ran in, so they hold no memory beyond the wave's $G^{(i)}$.
- **Only pairs $j \ge i$ are visited.** `b_tail` starts at column $i n_v$,
  so the block for $j < i$ is never computed. The off-diagonal pairs carry
  weight 2, which is equation (@eq:mp2-cs-unique-pairs) below.

Why is the weight 2 correct? Swap $(i,a) \leftrightarrow (j,b)$ in one
summand of (@eq:closed-shell-ri-mp2-3). The integral $(ia|jb)$ becomes $(jb|ia)$, which is the
same number for real orbitals. The exchange partner $(ib|ja)$ becomes
$(ja|ib)$, also the same number. The denominator
$\varepsilon_a + \varepsilon_b - \varepsilon_i - \varepsilon_j$ is
symmetric. So the $(j,i)$ block sums to the same value as the $(i,j)$
block.

> **Verified equation {#eq:mp2-cs-unique-pairs}** · unique-pair sum
>
> $$ \sum_{ij} e_{ij} = \sum_{i} e_{ii} + 2\sum_{i<j} e_{ij}, \qquad e_{ij} = \sum_{ab}\frac{(ia|jb)\,[\,2(ia|jb) - (ib|ja)\,]}{\Delta_{ij}^{ab}}, $$
>
> and the same holds for the opposite-spin and same-spin parts separately,
> because each is invariant under the joint swap $(i,a) \leftrightarrow (j,b)$.
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 1 (unique-pair checks) |
> | Negative control | off-diagonal weight 1 must differ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mp2/src/rimp2.rs::spin_components_from_blocks` |
> | Code test | `spin_components_symmetry_matches_naive_double_loop` in `crates/ferric-mp2/src/rimp2.rs`: the production loop against a full $(i,j)$ double loop on H2O/cc-pVDZ, relative $10^{-12}$ |
>
> <!-- verified: id=mp2.cs.unique-pairs; script=scripts/mp2_variant_identities.py; claim=1; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mp2/src/rimp2.rs::spin_components_from_blocks; rust_test=ferric-mp2/src/rimp2.rs::spin_components_symmetry_matches_naive_double_loop; registry=ri-mp2 -->

### The pair kernel

`ferric-mp2/src/rimp2.rs::pair_energy` is equation (@eq:mp2-cs-spin-adaptation) for one pair,
read from the block $G^{(i)}$. It cuts the $n_v \times n_v$ block of pair
$(i,j)$ out of $G^{(i)}$, at column offset $(j - i)\,n_v$, and passes it with
$\varepsilon_i + \varepsilon_j$ and the virtual energies to
`ferric-mp2/src/rimp2.rs::pair_energy_of_block`. The excerpt is the body of the
plain (`None`) arm of that function, with `g_ij` the pair's own block:

<!-- excerpt: ferric-mp2/src/rimp2.rs::pair_energy_of_block -->
```rust
let g_ab = g_ij[(a, b)]; // (ia|jb)
let g_ba = g_ij[(b, a)]; // (ib|ja)
let denom = e_ij - eps_vir[a] - eps_vir[b];
e_os_ij += g_ab * g_ab / denom;
e_ss_ij += g_ab * (g_ab - g_ba) / denom;
```

| Code | Equation |
|---|---|
| `g_ab` | $(ia\vert jb)$ |
| `g_ba` | $(ib\vert ja)$, the same block with $a$ and $b$ exchanged |
| `denom` | $-\Delta_{ij}^{ab}$ |
| `e_os_ij` | the $ij$ term of $E_{\mathrm{OS}}$ |
| `e_ss_ij` | the $ij$ term of $E_{\mathrm{SS}}$ |
| `g_ij` | the $n_v \times n_v$ block of pair $(i,j)$, a slice of $G^{(i)}$ |

Three points about the kernel:

- **The sign is hiding in `denom`.** The code computes
  $\varepsilon_i + \varepsilon_j - \varepsilon_a - \varepsilon_b = -\Delta$,
  which is negative, and has no leading minus. The two minus signs cancel.
  It is the same number as (@eq:mp2-cs-spin-adaptation). A port that changes
  one sign must change the other.
- **The exchange integral costs nothing.** $(ib|ja)$ sits in the same block
  as $(ia|jb)$, transposed in $a,b$. One block of integrals per pair feeds
  both spin cases.
- **The loop is per pair on purpose.** For a fixed $(i,j)$ everything is a
  dense $n_v \times n_v$ block. That is the unit later chapters parallelize,
  ship to a GPU (`rimp2_gpu` calls `pair_energy`, so the two paths
  differ only in how `g_i` was built; the MPI ring forms each $g_{ij}$ on its
  own and calls `pair_energy_of_block` directly), and in local MP2 drop
  (section @sec:local-mp2).

The κ-regularized branch of the same function is in section
@sec:scs-and-kappa-kappa-regularized-mp2.

## Reproducibility {#closed-shell-ri-mp2-reproducibility}

Section @sec:determinism-and-memory explains why the order of a
floating-point sum sets its last digits and why a parallel reduction makes
them depend on the number of workers. Two MP2-specific choices follow from
it.

- Each $i$ task returns its partial sums, and the partials are added in
  order of $i$ on one thread (the last lines of
  `ferric-mp2/src/rimp2.rs::spin_components_from_blocks`). The order does not
  depend on the wave length, so a budget that narrows the energy loop does not
  change the bits. The pairs of one $i$ are added in ascending $j$ in the tiled
  route too, whatever the tile, wave, tier or core count.
- Every matrix product of the transform, the dressing and the pair loop covers
  a block of a grid set by the problem size (`ferric-tensors/src/grid.rs::Grid`),
  and the dressing sums the auxiliary index in chunks of
  `MO_STREAM_CHUNK` rows.

So a `[memory] budget_gb` that moves tensors to panels or to disk changes no
bit of the energy (@sec:streaming-transform-reproducibility).

## Memory {#closed-shell-ri-mp2-memory}

| Quantity | Size in doubles | Lifetime |
|---|---|---|
| Raw AO tensor $(P\vert \mu\nu)$ | $N_{\mathrm{aux}} N^2$ in core, or one block when spilled | until the transform finishes; then dropped |
| $B_{ov}$ | $N_{\mathrm{aux}} n_o n_v$ | whole energy evaluation |
| $G^{(i)}$ | at most $n_o n_v^2$ per concurrent $i$ task | one $i$ task |
| $M$, $V$ | $N_{\mathrm{aux}}^2$ each | whole energy evaluation |

The raw AO tensor is the largest entry: $n_o + n_v \le N$, so
$n_o n_v \le N^2/4$. The budget is resolved once by `ferric-mp2/src/rimp2.rs::eri3_budget_bytes`.
`ferric-mp2/src/rimp2.rs::check_mo_side_alloc` refuses a run whose $B_{ov}$
and one $G^{(i)}$ block cannot fit, before the AO tensor and $B_{ov}$ are
allocated. What the budget leaves above that floor sets how many $G^{(i)}$
blocks are alive at once. Neither the verdict nor that width reads the thread
count, so a job admitted on one thread is admitted on six. The four-index
integrals are never stored.

## Options that change the equation {#closed-shell-ri-mp2-options-change-equation}

| Option | Effect | Where |
|---|---|---|
| `frozen_core` | removes the lowest occupied orbitals from $i, j$. The active count comes from `ferric-core/src/orbitals.rs::active_occ`, which returns an error if nothing is left to correlate. | this section |
| `kappa` | multiplies each term by $(1 - e^{-\kappa_{\mathrm{reg}}\Delta_{ij}^{ab}})^2$ | section @sec:scs-and-kappa |
| operator $\hat w$ | erfc or terfc in both the metric and the three-index integrals | section @sec:attenuated-mp2 |
| `metric_op` | a metric operator different from $\hat w$; a measurement option | section @sec:robust-fit |
| `eri3_screen_thresh` | drops distant three-index shell triples; an approximation, off by default | section @sec:qqr |

## Numerical anchors {#closed-shell-ri-mp2-numerical-anchors}

| Check | Reference | Agreement | Test |
|---|---|---|---|
| H2O/cc-pVDZ, cc-pVDZ-RI, correlation energy $-0.2040334729$ Ha | PySCF (`testdata/reference/h2o_cc-pvdz_rimp2.json`) | $10^{-6}$ Ha asserted | `test_rimp2_h2o_ccpvdz` in `crates/ferric-mp2/src/rimp2.rs` |
| Every bundled RI and JK auxiliary set, all-electron correlation energy | PySCF fed the same sets from the Basis Set Exchange | worst case $2.4 \times 10^{-10}$ Ha (a PP-RIFIT set on Pd; the others $\le 5 \times 10^{-11}$ Ha), bar $10^{-8}$ Ha, as stated on the validation page | `crates/ferric-mp2/tests/validation_basis_coverage.rs` |
| Einsum implementation against the scalar loop | same integrals | $10^{-9}$ Ha asserted | `ri_mp2_einsum_matches_scalar` in `crates/ferric-mp2/src/rimp2.rs` |

<!-- figures: site/src/reference/validation.md "Bundled basis sets"; testdata/reference/h2o_cc-pvdz_rimp2.json -->

The second row is the method's registered energy anchor
(`crates/ferric-core/src/certificate/anchors.rs`, method `"RI-MP2"`). A
run's certificate carries that figure as its measured error.

## Running it {#closed-shell-ri-mp2-running}

```toml
[molecule]
xyz = "testdata/molecules/water.xyz"

[basis]
name = "cc-pvdz"

[method]
kind = "rimp2"

[mp2]
auxbasis = "cc-pvdz-ri"
```

```
cargo run --release -- examples/water-rimp2.toml
```

Use the `-RI` auxiliary set matched to the orbital basis. `frozen_core`
defaults to 0 in `[mp2]`; `"auto"` selects the standard small core.

## Sources {#closed-shell-ri-mp2-sources}

| Source | Used for |
|---|---|
| section @sec:spin-adaptation | the spin sum behind (@eq:mp2-cs-spin-adaptation) |
| Dissertation, chapter 4, sections 4.1 and 4.2 (Eqs. 4.3 to 4.5, Table 4.1, Functions 1 to 4) | the four-step algorithm, the choice of batch index, the scaling statement |
| `scripts/mp2_variant_identities.py`, claims 1 and 8 | verified equations @eq:mp2-cs-spin-adaptation, @eq:mp2-cs-unique-pairs and @eq:df-quadratic-error |
| `crates/ferric-mp2/src/rimp2.rs` | the pair kernel, the unique-pair loop, the reproducibility and memory rules |
| `site/src/reference/validation.md` | the anchor figure |
