# RPA with exchange: the TDHF-kernel plasmon energy {#rpax-plasmon}

<!-- status: verify; registry: rpax -->

dRPA lets a particle-hole fluctuation interact with another through the
Coulomb field of its charge alone. The fluctuations are made of electrons,
so they also feel exchange: two holes of the same spin avoid each other,
and an electron excited out of an orbital does not interact with the hole
it left as a classical charge would. RPA with exchange (RPAx) keeps the
full time-dependent Hartree–Fock (TDHF) kernel, Coulomb and exchange, in
the response. The price is a kernel that no longer factorizes in the
auxiliary basis, so ferric evaluates it by a dense eigensolve over the
excitation space, for atoms and small molecules.

This section covers a closed-shell RHF reference. The spin-orbital form for
an open-shell reference is the same code path through
`ferric-rpa/src/exchange_variants.rs::RingProblem` and is not derived here;
its unrestricted channels (spin-conserving and spin-flip) are checked against a
dense spin-orbital brute force in the unit test
`unrestricted_matches_brute_force_spin_orbitals`, and the CLI kind `rpax` and
Python `run_u_rpax` run it on a UHF reference.

| Symbol | Meaning | Code name |
|---|---|---|
| $\Delta_{ia} = \varepsilon_a - \varepsilon_i$ | orbital-energy gap | `delta` |
| $J_{ia,jb} = (ia\vert jb)$ | Coulomb coupling | `k` is $2J$ |
| $J'_{ia,jb} = (ij\vert ab)$ | exchange in $A$ | `x_ijab` |
| $X'_{ia,jb} = (ib\vert ja)$ | exchange in $B$ | `x_ibja` |
| $A' = A - \Delta$, $B$ | channel couplings | `a_x`, `b_x` |
| $\Omega_n$ | TDHF excitation energies of one channel | |

## The spin-adapted TDHF matrices {#rpax-plasmon-matrices}

In spin orbitals the TDHF matrices over every excitation $i \to a$ are

$$
A_{ia,jb} = \Delta_{ia}\delta_{ij}\delta_{ab} + \langle aj \Vert ib\rangle,
\qquad
B_{ia,jb} = \langle ab \Vert ij\rangle .
$$

For a closed shell, fix the spatial pair $(ia),(jb)$ and look at the
$2\times 2$ block of spin-conserving excitations, $\alpha\alpha$ and
$\beta\beta$. The Coulomb integral couples every spin pair; the exchange
integral couples only equal spins. Rotate by
$U = \tfrac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ and the block
is diagonal: the symmetric combination is the singlet, the antisymmetric
one the $M_s = 0$ triplet. The two spin-flip excitations give two more
triplet copies. Written as sums and differences, the two channels are

$$
\begin{aligned}
{}^1(A+B) &= \Delta + 4J - J' - X', & {}^1(A-B) &= \Delta - J' + X',\\
{}^3(A+B) &= \Delta - J' - X', & {}^3(A-B) &= \Delta - J' + X'.
\end{aligned}
\label{eq:rpax-plasmon-channels}
$$

Check the limit with exchange switched off, $J' = X' = 0$. The singlet
becomes $A - B = \Delta$, $A + B = \Delta + 4J$, the dRPA problem of section
@sec:drpa-three-ways, and the triplet becomes $A = \Delta$, $B = 0$, which
has no correlation energy.

The code stores the couplings $A' = A - \Delta$ and $B$ for each channel,
singlet $A' = 2J - J'$, $B = 2J - X'$, triplet $A' = -J'$, $B = -X'$:

<!-- excerpt: ferric-rpa/src/exchange_variants.rs::RingProblem::restricted -->
```rust
            a_x: &k1 - &x_ijab,
            b_x: &k1 - &x_ibja,
            k: Some(k1),
            // ...
            k: None,
            a_x: x_ijab.mapv(|x| -x),
            b_x: x_ibja.mapv(|x| -x),
```

Here `k1` is $2J$, so the first two lines are the singlet and the last two
the triplet.

## The plasmon energy {#rpax-plasmon-energy}

Each channel's excitation energies are the square roots of the eigenvalues
of $(A-B)^{1/2}(A+B)(A-B)^{1/2}$, real when both factors are positive
definite. The plasmon energy of a channel is

$$
E_{\mathrm{pl}} = \tfrac12\Big(\sum_n \Omega_n - \operatorname{tr} A\Big),
$$

and the RPAx correlation energy is

$$
E_{\mathrm{RPAx}} = \tfrac12\Big[E_{\mathrm{pl}}(\mathrm{S}) + 3\,E_{\mathrm{pl}}(\mathrm{T})\Big].
\label{eq:rpax-plasmon-energy}
$$

The factor 3 counts the triplet components. The overall $\tfrac12$ is the
McLachlan–Ball normalization: with exchange in the kernel the plasmon sum
counts each exchange-type ring twice, and the $\tfrac12$ halves it. This is
the energy ferric's ring-CCD form calls RPAx-II,
$\tfrac14\operatorname{tr}({}^1B\,{}^1T) + \tfrac34\operatorname{tr}({}^3B\,{}^3T)$,
because $\tfrac12\operatorname{tr}(BT)$ with the Riccati amplitudes
$T = YX^{-1}$ is the channel's plasmon energy.

## Second order: MP2, not twice MP2 {#rpax-plasmon-second-order}

Expand one mode with $a = \Delta + \lambda\alpha$ and $b = \lambda\beta$:

$$
\tfrac12\Big(\sqrt{(a-b)(a+b)} - a\Big)
= -\lambda^2\frac{\beta^2}{4\Delta} + O(\lambda^3),
$$

and $\alpha$ first appears at $\lambda^3$. Summed over a channel, the
second-order term reads only $B$:

$$
E_2 = -\tfrac12\sum_{pq}\frac{B_{pq}^2}{\Delta_p + \Delta_q}.
$$

Insert the two channels' $B$ into (@eq:rpax-plasmon-energy). Per element,

$$
\tfrac12\cdot\tfrac12\Big[(2J - X')^2 + 3X'^2\Big] = J^2 - JX' + X'^2 .
$$

The relabelling $a \leftrightarrow b$ maps $\sum X'^2/D$ onto $\sum J^2/D$,
so the sum becomes $\sum (2J^2 - JX')/D = \sum J(2J - X')/D$, and

$$
\tfrac12\Big[E_2(\mathrm{S}) + 3\,E_2(\mathrm{T})\Big]
= -\sum_{ijab}\frac{(ia\vert jb)\big[2(ia\vert jb) - (ib\vert ja)\big]}{\Delta_{ia} + \Delta_{jb}}
= E_{\mathrm{MP2}} .
\label{eq:rpax-plasmon-e2}
$$

Drop the $\tfrac12$ and the same sum is $2E_{\mathrm{MP2}}$. A comparison
that reports an RPAx far below MP2 at second order has lost this factor.

> **Verified equation @eq:rpax-plasmon-e2** · RPAx second order is MP2
>
> The spin-adapted channels (@eq:rpax-plasmon-channels) have the spectrum
> of the spin-orbital TDHF problem (singlet once, triplet three times), the
> weighted plasmon sum (@eq:rpax-plasmon-energy) equals the spin-orbital
> McLachlan–Ball energy, and its second-order term is RI-MP2 with exchange;
> the weight-free sum is twice MP2.
>
> | | |
> |---|---|
> | Proof | `scripts/rpax_plasmon_sympy.py`, claims spin-adaptation, one-mode-second-order, per-element-numerator, spectrum-vs-spin-orbital, plasmon-vs-definition, e2-identity, naive-is-twice-mp2, lambda-limit, exchange-off-is-drpa, riccati-is-plasmon, instability-reported |
> | Negative control | the runner sets the McLachlan–Ball factor to 1, the triplet weight to 1, halves the singlet $2J$ in $A'$, and flips the sign of the triplet $J'$ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rpa/src/exchange_variants.rs::{RingProblem,run_rpax,channel_second_order}` |
> | Code test | `rpax_second_order_is_mp2` in `crates/ferric-rpa/src/exchange_variants.rs` |
>
> <!-- verified: id=rpa.rpax.second-order; script=scripts/rpax_plasmon_sympy.py; claim=e2-identity; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rpa/src/exchange_variants.rs::{RingProblem,run_rpax,channel_second_order}; rust_test=ferric-rpa/src/exchange_variants.rs::rpax_second_order_is_mp2; registry=rpax -->

## Instabilities {#rpax-plasmon-instability}

The triplet $A+B = \Delta - J' - X'$ has no positive $4J$ to hold it up.
When the RHF has a triplet instability (a bond stretched far enough that a
UHF solution lies lower), an eigenvalue of ${}^3(A+B)$ is negative, the
smallest $\Omega^2$ is negative, and $\Omega$ is imaginary. RPAx has no
energy there. ferric reports, per channel, the smallest eigenvalues of
$A + B$ and $A - B$ and the smallest $\Omega^2$; the channel's plasmon
energy is absent, `RpaxResult::energy` returns an error that names the
channel and its $\Omega^2$, and the CLI run stops with it. No square root of
a negative number is ever taken, so no NaN reaches an energy. For H2 /
6-31G at 3.0 Å the triplet channel has min eig$(A+B) = -0.381$ Eh and
min $\Omega^2 = -1.18\times10^{-2}$ Eh$^2$
(`rpax_reports_the_stretched_h2_triplet_instability`).

## Integrals and operators {#rpax-plasmon-operators}

$J$, $J'$ and $X'$ all come from one set of factors $L$ with
$(pq\vert rs) = \sum_P L_{P,pq} L_{P,rs}$, chosen by
`ferric-rpa/src/exchange_variants.rs::RingIntegrals`:

- **RI**, the default of the CLI and of Python:
  $L = V^{-1/2}(P\vert\hat v\vert pq)$ in the `[mp2] auxbasis`, the factors
  RI-MP2 uses. The bands $(P\vert ia)$, $(P\vert ij)$ and $(P\vert ab)$ cost
  $n_{\mathrm{aux}}(ov + o^2 + v^2)$ numbers; the largest, $(P\vert ab)$, is
  $O(N^3)$, small next to the dense $(ov)^2$ channel blocks.
- **Exact**: the dense AO tensor $(\mu\nu\vert\lambda\sigma)$ factorized
  by a symmetric eigendecomposition over the $n(n+1)/2$ AO pairs. It costs
  $n^4$ memory and $O(n^6)$ time, so it suits small molecules, and it needs
  a positive semidefinite kernel (Coulomb, erf, erfc); an indefinite one is
  refused.

Because both routes give every block from one factorization, the
second-order identity (@eq:rpax-plasmon-e2) holds on each with that route's
MP2. On water / 6-31G with one frozen core orbital, the exact route's
second order equals canonical MP2 to $10^{-10}$ Eh, and the RI error
(cc-pVDZ-RI, no counterpoise) of RPAx is the size of RI-MP2's:
$+2.76\times10^{-5}$ Eh against $+1.43\times10^{-5}$ for Coulomb, and
$+1.61\times10^{-5}$ against $+1.36\times10^{-5}$ for erfc(0.3 Bohr$^{-1}$)
(`rpax_exact_route_is_canonical_mp2_and_ri_error_matches_mp2s`).

The operator $\hat v$ is Coulomb, erf, erfc, terfc, or terf. On the RI
route the erf metric is only semidefinite at small $\omega$, so its
$V^{-1/2}$ is a symmetric eigendecomposition; the others use Cholesky. The
terf metric is indefinite, so terf blocks are formed as Coulomb minus
terfc. With an attenuated operator the second-order identity holds with
the attenuated RI-MP2 (`rpax_erfc_second_order_is_attenuated_ri_mp2`).

## Cost and memory {#rpax-plasmon-cost}

Each channel is a dense eigenproblem of dimension $n = n_o n_v$: $O(n^3)$
time and about ten $n\times n$ matrices during the solve, on top of the
held blocks, plus the route's factors (RI: the three bands above; exact: the
AO tensor and its pair factorization). For the RI route
`ferric-rpa/src/exchange_variants.rs::rpax_peak_bytes` is the
peak; `RingProblem::rpax` charges it to the memory pool and refuses a run
that does not fit, and the CLI refuses it before the SCF.

## Numerical anchors {#rpax-plasmon-anchors}

Water (`testdata/molecules/validation/h2o.xyz`), aug-cc-pVDZ with
aug-cc-pVDZ-RIFIT (RI route), RHF with RI-JK (def2-universal-jkfit, density
convergence $10^{-10}$), one frozen core orbital, no counterpoise:

| Operator | $E_{\mathrm{pl}}(\mathrm{S})$ | $E_{\mathrm{pl}}(\mathrm{T})$ | $E_{\mathrm{RPAx}}$ | min $\Omega^2$ S / T |
|---|---|---|---|---|
| Coulomb | −0.205225652747 | −0.133703549115 | −0.303168150046 | 0.1007 / 0.0840 |
| erfc, $\omega = 0.5$ Å$^{-1}$ (0.2646 Bohr$^{-1}$) | −0.166902956276 | −0.100930528213 | −0.234847270457 | 0.2655 / 0.2508 |

Energies in Eh, $\Omega^2$ in Eh$^2$. An independent numpy prototype on
ferric's integrals gives the same channel energies to $1.3\times10^{-13}$
Eh (`rpax_matches_the_prototype_on_water_adz`). RI-MP2 on the same
reference is −0.219394576665 Eh and dRPA −0.245739607403 Eh, so RPAx lies
below both.

## What is proven and what is not {#rpax-plasmon-proven}

The box above covers the spin adaptation, the weights and the second-order
identity on a random RI model, and the Rust tests pin the second order
against RI-MP2 (RI route) and canonical MP2 (exact route) to $10^{-10}$ Eh
(Coulomb and erfc) and the exchange-free
singlet against the dRPA plasmon. Beyond second order the only check is
the prototype comparison, which shares ferric's integrals; no other code
was compared.

The ring-CCD family in `ferric-mp2/src/rccd_family.rs` is a different
model: its second-order term is $E_{\mathrm{OS}} + 2E_{\mathrm{SS}}$, which
is MP2 plus $E_{\mathrm{SS}}$ (water / 6-31G: $-0.1615$ against MP2
$-0.1316$ Eh).
