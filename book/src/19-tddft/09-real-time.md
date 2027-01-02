# Real-time propagation {#rt}

<!-- status: verify; registry: rt-tddft -->

Linear response (section @sec:response) finds the excited states of a molecule
as poles of a matrix problem. The same physics can be watched instead: put the
molecule in a time-dependent field, move the electron density forward in time,
and record the dipole moment. A weak, very short pulse excites every dipole
allowed transition at once, and the Fourier transform of the dipole is the
absorption spectrum. A strong or long pulse goes beyond linear response. The
nuclei stay fixed, the Fock matrix is the closed-shell Hartree-Fock or
Kohn-Sham one, and exchange and correlation use the density of the same instant
(the adiabatic approximation).

| Symbol | Meaning | Code name |
|---|---|---|
| $D = R + iQ$ | AO density, spin summed | `re`, `im` |
| $\mathbf X$ | S-orthonormal basis (the SCF orbitals) | `Propagator` |
| $\mathbf C$ | occupied orbitals in that basis | `Propagator::orbitals` |
| $\mathbf E(t)$ | uniform external field | `ExternalField::at` |

| Entry point | Location |
|---|---|
| Rust | `ferric-rt/src/run.rs::run_rt` |
| Python | `run_rt_tddft` |
| CLI | `method.kind = "rt-tddft"` with `[rt]` |
| Density cubes | `ferric-rt/src/cubes.rs::DensityCubes` |

With `density_cubes` set, the density of every `density_every`-th step is also
written to a Gaussian cube file. $Q$ is antisymmetric and drops out of
$\rho(\mathbf r)=\sum_{\mu\nu}D_{\mu\nu}\chi_\mu(\mathbf r)\chi_\nu(\mathbf r)$,
so $R$ alone gives the density. A second thread evaluates and writes the files
while the time steps go on.

## The equation of motion {#rt-equation}

Write the occupied orbitals as $c_i(t) = \mathbf X \mathbf C_i(t)$ with
$\mathbf X^{\mathsf T}\mathbf S\mathbf X = 1$. The time-dependent
Hartree-Fock equation is

$$ i\,\frac{d\mathbf C}{dt} = \mathbf F'(t)\,\mathbf C,\qquad
\mathbf F' = \mathbf X^{\mathsf T}\mathbf F[D(t), t]\,\mathbf X,\qquad
D = 2\,\mathbf X\mathbf C\mathbf C^\dagger\mathbf X^{\mathsf T}. \label{eq:rt-eom} $$

The orbitals are complex, so $D$ is complex Hermitian. Split it into
$D = R + iQ$ with $R$ symmetric and $Q$ antisymmetric. The two parts enter the
Fock matrix differently. The Coulomb matrix contracts $D_{\lambda\sigma}$
with $(\mu\nu|\lambda\sigma)$, which is symmetric in $\lambda\sigma$, so $Q$
drops out. The exchange matrix contracts $D$ with $(\mu\lambda|\nu\sigma)$,
which has no such symmetry, and both parts survive:

$$ \mathbf F = \mathbf h + \mathbf J[R] - \tfrac{c_x}{2}\big(\mathbf K[R] + i\,\mathbf K[Q]\big)
+ \mathbf V_{xc}[R] + \mathbf E(t)\cdot\mathbf r, \label{eq:rt-fock} $$

with $\mathbf K[Q]^{\mathsf T} = -\mathbf K[Q]$, so that $\mathbf F$ is
Hermitian. $c_x$ is 1 for Hartree-Fock, 0 for LDA and GGA, and the exact
exchange fraction of a global hybrid. The semilocal density and its gradient
are real and see only $R$. A meta-GGA is different: its kinetic energy density
needs a correction from the current that $Q$ carries, which is not implemented,
so meta-GGAs are refused.

The energy without the field interaction is

$$ E = E_{nn} + \mathrm{Tr}[\mathbf hR] + \tfrac12\mathrm{Tr}[\mathbf J[R]R]
- \tfrac{c_x}{4}\sum_{\mu\nu}\big(K[R]_{\mu\nu}R_{\mu\nu} + K[Q]_{\mu\nu}Q_{\mu\nu}\big) + E_{xc}[R], \label{eq:rt-energy} $$

the cross terms of $\mathrm{Tr}[\mathbf K[D]D]$ vanishing by symmetry.

<!-- excerpt: ferric-rt/src/hamiltonian.rs::complex_fock -->
```rust
        let exchange: &[&Array2<f64>] = if self.c_x == 0.0 { &[] } else { &[re, im] };
        let (j, k) = build_multi_jk(
            self.ctx,
            self.prep,
            self.bounds,
            self.thresh,
            &[re],
            exchange,
        )?;
        let mut f_re = &self.h + &j[0];
        // Tr[hR] + ½ Tr[J[R] R]; J[Q] = 0.
        // ...
        if let [k_re, k_im] = k.as_slice() {
            f_re.scaled_add(-0.5 * self.c_x, k_re);
            f_im.scaled_add(-0.5 * self.c_x, k_im);
            // Tr[K[D] D] = K[R]·R + K[Q]·Q; the cross terms vanish.
            energy -= 0.25 * self.c_x * (dot(k_re, re) + dot(k_im, im));
        }
```

`build_multi_jk` contracts every integral with each image separately and never
folds two of them by assuming $D = D^{\mathsf T}$. $R$ and $Q$ share one pass
over the integrals. The test
`ferric-rt/tests/rt.rs::exchange_of_an_antisymmetric_density_matches_brute_force`
compares it with a term-by-term contraction.

> **Verified equation @eq:rt-fock** · the Fock matrix of a complex density
>
> For symbolic integrals with the symmetry of real orbitals, $\mathbf J[Q] = 0$,
> $\mathbf K[Q]$ is antisymmetric and nonzero, $\mathbf F$ is Hermitian and
> $\mathbf F$ is the derivative of equation @eq:rt-energy.
>
> | | |
> |---|---|
> | Proof | `scripts/rt_tddft_sympy.py`, claims C1, C2 |
> | Negative control | flipping the sign of $\mathbf K[Q]$ or dropping it fails C2 |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rt/src/hamiltonian.rs::complex_fock` |
> | Code test | `exchange_of_an_antisymmetric_density_matches_brute_force` in `crates/ferric-rt/tests/rt.rs` |
>
> <!-- verified: id=rt.fock; script=scripts/rt_tddft_sympy.py; claim=C2; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rt/src/hamiltonian.rs::complex_fock; rust_test=ferric-rt/tests/rt.rs::exchange_of_an_antisymmetric_density_matches_brute_force; registry=rt-tddft -->

## The integrator {#rt-integrator}

The second-order Magnus method freezes $\mathbf F'$ at the middle of the step:

$$ \mathbf C(t+\Delta t) = e^{-i\mathbf F'(t+\Delta t/2)\,\Delta t}\,\mathbf C(t),\qquad
\mathbf C(t+\Delta t/2) = e^{-i\mathbf F'(t+\Delta t/2)\,\Delta t/2}\,\mathbf C(t). \label{eq:rt-magnus} $$

$\mathbf F'(t+\Delta t/2)$ depends on the orbitals at the midpoint, which
depend on it. The code iterates the two until the largest change of $\mathbf F'$
is below the midpoint tolerance, and fails with an error if it does not converge.
The exponential is taken through the eigenvectors of $\mathbf F'$, so it is
unitary to rounding: the electron count and $\mathbf P^2 = 2\mathbf P$
($\mathbf P = 2\mathbf C\mathbf C^\dagger$) are kept at any step size.

The step is time reversible. Run it backwards from $\mathbf C(t+\Delta t)$ with
the same $\mathbf F'$: the backward midpoint is
$e^{+i\mathbf F'\Delta t/2}\mathbf C(t+\Delta t) = e^{-i\mathbf F'\Delta t/2}\mathbf C(t)$,
the forward midpoint. So the same $\mathbf F'$ is self-consistent in both
directions, and the backward step returns $\mathbf C(t)$. The error per step is
third order and the error of a propagation is second order in $\Delta t$. After
a pulse has ended the energy is not exactly constant: it wanders within a band
that falls as $\Delta t^2$.

<!-- excerpt: ferric-rt/src/propagate.rs::step -->
```rust
        for builds in 1..=self.max_iter {
            let c_mid = propagator_apply(&f, 0.5 * dt, &self.c)?;
            let (re, im) = self.density_of(&c_mid);
            let new = self.to_orthonormal(&h.evaluate(&re, &im, mid)?.fock);
            error = (&new - &f).iter().fold(0.0, |m, z| m.max(z.norm()));
            f = new;
            if error < self.tol {
                self.c = propagator_apply(&f, dt, &self.c)?;
```

The starting guess for $\mathbf F'$ is extrapolated from the last two steps.
It changes the number of Fock builds, not the converged step.

> **Verified equation @eq:rt-magnus** · reversibility and order of the step
>
> On a random nonlinear model, a step followed by its reverse returns the
> orbitals, and the error against a Runge-Kutta reference falls as $\Delta t^2$.
>
> | | |
> |---|---|
> | Proof | `scripts/rt_tddft_sympy.py`, claims C3, C4, C5, C8 |
> | Negative control | using $\mathbf F'$ at the start of the step fails C4 and C5 |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rt/src/propagate.rs::step` |
> | Code test | `matches_the_pyscf_propagation_step_by_step` in `crates/ferric-rt/tests/rt.rs` |
>
> <!-- verified: id=rt.magnus; script=scripts/rt_tddft_sympy.py; claim=C4; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rt/src/propagate.rs::step; rust_test=ferric-rt/tests/rt.rs::matches_the_pyscf_propagation_step_by_step; registry=rt-tddft -->

## Fields, kick and spectrum {#rt-spectrum}

In the length gauge an electron in a uniform field has the potential
$+\mathbf E(t)\cdot\mathbf r$, and the dipole moment is
$\boldsymbol\mu = \sum_A Z_A\mathbf R_A - \mathrm{Tr}[\mathbf r R]$, about the
coordinate origin. Three time dependences are built in
(`ferric-rt/src/field.rs::Pulse`): a continuous wave
$E_0\sin(\omega t + \varphi)$, a Gaussian pulse
$E_0 e^{-(t-t_c)^2/2\sigma^2}\cos(\omega(t-t_c)+\varphi)$ and the delta kick
$\mathbf E = \kappa\,\mathbf n\,\delta(t)$. The kick is not part of
$\mathbf F(t)$: integrating equation @eq:rt-eom over $t = 0$ gives the unitary
$\mathbf C(0^+) = e^{-i\kappa\,\mathbf X^{\mathsf T}(\mathbf n\cdot\mathbf r)\mathbf X}\,\mathbf C(0^-)$.

For a weak kick the response is linear:
$\mu_n(t) - \mu_n(0) = \sum_k A_k\sin\omega_k t$. The frequencies $\omega_k$
are the excitation energies of the full response problem of section
@sec:response, not of the Tamm-Dancoff approximation, because
linearizing equation @eq:rt-eom keeps both the $\mathbf A$ and the
$\mathbf B$ couplings. The polarizability is

$$ \alpha_{nn}(\omega) = \frac1\kappa\int_0^T\big(\mu_n(t) - \mu_n(0)\big)\,e^{(i\omega - \gamma)t}\,dt, \label{eq:rt-alpha} $$

and the dipole strength function $S_{nn}(\omega) = (2\omega/\pi)\,\mathrm{Im}\,\alpha_{nn}(\omega)$
has the oscillator strength of each transition as the area of its peak. Each
peak has half width $\gamma$, and lines closer than about $2\pi/T$ are not
resolved: 100 au of propagation resolves 0.06 Hartree. The isotropic spectrum
is the average of three runs, kicked along $x$, $y$ and $z$. At $\gamma = 0$,
$\omega = 0$ one mode gives $\alpha(0) = \sum_k A_k/(\omega_k\kappa)$, the
static polarizability of the SCF.

> **Verified equation @eq:rt-alpha** · the linear response of the propagation
>
> Linearizing the equation of motion of a random model about its ground state
> gives the eigenvalues of $[[\mathbf A,\mathbf B],[-\mathbf B,-\mathbf A]]$;
> one kicked mode has the Lorentzian pair of equation @eq:rt-alpha.
>
> | | |
> |---|---|
> | Proof | `scripts/rt_tddft_sympy.py`, claims C6, C7 |
> | Negative control | without $\mathbf K[Q]$ the frequencies miss the response roots |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-rt/src/spectrum.rs::kick_spectrum` |
> | Code test | `a_weak_kick_gives_the_linear_response_of_the_same_scf` in `crates/ferric-rt/tests/rt.rs` |
>
> <!-- verified: id=rt.response; script=scripts/rt_tddft_sympy.py; claim=C7; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-rt/src/spectrum.rs::kick_spectrum; rust_test=ferric-rt/tests/rt.rs::a_weak_kick_gives_the_linear_response_of_the_same_scf; registry=rt-tddft -->

## What is not done {#rt-limits}

- Closed shells only. No open shells, meta-GGAs, range-separated or double
  hybrids, VV10, solvation or relativistic Hamiltonians: each is refused.
- Exact four-centre J and K only. A density-fitted SCF reference is refused.
- One Fock build per midpoint iteration, several per step (six on average for
  water/STO-3G at $\Delta t = 0.2$ au and the default tolerance), plus one to
  record each sample. A spectrum needs thousands of steps.
- No checkpoint: an interrupted run starts again.
- Fixed nuclei, no absorbing boundary, so no ionization, and no periodic
  systems.
