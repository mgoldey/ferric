# Auxiliary-field QMC on density-fitted integrals: derivation and go / no-go

Prototype: `afqmc_proto.py` (numpy, no Rust).

## Acceptance thresholds (fixed before any sampling run)

GO only if all of these hold. FCI always means full CI on the same
density-fitted integrals as the QMC run.

1. Deterministic checks: rebuilt Hamiltonian, RHF energy and trial local energy
   agree to 1e-8 Ha; the one-body propagator matches `scipy.linalg.expm` to
   1e-10; the Gaussian-quadrature average over the field converges to
   exp(-dt H) with the order derived below (slope within 0.3).
2. Free projection: for H2 and for one case with more than two electrons,
   |E - E_FCI| <= 2 sigma with sigma <= 1.0 mHa.
3. Time step: at least three steps; a straight line in dt fits with
   chi^2 per degree of freedom <= 3, and the free-projection extrapolation
   agrees with FCI within 2 sigma.
4. Walker number (phaseless): the two largest populations agree within 2
   combined sigma, with sigma <= 1.0 mHa each, and the blocking analysis has
   reached a plateau.
5. The same seed reproduces the same numbers.

The phaseless bias itself has no pass threshold. It is reported. A phaseless
energy for water that equals FCI within a very small error bar is treated as a
reason to audit, not as success.

Artifact hypothesis. If the implementation is right, free projection follows the
exact E(beta) = <HF|H e^(-beta H)|HF> / <HF|e^(-beta H)|HF> at every beta and
the deviation at finite dt shrinks linearly. A wrong one-body term, scalar or
estimator gives a deviation from E(beta) that does not shrink with dt.

## Hamiltonian

`build` fits the integrals as `(pq|rs) = sum_P B^P_pq B^P_rs` with
`B = V^(-1/2) (Q|pq)`, `V = (P|Q)` (`compute_metric_2c`, `compute_eri3_mo`,
auxiliary basis def2-universal-jkfit). The orbitals p, q are the canonical MOs
of ferric's RHF with exact integrals; any orthonormal set would do. `hcore` is
PySCF's, on ferric's own shells (`pyscf_on_ferric_shells`); `build` rejects it
unless `C' S C = 1` to 1e-8.

The auxiliary index can be rotated by any orthogonal matrix without changing
`sum_P B B`. `build` takes the SVD of `B` and drops singular values below 1e-10
of the largest, which leaves at most M(M+1)/2 fields (28 for water/STO-3G).

With `E_pq = sum_spin a+_p a_q`,

    H = E_nuc + sum h_pq E_pq + 1/2 sum_P sum_pqrs B^P_pq B^P_rs a+_p a+_r a_s a_q.

Normal ordering: `a+_p a+_r a_s a_q = E_pq E_rs - delta_qr E_ps`. With
`L_P = sum_pq B^P_pq E_pq`,

    H = E_nuc + sum (h - 1/2 sum_P B^P B^P)_pq E_pq + 1/2 sum_P L_P^2.

Mean-field subtraction: with numbers `lbar_P = 2 sum_i B^P_ii` (the trial's
`<L_P>`), `1/2 L^2 = 1/2 (L - lbar)^2 + lbar L - 1/2 lbar^2`, so
(`Ham.set_shift`)

    H = e0 + sum h'_pq E_pq + 1/2 sum_P v_P^2,   v_P = L_P - lbar_P
    h' = h - 1/2 sum_P B^P B^P + sum_P lbar_P B^P
    e0 = E_nuc - 1/2 sum_P lbar_P^2

The identity is exact for any `lbar`; the choice only affects variance and the
phaseless bias.

## Propagator

    exp(-dt H) ~ exp(-dt e0) exp(-dt/2 H') exp(-dt/2 sum v_P^2) exp(-dt/2 H')

and, for each field, `exp(-dt/2 v^2) = int dx N(x) exp(i sqrt(dt) x v)` with
`N` the unit normal density. So (`Propagator.apply`, the scalar in
`Propagator.step`)

    B(x) = exp(-dt e0) exp(-i sqrt(dt) x.lbar)
           exp(-dt h'/2) exp(i sqrt(dt) sum_P x_P B^P) exp(-dt h'/2)

acts on each spin's occupied orbital matrix by these M x M exponentials
(Thouless). The middle one is a Taylor series to order 8.

Order of the error. Splitting `h'` symmetrically costs O(dt^3) per step. Taking
all fields in one exponential costs more: expanding
`<exp(i sqrt(dt) x.v)> - exp(-dt/2 sum v^2)`, the difference starts at

    dt^2/24 sum_PQ (v_P v_Q v_P v_Q + v_P v_Q v_Q v_P - 2 v_P v_P v_Q v_Q)

which vanishes when the `v_P` commute. So one field gives a per-step error of
order dt^3, several non-commuting fields order dt^2, and the energy error at
fixed beta is linear in dt. `quadrature_order` measures both orders. (With two
fields of H2/STO-3G the dt^2 term happens to vanish by symmetry, so that case
is not used as a test.)

## Importance sampling and force bias

A walker is a pair of complex matrices `phi` with a weight `w`; it stands for
`w |phi> / <T|phi>`. Shifting the integration variable by a complex `xbar`,

    int dx N(x) f(x) = int dx N(x) exp(x.xbar - xbar.xbar/2) f(x - xbar),

so each step multiplies the weight by (`Propagator.step`)

    I = <T|B(x - xbar) phi> / <T|phi>  *  exp(x.xbar - xbar.xbar/2)

where `B` includes the `e0` and `lbar` scalars. Expanding `log I` to first
order in sqrt(dt), the terms linear in `x` cancel for
(`Propagator.force_bias`)

    xbar_P = -i sqrt(dt) (<T|L_P|phi>/<T|phi> - lbar_P).

`|xbar_P|` is capped at 1. In free projection any `xbar` gives an unbiased
average, so a wrong `xbar` shows only in the variance.

## Estimators

For one determinant (`Trial.estimate`): `theta = phi (T' phi)^-1`,
`G = theta T'`, `<E_pq> = sum_spin G_qp`, and `<T|phi>` is the product of
`det(T' phi)` over spins. With `X^P = T' B^P theta` (n x n, per spin),

    <L_P> = sum_spin tr X^P
    E_L = E_nuc + sum_spin tr(T' h theta)
          + 1/2 sum_P [ <L_P>^2 - sum_spin tr(X^P X^P) ]

with the plain `h`, not `h'`. A trial `sum_k c_k D_k` averages each quantity
with weights `c_k <D_k|phi>`.

## Free projection

`free_projection` accumulates complex `W = prod I` for independent walkers and
evaluates `E(beta) = sum W E_L / sum W`. Errors are jackknife over batches of
independent walkers (`jackknife`), so there is no autocorrelation. The result
is compared with the exact `E(beta)` from the CI matrix (`exact_beta`), which
tests the sampling at every beta, and with E_FCI.

## Phaseless constraint

`phaseless` replaces the complex factor by (hybrid form)

    E_h = e0 - Re[log(<T|phi'>/<T|phi>) - i sqrt(dt) y.lbar + x.xbar - xbar.xbar/2] / dt
    w'  = w exp(-dt (E_h - E_shift)) max(0, cos(dtheta))
    dtheta = Im[ log(<T|phi'>/<T|phi>) - i sqrt(dt) y.lbar ],    y = x - xbar

`dtheta` is the phase of the overlap ratio of the full mean-field-subtracted
propagator, without the Gaussian shift factor. This is the choice of
Al-Saidi, Zhang and Krakauer (J. Chem. Phys. 124, 224101, 2006) as recalled
here, not checked against the paper's text or against another code. `E_h` and
`E_L` are clipped to `E_shift +- sqrt(2/dt)`.

The estimator is `sum w Re E_L / sum w`, accumulated every 0.1 a.u. after
equilibration. Orbitals are QR-orthonormalised every 0.1 a.u. (estimators and
overlap ratios do not depend on their scale). Walkers are reconfigured by
systematic resampling (`comb`) every 0.2 a.u. and the shift follows the total
weight. Errors come from Flyvbjerg-Petersen blocking of 0.5 a.u. blocks
(`blocking`).

Random numbers: each walker slot has its own Philox stream keyed on
(seed, slot) (`Fields`), and the resampling has a separate one, so the order in
which walkers are processed does not matter.
