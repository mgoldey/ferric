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

## Results

Systems: H2 at 0.7414 A (STO-3G, 6-31G), H2 at 2.2 A (STO-3G), water (STO-3G,
O (0, 0, 0.1173), H (0, +-0.7572, -0.4692) A). Every FCI number is full CI on
the same fitted integrals. Runs used one BLAS thread on a loaded 12-core
machine. All energies in Ha, differences in mHa, errors one sigma.

### Deterministic (`checks`, 34/34 pass)

| Check | Result |
|---|---|
| Rebuilt H: RHF energy - ferric RI-J/RI-K RHF (H2, H2/6-31G, water) | <= 2e-13 |
| `<T|H_rebuilt|T>` - SCF energy | <= 3e-14 |
| Local energy of the trial - its variational energy (RHF, UHF) | <= 3e-14 |
| Local energy of random complex walkers vs CI space | <= 3e-14 |
| `exp(-dt h'/2)` vs `scipy.linalg.expm` | <= 1e-15 |
| Taylor propagator at dt=0.01 vs `expm` | <= 1.5e-12 |
| Force-bias cancellation, `|d log w/dx| / sqrt(dt)` at dt=1e-6 | 1.4e-7 |
| Force-bias shift identity (quadrature, one field) | 2e-17 |
| Quadrature order, one field (H2/6-31G) | 3.00 (derived 3) |
| Quadrature order, two and three fields | 1.96, 1.98 (derived 2) |
| Exact two-determinant trial: local energy, and a whole phaseless run | E_FCI to 1e-15 |
| Same seed; walkers processed in reverse order | identical |
| Field compression changes `(pq|rs)` by | 7e-15 |

`replay` repeats the per-step quantities with PySCF's CI contraction code (no
Green's function, no orbital rotation): over 100 steps (water 20) with the same
fields, log weights agree to 1e-13, local energies and force bias to 1e-13 or
better. It shares `h'` and the phaseless formula with the main code, so it
checks neither of those.

The first version of the quadrature test expected the wrong order for two of
its cases (one field of H2/STO-3G commutes with `h'`, two fields of it cancel
by symmetry). The cases were changed, not the tolerance.

### Free projection, beta = 4 (`free`, `fit`)

H2: 6 seeds of 100000 walkers per dt. Water: 3 seeds of 40000.

| System | dt | E - E_FCI |
|---|---|---|
| H2 | 0.1 | -0.148 +- 0.152 |
| H2 | 0.05 | +0.163 +- 0.091 |
| H2 | 0.025 | +0.217 +- 0.164 |
| H2 | dt -> 0 (line, chi2/dof 0.20) | **+0.402 +- 0.175 (2.3 sigma)** |
| water | 0.0625 | -2.0 +- 3.4 |
| water | 0.04 | +4.7 +- 5.2 |
| water | 0.025 | +0.008 +- 0.604 |
| water | dt -> 0 (line, chi2/dof 1.07) | +0.8 +- 2.4 |

The first three H2 seeds gave the same picture (dt -> 0: +0.62 +- 0.29); seeds
4 to 6 were added after seeing that.

Against the exact E(beta) at beta = 2, 3, 4 the nine H2 points are all within
1.5 sigma. The H2 extrapolation is what misses: the fitted slope at beta = 4,
-5 +- 3 mHa per a.u., has no counterpart at beta = 2 or 3 (0.2 +- 1.4, -1.2 +-
1.5). E(beta=4) - E_FCI is 0.03 mHa for H2 and 0.11 for water.

Water at dt >= 0.04 is useless: error bars of 3 to 16 mHa that differ between
seeds by more than they claim. The average phase there is 0.88 to 1.00, so
this is heavy tails rather than a sign problem. A likely factor, not tested, is
dt times the oxygen 1s energy (about 2 at dt = 0.0625).

Added after the results above, and not part of the verdict: the same H2 study
without force bias (3 seeds per dt) has error bars of 0.05 mHa. Extrapolated to
dt -> 0 it differs from the exact E(beta) by +0.011, +0.006 and +0.119 +- 0.062
at beta = 2, 3, 4 (chi2/dof 0.02 to 1.2), and from E_FCI at beta = 4 by +0.151
(2.4 sigma). The estimator without force bias is the better one here, and the
beta = 4 excess does not disappear with it, though it is 1.9 sigma against
E(beta).

### Phaseless (`phaseless`, `fit-phaseless`)

| Run | walkers | dt | E - E_FCI | plateau |
|---|---|---|---|---|
| H2 | 400 | 0.02 | +0.421 +- 0.235 | yes |
| H2 | 400 | 0.01 | +0.085 +- 0.254 | yes |
| H2 | 400 | 0.005 | +0.322 +- 0.174 | yes |
| H2 | dt -> 0 (chi2/dof 0.87) | | +0.222 +- 0.235 | |
| H2 | 100 | 0.01 | +0.125 +- 0.191 | yes |
| H2 | 1600 | 0.01 | +0.126 +- 0.129 | yes |
| water | 400 | 0.02 | +0.039 +- 0.439 | no |
| water | 400 | 0.01 | -0.299 +- 0.437 | yes |
| water | 400 | 0.005 | +0.574 +- 0.383 | yes |
| water | dt -> 0 (chi2/dof 1.74) | | +0.479 +- 0.489 | |
| water | 100 | 0.01 | +0.036 +- 0.358 | yes |
| water | 1600 | 0.01 | -0.486 +- 0.292 | yes |
| H2/6-31G | 400 | 0.01 | -0.128 +- 0.200 | yes |
| H2 at 2.2 A, UHF trial | 400 | 0.01 | +4.04 +- 0.21 | no |
| H2 at 2.2 A, RHF trial | 400 | 0.01 | +86.7 +- 2.2 | no |
| H2 at 2.2 A, RHF trial | 400 | 0.005 | +85.3 +- 2.9 | no |

The first 1600-walker runs were 25 to 50 a.u. long, too short for a plateau;
the rows above are longer repeats (H2 200 a.u., water 100 a.u.). "Plateau" is
the rule in `blocking`; it is a weak test with 25 blocks, and the reported
error is the value at the plateau, which some tables exceed by up to 17% at the next
level. One early 200-walker H2 run at dt = 0.02 gave +1.33 +- 0.34, higher
than the 400-walker run at the same dt; nothing else reproduces a
population effect.

Water agrees with FCI within its error bars. This does not resolve the
phaseless bias, which is below about 0.6 mHa here: water near equilibrium has
almost no phase problem (per-step angle 0.01 rad rms, average phase in free
projection above 0.97). The exact-trial and replay checks, and the large bias
for stretched H2, show that the runs are not trivially returning FCI.

### A failure the thresholds did not cover: stretched H2

With the RHF trial at 2.2 A, free projection **with** force bias does not
follow E(beta):

| beta | exact E(beta) | with force bias | without (`--no-force-bias`) |
|---|---|---|---|
| 2 | -0.859465 | -0.849813 +- 0.007132 | -0.858419 +- 0.000745 |
| 4 | -0.912043 | -0.855142 +- 0.002820 | -0.913091 +- 0.000699 |
| 6 | -0.931495 | -0.856985 +- 0.005038 | -0.931066 +- 0.001195 |

(dt = 0.025, 40000 walkers.) The error bars with force bias are wrong by an
order of magnitude. The shift identity holds to rounding, so the inference is
a sampling failure, not a formula error: the force bias steers walkers away
from the zeros of `<T|phi>`, where `W E_L` does not vanish, and the few that
get there carry weight the estimate needs. This is inference; the tail
distribution was not measured.

The phaseless value is affected too. Without force bias the same run (100 a.u.)
gives -0.9071 +- 0.0028, a bias of +34 mHa instead of +85. Which of the two a
reference AFQMC code gives for these integrals is not known here.

### Deliberate breakage (`mutants`)

| Broken on purpose | Caught by | Not caught by |
|---|---|---|
| Normal-ordering correction dropped | `<T|H_rebuilt|T>` (all three systems); quadrature order (all three cases) | replay (shares `h'`); H2 free projection (1.4 sigma); H2 phaseless only marginally (2.4 sigma) |
| Force-bias sign flipped | `|d log w/dx|` (all three systems); replay; H2 phaseless (+9 mHa) | energies, quadrature, SCF checks; free projection (unbiased for any shift) |

### Missing

- **No independent AFQMC value.** ipie is not installed, no other AFQMC code
  was found, and no published value uses these fitted integrals. The phaseless
  formula is checked only for self-consistency and in the exact-trial limit.
- No UHF walkers for open shells, no frozen core, no multi-determinant trial
  beyond the H2 check.
- Nothing above 7 basis functions in the many-electron case.
- The clipping of the force bias, hybrid and local energy was not varied.

## Cost of a Rust version

M basis functions, N occupied per spin, X fields (at most M(M+1)/2 exactly; a
few times M with Cholesky truncation), K Taylor order (6 is enough at dt 0.01).
Per walker and step:

| Operation | Flops scale | Note |
|---|---|---|
| Build `sum_P y_P B^P` | X M^2 | real B, complex y: two matrix-vector products; batch over walkers to get GEMM |
| Propagate the orbitals | K M^2 N | complex GEMM |
| Overlap, inverse | M N^2 + N^3 | LU |
| Force bias | X M N | with half-rotated `T' B` |
| Local energy (every 10 steps) | X M N^2 | exchange; the term that grows as N^4 |

Memory: B takes `8 X M^2` bytes (M = 100, X = 500: 40 MB; M = 500, X = 2500:
5 GB, which needs Cholesky truncation, THC or out-of-core), half-rotated B
`8 X M N`, walkers `16 W M N` (400 walkers, M = 500, N = 50: 160 MB).

Prototype speed: 9 us (H2) and 52 us (water) per walker-step, on a loaded
machine and dominated by numpy overhead. For M = 100, N = 20, X = 500 the
table gives about 4e7 flops per walker-step, of order 2 ms per core; 400
walkers for 10^4 steps would then be a few core-hours. These two numbers are
estimates, not measurements.

Reuse:

- `ferric-integrals` three-index integrals and `ferric-mo` (`mo_factors`,
  `metric_factor`) for `B^P_pq`.
- `ferric-md`'s `Xoshiro256pp`: one generator per (seed, walker slot), seeded
  through SplitMix64. It has no jump function; move it to `ferric-core` rather
  than depend on `ferric-md`.
- `ferric-tensors` is `f64` only: usable for the half-rotation, not for complex
  walkers. Those need `Complex64` GEMM and LU, or split real and imaginary
  parts (B is real).
- `ferric-ci` as the FCI oracle in tests, on the same integrals.

## Go / no-go

**NO-GO for now, on the thresholds as written.**

| Threshold | Outcome |
|---|---|
| 1 deterministic | pass |
| 2 free projection at smallest dt, beta = 4 | pass: H2 +0.22 +- 0.16, water +0.01 +- 0.60 |
| 3 time step | **fail**: H2 free extrapolation +0.40 +- 0.18 (2.3 sigma). Water passes only because its error bar is 2.4 mHa |
| 4 walker number | pass, after lengthening the 1600-walker runs |
| 5 reproducibility | pass |

The miss is marginal and looks statistical: every point agrees with the exact
E(beta). The larger reason to wait is not in the table. For stretched H2 the
force-biased estimator fails with confident error bars, and the phaseless value
depends by 50 mHa on the force bias, with no outside code to say which is
right. A Rust crate would inherit both.

What would change the answer, in this order:

1. One comparison with ipie (or another AFQMC code) on these integrals, written
   out as FCIDUMP, at H2 equilibrium, H2 at 2.2 A and water.
2. A free projection that does not use the force bias by default, and a tail
   diagnostic on the weights so that an untrustworthy error bar is reported.
3. A new H2 and water time-step study with thresholds fixed in advance,
   including a stretched bond.

## Rerunning

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    python afqmc_proto.py checks      # about 10 s
    python afqmc_proto.py replay      # about 30 s
    python afqmc_proto.py mutants     # about 3 min
    # free projection: H2 seeds 1..6, dt 0.1 0.05 0.025 (1 to 5 min a run)
    python afqmc_proto.py free h2 --dt 0.025 --walkers 100000 --seed 1 --save fh_0.025_1.npz
    # water seeds 1..3, dt 0.0625 0.04 0.025 (3 to 10 min a run)
    python afqmc_proto.py free water --dt 0.025 --walkers 40000 --seed 1 --save fw_0.025_1.npz
    python afqmc_proto.py fit h2 fh_*.npz
    # phaseless: the walkers, dt, run length and seed of each table row
    python afqmc_proto.py phaseless h2    --dt 0.01 --walkers 400  --run 200 --seed 1 --save a.npz
    python afqmc_proto.py phaseless h2    --dt 0.01 --walkers 100  --run 800 --seed 2
    python afqmc_proto.py phaseless h2    --dt 0.01 --walkers 1600 --run 200 --seed 3
    python afqmc_proto.py phaseless water --dt 0.01 --walkers 400  --run 100 --seed 1
    python afqmc_proto.py phaseless water --dt 0.01 --walkers 100  --run 400 --seed 2
    python afqmc_proto.py phaseless water --dt 0.01 --walkers 1600 --run 100 --seed 3
    python afqmc_proto.py phaseless h2-stretched --trial uhf --dt 0.01 --walkers 400 --run 100
    python afqmc_proto.py fit-phaseless h2 a.npz b.npz c.npz

H2 dt = 0.02 and 0.005 and water dt = 0.02 and 0.005 use the same command as
the 400-walker row with that `--dt`. H2/6-31G and the stretched H2 RHF rows use
`--run 100`. The stretched H2 free projection is
`free h2-stretched --dt 0.025 --walkers 40000 --beta 2 4 6` with and without
`--no-force-bias`. The phaseless value without force bias (-0.9071) came from a
one-off override of `Propagator.force_bias`, not from a command of the script.
