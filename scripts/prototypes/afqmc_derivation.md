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
