# Subspace-projected coupled cluster across geometry and nuclear charge (prototype, idea #8)

VERDICT: **GO on the brainstorm's accuracy, certificate and alchemical criteria; PARTIAL on the speed claim**
(see Verdict). Every number below comes from a script in this directory; `results/summary.md` is the
machine-generated table dump, `results/*.json` the raw per-point data.

## What was built
Reuses `../learned-cc/lcc.py` (numpy spin-orbital T1-dressed CCSD, verified against ferric `run_ccsd`
to 1e-9) with the same exact-ERI / frozen-core setup (`sscc.Problem`; 6-31G, 1 frozen core for H2O,
2 for N2; cc-pVDZ for one H2O scan). Oracle at every test point = converged CCSD of the same
equations (not FCI, not (T)): the question is how well the subspace reproduces CCSD.

| file | role |
|---|---|
| `ad.py`, `sscc.py:res_ad` | 100-line reverse-mode autodiff over einsum; the CCSD residual re-written for it (matches `lcc.residuals` to 4e-15) |
| `sscc.py:lagr_grad/solve_lambda` | CCSD **Lambda** equations as `dL/dT = 0`, L = E + <Lambda\|R>, Jacobi+DIIS on the AD gradient |
| `sscc.py:procrustes_rotations/transport` | snapshot amplitudes -> new orbital frame: per-block (occ, virt) orthogonal Procrustes (polar factor of C_k^T S_new C_new) applied to T1/T2 |
| `sscc.py:galerkin` | K x K Newton on `F_j(c) = <Lambda_j\|R(sum_k c_k T_k)> = 0` (Jacobian by forward differences along the K snapshot directions, or Broyden from the previous scan point); `mode="amp"` projects on T_j instead (ablation) |
| `sscc.py:cardinal` | start vector c0(x): Lagrange polynomial (1D) / cubic-RBF + linear (2D) cardinal weights, c0(x_k)=e_k |
| `experiment.py`, `cert_c0.py`, `alch_experiment.py`, `alch.py`, `summarize.py`, `timing.py`, `checks.py` | drivers |

## Verification (`python checks.py`, output in `checks.out`)
1. AD residual == `lcc.residuals` (w=1): 3.6e-15 (E), 3e-17 (R1), 1.1e-16 (R2).
2. AD gradient of L vs central finite differences along a random direction: 5.7e-10 abs.
3. **Lambda is correct**: for a random one-body perturbation V of the MO Hamiltonian (orbitals frozen),
   dE/dlam of converged CCSD by finite differences = 0.177417313 (lam=1e-4) vs the Lagrangian
   first-order formula with the solved Lambda 0.177417596 (diff 2.8e-7, scales as lam^2: 2.8e-5 at 1e-3);
   with Lambda=0 the difference is 6.9e-2. |dL/dT| at the solution 2.2e-10.
4. Transport: H2O r+0.01 A: T2 rms difference to the new converged T2 drops 4.3e-3 -> 5.3e-5 after
   Procrustes; E(transported T) is 0.79 mEh from converged vs 120 mEh without transport.
5. Alchemical setup: at lam=0 my own RHF+frozen-core path reproduces ferric N2 6-31G CCSD E_corr to 7e-11.

## Method notes
* Pairing is the standard one: `<L|R> = sum L1 R1 + 1/4 sum L2 R2` over full antisymmetric tensors.
* **Anything in span(Lambda_j) has zero Galerkin pairing with R(T*)**, so the Galerkin solution cannot
  certify itself: with the left subspace Lambda~ = sum d_j Lambda_j, `Lambda~ . R(T*) = sum d_j F_j = 0`.
  A certificate needs a Lambda outside the span. Two were tried, both for the error `E_exact - E(T*)`:
  * `exactL`: Lambda from the converged CCSD at the test point (validates the theory, not usable);
  * `cheap`: Lambda(c) = sum c_k Lambda_k, then **one Jacobi step of the Lambda equations at T*** (one reverse sweep,
    about 3 builds), certificate = <Lambda_cheap | R(T*)>.
* **Finding that was not in the brief: the bivariational (Lagrangian) energy at the interpolated point is
  already the product.** With `T(c0) = sum c0_k T_k`, `Lambda(c0) = sum c0_k Lambda_k` and ONE residual
  build, `E_L = E(T(c0)) + <Lambda(c0)|R(T(c0))>` is second order in both errors (`cert_c0.py`); its
  correction term is also the error certificate for E(T(c0)). No Galerkin solve is needed.

