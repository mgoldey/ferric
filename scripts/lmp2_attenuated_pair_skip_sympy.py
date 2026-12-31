#!/usr/bin/env python3
"""Sympy and numpy proofs behind the pair skip of the integral-direct LMP2.

Conventions: book/src/13-local-mp2/02-integral-direct.md, section "Proving a pair
empty"; crates/ferric-mp2/src/lmp2_pair_skip.rs. The bound of the integrals of a pair
is checked in scripts/lmp2_robust_local_fit_sympy.py [bound].

Claim 1 (the attenuated kernels are positive definite). The Fourier
transform of erfc(w r)/r is 4 pi (1 - exp(-k^2/(4 w^2)))/k^2 > 0, so every
metric block is positive definite and the local fits have a minimum. Symbolic.

Claim 2 (the Fock-dressed gate). With |g_cb| <= G for every element of the
pair block, D_c = f_cc + min f_vv - 2 max f_oo > 0 and
w_a = sum_{c != a} max(|F_ac|, |F_ca|)/D_c, every element of the dressed
gate g~ = g + F' t0 + t0 F' (t0 = -g/Delta) obeys |g~_ab| <= G (1 + w_a + w_b)
<= G (1 + 2 max_a w_a). Checked on random Fock matrices and pair blocks.

Every check is an assert, so a failure exits nonzero with an AssertionError.
Mutation (recorded in crates/ferric-python/tests/test_derivation_scripts.py):
  - drop the Fock weights from the dressed bound (marker "claim 2: dressed").

Run: python scripts/lmp2_attenuated_pair_skip_sympy.py
"""

import numpy as np
import sympy as sp


def section(title):
    print(f"\n=== {title}")


# ---------------------------------------------------------------------------
# Claim 1: erfc kernel is positive definite
# ---------------------------------------------------------------------------
section("claim 1: FT[erfc(w r)/r] = 4 pi (1 - exp(-k^2/4w^2))/k^2 > 0")
rr, k, w = sp.symbols("r k w", positive=True)
ft = sp.integrate(
    4 * sp.pi * rr**2 * sp.erfc(w * rr) / rr * sp.sin(k * rr) / (k * rr), (rr, 0, sp.oo)
)
ft = sp.simplify(ft)
target = 4 * sp.pi * (1 - sp.exp(-(k**2) / (4 * w**2))) / k**2
assert sp.simplify(ft - target) == 0, f"claim 1: FT FAILED: {ft}"
for kv in [0.01, 0.5, 3.0, 40.0]:
    for wv in [0.2223, 1.0]:
        assert float(target.subs({k: kv, w: wv})) > 0
print(f"FT = {target}; positive at every sampled (k, w)")

# ---------------------------------------------------------------------------
# Claim 2: Fock-dressed gate bound
# ---------------------------------------------------------------------------
section("claim 2: |g~| <= G (1 + 2 max w)")
rng = np.random.default_rng(20261124)
worst = 0.0
for trial in range(300):
    nv = rng.integers(2, 7)
    fv = np.sort(rng.uniform(0.3, 2.0, nv))
    fo = rng.uniform(-1.5, -0.4, 2)
    F = rng.standard_normal((nv, nv)) * 0.1
    F = 0.5 * (F + F.T)
    np.fill_diagonal(F, fv)
    g = rng.standard_normal((nv, nv))
    if trial % 2 == 0:
        g = np.sign(g)  # every element at the bound
    G = np.abs(g).max()
    Fp = F - np.diag(np.diag(F))
    t0 = -g / (fv[:, None] + fv[None, :] - fo.sum())
    gt = g + Fp @ t0 + t0 @ Fp
    D = fv + fv.min() - 2 * fo.max()
    assert (D > 0).all()
    wv = (np.abs(Fp) / D[None, :]).sum(axis=1)  # claim 2: dressed
    dressed = G * (1 + 2 * wv.max())
    assert np.abs(gt).max() <= dressed * (1 + 1e-12), "claim 2: dressed FAILED"
    worst = max(worst, np.abs(gt).max() / dressed)
print(f"dressed bound holds; max ratio = {worst:.3f}")
assert worst > 0.5, "claim 2: dressed bound never approached (test is vacuous)"

print("\nall claims hold")
