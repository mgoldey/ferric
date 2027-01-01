#!/usr/bin/env python3
"""Identities of the closed-shell EOM-CCSD transition properties.

Theory and notation: book/src/16-coupled-cluster/04-eom-ccsd.md. Code:
crates/ferric-cc/src/eom_ccsd_props.rs (`omega_v`, `omega_v_dt`, `z_singles`,
`transition_moments`, `eta`). Every claim asserts; the script exits nonzero on
any mismatch.

The independent route is the determinant space itself: spatial orbitals, alpha
and beta strings as bit patterns, E_pq as a matrix, T = sum t1 E_ai + 1/2 sum
t2 E_ai E_bj, and e^{-T} X e^{T} by the terminating series. Nothing of the
code's intermediates is used there. The functions named after the Rust ones are
transcriptions of the code.

Claims
  C1  (sympy, two occupied, two virtual, symbolic t and V) the singles and
      doubles projections of e^{-T} V e^{T}|0> are `omega_v`, and the
      reference component is 2 tr V_oo + 2 V_ov . t1.
  C2  (sympy, symbolic r, s) the coefficients of R_1 S_1|0> on E_ai E_bj|0>
      are r_p s_q + s_p r_q, and 2 r_p s_p on the diagonal (half-weighted
      basis vector), which gives `z_singles`.
  C3  Random Hamiltonian, converged CCSD: the Lambda value of V,
      E_V + lambda . Omega_V, is the derivative of the CC energy with V added
      to H at fixed orbitals (central difference).
  C4  r0 = <0|H-bar|r> / omega = -lambda . r.
  C5  <0~|V|k> (`transition_moments`) and <k~|V|0> = l . Omega_V equal the
      matrix elements built from the determinant-space operators.
  C6  Two electrons: <0~|V|k><k~|V|0> equals |<0|V|k>|^2 of full CI and omega
      equals the CI excitation energy.

Mutations (each turns the script red):
  - DIAGONAL = 1 (marker "FAIL [C2")
  - REFERENCE_WEIGHT = 0 drops the (lambda . r)(lambda . Omega) term
    (marker "FAIL [C5")
  - Z_WEIGHT = 0 drops the z . Omega term (marker "FAIL [C5")
  - FOO_SIGN = -1 flips the dressed occupied term of omega_v
    (marker "FAIL [C1")

Run: python3 scripts/eom_ccsd_properties_sympy.py
"""

import sys
from itertools import combinations

import numpy as np
import sympy as sp

FAILS = []

DIAGONAL = 2  # weight of lambda_pp r_p in z_singles
REFERENCE_WEIGHT = 1  # weight of -(lambda.r)(lambda.Omega) in <0~|V|k>
Z_WEIGHT = 1  # weight of z.Omega_1 in <0~|V|k>
FOO_SIGN = 1  # sign of the dressed occupied term in omega_v


def max_finite(values):
    """max() of the values, refusing NaN/inf (max(0.0, nan) is 0.0)."""
    values = list(values)
    if not all(np.isfinite(values)):
        raise AssertionError(f"non-finite value in an error reduction: {values}")
    return max(values)


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------- determinant space


class Space:
    """`no` alpha and `no` beta electrons in `no + nv` spatial orbitals."""

    def __init__(self, no, nv):
        self.no, self.nv, self.norb = no, nv, no + nv
        strings = sorted(
            sum(1 << p for p in occ) for occ in combinations(range(self.norb), no)
        )
        index = {s: k for k, s in enumerate(strings)}
        n = len(strings)
        one = np.eye(n, dtype=np.int64)
        self.e = {}
        for p in range(self.norb):
            for q in range(self.norb):
                m = np.zeros((n, n), dtype=np.int64)
                for k, s in enumerate(strings):
                    if not s >> q & 1:
                        continue
                    mid = s ^ (1 << q)
                    if mid >> p & 1:
                        continue
                    sign = (-1) ** bin(s & ((1 << q) - 1)).count("1")
                    sign *= (-1) ** bin(mid & ((1 << p) - 1)).count("1")
                    m[index[mid | (1 << p)], k] = sign
                self.e[p, q] = np.kron(m, one) + np.kron(one, m)
        self.dim = n * n
        self.hf = np.zeros(self.dim, dtype=np.int64)
        self.hf[0] = 1
        nov = no * nv
        self.nov = nov
        self.ex = [self.e[no + a, i] for i in range(no) for a in range(nv)]
        columns = [m @ self.hf for m in self.ex]
        columns = [2 * c for c in columns]
        for p in range(nov):
            for q in range(p + 1):
                c = self.ex[p] @ (self.ex[q] @ self.hf)
                columns.append(c if p == q else 2 * c)
        # Twice the amplitude basis, so the entries stay integers.
        self.twice_basis = np.array(columns).T

    def cluster(self, t1, t2):
        """T as a matrix (object entries for symbols)."""
        no, nv = self.no, self.nv
        total = np.zeros((self.dim, self.dim), dtype=t1.dtype)
        for i in range(no):
            for a in range(nv):
                total = total + self.ex[i * nv + a] * t1[i, a]
                for j in range(no):
                    for b in range(nv):
                        pair = self.ex[i * nv + a] @ self.ex[j * nv + b]
                        total = total + pair * (t2[i, j, a, b] / 2)
        return total

    def similar(self, t, x, vec):
        """e^{-T} x e^{T} vec."""

        def exp(v, sign):
            out, term = v, v
            for k in range(1, 2 * self.no + 2):
                term = t @ term * sign
                term = term / (k if t.dtype != object else sp.Integer(k))
                out = out + term
            return out

        return exp(x @ exp(vec, 1), -1)


def pack(r1, r2, no, nv):
    out = list(r1.ravel())
    for p in range(no * nv):
        i, a = divmod(p, nv)
        for q in range(p + 1):
            j, b = divmod(q, nv)
            out.append(r2[i, j, a, b])
    return np.array(out)


def unpack(x, no, nv):
    r1 = x[: no * nv].reshape(no, nv)
    r2 = np.zeros((no, no, nv, nv), dtype=x.dtype)
    k = no * nv
    for p in range(no * nv):
        i, a = divmod(p, nv)
        for q in range(p + 1):
            j, b = divmod(q, nv)
            r2[i, j, a, b] = r2[j, i, b, a] = x[k]
            k += 1
    return r1, r2


# ------------------------------------------- transcriptions of the Rust


def ein(spec, *ops):
    return np.einsum(spec, *ops, optimize=False)


def theta(x):
    return 2 * x - x.transpose(0, 1, 3, 2)


def blocks(v, no):
    return v[:no, :no], v[:no, no:], v[no:, no:]


def omega_v(v, t1, t2):
    no = t1.shape[0]
    oo, ov, vv = blocks(v, no)
    f_vv = vv - ein("me,ma->ae", ov, t1)
    f_oo = oo + ein("me,ie->mi", ov, t1)
    w1 = ov + ein("ae,ie->ia", vv, t1) - ein("mi,ma->ia", f_oo, t1)
    w1 = w1 + ein("me,imae->ia", ov, theta(t2))
    x = ein("be,ijae->ijab", f_vv, t2) - FOO_SIGN * ein("mj,imab->ijab", f_oo, t2)
    return w1, x + x.transpose(1, 0, 3, 2)


def omega_v_dt(v, t1, t2, r1, r2):
    no = t1.shape[0]
    oo, ov, vv = blocks(v, no)
    f_vv = vv - ein("me,ma->ae", ov, t1)
    f_oo = oo + ein("me,ie->mi", ov, t1)
    df_vv = -ein("me,ma->ae", ov, r1)
    df_oo = ein("me,ie->mi", ov, r1)
    w1 = ein("ae,ie->ia", vv, r1) - ein("mi,ma->ia", f_oo, r1)
    w1 = w1 - ein("mi,ma->ia", df_oo, t1) + ein("me,imae->ia", ov, theta(r2))
    x = ein("be,ijae->ijab", f_vv, r2) - ein("mj,imab->ijab", f_oo, r2)
    x = x + ein("be,ijae->ijab", df_vv, t2) - ein("mj,imab->ijab", df_oo, t2)
    return w1, x + x.transpose(1, 0, 3, 2)


def z_singles(lam, r1, no, nv):
    nov = no * nv
    r = r1.ravel()
    z = np.zeros(nov, dtype=np.result_type(lam, r))
    k = nov
    for p in range(nov):
        for q in range(p + 1):
            if p == q:
                z[p] += DIAGONAL * lam[k] * r[p]
            else:
                z[p] += lam[k] * r[q]
                z[q] += lam[k] * r[p]
            k += 1
    return z.reshape(no, nv)


def reference_value(v, t1):
    no = t1.shape[0]
    oo, ov, _ = blocks(v, no)
    return 2 * np.trace(oo) + 2 * (ov * t1).sum()


def moments(v, lam, r, left, t1, t2):
    no, nv = t1.shape
    r1, r2 = unpack(r, no, nv)
    w1, w2 = omega_v(v, t1, t2)
    omega = pack(w1, w2, no, nv)
    d1, d2 = omega_v_dt(v, t1, t2, r1, r2)
    m0k = 2 * (v[:no, no:] * r1).sum() + lam @ pack(d1, d2, no, nv)
    m0k += Z_WEIGHT * (z_singles(lam, r1, no, nv) * w1).sum()
    m0k -= REFERENCE_WEIGHT * (lam @ r) * (lam @ omega)
    return m0k, left @ omega


# ---------------------------------------------------------------- C1, C2


def claim_omega_v():
    # claim C1
    print("\n=== C1: omega_v is the projection of e^-T V e^T|0> (symbolic)")
    no = nv = 2
    space = Space(no, nv)
    nov = no * nv
    y = sp.symbols(f"t0:{nov + nov * (nov + 1) // 2}")
    t1, t2 = unpack(np.array(y, dtype=object), no, nv)
    n = space.norb
    v = np.zeros((n, n), dtype=object)
    for p in range(n):
        for q in range(p + 1):
            v[p, q] = v[q, p] = sp.Symbol(f"v{p}{q}")
    op = sum(space.e[p, q] * v[p, q] for p in range(n) for q in range(n))
    t = space.cluster(t1, t2)
    out = space.similar(t, op, space.hf.astype(object))
    w1, w2 = omega_v(v, t1, t2)
    coeff = pack(w1, w2, no, nv)
    predicted = (space.twice_basis.astype(object) @ coeff) / sp.Integer(2)
    predicted[0] += reference_value(v, t1)
    # Triple and higher determinants are not part of either projection.
    support = [0] + [k for k in range(space.dim) if any(space.twice_basis[k, :] != 0)]
    wrong = [k for k in support if sp.expand(out[k] - predicted[k]) != 0]
    check(
        "C1 omega_v",
        not wrong,
        f"{len(support) - len(wrong)}/{len(support)} determinant coefficients identical",
    )


def claim_z():
    # claim C2
    print("\n=== C2: the doubles coefficients of R1 S1|0> (symbolic)")
    no, nv = 2, 2
    space = Space(no, nv)
    nov = no * nv
    r = np.array(sp.symbols(f"r0:{nov}"), dtype=object)
    s = np.array(sp.symbols(f"s0:{nov}"), dtype=object)
    lam = np.array(sp.symbols(f"l0:{nov + nov * (nov + 1) // 2}"), dtype=object)
    r_op = sum(space.ex[p] * r[p] for p in range(nov))
    s_op = sum(space.ex[p] * s[p] for p in range(nov))
    product = r_op @ (s_op @ space.hf.astype(object))
    # Dual functionals of the basis (exact rationals).
    b = sp.Matrix(space.twice_basis.tolist()) / 2
    dual = (b.T * b).inv() * b.T
    coeff = np.array(dual * sp.Matrix(product.tolist()), dtype=object).ravel()
    residual = (b * sp.Matrix(coeff.tolist()) - sp.Matrix(product.tolist())).expand()
    lhs = lam @ coeff
    rhs = z_singles(lam, r.reshape(no, nv), no, nv).ravel() @ s
    check("C2 span", residual == sp.zeros(space.dim, 1), "R1 S1|0> is in the basis")
    check("C2 z_singles", sp.expand(lhs - rhs) == 0, "lambda . (R1 S1) = z . s")


# ---------------------------------------------------------------- C3 - C6


def hamiltonian(space, seed):
    """A random closed-shell Hamiltonian with a clear occupied-virtual gap."""
    n = space.norb
    rng = np.random.default_rng(seed)
    h = 0.08 * rng.standard_normal((n, n))
    h = (h + h.T) / 2
    h += np.diag([-2.0 + 0.2 * p if p < space.no else 1.0 + 0.3 * p for p in range(n)])
    b = 0.18 * rng.standard_normal((6, n, n))
    b = (b + b.transpose(0, 2, 1)) / 2
    eri = ein("Ppq,Prs->pqrs", b, b)
    e = {k: m.astype(float) for k, m in space.e.items()}
    total = sum(h[p, q] * e[p, q] for p in range(n) for q in range(n))
    for p in range(n):
        for q in range(n):
            inner = sum(eri[p, q, r, s] * e[r, s] for r in range(n) for s in range(n))
            total = total + 0.5 * e[p, q] @ inner
            total = total - 0.5 * sum(eri[p, q, q, s] * e[p, s] for s in range(n))
    return total


class Model:
    """CCSD solved in the determinant space, and its Jacobian."""

    def __init__(self, no, nv, seed):
        self.space = Space(no, nv)
        self.h = hamiltonian(self.space, seed)
        self.dual = np.linalg.pinv(self.space.twice_basis / 2.0)
        self.no, self.nv = no, nv
        nov = no * nv
        self.n = nov + nov * (nov + 1) // 2

    def energy_and_residual(self, t, h):
        t1, t2 = unpack(t, self.no, self.nv)
        tm = self.space.cluster(t1, t2)
        out = self.space.similar(tm, h, self.space.hf.astype(float))
        return out[0], self.dual @ out

    def jacobian(self, t, h):
        """(H-bar - E_CC, eta) on singles and doubles at the solution t."""
        t1, t2 = unpack(t, self.no, self.nv)
        tm = self.space.cluster(t1, t2)
        energy, _ = self.energy_and_residual(t, h)
        cols = np.array(
            [self.space.similar(tm, h, c) for c in (self.space.twice_basis / 2.0).T]
        ).T
        return self.dual @ cols - energy * np.eye(self.n), cols[0].copy()

    def solve(self, h):
        t = np.zeros(self.n)
        for _ in range(60):
            _, omega = self.energy_and_residual(t, h)
            if np.abs(omega).max() < 1e-12:
                return t
            a, _ = self.jacobian(t, h)
            t = t - np.linalg.solve(a, omega)
        raise AssertionError("CCSD did not converge")


def operator_matrix(space, v):
    n = space.norb
    return sum(v[p, q] * space.e[p, q] for p in range(n) for q in range(n))


def roots(a):
    w, r = np.linalg.eig(a)
    assert np.abs(w.imag).max() < 1e-9, "complex root in the model"
    left = np.linalg.inv(r.real)
    order = np.argsort(w.real)
    return w.real[order], r.real[:, order], left[order, :]


def claim_models():
    # claim C3, claim C4, claim C5, claim C6
    rng = np.random.default_rng(5)
    for no, nv, seed in [(2, 3, 11), (1, 4, 12)]:
        print(f"\n=== model: {2 * no} electrons in {no + nv} orbitals")
        model = Model(no, nv, seed)
        space = model.space
        t = model.solve(model.h)
        a, eta = model.jacobian(t, model.h)
        lam = np.linalg.solve(a.T, -eta)
        t1, t2 = unpack(t, no, nv)
        v = rng.standard_normal((space.norb, space.norb))
        v = (v + v.T) / 2
        vm = operator_matrix(space, v)
        omega = pack(*omega_v(v, t1, t2), no, nv)

        step = 1e-4
        energies = []
        for s in (-1, 1):
            h = model.h + s * step * vm
            energies.append(model.energy_and_residual(model.solve(h), h)[0])
        derivative = (energies[1] - energies[0]) / (2 * step)
        value = reference_value(v, t1) + lam @ omega
        check(
            "C3 lambda",
            abs(value - derivative) < 1e-6,
            f"E_V + lambda.Omega_V = {value:.8f}, dE/dF = {derivative:.8f}",
        )

        w, r, left = roots(a)
        r0 = max_finite(
            abs(eta @ r[:, k] / w[k] + lam @ r[:, k]) for k in range(min(6, model.n))
        )
        check("C4 r0", r0 < 1e-9, f"max |eta.r/omega + lambda.r| = {r0:.1e}")

        tm = space.cluster(t1, t2)
        basis = space.twice_basis / 2.0
        worst0 = worstk = 0.0
        exact = []
        for k in range(model.n):
            ket = basis @ r[:, k] - (lam @ r[:, k]) * space.hf
            x = space.similar(tm, vm, ket)
            m0k = x[0] + lam @ (model.dual @ x)
            mk0 = left[k] @ (model.dual @ space.similar(tm, vm, space.hf.astype(float)))
            got0, gotk = moments(v, lam, r[:, k], left[k], t1, t2)
            worst0 = max_finite([worst0, abs(got0 - m0k)])
            worstk = max_finite([worstk, abs(gotk - mk0)])
            exact.append(got0 * gotk)
        check("C5 <0~|V|k>", worst0 < 1e-8, f"max difference {worst0:.1e}")
        check("C5 <k~|V|0>", worstk < 1e-8, f"max difference {worstk:.1e}")

        if no == 1:
            e, c = np.linalg.eigh(model.h)
            # Singlets among the CI states: those CC roots.
            worst_w = worst_m = 0.0
            for k in range(model.n):
                j = int(np.argmin(np.abs(e - e[0] - w[k])))
                worst_w = max_finite([worst_w, abs(e[j] - e[0] - w[k])])
                worst_m = max_finite(
                    [worst_m, abs((c[:, 0] @ vm @ c[:, j]) ** 2 - exact[k])]
                )
            check("C6 omega", worst_w < 1e-9, f"max |omega - CI| = {worst_w:.1e}")
            check("C6 moments", worst_m < 1e-8, f"max difference {worst_m:.1e}")


def main():
    claim_omega_v()
    claim_z()
    claim_models()
    if FAILS:
        print("\nFAILED:", ", ".join(sorted(set(FAILS))))
        return 1
    print("\nall claims hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
