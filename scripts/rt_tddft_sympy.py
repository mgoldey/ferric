#!/usr/bin/env python3
"""Identities behind real-time TDHF / TDDFT (crates/ferric-rt).

Theory and notation: book/src/19-tddft/09-real-time.md. Code:
crates/ferric-rt/src/{hamiltonian,propagate,spectrum}.rs. The script exits
nonzero on any mismatch.

Integrals are symbols (claims C1, C2) or random tensors with the 8-fold
symmetry of real orbitals (C4, C5): every claim is an identity or a
convergence rate that holds for any such input.

Claims
  C1  (sympy) for a Hermitian D = R + iQ: R is symmetric, Q antisymmetric,
      J[Q] = 0, K[Q] is antisymmetric and not zero, and F = h + J[R] -
      (K[R] + i K[Q])/2 is Hermitian.
  C2  (sympy) Tr[K[D] D] = sum K[R].R + sum K[Q].Q (the cross terms vanish),
      and F is the derivative of the energy: dE = Tr[F dD] for a Hermitian
      variation dD.
  C3  (sympy) the delta kick and the free step are unitary: a Hermitian
      generator keeps C^+ C, so the density keeps trace and idempotency.
  C4  The midpoint-consistent Magnus step is time reversible: a step of dt
      then -dt returns C. Using F at the start of the step is not.
  C5  The step is second order: against RK4 at a much smaller step the error
      falls as dt^2. Using F at the start of the step gives first order.
  C6  (sympy) int_0^inf sin(wt) e^{(i omega - g)t} dt =
      [1/(w + omega + i g) + 1/(w - omega - i g)]/2, so a kicked mode
      mu - mu0 = A sin(wt) has alpha(0) = A/(w kappa).
  C7  Linearizing i dP/dt = [F[P], P] about the Hartree-Fock ground state gives
      the frequencies of the full (not Tamm-Dancoff) singlet response matrices
      [[A, B], [-B, -A]]; without K[Q] it does not.
  C8  The same step reproduces the analytic Rabi oscillation of a two-level
      system in a rotating field, with error falling as dt^2.

Mutations (each turns the script red):
  - KQ_SIGN = -1 in the Fock matrix (marker "FAIL [C2]")
  - KQ_KEPT = 0 drops K[Q] (marker "FAIL [C2]")
  - MIDPOINT = False uses F at the start of the step (marker "FAIL [C4]")

Run: python3 scripts/rt_tddft_sympy.py
"""

import sys

import numpy as np
import sympy as sp

KQ_SIGN = 1  # F = h + J[R] - (K[R] + KQ_SIGN i K[Q]) / 2
KQ_KEPT = 1  # 0 drops the exchange of the antisymmetric part
MIDPOINT = True  # self-consistent midpoint, else F at the start of the step

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILS.append(name)


# ------------------------------------------------------- symbolic integrals
N = 3


def key(m, n, l, s):
    """One representative of the 8 equivalent (mn|ls)."""
    a, b = sorted((m, n)), sorted((l, s))
    return tuple(min(a + b, b + a))


SYM = {}


def g(m, n, l, s):
    k = key(m, n, l, s)
    if k not in SYM:
        SYM[k] = sp.Symbol("g" + "".join(map(str, k)), real=True)
    return SYM[k]


def jk(d):
    rng = range(N)
    j = sp.Matrix(
        N, N, lambda m, n: sum(g(m, n, l, s) * d[l, s] for l in rng for s in rng)
    )
    k = sp.Matrix(
        N, N, lambda m, n: sum(g(m, l, n, s) * d[l, s] for l in rng for s in rng)
    )
    return j, k


def sym_matrix(name):
    return sp.Matrix(
        N, N, lambda i, j: sp.Symbol(f"{name}{min(i, j)}{max(i, j)}", real=True)
    )


def antisym_matrix(name):
    return sp.Matrix(
        N,
        N,
        lambda i, j: (
            0
            if i == j
            else (1 if i < j else -1)
            * sp.Symbol(f"{name}{min(i, j)}{max(i, j)}", real=True)
        ),
    )


R, Q = sym_matrix("r"), antisym_matrix("q")
H = sym_matrix("h")
D = R + sp.I * Q
jr, kr = jk(R)
jq, kq = jk(Q)
F = H + jr - (kr + KQ_SIGN * KQ_KEPT * sp.I * kq) / 2

check("C1", jq.expand() == sp.zeros(N, N), "J[Q] = 0")
check(
    "C1",
    (kq + kq.T).expand() == sp.zeros(N, N) and kq.expand() != sp.zeros(N, N),
    "K[Q] antisymmetric and nonzero",
)
check("C1", (F - F.H).expand() == sp.zeros(N, N), "F Hermitian")


def dot(a, b):
    return sum(a[i, j] * b[i, j] for i in range(N) for j in range(N))


_, kd = jk(D)
full = sp.expand((kd * D).trace())
check("C2", sp.expand(full - dot(kr, R) - dot(kq, Q)) == 0, "Tr[KD] = K[R].R + K[Q].Q")

# E(D) = Tr[hD] + Tr[J[D]D]/2 - Tr[K[D]D]/4; its derivative along dD
dR, dQ = sym_matrix("dr"), antisym_matrix("dq")
eps = sp.Symbol("eps", real=True)
dD = dR + sp.I * dQ
jj, kk = jk(D + eps * dD)
E = (H * (D + eps * dD)).trace() + (jj * (D + eps * dD)).trace() / 2
E -= (kk * (D + eps * dD)).trace() / 4
dE = sp.expand(sp.diff(E, eps).subs(eps, 0))
check("C2", sp.expand(dE - (F * dD).trace()) == 0, "dE = Tr[F dD]")

# ------------------------------------------------------------------ C3
a, b, c, t = sp.symbols("a b c t", real=True)
gen = sp.Matrix([[a, sp.I * c], [-sp.I * c, b]])
U = sp.Function("U")
# d/dt (C^+ C) = C^+ (i F^+ - i F) C
check("C3", (sp.I * gen.H - sp.I * gen).expand() == sp.zeros(2, 2), "C^+C is constant")

# ------------------------------------------------------- numeric model
rng = np.random.default_rng(7)


def model(n=3, scale=0.4):
    """A random real closed-shell model: h and (mn|ls) = sum_P B B."""
    b = rng.standard_normal((n + 2, n, n)) * scale
    b = b + b.transpose(0, 2, 1)
    eri = np.einsum("pmn,pls->mnls", b, b) / n
    h = np.diag(np.arange(n) * 1.5 - 2.0)
    v = rng.standard_normal((n, n)) * 0.1
    return h + v + v.T, eri


def fock(h, eri, d, kq_kept=1.0):
    rd, q = d.real, d.imag
    k = np.einsum("mlns,ls->mn", eri, rd) + 1j * kq_kept * np.einsum(
        "mlns,ls->mn", eri, q
    )
    return h + np.einsum("mnls,ls->mn", eri, rd) - 0.5 * k


def expm(f, dt):
    w, v = np.linalg.eigh(f)
    return (v * np.exp(-1j * w * dt)) @ v.conj().T


def ground(h, eri, nocc=1):
    c = np.linalg.eigh(h)[1][:, :nocc]
    d = 2 * c @ c.T
    for _ in range(500):
        e, v = np.linalg.eigh(fock(h, eri, d).real)
        new = 2 * v[:, :nocc] @ v[:, :nocc].T
        if np.abs(new - d).max() < 1e-14:
            break
        d = 0.5 * d + 0.5 * new
    return e, v


def step(rhs, c, t, dt):
    """One step of the code: rhs(c, t) is F at the density of c."""
    if not MIDPOINT:
        return expm(rhs(c, t), dt) @ c
    f = rhs(c, t)
    for _ in range(200):
        new = rhs(expm(f, 0.5 * dt) @ c, t + 0.5 * dt)
        done = np.abs(new - f).max() < 1e-14
        f = new
        if done:
            return expm(f, dt) @ c
    raise RuntimeError("midpoint did not converge")


h, eri = model()
eps_, v = ground(h, eri)
x = rng.standard_normal((3, 3)) * 0.3
x = x + x.T


def driven(c, t):
    return fock(h, eri, 2 * c @ c.conj().T) + np.sin(1.3 * t) * x


c0 = v[:, :1].astype(complex)
back = step(driven, step(driven, c0, 0.0, 0.2), 0.2, -0.2)
err = np.abs(back - c0).max()
check("C4", err < 1e-11, f"reversal error {err:.1e}")


def run(dt, t_end=2.0):
    c, t = c0, 0.0
    for _ in range(round(t_end / dt)):
        c = step(driven, c, t, dt)
        t += dt
    return c @ c.conj().T


def rk4(t_end=2.0, n=8000):
    c, t, k = c0, 0.0, t_end / n

    def f(c, t):
        return -1j * driven(c, t) @ c

    for _ in range(n):
        k1 = f(c, t)
        k2 = f(c + k / 2 * k1, t + k / 2)
        k3 = f(c + k / 2 * k2, t + k / 2)
        k4 = f(c + k * k3, t + k)
        c = c + k / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += k
    return c @ c.conj().T


ref = rk4()
errs = [np.abs(run(dt) - ref).max() for dt in (0.1, 0.05, 0.025)]
order = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
check("C5", np.all(np.abs(order - 2) < 0.2), f"errors {errs}, order {order}")

# ------------------------------------------------------------------ C6
w, om, gam, s = sp.symbols("w omega gamma s", positive=True)
# int_0^inf e^{-p t} dt = 1/p for Re p > 0, with sin(wt) as two exponentials
p_minus = gam - sp.I * om - sp.I * w
p_plus = gam - sp.I * om + sp.I * w
lhs = (1 / p_minus - 1 / p_plus) / (2 * sp.I)
rhs = (1 / (w + om + sp.I * gam) + 1 / (w - om - sp.I * gam)) / 2
check("C6", sp.simplify(lhs - rhs) == 0, "Lorentzian pair")
check(
    "C6",
    sp.simplify(rhs.subs({om: 0, gam: 0}) - 1 / w) == 0,
    "static limit A/(w kappa)",
)

# ------------------------------------------------------------------ C7
n, nocc = 4, 2
h, eri = model(n, 0.3)
e_mo, v = ground(h, eri, nocc)
mo = np.einsum("mnls,mp,nq,lr,st->pqrt", eri, v, v, v, v, optimize=True)
h_mo = v.T @ h @ v
occ, vir = range(nocc), range(nocc, n)
ov = [(i, a) for i in occ for a in vir]
A = np.array(
    [
        [
            (i == j and a == b) * (e_mo[a] - e_mo[i])
            + 2 * mo[i, a, j, b]
            - mo[i, j, a, b]
            for j, b in ov
        ]
        for i, a in ov
    ]
)
B = np.array([[2 * mo[i, a, j, b] - mo[i, b, j, a] for j, b in ov] for i, a in ov])
casida = np.sort(np.linalg.eigvals(np.block([[A, B], [-B, -A]])).real)
casida = casida[casida > 0]

p0 = np.diag([2.0] * nocc + [0.0] * (n - nocc)).astype(complex)


def eom_frequencies(kq_kept):
    """Eigenfrequencies of d/dt dP = -i [F[P], P] linearized about p0."""
    basis = []
    for i, a in ov:
        for phase in (1.0, 1j):
            d = np.zeros((n, n), complex)
            d[a, i] = phase
            d[i, a] = np.conj(phase)
            basis.append(d)

    def rate(p):
        f = fock(h_mo, mo, p, kq_kept)
        return -1j * (f @ p - p @ f)

    step_ = 1e-5
    jac = np.zeros((len(basis), len(basis)))
    for col, d in enumerate(basis):
        out = (rate(p0 + step_ * d) - rate(p0 - step_ * d)) / (2 * step_)
        coords = []
        for i, a in ov:
            coords += [out[a, i].real, out[a, i].imag]
        jac[:, col] = coords
    w_ = np.linalg.eigvals(jac).imag
    return np.sort(w_[w_ > 0])


got = eom_frequencies(KQ_KEPT)
diff = np.abs(got - casida).max()
check("C7", diff < 1e-7, f"equation of motion vs Casida {diff:.1e}")
tda = np.sort(np.linalg.eigvalsh(A))
check("C7", np.abs(tda - casida).max() > 1e-4, "the check tells TDA from Casida")
miss = np.abs(eom_frequencies(0.0) - casida).max()
check("C7", miss > 1e-3, f"without K[Q] the frequencies miss by {miss:.2e}")

# ------------------------------------------------------------------ C8
delta, rabi = 0.9, 0.25
omega = delta + 0.15  # detuned


def two_level(c, t):
    off = 0.5 * rabi * np.exp(1j * omega * t)
    return np.array([[0, off], [np.conj(off), delta]])


errs = []
for dt in (0.2, 0.1, 0.05):
    c, worst = np.array([[1.0], [0.0]], complex), 0.0
    for k in range(round(30 / dt)):
        c = step(two_level, c, k * dt, dt)
        t_ = (k + 1) * dt
        w_r = np.hypot(rabi, delta - omega)
        exact = (rabi / w_r) ** 2 * np.sin(w_r * t_ / 2) ** 2
        worst = max(worst, abs(abs(c[1, 0]) ** 2 - exact))
    errs.append(worst)
order = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
check(
    "C8",
    np.all(np.abs(order - 2) < 0.3) and errs[-1] < 1e-3,
    f"errors {errs}, order {order}",
)

if FAILS:
    print("FAILED:", sorted(set(FAILS)))
    sys.exit(1)
print("all identities hold")
