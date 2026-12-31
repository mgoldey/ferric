"""Numpy prototype of closed-shell real-time TDHF / TDKS on PySCF integrals.

Checks, on H2 and water / STO-3G, the equations that crates/ferric-rt codes:
the Fock matrix of a complex Hermitian density D = R + iQ (R symmetric, Q
antisymmetric), the second-order Magnus step with a self-consistent midpoint,
and the delta-kick response.

Run:  OPENBLAS_NUM_THREADS=1 python scripts/prototypes/rt_tdhf_proto.py
Exit status is nonzero if any check fails.
"""

import sys

import numpy as np
from pyscf import dft, gto, scf, tdscf

FAIL = []


def check(name, value, limit):
    ok = bool(value <= limit)
    print(f"  {'PASS' if ok else 'FAIL'} {name}: {value:.3e} (limit {limit:.1e})")
    if not ok:
        FAIL.append(name)


class Model:
    """Integrals, ground state and F[D] of one molecule."""

    def __init__(self, atom, basis="sto-3g", xc=None, grid=None, drop_kq=False):
        self.mol = gto.M(atom=atom, basis=basis, verbose=0)
        mol = self.mol
        self.s = mol.intor("int1e_ovlp")
        self.h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
        self.eri = mol.intor("int2e")
        n = mol.nao
        self.jmat = self.eri.reshape(n * n, n * n)
        self.kmat = self.eri.transpose(0, 2, 1, 3).reshape(n * n, n * n)
        self.r = mol.intor("int1e_r")  # about the origin
        self.znuc = sum(mol.atom_charge(i) * mol.atom_coord(i) for i in range(mol.natm))
        self.drop_kq = drop_kq
        self.xc = xc
        if xc:
            mf = dft.RKS(mol, xc=xc)
            mf.grids.level = grid if grid is not None else 3
            mf.grids.prune = None
            self.ni = mf._numint
            self.grids = mf.grids
            self.hyb = self.ni.hybrid_coeff(xc)
        else:
            mf = scf.RHF(mol)
            self.hyb = 1.0
        mf.conv_tol = 1e-13
        mf.conv_tol_grad = 1e-9
        mf.kernel()
        self.mf = mf
        self.e_nuc = mol.energy_nuc()
        self.nocc = mol.nelectron // 2
        e, u = np.linalg.eigh(self.s)
        self.x = u / np.sqrt(e)
        # occupied orbitals in the orthonormal basis, x^+ s c
        self.c0 = self.x.T @ self.s @ mf.mo_coeff[:, : self.nocc]

    def jk(self, d):
        j = (self.jmat @ d.ravel()).reshape(d.shape)
        # K_mn = sum (ml|ns) D_ls
        k = (self.kmat @ d.ravel()).reshape(d.shape)
        return j, k

    def fock(self, d):
        """Field-free F[D] and energy (without nuclear repulsion)."""
        rd, q = d.real, d.imag
        jr, kr = self.jk(rd)
        _, kq = self.jk(q)
        if self.drop_kq:
            kq = np.zeros_like(kq)
        k = kr + 1j * kq
        f = self.h + jr - 0.5 * self.hyb * k
        e = np.sum(self.h * rd) + 0.5 * np.sum(jr * rd)
        e -= 0.25 * self.hyb * (np.sum(kr * rd) + np.sum(kq * q))
        if self.xc:
            _, exc, vxc = self.ni.nr_rks(self.mol, self.grids, self.xc, rd)
            f = f + vxc
            e += exc
        return f, e

    def density(self, c):
        cao = self.x @ c
        return 2.0 * cao @ cao.conj().T

    def dipole(self, d, n):
        nuc = self.znuc @ n
        return nuc - np.sum(np.einsum("xmn,x->mn", self.r, n) * d.T).real

    def rop(self, n):
        return self.x.T @ np.einsum("xmn,x->mn", self.r, n) @ self.x


def expm_h(f, dt):
    """exp(-i f dt) of a Hermitian matrix."""
    w, v = np.linalg.eigh(f)
    return (v * np.exp(-1j * w * dt)) @ v.conj().T


def propagate(m, field, n, dt, nsteps, kick=0.0, c0=None, t0=0.0, tol=1e-11):
    """field(t) -> E(t) along n. Returns dict of time series and the final C."""
    n = np.asarray(n, float)
    rop = m.rop(n)
    c = (m.c0 if c0 is None else c0).astype(complex)
    if kick:
        c = expm_h(rop, kick) @ c
    out = {k: [] for k in ("t", "dip", "e", "tr", "idem")}

    def record(t, c):
        d = m.density(c)
        _, e = m.fock(d)
        p = m.x.T @ m.s @ d @ m.s @ m.x
        out["t"].append(t)
        out["dip"].append(m.dipole(d, n))
        out["e"].append(e + m.e_nuc)
        out["tr"].append(abs(np.trace(d @ m.s).real - 2 * m.nocc))
        out["idem"].append(np.abs(p @ p - 2 * p).max())

    def fock_orth(c, t):
        f, _ = m.fock(m.density(c))
        return m.x.T @ f @ m.x + field(t) * rop

    t = t0
    record(t, c)
    f_prev = None
    for _ in range(nsteps):
        th = t + 0.5 * dt
        f = fock_orth(c, th) if f_prev is None else f_prev
        for _it in range(100):
            cm = expm_h(f, 0.5 * dt) @ c
            fnew = fock_orth(cm, th)
            err = np.abs(fnew - f).max()
            f = fnew
            if err < tol:
                break
        else:
            raise RuntimeError(f"midpoint did not converge: {err}")
        c = expm_h(f, dt) @ c
        f_prev = f
        t += dt
        record(t, c)
    res = {k: np.array(v) for k, v in out.items()}
    res["c"] = c
    return res


def rk4(m, field, n, dt, nsteps, sub):
    """Independent integrator: RK4 on i dC/dt = F C with dt/sub steps."""
    n = np.asarray(n, float)
    rop = m.rop(n)
    c = m.c0.astype(complex)

    def rhs(c, t):
        f, _ = m.fock(m.density(c))
        return -1j * (m.x.T @ f @ m.x + field(t) * rop) @ c

    h = dt / sub
    dips = [m.dipole(m.density(c), n)]
    t = 0.0
    for _ in range(nsteps):
        for _ in range(sub):
            k1 = rhs(c, t)
            k2 = rhs(c + 0.5 * h * k1, t + 0.5 * h)
            k3 = rhs(c + 0.5 * h * k2, t + 0.5 * h)
            k4 = rhs(c + h * k3, t + h)
            c = c + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += h
        dips.append(m.dipole(m.density(c), n))
    return np.array(dips)


def matrix_pencil(y, dt, rank_tol=1e-7, max_modes=30):
    """y_k = sum_n A_n sin(w_n k dt): returns (w, A) with w > 0."""
    y = np.asarray(y, float)
    n = len(y)
    L = n // 2
    hk = np.array([y[i : i + L + 1] for i in range(n - L)])
    _, sv, vh = np.linalg.svd(hk, full_matrices=False)
    rank = min(int(np.sum(sv > rank_tol * sv[0])), 2 * max_modes)
    v = vh[:rank].T
    z = np.linalg.eigvals(np.linalg.pinv(v[:-1]) @ v[1:])
    w = np.angle(z) / dt
    w = np.sort(w[w > 1e-6])
    k = np.arange(n) * dt
    a = np.linalg.lstsq(np.sin(np.outer(k, w)), y, rcond=None)[0]
    return w, a


def kick_modes(m, n, kappa, dt, nsteps):
    zero = lambda t: 0.0
    p = propagate(m, zero, n, dt, nsteps, kick=kappa)["dip"]
    q = propagate(m, zero, n, dt, nsteps, kick=-kappa)["dip"]
    y = 0.5 * (p - q)  # removes even-order response
    w, a = matrix_pencil(y, dt)
    return w, a, y


def tddft_roots(m, nstates):
    td = tdscf.TDHF(m.mf) if not m.xc else tdscf.TDDFT(m.mf)
    td.nstates = nstates
    td.conv_tol = 1e-10
    td.kernel()
    return np.array(td.e), np.array(td.oscillator_strength())


def finite_field_alpha(m, n, f=2e-3):
    """alpha_nn from a finite-field SCF of the same model (5-point stencil)."""
    n = np.asarray(n, float)
    rn = np.einsum("xmn,x->mn", m.r, n)

    def mu(ef):
        mf = dft.RKS(m.mol, xc=m.xc) if m.xc else scf.RHF(m.mol)
        if m.xc:
            mf.grids = m.grids
        mf.conv_tol = 1e-13
        mf.conv_tol_grad = 1e-9
        mf.get_hcore = lambda *a: m.h + ef * rn
        mf.kernel(dm0=m.mf.make_rdm1())
        return m.dipole(mf.make_rdm1(), n)

    return (8 * (mu(f) - mu(-f)) - (mu(2 * f) - mu(-2 * f))) / (12 * f)


H2 = "H 0 0 0; H 0 0 0.74"
H2O = "O 0 0 0.117790; H 0 0.755453 -0.471161; H 0 -0.755453 -0.471161"


def gaussian(e0, w, tc, sig):
    return lambda t: e0 * np.exp(-((t - tc) ** 2) / (2 * sig**2)) * np.cos(w * (t - tc))


def main():
    zero = lambda t: 0.0
    for label, atom, n in (("H2", H2, [0, 0, 1]), ("H2O", H2O, [0, 0.6, 0.8])):
        print(f"== {label}")
        m = Model(atom)
        r = propagate(m, zero, n, 0.1, 100)
        check("no field: |dD| (dipole)", np.ptp(r["dip"]), 1e-9)
        check("no field: energy", np.ptp(r["e"]), 1e-9)
        check("no field: E0 = SCF", abs(r["e"][0] - m.mf.e_tot), 1e-10)

        pulse = gaussian(0.2, 0.6, 3.0, 0.8)
        r = propagate(m, pulse, n, 0.1, 150)
        check("pulse: electron count", r["tr"].max(), 1e-10)
        check("pulse: idempotency", r["idem"].max(), 1e-10)
        print(f"  pulse: energy absorbed {r['e'][-1] - r['e'][0]:.4f}")

        # time reversal: forward then backward with -dt under the same field
        f = propagate(m, pulse, n, 0.1, 60)
        b = propagate(m, pulse, n, -0.1, 60, c0=f["c"], t0=6.0)
        check(
            "reversal: |D - D0|",
            np.abs(m.density(b["c"]) - m.density(m.c0)).max(),
            1e-8,
        )

        # energy after the pulse, three step sizes (pulse centre 3, sigma .5)
        short = gaussian(0.2, 0.6, 3.0, 0.5)
        drift = []
        for dt in (0.1, 0.05, 0.025):
            r = propagate(m, short, n, dt, round(12.0 / dt))
            after = r["e"][r["t"] >= 7.0]
            drift.append(np.ptp(after))
        orders = np.log2(np.array(drift[:-1]) / np.array(drift[1:]))
        print(f"  drift after pulse {drift} orders {orders}")
        check("energy drift order is 2", np.abs(orders - 2).max(), 0.3)

        # independent integrator, non-linear field
        ref = rk4(m, pulse, n, 0.2, 30, sub=80)
        err = []
        for sub in (1, 2, 4):
            r = propagate(m, pulse, n, 0.2 / sub, 30 * sub)
            err.append(np.abs(r["dip"][::sub] - ref).max())
        print(f"  |dipole - RK4| {err}")
        check(
            "converges to RK4 at dt^2",
            np.abs(np.log2(np.array(err[:-1]) / np.array(err[1:])) - 2).max(),
            0.3,
        )

    print("== kick spectrum vs full TDHF (H2)")
    m = Model(H2)
    roots, osc = tddft_roots(m, 1)
    w1, a1, y1 = kick_modes(m, [0, 0, 1], 1e-4, 0.05, 1000)
    _, _, y2 = kick_modes(m, [0, 0, 1], 5e-5, 0.05, 1000)
    check("H2 peak - TDHF root", abs(w1[np.argmax(np.abs(a1))] - roots[0]), 2e-4)
    check("H2 linearity", np.abs(y1 - 2 * y2).max() / np.abs(y1).max(), 1e-6)
    alpha = np.sum(a1 / w1) / 1e-4
    ff = finite_field_alpha(m, [0, 0, 1])
    print(f"  alpha_zz sum-over-modes {alpha:.6f}, finite field {ff:.6f}")
    check("H2 static alpha (relative)", abs(alpha / ff - 1), 1e-3)

    print("== water, z kick")
    m = Model(H2O)
    roots, osc = tddft_roots(m, 8)
    w, a, _ = kick_modes(m, [0, 0, 1], 1e-4, 0.05, 2000)
    bright = [(e, f) for e, f in zip(roots, osc) if f > 1e-3 and e < 1.5]
    z_bright = []
    for e, f in bright:
        i = np.argmin(np.abs(w - e))
        if abs(w[i] - e) < 5e-3:
            z_bright.append((e, w[i], abs(w[i] - e)))
    for e, wn, d in z_bright:
        print(f"  root {e:.6f} peak {wn:.6f} diff {d:.2e}")
    check("water: number of z-bright roots matched >= 2", 2 - len(z_bright), 0)
    check("water: worst peak - root", max(d for *_, d in z_bright), 5e-4)
    alpha = np.sum(a / w) / 1e-4
    ff = finite_field_alpha(m, [0, 0, 1])
    print(f"  alpha_zz sum-over-modes {alpha:.6f}, finite field {ff:.6f}")
    check("water static alpha (relative)", abs(alpha / ff - 1), 2e-3)

    print("== exchange of an antisymmetric density, and the K[Q] mutation")
    m = Model(H2O)
    rng = np.random.default_rng(1)
    q = rng.standard_normal((7, 7))
    q = q - q.T
    _, kq = m.jk(q)
    check("K[Q] is antisymmetric", np.abs(kq + kq.T).max(), 1e-12)
    print(f"  |K[Q]|max {np.abs(kq).max():.3f} (not zero)")
    bad = Model(H2, drop_kq=True)
    w, a, _ = kick_modes(bad, [0, 0, 1], 1e-4, 0.05, 1000)
    roots, _ = tddft_roots(bad, 1)
    miss = abs(w[np.argmax(np.abs(a))] - roots[0])
    print(f"  without K[Q] the H2 peak misses the root by {miss:.3e}")
    check("mutation is caught", 1e-2 - miss, 0.0)

    print("== KS (PBE0) spot check, H2")
    m = Model(H2, xc="pbe0", grid=2)
    roots, _ = tddft_roots(m, 1)
    w, a, _ = kick_modes(m, [0, 0, 1], 1e-4, 0.05, 200)
    check("PBE0 peak - TDDFT root", abs(w[np.argmax(np.abs(a))] - roots[0]), 2e-4)

    print("FAILED:" if FAIL else "all checks passed", FAIL if FAIL else "")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
