"""EOM-CCSD transition properties, closed shell: numpy prototype of
ferric-cc/src/{eom_ccsd_left,eom_ccsd_props}.rs.

In the packed singlet coordinates of `eom_ccsd_proto.py`, with A = H-bar - E_CC
(its `eom_matvec`) and eta = dE_CC/dt:

  Lambda       A^T lambda = -eta
  left         A^T l_k = omega_k l_k,   l_k . r_m = delta_km
  <0~|V|k>     d(E_V + lambda . Omega_V)/dt . r_k + z . Omega_V,singles
               - (lambda . r_k)(lambda . Omega_V)
  <k~|V|0>     l_k . Omega_V

E_V, Omega_V are the CC energy and residual of a one-electron operator V (both
linear in V), and z_ia = sum_jb lambda_{ia,jb} (1 + delta) r_{jb} is the singles
bra <0|Lambda_2 R_1. The last term is what is left of the reference component
r0 = -lambda . r_k of R_k: r0 (E_V + lambda . Omega_V) from r0 itself, plus
(lambda . r_k) E_V from <0|Lambda R_k|0><0|V-bar|0>.
f_k = (2/3) omega_k sum_x <0~|x|k> <k~|x|0>.

Checks (`run`):
1. `sigma_t` (written term by term, as the Rust) equals the transpose of the
   dense A.
2. Omega_V equals the change of PySCF's RCCSD residual with a perturbed Fock
   matrix.
3. The Lambda dipole equals PySCF's `solve_lambda` + `make_rdm1`, and a
   finite-field derivative of the CCSD energy at fixed orbitals.
4. Excited-state moments equal a brute-force construction in the determinant
   space (`BruteForce`: PySCF's FCI operators, no CC intermediates).
5. Two electrons: omega and f equal full CI.

Run: python scripts/prototypes/eom_ccsd_props_proto.py          (about a minute)
     python scripts/prototypes/eom_ccsd_props_proto.py --full   (adds LiH/6-31G)
A mutation name (miab_sign, foo_sign, no_z, no_r0, no_delta) as argument breaks
one term; the run must then fail.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pyscf import ao2mo, cc, gto, scf
from pyscf.cc import ccsd
from pyscf.fci import cistring, direct_nosym, direct_spin1
from pyscf.lib import einsum

sys.path.insert(0, str(Path(__file__).resolve().parent))

import eom_ccsd_proto as right  # noqa: E402

pack, unpack = right.pack, right.unpack


# --------------------------------------------------------------- transpose


def pack_adjoint(b1, b2):
    """U^T: gradient with respect to the packed vector of a function whose
    gradient with respect to the unpacked (r1, r2) is (b1, b2)."""
    no, nv = b1.shape
    m = b2.transpose(0, 2, 1, 3).reshape(no * nv, no * nv)
    s = m + m.T - np.diag(np.diag(m))
    return np.concatenate([b1.ravel(), s[np.tril_indices(no * nv)]])


def lower_full(y, no, nv):
    """P^T: the packed vector placed on the lower triangle only."""
    nov = no * nv
    y1 = y[:nov].reshape(no, nv).copy()
    m = np.zeros((nov, nov))
    m[np.tril_indices(nov)] = y[nov:]
    return y1, m.reshape(no, nv, no, nv).transpose(0, 2, 1, 3).copy()


def sigma_t(y1, y2, t1, t2, g, im, mutate=None):
    """Adjoint of `eom_matvec` before its final symmetrisation is applied to
    (y1, y2): returns the unpacked gradient (b1, b2) with respect to (r1, r2)."""
    ovov, ovvv, vvvv = g["ovov"], g["ovvv"], g["vvvv"]
    Foo, Fvv, Fov = im["Foo"], im["Fvv"], im["Fov"]
    Y = y2 + y2.transpose(1, 0, 3, 2)
    wvo = 0.5 * im["woVVo"] + im["woVvO"]
    w_ooov = im["woOoV"]

    b1 = einsum("ae,ia->ie", Fvv, y1) - einsum("mi,ia->ma", Foo, y1)
    b2 = 2 * einsum("me,ia->imae", Fov, y1) - einsum("me,ia->imea", Fov, y1)
    theta_b = einsum("mfae,ia->mife", ovvv, y1)
    b1 += 2 * einsum("maei,ia->me", wvo, y1)
    theta_b -= einsum("mnie,ia->mnae", w_ooov, y1)
    nemf_b = -einsum("na,ia->ni", t1, y1)  # bar of (nemf,imef->ni)

    tau2_b = 0.5 * einsum("ijab,aebf->ijef", Y, vvvv)
    b2 += 0.5 * einsum("mnij,ijab->mnab", im["woOoO"], Y)
    b2 += einsum("be,ijab->ijae", Fvv, Y) - einsum("mj,ijab->imab", Foo, Y)

    mbij = -einsum("ma,ijab->mbij", t1, Y)
    tau2_b += einsum("meaf,maij->ijef", ovvv, mbij)

    af = einsum("ijab,ijfb->af", Y, t2)
    b1 += 2 * einsum("meaf,af->me", ovvv, af) - einsum("mfae,af->me", ovvv, af)
    b1 -= einsum("mbij,ijab->ma", im["woVoO"], Y)
    b1 += einsum("ejab,ijab->ie", im["wvOvV"], Y)

    tmp = Y + 0.5 * Y.transpose(0, 1, 3, 2)
    b2 += einsum("mbej,jiab->imea", im["woVVo"], tmp)
    theta_b += einsum("mbej,ijab->imae", wvo, Y)

    ni = -einsum("ijab,njab->ni", Y, t2)
    b1 += 2 * einsum("nmie,ni->me", w_ooov, ni) - einsum("mnie,ni->me", w_ooov, ni)

    eb = -einsum("jiab,ijea->eb", Y, t2)
    theta_b += einsum("menf,eb->mnbf", ovov, eb)
    en = einsum("eb,nb->en", eb, t1)
    b1 += 2 * einsum("mfne,en->mf", ovov, en) - einsum("menf,en->mf", ovov, en)

    sign = -1.0 if mutate == "miab_sign" else 1.0
    nemf_b -= sign * einsum("ijba,miab->mj", Y, t2)
    theta_b += einsum("nemf,ni->imef", ovov, nemf_b)

    tau = 0.5 * right.make_tau(t2, t1, t1)
    mnij = einsum("ijab,mnab->mnij", Y, tau)
    tau2_b += einsum("menf,mnij->ijef", ovov, mnij)

    b2 += 2 * theta_b - theta_b.transpose(0, 1, 3, 2)
    # tau2 = r2 + r1 t1 + t1 r1
    b2 += tau2_b
    s = tau2_b + tau2_b.transpose(1, 0, 3, 2)
    b1 += einsum("ijab,jb->ia", s, t1)
    return b1, b2


def left_apply(y, t1, t2, g, im, mutate=None):
    """A^T y in packed coordinates."""
    no, nv = t1.shape
    return pack_adjoint(*sigma_t(*lower_full(y, no, nv), t1, t2, g, im, mutate))


# ------------------------------------------------------- properties of V


def eta_vector(t1, t2, g):
    """dE_CC/dt in packed coordinates."""
    ovov = g["ovov"]
    L = 2 * ovov - ovov.transpose(0, 3, 2, 1)
    lij = L.transpose(0, 2, 1, 3)  # [i,j,a,b]
    return pack_adjoint(2 * einsum("iajb,jb->ia", L, t1), lij)


def sym(x):
    return x + x.transpose(1, 0, 3, 2)


def omega_v(v, t1, t2, mutate=None):
    """(Omega1, Omega2) of the one-electron operator V (MO, active space)."""
    no = t1.shape[0]
    oo, ov, vv = v[:no, :no], v[:no, no:], v[no:, no:]
    fvv = vv - einsum("me,ma->ae", ov, t1)
    foo = oo + einsum("me,ie->mi", ov, t1)
    w1 = ov + einsum("ae,ie->ia", vv, t1) - einsum("mi,ma->ia", oo, t1)
    w1 -= einsum("me,ie,ma->ia", ov, t1, t1)
    theta = 2 * t2 - t2.transpose(0, 1, 3, 2)
    w1 += einsum("me,imae->ia", ov, theta)
    sign = -1.0 if mutate == "foo_sign" else 1.0
    w2 = einsum("be,ijae->ijab", fvv, t2) - sign * einsum("mj,imab->ijab", foo, t2)
    return w1, sym(w2)


def omega_v_dt(v, t1, t2, r1, r2):
    """d Omega_V / dt along (r1, r2)."""
    no = t1.shape[0]
    oo, ov, vv = v[:no, :no], v[:no, no:], v[no:, no:]
    fvv = vv - einsum("me,ma->ae", ov, t1)
    foo = oo + einsum("me,ie->mi", ov, t1)
    dfvv = -einsum("me,ma->ae", ov, r1)
    dfoo = einsum("me,ie->mi", ov, r1)
    w1 = einsum("ae,ie->ia", vv, r1) - einsum("mi,ma->ia", oo, r1)
    w1 -= einsum("me,ie,ma->ia", ov, r1, t1) + einsum("me,ie,ma->ia", ov, t1, r1)
    w1 += einsum("me,imae->ia", ov, 2 * r2 - r2.transpose(0, 1, 3, 2))
    w2 = einsum("be,ijae->ijab", fvv, r2) - einsum("mj,imab->ijab", foo, r2)
    w2 += einsum("be,ijae->ijab", dfvv, t2) - einsum("mj,imab->ijab", dfoo, t2)
    return w1, sym(w2)


def z_singles(lam, r1, mutate=None):
    """<0|Lambda_2 R_1 |ia>."""
    no, nv = r1.shape
    nov = no * nv
    m = np.zeros((nov, nov))
    m[np.tril_indices(nov)] = lam[nov:]
    m = m + m.T - np.diag(np.diag(m))
    w = 1.0 if mutate == "no_delta" else 2.0
    m[np.diag_indices(nov)] *= w
    return (m @ r1.ravel()).reshape(no, nv)


def ground_value(v, lam, t1, t2):
    """<0|(1+Lambda) e^-T V e^T|0> over the active electrons."""
    no = t1.shape[0]
    e_v = 2 * np.trace(v[:no, :no]) + 2 * np.sum(v[:no, no:] * t1)
    return e_v + lam @ pack(*omega_v(v, t1, t2))


def moment_0k(v, lam, r, t1, t2, mutate=None):
    no, nv = t1.shape
    r1, r2 = unpack(r, no, nv)
    w1, _ = omega_v(v, t1, t2)
    out = 2 * np.sum(v[:no, no:] * r1) + lam @ pack(*omega_v_dt(v, t1, t2, r1, r2))
    if mutate != "no_z":
        out += np.sum(z_singles(lam, r1, mutate) * w1)
    if mutate != "no_r0":
        out -= (lam @ r) * (lam @ pack(*omega_v(v, t1, t2)))
    return out


def moment_k0(v, left, t1, t2, mutate=None):
    return left @ pack(*omega_v(v, t1, t2, mutate))


# ------------------------------------------- brute force in the determinants


class BruteForce:
    """H-bar, Lambda and the moments from operators on the FCI vector: the
    similarity transform is applied literally (the series of e^T terminates)."""

    def __init__(self, h1, eri, no, t1, t2):
        self.norb = h1.shape[0]
        self.no, self.nv = no, self.norb - no
        self.ne = (no, no)
        nstr = cistring.num_strings(self.norb, no)
        self.shape = (nstr, nstr)
        self.h2 = direct_spin1.absorb_h1e(h1, eri, self.norb, self.ne, 0.5)
        self.t1, self.t2 = t1, t2
        self.hf = np.zeros(self.shape)
        self.hf[0, 0] = 1.0
        nov = no * self.nv
        columns, ranks = [], []
        for p in range(nov):
            columns.append(self.excite(p, self.hf))
        for p in range(nov):
            for q in range(p + 1):
                c = self.excite(p, self.excite(q, self.hf))
                columns.append(c * (0.5 if p == q else 1.0))
        self.basis = np.array([c.ravel() for c in columns]).T
        # Singles and doubles live on disjoint determinants, so the least
        # squares coefficients are the dual functionals.
        self.dual = np.linalg.pinv(self.basis, rcond=1e-10)
        self.nov = nov

    def e1(self, h1, c):
        return direct_nosym.contract_1e(h1, c, self.norb, self.ne).reshape(self.shape)

    def excite(self, p, c):
        i, a = divmod(p, self.nv)
        h = np.zeros((self.norb, self.norb))
        h[self.no + a, i] = 1.0
        return self.e1(h, c)

    def cluster(self, c):
        """T c = sum t1 E_ai + 1/2 sum t2 E_ai E_bj."""
        no, nv, n = self.no, self.nv, self.norb
        h = np.zeros((n, n))
        h[no:, :no] = self.t1.T
        out = self.e1(h, c)
        for j in range(no):
            for b in range(nv):
                h = np.zeros((n, n))
                h[no:, :no] = self.t2[:, j, :, b].T
                out += 0.5 * self.e1(h, self.excite(j * nv + b, c))
        return out

    def exp_t(self, c, sign):
        out, term = c.copy(), c
        for k in range(1, 2 * self.no + 2):
            term = sign * self.cluster(term) / k
            if np.abs(term).max() < 1e-15:
                break
            out = out + term
        return out

    def hbar(self, c):
        x = self.exp_t(c, 1.0)
        hx = direct_spin1.contract_2e(self.h2, x, self.norb, self.ne)
        return self.exp_t(hx.reshape(self.shape), -1.0)

    def vbar(self, v, c):
        return self.exp_t(self.e1(v, self.exp_t(c, 1.0)), -1.0)

    def solve(self):
        """(A, eta, E_CC, Omega): the packed Jacobian, gradient and residual."""
        h0 = self.hbar(self.hf).ravel()
        ecc = h0[0]
        cols = np.array(
            [self.hbar(c.reshape(self.shape)).ravel() for c in self.basis.T]
        ).T
        a = self.dual @ cols - ecc * np.eye(self.basis.shape[1])
        eta = cols[0].copy()
        return a, eta, ecc, self.dual @ h0

    def moments(self, v, lam, r, left):
        """(<0|(1+Lambda) V-bar R|0>, <0|L V-bar|0>), with r0 = -lambda . r."""
        ket = (self.basis @ r).reshape(self.shape) - (lam @ r) * self.hf
        x = self.vbar(v, ket).ravel()
        m0k = x[0] + lam @ (self.dual @ x)
        mk0 = left @ (self.dual @ self.vbar(v, self.hf).ravel())
        return m0k, mk0

    def ground(self, v, lam):
        x = self.vbar(v, self.hf).ravel()
        return x[0] + lam @ (self.dual @ x)


# ------------------------------------------------------------- reference CC


class Case:
    """RHF + CCSD on like-for-like integrals (exact, or DF with `aux`)."""

    def __init__(self, atom, basis, charge=0, aux=None):
        mol = gto.M(atom=atom, basis=basis, charge=charge, verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-13
        mf.conv_tol_grad = 1e-9
        mf.kernel()
        c = mf.mo_coeff
        if aux is None:
            eri = ao2mo.restore(1, ao2mo.full(mol, c), c.shape[1])
        else:
            from pyscf import df

            auxmol = df.addons.make_auxmol(mol, aux)
            j3c = df.incore.aux_e2(mol, auxmol, intor="int3c2e", aosym="s1")
            nao, naux = mol.nao_nr(), auxmol.nao_nr()
            low = np.linalg.cholesky(auxmol.intor("int2c2e"))
            b = np.linalg.solve(low, j3c.reshape(nao * nao, naux).T)
            b = einsum("Pmn,mp,nq->Ppq", b.reshape(naux, nao, nao), c, c)
            eri = einsum("Ppq,Prs->pqrs", b, b)
        self.setup(mol, mf, eri)

    def setup(self, mol, mf, eri, frozen=0):
        """From a converged RHF and the chemist MO integrals over the orbitals
        after the `frozen` lowest ones."""
        c = mf.mo_coeff[:, frozen:]
        self.mol, self.mf, self.eri, self.frozen = mol, mf, eri, frozen
        self.no = no = mol.nelectron // 2 - frozen
        self.nv = c.shape[1] - no
        self.e = mf.mo_energy[frozen:]
        ao = mol.intor("int1e_r")
        self.dip = [c.T @ m @ c for m in ao]
        core = mf.mo_coeff[:, :frozen]
        self.core_dip = np.array([2 * np.trace(core.T @ m @ core) for m in ao])
        # h with J - K of the occupied reference = diag(mo_energy).
        veff = 2 * einsum("pqii->pq", eri[:, :, :no, :no]) - einsum(
            "piiq->pq", eri[:, :no, :no, :]
        )
        self.h1 = np.diag(self.e) - veff
        self.mycc, self.eris = self.run_cc(np.diag(self.e))
        self.t1, self.t2 = self.mycc.t1, self.mycc.t2
        self.g = right.blocks(self.eris, no)
        self.im = right.intermediates(
            self.t1, self.t2, self.g, self.e[:no], self.e[no:]
        )
        return self

    def run_cc(self, fock):
        no, eri, nv = self.no, self.eri, self.nv
        mycc = cc.CCSD(self.mf, frozen=self.frozen or None)
        mycc.conv_tol = 1e-13
        mycc.conv_tol_normt = 1e-11
        mycc.max_cycle = 300
        mycc.verbose = 0
        eris = ccsd._ChemistsERIs()
        eris._common_init_(mycc)
        eris.fock = fock
        eris.mo_energy = self.e.copy()
        o, v = slice(0, no), slice(no, None)
        eris.oooo = eri[o, o, o, o].copy()
        eris.ovoo = eri[o, v, o, o].copy()
        eris.ovvo = eri[o, v, v, o].copy()
        eris.ovov = eri[o, v, o, v].copy()
        eris.oovv = eri[o, o, v, v].copy()
        from pyscf import lib

        ovvv = eri[o, v, v, v].copy()
        eris.ovvv = lib.pack_tril(ovvv.reshape(-1, nv, nv)).reshape(no, nv, -1)
        eris.vvvv = ao2mo.restore(4, eri[v, v, v, v].copy(), nv)
        mycc.kernel(eris=eris)
        assert mycc.converged
        return mycc, eris

    def dense(self, mutate=None):
        no, nv = self.no, self.nv
        dim = no * nv + no * nv * (no * nv + 1) // 2
        a = np.zeros((dim, dim))
        at = np.zeros((dim, dim))
        for k, u in enumerate(np.eye(dim)):
            a[:, k] = pack(
                *right.eom_matvec(*unpack(u, no, nv), self.t1, self.t2, self.g, self.im)
            )
            at[:, k] = left_apply(u, self.t1, self.t2, self.g, self.im, mutate)
        return a, at

    def nuclear_dipole(self):
        return einsum("z,zx->x", self.mol.atom_charges(), self.mol.atom_coords())


def eigen(a):
    """Positive real eigenvalues ascending, with right and biorthonormal left
    vectors (rows of inv(R)), so degenerate sets come out consistent."""
    w, r = np.linalg.eig(a)
    assert np.abs(w.imag).max() < 1e-8
    # A degenerate pair can come back as a conjugate pair with a rounding-sized
    # imaginary part; the second member then has to take Im, not Re again.
    r = np.where(w.imag < 0.0, r.imag, r.real)
    r = r / np.linalg.norm(r, axis=0)
    w = w.real
    assert np.linalg.cond(r) < 1e8, "dependent eigenvectors"
    left = np.linalg.inv(r)
    order = [k for k in np.argsort(w) if w[k] > 1e-8]
    return w[order], r[:, order], left[order].T


def clusters(w, n, tol=1e-6):
    """Index ranges of (near-)degenerate roots covering the first n."""
    out, k = [], 0
    while k < n:
        m = k + 1
        while m < len(w) and w[m] - w[m - 1] < tol:
            m += 1
        out.append(range(k, m))
        k = m
    return out


def strengths(case, w, r, left, lam, n, mutate=None):
    """Summed f per degenerate cluster."""
    out = []
    for cl in clusters(w, n):
        f = 0.0
        for k in cl:
            for d in case.dip:
                m0k = moment_0k(d, lam, r[:, k], case.t1, case.t2, mutate)
                mk0 = moment_k0(d, left[:, k], case.t1, case.t2, mutate)
                f += 2.0 / 3.0 * w[k] * m0k * mk0
        out.append((w[cl[0]], len(cl), f))
    return out


def fci_strengths(case, nroots):
    """(omega, degeneracy, summed f) from full CI on the same integrals."""
    norb, ne = case.no + case.nv, (case.no, case.no)
    e, c = direct_spin1.kernel(
        case.h1, case.eri, norb, ne, nroots=nroots, tol=1e-14, max_space=60
    )
    from pyscf.fci import spin_op

    singlets = [
        k
        for k in range(1, len(e))
        if abs(spin_op.spin_square(c[k], norb, ne)[0]) < 1e-6
    ]
    w = np.array([e[k] - e[0] for k in singlets])
    out = []
    for cl in clusters(w, len(w)):
        f = 0.0
        for k in cl:
            tdm = direct_spin1.trans_rdm1(c[0], c[singlets[k]], norb, ne)
            for d in case.dip:
                f += 2.0 / 3.0 * w[k] * np.sum(tdm * d) ** 2
        out.append((w[cl[0]], len(cl), f))
    return out


# ------------------------------------------------------------------ checks


def max_finite(values):
    """max() of the values, refusing NaN/inf (max(0.0, nan) is 0.0)."""
    values = list(values)
    if not all(np.isfinite(values)):
        raise AssertionError(f"non-finite value in an error reduction: {values}")
    return max(values)


def check(label, value, bar):
    print(f"  {label}: {value:.2e} (bar {bar:.0e})")
    if not value < bar:
        raise AssertionError(f"{label}: {value:.3e} >= {bar:.0e}")


def run_many_electron(atom, basis, nroots, label, ff=True, mutate=None):
    case = Case(atom, basis)
    t1, t2, no = case.t1, case.t2, case.no
    print(f"== {label}: no={no} nv={case.nv}")
    a, at = case.dense(mutate)
    check("transpose: max |A_t - A^T|", np.abs(at - a.T).max(), 1e-11)
    eta = eta_vector(t1, t2, case.g)
    lam = np.linalg.solve(a.T, -eta)

    # Omega_V against the residual of a perturbed Fock matrix (linear in V).
    v = case.dip[2] + case.dip[0]
    base = np.diag(case.e)

    def res(fock):
        eris = case.eris
        saved, eris.fock = eris.fock, fock
        r1, r2 = right.residual(case.mycc, eris, t1, t2)
        eris.fock = saved
        return pack(r1, r2)

    check(
        "Omega_V vs perturbed PySCF residual",
        np.abs(pack(*omega_v(v, t1, t2, mutate)) - (res(base + v) - res(base))).max(),
        1e-10,
    )

    # Ground-state dipole.
    case.mycc.solve_lambda(eris=case.eris)
    rdm = case.mycc.make_rdm1()
    mine = np.array([ground_value(d, lam, t1, t2) for d in case.dip])
    pyscf_mu = np.array([np.sum(rdm * d) for d in case.dip])
    check("Lambda dipole vs PySCF make_rdm1", np.abs(mine - pyscf_mu).max(), 1e-7)
    total = case.nuclear_dipole() - mine
    print(f"  unrelaxed CCSD dipole (a.u.): {total}")
    if ff:
        x = int(np.argmax(np.abs(total)))
        h, es = 2e-4, []  # truncation error falls as h^4
        for s in (-2, -1, 1, 2):
            mycc, _ = case.run_cc(base + s * h * case.dip[x])
            es.append(2 * s * h * np.trace(case.dip[x][:no, :no]) + mycc.e_corr)
        deriv = (es[0] - 8 * es[1] + 8 * es[2] - es[3]) / (12 * h)
        check("Lambda dipole vs finite field", abs(deriv - mine[x]), 1e-7)

    # Moments against the determinant-space construction.
    bf = BruteForce(case.h1, case.eri, no, t1, t2)
    a_bf, eta_bf, _, omega = bf.solve()
    check("brute force: CC residual", np.abs(omega).max(), 1e-8)
    check("brute force: |A - A_bf|", np.abs(a - a_bf).max(), 1e-8)
    check("brute force: |eta - eta_bf|", np.abs(eta - eta_bf).max(), 1e-10)
    lam_bf = np.linalg.solve(a_bf.T, -eta_bf)
    w, r, left = eigen(a_bf)
    n = clusters(w, nroots)[-1].stop
    check(
        "r0: eta.r/omega + lambda.r",
        max_finite(abs(eta_bf @ r[:, k] / w[k] + lam_bf @ r[:, k]) for k in range(n)),
        1e-9,
    )
    check(
        "ground dipole vs brute force",
        max_finite(
            abs(ground_value(d, lam, t1, t2) - bf.ground(d, lam_bf)) for d in case.dip
        ),
        1e-8,
    )
    worst0 = worst1 = 0.0
    for k in range(n):
        for d in case.dip:
            m0k, mk0 = bf.moments(d, lam_bf, r[:, k], left[:, k])
            worst0 = max_finite(
                [worst0, abs(moment_0k(d, lam, r[:, k], t1, t2, mutate) - m0k)]
            )
            worst1 = max_finite(
                [worst1, abs(moment_k0(d, left[:, k], t1, t2, mutate) - mk0)]
            )
    check("<0|V|k> vs brute force", worst0, 1e-8)
    check("<k|V|0> vs brute force", worst1, 1e-8)
    for wk, deg, f in strengths(case, w, r, left, lam, n, mutate):
        print(f"    omega {wk:.8f}  degeneracy {deg}  f {f:.8f}")


def run_two_electron(atom, basis, charge, nroots, label, mutate=None):
    case = Case(atom, basis, charge=charge)
    print(f"== {label}: two electrons, nv={case.nv}")
    a, at = case.dense(mutate)
    check("transpose: max |A_t - A^T|", np.abs(at - a.T).max(), 1e-11)
    lam = np.linalg.solve(a.T, -eta_vector(case.t1, case.t2, case.g))
    w, r, left = eigen(a)
    mine = strengths(case, w, r, left, lam, nroots, mutate)
    exact = fci_strengths(case, 4 * nroots + 8)
    dw = max_finite(abs(m[0] - e[0]) for m, e in zip(mine, exact))
    df = max_finite(abs(m[2] - e[2]) for m, e in zip(mine, exact))
    check("omega vs full CI", dw, 1e-7)
    check("f vs full CI", df, 1e-7)
    for (wk, deg, f), (_, degx, fx) in zip(mine, exact):
        assert deg == degx, (wk, deg, degx)
        print(f"    omega {wk:.8f}  degeneracy {deg}  f {f:.8f}  FCI {fx:.8f}")


def run_zero_amplitudes(atom, basis, label):
    """t = lambda = 0 on the singles block: CIS transition dipoles."""
    case = Case(atom, basis)
    no, nv = case.no, case.nv
    print(f"== {label}: T = 0")
    z1, z2 = np.zeros((no, nv)), np.zeros((no, no, nv, nv))
    w, x = np.linalg.eigh(right.cis_matrix(case.g, case.e[:no], case.e[no:]))
    lam = np.zeros(no * nv + no * nv * (no * nv + 1) // 2)
    worst = 0.0
    for k in range(3):
        r = pack(x[:, k].reshape(no, nv), z2)
        for d in case.dip:
            cis = 2 * np.sum(d[:no, no:] * x[:, k].reshape(no, nv)) ** 2
            got = moment_0k(d, lam, r, z1, z2) * moment_k0(d, r, z1, z2)
            worst = max_finite([worst, abs(got - cis)])
    check("<0|V|k><k|V|0> vs CIS 2 (V.X)^2", worst, 1e-12)


WATER = "O 0 0 0.117790; H 0 0.755453 -0.471161; H 0 -0.755453 -0.471161"


def main(mutate=None, full=False):
    run_two_electron("H 0 0 0; H 0 0 0.7414", "cc-pvdz", 0, 6, "H2/cc-pVDZ", mutate)
    run_two_electron("He 0 0 0; H 0 0 0.7743", "cc-pvdz", 1, 6, "HeH+/cc-pVDZ", mutate)
    run_zero_amplitudes(WATER, "sto-3g", "H2O/STO-3G")
    run_many_electron(WATER, "sto-3g", 6, "H2O/STO-3G", mutate=mutate)
    lih = "Li 0 0 0; H 0 0 1.5949"
    run_many_electron(lih, "sto-3g", 6, "LiH/STO-3G", mutate=mutate)
    if full:
        run_many_electron(lih, "6-31g", 6, "LiH/6-31G", mutate=mutate)
    print("all checks passed")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--full"]
    main(args[0] if args else None, full="--full" in sys.argv)
