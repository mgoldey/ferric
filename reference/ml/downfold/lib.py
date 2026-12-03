"""Integrals, RHF, spin-orbital helpers and a spin-orbital CCSD for a generic
normal-ordered Hamiltonian (e0, f, v) -- v[p,q,r,s] = <pq||rs>.  numpy only."""

from __future__ import annotations
import numpy as np
import ferric

ANG = 1.0


def geom_string(atoms):
    return "\n".join(f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z) in atoms)


def make_mol(atoms, charge=0):
    xyz = f"{len(atoms)}\n\n" + geom_string(atoms)
    return ferric.Molecule.from_xyz_string(xyz, charge=charge)


def ao_ints(mol, basis):
    bs = ferric.BasisSet.bundled(basis)
    ao = ferric.AoIntegrals(mol, bs)
    S = np.asarray(ao.overlap())
    h = np.asarray(ao.hcore())
    eri = np.asarray(ao.eri())
    return dict(
        S=S,
        h=h,
        eri=eri,
        enuc=mol.nuclear_repulsion(),
        nelec=mol.nelec(),
        ao_atoms=list(ao.ao_atoms()),
        nao=ao.nao,
    )


def rhf(S, h, eri, nelec, enuc, maxit=200, tol=1e-11):
    n = S.shape[0]
    no = nelec // 2
    s, U = np.linalg.eigh(S)
    X = U / np.sqrt(s)
    e, C = np.linalg.eigh(X.T @ h @ X)
    C = X @ C
    D = C[:, :no] @ C[:, :no].T
    Eold = 0
    diis_f = []
    diis_e = []
    for it in range(maxit):
        J = np.einsum("pqrs,rs->pq", eri, D)
        K = np.einsum("prqs,rs->pq", eri, D)
        F = h + 2 * J - K
        E = enuc + np.sum(D * (h + F))
        err = X.T @ (F @ D @ S - S @ D @ F) @ X
        diis_f.append(F)
        diis_e.append(err)
        if len(diis_f) > 8:
            diis_f.pop(0)
            diis_e.pop(0)
        if len(diis_f) > 1:
            m = len(diis_f)
            B = -np.ones((m + 1, m + 1))
            B[m, m] = 0
            for i in range(m):
                for j in range(m):
                    B[i, j] = np.sum(diis_e[i] * diis_e[j])
            rhs = np.zeros(m + 1)
            rhs[m] = -1
            c = np.linalg.solve(B, rhs)[:m]
            F = sum(ci * Fi for ci, Fi in zip(c, diis_f))
        e, C = np.linalg.eigh(X.T @ F @ X)
        C = X @ C
        D = C[:, :no] @ C[:, :no].T
        if abs(E - Eold) < tol and np.abs(err).max() < 1e-8:
            break
        Eold = E
    J = np.einsum("pqrs,rs->pq", eri, D)
    K = np.einsum("prqs,rs->pq", eri, D)
    F = h + 2 * J - K
    E = enuc + np.sum(D * (h + F))
    e, C = np.linalg.eigh(X.T @ F @ X)
    C = X @ C
    return E, e, C


def mo_ints(h, eri, C):
    hm = C.T @ h @ C
    g = np.einsum("pqrs,pi->iqrs", eri, C, optimize=True)
    g = np.einsum("iqrs,qj->ijrs", g, C, optimize=True)
    g = np.einsum("ijrs,rk->ijks", g, C, optimize=True)
    g = np.einsum("ijks,sl->ijkl", g, C, optimize=True)
    return hm, g


def spin_orbital(hm, g, nocc):
    """Spin orbital h and antisym <pq||rs> (physicist) in order [occ a/b pairs..., virt a/b pairs...].
    Returns h_so, v_so, spatial index of each spin orbital, spin."""
    nmo = hm.shape[0]
    order = [(p, s) for p in range(nmo) for s in (0, 1)]
    occ = [(p, s) for (p, s) in order if p < nocc]
    vir = [(p, s) for (p, s) in order if p >= nocc]
    lst = occ + vir
    sp = np.array([x[0] for x in lst])
    sg = np.array([x[1] for x in lst])
    h = hm[np.ix_(sp, sp)] * (sg[:, None] == sg[None, :])
    # <pq|rs> = (pr|qs) delta(sp,sr) delta(sq,ss)
    g1 = g[np.ix_(sp, sp, sp, sp)]  # (pr|qs) indexing [p,r,q,s]
    # need chemist (p r|q s): g1[p,r,q,s] with axes ordered (p,r,q,s) -> physicist [p,q,r,s]
    # build with chemist array indexed (a,b,c,d) -> take a=p,b=r,c=q,d=s
    phys = np.einsum("prqs->pqrs", g1) * (
        (sg[:, None, None, None] == sg[None, None, :, None])
        & (sg[None, :, None, None] == sg[None, None, None, :])
    )
    v = phys - np.einsum("pqrs->pqsr", phys)
    return h, v, sp, sg


def normal_order_hf(h, v, nocc_so, enuc):
    """HF-normal-ordered (e0, f, v) for a spin-orbital Hamiltonian whose first nocc_so are occupied."""
    o = slice(0, nocc_so)
    f = h + np.einsum("piqi->pq", v[:, o, :, o])
    e0 = enuc + np.einsum("ii->", h[o, o]) + 0.5 * np.einsum("ijij->", v[o, o, o, o])
    return e0, f, v


def ccsd_so(
    f, v, no, maxit=200, tol=1e-10, t1=None, t2=None, quiet=True, return_t=False
):
    """Spin-orbital CCSD (Stanton-Gauss) for normal-ordered (f, v): returns correlation energy
    E_corr = E_CCSD - e0 (e0 = reference energy of the same Hamiltonian)."""
    N = f.shape[0]
    o = slice(0, no)
    vv = slice(no, N)
    nv = N - no
    fo = np.diag(f)[o]
    fv = np.diag(f)[vv]
    D1 = fo[:, None] - fv[None, :]
    D2 = (
        fo[:, None, None, None]
        + fo[None, :, None, None]
        - fv[None, None, :, None]
        - fv[None, None, None, :]
    )
    oooo = v[o, o, o, o]
    ooov = v[o, o, o, vv]
    oovv = v[o, o, vv, vv]
    ovov = v[o, vv, o, vv]
    ovvo = v[o, vv, vv, o]
    ovvv = v[o, vv, vv, vv]
    vvvv = v[vv, vv, vv, vv]
    vvvo = v[vv, vv, vv, o]
    vvoo = v[vv, vv, o, o]
    ovoo = v[o, vv, o, o]
    ooVO = v[o, o, vv, o]
    foo = f[o, o]
    fvv = f[vv, vv]
    fov = f[o, vv]
    dfoo = foo - np.diag(np.diag(foo))
    dfvv = fvv - np.diag(np.diag(fvv))
    if t1 is None:
        t1 = fov / D1 * 0 if False else np.zeros((no, nv))
        t1 = fov / D1
        t2 = oovv / D2

    def energy(t1, t2):
        return (
            np.einsum("ia,ia->", fov, t1)
            + 0.25 * np.einsum("ijab,ijab->", oovv, t2)
            + 0.5 * np.einsum("ijab,ia,jb->", oovv, t1, t1)
        )

    E = energy(t1, t2)
    hist = []
    es = np.einsum
    for it in range(maxit):
        tt = t2 + 0.5 * (es("ia,jb->ijab", t1, t1) - es("ib,ja->ijab", t1, t1))
        ta = t2 + es("ia,jb->ijab", t1, t1) - es("ib,ja->ijab", t1, t1)
        Fae = (
            dfvv
            - 0.5 * es("me,ma->ae", fov, t1)
            + es("mf,mafe->ae", t1, v[o, vv, vv, vv])
            - 0.5 * es("mnaf,mnef->ae", tt, oovv)
        )
        Fmi = (
            dfoo
            + 0.5 * es("ie,me->mi", t1, fov)
            + es("ne,mnie->mi", t1, ooov)
            + 0.5 * es("inef,mnef->mi", tt, oovv)
        )
        Fme = fov + es("nf,mnef->me", t1, oovv)
        Wmnij = (
            oooo
            + es("je,mnie->mnij", t1, ooov)
            - es("ie,mnje->mnij", t1, ooov)
            + 0.25 * es("ijef,mnef->mnij", ta, oovv)
        )
        Wabef = (
            vvvv
            - es("mb,amef->abef", t1, v[vv, o, vv, vv])
            + es("ma,bmef->abef", t1, v[vv, o, vv, vv])
            + 0.25 * es("mnab,mnef->abef", ta, oovv)
        )
        Wmbej = (
            ovvo
            + es("jf,mbef->mbej", t1, ovvv)
            - es("nb,mnej->mbej", t1, v[o, o, vv, o])
            - es("jnfb,mnef->mbej", 0.5 * t2 + es("jf,nb->jnfb", t1, t1), oovv)
        )
        # T1
        r1 = (
            fov
            + es("ie,ae->ia", t1, Fae)
            - es("ma,mi->ia", t1, Fmi)
            + es("imae,me->ia", t2, Fme)
            - es("nf,naif->ia", t1, ovov)
            - 0.5 * es("imef,maef->ia", t2, ovvv)
            - 0.5 * es("mnae,nmei->ia", t2, v[o, o, vv, o])
        )
        # T2
        X = Fae - 0.5 * es("mb,me->be", t1, Fme)
        P1 = es("ijae,be->ijab", t2, X)
        P1 = P1 - P1.transpose(0, 1, 3, 2)
        Y = Fmi + 0.5 * es("je,me->mj", t1, Fme)
        P2 = es("imab,mj->ijab", t2, Y)
        P2 = P2 - P2.transpose(1, 0, 2, 3)
        P3 = es("imae,mbej->ijab", t2, Wmbej) - es("ie,ma,mbej->ijab", t1, t1, ovvo)
        P3 = P3 - P3.transpose(1, 0, 2, 3)
        P3 = P3 - P3.transpose(0, 1, 3, 2)
        P4 = es("ie,abej->ijab", t1, v[vv, vv, vv, o])
        P4 = P4 - P4.transpose(1, 0, 2, 3)
        P5 = es("ma,mbij->ijab", t1, ovoo)
        P5 = P5 - P5.transpose(0, 1, 3, 2)
        r2 = (
            oovv
            + P1
            - P2
            + 0.5 * es("mnab,mnij->ijab", ta, Wmnij)
            + 0.5 * es("ijef,abef->ijab", ta, Wabef)
            + P3
            + P4
            - P5
        )
        t1n = r1 / D1
        t2n = r2 / D2
        # DIIS
        vec = np.concatenate([t1n.ravel(), t2n.ravel()])
        old = np.concatenate([t1.ravel(), t2.ravel()])
        hist.append((vec, vec - old))
        if len(hist) > 8:
            hist.pop(0)
        if len(hist) > 2:
            m = len(hist)
            B = -np.ones((m + 1, m + 1))
            B[m, m] = 0
            for i in range(m):
                for j in range(m):
                    B[i, j] = hist[i][1] @ hist[j][1]
            rhs = np.zeros(m + 1)
            rhs[m] = -1
            try:
                c = np.linalg.solve(B, rhs)[:m]
                vec = sum(ci * h[0] for ci, h in zip(c, hist))
            except np.linalg.LinAlgError:
                pass
        t1n = vec[: t1.size].reshape(t1.shape)
        t2n = vec[t1.size :].reshape(t2.shape)
        En = energy(t1n, t2n)
        dt = np.abs(vec - old).max()
        t1, t2 = t1n, t2n
        if not quiet:
            print(it, En, dt)
        if abs(En - E) < tol and dt < 1e-7:
            E = En
            break
        E = En
    else:
        raise RuntimeError("CCSD not converged")
    return (E, t1, t2) if return_t else E


def mp1_t2(f, v, no):
    N = f.shape[0]
    o = slice(0, no)
    vv = slice(no, N)
    fo = np.diag(f)[o]
    fv = np.diag(f)[vv]
    D2 = (
        fo[:, None, None, None]
        + fo[None, :, None, None]
        - fv[None, None, :, None]
        - fv[None, None, None, :]
    )
    return v[o, o, vv, vv] / D2
