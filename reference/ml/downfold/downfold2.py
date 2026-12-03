"""Atom-localised (projected AO-subset) model spaces: P_virt = best virtual-space image of a chosen AO
subset, with the Fock coupling P<->Q (virtual-virtual) removed at first order by a one-body generator."""

from __future__ import annotations
import numpy as np, ferric
import lib, downfold as df
from nocomm import comm, lin, dagger


def ao_subset(atoms, basis, spec):
    """AO indices of cc-pVDZ-like basis kept by spec: dict z -> list of shell ranks per l:
    spec[z] = {l: n_keep} keeps the first n_keep shells of angular momentum l on that element."""
    mol = lib.make_mol(atoms)
    bs = ferric.BasisSet.bundled(basis)
    ao = ferric.AoIntegrals(mol, bs)
    off = ao.shell_offsets()
    sat = ao.shell_atoms()
    els = [ferric.Molecule.__dict__ and None]  # placeholder
    zs = [
        {"H": 1, "He": 2, "Li": 3, "C": 6, "N": 7, "O": 8, "F": 9}[s] for s, _ in atoms
    ]
    keep = []
    count = {}
    for ish in range(len(sat)):
        a = sat[ish]
        z = zs[a]
        l = bs.shells(z)[count.get((a, "idx"), 0)][0]
        count[(a, "idx")] = count.get((a, "idx"), 0) + 1
        r = count.get((a, l), 0)
        count[(a, l)] = r + 1
        if r < spec[z].get(l, 0):
            keep += list(range(off[ish], off[ish + 1]))
    return keep


def build(S, keep, kp=None, nested=4, quiet=True):
    """Return dict with rotated-basis (e0,f,v), t2, kappa generator, n_virt_P (spatial)."""
    I = S["I"]
    C = S["C"]
    no = S["nocc"]
    eps = S["eps"]
    Sm = I["S"]
    nv = C.shape[1] - no
    Cv = C[:, no:]
    W = Cv.T @ Sm[:, keep]  # <a|mu>
    u, s, vt = np.linalg.svd(W, full_matrices=True)
    if kp is None:
        kp = len(keep) - no
    Up = u[:, :kp]
    Uq = u[:, kp:]
    ev = eps[no:]
    F = np.diag(ev)
    # diagonalise Fock inside each block
    wp, vp = np.linalg.eigh(Up.T @ F @ Up)
    wq, vq = np.linalg.eigh(Uq.T @ F @ Uq)
    U = np.hstack(
        [Up @ vp, Uq @ vq]
    )  # columns: P block, Q block (virtual-space rotation)
    Cn = np.hstack([C[:, :no], Cv @ U])
    hm, g = lib.mo_ints(I["h"], I["eri"], Cn)
    h, v, sp, sg = lib.spin_orbital(hm, g, no)
    e0, f, v = lib.normal_order_hf(h, v, 2 * no, I["enuc"])
    # first-order amplitudes in canonical basis (S['f'], S['v']) rotated
    t2c = lib.mp1_t2(S["f"], S["v"], S["no"])
    Uso = np.kron(U, np.eye(2))
    t2 = np.einsum("ijab,ac,bd->ijcd", t2c, Uso, Uso, optimize=True)
    fo = f[2 * no :, 2 * no :]
    nP = 2 * kp
    return dict(
        e0=e0,
        f=f,
        v=v,
        t2=t2,
        no=2 * no,
        N=f.shape[0],
        nP=nP,
        kp=kp,
        U=U,
        sv=s,
        fPQ=np.abs(fo[:nP, nP:]).max(),
        eP=np.concatenate([wp, wq]),
    )


def heff_rot(B, nested=4, kappa=True, all_orders=False, amps="mp1", ccsd_t=None):
    e0, f, v, no, N, nP = B["e0"], B["f"], B["v"], B["no"], B["N"], B["nP"]
    gamma = np.zeros(N)
    gamma[:no] = 1
    t2 = B["t2"] if amps == "mp1" else ccsd_t[1]
    t1 = None if amps == "mp1" else ccsd_t[0]
    T = df.sigma_from_amps(t1, t2, no, N, nP)
    sig = lin((1.0, T), (-1.0, dagger(T)))
    if kappa:
        fv = f[no:, no:]
        d = np.diag(fv)
        K = np.zeros((N, N))
        nvv = N - no
        for p in range(nvv):
            for q in range(nvv):
                if (p < nP) != (q < nP):
                    K[no + p, no + q] = -fv[p, q] / (d[p] - d[q])
        sig = lin((1.0, sig), (1.0, {1: K}))
    Hh = {0: e0, 1: f, 2: v}
    term = Hh
    tot = dict(Hh)
    fact = 1.0
    cum = [dict(Hh)]
    for n in range(1, nested + 1):
        term = comm(term, sig, gamma, maxrank=2)
        fact *= n
        tot = lin((1.0, tot), (1.0 / fact, term))
        cum.append(tot)
    return cum if all_orders else tot
