"""F12 doubles of a molecule from Psi4's integrals and ferric's working equations, for both
normalizations of the geminal: exp(-g r)/g (the cusp condition with the fixed amplitudes, what
ferric uses) and exp(-g r) (what Psi4 uses, equal at g = 1 only). cc-pVDZ-F12, OptRI CABS,
one frozen core, Psi4's six-Gaussian fit. Needs Psi4 and memory for the full four-index
integrals of the union basis (2 GB for HF).

    python psi4_gamma_check.py testdata/molecules/hf.xyz 0.9 1.0
"""

import sys

import numpy as np
import psi4

psi4.core.be_quiet()
psi4.set_memory("6 GB")
name, fz = sys.argv[1], 1
geometry = open(name).read().split("\n", 2)[2].strip() + "\nunits angstrom"
gs = [float(x) for x in sys.argv[2:]]
mol = psi4.geometry(geometry + "\nsymmetry c1\nno_com\nno_reorient")
psi4.set_options(
    {
        "basis": "cc-pvdz-f12",
        "scf_type": "pk",
        "e_convergence": 1e-11,
        "d_convergence": 1e-10,
    }
)
esc, w = psi4.energy("scf", return_wfn=True)
O = w.basisset()
no = w.nalpha()
eps = w.epsilon_a().np
C = w.Ca().np
nmo = C.shape[1]
bl = psi4.driver.qcdb.libmintsbasisset.BasisSet
psi4.set_options({"cabs_basis": "cc-pvdz-f12-optri"})
par = bl.pyconstruct_combined(
    mol.save_string_xyz(),
    ["BASIS", "CABS_BASIS"],
    ["cc-pvdz-f12", "cc-pvdz-f12-optri"],
    ["ORBITAL", "F12"],
    ["cc-pvdz-f12", "cc-pvdz-f12"],
)
R0 = psi4.core.BasisSet.construct_from_pydict(mol, par, 1)
mi = psi4.core.MintsHelper(R0)
# Everything over the union basis: Psi4 refuses mixed kets (A O|A O).
S, T, U = (np.asarray(m()) for m in (mi.ao_overlap, mi.ao_kinetic, mi.ao_potential))
Cr = np.linalg.solve(S, np.asarray(mi.ao_overlap(R0, O)) @ C)
print("orbital transfer err", abs(Cr.T @ S @ Cr - np.eye(nmo)).max(), "nri", len(S))
L = np.linalg.cholesky(S)
Y = np.linalg.solve(L.T, np.eye(len(S)))  # Y^T S Y = 1
Z = Y.T @ S @ Cr
uu, ss, _ = np.linalg.svd(Z, full_matrices=True)
CP = np.hstack([Cr, Y @ uu[:, nmo:]])
npp = CP.shape[1]
Co = Cr[:, :no]


def fam(f, full=True):
    I = np.asarray(f())
    n = len(S)
    I = (I.reshape(-1, n) @ Co).reshape(n, n, n, no)
    I = np.einsum("mnlj,ni->milj", I, Co, optimize=True)
    return np.einsum("mP,milj,lQ->PiQj", CP, I, CP if full else Co, optimize=True)


E4 = np.asarray(mi.ao_eri())
J = np.einsum("mnls,ls->mn", E4, Co @ Co.T, optimize=True)
coul = fam(lambda: E4)
k = np.einsum("PkQk->PQ", coul)
f = CP.T @ (T + U + 2 * J) @ CP - k
print(
    name,
    "SCF",
    esc,
    "fock diag err",
    abs(np.diag(f)[:nmo] - eps).max(),
    "ncabs",
    npp - nmo,
)
for g in gs:
    cg = [(e, -c) for e, c in mi.f12_cgtg(g)]  # + sign: approximates exp(-g r)
    stg = fam(lambda: mi.ao_f12(cg))
    g2 = fam(lambda: mi.ao_f12_squared(cg), False)
    y = fam(lambda: mi.ao_f12g12(cg), False)
    tau = fam(lambda: mi.ao_f12_double_commutator(cg), False)
    P = np.zeros((npp, npp), bool)
    P[:nmo, :nmo] = 1
    P[:no, nmo:] = 1
    P[nmo:, :no] = 1
    R = stg.transpose(1, 3, 0, 2)
    RW = R * P
    G = coul.transpose(1, 3, 0, 2)
    V = y[:no].transpose(0, 2, 1, 3) - np.einsum("mnPQ,ijPQ->mnij", RW, G)
    X0 = g2[:no].transpose(0, 2, 1, 3)
    XX = X0 - np.einsum("mnPQ,ijPQ->mnij", RW, RW)
    fk = lambda M, q: (
        np.einsum("PR,mnRQ->mnPQ", q, M) + np.einsum("mnPR,RQ->mnPQ", M, q)
    )
    ff = k.copy()
    ff[nmo:] += f[nmo:]
    # ff[P,i]: exchange over every P plus f over the CABS components
    kf = 0
    for a, b in (
        ("mP,Pinj->mnij", 0),
        ("nP,Pjmi->mnij", 0),
        ("iP,Pmnj->mnij", 0),
        ("jP,Pnmi->mnij", 0),
    ):
        kf = kf + np.einsum(a, ff.T[:no], g2)
    e = eps[:no]
    e4 = e[:, None, None, None] + e[None, :, None, None] + e[None, None, :, None] + e
    ii = np.einsum("mnPQ,ijPQ->mnij", RW, fk(R, f))
    BB = (
        0.5 * e4 * X0
        + tau[:no].transpose(0, 2, 1, 3)
        + 0.5 * kf
        - np.einsum("mnPQ,ijPQ->mnij", R, fk(R, k))
        - ii
        - ii.transpose(2, 3, 0, 1)
        + np.einsum("mnPQ,ijPQ->mnij", RW, fk(RW, f))
    )
    c = np.einsum("ca,ckbl->klab", f[nmo:, no:nmo], stg[nmo:, :, no:nmo])
    c = c + c.transpose(1, 0, 3, 2)
    ev = eps[no:nmo]
    gg = G[:, :, no:nmo, no:nmo]
    d = np.eye(no)
    act = slice(fz, no)
    den = ev[:, None] + ev - e[:, None, None, None] - e[None, :, None, None]
    for lab, s in (("cusp exp(-gr)/g", 1 / g), ("no 1/g        ", 1.0)):
        t = (
            -s
            * (
                0.375 * np.einsum("mi,nj->mnij", d, d)
                + 0.125 * np.einsum("mj,ni->mnij", d, d)
            )[act, act][:, :, act, act]
        )
        cs = 2 * t - t.transpose(1, 0, 2, 3)
        q = lambda M: M[act, act][:, :, act, act]
        epf = (
            2 * np.sum(q(V) * cs)
            + np.sum(np.einsum("mnkl,klij->mnij", t, q(BB)) * cs)
            - np.einsum(
                "mn,mnij,mnij->",
                (e[:, None] + e)[act, act],
                np.einsum("mnkl,klij->mnij", t, q(XX)),
                cs,
            )
        )
        cc = np.einsum("ijkl,klab->ijab", t, c[act, act])
        dn = den[act, act]
        g0 = gg[act, act]
        amp = -(2 * g0 - g0.transpose(0, 1, 3, 2)) / dn
        c1 = 2 * np.sum(amp * cc)
        c2 = -np.sum(cc * (2 * cc - cc.transpose(0, 1, 3, 2)) / dn)
        print(
            f"gamma {g} {lab} pair {epf:.10f} c1 {c1:.10f} c2 {c2:.10f} doubles {epf + c1 + c2:.10f}",
            flush=True,
        )
