"""Oracles and structural checks.  Run: python checks.py [results/main.json]
1. beta=CCSD reproduces ferric run_ccsd / run_ccsd_t to 1e-8 (RI ERIs, exact-SCF Fock, frozen core)
2. every member is orbital-invariant (random occ-occ / vir-vir rotations)
3. every member is size-extensive: E(HF...HF at 50 A) = 2 E(HF)
"""

import sys, json, os
import numpy as np
import ferric
from ferric import BasisSet, run_ccsd, run_ccsd_t
import lcc, systems, family as F
from lcc import Ham, spin_orbital


def ham_oracle(mol, nfc, aux):
    s = systems.build(mol, "6-31g", nfc=nfc, aux=aux)
    no = s["nocc"]
    eri = s["eri"]
    J = 2 * np.einsum("pqkk->pq", eri[:, :, :no, :no])
    K = np.einsum("pkkq->pq", eri[:, :no, :no, :])
    s["h"] = np.diag(s["eps"]) - (
        J - K
    )  # RHF Fock == diag(eps) exactly, as run_ccsd uses
    return s


def check_oracle():
    print("== 1. oracle vs run_ccsd / run_ccsd_t (RI ERIs)")
    import dataset

    for name, f, aux in (
        ("H2O", 1.0, "def2-svp-rifit"),
        ("H2O", 1.5, "def2-svp-rifit"),
        ("NH3", 1.0, "def2-svp-rifit"),
        ("HF", 1.0, "def2-svp-rifit"),
    ):
        b, nfc, _ = dataset.SPECS[name]
        mol = b(f)
        bs = BasisSet.bundled("6-31g")
        ax = BasisSet.bundled(aux)
        r = run_ccsd_t(mol, bs, ax, frozen_core=nfc)
        s = ham_oracle(mol, nfc, aux)
        H = Ham(*spin_orbital(s["h"], s["eri"], s["nocc"]))
        o = lcc.solve(H, tol=1e-11)
        et = lcc.e_triples(H, o["t1"], o["t2"])
        print(
            f"   {name} x{f}: CCSD mine {o['e']:.10f} ferric {r.correlation_energy:.10f} diff {o['e'] - r.correlation_energy:+.1e}"
            f" | (T) diff {et - r.t_correction:+.1e}"
        )


def rand_rot(rng, n):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q


def check_invariance(beta, gamma, s0):
    print("== 2. orbital invariance (random occ-occ and vir-vir rotations), H2O x1.5")
    import dataset

    d = dataset.load("H2O", 1.5, verbose=False)
    h, eri, no = d["h"], d["eri"], int(d["nocc"])
    n = h.shape[0]
    rng = np.random.default_rng(1)
    U = np.zeros((n, n))
    U[:no, :no] = rand_rot(rng, no)
    U[no:, no:] = rand_rot(rng, n - no)
    h2 = U.T @ h @ U
    e2 = np.einsum("pqrs,pP,qQ,rR,sS->PQRS", eri, U, U, U, U, optimize=True)
    for lab, b, g in (
        ("CCSD", F.BETA_CCSD, None),
        ("DCSD", F.BETA_DCSD, None),
        ("global", beta, None),
        ("functional", beta, gamma),
    ):
        es = []
        for hh, ee in ((h, eri), (h2, e2)):
            H = Ham(*spin_orbital(hh, ee, no))
            o = lcc.solve(
                H,
                F.weights(b),
                F.make_extra(g if g is not None else np.zeros(3), s0),
                tol=1e-11,
                maxit=300,
            )
            es.append(o["e"])
        print(
            f"   {lab:10s} E {es[0]:.10f}  rotated {es[1]:.10f}  diff {es[0] - es[1]:+.1e}"
        )


def direct_sum(s):
    """Two non-interacting copies of a restricted system as ONE restricted system whose occupied
    and virtual blocks are each randomly rotated (delocalised over both fragments)."""
    h, eri, no = s["h"], s["eri"], s["nocc"]
    n = h.shape[0]
    nv = n - no
    N = 2 * n
    idx = lambda frag, orb: frag * n + orb
    H = np.zeros((N, N))
    E = np.zeros((N,) * 4)
    for fr in (0, 1):
        sl = slice(fr * n, (fr + 1) * n)
        H[sl, sl] = h
        E[sl, sl, sl, sl] = eri
    # order: occ(A), occ(B), vir(A), vir(B)
    order = (
        [idx(0, i) for i in range(no)]
        + [idx(1, i) for i in range(no)]
        + [idx(0, a) for a in range(no, n)]
        + [idx(1, a) for a in range(no, n)]
    )
    H = H[np.ix_(order, order)]
    E = E[np.ix_(order, order, order, order)]
    rng = np.random.default_rng(3)
    U = np.zeros((N, N))
    U[: 2 * no, : 2 * no] = rand_rot(rng, 2 * no)
    U[2 * no :, 2 * no :] = rand_rot(rng, 2 * nv)
    Hr = U.T @ H @ U
    Er = np.einsum("pqrs,pP,qQ,rR,sS->PQRS", E, U, U, U, U, optimize=True)
    return Hr, Er, 2 * no


def check_extensive(beta, gamma, s0):
    print(
        "== 3a. exact additivity: two non-interacting HF x1.5 copies, occupied/virtual spaces DELOCALISED by a random rotation"
    )
    from ferric import Molecule

    mono = Molecule.from_arrays(
        ["H", "F"], [[0, 0, 0], [0, 0, 0.9168 * 1.5]], units="angstrom"
    )
    sm = systems.build(mono, "6-31g", nfc=1)
    Hm = Ham(*spin_orbital(sm["h"], sm["eri"], sm["nocc"]))
    hh, ee, nn = direct_sum(sm)
    Hdd = Ham(*spin_orbital(hh, ee, nn))
    for lab, b, g in (
        ("CCSD", F.BETA_CCSD, None),
        ("DCSD", F.BETA_DCSD, None),
        ("global", beta, None),
        ("functional", beta, gamma),
    ):
        ex = F.make_extra(g if g is not None else np.zeros(3), s0)
        em = lcc.solve(Hm, F.weights(b), ex, tol=1e-11, maxit=300)["e"]
        od = lcc.solve(Hdd, F.weights(b), ex, tol=1e-11, maxit=400)
        print(
            f"   {lab:10s} E(AB)-2E(A) = {od['e'] - 2 * em:+.2e}  (conv {od['converged']})"
        )
    print(
        "== 3b. real supermolecule: HF...HF at 50 A (SCF-level dipole/finite-precision offsets are shared by CCSD)"
    )
    dim = Molecule.from_arrays(
        ["H", "F", "H", "F"],
        [[0, 0, 0], [0, 0, 1.3752], [50, 0, 0], [50, 0, 1.3752]],
        units="angstrom",
    )
    sd = systems.build(dim, "6-31g", nfc=2)
    Hd = Ham(*spin_orbital(sd["h"], sd["eri"], sd["nocc"]))
    r = {}
    for lab, b, g in (
        ("CCSD", F.BETA_CCSD, None),
        ("DCSD", F.BETA_DCSD, None),
        ("global", beta, None),
        ("functional", beta, gamma),
    ):
        ex = F.make_extra(g if g is not None else np.zeros(3), s0)
        em = lcc.solve(Hm, F.weights(b), ex, tol=1e-11, maxit=300)["e"]
        od = lcc.solve(Hd, F.weights(b), ex, tol=1e-11, maxit=300)
        r[lab] = od["e"] - 2 * em
        print(
            f"   {lab:10s} E(dimer)-2E(mono) = {r[lab]:+.2e}   minus CCSD's {r[lab] - r['CCSD']:+.1e}"
        )


if __name__ == "__main__":
    beta, gamma, s0 = F.BETA_DCSD, np.array([0.3, 0.2, -0.2]), 0.1
    p = sys.argv[1] if len(sys.argv) > 1 else None
    if p and os.path.exists(p):
        r = json.load(open(p))
        beta = np.array(r["beta_global"])
        gamma = np.array(r["gamma_func"])
        s0 = r["s0"]
        print("using fitted parameters from", p)
        bf = np.array(r["beta_func"])
    check_oracle()
    check_invariance(beta, gamma, s0)
    check_extensive(beta, gamma, s0)
