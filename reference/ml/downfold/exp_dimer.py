"""Locality/transfer test: water dimer (6-31G), dressing vs monomer dressings (same local basis)."""

import sys, numpy as np, json
import lib, local
from geoms import h2o


def energy(d, c, h, G, nel):
    n = h.shape[0]
    hs, v = local.spin_expand(h, G)
    Q, _ = np.linalg.qr(np.hstack([d["Cocc"], np.eye(2 * n)]))
    return local.solve_plain(c, hs, v, nel, C0=Q)[0]


basis = sys.argv[1] if len(sys.argv) > 1 else "6-31g"
R = float(sys.argv[2]) if len(sys.argv) > 2 else 2.9  # O..O distance, Angstrom
# monomer A at origin, monomer B displaced along z roughly H-bonded (fixed, planar-ish)
A = [(s, np.array(p)) for s, p in h2o(0.9572, 104.52)]
B = [(s, np.array(p) + np.array([0.0, 0.0, 0.0])) for s, p in h2o(0.9572, 104.52)]
# rotate B by 180 deg about y and translate along x: donor/acceptor-like
Bm = [(s, np.array([-p[0] + R, p[1], -p[2]])) for s, p in B]
dimer = [(s, tuple(p)) for s, p in A] + [(s, tuple(p)) for s, p in Bm]
monA = [(s, tuple(p)) for s, p in A]
monB = [(s, tuple(p)) for s, p in Bm]
dd = local.dressing(dimer, basis, 4, with_full=True)
dA = local.dressing(monA, basis, 2, with_full=True)
dB = local.dressing(monB, basis, 2, with_full=True)
print(
    f"water dimer {basis}, R(O..O)={R} A: E_full CCSD dimer={dd['Ef']:.6f}  monomers {dA['Ef']:.6f} {dB['Ef']:.6f}  int.E(full CCSD)={1e3 * (dd['Ef'] - dA['Ef'] - dB['Ef']):.3f} mEh"
)
oa = dd["orb_atom"]
mono = np.isin(oa, [0, 1, 2]).astype(int)  # 0 -> monomer B orbitals
# local orbital ordering in dimer: anchor AO order = atoms 0,1,2 (A) then 3,4,5 (B); orbitals per monomer = 7
idxA = np.where(mono == 1)[0]
idxB = np.where(mono == 0)[0]
dh = dd["h_eff"] - dd["h_bare"]
dG = dd["G_eff"] - dd["G_bare"]
dc = dd["c_eff"] - dd["c_bare"]


def blocks(T, nd):
    res = {}
    import itertools

    for pat in itertools.product([0, 1], repeat=nd):
        sl = tuple(idxA if p == 1 else idxB for p in pat)
        res["".join("A" if p else "B" for p in pat)] = np.abs(T[np.ix_(*sl)]).max()
    return res


print("max|dh| blocks:", {k: round(v, 5) for k, v in blocks(dh, 2).items()})
b = blocks(dG, 4)
print(
    "max|dG| blocks (pq|rs index monomer pattern):",
    {k: round(v, 5) for k, v in b.items() if v > 1e-7 or True},
)


# monomer dressings placed block-diagonally
def embed(dm, idx, n):
    h = np.zeros((n, n))
    G = np.zeros((n, n, n, n))
    h[np.ix_(idx, idx)] = dm["h_eff"] - dm["h_bare"]
    G[np.ix_(idx, idx, idx, idx)] = dm["G_eff"] - dm["G_bare"]
    return h, G


n = dd["h_bare"].shape[0]
hA, GA = embed(dA, idxA, n)
hB, GB = embed(dB, idxB, n)
print(
    f"|dh_monomerA_in_dimer - dh_isolated|/|dh_iso| = {np.linalg.norm(dh[np.ix_(idxA, idxA)] - dA['h_eff'] + dA['h_bare']) / np.linalg.norm(dA['h_eff'] - dA['h_bare']):.4f}"
)
print(
    f"|dG_A_in_dimer - dG_isolated|/|dG_iso| = {np.linalg.norm(dG[np.ix_(idxA, idxA, idxA, idxA)] - dA['G_eff'] + dA['G_bare']) / np.linalg.norm(dA['G_eff'] - dA['G_bare']):.4f}"
)
nel = 20
Eb = energy(dd, dd["c_bare"], dd["h_bare"], dd["G_bare"], nel)
Et = energy(dd, dd["c_eff"], dd["h_eff"], dd["G_eff"], nel)
dc_mono = (dA["c_eff"] - dA["c_bare"]) + (dB["c_eff"] - dB["c_bare"])
Em = energy(
    dd, dd["c_bare"] + dc_mono, dd["h_bare"] + hA + hB, dd["G_bare"] + GA + GB, nel
)
Emc = energy(dd, dd["c_bare"] + dc_mono, dd["h_bare"], dd["G_bare"], nel)
Emf = energy(dd, dd["c_bare"] + dc_mono, dd["h_bare"] + hA + hB, dd["G_bare"], nel)
Ef = dd["Ef"]
print(
    f"vs full dimer CCSD ({Ef:.6f}):  bare P {1e3 * (Eb - Ef):+.2f} | true dimer H_eff {1e3 * (Et - Ef):+.3f} | sum of monomer dressings (const+h+G) {1e3 * (Em - Ef):+.3f} | monomer const only {1e3 * (Emc - Ef):+.3f} | const+h {1e3 * (Emf - Ef):+.3f} mEh"
)
