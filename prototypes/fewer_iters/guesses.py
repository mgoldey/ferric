"""Initial densities. make(spec, sys) -> (D0, info).

  minao            ferric's default guess (captured through fock_hook)
  basis:<name>     whole-system SCF in a small basis (exact loop, loose gate 1e-4,
                   from that basis' MINAO), occupied orbitals projected into the
                   target basis (S_bb^-1 S_bs C, re-orthonormalised): no target build
  frag:<R>[:F|D]   overlapping-fragment guess. Units = heavy atom + its hydrogens
                   (a water = one unit). For every unit (the core) the fragment is
                   every unit whose heavy atom lies within R angstrom of the core's,
                   cut covalent bonds capped with H. Each fragment: ferric run_dft
                   wB97X/def2-SVP (its defaults, density_conv 1e-5). Assembly per
                   atom pair (A, B): the block from the fragment cored on A's unit
                   (if B is in it) and from the one cored on B's unit, averaged;
                   absent pairs are 0. F: aufbau of the assembled Fock;
                   D: natural orbitals of the assembled density (top nocc).
                   F is assembled as F - mu S (mu = the fragment's mid-gap), which
                   decays like the density, then mu S is added back: zero-filling
                   far blocks of F itself broke the guess (rms(dD) ~ 14 at C8).
                   R -> infinity: every fragment is the whole molecule, D0 = the SCF.
"""
from __future__ import annotations

import time
import warnings

import numpy as np

import ferric
from fi import Sys, minao_guess

ANG = 1.8897261246257702
RCOV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}
XH = {"C": 1.09, "N": 1.01, "O": 0.96, "S": 1.34}


def make(spec: str, s):
    kind, _, arg = spec.partition(":")
    if kind == "minao":
        return minao_guess(s), {}
    if kind == "ref":
        from fi import HERE
        return np.load(HERE / f".cache/ref_{s.name}.npz")["d"], {}
    if kind == "basis":
        return small_basis(s, arg)
    if kind == "frag":
        r, _, how = arg.partition(":")
        return fragment_guess(s, float(r), how or "F")
    raise ValueError(spec)


def occ_orbitals(d, sm, nocc):
    """C (S-orthonormal) spanning the top nocc natural orbitals of d."""
    w, u = np.linalg.eigh(sm)
    sh = (u * np.sqrt(w)) @ u.T
    shi = (u / np.sqrt(w)) @ u.T
    e, v = np.linalg.eigh(sh @ d @ sh)
    return shi @ v[:, ::-1][:, :nocc]


def small_basis(s, basis):
    from scf2 import run

    t = time.perf_counter()
    ss = Sys(s.name, basis=basis, mol=s.mol)
    r = run(ss, minao_guess(ss), mode="exact", conv=1e-4)
    cs = occ_orbitals(r["d"], ss.s, ss.nocc)
    sbs = np.asarray(s.ints.overlap_with(ss.bs))
    cb = np.linalg.solve(s.s, sbs @ cs)
    m = cb.T @ s.s @ cb
    w, u = np.linalg.eigh(m)
    cb = cb @ (u / np.sqrt(w)) @ u.T
    return 2.0 * cb @ cb.T, dict(small_nao=ss.nao, small_builds=r["exact"],
                                 small_wall=time.perf_counter() - t)


def _geometry(mol):
    sym = list(mol.symbols())
    xyz = np.asarray(mol.coords(), float)  # angstrom
    return sym, xyz


def units(sym, xyz):
    heavy = [i for i, e in enumerate(sym) if e != "H"]
    owner = {}
    for i, e in enumerate(sym):
        if e == "H":
            dist = [np.linalg.norm(xyz[i] - xyz[h]) for h in heavy]
            owner[i] = heavy[int(np.argmin(dist))]
    us = {h: [h] + [i for i, o in owner.items() if o == h] for h in heavy}
    bonds = [(a, b) for ai, a in enumerate(heavy) for b in heavy[ai + 1:]
             if np.linalg.norm(xyz[a] - xyz[b]) < 1.15 * (RCOV[sym[a]] + RCOV[sym[b]])]
    # a terminal heavy atom with no hydrogens (=O of S=O / C=O) joins its neighbour's
    # unit, so a cut never splits a multiple bond (an odd-electron fragment otherwise)
    deg = {h: [b for a, b in bonds if a == h] + [a for a, b in bonds if b == h] for h in heavy}
    for h in list(us):
        if len(deg[h]) == 1 and len(us[h]) == 1 and deg[h][0] in us:
            us[deg[h][0]] += us.pop(h)
            heavy.remove(h)
    bonds = [(a, b) for a, b in bonds if a in us and b in us]
    return heavy, us, bonds


ZNUC = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}


def fragments(sym, xyz, r):
    heavy, us, bonds = units(sym, xyz)
    out = []
    for h in heavy:
        near = sorted(heavy, key=lambda v: np.linalg.norm(xyz[v] - xyz[h]))
        mem = [v for v in near if np.linalg.norm(xyz[v] - xyz[h]) <= r]
        while True:
            atoms = sorted(a for v in mem for a in us[v])
            caps = []
            for a, b in bonds:
                for x, y in ((a, b), (b, a)):
                    if x in mem and y not in mem:
                        u = (xyz[y] - xyz[x]) / np.linalg.norm(xyz[y] - xyz[x])
                        caps.append(xyz[x] + XH[sym[x]] * u)
            nel = sum(ZNUC[sym[a]] for a in atoms) + len(caps)
            if nel % 2 == 0 or len(mem) == len(near):
                break
            # a cut multiple (aromatic) bond left an odd count: grow by the next-nearest
            # unit, a choice that depends only on the core's surroundings
            mem.append(near[len(mem)])
        out.append(dict(core=us[h], atoms=atoms, caps=caps))
    return out


def run_fragment(fr, sym, xyz, basis):
    lines = [f"{sym[a]} {xyz[a][0]:.8f} {xyz[a][1]:.8f} {xyz[a][2]:.8f}" for a in fr["atoms"]]
    lines += [f"H {c[0]:.8f} {c[1]:.8f} {c[2]:.8f}" for c in fr["caps"]]
    mol = ferric.Molecule.from_xyz_string(f"{len(lines)}\nfrag\n" + "\n".join(lines) + "\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ferric.run_dft(mol, ferric.BasisSet.bundled(basis), "HYB_GGA_XC_WB97X", density_conv=1e-5)
    c = np.asarray(res.mo_coefficients())
    eps = np.asarray(res.orbital_energies())
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled(basis))
    sm = ints.overlap()
    nocc = ints.nelec // 2
    mu = 0.5 * (eps[nocc - 1] + eps[nocc])  # mid-gap: F - mu S decays like D, so
    f = sm @ c @ np.diag(eps - mu) @ c.T @ sm  # zero-filled far blocks cost little
    aoat = np.asarray(ints.ao_atoms())
    return f, np.asarray(res.density()), aoat, int(getattr(res, "iterations", -1) or -1), mu


def fragment_guess(s, r, how="F", basis="def2-svp"):
    t = time.perf_counter()
    sym, xyz = _geometry(s.mol)
    aoat = np.asarray(s.ints.ao_atoms())
    slices = [np.flatnonzero(aoat == a) for a in range(len(sym))]
    acc = np.zeros((s.nao, s.nao))
    wt = np.zeros((s.nao, s.nao))
    frs = fragments(sym, xyz, r)
    iters, sizes, mus = [], [], []
    for fr in frs:
        f, d, fat, it, mu = run_fragment(fr, sym, xyz, basis)
        mus.append(mu)
        m = f if how == "F" else d
        iters.append(it)
        sizes.append(len(fr["atoms"]) + len(fr["caps"]))
        loc = {a: np.flatnonzero(fat == k) for k, a in enumerate(fr["atoms"])}
        for a in fr["core"]:
            for b in fr["atoms"]:
                blk = m[np.ix_(loc[a], loc[b])]
                acc[np.ix_(slices[a], slices[b])] += blk
                wt[np.ix_(slices[a], slices[b])] += 1.0
                acc[np.ix_(slices[b], slices[a])] += blk.T
                wt[np.ix_(slices[b], slices[a])] += 1.0
    m = np.where(wt > 0, acc / np.maximum(wt, 1), 0.0)
    filled = float((wt > 0).mean())
    if how == "F":  # F - mu S assembled; add mu S back with the mean mid-gap
        d0 = s.aufbau(m + float(np.mean(mus)) * s.s)[0]
    else:
        c = occ_orbitals(m, s.s, s.nocc)
        d0 = 2.0 * c @ c.T
    return d0, dict(n_frag=len(frs), frag_atoms_mean=float(np.mean(sizes)),
                    frag_atoms_max=int(max(sizes)), frag_iters=iters, filled=filled,
                    frag_wall=time.perf_counter() - t)
