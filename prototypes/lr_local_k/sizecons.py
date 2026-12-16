"""Size consistency of the local LR K (fit=lmo), at fixed densities.

  sizecons.py far      A...B far apart with D_AB = D_A (+) D_B (block diagonal):
                       water...water at 50 A (monomer RHF/def2-SVP density) and two C8
                       chains 30 A apart (the cached C8 RHF/def2-SVP density).
                       Error = E_LR(method) - E_LR(exact link_k); additive iff
                       err(AB) == err(A) + err(B).
  sizecons.py scan     water dimer along its lattice O...O direction, 3.0..16 A, each
                       point with its own RHF/def2-SVP density: error of the local
                       fit minus the two monomers' errors (the non-additive part), and
                       whether it jumps when domains reach across.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/user/ferric/prototypes/lr_family")
import ferric  # noqa: E402
from family import family_basis  # noqa: E402
from local_k import OMEGA, LocalK, lmos  # noqa: E402
from water import dimer_path, xyz  # noqa: E402

HERE = Path(__file__).parent
BS = ferric.BasisSet.bundled("def2-svp")
TMS = (1e-5, 1e-4)


def errors(mol, D, tms=TMS):
    ints = ferric.AoIntegrals(mol, BS)
    aux = family_basis(mol.atomic_numbers(), 1)
    S = np.asarray(ints.overlap())
    e = lambda K: -0.25 * float(np.sum(D * K))  # noqa: E731
    ex = e(np.asarray(ints.link_k(D, operator="erf", omega=OMEGA, thresh=1e-11, screening="csb")[0]))
    C, cent, _ = lmos(mol, BS, S, D)
    V = np.asarray(ints.eri2(aux, operator="erf", omega=OMEGA))
    out = {"E_exact": ex, "nat": mol.natoms()}
    # global family-1 fit through df_mo (K = 2 X^T X over the occupied factor)
    Kg = np.zeros((ints.nao, ints.nao))
    for _a, _b, blk in ints.df_mo_batches(aux, C, np.eye(ints.nao), max_gb=0.5,
                                           operator="erf", omega=OMEGA):
        x = np.asarray(blk).reshape(-1, ints.nao)
        Kg += x.T @ x
    out["err_global"] = (e(2 * Kg) - ex) * 1e6
    for tm in tms:
        lk = LocalK(mol, BS, ints, aux, C, cent, R=6.0, tc=1e-6, tm=tm)
        K = lk.build(V, "atom", "lmo")[0]
        out[f"err_{tm:g}"] = (e(K) - ex) * 1e6
        out[f"M_{tm:g}"] = lk.stats()["M_atoms"]
        out[f"D_{tm:g}"] = lk.stats()["D_atoms"]
    return out


def mol_from(atoms_xyz):
    return ferric.Molecule.from_xyz_string(atoms_xyz)


def read_xyz(p):
    lines = Path(p).read_text().split("\n")
    n = int(lines[0])
    sy = [ln.split()[0] for ln in lines[2:2 + n]]
    x = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[2:2 + n]])
    return sy, x


def write(sy, x, comment=""):
    return f"{len(sy)}\n{comment}\n" + "".join(
        f"{s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n" for s, p in zip(sy, x))


def rhf_density(mol):
    r = ferric.run_rhf(mol, BS, density_conv=1e-8, energy_conv=1e-10, eri="direct", k_builder="link")
    nocc = sum(mol.atomic_numbers()) // 2
    C = np.asarray(r.mo_coefficients())[:, :nocc]
    return 2 * C @ C.T


def far():
    res = {}
    # water...water at 50 A: the first molecule of the lattice and a translated copy
    sy, x = read_xyz(dimer_path(4.0))
    a_sy, a_x = sy[:3], x[:3]
    shift = np.array([50.0, 0, 0])
    # C8...C8 30 A apart, perpendicular to the chain (alkane_8.xyz runs along its longest axis)
    c_sy, c_x = read_xyz("/home/user/ferric/testdata/molecules/alkane_8.xyz")
    ax = np.linalg.svd(c_x - c_x.mean(0))[2]
    cshift = ax[1] * 30.0
    for name, (s1, x1, sh, dens) in {
        "water": (a_sy, a_x, shift, None),
        "C8": (c_sy, c_x, cshift, np.load(HERE / ".cache/D_C8.npy")),
    }.items():
        mA = mol_from(write(s1, x1))
        mB = mol_from(write(s1, x1 + sh))
        mAB = mol_from(write(s1 + s1, np.vstack([x1, x1 + sh])))
        DA = rhf_density(mA) if dens is None else dens
        n = len(DA)
        DAB = np.zeros((2 * n, 2 * n))
        DAB[:n, :n] = DA
        DAB[n:, n:] = DA
        t = time.perf_counter()
        rA, rB, rAB = errors(mA, DA), errors(mB, DA), errors(mAB, DAB)
        res[name] = {"A": rA, "B": rB, "AB": rAB}
        print(f"{name} (sep {np.linalg.norm(sh):.0f} A) {time.perf_counter() - t:.0f}s", flush=True)
        for k in [k for k in rAB if k.startswith("err")]:
            nonadd = rAB[k] - rA[k] - rB[k]
            print(f"  {k:12s} A {rA[k]:+.6f} B {rB[k]:+.6f} AB {rAB[k]:+.6f} uEh  "
                  f"AB-(A+B) {nonadd:+.2e} uEh", flush=True)
        for k in [k for k in rAB if k[:2] in ("M_", "D_")]:
            print(f"  {k:8s} A {rA[k]:.2f} AB {rAB[k]:.2f} atoms per LMO", flush=True)
    (HERE / "sizecons/sizecons_far.json").write_text(json.dumps(res, indent=1))


def scan():
    sy, x = read_xyz(dimer_path(4.0))
    mono = {}
    for k in (0, 1):
        m = mol_from(write(sy[3 * k:3 * k + 3], x[3 * k:3 * k + 3]))
        mono[k] = errors(m, rhf_density(m))
    rows = []
    for r in np.concatenate([np.arange(3.0, 8.0, 0.25), np.arange(8.0, 16.01, 0.5)]):
        sy, x = read_xyz(dimer_path(float(r)))
        m = mol_from(write(sy, x))
        o = errors(m, rhf_density(m))
        row = {"R": float(r), **o}
        msg = f"R {r:5.2f} A"
        for k in [k for k in o if k.startswith("err")]:
            row["nonadd_" + k[4:]] = o[k] - mono[0][k] - mono[1][k]
            msg += f"  {k[4:]} {o[k]:+.4f} (non-add {row['nonadd_' + k[4:]]:+.4f})"
        msg += f"  |M| {o['M_1e-05']:.1f}/{o['M_0.0001']:.1f} |D| {o['D_1e-05']:.1f}/{o['D_0.0001']:.1f}"
        print(msg, flush=True)
        rows.append(row)
    (HERE / "sizecons/sizecons_scan.json").write_text(json.dumps({"mono": mono, "rows": rows}, indent=1))


if __name__ == "__main__":
    {"far": far, "scan": scan}[sys.argv[1]]()
    _ = xyz
