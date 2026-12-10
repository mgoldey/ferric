"""One Newton step with a cheap Hessian, from a projected compact-basis start.

Follow-up to dual_basis_operator.py: starts projected from cc-pVDZ miss the
diffuse polarization of polar dimers (0.6-0.7 kcal/mol after one augmented
build) and need three augmented DIIS builds. Induction is mostly Coulombic, so
solve the orbital response with a Hessian whose coupling is J only (cheap:
RI-J, no exchange), then evaluate. Full augmented builds: F[P0] for the
gradient and F[P1] for the energy -- two, like DIIS b=2.

Hessian-vector product for the closed-shell rotation C_o -> C_o + C_v x
(semicanonical blocks of F[P0]):
  H x = 4 [ (e_a - e_i) x + C_v^T (J[dP] - 0.5 c_K K[dP]) C_o ],
  dP = 2 (C_v x C_o^T + C_o x^T C_v^T),
with c_K = 0 ("J"), 1 ("JK", exact Newton), and no coupling at all ("diag").
Reported: error of E[P1] and of the dual-basis energy at P1.
"""

from __future__ import annotations

import argparse

import ferric
import numpy as np

from dual_basis_operator import FIRST, project
from dual_operator import MH, Ham
from pao_df import MOLECULES, System, split_dimer


def newton(h: Ham, c_o: np.ndarray, mode: str, tol: float = 1e-6, maxit: int = 60):
    s, x_orth, nocc = h.sys.s, h.x, h.sys.nocc
    f0, _ = h.fock(c_o, short=False)
    # orthonormal virtual complement, then semicanonicalize both blocks
    q = x_orth - c_o @ (c_o.T @ s @ x_orth)
    w, v = np.linalg.eigh(q.T @ s @ q)
    c_v = q @ v[:, w > 1e-8] / np.sqrt(w[w > 1e-8])
    eo, uo = np.linalg.eigh(c_o.T @ f0 @ c_o)
    ev, uv = np.linalg.eigh(c_v.T @ f0 @ c_v)
    c_o, c_v = c_o @ uo, c_v @ uv
    g = 4.0 * (c_v.T @ f0 @ c_o)
    de = ev[:, None] - eo[None, :]

    def hx(x):
        out = 4.0 * de * x
        if mode == "diag":
            return out
        dp = 2.0 * (c_v @ x @ c_o.T)
        dp = dp + dp.T
        g1 = h.full.j(dp)
        if mode == "JK":
            g1 = g1 - 0.5 * h.full.k(dp)
        return out + 4.0 * (c_v.T @ g1 @ c_o)

    # preconditioned CG on H x = -g
    x = np.zeros_like(g)
    r = -g - hx(x)
    z = r / (4.0 * de)
    p = z.copy()
    rz = np.sum(r * z)
    it = 0
    for it in range(1, maxit + 1):
        hp = hx(p)
        a = rz / np.sum(p * hp)
        x += a * p
        r -= a * hp
        if np.linalg.norm(r) < tol * np.linalg.norm(g):
            break
        z = r / (4.0 * de)
        rz_new = np.sum(r * z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    c1 = c_o + c_v @ x
    m = c1.T @ s @ c1
    w, v = np.linalg.eigh(m)
    c1 = c1 @ (v @ np.diag(w**-0.5) @ v.T)
    f1, e1 = h.fock(c1, short=False)
    cd = h.aufbau(f1)
    e_db = e1 + float(np.sum((2.0 * cd @ cd.T - 2.0 * c1 @ c1.T) * f1))
    return e1, e_db, it


def run(mol, small, big, jk, omega, modes):
    hs = Ham(System(mol, small, jk), jk, omega)
    hb = Ham(System(mol, big, jk), jk, None)
    c0b = hb.aufbau(hb.sys.h)
    c_ref, _ = hb.scf(c0b, short=False, builds=60)
    out = {"ref": hb.fock(c_ref, short=False)[1]}
    c_start = project(hb, small, hs.scf(hs.aufbau(hs.sys.h), short=True, builds=80)[0])
    for m in modes:
        out[m] = newton(hb, c_start, m)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--small", default="cc-pvdz")
    ap.add_argument("--big", default="aug-cc-pvdz")
    ap.add_argument("--jk-aux", default="def2-universal-jkfit")
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--modes", nargs="+", default=["diag", "J", "JK"])
    ap.add_argument("--alkanes", type=int, nargs="*", default=[8])
    ap.add_argument("--dimers", nargs="*", default=list(FIRST))
    a = ap.parse_args()
    small, big, jk = (ferric.BasisSet.bundled(x) for x in (a.small, a.big, a.jk_aux))
    print(f"SR-HF/{a.small} projected to {a.big}; one Newton step; errors of E[P1] / DB(P1)")
    hdr = "".join(f"{m + ' E':>12}{m + ' DB':>12}{'it':>4}" for m in a.modes)
    for n in a.alkanes:
        r = run(ferric.Molecule.from_xyz(str(MOLECULES / f"alkane_{n}.xyz")),
                small, big, jk, a.omega, a.modes)
        print(f"\nC{n}, mEh per carbon\n{'':16}{hdr}")
        print(f"{'':16}" + "".join(
            f"{(r[m][0] - r['ref']) * 1e3 / n:>12.4f}{(r[m][1] - r['ref']) * 1e3 / n:>12.4f}{r[m][2]:>4}"
            for m in a.modes))
    print(f"\nHF E_int error, kcal/mol\n{'dimer':16}{hdr}")
    for name in a.dimers:
        d = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / f"{name}.xyz"))
        rs = [run(m, small, big, jk, a.omega, a.modes) for m in (d, *split_dimer(d, FIRST[name]))]
        ref = (rs[0]["ref"] - rs[1]["ref"] - rs[2]["ref"]) * MH
        row = ""
        for m in a.modes:
            for k in (0, 1):
                row += f"{(rs[0][m][k] - rs[1][m][k] - rs[2][m][k]) * MH - ref:>12.3f}"
            row += f"{rs[0][m][2]:>4}"
        print(f"{name:16}{row}")


if __name__ == "__main__":
    main()
