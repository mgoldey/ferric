"""RI-MP2 nuclear gradient from the adjoint of a traced tensor program.

    python reference/ml/adjoint/rimp2_gradient.py [--fd]

The energy is the traced program in ``methods.py``. ``ferric.tensor_adjoint``
supplies dE/d(Co, Cv, h, g, T, Jinv) at fixed amplitudes (the unrelaxed
densities / Lagrangian); the orbital response is the Z-vector solved with the
native ``Cphf``; the AO-integral derivatives are analytic where ferric exposes
them (h, S, J/K skeleton) and a 4-point central difference OF THE INTEGRALS
(never of energies) for the contractions it does not expose (4-index ERI
against a general tensor, 3-index (P|mn) and 2-index (P|Q) against the adjoint
tensors).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ferric
import methods
from ferric import tensor_adjoint as ta

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"


def fd_integrals(mol, make, h=3e-4):
    """d/dx of an integral tensor built from a geometry: 4-point central
    difference over every Cartesian coordinate, shape (3N, *tensor)."""
    sym = mol.symbols()
    x0 = np.array(mol.coords_bohr())
    out = []
    for at in range(len(sym)):
        for c in range(3):
            v = []
            for s in (2, 1, -1, -2):
                y = x0.copy()
                y[at, c] += s * h
                v.append(make(ferric.Molecule.from_arrays(sym, y, units="bohr")))
            out.append((-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h))
    return np.array(out)


class Reference:
    """Everything the gradient needs at the converged RHF point."""

    def __init__(self, mol, bs, aux, frozen=False):
        self.mol, self.bs, self.aux = mol, bs, aux
        self.ao = ferric.AoIntegrals(mol, bs)
        rhf = ferric.run_rhf(mol, bs, density_conv=1e-12, energy_conv=1e-13)
        self.rhf = rhf
        self.C = np.asarray(rhf.mo_coefficients())
        self.eps = np.asarray(rhf.orbital_energies())
        self.no = mol.nelec() // 2
        self.nao = self.ao.nao
        self.nv = self.nao - self.no
        self.Co, self.Cv = self.C[:, : self.no], self.C[:, self.no :]
        self.h = self.ao.hcore()
        self.g = self.ao.eri()
        self.T = self.ao.eri3(aux)
        self.J2 = self.ao.eri2(aux)
        self.Jinv = np.linalg.inv(self.J2)
        self.naux = self.J2.shape[0]
        self.x = [self.Co, self.Cv, self.h, self.g, self.T, self.Jinv]


def solve_amplitudes(ref, res):
    return ta.solve_linear_residual(res, *ref.x, tol=1e-13)


def adjoint_gradients(ref, mode="stationary", progs=None):
    """(E, [dE/dCo, dE/dCv, dE/dh, dE/dg, dE/dT, dE/dJinv], t) at fixed orbitals."""
    res, obj, hyl = progs or methods.rimp2_programs(ref.nao, ref.no, ref.nv, ref.naux)
    t = solve_amplitudes(ref, res)
    if mode == "stationary":
        adj = ta.vjp(hyl, wrt=range(1, 7), primal=True)
        out = adj(t, *ref.x, 1.0)
        return float(out[0]), [np.asarray(a) for a in out[1:]], t
    fp = ta.FixedPoint(res, obj)
    val, gx, _ = fp.gradient(t, *ref.x, tol=1e-13)
    return val, [np.asarray(a) for a in gx], t


def assemble(ref, grads, h=3e-4):
    """dE/dR for all 3N coordinates from the adjoint tensors."""
    gco, gcv, gh, gg, gT, gJinv = grads
    ao, no, nv, C, eps = ref.ao, ref.no, ref.nv, ref.C, ref.eps
    n3 = 3 * ref.mol.natoms()
    # explicit AO-integral derivatives -------------------------------------
    hx = ao.hcore_deriv()
    sx = ao.overlap_deriv()
    enn = np.asarray(ao.grad_nuclear_repulsion()).reshape(-1)
    gx = fd_integrals(ref.mol, lambda m: ferric.AoIntegrals(m, ref.bs).eri(), h)
    tx = fd_integrals(ref.mol, lambda m: ferric.AoIntegrals(m, ref.bs).eri3(ref.aux), h)
    j2x = fd_integrals(
        ref.mol, lambda m: ferric.AoIntegrals(m, ref.bs).eri2(ref.aux), h
    )
    # (P|Q)^-1 enters through its adjoint: d Jinv = -Jinv dJ Jinv
    gJ = -ref.Jinv @ gJinv @ ref.Jinv
    explicit = (
        enn
        + np.einsum("mn,xmn->x", gh, hx)
        + gx.reshape(n3, -1) @ gg.reshape(-1)
        + tx.reshape(n3, -1) @ gT.reshape(-1)
        + j2x.reshape(n3, -1) @ gJ.reshape(-1)
    )
    # orbital part ------------------------------------------------------------
    G = np.hstack([gco, gcv])
    M = C.T @ G
    w = C @ M @ C.T
    term1 = -0.5 * np.einsum("mn,xmn->x", w, sx)
    b = M[no:, :no] - M[:no, no:].T
    cphf = ao.cphf(C, list(eps), no)
    z = cphf.solve(b, tol=1e-12, max_iter=200)
    d = 2.0 * ref.Co @ ref.Co.T
    jx, kx = ao.jk_deriv(d)
    fx = hx + jx - 0.5 * kx
    smo = np.einsum("mp,xmn,nq->xpq", C, sx, C)
    ds = np.array(
        [
            -(C @ smo[x][:, :no] @ ref.Co.T + (C @ smo[x][:, :no] @ ref.Co.T).T)
            for x in range(n3)
        ]
    )
    jj, kk = ao.jk(ds)
    f1 = jj - 0.5 * kk
    rhs = (
        np.einsum("ma,xmn,ni->xai", ref.Cv, fx, ref.Co)
        + np.einsum("ma,xmn,ni->xai", ref.Cv, f1, ref.Co)
        - 0.5 * (eps[no:, None] + eps[None, :no])[None] * smo[:, no:, :no]
    )
    term2 = -np.einsum("ai,xai->x", z, rhs)
    return (explicit + term1 + term2).reshape(-1, 3), dict(
        explicit=explicit, term1=term1, term2=term2, z=z
    )


AMMONIA = (
    "4\n\nN 0.0 0.0 0.12\nH 0.0 0.94 -0.28\nH 0.81 -0.47 -0.28\nH -0.81 -0.47 -0.28\n"
)
MOLECULES = {"H2O": WATER, "NH3": AMMONIA}


def fd_energy_gradient(mol, bs, aux, h=2e-3):
    """Central differences (4-point) of run_rimp2 ENERGIES, every coordinate."""
    sym = mol.symbols()
    x0 = np.array(mol.coords_bohr())

    def energy(y):
        m = ferric.Molecule.from_arrays(sym, y, units="bohr")
        r = ferric.run_rimp2(m, bs, aux, scf_density_conv=1e-12, scf_energy_conv=1e-14)
        return r.total_energy

    g = np.zeros_like(x0)
    for at in range(len(sym)):
        for c in range(3):
            v = []
            for s in (2, 1, -1, -2):
                y = x0.copy()
                y[at, c] += s * h
                v.append(energy(y))
            g[at, c] = (-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h)
    return g


def main(fd=False, names=("H2O", "NH3")):
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    for name in names:
        mol = ferric.Molecule.from_xyz_string(MOLECULES[name])
        ref = Reference(mol, bs, aux)
        ana = ferric.run_rimp2(
            mol,
            bs,
            aux,
            with_gradient=True,
            scf_density_conv=1e-12,
            scf_energy_conv=1e-13,
        )
        ga = ana.gradient()
        gfd = fd_energy_gradient(mol, bs, aux) if fd else None
        print(
            f"== {name}  nao={ref.nao} occ={ref.no} aux={ref.naux}  |grad| max {np.abs(ga).max():.3e}"
        )
        for mode in ("stationary", "implicit"):
            t0 = time.perf_counter()
            e, grads, t = adjoint_gradients(ref, mode)
            t1 = time.perf_counter()
            grad, parts = assemble(ref, grads)
            e += mol.nuclear_repulsion()
            line = (
                f"  [{mode:10s}] dE vs run_rimp2 {e - ana.total_energy:+.1e}  "
                f"max|grad - run_rimp2 analytic| {np.abs(grad - ga).max():.2e}"
            )
            if gfd is not None:
                line += f"  max|grad - FD(E)| {np.abs(grad - gfd).max():.2e}"
            nz = (parts["explicit"] + parts["term1"]).reshape(-1, 3)
            line += f"  (without the Z-vector term: {np.abs(nz - ga).max():.1e})"
            print(line, f" [adjoint+solve {t1 - t0:.2f}s]")
        if gfd is not None:
            print(f"  analytic vs FD(E): {np.abs(ga - gfd).max():.2e}")
        # translational invariance of the assembled gradient
        print(
            f"  sum over atoms (translational invariance): {np.abs(grad.sum(axis=0)).max():.1e}"
        )


if __name__ == "__main__":
    main("--fd" in sys.argv)
