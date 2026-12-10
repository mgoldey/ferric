"""Brainstorm item 4: orbital-optimized attenuated MP2 (OO-attMP2).

Minimizes L(C) = E_HF[C] + J2[t, C] over occupied-virtual rotations C = C_HF
exp(kappa), where J2 is the closed-shell Hylleraas functional with the
block-diagonal (semicanonical) Fock as H0 and the two-electron perturbation
(ia|jb) taken with the attenuated operator erfc(omega r)/r (or plain Coulomb,
for ordinary OO-MP2). There are no singles: the orbital rotations replace them.

J2 is stationary in the amplitudes, so dL/dkappa is the partial derivative at
fixed t; t is recomputed (numpy, semicanonical) at every point and JAX
differentiates L at fixed t through exp(kappa), the Fock matrix and the
attenuated integrals. Fitted 3-index tensors: Coulomb (JK fit) for the
reference, erfc or Coulomb (JK fit, shared per item 3) for the correlation.

Hypothesis under test: OO-MP2 overcorrelates because orbital relaxation feeds
on long-range, small-gap pairs; attenuation removes those pairs, so OO-attMP2
should move interaction energies far less than OO-MP2 moves MP2's.
"""

from __future__ import annotations

import argparse
import time

import ferric
import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize

from dual_operator import Ham
from pao_df import ANGSTROM_TO_BOHR, MOLECULES, System, split_dimer

jax.config.update("jax_enable_x64", True)
MH = 627.509474


class OOMP2:
    def __init__(self, mol, basis: str, aux: str, omega: float | None):
        bs, ax = ferric.BasisSet.bundled(basis), ferric.BasisSet.bundled(aux)
        self.sys = sys = System(mol, bs, ax)
        n = sys.s.shape[0]
        eye = np.eye(n)
        self.b_ref = jnp.asarray(sys.ints.df_mo(ax, eye, eye))
        self.b_cor = (
            jnp.asarray(sys.ints.df_mo(ax, eye, eye, operator="erfc",
                                       omega=omega / ANGSTROM_TO_BOHR))
            if omega else self.b_ref
        )
        self.h = jnp.asarray(sys.h)
        self.e_nuc = sys.ints.nuclear_repulsion()
        ham = Ham(sys, ax, None)
        c, _ = ham.scf(ham.aufbau(sys.h), short=False, builds=100)
        f, _ = ham.fock(c, short=False)
        _, u = np.linalg.eigh(ham.x.T @ f @ ham.x)
        self.c_hf = ham.x @ u  # canonical HF, all MOs
        self.no = sys.nocc
        self.nv = n - self.no
        self._grad = jax.jit(jax.value_and_grad(self._lagrangian))

    def _orbitals(self, x):
        no, nv = self.no, self.nv
        k = jnp.zeros((no + nv, no + nv))
        k = k.at[no:, :no].set(x.reshape(nv, no)).at[:no, no:].set(-x.reshape(nv, no).T)
        return jnp.asarray(self.c_hf) @ jax.scipy.linalg.expm(k)

    def _fock(self, c):
        co = c[:, : self.no]
        d = 2.0 * co @ co.T
        j = jnp.einsum("Ppq,Prs,rs->pq", self.b_ref, self.b_ref, d)
        x = jnp.einsum("Ppq,qi->Ppi", self.b_ref, co)
        k = 2.0 * jnp.einsum("Ppi,Pqi->pq", x, x)
        f = self.h + j - 0.5 * k
        return f, 0.5 * jnp.sum(d * (self.h + f)) + self.e_nuc

    def _lagrangian(self, x, t):
        c = self._orbitals(x)
        f_ao, e_ref = self._fock(c)
        co, cv = c[:, : self.no], c[:, self.no :]
        foo, fvv = co.T @ f_ao @ co, cv.T @ f_ao @ cv
        bia = jnp.einsum("Ppq,pi,qa->Pia", self.b_cor, co, cv)
        g = jnp.einsum("Pia,Pjb->iajb", bia, bia)
        tt = 2.0 * t - t.transpose(0, 3, 2, 1)  # T~_{ia,jb} = 2 t_iajb - t_ibja
        r = (
            jnp.einsum("ac,icjb->iajb", fvv, t) + jnp.einsum("bc,iajc->iajb", fvv, t)
            - jnp.einsum("ki,kajb->iajb", foo, t) - jnp.einsum("kj,iakb->iajb", foo, t)
        )
        return e_ref + 2.0 * jnp.sum(tt * g) + jnp.sum(tt * r)

    def amplitudes(self, x):
        """Stationary t_{ia,jb} at orbitals x (semicanonical solve, rotated back)."""
        c = np.asarray(self._orbitals(jnp.asarray(x)))
        f_ao, _ = self._fock(jnp.asarray(c))
        f_ao = np.asarray(f_ao)
        co, cv = c[:, : self.no], c[:, self.no :]
        eo, uo = np.linalg.eigh(co.T @ f_ao @ co)
        ev, uv = np.linalg.eigh(cv.T @ f_ao @ cv)
        bia = np.einsum("Ppq,pi,qa->Pia", np.asarray(self.b_cor), co @ uo, cv @ uv)
        g = np.einsum("Pia,Pjb->iajb", bia, bia)
        t = g / (eo[:, None, None, None] + eo[None, None, :, None]
                 - ev[None, :, None, None] - ev[None, None, None, :])
        return np.einsum("IAJB,iI,aA,jJ,bB->iajb", t, uo, uv, uo, uv, optimize=True)

    def energy_and_grad(self, x):
        t = jnp.asarray(self.amplitudes(x))
        e, g = self._grad(jnp.asarray(x), t)
        return float(e), np.asarray(g)

    def run(self, gtol=1e-6):
        x0 = np.zeros(self.no * self.nv)
        e0, _ = self.energy_and_grad(x0)
        res = scipy.optimize.minimize(
            self.energy_and_grad, x0, jac=True, method="L-BFGS-B",
            options={"gtol": gtol, "maxiter": 300},
        )
        return e0, float(res.fun), int(res.nit), bool(res.success)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--basis", default="aug-cc-pvdz")
    ap.add_argument("--aux", default="def2-universal-jkfit")
    ap.add_argument("--omega", type=float, default=0.42)
    ap.add_argument("--dimers", nargs="+", default=["water_dimer", "ammonia_dimer", "methane_dimer"])
    ap.add_argument("--fd-check", action="store_true")
    args = ap.parse_args()
    first = {"water_dimer": 3, "ammonia_dimer": 4, "methane_dimer": 5, "ethylene_dimer": 6}
    if args.fd_check:
        mol = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / "water_dimer.xyz"))
        oo = OOMP2(split_dimer(mol, 3)[0], args.basis, args.aux, args.omega)
        x = np.random.default_rng(0).standard_normal(oo.no * oo.nv) * 1e-2
        _, g = oo.energy_and_grad(x)
        d = np.random.default_rng(1).standard_normal(x.size)
        h = 1e-5
        fd = (oo.energy_and_grad(x + h * d)[0] - oo.energy_and_grad(x - h * d)[0]) / (2 * h)
        print(f"FD check: analytic {g @ d:.10f}  central {fd:.10f}")
        return
    print(
        f"{args.basis}, fit {args.aux}, no counterpoise. E_int in kcal/mol; "
        "OO shift = OO minus canonical."
    )
    print(f"  {'dimer':<16}{'method':<10}{'canonical':>11}{'OO':>10}{'OO shift':>10}{'iters':>7}{'s':>7}")
    for name in args.dimers:
        dimer = ferric.Molecule.from_xyz(str(MOLECULES / "s22" / f"{name}.xyz"))
        parts = (dimer, *split_dimer(dimer, first[name]))
        for label, omega in (("attMP2", args.omega), ("MP2", None)):
            t0 = time.perf_counter()
            rs = [OOMP2(m, args.basis, args.aux, omega).run() for m in parts]
            e_can = (rs[0][0] - rs[1][0] - rs[2][0]) * MH
            e_oo = (rs[0][1] - rs[1][1] - rs[2][1]) * MH
            ok = "" if all(r[3] for r in rs) else " (not conv)"
            print(
                f"  {name:<16}{label:<10}{e_can:>11.3f}{e_oo:>10.3f}{e_oo - e_can:>10.3f}"
                f"{max(r[2] for r in rs):>7}{time.perf_counter() - t0:>7.0f}{ok}", flush=True,
            )


if __name__ == "__main__":
    main()
