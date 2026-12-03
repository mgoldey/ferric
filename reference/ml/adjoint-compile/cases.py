"""A `Case` hides method differences: base arrays, which of them are DF blocks B,
energy(base) and the adjoints dE/dB (Lagrangian/implicit for the iterative ones)."""

from __future__ import annotations

import numpy as np

import common
import progs


class Case:
    def __init__(self, mol, method):
        self.mol, self.method = mol, method
        d = common.load(mol, with_cc=(method in ("ccd", "lccd")))
        self.d = d
        no, nv, P = d["no"], d["nv"], d["naux"]
        self.no, self.nv, self.naux = no, nv, P
        self.eps = d["eps"]
        if method == "mp2":
            self.m = progs.mp2_method(no, nv, P)
            self.base = progs.mp2_base(d)
            self.bidx = {"Bov": 0}
            self.ref = d["e_mp2"]
        elif method == "mp3":
            self.m = progs.mp3_method(no, nv, P)
            self.base = progs.so_base(d)
            self.bidx = {"Boo": 0, "Bov": 1, "Bvv": 2}
            self.ref = d["e_mp2"] + d["e_mp3"]
        else:
            quad = method == "ccd"
            self.res, self.en = progs.cc_methods(no, nv, P, quad)
            self.base = progs.so_base(d)
            self.bidx = {"Boo": 0, "Bov": 1, "Bvv": 2}
            self.imp = progs.Implicit(self.res, self.en)
            self.ref = d["e_ccd"] if quad else None
            self._t = None

    @property
    def names(self):
        return list(self.bidx)

    def energy(self, base=None):
        base = self.base if base is None else base
        if self.method in ("mp2", "mp3"):
            return self.m.energy(base)
        t = progs.solve_cc(self.res, base)
        return float(
            np.asarray(self.en.prog(t, *base, *self.en.zeros())).reshape(-1)[0]
        )

    def adjoints(self):
        """E and {block: dE/dB} (total derivative)."""
        if self.method in ("mp2", "mp3"):
            e, gs, gb = self.m.adjoints(self.base)
            return e, {n: gb[i] for n, i in self.bidx.items()}
        t = progs.solve_cc(self.res, self.base)
        val, gtot, _, _ = self.imp.gradient(t, self.base)
        return val, {n: gtot[i] for n, i in self.bidx.items()}

    def project(self, Q):
        """base with every B block replaced by Q Q^T B (aux-space truncation)."""
        b = list(self.base)
        for n, i in self.bidx.items():
            b[i] = np.einsum("PQ,Qxy->Pxy", Q @ Q.T, b[i])
        return b
