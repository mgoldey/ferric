"""The constrained family: parametrisation, amplitude-dependent (functional) weights, evaluation.

Two-electron-exactness constraints (derived numerically in nullspace.py, rank 2):
    w_ladder = 2 w_occ - 1          w_vir = (w_ringdirect + w_ringexch) / 2
Free coordinates: beta = (w_occ, w_rd, w_rx).  CCSD = (1,1,1), DCSD = (1/2,1,0).
Functional weights replace each free direction's scalar by an orbital-invariant operator
(see make_extra) built from the occupied/virtual amplitude-density matrices.
"""

import numpy as np
import lcc, dataset
from lcc import NC

# direction in the 5-class weight space of each free coordinate (w_occ, w_rd, w_rx)
DIRS = np.array(
    [
        [2.0, 1.0, 0.0, 0.0, 0.0],  # w_occ  -> ladder, occ-dress
        [0.0, 0.0, 0.5, 1.0, 0.0],  # w_rd   -> vir-dress, ring-direct
        [0.0, 0.0, 0.5, 0.0, 1.0],
    ]
)  # w_rx   -> vir-dress, ring-exch
W_BASE = np.array(
    [-1.0, 0.0, 0.0, 0.0, 0.0]
)  # particular solution at beta = 0 (w_occ=0 -> ladder -1)


def weights(beta):
    """5 class weights from the 3 free coordinates beta = (w_occ, w_rd, w_rx)."""
    return W_BASE + np.asarray(beta) @ DIRS


BETA_CCSD = np.array([1.0, 1.0, 1.0])
BETA_DCSD = np.array([0.5, 1.0, 0.0])
assert np.allclose(weights(BETA_CCSD), lcc.W_CCSD) and np.allclose(
    weights(BETA_DCSD), lcc.W_DCSD
)


def _matfun(M, s0):
    s, U = np.linalg.eigh(0.5 * (M + M.T))
    s = np.clip(s, 0, None)
    return (U * (s / (s + s0))) @ U.T


def make_extra(gamma, s0, side="both"):
    """Functional weights: R2 += sum_k gamma_k * O[ Q_k ],  Q_k = sum_d DIRS[k,d] Q_d.
    O applies the matrix function phi(M)=M(M+s0)^-1 of the occupied amplitude density
    M_ij = 1/2 sum_kab t_ik^ab t_jk^ab (and/or the virtual analogue) to the pair index of the
    direction's contribution, symmetrised so antisymmetry is kept.  On a 2-electron system
    phi is a scalar, so this adds gamma_k*phi*Q_k = 0 at the exact amplitudes: exactness is kept."""
    gamma = np.asarray(gamma, float)
    if not np.any(gamma):
        return None

    def extra(Q, t2):
        out = 0.0
        phio = phiv = None
        if side in ("both", "occ"):
            M = 0.5 * np.einsum("ikab,jkab->ij", t2, t2, optimize=True)
            phio = _matfun(M, s0)
        if side in ("both", "vir"):
            N = 0.5 * np.einsum("ijac,ijbc->ab", t2, t2, optimize=True)
            phiv = _matfun(N, s0)
        for k in range(3):
            if gamma[k] == 0.0:
                continue
            X = sum(DIRS[k, d] * Q[d] for d in range(NC) if DIRS[k, d] != 0.0)
            parts = []
            if phio is not None:
                parts.append(
                    0.5
                    * (
                        np.einsum("ik,kjab->ijab", phio, X, optimize=True)
                        + np.einsum("jk,ikab->ijab", phio, X, optimize=True)
                    )
                )
            if phiv is not None:
                parts.append(
                    0.5
                    * (
                        np.einsum("ac,ijcb->ijab", phiv, X, optimize=True)
                        + np.einsum("bc,ijac->ijab", phiv, X, optimize=True)
                    )
                )
            out = out + gamma[k] * sum(parts) / len(parts)
        return out

    return extra


class Point:
    """One benchmark geometry: cached Hamiltonian, FCI, warm-start amplitudes."""

    def __init__(self, name, f, group):
        d = dataset.load(name, f, verbose=False)
        self.name, self.f, self.group = name, f, group
        self.fci = float(d["fci"])
        import systems
        from lcc import Ham, spin_orbital

        hso, dd, no = spin_orbital(d["h"], d["eri"], int(d["nocc"]))
        self.H = Ham(hso, dd, no)
        self.t0 = None
        self.cache = {}

    def run(
        self, beta, gamma=None, s0=0.1, side="both", tol=1e-8, maxit=120, warm=True
    ):
        w = weights(beta)
        extra = make_extra(gamma if gamma is not None else np.zeros(3), s0, side)
        out = lcc.solve(
            self.H, w, extra, t0=self.t0 if warm else None, tol=tol, maxit=maxit
        )
        if not out["converged"] and warm and self.t0 is not None:  # retry cold
            out = lcc.solve(self.H, w, extra, t0=None, tol=tol, maxit=maxit * 2)
        if out["converged"] and warm:
            self.t0 = (out["t1"], out["t2"])
        return out

    def ccsd_t(self):
        if "t" not in self.cache:
            o = self.run(BETA_CCSD, warm=False, tol=1e-9)
            et = lcc.e_triples(self.H, o["t1"], o["t2"]) if o["converged"] else np.nan
            self.cache["t"] = (o["e"] if o["converged"] else np.nan, et, o["converged"])
        return self.cache["t"]
