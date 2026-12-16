"""Small-r moment (Taylor) expansion of long-range erf exchange with localized orbitals.

erf(w r)/r = (2w/sqrt(pi)) sum_n c_n r^{2n},   c_n = (-w^2)^n / (n! (2n+1)).

For one occupied LMO j, (mu j | erf | nu j) = (2w/sqrt pi) sum_n c_n
  int int (mu j)(1) (nu j)(2) |r1 - r2|^{2n},
and |r1-r2|^{2n} is a polynomial in (r1 - R_j), (r2 - R_j): so the order-N truncation is
  K_N[mu,nu] = 2 * (2w/sqrt pi) sum_j  A_j[:,mu]^T W_N A_j[:,nu],
  A_j[a, mu] = int chi_mu(r) phi_j(r) (r - R_j)^a,  |a| <= 2N,
with W_N the monomial coefficient matrix of sum_{n<=N} c_n |r1-r2|^{2n}.  K for the TOTAL
density D = 2 C C^T (ferric's jk convention), E = -1/4 tr(D K).

AO moments are computed analytically (Obara-Saika 1D overlaps with raised bra angular
momentum) about each AO's own atom and shifted to R_j by the binomial theorem.
"""

from __future__ import annotations

import itertools
import math
import time
from collections import defaultdict
from math import comb, factorial
from pathlib import Path

import numpy as np

import ferric
from lrgrid import build_shells, cart_list, occupied_from_density

ROOT = Path("/home/user/ferric")
CACHE = ROOT / "prototypes/pao_df/.lr_aux_cache"
OMEGA = 0.3


def monomials(dmax):
    out = []
    for d in range(dmax + 1):
        for a in range(d, -1, -1):
            for b in range(d - a, -1, -1):
                out.append((a, b, d - a - b))
    return out


# ---------------------------------------------------------------- kernel polynomial
def r12_power_poly(n):
    """|r1-r2|^{2n} as {(a1, a2): coef}, a1/a2 3-tuples of exponents on r1/r2."""
    poly = {((0, 0, 0), (0, 0, 0)): 1.0}
    for _ in range(n):
        new = defaultdict(float)
        for (a1, a2), c in poly.items():
            for ax in range(3):
                for d1, d2, f in ((2, 0, 1.0), (1, 1, -2.0), (0, 2, 1.0)):
                    b1 = list(a1)
                    b2 = list(a2)
                    b1[ax] += d1
                    b2[ax] += d2
                    new[(tuple(b1), tuple(b2))] += c * f
        poly = new
    return poly


def kernel_W(N, omega, mons):
    idx = {m: i for i, m in enumerate(mons)}
    W = np.zeros((len(mons), len(mons)))
    for n in range(N + 1):
        cn = (-(omega**2)) ** n / (factorial(n) * (2 * n + 1))
        for (a1, a2), c in r12_power_poly(n).items():
            W[idx[a1], idx[a2]] += cn * c
    return W


def kernel_W_orders(N, omega, mons):
    """List of per-order matrices W^(n) (already times c_n), n = 0..N."""
    idx = {m: i for i, m in enumerate(mons)}
    out = []
    for n in range(N + 1):
        cn = (-(omega**2)) ** n / (factorial(n) * (2 * n + 1))
        W = np.zeros((len(mons), len(mons)))
        for (a1, a2), c in r12_power_poly(n).items():
            W[idx[a1], idx[a2]] += cn * c
        out.append(W)
    return out


# ---------------------------------------------------------------- AO moment integrals
def os_overlap_1d(I, J, a, b, A, B):
    """S[i, j] (npp, I+1, J+1): int (x-A)^i (x-B)^j exp(-a(x-A)^2 - b(x-B)^2) dx."""
    p = a + b
    mu = a * b / p
    P = (a * A + b * B) / p
    XPA, XPB = P - A, P - B
    S = np.zeros((len(a), I + 1, J + 1))
    S[:, 0, 0] = np.sqrt(np.pi / p) * np.exp(-mu * (A - B) ** 2)
    h = 1 / (2 * p)
    for i in range(I):
        S[:, i + 1, 0] = XPA * S[:, i, 0] + h * i * (S[:, i - 1, 0] if i > 0 else 0)
    for j in range(J):
        for i in range(I + 1):
            v = XPB * S[:, i, j]
            if j > 0:
                v = v + h * j * S[:, i, j - 1]
            if i > 0:
                v = v + h * i * S[:, i - 1, j]
            S[:, i, j + 1] = v
    return S


class Moments:
    """Bra-atom-centred AO moment integrals, contracted with orbitals."""

    def __init__(self, mol, bs, dmax, screen=1e-16):
        self.shells = build_shells(mol, bs)
        self.dmax = dmax
        self.mons = monomials(dmax)
        self.nao = sum(s.nf for s in self.shells)
        # cartesian bookkeeping and cart->AO transform T (ncart, nao)
        coff = []
        nc = 0
        for s in self.shells:
            coff.append(nc)
            nc += len(cart_list(s.l))
        self.ncart = nc
        T = np.zeros((nc, self.nao))
        for s, c0 in zip(self.shells, coff):
            T[c0 : c0 + s.S.shape[0], s.off : s.off + s.nf] = s.S
        self.T = T
        self.coff = coff
        self.ao_center = np.zeros((self.nao, 3))
        for s in self.shells:
            self.ao_center[s.off : s.off + s.nf] = s.center
        # primitive pairs grouped by (la, lb)
        groups = defaultdict(lambda: defaultdict(list))
        for si, sa in enumerate(self.shells):
            for ti, sb in enumerate(self.shells):
                ea, eb = np.meshgrid(sa.exps, sb.exps, indexing="ij")
                ca, cb = np.meshgrid(sa.coefs, sb.coefs, indexing="ij")
                p = ea + eb
                r2 = float(((sa.center - sb.center) ** 2).sum())
                pref = np.exp(-ea * eb / p * r2) * np.abs(ca * cb) * (np.pi / p) ** 1.5
                keep = pref > screen
                if not keep.any():
                    continue
                g = groups[(sa.l, sb.l)]
                k = int(keep.sum())
                g["a"].append(ea[keep])
                g["b"].append(eb[keep])
                g["c"].append((ca * cb)[keep])
                g["A"].append(np.repeat(sa.center[None], k, 0))
                g["B"].append(np.repeat(sb.center[None], k, 0))
                g["sp"].append(np.full(k, len(g["pairs"])))
                g["pairs"].append((coff[si], coff[ti]))
        self.groups = {}
        for key, g in groups.items():
            self.groups[key] = {
                k: (np.concatenate(v) if k != "pairs" else np.array(v)) for k, v in g.items()
            }

    def contract(self, C):
        """G[b] = N^b @ C, shape (nmono, nao, ncol): N^b_{mu lam} = <mu|(r-A_mu)^b|lam>."""
        TC = self.T @ C
        G = np.zeros((len(self.mons), self.ncart, C.shape[1]))
        D = self.dmax
        for (la, lb), g in self.groups.items():
            S1 = [
                os_overlap_1d(la + D, lb, g["a"], g["b"], g["A"][:, x], g["B"][:, x])
                for x in range(3)
            ]
            ca_l = cart_list(la)
            cb_l = cart_list(lb)
            nsp = len(g["pairs"])
            rows = g["pairs"][:, 0][:, None] + np.arange(len(ca_l))[None]  # (nsp, nca)
            cols = g["pairs"][:, 1][:, None] + np.arange(len(cb_l))[None]
            ia = np.array(ca_l)
            ib = np.array(cb_l)
            for m, (bx, by, bz) in enumerate(self.mons):
                blk = (
                    S1[0][:, ia[:, 0][:, None] + bx, ib[:, 0][None]]
                    * S1[1][:, ia[:, 1][:, None] + by, ib[:, 1][None]]
                    * S1[2][:, ia[:, 2][:, None] + bz, ib[:, 2][None]]
                ) * g["c"][:, None, None]
                sb = np.zeros((nsp, len(ca_l), len(cb_l)))
                np.add.at(sb, g["sp"], blk)
                # G_cart[m, rows, :] += sb @ TC[cols, :]
                contrib = np.einsum("sab,sbk->sak", sb, TC[cols])
                np.add.at(G[m], rows, contrib)
        return np.einsum("cf,mck->mfk", self.T, G)

    def shifted(self, G, j, R, mons_out):
        """A[a, mu] = int chi_mu phi_j (r - R)^a for a in mons_out, from G[:, :, j]."""
        d = self.ao_center - R[None]  # (nao, 3), A_mu - R
        idx = {m: i for i, m in enumerate(self.mons)}
        dmax = max(sum(a) for a in mons_out)
        pw = np.ones((dmax + 1, self.nao, 3))
        for k in range(1, dmax + 1):
            pw[k] = pw[k - 1] * d
        out = np.zeros((len(mons_out), self.nao))
        g = G[:, :, j]
        for ia, a in enumerate(mons_out):
            acc = np.zeros(self.nao)
            for b in itertools.product(*(range(ai + 1) for ai in a)):
                coef = comb(a[0], b[0]) * comb(a[1], b[1]) * comb(a[2], b[2])
                f = pw[a[0] - b[0], :, 0] * pw[a[1] - b[1], :, 1] * pw[a[2] - b[2], :, 2]
                acc += coef * f * g[idx[b]]
            out[ia] = acc
        return out


# ---------------------------------------------------------------- system setup
def load(n, loc="boys"):
    mol = ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/alkane_{n}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    ints = ferric.AoIntegrals(mol, bs)
    D = np.load(CACHE / f"D_C{n}.npy")
    S = ints.overlap()
    nocc = ints.nelec // 2
    C, occ = occupied_from_density(D, S, nocc)
    assert abs(occ.min() - 1) < 1e-6, occ.min()
    if loc == "boys":
        r = ferric.boys_localize(mol, bs, C)
        C = np.asarray(r.c_loc())
        R = np.asarray(r.centers())
    else:
        R = None
    return mol, bs, ints, D, C, R


def timed(f, *a, **k):
    t = time.perf_counter()
    r = f(*a, **k)
    return r, time.perf_counter() - t


def spread(ints, C, R):
    """sqrt(<r^2> - <r>^2) per LMO, from the dipole and the moment code (set later)."""
    return None


if __name__ == "__main__":
    print(len(monomials(8)), math.pi)
