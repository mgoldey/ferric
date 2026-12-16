"""Initial guesses for a long all-anti alkane from a converged short template.

The chain is periodic under a translation of two carbons (a = 2 x 1.245964 A
along x). Every atom-pair block (A, B) of the target's density (or Fock)
matrix is copied from the template pair that is the SAME pair up to a lattice
translation, chosen so the pair sits as far from the template's ends as it
does from the target's ends (ends map to ends, the interior to the template's
middle). A pair longer than the template allows stays zero.

Same element, same basis, same AO order within an atom and a pure translation:
the AO blocks copy unchanged.

Making a valid density from the stitched blocks (no Fock build):
  natural : occupy the nocc largest eigenvectors of S D~ S (in S metric)
  fock    : aufbau of the stitched converged Fock matrix
"""

from __future__ import annotations

import numpy as np

ANG = 1.8897261246257702  # bohr per angstrom (ferric's coords are in bohr? see _xyz)


def _xyz(mol) -> tuple[list[str], np.ndarray]:
    sym = list(mol.symbols() if callable(mol.symbols) else mol.symbols)
    xyz = np.asarray(mol.coords() if callable(mol.coords) else mol.coords, dtype=float)
    return sym, xyz


def _ao_slices(ints) -> list[np.ndarray]:
    atoms = np.asarray(ints.ao_atoms())
    return [np.flatnonzero(atoms == a) for a in range(atoms.max() + 1)]


def atom_map(src_mol, dst_mol):
    """For each dst atom pair: the src pair at the 'same' place, or None.

    Returns a function pair(i, j) -> (i', j') | None, plus the lattice step."""
    ssym, sx = _xyz(src_mol)
    dsym, dx = _xyz(dst_mol)
    c_s = np.array([p for p, e in zip(sx, ssym) if e == "C"])
    c_d = np.array([p for p, e in zip(dx, dsym) if e == "C"])
    step = c_s[2] - c_s[0]  # two-carbon lattice vector
    a = np.linalg.norm(step)
    u = step / a
    x0 = c_s[0] @ u
    len_s = (c_s[-1] - c_s[0]) @ u
    len_d = (c_d[-1] - c_d[0]) @ u
    nshift_max = int(round((len_d - len_s) / a))
    assert abs(nshift_max * a - (len_d - len_s)) < 1e-3, "length difference must be lattice"
    index = {}
    for k, (e, p) in enumerate(zip(ssym, sx)):
        index[(e, *np.round(p, 2))] = k

    def find(e, p):
        return index.get((e, *np.round(p, 2)))

    cache = {}

    def pair(i, j):
        key = (i, j)
        if key in cache:
            return cache[key]
        mid = 0.5 * (dx[i] + dx[j]) @ u - x0
        # target distance from its nearer end, mapped into the template
        if mid <= len_s / 2:
            n = 0
        elif len_d - mid <= len_s / 2:
            n = nshift_max
        else:
            n = int(round((mid - len_s / 2) / a))
            n = min(max(n, 0), nshift_max)
        res = None
        for dn in (0, -1, 1, -2, 2):  # nearest lattice shift that contains both atoms
            m = n + dn
            if not 0 <= m <= nshift_max:
                continue
            si, sj = find(dsym[i], dx[i] - m * step), find(dsym[j], dx[j] - m * step)
            if si is not None and sj is not None:
                res = (si, sj)
                break
        cache[key] = res
        return res

    return pair, len(dsym)


def stitch(src_ints, src_mat, dst_ints, src_mol, dst_mol) -> tuple[np.ndarray, float]:
    """Stitched dst matrix and the fraction of atom-pair blocks filled."""
    pair, nat = atom_map(src_mol, dst_mol)
    ss, ds = _ao_slices(src_ints), _ao_slices(dst_ints)
    out = np.zeros((dst_ints.nao, dst_ints.nao))
    filled = 0
    for i in range(nat):
        for j in range(nat):
            p = pair(i, j)
            if p is None:
                continue
            filled += 1
            out[np.ix_(ds[i], ds[j])] = src_mat[np.ix_(ss[p[0]], ss[p[1]])]
    out = 0.5 * (out + out.T)
    return out, filled / nat**2


def natural_density(sys, d_tilde: np.ndarray) -> np.ndarray:
    """Closest idempotent density: the nocc largest natural orbitals of D~."""
    m = sys.x.T @ sys.s @ d_tilde @ sys.s @ sys.x
    w, u = np.linalg.eigh(m)
    c = (sys.x @ u)[:, ::-1][:, : sys.nocc]
    return 2.0 * c @ c.T


def mcweeny(sys, d_tilde: np.ndarray, steps: int = 30) -> np.ndarray:
    """Alternative: McWeeny purification of P = D~/2 in the S metric (trace may drift)."""
    p = 0.5 * d_tilde
    s = sys.s
    for _ in range(steps):
        ps = p @ s
        p = 3 * ps @ p - 2 * ps @ ps @ p
    return 2.0 * p
