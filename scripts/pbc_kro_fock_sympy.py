#!/usr/bin/env python3
"""Proof of ferric-pbc's restricted open-shell effective Fock matrix on a
k-point mesh: its blocks, its fixed point, and its energy-weighted density.

Book section: book/src/24-periodic/06-kpoint-scf.md (#kpoint-scf-rohf). Code:
crates/ferric-pbc/src/kroks.rs (roothaan_fock_k, roothaan_occupations,
run_kroks, finish) and kuxcgrad.rs (ro_orbital_gradient_k, W_RO).

Claims (each prints "(claim X)" and exits nonzero on a mismatch):

  kro-blocks        Symbolic. In the MO basis of one k, with Hermitian complex
        F_alpha and F_beta, the coded sum has F_c on the diagonal and in the
        closed-virtual block, F_beta in closed-open and F_alpha in
        open-virtual; the commutator with D_alpha + D_beta is g - g^H.

  kro-gradient      With a different number of closed and open levels at each k,
        the energy per cell changes under C(k) -> C(k) exp(kappa(k)) by
        (2/N_k) sum_k Re sum_{pq} conj(kappa_pq) g_pq over the three nonredundant
        blocks. A rotation that mixes two k points has no first-order change.

  kro-supercell     The effective Fock matrix of the Gamma supercell, built by the
        real molecular formula from the supercell's densities and overlap, is
        block diagonal in k with blocks F_eff(k).

  kro-fixed-point   The coded iteration (F_eff per k, global occupation of
        N_beta N_k closed and the next (N_alpha - N_beta) N_k open levels by F_eff
        energy) converges to a state with g = 0 whose energy is not lowered by
        any small rotation, mixed k included. Ordering the open levels by
        alpha energy instead (OpenOrbitalRule::AlphaEnergy) gives the same state
        here.

  kro-overlap       At that state the energy's response to a change of the
        overlap matrices, orbitals kept orthonormal, is
        -(1/N_k) sum_k Re tr[W_RO(k) dS(k)], and off the fixed point
        W_RO - sum_s D_s F_s D_s is half the closed-open beta gradient.

  kro-madelung      Adding -v S D_s S to F_s shifts the blocks' diagonals by -v
        (closed), -v/2 (open), 0 (virtual), adds no off-diagonal block, and moves
        the alpha energies of the open levels by -v.

The model: a cyclic four-cell crystal with four functions per cell, a random
translation-invariant positive overlap, one-electron matrix and factorized
two-electron tensor. The algebra under test does not depend on where the
integrals come from.

Planted mistakes in the runner (test_derivation_scripts.py): F_beta replaced
by F_alpha in the closed-open block, one diagonal block counted twice, the
unrestricted energy-weighted density in place of W_RO, the closed levels
occupied k by k.
"""

import sys

import numpy as np
import sympy as sp

FAILURES = []


def check(claim, ok, detail=""):
    tag = "ok" if ok else "FAIL"
    line = f"[{tag}] (claim {claim}){(': ' + detail) if detail else ''}"
    print(line, flush=True)
    if not ok:
        FAILURES.append(claim)


def roothaan(fa, fb, da, db, s, one, half):
    """kroks.rs::roothaan_fock_k, for numpy or sympy matrices."""

    def h(m):
        return m.conj().T if isinstance(m, np.ndarray) else m.H

    fc = (fa + fb) * half
    pc = db @ s
    po = (da - db) @ s
    pv = one - da @ s
    f = (h(pc) @ fc @ pc + h(po) @ fc @ po + h(pv) @ fc @ pv) * half
    f = f + h(po) @ fb @ pc
    f = f + h(po) @ fa @ pv
    f = f + h(pv) @ fc @ pc
    return f + h(f)


# ----------------------------------------------------------------------------
# kro-blocks: symbolic, one orbital per class
# ----------------------------------------------------------------------------


def hermitian(name):
    m = sp.zeros(3, 3)
    for i in range(3):
        m[i, i] = sp.Symbol(f"{name}{i}{i}", real=True)
        for j in range(i):
            x, y = sp.symbols(f"{name}{i}{j}_re {name}{i}{j}_im", real=True)
            m[i, j] = x + sp.I * y
            m[j, i] = x - sp.I * y
    return m


def claim_blocks():
    fa, fb = hermitian("a"), hermitian("b")
    da, db = sp.diag(1, 1, 0), sp.diag(1, 0, 0)
    one = sp.eye(3)
    r = roothaan(fa, fb, da, db, one, one, sp.Rational(1, 2))
    fc = (fa + fb) / 2
    want = sp.Matrix(
        [
            [fc[0, 0], fb[0, 1], fc[0, 2]],
            [fb[1, 0], fc[1, 1], fa[1, 2]],
            [fc[2, 0], fa[2, 1], fc[2, 2]],
        ]
    )
    ok = sp.expand(r - want) == sp.zeros(3, 3)
    g = sp.zeros(3, 3)
    g[2, 0] = fa[2, 0] + fb[2, 0]
    g[2, 1] = fa[2, 1]
    g[1, 0] = fb[1, 0]
    comm = r @ (da + db)
    comm = comm - comm.H
    ok &= sp.expand(comm - (g - g.H)) == sp.zeros(3, 3)
    check("kro-blocks", bool(ok), "block table and commutator, complex Hermitian F")


# ----------------------------------------------------------------------------
# The model crystal
# ----------------------------------------------------------------------------

NK, N = 4, 4
NA, NB = 2, 1
RNG = np.random.default_rng(3)
# U[k] is the (NK N, N) block of the unitary Bloch transform.
BLOCH = [
    np.kron(np.exp(2j * np.pi * k * np.arange(NK) / NK)[:, None], np.eye(N))
    / np.sqrt(NK)
    for k in range(NK)
]


def cyclic(onsite, hop):
    """Real symmetric translation-invariant matrix from two blocks."""
    out = np.zeros((NK * N, NK * N))
    for i in range(NK):
        j = (i + 1) % NK
        out[i * N : (i + 1) * N, i * N : (i + 1) * N] = onsite
        out[i * N : (i + 1) * N, j * N : (j + 1) * N] = hop
        out[j * N : (j + 1) * N, i * N : (i + 1) * N] = hop.T
    return out


def sym(m):
    return (m + m.T) / 2


def translate(m, t):
    p = np.kron(np.roll(np.eye(NK), t, axis=0), np.eye(N))
    return p @ m @ p.T


S = cyclic(
    np.eye(N) + 0.1 * sym(RNG.standard_normal((N, N))),
    0.06 * RNG.standard_normal((N, N)),
)
# Two bands that cross: the lowest N_beta N_k levels are not one per k.
HCORE = cyclic(
    np.diag([-3.0, -2.0, 1.2, 2.0]) + 0.1 * sym(RNG.standard_normal((N, N))),
    np.diag([-0.3, -0.7, 0.1, 0.2]) + 0.05 * RNG.standard_normal((N, N)),
)
FACTORS = [
    translate(b, t)
    for b in (0.07 * sym(RNG.standard_normal((NK * N, NK * N))) for _ in range(4))
    for t in range(NK)
]


def to_k(m):
    return [u.conj().T @ m @ u for u in BLOCH]


def to_sc(mk):
    return sum(u @ m @ u.conj().T for u, m in zip(BLOCH, mk))


def focks(da, db):
    """F_s of the whole crystal: h + J[D_a + D_b] - K[D_s]."""
    j = sum(b * np.trace(b @ (da + db)).real for b in FACTORS)
    return [HCORE + j - sum(b @ d @ b for b in FACTORS) for d in (da, db)]


def energy_cell(da, db):
    fa, fb = focks(da, db)
    e = np.trace((HCORE + fa) @ da) + np.trace((HCORE + fb) @ db)
    return 0.5 * e.real / NK


SK = to_k(S)


def densities(cs, occ):
    """Per-k D_alpha, D_beta from orbitals and labels 2, 1, 0."""
    out = []
    for level in (0.5, 1.5):
        out.append(
            [c[:, o > level] @ c[:, o > level].conj().T for c, o in zip(cs, occ)]
        )
    return out


def random_orbitals():
    """S(k)-orthonormal orbitals, unrelated at each k."""
    cs = []
    for s in SK:
        m = RNG.standard_normal((N, N)) + 1j * RNG.standard_normal((N, N))
        q = np.linalg.qr(m)[0]
        w, v = np.linalg.eigh(s)
        cs.append(v / np.sqrt(w) @ q)
    return cs


def gradient(fak, fbk, c, o):
    """The three blocks g_vc, g_vo, g_oc in the MO basis of one k."""
    fa, fb = (c.conj().T @ f @ c for f in (fak, fbk))
    v, op, cl = o < 0.5, (o > 0.5) & (o < 1.5), o > 1.5
    g = np.zeros((N, N), complex)
    g += np.outer(v, cl) * (fa + fb)
    g += np.outer(v, op) * fa
    g += np.outer(op, cl) * fb
    return g


def expm(k):
    """exp of an anti-Hermitian matrix."""
    w, v = np.linalg.eigh(1j * k)
    return v @ np.diag(np.exp(-1j * w)) @ v.conj().T


def slope(f, h=2e-3):
    """Six-point central difference."""
    c = {1: 3 / 4, 2: -3 / 20, 3: 1 / 60}
    return sum(w * (f(n * h) - f(-n * h)) for n, w in c.items()) / h


def crystal_energy(orb, occ):
    """Energy per cell of one determinant of crystal orbitals (columns)."""
    a, b = orb[:, occ > 0.5], orb[:, occ > 1.5]
    return energy_cell(a @ a.conj().T, b @ b.conj().T)


def anti_hermitian(n):
    m = RNG.standard_normal((n, n)) + 1j * RNG.standard_normal((n, n))
    m = m - m.conj().T
    return m / np.linalg.norm(m, 2)


# Unequal occupations: closed 2, 1, 0, 1 and open 0, 1, 2, 1 levels.
UNEQUAL = [
    np.array([2.0, 2.0, 0.0, 0.0]),
    np.array([2.0, 1.0, 0.0, 0.0]),
    np.array([1.0, 1.0, 0.0, 0.0]),
    np.array([2.0, 1.0, 0.0, 0.0]),
]


def claim_gradient():
    cs = random_orbitals()
    da, db = densities(cs, UNEQUAL)
    fa, fb = (to_k(f) for f in focks(to_sc(da), to_sc(db)))
    worst, size, worst_mix = 0.0, 0.0, 0.0
    orb = np.hstack([u @ c for u, c in zip(BLOCH, cs)])
    occ = np.concatenate(UNEQUAL)
    for k in range(NK):
        g = gradient(fa[k], fb[k], cs[k], UNEQUAL[k])
        # the commutator the DIIS error uses, in the MO basis
        feff = roothaan(fa[k], fb[k], da[k], db[k], SK[k], np.eye(N), 0.5)
        fds = feff @ (da[k] + db[k]) @ SK[k]
        comm = cs[k].conj().T @ (fds - fds.conj().T) @ cs[k]
        worst = max(worst, abs(comm - (g - g.conj().T)).max())
        kap = anti_hermitian(N)

        def e_of(t, k=k, kap=kap):
            rot = list(cs)
            rot[k] = cs[k] @ expm(t * kap)
            return energy_cell(*(to_sc(d) for d in densities(rot, UNEQUAL)))

        exact = slope(e_of)
        coded = 2 / NK * np.sum(kap.conj() * g).real
        worst, size = max(worst, abs(exact - coded)), max(size, abs(exact))
    for _ in range(3):
        kap = anti_hermitian(NK * N)
        for k in range(NK):
            kap[k * N : (k + 1) * N, k * N : (k + 1) * N] = 0
        d = slope(lambda t, kap=kap: crystal_energy(orb @ expm(t * kap), occ))
        worst_mix = max(worst_mix, abs(d))
    check(
        "kro-gradient",
        worst < 1e-10 and worst_mix < 1e-10 and size > 0.05,
        f"max |coded - difference| = {worst:.1e} (largest {size:.2f}); "
        f"k-mixing slopes {worst_mix:.1e}",
    )


def claim_supercell():
    cs = random_orbitals()
    # time reversal: C(-k) = C(k)^* and equal occupations, so D is real
    for k in (0, 2):
        w, v = np.linalg.eigh(SK[k].real)
        cs[k] = v / np.sqrt(w) + 0j
    cs[3] = cs[1].conj()
    occ = UNEQUAL
    da, db = densities(cs, occ)
    dsc = [to_sc(d) for d in (da, db)]
    imag = max(abs(d.imag).max() for d in dsc)
    dsc = [d.real for d in dsc]
    fsc = focks(*dsc)
    big = roothaan(*fsc, *dsc, S, np.eye(NK * N), 0.5)
    fa, fb = (to_k(f) for f in fsc)
    small = [
        roothaan(fa[k], fb[k], da[k], db[k], SK[k], np.eye(N), 0.5) for k in range(NK)
    ]
    worst = abs(big - to_sc(small)).max()
    check(
        "kro-supercell",
        worst < 1e-12 and imag < 1e-13,
        f"max |F_eff(supercell) - Bloch sum of F_eff(k)| = {worst:.1e}",
    )


# ----------------------------------------------------------------------------
# The iteration
# ----------------------------------------------------------------------------


def occupy(eps, ea, alpha_rule):
    """kroks.rs::roothaan_occupations, global over the mesh."""
    occ = [np.zeros(N) for _ in range(NK)]
    levels = sorted((e, k, i) for k in range(NK) for i, e in enumerate(eps[k]))
    for _, k, i in levels[: NB * NK]:
        occ[k][i] = 2
    rest = levels[NB * NK :]
    if alpha_rule:
        rest = sorted((ea[k][i], k, i) for _, k, i in rest)
    for _, k, i in rest[: (NA - NB) * NK]:
        occ[k][i] = 1
    return occ


def scf(alpha_rule=False):
    x = []
    for s in SK:
        w, v = np.linalg.eigh(s)
        x.append(v / np.sqrt(w) @ v.conj().T)
    cs = random_orbitals()
    occ = [np.array([2.0, 1.0, 0.0, 0.0])] * NK
    hk = to_k(HCORE)
    for k in range(NK):
        cs[k] = x[k] @ np.linalg.eigh(x[k] @ hk[k] @ x[k])[1]
    da, db = densities(cs, occ)
    for _ in range(4000):
        fa, fb = (to_k(f) for f in focks(to_sc(da), to_sc(db)))
        eps, ea = [], []
        for k in range(NK):
            f = roothaan(fa[k], fb[k], da[k], db[k], SK[k], np.eye(N), 0.5)
            # raise the virtual levels: same fixed point, steadier iteration
            f = f + 0.5 * (SK[k] - SK[k] @ da[k] @ SK[k])
            w, v = np.linalg.eigh(x[k].conj().T @ f @ x[k])
            cs[k] = x[k] @ v
            eps.append(w)
            ea.append(np.diag(cs[k].conj().T @ fa[k] @ cs[k]).real)
        occ = occupy(eps, ea, alpha_rule)
        new = densities(cs, occ)
        step = max(abs(p - q).max() for p, q in zip(new[0] + new[1], da + db))
        da, db = new
        if step < 1e-13:
            break
    fa, fb = (to_k(f) for f in focks(to_sc(da), to_sc(db)))
    return cs, occ, da, db, fa, fb


def claim_fixed_point(state):
    cs, occ, da, db, fa, fb = state
    g = max(abs(gradient(fa[k], fb[k], cs[k], occ[k])).max() for k in range(NK))
    e0 = energy_cell(to_sc(da), to_sc(db))
    orb = np.hstack([u @ c for u, c in zip(BLOCH, cs)])
    labels = np.concatenate(occ)
    drop = min(
        crystal_energy(orb @ expm(0.1 * anti_hermitian(NK * N)), labels) - e0
        for _ in range(40)
    )
    alt = scf(alpha_rule=True)
    same = max(abs(p - q).max() for p, q in zip(alt[2] + alt[3], da + db))
    counts = [f"{int((o > 1.5).sum())}+{int((o == 1).sum())}" for o in occ]
    check(
        "kro-fixed-point",
        g < 1e-11 and drop > 1e-6 and same < 1e-10 and len(set(counts)) > 1,
        f"|g| = {g:.1e}; closed+open per k {', '.join(counts)}; "
        f"smallest rise of 40 rotations {drop:.1e}; alpha rule differs by {same:.1e}",
    )


def weighted(da, db, fa, fb):
    """W_RO = sym(D_a F_a D_a + D_a F_b D_b)."""
    w = da @ fa @ da + da @ fb @ db
    return (w + w.conj().T) / 2


def claim_overlap(state):
    cs, occ, da, db, fa, fb = state
    worst, size = 0.0, 0.0
    for _ in range(4):
        ds = [1j * anti_hermitian(N) for _ in range(NK)]

        def e_of(t, ds=ds):
            new = []
            for k in range(NK):
                m = cs[k].conj().T @ (SK[k] + t * ds[k]) @ cs[k]
                w, v = np.linalg.eigh(m)
                new.append(cs[k] @ (v / np.sqrt(w)) @ v.conj().T)
            return energy_cell(*(to_sc(d) for d in densities(new, occ)))

        exact = slope(e_of)
        coded = -sum(
            np.trace(weighted(da[k], db[k], fa[k], fb[k]) @ ds[k]).real
            for k in range(NK)
        )
        worst = max(worst, abs(exact - coded / NK))
        size = max(size, abs(exact))
    # off the fixed point
    rc = random_orbitals()
    ra, rb = densities(rc, UNEQUAL)
    ga, gb = (to_k(f) for f in focks(to_sc(ra), to_sc(rb)))
    ident = 0.0
    for k in range(NK):
        o = UNEQUAL[k]
        co, cc = rc[k][:, o == 1], rc[k][:, o == 2]
        diff = weighted(ra[k], rb[k], ga[k], gb[k])
        diff = diff - ra[k] @ ga[k] @ ra[k] - rb[k] @ gb[k] @ rb[k]
        want = co @ (co.conj().T @ gb[k] @ cc) @ cc.conj().T / 2
        ident = max(ident, abs(diff - want - want.conj().T).max())
    check(
        "kro-overlap",
        worst < 1e-10 and size > 0.05 and ident < 1e-12,
        f"max |coded - difference| = {worst:.1e} (largest {size:.2f}); "
        f"identity off the fixed point {ident:.1e}",
    )


def claim_madelung():
    cs = random_orbitals()
    da, db = densities(cs, UNEQUAL)
    fa, fb = (to_k(f) for f in focks(to_sc(da), to_sc(db)))
    v = 0.37
    worst = 0.0
    for k in range(NK):
        s, one = SK[k], np.eye(N)
        ga, gb = fa[k] - v * s @ da[k] @ s, fb[k] - v * s @ db[k] @ s
        before = roothaan(fa[k], fb[k], da[k], db[k], s, one, 0.5)
        after = roothaan(ga, gb, da[k], db[k], s, one, 0.5)
        shift = cs[k].conj().T @ (after - before) @ cs[k]
        worst = max(worst, abs(shift + v / 2 * np.diag(UNEQUAL[k])).max())
        alpha = cs[k].conj().T @ (ga - fa[k]) @ cs[k]
        worst = max(worst, abs(alpha + v * np.diag(UNEQUAL[k] > 0.5)).max())
    check("kro-madelung", worst < 1e-12, f"max deviation {worst:.1e}")


def main():
    claim_blocks()
    claim_gradient()
    claim_supercell()
    state = scf()
    claim_fixed_point(state)
    claim_overlap(state)
    claim_madelung()
    if FAILURES:
        print("FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
