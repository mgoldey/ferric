#!/usr/bin/env python3
"""Proof of ferric-pbc's effective core potential in a crystal: the double image
sum, its Bloch matrices, its screen, its force and its strain derivative.

Book section: book/src/24-periodic/03-nuclear-attraction.md
(#nuclear-attraction-ecp). Code: crates/ferric-pbc/src/ecp.rs
(periodic_ecp_images, at_kpts, EcpPlan::kept, EcpWeights, ecp_image_part,
ecp_strain_image) and kgrad.rs / kstress.rs, which pass the weights.

Claims (each prints "(claim X)" and exits nonzero on a mismatch):

  ecp-kernel        The closed form used below for the local and the projected
        terms (radial power r^0) equals quadrature over the projector's
        spheres, for s and p functions; its channels sum to the local term.

  ecp-bloch         V_{-L} = V_L^T for the image blocks, V(k) = sum_L e^{ikL} V_L
        is Hermitian, V(-k) = V(k)^*, and the inverse transform over the mesh is
        the row of the explicit supercell's Gamma matrix.

  ecp-weight        (1/N_k) sum_k tr[D(k) V(k)] = sum_L sum W_L V_L with
        W_L[m, n] = Re (1/N_k) sum_k e^{ikL} D(k)[n, m], for complex Hermitian
        D(k), shifted meshes included.

  ecp-force         The coded triple sum (bra, ket image, centre image with
        -(bra + ket)) is the derivative of the energy per cell for every atom,
        with every image moving. The net force is zero.

  ecp-strain        The coded virial (home bra, ket image with L, centre image with
        M) is the strain derivative of the energy at fixed D(k) and fixed
        fractional k, for all nine components, and does not depend on the origin.

  ecp-screen        Symbolic: the exponent K is the minimum over r and the
        polynomial bound is the supremum. Numerical: the bound holds for random
        triples with s and p functions, radial powers r^{-2}, r^{-1}, r^0, local
        and projected. The product rule exp(-mu |A - B|^2) does not bound the
        antipodal triple.

Derivatives are complex steps: no step-size error. The sums are partial sums
over a set of images fixed at the reference geometry, as in the code, so the
identities hold to rounding and not to a truncation error.

Planted mistakes in the runner (test_derivation_scripts.py): the centre
derivative with the wrong sign, the ket virial without L, the weight with the
opposite phase, the projector sum without 2l + 1, the pair product in the
screen.
"""

import itertools
import sys

import numpy as np
import sympy as sp

FAILURES = []
RNG = np.random.default_rng(11)


def check(claim, ok, detail=""):
    tag = "ok" if ok else "FAIL"
    line = f"[{tag}] (claim {claim}){(': ' + detail) if detail else ''}"
    print(line, flush=True)
    if not ok:
        FAILURES.append(claim)


# ----------------------------------------------------------------------------
# One triple <a|U|b> in closed form
# ----------------------------------------------------------------------------
# With a = A - C, b = B - C, p = alpha + beta + zeta and t = 2 alpha beta |a||b|/p,
#   int r^2 e^{-zeta r^2} F_a F_b dr summed over m
#     = (pi/p)^{3/2} (2l+1) P_l(cos) i_l(t) e^{-alpha a^2 - beta b^2 + (alpha^2 a^2
#       + beta^2 b^2)/p}
# (Weber's second exponential integral and the addition theorem). i_l(t)/t^l is
# an entire function f_l of q = t^2 with df_l/dq = f_{l+1}/2, so the element is
# analytic in the centres, a shell on its own ECP centre included.


class Bessel(sp.Function):
    """f_l(q) = i_l(sqrt q)/sqrt(q)^l."""

    nargs = 2

    def fdiff(self, argindex=1):
        l, q = self.args
        return Bessel(l + 1, q) / 2


def bessel(l, q):
    """Power series of f_l: every term is positive for q >= 0."""
    l = int(l)
    term = np.ones_like(q) / np.prod(np.arange(1.0, 2 * l + 2, 2))
    out = term.copy()
    for k in range(1, 90):
        term = term * (q / 2) / (k * (2 * l + 2 * k + 1))
        out = out + term
    return out


def build_kernel():
    """Values and bra/ket gradients of (s, p) x (s, p), per channel."""
    a = sp.symbols("a0:3")
    b = sp.symbols("b0:3")
    al, be, ze = sp.symbols("alpha beta zeta")
    p = al + be + ze
    dot = sum(x * y for x, y in zip(a, b))
    a2, b2 = sum(x * x for x in a), sum(x * x for x in b)
    k = 2 * al * be / p
    env = sp.exp(-al * a2 - be * b2 + (al**2 * a2 + be**2 * b2) / p)
    env *= (sp.pi / p) ** sp.Rational(3, 2)
    legendre = {0: Bessel(0, k**2 * a2 * b2), 1: k * dot * Bessel(1, k**2 * a2 * b2)}
    channel = {l: (2 * l + 1) * f * env for l, f in legendre.items()}
    channel["local"] = sp.exp(k * dot) * env
    out = {}
    for name, ss in channel.items():
        vals = []
        for i, j in itertools.product(range(4), range(4)):
            e = ss
            if i:
                e = sp.diff(e, a[i - 1]) / (2 * al)
            if j:
                e = sp.diff(e, b[j - 1]) / (2 * be)
            vals.append(e)
        grads = [sp.diff(v, x) for v in vals for x in (*a, *b)]
        args = (*a, *b, al, be, ze)
        mods = [{"Bessel": bessel}, "numpy"]
        out[name] = (
            sp.lambdify(args, vals, mods, cse=True),
            sp.lambdify(args, vals + grads, mods, cse=True),
        )
    return out


KERNEL = build_kernel()


def element(name, a, b, al, be, ze):
    """(ntriple, 4, 4) values."""
    v = KERNEL[name][0](*a.T, *b.T, al, be, ze)
    return np.stack([np.broadcast_to(x, al.shape) for x in v], 1).reshape(-1, 4, 4)


def element_grad(name, a, b, al, be, ze):
    """(ntriple, 4, 4, 2, 3): derivative by the bra and the ket centre."""
    v = KERNEL[name][1](*a.T, *b.T, al, be, ze)[16:]
    v = np.stack([np.broadcast_to(x, al.shape) for x in v], 1)
    return v.reshape(-1, 4, 4, 2, 3)


# ----------------------------------------------------------------------------
# Quadrature on the spheres about the centre, independent of the closed form
# ----------------------------------------------------------------------------

_x, _w = np.polynomial.legendre.leggauss(26)
_phi = 2 * np.pi * np.arange(52) / 52
SPHERE = np.stack(
    [
        (np.sqrt(1 - _x**2)[:, None] * np.cos(_phi)).ravel(),
        (np.sqrt(1 - _x**2)[:, None] * np.sin(_phi)).ravel(),
        np.repeat(_x, 52),
    ],
    1,
)
WSPHERE = np.repeat(_w, 52) * 2 * np.pi / 52
_r, _wr = np.polynomial.legendre.leggauss(70)
RADII, WRADII = 4.0 * (_r + 1), 4.0 * _wr
HARMONICS = {
    0: np.full((1, len(SPHERE)), np.sqrt(1 / (4 * np.pi))),
    1: np.sqrt(3 / (4 * np.pi)) * SPHERE.T,
}


def shell_values(center, alpha):
    """s and p Gaussians (unnormalised) on (radius, direction)."""
    d = RADII[:, None, None] * SPHERE[None] - center
    g = np.exp(-alpha * (d**2).sum(-1))
    return np.stack([g, *(d[..., i] * g for i in range(3))])


def quadrature(name, a, b, al, be, ze, n=2):
    """<a|r^{n-2} e^{-zeta r^2} P|b>, 4 x 4."""
    fa, fb = shell_values(a, al), shell_values(b, be)
    rad = WRADII * RADII**n * np.exp(-ze * RADII**2)
    if name == "local":
        return np.einsum("irs,jrs,r,s->ij", fa, fb, rad, WSPHERE, optimize=True)
    y = HARMONICS[name]
    pa = np.einsum("irs,ms,s->irm", fa, y, WSPHERE, optimize=True)
    pb = np.einsum("irs,ms,s->irm", fb, y, WSPHERE, optimize=True)
    return np.einsum("irm,jrm,r->ij", pa, pb, rad, optimize=True)


def claim_kernel():
    worst = 0.0
    for trial in range(6):
        a, b = RNG.uniform(-1.4, 1.4, (2, 3))
        if trial == 0:
            a = np.zeros(3)  # a shell on its own ECP centre
        al, be, ze = RNG.uniform(0.4, 1.2, 3)
        one = [np.array([x]) for x in (al, be, ze)]
        for name in KERNEL:
            got = element(name, a[None], b[None], *one)[0]
            worst = max(worst, abs(got - quadrature(name, a, b, al, be, ze)).max())
    # all channels together are the local term: sum (2l+1) i_l P_l = e^{t cos}
    t, c = 1.7, 0.31
    s = sum(
        (2 * l + 1)
        * float(bessel(l, np.array([t * t]))[0])
        * t**l
        * float(sp.legendre(l, c))
        for l in range(30)
    )
    q = sp.Symbol("q", positive=True)
    t_ = sp.sqrt(q)
    f0 = sp.sinh(t_) / t_
    f1 = (t_ * sp.cosh(t_) - sp.sinh(t_)) / t_**3
    ok = sp.simplify(sp.diff(f0, q) - f1 / 2) == 0
    check(
        "ecp-kernel",
        ok and worst < 1e-11 and abs(s - np.exp(t * c)) < 1e-13,
        f"closed form - quadrature = {worst:.1e}; channel sum {abs(s - np.exp(t * c)):.0e}",
    )


# ----------------------------------------------------------------------------
# The model crystal: two atoms, both with an ECP, an sp shell on each
# ----------------------------------------------------------------------------

LATTICE = np.array([[4.2, 0.0, 0.0], [0.7, 4.0, 0.0], [-0.4, 0.6, 3.6]])
ATOMS = np.array([[0.1, -0.2, 0.3], [1.9, 1.7, 1.2]])
ALPHA = np.array([0.55, 0.8])
ECPS = [
    [("local", 0.7, 0.9), (0, 1.9, 1.1), (1, -1.3, 0.8)],
    [("local", -0.8, 1.2), (0, 0.9, 0.7)],
]
CAP = 5.2  # the code's ecp_radius_cap: a cut on |A - C - M| and |B + L - C - M|
NF = 4


def grid(n):
    return np.array(list(itertools.product(range(-n, n + 1), repeat=3)))


def kept(atoms, lattice, nl=(3, 3, 3), nm=(3, 3, 3)):
    """Integer image set of the reference geometry: (A, B, C, L, M) rows."""
    box = [
        np.array(list(itertools.product(*(range(-i, i + 1) for i in n))))
        for n in (nl, nm)
    ]
    n = len(atoms)
    rows = []
    for a, c in itertools.product(range(n), range(n)):
        d = atoms[a] - atoms[c] - box[1] @ lattice
        for m in box[1][(d**2).sum(1) < CAP**2]:
            for b in range(n):
                e = atoms[b] + box[0] @ lattice - atoms[c] - m @ lattice
                for l in box[0][(e**2).sum(1) < CAP**2]:
                    rows.append((a, b, c, *l, *m))
    rows = np.array(rows)
    # the box contains the whole cap sphere
    assert (abs(rows[:, 3:6]).max(0) < nl).all() or max(nl) == 1
    return rows


def triples(rows, atoms, lattice):
    """Positions of the three centres of every kept triple."""
    l, m = rows[:, 3:6] @ lattice, rows[:, 6:9] @ lattice
    return atoms[rows[:, 0]], atoms[rows[:, 1]] + l, atoms[rows[:, 2]] + m


def triple_terms(rows, ecps):
    """(row selection, channel, d, zeta) of every ECP term."""
    for c, terms in enumerate(ecps):
        sel = np.nonzero(rows[:, 2] == c)[0]
        for name, d, ze in terms:
            yield sel, name, d, ze


def image_values(rows, atoms, lattice, alpha=ALPHA, ecps=ECPS):
    """Every kept triple's 4 x 4 block."""
    ra, rb, rc = triples(rows, atoms, lattice)
    out = np.zeros((len(rows), NF, NF), np.result_type(atoms, lattice))
    for sel, name, d, ze in triple_terms(rows, ecps):
        al, be = alpha[rows[sel, 0]], alpha[rows[sel, 1]]
        out[sel] += d * element(name, ra[sel] - rc[sel], rb[sel] - rc[sel], al, be, ze)
    return out


def image_gradients(rows, atoms, lattice):
    ra, rb, rc = triples(rows, atoms, lattice)
    out = np.zeros((len(rows), NF, NF, 2, 3))
    for sel, name, d, ze in triple_terms(rows, ECPS):
        al, be = ALPHA[rows[sel, 0]], ALPHA[rows[sel, 1]]
        out[sel] += d * element_grad(
            name, ra[sel] - rc[sel], rb[sel] - rc[sel], al, be, ze
        )
    return out


def blocks(rows, vals, natoms):
    """{L: V_L}."""
    n = natoms * NF
    out = {}
    for r, v in zip(rows, vals):
        m = out.setdefault(tuple(r[3:6]), np.zeros((n, n), vals.dtype))
        i, j = r[0] * NF, r[1] * NF
        m[i : i + NF, j : j + NF] += v
    return out


NK = 3
# fractional k along the third axis; the second mesh is shifted
MESH = {"gamma": np.arange(NK) / NK, "shifted": (np.arange(NK) + 0.5) / NK}


def bloch(vl, kfrac):
    return sum(np.exp(2j * np.pi * kfrac * l[2]) * v for l, v in vl.items())


ROWS = kept(ATOMS, LATTICE)
VL = blocks(ROWS, image_values(ROWS, ATOMS, LATTICE), 2)


def claim_bloch():
    asym = max(abs(v - VL[tuple(-x for x in l)].T).max() for l, v in VL.items())
    vk = [bloch(VL, k) for k in MESH["gamma"]]
    herm = max(abs(v - v.conj().T).max() for v in vk)
    trs = max(abs(vk[(-i) % NK] - vk[i].conj()).max() for i in range(NK))
    # the explicit supercell: 1 x 1 x 3, its own Gamma sum
    big = LATTICE * np.array([[1], [1], [NK]])
    atoms = np.concatenate([ATOMS + t * LATTICE[2] for t in range(NK)])
    rows = kept(atoms, big, (3, 3, 2), (3, 3, 2))
    vals = image_values(rows, atoms, big, np.tile(ALPHA, NK), ECPS * NK)
    gamma = sum(blocks(rows, vals, 2 * NK).values())
    n = 2 * NF
    unfold = 0.0
    for s, t in itertools.product(range(NK), range(NK)):
        back = sum(
            np.exp(-2j * np.pi * k * (t - s)) * v for k, v in zip(MESH["gamma"], vk)
        )
        ref = gamma[s * n : (s + 1) * n, t * n : (t + 1) * n]
        unfold = max(unfold, abs(back / NK - ref).max())
    check(
        "ecp-bloch",
        max(asym, herm, trs, unfold) < 1e-12 and len(rows) == NK * len(ROWS),
        f"{len(ROWS)} triples, {len(VL)} images; V_-L - V_L^T {asym:.0e}, "
        f"supercell {unfold:.0e}",
    )


def hermitian_density():
    n = 2 * NF
    out = []
    for _ in range(NK):
        m = RNG.standard_normal((n, n)) + 1j * RNG.standard_normal((n, n))
        out.append((m + m.conj().T) / 2)
    return out


def direct_energy(vl, dk, kfrac):
    """(1/N_k) sum_k tr[D(k) V(k)], linear in the blocks."""
    e = sum(np.trace(d @ bloch(vl, k)) for d, k in zip(dk, kfrac)) / NK
    return e


def weights(dk, kfrac):
    """W_L per residue of L modulo the mesh (Gamma-centred) or per L."""
    out = {}
    for l in VL:
        phases = [np.exp(2j * np.pi * k * l[2]) for k in kfrac]
        out[l] = sum(p * d.T for p, d in zip(phases, dk)).real / NK
    return out


def claim_weight():
    worst, imag = 0.0, 0.0
    for kfrac in MESH.values():
        dk = hermitian_density()
        e = direct_energy(VL, dk, kfrac)
        w = weights(dk, kfrac)
        worst = max(worst, abs(e.real - sum((w[l] * v).sum() for l, v in VL.items())))
        imag = max(imag, abs(e.imag))
    check("ecp-weight", max(worst, imag) < 1e-12, f"max deviation {worst:.1e}")


def contracted(dk, kfrac):
    """Per triple: bra, ket and centre forces, (ntriple, 3) each."""
    w = weights(dk, kfrac)
    g = image_gradients(ROWS, ATOMS, LATTICE)
    wt = np.stack([w[tuple(r[3:6])][r[0] * NF :, r[1] * NF :][:NF, :NF] for r in ROWS])
    bra, ket = np.einsum("tij,tijsx->stx", wt, g)
    centre = -(bra + ket)
    return bra, ket, centre


def step(atoms, lattice, dk, kfrac, h=1e-30):
    """Complex-step derivative of the energy per cell at fixed D(k)."""
    dv = image_values(ROWS, atoms, lattice).imag / h
    return direct_energy(blocks(ROWS, dv, 2), dk, kfrac).real


def claim_force():
    worst, size, net = 0.0, 0.0, 0.0
    for kfrac in MESH.values():
        dk = hermitian_density()
        parts = contracted(dk, kfrac)
        coded = np.zeros((2, 3))
        for col, f in enumerate(parts):
            np.add.at(coded, ROWS[:, col], f)
        exact = np.zeros((2, 3))
        for a, x in itertools.product(range(2), range(3)):
            pos = ATOMS.astype(complex)
            pos[a, x] += 1e-30j
            exact[a, x] = step(pos, LATTICE, dk, kfrac)
        worst = max(worst, abs(exact - coded).max())
        size = max(size, abs(exact).max())
        net = max(net, abs(coded.sum(0)).max())
    check(
        "ecp-force",
        worst < 1e-11 and net < 1e-12 and size > 0.1,
        f"max |coded - complex step| = {worst:.1e} (largest {size:.2f}); net {net:.0e}",
    )


def claim_strain():
    worst, size, origin = 0.0, 0.0, 0.0
    for kfrac in MESH.values():
        dk = hermitian_density()
        bra, ket, centre = contracted(dk, kfrac)
        home, lvec, mvec = ATOMS, ROWS[:, 3:6] @ LATTICE, ROWS[:, 6:9] @ LATTICE

        def virial(shift, parts=(bra, ket, centre), home=home, l=lvec, m=mvec):
            p = home + shift
            s = np.einsum("ta,tb->ab", parts[0], p[ROWS[:, 0]])
            s += np.einsum("ta,tb->ab", parts[1], p[ROWS[:, 1]] + l)
            s += np.einsum("ta,tb->ab", parts[2], p[ROWS[:, 2]] + m)
            return s

        coded = virial(np.zeros(3))
        origin = max(origin, abs(virial(np.array([3.0, -2.0, 5.0])) - coded).max())
        exact = np.zeros((3, 3))
        for a, b in itertools.product(range(3), range(3)):
            eps = np.eye(3, dtype=complex)
            eps[a, b] += 1e-30j
            exact[a, b] = step(ATOMS @ eps.T, LATTICE @ eps.T, dk, kfrac)
        worst = max(worst, abs(exact - coded).max())
        size = max(size, abs(exact).max())
    check(
        "ecp-strain",
        worst < 1e-11 and origin < 1e-11 and size > 0.1,
        f"max |coded - complex step| = {worst:.1e} (largest {size:.2f}); "
        f"origin {origin:.0e}",
    )


# ----------------------------------------------------------------------------
# The screen
# ----------------------------------------------------------------------------

EPS = 0.1  # ECP_POLY_EPS


def absorb(n, a):
    """sup_s s^n e^{-eps a s^2}."""
    return 1.0 if n == 0 else (n / (2 * np.e * EPS * a)) ** (n / 2)


def shrunk(n, a):
    return a if n == 0 else (1 - EPS) * a


def radial_k(al, be, ze, ra, rb):
    return (al * be * (ra - rb) ** 2 + al * ze * ra**2 + be * ze * rb**2) / (
        al + be + ze
    )


def bound(la, al, lb, be, n, ze, ra, rb):
    """EcpPlan::kept for one primitive pair and one term of unit coefficient."""
    pa = np.sqrt((2 * la + 1) / (4 * np.pi)) * absorb(la, al)
    pb = np.sqrt((2 * lb + 1) / (4 * np.pi)) * absorb(lb, be)
    w = 4 * np.pi * absorb(n, ze)
    al, be, ze = shrunk(la, al), shrunk(lb, be), shrunk(n, ze)
    envelope = radial_k(al, be, ze, ra, rb)
    return pa * pb * w * np.sqrt(np.pi / (al + be + ze)) * np.exp(-envelope)


def claim_screen():
    al, be, ze, r, ra, rb = sp.symbols("alpha beta zeta r R_A R_B", positive=True)
    f = ze * r**2 + al * (r - ra) ** 2 + be * (r - rb) ** 2
    r0 = sp.solve(sp.diff(f, r), r)[0]
    k = radial_k(al, be, ze, ra, rb)
    ok = sp.simplify(f.subs(r, r0) - k) == 0
    ok &= sp.simplify(f - k - (al + be + ze) * (r - r0) ** 2) == 0
    # K >= mu(alpha, zeta) R_A^2: the difference is a square times a positive factor
    low = sp.factor(sp.together(k - al * ze / (al + ze) * ra**2))
    num = sp.expand(sp.numer(low) - be * (al * ra - (al + ze) * rb) ** 2)
    ok &= sp.simplify(num) == 0
    n, a, s = sp.symbols("n a s", positive=True)
    top = sp.solve(sp.diff(n * sp.log(s) - a * s**2, s), s)[0]
    sup = sp.simplify(top**n * sp.exp(-a * top**2) / (n / (2 * sp.E * a)) ** (n / 2))
    ok &= sp.simplify(sup) == 1
    # Real normalised harmonics: s -> 1/sqrt(4 pi), p -> sqrt(3/4 pi) x
    y = np.array([np.sqrt(1 / (4 * np.pi))] + [np.sqrt(3 / (4 * np.pi))] * 3)
    worst = 0.0
    for _ in range(60):
        a, b = RNG.uniform(-2.2, 2.2, (2, 3))
        ea, eb, ez = RNG.uniform(0.4, 1.4, 3)
        n = int(RNG.integers(3))
        name = ("local", 0, 1)[RNG.integers(3)]
        v = abs(quadrature(name, a, b, ea, eb, ez, n)) * np.outer(y, y)
        for la, lb in itertools.product((0, 1), (0, 1)):
            block = v[[slice(0, 1), slice(1, 4)][la], [slice(0, 1), slice(1, 4)][lb]]
            lim = bound(la, ea, lb, eb, n, ez, *(np.linalg.norm(c) for c in (a, b)))
            worst = max(worst, block.max() / lim)
    # A and B on opposite sides of the centre
    a = np.array([0.0, 0.0, 3.0])
    one = [np.array([x]) for x in (1.0, 1.0, 0.1)]
    anti = element(0, a[None], -a[None], *one)[0, 0, 0] / (4 * np.pi)
    lim = bound(0, 1.0, 0, 1.0, 2, 0.1, 3.0, 3.0)
    pair = np.exp(-0.5 * 6.0**2)
    check(
        "ecp-screen",
        bool(ok) and worst <= 1 and anti <= lim and anti > 1e3 * pair,
        f"largest |element|/bound {worst:.2f}; antipodal element {anti:.1e}, "
        f"bound {lim:.1e}, pair product {pair:.1e}",
    )


def main():
    claim_kernel()
    claim_bloch()
    claim_weight()
    claim_force()
    claim_strain()
    claim_screen()
    if FAILURES:
        print("FAILED: " + ", ".join(FAILURES))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
