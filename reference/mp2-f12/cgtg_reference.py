import numpy as np, itertools, sys

BOHR = 0.52917721092
zB = 0.7414 / BOHR


def N(a, l):
    df = [1, 1, 3, 15, 105][l]
    return (2 * a / np.pi) ** 0.75 * np.sqrt((4 * a) ** l) / np.sqrt(df)


cent = [np.zeros(3), np.array([0, 0, zB])]
gx, gw = np.polynomial.legendre.leggauss(200)
L = 14.0
X = gx * L
W = gw * L


def comp(l):
    return [
        (lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)
    ]


def p1(x, c, a, i):
    return (x - c) ** i * np.exp(-a * (x - c) ** 2)


cache = {}


def corr(key, s):
    # c(s)=int f(x) g(x-s) dx ; f=p1 p1 (bra pair), g = ket pair (shifted): x1 in bra, x2=x1-s in ket
    (i, a, A), (j, b, B), (k, c, C), (l, d, D) = key
    f = p1(X, A, a, i) * p1(X, B, b, j) * W
    out = np.empty_like(s)
    for n0 in range(0, s.size, 2000):
        ss = s[n0 : n0 + 2000]
        xx = X[None, :] - ss[:, None]
        out[n0 : n0 + 2000] = (p1(xx, C, c, k) * p1(xx, D, d, l)) @ f
    return out


# quadrature in spherical coords, kernel e^{-z R^2}/R: integrand R e^{-zR^2} dR dOmega C(R n)
nr, nt, nph = 140, 60, 96
rx, rw = np.polynomial.legendre.leggauss(nr)
Rmax = 11.0
R = (rx + 1) / 2 * Rmax
RW = rw * Rmax / 2
tx, tw = np.polynomial.legendre.leggauss(nt)
ph = (np.arange(nph) + 0.5) * 2 * np.pi / nph
phw = 2 * np.pi / nph
st = np.sqrt(1 - tx**2)
nx = st[:, None] * np.cos(ph)[None, :]
ny = st[:, None] * np.sin(ph)[None, :]
nz = np.repeat(tx[:, None], nph, 1)
Rg = R[:, None, None]
S = [(Rg * n[None]).reshape(-1) for n in (nx, ny, nz)]
wt = (RW[:, None, None] * tw[None, :, None] * phw * np.ones((1, 1, nph))).reshape(-1)


def val(shells, zeta):
    (la, aa, ia), (lb, ab, ib), (lc, ac, ic), (ld, ad, idd) = shells
    out = []
    ker = R * np.exp(-zeta * R**2)
    kw = (ker[:, None, None] * np.ones((1, nt, nph))).reshape(-1) * wt
    for ca, cb, cc, cd in itertools.product(comp(la), comp(lb), comp(lc), comp(ld)):
        prod = np.ones_like(kw)
        for d in range(3):
            key = (
                (ca[d], aa, cent[ia][d]),
                (cb[d], ab, cent[ib][d]),
                (cc[d], ac, cent[ic][d]),
                (cd[d], ad, cent[idd][d]),
            )
            ck = (d, key)
            if ck not in cache:
                cache[ck] = corr(key, S[d])
            prod = prod * cache[ck]
        out.append((prod * kw).sum() * N(aa, la) * N(ab, lb) * N(ac, lc) * N(ad, ld))
    return np.array(out)


Sx = lambda l, a, i: (l, a, i)
print(
    [
        float(f"{x:.12e}")
        for x in val([Sx(0, 0.8, 0), Sx(1, 0.6, 1), Sx(1, 0.6, 0), Sx(0, 0.8, 1)], 0.9)
    ]
)
if len(sys.argv) > 1:
    print(
        [
            float(f"{x:.12e}")
            for x in val(
                [Sx(1, 0.6, 0), Sx(1, 0.6, 1), Sx(1, 0.6, 1), Sx(1, 0.6, 0)], 0.35
            )
        ]
    )
