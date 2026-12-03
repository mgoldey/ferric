"""Hard-coded closed-shell test geometries (Angstrom).

SOURCE: approximate standard / experimental equilibrium structural parameters
(typical CCCBDB / Herzberg-type values, written from memory), assembled into
Cartesians below. They are NOT optimized at any level; only self-consistency
across basis sets matters here (every basis uses the same structure), and the
parameters are listed explicitly so they can be audited. Some methyl-rotor
angles are idealized (uniform HCX angle, staggered).
"""

import numpy as np

D2R = np.pi / 180.0


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def attach(pos, axis, r, ang, phi):
    """Atom at distance r from `pos`, angle `ang` deg from `axis`, azimuth phi deg."""
    a = _unit(axis)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = _unit(t - a * (a @ t))
    e2 = np.cross(a, e1)
    s, c = np.sin(ang * D2R), np.cos(ang * D2R)
    return np.asarray(pos, float) + r * (
        c * a + s * (np.cos(phi * D2R) * e1 + np.sin(phi * D2R) * e2)
    )


def methyl(cpos, axis, rch, ang, phi0=0.0):
    return [attach(cpos, axis, rch, ang, phi0 + k * 120.0) for k in range(3)]


Z = np.array([0, 0, 1.0])


def diatomic(a, b, r):
    return [a, b], [[0, 0, 0], [0, 0, r]]


def linear(syms, dists):
    z, pos = 0.0, []
    for k, s in enumerate(syms):
        if k:
            z += dists[k - 1]
        pos.append([0, 0, z])
    return list(syms), pos


def tri_planar_bent(c, x, rx, ang):
    """c at origin, two x atoms at bond rx and X-c-X angle."""
    h = ang / 2 * D2R
    return [c, x, x], [
        [0, 0, 0],
        [rx * np.sin(h), 0, rx * np.cos(h)],
        [-rx * np.sin(h), 0, rx * np.cos(h)],
    ]


def h2o():
    return tri_planar_bent("O", "H", 0.9572, 104.52)


def nh3():
    th = 106.7
    ca2 = (2 * np.cos(th * D2R) + 1) / 3
    al = (
        np.arccos(np.sqrt(ca2)) / D2R
    )  # angle between NH and the C3 axis (pointing to -z)
    pos = [[0, 0, 0]] + [attach([0, 0, 0], -Z, 1.0124, al, k * 120.0) for k in range(3)]
    return ["N", "H", "H", "H"], pos


def ch4():
    r = 1.087 / np.sqrt(3)
    return ["C"] + ["H"] * 4, [
        [0, 0, 0],
        [r, r, r],
        [r, -r, -r],
        [-r, r, -r],
        [-r, -r, r],
    ]


def c2h4():
    d, r, th = 1.339 / 2, 1.085, 117.6
    h = th / 2 * D2R
    pos = [[0, 0, d], [0, 0, -d]]
    for sz in (1, -1):
        for sx in (1, -1):
            pos.append([sx * r * np.sin(h), 0, sz * (d + r * np.cos(h))])
    return ["C", "C"] + ["H"] * 4, pos


def c2h6():
    d, r, a = 1.536 / 2, 1.091, 111.2
    c1, c2 = np.array([0, 0, d]), np.array([0, 0, -d])
    hs = methyl(c1, Z, r, 180 - a, 0.0) + methyl(c2, -Z, r, 180 - a, 60.0)
    return ["C", "C"] + ["H"] * 6, [c1, c2] + hs


def h2co():
    r, th = 1.111, 116.2
    ang = 180 - th / 2
    return ["C", "O", "H", "H"], [
        [0, 0, 0],
        [0, 0, 1.205],
        [r * np.sin(ang * D2R), 0, r * np.cos(ang * D2R)],
        [-r * np.sin(ang * D2R), 0, r * np.cos(ang * D2R)],
    ]


def ch3x(xsym, rcx, rch, ang_hcx):
    c = np.zeros(3)
    x = Z * rcx
    return ["C", xsym] + ["H"] * 3, [c, x] + methyl(c, Z, rch, ang_hcx, 0.0)


def ch3oh():
    c, o = np.zeros(3), Z * 1.427
    hm = methyl(c, Z, 1.094, 109.0, 0.0)
    # O-H anti to methyl H at azimuth 0 -> azimuth 180
    ho = attach(o, -Z, 0.945, 108.5, 180.0)
    return ["C", "O", "H", "H", "H", "H"], [c, o] + hm + [ho]


def ch3nh2():
    c, n = np.zeros(3), Z * 1.471
    hm = methyl(c, Z, 1.099, 109.5, 0.0)
    hn = [attach(n, -Z, 1.010, 112.0, 180.0 + s * 60.0) for s in (1, -1)]
    return ["C", "N"] + ["H"] * 5, [c, n] + hm + hn


def ch3f():
    return ch3x("F", 1.382, 1.087, 108.7)


def ch3ch0():
    raise NotImplementedError


def ch3och3():
    o = np.zeros(3)
    th = 111.7
    h = th / 2 * D2R
    c1 = np.array([1.410 * np.sin(h), 0, 1.410 * np.cos(h)])
    c2 = np.array([-1.410 * np.sin(h), 0, 1.410 * np.cos(h)])
    ax1, ax2 = _unit(c1 - o), _unit(c2 - o)
    hs = methyl(c1, ax1, 1.095, 109.0, 0.0) + methyl(c2, ax2, 1.095, 109.0, 180.0)
    return ["O", "C", "C"] + ["H"] * 6, [o, c1, c2] + hs


def hcooh():
    def pol(r, deg):
        return np.array([r * np.cos(deg * D2R), r * np.sin(deg * D2R), 0.0])

    c = np.zeros(3)
    o1 = pol(1.202, 0.0)
    o2 = pol(1.343, 124.9)
    h = pol(1.097, -124.1)
    u = _unit(c - o2)
    best = None
    for s in (1, -1):
        ang = s * (180 - 106.3) * 0 + s * 106.3 * D2R
        rot = np.array(
            [[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]]
        )
        ho = o2 + 0.972 * (rot @ u)
        d = np.linalg.norm(ho - o1)
        if best is None or d < best[0]:
            best = (d, ho)
    return ["C", "O", "O", "H", "H"], [c, o1, o2, h, best[1]]


def h2o2():
    o1, o2 = np.array([0, 0, 0.7375]), np.array([0, 0, -0.7375])
    h1 = attach(o1, -Z, 0.950, 94.8, 0.0)
    h2 = attach(o2, Z, 0.950, 94.8, 111.5)
    return ["O", "O", "H", "H"], [o1, o2, h1, h2]


def n2h4():
    n1, n2 = np.array([0, 0, 0.7245]), np.array([0, 0, -0.7245])
    hs = [attach(n1, -Z, 1.012, 112.0, s * 60.0) for s in (1, -1)]
    hs += [attach(n2, Z, 1.012, 112.0, 90.0 + 180.0 + s * 60.0) for s in (1, -1)]
    return ["N", "N"] + ["H"] * 4, [n1, n2] + hs


def hno():
    n = np.zeros(3)
    o = np.array([0, 0, 1.209])
    h = attach(n, Z, 1.090, 108.0, 0.0)
    return ["N", "O", "H"], [n, o, h]


def ch3cn():
    c1 = np.zeros(3)
    c2 = Z * 1.458
    n = Z * (1.458 + 1.157)
    hs = methyl(c1, -Z, 1.104, 180 - 109.9 + 0.0, 0.0)
    return ["C", "C", "N"] + ["H"] * 3, [c1, c2, n] + hs


def ch2nh():
    c = np.zeros(3)
    n = np.array([1.273, 0, 0])
    pol = lambda r, d: np.array([r * np.cos(d * D2R), r * np.sin(d * D2R), 0.0])
    ha, hb = pol(1.103, 122.0), pol(1.103, -121.0)
    hn = n + pol(1.021, 69.6)
    return ["C", "N", "H", "H", "H"], [c, n, ha, hb, hn]


def bh3():
    r = 1.190
    return ["B", "H", "H", "H"], [[0, 0, 0]] + [
        [r * np.cos(k * 2 * np.pi / 3), r * np.sin(k * 2 * np.pi / 3), 0]
        for k in range(3)
    ]


def ch2co():
    c1, c2, o = np.zeros(3), np.array([0, 0, 1.314]), np.array([0, 0, 1.314 + 1.161])
    h = 122.3 / 2 * D2R
    r = 1.083
    hs = [[sx * r * np.sin(h), 0, -r * np.cos(h)] for sx in (1, -1)]
    # CH2 end: c1 at origin, C=C axis +z, H pointing away (-z side)
    return ["C", "C", "O", "H", "H"], [c1, c2, o] + [np.array(x) for x in hs]


def c3h6():
    rc = 1.510 / np.sqrt(3)
    cs = [
        np.array([rc * np.cos(k * 2 * np.pi / 3), rc * np.sin(k * 2 * np.pi / 3), 0])
        for k in range(3)
    ]
    hs = []
    h = 114.0 / 2 * D2R
    for c in cs:
        ur = c / np.linalg.norm(c)
        for sz in (1, -1):
            hs.append(c + 1.083 * (np.cos(h) * ur + sz * np.sin(h) * Z))
    return ["C"] * 3 + ["H"] * 6, cs + hs


GEOMS = {
    "H2": lambda: diatomic("H", "H", 0.7414),
    "LiH": lambda: diatomic("Li", "H", 1.5949),
    "LiF": lambda: diatomic("Li", "F", 1.5639),
    "BH3": bh3,
    "HF": lambda: diatomic("H", "F", 0.9168),
    "H2O": h2o,
    "NH3": nh3,
    "CH4": ch4,
    "N2": lambda: diatomic("N", "N", 1.0977),
    "CO": lambda: diatomic("C", "O", 1.1283),
    "F2": lambda: diatomic("F", "F", 1.4119),
    "HCN": lambda: linear("HCN", [1.0655, 1.1532]),
    "HNC": lambda: linear("HNC", [0.9940, 1.1690]),
    "C2H2": lambda: linear("HCCH", [1.0625, 1.2030, 1.0625]),
    "CO2": lambda: linear("OCO", [1.1621, 1.1621]),
    "N2O": lambda: linear("NNO", [1.1273, 1.1851]),
    "C2H4": c2h4,
    "C2H6": c2h6,
    "H2CO": h2co,
    "CH3OH": ch3oh,
    "HCOOH": hcooh,
    "H2O2": h2o2,
    "N2H4": n2h4,
    "CH3NH2": ch3nh2,
    "CH3F": ch3f,
    "HNO": hno,
    "CH3CN": ch3cn,
    "CH2NH": ch2nh,
    "CH2CO": ch2co,
    "C3H6": c3h6,
    "CH3OCH3": ch3och3,
}

TEST = ["H2O", "CH4", "C2H4", "CO", "H2CO", "CH3OH", "HCN", "HNC"]
TRAIN = [m for m in GEOMS if m not in TEST]

# reactions: (name, {species: stoichiometric coeff}) products positive, reactants negative
REACTIONS = [
    ("C2H4+H2->C2H6", {"C2H4": -1, "H2": -1, "C2H6": 1}),
    ("CO+H2->H2CO", {"CO": -1, "H2": -1, "H2CO": 1}),
    ("H2CO+H2->CH3OH", {"H2CO": -1, "H2": -1, "CH3OH": 1}),
    ("CH3OH+H2->CH4+H2O", {"CH3OH": -1, "H2": -1, "CH4": 1, "H2O": 1}),
    ("CO+3H2->CH4+H2O", {"CO": -1, "H2": -3, "CH4": 1, "H2O": 1}),
    ("HCN->HNC", {"HCN": -1, "HNC": 1}),
    ("HCN+3H2->CH4+NH3", {"HCN": -1, "H2": -3, "CH4": 1, "NH3": 1}),
    ("C2H4+2H2->2CH4", {"C2H4": -1, "H2": -2, "CH4": 2}),
    ("CO+H2O->CO2+H2", {"CO": -1, "H2O": -1, "CO2": 1, "H2": 1}),
    ("C2H2+H2->C2H4 (C2H2 train)", {"C2H2": -1, "H2": -1, "C2H4": 1}),
    ("H2CO->CO+H2 (reverse of R2)", {"H2CO": -1, "CO": 1, "H2": 1}),
]
# reactions in which every species is a TEST molecule (H2/H2-free): strict held-out
STRICT = ["HCN->HNC"]


def get(name):
    s, p = GEOMS[name]()
    return list(s), np.asarray(p, float)


if __name__ == "__main__":
    for n in GEOMS:
        s, p = get(n)
        d = np.linalg.norm(p[:, None] - p[None], axis=-1) + 9 * np.eye(len(s))
        print(f"{n:8s} natoms={len(s):2d} min_dist={d.min():.3f}")
