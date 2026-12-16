"""Which shells carry the per-CH2 error? Slope (E[C12] - E[C8]) / 4 and intercept for
level-1 variants that raise ONE element, or one knob of it, to level 2."""
import json
import tempfile

import ferric
import family
from family import AO, Case, level, shells_for

family.M_RULE = "0"  # this attribution was run on the first version (n_l = L + 1 - l)

AOB = ferric.BasisSet.bundled(AO)


def basis(spec):
    """spec: {z: list of (l, a)}"""
    el = {str(z): {"electron_shells": [
        {"function_type": "gto_spherical", "angular_momentum": [l], "exponents": [repr(a)],
         "coefficients": [["1.0"]]} for l, a in sh]} for z, sh in spec.items()}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"name": "attr", "elements": el}, fh)
    return ferric.BasisSet.from_bse_json(fh.name)


def lev(z, n):
    return shells_for(z, AOB, *level(n))


def extra_l(z, n):  # level n shells plus the next l channel (one top shell)
    sh = lev(z, n)
    lmax = max(l for l, _ in sh)
    return sh + [(lmax + 1, sh[0][1])]


def deeper(z, n):  # level n plus one more diffuse shell in every channel (same grid)
    import math
    from family import B0
    h = level(n)[0]
    sh = lev(z, n)
    out = list(sh)
    for l in sorted({l for l, _ in sh}):
        k = sum(1 for ll, _ in sh if ll == l)
        x = math.exp(-(k + 0.5) * h)
        out.append((l, B0 * x / (1 - x)))
    return out


VARIANTS = {
    "level 1": {1: lev(1, 1), 6: lev(6, 1)},
    "C at level 2": {1: lev(1, 1), 6: lev(6, 2)},
    "H at level 2": {1: lev(1, 2), 6: lev(6, 1)},
    "C +1 l": {1: lev(1, 1), 6: extra_l(6, 1)},
    "H +1 l": {1: extra_l(1, 1), 6: lev(6, 1)},
    "C deeper": {1: lev(1, 1), 6: deeper(6, 1)},
    "H deeper": {1: deeper(1, 1), 6: lev(6, 1)},
    "C +1 l, deeper": {1: lev(1, 1), 6: deeper(6, 1) + [(4, lev(6, 1)[0][1])]},
    "level 2": {1: lev(1, 2), 6: lev(6, 2)},
}
cases = {n: Case(f"alkane_{n}", jkfit=False) for n in (4, 8, 12)}
for name, spec in VARIANTS.items():
    b = basis(spec)
    e = {n: c.err(b) for n, c in cases.items()}
    s1 = (e[8][0] - e[4][0]) / 4
    s2 = (e[12][0] - e[8][0]) / 4
    print(f"{name:>16}: C4 {e[4][0]:.4f} C8 {e[8][0]:.4f} C12 {e[12][0]:.4f} uEh | per CH2 "
          f"C4-8 {s1:.5f}  C8-12 {s2:.5f} | naux/C12 {e[12][1]}", flush=True)
