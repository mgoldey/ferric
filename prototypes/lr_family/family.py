"""A one-parameter convergent family of long-range (erf) exchange fitting bases.

Background (lr_grid/README.md): ferric fits erf RI-K in the erf metric, i.e. a
Coulomb fit of pair densities smoothed by a normalized Gaussian of exponent
b0 = 2 w^2. A Gaussian of raw exponent a becomes one of smoothed exponent
b0 * x with x = a / (a + b0) in (0, 1). Everything the fit sees lives in
x in (0, 1); tight functions pile up at x -> 1.

THE FAMILY (DEPTH = "tri", `family_basis(zs, n)`), level n = 1, 2, 3, ...:
  grid     u = -ln x on u_k = (k + 1/2) h_n, h_n = H1 / sqrt(n)   (H1 = ln 1.2)
  l_max    L = 2 l_max(AO, element) - 2 + n
  shells   channel l (0..L) holds n_l = L + 2 - l one-primitive spherical shells,
           the n_l tightest grid points (raw a = b0 x / (1 - x)).
           (M_RULE = "0" is the first version, n_l = L + 1 - l: depth-starved, see README.)
Per element only the AO basis' own l_max enters, so the choice is per element
(size-consistent). As n -> inf: spacing -> 0, diffuse end x_lo = e^{-(L+3/2) h}
-> 0 (depth ~ sqrt(n); NOTE for n <= 8 the depth is ~flat, raw bottom exponent
0.14-0.18 on C), top exponent -> inf, l_max -> inf. Level 1 is 3s2p on H
and 5s4p3d2f on every atom with d functions in def2-SVP (C-F, Cl, Br): the
lr_grid recipe's row-3 shell counts, now for every row, with no row table.

The other DEPTH modes ("ao", "omega", "slope") are the variants scanned on the
way (see README); `make_basis` exposes the raw knobs (h, c_U, dL).
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np

import ferric

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).with_name(".cache")
XC = "HYB_GGA_XC_WB97X"
OMEGA = 0.3
JKFIT = "def2-universal-jkfit"
AO = "def2-svp"
B0 = 2 * OMEGA * OMEGA
TOP = "half"
DEPTH = "tri"  # scan variants: "omega": U = c_U ln 2; "ao": U = c_U (-ln x(a_min)); "slope"
H1 = math.log(1.2)
M_RULE = "1"  # extra shells per channel: "0", "1", or "n" (= level, recovered from h)


def EXTRA(h: float) -> int:
    if M_RULE == "n":
        return round((H1 / h) ** 2)
    return int(M_RULE)


def xs(a: float) -> float:
    return a / (a + B0)


def ao_info(ao: ferric.BasisSet, z: int) -> tuple[float, int]:
    """(most diffuse primitive exponent, l_max) of the orbital basis on element z."""
    sh = ao.shells(z)
    return min(min(e) for _, _, e, _ in sh), max(l for l, _, _, _ in sh)


def shells_for(z: int, ao: ferric.BasisSet, h: float, c_u: float, dl: int,
               top: str = TOP) -> list[tuple[int, float]]:
    """(l, raw exponent) of the family's shells on element z.

    top="half": grid u_k = (k + 1/2) h. top="ao": u_0 = 0 (x = 1, the accumulation point of
    every tight function) carried by the element's own tightest AO pair exponent 2 a_max,
    then u_k = k h.
    """
    a_min, lmax = ao_info(ao, z)
    a_max = max(max(e) for _, _, e, _ in ao.shells(z))
    off = 0.5 if top == "half" else 0.0
    big_u = c_u * (math.log(2.0) if DEPTH == "omega" else -math.log(xs(a_min)))
    big_l = max(0, 2 * lmax + dl)
    out = []
    for l in range(big_l + 1):
        if DEPTH == "tri":  # n_l = L + 1 - l shells: depth of channel l is (L + 1 - l) h
            ul = (big_l + 1 - l + EXTRA(h)) * h - 1e-9
        elif DEPTH == "slope":
            ul = c_u * math.log(2.0) * (big_l + 1 - l) / 4
        else:
            ul = big_u * (1 - l / (big_l + 1))
        k = 0
        while (k + off) * h <= ul or k == 0:  # every channel keeps at least its top shell
            if off == 0.0 and k == 0:
                out.append((l, 2 * a_max))
            else:
                x = math.exp(-(k + off) * h)
                out.append((l, B0 * x / (1 - x)))
            k += 1
    return out


def level(n: int) -> tuple[float, float, int]:
    """The single knob: level n -> (h, c_U [unused by "tri"], dL)."""
    return H1 / math.sqrt(n), 0.0, n - 2


def make_basis(zs, h: float, c_u: float, dl: int, ao=None, tag: str = "fam",
               top: str = TOP) -> ferric.BasisSet:
    ao = ao or ferric.BasisSet.bundled(AO)
    elements = {}
    for z in sorted(set(zs)):
        elements[str(z)] = {"electron_shells": [
            {"function_type": "gto_spherical", "angular_momentum": [l],
             "exponents": [repr(a)], "coefficients": [["1.0"]]}
            for l, a in shells_for(z, ao, h, c_u, dl, top)]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"name": tag, "elements": elements}, fh)
    return ferric.BasisSet.from_bse_json(fh.name)


def family_basis(zs, n: int, ao=None) -> ferric.BasisSet:
    assert DEPTH == "tri"
    return make_basis(zs, *level(n), ao=ao, tag=f"lr-family-{n}")


def molecule(name: str) -> ferric.Molecule:
    if name.startswith("xyz:"):
        return ferric.Molecule.from_xyz_string(Path(name[4:]).read_text())
    return ferric.Molecule.from_xyz(str(ROOT / f"testdata/molecules/{name}.xyz"))


def density(name: str, mol, budget: float = 3.0) -> np.ndarray:
    """Converged wB97X/def2-SVP density (exact SR via LinK+CSB; LR fitted).

    LR fit for the reference SCF: jkfit for small molecules, the lr_grid omega
    recipe for alkane chains (jkfit does not fit in memory at C20+). The density
    is only a fixed input: every error below is fitted vs exact AT this density.
    """
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"D_{Path(name).stem}.npy"
    if f.exists():
        return np.load(f)
    if mol.natoms() > 20:
        import sys
        sys.path.insert(0, str(ROOT / "prototypes/lr_grid"))
        from lr_basis import omega_basis
        aux = omega_basis(mol.atomic_numbers())
    else:
        aux = JKFIT
    t = time.perf_counter()
    r = ferric.run_dft(mol, ferric.BasisSet.bundled(AO), XC, rsh_sr_exchange="link",
                       screening="csb", df_k_aux=aux, memory_budget_gb=budget)
    d = np.asarray(r.density())
    np.save(f, d)
    print(f"  [ref SCF {name}: E={r.energy:.10f} {r.iterations} it {time.perf_counter() - t:.0f}s]",
          flush=True)
    return d


def e_of(d: np.ndarray, k: np.ndarray) -> float:
    return -0.25 * float(np.sum(d * k))


class Case:
    """Fixed density + exact erf exchange energy for one molecule (both cached)."""

    def __init__(self, name: str, budget: float = 3.0, jkfit: bool = True):
        self.name = name
        self.mol = molecule(name)
        self.ao = ferric.BasisSet.bundled(AO)
        self.D = density(name, self.mol, budget)
        self.ints = ferric.AoIntegrals(self.mol, self.ao)
        self.budget = budget
        stem = Path(name).stem
        fe = CACHE / f"Eexact_{stem}.npy"
        if not fe.exists():
            t = time.perf_counter()
            k, st = self.ints.link_k(self.D, operator="erf", omega=OMEGA, thresh=1e-11,
                                     screening="csb")
            self.t_exact = time.perf_counter() - t
            np.save(fe, np.array([e_of(self.D, np.asarray(k)), self.t_exact]))
        self.e_exact, self.t_exact = (float(v) for v in np.load(fe))
        self.njk = ferric.BasisSet.bundled(JKFIT).n_functions(self.mol)
        self.e_jk = None
        if jkfit:
            fj = CACHE / f"Ejkfit_{stem}.npy"
            if not fj.exists():
                np.save(fj, np.array([self.e_fit(ferric.BasisSet.bundled(JKFIT))[0]]))
            self.e_jk = float(np.load(fj)[0])

    def e_fit(self, aux) -> tuple[float, float]:
        t = time.perf_counter()
        k = self.ints.df_jk(aux, operator="erf", omega=OMEGA, memory_budget_gb=self.budget).k(self.D)
        return e_of(self.D, np.asarray(k)), time.perf_counter() - t

    def err(self, aux) -> tuple[float, int, float]:
        """(fitted - exact in uEh, n aux functions, seconds)."""
        e, t = self.e_fit(aux)
        return (e - self.e_exact) * 1e6, aux.n_functions(self.mol), t
