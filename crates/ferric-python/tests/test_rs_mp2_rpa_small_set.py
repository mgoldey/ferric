"""`run_rs_mp2_rpa(lr_aux_threshold=)`: the long-range numbers of lr-rings (`delta-lr`)
in the shells the long-range interaction needs.

Anchors:

1. NUMPY: the dRPA and the second order of both long ranges equal the plasmon
   formula on ferric's raw integrals, fitted here with a linear solve in the erf
   metric of the kept shells.
2. SMOOTH: along a fine scan of the O-O distance of the water dimer the
   correction has no step. The fit of terf in its own metric, built here from
   the same integrals, has steps on the same scan.
3. The Coulomb and short-range numbers are those of the full set, bit for bit,
   and a list of points gives the numbers of separate runs.
4. Refusals name the key.
"""

from __future__ import annotations

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

A0 = 0.529177210903
AUX = "aug-cc-pvdz-rifit"
WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.47\nH 0 -0.757 -0.47\n"
OMEGA, R0 = 0.673, 0.73
TERF = 1 / (np.sqrt(2) * R0)
KINDS = ["erf", pytest.param("terf", marks=pytest.mark.needs_terf)]
# Water dimer near its minimum, Angstrom; the second molecule moves along O-O.
DIMER = [
    ("O", (-1.551007, -0.114520, 0.0)),
    ("H", (-1.934259, 0.762503, 0.0)),
    ("H", (-0.599677, 0.040712, 0.0)),
    ("O", (1.350625, 0.111469, 0.0)),
    ("H", (1.680398, -0.373741, -0.758561)),
    ("H", (1.680398, -0.373741, 0.758561)),
]


def _xyz(xyz):
    return ferric.Molecule.from_xyz_string(xyz)


def _dimer(shift):
    at = np.array([x for _, x in DIMER])
    axis = (at[3] - at[0]) / np.linalg.norm(at[3] - at[0])
    at[3:] += shift * axis
    rows = [f"{s} {x:.12f} {y:.12f} {z:.12f}" for (s, _), (x, y, z) in zip(DIMER, at)]
    return _xyz(f"{len(rows)}\n\n" + "\n".join(rows) + "\n")


def _run(mol, basis="aug-cc-pvdz", **kw):
    kw = dict(scf_energy_conv=1e-12, scf_density_conv=1e-11, scf_max_iter=200) | kw
    basis, aux = map(ferric.BasisSet.bundled, (basis, AUX))
    return ferric.run_rs_mp2_rpa(mol, basis, aux, **kw)


def _split(kind):
    return {"omega_ang": OMEGA} if kind == "erf" else {"attenuator": "terf", "r0": R0}


def _energies(gaps, k):
    """dRPA by the plasmon formula, and its second order; K = 2 (ia|jb)."""
    root = np.sqrt(gaps)
    m = np.diag(gaps**2) + 2 * root[:, None] * k * root
    ring = 0.5 * (np.sqrt(np.linalg.eigvalsh(m)).sum() - gaps.sum() - np.trace(k))
    return ring, -0.5 * (k**2 / (gaps[:, None] + gaps)).sum()


def _reference(mol, kind, threshold, own=False):
    """`(ring, second order)` from ferric's integrals; with `own` the terf fit
    in the terf metric."""
    basis, aux = map(ferric.BasisSet.bundled, ("aug-cc-pvdz", AUX))
    w = A0 * (OMEGA if kind == "erf" else TERF)
    small = ferric.BasisSet.long_range_aux(aux, mol, threshold, omega=w)
    scf = ferric.run_rhf(
        mol, basis, energy_conv=1e-12, density_conv=1e-11, max_iter=200
    )
    c, eps = np.asarray(scf.mo_coefficients()), np.asarray(scf.orbital_energies())
    n = sum({"O": 8, "H": 1}[s] for s in mol.symbols()) // 2
    gaps = (eps[None, n:] - eps[:n, None]).ravel()

    def three(op, **kw):
        b = ferric.compute_eri3_mo(
            mol, basis, small, c[:, :n], c[:, n:], operator=op, **kw
        )
        return np.asarray(b).reshape(-1, len(gaps))

    def two(op, **kw):
        return np.asarray(ferric.compute_metric_2c(mol, basis, small, op, **kw))

    metric, rhs = two("erf", omega=w), three("erf", omega=w)
    if kind == "terf":
        kernel = two("coulomb") - two("terfc", r0=R0 / A0)
        if own:
            metric, rhs = kernel, three("coulomb") - three("terfc", r0=R0 / A0)
    else:
        kernel = metric
    scale = 1 / np.sqrt(np.abs(np.diag(metric)))
    d = scale[:, None] * np.linalg.solve(
        scale[:, None] * metric * scale, scale[:, None] * rhs
    )
    return _energies(gaps, 2 * d.T @ kernel @ d)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("threshold", [3e-2, 1e-2, 1e-6])
def test_energies_equal_the_plasmon_formula(kind, threshold):
    mol = _xyz(WATER)
    r = _run(mol, lr_aux_threshold=threshold, n_quad=40, **_split(kind))
    ring, second = _reference(mol, kind, threshold)
    assert r.e_drpa_lr == pytest.approx(ring, abs=2e-9)
    assert r.e_dmp2_lr == pytest.approx(second, abs=2e-9)
    assert r.e_corr == pytest.approx(r.e_mp2_full + ring - second, abs=4e-9)


def _roughness(x, y):
    t = x / np.abs(x).max()
    return np.abs(y - np.polyval(np.polyfit(t, y, 4), t)).max()


@pytest.mark.parametrize("kind", KINDS)
def test_no_step_along_a_distance_scan(kind):
    x = np.linspace(-0.02, 0.02, 11)
    kw = _split(kind) | {"lr_aux_threshold": 3e-2}
    runs = [_run(_dimer(s), **kw) for s in x]
    assert len({str(r.long_range_ri) for r in runs}) == 1
    delta = np.array([r.e_drpa_lr - r.e_dmp2_lr for r in runs])
    total = np.array([r.total_energy for r in runs])
    assert _roughness(x, delta) < 1e-10
    assert _roughness(x, total) < 1e-9
    if kind == "terf":
        own = [_reference(_dimer(s), kind, 3e-2, own=True) for s in x]
        own = np.array([ring - second for ring, second in own])
        assert not _roughness(x, own) < 1e-7


@pytest.mark.parametrize("kind", KINDS)
def test_only_the_long_range_moves(kind):
    mol = _xyz(WATER)
    full = _run(mol, rings="all", **_split(kind))
    small = _run(mol, rings="all", lr_aux_threshold=1e-2, **_split(kind))
    assert full.long_range_ri is None
    s = small.long_range_ri
    aux = ferric.BasisSet.bundled(AUX)
    kept = ferric.BasisSet.long_range_aux(
        aux, mol, 1e-2, omega=A0 * (OMEGA if kind == "erf" else TERF)
    )
    assert s == {
        "lr_aux_threshold": 1e-2,
        "functions": kept.n_functions(mol),
        "functions_full": aux.n_functions(mol),
    }
    for name in ("full", "sr"):
        a, b = getattr(full, name), getattr(small, name)
        assert (a.e_mp2, a.e_os, a.dmp2, a.ring) == (b.e_mp2, b.e_os, b.dmp2, b.ring)
    assert full.lr.ring != small.lr.ring
    entry = [
        a for a in small.certificate["approximations"] if a["name"] == "long-range-ri"
    ]
    assert len(entry) == 1 and str(s["functions"]) in entry[0]["detail"]
    assert "long-range-ri" not in str(full.certificate["approximations"])


def test_a_list_of_points_gives_the_numbers_of_separate_runs():
    mol, omegas = _xyz(WATER), [0.4, 1.0]
    many = _run(mol, omega_ang=omegas, lr_aux_threshold=1e-2)
    ones = [_run(mol, omega_ang=w, lr_aux_threshold=1e-2) for w in omegas]
    assert [r.total_energy for r in many] == [r.total_energy for r in ones]
    assert [r.long_range_ri for r in many] == [r.long_range_ri for r in ones]
    assert many[0].long_range_ri != many[1].long_range_ri


def test_refusals_name_the_key():
    mol = _xyz(WATER)
    for t in (0.0, 1.0, float("nan")):
        with pytest.raises(ValueError, match="lr_aux_threshold"):
            _run(mol, omega_ang=OMEGA, lr_aux_threshold=t)
    for forms in ("coupled-rings", ["delta-lr", "coupled-rings"]):
        with pytest.raises(ValueError, match="lr_aux_threshold belongs to formulation"):
            _run(mol, omega_ang=OMEGA, formulation=forms, lr_aux_threshold=1e-2)
