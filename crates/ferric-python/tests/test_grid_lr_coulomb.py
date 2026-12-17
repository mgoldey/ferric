"""`AoIntegrals.grid_lr_coulomb()`: long-range electrostatics on a grid.

Anchors:
- the Python prototype it was ported from (numpy collocation + numpy FFT,
  frozen in data/grid_lr_prototype.json at the core-Hamiltonian guess density
  computed below): E to 1e-10, M to 3e-10 per element (measured: 5e-12 and
  9e-11 on butane). The compiled code clips each primitive pair to its own
  collocation box, the prototype to the union box of its shell pair; values
  outside a primitive's box are below eps, so the two differ at that level;
- the exact long-range terms, independently: J^LR from `jk(D, operator="erf")`,
  V_ne^LR from `eri3` against a unit Gaussian charge of exponent omega^2 on
  each nucleus (erf(omega r)/r is that charge's potential), E_nn^LR in closed
  form. The grid error falls like exp(-c/h^2); the bars are a few times the
  errors measured with the prototype (ethane: 2e-5 / 2e-7 / 2e-10 Eh at
  h = 1.5 / 1.2 / 1.0).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf

import ferric

MOLS = Path(__file__).resolve().parents[3] / "testdata" / "molecules"
REF = json.loads(
    (Path(__file__).parent / "data" / "grid_lr_prototype.json").read_text()
)
OMEGA = 0.3


def _system(name: str):
    mol = ferric.Molecule.from_xyz(str(MOLS / f"{name}.xyz"))
    bs = ferric.BasisSet.bundled("def2-svp")
    return mol, bs, ferric.AoIntegrals(mol, bs)


def _hcore_density(ints) -> np.ndarray:
    s = np.asarray(ints.overlap())
    h = np.asarray(ints.hcore())
    w, v = np.linalg.eigh(s)
    x = v / np.sqrt(w)
    _, c = np.linalg.eigh(x.T @ h @ x)
    c = x @ c[:, : ints.nelec // 2]
    return 2 * c @ c.T


def _exact_lr(mol, ints, d, tmp_path):
    """(J^LR[D] + V_ne^LR, E_LR) from analytic integrals."""
    z = np.array(mol.atomic_numbers(), float)
    r = np.array(mol.coords_bohr())
    alpha = OMEGA**2
    els = {
        str(int(e)): {
            "electron_shells": [
                {
                    "function_type": "gto",
                    "region": "",
                    "angular_momentum": [0],
                    "exponents": [repr(alpha)],
                    "coefficients": [["1.0"]],
                }
            ]
        }
        for e in sorted(set(z))
    }
    path = tmp_path / "charges.json"
    path.write_text(json.dumps({"name": "unit-charges", "elements": els}))
    # Plain Coulomb against the charge: its potential is erf(omega r)/r.
    e3 = np.asarray(ints.eri3(ferric.BasisSet.from_bse_json(str(path))))
    charge = 2**0.75 * (math.pi / alpha) ** 0.75  # integral of the unit-normalized s
    v = -np.einsum("a,amn->mn", z, e3) / charge
    j = np.asarray(ints.jk(d, operator="erf", omega=OMEGA)[0])
    iu = np.triu_indices(len(z), 1)
    rr = np.linalg.norm(r[:, None] - r[None], axis=-1)[iu]
    enn = float(((z[:, None] * z[None])[iu] * erf(OMEGA * rr) / rr).sum())
    return j + v, float(np.vdot(d, 0.5 * j + v)) + enn


@pytest.mark.parametrize("name", ["alkane_2", "alkane_4"])
def test_matches_the_python_prototype(name):
    ref = REF[name]
    mol, _, ints = _system(name)
    d = _hcore_density(ints)
    g = ints.grid_lr_coulomb(
        REF["omega"], REF["h"], margin=REF["margin"], eps=REF["eps"]
    )
    assert g.shape == tuple(ref["shape"])
    np.testing.assert_allclose(g.origin, ref["origin"], atol=1e-12, rtol=0)
    m, e = g.build(d)
    assert abs(e - ref["E"]) < 1e-10
    np.testing.assert_array_equal(m, m.T)
    if "M_upper" in ref:
        np.testing.assert_allclose(
            m[np.triu_indices(ref["nao"])], ref["M_upper"], atol=3e-10, rtol=0
        )
    else:
        np.testing.assert_allclose(np.diag(m), ref["M_diag"], atol=3e-10, rtol=0)
        np.testing.assert_allclose(m[0], ref["M_row0"], atol=3e-10, rtol=0)
        assert abs(np.linalg.norm(m) - ref["M_fro"]) < 1e-8


def test_converges_to_the_exact_long_range_terms(tmp_path):
    mol, _, ints = _system("alkane_2")
    d = _hcore_density(ints)
    m_ref, e_ref = _exact_lr(mol, ints, d, tmp_path)
    errors = []
    for h, bar in [(1.5, 1e-4), (1.2, 1e-6), (1.0, 2e-9)]:
        m, e = ints.grid_lr_coulomb(OMEGA, h).build(d)
        de, dm = abs(e - e_ref), float(np.abs(m - m_ref).max())
        assert de < bar and dm < bar, (h, de, dm)
        errors.append(de)
    assert errors == sorted(errors, reverse=True)


def test_attributes_provenance_and_refusals():
    _, _, ints = _system("alkane_2")
    g = ints.grid_lr_coulomb(0.15, 2.0, margin=8.0)
    assert g.nao == ints.nao
    assert (g.omega, g.h, g.eps) == (0.15, 2.0, 1e-11)
    assert g.beta == pytest.approx(math.sqrt(2) * (1 + math.sqrt(2)) * 0.15**2)
    assert 2 / g.beta + 1 / g.wr**2 == pytest.approx(1 / 0.15**2)
    assert all(p >= 2 * n for p, n in zip(g.padded_shape, g.shape))
    assert g.n_pairs > 0 and g.memory_bytes > 0
    assert "GridLrCoulomb" in repr(g)
    (use,) = [u for u in ints.provenance()["uses"] if u["block"] == "grid_lr_coulomb"]
    assert use["approximations"][0]["name"] == "grid"

    for kw in [
        dict(omega=0.0, h=1.0),
        dict(omega=-0.3, h=1.0),
        dict(omega=float("nan"), h=1.0),
        dict(omega=float("inf"), h=1.0),
        dict(omega=0.3, h=0.0),
        dict(omega=0.3, h=float("nan")),
        dict(omega=0.3, h=1.0, margin=-1.0),
        dict(omega=0.3, h=1.0, eps=0.0),
        dict(omega=0.3, h=1e-20),
        dict(omega=0.3, h=1e110),
        dict(omega=1e155, h=1.0),
        dict(omega=1e-155, h=1.0),
        dict(omega=1e110, h=1.0, margin=0.0),
    ]:
        with pytest.raises(ferric.InputError, match="grid long-range"):
            ints.grid_lr_coulomb(**kw)

    with pytest.raises(ferric.MemoryBudgetError):
        ints.grid_lr_coulomb(0.3, 1.0, memory_budget_gb=1e-6)

    d = _hcore_density(ints)
    bad = d.copy()
    bad[0, 1] += 1e-3
    with pytest.raises(Exception, match="symmetric"):
        g.build(bad)
    with pytest.raises(Exception, match="shape"):
        g.build(d[:-1, :-1])
