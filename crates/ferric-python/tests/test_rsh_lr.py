"""`run_dft(rsh_lr_exchange=..., rsh_lr_anchor=...)`: the long-range (erf)
exchange of a range-separated hybrid by COSX, by exact LinK, or by a cheap
builder anchored to exact LinK."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

WATER = str(
    Path(__file__).resolve().parents[3] / "testdata" / "molecules" / "water.xyz"
)
XC = "HYB_GGA_XC_WB97X"
CRUDE = (20, 50)
FINE = (60, 302, "none")


@pytest.fixture(scope="module")
def setup():
    return ferric.Molecule.from_xyz(WATER), ferric.BasisSet.bundled("6-31g")


@pytest.fixture(scope="module")
def fitted(setup):
    mol, bs = setup
    return ferric.run_dft(mol, bs, XC, rsh_lr_exchange="fitted")


@pytest.fixture(scope="module")
def link(setup):
    mol, bs = setup
    return ferric.run_dft(mol, bs, XC, rsh_lr_exchange="link")


def test_fitted_names_ri_k(setup, fitted):
    mol, bs = setup
    again = ferric.run_dft(mol, bs, XC, df_k_aux="def2-universal-jkfit")
    assert again.total_energy == fitted.total_energy
    assert again.iterations == fitted.iterations
    assert fitted.rsh_lr is None
    assert again.rsh_lr is None


def test_link_moves_the_energy_by_the_long_range_fit_error(fitted, link):
    assert link.converged
    # The route changed (a silently ignored kwarg would give exactly 0); the
    # long-range band fits well, so the move is small (1.3e-10 Ha here).
    assert 0.0 < abs(link.total_energy - fitted.total_energy) < 1e-7
    rec = link.rsh_lr
    assert rec["exchange"] == "link" and not rec["anchored"]
    assert rec["exact_builds"] == link.iterations
    assert rec["cheap_builds"] == 0


def test_cosx_agrees_with_exact_within_grid_error(setup, link):
    mol, bs = setup
    crude = ferric.run_dft(mol, bs, XC, rsh_lr_exchange="cosx", cosx_grid=CRUDE)
    fine = ferric.run_dft(mol, bs, XC, rsh_lr_exchange="cosx", cosx_grid=FINE)
    assert crude.converged and fine.converged
    assert crude.rsh_lr["exchange"] == "cosx"
    assert crude.rsh_lr["exact_builds"] == 0
    e_crude = abs(crude.total_energy - link.total_energy)
    e_fine = abs(fine.total_energy - link.total_energy)
    assert e_crude < 5e-3
    # A finer grid approaches the exact long-range exchange.
    assert e_fine < e_crude
    assert e_fine < 1e-4


@pytest.mark.parametrize("cheap", ["cosx", "fitted"])
def test_anchored_matches_exact_every_iteration(setup, link, cheap):
    mol, bs = setup
    kw = {"cosx_grid": CRUDE} if cheap == "cosx" else {}
    res = ferric.run_dft(mol, bs, XC, rsh_lr_exchange=cheap, rsh_lr_anchor="link", **kw)
    assert res.converged
    rec = res.rsh_lr
    assert rec["anchored"] and rec["exchange"] == cheap
    # One anchor, one verification at the converged density.
    assert rec["exact_builds"] == 2
    assert rec["anchors"] == 2
    assert rec["failed_verifications"] == 0
    # The same SCF criteria as the exact-every-iteration run.
    assert abs(res.total_energy - link.total_energy) < 1e-8


def test_anchor_threshold_is_read(setup, link):
    mol, bs = setup
    res = ferric.run_dft(
        mol,
        bs,
        XC,
        rsh_lr_exchange="cosx",
        cosx_grid=CRUDE,
        rsh_lr_anchor="link",
        rsh_lr_anchor_threshold=1e-4,
    )
    assert res.converged
    assert abs(res.total_energy - link.total_energy) < 1e-8


def test_anchored_density_matches_exact(setup, link):
    mol, bs = setup
    res = ferric.run_dft(
        mol, bs, XC, rsh_lr_exchange="cosx", cosx_grid=CRUDE, rsh_lr_anchor="link"
    )
    assert np.max(np.abs(np.asarray(res.density()) - np.asarray(link.density()))) < 1e-5


def test_bad_values_raise(setup):
    mol, bs = setup
    with pytest.raises(ValueError, match="rsh_lr_exchange"):
        ferric.run_dft(mol, bs, XC, rsh_lr_exchange="exact")
    with pytest.raises(ValueError, match="rsh_lr_anchor"):
        ferric.run_dft(mol, bs, XC, rsh_lr_anchor="cosx")
    with pytest.raises(ValueError, match="rsh_lr_anchor_threshold"):
        ferric.run_dft(mol, bs, XC, rsh_lr_anchor_threshold=1e-4)
    with pytest.raises(ValueError, match="rsh_lr_anchor_threshold"):
        ferric.run_dft(mol, bs, XC, rsh_lr_anchor="link", rsh_lr_anchor_threshold=0.0)
    with pytest.raises(ValueError, match="nothing to anchor"):
        ferric.run_dft(mol, bs, XC, rsh_lr_exchange="link", rsh_lr_anchor="link")


@pytest.mark.parametrize(
    "kw",
    [
        {"rsh_lr_exchange": "cosx"},
        {"rsh_lr_exchange": "link"},
        {"rsh_lr_anchor": "link"},
    ],
)
def test_unsupported_combinations_raise(setup, kw):
    mol, bs = setup
    with pytest.raises(ValueError, match="with_gradient"):
        ferric.run_dft(mol, bs, XC, with_gradient=True, **kw)
    with pytest.raises(ValueError, match="rsh_lr"):
        ferric.run_dft(mol, bs, XC, symmetry=True, **kw)
    with pytest.raises(ValueError, match="rsh_lr"):
        ferric.run_dft(mol, bs, XC, stability_descent=True, **kw)


@pytest.mark.parametrize("k_builder", [None, "cosx"])
def test_final_pass_is_refused_with_lr_cosx(setup, k_builder):
    # A range-separated functional does not use k_builder, so k_builder="cosx"
    # must not make the final-pass keywords look read.
    mol, bs = setup
    kb = {} if k_builder is None else {"k_builder": k_builder}
    for kw in [{"cosx_final_pass": True}, {"cosx_final_grid": (50, 194)}]:
        with pytest.raises(ValueError, match="final"):
            ferric.run_dft(mol, bs, XC, rsh_lr_exchange="cosx", **kb, **kw)


def test_no_effect_without_a_range_separated_functional(setup):
    mol, bs = setup
    plain = ferric.run_dft(mol, bs, "PBE0")
    lr = ferric.run_dft(mol, bs, "PBE0", rsh_lr_exchange="cosx", rsh_lr_anchor="link")
    assert lr.total_energy == plain.total_energy
    assert lr.rsh_lr is None


def test_fock_hook_adds_to_the_anchored_route(setup, link):
    # A constant-shift hook (E = lam tr(D S), V = lam S) moves the energy by
    # lam N on the anchored route as on any other.
    mol, bs = setup
    lam = 1e-3
    s = np.asarray(ferric.AoIntegrals(mol, bs).overlap())
    calls = []

    def hook(d):
        calls.append(1)
        return lam * float(np.sum(d * s)), lam * s

    res = ferric.run_dft(
        mol,
        bs,
        XC,
        rsh_lr_exchange="cosx",
        cosx_grid=CRUDE,
        rsh_lr_anchor="link",
        fock_hook=hook,
    )
    assert res.converged and calls
    assert res.rsh_lr["exact_builds"] == 2
    assert abs(res.total_energy - (link.total_energy + lam * 10)) < 1e-8


@pytest.mark.parametrize("sr", ["fitted", "link"])
def test_certificate_names_the_short_range_route(setup, sr):
    # The long-range record must not call an exact short-range band fitted.
    mol, bs = setup
    res = ferric.run_dft(
        mol, bs, XC, rsh_lr_exchange="cosx", cosx_grid=CRUDE, rsh_sr_exchange=sr
    )
    cert = str(res.certificate)
    assert "long-range exchange by COSX" in cert, cert
    if sr == "link":
        assert "short range by exact erfc LinK" in cert, cert
        assert "short range fitted" not in cert, cert
    else:
        assert "short range fitted (aux" in cert, cert


def test_to_dict_writes_the_route_record(fitted, link):
    """`rsh_lr` is serialized in full when a non-default route ran, and
    as null for the default one."""
    import json

    import ferric.serialize as fs

    assert fs.to_dict(fitted)["rsh_lr"] is None
    d = fs.to_dict(link)
    assert d["rsh_lr"] == link.rsh_lr
    assert json.loads(fs.to_json(link))["rsh_lr"] == link.rsh_lr
