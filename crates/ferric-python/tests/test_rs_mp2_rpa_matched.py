"""`run_rs_mp2_rpa(local_matched_eps=...)`: formulation B with the matched
local second order (`ferric_rpa::rs_mp2_rpa_matched`).

At a zero cutoff it is the exact formulation B, a different code path
(canonical orbitals, closed denominators). At a finite cutoff the second-order
terms are rebuilt here from the Python building blocks `LocalPairs`.
"""

import math
import warnings

import ferric
import pytest

_WATER = "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
_SPLITS = [
    pytest.param({"omega_ang": 0.673}, id="erf"),
    pytest.param(
        {"attenuator": "terf", "r0": 0.73}, id="terf", marks=pytest.mark.needs_terf
    ),
]


def _args():
    return (
        ferric.Molecule.from_xyz_string(_WATER),
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def _run(**kw):
    conv = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-10}
    return ferric.run_rs_mp2_rpa(*_args(), frozen_core=1, **conv, **kw)


@pytest.mark.parametrize("split", _SPLITS)
def test_zero_cutoff_is_the_exact_formulation(split):
    exact, local = _run(**split), _run(local_matched_eps=0.0, **split)
    for name in ("e_corr", "total_energy", "e_mp2_full", "e_dmp2_lr"):
        assert abs(getattr(local, name) - getattr(exact, name)) < 1e-10, name
    assert local.e_drpa_lr == pytest.approx(exact.e_drpa_lr, abs=1e-12)
    assert exact.local is None
    info = local.local
    assert info["kept_fraction"] == 1.0 and info["pairs"] == info["pairs_total"] == 10
    # what this run does not compute is not a number
    assert math.isnan(local.e_sr_mp2) and math.isnan(local.lr.e_mp2)
    assert local.e_corr_naive is None


def test_finite_cutoff_matches_the_building_blocks():
    eps, ratio = 1e-3, 3.0
    exact = _run(omega_ang=0.673)
    got = _run(omega_ang=0.673, local_matched_eps=eps)
    assert abs(got.e_corr - exact.e_corr) > 1e-5, "the cutoff does nothing"
    assert 0.0 < got.local["kept_fraction"] < 1.0
    assert got.local["switch_ratio"] == ratio

    mol, bs, aux = _args()
    rhf = ferric.run_rhf(mol, bs, energy_conv=1e-11, density_conv=1e-10)
    sp = ferric.LocalizedSpaces(ferric.AoIntegrals(mol, bs), rhf, frozen_core=1)
    pairs = ferric.LocalPairs.from_operator(sp, aux, eps)
    c = pairs.integrals(sp, aux)
    omega = 0.673 * 0.529177210903  # Bohr^-1
    lr = pairs.integrals(sp, aux, "erf", omega)
    w = pairs.switch_weights(c, eps, ratio)

    def amplitudes(j):
        y, info = pairs.solve(j.times(w), rtol=1e-12, weights=w)
        assert info["converged"]
        return y.times(w)

    tc, tl = amplitudes(c), amplitudes(lr)
    assert got.e_mp2_full == pytest.approx(tc.dot(c.swap()) - 2 * tc.dot(c), abs=1e-9)
    assert got.e_dmp2_lr == pytest.approx(-2 * tl.dot(lr), abs=1e-9)
    assert got.e_corr == pytest.approx(
        got.e_mp2_full - got.e_dmp2_lr + exact.e_drpa_lr, abs=1e-10
    )


def test_a_switch_ratio_without_a_cutoff_warns():
    with pytest.warns(RuntimeWarning, match="no effect at eps = 0"):
        named = _run(omega_ang=0.673, local_matched_eps=0.0, local_switch_ratio=5.0)
    assert named.e_corr == pytest.approx(
        _run(omega_ang=0.673, local_matched_eps=0.0).e_corr, abs=1e-12
    )
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _run(omega_ang=0.673, local_matched_eps=0.0)
        _run(omega_ang=0.673, local_matched_eps=1e-3, local_switch_ratio=5.0)
    assert not [w for w in seen if "no effect" in str(w.message)]


def test_the_certificate_names_the_approximation():
    cert = _run(omega_ang=0.673, local_matched_eps=1e-4).certificate
    text = str(cert)
    assert "matched subtraction" in text and "1e-4" in text


@pytest.mark.parametrize(
    "kwargs, needle",
    [
        ({"local_switch_ratio": 3.0}, "local_matched_eps"),
        ({"local_matched_eps": -1e-4}, "eps"),
        ({"local_matched_eps": float("nan")}, "eps"),
        ({"local_matched_eps": 1e-4, "local_switch_ratio": 1.0}, "switch ratio"),
        ({"local_matched_eps": 1e-4, "rings": "all"}, "rings"),
        ({"local_matched_eps": 1e-4, "formulation": "coupled-rings"}, "delta-lr"),
        ({"local_matched_eps": 1e-4, "omega_ang": [0.4, 0.6]}, "one point"),
    ],
)
def test_misuse_is_a_value_error(kwargs, needle):
    with pytest.raises(ValueError, match=needle):
        ferric.run_rs_mp2_rpa(*_args(), **kwargs)


def test_an_open_shell_is_refused():
    mol = ferric.Molecule.from_xyz_string(_WATER, charge=1, multiplicity=2)
    with pytest.raises(ValueError, match="closed-shell"):
        ferric.run_rs_mp2_rpa(mol, *_args()[1:], local_matched_eps=1e-4)
