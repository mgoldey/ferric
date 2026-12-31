"""The occupied localization of the local methods: at eps = 0 every scheme
gives the same energy; at a finite eps it chooses which amplitudes survive."""

import numpy as np
import pytest

import ferric

XYZ = """6

O 0.000 0.000 0.000
H 0.000 -0.757 0.587
H 0.000 0.757 0.587
O 0.000 0.000 3.000
H 0.000 -0.757 3.587
H 0.000 0.757 3.587
"""
SCHEMES = ["boys", "pipek-mezey", "pipek-mezey-lowdin", "ibo", "cholesky"]
LOCAL = "amplitude-threshold"


def inputs():
    mol = ferric.Molecule.from_xyz_string(XYZ)
    obs = ferric.BasisSet.bundled("sto-3g")
    aux = ferric.BasisSet.bundled("def2-universal-jkfit")
    return mol, obs, aux


RUNNERS = {
    "rimp2": lambda *a, **k: ferric.run_rimp2(*a, **k).total_energy,
    "drpa": lambda *a, **k: ferric.run_drpa(*a, **k)["total_energy"],
    "linlccd": lambda *a, **k: ferric.run_linlccd(*a, **k)["total_energy"],
}


@pytest.mark.parametrize("method", RUNNERS)
def test_no_scheme_changes_the_energy_at_eps_zero(method):
    mol, obs, aux = inputs()
    energies = [
        RUNNERS[method](mol, obs, aux, local=LOCAL, eps=0.0, localization=name)
        for name in SCHEMES
    ]
    assert energies == pytest.approx([energies[0]] * len(SCHEMES), abs=2e-7)


def test_the_scheme_changes_which_amplitudes_are_kept():
    mol, obs, aux = inputs()
    kept = {
        name: ferric.run_rimp2(
            mol, obs, aux, local=LOCAL, eps=1e-3, localization=name
        ).local["keep_fraction"]
        for name in SCHEMES
    }
    assert len(set(kept.values())) == len(SCHEMES), kept


def _drpa(mol, obs, aux, **k):
    return ferric.run_drpa(mol, obs, aux, local=LOCAL, eps=1e-3, **k)


def _linlccd(mol, obs, aux, **k):
    return ferric.run_linlccd(mol, obs, aux, local=LOCAL, eps=1e-3, **k)


def _scan(mol, obs, aux, **k):
    return ferric.run_drpa_scan(mol, obs, aux, [1e-3], **k)[0]


def _opmp3(mol, obs, aux, **k):
    # sto-3g leaves the Pade denominator of OP-MP3 singular on this system
    obs = ferric.BasisSet.bundled("cc-pvdz")
    res = ferric.run_opmp3(mol, obs, auxbasis=aux, local=LOCAL, eps=1e-3, **k)
    return {"certificate": res.certificate, "e_corr": res.correlation["mp3"]}


@pytest.mark.parametrize("run", [_drpa, _linlccd, _scan, _opmp3])
def test_every_entry_point_passes_the_scheme_on(run):
    mol, obs, aux = inputs()
    boys, ibo = run(mol, obs, aux), run(mol, obs, aux, localization="ibo")
    assert abs(boys["e_corr"] - ibo["e_corr"]) > 1e-9

    def maps(res):
        approx = res["certificate"]["approximations"]
        return next(a["detail"] for a in approx if a["name"] == "local-maps")

    assert "localization = ibo" in maps(ibo)
    assert "localization" not in maps(boys)


def test_the_scheme_is_recorded_and_lambda_boys_is_refused():
    mol, obs, aux = inputs()
    res = ferric.run_rimp2(mol, obs, aux, local=LOCAL, eps=1e-4, localization="ibo")
    assert res.local["localization"] == "ibo"
    assert res.local["lambda_boys"] == 0.0
    with pytest.raises(ValueError, match="lambda_boys"):
        ferric.run_rimp2(
            mol, obs, aux, local=LOCAL, eps=1e-4, localization="ibo", lambda_boys=10.0
        )
    with pytest.raises(ValueError, match="unknown localization"):
        ferric.run_rimp2(mol, obs, aux, local=LOCAL, eps=1e-4, localization="bogus")


def test_localized_spaces_takes_a_scheme_or_the_callers_orbitals():
    mol, obs, _ = inputs()
    ints = ferric.AoIntegrals(mol, obs)
    rhf = ferric.run_rhf(mol, obs)
    ibo = ferric.LocalizedSpaces(ints, rhf, localization="ibo")
    same = ferric.LocalizedSpaces(ints, rhf, c_occ=ibo.c_occ)
    np.testing.assert_allclose(same.f_oo, ibo.f_oo, atol=1e-12)
    canonical = np.asarray(rhf.mo_coefficients())[:, : ibo.n_occ]
    ferric.LocalizedSpaces(ints, rhf, c_occ=canonical)
    with pytest.raises((ValueError, RuntimeError), match="orthonormal"):
        ferric.LocalizedSpaces(ints, rhf, c_occ=2.0 * canonical)
    outside = canonical.copy()
    outside[:, 0] = np.asarray(rhf.mo_coefficients())[:, ibo.n_occ]
    with pytest.raises((ValueError, RuntimeError), match="occupied space"):
        ferric.LocalizedSpaces(ints, rhf, c_occ=outside)
    with pytest.raises(ValueError, match="not both"):
        ferric.LocalizedSpaces(ints, rhf, localization="ibo", c_occ=canonical)
