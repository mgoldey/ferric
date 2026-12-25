"""`df_j_aux` / `df_k_aux` given a `BasisSet` object: a custom fitting basis.

The SCF config carries the fitting basis itself (`ferric_scf::FitBasis`), not
its name, so a set the caller built (`BasisSet.from_bse_json`) fits the SCF,
the reference file and every later stage exactly like a bundled one.

Anchors:

1. SAME AS THE NAME: `BasisSet.bundled(JK)` is the bundled set, so the run is
   bit-identical to passing the name.
2. CONTENT, NOT NAME: the full set re-read from JSON under another name fits
   to the same energy (the fit depends on the shells only).
3. ROUTE REACHED: a trimmed set (oxygen's g shell dropped, 113 -> 104
   functions on water) moves the energy off the full-set energy by more than
   noise (MEASURED +2.1e-5 Eh on water / cc-pVDZ) while staying within 1e-3
   Eh of the exact four-centre energy (it is still a fit of the same
   Hamiltonian).
4. IDENTITY: a reference file saved with the trimmed set is read back by a
   call with the same set (rebuilt from the same JSON) and refused by the
   full set, by the name, and by exact J/K.
5. EARLY REFUSAL: an unknown name is a ValueError and a non-basis object is a
   TypeError, both before any SCF.

Artifact hypotheses: an object accepted but replaced by the default aux makes
anchor 3's difference exactly zero; an object fitted in the SCF but recorded
under its plain name in the reference identity makes anchor 4's refusal of the
full set pass silently.
"""

from __future__ import annotations

import json

import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

WATER = "3\n\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n"
JK = "def2-universal-jkfit"
ELEMENTS = (1, 8)


def _mol():
    return ferric.Molecule.from_xyz_string(WATER, charge=0, multiplicity=1)


def _shell(ang, exps, coefs):
    return {
        "function_type": "gto_spherical",
        "angular_momentum": [ang],
        "exponents": [repr(float(e)) for e in exps],
        "coefficients": [[repr(float(c)) for c in coefs]],
    }


def _jk_json(path, name, lmax=None):
    """def2-universal-jkfit for H and O as BSE JSON, optionally without the
    shells above angular momentum `lmax`."""
    full = ferric.BasisSet.bundled(JK)
    elements = {
        str(z): {
            "electron_shells": [
                _shell(ang, e, c)
                for ang, _pure, e, c in full.shells(z)
                if lmax is None or ang <= lmax
            ]
        }
        for z in ELEMENTS
    }
    path.write_text(json.dumps({"name": name, "elements": elements}))
    return ferric.BasisSet.from_bse_json(str(path))


@pytest.fixture(scope="module")
def setup():
    return _mol(), ferric.BasisSet.bundled("cc-pvdz")


@pytest.fixture(scope="module")
def e_named(setup):
    return ferric.run_rhf(*setup, df_j_aux=JK, df_k_aux=JK).energy


@pytest.fixture
def trimmed(tmp_path):
    return _jk_json(tmp_path / "trimmed.json", "jk-trimmed", lmax=3)


def test_bundled_object_is_the_name(setup, e_named):
    aux = ferric.BasisSet.bundled(JK)
    r = ferric.run_rhf(*setup, df_j_aux=aux, df_k_aux=aux)
    assert r.energy == e_named


def test_bundled_object_in_run_dft_is_the_name(setup):
    aux = ferric.BasisSet.bundled(JK)
    by_name = ferric.run_dft(*setup, "PBE0", df_j_aux=JK, df_k_aux=JK)
    by_object = ferric.run_dft(*setup, "PBE0", df_j_aux=aux, df_k_aux=aux)
    assert by_object.energy == by_name.energy


def test_a_full_copy_under_another_name_fits_the_same(setup, e_named, tmp_path):
    copy = _jk_json(tmp_path / "copy.json", "my-jkfit")
    r = ferric.run_rhf(*setup, df_j_aux=copy, df_k_aux=copy)
    assert abs(r.energy - e_named) < 1e-10


def test_a_trimmed_set_is_the_fit_used(setup, e_named, trimmed):
    full = ferric.BasisSet.bundled(JK)
    mol = setup[0]
    assert trimmed.n_functions(mol) < full.n_functions(mol)
    r = ferric.run_rhf(*setup, df_j_aux=trimmed, df_k_aux=trimmed)
    exact = ferric.run_rhf(*setup).energy
    # a different fit: measurably off the full set, still a fit of the
    # same Hamiltonian
    assert abs(r.energy - e_named) > 1e-6
    assert abs(r.energy - exact) < 1e-3
    # J and K can differ: only RI-K trimmed
    k_only = ferric.run_rhf(*setup, df_j_aux=JK, df_k_aux=trimmed).energy
    assert k_only not in (r.energy, e_named)


def test_a_reference_file_records_the_custom_set(setup, trimmed, tmp_path):
    mol, obs = setup
    ri = ferric.BasisSet.bundled("cc-pvdz-ri")
    path = str(tmp_path / "custom.ref")
    kw = {"method": "cohsex", "read_reference_other_build": True}
    first = ferric.run_gw(
        mol,
        obs,
        ri,
        method="cohsex",
        save_reference=path,
        df_j_aux=trimmed,
        df_k_aux=trimmed,
    )
    rebuilt = _jk_json(tmp_path / "again.json", "jk-trimmed", lmax=3)
    again = ferric.run_gw(
        mol, obs, ri, read_reference=path, df_j_aux=rebuilt, df_k_aux=rebuilt, **kw
    )
    assert again.ref_energy == first.ref_energy
    assert list(again.eps_qp) == list(first.eps_qp)
    full = ferric.BasisSet.bundled(JK)
    for other in (
        {},
        {"df_j_aux": JK, "df_k_aux": JK},
        {"df_j_aux": full, "df_k_aux": full},
        {"df_j_aux": trimmed, "df_k_aux": JK},
    ):
        with pytest.raises(ValueError):
            ferric.run_gw(mol, obs, ri, read_reference=path, **kw, **other)


def test_an_unknown_name_and_a_wrong_type_are_refused(setup):
    with pytest.raises(ValueError, match="no-such-jkfit"):
        ferric.run_rhf(*setup, df_j_aux="no-such-jkfit")
    with pytest.raises(TypeError, match="BasisSet"):
        ferric.run_rhf(*setup, df_k_aux=3)
