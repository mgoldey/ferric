"""`df_j_aux` / `df_k_aux` on `run_gw` / `run_u_gw`: an RI-JK reference SCF.

The GW100 harness (`benchmarks/harness/examples/gw100_full.rs`) solves its
references with `RhfConfig::with_df_j_aux / with_df_k_aux("def2-universal-jkfit")`.
Before these keywords `run_gw` could neither solve that reference nor read a
reference file saved from one (the file's identity records the J/K route).

Anchors:

1. DEFAULT UNCHANGED: unset keywords leave the config untouched
   (`DfAuxKwargs::apply`), and the exact opt-out spelling gives the same
   quasiparticle energies as the default.
2. ROUTE REACHED: with RI-JK the reference energy is `run_rhf`'s / `run_uhf`'s
   RI-JK energy, and the QP energies move off the exact-J/K ones by the
   fitting error (> 1e-6 Ha, < 10 meV on water / aug-cc-pVDZ).
3. IDENTITY: a reference file saved by an RI-JK run is read back bit-identically
   by an RI-JK call and refused (ValueError) by an exact-J/K call or another
   aux.
4. EARLY REFUSAL: a name that is not a bundled basis is a ValueError before
   the SCF, and no reference file is written.

Artifact hypotheses: keywords parsed but never applied leave anchor 2's
reference energy at the exact-J/K value (1e-5 Ha off the RI-JK SCF); keywords
applied to the config but not to the file identity make anchor 3's refusal
pass silently.
"""

from __future__ import annotations

import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

WATER = "3\n\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n"
OH = "2\n\nO 0 0 0\nH 0 0 0.97\n"
JK = "def2-universal-jkfit"
EV = 27.211386245988


def _mol(xyz, charge=0, mult=1):
    return ferric.Molecule.from_xyz_string(xyz, charge=charge, multiplicity=mult)


def _bs(name):
    return ferric.BasisSet.bundled(name)


@pytest.fixture(scope="module")
def water_adz():
    return _mol(WATER), _bs("aug-cc-pvdz"), _bs("aug-cc-pvdz-ri")


@pytest.fixture(scope="module")
def gw_exact(water_adz):
    return ferric.run_gw(*water_adz)


@pytest.fixture(scope="module")
def gw_rijk(water_adz):
    return ferric.run_gw(*water_adz, df_j_aux=JK, df_k_aux=JK)


def test_exact_spelling_equals_the_default(water_adz, gw_exact):
    r = ferric.run_gw(*water_adz, df_j_aux="exact", df_k_aux="exact")
    assert r.ref_energy == gw_exact.ref_energy
    assert list(r.eps_qp) == list(gw_exact.eps_qp)


def test_rijk_reference_is_the_rijk_scf(water_adz, gw_exact, gw_rijk):
    mol, obs, _ = water_adz
    rhf = ferric.run_rhf(mol, obs, df_j_aux=JK, df_k_aux=JK)
    assert abs(gw_rijk.ref_energy - rhf.energy) < 1e-9
    assert abs(gw_rijk.ref_energy - gw_exact.ref_energy) > 1e-6
    d = abs(gw_rijk.eps_qp - gw_exact.eps_qp) * EV
    # the fitting error: measurable, a few meV at most
    assert d.max() > 1e-5 and d.max() < 0.01, d


def test_u_gw_rijk_reference_is_the_rijk_uhf():
    mol, obs, aux = _mol(OH, 0, 2), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    uhf = ferric.run_uhf(mol, obs, df_j_aux=JK, df_k_aux=JK)
    exact = ferric.run_u_gw(mol, obs, aux, method="cohsex")
    fitted = ferric.run_u_gw(mol, obs, aux, method="cohsex", df_j_aux=JK, df_k_aux=JK)
    assert abs(fitted.ref_energy - uhf.energy) < 1e-8
    assert abs(fitted.ref_energy - exact.ref_energy) > 1e-6


def test_an_rijk_reference_file_is_read_by_an_rijk_call_only(tmp_path):
    mol, obs, aux = _mol(WATER), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    path = str(tmp_path / "rijk.ref")
    kw = {"method": "cohsex", "df_j_aux": JK, "df_k_aux": JK}
    first = ferric.run_gw(mol, obs, aux, save_reference=path, **kw)
    again = ferric.run_gw(
        mol, obs, aux, read_reference=path, read_reference_other_build=True, **kw
    )
    assert again.ref_energy == first.ref_energy
    assert list(again.eps_qp) == list(first.eps_qp)
    for other in ({}, {"df_k_aux": JK}, {"df_j_aux": JK, "df_k_aux": "cc-pvdz-jkfit"}):
        with pytest.raises(ValueError):
            ferric.run_gw(
                mol,
                obs,
                aux,
                method="cohsex",
                read_reference=path,
                read_reference_other_build=True,
                **other,
            )


def test_an_rijk_open_shell_reference_file_round_trips(tmp_path):
    mol, obs, aux = _mol(OH, 0, 2), _bs("sto-3g"), _bs("cc-pvdz-ri")
    path = str(tmp_path / "rijk_u.ref")
    kw = {"method": "cohsex", "df_j_aux": JK, "df_k_aux": JK}
    first = ferric.run_u_gw(mol, obs, aux, save_reference=path, **kw)
    again = ferric.run_u_gw(
        mol, obs, aux, read_reference=path, read_reference_other_build=True, **kw
    )
    assert again.ref_energy == first.ref_energy
    with pytest.raises(ValueError):
        ferric.run_u_gw(
            mol,
            obs,
            aux,
            method="cohsex",
            read_reference=path,
            read_reference_other_build=True,
        )


@pytest.mark.parametrize("run", ["run_gw", "run_u_gw"])
@pytest.mark.parametrize("key", ["df_j_aux", "df_k_aux"])
def test_an_unknown_aux_name_is_refused_before_the_scf(tmp_path, run, key):
    mol = _mol(OH, 0, 2) if run == "run_u_gw" else _mol(WATER)
    path = tmp_path / "never.ref"
    with pytest.raises(ValueError, match="not a bundled auxiliary basis"):
        getattr(ferric, run)(
            mol,
            _bs("sto-3g"),
            _bs("cc-pvdz-ri"),
            save_reference=str(path),
            **{key: "nope"},
        )
    assert not path.exists()
