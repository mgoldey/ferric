"""The ``ri_k_local_aux`` keyword of the molecular SCF entry points.

It sets ``RhfConfig::ri_k_local_aux`` (the CLI's ``[scf] ri_k_local_aux``):
beside a ``ri_k_local`` tolerance, fit each group of density vectors with
nearby auxiliary functions only. The K-level checks are the Rust tests in
``crates/ferric-scf/tests/dfk_nearby_aux.rs``; here the keyword is taken by
every entry point, needs a tolerance, acts on a molecule of any size, and warns
where the SCF cannot use it.
"""

from __future__ import annotations

import os
import subprocess
import sys

import ferric
import pytest

WATER = "3\n\nO 0 0 0\nH 0.9572 0 0\nH -0.239987 0.926627 0\n"
FIT = {"df_j_aux": "def2-universal-jkfit", "df_k_aux": "def2-universal-jkfit"}
ENTRY = {
    "run_rhf": {},
    "run_uhf": {},
    "run_rohf": {},
    "run_dft": {"functional": "PBE0"},
    "run_uks": {"functional": "PBE0"},
    "run_roks": {"functional": "PBE0"},
}


def run(name, **kw):
    mol = ferric.Molecule.from_xyz_string(WATER)
    return getattr(ferric, name)(
        mol, ferric.BasisSet.bundled("sto-3g"), **ENTRY[name], **FIT, **kw
    ).energy


@pytest.mark.skipif(
    os.environ.get("FERRIC_RI_K_LOCAL") is not None,
    reason="FERRIC_RI_K_LOCAL sets a tolerance",
)
@pytest.mark.parametrize("name", sorted(ENTRY))
def test_it_needs_a_tolerance(name):
    with pytest.raises(ValueError, match="ri_k_local_aux"):
        run(name, ri_k_local_aux=True)


def test_false_turns_it_off_whatever_the_variable_holds(monkeypatch):
    monkeypatch.setenv("FERRIC_RI_K_LOCAL_AUX", "1")
    monkeypatch.delenv("FERRIC_RI_K_LOCAL", raising=False)
    # Left to the variable, it is on and lacks a tolerance.
    with pytest.raises(Exception, match="ri_k_local_aux"):
        run("run_rhf")
    run("run_rhf", ri_k_local_aux=False)


def _stderr_of(**kw):
    code = (
        "import sys\n"
        f"sys.path.insert(0, {os.path.dirname(__file__)!r})\n"
        "from test_ri_k_local_aux_kwarg import run\n"
        f"run('run_rhf', ri_k_local=1e-6, ri_k_local_aux=True, **{kw!r})\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return out.stderr


def test_it_acts_on_a_small_molecule_within_the_tolerance():
    dense = run("run_rhf")
    near = run("run_rhf", ri_k_local=1e-6, ri_k_local_aux=True)
    assert abs(near - dense) <= 1e-6, (near, dense)
    # Taken: a run that keeps the global fit says so.
    assert "ri_k_local_aux is set, but" not in _stderr_of()


def test_a_run_that_cannot_take_it_warns_once():
    err = _stderr_of(stability_descent=True)
    assert err.count("ri_k_local_aux is set, but") == 1, err
