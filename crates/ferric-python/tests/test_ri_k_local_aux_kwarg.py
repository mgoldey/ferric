"""The ``ri_k_local_aux`` keyword of the molecular SCF entry points.

It sets ``RhfConfig::ri_k_local_aux`` (the CLI's ``[scf] ri_k_local_aux``):
beside a ``ri_k_local`` tolerance, fit each group of density vectors with
nearby auxiliary functions only. The K-level checks are the Rust tests in
``crates/ferric-scf/tests/dfk_nearby_aux.rs``; here the keyword is taken by
every entry point, needs a tolerance, and leaves a molecule too small for it
to pay on the route it had.
"""

from __future__ import annotations

import os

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


def test_a_small_molecule_keeps_its_route():
    local = run("run_rhf", ri_k_local=1e-6)
    assert run("run_rhf", ri_k_local=1e-6, ri_k_local_aux=True) == local
