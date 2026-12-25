"""SRSH-PBE(...) functional names through the Python bindings.

The functional is validated against PySCF in
crates/ferric-tddft/tests/validation_tddft_pcm.rs (check_vacuum, check_case,
check_beta_shift). This file checks that the bindings pass the name through
unchanged: the gas-phase roots of `run_tddft` on the matched grid and fit
against the same reference JSON (testdata/reference/validation/tddft_pcm/),
the response's recorded exchange coefficients, the SCF energy of `run_dft`
and `run_uks`, the solvent shift on ferric's own cavity, and the refusals.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

ROOT = Path(__file__).resolve().parents[3]
REFS = ROOT / "testdata" / "reference" / "validation" / "tddft_pcm"
HARTREE_TO_EV = 27.211386245988
SRSH = "SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)"
TOL_EV = 2e-5
SHIFT_ABS_EV = 5e-3
SHIFT_REL = 0.10
N = 5
MATCHED = dict(
    grid_radial=75,
    grid_angular=110,
    grid_prune="none",
    grid_weight_cut=0,
    grid_partition="becke",
    df_j_aux="def2-universal-jkfit",
    df_k_aux="def2-universal-jkfit",
    scf_ri_j_precision="f64",
    scf_density_conv=1e-8,
    solver="davidson",
    n_roots=N,
)


def load(mol):
    return json.loads((REFS / f"{mol}_6-31g.json").read_text())


@pytest.fixture(scope="module")
def formaldehyde():
    ref = load("formaldehyde")
    mol = ferric.Molecule.from_xyz(str(ROOT / ref["xyz"]))
    return (
        ref,
        mol,
        ferric.BasisSet.bundled("6-31g"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def ev(r):
    return np.asarray(r.excitation_energies) * HARTREE_TO_EV


def tda(rec):
    return np.asarray(rec["singlet"]["tda"]["omega_ev"][:N])


def test_vacuum_roots_match_pyscf(formaldehyde):
    ref, mol, bs, aux = formaldehyde
    r = ferric.run_tddft(mol, bs, aux, functional=SRSH, method="tda", **MATCHED)
    want = tda(ref["cases"][SRSH]["vacuum"])
    assert np.max(np.abs(ev(r) - want)) < TOL_EV, (ev(r), want)
    assert abs(r.c_hf - 0.35) < 1e-14
    assert abs(r.c_lr - 1 / 37.5) < 1e-14
    assert abs(r.omega - 0.192) < 1e-14


def test_beta_moves_the_roots_to_the_shifted_reference(formaldehyde):
    ref, mol, bs, aux = formaldehyde
    ctl = ref["cases"][SRSH]["controls"]["beta_shift"]
    r = ferric.run_tddft(mol, bs, aux, functional=ctl["name"], method="tda", **MATCHED)
    want = np.asarray(ctl["vacuum_tda_ev"][:N])
    assert np.max(np.abs(ev(r) - want)) < TOL_EV, (ev(r), want)
    assert np.max(np.abs(want - tda(ref["cases"][SRSH]["vacuum"]))) > 100 * TOL_EV


def test_solvent_shift_matches_pyscf(formaldehyde):
    ref, mol, bs, aux = formaldehyde
    case = ref["cases"][SRSH]
    kw = dict(functional=SRSH, method="tda", **MATCHED)
    vac = ev(ferric.run_tddft(mol, bs, aux, **kw))
    sol = ev(ferric.run_tddft(mol, bs, aux, solvent="water", **kw))
    got = sol - vac
    want = tda(case["nonequilibrium"]) - tda(case["vacuum"])
    bar = SHIFT_ABS_EV + SHIFT_REL * np.abs(want)
    assert np.all(np.abs(got - want) < bar), (got, want)


def test_scf_energies_carry_the_override(formaldehyde):
    ref, mol, bs, _ = formaldehyde
    kw = dict(
        grid_radial=75,
        grid_angular=110,
        grid_prune="none",
        grid_weight_cut=0,
        grid_partition="becke",
        df_j_aux="def2-universal-jkfit",
        df_k_aux="def2-universal-jkfit",
    )
    e = ferric.run_dft(mol, bs, functional=SRSH, **kw).energy
    # run_dft's default density_conv and RI-J storage differ from the
    # reference's: compare at 1e-5 Ha, far inside the beta-shift gap.
    want = ref["cases"][SRSH]["e_scf_vacuum"]
    shifted = ref["cases"][SRSH]["controls"]["beta_shift"]["e_scf_vacuum"]
    assert abs(e - want) < 1e-5, (e, want)
    assert abs(shifted - want) > 1e-4
    # A closed shell through UKS is the RKS energy.
    u = ferric.run_uks(mol, bs, functional=SRSH, **kw).energy
    assert abs(u - e) < 1e-7, (u, e)


@pytest.mark.parametrize(
    "name",
    [
        "SRSH-PBE(alpha=0.35, eps=37.5)",
        "SRSH-PBE(alpha=0.35, eps=37.5, beta=0.1, omega=0.2)",
        "SRSH-PBE(alpha=0.35, eps=0.5, omega=0.2)",
        "SRSH-PBE(alpha=0.35, eps=37.5, omega=0.2, gamma=1)",
    ],
)
def test_malformed_names_are_refused(formaldehyde, name):
    _, mol, bs, aux = formaldehyde
    with pytest.raises(ValueError, match="SRSH-PBE"):
        ferric.run_tddft(mol, bs, aux, functional=name, n_roots=1)
