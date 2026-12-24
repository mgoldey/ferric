"""run_tddft(solvent=...): IEF-PCM in the reference SCF and in the response.

The roots are validated against PySCF `TDSCFWithSolvent` on PySCF's own
cavity in crates/ferric-tddft/tests/validation_tddft_pcm.rs. The binding
builds ferric's own cavity (110 points per sphere, point probes), so this
file compares the solvent SHIFT of the roots (solvated minus vacuum, each
code against its own vacuum) to the shift in the same reference JSON
(testdata/reference/validation/tddft_pcm/), with the Rust native-cavity bar:
`SHIFT_ABS_EV + SHIFT_REL * |shift|` per root. Measured: formaldehyde
B3LYP, 5.8e-4 eV at most.

Mutation checks on the binding (src/tddft.rs; applied and reverted,
2026-11-27), each failing `test_solvent_shift_matches_pyscf`: the PCM
config dropped from the reference SCF (`scf_cfg.pcm = None`; shift off by
up to 0.32 eV), the default path run as equilibrium (0.20 eV), and the
response term dropped (`pcm: None` in `TddftConfig`; 0.15 eV).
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
SHIFT_ABS_EV = 5e-3
SHIFT_REL = 0.10
N = 5
# The reference's grid and reference-SCF fit (validation_tddft_pcm.rs).
MATCHED = dict(
    grid_radial=75,
    grid_angular=110,
    grid_prune="none",
    grid_weight_cut=0,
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


@pytest.mark.parametrize("mode", ["nonequilibrium", "equilibrium"])
def test_solvent_shift_matches_pyscf(formaldehyde, mode):
    ref, mol, bs, aux = formaldehyde
    case = ref["cases"]["B3LYP"]
    kw = dict(functional="B3LYP", method="tda", **MATCHED)
    vac = ev(ferric.run_tddft(mol, bs, aux, **kw))
    sol = ferric.run_tddft(mol, bs, aux, solvent="water", pcm_solvation=mode, **kw)
    got = ev(sol) - vac
    want = tda(case[mode]) - tda(case["vacuum"])
    bar = SHIFT_ABS_EV + SHIFT_REL * np.abs(want)
    assert np.all(np.abs(got - want) < bar), (got, want)
    assert sol.pcm_solvation == mode
    assert sol.pcm_epsilon == 78.4
    want_eps = ref["pcm"]["eps_optical"] if mode == "nonequilibrium" else 78.4
    assert abs(sol.pcm_epsilon_response - want_eps) < 1e-12
    approx = {a["name"]: a["detail"] for a in sol.certificate["approximations"]}
    assert mode in approx["pcm-response"], approx["pcm-response"]


def test_numeric_solvent_with_optical_dielectric_is_the_named_solvent(formaldehyde):
    _, mol, bs, aux = formaldehyde
    kw = dict(functional=None, method="tda", n_roots=3, solver="davidson")
    named = ferric.run_tddft(mol, bs, aux, solvent="water", **kw)
    numeric = ferric.run_tddft(
        mol, bs, aux, solvent=78.4, pcm_eps_optical=1.3328**2, **kw
    )
    assert np.array_equal(ev(named), ev(numeric))


def test_triplets_record_no_kernel_term(formaldehyde):
    _, mol, bs, aux = formaldehyde
    r = ferric.run_tddft(
        mol, bs, aux, solvent="water", spin="triplet", n_roots=3, solver="davidson"
    )
    approx = {a["name"]: a["detail"] for a in r.certificate["approximations"]}
    assert "no kernel term" in approx["pcm-response"]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(solvent=78.4), "pcm_eps_optical"),
        (
            dict(solvent="water", pcm_solvation="equilibrium", pcm_eps_optical=1.8),
            "equilibrium",
        ),
        (dict(pcm_eps_optical=1.8), "set solvent"),
        (dict(pcm_lebedev_order=110), "set solvent"),
        (dict(solvent="water", pcm_solvation="fast"), "pcm_solvation"),
        (dict(solvent=4.0, pcm_eps_optical=5.0), "exceeds"),
        (dict(solvent=78.4, pcm_eps_optical=1.0), "optical dielectric"),
        (dict(solvent="watr"), "not recognised"),
    ],
)
def test_bad_solvent_kwargs_are_value_errors(formaldehyde, kwargs, match):
    _, mol, bs, aux = formaldehyde
    with pytest.raises(ValueError, match=match):
        ferric.run_tddft(mol, bs, aux, n_roots=1, **kwargs)
