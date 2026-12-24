"""run_tddft(point_charges=, smeared_charges=): the binding's electrostatic embedding.

The numbers are validated against PySCF `qmmm.mm_charge` in
crates/ferric-tddft/tests/validation_tddft_embedded.rs; this file pins that the
kwargs reach the reference SCF through the binding, with the same reference
JSON (testdata/reference/validation/tddft_embedded/).

Bars: `TOL_EV = 2e-5` eV is the Rust test's bar (SCF convergence of the two
codes; the grid, the RI-JK reference SCF in f64 and the response RI are
matched by the kwargs below). The HF case below leaves J and K exact while
the reference fits them over def2-universal-jkfit, so for HF only the field-induced shift is compared, to `HF_SHIFT_TOL_EV`: the
RI-JK error of the roots themselves (3.8e-4 eV on water) cancels in the shift
to 1.5e-5 eV or less on the cases below.

Mutation checks on the binding (src/tddft.rs; applied and reverted,
2026-11-26), each failing `test_ks_roots_match_pyscf_mm_charge` (water,
B3LYP, TDA): the kwargs dropped from the reference SCF, 0.20 to 0.43 eV;
point-charge coordinates read as Angstrom (scaled to Bohr), 0.32 eV; smeared
charges passed as point charges, 1.2e-2 eV.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")
from ferric.units import BOHR_TO_ANGSTROM  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REFS = ROOT / "testdata" / "reference" / "validation" / "tddft_embedded"
HARTREE_TO_EV = 27.211386245988
TOL_EV = 2e-5
HF_SHIFT_TOL_EV = 5e-5
N = 5
# The reference's grid and reference-SCF fit (validation_tddft_embedded.rs).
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
)


def load(mol):
    return json.loads((REFS / f"{mol}_6-31g.json").read_text())


def charge_kwargs(field):
    if field["width_bohr"] is None:
        return {"point_charges": [tuple(c) for c in field["charges"]]}
    w = field["width_bohr"]
    return {"smeared_charges": [(*c, w) for c in field["charges"]]}


def molecule(ref):
    return ferric.Molecule.from_xyz(
        str(ROOT / ref["xyz"]), multiplicity=ref["multiplicity"]
    )


@pytest.fixture(scope="module")
def bases():
    return ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")


def ev(r):
    return np.asarray(r.excitation_energies) * HARTREE_TO_EV


@pytest.mark.parametrize("functional", [None, "PBE"])
def test_empty_and_zero_charges_are_the_vacuum_run_bit_for_bit(functional):
    water = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/water.xyz"))
    bs, aux = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    base = ferric.run_tddft(water, bs, aux, functional=functional, n_roots=4)
    for kw in (
        {"point_charges": None},
        {"point_charges": []},
        {"smeared_charges": []},
        {"point_charges": [(0.0, 0.0, 0.0, 6.0)]},
        {"smeared_charges": [(0.0, 4.0, 0.0, 0.0, 1.0)]},
    ):
        r = ferric.run_tddft(water, bs, aux, functional=functional, n_roots=4, **kw)
        assert np.array_equal(r.excitation_energies, base.excitation_energies), kw
        assert np.array_equal(r.oscillator_strengths, base.oscillator_strengths), kw


@pytest.mark.parametrize(
    "mol,functional,key",
    [
        ("water", "B3LYP", "B3LYP"),
        ("water", "HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_CAM_B3LYP"),
        ("formaldehyde", "PBE", "PBE"),
    ],
)
@pytest.mark.parametrize("fkey", ["tip3p_1", "shell_32w", "smeared_1"])
@pytest.mark.parametrize("method", ["tda", "casida"])
def test_ks_roots_match_pyscf_mm_charge(bases, mol, functional, key, fkey, method):
    ref = load(mol)
    rec = ref["cases"][key]["fields"][fkey]["singlet"]
    rec = rec["tda"] if method == "tda" else rec["casida"]
    r = ferric.run_tddft(
        molecule(ref),
        *bases,
        functional=functional,
        n_roots=N,
        method=method,
        **MATCHED,
        **charge_kwargs(ref["fields"][fkey]),
    )
    dev = np.abs(ev(r) - np.array(rec["omega_ev"][:N])).max()
    assert dev < TOL_EV, f"{mol}/{key}/{fkey}/{method}: {dev:.2e} eV"
    approx = {a["name"]: a["detail"] for a in r.certificate["approximations"]}
    n = len(ref["fields"][fkey]["charges"])
    smeared = ref["fields"][fkey]["width_bohr"] is not None
    want = f"{0 if smeared else n} point, {n if smeared else 0} smeared charge(s)"
    assert approx["scf external-potential"] == want


@pytest.mark.parametrize("fkey", ["tip3p_1", "smeared_1"])
def test_unrestricted_roots_match_pyscf_mm_charge(bases, fkey):
    ref = load("nh2")
    rec = ref["cases"]["PBE"]["fields"][fkey]["tda"]
    r = ferric.run_tddft(
        molecule(ref),
        *bases,
        functional="PBE",
        n_roots=N,
        **MATCHED,
        **charge_kwargs(ref["fields"][fkey]),
    )
    assert r.reference == "unrestricted"
    dev = np.abs(ev(r) - np.array(rec["omega_ev"][:N])).max()
    assert dev < TOL_EV, f"nh2/PBE/{fkey}: {dev:.2e} eV"


@pytest.mark.parametrize("fkey", ["tip3p_1", "shell_32w"])
def test_hf_shift_matches_pyscf_mm_charge(bases, fkey):
    ref = load("water")
    case = ref["cases"]["HF"]["fields"][fkey]
    want = np.array(case["singlet"]["tda"]["omega_ev"][:N]) - np.array(
        case["controls"]["vacuum"]["omega_ev"][:N]
    )
    mol = molecule(ref)
    vac = ferric.run_tddft(mol, *bases, n_roots=N, scf_density_conv=1e-8)
    emb = ferric.run_tddft(
        mol,
        *bases,
        n_roots=N,
        scf_density_conv=1e-8,
        **charge_kwargs(ref["fields"][fkey]),
    )
    dev = np.abs((ev(emb) - ev(vac)) - want).max()
    assert dev < HF_SHIFT_TOL_EV, f"water/HF/{fkey} shift: {dev:.2e} eV"
    # The shift itself is many bars: the field is not a no-op.
    assert np.abs(want).max() > 100 * HF_SHIFT_TOL_EV


def test_qmmm_system_charges_are_the_point_charges(bases):
    """A QmmmSystem's embedding goes in through its own accessors: the QM
    region as `mol` and `point_charges()` (Bohr), which reproduce the
    hand-built field of the same TIP3P water."""
    ref = load("water")
    field = ref["fields"]["tip3p_1"]
    qm = molecule(ref)
    bohr = BOHR_TO_ANGSTROM
    symbols = qm.symbols() + ["O", "H", "H"]
    coords = qm.coords() + [
        (x * bohr, y * bohr, z * bohr) for _, x, y, z in field["charges"]
    ]
    charges = [0.0, 0.0, 0.0] + [c[0] for c in field["charges"]]
    sys_ = ferric.QmmmSystem(symbols, coords, charges, qm_indices=[0, 1, 2])
    np.testing.assert_allclose(
        np.array(sys_.point_charges()), np.array(field["charges"]), atol=1e-12
    )
    r = ferric.run_tddft(
        sys_.qm_molecule(),
        *bases,
        functional="B3LYP",
        n_roots=N,
        **MATCHED,
        point_charges=sys_.point_charges(),
        smeared_charges=sys_.smeared_charges(),
    )
    rec = ref["cases"]["B3LYP"]["fields"]["tip3p_1"]["singlet"]["tda"]
    dev = np.abs(ev(r) - np.array(rec["omega_ev"][:N])).max()
    assert dev < TOL_EV, f"QmmmSystem route: {dev:.2e} eV"
