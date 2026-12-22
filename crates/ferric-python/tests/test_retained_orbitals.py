"""The SCF results say how many orbitals were kept and functions dropped."""

import json
from pathlib import Path

import ferric
import pytest

CC_PVDZ = (
    Path(__file__).resolve().parents[3]
    / "crates/ferric-core/src/basis/bundled/cc-pvdz.json"
)
HYDROGENS = "H 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n"


@pytest.fixture
def doubled(tmp_path):
    """cc-pVDZ with the hydrogen p shell entered twice: three exact copies on
    every hydrogen."""
    data = json.loads(CC_PVDZ.read_text())
    shells = data["elements"]["1"]["electron_shells"]
    shells.append(next(s for s in shells if s["angular_momentum"] == [1]))
    path = tmp_path / "doubled.json"
    path.write_text(json.dumps(data))
    return ferric.BasisSet.from_bse_json(str(path))


def _run(kind, basis):
    heavy, mult = ("N", 2) if kind in ("run_uhf", "run_rohf") else ("O", 1)
    mol = ferric.Molecule.from_xyz_string(
        f"3\n\n{heavy} 0 0 0.117790\n{HYDROGENS}", 0, mult
    )
    kwargs = {"functional": "PBE"} if kind == "run_dft" else {}
    return getattr(ferric, kind)(mol, basis, **kwargs)


def _lindep(result):
    entries = result.certificate["approximations"]
    return [a["detail"] for a in entries if a["name"] == "lindep"]


@pytest.mark.parametrize("kind", ["run_rhf", "run_uhf", "run_rohf", "run_dft"])
def test_retained_and_dropped_counts(kind, doubled):
    plain = _run(kind, ferric.BasisSet.bundled("cc-pvdz"))
    assert (plain.n_retained, plain.n_dropped) == (24, 0)
    assert _lindep(plain) == []

    dup = _run(kind, doubled)
    assert (dup.n_retained, dup.n_dropped) == (24, 6)
    (detail,) = _lindep(dup)
    assert detail.startswith("6 of 30 basis functions dropped")


def test_orbital_spaces_split_the_retained_orbitals(doubled):
    plain, dup = (
        _run("run_rhf", b) for b in (ferric.BasisSet.bundled("cc-pvdz"), doubled)
    )
    mol = ferric.Molecule.from_xyz_string(f"3\n\nO 0 0 0.117790\n{HYDROGENS}", 0, 1)
    want = {
        "frozen": (0, 1),
        "active_occupied": (1, 5),
        "all_occupied": (0, 5),
        "virtuals": (5, 24),
    }
    for scf in (plain, dup):
        assert ferric.orbital_spaces(mol, scf.mo_coefficients(), frozen_core=1) == [
            want
        ]
    with pytest.raises(ValueError, match="freezes all 5"):
        ferric.orbital_spaces(mol, dup.mo_coefficients(), frozen_core=5)


def test_orbital_spaces_of_two_spins(doubled):
    mol = ferric.Molecule.from_xyz_string(f"3\n\nN 0 0 0.117790\n{HYDROGENS}", 0, 2)
    scf = _run("run_uhf", doubled)
    c = (scf.mo_coefficients_alpha(), scf.mo_coefficients_beta())
    alpha, beta = ferric.orbital_spaces(mol, *c, frozen_core=1)
    assert (alpha["active_occupied"], alpha["virtuals"]) == ((1, 5), (5, 24))
    assert (beta["active_occupied"], beta["virtuals"]) == ((1, 4), (4, 24))
    with pytest.raises(ValueError, match="even"):
        ferric.orbital_spaces(mol, c[0])
