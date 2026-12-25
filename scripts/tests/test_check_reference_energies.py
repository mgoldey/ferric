"""check_reference_energies.py refuses a total energy of another molecule."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_reference_energies as ref

NA4 = "4\\nNa4\\nNa 0 0 0\\nNa 0 0 3.6\\nNa 0 3.1 1.8\\nNa 0 -3.1 1.8\\n"


@pytest.fixture
def check(tmp_path, capsys):
    """Run the script on a tree holding one file."""

    def run(text, name="crates/ferric-x/tests/t.rs"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return ref.main(["--root", str(tmp_path)]), capsys.readouterr().out

    return run


def rust_test(energy, xyz=NA4, before=""):
    return f"""
{before}
#[test]
fn it_converges() {{
    let mol = Molecule::parse_xyz("{xyz}", 0, 1).unwrap();
    assert!((energy(&mol) - ({energy})).abs() < 1e-6);
}}
"""


def test_the_wrong_na4_energy_is_refused(check):
    # ferric's own failed SCF, once stored as the RHF/aug-cc-pVTZ reference.
    code, out = check(rust_test("-774.894064"))
    assert code == 1
    assert "crates/ferric-x/tests/t.rs:6: it_converges: -774.894064" in out


def test_the_right_na4_energy_passes(check):
    assert check(rust_test("-647.4350256060"))[0] == 0


def test_a_test_module_inside_src_is_read(check):
    text = "#[cfg(test)]\nmod tests {" + rust_test("-774.894064") + "}"
    assert check(text, "crates/ferric-x/src/lib.rs")[0] == 1


def test_numbers_that_are_no_total_energy_pass(check):
    # An orbital energy, and an energy in a comment.
    assert check(rust_test("-40.478", before="// was -774.894064"))[0] == 0


def test_a_dimer_and_its_monomer_pass(check):
    water = "3\\n\\nO 0 0 0\\nH 0 0.76 0.59\\nH 0 -0.76 0.59\\n"
    assert check(rust_test("-76.026768", water))[0] == 0
    assert check(rust_test("-152.062536", water))[0] == 0


def test_an_effective_core_potential_is_skipped(check):
    zinc = "1\\n\\nZn 0 0 0\\n"
    assert check(rust_test("-1200.123456", zinc))[0] == 1
    in_the_test = rust_test("-1200.123456", zinc).replace("energy(", "energy_ecp(")
    assert check(in_the_test)[0] == 0


def test_a_stored_file_is_read(check):
    row = {"atom": "O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59", "e_tot": -76.026768}
    name = "testdata/reference/water.json"
    assert check(json.dumps({"rows": [row]}), name)[0] == 0
    row["e_tot"] = -57.0
    code, out = check(json.dumps({"rows": [row]}), name)
    assert code == 1 and "/rows/0/e_tot: -57.0" in out


def test_a_python_test_is_read(check):
    text = (
        "def test_na4():\n"
        "    mol = molecule('Na 0 0 0; Na 0 0 3.6; Na 0 3.1 1.8; Na 0 -3.1 1.8')\n"
        "    assert abs(energy(mol) - -774.894064) < 1e-6\n"
    )
    assert check(text, "crates/ferric-python/tests/test_x.py")[0] == 1
