"""Checks of the parity runner. Run: python3 -m unittest discover -s tools"""

import filecmp
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import compare

HERE = Path(__file__).resolve().parent


def row(code, energy, returncode=0, method="rhf"):
    return {
        "method": method,
        "system": "h2o",
        "code": code,
        "energy": energy,
        "returncode": returncode,
        "seconds": 1.0,
    }


def rows(**changed):
    out = {c: row(c, -76.0) for c in compare.CODES}
    for code, kw in changed.items():
        out[code] = row(code, **kw)
    return list(out.values())


class Failures(unittest.TestCase):
    def test_agreement_passes(self):
        self.assertEqual(compare.failures(rows(psi4={"energy": -76.0000009})), [])

    def test_over_threshold_fails(self):
        (msg,) = compare.failures(rows(nwchem={"energy": -76.0000011}))
        self.assertIn("nwchem", msg)

    def test_threshold_follows_the_method(self):
        both = [
            row("ferric", -76.0, method="pbe0"),
            row("psi4", -76.00001, method="pbe0"),
        ]
        self.assertEqual(compare.failures(both), [])

    def test_crash_and_missing_energy_fail(self):
        bad = rows(pyscf={"energy": -76.0, "returncode": 1}, psi4={"energy": None})
        self.assertEqual(len(compare.failures(bad)), 2)

    def test_missing_ferric_reference_fails(self):
        self.assertTrue(compare.failures(rows(ferric={"energy": None})))


class Inputs(unittest.TestCase):
    def test_every_job_has_a_committed_input(self):
        root = HERE.parent / "inputs"
        for method, system, code in compare.jobs():
            self.assertTrue(compare.input_path(root, method, system, code).is_file())

    def test_committed_inputs_match_the_generator(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, str(HERE / "gen_inputs.py"), tmp],
                check=True,
                capture_output=True,
            )
            for new in Path(tmp).rglob("*"):
                if new.is_file():
                    old = HERE.parent / "inputs" / new.relative_to(tmp)
                    self.assertTrue(old.is_file(), str(old))
                    self.assertTrue(filecmp.cmp(new, old, shallow=False), str(old))


if __name__ == "__main__":
    unittest.main()
