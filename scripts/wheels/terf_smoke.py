#!/usr/bin/env python3
"""Smoke test of the terf/terfc table package next to an INSTALLED ferric wheel.

    python terf_smoke.py missing    # ferric alone: the error names the install command
    python terf_smoke.py installed  # with ferric-terf-tables: a terfc job runs

Run it from a directory that holds no ferric source tree, with
FERRIC_TERF_TABLE_DIR unset (wheels.yml smoke-test, wheels-macwin.yml smoke).
Both modes run SCS-MP2(2terfc) on water through the Python module and through
the `ferric` command.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

INSTALL = 'pip install "ferric[terf]"'
# testdata/reference/validation/scs_mp2_2terfc/h2o_cc-pvdz.json (PySCF RHF plus
# an independent numpy terfc evaluation), frozen_core = 0.
WATER = (
    "3\nwater\n"
    "O   0.000000   0.000000   0.117790\n"
    "H   0.000000   0.755453  -0.471161\n"
    "H   0.000000  -0.755453  -0.471161\n"
)
REFERENCE = -76.22184390020722
TOLERANCE = 1e-7
TOML = """[molecule]
xyz = "water.xyz"

[basis]
name = "cc-pvdz"

[method]
kind = "scs-mp2-2terfc"

[scf]
jk = "exact"

[mp2]
auxbasis = "cc-pvdz-ri"
r0_bonded = 0.75
r0_nonbonded = 1.05
"""


def python_energy():
    import ferric

    return ferric.run_scs_mp2_2terfc(
        ferric.Molecule.from_xyz_string(WATER, charge=0, multiplicity=1),
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
        r0_bonded=0.75,
        r0_nonbonded=1.05,
        frozen_core=0,
        scf_jk="exact",
        scf_energy_conv=1e-10,
        scf_density_conv=1e-9,
    ).total_energy


def cli():
    """Run the job through the `ferric` console script."""
    exe = shutil.which("ferric")
    assert exe, "no `ferric` console script on PATH"
    with tempfile.TemporaryDirectory() as d:
        for name, text in (("water.xyz", WATER), ("water.toml", TOML)):
            with open(os.path.join(d, name), "w") as fh:
                fh.write(text)
        return subprocess.run(
            [exe, "water.toml"], cwd=d, capture_output=True, text=True
        )


def missing():
    try:
        energy = python_energy()
    except Exception as exc:
        assert INSTALL in str(exc), f"the error does not name {INSTALL}: {exc}"
        assert "FERRIC_TERF_TABLE_DIR" in str(exc), exc
        print(f"python: {type(exc).__name__}: {exc}")
    else:
        raise AssertionError(f"ran without the tables: {energy}")
    run = cli()
    assert run.returncode != 0, "the CLI ran without the tables"
    assert INSTALL in run.stdout + run.stderr, run.stdout + run.stderr


def installed():
    import ferric
    import ferric_terf_tables

    ferric_terf_tables.verify()
    assert ferric.terf_table_dir() == ferric_terf_tables.table_dir()
    energy = python_energy()
    print(f"python: {energy:.10f} (reference {REFERENCE:.10f})")
    assert abs(energy - REFERENCE) < TOLERANCE, energy - REFERENCE
    run = cli()
    assert run.returncode == 0, run.stdout + run.stderr
    printed = [float(x) for x in re.findall(r"-76\.\d{5,}", run.stdout)]
    # The CLI job keeps the default SCF settings, so only 1e-5 is asked of it.
    assert any(abs(x - REFERENCE) < 1e-5 for x in printed), run.stdout


if __name__ == "__main__":
    modes = {"missing": missing, "installed": installed}
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    assert "FERRIC_TERF_TABLE_DIR" not in os.environ, "unset FERRIC_TERF_TABLE_DIR"
    modes[sys.argv[1]]()
    print(f"TERF SMOKE {sys.argv[1]} OK")
