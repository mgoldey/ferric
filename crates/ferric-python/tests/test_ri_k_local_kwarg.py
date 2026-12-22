"""The ``ri_k_local`` keyword of the six molecular SCF entry points.

It sets ``RhfConfig::ri_k_local`` (the CLI's ``[scf] ri_k_local``): a
tolerance in Hartree for local RI-K on the pair-major RI-K route. ``None``
(the default, with ``FERRIC_RI_K_LOCAL`` unset) is the dense route bit for
bit; a tolerance keeps the energy within it (the Rust tests in
``crates/ferric-scf/tests/dfk_local_cdd.rs`` hold the K-level bound); a
value outside ``(0, 1e-2]`` raises.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import ferric
import pytest

TIGHT = {"energy_conv": 1e-10, "density_conv": 1e-8}
FIT = {"df_j_aux": "def2-universal-jkfit", "df_k_aux": "def2-universal-jkfit"}
ENV_UNSET = os.environ.get("FERRIC_RI_K_LOCAL") is None


def chain(n, charge=0, mult=1):
    lines = [str(3 * n), "water chain"]
    for k in range(n):
        x = 2.85 * k
        lines += [
            f"O {x:.6f} 0 0",
            f"H {x + 0.9572:.6f} 0 0",
            f"H {x - 0.239987:.6f} 0.926627 0",
        ]
    return ferric.Molecule.from_xyz_string(
        "\n".join(lines) + "\n", charge=charge, multiplicity=mult
    )


def entry(name):
    return {
        "rhf": (ferric.run_rhf, {}),
        "uhf": (ferric.run_uhf, {}),
        "rohf": (ferric.run_rohf, {}),
        "dft": (ferric.run_dft, {"functional": "PBE0"}),
        "uks": (ferric.run_uks, {"functional": "PBE0"}),
        "roks": (ferric.run_roks, {"functional": "PBE0"}),
    }[name]


NH2 = "3\nNH2\nN 0 0 0.15\nH 0 0.80 -0.45\nH 0 -0.80 -0.45\n"


def mol_for(name):
    # Closed shells on a water chain, where the route can run; open shells
    # on the NH2 radical (the plumbing; the Rust tests hold UHF's bound).
    if name in ("rhf", "dft"):
        return chain(4)
    return ferric.Molecule.from_xyz_string(NH2, charge=0, multiplicity=2)


@pytest.mark.parametrize("name", ["rhf", "uhf", "rohf", "dft", "uks", "roks"])
def test_tolerance_bounds_the_change_and_bad_values_raise(name):
    run, extra = entry(name)
    mol = mol_for(name)
    bs = ferric.BasisSet.bundled("def2-svp")
    dense = run(mol, bs, **extra, **FIT, **TIGHT).energy
    local = run(mol, bs, ri_k_local=1e-6, **extra, **FIT, **TIGHT).energy
    assert abs(local - dense) <= 1e-6, (local, dense)
    for bad in (0.0, -1e-6, 0.5, float("nan")):
        with pytest.raises(ValueError, match="ri_k_local"):
            run(mol, bs, ri_k_local=bad, **extra, **FIT, **TIGHT)


@pytest.mark.skipif(
    not ENV_UNSET, reason="FERRIC_RI_K_LOCAL is set in this environment"
)
def test_none_is_the_dense_route_bit_for_bit():
    mol = chain(2)
    bs = ferric.BasisSet.bundled("def2-svp")
    a = ferric.run_dft(mol, bs, functional="PBE0", **FIT, **TIGHT).energy
    b = ferric.run_dft(
        mol, bs, functional="PBE0", ri_k_local=None, **FIT, **TIGHT
    ).energy
    assert a == b


def test_keyword_matches_the_environment_setting():
    """The keyword sets the same config field as the CLI's ``[scf]
    ri_k_local`` and goes through the same check; the field's other source,
    ``FERRIC_RI_K_LOCAL`` (same parser), must then give the same energy bit
    for bit. The environment run is a child process, so this process's
    setting is not touched."""
    bs = ferric.BasisSet.bundled("def2-svp")
    kw = ferric.run_dft(
        chain(6), bs, functional="PBE0", ri_k_local=1e-5, **FIT, **TIGHT
    ).energy
    code = textwrap.dedent(
        f"""
        import ferric, sys
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        from test_ri_k_local_kwarg import chain, FIT, TIGHT
        bs = ferric.BasisSet.bundled("def2-svp")
        e = ferric.run_dft(chain(6), bs, functional="PBE0", **FIT, **TIGHT).energy
        print(repr(e))
        """
    )
    env = dict(os.environ, FERRIC_RI_K_LOCAL="1e-5")
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert float(out.stdout.strip().splitlines()[-1]) == kw
