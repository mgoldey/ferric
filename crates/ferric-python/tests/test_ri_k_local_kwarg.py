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


# ``scf_ri_k_local`` on the drivers that solve an SCF reference first (and
# ``ri_k_local`` on ``run_ksdft``): same meaning, range and default as the
# keyword above. Each entry builds the call's leading arguments.
_W = ferric.Molecule.from_xyz_string(
    "3\nw\nO 0 0 0\nH 0.9572 0 0\nH -0.239987 0.926627 0\n"
)
_B = ferric.BasisSet.bundled("sto-3g")
_A = ferric.BasisSet.bundled("cc-pvdz-ri")
_CONST = [ferric.CdftConstraint([0], 8.0, kind="charge")]
DRIVERS = {
    "run_ccd": (_W, _B, _A),
    "run_lccsd": (_W, _B, _A),
    "run_ccsd": (_W, _B, _A),
    "run_ccsd_t": (_W, _B, _A),
    "run_eom_ccsd": (_W, _B, _A),
    "run_cc2": (_W, _B, _A),
    "run_adc2": (_W, _B, _A),
    "run_cdft": (_W, _B, _CONST),
    "run_double_hybrid": (_W, _B, _A),
    "run_optimize": (_W, "sto-3g"),
    "run_optimize_uhf": (_W, "sto-3g"),
    "run_frequencies": (_W, "sto-3g"),
    "run_gw": (_W, _B, _A),
    "run_u_gw": (_W, _B, _A),
    "run_tdhf_static_polarizability": (_W, _B, _A, "PBE0"),
    "run_bse_tda": (_W, _B, _A),
    "run_bse_full": (_W, _B, _A),
    "run_saddle": (_W, "sto-3g"),
    "run_irc": (_W, "sto-3g", [0.0] * 9),
    "run_aimd": (_W, "sto-3g", 1),
    "run_rimp2": (_W, _B, _A),
    "run_drpa": (_W, _B, _A),
    "run_drpa_scan": (_W, _B, _A, [1e-3]),
    "run_linlccd": (_W, _B, _A),
    "run_oo_rimp2": (_W, _B, _A),
    "run_mp3": (_W, _B, _A),
    "run_laplace_mp2": (_W, _B, _A),
    "run_laplace_sos_mp2": (_W, _B, _A),
    "run_attenuated_rimp2": (_W, _B, _A),
    "run_terfc_rimp2": (_W, _B, _A),
    "run_scs_mp2": (_W, _B, _A),
    "run_scs_mp2_2terfc": (_W, _B, _A),
    "run_mp2_v": (_W, _B, _A),
    "run_mp2_v_scan": (_W, _B, _A, [], []),
    "run_vv10_variants": (_W, _B, []),
    "run_omega_ri": (_W, _B, _A, 0.1),
    "run_rs_mp2_rpa": (_W, _B, _A),
    "run_pdep_rpa": (_W, _B, _A),
    "run_u_pdep_rpa": (_W, _B, _A),
    "run_tddft": (_W, _B, _A),
}


@pytest.mark.parametrize("name", sorted(DRIVERS))
def test_every_driver_refuses_a_bad_scf_ri_k_local_first(name):
    """The value is checked before any integral (the same check as
    ``ri_k_local`` and ``[scf] ri_k_local``), so a bad one raises at once."""
    run = getattr(ferric, name)
    for bad in (0.0, 0.5, float("nan")):
        with pytest.raises(ValueError, match="ri_k_local"):
            run(*DRIVERS[name], scf_ri_k_local=bad)


def test_run_ksdft_takes_ri_k_local():
    bs = ferric.BasisSet.bundled("def2-svp")
    with pytest.raises(ValueError, match="ri_k_local"):
        ferric.run_ksdft(chain(2), bs, functional="PBE0", ri_k_local=0.5)
    dense = ferric.run_ksdft(chain(4), bs, functional="PBE0", **FIT, **TIGHT).energy
    local = ferric.run_ksdft(
        chain(4), bs, functional="PBE0", ri_k_local=1e-6, **FIT, **TIGHT
    ).energy
    assert abs(local - dense) <= 1e-6


@pytest.mark.skipif(
    not ENV_UNSET, reason="FERRIC_RI_K_LOCAL is set in this environment"
)
def test_a_driver_with_a_fitted_reference_uses_the_local_route():
    """run_rimp2 with ``scf_jk="rijk"``: the reference SCF takes the
    pair-major RI-K route, so the keyword moves its energy, within the
    tolerance; unset is the dense reference bit for bit."""
    bs = ferric.BasisSet.bundled("def2-svp")
    aux = ferric.BasisSet.bundled("def2-svp-rifit")
    conv = {"scf_energy_conv": 1e-10, "scf_density_conv": 1e-8}
    run = ferric.run_rimp2
    dense = run(chain(4), bs, aux, scf_jk="rijk", **conv)
    unset = run(chain(4), bs, aux, scf_jk="rijk", scf_ri_k_local=None, **conv)
    local = run(chain(4), bs, aux, scf_jk="rijk", scf_ri_k_local=1e-6, **conv)
    assert unset.total_energy == dense.total_energy
    assert abs(local.total_energy - dense.total_energy) <= 1e-6


def _stderr_of(call):
    code = textwrap.dedent(
        f"""
        import ferric, sys
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        from test_ri_k_local_kwarg import _W, _B, _A
        {call}
        """
    )
    env = dict(os.environ)
    env.pop("FERRIC_RI_K_LOCAL", None)
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stderr


def test_an_exact_reference_warns_that_the_setting_has_no_effect():
    """run_ccd's reference uses exact J/K, which the local route does not
    cover: the run says so once instead of ignoring the setting."""
    err = _stderr_of(
        "ferric.run_ccd(_W, _B, _A, scf_df_guess=False, scf_ri_k_local=1e-6)"
    )
    assert err.count("ri_k_local is set, but") == 1, err


def test_correlated_gradients_refuse_scf_ri_k_local():
    """The per-geometry references of a correlated optimization or
    frequency run do not carry the key, so it is refused, not ignored."""
    for run in (ferric.run_optimize, ferric.run_frequencies):
        with pytest.raises(ferric.InputError, match="scf_ri_k_local"):
            run(
                _W,
                "sto-3g",
                method="rimp2",
                auxbasis="cc-pvdz-ri",
                scf_ri_k_local=1e-6,
            )
