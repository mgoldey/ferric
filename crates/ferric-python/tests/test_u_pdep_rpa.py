"""`run_u_pdep_rpa`: open-shell PDEP-RPA from Python (`ferric_rpa::run_u_pdep_rpa`).

Anchors, in the order they were established:

1. EXACTNESS: a closed-shell molecule through the open-shell entry (its UHF
   is the RHF, alpha and beta Pi coincide) equals `run_pdep_rpa` at full rank
   (`trunc_thresh=0`) to the eigensolver's floor.
2. INDEPENDENT ROUTE: OH / cc-pVDZ against PySCF's U-RI-RPA
   (`scripts/gen_pyscf_u_rpa_ref.py`, the reference of
   `crates/ferric-rpa/tests/u_pdep_rpa.rs`), and an H2O+ cation against the
   CLI's `pdep-rpa` kind (needs the `ferric-cli` binary of the same tree;
   `FERRIC_CLI`, else `target/release/ferric-cli`, else skipped).
3. EXTERNAL REFERENCE: `dm0=` with the spin densities of a `run_uhf` the
   caller converged gives that UHF's reference energy and the entry's own
   E_c; and on O2 / STO-3G (two UHF stationary points 0.25 Ha apart, the
   `guess="hcore"` one higher) `dm0` from the hcore solution keeps the
   entry on that solution, not on its own default one.
4. ERRORS: every refusal is a ValueError raised before the SCF.

Artifact hypotheses: a factor-2 / spin-sum error moves anchor 1 by about
E_c (0.2 Ha); a dropped `dm0` returns the default state's reference energy
in anchor 3 (0.25 Ha off); a binding that rebuilt the PDEP config with other
truncation or rule moves the CLI comparison by >= 1e-6 Ha.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

ROOT = pathlib.Path(__file__).resolve().parents[3]
WATER = "3\n\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n"
OH = "2\n\nO 0 0 0\nH 0 0 0.97\n"
O2 = "2\n\nO 0 0 0\nO 0 0 1.208\n"
TIGHT_SCF = {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9, "scf_max_iter": 200}
FULL_RANK = {"trunc_thresh": 0.0}


def _mol(xyz, charge=0, mult=1):
    return ferric.Molecule.from_xyz_string(xyz, charge=charge, multiplicity=mult)


def _bs(name):
    return ferric.BasisSet.bundled(name)


# ── 1. exactness anchor ──


def test_closed_shell_through_the_open_shell_entry_equals_run_pdep_rpa():
    mol, obs, aux = _mol(WATER), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    closed = ferric.run_pdep_rpa(mol, obs, aux, **FULL_RANK, **TIGHT_SCF)
    opened = ferric.run_u_pdep_rpa(mol, obs, aux, **FULL_RANK, **TIGHT_SCF)
    assert abs(opened.rhf_energy - closed.rhf_energy) < 1e-9
    # measured 2026-12-10: 1.6e-12 Ha (E_c -0.2312229688); the reference
    # energies agree to 3e-14
    assert abs(opened.e_rpa - closed.e_rpa) < 1e-10, (opened.e_rpa, closed.e_rpa)
    assert closed.e_rpa < -0.1  # reachable: a real correlation energy


def test_energy_only_equals_the_full_rank_static_route():
    # The store route (ln det over panels) against the static eigenbasis.
    args = _mol(OH, 0, 2), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    static = ferric.run_u_pdep_rpa(*args, **FULL_RANK, **TIGHT_SCF)
    e = ferric.run_u_pdep_rpa(*args, **FULL_RANK, **TIGHT_SCF, energy_only=True)
    assert e.route != static.route
    assert abs(e.e_rpa - static.e_rpa) < 1e-10, (e.e_rpa, static.e_rpa)


def test_rohf_total_holds_the_singles_and_uhf_has_none():
    args = _mol(OH, 0, 2), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    r = ferric.run_u_pdep_rpa(*args, reference="rohf", **FULL_RANK, **TIGHT_SCF)
    assert r.e_singles is not None and r.e_singles < -1e-5
    assert abs(r.total_energy - (r.rhf_energy + r.e_rpa + r.e_singles)) < 1e-12
    u = ferric.run_u_pdep_rpa(*args, **FULL_RANK, **TIGHT_SCF)
    assert u.e_singles is None
    assert u.total_energy == u.rhf_energy + u.e_rpa


# ── 2. independent routes ──


def test_oh_matches_pyscf_u_ri_rpa():
    # PySCF U-RI-RPA (gen_pyscf_u_rpa_ref.py): E_scf -75.3938389266,
    # E_c -0.1845116418 (20-point Gauss-Legendre, u0 = 0.5, all modes).
    r = ferric.run_u_pdep_rpa(
        _mol(OH, 0, 2),
        _bs("cc-pvdz"),
        _bs("cc-pvdz-ri"),
        quadrature="gauss-legendre",
        **FULL_RANK,
        **TIGHT_SCF,
    )
    assert abs(r.rhf_energy - (-75.3938389266)) < 1e-8, r.rhf_energy
    assert abs(r.e_rpa - (-0.1845116418)) < 1e-8, r.e_rpa  # measured 1.1e-9


def _cli_binary():
    env = os.environ.get("FERRIC_CLI")
    if env:
        path = pathlib.Path(env).resolve()
        assert path.is_file(), f"FERRIC_CLI={env} does not exist"
        return path
    path = ROOT / "target" / "release" / "ferric-cli"
    return path if path.is_file() else None


def test_cation_matches_the_cli_pdep_rpa_kind(tmp_path):
    cli = _cli_binary()
    if cli is None:
        pytest.skip("no ferric-cli binary (build it, or set FERRIC_CLI)")
    xyz = tmp_path / "h2o.xyz"
    xyz.write_text(WATER)
    toml = tmp_path / "input.toml"
    # The CLI's pdep-rpa reference defaults to RI-JK; pin exact J/K, which is
    # this entry's default.
    toml.write_text(
        f'[molecule]\nxyz = "{xyz}"\ncharge = 1\nmultiplicity = 2\n'
        '[basis]\nname = "aug-cc-pvdz"\n'
        '[method]\nkind = "pdep-rpa"\ntask = "energy"\n'
        '[scf]\ndf_j_aux = "exact"\ndf_k_aux = "exact"\n'
        '[rpa]\nauxbasis = "aug-cc-pvdz-ri"\n'
    )
    log = tmp_path / "run.jsonl"
    env = dict(os.environ)
    if "RAYON_NUM_THREADS" not in env:
        affinity = getattr(os, "sched_getaffinity", None)
        width = len(affinity(0)) if affinity else (os.cpu_count() or 1)
        env["RAYON_NUM_THREADS"] = str(width)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    out = subprocess.run(
        [str(cli), str(toml), "--json", str(log)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    hits = [
        r for r in recs if r.get("record") == "result" and r.get("kind") == "pdep-rpa"
    ]
    assert len(hits) == 1, [r.get("record") for r in recs]
    cli = hits[0]
    assert cli["components"]["reference"] == "UHF"
    cli_total, cli_corr = cli["total"], cli["components"]["e_corr"]
    py = ferric.run_u_pdep_rpa(
        _mol(WATER, 1, 2), _bs("aug-cc-pvdz"), _bs("aug-cc-pvdz-ri")
    )
    # Same code on the same orbitals; the bar leaves room for the SCF's
    # convergence threshold only.
    assert abs(py.e_rpa - cli_corr) < 1e-10, (py.e_rpa, cli_corr)
    assert abs(py.total_energy - cli_total) < 1e-10, (py.total_energy, cli_total)


# ── 3. an externally converged reference ──


def _pair(r):
    return r.density_alpha(), r.density_beta()


def test_dm0_of_a_converged_uhf_equals_the_entrys_own_reference():
    mol, obs, aux = _mol(WATER, 1, 2), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    own = ferric.run_u_pdep_rpa(mol, obs, aux, **TIGHT_SCF)
    uhf = ferric.run_uhf(mol, obs, energy_conv=1e-11, density_conv=1e-9)
    ext = ferric.run_u_pdep_rpa(mol, obs, aux, dm0=_pair(uhf), **TIGHT_SCF)
    assert abs(ext.rhf_energy - uhf.energy) < 1e-9
    assert abs(ext.rhf_energy - own.rhf_energy) < 1e-9
    assert abs(ext.e_rpa - own.e_rpa) < 1e-8, (ext.e_rpa, own.e_rpa)


def test_dm0_keeps_the_entry_on_the_callers_stationary_point():
    mol, obs, aux = _mol(O2, 0, 3), _bs("sto-3g"), _bs("cc-pvdz-ri")
    hcore = ferric.run_uhf(
        mol, obs, guess="hcore", energy_conv=1e-11, density_conv=1e-9
    )
    own = ferric.run_u_pdep_rpa(mol, obs, aux, **TIGHT_SCF)
    # reachability: the two stationary points are distinguishable
    assert hcore.energy - own.rhf_energy > 0.1, (hcore.energy, own.rhf_energy)
    ext = ferric.run_u_pdep_rpa(mol, obs, aux, dm0=_pair(hcore), **TIGHT_SCF)
    assert abs(ext.rhf_energy - hcore.energy) < 1e-8, (ext.rhf_energy, hcore.energy)
    assert abs(ext.e_rpa - own.e_rpa) > 1e-4


def test_dm0_core_hole_is_held_from_the_first_iteration():
    # The water cation's O 1s core hole (neutral RHF orbitals, beta 1s
    # emptied). With a delayed MOM the aufbau steps refill the
    # hole (a state ~19 Ha lower) and the entry returns that state's RPA. It
    # must stay on the supplied state, for which RPA has no value: the O 1s
    # virtual lies below the occupied orbitals, so it refuses with the gap.
    neutral, obs, aux = _mol(WATER), _bs("sto-3g"), _bs("cc-pvdz-ri")
    c = ferric.run_rhf(neutral, obs, energy_conv=1e-11, density_conv=1e-9)
    c = c.mo_coefficients()
    d_a, d_b = c[:, :5] @ c[:, :5].T, c[:, 1:5] @ c[:, 1:5].T
    cation = _mol(WATER, 1, 2)
    held = ferric.run_uhf(
        cation,
        obs,
        dm0=(d_a, d_b),
        mom_reference="initial",
        energy_conv=1e-11,
        density_conv=1e-9,
    )
    refilled = ferric.run_uhf(
        cation,
        obs,
        dm0=(d_a, d_b),
        mom_after_iter=1,
        energy_conv=1e-11,
        density_conv=1e-9,
    )
    assert refilled.energy < held.energy - 1.0  # reachability of the artifact
    # An explicit scf_mom_after_iter is the caller's choice: run_uhf's state.
    named = ferric.run_u_pdep_rpa(
        cation, obs, aux, dm0=(d_a, d_b), scf_mom_after_iter=1, **TIGHT_SCF
    )
    assert abs(named.rhf_energy - refilled.energy) < 1e-8
    with pytest.raises(Exception, match="beta orbital energies are not gapped"):
        ferric.run_u_pdep_rpa(cation, obs, aux, dm0=(d_a, d_b), **TIGHT_SCF)


def test_closed_shell_dm0_restarts_on_its_own_density():
    # A closed-shell start used to have its beta HOMO/LUMO turned by 0.1 rad,
    # so a converged pair took many iterations and could leave its state.
    mol, obs = _mol(WATER), _bs("cc-pvdz")
    rhf = ferric.run_rhf(mol, obs, energy_conv=1e-11, density_conv=1e-9)
    d = rhf.density() / 2.0
    again = ferric.run_uhf(mol, obs, dm0=(d, d), energy_conv=1e-11, density_conv=1e-9)
    assert again.iterations <= 2, again.iterations
    assert abs(again.energy - rhf.energy) < 1e-9


def test_zero_quadrature_points_is_refused():
    with pytest.raises(ValueError, match="n_quad"):
        ferric.run_u_pdep_rpa(
            _mol(OH, 0, 2), _bs("sto-3g"), _bs("cc-pvdz-ri"), n_quad=0
        )


def test_rohf_reference_runs_and_differs_from_uhf():
    mol, obs, aux = _mol(OH, 0, 2), _bs("cc-pvdz"), _bs("cc-pvdz-ri")
    rohf = ferric.run_rohf(mol, obs, energy_conv=1e-11, density_conv=1e-9)
    r = ferric.run_u_pdep_rpa(mol, obs, aux, reference="ROHF", **TIGHT_SCF)
    u = ferric.run_u_pdep_rpa(mol, obs, aux, **TIGHT_SCF)
    assert abs(r.rhf_energy - rohf.energy) < 1e-8
    assert r.rhf_energy > u.rhf_energy
    assert r.e_rpa < 0 and abs(r.e_rpa - u.e_rpa) < 0.01


def test_reference_file_round_trip_and_multiplicity_mismatch(tmp_path):
    obs, aux = _bs("sto-3g"), _bs("cc-pvdz-ri")
    path = str(tmp_path / "cation.ref")
    first = ferric.run_u_pdep_rpa(_mol(WATER, 1, 2), obs, aux, save_reference=path)
    again = ferric.run_u_pdep_rpa(
        _mol(WATER, 1, 2),
        obs,
        aux,
        read_reference=path,
        read_reference_other_build=True,
    )
    assert again.rhf_energy == first.rhf_energy
    assert again.e_rpa == first.e_rpa
    with pytest.raises(ValueError):
        ferric.run_u_pdep_rpa(
            _mol(WATER, 1, 4),
            obs,
            aux,
            read_reference=path,
            read_reference_other_build=True,
        )
    with pytest.raises(ValueError):
        ferric.run_u_pdep_rpa(
            _mol(WATER, 1, 2),
            obs,
            aux,
            reference="rohf",
            read_reference=path,
            read_reference_other_build=True,
        )


# ── 4. refusals, all before the SCF ──


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"reference": "rhf"}, "run_pdep_rpa"),
        ({"reference": "uks"}, "expected"),
        ({"chi0_sparsity": "boys"}, "closed-shell only"),
        ({"df_j_aux": "no-such-aux"}, "not a bundled auxiliary basis"),
        ({"df_k_aux": "no-such-aux"}, "not a bundled auxiliary basis"),
        ({"dm0": "not a pair"}, "pair"),
        ({"dm0": (None,)}, "pair"),
    ],
)
def test_bad_keywords_raise_value_error(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ferric.run_u_pdep_rpa(
            _mol(OH, 0, 2), _bs("sto-3g"), _bs("cc-pvdz-ri"), **kwargs
        )


def test_dm0_of_another_electron_count_is_refused():
    obs, aux = _bs("sto-3g"), _bs("cc-pvdz-ri")
    neutral = ferric.run_uhf(_mol(WATER), obs)
    with pytest.raises(ValueError, match="dm0"):
        ferric.run_u_pdep_rpa(_mol(WATER, 1, 2), obs, aux, dm0=_pair(neutral))


def test_dm0_with_a_reference_file_is_refused(tmp_path):
    obs, aux = _bs("sto-3g"), _bs("cc-pvdz-ri")
    mol = _mol(WATER, 1, 2)
    uhf = ferric.run_uhf(mol, obs)
    path = tmp_path / "x.ref"
    with pytest.raises(ValueError, match="pass one of them"):
        ferric.run_u_pdep_rpa(mol, obs, aux, dm0=_pair(uhf), save_reference=str(path))
    assert not path.exists()


def test_options_are_keyword_only():
    with pytest.raises(TypeError):
        ferric.run_u_pdep_rpa(_mol(OH, 0, 2), _bs("sto-3g"), _bs("cc-pvdz-ri"), "uhf")


def test_run_pdep_rpa_still_refuses_an_open_shell():
    # the closed-shell drivers' refusal (test_closed_shell_refuses_open_shell.py)
    with pytest.raises(RuntimeError, match="multiplicity 2"):
        ferric.run_pdep_rpa(_mol(OH, 0, 2), _bs("sto-3g"), _bs("cc-pvdz-ri"))
