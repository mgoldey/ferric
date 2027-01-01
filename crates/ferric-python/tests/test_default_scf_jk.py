"""Omitted J/K and fitting-set settings mean the same in the CLI and in Python.

Both front ends resolve them through `ferric_scf::scf_jk::defaults`. For every
`method.kind`, one run through the CLI and one through the binding leave the
settings out, and the certificates must list the same J, K and correlation
fits: a certificate records what the run built, not what was asked for.

- an energy builds J and K exactly, for Hartree-Fock and Kohn-Sham references;
- a geometry task (optimization, frequencies) of a functional or an MP2-family
  method fits them;
- the correlation set is the RI set matched to the orbital basis.
"""

import contextlib
import inspect
import pathlib
import re
import subprocess
import sys

import pytest

ferric = pytest.importorskip("ferric")

ROOT = pathlib.Path(__file__).resolve().parents[3]
MOLECULES = ROOT / "testdata" / "molecules"
# Its matched RI set differs from cc-pvdz-ri, the set of an unmatched basis.
BASIS = "def2-svp"
RI = "def2-svp-rifit"
H2 = "2\nh2\nH 0 0 0\nH 0 0 0.78\n"

# Certificate entries that name an integral approximation.
INTEGRAL_ENTRIES = {"ri", "ri-j", "ri-k", "rsh-lr", "link", "cosx"}
JK_ENTRIES = INTEGRAL_ENTRIES - {"ri"}
CAS = "[cas]\nn_active = 4\nn_elec_active = [2, 2]\n"


def _aux():
    return ferric.BasisSet.bundled(ferric.matched_ri_auxbasis(BASIS))


def _correlated(driver, **kwargs):
    return lambda mol, bs: getattr(ferric, driver)(mol, bs, None, **kwargs)


def _scf(driver, *args):
    return lambda mol, bs: getattr(ferric, driver)(mol, bs, *args)


def _rpax(mol, bs):
    return ferric.run_rpax(mol, bs, _aux(), ferric.run_rhf(mol, bs))


# The 2terfc model has published parameters in aug-cc-pVTZ only, so a run in
# any other basis names all four.
TERFC2 = {"r0_bonded": 0.75, "r0_nonbonded": 1.05, "c_os": 1.27, "c_ss": 4.05}
TERFC2_MP2 = "[mp2]\n" + "".join(f"{k} = {v}\n" for k, v in TERFC2.items())

# kind -> (sections of the CLI input, the same run through the binding)
ENERGY = {
    "rhf": ("", _scf("run_rhf")),
    "uhf": ("", _scf("run_uhf")),
    "rohf": ("", _scf("run_rohf")),
    "ksdft": ('[dft]\nfunctional = "PBE0"\n', _scf("run_dft", "PBE0")),
    "rimp2": ("", _correlated("run_rimp2")),
    "mp3": ("", _correlated("run_mp3")),
    "oo-rimp2": ("", _correlated("run_oo_rimp2")),
    "att-rimp2": ("", _correlated("run_attenuated_rimp2")),
    "mp2-v": ("", _correlated("run_mp2_v")),
    "scs-mp2": ("", _correlated("run_scs_mp2")),
    "scs-mp2-2terfc": (TERFC2_MP2, _correlated("run_scs_mp2_2terfc", **TERFC2)),
    "laplace-mp2": ("", _correlated("run_laplace_mp2")),
    "laplace-sos-mp2": ("", _correlated("run_laplace_sos_mp2")),
    "rpa": ("", _correlated("run_rpa")),
    "pdep-rpa": ("", _correlated("run_pdep_rpa")),
    "rs-mp2-rpa": ("", _correlated("run_rs_mp2_rpa")),
    "gw": ("", _correlated("run_gw")),
    "bse-tda": ("", _correlated("run_bse_tda")),
    "tdhf-static-polarizability": (
        '[rpa]\nxc = "PBE"\n[gw]\nscissor = 0.36\n',
        _correlated("run_tdhf_static_polarizability", xc="PBE", scissor=0.36),
    ),
    "ccsd": ("", _correlated("run_ccsd")),
    "ccd": ("", _correlated("run_ccd")),
    "ccsd(t)": ("", _correlated("run_ccsd_t")),
    "eom-ccsd": ("", _correlated("run_eom_ccsd")),
    "cc2": ("", _correlated("run_cc2")),
    "adc2": ("", _correlated("run_adc2")),
    "linlccd": ("", _correlated("run_linlccd")),
    "drpa": ("", _correlated("run_drpa")),
    "rpax": ("", _rpax),
    "wb97x-l-v": ("", _correlated("run_double_hybrid", kind="wb97x-l-v")),
    "b2plyp": ("", _correlated("run_double_hybrid", kind="b2plyp")),
    "dsd-pbep86": ("", _correlated("run_double_hybrid", kind="dsd-pbep86")),
    "tda": (
        '[tddft]\nxc = "PBE"\n',
        _correlated("run_tddft", functional="PBE", method="tda"),
    ),
    "tddft": (
        '[tddft]\nxc = "PBE"\n',
        _correlated("run_tddft", functional="PBE", method="tddft"),
    ),
    "rt-tddft": (
        "[rt]\nn_steps = 2\n",
        lambda mol, bs: ferric.run_rt_tddft(mol, bs, n_steps=2),
    ),
    "casscf": (CAS, _scf("run_casscf", 4, (2, 2))),
    "nevpt2": (CAS, _scf("run_nevpt2", 4, (2, 2))),
    "opmp3": ("", _scf("run_opmp3")),
}

# kind -> (sections of the CLI input, `run_frequencies` keywords)
GEOMETRY = {
    "rhf": ("", {}),
    "uhf": ("", {"reference": "uhf"}),
    "rohf": ("", {"reference": "rohf"}),
    "ksdft": ('[dft]\nfunctional = "PBE0"\n', {"xc": "PBE0"}),
    "rpa": ("", {"method": "rpa"}),
    "pdep-rpa": ("", {"method": "pdep-rpa"}),
    "rimp2": ("", {"method": "rimp2"}),
    "scs-mp2": ("", {"method": "scs-mp2"}),
    "oo-rimp2": ("", {"method": "oo-rimp2"}),
    "att-rimp2": ("", {"method": "att-rimp2"}),
    "scs-mp2-2terfc": (TERFC2_MP2, {"method": "scs-mp2-2terfc", **TERFC2}),
}
TERF = {"mp2-v", "scs-mp2-2terfc"}
# Fitted by default for a geometry; the HF and RPA references stay exact.
FITTED_GEOMETRY = set(GEOMETRY) - {"rhf", "uhf", "rohf", "rpa", "pdep-rpa"}


def _kinds(table):
    return [
        pytest.param(k, marks=pytest.mark.needs_terf) if k in TERF else k for k in table
    ]


def _fits(approximations):
    """{(entry, fitting set or description)} of the integral approximations."""
    out = set()
    for name, detail in approximations:
        name = name.removeprefix("scf ")
        if name in INTEGRAL_ENTRIES:
            aux = re.search(r"aux ([^,;)\s]+)", detail)
            out.add((name, aux.group(1) if aux else detail))
    return out


def _python_fits(result):
    cert = result["certificate"] if isinstance(result, dict) else result.certificate
    return _fits((a["name"], a["detail"]) for a in cert["approximations"])


def _cli_fits(tmp_path, xyz, multiplicity, kind, task, sections):
    """The fits of the last certificate the CLI prints: the method's own."""
    toml = tmp_path / "input.toml"
    toml.write_text(
        f'[molecule]\nxyz = "{xyz.as_posix()}"\nmultiplicity = {multiplicity}\n'
        f'[basis]\nname = "{BASIS}"\n'
        f'[method]\nkind = "{kind}"\ntask = "{task}"\n{sections}'
    )
    code = (
        "import sys, ferric; sys.argv = ['ferric', sys.argv[1], '--no-json']; "
        "sys.exit(ferric._cli_main())"
    )
    run = subprocess.run(
        [sys.executable, "-c", code, str(toml)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    _, found, last = run.stdout.rpartition("\ncertificate\n")
    assert found, run.stdout
    return _fits(re.findall(r"^  approx +=\s+([^:\n]+): (.*)$", last, re.MULTILINE))


def test_every_method_kind_is_listed():
    rows = ferric.route_capabilities()
    assert set(ENERGY) == {r["kind"] for r in rows}
    assert set(GEOMETRY) == {r["kind"] for r in rows if r["gradient"]}


@pytest.mark.parametrize("kind", _kinds(ENERGY))
def test_an_energy_is_exact_in_both_front_ends(tmp_path, kind):
    sections, run = ENERGY[kind]
    xyz, multiplicity = MOLECULES / "water.xyz", 1
    if kind in ("uhf", "rohf"):
        xyz, multiplicity = MOLECULES / "oh.xyz", 2
    mol = ferric.Molecule.from_xyz(str(xyz), 0, multiplicity)
    py = _python_fits(run(mol, ferric.BasisSet.bundled(BASIS)))
    assert _cli_fits(tmp_path, xyz, multiplicity, kind, "energy", sections) == py
    assert not {name for name, _ in py} & JK_ENTRIES, py
    assert {aux for name, aux in py if name == "ri"} <= {RI}, py


@pytest.mark.parametrize("kind", ["uhf", "rohf"])
def test_an_open_shell_ks_energy_is_exact(tmp_path, kind):
    driver = {"uhf": ferric.run_uks, "rohf": ferric.run_roks}[kind]
    xyz = MOLECULES / "oh.xyz"
    mol = ferric.Molecule.from_xyz(str(xyz), 0, 2)
    py = _python_fits(driver(mol, ferric.BasisSet.bundled(BASIS), "PBE0"))
    dft = '[dft]\nfunctional = "PBE0"\n'
    assert _cli_fits(tmp_path, xyz, 2, kind, "energy", dft) == py == set()


@pytest.mark.parametrize("kind", _kinds(GEOMETRY))
def test_a_geometry_task_fits_the_same_in_both_front_ends(tmp_path, kind):
    sections, kwargs = GEOMETRY[kind]
    multiplicity = 3 if kind in ("uhf", "rohf") else 1
    xyz = tmp_path / "h2.xyz"
    xyz.write_text(H2)
    mol = ferric.Molecule.from_xyz_string(H2, 0, multiplicity)
    py = _python_fits(ferric.run_frequencies(mol, BASIS, **kwargs))
    assert _cli_fits(tmp_path, xyz, multiplicity, kind, "frequencies", sections) == py
    fitted = {name for name, _ in py} & {"ri-j", "ri-k"}
    assert bool(fitted) == (kind in FITTED_GEOMETRY), py


def _saddle(mol, **kwargs):
    # One step from a minimum need not converge; the line comes first.
    with contextlib.suppress(RuntimeError):
        ferric.run_saddle(mol, BASIS, max_steps=1, **kwargs)


@pytest.mark.parametrize(
    "run", [lambda mol, **kw: ferric.run_frequencies(mol, BASIS, **kw), _saddle]
)
def test_a_fitted_geometry_default_is_said(capfd, run):
    mol = ferric.Molecule.from_xyz_string(H2, 0, 1)
    run(mol, xc="PBE")
    err = capfd.readouterr().err
    assert "RI-J + RI-K on def2-universal-jkfit (df_j_aux omitted" in err
    assert "an energy defaults to exact" in err
    run(mol)
    assert "df_j_aux omitted" not in capfd.readouterr().err


# Omitting auxbasis raises only where a required argument follows it.
NONE_ONLY = {"run_drpa_scan", "run_mp2_v_scan", "run_omega_ri"}
NONE_ONLY |= {"run_tdhf_static_polarizability"}
# None is exact integrals.
EXACT_NONE = {"run_opmp3", "run_rpax"}


def test_every_correlated_driver_takes_an_omitted_auxbasis():
    for name in dir(ferric):
        if not name.startswith("run_") or name.endswith(("_gamma", "_kpts")):
            continue
        params = inspect.signature(getattr(ferric, name)).parameters
        if "auxbasis" not in params or name in EXACT_NONE | NONE_ONLY:
            continue
        assert params["auxbasis"].default is None, name


def test_an_omitted_auxbasis_is_the_matched_set_or_warns(capfd):
    mol = ferric.Molecule.from_xyz_string(H2, 0, 1)
    bs = ferric.BasisSet.bundled(BASIS)
    omitted = ferric.run_rimp2(mol, bs)
    named = ferric.run_rimp2(mol, bs, _aux())
    assert omitted.total_energy == pytest.approx(named.total_energy, abs=1e-10)
    assert "auxbasis is omitted" not in capfd.readouterr().err

    bs = ferric.BasisSet.bundled("sto-3g")
    old = ferric.run_rimp2(mol, bs, ferric.BasisSet.bundled("cc-pvdz-ri"))
    capfd.readouterr()
    unmatched = ferric.run_rimp2(mol, bs)
    assert unmatched.total_energy == pytest.approx(old.total_energy, abs=1e-10)
    err = capfd.readouterr().err
    assert "run_rimp2: auxbasis is omitted" in err
    assert "cc-pvdz-ri" in err


def test_the_rule_is_readable_from_python():
    for reference in ("hf", "ks", "mp2"):
        mode, aux, why = ferric.default_scf_jk(reference, "cc-pvdz")
        assert (mode, aux) == ("exact", None)
        assert why
    assert ferric.default_scf_jk("hf", "cc-pvdz", "geometry")[:2] == ("exact", None)
    ks = ferric.default_scf_jk("ks", "cc-pvdz", task="geometry")
    assert ks[:2] == ("rijk", "def2-universal-jkfit")
    mp2 = ferric.default_scf_jk("mp2", "cc-pvdz", task="geometry")
    assert mp2[:2] == ("rijk", ferric.matched_jk_auxbasis("cc-pvdz"))
    with pytest.raises(ValueError, match="reference must be"):
        ferric.default_scf_jk("rhf", "cc-pvdz")
    with pytest.raises(ValueError, match="task must be"):
        ferric.default_scf_jk("hf", "cc-pvdz", task="optimize")


def test_matched_fitting_sets():
    assert ferric.matched_ri_auxbasis(BASIS) == RI
    assert ferric.matched_ri_auxbasis("aug-cc-pVTZ") == "aug-cc-pvtz-rifit"
    assert ferric.matched_ri_auxbasis("sto-3g") is None
    assert ferric.matched_jk_auxbasis("cc-pvtz") == "cc-pvtz-jkfit"
    assert ferric.matched_jk_auxbasis("def2-tzvp") == "def2-universal-jkfit"
