"""`save_reference=` / `read_reference=` / `reference_file=` on the Python drivers.

Covered here: `run_rimp2`, `run_ccsd`, `run_ccsd_t`, the correlated drivers
that share their extractor, and `run_tddft` (RHF/RKS/UHF/UKS), `run_u_gw`
(UHF/ROHF/UKS), `run_omega_ri` and `run_gw` on a KS reference.

One call solves the reference SCF and saves it; the next reads it instead of
solving. Pinned here: the correlated energy on the read reference is bitwise
the fresh one's, for another entry point as well as the same one, closed shell
(RHF) and open shell (UHF); the read call runs no SCF iteration and its
certificate names the file; a file for another calculation, a missing one and
the keyword combinations that cannot work raise ``InputError`` (a
``ValueError``). The reads pass ``read_reference_other_build=True`` because a
test build is often a dirty tree, which the checkpoint never counts as the
same build.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ferric = pytest.importorskip("ferric")

MOLECULES = Path(__file__).resolve().parents[3] / "testdata" / "molecules"


def _system(name, basis="6-31g", multiplicity=1):
    mol = ferric.Molecule.from_xyz(str(MOLECULES / name), multiplicity=multiplicity)
    return mol, ferric.BasisSet.bundled(basis), ferric.BasisSet.bundled("cc-pvdz-ri")


def _read(path):
    return {"read_reference": str(path), "read_reference_other_build": True}


def _routes(result):
    return [r["detail"] for r in result.certificate.get("routes", [])]


def _check_read(capfd, path, fresh, read_call, energy):
    capfd.readouterr()
    read = read_call(**_read(path))
    err = capfd.readouterr().err
    assert "no SCF iterations run" in err, err
    assert energy(read).hex() == energy(fresh).hex()
    assert any(d.startswith(f"read from {path}") for d in _routes(read)), _routes(read)
    return read


@pytest.mark.parametrize(
    ("name", "multiplicity"), [("water.xyz", 1), ("oh.xyz", 2)], ids=["rhf", "uhf"]
)
def test_a_reference_saved_by_rimp2_gives_rimp2_ccsd_and_ccsd_t_their_fresh_energies(
    tmp_path, capfd, name, multiplicity
):
    mol, obs, aux = _system(name, multiplicity=multiplicity)
    path = tmp_path / "ref.npz"
    saved = ferric.run_rimp2(mol, obs, aux, save_reference=str(path))
    assert path.is_file()
    assert "SCF reference saved to" in capfd.readouterr().err
    fresh = ferric.run_rimp2(mol, obs, aux)
    assert saved.total_energy.hex() == fresh.total_energy.hex()
    _check_read(
        capfd,
        path,
        fresh,
        lambda **kw: ferric.run_rimp2(mol, obs, aux, **kw),
        lambda r: r.total_energy,
    )
    for run in (ferric.run_ccsd, ferric.run_ccsd_t):
        fresh = run(mol, obs, aux)
        read = _check_read(
            capfd,
            path,
            fresh,
            lambda **kw: run(mol, obs, aux, **kw),
            lambda r: r.correlation_energy,
        )
        if run is ferric.run_ccsd_t:
            assert read.t_correction.hex() == fresh.t_correction.hex()


def test_a_reference_for_another_calculation_or_a_missing_file_is_refused(tmp_path):
    mol, obs, aux = _system("water.xyz", basis="sto-3g")
    path = tmp_path / "ref.npz"
    ferric.run_ccsd(mol, obs, aux, save_reference=str(path))
    with pytest.raises(ferric.InputError, match="different calculation"):
        ferric.run_ccsd(mol, ferric.BasisSet.bundled("6-31g"), aux, **_read(path))
    with pytest.raises(ValueError, match="scf_density_conv|density_conv"):
        ferric.run_ccsd(mol, obs, aux, scf_density_conv=1e-10, **_read(path))
    with pytest.raises(ValueError, match="does not exist"):
        ferric.run_ccsd(mol, obs, aux, **_read(tmp_path / "missing.npz"))


def test_keyword_combinations_that_cannot_work_raise_before_the_scf(tmp_path):
    mol, obs, aux = _system("water.xyz", basis="sto-3g")
    p = str(tmp_path / "ref.npz")
    cases = [
        (ferric.run_ccsd, {"save_reference": p, "read_reference": p}, "cannot both"),
        (ferric.run_ccsd_t, {"read_reference_other_build": True}, "read only with"),
        (ferric.run_rimp2, {"save_reference": " "}, "empty string"),
        (
            ferric.run_rimp2,
            {"save_reference": p, "local": "amplitude-threshold", "eps": 0.0},
            "exact energy only",
        ),
        (
            ferric.run_rimp2,
            {"save_reference": p, "with_gradient": True},
            "exact energy",
        ),
        (ferric.run_ccsd, {"save_reference": str(tmp_path)}, "is a directory"),
    ]
    for run, kw, needle in cases:
        with pytest.raises(ValueError, match=needle):
            run(mol, obs, aux, **kw)
    assert not Path(p).exists()


def _cert_routes(cert):
    return [r["detail"] for r in cert.get("routes", [])]


@pytest.mark.parametrize(
    ("run", "corr", "cert"),
    [
        (
            lambda *a, **kw: ferric.run_scs_mp2(*a, **kw),
            lambda r: r.scs_corr,
            lambda r: r.certificate,
        ),
        (
            lambda *a, **kw: ferric.run_mp3(*a, **kw),
            lambda r: r.e_corr,
            lambda r: r.certificate,
        ),
        (
            lambda *a, **kw: ferric.run_drpa(*a, **kw),
            lambda r: r["e_corr"],
            lambda r: r["certificate"],
        ),
    ],
    ids=["scs_mp2", "mp3", "drpa"],
)
def test_reference_file_on_a_newly_covered_driver_reads_back_bit_identical(
    tmp_path, capfd, run, corr, cert
):
    """`reference_file=` on drivers that gained the keywords: the first call
    solves and saves, the second reads (no SCF iteration) and its correlation
    energy is bitwise the plain call's. Mutation (seen to fail): the driver
    ignoring the file (`solve_reference(None, ...)`) leaves no file."""
    mol, obs, aux = _system("water.xyz", basis="sto-3g")
    path = tmp_path / "ref.npz"
    kw = {"reference_file": str(path), "read_reference_other_build": True}
    plain = run(mol, obs, aux)
    capfd.readouterr()
    first = run(mol, obs, aux, **kw)
    assert "SCF reference saved to" in capfd.readouterr().err
    assert path.is_file()
    second = run(mol, obs, aux, **kw)
    assert "no SCF iterations run" in capfd.readouterr().err
    for r in (first, second):
        assert corr(r).hex() == corr(plain).hex()
    assert any(d.startswith(f"read from {path}") for d in _cert_routes(cert(second)))


def test_reference_file_refuses_a_mismatch_and_keeps_the_file(tmp_path):
    """A `reference_file` for another calculation raises and is left byte for
    byte: never overwritten, never re-solved in its place. Shared by run_rimp2
    and the correlated drivers that read the same files."""
    mol, obs, aux = _system("water.xyz", basis="sto-3g")
    path = tmp_path / "ref.npz"
    kw = {"reference_file": str(path), "read_reference_other_build": True}
    ferric.run_mp3(mol, obs, aux, **kw)
    before = path.read_bytes()
    with pytest.raises(ferric.InputError, match="never overwritten"):
        ferric.run_mp3(mol, ferric.BasisSet.bundled("6-31g"), aux, **kw)
    assert path.read_bytes() == before
    # The same file serves run_ccsd's identical exact-J/K RHF reference.
    fresh = ferric.run_ccsd(mol, obs, aux)
    read = ferric.run_ccsd(mol, obs, aux, **kw)
    assert read.correlation_energy.hex() == fresh.correlation_energy.hex()


def test_reference_file_combinations_that_cannot_work_raise(tmp_path):
    mol, obs, aux = _system("water.xyz", basis="sto-3g")
    p = str(tmp_path / "ref.npz")
    for run, kw, needle in [
        (ferric.run_mp3, {"reference_file": p, "save_reference": p}, "cannot both"),
        (ferric.run_rimp2, {"reference_file": p, "read_reference": p}, "cannot both"),
        (ferric.run_drpa, {"reference_file": " "}, "empty string"),
    ]:
        with pytest.raises(ValueError, match=needle):
            run(mol, obs, aux, **kw)
    assert not Path(p).exists()


# ── run_tddft, run_u_gw, run_omega_ri and run_gw on a KS reference ──
#
# Mutations seen to fail on an assertion (scripts/mutate.py, recorded in the
# commit): each driver passing `None` for the file to its solve rule (no file,
# so the save assertion fails), and run_u_gw naming every reference
# `Spin::Unrestricted` (the ROHF read then fails the bitwise comparison).


def _mol(name, charge=0, multiplicity=1):
    return ferric.Molecule.from_xyz(
        str(MOLECULES / name), charge=charge, multiplicity=multiplicity
    )


def _save_then_read(capfd, path, run, values, cert):
    """`reference_file=` twice: the first call saves, the second reads with no
    SCF iteration; both give the plain call's `values` bit for bit, and the
    read call's certificate (when the driver has one) names the file."""
    kw = {"reference_file": str(path), "read_reference_other_build": True}
    plain = values(run())
    capfd.readouterr()
    first = run(**kw)
    assert "SCF reference saved to" in capfd.readouterr().err
    assert path.is_file()
    second = run(**kw)
    assert "no SCF iterations run" in capfd.readouterr().err
    for r in (first, second):
        assert [v.hex() for v in values(r)] == [v.hex() for v in plain]
    if cert is not None:
        assert any(
            d.startswith(f"read from {path}") for d in _cert_routes(cert(second))
        ), _cert_routes(cert(second))
    return kw


def _floats(xs):
    return [float(x) for x in xs]


@pytest.mark.parametrize(
    ("name", "multiplicity", "functional"),
    [
        ("water.xyz", 1, "PBE"),
        ("water.xyz", 1, "HYB_GGA_XC_CAM_B3LYP"),
        ("water.xyz", 1, None),
        ("nh2.xyz", 2, "PBE"),
        ("nh2.xyz", 2, None),
    ],
    ids=["rks", "rks-rsh", "rhf", "uks", "uhf"],
)
def test_tddft_reads_its_reference_back_bit_identical(
    tmp_path, capfd, name, multiplicity, functional
):
    mol = _mol(name, multiplicity=multiplicity)
    obs, aux = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    path = tmp_path / "ref.npz"

    def run(**kw):
        return ferric.run_tddft(mol, obs, aux, functional=functional, n_roots=3, **kw)

    kw = _save_then_read(
        capfd,
        path,
        run,
        lambda r: _floats(r.excitation_energies) + _floats(r.oscillator_strengths),
        lambda r: r.certificate,
    )
    before = path.read_bytes()
    # Another functional, another grid, another spin treatment: refused, the
    # file left as it was.
    other = {"functional": "B3LYP" if functional != "B3LYP" else "PBE"}
    if functional is not None:
        mismatches = [other, {"functional": functional, "grid_angular": 194}]
    else:
        mismatches = [other]
    if multiplicity == 1:
        mismatches.append({"functional": functional, "reference": "unrestricted"})
    for m in mismatches:
        with pytest.raises(ferric.InputError, match="never overwritten"):
            ferric.run_tddft(mol, obs, aux, n_roots=3, **m, **kw)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("reference", "xc"),
    [("uhf", None), ("rohf", None), ("uhf", "PBE")],
    ids=["uhf", "rohf", "uks"],
)
def test_u_gw_reads_its_reference_back_bit_identical(tmp_path, capfd, reference, xc):
    mol = _mol("nh2.xyz", multiplicity=2)
    obs, aux = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    path = tmp_path / "ref.npz"

    def run(**kw):
        return ferric.run_u_gw(mol, obs, aux, reference=reference, xc=xc, **kw)

    kw = _save_then_read(
        capfd,
        path,
        run,
        lambda r: (
            [r.ref_energy]
            + _floats(r.eps_qp_a)
            + _floats(r.eps_qp_b)
            + _floats(r.sigma_c_a)
            + _floats(r.sigma_c_b)
        ),
        lambda r: r.certificate,
    )
    before = path.read_bytes()
    other_ref = "uhf" if reference == "rohf" else "rohf"
    for args, extra in [
        ((mol, obs, aux), {"reference": other_ref, "xc": xc}),
        ((mol, obs, aux), {"reference": reference, "xc": "B3LYP" if xc else "PBE"}),
        (
            (mol, ferric.BasisSet.bundled("6-31g"), aux),
            {"reference": reference, "xc": xc},
        ),
        (
            (_mol("nh2.xyz", charge=1, multiplicity=3), obs, aux),
            {"reference": reference, "xc": xc},
        ),
    ]:
        with pytest.raises(ferric.InputError, match="never overwritten"):
            ferric.run_u_gw(*args, **extra, **kw)
    assert path.read_bytes() == before


def test_gw_on_a_ks_reference_reads_it_back_bit_identical(tmp_path, capfd):
    """G0W0@PBE from a read reference is G0W0@PBE from a fresh SCF bit for
    bit: v_xc is rebuilt from the read density on the reference's grids."""
    mol, obs, aux = _system("water.xyz", basis="sto-3g")
    path = tmp_path / "ref.npz"

    def run(**kw):
        return ferric.run_gw(mol, obs, aux, xc="PBE", **kw)

    kw = _save_then_read(
        capfd,
        path,
        run,
        lambda r: (
            [r.ref_energy] + _floats(r.eps_qp) + _floats(r.sigma_x) + _floats(r.sigma_c)
        ),
        lambda r: r.certificate,
    )
    before = path.read_bytes()
    for extra in [{"xc": "B3LYP"}, {"xc": None}]:
        with pytest.raises(ferric.InputError, match="never overwritten"):
            ferric.run_gw(mol, obs, aux, **extra, **kw)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("name", "multiplicity", "method"),
    [("water.xyz", 1, "rimp2"), ("nh2.xyz", 2, "rpa")],
    ids=["rhf", "uhf"],
)
def test_omega_ri_reads_its_reference_back_bit_identical(
    tmp_path, capfd, name, multiplicity, method
):
    mol = _mol(name, multiplicity=multiplicity)
    obs, aux = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    path = tmp_path / "ref.npz"

    def run(**kw):
        return ferric.run_omega_ri(mol, obs, aux, 0.1, method=method, **kw)

    kw = _save_then_read(capfd, path, run, lambda r: [r.rhf_energy, r.e_corr], None)
    before = path.read_bytes()
    with pytest.raises(ferric.InputError, match="never overwritten"):
        ferric.run_omega_ri(
            mol, ferric.BasisSet.bundled("6-31g"), aux, 0.1, method=method, **kw
        )
    assert path.read_bytes() == before


def test_reference_file_combinations_that_cannot_work_raise_on_the_newly_wired_drivers(
    tmp_path,
):
    mol, obs, aux = _system("water.xyz", basis="sto-3g")
    nh2 = _mol("nh2.xyz", multiplicity=2)
    p = str(tmp_path / "ref.npz")
    calls = [
        lambda **kw: ferric.run_tddft(mol, obs, aux, functional="PBE", **kw),
        lambda **kw: ferric.run_u_gw(nh2, obs, aux, **kw),
        lambda **kw: ferric.run_omega_ri(mol, obs, aux, 0.1, **kw),
        lambda **kw: ferric.run_gw(mol, obs, aux, xc="PBE", **kw),
    ]
    for call in calls:
        for kw, needle in [
            ({"reference_file": p, "save_reference": p}, "cannot both"),
            ({"read_reference": p, "save_reference": p}, "cannot both"),
            ({"read_reference_other_build": True}, "read only with"),
            ({"reference_file": " "}, "empty string"),
            ({"save_reference": str(tmp_path)}, "is a directory"),
        ]:
            with pytest.raises(ValueError, match=needle):
                call(**kw)
    assert not Path(p).exists()
