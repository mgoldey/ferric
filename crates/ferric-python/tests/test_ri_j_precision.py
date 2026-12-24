"""`ri_j_precision` / `scf_ri_j_precision`: the RI-J tensor storage precision.

The default is f64 for every task; "f32" and "f64" are honoured as given on
every surface and reported by the result (`ri_j_precision`, the certificate's
`ri-j` entry, which also says why);
anything else raises ValueError before any integral.
"""

import ferric
import pytest

JK = "def2-universal-jkfit"
WATER = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n"


def _water():
    return ferric.Molecule.from_xyz_string(WATER)


def _ri_j_detail(r, name="ri-j"):
    (a,) = [a for a in r.certificate["approximations"] if a["name"] == name]
    return a["detail"]


def test_run_dft_default_is_f64_and_explicit_values_are_honoured():
    bs = ferric.BasisSet.bundled("sto-3g")
    d = ferric.run_dft(_water(), bs, "PBE", df_j_aux=JK)
    f32 = ferric.run_dft(_water(), bs, "PBE", df_j_aux=JK, ri_j_precision="f32")
    f64 = ferric.run_dft(_water(), bs, "PBE", df_j_aux=JK, ri_j_precision="f64")
    assert d.ri_j_precision == "f64"
    assert f32.ri_j_precision == "f32"
    assert f64.ri_j_precision == "f64"
    assert _ri_j_detail(d).endswith("f64 tensor storage (requested f64: default)")
    assert _ri_j_detail(f64).endswith("f64 tensor storage (requested f64: explicit)")
    assert d.e_scf == f64.e_scf
    assert d.e_scf != f32.e_scf
    # The f32 shift is the µEh-scale storage error, not a different method.
    assert abs(d.e_scf - f32.e_scf) < 1e-5


def test_run_rhf_honours_the_kwarg_and_reports_no_precision_without_ri_j():
    bs = ferric.BasisSet.bundled("sto-3g")
    r = ferric.run_rhf(
        _water(), bs, df_j_aux="def2-universal-jkfit", ri_j_precision="f64"
    )
    assert r.ri_j_precision == "f64"
    r = ferric.run_rhf(_water(), bs, df_j_aux="def2-universal-jkfit")
    assert r.ri_j_precision == "f64"
    # Exact Coulomb: no RI-J tensor, nothing to report.
    assert ferric.run_rhf(_water(), bs).ri_j_precision is None


@pytest.mark.parametrize("waters, tight_gb", [(1, 8e-6), (6, 1e-3)])
def test_size_and_budget_change_neither_precision_nor_energy(waters, tight_gb):
    """PBE RI-J of a small and a larger molecule, with room and with a budget
    below the stored f64 tensor. With the f32 default (before 2026-12-23) the
    runs with room stored f32 and the tight ones ran f64."""
    lines = [
        f"{el} {x + 3.0 * i} {y} {z}"
        for i in range(waters)
        for el, x, y, z in (
            ("O", 0.0, 0.0, 0.1173),
            ("H", 0.0, 0.7572, -0.4692),
            ("H", 0.0, -0.7572, -0.4692),
        )
    ]
    mol = ferric.Molecule.from_xyz_string(f"{len(lines)}\n\n" + "\n".join(lines) + "\n")
    bs = ferric.BasisSet.bundled("sto-3g")
    roomy, tight = (
        ferric.run_dft(
            mol,
            bs,
            "PBE",
            energy_conv=1e-11,
            density_conv=1e-9,
            memory_budget_gb=gb,
            df_j_aux=JK,
        )
        for gb in (3.0, tight_gb)
    )
    for r in (roomy, tight):
        assert r.ri_j_precision == "f64"
        assert _ri_j_detail(r).endswith("(requested f64: default)")
    names = [
        [a["name"] for a in r.certificate["approximations"]] for r in (roomy, tight)
    ]
    assert names[0] == names[1]
    assert abs(roomy.e_scf - tight.e_scf) < 1e-9


@pytest.mark.parametrize("bad", ["F32", "single", "fp64", ""])
def test_an_unknown_value_raises(bad):
    bs = ferric.BasisSet.bundled("sto-3g")
    with pytest.raises(ValueError, match="ri_j_precision"):
        ferric.run_dft(_water(), bs, "PBE", ri_j_precision=bad)
    with pytest.raises(ValueError, match="ri_j_precision"):
        ferric.run_rimp2(
            _water(),
            bs,
            ferric.BasisSet.bundled("cc-pvdz-ri"),
            scf_jk="rijk",
            scf_ri_j_precision=bad,
        )


def test_frequencies_default_to_f64_and_honour_an_explicit_f32():
    # A PBE geometry task takes RI-J by default; "auto" runs the analytic moving-grid Hessian,
    # whose reference SCF the certificate describes.
    d = ferric.run_frequencies(_water(), "sto-3g", xc="PBE")
    f32 = ferric.run_frequencies(_water(), "sto-3g", xc="PBE", scf_ri_j_precision="f32")
    f64 = ferric.run_frequencies(_water(), "sto-3g", xc="PBE", scf_ri_j_precision="f64")
    # A task certificate carries its reference SCF's entries as "scf <name>".
    assert _ri_j_detail(d, "scf ri-j").endswith(
        "f64 tensor storage (requested f64: default)"
    )
    assert _ri_j_detail(f32, "scf ri-j").endswith(
        "f32 tensor storage (requested f32: explicit)"
    )
    assert _ri_j_detail(f64, "scf ri-j").endswith(
        "f64 tensor storage (requested f64: explicit)"
    )
    assert d.energy == f64.energy
    assert d.energy != f32.energy
    assert d.frequencies == f64.frequencies
    # The same molecule as a single point has exact J: no RI-J tensor.
    sp = ferric.run_dft(_water(), ferric.BasisSet.bundled("sto-3g"), "PBE")
    assert sp.ri_j_precision is None


def test_qmmm_optimize_defaults_to_f64_and_honours_an_explicit_f32():
    sys = ferric.QmmmSystem(
        ["O", "H", "H"],
        [(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)],
        [0.0, 0.0, 0.0],
        qm_indices=[0, 1, 2],
    )

    def first_energy(**kw):
        r = ferric.run_optimize_qmmm(
            sys, "sto-3g", method="rks", xc="PBE", max_steps=1, **kw
        )
        return r.energies()[0]

    d = first_energy()
    assert d == first_energy(scf_ri_j_precision="f64")
    assert d != first_energy(scf_ri_j_precision="f32")


@pytest.mark.parametrize("driver", ["run_saddle", "run_irc"])
def test_saddle_and_irc_take_a_strict_scf_ri_j_precision(driver):
    args = (_water(), "sto-3g") + (([0.0] * 9,) if driver == "run_irc" else ())
    with pytest.raises(ValueError, match="ri_j_precision"):
        getattr(ferric, driver)(*args, xc="PBE", scf_ri_j_precision="half")
