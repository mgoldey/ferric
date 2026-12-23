"""``run_rimp2(f12_cabs=...)``: the MP2-F12 correction (approximation 3C, fixed SP
amplitudes, exact Slater geminal or the STG-6G fit of it), the Python twin of the CLI ``[f12]`` section.

Helium / cc-pVDZ with the cc-pVQZ-RIFIT set as CABS, gamma 0.9: the correction
matches the independent numpy implementation in ``reference/mp2-f12/numpy_port``
(-0.011382845954 Ha), which the Rust unit test
``ferric-mp2/src/f12_mp2.rs::he_energy_matches_numpy_port`` pins as well.
"""

from __future__ import annotations

import ferric
import pytest

TIGHT = {"scf_energy_conv": 1e-12, "scf_density_conv": 1e-10}
NUMPY_PORT = -0.0113828459540


@pytest.fixture(scope="module")
def he():
    return ferric.Molecule.from_xyz_string("1\nhelium\nHe 0 0 0\n")


@pytest.fixture(scope="module")
def parts():
    b = ferric.BasisSet.bundled
    return {
        "basis": b("cc-pvdz"),
        "aux": b("cc-pvdz-ri"),
        "cabs": b("cc-pvqz-rifit"),
        "fit": b("cc-pvtz-rifit"),
    }


@pytest.fixture(scope="module")
def plain(he, parts):
    return ferric.run_rimp2(he, parts["basis"], parts["aux"], **TIGHT)


@pytest.fixture(scope="module")
def exact(he, parts):
    return ferric.run_rimp2(
        he, parts["basis"], parts["aux"], f12_cabs=parts["cabs"], f12_gamma=0.9, **TIGHT
    )


def test_the_correction_matches_the_numpy_anchor(exact):
    # the pair functional (V, X, B) is what the numpy port pins; the coupling to
    # the conventional doubles is added on top of it in f12_doubles
    assert exact.f12_doubles - exact.f12_coupling == pytest.approx(NUMPY_PORT, abs=1e-7)
    assert exact.f12_correction == pytest.approx(
        exact.f12_doubles + exact.f12_singles, abs=1e-14
    )
    assert exact.f12_singles < 0.0
    assert exact.f12_gamma == 0.9


def test_the_total_is_mp2_plus_the_correction_and_mp2_is_unchanged(plain, exact):
    assert exact.mp2_corr == plain.mp2_corr
    assert exact.rhf_energy == plain.rhf_energy
    assert exact.total_energy == pytest.approx(
        plain.total_energy + exact.f12_correction, abs=1e-12
    )
    assert plain.f12_correction is None and plain.f12_gamma is None


def test_the_certificate_is_capped_and_names_the_model(exact, plain):
    cert = exact.certificate
    assert cert["grade"] == "smoke"
    assert any(a["name"] == "f12" for a in cert["approximations"])
    assert plain.certificate["grade"] != "smoke"


def test_density_fitted_geminal_integrals_agree_to_the_fit_error(he, parts, exact):
    fitted = ferric.run_rimp2(
        he,
        parts["basis"],
        parts["aux"],
        f12_cabs=parts["cabs"],
        f12_gamma=0.9,
        f12_df_aux=parts["fit"],
        **TIGHT,
    )
    err = fitted.f12_doubles - exact.f12_doubles
    # about 1e-5 Ha of an 11 mEh correction (book section 10.12, DF table)
    assert 0.0 < abs(err) < 3e-5


def test_a_large_gamma_gives_a_vanishing_correction(he, parts, exact):
    r = ferric.run_rimp2(
        he,
        parts["basis"],
        parts["aux"],
        f12_cabs=parts["cabs"],
        f12_gamma=15.0,
        **TIGHT,
    )
    # The doubles scale away (gamma^-3 for the pair functional, gamma^-1 for the coupling):
    # 4.0 percent of the gamma = 0.9 value at gamma = 15. gamma stays <= 15 because libint's
    # Slater-geminal interpolation needs zeta^2/(4 rho) <= 1000 (2 gamma = zeta for F^2, and the
    # most diffuse helium pair has rho ~ 0.34): libint 2.7.2 (the Windows CI build) throws
    # beyond it, and 2.13 silently switches to a Gaussian fit of the kernel.
    assert abs(r.f12_doubles) < 0.05 * abs(exact.f12_doubles)


def test_gamma_needs_a_published_default_or_a_value(he, parts):
    with pytest.raises(ValueError, match="f12_gamma is required"):
        ferric.run_rimp2(he, parts["basis"], parts["aux"], f12_cabs=parts["cabs"])


def test_the_published_gamma_is_the_default_of_an_f12_basis(he):
    b = ferric.BasisSet.bundled
    r = ferric.run_rimp2(
        he, b("cc-pvdz-f12"), b("cc-pvdz-ri"), f12_cabs=b("cc-pvqz-rifit"), **TIGHT
    )
    assert r.f12_gamma == 0.9


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"with_gradient": True}, "energy"),
        ({"kappa": 0.1}, "energy"),
        ({"scf_jk": "rijk"}, "four-centre"),
        ({"k_builder": "cosx"}, "cosx"),
        ({"relativistic": "x2c1e"}, "nonrelativistic"),
        ({"local": "amplitude-threshold", "eps": 1e-4}, "local"),
    ],
)
def test_refusals_name_the_reason(he, parts, kw, msg):
    with pytest.raises(ValueError, match=msg):
        ferric.run_rimp2(
            he,
            parts["basis"],
            parts["aux"],
            f12_cabs=parts["cabs"],
            f12_gamma=0.9,
            **kw,
        )


def test_the_f12_keywords_need_f12_cabs(he, parts):
    with pytest.raises(ValueError, match="pass f12_cabs"):
        ferric.run_rimp2(he, parts["basis"], parts["aux"], f12_gamma=0.9)
    with pytest.raises(ValueError, match="pass f12_cabs"):
        ferric.run_rimp2(he, parts["basis"], parts["aux"], f12_df_aux=parts["fit"])


def test_an_open_shell_is_refused(parts):
    li = ferric.Molecule.from_xyz_string("1\nlithium\nLi 0 0 0\n", multiplicity=2)
    with pytest.raises(ValueError, match="closed-shell"):
        ferric.run_rimp2(
            li,
            ferric.BasisSet.bundled("cc-pvdz"),
            ferric.BasisSet.bundled("cc-pvdz-ri"),
            f12_cabs=parts["cabs"],
            f12_gamma=0.9,
        )


def test_the_stg6g_geminal_is_close_to_slater_and_has_its_own_grade(he, parts, exact):
    fit = ferric.run_rimp2(
        he,
        parts["basis"],
        parts["aux"],
        f12_cabs=parts["cabs"],
        f12_gamma=0.9,
        f12_geminal="stg-6g",
        **TIGHT,
    )
    assert fit.f12_doubles != exact.f12_doubles
    assert fit.f12_doubles == pytest.approx(exact.f12_doubles, rel=0.02)
    # the singles do not depend on the geminal
    assert fit.f12_singles == pytest.approx(exact.f12_singles, abs=1e-12)
    # the STG-6G route with exact integrals is the configuration tied to Psi4 mp2f12-1
    assert fit.certificate["grade"] == "proven_narrow"
    cert = {a["name"]: a for a in fit.certificate["approximations"]}
    assert "stg-6g" in str(cert["f12"])


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"f12_geminal": "gauss"}, "f12_geminal"),
        ({"f12_geminal": "stg-6g", "f12_df_aux": "fit"}, "exact four-index"),
    ],
)
def test_geminal_refusals(he, parts, kw, msg):
    kw = {k: (parts["fit"] if v == "fit" else v) for k, v in kw.items()}
    with pytest.raises(ValueError, match=msg):
        ferric.run_rimp2(
            he,
            parts["basis"],
            parts["aux"],
            f12_cabs=parts["cabs"],
            f12_gamma=0.9,
            **kw,
        )


def test_the_geminal_keyword_needs_f12_cabs(he, parts):
    with pytest.raises(ValueError, match="f12_cabs"):
        ferric.run_rimp2(he, parts["basis"], parts["aux"], f12_geminal="stg-6g")
