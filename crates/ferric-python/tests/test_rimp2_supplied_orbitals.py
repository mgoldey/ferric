"""run_rimp2(local="amplitude-threshold", orbitals=(C, e), reference_energy=E):
the amplitude-threshold local MP2 on orbitals the caller supplies, with no SCF
of its own. On the orbitals of the SCF the driver would have solved it gives
that run's correlation energy; everything that configures the skipped SCF, and
orbitals that are not an orthonormal set, are refused.
"""

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

JK = "def2-universal-jkfit"


@pytest.fixture(scope="module")
def water():
    mol = ferric.Molecule.from_xyz("testdata/molecules/water.xyz")
    basis = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ref = ferric.run_rhf(
        mol, basis, df_j_aux=JK, df_k_aux=JK, energy_conv=1e-11, density_conv=1e-9
    )
    c = np.asarray(ref.mo_coefficients())
    e = np.asarray(ref.orbital_energies())
    return mol, basis, aux, ref.energy, c, e


def _local(mol, basis, aux, **kw):
    return ferric.run_rimp2(mol, basis, aux, local="amplitude-threshold", **kw)


@pytest.mark.parametrize("eps", [0.0, 1e-5])
def test_supplied_scf_orbitals_reproduce_the_driver_run(water, eps):
    """The same orbitals give the same local energy whether the driver
    solved them (scf_jk="rijk") or the caller passed them in."""
    mol, basis, aux, e_ref, c, e = water
    own = _local(mol, basis, aux, eps=eps, scf_jk="rijk", jk_auxbasis=JK)
    sup = _local(mol, basis, aux, eps=eps, orbitals=(c, e), reference_energy=e_ref)
    assert sup.mp2_corr == pytest.approx(own.mp2_corr, abs=1e-7)
    assert sup.rhf_energy == e_ref
    assert sup.total_energy == pytest.approx(e_ref + sup.mp2_corr, abs=1e-12)
    assert sup.reference == "supplied"
    assert own.reference == "RHF"


def test_eps_zero_on_supplied_orbitals_is_exact_attenuated_rimp2(water):
    """eps=0 keeps every amplitude: the attenuated local run on supplied
    orbitals equals the exact attenuated RI-MP2 on the same SCF."""
    mol, basis, aux, e_ref, c, e = water
    exact = ferric.run_attenuated_rimp2(
        mol,
        basis,
        aux,
        omega_ang=0.42,
        scf_jk="rijk",
        jk_auxbasis=JK,
        scf_energy_conv=1e-11,
    )
    sup = _local(
        mol,
        basis,
        aux,
        eps=0.0,
        att_operator="erfc",
        omega=0.42,
        orbitals=(c, e),
        reference_energy=e_ref,
    )
    assert sup.mp2_corr == pytest.approx(exact.mp2_corr, abs=1e-7)


def test_supplied_reference_is_declared_in_the_certificate(water):
    mol, basis, aux, e_ref, c, e = water
    sup = _local(mol, basis, aux, eps=1e-5, orbitals=(c, e), reference_energy=e_ref)
    cert = sup.certificate
    assert cert["grade"] == "ungraded"
    assert any("ferric did not solve or check the SCF" in w for w in cert["warnings"])


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"reference_energy": None}, "needs reference_energy"),
        ({"local": None}, "local model only"),
        ({"scf_jk": "rijk"}, "scf_jk"),
        ({"k_builder": "direct"}, "k_builder"),
        ({"reference_file": "x.npz"}, "reference_file"),
    ],
)
def test_refusals(water, kw, match):
    mol, basis, aux, e_ref, c, e = water
    args = {
        "local": "amplitude-threshold",
        "eps": 1e-5,
        "orbitals": (c, e),
        "reference_energy": e_ref,
    }
    args.update(kw)
    if args["local"] is None:
        del args["local"], args["eps"]
    if args["reference_energy"] is None:
        del args["reference_energy"]
    with pytest.raises(ValueError, match=match):
        ferric.run_rimp2(mol, basis, aux, **args)


def test_reference_energy_alone_is_refused(water):
    mol, basis, aux, e_ref, _, _ = water
    with pytest.raises(ValueError, match="only with orbitals"):
        _local(mol, basis, aux, eps=1e-5, reference_energy=e_ref)


def test_non_orthonormal_orbitals_are_refused(water):
    mol, basis, aux, e_ref, c, e = water
    with pytest.raises(ValueError, match="not orthonormal"):
        _local(
            mol, basis, aux, eps=1e-5, orbitals=(1.01 * c, e), reference_energy=e_ref
        )


def test_unsorted_energies_are_refused(water):
    mol, basis, aux, e_ref, c, e = water
    with pytest.raises(ValueError, match="ascending"):
        _local(
            mol,
            basis,
            aux,
            eps=1e-5,
            orbitals=(c[:, ::-1], e[::-1]),
            reference_energy=e_ref,
        )


def test_wrong_shape_is_refused(water):
    mol, basis, aux, e_ref, c, e = water
    with pytest.raises(ValueError, match="columns of C"):
        _local(mol, basis, aux, eps=1e-5, orbitals=(c, e[:-1]), reference_energy=e_ref)
    with pytest.raises(ValueError, match="expected"):
        _local(mol, basis, aux, eps=1e-5, orbitals=(c[:-1], e), reference_energy=e_ref)
