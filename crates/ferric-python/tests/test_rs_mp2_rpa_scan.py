"""run_rs_mp2_rpa with list-valued omega / formulation: one SCF, a list of
results, each bit-identical to the matching scalar call."""

import ferric
import pytest

_WATER = "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
_FORMS = ["lr-rings", "mixed-rings"]
_OMEGAS = [0.2, 0.42]
_FIELDS = (
    "total_energy",
    "e_corr",
    "e_mp2_full",
    "e_sr_mp2",
    "e_lr_mp2",
    "e_dmp2_lr",
    "e_drpa_lr",
    "e_corr_split",
    "e_corr_naive",
    "e_delta_drpa_full",
    "e_delta_drpa_sr",
)


def _args():
    mol = ferric.Molecule.from_xyz_string(_WATER)
    return (
        mol,
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def test_scan_matches_scalar_calls_bitwise():
    mol, bs, aux = _args()
    scan = ferric.run_rs_mp2_rpa(mol, bs, aux, omega_ang=_OMEGAS, formulation=_FORMS)
    assert isinstance(scan, list) and len(scan) == 4
    k = 0
    for w in _OMEGAS:
        for f in _FORMS:
            one = ferric.run_rs_mp2_rpa(mol, bs, aux, omega_ang=w, formulation=f)
            assert not isinstance(one, list)
            for name in _FIELDS:
                assert getattr(scan[k], name) == getattr(one, name), (w, f, name)
            k += 1


def test_earlier_formulation_names_select_the_same_runs():
    mol, bs, aux = _args()
    new = ferric.run_rs_mp2_rpa(mol, bs, aux, omega_ang=0.42, formulation=_FORMS)
    old = ferric.run_rs_mp2_rpa(
        mol, bs, aux, omega_ang=0.42, formulation=["delta-lr", "coupled-rings"]
    )
    assert [r.formulation for r in new] == _FORMS
    assert [r.formulation for r in old] == _FORMS
    for a, b in zip(new, old, strict=True):
        for name in _FIELDS:
            assert getattr(a, name) == getattr(b, name), name
        assert a.e_corr_naive == a.e_corr_split
        detail = [x["detail"] for x in b.certificate["approximations"]]
        assert any(d.endswith(f", {b.formulation}") for d in detail), detail
    split = new[0].e_corr_split
    assert split == new[0].e_sr_mp2 + new[0].e_drpa_lr
    assert new[1].e_corr_split is None


def test_scalar_calls_return_one_result():
    mol, bs, aux = _args()
    assert not isinstance(ferric.run_rs_mp2_rpa(mol, bs, aux), list)
    # A one-element list is still a scan.
    r = ferric.run_rs_mp2_rpa(mol, bs, aux, omega_ang=[0.42])
    assert isinstance(r, list) and len(r) == 1


@pytest.mark.parametrize(
    "kwargs, needle",
    [
        ({"omega": []}, "empty"),
        ({"formulation": []}, "empty"),
        ({"formulation": ["lr-rings", "nope"]}, "unknown formulation"),
        ({"formulation": "split"}, '"lr-rings" or "mixed-rings"'),
        ({"formulation": ["lr-rings", "delta-lr"]}, "twice"),
        ({"omega": [0.2], "attenuator": "terf"}, "terf_omega"),
        ({"terf_omega": [0.2, 0.4]}, "attenuator"),
        ({"omega": [0.2, -1.0]}, "omega"),
        ({"omega": 0.6, "attenuator": "terf"}, "omega is not used"),
        ({"r0": 2.0}, "belong to the terf split"),
        ({"terf_omega": 0.5}, "belong to the terf split"),
        ({"r0": 2.0, "attenuator": "erf"}, "belong to the terf split"),
        ({"r0": [1.0, 2.0]}, "r0"),
        ({"attenuator": "both", "omega": 0.42}, "r0"),
        ({"n_quad": 0}, "n_quad"),
        ({"formulation": ["lr-rings", "lr-rings"]}, "twice"),
    ],
)
def test_scan_misuse_is_a_value_error(kwargs, needle):
    mol, bs, aux = _args()
    with pytest.raises(ValueError, match=needle):
        ferric.run_rs_mp2_rpa(mol, bs, aux, **kwargs)


def test_n_quad_reaches_the_rings():
    mol, bs, aux = _args()
    default = ferric.run_rs_mp2_rpa(mol, bs, aux)
    assert ferric.run_rs_mp2_rpa(mol, bs, aux, n_quad=20).e_corr == default.e_corr
    few = ferric.run_rs_mp2_rpa(mol, bs, aux, n_quad=6)
    assert few.e_mp2_full == default.e_mp2_full
    assert abs(few.e_drpa_lr - default.e_drpa_lr) > 1e-10


@pytest.mark.needs_terf
def test_open_shell_both_scan_matches_the_separate_scans_bitwise():
    mol = ferric.Molecule.from_xyz_string("2\n\nO 0 0 0\nH 0 0 0.97\n", multiplicity=2)
    _, bs, aux = _args()
    both = ferric.run_rs_mp2_rpa(
        mol, bs, aux, omega_ang=_OMEGAS, r0=[1.2], attenuator="both", formulation=_FORMS
    )
    erf = ferric.run_rs_mp2_rpa(mol, bs, aux, omega_ang=_OMEGAS, formulation=_FORMS)
    terf = ferric.run_rs_mp2_rpa(
        mol, bs, aux, r0=[1.2], attenuator="terf", formulation=_FORMS
    )
    assert len(both) == 6 and both[0].reference == "UHF"
    for got, ref in zip(both, erf + terf):
        assert got.e_singles is None
        for name in _FIELDS:
            assert getattr(got, name) == getattr(ref, name), name
