"""`run_rt_tddft` through the bindings: the kick spectrum against `run_tddft`,
and the refusals. The numerics are tested in crates/ferric-rt/tests/rt.rs."""

import ferric
import numpy as np
import pytest


@pytest.fixture(scope="module")
def h2():
    mol = ferric.Molecule.from_xyz_string("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1)
    return mol, ferric.BasisSet.bundled("sto-3g")


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_step": 3}, "unexpected keyword argument 'n_step'"),
        ({"dt": "0.1"}, "argument 'dt'"),
    ],
)
def test_bad_keywords_are_type_errors(h2, kwargs, message):
    mol, basis = h2
    with pytest.raises(TypeError, match=message):
        ferric.run_rt_tddft(mol, basis, **kwargs)


def test_kick_peak_is_the_tdhf_root(h2):
    mol, basis = h2
    r = ferric.run_rt_tddft(mol, basis, dt=0.1, n_steps=1500, scf_density_conv=1e-10)
    assert r.times.shape == r.energy.shape == (1501,)
    assert r.dipole.shape == r.field.shape == (1501, 3)
    assert np.abs(r.electrons - 2.0).max() < 1e-10
    omega, alpha, strength = r.spectrum(omega_max=1.5, n_omega=3001)
    assert alpha.dtype == np.complex128
    root = ferric.run_tddft(mol, basis, n_roots=1, method="casida").excitation_energies[
        0
    ]
    # 150 au resolves a single line far better than this.
    assert abs(omega[np.argmax(strength)] - root) < 3e-3
    assert r.certificate["grade"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"functional": "tpss"}, "meta-GGA"),
        ({"functional": "hse06"}, "range-separated"),
        ({"field": "gaussian", "amplitude": 0.1, "omega": 0.5}, "center"),
        ({"field": "kick", "omega": 0.5}, "does not read omega"),
        ({"dt": -0.1}, "dt must be positive"),
    ],
)
def test_refusals(h2, kwargs, message):
    mol, basis = h2
    with pytest.raises(ValueError, match=message):
        ferric.run_rt_tddft(mol, basis, **kwargs)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_omega": 0}, "n_omega must be at least 2"),
        ({"n_omega": 1}, "n_omega must be at least 2"),
        ({"omega_max": 0.0}, "omega_max must be positive"),
        ({"omega_max": float("inf")}, "omega_max must be positive"),
        ({"damping": float("nan")}, "damping must not be negative"),
        ({"damping": -0.1}, "damping must not be negative"),
    ],
)
def test_spectrum_settings_are_refused(h2, kwargs, message):
    mol, basis = h2
    r = ferric.run_rt_tddft(mol, basis, dt=0.2, n_steps=10)
    with pytest.raises(ValueError, match=message):
        r.spectrum(**kwargs)
