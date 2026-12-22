"""TddftResult.transition_dipoles / dominant_pairs / x_amplitudes, y_amplitudes.

The numbers are validated against PySCF `td.transition_dipole()` in
crates/ferric-tddft/tests/validation_tddft_character.rs; this file pins that
the binding exposes them consistently: |dipole|^2 reproduces the oscillator
strengths, the pair weights of a root sum to at most 1 and are the squared
amplitudes, and the amplitudes appear only with `amplitudes=True`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def system():
    mol = ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/h2co.xyz"))
    return mol, ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")


@pytest.mark.parametrize("method", ["tda", "casida"])
def test_dipoles_pairs_and_amplitudes_are_consistent(system, method):
    mol, bs, aux = system
    r = ferric.run_tddft(
        mol, bs, aux, n_roots=4, method=method, solver="davidson", amplitudes=True
    )
    mu = r.transition_dipoles
    assert mu.shape == (4, 3)
    f = 2.0 / 3.0 * np.asarray(r.excitation_energies) * (mu**2).sum(axis=1)
    assert np.allclose(f, r.oscillator_strengths, atol=1e-12)
    x = r.x_amplitudes
    assert (r.y_amplitudes is None) == (method == "tda")
    y = np.zeros_like(x) if method == "tda" else r.y_amplitudes
    w = x * x - y * y
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-8)
    for k, pairs in enumerate(r.dominant_pairs):
        assert 1 <= len(pairs) <= 3
        assert sum(p[3] for p in pairs) <= 1.0 + 1e-12
        assert all(p[0] is None and p[3] > 0.1 for p in pairs)
        assert pairs[0][3] == pytest.approx(w[k].max(), abs=1e-12)


def test_amplitudes_are_off_by_default_and_unrestricted_pairs_carry_spin():
    mol = ferric.Molecule.from_xyz(
        str(ROOT / "testdata/molecules/nh2.xyz"), multiplicity=2
    )
    bs, aux = ferric.BasisSet.bundled("6-31g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    r = ferric.run_tddft(mol, bs, aux, n_roots=3, solver="davidson")
    assert r.x_amplitudes is None and r.y_amplitudes is None
    spins = {p[0] for pairs in r.dominant_pairs for p in pairs}
    assert spins <= {"alpha", "beta"} and spins
