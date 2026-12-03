"""Adjoints of whole methods written as traced tensor programs.

The programs live in reference/ml/adjoint/methods.py (a prototype, not part of
the package); these tests pin the numbers its README quotes:

* LCCD: Lambda equals T for the symmetric (energy) functional, and the implicit
  gradient agrees with finite differences that RE-SOLVE the amplitudes, for the
  symmetric and a non-symmetric functional;
* RI-MP2: the nuclear gradient assembled from the adjoint tensors, the native
  Z-vector (`Cphf`) and derivative integrals agrees with `run_rimp2`'s analytic
  gradient, both through the Hylleraas-stationary program and through the
  implicit wrapper on the plain (non-stationary) energy.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

ADJ = Path(__file__).resolve().parents[3] / "reference" / "ml" / "adjoint"
pytestmark = pytest.mark.skipif(
    not ADJ.exists(), reason="reference/ml/adjoint not present"
)


def _load(name):
    sys.path.insert(0, str(ADJ))
    try:
        spec = importlib.util.spec_from_file_location(f"adj_{name}", ADJ / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"adj_{name}"] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(ADJ))


@pytest.fixture(scope="module")
def methods():
    return _load("methods")


def test_lccd_lambda_equals_t_and_gradients_match_fd(methods):
    """Symmetric Jacobian => Lambda = T (to 1e-10); implicit gradients match
    finite differences of the re-solved energy (1e-8) for both functionals."""
    r = methods.lccd_checks(4, 6, n_fd=4)
    assert r["residual_max"] < 1e-12
    assert r["lambda_minus_T_rel"] < 1e-10
    assert r["fd_symmetric_rel"] < 1e-8
    assert r["fd_weighted_rel"] < 1e-8
    # the non-symmetric functional's Lambda is NOT T/4: the check is not vacuous
    assert r["weighted_lambda_minus_T_rel"] > 1.0


@pytest.fixture(scope="module")
def rimp2(methods):
    mod = _load("rimp2_gradient")
    mol = ferric.Molecule.from_xyz_string(mod.WATER)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ref = mod.Reference(mol, bs, aux)
    ana = ferric.run_rimp2(
        mol, bs, aux, with_gradient=True, scf_density_conv=1e-12, scf_energy_conv=1e-13
    )
    return mod, mol, ref, ana


@pytest.mark.parametrize("mode", ["stationary", "implicit"])
def test_rimp2_nuclear_gradient_matches_native_analytic(rimp2, mode):
    mod, mol, ref, ana = rimp2
    e, grads, _ = mod.adjoint_gradients(ref, mode)
    assert abs(e + mol.nuclear_repulsion() - ana.total_energy) < 1e-10
    grad, parts = mod.assemble(ref, grads)
    assert np.abs(grad - ana.gradient()).max() < 5e-8
    # the orbital-response (Z-vector) term is large: dropping it is wrong by 1e-2
    nz = (parts["explicit"] + parts["term1"]).reshape(-1, 3)
    assert np.abs(nz - ana.gradient()).max() > 1e-3
    assert np.abs(grad.sum(axis=0)).max() < 1e-9  # translational invariance


def test_adjoint_programs_emit_rust(rimp2, methods):
    from ferric import tensor_adjoint as ta

    mod, _, ref, _ = rimp2
    _, _, hyl = methods.rimp2_programs(ref.nao, ref.no, ref.nv, ref.naux)
    src = ta.vjp(hyl, wrt=range(1, 7), primal=True).to_rust("rimp2_energy_vjp")
    assert src.count("einsum!(") > 40 and "pub fn rimp2_energy_vjp(" in src
