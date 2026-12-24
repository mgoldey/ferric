"""The ``qp_continuation`` and ``contour_max_w_evals`` keywords of ``run_gw``.

``"contour"`` (the default) solves every state by contour deformation with
the real-frequency W, for closed- and open-shell references alike;
``"pade"`` takes the Thiele-Pade value for every state; ``"hybrid"`` keeps
the Thiele-Pade value for a state within 0.6 Ha of eps_F unless the fit
amplifies its node errors by more than 1e6, and solves every other state by
contour deformation. Anything else, and a zero evaluation cap, raise
``ValueError``. The numerics are tested in Rust
(``crates/ferric-gw/tests/contour_deformation.rs``,
``crates/ferric-gw/tests/validation_gw.rs``); this file checks the keywords
reach the solver.
"""

from __future__ import annotations

import ferric
import numpy as np
import pytest

WATER = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"
# HOMO-2 .. LUMO+2 of water (5 occupied): the HOMO and LUMO are well inside
# the 0.6 Ha window, the outer states of a minimal basis are not.
QP_MOS = (2, 7)


@pytest.fixture(scope="module")
def runs():
    mol = ferric.Molecule.from_xyz_string(WATER)
    bs = ferric.BasisSet.bundled("sto-3g")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    out = {}
    for cont in (None, "pade", "hybrid", "contour", "Contour"):
        out[cont] = ferric.run_gw(
            mol, bs, aux, qp_mos=QP_MOS, n_quad=40, qp_continuation=cont
        )
    return mol, bs, aux, out


def test_default_is_contour(runs):
    _, _, _, out = runs
    assert np.array_equal(out[None].eps_qp, out["contour"].eps_qp)
    # Not vacuous: the hybrid route carries the Thiele bits at the HOMO.
    assert not np.array_equal(out[None].eps_qp, out["hybrid"].eps_qp)


def test_open_shell_default_is_contour():
    oh = ferric.Molecule.from_xyz_string("2\n\nO 0 0 0\nH 0 0 0.97\n", multiplicity=2)
    bs, aux = ferric.BasisSet.bundled("sto-3g"), ferric.BasisSet.bundled("cc-pvdz-ri")
    out = {
        cont: ferric.run_u_gw(
            oh, bs, aux, qp_mos=(3, 6), n_quad=40, qp_continuation=cont
        )
        for cont in (None, "contour", "hybrid")
    }
    for spin in ("eps_qp_a", "eps_qp_b"):
        assert np.array_equal(
            getattr(out[None], spin), getattr(out["contour"], spin)
        ), spin
    assert not all(
        np.array_equal(getattr(out[None], s), getattr(out["hybrid"], s))
        for s in ("eps_qp_a", "eps_qp_b")
    )


def test_spelling_is_case_insensitive(runs):
    _, _, _, out = runs
    assert np.array_equal(out["contour"].eps_qp, out["Contour"].eps_qp)


def test_hybrid_takes_each_state_from_pade_or_contour(runs):
    _, _, _, out = runs
    pade, hyb, cont = (out[k].eps_qp for k in ("pade", "hybrid", "contour"))
    homo = out["pade"].mo_indices.index(4)
    # The HOMO is 0.4 Ha or less from eps_F at STO-3G: the Thiele bits.
    assert hyb[homo] == pade[homo]
    for k in range(len(hyb)):
        assert hyb[k] == pade[k] or hyb[k] == cont[k], k
    # The routes differ somewhere, or the keyword never reached the solver.
    assert not np.array_equal(pade, cont)


@pytest.mark.parametrize("bad", ["cd", "pade-contour", ""])
def test_unknown_continuation_is_an_error(runs, bad):
    mol, bs, aux, _ = runs
    with pytest.raises(ValueError, match="qp_continuation"):
        ferric.run_gw(mol, bs, aux, qp_mos=QP_MOS, n_quad=40, qp_continuation=bad)


def test_zero_evaluation_cap_is_an_error(runs):
    mol, bs, aux, _ = runs
    with pytest.raises(ValueError, match="contour_max_w_evals"):
        ferric.run_gw(mol, bs, aux, qp_mos=QP_MOS, n_quad=40, contour_max_w_evals=0)


def test_bad_option_is_rejected_before_the_reference_runs(runs, tmp_path):
    # An invalid option must fail before the SCF, so no reference file is written.
    mol, bs, aux, _ = runs
    ref = tmp_path / "ref.bin"
    with pytest.raises(ValueError, match="qp_continuation"):
        ferric.run_gw(mol, bs, aux, qp_continuation="nope", save_reference=str(ref))
    assert not ref.exists()


@pytest.mark.parametrize("fn", ["run_gw", "run_u_gw"])
def test_continuation_options_are_keyword_only(fn):
    # Appending them as keyword-only keeps every pre-existing positional slot.
    import inspect

    params = inspect.signature(getattr(ferric, fn)).parameters
    tail = ["qp_continuation", "contour_max_w_evals", "df_j_aux", "df_k_aux"]
    if fn == "run_u_gw":
        tail.append("scf_mom_after_iter")
    for name in tail:
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
    assert list(params)[-len(tail) :] == tail
    assert list(params).index("frozen_core") == list(params).index("qp_newton_damp") + 1
