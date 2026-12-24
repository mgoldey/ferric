"""`elliptic_quadrature`: the frequency rule of the RPA correlation energies.

Anchor: `(2/pi) * integral of e/(w^2 + e^2)` over `[0, inf)` is 1 for every
`e > 0`, and the rule's stated bound must cover its error on `[emin, emax]`.
"""

import numpy as np
import pytest

import ferric


def _worst(n, lo, hi):
    w, dw, bound = ferric.elliptic_quadrature(n, lo, hi)
    w, dw = np.array(w), np.array(dw)
    e = np.geomspace(lo, hi, 301)[:, None]
    return np.abs(2 / np.pi * (dw * e / (w**2 + e**2)).sum(axis=1) - 1).max(), bound


@pytest.mark.parametrize("ratio", [1e2, 1e3, 1e4])
@pytest.mark.parametrize("n", [6, 10, 14])
def test_the_bound_covers_the_error_and_is_reached(n, ratio):
    worst, bound = _worst(n, 0.4, 0.4 * ratio)
    assert 0.5 * bound < worst < bound * (1 + 1e-4) + 1e-13


def test_default_size_is_converged_on_a_wide_range():
    worst, bound = _worst(20, 0.3, 300.0)
    assert worst < 1e-9 and bound < 1e-9


@pytest.mark.parametrize("args", [(0, 1.0, 2.0), (5, -1.0, 2.0), (5, 2.0, 1.0)])
def test_bad_intervals_raise(args):
    with pytest.raises(ValueError, match="elliptic quadrature"):
        ferric.elliptic_quadrature(*args)
