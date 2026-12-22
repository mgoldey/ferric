"""`AoIntegrals.eri_rows(row_start, row_stop)`: rows of the AO tensor.

Reference: the slice of `AoIntegrals.eri()`, which is built by a separate
quartet loop. Both evaluate a quartet to 1e-14 or better, so they agree to
1e-12 on elements below 10 Ha.
"""

from __future__ import annotations

import ferric
import numpy as np
import pytest

WATER = "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n"


@pytest.fixture(scope="module")
def ints():
    mol = ferric.Molecule.from_xyz_string(WATER)
    return ferric.AoIntegrals(mol, ferric.BasisSet.bundled("6-31g"))


@pytest.mark.parametrize("op,omega", [("coulomb", None), ("erfc", 0.3)])
def test_rows_are_the_slice_of_eri(ints, op, omega):
    full = np.asarray(ints.eri(operator=op, omega=omega))
    n = full.shape[0]
    assert np.abs(full).max() > 0.1
    # 3..6 starts inside the oxygen p shells.
    for lo, hi in [(0, n), (0, 1), (3, 6), (n - 2, n)]:
        rows = np.asarray(ints.eri_rows(lo, hi, operator=op, omega=omega))
        assert rows.shape == (hi - lo, n, n, n)
        np.testing.assert_allclose(rows, full[lo:hi], rtol=0, atol=1e-12)


def test_a_row_has_the_same_bits_in_every_range(ints):
    n = np.asarray(ints.eri_rows(0, 1)).shape[1]
    whole = np.asarray(ints.eri_rows(0, n))
    for width in (1, 4, 5):
        cut = [
            np.asarray(ints.eri_rows(lo, min(lo + width, n)))
            for lo in range(0, n, width)
        ]
        np.testing.assert_array_equal(np.concatenate(cut), whole)


def test_an_empty_or_outside_range_is_refused(ints):
    n = np.asarray(ints.eri_rows(0, 1)).shape[1]
    for lo, hi in [(2, 2), (3, 2), (0, n + 1)]:
        with pytest.raises(ValueError, match="not a range"):
            ints.eri_rows(lo, hi)
