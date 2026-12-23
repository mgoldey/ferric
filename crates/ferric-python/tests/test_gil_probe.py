"""`gil_probe` tells a held GIL from a released one, also on a busy machine."""

import ctypes
import sys

import pytest
from gil_probe import assert_releases_gil

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="uses libc usleep")


def _held(seconds):
    ctypes.PyDLL(None).usleep(int(seconds * 1e6))  # PyDLL keeps the GIL


def _released(seconds):
    ctypes.CDLL(None).usleep(int(seconds * 1e6))


def test_a_released_call_passes():
    assert_releases_gil(lambda: _released(0.3))


def test_a_pause_in_one_call_of_several_passes():
    """As when the machine is busy: the pause is not there in every call."""
    parts = iter([_held, _released])
    assert_releases_gil(lambda: next(parts)(0.3))


@pytest.mark.parametrize(
    "parts",
    [(_held,), (_held, _released), (_released, _held)],
    ids=["whole", "first half", "second half"],
)
def test_a_held_gil_fails(parts):
    with pytest.raises(AssertionError, match="the GIL is held"):
        assert_releases_gil(lambda: [part(0.6 / len(parts)) for part in parts])
