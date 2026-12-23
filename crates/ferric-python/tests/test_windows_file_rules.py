"""conftest.windows_file_rules refuses what Windows refuses, and only that."""

import os
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="the emulation reads /proc; Windows needs none"
)


def test_a_read_only_descriptor_cannot_be_flushed(tmp_path):
    path = tmp_path / "a"
    path.write_bytes(b"x")
    for flags, refused in ((os.O_RDONLY, True), (os.O_RDWR, False)):
        fd = os.open(path, flags)
        try:
            if refused:
                with pytest.raises(OSError, match="read-only"):
                    os.fsync(fd)
            else:
                os.fsync(fd)
        finally:
            os.close(fd)


@pytest.mark.parametrize("move", ["replace", "rename"])
def test_a_file_in_use_cannot_be_renamed(tmp_path, move):
    src, dst = tmp_path / "a.npy", tmp_path / "b.npy"
    store = np.lib.format.open_memmap(src, mode="w+", dtype=np.float64, shape=(4,))
    with pytest.raises(PermissionError):
        getattr(os, move)(src, dst)
    del store
    with open(src, "rb"), pytest.raises(PermissionError):
        getattr(os, move)(src, dst)
    getattr(os, move)(src, dst)
    assert dst.exists()
