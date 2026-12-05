"""Atomic writers: `_util._atomic_write` (loaded in isolation, no compiled
extension needed) and `mo.stream_ov`'s partial-then-rename (needs the package,
hence the extension, to import `ferric.mo`; uses a fake integrals object)."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_UTIL = Path(__file__).resolve().parents[1] / "python" / "ferric" / "_util.py"
_spec = importlib.util.spec_from_file_location("ferric_util_isolated", _UTIL)
util = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(util)


def test_atomic_write_roundtrip_no_tmp_left(tmp_path):
    p = tmp_path / "a.txt"
    util._atomic_write(p, "héllo\n")
    assert p.read_text(encoding="utf-8") == "héllo\n"
    assert [x.name for x in tmp_path.iterdir()] == ["a.txt"]


def test_atomic_write_failure_keeps_old_file(tmp_path, monkeypatch):
    p = tmp_path / "a.txt"
    p.write_text("old")

    def boom(fd):
        raise OSError("disk gone")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError):
        util._atomic_write(p, "new")
    assert p.read_text() == "old"
    assert [x.name for x in tmp_path.iterdir()] == ["a.txt"]


class _FakeIter:
    naux, path, batch_size, peak_gb = 2, "fake", 1, 0.0

    def __init__(self, fail_after=None):
        self.fail_after = fail_after

    def __iter__(self):
        for i in range(3):
            if self.fail_after == i:
                raise RuntimeError("killed")
            yield i, i + 1, np.full((2, 1, 4), float(i + 1))


def _stream(tmp_path, fail_after=None):
    mo = pytest.importorskip("ferric.mo")
    ints = SimpleNamespace(
        n_aux=lambda aux: 2, df_mo_batches=lambda *a, **k: _FakeIter(fail_after)
    )
    ref = SimpleNamespace(c_occ=None, c_vir=None, nocc=3, nvir=4)
    return mo.stream_ov(ints, None, ref, tmp_path / "b.npy")


def test_stream_ov_completes_by_rename(tmp_path):
    store, bounds, _ = _stream(tmp_path)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["b.npy"]
    assert bounds == [(0, 1), (1, 2), (2, 3)]
    assert np.load(tmp_path / "b.npy")[0, 2, 0] == 3.0
    del store


def test_stream_ov_killed_leaves_no_valid_looking_npy(tmp_path):
    with pytest.raises(RuntimeError):
        _stream(tmp_path, fail_after=2)
    assert list(tmp_path.iterdir()) == []
