"""Crash-safe JSON/text writes shared by the campaign scripts.

Per-pid temp file in the destination directory, flush + fsync, then
os.replace, so a kill or power-off leaves either the old file or the new
one, never a torn one, and two writers never share a temp file.
"""

import json
import os
from pathlib import Path


def atomic_write_text(path, text):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True))
