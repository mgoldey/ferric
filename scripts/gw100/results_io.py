"""Shared pieces of the GW100 drivers (run_sweep, parallel_complete,
serial_complete): the driver output row regex and the cross-process locked
read-merge-write of results_<basis>.json.  One copy, imported by all three.
"""

import fcntl
import json
import re
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atomic_json import atomic_write_json

METHODS = ["Koop", "dSCF", "dRPA", "G0W0", "COHSEX", "evGW0", "evGW", "G0W0pbe"]
# Per-molecule row: "H2O  12.62  13.889 ...".  The experimental value and every
# method column may be NaN/nan (Cu2/CCuN print G0W0pbe=NaN; CCuN has no exp IP).
# An unparsed row means the molecule is never recorded and gets re-run forever.
ROW = re.compile(
    r"^(?P<mol>[A-Za-z0-9]+)\s+(?P<exp>[-+0-9.]+|NaN|nan)\s+"
    + r"\s+".join(rf"(?P<{m}>[-+0-9.]+|NaN|nan)" for m in METHODS)
)

_thread_lock = threading.Lock()


def basis_path(basis, root=HERE):
    return Path(root) / f"results_{basis}.json"


def locked_update(path, mutate, default=None):
    """Read-mutate-write `path` under a thread lock (in-process workers) AND a
    cross-process flock on `<path>.lock` (the thread lock cannot see other
    processes).  `mutate(d)` edits d in place and returns truthy to write.
    A missing file reads as `default` (error if None).  Atomic per-pid-tmp
    write.  Returns the dict as it stands after the call."""
    path = Path(path)
    with _thread_lock, open(path.with_suffix(".lock"), "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if path.exists():
            d = json.loads(path.read_text())
        elif default is not None:
            d = default
        else:
            raise FileNotFoundError(path)
        if mutate(d):
            atomic_write_json(path, d)
        return d
