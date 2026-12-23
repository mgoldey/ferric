"""Does a binding release the GIL while it computes?

The call runs on one thread while another takes a timestamp every
millisecond. Python's own thread switches are turned off for that time, so the
second thread gets the GIL only where the call itself releases it, and its
longest pause covers every part of the call that holds it.

A busy machine also makes the second thread pause: 2.6 s of a 3.9 s call that
releases the GIL was seen once. So the call is repeated. A held GIL gives the
pause in every call, a busy machine only in some, and one call with a short
pause is enough to pass.
"""

from __future__ import annotations

import sys
import threading
import time

MAX_PAUSE = 0.25  # of the call's wall time
MIN_SECONDS = 0.1  # below this, the 1 ms steps are too coarse


def _longest_pause(call) -> float:
    """The other thread's longest pause during `call()`, as a fraction of it."""
    ready, done = threading.Event(), threading.Event()
    span: list[float] = []
    errors: list[BaseException] = []

    def work():
        ready.wait()
        try:
            t0 = time.perf_counter()
            call()
            span.extend((t0, time.perf_counter()))
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            errors.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=work)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1000.0)
    try:
        worker.start()
        ready.set()
        stamps = []
        while not done.is_set():
            stamps.append(time.perf_counter())
            time.sleep(1e-3)  # gives the GIL back
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    if errors:
        raise errors[0]
    t0, t1 = span
    assert t1 - t0 > MIN_SECONDS, f"the call is too short to judge: {t1 - t0} s"
    marks = [t0, *(t for t in stamps if t0 < t < t1), t1]
    return max(b - a for a, b in zip(marks, marks[1:])) / (t1 - t0)


def assert_releases_gil(call, attempts: int = 6) -> None:
    pauses = []
    for _ in range(attempts):
        pauses.append(_longest_pause(call))
        if pauses[-1] < MAX_PAUSE:
            return
    raise AssertionError(
        "the GIL is held: in every call no other thread ran for this fraction "
        f"of it: {[round(p, 2) for p in pauses]}"
    )
