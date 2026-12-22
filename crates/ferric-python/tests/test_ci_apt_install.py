"""scripts/ci-apt-install.sh retries a slow mirror and never kills an unpack.

Driven with stub `sudo` and `apt-get`, so nothing is installed.
Extension-free (conftest.EXTENSION_FREE).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="apt and coreutils timeout, for Linux runners"
)

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "ci-apt-install.sh"

SUDO = '#!/usr/bin/env bash\ncase "$1" in timeout|apt-get) exec "$@";; esac\n'
# Downloads slower than the limit until attempt $GOOD_FROM.
APT = """#!/usr/bin/env bash
echo "$*" >> "$APT_LOG"
case "$*" in *--download-only*) ;; *) exit 0 ;; esac
[ "$(grep -c -- --download-only "$APT_LOG")" -ge "$GOOD_FROM" ] || exec sleep 20
"""


def _run(tmp_path, good_from, *extra):
    for name, text in (("sudo", SUDO), ("apt-get", APT)):
        p = tmp_path / name
        p.write_text(text)
        p.chmod(0o755)
    log = tmp_path / "log"
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "APT_LOG": str(log),
        "GOOD_FROM": str(good_from),
        "CI_APT_LIMITS_S": "1 1 1",
    }
    r = subprocess.run(
        ["bash", str(SCRIPT), *extra], env=env, capture_output=True, text=True
    )
    calls = log.read_text().splitlines()
    downloads = [c for c in calls if "--download-only" in c]
    installs = [c for c in calls if " install " in c and c not in downloads]
    return r, downloads, installs


def test_a_healthy_mirror_takes_one_attempt_and_installs_the_extras(tmp_path):
    r, downloads, installs = _run(tmp_path, 1, "libxc-dev")
    assert r.returncode == 0, r.stderr
    assert (len(downloads), len(installs)) == (1, 1)
    assert "libboost-dev" in installs[0] and installs[0].endswith("libxc-dev")


def test_a_slow_download_is_cut_and_retried(tmp_path):
    r, downloads, installs = _run(tmp_path, 3)
    assert r.returncode == 0, r.stderr
    assert (len(downloads), len(installs)) == (3, 1)
    assert r.stdout.count("::warning::") == 2


def test_the_last_failure_fails_the_step_without_installing(tmp_path):
    r, downloads, installs = _run(tmp_path, 99)
    assert r.returncode == 1
    assert (len(downloads), len(installs)) == (3, 0)
