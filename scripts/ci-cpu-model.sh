#!/usr/bin/env bash
# Print the runner's CPU model and core count, in the log and the job summary.
#
# Hosted runners of one label come with different CPUs: the same Windows Python
# suite took 86 min in some runs and 138 in others. A time means little without
# the CPU it was measured on. Works on Linux, macOS and Windows (Git Bash,
# whose /proc/cpuinfo names the model too). Never fails a job.
set -uo pipefail
model="$(sysctl -n machdep.cpu.brand_string 2>/dev/null \
  || sed -n 's/^model name[[:space:]]*: //p' /proc/cpuinfo 2>/dev/null | head -n1)"
cores="$(sysctl -n hw.logicalcpu 2>/dev/null || nproc 2>/dev/null)"
line="CPU: ${model:-unknown}, ${cores:-?} logical cores"
echo "$line"
[ -z "${GITHUB_STEP_SUMMARY:-}" ] || echo "$line" >> "$GITHUB_STEP_SUMMARY"
exit 0
