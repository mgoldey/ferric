#!/bin/bash
# run a command; kill it if its RSS exceeds LIMIT_KB (default 2.9 GB)
LIMIT_KB=${LIMIT_KB:-2900000}
"$@" & pid=$!
while kill -0 $pid 2>/dev/null; do
  rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null)
  if [ -n "$rss" ] && [ "$rss" -gt "$LIMIT_KB" ]; then echo "watchdog: killed at ${rss} kB" >&2; kill -9 $pid; fi
  sleep 1
done
wait $pid
