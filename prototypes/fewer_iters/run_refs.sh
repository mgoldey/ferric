#!/bin/bash
# one process at a time
. /home/user/ferric/prototypes/fewer_iters/env.sh
cd /home/user/ferric/prototypes/fewer_iters
for m in "$@"; do
  [ -f ref_$m.json ] && continue
  $PY ref.py $m > logs/ref_$m.txt 2> logs/ref_$m.err
done
