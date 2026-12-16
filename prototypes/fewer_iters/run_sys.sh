#!/bin/bash
# all experiments for the named systems, one process at a time per lane
. /home/user/ferric/prototypes/fewer_iters/env.sh
cd /home/user/ferric/prototypes/fewer_iters
for m in "$@"; do
  [ -f ref_$m.json ] || $PY ref.py $m > logs/ref_$m.txt 2>&1
  [ -f results/resp_$m.json ] || $PY resp.py $m > logs/resp_$m.txt 2>&1
  $PY exp.py $m --guesses minao --modes dc:lite dc:litenosr dc:lite+g --tag dc > logs/${m}_dc.txt 2>&1
  case $m in
    W*) FR="frag:0:D frag:3.2:D" ;;
    *)  FR="frag:2.6:D" ;;
  esac
  $PY exp.py $m --guesses $FR basis:sto-3g --modes X dc:lite --tag guess > logs/${m}_guess.txt 2>&1
done
