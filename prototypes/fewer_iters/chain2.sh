#!/bin/bash
. /home/user/ferric/prototypes/fewer_iters/env.sh
cd /home/user/ferric/prototypes/fewer_iters
while pgrep -f chain.sh > /dev/null; do sleep 30; done
$PY exp.py SMX --guesses frag:2.6:D basis:sto-3g --modes X dc:lite+sh --tag guess > logs/SMX_guess.txt 2>&1
$PY ferric_native.py C12 frag:2.6:D > logs/native_C12.txt 2>&1
$PY ferric_native.py SMX frag:2.6:D > logs/native_SMX.txt 2>&1
