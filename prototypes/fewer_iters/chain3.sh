#!/bin/bash
# reduced remainder, one SCF process at a time
. /home/user/ferric/prototypes/fewer_iters/env.sh
cd /home/user/ferric/prototypes/fewer_iters
while pgrep -f "ref.py C20" > /dev/null; do sleep 20; done
$PY exp.py C20 --guesses minao --modes dc:lite+sh --tag dc > logs/C20_dc.txt 2>&1
$PY exp.py C20 --guesses frag:2.6:D --modes X dc:lite+sh --tag guess > logs/C20_guess.txt 2>&1
$PY exp.py SMX --guesses frag:2.6:D --modes X dc:lite+sh --tag guess > logs/SMX_guess.txt 2>&1
$PY ferric_native.py C12 frag:2.6:D > logs/native_C12.txt 2>&1
$PY ferric_native.py SMX frag:2.6:D > logs/native_SMX.txt 2>&1
for m in C20 W16; do
  [ -f results/resp_$m.json ] || $PY resp.py $m > logs/resp_$m.txt 2>&1
done
$PY exp.py C20 --guesses minao --modes dc:litenosr+sh --tag dc > logs/C20_dc_nosr.txt 2>&1
