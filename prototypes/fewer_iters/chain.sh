#!/bin/bash
# serialized remainder (memory: one SCF process at a time); waits for lane A
. /home/user/ferric/prototypes/fewer_iters/env.sh
cd /home/user/ferric/prototypes/fewer_iters
while pgrep -f run_sys.sh > /dev/null; do sleep 30; done
$PY exp.py W16 --guesses minao --modes dc:lite+sh dc:litenosr+sh dc:lite --tag dc > logs/W16_dc.txt 2>&1
$PY exp.py W16 --guesses frag:0:D frag:3.2:D --modes X dc:lite+sh --tag guess > logs/W16_guess.txt 2>&1
[ -f ref_C20.json ] || $PY ref.py C20 > logs/ref_C20.txt 2>&1
$PY exp.py C20 --guesses minao --modes dc:lite+sh dc:litenosr+sh --tag dc > logs/C20_dc.txt 2>&1
$PY exp.py C20 --guesses frag:2.6:D --modes X dc:lite+sh --tag guess > logs/C20_guess.txt 2>&1
for m in W16 C12 C20; do
  [ -f results/resp_$m.json ] || $PY resp.py $m > logs/resp_$m.txt 2>&1
done
for m in C12 SMX W8; do
  $PY exp.py $m --guesses minao --modes dc:lite+sh dc:litenosr+sh --tag sh > logs/${m}_sh.txt 2>&1
done
