while kill -0 17519 2>/dev/null; do sleep 30; done
set -x
/home/user/ferric/.venv/bin/python sparse.py W32
for a in "32 7.5" "40 7.5" "32 10"; do /home/user/ferric/.venv/bin/python hpx.py sphere W8 $a; done
