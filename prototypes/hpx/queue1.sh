set -x
for nr in 12 16 24; do for s in 5 7.5 10; do /home/user/ferric/.venv/bin/python hpx.py sphere W8 $nr $s; done; done
for P in 33 40 48; do /home/user/ferric/.venv/bin/python hpx.py lattice W16 $P --kmax 3.0; done
for P in 33 40 48; do /home/user/ferric/.venv/bin/python hpx.py lattice C8 $P --kmax 3.0; done
for P in 33 40; do /home/user/ferric/.venv/bin/python hpx.py lattice C20 $P --kmax 3.0; done
for P in 33 40 48; do /home/user/ferric/.venv/bin/python hpx.py lattice W32 $P --kmax 3.0; done
for P in 33 40; do /home/user/ferric/.venv/bin/python hpx.py lattice C32 $P --kmax 3.0; done
