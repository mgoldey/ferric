"""How the omega_J knob moves work: SR erfc-J quartets (Schwarz) vs omega_J, per shell pair.
usage: sr_count.py 16 32 --omega 0.3 0.6 1.0 2.0
"""
import argparse, json
import numpy as np
import ferric
ap = argparse.ArgumentParser(); ap.add_argument("n", type=int, nargs="+")
ap.add_argument("--omega", type=float, nargs="+", default=[0.3, 0.6, 1.0, 2.0])
ap.add_argument("--thresh", type=float, default=1e-10)
a = ap.parse_args()
bs = ferric.BasisSet.bundled("def2-svp")
for n in a.n:
    mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
    ints = ferric.AoIntegrals(mol, bs)
    for w in [None] + a.omega:
        Q = np.asarray(ints.schwarz() if w is None else ints.schwarz(operator="erfc", omega=w))
        q = Q[np.triu_indices(Q.shape[0])]; q = q[q > 0]
        sig = q[q * q.max() > a.thresh]  # pairs that survive at all
        qs = np.sort(sig)
        # quartets: count pairs (ab, cd) with Q_ab Q_cd > thresh
        cnt = int(sum(len(qs) - np.searchsorted(qs, a.thresh / x) for x in qs))
        print(json.dumps(dict(n=n, omega=w, pairs=len(sig), quartets=cnt, partners_per_pair=cnt / len(sig))), flush=True)
