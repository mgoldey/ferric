"""Integral recompute factor of local_k3d's memory-bounded LMO groups (X_i <= xgb GB per
group), counted without computing integrals: sum over groups of the group's own atom-blocked
triples / the unbatched triples."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/user/ferric/prototypes/lr_family")
import ferric
from family import family_basis
from local_k import lmos
from local_k3d import LocalK3D, groups
n, tm = int(sys.argv[1]), float(sys.argv[2])
mol = ferric.Molecule.from_xyz(f".cache/water_{n}.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
ints = ferric.AoIntegrals(mol, bs)
aux = family_basis(mol.atomic_numbers(), 1)
S = np.asarray(ints.overlap())
C, cent, _ = lmos(mol, bs, S, np.load(f".cache/Dwater_{n}_proj.npy"))
lk = LocalK3D(mol, bs, ints, aux, C, cent, R=6.0, tc=1e-6, tm=tm)
m_ao, d_aux = lk.per_lmo()
full = lk.triples()
out = {"n": n, "tm": tm, "triples": full}
for xgb in (0.8, 2.0, 4.0):
    gs = groups(cent, m_ao * d_aux * 8.0 / 1e9, xgb)
    f = sum(lk.triples(g) for g in gs) / full
    out[f"recompute_{xgb:g}"] = (len(gs), f)
    print(f"water_{n} tm {tm:g}: X {(m_ao * d_aux).sum() * 8 / 1e9:.2f} GB; groups of <= {xgb:g} GB: "
          f"{len(gs)}, recompute {f:.2f}", flush=True)
json.dump(out, open(f"water/recompute_{n}_{tm:g}.json", "w"), indent=1)
