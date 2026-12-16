"""Global family-1 fit with ferric's stored df_jk (setup + one k(D)), 8 and 16 waters."""
import sys, time, json
import numpy as np
sys.path.insert(0, "/home/user/ferric/prototypes/lr_family")
import ferric
from family import family_basis
res = {}
for n in (8, 16):
    mol = ferric.Molecule.from_xyz(f".cache/water_{n}.xyz")
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
    aux = family_basis(mol.atomic_numbers(), 1)
    D = np.load(f".cache/Dwater_{n}_proj.npy")
    ex = json.load(open(f"water/exact_{n}.json"))["E_exact"]
    t = time.perf_counter(); df = ints.df_jk(aux, operator="erf", omega=0.3, memory_budget_gb=2.5)
    t1 = time.perf_counter(); K = np.asarray(df.k(D)); t2 = time.perf_counter()
    e = -0.25 * float(np.sum(D * K))
    res[n] = dict(setup=t1 - t, k=t2 - t1, dE=(e - ex) * 1e6)
    print(f"water_{n}: df_jk setup {t1 - t:.1f}s k(D) {t2 - t1:.1f}s dE {(e - ex) * 1e6:.4f} uEh", flush=True)
    del df, K
json.dump(res, open("water/global_dfjk.json", "w"), indent=1)
