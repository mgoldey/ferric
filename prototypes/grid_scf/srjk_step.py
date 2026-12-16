"""Where does the short-range jk(erfc, csb) pass jump from C32 to C64?

Times jk(D, erfc, csb) (J+K) against link_k(D, erfc, csb) (K alone) at the same
projected density grid_bench.py uses, one size at a time, appending JSON lines.
usage: srjk_step.py 32 48 64
"""
import json, sys, time
from pathlib import Path
import ferric
from grid_bench import projected_density, MOLDIR, rss_gb

CACHE = Path("/tmp/claude-0/-home-user/37b0fb18-072d-5ab7-963f-01d12f03848d/scratchpad/grid/cache")
for n in map(int, sys.argv[1:]):
    D, _ = projected_density(n, CACHE)
    mol = ferric.Molecule.from_xyz(f"{MOLDIR}/alkane_{n}.xyz")
    ints = ferric.AoIntegrals(mol, ferric.BasisSet.bundled("def2-svp"))
    out = {"n": n, "nao": D.shape[0]}
    t = time.perf_counter(); ints.link_k(D, operator="erfc", omega=0.3, screening="csb")
    out["t_link_k_csb"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter(); ints.jk(D, operator="erfc", omega=0.3, screening="csb")
    out["t_jk_csb"] = round(time.perf_counter() - t, 2)
    out["rss_GB"] = round(rss_gb(), 2)
    print(json.dumps(out), flush=True)
    with open("srjk_step.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
