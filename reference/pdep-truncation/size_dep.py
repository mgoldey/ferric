import json, numpy as np
from kept import kept

SYSS = ["h2o", "water2", "water3", "water4", "alk1", "alk2", "alk3", "alk4", "alk6"]


def run(
    basis="cc-pvdz",
    per_occ=(2e-4, 2e-5, 2e-6),
    labs=("pdep_static", "naf(p=0)"),
    comp="mp2",
):
    idx = {"dir": 1, "exch": 2, "mp2": 3, "rpa": 4}[comp]
    rows = []
    for s in SYSS:
        try:
            r = json.load(open(f"results/exp1_{s}_{basis}.json"))
        except FileNotFoundError:
            continue
        o = r["nocc"]
        naux = r["naux"]
        rec = dict(sys=s, o=o, v=r["nvir"], naux=naux)
        for lab in labs:
            c = np.array(r["curves"][lab])
            Ms = [int(x) for x in c[:, 0]]
            for t in per_occ:
                m = kept(Ms, c[:, idx], t * o)
                rec[(lab, t)] = m
        rows.append(rec)
    return rows


if __name__ == "__main__":
    for comp in ("mp2", "dir", "rpa"):
        print(comp)
        for lab in ("pdep_static", "naf(p=0)"):
            print(" ", lab)
            for rec in run(comp=comp):
                print(
                    f"    {rec['sys']:7s} o={rec['o']:2d} naux={rec['naux']:3d} "
                    + "  ".join(
                        f"t/o={t:.0e}: M={rec[(lab, t)]} ({rec[(lab, t)] / rec['naux']:.2f}, {rec[(lab, t)] / rec['o']:.1f}/occ)"
                        for t in (2e-4, 2e-5, 2e-6)
                    )
                )
