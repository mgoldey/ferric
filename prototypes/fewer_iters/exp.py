"""Guess x mode grid on one system. Rows appended to results/<name>.jsonl.

python exp.py NAME --guesses minao sto-3g frag:4.0 ... --modes X dc:nok dc:nosr ...
Every energy is E_exact of the final density, compared with the tight reference."""
import argparse, json, resource, time
import numpy as np
from fi import Sys, minao_guess, HERE
from scf2 import run
import guesses as G

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--guesses", nargs="+", default=["minao"])
ap.add_argument("--modes", nargs="+", default=["X"])
ap.add_argument("--anchor", type=float, default=1e-4)
ap.add_argument("--xc-cheap", default="40,50")
ap.add_argument("-v", action="store_true")
ap.add_argument("--tag", default="")
a = ap.parse_args()

s = Sys(a.name, xc_cheap=tuple(int(v) for v in a.xc_cheap.split(",")))
z = np.load(HERE / f".cache/ref_{a.name}.npz")
d_ref, e_ref = z["d"], float(z["e"])
(HERE / "results").mkdir(exist_ok=True)
outf = HERE / f"results/{a.name}.jsonl"
for g in a.guesses:
    t = time.perf_counter()
    d0, ginfo = G.make(g, s)
    ginfo["guess_wall"] = time.perf_counter() - t
    rms0 = float(np.sqrt(np.mean((d0 - d_ref) ** 2)))
    print(f"{a.name} guess {g}: rms(D0-Dref) {rms0:.2e} max {np.abs(d0-d_ref).max():.1e} "
          f"{ {k: v for k, v in ginfo.items() if k != 'd'} }", flush=True)
    for m in a.modes:
        mode, _, level = m.partition(":")
        mode = "exact" if mode == "X" else mode
        level, _, opt = level.partition("+")
        anc = float("inf") if "g" in opt.split(",") else a.anchor  # +g: anchor at the guess
        r = run(s, d0, mode=mode, level=level or "nok", anchor_rms=anc, verbose=a.v,
                secant="ms" in opt.split(","), keep_diis="kd" in opt.split(","),
                shift="sh" in opt.split(","),
                sr_delta=next((float(o[2:]) for o in opt.split(",") if o.startswith("lk")), None))
        tx = s.t.get("F_exact", 0) / max(s.n["exact"], 1)
        tc = s.t.get("F_cheap", 0) / max(s.n["cheap"], 1)
        row = dict(name=a.name, nao=s.nao, guess=g, mode=m, anchor=a.anchor, xc_cheap=a.xc_cheap,
                   iters=r["iters"], exact=r["exact"], cheap=r["cheap"], log=r["log"],
                   verified=r["verified"], de_uEh=(r["energy"] - e_ref) * 1e6,
                   rms_guess=rms0, t_exact_avg=tx, t_cheap_avg=tc,
                   equiv=r["exact"] + r["cheap"] * tc / tx if tx else None,
                   guess_info=ginfo, wall=r["wall"], tag=a.tag,
                   peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
        with open(outf, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"  {g:>10} {m:>9}: iters {r['iters']:3d} exact {r['exact']:2d} cheap {r['cheap']:3d} "
              f"equiv {row['equiv']:.2f} dE {row['de_uEh']:+.4f} uEh  {r['log']}  "
              f"(t_x {tx:.1f}s t_c {tc:.2f}s)", flush=True)
