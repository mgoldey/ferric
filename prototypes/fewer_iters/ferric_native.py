"""ferric's own run_dft (its RI-K operator, convergence ladder, default gate): iterations
from its default guess vs its built-in alternatives (aurora quasi-Newton, df_guess,
guess_basis) and vs dm0 from this directory's guesses. Calibration of the harness'
counts against the production solver; small systems only (two RI-K tensors in memory)."""
import json, sys, time, resource, warnings
import numpy as np
import ferric
from fi import mol_path, Sys, HERE

name = sys.argv[1]
mol = ferric.Molecule.from_xyz(str(mol_path(name)))
bs = ferric.BasisSet.bundled("def2-svp")
XC = "HYB_GGA_XC_WB97X"
variants = {"default": {}, "aurora": {"aurora": True},
            "guess_basis=sto-3g": {"guess_basis": "sto-3g"}}
for extra in sys.argv[2:]:
    import guesses as G
    s = Sys(name)
    variants[f"dm0={extra}"] = {"dm0": G.make(extra, s)[0]}
    del s
out = []
done = set()
if len(sys.argv) > 2 and (HERE / "results/ferric_native.jsonl").exists():
    for line in (HERE / "results/ferric_native.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["name"] == name:
            done.add(r["variant"])
for k, kw in variants.items():
    if k in done:
        continue
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = ferric.run_dft(mol, bs, XC, **kw)
    row = dict(name=name, variant=k, iterations=int(r.iterations), energy=r.energy,
               converged=r.converged, wall=time.perf_counter() - t,
               extra={a: getattr(r, a)() if callable(getattr(r, a, None)) else getattr(r, a, None)
                      for a in ("df_guess", "guess_basis")},
               peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    out.append(row)
    print(json.dumps(row, default=str), flush=True)
with open(HERE / "results/ferric_native.jsonl", "a") as fh:
    for r in out:
        fh.write(json.dumps(r, default=str) + "\n")
