"""Component-scaling table from comp.jsonl (fixed density) and logs/pbe_c*.log (ferric's
own FERRIC_TIMING phase table, PBE = the SCF minus exchange). Exponents are log-log slopes
against nao between consecutive sizes."""
import json, math, re
rows = {}
for l in open("comp.jsonl"):
    d = json.loads(l)
    rows.setdefault(d["n"], []).append(d)  # C40 appears twice (PBE and projected density)
comp = {n: min(v, key=lambda d: d["t_J"]) if False else v[0] for n, v in rows.items()}
keys = [("t_J", "split RI-J build"), ("t_J_setup", "split RI-J setup (metric Cholesky)"),
        ("t_XC", "XC eval (recompute tier)"), ("t_XC_setup", "XC grid build (Becke)"),
        ("t_diag", "diagonalization (X^T F X, eigh, back)"), ("t_diis_8comm", "DIIS, 8 commutators"),
        ("t_boys", "Boys localization"), ("t_hcore", "hcore (T + V_ne)"), ("t_orth", "S eigh")]
ns = sorted(comp)
print("| component | " + " | ".join(f"C{n} ({comp[n]['nao']})" for n in ns) + " | exponents |")
print("|---|" + "---|" * (len(ns) + 1))
for k, name in keys:
    if not all(k in comp[n] for n in ns):
        continue
    t = [comp[n][k] for n in ns]; nao = [comp[n]["nao"] for n in ns]
    ex = [math.log(t[i + 1] / t[i]) / math.log(nao[i + 1] / nao[i]) for i in range(len(ns) - 1)]
    print(f"| {name} | " + " | ".join(f"{x:.3g}" for x in t) + " | " + " → ".join(f"{e:.2f}" for e in ex) + " |")
print()
# ferric's own phase table
ph = {}
for n in (8, 12, 20, 40):
    txt = open(f"logs/pbe_c{n}.log").read()
    blk = txt[txt.rfind("RKS phase totals"):]
    d = {m[0]: (float(m[1]), int(m[2])) for m in re.findall(r"\[timing\]\s+~?([a-z_:]+)\s+([\d.]+)\s+(\d+)", blk)}
    d["nao"] = int(re.search(r"nbf=(\d+)", txt).group(1)); d["iters"] = int(re.search(r"iters=(\d+)", txt).group(1))
    d["f32"] = float(re.search(r"dfj:f32-tensor\s+([\d.]+) ms", txt).group(1)) / 1e3
    ph[n] = d
labels = [("jk_build", "RI-J stored f32 tensor, per iteration"), ("xc_digest", "XC, per iteration"),
          ("diagonalize", "diagonalize, per iteration"), ("diis_commutator", "DIIS commutator, per iteration"),
          ("diis_extrapolate", "DIIS extrapolate, per iteration"), ("setup:guess", "guess (MINAO), once"),
          ("setup:df_fitters", "RI-J tensor build, once"), ("setup:prepare", "prepare (S, hcore, Schwarz), once")]
ns = sorted(ph)
print("| ferric phase (PBE run_dft) | " + " | ".join(f"C{n} ({ph[n]['nao']})" for n in ns) + " | exponents |")
print("|---|" + "---|" * (len(ns) + 1))
for k, name in labels:
    t = []
    for n in ns:
        s, c = ph[n][k]
        t.append(s / c if "iteration" in name else s)
    nao = [ph[n]["nao"] for n in ns]
    ex = [math.log(t[i + 1] / t[i]) / math.log(nao[i + 1] / nao[i]) for i in range(len(ns) - 1)]
    print(f"| {name} | " + " | ".join(f"{x:.3g}" for x in t) + " | " + " → ".join(f"{e:.2f}" for e in ex) + " |")
