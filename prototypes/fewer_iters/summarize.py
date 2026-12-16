"""Markdown tables from ref_*.json and results/*.jsonl (latest row per (guess, mode))."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["C8", "C12", "C20", "SMX", "W8", "W16"]


def rows(name):
    f = HERE / f"results/{name}.jsonl"
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[(r["guess"], r["mode"])] = r
    return out


print("| system | nao | default (MINAO) iterations to gate | tight (1e-9) iterations | s per exact build |")
print("|---|---|---|---|---|")
for n in ORDER:
    p = HERE / f"ref_{n}.json"
    if p.exists():
        r = json.loads(p.read_text())
        print(f"| {n} | {r['nao']} | {r['gate_iters']} | {r['tight_iters']} | "
              f"{r['times']['F_exact'] / r['n_exact']:.1f} |" if "F_exact" in r["times"] else
              f"| {n} | {r['nao']} | {r['gate_iters']} | {r['tight_iters']} | — |")
print()
print("| system | guess | mode | exact builds | cheap builds | log | exact-equivalent | dE (uEh) | guess rms(D0-Dref) | guess cost (exact builds) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for n in ORDER:
    ref = HERE / f"ref_{n}.json"
    gi = json.loads(ref.read_text())["gate_iters"] if ref.exists() else None
    if gi:
        print(f"| {n} | minao | X (reference run) | {gi} | 0 | | {gi} | 0 | | 0 |")
    for (g, m), r in rows(n).items():
        gw = r["guess_info"].get("frag_wall") or r["guess_info"].get("small_wall") or 0.0
        gc = gw / r["t_exact_avg"] if r["t_exact_avg"] else 0
        print(f"| {n} | {g} | {m} | {r['exact']} | {r['cheap']} | `{r['log']}` | "
              f"{r['equiv']:.2f} | {r['de_uEh']:+.4f} | {r['rms_guess']:.1e} | {gc:.1f} |")
