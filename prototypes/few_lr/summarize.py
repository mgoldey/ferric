"""Tables from results_*.jsonl: counts, error vs the tight all-exact reference, walls.

usage: summarize.py results_C8.jsonl [results_C32.jsonl ...]
"""
import json
import sys


def label(r):
    if r["lr"] == "exact" and r["sr"] == "exact":
        return "X (exact every iteration)"
    sr = "SR ACE k%d" % r["k_sr"] if r["sr"] == "ace" else "SR exact"
    if r["lr"] == "ace":
        lr = "LR ACE k%d" % r["k_lr"]
    elif r["lr"] == "anch":
        lr = "LR anch %s L%g" % (r["cheap"], r["L"])
    else:
        lr = "LR exact"
    return f"{sr} + {lr}" + ("" if r.get("reset", True) else " no-reset")


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    ref = [r for r in rows if r.get("tight")]
    if not ref:
        print(path, "no reference"); continue
    ref = ref[-1]; Eref = ref["E"]; heavy = ref["heavy"]
    print(f"\n## {ref['mol']}  nao {ref['nao']}  heavy atoms {heavy}  E_ref {Eref:.10f}")
    print("| schedule | Fock builds | exact SR | exact LR | cheap LR | error µEh | µEh/heavy |"
          " wall s | SR / LR / cheap / RI-J s | peak GB |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r.get("tight"):
            fg = r["first_gate"]; n = fg["counts"]; t = fg["times"]; E = fg["E"]
            wall, it = fg["wall"], fg["it"]
        else:
            if not r["converged"]:
                print(f"| {label(r)} | not converged | | | | | | | | |"); continue
            n, t, E, wall, it = r["counts"], r["times"], r["E"], r["wall"], r["counts"]["fock"]
        err = (E - Eref) * 1e6
        print(f"| {label(r)} | {it} | {n['sr_exact']} | {n['lr_exact']} | {n['lr_cheap']} | "
              f"{err:+.4f} | {err / heavy:+.5f} | {wall:.0f} | {t['sr_exact']:.0f} / "
              f"{t['lr_exact']:.0f} / {t['lr_cheap']:.1f} / {t['rij']:.1f} | "
              f"{r['peak_rss_GB']:.2f} |")
