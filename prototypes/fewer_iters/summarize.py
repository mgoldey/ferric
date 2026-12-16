"""Fill the README's tables from ref_*.json, results/*.jsonl, results/resp_*.json and
results/ferric_native.jsonl.  python summarize.py TEMPLATE > README.md
(placeholders @@SYSTEMS@@ @@RESP@@ @@DC@@ @@GUESS@@ @@NATIVE@@; others left as is)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["C8", "C12", "C20", "SMX", "W8", "W16"]
NATOMS = {}


def ref(n):
    p = HERE / f"ref_{n}.json"
    return json.loads(p.read_text()) if p.exists() else None


def rows(n):
    f = HERE / f"results/{n}.jsonl"
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[(r["guess"], r["mode"], r.get("anchor"))] = r
    return out


def native():
    f = HERE / "results/ferric_native.jsonl"
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[(r["name"], r["variant"])] = r["iterations"]
    return out


def systems():
    nat = native()
    lines = []
    for n in ORDER:
        r = ref(n)
        if not r:
            continue
        t = r["times"].get("F_exact")
        tx = f"{t / r['n_exact']:.0f}" if t else "—"
        lines.append(f"| {n} | {r['natoms']} | {r['nao']} | {r['gate_iters']} | "
                     f"{nat.get((n, 'default'), '—')} | {tx} |")
    return "\n".join(lines)


RESP_ROWS = [("J", "exact J: share of the total response"), ("Klr", "exact K_erf: share"),
             ("Ksr", "exact K_erfc: share"), ("XC", "exact V_xc: share"),
             ("J:svp-rifit", "J with def2-svp-rifit"), ("Klr:trim0.3", "K_erf fit, jkfit exp ≤ 0.3 (lite)"),
             ("Ksr:fit-jkfit", "K_erfc fit, jkfit"), ("Ksr:fit-svp-rifit", "K_erfc fit, def2-svp-rifit (lite)"),
             ("Ksr:frozen", "K_erfc frozen (litenosr)"), ("Ksr:link1e-8", "K_erfc LinK at 1e-8"),
             ("XC:50x110", "V_xc on 50×110 flat"), ("XC:40x50", "V_xc on 40×50 flat (first round)"),
             ("XC:30x26", "V_xc on 30×26 flat")]


def resp():
    have = [n for n in ORDER if (HERE / f"results/resp_{n}.json").exists()]
    data = {n: json.loads((HERE / f"results/resp_{n}.json").read_text()) for n in have}
    head = "| piece | " + " | ".join(have) + " |\n|---|" + "---|" * len(have)
    out = [head]
    for key, label in RESP_ROWS:
        cells = []
        for n in have:
            v = data[n].get(key)
            if v is None:
                cells.append("—")
            elif "rel_err" in v:
                cells.append(f"{v['rel_err']:.1e} ({v['t']:.1f} s)")
            else:
                cells.append(f"{v['norm_rel']:.3f} ({v['t']:.1f} s)")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(out)


MAIN = ("dc:lite", "dc:lite+sh", "dc:litenosr", "dc:litenosr+sh")


def _dc_rows(keep):
    out = []
    for n in ORDER:
        r0 = ref(n)
        if not r0:
            continue
        for (g, m, a), r in rows(n).items():
            if m.startswith("dc") and keep(g, m, a):
                anc = "" if a in (None, 1e-4) else f" (anchor {a:g})"
                out.append(f"| {n} | {g} | {m}{anc} | {r['exact']} | {r['cheap']} | "
                           f"{r['exact'] + r['cheap']} | `{r['log']}` | {r['equiv']:.1f} | "
                           f"{r0['gate_iters']} | {r['de_uEh']:+.4f} |")
    return out


def dc():
    head = ["| system | start | mode | exact builds | cheap builds | total builds | log | exact-equivalent | default (all exact) | dE µEh |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    main = _dc_rows(lambda g, m, a: m in MAIN and a == 1e-4)
    var = _dc_rows(lambda g, m, a: not (m in MAIN and a == 1e-4))
    return ("\n".join(head + main) + "\n\nVariants (first-round models, options and anchor "
            "positions; `+ms` multi-secant defect, `+g` anchor at the guess, `+kd` keep the "
            "unshifted DIIS history, `+lk<κ>` LinK on ΔD as the SR response):\n\n"
            + "\n".join(head + var))


def guess():
    out = ["| system | guess | rms(D0 − D_ref) | guess cost (exact builds) | all-exact iterations | default | DC lite: exact + cheap |",
           "|---|---|---|---|---|---|---|"]
    for n in ORDER:
        r0 = ref(n)
        if not r0:
            continue
        rs = rows(n)
        gs = []
        for (g, m, a) in rs:
            if g not in gs and g != "ref":
                gs.append(g)
        for g in gs:
            x = rs.get((g, "X", 1e-4))
            dcl = [r for (gg, m, a), r in rs.items() if gg == g and m in ("dc:lite", "dc:lite+sh")
                   and a == 1e-4]
            if g == "minao":
                xi, cost = r0["gate_iters"], 0.0
                rms = next(iter(rs.values()))["rms_guess"] if rs else float("nan")
            elif x is None and not dcl:
                continue
            else:
                rr = x or dcl[0]
                gi_ = rr["guess_info"]
                gw = gi_.get("frag_wall") or gi_.get("small_wall") or 0.0
                cost = gw / rr["t_exact_avg"]
                xi = x["iters"] if x else "—"
                rms = rr["rms_guess"]
            dcs = ", ".join(f"{r['exact']} + {r['cheap']}" for r in dcl)
            out.append(f"| {n} | {g} | {rms:.1e} | {cost:.1f} | {xi} | {r0['gate_iters']} | {dcs or '—'} |")
    return "\n".join(out)


def native_tab():
    nat = native()
    vs = ["default", "aurora", "guess_basis=sto-3g"]
    names = [n for n in ORDER if (n, "default") in nat]
    out = ["| system | default (MINAO) | aurora=True | guess_basis=sto-3g | dm0 = fragment density |",
           "|---|---|---|---|---|"]
    for n in names:
        dm = [v for (nn, v), it in nat.items() if nn == n and v.startswith("dm0=")]
        cells = [str(nat.get((n, v), "—")) for v in vs]
        cells.append(", ".join(f"{nat[(n, v)]} ({v[4:]})" for v in dm) or "—")
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(out)


tmpl = Path(sys.argv[1]).read_text()
for k, f in [("@@SYSTEMS@@", systems), ("@@RESP@@", resp), ("@@DC@@", dc),
             ("@@GUESS@@", guess), ("@@NATIVE@@", native_tab)]:
    tmpl = tmpl.replace(k, f())
print(tmpl, end="")
