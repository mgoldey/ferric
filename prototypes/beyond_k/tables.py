"""Fill the @-placeholders of README.md from the jsonl results (run after fit.py's data exist)."""
import json, subprocess
J = [json.loads(l) for l in open("jgrid.jsonl")]
N = [json.loads(l) for l in open("jgrid_neutral.jsonl")]
C = {}
for l in open("comp.jsonl"):
    d = json.loads(l); C.setdefault(d["n"], d)
ref = {d["n"]: d["E_src"] for d in N if d["h"] == 0.7}
rows = []
for n in (8, 12, 20, 40):
    for h in (1.2, 1.0):
        e = next((d for d in J if d["n"] == n and d["h"] == h), None)
        ne = next((d for d in N if d["n"] == n and d["h"] == h), None)
        el = f"{e['dE_uEh']:+.3f}" if e and "dE_uEh" in e else "– (no exact ref)"
        mx = f"{e['max_dJ']:.1e}" if e and "max_dJ" in e else "–"
        if ne:
            dn = (ne["E_src"] - ref[n]) * 1e6
            rows.append(f"| C{n} | {h} | {el} | {mx} | {dn:+.4f} | {dn / n:+.5f} |")
jt = "\n".join(rows)
cost = []
for n in (8, 12, 20, 40):
    e = next(d for d in N if d["n"] == n and d["h"] == 1.0)
    x = next((d for d in J if d["n"] == n and "t_exact_jk" in d), None)
    cost.append(f"| C{n} | {e['nblocks']} | {e['pts_per_block']:.0f} | {e['npts']} | "
                f"{e['t_pass1'] + e['t_pass2']:.1f} | {e['t_fft']:.3f} | {C[n]['t_J']:.1f} | "
                + (f"{x['t_exact_jk']:.0f}" if x else "–") + " |")
S = [json.loads(l) for l in open("srj.jsonl")]
st = ["| system | nao | shell pairs | ω_J | SR quartets | SR partners / pair | full-Coulomb quartets |",
      "|---|---|---|---|---|---|---|"]
for d in sorted(S, key=lambda d: (d["n"], d["omega_J"])):
    st.append(f"| C{d['n']} | {d['nao']} | {d['shell_pairs']} | {d['omega_J']} | {d['sr_quartets']:.3g} | "
              f"{d['sr_partners_per_pair']:.0f} | {d['coulomb_quartets']:.3g} |")
fit = subprocess.run(["python3", "fit.py"], capture_output=True, text=True).stdout.split("\n\n")
r = open("README.md").read()
r = r.replace("@JTABLE", jt).replace("@JCOST", "\n".join(cost)).replace("@SRTABLE", "\n".join(st))
r = r.replace("@COMPTABLE", fit[0].strip()).replace("@PHASETABLE", fit[1].strip())
if 96 in C:
    r = r.replace("@C96J", f"{C[96]['t_J']:.0f}")
open("README.md", "w").write(r)
print("ok", "@" in r and [l for l in r.splitlines() if "@" in l])
