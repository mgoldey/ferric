"""Print each distinct pool occupancy of a memprobe trace with the RSS at that time."""
import json, sys
d = json.load(open(sys.argv[1]))
seen = set()
for t, rss, occ in d.get("occupancy", []):
    body = "\n".join(sorted(l.split("GB", 1)[1].strip() for l in occ.splitlines()[1:] if "GB" in l))
    if body in seen:
        continue
    seen.add(body)
    print(f"t={t:7.2f}s rss={rss*1.024/1e6:6.3f} GB  {occ.splitlines()[0].strip()}")
    for l in occ.splitlines()[1:]:
        if l.strip(): print("      ", l.strip())
for l in d["stderr"]:
    if not l[2].startswith("[scf-ladder]"): print(f"stderr t={l[0]:.2f} rss={l[1]*1.024/1e6:.3f}: {l[2][:300]}")
