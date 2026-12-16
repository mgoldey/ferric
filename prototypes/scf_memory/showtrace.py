"""Print a coarse RSS / pool time line of a memprobe trace with the stderr marks."""
import json, sys
d = json.load(open(sys.argv[1]))
step = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
s = d["samples"]; marks = list(d["stderr"])
last = -1e9
for t, rss, pool in s:
    while marks and marks[0][0] <= t:
        mt, mrss, txt = marks.pop(0)
        print(f"   {mt:8.2f}s  rss {mrss/1e6*1.024:6.2f} GB  | {txt[:150]}")
    if t - last >= step:
        print(f"{t:8.2f}s  rss {rss/1e6*1.024:6.2f} GB  pool {pool/1e9:6.2f} GB")
        last = t
