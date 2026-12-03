"""Compute and cache the MP series for every benchmark point (small determinant spaces first)."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D

pts = D.all_points()
big = {"H6/6-31g", "H2O/6-31g*", "H8/sto3g"}
pts.sort(key=lambda p: p[0] in big)
for lab, f in pts:
    try:
        D.load(lab, f)
    except Exception as ex:
        print("FAIL", lab, f, repr(ex), flush=True)
