"""Independent check of E2 and E2+E3 from the determinant recursion against ferric's own run_opmp3 MP2/MP3
(RI-JK/RI auxiliary basis, so ~1e-5 Eh RI error is expected).  Points where run_opmp3 refuses (its Pade step
needs a non-singular A-B) are skipped and printed as such."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import dataset as D
from ferric import BasisSet, run_opmp3

rows = []
for lab, f in (
    ("NH3/sto3g", 1.0),
    ("NH3/sto3g", 1.5),
    ("CH4/sto3g", 1.0),
    ("HF/6-31g", 1.0),
    ("HF/6-31g", 1.5),
    ("BH/6-31g", 1.0),
    ("Ne/6-31g", 1.0),
    ("H4/6-31g", 1.0),
    ("H2O/sto3g", 1.0),
    ("N2/sto3g", 1.0),
):
    b, bs, nfc, _, _ = D.SPECS[lab]
    E = D.load(lab, f, verbose=False)["E"]
    try:
        r = run_opmp3(
            b(f),
            BasisSet.bundled(bs),
            auxbasis=BasisSet.bundled("def2-universal-jkfit"),
            frozen_core=nfc,
        )
        c = r.correlation
        print(
            f"{lab:10s} x{f:<4g} ferric MP2 {c['mp2']:.6f} MP3 {c['mp3']:.6f} | recursion MP2 {E[2]:.6f} MP3 {E[2] + E[3]:.6f} "
            f"| diff {1e3 * (c['mp2'] - E[2]):+.3f} / {1e3 * (c['mp3'] - E[2] - E[3]):+.3f} mEh"
        )
    except Exception as ex:
        print(f"{lab:10s} x{f:<4g} run_opmp3 refused: {str(ex)[:70]}")
