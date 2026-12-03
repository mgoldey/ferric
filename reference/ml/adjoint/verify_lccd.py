"""Item 3: LCCD with implicit adjoints. Run:  python reference/ml/adjoint/verify_lccd.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import methods

for no, nv in [(4, 6), (6, 10)]:
    r = methods.lccd_checks(no, nv)
    print(f"LCCD no={no} nv={nv}")
    for k, v in r.items():
        print(f"  {k:32s} {v:.3e}")
