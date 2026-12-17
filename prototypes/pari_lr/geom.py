"""Water clusters for the PARI test: n waters on a 2x2x2 (or larger) simple-cubic lattice at
liquid density, random orientations with no close O..H/H..H contacts (lr_local_k/water.py's
lattice), the n closest to the lattice centre."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lr_local_k"))
from water import A, lattice, xyz  # noqa: E402

n = int(sys.argv[1])
m = int(np.ceil(n ** (1 / 3)))
mols = lattice(m=m)
c = A * (m - 1) / 2
mols = sorted(mols, key=lambda w: (np.linalg.norm(w[0] - c), tuple(w[0])))[:n]
Path(__file__).with_name(f"water{n}.xyz").write_text(xyz(mols, f"{n} waters, cubic lattice a={A} A"))
