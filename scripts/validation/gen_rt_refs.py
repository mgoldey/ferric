#!/usr/bin/env python3
"""Reference time series for crates/ferric-rt (tests/rt.rs).

Water / STO-3G under a Gaussian pulse, propagated in Python on PySCF integrals
and PySCF's XC quadrature (scripts/prototypes/rt_tdhf_proto.py): no ferric code.

* ``magnus``: second-order Magnus at the same step as the Rust run, compared
  step by step. HF, SVWN, PBE and PBE0.
* ``rk4`` (HF only): fourth-order Runge-Kutta at dt/80, an integrator that
  shares nothing with the one under test.

Run:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \\
          python scripts/validation/gen_rt_refs.py
"""

import json
import sys
from pathlib import Path

import pyscf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "prototypes"))
import rt_tdhf_proto as proto

OUT = ROOT / "testdata" / "reference" / "validation" / "rt" / "h2o_sto3g_pulse.json"
DIRECTION = [0.0, 0.6, 0.8]
DT, NSTEPS = 0.1, 60
PULSE = {"amplitude": 0.2, "omega": 0.6, "center": 3.0, "width": 0.8}


def main():
    field = proto.gaussian(
        PULSE["amplitude"], PULSE["omega"], PULSE["center"], PULSE["width"]
    )
    data = {
        "generator": "scripts/validation/gen_rt_refs.py",
        "program": f"PySCF {pyscf.__version__} integrals and numint",
        "molecule": proto.H2O,
        "basis": "sto-3g",
        "direction": DIRECTION,
        "dt": DT,
        "n_steps": NSTEPS,
        "pulse": PULSE,
        "cases": {},
    }
    for name, xc in (("hf", None), ("svwn", "svwn"), ("pbe", "pbe"), ("pbe0", "pbe0")):
        m = proto.Model(proto.H2O, xc=xc, grid=5)
        r = proto.propagate(m, field, DIRECTION, DT, NSTEPS)
        case = {
            "scf_energy": m.mf.e_tot,
            "dipole": r["dip"].tolist(),
            "energy": r["e"].tolist(),
        }
        if xc is None:
            case["rk4_dipole"] = proto.rk4(m, field, DIRECTION, DT, NSTEPS, 80).tolist()
        data["cases"][name] = case
        print(name, m.mf.e_tot, r["e"][-1] - r["e"][0])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
