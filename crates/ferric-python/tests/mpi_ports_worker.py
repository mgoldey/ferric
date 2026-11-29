"""The SPMD worker behind ``test_mpi_world.py``: every rank runs ``compute``.

    mpirun -np N python mpi_ports_worker.py OUT_DIR

Each rank writes ``OUT_DIR/rank<r>.json`` with the energies of the three
method-development ports and of the exact-J/K SCF, computed with the rank's
band of the auxiliary index. ``compute(None)`` is the serial run the test
compares them with. Water, cc-pVDZ with cc-pVDZ-RI (the ports' own system);
the SCF check is water/STO-3G, the case DirectJK once got wrong at np >= 2.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import ferric
import ferric.parallel
from ferric.mo import ThreeIndex

ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "examples" / "python"
WATER = ROOT / "testdata" / "molecules" / "water.xyz"


def load_port(name: str):
    saved = list(sys.path)
    sys.path.insert(0, str(EXAMPLES))
    try:
        spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = saved


def compute(world) -> dict:
    ccd = load_port("ccd_from_blocks")
    tdhf = load_port("tdhf_from_blocks")
    smp2 = load_port("streamed_mp2_from_blocks")
    out: dict = {}

    mol = ferric.Molecule.from_xyz(str(WATER))
    sto = ferric.BasisSet.bundled("sto-3g")
    out["rhf_sto3g_default"] = ferric.run_rhf(mol, sto).energy
    out["rhf_sto3g_exact_jk"] = ferric.run_rhf(mol, sto, **ccd.EXACT_JK).energy

    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    ref = ccd.reference(mol, bs, world)
    f = ThreeIndex.density_fitted(ints, aux, ref, world)
    out["naux"] = ints.n_aux(aux)
    out["band"] = list(f.band) if f.band is not None else [0, out["naux"]]
    out["band_rows"] = [f.oo.shape[0], f.ov.shape[0], f.vv.shape[0]]

    e2, e3 = ccd.mp3(f, ref, world)
    out["mp2"], out["mp3_e3"] = e2, e3
    out["ccd"] = ccd.doubles(f, ref, "ccd", world=world)[0]
    out["lccd"] = ccd.doubles(f, ref, "lccd", world=world)[0]
    out["linlccd"] = ccd.doubles(f, ref, "lccd", rings=False, world=world)[0]
    for spin in tdhf.SPINS:
        out[f"tdhf_{spin}"] = tdhf.tdhf(
            f, ref, 4, spin, world=world
        ).eigenvalues.tolist()
    out["tdhf_direct_singlet"] = tdhf.tdhf_direct(
        ints, ref, 3, "singlet", world=world
    ).eigenvalues.tolist()
    with tempfile.TemporaryDirectory() as tmp:
        e_os, e_ss, plan = smp2.scs_mp2(
            mol, bs, aux, batch_size=2, workdir=tmp, world=world
        )
    out["scs_os"], out["scs_ss"], out["scs_batches"] = e_os, e_ss, plan["n_batches"]
    if world is not None and world.size > 1:
        out["scs_band"] = list(plan["band"])
    return out


def main() -> None:
    world = ferric.parallel.world()
    out = compute(world)
    out["rank"], out["size"] = world.rank, world.size
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"rank{world.rank}.json").write_text(json.dumps(out))
    world.barrier()
    # A collective sanity check on the helpers themselves.
    v = np.array([float(world.rank + 1)])
    world.allreduce_sum(v)
    assert v[0] == world.size * (world.size + 1) / 2, v
    w = np.array([float(world.rank)])
    world.bcast(w)
    assert w[0] == 0.0, w


if __name__ == "__main__":
    main()
