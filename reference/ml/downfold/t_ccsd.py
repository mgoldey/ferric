import numpy as np, sys, time
import ferric, lib

atoms = [
    ("O", (0, 0, 0.1173)),
    ("H", (0, 0.7572, -0.4692)),
    ("H", (0, -0.7572, -0.4692)),
]
for basis in ["sto-3g", "6-31g", "cc-pvdz"]:
    mol = lib.make_mol(atoms)
    I = lib.ao_ints(mol, basis)
    E, e, C = lib.rhf(I["S"], I["h"], I["eri"], I["nelec"], I["enuc"])
    no = I["nelec"] // 2
    hm, g = lib.mo_ints(I["h"], I["eri"], C)
    h, v, sp, sg = lib.spin_orbital(hm, g, no)
    e0, f, vv = lib.normal_order_hf(h, v, 2 * no, I["enuc"])
    t = time.time()
    ec = lib.ccsd_so(f, vv, 2 * no)
    r = ferric.run_rhf(mol, ferric.BasisSet.bundled(basis))
    cc = ferric.run_ccsd(
        mol, ferric.BasisSet.bundled(basis), ferric.BasisSet.bundled("cc-pvdz-rifit")
    )
    print(
        basis,
        "E_hf mine",
        E,
        "e0",
        e0,
        "ferric",
        r.energy,
        "| Ecorr mine",
        ec,
        "ferric",
        cc.correlation_energy,
        f"{time.time() - t:.1f}s",
    )
