"""Gate 1: fraction of E(full)-E(P) recovered by CCSD in P with a second-order downfolded H_eff.
usage: exp_gate1.py MOLECULE BASIS k1,k2,.. [nested]"""

import sys, time, json, numpy as np
import lib, downfold as df
from geoms import GEOMS


def system(atoms, basis, charge=0):
    mol = lib.make_mol(atoms, charge)
    I = lib.ao_ints(mol, basis)
    E, e, C = lib.rhf(I["S"], I["h"], I["eri"], I["nelec"], I["enuc"])
    no = I["nelec"] // 2
    hm, g = lib.mo_ints(I["h"], I["eri"], C)
    h, v, sp, sg = lib.spin_orbital(hm, g, no)
    e0, f, v = lib.normal_order_hf(h, v, 2 * no, I["enuc"])
    return dict(e0=e0, f=f, v=v, no=2 * no, N=f.shape[0], eps=e, C=C, I=I, nocc=no)


def mp2(f, v, no, n=None):
    """spin orbital MP2 correlation in the space of the first n spin orbitals"""
    if n is None:
        n = f.shape[0]
    t2 = lib.mp1_t2(f[:n, :n], v[:n, :n, :n, :n], no)
    return 0.25 * np.einsum("ijab,ijab->", v[:no, :no, no:n, no:n], t2)


def run(mol, basis, ks, nested=3, amps_list=("mp1", "ccsd"), out=None):
    S = system(GEOMS[mol], basis)
    e0, f, v, no, N = S["e0"], S["f"], S["v"], S["no"], S["N"]
    Ef, t1f, t2f = lib.ccsd_so(f, v, no, return_t=True)
    mp2f = mp2(f, v, no)
    print(
        f"{mol}/{basis}: N_spatial={N // 2} E_HF={e0:.6f} full CCSD corr={Ef:.6f} MP2 corr={mp2f:.6f}",
        flush=True,
    )
    rows = []
    for k in ks:
        nP = 2 * k
        n = no + nP
        Ep = lib.ccsd_so(f[:n, :n], v[:n, :n, :n, :n], no)
        gap = Ef - Ep
        dmp2 = mp2f - mp2(f, v, no, n)
        base = Ep + dmp2
        row = dict(
            mol=mol,
            basis=basis,
            k=k,
            E_P=Ep,
            E_full=Ef,
            gap=gap,
            dMP2=dmp2,
            rec_dMP2=(base - Ep) / gap,
            err_dMP2=base - Ef,
        )
        print(
            f" k={k}: gap={1e3 * gap:.2f} mEh | CCSD(P)+dMP2: err={1e3 * (base - Ef):+.3f} mEh ({100 * (base - Ep) / gap:.1f}%)",
            flush=True,
        )
        for amps in amps_list:
            t = time.time()
            cum = df.heff(
                e0,
                f,
                v,
                no,
                nP,
                amps=amps,
                nested=nested,
                ccsd_t=(t1f, t2f),
                all_orders=True,
            )
            for order, H in enumerate(cum):
                if order == 0:
                    continue
                e0p, fp, vp = df.p_block(H, no, nP)
                Eh = lib.ccsd_so(fp, vp, no) + (e0p - e0)
                row[f"{amps}_n{order}"] = Eh
                print(
                    f"   {amps} nested={order}: err={1e3 * (Eh - Ef):+.3f} mEh  recovered={100 * (Eh - Ep) / gap:.1f}%  e0'-e0={e0p - e0:.5f} ({time.time() - t:.0f}s)",
                    flush=True,
                )
        rows.append(row)
    if out:
        json.dump(rows, open(out, "w"), indent=1)
    return rows


if __name__ == "__main__":
    mol, basis, ks = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")]
    nested = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    run(mol, basis, ks, nested, out=f"results_gate1_{mol}_{basis}.json")
