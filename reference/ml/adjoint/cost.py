"""Item 5: FLOPs, wall time and memory of the adjoint programs vs their forward.

python reference/ml/adjoint/cost.py
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ferric
import methods
import rimp2_gradient as R
from ferric import tensor_adjoint as ta


def best(fn, n=25):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def row(name, prog, args, adj, ct):
    fwd_f, adj_f = ta.flops(prog), ta.flops(adj)
    tf = best(lambda: prog(*args))
    tfull = best(lambda: adj(*args, *ct))
    print(
        f"{name:28s} fwd {fwd_f:10.3e} fl  fwd+adj {adj_f:10.3e} fl  ratio {adj_f / fwd_f:5.2f} | "
        f"fwd {tf * 1e3:8.2f} ms  fwd+adj {tfull * 1e3:8.2f} ms  ratio {tfull / tf:5.2f} | "
        f"tape {ta.tape_words(prog) * 8 / 1e6:7.2f} MB  peak fwd {ta.peak_words(prog) * 8 / 1e6:7.2f} MB "
        f"fwd+adj {ta.peak_words(adj) * 8 / 1e6:7.2f} MB  ops {prog.n_ops}->{adj.n_ops}"
    )


def main():
    mol = ferric.Molecule.from_xyz_string(R.WATER)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ref = R.Reference(mol, bs, aux)
    res, obj, hyl = methods.rimp2_programs(ref.nao, ref.no, ref.nv, ref.naux)
    t = R.solve_amplitudes(ref, res)
    args = [t, *ref.x]
    adj = ta.vjp(hyl, wrt=range(1, 7), primal=True)
    row("RI-MP2 energy (water/DZ)", hyl, args, adj, [1.0])
    # LCCD
    for no, nv in [(6, 10), (8, 24)]:
        ints = methods.random_lccd_integrals(no, nv)
        x = [ints[k] for k in methods.INT_KEYS]
        lres, lobj = methods.lccd_programs(no, nv)
        tl = np.random.default_rng(0).normal(size=(no, no, nv, nv)) * 1e-2
        adjl = ta.vjp(lres, primal=True)
        row(
            f"LCCD residual no={no} nv={nv}",
            lres,
            [tl, *x],
            adjl,
            [np.ones((no, no, nv, nv))],
        )
    # a pure matmul chain as the textbook case
    from ferric.tensor_program import Program, contract

    sh = [(400, 500), (500, 600), (600, 300)]
    ch = Program.trace(lambda a, b, c: contract("ij,jk,kl->il", a, b, c), *sh)
    rng = np.random.default_rng(0)
    a = [rng.normal(size=s) for s in sh]
    row(
        "matmul chain 400x500x600x300",
        ch,
        a,
        ta.vjp(ch, primal=True),
        [rng.normal(size=(400, 300))],
    )


if __name__ == "__main__":
    main()
