"""Independent dense FCI (Jordan-Wigner, numpy) vs ferric run_casci, the exact 2-RDM's energy
through K, and its membership in the P/Q/G cones; frame (MO vs Loewdin) invariance of the bound."""

import numpy as np
import dualcert as dc, systems as S
from verify_maps import fock_ops

for frame in ("mo", "lowdin"):
    s = S.system("H4", 1.0, frame=frame)
    prob = S.problem(s)
    sp = prob.sp
    n = sp.n
    ops = fock_ops(n)
    cr = [o.T for o in ops]
    h_so, V = dc.spin_orbital_hamiltonian(s["h"], s["eri"])
    H = sum(
        h_so[p, q] * cr[p] @ ops[q]
        for p in range(n)
        for q in range(n)
        if h_so[p, q] != 0
    )
    H = H + 0.25 * sum(
        V[p, q, r, t] * cr[p] @ cr[q] @ ops[t] @ ops[r]
        for p in range(n)
        for q in range(n)
        for r in range(n)
        for t in range(n)
        if V[p, q, r, t] != 0
    )
    dim = 2**n
    bits = lambda i: [(i >> (n - 1 - k)) & 1 for k in range(n)]
    sel = [i for i in range(dim) if sum(bits(i)[:4]) == 2 and sum(bits(i)[4:]) == 2]
    w, v = np.linalg.eigh(H[np.ix_(sel, sel)])
    e_dense = w[0] + s["e_core"]
    psi = np.zeros(dim)
    psi[sel] = v[:, 0]
    Gam = np.array(
        [
            [
                [
                    [psi @ cr[p] @ cr[q] @ ops[t] @ ops[r] @ psi for t in range(n)]
                    for r in range(n)
                ]
                for q in range(n)
            ]
            for p in range(n)
        ]
    )
    Dg = sp.gem_from_full(Gam)
    e_rdm = s["e_core"] + np.sum(prob.Kg * Dg)
    gam = dc.gamma_from_Gamma(Gam, sp.N)
    Qg = sp.gem_from_full(dc.Q_full(Gam, gam))
    Gf = dc.G_full(Gam, gam).reshape(n * n, n * n)
    mins = [
        np.linalg.eigvalsh(Dg).min(),
        np.linalg.eigvalsh(Qg).min(),
        np.linalg.eigvalsh(Gf).min(),
    ]
    print(
        frame,
        "E ferric %.12f dense %.12f from-D %.12f" % (s["e_fci"], e_dense, e_rdm),
        "min eig D,Q,G",
        mins,
    )
    print("  trace D", np.trace(Dg), "expected", sp.tau.sum())
