"""H2: exact (FCI) energy in P with H_eff truncated at 2-body vs including the 3-body (and 4-body) terms
of every nested commutator, vs full-space FCI.  The only system small enough that the 3-body neglect can
be measured exactly (2 electrons: FCI = diagonalise the singlet pair space)."""

import sys, numpy as np, time
import lib, downfold as df
from exp_gate1 import system
from nocomm import comm, lin, dagger
from densefock import Fock


def fci2(e0, f, v, no, n):
    """FCI of a 2-electron singlet from normal-ordered rank<=2 (e0,f,v) on the first n spin orbitals.
    spin orbitals order: [occ (2) + virt], pairs (alpha,beta) per spatial. Use dense Fock."""
    F = Fock(n, list(range(no)))
    O = {0: e0, 1: f[:n, :n], 2: v[:n, :n, :n, :n]}
    return F.ground(O, 2)[0][0]


def run(r, basis, ks, nested=3):
    atoms = [("H", (0, 0, 0)), ("H", (0, 0, r))]
    S = system(atoms, basis)
    e0, f, v, no, N = S["e0"], S["f"], S["v"], S["no"], S["N"]
    # full FCI for 2 electrons: spatial pair basis, via dense Fock is too big -> use pair formula
    nsp = N // 2
    # spin-orbital index: 2*p + s
    h1 = f - np.einsum("piqi->pq", v[:, :no, :, :no])
    # plain one-body h and eri from the spin orbital normal-ordered rep:
    ec = (
        e0
        - np.einsum("ii->", f[:no, :no])
        + 0.5 * np.einsum("ijij->", v[:no, :no, :no, :no])
    )
    # alpha(p) beta(q) -> alpha(r) beta(s): <p q|H|r s> = h_pr d_qs + d_pr h_qs + <p_a q_b||r_a s_b>
    ia = lambda p: 2 * p
    ib = lambda p: 2 * p + 1
    K = np.zeros((nsp, nsp, nsp, nsp))
    for p in range(nsp):
        for q in range(nsp):
            for rr in range(nsp):
                for s in range(nsp):
                    K[p, q, rr, s] = v[ia(p), ib(q), ia(rr), ib(s)]
    h_a = h1[0::2, 0::2]
    h_b = h1[1::2, 1::2]
    H = (
        np.einsum("pr,qs->pqrs", h_a, np.eye(nsp))
        + np.einsum("pr,qs->pqrs", np.eye(nsp), h_b)
        + K
    )
    # plain constant: E = ec_plain ... H plain const = e0 - sum f_ii + 1/2 sum v  ; plain h = f - sum_i v_piqi
    Efci = np.linalg.eigvalsh(H.reshape(nsp * nsp, nsp * nsp))[0] + ec
    print(
        f"H2 r={r} {basis}: E_HF={e0:.6f} E_FCI={Efci:.6f} corr={Efci - e0:.6f}",
        flush=True,
    )
    from exp_gate1 import mp2

    Ecc, t1c, t2c = lib.ccsd_so(f, v, no, return_t=True)
    print(f"   (CCSD==FCI check, 2 electrons): {Ecc:.9f} vs {Efci - e0:.9f}")
    Ef = Efci - e0
    for k in ks:
        nP = 2 * k
        n = no + nP
        Ep = fci2(e0, f, v, no, n) - e0
        print(
            f" k={k}: FCI(P)-E_HF={Ep:.6f}  gap={1e3 * (Ef - Ep):.3f} mEh", flush=True
        )
        for amps in ["mp1", "ccsd"]:
            for mr in (2, 3):
                H = df.heff(
                    e0,
                    f,
                    v,
                    no,
                    nP,
                    amps=amps,
                    nested=nested,
                    maxrank=mr,
                    ccsd_t=(t1c, t2c),
                )
                P = {0: H[0], 1: H[1][:n, :n], 2: H[2][:n, :n, :n, :n]}
                if 3 in H:
                    P[3] = H[3][:n, :n, :n, :n, :n, :n]
                F = Fock(n, list(range(no)))
                E = F.ground(P, 2)[0][0] - e0
                print(
                    f"   FCI in P with {amps} H_eff(maxrank={mr}, nested={nested}): err={1e3 * (E - Ef):+.3f} mEh  recovered={100 * (E - Ep) / (Ef - Ep):.1f}%",
                    flush=True,
                )


if __name__ == "__main__":
    basis = sys.argv[1]
    r = float(sys.argv[2])
    ks = [int(x) for x in sys.argv[3].split(",")]
    run(r, basis, ks, int(sys.argv[4]) if len(sys.argv) > 4 else 3)
