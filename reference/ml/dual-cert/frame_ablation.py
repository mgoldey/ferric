"""Orbital-frame ablation (H4, 1.0 -> 1.05 A): canonical dual in the canonical-RHF-MO frame, with signs aligned
through the AO overlap, versus the Loewdin frame.  Same Hamiltonian, same E_FCI; only the basis of Y differs."""

import numpy as np
import dualcert as dc, systems as S, canon
from ferric import Molecule, BasisSet, AoIntegrals

EPS = 1e-5


def canon_Y(frame, x):
    s = S.system("H4", x, with_rdm=False, frame=frame)
    prob = S.problem(s)
    from gen_labels import label

    d = label("H4", x, frame=frame)
    YQ, YG, st = canon.canonicalize(prob, 0, norm="fro", eps=EPS)
    return s, prob, YQ, YG, d


def sign_vec(sp, s):
    return np.concatenate([s, s])


def apply_signs(sp, YQ, YG, sig):
    gq = sig[sp.pp] * sig[sp.pq]
    n = sp.n
    gg = (sig[:, None] * sig[None, :]).ravel()
    return YQ * gq[:, None] * gq[None, :], YG * gg[:, None] * gg[None, :]


for frame in ("mo", "mo+signs", "lowdin"):
    fr = "mo" if frame.startswith("mo") else frame
    sA, pA, YQ, YG, dA = canon_Y(fr, 1.0)
    sB, pB, _, _, dB = canon_Y(fr, 1.05)
    if (
        frame == "mo+signs"
    ):  # align each B orbital's sign with A's (overlap of the two geometries' orbitals in the Loewdin AO basis)
        sig = np.sign(np.einsum("ai,ai->i", sA["T"], sB["T"]))
        sig[sig == 0] = 1
        YQ, YG = apply_signs(pA.sp, YQ, YG, sign_vec(pA.sp, sig))
    b = dc.bound(pB, YQ, YG)
    print(
        f"{frame:9s} transfer 1.0 -> 1.05: bound {b:.6f}  E_DQG {dB['e_dqg']:.6f}  loss {1e3 * (dB['e_dqg'] - b):.1f} mEh"
    )
