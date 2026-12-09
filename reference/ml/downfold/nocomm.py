"""Normal-ordered operator algebra (spin orbitals, single-determinant vacuum).

An operator is {0: scalar, k: tensor T_k[p1..pk, q1..qk]} meaning
  O = sum_k 1/(k!)^2 sum T_k[p1..pk,q1..qk] {p1^+ .. pk^+ qk .. q1}
with T_k antisymmetric in the p's and in the q's, normal ordered w.r.t. the
determinant whose occupied spin orbitals are gamma (diagonal 0/1 vector).
`product(A, B, maxrank)` = A*B by Wick's theorem; `comm` = AB - BA.
Contractions: <p^+ q> = gamma_pq (A creator, B annihilator), <q r^+> = eta_qr
(A annihilator, B creator).  Verified against dense Fock-space matrices in
test_nocomm.py.
"""

from __future__ import annotations
import itertools, math
import numpy as np

LET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _perm_parity(seq):
    """parity (+1/-1) of the permutation that sorts seq (distinct keys)."""
    s = list(seq)
    inv = 0
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if s[i] > s[j]:
                inv += 1
    return -1 if inv % 2 else 1


def antisym(T, r):
    """R = sum over perms of creators and annihilators with signs (project * r!^2)."""
    if r <= 1:
        return T
    out = np.zeros_like(T)
    perms = list(itertools.permutations(range(r)))
    for s1 in perms:
        sg1 = _perm_parity(s1)
        for s2 in perms:
            sg2 = _perm_parity(s2)
            ax = list(s1) + [r + x for x in s2]
            out += sg1 * sg2 * np.transpose(T, ax)
    return out


def product(A, B, gamma, maxrank=2):
    n = len(gamma)
    G = np.diag(np.asarray(gamma, float))
    E = np.eye(n) - G
    out = {}

    def add(r, val):
        if r in out:
            out[r] = out[r] + val
        else:
            out[r] = val

    for k, Ak in A.items():
        for l, Bl in B.items():
            kk, ll = k, l
            for ng in range(
                0, min(kk, ll) + 1
            ):  # gamma contractions: A creator - B annihilator
                for ne in range(
                    0, min(kk, ll) + 1
                ):  # eta contractions: A annihilator - B creator
                    r = kk + ll - ng - ne
                    if r > maxrank:
                        continue
                    if kk == 0 and ll == 0:
                        add(0, Ak * Bl)
                        continue
                    # slots: A: creators c0..c(k-1) (tensor axes 0..k-1), annihilators axes k..2k-1
                    # string order of A: cre c0..c(k-1), then ann a(k-1)..a0 ; same for B
                    Aops = [("c", i) for i in range(kk)] + [
                        ("a", i) for i in reversed(range(kk))
                    ]
                    Bops = [("c", i) for i in range(ll)] + [
                        ("a", i) for i in reversed(range(ll))
                    ]
                    # canonical contraction set
                    pairs = []  # (Aop, Bop, kind)
                    for m in range(ng):
                        pairs.append((("c", m), ("a", m), "g"))
                    for m in range(ne):
                        pairs.append((("a", m), ("c", m), "e"))
                    mult = (
                        math.comb(kk, ng)
                        * math.comb(ll, ng)
                        * math.factorial(ng)
                        * math.comb(kk, ne)
                        * math.comb(ll, ne)
                        * math.factorial(ne)
                    )
                    # sign: permutation bringing contracted pairs adjacent (in order) to the front
                    allops = [("A",) + o for o in Aops] + [("B",) + o for o in Bops]
                    target = []
                    used = set()
                    for ao, bo, _ in pairs:
                        x = ("A",) + ao
                        y = ("B",) + bo
                        target += [x, y]
                        used.add(x)
                        used.add(y)
                    rest = [o for o in allops if o not in used]
                    target += rest
                    pos = {o: i for i, o in enumerate(target)}
                    sign = _perm_parity([pos[o] for o in allops])
                    # remaining ops reorder: A_cre A_ann B_cre B_ann -> A_cre B_cre A_ann B_ann
                    rem_Aann = [o for o in rest if o[0] == "A" and o[1] == "a"]
                    rem_Bcre = [o for o in rest if o[0] == "B" and o[1] == "c"]
                    sign *= (-1) ** (len(rem_Aann) * len(rem_Bcre))
                    # output index ordering
                    rem_Acre = [o for o in rest if o[0] == "A" and o[1] == "c"]
                    rem_Bann = [o for o in rest if o[0] == "B" and o[1] == "a"]
                    outcre = rem_Acre + rem_Bcre
                    outann_str = rem_Aann + rem_Bann  # string order
                    outann = list(reversed(outann_str))  # tensor axis order q'1..q'r
                    # letters
                    lab = {}
                    it = iter(LET)
                    for o in allops:
                        lab[o] = next(it)
                    aidx = "".join(
                        [lab[("A", "c", i)] for i in range(kk)]
                        + [lab[("A", "a", i)] for i in range(kk)]
                    )
                    bidx = "".join(
                        [lab[("B", "c", i)] for i in range(ll)]
                        + [lab[("B", "a", i)] for i in range(ll)]
                    )
                    terms, ops = [aidx, bidx], [Ak, Bl]
                    for ao, bo, kd in pairs:
                        terms.append(lab[("A",) + ao] + lab[("B",) + bo])
                        ops.append(G if kd == "g" else E)
                    oidx = "".join(lab[o] for o in outcre) + "".join(
                        lab[o] for o in outann
                    )
                    spec = ",".join(terms) + "->" + oidx
                    if kk == 0:
                        spec = spec.replace(",,", ",")
                    # handle scalar operands
                    if kk == 0 or ll == 0:
                        pass
                    if kk == 0:
                        terms = terms[1:]
                        ops = ops[1:]
                        T = (
                            Ak
                            * np.einsum(
                                ",".join(terms) + "->" + oidx, *ops, optimize=True
                            )
                            if terms
                            else Ak * Bl
                        )
                    elif ll == 0:
                        terms = [terms[0]] + terms[2:]
                        ops = [ops[0]] + ops[2:]
                        T = Bl * np.einsum(
                            ",".join(terms) + "->" + oidx, *ops, optimize=True
                        )
                    else:
                        T = np.einsum(spec, *ops, optimize=True)
                    if r == 0:
                        add(
                            0,
                            float(T)
                            * sign
                            * mult
                            / (math.factorial(kk) ** 2 * math.factorial(ll) ** 2),
                        )
                    else:
                        R = antisym(np.asarray(T), r)
                        add(
                            r,
                            R
                            * (
                                sign
                                * mult
                                / (math.factorial(kk) ** 2 * math.factorial(ll) ** 2)
                            ),
                        )
    return out


def lin(*pairs):
    """linear combination of operators: lin((c1,A),(c2,B),...)"""
    out = {}
    for c, A in pairs:
        for k, T in A.items():
            out[k] = out.get(k, 0) + c * T
    return out


def comm(A, B, gamma, maxrank=2):
    return lin(
        (1.0, product(A, B, gamma, maxrank)), (-1.0, product(B, A, gamma, maxrank))
    )


def dagger(A):
    out = {}
    for k, T in A.items():
        if k == 0:
            out[0] = T
        else:
            out[k] = np.transpose(T, list(range(k, 2 * k)) + list(range(k)))
    return out
