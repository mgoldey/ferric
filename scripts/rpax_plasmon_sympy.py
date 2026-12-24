#!/usr/bin/env python3
"""Sympy/numpy checks of the RPAx (TDHF-kernel) plasmon energy, closed and open shell.

Theory and notation: `book/src/18-rpa/07-rpax-plasmon.md#rpax-plasmon`.
Every check prints "FAIL [<name>]" when it fails, and the script exits
nonzero if any did.

Code transcribed (ferric-rpa/src/exchange_variants.rs): RingProblem::restricted
builds, with K = 2 (ia|jb), J' = (ij|ab), X' = (ib|ja),

    singlet  A' = K - J',  B = K - X'
    triplet  A' = -J',     B = -X'

solve_ring diagonalizes S (A+B) S with S = (A-B)^1/2 and returns the channel
plasmon energy 1/2 (sum Omega - tr A), A = Delta + A'; RingProblem::rpax
weights the channels by 2 * rpax_ii_weight (1/2 singlet, 3/2 triplet) and
channel_second_order is -1/2 sum_pq B_pq^2 / (Delta_p + Delta_q).

The independent route is the definition: the spin-orbital TDHF matrices over
every spin-orbital excitation i -> a (spin flips included),
A = Delta + <aj||ib>, B = <ab||ij>, and the McLachlan-Ball energy
E = 1/2 * 1/2 (sum Omega - tr A), built by brute force from the same RI
factors.

  S1  (sympy) Spin adaptation: the 2x2 alpha/beta blocks of the
      spin-conserving A and B at fixed spatial (ia),(jb), rotated by
      U = [[1,1],[1,-1]]/sqrt2, are diagonal, with singlet A + B = D + 4J -
      J' - X', A - B = D - J' + X' and triplet A + B = D - J' - X',
      A - B = D - J' + X'.
  S2  (sympy) One mode: the plasmon energy 1/2 (sqrt((a-b)(a+b)) - a) with
      a = D + lam alpha, b = lam beta has lam^2 term -beta^2/(4 D) =
      -1/2 b^2/(2D) (the channel_second_order element), and alpha enters at
      lam^3 first.
  S3  (sympy) Per element, 1/2 * 1/2 [(2J - X')^2 + 3 X'^2] = J^2 - J X' +
      X'^2; with the a <-> b relabelling (sum X'^2/D = sum J^2/D) that is
      2 J^2 - J X' = J (2J - X'), the MP2 numerator.
  N   Numerical, random closed-shell RI model (3 occ, 4 vir, 9 aux):
      N1  [spectrum-vs-spin-orbital] the spin-orbital TDHF spectrum is the
          singlet spectrum plus the triplet spectrum three times.
      N2  [plasmon-vs-definition] the code's 1/2 [E_pl(S) + 3 E_pl(T)]
          equals the spin-orbital McLachlan-Ball energy.
      N3  [e2-identity] 1/2 [E2(S) + 3 E2(T)] equals RI-MP2 with exchange,
          -sum J (2J - X') / D, and the spin-orbital
          -1/4 sum |<ij||ab>|^2 / D, to 1e-14.
      N4  [naive-is-twice-mp2] the weight-free E2(S) + 3 E2(T) is 2 MP2.
      N5  [lambda-limit] E_RPAx(lam)/lam^2 -> MP2 as lam -> 0.
      N6  [exchange-off-is-drpa] with J' = X' = 0 the singlet (A' = B = K)
          plasmon is the dRPA plasmon of canonical_plasmon_drpa and the
          triplet plasmon is 0.
      N7  [riccati-is-plasmon] 1/2 tr(B T) with T = Y X^-1 from the code's
          eigenvectors is the channel plasmon (RPAx-II = RPAx).
      N8  [rccd-second-order] rccd_family's 1:1 channels (same B) have
          second-order term E_OS + 2 E_SS = MP2 + E_SS, not MP2.
      N9  [instability-reported] a triplet with A - B positive definite and
          A + B indefinite has a negative smallest Omega^2 of S (A+B) S.

Open shell (UHF; `book/src/18-rpa/07-rpax-plasmon.md#rpax-plasmon-open-shell`).
Code transcribed: RingProblem::unrestricted_from builds two channels,

    spin-conserving  A' = (ia|jb) - d_st (ij|ab),  B = (ia|jb) - d_st (ib|ja)
    spin-flip        A' = -(ij|ab) within one flip direction,
                     B  = -(ib|ja) between the two directions

each with weight 2 * rpax_ii_weight = 1/2. The independent route is again the
spin-orbital definition, now with different orbitals and orbital energies per
spin.

  U1  (sympy) [u-spin-blocks] the spin sums of <aj||ib> and <ab||ij> give that
      block structure and nothing else: 16 spin cases each.
  U2  (sympy) [u-e2-per-element] the channels' second order per pair is MP2:
      same spin 1/4 (J - X)^2, opposite spin 1/2 J^2 from the
      spin-conserving block and 1/2 J^2 from the spin-flip block.
  U   Numerical, random UHF-like model (3 alpha, 2 beta of 6 orbitals):
      U3  [u-spectrum-vs-spin-orbital] the two channels hold the whole
          spin-orbital spectrum.
      U4  [u-plasmon-vs-definition] 1/2 [E_pl(sc) + E_pl(sf)] equals the
          spin-orbital McLachlan-Ball energy.
      U5  [u-e2-identity] the same weights on the second-order terms give
          the spin-orbital MP2, and the spin-flip channel alone gives half
          of its opposite-spin part.
      U6  [u-closed-shell-limit] equal spins give E_pl(sc) = E_pl(S) +
          E_pl(T), E_pl(sf) = 2 E_pl(T) and the closed-shell E_RPAx.

Zero modes of A - B AND A + B
(`book/src/18-rpa/07-rpax-plasmon.md#rpax-plasmon-zero-modes`). Code
transcribed: solve_paired_zeros takes P = A - B and Q = A + B with their near-zero
eigenvalues set to 0, pairs the null vectors by the SVD of V_-^T V_+, and
returns 1/2 (sum Omega - 1/2 tr(P + Q)) and T = Y X^-1. The claim is that both
are the eps -> 0 limit of A + eps, which has no zero mode.

  Z1  (sympy) [z-shared-limit] one null vector of both, 2x2: the energy and T
      tend to those of the complement, T = 0 on the vector (B v = 0).
      [z-amplitude-not-unique] with eps in A - B and kappa eps in A + B the energy
      has the same limit, but T -> (1 - sqrt(kappa))/(1 + sqrt(kappa)) on the vector.
  Z2  (sympy) [z-two-vectors-limit] null vectors u of P and w of Q at cosine c,
      2x2 with general p, q, c: Omega of the zero mode is eps/c + O(eps^2),
      the other tends to c sqrt(p q), and T(eps) to the T the rule builds from
      X - Y = u, X + Y = w. B u and B w are not zero.
  Z3  Numerical [z-spin-rotation-limit], 3x3 with null vectors (u, -w) and
      (u, w), the form of the spin rotation: rule against the shifted problem.
  Z4  Numerical [z-projection-is-wrong] taking the two vectors out as if
      B v = 0 held changes the Z3 energy.

Mutations (each turns the named check red):
  - MB_HALF, the McLachlan-Ball 1/2, 0.5 -> 1.0                 [e2-identity]
  - TRIPLET_MULT, the triplet multiplicity, 3.0 -> 1.0          [plasmon-vs-definition]
  - singlet A' with K/2 for K                                   [plasmon-vs-definition]
  - triplet A' sign, -J' -> +J'                                 [spectrum-vs-spin-orbital]
  - OPPOSITE_SPIN_EXCHANGE, 0.0 -> 1.0                          [u-plasmon-vs-definition]
  - U_WEIGHT, the weight of an open-shell channel, 0.5 -> 0.25  [u-e2-identity]
  - U_WEIGHT, 0.5 -> 1.0 (no McLachlan-Ball 1/2)                [u-closed-shell-limit]
  - the sign of the alpha -> beta block of the spin-flip A'     [u-spectrum-vs-spin-orbital]
  - PAIR_WEIGHT, the weight of X + Y against X - Y in a pair,
    1.0 -> 2.0                                                  [z-two-vectors-limit]
  (Flipping the sign of a channel's B is not a mutation: (A+B)(A-B) and
  (A-B)(A+B) have one spectrum, and E2 reads B^2.)

Run: python3 scripts/rpax_plasmon_sympy.py  (needs sympy, numpy)
"""

import itertools
import sys

import numpy as np
import sympy as sp

FAILED = []


def check(name, ok, detail=""):
    if ok:
        print(f"ok   [{name}] {detail}")
    else:
        print(f"FAIL [{name}] {detail}")
        FAILED.append(name)


MB_HALF = 0.5  # RingProblem::rpax weight = 2 * rpax_ii_weight = MB_HALF * multiplicity
TRIPLET_MULT = 3.0
U_WEIGHT = 0.5  # 2 * rpax_ii_weight of the spin-conserving and spin-flip blocks
OPPOSITE_SPIN_EXCHANGE = 0.0  # exchange between unlike spins: none
PAIR_WEIGHT = 1.0  # X + Y = PAIR_WEIGHT * v_+ where X - Y = v_- (Omega -> 0)


# ------------------------------------------------------------ S. symbolic
def spin_adaptation():
    D, J, Jp, Xp = sp.symbols("D J Jp Xp", real=True)
    # Spin-orbital blocks at fixed spatial (ia),(jb); rows/cols (alpha, beta).
    # A = D + (ia|jb) - delta_st (ij|ab); B = (ia|jb) - delta_st (ib|ja).
    A = sp.Matrix([[D + J - Jp, J], [J, D + J - Jp]])
    B = sp.Matrix([[J - Xp, J], [J, J - Xp]])
    U = sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    apb = sp.simplify(U.T * (A + B) * U)
    amb = sp.simplify(U.T * (A - B) * U)
    want_s = (D + 4 * J - Jp - Xp, D - Jp + Xp)
    want_t = (D - Jp - Xp, D - Jp + Xp)
    ok = (
        sp.simplify(apb[0, 1]) == 0
        and sp.simplify(amb[0, 1]) == 0
        and sp.simplify(apb[0, 0] - want_s[0]) == 0
        and sp.simplify(amb[0, 0] - want_s[1]) == 0
        and sp.simplify(apb[1, 1] - want_t[0]) == 0
        and sp.simplify(amb[1, 1] - want_t[1]) == 0
    )
    check("spin-adaptation", ok, f"singlet A+B={apb[0, 0]}, triplet A+B={apb[1, 1]}")


def one_mode():
    D, alpha, beta, lam = sp.symbols("D alpha beta lambda", positive=True)
    a = D + lam * alpha
    b = lam * beta
    e = sp.Rational(1, 2) * (sp.sqrt((a - b) * (a + b)) - a)
    ser = sp.series(e, lam, 0, 4).removeO()
    c1 = sp.simplify(ser.coeff(lam, 1))
    c2 = sp.simplify(ser.coeff(lam, 2))
    c3 = sp.simplify(ser.coeff(lam, 3))
    check(
        "one-mode-second-order",
        c1 == 0
        and sp.simplify(c2 + beta**2 / (4 * D)) == 0
        and sp.diff(c2, alpha) == 0,
        f"lam^2: {c2}; lam^3: {c3}",
    )
    check("one-mode-third-order-has-alpha", sp.diff(c3, alpha) != 0, f"{c3}")


def per_element():
    J, Xp = sp.symbols("J Xp", real=True)
    lhs = (
        sp.nsimplify(MB_HALF)
        * sp.Rational(1, 2)
        * ((2 * J - Xp) ** 2 + sp.nsimplify(TRIPLET_MULT) * Xp**2)
    )
    ok = sp.expand(lhs - (J**2 - J * Xp + Xp**2)) == 0
    # after sum X'^2/D = sum J^2/D: J^2 + J^2 - J X' = J (2J - X')
    ok = ok and sp.expand(sp.expand(lhs).subs(Xp**2, J**2) - J * (2 * J - Xp)) == 0
    check("per-element-numerator", ok, f"{sp.expand(lhs)}")


def open_shell_blocks():
    """The spin sums of the TDHF couplings, one spin case at a time.

    An excitation is (spin of i, spin of a). <aj||ib> = (ai|jb) - (ab|ji) and
    <ab||ij> = (ai|bj) - (aj|bi), and a chemists' integral (pq|rs) needs equal
    spins in each pair.
    """
    J, Jp, Xp = sp.symbols("J Jp Xp")
    ok = True

    def d(s, t):
        return int(s == t)

    for si, sa, sj, sb in itertools.product((0, 1), repeat=4):
        a_term = J * d(sa, si) * d(sj, sb) - Jp * d(sa, sb) * d(sj, si)
        b_term = J * d(sa, si) * d(sb, sj) - Xp * d(sa, sj) * d(sb, si)
        conserving = (si == sa, sj == sb)
        if all(conserving):
            want = (J - Jp * d(si, sj), J - Xp * d(si, sj))
        elif any(conserving):
            want = (0, 0)  # the channels do not mix
        else:
            want = (-Jp * d(si, sj), -Xp * d(si, sb))
        ok = (
            ok and sp.expand(a_term - want[0]) == 0 and sp.expand(b_term - want[1]) == 0
        )
    check("u-spin-blocks", ok, "16 spin cases of A' and B")


def open_shell_per_element():
    J, X = sp.symbols("J X", real=True)
    w = sp.nsimplify(U_WEIGHT) * sp.Rational(1, 2)
    same = w * (J - X) ** 2  # 1/4 |<ij||ab>|^2 for one spin
    conserving = 2 * w * J**2  # the alpha-beta and the beta-alpha block
    flip = 2 * w * J**2  # (ib|ja)^2 relabelled a <-> b, both blocks
    ok = (
        sp.expand(same - (J - X) ** 2 / 4) == 0
        and sp.expand(conserving - J**2 / 2) == 0
        and sp.expand(conserving + flip - J**2) == 0
    )
    check("u-e2-per-element", ok, f"same {same}; opposite {conserving} + {flip}")


# ------------------------------------------------------------ N. numerics
rng = np.random.default_rng(20261217)


def model(no, nv, naux, scale=0.18):
    nmo = no + nv
    eps = np.concatenate(
        [np.sort(rng.uniform(-2.0, -0.7, no)), np.sort(rng.uniform(0.3, 2.2, nv))]
    )
    full = scale * rng.standard_normal((naux, nmo, nmo))
    full = 0.5 * (full + full.transpose(0, 2, 1))
    return eps, full


def blocks(eps, full, no):
    """J = (ia|jb), J' = (ij|ab), X' = (ib|ja) as (ov x ov), and gaps."""
    nv = len(eps) - no
    lov = full[:, :no, no:]
    loo = full[:, :no, :no]
    lvv = full[:, no:, no:]
    j4 = np.einsum("Pia,Pjb->iajb", lov, lov)
    jp4 = np.einsum("Pij,Pab->iajb", loo, lvv)
    xp4 = np.einsum("Pib,Pja->iajb", lov, lov)
    n = no * nv
    d = (eps[no:][None, :] - eps[:no][:, None]).ravel()
    return j4.reshape(n, n), jp4.reshape(n, n), xp4.reshape(n, n), d


def channels(j, jp, xp):
    """exchange_variants.rs RingProblem::restricted: (A', B) per channel."""
    k = 2.0 * j
    singlet = (k - jp, k - xp)
    triplet = (-jp, -xp)
    return singlet, triplet


def solve_ring(d, a_x, b):
    """exchange_variants.rs solve_ring: plasmon, min Omega^2, T = Y X^-1."""
    a = np.diag(d) + a_x
    w_m, v_m = np.linalg.eigh(a - b)
    s = (v_m * np.sqrt(w_m)) @ v_m.T
    s_inv = (v_m / np.sqrt(w_m)) @ v_m.T
    w, z = np.linalg.eigh(s @ (a + b) @ s)
    om = np.sqrt(np.maximum(w, 0.0))
    x = 0.5 * (s @ z + (s_inv @ z) * om)
    y = 0.5 * (s @ z - (s_inv @ z) * om)
    t = y @ np.linalg.inv(x)
    return 0.5 * (om.sum() - np.trace(a)), w.min(), 0.5 * (t + t.T)


def second_order(d, b):
    """exchange_variants.rs channel_second_order."""
    return -0.5 * float(np.sum(b * b / (d[:, None] + d[None, :])))


def rpax(eps, full, no, lam=1.0):
    j, jp, xp, d = blocks(eps, full, no)
    j, jp, xp = lam * j, lam * jp, lam * xp
    weights = (MB_HALF * 1.0, MB_HALF * TRIPLET_MULT)
    out = []
    for (a_x, b), w in zip(channels(j, jp, xp), weights):
        e, w2, t = solve_ring(d, a_x, b)
        out.append(dict(e=e, w2=w2, e2=second_order(d, b), weight=w, t=t, b=b))
    return out, (j, jp, xp, d)


def spin_orbital(eps, full, no):
    """Brute-force spin-orbital TDHF over every i -> a, spin flips included.

    One entry per spin: eps[s], full[s] = L_P,pq in the orbitals of spin s, and
    no[s]. Returns the spectrum of Omega^2, the McLachlan-Ball energy and the
    (same-spin, opposite-spin) MP2 energies.
    """
    so = [(p, s) for s in (0, 1) for p in range(len(eps[s]))]
    occ = [q for q in so if q[0] < no[q[1]]]
    vir = [q for q in so if q[0] >= no[q[1]]]

    def g(p, q, r, t):  # (pq|rt) in spin orbitals
        if p[1] != q[1] or r[1] != t[1]:
            return 0.0
        return float(full[p[1]][:, p[0], q[0]] @ full[r[1]][:, r[0], t[0]])

    def anti(p, q, r, t):  # <pq||rt> = (pr|qt) - (pt|qr)
        return g(p, r, q, t) - g(p, t, q, r)

    exc = [(i, a) for i in occ for a in vir]
    n = len(exc)
    A = np.zeros((n, n))
    B = np.zeros((n, n))
    dd = np.zeros(n)
    for x, (i, a) in enumerate(exc):
        dd[x] = eps[a[1]][a[0]] - eps[i[1]][i[0]]
        for y, (jj, b) in enumerate(exc):
            A[x, y] = (dd[x] if x == y else 0.0) + anti(a, jj, i, b)
            B[x, y] = anti(a, b, i, jj)
    w2 = np.linalg.eigvals((A - B) @ (A + B)).real
    e = 0.5 * 0.5 * (np.sqrt(w2).sum() - np.trace(A))
    # MP2 = -1/4 sum_{ijab} |<ij||ab>|^2 / D over spin orbitals
    mp2 = {True: 0.0, False: 0.0}
    gap = {(i, a): eps[a[1]][a[0]] - eps[i[1]][i[0]] for i in occ for a in vir}
    for i in occ:
        for jj in occ:
            for a in vir:
                for b in vir:
                    mp2[i[1] == jj[1]] -= (
                        0.25 * anti(i, jj, a, b) ** 2 / (gap[i, a] + gap[jj, b])
                    )
    return np.sort(w2), e, (mp2[True], mp2[False])


def open_shell_channels(eps, basis, c, no):
    """exchange_variants.rs RingProblem::unrestricted_from: (gaps, A', B) of the
    spin-conserving and of the spin-flip channel. Spin s has the orbitals c[s]
    (columns) of the factors `basis` and the energies eps[s], no[s] occupied."""
    nmo = basis.shape[1]

    def band(s, p, t, q):  # L_P,pq, p of spin s, q of spin t
        return np.einsum("Pmn,mp,nq->Ppq", basis, c[s][:, p], c[t][:, q])

    o = [slice(0, n) for n in no]
    v = [slice(n, nmo) for n in no]

    def gaps(s, t):  # i of spin s -> a of spin t
        return (eps[t][v[t]][None, :] - eps[s][o[s]][:, None]).ravel()

    def coulomb(s, t):  # (ia|jb): i, a of spin s; j, b of spin t
        x = np.einsum("Pia,Pjb->iajb", band(s, o[s], s, v[s]), band(t, o[t], t, v[t]))
        return x.reshape(len(gaps(s, s)), len(gaps(t, t)))

    def ijab(si, sa, sj, sb):  # (ij|ab) for i -> a, j -> b
        x = np.einsum(
            "Pij,Pab->iajb", band(si, o[si], sj, o[sj]), band(sa, v[sa], sb, v[sb])
        )
        return x.reshape(len(gaps(si, sa)), len(gaps(sj, sb)))

    def ibja(si, sa, sj, sb):  # (ib|ja) for i -> a, j -> b
        x = np.einsum(
            "Pib,Pja->iajb", band(si, o[si], sb, v[sb]), band(sj, o[sj], sa, v[sa])
        )
        return x.reshape(len(gaps(si, sa)), len(gaps(sj, sb)))

    def like(s, t):  # exchange couples equal spins only
        return 1.0 if s == t else OPPOSITE_SPIN_EXCHANGE

    a_sc = np.block(
        [
            [coulomb(s, t) - like(s, t) * ijab(s, s, t, t) for t in (0, 1)]
            for s in (0, 1)
        ]
    )
    b_sc = np.block(
        [
            [coulomb(s, t) - like(s, t) * ibja(s, s, t, t) for t in (0, 1)]
            for s in (0, 1)
        ]
    )
    d_sc = np.concatenate([gaps(0, 0), gaps(1, 1)])

    # Flips: alpha -> beta, then beta -> alpha.
    n1, n2 = len(gaps(0, 1)), len(gaps(1, 0))
    x_flip = ibja(0, 1, 1, 0)
    a_sf = np.block(
        [
            [-ijab(0, 1, 0, 1), np.zeros((n1, n2))],
            [np.zeros((n2, n1)), -ijab(1, 0, 1, 0)],
        ]
    )
    b_sf = np.block([[np.zeros((n1, n1)), -x_flip], [-x_flip.T, np.zeros((n2, n2))]])
    d_sf = np.concatenate([gaps(0, 1), gaps(1, 0)])
    return (d_sc, a_sc, b_sc), (d_sf, a_sf, b_sf)


def open_shell_checks():
    nmo, no = 6, (3, 2)
    eps_a, basis = model(no[0], nmo - no[0], 9)
    eps_b, _ = model(no[1], nmo - no[1], 9)
    c_b = np.linalg.qr(rng.standard_normal((nmo, nmo)))[0]
    eps, c = (eps_a, eps_b), (np.eye(nmo), c_b)
    chans = open_shell_channels(eps, basis, c, no)
    full = [np.einsum("Pmn,mp,nq->Ppq", basis, x, x) for x in c]
    w2_so, e_so, (mp2_same, mp2_opp) = spin_orbital(eps, full, no)

    def spec(d, a_x, b):
        a = np.diag(d) + a_x
        return np.linalg.eigvals((a - b) @ (a + b)).real

    w2 = np.sort(np.concatenate([spec(*x) for x in chans]))
    check(
        "u-spectrum-vs-spin-orbital",
        w2_so.min() > 0 and np.allclose(w2, w2_so, atol=1e-10),
        f"max |dOmega^2| {np.max(np.abs(w2 - w2_so)):.2e}, min {w2_so.min():.3f}",
    )
    e = U_WEIGHT * sum(solve_ring(*x)[0] for x in chans)
    check(
        "u-plasmon-vs-definition",
        abs(e - e_so) < 1e-12,
        f"code {e:.14f} vs spin-orbital {e_so:.14f}",
    )
    e2_sc, e2_sf = (U_WEIGHT * second_order(d, b) for d, _, b in chans)
    check(
        "u-e2-identity",
        abs(e2_sc + e2_sf - mp2_same - mp2_opp) < 1e-14
        and abs(e2_sf - 0.5 * mp2_opp) < 1e-14
        and abs(mp2_opp) > 1e-3,
        f"sc {e2_sc:.14f} + sf {e2_sf:.14f}; MP2 same {mp2_same:.14f}, opposite {mp2_opp:.14f}",
    )

    # Equal spins: the closed-shell channels.
    n = no[0]
    r, _ = rpax(eps_a, basis, n)
    pl = [
        solve_ring(*x)[0]
        for x in open_shell_channels((eps_a, eps_a), basis, (c[0], c[0]), (n, n))
    ]
    e_r = sum(x["weight"] * x["e"] for x in r)
    check(
        "u-closed-shell-limit",
        abs(pl[0] - r[0]["e"] - r[1]["e"]) < 1e-12
        and abs(pl[1] - 2.0 * r[1]["e"]) < 1e-12
        and abs(U_WEIGHT * sum(pl) - e_r) < 1e-12,
        f"sc {pl[0]:.12f}, sf {pl[1]:.12f}; S {r[0]['e']:.12f}, T {r[1]['e']:.12f}",
    )


def numerical_checks():
    no, nv, naux = 3, 4, 9
    eps, full = model(no, nv, naux)
    chans, (j, jp, xp, d) = rpax(eps, full, no)
    e_rpax = sum(c["weight"] * c["e"] for c in chans)
    e2 = sum(c["weight"] * c["e2"] for c in chans)
    dsum = d[:, None] + d[None, :]
    mp2 = -float(np.sum(j * (2 * j - xp) / dsum))

    # N1 spectrum
    w2_so, e_so, mp2_so = spin_orbital([eps] * 2, [full] * 2, [no] * 2)
    mp2_so = sum(mp2_so)
    a_s, b_s = channels(j, jp, xp)[0]
    a_t, b_t = channels(j, jp, xp)[1]

    def spec(a_x, b):
        a = np.diag(d) + a_x
        return np.linalg.eigvals((a - b) @ (a + b)).real

    adapted = np.sort(np.concatenate([spec(a_s, b_s)] + [spec(a_t, b_t)] * 3))
    check(
        "spectrum-vs-spin-orbital",
        np.allclose(adapted, w2_so, atol=1e-10),
        f"max |dOmega^2| {np.max(np.abs(adapted - w2_so)):.2e}",
    )
    # N2 energy
    check(
        "plasmon-vs-definition",
        abs(e_rpax - e_so) < 1e-12,
        f"code {e_rpax:.14f} vs spin-orbital {e_so:.14f}",
    )
    # N3 second order
    check(
        "e2-identity",
        abs(e2 - mp2) < 1e-14 and abs(mp2 - mp2_so) < 1e-14,
        f"1/2[E2(S)+3E2(T)] {e2:.16f}, MP2 {mp2:.16f}, spin-orbital MP2 {mp2_so:.16f}",
    )
    naive = chans[0]["e2"] + 3.0 * chans[1]["e2"]
    check(
        "naive-is-twice-mp2", abs(naive - 2.0 * mp2) < 1e-14, f"{naive:.16f} vs 2 MP2"
    )
    # N5 lambda limit
    lam = 1e-4
    cl, _ = rpax(eps, full, no, lam)
    e_l = sum(c["weight"] * c["e"] for c in cl) / lam**2
    check(
        "lambda-limit",
        abs(e_l - mp2) < 1e-3 * abs(mp2),
        f"E(lam)/lam^2 {e_l:.10f} vs MP2 {mp2:.10f}",
    )
    # N6 exchange off
    zero = np.zeros_like(j)
    (a_s0, b_s0), (a_t0, b_t0) = channels(j, zero, zero)
    e_s0, _, _ = solve_ring(d, a_s0, b_s0)
    e_t0, _, _ = solve_ring(d, a_t0, b_t0)
    k = 2.0 * j
    a_d = np.diag(d) + k
    w2_d = np.linalg.eigvals((a_d - k) @ (a_d + k)).real  # canonical_plasmon_drpa
    e_drpa = 0.5 * (np.sqrt(w2_d).sum() - np.trace(a_d))
    check(
        "exchange-off-is-drpa",
        abs(e_s0 - e_drpa) < 1e-13 and abs(e_t0) < 1e-13,
        f"singlet {e_s0:.14f} vs dRPA {e_drpa:.14f}, triplet {e_t0:.1e}",
    )
    # N7 Riccati amplitudes give the plasmon
    ok = True
    for c, (a_x, b) in zip(chans, channels(j, jp, xp)):
        t = c["t"]
        a = np.diag(d) + a_x
        res = b + a @ t + t @ a + t @ b @ t
        ok = (
            ok
            and np.max(np.abs(res)) < 1e-11
            and abs(0.5 * np.sum(b * t) - c["e"]) < 1e-12
        )
    check("riccati-is-plasmon", ok, "1/2 tr(B T) == 1/2 (sum Omega - tr A) per channel")
    # N8 rccd_family second order (1:1 weights, same B)
    e2_rccd = chans[0]["e2"] + chans[1]["e2"]
    e_os = -float(np.sum(j * j / dsum))
    e_ss = -float(np.sum(j * (j - xp) / dsum))
    check(
        "rccd-second-order",
        abs(e2_rccd - (e_os + 2 * e_ss)) < 1e-14 and abs(e2_rccd - mp2) > 1e-4,
        f"rCCD E2 {e2_rccd:.12f} = E_OS + 2 E_SS {e_os + 2 * e_ss:.12f}; MP2 {mp2:.12f}",
    )
    # N9 instability: pull the triplet A+B indefinite, keep A-B positive
    a_t, b_t = channels(j, jp, xp)[1]
    shift = np.eye(len(d)) * 0.5 * (d.min() + 0.2)
    a_bad, b_bad = a_t - shift, b_t - shift
    a_full = np.diag(d) + a_bad
    w_m = np.linalg.eigvalsh(a_full - b_bad)
    w_p = np.linalg.eigvalsh(a_full + b_bad)
    _, w2_min, _ = solve_ring(d, a_bad, b_bad)
    check(
        "instability-reported",
        w_m.min() > 0 and w_p.min() < 0 and w2_min < 0,
        f"min eig(A-B) {w_m.min():.3f}, min eig(A+B) {w_p.min():.3f}, min Omega^2 {w2_min:.3f}",
    )


# ------------------------------------------------------------ Z. zero modes
def paired_zeros(p, q, tol=1e-9):
    """exchange_variants.rs solve_paired_zeros on matrices with exact zeros."""
    (w_m, v_m), (w_p, v_p) = np.linalg.eigh(p), np.linalg.eigh(q)
    w_m, w_p = np.where(abs(w_m) < tol, 0.0, w_m), np.where(abs(w_p) < tol, 0.0, w_p)
    null_m, null_p = v_m[:, w_m == 0.0], v_p[:, w_p == 0.0]
    g, cos, ht = np.linalg.svd(null_m.T @ null_p)
    assert len(cos) == null_m.shape[1] == null_p.shape[1] and cos.min() > tol
    s = (v_m * np.sqrt(w_m)) @ v_m.T
    w, z = np.linalg.eigh(s @ q @ s)
    k = len(cos)
    om = np.sqrt(w[k:])
    plus = np.hstack([PAIR_WEIGHT * null_p @ ht.T, s @ z[:, k:]])
    minus = np.hstack([null_m @ g, (q @ s @ z[:, k:]) / om])
    t = (plus - minus) @ np.linalg.inv(plus + minus)
    return 0.5 * (om.sum() - 0.5 * (w_m.sum() + w_p.sum())), t


def shifted(p, q, eps):
    """The same channel with A -> A + eps: positive definite, no zero mode."""
    one = np.eye(len(p))
    p, q = p + eps * one, q + eps * one
    a, b = 0.5 * (p + q), 0.5 * (q - p)
    e, _, t = solve_ring(np.zeros(len(p)), a, b)
    return e, t


def shifted_limit(p, q):
    """(E, T) of `shifted` extrapolated to eps = 0 through eight shifts,
    large enough that round-off in the shifted T stays under 1e-10."""
    eps = [4e-3 * k for k in range(1, 9)]
    c = [np.prod([y / (y - x) for y in eps if y != x]) for x in eps]
    pts = [shifted(p, q, x) for x in eps]
    return sum(k * e for k, (e, _) in zip(c, pts)), sum(
        k * t for k, (_, t) in zip(c, pts)
    )


def zero_mode_limits():
    eps, p, q, y = sp.symbols("epsilon p q y", positive=True)
    # Z1: the common null vector decouples; its own 1x1 problem is A = eps, B = 0.
    a, b = eps, sp.Integer(0)
    om = sp.sqrt((a - b) * (a + b))
    t = sp.simplify((om - (a - b)) / (om + (a - b)))
    check(
        "z-shared-limit",
        sp.limit((om - a) / 2, eps, 0) == 0 and sp.limit(t, eps, 0) == 0,
        f"plasmon term {sp.simplify((om - a) / 2)}, T = {t}",
    )
    # The same mode with eps in A - B and k eps in A + B: Omega (X + Y) =
    # (A - B)(X - Y) and Omega (X - Y) = (A + B)(X + Y).
    k = sp.symbols("kappa", positive=True)
    om, a = sp.sqrt(eps * k * eps), (eps + k * eps) / 2
    minus = k * eps / om  # X - Y with X + Y = 1
    t = sp.simplify((1 - minus) / (1 + minus))
    want = (1 - sp.sqrt(k)) / (1 + sp.sqrt(k))
    check(
        "z-amplitude-not-unique",
        sp.simplify(eps * minus - om) == 0
        and sp.limit((om - a) / 2, eps, 0) == 0
        and sp.simplify(t - want) == 0,
        f"plasmon term -> 0 for every kappa, T = {t}",
    )
    # Z2: P = p u_perp u_perp^T, Q = q w_perp w_perp^T, cosine c between the null
    # vectors u and w. c = (1 - x^2)/(1 + x^2) with x = 1/(1 + y) covers 0 < c < 1
    # and keeps everything rational.
    x = 1 / (1 + y)
    c, s = sp.factor((1 - x**2) / (1 + x**2)), sp.factor(2 * x / (1 + x**2))
    u, w = sp.Matrix([1, 0]), sp.Matrix([c, s])
    u_p, w_p = sp.Matrix([0, 1]), sp.Matrix([-s, c])
    pm, qm = p * u_p * u_p.T, q * w_p * w_p.T
    pe, qe = pm + eps * sp.eye(2), qm + eps * sp.eye(2)
    tr, det = sp.simplify((pe * qe).trace()), sp.factor((pe * qe).det())
    # Omega_0^2 Omega_1^2 = det and Omega_0^2 + Omega_1^2 = tr.
    big_sq = sp.simplify(tr.subs(eps, 0))
    small_sq = sp.simplify(sp.limit(det / eps**2, eps, 0) / big_sq)  # over eps^2
    ok = (
        sp.simplify(big_sq - p * q * c**2) == 0
        and sp.simplify(small_sq - 1 / c**2) == 0
    )
    # T = (H - 1)(H + 1)^-1 with H = (X + Y)(X - Y)^-1, the positive definite
    # root of H Q H = P: the geometric mean of P and Q^-1, closed in 2x2.
    root_p, root_q = sp.sqrt(p + eps), sp.sqrt(q + eps)  # sqrt(det) over sqrt(eps)
    h = (pe + root_p / root_q * qe.adjugate()) / sp.sqrt(tr + 2 * eps * root_p * root_q)
    at = {
        p: sp.Rational(7, 5),
        q: sp.Rational(3, 4),
        y: sp.Rational(5, 2),
        eps: sp.Rational(1, 9),
    }
    ok = ok and all(abs(sp.N(z, 30)) < 1e-25 for z in (h * qe * h - pe).subs(at))
    # The rule: X - Y = u with X + Y = w on the zero mode; X + Y = P^1/2 z,
    # X - Y = Q (X + Y) / Omega on the other, P^1/2 z along u_perp.
    plus = sp.Matrix.hstack(sp.Rational(PAIR_WEIGHT) * w, u_p)
    minus = sp.Matrix.hstack(u, qm * u_p / (c * sp.sqrt(p * q)))
    diff = (plus * minus.inv() - h.subs(eps, 0)).applyfunc(sp.simplify)
    b0 = (qm - pm) / 2
    b_vanishes = any((b0 * v).applyfunc(sp.simplify) == sp.zeros(2, 1) for v in (u, w))
    check(
        "z-two-vectors-limit",
        ok and diff == sp.zeros(2, 2) and not b_vanishes,
        f"Omega_1 -> c sqrt(p q), Omega_0 -> eps / c; H: rule - limit = {list(diff)}",
    )


def zero_mode_numbers():
    # Null vectors (u, -w), (u, w) with |u| != |w|: B does not vanish on them.
    v_m, v_p = np.array([0.9, 0.4, -0.35]), np.array([0.9, 0.4, 0.35])
    v_m, v_p = v_m / np.linalg.norm(v_m), v_p / np.linalg.norm(v_p)

    def with_null(v, seed):
        m = np.random.default_rng(seed).standard_normal((3, 3))
        keep = np.eye(3) - np.outer(v, v)
        return keep @ (np.eye(3) + 0.2 * (m + m.T)) @ keep

    p, q = with_null(v_m, 5), with_null(v_p, 6)
    (e, t), (e0, t0) = paired_zeros(p, q), shifted_limit(p, q)
    b = 0.5 * (q - p)
    check(
        "z-spin-rotation-limit",
        abs(e - e0) < 1e-10
        and np.max(np.abs(t - t0)) < 1e-10
        and np.linalg.norm(b @ v_m) > 1e-2,
        f"E rule {e:.12f}, eps -> 0 {e0:.12f}; max |dT| {np.max(np.abs(t - t0)):.1e}; |B v| = {np.linalg.norm(b @ v_m):.3f}",
    )
    # Projecting the (wrong) common vector out of both.
    v = v_m + v_p
    keep = np.eye(3) - np.outer(v, v) / (v @ v)
    basis = np.linalg.svd(keep)[0][:, :2]
    e_cut, _ = shifted(basis.T @ p @ basis, basis.T @ q @ basis, 0.0)
    check(
        "z-projection-is-wrong",
        abs(e_cut - e0) > 1e-3,
        f"projected {e_cut:.6f} vs {e0:.6f}",
    )


zero_mode_limits()
zero_mode_numbers()
spin_adaptation()
one_mode()
per_element()
numerical_checks()
open_shell_blocks()
open_shell_per_element()
open_shell_checks()

if FAILED:
    print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
    sys.exit(1)
print("\nall checks passed")
