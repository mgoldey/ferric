#!/usr/bin/env python3
"""Identities ferric-cc relies on: closed-shell (T) banding and LinLCCD spin adaptation.

Theory and notation: the coupled-cluster chapter, book/src/16-coupled-cluster/. Every claim asserts; the
script exits nonzero on any mismatch. Negative controls (deliberately wrong
variants that must NOT pass) guard against a vacuous pass.

Inputs are random, not converged CC amplitudes: each claim is an algebraic
identity that must hold for any closed-shell-structured t1/t2 and any
8-fold-symmetric RI integrals (pq|rs) = sum_P B^P_pq B^P_rs.

Claims
  1  (sympy) sum_{i<=j<=k<n} m(i,j,k) = n^3 with m = 1/3/6 for
     i=j=k / exactly two equal / all distinct
     (dlpno_ccsd_t.rs occ_triple_multiplicity; the same weights on virtual
     triples are ccsd_t_closed_shell.rs triple_multiplicity).
  2  The closed-shell per-triple sum f(i,j,k) = sum_abc Wt V / D at a fixed
     OCCUPIED triple (the module-doc equations of ccsd_t_closed_shell.rs: raw
     block w0, W summed over the 6 pair permutations, V with the singles, Wt
     with PySCF's r3 pattern on the virtual axes) is the same for all 6
     orderings of (i,j,k), and f(i,i,i) = 0 to rounding.
  3  sum_{i<=j<=k} m f / 3  ==  sum_{i,j,k} f / 3   (the occupied banding and
     divisor of dlpno_ccsd_t.rs screened_triple_energy).
  4  sum_{i,j,k} f / 3 equals the dense spin-orbital (T) of ccsd_t.rs (module
     doc formula, E = 1/36 sum (W+V) W / D) on the spin-orbital expansion of
     the same t1/t2/integrals. This pins the divisor 3 against an independent
     construction. The spin-orbital code's own banding, i<j<k over spin
     orbitals with divisor 6, equals the same 1/36 sum.
  4b The production kernel's banding: virtual triples a<=b<=c with weight
     m(a,b,c), the Wt pattern and the singles on the OCCUPIED axes of W at
     fixed (a,b,c), divisor 3 (ccsd_t_closed_shell.rs triple_energy,
     pair_job_energy, triple_multiplicity), equals the dense spin-orbital (T),
     and g(a,a,a) = 0 to rounding.
  5  Negative controls for 3/4: the spin-orbital banding transplanted
     (i<j<k, weight 6), the divisor 6, unit weights, and dropping the
     W(bca)+W(cab) terms of Wt must each FAIL.
  6  LinLCCD spin adaptation: the spin-orbital equations of linlccd.rs linlccd
       D t = <ij||ab> + 1/2 sum_kl <kl||ij> t_klab [+ 1/2 sum_cd <ab||cd> t_ijcd],
       E = 1/4 sum <ij||ab> t
     and the spatial equations of linlccd_amplitude.rs linlccd_masked_solve
     (hh coefficient OoGram::coeff = (ik|jl), energy loop)
       D T_iajb = (ia|jb) + sum_kl (ik|jl) T_kalb [+ sum_cd (ac|bd) T_icjd],
       E = sum (ia|jb) (2 T_iajb - T_ibja)
     give the same energy for drivers-only, hh and full, and
     T_iajb = t[i alpha, j beta, a alpha, b beta].
  7  Negative controls for 6: hh coefficient 1 instead of 1/2 (spin-orbital)
     and (ij|kl) instead of (ik|jl) (spatial) must each FAIL.
  8  The closed-shell RI working equations of linlccd_closed_shell.rs, as
     the code contracts them on T at [i,j,a,b]: (ia|jb) = sum_P B_ia B_jb;
     hh as one GEMM R[(ij),(ab)] += W[(ij),(kl)] T[(kl),(ab)] with
     W[i,j,k,l] = sum_P B_ik B_jl; pp by the pair-packed split of
     ri_ladder.rs (C+ = W_abcd + W_abdc for c<d, W_abcc on the diagonal;
     C- = W_abcd - W_abdc; tau+- the halves of T under c<->d; Z = C+ tau+^T
     plus the signed C- tau-^T) with W_abcd = (ac|bd) = sum_P B_ac B_bd,
     rebuilt from B (never stored as nv^4 in the RI route); Jacobi
     T <- R / D with D = e_i + e_j - e_a - e_b. Its fixed point gives the
     spin-orbital energy of claim 6 for drivers-only, hh and full, and its
     T equals the alpha-beta block. The packed pp ladder also equals the
     unpacked sum_cd (ac|bd) T_ijcd on a random pair-symmetric T.
     Negative control: the packed C+ with weight 1 on c<d (W_abcd alone)
     must FAIL.
  9  The direct solution of linlccd_hh_direct.rs: with
     M_ij,kl = delta (e_i + e_j) - (ik|jl) = U lam U^T,
       T^ab = U [(U^T V^ab) / (lam - e_a - e_b)],   V_ij^ab = (ia|jb),
     a panel of virtuals a at a time, gives the spin-orbital energy and
     alpha-beta amplitudes of claim 6 for hh, and T = V / D for drivers-only.
     The energy is summed inside a panel as V (2 T_ij^ab - T_ji^ab), which
     needs T_ij^ba = T_ji^ab. Negative control: M with (ij|kl) for (ik|jl)
     must FAIL.
  10 The pair equations of dlpno_linlccd.rs: with one orthonormal basis Q_ij
     per unordered pair i <= j, S^{ij,kl} = Q_ij^T Q_kl, and the stored pairs
     k <= l only,
       D~ t~^ij = V~^ij + sum_{k<=l} S [(ik|jl) t~^kl
                                        + (1 - d_kl) (il|jk) t~^kl^T] S^T,
       E = sum_{i<=j} (2 - d_ij) sum V~ (2 t~ - t~^T),
     with D~ = e_i + e_j - eps_a - eps_b from the eigenvalues of
     Q^T diag(e_v) Q. For complete random orthogonal Q the energy and the
     back-rotated amplitudes are those of claim 6 for hh. Negative control:
     t~^kl in place of its transpose for the (l, k) orientation must FAIL.

  11 The open-shell direct solution (linlccd_hh_direct.rs solve_spin_block,
     linlccd_u.rs): with different orbitals and occupations per spin, the
     spin-orbital hh equations split into
       same spin, i<j, a<b:  W = (ik|jl) - (il|jk), V = (ia|jb) - (ib|ja),
       opposite spin, all:   W = (ik|JL),           V = (ia|JB),
     each solved as in claim 9, V formed for a panel of a from that panel
     alone ((ib|ja) = (ja|ib)), and E = sum V T over the three blocks.
     Negative control: the same-spin W without its exchange must FAIL.

Independent routes: claims 4 and 4b compare with the dense spin-orbital (T)
built from the antisymmetrized integrals; claim 6 solves the spin-orbital
LinLCCD system densely and compares energy and amplitudes; claim 11 does so
for an open shell.

Scope: closed shell only, but for claim 11. The open-shell (T) of u_ccsd_t.rs
is checked by scripts/cc_uccsd_spin_blocks_sympy.py.

Mutations (each turns the script red):
  - the spin-orbital band divisor 6 replaced by 36 (marker "[FAIL] claim 4");
  - 2 W instead of 4 W in the transcribed occupied-axis Wt of claim 4b
    (marker "[FAIL] claim 4b");
  - (jc|kb) instead of (jb|kc) in the first singles term of claim 4b's V
    (marker "[FAIL] claim 4b");
  - drop the 2 on T in the transcribed spatial LinLCCD energy
    (2 T_iajb - T_ibja) (marker "[FAIL] claim 6");
  - + instead of - in the packed C- row of claim 8 (marker
    "[FAIL] claim 8");
  - the off-diagonal pair weight 2 dropped from the energy of claim 10
    (marker "[FAIL] claim 10");
  - (ib|ja) added instead of subtracted in the same-spin V of claim 11
    (marker "[FAIL] claim 11").

Run: python3 scripts/cc_triples_weights_and_linlccd_spin_adaptation_sympy.py
"""

import itertools
import sys

import numpy as np
import sympy as sp

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def control(name, wrong, right, tol):
    """A deliberately wrong variant must differ from `right` by more than tol."""
    dev = abs(wrong - right) / max(abs(right), 1e-300)
    check(f"control fails: {name}", dev > tol, f"(rel dev {dev:.2e})")


# ---------------------------------------------------------------- claim 1
def multiplicity(i, j, k):
    if i == k:
        return 1
    if i == j or j == k:
        return 3
    return 6


n = sp.symbols("n", integer=True, positive=True)
# classes: i=j=k (n), exactly two equal (2 * C(n,2) banded triples), distinct (C(n,3))
count = n * 1 + 2 * sp.binomial(n, 2) * 3 + sp.binomial(n, 3) * 6
check("claim 1 (sympy): sum m = n^3", sp.simplify(sp.expand_func(count) - n**3) == 0)
for nn in range(1, 7):
    s = sum(
        multiplicity(i, j, k)
        for i in range(nn)
        for j in range(i, nn)
        for k in range(j, nn)
    )
    assert s == nn**3, (nn, s)

# ---------------------------------------------------------------- inputs
rng = np.random.default_rng(31)
no, nv, naux = 4, 4, 14
nmo = no + nv
B = rng.normal(size=(naux, nmo, nmo))
B = 0.5 * (B + B.transpose(0, 2, 1))
B *= 0.15
eri = np.einsum("Ppq,Prs->pqrs", B, B)  # chemist (pq|rs), 8-fold symmetric
eps_o = np.sort(rng.uniform(-2.0, -0.5, no))
eps_v = np.sort(rng.uniform(0.3, 2.0, nv))
o = slice(0, no)
v = slice(no, nmo)
t1 = 0.1 * rng.normal(size=(no, nv))
x = 0.1 * rng.normal(size=(no, no, nv, nv))
t2 = x + x.transpose(1, 0, 3, 2)  # closed-shell t2[i,j,a,b] = t2[j,i,b,a]

ovvv = eri[o, v, v, v]  # (ia|bd) at [i,a,b,d]
ovoo = eri[o, v, o, o]  # (ia|lj) at [i,a,l,j]
ovov = eri[o, v, o, v]  # (ia|jb) at [i,a,j,b]

PERMS3 = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def raw_w(i, j, k):
    """Raw block w0(i,j,k)[a,b,c] (ccsd_t_closed_shell.rs module doc, raw_w_pair)."""
    term1 = np.einsum("abd,cd->abc", ovvv[i], t2[k, j])
    term2 = np.einsum("al,lbc->abc", ovoo[i, :, :, j], t2[:, k])
    return term1 - term2


def w_block(i, j, k):
    """W: w0 summed over the 6 pair permutations (np.transpose == permuted_axes)."""
    occ = (i, j, k)
    out = np.zeros((nv, nv, nv))
    for p in PERMS3:
        r = raw_w(occ[p[0]], occ[p[1]], occ[p[2]])
        inv = [0, 0, 0]
        for t, pt in enumerate(p):
            inv[pt] = t
        out += np.transpose(r, inv)
    return out


def f_triple(i, j, k, drop_cyclic=False):
    w = w_block(i, j, k)
    vv = w.copy()  # V = W + singles
    vv += np.einsum("bc,a->abc", ovov[j, :, k, :], t1[i])
    vv += np.einsum("ac,b->abc", ovov[i, :, k, :], t1[j])
    vv += np.einsum("ab,c->abc", ovov[i, :, j, :], t1[k])
    wt = 4.0 * w
    if not drop_cyclic:
        wt += np.transpose(w, [1, 2, 0]) + np.transpose(w, [2, 0, 1])
    wt -= 2.0 * (
        np.transpose(w, [2, 1, 0])
        + np.transpose(w, [0, 2, 1])
        + np.transpose(w, [1, 0, 2])
    )
    d = (
        eps_o[i]
        + eps_o[j]
        + eps_o[k]
        - eps_v[:, None, None]
        - eps_v[None, :, None]
        - eps_v[None, None, :]
    )
    return float(np.sum(wt * vv / d))


# ---------------------------------------------------------------- claim 2
f = {}
for i, j, k in itertools.product(range(no), repeat=3):
    f[(i, j, k)] = f_triple(i, j, k)
dev2 = 0.0
for i in range(no):
    for j in range(i, no):
        for k in range(j, no):
            vals = [f[tuple((i, j, k)[q] for q in p)] for p in PERMS3]
            dev2 = max(dev2, max(vals) - min(vals))
scale = max(abs(z) for z in f.values())
check(
    "claim 2: f invariant over the 6 orderings",
    dev2 < 1e-13 * scale,
    f"(max spread {dev2:.2e})",
)
f_iii = max(abs(f[(i, i, i)]) for i in range(no))
check(
    "claim 2: f_iii == 0 (three electrons cannot leave one orbital)",
    f_iii < 1e-13 * scale,
    f"(max |f_iii| {f_iii:.2e} against max |f| {scale:.2e})",
)

# ---------------------------------------------------------------- claim 3
unrestricted = sum(f.values())
banded = sum(
    multiplicity(i, j, k) * f[(i, j, k)]
    for i in range(no)
    for j in range(i, no)
    for k in range(j, no)
)
e_cs = unrestricted / 3.0
check(
    "claim 3: banded m-weighted sum == unrestricted sum",
    abs(banded - unrestricted) < 1e-12 * abs(unrestricted),
    f"({banded:.15e} vs {unrestricted:.15e})",
)
repeated = sum(
    multiplicity(i, j, k) * f[(i, j, k)]
    for i in range(no)
    for j in range(i, no)
    for k in range(j, no)
    if len({i, j, k}) < 3
)
print(f"       repeated-index share of the banded sum: {repeated / banded:.3f}")

# ---------------------------------------------------------------- claim 4
no2, nv2 = 2 * no, 2 * nv
nso = no2 + nv2


def spat(p):
    return p // 2 if p < no2 else no + (p - no2) // 2


def spin(p):
    return p % 2 if p < no2 else (p - no2) % 2


sp_idx = np.array([spat(p) for p in range(nso)])
sg = np.array([spin(p) for p in range(nso)])
same = (sg[:, None] == sg[None, :]).astype(float)
g_sp = eri[np.ix_(sp_idx, sp_idx, sp_idx, sp_idx)]  # (p r | q s) by spatial index
# <pq||rs> = (pr|qs) d(p,r) d(q,s) - (ps|qr) d(p,s) d(q,r)
direct = np.einsum("prqs,pr,qs->pqrs", g_sp, same, same)
exch = np.einsum("psqr,ps,qr->pqrs", g_sp, same, same)
asym = direct - exch
O = slice(0, no2)
V = slice(no2, nso)

oi = np.array([spat(p) for p in range(no2)])
va = np.array([spat(p) - no for p in range(no2, nso)])
so_o = sg[:no2]
so_v = sg[no2:]
t2so = np.einsum(
    "ijab,ia,jb->ijab",
    t2[np.ix_(oi, oi, va, va)],
    (so_o[:, None] == so_v[None, :]).astype(float),
    (so_o[:, None] == so_v[None, :]).astype(float),
) - np.einsum(
    "ijba,ib,ja->ijab",
    t2[np.ix_(oi, oi, va, va)],
    (so_o[:, None] == so_v[None, :]).astype(float),
    (so_o[:, None] == so_v[None, :]).astype(float),
)
t1so = t1[np.ix_(oi, va)] * (so_o[:, None] == so_v[None, :])
assert np.allclose(t2so, -t2so.transpose(1, 0, 2, 3))
assert np.allclose(t2so, -t2so.transpose(0, 1, 3, 2))


def p_ijk(x):
    return x - x.transpose(1, 0, 2, 3, 4, 5) - x.transpose(2, 1, 0, 3, 4, 5)


def p_abc(x):
    return x - x.transpose(0, 1, 2, 4, 3, 5) - x.transpose(0, 1, 2, 5, 4, 3)


raw = np.einsum("jkae,bcei->ijkabc", t2so, asym[V, V, V, O]) - np.einsum(
    "imbc,majk->ijkabc", t2so, asym[O, V, O, O]
)
W = p_ijk(p_abc(raw))
Vd = p_ijk(p_abc(np.einsum("ia,bcjk->ijkabc", t1so, asym[V, V, O, O])))
eo_so = eps_o[oi]
ev_so = eps_v[va]
D = (
    eo_so[:, None, None, None, None, None]
    + eo_so[None, :, None, None, None, None]
    + eo_so[None, None, :, None, None, None]
    - ev_so[None, None, None, :, None, None]
    - ev_so[None, None, None, None, :, None]
    - ev_so[None, None, None, None, None, :]
)
e_so = float(np.sum((W + Vd) * W / D) / 36.0)
check(
    "claim 4: closed-shell sum/3 == spin-orbital (T)",
    abs(e_cs - e_so) < 1e-12 * abs(e_so),
    f"({e_cs:.15e} vs {e_so:.15e})",
)
# The spin-orbital code (ccsd_t.rs) bands the occupied triples i < j < k and
# divides by 6: the summand is symmetric under occupied permutations and zero
# at a repeated spin-orbital index (W is antisymmetric), so the band carries
# 1/6 of the unrestricted sum and 1/36 * 6 = 1/6.
SO_DIVISOR = 6.0
term_so = (W + Vd) * W / D
e_so_band = (
    sum(
        term_so[i, j, k].sum()
        for i in range(no2)
        for j in range(i + 1, no2)
        for k in range(j + 1, no2)
    )
    / SO_DIVISOR
)
check(
    "claim 4: spin-orbital i<j<k band / 6 == the 1/36 unrestricted sum",
    abs(e_so_band - e_so) < 1e-12 * abs(e_so),
    f"({e_so_band:.15e} vs {e_so:.15e})",
)

# ---------------------------------------------------------------- claim 5
distinct_x6 = sum(
    6 * f[(i, j, k)]
    for i in range(no)
    for j in range(i + 1, no)
    for k in range(j + 1, no)
)
control("i<j<k band x6 (spin-orbital banding)", distinct_x6 / 3.0, e_so, 1e-3)
control("divisor 6", banded / 6.0, e_so, 1e-3)
control(
    "unit weights",
    sum(f[(i, j, k)] for i in range(no) for j in range(i, no) for k in range(j, no))
    / 3.0,
    e_so,
    1e-3,
)
no_cyc = sum(
    f_triple(i, j, k, drop_cyclic=True)
    for i, j, k in itertools.product(range(no), repeat=3)
)
control("Wt without W(bca)+W(cab)", no_cyc / 3.0, e_so, 1e-3)

# ---------------------------------------------------------------- claim 4b
# The production kernel bands over VIRTUAL triples a<=b<=c (ccsd_t_closed_shell
# triple_energy, pair_job_energy, triple_multiplicity) and applies the Wt
# pattern and the singles to the OCCUPIED axes of W[i,j,k] at fixed (a,b,c).
# Port of that fused pass, on W from w_block, against the spin-orbital (T).
Wf = np.array(
    [[[w_block(i, j, k) for k in range(no)] for j in range(no)] for i in range(no)]
)
Wt_occ = (
    4.0 * Wf
    + np.einsum("kij...->ijk...", Wf)
    + np.einsum("jki...->ijk...", Wf)
    - 2.0
    * (
        np.einsum("kji...->ijk...", Wf)
        + np.einsum("ikj...->ijk...", Wf)
        + np.einsum("jik...->ijk...", Wf)
    )
)
V_occ = (
    Wf
    + np.einsum("jbkc,ia->ijkabc", ovov, t1)
    + np.einsum("iakc,jb->ijkabc", ovov, t1)
    + np.einsum("iajb,kc->ijkabc", ovov, t1)
)
D_occ = (
    eps_o[:, None, None, None, None, None]
    + eps_o[None, :, None, None, None, None]
    + eps_o[None, None, :, None, None, None]
    - eps_v[None, None, None, :, None, None]
    - eps_v[None, None, None, None, :, None]
    - eps_v[None, None, None, None, None, :]
)
g_abc = np.einsum("ijkabc->abc", Wt_occ * V_occ / D_occ)
e_virt_band = (
    sum(
        multiplicity(a, b, c) * g_abc[a, b, c]  # triple_multiplicity(a, b, c)
        for a in range(nv)
        for b in range(a, nv)
        for c in range(b, nv)
    )
    / 3.0
)
check(
    "claim 4b: virtual-banded kernel (triple_energy) == spin-orbital (T)",
    abs(e_virt_band - e_so) < 1e-12 * abs(e_so),
    f"({e_virt_band:.15e} vs {e_so:.15e})",
)
g_aaa = max(abs(g_abc[a, a, a]) for a in range(nv))
check(
    "claim 4b: g(a,a,a) == 0",
    g_aaa < 1e-13 * np.abs(g_abc).max(),
    f"(max |g(a,a,a)| {g_aaa:.2e} against max |g| {np.abs(g_abc).max():.2e})",
)

# ---------------------------------------------------------------- claim 6
no_l, nv_l = 3, 4  # LinLCCD: smaller so the spin-orbital system solves densely
nmo_l = no_l + nv_l
Bl = rng.normal(size=(12, nmo_l, nmo_l))
Bl = 0.08 * (Bl + Bl.transpose(0, 2, 1))
g = np.einsum("Ppq,Prs->pqrs", Bl, Bl)
eo = np.sort(rng.uniform(-2.0, -0.6, no_l))
ev = np.sort(rng.uniform(0.4, 2.0, nv_l))
ol, vl = slice(0, no_l), slice(no_l, nmo_l)


def spinorbital_linlccd(variant, hh_coeff=0.5):
    """linlccd.rs linlccd, solved as one dense linear system."""
    n2o, n2v = 2 * no_l, 2 * nv_l

    def asym_block(p_sp, q_sp, r_sp, s_sp):
        # p_sp etc: (spatial index array, spin array) per axis; <pq||rs>
        (pi, ps), (qi, qs), (ri, rs), (si, ss) = p_sp, q_sp, r_sp, s_sp
        dirr = g[np.ix_(pi, ri, qi, si)].transpose(0, 2, 1, 3) * (
            (ps[:, None, None, None] == rs[None, None, :, None])
            & (qs[None, :, None, None] == ss[None, None, None, :])
        )
        exc = g[np.ix_(pi, si, qi, ri)].transpose(0, 2, 3, 1) * (
            (ps[:, None, None, None] == ss[None, None, None, :])
            & (qs[None, :, None, None] == rs[None, None, :, None])
        )
        return dirr - exc

    occ = (np.repeat(np.arange(no_l), 2), np.tile([0, 1], no_l))
    vir = (no_l + np.repeat(np.arange(nv_l), 2), np.tile([0, 1], nv_l))
    voovv = asym_block(occ, occ, vir, vir)
    oooo = asym_block(occ, occ, occ, occ)
    vvvv = asym_block(vir, vir, vir, vir)
    e_o = eo[occ[0]]
    e_v = ev[vir[0] - no_l]
    d = (
        e_o[:, None, None, None]
        + e_o[None, :, None, None]
        - e_v[None, None, :, None]
        - e_v[None, None, None, :]
    )
    nn = n2o * n2o * n2v * n2v
    A = np.diag(d.reshape(nn))
    if variant in ("hh", "full"):
        A -= hh_coeff * np.einsum(
            "klij,ac,bd->ijabklcd", oooo, np.eye(n2v), np.eye(n2v)
        ).reshape(nn, nn)
    if variant == "full":
        A -= 0.5 * np.einsum(
            "abcd,ik,jl->ijabklcd", vvvv, np.eye(n2o), np.eye(n2o)
        ).reshape(nn, nn)
    t = np.linalg.solve(A, voovv.reshape(nn)).reshape(d.shape)
    return 0.25 * float(np.sum(voovv * t)), t


def spatial_linlccd(variant, hh_exchange_bug=False):
    """linlccd_amplitude.rs linlccd_masked_solve (operator and energy)."""
    iajb = g[ol, vl, ol, vl]
    d = (
        eo[:, None, None, None]
        - ev[None, :, None, None]
        + eo[None, None, :, None]
        - ev[None, None, None, :]
    )
    nn = no_l * nv_l * no_l * nv_l
    A = np.diag(d.reshape(nn))
    if variant in ("hh", "full"):
        if hh_exchange_bug:
            coef = g[ol, ol, ol, ol]  # (ij|kl) at [i,j,k,l]: wrong pairing
            A -= np.einsum(
                "ijkl,ac,bd->iajbkcld", coef, np.eye(nv_l), np.eye(nv_l)
            ).reshape(nn, nn)
        else:
            ikjl = g[ol, ol, ol, ol]  # (ik|jl) at [i,k,j,l]
            A -= np.einsum(
                "ikjl,ac,bd->iajbkcld", ikjl, np.eye(nv_l), np.eye(nv_l)
            ).reshape(nn, nn)
    if variant == "full":
        acbd = g[vl, vl, vl, vl]  # (ac|bd) at [a,c,b,d]
        A -= np.einsum(
            "acbd,ik,jl->iajbkcld", acbd, np.eye(no_l), np.eye(no_l)
        ).reshape(nn, nn)
    T = np.linalg.solve(A, iajb.reshape(nn)).reshape(iajb.shape)
    e = float(np.sum(iajb * (2.0 * T - T.transpose(0, 3, 2, 1))))
    return e, T


SO_LINLCCD = {}  # variant -> (E, t), reused by claim 8
for variant in ("drivers-only", "hh", "full"):
    e_so_l, t_so = SO_LINLCCD[variant] = spinorbital_linlccd(variant)
    e_sp_l, T_sp = spatial_linlccd(variant)
    check(
        f"claim 6: LinLCCD {variant} spin-orbital E == spatial E",
        abs(e_so_l - e_sp_l) < 1e-12 * abs(e_so_l),
        f"({e_so_l:.15e} vs {e_sp_l:.15e})",
    )
    # T_iajb = t[i alpha, j beta, a alpha, b beta] (even = alpha, odd = beta)
    t_ab = t_so[0::2, 1::2, 0::2, 1::2]  # [i,j,a,b]
    dev = np.max(np.abs(t_ab.transpose(0, 2, 1, 3) - T_sp))
    check(
        f"claim 6: LinLCCD {variant} T_iajb == t(i a, j b, a a, b b)",
        dev < 1e-12,
        f"(max dev {dev:.1e})",
    )

# ---------------------------------------------------------------- claim 7
e_ref, _ = spatial_linlccd("hh")
control(
    "spin-orbital hh coefficient 1 (not 1/2)",
    spinorbital_linlccd("hh", hh_coeff=1.0)[0],
    e_ref,
    1e-6,
)
control(
    "spatial hh with (ij|kl) for (ik|jl)",
    spatial_linlccd("hh", hh_exchange_bug=True)[0],
    e_ref,
    1e-6,
)


# ---------------------------------------------------------------- claim 8
def packed_pp(bvv, t, cplus_weight=1.0):
    """ri_ladder.rs pack_tau / fill_packed_w_rows / unpack_ladder at t1 = 0:
    Z_ijab = sum_cd (ac|bd) T_ijcd through the pair-packed split."""
    n_o, n_v = t.shape[0], t.shape[2]
    w = np.einsum("Pac,Pbd->abcd", bvv, bvv)  # W_abcd = (ac|bd)
    v_le = [(c, d) for c in range(n_v) for d in range(c, n_v)]
    v_lt = [(c, d) for c in range(n_v) for d in range(c + 1, n_v)]
    o_le = [(i, j) for i in range(n_o) for j in range(i, n_o)]
    o_lt = [(i, j) for i in range(n_o) for j in range(i + 1, n_o)]
    cp = np.array(
        [
            [
                w[a, b, c, c]
                if c == d
                else w[a, b, c, d] + cplus_weight * w[a, b, d, c]
                for (c, d) in v_le
            ]
            for (a, b) in v_le
        ]
    )
    cm = np.array(
        [[w[a, b, c, d] - w[a, b, d, c] for (c, d) in v_lt] for (a, b) in v_le]
    ).reshape(len(v_le), len(v_lt))
    tp = np.array(
        [
            [
                t[i, j, c, c] if c == d else 0.5 * (t[i, j, c, d] + t[i, j, d, c])
                for (c, d) in v_le
            ]
            for (i, j) in o_le
        ]
    )
    tm = np.array(
        [[0.5 * (t[i, j, c, d] - t[i, j, d, c]) for (c, d) in v_lt] for (i, j) in o_lt]
    ).reshape(len(o_lt), len(v_lt))
    zp, zm = cp @ tp.T, cm @ tm.T
    z = np.zeros_like(t)
    for i, j, a, b in itertools.product(range(n_o), range(n_o), range(n_v), range(n_v)):
        q = o_le.index((min(i, j), max(i, j)))
        p = v_le.index((min(a, b), max(a, b)))
        val = zp[p, q]
        if i != j and a != b:
            s_ij = 1.0 if i < j else -1.0
            s = s_ij if a < b else -s_ij
            val += s * zm[p, o_lt.index((min(i, j), max(i, j)))]
        z[i, j, a, b] = val
    return z


def closed_shell_ri_linlccd(variant, cplus_weight=1.0):
    """linlccd_closed_shell.rs cs_linlccd: integrals from B, Jacobi to the fixed point."""
    bov, boo, bvv = Bl[:, ol, vl], Bl[:, ol, ol], Bl[:, vl, vl]
    v = np.einsum("Pia,Pjb->ijab", bov, bov)
    w_hh = np.einsum("Pik,Pjl->ijkl", boo, boo).reshape(no_l * no_l, no_l * no_l)
    d = (
        eo[:, None, None, None]
        + eo[None, :, None, None]
        - ev[None, None, :, None]
        - ev[None, None, None, :]
    )
    t = v / d
    for _ in range(400):
        r = v.copy()
        if variant in ("hh", "full"):
            r += (w_hh @ t.reshape(no_l * no_l, -1)).reshape(t.shape)
        if variant == "full":
            r += packed_pp(bvv, t, cplus_weight)
        t_new = r / d
        if np.max(np.abs(t_new - t)) < 1e-15:
            t = t_new
            break
        t = t_new
    e = float(np.sum(v * (2.0 * t - t.transpose(0, 1, 3, 2))))
    return e, t


for variant in ("drivers-only", "hh", "full"):
    e_so_l, t_so = SO_LINLCCD[variant]
    e_cs, t_cs = closed_shell_ri_linlccd(variant)
    check(
        f"claim 8: closed-shell RI LinLCCD {variant} E == spin-orbital E",
        abs(e_cs - e_so_l) < 1e-12 * abs(e_so_l),
        f"({e_cs:.15e} vs {e_so_l:.15e})",
    )
    dev = np.max(np.abs(t_cs - t_so[0::2, 1::2, 0::2, 1::2]))
    check(
        f"claim 8: closed-shell RI LinLCCD {variant} T_ijab == t(i a, j b, a a, b b)",
        dev < 1e-12,
        f"(max dev {dev:.1e})",
    )

t_rand = rng.normal(size=(no_l, no_l, nv_l, nv_l))
t_rand = t_rand + t_rand.transpose(1, 0, 3, 2)  # the pair symmetry T_ijab = T_jiba
z_ref = np.einsum("acbd,ijcd->ijab", g[vl, vl, vl, vl], t_rand)
dev = np.max(np.abs(packed_pp(Bl[:, vl, vl], t_rand) - z_ref))
check(
    "claim 8: packed pp ladder == sum_cd (ac|bd) T_ijcd",
    dev < 1e-13,
    f"(max dev {dev:.1e})",
)
control(
    "packed C+ with weight 1 on c<d",
    closed_shell_ri_linlccd("full", cplus_weight=0.0)[0],
    SO_LINLCCD["full"][0],
    1e-6,
)


# ---------------------------------------------------------------- claim 9
def direct_linlccd(variant, rows, spec="Pik,Pjl->ijkl"):
    """linlccd_hh_direct.rs solve: one eigendecomposition, panels of `rows` a."""
    bov, boo = Bl[:, ol, vl], Bl[:, ol, ol]
    pairs = (eo[:, None] + eo[None, :]).ravel()
    m = np.diag(pairs)
    if variant == "hh":
        m = m - np.einsum(spec, boo, boo).reshape(m.shape)
    lam, u = np.linalg.eigh(m)
    e, t = 0.0, np.zeros((no_l, no_l, nv_l, nv_l))
    for a0 in range(0, nv_l, rows):
        a = slice(a0, a0 + rows)
        v = np.einsum("Pia,Pjb->ijab", bov[:, :, a], bov)
        y = (u.T @ v.reshape(no_l**2, -1)).reshape(v.shape)
        gap = ev[a][:, None] + ev[None, :]
        y = y / (lam.reshape(no_l, no_l)[:, :, None, None] - gap)
        x = (u @ y.reshape(no_l**2, -1)).reshape(v.shape)
        e += float(np.sum(v * (2.0 * x - x.transpose(1, 0, 2, 3))))
        t[:, :, a] = x
    return e, t


for variant in ("drivers-only", "hh"):
    e_so_l, t_so = SO_LINLCCD[variant]
    for rows in (nv_l, 2, 1):
        e_d, t_d = direct_linlccd(variant, rows)
        dev = np.max(np.abs(t_d - t_so[0::2, 1::2, 0::2, 1::2]))
        check(
            f"claim 9: direct LinLCCD {variant}, {rows} a per panel == spin-orbital",
            abs(e_d - e_so_l) < 1e-12 * abs(e_so_l) and dev < 1e-12,
            f"({e_d:.15e} vs {e_so_l:.15e}, max dev {dev:.1e})",
        )
control(
    "direct solution with (ij|kl) for (ik|jl)",
    direct_linlccd("hh", nv_l, "Pij,Pkl->ijkl")[0],
    SO_LINLCCD["hh"][0],
    1e-6,
)


# --------------------------------------------------------------- claim 10
def pair_basis_linlccd(mirror=lambda t: t.T):
    """dlpno_linlccd.rs at t_cut_pno = 0: unordered pairs, one basis per pair."""
    bov, boo = Bl[:, ol, vl], Bl[:, ol, ol]
    w = np.einsum("Pik,Pjl->ikjl", boo, boo)
    pairs = [(i, j) for i in range(no_l) for j in range(i, no_l)]
    q, eps = [], []
    for _ in pairs:
        q0, _ = np.linalg.qr(rng.normal(size=(nv_l, nv_l)))
        e_pno, u = np.linalg.eigh(q0.T @ np.diag(ev) @ q0)
        q.append(q0 @ u)
        eps.append(e_pno)
    v = [
        x.T @ np.einsum("Pa,Pb->ab", bov[:, i], bov[:, j]) @ x
        for x, (i, j) in zip(q, pairs)
    ]
    d = [
        eo[i] + eo[j] - x[:, None] - x[None, :] for x, (i, j) in zip(eps, pairs)
    ]
    t = [x / y for x, y in zip(v, d)]
    for _ in range(400):
        new = []
        for p, (i, j) in enumerate(pairs):
            r = v[p].copy()
            for k_l, (k, l) in enumerate(pairs):
                s_pq = q[p].T @ q[k_l]
                x = w[i, k, j, l] * t[k_l]
                if k != l:
                    x = x + w[i, l, j, k] * mirror(t[k_l])
                r += s_pq @ x @ s_pq.T
            new.append(r / d[p])
        step = max(np.max(np.abs(a - b)) for a, b in zip(new, t))
        t = new
        if step < 1e-15:
            break
    e, dense = 0.0, np.zeros((no_l, no_l, nv_l, nv_l))
    for p, (i, j) in enumerate(pairs):
        weight = 1.0 if i == j else 2.0
        e += weight * float(np.sum(v[p] * (2.0 * t[p] - t[p].T)))
        dense[i, j] = q[p] @ t[p] @ q[p].T
        dense[j, i] = dense[i, j].T
    return e, dense


e_so_l, t_so = SO_LINLCCD["hh"]
e_p, t_p = pair_basis_linlccd()
dev = np.max(np.abs(t_p - t_so[0::2, 1::2, 0::2, 1::2]))
check(
    "claim 10: pair-basis LinLCCD hh == spin-orbital",
    abs(e_p - e_so_l) < 1e-12 * abs(e_so_l) and dev < 1e-12,
    f"({e_p:.15e} vs {e_so_l:.15e}, max dev {dev:.1e})",
)
control(
    "pair-basis ladder without the transpose of the (l, k) orientation",
    pair_basis_linlccd(mirror=lambda t: t)[0],
    e_so_l,
    1e-6,
)


# --------------------------------------------------------------- claim 11
def open_shell_system():
    """RI factors and energies per spin: 3 alpha and 2 beta electrons in 6
    orbitals, different orbitals for the two spins."""
    b = 0.12 * rng.normal(size=(2, 11, 6, 6))
    b = b + b.transpose(0, 1, 3, 2)
    e = np.array(
        [[-2.0, -1.2, -0.7, 0.4, 0.9, 1.6], [-1.9, -0.9, 0.2, 0.6, 1.1, 1.8]]
    )
    return b, e, (3, 2)


def spin_orbital_hh(b, e, nocc):
    """D t = <ij||ab> + 1/2 sum_kl <ij||kl> t_klab over all spin orbitals:
    `E` and `t`, with the (spin, orbital) lists of its indices."""
    occ = [(s, i) for s in (0, 1) for i in range(nocc[s])]
    vir = [(s, a) for s in (0, 1) for a in range(nocc[s], e.shape[1])]

    def chemist(p, q, r, s):
        same = p[0] == q[0] and r[0] == s[0]
        return b[p[0], :, p[1], q[1]] @ b[r[0], :, r[1], s[1]] if same else 0.0

    def antisym(left, right):
        n, m = len(left), len(right)
        out = np.zeros((n, n, m, m))
        for (i, p), (j, q) in itertools.product(enumerate(left), repeat=2):
            for (k, r), (l, s) in itertools.product(enumerate(right), repeat=2):
                out[i, j, k, l] = chemist(p, r, q, s) - chemist(p, s, q, r)
        return out

    v, w = antisym(occ, vir), antisym(occ, occ)
    eo_s = np.array([e[x] for x in occ])
    ev_s = np.array([e[x] for x in vir])
    n2 = len(occ) ** 2
    m = np.diag((eo_s[:, None] + eo_s).ravel()) - 0.5 * w.reshape(n2, n2)
    t = np.empty_like(v)
    for a, c in itertools.product(range(len(vir)), repeat=2):
        shift = (ev_s[a] + ev_s[c]) * np.eye(n2)
        t[:, :, a, c] = np.linalg.solve(m - shift, v[:, :, a, c].ravel()).reshape(
            len(occ), len(occ)
        )
    return 0.25 * float(np.sum(v * t)), t, occ, vir


def direct_spin_block(b, e, nocc, spins, rows, exchange=1.0):
    """linlccd_hh_direct.rs solve_spin_block: `E` and `{(i, j, a, b): t}`."""
    (s, r), same = spins, spins[0] == spins[1]
    (oi, oj), n = (nocc[s], nocc[r]), e.shape[1]
    ij = [(i, j) for i in range(oi) for j in range(i + 1 if same else 0, oj)]
    w = np.einsum("Pik,Pjl->ijkl", b[s][:, :oi, :oi], b[r][:, :oj, :oj])
    if same:
        w = w - exchange * w.transpose(0, 1, 3, 2)
    m = np.array([[-w[i, j, k, l] for k, l in ij] for i, j in ij])
    lam, u = np.linalg.eigh(m + np.diag([e[s][i] + e[r][j] for i, j in ij]))
    energy, t = 0.0, {}
    for a0 in range(oi, n, rows):
        panel = range(a0, min(a0 + rows, n))
        g = np.einsum("Pia,Pjb->iajb", b[s][:, :oi, panel], b[r][:, :oj, :])
        ab = [(a, c) for a in panel for c in range(a + 1 if same else oj, n)]
        if not ab:
            continue
        v = np.array([[g[i, a - a0, j, c] for a, c in ab] for i, j in ij])
        if same:
            v = v - np.array([[g[j, a - a0, i, c] for a, c in ab] for i, j in ij])
        gap = np.array([e[s][a] + e[r][c] for a, c in ab])
        x = u @ ((u.T @ v) / (lam[:, None] - gap))
        energy += float(np.sum(v * x))
        t.update({p + q: x[k, c] for k, p in enumerate(ij) for c, q in enumerate(ab)})
    return energy, t


SYSTEM = open_shell_system()
e_ref, t_ref, OCC, VIR = spin_orbital_hh(*SYSTEM)
BLOCKS = ((0, 0), (1, 1), (0, 1))
for rows in (6, 2, 1):
    e_blocks, dev = 0.0, 0.0
    for spins in BLOCKS:
        e_x, t_x = direct_spin_block(*SYSTEM, spins, rows)
        e_blocks += e_x
        for (i, j, a, c), x in t_x.items():
            want = t_ref[
                OCC.index((spins[0], i)),
                OCC.index((spins[1], j)),
                VIR.index((spins[0], a)),
                VIR.index((spins[1], c)),
            ]
            dev = max(dev, abs(x - want))
    check(
        f"claim 11: open-shell direct hh, {rows} a per panel == spin-orbital",
        abs(e_blocks - e_ref) < 1e-12 * abs(e_ref) and dev < 1e-12,
        f"({e_blocks:.15e} vs {e_ref:.15e}, max dev {dev:.1e})",
    )
control(
    "same-spin hh matrix without its exchange",
    sum(direct_spin_block(*SYSTEM, spins, 6, exchange=0.0)[0] for spins in BLOCKS),
    e_ref,
    1e-6,
)

if FAILS:
    print(f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1)
print("\nall claims verified")
