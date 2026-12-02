#!/usr/bin/env python3
"""Identities of the frozen-natural-orbital (FNO) truncation with a DeltaMP2 correction.

Theory and notation: book/src/16-coupled-cluster/08-fno.md. Code: ferric-cc
crates/ferric-cc/src/fno.rs (`fno_reference`, `pair_energy`). Every claim
asserts; the script exits nonzero on any mismatch.

Inputs are random RI factors B^P_ia and orbital energies, not a converged SCF:
each claim is an algebraic identity that holds for any such input.

Claims
  1  (sympy) closed-shell MP2 for one occupied orbital and two virtuals:
     the spin-orbital sum 1/4 sum |<IJ||AB>|^2 / D equals the spatial
     sum K_ab (2 K_ab - K_ba) / D that `pair_energy` evaluates.
  2  Random B, several occupied and virtual orbitals: the spatial energy equals
     the dense spin-orbital MP2 energy, and the spatial virtual density
     P_ab = 2 sum_{ij,c} (2 t_ac - t_ca) t_bc (fno.rs, pass 1) equals the
     alpha-alpha plus beta-beta block of the spin-orbital density
     gamma_AB = 1/2 sum t_IJ^AC t_IJ^BC. Its trace is twice the first-order norm.
  3  Exact limit: keeping every natural orbital and semicanonicalizing in the
     kept space (fno.rs, `eigh_dc(&f_kept)`) leaves the MP2 energy unchanged,
     so DeltaMP2 = 0 to round-off.
  4  Truncation: the MP2 energy in the kept, semicanonical natural-orbital
     space (fno.rs, pass 2) equals the dense spin-orbital MP2 energy built
     from the rotated factors B U W; it is the minimum of the Hylleraas
     functional over amplitudes confined to that space, so
     E_kept >= E_full and DeltaMP2 = E_full - E_kept <= 0.
  5  The retained-occupation rule keeps the fewest orbitals reaching the
     requested fraction, and the occupation rule keeps exactly those at or
     above the threshold; the dropped occupations sum to tr P - tr(U^T P U).
  6  Negative controls: a density without the exchange term, an omitted
     semicanonicalization, and an energy without the exchange term must each
     break the claim they guard.

Independent routes: the spin-orbital sums (claims 1, 2, 4), the Hylleraas
functional with random amplitude perturbations (claim 4), and brute-force
counting (claim 5).

Scope: closed shell, RI integrals, canonical Hartree-Fock reference. The
coupled-cluster energy in the truncated space is not checked here; its exact
limit is the Rust anchor in crates/ferric-cc/src/fno.rs (tests).

Mutations (each turns the script red):
  - EXCHANGE = 0.0 for the density exchange term (marker "FAIL [claim 2")
  - SEMICANONICAL = False (marker "FAIL [claim 3")
  - ENERGY_EXCHANGE = 0.0 (marker "FAIL [claim 2")

Run: python3 scripts/fno_mp2_sympy.py
"""

import sys

import numpy as np
import sympy as sp

FAILS = []

EXCHANGE = 1.0  # density: X = 2 t - EXCHANGE t^T
ENERGY_EXCHANGE = 1.0  # energy: K (2 K - ENERGY_EXCHANGE K^T) / D
SEMICANONICAL = True  # rotate the kept space to diagonalize the Fock matrix


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} [{name}] {detail}")
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- claim 1
k11, k12, k22 = sp.symbols("k11 k12 k22", real=True)
d11, d12, d22 = sp.symbols("d11 d12 d22", negative=True)
Ksym = sp.Matrix([[k11, k12], [k12, k22]])  # (ia|ib), one occupied orbital
Dsym = sp.Matrix([[d11, d12], [d12, d22]])
e_spatial = sum(
    Ksym[a, b] * (2 * Ksym[a, b] - Ksym[b, a]) / Dsym[a, b]
    for a in range(2)
    for b in range(2)
)
# spin orbitals: I = (i, sigma); virtual A = (a, sigma). (IA|JB) = delta_{sI sA} delta_{sJ sB} K_ab
e_spin = sp.Integer(0)
for sI in range(2):
    for sJ in range(2):
        for a in range(2):
            for b in range(2):
                for sA in range(2):
                    for sB in range(2):
                        direct = Ksym[a, b] if (sI == sA and sJ == sB) else 0
                        exch = Ksym[b, a] if (sI == sB and sJ == sA) else 0
                        e_spin += sp.Rational(1, 4) * (direct - exch) ** 2 / Dsym[a, b]
check(
    "claim 1 (sympy)",
    sp.simplify(sp.expand(e_spin - e_spatial)) == 0,
    "spin-orbital sum == K(2K - K^T)/D",
)

# ---------------------------------------------------------------- inputs
rng = np.random.default_rng(7)
no, nv, naux = 3, 6, 11
B = 0.3 * rng.normal(size=(no, naux, nv))  # B[i,P,a]
eo = np.sort(rng.uniform(-1.6, -0.4, no))
ev = np.sort(rng.uniform(0.3, 1.8, nv))


def pair_k(Bm, i, j):
    return Bm[i].T @ Bm[j]


def spatial_energy(Bm, eo_, ev_):
    e = 0.0
    for i in range(no):
        for j in range(no):
            k = pair_k(Bm, i, j)
            d = eo_[i] + eo_[j] - ev_[:, None] - ev_[None, :]
            e += np.sum(k * (2.0 * k - ENERGY_EXCHANGE * k.T) / d)
    return e


def spinorbital_energy_and_density(Bm, eo_, ev_):
    """Dense spin-orbital MP2: <IJ||AB>, t = <IJ||AB>/D, E = 1/4 sum <IJ||AB> t."""
    n_o, n_v = Bm.shape[0], Bm.shape[2]
    so, sv = 2 * n_o, 2 * n_v
    g = np.zeros((so, so, sv, sv))  # <IJ||AB>
    d = np.zeros((so, so, sv, sv))
    for I in range(so):
        for J in range(so):
            i, si, j, sj = I // 2, I % 2, J // 2, J % 2
            k = pair_k(Bm, i, j)
            for A in range(sv):
                for Bb in range(sv):
                    a, sa, b, sb = A // 2, A % 2, Bb // 2, Bb % 2
                    direct = k[a, b] if (si == sa and sj == sb) else 0.0
                    exch = k[b, a] if (si == sb and sj == sa) else 0.0
                    g[I, J, A, Bb] = direct - exch
                    d[I, J, A, Bb] = eo_[i] + eo_[j] - ev_[a] - ev_[b]
    t = g / d
    e = 0.25 * np.sum(g * t)
    gam = 0.5 * np.einsum("ijac,ijbc->ab", t, t)
    p_spin_summed = gam[0::2, 0::2] + gam[1::2, 1::2]
    return e, p_spin_summed


def spatial_density(Bm, eo_, ev_):
    p = np.zeros((nv, nv))
    for i in range(Bm.shape[0]):
        for j in range(Bm.shape[0]):
            k = pair_k(Bm, i, j)
            t = k / (eo_[i] + eo_[j] - ev_[:, None] - ev_[None, :])
            x = 2.0 * t - EXCHANGE * t.T
            p += x @ t.T
    return 2.0 * p


# ---------------------------------------------------------------- claim 2
e_sp = spatial_energy(B, eo, ev)
e_so, p_so = spinorbital_energy_and_density(B, eo, ev)
check(
    "claim 2 energy",
    abs(e_sp - e_so) < 1e-12,
    f"spatial {e_sp:.12f} vs spin-orbital {e_so:.12f}",
)
P = spatial_density(B, eo, ev)
P = 0.5 * (P + P.T)
check(
    "claim 2 density",
    np.max(np.abs(P - p_so)) < 1e-12,
    f"max dev {np.max(np.abs(P - p_so)):.1e}",
)
norm1 = 0.0
for i in range(no):
    for j in range(no):
        k = pair_k(B, i, j)
        t = k / (eo[i] + eo[j] - ev[:, None] - ev[None, :])
        norm1 += np.sum(t * (2.0 * t - t.T))
check(
    "claim 2 trace",
    abs(np.trace(P) - 2.0 * norm1) < 1e-12,
    f"tr P = {np.trace(P):.10f}, 2 <psi1|psi1> = {2.0 * norm1:.10f}",
)

# ---------------------------------------------------------------- natural orbitals
occ, nos = np.linalg.eigh(P)  # ascending
check("claim 2 PSD", occ.min() > -1e-12, f"min occupation {occ.min():.2e}")


def semicanonical(u):
    """Rotate the kept natural orbitals so the Fock matrix (diag(ev)) is diagonal."""
    if not SEMICANONICAL:
        return u, np.einsum("ap,a,aq->pq", u, ev, u).diagonal().copy()
    f = u.T @ np.diag(ev) @ u
    f = 0.5 * (f + f.T)
    eps, w = np.linalg.eigh(f)
    return u @ w, eps


def kept_energy(u):
    uw, eps = semicanonical(u)
    e = 0.0
    for i in range(no):
        for j in range(no):
            k = uw.T @ pair_k(B, i, j) @ uw
            d = eo[i] + eo[j] - eps[:, None] - eps[None, :]
            e += np.sum(k * (2.0 * k - ENERGY_EXCHANGE * k.T) / d)
    return e, uw, eps


# ---------------------------------------------------------------- claim 3
e_all, _, _ = kept_energy(nos)
check(
    "claim 3 exact limit",
    abs(e_all - e_sp) < 1e-11,
    f"DeltaMP2 = {e_sp - e_all:.2e}",
)


# ---------------------------------------------------------------- claim 4
def hylleraas(t_all, k_all, d_all):
    """J(t) = 2 sum K (2t - t^T) - sum (2t - t^T) D t, over all pairs."""
    j = 0.0
    for i in range(no):
        for jj in range(no):
            t, k, d = t_all[i][jj], k_all[i][jj], d_all[i][jj]
            tt = 2.0 * t - t.T
            j += 2.0 * np.sum(k * tt) - np.sum(tt * d * t)
    return j


for n_keep in (2, 4, 5):
    u = nos[:, nv - n_keep :]
    e_kept, uw, eps = kept_energy(u)
    # independent route 1: dense spin-orbital MP2 from the rotated factors B U W
    b_rot = np.einsum("ipa,ab->ipb", B, uw)
    e_so_kept, _ = spinorbital_energy_and_density(b_rot, eo, eps)
    check(
        f"claim 4 spin-orbital route n={n_keep}",
        abs(e_kept - e_so_kept) < 1e-12,
        f"{e_kept:.12f} vs {e_so_kept:.12f}",
    )
    # independent route 2: Hylleraas minimum inside the kept space
    k_all = [[uw.T @ pair_k(B, i, j) @ uw for j in range(no)] for i in range(no)]
    d_all = [
        [eo[i] + eo[j] - eps[:, None] - eps[None, :] for j in range(no)]
        for i in range(no)
    ]
    t_star = [[k_all[i][j] / d_all[i][j] for j in range(no)] for i in range(no)]
    j_star = hylleraas(t_star, k_all, d_all)
    check(
        f"claim 4 J(t*) = E n={n_keep}",
        abs(j_star - e_kept) < 1e-12,
        f"J = {j_star:.12f}",
    )
    worst = np.inf
    for _ in range(25):
        pert = [
            [
                t_star[i][j] + 0.05 * rng.normal(size=t_star[i][j].shape)
                for j in range(no)
            ]
            for i in range(no)
        ]
        worst = min(worst, hylleraas(pert, k_all, d_all) - j_star)
    check(
        f"claim 4 minimum n={n_keep}",
        worst > 0.0,
        f"smallest J(t*+delta) - J(t*) = {worst:.2e}",
    )
    check(
        f"claim 4 sign n={n_keep}",
        e_sp - e_kept <= 1e-12,
        f"DeltaMP2 = {e_sp - e_kept:.6e}",
    )

# ---------------------------------------------------------------- claim 5
total = occ.sum()
for frac in (0.5, 0.9, 0.99, 0.999999):
    desc = occ[::-1]
    kept = next(n for n in range(1, nv + 1) if desc[:n].sum() >= frac * total)
    ok = desc[:kept].sum() >= frac * total and (
        kept == 1 or desc[: kept - 1].sum() < frac * total
    )
    check(f"claim 5 retained {frac}", ok, f"kept {kept} of {nv}")
thr = 0.5 * (occ[2] + occ[3])
n_drop = int(np.sum(occ < thr))
u = nos[:, n_drop:]
dropped = occ[:n_drop].sum()
check(
    "claim 5 dropped occupations",
    abs(dropped - (np.trace(P) - np.trace(u.T @ P @ u))) < 1e-12,
    f"{dropped:.8f}",
)

# ---------------------------------------------------------------- claim 6
# Negative controls: the guarded claims are the ones above (the mutations in
# the header switch EXCHANGE, SEMICANONICAL and ENERGY_EXCHANGE); here the
# wrong variants are evaluated directly and must differ.
wrong_p = np.zeros((nv, nv))
for i in range(no):
    for j in range(no):
        k = pair_k(B, i, j)
        t = k / (eo[i] + eo[j] - ev[:, None] - ev[None, :])
        wrong_p += (2.0 * t) @ t.T
wrong_p *= 2.0
check(
    "claim 6 control: density without exchange differs",
    np.max(np.abs(0.5 * (wrong_p + wrong_p.T) - p_so)) > 1e-3,
)
u_raw = nos
f_raw = np.diag(np.einsum("ap,a,aq->pq", u_raw, ev, u_raw).diagonal())
e_raw = 0.0
for i in range(no):
    for j in range(no):
        k = u_raw.T @ pair_k(B, i, j) @ u_raw
        d = eo[i] + eo[j] - f_raw.diagonal()[:, None] - f_raw.diagonal()[None, :]
        e_raw += np.sum(k * (2.0 * k - k.T) / d)
check(
    "claim 6 control: raw natural orbitals with diagonal-only Fock differ",
    abs(e_raw - e_sp) > 1e-4,
    f"deviation {abs(e_raw - e_sp):.2e}",
)

if FAILS:
    print(f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1)
print("\nall claims verified")
