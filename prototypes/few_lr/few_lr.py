"""Fewer exact long-range (erf) exchange builds in the wB97X route of grid_scf/rsh_route.py.

The Fock matrix is rsh_route's (closed shell, ferric conventions, K >= 0, minus sign in F):

    F = T + V_ne^SR + J^SR + M_grid - 1/2 (c_sr K^SR + c_lr K^LR) + V_xc

SR J + SR K come from one fused erfc pass (`jk(D, "erfc", w, screening="csb")`), LR J + V_ne^LR
from the grid, V_xc from `XcFunctional.eval`. Each exchange part has its own schedule:

  LR K   exact   `link_k(D, "erf", w, screening="csb")` every Fock build (the reference)
         ace     exact LR K at D_n compressed to the occupied space (K_ACE = W M^-1 W^T,
                 W = K C_n, M = C_n^T W), frozen until the inner loop has made k Fock
                 builds or passes the gate, then rebuilt exactly
         anch    anchored dual level K(D) = K_ex(D_r) + K_c(D) - K_c(D_r), K_c a cheap fitted
                 erf exchange (omega-derived aux basis); "L" schedule: K_c alone until
                 rms(dD) < L, one exact build there as the anchor, then anchored to the end
  SR K   exact   from the fused pass every Fock build
         ace     as for LR; while SR K is frozen the fused pass is NOT run, so SR J comes from
                 an anchored split-RI-J: J^SR(D) = J^SR(D_s) + J_RI(D) - J_RI(D_s)
                 - (M(D) - M(D_s)), exact at D = D_s (J_RI is Coulomb, M is the grid LR part)

Verification (as in ../few_builds and ../ace): when the loop passes run_dft's gate (rms dD < g,
max < 10 g, |dE| < 1e-3) on a Fock matrix with ANY approximated part, one exact Fock build is
made at that density (one SR and one LR exact build, both counted), aufbau(F_exact) is
compared with D under the same gate, and on a pass E_exact(D) is reported. On a fail every
anchor/ACE operator is rebuilt from that exact build and the SCF continues. DIIS (commutator,
8 vectors) is reset whenever an operator changes (`--no-reset` keeps it).

usage: few_lr.py MOL --lr exact|ace|anch [--sr exact|ace] [--k-lr 3] [--k-sr 3] [--L 1e-4]
                 [--cheap dfk:0|dfk:-1|dfk:1|dfmo:-1] [--gate 1e-6] [--out results.jsonl]
MOL: alkane_8, dimer:alkane_8:50, water_32 (lr_local_k/.cache), ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import ferric

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grid_scf"))
sys.path.insert(0, str(HERE.parent / "pari_lr"))
sys.path.insert(0, str(HERE.parent / "lr_grid"))
from rsh_route import Route, guess_density, rss_gb  # noqa: E402
from grid_scf import load  # noqa: E402

JKFIT = "def2-universal-jkfit"
WATER = HERE.parent / "lr_local_k" / ".cache"
CACHE = HERE / ".cache"


def omega_aux(zs, extra):
    """lr_grid's omega basis (extra=0), pari_lr's "omega+1" (extra=1), smaller (extra<0)."""
    from pari_acc import omega_basis
    return omega_basis(zs, extra=extra, extra_h=max(extra, -1))


def load_system(name, bs):
    if name.startswith("water_"):
        mol = ferric.Molecule.from_xyz(str(WATER / f"{name}.xyz"))
        return mol, np.load(WATER / f"Dwater_{name.split('_')[1]}_proj.npy")
    mol = load(name)
    if name.startswith("dimer:"):
        _, base, sep = name.split(":")
        D1 = guess_density(base, load(base), bs)
        n = D1.shape[0]
        D = np.zeros((2 * n, 2 * n)); D[:n, :n] = D1; D[n:, n:] = D1
        return mol, D
    return mol, guess_density(name, mol, bs)


class Engine(Route):
    """rsh_route.Route with counted, separately scheduled pieces."""

    def __init__(s, mol, bs, cheap=None, need_rij=False, budget=6.0):
        super().__init__(mol, bs, h=1.0, lrk="link")
        s.n = dict(sr_exact=0, lr_exact=0, lr_cheap=0, rij=0, fock=0)
        s.t = dict(sr_exact=0.0, lr_exact=0.0, lr_cheap=0.0, rij=0.0, grid=0.0, xc=0.0,
                   diag=0.0, cheap_setup=0.0)
        s.rij = s.ints.split_ri_j(ferric.BasisSet.bundled(JKFIT)) if need_rij else None
        s.cheap_kind = cheap
        s.dfk = None
        if cheap and cheap.startswith("cosx:"):
            # seminumerical erf exchange on a crude grid: cosx:RADIAL:ANGULAR[:PRUNE]
            parts = cheap.split(":")[1:]
            # a trailing "d" = DIRECT anchored form: K_c(D - D_r) built from the difference
            # density scaled to max|.| = 1 (COSX screens on |D|, so K_c(D) - K_c(D_r) carries
            # screening noise at the level of the full density)
            s.cheap_direct = parts[-1] == "d"
            parts = [x for x in parts if x != "d"]
            s.cosx_grid = (int(parts[0]), int(parts[1])) + ((parts[2],) if len(parts) > 2 else ())
            s.naux_cheap = None
            s.cheap_mode = "cosx"
        elif cheap and cheap.startswith("mask:"):
            # LinK erf of the density truncated to atom pairs closer than R bohr, at a
            # fixed threshold: linear in D (the mask is fixed), cost set by R, not D's reach
            _, R, th = cheap.split(":")
            s.mask_thresh = float(th)
            xyz = np.array(mol.coords_bohr()); at = np.asarray(s.ints.ao_atoms())
            dist = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1))
            s.mask = (dist[np.ix_(at, at)] < float(R)).astype(float)
            s.naux_cheap = None
            s.cheap_mode = "mask"
        elif cheap:
            kind, extra = cheap.split(":")
            s.aux = omega_aux(mol.atomic_numbers(), int(extra))
            s.naux_cheap = s.aux.n_functions(mol)
            if kind == "dfk":
                t0 = time.perf_counter()
                s.dfk = s.ints.df_jk(s.aux, operator="erf", omega=s.w, memory_budget_gb=budget)
                s.dfk.k_occ(np.zeros((s.nao, 1)))
                s.t["cheap_setup"] = time.perf_counter() - t0
            s.cheap_mode = kind

    # --- counted builders -------------------------------------------------------------
    def sr_exact(s, D):
        t0 = time.perf_counter()
        J, K = (np.asarray(x) for x in s.ints.jk(D, operator="erfc", omega=s.w, screening="csb"))
        s.t["sr_exact"] += time.perf_counter() - t0; s.n["sr_exact"] += 1
        return J, K

    def lr_exact(s, D):
        t0 = time.perf_counter()
        K = np.asarray(s.ints.link_k(D, operator="erf", omega=s.w, screening="csb")[0])
        s.t["lr_exact"] += time.perf_counter() - t0; s.n["lr_exact"] += 1
        return K

    def lr_cheap_delta(s, dD):
        """COSX erf K of a (signed) difference density, built at unit scale."""
        t0 = time.perf_counter()
        sc = float(np.abs(dD).max()) or 1.0
        K = sc * np.asarray(s.ints.cosx_k(np.ascontiguousarray(dD / sc), grid=s.cosx_grid,
                                          operator="erf", omega=s.w))
        K = 0.5 * (K + K.T)
        s.t["lr_cheap"] += time.perf_counter() - t0; s.n["lr_cheap"] += 1
        return K

    def lr_cheap(s, C):
        """Fitted erf K of D = 2 C C^T (C: nao x nocc)."""
        t0 = time.perf_counter()
        if s.cheap_mode == "dfk":
            K = 2.0 * np.asarray(s.dfk.k_occ(np.ascontiguousarray(C)))
        elif s.cheap_mode == "cosx":
            K = np.asarray(s.ints.cosx_k(np.ascontiguousarray(2.0 * (C @ C.T)), grid=s.cosx_grid,
                                         operator="erf", omega=s.w))
            K = 0.5 * (K + K.T)
        elif s.cheap_mode == "mask":
            Dm = np.ascontiguousarray(2.0 * (C @ C.T) * s.mask)
            K = np.asarray(s.ints.link_k(Dm, operator="erf", omega=s.w,
                                         thresh=s.mask_thresh, screening="csb")[0])
        else:  # dfmo: stream B^P_{i nu} by occupied batches, K = 2 sum B^T B
            K = np.zeros((s.nao, s.nao))
            it = s.ints.df_mo_batches(s.aux, np.ascontiguousarray(C), np.eye(s.nao),
                                      operator="erf", omega=s.w, max_gb=2.5)
            for _, _, B in it:
                B = np.asarray(B).reshape(-1, s.nao)
                K += B.T @ B
            K *= 2.0
        s.t["lr_cheap"] += time.perf_counter() - t0; s.n["lr_cheap"] += 1
        return K

    def j_ri(s, D):
        t0 = time.perf_counter()
        J = np.asarray(s.rij.j(D))
        s.t["rij"] += time.perf_counter() - t0; s.n["rij"] += 1
        return J

    def grid(s, D):
        t0 = time.perf_counter()
        M, Eg = s.glr.build(np.ascontiguousarray(0.5 * (D + D.T)))
        s.t["grid"] += time.perf_counter() - t0
        return np.asarray(M), float(Eg)

    def vxc(s, D):
        t0 = time.perf_counter()
        E, V = s.xc.eval(D)
        s.t["xc"] += time.perf_counter() - t0
        return float(E), np.asarray(V)

    def assemble(s, D, Jsr, M, Eg, Ksr, Klr, Exc, Vxc):
        Kx = s.c_sr * Ksr + s.c_lr * Klr
        F = s.T + s.Vne_sr + Jsr + M - 0.5 * Kx + Vxc
        E = (float(np.vdot(D, s.T + s.Vne_sr + 0.5 * Jsr - 0.25 * Kx)) + Exc + s.Enn_sr + Eg)
        s.n["fock"] += 1
        return F, E

    def aufbau(s, F):
        t0 = time.perf_counter()
        e, C = np.linalg.eigh(s.X.T @ F @ s.X)
        C = s.X @ C[:, :s.nocc]
        s.t["diag"] += time.perf_counter() - t0
        return C, 2 * C @ C.T

    def occ_of(s, D):
        """Natural orbitals of a (projected, idempotent) guess: C with C^T S C = 1."""
        w, V = sl.eigh(s.S @ D @ s.S, s.S)
        return np.ascontiguousarray(V[:, ::-1][:, :s.nocc])


def ace(K, C):
    W = K @ C
    L = np.linalg.cholesky(C.T @ W)
    xi = sl.solve_triangular(L, W.T, lower=True).T
    return xi @ xi.T


class Diis:
    def __init__(s, n=8):
        s.n = n; s.reset()

    def reset(s):
        s.F, s.e = [], []

    def __call__(s, F, err):
        s.F.append(F); s.e.append(err); s.F, s.e = s.F[-s.n:], s.e[-s.n:]
        n = len(s.F); B = -np.ones((n + 1, n + 1)); B[n, n] = 0
        for i in range(n):
            for j in range(n):
                B[i, j] = np.vdot(s.e[i], s.e[j])
        rhs = np.zeros(n + 1); rhs[n] = -1
        c = np.linalg.lstsq(B, rhs, rcond=None)[0][:n]
        return sum(ci * Fi for ci, Fi in zip(c, s.F))


def gate(rms, mx, dE, g):
    return rms < g and mx < 10 * g and dE < 1e-3


def run(eng, D0, lr="exact", sr="exact", k_lr=3, k_sr=3, L=1e-4, g=1e-6, maxit=80,
        reset=True, tight=None, log=print):
    """One SCF. Returns a dict with counts, times, energies and the per-iteration log.

    tight: for the all-exact reference, keep iterating to rms dD < tight after the
    first gate pass (whose energy and iteration are recorded as the baseline)."""
    s = eng
    exact_only = lr == "exact" and sr == "exact"
    diis = Diis()
    D = D0; C = s.occ_of(D0)
    st = dict(Ksr=None, Jsr_s=None, Jri_s=None, M_s=None, sr_age=0,  # SR frozen state
              Klr=None, lr_age=0,                                    # LR ACE state
              Kex_r=None, Kc_r=None, anchored=False)                 # LR anchored state
    rows, Eold, t0 = [], None, time.perf_counter()
    first_gate = None
    force_exact = anchor_next = False
    for it in range(1, maxit + 1):
        M, Eg = s.grid(D)
        Exc, Vxc = s.vxc(D)
        tags = []
        # ---- decide which parts are exact this build
        sr_ex = sr == "exact" or force_exact or st["Ksr"] is None or st["sr_age"] >= k_sr
        if lr == "exact" or force_exact:
            lr_ex = True
        elif lr == "ace":
            lr_ex = st["Klr"] is None or st["lr_age"] >= k_lr
        else:  # anch: exact only to set the anchor (rms below L) or to verify
            lr_ex = anchor_next
        # ---- SR
        if sr_ex:
            Jsr, Ksr = s.sr_exact(D); tags.append("S")
            if sr == "ace":
                st.update(Ksr=ace(Ksr, C), Jsr_s=Jsr, M_s=M, Jri_s=s.j_ri(D), sr_age=1)
        else:
            Ksr = st["Ksr"]
            Jsr = st["Jsr_s"] + s.j_ri(D) - st["Jri_s"] - (M - st["M_s"])
            st["sr_age"] += 1; tags.append("s")
        # ---- LR
        if lr == "exact" or lr_ex:
            Klr = s.lr_exact(D); tags.append("L")
            if lr == "ace":
                st.update(Klr=ace(Klr, C), lr_age=1)
            elif lr == "anch":
                if getattr(s, "cheap_direct", False):
                    st.update(Kex_r=Klr, D_r=D.copy(), anchored=True)
                else:
                    st.update(Kex_r=Klr, Kc_r=s.lr_cheap(C), anchored=True)
        elif lr == "ace":
            Klr = st["Klr"]; st["lr_age"] += 1; tags.append("l")
        elif st["anchored"] and getattr(s, "cheap_direct", False):
            Klr = st["Kex_r"] + s.lr_cheap_delta(D - st["D_r"]); tags.append("a")
        else:
            Kc = s.lr_cheap(C)
            if st["anchored"]:
                Klr = st["Kex_r"] + Kc - st["Kc_r"]; tags.append("a")
            else:
                Klr = Kc; tags.append("c")
        F, E = s.assemble(D, Jsr, M, Eg, Ksr, Klr, Exc, Vxc)
        all_exact = sr_ex and (lr == "exact" or lr_ex)
        # an operator changed this build -> fresh DIIS subspace
        changed = (sr == "ace" and sr_ex) or (lr == "ace" and lr_ex) or \
                  (lr == "anch" and lr_ex)
        if reset and changed and not exact_only:
            diis.reset()
        t1 = time.perf_counter()
        err = s.X.T @ (F @ D @ s.S - s.S @ D @ F) @ s.X
        Fd = diis(F, err)
        s.t["diag"] += time.perf_counter() - t1
        Cn, Dn = s.aufbau(Fd)
        dD = Dn - D
        rms, mx = float(np.sqrt(np.mean(dD ** 2))), float(np.abs(dD).max())
        dE = float("inf") if Eold is None else abs(E - Eold)
        passed = gate(rms, mx, dE, g)
        row = dict(it=it, tag="".join(tags), E=E, rms=rms, max=mx, exact=all_exact,
                   wall=time.perf_counter() - t0)
        rows.append(row)
        log(f"  it {it:2d} {row['tag']:3s} E={E:.10f} rms {rms:.2e} max {mx:.2e} "
            f"nS={s.n['sr_exact']} nL={s.n['lr_exact']} nC={s.n['lr_cheap']} "
            f"t={row['wall']:.0f}s", flush=True)
        force_exact = anchor_next = False
        if passed and all_exact:
            if first_gate is None:
                first_gate = dict(it=it, E=E, counts=dict(s.n), wall=row["wall"],
                                  times=dict(s.t))
            if tight is None or (rms < tight and mx < 10 * tight):
                return dict(converged=True, iters=it, E=E, first_gate=first_gate,
                            counts=dict(s.n), times=dict(s.t), wall=row["wall"], log=rows)
        elif passed:
            force_exact = True  # verification build at this same D next pass
            rows[-1]["verify_next"] = True
            Eold = E
            continue  # keep D (and C): the exact build is made at the density that passed
        # anchored LR: the next build makes its LR part exact at the new D and anchors there
        if lr == "anch" and not st["anchored"] and rms < L:
            anchor_next = True
        Eold = E; D, C = Dn, Cn
    return dict(converged=False, iters=maxit, E=E, first_gate=first_gate, counts=dict(s.n),
                times=dict(s.t), wall=time.perf_counter() - t0, log=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mol")
    ap.add_argument("--lr", choices=["exact", "ace", "anch"], default="exact")
    ap.add_argument("--sr", choices=["exact", "ace"], default="exact")
    ap.add_argument("--k-lr", type=int, default=3)
    ap.add_argument("--k-sr", type=int, default=3)
    ap.add_argument("--L", type=float, default=1e-4)
    ap.add_argument("--cheap", default="dfk:0")
    ap.add_argument("--gate", type=float, default=1e-6)
    ap.add_argument("--tight", type=float, default=None)
    ap.add_argument("--no-reset", action="store_true")
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--max-iter", type=int, default=80)
    ap.add_argument("--save-D", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results.jsonl"))
    a = ap.parse_args()
    bs = ferric.BasisSet.bundled("def2-svp")
    mol, D0 = load_system(a.mol, bs)
    t0 = time.perf_counter()
    eng = Engine(mol, bs, cheap=a.cheap if a.lr == "anch" else None,
                 need_rij=a.sr == "ace", budget=a.budget)
    t_setup = time.perf_counter() - t0
    print(f"{a.mol}: nao {eng.nao} nocc {eng.nocc} setup {t_setup:.1f}s "
          f"cheap {a.cheap if a.lr == 'anch' else '-'} "
          f"naux {getattr(eng, 'naux_cheap', None)} rss {rss_gb():.2f} GB", flush=True)
    r = run(eng, D0, lr=a.lr, sr=a.sr, k_lr=a.k_lr, k_sr=a.k_sr, L=a.L, g=a.gate,
            maxit=a.max_iter, reset=not a.no_reset, tight=a.tight)
    heavy = sum(1 for z in mol.atomic_numbers() if z > 1)
    rec = dict(mol=a.mol, nao=eng.nao, heavy=heavy, lr=a.lr, sr=a.sr,
               k_lr=a.k_lr if a.lr == "ace" else None, k_sr=a.k_sr if a.sr == "ace" else None,
               L=a.L if a.lr == "anch" else None, cheap=a.cheap if a.lr == "anch" else None,
               naux_cheap=getattr(eng, "naux_cheap", None), gate=a.gate, tight=a.tight,
               reset=not a.no_reset, t_setup=t_setup, peak_rss_GB=rss_gb(),
               threads=os.environ.get("RAYON_NUM_THREADS"), load1=os.getloadavg()[0], **r)
    print(json.dumps({k: v for k, v in rec.items() if k != "log"}), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
