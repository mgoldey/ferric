"""wB97X SCF assembled from ferric's scalable pieces, timed per piece (closed shell).

    F = T + V_ne^SR + J^SR + M_grid - 1/2 (c_sr K^SR + c_lr K^LR) + V_xc

  SR J + SR K   one fused erfc pass, `AoIntegrals.jk(D, "erfc", omega, screening="csb")`
                (omega_J = omega_K = omega: the same pass gives J^SR and K^SR)
  LR J + V_ne   `AoIntegrals.grid_lr_coulomb(omega, h).build(D) -> (M, E)`: erf(omega r)/r
                of the whole neutral charge on one grid (M = J^LR + V_ne^LR(grid), E incl.
                E_nn^LR - self). As in grid_scf.py, V_ne^SR = V_ne - V_ne^LR with V_ne^LR
                ANALYTIC (unit Gaussian charges of exponent omega^2 via 3-index integrals,
                here eri3_block per atom chunk so nothing natom x nao^2 is held).
  LR K          --lrk fit : `df_jk(family_basis(level), "erf", omega).k(D)` (lr_family level n,
                            a global fit: stored dressed tensor naux * nao(nao+1)/2 * 8 B)
                --lrk link: `link_k(D, "erf", omega, screening="csb")` (exact, LinK)
  XC            `AoIntegrals.xc_functional(functional).eval(D)`: run_dft's grid, semi-local
                part of wB97X (exchange_mix gives c_sr, c_lr, omega)

DIIS on the commutator (8 vectors), convergence = run_dft's gate: rms(dD) < density_conv,
max|dD| < 10 density_conv, |dE| < energy_conv (defaults 1e-6, 1e-3; dD of the total density).
Guess: STO-3G RHF projected to def2-SVP (cached), passed to run_dft too as dm0 (--ref).

usage: rsh_route.py alkane_8 [--lrk fit|link] [--ref] [--ref-only] [--h 1.0] [--level 1]
                    [--density-conv 1e-6] [--max-iter 60] [--bench REPS] [--out rsh_route.jsonl]
"""
import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.linalg as sl
from scipy.special import erf, erfc

import ferric

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lr_family"))
from family import family_basis  # noqa: E402
sys.path.insert(0, str(HERE))
from grid_scf import gaussian_charge_aux, load  # noqa: E402

XC = "HYB_GGA_XC_WB97X"
SCRATCH = Path(os.environ.get("RSH_SCRATCH", "/tmp/claude-0/-home-user/37b0fb18-072d-5ab7-963f-01d12f03848d/scratchpad/grid"))


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def guess_density(name, mol, svp):
    """STO-3G RHF projected to def2-SVP (grid_bench.projected_density, same cache)."""
    path = SCRATCH / "cache" / f"Dproj_C{name.split('_')[1]}.npy"
    if path.exists():
        return np.load(path)
    sto = ferric.BasisSet.bundled("sto-3g")
    r = ferric.run_rhf(mol, sto, density_conv=1e-6, energy_conv=1e-7, eri="direct",
                       k_builder="link", df_guess=False)
    nocc = sum(mol.atomic_numbers()) // 2
    c_sto = np.asarray(r.mo_coefficients())[:, :nocc]
    ints = ferric.AoIntegrals(mol, svp)
    S = np.asarray(ints.overlap())
    C = sl.solve(S, np.asarray(ints.overlap_with(sto)) @ c_sto, assume_a="pos")
    w, U = np.linalg.eigh(C.T @ S @ C)
    C = C @ (U / np.sqrt(w)) @ U.T
    D = 2 * C @ C.T
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, D)
    return D


class Route:
    def __init__(s, mol, bs, h=1.0, lrk="fit", level=1, budget=6.0, chunk=16):
        t0 = time.perf_counter()
        s.mol, s.bs = mol, bs
        s.ints = ferric.AoIntegrals(mol, bs)
        s.xc = s.ints.xc_functional(XC)
        s.c_sr, s.c_lr, s.w = s.xc.exchange_mix
        s.S = np.asarray(s.ints.overlap()); s.T = np.asarray(s.ints.kinetic())
        s.Vne = np.asarray(s.ints.nuclear()); s.nao = s.S.shape[0]
        s.nocc = s.ints.nelec // 2
        R = np.array(mol.coords_bohr()); Z = np.array(mol.atomic_numbers(), float)
        iu = np.triu_indices(len(Z), 1)
        r = np.sqrt(((R[:, None] - R[None]) ** 2).sum(-1))[iu]
        zz = (Z[:, None] * Z[None])[iu]
        s.Enn = float((zz / r).sum())
        s.Enn_sr = float((zz * erfc(s.w * r) / r).sum())
        s.Enn_lr = float((zz * erf(s.w * r) / r).sum())
        s.self_lr = float((Z ** 2).sum() * s.w / math.sqrt(math.pi))
        # V_ne^LR analytic, chunked over the Gaussian-charge "aux" atoms
        a = s.w ** 2
        aux = gaussian_charge_aux(Z, a, str(SCRATCH / f"gcharge_{os.getpid()}.json"))
        charge = 2 ** 0.75 * (math.pi / a) ** 0.75
        s.Vne_lr = np.zeros((s.nao, s.nao))
        atoms = list(range(len(Z)))
        for i in range(0, len(Z), chunk):
            blk = atoms[i:i + chunk]
            e3, pidx, li, ri = s.ints.eri3_block(aux, blk, atoms)
            s.Vne_lr[np.ix_(li, ri)] -= np.einsum("a,amn->mn", Z[blk], np.asarray(e3)) / charge
        s.Vne_sr = s.Vne - s.Vne_lr
        w_, v_ = np.linalg.eigh(s.S); s.X = v_ / np.sqrt(w_)
        s.t_one = time.perf_counter() - t0
        t0 = time.perf_counter()
        s.glr = s.ints.grid_lr_coulomb(s.w, h)
        s.t_grid_setup = time.perf_counter() - t0
        s.lrk = lrk
        s.naux = None; s.t_lrk_setup = 0.0
        if lrk == "fit":
            fam = family_basis(mol.atomic_numbers(), level)
            s.naux = fam.n_functions(mol)
            t0 = time.perf_counter()
            s.dfk = s.ints.df_jk(fam, operator="erf", omega=s.w, memory_budget_gb=budget)
            s.dfk.k(np.zeros((s.nao, s.nao)))  # force the lazy set-up, if any, out of iteration 1
            s.t_lrk_setup = time.perf_counter() - t0
        s.timing = []

    def k_lr(s, D):
        if s.lrk == "fit":
            return np.asarray(s.dfk.k(D))
        return np.asarray(s.ints.link_k(D, operator="erf", omega=s.w, screening="csb")[0])

    def fock(s, D):
        t = {}
        t0 = time.perf_counter()
        Jsr, Ksr = (np.asarray(x) for x in s.ints.jk(D, operator="erfc", omega=s.w, screening="csb"))
        t["sr_jk"] = time.perf_counter() - t0; t0 = time.perf_counter()
        M, Eg = s.glr.build(np.ascontiguousarray(0.5 * (D + D.T)))
        M = np.asarray(M)
        t["grid_lr_j"] = time.perf_counter() - t0; t0 = time.perf_counter()
        Klr = s.k_lr(D)
        t["lr_k"] = time.perf_counter() - t0; t0 = time.perf_counter()
        Exc, Vxc = s.xc.eval(D)
        Vxc = np.asarray(Vxc)
        t["xc"] = time.perf_counter() - t0
        Kx = s.c_sr * Ksr + s.c_lr * Klr
        F = s.T + s.Vne_sr + Jsr + M - 0.5 * Kx + Vxc
        E = (float(np.vdot(D, s.T + s.Vne_sr + 0.5 * Jsr - 0.25 * Kx)) + Exc
             + s.Enn_sr + float(Eg))
        s.parts = dict(Jsr=Jsr, Ksr=Ksr, Klr=Klr, M=M, Eg=float(Eg))
        return F, E, t

    def density(s, F):
        e, C = np.linalg.eigh(s.X.T @ F @ s.X)
        C = s.X @ C[:, :s.nocc]
        return 2 * C @ C.T

    def scf(s, D, maxit=60, dconv=1e-6, econv=1e-3, ndiis=8):
        hF, he = [], []
        Eold = None; t_start = time.perf_counter()
        for it in range(1, maxit + 1):
            F, E, t = s.fock(D)
            t0 = time.perf_counter()
            err = s.X.T @ (F @ D @ s.S - s.S @ D @ F) @ s.X
            hF.append(F); he.append(err); hF, he = hF[-ndiis:], he[-ndiis:]
            n = len(hF); B = -np.ones((n + 1, n + 1)); B[n, n] = 0
            for i in range(n):
                for j in range(n):
                    B[i, j] = np.vdot(he[i], he[j])
            rhs = np.zeros(n + 1); rhs[n] = -1
            c = np.linalg.lstsq(B, rhs, rcond=None)[0][:n]
            Dn = s.density(sum(ci * Fi for ci, Fi in zip(c, hF)))
            t["diag_diis"] = time.perf_counter() - t0
            dD = Dn - D
            rms, mx = float(np.sqrt(np.mean(dD ** 2))), float(np.abs(dD).max())
            dE = float("inf") if Eold is None else abs(E - Eold)
            t.update(it=it, E=E, rms_dD=rms, max_dD=mx, comm=float(np.abs(err).max()))
            s.timing.append(t)
            print(f"  it {it:2d} E={E:.10f} rms dD {rms:.2e} " + " ".join(
                f"{k}={t[k]:.2f}" for k in ("sr_jk", "grid_lr_j", "lr_k", "xc", "diag_diis")),
                flush=True)
            # run_dft's gate on the density that produced E (dD of the step just taken)
            if rms < dconv and mx < 10 * dconv and dE < econv:
                return dict(E=E, iters=it, converged=True, t_scf=time.perf_counter() - t_start), D
            Eold = E; D = Dn
        return dict(E=E, iters=maxit, converged=False, t_scf=time.perf_counter() - t_start), D

    def attribution(s, D):
        """Fixed-density errors of the two approximate pieces at D (Eh):
        grid LR electrostatics vs analytic split; family LR K fit vs exact LinK erf."""
        out = {}
        Jlr = np.asarray(s.ints.jk(D, operator="erf", omega=s.w)[0])
        # the compiled build's E is 1/2<rho|erf/r|rho> + E_nn^LR with the point-nucleus LR
        # self energy already removed, i.e. exactly this analytic expression
        e_an = float(np.vdot(D, 0.5 * Jlr + s.Vne_lr)) + s.Enn_lr
        out["dE_grid"] = s.parts["Eg"] - e_an
        Kex = np.asarray(s.ints.link_k(D, operator="erf", omega=s.w, thresh=1e-12,
                                       screening="csb")[0])
        out["dE_lrk"] = -0.25 * s.c_lr * float(np.vdot(D, s.parts["Klr"] - Kex))
        return out


def run_ref(mol, bs, D0, lrk, level, budget, dconv):
    kw = dict(rsh_sr_exchange="link", screening="csb", df_j_aux="", dm0=D0,
              memory_budget_gb=budget, density_conv=dconv)
    if lrk == "fit":
        kw["df_k_aux"] = family_basis(mol.atomic_numbers(), level)
    t0 = time.perf_counter()
    r = ferric.run_dft(mol, bs, XC, **kw)
    return dict(E_ref=r.energy, iters_ref=r.iterations, t_ref=time.perf_counter() - t0,
                ref_kw="link SR, 4c J, LR K " + (f"family {level}" if lrk == "fit" else "jkfit"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mol")
    ap.add_argument("--lrk", choices=["fit", "link"], default="fit")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--density-conv", type=float, default=1e-6)
    ap.add_argument("--max-iter", type=int, default=60)
    ap.add_argument("--ref", action="store_true", help="also run ferric.run_dft (same process)")
    ap.add_argument("--ref-only", action="store_true")
    ap.add_argument("--ref-default", action="store_true",
                    help="ref-only: plain run_dft defaults (RI-J + fitted SR/LR K, jkfit)")
    ap.add_argument("--attrib", action="store_true", help="fixed-density error attribution")
    ap.add_argument("--bench", type=int, default=0,
                    help="no SCF: time each piece REPS times at the guess density, keep the min")
    ap.add_argument("--out", default=str(HERE / "rsh_route.jsonl"))
    a = ap.parse_args()
    bs = ferric.BasisSet.bundled("def2-svp")
    mol = load(a.mol)
    D0 = guess_density(a.mol, mol, bs)
    rec = dict(mol=a.mol, natom=mol.natoms(), threads=os.environ.get("RAYON_NUM_THREADS"),
               density_conv=a.density_conv)
    if a.ref_only:
        t0 = time.perf_counter()
        if a.ref_default:
            r = ferric.run_dft(mol, bs, XC, dm0=D0, memory_budget_gb=a.budget,
                               density_conv=a.density_conv)
            rec.update(kind="run_dft_default", E_ref=r.energy, iters_ref=r.iterations,
                       t_ref=time.perf_counter() - t0)
        else:
            rec.update(kind="run_dft", lrk=a.lrk, level=a.level,
                       **run_ref(mol, bs, D0, a.lrk, a.level, a.budget, a.density_conv))
        rec["peak_rss_GB"] = rss_gb()
    else:
        s = Route(mol, bs, h=a.h, lrk=a.lrk, level=a.level, budget=a.budget)
        rec.update(kind="route", nao=s.nao, lrk=a.lrk, level=a.level if a.lrk == "fit" else None,
                   naux=s.naux, h=a.h, omega=s.w, c_sr=s.c_sr, c_lr=s.c_lr,
                   grid_shape=list(s.glr.shape), t_one_electron=s.t_one,
                   t_grid_setup=s.t_grid_setup, t_lrk_setup=s.t_lrk_setup)
        if a.bench:
            reps = []
            for _ in range(a.bench):
                reps.append(s.fock(D0)[2])
                reps[-1]["load1"] = os.getloadavg()[0]
                print("  bench", reps[-1], flush=True)
            keys = ("sr_jk", "grid_lr_j", "lr_k", "xc")
            rec.update(kind="bench", reps=reps, best={k: min(t[k] for t in reps) for k in keys},
                       peak_rss_GB=rss_gb())
            print(json.dumps({k: v for k, v in rec.items() if k != "reps"}), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            sys.exit(0)
        r, D = s.scf(D0, maxit=a.max_iter, dconv=a.density_conv)
        rec.update(r)
        keys = ("sr_jk", "grid_lr_j", "lr_k", "xc", "diag_diis")
        rec["per_iter_mean"] = {k: float(np.mean([t[k] for t in s.timing])) for k in keys}
        rec["per_iter_median"] = {k: float(np.median([t[k] for t in s.timing])) for k in keys}
        rec["iterations"] = s.timing
        rec["peak_rss_GB"] = rss_gb()
        if a.attrib:
            rec.update(s.attribution(D))
        if a.ref:
            rec.update(run_ref(mol, bs, D0, a.lrk, a.level, a.budget, a.density_conv))
            rec["dE_vs_ref"] = rec["E"] - rec["E_ref"]
    print(json.dumps({k: v for k, v in rec.items() if k != "iterations"}), flush=True)
    with open(a.out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
