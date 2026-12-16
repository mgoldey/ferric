"""Full SCF with omega_J-split electrostatics: the long-range part of the whole NEUTRAL
charge (electrons + nuclei) on one coarse grid, the short-range part analytic.

    1/r = erfc(w r)/r + erf(w r)/r
    E_elstat = [V_ne^SR + J^SR + E_nn^SR]          analytic, local (exact 4c erfc J here)
             + 1/2 <rho_tot | erf/r | rho_tot>      grid: collocate, one FFT, collocate
               - sum_A Z_A^2 w / sqrt(pi)           point-nucleus LR self energy (constant)

Exchange is exact Coulomb K (HF): the electrostatics, the thing under test, is
functional-independent. Modes:
  exact  : hcore + J (ferric's own) -- the reference SCF
  split  : SR + LR both analytic (LR J by erf jk, V_ne^LR by Gaussian charges via eri3);
           checks the bookkeeping, must equal exact to ~1e-10
  grid   : LR on the grid, grid spacing h (exact as h -> 0)

  --compiled : grid mode through ferric's compiled AoIntegrals.grid_lr_coulomb (same
               algorithm; N_grid is not reported, no --shift)

usage: grid_scf.py --mol alkane_8 --modes exact split grid --h 1.0 0.8 --omega 0.3 [--compiled]
"""
import argparse, json, math, resource, sys, time
import numpy as np
from scipy.special import erf, erfc
import ferric
sys.path.insert(0, "/home/user/ferric/prototypes/lr_grid")
import lrgrid as lg

MOLDIR = "/home/user/ferric/testdata/molecules"


def load(name):
    if name.startswith("dimer:"):  # dimer:<mol>:<sep_bohr> -> two copies shifted along x
        _, base, sep = name.split(":")
        txt = open(f"{MOLDIR}/{base}.xyz").read().split("\n")
        n = int(txt[0]); atoms = [l.split() for l in txt[2:2 + n]]
        xs = [float(a[1]) for a in atoms]; shift = (max(xs) - min(xs)) + float(sep) * 0.529177210903
        lines = [" ".join(a) for a in atoms] + [f"{a[0]} {float(a[1]) + shift} {a[2]} {a[3]}" for a in atoms]
        return ferric.Molecule.from_xyz_string(f"{2 * n}\n\n" + "\n".join(lines) + "\n")
    return ferric.Molecule.from_xyz(f"{MOLDIR}/{name}.xyz")


def gaussian_charge_aux(Zs, alpha, path):
    """One s shell per element, exponent alpha, written as BSE JSON."""
    els = {}
    for z in sorted(set(int(z) for z in Zs)):
        els[str(z)] = {"electron_shells": [{"function_type": "gto", "region": "", "angular_momentum": [0],
                                            "exponents": [repr(alpha)], "coefficients": [["1.0"]]}]}
    json.dump({"name": "gcharge", "elements": els}, open(path, "w"))
    return ferric.BasisSet.from_bse_json(path)


class System:
    def __init__(s, mol, bs, omega):
        s.mol, s.bs, s.w = mol, bs, omega
        s.ints = ferric.AoIntegrals(mol, bs)
        s.S = np.asarray(s.ints.overlap()); s.T = np.asarray(s.ints.kinetic())
        s.Vne = np.asarray(s.ints.nuclear()); s.nao = s.S.shape[0]
        s.nocc = s.ints.nelec // 2
        s.R = np.array(mol.coords_bohr()); s.Z = np.array(mol.atomic_numbers(), float)
        nat = len(s.Z); d = s.R[:, None] - s.R[None]; r = np.sqrt((d ** 2).sum(-1)); iu = np.triu_indices(nat, 1)
        zz = (s.Z[:, None] * s.Z[None])[iu]; rr = r[iu]
        s.Enn = float((zz / rr).sum())
        s.Enn_sr = float((zz * erfc(omega * rr) / rr).sum())
        s.Enn_lr = float((zz * erf(omega * rr) / rr).sum())
        s.self_lr = float((s.Z ** 2).sum() * omega / math.sqrt(math.pi))
        # V_ne^LR: erf(w r)/r is the potential of a unit Gaussian charge, exponent w^2
        a = omega ** 2
        aux = gaussian_charge_aux(s.Z, a, "/tmp/claude-0/-home-user/37b0fb18-072d-5ab7-963f-01d12f03848d/scratchpad/gcharge.json")
        e3 = np.asarray(s.ints.eri3(aux))  # (natom, nao, nao), L2-normalised s
        charge = 2 ** 0.75 * (math.pi / a) ** 0.75  # integral of the L2-normalised s
        s.Vne_lr = -np.einsum("a,amn->mn", s.Z, e3) / charge
        s.Vne_sr = s.Vne - s.Vne_lr
        w_, v_ = np.linalg.eigh(s.S); s.X = v_ / np.sqrt(w_)

    def setup_grid(s, h, margin=10.0, shift=0.0, eps=1e-11, compiled=False):
        t0 = time.perf_counter()
        s.compiled = compiled
        if compiled:
            assert shift == 0.0, "--compiled has no grid shift"
            s.h = h; s.glr = s.ints.grid_lr_coulomb(s.w, h, margin=margin, eps=eps)
            s.beta, s.wr = s.glr.beta, s.glr.wr
            return time.perf_counter() - t0
        s.h = h; s.beta = lg.optimal_beta(s.w); s.wr = lg.kernel_split(s.w, s.beta)
        s.shells = lg.build_shells(s.mol, s.bs)
        s.grid = lg.make_grid(s.R, h, margin); s.grid.origin = s.grid.origin + shift * h
        s.blocks = lg.collocate_all(s.shells, s.grid, s.beta, eps)
        ax = [s.grid.axis(d, 0, s.grid.n[d]) for d in range(3)]
        s.nuc = np.zeros(s.grid.n)
        for zA, R in zip(s.Z, s.R):
            g = [np.exp(-s.beta * (ax[d] - R[d]) ** 2) for d in range(3)]
            s.nuc += zA * (s.beta / math.pi) ** 1.5 * np.einsum("x,y,z->xyz", *g)
        s.hk = lg.Hockney(s.grid, s.wr)
        return time.perf_counter() - t0

    def grid_lr(s, D):
        """(M, E): M = d E_LR / d D (J_LR + V_ne^LR on the grid), E = LR energy incl. E_nn^LR."""
        if getattr(s, "compiled", False):
            M, E = s.glr.build(np.ascontiguousarray(0.5 * (D + D.T)))
            return np.asarray(M), E, float("nan")
        rho = np.zeros(s.grid.n)
        for A, B, lo, hi, blk in s.blocks:
            sa, sb = s.shells[A], s.shells[B]
            d = D[sa.off:sa.off + sa.nf, sb.off:sb.off + sb.nf] * (1.0 if A == B else 2.0)
            rho[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] += np.einsum("ab,abxyz->xyz", d, blk)
        src = s.nuc - rho
        V = s.hk.potential(src)
        M = np.zeros((s.nao, s.nao))
        for A, B, lo, hi, blk in s.blocks:
            sa, sb = s.shells[A], s.shells[B]
            m = -np.einsum("abxyz,xyz->ab", blk, V[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) * s.h ** 3
            M[sa.off:sa.off + sa.nf, sb.off:sb.off + sb.nf] = m
            M[sb.off:sb.off + sb.nf, sa.off:sa.off + sa.nf] = m.T
        E = 0.5 * float(np.vdot(src, V)) * s.h ** 3 - s.self_lr
        return M, E, float(rho.sum() * s.h ** 3)

    def fock(s, D, mode):
        J, K = (np.asarray(x) for x in s.ints.jk(D))
        if mode == "exact":
            F = s.T + s.Vne + J - 0.5 * K
            E = float(np.vdot(D, s.T + s.Vne + 0.5 * J - 0.25 * K)) + s.Enn
            return F, E
        Jsr = np.asarray(s.ints.jk(D, operator="erfc", omega=s.w)[0])
        if mode == "split":
            Jlr = np.asarray(s.ints.jk(D, operator="erf", omega=s.w)[0])
            M = Jlr + s.Vne_lr
            Elr = float(np.vdot(D, 0.5 * Jlr + s.Vne_lr)) + s.Enn_lr
        else:
            M, Elr, _ = s.grid_lr(D)
        F = s.T + s.Vne_sr + Jsr - 0.5 * K + M
        E = float(np.vdot(D, s.T + s.Vne_sr + 0.5 * Jsr - 0.25 * K)) + s.Enn_sr + Elr
        return F, E

    def scf(s, mode, D0=None, maxit=60, etol=1e-9, gtol=1e-6):
        D = D0 if D0 is not None else s.density(s.T + s.Vne)
        hist_F, hist_e = [], []; Eold = 0.0; t0 = time.perf_counter()
        for it in range(1, maxit + 1):
            F, E = s.fock(D, mode)
            err = s.X.T @ (F @ D @ s.S - s.S @ D @ F) @ s.X
            g = float(np.abs(err).max())
            if abs(E - Eold) < etol and g < gtol:
                return dict(E=E, iters=it, grad=g, t=time.perf_counter() - t0), D
            Eold = E
            hist_F.append(F); hist_e.append(err); hist_F, hist_e = hist_F[-8:], hist_e[-8:]
            n = len(hist_F); B = -np.ones((n + 1, n + 1)); B[n, n] = 0
            for i in range(n):
                for j in range(n):
                    B[i, j] = np.vdot(hist_e[i], hist_e[j])
            rhs = np.zeros(n + 1); rhs[n] = -1
            c = np.linalg.solve(B, rhs)[:n]
            D = s.density(sum(ci * Fi for ci, Fi in zip(c, hist_F)))
        return dict(E=E, iters=None, grad=g, t=time.perf_counter() - t0), D

    def density(s, F):
        e, C = np.linalg.eigh(s.X.T @ F @ s.X); C = s.X @ C[:, :s.nocc]
        return 2 * C @ C.T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol", nargs="+", default=["alkane_4"])
    ap.add_argument("--modes", nargs="+", default=["exact", "split", "grid"])
    ap.add_argument("--h", type=float, nargs="+", default=[1.0])
    ap.add_argument("--omega", type=float, nargs="+", default=[0.3])
    ap.add_argument("--shift", type=float, default=0.0)
    ap.add_argument("--basis", default="def2-svp")
    ap.add_argument("--compiled", action="store_true")
    a = ap.parse_args()
    bs = ferric.BasisSet.bundled(a.basis)
    for name in a.mol:
        mol = load(name)
        ref = None
        for w in a.omega:
            s = System(mol, bs, w)
            for mode in a.modes:
                for h in (a.h if mode == "grid" else [None]):
                    if mode == "exact" and ref is not None:
                        continue
                    out = {"mol": name, "natom": len(s.Z), "nao": s.nao, "mode": mode, "omega": w, "h": h}
                    if h is not None:
                        out["t_setup"] = s.setup_grid(h, shift=a.shift, compiled=a.compiled)
                        out["compiled"] = a.compiled
                        if a.compiled:
                            out["grid_pts"] = int(np.prod(s.glr.shape))
                            out["n_pairs"] = s.glr.n_pairs
                        else:
                            out["grid_pts"] = int(np.prod(s.grid.n))
                            out["pts_per_pair"] = float(np.mean([b[4][0, 0].size for b in s.blocks]))
                            out["n_pairs"] = len(s.blocks)
                    r, D = s.scf(mode)
                    out.update(r)
                    if mode == "exact":
                        ref = r["E"]
                    if ref is not None:
                        out["dE_uEh"] = (r["E"] - ref) * 1e6
                        out["dE_uEh_per_atom"] = out["dE_uEh"] / len(s.Z)
                    if mode == "grid":
                        out["N_grid"] = s.grid_lr(D)[2]
                    out["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
                    print(json.dumps(out), flush=True)
