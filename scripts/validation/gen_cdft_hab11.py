"""HAB11 references for the VALIDATION.md "cDFT-ET coupling" row (molecular dimers).

Consumer: crates/ferric-python/tests/test_validation_cdft_hab11.py (pytest -m validation).
Output:   testdata/reference/validation/cdft_hab11/hab11_reference.json   (literature)
          testdata/reference/validation/cdft_hab11/ethylene_d4.00_def2-svp.json (PySCF)
          testdata/molecules/validation/hab11/<system>_d<d>.xyz           (dimers)
Inputs:   testdata/molecules/validation/hab11/<system>_monomer.xyz (committed)

1. LITERATURE. HAB11 (Kubas, Hoffmann, Heck, Oberhofer, Elstner, Blumberger,
   J. Chem. Phys. 140, 104105 (2014), doi:10.1063/1.4867077): hole-transfer
   couplings |H_ab| of 11 cofacial homodimer cations at 3.5/4.0/4.5/5.0 A,
   MRCI+Q (ethylene .. pyrrole) or NEVPT2 (thiophene, imidazole, phenol). The
   numbers below are the REF column of Table I of arXiv:1806.01808, which
   tabulates 10 of the 11 dimers (benzene, with its degenerate cation, is not
   there and is not used). The transcription is checked here: the decay
   constants beta (|H_ab| = A exp(-beta d / 2), least squares over the four
   distances) recomputed from the transcribed |H_ab| reproduce the table's own
   beta column to 0.005 / A for all ten dimers (asserted below).

2. GEOMETRY (a deviation, stated in the row): the paper's monomer geometries
   are in its SI, not used here. Each monomer was optimized with ferric
   (B3LYP/def2-TZVP, `run_optimize`, from an RDKit/MMFF start) and is committed;
   this script places it with its heavy-atom best-fit plane in xy (centroid at
   the origin) and stacks a translated copy at z = d. So the comparison is
   method + geometry, and the geometry part is a few percent at most
   (bond lengths of a re-optimized monomer; same stacking motif). The
   monomer files are stored in the stacking frame (heavy-atom centroid at the
   origin, heavy-atom best-fit plane = xy, as oriented after the optimization)
   and the dimer is the monomer plus a copy translated by (0, 0, d).

3. INDEPENDENT IMPLEMENTATION (PySCF 2.x): Becke-partitioned constrained UKS and
   the Wu-Van Voorhis coupling written from scratch on PySCF's SCF, grid,
   integrals and XC (ferric's basis JSON via common.py). Shared with ferric only
   by definition: the Becke 1988 partition (3 smoothing iterations, size
   adjustment a = u/(u^2-1) clamped to +-0.5, ferric's Bragg-Slater table), the
   fragment targets (Z_A on A for state a, Z_B on B for state b) and the WVV
   formula H = [H_raw - S (E_a+E_b)/2]/(1-S^2), H_raw = 1/2[(F_b S - lam_b
   <a|W_b|b>) + (F_a S - lam_a <a|W_a|b>)], F = E + lam N. Multipliers by Brent
   re-solved on every SCF iteration from the aufbau occupation of the current
   F + lam W (Wu and Van Voorhis's original scheme; ferric instead runs a
   Newton loop on lam around full inner SCF solves). Fixed-lambda SCF solves
   were tried first and abandoned: near the root they lose the localized SCF
   branch (a first version converged onto a jump in N(lam) to N = 16.77; a
   guarded walk then spent hours in unconverged SCFs). Transition
   elements by the Lowdin
   cofactor formula <a|W|b> = S_ab sum_s tr[M_s^-1 C_a,s^T W C_b,s].
   System: ethylene dimer cation, d = 4.00 A, def2-SVP (spherical; no
   Cartesian-d normalization question), PBE50 (the row's functional). PBE was
   tried first and is NOT usable as a cross-code anchor here: its N(lambda)
   jumps from the localized branch (N_A < 16) to a branch with N_A = 16.77 at
   lambda = -0.4578 in PySCF even when walked down warm-started with a level
   shift and a Newton fallback, while ferric (level_shift 0.3) holds the
   localized branch to N_A = 16 at lambda = -0.4598. Which SCF branch a code
   lands on there is an SCF-algorithm property, not a check of the coupling.

Run (light, ~10 min):
    uv run --no-sync python scripts/validation/gen_cdft_hab11.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

ROW = "cdft_hab11"
ROW_NAME = "cDFT-ET coupling (Wu-Van Voorhis), HAB11 molecular dimers"
MOL_DIR = common.MOL_DIR / "hab11"
DISTANCES = (3.5, 4.0, 4.5, 5.0)
HA2MEV = 27211.386245988  # CODATA 2018 Hartree in meV, as the test

# REF column of arXiv:1806.01808 Table I (meV), method per Kubas 2014.
HAB11 = {
    "ethylene": ("MRCI+Q", [519.20, 270.80, 137.60, 68.50], 2.70),
    "acetylene": ("MRCI+Q", [460.70, 231.80, 114.80, 56.60], 2.80),
    "cyclopropene": ("MRCI+Q", [536.60, 254.00, 118.40, 54.00], 3.06),
    "cyclobutadiene": ("MRCI+Q", [462.70, 239.10, 121.70, 62.20], 2.68),
    "cyclopentadiene": ("MRCI+Q", [465.80, 234.40, 114.30, 53.40], 2.89),
    "furan": ("MRCI+Q", [440.30, 214.90, 101.80, 46.00], 3.01),
    "pyrrole": ("MRCI+Q", [456.30, 228.60, 111.30, 52.20], 2.89),
    "thiophene": ("NEVPT2", [449.00, 218.90, 106.50, 54.40], 2.82),
    "imidazole": ("NEVPT2", [411.60, 202.80, 99.10, 49.70], 2.82),
    "phenol": ("NEVPT2", [375.00, 179.60, 85.20, 41.30], 2.95),
}

# Published CDFT statistics on HAB11 (for the row text; not asserted).
PUBLISHED = {
    "Kubas2014 (CPMD plane waves, Hirshfeld, abstract)": {
        "PBE50": {"MRUE_pct": 5.3, "beta_MRUE_pct": 4.3},
        "PBE": {"MRSE_pct": 38.7},
    },
    "arXiv:1909.00093 SI Table S1 (Q-Chem 5.2, Becke, promolecule targets, 6-31+G(d))": {
        "MURE_pct": {
            "BLYP": 128.1,
            "PBE": 109.6,
            "B3LYP": 72.2,
            "PBE0": 48.3,
            "wB97X-D": 12.6,
            "LRC-wPBEh": 8.5,
        },
    },
}


def beta(d, h):
    return float(-2.0 * np.polyfit(np.asarray(d), np.log(np.asarray(h)), 1)[0])


def write_dimers() -> list[Path]:
    paths = []
    for name in HAB11:
        lines = (MOL_DIR / f"{name}_monomer.xyz").read_text().splitlines()
        n = int(lines[0])
        sym = [ln.split()[0] for ln in lines[2 : 2 + n]]
        x = np.array([[float(v) for v in ln.split()[1:4]] for ln in lines[2 : 2 + n]])
        heavy = np.array([s != "H" for s in sym])
        # The committed monomer is already in the stacking frame: heavy-atom
        # centroid at the origin, best-fit plane = xy. Checked, not re-fitted
        # (an SVD of an already-oriented set has arbitrary axis signs).
        if (
            np.abs(x[heavy].mean(axis=0)).max() > 1e-6
            or np.abs(x[heavy, 2]).max() > 2e-3
        ):
            raise RuntimeError(f"{name}_monomer.xyz is not in the stacking frame")
        for d in DISTANCES:
            xyz = np.vstack([x, x + np.array([0.0, 0.0, d])])
            body = "".join(
                f"{s} {a:.10f} {b:.10f} {c:.10f}\n"
                for s, (a, b, c) in zip(sym + sym, xyz)
            )
            p = MOL_DIR / f"{name}_d{d:.2f}.xyz"
            p.write_text(
                f"{2 * n}\n{name} cofacial dimer, d = {d:.2f} A; atoms 0..{n - 1} = fragment A\n{body}"
            )
            paths.append(p)
    return paths


def literature_reference() -> dict:
    rows = {}
    for name, (method, hab, b_table) in HAB11.items():
        b = beta(DISTANCES, hab)
        if abs(b - b_table) > 0.005:
            raise RuntimeError(
                f"{name}: transcribed |H_ab| give beta {b:.3f}, table {b_table}"
            )
        rows[name] = {"method": method, "hab_meV": hab, "beta_per_A": b_table}
    return {
        "row": ROW_NAME,
        "distances_A": list(DISTANCES),
        "systems": rows,
        "published_cdft_statistics": PUBLISHED,
        "provenance": {
            "code": "literature",
            "source": "Kubas et al., J. Chem. Phys. 140, 104105 (2014), doi:10.1063/1.4867077; "
            "values from arXiv:1806.01808 Table I (REF column)",
            "beta_convention": "|H_ab|(d) = A exp(-beta d / 2), least squares over the four d",
            "transcription_check": "beta recomputed from |H_ab| equals the table's beta to 0.005/A",
            "geometry_note": "paper SI geometries NOT used; monomers re-optimized B3LYP/def2-TZVP "
            "(ferric), cofacial stacks written by this script",
            "generator": "scripts/validation/gen_cdft_hab11.py",
            "git_head": common.git_head(),
        },
    }


# --- independent Becke cDFT + Wu-Van Voorhis in PySCF -------------------------

BRAGG_ANGSTROM = {
    1: 0.35,
    6: 0.70,
    7: 0.65,
    8: 0.60,
    16: 1.00,
}  # ferric's becke.rs table


def becke_fragment_weight(points, atoms_bohr, charges, frag):
    R = np.array([BRAGG_ANGSTROM[int(z)] for z in charges])
    d = np.linalg.norm(points[:, None, :] - atoms_bohr[None, :, :], axis=2)
    n = len(charges)
    P = np.ones((len(points), n))
    for a in range(n):
        for b in range(n):
            if a == b:
                continue
            rab = np.linalg.norm(atoms_bohr[a] - atoms_bohr[b])
            mu = (d[:, a] - d[:, b]) / rab
            chi = R[a] / R[b]
            u = (chi - 1.0) / (chi + 1.0)
            nu = mu + np.clip(u / (u * u - 1.0), -0.5, 0.5) * (1.0 - mu * mu)
            f = nu
            for _ in range(3):
                f = 1.5 * f - 0.5 * f**3
            P[:, a] *= 0.5 * (1.0 - f)
    return P[:, frag].sum(axis=1) / P.sum(axis=1)


def pyscf_coupling(
    xyz: Path, n_a: int, basis: str, xc: str, grid_level: int = 5
) -> dict:
    import pyscf
    from pyscf import dft, lib
    from scipy.optimize import brentq

    mol = common.build_pyscf_mol(xyz, basis, charge=1, multiplicity=2)
    charges = mol.atom_charges()
    grids = dft.gen_grid.Grids(mol)
    grids.level = grid_level
    grids.build()
    ao = dft.numint.eval_ao(mol, grids.coords)
    nat = mol.natm
    frags = {"a": list(range(n_a)), "b": list(range(n_a, nat))}
    W = {
        k: lib.einsum(
            "gi,g,gj->ij",
            ao,
            grids.weights
            * becke_fragment_weight(grids.coords, mol.atom_coords(), charges, f),
            ao,
        )
        for k, f in frags.items()
    }
    target = {k: float(sum(charges[f])) for k, f in frags.items()}

    S_ao = mol.intor("int1e_ovlp")
    nocc = mol.nelec  # (n_alpha, n_beta)

    def solve(k):
        """Wu-Van Voorhis self-consistent constrained SCF: at every iteration the
        multiplier is re-solved on the current Kohn-Sham Fock matrix, N(lambda) from
        the aufbau occupation of F_s + lambda W (a diagonalization only), so lambda
        and the density converge together (no fixed-lambda SCF, which loses the
        localized branch near the root). CDIIS on the constrained Fock."""
        from scipy.linalg import eigh

        mf = dft.UKS(mol)
        mf.xc, mf.grids = xc, grids

        def occupy(fock, lam):
            dms, mos = [], []
            for s in (0, 1):
                e, c = eigh(fock[s] + lam * W[k], S_ao)
                cocc = c[:, : nocc[s]]
                dms.append(cocc @ cocc.T)
                mos.append((e, c))
            return np.array(dms), mos

        def lam_for(fock):
            def f(x):
                return (
                    float(np.einsum("ij,sji->", W[k], occupy(fock, x)[0])) - target[k]
                )

            lo, hi = -2.0, 1.0
            if f(lo) * f(hi) > 0:
                raise RuntimeError("no multiplier bracket on this Fock matrix")
            return brentq(f, lo, hi, xtol=1e-12, rtol=1e-14)

        # start: the unconstrained-guess density of the neutral-A/cation-B diabat is
        # reached by the first multiplier solve on the core+guess Fock.
        dm = mf.get_init_guess(key="minao")
        diis = lib.diis.DIIS()
        diis.space = 12
        e_old, lam = 0.0, 0.0
        for it in range(400):
            vhf = mf.get_veff(mol, dm)
            fock = mf.get_hcore() + vhf
            lam = lam_for(fock)
            fc = fock + lam * W[k]
            err = np.array(
                [fc[s] @ dm[s] @ S_ao - S_ao @ dm[s] @ fc[s] for s in (0, 1)]
            )
            fc = diis.update(fc, err)
            dm_new, _ = occupy(fc - lam * W[k], lam)
            e_tot = mf.energy_tot(dm_new, vhf=mf.get_veff(mol, dm_new))
            ddm = np.abs(dm_new - dm).max()
            dm = dm_new
            if (
                it > 3
                and abs(e_tot - e_old) < 1e-10
                and ddm < 1e-7
                and np.abs(err).max() < 1e-6
            ):
                break
            e_old = e_tot
        else:
            raise RuntimeError(
                f"state {k}: constrained SCF not converged in 400 iterations"
            )
        # final consistent pass: lambda on the converged Fock, its aufbau density
        fock = mf.get_hcore() + mf.get_veff(mol, dm)
        lam = lam_for(fock)
        dm, mos = occupy(fock, lam)
        n = float(np.einsum("ij,sji->", W[k], dm))
        e = float(mf.energy_tot(dm))
        print(
            f"  state {k}: converged in {it + 1} iterations, lambda = {lam:+.10f}, N = {n:.10f}, E = {e:.10f}",
            flush=True,
        )
        if abs(n - target[k]) > 1e-8:
            raise RuntimeError(f"state {k}: N = {n} != target {target[k]}")
        mo_coeff = [mos[0][1], mos[1][1]]
        mo_occ = [
            np.r_[np.ones(nocc[0]), np.zeros(mol.nao - nocc[0])],
            np.r_[np.ones(nocc[1]), np.zeros(mol.nao - nocc[1])],
        ]
        mf.mo_coeff, mf.mo_occ = mo_coeff, np.array(mo_occ)
        return {
            "mf": mf,
            "lam": lam,
            "N": n,
            "E": e,
            "F": e + lam * n,
            "iterations": it + 1,
        }

    t0 = time.time()
    st = {k: solve(k) for k in ("a", "b")}
    S = mol.intor("int1e_ovlp")
    sab, tr = 1.0, {"a": 0.0, "b": 0.0}
    for s in (0, 1):
        ca = st["a"]["mf"].mo_coeff[s][:, st["a"]["mf"].mo_occ[s] > 0.5]
        cb = st["b"]["mf"].mo_coeff[s][:, st["b"]["mf"].mo_occ[s] > 0.5]
        m = ca.T @ S @ cb
        sab *= np.linalg.det(m)
        minv = np.linalg.inv(m)
        for k in tr:
            tr[k] += np.trace(minv @ (ca.T @ W[k] @ cb))
    a, b = st["a"], st["b"]
    h_raw = 0.5 * (
        (b["F"] * sab - b["lam"] * sab * tr["b"])
        + (a["F"] * sab - a["lam"] * sab * tr["a"])
    )
    h_ab = (h_raw - 0.5 * (a["E"] + b["E"]) * sab) / (1.0 - sab**2)

    # Formula mutants, evaluated on the same determinants: how far a wrong coupling
    # formula lands from the right one (the test's bar must be far below this).
    def _h(raw):
        return float(
            abs((raw - 0.5 * (a["E"] + b["E"]) * sab) / (1.0 - sab**2)) * HA2MEV
        )

    mutants = {
        "no_lambda_W_terms": _h(0.5 * (b["F"] + a["F"]) * sab),
        "E_in_place_of_F": _h(
            0.5
            * (
                (b["E"] * sab - b["lam"] * sab * tr["b"])
                + (a["E"] * sab - a["lam"] * sab * tr["a"])
            )
        ),
        "no_orthogonalization": float(
            abs(h_raw - 0.5 * (a["E"] + b["E"]) * sab) * HA2MEV
        ),
    }
    symbols, coords = common.read_xyz(xyz)
    return {
        "system": xyz.stem,
        "functional": xc,
        "basis": basis,
        "fragment_a_atoms": frags["a"],
        "targets": target,
        "state_a": {"E": a["E"], "lambda": a["lam"], "N": a["N"]},
        "state_b": {"E": b["E"], "lambda": b["lam"], "N": b["N"]},
        "s_ab": float(sab),
        "h_ab_hartree": float(h_ab),
        "abs_h_ab_meV": float(abs(h_ab) * HA2MEV),
        "mutant_abs_h_ab_meV": mutants,
        "provenance": common.provenance(
            code="PySCF (independent Becke cDFT + Wu-Van Voorhis, this script)",
            version=pyscf.__version__,
            keywords={
                "xc": xc,
                "charge": 1,
                "multiplicity": 2,
                "conv_tol": 1e-11,
                "multiplier_search": "Wu-Van Voorhis: lambda re-solved (brentq, xtol 1e-12) on every iteration's Fock by aufbau occupation of F + lambda W; CDIIS (12) on the constrained Fock; minao guess; converged |dE| < 1e-10, |dD| < 1e-7, |FDS-SDF| < 1e-6",
            },
            basis_name=basis,
            xyz_path=xyz,
            coords_bohr=[[c * common.ANGSTROM_TO_BOHR for c in r] for r in coords],
            symbols=symbols,
            grid={"pyscf_grid_level": grid_level, "n_points": int(len(grids.weights))},
            generator="scripts/validation/gen_cdft_hab11.py",
            extra={"wall_s": time.time() - t0},
        ),
    }


def main() -> int:
    write_dimers()
    lit = literature_reference()
    out = common.REF_DIR / ROW / "hab11_reference.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lit, indent=2) + "\n")
    print("wrote", out.relative_to(common.ROOT))
    if "--no-pyscf" not in sys.argv:
        ref = pyscf_coupling(
            MOL_DIR / "ethylene_d4.00.xyz", 6, "def2-svp", "HYB_GGA_XC_PBE50"
        )
        p = common.write_reference(ROW, "ethylene_d4.00", "def2-svp", ref)
        print(
            "wrote",
            p.relative_to(common.ROOT),
            f"|H_ab| = {ref['abs_h_ab_meV']:.4f} meV",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
