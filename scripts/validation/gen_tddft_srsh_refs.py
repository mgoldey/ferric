#!/usr/bin/env python3
"""PySCF references for the SRSH-PBE matrix: bases, charge and spin states,
heavier atoms, chromophores and the (alpha, eps, omega) box.

Output: testdata/reference/validation/tddft_srsh/<mol>_<basis>.json, read by
crates/ferric-tddft/tests/validation_tddft_pcm.rs (`srsh_matrix!`). The
6-31G anchor at one parameter point is gen_tddft_pcm_refs.py; this file
widens it. The pre-registered matrix and bars are in
book/src/19-tddft/08-srsh.md#srsh-validation.

THE FUNCTIONAL
--------------
SRSH-PBE(alpha, beta, omega): SR exact exchange alpha, LR exact exchange
alpha + beta (= 1/eps), HJS omega-PBE split, PBE correlation. PySCF gets it
assembled from its parts (gen_tddft_pcm_refs.srsh_pyscf), so the reference
never goes through libxc's CAM_PBEH external-parameter code.

TWO ROUTES
----------
dense   gen_tddft_pcm_refs.py's construction: PySCF get_ab with the response
        (pq|rs) by ferric's RI factorisation over cc-pvdz-ri, plus the PCM
        block L^T Q_sym L from PySCF's own K, R and tessera integrals; dense
        TDA / Casida. Small molecules.
native  PySCF's own TDA / TDDFT (TDSCFWithSolvent) Davidson on the
        density-fitted PCM SCF, for chromophores where dense get_ab with the
        f_xc block is too costly. The response aux is def2-universal-jkfit on
        both sides (ferric's `dfbs`; PySCF's with_df), and the SCF's erfc+erf
        K patch (match_rsh_scf_fit) is removed before the response, so PySCF's
        response exchange is c_sr K[1/r] + (c_lr - c_sr) K[erf], ferric's
        response form. NSTATES_NATIVE roots requested; the Rust test compares
        the lowest five by index. Paths (cost): singlet TDA and Casida in
        gas and nonequilibrium PCM, equilibrium TDA, triplet TDA (gas, neq).

Both routes: ferric's bundled basis JSON, RI-JK def2-universal-jkfit SCF with
the RSH exchange fit matched, flat (75, 110) grid, PySCF's IEF-PCM cavity
stored and injected (water, eps = 78.4, eps_inf = 1.3328^2; the functional's
eps is independent of the solvent's).

Usage (from the repo root):
    OPENBLAS_NUM_THREADS=1 python scripts/validation/gen_tddft_srsh_refs.py            # all
    OPENBLAS_NUM_THREADS=1 python scripts/validation/gen_tddft_srsh_refs.py formaldehyde_aug-cc-pvdz
    OPENBLAS_NUM_THREADS=1 python scripts/validation/gen_tddft_srsh_refs.py formaldehyde_aug-cc-pvdz A,C1
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from pyscf import __version__ as PYSCF_VERSION
from pyscf.dft import libxc as pyscf_libxc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_tddft_refs  # noqa: E402

for _sym, _z in (("F", "9"), ("S", "16"), ("Cl", "17"), ("Br", "35")):
    gen_tddft_refs.Z.setdefault(_sym, _z)

from gen_tddft_pcm_refs import (  # noqa: E402
    EPS,
    EPS_OPTICAL,
    LEBEDEV_ORDER,
    VDW_SCALE,
    cavity_record,
    make_mol,
    mo_pairs,
    pcm_block,
    roots,
    run_scf,
    solvent,
    srsh_pyscf,
    tda_singlet_ev,
)
from gen_tddft_refs import HARTREE2EV, MOLDIR, ROOT, SCF_JK_AUX, ferric_basis, read_xyz  # noqa: E402
from gen_tddft_rsh_refs import RiAo2mo, ri_factor_op  # noqa: E402

OUTDIR = ROOT / "testdata" / "reference" / "validation" / "tddft_srsh"
DENSE_AUX = "cc-pvdz-ri"
NATIVE_AUX = SCF_JK_AUX
NSTATES_NATIVE = 6
NATIVE_CONV_TOL = 1e-10
NATIVE_MAX_MEMORY_MB = 24000
NATIVE_MAX_CYCLE = 40

# key -> (alpha, "eps" | "beta", value, omega). See the module docstring of
# validation_tddft_pcm.rs (SRSH matrix) for what each point probes.
POINTS = {
    "A": (0.35, "eps", 37.5, 0.192),
    "C1": (0.0, "eps", 1.0, 0.1),
    "C2": (0.0, "eps", 1.0, 0.4),
    "C3": (0.0, "eps", 78.4, 0.1),
    "C4": (0.0, "eps", 78.4, 0.4),
    "C5": (0.5, "eps", 1.0, 0.1),
    "C6": (0.5, "eps", 1.0, 0.4),
    "C7": (0.5, "eps", 78.4, 0.1),
    "C8": (0.5, "eps", 78.4, 0.4),
    "E1": (0.2, "eps", 2.0, 0.2),
    "E2": (0.35, "eps", 2.0, 0.1),
    "E3": (0.2, "eps", 37.5, 0.4),
    "B0": (0.35, "beta", 0.0, 0.2),
    # alpha + beta = 0 (c_lr = 0, the eps -> infinity edge). libxc's
    # HYB_GGA_XC_HJS_PBE has these coefficients but not this semilocal part.
    "S0": (0.25, "beta", -0.25, 0.11),
    "P": (0.35, "eps", 37.22, 0.18),
}


def point_name(key):
    """ferric's name for a point (the string the Rust test passes) and beta,
    in ferric's floating-point order (beta = 1/eps - alpha)."""
    alpha, kind, val, omega = POINTS[key]
    if kind == "eps":
        return (
            f"SRSH-PBE(alpha={alpha!r}, eps={val!r}, omega={omega!r})",
            1.0 / val - alpha,
        )
    return f"SRSH-PBE(alpha={alpha!r}, beta={val!r}, omega={omega!r})", val


# stem -> dict(xyz, charge, mult, basis, route, points, triplets, controls)
CASES = {
    "formaldehyde_aug-cc-pvdz": dict(
        xyz="h2co.xyz",
        charge=0,
        mult=1,
        basis="aug-cc-pvdz",
        route="dense",
        points=[
            "A",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "C6",
            "C7",
            "C8",
            "E1",
            "E2",
            "E3",
            "B0",
            "S0",
        ],
    ),
    "methaniminium_aug-cc-pvdz": dict(
        xyz="validation/methaniminium.xyz",
        charge=1,
        mult=1,
        basis="aug-cc-pvdz",
        route="dense",
        points=["A", "C2", "C7"],
    ),
    "o2_aug-cc-pvdz": dict(
        xyz="o2.xyz",
        charge=0,
        mult=3,
        basis="aug-cc-pvdz",
        route="dense",
        points=["A", "C1", "C8"],
    ),
    "thiophene_def2-tzvp": dict(
        xyz="validation/thiophene.xyz",
        charge=0,
        mult=1,
        basis="def2-tzvp",
        route="dense",
        points=["A", "C4", "C5"],
    ),
    "chlorobenzene_def2-svpd": dict(
        xyz="validation/chlorobenzene.xyz",
        charge=0,
        mult=1,
        basis="def2-svpd",
        route="dense",
        points=["A", "C3", "C6"],
    ),
    "thiophene_cation_def2-svpd": dict(
        xyz="validation/thiophene.xyz",
        charge=1,
        mult=2,
        basis="def2-svpd",
        route="dense",
        points=["A", "E1"],
    ),
    "ch3br_def2-tzvp": dict(
        xyz="ch3br.xyz",
        charge=0,
        mult=1,
        basis="def2-tzvp",
        route="dense",
        points=["A", "E3"],
    ),
    # Native-route check on a small molecule (also covered by the dense route).
    "formaldehyde_native_def2-svpd": dict(
        xyz="h2co.xyz",
        charge=0,
        mult=1,
        basis="def2-svpd",
        route="native",
        points=["A"],
    ),
    "azobenzene_def2-svpd": dict(
        xyz="validation/trans_azobenzene.xyz",
        charge=0,
        mult=1,
        basis="def2-svpd",
        route="native",
        points=["A"],
    ),
    "aminonitroazobenzene_def2-svpd": dict(
        xyz="validation/aminonitroazobenzene.xyz",
        charge=0,
        mult=1,
        basis="def2-svpd",
        route="native",
        points=["P"],
    ),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------
# native route
# ----------------------------------------------------------------------------


def unpatch_response_k(mf):
    """Drop match_rsh_scf_fit's instance get_jk so the response uses PySCF's
    DF K[1/r] for the full-range part (ferric's response form)."""
    mf.__dict__.pop("get_jk", None)
    return mf


def native_solve(
    mf, kind, unrestricted, equilibrium=None, singlet=True, vacuum_kernel=False
):
    """PySCF Davidson roots. equilibrium=None: no solvent response (a vacuum
    SCF, or with vacuum_kernel the PCM orbitals with the kernel term off)."""
    if vacuum_kernel:
        mf = mf.undo_solvent()
    if equilibrium is None:
        td = mf.TDA() if kind == "tda" else mf.TDDFT()
    else:
        td = (mf.TDA if kind == "tda" else mf.TDDFT)(equilibrium_solvation=equilibrium)
    if not unrestricted:
        td.singlet = singlet
    td.nstates = NSTATES_NATIVE
    td.conv_tol = NATIVE_CONV_TOL
    # PySCF's `converged` flag stalls on the residual (|r| ~ 1e-7 after the
    # eigenvalues have settled to 1e-14 Ha; also for B3LYP / CAM-B3LYP on DF
    # references), so the cycle count is capped and the last eigenvalue
    # flags are recorded; ferric's independently converged Davidson is the
    # check (an unsettled root would show as a deviation).
    td.max_cycle = NATIVE_MAX_CYCLE
    td.verbose = int(os.environ.get("SRSH_REF_VERBOSE", "0"))
    t0 = time.time()
    w, _ = td.kernel()
    log(
        f"      native {kind} eq={equilibrium} singlet={singlet}: {time.time() - t0:.0f} s"
    )
    conv = np.atleast_1d(td.converged)
    rec = {
        "omega_ev": [float(x * HARTREE2EV) for x in w],
        "omega_ha": [float(x) for x in w],
    }
    rec["davidson_converged_flags"] = [bool(c) for c in conv]
    if singlet or unrestricted:
        rec["osc"] = [float(x) for x in td.oscillator_strength(gauge="length")]
    else:
        rec["osc"] = [0.0] * len(w)
    if kind == "casida":
        rec["unstable"] = False
    return rec


def native_block(
    mf, unrestricted, equilibrium, triplets, casida=True, triplet_casida=False
):
    """Singlet TDA (and Casida when `casida`), RKS triplet TDA (and Casida
    when `triplet_casida`). The chromophores run a reduced set for cost."""
    out = {"tda": native_solve(mf, "tda", unrestricted, equilibrium)}
    if casida:
        out["casida"] = native_solve(mf, "casida", unrestricted, equilibrium)
    if unrestricted:
        return out
    blk = {"singlet": out}
    if triplets:
        blk["triplet"] = {
            "tda": native_solve(mf, "tda", False, equilibrium, singlet=False)
        }
        if triplet_casida:
            blk["triplet"]["casida"] = native_solve(
                mf, "casida", False, equilibrium, singlet=False
            )
    return blk


# ----------------------------------------------------------------------------


def run_point(spec, mol, cav, key, b_coul, controls):
    name, beta = point_name(key)
    alpha, _, _, omega = POINTS[key]
    xc = srsh_pyscf(alpha, beta, omega)
    unrestricted = spec["mult"] > 1
    native = spec["route"] == "native"
    triplets = not unrestricted
    log(f"  {key} = {name}  [{spec['route']}]")
    mf_vac = run_scf(mol, xc, None, unrestricted)
    om = float(mf_vac._numint.rsh_and_hybrid_coeff(xc, mol.spin)[0])
    assert abs(om - omega) < 1e-15, (om, omega)
    mf = run_scf(mol, xc, EPS, unrestricted)
    case = {
        "point": key,
        "alpha": alpha,
        "beta": beta,
        "omega": omega,
        "xc_pyscf": xc,
        "n_tesserae": cav["n_tesserae"],
        "e_scf_vacuum": float(mf_vac.e_tot),
        "e_scf_pcm": float(mf.e_tot),
        "e_pcm": float(mf.with_solvent.e),
    }
    if native:
        unpatch_response_k(mf_vac)
        unpatch_response_k(mf)
        case["vacuum"] = native_block(mf_vac, unrestricted, None, triplets)
        log(
            f"    vacuum TDA {[round(x, 4) for x in tda_singlet_ev(case['vacuum'], unrestricted)[:5]]}"
        )
        case["nonequilibrium"] = native_block(mf, unrestricted, False, triplets)
        case["equilibrium"] = native_block(mf, unrestricted, True, False, casida=False)
        log("    PCM done")
        return name, case
    ri = RiAo2mo(b_coul, {omega: ri_factor_op(mol, DENSE_AUX, omega)})
    case["vacuum"] = roots(mf_vac, ri, None, mol, unrestricted, triplets)
    pairs = mo_pairs(mf, unrestricted)
    m_neq, ntess, dev_neq = pcm_block(mol, EPS_OPTICAL, pairs, cav)
    m_eq, _, dev_eq = pcm_block(mol, EPS, pairs, cav)
    case["bdotx_check_max_dev"] = max(dev_neq, dev_eq)
    case["nonequilibrium"] = roots(mf, ri, m_neq, mol, unrestricted, triplets)
    case["equilibrium"] = roots(mf, ri, m_eq, mol, unrestricted, False)
    if controls:
        no_resp = roots(mf, ri, None, mol, unrestricted, False)
        mf_sw = run_scf(mol, xc, EPS_OPTICAL, unrestricted)
        m_sw, _, _ = pcm_block(mol, EPS, mo_pairs(mf_sw, unrestricted), cav)
        swapped = roots(mf_sw, ri, m_sw, mol, unrestricted, False)
        case["controls"] = {
            "no_response": {"omega_ev": tda_singlet_ev(no_resp, unrestricted)},
            "swapped": {
                "omega_ev": tda_singlet_ev(swapped, unrestricted),
                "e_scf": float(mf_sw.e_tot),
            },
        }
    t_vac = tda_singlet_ev(case["vacuum"], unrestricted)
    t_neq = tda_singlet_ev(case["nonequilibrium"], unrestricted)
    log(
        f"    vacuum TDA {[round(x, 4) for x in t_vac[:5]]}\n"
        f"    neq shift  {[round(a - b, 4) for a, b in zip(t_neq[:5], t_vac[:5])]}"
    )
    return name, case


def run_stem(stem, only=None):
    spec = CASES[stem]
    atoms = read_xyz(MOLDIR / spec["xyz"])
    unrestricted = spec["mult"] > 1
    basis = ferric_basis(spec["basis"], [a[0] for a in atoms])
    mol = make_mol(atoms, spec["charge"], spec["mult"], basis=basis)
    native = spec["route"] == "native"
    if native:
        mol.max_memory = NATIVE_MAX_MEMORY_MB  # keep the DF tensors in core
    aux = NATIVE_AUX if native else DENSE_AUX
    log(
        f"{stem}: nao {mol.nao}, nelec {mol.nelec}, route {spec['route']}, response aux {aux}"
    )
    cav = cavity_record(solvent(mol, EPS))
    b_coul = None if native else ri_factor_op(mol, DENSE_AUX, 0.0)
    rec = {
        "molecule": stem,
        "xyz": f"testdata/molecules/{spec['xyz']}",
        "charge": spec["charge"],
        "multiplicity": spec["mult"],
        "basis": spec["basis"],
        "route": spec["route"],
        "response_aux": aux,
        "scf_jk_aux": SCF_JK_AUX,
        "grid": {"atom_grid": [75, 110], "prune": None, "radii_adjust": "becke"},
        "nstates": NSTATES_NATIVE,
        "pyscf_version": PYSCF_VERSION,
        # GGA_X_HJS_PBE differs between libxc releases at small reduced
        # gradient (the s-expansion switch moved between 7.0 and 7.1), by up
        # to 1e-4 relative in f_xc: the Rust test reports a mismatch.
        "libxc_version": pyscf_libxc.libxc_version(),
        "generator": "scripts/validation/gen_tddft_srsh_refs.py",
        "pcm": {
            "method": "IEF-PCM",
            "eps": EPS,
            "eps_optical": EPS_OPTICAL,
            "lebedev_order": LEBEDEV_ORDER,
            "vdw_scale": VDW_SCALE,
            "radii": "pyscf modified_Bondi",
            "probe": "gaussian (fakemol_for_charges, expnt = charge_exp^2)",
        },
        "cavity": cav,
        "cases": {},
    }
    points = (
        spec["points"] if only is None else [p for p in spec["points"] if p in only]
    )
    for i, key in enumerate(points):
        t0 = time.time()
        controls = (not native) and key == spec["points"][0]
        name, case = run_point(spec, mol, cav, key, b_coul, controls)
        case["seconds"] = round(time.time() - t0, 1)
        rec["cases"][name] = case
        log(f"    {key}: {case['seconds']} s")
    return rec


def main(argv):
    stems = [argv[1]] if len(argv) > 1 else list(CASES)
    only = argv[2].split(",") if len(argv) > 2 else None
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        rec = run_stem(stem, only)
        path = OUTDIR / f"{stem}.json"
        if only is not None and path.exists():
            old = json.loads(path.read_text())
            old["cases"].update(rec["cases"])
            rec = old
        path.write_text(json.dumps(rec, indent=1) + "\n")
        log(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv)
