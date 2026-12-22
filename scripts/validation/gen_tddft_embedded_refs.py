#!/usr/bin/env python3
"""PySCF references for ferric's TDA / TDDFT in a field of fixed classical charges.

Output: testdata/reference/validation/tddft_embedded/<mol>_6-31g.json, read by
crates/ferric-tddft/tests/validation_tddft_embedded.rs and
crates/ferric-python/tests/test_tddft_point_charges.py.

WHAT IS UNDER TEST
------------------
Fixed point charges (and Gaussian-smeared charges) are a one-electron
operator. They enter the reference SCF's core Hamiltonian, and through the
converged orbitals and orbital energies they move the excitation energies.
They do not enter the response kernel: A and B contain only orbital-energy
differences, (ia|jb), exchange and f_xc, none of which depends on h_core. The
reference here is therefore PySCF `qmmm.mm_charge` wrapped around the same
reference SCF as the vacuum generators, followed by the unchanged
`tdscf.rhf.get_ab` / `tdscf.uhf.get_ab`. If ferric left a charge term out of
its SCF, or added one to its response, it would not match.

WHAT IS MATCHED TO FERRIC, AND HOW
----------------------------------
Everything gen_tddft_rsh_refs.py (closed shell) and gen_tddft_open_shell_refs.py
(open shell) match: ferric's bundled basis JSON, RI-JK def2-universal-jkfit
reference SCF, the range-separated SCF exchange fitted as c_sr K[erfc] + c_lr
K[erf], the response (pq|rs) by ferric's
Coulomb- and erf-metric RI over cc-pvdz-ri, and the flat (75, 110) Becke grid
on both sides. The charges add atom-free sites only to h_core: PySCF's grid
stays atom-centred, as ferric's does.

One difference from gen_tddft_open_shell_refs.py: J is fitted over the JK aux
on the UKS route for range-separated functionals too, because ferric's UKS
does so on main (2026-11-26). The exact four-index J of that generator moves
the NH2 CAM-B3LYP energy by 2.7e-5 Ha and the roots by up to 6.7e-5 eV; with
J fitted, PySCF reproduces ferric's vacuum energy to 3.5e-9 Ha.

Charges are stored in Bohr and passed to `mm_charge(..., unit="Bohr")`; the
smeared widths are passed as `radii=` in Bohr (zeta = 1/width^2, ferric's
`SmearedCharge` convention, checked by gen_qmmm.py).

FIELDS (deterministic; regenerating reproduces them bit for bit)
----------------------------------------------------------------
* `tip3p_1`: one TIP3P water (-0.834, +0.417, +0.417) donating an H bond to
  the molecule's most electronegative atom, O...O(N) 2.9 Angstrom, along the
  direction from the molecular centroid through that atom.
* `shell_32w`: 32 TIP3P waters (96 charges, net 0) drawn uniformly in a
  spherical shell around the centroid, every water oxygen at least 2.6
  Angstrom from every QM atom and 2.5 Angstrom from every other oxygen,
  random orientation (numpy default_rng(SEED)).
* `smeared_1`: the `tip3p_1` charges as Gaussians of width 1.0 Bohr.

NEGATIVE CONTROLS (per field, TDA singlets; open shell: TDA)
------------------------------------------------------------
* `vacuum`: the charges dropped from the reference SCF.
* `sign_flipped`: every charge negated.
* `units_confused`: the Bohr coordinates read as Angstrom (scaled by
  1/0.52917721...), what a caller passing Bohr to an Angstrom input sees.

Usage (from the repo root):
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/validation/gen_tddft_embedded_refs.py
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/validation/gen_tddft_embedded_refs.py water
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/validation/gen_tddft_embedded_refs.py water HF,PBE
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import __version__ as PYSCF_VERSION
from pyscf import dft, qmmm, scf, tdscf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_tddft_open_shell_refs import (  # noqa: E402
    full_ab,
    make_mol as make_open_shell_mol,
    s2_reference_formula,
    solve_both,
    spin_overlap,
)
from gen_tddft_refs import (  # noqa: E402
    MOLDIR,
    ROOT,
    SCF_JK_AUX,
    dense_tda,
    ferric_basis,
    read_xyz,
    states,
)
from gen_tddft_rsh_refs import (  # noqa: E402
    BASIS,
    MAIN_GRID,
    MAX_MEMORY_MB,
    NSTATES,
    RESPONSE_AUX,
    RiAo2mo,
    block,
    match_rsh_scf_fit,
    ri_factor_op,
    small_grid_blocks,
    with_ri,
)
from gen_tddft_refs import make_mol  # noqa: E402

OUTDIR = ROOT / "testdata" / "reference" / "validation" / "tddft_embedded"
BOHR_ANGSTROM = 0.52917721092  # ferric_core::units::BOHR_TO_ANGSTROM
SEED = 20261126
TIP3P = {"q_o": -0.834, "q_h": 0.417, "r_oh": 0.9572, "hoh_deg": 104.52}
HBOND_OO = 2.9
SHELL_N_WATERS = 32
SHELL_MIN_QM = 2.6
SHELL_MIN_OO = 2.5
SHELL_THICKNESS = 4.0
SMEAR_WIDTH_BOHR = 1.0

# key -> (xyz under testdata/molecules, multiplicity, fields, functionals).
FUNCTIONALS = {
    "HF": None,
    "PBE": "GGA_X_PBE,GGA_C_PBE",
    "B3LYP": "HYB_GGA_XC_B3LYP",
    "HYB_GGA_XC_CAM_B3LYP": "HYB_GGA_XC_CAM_B3LYP",
}
ALL_FIELDS = ("tip3p_1", "shell_32w", "smeared_1")
MOLECULES = {
    "water": ("water.xyz", 1, ALL_FIELDS, None),
    "formaldehyde": ("h2co.xyz", 1, ALL_FIELDS, None),
    "hba": (
        "validation/4-hydroxybenzaldehyde.xyz",
        1,
        ("tip3p_1", "shell_32w"),
        ("HF", "B3LYP", "HYB_GGA_XC_CAM_B3LYP"),
    ),
    "nh2": ("nh2.xyz", 2, ("tip3p_1", "smeared_1"), None),
}
Z_OF = {"H": 1, "C": 6, "N": 7, "O": 8}


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def tip3p(o, bisector, normal_hint):
    """(q, x, y, z) in Angstrom of a TIP3P water at `o`, H-O-H bisector along
    `bisector`, molecular plane spanned by it and `normal_hint` x bisector."""
    half = np.radians(TIP3P["hoh_deg"]) / 2.0
    b = _unit(bisector)
    n = np.asarray(normal_hint, dtype=float)
    n = _unit(n - n.dot(b) * b)
    t = np.cross(n, b)
    r = TIP3P["r_oh"]
    h1 = o + r * (np.cos(half) * b + np.sin(half) * t)
    h2 = o + r * (np.cos(half) * b - np.sin(half) * t)
    return [
        (TIP3P["q_o"], *o),
        (TIP3P["q_h"], *h1),
        (TIP3P["q_h"], *h2),
    ]


def field_tip3p_1(atoms):
    xyz = np.array([a[1:] for a in atoms])
    centroid = xyz.mean(axis=0)
    zs = [Z_OF[a[0]] for a in atoms]
    acc = int(np.argmax(zs))  # first atom of the highest Z
    d = _unit(xyz[acc] - centroid)
    o = xyz[acc] + HBOND_OO * d
    # One O-H points back at the acceptor: tilt the bisector off -d by half
    # the H-O-H angle so the first H lies on the O...acceptor line.
    half = np.radians(TIP3P["hoh_deg"]) / 2.0
    side = _unit(np.cross(d, [0.3, 0.5, 0.8]))
    bis = np.cos(half) * (-d) - np.sin(half) * side
    return tip3p(o, bis, np.cross(side, d))


def field_shell(atoms, rng):
    xyz = np.array([a[1:] for a in atoms])
    centroid = xyz.mean(axis=0)
    r_in = np.linalg.norm(xyz - centroid, axis=1).max() + SHELL_MIN_QM
    r_out = r_in + SHELL_THICKNESS
    oxygens, charges = [], []
    while len(oxygens) < SHELL_N_WATERS:
        u = rng.normal(size=3)
        r = np.cbrt(rng.uniform(r_in**3, r_out**3))
        o = centroid + r * _unit(u)
        if np.linalg.norm(xyz - o, axis=1).min() < SHELL_MIN_QM:
            continue
        if oxygens and np.linalg.norm(np.array(oxygens) - o, axis=1).min() < (
            SHELL_MIN_OO
        ):
            continue
        oxygens.append(o)
        charges += tip3p(o, rng.normal(size=3), rng.normal(size=3))
    return charges


def to_bohr(charges_ang):
    return [
        (q, x / BOHR_ANGSTROM, y / BOHR_ANGSTROM, z / BOHR_ANGSTROM)
        for q, x, y, z in charges_ang
    ]


def build_fields(atoms):
    rng = np.random.default_rng(SEED)
    t1 = to_bohr(field_tip3p_1(atoms))
    shell = to_bohr(field_shell(atoms, rng))
    return {
        "tip3p_1": {"charges": t1, "width_bohr": None},
        "shell_32w": {"charges": shell, "width_bohr": None},
        "smeared_1": {"charges": t1, "width_bohr": SMEAR_WIDTH_BOHR},
    }


def variant(field, kind):
    """The field as the named negative control sees it."""
    qs = field["charges"]
    if kind == "sign_flipped":
        qs = [(-q, x, y, z) for q, x, y, z in qs]
    elif kind == "units_confused":
        s = 1.0 / BOHR_ANGSTROM
        qs = [(q, x * s, y * s, z * s) for q, x, y, z in qs]
    else:
        raise ValueError(kind)
    return {"charges": qs, "width_bohr": field["width_bohr"]}


def embed(mf, field):
    """`mf` with the field's charges in h_core (None = vacuum)."""
    if field is None:
        return mf
    arr = np.array(field["charges"])
    kw = {}
    if field["width_bohr"] is not None:
        kw["radii"] = np.full(len(arr), field["width_bohr"])
    return qmmm.mm_charge(mf, arr[:, 1:], arr[:, 0], unit="Bohr", **kw)


def _ks(mf, xc):
    mf.xc = xc
    mf.grids.atom_grid = MAIN_GRID
    mf.grids.prune = None
    mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
    return mf


def run_scf(mol, xc, field, unrestricted):
    """The reference SCF of gen_tddft_rsh_refs.run_scf (closed shell) or
    gen_tddft_open_shell_refs.run_uscf (open shell, J fitted: see the module
    docstring), with the field's charges added to h_core before the density
    fit and the RSH patches."""
    if xc is None:
        mf = scf.UHF(mol) if unrestricted else scf.RHF(mol)
    else:
        mf = _ks(dft.UKS(mol) if unrestricted else dft.RKS(mol), xc)
    mf = embed(mf, field)
    jk_aux = ferric_basis(SCF_JK_AUX, [mol.atom_symbol(i) for i in range(mol.natm)])
    mf = mf.density_fit(auxbasis=jk_aux)
    omega = 0.0
    if xc is not None:
        omega, _alpha, _hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, mol.spin)
        if omega != 0:
            match_rsh_scf_fit(mf, omega)
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 300
    mf.kernel()
    assert mf.converged, f"SCF not converged ({xc}, {'field' if field else 'vacuum'})"
    if field is not None:
        # The charges reached h_core: the one-electron operator differs from
        # the bare molecule's.
        h_bare = scf.hf.get_hcore(mol)
        assert np.abs(mf.get_hcore() - h_bare).max() > 1e-6
    return mf, omega


def coeffs(mf, xc, mol):
    if xc is None:
        return 0.0, 1.0, 1.0
    omega, c_lr, c_sr = mf._numint.rsh_and_hybrid_coeff(mf.xc, mol.spin)
    return float(omega), float(c_lr if omega else c_sr), float(c_sr)


def closed_shell_roots(mf, ri, xc, triplets):
    nocc = int((mf.mo_occ > 0).sum())
    nvir = mf.mo_occ.size - nocc
    small_grid_blocks(mf)
    a_s, b_s = with_ri(tdscf.rhf, ri, lambda: tdscf.rhf.get_ab(mf))
    out = {"nocc": nocc, "nvir": nvir}
    tda, cas = block(mf, a_s, b_s, nocc, nvir, False)
    out["singlet"] = {"tda": tda, "casida": cas}
    if triplets:
        umf = small_grid_blocks(mf.to_uhf() if xc is None else mf.to_uks())
        (a_aa, a_ab, _), (b_aa, b_ab, _) = with_ri(
            tdscf.uhf, ri, lambda: tdscf.uhf.get_ab(umf)
        )
        dev = max(np.abs(a_aa + a_ab - a_s).max(), np.abs(b_aa + b_ab - b_s).max())
        assert dev < 1e-10, f"UKS singlet blocks differ from RHF get_ab by {dev:e}"
        tda_t, cas_t = block(mf, a_aa - a_ab, b_aa - b_ab, nocc, nvir, True)
        out["triplet"] = {"tda": tda_t, "casida": cas_t}
    return out


def closed_shell_tda_ev(mf, ri):
    nocc = int((mf.mo_occ > 0).sum())
    small_grid_blocks(mf)
    a_s, _ = with_ri(tdscf.rhf, ri, lambda: tdscf.rhf.get_ab(mf))
    w, x = dense_tda(a_s)
    return states(mf, w, x, nocc, mf.mo_occ.size - nocc)


def open_shell_roots(mf, ri, mol):
    na, nb = mol.nelec
    small_grid_blocks(mf)
    a_blk, b_blk = with_ri(tdscf.uhf, ri, lambda: tdscf.uhf.get_ab(mf))
    a, b, da = full_ab(a_blk, b_blk)
    o = spin_overlap(mf)
    tda, cas = solve_both(mf, a, b, na, nb, o, False, True)
    s2_ref = float(s2_reference_formula(o, na, nb))
    return {
        "n_alpha": int(na),
        "n_beta": int(nb),
        "dim_alpha": int(da),
        "s2_reference": s2_ref,
        "tda": tda,
        "casida": cas,
    }


def short(v, n=5):
    return [round(x, 4) for x in v[:n]]


def run_case(mol_key, only=None):
    fname, mult, fields_used, subset = MOLECULES[mol_key]
    names = [n for n in FUNCTIONALS if subset is None or n in subset]
    if only is not None:
        names = [n for n in names if n in only]
    atoms = read_xyz(MOLDIR / fname)
    unrestricted = mult > 1
    mol = make_open_shell_mol(atoms, mult) if unrestricted else make_mol(atoms, BASIS)
    mol.max_memory = MAX_MEMORY_MB
    b_coul = ri_factor_op(mol, RESPONSE_AUX, 0.0)
    fields = {k: v for k, v in build_fields(atoms).items() if k in fields_used}
    rec = {
        "molecule": mol_key,
        "xyz": f"testdata/molecules/{fname}",
        "multiplicity": mult,
        "basis": BASIS,
        "response_aux": RESPONSE_AUX,
        "scf_jk_aux": SCF_JK_AUX,
        "grid": {"atom_grid": list(MAIN_GRID), "prune": None, "radii_adjust": "becke"},
        "nstates": NSTATES,
        "pyscf_version": PYSCF_VERSION,
        "generator": "scripts/validation/gen_tddft_embedded_refs.py",
        "note": "pyscf.qmmm.mm_charge(unit='Bohr'; radii= for smeared) around the "
        "vacuum generators' reference SCF, then the unchanged get_ab; dense TDA / "
        "Casida; response (pq|rs) by ferric's Coulomb- and erf-metric RI over "
        "response_aux; flat (75,110) grid; charges as (q, x, y, z) in Bohr",
        "fields": {
            k: {
                "charges": [list(c) for c in v["charges"]],
                "width_bohr": v["width_bohr"],
                "net_charge": float(sum(c[0] for c in v["charges"])),
            }
            for k, v in fields.items()
        },
        "cases": {},
    }
    for name in names:
        xc = FUNCTIONALS[name]
        print(f"  {mol_key}/{BASIS}/{name}", file=sys.stderr)
        mf0, omega = run_scf(mol, xc, None, unrestricted)
        b_erf = {omega: ri_factor_op(mol, RESPONSE_AUX, omega)} if omega else {}
        ri = RiAo2mo(b_coul, b_erf)
        omega, c_lr, c_sr = coeffs(mf0, xc, mol)

        def tda_ev(mf):
            if unrestricted:
                return open_shell_roots(mf, ri, mol)["tda"]["omega_ev"]
            return closed_shell_tda_ev(mf, ri)["omega_ev"]

        vacuum_ev = tda_ev(mf0)
        case = {
            "xc_pyscf": xc,
            "c_sr": c_sr,
            "c_lr": c_lr,
            "omega": omega,
            "e_scf_vacuum": float(mf0.e_tot),
            "fields": {},
        }
        for fkey, field in fields.items():
            mf, _ = run_scf(mol, xc, field, unrestricted)
            if unrestricted:
                roots = open_shell_roots(mf, ri, mol)
                truth = roots["tda"]["omega_ev"]
            else:
                roots = closed_shell_roots(mf, ri, xc, triplets=True)
                truth = roots["singlet"]["tda"]["omega_ev"]
            controls = {"vacuum": {"omega_ev": vacuum_ev}}
            for kind in ("sign_flipped", "units_confused"):
                mfc, _ = run_scf(mol, xc, variant(field, kind), unrestricted)
                controls[kind] = {"omega_ev": tda_ev(mfc)}
            case["fields"][fkey] = {
                "e_scf": float(mf.e_tot),
                **roots,
                "controls": controls,
            }
            shifts = [t - v for t, v in zip(truth, vacuum_ev)]
            print(
                f"    {fkey}: TDA {short(truth)}\n"
                f"      shift vs vacuum {short(shifts)}\n"
                + "".join(
                    f"      {k}: {short(c['omega_ev'])}\n" for k, c in controls.items()
                ),
                file=sys.stderr,
            )
        rec["cases"][name] = case
    return rec


def main(argv):
    mols = [argv[1]] if len(argv) > 1 else list(MOLECULES)
    only = argv[2].split(",") if len(argv) > 2 else None
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for m in mols:
        rec = run_case(m, only)
        path = OUTDIR / f"{m}_{BASIS}.json"
        if only is not None and path.exists():
            old = json.loads(path.read_text())
            old["cases"].update(rec["cases"])
            rec = old
        path.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv)
