#!/usr/bin/env python3
"""PySCF references for ferric's TDA / TDDFT with IEF-PCM implicit solvation.

Output: testdata/reference/validation/tddft_pcm/<mol>_6-31g.json, read by
crates/ferric-tddft/tests/validation_tddft_pcm.rs and
crates/ferric-python/tests/test_tddft_pcm.py.

WHAT IS UNDER TEST
------------------
Linear-response IEF-PCM (book/src/19-tddft/07-pcm.md#pcm-kernel). The
reference SCF carries the ground-state reaction field at the static
dielectric eps. The response adds the solvent polarisation induced by the
transition density, the term L^T Q_sym L, to A and B where the Coulomb term
sits (factor 2 for RKS singlets, 0 for RKS triplets, the spin-summed density
for UHF/UKS). Q_sym is built at the optical eps_inf (nonequilibrium, the
default) or at eps (equilibrium). This is PySCF's `TDSCFWithSolvent`
(pyscf/solvent/_attach_solvent.py, `gen_response` / `pcm._B_dot_x`), whose
`get_ab` raises NotImplementedError; so the reference here is

    A, B = tdscf.{rhf,uhf}.get_ab(mf_pcm)      (vacuum kernel on the solvated
                                                orbitals, PCM-blind)
    A += c * L^T Q_sym L,  B += c * L^T Q_sym L

with L[k, ia] = (C_i^T <mu|erf(xi_k r)/r|nu> C_a) from PySCF's int3c2e over
`fakemol_for_charges` (the integrals `pcm._get_v` uses) and Q_sym =
(K^-1 R + (K^-1 R)^T) / 2 from PySCF's own K and R at the response
dielectric. Two checks tie that construction to PySCF's own code path:

* every case: L^T Q_sym L applied to 24 pseudo-random ia columns equals
  `pcm._B_dot_x` of the matching AO transition densities (to 1e-10);
* formaldehyde (RHF, B3LYP) and NH2 (UHF): the dense roots of
  get_ab + PCM block on an exact-integral PCM SCF equal PySCF's own
  `mf.TDA()/mf.TDDFT(equilibrium_solvation=...)` Davidson roots (to 1e-6 eV),
  nonequilibrium and equilibrium. Each PySCF root must be one of the dense
  roots and the lowest three must agree in order (PySCF's Davidson skips the
  fifth NH2 UHF root, 10.954 eV, and returns the sixth).

WHAT IS MATCHED TO FERRIC, AND HOW
----------------------------------
Everything gen_tddft_embedded_refs.py matches (bundled basis JSON, RI-JK
def2-universal-jkfit reference SCF, RSH exchange fitted as c_sr K[erfc] +
c_lr K[erf], J fitted on every route, response (pq|rs) by ferric's Coulomb-
and erf-metric RI over cc-pvdz-ri, flat (75, 110) Becke grid). The solvent:
PySCF IEF-PCM, lebedev_order 17 (110 points per sphere), vdw_scale 1.2 on
PySCF's modified Bondi radii, SWIG switching, Gaussian-smeared tessera charges.
PySCF's cavity (positions, normals, areas, sphere radii, charge exponents,
switching values) is stored, and the Rust test injects it through
`PcmConfig::cavity` with `ProbeKind::GaussianSmeared` and
`SdKind::GaussianSmeared`: the solver, the S/D matrices and the probe are then
the same model on both sides. eps = 78.4 (ferric's "water") and eps_inf =
1.3328^2 (ferric's water n_D squared; PySCF's own table gives the same n).

ferric's own cavity (its default `solvent="water"` run: 110 points, point
probes) differs; the Rust test compares its solvent shift (solvated minus
vacuum, each code against its own vacuum) to PySCF's with a looser bar and
prints both.

CASES AND CONTROLS
------------------
Per functional: `vacuum` (vacuum SCF, vacuum kernel), `nonequilibrium`,
`equilibrium` (TDA and Casida singlets; RKS triplets for nonequilibrium,
which have no PCM kernel term but solvated orbitals), and, TDA singlets,
the negative controls
* `no_response`: the PCM SCF with the PCM kernel term dropped;
* `swapped`: the dielectrics swapped (SCF at eps_inf, kernel at eps).
The equilibrium roots are also the control "kernel at the static eps" for the
nonequilibrium anchor.

Molecules: formaldehyde (neutral, polar; HF, PBE, B3LYP, CAM-B3LYP),
4-formylphenolate (anion; HF, B3LYP, CAM-B3LYP), NH2 (UHF/UKS; HF, PBE,
CAM-B3LYP), the DFHBI phenolate (anion, 27 atoms; B3LYP, CAM-B3LYP, singlets).

Usage (from the repo root; minutes for the small molecules, DFHBI ~30 min):
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/validation/gen_tddft_pcm_refs.py
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/validation/gen_tddft_pcm_refs.py formaldehyde
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python scripts/validation/gen_tddft_pcm_refs.py formaldehyde HF,PBE
"""

import json
import sys
from pathlib import Path

import numpy as np
from pyscf import __version__ as PYSCF_VERSION
from pyscf import df, dft, gto, scf, tdscf
from pyscf.solvent import pcm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_tddft_refs  # noqa: E402
from gen_tddft_open_shell_refs import (  # noqa: E402
    full_ab,
    s2_reference_formula,
    solve_both,
    spin_overlap,
)
from gen_tddft_refs import (  # noqa: E402
    HARTREE2EV,
    MOLDIR,
    ROOT,
    SCF_JK_AUX,
    ferric_basis,
    read_xyz,
)
from gen_tddft_rsh_refs import (  # noqa: E402
    BASIS,
    MAIN_GRID,
    MAX_MEMORY_MB,
    RESPONSE_AUX,
    RiAo2mo,
    block,
    match_rsh_scf_fit,
    ri_factor_op,
    small_grid_blocks,
    with_ri,
)

# The basis loader's element table; F for the DFHBI difluorophenolate.
gen_tddft_refs.Z.setdefault("F", "9")

OUTDIR = ROOT / "testdata" / "reference" / "validation" / "tddft_pcm"
EPS = 78.4  # ferric_pcm::NAMED_SOLVENTS "water"
EPS_OPTICAL = 1.3328**2  # ferric_pcm::NAMED_SOLVENT_REFRACTIVE_INDEX "water", squared
LEBEDEV_ORDER = 17  # 110 points per sphere
VDW_SCALE = 1.2
NSTATES = 10
N_BDOTX_CHECK = 24
NATIVE_TOL_EV = 1e-6
BDOTX_TOL = 1e-10

# Screened range-separated hybrid (book/src/19-tddft/08-srsh.md): ferric's
# parameterised name resolves to libxc HYB_GGA_XC_CAM_PBEH with external
# parameters; PySCF gets the same functional assembled from its pieces,
# RSH(c_lr; c_sr - c_lr; omega) + (1 - c_lr) PBE_x + beta HJS-PBE_x^SR(omega)
# + PBE_c, so the reference does not go through libxc's CAM_PBEH ext-param
# code at all. alpha = 0.35, alpha + beta = 1/37.5, omega = 0.192 is
# PMC13671178's SRSH-PCM setting for cis-azobenzene in acetonitrile.
SRSH_ALPHA = 0.35
SRSH_EPS = 37.5
SRSH_OMEGA = 0.192
SRSH_DBETA = 0.05  # the beta_shift control: beta + 0.05, everything else equal
SRSH = "SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)"


def srsh_beta(alpha, eps):
    """beta = 1/eps - alpha, in the same floating-point order as ferric."""
    return 1.0 / eps - alpha


def srsh_name(alpha, beta, omega):
    return f"SRSH-PBE(alpha={alpha!r}, beta={beta!r}, omega={omega!r})"


def srsh_pyscf(alpha, beta, omega):
    """PySCF xc string of SRSH-PBE (alpha SR, alpha + beta LR exact exchange).
    `+-` because PySCF's parser mangles `X_PBE-0.3` (its dash-name table)."""
    lr = alpha + beta
    return (
        f"RSH({lr!r};{-beta!r};{omega!r})+{1.0 - lr!r}*GGA_X_PBE"
        f"+{beta!r}*GGA_X_HJS_PBE,GGA_C_PBE"
    )


SRSH_BETA = srsh_beta(SRSH_ALPHA, SRSH_EPS)
SRSH_SHIFTED = srsh_name(SRSH_ALPHA, SRSH_BETA + SRSH_DBETA, SRSH_OMEGA)

FUNCTIONALS = {
    "HF": None,
    "PBE": "GGA_X_PBE,GGA_C_PBE",
    "B3LYP": "HYB_GGA_XC_B3LYP",
    "HYB_GGA_XC_CAM_B3LYP": "HYB_GGA_XC_CAM_B3LYP",
    SRSH: srsh_pyscf(SRSH_ALPHA, SRSH_BETA, SRSH_OMEGA),
}
# SRSH keys whose reference also stores the beta_shift control.
BETA_SHIFT = {SRSH: srsh_pyscf(SRSH_ALPHA, SRSH_BETA + SRSH_DBETA, SRSH_OMEGA)}
# key -> (xyz under testdata/molecules, charge, multiplicity, functionals,
#         restricted triplets, native PySCF check functionals)
MOLECULES = {
    "formaldehyde": (
        "h2co.xyz",
        0,
        1,
        ("HF", "PBE", "B3LYP", "HYB_GGA_XC_CAM_B3LYP", SRSH),
        True,
        ("HF", "B3LYP", SRSH),
    ),
    "formylphenolate": (
        "validation/4-formylphenolate.xyz",
        -1,
        1,
        ("HF", "B3LYP", "HYB_GGA_XC_CAM_B3LYP", SRSH),
        True,
        (),
    ),
    "nh2": (
        "nh2.xyz",
        0,
        2,
        ("HF", "PBE", "HYB_GGA_XC_CAM_B3LYP", SRSH),
        False,
        ("HF",),
    ),
    "dfhbi": (
        "validation/dfhbi_phenolate.xyz",
        -1,
        1,
        ("B3LYP", "HYB_GGA_XC_CAM_B3LYP"),
        False,
        (),
    ),
}


def make_mol(atoms, charge, mult, basis=None):
    mol = gto.M(
        atom=[[a[0], a[1:]] for a in atoms],
        basis=basis or ferric_basis(BASIS, [a[0] for a in atoms]),
        unit="Angstrom",
        charge=charge,
        spin=mult - 1,
        cart=False,
        verbose=0,
    )
    mol.max_memory = MAX_MEMORY_MB
    return mol


def solvent(mol, eps):
    s = pcm.PCM(mol)
    s.method = "IEF-PCM"
    s.eps = eps
    s.lebedev_order = LEBEDEV_ORDER
    s.vdw_scale = VDW_SCALE
    s.verbose = 0
    s.build()
    return s


def cavity_record(s):
    surf = s.surface
    area = surf["weights"] * surf["R_vdw"] ** 2 * surf["switch_fun"]
    assert np.allclose(area, surf["area"], atol=0, rtol=1e-14)
    fl = lambda a: [float(x) for x in a]  # noqa: E731
    return {
        "n_tesserae": int(len(surf["area"])),
        "atom_slices": [[int(a), int(b)] for a, b in surf["gslice_by_atom"]],
        "position": [fl(p) for p in surf["grid_coords"]],
        "normal": [fl(n) for n in surf["norm_vec"]],
        "area": fl(surf["area"]),
        "sphere_radius": fl(surf["R_vdw"]),
        "charge_exp": fl(surf["charge_exp"]),
        "switch_fun": fl(surf["switch_fun"]),
    }


def _ks(mf, xc):
    mf.xc = xc
    mf.grids.atom_grid = MAIN_GRID
    mf.grids.prune = None
    mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust
    return mf


def run_scf(mol, xc, eps, unrestricted, fit=True):
    """gen_tddft_embedded_refs.run_scf with IEF-PCM at `eps` (None: vacuum)
    wrapped around the density-fitted (and RSH-patched) SCF. `fit=False`
    keeps exact integrals (the native-PySCF check)."""
    if xc is None:
        mf = scf.UHF(mol) if unrestricted else scf.RHF(mol)
    else:
        mf = _ks(dft.UKS(mol) if unrestricted else dft.RKS(mol), xc)
    if fit:
        jk_aux = ferric_basis(SCF_JK_AUX, [mol.atom_symbol(i) for i in range(mol.natm)])
        mf = mf.density_fit(auxbasis=jk_aux)
        if xc is not None:
            omega, _alpha, _hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, mol.spin)
            if omega != 0:
                match_rsh_scf_fit(mf, omega)
    if eps is not None:
        mf = mf.PCM()
        ws = mf.with_solvent
        ws.method = "IEF-PCM"
        ws.eps = eps
        ws.eps_optical = EPS_OPTICAL
        ws.lebedev_order = LEBEDEV_ORDER
        ws.vdw_scale = VDW_SCALE
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 300
    mf.verbose = 0
    mf.kernel()
    assert mf.converged, f"SCF not converged ({xc}, eps={eps})"
    return mf


def mo_pairs(mf, unrestricted):
    """[(C_occ, C_vir)] per spin."""
    if unrestricted:
        out = []
        for c, occ in zip(mf.mo_coeff, mf.mo_occ):
            out.append((c[:, occ > 0], c[:, occ == 0]))
        return out
    occ = mf.mo_occ > 0
    return [(mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ])]


def tessera_ov(s, pairs):
    """L_sigma[k, ia] over PySCF's fakemol int3c2e (the `_get_v` integrals)."""
    mol = s.mol
    surf = s.surface
    fake = gto.fakemol_for_charges(surf["grid_coords"], expnt=surf["charge_exp"] ** 2)
    v = df.incore.aux_e2(mol, fake, intor="int3c2e", aosym="s1")  # (nao, nao, ng)
    return [
        np.einsum("mnk,mi,na->kia", v, co, cv, optimize=True).reshape(v.shape[2], -1)
        for co, cv in pairs
    ]


def q_sym(s):
    im = s._intermediates
    q = np.linalg.solve(im["K"], im["R"])
    return 0.5 * (q + q.T)


def pcm_block(mol, eps_resp, pairs, cav_ref):
    """The PCM kernel term over the spin-stacked ia space, and the
    _B_dot_x cross-check on pseudo-random columns."""
    s = solvent(mol, eps_resp)
    assert cavity_record(s) == cav_ref, "cavity must not depend on eps"
    ls = tessera_ov(s, pairs)
    q = q_sym(s)
    m = np.block([[li.T @ q @ lj for lj in ls] for li in ls])
    # PySCF's own operator on AO transition densities: column ia of M is
    # C_occ^T B_dot_x(c_i c_a^T) C_vir (stacked over spins).
    dims = [co.shape[1] * cv.shape[1] for co, cv in pairs]
    rng = np.random.default_rng(len(dims) * 1000 + sum(dims))
    cols = rng.choice(sum(dims), size=min(N_BDOTX_CHECK, sum(dims)), replace=False)
    dms = []
    for col in cols:
        sp = 0 if col < dims[0] else 1
        ia = col - (0 if sp == 0 else dims[0])
        co, cv = pairs[sp]
        i, a = divmod(int(ia), cv.shape[1])
        dms.append(np.outer(co[:, i], cv[:, a]))
    vmat = s._B_dot_x(np.array(dms))
    got = np.concatenate(
        [
            np.einsum("kmn,mi,na->kia", vmat, co, cv).reshape(len(cols), -1)
            for co, cv in pairs
        ],
        axis=1,
    )
    dev = np.abs(got - m[:, cols].T).max()
    assert dev < BDOTX_TOL * max(1.0, np.abs(m).max()), f"_B_dot_x check {dev:e}"
    return m, len(q), float(dev)


_AB_CACHE = []


def get_ab(module, mf, ri):
    """`module.get_ab(mf)` (RI-patched unless `ri` is None), computed once per
    (mf, ri): the PCM SCF's vacuum-form blocks serve the nonequilibrium,
    equilibrium and no-response cases."""
    for m, r, ab in _AB_CACHE:
        if m is mf and r is ri and ab[0] is module:
            return ab[1]
    small_grid_blocks(mf)
    if ri is None:
        out = module.get_ab(mf)
    else:
        out = with_ri(module, ri, lambda: module.get_ab(mf))
    _AB_CACHE.append((mf, ri, (module, out)))
    return out


def restricted_ab(mf, ri):
    nocc = int((mf.mo_occ > 0).sum())
    a, b = get_ab(tdscf.rhf, mf, ri)
    return a, b, nocc, mf.mo_occ.size - nocc


def restricted_roots(mf, ri, m_pcm, triplets):
    """Singlets with c_J = 2 times the PCM block; triplets (no PCM term)."""
    a, b, nocc, nvir = restricted_ab(mf, ri)
    shp = (nocc, nvir, nocc, nvir)
    if m_pcm is not None:
        a = a + 2.0 * m_pcm.reshape(shp)
        b = b + 2.0 * m_pcm.reshape(shp)
    tda, cas = block(mf, a, b, nocc, nvir, False)
    out = {"nocc": nocc, "nvir": nvir, "singlet": {"tda": tda, "casida": cas}}
    if triplets:
        umf = small_grid_blocks(mf.to_uks() if hasattr(mf, "xc") else mf.to_uhf())
        (a_aa, a_ab, _), (b_aa, b_ab, _) = with_ri(
            tdscf.uhf, ri, lambda: tdscf.uhf.get_ab(umf)
        )
        tda_t, cas_t = block(mf, a_aa - a_ab, b_aa - b_ab, nocc, nvir, True)
        out["triplet"] = {"tda": tda_t, "casida": cas_t}
    return out


def unrestricted_roots(mf, ri, m_pcm, mol):
    na, nb = mol.nelec
    a_blk, b_blk = get_ab(tdscf.uhf, mf, ri)
    a, b, da = full_ab(a_blk, b_blk)
    if m_pcm is not None:
        a, b = a + m_pcm, b + m_pcm
    o = spin_overlap(mf)
    tda, cas = solve_both(mf, a, b, na, nb, o, False, True)
    return {
        "n_alpha": int(na),
        "n_beta": int(nb),
        "dim_alpha": int(da),
        "s2_reference": float(s2_reference_formula(o, na, nb)),
        "tda": tda,
        "casida": cas,
    }


def roots(mf, ri, m_pcm, mol, unrestricted, triplets):
    if unrestricted:
        return unrestricted_roots(mf, ri, m_pcm, mol)
    return restricted_roots(mf, ri, m_pcm, triplets)


def tda_singlet_ev(r, unrestricted):
    return r["tda"]["omega_ev"] if unrestricted else r["singlet"]["tda"]["omega_ev"]


def native_check(atoms, charge, mult, xc, cav_ref):
    """get_ab + PCM block on an exact-integral PCM SCF against PySCF's own
    TDSCFWithSolvent Davidson roots (TDA and TDDFT, both solvation modes)."""
    unrestricted = mult > 1
    mol = make_mol(atoms, charge, mult)
    mf = run_scf(mol, xc, EPS, unrestricted, fit=False)
    worst = 0.0
    for equilibrium in (False, True):
        eps_resp = EPS if equilibrium else EPS_OPTICAL
        m, _, _ = pcm_block(mol, eps_resp, mo_pairs(mf, unrestricted), cav_ref)
        mine = roots(mf, None, m, mol, unrestricted, False)
        full = mf.TDHF if xc is None else mf.TDDFT
        for kind, ctor in (("tda", mf.TDA), ("casida", full)):
            td = ctor(equilibrium_solvation=equilibrium)
            td.nstates = 5
            td.conv_tol = 1e-10
            td.verbose = 0
            w, _ = td.kernel()
            want = np.asarray(w) * HARTREE2EV
            have = np.asarray(
                (mine[kind] if unrestricted else mine["singlet"][kind])["omega_ev"]
            )
            # A Davidson solve can skip a root, never invent one: every PySCF
            # root must be one of the dense roots, and the lowest three in order.
            dev = float(max(np.abs(have - x).min() for x in want))
            dev = max(dev, float(np.abs(want[:3] - have[:3]).max()))
            assert dev < NATIVE_TOL_EV, (
                f"native PySCF {kind} eq={equilibrium} {xc}: {dev:e} eV\n{want}\n{have}"
            )
            worst = max(worst, dev)
    return worst


def beta_shift_control(mol, xc_shifted, ri, unrestricted, cav):
    """SRSH with beta + SRSH_DBETA (alpha, omega, eps unchanged): vacuum and
    PCM SCF energies, vacuum and nonequilibrium TDA singlets. ferric must
    reproduce these with the shifted name, and the unshifted reference must
    sit far from them (the override reaches every path, and moves it)."""
    mf_vac = run_scf(mol, xc_shifted, None, unrestricted)
    vac = roots(mf_vac, ri, None, mol, unrestricted, False)
    mf = run_scf(mol, xc_shifted, EPS, unrestricted)
    m_neq, _, _ = pcm_block(mol, EPS_OPTICAL, mo_pairs(mf, unrestricted), cav)
    neq = roots(mf, ri, m_neq, mol, unrestricted, False)
    return {
        "name": SRSH_SHIFTED,
        "xc_pyscf": xc_shifted,
        "e_scf_vacuum": float(mf_vac.e_tot),
        "e_scf_pcm": float(mf.e_tot),
        "vacuum_tda_ev": tda_singlet_ev(vac, unrestricted),
        "nonequilibrium_tda_ev": tda_singlet_ev(neq, unrestricted),
    }


def short(v, n=5):
    return [round(x, 4) for x in v[:n]]


def run_case(mol_key, only=None):
    fname, charge, mult, names, triplets, native = MOLECULES[mol_key]
    if only is not None:
        names = [n for n in names if n in only]
    atoms = read_xyz(MOLDIR / fname)
    unrestricted = mult > 1
    mol = make_mol(atoms, charge, mult)
    b_coul = ri_factor_op(mol, RESPONSE_AUX, 0.0)
    cav = cavity_record(solvent(mol, EPS))
    rec = {
        "molecule": mol_key,
        "xyz": f"testdata/molecules/{fname}",
        "charge": charge,
        "multiplicity": mult,
        "basis": BASIS,
        "response_aux": RESPONSE_AUX,
        "scf_jk_aux": SCF_JK_AUX,
        "grid": {"atom_grid": list(MAIN_GRID), "prune": None, "radii_adjust": "becke"},
        "nstates": NSTATES,
        "pyscf_version": PYSCF_VERSION,
        "generator": "scripts/validation/gen_tddft_pcm_refs.py",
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
        "note": "get_ab on the PCM SCF plus c_J * L^T Q_sym L (Q_sym from PySCF K, R at "
        "the response eps); dense TDA / Casida; response (pq|rs) by ferric's RI over "
        "response_aux; flat (75,110) grid",
        "cases": {},
    }
    for name in names:
        xc = FUNCTIONALS[name]
        print(f"  {mol_key}/{BASIS}/{name}", file=sys.stderr, flush=True)
        mf_vac = run_scf(mol, xc, None, unrestricted)
        omega = 0.0
        if xc is not None:
            omega = float(mf_vac._numint.rsh_and_hybrid_coeff(xc, mol.spin)[0])
        b_erf = {omega: ri_factor_op(mol, RESPONSE_AUX, omega)} if omega else {}
        ri = RiAo2mo(b_coul, b_erf)
        vac = roots(mf_vac, ri, None, mol, unrestricted, False)
        mf = run_scf(mol, xc, EPS, unrestricted)
        pairs = mo_pairs(mf, unrestricted)
        m_neq, ntess, dev_neq = pcm_block(mol, EPS_OPTICAL, pairs, cav)
        m_eq, _, dev_eq = pcm_block(mol, EPS, pairs, cav)
        neq = roots(mf, ri, m_neq, mol, unrestricted, triplets)
        eq = roots(mf, ri, m_eq, mol, unrestricted, False)
        no_resp = roots(mf, ri, None, mol, unrestricted, False)
        mf_sw = run_scf(mol, xc, EPS_OPTICAL, unrestricted)
        m_sw, _, _ = pcm_block(mol, EPS, mo_pairs(mf_sw, unrestricted), cav)
        swapped = roots(mf_sw, ri, m_sw, mol, unrestricted, False)
        case = {
            "xc_pyscf": xc,
            "omega": omega,
            "n_tesserae": ntess,
            "e_scf_vacuum": float(mf_vac.e_tot),
            "e_scf_pcm": float(mf.e_tot),
            "e_pcm": float(mf.with_solvent.e),
            "bdotx_check_max_dev": max(dev_neq, dev_eq),
            "vacuum": vac,
            "nonequilibrium": neq,
            "equilibrium": eq,
            "controls": {
                "no_response": {"omega_ev": tda_singlet_ev(no_resp, unrestricted)},
                "swapped": {
                    "omega_ev": tda_singlet_ev(swapped, unrestricted),
                    "e_scf": float(mf_sw.e_tot),
                },
            },
        }
        if name in BETA_SHIFT:
            case["controls"]["beta_shift"] = beta_shift_control(
                mol, BETA_SHIFT[name], ri, unrestricted, cav
            )
        if name in native:
            case["native_pyscf_max_dev_ev"] = native_check(atoms, charge, mult, xc, cav)
        rec["cases"][name] = case
        t_vac = tda_singlet_ev(vac, unrestricted)
        print(
            "    vacuum TDA      " + str(short(t_vac)) + "\n"
            "    noneq shift     "
            + str(
                short([a - b for a, b in zip(tda_singlet_ev(neq, unrestricted), t_vac)])
            )
            + "\n    eq shift        "
            + str(
                short([a - b for a, b in zip(tda_singlet_ev(eq, unrestricted), t_vac)])
            )
            + "\n    no_response sh  "
            + str(
                short(
                    [
                        a - b
                        for a, b in zip(
                            case["controls"]["no_response"]["omega_ev"], t_vac
                        )
                    ]
                )
            )
            + f"\n    E_solv {mf.e_tot - mf_vac.e_tot:.6f} Ha, ntess {ntess}"
            + (
                f", native dev {case['native_pyscf_max_dev_ev']:.1e} eV"
                if "native_pyscf_max_dev_ev" in case
                else ""
            ),
            file=sys.stderr,
            flush=True,
        )
    return rec


def main(argv):
    mols = [argv[1]] if len(argv) > 1 else list(MOLECULES)
    only = None
    if len(argv) > 2:
        # An SRSH-PBE(...) key contains commas: an exact key is one key.
        only = [argv[2]] if argv[2] in FUNCTIONALS else argv[2].split(",")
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
