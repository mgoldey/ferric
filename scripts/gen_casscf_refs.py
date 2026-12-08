#!/usr/bin/env python
"""PySCF CASSCF references on ferric's AO integrals.

Feeds ``crates/ferric-ci/tests/casscf_vs_pyscf.rs``. For each system,
``pyscf.mcscf.CASSCF`` runs on hcore, overlap, ERIs and nuclear repulsion
taken from ``ferric.AoIntegrals``, starting from PySCF's own RHF orbitals on
those integrals (``init_guess="1e"``; the minao guess assumes PySCF's AO
order). Only integral values are shared: ferric's side starts from ferric's
RHF in the Rust test, and PySCF orbitals never reach ferric.

Recorded per system: the settings below, PySCF's converged energy and
packed gradient norm, the natural occupations (eigenvalues of the
spin-summed active 1-RDM), the eigenvalues of the core and virtual blocks of
``F^I + F^A`` (``mc.get_fock()`` in the converged MOs), ``<S^2>``, the RHF
energy on the same integrals, and a fingerprint of the integrals so a drift in
ferric's integrals is visible.

PySCF must report convergence; the script exits nonzero otherwise.

Symmetric starts. PySCF's RHF orbitals are symmetry-adapted, and the CASSCF
gradient along a rotation that mixes irreps vanishes there, so from the plain
RHF start the optimizer can stop at a symmetric saddle (water CAS(6,6)/cc-pVDZ:
-76.0833414443, a C2v-constrained stationary point, against the minimum
-76.1134898595). Systems marked ``perturbed`` also start from the RHF
orbitals rotated by ``exp(K)``, ``K`` antisymmetric with N(0, 0.05) entries
from fixed seeds, and record the lowest energy reached; the plain-start energy
is recorded beside it.

Usage (one heavy op at a time on the shared box), optionally naming systems:
  box-lease exec -- env OPENBLAS_NUM_THREADS=1 PYTHONPATH=<shim> \\
    /home/matt/qc/ferric/.venv/bin/python scripts/gen_casscf_refs.py [name ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyscf
from pyscf import ao2mo, gto, mcscf, scf
from pyscf.fci import spin_op
from scipy.linalg import expm

import ferric

ROOT = Path(__file__).resolve().parents[1]
MOLS = ROOT / "testdata" / "molecules"
OUT = ROOT / "testdata" / "reference"

PERTURB_SEEDS = (7, 11, 13)
PERTURB_SCALE = 0.05
RHF_CONV_TOL = 1e-12
RHF_CONV_TOL_GRAD = 1e-8
MC_CONV_TOL = 1e-12
MC_CONV_TOL_GRAD = 1e-6  # 1e-7 does not converge H2O in 300 macro iterations
MC_MAX_CYCLE_MACRO = 300
FCI_CONV_TOL = 1e-14

N2_STRETCHED = "2\nN2 stretched to 1.6 Angstrom\nN 0.0 0.0 0.0\nN 0.0 0.0 1.6\n"

# name, xyz source (file name or inline text), basis, n_core, n_active,
# (n_alpha, n_beta), perturbed starts
SYSTEMS = (
    ("h2o_cas44_631g", "water.xyz", "6-31g", 3, 4, (2, 2), False),
    ("n2_cas66_631g", "n2.xyz", "6-31g", 4, 6, (3, 3), False),
    ("n2_r1.6_cas66_631g", N2_STRETCHED, "6-31g", 4, 6, (3, 3), False),
    ("o2_triplet_cas86_631g", "o2.xyz", "6-31g", 4, 6, (5, 3), False),
    ("h2o_cas66_ccpvdz", "water.xyz", "cc-pvdz", 2, 6, (3, 3), True),
)


def xyz_text(src: str) -> str:
    return src if "\n" in src else (MOLS / src).read_text()


def pyscf_rhf_on_ferric_integrals(fmol, ints, basis):
    atoms = list(zip(fmol.symbols(), fmol.coords_bohr()))
    pmol = gto.M(atom=atoms, unit="Bohr", basis=basis, verbose=0)
    nao = ints.nao
    assert pmol.nao_nr() == nao, (pmol.nao_nr(), nao)
    h, s, enuc = ints.hcore(), ints.overlap(), ints.nuclear_repulsion()
    pmol.incore_anyway = True
    mf = scf.RHF(pmol)
    mf.get_hcore = lambda *a: h
    mf.get_ovlp = lambda *a: s
    mf.energy_nuc = lambda *a: enuc
    mf._eri = ao2mo.restore(8, ints.eri(), nao)
    mf.init_guess = "1e"
    mf.conv_tol = RHF_CONV_TOL
    mf.conv_tol_grad = RHF_CONV_TOL_GRAD
    mf.max_cycle = 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("PySCF RHF on ferric integrals did not converge")
    return mf, h, s


def casscf(mf, n_active, nelecas, mo0):
    mc = mcscf.CASSCF(mf, n_active, nelecas)
    mc.verbose = 0
    mc.conv_tol = MC_CONV_TOL
    mc.conv_tol_grad = MC_CONV_TOL_GRAD
    mc.max_cycle_macro = MC_MAX_CYCLE_MACRO
    mc.fcisolver.conv_tol = FCI_CONV_TOL
    mc.kernel(mo0)
    return mc


def run(name, src, basis, n_core, n_active, nelecas, perturbed):
    text = xyz_text(src)
    fmol = ferric.Molecule.from_xyz_string(text)
    ints = ferric.AoIntegrals(fmol, ferric.BasisSet.bundled(basis))
    mf, h, s = pyscf_rhf_on_ferric_integrals(fmol, ints, basis)
    assert 2 * n_core + sum(nelecas) == fmol.nelec()

    mc = casscf(mf, n_active, nelecas, mf.mo_coeff)
    e_plain = float(mc.e_tot)
    starts = {"rhf": e_plain}
    if perturbed:
        n = mf.mo_coeff.shape[1]
        for seed in PERTURB_SEEDS:
            k = np.random.default_rng(seed).normal(scale=PERTURB_SCALE, size=(n, n))
            m = casscf(mf, n_active, nelecas, mf.mo_coeff @ expm(k - k.T))
            starts[f"rhf_perturbed_seed{seed}"] = float(m.e_tot)
            if m.converged and m.e_tot < mc.e_tot - 1e-9:
                mc = m
    if not mc.converged:
        raise RuntimeError(f"{name}: pyscf.mcscf.CASSCF did not converge")
    g = float(np.linalg.norm(mc.get_grad()))

    mo = mc.mo_coeff
    dm1 = mc.fcisolver.make_rdm1(mc.ci, n_active, nelecas)
    occ = np.sort(np.linalg.eigvalsh(dm1))[::-1]
    f_mo = mo.T @ mc.get_fock() @ mo
    nc, na = n_core, n_active
    eps_core = np.sort(np.linalg.eigvalsh(f_mo[:nc, :nc]))
    eps_virt = np.sort(np.linalg.eigvalsh(f_mo[nc + na :, nc + na :]))
    s2 = float(spin_op.spin_square0(mc.ci, n_active, nelecas)[0])
    eri = ints.eri()
    row = {
        "system": name,
        "xyz": text,
        "xyz_source": src if "\n" not in src else "inline",
        "basis": basis,
        "e_total_by_start": starts,
        "n_core": n_core,
        "n_active": n_active,
        "n_elec_active": list(nelecas),
        "e_total": float(mc.e_tot),
        "grad_norm_pyscf": g,
        "converged": bool(mc.converged),
        "natural_occupations": occ.tolist(),
        "core_fock_eigenvalues": eps_core.tolist(),
        "virtual_fock_eigenvalues": eps_virt.tolist(),
        "s2": s2,
        "e_rhf_pyscf_same_integrals": float(mf.e_tot),
        "integral_fingerprint": {
            "hcore_sum": float(h.sum()),
            "overlap_sum": float(s.sum()),
            "eri_norm": float(np.linalg.norm(eri)),
            "e_nuc": float(ints.nuclear_repulsion()),
        },
        "settings": {
            "start": "PySCF RHF on ferric AO integrals, init_guess=1e"
            + (
                f"; lowest of that and {len(PERTURB_SEEDS)} starts exp(K) (seeds "
                f"{list(PERTURB_SEEDS)}, N(0, {PERTURB_SCALE}))"
                if perturbed
                else ""
            ),
            "rhf_conv_tol": RHF_CONV_TOL,
            "rhf_conv_tol_grad": RHF_CONV_TOL_GRAD,
            "mc_conv_tol": MC_CONV_TOL,
            "mc_conv_tol_grad": MC_CONV_TOL_GRAD,
            "mc_max_cycle_macro": MC_MAX_CYCLE_MACRO,
            "fcisolver": "direct_spin1",
            "fcisolver_conv_tol": FCI_CONV_TOL,
            "fock_for_eigenvalues": "mc.get_fock() (F^I + F^A) in mc.mo_coeff",
        },
        "provenance": {
            "pyscf_version": pyscf.__version__,
            "ferric_commit": ferric.build_info()["commit"],
            "ferric_dirty": ferric.build_info()["dirty"],
            "generator": "scripts/gen_casscf_refs.py",
        },
    }
    print(
        f"{name}: E {mc.e_tot:.13f} |g| {g:.1e} occ {np.round(occ, 6).tolist()} "
        f"S2 {s2:.2e} macro converged {mc.converged}",
        flush=True,
    )
    return row


def main() -> int:
    print(f"ferric {ferric.build_info()['commit']} pyscf {pyscf.__version__}")
    only = set(sys.argv[1:])
    unknown = only - {sys_[0] for sys_ in SYSTEMS}
    if unknown:
        raise SystemExit(f"unknown systems {sorted(unknown)}")
    for name, src, basis, nc, na, ne, perturbed in SYSTEMS:
        if only and name not in only:
            continue
        row = run(name, src, basis, nc, na, ne, perturbed)
        path = OUT / f"casscf_{name}_pyscf.json"
        path.write_text(json.dumps(row, indent=1) + "\n")
        print(f"  wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
