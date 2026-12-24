"""PySCF references for strict ADC(3) singlets (ferric-cc/src/adc3.rs).

Consumer: crates/ferric-cc/tests/adc3_anchors.rs.
Output:   testdata/reference/validation/adc3/<system>_<basis>.json

Like-for-like density fitting, as gen_cc.py and gen_eom_ccsd.py: exact-integral
PySCF RHF with ferric's bundled orbital basis and geometry, then every
correlation integral from one DF factorization with ferric's bundled
auxiliary basis, (pq|rs) = sum_P B^P_pq B^P_rs, handed to PySCF's in-core
RADC as its `eris` (the `radc_ao2mo.transform_integrals_incore` layout:
chemist oooo, ovoo, oovv, ovvo, packed ovvv, and vvvv[ab,cd] = (ac|bd)).
PySCF's own amplitudes, M11 and matvec (`radc_ee`) then run on those blocks,
method "adc(3)", all electrons correlated.

Root selection: up to DENSE_MAX_DIM (water 6-31G, 1640), PySCF's whole
ADC(3) matrix is built column by column from its own matvec and
diagonalized (numpy `eigvals` of the non-symmetric matrix), and the lowest
NROOTS real roots are the reference; PySCF's own `kernel` (its CIS-guess
Davidson) is recorded beside them. Above it (cc-pVDZ, 9120), the dense build
takes too long here, so the reference is PySCF's `kernel` asked for NGUESS
roots, of which the lowest NROOTS are kept (more guesses than roots, as in
gen_eom_ccsd.py, so a low root no guess touches is unlikely to be skipped;
the 6-31G dense check shows the kernel and the dense roots agree).

PySCF stores the doubles y_ijab without the singlet symmetry y_ijab = y_jiba, so
its matrix also has eigenvalues with y_ijab = -y_jiba, which are not
excitation energies. The dense route diagonalizes the restriction to the
symmetric vectors (the matrix maps them to symmetric vectors; asserted) and
stores the lowest of the others. h4_pairs/6-31g asks for enough roots
to pass that one, so a solver that lets the others in returns a wrong list.
PySCF's own `kernel` starts from singles and is not run there.

Run (light; under a minute):
    uv run --no-sync python scripts/validation/gen_adc3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import gen_cc  # noqa: E402

ROW = "adc3"
CASES = {
    ("h2o", "6-31g"): common.MOL_DIR / "h2o.xyz",
    ("h2o", "cc-pvdz"): common.MOL_DIR / "h2o.xyz",
    ("h4_pairs", "6-31g"): common.MOL_DIR / "h4_pairs.xyz",
}
AUX = {"6-31g": "cc-pvdz-ri", "cc-pvdz": "cc-pvdz-ri"}
NROOTS = 5
NGUESS = 10
# Cases that ask for more roots than NROOTS, past the lowest nonsinglet eigenvalue.
MANY_ROOTS = {"h4_pairs": 40}
DENSE_MAX_DIM = 3000
MAX_MEMORY_MB = 4000


ROOTS_DENSE = (
    "lowest real eigenvalues of the whole matrix built column by column from "
    "radc_ee matvec, restricted to y_ijab = y_jiba (numpy eigvals)"
)
ROOTS_KERNEL = (
    f"lowest {NROOTS} of the {NGUESS} roots of PySCF's own Davidson "
    "(RADC kernel); the matrix is too large to build densely"
)


def make_eris(eri, nocc):
    """PySCF's in-core RADC `eris` from a dense chemist MO eri."""
    import numpy as np
    from pyscf import lib

    nmo = eri.shape[0]
    nvir = nmo - nocc
    o, v = slice(0, nocc), slice(nocc, nmo)
    eris = lambda: None  # noqa: E731 - PySCF uses the same bare object
    eris.oooo = eri[o, o, o, o].copy()
    eris.ovoo = eri[o, v, o, o].copy()
    eris.oovv = eri[o, o, v, v].copy()
    eris.ovvo = eri[o, v, v, o].copy()
    ovvv = eri[o, v, v, v].copy()
    eris.ovvv = lib.pack_tril(ovvv.reshape(-1, nvir, nvir)).reshape(nocc, nvir, -1)
    vvvv = np.ascontiguousarray(eri[v, v, v, v].transpose(0, 2, 1, 3))
    eris.vvvv = vvvv.reshape(nvir * nvir, nvir * nvir)
    return eris


def singlet_roots(a, nocc, nvir):
    """(roots with y_ijab = y_jiba, roots with y_ijab = -y_jiba) of the dense matrix."""
    import numpy as np

    nov = nocc * nvir
    y = np.arange(nov**2).reshape(nocc, nocc, nvir, nvir)
    swap = np.concatenate([np.arange(nov), nov + y.transpose(1, 0, 3, 2).ravel()])
    k = np.arange(len(a))
    pairs = k[k < swap]
    plus = np.eye(len(a))[:, np.concatenate([k[k == swap], pairs])]
    plus[swap[pairs], np.arange(len(a) - len(pairs) - len(pairs), plus.shape[1])] = 1.0
    minus = np.eye(len(a))[:, pairs]
    minus[swap[pairs], np.arange(len(pairs))] = -1.0
    image = a @ plus
    assert np.max(np.abs(image - image[swap])) < 1e-12

    def positive(basis):
        w = np.linalg.eigvals(np.linalg.pinv(basis) @ a @ basis)
        return np.sort(w[(np.abs(w.imag) < 1e-10) & (w.real > 1e-10)].real)

    return positive(plus), positive(minus)


def run_case(system, basis_name, xyz):
    import numpy as np
    from pyscf import adc, gto, scf
    from pyscf.adc import radc_ee

    aux_name = AUX[basis_name]
    symbols, coords = common.read_xyz(xyz)
    mol = common.build_pyscf_mol(xyz, basis_name)
    mol.max_memory = MAX_MEMORY_MB
    basis_check = common.check_basis_like_for_like(mol, basis_name, symbols)
    aux_basis, aux_cart = common.pyscf_basis(aux_name, symbols)
    assert not aux_cart
    auxmol = gto.M(
        atom=common.pyscf_atom_bohr(symbols, coords),
        unit="Bohr",
        basis=aux_basis,
        verbose=0,
    )
    assert auxmol.nao_nr() == common.ferric_nao(aux_name, symbols)

    mf = scf.RHF(mol)
    mf.conv_tol = gen_cc.SCF_CONV_TOL
    mf.conv_tol_grad = gen_cc.SCF_CONV_TOL_GRAD
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged

    b_ao, _, _ = gen_cc.df_factor(mol, auxmol)
    eri, _ = gen_cc.mo_eri(b_ao, mf.mo_coeff)
    nocc = mol.nelectron // 2
    eris = make_eris(eri, nocc)

    myadc = adc.ADC(mf)
    myadc.method = "adc(3)"
    myadc.method_type = "ee"
    myadc.verbose = 0
    myadc.max_memory = MAX_MEMORY_MB
    myadc.conv_tol = 1e-12
    myadc.tol_residual = 1e-8
    many = MANY_ROOTS.get(system)
    if many is None:
        e_kernel, _, _, _ = myadc.kernel(nroots=NGUESS, eris=eris)
        e_kernel = np.sort(np.asarray(e_kernel))[:NROOTS]
    else:
        e_kernel = []
        myadc.kernel(nroots=1, eris=eris)  # for the amplitudes only
    e_mp = float(myadc.e_corr)
    other = []

    ee = radc_ee.RADCEE(myadc)
    m11 = ee.get_imds(eris)
    matvec, diag = ee.gen_matvec(m11, eris)
    dim = diag.size
    if dim <= DENSE_MAX_DIM:
        cols = [matvec(u) for u in np.eye(dim)]
        a = np.array(cols).T
        singlet, other = singlet_roots(a, nocc, mol.nao_nr() - nocc)
        roots = singlet[: many or NROOTS]
        if many is None:
            assert np.max(np.abs(roots - e_kernel)) < 1e-7, (roots, e_kernel)
        else:
            assert other[0] < roots[-1] - 1e-3, (other[0], roots[-1])
        root_source = "dense"
    else:
        roots = e_kernel
        root_source = f"pyscf kernel, lowest {NROOTS} of {NGUESS}"
    nov = nocc * (mol.nao_nr() - nocc)
    m11_asym = float(np.max(np.abs(m11 - m11.T)))
    # M11 less its zeroth order diag(e_a - e_i), (i, a) row order: what the
    # amplitudes and integrals contribute, free of the RHF orbital energies.
    e_mo = mf.mo_energy
    d0 = (e_mo[nocc:][None, :] - e_mo[:nocc][:, None]).reshape(-1)
    m11_corr = m11 - np.diag(d0)

    # The DF-MP2 energy from the same blocks (a check on the factorization).
    eo, ev = mf.mo_energy[:nocc], mf.mo_energy[nocc:]
    ovov = eri[:nocc, nocc:, :nocc, nocc:]
    t = ovov.transpose(0, 2, 1, 3) / (
        eo[:, None, None, None]
        + eo[None, :, None, None]
        - ev[None, None, :, None]
        - ev[None, None, None, :]
    )
    e_mp2 = float(
        np.einsum(
            "ijab,ijab", 2 * t - t.transpose(0, 1, 3, 2), ovov.transpose(0, 2, 1, 3)
        )
    )

    return {
        "system": system,
        "basis": basis_name,
        "aux_basis": aux_name,
        "nao": int(mol.nao_nr()),
        "naux": int(auxmol.nao_nr()),
        "nocc": int(nocc),
        "nvir": int(mol.nao_nr() - nocc),
        "dim": int(dim),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "rhf": {
            "energy": float(mf.e_tot),
            "mo_energy": [float(x) for x in mf.mo_energy],
        },
        "mp2": {"e_corr": e_mp2},
        "mp3": {"e_corr": e_mp},
        "adc3_singlets": {
            "excitation_energies": [float(x) for x in roots],
            "root_source": root_source,
            "pyscf_kernel_excitation_energies": [
                float(x) for x in np.asarray(e_kernel)
            ],
            "lowest_nonsinglet_eigenvalue": float(other[0]) if len(other) else None,
            "m11_trace": float(np.trace(m11)),
            "m11_frobenius": float(np.linalg.norm(m11)),
            "m11_max_asymmetry": m11_asym,
            "m11_correlation_trace": float(np.trace(m11_corr)),
            "m11_correlation_frobenius": float(np.linalg.norm(m11_corr)),
            "n_singles": int(nov),
        },
        "provenance": common.provenance(
            code="PySCF + numpy",
            version=__import__("pyscf").__version__,
            keywords={
                "reference": "scf.RHF, exact 4-index J/K",
                "correlation_integrals": "DF, B = L^-1 (P|mn) as gen_cc.py",
                "adc": "pyscf.adc.ADC(mf), method adc(3), method_type ee, in-core eris "
                "from the DF blocks",
                "roots": ROOTS_DENSE if root_source == "dense" else ROOTS_KERNEL,
            },
            basis_name=basis_name,
            xyz_path=xyz,
            coords_bohr=coords,
            symbols=symbols,
            aux=aux_name,
            frozen_core=0,
            scf_conv=gen_cc.SCF_CONV_TOL,
            generator="scripts/validation/gen_adc3.py",
            extra={"basis_check": basis_check},
        ),
    }


def main() -> int:
    only = set(sys.argv[1:])
    for (system, basis_name), xyz in CASES.items():
        if only and not only & {basis_name, system}:
            continue
        payload = run_case(system, basis_name, xyz)
        path = common.write_reference(ROW, system, basis_name, payload)
        a = payload["adc3_singlets"]
        print(
            f"{system}/{basis_name}: dim {payload['dim']} E_MP3corr={payload['mp3']['e_corr']:.10f} "
            f"omega={a['excitation_energies']} kernel={a['pyscf_kernel_excitation_energies']} "
            f"M11 asym={a['m11_max_asymmetry']:.1e}",
            flush=True,
        )
        print("wrote", path.relative_to(common.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
