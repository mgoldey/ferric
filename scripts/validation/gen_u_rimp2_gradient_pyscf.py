"""PySCF finite-difference gradients of open-shell DF-UMP2 (Coulomb operator).

Consumer: crates/ferric-mp2/tests/validation_u_rimp2_gradient_pyscf.rs.
Output:   testdata/reference/validation/u_rimp2_gradient_pyscf/<case>_<basis>.json

WHAT IS BUILT
-------------
E(R) = E_UHF + E_c[DF-UMP2]: PySCF `scf.UHF` (exact integrals, or
`density_fit` on def2-universal-jkfit for the RI-JK case, the reference of
ferric's `optimize`) and `mp.dfump2.DFUMP2`, every basis from ferric's bundled
JSON (`common.pyscf_basis`). PySCF has no density-fitted UMP2 gradient, so the
reference is a finite difference of its energy: an independent SCF, integral
library (libcint), fit and correlation code.

At the reference geometry the UHF is the lowest stable solution
(`common.run_open_shell`); every displaced UHF starts from its density, so the
displaced points stay on the same state (their <S^2> is recorded).

For each listed Cartesian coordinate, central differences
D(h) = (E(x+h) - E(x-h)) / 2h at h = 2e-3 Bohr and 2h, and the Richardson value
R = (4 D(h) - D(2h)) / 3. The same R of E_UHF alone is kept: a gradient without
its correlation part must miss the total.

Coordinates: the diatomics (bond on z) the two z components; NH2 (in the yz
plane) the six in-plane components. The others vanish by symmetry.

Run (light; about a minute):
    OPENBLAS_NUM_THREADS=1 box-lease exec -- \\
        uv run --no-sync python scripts/validation/gen_u_rimp2_gradient_pyscf.py [case ...]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import gen_urpa  # noqa: E402

ROW = "u_rimp2_gradient_pyscf"
JKFIT = "def2-universal-jkfit"
H = 2e-3
CONV_TOL = 1e-13
CONV_TOL_GRAD = 1e-11
BOND = [(0, 2), (1, 2)]
IN_PLANE = [(a, c) for a in range(3) for c in (1, 2)]
DZ = ("cc-pvdz", "cc-pvdz-ri")
SVP = ("def2-svp", "def2-svp-rifit")
# case -> (xyz, multiplicity, (basis, aux), coordinates, RI-JK reference, frozen core)
CASES = {
    "oh": ("oh.xyz", 2, DZ, BOND, False, 0),
    "o2": ("o2.xyz", 3, DZ, BOND, False, 0),
    "nh2": ("nh2.xyz", 2, DZ, IN_PLANE, False, 0),
    "nh2_svp": ("nh2.xyz", 2, SVP, IN_PLANE, False, 0),
    "nh2_rijk_fc1": ("nh2.xyz", 2, DZ, IN_PLANE, True, 1),
}


def make_uhf(mol, jk_aux):
    from pyscf import scf

    mf = scf.UHF(mol)
    return mf if jk_aux is None else mf.density_fit(auxbasis=jk_aux)


def energies(symbols, coords, mult, basis, aux, jk_aux, frozen, dm0):
    """(E_total, E_UHF, <S^2>) at `coords` (Bohr), UHF from `dm0`."""
    from pyscf import df, gto
    from pyscf.mp import dfump2

    mol = gto.M(
        atom=common.pyscf_atom_bohr(symbols, coords),
        unit="Bohr",
        basis=basis,
        cart=False,
        spin=mult - 1,
        verbose=0,
    )
    mf = make_uhf(mol, jk_aux)
    mf.conv_tol = CONV_TOL
    mf.conv_tol_grad = CONV_TOL_GRAD
    mf.max_cycle = 300
    mf.verbose = 0
    mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError("displaced UHF did not converge")
    dfo = df.DF(mol, auxbasis=aux)
    dfo.verbose = 0
    dfo.build()
    pt = dfump2.DFUMP2(mf, frozen=frozen or None)
    pt.with_df = dfo
    pt.verbose = 0
    pt.kernel()
    return float(mf.e_tot + pt.e_corr), float(mf.e_tot), float(mf.spin_square()[0])


def richardson(e):
    d1 = (e[1] - e[-1]) / (2 * H)
    d2 = (e[2] - e[-2]) / (4 * H)
    return d1, d2, (4 * d1 - d2) / 3


def gen(case):
    import pyscf

    xyz_rel, mult, (basis_name, aux_name), coords_fd, rijk, frozen = CASES[case]
    t0 = time.perf_counter()
    xyz = common.MOL_DIR / xyz_rel
    symbols, coords = common.read_xyz(xyz)
    mol = common.build_pyscf_mol(xyz, basis_name, multiplicity=mult)
    ll = common.check_basis_like_for_like(mol, basis_name, symbols)
    basis, cart = common.pyscf_basis(basis_name, symbols)
    assert not cart
    aux = gen_urpa.aux_dict(aux_name, symbols)
    jk_aux = gen_urpa.aux_dict(JKFIT, symbols) if rijk else None
    uhf, mf = common.run_open_shell(
        mol,
        "uhf",
        conv_tol=CONV_TOL,
        conv_tol_grad=CONV_TOL_GRAD,
        mf_factory=lambda m: make_uhf(m, jk_aux),
        return_mf=True,
    )
    dm_ref = mf.make_rdm1()
    args = (mult, basis, aux, jk_aux, frozen, dm_ref)
    e0, e_uhf0, s2_0 = energies(symbols, coords, *args)
    if abs(e_uhf0 - float(mf.e_tot)) > 1e-10:
        raise RuntimeError("the reference UHF moved when re-solved from its density")
    rows = []
    for atom, c in coords_fd:
        e, e_hf, s2 = {}, {}, {}
        for k in (-2, -1, 1, 2):
            x = [list(r) for r in coords]
            x[atom][c] += k * H
            e[k], e_hf[k], s2[k] = energies(symbols, x, *args)
        d1, d2, r = richardson(e)
        rows.append(
            {
                "atom": atom,
                "coord": c,
                "energies": {str(k): v for k, v in e.items()},
                "s2": {str(k): v for k, v in s2.items()},
                "d_h": d1,
                "d_2h": d2,
                "richardson": r,
                "richardson_uhf": richardson(e_hf)[2],
            }
        )
        print(f"  {case} atom {atom} coord {c}: R = {r:+.10e}")
    payload = {
        "system": case,
        "xyz": xyz_rel,
        "basis": basis_name,
        "aux": aux_name,
        "jk_aux": JKFIT if rijk else None,
        "charge": 0,
        "multiplicity": mult,
        "like_for_like": ll,
        "frozen_core": frozen,
        "h_bohr": H,
        "uhf": uhf,
        "energy_total": e0,
        "s2": s2_0,
        "fd": rows,
        "generator_seconds": time.perf_counter() - t0,
    }
    payload["provenance"] = common.provenance(
        code="PySCF (scf.UHF; df.DF; mp.dfump2.DFUMP2), central differences of the "
        "total energy",
        version=pyscf.__version__,
        keywords={
            "uhf": f"scf.UHF, conv_tol {CONV_TOL}, conv_tol_grad {CONV_TOL_GRAD}; "
            "reference stability-followed, displaced points from its density",
            "jk": f"density_fit({JKFIT})" if rijk else "exact integrals",
            "fd": f"h = {H} Bohr and 2h, Richardson (4 D(h) - D(2h)) / 3",
        },
        basis_name=basis_name,
        xyz_path=xyz,
        coords_bohr=coords,
        symbols=symbols,
        grid=None,
        aux=aux_name,
        frozen_core=frozen,
        scf_conv={"conv_tol": CONV_TOL, "conv_tol_grad": CONV_TOL_GRAD},
        stability={"uhf": uhf["stability"]},
        generator="scripts/validation/gen_u_rimp2_gradient_pyscf.py",
        extra={},
    )
    path = common.write_reference(ROW, case, basis_name, payload)
    print(
        f"{case}: E {e0:.12f} <S^2> {s2_0:.6f} ({payload['generator_seconds']:.1f} s) "
        f"-> {path.relative_to(common.ROOT)}"
    )


def main(argv):
    want = list(argv) or list(CASES)
    unknown = [k for k in want if k not in CASES]
    if unknown:
        raise SystemExit(f"unknown cases: {unknown} (known: {sorted(CASES)})")
    for k in want:
        gen(k)
    print(f"GEN_U_RIMP2_GRADIENT_PYSCF_DONE written={len(want)}")


if __name__ == "__main__":
    main(sys.argv[1:])
