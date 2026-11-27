#!/usr/bin/env python3
"""PySCF references for the atom-resolved character of ferric's TDA / TDDFT
roots: the per-atom hole and particle weights, Mulliken and Loewdin.

Output: testdata/reference/validation/tddft_atom_character/<mol>_6-31g.json,
read by crates/ferric-tddft/tests/validation_tddft_atom_character.rs.

The reference SCF and the dense A, B are those of gen_tddft_character_refs.py
(vacuum RI-JK def2-universal-jkfit SCF, response (pq|rs) by ferric's RI over
cc-pvdz-ri, flat (75, 110) grid), so ferric's roots match them to 2e-5 eV and
the amplitudes being partitioned are the same ones.

What is independent. The hole and particle one-particle matrices of root n,

    T^h_ij = sum_a (X_ia X_ja - Y_ia Y_ja),  T^p_ab = sum_i (X_ia X_ib - Y_ia Y_ib),

are the defining algebra and are shared with ferric. Everything else here is
PySCF's: the orbitals mo_coeff, the overlap, the AO -> atom map
(aoslice_by_atom), and, for Mulliken, the per-AO population and atom
aggregation of pyscf.scf.hf.mulliken_pop. Loewdin uses S^(1/2) from
scipy.linalg.eigh. The amplitudes come back through PySCF's own TD object
(td.xy, its normalization), as in gen_tddft_character_refs.py.

Checks run here, which the Rust test repeats against ferric:
  * each root's hole and particle weights sum to 1 (Tr T^h = Tr T^p = 1);
  * on the two-fragment case (formaldehyde and ethylene 8 A apart) every root
    is localized: each of its hole and particle weights lies within 0.02 of 1
    on one fragment, and the two sides may differ (a charge-transfer root);
  * Mulliken through pyscf.scf.hf.mulliken_pop equals the direct
    aoslice_by_atom sum.

Usage (from the repo root; about two minutes):
    OPENBLAS_NUM_THREADS=1 uv run --no-sync python \
        scripts/validation/gen_tddft_atom_character_refs.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg
from pyscf import __version__ as PYSCF_VERSION
from pyscf import scf, tdscf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_tddft_character_refs import solve  # noqa: E402
from gen_tddft_embedded_refs import run_scf  # noqa: E402
from gen_tddft_refs import HARTREE2EV, MOLDIR, ROOT, make_mol, read_xyz  # noqa: E402
from gen_tddft_rsh_refs import (  # noqa: E402
    BASIS,
    MAX_MEMORY_MB,
    RESPONSE_AUX,
    RiAo2mo,
    ri_factor_op,
    small_grid_blocks,
    with_ri,
)

OUTDIR = ROOT / "testdata" / "reference" / "validation" / "tddft_atom_character"

# key -> (xyz under testdata/molecules, functionals, roots, fragments)
MOLECULES = {
    "formaldehyde": ("h2co.xyz", ("HF", "B3LYP", "HYB_GGA_XC_CAM_B3LYP"), 5, None),
    "h2co_c2h4_8ang": (
        "validation/h2co_c2h4_8ang.xyz",
        ("B3LYP",),
        6,
        [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9]],
    ),
}
FUNCTIONALS = {
    "HF": None,
    "B3LYP": "HYB_GGA_XC_B3LYP",
    "HYB_GGA_XC_CAM_B3LYP": "HYB_GGA_XC_CAM_B3LYP",
}
#: A fragment-localized root must carry this much of its weight on one side.
LOCAL_TOL = 0.02


def atom_weights(mol, s, dm, scheme):
    """Per-atom share of the AO-basis density ``dm`` under ``scheme``.

    Mulliken goes through ``pyscf.scf.hf.mulliken_pop``, so the per-AO
    population ``(dm S)_uu`` and its aggregation to atoms are PySCF's; the
    populations are recovered from the charges it returns, ``pop_A = Z_A -
    q_A``. Loewdin transforms with ``S^(1/2)`` and sums over PySCF's
    ``aoslice_by_atom`` slices.
    """
    if scheme == "mulliken":
        _pop, chg = scf.hf.mulliken_pop(mol, dm, s=s, verbose=0)
        z = np.array([mol.atom_charge(a) for a in range(mol.natm)], dtype=float)
        return z - np.asarray(chg, dtype=float)
    if scheme != "lowdin":
        raise ValueError(scheme)
    evals, evecs = scipy.linalg.eigh(s)
    s_half = (evecs * np.sqrt(evals)) @ evecs.T
    m = s_half @ dm @ s_half
    out = np.zeros(mol.natm)
    for a, (_sh0, _sh1, ao0, ao1) in enumerate(mol.aoslice_by_atom()):
        out[a] = np.trace(m[ao0:ao1, ao0:ao1])
    return out


def direct_mulliken(mol, s, dm):
    """``sum_{u in A} (dm S)_uu`` by hand, to check the mulliken_pop route."""
    per_ao = np.einsum("uv,uv->u", dm, s)
    out = np.zeros(mol.natm)
    for a, (_sh0, _sh1, ao0, ao1) in enumerate(mol.aoslice_by_atom()):
        out[a] = per_ao[ao0:ao1].sum()
    return out


def densities(mo, nocc, x, y):
    """AO-basis hole and particle densities of one root from its amplitudes."""
    c_occ, c_vir = mo[:, :nocc], mo[:, nocc:]
    t_hole = x @ x.T - y @ y.T
    t_part = x.T @ x - y.T @ y
    return c_occ @ t_hole @ c_occ.T, c_vir @ t_part @ c_vir.T


def run_case(key):
    fname, functionals, nstates, fragments = MOLECULES[key]
    atoms = read_xyz(MOLDIR / fname)
    mol = make_mol(atoms, BASIS)
    mol.max_memory = MAX_MEMORY_MB
    s = mol.intor("int1e_ovlp")
    b_coul = ri_factor_op(mol, RESPONSE_AUX, 0.0)
    rec = {
        "molecule": key,
        "xyz": f"testdata/molecules/{fname}",
        "basis": BASIS,
        "response_aux": RESPONSE_AUX,
        "n_states": nstates,
        "fragments": fragments,
        "pyscf_version": PYSCF_VERSION,
        "generator": "scripts/validation/gen_tddft_atom_character_refs.py",
        "cases": {},
    }
    for name in functionals:
        xc = FUNCTIONALS[name]
        mf, omega = run_scf(mol, xc, None, False)
        b_erf = {omega: ri_factor_op(mol, RESPONSE_AUX, omega)} if omega else {}
        ri = RiAo2mo(b_coul, b_erf)
        small_grid_blocks(mf)
        nocc = int((mf.mo_occ > 0).sum())
        nvir = mf.mo_occ.size - nocc
        a4, b4 = with_ri(tdscf.rhf, ri, lambda: tdscf.rhf.get_ab(mf))
        n = a4.shape[0] * a4.shape[1]
        a, b = a4.reshape(n, n), b4.reshape(n, n)
        case = {}
        for method in ("tda", "casida"):
            w, xs, ys = solve(a, b, method == "casida")
            w, xs, ys = w[:nstates], xs[:, :nstates], ys[:, :nstates]
            rows = {"mulliken": [], "lowdin": []}
            for k in range(nstates):
                x = xs[:, k].reshape(nocc, nvir)
                y = ys[:, k].reshape(nocc, nvir)
                dm_h, dm_p = densities(mf.mo_coeff, nocc, x, y)
                for scheme in ("mulliken", "lowdin"):
                    h = atom_weights(mol, s, dm_h, scheme)
                    p = atom_weights(mol, s, dm_p, scheme)
                    assert abs(h.sum() - 1.0) < 1e-9, (key, name, method, k, h.sum())
                    assert abs(p.sum() - 1.0) < 1e-9, (key, name, method, k, p.sum())
                    if scheme == "mulliken":
                        for dm, got in ((dm_h, h), (dm_p, p)):
                            direct = direct_mulliken(mol, s, dm)
                            assert np.allclose(got, direct, atol=1e-10), (key, k)
                    if fragments is not None:
                        for side in (h, p):
                            on = [side[f].sum() for f in fragments]
                            assert max(on) > 1.0 - LOCAL_TOL, (key, name, method, k, on)
                    rows[scheme].append(
                        {
                            "hole": [float(v) for v in h],
                            "particle": [float(v) for v in p],
                        }
                    )
            case[method] = {
                "omega_ev": [float(v * HARTREE2EV) for v in w],
                "partitions": rows,
            }
            print(
                f"  {key}/{name}/{method}: {case[method]['omega_ev'][:3]}",
                file=sys.stderr,
            )
        rec["cases"][name] = case
    return rec


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for key in MOLECULES:
        rec = run_case(key)
        path = OUTDIR / f"{key}_{BASIS}.json"
        path.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"wrote {path.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
