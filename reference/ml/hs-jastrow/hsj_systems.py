"""Systems, integrals (from ferric), local bases, references."""

import os, numpy as np
import ferric

CACHE = os.environ.get("HSJ_CACHE", "/home/user/ferric-ml/ms-hs-jastrow/cache")
ANG = 0.52917721092


def geometry(name, scale=1.0):
    """scale = R/Re."""
    if name == "H6":
        r = 0.9 * scale  # Angstrom, ~ H6 chain minimum
        atoms = [("H", (0, 0, i * r)) for i in range(6)]
    elif name == "H2O":
        import math

        r = 0.9572 * scale
        th = math.radians(104.52)
        atoms = [
            ("O", (0, 0, 0)),
            ("H", (r * math.sin(th / 2), 0, r * math.cos(th / 2))),
            ("H", (-r * math.sin(th / 2), 0, r * math.cos(th / 2))),
        ]
    elif name == "N2":
        r = 1.098 * scale
        atoms = [("N", (0, 0, 0)), ("N", (0, 0, r))]
    else:
        raise KeyError(name)
    return atoms


def make_mol(name, scale=1.0):
    atoms = geometry(name, scale)
    return ferric.Molecule.from_arrays(
        [a for a, _ in atoms], [c for _, c in atoms], units="angstrom"
    )


N_CORE = {"H6": 0, "H2O": 1, "N2": 2}


def load(name, basis, scale=1.0, frozen_core=None, local="boys"):
    """Return dict(h, eri, ec, na, nb, n, E_hf, E_fci, W) where h/eri are in the LOCAL
    orthonormal basis chi (rows of W = MO -> local overlap), Hamiltonian = ec + h.E + 1/2 eri."""
    nc = N_CORE[name] if frozen_core is None else frozen_core
    key = f"{CACHE}/{name}_{basis}_{scale:.3f}_fc{nc}_{local}.npz"
    if os.path.exists(key):
        z = np.load(key)
        return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    mol = make_mol(name, scale)
    bs = ferric.BasisSet.bundled(basis)
    nel = mol.nelec()
    nbf = ferric.AoIntegrals(mol, bs).nao
    nact = nbf - nc
    nocc = nel // 2 - nc
    r = ferric.run_casci(
        mol,
        bs,
        nact,
        (nocc, nocc),
        active_start=nc,
        compute_rdms=False,
        conv_thresh=1e-11,
        max_subspace=60,
        max_iter=500,
    )
    h, eri, Cact = (
        np.array(r.h_active),
        np.array(r.eri_active),
        np.array(r.mo_coeff_active),
    )
    ao = ferric.AoIntegrals(mol, bs)
    S = np.array(ao.overlap())
    if local == "boys":
        loc = ferric.boys_localize(mol, bs, Cact, max_iter=500)
        Cl = np.array(loc.c_loc())
    elif local == "mo":
        Cl = Cact  # J diagonal in the canonical RHF MO basis (control: Jastrow cannot act on HF here)
    elif local == "lowdin":
        assert nc == 0
        w, v = np.linalg.eigh(S)
        Cl = v @ np.diag(w**-0.5) @ v.T
    else:
        raise ValueError(local)
    W = Cact.T @ S @ Cl  # <MO_m | local_l>
    assert np.allclose(W.T @ W, np.eye(W.shape[1]), atol=1e-8), (
        "local basis not inside active space"
    )
    hl = W.T @ h @ W
    eril = np.einsum("abcd,ap,bq,cr,ds->pqrs", eri, W, W, W, W, optimize=True)
    out = dict(
        h=hl,
        eri=eril,
        ec=r.e_core,
        na=nocc,
        nb=nocc,
        n=nact,
        E_hf=r.rhf_energy,
        E_fci=r.e_total,
        W=W,
        h_mo=h,
        eri_mo=eri,
    )
    np.savez(key, **out)
    return out


def ccsd_ref(name, basis, scale=1.0, frozen_core=None, aux=None):
    nc = N_CORE[name] if frozen_core is None else frozen_core
    mol = make_mol(name, scale)
    bs = ferric.BasisSet.bundled(basis)
    aux = aux or {"sto-3g": "def2-universal-jkfit"}.get(basis, "def2-universal-jkfit")
    r = ferric.run_ccsd(mol, bs, ferric.BasisSet.bundled(aux), frozen_core=nc)
    return r
