"""Integral builders and FCI references for the learned-CC prototype (ferric native build)."""

import numpy as np
import ferric
from ferric import Molecule, BasisSet, AoIntegrals, run_rhf, run_casci
from lcc import Ham, spin_orbital


def build(mol, bs_name="6-31g", nfc=0, nact=None, aux=None, df_fock=False):
    """Restricted active-space integrals: frozen-core effective h and (pq|rs) over canonical RHF
    orbitals nfc .. nfc+nact.  aux: build the ERIs from this RI basis (for the run_ccsd oracle)."""
    bs = BasisSet.bundled(bs_name)
    rh = run_rhf(mol, bs)
    C = np.asarray(rh.mo_coefficients())
    ints = AoIntegrals(mol, bs)
    nel = ints.nelec
    nocc = nel // 2
    nmo = C.shape[1]
    nact = nmo - nfc if nact is None else nact
    hc = ints.hcore()
    Cc = C[:, :nfc]
    if nfc:
        J, K = ints.jk(Cc @ Cc.T)
        heff_ao = hc + 2 * J - K
        ecore = ints.nuclear_repulsion() + np.einsum("pq,pq->", Cc @ Cc.T, hc + heff_ao)
    else:
        heff_ao = hc
        ecore = ints.nuclear_repulsion()
    Ca = C[:, nfc : nfc + nact]
    h = Ca.T @ heff_ao @ Ca
    if aux is None:
        eri = ints.ao2mo(Ca, Ca, Ca, Ca)
    else:
        B = ints.df_mo(BasisSet.bundled(aux), Ca, Ca)
        eri = np.einsum("Ppq,Prs->pqrs", B, B)
    return dict(
        h=h,
        eri=eri,
        nocc=nocc - nfc,
        nact=nact,
        ecore=ecore,
        ehf=rh.total_energy,
        eps=np.asarray(rh.orbital_energies())[nfc : nfc + nact],
        nfc=nfc,
        mol=mol,
        bs=bs,
    )


def ham_from(sysd):
    hso, d, no = spin_orbital(sysd["h"], sysd["eri"], sysd["nocc"])
    H = Ham(hso, d, no)
    return H


def fci_corr(mol, bs_name, nfc, nact, conv=1e-10):
    """E_FCI - E_HF in the active space (CASCI on canonical RHF orbitals)."""
    bs = BasisSet.bundled(bs_name)
    nel = mol.nelec()
    na = nel // 2 - nfc
    rc = run_casci(
        mol,
        bs,
        n_active=nact,
        n_elec_active=(na, na),
        active_start=nfc,
        compute_rdms=False,
        conv_thresh=conv,
    )
    return rc.e_total - rc.rhf_energy, rc


def mol_of(elems, xyz):
    return Molecule.from_arrays(elems, np.asarray(xyz, float), units="angstrom")
