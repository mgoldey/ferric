"""Direct RPA correlation energy by imaginary-frequency quadrature on ferric's
density-fitted MO tensors.

The PySCF ``gw.rpa.RPA`` pattern (Eshuis, Yarkony, Furche, JCP 132, 234114
(2010)). With fitted B^P_ia from ``AoIntegrals.df_mo(aux, C_occ, C_vir)`` and
Delta_ia = e_a - e_i on a closed-shell reference,

    Q_PQ(w) = 4 sum_ia B^P_ia B^Q_ia Delta_ia / (w^2 + Delta_ia^2),
    E_c = 1/(2 pi) int_0^inf dw ( ln det[1 + Q(w)] - tr Q(w) ).

The integral runs on Gauss-Legendre nodes t mapped to [0, inf) by
w = x0 (1 + t) / (1 - t) (PySCF's default nw = 40, x0 = 0.5). All electrons
are correlated. Hartree.

``routes_and_modes`` evaluates the same energy by the plasmon formula and the
ring amplitudes, and in a truncated set of static response modes (PDEP).

Run as a script: water/cc-pVDZ with cc-pVDZ-RI. E_c on 120 nodes equals the
exact dRPA of ``ferric.run_drpa`` (drCCD Riccati solve, no quadrature) to
1e-8 Ha; E_c on 40 nodes equals PySCF ``RPA`` on the same nodes to 1e-8 Ha
(reference numbers from scripts/gen_pyscf_block_ports_refs.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import ferric

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rhf_from_blocks import ROOT, WATER, rhf  # noqa: E402

PYSCF_REF = ROOT / "testdata" / "reference" / "block_ports_pyscf.json"


def legendre_frequencies(n: int, x0: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of the mapped Gauss-Legendre rule on [0, inf)."""
    if not x0 > 0.0:
        raise ValueError(f"x0 must be positive, got {x0!r}")
    t, w = np.polynomial.legendre.leggauss(n)
    return x0 * (1.0 + t) / (1.0 - t), w * 2.0 * x0 / (1.0 - t) ** 2


def drpa_corr(
    ints: ferric.AoIntegrals,
    aux: ferric.BasisSet,
    mf: dict,
    n_freq: int = 40,
    x0: float = 0.5,
) -> float:
    """dRPA correlation energy (Hartree) on the canonical RHF orbitals ``mf``."""
    nocc = int(np.count_nonzero(mf["mo_occ"]))
    c, e = mf["mo_coeff"], mf["mo_energy"]
    b = ints.df_mo(aux, c[:, :nocc], c[:, nocc:])
    b = b.reshape(b.shape[0], -1)
    delta = (e[None, nocc:] - e[:nocc, None]).ravel()
    e_corr = 0.0
    for w, wt in zip(*legendre_frequencies(n_freq, x0)):
        q = 4.0 * (b * (delta / (w * w + delta * delta))) @ b.T
        sign, logdet = np.linalg.slogdet(np.eye(len(q)) + q)
        assert sign > 0.0
        e_corr += wt / (2.0 * np.pi) * (logdet - np.trace(q))
    return float(e_corr)


def routes_and_modes(
    ints: ferric.AoIntegrals,
    aux: ferric.BasisSet,
    mf: dict,
    thresholds: tuple[float, ...] = (1e-2, 1e-4),
) -> dict:
    """The plasmon formula, the ring-amplitude (Riccati) iteration and the
    frequency integral in a truncated set of static response modes.

    With Delta the orbital-energy gaps and K_ia,jb = 2 (ia|jb):
    Omega^2 are the eigenvalues of D^1/2 (D + 2K) D^1/2 and
    E_c = (sum Omega - sum Delta - tr K) / 2; the amplitudes solve
    K + DT + TD + KT + TK + TKT = 0 with E_c = tr(KT) / 2; a threshold tau
    keeps the eigenvectors of Pi(0) with eigenvalue above tau.
    """
    nocc = int(np.count_nonzero(mf["mo_occ"]))
    c, e = mf["mo_coeff"], mf["mo_energy"]
    b = ints.df_mo(aux, c[:, :nocc], c[:, nocc:])
    b = b.reshape(b.shape[0], -1)
    delta = (e[None, nocc:] - e[:nocc, None]).ravel()
    k = 2.0 * b.T @ b

    root = np.sqrt(delta)
    m = root[:, None] * (np.diag(delta) + 2.0 * k) * root
    plasmon = 0.5 * (np.sqrt(np.linalg.eigvalsh(m)).sum() - delta.sum() - np.trace(k))

    pair = delta[:, None] + delta[None, :]
    t = np.zeros_like(k)
    for _ in range(100):
        kt = k @ t
        t_new = -(k + kt + kt.T + t @ kt) / pair
        change = np.abs(t_new - t).max()
        t = t_new
        if change < 1e-12:
            break
    assert change < 1e-12, "the Riccati iteration did not converge"

    def pi(u):
        return 4.0 * (b * (delta / (u * u + delta * delta))) @ b.T

    lam, modes = np.linalg.eigh(pi(0.0))
    truncated = {}
    for tau in thresholds:
        w = modes[:, lam > tau]
        total = 0.0
        for u, wt in zip(*legendre_frequencies(48)):
            q = w.T @ pi(u) @ w
            logdet = np.linalg.slogdet(np.eye(len(q)) + q)[1]
            total += wt / (2.0 * np.pi) * (logdet - np.trace(q))
        truncated[tau] = (w.shape[1], float(total))
    return {
        "plasmon": float(plasmon),
        "riccati": float(0.5 * np.sum(k * t)),
        "truncated": truncated,
    }


def main() -> None:
    mol = ferric.Molecule.from_xyz(str(WATER))
    bs = ferric.BasisSet.bundled("cc-pvdz")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    ints = ferric.AoIntegrals(mol, bs)
    mf = rhf(ints)
    e_120 = drpa_corr(ints, aux, mf, n_freq=120)
    ref = ferric.run_drpa(mol, bs, aux, scf_energy_conv=1e-11, scf_density_conv=1e-9)[
        "e_corr"
    ]
    print(f"numpy dRPA (120 nodes) {e_120:.10f}")
    print(f"run_drpa (exact)       {ref:.10f}   diff {e_120 - ref:.1e}")
    assert abs(e_120 - ref) < 1e-8
    pyscf_ref = json.loads(PYSCF_REF.read_text())["molecules"]["water"]["drpa"]
    e_40 = drpa_corr(ints, aux, mf, n_freq=pyscf_ref["nw"], x0=pyscf_ref["x0"])
    print(f"numpy dRPA (40 nodes)  {e_40:.10f}")
    print(f"PySCF RPA (40 nodes)   {pyscf_ref['e_corr']:.10f}")
    assert abs(e_40 - pyscf_ref["e_corr"]) < 1e-8
    other = routes_and_modes(ints, aux, mf)
    print(f"plasmon formula        {other['plasmon']:.10f}")
    print(f"Riccati amplitudes     {other['riccati']:.10f}")
    assert abs(other["plasmon"] - ref) < 1e-8
    assert abs(other["riccati"] - ref) < 1e-8
    for tau, (n_modes, e_tau) in other["truncated"].items():
        full = ferric.run_pdep_rpa(
            mol,
            bs,
            aux,
            trunc_thresh=tau,
            quadrature="gauss-legendre",
            n_quad=48,
            u0=0.5,
        )
        print(
            f"{n_modes:3d} modes (tau {tau:.0e})  {e_tau:.10f}   "
            f"run_pdep_rpa {full.e_rpa:.10f}"
        )
        assert abs(e_tau - full.e_rpa) < 1e-6
        assert e_tau > ref - 1e-9  # leaving modes out cannot lower the energy


if __name__ == "__main__":
    main()
