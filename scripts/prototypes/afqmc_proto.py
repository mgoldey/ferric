#!/usr/bin/env python3
"""Auxiliary-field QMC on ferric's density-fitted integrals (numpy prototype).

Derivation, thresholds and results: afqmc_derivation.md, next to this file.

    OPENBLAS_NUM_THREADS=1 python afqmc_proto.py checks      # deterministic
    OPENBLAS_NUM_THREADS=1 python afqmc_proto.py replay      # FCI-space replay
    OPENBLAS_NUM_THREADS=1 python afqmc_proto.py mutants     # break it on purpose
    OPENBLAS_NUM_THREADS=1 python afqmc_proto.py free h2 --dt 0.02 --walkers 100000
    OPENBLAS_NUM_THREADS=1 python afqmc_proto.py phaseless water --dt 0.01 --walkers 400

Needs ferric, numpy, scipy and PySCF. ferric supplies the three-index integrals
and metric; PySCF supplies hcore (on ferric's own basis shells), full CI and the
SCF on the fitted integrals.
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass

import numpy as np
from pyscf import ao2mo, fci, gto, scf
from pyscf.fci import cistring
from scipy.linalg import expm

import ferric

# Deliberate defects, switched on by the `mutants` command only.
MUTANTS: set[str] = set()

SYSTEMS = {
    # name: (geometry in Angstrom, orbital basis)
    "h2": ("H 0 0 0; H 0 0 0.7414", "sto-3g"),
    "h2-631g": ("H 0 0 0; H 0 0 0.7414", "6-31g"),
    "h2-stretched": ("H 0 0 0; H 0 0 2.2", "sto-3g"),
    "h4": ("H 0 0 0; H 0 0 1.0; H 0 0 2.0; H 0 0 3.0", "sto-3g"),
    "water": ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "sto-3g"),
    "water-631g": ("O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692", "6-31g"),
}
AUX = "def2-universal-jkfit"
warnings.filterwarnings("ignore", message="Function mol.dumps drops attribute")


# --------------------------------------------------------------------- integrals


def ferric_molecule(geometry):
    atoms = [a.strip() for a in geometry.split(";")]
    return ferric.Molecule.from_xyz_string(
        "\n".join([str(len(atoms)), "", *atoms]), 0, 1
    )


def pyscf_on_ferric_shells(mol, basis):
    """A PySCF molecule with ferric's shells and the permutation to ferric AO order."""
    symbols, coords, numbers = mol.symbols(), mol.coords_bohr(), mol.atomic_numbers()
    labels = [f"{s}{i}" for i, s in enumerate(symbols)]
    pbasis, blocks = {}, []  # blocks: (atom, l, size) in ferric order
    for i, (label, z) in enumerate(zip(labels, numbers)):
        shells = basis.shells(z)
        pbasis[label] = [[l, *[list(p) for p in zip(e, c)]] for l, _, e, c in shells]
        for l, pure, _, _ in shells:
            size = 2 * l + 1 if (pure or l < 2) else (l + 1) * (l + 2) // 2
            blocks.append((i, l, size))
    pmol = gto.M(
        atom=[[label, list(c)] for label, c in zip(labels, coords)],
        basis=pbasis,
        unit="Bohr",
        cart=False,
    )
    # PySCF groups each atom's shells by l (stable); ferric keeps file order.
    offset, ferric_offsets = 0, []
    for _, _, size in blocks:
        ferric_offsets.append(offset)
        offset += size
    order = sorted(range(len(blocks)), key=lambda k: (blocks[k][0], blocks[k][1]))
    perm = np.empty(offset, dtype=int)  # perm[ferric index] = pyscf index
    p = 0
    for k in order:
        size = blocks[k][2]
        perm[ferric_offsets[k] : ferric_offsets[k] + size] = np.arange(p, p + size)
        p += size
    return pmol, perm


@dataclass
class Ham:
    """H = enuc + sum h_pq E_pq + 1/2 sum_P sum B_pq B_rs a+_p a+_r a_s a_q."""

    enuc: float
    h: np.ndarray  # (M, M)
    B: np.ndarray  # (nP, M, M), each symmetric
    nelec: tuple[int, int]
    lbar: np.ndarray = None  # mean-field subtraction <L_P>
    hp: np.ndarray = None  # one-body matrix of the mean-field subtracted form
    e0: float = 0.0

    def __post_init__(self):
        na, nb = self.nelec
        if self.lbar is None:  # <L_P> of the determinant of the lowest orbitals
            self.lbar = np.einsum("Pii->P", self.B[:, :na, :na]) + np.einsum(
                "Pii->P", self.B[:, :nb, :nb]
            )
        self.set_shift(self.lbar)

    def set_shift(self, lbar):
        """hp = h - 1/2 sum B B + sum lbar B ; e0 = enuc - 1/2 sum lbar^2."""
        self.lbar = np.asarray(lbar, float)
        normal = -0.5 * np.einsum("Ppr,Prq->pq", self.B, self.B)
        if "no_normal_ordering" in MUTANTS:
            normal = 0 * normal
        self.hp = self.h + normal + np.einsum("P,Ppq->pq", self.lbar, self.B)
        self.e0 = self.enuc - 0.5 * self.lbar @ self.lbar

    @property
    def norb(self):
        return self.h.shape[0]

    def eri(self):
        return np.einsum("Ppq,Prs->pqrs", self.B, self.B, optimize=True)


def build(name, compress=True):
    """DF Hamiltonian of a system in the MO basis of ferric's exact-integral RHF."""
    geometry, basis_name = SYSTEMS[name]
    mol = ferric_molecule(geometry)
    basis = ferric.BasisSet.bundled(basis_name)
    aux = ferric.BasisSet.bundled(AUX)
    C = np.asarray(ferric.run_rhf(mol, basis, density_conv=1e-10).mo_coefficients())
    pmol, perm = pyscf_on_ferric_shells(mol, basis)
    S = pmol.intor("int1e_ovlp")[np.ix_(perm, perm)]
    hao = (pmol.intor("int1e_kin") + pmol.intor("int1e_nuc"))[np.ix_(perm, perm)]
    err = np.abs(C.T @ S @ C - np.eye(C.shape[1])).max()
    if err > 1e-8:
        raise RuntimeError(f"AO order or basis mismatch: |C'SC - 1| = {err:.1e}")
    eri3 = ferric.compute_eri3_mo(mol, basis, aux, C, C)
    v, U = np.linalg.eigh(ferric.compute_metric_2c(mol, basis, aux))
    if v[0] < 1e-10 * v[-1]:
        raise RuntimeError("fitting metric is ill conditioned")
    B = (U / np.sqrt(v)) @ (U.T @ eri3.reshape(len(v), -1))
    M = C.shape[1]
    if compress:  # rotate the auxiliary fields and drop exact null directions
        u, s, vt = np.linalg.svd(B, full_matrices=False)
        keep = s > 1e-10 * s[0]
        B = s[keep, None] * vt[keep]
    B = B.reshape(-1, M, M)
    B = 0.5 * (B + B.transpose(0, 2, 1))
    nelec = mol.nelec()
    na = nelec // 2
    ham = Ham(mol.nuclear_repulsion(), C.T @ hao @ C, B, (na, nelec - na))
    ham.name, ham.mol, ham.basis, ham.aux = name, mol, basis, aux
    return ham


def scf_on_integrals(ham, unrestricted=False):
    """SCF on exactly (h, sum B B). Returns (energy, Ta, Tb, mean-field object)."""
    M = ham.norb
    m = gto.M(verbose=0)
    m.nelectron = sum(ham.nelec)
    m.spin = ham.nelec[0] - ham.nelec[1]
    m.incore_anyway = True
    m.nao = M
    m.nao_nr = lambda *a: M
    mf = scf.UHF(m) if unrestricted else scf.RHF(m)
    mf.get_hcore = lambda *a: ham.h
    mf.get_ovlp = lambda *a: np.eye(M)
    mf.energy_nuc = lambda *a: ham.enuc
    mf._eri = ao2mo.restore(8, ham.eri(), M)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    na, nb = ham.nelec
    dm = np.zeros((M, M))
    dm[:na, :na] = np.eye(na)
    if unrestricted:  # broken-symmetry guess
        da, db = dm.copy(), dm.copy()
        mix = np.eye(M)
        c = np.cos(0.6), np.sin(0.6)
        mix[np.ix_([na - 1, na], [na - 1, na])] = [[c[0], -c[1]], [c[1], c[0]]]
        da = mix[:, :na] @ mix[:, :na].T
        db = mix.T[:, :nb] @ mix.T[:, :nb].T
        mf = mf.newton()
        mf.kernel((da, db))
        return mf.e_tot, mf.mo_coeff[0][:, :na], mf.mo_coeff[1][:, :nb], mf
    mf = mf.newton()
    mf.kernel(2 * dm)
    return mf.e_tot, mf.mo_coeff[:, :na], mf.mo_coeff[:, :nb], mf


def rhf_trial(ham):
    _, ta, tb, _ = scf_on_integrals(ham)
    return Trial(ham, [(1.0, ta, tb)])


def fci_solve(ham):
    """Full CI on the same (h, sum B B)."""
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    e, c = solver.kernel(
        ham.h, ham.eri(), ham.norb, ham.nelec, ecore=ham.enuc, max_memory=1500
    )
    return e, c


# ----------------------------------------------------------------------- trial


class Trial:
    """sum_k c_k |Ta_k Tb_k>, real orbitals; one determinant for RHF or UHF."""

    def __init__(self, ham, dets):
        self.ham = ham
        self.dets = []
        for c, ta, tb in dets:
            spins = []
            for t in (ta, tb):
                bh = np.einsum("mi,Pmn->Pin", t, ham.B, optimize=True)  # T' B
                spins.append((t, bh.reshape(-1, ham.norb), t.T @ ham.h))
            self.dets.append((c, spins))

    def overlap(self, phi):
        """<T|phi> for walkers phi = (phi_a, phi_b), each (nw, M, n)."""
        total = 0
        for c, spins in self.dets:
            o = c
            for (t, _, _), p in zip(spins, phi):
                o = o * np.linalg.det(t.T @ p)
            total = total + o
        return total

    def estimate(self, phi, energy=True):
        """Mixed estimators: <T|phi>, <T|L_P|phi>/<T|phi>, <T|H|phi>/<T|phi>."""
        nw = phi[0].shape[0]
        npf = self.ham.B.shape[0]
        ovl, Lsum, Esum = 0, 0, 0
        for c, spins in self.dets:
            o = c * np.ones(nw, complex)
            L = np.zeros((nw, npf), complex)
            one = np.zeros(nw, complex)
            exch = np.zeros(nw, complex)
            for (t, bh, th), p in zip(spins, phi):
                n = t.shape[1]
                ov = t.T @ p
                o *= np.linalg.det(ov)
                theta = p @ np.linalg.inv(ov)  # (nw, M, n); G = theta T'
                x = (bh @ theta).reshape(nw, npf, n, n)  # T' B_P theta
                L += np.einsum("wPii->wP", x)
                if energy:
                    one += np.einsum("im,wmi->w", th, theta)
                    exch += np.einsum("wPij,wPji->w", x, x, optimize=True)
            ovl = ovl + o
            Lsum = Lsum + o[:, None] * L
            if energy:
                e = self.ham.enuc + one + 0.5 * (np.sum(L * L, axis=1) - exch)
                Esum = Esum + o * e
        return ovl, Lsum / ovl[:, None], (Esum / ovl if energy else None)


# ------------------------------------------------------------------ propagation


class Propagator:
    def __init__(self, ham, dt, order=8, biased=True):
        self.ham, self.dt, self.order, self.biased = ham, dt, order, biased
        w, U = np.linalg.eigh(ham.hp)
        self.half = (U * np.exp(-0.5 * dt * w)) @ U.T  # exp(-dt hp / 2)
        self.Bflat = ham.B.reshape(len(ham.B), -1)

    def apply(self, phi, y):
        """exp(-dt hp/2) exp(i sqrt(dt) y.B) exp(-dt hp/2) phi, per walker."""
        M = self.ham.norb
        A = 1j * np.sqrt(self.dt) * (y @ self.Bflat).reshape(len(y), M, M)
        out = []
        for p in phi:
            p = self.half @ p
            term = p
            total = p.copy()
            for k in range(1, self.order + 1):
                term = A @ term / k
                total += term
            out.append(self.half @ total)
        return out

    def force_bias(self, Lmix, bound=1.0):
        """xbar_P = -i sqrt(dt) (<L_P>_mix - lbar_P), modulus capped at `bound`."""
        xbar = -1j * np.sqrt(self.dt) * (Lmix - self.ham.lbar)
        if not self.biased:
            return 0 * xbar
        if "flip_force_bias" in MUTANTS:
            xbar = -xbar
        if bound is None:
            return xbar
        return xbar / np.maximum(1.0, np.abs(xbar) / bound)

    def step(self, trial, phi, x, ovl, Lmix):
        """One importance-sampled step.

        Returns new walkers, the overlap-and-scalar log ratio (whose imaginary
        part is the phaseless angle) and cfb = x.xbar - xbar.xbar/2.
        """
        xbar = self.force_bias(Lmix)
        y = x - xbar
        new = self.apply(phi, y)
        new_ovl = trial.overlap(new)
        cmf = -1j * np.sqrt(self.dt) * (y @ self.ham.lbar)
        log_ratio = np.log(new_ovl / ovl) + cmf
        cfb = np.sum(x * xbar, axis=1) - 0.5 * np.sum(xbar * xbar, axis=1)
        return new, log_ratio, cfb


class Fields:
    """One independent normal stream per walker slot, keyed on (seed, walker)."""

    def __init__(self, seed, walkers, nfield, chunk=50):
        self.gen = [np.random.Generator(np.random.Philox(key=[seed, w])) for w in walkers]
        self.shape, self.i, self.chunk = (chunk, nfield), chunk, chunk

    def next(self):
        if self.i == self.chunk:
            self.buf = np.stack([g.standard_normal(self.shape) for g in self.gen])
            self.i = 0
        self.i += 1
        return self.buf[:, self.i - 1]


def initial_walkers(trial, nw):
    _, spins = trial.dets[0]
    return [np.repeat(t[None].astype(complex), nw, axis=0) for t, _, _ in spins]


def orthonormalise(phi):
    return [np.linalg.qr(p)[0] for p in phi]


# ------------------------------------------------------------- free projection


def free_projection(
    ham,
    trial,
    dt,
    betas,
    walkers,
    seed=1,
    batch=2000,
    qr_every=5,
    verbose=False,
    biased=True,
):
    """No constraint: complex weights, E(beta) = sum W E_L / sum W.

    Returns per-batch sum W E_L, sum W and sum |W|, each (nbatch, nbeta).
    Seeds give disjoint streams, so batches of several seeds can be pooled.
    """
    prop = Propagator(ham, dt, biased=biased)
    marks = [int(round(b / dt)) for b in betas]
    nbatch = max(20, walkers // batch)
    per = walkers // nbatch
    num = np.zeros((nbatch, len(betas)), complex)
    den = np.zeros((nbatch, len(betas)), complex)
    mod = np.zeros((nbatch, len(betas)))
    t0 = time.time()
    for b in range(nbatch):
        fields = Fields(seed, range(b * per, (b + 1) * per), len(ham.B))
        phi = initial_walkers(trial, per)
        logw = np.zeros(per, complex)
        ovl, Lmix, _ = trial.estimate(phi, energy=False)
        for step in range(1, marks[-1] + 1):
            phi, log_ratio, cfb = prop.step(trial, phi, fields.next(), ovl, Lmix)
            logw += log_ratio + cfb - dt * ham.e0
            if step % qr_every == 0:
                phi = orthonormalise(phi)  # weight ratios are scale free
            measure = step in marks
            ovl, Lmix, el = trial.estimate(phi, energy=measure)
            if measure:
                j = marks.index(step)
                # one common reference keeps exp() in range in every batch
                w = np.exp(logw + betas[j] * trial.eref)
                num[b, j] = np.sum(w * el)
                den[b, j] = np.sum(w)
                mod[b, j] = np.sum(np.abs(w))
        if verbose and b == 0:
            print(f"  batch 0 of {nbatch}: {time.time() - t0:.1f} s", flush=True)
    return num, den, mod


def jackknife(num, den):
    """Ratio estimate and error from independent batches."""
    n = len(num)
    full = (num.sum(0) / den.sum(0)).real
    loo = ((num.sum(0) - num) / (den.sum(0) - den)).real
    err = np.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0))
    return full, err


def exact_beta(ham, trial_det_ci, betas):
    """<T|H e^(-beta H)|T> / <T|e^(-beta H)|T> in the determinant space."""
    H = fci_matrix(ham)
    w, U = np.linalg.eigh(H)
    a = (U.T @ trial_det_ci.ravel()) ** 2
    return np.array(
        [np.sum(a * w * np.exp(-b * (w - w[0]))) / np.sum(a * np.exp(-b * (w - w[0]))) for b in betas]
    )


# ------------------------------------------------------------------- phaseless


def comb(weights, u):
    """Reconfiguration: parent index of each new walker."""
    cum = np.cumsum(weights)
    points = (u + np.arange(len(weights))) * cum[-1] / len(weights)
    return np.searchsorted(cum, points)


def phaseless(
    ham,
    trial,
    dt,
    walkers,
    beta_eq,
    beta_run,
    seed=1,
    block=0.5,
    qr_time=0.1,
    pop_time=0.2,
    verbose=False,
    start=None,
):
    """Phaseless AFQMC. Returns per-block (sum w E, sum w) after equilibration."""
    prop = Propagator(ham, dt)
    nsteps = int(round((beta_eq + beta_run) / dt))
    neq = int(round(beta_eq / dt))
    every = lambda t: max(1, int(round(t / dt)))
    qr_every, pop_every, per_block = every(qr_time), every(pop_time), every(block)
    measure_every = every(0.1)
    fields = Fields(seed, range(walkers), len(ham.B))
    comb_rng = np.random.Generator(np.random.Philox(key=[seed, 2**63]))
    phi = initial_walkers(trial, walkers) if start is None else start
    weight = np.ones(walkers)
    ovl, Lmix, el = trial.estimate(phi)
    e_shift = el[0].real
    cap = np.sqrt(2.0 / dt)  # hybrid energy bound; removed as dt -> 0
    blocks, num, den = [], 0.0, 0.0
    log_norm = 0.0
    for step in range(1, nsteps + 1):
        phi, log_ratio, cfb = prop.step(trial, phi, fields.next(), ovl, Lmix)
        hybrid = -(log_ratio + cfb).real / dt + ham.e0
        hybrid = np.clip(hybrid, e_shift - cap, e_shift + cap)
        angle = log_ratio.imag
        weight *= np.exp(-dt * (hybrid - e_shift)) * np.maximum(0.0, np.cos(angle))
        if step % qr_every == 0:
            phi = orthonormalise(phi)
        measure = step % measure_every == 0
        ovl, Lmix, el = trial.estimate(phi, energy=measure)
        if measure:
            el = np.clip(el.real, e_shift - cap, e_shift + cap)
            if step > neq:
                num += np.sum(weight * el)
                den += np.sum(weight)
            estimate = np.sum(weight * el) / np.sum(weight)
        if step % pop_every == 0:
            total = weight.sum()
            parents = comb(weight, comb_rng.random())
            phi = [p[parents] for p in phi]
            ovl, Lmix = ovl[parents], Lmix[parents]
            weight = np.ones(walkers)
            log_norm += np.log(total / walkers)
            # feedback: aim the total weight back at the number of walkers
            e_shift = 0.9 * e_shift + 0.1 * (
                estimate - np.log(total / walkers) / (pop_every * dt)
            )
        if step > neq and (step - neq) % per_block == 0:
            blocks.append((num, den))
            num, den = 0.0, 0.0
            if verbose and len(blocks) % 50 == 0:
                e, err = ratio_error(np.array(blocks))
                print(f"  block {len(blocks)}: {e:.6f} +- {err:.6f}", flush=True)
    return np.array(blocks)


def ratio_error(blocks, size=1):
    """sum(num)/sum(den) and its error with `size` consecutive blocks merged."""
    n = len(blocks) // size
    m = blocks[: n * size].reshape(n, size, 2).sum(1)
    num, den = m[:, 0], m[:, 1]
    e = num.sum() / den.sum()
    r = (num - e * den) / den.mean()
    return e, np.sqrt(np.sum(r**2) / (n * (n - 1)))


def blocking(blocks):
    """Flyvbjerg-Petersen table and whether the error has stopped rising.

    Plateau: the first level whose next level is higher by less than that
    level's own uncertainty, err / sqrt(2 (n - 1)). Reports the larger of the two.
    """
    rows, size = [], 1
    while len(blocks) // size >= 16 or size == 1:
        n = len(blocks) // size
        _, err = ratio_error(blocks, size)
        rows.append((size, n, err, err / np.sqrt(2 * (n - 1))))
        size *= 2
    for a, b in zip(rows, rows[1:]):
        if b[2] - a[2] <= a[3]:
            return rows, max(a[2], b[2]), True
    return rows, max(r[2] for r in rows), False


# ------------------------------------------------ determinant-space reference


def det_to_ci(pa, pb):
    """FCI coefficient matrix (alpha string x beta string) of one determinant."""

    def spin(p):
        M, n = p.shape
        strings = cistring.make_strings(range(M), n)
        rows = [[i for i in range(M) if s >> i & 1] for s in strings]
        return np.array([np.linalg.det(p[r]) for r in rows])

    return np.outer(spin(pa), spin(pb))


class CISpace:
    """The same operators acting on FCI vectors, through PySCF's contraction code.

    Shares nothing with Trial or Propagator.apply: no Green's function, no
    Sherman-Morrison formulae, no orbital rotation.
    """

    def __init__(self, ham):
        self.ham, self.M, self.ne = ham, ham.norb, ham.nelec

    def one(self, f, c):
        """sum f_pq E_pq |c> for real or complex f and c."""
        out = 0
        for fp, pf in ((f.real, 1), (f.imag, 1j)):
            if np.any(fp):
                for cp, cf in ((c.real, 1), (c.imag, 1j)):
                    out = out + pf * cf * fci.direct_spin1.contract_1e(
                        fp, np.ascontiguousarray(cp), self.M, self.ne
                    )
        return out + 0 * c

    def exp_one(self, f, c, order=40):
        term, total = c, c.copy()
        for k in range(1, order + 1):
            term = self.one(f, term) / k
            total = total + term
            if np.abs(term).max() < 1e-17:
                break
        return total

    def H(self, c):
        ham = self.ham
        h2 = fci.direct_spin1.absorb_h1e(ham.h, ham.eri(), self.M, self.ne, 0.5)
        out = 0
        for cp, cf in ((c.real, 1), (c.imag, 1j)):
            out = out + cf * fci.direct_spin1.contract_2e(
                h2, np.ascontiguousarray(cp), self.M, self.ne
            )
        return out + ham.enuc * c


def fci_matrix(ham):
    space = CISpace(ham)
    na = cistring.num_strings(ham.norb, ham.nelec[0])
    nb = cistring.num_strings(ham.norb, ham.nelec[1])
    eye = np.eye(na * nb)
    return np.array([space.H(e.reshape(na, nb)).real.ravel() for e in eye]).T


def trial_ci(trial):
    return sum(c * det_to_ci(s[0][0], s[1][0]) for c, s in trial.dets)


def replay(ham, trial, dt=0.02, nsteps=50, seed=3, nw=2):
    """Same fields, two implementations; phaseless weights step by step.

    Returns the largest differences in log weight, local energy and force bias.
    """
    prop = Propagator(ham, dt, order=14)
    space = CISpace(ham)
    T = trial_ci(trial)
    HT = space.H(T.astype(complex))
    LT = [space.one(B, T.astype(complex)) for B in ham.B]  # B_P symmetric
    half = -0.5 * dt * ham.hp
    fields = Fields(seed, range(nw), len(ham.B))
    phi = initial_walkers(trial, nw)
    psi = [det_to_ci(phi[0][w], phi[1][w]) for w in range(nw)]
    ovl, Lmix, el = trial.estimate(phi)
    dlog = de = dfb = 0.0
    logw, logw_ci = np.zeros(nw), np.zeros(nw)
    for _ in range(nsteps):
        x = fields.next()
        phi, log_ratio, cfb = prop.step(trial, phi, x, ovl, Lmix)
        logw += (log_ratio + cfb).real - dt * ham.e0 + np.log(np.cos(log_ratio.imag).clip(1e-300))
        for w in range(nw):
            o = np.vdot(T, psi[w])
            v = np.array([np.vdot(l, psi[w]) / o for l in LT]) - ham.lbar
            xbar = -1j * np.sqrt(dt) * v
            xbar /= np.maximum(1.0, np.abs(xbar))
            dfb = max(dfb, np.abs(xbar - prop.force_bias(Lmix)[w]).max())
            y = x[w] - xbar
            c = space.exp_one(half, psi[w])
            c = space.exp_one(1j * np.sqrt(dt) * np.einsum("P,Ppq->pq", y, ham.B), c)
            c = space.exp_one(half, c)
            scalar = np.exp(-1j * np.sqrt(dt) * (y @ ham.lbar))
            ratio = np.vdot(T, c) * scalar / o
            imp = ratio * np.exp(x[w] @ xbar - 0.5 * xbar @ xbar - dt * ham.e0)
            logw_ci[w] += np.log(abs(imp)) + np.log(max(np.cos(np.angle(ratio)), 1e-300))
            psi[w] = c
        ovl, Lmix, el = trial.estimate(phi)
        for w in range(nw):
            e_ci = np.vdot(HT, psi[w]) / np.vdot(T, psi[w])
            de = max(de, abs(e_ci - el[w]))
        dlog = max(dlog, np.abs(logw - logw_ci).max())
    return dlog, de, dfb


# --------------------------------------------------------- deterministic checks


def random_walkers(ham, nw, seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    out = []
    for n in ham.nelec:
        base = np.eye(ham.norb)[:, :n]
        noise = rng.standard_normal((2, nw, ham.norb, n))
        out.append(base + scale * (noise[0] + 1j * noise[1]))
    return out


def quadrature_order(ham, nfield, dts=(0.01, 0.005, 0.0025, 0.00125), points=None):
    """Error of the field-averaged propagator against expm(-dt H).

    Keeps the first `nfield` auxiliary fields, so that the average is a tensor
    product Gauss-Hermite quadrature.
    """
    points = points or (24 if nfield < 3 else 12)
    small = Ham(ham.enuc, ham.h, ham.B[:nfield], ham.nelec)
    H = fci_matrix(small)  # built from h and the integrals only, not from hp
    x1, w1 = np.polynomial.hermite_e.hermegauss(points)
    w1 = w1 / w1.sum()
    grids = np.meshgrid(*[x1] * nfield, indexing="ij")
    X = np.stack([g.ravel() for g in grids], axis=1)
    W = np.prod(np.meshgrid(*[w1] * nfield, indexing="ij"), axis=0).ravel()
    phi = random_walkers(small, 1, seed=5)
    start = det_to_ci(phi[0][0], phi[1][0])
    errors = []
    for dt in dts:
        prop = Propagator(small, dt, order=24)
        rep = [np.repeat(p, len(X), axis=0) for p in phi]
        new = prop.apply(rep, X)
        scalar = np.exp(-1j * np.sqrt(dt) * (X @ small.lbar) - dt * small.e0)
        avg = sum(
            W[k] * scalar[k] * det_to_ci(new[0][k], new[1][k]) for k in range(len(X))
        )
        exact = expm(-dt * H) @ start.ravel()
        errors.append(np.linalg.norm(avg.ravel() - exact))
    slope = np.polyfit(np.log(dts), np.log(errors), 1)[0]
    return np.array(errors), slope


def checks(verbose=True):
    """Deterministic checks. Returns {name: (value, tolerance, passed)}."""
    out = {}

    def record(name, value, tol, ok=None):
        ok = bool(abs(value) <= tol) if ok is None else bool(ok)
        out[name] = (value, tol, ok)
        if verbose:
            print(f"  {'pass' if ok else 'FAIL'}  {name:52s} {value: .3e}  (tol {tol:g})")

    for name in ("h2", "h2-631g", "water"):
        ham = build(name)
        e_scf, ta, tb, _ = scf_on_integrals(ham)
        if name == "water":
            full = build(name, compress=False)
            record(
                f"{name}: field compression changes (pq|rs) by",
                np.abs(full.eri() - ham.eri()).max(),
                1e-10,
            )
        # ferric's own RI-J/RI-K SCF is an independent construction of the DF energy
        ri = ferric.run_rhf(
            ham.mol, ham.basis, df_j_aux=ham.aux, df_k_aux=ham.aux, density_conv=1e-10
        )
        record(f"{name}: RHF(rebuilt) - ferric RI-JK RHF", e_scf - ri.total_energy, 1e-7)
        trial = Trial(ham, [(1.0, ta, tb)])
        # rebuilt H = e0 + hp + 1/2 sum (L - lbar)^2, evaluated on the trial
        T = trial_ci(trial).astype(complex)
        space = CISpace(ham)
        hT = ham.e0 * T + space.one(ham.hp, T)
        for B, l in zip(ham.B, ham.lbar):
            v = space.one(B, T) - l * T
            hT = hT + 0.5 * (space.one(B, v) - l * v)
        record(f"{name}: <T|H_rebuilt|T> - E_SCF", np.vdot(T, hT).real - e_scf, 1e-8)
        phi = [ta[None].astype(complex), tb[None].astype(complex)]
        el = trial.estimate(phi)[2][0]
        record(f"{name}: local energy of the trial - E_SCF", abs(el - e_scf), 1e-8)
        # local energy of arbitrary complex walkers against the CI-space value
        phi = random_walkers(ham, 3)
        el = trial.estimate(phi)[2]
        HT = space.H(T)
        ref = [np.vdot(HT, c) / np.vdot(T, c) for c in map(det_to_ci, *phi)]
        record(f"{name}: local energy, random walkers, vs CI space", np.abs(el - ref).max(), 1e-8)
        # one-body propagator against scipy expm
        prop = Propagator(ham, 0.01)
        record(
            f"{name}: exp(-dt hp/2) vs scipy expm",
            np.abs(prop.half - expm(-0.005 * ham.hp)).max(),
            1e-10,
        )
        y = (np.random.default_rng(1).standard_normal((2, 3, len(ham.B))) * [[[1]], [[0.5]]])
        y = y[0] + 1j * y[1]
        got = prop.apply(phi, y)[0]
        ref = [
            prop.half @ expm(0.1j * np.einsum("P,Ppq->pq", yk, ham.B)) @ prop.half @ p
            for yk, p in zip(y, phi[0])
        ]
        record(f"{name}: Taylor propagator (dt=0.01) vs expm", np.abs(got - ref).max(), 1e-10)
        # the force bias cancels the term of log(weight) linear in the field
        phi = [p[None].astype(complex) for p in (ta, tb)]
        excited = prop.apply(phi, 6 * y[:1].real)
        ovl, Lmix, _ = trial.estimate(excited, energy=False)
        slopes = []
        for dt in (1e-4, 1e-6):
            p = Propagator(ham, dt)
            def logw(x):
                _, r, c = p.step(trial, excited, x[None], ovl, Lmix)
                return (r + c)[0]
            eye = 1e-3 * np.eye(len(ham.B))
            grad = np.array([(logw(e) - logw(-e)) / 2e-3 for e in eye])
            slopes.append(np.abs(grad).max() / np.sqrt(dt))
        record(f"{name}: |d log w / dx| / sqrt(dt) at dt=1e-6", slopes[1], 1e-2)

    # one field: only the splitting of hp from the field remains, O(dt^3).
    # Several non-commuting fields: their commutators enter at O(dt^2).
    for name, nfield, order in (("h2-631g", 1, 3), ("h2-631g", 2, 2), ("h2", 3, 2)):
        err, slope = quadrature_order(build(name), nfield)
        record(
            f"{name}: quadrature, {nfield} field(s), order of the error",
            slope,
            0.3,
            ok=abs(slope - order) <= 0.3,
        )
        if verbose:
            print("        errors", " ".join(f"{e:.2e}" for e in err))

    # the shift of the field and exp(x.xbar - xbar.xbar/2) is an identity: the
    # weighted quadrature over one field must give the same average with or without
    full = build("h2-631g")
    ham = Ham(full.enuc, full.h, full.B[1:2], full.nelec)
    trial = rhf_trial(full)
    trial = Trial(ham, [(1.0, *[s[0] for s in trial.dets[0][1]])])
    x, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    phi = [np.repeat(p, len(x), axis=0) for p in random_walkers(ham, 1, seed=2, scale=1.0)]
    ovl, Lmix, _ = trial.estimate(phi, energy=False)
    means = []
    for biased in (True, False):
        prop = Propagator(ham, 0.05, order=24, biased=biased)
        _, ratio, cfb = prop.step(trial, phi, x[:, None], ovl, Lmix)
        means.append(np.sum(w * np.exp(ratio + cfb)))
    shift = np.abs(Propagator(ham, 0.05).force_bias(Lmix)).max()
    diff = abs(means[0] - means[1])
    record(
        "h2-631g: force-bias shift leaves the average unchanged",
        diff,
        1e-10,
        ok=diff <= 1e-10 and shift > 1e-2,  # and the shift must be a real one
    )

    # exact trial: every local energy equals the FCI energy (H2, two determinants)
    ham = build("h2")
    e_fci, c = fci_solve(ham)
    u, s, vt = np.linalg.svd(c)
    exact = Trial(ham, [(s[k], u[:, k : k + 1], vt[k : k + 1].T) for k in range(2)])
    el = exact.estimate(random_walkers(ham, 5))[2]
    record("h2: exact trial, local energy - E_FCI", np.abs(el - e_fci).max(), 1e-9)

    # the whole phaseless loop with the exact trial: no bias, no variance
    for name in ("h2", "h2-stretched"):
        ham = build(name)
        e_fci, c = fci_solve(ham)
        u, s, vt = np.linalg.svd(c)
        exact = Trial(ham, [(s[k], u[:, k : k + 1], vt[k : k + 1].T) for k in range(2)])
        # start off the trial: a determinant of an exact trial can be orthogonal to it
        start = orthonormalise(random_walkers(ham, 20, seed=8, scale=0.1))
        start = [p.real.astype(complex) for p in start]
        blocks = phaseless(ham, exact, 0.02, 20, 1.0, 3.0, seed=2, start=start)
        record(
            f"{name}: phaseless with the exact trial - E_FCI",
            np.abs(blocks[:, 0] / blocks[:, 1] - e_fci).max(),
            1e-9,
        )

    # UHF trial on stretched H2: local energy equals the UHF energy
    ham = build("h2-stretched")
    e_u, ta, tb, _ = scf_on_integrals(ham, unrestricted=True)
    e_r = scf_on_integrals(ham)[0]
    trial = Trial(ham, [(1.0, ta, tb)])
    el = trial.estimate([ta[None].astype(complex), tb[None].astype(complex)])[2][0]
    record("h2 stretched: UHF local energy - E_UHF", abs(el - e_u), 1e-8)
    record("h2 stretched: E_UHF - E_RHF (must be negative)", e_u - e_r, 0, ok=e_u < e_r - 1e-3)

    # same seed, and walkers processed in reverse order
    ham = build("water")
    trial = rhf_trial(ham)

    def run(order):
        prop = Propagator(ham, 0.01)
        fields = Fields(11, order, len(ham.B))
        phi = initial_walkers(trial, len(order))
        ovl, Lmix, _ = trial.estimate(phi, energy=False)
        logw = 0
        for _ in range(20):
            phi, r, c = prop.step(trial, phi, fields.next(), ovl, Lmix)
            logw = logw + r + c
            ovl, Lmix, el = trial.estimate(phi)
        return logw, el

    a, b, r = run(range(6)), run(range(6)), run(range(5, -1, -1))
    record("same seed: difference", max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()), 0.0)
    record(
        "reversed walker order: difference",
        max(np.abs(a[0] - r[0][::-1]).max(), np.abs(a[1] - r[1][::-1]).max()),
        1e-10,
    )
    one = phaseless(ham, trial, 0.02, 20, 0.4, 1.0, seed=4)
    two = phaseless(ham, trial, 0.02, 20, 0.4, 1.0, seed=4)
    record("same seed, whole phaseless run: difference", np.abs(one - two).max(), 0.0)
    return out


# ------------------------------------------------------------------------ main


def command_replay():
    for name in ("h2", "h2-631g", "water", "h2-stretched"):
        ham = build(name)
        if name == "h2-stretched":
            _, ta, tb, _ = scf_on_integrals(ham, unrestricted=True)
            trial = Trial(ham, [(1.0, ta, tb)])
        else:
            trial = rhf_trial(ham)
        steps = 20 if name == "water" else 100
        dlog, de, dfb = replay(ham, trial, nsteps=steps)
        print(
            f"{name}: {steps} steps, max |log w| diff {dlog:.2e}, "
            f"local energy diff {de:.2e}, force bias diff {dfb:.2e}"
        )


def command_mutants():
    ham_names = ("h2",)
    for mutant in ("no_normal_ordering", "flip_force_bias"):
        print(f"=== mutant: {mutant}")
        MUTANTS.add(mutant)
        failed = [k for k, v in checks(verbose=False).items() if not v[2]]
        print("  deterministic checks that failed:")
        for k in failed:
            print("   ", k)
        for name in ham_names:
            ham = build(name)
            trial = rhf_trial(ham)
            trial.eref = scf_on_integrals(ham)[0]
            print(f"  replay (log w, E_L, force bias): {replay(ham, trial, nsteps=20)}")
            exact = exact_beta(ham, trial_ci(trial), [3.0])[0]
            e, err = jackknife(*free_projection(ham, trial, 0.02, [3.0], 40000)[:2])
            blocks = phaseless(ham, trial, 0.01, 200, 2.0, 50.0)
            ep, errp = ratio_error(blocks, 4)
            print(f"  {name} free beta=3: {e[0]:.6f} +- {err[0]:.6f}, exact {exact:.6f}")
            print(f"  {name} phaseless: {ep:.6f} +- {errp:.6f}, FCI {fci_solve(ham)[0]:.6f}")
        MUTANTS.discard(mutant)


def command_free(args):
    ham = build(args.system)
    e_scf = scf_on_integrals(ham)[0]
    trial = rhf_trial(ham)
    trial.eref = e_scf
    e_fci = fci_solve(ham)[0]
    exact = exact_beta(ham, trial_ci(trial), args.beta)
    t0 = time.time()
    num, den, mod = free_projection(
        ham,
        trial,
        args.dt,
        args.beta,
        args.walkers,
        args.seed,
        args.batch,
        verbose=True,
        biased=not args.no_force_bias,
    )
    if args.save:
        np.savez(args.save, num=num, den=den, mod=mod, beta=args.beta, dt=args.dt)
    e, err = jackknife(num, den)
    print(
        f"free {args.system} dt={args.dt} walkers={args.walkers} seed={args.seed} "
        f"force_bias={not args.no_force_bias} fields={len(ham.B)} E_RHF={e_scf:.6f} E_FCI={e_fci:.6f} ({time.time() - t0:.0f} s)"
    )
    for k, b in enumerate(args.beta):
        phase = abs(den[:, k].sum()) / mod[:, k].sum()
        print(
            f"  beta={b:g}: E={e[k]:.6f} +- {err[k]:.6f}  exact E(beta)={exact[k]:.6f}  "
            f"diff={1e3 * (e[k] - exact[k]):+.3f} mHa  E-FCI={1e3 * (e[k] - e_fci):+.3f} mHa  "
            f"average phase={phase:.3f}"
        )


def command_phaseless(args):
    ham = build(args.system)
    e_scf = scf_on_integrals(ham)[0]
    if args.trial == "uhf":
        _, ta, tb, _ = scf_on_integrals(ham, unrestricted=True)
        trial = Trial(ham, [(1.0, ta, tb)])
    else:
        trial = rhf_trial(ham)
    e_fci = fci_solve(ham)[0]
    t0 = time.time()
    blocks = phaseless(
        ham, trial, args.dt, args.walkers, args.eq, args.run, args.seed, verbose=args.verbose
    )
    if args.save:
        np.savez(args.save, blocks=blocks, dt=args.dt, walkers=args.walkers)
    rows, err, plateau = blocking(blocks)
    e = blocks[:, 0].sum() / blocks[:, 1].sum()
    print(
        f"phaseless {args.system} trial={args.trial} dt={args.dt} walkers={args.walkers} "
        f"seed={args.seed} eq={args.eq} run={args.run} ({time.time() - t0:.0f} s)"
    )
    print(
        f"  E={e:.6f} +- {err:.6f}  plateau={plateau}  E_RHF={e_scf:.6f} "
        f"E_FCI={e_fci:.6f}  bias={1e3 * (e - e_fci):+.3f} mHa"
    )
    print("  blocking (blocks merged, n, err, err of err):")
    for size, n, se, see in rows:
        print(f"    {size:4d} {n:5d} {se:.6f} {see:.6f}")


def command_fit_phaseless(args):
    """E(dt) = E0 + a dt through saved phaseless runs (all one walker number)."""
    e_fci = fci_solve(build(args.system))[0]
    points = []
    for path in args.files:
        with np.load(path) as f:
            blocks, dt, walkers = f["blocks"], float(f["dt"]), int(f["walkers"])
        err = blocking(blocks)[1]
        points.append((dt, walkers, blocks[:, 0].sum() / blocks[:, 1].sum(), err))
    points.sort()
    for dt, walkers, e, err in points:
        print(f"  dt={dt} walkers={walkers}: {e:.6f} +- {err:.6f}  bias={1e3 * (e - e_fci):+.3f} mHa")
    dt, _, e, err = map(np.array, zip(*points))
    if len(set(dt)) >= 3:
        fit_line(f"{args.system} phaseless", dt, e, err, e_fci)


def command_fit(args):
    """Pool saved free-projection runs by dt and fit E(dt) = E0 + a dt at each beta."""
    ham = build(args.system)
    trial = rhf_trial(ham)
    e_fci = fci_solve(ham)[0]
    runs = {}
    for path in args.files:
        with np.load(path) as f:
            runs.setdefault(float(f["dt"]), []).append((f["num"], f["den"], f["mod"]))
            betas = f["beta"]
    exact = exact_beta(ham, trial_ci(trial), betas)
    dts = sorted(runs)
    pooled = {}
    for dt in dts:
        num, den, mod = (np.concatenate(x) for x in zip(*runs[dt]))
        pooled[dt] = jackknife(num, den)
        seeds = [jackknife(n, d)[0] for n, d, _ in runs[dt]]
        for k, b in enumerate(betas):
            e, err = pooled[dt][0][k], pooled[dt][1][k]
            scatter = np.std([s[k] for s in seeds], ddof=1) if len(seeds) > 1 else 0
            print(
                f"{args.system} dt={dt} beta={b:g} seeds={len(seeds)}: E={e:.6f} +- {err:.6f}"
                f"  E-E(beta)={1e3 * (e - exact[k]):+.3f}  E-FCI={1e3 * (e - e_fci):+.3f} mHa"
                f"  ({(e - e_fci) / err:+.1f} sigma)  seed scatter={1e3 * scatter:.3f} mHa"
                f"  average phase={abs(den[:, k].sum()) / mod[:, k].sum():.3f}"
            )
    if len(dts) >= 3:
        for k, b in enumerate(betas):
            y = np.array([pooled[dt][0][k] for dt in dts])
            dy = np.array([pooled[dt][1][k] for dt in dts])
            fit_line(f"{args.system} beta={b:g}", np.array(dts), y, dy, e_fci, exact[k])


def fit_line(label, dts, y, dy, e_fci, e_beta=None):
    X = np.stack([np.ones_like(dts), dts], axis=1) / dy[:, None]
    cov = np.linalg.inv(X.T @ X)
    a = cov @ X.T @ (y / dy)
    chi2 = np.sum((X @ a - y / dy) ** 2) / (len(y) - 2)
    extra = "" if e_beta is None else f"  -E(beta)={1e3 * (a[0] - e_beta):+.3f}"
    print(
        f"{label}: E(dt->0)={a[0]:.6f} +- {np.sqrt(cov[0, 0]):.6f}  slope={1e3 * a[1]:+.2f} "
        f"+- {1e3 * np.sqrt(cov[1, 1]):.2f} mHa/a.u.  chi2/dof={chi2:.2f}  "
        f"-FCI={1e3 * (a[0] - e_fci):+.3f}{extra} mHa"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("checks")
    sub.add_parser("replay")
    sub.add_parser("mutants")
    for cmd in ("free", "phaseless"):
        p = sub.add_parser(cmd)
        p.add_argument("system", choices=SYSTEMS)
        p.add_argument("--dt", type=float, default=0.01)
        p.add_argument("--walkers", type=int, default=400)
        p.add_argument("--seed", type=int, default=1)
        if cmd == "free":
            p.add_argument("--beta", type=float, nargs="+", default=[2.0, 3.0, 4.0])
            p.add_argument("--batch", type=int, default=2000)
            p.add_argument("--save", help="write the batch sums to this .npz")
            p.add_argument("--no-force-bias", action="store_true")
        else:
            p.add_argument("--eq", type=float, default=4.0)
            p.add_argument("--run", type=float, default=200.0)
            p.add_argument("--trial", choices=("rhf", "uhf"), default="rhf")
            p.add_argument("--verbose", action="store_true")
            p.add_argument("--save", help="write the block sums to this .npz")
    p = sub.add_parser("fit")
    p.add_argument("system", choices=SYSTEMS)
    p.add_argument("files", nargs="+")
    p = sub.add_parser("fit-phaseless")
    p.add_argument("system", choices=SYSTEMS)
    p.add_argument("files", nargs="+")
    args = ap.parse_args()
    if args.cmd == "checks":
        results = checks()
        bad = [k for k, v in results.items() if not v[2]]
        print(f"{len(results) - len(bad)}/{len(results)} passed")
        raise SystemExit(bool(bad))
    if args.cmd == "replay":
        command_replay()
    elif args.cmd == "mutants":
        command_mutants()
    elif args.cmd == "free":
        command_free(args)
    elif args.cmd == "fit-phaseless":
        command_fit_phaseless(args)
    elif args.cmd == "fit":
        command_fit(args)
    else:
        command_phaseless(args)


if __name__ == "__main__":
    main()
