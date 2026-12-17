"""Shared inputs for the pair-Poisson stage-0 statistics: systems, Boys LMOs, constants."""

from __future__ import annotations

import resource
from pathlib import Path

import numpy as np
import scipy.linalg as sl

import ferric
import systems  # prototypes/hpx/systems.py (geometries, cached RHF/def2-SVP densities)

HERE = Path(__file__).parent
CACHE = HERE / ".cache"
OMEGA = 0.3
BETA = 0.307          # lr_grid's optimal smoothing exponent (2/β + 1/ω_r² = 1/ω²)
OMEGA_R = 0.466


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def density(name: str) -> np.ndarray:
    p = CACHE / f"D_{name}.npy"
    if p.exists():
        return np.load(p)
    if name == "W64" and (CACHE / "D_W64_cosx.npy").exists():
        # stage 1 of dens.py (direct J + COSX K, converged to 1e-6): the exact re-convergence
        # was stopped for time after the reboot; see README "W64 density"
        return np.load(CACHE / "D_W64_cosx.npy")
    if name == "W64":
        raise FileNotFoundError("run dens.py W64 first")
    return systems.density(name)


def setup(name: str):
    """(mol, basis, ints, C_lmo) with Boys LMOs cached in .cache/C_<name>.npy."""
    mol, bs = systems.molecule(name), systems.basis()
    ints = ferric.AoIntegrals(mol, bs)
    p = CACHE / f"C_{name}.npy"
    if p.exists():
        return mol, bs, ints, np.load(p)
    D = density(name)
    S = np.asarray(ints.overlap())
    w, U = sl.eigh(S @ D @ S, S)
    occ = w > 1.0
    C = U[:, occ] * np.sqrt(w[occ] / 2)
    bo = ferric.boys_localize(mol, bs, C)
    assert bo.converged
    C = np.asarray(bo.c_loc())
    assert np.abs(2 * C @ C.T - D).max() < 1e-8
    CACHE.mkdir(exist_ok=True)
    np.save(p, C)
    return mol, bs, ints, C


def nwater_units(name: str) -> int:
    """Waters (W<n>) or carbons (C<n>): the per-unit normalization."""
    return int(name[1:])
