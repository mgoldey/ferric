"""Thin layer over the ferric Python API, in ferric's units (Hartree, Bohr).

Everything Avogadro-specific (cjson, kJ/mol, Angstrom) lives in the callers.

Which ferric calls are used, and why:

* energy + analytic gradient for all four references (RHF, UHF, RKS, UKS) go
  through ``run_qmmm`` on a QmmmSystem whose every atom is QM. With an empty
  MM region ferric passes no external potential, so this is the gas-phase SCF
  bit for bit (checked against ``run_rhf`` in the tests); it is the one
  Python entry point that returns an analytic gradient for open-shell and
  Kohn-Sham references alike.
* geometry optimisation uses ``run_optimize_qmmm`` (same partition), which
  warm-starts each step's SCF from the previous geometry's orbitals.
* charges, ESP and orbitals need a closed-shell result object
  (``run_rhf`` / ``run_dft``): ferric's charge/ESP/MO evaluators take
  ``RhfResult | DftResult`` only.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from . import units

ELEMENT_SYMBOLS = [
    "X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn",
]  # fmt: skip


def ferric():
    """Import ferric lazily, so --print-options etc. never pay for it."""
    import ferric as _ferric

    return _ferric


@dataclass
class Job:
    """One calculation: geometry in Angstrom plus the electronic state."""

    numbers: list[int]
    coords_angstrom: np.ndarray  # (N, 3)
    charge: int = 0
    multiplicity: int = 1
    method: str = "HF"
    basis: str = "sto-3g"

    @property
    def symbols(self) -> list[str]:
        return [ELEMENT_SYMBOLS[z] for z in self.numbers]

    @property
    def is_hf(self) -> bool:
        return self.method.strip().upper() == "HF"

    @property
    def open_shell(self) -> bool:
        return self.multiplicity != 1

    @property
    def reference(self) -> str:
        """run_qmmm's method string."""
        if self.is_hf:
            return "uhf" if self.open_shell else "rhf"
        return "uks" if self.open_shell else "rks"

    @property
    def label(self) -> str:
        prefix = (
            ("U" if self.open_shell else "R")
            if self.is_hf
            else ("UKS " if self.open_shell else "")
        )
        return f"{prefix}{self.method}/{self.basis}"

    @property
    def integrals(self) -> str:
        """How the run builds J and K, for the log line."""
        return "exact J and K" if self.is_hf else f"J and K fitted in {KS_FIT}"

    def check(self) -> None:
        nelec = sum(self.numbers) - self.charge
        if self.multiplicity < 1:
            raise ValueError(f"multiplicity must be >= 1, got {self.multiplicity}")
        if (nelec - (self.multiplicity - 1)) % 2 != 0 or nelec < self.multiplicity - 1:
            raise ValueError(
                f"{nelec} electrons (charge {self.charge}) cannot have multiplicity "
                f"{self.multiplicity}"
            )

    def xyz(self, coords_angstrom: np.ndarray | None = None) -> str:
        coords = self.coords_angstrom if coords_angstrom is None else coords_angstrom
        lines = [str(len(self.numbers)), "avogadro-ferric"]
        for sym, (x, y, z) in zip(self.symbols, coords):
            lines.append(f"{sym} {x:.12f} {y:.12f} {z:.12f}")
        return "\n".join(lines) + "\n"

    def molecule(self, coords_angstrom: np.ndarray | None = None):
        return ferric().Molecule.from_xyz_string(
            self.xyz(coords_angstrom), self.charge, self.multiplicity
        )

    def qmmm_system(self, coords_angstrom: np.ndarray | None = None):
        coords = self.coords_angstrom if coords_angstrom is None else coords_angstrom
        n = len(self.numbers)
        return ferric().QmmmSystem(
            self.symbols,
            [tuple(float(c) for c in row) for row in coords],
            [0.0] * n,
            qm_indices=list(range(n)),
            charge=self.charge,
            multiplicity=self.multiplicity,
        )


KS_FIT = "def2-universal-jkfit"
"""The set the plugin's Kohn-Sham runs fit J and K in."""


def _with_fitted_jk(fn, *args, **kwargs):
    """Call a ferric SCF driver, with J and K fitted when it runs Kohn-Sham.

    ferric builds both exactly for an energy unless a fit is named; the plugin
    names one, because Avogadro waits only 10 s or 30 s for a reply. It is the
    fit ferric's geometry runs use by default, so Single Point, the energy
    model and Optimize Geometry report one surface. J is stored in f64: f32
    jitters the energy between nearby geometries by ~0.3 % of the gradient. A
    keyword an older ferric does not have is left out.
    """
    if "xc" not in kwargs and "functional" not in kwargs:
        return fn(*args, **kwargs)
    fits = {"df_j_aux": KS_FIT, "df_k_aux": KS_FIT, "ri_j_precision": "f64"}
    while True:
        try:
            return fn(*args, **fits, **kwargs)
        except TypeError as exc:
            unknown = [k for k in fits if k in str(exc)]
            if not unknown:
                raise
            del fits[unknown[0]]


def energy_gradient(job: Job, coords_angstrom: np.ndarray | None = None):
    """(energy in Hartree, gradient dE/dR in Hartree/Bohr as (N, 3))."""
    f = ferric()
    kwargs = {"method": job.reference}
    if not job.is_hf:
        kwargs["xc"] = job.method
    res = _with_fitted_jk(
        f.run_qmmm, job.qmmm_system(coords_angstrom), job.basis, **kwargs
    )
    if not res.converged:
        raise RuntimeError(f"ferric SCF did not converge ({job.label})")
    grad = np.asarray(res.full_gradient(), dtype=float).reshape(len(job.numbers), 3)
    return float(res.energy), grad


def optimize(job: Job, max_steps: int | None = None):
    """Relax the geometry. Returns (coords in Angstrom (N, 3), energy Ha, converged, steps)."""
    f = ferric()
    kwargs = {"method": job.reference, "max_steps": max_steps}
    if not job.is_hf:
        kwargs["xc"] = job.method
    res = f.run_optimize_qmmm(job.qmmm_system(), job.basis, **kwargs)
    coords = np.asarray(res.system().atom_coords_angstrom(), dtype=float)
    return coords, float(res.energy), bool(res.converged), int(res.steps)


def closed_shell_scf(job: Job, dm0=None):
    """(Molecule, BasisSet, RhfResult | DftResult) for the property evaluators.

    dm0: a starting total AO density (a converged one from the cache). A start
    ferric refuses (wrong shape or electron count: ValueError) or a ferric
    without the keyword (TypeError) falls back to the default guess.
    """
    if job.open_shell:
        raise ValueError(
            "ferric's charge, ESP and orbital evaluators take a closed-shell (RHF/RKS) "
            f"result; this molecule has multiplicity {job.multiplicity}"
        )
    f = ferric()
    mol = job.molecule()
    bs = f.BasisSet.bundled(job.basis)

    def run(**start):
        if job.is_hf:
            return f.run_rhf(mol, bs, **start)
        return _with_fitted_jk(f.run_dft, mol, bs, functional=job.method, **start)

    res = None
    if dm0 is not None:
        try:
            res = run(dm0=np.asarray(dm0, dtype=float))
        except (TypeError, ValueError) as exc:
            print(f"ferric: cached density not used: {exc}", file=sys.stderr)
    if res is None:
        res = run()
    if not res.converged:
        raise RuntimeError(f"ferric SCF did not converge ({job.label})")
    return mol, bs, res


def charges(job: Job, model: str, scf=None) -> list[float]:
    f = ferric()
    mol, bs, res = scf if scf is not None else closed_shell_scf(job)
    fn = {
        "lowdin": f.lowdin_charges,
        "hirshfeld": f.hirshfeld_charges,
        "mulliken": f.mulliken_charges,
        "chelpg": f.chelpg_charges,
        "resp": f.resp_charges,
    }[model]
    return [float(q) for q in fn(mol, bs, res)]


def esp_at_points(job: Job, points_angstrom: np.ndarray, scf=None) -> list[float]:
    """Total (nuclear + electronic) ESP in Hartree/e at points given in Angstrom."""
    f = ferric()
    mol, bs, res = scf if scf is not None else closed_shell_scf(job)
    pts = np.ascontiguousarray(np.asarray(points_angstrom, dtype=float).reshape(-1, 3))
    return [
        float(v) for v in f.esp_at_points(mol, bs, res, pts * units.ANGSTROM_TO_BOHR)
    ]


def frequencies(job: Job):
    """FrequencyResult at the job's geometry (same reference/functional as the energy model)."""
    f = ferric()
    kwargs = {
        "reference": "uhf" if job.open_shell else "rhf",
        "multiplicity": job.multiplicity,
    }
    if not job.is_hf:
        kwargs["xc"] = job.method
    return f.run_frequencies(job.molecule(), job.basis, **kwargs)
