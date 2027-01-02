"""Python bindings for ferric -- a Rust-native quantum chemistry engine."""

from __future__ import annotations

from os import PathLike
from typing import Any, Callable, Literal, NoReturn, Sequence, TypedDict, overload

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Unpack

# run_rhf / run_dft fock_hook: hook(D_total) -> (E, V), V = dE/dD symmetric.
FockHook = Callable[[NDArray[np.float64]], tuple[float, NDArray[np.float64]]]
# run_uhf / run_rohf fock_hook: hook(D_a, D_b) -> (E, V_a, V_b), V_s = dE/dD_s.
SpinFockHook = Callable[
    [NDArray[np.float64], NDArray[np.float64]],
    tuple[float, NDArray[np.float64], NDArray[np.float64]],
]
# fock_hook_grad: grad(D_total, mol) -> dE_hook/dR at fixed D, (natoms, 3),
# Hartree/Bohr (run_rhf / run_dft); grad(D_a, D_b, mol) for run_uhf / run_rohf.
FockHookGrad = Callable[[NDArray[np.float64], Molecule], NDArray[np.float64]]
SpinFockHookGrad = Callable[
    [NDArray[np.float64], NDArray[np.float64], Molecule], NDArray[np.float64]
]
# run_optimize: the same hooks with the step's Molecule as the last argument,
# hook(D, mol) / hook(D_a, D_b, mol) and grad(D, mol) / grad(D_a, D_b, mol).

# ── Module-level constants ──

DEFAULT_TEMPERATURE_K: float
BOLTZMANN_HARTREE_PER_K: float

__version__: str
"""PEP 440 package version. A checkout builds a ``.devN`` version; only a
release wheel from a ``v*`` tag carries the plain version."""

__build__: dict[str, str | bool] | None
"""``{"git_sha": <40-char HEAD hash>, "dirty": <tracked files differed from
HEAD>}`` for the tree this build came from, or ``None`` when the build had no
git metadata (sdist, tarball). Untracked files never set ``dirty``."""

# ── Build identity ──

class BuildInfo(TypedDict):
    version: str
    """Same as ``ferric.__version__``."""
    commit: str
    """Full git hash of the compiled source tree, or ``"unknown"``."""
    dirty: bool | None
    """Compiled sources differed from ``commit``; ``None`` if unknown."""
    profile: str
    """Cargo build profile: ``"release"`` or ``"debug"``."""
    libint_version: str
    """libint2 header version the integral shim was compiled against, or ``"unknown"``."""
    libint_max_deriv_order: int
    """``LIBINT2_MAX_DERIV_ORDER``: 1 = gradients only, 2 = analytic Hessians too."""
    libint_max_am: dict[str, list[int]]
    """Max angular momentum per class (``"eri"``, ``"eri3"``, ``"eri2"``,
    ``"onebody"``); entry ``d`` is derivative order ``d``."""
    libint_spherical_aux_only: dict[str, bool]
    """Per class (``"eri3"``, ``"eri2"``): libint2 takes only spherical auxiliary
    functions. Generated fitting sets are refused there."""
    libint_g12_max_am: int | None
    """``LIBINT2_MAX_AM_R12kG12``, or ``None`` if the build defines none."""
    libint_linkage: str
    """``"static"`` or ``"shared"`` libint2."""

def build_info() -> BuildInfo:
    """Which build of ferric is loaded. All values are fixed at compile time."""

class ScfProgressEvent(TypedDict):
    """One SCF iteration, as ``ferric.on_progress`` hands it to the callback.
    The same values the CLI's JSON run log records as ``scf_iter``."""

    event: Literal["scf_iteration"]
    method: str
    rung: int | None
    iter: int
    energy: float
    de: float
    dp_rms: float
    dp_max: float
    err_max: float
    grad_rms: float | None

class ProgressScope:
    """A ``with`` block during which a callable receives this thread's solver
    progress events; made by ``ferric.on_progress``. Reusable, not
    re-entrant, and exited on the thread that entered it."""

    def __enter__(self) -> ProgressScope: ...
    def __exit__(
        self,
        _exc_type: object = None,
        _exc_value: object = None,
        _traceback: object = None,
    ) -> bool: ...
    @property
    def active(self) -> bool:
        """Whether the scope is installed (inside its ``with`` block)."""
        ...

def on_progress(callback: Callable[[ScfProgressEvent], object]) -> ProgressScope:
    """Report solver progress to ``callback`` for the duration of a ``with``
    block::

        with ferric.on_progress(lambda ev: print(ev["iter"], ev["energy"])):
            res = ferric.run_dft(mol, basis, functional="PBE0")

    Called on the solving thread after every iteration of the molecular SCF
    (RHF/UHF/ROHF and their KS counterparts, every convergence-ladder rung;
    not the free-atom SCFs of the initial guess). Covers every entry point
    that runs an SCF on this thread. Per thread: solves on other threads are
    not reported, nor is a solve the callback itself runs. Keep the callback
    cheap. If it raises, the calculation continues and the first error is
    reported as a ``RuntimeWarning``. Observing never changes a result."""

def check_route(
    kind: str,
    task: str = "energy",
    multiplicity: int = 1,
    solvent: bool = False,
    relativistic: bool = False,
) -> None:
    """Raise `UnsupportedError` when the CLI method kind does not run this combination.

    A table lookup (no computation): the route capability table `ferric run`
    applies to a config before it loads the basis. The message names the
    refused axis (gradient, open shell, solvent, X2C-1e) and every kind that
    would run the whole combination. `task` is "energy", a gradient task
    ("gradient", "optimize") or "frequencies" (a gradient task with no IEF-PCM).
    """
    ...

def route_capabilities() -> list[dict[str, str | bool]]:
    """The route capability table: one dict per CLI method kind.

    Keys: kind, gradient, open_shell_energy, open_shell_gradient,
    solvent_energy, solvent_gradient, relativistic_energy.
    """
    ...

def set_blas_threads(n: int | None = None) -> None:
    """OpenBLAS threads for serial sections (Fock diagonalization and dense
    linear algebra outside parallel regions), for the rest of the process.

    ``None``: ``FERRIC_BLAS_THREADS`` if set, else the rayon thread count
    capped to the physical core count. ``1`` gives results bit-identical across
    thread counts; other values move results at the last bit (about 1e-14
    relative)."""

def set_storage(storage: str | None = None, scratch_dir: str | None = None) -> None:
    """Where tensors that do not fit the memory budget live, and the directory
    for their scratch files, for the rest of the process (Python form of
    ``[memory] storage`` / ``[memory] scratch_dir``).

    ``storage``: ``"auto"`` (memory when it fits, else disk, else recomputed),
    ``"memory"`` (never use disk), ``"disk"`` (every movable tensor on disk) or
    ``"recompute"`` (recomputable tensors regenerated per panel, the rest on
    disk); all modes give bit-identical results. ``scratch_dir`` must exist and
    be a directory. An argument left ``None`` is cleared back to
    ``FERRIC_STORAGE`` / ``FERRIC_SCRATCH_DIR``, else ``auto`` / ``$TMPDIR``.
    Raises ``ValueError`` on an unknown value or a missing directory."""

def storage_policy() -> str:
    """The storage policy in force: ``"auto"``, ``"memory"``, ``"disk"`` or ``"recompute"``."""

def scratch_dir() -> str:
    """The directory scratch files are created in now."""

def terf_table_dir() -> str | None:
    """The directory the terf / terfc interpolation tables are read from, or
    ``None``: ``FERRIC_TERF_TABLE_DIR`` if set, else the one given to
    ``set_default_terf_table_dir``. ``import ferric`` sets that to the
    ``ferric-terf-tables`` package when it is installed
    (``pip install "ferric[terf]"``). The directory is not checked."""

def set_default_terf_table_dir(path: str | PathLike[str] | None) -> None:
    """Set the terf / terfc table directory used when ``FERRIC_TERF_TABLE_DIR``
    is not set; ``None`` clears it. Process-wide. No file is read, and the
    environment is not changed."""

def blas_threads() -> int:
    """The OpenBLAS thread count serial sections use now: the requested count
    clamped to the OpenBLAS build's ``MAX_THREADS`` and the physical-core
    default cap (a request above it warns once on stderr). Always 1 on Windows,
    where OpenBLAS's own threads are not safe."""

class GpuDevice(TypedDict):
    ordinal: int
    name: str
    cc: str
    """Compute capability, ``"major.minor"``."""
    free_bytes: int
    total_bytes: int

class GpuStatus(TypedDict):
    compiled: bool
    """Built with the ``gpu`` feature."""
    mode: str
    """``"off"`` (default), ``"auto"`` or ``"on"``, from ``FERRIC_GPU``."""
    status: str
    """``"not_compiled"``, ``"unavailable"`` or ``"ready"``."""
    reason: str | None
    """Why ``unavailable`` (also set for a malformed ``FERRIC_GPU``, which
    degrades to ``off``); ``None`` otherwise."""
    device: GpuDevice | None
    """Set only when ``status == "ready"``."""
    precision: str
    """``"f64"`` (default) or ``"mixed"``, from ``FERRIC_GPU_PRECISION``."""
    mixed_kernels: list[str]
    """Kernels allowed in mixed precision (``FERRIC_GPU_MIXED_KERNELS``); under ``f64`` it lists the build's shipped kernels (the allowlist is inert there)."""

def gpu_status() -> GpuStatus:
    """CUDA backend state. Resolved once per process from the environment; touches
    a device only when ``FERRIC_GPU`` is ``auto`` or ``on``. Unlike the CLI, where
    ``on`` with no usable device is an error, here it prints a notice and the run
    stays on the CPU; read the returned status to see which."""
    ...

def configure_gpu(
    preset: str | None = None,
    mode: str | None = None,
    precision: str | None = None,
    mixed_kernels: list[str] | None = None,
    device: int | None = None,
    memory_gb: float | None = None,
    min_flops: int | None = None,
) -> GpuStatus:
    """Install the CUDA backend settings for this process (the Python side of
    the ``[gpu]`` input section) and return ``gpu_status()``.

    ``preset`` is one of ``"off"``, ``"auto"``, ``"on"``, ``"mixed"``,
    ``"auto-mixed"`` and sets ``mode`` and ``precision`` together; ``mode``,
    ``precision`` and ``mixed_kernels`` may sit beside it only if they agree.
    Arguments given here override ``FERRIC_GPU*`` environment variables.
    Unlike ``gpu_status()``, ``mode="on"`` with no usable device (or in a build
    without the ``gpu`` feature) is an error.

    Settings are process-global. Call this once, before ``gpu_status()`` or any
    GPU work; a repeated call with identical settings is a no-op, also after
    ``gpu_status()``. The preset is not a ``GpuStatus`` field: it is visible
    only in the ``FERRIC_GPU_PRESET`` audit line printed to stderr on the first
    call. ``mixed_kernels`` takes one kernel name per list item.

    Raises:
        ValueError: unknown or out-of-range value (negative ``device`` /
            ``min_flops``, non-positive or non-finite ``memory_gb``), a preset that disagrees with ``mode`` /
            ``precision``, mixed precision with no shipped kernel or no device
            mode, or ``mode="on"`` that cannot be satisfied. The message names
            the keys involved.
        RuntimeError: the settings were already installed or read with
            different values.

    ``precision`` and ``mixed_kernels`` are deprecated aliases of
    ``configure_precision(mode=..., mixed_kernels=...)``; a request staged by
    ``configure_precision`` is installed with these settings, and an alias
    that disagrees with it is a ``ValueError``.
    """
    ...

def configure_precision(
    mode: str | None = None,
    mixed_kernels: list[str] | None = None,
) -> dict[str, Any]:
    """Choose the mixed-precision kernels for this process (the Python side
    of the ``[precision]`` input section), independently of the device.

    ``mode`` is ``"f64"`` (default) or ``"mixed"``; ``mixed_kernels`` lists
    kernel names, one per item (default: the kernels this build ships).
    The request is staged; only the next ``configure_gpu(...)`` installs it,
    together with the device settings (call this first). Until then every
    calculation raises ``RuntimeError("... configure_precision staged a
    request; call configure_gpu() to install it")``: a staged request is never
    dropped and never resolved implicitly. Call ``configure_gpu()`` with no
    arguments to install and check it with the GPU off: only kernels with a
    CPU mixed path are accepted then. Returns
    ``{"mode": str | None, "mixed_kernels": list[str] | None}``.

    Raises:
        ValueError: an unknown mode or kernel name, an empty list, a comma
            inside a list item, or a key staged twice with different values.
        RuntimeError: the settings were already installed or read.
    """
    ...

# ── Exceptions ──
# Every class below also derives from the builtin class the same failure raised
# before the hierarchy existed, so existing `except RuntimeError` /
# `except ValueError` / `except NotImplementedError` handlers are unchanged.
# Messages are the same text as before. See src/errors.rs for the mapping.

class FerricError(Exception):
    """Root of the ferric exception hierarchy; never raised itself."""

class ConvergenceError(FerricError, RuntimeError):
    """A typed non-convergence (SCF, CC, a response solver, the orbital
    optimisation). A failure still returned as untyped text is a
    ``ComputationError``."""

class NumericalError(FerricError, RuntimeError):
    """A typed linear-algebra failure (eigensolver, factorization)."""

class MemoryBudgetError(FerricError, RuntimeError):
    """A typed memory refusal (``MemoryExhausted``). The pre-flight
    ``check_alloc`` still returns untyped text, so it is a ``ComputationError``."""

class UnsupportedError(FerricError, NotImplementedError):
    """A valid option combination the method does not implement."""

class ComputationError(FerricError, RuntimeError):
    """Any failure that carries no type (also a ``RuntimeError``). Not "all
    runtime failures": catch ``RuntimeError`` for that."""

class InputError(FerricError, ValueError):
    """An invalid argument or option value."""

class BasisError(InputError, RuntimeError):
    """A basis set or ECP could not be loaded, parsed or does not cover the
    molecule. Both a ``ValueError`` and a ``RuntimeError``: ``BasisSet.bundled`` raised
    the former and the ``run_*`` drivers the latter."""

# ── Classes ──

class Molecule:
    """A molecular geometry (atoms, charge, multiplicity). Coordinates stored in Bohr; XYZ input in Angstrom."""

    @staticmethod
    def from_xyz(path: str, charge: int = 0, multiplicity: int = 1) -> Molecule:
        """Load a molecule from an XYZ file on disk."""
        ...

    @staticmethod
    def from_xyz_string(s: str, charge: int = 0, multiplicity: int = 1) -> Molecule:
        """Parse a molecule from an XYZ-format string."""
        ...

    @staticmethod
    def from_arrays(
        elements: Sequence[str | int],
        coords: Sequence[Sequence[float]] | NDArray[np.float64],
        units: str = "angstrom",
        charge: int = 0,
        multiplicity: int = 1,
        ghost: Sequence[bool] | None = None,
    ) -> Molecule:
        """Build a molecule from arrays: one element symbol ("O") or atomic
        number (8) per atom, (natoms, 3) coordinates in ``units``
        ("angstrom", the default, or "bohr"; case-insensitive) and optional
        per-atom ghost (basis-only) flags. Equal, field for field, to
        from_xyz_string of the same atoms written with repr() coordinates
        (a symbol is kept as written; an atomic number gets its canonical
        symbol). ValueError: unknown element or unit, length mismatch, a row
        that is not three finite numbers, a symbol with the XYZ "@" ghost
        prefix (use ghost=), or an impossible charge/multiplicity."""
        ...

    def nuclear_repulsion(self) -> float:
        """Classical nuclear repulsion energy in Hartree."""
        ...

    def natoms(self) -> int:
        """Number of atoms."""
        ...

    def nelec(self) -> int:
        """Total electron count (accounts for charge and any ECP core electrons)."""
        ...

    def coords(self) -> list[tuple[float, float, float]]:
        """Cartesian coordinates in Angstrom, one (x, y, z) per atom in symbols() order."""
        ...

    def coords_bohr(self) -> list[tuple[float, float, float]]:
        """Cartesian coordinates in Bohr (the internal values)."""
        ...

    def symbols(self) -> list[str]:
        """Element symbols in atom order."""
        ...

    def atomic_numbers(self) -> list[int]:
        """Atomic numbers in atom order (true Z, not reduced by ECP cores)."""
        ...

    def auto_frozen_core(self, basis_set: BasisSet | None = None) -> int:
        """Core orbitals the standard small-core convention freezes for this
        molecule -- the number `frozen_core="auto"` resolves to.

        Pass the orbital basis of the run you are asking about and an ECP
        basis is accounted for (iodine under def2-ECP: 9, not 23), since the
        potential has already removed those orbitals from the MO space. Omit
        it for the all-electron count. Ghost centers contribute 0 either way.
        """
        ...

    def is_ghost(self) -> list[bool]:
        """Per-atom ghost (basis-only, zero-charge) flags, in atom order."""
        ...

    def to_xyz_string(self) -> str:
        """XYZ-format string (Angstrom). The comment line records charge and
        multiplicity, but from_xyz_string does not parse them back."""
        ...

    @property
    def charge(self) -> int:
        """Net molecular charge in elementary charges (read-only)."""
        ...

    @property
    def multiplicity(self) -> int:
        """Spin multiplicity 2S+1 (read-only)."""
        ...

    def __repr__(self) -> str:
        """``Molecule(H2O, 3 atoms, charge=0, multiplicity=1)``: Hill formula of the
        non-ghost atoms, then the atom count including ghosts."""
        ...

class QmmmSystem:
    """A QM/MM partition: full structure split into a QM region and fixed MM point charges.

    Constructor takes Angstrom; point_charges() returns Bohr (the units run_rhf/run_optimize
    take for point_charges=). Select the QM region with qm_indices OR qm_seeds + qm_radius_angstrom
    (+ optional residue_ids to pull in whole residues instead of individual atoms). With
    qm_indices, residue_ids only labels molecules (read by run_qmmm's polarization_exclusions).
    """

    def __init__(
        self,
        symbols: list[str],
        coords_angstrom: list[tuple[float, float, float]],
        charges: list[float],
        qm_indices: list[int] | None = None,
        qm_seeds: list[int] | None = None,
        qm_radius_angstrom: float | None = None,
        residue_ids: list[int] | None = None,
        charge: int = 0,
        multiplicity: int = 1,
        widths_angstrom: list[float] | None = None,
        polarizabilities_angstrom3: list[float] | None = None,
    ) -> None:
        """widths_angstrom: one Gaussian-smearing width per atom (0.0 = point charge).
        polarizabilities_angstrom3: one isotropic polarisability per atom (0.0 = not a
        polarizable site) for Thole-damped induced-dipole embedding -- see run_qmmm's
        thole_a. Both ignored for atoms in the QM region, like charges."""
        ...

    def with_link_atoms(
        self, bonds: list[tuple[int, int]], scale: float | None = None
    ) -> QmmmSystem:
        """Cap each cut bond with a scaled-position link H (default scale 1.09/1.53). Returns a new system."""
        ...

    def with_boundary_charges(
        self, bonds: list[tuple[int, int]], scheme: str
    ) -> QmmmSystem:
        """Boundary charge scheme for the MM host of each cut bond: "keep", "delete-host", "rc" or "rcd"."""
        ...

    def qm_molecule(self) -> Molecule:
        """The QM region (link hydrogens appended last) as a Molecule."""
        ...

    def point_charges(self) -> list[tuple[float, float, float, float]]:
        """Every POINT embedding charge as (q, x, y, z) in Bohr. Gaussian-smeared
        charges (width > 0) are excluded here -- see smeared_charges()."""
        ...

    def smeared_charges(self) -> list[tuple[float, float, float, float, float]]:
        """Every Gaussian-smeared embedding charge as (q, x, y, z, width_bohr)."""
        ...

    def mm_charge_positions(self) -> list[tuple[float, float, float]]:
        """Positions (Bohr) of every embedding charge, in the SAME canonical
        order as QmmmResult.mm_forces()'s rows: atom-centred charges (point
        and Gaussian-smeared interleaved, ascending full-structure atom
        index) first, then RC/RCD midpoints. NOT the concatenation of
        point_charges() then smeared_charges() unless every charge is one
        kind -- use this order, not those two lists', to interpret
        mm_forces()."""
        ...

    def qm_indices(self) -> list[int]: ...
    def mm_indices(self) -> list[int]: ...
    def qm_atom_count(self) -> int: ...
    def natoms(self) -> int: ...
    def atom_coords_angstrom(self) -> list[tuple[float, float, float]]:
        """Every atom's current position in Angstrom, in full-structure index order
        (the same ordering qm_indices()/mm_indices() index into), regardless of QM/MM role.
        """
        ...

    def link_atom_positions(self) -> list[tuple[float, float, float]]:
        """Link hydrogen positions in Angstrom."""
        ...

    def min_link_to_charge_distance(self) -> float | None:
        """Shortest link-H-to-MM-charge distance in Angstrom (diagnostic), or None."""
        ...

    def boundary_scheme(self) -> str: ...

class MmTopology:
    """Explicit-parameter AMBER-form MM force field topology (ferric-mm). Assigns no
    parameters of its own -- every number is caller-supplied data (see
    ``ferric.openmm.topology_from_openmm`` for one source of that data).
    """

    @staticmethod
    def from_amber_units(
        charges: list[float],
        sigmas_angstrom: list[float],
        epsilons_kcal: list[float],
        bonds: list[tuple[int, int, float, float]],
        angles: list[tuple[int, int, int, float, float]],
        torsions: list[tuple[int, int, int, int, int, float, float]],
    ) -> MmTopology:
        """AMBER-convention units (kcal/mol, Angstrom, degrees), converted once to a.u.

        bonds: (i, j, k_kcal_per_mol_per_ang2, r0_angstrom).
        angles: (i, j, k, k_theta_kcal_per_mol_per_rad2, theta0_degrees).
        torsions: (i, j, k, l, periodicity, k_phi_kcal_per_mol, phase_degrees).
        """
        ...

    def n_atoms(self) -> int: ...

class QmmmResult:
    """Result of run_qmmm. Gradients are dE/dR (Hartree/Bohr); mm_forces() is the FORCE on each charge."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"qmmm:<method>"`` and the grade is ``"ungraded"``: the
        validation page does not grade this entry point. The QM-region SCF certificate is the reference (its approximations and warnings carry the ``scf`` prefix); the partition, the embedding (MM charges, boundary scheme, link atoms, polarizable sites) and the MM force field are approximations; an unconverged SCF is a warning."""
        ...

    @property
    def energy(self) -> float:
        """QM/MM total (Hartree): scf_energy plus mm_energy["total"]. full_gradient() is its
        derivative, and run_optimize_qmmm minimizes the same quantity. Without mm_topology= there
        are no force-field terms and it equals scf_energy."""
        ...
    @property
    def scf_energy(self) -> float:
        """Embedded SCF energy alone (Hartree): the QM region in the field of the MM charges and
        polarizable sites, without the force-field terms."""
        ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def e_pol(self) -> float:
        """Thole-damped polarizable-embedding polarisation energy (Hartree).
        0.0 when no atom carries a nonzero polarisability."""
        ...
    @property
    def mm_energy(self) -> dict[str, float]:
        """MM force-field energy components (Hartree): bond/angle/torsion/lj/coulomb/total.
        All-zero when run_qmmm was not given mm_topology=.
        """
        ...

    def induced_dipoles(self) -> np.ndarray | None:
        """(n_sites, 3) converged Thole-damped induced dipoles (a.u.), in
        QmmmSystem.mm_indices() order filtered to alpha > 0. None when no
        atom was polarizable."""
        ...

    def qm_gradient(self) -> np.ndarray:
        """(n_qm + n_link, 3) dE/dR on the QM molecule as solved."""
        ...

    def mm_forces(self) -> np.ndarray:
        """(n_charges, 3) force on each embedding charge, in
        QmmmSystem.mm_charge_positions() order: atom-centred charges (point
        and Gaussian-smeared interleaved, ascending full-structure atom
        index), then RC/RCD midpoints. NOT QmmmSystem.point_charges() order
        once any charge is Gaussian-smeared -- point_charges() only lists the
        point subset, so zipping it with mm_forces() silently misaligns rows
        whenever a smeared charge is present. Zipping point_charges() with
        mm_forces() is only valid when smeared_charges() == [] (no smeared
        charges at all); otherwise read mm_charge_positions() alongside this
        array."""
        ...

    def full_gradient(self) -> np.ndarray:
        """(natoms_full, 3) dE/dR on every real atom: link rows projected onto hosts, MM forces
        mapped to atoms, PLUS the MM force-field gradient when mm_topology= was given.
        """
        ...

def run_qmmm(
    system: QmmmSystem,
    basis_name: str,
    method: str | None = None,
    xc: str | None = None,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    guess: str | None = None,
    mm_topology: MmTopology | None = None,
    thole_a: float | None = None,
    ri_j_precision: str | None = None,
    polarization_exclusions: str | None = None,
    memory_budget_gb: float | None = None,
    *,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
) -> QmmmResult:
    """QM/MM energy (SCF "rhf" default, "uhf", "rks" or "uks") + QM gradient + MM forces + full gradient.

    xc is required for "rks"/"uks" and rejected for "rhf"/"uhf".

    J and K are exact four-centre unless df_j_aux / df_k_aux name a fitting set
    (run_rhf's spellings); the gradients differentiate the energy that ran.

    An SCF that does not converge within max_iter raises ConvergenceError, for all four
    methods; no energy or forces are returned from it.

    mm_topology, if given, adds ferric-mm's AMBER-form force field under the additive QM/MM
    convention (MM-MM bonded/nonbonded + QM-MM Lennard-Jones; no QM-MM Coulomb, already inside
    the embedding). QM-MM Lennard-Jones follows the topology's own exclusion rules across the
    cut: pairs 1-2/1-3 apart through its bond list are skipped and 1-4 pairs are scaled by its
    LJ 1-4 factor (AMBER 0.5). QmmmResult.energy includes these terms; scf_energy is the embedded
    SCF energy without them and mm_energy lists them one by one. Omitting it is bit-identical to a topology with zero energy/gradient
    everywhere (QmmmResult.mm_energy reports all-zero, not absent).

    thole_a controls Thole damping for polarizable sites (system built with
    polarizabilities_angstrom3=): None/omitted = the standard default 2.1304;
    0.0 disables damping (bare point-dipole tensor); ignored when no atom is
    polarizable. QmmmResult.e_pol/.induced_dipoles() report the result. The
    QM gradient's polarizable Fock-term contribution is included for all
    four methods ("rhf"/"uhf"/"rks"/"uks"). full_gradient() DOES include
    every polarizable force term (a site's own dE_pol/dR_site plus the
    reaction force every embedding charge feels from the other sites'
    induced dipoles) for every method -- verified against finite differences
    on a colocated charge+alpha MM atom and a two-site mutual-induction case.
    Boundary charges (RC/RCD) combined with a polarizable site have no FD
    cross-check yet.

    polarization_exclusions: "molecule" (None = default) -- a site feels neither
    the permanent charges nor the induced dipoles of its own molecule, labelled
    by the system's residue_ids, else by the bonds of mm_topology; with neither,
    ValueError. "none" -- no exclusions (isolated sites such as ions only; an
    unexcluded TIP3P oxygen is polarized by its own hydrogens).
    """
    ...

class QmmmOptimizeResult:
    """Result of run_optimize_qmmm."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"qmmm-optimize:<method>"`` and the grade is ``"ungraded"``: the
        validation page does not grade this entry point. The SCF at the returned partition (re-solved: the driver does not return its own) is the reference; the partition, the embedding, the MM force field, the MM atoms that moved and the optimizer settings are approximations; ``converged = False`` is a warning."""
        ...

    @property
    def energy(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def steps(self) -> int: ...
    def system(self) -> QmmmSystem:
        """The partition at the final (optimized) geometry."""
        ...

    def energies(self) -> list[float]:
        """Total energy (Hartree) at every step, in order (length steps + 1)."""
        ...

def run_optimize_qmmm(
    system: QmmmSystem,
    basis_name: str,
    method: str | None = None,
    xc: str | None = None,
    move_mm: str | tuple[str, float] | tuple[str, list[int]] | None = None,
    mm_topology: MmTopology | None = None,
    max_steps: int | None = None,
    e_conv: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_warm_start: bool | None = None,
    scf_ri_j_precision: str | None = None,
    initial_hessian: str | None = None,
    trust_update: str | None = None,
    memory_budget_gb: float | None = None,
    scf_ri_k_local: float | None = None,
) -> QmmmOptimizeResult:
    """Optimize a QmmmSystem's geometry. Real QM atoms always move; MM atoms move per move_mm.

    move_mm: "none" (default, only QM atoms move), "all" (every MM atom moves too),
    ("within", radius_angstrom) (MM atoms within that distance of any QM atom, measured once
    at the starting geometry), or ("residues", [residue_id, ...]) (requires the system to have
    been built with residue_ids=; ValueError otherwise). Any value other than "none"/None
    requires mm_topology (ValueError otherwise).

    method/xc follow run_qmmm's convention: "rhf" (default), "uhf", "rks", "uks"; xc is
    required for the KS variants and rejected otherwise.

    `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the SCF at every
    step (names and defaults of `run_rhf`'s `max_iter`, `energy_conv`, `density_conv`).
    `scf_warm_start`: as in `run_optimize` (default True).
    `scf_ri_j_precision`: RI-J tensor storage, "f32" or "f64"; unset is "f64" here
    (geometry task: the f32 surface jitters between nearby geometries), an explicit
    "f32" is honoured.
    `initial_hessian`: "lindh" (default; the Lindh model Hessian of the whole structure,
    QM and MM atoms, restricted to the free atoms) or "simple" (the identity).
    `trust_update`: "ratio" (default) or "fixed". The search is Cartesian; the certificate
    records all three as `optimizer-coordinates`, `optimizer-initial-hessian` and
    `optimizer-trust-update`. Anything else raises ValueError.
    """
    ...

class BasisSet:
    """A Gaussian basis set (orbital or auxiliary/RI-fitting)."""

    @staticmethod
    def bundled(name: str) -> BasisSet:
        """Load a bundled basis set by name, case-insensitive (e.g. 'sto-3g',
        '6-31g(d,p)', 'def2-tzvp', 'cc-pvdz-ri'). Aliases are accepted:
        '6-31g*'/'6-31g(d)', '-ri' and '/c' for RIFIT sets, '/jk' for JKFIT
        sets, 'def2/jk' and 'def2-<x>-jkfit' for def2-universal-jkfit.
        Raises ValueError for an unknown name, listing the known ones.

        d shells follow Gaussian's convention: the 6-31G family (6-31G
        through 6-31++G**) is Cartesian 6D; the 6-311G family is spherical 5D
        on every element (Na-Ar included); all other sets are spherical.
        PySCF defaults to 5D, so compare 6-31G-family numbers with
        gto.M(..., cart=True) (water/6-31G*: about 1.4 mHa otherwise)."""
        ...

    @staticmethod
    def bundled_names() -> list[str]:
        """Primary names of every bundled basis set (orbital, RI, JK)."""
        ...

    @staticmethod
    def generate_aux(
        basis_set: BasisSet,
        mol: Molecule,
        kind: str = "accd",
        aux_threshold: float = 1e-5,
    ) -> BasisSet:
        """Auxiliary basis generated from the orbital basis `basis_set` by
        atomic Cholesky decomposition, for the elements of `mol`; it serves
        J, K and correlation. Pass it wherever a driver takes an auxiliary
        BasisSet, or its `name` where one takes a name.

        aux_threshold (Hartree, 1e-10 to 1e-2): the largest Coulomb
        self-energy a one-centre product of two orbital shells may keep
        outside the set. kind: 'accd' or 'acd' (the same functions with every
        primitive product). ValueError for an unknown kind, a threshold out of
        range, a missing element, or an angular momentum the linked libint2
        lacks."""
        ...

    @staticmethod
    def long_range_aux(
        aux: BasisSet,
        mol: Molecule,
        lr_aux_threshold: float,
        operator: str = "erf",
        omega: float | None = None,
        r0: float | None = None,
    ) -> BasisSet:
        """The shells of the fitting basis `aux` that a long-range interaction
        needs on the elements of `mol`, the set
        run_rs_mp2_rpa(lr_aux_threshold=) uses.

        operator: 'erf' (omega, Bohr^-1) or 'terf' (r0, Bohr; omega too if it
        is not 1/(r0 sqrt 2)). Whole shells are kept, the same on every atom
        of an element, until no function keeps more than lr_aux_threshold of
        its Coulomb self-repulsion outside the set in the one-centre block of
        erf(omega r)/r. Independent of the geometry; it may change with omega
        or r0. terf has no positive definite metric: fit it with the erf
        integrals of the set, then contract with the terf metric. ValueError
        for another operator, a threshold outside (0, 1), a missing element,
        or a threshold that keeps nothing."""
        ...

    @property
    def name(self) -> str:
        """Name of the set. That of a generated set ends in a fingerprint of
        its shells and loads the set in this process."""
        ...

    def elements(self) -> list[int]:
        """Atomic numbers this basis has shells for, ascending."""
        ...

    def shells(self, z: int) -> list[tuple[int, bool, list[float], list[float]]]:
        """Shells on element `z` in AO order: (l, pure, exponents [Bohr^-2],
        coefficients of normalised primitives). ValueError if `z` is absent."""
        ...

    def ecp_core_electrons(self, z: int) -> int:
        """Core electrons this basis's ECP replaces on element `z` (0 without
        an ECP for `z`)."""
        ...

    @staticmethod
    def from_bse_json(path: str) -> BasisSet:
        """Load a Basis Set Exchange JSON file (contractions renormalised)."""
        ...

    def n_functions(self, mol: Molecule) -> int:
        """Number of basis functions this set places on `mol` (spherical or
        Cartesian per shell, as the SCF builds them; ghost atoms included).
        For an orbital basis it is the run's ``nbf``; for an auxiliary
        (RI/JK-fit) basis it is ``naux``, which sizes the density-fitting
        tensors: a packed ``(P|mn)`` tensor holds at most
        ``naux * nbf * (nbf + 1) / 2`` elements (8 bytes each at f64, 4 at
        f32; see ``run_dft`` for which tensors a run holds and when one is
        smaller or square). Builds no integrals.
        ValueError when the basis does not cover an element of `mol`."""
        ...

class AoIntegrals:
    """AO integrals and J/K builds for one molecule in one basis (numpy).

    Bohr, Hartree, AOs in ferric's shell order. ECPs are applied as in
    run_rhf. `jk()` takes the TOTAL density: F = hcore() + J - 0.5 * K.
    `operator` is 'coulomb' (no omega) or 'erf'/'erfc' (omega > 0, Bohr^-1).
    """

    def __init__(self, mol: Molecule, basis_set: BasisSet) -> None: ...
    @property
    def nao(self) -> int: ...
    @property
    def nelec(self) -> int: ...
    def n_aux(self, aux: BasisSet) -> int:
        """Number of auxiliary functions `aux` places on this molecule: the
        first axis of ``df_mo``, and what ``aux_range`` bands. Builds no
        integrals."""
        ...
    def nuclear_repulsion(self) -> float: ...
    def shell_offsets(self) -> list[int]:
        """AO offset per shell plus trailing nao (length nshells + 1)."""
        ...
    def shell_atoms(self) -> list[int]: ...
    def ao_atoms(self) -> list[int]: ...
    def overlap(self) -> NDArray[np.float64]: ...
    def overlap_with(self, other: BasisSet) -> NDArray[np.float64]:
        """Cross overlap <mu|kappa> (nao, n_other) with `other` on the same
        molecule; columns in AoIntegrals(mol, other)'s AO order."""
        ...
    def cosx_k(
        self,
        density: NDArray[np.float64],
        *,
        grid: tuple[int, int] | tuple[int, int, str] | None = None,
        overlap_fit: bool | None = None,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        unit_scale: bool = False,
    ) -> NDArray[np.float64]:
        """Seminumerical (COSX) exchange K = sum (mu lam|g|nu sig) D_lam,sig of
        a symmetric AO density (nao, nao), as run_rhf(k_builder="cosx") builds
        it. operator / omega pick the kernel g as for link_k: "coulomb"
        (default, no omega), "erf" or "erfc" with omega > 0 (Bohr^-1); only
        the point-charge potential integrals change. grid / overlap_fit as
        run_rhf's cosx_grid / cosx_overlap_fit (default: pruned sgx (35, 194),
        overlap fit on, no final pass). unit_scale (default False) builds
        s * K(D / s) with s = max|D|, so the screens act on a unit-scale
        density: K(c D) = c K(D) to rounding, and a difference density is
        screened on its own scale; False (the default, unchanged from before
        unit_scale existed) screens at the density's absolute scale, as the
        SCF's k_builder="cosx" does. The grid is rebuilt on
        every call; cosx_builder builds it once."""
        ...
    def cosx_builder(
        self,
        *,
        grid: tuple[int, int] | tuple[int, int, str] | None = None,
        overlap_fit: bool | None = None,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        cache_gb: float = 1.0,
    ) -> CosxK:
        """A reusable COSX exchange builder (same grid / overlap_fit /
        operator / omega as cosx_k): the grid, pair bounds, overlap-fit factor
        and, up to cache_gb, the AO values on the grid are built once, and
        .k(D) equals cosx_k(D, ...) bit for bit. The object keeps this
        AoIntegrals alive."""
        ...
    def kinetic(self) -> NDArray[np.float64]: ...
    def nuclear(self) -> NDArray[np.float64]: ...
    def ecp(self) -> NDArray[np.float64] | None: ...
    def hcore(self) -> NDArray[np.float64]: ...
    def dipole(
        self, origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ) -> NDArray[np.float64]: ...
    def eri(
        self,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        max_gb: float = 2.0,
    ) -> NDArray[np.float64]: ...
    def eri_rows(
        self,
        row_start: int,
        row_stop: int,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
    ) -> NDArray[np.float64]:
        """Rows ``row_start:row_stop`` of ``eri()`` over its first index,
        shape ``(row_stop - row_start, nao, nao, nao)``, from the shell
        quartets that touch them only. A row has the same bits in every
        range. Give it to :class:`Panels` to keep the tensor in memory, on
        disk or recomputed. ValueError on an empty or out-of-range slice."""
        ...
    def eri3(
        self,
        aux: BasisSet,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        memory_budget_gb: float | None = None,
    ) -> NDArray[np.float64]: ...
    def eri3_block(
        self,
        aux: BasisSet,
        aux_atoms: Sequence[int],
        ao_atoms_left: Sequence[int],
        ao_atoms_right: Sequence[int] | None = None,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
    ) -> tuple[
        NDArray[np.float64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]
    ]:
        """A block of eri3: (P|mu nu) for P on aux_atoms, mu on ao_atoms_left,
        nu on ao_atoms_right (default: the left atoms); each list ascending
        and distinct. Returns (eri, aux_index, left_index, right_index) with
        eri == eri3(aux)[np.ix_(aux_index, left_index, right_index)]: the
        indices are into the full aux basis and this basis. Only the block's
        shell triples are computed (cost proportional to the block)."""
        ...
    def eri2(
        self,
        aux: BasisSet,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
    ) -> NDArray[np.float64]: ...
    def schwarz(
        self,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
    ) -> NDArray[np.float64]: ...
    def csam_x(
        self,
        operator: Literal["coulomb", "erf"] = "coulomb",
        omega: float | None = None,
    ) -> NDArray[np.float64]: ...
    def csb_m(
        self,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
    ) -> NDArray[np.float64]: ...
    def jk(
        self,
        density: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        thresh: float = 1e-12,
        *,
        hermi: Literal[0, 1, 2] = 1,
        screening: Literal["schwarz", "csb", "csam"] = "schwarz",
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(J, K) of an AO density, (nao, nao) or a (k, nao, nao) stack (built
        in one integral pass; J, K take the same shape). hermi (PySCF's): 1
        symmetric, checked; 0 any real D (J of (D + D^T)/2, K general, e.g. a
        transition density); 2 antisymmetric, checked (J = 0, K antisymmetric).
        screening: the SCF's `[scf] screening` bound, "csb" the rigorous
        distance-including one (see csb_m), single symmetric density only."""
        ...
    def j(
        self,
        density: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        thresh: float = 1e-12,
        *,
        hermi: Literal[0, 1, 2] = 1,
        screening: Literal["schwarz", "csb", "csam"] = "schwarz",
    ) -> NDArray[np.float64]:
        """J alone of an AO density, (nao, nao) or a (k, nao, nao) stack (k
        passes over the integrals), from the J-only integral-direct build: no
        exchange work. Equals jk(D)[0] to the screening error. Quartets are
        screened by (Schwarz or CSB bound) * max(|D_12|, |D_34|), the density
        blocks the Coulomb contraction reads. hermi as in jk (2 gives zeros).
        screening="csam" is refused for erfc."""
        ...
    def link_k(
        self,
        density: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        thresh: float = 1e-12,
        *,
        screening: Literal["schwarz", "csb", "csam"] = "schwarz",
    ) -> tuple[NDArray[np.float64], dict[str, int]]:
        """K of a symmetric AO density from the LinK builder, plus
        {"quartets"}. screening="csb" judges quartets by the combined Schwarz
        bound (distance-aware, rigorous for coulomb, erf, erfc);
        screening="csam" by the combined Schwarz approximation (non-rigorous,
        coulomb and erf only). Built as
        s * LinK(D / s) with thresh / s, s = max(1, max|D|)."""
        ...
    def ao2mo(
        self,
        c1: NDArray[np.float64],
        c2: NDArray[np.float64],
        c3: NDArray[np.float64],
        c4: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        max_gb: float = 2.0,
    ) -> NDArray[np.float64]:
        """MO ERIs (pq|rs), shape (k1, k2, k3, k4), integral-direct (no nao^4
        AO tensor; peak nao^2*k3*k4 plus the result, ValueError above max_gb)."""
        ...
    def df_mo(
        self,
        aux: BasisSet,
        c1: NDArray[np.float64],
        c2: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        aux_range: tuple[int, int] | None = None,
    ) -> NDArray[np.float64]:
        """Fitted B^P_pq (naux, k1, k2) with (pq|rs) ~ sum_P B^P_pq B^P_rs.
        ``aux_range=(p0, p1)`` returns only rows [p0, p1), equal to
        ``df_mo(...)[p0:p1]``: the fit still runs over every auxiliary
        function (blocks of raw integrals, never held whole), but only the
        band is kept (memory: the metric factor naux^2 plus the band). This is
        one MPI rank's share, ``ferric.parallel.world().aux_band(naux)``.
        """
        ...
    def df_mo_domain(
        self,
        aux: BasisSet,
        c1: NDArray[np.float64],
        c2: NDArray[np.float64],
        aux_atoms: Sequence[int],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
    ) -> NDArray[np.float64]:
        """``df_mo`` fitted with only the auxiliary functions on ``aux_atoms``
        (ascending atom indices), metric included: a local fitting domain.
        The first axis is those functions, in the full set's order."""
        ...
    def df_mo_batches(
        self,
        aux: BasisSet,
        c1: NDArray[np.float64],
        c2: NDArray[np.float64],
        *,
        batch_size: int | None = None,
        max_gb: float | None = None,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        aux_range: tuple[int, int] | None = None,
    ) -> DfMoBatches:
        """df_mo(aux, c1, c2) streamed in batches of p: an iterator of
        (i0, i1, B), B = df_mo(aux, c1, c2)[:, i0:i1, :] (naux, i1-i0, k2).
        max_gb bounds the batch and raw aux block sizes: the full
        (naux, k1, k2) and AO (P|mu nu) tensors are never held unless they
        fit the budget.

        Peak f64 words (A=naux, n=nao, b=batch rows, a=raw aux rows,
        T=A*b*k2, C=n*(k1+k2) for the iterator's copies of c1 and c2, M=2
        for coulomb/erfc and 4 for erf, whose metric factor is a regularized
        eigh): "half-transformed" ((P|mu q) built once, kept; batches are
        GEMMs) max(M*A^2 + C, A^2 + C + A*n*k2 + T + max(a*n^2, 2T));
        "recompute" (raw (P|mu nu) per batch) max(M*A^2 + C,
        A^2 + C + 2T + max(a*n^2, T)); one T is the previous batch, still
        held by the caller's loop.
        Half-transformed whenever it fits. batch_size defaults to the largest
        that fits max_gb (default 2 GiB, as eri()/ao2mo()) and is clamped to
        k1; a given batch_size must fit with one raw aux row. ValueError when
        the batch (one row if unset) does not fit; the budget is checked
        before c1 and c2 are copied."""
        ...
    def grad_nuclear_repulsion(self) -> NDArray[np.float64]:
        """dV_nn/dR, (natoms, 3), Hartree/Bohr."""
        ...
    def grad_hcore(self, density: NDArray[np.float64]) -> NDArray[np.float64]:
        """sum D dh/dR at fixed D (T + V + V_ECP), (natoms, 3); D total."""
        ...
    def grad_overlap(self, w: NDArray[np.float64]) -> NDArray[np.float64]:
        """sum W dS/dR, (natoms, 3), W used as given (SCF: subtract it)."""
        ...
    def grad_jk(
        self,
        density: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        aux: BasisSet | None = None,
        memory_budget_gb: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(gJ, gK) = d/dR of 1/2 Tr[D J(D)] and 1/2 Tr[D K(D)] at fixed D (any
        symmetric D, so bilinear terms follow by polarization). Closed-shell HF:
        gJ - 0.5 gK; UHF: gJ(Da+Db) - gK(Da) - gK(Db). aux: the df_jk(aux)
        fits instead (an SCF with df_j_aux=df_k_aux=aux)."""
        ...
    def hess_nuclear_repulsion(self) -> NDArray[np.float64]:
        """d2 V_nn / dx dy, shape (3N, 3N), Hartree/Bohr^2, index 3*atom + xyz."""
        ...
    def hess_hcore(self, density: NDArray[np.float64]) -> NDArray[np.float64]:
        """sum D d2h/dx dy at fixed D (kinetic, nuclear attraction, V_ECP), (3N, 3N)."""
        ...
    def hess_overlap(self, w: NDArray[np.float64]) -> NDArray[np.float64]:
        """sum W d2S/dx dy, (3N, 3N), W used as given (an SCF subtracts it)."""
        ...
    def hess_jk(
        self,
        density: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        aux: BasisSet | None = None,
        memory_budget_gb: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(hJ, hK) = second integral derivatives of 1/2 Tr[D J(D)] and
        1/2 Tr[D K(D)] at fixed D, each (3N, 3N). Closed-shell HF: hJ - 0.5 hK.
        aux: the df_jk(aux) fits instead (an SCF with df_j_aux=df_k_aux=aux)."""
        ...
    def hcore_deriv(self) -> NDArray[np.float64]:
        """dh/dx for every nuclear coordinate, (3N, nao, nao), incl. V_ECP."""
        ...
    def overlap_deriv(self) -> NDArray[np.float64]:
        """dS/dx for every nuclear coordinate, (3N, nao, nao)."""
        ...
    def jk_deriv(
        self,
        density: NDArray[np.float64],
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        aux: BasisSet | None = None,
        memory_budget_gb: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(Jx, Kx), each (3N, nao, nao): sum d(mn|ls)/dx D_ls and
        sum d(ml|ns)/dx D_ls. Closed-shell first-order Fock: hcore_deriv + Jx - 0.5 Kx.
        aux: d/dx of the df_jk(aux) fits' J[D] and K[D]."""
        ...
    def veff(
        self,
        density: NDArray[np.float64],
        xc: XcFunctional | None = None,
        aux: BasisSet | None = None,
        memory_budget_gb: float | None = None,
    ) -> tuple[float, NDArray[np.float64]]:
        """(E, V): V = J - 0.5 K (xc=None) or J - 0.5 (c_sr K_erfc + c_lr K_erf)
        + V_xc; E = 0.5 Tr[D (J - 0.5 mix K)] (+ E_xc). Fock = hcore() + V.
        aux: RI-J/RI-K (as df_j_aux=df_k_aux=aux). Builders cached per (mix, aux)."""
        ...
    def veff_polarized(
        self,
        d_a: NDArray[np.float64],
        d_b: NDArray[np.float64],
        xc: XcFunctional | None = None,
        aux: BasisSet | None = None,
        memory_budget_gb: float | None = None,
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        """(E, V_a, V_b): V_s = J(D_a + D_b) - mix K(D_s) (+ V_xc,s)."""
        ...
    def cphf(
        self,
        mo_coeff: NDArray[np.float64],
        mo_energy: Sequence[float],
        nocc: int,
        xc: XcFunctional | None = None,
        aux: BasisSet | None = None,
        memory_budget_gb: float | None = None,
    ) -> Cphf:
        """Closed-shell CPHF (xc=None) / CPKS for converged MOs; see Cphf.
        aux: RI-J/RI-K against that basis (as df_j_aux=df_k_aux=aux)."""
        ...
    def ucphf(
        self,
        mo_coeff_a: NDArray[np.float64],
        mo_coeff_b: NDArray[np.float64],
        mo_energy_a: Sequence[float],
        mo_energy_b: Sequence[float],
        nocc_a: int,
        nocc_b: int,
        xc: XcFunctional | None = None,
        aux: BasisSet | None = None,
        memory_budget_gb: float | None = None,
    ) -> Ucphf:
        """Open-shell UCPHF / UCPKS for converged per-spin MOs; see Ucphf."""
        ...
    def xc_functional(
        self,
        functional: str,
        grid_radial: int | None = None,
        grid_angular: int | None = None,
        grid_prune: str | None = None,
        grid_weight_cut: float | None = None,
        grid_partition: Literal["ssf", "becke"] | None = None,
    ) -> XcFunctional:
        """The functional on run_dft's grid (same grid kwargs), built once."""
        ...
    def split_ri_j(self, aux: BasisSet, integral_thresh: float = 1e-12) -> SplitRiJ:
        """J-only RI-J (Split-RI-J) against `aux`: no stored 3-index tensor,
        integrals recomputed in contracted form per build. Coulomb only."""
        ...
    def grid_lr_coulomb(
        self,
        omega: float,
        h: float,
        margin: float = 10.0,
        eps: float = 1e-11,
        memory_budget_gb: float | None = None,
    ) -> GridLrCoulomb:
        """Long-range (erf(omega r)/r) electrostatics of the whole neutral
        charge on a uniform grid of spacing h (bohr) reaching margin bohr
        past the nuclei: build(D) -> (M, E), M = J^LR[D] + V_ne^LR = dE/dD,
        E including E_nn^LR. Smoothed pair products are collocated
        analytically (eps: collocation threshold); one isolated FFT
        convolution. Reducing h reduces the discretization error only;
        margin (density truncated at the grid's edge) and eps (primitive
        screening) control separate errors, so h -> 0 converges to the
        truncated, screened result. Set-up and builds are admitted against
        memory_budget_gb and the process memory pool (MemoryBudgetError when
        they do not fit); each build charges the stored grids to its own
        call's pool, but between builds they are not charged to other calls,
        as with the df_jk and split_ri_j objects. Raises InputError unless omega, h, h^3 and eps are
        finite and > 0 and margin is finite and >= 0."""
        ...
    def df_jk(
        self,
        aux: BasisSet,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        memory_budget_gb: float | None = None,
    ) -> DfJk:
        """RI-J/RI-K fitters against `aux`, built once and reused per density."""
        ...
    def pvp(self) -> NDArray[np.float64]:
        """pVp W = sum_a <d_a mu|V|d_a nu> over the nuclei (nao x nao),
        ECP-effective charges as nuclear(): PySCF's int1e_pnucp, the
        small-component potential W / (4 c^2) of spin-free X2C and DKH."""
        ...
    def hcore_x2c(self, c: float | None = None) -> NDArray[np.float64]:
        """Spin-free X2C-1e core Hamiltonian (nao x nao), replacing T + V:
        built in the uncontracted basis and contracted back, as PySCF sfx2c1e
        (approx='1e', xuncontract=True). c in atomic units, default PySCF's
        137.03599967994. ValueError for an ECP atom or a non-positive c."""
        ...
    def provenance(self) -> dict[str, Any]:
        """What this object computed, as a dict (JSON-safe): ``object``,
        ``build`` (version, commit, dirty), ``basis`` (``name`` and
        ``elements``: ``[{z, source}]``, each element's data source:
        ``"BSE <set> v<n>, BSE package <v>"``, a fill, a local extension,
        ``"Psi4 <set> @<commit>"``, or ``"user-supplied"`` when the shells
        differ from the bundled set of that name), ``approximations``
        (``ecp``), and ``uses``: every distinct block configuration called so
        far, in first-call order, each ``{block, operator, aux, xc,
        approximations, calls}`` (``aux`` a basis record for fitted blocks,
        ``xc`` ``"<functional> on <grid>"``, ``None`` where not applicable).
        Recording never changes an array. Compose records with
        ``certificate_from_blocks``."""
        ...

class XcFunctional:
    """An XC functional on one molecule's grid, from AoIntegrals.xc_functional.

    eval / eval_polarized: semilocal (+ VV10) E_xc and V_xc as the SCF adds them;
    grad / grad_polarized: the XC gradient at fixed density (grid response
    included); hess / vxc_deriv and hess_polarized / vxc_deriv_polarized: its
    closed-shell and spin-polarized Hessian pieces (moving grid).
    Exact exchange is not included: see exchange_mix."""

    @property
    def name(self) -> str: ...
    @property
    def exchange_mix(self) -> tuple[float, float, float]:
        """(c_sr, c_lr, omega): closed-shell F = h + J - 0.5 (c_sr K_erfc +
        c_lr K_erf) + V_xc (omega == 0: h + J - 0.5 c_sr K + V_xc)."""
        ...
    def eval(
        self, density: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]: ...
    def eval_polarized(
        self, d_a: NDArray[np.float64], d_b: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]: ...
    def response(
        self, density: NDArray[np.float64], d1: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """d/dt V_xc(D + t D1) at t = 0 (LDA/GGA/hybrid/RSH-GGA and the tau-only
        meta-GGAs, pure or hybrid: SCAN/r2SCAN/TPSS/TPSSh/M06-2X; VV10 functionals add the derivative of the
        V_nl the SCF assembles, on its NLC grid)."""
        ...
    def response_polarized(
        self,
        d_a: NDArray[np.float64],
        d_b: NDArray[np.float64],
        d1_a: NDArray[np.float64],
        d1_b: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def grad(self, density: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def grad_polarized(
        self, d_a: NDArray[np.float64], d_b: NDArray[np.float64]
    ) -> NDArray[np.float64]: ...
    def hess(self, density: NDArray[np.float64]) -> NDArray[np.float64]:
        """d2 E_xc / dx dy at fixed total density, (3N, 3N), index 3*atom + xyz:
        the XC skeleton of run_frequencies(hessian="analytic-moving-grid"),
        grid response included (the derivative of grad). Closed-shell LDA/GGA,
        pure or global hybrid, on any grid (pruned or flat); meta-GGA, VV10,
        range-separated or double hybrids and ghost atoms raise
        ValueError. An ECP basis is accepted (V_ECP is not an XC term)."""
        ...
    def vxc_deriv(self, density: NDArray[np.float64]) -> NDArray[np.float64]:
        """dV_xc / dx at fixed total density, (3N, n, n), same moving grid as
        hess (the derivative of eval's V_xc): the XC part of the first-order
        KS matrix of a CPKS right-hand side. Same limits as hess."""
        ...
    def hess_polarized(
        self, d_a: NDArray[np.float64], d_b: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """d2 E_xc / dx dy at fixed spin densities, (3N, 3N): the XC skeleton of
        the analytic UKS Hessian (the derivative of grad_polarized).
        hess_polarized(D/2, D/2) equals hess(D). Same limits as hess."""
        ...
    def vxc_deriv_polarized(
        self, d_a: NDArray[np.float64], d_b: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """(dV_a / dx, dV_b / dx) at fixed spin densities, each (3N, n, n): the
        derivatives of eval_polarized's V_a and V_b. At (D/2, D/2) each equals
        vxc_deriv(D). Same limits as hess."""
        ...

class Cphf:
    """Closed-shell orbital response. Rotations U are (nvir, nocc).

    matvec(U) = (e_a - e_i) U + C_v^T F1(D1) C_o, D1 = density(U) =
    2 (C_v U C_o^T + h.c.), F1 = J - 0.5 mix K + f_xc. solve(rhs) gives U with
    matvec(U) = rhs; for a perturbation h1, rhs = -C_v^T h1 C_o.

    solve runs preconditioned CG until max |residual| < tol (tol > 0, else
    ValueError). The exact J/K screen is applied to the trial density scaled
    to unit size, so matvec is linear down to the smallest CG directions. A
    curvature p.matvec(p) below minus its dot-product round-off bound raises
    RuntimeError (the reference is not a minimum); one within the bound of
    zero raises RuntimeError as a stall."""

    def matvec(self, u: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def solve(
        self, rhs: NDArray[np.float64], tol: float = 1e-9, max_iter: int = 100
    ) -> NDArray[np.float64]: ...
    def density(self, u: NDArray[np.float64]) -> NDArray[np.float64]: ...

class Ucphf:
    """Open-shell twin of Cphf on (U_a, U_b); D1_s = C_vs U_s C_os^T + h.c.,
    F1_s = J(D1_a + D1_b) - mix K(D1_s) + f_xc_s."""

    def matvec(
        self, u_a: NDArray[np.float64], u_b: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def solve(
        self,
        rhs_a: NDArray[np.float64],
        rhs_b: NDArray[np.float64],
        tol: float = 1e-9,
        max_iter: int = 100,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
    def density(
        self, u_a: NDArray[np.float64], u_b: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...

class RaggedStore:
    """Variable-length float rows (pair blocks, strips, domain panels) in
    memory, on scratch disk, or recomputed by a producer. Every tier returns
    the same bits. RaggedStore(lens, tier, panel_rows) is a zeroed, writable
    store ("memory" or "disk"); RaggedStore.build(lens, producer, ...) fills it
    from producer(r) -> 1-D float array of length lens[r], or keeps the
    producer under tier="recompute" and calls it on every read."""

    def __init__(
        self,
        lens: Sequence[int],
        tier: Literal["memory", "disk"] = "memory",
        panel_rows: int = 1,
    ) -> None: ...
    @staticmethod
    def build(
        lens: Sequence[int],
        producer: Callable[[int], NDArray[np.float64]],
        tier: Literal["memory", "disk", "recompute"] = "memory",
        panel_rows: int = 1,
    ) -> RaggedStore: ...
    @property
    def n_rows(self) -> int: ...
    @property
    def total(self) -> int: ...
    @property
    def panel_rows(self) -> int: ...
    @property
    def tier(self) -> Literal["memory", "disk", "recompute"]: ...
    def row_len(self, r: int) -> int: ...
    def write_row(self, r: int, row: NDArray[np.float64]) -> None: ...
    def write_rows(self, r0: int, n: int, rows: NDArray[np.float64]) -> None:
        """Write rows r0..r0+n, packed as rows() returns them: one write on
        disk."""
        ...
    @property
    def io_calls(self) -> tuple[int, int]:
        """(reads, writes) made on the scratch file so far; (0, 0) off disk."""
        ...
    @staticmethod
    def row_panels(lens: Sequence[int], max_elems: int) -> list[tuple[int, int]]:
        """Consecutive rows of lens packed into panels (r0, r1): as many rows
        as fit max_elems elements, at least one."""
        ...
    def finish_writes(self) -> None: ...
    def row(self, r: int) -> NDArray[np.float64]: ...
    def rows(self, r0: int, n: int) -> NDArray[np.float64]: ...
    def panels(self) -> list[tuple[int, int, NDArray[np.float64]]]:
        """(r0, n, packed rows) for every run of panel_rows rows, in order."""
        ...
    def spans(self, spans: Sequence[tuple[int, int]]) -> list[NDArray[np.float64]]:
        """The packed rows of every span (r0, r1), in the order asked for: one
        read each on disk. Spans may skip, repeat and overlap."""
        ...
    def to_array(self) -> NDArray[np.float64]: ...
    def __len__(self) -> int: ...

class DfMoBatches:
    """Iterator from AoIntegrals.df_mo_batches: yields (i0, i1, B) with
    B (naux, i1 - i0, k2) for consecutive row ranges covering 0..k1.
    len() is the total number of batches."""

    @property
    def path(self) -> Literal["half-transformed", "recompute"]: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def aux_block(self) -> int:
        """Aux rows per raw (P|mu nu) block."""
        ...
    @property
    def peak_gb(self) -> float:
        """Planned peak memory, GiB (per-worker GEMM scratch not counted)."""
        ...
    @property
    def naux(self) -> int:
        """Length of B's first axis: naux, or the width of ``aux_range``."""
        ...
    @property
    def aux_range(self) -> tuple[int, int]:
        """Rows (p0, p1) of the full fitted B this iterator yields."""
        ...
    def __iter__(self) -> DfMoBatches: ...
    def __next__(self) -> tuple[int, int, NDArray[np.float64]]: ...
    def __len__(self) -> int: ...

class _NativeProgram:
    """Native half of ``ferric.tensor_program.Plan`` / ``Program``; use those.

    One lowered program for one set of input shapes, with its intermediate
    buffers. ``ops`` are ``(kind, operands, coefs, spec, naive, scaled, flops)``
    tuples over numbered values (inputs first); an operand is
    ``(value_id, [("p", axes) | ("r", shape), ...])``.
    """

    def __init__(
        self,
        n_inputs: int,
        input_shapes: list[list[int]],
        ops: list[
            tuple[
                str,
                list[tuple[int, list[tuple[str, list[int]]]]],
                list[float],
                str,
                bool,
                bool,
                float,
            ]
        ],
        outputs: list[tuple[int, list[tuple[str, list[int]]]]],
    ) -> None: ...
    def run(
        self,
        inputs: list[NDArray[np.float64]],
        outs: list[NDArray[np.float64] | None],
        accumulate: bool,
        scale: float,
    ) -> list[NDArray[np.float64] | float | None]: ...
    def run_many(
        self, batch: list[list[NDArray[np.float64]]], scale: float
    ) -> list[list[NDArray[np.float64] | float]]: ...
    @property
    def buffer_allocs(self) -> int: ...
    @property
    def calls(self) -> int: ...
    @property
    def nbytes(self) -> int: ...
    def buffer_ptrs(self) -> list[int]: ...
    def release(self) -> None: ...
    def levels(self) -> list[list[int]]: ...

class MpiWorld:
    """The MPI world of this process, from ``ferric.parallel.world()``: rank 0
    of size 1 without MPI, where every collective is a no-op. Collectives are
    called by every rank in the same order; arrays are C-contiguous float64."""

    @property
    def rank(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def is_root(self) -> bool: ...
    @property
    def mpi_enabled(self) -> bool:
        """Whether this build has MPI compiled in (the ``ferric-mpi`` wheel)."""
        ...
    def allreduce_sum(self, a: NDArray[np.float64], identical: bool = False) -> None:
        """Sum ``a`` over the ranks in place. ``identical=True`` then
        broadcasts rank 0's result so every rank holds the same bits."""
        ...
    def bcast(self, a: NDArray[np.float64]) -> None:
        """Overwrite ``a`` on every rank with rank 0's values, in place."""
        ...
    def barrier(self) -> None:
        """Block until every rank has arrived. A tagged vote: a rank in
        ``barrier`` while another is in ``all_true`` is a mis-paired
        collective, and EVERY rank raises ``ComputationError``; the ranks are
        still in step afterwards. Paired with a vote inside a ferric call on
        another rank, it fails there too (that call panics)."""
        ...
    def all_true(self, local: bool) -> bool:
        """True when ``local`` is true on every rank. A tagged vote, distinct
        from ``barrier``'s: pairing the two across ranks raises
        ``ComputationError`` on every rank."""
        ...
    def aux_band(self, naux: int) -> tuple[int, int]:
        """This rank's contiguous band (p0, p1) of naux items: the first
        naux % size ranks take one extra; (0, naux) at size 1."""
        ...

class SortedBasis:
    """The basis of `mol` with its atoms permuted: sorted atom k is input
    atom atoms.order[k], and likewise shells and aos. Shells stay grouped by
    atom in file order. Build AO quantities on `molecule` (the permuted
    molecule) and bring them back with to_input, or one axis with
    aos.scatter; the gathers are exact."""

    def __init__(
        self,
        mol: Molecule,
        basis_set: BasisSet,
        frame: CurveFrame | None = None,
        atoms: Permutation | None = None,
    ) -> None:
        """Atoms in curve order on `frame` (default: 2-bohr cells around the
        atoms), or by the explicit permutation `atoms`; not both."""
        ...
    @property
    def nao(self) -> int: ...
    @property
    def atoms(self) -> Permutation: ...
    @property
    def shells(self) -> Permutation: ...
    @property
    def aos(self) -> Permutation: ...
    @property
    def molecule(self) -> Molecule:
        """The atom-permuted molecule the sorted basis is built on."""
        ...
    def to_sorted(self, m: NDArray[np.float64]) -> NDArray[np.float64]:
        """An input-order AO matrix (nao, nao) in sorted order."""
        ...
    def to_input(self, m: NDArray[np.float64]) -> NDArray[np.float64]:
        """A sorted AO matrix (nao, nao) back in input order."""
        ...

class SplitRiJ:
    """Split-RI-J Coulomb builder from AoIntegrals.split_ri_j(aux): fitted J
    of a TOTAL symmetric density with no stored 3-index tensor."""

    @property
    def naux(self) -> int: ...
    @property
    def memory_bytes(self) -> int: ...
    def j(self, density: NDArray[np.float64]) -> NDArray[np.float64]:
        """(nao, nao) or a (k, nao, nao) stack, as AoIntegrals.jk."""
        ...

class CosxK:
    """COSX exchange builder from AoIntegrals.cosx_builder(...): grid, pair
    bounds, overlap-fit factor and (up to cache_gb) the AO values on the grid
    are built once; k(D) is cosx_k(D, ...) without rebuilding them."""

    @property
    def nao(self) -> int: ...
    @property
    def npts(self) -> int:
        """Points in the exchange grid."""
        ...
    @property
    def cache_bytes(self) -> int:
        """Bytes of AO values on the grid held for reuse (0 before the first
        k, at most cache_gb)."""
        ...
    @property
    def last_timings(self) -> dict[str, float]:
        """Seconds of the last k call's phases: total, ao_eval, kernel
        (A-build), blas, fit."""
        ...
    def k(
        self, density: NDArray[np.float64], *, unit_scale: bool = False
    ) -> NDArray[np.float64]:
        """K of a symmetric density (nao, nao) or a stack (k, nao, nao), in
        the same shape; equals cosx_k(D, ...) bit for bit. unit_scale as in
        cosx_k."""
        ...

class GridLrCoulomb:
    """Long-range electrostatics from AoIntegrals.grid_lr_coulomb(omega, h):
    the erf(omega r)/r part of electrons + nuclei on one uniform grid. Holds
    the grid, the smoothed nuclei and the transformed kernel; pair functions
    are recomputed on every build (memory is a few copies of the grid)."""

    @property
    def nao(self) -> int: ...
    @property
    def omega(self) -> float: ...
    @property
    def h(self) -> float: ...
    @property
    def eps(self) -> float: ...
    @property
    def beta(self) -> float:
        """Smoothing exponent, sqrt(2) (1 + sqrt(2)) omega^2."""
        ...
    @property
    def wr(self) -> float:
        """Residual kernel parameter: 2/beta + 1/wr^2 = 1/omega^2."""
        ...
    @property
    def shape(self) -> tuple[int, int, int]: ...
    @property
    def origin(self) -> tuple[float, float, float]: ...
    @property
    def padded_shape(self) -> tuple[int, int, int]: ...
    @property
    def n_pairs(self) -> int: ...
    @property
    def memory_bytes(self) -> int: ...
    def build(self, density: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
        """(M, E) for a symmetric TOTAL AO density (nao, nao): M = J^LR[D] +
        V_ne^LR (= dE/dD), E = 1/2 D.J^LR.D + D.V_ne^LR + E_nn^LR."""
        ...

class ShellBounds:
    """Schwarz-type shell-pair bounds of one operator over an AoIntegrals
    basis: q[i, j] = sqrt(max |(mu nu|mu nu)|), row_max[i] = max_j q[i, j].
    flavor="schwarz" is the table every direct/DF/LinK screen uses
    (prescreening off, floored at 1e-100, terfc inflated); "trace" sums the diagonal where
    "schwarz" takes its largest element; "tight" is the
    QQR-3 seed (engine precision 1e-30, no floor)."""

    def __init__(
        self,
        ints: AoIntegrals,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        flavor: Literal["schwarz", "trace", "tight"] = "schwarz",
    ) -> None: ...
    @staticmethod
    def from_table(q: NDArray[np.float64]) -> ShellBounds:
        """Wrap a square table of pair factors (any bound)."""
        ...
    @staticmethod
    def aux(
        ints: AoIntegrals,
        aux: BasisSet,
        operator: Literal["coulomb", "erf", "erfc"] = "coulomb",
        omega: float | None = None,
        flavor: Literal["schwarz", "trace", "tight"] = "schwarz",
    ) -> NDArray[np.float64]:
        """Per-aux-shell factors sqrt(max_a |(P_a|P_a)|), shape (naux_shell,)."""
        ...
    @property
    def q(self) -> NDArray[np.float64]: ...
    @property
    def row_max(self) -> NDArray[np.float64]: ...
    @property
    def max(self) -> float: ...
    @property
    def nshells(self) -> int: ...

class ShellPairSet:
    """The kept shell pairs of a ShellBounds table under ferric's one keep
    rule: keep (i, j) iff q[i, j] * factors[0] * factors[1] ... > thresh
    (strict); thresh <= 0 keeps every pair. triangle="lower" enumerates
    j <= i, "full" every ordered pair; order="row_major" is i then j
    ascending, "bound_descending" the same pairs stably sorted by q, largest
    first (ties in row-major order)."""

    def __init__(
        self,
        bounds: ShellBounds,
        thresh: float,
        factors: list[float] = ...,
        *,
        triangle: Literal["lower", "full"] = "lower",
        order: Literal["row_major", "bound_descending"] = "row_major",
    ) -> None: ...
    @staticmethod
    def all(nshells: int, triangle: Literal["lower", "full"] = "lower") -> ShellPairSet:
        """Every pair of the triangle, row-major, without bounds."""
        ...
    @property
    def pairs(self) -> NDArray[np.int64]:
        """The pairs, shape (npairs, 2), in order."""
        ...
    @property
    def bounds(self) -> NDArray[np.float64] | None:
        """The unscaled table value of each pair; None for all()."""
        ...
    def in_order(
        self, order: Literal["row_major", "bound_descending"]
    ) -> ShellPairSet: ...
    def partners(self, i: int) -> NDArray[np.uint32]:
        """Partners j of row i, ascending (row-major sets)."""
        ...
    def count_above(self, cut: float) -> int:
        """Number of leading pairs with bound > cut (bound-descending sets)."""
        ...
    @property
    def nshells(self) -> int: ...
    @property
    def order(self) -> Literal["row_major", "bound_descending"]: ...
    def __len__(self) -> int: ...

def empty_shell_pairs(ints: AoIntegrals, precision: float = ...) -> NDArray[np.bool_]:
    """Shell pairs libint2 returns null for whatever the other side is: no
    primitive pair of theirs survives its screen at precision (default 1e-14,
    the density-fitting value; 0 = no screen). Symmetric (nshell, nshell).
    The 3-index fills skip them; terf/terfc integrals do not use this screen."""
    ...

def packed_index(p: int, q: int) -> int:
    """Packed lower-triangle index of (p, q), p >= q: p (p + 1) / 2 + q."""
    ...

def packed_len(n: int) -> int:
    """Length of a packed lower triangle over n indices: n (n + 1) / 2."""
    ...

class DfJk:
    """Density-fitted J and K from AoIntegrals.df_jk(aux); TOTAL density in,
    so the closed-shell Fock matrix is hcore() + J - 0.5 * K."""

    @property
    def naux(self) -> int: ...
    def j(
        self, density: NDArray[np.float64], *, hermi: Literal[0, 1, 2] = 1
    ) -> NDArray[np.float64]: ...
    def k(
        self, density: NDArray[np.float64], *, hermi: Literal[0, 1, 2] = 1
    ) -> NDArray[np.float64]: ...
    def jk(
        self, density: NDArray[np.float64], *, hermi: Literal[0, 1, 2] = 1
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """hermi and (k, nao, nao) stacks as AoIntegrals.jk; RI-K is exact
        for any D; a stack is a loop over its densities."""
        ...
    def k_occ(self, c_occ: NDArray[np.float64]) -> NDArray[np.float64]:
        """RI-K of D = c_occ @ c_occ.T from the coefficients (nao, m): the
        SCF's occupied path, about m/nao of k(D)'s cost; agrees with k(D) to
        the DF-K reassociation floor. No occupation factor: for D = 2 C C^T
        pass sqrt(2) * C. ValueError for a row count other than nao or a
        non-finite entry."""
        ...

class SymmetricRhfResult:
    """Result of run_rhf(symmetry=True) (point-group-blocked closed-shell RHF)
    and of run_dft / run_ksdft(symmetry=True) (blocked closed-shell RKS).

    A distinct type: the SCF ran on the reoriented, symmetrized geometry, so
    `energy` belongs to that geometry and AO matrices would be in a rotated
    frame. density(), mo_coefficients() and gradient() raise
    NotImplementedError; no function that takes an RhfResult accepts this."""

    energy: float
    total_energy: float
    converged: bool
    iterations: int
    point_group: str
    orbital_irreps: list[str]
    max_symmetrization_shift: float

    def orbital_energies(self) -> NDArray[np.float64]:
        """MO-column order (occupied first), aligned with orbital_irreps."""
        ...
    def irrep_occupations(self) -> dict[str, int]:
        """Electrons per irrep of the converged state."""
        ...
    def symbols(self) -> list[str]: ...
    def symmetrized_coords(self) -> list[tuple[float, float, float]]:
        """Symmetrized geometry in the symmetry frame, Angstrom."""
        ...
    def frame_transform(self) -> tuple[list[list[float]], list[float]]:
        """(R, origin), origin in Angstrom: r_sym = R @ (r_in - origin) maps input
        coords (Molecule.coords(), Angstrom) onto symmetrized_coords()."""
        ...
    def density(self) -> NoReturn: ...
    def mo_coefficients(self) -> NoReturn: ...
    def gradient(self) -> NoReturn: ...

class RhfResult:
    """Result of a closed-shell RHF (or run_ksdft KS-DFT) calculation."""

    @property
    def n_retained(self) -> int:
        """Molecular orbitals the SCF kept. Below the number of basis functions
        when the basis is nearly linearly dependent; the MO columns after these
        are zero and carry the placeholder energy 1e6."""
        ...

    @property
    def n_dropped(self) -> int:
        """Basis functions the SCF dropped as linearly dependent (0 for a
        well-conditioned basis). When it is not 0 the certificate's ``lindep``
        entry gives the cutoff and the smallest overlap eigenvalue kept."""
        ...

    @property
    def ri_j_precision(self) -> str | None:
        """Storage precision of the RI-J tensor the SCF actually used:
        ``"f64"`` (the default) or ``"f32"`` (when named; f64 accumulation).
        ``None`` when J was not density-fitted."""
        ...
    @property
    def ri_k_precision(self) -> str | None:
        """RI-K dressed-tensor storage the SCF used ("f64"/"f32"), None without RI-K."""
        ...
    @property
    def precision(self) -> dict[str, Any]:
        """Precision provenance: ``{"precision": "f64" | "mixed",
        "counter_scope": "process", "kernels": [...]}``, one kernel entry per
        mixed-precision kernel allowed or run (``kernel``, ``requested``,
        ``mode``, ``device`` (``None`` unless ``calls_mixed > 0``),
        ``calls_mixed``, ``calls_f64_fallback``, ``ladder``, ``error_bound``).
        ``counter_scope`` is ``"process"``: the counts are process-wide, so a
        calculation running concurrently in this process is counted too
        (sequential runs are exact). An all-f64 run is
        ``{"precision": "f64", "counter_scope": "process", "kernels": []}``."""
        ...
    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate: ``capability`` (``"rhf"``, ``"ksdft"``,
        ``"uhf"`` or ``"rohf"``), ``build`` (``{"version", "commit",
        "dirty"}``), ``grade`` (``"proven"``, ``"proven_narrow"``,
        ``"smoke"``, ``"spike"``, ``"stub"`` or ``"ungraded"``; an
        unconverged SCF is ``"ungraded"``), ``grade_source``,
        ``measured_error``, ``approximations`` (``[{"name", "detail"}]``),
        ``precision`` and ``warnings`` (``list[str]``, with one entry per
        element, basis or functional of the run outside the solver's energy
        anchor; such a warning does not change the grade)."""
        ...

    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float:
        """Total SCF energy in Hartree."""
        ...

    @property
    def converged(self) -> bool:
        """Whether the SCF met convergence thresholds."""
        ...

    @property
    def iterations(self) -> int:
        """Number of SCF iterations run."""
        ...

    @property
    def computed_quartets(self) -> int:
        """Number of unique two-electron integral quartets actually computed."""
        ...

    @property
    def one_step_energy_drop(self) -> float | None:
        """First-order energy change (Hartree) of one plain Roothaan step from the
        converged density, ``Tr[F[D] (D' - D)]``; ``<= 0``, and zero (to rounding)
        only at a stationary aufbau state. A value below ``-stationarity_tol``
        marks a converged exit that is not a stationary point. ``None`` when the
        exit is not an aufbau convergence (not converged, MOM, Fermi smearing,
        ``fractional_occ``, ``irrep_nelec``)."""
        ...

    @property
    def stationarity_tol(self) -> float | None:
        """The tolerance ``one_step_energy_drop`` is judged against:
        ``energy_conv + span * (nbasis * density_conv)**2`` with ``span`` the
        orbital-energy range of the final Fock matrix; ``None`` without a
        convergence record."""
        ...

    @property
    def exit_reason(self) -> str:
        """ScfExit variant name: "Converged", "Stalled", "Diverged", "MaxIter" (the
        iteration cap was reached) or "NotCertified" (ROHF/ROKS only)."""
        ...

    @property
    def final_de(self) -> float | None:
        """|E - E_prev| (Hartree), the value the convergence gate judged at the final iteration
        (it lags the returned density by one step at MaxIter); None if not recorded."""
        ...

    @property
    def final_dp_rms(self) -> float | None:
        """RMS density change the gate judged at the final iteration (gated at density_conv)."""
        ...

    @property
    def final_dp_max(self) -> float | None:
        """Max-element density change the gate judged at the final iteration (gated at 10 * density_conv)."""
        ...

    @property
    def final_diis_err_max(self) -> float | None:
        """Max |FDS - SDF| at the final iteration. Diagnostic only, never a gate."""
        ...

    @property
    def conv_thresholds(self) -> tuple[float, float] | None:
        """(energy_conv, density_conv) this SCF was judged against."""
        ...

    @property
    def unmet_criteria(self) -> list[str] | None:
        """Gate criteria the final judged iteration did not meet, a subset of
        ["dp_rms", "dp_max", "dE", "err_max"]; empty if all were met; None if not
        recorded. "err_max" appears only when ADIIS/EDIIS stalled: the density
        settled while the DIIS error was above diis_switch_thresh, the exit was
        refused and the run restarted on Pulay DIIS."""
        ...

    @property
    def convergence_summary(self) -> str:
        """One-line exit summary (reason, iterations, residuals vs thresholds); the
        text of the RuntimeWarning run_rhf emits when the SCF does not converge. When the
        dE criterion is unmet and energy_conv is below the estimated noise floor of dE for
        the system, it says so."""
        ...

    def density(self) -> NDArray[np.float64]:
        """AO-basis density matrix (n_bf x n_bf)."""
        ...

    def orbital_energies(self) -> NDArray[np.float64]:
        """Molecular orbital energies (Hartree): occupied, then virtual, each block ascending."""
        ...

    def mo_coefficients(self) -> NDArray[np.float64]:
        """MO coefficient matrix C (n_bf x n_mo), column k = MO k."""
        ...

    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient dE/dR as an (natoms, 3) array in
        Hartree/Bohr, rows in the Molecule's atom order, if the run had
        with_gradient=True, else None. Same layout as DftResult.gradient()
        and the periodic results' gradient()."""
        ...

    @property
    def cosx_final_pass(self) -> dict[str, float | int | str] | None:
        """The COSX final-grid pass: ``{"e_scf_grid", "e_final",
        "npts_scf_grid", "npts_final_grid", "gradient_differentiates"}``, or
        None when no pass ran. ``energy`` is ``e_final`` when it ran."""
        ...

    @property
    def df_guess(self) -> dict[str, float | int | str | bool | None] | None:
        """The DF-guess pre-stage (``df_guess=``): ``{"ran", "reason", "aux",
        "df_iterations", "df_converged", "df_energy", "fallback"}``. ``ran``
        says whether the exact SCF started from the density-fitted
        pre-stage's density and ``reason`` why not; ``iterations`` counts the
        exact stage only."""
        ...

    @property
    def guess_basis(self) -> dict[str, float | int | str | bool | None] | None:
        """The secondary-basis guess (``guess_basis=``): ``{"basis",
        "projection", "iterations", "energy", "nbasis_guess",
        "nbasis_target", "converged", "unconverged_reason",
        "used_as_guess"}`` describing the secondary SCF, or None when no
        secondary-basis guess ran. When ``converged`` is False the target
        started from its default guess (``used_as_guess`` False) and
        ``unconverged_reason`` says why the secondary stopped."""
        ...

class UhfResult:
    """Result of an open-shell UHF or ROHF calculation.

    Orbital layout, per spin s in (alpha, beta): ``mo_coefficients_s()`` is
    (n_bf, n_mo) with column k = MO k in ascending ``orbital_energies_s()``
    order, ``occupations_s()`` holds each column's occupation (0 or 1 for an
    aufbau or MOM state) and ``density_s() == C_s @ diag(occ_s) @ C_s.T``
    to the SCF's density convergence (UHF returns the last iteration's
    density next to the orbitals of that iteration's Fock matrix).
    ROHF has one MO set: the beta coefficients and energies are the alpha
    ones (energies of the Roothaan effective Fock), and only the occupations
    differ. AOs are in ferric's shell order (see ``AoIntegrals``)."""

    @property
    def n_retained(self) -> int:
        """Molecular orbitals the SCF kept. Below the number of basis functions
        when the basis is nearly linearly dependent; the MO columns after these
        are zero and carry the placeholder energy 1e6."""
        ...

    @property
    def n_dropped(self) -> int:
        """Basis functions the SCF dropped as linearly dependent (0 for a
        well-conditioned basis). When it is not 0 the certificate's ``lindep``
        entry gives the cutoff and the smallest overlap eigenvalue kept."""
        ...

    @property
    def precision(self) -> dict[str, Any]:
        """Precision provenance: ``{"precision": "f64" | "mixed",
        "counter_scope": "process", "kernels": [...]}``, one kernel entry per
        mixed-precision kernel allowed or run (``kernel``, ``requested``,
        ``mode``, ``device`` (``None`` unless ``calls_mixed > 0``),
        ``calls_mixed``, ``calls_f64_fallback``, ``ladder``, ``error_bound``).
        ``counter_scope`` is ``"process"``: the counts are process-wide, so a
        calculation running concurrently in this process is counted too
        (sequential runs are exact). An all-f64 run is
        ``{"precision": "f64", "counter_scope": "process", "kernels": []}``."""
        ...
    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate: ``capability`` (``"rhf"``, ``"ksdft"``,
        ``"uhf"`` or ``"rohf"``), ``build`` (``{"version", "commit",
        "dirty"}``), ``grade`` (``"proven"``, ``"proven_narrow"``,
        ``"smoke"``, ``"spike"``, ``"stub"`` or ``"ungraded"``; an
        unconverged SCF is ``"ungraded"``), ``grade_source``,
        ``measured_error``, ``approximations`` (``[{"name", "detail"}]``),
        ``precision`` and ``warnings`` (``list[str]``, with one entry per
        element, basis or functional of the run outside the solver's energy
        anchor; such a warning does not change the grade)."""
        ...
    @property
    def one_step_energy_drop(self) -> float | None:
        """First-order energy change (Hartree) of one plain Roothaan step from the
        converged density, ``Tr[F[D] (D' - D)]``; ``<= 0``, and zero (to rounding)
        only at a stationary aufbau state. A value below ``-stationarity_tol``
        marks a converged exit that is not a stationary point. ``None`` when the
        exit is not an aufbau convergence (not converged, MOM, Fermi smearing,
        ``fractional_occ``, ``irrep_nelec``)."""
        ...
    @property
    def stationarity_tol(self) -> float | None:
        """The tolerance ``one_step_energy_drop`` is judged against:
        ``energy_conv + span * (nbasis * density_conv)**2`` with ``span`` the
        orbital-energy range of the final Fock matrix; ``None`` without a
        convergence record."""
        ...

    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float:
        """Total SCF energy in Hartree."""
        ...

    @property
    def converged(self) -> bool:
        """Whether the SCF met convergence thresholds."""
        ...

    @property
    def iterations(self) -> int:
        """Number of SCF iterations run."""
        ...

    @property
    def computed_quartets(self) -> int:
        """Number of unique two-electron integral quartets actually computed."""
        ...

    def density_alpha(self) -> NDArray[np.float64]:
        """Alpha-spin AO-basis density matrix (n_bf x n_bf)."""
        ...

    def density_beta(self) -> NDArray[np.float64]:
        """Beta-spin AO-basis density matrix (n_bf x n_bf)."""
        ...

    def orbital_energies_alpha(self) -> NDArray[np.float64]:
        """Alpha-spin orbital energies (Hartree), ascending."""
        ...

    def orbital_energies_beta(self) -> NDArray[np.float64]:
        """Beta-spin orbital energies (Hartree), ascending; ROHF: the alpha ones."""
        ...

    def mo_coefficients_alpha(self) -> NDArray[np.float64]:
        """Alpha MO coefficients (n_bf x n_mo), column k = alpha MO k."""
        ...

    def mo_coefficients_beta(self) -> NDArray[np.float64]:
        """Beta MO coefficients (n_bf x n_mo); ROHF: the alpha matrix."""
        ...

    def occupations_alpha(self) -> NDArray[np.float64]:
        """Alpha occupation per alpha MO column, diag(C^T S D_alpha S C)."""
        ...

    def occupations_beta(self) -> NDArray[np.float64]:
        """Beta occupation per beta MO column, diag(C^T S D_beta S C)."""
        ...

    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient dE/dR as an (natoms, 3) array in
        Hartree/Bohr, rows in the Molecule's atom order, if the run had
        with_gradient=True, else None. Same layout as DftResult.gradient()
        and the periodic results' gradient()."""
        ...

    @property
    def cosx_final_pass(self) -> dict[str, float | int | str] | None:
        """The COSX final-grid pass: ``{"e_scf_grid", "e_final",
        "npts_scf_grid", "npts_final_grid", "gradient_differentiates"}``, or
        None when no pass ran. ``energy`` is ``e_final`` when it ran."""
        ...

    @property
    def guess_basis(self) -> dict[str, float | int | str | bool | None] | None:
        """The secondary-basis guess (``guess_basis=``): ``{"basis",
        "projection", "iterations", "energy", "nbasis_guess",
        "nbasis_target", "converged", "unconverged_reason",
        "used_as_guess"}`` describing the secondary SCF, or None when no
        secondary-basis guess ran. When ``converged`` is False the target
        started from its default guess (``used_as_guess`` False) and
        ``unconverged_reason`` says why the secondary stopped."""
        ...

class CdftConstraint:
    """One constrained-DFT fragment constraint.

    ``target`` is a Becke fragment POPULATION in electrons, not a net charge:
    ``kind="charge"`` constrains N_alpha + N_beta on the fragment (2.0 on a He
    atom = neutral He, 1.0 = He+); ``kind="spin"`` constrains N_alpha - N_beta.
    ``atoms`` are 0-based, non-empty and unique. An unknown ``kind``, an empty or
    negative/duplicated atom list, or a non-finite target raise ``ValueError``.
    """

    def __init__(
        self, atoms: list[int], target: float, kind: str = "charge"
    ) -> None: ...
    @property
    def atoms(self) -> list[int]: ...
    @property
    def target(self) -> float: ...
    @property
    def kind(self) -> str:
        """``"charge"`` or ``"spin"``."""
        ...

class CdftResult:
    """Result of ``run_cdft`` (constrained UHF/UKS).

    A returned result always has a converged outer (lambda) loop -- an
    unconverged one raises ``RuntimeError`` -- but the inner SCF at the final
    lambda may not be; ``converged`` requires both.
    """

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"cdft:uhf"`` or ``"cdft:uks"`` and the grade is ``"ungraded"``: the
        validation page does not grade this entry point. The UHF/UKS certificate at the constrained density is the reference; each constraint (fragment, kind, target, multiplier, population), the Becke weight grid and the outer-loop settings are approximations; an unconverged inner SCF or constraint is a warning."""
        ...

    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float:
        """Energy (Ha) at the constrained density, without the constraint term."""
        ...

    @property
    def converged(self) -> bool:
        """``scf_converged`` and every |population - target| < ``lambda_tol``."""
        ...

    @property
    def scf_converged(self) -> bool:
        """Whether the inner SCF at the final lambda converged."""
        ...

    @property
    def iterations(self) -> int:
        """Inner SCF iterations of the final solve."""
        ...

    @property
    def outer_iterations(self) -> int:
        """Outer lambda-Newton iterations."""
        ...

    @property
    def lambdas(self) -> list[float]:
        """Lagrange multipliers (Ha per electron), one per constraint."""
        ...

    @property
    def populations(self) -> list[float]:
        """Achieved fragment populations (electrons), one per constraint."""
        ...

    @property
    def targets(self) -> list[float]:
        """Requested targets, one per constraint."""
        ...

    @property
    def kinds(self) -> list[str]:
        """Constraint kinds (``"charge"``/``"spin"``), one per constraint."""
        ...

    @property
    def residuals(self) -> list[float]:
        """population - target per constraint (electrons), in input order."""
        ...

    @property
    def max_constraint_error(self) -> float:
        """max |population - target| over constraints (electrons); NaN if any residual is NaN."""
        ...

    @property
    def lambda_tol(self) -> float:
        """The outer-loop tolerance used."""
        ...

    @property
    def hamiltonian_key(self) -> str:
        """Canonical key of the electronic Hamiltonian (functional, J/K
        fitting, exchange builder, XC grid, external potential); two states
        whose keys differ cannot be coupled."""
        ...

    def density_alpha(self) -> NDArray[np.float64]:
        """Alpha-spin AO-basis density matrix (n_bf x n_bf)."""
        ...

    def density_beta(self) -> NDArray[np.float64]:
        """Beta-spin AO-basis density matrix (n_bf x n_bf)."""
        ...

    def orbital_energies_alpha(self) -> NDArray[np.float64]:
        """Alpha-spin orbital energies (Hartree) of the lambda-augmented Fock."""
        ...

    def orbital_energies_beta(self) -> NDArray[np.float64]:
        """Beta-spin orbital energies (Hartree) of the lambda-augmented Fock."""
        ...

    @property
    def nocc(self) -> tuple[int, int]:
        """Occupied (alpha, beta) orbital counts."""
        ...

    def mo_coeff_alpha(self) -> NDArray[np.float64]:
        """Alpha MO coefficients (n_bf x n_mo); the first nocc[0] columns are occupied."""
        ...

    def mo_coeff_beta(self) -> NDArray[np.float64]:
        """Beta MO coefficients (n_bf x n_mo); the first nocc[1] columns are occupied."""
        ...

    def weight_matrix(self, index: int) -> NDArray[np.float64]:
        """AO-basis Becke weight operator W of constraint ``index``; the population of a
        density pair is trace(W @ (Da + Db)) (charge) or trace(W @ (Da - Db)) (spin)."""
        ...

class CdftCouplingResult:
    """Wu-Van Voorhis coupling between two cDFT diabats (``cdft_coupling``)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"cdft-coupling"`` and the grade is ``"ungraded"``: the
        validation page does not grade this entry point. State A's certificate is the reference; state B's approximations and warnings carry the prefix ``state B``; the Wu-Van Voorhis formula is recorded as an approximation."""
        ...

    @property
    def h_ab(self) -> float:
        """Orthogonalized coupling (Ha). The sign is a phase convention; compare |h_ab|."""
        ...

    @property
    def s_ab(self) -> float:
        """Determinant overlap <Psi_a|Psi_b>."""
        ...

    @property
    def e_a(self) -> float:
        """Energy of state A (Ha)."""
        ...

    @property
    def e_b(self) -> float:
        """Energy of state B (Ha)."""
        ...

class OptimizeResult:
    """Result of a geometry optimization."""

    @property
    def energy(self) -> float:
        """Final optimized energy in Hartree."""
        ...

    @property
    def converged(self) -> bool:
        """Whether the optimization converged."""
        ...

    @property
    def steps(self) -> int:
        """Number of optimization steps."""
        ...

    def mol(self) -> Molecule:
        """The optimized geometry as a new Molecule."""
        ...
    @property
    def energy_trace(self) -> list[float]:
        """Energy at every point the optimizer EVALUATED, in order.

        `energy`, `steps` and `converged` cannot distinguish "ran out of steps
        near a minimum" from "walked uphill and oscillated". MEASURED: a
        diverging embedded optimization shows +0.2045 Ha above its best here
        while reporting the same three scalars as a healthy run. Feed it to
        `tools.viz.energy_plots.optimization_trace`.
        """
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"optimize:<kind>"``; the grade is that method.kind's row of
        validation.md, capped at the grade of the SCF at the returned geometry (re-solved: the
        driver does not return its own), whose approximations and warnings are
        inherited. The gradient and optimizer settings are approximations; ``converged = False`` is ``"ungraded"``; a failed final-point SCF is ``"ungraded"`` with the reason as a warning."""
        ...

class MdResult:
    """Result of a molecular dynamics run (`run_aimd`, `run_ffmd`).

    One entry per recorded frame: step 0 and every `stride`-th step. Energies in
    Hartree, times in fs, positions in Angstrom, velocities in Angstrom/fs.
    """

    @property
    def steps(self) -> list[int]:
        """Step index of each recorded frame."""
        ...

    @property
    def times_fs(self) -> NDArray[np.float64]:
        """Simulation time of each frame, fs."""
        ...

    @property
    def potential_energies(self) -> NDArray[np.float64]:
        """Potential energy of each frame, Hartree."""
        ...

    @property
    def kinetic_energies(self) -> NDArray[np.float64]:
        """Kinetic energy of each frame, Hartree."""
        ...

    @property
    def total_energies(self) -> NDArray[np.float64]:
        """Potential plus kinetic energy of each frame, Hartree."""
        ...

    @property
    def conserved(self) -> NDArray[np.float64]:
        """Total energy minus the kinetic energy the thermostat put in, Hartree.

        Equal to `total_energies` under NVE; constant up to integration error for
        every thermostat.
        """
        ...

    @property
    def temperatures(self) -> NDArray[np.float64]:
        """Instantaneous temperature of each frame, K (over `n_dof`)."""
        ...

    @property
    def positions_angstrom(self) -> NDArray[np.float64]:
        """Positions, shape `(n_frames, n_atoms, 3)`, Angstrom."""
        ...

    @property
    def velocities(self) -> NDArray[np.float64]:
        """Velocities, shape `(n_frames, n_atoms, 3)`, Angstrom/fs."""
        ...

    @property
    def n_dof(self) -> int:
        """Degrees of freedom of the temperatures: 3N - 3 with COM removal (NVE,
        Berendsen, N > 1), else 3N."""
        ...

    @property
    def n_force_evaluations(self) -> int:
        """Energy/gradient evaluations (`n_steps + 1`)."""
        ...

    @property
    def max_conserved_drift(self) -> float:
        """Largest `|conserved - conserved[0]|`, Hartree."""
        ...

    @property
    def label(self) -> str:
        """The force provider's label (`"rhf/sto-3g"`, `"mm"`, ...)."""
        ...

    @property
    def scf_iterations(self) -> list[int] | None:
        """SCF iterations per force evaluation (`run_aimd`); `None` for `run_ffmd`."""
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"md:<label>"`` and the grade is always ``"ungraded"``. The
        integrator, thermostat, time step and seed are approximations; the maximum
        conserved-quantity drift is a warning. For `run_aimd` the SCF at the final
        geometry is folded in as the reference."""
        ...

    def mol(self) -> Molecule | None:
        """The final geometry as a new Molecule (`run_aimd`); `None` for `run_ffmd`."""
        ...

class FrequencyResult:
    """Result of a harmonic vibrational frequency calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"frequencies:<kind>"``; the grade is that method.kind's row of
        validation.md, capped at the grade of the SCF at the input geometry (re-solved: the
        driver does not return its own), whose approximations and warnings are
        inherited. The Hessian construction (analytic, analytic-moving-grid, finite-difference with delta and gradient count) and its asymmetry are approximations; each imaginary frequency count is a warning."""
        ...

    @property
    def frequencies(self) -> list[float]:
        """Vibrational wavenumbers in cm^-1, ascending. Negative = imaginary."""
        ...

    @property
    def trans_rot_frequencies(self) -> list[float]:
        """Projected-out translation/rotation modes (cm^-1). Should be ~0."""
        ...

    @property
    def is_linear(self) -> bool:
        """Whether the molecule is linear."""
        ...

    @property
    def asymmetry(self) -> float:
        """Largest |H_ij - H_ji| in the raw Cartesian Hessian (Hartree/Bohr^2)."""
        ...

    @property
    def molecule(self) -> Molecule:
        """The geometry the frequencies were computed at."""
        ...

    @property
    def n_gradient_evaluations(self) -> int:
        """Number of gradient evaluations performed."""
        ...

    @property
    def hessian_source(self) -> str:
        """\"analytic\", \"analytic-moving-grid\" or \"finite-difference\": which construction produced the Hessian."""
        ...

    @property
    def cartesian_hessian(self) -> list[list[float]]:
        """Cartesian Hessian before mass-weighting (Hartree/Bohr^2), 3N x 3N, ordered [x0, y0, z0, x1, ...]."""
        ...

    @property
    def normal_modes(self) -> list[list[float]]:
        """Cartesian displacement vector of each mode (one row per entry of
        `frequencies`, 3N values ordered [x0, y0, z0, x1, ...]): the unit
        mass-weighted eigenvector (masses in electron masses) divided by
        sqrt(m), i.e. dR/dQ for the mass-weighted normal coordinate Q."""
        ...

    @property
    def energy(self) -> float:
        """Electronic energy at the undisplaced geometry (KS + dispersion with `dispersion=`)."""
        ...

    @property
    def e_dispersion(self) -> float | None:
        """Dispersion energy at the undisplaced geometry, included in `energy`; None without `dispersion=`."""
        ...

    def thermo(
        self,
        temperature: float = 298.15,
        pressure: float = 101325.0,
        symmetry_number: int | None = None,
    ) -> dict[str, Any]:
        """Ideal-gas rigid-rotor / harmonic-oscillator thermochemistry (PySCF
        ``hessian.thermo`` conventions) at ``temperature`` (K) and ``pressure``
        (Pa, default one atmosphere).

        ``symmetry_number`` is the rotational symmetry number. Omitted, it is
        counted from the geometry (:func:`rotational_symmetry_number`: 2 for
        water, 3 for NH3, 12 for CH4), with a ``RuntimeWarning`` when the
        geometry is close to a higher symmetry; a value is used as is. Imaginary
        modes are left out of the vibrational terms with a ``RuntimeWarning``.

        Keys: ``temperature_k``, ``pressure_pa``, ``symmetry_number``,
        ``symmetry_number_source`` ("detected" or "given"), ``rotor``
        ("atom", "linear", "nonlinear"), ``rotational_constants_ghz``, ``e0``
        (= ``energy``), ``zpe``, ``n_imaginary_excluded``, ``warnings``, and
        ``electronic``, ``translational``, ``rotational``, ``vibrational``,
        ``total``, each a dict of ``energy``, ``enthalpy``, ``entropy``,
        ``gibbs``, ``cv``, ``cp``. Energies in Hartree, entropies and heat
        capacities in Hartree/K, per molecule. ``total["gibbs"]`` includes
        ``e0``.
        """
        ...

    def ir_intensities(self) -> list[float]:
        """Harmonic IR intensity of each mode in km/mol, in the order of
        ``frequencies`` (imaginary modes included).

        The dipole derivative comes from the analytic gradient of SCFs solved in
        a uniform field of +-1e-3 a.u. (six SCF + gradient evaluations, run on
        the first call and cached; SCFs at ``scf_density_conv`` capped at
        1e-9). SCF references only: raises ``ValueError`` for
        ``method="pdep-rpa"`` and xTB results.
        """
        ...

class WeightedStats:
    """A weighted mean with its spread."""

    @property
    def mean(self) -> float:
        """Weighted mean."""
        ...

    @property
    def std_dev(self) -> float:
        """Weighted population standard deviation."""
        ...

    @property
    def min(self) -> float:
        """Smallest value across conformers (unweighted)."""
        ...

    @property
    def max(self) -> float:
        """Largest value across conformers (unweighted)."""
        ...

class EnsembleDiagnostics:
    """Population-structure readout for a Boltzmann-weighted ensemble."""

    @property
    def n_conformers(self) -> int: ...
    @property
    def n_within_kt(self) -> int:
        """Conformers within kT of the minimum."""
        ...

    @property
    def n_within_2kt(self) -> int:
        """Conformers within 2kT of the minimum."""
        ...

    @property
    def n_within_5kt(self) -> int:
        """Conformers within 5kT of the minimum."""
        ...

    @property
    def max_weight(self) -> float:
        """Largest single Boltzmann population."""
        ...

    @property
    def max_weight_index(self) -> int:
        """Index of the conformer carrying max_weight."""
        ...

    @property
    def effective_n_conformers(self) -> float:
        """Inverse participation ratio 1 / sum(w_i^2)."""
        ...

    @property
    def temperature_k(self) -> float: ...
    @property
    def verdict(self) -> str:
        """Plain-language verdict on whether the ensemble was needed."""
        ...

    def is_single_conformer_dominated(self, threshold: float = 0.95) -> bool:
        """True when one conformer carries at least threshold of the population."""
        ...

class BoltzmannWeights:
    """Boltzmann populations of an ensemble at one temperature."""

    @property
    def weights(self) -> list[float]:
        """Normalized populations in ensemble order. Sum to 1."""
        ...

    @property
    def relative_energies(self) -> list[float]:
        """Energies relative to the ensemble minimum, in Hartree (all >= 0)."""
        ...

    @property
    def temperature_k(self) -> float: ...
    @property
    def kt_hartree(self) -> float:
        """kT at that temperature, in Hartree."""
        ...

    @property
    def min_index(self) -> int:
        """Index of the lowest-energy conformer."""
        ...

    @property
    def partition_function(self) -> float:
        """Z = sum(exp(-(E_i - E_min)/kT)), always >= 1."""
        ...

    def diagnostics(self) -> EnsembleDiagnostics:
        """Population-structure diagnostics for this weighting."""
        ...

    def __len__(self) -> int: ...

class ConformerEnsemble:
    """A set of conformers of one chemical species."""

    @staticmethod
    def from_coordinates(
        coordinates: list[list[list[float]]],
        elements: Sequence[str] | Sequence[int],
        charge: int = 0,
        multiplicity: int = 1,
        energies: list[float] | None = None,
    ) -> ConformerEnsemble:
        """Build from coordinate arrays (Angstrom) and shared element list."""
        ...

    @staticmethod
    def from_multi_xyz(
        path: str,
        charge: int = 0,
        multiplicity: int = 1,
        energies: list[float] | None = None,
    ) -> ConformerEnsemble:
        """Build from a multi-frame XYZ file."""
        ...

    def __len__(self) -> int: ...
    def n_conformers(self) -> int:
        """Number of conformers (always >= 1)."""
        ...

    def n_atoms(self) -> int:
        """Number of atoms per conformer (shared by construction)."""
        ...

    def molecules(self) -> list[Molecule]:
        """Conformer geometries as Molecule objects."""
        ...

    def molecule(self, index: int) -> Molecule:
        """Geometry of conformer index as a Molecule."""
        ...

    def elements(self) -> list[str]:
        """Element symbols, shared by all conformers."""
        ...

    def atomic_numbers(self) -> list[int]:
        """Atomic numbers, shared by all conformers."""
        ...

    def is_ghost(self) -> list[bool]:
        """Per-atom ghost flags, shared by all conformers."""
        ...

    def coordinates(self) -> list[NDArray[np.float64]]:
        """All conformer geometries as natoms x 3 arrays in Angstrom."""
        ...

    def coordinates_bohr(self) -> list[NDArray[np.float64]]:
        """All conformer geometries as natoms x 3 arrays in Bohr."""
        ...

    def energies(self) -> list[float]:
        """Conformer energies in Hartree, in ensemble order."""
        ...

    def set_energy(self, index: int, energy: float) -> None:
        """Set the energy (Hartree) of one conformer."""
        ...

    def boltzmann_weights(
        self,
        energies: list[float] | None = None,
        temperature_k: float = ...,
    ) -> BoltzmannWeights:
        """Boltzmann weights at temperature_k Kelvin (default 298.15 K)."""
        ...

    def diagnostics(
        self,
        energies: list[float] | None = None,
        temperature_k: float = ...,
    ) -> EnsembleDiagnostics:
        """Population-structure diagnostics at temperature_k."""
        ...

class RiMp2Result:
    """Result of a run_rimp2 calculation."""

    @property
    def f12_correction(self) -> float | None:
        """The MP2-F12 correction (Hartree, negative: doubles plus CABS
        singles) included in ``total_energy`` when ``run_rimp2`` got
        ``f12_cabs``, else None."""
        ...

    @property
    def f12_doubles(self) -> float | None:
        """The F12 doubles part of ``f12_correction``, else None."""
        ...

    @property
    def f12_coupling(self) -> float | None:
        """The part of ``f12_doubles`` that couples the F12 pair functions to
        the conventional doubles (first order in the MP2 amplitudes), else None."""
        ...

    @property
    def f12_singles(self) -> float | None:
        """The CABS singles part of ``f12_correction``, else None."""
        ...

    @property
    def f12_gamma(self) -> float | None:
        """The Slater exponent (Bohr^-1) of the F12 correction, else None."""
        ...

    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient of total_energy (natoms, 3; Hartree/Bohr;
        the Molecule's atom order) if run_rimp2 had with_gradient=True, else
        None."""
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"rimp2"``; ``"att-rimp2"`` for ``run_terfc_rimp2``), its grade capped by the reference SCF's,
        the method's settings in ``approximations`` and the reference's as
        ``"scf <name>"``, and ``warnings`` (for exact ``"rimp2"``, one per
        element, basis or auxiliary basis outside the RI-MP2 energy anchor)."""
        ...

    @property
    def precision(self) -> dict[str, Any]:
        """Precision provenance: ``{"precision": "f64" | "mixed",
        "counter_scope": "process", "kernels": [...]}``, one kernel entry per
        mixed-precision kernel allowed or run (``kernel``, ``requested``,
        ``mode``, ``device`` (``None`` unless ``calls_mixed > 0``),
        ``calls_mixed``, ``calls_f64_fallback``, ``ladder``, ``error_bound``).
        ``counter_scope`` is ``"process"``: the counts are process-wide, so a
        calculation running concurrently in this process is counted too
        (sequential runs are exact). An all-f64 run is
        ``{"precision": "f64", "counter_scope": "process", "kernels": []}``."""
        ...

    @property
    def scf_precision(self) -> dict[str, Any]:
        """Precision provenance of the reference SCF (see ``precision``)."""
        ...

    @property
    def total_energy(self) -> float:
        """Reference SCF + MP2 correlation energy, Hartree."""
        ...

    @property
    def rhf_energy(self) -> float:
        """Converged reference SCF energy, Hartree: RHF for a closed-shell
        molecule, UHF for an open-shell one (see `reference`)."""
        ...

    @property
    def mp2_corr(self) -> float:
        """MP2 correlation energy (always negative; the doubles), Hartree."""
        ...

    @property
    def e_singles(self) -> float | None:
        """Singles energy of a ROHF reference, sum |f_ia|^2/(e_i - e_a) over
        both spins (Hartree; part of total_energy, not of mp2_corr). None for
        an RHF or UHF reference."""
        ...

    @property
    def reference(self) -> str:
        """The SCF reference: "RHF" (closed-shell RI-MP2), "UHF"
        (unrestricted RI-MP2, for multiplicity > 1) or "ROHF"
        (run_rimp2(reference="rohf"))."""
        ...

    @property
    def local(self) -> dict[str, object] | None:
        """The local model: None for the exact RI-MP2, else a dict with
        scheme, eps, switch_ratio, fock_screen, lambda_boys, keep_fraction,
        pair_fraction, integral_direct,
        e_corr_canonical_ri (None unless compute_reference=True) and the
        solver counters."""
        ...

    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class OoRiMp2Result:
    """Result of an orbital-optimized RI-MP2 calculation."""

    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient of total_energy (natoms, 3; Hartree/Bohr;
        the Molecule's atom order) if run_oo_rimp2 had with_gradient=True,
        else None."""
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"oo-rimp2"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def hf_energy(self) -> float: ...
    @property
    def mp2_corr(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def grad_norm(self) -> float: ...
    @property
    def reference(self) -> str:
        """The reference the optimisation started from: "RHF", or "UHF" for an
        open-shell molecule."""
        ...

    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class Opmp3Result:
    """Result of an OP-MP3 calculation (``run_opmp3``)."""

    @property
    def e_scf(self) -> float:
        """The reference SCF energy as converged (the KS energy for DFT)."""
        ...
    @property
    def e_hf(self) -> float:
        """HF energy of the reference density."""
        ...
    @property
    def e_nbs(self) -> float:
        """Non-Brillouin singles energy."""
        ...
    @property
    def x_ss(self) -> float:
        """SSD-OPMP3 same-spin damping used."""
        ...
    @property
    def correlation(self) -> dict[str, float]:
        """Correlation energy of every model, keyed ``mp2``, ``mp3``,
        ``p-mp3``, ``op-mp3``, ``sop-mp3``, ``ssd-opmp3`` (Hartree, without
        ``e_hf`` or ``e_nbs``)."""
        ...
    def total(self, model: str) -> float:
        """``e_hf + e_nbs + correlation[model]``."""
        ...
    def w(self, order: int) -> dict[str, NDArray[np.float64]]:
        """W matrices of ``order`` 2 or 3, keyed ``alpha_ss``, ``alpha_os``,
        ``beta_ss``, ``beta_os`` (active occupied of that spin)."""
        ...
    @property
    def max_ov(self) -> tuple[float, float]:
        """``max |F_ia|`` per spin in the semicanonical basis."""
        ...
    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"opmp3"``), its grade capped by the reference
        SCF's, the method's settings in ``approximations`` and the
        reference's as ``"scf <name>"``, and ``warnings``."""
        ...
    @property
    def local(self) -> dict[str, Any] | None:
        """``None`` for the exact method. For ``local="amplitude-threshold"``:
        ``scheme``, ``eps``, ``switch_ratio``, ``fock_screen`` (kappa, or
        None), ``lambda_boys``, ``keep_fraction``, ``integral_direct`` (False),
        ``n_pairs``, ``cg_iterations``, ``cg_relres``, the
        third-order energy of both routes (``e3`` = c2.K, ``e3_2n1`` =
        c1.R(c1), equal on one pattern) and, with ``compute_reference=True``,
        ``canonical`` (canonical correlation energies keyed like
        ``correlation``)."""
        ...

class Mp3Result:
    """Result of an MP3 calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"mp3"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def e_hf(self) -> float: ...
    @property
    def e_mp2(self) -> float: ...
    @property
    def e_mp3(self) -> float: ...
    @property
    def e_corr(self) -> float: ...
    @property
    def e_total(self) -> float: ...

class OmegaRiResult:
    """Result of :func:`run_omega_ri`."""

    @property
    def total_energy(self) -> float: ...
    @property
    def rhf_energy(self) -> float: ...
    @property
    def e_corr(self) -> float:
        """Correlation energy of ``method`` (SOS-scaled for ``"cdd-sos-mp2"``)."""
        ...
    @property
    def e_os(self) -> float | None:
        """Unscaled opposite-spin MP2 component (``None`` for ``"rpa"``)."""
        ...
    @property
    def e_ss(self) -> float | None:
        """Same-spin MP2 component (``None`` for ``"rpa"`` and ``"cdd-sos-mp2"``)."""
        ...
    @property
    def method(self) -> str: ...
    @property
    def fit(self) -> str:
        """The fit, e.g. ``"erfc(omega=0.1 Bohr^-1)"``."""
        ...
    @property
    def mean_rank_occ(self) -> float | None:
        """Mean occupied pseudo-MO rank over the Laplace points (CDD methods)."""
        ...
    @property
    def mean_rank_vir(self) -> float | None: ...
    @property
    def pair_fraction(self) -> float | None:
        """Occupied pairs kept by the exchange screen (``"cdd-mp2"`` only)."""
        ...
    @property
    def virtual_fraction(self) -> float | None: ...

class LaplaceMp2Result:
    """Result of a Laplace RI-MP2 calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"laplace-mp2"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def mp2_corr(self) -> float: ...
    @property
    def e_os(self) -> float: ...
    @property
    def e_ss(self) -> float: ...
    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class SosMp2Result:
    """Result of a Laplace SOS-MP2 calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"laplace-sos-mp2"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def reference(self) -> str:
        """ "RHF" for a singlet, "UHF" for multiplicity > 1 (then
        ``rhf_energy`` is the UHF energy and ``e_os`` = E_ab)."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def sos_corr(self) -> float:
        """The SCALED correlation energy, c_os * e_os."""
        ...

    @property
    def e_os(self) -> float:
        """The UNSCALED opposite-spin correlation energy."""
        ...

    @property
    def c_os(self) -> float:
        """The c_os actually applied."""
        ...

    @property
    def n_quad(self) -> int:
        """Quadrature points actually used."""
        ...

    @property
    def formulation(self) -> str:
        """'mo' or 'ao', echoed for provenance."""
        ...

    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class AttenuatedMp2Result:
    """Result of an attenuated RI-MP2 calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"att-rimp2"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def reference(self) -> str:
        """ "RHF" for a singlet, "UHF" for multiplicity > 1 (then
        ``rhf_energy`` is the UHF energy, ``e_os`` = E_ab, ``e_ss`` = E_aa + E_bb)."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def mp2_corr(self) -> float: ...
    @property
    def e_os(self) -> float: ...
    @property
    def e_ss(self) -> float: ...
    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class ScsMp2Result:
    """Result of a spin-component-scaled MP2 calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"scs-mp2"`` (``"scs-mp2-2terfc"`` for ``run_scs_mp2_2terfc``)), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def reference(self) -> str:
        """ "RHF" for a singlet, "UHF" for multiplicity > 1 (then
        ``rhf_energy`` is the UHF energy, ``e_os`` = E_ab, ``e_ss`` = E_aa + E_bb)."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def scs_corr(self) -> float: ...
    @property
    def e_os(self) -> float: ...
    @property
    def e_ss(self) -> float: ...
    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class Mp2VResult:
    """Result of an MP2-V (attenuated MP2 + VV10) calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"mp2-v"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def total_energy(self) -> float:
        """E_HF + E_c^attMP2 + E_nl^VV10."""
        ...

    @property
    def reference(self) -> str:
        """The SCF reference: "RHF", or "UHF" for an open-shell molecule
        (``rhf_energy`` is then the UHF energy, ``e_os`` = E_ab, ``e_ss`` = E_aa + E_bb)."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def att_mp2_corr(self) -> float:
        """Attenuated MP2 correlation energy."""
        ...

    @property
    def vv10_e_nl(self) -> float:
        """VV10 nonlocal correlation energy."""
        ...

    @property
    def e_os(self) -> float: ...
    @property
    def e_ss(self) -> float: ...
    @property
    def n_nlc_points(self) -> int:
        """Grid points in the VV10 nonlocal integration."""
        ...

    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class RangeTerms:
    """What one operator (Coulomb, long range or short range) contributes to an
    RS-MP2-RPA point: ``e_mp2`` with its opposite-/same-spin parts ``e_os`` and
    ``e_ss`` (open shell: ``e_os = E_ab``, ``e_ss = E_aa + E_bb``,
    ``e_ss_split = (E_aa, E_bb)``), the second-order ring term ``dmp2`` and the
    dRPA energy ``ring`` (None unless computed; ``rings="all"`` computes it for
    all three operators). A term the run did not compute is NaN: the local response
    of ``lr_propagator`` leaves the MP2 terms of the long range so."""

    @property
    def e_mp2(self) -> float: ...
    @property
    def e_os(self) -> float: ...
    @property
    def e_ss(self) -> float: ...
    @property
    def e_ss_split(self) -> tuple[float, float] | None: ...
    @property
    def dmp2(self) -> float: ...
    @property
    def ring(self) -> float | None: ...

class RsMp2RpaResult:
    """Result of an RS-MP2-RPA (SR-MP2 + LR-dRPA) calculation."""

    @property
    def full(self) -> RangeTerms:
        """Coulomb operator's MP2, spin parts, dMP2 and (if computed) dRPA."""
        ...

    @property
    def lr(self) -> RangeTerms:
        """The same for the long-range operator (erf, or terf)."""
        ...

    @property
    def sr(self) -> RangeTerms:
        """The same for the short-range operator (erfc, or terfc)."""
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"rs-mp2-rpa"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def local(self) -> dict[str, Any] | None:
        """None for the exact run. With ``local_matched_eps``: ``subtraction``
        ("matched"), ``eps``, ``switch_ratio``, ``lambda_boys``, ``pairs``,
        ``pairs_total``, ``mean_domain`` (virtuals per kept pair), ``n_vir``, ``kept_fraction``
        and ``iterations``. The MP2 energies of the two ranges and every spin
        part are then NaN: that run does not compute them."""
        ...

    @property
    def long_range_ri(self) -> dict[str, Any] | None:
        """None in the full fitting set. With ``lr_aux_threshold``:
        ``lr_aux_threshold``, ``functions`` (kept for the long-range numbers)
        and ``functions_full``."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def reference(self) -> str:
        """ "RHF" for a singlet, "UHF" for multiplicity > 1 (then
        ``rhf_energy`` is the UHF energy and ``e_dmp2_lr`` = E_ab + (D_aa + D_bb)/2)."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def e_corr(self) -> float: ...
    @property
    def e_singles(self) -> float | None:
        """Second-order singles energy of a ROHF reference (included in
        ``total_energy``, not in ``e_corr``); None for every other reference."""
        ...

    @property
    def e_corr_split(self) -> float | None:
        """SR-MP2 + LR-dRPA, E_MP2[erfc] + E_dRPA[erf]: a diagnostic that misses the
        cross terms of the two ranges ("lr-rings" only; None for "mixed-rings")."""
        ...

    @property
    def e_corr_naive(self) -> float | None:
        """The earlier name of ``e_corr_split``."""
        ...

    @property
    def formulation(self) -> str:
        """The formulation of ``e_corr``: "lr-rings" or "mixed-rings"."""
        ...

    @property
    def e_mp2_full(self) -> float: ...
    @property
    def e_sr_mp2(self) -> float: ...
    @property
    def e_lr_mp2(self) -> float:
        """NaN where the run does not make it (the local response, ``lr_propagator``, has the
        second-order terms of the ring only)."""
        ...
    @property
    def e_dmp2_lr(self) -> float: ...
    @property
    def e_drpa_lr(self) -> float | None:
        """E_dRPA[erf] ("lr-rings" only; None for "mixed-rings")."""
        ...

    @property
    def e_delta_drpa_full(self) -> float | None:
        """Delta-dRPA[Coulomb] ("mixed-rings" only)."""
        ...

    @property
    def e_delta_drpa_sr(self) -> float | None:
        """Delta-dRPA[erfc] ("mixed-rings" only)."""
        ...

    @property
    def scf_jk(self) -> str:
        """How the reference SCF built J/K: "exact", "rijk" or "rijcosx"."""
        ...

    @property
    def jk_auxbasis(self) -> str | None:
        """The SCF's JK-fitting basis (None for "exact")."""
        ...

    @property
    def jk_label(self) -> str:
        """The printout's SCF J/K echo (names a non-default exchange builder
        on the exact path)."""
        ...

class DftResult:
    """Result of a KS-DFT calculation."""

    @property
    def n_retained(self) -> int:
        """Molecular orbitals the SCF kept. Below the number of basis functions
        when the basis is nearly linearly dependent; the MO columns after these
        are zero and carry the placeholder energy 1e6."""
        ...

    @property
    def n_dropped(self) -> int:
        """Basis functions the SCF dropped as linearly dependent (0 for a
        well-conditioned basis). When it is not 0 the certificate's ``lindep``
        entry gives the cutoff and the smallest overlap eigenvalue kept."""
        ...

    @property
    def ri_j_precision(self) -> str | None:
        """Storage precision of the RI-J tensor the SCF actually used:
        ``"f64"`` (the default) or ``"f32"`` (when named; f64 accumulation).
        ``None`` when J was not density-fitted."""
        ...
    @property
    def ri_k_precision(self) -> str | None:
        """RI-K dressed-tensor storage the SCF used ("f64"/"f32"), None without RI-K."""
        ...
    @property
    def precision(self) -> dict[str, Any]:
        """Precision provenance: ``{"precision": "f64" | "mixed",
        "counter_scope": "process", "kernels": [...]}``, one kernel entry per
        mixed-precision kernel allowed or run (``kernel``, ``requested``,
        ``mode``, ``device`` (``None`` unless ``calls_mixed > 0``),
        ``calls_mixed``, ``calls_f64_fallback``, ``ladder``, ``error_bound``).
        ``counter_scope`` is ``"process"``: the counts are process-wide, so a
        calculation running concurrently in this process is counted too
        (sequential runs are exact). An all-f64 run is
        ``{"precision": "f64", "counter_scope": "process", "kernels": []}``."""
        ...
    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate: ``capability`` (``"rhf"``, ``"ksdft"``,
        ``"uhf"`` or ``"rohf"``), ``build`` (``{"version", "commit",
        "dirty"}``), ``grade`` (``"proven"``, ``"proven_narrow"``,
        ``"smoke"``, ``"spike"``, ``"stub"`` or ``"ungraded"``; an
        unconverged SCF is ``"ungraded"``), ``grade_source``,
        ``measured_error``, ``approximations`` (``[{"name", "detail"}]``),
        ``precision`` and ``warnings`` (``list[str]``, with one entry per
        element, basis or functional of the run outside the solver's energy
        anchor; such a warning does not change the grade)."""
        ...

    @property
    def one_step_energy_drop(self) -> float | None:
        """First-order energy change of one plain Roothaan step from the converged
        density (see ``RhfResult.one_step_energy_drop``); ``None`` when the exit is
        not an aufbau convergence."""
        ...

    @property
    def stationarity_tol(self) -> float | None:
        """The tolerance ``one_step_energy_drop`` is judged against (see
        ``RhfResult.stationarity_tol``)."""
        ...

    @property
    def energy(self) -> float:
        """Alias of `total_energy` (the same value)."""
        ...

    @property
    def total_energy(self) -> float:
        """SCF energy plus the dispersion correction, if one was requested.

        Equals `e_scf` exactly when `dispersion=None`.
        """
        ...

    @property
    def e_scf(self) -> float:
        """The Kohn-Sham SCF energy alone, with no dispersion correction."""
        ...

    @property
    def e_dispersion(self) -> float | None:
        """Dispersion correction (D3(BJ) or MBD@rsSCS) in Hartree, or None if
        not requested.

        `None` means UNEVALUATED, not zero: a DFT energy with no dispersion and
        one whose dispersion is small are different claims.
        """
        ...

    @property
    def dispersion_model(self) -> str | None:
        """`"D3(BJ)"`, `"MBD@rsSCS"`, or None when dispersion was not requested."""
        ...

    @property
    def volume_ratios(self) -> list[float] | None:
        """MBD@rsSCS only: per-atom Hirshfeld volume ratios v_A / v_A^free of
        the converged density (the input `mbd_rsscs_energy` takes). None for
        D3(BJ) or no dispersion."""
        ...

    @property
    def free_atom_functional(self) -> str | None:
        """MBD@rsSCS only: functional of the free atoms behind `volume_ratios`:
        the run's own if semi-local, its semi-local parent for PBE0, HSE06 and
        B3LYP, LDA for other hybrids. None otherwise."""
        ...

    @property
    def df_guess(self) -> dict[str, float | int | str | bool | None] | None:
        """The DF-guess pre-stage (``df_guess=``), as ``RhfResult.df_guess``;
        ``iterations`` counts the exact stage only."""
        ...

    @property
    def converged(self) -> bool: ...
    @property
    def fock_hooked(self) -> bool:
        """Whether the SCF ran with a fock_hook."""
        ...

    @property
    def e_xc(self) -> float:
        """E_xc[D] of the converged density on the SCF's own XC grid: the
        energy whose density derivative is `vxc()` (semilocal + VV10, no
        exact exchange). Computed on first access, shared with `vxc()`."""
        ...

    def vxc(self) -> NDArray[np.float64]:
        """Exchange-correlation potential V_xc[D] (n_bf x n_bf, symmetric) of
        the converged density `density()`, on the SCF's own XC grid.

        Semilocal part (incl. the meta-GGA tau term) plus the VV10 nonlocal
        V_nl when the functional has it. Exact exchange is NOT included: for a
        hybrid this is only the DFT part, and for a range-separated hybrid
        (e.g. wB97X-V) the semilocal exchange in it is the short-range-
        attenuated one, as libxc defines that functional. Evaluated
        once on first call (one grid build + XC pass) and cached.
        """
        ...

    def density(self) -> NDArray[np.float64]:
        """AO-basis density matrix (n_bf x n_bf)."""
        ...

    def orbital_energies(self) -> NDArray[np.float64]:
        """Kohn-Sham orbital energies (Hartree), ascending; one per MO column."""
        ...

    def mo_coefficients(self) -> NDArray[np.float64]:
        """Kohn-Sham MO coefficients (n_bf x n_mo), column k = MO k, ascending energy."""
        ...

    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient (natoms x 3) if with_gradient=True, else None."""
        ...

    @property
    def cosx_final_pass(self) -> dict[str, float | int | str] | None:
        """The COSX final-grid pass: ``{"e_scf_grid", "e_final",
        "npts_scf_grid", "npts_final_grid", "gradient_differentiates"}``, or
        None when no pass ran. ``energy`` is ``e_final`` when it ran."""
        ...

    @property
    def rsh_lr(self) -> dict[str, str | bool | int | None] | None:
        """The exchange route under ``rsh_lr_exchange="cosx"`` / ``"link"``,
        ``rsh_lr_anchor`` or ``rsh_sr_ace``: ``{"exchange", "anchored",
        "exact_builds", "cheap_builds", "anchors", "failed_verifications",
        "sr_ace", "sr_exact_builds", "sr_frozen_builds"}`` (the first six are
        the long range; ``sr_ace`` is the refresh interval or None, and the
        last two count the exact erfc LinK and frozen ACE short-range
        builds), or None on the default route."""
        ...

    @property
    def guess_basis(self) -> dict[str, float | int | str | bool | None] | None:
        """The secondary-basis guess (``guess_basis=``): ``{"basis",
        "projection", "iterations", "energy", "nbasis_guess",
        "nbasis_target", "converged", "unconverged_reason",
        "used_as_guess"}`` describing the secondary SCF, or None when no
        secondary-basis guess ran. When ``converged`` is False the target
        started from its default guess (``used_as_guess`` False) and
        ``unconverged_reason`` says why the secondary stopped."""
        ...

class CcResult:
    """Result of a coupled-cluster calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"ccd"``, ``"ccsd"`` or ``"ccsd(t)"``), its grade capped by the reference SCF's,
        the method's settings in ``approximations`` and the reference's as
        ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def correlation_energy(self) -> float: ...
    @property
    def t_correction(self) -> float | None: ...
    @property
    def local(self) -> dict[str, Any] | None:
        """``run_ccd(local=...)`` only: ``scheme``, ``eps``, the maps,
        ``keep_fraction``, ``iterations``, ``e_corr_exact`` and ``pp_factors``
        (where the direct route kept its ladder factors, "memory" or "disk";
        None in core)."""
        ...
    @property
    def ladder_route(self) -> str | None:
        """Closed-shell CCSD ladder route taken: "dense" or "ri" (None for CCD)."""
        ...
    @property
    def ladder_block(self) -> int | None:
        """RI ladder block width (None unless ladder_route == "ri")."""
        ...
    @property
    def reference(self) -> str:
        """The reference the CC ran on: "rhf", or "uhf" for an open-shell molecule."""
        ...
    @property
    def fno(self) -> dict[str, float] | None:
        """What an FNO truncation did (``fno_threshold=`` / ``fno_retained=``):
        ``nv_full``, ``nv_kept``, ``retained_fraction``, ``e_mp2_full``,
        ``e_mp2_kept``, ``delta_mp2`` (already in ``correlation_energy``) and
        ``max_dropped_occupation``. None without a truncation."""
        ...
    @property
    def spin_components(self) -> dict[str, float] | None:
        """UHF reference only (None on RHF): ``e_aa``, ``e_ab``, ``e_bb`` (CCSD)
        and, from ``run_ccsd_t``, ``t_aaa``, ``t_aab``, ``t_abb``, ``t_bbb``
        (the (T) classes by occupied spins), in Hartree."""
        ...

class Cc2Result:
    """Result of a CC2 ground-state calculation (``run_cc2``)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``),
        ``capability`` ``"cc2"``."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def correlation_energy(self) -> float:
        """CC2 correlation energy (Hartree)."""
        ...
    @property
    def mp2_correlation_energy(self) -> float:
        """RI-MP2 correlation energy of the same integrals (Hartree)."""
        ...
    @property
    def total_energy(self) -> float:
        """``rhf_energy + correlation_energy`` (Hartree)."""
        ...
    @property
    def iterations(self) -> int:
        """Iterations the singles took."""
        ...
    @property
    def t1(self) -> NDArray[np.float64]:
        """Singles amplitudes ``t1[i, a]`` (active occupied x virtual)."""
        ...

class Adc2Result:
    """Result of a strict ADC(2) singlet calculation (``run_adc2``)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``),
        ``capability`` ``"adc2"``."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def mp2_correlation_energy(self) -> float:
        """RI-MP2 correlation energy of the MP1 amplitudes ADC(2) is built on."""
        ...
    @property
    def products(self) -> int:
        """Folded singles products ``M_eff(omega) x`` evaluated in total."""
        ...
    @property
    def excitation_energies(self) -> NDArray[np.float64]:
        """Singlet excitation energies (Hartree), ascending."""
        ...
    @property
    def nonpositive_roots(self) -> NDArray[np.float64]:
        """Eigenvalues (Hartree) at or below zero, ascending, of the folded
        matrix at the lowest root's energy, left out of
        ``excitation_energies``: a negative one means the reference is not the
        lowest SCF solution. Unconverged upper bounds."""
        ...
    @property
    def residuals(self) -> NDArray[np.float64]: ...
    @property
    def singles_weight(self) -> NDArray[np.float64]:
        """Singles weight per root in the spin-orbital norm, ``1/(1 - theta')``."""
        ...
    @property
    def newton_iterations(self) -> list[int]: ...
    def x1(self, k: int) -> NDArray[np.float64]:
        """Singles part ``x[i, a]`` of root ``k`` (active occupied x virtual),
        scaled so that ``2|x|^2`` is the root's singles weight."""
        ...

class Adc3Result:
    """Result of a strict ADC(3) singlet calculation (``run_adc3``)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``),
        ``capability`` ``"adc3"``."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def mp2_correlation_energy(self) -> float:
        """RI-MP2 correlation energy of the first-order amplitudes."""
        ...
    @property
    def products(self) -> int:
        """Products of the whole singles+doubles matrix with a trial vector."""
        ...
    @property
    def iterations(self) -> int:
        """Davidson iterations."""
        ...
    @property
    def excitation_energies(self) -> NDArray[np.float64]:
        """Singlet excitation energies (Hartree), ascending."""
        ...
    @property
    def residuals(self) -> NDArray[np.float64]: ...
    @property
    def singles_weight(self) -> NDArray[np.float64]:
        """Singles weight per root, ``|x|^2`` of the eigenvector normalized to
        ``|x|^2 + <y, (1 - P_ab / 2) y> = 1`` (PySCF's convention)."""
        ...
    def x1(self, k: int) -> NDArray[np.float64]:
        """Singles part ``x[i, a]`` of root ``k`` (active occupied x virtual),
        ``|x|^2`` being the root's singles weight."""
        ...

class EomCcsdResult:
    """Result of an EE-EOM-CCSD singlet calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``),
        ``capability`` ``"eom-ccsd"``."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def ccsd_correlation_energy(self) -> float: ...
    @property
    def iterations(self) -> int: ...
    @property
    def products(self) -> int: ...
    @property
    def ladder_route(self) -> str:
        """Particle-particle ladder route of the EOM products: "dense" or "ri"."""
        ...
    @property
    def excitation_energies(self) -> NDArray[np.float64]:
        """Singlet excitation energies (Hartree), ascending."""
        ...
    @property
    def residuals(self) -> NDArray[np.float64]: ...
    @property
    def singles_weight(self) -> NDArray[np.float64]:
        """``2|r1|^2 / |R|^2`` per root in the spin-orbital norm."""
        ...
    @property
    def oscillator_strengths(self) -> NDArray[np.float64] | None:
        """Length-gauge ``(2/3) w <0|r|n> . <n|r|0>`` per root; None unless
        ``properties=True``."""
        ...
    @property
    def transition_dipoles(self) -> list[list[float]] | None:
        """``<0|r|n>`` per root (a.u., origin at 0): the Lambda ground state bra
        and the excited ket."""
        ...
    @property
    def transition_dipoles_left(self) -> list[list[float]] | None:
        """``<n|r|0>`` per root (a.u.): the left excited bra and the ground ket."""
        ...
    @property
    def ground_state_dipole(self) -> list[float] | None:
        """Unrelaxed CCSD ground-state dipole (a.u., nuclear plus electronic)."""
        ...
    def l1(self, k: int) -> NDArray[np.float64]:
        """Singles part of root ``k``'s left eigenvector, normalised to
        ``sum(l1*r1) + sum(l2*r2) = 1``. Needs ``properties=True``."""
        ...
    def l2(self, k: int) -> NDArray[np.float64]:
        """Doubles part of root ``k``'s left eigenvector."""
        ...
    def r1(self, k: int) -> NDArray[np.float64]:
        """Singles part ``r1[i, a]`` of root ``k`` (active occupied x virtual)."""
        ...
    def r2(self, k: int) -> NDArray[np.float64]:
        """Doubles part ``r2[i, j, a, b]`` (alpha-beta amplitude) of root ``k``."""
        ...

class RpaResult:
    """Full-rank direct RPA on a Hartree-Fock reference (run_rpa, run_u_rpa)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``), capability
        ``"drpa"``. A Laplace route is listed in ``approximations``."""
        ...

    @property
    def rhf_energy(self) -> float:
        """Energy of the reference: RHF, or the UHF / ROHF one of run_u_rpa."""
        ...

    @property
    def e_rpa(self) -> float:
        """RPA correlation energy, without ``e_singles``."""
        ...

    @property
    def e_singles(self) -> float | None:
        """Second-order singles energy of a ROHF reference, included in
        ``total_energy``; None for RHF and UHF."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def route(self) -> str:
        """``"log-det"``, ``"laplace:N"``, ``"imaginary-time"`` or ``"plasmon"``."""
        ...

    @property
    def quad_freqs(self) -> NDArray[np.float64]:
        """Imaginary frequencies of the integral (Hartree); empty for "plasmon"."""
        ...

    @property
    def quad_weights(self) -> NDArray[np.float64]:
        """Weights of ``quad_freqs``."""
        ...

    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient of ``total_energy`` (natoms, 3;
        Hartree/Bohr); None unless run with ``with_gradient=True``."""
        ...

class PdepRpaResult:
    """Result of a PDEP-RPA calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"pdep-rpa"``), its grade capped by the reference SCF's,
        the method's settings in ``approximations`` and the reference's as
        ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def rhf_energy(self) -> float: ...
    @property
    def e_rpa(self) -> float: ...
    @property
    def e_singles(self) -> float | None:
        """Second-order singles energy of a ROHF reference (included in
        ``total_energy``, not in ``e_rpa``); None for every other reference."""
        ...

    @property
    def total_energy(self) -> float: ...
    @property
    def n_eigenpotentials(self) -> int: ...
    @property
    def e_rpa_dft_diag(self) -> float | None: ...
    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient of total_energy (natoms, 3; Hartree/Bohr;
        the Molecule's atom order) if run_pdep_rpa had with_gradient=True, else
        None."""
        ...

    @property
    def eigensolver_converged(self) -> bool:
        """Whether the static-dielectric eigensolve gave eigenpairs (always, for the
        one dense diagonalization these runs do)."""
        ...

    @property
    def eigenvalues_static(self) -> NDArray[np.float64]:
        """Static dielectric eigenvalues, sorted descending."""
        ...

    @property
    def eigenpotentials(self) -> NDArray[np.float64]:
        """PDEP eigenpotential coefficients (naux, M): column alpha is the charge
        density sum_P c_P chi_P(r) whose Coulomb potential is the eigenpotential
        (see response_modes)."""
        ...

    @property
    def dressed_eigenvectors(self) -> NDArray[np.float64]:
        """Static eigenvectors in the V^{-1/2}-dressed RI basis, shape
        (naux, M), before the back-transformation that gives
        ``eigenpotentials``. Empty (0 columns) on the "aux-basis-log-det"
        route, which runs no eigensolve."""
        ...

    @property
    def inv_dielectric_freq(self) -> list[NDArray[np.float64]] | None:
        """Per-frequency dynamic inverse-dielectric matrices eps^-1 - 1 in the
        fixed PDEP eigenvector basis (length N_quad, each (M, M)). A run
        short of memory keeps them on scratch disk; this property reads all of
        them into memory. None unless ``run_pdep_rpa(with_inv_dielectric_freq=True)``."""
        ...

    @property
    def route(self) -> Literal["static-eigenbasis", "aux-basis-log-det"]:
        """Which construction produced e_rpa: "static-eigenbasis" (PDEP
        eigensolve of eps(0), frequency loop in the kept modes) or
        "aux-basis-log-det" (ln det(1 + Pi) - tr Pi per frequency in the
        auxiliary basis, no eigensolve, every mode kept)."""
        ...

    @property
    def quad_freqs(self) -> NDArray[np.float64]:
        """Imaginary-frequency quadrature points."""
        ...

    @property
    def quad_weights(self) -> NDArray[np.float64]:
        """Imaginary-frequency quadrature weights."""
        ...

    @property
    def eigenvalues_freq(self) -> NDArray[np.float64]:
        """Eigenvalue tensor at imaginary frequencies (N_quad, M)."""
        ...

    # -- property bundle: run_pdep_rpa(properties=True) or export_npz=. Names are
    # the NPZ keys. None = not requested, or failed (see property_gaps).
    @property
    def property_gaps(self) -> list[str]:
        """Requested properties that failed to compute ([] if none, or if the
        bundle was not requested)."""
        ...

    @property
    def property_warnings(self) -> list[str]:
        """Warnings of the property computation (TS C6 skipped, a property failed,
        ...); each is also raised as a RuntimeWarning."""
        ...

    @property
    def written_files(self) -> list[str]:
        """Files written by ``export_npz=`` and ``export_eigpot_prefix=``."""
        ...

    @property
    def density_matrix(self) -> NDArray[np.float64] | None:
        """Reference AO density (nao, nao) (bundle only; None with compute_density_matrix=False)."""
        ...

    @property
    def mo_coeffs(self) -> NDArray[np.float64] | None:
        """Reference MO coefficients (nao, nmo) (bundle only)."""
        ...

    @property
    def orbital_energies(self) -> NDArray[np.float64] | None:
        """Reference orbital energies (nmo,), Hartree (bundle only)."""
        ...

    @property
    def esp_atoms(self) -> NDArray[np.float64] | None:
        """ESP at the nuclei (N,), a.u., the nucleus's own term excluded."""
        ...

    @property
    def esp_surface(self) -> NDArray[np.float64] | None:
        """ESP on the vdW surface shell (npts,) (compute_esp_surface=True)."""
        ...

    @property
    def esp_points(self) -> NDArray[np.float64] | None:
        """Points of esp_surface (npts, 3), Bohr."""
        ...

    @property
    def electric_field(self) -> NDArray[np.float64] | None:
        """Electric field at the nuclei (N, 3), a.u."""
        ...

    @property
    def alpha_tensor(self) -> NDArray[np.float64] | None:
        """Molecular static PDEP-RPA polarizability (3, 3), a.u."""
        ...

    @property
    def alpha_atomic(self) -> NDArray[np.float64] | None:
        """Per-atom intrinsic Becke polarizability (N, 3, 3), a.u.; charge transfer
        excluded, so alpha_atomic.sum(0) != alpha_tensor (the remainder is alpha_ct)."""
        ...

    @property
    def alpha_ct(self) -> NDArray[np.float64] | None:
        """Charge-transfer remainder alpha_tensor - alpha_atomic.sum(0), (3, 3)."""
        ...

    @property
    def dipole(self) -> NDArray[np.float64] | None:
        """Molecular dipole (3,), a.u."""
        ...

    @property
    def lowdin_charges(self) -> NDArray[np.float64] | None: ...
    @property
    def hirshfeld_charges(self) -> NDArray[np.float64] | None:
        """Hirshfeld charges from same-basis free-atom SCF proatoms."""
        ...

    @property
    def hirshfeld_fallback_atoms(self) -> list[int] | None:
        """Atoms (ascending indices) whose Hirshfeld proatom was the crude
        single-Slater model because their free-atom SCF failed; `[]` when none
        did, None when the Hirshfeld charges were not computed. A non-empty
        list is also a RuntimeWarning (see property_warnings)."""
        ...

    @property
    def mulliken_charges(self) -> NDArray[np.float64] | None: ...
    @property
    def chelpg_charges(self) -> NDArray[np.float64] | None: ...
    @property
    def resp_charges(self) -> NDArray[np.float64] | None: ...
    @property
    def orbital_centers(self) -> NDArray[np.float64] | None:
        """Orbital centroids (nmo, 3), Bohr."""
        ...

    @property
    def orbital_spreads(self) -> NDArray[np.float64] | None:
        """Orbital spreads (nmo,), Bohr."""
        ...

    @property
    def density_second_moment(self) -> NDArray[np.float64] | None:
        """Electronic-density second moment about the origin (3, 3)."""
        ...

    @property
    def c6_freqs(self) -> NDArray[np.float64] | None:
        """Imaginary-frequency nodes of the C6 quadrature (nfreq,)."""
        ...

    @property
    def c6_weights(self) -> NDArray[np.float64] | None: ...
    @property
    def c6_iso(self) -> NDArray[np.float64] | None:
        """Per-atom-PAIR isotropic C6 (N, N): a partition convention (see
        c6_partition); c6_iso.sum() is NOT the molecular C6 (use c6_molecular_iso)."""
        ...

    @property
    def c6_aniso(self) -> NDArray[np.float64] | None:
        """Per-atom-pair anisotropic C6 (N, N, 3, 3)."""
        ...

    @property
    def alpha_atomic_dynamic(self) -> NDArray[np.float64] | None:
        """Per-atom dynamic polarizability alpha^A(i omega) (N, nfreq, 3, 3)."""
        ...

    @property
    def alpha_ct_dynamic(self) -> NDArray[np.float64] | None:
        """Dynamic charge-transfer remainder (nfreq, 3, 3); c6_source="pdep" only."""
        ...

    @property
    def c6_molecular_iso(self) -> float | None:
        """Molecular isotropic C6, a.u.: the DOSD-comparable, partition-independent value."""
        ...

    @property
    def c6_partition(self) -> str | None:
        """Partition behind the per-atom C6 arrays: "becke" or "hirshfeld"."""
        ...

    @property
    def c6_source(self) -> str | None:
        """alpha(i omega) source behind the per-atom C6 arrays: "ts", "pdep" or "mbd"."""
        ...

    @property
    def free_atom_functional(self) -> str | None:
        """Functional of the free atoms behind the "ts" / "mbd" volume ratios;
        None for "pdep" or without C6."""
        ...

    def save_scree_plot(self, path: str, title: str | None = None) -> None:
        """Write a scree plot of static dielectric eigenvalues to path (PNG)."""
        ...

class GwResult:
    """Result of a closed-shell GW calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"gw"``; a run off ``u0 = 1`` with 48 points or ``u0 = 0.5`` with 40 warns), its grade capped by the reference SCF's,
        the method's settings in ``approximations`` and the reference's as
        ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def ref_energy(self) -> float: ...
    @property
    def mo_indices(self) -> list[int]:
        """MO indices for which QP energies were computed."""
        ...

    @property
    def eps_mf(self) -> NDArray[np.float64]:
        """Mean-field orbital energies (Ha)."""
        ...

    @property
    def eps_qp(self) -> NDArray[np.float64]:
        """QP energies (Ha)."""
        ...

    @property
    def sigma_x(self) -> NDArray[np.float64]:
        """Exchange self-energy (Ha)."""
        ...

    @property
    def sigma_c(self) -> NDArray[np.float64]:
        """Correlation self-energy (Ha)."""
        ...

    @property
    def z_factor(self) -> NDArray[np.float64]:
        """Z-factor (renormalization), dimensionless."""
        ...

    @property
    def qp_converged(self) -> list[bool]:
        """Per-state QP Newton-solve convergence flag."""
        ...

    @property
    def n_ev_iter(self) -> int:
        """evGW/evGW0 outer iteration count (0 for G0W0/COHSEX)."""
        ...

    @property
    def outer_converged(self) -> bool:
        """Whether the outer eigenvalue self-consistency loop converged."""
        ...

class UGwResult:
    """Result of an open-shell U-GW calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"gw"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def ref_energy(self) -> float: ...
    @property
    def mo_indices(self) -> list[int]: ...
    @property
    def eps_mf_a(self) -> NDArray[np.float64]: ...
    @property
    def eps_qp_a(self) -> NDArray[np.float64]: ...
    @property
    def sigma_x_a(self) -> NDArray[np.float64]: ...
    @property
    def sigma_c_a(self) -> NDArray[np.float64]: ...
    @property
    def z_factor_a(self) -> NDArray[np.float64]: ...
    @property
    def eps_mf_b(self) -> NDArray[np.float64]: ...
    @property
    def eps_qp_b(self) -> NDArray[np.float64]: ...
    @property
    def sigma_x_b(self) -> NDArray[np.float64]: ...
    @property
    def sigma_c_b(self) -> NDArray[np.float64]: ...
    @property
    def z_factor_b(self) -> NDArray[np.float64]: ...
    @property
    def qp_converged_a(self) -> list[bool]: ...
    @property
    def qp_converged_b(self) -> list[bool]: ...
    @property
    def n_ev_iter(self) -> int: ...
    @property
    def outer_converged(self) -> bool: ...

class BseResult:
    """Result of a BSE singlet calculation: ``run_bse_tda`` (``method == "tda"``)
    or ``run_bse_full`` (``method == "full"``)."""

    @property
    def method(self) -> str:
        """``"tda"`` (Tamm-Dancoff) or ``"full"`` (coupled A/B problem)."""
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"bse-tda"``), its grade capped by the reference SCF's,
        the method's settings in ``approximations`` and the reference's as
        ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def nocc(self) -> int: ...
    @property
    def nvir(self) -> int: ...
    @property
    def omega(self) -> NDArray[np.float64]:
        """Singlet excitation energies (Hartree), ascending."""
        ...

    @property
    def nonpositive_roots(self) -> NDArray[np.float64]:
        """Tamm-Dancoff roots (Hartree) at or below zero, ascending: a negative
        one means the reference is not the lowest SCF solution. The dense
        solver's ``omega`` holds them too; the Davidson solver leaves them out,
        and these are unconverged upper bounds. Empty for the full problem,
        where a negative squared energy is an error."""
        ...

    @property
    def eps_qp(self) -> NDArray[np.float64]:
        """GW quasiparticle energies used for the diagonal (Ha), active orbitals only:
        ``eps_qp[p]`` is MO ``frozen_core + p``, the HOMO is ``eps_qp[nocc - 1]``.
        A frozen orbital has no entry."""
        ...

    @property
    def oscillator_strength(self) -> NDArray[np.float64]:
        """Length-gauge oscillator strengths (dimensionless)."""
        ...

    @property
    def solver(self) -> str:
        """``"dense"`` (every root) or ``"davidson"`` (the lowest ``n_roots``, matrix-free)."""
        ...

    @property
    def iterations(self) -> int:
        """Davidson iterations (0 for the dense solver)."""
        ...

    @property
    def residuals(self) -> NDArray[np.float64]:
        """Final residual norm of each Davidson root (Ha); empty for the dense solver."""
        ...

    @property
    def pcm_response_epsilon(self) -> float | None:
        """Dielectric of the PCM response term, ``None`` without ``solvent=``."""
        ...

    @property
    def pcm_state_specific(self) -> bool:
        """Whether the solvent also entered the quasiparticle energies and the direct term."""
        ...

    @property
    def pcm_full_self_energy(self) -> bool:
        """Whether the polarisation self-energy was the full static COHSEX sum."""
        ...

    @property
    def qp_suspect_mos(self) -> list[int]:
        """Absolute MO indices whose G0W0 quasiparticle solve is poorly
        determined and still entered the TDA diagonal (empty in the healthy
        case)."""
        ...

    def lowest_ev(self) -> float:
        """Lowest singlet excitation energy in eV."""
        ...

    def lowest_oscillator_strength(self) -> float:
        """Oscillator strength of the lowest singlet."""
        ...

class TdhfStaticPolarizabilityResult:
    """Result of an RPAx@KS static polarizability calculation."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` (``"tdhf-static-polarizability"``), its grade from the validation page capped
        by the reference SCF's, the method's settings in ``approximations``
        and the reference's as ``"scf <name>"``, and ``warnings``."""
        ...

    @property
    def nocc(self) -> int: ...
    @property
    def nvir(self) -> int: ...
    @property
    def iso(self) -> float:
        """Isotropic average (1/3) Tr(alpha), a.u."""
        ...

    @property
    def tensor(self) -> NDArray[np.float64]:
        """Cartesian alpha_ij(0) tensor (3x3, a.u.)."""
        ...

class TddftResult:
    """Result of a linear-response TDA/TDDFT (or CIS/TDHF) calculation on a
    restricted (RHF/RKS) or unrestricted (UHF/UKS) reference."""

    @property
    def n_roots(self) -> int:
        """Number of excitation energies returned."""
        ...

    @property
    def method(self) -> str:
        """Which equations were solved: "Tda" or "Casida"."""
        ...

    @property
    def c_hf(self) -> float:
        """Exact-exchange fraction used on the -c_HF terms (1.0 for HF); for a
        range-separated hybrid, the short-range fraction c_sr."""
        ...

    @property
    def c_lr(self) -> float:
        """Long-range exact-exchange fraction; equal to c_hf unless the
        functional is range-separated."""
        ...

    @property
    def omega(self) -> float:
        """Range-separation parameter in bohr^-1 (0.0 for a global hybrid)."""
        ...

    @property
    def spin(self) -> str | None:
        """Spin of the excited states of a restricted reference: "singlet" or
        "triplet". None on an unrestricted reference, whose spin-conserving
        roots are not spin-adapted (read ``s2``)."""
        ...

    @property
    def reference(self) -> str:
        """The reference the roots were computed on: "restricted" or
        "unrestricted"."""
        ...

    @property
    def s2(self) -> NDArray[np.float64]:
        """<S^2> of each root, same order as the energies: exactly 0 (singlet)
        or 2 (triplet) on a restricted reference; on an unrestricted one, the
        expectation value of the excited determinant expansion (TDA: the CIS
        vector; Casida: the X amplitudes, renormalized)."""
        ...

    @property
    def s2_reference(self) -> float:
        """<S^2> of the reference determinant (0.0 for a restricted one)."""
        ...

    @property
    def grid(self) -> tuple[int, int, str | None, float | None] | None:
        """(n_radial, n_angular, prune, weight_cut) of the main grid the KS
        reference and the f_xc kernel shared; prune is None for the flat grid.
        None for an HF reference."""
        ...

    @property
    def fxc_included(self) -> bool:
        """True when the (ia|f_xc|jb) kernel block was included -- always for a
        KS reference; False only for an HF reference (CIS/TDHF)."""
        ...

    @property
    def kernel(self) -> str:
        """The response kernel: "full" (the reference's own exchange and f_xc) or
        "hartree" (Coulomb only, the direct RPA)."""
        ...

    @property
    def pcm_solvation(self) -> str | None:
        """ "nonequilibrium" or "equilibrium" with solvent=; None in vacuum."""
        ...

    @property
    def pcm_epsilon(self) -> float | None:
        """Static dielectric of the reference's reaction field; None in vacuum."""
        ...

    @property
    def pcm_epsilon_response(self) -> float | None:
        """Dielectric of the solvent response term in A and B (the optical one
        for nonequilibrium); None in vacuum."""
        ...

    @property
    def pcm_n_tesserae(self) -> int | None:
        """Cavity tesserae; None in vacuum."""
        ...

    @property
    def transition_dipoles(self) -> NDArray[np.float64]:
        """<0|r|n> per root, shape (n_roots, 3), a.u., origin 0; the sign of
        each row is the arbitrary phase of the root. Matches PySCF
        `td.transition_dipole()` up to that sign."""
        ...

    @property
    def dominant_pairs(self) -> list[list[tuple[str | None, int, int, float]]]:
        """Per root, up to three (spin, i, a, weight) pairs with weight
        X_ia^2 - Y_ia^2 > 0.1, largest first. i and a are 0-based MO indices
        (a absolute, >= nocc); spin is "alpha"/"beta" on an unrestricted
        reference, None on a restricted one. All weights of a root sum to 1."""
        ...

    @property
    def x_amplitudes(self) -> NDArray[np.float64] | None:
        """X per root, (n_roots, dim), rows ia = i*nvir + a (alpha then beta on
        an unrestricted reference), with amplitudes=True; else None."""
        ...

    @property
    def atom_partition(self) -> str | None:
        """The population analysis behind hole_weights / particle_weights: the
        first scheme atom_character= asked for, else None."""
        ...

    @property
    def atom_partitions(self) -> list[str]:
        """Every analysis atom_character= asked for, in that order; empty
        without it."""
        ...

    @property
    def memory_projected_peak_gb(self) -> float:
        """What the run's memory plan declared, in GB (10^9 B): the response's
        resident and per-worker reservations plus its largest transient one.
        This is the number the budget gate compared against, and a LOWER BOUND
        on the process peak: it excludes the reference SCF, the integral
        engine's buffers and the allocator's overhead. Measured ratios of real
        peak RSS to this number are on the methods page."""
        ...

    @property
    def memory_budget_gb(self) -> float:
        """The ceiling those reservations were checked against, in GB: the
        memory_budget_gb= argument when given (converted from GiB), else the
        resolved default."""
        ...

    @property
    def memory_budget_explicit(self) -> bool:
        """True when that ceiling came from memory_budget_gb= rather than from
        FERRIC_MEM_BUDGET_GB, a cgroup limit or total RAM."""
        ...

    @property
    def memory_plan(self) -> str:
        """The per-term breakdown of the plan, largest contributor first, as
        the refusal message prints it."""
        ...

    @property
    def hole_weights(self) -> NDArray[np.float64] | None:
        """Per-atom weight of each root's hole density, (n_roots, n_atoms), in
        the molecule's atom order, with atom_character=; else None. Each row
        sums to 1. A Mulliken entry can be slightly negative in a diffuse
        basis. With several schemes this is the first one asked for."""
        ...

    @property
    def particle_weights(self) -> NDArray[np.float64] | None:
        """Per-atom weight of each root's particle density, as
        hole_weights."""
        ...

    @property
    def hole_weights_by_partition(self) -> dict[str, NDArray[np.float64]] | None:
        """{scheme: hole_weights} for every scheme atom_character= asked for;
        None without it. The schemes share one response solve, so each array
        equals a single-scheme run's bit for bit."""
        ...

    @property
    def particle_weights_by_partition(self) -> dict[str, NDArray[np.float64]] | None:
        """{scheme: particle_weights}, as hole_weights_by_partition."""
        ...

    @property
    def y_amplitudes(self) -> NDArray[np.float64] | None:
        """Y per root (Casida with amplitudes=True); else None."""
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same fields as ``RhfResult.certificate``):
        ``capability`` ``"tda"`` or ``"tddft"``, ``grade`` ``"proven_narrow"``
        capped by the SCF reference's. A KS run lists ``response-grid`` in
        ``approximations`` (the grid the reference SCF and the f_xc kernel
        shared, equal to ``grid``, with whether it was the meta-GGA
        default 150 x 434 or an explicit ``grid_*`` choice); a meta-GGA run
        also warns that its roots are grid-sensitive. Every run lists
        ``eigensolver``: the solver, the root count and the largest root
        residual (Davidson: also its conv_tol and iteration count)."""
        ...

    @property
    def solver(self) -> str:
        """The eigensolver that ran: "dense" or "davidson"."""
        ...

    @property
    def iterations(self) -> int:
        """Davidson iterations (0 for the dense solver)."""
        ...

    @property
    def residuals(self) -> NDArray[np.float64]:
        """Residual norm of each root (Hartree), same order as the energies:
        ||A X - omega X|| for TDA, sqrt((||r+||^2 + ||r-||^2)/2) for Casida."""
        ...

    @property
    def excitation_energies(self) -> NDArray[np.float64]:
        """Singlet excitation energies (Hartree), ascending."""
        ...

    @property
    def nonpositive_roots(self) -> NDArray[np.float64]:
        """TDA eigenvalues (Hartree) at or below zero, ascending, left out of
        ``excitation_energies``: a negative one means the reference is not
        the lowest SCF solution. From the Davidson solver they are unconverged upper bounds. Empty for Casida, where a negative
        squared energy is an error."""
        ...

    @property
    def oscillator_strengths(self) -> NDArray[np.float64]:
        """Length-gauge oscillator strengths (dimensionless), one per root,
        PySCF convention (f = 2/3 * omega * |sqrt(2) sum_ia (X+Y)_ia <i|r|a>|^2)."""
        ...

    def lowest_ev(self) -> float:
        """Lowest excitation energy in eV (0.0 if no roots)."""
        ...

class DoubleHybridResult:
    """Result of ``run_double_hybrid``: an MP2-based double hybrid (B2PLYP /
    DSD-PBEP86) or wB97X-L-V. For every kind
    total_energy = e_ks + c_os * e_os + c_ss * e_ss (+ e_dispersion)."""

    @property
    def total_energy(self) -> float:
        """E_KS + scaled correlation (+ D3(BJ) when requested), Hartree."""
        ...

    @property
    def e_ks(self) -> float:
        """Energy of the double hybrid's own KS reference (Hartree)."""
        ...

    @property
    def e_corr_scaled(self) -> float:
        """c_OS * E_OS + c_SS * E_SS (Hartree)."""
        ...

    @property
    def e_os(self) -> float:
        """Unscaled opposite-spin RI-MP2 energy on the KS orbitals (alpha-beta
        for a UKS reference). For kind="wb97x-l-v": the unscaled short-range
        LinLCCD(hh) correlation energy, all spin cases."""
        ...

    @property
    def e_ss(self) -> float:
        """Unscaled same-spin RI-MP2 energy (alpha-alpha + beta-beta for a UKS
        reference). 0 for kind="wb97x-l-v"."""
        ...

    @property
    def e_dispersion(self) -> float | None:
        """D3(BJ) energy included in ``total_energy``; None without
        ``dispersion=``."""
        ...

    @property
    def reference(self) -> str:
        """``"restricted"`` (RKS) or ``"unrestricted"`` (UKS reference)."""
        ...

    @property
    def c_os(self) -> float:
        """Coefficient of e_os (lambda for kind="wb97x-l-v")."""
        ...

    @property
    def c_ss(self) -> float:
        """Coefficient of e_ss (0 for kind="wb97x-l-v")."""
        ...

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same fields as ``RhfResult.certificate``):
        ``capability`` ``"b2plyp"`` or ``"dsd-pbep86"``, ``grade`` ``"proven"``
        (both are compared with PySCF built from the definition; the
        ``measured_error`` anchor rides only on the evidence's settings),
        ``approximations`` the KS
        reference's (``scf ...``), ``ri``, ``frozen-core`` and
        ``spin-component-scaling`` (``c_os``, ``c_ss``)."""
        ...

class LocalizedOrbitals:
    """Result of ``localize``."""

    @property
    def method(self) -> str: ...
    @property
    def sweeps(self) -> int:
        """Jacobi sweeps run (0 for Cholesky)."""
        ...

    @property
    def newton_iters(self) -> int:
        """Newton iterations after the sweeps (0 when the sweeps converged)."""
        ...

    @property
    def maximum_unconfirmed(self) -> str | None:
        """Why the end point of the Newton iterations could not be confirmed as
        a maximum, or None when that did not come up."""
        ...

    @property
    def objective(self) -> tuple[float, float] | None:
        """The maximized functional at the start and end (None for Cholesky)."""
        ...

    def c_loc(self) -> NDArray[np.float64]:
        """Localized MO coefficients (n_bf, n_orb)."""
        ...

    def u(self) -> NDArray[np.float64]:
        """Orthogonal (n_orb, n_orb) with ``c_loc = c_orbs @ u``."""
        ...

    def centers(self) -> NDArray[np.float64]:
        """Orbital centroids <i|r|i> (n_orb, 3) in Bohr."""
        ...

    def spreads(self) -> NDArray[np.float64]:
        """Orbital spreads <r^2> - <r>^2 (n_orb,) in Bohr^2."""
        ...

class BoysResult:
    """Result of Boys localization."""

    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def newton_iters(self) -> int:
        """Newton iterations after the sweeps (always 0 from ``boys_localize``)."""
        ...

    def c_loc(self) -> NDArray[np.float64]:
        """Localized MO coefficients (n_bf, n_orb)."""
        ...

    def centers(self) -> NDArray[np.float64]:
        """Boys centers <i|r|i> (n_orb, 3) in Bohr."""
        ...

# ── Functions ──

class GammaRhfResult:
    """Result of run_rhf_gamma (closed-shell Gamma-point periodic RHF)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"<method>-gamma"`` or ``"<method>-kpts"``, ``grade``
        ``"ungraded"`` (no periodic row on the validation page), and
        ``approximations`` for the J/K route, ``exxdiv`` and the k-point mesh."""
        ...

    @property
    def timings(self) -> dict[str, Any]:
        """Stage timings and counters (observation only; energies are unaffected):
        {"wall_s": float, "cpu_s": float | None, "unattributed_wall_s": float,
        "stages": {name: {"wall_s": float, "cpu_s": float | None, "calls": int}},
        "counters": {name: int}}. Stages are disjoint, in run order (hcore, J/K
        build, SCF J/K/XC calls, correlation); counters include SR triplets,
        G vectors, chunks and RS-GDF aux dropped."""
        ...
    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float:
        """Total energy per cell (Hartree), incl. e_nuc and any Madelung shift."""
        ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def e_nuc(self) -> float:
        """Ewald nuclear repulsion per cell (Hartree)."""
        ...
    @property
    def madelung(self) -> float:
        """Gamma-point Madelung constant (a.u.); applied only for exxdiv='ewald'."""
        ...
    @property
    def exxdiv(self) -> str: ...
    @property
    def omega(self) -> float:
        """Nuclear-attraction Ewald split used, in 1/Angstrom."""
        ...
    @property
    def nao(self) -> int: ...
    @property
    def n_g_half(self) -> int | None:
        """Dense-AFT half-sphere G count; None for jk='rsgdf'."""
        ...
    @property
    def jk(self) -> str:
        """J/K builder used: 'dense' or 'rsgdf'."""
        ...
    @property
    def auxbasis(self) -> str | None:
        """RS-GDF aux basis name; None for jk='dense'."""
        ...
    @property
    def naux(self) -> int | None: ...
    @property
    def naux_kept(self) -> int | None:
        """Aux-metric eigenvectors kept (naux - n_dropped); None for dense."""
        ...
    @property
    def n_dropped(self) -> int | None:
        """Aux-metric eigenvalues <= 1e-10 dropped (lindep); None for dense."""
        ...
    def mo_energy(self) -> NDArray[np.float64]: ...
    def mo_coeff(self) -> NDArray[np.float64]: ...
    def density(self) -> NDArray[np.float64]: ...
    def overlap(self) -> NDArray[np.float64]:
        """Lattice-summed Gamma-point AO overlap."""
        ...
    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient dE/dR (natoms x 3, Hartree/Bohr per cell) if
        with_gradient=True, else None."""
        ...
    def stress(self) -> NDArray[np.float64] | None:
        """Analytic stress sigma = (1/Omega) dE/deps (3 x 3, Hartree/Bohr^3; strain
        of lattice rows AND atoms, pressure = -trace/3; not symmetrised) if
        with_stress=True, else None."""
        ...

def run_rhf_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    exxdiv: str = "ewald",
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaRhfResult:
    """Closed-shell Gamma-point periodic RHF.

    jk="dense" (default): the toy-scale dense pure-AFT nao^4 ERI oracle,
    hard-capped by max_eri_gb (default 0.5 GiB). jk="rsgdf": range-separated
    Gaussian density fitting; REQUIRES auxbasis (BasisSet or bundled name,
    e.g. "cc-pvdz-ri"), bounded by memory_budget_gb (None = ferric's unified
    budget). auxbasis/memory_budget_gb with "dense", or max_eri_gb with
    "rsgdf", raise ValueError. lattice: 3x3 rows in Angstrom; omega in
    1/Angstrom; exxdiv "ewald" | "none" and jk (strict). Charged cells, open
    shells and odd (valence) electron counts raise ValueError. An ECP basis
    (e.g. def2-* for Z > 36, *-pp) is applied to the cell's molecule as in
    run_rhf, and the lattice-summed V_ECP enters the periodic hcore.

    with_gradient / with_stress (default False) add the analytic nuclear
    gradient (result.gradient(): natoms x 3, dE/dR in Hartree/Bohr) and stress
    (result.stress(): 3 x 3 in Hartree/Bohr^3) of the reported energy, on the
    SCF's own J/K (both jk values). The SCF must converge.

    range_split (default None): opt-in RS-GDF range split. None/False = off
    (the unsplit build bit for bit), True = lambda 1, a number > 0 = lambda.
    Moves the short-range blocks whose Fourier transform converges in the
    long-range G sphere to G space (lambda <= 1 adds no G vectors; a larger
    lambda moves blocks whose FT need not converge in the sphere, so the split
    energy drifts from the unsplit one, but forces and stress stay the exact
    derivatives of it). rsgdf only: ValueError with jk="dense".
    with_gradient / with_stress differentiate the split on every Gamma route
    (RHF, UHF, RKS, UKS, ROHF, ROKS: force and stress; the Gamma ROHF / ROKS
    stress on RS-GDF is the 1x1x1 k-point stress on the SCF's own fit) and every
    k-point route, for any lambda and
    any non-meta-GGA functional and for SCAN / r2SCAN / TPSS; a hybrid meta-GGA
    with a split is a ValueError (the
    library gate ferric_pbc::rsgdf::split_gate).
    Every Gamma binding below takes the same range_split.

    gdf_omega (default None): the RS-GDF Ewald split omega_gdf in 1/Angstrom
    (like omega; finite, > 0). None = 1/Bohr (the default build, bit for
    bit). Any value gives the same energy up to the fit's truncation; it moves
    work between the short-range lattice sums and the long-range G sphere
    (timings["counters"]["rsgdf LR half-G"]). With omega=None the default
    nuclear-attraction split's cap follows it. rsgdf only: ValueError with
    jk="dense". Every periodic binding below takes the same gdf_omega.

    sr_column_rotation (default None = auto): column rotation of generally
    contracted shells (cc-pVXZ-style s/p columns) in the Gamma hcore SR
    attraction and RS-GDF SR 3-centre walks, back-transformed exactly. Same
    energy to the screening precision (<= 1.5e-11 Ha/cell measured at
    gdf_omega >= 0.7) with fewer SR integral calls
    (timings["counters"]["hcore SR rotated columns"] and ["rsgdf SR3 rotated
    columns"], present whenever the rotation was on, 0 = nothing in the basis
    rotates; absent when it was off). with_gradient / with_stress
    differentiate the same rotated walks (forces/stress equal the unrotated
    ones to the screening precision). None: ON for a jk="rsgdf" run, OFF with
    jk="dense". False: off (the unrotated build bit for bit). True: on;
    ValueError with jk="dense".
    Every Gamma binding below takes it; the k-point bindings do not
    (TypeError; their RS-GDF energy builds run the library default, rotated).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

# ── Periodic drivers beyond run_rhf_gamma (src/pbc.rs) ──
#
# Shared contract: Molecule coordinates and lattice rows in Angstrom, omega
# and gdf_omega (RS-GDF split, jk="rsgdf" only) in 1/Angstrom, energies in
# Hartree per cell. jk="dense" (toy-scale AFT
# oracle, capped by max_eri_gb) | "rsgdf" (REQUIRES auxbasis, bounded by
# memory_budget_gb); a knob the chosen path ignores is a ValueError. Charged
# cells raise ValueError. ECP bases are supported by every driver (ECP applied
# to the cell's molecule as in run_rhf; lattice-summed V_ECP in the periodic
# hcore; electron counts and frozen_core are valence counts); Rust-side
# refusals raise ValueError with their message; numerical failures (incl. SCF
# non-convergence) raise RuntimeError. The Gamma SCF drivers (UHF/ROHF/UKS/
# ROKS/RKS) take with_gradient / with_stress (default False) exactly as
# run_rhf_gamma, for both jk values (the ROHF/ROKS with_stress with
# jk="rsgdf" is the routed 1x1x1 k-point stress on the SCF's own fit).

class GammaOpenShellResult:
    """Result of run_uhf_gamma / run_rohf_gamma / run_uks_gamma / run_roks_gamma."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"<method>-gamma"`` or ``"<method>-kpts"``, ``grade``
        ``"ungraded"`` (no periodic row on the validation page), and
        ``approximations`` for the J/K route, ``exxdiv`` and the k-point mesh."""
        ...

    @property
    def timings(self) -> dict[str, Any]:
        """Stage timings and counters (observation only; energies are unaffected):
        {"wall_s": float, "cpu_s": float | None, "unattributed_wall_s": float,
        "stages": {name: {"wall_s": float, "cpu_s": float | None, "calls": int}},
        "counters": {name: int}}. Stages are disjoint, in run order (hcore, J/K
        build, SCF J/K/XC calls, correlation); counters include SR triplets,
        G vectors, chunks and RS-GDF aux dropped."""
        ...
    @property
    def method(self) -> str:
        """'uhf', 'rohf', 'uks' or 'roks'."""
        ...
    @property
    def functional(self) -> str | None: ...
    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def e_nuc(self) -> float: ...
    @property
    def madelung(self) -> float: ...
    @property
    def exxdiv(self) -> str: ...
    @property
    def ewald_start(self) -> str | None:
        """'staged' | 'direct' for exxdiv='ewald'; None for 'none'."""
        ...
    @property
    def none_stage_energy(self) -> float | None: ...
    @property
    def nalpha(self) -> int: ...
    @property
    def nbeta(self) -> int: ...
    @property
    def s2(self) -> float:
        """<S^2> with the lattice overlap."""
        ...
    @property
    def gap_alpha(self) -> float | None: ...
    @property
    def gap_beta(self) -> float | None: ...
    @property
    def gaps_satisfied(self) -> bool:
        """Every per-spin gap >= the applied Madelung shift (Ewald-trap check)."""
        ...
    @property
    def e_xc(self) -> float | None: ...
    @property
    def exact_exchange_fraction(self) -> float | None: ...
    @property
    def n_grid_points(self) -> int | None: ...
    @property
    def electrons_on_grid(self) -> float | None: ...
    @property
    def nao(self) -> int: ...
    @property
    def jk(self) -> str: ...
    @property
    def auxbasis(self) -> str | None: ...
    def mo_energy_alpha(self) -> NDArray[np.float64]: ...
    def mo_energy_beta(self) -> NDArray[np.float64] | None:
        """None for ROHF/ROKS (one MO set)."""
        ...
    def density(self) -> NDArray[np.float64]: ...
    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient dE/dR (natoms x 3, Hartree/Bohr per cell) if
        with_gradient=True, else None."""
        ...
    def stress(self) -> NDArray[np.float64] | None:
        """Analytic stress sigma = (1/Omega) dE/deps (3 x 3, Hartree/Bohr^3; strain
        of lattice rows AND atoms, pressure = -trace/3; not symmetrised) if
        with_stress=True, else None."""
        ...

class GammaRksResult:
    """Result of run_rks_gamma (closed-shell Gamma-point periodic RKS)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"<method>-gamma"`` or ``"<method>-kpts"``, ``grade``
        ``"ungraded"`` (no periodic row on the validation page), and
        ``approximations`` for the J/K route, ``exxdiv`` and the k-point mesh."""
        ...

    @property
    def timings(self) -> dict[str, Any]:
        """Stage timings and counters (observation only; energies are unaffected):
        {"wall_s": float, "cpu_s": float | None, "unattributed_wall_s": float,
        "stages": {name: {"wall_s": float, "cpu_s": float | None, "calls": int}},
        "counters": {name: int}}. Stages are disjoint, in run order (hcore, J/K
        build, SCF J/K/XC calls, correlation); counters include SR triplets,
        G vectors, chunks and RS-GDF aux dropped."""
        ...
    @property
    def functional(self) -> str: ...
    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def e_nuc(self) -> float: ...
    @property
    def madelung(self) -> float: ...
    @property
    def exxdiv(self) -> str: ...
    @property
    def e_xc(self) -> float: ...
    @property
    def exact_exchange_fraction(self) -> float: ...
    @property
    def n_grid_points(self) -> int: ...
    @property
    def neighbour_cutoff(self) -> float:
        """Neighbour cutoff used, or by default the farthest image any grid weight needed, Angstrom."""
        ...
    @property
    def electrons_on_grid(self) -> float: ...
    @property
    def nao(self) -> int: ...
    @property
    def jk(self) -> str: ...
    @property
    def auxbasis(self) -> str | None: ...
    def mo_energy(self) -> NDArray[np.float64]: ...
    def density(self) -> NDArray[np.float64]: ...
    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient dE/dR (natoms x 3, Hartree/Bohr per cell) if
        with_gradient=True, else None."""
        ...
    def stress(self) -> NDArray[np.float64] | None:
        """Analytic stress sigma = (1/Omega) dE/deps (3 x 3, Hartree/Bohr^3; strain
        of lattice rows AND atoms, pressure = -trace/3; not symmetrised) if
        with_stress=True, else None."""
        ...

class GammaCorrelationResult:
    """Result of run_mp2_gamma / run_drpa_gamma (Gamma RHF + correlation)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"<method>-gamma"`` or ``"<method>-kpts"``, ``grade``
        ``"ungraded"`` (no periodic row on the validation page), and
        ``approximations`` for the J/K route, ``exxdiv`` and the k-point mesh."""
        ...

    @property
    def timings(self) -> dict[str, Any]:
        """Stage timings and counters (observation only; energies are unaffected):
        {"wall_s": float, "cpu_s": float | None, "unattributed_wall_s": float,
        "stages": {name: {"wall_s": float, "cpu_s": float | None, "calls": int}},
        "counters": {name: int}}. Stages are disjoint, in run order (hcore, J/K
        build, SCF J/K/XC calls, correlation); counters include SR triplets,
        G vectors, chunks and RS-GDF aux dropped."""
        ...
    @property
    def method(self) -> str:
        """'mp2' or 'drpa'."""
        ...
    @property
    def energy(self) -> float:
        """e_scf + correlation_energy."""
        ...
    @property
    def e_scf(self) -> float: ...
    @property
    def correlation_energy(self) -> float: ...
    @property
    def e_os(self) -> float | None: ...
    @property
    def e_ss(self) -> float | None: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def madelung(self) -> float: ...
    @property
    def occ_shift(self) -> float: ...
    @property
    def nocc_active(self) -> int: ...
    @property
    def nvir(self) -> int: ...
    @property
    def naux(self) -> int | None: ...
    @property
    def quad_points(self) -> int | None: ...
    @property
    def exxdiv(self) -> str: ...
    @property
    def denominators(self) -> str: ...
    @property
    def jk(self) -> str: ...
    @property
    def auxbasis(self) -> str | None: ...

class KpointRksResult:
    """Result of run_rks_kpts (closed-shell k-point RKS, energies per cell)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"<method>-gamma"`` or ``"<method>-kpts"``, ``grade``
        ``"ungraded"`` (no periodic row on the validation page), and
        ``approximations`` for the J/K route, ``exxdiv`` and the k-point mesh."""
        ...

    @property
    def timings(self) -> dict[str, Any]: ...
    @property
    def functional(self) -> str: ...
    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def e_nuc(self) -> float: ...
    @property
    def madelung(self) -> float: ...
    @property
    def exxdiv(self) -> str: ...
    @property
    def e_xc(self) -> float: ...
    @property
    def exact_exchange_fraction(self) -> float: ...
    @property
    def n_grid_points(self) -> int: ...
    @property
    def electrons_on_grid(self) -> float: ...
    @property
    def mesh(self) -> tuple[int, int, int]: ...
    @property
    def centring(self) -> str: ...
    @property
    def nk(self) -> int: ...
    @property
    def kpts(self) -> list[list[float]]: ...
    @property
    def mo_energy(self) -> list[list[float]]: ...
    @property
    def homo(self) -> float: ...
    @property
    def lumo(self) -> float: ...
    @property
    def nao(self) -> int: ...
    @property
    def jk(self) -> str: ...
    @property
    def auxbasis(self) -> str | None: ...
    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient dE/dR (natoms x 3, Hartree/Bohr per cell,
        rows in the Molecule's atom order; the force on ONE copy of each atom
        in the supercell of the mesh; XC on the energy's own grid) if
        with_gradient=True, else None."""
        ...
    def stress(self) -> NDArray[np.float64] | None:
        """Analytic stress sigma = (1/Omega) dE/d(strain) (3 x 3, Hartree/Bohr^3,
        not symmetrised; pressure = -tr(sigma)/3; XC on the energy's own grid)
        if with_stress=True, else None."""
        ...

class KpointScfResult:
    """Result of run_rhf_kpts / run_uhf_kpts / run_uks_kpts / run_roks_kpts /
    run_rohf_kpts (energies per cell). method is "rhf", "uhf", "uks", "roks"
    or "rohf"; functional, e_xc, exact_exchange_fraction, n_grid_points and
    electrons_on_grid are set for the Kohn-Sham methods (uks, roks) only."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"<method>-gamma"`` or ``"<method>-kpts"``, ``grade``
        ``"ungraded"`` (no periodic row on the validation page), and
        ``approximations`` for the J/K route, ``exxdiv`` and the k-point mesh."""
        ...

    @property
    def functional(self) -> str | None: ...
    @property
    def e_xc(self) -> float | None: ...
    @property
    def exact_exchange_fraction(self) -> float | None: ...
    @property
    def n_grid_points(self) -> int | None: ...
    @property
    def electrons_on_grid(self) -> float | None: ...
    @property
    def level_shift(self) -> float | None:
        """rohf / roks only: the virtual level shift (Hartree) the SCF applied
        (ramped out at convergence); None for the other methods."""
        ...
    def gradient(self) -> NDArray[np.float64] | None:
        """Analytic nuclear gradient dE/dR (natoms x 3, Hartree/Bohr per cell,
        rows in the Molecule's atom order; the force on ONE copy of each atom
        in the supercell of the mesh) if with_gradient=True, else None."""
        ...
    def stress(self) -> NDArray[np.float64] | None:
        """Analytic stress sigma = (1/Omega) dE/d(strain) (3 x 3, Hartree/Bohr^3,
        not symmetrised; pressure = -tr(sigma)/3) if with_stress=True, else None."""
        ...

    @property
    def timings(self) -> dict[str, Any]:
        """Stage timings and counters (observation only; energies are unaffected):
        {"wall_s": float, "cpu_s": float | None, "unattributed_wall_s": float,
        "stages": {name: {"wall_s": float, "cpu_s": float | None, "calls": int}},
        "counters": {name: int}}. Stages are disjoint, in run order (hcore, J/K
        build, SCF J/K/XC calls, correlation); counters include SR triplets,
        G vectors, chunks and RS-GDF aux dropped."""
        ...
    @property
    def method(self) -> str: ...
    @property
    def total_energy(self) -> float:
        """Alias of `energy` (the same value)."""
        ...

    @property
    def energy(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def e_nuc(self) -> float: ...
    @property
    def madelung(self) -> float:
        """Mesh (supercell) Madelung constant."""
        ...
    @property
    def exxdiv(self) -> str: ...
    @property
    def ewald_start(self) -> str | None: ...
    @property
    def none_stage_energy(self) -> float | None: ...
    @property
    def mesh(self) -> tuple[int, int, int]: ...
    @property
    def centring(self) -> str: ...
    @property
    def nk(self) -> int: ...
    @property
    def kpts(self) -> list[list[float]]:
        """Cartesian k-points, 1/Angstrom."""
        ...
    @property
    def mo_energy(self) -> list[list[float]]: ...
    @property
    def mo_energy_beta(self) -> list[list[float]] | None: ...
    @property
    def homo(self) -> float | None: ...
    @property
    def lumo(self) -> float | None: ...
    @property
    def nalpha(self) -> int | None: ...
    @property
    def nbeta(self) -> int | None: ...
    @property
    def s2(self) -> float | None:
        """UHF: <S^2> of the giant (supercell) determinant, not per cell."""
        ...
    @property
    def gap_alpha(self) -> float | None: ...
    @property
    def gap_beta(self) -> float | None: ...
    @property
    def lindep_threshold(self) -> float: ...
    @property
    def lindep_min_kept(self) -> int: ...
    @property
    def lindep_max_kept(self) -> int: ...
    @property
    def lindep_total_kept(self) -> int: ...
    @property
    def lindep_near_noise_floor(self) -> bool: ...
    @property
    def nao(self) -> int: ...
    @property
    def jk(self) -> str: ...
    @property
    def auxbasis(self) -> str | None: ...

class KpointCorrelationResult:
    """Result of run_mp2_kpts / run_drpa_kpts (k-point RHF + correlation)."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"<method>-gamma"`` or ``"<method>-kpts"``, ``grade``
        ``"ungraded"`` (no periodic row on the validation page), and
        ``approximations`` for the J/K route, ``exxdiv`` and the k-point mesh."""
        ...

    @property
    def timings(self) -> dict[str, Any]:
        """Stage timings and counters (observation only; energies are unaffected):
        {"wall_s": float, "cpu_s": float | None, "unattributed_wall_s": float,
        "stages": {name: {"wall_s": float, "cpu_s": float | None, "calls": int}},
        "counters": {name: int}}. Stages are disjoint, in run order (hcore, J/K
        build, SCF J/K/XC calls, correlation); counters include SR triplets,
        G vectors, chunks and RS-GDF aux dropped."""
        ...
    @property
    def method(self) -> str: ...
    @property
    def energy(self) -> float: ...
    @property
    def e_scf(self) -> float: ...
    @property
    def correlation_energy(self) -> float: ...
    @property
    def e_os(self) -> float | None: ...
    @property
    def e_ss(self) -> float | None: ...
    @property
    def e_direct(self) -> float | None: ...
    @property
    def per_q(self) -> list[float] | None: ...
    @property
    def drpa_energy(self) -> str | None: ...
    @property
    def quad_points(self) -> int | None: ...
    @property
    def converged(self) -> bool: ...
    @property
    def iterations(self) -> int: ...
    @property
    def madelung(self) -> float: ...
    @property
    def occ_shift(self) -> float: ...
    @property
    def nocc_active(self) -> int: ...
    @property
    def nvir(self) -> list[int]: ...
    @property
    def naux(self) -> list[int] | None: ...
    @property
    def mesh(self) -> tuple[int, int, int]: ...
    @property
    def centring(self) -> str: ...
    @property
    def nk(self) -> int: ...
    @property
    def exxdiv(self) -> str: ...
    @property
    def denominators(self) -> str: ...
    @property
    def lindep_total_kept(self) -> int: ...
    @property
    def lindep_min_kept(self) -> int: ...
    @property
    def lindep_near_noise_floor(self) -> bool: ...
    @property
    def jk(self) -> str: ...
    @property
    def auxbasis(self) -> str | None: ...

def run_uhf_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    exxdiv: str = "ewald",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaOpenShellResult:
    """Gamma-point periodic UHF. ewald_start "staged" (default) | "direct",
    exxdiv="ewald" only (ValueError with "none").

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def auto_gdf_omega(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    auxbasis: BasisSet | str,
    range_split: float | bool | None = None,
    sr_column_rotation: bool | None = None,
    memory_budget_gb: float | None = None,
) -> dict[str, Any]:
    """Choose the RS-GDF Ewald split for a Gamma-point RS-GDF energy build of
    this cell from a cost model, without running it (issue #227). Pass the
    returned `omega` (1/Angstrom) as `gdf_omega=` to the `run_*_gamma` energy
    bindings; nothing is applied implicitly and an explicit `gdf_omega` is
    never overridden.

    The model prices the SR 3-centre walk (the build's own triplet count at
    each candidate omega 0.25..2 Bohr^-1, integral-free and sampled above 1 M
    triplets) against the LR G sum and keeps the default 1 Bohr^-1 unless a
    candidate is predicted at least 10% cheaper. `range_split`,
    `sr_column_rotation` and `memory_budget_gb` mean what they do on the run
    bindings and should match the run. Calibrated for Gamma energy runs
    (cc-pVDZ-class bases); not for k-point builds or forces.

    Returns a dict: `omega` (1/Angstrom, the value to pass), `omega_bohr`,
    `candidates` (list of dicts: `omega`, `omega_bohr`, `n_sr3`, `n_g`,
    `predicted_s`).
    """
    ...

def run_rohf_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    exxdiv: str = "ewald",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaOpenShellResult:
    """Gamma-point periodic ROHF. KNOWN LIMITATION: does not converge on the
    triclinic 4H s+p triplet (non-convergence is an error, not a number).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_uks_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    functional: str,
    exxdiv: str = "ewald",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    n_radial: int = 75,
    n_angular: int = 302,
    neighbour_cutoff: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    neighbour_switch: float = 0.0,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaOpenShellResult:
    """Gamma-point periodic UKS (LDA/GGA/global hybrids, and range-separated
    (CAM) GGA hybrids as an energy: any libxc one is accepted, "HSE06" and
    "HYB_GGA_XC_CAM_B3LYP" are pinned (open-shell "HYB_GGA_XC_WB97X": accepted,
    not pinned); dense or RS-GDF. Their with_gradient and with_stress run for
    HSE06 and CAM-B3LYP on either J/K (the 1x1x1 k-point UKS force and stress
    on the SCF's own exchange); either for wB97X raises. range_split with
    with_gradient / with_stress is differentiated at any lambda for any
    non-meta-GGA functional and SCAN / r2SCAN / TPSS (jk="rsgdf"; a hybrid meta-GGA with a split raises).
    The pure meta-GGAs SCAN / r2SCAN / TPSS run as an energy, with_gradient and
    with_stress on jk="dense" or jk="rsgdf" (the 1x1x1 k-point UKS force and
    stress on the Gamma SCF; on jk="rsgdf" the k = 0 RS-GDF fit is rebuilt from
    the Gamma J's aux basis and config); the SCAN0 / TPSSh hybrids run the same
    energy, with_gradient and with_stress on either J (#731); the
    range-separated LC-TMLYP on jk="dense" only (jk="rsgdf" raises); every
    other meta-GGA (a raw component such as MGGA_X_TPSS) raises; VV10 raises. neighbour_cutoff in Angstrom (None = no
    cutoff: the partition weights of the infinite crystal; a value keeps only the
    images within it, and the energy jumps as one crosses). neighbour_switch W
    in Angstrom (default 0.0 = no taper): W > 0 tapers each image atom's presence in the grid
    partition to zero over the last W before the cutoff, so the energy is
    continuous as images cross it (force and stress include the taper's
    derivative); the automatic cutoff is then max(10 Bohr, covering bound) + W and an explicit one must
    exceed the covering bound by W. Negative or non-finite W raises
    ValueError. Every KS binding (run_rks_gamma, run_roks_gamma, run_rks_kpts,
    run_uks_kpts, run_roks_kpts) takes neighbour_switch with this contract.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_roks_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    functional: str,
    exxdiv: str = "ewald",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int | None = None,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    n_radial: int = 75,
    n_angular: int = 302,
    neighbour_cutoff: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    neighbour_switch: float = 0.0,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaOpenShellResult:
    """Gamma-point periodic ROKS (functional/grid contract of run_uks_gamma:
    range-separated hybrids run as an energy, dense or RS-GDF, with
    with_gradient and with_stress for HSE06 and CAM-B3LYP on either J/K (the
    1x1x1 k-point ROKS force and stress on the SCF's own exchange); the
    derivatives of other range-separated hybrids raise. range_split with
    with_gradient is differentiated at any lambda for any non-meta-GGA
    functional or SCAN / r2SCAN / TPSS (jk="rsgdf"; a hybrid meta-GGA with a split raises). SCAN / r2SCAN /
    TPSS run as an energy, with_gradient and with_stress on jk="dense" or
    jk="rsgdf" (the 1x1x1 k-point ROKS force and stress on the Gamma SCF, the
    k = 0 RS-GDF fit rebuilt on jk="rsgdf"); the SCAN0 / TPSSh hybrids run the
    same energy, with_gradient and with_stress on either J (#731); the
    range-separated LC-TMLYP on jk="dense" only (jk="rsgdf" raises); every
    other meta-GGA (a raw component) raises. The plain (non-range-separated, non-meta-GGA) ROKS stress with
    jk="rsgdf" is the 1x1x1 k-point ROKS stress on the SCF's own RS-GDF fit,
    split or not).
    max_iter=None:
    600 with a 0.05 Ha ramped level shift for a hybrid (a > 0 or range-separated),
    else 200 and no shift.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_rks_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    functional: str,
    exxdiv: str = "ewald",
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    n_radial: int = 75,
    n_angular: int = 302,
    neighbour_cutoff: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    neighbour_switch: float = 0.0,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaRksResult:
    """Closed-shell Gamma-point periodic RKS; open shells raise ValueError.
    Meta-GGA: only SCAN / r2SCAN / TPSS, the hybrids SCAN0 / TPSSh, the
    range-separated LC-TMLYP and, energy only, M06-2X and r2SCAN0; with_gradient /
    with_stress route the Gamma SCF through the 1x1x1 k-point force / stress on
    the SCF's own J (SCAN / r2SCAN / TPSS / SCAN0 / TPSSh on jk="dense" or
    jk="rsgdf"; LC-TMLYP on its own attenuated exchange, either J/K).
    Range-separated hybrids (HSE06, CAM-B3LYP, wB97X): attenuated K via the
    k = 0 point of the k-point RSH exchange (dense or RS-GDF); with_gradient /
    with_stress run for HSE06 and CAM-B3LYP on either J/K (the 1x1x1 k-point
    force and stress on the SCF's exchange) and raise for any other
    range-separated hybrid (wB97X: energy only).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_mp2_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    exxdiv: str,
    denominators: str,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    frozen_core: int | str | None = None,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaCorrelationResult:
    """Gamma RHF + MP2 in one call. exxdiv (the reference's) and denominators
    ("shifted" | "unshifted") are required.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_drpa_gamma(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    exxdiv: str,
    denominators: str,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    density_conv: float = 1e-10,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    frozen_core: int | str | None = None,
    quad_points: int | None = None,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    sr_column_rotation: bool | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> GammaCorrelationResult:
    """Gamma RHF + dRPA in one call. jk="dense" is the exact plasmon formula
    (quad_points there is a ValueError); jk="rsgdf" uses frequency quadrature
    (quad_points, None = 40).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_rhf_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    mesh: tuple[int, int, int],
    exxdiv: str = "ewald",
    centring: str = "gamma",
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointScfResult:
    """Closed-shell k-point RHF. centring "gamma" | "mp" (strict).
    range_split: the Gamma bindings' opt-in RS-GDF range split (jk="rsgdf").
    with_gradient / with_stress (default False) add the analytic forces and
    stress of the converged SCF (result.gradient() / result.stress(), units as
    the Gamma bindings), range_split included (any lambda). The hcore and
    J/K the SCF built stay in memory for the derivative and are charged
    against memory_budget_gb (jk="rsgdf"), so a derivative run needs the
    energy's tensors plus the derivative's own working set.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_uhf_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    mesh: tuple[int, int, int],
    exxdiv: str = "ewald",
    centring: str = "gamma",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointScfResult:
    """k-point UHF; s2 is the giant (supercell) determinant's <S^2>.
    range_split, with_gradient and with_stress as run_rhf_kpts (the forces and
    stress differentiate the final, Ewald, stage).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_rks_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    functional: str,
    mesh: tuple[int, int, int],
    exxdiv: str = "ewald",
    centring: str = "gamma",
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    n_radial: int = 75,
    n_angular: int = 302,
    neighbour_cutoff: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    neighbour_switch: float = 0.0,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointRksResult:
    """Closed-shell k-point RKS (LDA / GGA / global hybrids and the pure
    meta-GGAs SCAN / r2SCAN / TPSS, the hybrid meta-GGAs SCAN0 / TPSSh (force and
    stress on either J/K, #731) and M06-2X / r2SCAN0 (energies only, #731), the
    range-separated meta-GGA LC-TMLYP (force and stress, #731), and the range-separated
    hybrids HSE06, CAM-B3LYP and wB97X with either J/K; with_gradient /
    with_stress run for every libxc range-separated GGA hybrid on either J/K
    (wB97X included, #492)). VV10, other meta-GGAs and
    the M06-2X / r2SCAN0 derivatives raise
    ValueError naming the unsupported feature; ECP cells are supported,
    derivatives included. with_gradient=True gives result.gradient() (the
    analytic force, Hartree/Bohr per cell) and with_stress=True result.stress()
    (Hartree/Bohr^3), with either jk; range_split with
    either runs for any non-meta-GGA functional and for the pure meta-GGAs
    SCAN / r2SCAN / TPSS and the SCAN0 / TPSSh hybrids at any lambda (another
    hybrid or range-separated meta-GGA with a split is a
    ValueError). Use the default grid (no
    neighbour_cutoff) with with_gradient / with_stress or finite differences: a
    cutoff makes the energy jump, and the derivative does not see the jumps.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_uks_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    functional: str,
    mesh: tuple[int, int, int],
    exxdiv: str = "ewald",
    centring: str = "gamma",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    n_radial: int = 75,
    n_angular: int = 302,
    neighbour_cutoff: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    neighbour_switch: float = 0.0,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointScfResult:
    """k-point UKS (LDA / GGA / global hybrids; spin state from the Molecule's
    multiplicity, electrons per cell). Mesh, ewald_start and jk as
    run_uhf_kpts, functional and grid as run_rks_kpts. SCAN / r2SCAN / TPSS
    (energy, with_gradient and with_stress on either J/K), the SCAN0 / TPSSh
    hybrids and the LC-TMLYP range-separated meta-GGA (energy, with_gradient
    and with_stress on either J/K, #731; not with range_split) and the
    range-separated (CAM) GGA hybrids (energy on either J/K; any libxc one is
    accepted, "HSE06" and "HYB_GGA_XC_CAM_B3LYP" are pinned against PySCF,
    "HYB_GGA_XC_WB97X" too; with_gradient and with_stress for every libxc
    range-separated GGA hybrid on either J/K; range_split is differentiated at
    any lambda for any non-meta-GGA functional and SCAN / r2SCAN / TPSS, a hybrid
    meta-GGA with a split raises). Derivatives of other meta-GGAs, and VV10 raise ValueError. with_gradient / with_stress as run_rks_kpts (dense
    or RS-GDF J/K) for LDA / GGA / global hybrids.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_roks_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    functional: str,
    mesh: tuple[int, int, int],
    exxdiv: str = "ewald",
    centring: str = "gamma",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    n_radial: int = 75,
    n_angular: int = 302,
    neighbour_cutoff: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    level_shift: float | None = None,
    neighbour_switch: float = 0.0,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointScfResult:
    """k-point ROKS (restricted open-shell Kohn-Sham, Roothaan effective Fock)
    with the arguments of run_uks_kpts; LDA / GGA / global hybrids and the
    range-separated (CAM) GGA hybrids on either J/K, SCAN / r2SCAN / TPSS on
    either J/K (#492; the SCAN0 / TPSSh / LC-TMLYP hybrids too, #731, not with
    range_split; other meta-GGAs raise).
    with_gradient / with_stress run
    with jk="dense" or jk="rsgdf" (every libxc range-separated GGA hybrid,
    SCAN / r2SCAN / TPSS; range_split is differentiated at any lambda for any
    non-meta-GGA functional and SCAN / r2SCAN / TPSS, a hybrid meta-GGA with a split raises); converge grad_conv well below 1e-5 for the
    stress (the ROHF orbital-gradient gate). level_shift=None: a 0.05 Ha ramped level shift for a hybrid
    (a > 0 or range-separated), else no shift; max_iter stays 200 either way.
    A float >= 0 overrides it (0.0 disables it); negative or non-finite
    raises ValueError. The applied value is result.level_shift.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_rohf_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    mesh: tuple[int, int, int],
    exxdiv: str = "ewald",
    centring: str = "gamma",
    ewald_start: str | None = None,
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    with_gradient: bool = False,
    with_stress: bool = False,
    range_split: float | bool | None = None,
    gdf_omega: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointScfResult:
    """k-point ROHF: run_roks_kpts without a functional (no XC result fields).
    Forces and stress run with jk="dense" or jk="rsgdf", split (any lambda)
    or unsplit.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_mp2_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    mesh: tuple[int, int, int],
    exxdiv: str,
    denominators: str,
    centring: str = "gamma",
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    frozen_core: int | str | None = None,
    gdf_omega: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointCorrelationResult:
    """k-point RHF + KMP2 in one call (exxdiv and denominators required).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_drpa_kpts(
    mol: Molecule,
    lattice: Sequence[Sequence[float]],
    basis_set: BasisSet,
    mesh: tuple[int, int, int],
    exxdiv: str,
    denominators: str,
    centring: str = "gamma",
    omega: float | None = None,
    max_eri_gb: float | None = None,
    max_iter: int = 200,
    energy_conv: float = 1e-12,
    grad_conv: float = 1e-9,
    jk: str = "dense",
    auxbasis: BasisSet | str | None = None,
    memory_budget_gb: float | None = None,
    frozen_core: int | str | None = None,
    energy: str = "quadrature",
    quad_points: int | None = None,
    gdf_omega: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> KpointCorrelationResult:
    """k-point RHF + k-dRPA. energy "quadrature" (default) | "plasmon" |
    "second-order"; quad_points only with "quadrature".

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

@overload
def run_rhf(
    mol: Molecule,
    basis_set: BasisSet,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    k_builder: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    guess: str | None = None,
    diis: str | None = None,
    smearing_sigma: float | None = None,
    soscf: bool | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    memory_budget_gb: float | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    stability_descent: bool | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    aurora: bool | None = None,
    trah_trigger: float | None = None,
    symmetry: Literal[False] = False,
    irrep_nelec: None = None,
    fock_hook: FockHook | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    ri_j_precision: str | None = None,
    dm0: NDArray[np.float64] | None = None,
    with_gradient: bool = False,
    eri: Literal["auto", "direct", "incore"] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    fock_hook_grad: FockHookGrad | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    df_guess: bool | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
) -> RhfResult:
    """Closed-shell Restricted Hartree-Fock.

    relativistic="x2c1e" (default None, nonrelativistic) replaces T + V by the
    spin-free X2C-1e core Hamiltonian (PySCF sfx2c1e(); decoupled in the
    uncontracted basis, c = 137.036). Same kwarg on run_uhf, run_rohf,
    run_dft/run_ksdft, run_uks and run_roks. Energies only: with_gradient=True,
    run_optimize(scf_relativistic=) and run_frequencies(scf_relativistic=)
    raise, as does an ECP atom. Two-electron and property operators stay
    nonrelativistic; the certificate records "x2c1e" and is Ungraded.

    gc_rotation="auto" | "rot1" | "off" (default None: FERRIC_GC_ROTATE, then
    "auto"; the CLI's [scf] gc_rotation) chooses the internal contraction
    rotation of generally contracted bases (cc-pVXZ, ANO) in the exact
    four-centre J/K builds: the SCF, its in-core ERI store, the Newton,
    stability and response builds on the same geometry, and with
    with_gradient=True the gradient's four-centre derivative integrals.
    "auto" runs both stages, "rot1" the first only, "off" the unrotated
    builds bit for bit; the spelling is exact (lowercase).
    It changes energies at the screening-noise level (~1e-11 Ha), never the
    AO basis; a basis with nothing to rotate (def2, Pople, STO-3G) is
    unaffected. Same kwarg on run_uhf, run_rohf, run_dft, run_uks and
    run_roks (not run_ksdft); any other value raises ValueError.

    gc_kernel="auto" | "off" (default None: FERRIC_GC_KERNEL, then "auto"; the
    CLI's [scf] gc_kernel) lets the rotated direct J/K walk take its (ss|ss)
    and (ss|sp) quartets from a shared-primitive kernel: each group of
    columns sharing primitives is evaluated once per group quartet from one
    pass over the union primitives instead of one libint call per column
    quartet. It runs only where the rotation is active (gc_rotation not
    "off", a generally contracted basis) with the pair J/K digest, in the
    SCF's closed- and open-shell direct builds; "off" is the libint walk bit
    for bit. Energies move by about 1e-12 Ha. Same kwarg on run_uhf,
    run_rohf, run_dft, run_uks and run_roks; any other value raises
    ValueError.

    ri_k_local=None | float (default None: FERRIC_RI_K_LOCAL, then off; the
    CLI's [scf] ri_k_local) turns on local RI-K with that tolerance in
    Hartree, in (0, 1e-2]: the pair-major RI-K (HF, global and
    range-separated hybrids; the last on one MPI rank) builds K from the
    pivoted Cholesky factor of the density, and each build holds a
    rigorous bound of ri_k_local on its exchange-energy error, else runs the
    dense K. With it and the variable unset, K is the dense route's bit for
    bit. No effect without RI-K. Same kwarg on
    run_uhf, run_rohf, run_dft, run_uks and run_roks; a value outside the
    range raises ValueError.

    ri_k_local_aux=True (default None: FERRIC_RI_K_LOCAL_AUX, then off; the
    CLI's [scf] ri_k_local_aux), with ri_k_local set, also fits each group of
    density vectors with nearby auxiliary functions only, at every size
    (slower than the global fit on a compact molecule). Half of ri_k_local then bounds the
    truncation of the density and half is held against a measured estimate of
    the fit's loss, not a proven bound. Same kwarg on run_uhf, run_rohf,
    run_dft, run_uks, run_roks and run_ksdft; True without a tolerance raises
    ValueError. Gradients use the global fit.

    df_guess=None | True | False (the CLI's [scf] df_guess) runs a
    density-fitted SCF on def2-universal-jkfit first and starts the exact SCF
    from its density (Psi4's DF_SCF_GUESS): a fitted iteration costs a few
    percent of an exact four-centre one, so the exact stage needs fewer
    builds; the reported energy and orbitals are the exact stage's. None
    (default) runs it when it applies: some J or K build is four-centre
    (run_rhf's default, or LinK), the JK-fit set covers every element, and
    there is no dm0, guess_basis, guess="hcore", MOM, symmetry=True or
    fock_hook; with_gradient=True differentiates the converged exact stage,
    so it follows the same rule. True raises ValueError where it does not
    apply; False never runs it. result.df_guess says what
    ran and why; result.iterations counts the exact stage only. Same kwarg on
    run_dft (whose default fitted J/K leaves it off). Open-shell run_uhf /
    run_rohf have no pre-stage.

    with_gradient=True (default False) also returns the analytic nuclear
    gradient of the reported energy in result.gradient() (natoms x 3,
    Hartree/Bohr). It differentiates the SCF the run built: exact or
    density-fitted J/K, COSX exchange (the final-grid pass is dropped, so
    energy and gradient share the SCF grid), point charges / smeared charges
    / external field and IEF-PCM solvent. An unconverged SCF raises
    RuntimeError, and so do occupations smearing_sigma leaves fractional.
    ValueError before the SCF: symmetry=True / irrep_nelec, a fock_hook
    without fock_hook_grad, and the COSX setups the gradient cannot
    differentiate. Ghost atoms raise RuntimeError.

    fock_hook_grad=grad (with fock_hook and with_gradient=True; otherwise
    ValueError): grad(D, mol) returns the hook's EXPLICIT nuclear derivative
    dE_hook/dR at fixed AO density D (the converged total density), shape
    (natoms, 3), Hartree/Bohr; mol is the Molecule being differentiated. The
    gradient is the analytic gradient of the hooked SCF plus this term. The
    hook's Pulay term is already in it (the energy-weighted density comes
    from the hooked orbitals), so grad must NOT include it, nor any change of
    D with geometry. It MUST include every dependence of E_hook on the atom
    positions at fixed D: integrals over AOs centred on the atoms (for
    V = lam * hcore, lam * AoIntegrals.grad_hcore(D)), operator centres on
    atoms, classical terms. A hook that depends on D only has grad = zeros.
    Derivation: `book/src/07-hartree-fock/06-fock-hooks.md#fock-hooks-equations`.

    symmetry=True (default False; False is byte-identical to before): detect
    the highest Abelian point group, symmetrize and reorient the geometry, and
    block the Fock diagonalization by irrep. Returns a SymmetricRhfResult (NOT
    an RhfResult) whose energy belongs to the SYMMETRIZED geometry (shift in
    max_symmetrization_shift, <= 1e-4 Bohr) and which has no density/MO
    matrices (they would be in the rotated frame; those accessors raise
    NotImplementedError). irrep_nelec={"A1": 4, "B2": 2}: pin electrons per
    irrep (even counts; requires symmetry=True, else ValueError). Closed-shell
    HF only: solvent, point_charges/external_field/smeared_charges, cosx,
    stability_descent, soscf, aurora/trah_trigger and the like raise ValueError.
    The blocked SCF is one plain solve: no convergence-ladder escalation.

    fock_hook=hook adds one density-dependent term: hook(D) is called with the
    TOTAL density every iteration and returns (E, V); V is added to the Fock
    matrix and E to the energy (outside the 1/2 Tr[D(h+F)] trace, like E_xc),
    so the result is variational when V = dE/dD. An exception raised by the
    hook propagates unchanged. soscf, stability_descent, symmetry, aurora and
    trah_trigger raise ValueError with a hook (their Hessians or blocked solve
    do not see it). V must be symmetric to round-off: max |V - V^T| at most
    4 n eps ||V||_F (n = nao); the driver then uses (V + V^T)/2. A larger
    asymmetry raises ValueError. Round-off in E grows with ||V||: an
    energy_conv below it does not converge (site/src/using/python.md,
    "Fock hooks and starting densities").

    dm0: starting density, the total closed-shell AO density (nao, nao) of
    this molecule (for example a previous run's ``density()``). The first Fock
    matrix is built from it. It must be finite, symmetric within the bound
    above and hold the system's electrons: |tr(D S) - N| at most
    n^2 eps sum|D_ij S_ij|; otherwise ValueError. Combining it with guess or
    guess_basis raises ValueError.

    SCF controls (defaults): max_iter 200 (the iteration cap, the Rust RhfConfig default; reaching it returns
    converged=False and emits a RuntimeWarning naming the unmet criteria),
    density_conv 1e-6 (RMS density change; the max element is gated at 10x this),
    energy_conv 1e-3 (|dE| per iteration, a loose sanity bound; a user-set value
    below the estimated noise floor of dE for the system emits one RuntimeWarning
    before the SCF starts and changes nothing else), diis_size 8.
    The result's exit_reason / final_dp_rms / final_dp_max / final_de /
    unmet_criteria / convergence_summary say where the SCF stopped.

    cosx_grid / cosx_final_pass / cosx_final_grid / cosx_overlap_fit: COSX
    knobs, read with ``k_builder="cosx"`` (any of them with another
    ``k_builder`` raises ValueError), except under
    ``rsh_lr_exchange="cosx"``: that route reads ``cosx_grid`` and
    ``cosx_overlap_fit`` for its long-range band without
    ``k_builder="cosx"``, and refuses ``cosx_final_pass`` /
    ``cosx_final_grid`` (the band has no final-grid pass) whatever
    ``k_builder`` says. A grid is ``(radial, angular)`` or
    ``(radial, angular, prune)`` with prune ``"none"`` / ``"sgx"`` /
    ``"nwchem"``. With ``k_builder="cosx"`` the default is the pruned sgx
    (35, 194) SCF grid plus one final pass on the sgx (50, 434) grid; the
    long-range band uses the same SCF grid and no final pass.
    stability_descent: when True, check internal (singlet) stability and, at a
    saddle of the orbital Hessian, follow the downhill eigenvector and
    re-converge, keeping the lowest state. Default False.

    stability_max_iter / stability_max_subspace: iterations (default 100) and
    vectors held (default 40, at least 4) of that check's eigensolve. One that
    reaches them without confirming its lowest eigenvalue goes on once with
    twice the iterations and, if the memory budget holds it, twice the subspace;
    only then is the check INDETERMINATE. ValueError without
    stability_descent=True.

    df_j_aux / df_k_aux: an aux basis name selects RI-J / RI-K; "" / "exact" /
    "none" / "off" / "conventional" select conventional four-centre integrals
    (the same spellings run_dft accepts, also for run_uhf / run_rohf).

    ri_j_precision: storage of the RI-J three-index tensor, "f64" (the default,
    whatever the task, the functional, the size or the memory) or "f32" (half the
    memory, f64 accumulation; only when named, and then at every size); any other
    value raises ValueError, and it is ignored without RI-J. An explicit value is
    honoured on every RI-JK tensor layout and MPI rank count. The same setting is ``ri_j_precision`` on run_uhf / run_rohf /
    run_dft / run_ksdft / run_qmmm and ``scf_ri_j_precision`` on drivers with
    more than one iterative stage (run_cdft, run_frequencies, the MP2 family,
    GW, TDDFT, ...). Gradients, Hessians, optimisation and frequencies follow
    the SCF's value; ``result.ri_j_precision`` and the certificate's ``ri-j``
    entry say what was used and why. The f32 energy surface jitters between
    nearby geometries: do not name it for geometry work.

    ri_k_precision: storage of the RI-K (DF-K) V^{-1/2}-dressed three-index
    tensor, "f64" (default) or "f32" (strict). Both hold
    the packed lower triangle and contract K in f64; "f64" gives K bit-for-bit
    the former square f64 tensor, "f32" rounds each stored element once (a
    quarter of the square tensor's memory). Also accepted by run_uhf,
    run_rohf, run_dft and run_ksdft, and as ``scf_ri_k_precision`` by run_cdft and
    run_frequencies. Ignored
    without RI-K.

    solvent: IEF-PCM implicit solvation, as a dielectric constant (> 1.0) or a
    solvent name (water, dmso, methanol, ethanol, acetone, dichloromethane,
    thf, chloroform, toluene, hexane). None = vacuum.
    pcm_lebedev_order: tesserae per atomic sphere (a Lebedev order with
        positive weights: any `grid_angular` order except 74, 230, 266).

    smeared_charges: list of (q, x, y, z, width) Gaussian-smeared classical
    charges (Bohr / Hartree atomic units).

    guess_basis / guess_projection: Q-Chem-style BASIS2 guess (also on
    run_uhf, run_rohf, run_dft, run_ksdft). guess_basis names a bundled basis;
    the same SCF (method, functional, charge, multiplicity, settings) is
    converged in it first and projected into basis_set as the starting point.
    guess_projection is "fock" (default; Q-Chem FOPPROJECTION: build the
    target Fock at the projected density and diagonalise) or "overlap"
    (OVPROJECTION: S_bb^-1 S_bs C, re-orthonormalised). Unknown names, a
    projection without a basis, or symmetry=True raise ValueError. A
    secondary SCF that does not converge does not raise: the target starts
    from its default guess, a warning is printed, and the report says
    converged=False. With guess_basis set, guess= ("minao"/"sad"/"hcore")
    selects the SECONDARY SCF's starting point only. The guess can change
    which SCF state the target converges to. The result's guess_basis
    property reports the secondary SCF's iterations, energy and convergence.
    """
    ...

@overload
def run_rhf(
    mol: Molecule,
    basis_set: BasisSet,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    k_builder: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    guess: str | None = None,
    diis: str | None = None,
    smearing_sigma: float | None = None,
    soscf: bool | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    memory_budget_gb: float | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    stability_descent: bool | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    aurora: bool | None = None,
    trah_trigger: float | None = None,
    *,
    symmetry: Literal[True],
    irrep_nelec: dict[str, int] | None = None,
    fock_hook: None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    ri_j_precision: str | None = None,
    dm0: None = None,
    with_gradient: Literal[False] = False,
    eri: Literal["auto", "direct", "incore"] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    fock_hook_grad: None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    df_guess: Literal[False] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
) -> SymmetricRhfResult:
    """Closed-shell RHF on the symmetrized geometry (symmetry=True)."""
    ...

def run_uhf(
    mol: Molecule,
    basis_set: BasisSet,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    k_builder: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    guess: str | None = None,
    stability_descent: bool | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    trah_trigger: float | None = None,
    fock_hook: SpinFockHook | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    ri_j_precision: str | None = None,
    dm0: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    with_gradient: bool = False,
    mom_reference: Literal["previous", "initial"] | None = None,
    eri: Literal["auto", "direct", "incore"] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    fock_hook_grad: SpinFockHookGrad | None = None,
    soscf: bool | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
) -> UhfResult:
    """Unrestricted Hartree-Fock (open-shell). with_gradient=True: the
    analytic gradient in result.gradient() under run_rhf's rules (a
    fock_hook needs fock_hook_grad; MOM and stability_descent states are
    differentiated). fock_hook_grad=grad: as for run_rhf, called as
    grad(D_a, D_b, mol) with the converged per-spin densities.
    fock_hook=hook adds one
    density-dependent term: hook(D_a, D_b) gets the per-spin densities every
    iteration and returns (E, V_a, V_b); V_s is added to F_s and E to the
    energy, so the result is variational when V_s = dE/dD_s. The exception
    and refusal rules are run_rhf's (stability_descent and trah_trigger raise
    ValueError with a hook). Note: the exit report (final_* residuals, unmet_criteria, non-convergence RuntimeWarning) is RHF-only today; non-convergence raises. A user-set energy_conv below the estimated (rounding-level) noise floor of dE emits one RuntimeWarning before the SCF starts; with a fock_hook, one more after it when the hook's term eps * sum|D_s*V_s| puts energy_conv below the floor.

    dm0: starting densities, a pair (D_alpha, D_beta) of AO matrices
    (nao, nao), such as a previous run's (density_alpha(), density_beta()).
    Each spin starts from the natural orbitals of its density, so the first
    iteration runs at (D_alpha, D_beta) when each is idempotent (a converged
    density) and at its aufbau projection otherwise. Each D_s must be finite,
    symmetric to round-off and hold the spin's electron count,
    |tr(D_s S) - N_s| <= n^2 eps sum|D_s*S|; a closed-shell total density D
    is passed as (D / 2, D / 2). A closed shell (N_alpha = N_beta) has its
    beta HOMO and LUMO turned by 0.1 rad, as from any start. dm0 with guess=
    or guess_basis= raises ValueError.

    mom_reference: "previous" (default): MOM, armed by mom_after_iter > 0,
    compares each iteration's orbitals with the previous iteration's occupied
    set. "initial": it compares them with the STARTING occupied orbitals (the
    first N_s natural orbitals of dm0, or the guess's), held fixed and applied
    from the first iteration, as PySCF's scf.addons.mom_occ does. This holds
    a non-aufbau start, such as a core hole, that aufbau would refill on the
    first iteration. With mom_after_iter > 0 or stability_descent=True it
    raises ValueError.


    cosx_grid / cosx_final_pass / cosx_final_grid / cosx_overlap_fit: COSX
    knobs, read only with ``k_builder="cosx"`` (any of them with another
    ``k_builder`` raises ValueError). A grid is ``(radial, angular)`` or
    ``(radial, angular, prune)`` with prune ``"none"`` / ``"sgx"`` /
    ``"nwchem"``. The default is the pruned sgx (35, 194) SCF grid plus one
    final pass on the sgx (50, 434) grid.
    ``guess`` is ``"minao"`` (default; ``"sad"`` is an alias) or ``"hcore"``. ``stability_descent=True``
    checks internal stability and follows a downhill orbital-Hessian mode off a
    saddle (e.g. O2 triplet/STO-3G, whose default-guess solution is a saddle
    1.33 mHa above the UHF minimum). stability_max_iter and
    stability_max_subspace limit its eigensolve, as in run_rhf.

    soscf, smeared_charges, solvent, pcm_lebedev_order: as for run_rhf
    (solve_uhf honours them; with_gradient=True includes the smeared-charge
    and IEF-PCM terms). Not offered (solve_uhf cannot honour them): diis,
    smearing_sigma, aurora (closed-shell solver only) and symmetry (the
    blocked open-shell solve has no Python result type yet).
    """
    ...

def run_rohf(
    mol: Molecule,
    basis_set: BasisSet,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    k_builder: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    fock_hook: SpinFockHook | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    ri_j_precision: str | None = None,
    dm0: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    with_gradient: bool = False,
    eri: Literal["auto", "direct", "incore"] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    fock_hook_grad: SpinFockHookGrad | None = None,
    guess: str | None = None,
    soscf: bool | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
) -> UhfResult:
    """Restricted Open-Shell Hartree-Fock. with_gradient=True: the analytic
    gradient in result.gradient() under run_rhf's rules (a fock_hook needs
    fock_hook_grad, called as for run_uhf; the ROHF energy-weighted density
    is built from the hooked spin Fock matrices). fock_hook: as for run_uhf; V_a and
    V_b enter before the Roothaan effective-Fock combination. Note: the exit report (final_* residuals, unmet_criteria, non-convergence RuntimeWarning) is RHF-only today. A user-set energy_conv below the estimated (rounding-level) noise floor of dE emits one RuntimeWarning before the SCF starts; with a fock_hook, one more after it as for run_uhf.

    dm0: a pair (D_alpha, D_beta) with run_uhf's checks. The start is one MO
    set: the doubly occupied orbitals are the leading natural orbitals of
    D_beta, the singly occupied ones those of D_alpha in the rest of the
    space, so a converged ROHF pair is reproduced on the first iteration.
    dm0 with guess= or guess_basis= raises ValueError.

    guess, soscf, smeared_charges, solvent, pcm_lebedev_order and the cosx_*
    knobs: as for run_uhf (solve_rohf honours them; soscf is the ROHF Newton
    step, with_gradient=True includes the smeared-charge and IEF-PCM terms).
    solve_rohf has no COSX final-grid pass: the default one is skipped (the
    energy is the SCF-grid energy), and an explicit cosx_final_pass=True or
    cosx_final_grid raises RuntimeError at the solve. Not offered (solve_rohf cannot
    honour them): stability_descent (no ROHF stability analysis), trah_trigger
    (no ROHF TRAH step), mom_reference ("initial" is UHF/UKS only), diis,
    smearing_sigma, aurora and symmetry."""
    ...

def run_uks(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str,
    k_builder: str | None = None,
    with_gradient: bool = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    ri_j_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    grid_weight_cut: float | None = None,
    guess: str | None = None,
    dm0: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    eri: Literal["auto", "direct", "incore"] | None = None,
    soscf: bool | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    stability_descent: bool | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    trah_trigger: float | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    mom_reference: Literal["previous", "initial"] | None = None,
    fock_hook: SpinFockHook | None = None,
    fock_hook_grad: SpinFockHookGrad | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
) -> UhfResult:
    """Unrestricted Kohn-Sham (open-shell DFT): solve_uhf with RhfConfig.xc set,
    the route the CLI takes for kind="ksdft" on an open-shell molecule.

    `functional` is required (no silent LDA default). alpha/beta electron counts
    come from the molecule's charge and multiplicity; a singlet is allowed and
    equals RKS. Returns run_uhf's UhfResult (per-spin densities, orbital
    energies, MO coefficients, occupations, certificate). with_gradient=True:
    the analytic UKS gradient in result.gradient() (ks_gradient_uks), at the
    RI-J precision f64 unless ri_j_precision says otherwise, as for run_dft.

    The SCF settings are run_dft's: exact four-centre J and K unless df_j_aux /
    df_k_aux name a fitting set or k_builder a builder, the production
    Becke-Lebedev grid unless grid_* say otherwise, run_rhf's convergence
    defaults. Range-separated hybrids and meta-GGAs run (energy and gradient); the
    gradient, VV10 (wB97X-V) included, agrees with finite differences of the
    energy to ~2e-7 Ha/Bohr (NH2/6-31G).
    dm0 is a pair (D_alpha, D_beta) with run_uhf's checks; guess is
    "minao" (default) or "hcore". run_dft raises for multiplicity > 1.

    The keywords after relativistic are run_uhf's, with its meaning (solve_uhf
    honours them with a functional too): diis_size, integral_thresh, eri,
    soscf (range-separated hybrids stay on DIIS), smeared_charges, solvent /
    pcm_lebedev_order (IEF-PCM, with its gradient), stability_descent (the UKS
    stability analysis; a functional it cannot analyse is skipped with a
    printed reason) with stability_max_iter / stability_max_subspace, the cosx_* knobs (with k_builder="cosx"), trah_trigger
    (not for meta-GGAs or range-separated hybrids), guess_basis /
    guess_projection, mom_reference and fock_hook / fock_hook_grad. Not
    offered: diis, smearing_sigma, aurora (closed-shell solver only), symmetry
    (the blocked open-shell solve has no Python result type yet) and
    dispersion (UhfResult has no dispersion fields)."""
    ...

def run_roks(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str,
    k_builder: str | None = None,
    with_gradient: bool = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    ri_j_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    grid_weight_cut: float | None = None,
    dm0: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    eri: Literal["auto", "direct", "incore"] | None = None,
    guess: str | None = None,
    soscf: bool | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    fock_hook: SpinFockHook | None = None,
    fock_hook_grad: SpinFockHookGrad | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
) -> UhfResult:
    """Restricted open-shell Kohn-Sham: solve_rohf with RhfConfig.xc set, the
    route the CLI takes for kind="rohf" with [dft] functional.

    One set of spin-pure MOs: multiplicity - 1 singly occupied orbitals, the
    rest doubly occupied (run_rohf's occupations and Guest-Saunders coupling).
    Settings, result, gradient (ks_gradient_roks) and exclusions as for
    run_uks; guess= ("minao" default, or "hcore") comes after relativistic
    here. dm0 is run_rohf's pair. As in run_rohf, an explicit
    cosx_final_pass=True or cosx_final_grid raises RuntimeError at the solve
    (no ROHF/ROKS COSX final-grid pass), and solve_rohf has no TRAH step,
    no stability analysis and no mom_reference="initial", so trah_trigger,
    stability_descent and mom_reference are not offered."""
    ...

def run_cdft(
    mol: Molecule,
    basis_set: BasisSet,
    constraints: list[CdftConstraint],
    functional: str | None = None,
    lambda_tol: float | None = None,
    max_outer: int | None = None,
    stability_descent: bool | None = None,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    k_builder: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    scf_ri_k_precision: str | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    guess: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_j_precision: str | None = None,
    scf_ri_k_local: float | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
    grid_prune: str | None = None,
    grid_weight_cut: float | None = None,
    grid_partition: str | None = None,
) -> CdftResult:
    """Constrained UHF/UKS (Wu-Van Voorhis cDFT) with Becke fragment populations.

    ``functional`` None or ``"HF"`` = UHF (the validated path); any other name = UKS.
    ``lambda_tol`` (default 1e-5 electrons) and ``max_outer`` (default 30) control the
    outer lambda-Newton loop; exceeding ``max_outer`` raises ``RuntimeError``.
    ``stability_descent`` defaults to True (unlike ``run_uhf``): a constrained saddle is
    descended from and the lower constraint-satisfying state kept (skipped for UKS).
    ``stability_max_iter`` / ``stability_max_subspace`` limit its eigensolve, as in
    ``run_rhf`` (``ValueError`` with ``stability_descent=False``).
    The weight grid defaults to a flat 99 x 302, the functional's to its own default;
    any of the ``grid_*`` keywords of ``run_dft`` puts both on the grid they describe there.
    Unset SCF knobs take the Rust ``RhfConfig``
    defaults (``max_iter`` 200); ``df_*_aux`` unset = exact J/K.
    """
    ...

def cdft_coupling(state_a: CdftResult, state_b: CdftResult) -> CdftCouplingResult:
    """Wu-Van Voorhis H_ab between two ``run_cdft`` diabats.

    Each state must carry exactly one ``kind="charge"`` constraint, be ``converged``,
    and come from the same molecule/geometry/basis/charge/multiplicity; otherwise
    ``ValueError``. Identical states (|S_ab| -> 1) also raise.
    """
    ...

def run_optimize(
    mol: Molecule,
    basis_name: str,
    max_steps: int | None = None,
    e_conv: float | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    scf_warm_start: bool | None = None,
    method: str = "scf",
    reference: str | None = None,
    xc: str | None = None,
    dispersion: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    scf_ri_j_precision: str | None = None,
    scf_ri_k_precision: str | None = None,
    auxbasis: str | None = None,
    frozen_core: int | str | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    memory_budget_gb: float | None = None,
    oo_max_iter: int | None = None,
    oo_grad_conv: float | None = None,
    c_os: float | None = None,
    c_ss: float | None = None,
    scf_eri: Literal["auto", "direct", "incore"] | None = None,
    scf_relativistic: Literal["x2c1e"] | None = None,
    fock_hook: Callable[..., tuple[Any, ...]] | None = None,
    fock_hook_grad: Callable[..., NDArray[np.float64]] | None = None,
    coordinates: Literal["cartesian", "internal"] | None = None,
    rpa_gradient: Literal["fd", "analytic"] | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    trunc_thresh: float | None = None,
    omega: float | None = None,
    initial_hessian: Literal["simple", "lindh"] | None = None,
    trust_update: Literal["fixed", "ratio"] | None = None,
    att_operator: Literal["erfc", "terfc"] | None = None,
    r0: float | None = None,
    r0_bonded: float | None = None,
    r0_nonbonded: float | None = None,
    resume: str | None = None,
    scf_ri_k_local: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
    g_max_thresh: float | None = None,
    g_rms_thresh: float | None = None,
    trust_radius: float | None = None,
) -> OptimizeResult:
    """Geometry optimization on any surface with an analytic or finite-difference gradient.

    `resume="path"` keeps the optimizer state (geometry, gradient, inverse-Hessian
    estimate, trust radius, step count) in that file after every step and continues
    from it when it exists. A file written by another call (method, basis, SCF
    settings, search settings, other kwargs, starting geometry) or another build
    raises; `max_steps`, `e_conv`, `g_max_thresh` and `g_rms_thresh` may change. With `scf_warm_start=False` the
    resumed run repeats the uninterrupted one bit for bit; with the warm start (the
    default) the first SCF after a resume starts from the default guess, so the path
    agrees to the SCF convergence level. Not with `fock_hook`.

    The search has converged when the last energy change is below `e_conv` (1e-6 Ha), the
    largest gradient component below `g_max_thresh` (4.5e-4 Ha/Bohr) and the RMS gradient
    below `g_rms_thresh` (3e-4 Ha/Bohr); `max_steps` is 100. `trust_radius` (0.1 Bohr) is
    the starting step limit. The defaults are the CLI's `[optimize]` ones; a value that is
    not finite and positive raises.

    `method` picks the surface:

    - "scf" (default): HF, or Kohn-Sham with `xc`. `reference` is "rhf", "uhf" or
      "rohf" (with `xc`: RKS, UKS, ROKS); unset, "rhf" for a singlet and "uhf" for an
      open-shell molecule. `dispersion` (needs `xc`; "d3bj", "d3(bj)", "d3bj(<name>)",
      "mbd", "mbd(<name>)" as in `run_dft`) optimizes KS + dispersion, energy and
      gradient from one set of parameters. `df_j_aux` / `df_k_aux` density-fit J / K as
      in `run_frequencies` (unset: exact four-centre J/K for HF; with `xc`,
      RI-J/RI-K on def2-universal-jkfit for RKS, UKS and ROKS as in the CLI);
      `scf_ri_j_precision` (unset: "f64") / `scf_ri_k_precision`.
    - "rimp2": RI-MP2 (analytic Z-vector gradient): RHF + RI-MP2 on a singlet, UHF +
      unrestricted RI-MP2 on an open-shell molecule or with `reference="uhf"`
      (`reference="rohf"` raises: the gradient needs a UHF reference). `auxbasis` names the
      RI basis (unset: the set matched to the orbital basis); `scf_jk` "rijk" or "exact" on `jk_auxbasis`.
      Unset, `scf_jk` resolves as the CLI's omitted `[scf] jk`: "rijk" on the JK-fit
      set matched to the orbital basis (cc-pvtz-jkfit for cc-pVDZ / cc-pVTZ,
      def2-universal-jkfit for a basis without one); `jk_auxbasis` without `scf_jk`
      raises. The RI-JK gradient checks its declared peak memory against
      `memory_budget_gb` (unset: the auto-detected budget) before the reference SCF
      and raises with the breakdown when it does not fit. `frozen_core`,
      `memory_budget_gb` as in `run_rimp2`. The gradient driver solves its reference
      RHF / UHF at density_conv 1e-9, so the `scf_*` convergence kwargs raise.
    - "oo-rimp2": closed-shell OO-RI-MP2 (zero-response gradient at converged orbitals).
      `auxbasis` as there; `scf_jk` "rijk" or "exact" with the default of "rimp2"
      (four-centre when `scf_eri` is set) on `jk_auxbasis`, whose fitted J/K the
      orbital steps and the gradient reuse (RI-J stored in f64);
      `frozen_core` must be 0; `oo_max_iter` / `oo_grad_conv` control the orbital loop, the `scf_*` kwargs its starting RHF. An
      orbital optimization that does not converge at some geometry raises.
    - "scs-mp2": SCS-MP2, E_HF + c_os E_os + c_ss E_ss (analytic Z-vector gradient of
      that energy), on an RHF for a singlet or a UHF for an open shell (the reference
      follows the multiplicity; reference="uhf" on a singlet and "rohf" raise). `c_os` / `c_ss` default to 6/5 and 1/3 as in
      `run_scs_mp2`; the other kwargs as for "rimp2".
    - "att-rimp2": attenuated RI-MP2, E_HF + E_c[erfc(ωr)/r] on a Coulomb RHF, or on a
      Coulomb UHF for an open shell (reference="uhf", the default at multiplicity > 1;
      reference="rohf" raises as for "rimp2"), with the analytic Z-vector gradient of
      the `run_attenuated_rimp2` energy. `omega` in Å⁻¹ (default 0.420; it raises for
      every other method); the other kwargs as for "rimp2". `att_operator="terfc"`
      replaces erfc with terfc(r; r0)/r, the `run_terfc_rimp2` energy on an RHF or UHF:
      `r0` in Å (default: the basis default of `run_terfc_rimp2`), and `omega` raises.
      `att_operator` and `r0` raise for every other method.
    - "scs-mp2-2terfc": SCS-MP2(2terfc), the `run_scs_mp2_2terfc` energy
      E_HF + c_os E_OS[terfc r0(1)] + c_ss (E_SS[terfc r0(2)] - E_SS[terfc r0(1)]), on a
      Coulomb RHF for a singlet or a Coulomb UHF for an open shell (the reference follows
      the multiplicity; reference="uhf" on a singlet and "rohf" raise). `r0_bonded` /
      `r0_nonbonded` in Å and `c_os` / `c_ss` with the defaults and basis rules of
      `run_scs_mp2_2terfc`; the other kwargs as for "rimp2". `r0_bonded` and
      `r0_nonbonded` raise for every other method.
    - "rpa": closed-shell RHF + RI-dRPA (Coulomb) with every mode kept. "pdep-rpa" is
      the same route and also reads `trunc_thresh`: the CLI's `[rpa]` optimize
      route. `auxbasis` as for "rimp2"; `frozen_core`, `memory_budget_gb`, `n_quad` and
      `quadrature` as in `run_pdep_rpa` (20 points, "elliptic"). The reference RHF is
      exact four-centre and follows `scf_max_iter`, `scf_energy_conv`,
      `scf_density_conv` (default 1e-9) and `scf_eri`; `scf_jk`, the RI precisions,
      `point_charges` and `external_field` raise. `rpa_gradient` picks the gradient:
      "analytic" is the RI-dRPA Z-vector gradient (full-rank PDEP basis, dense chi0,
      Coulomb only; with a nonzero `trunc_thresh` it raises); "fd" is the 3-point central
      difference of RHF + RPA at h = 5e-4 Bohr (6 N_atoms energies). Unset, the analytic
      gradient runs whenever it applies, and finite differences otherwise, with the reason
      recorded in the certificate's `gradient` entry. `trunc_thresh` unset is 0
      (full rank). `rpa_gradient`, `n_quad`,
      `quadrature` and `trunc_thresh` raise for every other method.

    "rimp2", "scs-mp2", "att-rimp2" and "scs-mp2-2terfc" also run open shells; the other
    correlated methods are closed-shell only. None takes `xc`, `dispersion` or
    `solvent`; any kwarg a method does not read raises ValueError.

    `solvent`, `pcm_lebedev_order` ("scf" only): IEF-PCM implicit solvation, as in
    `run_rhf`. The optimizer follows the analytic IEF-PCM gradient (cavity and
    reaction-field terms), and the certificate lists an `scf pcm` approximation. COSMO has
    no analytic gradient and is refused by the gradient dispatchers. `point_charges` /
    `external_field` work with every method.

    `scf_max_iter`, `scf_energy_conv`, `scf_density_conv`: controls of the SCF run at
    every geometry (names and defaults of `run_rhf`'s `max_iter`, `energy_conv`,
    `density_conv`). For "rimp2", "scs-mp2", "att-rimp2", "scs-mp2-2terfc" and
    "pdep-rpa" the `scf_density_conv` default is 1e-9; a looser value warns, since the
    forces lose accuracy. `max_steps` / `e_conv` are the geometry steps and energy criterion.

    `scf_warm_start` (default True): start each geometry's SCF from the previous
    geometry's converged orbitals, re-orthonormalized in the new overlap, instead of the
    MINAO guess. Falls back to the cold guess on the first step, on a poor orbital overlap
    (large step) and after a failed warm-started SCF. Energies agree with a cold start to
    SCF convergence tolerance, not bitwise; False restores the from-scratch guess.

    `coordinates` (default "cartesian"): the coordinates of the BFGS step, as the CLI's
    `[optimize] coordinates`, for every method. "internal" uses redundant internal
    coordinates (bonds, angles, dihedrals) with a Schlegel initial Hessian; it often
    needs fewer steps on floppy molecules, and falls back to Cartesian with a printed
    warning if the coordinates cannot be built. Any other value raises ValueError. The
    certificate's `optimizer` approximation names the requested coordinates.

    `initial_hessian`, `trust_update`: as the CLI's `[optimize]` keys. "simple" starts
    BFGS from the identity (Cartesian) or the Schlegel diagonal (internal); "lindh" from
    the Lindh (1995) model Hessian. "fixed" keeps the trust radius and accepts every
    step; "ratio" moves the radius with the actual/predicted energy ratio and rejects a
    step that raises the energy. Unset is "lindh" and "ratio"; "simple" with "fixed"
    reproduces the search before these options existed. Any other value raises
    ValueError.

    `fock_hook` / `fock_hook_grad` ("scf" only, both or neither): optimize the
    hooked surface (run_rhf's fock_hook and fock_hook_grad). The geometry moves,
    so both are called with the step's Molecule as their LAST argument:
    closed-shell hook(D, mol) -> (E, V) and grad(D, mol); open-shell
    hook(D_a, D_b, mol) -> (E, V_a, V_b) and grad(D_a, D_b, mol). Each step's SCF
    starts from the default guess (scf_warm_start=True raises); dispersion raises.
    The certificate's reference is the hooked SCF at the returned geometry and
    lists an `scf fock-hook` approximation.

    Each route calls the library driver the CLI's `task = "optimize"` calls for the same
    `method.kind`. The certificate's capability is "optimize:<kind>" (rhf, ksdft, uhf,
    rohf, rimp2, scs-mp2, att-rimp2, oo-rimp2, pdep-rpa).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_optimize_uhf(
    mol: Molecule,
    basis_name: str,
    max_steps: int | None = None,
    e_conv: float | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    scf_warm_start: bool | None = None,
    coordinates: Literal["cartesian", "internal"] | None = None,
    memory_budget_gb: float | None = None,
    scf_ri_k_local: float | None = None,
    g_max_thresh: float | None = None,
    g_rms_thresh: float | None = None,
    trust_radius: float | None = None,
) -> OptimizeResult:
    """Geometry optimization (UHF): `run_optimize(..., reference="uhf")`.

    `solvent`, `pcm_lebedev_order`: IEF-PCM implicit solvation, as in `run_optimize`.

    The spin state comes from the `Molecule`'s multiplicity, as in `run_uhf`.
    `scf_max_iter`, `scf_energy_conv`, `scf_density_conv` control the SCF at every
    geometry, `scf_warm_start` the guess, `coordinates` the step coordinates and
    `e_conv`, `g_max_thresh`, `g_rms_thresh`, `trust_radius` the search, as in
    `run_optimize`.
    """
    ...

def run_xtb_energy_gradient(
    mol: Molecule,
    method: str = "gfn2",
    accuracy: float | None = None,
    scc_max_iter: int | None = None,
    electronic_temp: float | None = None,
) -> tuple[float, list[list[float]]]:
    """GFN-xTB energy (Hartree) and gradient (Hartree/Bohr, one row per atom).

    `method`: "gfn1", "gfn2" (default) or "gfnff". `scc_max_iter` bounds the SCC
    iterations (ignored by GFN-FF); an unconverged SCC raises. Needs a build with
    the `xtb` cargo feature (libxtb); otherwise raises RuntimeError.
    """
    ...

def run_xtb_optimize(
    mol: Molecule,
    method: str = "gfn2",
    max_steps: int | None = None,
    e_conv: float | None = None,
    g_max_thresh: float | None = None,
    g_rms_thresh: float | None = None,
    accuracy: float | None = None,
    scc_max_iter: int | None = None,
    electronic_temp: float | None = None,
) -> OptimizeResult:
    """Geometry optimization on a GFN-xTB surface with the `run_optimize` BFGS driver.

    `max_steps` are geometry steps; `scc_max_iter` bounds the SCC at each geometry
    and an unconverged SCC raises. The certificate is `not graded`. Needs the `xtb`
    cargo feature.
    """
    ...

def run_xtb_frequencies(
    mol: Molecule,
    method: str = "gfn2",
    delta: float | None = None,
    accuracy: float | None = None,
    scc_max_iter: int | None = None,
    electronic_temp: float | None = None,
) -> FrequencyResult:
    """Harmonic frequencies on a GFN-xTB surface (central differences of the xTB
    gradient, `delta` in Bohr, default 5e-3). Input should be an xTB minimum;
    check `.asymmetry`. Needs the `xtb` cargo feature.
    """
    ...

def run_aimd(
    mol: Molecule,
    basis_name: str,
    n_steps: int,
    dt_fs: float = 0.5,
    thermostat: str = "nve",
    temperature_k: float | None = None,
    init_temperature_k: float | None = None,
    tau_fs: float | None = None,
    friction_per_ps: float | None = None,
    seed: int = 0,
    remove_com_motion: bool = True,
    stride: int = 1,
    reference: str | None = None,
    xc: str | None = None,
    dispersion: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_warm_start: bool | None = None,
    masses_amu: Sequence[float] | None = None,
    trajectory_path: str | None = None,
    energies_path: str | None = None,
    memory_budget_gb: float | None = None,
    scf_ri_k_local: float | None = None,
) -> MdResult:
    """Born-Oppenheimer molecular dynamics on the SCF surface (HF, or KS with `xc`).

    `thermostat`: `"nve"` (velocity Verlet), `"berendsen"` (needs `tau_fs` and
    `temperature_k`; equilibration only, not canonical) or `"langevin"` (BAOAB;
    needs `friction_per_ps` and `temperature_k`). A parameter of a thermostat that
    was not chosen raises `ValueError`. Initial velocities are Maxwell-Boltzmann at
    `init_temperature_k` (unset: `temperature_k`; neither: zero) from `seed`,
    rescaled to that temperature exactly. `reference`, `xc`, `dispersion`,
    `df_j_aux`/`df_k_aux` and the `scf_*` kwargs as in `run_optimize`;
    `scf_warm_start` (default True) starts each SCF from the previous step's
    orbitals. `masses_amu` overrides the standard masses (required beyond Z = 54).
    `trajectory_path` / `energies_path` write a multi-frame XYZ (Angstrom) and an
    energy CSV as the run proceeds. The CLI equivalent is `task = "md"`.
    """
    ...

def run_ffmd(
    topology: MmTopology,
    symbols: Sequence[str],
    coords_angstrom: Sequence[Sequence[float]] | NDArray[np.float64],
    n_steps: int,
    dt_fs: float = 1.0,
    thermostat: str = "nve",
    temperature_k: float | None = None,
    init_temperature_k: float | None = None,
    tau_fs: float | None = None,
    friction_per_ps: float | None = None,
    seed: int = 0,
    remove_com_motion: bool = True,
    stride: int = 1,
    masses_amu: Sequence[float] | None = None,
    cutoff_angstrom: float | None = None,
    trajectory_path: str | None = None,
    energies_path: str | None = None,
) -> MdResult:
    """Molecular dynamics on the AMBER-form force field of an `MmTopology`.

    `symbols` and `coords_angstrom` give the atoms in topology order; the masses
    come from the symbols unless `masses_amu` is given (the topology carries none).
    `cutoff_angstrom` switches the nonbonded sum to OpenMM's `CutoffNonPeriodic`
    (reaction-field Coulomb, truncated LJ); unset sums every pair. The MD kwargs
    and the output files as in `run_aimd`. Python only (no CLI task).
    """
    ...

def rotational_symmetry_number(mol: Molecule, tol: float | None = None) -> int:
    """Rotational symmetry number of `mol`: how many proper rotations, the
    identity included, map it onto itself. 1 for HF, 2 for water, 3 for NH3, 12
    for CH4 and benzene; every point group is covered. Atoms count as matched
    within `tol` Bohr (default 0.01). Ghost atoms are ignored.
    `FrequencyResult.thermo` uses it unless given a `symmetry_number`.
    """
    ...

def run_frequencies(
    mol: Molecule,
    basis_name: str,
    reference: str | None = None,
    xc: str | None = None,
    delta: float | None = None,
    multiplicity: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    hessian: str = "auto",
    dispersion: str | None = None,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    scf_ri_k_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_warm_start: bool | None = None,
    scf_ri_j_precision: str | None = None,
    scf_eri: Literal["auto", "direct", "incore"] | None = None,
    scf_relativistic: Literal["x2c1e"] | None = None,
    method: Literal[
        "scf",
        "rpa",
        "pdep-rpa",
        "att-rimp2",
        "rimp2",
        "scs-mp2",
        "oo-rimp2",
        "scs-mp2-2terfc",
    ] = "scf",
    auxbasis: str | None = None,
    frozen_core: int | str | None = None,
    rpa_gradient: Literal["fd", "analytic"] | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    trunc_thresh: float | None = None,
    omega: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    memory_budget_gb: float | None = None,
    oo_max_iter: int | None = None,
    oo_grad_conv: float | None = None,
    c_os: float | None = None,
    c_ss: float | None = None,
    att_operator: Literal["erfc", "terfc"] | None = None,
    r0: float | None = None,
    r0_bonded: float | None = None,
    r0_nonbonded: float | None = None,
    resume: str | None = None,
    scf_ri_k_local: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> FrequencyResult:
    """Harmonic vibrational frequencies.

    `resume="path"` (`method="scf"`, finite-difference Hessians): every completed
    displaced gradient is appended to that file, and a later call with the same
    arguments, geometry, `delta` and build reuses the stored ones, giving a Hessian
    bit-identical to an uninterrupted run. Anything else in the file raises.

    `method="rpa"` (or `"pdep-rpa"`, which also reads `trunc_thresh`): closed-shell RHF + RI-dRPA frequencies, central differences
    (`delta`, `scf_warm_start`) of the RPA nuclear gradient (6 N_atoms gradients,
    `.hessian_source` "finite-difference"). `auxbasis`, `frozen_core`,
    `rpa_gradient`, `n_quad`, `quadrature` and `trunc_thresh` are as in
    `run_optimize(method="pdep-rpa")`, including the default that runs the analytic
    gradient wherever it applies. Every SCF-route kwarg (`reference`, `xc`, `hessian`,
    `dispersion`, `multiplicity`, `point_charges`, `external_field` and
    the density-fitting kwargs) raises; `scf_max_iter`, `scf_energy_conv`,
    `scf_density_conv` and `scf_eri` control the reference RHF. The RPA kwargs raise for `method="scf"`.

    `method="att-rimp2"`: RHF (UHF when the molecule's multiplicity is above 1) + attenuated RI-MP2
    (erfc(omega r)/r correlation) frequencies, central differences of its analytic nuclear gradient
    (`ferric_mp2::att_rimp2_gradient`), as the CLI's `kind = "att-rimp2"`,
    `task = "frequencies"`. `auxbasis` (unset: the RI set matched to the orbital basis), `frozen_core` (default 0), `omega`
    (inverse Angstrom, default 0.420), `scf_jk` ("exact" or "rijk"; unset is RI-JK
    on the matched JK-fit basis, or four-centre with `scf_eri`), `jk_auxbasis` and
    `memory_budget_gb` are as in `run_optimize(method="att-rimp2")`, and so are
    `att_operator` / `r0` (`"terfc"` on an RHF or UHF). The SCF
    controls are as in `run_optimize`; the other SCF-route kwargs raise, `omega`, `att_operator`, `r0`, `scf_jk`, `jk_auxbasis` and
    `memory_budget_gb` raise for the other methods; `reference="rohf"` raises. No IR
    intensities.

    `method="rimp2"`, `"scs-mp2"`, `"oo-rimp2"`, `"scs-mp2-2terfc"`: central differences
    of the analytic nuclear gradient of RHF + RI-MP2, SCS-MP2, orbital-optimized RI-MP2
    and SCS-MP2(2terfc), as the CLI's
    `task = "frequencies"` for those kinds (`ferric_mp2::gradient`,
    `ferric_mp2::optimize::oo_rimp2_energy_gradient`). `auxbasis`, `frozen_core`
    (default 0; must be 0 for `"oo-rimp2"`), `scf_jk`, `jk_auxbasis` and
    `memory_budget_gb` are as in `run_optimize` for the same method, `c_os` / `c_ss`
    (defaults 6/5 and 1/3) read by `"scs-mp2"` and `"scs-mp2-2terfc"` (whose defaults and
    `r0_bonded` / `r0_nonbonded` are those of `run_scs_mp2_2terfc`), `oo_max_iter` /
    `oo_grad_conv` by `"oo-rimp2"` only. `"rimp2"`, `"scs-mp2"` and `"scs-mp2-2terfc"`
    on an open-shell molecule run a UHF reference with the unrestricted gradient (the
    molecule's multiplicity picks it; `reference="rohf"` raises); `"oo-rimp2"` is
    closed shell only. The SCF-route kwargs
    (`xc`, `hessian`, `dispersion`, `multiplicity`, `point_charges`, `external_field`,
    `df_j_aux`, `df_k_aux`) and the other methods' kwargs raise, and so do the SCF
    controls (`scf_max_iter`, `scf_energy_conv`, `scf_density_conv`, `scf_eri`, the RI
    precisions) for `"oo-rimp2"`; the others read them as `run_optimize` does. No IR intensities.

    `scf_max_iter`, `scf_energy_conv`, `scf_density_conv` control every SCF of the run
    (`run_rhf`'s `max_iter`, `energy_conv`, `density_conv`); the bare spellings are
    deprecated aliases that warn. The correlated methods default `scf_density_conv` to
    1e-9 and warn on a looser value.

    `scf_ri_j_precision`: RI-J tensor storage, "f32" or "f64"; unset is "f64" here
    (frequency task: the f32 surface jitters between nearby geometries, which a
    finite-difference Hessian differences), an explicit "f32" is honoured. The
    certificate's `ri-j` entry records which and why.

    `scf_warm_start` (default False, opt-in): a finite-difference Hessian
    starts every displaced SCF from the undisplaced geometry's converged
    orbitals (anchored, never chained). At equal `scf_density_conv` the warm
    Hessian is noisier, so pair it with a ~100x tighter `scf_density_conv`.

    `df_j_aux` / `df_k_aux` density-fit every SCF of the
    run as in `run_rhf`. Unset means exact J/K for HF and, for KS (`xc=`),
    RI-J and RI-K in def2-universal-jkfit for every reference (RKS, UKS,
    ROKS: the CLI's default); pass `"none"` for exact. The analytic RHF/UHF/ROHF Hessian differentiates
    the fitted energy (RI-J, RI-K or both) and `"fd"` differences the fitted
    analytic gradient. RI with point charges / a field takes the
    finite-difference path under "auto" (`"analytic"` raises).

    `hessian="auto"` uses the analytic Hessian for RHF (closed shell) or UHF
    (any multiplicity) with exact J/K, with or without an ECP, or ROHF with
    exact J/K and no ECP or external potential (`point_charges` /
    `external_field` are analytic for RHF and UHF only), and a basis up to f
    functions; for Kohn-Sham (`xc` with `reference="rhf"` or `"uhf"`) the
    `"analytic-moving-grid"` Hessian below wherever it applies; and a finite
    difference of analytic gradients otherwise (ROKS, meta-GGA, VV10,
    range-separated hybrids, external potentials with `xc`, and MBD@rsSCS
    `dispersion`), whatever the system's size. The choice is made before the SCF; an error an analytic path raises after it
    (a non-converged SCF; for ROHF a Fock-consistency failure from a loose
    convergence threshold; a non-converging response, non-positive curvature)
    is raised, not retried with finite differences; `"analytic"` raises if the Hartree-Fock
    analytic Hessian does not apply (it never covers KS); `"fd"` always
    differences gradients. `.hessian_source` says which ran.

    `hessian="analytic-moving-grid"` is
    the analytic RKS or UKS Hessian on the production (moving) grid, Becke
    weight response included: the Hessian of the surface the KS gradient
    differentiates, so it agrees with `"fd"` to the finite-difference error.
    It needs `xc` (LDA/GGA, pure or global hybrid) and `reference="rhf"` or
    `"uhf"`, and raises before the SCF for Hartree-Fock, `"rohf"` (ROKS),
    meta-GGA, VV10, range-separated hybrids, `point_charges` /
    `external_field` and MBD@rsSCS `dispersion`. An ECP is supported (shells
    up to f), as is D3(BJ) `dispersion` (its analytic Hessian is added).

    `max_iter`, `energy_conv`, `density_conv` are the SCF controls of every
    SCF the run does (defaults 200, 1e-3, 1e-6, as in `run_rhf`); a
    finite-difference Hessian's noise floor is the SCF's.

    `point_charges` ((q, x, y, z) in Bohr) and `external_field` embed the QM
    region in an MM field, the same way `run_optimize` does.

    `dispersion` ("d3bj", "d3(bj)", "d3bj(<functional>)", "mbd",
    "mbd(<functional>)", as in `run_dft`) requires `xc` and works on every
    reference (RKS, UKS, ROKS). D3(BJ) depends on the geometry only: wherever
    the run without dispersion would use an analytic Hessian, the Hessian is
    that one plus the analytic D3(BJ) Hessian; otherwise the finite difference
    of the KS + D3(BJ) analytic gradient. MBD@rsSCS follows the density: its
    Hessian is always the finite difference of the KS + MBD analytic gradient,
    so `hessian="analytic"` and `hessian="analytic-moving-grid"` raise with
    it.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

class SaddleResult:
    """A first-order saddle point found by P-RFO."""

    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (same keys as ``RhfResult.certificate``).
        ``capability`` is ``"saddle:<kind>"`` and the grade is ``"ungraded"``: the
        validation page does not grade this entry point. The SCF at the returned geometry (re-solved) is the reference; the P-RFO settings and the Hessian construction are approximations; an unconverged gradient or a result that is not a first-order saddle is a warning."""
        ...

    @property
    def energy(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def steps(self) -> int: ...
    @property
    def n_imaginary(self) -> int: ...
    @property
    def lowest_eigenvalue(self) -> float: ...
    @property
    def hessian_source(self) -> str:
        """`"finite-difference"`, `"analytic"` or (under `hessian="auto"`
        with `xc`) `"analytic-moving-grid"`: which construction produced the
        final-geometry Hessian behind `n_imaginary`."""
        ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def coords(self) -> list[tuple[float, float, float]]:
        """Final-geometry coordinates in Angstrom, matching ``symbols``. Valid
        to inspect even when ``converged`` is false."""
        ...
    @property
    def imaginary_mode(self) -> list[float] | None:
        """The followed mode as a flat 3N Cartesian displacement vector.

        **`None` unless `n_imaginary == 1`.** A gradient-converged point with
        zero or two imaginary modes is not a transition state and has no single
        mode to follow, so there is nothing to return. Check
        `is_transition_state()` before passing this to `run_irc`, which needs a
        real vector -- the typed `| None` is what stops a checker accepting
        `run_irc(mode=result.imaginary_mode)` unguarded.
        """
        ...

    def is_transition_state(self) -> bool:
        """Gradient convergence AND exactly one imaginary mode.

        A method rather than a property on purpose: convergence alone is
        satisfied by every stationary point, so reading `converged` as "this is
        a transition state" is the mistake this guards.
        """
        ...

class IrcBranch:
    """One direction of an intrinsic reaction coordinate walk."""

    @property
    def energy(self) -> float: ...
    @property
    def converged(self) -> bool:
        """True when the walk reached a flat region, NOT that the endpoint is a
        minimum -- confirming that needs a Hessian there."""
        ...
    @property
    def steps(self) -> int: ...
    @property
    def symbols(self) -> list[str]: ...
    @property
    def coords(self) -> list[tuple[float, float, float]]: ...

class IrcResult:
    """Both branches of an IRC, and the barriers they imply."""

    @property
    def saddle_energy(self) -> float: ...
    @property
    def forward(self) -> IrcBranch: ...
    @property
    def reverse(self) -> IrcBranch: ...
    def forward_barrier(self) -> float: ...
    def reverse_barrier(self) -> float: ...
    def both_converged(self) -> bool: ...

def run_saddle(
    mol: Molecule,
    basis_name: str,
    xc: str | None = None,
    multiplicity: int | None = None,
    max_steps: int | None = None,
    trust_radius: float | None = None,
    follow_mode: int | None = None,
    delta: float | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    hessian: str = "fd",
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_warm_start: bool | None = None,
    scf_ri_j_precision: str | None = None,
    memory_budget_gb: float | None = None,
    scf_ri_k_local: float | None = None,
) -> SaddleResult:
    """Partitioned rational function optimization to a first-order saddle.

    Closed-shell references only. Starting with no negative projected Hessian
    eigenvalue is a hard error naming that eigenvalue, rather than a converged
    minimum labelled as a transition state.

    `hessian`: `"fd"` (default) central-differences the analytic gradient and
    honours `delta`; `"analytic"` uses the analytic RHF Hessian and raises when
    it does not apply (KS `xc`, point charges / field, basis too high in
    angular momentum); `"auto"` uses it where it applies (with `xc`, the
    analytic moving-grid Kohn-Sham Hessian of `run_frequencies`) and otherwise
    falls back to FD. `delta=` with `"analytic"` or `"auto"` raises. The result's
    `hessian_source` reports which ran. `scf_max_iter`, `scf_energy_conv`,
    `scf_density_conv` control every SCF of the search (gradients and Hessians).
    `scf_warm_start` (default True) starts each step's SCF from the previous
    step's orbitals; False re-guesses them. The FD Hessians stay cold.
    `scf_ri_j_precision` ("f32" or "f64"; RI-J runs with `xc`): unset is "f64",
    as for every task; an explicit "f32" is honoured.
    """
    ...

def run_irc(
    mol: Molecule,
    basis_name: str,
    mode: list[float],  # NOT `| None`: see SaddleResult.imaginary_mode
    xc: str | None = None,
    multiplicity: int | None = None,
    step: float | None = None,
    max_steps: int | None = None,
    g_max_thresh: float | None = None,
    initial_displacement: float | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_warm_start: bool | None = None,
    scf_ri_j_precision: str | None = None,
    memory_budget_gb: float | None = None,
    scf_ri_k_local: float | None = None,
) -> IrcResult:
    """Follow the intrinsic reaction coordinate both ways from a saddle.

    `mode` is the imaginary-mode VECTOR (3N, e.g. `SaddleResult.imaginary_mode`),
    not an index. Walk it in the SAME field the saddle was found in: a
    gas-phase walk from an embedded saddle descends a different surface.

    `scf_max_iter`, `scf_energy_conv`, `scf_density_conv` control the SCF at every
    point (as in `run_optimize`); an unconverged SCF raises. `scf_warm_start`
    (default True) starts each point's SCF from the previous point's orbitals;
    False re-guesses every SCF. `scf_ri_j_precision` ("f32" or "f64"; RI-J runs
    with `xc`): unset is "f64", as for every task; an explicit "f32" is
    honoured.
    """
    ...

def run_rimp2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    kappa: float | None = None,
    local: str | None = None,
    eps: float | None = None,
    compute_reference: bool | None = None,
    integral_direct: bool | None = None,
    aux_radius: float | None = None,
    virt_radius: float | None = None,
    ao_tail: float | None = None,
    schwarz_skip: float | None = None,
    batch_merge: int | None = None,
    gate_cal: float | str | None = None,
    virt_schwarz_kappa: float | None = None,
    fock_screen: bool | None = None,
    att_operator: str | None = None,
    omega: float | None = None,
    att_r0: float | None = None,
    att_omega: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    virtual_space: str | None = None,
    virtual_tau: float | None = None,
    virtual_tau_loose: float | None = None,
    virtual_solve_radius: float | None = None,
    virtual_boys_tau: float | None = None,
    with_gradient: bool = False,
    scf_eri: Literal["auto", "direct", "incore"] | None = None,
    lambda_boys: float | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    read_reference_other_build: bool = False,
    eri3_pass: str | None = None,
    pair_skip: str | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    cg_energy_target: float | str | None = None,
    scf_df_guess: bool | None = None,
    reference_file: str | None = None,
    orbitals: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    reference_energy: float | None = None,
    scf_ri_k_local: float | None = None,
    mask_certificate: bool | None = None,
    f12_cabs: BasisSet | None = None,
    f12_gamma: float | None = None,
    f12_df_aux: BasisSet | None = None,
    f12_geminal: Literal["slater", "stg-6g"] | None = None,
    reference: str | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
    switch_ratio: float | None = None,
    exact_gate: bool | None = None,
    localization: str | None = None,
) -> RiMp2Result:
    """Resolution-of-identity (density-fitted) MP2. Exact by default.
    `f12_cabs` (a BasisSet, e.g. ``ferric.basis("cc-pvdz-f12-optri")``) adds the
    explicitly correlated MP2-F12 correction (approximation 3C, fixed SP
    amplitudes, exact Slater geminal; the CLI's ``[f12]`` section): the
    complementary basis is built from it, ``f12_gamma`` (Bohr^-1) is the Slater
    exponent (default: the published 0.9 / 1.0 / 1.1 of cc-pvdz-f12 /
    cc-pvtz-f12 / cc-pvqz-f12; any other orbital basis needs it), and
    ``f12_df_aux`` (a BasisSet) density-fits the geminal integrals (robust
    fit); absent they are exact four-index integrals. ``f12_geminal`` is
    ``"slater"`` (default, the exact Slater geminal) or ``"stg-6g"`` (Tew and
    Klopper's six-Gaussian fit of it, the geminal of Psi4 and MPQC; exact
    four-index integrals only, so not with ``f12_df_aux``). The correction is
    included in ``total_energy`` and reported as ``f12_correction`` (doubles
    ``f12_doubles`` plus CABS singles ``f12_singles``);
    ``mp2_corr`` stays the conventional RI-MP2 correlation energy. Closed-shell
    energies on the four-centre reference only: an open shell, ``with_gradient``,
    ``kappa``, ``local=``, a fitted ``scf_jk`` or an ECP basis raise ValueError.
    The certificate grade is capped at Smoke, or at Proven (narrow) for
    ``f12_geminal="stg-6g"`` with exact integrals (water matches Psi4 to 1e-8 Ha).

    with_gradient=True adds the analytic gradient of total_energy
    (result.gradient(), natoms x 3, Hartree/Bohr; Z-vector relaxed density
    plus the RI 3c/2c response), point charges included. Closed-shell exact
    Coulomb RI-MP2 on a four-centre RHF or on scf_jk="rijk" (the SCF,
    Z-vector and two-electron derivative terms then all use the RI-JK fit, so
    the gradient is that of the fitted energy): an open-shell molecule,
    local=, the att_* keys, kappa, scf_jk="rijcosx" or k_builder="cosx" raise
    ValueError. A Z-vector that misses its tolerance raises. The Z-vector
    assumes a stationary RHF, so the gradient error follows scf_density_conv
    (tighten it for finite-difference work).

    RHF reference for a singlet; UHF reference + unrestricted RI-MP2 (UMP2)
    for multiplicity > 1 (`result.reference` says which). `kappa` is
    closed-shell only and raises ValueError on an open-shell molecule.
    `reference="rohf"` (the CLI's `[mp2] reference`; "uhf" is the default)
    runs the open-shell molecule on a ROHF reference: the doubles use each
    spin's semicanonical orbitals, and the singles energy
    sum |f_ia|^2/(e_i - e_a) is `result.e_singles` and part of
    `total_energy`. A ValueError on a singlet, with local= or with
    with_gradient=True.

    `local="amplitude-threshold"` with `eps` (required, no default) runs the
    amplitude-threshold local MP2 (closed-shell; eps=0 reproduces the exact
    RI-MP2); `integral_direct=True` its integral-direct variant with the
    locality maps aux_radius (Bohr; the fitting functions of each occupied fade
    out from there to 1.3 times it), virt_radius (Bohr), ao_tail, schwarz_skip,
    eri3_pass ("aux-major" default, or "batches"), batch_merge (only with
    eri3_pass="batches", default 4 there; larger than 1 with aux-major is a
    ValueError), gate_cal (the pair gate, 40.0 by default; larger keeps more
    pairs, "off" keeps all), virt_schwarz_kappa (which needs
    fock_screen=False; it bounds the plain integral mask only) and pair_skip
    ("auto" default: skip by proof every pair whose retained set is provably
    empty, on for an attenuated operator, off for Coulomb; "on", "off", or
    "audit", which evaluates the bound everywhere and skips nothing; the
    energy is bitwise the same either way). exact_gate=True makes every
    integral that the occupied gate of the smooth cutoff reads; the default
    leaves out rows and columns whose estimated norm is a small part of eps
    (for tests). On both paths
    `fock_screen` (default True) runs the Fock-propagated mask screen,
    kappa = 1; False keeps the plain integral mask. Same rules as the CLI
    `[local]` section: every local kwarg is a ValueError on the exact method,
    and `kappa` a ValueError on the local one. `result.local` is None for the
    exact method, else the local model dict.

    Local runs only: `orbitals=(C, e)` with `reference_energy=E` runs the
    local model on orbitals the caller supplies instead of solving an SCF.
    C is (nbf, k), orthonormal in the AO metric (max |C^T S C - I| <= 1e-8),
    with the lowest nelec/2 columns occupied; e are their energies,
    ascending. They are taken as the canonical orbitals of the Fock matrix
    S C diag(e) C^T S, which the model reads for its denominators and f_oo /
    f_vv coupling, so they must diagonalize the Fock operator meant (e.g. a
    dual-basis or PAO reference). `rhf_energy` is E and `total_energy` E plus
    the correlation; `result.reference` is "supplied" and the certificate's
    reference is an ungraded "supplied-orbitals" entry with a warning that
    ferric did not solve or check that SCF. Each needs the other, both need
    `local=`, and every keyword that configures the skipped SCF (k_builder,
    scf_*, jk_auxbasis, relativistic, with_gradient, the reference-file
    keys) is a ValueError beside them.

    Local runs only: `att_operator="erfc"|"terfc"` runs the local MP2 of the
    attenuated correlation (the SCF stays full Coulomb) with the CLI's `[mp2]`
    keys of the same names: `omega` (1/Angstrom, erfc, default 0.420),
    `att_r0` (Angstrom, terfc, default: the basis-aware table of ``ferric_mp2::terfc_r0``, ValueError for an untabulated basis) and `att_omega` (1/Angstrom,
    terfc only: the decoupled seam sharpness; omitted = the linked
    1/(r0*sqrt(2))). terfc needs the terf tables (``pip install "ferric[terf]"``); with
    `integral_direct=True` it takes the same `schwarz_skip` cut as the other
    operators (`schwarz_skip=0.0` evaluates every triple). These four are a ValueError on the exact
    method (use `run_terfc_rimp2` / `run_attenuated_rimp2` there).

    ``switch_ratio`` (default 2.0, local runs only) is the width of the
    smooth cutoff: elements from ``eps`` on are whole, those up to
    ``eps / switch_ratio`` are dropped. 1.0 is the sharp mask, whose
    energy steps as the atoms move.

    Local runs only: `virtual_space="dense"` (default) or `"local"` selects
    the VV-HV localized-virtual build. `"local"` is the opt-in
    threshold-sparse build, exact as its thresholds go to zero, with
    `virtual_tau` (span-critical, default 1e-9), `virtual_tau_loose`
    (basis-choice, default 1e-6), `virtual_solve_radius` (Bohr, default 30)
    and `virtual_boys_tau` (default 1e-8); the thresholds are a ValueError
    without `virtual_space="local"`. `result.local["virtual_space"]` names the
    build, `["virtual_space_log"]` is the line the run prints, and
    `["virtual_space_local"]` holds the local build's thresholds and sparsity
    counters (None for the dense build).

    Local runs only: `lambda_boys` (Bohr^2/Ha^2, finite and >= 0, default
    10.0) is the weight of sum_i F_ii^2 in the lambda-Boys occupied
    localization, started from the converged Boys orbitals; 0.0 is plain
    Boys. It does not change the eps=0 energy. A ValueError on the exact
    method. `result.local["lambda_boys"]`, `["lambda_boys_sweeps"]` (Jacobi
    sweeps), `["lambda_boys_newton_iters"]`, `["lambda_boys_max_grad"]`,
    `["lambda_boys_newton_step"]` (last Newton step, the predicted distance
    to the maximum in radians) and `["lambda_boys_t_s"]` record it.
    `["boys_maximum_unconfirmed"]` is True when a plain Boys localization
    behind the run (occupieds or valence virtuals) converged to a point that
    could not be confirmed as a maximum: a warning on stderr says why, and the
    orbitals may be less local than they could be.

    Local runs only: `cg_energy_target` (the CLI's `[local]
    cg_energy_target`) is the stopping rule of the amplitude PCG. Omitted
    (the default): a 1e-7 Ha energy target. The solve stops at the relative
    residual that puts the solver-error bound 3*|PJ|^2*relres^2/lambda_min at
    a quarter of the target, never above relres 1e-4, and checks the bound on
    the true residual; `result.local["cg_rtol_source"]` is "energy-bound". A
    float (Hartree, finite and > 0) sets another target. "strict" is the
    earlier rule, bit-identical: relres 1e-6, tightened while the bound
    exceeds 1e-10 Ha (`cg_rtol_source` "strict"). Measured on
    C8-C16 alkanes (cc-pVDZ, eps 1e-4 to 1e-5), the default takes 8-9 PCG
    iterations where "strict" takes 11-13 and moves the energy by at most
    3.4e-9 Ha. A ValueError on the exact method.

    Local in-core runs only: `mask_certificate=True` also computes the
    Hylleraas mask certificate, `result.local["mask_certificate"]` (None
    otherwise): `lower_bound` and `upper_bound` on the error the
    amplitude mask makes, the point estimate `error_estimate` (not a bound),
    the interval `e_corr_interval_lo` / `e_corr_interval_hi` on the
    unmasked correlation energy, `e_corr_corrected` (e_corr minus the
    estimate), the near-set counters and its cost `t_s`. It bounds the mask
    error for the RI integrals solved (so the interval is on the canonical
    RI-MP2 energy), not the RI error; the inequalities hold in exact
    arithmetic and f64 rounding is not included. A certificate that does not
    fit in memory after the solve leaves the energy intact: it is None, and
    `result.local["mask_certificate_not_computed"]` says what was needed and
    what was free (None otherwise). A ValueError with
    `integral_direct=True` and on the exact method.

    `auxbasis` is the RI set of the correlation energy. Omitted, or `None`, it is
    the set matched to the orbital basis (`matched_ri_auxbasis`), or `cc-pvdz-ri`
    with a warning on stderr when none is bundled; every correlated energy
    driver reads it so, except `run_opmp3` and `run_rpax`, where `None` is exact
    integrals.

    `scf_jk` sets how the reference SCF builds J/K: "exact" (default,
    four-centre), "rijk" (RI-J + RI-K) or "rijcosx" (RI-J + COSX K), fitted on
    `jk_auxbasis` (a bundled JK-fit name, default the set matched to the orbital basis;
    never `auxbasis`). The same two kwargs, with the same rules, exist on
    every MP2-family entry point. Strict: an unknown mode, `jk_auxbasis` with
    "exact", or a `k_builder` the mode overrides raise ValueError. Echoed as
    `result.scf_jk` / `result.jk_auxbasis`.

    relativistic="x2c1e" (default None, nonrelativistic): the reference SCF
    uses the spin-free X2C-1e core Hamiltonian, as in run_rhf, and the
    correlation energy is evaluated on its orbitals (the CLI's
    [scf] relativistic for this kind). Energies only (with_gradient=True
    raises ValueError), and an ECP atom raises.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `local="amplitude-threshold"` leaves the core an ECP replaces out of the minimal
    basis that defines its valence virtuals.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.
    ``save_reference="ref.npz"`` writes the converged reference SCF to that
    file (the CLI's ``[scf] save_reference`` checkpoint); ``read_reference``
    reads one instead of solving it, and ``reference_file`` does both (reads
    the file when it exists, else solves the SCF and saves it there; a file
    for another calculation raises and is never overwritten), so a script
    killed in its correlated stage re-runs without re-solving the SCF. A
    read runs no SCF iteration and the
    correlated stage gets the stored orbitals bit for bit (its energy is the
    saving call's reference's, equal to a fresh call's at the same
    thresholds, thread count, ERI route and build). ``run_rimp2``,
    ``run_ccsd`` and ``run_ccsd_t`` share the files: a reference saved by
    ``run_rimp2(scf_jk="exact")`` is read by ``run_ccsd``. A file is read
    only when it is the reference this call would solve (molecule, basis,
    spin, every SCF setting that moves its numbers, this build unless
    ``read_reference_other_build=True``); anything else, a missing or
    corrupted file included, raises ``InputError`` naming why, never a fresh
    SCF. CLI and Python files are not interchangeable. Exact energy only:
    with ``local=`` or ``with_gradient=True`` the two keys raise ValueError.

    scf_df_guess=None | True | False is run_rhf's df_guess on the reference
    SCF this driver solves (the same rule for every correlated driver that
    takes the keyword): None (default) runs the DF-guess pre-stage where it applies (some J or
    K build is four-centre, a closed-shell restricted reference); False
    never runs it; True raises ValueError where it cannot apply (an open
    shell or unrestricted reference, fitted J/K, ...). A gradient is taken
    from the converged reference, so with_gradient=True follows the same
    rule. With read_reference the decision is part of the file's identity.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_oo_rimp2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    max_iter: int | None = None,
    grad_conv: float | None = None,
    level_shift: float | None = None,
    diis_size: int | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    oo_max_iter: int | None = None,
    with_gradient: bool = False,
    scf_eri: Literal["auto", "direct", "incore"] | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
) -> OoRiMp2Result:
    """Orbital-optimized RI-MP2. with_gradient=True adds the analytic
    gradient of total_energy (result.gradient(), natoms x 3, Hartree/Bohr):
    at a converged OO-MP2 point no orbital response is needed, so an
    unconverged loop raises RuntimeError and the error follows grad_conv.
    frozen_core > 0 raises ValueError (the core rotations are not
    optimised).

    An open-shell molecule (multiplicity > 1) starts from the UHF reference and
    optimises the two spins' orbitals independently (unrestricted OO-RI-MP2, energy
    only: with_gradient=True raises ValueError). `reference` says which ran.

    `oo_max_iter` caps the orbital-optimization iterations (bare `max_iter` is a
    deprecated alias that warns). `scf_max_iter`, `scf_energy_conv`,
    `scf_density_conv` control the internal reference RHF, as in `run_rhf`.

    `scf_jk` is "exact" (default) or "rijk": orbital optimisation rebuilds
    J/K at every orbital step on the reference's route, four-centre or RI-JK
    on `jk_auxbasis`, so the HF part of total_energy is the fitted one under
    "rijk". "rijcosx" raises ValueError (COSX exchange has no OO route).
    with_gradient=True solves the reference with RI-J stored in f64.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_mp3(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
) -> Mp3Result:
    """Spin-orbital MP3 via einsum.

    An open-shell molecule (multiplicity > 1) runs the spin-blocked RI U-MP3 on a UHF
    reference (``e_hf`` is then the UHF energy; ``e_mp2`` and ``e_mp3`` are the second-
    and third-order terms). Its memory plan is checked before the SCF, and a reference
    that is not converged UHF (ROHF, Kohn-Sham orbitals) is refused by name.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_opmp3(
    mol: Molecule,
    basis_set: BasisSet,
    reference: str = "hf",
    x_ss: float | None = None,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    local: str | None = None,
    eps: float | None = None,
    compute_reference: bool | None = None,
    fock_screen: bool | None = None,
    lambda_boys: float | None = None,
    virtual_space: str | None = None,
    virtual_tau: float | None = None,
    virtual_tau_loose: float | None = None,
    virtual_solve_radius: float | None = None,
    virtual_boys_tau: float | None = None,
    switch_ratio: float | None = None,
    localization: str | None = None,
) -> Opmp3Result:
    """OP-MP3, SOP-MP3, SSD-OPMP3 (and MP2, MP3, scalar Pade) on an RHF/ROHF
    (``reference="hf"``) or RKS/ROKS (``reference=<functional>``) reference,
    built on the HF Fock of the reference density with non-Brillouin
    singles. ``x_ss=None`` uses the paper's printed damping for the
    reference; ``auxbasis=None`` runs exact four-centre integrals.

    ``local="amplitude-threshold"`` with ``eps=`` (required) runs the local
    OP-MP3: both amplitude orders solved on one local-MP2 pattern in
    localized orbitals (closed shell, RI: ``auxbasis`` required). The maps
    and their defaults are those of ``run_rimp2(local=...)``
    (``fock_screen``, ``lambda_boys``, ``virtual_space`` and its
    thresholds); ``compute_reference=True`` also runs the canonical OP-MP3
    into ``result.local["canonical"]``.

    ``switch_ratio``: as in ``run_rimp2``.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` / `run_rohf` (`run_dft` / `run_roks` for a functional reference)
    solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.
    """
    ...

def run_omega_ri(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None,
    omega_bohr: float,
    method: str = "rimp2",
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    cdd_tol: float | None = None,
    cdd_schwarz_thresh: float | None = None,
    cdd_pair_thresh: float | None = None,
    c_os: float | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
) -> OmegaRiResult:
    """Correlation energy with the omega-RI fitting metric.

    The three-index integrals are erfc(omega r)/r-attenuated and the fit uses
    the metric V~^-1 V V~^-1 (Glasbrenner, Graf, Ochsenfeld, JCTC 16, 6856
    (2020); Luenser, Schurkus, Ochsenfeld, JCTC 13, 1647 (2017)).
    ``omega_bohr`` is in Bohr^-1 (the papers recommend 0.1); 0 is the
    Coulomb fit. The algebra is dense: the fit changes the energy, not the
    cost.

    ``method``: ``"rimp2"`` (canonical RI-MP2), ``"cdd-mp2"`` /
    ``"cdd-sos-mp2"`` (Laplace MP2 / SOS-MP2 in pivoted-Cholesky pseudo-MOs;
    ``n_quad`` in {3, 5, 7}, default 7; ``cdd_tol`` default 0 keeps every
    pseudo-MO; ``cdd_schwarz_thresh`` / ``cdd_pair_thresh`` are the paper's
    exchange screens, default 0 = none; ``c_os`` default 1.3), or ``"rpa"``
    (full-rank PDEP-RPA, closed shell or UHF). A key the chosen method does
    not read raises ``ValueError``. The MP2 methods are closed-shell only.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF (RHF, or UHF for an
    open shell) through a file, as on run_rimp2 (``reference_file`` reads the
    file when it exists, else solves the SCF and saves it there).

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_laplace_mp2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    n_quad: int | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
) -> LaplaceMp2Result:
    """Laplace-transform RI-MP2.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_laplace_sos_mp2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    c_os: float | None = None,
    n_quad: int | None = None,
    frozen_core: int | str | None = None,
    formulation: str | None = None,
    domain_cutoff_bohr: float | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
) -> SosMp2Result:
    """Laplace-transform SOS-MP2: E = c_os * E_OS.

    A molecule with multiplicity > 1 runs on a UHF reference
    (``result.reference``), with ``formulation="mo"`` (the default) only.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_attenuated_rimp2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    omega: float | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> AttenuatedMp2Result:
    """Attenuated RI-MP2 (erfc(omega*r)/r). omega in Angstrom^-1.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    RHF reference for a singlet; UHF reference + unrestricted RI-MP2 for
    multiplicity > 1 (`result.reference` says which; e_os = E_ab,
    e_ss = E_aa + E_bb).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_terfc_rimp2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    r0: float | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
) -> RiMp2Result:
    """MP2(terfc): RI-MP2 with exact tempered-erfc operator. r0 in Angstrom.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    RHF reference for a singlet; UHF reference + unrestricted RI-MP2 for
    multiplicity > 1 (`result.reference` says which).

    ``r0`` omitted: the S66-trained basis-aware default (aug-cc-pVTZ 1.35, aug-cc-pVDZ 1.05;
    Goldey & Head-Gordon, Chem. Phys. Lett. 608, 249 (2014)); ValueError for an
    untabulated basis. An explicit ``r0`` always wins.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_scs_mp2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    c_os: float | None = None,
    c_ss: float | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
) -> ScsMp2Result:
    """Spin-component-scaled MP2.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    RHF reference for a singlet; UHF reference for multiplicity > 1, with
    e_os = E_ab and e_ss = E_aa + E_bb (`result.reference` says which).

    relativistic="x2c1e" (default None, nonrelativistic): the reference SCF
    uses the spin-free X2C-1e core Hamiltonian, as in run_rhf, and the
    correlation energy is evaluated on its orbitals (the CLI's
    [scf] relativistic for this kind). Energies only; an ECP atom raises
    ValueError.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_scs_mp2_2terfc(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    r0_bonded: float | None = None,
    r0_nonbonded: float | None = None,
    c_os: float | None = None,
    c_ss: float | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
) -> ScsMp2Result:
    """SCS-MP2(2terfc): dual-attenuated SCS-MP2 with exact terfc. r0 in Angstrom.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    RHF reference for a singlet; UHF reference for multiplicity > 1, with
    e_os = E_ab and e_ss = E_aa + E_bb at both cutoffs.

    The defaults (r0 0.75/1.05, c_os 1.27, c_ss 4.05) are the aug-cc-pVTZ fit; any
    other basis needs explicit ``r0_bonded`` and ``r0_nonbonded`` (ValueError otherwise).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_mp2_v(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    r0: float | None = None,
    b: float | None = None,
    c: float | None = None,
    omega: float | None = None,
    attenuator: str | None = None,
    vv10_damping: str | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
) -> Mp2VResult:
    """MP2-V: attenuated MP2 + Eq-11-damped VV10. r0 in Angstrom, omega in Angstrom^-1.

    An open-shell molecule (multiplicity > 1) runs the unrestricted attenuated MP2 on a
    UHF reference and raises a RuntimeWarning: (r0, b, C) were fitted on closed-shell
    dimers only. `reference` says which ran.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

def run_mp2_v_scan(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None,
    arms: Sequence[tuple[float, float | None]],
    bs: Sequence[float],
    c: float | None = None,
    frozen_core: int | str | None = None,
    nlc_grid: tuple[int, int] | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    include_coulomb_mp2: bool = False,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_j_precision: str | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
) -> dict[str, Any]:
    """EXPERIMENTAL (research harness). MP2-V scan on ONE converged RHF reference:
    the attenuated-MP2 half for every `(r0, omega)` arm (Angstrom, Angstrom^-1;
    omega None = the published linked width) and the Eq-11-damped VV10 half for
    every arm x `b`. Returns `{rhf_energy, n_nlc_points, arms: [{r0, omega,
    att_mp2_corr, e_os, e_ss, vv10_e_nl: [per b], certificate}]}`; `total(arm, k) =
    rhf_energy + att_mp2_corr + vv10_e_nl[k]`. Each arm's `certificate` is the
    `run_mp2_v` certificate of that arm's config (one covers its `b` list).
    Closed shell, terfc only.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_vv10_variants(
    mol: Molecule,
    basis_set: BasisSet,
    specs: Sequence[tuple[str, float, float | None, int]],
    b: float = 11.0,
    c: float = 0.0089,
    nlc_grid: tuple[int, int] | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_j_precision: str | None = None,
    scf_df_guess: bool | None = None,
    memory_budget_gb: float | None = None,
    scf_ri_k_local: float | None = None,
) -> list[float]:
    """EXPERIMENTAL (research harness). Post-HF VV10 E_nl (Ha) for alternative
    short-range weights: each spec is `(kind, r0_angstrom, r0_times_omega_or_None,
    power)` with kind "none" (bare VV10), "eq11" (1 - terfc^2) or "terf" (terf^power,
    terf = 1 - terfc). No MP2 is run. Closed shell.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_rs_mp2_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    omega: float | Sequence[float] | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    formulation: str | Sequence[str] | None = None,
    attenuator: str | None = None,
    r0: float | Sequence[float] | None = None,
    terf_omega: float | Sequence[float] | None = None,
    memory_budget_gb: float | None = None,
    scf_jk: str | None = None,
    jk_auxbasis: str | None = None,
    scf_ri_j_precision: str | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    rings: str | None = None,
    scf_ri_k_local: float | None = None,
    n_quad: int | None = None,
    omega_ang: float | Sequence[float] | None = None,
    omega_bohr: float | Sequence[float] | None = None,
    lr_aux_threshold: float | None = None,
    lr_local_fit: tuple[float, float] | None = None,
    lr_propagator: tuple[float, float] | None = None,
    local_matched_eps: float | None = None,
    local_switch_ratio: float | None = None,
) -> RsMp2RpaResult | list[RsMp2RpaResult]:
    """SR-MP2 + LR-dRPA. omega/terf_omega in Angstrom^-1, r0 in Angstrom.

    ``rings="needed"`` (default) runs only the dRPA rings the formulations read;
    ``rings="all"`` also runs the Coulomb, long-range and short-range rings, so
    plain dRPA (``result.full.ring``), the attenuated dRPAs and both
    formulations come from one run (one SCF, one Coulomb stage). Every range's
    MP2, spin parts and dMP2 are on ``result.full`` / ``lr`` / ``sr``.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    `n_quad`: frequency points of every dRPA (default 20) on the elliptic rule, whose
    error bound follows from the orbital energies (see `run_pdep_rpa`).

    A ROHF reference (from `read_reference`) adds its second-order singles
    energy (`result.e_singles`) to `total_energy`, the same at every omega and
    r0; `e_corr` stays without it.

    RHF reference for a singlet; UHF reference for multiplicity > 1, with the
    spin-summed U-MP2 and U-dRPA (eps = I + Pi_a + Pi_b) and
    dMP2 = E_ab + (D_aa + D_bb)/2 (`result.reference` says which).

    `scf_jk` / `jk_auxbasis` as in `run_rimp2` (default "exact"), except that
    `jk_auxbasis` alone selects "rijk". A `k_builder` under "rijk" is a
    ValueError. The mode used is echoed as `result.scf_jk`.

    `formulation`: "lr-rings" (default), MP2 plus the long-range dRPA less its
    second order, or "mixed-rings", which adds the rings that mix the two
    ranges. "delta-lr" and "coupled-rings" are earlier names of the same two
    and stay accepted. `result.formulation` is the name of the result's.

    `omega` (erf split) or `terf_omega` (terf split, at the fixed `r0`) and
    `formulation` each accept a list. A list for either returns a list of
    results, omega-major in the order given, from ONE reference SCF and one
    omega-independent Coulomb stage (each entry is bit-identical to the
    separate single-omega call). `r0` accepts a list with attenuator="terf"
    (one result per r0 and formulation). attenuator="both" runs the erf points
    of `omega` and the terf points of `r0` in one run (one SCF, one Coulomb
    stage) on any reference, and returns the erf results, then the terf ones. `omega` (scalar or list) with attenuator="terf", or
    `r0` / `terf_omega` (scalar or list) with "erf", is a ValueError; empty lists and
    repeated formulations are ValueErrors. Scalars return one result.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    `local_matched_eps` (Hartree, >= 0; off unless given): the MP2 energy and
    the long-range second-order term subtracted from it are solved in localized
    orbitals on one set of kept elements, `(ia|jb)` above the cutoff. The
    long-range dRPA has no such mask. 0 keeps everything and gives the exact
    `formulation="lr-rings"`. Integrals between the cutoff divided by
    `local_switch_ratio` (default 2; 1 is a sharp mask) and the cutoff are
    weighted smoothly, so an element that leaves makes no step in the energy.
    Closed shell, `formulation="lr-rings"`, one point, erf or terf, without
    `rings="all"` and `lr_aux_threshold`; ValueError otherwise. `result.local`
    says what was kept.

    `lr_aux_threshold` (between 0 and 1; off unless given): the long-range
    dRPA and the second order subtracted from it are computed in the shells of
    the fitting set that the long-range interaction needs
    (`BasisSet.long_range_aux`); the Coulomb and short-range MP2 keep the full
    set. A smaller value keeps more functions; 1e-2 is a good first choice.
    The set is chosen per element and per omega (or r0), never per geometry.
    `formulation="lr-rings"` only. `result.long_range_ri` says what was kept.

    `lr_local_fit` (`(inner, outer)` in Angstrom; off unless given, needs
    `lr_aux_threshold`): the occupied coefficients of the long range are fitted
    locally in that set, each shell whole within `inner` of the orbital's
    centre and absent beyond `outer`.

    `lr_propagator` (`(inner, outer)` in Angstrom, with `lr_local_fit`): the
    response of the long-range dRPA is made in imaginary time with the occupied
    propagator faded over the window (8 to 10 Angstrom is the measured choice).
    Without `lr_local_fit` it is refused.

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Angstrom and raises a FutureWarning.
    """
    ...

@overload
def run_dft(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str | None = None,
    k_builder: str | None = None,
    with_gradient: bool = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    dispersion: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    symmetry: Literal[False] = False,
    irrep_nelec: None = None,
    fock_hook: FockHook | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    grid_weight_cut: float | None = None,
    ri_j_precision: str | None = None,
    dm0: NDArray[np.float64] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    fock_hook_grad: FockHookGrad | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    eri: Literal["auto", "direct", "incore"] | None = None,
    guess: str | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    stability_descent: bool | None = None,
    aurora: bool | None = None,
    trah_trigger: float | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    df_guess: bool | None = None,
    rsh_sr_exchange: Literal["fitted", "link"] | None = None,
    screening: Literal["schwarz", "csb", "csam"] | None = None,
    rsh_lr_exchange: Literal["fitted", "cosx", "link"] | None = None,
    rsh_lr_anchor: Literal["link"] | None = None,
    rsh_lr_anchor_threshold: float | None = None,
    rsh_sr_ace: int | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
) -> DftResult:
    """Kohn-Sham DFT (closed-shell).

    rsh_sr_exchange: for a range-separated hybrid, ``"link"`` builds the
    short-range (erfc) exchange exactly with LinK every iteration and fits
    only the long-range (erf) part; ``"fitted"`` (the default, ``None``)
    fits both. Closed-shell only: stability analysis, Hessians and response
    properties raise under ``"link"``; the gradient differentiates the
    mixed energy. No effect without a range-separated functional.
    screening: the four-centre quartet bound (``"schwarz"`` default,
    ``"csb"``, ``"csam"``), as the CLI's ``[scf] screening``; ``"csb"`` is
    what makes the exact short-range build pay, and ``"csam"``
    (non-rigorous) screens the Coulomb-side builds while the short-range
    build stays on ``"csb"`` (CSAM is not defined for erfc).
    rsh_lr_exchange: for a range-separated hybrid, ``"cosx"`` builds the
    long-range (erf) exchange by COSX on the ``cosx_grid`` grid instead of
    the erf RI-K fitter (no long-range three-index tensor, no final-grid
    pass); ``"link"`` builds it exactly with erf LinK every iteration;
    ``"fitted"`` (the default, ``None``) fits it.
    rsh_lr_anchor: ``"link"`` adds the anchored exact long-range
    correction: the Fock matrix uses ``K_x(D_r) + s K_c(dD / s)`` with
    ``dD = D - D_r``, ``s = max|dD|``, ``K_c`` the ``rsh_lr_exchange``
    builder and ``K_x`` exact erf LinK at the anchor density ``D_r``, set once rms dD falls below
    ``rsh_lr_anchor_threshold`` (default 1e-3). A passed gate is
    followed by one exact build (the new anchor) and stands only on the
    build after it, so the energy is the exact long-range one at the anchor
    and through first order in dD; the second-order term,
    ``-c/4 tr(dD s K_c(dD / s))``, comes from the cheap builder (below 1e-10 Ha
    on the measured alkanes). ``DftResult.rsh_lr`` reports the build counts. Both options are closed-shell energy-only:
    ``with_gradient=True``, symmetry, stability analysis and response
    properties raise.
    rsh_sr_ace: an integer ``k >= 2``: compress the exact short-range
    exchange (adaptively compressed exchange, ACE). One exact erfc LinK build
    every ``k`` Fock builds, and in between a frozen rank-``nocc`` operator
    ``W M^-1 W^T`` built from the last exact one; DIIS restarts at each
    refresh. Implies ``rsh_sr_exchange="link"`` (an explicit ``"fitted"``
    raises) and needs a range-separated functional. A converged gate is
    re-checked against an exact Fock matrix at the current density (shared
    with ``rsh_lr_anchor`` when both are set). The short-range energy is
    exact at each refresh and a first-order model about it in between
    (error second order), and a converged SCF may stop on a frozen build,
    so the energy is that model there; ``DftResult.rsh_lr`` reports ``sr_exact_builds`` and
    ``sr_frozen_builds``. Not offered for the long-range band. Same
    restrictions as ``rsh_lr_exchange="cosx"``.

    fock_hook: as for run_rhf; with a
    hook every convergence-ladder rung runs with the hook applied and SOSCF
    off on the rungs that would switch it on (its orbital Hessian does not
    include the hook); dispersion and symmetry raise ValueError, and so does
    with_gradient=True without fock_hook_grad (as for run_rhf; the KS
    gradient of the hooked SCF plus grad(D, mol)). dm0: as for run_rhf; ladder rung 0 starts from it. Note: the final_* residuals, unmet_criteria and the
    non-convergence RuntimeWarning are RHF-only today (this result has exit_reason and iterations).

    diis_size, integral_thresh, eri, guess, smeared_charges, solvent /
    pcm_lebedev_order, stability_descent (with stability_max_iter /
    stability_max_subspace), aurora, trah_trigger: as for run_rhf
    (solve_rhf honours them with a functional too, on every ladder rung).
    aurora takes effect only for a hybrid with at least the validated
    exact-exchange fraction (the solver keeps other functionals on DIIS);
    trah_trigger is skipped for meta-GGAs and range-separated hybrids. dm0
    with guess= raises ValueError.
    Not offered: diis, smearing_sigma and soscf (the convergence ladder sets
    them per rung) and mom_reference ("initial" is UHF/UKS only).


    cosx_grid / cosx_final_pass / cosx_final_grid / cosx_overlap_fit: COSX
    knobs, read only with ``k_builder="cosx"`` (any of them with another
    ``k_builder`` raises ValueError). A grid is ``(radial, angular)`` or
    ``(radial, angular, prune)`` with prune ``"none"`` / ``"sgx"`` /
    ``"nwchem"``. The default is the pruned sgx (35, 194) SCF grid plus one
    final pass on the sgx (50, 434) grid.
    `dispersion` adds a dispersion correction to the SCF energy (and, with
    `with_gradient=True`, its analytic gradient to the gradient):
    `"d3bj"` is D3(BJ) with the damping parameters published for
    `functional`, `"d3bj(<name>)"` uses `<name>`'s instead; `"mbd"` is
    MBD@rsSCS on Hirshfeld volume ratios of the converged density with the
    beta published for `functional` (PBE, PBE0, HSE06), `"mbd(<name>)"` uses
    `<name>`'s beta. Matching is case-insensitive. The MBD@rsSCS gradient
    is exact, including the orbital relaxation of the volumes (Z-vector). `None` (the default) applies no correction and leaves the energy
    exactly as it was. Any other value, or a functional with no published
    parameters, raises ValueError -- there is no spelling that means "compute
    a zero correction".

    `grid_radial` / `grid_angular` / `grid_prune` set the main XC grid. All
    `None` (the default) is 75x302, or 150x434 for a meta-GGA (SCAN, r2SCAN,
    TPSS, TPSSh, M06-2X, ...), pruned with `"nwchem-radial"` (50/75 of the
    radial shells for H/He, 66/75 for Li-Ne) and a 1e-14 weight cutoff. A key
    left out keeps the default's value. `grid_angular`
    must be a supported Lebedev order: 6, 14, 26, 38, 50, 74, 86, 110, 146,
    170, 194, 230, 266, 302, 350, 434, 590, 770, 974, 1202, 1454, 1730, 2030,
    2354, 2702, 3074, 3470, 3890, 4334, 4802, 5294 or 5810 (every
    Lebedev-Laikov rule PySCF has).
    `grid_prune="nwchem"` applies NWChem-style radial-region angular pruning
    (~23% fewer points at 75x110, ~1e-10 Ha), `"nwchem-radial"` (the
    default) also thins light atoms' radial grids; `"none"` is the flat grid;
    `"defgrid1"` / `"defgrid2"` / `"defgrid3"` are ORCA's DEFGRIDs, which fix
    both grid sizes themselves, so combining one with `grid_radial` or
    `grid_angular` raises ValueError. Any other value raises ValueError.
    `grid_partition` splits space among the atoms: `"ssf"` (the default,
    Stratmann-Scuseria-Frisch: a compact step, so distant atoms drop out and
    the weights cost about `O(natoms)` per point) or `"becke"` (Becke 1988,
    the default before Dec 2026; PySCF's `grids.becke_scheme = original_becke`,
    with `radii_adjust = becke_atomic_radii_adjust`). The two differ by about
    the grid's own quadrature error. Any other value raises ValueError.
    Pruning has no table at `grid_angular=50`. With `with_gradient=True` the analytic gradient
    differentiates the grid the SCF ran on (including a pruned one).
    `grid_weight_cut` (ORCA's WeightCut, e.g. 1e-14) drops every main-grid
    point whose final weight (radial x angular x Becke partition) has
    absolute value below it; `None` (the default) is 1e-14, and 0.0 is no
    cutoff (the grid is then the uncut one bit for bit), and a negative, NaN or infinite value
    raises ValueError. The gradient drops the same points, so it is the
    gradient of the cut energy (which jumps where a weight crosses the cutoff
    under displacement, by about cutoff x integrand).
    With `k_builder="cosx"` and `with_gradient=True` the gradient
    differentiates the COSX energy; the overlap fit with a functional is not
    differentiable (its response needs the XC Fock nuclear derivative), so
    `cosx_overlap_fit=False` is required there and the fitted case raises
    ValueError before the SCF.

    symmetry=True (default False; False is byte-identical to before): blocked
    closed-shell RKS. Detects the highest Abelian point group, symmetrizes and
    reorients the geometry, builds the KS grid in that frame (where it is
    exactly symmetric, so no Fock or density symmetrisation is applied) and
    blocks the Fock diagonalization by irrep. Returns a SymmetricRhfResult
    (NOT a DftResult): the energy belongs to the SYMMETRIZED geometry and no
    density/MO matrices are offered. irrep_nelec={"A1": 4, "B2": 2} pins
    electrons per irrep (even counts; requires symmetry=True). A partially
    filled degenerate shell (stretched H2, singlet O2) raises ValueError unless
    irrep_nelec is given: the grid can split such a shell. with_gradient,
    dispersion, k_builder="cosx", point_charges/external_field raise
    ValueError with symmetry=True. The blocked SCF is one plain solve (no
    convergence ladder); non-convergence returns converged=False with a
    RuntimeWarning.

    ``functional`` is required. J and K are exact four-centre unless a keyword
    asks for a faster approximation:

    - ``df_j_aux="def2-universal-jkfit"``: RI-J, for every functional. It keeps
      the raw packed ``(P|mn)`` (f32 when it fits, ``ri_j_precision``) of at most
      ``naux_J * nbf * (nbf + 1) / 2`` elements (Schwarz pair screening can
      drop AO pairs).
    - ``df_k_aux="def2-universal-jkfit"``: RI-K, for a functional with exact
      exchange; a pure functional builds no K. A global hybrid keeps a second
      three-index tensor, the metric-dressed packed ``(P|mn)`` (f64,
      ``ri_k_precision``) of ``naux_K * nbf * (nbf + 1) / 2`` elements
      (``naux_K * nbf**2`` in a ``[gpu]`` mode that may build K on the device). A
      range-separated hybrid keeps two, for the erfc and the erf range.
    - ``k_builder="cosx"``: the exchange of a global hybrid on a grid (COSX); with
      ``df_j_aux`` that is RIJCOSX.

    The two auxiliary bases are independent and may differ. ``""`` is the
    exact build written out.

    A ``df_j_aux`` / ``df_k_aux`` value may also be a ``BasisSet``, used as the
    fitting basis itself (for example a trimmed set built with
    ``BasisSet.from_bse_json``). A ``BasisSet`` equal to a bundled one, such as
    ``BasisSet.bundled("def2-universal-jkfit")``, is that bundled basis and
    gives the same run as its name. An unknown name raises ``ValueError``
    before any integral is computed.

    - ``k_builder`` (``"direct"``, ``"link"``, ``"cosx"``) picks the exchange builder.
      ``"direct"`` is the default written out. ``"link"`` screens the exchange of
      large, sparse molecules, both ranges of a range-separated hybrid
      included. A named
      builder runs, with exact J or beside ``df_j_aux``; next to a named
      ``df_k_aux`` it raises, since the two name different exchange builders. A
      pure functional builds no exchange and warns.
    - ``BasisSet.n_functions(mol)`` gives ``nbf`` (orbital basis) and the
      ``naux`` of an auxiliary basis, for a memory estimate.
    """
    ...

@overload
def run_dft(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str | None = None,
    k_builder: str | None = None,
    with_gradient: Literal[False] = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    dispersion: None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    *,
    symmetry: Literal[True],
    irrep_nelec: dict[str, int] | None = None,
    fock_hook: None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    grid_weight_cut: float | None = None,
    ri_j_precision: str | None = None,
    dm0: None = None,
    relativistic: Literal["x2c1e"] | None = None,
    fock_hook_grad: None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    eri: Literal["auto", "direct", "incore"] | None = None,
    guess: str | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    stability_descent: bool | None = None,
    aurora: bool | None = None,
    trah_trigger: float | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    df_guess: Literal[False] | None = None,
    rsh_sr_exchange: Literal["fitted", "link"] | None = None,
    screening: Literal["schwarz", "csb", "csam"] | None = None,
    rsh_lr_exchange: Literal["fitted", "cosx", "link"] | None = None,
    rsh_lr_anchor: Literal["link"] | None = None,
    rsh_lr_anchor_threshold: float | None = None,
    rsh_sr_ace: int | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
) -> SymmetricRhfResult:
    """Point-group-blocked closed-shell RKS (see the ``symmetry=True``
    paragraph of the DftResult overload). Same J and K settings:

    ``functional`` is required. J and K are exact four-centre unless a keyword
    asks for a faster approximation:

    - ``df_j_aux="def2-universal-jkfit"``: RI-J, for every functional. It keeps
      the raw packed ``(P|mn)`` (f32 when it fits, ``ri_j_precision``) of at most
      ``naux_J * nbf * (nbf + 1) / 2`` elements (Schwarz pair screening can
      drop AO pairs).
    - ``df_k_aux="def2-universal-jkfit"``: RI-K, for a functional with exact
      exchange; a pure functional builds no K. A global hybrid keeps a second
      three-index tensor, the metric-dressed packed ``(P|mn)`` (f64,
      ``ri_k_precision``) of ``naux_K * nbf * (nbf + 1) / 2`` elements
      (``naux_K * nbf**2`` in a ``[gpu]`` mode that may build K on the device). A
      range-separated hybrid keeps two, for the erfc and the erf range.
    - ``k_builder="cosx"`` is not supported with ``symmetry=True`` (ValueError).

    The two auxiliary bases are independent and may differ. ``""`` is the
    exact build written out.

    - ``k_builder`` (``"direct"``, ``"link"``, ``"cosx"``) picks the exchange builder.
      ``"direct"`` is the default written out. ``"link"`` screens the exchange of
      large, sparse molecules, both ranges of a range-separated hybrid
      included. A named
      builder runs, with exact J or beside ``df_j_aux``; next to a named
      ``df_k_aux`` it raises, since the two name different exchange builders. A
      pure functional builds no exchange and warns.
    - ``BasisSet.n_functions(mol)`` gives ``nbf`` (orbital basis) and the
      ``naux`` of an auxiliary basis, for a memory estimate.
    """
    ...

@overload
def run_dft(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str | None = None,
    k_builder: str | None = None,
    with_gradient: bool = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    dispersion: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_final_pass: bool | None = None,
    cosx_final_grid: tuple[int, int] | tuple[int, int, str] | None = None,
    cosx_overlap_fit: bool | None = None,
    symmetry: bool = False,
    irrep_nelec: dict[str, int] | None = None,
    fock_hook: FockHook | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    grid_weight_cut: float | None = None,
    ri_j_precision: str | None = None,
    dm0: NDArray[np.float64] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    fock_hook_grad: FockHookGrad | None = None,
    diis_size: int | None = None,
    integral_thresh: float | None = None,
    eri: Literal["auto", "direct", "incore"] | None = None,
    guess: str | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    stability_descent: bool | None = None,
    aurora: bool | None = None,
    trah_trigger: float | None = None,
    gc_rotation: Literal["auto", "rot1", "off"] | None = None,
    gc_kernel: Literal["auto", "off"] | None = None,
    df_guess: bool | None = None,
    rsh_sr_exchange: Literal["fitted", "link"] | None = None,
    screening: Literal["schwarz", "csb", "csam"] | None = None,
    rsh_lr_exchange: Literal["fitted", "cosx", "link"] | None = None,
    rsh_lr_anchor: Literal["link"] | None = None,
    rsh_lr_anchor_threshold: float | None = None,
    rsh_sr_ace: int | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
    stability_max_iter: int | None = None,
    stability_max_subspace: int | None = None,
) -> DftResult | SymmetricRhfResult:
    """Closed-shell Kohn-Sham DFT on the symmetrized geometry (symmetry=True)."""
    ...

def dft_grid_point_count(
    mol: Molecule,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    grid_weight_cut: float | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    functional: str | None = None,
) -> int:
    """Number of points in the main XC grid `run_dft` builds with these kwargs.

    `functional` picks the default size: 150x434 for a meta-GGA, else 75x302.

    With the default 1e-14 weight cutoff every point's Becke weight is
    evaluated (about the cost of building the grid, without its memory);
    with `grid_weight_cut=0.0` it is a closed-form count (no grid is built)."""
    ...

def cosx_grid_point_count(
    mol: Molecule,
    cosx_grid: tuple[int, int] | tuple[int, int, str] | None = None,
) -> int:
    """Number of points in the COSX exchange grid `cosx_grid` describes for
    `mol` (None = the default COSX SCF grid), without building it."""
    ...

@overload
def run_ksdft(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str | None = None,
    k_builder: str | None = None,
    with_gradient: bool = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    dispersion: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    symmetry: Literal[False] = False,
    irrep_nelec: None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    grid_weight_cut: float | None = None,
    ri_j_precision: str | None = None,
    dm0: NDArray[np.float64] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
) -> DftResult:
    """Kohn-Sham DFT (closed-shell). Alias of run_dft (same grid_* kwargs,
    grid_weight_cut included).

    `dispersion` adds a dispersion correction to the SCF energy (and, with
    `with_gradient=True`, its analytic gradient to the gradient):
    `"d3bj"` is D3(BJ) with the damping parameters published for
    `functional`, `"d3bj(<name>)"` uses `<name>`'s instead; `"mbd"` is
    MBD@rsSCS on Hirshfeld volume ratios of the converged density with the
    beta published for `functional` (PBE, PBE0, HSE06), `"mbd(<name>)"` uses
    `<name>`'s beta. Matching is case-insensitive. The MBD@rsSCS gradient
    is exact, including the orbital relaxation of the volumes (Z-vector). `None` (the default) applies no correction and leaves the energy
    exactly as it was. Any other value, or a functional with no published
    parameters, raises ValueError -- there is no spelling that means "compute
    a zero correction".
    symmetry / irrep_nelec: as for run_dft (blocked RKS, SymmetricRhfResult).
    dm0: as for run_dft (ladder rung 0 starts from it).
    """
    ...

@overload
def run_ksdft(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str | None = None,
    k_builder: str | None = None,
    with_gradient: Literal[False] = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    dispersion: None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    *,
    symmetry: Literal[True],
    irrep_nelec: dict[str, int] | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    grid_weight_cut: float | None = None,
    ri_j_precision: str | None = None,
    dm0: None = None,
    relativistic: Literal["x2c1e"] | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
) -> SymmetricRhfResult:
    """Closed-shell Kohn-Sham DFT on the symmetrized geometry (symmetry=True)."""
    ...

@overload
def run_ksdft(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str | None = None,
    k_builder: str | None = None,
    with_gradient: bool = False,
    max_iter: int | None = None,
    energy_conv: float | None = None,
    density_conv: float | None = None,
    level_shift: float | None = None,
    mom_after_iter: int | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    memory_budget_gb: float | None = None,
    dispersion: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    ri_k_precision: str | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    symmetry: bool = False,
    irrep_nelec: dict[str, int] | None = None,
    guess_basis: str | None = None,
    guess_projection: str | None = None,
    grid_weight_cut: float | None = None,
    ri_j_precision: str | None = None,
    dm0: NDArray[np.float64] | None = None,
    relativistic: Literal["x2c1e"] | None = None,
    grid_partition: Literal["ssf", "becke"] | None = None,
    ri_k_local: float | None = None,
    ri_k_local_aux: bool | None = None,
) -> DftResult | SymmetricRhfResult:
    """Closed-shell Kohn-Sham DFT on the symmetrized geometry (symmetry=True)."""
    ...

def default_scf_jk(
    reference: str, basis: str, task: str = "energy"
) -> tuple[str, str | None, str]:
    """How a reference SCF builds J and K when the settings are omitted:
    (mode, aux, why), with mode as in scf_jk= ("exact" or "rijk"), aux the
    JK-fit set of a fitted mode (None for "exact") and why the rule in words.
    The CLI and every entry point here use this rule.

    reference: "hf", "ks" (a functional) or "mp2" (the Hartree-Fock reference
    of an MP2-family method). task: "energy" or "geometry" (optimization,
    frequencies, MD). basis is the orbital basis name; the "mp2" set is
    matched to it."""
    ...

def matched_ri_auxbasis(basis: str) -> str | None:
    """The bundled RI (MP2-fit) set matched to the orbital basis, which an
    omitted correlation auxbasis becomes; None when none is bundled (the run
    then uses cc-pvdz-ri and warns)."""
    ...

def matched_jk_auxbasis(basis: str) -> str:
    """The bundled JK-fit set matched to the orbital basis, which
    scf_jk="rijk" without jk_auxbasis uses: a Dunning set's own, else
    def2-universal-jkfit."""
    ...

def d3bj_energy(mol: Molecule, functional: str, s9: float = 0.0) -> float:
    """Grimme D3(BJ) dispersion energy in Hartree.

    `functional` names the XC functional whose published D3(BJ) damping
    parameters to use; the correction is fitted per functional, so this is
    required. Raises for an unknown functional, for one with no published
    D3(BJ) fit (M06-2X, which has D3(0) only), or for an element outside the
    D3 parameterisation, rather than silently returning a smaller number.

    `s9` scales the Axilrod-Teller-Muto three-body term: 0.0 (default, the
    reference default for a named functional) is two-body only, 1.0 is
    D3(BJ)-ATM. A non-finite `s9` raises ValueError.
    """
    ...

class MbdRsscsResult:
    """Result of `mbd_rsscs_energy`. Atomic units; per-atom lists in atom order."""

    @property
    def energy(self) -> float:
        """MBD@rsSCS dispersion energy (Hartree)."""
        ...

    @property
    def beta(self) -> float:
        """Range-separation parameter used."""
        ...

    @property
    def alpha_0_ts(self) -> list[float]:
        """TS static polarizabilities, ratio * alpha_free."""
        ...

    @property
    def c6_ts(self) -> list[float]:
        """TS C6, ratio^2 * C6_free."""
        ...

    @property
    def r_vdw_ts(self) -> list[float]:
        """TS vdW radii (Bohr), ratio^(1/3) * R_vdW_free."""
        ...

    @property
    def alpha_0_rsscs(self) -> list[float]:
        """Range-separated-screened static polarizabilities."""
        ...

    @property
    def c6_rsscs(self) -> list[float]:
        """Range-separated-screened C6."""
        ...

    @property
    def r_vdw_rsscs(self) -> list[float]:
        """Screened vdW radii (Bohr), R_TS * (alpha_rsscs/alpha_TS)^(1/3)."""
        ...

    @property
    def omega_rsscs(self) -> list[float]:
        """Screened characteristic frequencies, 4 C6 / (3 alpha^2)."""
        ...

def mbd_rsscs_energy(
    mol: Molecule,
    volume_ratios: Sequence[float],
    beta: float | None = None,
    functional: str | None = None,
) -> MbdRsscsResult:
    """MBD@rsSCS dispersion energy (Ambrosetti et al. 2014), standalone.

    `volume_ratios` are per-atom Hirshfeld volume ratios V_A/V_free, one per
    atom (`run_dft(dispersion="mbd")` reports those of its converged density
    as `DftResult.volume_ratios`). Pass exactly one of `beta` or `functional` (PBE 0.83, PBE0 0.85,
    HSE06 0.85); an unlisted functional raises ValueError. Ghost atoms, Z > 54
    and a polarization catastrophe raise.
    """
    ...

def run_ccd(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
    local: str | None = None,
    eps: float | None = None,
    compute_reference: bool | None = None,
    switch_ratio: float | None = None,
    fock_screen: bool | None = None,
    lambda_boys: float | None = None,
    localization: str | None = None,
    integral_direct: bool | None = None,
    aux_radius: float | None = None,
    virt_radius: float | None = None,
    ao_tail: float | None = None,
    schwarz_skip: float | None = None,
    gate_cal: float | str | None = None,
) -> CcResult:
    """Coupled-cluster doubles (CCD).

    ``local="amplitude-threshold"`` with ``eps`` keeps the amplitudes of
    local MP2's pattern (book section "Local CCD on an amplitude
    threshold"); ``eps=0`` is canonical CCD. With ``integral_direct=True`` that
    holds only when the direct maps also truncate and screen nothing; the
    default ``aux_radius``, ``virt_radius``, ``ao_tail`` and ``schwarz_skip``
    stay active at ``eps=0``. ``switch_ratio``,
    ``fock_screen``, ``lambda_boys``, ``localization`` and
    ``compute_reference`` as in ``run_linlccd``. With ``integral_direct=True``
    the correlation solve forms no global 3-index tensor: each pair's integrals
    are fitted within ``aux_radius`` (Bohr) and the maps of direct local MP2
    (``virt_radius``, ``ao_tail``) apply. ``compute_reference=True`` still
    builds the global RI tensors of the canonical CCD.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

class LccsdOptions(TypedDict, total=False):
    """Keyword options of :func:`run_lccsd`, those of :func:`run_ccd`."""

    frozen_core: int | str | None
    k_builder: str | None
    memory_budget_gb: float | None
    scf_max_iter: int | None
    scf_energy_conv: float | None
    scf_density_conv: float | None
    scf_df_guess: bool | None
    scf_ri_k_local: float | None
    local: str | None
    eps: float | None
    compute_reference: bool | None
    switch_ratio: float | None
    fock_screen: bool | None
    lambda_boys: float | None
    localization: str | None
    integral_direct: bool | None
    aux_radius: float | None
    virt_radius: float | None
    ao_tail: float | None
    schwarz_skip: float | None
    gate_cal: float | str | None

def run_lccsd(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    **kwargs: Unpack[LccsdOptions],
) -> CcResult:
    """Linearized CCSD (LCCSD, also CEPA(0)) of a closed-shell molecule: the
    CCSD equations without the terms of second and higher order in the
    amplitudes. The keywords (``LccsdOptions``) are those of ``run_ccd``.

    Canonical by default, in the solver of ``run_ccsd``, with its convergence
    test and its choice of ladder (``CcResult.ladder_route``). With
    ``local="amplitude-threshold"`` it runs in localized orbitals (book section
    "Local CCSD and linearized CCSD"): ``eps`` keeps the doubles of local MP2's
    pattern, and a single ``t_i^a`` is kept when ``a`` is in the domain of the
    pair ``(i, i)``. ``eps=0`` keeps every amplitude in core; with
    ``integral_direct=True`` the maps (``aux_radius``, ``virt_radius``,
    ``ao_tail``, ``schwarz_skip``) must also truncate and screen nothing.
    ``CcResult.local`` then also
    holds ``kept_singles`` and ``t1_norm``, the norm of the singles.
    """
    ...

def run_ccsd(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    ladder: str = "auto",
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    read_reference_other_build: bool = False,
    relativistic: Literal["x2c1e"] | None = None,
    scf_df_guess: bool | None = None,
    fno_threshold: float | None = None,
    fno_retained: float | None = None,
    reference_file: str | None = None,
    scf_ri_k_local: float | None = None,
) -> CcResult:
    """Coupled-cluster singles and doubles (CCSD).

    A closed-shell molecule runs spin-adapted CCSD on an RHF reference. An
    open-shell molecule (multiplicity > 1) runs spin-blocked UCCSD on a UHF
    reference; ``CcResult.reference`` is then ``"uhf"`` and
    ``CcResult.spin_components`` holds the aa / ab / bb energies.
    ``frozen_core`` drops the lowest orbitals of each spin.

    ``ladder`` picks how the particle-particle ladder is evaluated:
    ``"auto"`` (default: dense when its memory plan fits the budget, RI
    otherwise), ``"dense"`` (in-core nv^4, four nv^4 buffers at the peak) or
    ``"ri"`` (integral-direct: at most one nv^4-sized panel at full width,
    narrower panels when the budget requires; same energy to round-off,
    1.3-1.5x slower per iteration). The route taken is on
    ``CcResult.ladder_route``. Any other value raises ValueError. An
    open-shell molecule accepts ``ladder="auto"`` only.

    ``fno_threshold`` / ``fno_retained`` (closed shell only, at most one):
    truncate the virtual space to the frozen natural orbitals of the MP2
    density and add back the second-order correction DeltaMP2 =
    E_MP2(all virtuals) - E_MP2(kept). ``fno_threshold=t`` keeps the natural
    virtuals with spin-summed occupation >= t (``0`` keeps all);
    ``fno_retained=f`` keeps the fewest holding a fraction ``f`` in (0, 1] of
    the total virtual occupation (``1`` keeps all). ``correlation_energy``
    includes DeltaMP2 and ``CcResult.fno`` reports what was truncated. The
    exact limit reproduces the canonical energy; any truncation is an
    approximation (not covered by the CCSD energy anchor) and the (T) of
    ``run_ccsd_t`` is evaluated in the kept space without a correction.
    A ValueError for an open-shell molecule or an out-of-range value.

    relativistic="x2c1e" (default None, nonrelativistic): the reference SCF
    uses the spin-free X2C-1e core Hamiltonian, as in run_rhf, and the
    correlation energy is evaluated on its orbitals (the CLI's
    [scf] relativistic for this kind). Energies only; an ECP atom raises
    ValueError.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.
    ``save_reference="ref.npz"`` writes the converged reference SCF to that
    file (the CLI's ``[scf] save_reference`` checkpoint); ``read_reference``
    reads one instead of solving it, and ``reference_file`` does both (reads
    the file when it exists, else solves the SCF and saves it there; a file
    for another calculation raises and is never overwritten), so a script
    killed in its correlated stage re-runs without re-solving the SCF. A
    read runs no SCF iteration and the
    correlated stage gets the stored orbitals bit for bit (its energy is the
    saving call's reference's, equal to a fresh call's at the same
    thresholds, thread count, ERI route and build). ``run_rimp2``,
    ``run_ccsd`` and ``run_ccsd_t`` share the files: a reference saved by
    ``run_rimp2(scf_jk="exact")`` is read by ``run_ccsd``. A file is read
    only when it is the reference this call would solve (molecule, basis,
    spin, every SCF setting that moves its numbers, this build unless
    ``read_reference_other_build=True``); anything else, a missing or
    corrupted file included, raises ``InputError`` naming why, never a fresh
    SCF. CLI and Python files are not interchangeable.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_cc2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
) -> Cc2Result:
    """CC2 ground-state energy of a closed-shell RHF reference.

    Keeps the CCSD singles equation and takes the doubles to first order in
    the integrals dressed by the singles (Christiansen, Koch and Jørgensen,
    Chem. Phys. Lett. 243, 409 (1995)), with RI integrals from
    ``auxbasis``. Each iteration costs ``O(no^2 nv^2 naux)``, as RI-MP2
    does; the doubles are formed a block at a time and never stored. The
    singles are converged to 1e-8 and the energy to 1e-9 Hartree. Closed
    shell only; no gradient and no excitation energies (see `run_adc2`).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_adc2(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    n_roots: int = 5,
    conv_tol: float = 1e-6,
    omega_tol: float = 1e-8,
    max_iter: int = 100,
    max_newton: int = 30,
    max_space: int | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
) -> Adc2Result:
    """Strict ADC(2) singlet excitation energies on an RHF reference.

    Second-order algebraic diagrammatic construction of the polarization
    propagator, spin-adapted, with RI integrals from ``auxbasis``. The
    doubles block is diagonal, so the doubles are folded into a
    frequency-dependent singles matrix and each root is found by Newton
    iteration on its eigenvalue (symmetric Davidson inside, stopping at
    residual ``conv_tol``; Newton stops at ``|theta - omega| < omega_tol``).
    Cost per product is ``O(no^2 nv^2 naux)``, the RI-CC2 scaling; no
    doubles vector is stored between products. No oscillator strengths, no
    triplets, no ADC(2)-x or ADC(3). An unconverged root raises.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_adc3(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    n_roots: int = 5,
    conv_tol: float = 1e-6,
    max_iter: int = 100,
    max_space: int | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
) -> Adc3Result:
    """Strict ADC(3) singlet excitation energies on an RHF reference.

    Third-order algebraic diagrammatic construction of the polarization
    propagator, spin-adapted closed-shell form (PySCF ``radc_ee``), with
    every integral from one RI factorization over ``auxbasis``, held
    densely (``vvvv`` included). The singles block is third order and built
    once; the singles-doubles coupling (second order) and the doubles block
    (first order, with the ``vvvv`` ladder) are applied to each trial
    vector, and the non-symmetric Davidson of EOM-CCSD finds the roots
    (stopping at residual ``conv_tol``; the eigenvalue error is first order
    in it). Cost and memory are EOM-CCSD's: ``O(no^2 nv^4)`` per product and
    ``nv^4`` for ``vvvv``. No oscillator strengths, no triplets. An
    unconverged root raises.
    ``n_roots`` may be as large as the number of singlet singles and doubles;
    roots with a small ``singles_weight`` are double excitations, which are
    treated to first order only.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_eom_ccsd(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    n_roots: int = 5,
    conv_tol: float = 1e-6,
    max_iter: int = 100,
    max_space: int | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    ladder: str = "auto",
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
    properties: bool = False,
) -> EomCcsdResult:
    """EE-EOM-CCSD singlet excitation energies on an RHF reference.

    ``properties=True`` also solves the Lambda equations and the left
    eigenvectors and fills the oscillator strengths and dipoles.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    Spin-adapted CCSD (amplitudes converged to |dE| < 1e-10), then the lowest
    ``n_roots`` right eigenpairs of the similarity-transformed Hamiltonian on
    the singlet singles+doubles space by a non-symmetric Davidson stopping at
    residual ``conv_tol`` (the energy error is first order in it). An
    unconverged root raises. ``ladder`` is the CCSD ladder route as in
    ``run_ccsd``; the EOM products take the dense nv^4 ladder when its memory
    plan fits and an RI-panel one otherwise. No left vectors, so no
    oscillator strengths.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_ccsd_t(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    ladder: str = "auto",
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    read_reference_other_build: bool = False,
    relativistic: Literal["x2c1e"] | None = None,
    scf_df_guess: bool | None = None,
    fno_threshold: float | None = None,
    fno_retained: float | None = None,
    reference_file: str | None = None,
    scf_ri_k_local: float | None = None,
) -> CcResult:
    """CCSD(T): CCSD plus perturbative triples correction.

    A closed-shell molecule runs spin-adapted CCSD(T) on an RHF reference. An
    open-shell molecule (multiplicity > 1) runs spin-blocked UCCSD(T) on a
    UHF reference; ``CcResult.spin_components`` then holds the CCSD aa / ab /
    bb energies and the four (T) classes.

    ``ladder`` picks how the particle-particle ladder is evaluated:
    ``"auto"`` (default: dense when its memory plan fits the budget, RI
    otherwise), ``"dense"`` (in-core nv^4, four nv^4 buffers at the peak) or
    ``"ri"`` (integral-direct: at most one nv^4-sized panel at full width,
    narrower panels when the budget requires; same energy to round-off,
    1.3-1.5x slower per iteration). The route taken is on
    ``CcResult.ladder_route``. Any other value raises ValueError. An
    open-shell molecule accepts ``ladder="auto"`` only.

    ``fno_threshold`` / ``fno_retained`` (closed shell only, at most one):
    truncate the virtual space to the frozen natural orbitals of the MP2
    density and add back the second-order correction DeltaMP2 =
    E_MP2(all virtuals) - E_MP2(kept). ``fno_threshold=t`` keeps the natural
    virtuals with spin-summed occupation >= t (``0`` keeps all);
    ``fno_retained=f`` keeps the fewest holding a fraction ``f`` in (0, 1] of
    the total virtual occupation (``1`` keeps all). ``correlation_energy``
    includes DeltaMP2 and ``CcResult.fno`` reports what was truncated. The
    exact limit reproduces the canonical energy; any truncation is an
    approximation (not covered by the CCSD energy anchor) and the (T) of
    ``run_ccsd_t`` is evaluated in the kept space without a correction.
    A ValueError for an open-shell molecule or an out-of-range value.

    relativistic="x2c1e" (default None, nonrelativistic): the reference SCF
    uses the spin-free X2C-1e core Hamiltonian, as in run_rhf, and the
    correlation energy is evaluated on its orbitals (the CLI's
    [scf] relativistic for this kind). Energies only; an ECP atom raises
    ValueError.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_uhf` for an open-shell molecule) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.
    ``save_reference="ref.npz"`` writes the converged reference SCF to that
    file (the CLI's ``[scf] save_reference`` checkpoint); ``read_reference``
    reads one instead of solving it, and ``reference_file`` does both (reads
    the file when it exists, else solves the SCF and saves it there; a file
    for another calculation raises and is never overwritten), so a script
    killed in its correlated stage re-runs without re-solving the SCF. A
    read runs no SCF iteration and the
    correlated stage gets the stored orbitals bit for bit (its energy is the
    saving call's reference's, equal to a fresh call's at the same
    thresholds, thread count, ERI route and build). ``run_rimp2``,
    ``run_ccsd`` and ``run_ccsd_t`` share the files: a reference saved by
    ``run_rimp2(scf_jk="exact")`` is read by ``run_ccsd``. A file is read
    only when it is the reference this call would solve (molecule, basis,
    spin, every SCF setting that moves its numbers, this build unless
    ``read_reference_other_build=True``); anything else, a missing or
    corrupted file included, raises ``InputError`` naming why, never a fresh
    SCF. CLI and Python files are not interchangeable.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    *,
    route: str | None = None,
    local_fit: tuple[float, float] | None = None,
    propagator: tuple[float, float] | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    k_builder: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    memory_budget_gb: float | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
    with_gradient: bool = False,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
) -> RpaResult:
    """Direct RPA (dRPA) correlation energy on a closed-shell RHF reference, with
    nothing truncated: the RI approximation and the frequency grid are the only
    ones. Total energy = E_RHF + E_c^RPA.

    ``route`` picks how the one energy is computed:

    - "log-det" (default): the imaginary-frequency integral of
      ln det(1 + Pi) - tr Pi in the auxiliary basis.
    - "laplace" (7 points) or "laplace:N" (N = 3, 5, 7): the same integral with
      the energy denominator as a sum of exponentials in imaginary time, used at
      the low frequencies its points cover, with the exact denominator above
      them. Same cost as "log-det".
    - "imaginary-time": the same integral with the whole response function
      summed over 12 to 30 imaginary times. ``local_fit=(inner, outer)`` fits
      each localized occupied orbital on the auxiliary shells near it: whole
      within ``inner`` Angstrom of its centre, absent beyond ``outer``.
      ``propagator=(inner, outer)`` does the same for the pairs of occupied
      orbitals and needs ``local_fit``. Both are approximations, off unless
      given; (6, 9) with (8, 10) changed octane / def2-SVP by 2.2e-6 Hartree.
    - "plasmon": half the sum of the RPA excitation energies minus their
      uncoupled values, from one dense eigenvalue problem over all (occupied,
      virtual) pairs. No frequency grid. For small molecules: memory grows as
      N^4 and time as N^6. A run over the memory budget raises MemoryError
      before the SCF.

    ``n_quad`` / ``quadrature`` / ``u0`` set the frequency grid as in
    run_pdep_rpa (default: the 20-point elliptic rule) and raise with "plasmon".
    ``frozen_core``, the environment, SCF and reference-file keywords are
    run_pdep_rpa's. ``with_gradient=True`` adds the analytic nuclear gradient
    (``result.gradient()``) for route "log-det", with run_pdep_rpa's conditions
    on the reference. Everything after ``auxbasis`` is keyword-only.

    run_pdep_rpa also computes the dielectric eigenmodes and can truncate them.
    run_drpa solves the same energy by the ring amplitude equations.
    """
    ...

def run_u_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    *,
    route: str | None = None,
    reference: str | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    k_builder: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_k_local: float | None = None,
    scf_mom_after_iter: int | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
) -> RpaResult:
    """run_rpa for an open shell: direct RPA from the spin-summed response
    Pi_alpha + Pi_beta on a UHF reference (default) or a ROHF one
    (``reference="rohf"``, whose second-order singles are ``e_singles`` and part
    of ``total_energy``). ``route`` (all but "imaginary-time"), the grid and the
    reference keywords are run_rpa's; ``scf_mom_after_iter`` is run_uhf's mom_after_iter. No gradient.
    For the dielectric eigenmodes, their truncation, or a starting density use
    run_u_pdep_rpa.
    """
    ...

def run_laplace_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    *,
    n_laplace: int = 7,
    **kwargs: Any,
) -> RpaResult:
    """``run_rpa(route="laplace:N")`` with N = ``n_laplace`` (3, 5 or 7): the RPA
    energy with the energy denominator as a sum of exponentials in imaginary
    time. Dense matrices, nothing local or truncated. Every other keyword of
    run_rpa is accepted.
    """
    ...

def run_imaginary_time_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    **kwargs: Any,
) -> RpaResult:
    """``run_rpa(route="imaginary-time")``: the RPA energy with the response
    function summed over imaginary times. ``local_fit`` and ``propagator``,
    windows in Angstrom, make it local; without them nothing is left out. Every
    other keyword of run_rpa is accepted.
    """
    ...

def run_plasmon_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    **kwargs: Any,
) -> RpaResult:
    """``run_rpa(route="plasmon")``: the RPA energy from the RPA excitation
    energies, with no frequency grid. For small molecules. Every other keyword
    of run_rpa is accepted, except the grid's.
    """
    ...

def run_pdep_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    trunc_thresh: float | None = None,
    eigensolver_conv_thresh: float | None = None,
    run_diagnostics: bool = False,
    k_builder: str | None = None,
    chi0_sparsity: str | None = None,
    memory_budget_gb: float | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    external_field: tuple[float, float, float] | None = None,
    solvent: float | str | None = None,
    pcm_lebedev_order: int | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    properties: bool = False,
    export_npz: str | None = None,
    allow_partial_npz: bool = False,
    compute_esp: bool | None = None,
    compute_esp_surface: bool | None = None,
    esp_surface_vdw_scale: float | None = None,
    esp_surface_n_angular: int | None = None,
    compute_polarizability: bool | None = None,
    compute_electric_field: bool | None = None,
    compute_alpha_atomic: bool | None = None,
    compute_density_matrix: bool | None = None,
    compute_dipole: bool | None = None,
    compute_lowdin_charges: bool | None = None,
    compute_hirshfeld_charges: bool | None = None,
    compute_mulliken_charges: bool | None = None,
    compute_chelpg_charges: bool | None = None,
    compute_resp_charges: bool | None = None,
    compute_c6: bool | None = None,
    c6_source: str | None = None,
    c6_partition: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    export_eigpot_prefix: str | None = None,
    export_eigpot_count: int | None = None,
    cube_spacing: float | None = None,
    cube_margin: float | None = None,
    with_gradient: bool = False,
    with_inv_dielectric_freq: bool = False,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
    chi0_backend: str | None = None,
) -> PdepRpaResult:
    """PDEP-RPA (dielectric eigendecomposition RPA). For the energy alone, with
    nothing truncated, use run_rpa.

    DEFAULTS. Every dielectric mode is kept (``trunc_thresh=0``; a positive
    value drops modes) and chi0 is dense (``chi0_sparsity="boys"`` or
    ``"boys:<eps>"`` screens it on localized orbitals). ``chi0_backend`` is
    "dense" (the exact energy denominator) or "laplace" / "laplace:N"
    (run_rpa's Laplace form). ``quadrature`` is
    "elliptic" with ``n_quad`` = 20 points placed on the range of the orbital
    energy differences, which gives an estimate of the quadrature error
    (``elliptic_quadrature``). "gauss-legendre" and "chebyshev-tan" (scale
    ``u0``, default 0.5) and "minimax" have none; ``u0`` alone selects
    "gauss-legendre". Those three do not read the excitation energies.
    "minimax" is not a minimax rule: it is "gauss-legendre" with a tabulated
    scale (0.3 up to 8 points, 0.4 up to 16, 0.5 above). On the integral of
    e/(w^2 + e^2) it misses by 4e-7 or less for e between 0.3 and 3 Hartree at
    16 points and by 4.5% at e = 45 Hartree (2e-6 at 48 points). The error of
    "chebyshev-tan" falls only as 1/n_quad^2: 2e-3 at 20 points and 4e-4 at 48
    for e near 1 Hartree.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    point_charges / external_field / solvent embed the REFERENCE RHF, so the
    dielectric response is that of the molecule in its environment. Units match
    run_rhf: point_charges are (q, x, y, z) with q in e and positions in BOHR
    (Molecule.coords() is Angstrom -- convert first); external_field is
    (Ex, Ey, Ez) in atomic units (Hartree / (e * Bohr)). solvent and
    pcm_lebedev_order are as in run_rhf.

    df_j_aux / df_k_aux select density-fitted J / K for the reference SCF, with
    run_rhf's spellings. Unset is exact four-centre J/K.

    PROPERTIES. properties=True (or export_npz=) also computes the property
    bundle the CLI writes under ``[rpa]``, with the TOML key names and defaults
    (every compute_* is on except compute_esp_surface; c6_source "ts" by
    default, c6_partition unset = the source's default). The arrays appear on
    the result under their NPZ names (esp_atoms, alpha_tensor, alpha_atomic,
    alpha_ct, c6_iso, ...); one that was not requested or failed is None and a
    failure is listed in ``result.property_gaps``. Setting a compute_* /
    c6_* / esp_surface_* key without properties=True or export_npz= raises
    ValueError, as do unknown c6_source / c6_partition strings (before the SCF).

    export_npz=path writes the CLI's NPZ bundle. A requested property that
    failed raises RuntimeError AFTER the file is written, unless
    allow_partial_npz=True. export_eigpot_prefix=P writes the leading
    export_eigpot_count (default 10) eigenpotential densities as
    ``P_eigpot_NNN.cube`` on a grid of cube_spacing (0.2) / cube_margin (4.0)
    Bohr. Closed-shell only (the property bundle shares the CLI's code).

    GRADIENT. with_gradient=True also computes the analytic nuclear gradient of
    ``total_energy`` (the Z-vector relaxed RHF + RI-dRPA gradient the CLI's
    ``task = "optimize"`` uses), read with ``result.gradient()``: (natoms, 3),
    Hartree/Bohr, the Molecule's atom order, the same layout as
    ``RiMp2Result.gradient()``. It differentiates the full-rank dense Coulomb
    RPA on an exact four-centre closed-shell RHF reference; an unset
    scf_density_conv is 1e-9.
    These raise ValueError before any integral is computed: multiplicity > 1,
    a nonzero trunc_thresh, chi0_sparsity or chi0_backend other than "dense", k_builder="cosx",
    df_j_aux / df_k_aux, point_charges / external_field / solvent, properties /
    export_npz / compute_* / export_eigpot_*, and run_diagnostics.

    with_inv_dielectric_freq=True also returns the per-frequency
    inverse-dielectric matrices (``result.inv_dielectric_freq``,
    N_quad x M x M doubles, on scratch disk when they do not fit the memory
    budget). It keeps the static-eigenbasis route
    (``result.route``).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    An open-shell molecule (multiplicity > 1) raises RuntimeError; with
    with_gradient=True the gradient scope refuses it with ValueError before any
    integral is computed. Open-shell PDEP-RPA is run_u_pdep_rpa.
    """
    ...

def run_u_pdep_rpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    *,
    reference: str | None = None,
    dm0: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    trunc_thresh: float | None = None,
    eigensolver_conv_thresh: float | None = None,
    k_builder: str | None = None,
    chi0_sparsity: str | None = None,
    chi0_backend: str | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
    energy_only: bool = False,
    scf_mom_after_iter: int | None = None,
) -> PdepRpaResult:
    """Open-shell PDEP-RPA (U-PDEP-RPA): the RPA correlation energy from the
    spin-summed dielectric eps = I + Pi_alpha + Pi_beta, on a UHF reference
    (``reference="uhf"``, the default) or a ROHF one (``reference="rohf"``,
    semi-canonicalized per spin). The CLI's ``pdep-rpa`` kind on a molecule
    with multiplicity > 1 runs the same code. Every keyword is keyword-only.

    A closed-shell molecule is accepted (its UHF is the RHF and the energy is
    run_pdep_rpa's). Any other ``reference`` raises ValueError.

    The quadrature, truncation and eigensolver keywords and their defaults are
    run_pdep_rpa's (n_quad = 20 on the elliptic rule, trunc_thresh = 0).
    chi0_sparsity "boys" is closed-shell only and raises ValueError before the
    SCF.

    The reference SCF is solved here with run_uhf / run_rohf's settings
    (exact J/K unless df_j_aux / df_k_aux name an aux basis, with run_rhf's
    spellings; an unknown name raises ValueError before the SCF).
    ``scf_mom_after_iter`` is run_uhf's mom_after_iter (default 0: aufbau
    occupations). To use a reference converged
    elsewhere (another guess, another stationary point), pass its spin
    densities as ``dm0=(D_alpha, D_beta)``, checked as run_uhf checks it (traces
    must match the molecule's alpha / beta electron counts): a converged pair
    restarts at that solution in one or two iterations, including a closed-shell
    pair (no spin-symmetry-breaking turn is applied to a supplied density). A
    UHF reference holds the density's occupied set from the first iteration
    (``mom_reference="initial"``) unless ``scf_mom_after_iter`` is given, so a
    non-aufbau pair stays on its state; a
    ROHF reference has no such option and follows aufbau from the density's
    orbitals. Or store it with
    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=`` (run_u_gw's keywords; the file's identity
    holds the reference type, multiplicity and J/K route). dm0 together with
    a reference-file keyword raises ValueError.

    The result is a PdepRpaResult: ``rhf_energy`` holds the UHF / ROHF
    reference energy, ``total_energy`` = reference + ``e_rpa``, plus on a ROHF
    reference its second-order singles energy ``e_singles`` (the plain term,
    not rSE). ``energy_only=True`` with ``trunc_thresh=0`` skips the static
    eigensolve and lets both spins' B(P|ia) live on disk or be recomputed
    when memory is short (``route`` says "aux-basis-log-det"); the
    eigenpotential arrays are then empty. The property
    bundle, gradient and inverse-dielectric stack are not offered.
    """
    ...

def run_gw(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    method: str | None = None,
    xc: str | None = None,
    qp_mos: tuple[int, int] | None = None,
    max_ev_iter: int | None = None,
    ev_conv_thresh: float | None = None,
    pade_npts: int | None = None,
    qp_newton_damp: float | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    trunc_thresh: float | None = None,
    eigensolver_conv_thresh: float | None = None,
    k_builder: str | None = None,
    chi0_sparsity: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_j_precision: str | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    *,
    scf_ri_k_local: float | None = None,
    qp_continuation: str | None = None,
    contour_max_w_evals: int | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
) -> GwResult:
    """Closed-shell G0W0/COHSEX/evGW0/evGW on an RHF or RKS reference.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there), for the HF and the KS reference alike. The
    functional and its grids are part of the file's identity, and v_xc is
    rebuilt from the read density, so G0W0@KS on a read reference is bitwise
    the fresh run's. A KS reference the level-shift ladder converged beyond
    its first rung is not saved (a warning says so).

    Defaults: 48 Gauss-Legendre points with u0 = 1 for W, trunc_thresh = 0
    (full rank), ev_conv_thresh = 1e-4 Ha. The two
    are a pair: n_quad without u0 runs at u0 = 0.5.
    quadrature="minimax" and "chebyshev-tan" are described in run_pdep_rpa.
    quadrature="elliptic", the rule of the RPA energies, raises ValueError: its
    error bound does not cover the self-energy.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` (`run_dft` with `xc`) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    qp_continuation: "contour" (default), "hybrid" or "pade". "contour"
    evaluates Sigma_c on the real axis by contour deformation with the
    real-frequency W, exact for the given W at every state (within 3e-9 Ha
    of the exact real-axis roots on the validation sets) and costlier far
    from the gap; "pade" continues it from 18 imaginary-axis nodes
    (Thiele-Pade) for every state, which on KS references biases states
    within 0.6 Ha of the Fermi level by up to 0.24 eV; "hybrid" keeps
    Thiele-Pade for a state within 0.6 Ha of the Fermi level whose Pade root
    amplifies node noise by at most 1e6 and uses contour deformation for the
    others. Any other value raises
    ValueError. contour_max_w_evals caps the real-frequency W evaluations per
    contour-solved state (default 20000); a state that reaches it, or has no
    root of weight above one half, is reported unconverged.

    df_j_aux / df_k_aux (keyword-only): density-fitted J / K for the reference
    SCF, with run_rhf's spellings ("" / "exact" / "none" / "off" /
    "conventional" select four-centre integrals). Unset is exact, with and
    without ``xc``. A name that
    is not a bundled basis raises ValueError before the SCF. Both are part of a
    reference file's identity, so a file saved with RI-JK is read back only by
    a call naming the same aux bases (any other raises ValueError).
    """
    ...

def run_u_gw(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    reference: str | None = None,
    method: str | None = None,
    xc: str | None = None,
    qp_mos: tuple[int, int] | None = None,
    max_ev_iter: int | None = None,
    ev_conv_thresh: float | None = None,
    pade_npts: int | None = None,
    qp_newton_damp: float | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    trunc_thresh: float | None = None,
    eigensolver_conv_thresh: float | None = None,
    k_builder: str | None = None,
    chi0_sparsity: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_j_precision: str | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    *,
    scf_ri_k_local: float | None = None,
    qp_continuation: str | None = None,
    contour_max_w_evals: int | None = None,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
    scf_mom_after_iter: int | None = None,
) -> UGwResult:
    """Open-shell U-G0W0/U-COHSEX/U-evGW0/U-evGW on a UHF/ROHF (UKS/ROKS with
    ``xc``) reference.

    Same defaults as run_gw (48 Gauss-Legendre points, u0 = 1, trunc_thresh = 0).
    ``scf_mom_after_iter`` is run_uhf's mom_after_iter for the reference SCF
    (default 0: aufbau occupations).

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2. The file stores both spin blocks; its identity holds the
    reference type (UHF or ROHF), the multiplicity and the functional, so a
    file of another reference type is refused.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_uhf` / `run_rohf` (`run_uks` / `run_roks` with `xc`) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    qp_continuation: "contour" (default), "hybrid" or "pade". "contour"
    evaluates Sigma_c on the real axis by contour deformation with the
    real-frequency W, exact for the given W at every state (within 3e-9 Ha
    of the exact real-axis roots on the validation sets) and costlier far
    from the gap; "pade" continues it from 18 imaginary-axis nodes
    (Thiele-Pade) for every state, which on KS references biases states
    within 0.6 Ha of the Fermi level by up to 0.24 eV; "hybrid" keeps
    Thiele-Pade for a state within 0.6 Ha of the Fermi level whose Pade root
    amplifies node noise by at most 1e6 and uses contour deformation for the
    others. Any other value raises
    ValueError. contour_max_w_evals caps the real-frequency W evaluations per
    contour-solved state (default 20000); a state that reaches it, or has no
    root of weight above one half, is reported unconverged.

    df_j_aux / df_k_aux (keyword-only): density-fitted J / K for the reference
    SCF, with run_rhf's spellings ("" / "exact" / "none" / "off" /
    "conventional" select four-centre integrals). Unset is exact, with and
    without ``xc``. A name that
    is not a bundled basis raises ValueError before the SCF. Both are part of a
    reference file's identity, so a file saved with RI-JK is read back only by
    a call naming the same aux bases (any other raises ValueError).
    """
    ...

def run_bse_tda(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    trunc_thresh: float | None = None,
    eigensolver_conv_thresh: float | None = None,
    k_builder: str | None = None,
    chi0_sparsity: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    xc: str | None = None,
    scf_ri_j_precision: str | None = None,
    solver: str | None = None,
    n_roots: int | None = None,
    davidson_conv_tol: float | None = None,
    davidson_max_iter: int | None = None,
    solvent: float | str | None = None,
    pcm_solvation: str = "nonequilibrium",
    pcm_eps_optical: float | None = None,
    pcm_lebedev_order: int | None = None,
    pcm_state_specific: bool = False,
    pcm_full_self_energy: bool = False,
    scf_ri_k_local: float | None = None,
    *,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
) -> BseResult:
    """BSE-TDA singlet excitation energies on a closed-shell RHF reference.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    ``xc``: ``None`` (default) is the G0W0@HF route. Setting it (e.g. ``"pbe0"``) runs
    the closed-shell KS-DFT solver first and builds the BSE on that starting point:
    G0W0@KS quasiparticle energies (Sigma_x - v_mf inside the QP equation, v_mf including
    the exact-exchange part of a hybrid, as ``run_gw(xc=)``), the KS orbitals and the RPA
    screening on the KS energies; the kernel has no exchange-correlation term. A
    different approximation from the HF route, not a refinement of it: the starting point
    moves the excitation energies, typically by an eV or more. ``scf_ri_j_precision`` is
    read only with ``xc``. The certificate of an ``xc`` run is ungraded (G0W0@KS checked
    against PySCF ``gw_ac``, the BSE assembly against an independent numpy BSE on H2O /
    cc-pVDZ with PBE0; no excitation energy compared with a published BSE code).

    ``solver``: ``None`` or ``"dense"`` builds the dense ``(nocc*nvir)^2`` matrices and
    returns every root. ``"davidson"`` is matrix-free and returns only the lowest
    ``n_roots`` (default 8): the Coulomb term runs through the RI factors and the screened
    exchange through the same factors plus the PDEP modes (``trunc_thresh`` truncates them),
    so memory scales with ``(N_aux + N_pdep) * nmo^2`` instead of ``(nocc*nvir)^2``. The
    roots and oscillator strengths reproduce the dense ones to ``davidson_conv_tol`` (residual
    norm in Ha, default 1e-6) within ``davidson_max_iter`` (default 100); a root that does not
    converge raises. ``n_roots``, ``davidson_conv_tol`` and ``davidson_max_iter`` are refused
    with the dense solver.

    ``solvent``, ``pcm_solvation``, ``pcm_eps_optical``, ``pcm_lebedev_order``: IEF-PCM implicit
    solvent with the arguments and defaults of ``run_tddft``. The reference SCF is solvated and
    the singlet ``2 L^T Q L`` response term (optical dielectric by default, the static one with
    ``pcm_solvation="equilibrium"``) is added to A and B. By default the solvent enters nowhere
    else: the G0W0 self-energy and the screened direct term carry none, so that is the
    exchange-like local-field part of a PCM response only. ``pcm_state_specific=True`` adds the
    rest: a diagonal polarisation self-energy shift of every orbital of the window
    (``eps_qp += Z * Sigma_pol``, ``Sigma_pol = -r_pp/2`` occupied, ``+r_pp/2`` virtual,
    ``r_pp = L_pp^T Q L_pp``, both shrinking the gap) and the solvent's screening of the
    electron-hole attraction (``-L^T Q L`` on ``(ab|ij)`` in A and ``(ib|aj)`` in B), all at the
    response dielectric. With ``Z = 1`` (the shifts are weighted by each orbital's ``Z``, the direct term is not) they are the polarisation energy of the exciton's difference
    density. It is a diagonal-in-orbitals approximation (no off-diagonal self-energy, no
    frequency dependence, the reference's ground-state reaction field is not subtracted) and is
    compared with no other code. Needs ``solvent=``. ``result.pcm_response_epsilon`` is the
    term's dielectric and ``result.pcm_state_specific`` says which model ran.
    ``pcm_full_self_energy=True`` (needs ``pcm_state_specific=True``) replaces each orbital's
    ``n = p`` self-energy by the full static COHSEX direct sum over the window,
    ``Sigma_p = (sum_a r_pa - sum_i r_pi) / 2`` (screened exchange plus Coulomb hole); the direct
    kernel term is unchanged. ``result.pcm_full_self_energy`` says which ran.

    df_j_aux / df_k_aux: density-fitted J / K for the reference SCF, with
    run_rhf's spellings. Unset is exact four-centre J/K.
    """
    ...

def run_bse_full(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    trunc_thresh: float | None = None,
    eigensolver_conv_thresh: float | None = None,
    k_builder: str | None = None,
    chi0_sparsity: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    xc: str | None = None,
    scf_ri_j_precision: str | None = None,
    solver: str | None = None,
    n_roots: int | None = None,
    davidson_conv_tol: float | None = None,
    davidson_max_iter: int | None = None,
    solvent: float | str | None = None,
    pcm_solvation: str = "nonequilibrium",
    pcm_eps_optical: float | None = None,
    pcm_lebedev_order: int | None = None,
    pcm_state_specific: bool = False,
    pcm_full_self_energy: bool = False,
    scf_ri_k_local: float | None = None,
    *,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
) -> BseResult:
    """Full (non-Tamm-Dancoff) BSE singlet excitation energies on a closed-shell
    RHF reference: ``run_bse_tda``'s G0W0@HF quasiparticles, static W and window,
    with the B block (2(ia|bj) - (ib|W|aj)) that couples excitations to
    de-excitations, solved in the Casida form. Same arguments and refusals as
    ``run_bse_tda`` (one shared driver); ``result.method == "full"``. An
    unstable kernel (A-B not positive definite, Omega^2 < 0) raises. Dense
    storage of about 9 (nocc*nvir)^2 doubles.

    Validated against an independent numpy BSE on the same quasiparticle
    energies (H2O, NH3 / cc-pVDZ, H2O / aug-cc-pVDZ), whose A/B/Casida
    conventions match PySCF ``tdscf.TDHF``; not against a published BSE code, so
    the certificate (capability ``"bse"``) is ungraded.

    ``xc`` and ``scf_ri_j_precision`` as for ``run_bse_tda``: with ``xc`` the coupled
    problem is solved on G0W0@KS quasiparticle energies and KS orbitals.

    ``solver``: ``None`` or ``"dense"`` builds the dense ``(nocc*nvir)^2`` matrices and
    returns every root. ``"davidson"`` is matrix-free and returns only the lowest
    ``n_roots`` (default 8): the Coulomb term runs through the RI factors and the screened
    exchange through the same factors plus the PDEP modes (``trunc_thresh`` truncates them),
    so memory scales with ``(N_aux + N_pdep) * nmo^2`` instead of ``(nocc*nvir)^2``. The
    roots and oscillator strengths reproduce the dense ones to ``davidson_conv_tol`` (residual
    norm in Ha, default 1e-6) within ``davidson_max_iter`` (default 100); a root that does not
    converge raises. ``n_roots``, ``davidson_conv_tol`` and ``davidson_max_iter`` are refused
    with the dense solver.

    ``solvent``, ``pcm_solvation``, ``pcm_eps_optical``, ``pcm_lebedev_order``: IEF-PCM implicit
    solvent with the arguments and defaults of ``run_tddft``. The reference SCF is solvated and
    the singlet ``2 L^T Q L`` response term (optical dielectric by default, the static one with
    ``pcm_solvation="equilibrium"``) is added to A and B. By default the solvent enters nowhere
    else: the G0W0 self-energy and the screened direct term carry none, so that is the
    exchange-like local-field part of a PCM response only. ``pcm_state_specific=True`` adds the
    rest: a diagonal polarisation self-energy shift of every orbital of the window
    (``eps_qp += Z * Sigma_pol``, ``Sigma_pol = -r_pp/2`` occupied, ``+r_pp/2`` virtual,
    ``r_pp = L_pp^T Q L_pp``, both shrinking the gap) and the solvent's screening of the
    electron-hole attraction (``-L^T Q L`` on ``(ab|ij)`` in A and ``(ib|aj)`` in B), all at the
    response dielectric. With ``Z = 1`` (the shifts are weighted by each orbital's ``Z``, the direct term is not) they are the polarisation energy of the exciton's difference
    density. It is a diagonal-in-orbitals approximation (no off-diagonal self-energy, no
    frequency dependence, the reference's ground-state reaction field is not subtracted) and is
    compared with no other code. Needs ``solvent=``. ``result.pcm_response_epsilon`` is the
    term's dielectric and ``result.pcm_state_specific`` says which model ran.
    ``pcm_full_self_energy=True`` (needs ``pcm_state_specific=True``) replaces each orbital's
    ``n = p`` self-energy by the full static COHSEX direct sum over the window,
    ``Sigma_p = (sum_a r_pa - sum_i r_pi) / 2`` (screened exchange plus Coulomb hole); the direct
    kernel term is unchanged. ``result.pcm_full_self_energy`` says which ran.

    df_j_aux / df_k_aux: density-fitted J / K for the reference SCF, with
    run_rhf's spellings. Unset is exact four-centre J/K.
    """
    ...

def run_tdhf_static_polarizability(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None,
    xc: str,
    scissor: float | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    quadrature: str | None = None,
    u0: float | None = None,
    trunc_thresh: float | None = None,
    eigensolver_conv_thresh: float | None = None,
    k_builder: str | None = None,
    chi0_sparsity: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_j_precision: str | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
    *,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
) -> TdhfStaticPolarizabilityResult:
    """RPAx@KS static polarizability (omega=0). xc is REQUIRED.

    Not validated: water/cc-pVDZ/PBE at scissor=0.36 gives 5.20 a.u. vs DOSD
    9.64 (46% low). At the default scissor=0.0 the kernel is often unstable
    and the call raises on a negative alpha diagonal; use scissor ~0.3-0.4 Ha.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_dft` solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    df_j_aux / df_k_aux: density-fitted J / K for the reference SCF, with
    run_rhf's spellings. Unset is exact four-centre J/K.
    """
    ...

class RtResult:
    """Result of `run_rt_tddft`: `n_steps + 1` samples from t = 0 (after the
    kick, if there is one). Atomic units."""

    @property
    def scf_energy(self) -> float: ...
    @property
    def times(self) -> NDArray[np.float64]: ...
    @property
    def dipole(self) -> NDArray[np.float64]:
        """Total dipole moment about the coordinate origin, (n_samples, 3)."""
    @property
    def energy(self) -> NDArray[np.float64]:
        """Energy without the field interaction, nuclear repulsion included."""
    @property
    def field(self) -> NDArray[np.float64]:
        """Applied field, (n_samples, 3); a delta kick is not sampled."""
    @property
    def electrons(self) -> NDArray[np.float64]: ...
    @property
    def idempotency_error(self) -> NDArray[np.float64]: ...
    @property
    def midpoint_builds(self) -> int: ...
    @property
    def density_cubes(self) -> list[tuple[float, str]]:
        """(time, path) of each density cube file, in time order."""
    @property
    def certificate(self) -> dict[str, Any]: ...
    def spectrum(
        self, damping: float | None = None, omega_max: float = 2.0, n_omega: int = 2001
    ) -> tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.float64]]:
        """(omega, polarizability, strength) along the kick of a delta-kick run.
        `damping` defaults to 4 / (total time)."""

def run_rt_tddft(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str | None = None,
    **kwargs: Any,
) -> RtResult:
    """Real-time Hartree-Fock or Kohn-Sham propagation of a closed-shell
    molecule with fixed nuclei. The other arguments are keywords, in atomic
    units; an unknown one raises TypeError.

    field: str = "kick"  ("kick", "cw", "gaussian" or "off")
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    strength: float | None = None  (kick; 1e-3)
    amplitude, omega, phase: float | None = None  (cw and gaussian)
    center, width: float | None = None  (gaussian)
    dt: float = 0.05
    n_steps: int = 1000
    midpoint_tol: float = 1e-9
    midpoint_max_iter: int = 50
    density_cubes: str | os.PathLike[str] | None = None
        Path prefix: write the electron density (e/Bohr^3) of every
        density_every-th step to <prefix>_density_<step>.cube. A second thread
        writes them during the run. The directory must exist.
    density_every: int = 20
    cube_spacing: float = 0.3  (Bohr)
        Fine for pictures and differences between cubes; too coarse near the
        nuclei to integrate a single cube (use 0.15).
    cube_margin: float = 4.0  (Bohr, around the atoms)
    scf_max_iter: int | None = None
    scf_energy_conv, scf_density_conv: float | None = None
    grid_radial, grid_angular: int | None = None
    grid_prune, grid_partition: str | None = None
    grid_weight_cut: float | None = None
    point_charges: list[tuple[float, float, float, float]] | None = None
    """

def run_tddft(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    functional: str | None = None,
    n_roots: int = 3,
    method: str = "tda",
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    grid_radial: int | None = None,
    grid_angular: int | None = None,
    grid_prune: str | None = None,
    grid_weight_cut: float | None = None,
    scf_ri_j_precision: str | None = None,
    solver: str = "auto",
    spin: str = "singlet",
    reference: str = "auto",
    scf_df_guess: bool | None = None,
    point_charges: list[tuple[float, float, float, float]] | None = None,
    smeared_charges: list[tuple[float, float, float, float, float]] | None = None,
    solvent: float | str | None = None,
    pcm_solvation: str = "nonequilibrium",
    pcm_eps_optical: float | None = None,
    pcm_lebedev_order: int | None = None,
    amplitudes: bool = False,
    atom_character: str | Sequence[str] | None = None,
    memory_budget_gb: float | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    kernel: str = "full",
    grid_partition: Literal["ssf", "becke"] | None = None,
    scf_ri_k_local: float | None = None,
    *,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
) -> TddftResult:
    """Linear response on an RHF/RKS or UHF/UKS reference. functional=None runs on an RHF
    reference (CIS for method="tda"/"cis", TDHF for "casida"/"rpa"/"tddft"/
    "tdhf"); a functional converges that KS reference (exact
    four-centre J and K) and adds the (ia|f_xc|jb) kernel block to A (and B
    for Casida) on the same grid.

    kernel: "full" (default) or "hartree" (alias "drpa"): the direct RPA /
    time-dependent Hartree response, A = de + 2(ia|jb), B = 2(ia|jb), with no
    exact exchange and no f_xc, on the orbitals and orbital energies of the
    reference (HF with functional=None; a functional then sets only the
    orbitals). method="tda" is the Tamm-Dancoff form, "casida" the full one.
    Closed-shell singlets only: triplet, unrestricted and solvent= raise
    ValueError. TddftResult.kernel and .fxc_included report it.

    Grid: the grid_* kwargs and their defaults are run_dft's: 150x434 for a
    meta-GGA (SCAN, r2SCAN, TPSS, or a hybrid such as TPSSh, M06-2X), 75x302
    for every other functional. On 75x302 r2SCAN water roots sit up to
    1.4e-3 eV from a flat 200x974 grid; on 150x434, within 1e-4 eV.
    With functional=None a grid_* kwarg is a
    ValueError. TddftResult.grid reports the grid used.

    Range-separated hybrids (e.g. "HYB_GGA_XC_CAM_B3LYP", "HYB_GGA_XC_WB97X")
    take c_sr, c_lr and omega from libxc; the long-range exchange in the
    response uses a second RI tensor set fitted in the erf(omega r)/r metric.
    VV10 functionals raise ValueError (no complete kernel); there is no
    kernel-less DFT result.

    spin: "singlet" (default) or "triplet" (no Coulomb term, the
    f_aa - f_ab kernel, oscillator strengths exactly 0). A triplet Casida
    problem with Omega^2 < 0 (a triplet instability of the reference) raises.
    Any other value is a ValueError. Coulomb/exchange response
    integrals are RI over `auxbasis`. `scf_max_iter`, `scf_energy_conv`,
    `scf_density_conv` set the reference SCF as in `run_rhf` (defaults unchanged
    when omitted).

    solver: "dense" (full A, B and eigh), "davidson" (matrix-free block
    Davidson; an unconverged root raises) or "auto" (dense up to
    nocc*nvir = 200, Davidson above). Any other value is a ValueError.
    TddftResult.solver and .residuals report what ran.

    reference: "auto" (default: restricted for a singlet molecule, UHF/UKS
    for multiplicity > 1), "restricted" (alias "rhf"/"rks"; a ValueError on an
    open-shell molecule) or "unrestricted" (alias "uhf"/"uks"; also accepted
    for a closed-shell molecule, where the roots are the restricted singlets
    and triplets together). An unrestricted run solves the spin-conserving
    alpha/beta problem for every functional class above, including
    meta-GGAs and hybrid meta-GGAs, reports <S^2> per root in
    TddftResult.s2, and refuses spin="triplet" with a ValueError. ROHF/ROKS
    references are not offered.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2, for each reference above. The functional, grid and
    range-separation omega are part of the file's identity, and the f_xc
    kernel is rebuilt from the read density. An RKS reference the level-shift
    ladder converged beyond its first rung is not saved (a warning says so).

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` / `run_uhf` (`run_dft` / `run_uks` with `functional`) solves.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    point_charges / smeared_charges: fixed classical charges around the molecule,
    the (q, x, y, z) and (q, x, y, z, width) tuples of `run_rhf` (charges in e,
    coordinates and widths in Bohr, not Angstrom; width as in `run_rhf`). They are
    added to the reference SCF's core Hamiltonian and reach the roots through its
    orbitals and orbital energies; the response kernel has no core-Hamiltonian
    term and is unchanged. This is electrostatic embedding: the electrochromic
    shift of a chromophore in a fixed field (an aptamer pocket's or a solvent
    snapshot's partial charges). The charges do not respond to the excitation
    (no polarizable or PCM response). None or an empty list is the vacuum run,
    bit for bit, and so is a list of zero charges. TDA and Casida, singlets and
    triplets, RHF/RKS and UHF/UKS, HF, GGA, hybrid and range-separated hybrid
    functionals match PySCF `qmmm.mm_charge` to <= 5.2e-7 eV (water, formaldehyde,
    4-hydroxybenzaldehyde, NH2 / 6-31G, up to 96 charges; see the embedded TDDFT
    row of the validation page). For a `QmmmSystem`, pass
    `point_charges=sys.point_charges()` (and `smeared_charges=` for
    Gaussian-smeared MM sites) with the QM region as `mol`.

    solvent / pcm_solvation / pcm_eps_optical / pcm_lebedev_order: IEF-PCM
    implicit solvation. `solvent` is a dielectric constant or a solvent name, as in
    `run_dft` (None = vacuum); `pcm_lebedev_order` as in `run_dft`. The reference SCF
    carries the static-dielectric reaction field, and the solvent polarisation
    induced by each transition density is added to A and B (linear-response PCM).
    pcm_solvation="nonequilibrium" (default, the convention for vertical absorption)
    builds that term at the optical dielectric: `pcm_eps_optical`, or n^2 of a named
    solvent (water 1.3328^2 = 1.776). A numeric `solvent` needs `pcm_eps_optical`.
    "equilibrium" builds it at the static dielectric. Restricted triplets get no
    kernel term (no charge displacement). No state-specific correction. Roots
    match PySCF `TDSCFWithSolvent` on PySCF's cavity to <= 2e-5 eV (formaldehyde,
    4-formylphenolate, the DFHBI phenolate, NH2 / 6-31G; see the TDDFT IEF-PCM
    row of the validation page). TddftResult.pcm_* report what ran.

    amplitudes: True keeps X (and Y for Casida) per root in
    TddftResult.x_amplitudes / y_amplitudes (n_roots x dim; large). The
    transition dipoles and the dominant i -> a pairs are always reported.

    atom_character: "mulliken" or "lowdin", or a sequence of both, adds
    TddftResult.hole_weights and particle_weights, (n_roots, n_atoms) arrays
    whose rows sum to 1, so "is this root on atoms 0..30?" needs no second SCF.
    A sequence reports every scheme in hole_weights_by_partition /
    particle_weights_by_partition from one response solve, bit-identical to
    separate single-scheme runs; hole_weights is then the first scheme asked
    for, and a repeated scheme is ignored. Opt-in: it costs the AO overlap, one
    S^1/2 for Loewdin, and O(nbasis * nmo^2) per root and scheme. Both
    partitions are conventions, not observables; see the TDDFT state-character
    section of the methods page.

    memory_budget_gb: ceiling (GiB) on the response's declared allocations. A run whose
    plan exceeds it raises MemoryBudgetError with a per-term breakdown BEFORE the first
    large allocation, so an over-large job fails in seconds instead of climbing until it
    is killed. It binds the dense (ia, jb) matrices or the Davidson subspace, the RI
    3-index build and the f_xc grid values, and not the reference SCF. Omitted, the
    ceiling is the resolved default (FERRIC_MEM_BUDGET_GB, a cgroup limit, or total RAM).
    TddftResult.memory_projected_peak_gb reports what was declared; it is a lower bound on
    the process peak, measured at 1.5 to 3.0 times smaller (see the methods page).

    df_j_aux / df_k_aux: density-fitted J / K for the reference SCF, with
    run_rhf's spellings. Unset is exact four-centre J/K.
    """
    ...

def run_double_hybrid(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    kind: str = "b2plyp",
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_ri_j_precision: str | None = None,
    dispersion: str | None = None,
    unrestricted: bool = False,
    lambda_: float | None = None,
    omega: float | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
    omega_ang: float | None = None,
    omega_bohr: float | None = None,
    *,
    df_j_aux: str | BasisSet | None = None,
    df_k_aux: str | BasisSet | None = None,
) -> DoubleHybridResult:
    """Double hybrid. MP2-based: kind="b2plyp" (Grimme 2006) or "dsd-pbep86"
    (Kozuch and Martin 2013, no dispersion: 0.72 HF, 0.28 PBE, 0.44 P86,
    c_os 0.51, c_ss 0.36).

    kind="wb97x-l-v" is the CLI's method.kind = "wb97x-l-v": the functional's
    own RKS reference, then lambda-scaled short-range LinLCCD(hh) with
    erfc(omega r)/r. ``lambda_`` (default 0.6, in [0, 1]) and ``omega``
    (default 0.1 Bohr^-1) override the published parameters; they raise
    ValueError for the MP2 kinds. Closed-shell only (unrestricted=True or
    multiplicity > 1 raises), and dispersion= raises: VV10 inside the
    functional is its dispersion. The result reports the one correlation
    term as e_os with c_os = lambda_ and e_ss = c_ss = 0, so
    total_energy = e_ks + c_os * e_os + c_ss * e_ss for every kind.

    ``dispersion="d3bj"`` (or ``"d3(bj)"``) selects the kind's published
    D3(BJ) set and adds the D3(BJ) energy: B2PLYP-D3(BJ) keeps B2PLYP's
    coefficients; DSD-PBEP86-D3(BJ) is the refit set of Kozuch and Martin
    (2013): 0.69 HF, 0.31 PBE, 0.44 P86, c_os 0.52, c_ss 0.22, D3(BJ) s6 0.48,
    a1 0, s8 0, a2 5.6. Other values raise ValueError.

    The reference is a UKS when ``mol.multiplicity > 1`` or ``unrestricted``
    is True (a singlet UKS equals the RKS route); the PT2 term then uses the
    unrestricted RI-MP2 spin components: E_OS = alpha-beta, E_SS =
    alpha-alpha + beta-beta.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_dft` (`run_uks` for the unrestricted route) solves.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).

    `omega_ang` (1/Angstrom) and `omega_bohr` (1/Bohr) name the unit; give one.
    A bare `omega` is read in 1/Bohr and raises a FutureWarning.

    df_j_aux / df_k_aux: density-fitted J / K for the reference SCF, with
    run_rhf's spellings. Unset is exact four-centre J/K.
    """
    ...

def run_drpa(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    local: str | None = None,
    eps: float | None = None,
    compute_reference: bool | None = None,
    diis: int | None = None,
    eps_rtol_factor: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
    switch_ratio: float | None = None,
    fock_screen: bool | None = None,
    lambda_boys: float | None = None,
    localization: str | None = None,
    integral_direct: bool | None = None,
    aux_radius: float | None = None,
    virt_radius: float | None = None,
    ao_tail: float | None = None,
    schwarz_skip: float | None = None,
    gate_cal: float | str | None = None,
) -> dict[str, object]:
    """Direct RPA (dRPA@HF) by the drCCD Riccati solve, closed-shell.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).

    Exact by default (eps = 0, anchored to the canonical plasmon formula);
    raises MemoryError before the SCF when the exact solve cannot fit (use
    run_rpa instead). local="amplitude-threshold"
    with eps (required) runs the local approximation; compute_reference and
    eps_rtol_factor are local-only. The dict carries "local": None (exact)
    or the local model dict, and "certificate": the validation certificate
    dict (capability "drpa"; schema of ``RhfResult.certificate``; a finite eps
    or an unconverged fixed point is not graded). "diis_storage" says where the
    DIIS history was: "memory", or "disk" when the memory budget did not hold it
    or ``ferric.set_storage`` asked for it (the same energy, bit for bit); None
    with ``diis=0``.

    ``switch_ratio`` (default 2.0, local runs only) is the width of the
    smooth cutoff: elements from ``eps`` on are whole, those up to
    ``eps / switch_ratio`` are dropped. 1.0 is the sharp mask, whose
    energy steps as the atoms move.

    ``fock_screen`` (default True, local runs only) also keeps an element
    whose integral is small and whose amplitude is large through the Fock
    matrix, as in ``run_rimp2``. False reads the integrals alone.

    ``lambda_boys`` (Bohr^2/Ha^2, default 10, local runs only) is the weight
    of the orbital energies in the occupied localization, as in
    ``run_rimp2``. 0 is plain Boys. If its optimiser misses its target, the
    run goes on with the orbitals reached and adds a warning to
    ``certificate["warnings"]``.

    With an ECP basis set the ECP is applied to the molecule; the amplitude solver
    leaves the core it replaces out of the minimal basis that defines its valence
    virtuals.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_drpa_distributed(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    n_quad: int | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
) -> dict[str, object]:
    """The untruncated closed-shell dRPA@HF energy over MPI ranks, with
    ``B(P|ia)`` cut by auxiliary rows: no rank holds all of it. Run the script
    under ``mpirun`` with an MPI build and call this on EVERY rank with the same
    arguments; every rank returns the same energy. On one rank, or without MPI,
    it is the serial energy.

    Each rank keeps its rows in memory, on scratch disk or recomputes them, as
    ``memory_budget_gb`` allows: it is per rank, so ``N`` ranks on one node may
    use ``N`` times as much. Unset, each rank takes its share of the node's free
    memory. The response matrix of
    a frequency is factored by one rank, which needs ``16 naux**2`` bytes
    whatever the number of ranks. An error on one rank is raised on every rank.

    Keys: ``e_rpa``, ``total_energy`` (Hartree), ``ranks``, ``distributed``
    (False on one rank), and for this rank ``aux_rows`` ``(p0, p1)``, ``tier``,
    ``bytes_sent`` and ``planned_peak_bytes`` (None, or 0 bytes sent, when not
    distributed). ``n_quad``: imaginary frequencies, default that of the exact
    dRPA energy. ``frozen_core`` as in ``run_drpa``."""
    ...

def run_drpa_scan(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None,
    eps_list: list[float],
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    compute_reference: bool | None = None,
    diis: int | None = None,
    eps_rtol_factor: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    scf_ri_k_local: float | None = None,
    switch_ratio: float | None = None,
    fock_screen: bool | None = None,
    lambda_boys: float | None = None,
    localization: str | None = None,
) -> list[dict[str, object]]:
    """The LOCAL (amplitude-threshold) dRPA over a list of eps values, one
    SCF and one localized assembly. Each dict carries "local" and the
    "certificate" `run_drpa(local=..., eps=...)` returns at that point.

    ``switch_ratio``, ``fock_screen``, ``lambda_boys``: as in ``run_drpa``.

    With an ECP basis set the ECP is applied to the molecule; the amplitude solver
    leaves the core it replaces out of the minimal basis that defines its valence
    virtuals.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def run_rpax(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None,
    rhf: RhfResult,
    frozen_core: int | str | None = None,
    operator: str
    | tuple[str, float]
    | tuple[str, float | None, float | None]
    | None = None,
) -> dict[str, object]:
    """RPAx (TDHF kernel) correlation energy on a closed-shell RHF result,
    ``1/2 [E_pl(singlet) + 3 E_pl(triplet)]`` by the dense plasmon formula.

    ``operator``: ``"coulomb"`` (default), ``("erf", omega)``,
    ``("erfc", omega)``, or ``("terf"|"terfc", omega, r0)``; omega in
    Bohr^-1, r0 in Bohr. J, J' and X' all use it.

    ``auxbasis``: a fitting basis selects the RI route (the default use);
    ``None`` selects exact four-centre integrals (nbas^4 memory, small
    molecules, Coulomb/erf/erfc only). Both routes factor J, J' and X' the
    same way, so the second-order term is the MP2 of the chosen route.

    The dict carries ``e_corr``, ``e_singles`` (None here: the reference is
    RHF) and ``total_energy`` (None when a channel is
    unstable, never NaN), ``rhf_energy``, ``second_order`` (equal to RI-MP2),
    ``mp2``, ``route`` (``"ri"`` or ``"exact"``), ``stable``, ``channels`` (``channel``, ``weight``, ``plasmon``,
    ``second_order``, ``min_omega_sq``, ``min_eig_a_plus_b``,
    ``min_eig_a_minus_b``, ``zero_modes_a_plus_b`` and
    ``zero_modes_a_minus_b`` (eigenvalues within 1e-4 Eh of zero, set to
    zero), ``max_abs_zero_mode``, ``zero_mode_overlap`` (None unless both
    matrices have some), ``stable``) and ``certificate`` (capability
    ``"rpax"``). Dense (no*nv)^2 channels under the global memory pool.
    """
    ...

def run_u_rpax(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    frozen_core: int | str | None = None,
    operator: str
    | tuple[str, float]
    | tuple[str, float | None, float | None]
    | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
) -> dict[str, object]:
    """Open-shell RPAx (TDHF kernel) correlation energy on a UHF reference.

    The open-shell sibling of ``run_rpax`` (which takes a pre-solved closed-shell
    ``RhfResult``): this function solves its own UHF reference (multiplicity > 1, or a
    closed shell treated as UHF), then sums the plasmon energies of the
    spin-conserving and spin-flip exchange channels, ``ferric_rpa::rpax_on_uhf``. The
    reference is always converged UHF: ROHF and Kohn-Sham orbitals are refused by name,
    and the dense (no*nv)^2 memory plan is checked before the SCF.

    ``operator``, the dict keys and the channel records are ``run_rpax``'s, with the
    channels named ``spin-conserving-exchange`` and ``spin-flip-exchange``;
    ``uhf_energy`` replaces ``rhf_energy`` and ``route`` is always ``"ri"``.

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2. ``scf_df_guess``: run_rimp2's (blocked on an open shell).
    """
    ...

def run_linlccd(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet | None = None,
    variant: str | None = None,
    local: str | None = None,
    eps: float | None = None,
    compute_reference: bool | None = None,
    frozen_core: int | str | None = None,
    k_builder: str | None = None,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    scf_df_guess: bool | None = None,
    save_reference: str | None = None,
    read_reference: str | None = None,
    reference_file: str | None = None,
    read_reference_other_build: bool = False,
    scf_ri_k_local: float | None = None,
    switch_ratio: float | None = None,
    fock_screen: bool | None = None,
    lambda_boys: float | None = None,
    localization: str | None = None,
    integral_direct: bool | None = None,
    aux_radius: float | None = None,
    virt_radius: float | None = None,
    ao_tail: float | None = None,
    schwarz_skip: float | None = None,
    gate_cal: float | str | None = None,
) -> dict[str, object]:
    """Linearized ladder CCD, closed-shell RHF or open-shell UHF. variant: "hh" (default),

    ``save_reference=`` / ``read_reference=`` / ``reference_file=`` /
    ``read_reference_other_build=``: the reference SCF through a file, as on
    run_rimp2 (``reference_file`` reads the file when it exists, else solves
    the SCF and saves it there).
    "drivers-only" or "full". Exact by default; local="amplitude-threshold"
    with eps (required) runs the local approximation (compute_reference adds
    the exact energy as local["e_corr_exact"]). The dict carries "local" and
    "certificate" (capability "linlccd"; schema of ``RhfResult.certificate``).

    ``switch_ratio``, ``fock_screen``, ``lambda_boys``: as in ``run_drpa``.

    An open-shell molecule (multiplicity > 1) runs the spin-blocked RI solver on a UHF
    reference: variant "hh" or "drivers-only" (the two with an independent reference
    test; "full" is refused), canonical RI only (``local=`` is refused), the memory plan
    checked before the SCF; a reference that is not converged UHF is refused by name.
    "rhf_energy" is then the UHF energy; the dict's "reference" is "rhf" or "uhf".

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_rhf` solves.
    `local="amplitude-threshold"` leaves the core an ECP replaces out of the minimal
    basis that defines its valence virtuals.
    `frozen_core` counts orbitals of the valence occupied space, after the ECP has
    removed its core.
    Pass `"auto"` for the standard small-core count of this molecule (what
    `Molecule.auto_frozen_core` reports), an int for exactly that many orbitals, or omit it
    to correlate every occupied orbital.

    scf_df_guess: run_rimp2's (run_rhf's df_guess rule on the reference SCF).
    """
    ...

def tune_omega(
    mol: Molecule,
    basis_set: BasisSet,
    functional: str,
    omega_lo: float | None = None,
    omega_hi: float | None = None,
    omega_tol: float | None = None,
    max_evals: int | None = None,
    continuation: bool | None = None,
    branch_tol: float | None = None,
    check_cation_stability: bool | None = None,
    memory_budget_gb: float | None = None,
) -> dict[str, object]:
    """Optimal tuning of range-separation omega for an RSH functional.

    ``converged`` is True when ``omega`` is a root of J to within ``omega_tol``:
    the search met the tolerance and J changes sign over the evaluations.
    Otherwise ``search_warning`` gives the reason (no root in the bracket, or
    ``max_evals`` spent) and ``omega`` is still the evaluated omega with the
    smallest |J|.

    ``check_cation_stability`` (default True) runs the UKS internal-stability
    analysis on every cation. Each ``evals`` dict gains ``cation_lambda_min``
    (Ha/rad^2 or None), ``cation_stability`` ("stable", "unstable",
    "marginal", "indeterminate", "not_analysed", "not_checked") and
    ``cation_stability_skip``; the result gains ``stability_warning``. A tuned
    omega whose cation is an internal saddle raises RuntimeError. Functionals
    without an orbital-Hessian kernel (VV10) are reported
    "not_analysed", never stable. False reproduces earlier results bit for bit.

    With an ECP basis set the ECP is applied to the molecule, so the reference SCF is
    the one `run_dft` for the neutral molecule and `run_uks` for the cation solves.
    """
    ...

def esp_at_atoms(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
) -> list[float]:
    """Electrostatic potential at each nucleus (Hartree atomic units)."""
    ...

def certificate_from_blocks(
    capability: str,
    records: Sequence[dict[str, Any]],
    approximations: Sequence[tuple[str, str]] = (),
    warnings: Sequence[str] = (),
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The certificate (schema of ``RhfResult.certificate``, plus ``blocks``)
    of a result composed from building blocks: ``capability`` is
    ``"blocks:<capability>"`` and ``grade`` ``"ungraded"``, whatever the
    records or the reference hold (no validation row covers the caller's
    code); ``blocks`` holds ``records`` (``AoIntegrals.provenance()``
    dicts) unchanged; ``approximations`` are those the records imply (``ri``
    naming each auxiliary basis, ``operator``, ``xc-grid``, ``screening``,
    ``ecp``, ``x2c``), then the ``reference`` certificate's (prefixed
    ``scf ``), then ``approximations``; ``warnings`` adds to those raised
    (records from different builds raise one). ValueError on no records or
    a malformed record or reference."""
    ...

def orbital_spaces(
    mol: Molecule,
    mo_coeff: NDArray[np.float64],
    mo_coeff_beta: NDArray[np.float64] | None = None,
    frozen_core: int = 0,
) -> list[dict[str, tuple[int, int]]]:
    """The orbital windows every correlated method starts from, one dict per
    spin (a single one for a closed shell; give ``mo_coeff_beta`` for an open
    one). Each maps ``"frozen"``, ``"active_occupied"`` (the correlated
    orbitals), ``"all_occupied"`` (exchange, v_xc and other density-like
    quantities) and ``"virtuals"`` to ``(start, stop)`` MO indices. The
    virtuals stop at the orbitals the SCF retained, not at the number of basis
    functions. ValueError when the electron count does not fit the reference or
    ``frozen_core`` leaves nothing to correlate."""
    ...

def mp2_t2_densities(
    b_ov: NDArray[np.float64],
    eps: NDArray[np.float64],
    nocc: int,
    nocc_total: int,
    first_occ: int = 0,
    panel_rows: int | None = None,
    storage: Literal["memory", "disk", "recompute"] = "memory",
    c_os: float = 1.0,
    c_ss: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``(P_oo, P_vv, x_ov)`` of the closed-shell MP2 amplitudes held as
    occupied slabs, from the dressed ``b_ov`` ``(naux, nocc*nvir)`` (as
    ``AoIntegrals.df_mo``) and all orbital energies ``eps``:
    ``t_ij^ab = (ia|jb) / (e_i + e_j - e_a - e_b)`` (``i`` from
    ``first_occ``, ``a`` from ``nocc_total``), the unrelaxed densities
    ``P_ij = -sum t_ik^ab (2t - t~)_jk^ab``, ``P_ab = sum t_ij^ac (2t - t~)_ij^bc``
    and ``x_ov[P, ia] = sum_jb T_ij^ab B^P_jb`` with
    ``T = (c_os + c_ss) t - c_ss t~``. ``panel_rows`` occupied orbitals per
    slab panel (default all: the flat routines' bits), ``storage`` the tier
    the amplitudes are held at (no bit changes). ValueError on inconsistent
    shapes or an unknown storage."""
    ...

def ri_imat_panels(
    x_ov: NDArray[np.float64],
    b_full: NDArray[np.float64],
    nocc: int,
    nocc_total: int,
    first_occ: int = 0,
    panel_rows: int | None = None,
    storage: Literal["memory", "disk", "recompute"] = "memory",
) -> NDArray[np.float64]:
    """The RI-MP2 Lagrangian matrix ``Imat`` ``(nmo, nmo)`` from ``x_ov``
    ``(naux, nocc*nvir)`` and the dressed ``b_full`` ``(naux, nmo, nmo)``:
    ``Imat[q, i] = -2 sum_{P,a} x_ov[P,ia] b_full[P,q,a]``,
    ``Imat[q, a] = -2 sum_{P,i} x_ov[P,ia] b_full[P,q,i]`` (active occupied
    from ``first_occ``, virtuals from ``nocc_total``; other columns zero).
    ``b_full`` is held as MO-row panels of ``panel_rows`` rows (default all;
    else a multiple of 8) at the tier ``storage``; neither changes a bit.
    ValueError on inconsistent shapes or an unknown storage."""
    ...

def rows_residency(
    rows: int,
    cols: int,
    resident_bytes: int,
    budget_bytes: int,
    align: int = 1,
    live: int = 2,
    recomputable: bool = True,
) -> tuple[str, int]:
    """Where a ``rows x cols`` f64 tensor lives beside ``resident_bytes``
    under ``budget_bytes``, as ``(storage, panel_rows)``: one panel when it
    fits, else the widest multiple of ``align`` whose ``live`` panels fit;
    the storage ("memory", "disk" or "recompute") follows the process
    storage policy. Raises when nothing fits."""
    ...

def split_ao_source(
    naux: int,
    nao: int,
    whole_bytes: int,
    resident_bytes: int,
    budget_bytes: int,
    chunk_bytes: int = 0,
    floor_bytes: int = 0,
) -> tuple[int, int]:
    """How ``budget_bytes`` divides between the AO ``(P|mn)`` source
    ``(naux, nao**2)`` and a tensor streamed out of it, beside
    ``resident_bytes``, as ``(source_budget, beside)``: the budget to build
    the source at, and the ``resident_bytes`` to give :func:`rows_residency`
    for the tensor. The tensor (``whole_bytes``) stays whole when a spilled
    source fits beside it and its MO chunk (``chunk_bytes``); else it is held
    in panels, the narrowest live ones being ``floor_bytes``."""
    ...

def ri_ov_pair_blocks(
    b_left: NDArray[np.float64],
    nvir_left: int,
    b_right: NDArray[np.float64] | None = None,
    nvir_right: int | None = None,
    triangular: bool = True,
    panel_rows: int | None = None,
    storage: Literal["memory", "disk", "recompute"] = "memory",
    wave: int = 1,
    minus_left: NDArray[np.float64] | None = None,
    minus_right: NDArray[np.float64] | None = None,
) -> list[NDArray[np.float64]]:
    """The RI pair blocks of the production occupied-panel pair loop, one per
    occupied ``i`` of ``b_left``: ``g_i[a, (j - j0)*nvir_right + b] =
    sum_P b_left[P, i*nvir_left + a] * b_right[P, j*nvir_right + b]`` for
    ``j >= j0`` (``j0 = i`` when ``triangular``, else 0). ``b_left`` and
    ``b_right`` are aux-major ``(naux, nocc*nvir)`` (as ``AoIntegrals.df_mo``);
    ``b_right=None`` pairs ``b_left`` with itself. ``panel_rows`` occupied
    orbitals per panel (default all: the in-memory GEMM shapes), ``storage``
    the tier the factors are held at, ``wave`` orbitals formed at once. The
    tier and the wave change no bit; the panel height sets the GEMM shapes.
    ``minus_left`` (with ``minus_right`` when ``b_right`` is given) is a second
    factor whose blocks are subtracted (a signed interaction): the same
    orbitals, any aux dimension.
    ValueError on shapes that are not ``nocc x nvir``."""
    ...

def u_rpa_trace_log_summands(
    b: tuple[NDArray[np.float64], NDArray[np.float64]],
    energies: tuple[
        tuple[Sequence[float], Sequence[float]],
        tuple[Sequence[float], Sequence[float]],
    ],
    freqs: Sequence[float],
    minus: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    panels: tuple[Literal["memory", "disk", "recompute"], int | None] = (
        "memory",
        None,
    ),
    loops: tuple[int | None, int | None] = (None, None),
) -> list[float]:
    """``ln det eps - tr(eps - I)`` per frequency of the spin-summed dRPA,
    ``eps(iw) = I + sum_s B_s S_s(w)^2 B_s^T`` with
    ``S^2 = 2 e_ia/(w^2 + e_ia^2)``, over occupied panels of the aux-major
    ``b = (b_alpha, b_beta)``. ``energies`` are ``(eps_occ, eps_vir)`` per
    spin; ``minus`` the subtracted factors of a signed interaction. ``panels
    = (tier, occupied orbitals per panel)`` and ``loops = (columns per
    frequency-loop panel, frequencies per sweep)``, ``None`` for all. The tier
    and the frequencies per sweep change no bit; the panel height and the
    columns set the GEMM shapes. The energy is
    ``sum_k w_k * summand_k / (2 pi)``."""
    ...

def u_b_ov_store_plan(
    shape: tuple[int, int, tuple[int, int], tuple[int, int], int],
    budget_bytes: int,
    pairs: bool = False,
    held: bool = False,
    signed_ring: bool = False,
) -> dict[str, Any]:
    """Where both spins' ``B(P|ia)`` of an open-shell dRPA or SR-MP2 + LR-RPA
    run would live under ``budget_bytes``. ``shape`` is ``(naux, nao,
    (nocc, nvir) alpha, (nocc, nvir) beta, n_freq)``; ``pairs`` when the MP2
    pair loops run on them, ``held`` when a Coulomb pair stays beside the
    current one, ``signed_ring`` for the dRPA of a signed interaction. Keys:
    ``residency`` and ``held`` (``Residency`` per spin), ``width``, ``batch``,
    ``ao_budget``, ``peak_bytes``, ``resident_bytes``, ``fill_bytes``,
    ``pair_bytes``, ``ring_bytes``. MemoryBudgetError when nothing the storage
    policy allows fits."""
    ...

def laplace_opposite_spin_range(
    spins: list[tuple[list[float], list[float]]],
) -> tuple[float, float]:
    """The smallest and largest ``e_a + e_b - e_i - e_j`` with ``(i, a)`` of
    the first and ``(j, b)`` of the last entry of ``spins``, a list of one
    (closed shell) or two ``(eps_occ, eps_vir)`` pairs: the sums over the two
    spins of their smallest and largest excitation energies. ValueError when
    a space is empty or the smallest denominator is not positive."""
    ...

def elliptic_quadrature(
    n_quad: int, emin: float, emax: float
) -> tuple[list[float], list[float], float]:
    """``(points, weights, error_bound)`` of the frequency rule the RPA
    correlation energies use: ``integral_0^inf f(w) dw ~ sum_k weights[k]
    f(points[k])`` for sums of ``e/(w**2 + e**2)`` with every ``e`` in
    ``[emin, emax]``. ``error_bound`` bounds the relative error of each term.
    ValueError unless ``n_quad >= 1`` and ``0 < emin <= emax``."""
    ...

def boys_function(
    t: NDArray[np.float64], nmax: int, reference: bool = False
) -> NDArray[np.float64]:
    """The Boys function ``F_n(t) = int_0^1 u^(2n) exp(-t u^2) du`` for
    ``n = 0..nmax`` (at most 16) at every ``t >= 0``, shape
    ``(len(t), nmax + 1)``, from the table of the Rust integral kernels: good to
    a few units in the last place. ``reference=True`` gives the correctly rounded
    values, slowly and for ``t <= 600``. ValueError outside these ranges."""
    ...

def gauss_legendre(n: int) -> tuple[list[float], list[float]]:
    """``(points, weights)`` of the ``n``-point Gauss-Legendre rule on
    ``[-1, 1]``, points ascending; exact for polynomials of degree
    ``2n - 1``. ValueError for ``n = 0``."""
    ...

def gauss_legendre_frequency(
    n: int, u0: float = 0.5
) -> tuple[list[float], list[float]]:
    """The same rule moved to ``[0, inf)`` by ``w = u0 (1 + x)/(1 - x)``: the
    ``quadrature="gauss-legendre"`` frequency grid of the RPA and GW drivers.
    ValueError unless ``n >= 1`` and ``u0 > 0``."""
    ...

def becke_weights(mol: Molecule, points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Becke's partition weights ``(npoints, natoms)`` at ``points``
    ``(npoints, 3)`` in Bohr, with the Bragg-Slater size correction the DFT
    grids use. Every row sums to 1."""
    ...

class SsfReach:
    """How far the SSF (Stratmann-Scuseria-Frisch) partition reaches, for the
    elements in ``z``. Atom ``B`` has no weight at a point farther from it than
    ``kappa(B, C)`` times the distance of any atom ``C``, but it still changes
    the weights of other atoms out to ``kappa`` times theirs. The default
    periodic grids find the atoms of every point with :meth:`support`."""

    def __init__(self, z: Sequence[int]) -> None: ...
    @property
    def elements(self) -> list[int]:
        """The distinct elements, ascending."""
        ...
    def kappa(self, z_b: int, z_c: int) -> float: ...
    def support(
        self,
        xyz: NDArray[np.float64],
        z: Sequence[int],
        home: int,
        point: Sequence[float],
        known: float,
    ) -> tuple[list[int] | None, float | None]:
        """The atoms that decide the weight of atom ``home`` at ``point`` in a
        set, possibly infinite, of which ``xyz`` ``(n, 3)`` (Bohr) and ``z`` hold
        every member within ``known`` of the point. Returns ``(indices, None)``,
        nearest first and empty when the weight is 0, or ``(None, radius)`` when
        the list must be complete out to ``radius`` to decide."""
        ...
    def weight(
        self,
        xyz: NDArray[np.float64],
        z: Sequence[int],
        home: int,
        point: Sequence[float],
    ) -> float:
        """The weight of atom ``home`` at ``point`` over the atoms given."""
        ...

def lowdin_orthonormalize(
    c: NDArray[np.float64], s: NDArray[np.float64]
) -> tuple[NDArray[np.float64], tuple[float, float], int]:
    """The columns of ``c`` made orthonormal in the metric ``s``:
    ``c (c^T s c)^(-1/2)``. Returns ``(vectors, (smallest, largest), passes)``,
    the ends of the spectrum of ``c^T s c`` and the passes run (more than one
    for a nearly dependent set). RuntimeError when the columns are linearly
    dependent to double precision (``smallest <= 8 eps largest``)."""
    ...

def cayley_rotation(kappa: NDArray[np.float64]) -> NDArray[np.float64]:
    """The orthogonal matrix ``(1 - kappa/2)^(-1) (1 + kappa/2)`` of an
    antisymmetric ``kappa``: ``exp(kappa)`` through second order, the orbital
    rotation of the second-order SCF steps and the orbital-optimized methods.
    ValueError when ``kappa`` is not
    antisymmetric."""
    ...

def grouped_deterministic_sum(
    make: Callable[[int], NDArray[np.float64]],
    n_groups: int,
    n: int,
    band_bytes: int | None = None,
) -> NDArray[np.float64]:
    """``make(0) + make(1) + ...`` over ``n_groups`` arrays ``(n, n)``, formed on
    several threads and added in ascending order, so the bits do not depend on
    the thread count: the reduction of the J/K builders. ``band_bytes`` bounds
    the arrays alive at once (at least one is). ``make`` is called from other
    threads and in any order."""
    ...

def laplace_quadrature(
    n_quad: int, ymin: float, ymax: float
) -> tuple[list[float], list[float]]:
    """``(points, weights)`` of the tabulated minimax rule
    ``1/x ~ sum_k w_k exp(-t_k x)`` on ``[ymin, ymax]``; ``n_quad`` is 3, 5
    or 7. ValueError otherwise, or when ``ymax/ymin`` exceeds the tables."""
    ...

def laplace_opposite_spin_energy(
    spins: list[tuple[NDArray[np.float64], list[float], list[float]]],
    points: list[float],
    weights: list[float],
    panel_rows: int | None = None,
    storage: Literal["memory", "disk", "recompute"] = "memory",
    wave: int = 1,
) -> float:
    """The unscaled opposite-spin MP2 energy
    ``-sum_k w_k sum_PQ J_first[P,Q] J_last[P,Q]`` with
    ``J[P,Q] = sum_ia b[P,ia] b[Q,ia] exp(-t_k (e_a - e_i))``. ``spins`` is a
    list of one (closed shell) or two ``(b, eps_occ, eps_vir)``, ``b``
    aux-major ``(naux, nocc*nvir)`` (as ``AoIntegrals.df_mo``). ``panel_rows``
    occupied orbitals per panel (default all), ``storage`` the tier the
    factors are held at, ``wave`` points per read of them. The tier and the
    wave change no bit."""
    ...

def decide_tier_dependent(
    plan_for: Callable[
        [list[str]],
        tuple[int, list[tuple[str, int, str]], list[tuple[str, int, int, int, bool]]],
    ],
    policy: str = "auto",
    disk_free: int | None = None,
) -> tuple[int, list[str]]:
    """The tensor-store decision for a memory plan whose own terms depend on
    where its stores land (a build band charged only off memory, a store
    absent from an early stage, a recompute path's integral block).
    ``plan_for(tiers)`` returns ``(budget_bytes, terms, wants)``: ``terms`` are
    ``(label, f64_elems, "resident" | "transient")``, ``wants`` the stores
    ``(label, rows, cols, panel_rows, recomputable)`` in the order they leave
    memory, and ``tiers`` (``"memory"``, ``"disk"`` or ``"recompute"`` per
    want; empty on the first call) is where the plan may assume they end.
    Rounds deepen the assumption to the tiers chosen until they agree; a
    refusal is retried at the deepest tiers ``policy`` allows. Returns
    ``(peak_bytes, tiers)``; MemoryBudgetError when nothing fits. ``disk_free``:
    free scratch bytes (None: ample)."""
    ...

def cs_ccsd_plan(
    shape: tuple[int, int, int, int],
    budget_bytes: int,
    ladder: str = "auto",
    ri_ladder_block: int | None = None,
    diis_subspace: int = 6,
) -> dict[str, Any]:
    """The plan closed-shell CCSD would run under ``budget_bytes``, from the
    shape ``(no, nv, nbas, naux)`` alone: ``ladder_route``, ``ladder_block``,
    the tiers ``ao`` (setup's 3-index tensor) and ``diis``, the ``Residency``
    ``ovvv`` of the ``(kd|ac)`` integrals and the ``MemoryPlan`` ``plan``.
    MemoryBudgetError when nothing the storage policy allows fits."""
    ...

def cs_t_plan(shape: tuple[int, int, int, int], budget_bytes: int) -> dict[str, Any]:
    """The plan the closed-shell (T) triples would run under ``budget_bytes``,
    from the shape ``(no, nv, nbas, naux)`` alone: the ``Residency`` ``ovvv``
    of the ``(kd|ac)`` integrals, ``ovvv_panel_reads`` (panels one run reads,
    1 in memory), the tier ``ao`` of the setup's AO 3-index tensor,
    ``setup_bytes`` and the ``MemoryPlan`` ``plan`` of the triples loop.
    MemoryBudgetError when nothing the storage policy allows fits."""
    ...

def plan_ao_setup(
    shape: tuple[int, int], width: int, budget_bytes: int, held: int = 0
) -> tuple[str, int, MemoryPlan]:
    """Where a method keeps the AO 3-index tensor ``(naux, nao**2)`` while it
    builds dressed blocks of ``width`` MO pairs from it, beside ``held`` f64 of
    its own: ``(tier, rows, plan)`` with the rows in memory at once. When
    nothing fits it stays in memory and ``plan`` does not fit."""
    ...

def linlccd_hh_solve(
    b_ov: NDArray[np.float64],
    b_oo: NDArray[np.float64] | None,
    eps_occ: NDArray[np.float64],
    eps_vir: NDArray[np.float64],
    panel: int | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """LinLCCD(hh) from the dressed blocks ``b_ov`` ``(naux, o, v)`` and
    ``b_oo`` ``(naux, o, o)`` (``None``: drivers-only, the MP2 amplitudes):
    ``(E, T[i, j, a, b])`` by one ``o**2`` eigendecomposition, ``panel``
    virtuals at a time (``None``: all). ConvergenceError without a gap,
    ValueError on mismatched shapes."""
    ...

def linlccd_hh_spin_block(
    b_ov: tuple[NDArray[np.float64], NDArray[np.float64]],
    w: NDArray[np.float64] | None,
    eps_occ: tuple[NDArray[np.float64], NDArray[np.float64]],
    eps_vir: tuple[NDArray[np.float64], NDArray[np.float64]],
    same_spin: bool,
    panel: int | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """One spin block of LinLCCD(hh) (``w=None``: drivers-only) by one
    eigendecomposition: ``(E, T[pair, pair])``, rows ``(i,j)`` and columns
    ``(a,b)`` over all pairs, or over ``i<j``, ``a<b`` with
    ``(ia|jb) - (ib|ja)`` for ``same_spin``. ``b_ov`` ``(naux, o, v)``,
    ``eps_occ`` and ``eps_vir`` hold one entry per spin of the block (the same
    twice for ``same_spin``); ``w[(i,j),(k,l)]`` is ``(ik|jl)``,
    antisymmetrized for ``same_spin``. ``panel`` virtuals ``a`` at a time
    (``None``: all). ConvergenceError without a gap."""
    ...

def u_ccsd_plan(
    shape: tuple[tuple[int, int], tuple[int, int], int, int],
    budget_bytes: int,
    diis_subspace: int = 6,
) -> dict[str, Any]:
    """The plan UCCSD would run under ``budget_bytes``, from the shape
    ``((no_a, no_b), (nv_a, nv_b), nbas, naux)`` alone: the tiers ``ao`` and
    ``diis``, the ``Residency`` lists ``ovvv`` (``(kd|ac)`` by the spins of
    ``(a,c)`` and ``(k,d)``: aa, bb, ba, ab) and ``vvvv`` (the ladder blocks
    aa, bb, ab; ``"recompute"`` is the RI ladder) and the ``MemoryPlan``
    ``plan``. MemoryBudgetError when nothing the storage policy allows fits."""
    ...

def u_ccsd_t_plan(
    shape: tuple[tuple[int, int], tuple[int, int], int, int],
    budget_bytes: int,
) -> dict[str, Any]:
    """The plan of UCCSD(T)'s triples, ``shape`` as in :func:`u_ccsd_plan`: the
    tier ``ao``, the ``Residency`` list ``teup`` (``(te|up)`` by the spins of
    ``(t,e)`` and ``(u,p)``: aa, ab, ba, bb), ``tile`` (occupied orbitals per
    tile, None when every block is in memory), ``band`` (triples formed at
    once) and the ``MemoryPlan`` ``plan``. MemoryBudgetError when it does not fit."""
    ...

def u_linlccd_plan(
    shape: tuple[tuple[int, int], tuple[int, int], int, int],
    budget_bytes: int,
    variant: str = "full",
    diis_subspace: int = 6,
) -> dict[str, Any]:
    """The plan of open-shell LinLCCD, ``shape`` as in :func:`u_ccsd_plan`,
    ``variant`` ``"full"``, ``"hh"`` or ``"drivers-only"``: the tiers ``ao``
    and ``diis``, the ``Residency`` list ``vvvv`` (aa, bb, ab; None without the
    pp ladder), ``panels`` (virtuals per panel of the direct solution, by
    block; None for ``"full"``) and the ``MemoryPlan`` ``plan``. MemoryBudgetError when it does not
    fit."""
    ...

def adc2_plan(
    shape: tuple[int, int, int, int],
    budget_bytes: int,
    max_space: int = 50,
) -> dict[str, Any]:
    """The plan of ADC(2) from the shape ``(no, nv, nbas, naux)``: the tiers
    ``ao`` and ``theta``, ``band`` (occupied orbitals per band of a product)
    and the ``MemoryPlan`` ``plan``. MemoryBudgetError when it does not fit."""
    ...

def antisym_pair_rows(b: PanelStore, n: int, r0: int, rows: int) -> NDArray[np.float64]:
    """Rows ``r0 .. r0 + rows`` of ``C[a<b][c<d] = (ac|bd) - (ad|bc)``,
    ``(pq|rs) = sum_P b[P, p*n + q] b[P, r*n + s]``, from ``b``
    ``(naux, n*n)``: a producer for :class:`Panels`. The bits of a row depend
    on the run it is formed in and on ``b.panel_rows``, not on ``b.tier``."""
    ...

def mixed_pair_rows(
    x: PanelStore, nx: int, y: PanelStore, ny: int, r0: int, rows: int
) -> NDArray[np.float64]:
    """Rows ``r0 .. r0 + rows`` of ``C[(b,a)][(c,d)] = sum_P x[P, a*nx + c]
    y[P, b*ny + d]``, from ``x`` ``(naux, nx*nx)`` and ``y`` ``(naux, ny*ny)``
    with the same rows per panel. The columns are in the order of the
    amplitudes ``tau[i,j,c,d]``."""
    ...

def pair_rows_ladder(
    c: Panels, tau: NDArray[np.float64], same_set: bool
) -> NDArray[np.float64]:
    """``Z[i,j,a,b] = sum_cd (ac|bd) tau[i,j,c,d]`` from pair rows: those of
    :func:`antisym_pair_rows` when ``same_set`` (``tau`` antisymmetric in each
    pair; only ``i<j``, ``c<d`` is read), else of :func:`mixed_pair_rows`.
    One GEMM per panel."""
    ...

def packed_ladder_rows(
    b_vv: PanelStore, nv: int, r0: int, rows: int
) -> NDArray[np.float64]:
    """Rows ``r0 .. r0 + rows`` of the pair-packed ``W_abcd = (ac|bd)`` of the
    closed-shell ladder, one per pair ``(a, b >= a)``: ``W_abcd + W_abdc`` over
    ``c < d`` (``W_abcc`` at ``c = d``), then ``W_abcd - W_abdc`` over ``c < d``,
    ``nv*nv`` in all. ``b_vv`` is ``(naux, nv*nv)``. A producer for
    :class:`Panels`."""
    ...

def packed_ladder_rows_scratch_elems(nv: int, rows: int) -> int:
    """f64 :func:`packed_ladder_rows` holds beside its output of ``rows`` rows,
    whatever the thread count."""
    ...

def stored_ladder(c: Panels, tau: NDArray[np.float64]) -> NDArray[np.float64]:
    """``Z[i,j,a,b] = sum_cd (ac|bd) tau[i,j,c,d]`` from the rows of
    :func:`packed_ladder_rows`, two GEMMs per panel. ``tau`` must have the pair
    symmetry ``tau_ijcd = tau_jidc``: only ``i <= j`` is read."""
    ...

def factor_pair_rows(
    whole: PanelStore, split: PanelStore, ext: int, r0: int, rows: int
) -> NDArray[np.float64]:
    """Rows ``r0 .. r0 + rows`` of ``T[r][m][x] = sum_P whole[P, m]
    split[P, r*ext + x]`` as ``(rows, m*ext)``. A row has the same bits in any
    run."""
    ...

def pair_row_sweep(
    s: Panels,
    dims: tuple[int, int, int],
    last: NDArray[np.float64],
    third: NDArray[np.float64],
    pairs: NDArray[np.float64],
    triples: NDArray[np.float64],
) -> list[NDArray[np.float64]]:
    """One pass over ``s``, whose rows ``a`` are ``S[a][k][d][c]`` with
    ``dims = (nk, nd, nc)``, for ``sum_c S last[i,c]`` ``[a,k,d,i]``,
    ``sum_d S third[i,d]`` ``[a,k,c,i]``, ``sum_dc S pairs[p,q,d,c]``
    ``[a,k,p,q]`` and ``sum_kdc S triples[i,k,d,c]`` ``[a,i]``."""
    ...

def distribute_by_cost(costs: list[float], ranks: int) -> list[tuple[int, int]]:
    """Which panels each of ``ranks`` MPI ranks owns: one contiguous half-open
    run per rank, near-equal in summed cost (within one panel), possibly empty.
    ValueError for ``ranks < 1`` or a cost that is negative or not finite."""
    ...

def exchange_plan(
    held: list[tuple[int, int, int, int]],
    wanted: list[tuple[int, int, int, int]],
    max_elems: int | None = None,
) -> tuple[int, list[int], list[int]]:
    """What moving a matrix between two cuts over MPI ranks costs. ``held`` and
    ``wanted`` give one section ``(row0, row1, col0, col1)`` per rank; the held
    ones must be disjoint. Returns ``(rounds, bytes_sent, buffer_bytes)``: the
    number of all-to-all exchanges with at most ``max_elems`` f64 sent and
    received per rank in each (default: MPI's count limit), the bytes each rank
    sends to the others, and each rank's largest send plus receive buffer.
    An error when the ranks do not hold exactly the wanted elements."""
    ...

def redistribute(
    matrix: NDArray[np.float64],
    held: list[tuple[int, int, int, int]],
    wanted: list[tuple[int, int, int, int]],
    panel_rows: int | None = None,
    max_elems: int | None = None,
    storage: str = "memory",
) -> tuple[list[NDArray[np.float64]], list[int]]:
    """Run the exchange ``exchange_plan`` describes on simulated ranks (threads
    of this process, no MPI): each starts with its ``held`` section of
    ``matrix`` in panels of ``panel_rows`` rows (default: one panel), in memory
    or on scratch disk, and ends with its ``wanted`` one. Returns the wanted
    sections and the bytes each rank sent."""
    ...

def drpa_ring_plan(
    naux: int,
    nov: int,
    n_freq: int,
    ranks: int,
    memory_budget_gb: float | None = None,
    signed: bool = False,
) -> dict[str, Any]:
    """How ``run_drpa_distributed`` would divide ``naux`` auxiliary functions,
    ``nov`` active pairs and ``n_freq`` frequencies over ``ranks`` ranks of
    ``memory_budget_gb`` each (default: the process budget). ``signed``: the
    two-part terf factor. Keys: ``panel_rows``, ``freq_batch`` (frequencies per
    ring), ``planes`` (matrices one rank factors at once), and per rank
    ``aux_rows``, ``bytes_sent`` and ``peak_bytes``, the last a dict over the
    storage tiers ``"memory"``, ``"disk"`` and ``"recompute"`` of the rows. A
    peak over the budget is a run that would be refused. An error when a
    response matrix is too large to gather on one rank."""
    ...

def ring_log_det_summands(
    b_ov: NDArray[np.float64],
    scales: NDArray[np.float64],
    ranks: int,
    widths: tuple[int, int, int] | None = None,
    n_pos: int | None = None,
) -> tuple[list[float], list[int]]:
    """``ln det(1 + Pi_k) - tr Pi_k`` with ``Pi_k = (b_ov * scales[k]) @
    (b_ov * scales[k]).T`` for each row of ``scales`` ``(n_freq, nov)``, built
    by the ring of ``run_drpa_distributed`` over ``ranks`` SIMULATED ranks
    (threads of this process, no MPI), and the bytes each rank sent. ``widths``
    is ``(panel_rows, freq_batch, planes)``; default one panel per rank, all
    frequencies in one ring, one matrix at a time. ``n_pos``: rows from there on
    enter with a minus sign (a signed factor)."""
    ...

def ri_store_pack_elems(nv: int, blk: int) -> int:
    """f64 elements of the per-job ``nv**2`` packing rows the store pp ladder
    may hold at once at ``a``-block width ``blk``: at most 16 shape-fixed GEMM
    jobs per block plus one per ``a`` it touches (blocks hold a fixed number
    of packed pairs, so the last ones touch the most ``a``). Part of
    ``ladder_block_elems``."""
    ...

def block_grid(
    n: int,
    block: int = 128,
    per_item: int | None = None,
    span: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    """The fixed blocks ``[lo, hi)`` of ``0..n`` a budget-sized product runs on,
    counted from zero. ``per_item`` counts blocks in whole items of that many
    rows (``block`` rows or more, a power of two of items); ``span`` keeps the
    whole blocks that contain ``[p0, p1)``."""
    ...

def syrk_upper_accumulate(
    a: NDArray[np.float64],
    c: NDArray[np.float64],
    beta: float = 1.0,
) -> NDArray[np.float64]:
    """``beta*c + a @ a.T`` on the upper triangle (the lower triangle of ``c``
    is returned as given), the dielectric SYRK of the RPA/GW frequency loops:
    fixed 256-square tiles above 256 rows, run in parallel, each element in
    the one-call K order (the same bits as one dsyrk at any thread count).
    ``a`` is ``(m, k)``, ``c`` ``(m, m)``. ValueError on mismatched shapes."""
    ...

def gw_screened_elements_rows(
    rows: list[int],
    m_proj: NDArray[np.float64],
    w_tilde: list[NDArray[np.float64]],
) -> list[NDArray[np.float64]]:
    """GW screened elements of several states, one GEMM per frequency over
    all their columns: for each ``r`` in ``rows`` an ``(n_act, n_freq)`` array
    ``w[n, k] = sum_ab m_proj[a, r, n] w_tilde[k][a, b] m_proj[b, r, n]``.
    ``m_proj`` is ``(m_modes, n_states, n_act)``, each ``w_tilde[k]``
    ``(m_modes, m_modes)``. ValueError on a row out of range or a misshapen
    ``w_tilde`` block."""
    ...

class LocalizedSpaces:
    """Localized orbitals of the closed-shell reference ``rhf``, solved on the
    molecule and basis of ``ints``: Boys active occupieds and VV-HV virtuals,
    with the reference's own Fock matrix in them (the Kohn-Sham one for a KS
    reference). ``frozen_core`` as in ``run_rimp2``; ``lambda_boys``
    (Bohr^2/Ha^2) weights the orbital-energy spread in the occupied
    localization (0: plain Boys). Hartree and Bohr throughout."""

    def __init__(
        self,
        ints: AoIntegrals,
        rhf: RhfResult,
        frozen_core: int | str | None = None,
        lambda_boys: float = 0.0,
        localization: str = "boys",
        c_occ: NDArray[np.float64] | None = None,
    ) -> None: ...
    @property
    def n_occ(self) -> int:
        """Active (not frozen) occupied orbitals."""
        ...
    @property
    def n_vir(self) -> int:
        """Virtual orbitals."""
        ...
    @property
    def c_occ(self) -> NDArray[np.float64]:
        """Localized occupied coefficients (nao, n_occ)."""
        ...
    @property
    def c_vir(self) -> NDArray[np.float64]:
        """Localized virtual coefficients (nao, n_vir), orthonormal."""
        ...
    @property
    def f_oo(self) -> NDArray[np.float64]:
        """Fock matrix of the localized occupieds."""
        ...
    @property
    def f_vv(self) -> NDArray[np.float64]:
        """Fock matrix of the localized virtuals."""
        ...
    @property
    def occ_centers(self) -> NDArray[np.float64]:
        """Occupied centroids (n_occ, 3)."""
        ...
    @property
    def occ_spreads(self) -> NDArray[np.float64]:
        """Occupied spreads ``sqrt(<r^2> - |<r>|^2)``."""
        ...
    @property
    def vir_centers(self) -> NDArray[np.float64]:
        """Virtual centroids (n_vir, 3)."""
        ...
    @property
    def u_occ(self) -> NDArray[np.float64]:
        """``U`` with ``c_occ = C_canonical_active @ U``."""
        ...
    @property
    def u_vir(self) -> NDArray[np.float64]:
        """``U`` with ``c_vir = C_canonical_virtual @ U``."""
        ...
    def factor(
        self,
        aux: BasisSet,
        operator: str = "coulomb",
        omega: float | None = None,
        r0: float | None = None,
        memory_budget_gb: float | None = None,
    ) -> NDArray[np.float64]:
        """The dressed RI factor ``B[P, i*n_vir + a]`` of ``operator`` in its
        own metric, ``(ia|jb) = B.T @ B``. ``omega`` in Bohr^-1, ``r0`` in
        Bohr. terf has no positive metric and is refused."""
        ...

class LocalPairs:
    """A pattern of ordered pairs ``(i, j)``, each with its virtuals and an
    element mask, and the localized Fock data: what the local MP2 operator
    ``(A x)_ij = F_vv x_ij + x_ij F_vv - sum_k (F_ik x_kj + x_ik F_kj)`` acts
    on. ``x_ij[a, b]`` is ``(ia|jb)``.

    ``pairs`` lists the pairs (None: all), ``virtuals[k]`` the strictly
    increasing virtuals of ``pairs[k]`` for both ``a`` and ``b`` (None: all).
    The pattern must be closed: ``(j, i)`` listed with the virtuals of ``(i,
    j)``, or added by ``add_mirrors=True``; ValueError otherwise."""

    def __init__(
        self,
        f_oo: NDArray[np.float64],
        f_vv: NDArray[np.float64],
        pairs: Sequence[tuple[int, int]] | None = None,
        virtuals: Sequence[Sequence[int]] | None = None,
        add_mirrors: bool = False,
    ) -> None: ...
    @staticmethod
    def from_factor(
        f_oo: NDArray[np.float64],
        f_vv: NDArray[np.float64],
        b: NDArray[np.float64],
        eps: float,
        switch_ratio: float = 1.0,
    ) -> LocalPairs:
        """The local drivers' pattern at threshold ``eps``: ``(i, j, a, b)`` is
        kept when ``|(ia|jb)| > eps`` or ``|(ib|ja)| > eps`` for the integrals
        of the dressed factor ``b`` ``(rows, n_occ*n_vir)``; ``eps=0`` keeps
        everything. With ``switch_ratio > 1`` the cutoff is the smooth one of
        the drivers: every element down to ``eps / switch_ratio`` is kept, and
        those below ``eps`` have a level shift ``D (1/w^2 - 1)``, ``w`` their
        weight, in ``matvec`` and ``solve``. ``t, info = pairs.solve(j)`` then
        gives amplitudes that leave the pattern without a step in the energy."""
        ...
    @staticmethod
    def from_operator(
        spaces: LocalizedSpaces,
        aux: BasisSet,
        eps: float,
        operator: str = "coulomb",
        omega: float | None = None,
        r0: float | None = None,
        switch_ratio: float = 1.0,
    ) -> LocalPairs:
        """``from_factor`` with the factor of ``operator`` in ``spaces``. Under
        a smooth cutoff the hard virtuals of an atom that are close in energy
        share it, as in the drivers."""
        ...
    def with_threshold(self, x: PairBlocks, eps: float) -> LocalPairs:
        """The part of this pattern where ``|x_ij[a,b]| > eps`` or
        ``|x_ij[b,a]| > eps``, for any ``x`` on it with ``x_ji = x_ij.T``."""
        ...
    def with_storage(
        self, tier: str | None = None, memory_budget_gb: float | None = None
    ) -> LocalPairs:
        """The same pattern, whose results go to ``tier`` (``"memory"``,
        ``"disk"``; None: memory while the budget holds them, else disk).
        Blocks of the two mix freely; the tier changes no bit."""
        ...
    @property
    def n_occ(self) -> int:
        """Occupied orbitals."""
        ...
    @property
    def n_vir(self) -> int:
        """Virtual orbitals."""
        ...
    @property
    def pairs(self) -> list[tuple[int, int]]:
        """The kept ordered pairs, in block order: each ``i <= j`` ascending,
        followed by its mirror."""
        ...
    @property
    def n_pairs(self) -> int:
        """Kept ordered pairs."""
        ...
    @property
    def n_kept(self) -> int:
        """Kept elements ``(i, j, a, b)``."""
        ...
    @property
    def kept_fraction(self) -> float:
        """``n_kept / (n_occ * n_vir)**2``."""
        ...
    def virtuals(self, p: int) -> list[int]:
        """The virtuals of block ``p``."""
        ...
    def mask(self, p: int) -> NDArray[np.bool_]:
        """The kept elements of block ``p`` over its virtuals."""
        ...
    def integrals(
        self,
        spaces: LocalizedSpaces,
        aux: BasisSet,
        operator: str = "coulomb",
        omega: float | None = None,
        r0: float | None = None,
    ) -> PairBlocks:
        """``(ia|jb)`` of ``operator`` on the pattern, in the RI of its own
        metric; terf is the Coulomb blocks minus the terfc blocks. ``omega`` in
        Bohr^-1, ``r0`` in Bohr; terf and terfc with ``omega=None`` use
        ``1/(sqrt(2) r0)``. ``spaces`` must be the ones the pattern's Fock
        blocks came from."""
        ...
    def blocks_from_factor(self, b: NDArray[np.float64]) -> PairBlocks:
        """``sum_P b[P, i*n_vir + a] b[P, j*n_vir + b]`` on the pattern."""
        ...
    def blocks_from_dense(self, x: NDArray[np.float64]) -> PairBlocks:
        """The elements of a dense ``x[i, j, a, b]`` the pattern keeps."""
        ...
    def combine(self, terms: Sequence[tuple[float, PairBlocks]]) -> PairBlocks:
        """``sum_k c_k x_k`` of ``[(c_k, x_k), ...]``, added in that order."""
        ...
    def project(self, x: PairBlocks) -> PairBlocks:
        """The blocks ``x`` of another pattern of the same orbitals on this
        one: elements both keep are copied, the rest are zero."""
        ...
    def ring_product(self, x: PairBlocks, y: PairBlocks) -> PairBlocks:
        """``P sum_k x_ik y_kj`` on the pattern, ``c`` over the virtuals that
        both ``(i, k)`` and ``(k, j)`` keep: the ring product of the local dRPA
        and CCD drivers. ``x`` and ``y`` may have any symmetry."""
        ...
    def singles_coupling(
        self,
        t1: NDArray[np.float64],
        t2: PairBlocks,
        b_oo: NDArray[np.float64],
        b_ov: NDArray[np.float64],
        b_vv: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], PairBlocks]:
        """``(r1, r2)``: how the singles ``t1`` ``(n_occ, n_vir)`` and the
        doubles ``t2`` (``t_ji = t_ij.T``) drive each other in local LCCSD.
        ``r2`` is ``P (X + X.T)`` with ``X_ij[a,b] = sum_c (ac|jb) w_c t1[i,c] -
        sum_k t1[k,a] (ki|jb)``, ``w`` the weights of the pair's virtuals, and
        ``r1`` the transpose of that map on ``2 t2 - t2.swap()``. The integrals
        are products of the whitened factors ``b_oo`` ``(naux, n_occ**2)``,
        ``b_ov`` ``(naux, n_occ*n_vir)`` and ``b_vv`` ``(naux, n_vir**2)``."""
        ...
    def matvec(self, x: PairBlocks) -> PairBlocks:
        """``A x`` on the pattern."""
        ...
    def solve(
        self,
        rhs: PairBlocks,
        rtol: float = 1e-10,
        max_iter: int = 200,
    ) -> tuple[PairBlocks, dict[str, Any]]:
        """``t`` with ``A t = rhs`` on the pattern (the Galerkin solution; no
        sign is added), by the local drivers' preconditioned CG to ``|r| < rtol
        |rhs|``; ``rhs`` may have any symmetry or none. Returns ``(t, info)``:
        ``converged``, ``iterations``, ``relres``, ``kappa`` (a lower bound on
        the preconditioned condition number) and ``matvec``
        (``"halved"``: one block per pair). A ``rhs`` without ``x_ji = x_ij^T``
        takes two solves, for its even and its odd part, each to its share of
        the tolerance; ``iterations`` is that of the longer one. Running out of ``max_iter`` does not raise:
        check ``info["converged"]``."""
        ...

def switch_weight(
    x: NDArray[np.float64], at: float, ratio: float
) -> NDArray[np.float64]:
    """The switch of the smooth locality maps, for each ``x >= 0``:
    ``s(ln(x/at)/ln(ratio))`` with ``s(u) = u^3 (10 - 15 u + 6 u^2)`` on [0, 1]. It
    is 0 up to ``at`` and 1 from ``ratio * at`` on. Raises InputError unless
    ``at > 0`` and ``ratio > 1`` are finite."""
    ...

def occupied_couplings(
    f_oo: NDArray[np.float64], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """What the occupied off-diagonal Fock couplings add to integrals
    ``x[i, j, a, b]`` over localized orbitals:
    ``n_ij = sum_{k != i} F_ik x_kj + sum_{k != j} F_kj x_ik``. Over the
    denominators it is the occupied gate of the smooth cutoff. Raises InputError
    unless ``f_oo`` is ``(no, no)`` and ``x`` ``(no, no, na, nb)``."""
    ...

class PairBlocks:
    """One value per kept ``(i, j, a, b)`` of a ``LocalPairs``: integrals or
    amplitudes, in memory or on scratch disk. ``x + y``, ``x - y`` and ``c * x``
    are ``LocalPairs.combine``. Not constructible from Python."""

    @property
    def tier(self) -> str:
        """``"memory"`` or ``"disk"``."""
        ...
    def block(self, p: int) -> NDArray[np.float64]:
        """Block ``p``, ``x_ij[a, b]`` over the pair's virtuals."""
        ...
    def swap(self) -> PairBlocks:
        """``y_ij[a, b] = x_ij[b, a]``: ``(ib|ja)`` from ``(ia|jb)``."""
        ...
    def dot(self, other: PairBlocks) -> float:
        """``sum x_ij[a,b] y_ij[a,b]`` over the ordered pairs."""
        ...
    def to_dense(self) -> NDArray[np.float64]:
        """The dense ``[i, j, a, b]`` array, zero off the pattern."""
        ...
    def __add__(self, other: PairBlocks) -> PairBlocks: ...
    def __sub__(self, other: PairBlocks) -> PairBlocks: ...
    def __mul__(self, c: float) -> PairBlocks: ...
    def __rmul__(self, c: float) -> PairBlocks: ...

class StoreDiis:
    """Pulay DIIS on 2-D float64 arrays, the drivers' own (SCF, CCSD,
    LinLCCD), with its value and error histories in memory or on scratch
    disk (``storage="memory"`` or ``"disk"``; the same bits either way)."""

    def __init__(self, max_subspace: int, storage: str = "memory") -> None: ...
    def step(
        self, value: NDArray[np.float64], error: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Store ``value`` and ``error`` (each of one shape for every call) and
        return the extrapolated value (``value`` itself until two are held)."""
        ...
    def __len__(self) -> int:
        """Entries held."""
        ...
    def reset(self) -> None:
        """Forget every stored entry."""
        ...

def pcg(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    diag: NDArray[np.float64],
    rhs: NDArray[np.float64],
    rtol: float = 1e-10,
    max_iter: int = 200,
    x0: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], list[int], list[float]]:
    """Solve ``A X = rhs`` for a symmetric positive definite ``A`` by
    preconditioned conjugate gradients, the solver of CPHF, the Z-vector and
    the local-MP2 amplitudes. Every column of ``rhs`` ``(n, k)`` runs its own
    recurrence and stops at ``max|residual| <= rtol * max|rhs column|``;
    ``matvec`` maps the ``(n, m)`` search directions of the columns still
    running to their products, ``diag`` is the preconditioner diagonal, and
    ``x0`` (default zero) the start. Returns ``(X (n, k), iterations,
    max|residual|)``, the last two per column; RuntimeError when a column
    does not converge or meets a direction with ``p.A p <= 0``."""
    ...

def pcg_block(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    rhs: NDArray[np.float64],
    targets: list[float],
    max_iter: list[int],
    diag: NDArray[np.float64] | None = None,
    precond: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
) -> dict[str, Any]:
    """``pcg`` from zero that reports how each column of ``rhs`` ``(n, k)`` ended
    instead of raising. Column ``k`` stops at ``|residual|_2 <= targets[k]`` or
    after ``max_iter[k]`` steps. The preconditioner is ``1/diag`` or ``precond``
    on ``(n, 1)`` columns (default none). Returns ``x`` ``(n, k)`` and, per
    column, ``iterations``, ``products``, ``residuals`` (recursive, not formed
    from ``A x``), ``ends`` (``"converged"``, ``"max_iterations"``,
    ``"curvature"`` for ``p.A p <= 0``, ``"breakdown"``) and ``curvatures``, the
    ``p.A p`` that ended it (else nan)."""
    ...

def pcg_with(
    vectors: Any,
    residual: float,
    tol: float,
    max_iter: int = 200,
) -> tuple[int, int, float, str]:
    """The conjugate-gradient recurrence on vectors ``vectors`` keeps itself, on
    disk or spread over processes. It has the methods ``product() -> p.A p``
    (forms ``A p``), ``step(alpha, iteration) -> size`` (``x += alpha p``,
    ``r -= alpha A p``, the size of the new ``r``), ``rz() -> r.M^-1 r`` and
    ``turn(beta)`` (``p = M^-1 r + beta p``; ``beta`` is 0 the first time).
    ``residual`` is the size of the first ``r``; a size at or below ``tol``
    converges. Returns ``(iterations, products, residual, end)`` with the ends
    of ``pcg_block``."""
    ...

def gmres(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    diag: NDArray[np.float64],
    b: NDArray[np.float64],
    rtol: float = 1e-10,
    max_iter: int = 300,
    restart: int = 30,
    storage: str = "memory",
) -> tuple[NDArray[np.float64], int, float]:
    """Solve ``A x = b`` for a general real ``A`` by restarted GMRES with the
    diagonal right preconditioner ``diag``, the solver of LCCD and of the
    fitted-COSX Z-vector. ``matvec`` maps an ``(n, 1)`` column to its product.
    Converged when ``|b - A x| < rtol |b|``, tested on the residual formed
    from ``A x``. The Krylov basis of ``restart + 1`` vectors lives in memory
    or on scratch disk (``storage``; the same bits either way). Returns
    ``(x (n,), iterations, |b - A x| / |b|)``; RuntimeError when it does not
    converge."""
    ...

def davidson_symmetric(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    diag: NDArray[np.float64],
    n_roots: int,
    conv_tol: float = 1e-6,
    max_iter: int = 100,
    max_space: int | None = None,
    storage: str = "memory",
) -> tuple[list[float], NDArray[np.float64], list[float], int]:
    """The lowest ``n_roots`` eigenpairs of a real symmetric operator, by the
    block Davidson of TDA-TDDFT, BSE and ADC(2): ``matvec`` maps an
    ``(n, k)`` block of columns to its ``(n, k)`` products, ``diag`` picks
    the start vectors and is the preconditioner diagonal. Negative
    eigenvalues count. The subspace and its products live in memory or on
    scratch disk (``storage``; the same bits either way). Asking for all ``n``
    roots does not iterate: ``n`` products and one dense ``eigh`` in memory.
    Returns
    ``(eigenvalues, vectors (n, n_roots), residuals, iterations)``;
    RuntimeError when it does not converge."""
    ...

class DavidsonSettings:
    """Where a Davidson solve from start vectors stops: residual norm
    ``conv_tol``, ``max_iter`` iterations, a subspace of ``max_space`` vectors
    (default ``max(6 n_roots, 2 n_roots + 20)``) kept in ``storage``
    (``"memory"`` or ``"disk"``; the same bits either way)."""

    def __init__(
        self,
        conv_tol: float = 1e-6,
        max_iter: int = 100,
        max_space: int | None = None,
        storage: str = "memory",
    ) -> None: ...
    @property
    def conv_tol(self) -> float: ...
    @property
    def max_iter(self) -> int: ...
    @property
    def max_space(self) -> int | None: ...
    @property
    def storage(self) -> str: ...

def davidson_symmetric_extended(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    diag: NDArray[np.float64],
    start: NDArray[np.float64],
    n_roots: int,
    settings: DavidsonSettings | None = None,
    extended_max_iter: int | None = None,
    extended_max_space: int | None = None,
) -> dict[str, Any]:
    """``davidson_symmetric`` from the span of the columns of ``start``
    ``(n, m)``, with the Jacobi preconditioner ``diag``, that reports how it
    ended instead of raising. A solve that reaches the ``max_iter`` of
    ``settings`` (default ``DavidsonSettings()``) goes on, once,
    to ``extended_max_iter`` steps in all with a subspace of
    ``extended_max_space`` when those are given. The roots are the lowest the start
    reaches: one inside an invariant subspace never leaves it.

    Returns ``eigenvalues``, ``vectors`` ``(n, n_roots)``, ``residuals``,
    ``iterations``, ``products`` (vectors multiplied), ``restarts``, ``extended``
    and ``stopped``: ``None`` when converged, else ``"max_iterations"``,
    ``"no_new_direction"`` or ``"too_few_roots"`` with the last pairs."""
    ...

def davidson_nonsymmetric_from(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    diag: NDArray[np.float64],
    start: NDArray[np.float64],
    n_roots: int,
    settings: DavidsonSettings | None = None,
    root_floor: float | None = None,
) -> dict[str, Any]:
    """``davidson_nonsymmetric`` from the span of the columns of ``start``, for
    roots with a real part above ``root_floor`` (default: any), with the result
    and the preconditioner of ``davidson_symmetric_extended``."""
    ...

def davidson_nonsymmetric(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    diag: NDArray[np.float64],
    n_roots: int,
    conv_tol: float = 1e-6,
    max_iter: int = 100,
    max_space: int | None = None,
    storage: str = "memory",
) -> tuple[list[float], NDArray[np.float64], list[float], int]:
    """The lowest ``n_roots`` right eigenpairs (by real part, above 1e-10)
    of a real non-symmetric operator, the EOM-CCSD solver: ``matvec`` maps
    an ``(n, k)`` block of columns to its ``(n, k)`` products, ``diag`` is
    the preconditioner diagonal. The subspace and its products live in
    memory or on scratch disk (``storage``; the same bits either way).
    Returns ``(eigenvalues, vectors (n, n_roots), residuals, iterations)``;
    RuntimeError when it does not converge."""
    ...

def davidson_casida(
    apply_pm: Callable[
        [NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]
    ],
    diag: NDArray[np.float64],
    n_roots: int,
    conv_tol: float = 1e-6,
    max_iter: int = 100,
    max_space: int | None = None,
    storage: str = "memory",
) -> tuple[list[float], NDArray[np.float64], list[float], int]:
    """The lowest ``n_roots`` positive roots of the Casida (TDDFT, BSE)
    problem: ``apply_pm`` maps an ``(n, k)`` block ``x`` to
    ``((A + B) x, (A - B) x)``, ``diag`` holds the orbital-energy
    differences. Returns ``(omega, X + Y (n, n_roots), residuals,
    iterations)`` with ``(X + Y).(X - Y) = 1``; RuntimeError when it does not
    converge or when ``A - B`` is not positive definite."""
    ...

def davidson_casida_from(
    apply_pm: Callable[
        [NDArray[np.float64]], tuple[NDArray[np.float64], NDArray[np.float64]]
    ],
    diag: NDArray[np.float64],
    start: NDArray[np.float64],
    n_roots: int,
    settings: DavidsonSettings | None = None,
) -> dict[str, Any]:
    """``davidson_casida`` from the span of the columns of ``start``, in a
    subspace that never exceeds the ``max_space`` of ``settings``, with the result of
    ``davidson_symmetric_extended``: ``vectors`` holds ``X + Y`` and the extra
    key ``partners`` ``X - Y``. NumericalError when ``A - B`` or ``A + B`` is not
    positive definite."""
    ...

def dense_symmetric(
    a: NDArray[np.float64], wanted: int | float, centre: float = 0.0
) -> tuple[list[float], NDArray[np.float64]]:
    """The eigenpairs of the symmetric matrix ``a`` (its upper triangle is read)
    farthest from ``centre``, farthest first: ``wanted`` of them for an ``int``,
    all beyond that distance for a ``float``. Returns
    ``(eigenvalues, vectors)``."""
    ...

def augmented_hessian_step(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    gradient: NDArray[np.float64],
    diag: NDArray[np.float64],
    tol: float = 1e-8,
    max_iter: int = 40,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, int, str]:
    """The step ``s`` of the lowest eigenpair ``(1, s)`` of
    ``[[0, g^T], [g, H]]``, which solves ``(H - lam) s = -g`` and goes
    downhill for an indefinite ``H`` too (the CASSCF orbital step).
    ``matvec`` maps an ``(n, k)`` block to ``H`` times it; ``diag`` is a
    positive approximation of ``H``'s diagonal. Returns ``(s, H s, residual,
    products, end)``; ``end`` is ``"converged"``, or why it stopped short:
    ``"max_iterations"``, ``"no_new_direction"``, ``"uncoupled"`` (the
    preconditioned descent ``-g/diag``)."""
    ...

def lanczos(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    start: NDArray[np.float64],
    wanted: int | float,
    centre: float = 0.0,
    conv_tol: float = 1e-8,
    max_iter: int = 100,
    storage: str = "memory",
) -> tuple[list[float], NDArray[np.float64], list[float], int]:
    """Eigenpairs of a symmetric operator farthest from ``centre``, by block
    Lanczos from the columns of ``start``: an ``int`` ``wanted`` asks for that
    many, a ``float`` for every pair farther than that. Farthest first.
    ``max_iter`` counts block products. Asking for all ``n`` pairs does not
    iterate: ``n`` products, as many columns at once as ``start`` has, and one
    dense ``eigh`` in memory. A large fraction is usually better through
    ``dense_from_operator`` too. Returns ``(eigenvalues, vectors (n, k),
    residuals, iterations)``; RuntimeError when it does not converge, or when
    ``start`` reaches fewer pairs than asked for."""
    ...

def dense_from_operator(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    dim: int,
    wanted: int | float,
    centre: float = 0.0,
    panel: int = 256,
) -> tuple[list[float], NDArray[np.float64]]:
    """The same eigenpairs as ``lanczos``, exact, from one dense ``eigh`` of the
    matrix assembled ``panel`` identity columns at a time."""
    ...

def rayleigh_ritz(
    project: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    dim: int,
    space: int,
    wanted: int | float,
    centre: float = 0.0,
    start: NDArray[np.float64] | None = None,
) -> tuple[list[float], NDArray[np.float64], bool]:
    """Ritz pairs of a symmetric operator known only through ``project``, which
    maps orthonormal columns ``V`` to ``V^T A V``, on ``space`` vectors:
    ``start`` completed with unit vectors. Returns ``(eigenvalues, vectors,
    whole)``. Only ``whole=True`` (``space >= dim``) gives eigenpairs; a
    projection has no residual to judge a smaller subspace by."""
    ...

def power_lower_bound(
    matvec: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    start: NDArray[np.float64],
    steps: int,
) -> float | None:
    """A lower bound on the largest eigenvalue of a symmetric positive
    semidefinite operator: the Rayleigh quotient after ``steps`` steps of power
    iteration. ``matvec`` maps an ``(n, 1)`` block to its product. ``None``
    when an iterate vanishes or is not finite."""
    ...

def einsum(
    spec: str,
    *operands: NDArray[np.float64],
    scale: float = 1.0,
    out: NDArray[np.float64] | None = None,
    beta: float = 0.0,
) -> NDArray[np.float64] | float:
    """Contraction on ferric's GEMM engine (the einsum! macro's).

    Two operands: one binary contraction. Three or more: a fixed left-to-right
    chain of binary contractions ``((A.B).C)``, in the order written, no
    contraction-order search; an index shared by the running result and the
    next operand is summed there unless a later operand or the output still
    carries it. Explicit '->', no repeated index within a term, no implicit
    single-operand sums; the output lists batch, then left-free, then
    right-free indices of the last step. Scalar specs return float.

    ``out`` / ``beta`` (keyword-only, additive) write the result into a
    caller's buffer, BLAS-style: ``out = scale * result + beta * out``, inside
    the GEMM (no result allocation, no second pass over it). ``out`` must be a
    writable, C-contiguous float64 ``numpy.ndarray`` of exactly the result's
    shape (0-d for a scalar spec) sharing no memory with an operand, else
    ValueError. ``beta=0`` never reads the old contents (NaN-safe), ``beta=1``
    accumulates; ``beta`` without ``out`` is a ValueError. Returns ``out``
    itself (also for a scalar spec). With ``out`` the factor ``scale`` is
    applied inside the GEMM, so for ``scale != 1`` the last bits can differ
    from the same call without ``out`` (identical for ``scale == 1``).
    """
    ...

def esp_at_points(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    points: NDArray[np.float64],
) -> list[float]:
    """Electrostatic potential at arbitrary points (N,3) in Bohr."""
    ...

def esp_on_surface(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    vdw_scale: float = 1.4,
    n_angular: int = 110,
    memory_budget_gb: float | None = None,
) -> tuple[NDArray[np.float64], list[float], int]:
    """Electrostatic potential on a van der Waals surface.

    A Lebedev sphere of `n_angular` points sits at `vdw_scale` x the Bondi
    radius of every atom; points inside another atom's scaled radius are
    dropped. Returns `(points, esp, n_buried)`: points (M,3) in Bohr, ESP in
    Hartree/e, and the number of sample points dropped as buried (0 for an
    isolated atom).
    """
    ...

def hirshfeld_charges(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    proatom: str = "scf",
    memory_budget_gb: float | None = None,
) -> list[float]:
    """Hirshfeld partial charges (units of e).

    proatom="scf" (default): free-atom SCF densities in the molecule's basis,
    solved with the same SCF settings as `result` -- the proatom the CLI's
    `[rpa] compute_hirshfeld_charges` uses. proatom="slater": a
    single-exponential Slater proatom (qualitative; warns). Any other value
    raises ValueError. With "scf", atoms whose free-atom SCF fails use the
    Slater proatom and a RuntimeWarning names them.
    """
    ...

def lowdin_charges(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
) -> list[float]:
    """Lowdin (symmetric-orthogonalization) partial charges (units of e)."""
    ...

def mulliken_charges(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
) -> list[float]:
    """Mulliken partial charges (units of e)."""
    ...

def chelpg_charges(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    memory_budget_gb: float | None = None,
) -> list[float]:
    """CHELPG (ESP-fitted) partial charges (units of e)."""
    ...

def resp_charges(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    memory_budget_gb: float | None = None,
) -> list[float]:
    """RESP (restrained ESP-fitted) partial charges (units of e)."""
    ...

def hirshfeld_polarizability(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet,
    result: RhfResult | DftResult,
    memory_budget_gb: float | None = None,
) -> NDArray[np.float64]:
    """Per-atom Hirshfeld-partitioned static dipole polarizability (natoms, 3, 3) in Bohr^3."""
    ...

def orbital_moments(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
) -> tuple[list[list[float]], list[float]]:
    """Per-orbital centroids and spatial spreads. Restricted only."""
    ...

def density_second_moment(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
) -> list[list[float]]:
    """Density second-moment tensor (3x3, Bohr^2) about the origin."""
    ...

def eval_ao_on_points(
    mol: Molecule,
    basis_set: BasisSet,
    points: NDArray[np.float64],
    memory_budget_gb: float | None = None,
) -> NDArray[np.float64]:
    """AO values chi_mu(r) at arbitrary points: (N, nbasis) array, Bohr^-3/2.
    `points` is (N, 3) in Bohr."""
    ...

def eval_density_on_points(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    points: NDArray[np.float64],
    memory_budget_gb: float | None = None,
) -> list[float]:
    """Total electron density at arbitrary points (N,3) in Bohr; e/Bohr^3."""
    ...

def eval_mo_on_points(
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    mo_indices: list[int],
    points: NDArray[np.float64],
    memory_budget_gb: float | None = None,
) -> NDArray[np.float64]:
    """Restricted MO values at points (N,3) in Bohr: (N, len(mo_indices)),
    Bohr^-3/2. mo_indices are 0-based columns of mo_coefficients."""
    ...

class OrbitalCubeOptions(TypedDict, total=False):
    """Keyword options of :func:`write_orbital_cubes`; lengths in Bohr."""

    spacing: float  # default 0.3
    padding: float  # default 4.0
    origin: tuple[float, float, float] | None
    shape: tuple[int, int, int] | None
    memory_budget_gb: float | None

def write_orbital_cubes(
    path_prefix: str,
    mol: Molecule,
    basis_set: BasisSet,
    c_orbs: NDArray[np.float64],
    indices: list[int] | None = None,
    **options: Unpack[OrbitalCubeOptions],
) -> list[str]:
    """Write one Gaussian cube file per column of `c_orbs`, for example
    localized orbitals: ``{path_prefix}_mo{i:03}.cube``. The grid arguments are
    those of `write_cube`, in Bohr. Returns the paths."""
    ...

def write_cube(
    path: str,
    mol: Molecule,
    basis_set: BasisSet,
    result: RhfResult | DftResult,
    what: Literal["density", "mo"] = "density",
    mo_index: int | None = None,
    spacing: float = 0.3,
    padding: float = 4.0,
    origin: tuple[float, float, float] | None = None,
    shape: tuple[int, int, int] | None = None,
    memory_budget_gb: float | None = None,
) -> tuple[list[float], list[int]]:
    """Write a Gaussian cube file of the density (e/Bohr^3) or a restricted MO
    (what="mo", needs mo_index). All lengths in Bohr. Grid is axis-aligned with
    isotropic `spacing`; omitted origin/shape come from the atoms' bounding box
    plus `padding`. Returns the (origin, shape) used."""
    ...

class ResponseModes:
    """Leading eigenmodes of the closed-shell RPA dielectric at one imaginary
    frequency (``response_modes``). Mode alpha is the charge density
    rho_alpha(r) = sum_P c[P, alpha] chi_P(r) in the auxiliary basis, with unit
    Coulomb self-energy. Added to the molecule as electron density, its Hartree
    potential induces the Coulomb-fitted density -(lambda_alpha - 1) rho_alpha
    (independent particles); with RPA screening it is reduced to
    rho_alpha / lambda_alpha. The perturbing potential is the Coulomb potential
    of rho_alpha, not sum_P c_P chi_P(r)."""

    @property
    def omega(self) -> float:
        """Imaginary frequency (Hartree); 0 is static."""
        ...
    @property
    def naux(self) -> int: ...
    @property
    def n_modes(self) -> int: ...
    @property
    def eigenvalues(self) -> NDArray[np.float64]:
        """Dielectric eigenvalues lambda_alpha >= 1, descending, (M,)."""
        ...
    @property
    def coefficients(self) -> NDArray[np.float64]:
        """Aux coefficients (naux, M), c^T V c = I with V = (P|Q). Sign: the
        largest-magnitude coefficient of each column is positive."""
        ...
    @property
    def l2_norms(self) -> NDArray[np.float64]:
        """sqrt(integral of rho_alpha^2), (M,)."""
        ...
    @property
    def field_couplings(self) -> NDArray[np.float64]:
        """(M, 3): Coulomb overlap of each mode with the uncoupled induced
        density of a unit field along x, y, z."""
        ...
    @property
    def alpha_bare(self) -> NDArray[np.float64]:
        """Uncoupled polarizability (3, 3), a.u."""
        ...
    def polarizability_from_modes(self) -> NDArray[np.float64]:
        """alpha_bare - sum_alpha s_alpha s_alpha^T / lambda_alpha (3, 3): the
        RPA polarizability at i*omega when every mode was kept (n_modes >=
        naux), its truncation to the leading modes otherwise."""
        ...

def response_modes(
    mol: Molecule,
    basis_set: BasisSet,
    auxbasis: BasisSet,
    result: RhfResult | DftResult,
    n_modes: int = 10,
    omega: float = 0.0,
    memory_budget_gb: float | None = None,
) -> ResponseModes:
    """Leading n_modes eigenmodes of the closed-shell RPA dielectric built on
    `result` (RHF or RKS, run in `basis_set`), by a dense eigensolve in the
    `auxbasis` (e.g. "cc-pvdz-ri"). omega is an imaginary frequency in Hartree.
    The static modes are the PDEP eigenpotentials of run_pdep_rpa.

    With an ECP basis set the occupied count is the valence one, as in a `result` from
    `run_rhf` / `run_dft` on that basis.
    """
    ...

def write_response_mode_cube(
    path: str,
    mol: Molecule,
    auxbasis: BasisSet,
    modes: ResponseModes,
    index: int,
    normalization: Literal["l2", "coulomb"] = "l2",
    spacing: float = 0.3,
    padding: float = 4.0,
    origin: tuple[float, float, float] | None = None,
    shape: tuple[int, int, int] | None = None,
    memory_budget_gb: float | None = None,
) -> tuple[list[float], list[int]]:
    """Write mode `index` as a Gaussian cube file (Bohr). normalization "l2"
    scales to integral rho^2 = 1 (orbital-like isovalues); "coulomb" writes the
    stored coefficients. Grid arguments as in write_cube; returns (origin, shape)."""
    ...

def boltzmann_weights(
    energies: list[float],
    temperature_k: float = ...,
) -> BoltzmannWeights:
    """Boltzmann weights from energies (Hartree) at temperature_k (default 298.15 K)."""
    ...

def weighted_stats(
    values: list[float],
    weights: list[float],
) -> WeightedStats:
    """Weighted mean and standard deviation of a scalar property."""
    ...

def weighted_stats_vector(
    values: list[list[float]],
    weights: list[float],
) -> list[WeightedStats]:
    """Weighted mean and standard deviation of a vector-valued property, per component."""
    ...

def weighted_stats_tensor(
    values: list[list[list[float]]],
    weights: list[float],
) -> list[list[WeightedStats]]:
    """Weighted mean and standard deviation of a rank-2 tensor property, per element."""
    ...

def compute_eri3(
    mol: Molecule,
    basis_set: BasisSet,
    aux_basis_set: BasisSet,
    memory_budget_gb: float | None = None,
) -> NDArray[np.float64]:
    """Raw 3-center Coulomb integrals (P|mu nu), shape (naux, n_bf, n_bf)."""
    ...

def compute_eri3_mo(
    mol: Molecule,
    basis_set: BasisSet,
    aux_basis_set: BasisSet,
    c_left: NDArray[np.float64],
    c_right: NDArray[np.float64],
    memory_budget_gb: float = 2.0,
    operator: str = "coulomb",
    omega: float | None = None,
    r0: float | None = None,
) -> NDArray[np.float64]:
    """Blocked MO-basis 3-center integrals (P|pq), shape (naux, n_left, n_right)."""
    ...

def compute_metric_2c(
    mol: Molecule,
    basis_set: BasisSet,
    aux_basis_set: BasisSet,
    operator: str = "coulomb",
    omega: float | None = None,
    r0: float | None = None,
) -> NDArray[np.float64]:
    """2-center metric (P|w|Q) over the auxiliary basis (naux, naux)."""
    ...

def boys_localize(
    mol: Molecule,
    basis_set: BasisSet,
    c_orbs: NDArray[np.float64],
    max_iter: int = 200,
) -> BoysResult:
    """Boys (Foster-Boys) localization of given orbitals."""
    ...

def boys_localize_with(
    mol: Molecule,
    basis_set: BasisSet,
    c_orbs: NDArray[np.float64],
    max_iter: int = 200,
    grad_tol: float | None = None,
    step_tol: float | None = None,
    newton_iters: int | None = None,
) -> BoysResult:
    """`boys_localize` that finishes stalled sweeps and never returns
    unconverged orbitals: at most `max_iter` Jacobi sweeps, whose result is
    returned unchanged when they converge, else Newton iterations from the last
    sweep to a point checked to be a maximum of the Boys functional. The
    localization of the local correlation methods.

    `grad_tol` (Bohr^2, largest pair gradient), `step_tol` (radians, largest
    entry of the Newton step) and `newton_iters` (iteration cap) control the
    Newton stage; None = the values the methods use (1e-8, 1e-8, 30). Raises if
    neither stage converges, or if the Newton end point cannot be confirmed as a
    maximum."""
    ...

class LocalizeOptions(TypedDict, total=False):
    """Keyword options of :func:`localize`."""

    population: str  # default "mulliken"
    power: int  # default 4
    aux_basis: BasisSet | None
    reference_occ: NDArray[np.float64] | None
    blocks: list[tuple[int, int]] | None
    max_sweeps: int  # default 500
    angle_tol: float  # default 1e-8
    memory_budget_gb: float | None

def localize(
    mol: Molecule,
    basis_set: BasisSet,
    c_orbs: NDArray[np.float64],
    method: str = "boys",
    **options: Unpack[LocalizeOptions],
) -> LocalizedOrbitals:
    """Localize the orthonormal orbitals in the columns of `c_orbs`.

    `method`: "boys" (Foster-Boys), "pipek-mezey", "ibo" (intrinsic bond
    orbitals), "edmiston-ruedenberg" or "cholesky". `population` (Pipek-Mezey)
    is "mulliken" or "lowdin"; `power` (IBO) is 2 or 4; `aux_basis` is required
    for Edmiston-Ruedenberg; `reference_occ` is the whole occupied block IBO
    builds its intrinsic atomic orbitals from when `c_orbs` is part of it;
    `blocks` lists (start, stop) column ranges rotated separately. Newton
    iterations go on when `max_sweeps` runs out; raises if they do not
    converge either."""
    ...

def jacobi_localize(
    operators: NDArray[np.float64],
    weights: list[float] | None = None,
    power: int = 2,
    max_sweeps: int = 500,
    angle_tol: float = 1e-8,
) -> tuple[NDArray[np.float64], int, tuple[float, float]]:
    """Maximize sum_k w_k sum_i (Q^k_ii)^power over orbital rotations U for
    symmetric `operators` (k, n, n), by Jacobi sweeps and, when those run out,
    Newton iterations. Returns (U, sweeps, (start, end))."""
    ...

def intrinsic_atomic_orbitals(
    mol: Molecule,
    basis_set: BasisSet,
    c_occ: NDArray[np.float64],
) -> tuple[NDArray[np.float64], list[int]]:
    """Intrinsic atomic orbitals (n_bf, n_min) of the occupied orbitals, and
    the atom index of each."""
    ...

def shell_info(
    mol: Molecule,
    basis_set: BasisSet,
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Shell geometry: (centers (n_shells,3), offsets (n_shells,), dims (n_shells,))."""
    ...

# ── Index layout (crates/ferric-python/src/blocks/layout.rs) ──

class Permutation:
    """A permutation of 0..n held both ways: ``sorted[k] = input[order[k]]``."""

    def __init__(self, order: Sequence[int]) -> None:
        """From ``order[new] = old``; ValueError unless a bijection of 0..len."""
        ...
    @staticmethod
    def identity(n: int) -> Permutation: ...
    def __len__(self) -> int: ...
    @property
    def order(self) -> list[int]: ...
    def is_identity(self) -> bool: ...
    def old_of(self, new: int) -> int: ...
    def new_of(self, old: int) -> int: ...
    def inverse(self) -> Permutation: ...
    def then(self, next: Permutation) -> Permutation:
        """Apply self, then ``next``."""
        ...
    def expand(self, block_sizes: Sequence[int]) -> Permutation:
        """Block expansion (atom -> shell -> AO): ``block_sizes`` in input
        block order; blocks stay contiguous and internally in order."""
        ...
    def gather(self, a: NDArray[np.float64], axis: int = 0) -> NDArray[np.float64]:
        """Input -> sorted layout along ``axis``: ``out[.., k, ..] = a[.., order[k], ..]``."""
        ...
    def scatter(self, a: NDArray[np.float64], axis: int = 0) -> NDArray[np.float64]:
        """Sorted -> input layout along ``axis`` (inverse of ``gather``)."""
        ...

class CurveFrame:
    """Grid of the generalized Hilbert curve: lower corner = min of ``atoms``
    (n, 3) bohr, cells of ``cell_bohr``. Share one frame across every point set
    that must line up (atoms, shells, orbital centroids)."""

    def __init__(self, atoms: NDArray[np.float64], cell_bohr: float = 2.0) -> None: ...
    @property
    def lo(self) -> tuple[float, float, float]: ...
    @property
    def cell(self) -> float: ...
    @property
    def dims(self) -> tuple[int, int, int]: ...
    def cell_of(self, p: Sequence[float]) -> tuple[int, int, int]:
        """The cell holding ``p``, clamped onto the grid."""
        ...
    def key(self, p: Sequence[float]) -> int:
        """Curve rank of ``p``'s cell."""
        ...

class IndexRuns:
    """A sorted index set over 0..n stored as runs, with its inverse map."""

    def __init__(self, ids: Sequence[int], n: int) -> None:
        """From ascending ``ids`` (repeats merged); ValueError otherwise."""
        ...
    @staticmethod
    def within(
        points: NDArray[np.float64], centre: Sequence[float], r: float
    ) -> IndexRuns:
        """The ``points`` (n, 3) within ``r`` of ``centre`` (boundary
        included), over 0..n; ValueError unless ``r >= 0``."""
        ...
    def __len__(self) -> int: ...
    def __contains__(self, i: int) -> bool: ...
    @property
    def universe(self) -> int: ...
    @property
    def runs(self) -> list[tuple[int, int]]:
        """Half-open (start, end) runs, ascending and maximal."""
        ...
    def indices(self) -> list[int]: ...
    def local_of(self, i: int) -> int | None:
        """Position of ``i`` among the members, or None."""
        ...
    def union(self, other: IndexRuns) -> IndexRuns: ...

class OrbitalSet:
    """Orbital columns with centroids <p|r|p> and spreads
    sqrt(<p|r^2|p> - |<p|r|p>|^2) (bohr), optionally sorted on the curve."""

    def __init__(self, ints: AoIntegrals, c: NDArray[np.float64]) -> None:
        """``c`` (nao, n) on ``ints``' basis."""
        ...
    def __len__(self) -> int: ...
    @property
    def c(self) -> NDArray[np.float64]: ...
    @property
    def centers(self) -> NDArray[np.float64]:
        """(n, 3) centroids, bohr."""
        ...
    @property
    def spreads(self) -> NDArray[np.float64]: ...
    @property
    def order(self) -> Permutation:
        """Column permutation, current <- as produced."""
        ...
    def sorted(self, frame: CurveFrame) -> OrbitalSet:
        """A copy with columns sorted by centroid on ``frame``."""
        ...

def spatial_order(points: NDArray[np.float64], frame: CurveFrame) -> Permutation:
    """The permutation sorting ``points`` (n, 3) by (curve key, input index)."""
    ...

def submatrix(
    a: NDArray[np.float64], rows: IndexRuns, cols: IndexRuns
) -> NDArray[np.float64]:
    """The dense block ``a[rows, cols]``, copied run by run."""
    ...

class PairIndex:
    """Slot of each retained pair (i, j), i <= j, in a pair list."""

    def __init__(self, nocc: int, pairs: Sequence[tuple[int, int]]) -> None:
        """ValueError on a repeated pair or one that is not i <= j < nocc."""
        ...
    @property
    def nocc(self) -> int: ...
    def get(self, a: int, b: int) -> tuple[int, bool] | None:
        """(slot, transposed) of the ordered pair (a, b), or None."""
        ...

def pair_domains(
    centers: NDArray[np.float64],
    pair_cutoff: float | None = None,
    coupling_cutoff: float | None = None,
) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """Pairs i <= j whose ``centers`` (nocc, 3) lie within ``pair_cutoff``
    (diagonal pairs always), and per pair the slots of the pairs whose
    centroids lie within ``coupling_cutoff``. Bohr; None disables a screen."""
    ...

def sketch_gaussians(virtuals: Sequence[int]) -> NDArray[np.float64]:
    """The Gaussian numbers ``G`` of ``sketch_pair_integrals`` for some
    virtuals, (len(virtuals), 8). They depend on the index alone."""
    ...

def local_fit(
    b: NDArray[np.float64],
    v: NDArray[np.float64],
    shell_dims: Sequence[int],
    shell_points: Sequence[Sequence[float]],
    centres: Sequence[Sequence[float]],
    window: tuple[float, float],
) -> list[tuple[list[int], NDArray[np.float64]]]:
    """The penalty fit of the three-index integrals of every occupied orbital on the
    aux shells near it. ``b`` (naux, nocc * nv) holds the integrals with the column
    ``i * nv + a``, ``v`` (naux, naux) the metric of the operator, ``shell_dims`` the
    functions of each aux shell, ``shell_points`` and ``centres`` the positions in
    Bohr of the shells and of the orbitals, ``window = (inner, outer)`` in Bohr: a
    shell counts whole within ``inner`` of the centre and is absent from ``outer`` on,
    and fades out between through a penalty on its own coefficients. Returns for each
    occupied the aux functions of its domain, ascending, and their coefficients
    (len(functions), nv). A window that holds every shell gives ``solve(v, b)``."""
    ...

def dress_local_fit(
    fits: Sequence[tuple[Sequence[int], NDArray[np.float64]]],
    w: NDArray[np.float64],
) -> NDArray[np.float64]:
    """``w[:, functions] @ coefficients`` of every fit of ``local_fit``, as
    (rows of w, nocc * nv) with the column ``i * nv + a``. With ``w`` the metric the
    result is the fitted integrals; with ``F V`` of a metric factor ``F``, the
    factor of the fit."""
    ...

def sketch_pair_integrals(
    b: NDArray[np.float64],
    metric: NDArray[np.float64],
    shell_dims: Sequence[int],
    domains: Sequence[Sequence[int]],
    row_cut: float,
    pair_cut: float,
) -> list[tuple[int, int, list[int], list[int]]]:
    """Which pair integrals ``J_kj``, k <= j, of a robust local fit are worth
    making, as (k, j, rows, cols). ``b`` (naux, nocc * nvir) holds the
    three-index integrals, ``metric`` (naux, naux) the Coulomb metric over
    aux shells of ``shell_dims`` functions, and ``domains[k]`` the shells,
    ascending, that occupied k is fitted on.

    The norm of a row of ``J_kj`` is estimated from its product with
    ``sketch_gaussians``. A row or column is kept if its estimate is above
    ``row_cut``, a pair if its largest estimate is at least ``pair_cut``. A pair
    that is made without a row or a column above ``row_cut`` has all of them. The
    estimate is no bound: it misses a row of norm x with a chance of about
    (row_cut / x)**8 * 11."""
    ...

def atom_ao_ranges(ints: AoIntegrals) -> list[tuple[int, int]]:
    """Each atom's AO range of ``ints``' basis as half-open (start, end);
    the AO -> atom map is ``AoIntegrals.ao_atoms()``."""
    ...

def subspace_union(spaces: Sequence[NDArray[np.float64]]) -> NDArray[np.float64]:
    """Orthonormal (n, k) basis of the span of the orthonormal (n, k_s)
    ``spaces`` (e.g. pair-specific virtuals); directions within ~1e-4 rad of
    linear dependence are dropped."""
    ...

# ── CAS-CI (crates/ferric-python/src/ci.rs) ──

class CasCiResult:
    """Result of run_casci: the lowest root of the active-space CI Hamiltonian."""

    e_total: float
    """CAS-CI energy, ``e_core + e_active`` (Ha)."""
    e_core: float
    """Nuclear repulsion plus the inactive doubly occupied orbitals' energy."""
    e_active: float
    """``e_total - e_core`` (PySCF ``CASCI.e_cas``)."""
    rhf_energy: float
    n_determinants: int
    converged: bool
    iterations: int
    active_start: int
    @property
    def ci_vector(self) -> NDArray[np.float64]:
        """CI coefficients, shape ``(n_alpha_strings, n_beta_strings)``,
        strings in ascending bitmask order (bit ``p`` set = active orbital
        ``p`` occupied)."""
        ...
    @property
    def dm1(self) -> NDArray[np.float64] | None:
        """Spin-summed 1-RDM ``dm1[p,q] = <E_pq>`` over the active orbitals;
        ``None`` when ``compute_rdms=False``."""
        ...
    @property
    def dm2(self) -> NDArray[np.float64] | None:
        """Spin-summed 2-RDM, ``dm2[p,q,r,s]`` = the sum over spins
        ``σ, τ`` of ``<a+(pσ) a+(rτ) a(sτ) a(qσ)>`` (PySCF ``make_rdm12``
        convention), so
        ``e_active = sum(h_active*dm1) + 0.5*sum(eri_active*dm2)``."""
        ...
    @property
    def h_active(self) -> NDArray[np.float64]:
        """Active one-electron integrals with the inactive-core potential."""
        ...
    @property
    def eri_active(self) -> NDArray[np.float64]:
        """Active two-electron integrals ``(pq|rs)``, shape ``(n,)*4``."""
        ...
    @property
    def mo_coeff_active(self) -> NDArray[np.float64]:
        """Active RHF orbitals, shape ``(nbasis, n_active)``."""
        ...
    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate (schema of ``RhfResult.certificate``):
        ``capability`` ``"casci"`` (a library capability, ``"not graded"``),
        and ``warnings`` (an unconverged Davidson adds one)."""
        ...

def run_casci(
    mol: Molecule,
    basis_set: BasisSet,
    n_active: int,
    n_elec_active: tuple[int, int],
    active_start: int | None = None,
    compute_rdms: bool = True,
    conv_thresh: float = 1e-9,
    max_subspace: int = 50,
    max_iter: int = 200,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
) -> CasCiResult:
    """CAS-CI on the canonical RHF orbitals ``active_start ..
    active_start + n_active`` (exact-J/K RHF; closed-shell reference),
    lowest root of the ``(n_alpha, n_beta)`` sector. ``active_start``
    defaults to ``(N - n_alpha - n_beta) / 2``."""
    ...

class CasScfResult:
    """Result of run_casscf: two-step CASSCF, single root."""

    e_total: float
    """CASSCF energy at ``mo_coeff`` (Ha)."""
    e_core: float
    """Nuclear repulsion plus the core orbitals' energy at ``mo_coeff``."""
    rhf_energy: float
    n_determinants: int
    iterations: int
    """Macro iterations (gradient evaluations) taken."""
    grad_norm: float
    """2-norm of the orbital gradient at ``mo_coeff``."""
    converged: bool
    ci_residual_norm: float
    """Residual of the final CI vector; a CI solve that misses
    ``ci_conv_thresh`` at any macro iteration raises instead."""
    root_changes: int
    """Times the CI state changed during the optimization: at an orbital step,
    or because the check at the converged orbitals found a lower root."""
    n_core: int
    integrals: str
    """Integral route the run used: ``"dense"``, ``"direct"`` or ``"ri"``
    (``"auto"`` resolved). On ``"ri"`` the energy, orbitals and RDMs are
    those of the density-fitted Hamiltonian."""
    auxbasis: str | None
    """Auxiliary basis of the ``"ri"`` route, else None."""
    stability_lowest_eigenvalue: float | None
    """Lowest eigenvalue of the CI-relaxed orbital Hessian at ``mo_coeff``
    (Ha): negative at a saddle of the CASSCF energy. None with
    ``casscf_stability="off"`` or an unconverged run."""
    stability_verdict: str | None
    """``"STABLE"``, ``"UNSTABLE"`` (a saddle), ``"MARGINAL"`` (``|lambda|``
    at the 1e-6 Ha noise floor) or ``"INDETERMINATE (eigensolver not
    converged)"`` (also when the eigenvalue found is not negative but was not
    confirmed as the lowest); None without a check."""
    stability_follow_steps: int
    """Steps taken along negative modes with ``casscf_stability="follow"``."""
    @property
    def ci_vector(self) -> NDArray[np.float64]:
        """CI coefficients, shape ``(n_alpha_strings, n_beta_strings)``, in
        the optimized active orbitals."""
        ...
    @property
    def dm1(self) -> NDArray[np.float64]:
        """Spin-summed 1-RDM over the active orbitals."""
        ...
    @property
    def dm2(self) -> NDArray[np.float64]:
        """Spin-summed 2-RDM, PySCF ``make_rdm12`` convention."""
        ...
    @property
    def mo_coeff(self) -> NDArray[np.float64]:
        """Optimized orbitals, shape ``(nbasis, nmo)``: core, active and
        virtual columns. With ``canonicalize=True`` the core and virtual
        blocks of ``F^I + F^A`` are diagonal (ascending) and the active
        orbitals are natural orbitals (occupations descending); otherwise
        they are not canonicalized within a block."""
        ...
    @property
    def mo_energy(self) -> NDArray[np.float64] | None:
        """Diagonal of ``F^I + F^A`` in ``mo_coeff`` (Ha) with
        ``canonicalize=True``, else None."""
        ...
    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate: ``capability`` ``"casscf"`` (graded
        Proven; the CLI kind ``casscf``), the active space as an
        approximation, the second-order check as the ``stability`` route; a
        non-converged macro loop, or a converged point the check proves a
        saddle, adds a warning and caps the grade to ``"ungraded"``."""
        ...

def run_casscf(
    mol: Molecule,
    basis_set: BasisSet,
    n_active: int,
    n_elec_active: tuple[int, int],
    n_core: int | None = None,
    casscf_grad_tol: float = 1e-7,
    casscf_energy_tol: float = 1e-12,
    casscf_max_iter: int = 300,
    casscf_max_step: float = 0.2,
    ci_conv_thresh: float = 1e-10,
    ci_max_subspace: int = 50,
    ci_max_iter: int = 200,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    canonicalize: bool = False,
    casscf_integrals: str = "auto",
    casscf_integral_thresh: float | None = None,
    casscf_optimizer: str = "ah",
    casscf_auxbasis: str | None = None,
    casscf_stability: str = "follow",
    casscf_stability_max_iter: int | None = None,
    casscf_stability_max_subspace: int | None = None,
) -> CasScfResult:
    """Two-step CASSCF from the canonical exact-J/K RHF orbitals:
    ``n_active`` active orbitals above ``n_core`` doubly occupied ones,
    lowest root of the ``(n_alpha, n_beta)`` sector (one restricted orbital
    set; ``n_alpha != n_beta`` gives the lowest state of that ``M_s``). The
    molecule must have an even electron count for the RHF start. Each macro
    iteration solves the CAS-CI with RDMs and takes an orbital step:
    ``casscf_optimizer="ah"`` (default) is an augmented-Hessian step on the
    exact orbital Hessian at fixed RDMs, ``"bfgs"`` inverse BFGS from an
    approximate diagonal Hessian (1.4 to 5 times the macro iterations, no
    Hessian products). Converged when
    ``grad_norm < casscf_grad_tol`` and the energy change is below
    ``casscf_energy_tol``; otherwise a ``RuntimeWarning`` is emitted and
    ``converged`` is False. ``n_core`` defaults to
    ``(N - n_alpha - n_beta) / 2``. ``canonicalize=True`` returns canonical
    orbitals (see ``CasScfResult.mo_coeff``) with the CI vector and RDMs in
    them, and fills ``mo_energy``. ``casscf_integrals="direct"``
    rebuilds J/K and ``(pu|vw)`` from shell quartets every iteration with
    Schwarz threshold ``casscf_integral_thresh`` (default 1e-12), with no
    ``nbas^4`` array; ``"dense"`` holds the ``nbas^4`` AO block; ``"auto"``
    (default) is dense when that block fits in half the memory budget, else
    direct with a threshold of 1e-13, the same energy to rounding;
    ``"ri"`` density-fits the integrals in the bundled auxiliary basis
    ``casscf_auxbasis`` (required there and refused elsewhere, e.g.
    ``"def2-universal-jkfit"``), holding ``naux * nbas^2`` doubles. RI is an
    approximation of the Hamiltonian: the energy differs from the exact one
    by the fitting error, and the certificate records it (``ri``) and is
    capped to Proven (narrow). ``casscf_stability="follow"`` (the
    default) computes the lowest eigenvalue of the CI-relaxed orbital Hessian
    at the converged point (Davidson, one CI linear solve per product; 0.5 to 3
    times the CASSCF itself); at a saddle (a negative eigenvalue) the orbitals
    step along the negative mode and converge again, and a point still
    unstable after 5 steps is returned with ``converged=False``.
    ``"check"`` computes the eigenvalue only: a saddle is returned, emits a
    ``RuntimeWarning`` and caps the certificate to ``"ungraded"``. ``"off"``
    skips the check, so the result may be a saddle.
    ``casscf_stability_max_iter`` (default 100) and
    ``casscf_stability_max_subspace`` (default 40, at least 4) limit that
    check's eigensolve. One that reaches them without confirming its lowest
    eigenvalue goes on once with twice the iterations and, if the memory budget
    holds it, twice the subspace; only then is the check INDETERMINATE.
    ``ValueError`` with ``casscf_stability="off"``."""
    ...

class Nevpt2Result:
    """Result of run_nevpt2: strongly contracted NEVPT2 on a CAS reference."""

    e_corr: float
    """Second-order energy, the sum of the eight class energies (Ha)."""
    e_total: float
    """``e_reference + e_corr`` (Ha)."""
    e_reference: float
    """CASSCF or CAS-CI energy of the reference (Ha)."""
    reference: str
    """``"casscf"`` or ``"casci"``."""
    rhf_energy: float
    reference_iterations: int
    """CASSCF macro iterations, or CAS-CI Davidson iterations."""
    reference_grad_norm: float | None
    """CASSCF orbital-gradient norm; None for a CAS-CI reference."""
    reference_stability_lowest_eigenvalue: float | None
    """Lowest CI-relaxed orbital Hessian eigenvalue of the CASSCF reference
    (Ha, see ``run_casscf``); None for a CAS-CI reference or with
    ``casscf_stability="off"``."""
    ci_residual_norm: float
    """``|Hc - Ec|`` of the reference CI vector."""
    n_core: int
    n_active: int
    n_virtual: int
    @property
    def energies(self) -> dict[str, float]:
        """Class energies (Ha) keyed by PySCF's names ``Sr``, ``Si``,
        ``Sijrs``, ``Sijr``, ``Srsi``, ``Srs``, ``Sij``, ``Sir``."""
        ...
    @property
    def norms(self) -> dict[str, float]:
        """Class norms: the perturber norms summed over every label."""
        ...
    @property
    def mo_coeff(self) -> NDArray[np.float64]:
        """Orbitals used, shape ``(nbasis, nmo)``: canonical core and virtual
        columns (eigenvectors of the blocks of ``F^I + F^A``), the
        reference's active columns."""
        ...
    @property
    def mo_energy(self) -> NDArray[np.float64]:
        """Diagonal of ``F^I + F^A`` in ``mo_coeff`` (Ha)."""
        ...
    @property
    def certificate(self) -> dict[str, Any]:
        """Validation certificate: ``capability`` ``"nevpt2"`` (graded Proven
        on a CASSCF reference, ``"ungraded"`` on a CAS-CI one; the CLI kind
        ``nevpt2``), with the active space and reference as approximations."""
        ...

def run_nevpt2(
    mol: Molecule,
    basis_set: BasisSet,
    n_active: int,
    n_elec_active: tuple[int, int],
    n_core: int | None = None,
    reference: str = "casscf",
    casscf_grad_tol: float = 1e-7,
    casscf_energy_tol: float = 1e-12,
    casscf_max_iter: int = 300,
    casscf_max_step: float = 0.2,
    ci_conv_thresh: float = 1e-10,
    ci_max_subspace: int = 50,
    ci_max_iter: int = 200,
    memory_budget_gb: float | None = None,
    scf_max_iter: int | None = None,
    scf_energy_conv: float | None = None,
    scf_density_conv: float | None = None,
    casscf_integrals: str = "auto",
    casscf_integral_thresh: float | None = None,
    casscf_optimizer: str = "ah",
    casscf_auxbasis: str | None = None,
    casscf_stability: str = "follow",
    casscf_stability_max_iter: int | None = None,
    casscf_stability_max_subspace: int | None = None,
) -> Nevpt2Result:
    """Strongly contracted NEVPT2 (Angeli et al., JCP 117, 9138 (2002)) on
    a CASSCF (``reference="casscf"``, the ``run_casscf`` settings) or CAS-CI
    (``reference="casci"``, on the canonical RHF orbitals) reference from
    the exact-J/K RHF; ``casscf_optimizer``, ``casscf_integrals``,
    ``casscf_auxbasis``, ``casscf_stability`` and its limits as in ``run_casscf`` (``"ri"`` also density-fits the
    SC-NEVPT2 integrals, and is refused with ``reference="casci"``). Dyall
    zeroth-order Hamiltonian; core and virtual
    orbitals canonical in ``F^I + F^A``, as PySCF ``mrpt.NEVPT``, degenerate
    ones along the molecule's symmetry axes (PySCF with ``symmetry=True``). Raises
    when the reference does not converge, for ``n_alpha != n_beta``, and
    when the memory budget cannot hold the dense AO integrals and the
    ``n_active**6`` intermediates. Single root."""
    ...

def canonical_orbitals(
    mol: Molecule,
    basis_set: BasisSet,
    fock: NDArray[np.float64],
    c_block: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Canonical orbitals of one Fock block, as CASSCF and SC-NEVPT2 form them.
    ``fock`` is the AO Fock matrix and ``c_block`` (``nbasis x n``) the
    orbitals spanning the block. Returns ``(orbitals, energies)``, energies
    ascending. Orbitals within 1e-6 Ha of their neighbour are one degenerate
    group, turned to lie along the molecule's own symmetry axes, so the
    result does not depend on the input orbitals or the thread count."""
    ...

# ── Tensor store and panel blocks (blocks/{memory_plan,store,mo_factors,ladder,rpa_panels}.rs) ──
# Arrays passed in are read in place when C-contiguous; arrays handed out
# (panels, read_rows, to_numpy) are copies. A Python producer runs with the
# GIL held, one panel at a time (it serializes).

class MemoryPool:
    """A ledger of what is allocated now against one capacity, separate from the
    pool of a running calculation. ``reserve`` raises when the bytes do not fit,
    ``try_reserve`` returns ``None``, and ``count`` debits memory that is held
    either way: it shows in ``peak_bytes``, turns ``try_reserve`` away and refuses
    no ``reserve``. Passing the capacity that way prints one warning."""

    def __init__(self, capacity_bytes: int) -> None: ...
    def reserve(self, label: str, bytes: int) -> MemoryCharge:
        """Debit ``bytes`` or raise ``MemoryBudgetError`` with the breakdown."""
        ...
    def try_reserve(self, label: str, bytes: int) -> MemoryCharge | None: ...
    def count(self, label: str, bytes: int) -> MemoryCharge:
        """Debit ``bytes`` whatever is left."""
        ...
    @property
    def capacity_bytes(self) -> int: ...
    @property
    def available_bytes(self) -> int: ...
    @property
    def reservable_bytes(self) -> int:
        """What a ``reserve`` can still take: ``available_bytes`` without the
        counted bytes held against it."""
        ...
    @property
    def outstanding_bytes(self) -> int: ...
    @property
    def counted_bytes(self) -> int: ...
    @property
    def peak_bytes(self) -> int: ...
    @property
    def over_budget_bytes(self) -> int | None:
        """The most needed when the total passed the capacity, else ``None``."""
        ...

class MemoryCharge:
    """Bytes debited from a :class:`MemoryPool`, given back by ``release()`` or
    when the object goes away."""

    @property
    def bytes(self) -> int: ...
    def release(self) -> None: ...

class MemoryPlan:
    """A memory budget and the allocations declared against it (f64
    elements). ``budget_bytes=None`` resolves the budget as a driver does.
    Peak = resident + per-worker reservations + the largest transient."""

    def __init__(
        self, budget_bytes: int | None = None, label: str = "python"
    ) -> None: ...
    def reserve(
        self, label: str, elems: int, lifetime: str = "resident", workers: int = 1
    ) -> None:
        """Declare ``elems`` f64 (``"resident"``, ``"transient"`` or
        ``"per_worker"``); re-declaring a label replaces it."""
        ...
    def check(self) -> None:
        """Raise with the per-reservation breakdown if the peak exceeds the budget."""
        ...
    def fits(self) -> bool: ...
    def report(self) -> str: ...
    @property
    def budget_bytes(self) -> int: ...
    @property
    def peak_bytes(self) -> int: ...
    @property
    def remaining_bytes(self) -> int: ...
    @property
    def label(self) -> str: ...
    def reservations(self) -> list[tuple[str, int, str, int]]:
        """``(label, bytes, lifetime, workers)`` per declaration."""
        ...
    def fit_width(self, per_unit_elems: int, workers: int = 1) -> int:
        """Largest ``k >= 1`` with ``k * per_unit_elems * 8 * workers`` within
        the remaining bytes."""
        ...
    def fit_width_aligned(self, per_unit_elems: int, rule: WidthRule) -> int: ...

class WidthRule:
    """Admissible widths ``min..=max``, rounded down to multiples of ``align``."""

    def __init__(self, max: int, min: int = 1, align: int = 1) -> None: ...
    @staticmethod
    def up_to(max: int) -> WidthRule: ...
    @property
    def min(self) -> int: ...
    @property
    def max(self) -> int: ...
    @property
    def align(self) -> int: ...
    def width_within(self, avail_bytes: int, per_unit_bytes: int) -> int:
        """Widest admissible ``w`` with ``w * per_unit_bytes <= avail_bytes``,
        else ``min``."""
        ...

class SumBlocks:
    """How a sum over ``0..n`` is cut: blocks of ``block`` terms at multiples of
    ``block``, added in order, ``outer`` terms held at a time. ``block`` decides
    the bits, ``outer`` only memory and I/O. A budget that does not hold one
    block narrows it."""

    def __init__(
        self, n: int, avail_bytes: int, per_term_bytes: int, block: int = 256
    ) -> None: ...
    @property
    def block(self) -> int: ...
    @property
    def outer(self) -> int: ...
    def spans(self) -> list[tuple[int, int]]:
        """The ``(p0, p1)`` spans of ``0..n`` held at a time."""
        ...
    def blocks_in(self, p0: int, p1: int) -> list[tuple[int, int]]:
        """The blocks inside ``[p0, p1)``, cut at multiples of ``block``."""
        ...

def numeric_budget(budget_bytes: int | None = None) -> tuple[int, str]:
    """``(bytes, source)`` of the budget numerical choices are made from: the
    argument, else the one set in the environment, else a fixed nominal figure.
    Never what is free."""
    ...

def plan_contraction(
    spec: str,
    shapes: Sequence[Sequence[int]],
    budget_bytes: int,
    placements: Sequence[str | int | tuple[str, int, str]] | None = None,
    output: str | tuple[str, int, str] | None = None,
) -> dict[str, Any]:
    """How a contraction would run within ``budget_bytes``: which one index to
    split, how wide, what is read and what is held. Runs nothing.

    ``spec`` is an ``einsum`` spec of two or more operands, evaluated left to
    right; unlike ``einsum``, a step's output may list the right term's free
    indices first. ``placements`` (default: all in memory) has one entry per
    operand: ``"memory"``; an int, the earlier operand it is the same tensor
    as; or ``(index, rows, tier)``, panels of ``rows`` along ``index`` with
    ``tier`` ``"memory"``, ``"disk"`` or ``"recompute"``. ``output`` is
    ``"memory"`` (the default) or panels over its first index in memory or on
    disk.

    Keys: the arguments (``spec``, ``shapes``, ``budget_bytes``,
    ``placements``, ``output``), ``split`` (None, or ``index``, ``class``, ``extent``, ``width``,
    ``slices``), ``steps`` (each ``spec``, ``swapped``, ``classes``,
    ``per_slice``, ``stream``, ``flops``, ``transient_elems``), ``resident``
    (``(label, f64)`` pairs), ``flops``, ``bytes_read``, ``bytes_recomputed``,
    ``bytes_written``, ``peak_bytes``, ``fits`` (False: this is the smallest
    plan and it exceeds the budget), ``memory_plan`` and ``text``. The plan
    never depends on the thread count. ValueError on a bad spec, shape or
    placement."""
    ...

def execute_contraction(
    plan: dict[str, Any],
    operands: Sequence[
        NDArray[np.float64]
        | PanelStore
        | Panels
        | Callable[[int, NDArray[np.float64]], NDArray[np.float64] | None]
        | int
    ],
    out: NDArray[np.float64] | PanelStore | None = None,
    scale: float = 1.0,
    beta: float = 0.0,
    over_budget: bool = False,
) -> tuple[Any, dict[str, int]]:
    """Run a plan of ``plan_contraction``: ``out = scale * contraction + beta *
    out``, sliced and streamed as the plan lists it.

    One entry of ``operands`` per operand, placed as planned: an array for
    ``"memory"`` (copied first unless C-contiguous); an int for the same tensor
    as an earlier operand; and for ``(index, rows, tier)`` a ``PanelStore`` or
    ``Panels`` in any tier, with ``rows`` rows per panel, whose rows run along
    ``index`` and whose columns are the other indices in the term's order, or a
    producer ``f(r0, panel)`` that fills (or returns) those rows each time they
    are needed. The same plan gives the same bits in every tier; a new plan for
    another tier may cut elsewhere and round differently.

    ``out`` is a writable C-contiguous array (default: a new one) or, for an
    output planned as panels, a ``PanelStore`` over its first index; one on disk
    needs ``beta=0``. Returns ``(out, moved)`` with ``bytes_read``,
    ``bytes_recomputed`` and ``bytes_written``. ValueError when an operand is not
    as planned or the plan was edited; an exception of a producer propagates.

    MemoryBudgetError when the peak, with the copies of arrays that are not
    C-contiguous, is over the plan's ``budget_bytes``; ``over_budget=True`` runs
    it anyway. The peak is reserved in the process's memory pool either way, and
    refused when the pool cannot hold it."""
    ...

def widest_fitting(max: int, fits: Callable[[int], bool]) -> int:
    """Widest ``w`` in ``1..=max`` with ``fits(w)`` (monotone; bisection), or 1."""
    ...

class Residency:
    """Where a tensor lives: ``tier`` (``"memory"``, ``"disk"``,
    ``"recompute"``) and ``panel_rows``."""

    def __init__(self, tier: str = "memory", panel_rows: int = 1) -> None: ...
    @property
    def tier(self) -> str: ...
    @property
    def panel_rows(self) -> int: ...

class StoreWant:
    """One large tensor of a method: ``rows x cols`` f64 in panels of
    ``panel_rows`` rows, for ``decide_all``."""

    def __init__(
        self,
        label: str,
        rows: int,
        cols: int,
        panel_rows: int = 1,
        *,
        recomputable: bool = False,
        movable: bool = True,
    ) -> None: ...
    @property
    def label(self) -> str: ...
    @property
    def rows(self) -> int: ...
    @property
    def cols(self) -> int: ...
    @property
    def panel_rows(self) -> int: ...
    @property
    def movable(self) -> bool: ...
    @property
    def recomputable(self) -> bool: ...

def decide_all(
    plan: MemoryPlan,
    wants: Sequence[StoreWant],
    *,
    policy: str | None = None,
    disk_free_bytes: int | None = None,
) -> list[Residency]:
    """Decide every want together, declaring each in ``plan`` at its tier:
    memory while the plan fits, else disk (two panels charged), else
    recompute (one panel) for recomputable wants, in ``wants`` order. Raises
    when even that does not fit. ``policy`` / ``disk_free_bytes`` override
    the policy in force (``set_storage``) and the free scratch space."""
    ...

class Panels:
    """A ``rows x cols`` tensor stored in memory, on disk, or recomputed per
    panel. ``producer(r0, panel)`` fills the ``(n, cols)`` numpy ``panel``
    in place (or returns one); it runs with the GIL held (serializes) and
    must be deterministic. Iterating yields ``(r0, panel)`` copies."""

    def __init__(
        self,
        rows: int,
        cols: int,
        producer: Callable[[int, NDArray[np.float64]], NDArray[np.float64] | None],
        residency: Residency | str | None = None,
        panel_rows: int | None = None,
        what: str = "panels",
    ) -> None: ...
    @staticmethod
    def from_array(
        a: NDArray[np.float64],
        residency: Residency | str | None = None,
        panel_rows: int | None = None,
        what: str = "panels",
    ) -> Panels: ...
    @property
    def rows(self) -> int: ...
    @property
    def cols(self) -> int: ...
    @property
    def panel_rows(self) -> int: ...
    @property
    def npanels(self) -> int: ...
    @property
    def tier(self) -> str: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Any: ...
    def panel(self, k: int) -> tuple[int, NDArray[np.float64]]: ...
    def with_panel(
        self, k: int, f: Callable[[int, NDArray[np.float64]], Any]
    ) -> Any: ...
    def for_each_panel(self, f: Callable[[int, NDArray[np.float64]], Any]) -> None: ...
    def to_numpy(self) -> NDArray[np.float64]: ...

class Tiling:
    """Contiguous index ranges covering 0..n of one axis: tiles of at most
    ``width`` indices that never split a unit of ``offsets`` (the first index of
    each shell or atom)."""

    def __init__(
        self, n: int, width: int, offsets: Sequence[int] | None = None
    ) -> None: ...
    def scaled(self, inner: int) -> Tiling:
        """The tiling of the axis [i][k], k < inner, flattened."""
        ...
    @property
    def n(self) -> int: ...
    @property
    def edges(self) -> list[int]: ...
    def tile_of(self, i: int) -> int: ...
    def __len__(self) -> int: ...

class TileMap:
    """The kept tiles of a two-axis quantity, as column runs per row tile. A
    tile is kept iff it holds an element bound above ``thresh`` (``thresh <= 0``
    keeps all): tiles index the element rule, they never replace it."""

    def __init__(
        self,
        rows: Tiling,
        cols: Tiling,
        bounds: NDArray[np.float64],
        thresh: float,
    ) -> None: ...
    @staticmethod
    def from_tile_bounds(
        rows: Tiling,
        cols: Tiling,
        bounds: NDArray[np.float64],
        thresh: float,
    ) -> TileMap:
        """From the largest element bound of each tile, (len(rows), len(cols))."""
        ...
    @staticmethod
    def dense(rows: Tiling, cols: Tiling) -> TileMap: ...
    @property
    def rows(self) -> Tiling: ...
    @property
    def cols(self) -> Tiling: ...
    def col_runs(self, rt: int) -> list[tuple[int, int]]:
        """Half-open (start, end) column runs of row tile ``rt``."""
        ...
    def bound(self, rt: int, ct: int) -> float | None: ...
    @property
    def kept_elems(self) -> int: ...
    @property
    def kept_fraction(self) -> float: ...

class SparsePanels:
    """A tensor [row][k][column], k < inner, storing only the tiles ``map``
    keeps, in memory, on scratch disk, or recomputed per panel of rows.
    ``producer(r0, r1, c0, c1)`` returns the ((r1 - r0) * inner, c1 - c0) array
    of one run; it is never asked for a dropped tile and must be deterministic."""

    def __init__(
        self,
        map: TileMap,
        producer: Callable[[int, int, int, int], NDArray[np.float64]],
        inner: int = 1,
        residency: Residency | str | None = None,
        panel_rows: int | None = None,
    ) -> None: ...
    @staticmethod
    def want(
        label: str,
        map: TileMap,
        inner: int = 1,
        panel_rows: int = 1,
        *,
        recomputable: bool = True,
    ) -> StoreWant:
        """Its ``StoreWant``: only the kept tiles are charged."""
        ...
    @property
    def total(self) -> int: ...
    @property
    def panel_rows(self) -> int: ...
    @property
    def kept_panels(self) -> list[int]:
        """The panels that keep something: the only ones produced and read."""
        ...
    @property
    def tier(self) -> str: ...
    def __len__(self) -> int: ...
    def panel(self, k: int) -> list[tuple[int, int, int, int, NDArray[np.float64]]]:
        """(r0, r1, c0, c1, data) for every run of panel ``k``."""
        ...
    def panels(
        self,
    ) -> list[list[tuple[int, int, int, int, NDArray[np.float64]]]]: ...
    def to_numpy(self) -> NDArray[np.float64]: ...

class PanelStore:
    """A row-major ``rows x cols`` matrix in memory or in a scratch file,
    written and read in whole rows (no recompute tier: use ``Panels``)."""

    def __init__(
        self,
        rows: int,
        cols: int,
        residency: Residency | str | None = None,
        panel_rows: int | None = None,
        what: str = "store",
    ) -> None: ...
    @staticmethod
    def from_array(
        a: NDArray[np.float64], panel_rows: int = 1, what: str = "store"
    ) -> PanelStore: ...
    @property
    def rows(self) -> int: ...
    @property
    def cols(self) -> int: ...
    @property
    def panel_rows(self) -> int: ...
    @property
    def tier(self) -> str: ...
    @property
    def what(self) -> str: ...
    def write_rows(self, r0: int, data: NDArray[np.float64]) -> None: ...
    def finish_writes(self) -> None: ...
    def read_rows(self, r0: int, n: int) -> NDArray[np.float64]: ...
    def update_rows(
        self,
        r0: int,
        n: int,
        f: Callable[[NDArray[np.float64]], NDArray[np.float64] | None],
    ) -> None: ...
    def for_each_panel(self, f: Callable[[int, NDArray[np.float64]], Any]) -> None: ...
    def to_numpy(self) -> NDArray[np.float64]: ...

class VecHistory:
    """A ring of ``cap`` vectors of length ``dim`` in memory or on disk
    (DIIS / GMRES / Davidson subspaces); same bits on either tier."""

    def __init__(
        self, cap: int, dim: int, tier: str = "memory", what: str = "history"
    ) -> None: ...
    @staticmethod
    def capacity_elems(cap: int, dim: int) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def capacity(self) -> int: ...
    @property
    def tier(self) -> str: ...
    def __len__(self) -> int: ...
    def clear(self) -> None: ...
    def logical_order(self) -> list[int]: ...
    def last_slot(self) -> int: ...
    def push(self, v: NDArray[np.float64]) -> int: ...
    def read(self, slot: int) -> NDArray[np.float64]: ...
    def dot_with(self, slot: int, v: NDArray[np.float64]) -> float: ...
    def dots_with(
        self, slots: Sequence[int], v: NDArray[np.float64]
    ) -> list[float]: ...
    def combine(
        self, c: Sequence[float], slots: Sequence[int]
    ) -> NDArray[np.float64]: ...
    def project_out(self, x: NDArray[np.float64], panel: int) -> NDArray[np.float64]:
        """The rows of ``x`` less their projection on the entries ``V``,
        ``x - (x @ V.T) @ V``: one block Gram-Schmidt pass by GEMMs over panels
        of ``panel`` entries, each removed before the next is applied."""
        ...

class MetricFactor:
    """The RI dressing ``F`` (``F V F^T = I``) of an operator: ``"cholesky"``
    (``L^-1``), ``"eigh"`` (``V^-1/2``, near-null modes dropped; erf) or
    ``"signed"`` (terf = Coulomb RI minus terfc RI)."""

    @staticmethod
    def for_operator(
        ints: AoIntegrals,
        aux: BasisSet,
        operator: str = "coulomb",
        omega: float | None = None,
        r0: float | None = None,
        fade: bool = False,
    ) -> MetricFactor:
        """``fade``: one row per eigenvector, the near-null ones fading out
        between eigenvalues 1e-9 and 1e-10 instead of being cut at 1e-10, so a
        fit has no step along a path of geometries. Not for terf."""
        ...
    @staticmethod
    def of_metric(
        metric: NDArray[np.float64],
        operator: str = "coulomb",
        omega: float | None = None,
        r0: float | None = None,
    ) -> MetricFactor: ...
    @staticmethod
    def through_erf(
        ints: AoIntegrals,
        aux: BasisSet,
        operator: str = "terf",
        omega: float | None = None,
        r0: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(F+, F-)``: terf between densities fitted in the metric of
        erf(omega r)/r. With ``B = F (Q|erf|pq)`` the integrals are
        ``B+^T B+ - B-^T B-``. For a `BasisSet.long_range_aux` set."""
        ...
    @property
    def kind(self) -> str: ...
    @property
    def rows(self) -> int: ...
    @property
    def matrix(self) -> NDArray[np.float64]: ...
    def signed_parts(
        self,
    ) -> (
        tuple[tuple[float, NDArray[np.float64]], tuple[float, NDArray[np.float64]]]
        | None
    ): ...

def dressed_mo_blocks(
    ints: AoIntegrals,
    aux: BasisSet,
    factor: MetricFactor | NDArray[np.float64],
    pairs: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
    operator: str = "coulomb",
    omega: float | None = None,
    r0: float | None = None,
    source: str = "memory",
    source_budget_bytes: int | None = None,
    band: tuple[int, int] | None = None,
    chunk: int = 256,
) -> list[NDArray[np.float64]]:
    """Every ``(c_left, c_right)`` block ``B[P, p*nr + q] = sum_Q F[P,Q]
    (c_left^T (Q|mn) c_right)[p,q]`` from one pass over the AO source at
    ``source`` (``"memory"``, ``"disk"``, ``"recompute"``, or ``"direct"``:
    integral-direct blocks, nothing stored, whole output at the default
    ``chunk`` only); bits independent of the source."""
    ...

def dressed_factor_panels(
    ints: AoIntegrals,
    aux: BasisSet,
    factor: MetricFactor | NDArray[np.float64],
    c_left: NDArray[np.float64],
    c_right: NDArray[np.float64],
    residency: Residency | str | None = None,
    panel_rows: int | None = None,
    operator: str = "coulomb",
    omega: float | None = None,
    r0: float | None = None,
    direct_block: int | None = None,
    what: str = "B(P|pq)",
    build_rows: int | None = None,
) -> Panels:
    """One dressed factor ``(naux, nleft*nright)`` as ``Panels`` of aux rows
    (recomputed panels rebuild the integrals on every read). ``direct_block``
    AO aux rows are held at once (default: the dense tensor when stored, 64
    when recomputed) and a stored factor dresses ``build_rows`` rows per pass
    over them (default one panel); neither changes a bit."""
    ...

def ri_ladder(
    b_vv: NDArray[np.float64], tau: NDArray[np.float64], blk: int = 16
) -> NDArray[np.float64]:
    """Bare RI pp ladder ``Z_ijab = sum_cd (ac|bd) tau_ijcd`` from ``b_vv``
    ``(naux, nv, nv)`` and pair-symmetric ``tau`` ``(no, no, nv, nv)``."""
    ...

def ri_ladder_panels(
    b_vv: Panels,
    tau: NDArray[np.float64],
    blk: int = 16,
    out: NDArray[np.float64] | None = None,
    rows: int | None = None,
) -> NDArray[np.float64]:
    """``ri_ladder`` with ``b_vv`` as ``Panels`` ``(naux, nv*nv)``, ADDED into
    ``out`` (in place) or a new zero array; returns ``out``. ``rows`` gives
    the block as packed pairs ``(a, b >= a)`` instead of an ``a`` width."""
    ...

class PackedLadder:
    """The ladder of ``ri_ladder_panels`` kept packed over the pairs
    ``(a, b >= a)`` (half of ``no^2 nv^2``) in memory or on disk, built in
    blocks of ``rows`` packed pairs (default all)."""

    def __init__(
        self,
        b_vv: Panels,
        tau: NDArray[np.float64],
        rows: int | None = None,
        tier: str = "memory",
        what: str = "pp ladder",
    ) -> None: ...
    @property
    def no(self) -> int: ...
    @property
    def nv(self) -> int: ...
    @property
    def tier(self) -> str: ...
    @staticmethod
    def panel_rows(nv: int) -> int: ...
    def add_into(self, out: NDArray[np.float64], ij0: int = 0) -> None:
        """Add the ``(a, b)`` slabs of the pairs ``i*no + j`` from ``ij0`` on
        into ``out`` ``(n, nv, nv)`` in place."""
        ...

def singles_energy(
    mo_coeff: NDArray[np.float64],
    fock: NDArray[np.float64],
    nocc: int,
    frozen_core: int = 0,
) -> float:
    """``sum_ia |f_ia|^2 / (e_i - e_a)`` of one spin (Hartree), from its MO
    coefficients ``(nao, nmo)`` (``nocc`` occupied orbitals first) and AO Fock
    matrix. The occupied and virtual Fock blocks are diagonalized here, so
    only the two spans matter; ``frozen_core`` drops that many lowest
    semicanonical occupied orbitals. ROHF-MP2 adds it for both spins to the
    doubles; it is zero for a converged UHF spin channel."""
    ...

def ri_ladder_undressed(
    b_vv: PanelStore,
    tau: NDArray[np.float64],
    blk: int = 16,
    start: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Closed-shell CCSD's RI ladder without its t1 terms, ``start + sum_cd
    (ac|bd) tau_ijcd``, from ``b_vv`` ``(naux, nv*nv)`` as a ``PanelStore``."""
    ...

def ri_ladder_undressed_scratch_elems(no: int, nv: int, blk: int) -> int:
    """f64 ``ri_ladder_undressed`` holds at block width ``blk``, its copy of
    ``tau`` included."""
    ...

def ladder_block_elems(no: int, nv: int, rows: int) -> int:
    """f64 of scratch of one store-ladder block of ``rows`` packed pairs (the
    ``W`` panel, its ``Z`` rows and the packing rows; not the packed tau)."""
    ...

def exact_mo_pass(
    ao: Panels,
    first: NDArray[np.float64],
    rest: list[
        tuple[
            NDArray[np.float64],
            list[tuple[NDArray[np.float64], NDArray[np.float64]]],
        ]
    ],
    first_range: tuple[int, int] | None = None,
) -> list[list[NDArray[np.float64]]]:
    """``(pq|ra)`` as ``out[i][e][a, q, p, r]`` in one pass over the AO tensor
    ``(mn|ls)``, ``Panels`` of rows ``m`` and columns ``(n l s)``. ``first`` is
    ``C_sa`` (only ``first_range`` of it is formed) and ``rest[i] = (C_nq,
    [(C_mp, C_lr), ...])``, all ``(nbas, orbitals)``. Neither the tier nor the
    panels of ``ao`` change a bit."""
    ...

def exact_mo_pass_elems(
    nbas: int,
    held: int,
    rest: list[tuple[int, list[tuple[int, int]]]],
    keep: bool = True,
) -> int:
    """f64 ``exact_mo_pass`` holds at its widest for ``held`` orbitals ``a``,
    ``rest`` the counts ``(q, [(p, r), ...])``, without the AO panels;
    ``keep``: every output is kept to the end."""
    ...

class VvBlocks:
    """The ladder integrals ``(ac|bd)`` in panels of ``a``, in place of the
    factors ``b_vv`` of ``spin_ladder``. ``producer(a0, a1)`` returns ``[a, b,
    d, c]`` of shape ``(a1 - a0, inner, inner, outer)``: ``a, c`` of the second
    spin, ``b, d`` of the first. One panel is held at a time."""

    def __init__(
        self,
        inner: int,
        outer: int,
        producer: Callable[[int, int], NDArray[np.float64]],
        panel: int | None = None,
    ) -> None: ...
    @property
    def inner(self) -> int: ...
    @property
    def outer(self) -> int: ...

def spin_ladder(
    b_vv: Panels | VvBlocks,
    t: PanelStore,
    no: int | tuple[int, int],
    nv: int | tuple[int, int],
    b_vv_second: Panels | None = None,
    rows: int | None = None,
) -> NDArray[np.float64]:
    """The pp ladder ``Z_ijab = sum_cd (ac|bd) T_ijcd`` of one spin block over
    its stored pairs, one occupied pair per row as in ``t``: strict pairs
    ``(i<j)`` x ``(a<b)`` for one count in ``no`` and ``nv``, ``(i,J)`` x
    ``(a,B)`` for a pair of counts (then ``b_vv_second`` is the second spin's
    ``(naux, nv*nv)`` factor). ``VvBlocks`` gives the integrals themselves.
    ``rows`` virtual pairs are formed at once (default all)."""
    ...

def spin_ladder_overlap(
    b_vv: Panels | VvBlocks,
    t: PanelStore,
    no: int | tuple[int, int],
    nv: int | tuple[int, int],
    b_vv_second: Panels | None = None,
    rows: int | None = None,
) -> float:
    """``sum Z T`` of ``spin_ladder`` over the stored pairs; no ladder kept."""
    ...

def spin_ladder_block_elems(
    no: int | tuple[int, int], nv: int | tuple[int, int], rows: int
) -> int:
    """f64 of scratch one ``rows``-pair block of ``spin_ladder`` holds."""
    ...

def ri_ladder_overlap(
    b_vv: Panels, tau: NDArray[np.float64], rows: int | None = None
) -> tuple[float, float]:
    """``(plus, minus)`` of the closed-shell ladder ``Z`` of ``tau``: ``sum
    Z_ijab tau_ijab`` is their sum, ``sum Z_ijab tau_ijba`` their difference."""
    ...

def hole_matrix(
    img: NDArray[np.float64],
    no: int,
    no_second: int | None = None,
    strict: bool = False,
) -> NDArray[np.float64]:
    """``V[(i j), (k l)] = (ik|jl)`` from ``img[(i k), (j l)]``; ``strict``:
    ``V[(i<j), (k<l)] = (ik|jl) - (il|jk)``."""
    ...

def ring_slab_add(
    panel: NDArray[np.float64],
    fixed: int,
    src: NDArray[np.float64],
    i0: int = 0,
    second: bool = False,
    swapped: bool = False,
    f: float = 1.0,
) -> None:
    """Add ``f * src``, a ring product at one fixed occupied index, into the
    slabs ``panel[i - i0, l, a, b]`` in place. ``fixed`` is ``i`` (``src[a,
    (l, b)]``, every ``l``), or ``l`` with ``second`` (the panel's ``i``);
    ``swapped`` reads ``src[b, (l, a)]``."""
    ...

def ring_strict_add(
    panel: NDArray[np.float64],
    dims: tuple[int, int],
    first: tuple[int, int],
    i: int,
    src: NDArray[np.float64],
) -> None:
    """Antisymmetrize ``src[a, (l, b)] = X_iajb`` of one ``i`` into the strict
    pairs of ``dims = (no, nv)`` with first index in ``first``, in place;
    ``src`` covers the ``l`` of ``ring_strict_columns``."""
    ...

def ring_strict_columns(
    no: int, first: tuple[int, int], i: int
) -> tuple[int, int] | None:
    """The free occupied range ``ring_strict_add`` needs at ``i``, or None when
    no pair of the panel holds ``i``."""
    ...

def strict_slab(t: PanelStore, no: int, nv: int, i: int, k: int) -> NDArray[np.float64]:
    """The full antisymmetric ``T[i, k]`` ``(nv, nv)`` of a store of strict
    pairs."""
    ...

def third_order_plan(
    shape: tuple[int | tuple[int, int], int | tuple[int, int], int, int | None],
    budget_bytes: int,
    output: str = "energies",
    policy: str = "auto",
    disk_free: int | None = None,
) -> tuple[dict[str, int], MemoryPlan]:
    """The widths and memory plan of an MP3 (``output="energies"``) or OP-MP3
    (``"w"``) run of ``shape = (no, nv, nbas, naux)``, stores included. Pairs
    of counts mean an unrestricted reference; ``naux=None`` exact integrals.
    ``plan.check()`` refuses below the narrowest plan."""
    ...

def form_rows(
    store: PanelStore,
    r0: int,
    n: int,
    producer: Callable[[int, NDArray[np.float64]], NDArray[np.float64] | None],
) -> None:
    """Form rows ``r0 .. r0 + n`` of a store still zero there:
    ``producer(r0, panel)`` fills the zeroed ``(n, cols)`` panel, which is
    written and flushed; nothing is read back."""
    ...

def ri_ladder_scratch_elems(no: int, nv: int, blk: int) -> int:
    """f64 of scratch ``ri_ladder_panels`` holds at block width ``blk``."""
    ...

def aux_panels_tgemm_acc(
    lhs: NDArray[np.float64], b: Panels, out: NDArray[np.float64]
) -> None:
    """``out += lhs.T @ B``, ``B`` read one aux panel at a time and
    summed in blocks of 128 rows; in place."""
    ...

def row_panels_gemm_acc(
    w: NDArray[np.float64], t: PanelStore, out: NDArray[np.float64]
) -> None:
    """``out += W @ T``, ``T`` read in its row panels and summed in
    blocks of 128 rows; in place."""
    ...

class BOvPanels:
    """``B(P|ia)`` ``(naux, nov)`` as ov panels of ``width`` columns at a
    store tier (one store row per panel)."""

    @staticmethod
    def want(naux: int, nov: int, width: int) -> StoreWant: ...
    @staticmethod
    def from_dense(
        b_ov: NDArray[np.float64],
        width: int,
        residency: Residency | str | None = None,
        panel_rows: int | None = None,
    ) -> BOvPanels: ...
    @staticmethod
    def build(
        ints: AoIntegrals,
        aux: BasisSet,
        factor: MetricFactor | NDArray[np.float64],
        c_occ: NDArray[np.float64],
        c_vir: NDArray[np.float64],
        width: int,
        residency: Residency | str | None = None,
        panel_rows: int | None = None,
        operator: str = "coulomb",
        omega: float | None = None,
        r0: float | None = None,
        source: str = "memory",
        source_budget_bytes: int | None = None,
    ) -> BOvPanels: ...
    @property
    def naux(self) -> int: ...
    @property
    def nov(self) -> int: ...
    @property
    def width(self) -> int: ...
    @property
    def tier(self) -> str: ...
    def to_dense(self) -> NDArray[np.float64]: ...
    def trace_log_summands(
        self, eps_occ: Sequence[float], eps_vir: Sequence[float], freqs: Sequence[float]
    ) -> list[float]: ...

def rpa_scale_factors(
    eps_occ: Sequence[float], eps_vir: Sequence[float], omega: float
) -> NDArray[np.float64]:
    """``s_ia = sqrt(4 e_ia / (omega^2 + e_ia^2))``, ``ia = i*nvir + a``."""
    ...

def dielectrics_over_channels(
    channels: Sequence[tuple[NDArray[np.float64], NDArray[np.float64]]],
    width: int | None = None,
) -> NDArray[np.float64]:
    """``eps_k = I + sum_c sum_panels (B_c,p * s_c,k)(B_c,p * s_c,k)^T`` over
    ``(b, scales)`` channels (the spins of an unrestricted ``chi_0``), ``b``
    ``(naux, nov_c)`` and ``scales`` ``(nfreq, nov_c)``."""
    ...

def dielectrics_over_panels(
    b_ov: BOvPanels | NDArray[np.float64],
    scales: NDArray[np.float64],
    width: int | None = None,
) -> NDArray[np.float64]:
    """``eps_k = I + sum_panels (B_p * s_k)(B_p * s_k)^T`` for every row of
    ``scales`` ``(nfreq, nov)``, shape ``(nfreq, naux, naux)``."""
    ...
