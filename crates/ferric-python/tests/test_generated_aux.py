"""`BasisSet.generate_aux`: fitting sets generated from the orbital basis.

Reference: exact four-centre integrals of ferric itself (`AoIntegrals`), so
every error below is the fitting error alone.

Anchors:

1. DEFINITION: on one atom the fitted self-energy of every orbital product is
   within `aux_threshold` of the exact one, and never above it. A shell left
   out, a wrong contraction or a wrong angular part breaks it.
2. CONVERGENCE: the J, K, MP2 and erfc-attenuated MP2 errors of an atom fall
   to rounding-level values with the threshold (one-centre functions span
   every product there), and on a molecule they fall to the floor left by the
   two-centre products.
3. The existing fitted gradients match finite differences on a generated set.

A libint2 with spherical auxiliary functions only (the published wheels, macOS
and Windows) takes no generated set: there every test but the refusal is
skipped, by capability and not by platform.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="needs the compiled extension")

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.47\nH 0 -0.757 -0.47\n"
HI = "2\n\nH 0 0 0\nI 0 0 1.609\n"
NE = "1\n\nNe 0 0 0\n"
ERFC_OMEGA = 0.42  # Bohr^-1
SPHERICAL_ONLY = any(ferric.build_info()["libint_spherical_aux_only"].values())
REFUSAL = "has only spherical auxiliary functions"

needs_cartesian_aux = pytest.mark.skipif(
    SPHERICAL_ONLY, reason="this libint2 takes no Cartesian auxiliary functions"
)


def _mol(xyz):
    return ferric.Molecule.from_xyz_string(xyz)


def _aux(basis, mol, threshold, kind="accd"):
    return ferric.BasisSet.generate_aux(basis, mol, kind, aux_threshold=threshold)


def _mp2(ov, eps, nocc):
    occ, vir = eps[:nocc], eps[nocc:]
    gaps = occ[:, None, None, None] - vir[None, :, None, None]
    gaps = gaps + occ[None, None, :, None] - vir[None, None, None, :]
    return np.sum(ov * (2 * ov - ov.transpose(0, 3, 2, 1)) / gaps)


def _fit_errors(xyz, name, thresholds, kind="accd"):
    """|error| of J, K, MP2 and erfc-MP2 [Ha] per threshold, shape (n, 4)."""
    mol, basis = _mol(xyz), ferric.BasisSet.bundled(name)
    scf = ferric.run_rhf(mol, basis, energy_conv=1e-10, density_conv=1e-8)
    c, eps = np.asarray(scf.mo_coefficients()), np.asarray(scf.orbital_energies())
    ints = ferric.AoIntegrals(mol, basis)
    nocc = ints.nelec // 2
    co, cv = c[:, :nocc], c[:, nocc:]
    density = 2 * co @ co.T
    coulomb, exchange = ints.jk(density)
    exact = [0.5 * np.sum(density * coulomb), -0.25 * np.sum(density * exchange)]
    operators = ({"operator": "coulomb"}, {"operator": "erfc", "omega": ERFC_OMEGA})
    for op in operators:
        exact.append(_mp2(ints.ao2mo(co, cv, co, cv, **op), eps, nocc))
    rows = []
    for threshold in thresholds:
        aux = _aux(basis, mol, threshold, kind)
        oo = ints.df_mo(aux, co, co, operator="coulomb")
        fitted = [2 * np.sum(np.einsum("Pii->P", oo) ** 2), -np.sum(oo**2)]
        for op in operators:
            ov = ints.df_mo(aux, co, cv, **op)
            fitted.append(
                _mp2(np.einsum("Pia,Pjb->iajb", ov, ov, optimize=True), eps, nocc)
            )
        rows.append(np.abs(np.subtract(fitted, exact)))
    return np.array(rows)


@needs_cartesian_aux
@pytest.mark.parametrize("kind", ["acd", "accd"])
@pytest.mark.parametrize("name", ["6-31g*", "def2-svp", "cc-pvdz"])
def test_every_one_centre_product_is_fitted_to_the_threshold(name, kind):
    mol, basis = _mol("1\n\nO 0 0 0\n"), ferric.BasisSet.bundled(name)
    ints = ferric.AoIntegrals(mol, basis)
    n = ints.nao
    exact = np.einsum("ijij->ij", np.asarray(ints.eri()).reshape(n, n, n, n))
    for threshold in (1e-3, 1e-6):
        fit = ints.df_mo(_aux(basis, mol, threshold, kind), np.eye(n), np.eye(n))
        left = exact - np.einsum("Pij,Pij->ij", fit, fit)
        # acCD refits each kept product to 0.2 of the threshold.
        assert left.max() <= 1.2 * threshold, (threshold, left.max())
        assert left.min() >= -1e-10, (threshold, left.min())


@needs_cartesian_aux
@pytest.mark.parametrize("name", ["6-31g*", "def2-svp", "cc-pvdz"])
def test_atom_errors_vanish_with_the_threshold(name):
    errors = _fit_errors(NE, name, (1e-3, 1e-7))
    assert np.all(errors[1] < 5e-7), errors
    assert np.all(errors[1] < errors[0]), errors


@needs_cartesian_aux
@pytest.mark.parametrize(
    ("xyz", "name"),
    [(WATER, "6-31g*"), (WATER, "def2-svp"), (WATER, "cc-pvdz"), (HI, "def2-svp")],
)
def test_molecule_errors_fall_with_the_threshold(xyz, name):
    """HI / def2-SVP carries the def2 core potential on iodine."""
    loose, tight = _fit_errors(xyz, name, (1e-3, 1e-6))
    assert np.all(tight < loose), (loose, tight)
    assert np.all(tight < 3e-4), tight


def _shift(xyz, atom, delta):
    lines = xyz.splitlines()
    fields = lines[2 + atom].split()
    fields[3] = repr(float(fields[3]) + delta)
    lines[2 + atom] = " ".join(fields)
    return _mol("\n".join(lines) + "\n")


def _five_point(energy, step_angstrom):
    bohr = 0.529177210544
    e = [energy(k * step_angstrom) for k in (1, -1, 2, -2)]
    return (8 * (e[0] - e[1]) - (e[2] - e[3])) / (12 * step_angstrom / bohr)


@needs_cartesian_aux
@pytest.mark.parametrize(("xyz", "name"), [(WATER, "6-31g*"), (HI, "def2-svp")])
def test_the_fitted_hf_gradient_matches_finite_differences(xyz, name):
    basis = ferric.BasisSet.bundled(name)
    aux = _aux(basis, _mol(xyz), 1e-5)
    keys = {
        "df_j_aux": aux,
        "df_k_aux": aux,
        "df_guess": False,
        "energy_conv": 1e-11,
        "density_conv": 1e-9,
    }
    run = ferric.run_rhf(_mol(xyz), basis, with_gradient=True, **keys)
    analytic = np.asarray(run.gradient())[1, 2]
    numeric = _five_point(
        lambda d: ferric.run_rhf(_shift(xyz, 1, d), basis, **keys).energy, 1e-3
    )
    assert analytic == pytest.approx(numeric, abs=1e-7)


@needs_cartesian_aux
def test_the_rimp2_gradient_matches_finite_differences():
    basis = ferric.BasisSet.bundled("6-31g*")
    aux = _aux(basis, _mol(WATER), 1e-5)
    keys = {
        "scf_jk": "exact",
        "scf_df_guess": False,
        "scf_energy_conv": 1e-11,
        "scf_density_conv": 1e-9,
    }
    grad = ferric.run_rimp2(
        _mol(WATER), basis, aux, with_gradient=True, **keys
    ).gradient
    analytic = np.asarray(grad() if callable(grad) else grad)[1, 2]
    numeric = _five_point(
        lambda d: (
            ferric.run_rimp2(_shift(WATER, 1, d), basis, aux, **keys).total_energy
        ),
        1e-3,
    )
    assert analytic == pytest.approx(numeric, abs=1e-7)


@needs_cartesian_aux
def test_one_name_per_set_that_drivers_accept():
    mol, basis = _mol(WATER), ferric.BasisSet.bundled("6-31g*")
    loose, tight = _aux(basis, mol, 1e-3), _aux(basis, mol, 1e-5)
    assert loose.name != tight.name
    assert loose.name.startswith("accd(")
    assert loose.n_functions(mol) < tight.n_functions(mol)
    assert ferric.BasisSet.bundled(loose.name).shells(8) == loose.shells(8)
    by_set = ferric.run_rhf(mol, basis, df_j_aux=loose, df_k_aux=loose).energy
    by_name = ferric.run_rhf(
        mol, basis, df_j_aux=loose.name, df_k_aux=loose.name
    ).energy
    assert by_set == by_name


@needs_cartesian_aux
def test_an_input_file_takes_the_same_set_and_every_record_names_it(tmp_path):
    """Same energy as Python; the certificates state the set, its threshold and
    its size, once by the SCF and once by the correlation method."""
    (tmp_path / "water.xyz").write_text(WATER)
    log, toml = tmp_path / "run.jsonl", tmp_path / "input.toml"
    toml.write_text(
        '[molecule]\nxyz = "water.xyz"\n[basis]\nname = "6-31g*"\naux_threshold = 1e-4\n'
        '[method]\nkind = "rimp2"\n[mp2]\nauxbasis = "accd"\nfrozen_core = 0\n'
        '[scf]\njk = "rijk"\njk_aux = "accd"\n'
    )
    main = "import sys, ferric; sys.exit(ferric._cli_main())"
    run = subprocess.run(
        [sys.executable, "-c", main, str(toml), "--json", str(log)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    records = [json.loads(line) for line in log.read_text().splitlines()]

    mol, basis = _mol(WATER), ferric.BasisSet.bundled("6-31g*")
    aux = _aux(basis, mol, 1e-4)
    result = ferric.run_rimp2(
        mol, basis, aux, frozen_core=0, scf_jk="rijk", jk_auxbasis=aux.name
    )
    [corr] = [r for r in records if r["record"] == "result" and r["kind"] == "rimp2"]
    assert corr["total"] == pytest.approx(result.total_energy, abs=1e-9)

    oxygen, hydrogen = (
        sum(
            2 * s[0] + 1 if s[1] else (s[0] + 1) * (s[0] + 2) // 2
            for s in aux.shells(z)
        )
        for z in (8, 1)
    )
    stated = f"{aux.name} (functions per atom: H {hydrogen}, O {oxygen})"
    for text in (
        json.dumps(corr["components"]["certificate"]),
        json.dumps(result.certificate),
    ):
        assert text.count(stated) == 3, text  # ri, scf ri-j and scf ri-k
    total = oxygen + 2 * hydrogen
    assert total == aux.n_functions(mol)
    line = f'"accd": {aux.name}, aux_threshold 1e-4 Hartree, {total} functions'
    assert line in run.stderr
    [note] = [r for r in records if r["record"] == "generated_aux"]
    assert line in note["text"]


@needs_cartesian_aux
def test_rotating_the_molecule_changes_no_energy():
    """The set has whole shells, so it does not depend on the axes."""
    mol, basis = _mol(WATER), ferric.BasisSet.bundled("6-31g*")
    aux = _aux(basis, mol, 1e-5)
    atoms = [line.split() for line in WATER.splitlines()[2:]]
    xyz = np.array([[float(x) for x in atom[1:]] for atom in atoms])
    keys = {"scf_jk": "rijk", "jk_auxbasis": aux.name}
    keys |= {"scf_energy_conv": 1e-11, "scf_density_conv": 1e-9}

    def energies(turn):
        lines = [
            f"{atom[0]} " + " ".join(repr(float(x)) for x in row)
            for atom, row in zip(atoms, xyz @ turn.T, strict=True)
        ]
        turned = _mol("3\n\n" + "\n".join(lines) + "\n")
        run = ferric.run_rimp2(turned, basis, aux, **keys)
        return np.array([run.rhf_energy, run.mp2_corr])

    reference = energies(np.eye(3))
    rng = np.random.default_rng(7)
    for _ in range(2):
        turn, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        turn *= np.sign(np.linalg.det(turn))
        assert np.abs(energies(turn) - reference).max() < 1e-11


@needs_cartesian_aux
def test_casscf_and_nevpt2_take_the_name():
    mol, basis = _mol(WATER), ferric.BasisSet.bundled("6-31g")
    aux = _aux(basis, mol, 1e-5)
    keys = {"n_active": 4, "n_elec_active": (2, 2)}
    fit = {"casscf_integrals": "ri", "casscf_auxbasis": aux.name}
    for run, energy in [(ferric.run_casscf, "e_total"), (ferric.run_nevpt2, "e_total")]:
        exact = getattr(run(mol, basis, **keys), energy)
        fitted = getattr(run(mol, basis, **keys, **fit), energy)
        assert 0 < abs(fitted - exact) < 1e-3, run.__name__


@needs_cartesian_aux
def test_a_periodic_run_says_that_generated_sets_are_for_molecules():
    mol = _mol("2\n\nH 0 0 0\nH 0 0 0.74\n")
    lattice = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]
    # STO-3G gives s shells only, which no check of the shells would stop.
    for name in ("sto-3g", "6-31g**"):
        basis = ferric.BasisSet.bundled(name)
        with pytest.raises(
            ValueError, match="generated fitting sets are for molecules"
        ):
            ferric.run_rhf_gamma(
                mol, lattice, basis, jk="rsgdf", auxbasis=_aux(basis, mol, 1e-5)
            )


REFUSED = """
import sys, ferric
ferric._set_spherical_aux_only_for_test(True)
mol = ferric.Molecule.from_xyz_string({water!r})
basis = ferric.BasisSet.bundled("6-31g*")
try:
    ferric.BasisSet.generate_aux(basis, mol)
except ValueError as e:
    print("GENERATE", e)
# A Cartesian set of the user's own: 6-31G* has Cartesian d shells.
runs = dict(
    MP2=lambda: ferric.run_rimp2(mol, basis, basis),
    HF=lambda: ferric.run_rhf(mol, basis, df_j_aux=basis, df_k_aux=basis),
)
for name, run in runs.items():
    try:
        run()
    except Exception as e:
        print(name, e)
sys.stdout.flush()
sys.exit(ferric._cli_main())
"""


def test_a_libint2_with_spherical_auxiliary_functions_only_refuses(tmp_path):
    """Never an abort: a message, for a generated set and for a set of the
    user's own, in Python and from an input file. The limit is stated for the
    test, so this runs with every libint2."""
    (tmp_path / "water.xyz").write_text(WATER)
    toml = tmp_path / "input.toml"
    toml.write_text(
        '[molecule]\nxyz = "water.xyz"\n[basis]\nname = "6-31g*"\n'
        '[method]\nkind = "rimp2"\n[mp2]\nauxbasis = "accd"\n'
    )
    run = subprocess.run(
        [sys.executable, "-c", REFUSED.format(water=WATER), str(toml)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 1, run.stderr
    lines = {line.split()[0]: line for line in run.stdout.splitlines() if line}
    for source in (lines["GENERATE"], lines["MP2"], lines["HF"], run.stderr):
        for part in (REFUSAL, "published ferric wheels", "bundled fitting basis"):
            assert part in source, source


def test_bad_requests_are_refused():
    mol, basis = _mol(WATER), ferric.BasisSet.bundled("cc-pvdz")
    with pytest.raises(ValueError, match="kind"):
        _aux(basis, mol, 1e-5, kind="cholesky")
    for threshold in (0.0, 1e-12, 0.1):
        with pytest.raises(ValueError, match="aux_threshold"):
            _aux(basis, mol, threshold)
    with pytest.raises(ValueError, match="generate_aux"):
        ferric.BasisSet.bundled("accd")
    with pytest.raises(ValueError, match="generate_aux"):
        ferric.run_rhf(mol, basis, df_j_aux="accd")
    # A g x g product needs l = 8.
    neon, qz = _mol(NE), ferric.BasisSet.bundled("cc-pvqz")
    limit = min(ferric.build_info()["libint_max_am"][k][0] for k in ("eri2", "eri3"))
    if limit < 8:
        with pytest.raises(ValueError, match=REFUSAL if SPHERICAL_ONLY else "l = 8"):
            _aux(qz, neon, 1e-10)
