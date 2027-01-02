"""`ferric.localize`: every scheme rotates the input orbitals and reaches the
maximum of its functional. Reference values: PySCF, `scripts/validation/gen_localize.py`.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

ferric = pytest.importorskip("ferric")

ETHYLENE = """6
ethylene
C  0.000000  0.000000  0.665000
C  0.000000  0.000000 -0.665000
H  0.000000  0.923000  1.237000
H  0.000000 -0.923000  1.237000
H  0.000000  0.923000 -1.237000
H  0.000000 -0.923000 -1.237000
"""
N_CORE, N_OCC = 2, 8
BLOCKS = [(0, N_CORE), (N_CORE, N_OCC)]
METHODS = ["boys", "pipek-mezey", "ibo", "edmiston-ruedenberg", "cholesky"]
# PySCF 2.x, cc-pVDZ, all eight occupied orbitals: gen_localize.py
PYSCF = {
    "edmiston-ruedenberg": 11.204260355485,
    "pipek-mezey": 5.066124278665,
    "ibo": 4.990455139146974,
}


@functools.cache
def system():
    mol = ferric.Molecule.from_xyz_string(ETHYLENE)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    scf = ferric.run_rhf(mol, bs)
    c = np.asarray(scf.mo_coefficients())
    s = np.asarray(ferric.AoIntegrals(mol, bs).overlap())
    return mol, bs, c, s


def run(method, c_orbs, **kw):
    mol, bs, _, _ = system()
    if method == "edmiston-ruedenberg":
        kw.setdefault("aux_basis", ferric.BasisSet.bundled("def2-universal-jkfit"))
    return ferric.localize(mol, bs, c_orbs, method=method, **kw)


@pytest.mark.parametrize("method", METHODS)
def test_localized_orbitals_are_a_rotation_of_the_input(method):
    _, _, c, s = system()
    occ = c[:, :N_OCC]
    res = run(method, occ)
    u, loc = np.asarray(res.u()), np.asarray(res.c_loc())
    np.testing.assert_allclose(u.T @ u, np.eye(N_OCC), atol=1e-10)
    np.testing.assert_allclose(occ @ u, loc, atol=1e-10)
    np.testing.assert_allclose(loc.T @ s @ loc, np.eye(N_OCC), atol=1e-10)
    if res.objective is not None:
        start, end = res.objective
        assert end > start


@pytest.mark.parametrize("method", sorted(PYSCF))
def test_functional_matches_pyscf(method):
    _, _, c, _ = system()
    res = (
        run(method, c[:, :N_OCC], power=2)
        if method == "ibo"
        else run(method, c[:, :N_OCC])
    )
    assert res.objective[1] == pytest.approx(PYSCF[method], abs=1e-5)


def test_boys_is_the_existing_boys_localization():
    mol, bs, c, _ = system()
    old = ferric.boys_localize(mol, bs, c[:, :N_OCC])
    np.testing.assert_array_equal(
        np.asarray(run("boys", c[:, :N_OCC]).c_loc()), old.c_loc()
    )


def carbon_bond_types(method):
    """Per valence orbital between the carbons: its pi (p_x) Mulliken weight."""
    mol, bs, c, s = system()
    loc = np.asarray(run(method, c[:, :N_OCC], blocks=BLOCKS).c_loc())[:, N_CORE:]
    atom = np.array(ferric.AoIntegrals(mol, bs).ao_atoms())
    pop = loc * (s @ loc)
    two_carbon = [
        i
        for i in range(loc.shape[1])
        if all(pop[atom == a, i].sum() > 0.3 for a in (0, 1))
    ]
    centers = np.asarray(run(method, c[:, :N_OCC], blocks=BLOCKS).centers())[N_CORE:]
    return np.abs(centers[two_carbon, 0])


def test_pipek_mezey_keeps_sigma_and_pi_apart_and_boys_mixes_them():
    # The molecule lies in the yz plane: a sigma or pi bond has its centroid in
    # the plane, a banana bond above or below it.
    for method in ("pipek-mezey", "ibo"):
        off_plane = carbon_bond_types(method)
        assert len(off_plane) == 2
        assert off_plane.max() < 1e-4
    assert carbon_bond_types("boys").min() > 0.3


def test_blocks_keep_each_span():
    _, _, c, s = system()
    res = run("pipek-mezey", c[:, :N_OCC], blocks=BLOCKS)
    u = np.asarray(res.u())
    assert np.abs(u[:N_CORE, N_CORE:]).max() == 0.0
    assert np.abs(u[N_CORE:, :N_CORE]).max() == 0.0


def test_ibo_of_a_part_needs_the_whole_occupied_and_refuses_hard_virtuals():
    _, _, c, _ = system()
    run("ibo", c[:, N_CORE:N_OCC], reference_occ=c[:, :N_OCC])
    with pytest.raises(RuntimeError, match="span of the intrinsic atomic orbitals"):
        run("ibo", c[:, N_OCC:], reference_occ=c[:, :N_OCC])


def test_intrinsic_atomic_orbitals_span_the_occupied_space():
    mol, bs, c, s = system()
    iao, atoms = ferric.intrinsic_atomic_orbitals(mol, bs, c[:, :N_OCC])
    assert iao.shape[1] == 14 and sorted(set(atoms)) == list(range(6))
    x = iao.T @ s @ c[:, :N_OCC]
    np.testing.assert_allclose(x.T @ x, np.eye(N_OCC), atol=1e-10)


def test_jacobi_localize_diagonalizes_one_operator():
    a = np.random.default_rng(1).standard_normal((5, 5))
    a = a + a.T
    u, sweeps, (start, end) = ferric.jacobi_localize(a[None], max_sweeps=200)
    d = u.T @ a @ u
    assert np.abs(d - np.diag(np.diag(d))).max() < 1e-7
    assert end > start


def test_bad_input():
    _, _, c, _ = system()
    with pytest.raises(ValueError, match="unknown method"):
        run("fock", c[:, :N_OCC])
    with pytest.raises(ValueError, match="aux_basis"):
        mol, bs, _, _ = system()
        ferric.localize(mol, bs, c[:, :N_OCC], method="edmiston-ruedenberg")
    with pytest.raises(RuntimeError, match="partition"):
        run("boys", c[:, :N_OCC], blocks=[(0, 3)])


def test_an_unknown_keyword_is_refused():
    mol, bs, c, _ = system()
    with pytest.raises(TypeError, match="unexpected keyword argument 'sweeps'"):
        ferric.localize(mol, bs, c[:, :N_OCC], sweeps=3)
    with pytest.raises(TypeError, match="unexpected keyword argument 'space'"):
        ferric.write_orbital_cubes("unused", mol, bs, c[:, :1], space=0.5)


def test_an_empty_or_overflowing_operator_stack_is_refused():
    with pytest.raises(ValueError, match="empty"):
        ferric.jacobi_localize(np.empty((0, 3, 3)))
    huge = np.array([[[4e154, 2e154], [2e154, 0.0]]])
    with pytest.raises(RuntimeError, match="finite"):
        ferric.jacobi_localize(huge)


@pytest.mark.parametrize("coupling", [1e-9, 1e-13])
def test_a_tight_angle_tolerance_is_reachable(coupling):
    a = np.array([[[1.0, coupling], [coupling, 0.0]]])
    u, _, _ = ferric.jacobi_localize(a, angle_tol=1e-14)
    assert abs((u.T @ a[0] @ u)[0, 1]) < 1e-14


@pytest.mark.parametrize("method", ["pipek-mezey", "ibo"])
def test_degenerate_pi_bonds_converge(method):
    mol = ferric.Molecule.from_xyz_string("2\nN2\nN 0 0 0\nN 0 0 1.1\n")
    bs = ferric.BasisSet.bundled("cc-pvdz")
    occ = np.asarray(ferric.run_rhf(mol, bs).mo_coefficients())[:, :7]
    res = ferric.localize(mol, bs, occ, method=method)
    assert res.sweeps < 100


CH3CL = """5
chloromethane
C   0.000000  0.000000  0.000000
Cl  0.000000  0.000000  1.780000
H   1.030000  0.000000 -0.360000
H  -0.515000  0.892000 -0.360000
H  -0.515000 -0.892000 -0.360000
"""


@functools.cache
def chloromethane():
    mol = ferric.Molecule.from_xyz_string(CH3CL)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    c = np.asarray(ferric.run_rhf(mol, bs, density_conv=1e-9).mo_coefficients())
    return mol, bs, c[:, :13]


# The functional hardly depends on how chlorine's inner orbitals are mixed, and
# the sweeps alone creep along those directions: 6822 of them for Pipek-Mezey
# at 1e-8 rad, 2614 for IBO at power 2. The values are from those runs.
@pytest.mark.parametrize(
    ("kwargs", "maximum"),
    [
        ({"method": "pipek-mezey"}, 11.1302383592),
        ({"method": "ibo", "power": 2}, 11.0013871535),
    ],
)
def test_soft_directions_converge_to_the_maximum_of_the_sweeps(kwargs, maximum):
    mol, bs, occ = chloromethane()
    res = ferric.localize(mol, bs, occ, **kwargs)
    assert abs(res.objective[1] - maximum) < 1e-9
    u = np.asarray(res.u())
    np.testing.assert_allclose(u.T @ u, np.eye(13), atol=1e-10)
    np.testing.assert_allclose(occ @ u, np.asarray(res.c_loc()), atol=1e-10)


def test_a_flat_gradient_does_not_block_the_other_steps():
    """Cl- + CH3Cl near its barrier: one direction is flat to rounding, and the
    gradient left along it must not stop the steps along the others."""
    xyz = """6
Cl- CH3Cl
C   0.000000  0.000000  0.000000
Cl  0.000000  0.000000 -2.633333
Cl  0.000000  0.000000  2.166667
H   0.000000  1.073749 -0.116052
H  -0.929894 -0.536875 -0.116052
H   0.929894 -0.536875 -0.116052
"""
    mol = ferric.Molecule.from_xyz_string(xyz, -1, 1)
    bs = ferric.BasisSet.bundled("6-31+g*")
    c = np.asarray(ferric.run_rhf(mol, bs).mo_coefficients())
    valence = np.ascontiguousarray(c[:, 11 : mol.nelec() // 2])
    res = ferric.localize(mol, bs, valence, method="pipek-mezey")
    assert res.newton_iters > 0
    assert abs(res.objective[1] - 9.28788) < 1e-3


def test_near_identical_cores_converge_at_power_four():
    mol, bs, occ = chloromethane()
    res = ferric.localize(mol, bs, occ, method="ibo", blocks=[(0, 6), (6, 13)])
    assert res.sweeps < 100


@pytest.mark.parametrize("method", ["pipek-mezey", "ibo", "edmiston-ruedenberg"])
def test_one_sweep_and_the_second_order_finish_reach_the_maximum(method):
    _, _, c, _ = system()
    swept = run(method, c[:, N_CORE:N_OCC])
    short = run(method, c[:, N_CORE:N_OCC], max_sweeps=1)
    assert short.sweeps == 1
    assert abs(short.objective[1] - swept.objective[1]) < 1e-9


def test_a_budget_too_small_for_the_ri_factors_is_refused():
    _, _, c, _ = system()
    with pytest.raises((MemoryError, RuntimeError), match="budget"):
        run("edmiston-ruedenberg", c[:, :N_OCC], memory_budget_gb=1e-4)


def test_spreads_shrink_on_localization():
    _, _, c, _ = system()
    canonical = run("cholesky", c[:, :N_OCC])
    boys = run("boys", c[:, :N_OCC])
    assert boys.spreads().sum() < canonical.spreads().sum()
    assert (boys.spreads() > 0).all()


def test_orbital_cubes_hold_the_orbitals(tmp_path):
    from ferric import viz

    mol, bs, c, _ = system()
    occ = c[:, :N_OCC]
    paths = ferric.write_orbital_cubes(
        str(tmp_path / "loc"), mol, bs, occ, indices=[0, 5], spacing=0.4
    )
    assert [p[-11:] for p in paths] == ["_mo000.cube", "_mo005.cube"]
    for i, path in zip((0, 5), paths):
        cube = viz.read_cube(path)
        nx, ny, nz = cube["values"].shape
        ix, iy, iz = nx // 2, ny // 2, nz // 3
        point = cube["origin"] + np.array([ix, iy, iz]) @ cube["axes"]
        ferric.write_orbital_cubes(
            str(tmp_path / "one"),
            mol,
            bs,
            occ,
            indices=[i],
            origin=tuple(point),
            shape=(1, 1, 1),
        )
        one = viz.read_cube(tmp_path / f"one_mo{i:03}.cube")["values"]
        assert one[0, 0, 0] == pytest.approx(cube["values"][ix, iy, iz], abs=1e-5)
    with pytest.raises(IndexError):
        ferric.write_orbital_cubes(str(tmp_path / "bad"), mol, bs, occ, indices=[99])


def test_slice_figure_draws_every_cube(tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    from ferric import viz

    mol, bs, c, _ = system()
    paths = ferric.write_orbital_cubes(
        str(tmp_path / "s"), mol, bs, c[:, :3], spacing=0.4
    )
    fig = viz.plot_orbital_slices(paths, normal="x", titles=["a", "b", "c"])
    drawn = [ax for ax in fig.axes if ax.axison]
    assert [ax.get_title() for ax in drawn] == ["a", "b", "c"]


def test_jupyter_helpers():
    from ferric import viz

    mol, bs, c, _ = system()
    res = run("pipek-mezey", c[:, :N_OCC], blocks=BLOCKS)
    labels = viz.orbital_labels(mol, bs, res.c_loc())
    assert sorted(labels[:N_CORE]) == ["C1", "C2"]
    assert sum(set(x.split("-")) == {"C1", "C2"} for x in labels) == 2
    assert sum("H" in x for x in labels) == 4
    table = viz.orbital_table(mol, bs, res)
    assert "<table>" in table._repr_html_() and "C1" in repr(table)
