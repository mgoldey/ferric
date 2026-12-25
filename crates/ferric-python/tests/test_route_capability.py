"""Up-front refusals: the route capability table (`check_route`,
`route_capabilities`) and the GW/BSE memory pre-flight, which refuse before
the reference SCF instead of after it (and, for BSE, after an all-MO G0W0)."""

import ferric
import pytest

WATER = (
    "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n"
)


@pytest.fixture(scope="module")
def system():
    mol = ferric.Molecule.from_xyz_string(WATER)
    return (
        mol,
        ferric.BasisSet.bundled("cc-pvdz"),
        ferric.BasisSet.bundled("cc-pvdz-ri"),
    )


def scf_events(run):
    """(result or exception, SCF progress events seen while `run` ran)."""
    events = []
    with ferric.on_progress(events.append):
        try:
            out = run()
        except ferric.FerricError as e:
            out = e
    return out, events


# --- the table -----------------------------------------------------------


def test_supported_routes_pass():
    assert ferric.check_route("ccsd(t)") is None
    assert ferric.check_route("rimp2", task="optimize", multiplicity=2) is None
    assert ferric.check_route("ksdft", task="gradient", solvent=True) is None
    assert ferric.check_route("rhf", relativistic=True) is None


def test_refusal_names_the_axis_and_the_alternatives():
    with pytest.raises(ferric.UnsupportedError) as ei:
        ferric.check_route("ccsd(t)", task="optimize")
    msg = str(ei.value)
    assert 'a nuclear gradient for method kind "ccsd(t)"' in msg
    assert '"rimp2"' in msg and '"pdep-rpa"' in msg and '"ccd"' not in msg
    # Also a NotImplementedError, as every UnsupportedError is.
    assert isinstance(ei.value, NotImplementedError)

    with pytest.raises(
        ferric.UnsupportedError, match="open-shell nuclear gradient"
    ) as ei:
        ferric.check_route("pdep-rpa", task="gradient", multiplicity=2, solvent=True)
    assert str(ei.value).endswith(
        'kinds that run this combination: "uhf", "rohf", "ksdft"'
    )
    with pytest.raises(ferric.UnsupportedError, match="no method kind runs"):
        ferric.check_route("rhf", task="gradient", relativistic=True)
    # IEF-PCM is wired into the optimize gradient, not frequencies.
    assert ferric.check_route("rhf", task="optimize", solvent=True) is None
    with pytest.raises(ferric.UnsupportedError, match="solvent with the frequencies"):
        ferric.check_route("rhf", task="frequencies", solvent=True)


def test_unknown_kind_and_task():
    with pytest.raises(ferric.UnsupportedError, match='"opmp3"'):
        ferric.check_route("mp4")
    with pytest.raises(ferric.InputError, match="unknown task"):
        ferric.check_route("rhf", task="hessian")


def test_table_agrees_with_check_route():
    rows = ferric.route_capabilities()
    assert [r["kind"] for r in rows][:4] == ["rhf", "uhf", "rohf", "ksdft"]
    for r in rows:
        k = r["kind"]
        cases = [
            ({"task": "gradient"}, r["gradient"]),
            ({"multiplicity": 2}, r["open_shell_energy"]),
            ({"task": "gradient", "multiplicity": 2}, r["open_shell_gradient"]),
            ({"solvent": True}, r["solvent_energy"]),
            ({"task": "gradient", "solvent": True}, r["solvent_gradient"]),
            ({"relativistic": True}, r["relativistic_energy"]),
        ]
        for kw, ok in cases:
            if ok:
                ferric.check_route(k, **kw)
            else:
                with pytest.raises(ferric.UnsupportedError):
                    ferric.check_route(k, **kw)


# --- the GW / BSE memory pre-flight ---------------------------------------


@pytest.mark.parametrize("fn", ["run_bse_tda", "run_bse_full"])
def test_dense_bse_refused_before_the_scf(system, fn):
    mol, bs, aux = system
    run = getattr(ferric, fn)
    # cc-pVDZ water: nocc=5, nvir=19, (ia)=95; the dense matrices need
    # 95^2 * 8 B per matrix (72 kB; 9 for the full problem, the eigensolver's
    # output included = 650 kB), the all-MO b_full 84*24*24*8 = 387 kB. 100 kB
    # fits neither, so b_full is what is named; 0.0006 GiB (644 kB) fits b_full
    # with its rotation to the modes (142 kB) and two inverse-dielectric matrices
    # (113 kB) beside it, 642 kB, but not the full problem's nine.
    out, events = scf_events(lambda: run(mol, bs, aux, memory_budget_gb=1e-4))
    assert isinstance(out, ferric.MemoryBudgetError), out
    assert isinstance(out, RuntimeError)
    assert "before the reference SCF" in str(out) and "b_full" in str(out)
    assert events == []
    if fn == "run_bse_full":
        out, events = scf_events(lambda: run(mol, bs, aux, memory_budget_gb=6e-4))
        assert isinstance(out, ferric.MemoryBudgetError), out
        assert 'solver="davidson"' in str(out) and "(ia) matrices" in str(out)
        assert events == []


def test_gw_qp_window_past_the_basis_refused_before_the_scf(system):
    mol, bs, aux = system
    out, events = scf_events(lambda: ferric.run_gw(mol, bs, aux, qp_mos=(0, 25)))
    assert isinstance(out, ferric.FerricError), out
    assert "qp_mos upper bound 25" in str(out) and "before the reference SCF" in str(
        out
    )
    assert events == []


def test_gw_full_rank_stack_is_counted(system):
    mol, bs, aux = system
    # Full rank: two matrices of the stack, 2 * 84^2 * 8 = 113 kB, beside b_full
    # (the rest on scratch disk).
    out, events = scf_events(lambda: ferric.run_gw(mol, bs, aux, memory_budget_gb=2e-4))
    assert isinstance(out, ferric.MemoryBudgetError), out
    assert "inverse-dielectric stack" in str(out)
    assert events == []


def test_a_fitting_gw_still_runs(system):
    mol, bs, aux = system
    out, events = scf_events(lambda: ferric.run_gw(mol, bs, aux, qp_mos=(4, 5)))
    assert not isinstance(out, Exception), out
    assert len(events) > 0, "the reference SCF reports progress"
