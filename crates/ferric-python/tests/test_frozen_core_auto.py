"""`frozen_core="auto"` in the Python bindings: the standard small-core count,
resolved against the molecule and basis of the call.

The CLI's TOML has taken `frozen_core = "auto"` since the key grew a string
form; the bindings took an `int` only, so a Python caller had to count core
orbitals by hand -- a number that is molecule-specific AND basis-specific (an
ECP has already removed some of those orbitals), so it goes silently wrong when
either changes. The energy is the only symptom.

Both front ends now resolve through the one definition of the convention,
`Molecule::auto_frozen_core`, so the bars here are equalities against the
hand-counted value rather than reference energies:

* water / cc-pVDZ: 1 (oxygen's 1s; the hydrogens have no core)
* CO / cc-pVDZ: 2 (one 1s each) -- also the molecule that catches `True`
  being coerced to the orbital count 1 instead of meaning "auto"
* HI / def2-SVP: 9, NOT 23 -- the 28-electron def2 ECP on iodine has already
  taken 14 orbitals out of the MO space, and 9 (4s4p4d) is what is left.
  `test_ecp_correlated_references.py` pins the same 9 by hand.

A frozen core is a code path, not a number multiplied in at the end, so an
energy that matches an explicit count to the last bit is the check that `"auto"`
resolved to exactly that count.
"""

from __future__ import annotations

import functools
from collections import abc

import pytest

ferric = pytest.importorskip("ferric")

WATER = "3\n\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n"
CO = "2\n\nC 0 0 0\nO 0 0 1.128\n"
HI = "2\n\nH 0 0 0\nI 0 0 1.61\n"


@functools.cache
def mol(xyz: str, charge: int = 0, multiplicity: int = 1):
    return ferric.Molecule.from_xyz_string(
        xyz, charge=charge, multiplicity=multiplicity
    )


@functools.cache
def dz():
    return ferric.BasisSet.bundled("cc-pvdz"), ferric.BasisSet.bundled("cc-pvdz-ri")


@functools.cache
def svp():
    return ferric.BasisSet.bundled("def2-svp"), ferric.BasisSet.bundled(
        "def2-svp-rifit"
    )


def _run_rimp2(xyz: str, frozen_core, ecp: bool):
    obs, aux = svp() if ecp else dz()
    return ferric.run_rimp2(mol(xyz), obs, aux, frozen_core=frozen_core).mp2_corr


@functools.cache
def _rimp2_cached(xyz: str, keyed_frozen_core, ecp: bool):
    return _run_rimp2(xyz, keyed_frozen_core[1], ecp)


def rimp2(xyz: str, frozen_core, ecp: bool = False):
    """`run_rimp2` correlation energy at one `frozen_core` spelling.

    The cache key carries the type name because `hash(True) == hash(1)` in
    Python: a plain `functools.cache` on `frozen_core` would hand
    `rimp2(CO, 1)` the entry computed for `rimp2(CO, True)`, which is exactly
    the confusion `test_true_means_auto_not_one_orbital` exists to catch.
    Unhashable spellings -- the TypeError cases -- cannot be cache keys at
    all, so they go straight to the binding.
    """
    if not isinstance(frozen_core, abc.Hashable):
        return _run_rimp2(xyz, frozen_core, ecp)
    return _rimp2_cached(xyz, (type(frozen_core).__name__, frozen_core), ecp)


# ── Molecule.auto_frozen_core: the count itself ────────────────────────────


def test_auto_frozen_core_counts_the_small_core():
    assert mol(WATER).auto_frozen_core() == 1
    assert mol(CO).auto_frozen_core() == 2
    # Iodine all-electron: 1s2s2p3s3p3d4s4p4d.
    assert mol(HI).auto_frozen_core() == 23


def test_auto_frozen_core_discounts_the_ecp_with_a_basis():
    # The whole reason the accessor takes a basis: the def2 ECP on iodine has
    # removed 28 electrons = 14 orbitals, so only 9 remain to freeze. Without
    # the basis the answer is the all-electron count, which would freeze
    # orbitals this calculation does not have.
    assert mol(HI).auto_frozen_core(svp()[0]) == 9
    # An all-electron basis changes nothing.
    assert mol(WATER).auto_frozen_core(dz()[0]) == 1


def test_auto_frozen_core_skips_ghost_centers():
    # A counterpoise ghost carries basis functions but no electrons, so it has
    # no core to freeze; counting its element's core would freeze a real
    # valence orbital of the rest of the system.
    ghost = ferric.Molecule.from_arrays(
        ["O", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.8]], ghost=[True, False]
    )
    assert ghost.auto_frozen_core() == 1


# ── frozen_core="auto" through a binding ───────────────────────────────────


def test_auto_matches_the_hand_counted_integer():
    assert rimp2(WATER, "auto") == rimp2(WATER, 1)
    assert rimp2(CO, "auto") == rimp2(CO, 2)


def test_auto_is_not_the_all_electron_run():
    # Guards against a vacuous pass: if "auto" silently fell through to 0,
    # every equality above would still hold for a 0-core molecule.
    assert rimp2(WATER, "auto") != rimp2(WATER, 0)


def test_auto_follows_the_ecp_through_the_binding():
    # 9, not 23: resolution happens after the ECP is applied to the molecule.
    assert rimp2(HI, "auto", ecp=True) == rimp2(HI, 9, ecp=True)
    assert rimp2(HI, "auto", ecp=True) != rimp2(HI, 0, ecp=True)


def test_none_and_zero_and_omitted_all_correlate_everything():
    obs, aux = dz()
    omitted = ferric.run_rimp2(mol(WATER), obs, aux).mp2_corr
    assert rimp2(WATER, 0) == omitted
    assert rimp2(WATER, "none") == omitted


def test_true_means_auto_not_one_orbital():
    # `bool` is a subclass of `int` in Python, so a binding that left True to
    # integer extraction would freeze ONE orbital and return a plausible,
    # wrong energy. CO's small core is 2, so the two readings differ here.
    assert rimp2(CO, True) == rimp2(CO, 2)
    assert rimp2(CO, True) != rimp2(CO, 1)
    assert rimp2(CO, False) == rimp2(CO, 0)


def test_auto_is_spelled_loosely():
    assert rimp2(WATER, "AUTO") == rimp2(WATER, "auto")
    assert rimp2(WATER, " auto ") == rimp2(WATER, "auto")


# ── refusals, all before any integral is computed ──────────────────────────


def test_unknown_spelling_raises():
    with pytest.raises(ValueError, match="unknown value"):
        rimp2(WATER, "fc")
    # The error must name the spelling that IS accepted.
    with pytest.raises(ValueError, match="auto"):
        rimp2(WATER, "core")


def test_negative_count_raises():
    with pytest.raises(ValueError, match=">= 0"):
        rimp2(WATER, -1)


def test_wrong_type_raises_type_error():
    for bad in (1.5, [1], {"n": 1}):
        with pytest.raises(TypeError, match="frozen_core"):
            rimp2(WATER, bad)


def test_auto_that_freezes_everything_raises_and_says_so():
    # Li+ : 2 electrons, one occupied orbital, and the convention wants to
    # freeze that one. Better an error naming "auto" than a zero correlation
    # energy, or a kernel message quoting a count the caller never typed.
    obs, aux = dz()
    with pytest.raises(ValueError, match='frozen_core="auto"'):
        ferric.run_rimp2(mol("1\n\nLi 0 0 0\n", 1, 1), obs, aux, frozen_core="auto")


# ── the surface is the same on every correlation entry point ───────────────


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda m, o, a, fc: ferric.run_rimp2(m, o, a, frozen_core=fc).mp2_corr,
            id="rimp2",
        ),
        pytest.param(
            lambda m, o, a, fc: ferric.run_mp3(m, o, a, frozen_core=fc).e_corr, id="mp3"
        ),
        pytest.param(
            lambda m, o, a, fc: (
                ferric.run_ccsd(m, o, a, frozen_core=fc).correlation_energy
            ),
            id="ccsd",
        ),
        pytest.param(
            lambda m, o, a, fc: (
                ferric.run_laplace_mp2(m, o, a, frozen_core=fc).mp2_corr
            ),
            id="laplace-mp2",
        ),
        pytest.param(
            lambda m, o, a, fc: ferric.run_scs_mp2(m, o, a, frozen_core=fc).scs_corr,
            id="scs-mp2",
        ),
    ],
)
def test_auto_is_accepted_by_the_mp2_and_cc_family(call):
    # One `frozen_core` type for the whole family: the keyword is shared, so a
    # binding that missed the new spelling would be a TypeError here.
    obs, aux = dz()
    m = mol(WATER)
    assert call(m, obs, aux, "auto") == call(m, obs, aux, 1)


# ── The basis-NAME bindings (run_optimize / run_frequencies) ───────────────


def test_auto_resolves_for_the_bindings_that_take_a_basis_name():
    """`run_optimize` and `run_frequencies` take `basis_name`, not a prepared
    `BasisSet`, so they resolve `"auto"` down a second path that has to load
    the basis itself (`frozen_core::resolve_named`).

    `method="oo-rimp2"` is the probe: it refuses ANY nonzero frozen core
    because the core-active and core-virtual rotations are not optimised, and
    it refuses before an integral is computed. So the refusal firing for
    `"auto"` -- quoting water's small core, 1 -- is the resolution happening,
    and it needs no gradient, which keeps this test honest on a build whose
    libint2 has no derivative integral classes.
    """
    m = mol(WATER)
    with pytest.raises(ValueError, match=r"needs frozen_core=0 \(got 1\)"):
        ferric.run_optimize(
            m,
            "cc-pvdz",
            method="oo-rimp2",
            auxbasis="cc-pvdz-ri",
            frozen_core="auto",
            max_steps=1,
        )
    # ... and the same count written out by hand is refused identically: the
    # string spelling resolved to the number, it did not take another route.
    with pytest.raises(ValueError, match=r"needs frozen_core=0 \(got 1\)"):
        ferric.run_optimize(
            m,
            "cc-pvdz",
            method="oo-rimp2",
            auxbasis="cc-pvdz-ri",
            frozen_core=1,
            max_steps=1,
        )


def test_basis_name_bindings_reject_an_unknown_spelling():
    # The string is parsed before the basis is loaded, so a typo is this
    # keyword's own error and not a basis-set error.
    with pytest.raises(ValueError, match="unknown value"):
        ferric.run_frequencies(
            mol(WATER),
            "cc-pvdz",
            method="rimp2",
            auxbasis="cc-pvdz-ri",
            frozen_core="fc",
        )


# ── QCSchema ──────────────────────────────────────────────────────────────


def _qcschema_mp2(frozen_core):
    from ferric import qcschema

    return qcschema.run(
        {
            "schema_name": "qcschema_input",
            "schema_version": 1,
            "driver": "energy",
            "model": {"method": "mp2", "basis": "cc-pvdz"},
            "molecule": {
                "symbols": ["O", "H", "H"],
                "geometry": [
                    0.0,
                    0.0,
                    0.2226,
                    0.0,
                    1.4277,
                    -0.8904,
                    0.0,
                    -1.4277,
                    -0.8904,
                ],
            },
            "keywords": {"auxbasis": "cc-pvdz-ri", "frozen_core": frozen_core},
        }
    )


def test_qcschema_passes_the_string_spelling_through():
    """`qcschema.run` whitelists `frozen_core` and hands keywords to the
    driver unchanged, so the string form arrives at the binding -- but the
    allowlist is per-driver and a value that fails to extract surfaces as a
    QCSchema `error`, not a raised exception, so it is worth pinning.
    """
    auto = _qcschema_mp2("auto")
    assert auto["success"], auto
    assert auto["return_result"] == _qcschema_mp2(1)["return_result"]
    assert _qcschema_mp2("none")["return_result"] == _qcschema_mp2(0)["return_result"]
    # Frozen core is not a no-op at this geometry, or the equalities above
    # would hold for the wrong reason.
    assert auto["return_result"] != _qcschema_mp2(0)["return_result"]


def test_qcschema_reports_an_unknown_spelling_as_an_input_error():
    bad = _qcschema_mp2("fc")
    assert not bad["success"]
    assert "unknown value" in bad["error"]["error_message"]
