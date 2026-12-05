"""ferric.tracking: following one excited state into another calculation.

Two kinds of test. The first group is arithmetic on fixed spectra, including
the HBC530 numbers that motivated the rule (transition-dipole direction alone
matches every root of an elongated chromophore; the magnitude discriminates).
The second runs two real calculations and tracks a state between them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from ferric.tracking import (
    ReferenceState,
    inherit_sensitivity,
    reference_state,
    track_state,
)

ferric = pytest.importorskip("ferric")
ROOT = Path(__file__).resolve().parents[3]
HARTREE_TO_EV = 27.211386245988


@dataclass
class FakeResult:
    """The three attributes `track_state` reads off a TddftResult."""

    excitation_energies: np.ndarray
    transition_dipoles: np.ndarray
    oscillator_strengths: np.ndarray
    hole_weights: np.ndarray | None = None
    particle_weights: np.ndarray | None = None


def spectrum(energies_ev, mu2, tilt=0.0):
    """Roots at `energies_ev` with |mu|^2 = `mu2`, all along x up to `tilt`."""
    e = np.asarray(energies_ev, dtype=float)
    mu = np.zeros((e.size, 3))
    for k, m2 in enumerate(mu2):
        axis = np.array([1.0, tilt * (-1) ** k, 0.0])
        axis /= np.linalg.norm(axis)
        mu[k] = np.sqrt(m2) * axis * (-1) ** k  # arbitrary per-root sign
    f = 2.0 / 3.0 * e / HARTREE_TO_EV * (mu**2).sum(axis=1)
    return FakeResult(e / HARTREE_TO_EV, mu, f)


def test_direction_alone_matches_every_root_of_an_elongated_dye():
    """HBC530 in a stacked cluster: all 14 roots pass the |cos| filter.

    The |mu|^2 fractions are the measured ones (root 1 holds 0.693, every
    other root at most 0.099), so the rule must select root 1 alone.
    """
    frac = [
        0.693,
        0.099,
        0.04,
        0.03,
        0.025,
        0.02,
        0.02,
        0.015,
        0.01,
        0.01,
        0.093,
        0.01,
        0.01,
        0.097,
    ]
    energies = 2.98 + 0.21 * np.arange(14)
    ref = ReferenceState(dipole=(2.0, 0.0, 0.0), energy_ev=3.261)
    mu2 = [f * ref.mu2 for f in frac]
    target = spectrum(energies, mu2, tilt=0.15)

    hit = track_state(ref, target)
    assert min(hit.abs_cos) >= 0.70, "every root passes the direction filter"
    assert hit.captured and hit.roots == (0,)
    assert hit.energy_ev == pytest.approx(energies[0])
    assert hit.shift_ev == pytest.approx(energies[0] - 3.261)
    assert hit.weight == pytest.approx(0.693)
    assert hit.span_ev == 0.0
    # Not knife-edge: any inheritor gate between 0.11 and 0.69 picks root 1.
    scan = inherit_sensitivity(ref, target, gates=(0.15, 0.25, 0.35, 0.55))
    assert {g: s.roots for g, s in scan.items()} == {g: (0,) for g in scan}
    # A gate at 0.09 would be: roots 2, 11 and 14 sit at 0.093 to 0.099.
    assert len(track_state(ref, target, inherit_min=0.09).roots) == 4


def test_split_intensity_is_averaged_and_the_span_guard_refuses():
    ref = ReferenceState(dipole=(1.0, 0.0, 0.0), energy_ev=3.0)
    # Two inheritors 0.2 eV apart carrying 0.3 each: captured, weighted mean.
    near = spectrum([3.1, 3.3], [0.3, 0.3])
    hit = track_state(ref, near)
    assert hit.captured and hit.roots == (0, 1)
    assert hit.energy_ev == pytest.approx(3.2)
    assert hit.weight == pytest.approx(0.6)
    assert hit.span_ev == pytest.approx(0.2)
    # The same intensity spread over 0.8 eV is two bands, not one state.
    far = spectrum([3.1, 3.9], [0.3, 0.3])
    out = track_state(ref, far)
    assert not out.captured and "span" in out.reason and out.energy_ev is None
    assert out.roots == (0, 1)  # the inheritors are still reported


@pytest.mark.parametrize(
    "mu2, reason",
    [
        ([0.2, 0.15], "no candidate"),  # nothing reaches the 0.25 gate
        ([0.26, 0.05], "below"),  # one inheritor, total 0.26 < 0.40
    ],
)
def test_the_two_intensity_conditions_are_separate(mu2, reason):
    ref = ReferenceState(dipole=(1.0, 0.0, 0.0), energy_ev=3.0)
    out = track_state(ref, spectrum([3.1, 3.2], mu2))
    assert not out.captured and reason in out.reason


def test_a_perpendicular_root_fails_the_direction_filter():
    ref = ReferenceState(dipole=(1.0, 0.0, 0.0), energy_ev=3.0)
    mu = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.9]])
    e = np.array([3.1, 3.4]) / HARTREE_TO_EV
    out = track_state(ref, FakeResult(e, mu, np.zeros(2)))
    assert not out.captured and "no root reaches" in out.reason


def test_thresholds_are_reported_and_a_dark_reference_is_refused():
    ref = ReferenceState(dipole=(1.0, 0.0, 0.0), energy_ev=3.0)
    out = track_state(ref, spectrum([3.1], [1.0]), cos_min=0.5, capture_min=0.9)
    assert out.thresholds["cos_min"] == 0.5 and out.thresholds["capture_min"] == 0.9
    with pytest.raises(ValueError, match="dark"):
        reference_state(spectrum([3.0], [0.0]))
    with pytest.raises(ValueError, match="together"):
        track_state(ref, spectrum([3.1], [1.0]), on_atoms=[0])


def test_the_locality_filter_needs_and_uses_per_atom_weights():
    ref = ReferenceState(dipole=(1.0, 0.0, 0.0), energy_ev=3.0)
    target = spectrum([3.1, 3.2], [0.5, 0.45])
    with pytest.raises(ValueError, match="atom_character"):
        track_state(ref, target, on_atoms=[0, 1], fragment_min=0.8)
    # Root 1 sits on atoms 0-1, root 2 on atoms 2-3.
    target.hole_weights = np.array([[0.6, 0.4, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])
    target.particle_weights = np.array([[0.5, 0.5, 0.0, 0.0], [0.1, 0.0, 0.4, 0.5]])
    hit = track_state(ref, target, on_atoms=[0, 1], fragment_min=0.8)
    assert hit.roots == (0,) and hit.fragment_weight == pytest.approx((1.0, 0.05))
    # Without the filter both roots inherit.
    assert track_state(ref, target).roots == (0, 1)


def test_tracks_a_real_state_from_the_monomer_into_a_two_fragment_system():
    """The ethylene pi -> pi* of the monomer, found again 8 A from a carbonyl.

    The pair's spectrum has five other roots below it, four of them
    charge-transfer across the gap, so the root index does not carry over:
    the monomer's bright state is root 2 there and root 6 in the pair. The
    locality filter is given the ethylene atoms and must keep the same root.
    """
    bs = ferric.BasisSet.bundled("6-31g")
    aux = ferric.BasisSet.bundled("cc-pvdz-ri")
    kw = dict(functional="B3LYP", method="tda", solver="davidson")
    mono = ferric.run_tddft(
        ferric.Molecule.from_xyz(str(ROOT / "testdata/molecules/c2h4.xyz")),
        bs,
        aux,
        n_roots=3,
        atom_character="mulliken",
        **kw,
    )
    pair = ferric.run_tddft(
        ferric.Molecule.from_xyz(
            str(ROOT / "testdata/molecules/validation/h2co_c2h4_8ang.xyz")
        ),
        bs,
        aux,
        n_roots=6,
        atom_character="mulliken",
        **kw,
    )
    ref = reference_state(mono)
    assert ref.root == 1  # the bright pi -> pi*, not the lowest root
    hit = track_state(ref, pair)
    assert hit.captured, hit.reason
    assert hit.roots == (5,)
    assert hit.energy_ev == pytest.approx(9.15, abs=0.05)
    assert hit.weight > 0.9
    # The ethylene atoms are 4-9 of the pair; the state stays on them.
    local = track_state(ref, pair, on_atoms=range(4, 10), fragment_min=0.9)
    assert local.roots == hit.roots
    # Asking for it on the formaldehyde atoms finds nothing.
    assert not track_state(ref, pair, on_atoms=range(4), fragment_min=0.9).captured
