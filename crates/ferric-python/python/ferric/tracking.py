"""Follow one excited state from a reference calculation into another one.

The problem: a dye's bright state has to be located again after the
environment changes (a solvent model, a stacked partner, a bigger cluster),
and the root index does not survive that change. Mixing moves intensity
between roots and reorders them.

What works, and what does not. A root's transition dipole has two parts, a
direction and a magnitude, and only the magnitude discriminates:

* **Direction alone is degenerate.** An elongated chromophore polarizes every
  root along its long axis, so ``|cos θ|`` against the reference dipole is
  near 1 for all of them. Measured on the push-pull dye HBC530 in a stacked
  RNA cluster (B3LYP/TDA/def2-SVP, 14 roots): every root has
  ``|cos θ| >= 0.70``, the top five between 0.98 and 1.00.
* **Magnitude discriminates.** In the same spectrum, as a fraction of the
  isolated molecule's ``|mu_ref|^2``, root 1 carries 0.69 and every other root
  at most 0.099.

So the rule here keeps ``|cos θ|`` as a cheap direction filter and decides on
``|mu_n|^2`` relative to the reference. Per-root dipole signs are arbitrary
(the phase of the root), so the cosine is always taken in absolute value.

The rule, with its defaults:

1. candidates are the roots with ``|cos θ| >= cos_min`` (0.70);
2. the *inheritors* are the candidates with
   ``|mu_n|^2 >= inherit_min * |mu_ref|^2`` (0.25);
3. the state is **captured** when there is at least one inheritor, their
   intensity ``sum |mu_n|^2 >= capture_min * |mu_ref|^2`` (0.40), and they
   span at most ``span_max_ev`` (0.5 eV);
4. the reported energy is the ``|mu|^2``-weighted mean over the inheritors.

**The defaults are heuristics, not physics.** They were fixed on one dye
family (the Pepper/HBC series, pre-registered in a single campaign) and they
encode what counts as "the same state" for an absorption screen, which is a
choice about tolerance, not a property of the Hamiltonian. Every one of them
is an argument. Report the ones you used, and check that the answer does not
balance on them: ``inherit_sensitivity`` re-runs the rule over a range of
``inherit_min``.

Example::

    import ferric
    from ferric.tracking import reference_state, track_state

    iso = ferric.run_tddft(dye, bs, aux, functional="B3LYP", n_roots=6)
    clu = ferric.run_tddft(cluster, bs, aux, functional="B3LYP", n_roots=14)
    ref = reference_state(iso)                     # brightest root of the dye
    hit = track_state(ref, clu)
    if hit.captured:
        print(hit.roots, hit.energy_ev, hit.shift_ev, hit.weight)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .units import HARTREE_TO_EV

__all__ = [
    "COS_MIN",
    "CAPTURE_MIN",
    "INHERIT_MIN",
    "SPAN_MAX_EV",
    "ReferenceState",
    "TrackedState",
    "inherit_sensitivity",
    "reference_state",
    "track_state",
]

#: Smallest ``|cos θ|`` against the reference dipole that makes a root a
#: candidate. A direction filter only: see the module docstring.
COS_MIN = 0.70

#: Smallest ``|mu_n|^2 / |mu_ref|^2`` that makes a candidate an inheritor.
INHERIT_MIN = 0.25

#: Smallest ``sum |mu_n|^2 / |mu_ref|^2`` over the inheritors for a capture.
CAPTURE_MIN = 0.40

#: Largest energy span (eV) of the inheritors for a capture.
SPAN_MAX_EV = 0.5


@dataclass(frozen=True)
class ReferenceState:
    """The root being followed: its transition dipole and, optionally, where it
    sits and what it looked like.

    ``dipole`` is in atomic units, any sign (only the direction and the squared
    length are used). ``energy_ev`` is only used to report ``shift_ev``.
    """

    dipole: tuple[float, float, float]
    energy_ev: float | None = None
    root: int | None = None
    oscillator_strength: float | None = None
    #: Per-atom hole and particle weights of the reference root, when the
    #: reference run reported them. Carried for the caller's own use;
    #: ``track_state`` reads the target's weights, not these.
    hole: tuple[float, ...] | None = None
    particle: tuple[float, ...] | None = None

    @property
    def mu2(self) -> float:
        """``|mu_ref|^2`` (a.u.)."""
        return float(np.dot(self.dipole, self.dipole))


@dataclass(frozen=True)
class TrackedState:
    """What ``track_state`` found.

    ``captured`` is the verdict; ``reason`` says which condition failed when it
    is ``False``, and is ``"captured"`` when it is ``True``. ``roots`` is the
    inheritor set whether or not the verdict is a capture, so a failure can be
    read; ``energy_ev`` and ``shift_ev`` are ``None`` unless it is, which is
    what forces a caller to look at ``captured``. The diagnostic arrays cover
    every root of the target, in its root order.
    """

    captured: bool
    reason: str
    roots: tuple[int, ...]
    energy_ev: float | None
    shift_ev: float | None
    weight: float
    span_ev: float
    abs_cos: tuple[float, ...]
    mu2_fraction: tuple[float, ...]
    fragment_weight: tuple[float, ...] | None
    thresholds: dict[str, float | None]


def _dipoles_and_energies(result: Any) -> tuple[np.ndarray, np.ndarray]:
    mu = np.atleast_2d(np.asarray(result.transition_dipoles, dtype=float))
    e = np.asarray(result.excitation_energies, dtype=float) * HARTREE_TO_EV
    if mu.shape[0] != e.size or mu.shape[1] != 3:
        raise ValueError(
            f"transition_dipoles {mu.shape} does not match {e.size} excitation energies"
        )
    return mu, e


def reference_state(result: Any, root: int | None = None) -> ReferenceState:
    """The reference root of a ``TddftResult``: ``root``, or the brightest one.

    "Brightest" is the largest oscillator strength among the roots the run
    returned, which is only the same state as the experimental band when the
    window is wide enough to hold it. Pass ``root`` when you know the index.

    Raises ``ValueError`` for a dark reference root: a zero dipole has no
    direction and no intensity to inherit.
    """
    mu, e = _dipoles_and_energies(result)
    f = np.asarray(result.oscillator_strengths, dtype=float)
    k = int(np.argmax(f)) if root is None else int(root)
    if not 0 <= k < e.size:
        raise ValueError(f"root {k} out of range for {e.size} roots")
    d = tuple(float(v) for v in mu[k])
    if float(np.dot(d, d)) <= 0.0:
        raise ValueError(
            f"root {k} is dark (|mu|^2 = 0); it cannot be tracked by its transition dipole"
        )
    hole = particle = None
    h = getattr(result, "hole_weights", None)
    p = getattr(result, "particle_weights", None)
    if h is not None and p is not None:
        hole = tuple(float(v) for v in np.asarray(h)[k])
        particle = tuple(float(v) for v in np.asarray(p)[k])
    return ReferenceState(
        dipole=d,
        energy_ev=float(e[k]),
        root=k,
        oscillator_strength=float(f[k]),
        hole=hole,
        particle=particle,
    )


def track_state(
    reference: ReferenceState | Any,
    target: Any,
    *,
    cos_min: float = COS_MIN,
    inherit_min: float = INHERIT_MIN,
    capture_min: float = CAPTURE_MIN,
    span_max_ev: float = SPAN_MAX_EV,
    on_atoms: Sequence[int] | None = None,
    fragment_min: float | None = None,
) -> TrackedState:
    """Find the reference state among ``target``'s roots.

    ``reference`` is a ``ReferenceState`` or any TDDFT result, in which case
    ``reference_state`` takes its brightest root. ``target`` is a TDDFT result,
    or any object with ``transition_dipoles`` and ``excitation_energies``
    (Hartree, as ferric reports them).

    The four thresholds are the rule in the module docstring; all of them are
    heuristics from one dye family. ``on_atoms`` and ``fragment_min`` add an
    optional locality condition: an inheritor must carry at least
    ``fragment_min`` of its mean hole-and-particle weight on those atoms, which
    needs ``target`` to have been run with ``atom_character=``. That condition
    is off by default, so the defaults reproduce the dipole-only rule exactly.
    """
    ref = (
        reference
        if isinstance(reference, ReferenceState)
        else reference_state(reference)
    )
    mu, e = _dipoles_and_energies(target)
    mu2 = (mu**2).sum(axis=1)
    norm = np.sqrt(mu2)
    d = np.asarray(ref.dipole, dtype=float)
    ref_mu2 = float(np.dot(d, d))
    if ref_mu2 <= 0.0:
        raise ValueError("the reference dipole is zero; nothing to track")
    with np.errstate(divide="ignore", invalid="ignore"):
        abs_cos = np.abs(mu @ d) / (norm * np.sqrt(ref_mu2))
    abs_cos = np.nan_to_num(abs_cos, nan=0.0, posinf=0.0, neginf=0.0)
    frac = mu2 / ref_mu2

    frag = None
    if (on_atoms is None) != (fragment_min is None):
        raise ValueError("on_atoms and fragment_min are set together or not at all")
    if on_atoms is not None:
        hole = getattr(target, "hole_weights", None)
        particle = getattr(target, "particle_weights", None)
        if hole is None or particle is None:
            raise ValueError(
                "on_atoms needs per-atom weights: run the target with "
                'atom_character="mulliken" (or "lowdin")'
            )
        idx = list(dict.fromkeys(int(a) for a in on_atoms))
        h = np.asarray(hole, dtype=float)[:, idx].sum(axis=1)
        p = np.asarray(particle, dtype=float)[:, idx].sum(axis=1)
        frag = 0.5 * (h + p)

    candidate = abs_cos >= cos_min
    inherit = candidate & (frac >= inherit_min)
    if frag is not None:
        inherit = inherit & (frag >= float(fragment_min))

    roots = tuple(int(i) for i in np.flatnonzero(inherit))
    weight = float(frac[inherit].sum())
    span = float(e[inherit].max() - e[inherit].min()) if roots else 0.0
    energy = (
        float((mu2[inherit] * e[inherit]).sum() / mu2[inherit].sum()) if roots else None
    )

    if not candidate.any():
        reason = f"no root reaches |cos| {cos_min:g} (largest {abs_cos.max():.3f})"
    elif not roots:
        best = float(frac[candidate].max())
        reason = (
            f"no candidate reaches |mu|^2 {inherit_min:g} of the reference "
            f"(largest {best:.3f})"
        )
    elif weight < capture_min:
        reason = f"inherited intensity {weight:.3f} below {capture_min:g}"
    elif span > span_max_ev:
        reason = f"inheritors span {span:.3f} eV, above {span_max_ev:g} eV"
    else:
        reason = "captured"
    captured = reason == "captured"

    return TrackedState(
        captured=captured,
        reason=reason,
        roots=roots,
        energy_ev=energy if captured else None,
        shift_ev=(
            energy - ref.energy_ev
            if captured and energy is not None and ref.energy_ev is not None
            else None
        ),
        weight=weight,
        span_ev=span,
        abs_cos=tuple(float(v) for v in abs_cos),
        mu2_fraction=tuple(float(v) for v in frac),
        fragment_weight=None if frag is None else tuple(float(v) for v in frag),
        thresholds={
            "cos_min": cos_min,
            "inherit_min": inherit_min,
            "capture_min": capture_min,
            "span_max_ev": span_max_ev,
            "fragment_min": fragment_min,
        },
    )


def inherit_sensitivity(
    reference: ReferenceState | Any,
    target: Any,
    gates: Sequence[float] = (0.15, 0.25, 0.35),
    **kwargs: Any,
) -> dict[float, TrackedState]:
    """``track_state`` at several ``inherit_min`` gates, keyed by the gate.

    An assignment that changes across this range rests on the gate rather than
    on the spectrum; report the scan next to the result.
    """
    if "inherit_min" in kwargs:
        raise ValueError("inherit_sensitivity sets inherit_min; pass it in gates")
    ref = (
        reference
        if isinstance(reference, ReferenceState)
        else reference_state(reference)
    )
    return {
        float(g): track_state(ref, target, inherit_min=float(g), **kwargs)
        for g in gates
    }
