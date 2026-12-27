"""Names of the rs-mp2-rpa formulations, for scripts that read saved files.

ferric writes `lr-rings`, `mixed-rings` and `split`. Inputs and outputs saved by
earlier versions carry other names for the same three energies; the functions
here read both.
"""

import re

# Input value of an earlier version -> the current one.
EARLIER = {"delta-lr": "lr-rings", "coupled-rings": "mixed-rings"}

# The label of each correlation energy in an output: current, then earlier.
LABELS = {
    "split": ("E_corr (split)", "E_corr naive (A)"),
    "lr-rings": ("E_corr (lr-rings)", "E_corr Δ-form (B)"),
    "mixed-rings": ("E_corr (mixed-rings)", "E_corr coupled (T)"),
}


def current_name(formulation):
    """The current name of a formulation given by either name."""
    return EARLIER.get(formulation, formulation)


def corr_pattern(name):
    """A regular expression for the correlation energy `name`; group 1 is the number."""
    labels = "|".join(re.escape(label) for label in LABELS[name])
    return rf"(?:{labels})\s*=\s*(-?\d+\.\d+)"


def corr_energy(text, name):
    """The first correlation energy `name` in the output `text`, or None."""
    m = re.search(corr_pattern(name), text)
    return float(m.group(1)) if m else None


def input_formulation(toml_text):
    """The current name of the `formulation` an input file sets, or None."""
    m = re.search(r'^\s*formulation\s*=\s*"([a-z-]+)"', toml_text, re.MULTILINE)
    return current_name(m.group(1)) if m else None
