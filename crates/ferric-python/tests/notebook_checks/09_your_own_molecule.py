# ruff: noqa: F821
# Regression checks for examples/notebooks/09_your_own_molecule.ipynb, run in the
# notebook's kernel after its last cell.
#
# PySCF reference values: RKS PBE0/def2-SVP (def2-TZVP for the second barrier),
# grid level 5, at the geometries ferric's optimizer returns in this notebook.
import ferric
import numpy as np

PYSCF_H2CO_SVP_RI = -114.2838801660  # RI-J/K, as run_optimize uses
PYSCF_FLAT_SVP, PYSCF_PYR_SVP = -56.4314500614, -56.4407511445  # exact J/K
PYSCF_FLAT_TZVP, PYSCF_PYR_TZVP = -56.5055005467, -56.5128606527
PYSCF_H2CO_IR = [
    1.7,
    13.2,
    6.1,
    114.5,
    57.8,
    148.2,
]  # km/mol, finite-difference dipoles
PYSCF_H2CO_FREQ = [1200.5, 1269.7, 1533.1, 1896.6, 2901.0, 2967.2]
PYSCF_FLAT_FREQ = [-830.9, 1520.7, 1520.7, 3649.4, 3874.9, 3875.0]

# Headline energies (Ha).
assert abs(opt.energy - PYSCF_H2CO_SVP_RI) < 2e-5
for name, (e_flat_ref, e_pyr_ref) in {
    "def2-svp": (PYSCF_FLAT_SVP, PYSCF_PYR_SVP),
    "def2-tzvp": (PYSCF_FLAT_TZVP, PYSCF_PYR_TZVP),
}.items():
    assert abs(barrier[name] - (e_flat_ref - e_pyr_ref) * 219474.63) < 10
assert 1900 < barrier["def2-svp"] < 2200
assert barrier["def2-svp"] - barrier["def2-tzvp"] > 300

# Charge and multiplicity: the impossible state is refused, the others run higher.
assert wrong_state[(0, 2)] is None
assert wrong_state[(0, 1)] < wrong_state[(0, 3)] < wrong_state[(1, 2)]

# Formaldehyde: a minimum, and each named mode moves what its name says.
nu = np.array(freq.frequencies)
assert np.allclose(nu, PYSCF_H2CO_FREQ, atol=8)
x, axes = plane_axes(formaldehyde)  # atoms C, O, H, H
modes = [np.array(m).reshape(-1, 3) for m in freq.normal_modes]


def stretch(mode, i, j):
    return (mode[j] - mode[i]) @ (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])


out_of_plane = [np.sum((m @ axes[2]) ** 2) / np.sum(m**2) for m in modes]
assert out_of_plane[0] > 0.9 and max(out_of_plane[1:]) < 0.1  # wag
size = [np.linalg.norm(m) for m in modes]
co = [abs(stretch(m, 0, 1)) / n for m, n in zip(modes, size)]
assert int(np.argmax(co)) == 3  # C=O stretch
for k, sign in [(4, 1), (5, -1)]:  # C-H stretches, in and out of phase
    a, b = stretch(modes[k], 0, 2), stretch(modes[k], 0, 3)
    assert a * b * sign > 0 and (abs(a) + abs(b)) / size[k] > 0.8
for k, sign in [(1, -1), (2, 1)]:  # rock: H-C-O angles opposite; scissor: H-H
    assert np.sign(stretch(modes[k], 1, 2) * stretch(modes[k], 1, 3)) == sign
assert np.all(nu > np.array(EXP_POS))  # what the text says about harmonic values

# Intensities (km/mol): the pattern the text describes.
ir = np.array(intensity)
assert np.allclose(ir, PYSCF_H2CO_IR, rtol=0.05, atol=0.3)
assert min(ir[3:]) > 3 * max(ir[:3])
assert ir[0] < EXP_INT[0] / 3

# Ammonia: one imaginary mode when flat, none after the push, a double well.
assert np.allclose(flat_freq.frequencies, PYSCF_FLAT_FREQ, atol=5)
assert sum(f < 0 for f in flat_freq.frequencies) == 1
assert min(nh3_freq.frequencies) > 0
assert int(np.argmax(nh3_int)) == 0 and 1000 < nh3_freq.frequencies[0] < 1120
assert np.allclose(scan, scan[::-1], atol=1e-6)
assert min(scan) < scan[len(scan) // 2] < max(scan)

# Exercise 2: the other push gives the mirror-image pyramid.
mirror = ferric.run_optimize(displaced(flat, down_mode, -0.3), BASIS, xc=XC)
assert mirror.converged and abs(mirror.energy - pyr_opt.energy) < 1e-5

# Section 7 default: methanol is a minimum with 3N - 6 = 12 modes.
assert len(mine_freq.frequencies) == 12 and min(mine_freq.frequencies) > 0
assert len(mine_int) == 12

# The scan's wells are far shallower than the relaxed barrier, and the N-H
# bonds stretch along it, as the text says.
assert 900 < -scan_cm.min() < 1000 and drop > 2 * -scan_cm.min()
assert abs(distance(np.array(flat.coords()), 0, 1) - 1.003) < 0.002
_well = displaced(flat, down_mode, amplitudes[int(np.argmin(scan_cm))])
assert abs(distance(np.array(_well.coords()), 0, 1) - 1.040) < 0.002

# The methanol plot is titled with the formula, not the SMILES "CO".
assert formula == "CH4O" and ax.get_title().startswith("CH4O ")
