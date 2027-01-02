# ruff: noqa: F821
# Runs in the kernel of 10_hydrogen_bond.ipynb, after its last cell.
# Reference energies (kcal/mol) are from PySCF: density-fitted RHF
# (def2-universal-jkfit), frozen-core DF-MP2 with the matching -ri set, and
# density-fitted PBE on an unpruned (99, 590) grid, ghost atoms for counterpoise.

# S66 water dimer, three basis sets, with and without counterpoise
assert abs(corrected["cc-pvdz"]["HF"] - -3.8145) < 2e-3
assert abs(corrected["cc-pvdz"]["MP2"] - -4.0398) < 2e-3
assert abs(raw["cc-pvdz"]["HF"] - -5.7969) < 2e-3
assert abs(raw["cc-pvdz"]["MP2"] - -7.2735) < 2e-3
assert abs(corrected["aug-cc-pvdz"]["HF"] - -3.6359) < 2e-3
assert abs(corrected["aug-cc-pvdz"]["MP2"] - -4.3791) < 2e-3
assert abs(raw["aug-cc-pvdz"]["HF"] - -3.8759) < 2e-3
assert abs(raw["aug-cc-pvdz"]["MP2"] - -5.2083) < 2e-3
assert abs(water["PBE"][2] - -4.833) < 0.02  # grids differ

# a ghost molecule adds functions but no electrons or frozen core
_ghost = ferric.Molecule.from_arrays(elements, xyz, ghost=[False] * 3 + [True] * 3)
assert _ghost.nelec() == water_a.nelec()
assert _ghost.auto_frozen_core() == water_a.auto_frozen_core()

# what the prose says about section 2 and 3
assert abs(delta * units.HARTREE_TO_KCAL_MOL - raw["aug-cc-pvdz"]["MP2"]) < 2e-3
assert mixed < -20
assert raw["cc-pvdz"]["MP2"] < WATER_REF - 1
assert WATER_REF < corrected["aug-cc-pvtz"]["MP2"] < corrected["aug-cc-pvdz"]["MP2"]
assert abs(raw["aug-cc-pvdz"]["MP2"] - WATER_REF) < abs(
    corrected["aug-cc-pvdz"]["MP2"] - WATER_REF
)
assert all(corrected[b]["HF"] > WATER_REF for b in BASES)

# section 4: every method has a minimum near 2.92 A; order of depths
_w = {name: minimum(R_WATER, water[name]) for name in STYLE}
assert all(found is not None and abs(found[0] - 2.92) < 0.16 for found in _w.values())
assert _w["HF"][0] == max(found[0] for found in _w.values())
assert min(STYLE, key=lambda n: abs(water[n][2] - WATER_REF)) == "PBE"
assert water["PBE-D3"][2] < WATER_REF < water["MP2"][2] < water["HF"][2]

# section 5
_m = {name: minimum(R_METHANE, methane[name]) for name in STYLE}
assert _m["HF"] is None and np.all(methane["HF"] > 0)
assert -0.25 < _m["PBE"][1] < 0 and _m["PBE"][0] > r_cc + 0.15
assert methane["PBE-D3"][2] < METHANE_REF < methane["MP2"][2] < 0

# section 6: PBE-D3 is too strong by 0.2 to 0.3 (to one decimal) on both pairs
for _curves, _ref in ((water, WATER_REF), (methane, METHANE_REF)):
    assert -0.35 < _curves["PBE-D3"][2] - _ref < -0.15

# exercise 2: without ghosts every value is more negative
_plain = interaction(*MY_DIMER, N_A, counterpoise=False)
assert all(_plain[name] < my_result[name] for name in my_result)
