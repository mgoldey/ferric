# ruff: noqa: F821
# Run in the notebook's kernel after its last cell.
# PySCF 2.13.1; see scripts/validation/gen_notebook_intro.py.

assert first.converged and abs(first.energy - PYSCF_STO3G) < 1e-6
for name, e in zip(PYSCF_RHF, e_hf, strict=True):
    assert abs(e - PYSCF_RHF[name]) < 1e-6, name
assert abs(mp2.total_energy - PYSCF_MP2) < 1e-6
assert e_corr < 0
# RKS PBE0/cc-pVDZ, PySCF grid level 5.
assert pbe0.converged and abs(pbe0.energy - (-76.3388600785)) < 1e-5

for label, (r, angle) in optimized.items():
    if label in PYSCF_SHAPE:
        r_ref, angle_ref = PYSCF_SHAPE[label]
    else:
        r_ref, angle_ref = {
            # PySCF energies minimized, as for the other levels.
            "PBE0/cc-pVDZ": (0.96465, 102.700),
            # ferric's result; the PySCF gradient there is 1.7e-4 Ha/Bohr at most.
            "PBE0/cc-pVTZ": (0.95835, 104.347),
        }[label]
    assert abs(r - r_ref) < 1e-3 and abs(angle - angle_ref) < 0.2, label

# The statements the prose makes about the plot.
error = {
    k: (abs(v[0] - ACCEPTED[0]), abs(v[1] - ACCEPTED[1])) for k, v in optimized.items()
}
assert all(optimized[k][0] < ACCEPTED[0] for k in optimized if k.startswith("HF"))
assert error["HF/cc-pVDZ"][1] < error["MP2/cc-pVDZ"][1]
assert error["HF/cc-pVTZ"][1] > error["HF/cc-pVDZ"][1]
assert error["MP2/cc-pVTZ"][1] < error["MP2/cc-pVDZ"][1]
assert error["PBE0/cc-pVTZ"][0] < 2e-3 and error["PBE0/cc-pVTZ"][1] < 0.5
assert pbe0.energy < mp2.total_energy

assert abs(unfinished.energy - e_hf[1]) > 1e-5
assert good.certificate["grade"] != "ungraded"
assert unfinished.certificate["grade"] == "ungraded"
assert first.certificate["grade"] == good.certificate["grade"]
assert result.converged and mine.nuclear_repulsion() > 0

# The exercise checks accept their solutions.
check_exercise_1(
    ferric.run_rhf(water, ferric.BasisSet.bundled("def2-tzvp"), **TIGHT).energy
)
_linear = ferric.Molecule.from_xyz_string(
    f"3\nlinear\nO 0 0 0\nH 0 {R_OH} 0\nH 0 {-R_OH} 0\n"
)
check_exercise_2(
    (ferric.run_rhf(_linear, dz).energy - e_hf[1]) * units.HARTREE_TO_KCAL_MOL
)
check_exercise_3(ferric.run_rhf(ferric.Molecule.from_xyz_string(AMMONIA_XYZ), dz))
