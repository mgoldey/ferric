# ruff: noqa: F821
# Runs in the notebook's kernel after its last cell. Tolerances and values:
# this notebook's geometries (RDKit embedding). For water and ammonia in
# aug-cc-pVDZ the PBE0 energies and forces, both polarizabilities, the dipole
# and the Mulliken charges were checked against PySCF 2.15 when written.
assert set(COLUMNS) == set(mol_keys) | set(atom_keys)

# Orientation: scalars hold still, vector components and <r^2> do not.
for key in (
    "energy",
    "force",
    "dipole",
    "q_hirshfeld",
    "q_lowdin",
    "esp",
    "alpha_hf",
    "c6",
):
    assert change[key]["turned"] < 0.2 * COLUMNS[key][3], (key, change[key])
for key in ("force_x", "dipole_z", "r2"):
    assert change[key]["turned"] > COLUMNS[key][3], (key, change[key])
assert 0.005 < change["q_chelpg"]["turned"] < COLUMNS["q_chelpg"][3]

# Basis: what the verdict table says.
for key in (
    "energy",
    "force",
    "dipole",
    "q_mulliken",
    "q_lowdin",
    "esp",
    "alpha_rpa",
    "alpha_hf",
    "c6",
):
    assert change[key]["bigger"] > COLUMNS[key][3], (key, change[key])
assert change["q_hirshfeld"]["bigger"] < COLUMNS["q_hirshfeld"][3]
for key in ("dipole", "alpha_rpa", "alpha_hf", "alpha_atom", "c6", "q_hirshfeld"):
    assert steps[key][1] < COLUMNS[key][3], (key, steps[key])
for key in ("energy", "force", "q_mulliken", "q_lowdin"):
    assert steps[key][1] > COLUMNS[key][3], (key, steps[key])

# Against experiment.
assert np.all((ratio["alpha_rpa"] > 0.45) & (ratio["alpha_rpa"] < 0.62)), ratio
assert np.all((ratio["alpha_hf"] > 0.80) & (ratio["alpha_hf"] < 1.0)), ratio
w = runs["water"]
assert abs(w["base"]["molecule"]["alpha_rpa"] - 3.16) < 0.03
assert abs(w["bigger"]["molecule"]["alpha_rpa"] - 5.20) < 0.03
assert abs(w["bigger"]["molecule"]["alpha_hf"] - 8.28) < 0.03
assert abs(larger["molecule"]["alpha_rpa"] - w["bigger"]["molecule"]["alpha_rpa"]) < 0.2

# Provenance survives the round trip.
assert back["records"][0]["certificate"]["build"] == certificate["build"]
assert back["records"][0]["molecule"] == runs["water"]["bigger"]["molecule"]
assert back["records"][0]["label_info"]["qc_basis"] == "aug-cc-pvdz"

# The measured dipoles and DOSD C6 values, and the errors the verdicts quote.
for name, error in [("water", 0.09), ("ammonia", 0.12), ("formaldehyde", 0.27)]:
    assert abs(dipole_error[name] - error) < 0.01, (name, dipole_error)
for name in C6_DOSD:
    assert abs(c6_error[name] + 0.22) < 0.01, (name, c6_error)
    base = runs[name]["base"]["molecule"]["c6"]
    assert abs(base / C6_DOSD[name] - 1) < abs(c6_error[name])
