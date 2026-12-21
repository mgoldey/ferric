# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "ferric",
#     "marimo",
#     "numpy",
# ]
# ///
"""Reactive water bending scan with ferric in a marimo notebook.

Pick a basis and an O-H bond length; marimo re-runs the scan cell and the
table updates. Each angle gets an RI-MP2 calculation (whose result carries its
own RHF reference energy, so RHF costs no extra SCF) and a PBE0 single point.

Interactive:   uv run marimo edit examples/integrations/pes_scan_marimo.py
As a script:   python examples/integrations/pes_scan_marimo.py
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import time

    import ferric
    import marimo as mo
    import numpy as np
    from ferric.units import HARTREE_TO_KCAL_MOL

    # Orbital basis -> matching RI fitting basis for the MP2 step.
    BASES = {
        "def2-svp": "def2-svp-rifit",
        "def2-tzvp": "def2-tzvp-rifit",
        "cc-pvdz": "cc-pvdz-ri",
    }
    return BASES, HARTREE_TO_KCAL_MOL, ferric, mo, np, time


@app.cell
def _(BASES, mo):
    basis_dropdown = mo.ui.dropdown(
        options=list(BASES), value="def2-svp", label="Basis set"
    )
    bond_slider = mo.ui.slider(
        start=0.85, stop=1.15, step=0.01, value=0.96, label="O-H bond length (Angstrom)"
    )
    mo.hstack([basis_dropdown, bond_slider])
    return basis_dropdown, bond_slider


@app.cell
def _(BASES, HARTREE_TO_KCAL_MOL, basis_dropdown, bond_slider, ferric, mo, np, time):
    obs = ferric.BasisSet.bundled(basis_dropdown.value)
    aux = ferric.BasisSet.bundled(BASES[basis_dropdown.value])
    r_oh = float(bond_slider.value)
    angles = np.linspace(80.0, 140.0, 13)

    t0 = time.perf_counter()
    raw = []
    for theta_deg in angles:
        theta = np.deg2rad(theta_deg)
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [r_oh, 0.0, 0.0],
                [r_oh * np.cos(theta), r_oh * np.sin(theta), 0.0],
            ]
        )
        mol = ferric.Molecule.from_arrays(
            ["O", "H", "H"], coords, charge=0, multiplicity=1
        )
        mp2 = ferric.run_rimp2(mol, obs, aux)
        dft = ferric.run_dft(mol, obs, functional="pbe0")
        raw.append((float(theta_deg), mp2.rhf_energy, mp2.total_energy, dft.energy))
    elapsed = time.perf_counter() - t0

    # Relative energies (kcal/mol) against each method's own minimum on the scan.
    kcal = HARTREE_TO_KCAL_MOL
    mins = [min(r[i] for r in raw) for i in (1, 2, 3)]
    rows = [
        {
            "angle_deg": round(a, 1),
            "RHF_Ha": round(e_hf, 8),
            "RI_MP2_Ha": round(e_mp2, 8),
            "PBE0_Ha": round(e_dft, 8),
            "dRHF_kcal": round((e_hf - mins[0]) * kcal, 2),
            "dMP2_kcal": round((e_mp2 - mins[1]) * kcal, 2),
            "dPBE0_kcal": round((e_dft - mins[2]) * kcal, 2),
        }
        for a, e_hf, e_mp2, e_dft in raw
    ]
    best = {
        k: rows[int(np.argmin([r[k] for r in rows]))]["angle_deg"]
        for k in ("RHF_Ha", "RI_MP2_Ha", "PBE0_Ha")
    }

    mo.vstack(
        [
            mo.md(
                f"### H2O bending scan ({basis_dropdown.value}, "
                f"r_OH = {r_oh:.2f} A)\n\n"
                f"Lowest point on the grid: RHF {best['RHF_Ha']} deg, "
                f"RI-MP2 {best['RI_MP2_Ha']} deg, PBE0 {best['PBE0_Ha']} deg. "
                f"{len(rows)} geometries in {elapsed:.1f} s."
            ),
            mo.ui.table(rows, selection=None),
        ]
    )
    return (rows,)


if __name__ == "__main__":
    app.run()
