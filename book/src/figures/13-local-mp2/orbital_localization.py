#!/usr/bin/env python3
"""The C-C orbitals of ethylene (cc-pVDZ) under four localization schemes.

Writes orbital_localization.svg (contours in the xz plane, which holds the C-C
axis and the pi direction) next to this script and a copy under
site/src/using/figures/. With --views it also writes the 3D picture
orbital_localization_3d.png to both places; that needs py3Dmol, pillow, a
Chrome on PATH and network access for 3Dmol.js. Needs an importable ferric.

    python book/src/figures/13-local-mp2/orbital_localization.py [--views]
"""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import ferric  # noqa: E402
from ferric import viz  # noqa: E402

HERE = Path(__file__).resolve().parent
SITE = HERE.parents[3] / "site" / "src" / "using" / "figures"
plt.rcParams["svg.hashsalt"] = "ferric-book-localization"
plt.rcParams["svg.fonttype"] = "none"

XYZ = """6
ethylene
C  0.000000  0.000000  0.665000
C  0.000000  0.000000 -0.665000
H  0.000000  0.923000  1.237000
H  0.000000 -0.923000  1.237000
H  0.000000  0.923000 -1.237000
H  0.000000 -0.923000 -1.237000
"""
METHODS = {
    "boys": "Foster-Boys",
    "pipek-mezey": "Pipek-Mezey",
    "ibo": "IBO",
    "edmiston-ruedenberg": "Edmiston-Ruedenberg",
}


def cubes(mol, bs, tmp):
    """The two C-C orbitals of every method: all first ones, then all second."""
    occ = ferric.run_rhf(mol, bs).mo_coefficients()[:, :8]
    aux = ferric.BasisSet.bundled("def2-universal-jkfit")
    per_method = []
    for method in METHODS:
        kw = {"aux_basis": aux} if method == "edmiston-ruedenberg" else {}
        res = ferric.localize(
            mol, bs, occ, method=method, blocks=[(0, 2), (2, 8)], **kw
        )
        labels = viz.orbital_labels(mol, bs, res.c_loc())
        bonds = [
            i for i in range(2, 8) if set(labels[i].split("-")) == {"C1", "C2"}
        ]
        assert len(bonds) == 2, (method, labels)
        per_method.append(
            ferric.write_orbital_cubes(
                str(tmp / method), mol, bs, res.c_loc(), indices=bonds, spacing=0.2
            )
        )
    return [paths[k] for k in (0, 1) for paths in per_method]


def views(mol, paths, tmp):
    """Screenshot the py3Dmol grid with a headless Chrome."""
    from PIL import Image, ImageChops

    grid = viz.show_orbitals(
        paths, mol, columns=4, cell=(300, 180), turn=(35, "y"), zoom=1.8
    )
    page, shot = tmp / "views.html", tmp / "views.png"
    page.write_text(f'<body style="margin:0">{grid._make_html()}</body>')
    subprocess.run(
        [
            "google-chrome",
            "--headless=new",
            "--enable-unsafe-swiftshader",
            "--use-angle=swiftshader",
            f"--user-data-dir={tmp / 'chrome'}",
            "--window-size=1200,360",
            "--virtual-time-budget=60000",
            "--hide-scrollbars",
            f"--screenshot={shot}",
            page.as_uri(),
        ],
        check=True,
        timeout=180,
        capture_output=True,
    )
    image = Image.open(shot).convert("RGB")
    blank = Image.new("RGB", image.size, "white")
    box = ImageChops.difference(image, blank).getbbox()
    assert box, "the views did not render"
    image.crop(box).save(HERE / "orbital_localization_3d.png", optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--views", action="store_true")
    args = parser.parse_args()
    mol = ferric.Molecule.from_xyz_string(XYZ)
    bs = ferric.BasisSet.bundled("cc-pvdz")
    SITE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        paths = cubes(mol, bs, tmp)
        titles = [f"{n}: C-C {k}" for k in (1, 2) for n in METHODS.values()]
        fig = viz.plot_orbital_slices(
            paths, normal="y", titles=titles, columns=4, panel=2.4
        )
        out = HERE / "orbital_localization.svg"
        fig.savefig(out, metadata={"Date": None}, bbox_inches="tight")
        shutil.copy(out, SITE / out.name)
        if args.views:
            views(mol, paths, tmp)
            shutil.copy(HERE / "orbital_localization_3d.png", SITE)


if __name__ == "__main__":
    main()
