"""Small py3Dmol views for ferric results.

py3Dmol is imported only when a view is built, so importing this module needs
nothing beyond numpy. The functions that do not draw (`molecule_to_xyz`,
`read_cube`, `cube_surfaces`, `diverging_colors`) work without it.

Units follow the rest of ferric: cube files are in Bohr, `Molecule.coords()`
is in Angstrom, and the 3Dmol viewer works in Angstrom.
"""

from __future__ import annotations

import html
import math
import tempfile
from pathlib import Path

import numpy as np

from .units import BOHR_TO_ANGSTROM

__all__ = [
    "cube_surfaces",
    "diverging_colors",
    "molecule_to_xyz",
    "orbital_labels",
    "orbital_table",
    "plot_orbital_slices",
    "read_cube",
    "show_cube",
    "show_molecule",
    "show_orbitals",
    "show_surface_values",
    "view_orbitals",
]

_INSTALL_HINT = "py3Dmol is required for ferric.viz views: pip install py3Dmol"
# Default isosurface level for orbitals (Bohr^-3/2) and densities (e/Bohr^3).
DEFAULT_ISOVALUE = 0.05


def _py3dmol():
    try:
        import py3Dmol
    except ImportError as err:
        raise ImportError(_INSTALL_HINT) from err
    return py3Dmol


def molecule_to_xyz(mol) -> str:
    """XYZ text (Angstrom) for a `ferric.Molecule`, to 12 decimals."""
    symbols = mol.symbols()
    lines = [str(len(symbols)), "ferric"]
    for sym, (x, y, z) in zip(symbols, mol.coords(), strict=True):
        lines.append(f"{sym} {x:.12f} {y:.12f} {z:.12f}")
    return "\n".join(lines) + "\n"


def read_cube(path) -> dict:
    """Parse a Gaussian cube file (positive voxel counts, Bohr axes).

    Returns `numbers` (natoms,), `coords` (natoms, 3) in Bohr, `origin` (3,),
    `axes` (3, 3) (one voxel step per row) and `values` (nx, ny, nz) with x
    the slowest-varying index, as the format stores it.
    """
    lines = Path(path).read_text().splitlines()
    natoms, *origin = lines[2].split()[:4]
    natoms = int(natoms)
    if natoms < 0:
        raise ValueError(
            "cube files with orbital records (negative atom count) are not supported"
        )
    shape, axes = [], []
    for row in lines[3:6]:
        n, *step = row.split()[:4]
        if int(n) <= 0:
            raise ValueError("cube files with Angstrom voxel counts are not supported")
        shape.append(int(n))
        axes.append([float(s) for s in step])
    atoms = np.array([line.split()[:5] for line in lines[6 : 6 + natoms]], dtype=float)
    values = np.array(" ".join(lines[6 + natoms :]).split(), dtype=float)
    if values.size != math.prod(shape):
        raise ValueError(f"cube has {values.size} values for a {shape} grid")
    return {
        "numbers": atoms[:, 0].astype(int),
        "coords": atoms[:, 2:5],
        "origin": np.array(origin, dtype=float),
        "axes": np.array(axes),
        "values": values.reshape(shape),
    }


def cube_surfaces(
    values, isovalue: float = DEFAULT_ISOVALUE, signed: bool | None = None
):
    """The isosurfaces `show_cube` draws, as a list of isovalues (positive lobe first).

    `signed=None` draws both lobes when the data has values below
    `-isovalue` (an orbital) and only the positive surface otherwise (a
    density).
    """
    if isovalue <= 0:
        raise ValueError("isovalue must be positive")
    values = np.asarray(values)
    if signed is None:
        signed = bool(values.min() < -isovalue)
    return [isovalue, -isovalue] if signed else [isovalue]


def diverging_colors(values, vlim: float | None = None) -> list[str]:
    """Blue-white-red hex colours for `values`, symmetric about zero.

    Negative values are red and positive values blue (the electrostatic
    potential convention: red marks electron-rich regions). `vlim` is the
    magnitude mapped to full colour; it defaults to `max(abs(values))`.
    """
    values = np.asarray(values, dtype=float)
    if vlim is None:
        vlim = float(np.max(np.abs(values))) if values.size else 1.0
    if vlim <= 0:
        raise ValueError("vlim must be positive")
    t = np.clip(values / vlim, -1.0, 1.0)
    fade = np.rint(255.0 * (1.0 - np.abs(t))).astype(int)
    colours = []
    for ti, f in zip(t, fade, strict=True):
        r, g, b = (255, f, f) if ti < 0 else (f, f, 255)
        colours.append(f"#{r:02x}{g:02x}{b:02x}")
    return colours


def _new_view(width, height, view):
    if view is not None:
        return view
    return _py3dmol().view(width=width, height=height)


def show_molecule(mol, *, style="stick", width=480, height=360, view=None):
    """Draw a `ferric.Molecule`. `style` is "stick", "sphere" or "line".

    Pass `view` to draw into an existing py3Dmol view. Returns the view; in a
    notebook, end a cell with it (or call `.show()`) to display it.
    """
    if style not in ("stick", "sphere", "line"):
        raise ValueError(f"unknown style {style!r}; use 'stick', 'sphere' or 'line'")
    v = _new_view(width, height, view)
    v.addModel(molecule_to_xyz(mol), "xyz")
    v.setStyle({style: {}})
    v.zoomTo()
    return v


def show_cube(
    path,
    *,
    mol=None,
    isovalue: float = DEFAULT_ISOVALUE,
    signed: bool | None = None,
    colors=("#3b6fd6", "#d64545"),
    opacity: float = 0.8,
    width=480,
    height=360,
    view=None,
):
    """Draw a cube file (`ferric.write_cube`) as isosurfaces over its atoms.

    See `cube_surfaces` for `isovalue` and `signed`. `colors` is the (positive,
    negative) pair. Pass the `ferric.Molecule` as `mol` to draw the atoms from
    it; without it the atoms come from the cube text, which then sits in the
    page twice. Returns the py3Dmol view.
    """
    cube = read_cube(path)
    surfaces = cube_surfaces(cube["values"], isovalue, signed)
    text = Path(path).read_text()
    v = _new_view(width, height, view)
    if mol is None:
        v.addModel(text, "cube")
    else:
        v.addModel(molecule_to_xyz(mol), "xyz")
    v.setStyle({"stick": {"radius": 0.12}})
    for level, color in zip(surfaces, colors[: len(surfaces)], strict=True):
        v.addVolumetricData(
            text, "cube", {"isoval": level, "color": color, "opacity": opacity}
        )
    v.zoomTo()
    return v


def show_orbitals(
    paths,
    mol,
    *,
    columns: int = 3,
    isovalue: float = DEFAULT_ISOVALUE,
    colors=("#3b6fd6", "#d64545"),
    opacity: float = 0.8,
    cell=(300, 260),
    turn=None,
    zoom: float = 1.0,
):
    """A grid of rotatable views, one orbital cube file per cell.

    `paths` are the files of `ferric.write_orbital_cubes`, drawn row by row in
    `columns` columns; `cell` is the (width, height) of one view in pixels.
    Drag one view to rotate all of them. `turn=(degrees, axis)`, with axis
    "x", "y" or "z", turns the starting view, and `zoom` enlarges it. Returns
    the py3Dmol view.
    """
    paths = list(paths)
    if not paths:
        raise ValueError("no cube files to show")
    rows = math.ceil(len(paths) / columns)
    v = _py3dmol().view(
        width=cell[0] * columns,
        height=cell[1] * rows,
        viewergrid=(rows, columns),
        linked=True,
    )
    xyz = molecule_to_xyz(mol)
    for k, path in enumerate(paths):
        at = divmod(k, columns)
        surfaces = cube_surfaces(read_cube(path)["values"], isovalue)
        text = Path(path).read_text()
        v.addModel(xyz, "xyz", viewer=at)
        v.setStyle({"stick": {"radius": 0.12}}, viewer=at)
        for level, color in zip(surfaces, colors[: len(surfaces)], strict=True):
            v.addVolumetricData(
                text,
                "cube",
                {"isoval": level, "color": color, "opacity": opacity},
                viewer=at,
            )
        v.zoomTo(viewer=at)
        v.zoom(zoom, viewer=at)
        if turn is not None:
            v.rotate(*turn, viewer=at)
    return v


def plot_orbital_slices(
    paths,
    *,
    normal: str = "y",
    offset: float = 0.0,
    titles=None,
    columns: int = 4,
    levels=(0.02, 0.05, 0.1, 0.2),
    colors=("#3b6fd6", "#d64545"),
    panel=2.6,
):
    """Contour lines of orbital cube files in one plane, as a matplotlib figure.

    The plane is normal to the Cartesian axis `normal` at `offset` Bohr (the
    nearest grid plane is drawn). Solid lines are the positive lobe, dashed
    the negative one, at `levels` (Bohr^-3/2). Dots are the atoms, filled when
    they lie in the plane. Unlike the 3D views this needs no JavaScript, so it
    shows in any notebook viewer. Needs matplotlib; axis-aligned grids only.
    """
    import matplotlib.pyplot as plt

    axis = "xyz".index(normal)
    keep = [k for k in range(3) if k != axis]
    paths = list(paths)
    rows = math.ceil(len(paths) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(panel * columns, panel * rows), squeeze=False
    )
    for ax in axes.flat:
        ax.set_axis_off()
    for k, path in enumerate(paths):
        cube = read_cube(path)
        step = cube["axes"]
        if np.any(step != np.diag(np.diag(step))):
            raise ValueError("plot_orbital_slices needs an axis-aligned cube grid")
        grid = [
            cube["origin"][d] + step[d, d] * np.arange(cube["values"].shape[d])
            for d in range(3)
        ]
        index = int(np.argmin(np.abs(grid[axis] - offset)))
        plane = np.take(cube["values"], index, axis=axis)
        ax = axes.flat[k]
        ax.set_axis_on()
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        for sign, color, style in zip((1, -1), colors, ("solid", "dashed")):
            if (sign * plane).max() > min(levels):
                ax.contour(
                    grid[keep[0]],
                    grid[keep[1]],
                    (sign * plane).T,
                    levels=sorted(levels),
                    colors=color,
                    linestyles=style,
                    linewidths=1.0,
                )
        in_plane = np.abs(cube["coords"][:, axis] - grid[axis][index]) < 0.3
        for filled, face in ((in_plane, "black"), (~in_plane, "none")):
            xy = cube["coords"][filled][:, keep]
            ax.scatter(xy[:, 0], xy[:, 1], s=18, c=face, edgecolors="black", zorder=3)
        ax.set_xlim(grid[keep[0]][0], grid[keep[0]][-1])
        ax.set_ylim(grid[keep[1]][0], grid[keep[1]][-1])
        if titles is not None:
            ax.set_title(titles[k], fontsize=9)
    fig.tight_layout()
    return fig


def orbital_labels(mol, basis_set, c_orbs, *, threshold: float = 0.1) -> list[str]:
    """Name each orbital by the atoms it sits on, from its Mulliken populations.

    For example "C1-H3" for a bond or "O1" for a core orbital or lone pair:
    the atoms (numbered from 1 in molecule order) holding more than
    `threshold` of the orbital, largest share first. An orbital spread over
    more than four atoms is "delocalized(n)".
    """
    from .ferric import AoIntegrals

    ints = AoIntegrals(mol, basis_set)
    c = np.asarray(c_orbs, dtype=float)
    pop = c * (np.asarray(ints.overlap()) @ c)
    atom = np.asarray(ints.ao_atoms())
    symbols = mol.symbols()
    q = np.array([pop[atom == a].sum(axis=0) for a in range(len(symbols))])
    labels = []
    for column in q.T:
        # rounding breaks ties between equivalent atoms by atom order
        order = np.argsort(-np.round(column, 6), kind="stable")
        atoms = [a for a in order if column[a] > threshold]
        if not atoms or len(atoms) > 4:
            labels.append(f"delocalized({len(atoms)})")
        else:
            labels.append("-".join(f"{symbols[a]}{a + 1}" for a in atoms))
    return labels


class _Table:
    """A small table that Jupyter renders as HTML and `print` as text."""

    def __init__(self, header, rows):
        self.header, self.rows = header, rows

    def _repr_html_(self) -> str:
        def line(cells, tag):
            return "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in cells)

        body = "".join(f"<tr>{line(r, 'td')}</tr>" for r in self.rows)
        return f"<table><tr>{line(self.header, 'th')}</tr>{body}</table>"

    def __repr__(self) -> str:
        table = [self.header, *self.rows]
        widths = [max(len(str(r[k])) for r in table) for k in range(len(self.header))]
        return "\n".join(
            "  ".join(str(c).rjust(w) for c, w in zip(r, widths)) for r in table
        )


def orbital_table(mol, basis_set, localized):
    """Atoms, spread and centroid of every orbital of a `ferric.localize` result."""
    labels = orbital_labels(mol, basis_set, localized.c_loc())
    rows = [
        (i, label, f"{spread:.2f}", *(f"{x:+.2f}" for x in center))
        for i, (label, spread, center) in enumerate(
            zip(labels, localized.spreads(), localized.centers())
        )
    ]
    header = ("orbital", "atoms", "spread / Bohr^2", "x", "y", "z")
    return _Table(header, rows)


def view_orbitals(
    mol,
    basis_set,
    c_orbs,
    *,
    indices=None,
    kind: str = "3d",
    spacing: float = 0.25,
    padding: float = 4.0,
    titles=None,
    **kwargs,
):
    """Draw orbitals straight from a coefficient matrix, without cube files.

    `kind="3d"` returns a `show_orbitals` py3Dmol grid; `kind="slices"` a
    `plot_orbital_slices` matplotlib figure, the only one that draws `titles`. The cubes go to a temporary
    directory that is removed before returning. Other keywords go to the
    drawing function.
    """
    from .ferric import write_orbital_cubes

    if kind not in ("3d", "slices"):
        raise ValueError(f"unknown kind {kind!r}; use '3d' or 'slices'")
    if kind == "3d" and titles is not None:
        raise ValueError("titles are drawn by kind='slices' only")
    c = np.ascontiguousarray(c_orbs, dtype=float)
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_orbital_cubes(
            str(Path(tmp) / "orbital"),
            mol,
            basis_set,
            c,
            indices=None if indices is None else list(indices),
            spacing=spacing,
            padding=padding,
        )
        if kind == "3d":
            return show_orbitals(paths, mol, **kwargs)
        return plot_orbital_slices(paths, titles=titles, **kwargs)


def show_surface_values(
    mol, points, values, *, vlim=None, radius=0.1, width=480, height=360, view=None
):
    """Draw the molecule and colour sample points by a scalar.

    `points` is (N, 3) in Bohr (for example the first return value of
    `ferric.esp_on_surface`) and `values` is N numbers coloured by
    `diverging_colors`. Returns the py3Dmol view.
    """
    points = np.asarray(points, dtype=float)
    values = np.asarray(values, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(values) != len(points):
        raise ValueError("points must be (N, 3) with N values")
    v = show_molecule(mol, width=width, height=height, view=view)
    for (x, y, z), color in zip(
        points * BOHR_TO_ANGSTROM, diverging_colors(values, vlim), strict=True
    ):
        v.addSphere(
            {"center": {"x": x, "y": y, "z": z}, "radius": radius, "color": color}
        )
    return v
