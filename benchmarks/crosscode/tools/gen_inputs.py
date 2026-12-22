"""Write per-code inputs for the cross-code water-chain timing series.

Geometry: the launch pack's water chain (the same one the parity/scaling
thread uses): one water at the origin, copies shifted 2.85 Angstrom along x.
"""

from __future__ import annotations

import sys
from pathlib import Path

OUT = Path(sys.argv[1])
NS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 4, 8, 16]

BASE = [
    ("O", 0.000000, 0.000000, 0.000000),
    ("H", 0.957200, 0.000000, 0.000000),
    ("H", -0.239987, 0.926627, 0.000000),
]


def chain(n):
    return [(s, x + 2.85 * i, y, z) for i in range(n) for (s, x, y, z) in BASE]


def xyz_lines(atoms):
    return "\n".join(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, x, y, z in atoms)


# Matched settings (see README.md in OUT)
GRID_R, GRID_A = 75, 302
CASES = {
    # name: (description, codes)
    "pbe0-exact": (
        "PBE0/def2-SVP, exact four-centre J and K",
        ["ferric", "pyscf", "psi4", "nwchem", "orca", "qchem", "gaussian"],
    ),
    "pbe0-df": (
        "PBE0/def2-SVP, J and K density-fitted with def2-universal-JKFIT",
        ["ferric", "pyscf", "psi4", "orca", "qchem"],
    ),
    "rimp2": (
        "RI-MP2/def2-SVP (all electrons) on a DF-HF reference (def2-universal-JKFIT), MP2 fit def2-SVP-RI",
        ["ferric", "pyscf", "psi4", "orca", "qchem"],
    ),
}


def ferric(case, n, atoms, d):
    (d / f"w{n}.xyz").write_text(
        f"{len(atoms)}\nwater chain n={n}\n{xyz_lines(atoms)}\n"
    )
    common_scf = "max_iter = 200\nenergy_conv = 1e-8\ndensity_conv = 1e-7\n"
    if case in ("pbe0-exact", "pbe0-exact-link"):
        # pbe0-exact-link: the NWChem comparison's ferric settings (one-pass
        # LinK J/K, #812 and #816; no density-fitted pre-stage).
        link = (
            'k_builder = "link"\ndf_guess = false\n'
            if case == "pbe0-exact-link"
            else ""
        )
        body = f"""[method]
kind = "ksdft"

[dft]
functional = "PBE0"
grid_radial = {GRID_R}
grid_angular = {GRID_A}
grid_prune = "none"

[scf]
{common_scf}df_j_aux = ""
df_k_aux = ""
{link}"""
    elif case == "pbe0-df":
        body = f"""[method]
kind = "ksdft"

[dft]
functional = "PBE0"
grid_radial = {GRID_R}
grid_angular = {GRID_A}
grid_prune = "none"

[scf]
{common_scf}df_j_aux = "def2-universal-jkfit"
df_k_aux = "def2-universal-jkfit"
"""
    else:
        body = f"""[method]
kind = "rimp2"

[mp2]
auxbasis = "def2-svp-rifit"

[scf]
{common_scf}df_j_aux = "def2-universal-jkfit"
df_k_aux = "def2-universal-jkfit"
"""
    (d / f"w{n}.toml").write_text(
        f'[molecule]\nxyz = "w{n}.xyz"\n\n[basis]\nname = "def2-svp"\n\n{body}'
    )


def pyscf(case, n, atoms, d):
    atom = "\n".join(f"    {s} {x:.8f} {y:.8f} {z:.8f}" for s, x, y, z in atoms)
    if case == "pbe0-exact":
        calc = f"""mf = dft.RKS(mol)
mf.xc = "pbe0"
mf.grids.atom_grid = ({GRID_R}, {GRID_A})
mf.grids.prune = None
mf.conv_tol = 1e-8
mf.conv_tol_grad = 3e-5
e = mf.kernel()"""
    elif case == "pbe0-df":
        calc = f"""mf = dft.RKS(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.xc = "pbe0"
mf.grids.atom_grid = ({GRID_R}, {GRID_A})
mf.grids.prune = None
mf.conv_tol = 1e-8
mf.conv_tol_grad = 3e-5
e = mf.kernel()"""
    else:
        calc = """mf = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
mf.conv_tol = 1e-8
mf.conv_tol_grad = 3e-5
mf.kernel()
pt = dfmp2.DFMP2(mf)
pt.with_df = df.DF(mol, auxbasis="def2-svp-ri")
pt.kernel()
e = mf.e_tot + pt.e_corr"""
    imports = (
        "from pyscf import df, gto, scf\nfrom pyscf.mp import dfmp2"
        if case == "rimp2"
        else "from pyscf import dft, gto"
    )
    (d / f"w{n}.py").write_text(f'''import time

{imports}

t0 = time.perf_counter()
mol = gto.M(
    atom="""
{atom}
""",
    basis="def2-svp",
    unit="Angstrom",
    verbose=0,
    max_memory=12000,
)
{calc}
print(f"FINAL_ENERGY {{e:.10f}}")
print(f"INTERNAL_SECONDS {{time.perf_counter() - t0:.3f}}")
''')


def psi4(case, n, atoms, d):
    if case == "pbe0-exact":
        # PK is Psi4's fastest exact route while the integrals fit in memory
        # (n <= 8). Past that it goes out of core: 22 GB on disk at n = 16
        # (513 s in the 2026-12-19 table) and about 350 GB at n = 32, so the
        # larger inputs use the integral-direct route.
        jk = "pk" if n <= 8 else "direct"
        opts = f"scf_type {jk}\n  dft_radial_points {GRID_R}\n  dft_spherical_points {GRID_A}"
        call = "energy('pbe0')"
    elif case == "pbe0-df":
        opts = f"scf_type df\n  df_basis_scf def2-svp-jkfit\n  dft_radial_points {GRID_R}\n  dft_spherical_points {GRID_A}"
        call = "energy('pbe0')"
    else:
        opts = "scf_type df\n  df_basis_scf def2-svp-jkfit\n  mp2_type df\n  df_basis_mp2 def2-svp-ri\n  freeze_core false"
        call = "energy('mp2')"
    # 12 GB was killed for lack of memory on a 15 GB machine (exact J/K, n = 16).
    mem = "6 gb" if (case == "pbe0-exact" and n >= 16) else "12 gb"
    (
        d / f"w{n}.in"
    ).write_text(f"""# Psi4's def2-svp-jkfit is the def2-universal-JKFIT set (checked against ferric's copy).
memory {mem}
molecule {{
0 1
{xyz_lines(atoms)}
symmetry c1
no_reorient
no_com
}}
set {{
  basis def2-svp
  {opts}
  e_convergence 1e-8
  d_convergence 1e-7
}}
e = {call}
print_out("FINAL_ENERGY %.10f\\n" % e)
""")


def nwchem(case, n, atoms, d):
    if case != "pbe0-exact":
        return
    (d / f"w{n}.nw").write_text(f"""start w{n}
memory total 12000 mb
geometry units angstrom noautoz nocenter noautosym
{xyz_lines(atoms)}
end
basis spherical
  * library def2-svp
end
dft
  xc pbe0
  grid lebedev {GRID_R} 11
  convergence energy 1e-8 density 1e-7
  direct
  noprint "final vectors analysis"
end
task dft energy
""")


def orca(case, n, atoms, d):
    if case == "pbe0-exact":
        kw = "! PBE0 def2-SVP NoRI TightSCF DefGrid2"
    elif case == "pbe0-df":
        kw = "! PBE0 def2-SVP RI-JK def2/JK TightSCF DefGrid2"
    else:
        kw = "! RI-MP2 def2-SVP def2-SVP/C RIJK def2/JK TightSCF NoFrozenCore"
    (
        d / f"w{n}.inp"
    ).write_text(f"""# Not run: ORCA needs registration. Ready to run with `orca w{n}.inp`.
{kw}
%pal nprocs 4 end
%maxcore 3000
* xyz 0 1
{xyz_lines(atoms)}
*
""")


def qchem(case, n, atoms, d):
    rem = {
        "pbe0-exact": "METHOD PBE0\nBASIS def2-SVP\nXC_GRID 000075000302",
        "pbe0-df": "METHOD PBE0\nBASIS def2-SVP\nAUX_BASIS_J RIJ-def2-SVP\nRI_J TRUE\nRI_K TRUE\nAUX_BASIS_K RIK-def2-SVP\nXC_GRID 000075000302",
        "rimp2": "METHOD RIMP2\nBASIS def2-SVP\nAUX_BASIS RIMP2-def2-SVP\nN_FROZEN_CORE 0",
    }[case]
    (
        d / f"w{n}.qcin"
    ).write_text(f"""! Not run: Q-Chem needs a license. Ready to run with `qchem -nt 4 w{n}.qcin`.
$molecule
0 1
{xyz_lines(atoms)}
$end

$rem
{rem}
SCF_CONVERGENCE 7
SYM_IGNORE TRUE
$end
""")


def gaussian(case, n, atoms, d):
    if case != "pbe0-exact":
        return
    (d / f"w{n}.gjf").write_text(f"""%nprocshared=4
%mem=12GB
# PBE1PBE/Def2SVP Int(Grid=75302) SCF(Conver=7) NoSymm

water chain n={n} (not run: Gaussian needs a license)

0 1
{xyz_lines(atoms)}

""")


# Energy parity on three molecules (tools/compare.py): every setting that moves
# an energy is pinned to the same value in all four codes. Exact four-centre
# J and K for RHF, PBE0 and the RI-MP2 reference; a flat 75 x 302 grid; all
# electrons correlated; the def2-SVP RI fit set.
PARITY_SYSTEMS = {
    "h2o": [
        ("O", 0.0, 0.0, 0.117790),
        ("H", 0.0, 0.755453, -0.471161),
        ("H", 0.0, -0.755453, -0.471161),
    ],
    "h2o-dimer": [
        ("O", -1.551007, -0.114520, 0.0),
        ("H", -1.934259, 0.762503, 0.0),
        ("H", -0.599677, 0.040712, 0.0),
        ("O", 1.350625, 0.111469, 0.0),
        ("H", 1.680398, -0.373741, -0.758561),
        ("H", 1.680398, -0.373741, 0.758561),
    ],
    "benzene": [
        ("C", 0.000000, 1.396792, 0.0),
        ("C", 1.209657, 0.698396, 0.0),
        ("C", 1.209657, -0.698396, 0.0),
        ("C", 0.000000, -1.396792, 0.0),
        ("C", -1.209657, -0.698396, 0.0),
        ("C", -1.209657, 0.698396, 0.0),
        ("H", 0.000000, 2.484212, 0.0),
        ("H", 2.151390, 1.242106, 0.0),
        ("H", 2.151390, -1.242106, 0.0),
        ("H", 0.000000, -2.484212, 0.0),
        ("H", -2.151390, -1.242106, 0.0),
        ("H", -2.151390, 1.242106, 0.0),
    ],
}


def parity_ferric(method, name, atoms, d):
    (d / f"{name}.xyz").write_text(f"{len(atoms)}\n{name}\n{xyz_lines(atoms)}\n")
    scf = "[scf]\nmax_iter = 200\nenergy_conv = 1e-10\ndensity_conv = 1e-8\ndf_guess = false\n"
    exact = 'df_j_aux = ""\ndf_k_aux = ""\n'
    body = {
        "rhf": f'[method]\nkind = "rhf"\n\n{scf}{exact}',
        "pbe0": (
            '[method]\nkind = "ksdft"\n\n[dft]\nfunctional = "PBE0"\n'
            f'grid_radial = {GRID_R}\ngrid_angular = {GRID_A}\ngrid_prune = "none"\ngrid_partition = "becke"\n\n'
            f"{scf}{exact}"
        ),
        "rimp2": (
            '[method]\nkind = "rimp2"\n\n[mp2]\nauxbasis = "def2-svp-rifit"\n\n'
            f'{scf}jk = "exact"\n'
        ),
    }[method]
    (d / f"{name}.toml").write_text(
        f'[molecule]\nxyz = "{name}.xyz"\n\n[basis]\nname = "def2-svp"\n\n{body}'
    )


def parity_pyscf(method, name, atoms, d):
    atom = "\n".join(f"    {s} {x:.8f} {y:.8f} {z:.8f}" for s, x, y, z in atoms)
    tight = "mf.conv_tol = 1e-10\nmf.conv_tol_grad = 1e-6\nmf.max_cycle = 200"
    if method == "rhf":
        imports = "from pyscf import gto, scf"
        calc = f"mf = scf.RHF(mol)\n{tight}\ne = mf.kernel()"
    elif method == "pbe0":
        imports = "from pyscf import dft, gto"
        calc = (
            f'mf = dft.RKS(mol, xc="pbe0")\n{tight}\n'
            f"mf.grids.atom_grid = ({GRID_R}, {GRID_A})\nmf.grids.prune = None\n"
            "mf.grids.radii_adjust = dft.radi.becke_atomic_radii_adjust\n"
            "e = mf.kernel()"
        )
    else:
        imports = "from pyscf import gto, scf\nfrom pyscf.mp.dfmp2 import DFMP2"
        calc = (
            f"mf = scf.RHF(mol)\n{tight}\nmf.kernel()\n"
            'pt = DFMP2(mf)\npt.with_df.auxbasis = "def2-svp-ri"\npt.kernel()\n'
            "e = mf.e_tot + pt.e_corr"
        )
    (d / f"{name}.py").write_text(f'''{imports}

mol = gto.M(
    atom="""
{atom}
""",
    basis="def2-svp",
    unit="Angstrom",
    verbose=0,
)
{calc}
print(f"FINAL_ENERGY {{e:.10f}}")
''')


def parity_psi4(method, name, atoms, d):
    opts, call = {
        "rhf": ("scf_type pk", "energy('scf')"),
        "pbe0": (
            f"scf_type pk\n  dft_radial_points {GRID_R}\n  dft_spherical_points {GRID_A}",
            "energy('pbe0')",
        ),
        "rimp2": (
            "scf_type pk\n  mp2_type df\n  df_basis_mp2 def2-svp-ri\n  freeze_core false",
            "energy('mp2')",
        ),
    }[method]
    (d / f"{name}.in").write_text(f"""memory 4 gb
molecule {{
0 1
{xyz_lines(atoms)}
symmetry c1
no_reorient
no_com
}}
set {{
  basis def2-svp
  {opts}
  e_convergence 1e-10
  d_convergence 1e-8
}}
e = {call}
print_out("FINAL_ENERGY %.10f\\n" % e)
""")


def nwchem_basis(name, elements):
    """A PySCF basis as an NWChem block, for sets NWChem does not ship."""
    from pyscf import gto

    lines = ['basis "ri-mp2 basis" spherical']
    for element in elements:
        for shell in gto.basis.load(name, element):
            lines.append(f"{element} {'SPDFGHI'[shell[0]]}")
            lines += [" ".join(f"{x:.10f}" for x in row) for row in shell[1:]]
    return "\n".join([*lines, "end"])


def parity_nwchem(method, name, atoms, d):
    scf = "scf\n  rhf\n  thresh 1e-8\n  tol2e 1e-12\n  direct\nend\n"
    if method == "rhf":
        body = f"{scf}task scf energy\n"
    elif method == "pbe0":
        body = (
            f"dft\n  xc pbe0\n  grid lebedev {GRID_R} 11\n"
            "  convergence energy 1e-10 density 1e-8\n  direct\n"
            '  noprint "final vectors analysis"\nend\ntask dft energy\n'
        )
    else:
        elements = sorted({a[0] for a in atoms})
        body = (
            f"{nwchem_basis('def2-svp-ri', elements)}\n{scf}"
            "mp2\n  freeze 0\nend\ntask rimp2 energy\n"
        )
    (d / f"{name}.nw").write_text(f"""start {name}
memory total 4000 mb
geometry units angstrom noautoz nocenter noautosym
{xyz_lines(atoms)}
end
basis spherical
  * library def2-svp
end
{body}""")


PARITY_WRITERS = {
    "ferric": parity_ferric,
    "pyscf": parity_pyscf,
    "psi4": parity_psi4,
    "nwchem": parity_nwchem,
}

WRITERS = {
    "ferric": ferric,
    "pyscf": pyscf,
    "psi4": psi4,
    "nwchem": nwchem,
    "orca": orca,
    "qchem": qchem,
    "gaussian": gaussian,
}

for case, (desc, codes) in CASES.items():
    for code in codes:
        d = OUT / case / code
        d.mkdir(parents=True, exist_ok=True)
        for n in NS:
            WRITERS[code](case, n, chain(n), d)

# The exact-integral reruns against NWChem (README "NWChem rerun" sections):
# every code's exact-integral input at 96 atoms (w32; ferric's is the pure-
# defaults input), plus ferric with fused LinK and no DF pre-stage at 48 and 96
# atoms for the first rerun.
if len(sys.argv) <= 2:
    for code in CASES["pbe0-exact"][1]:
        d = OUT / "pbe0-exact" / code
        d.mkdir(parents=True, exist_ok=True)
        WRITERS[code]("pbe0-exact", 32, chain(32), d)
    for method in ("rhf", "pbe0", "rimp2"):
        for code, write in PARITY_WRITERS.items():
            d = OUT / "parity" / method / code
            d.mkdir(parents=True, exist_ok=True)
            for name, atoms in PARITY_SYSTEMS.items():
                write(method, name, atoms, d)
    d = OUT / "pbe0-exact-link" / "ferric"
    d.mkdir(parents=True, exist_ok=True)
    for n in (16, 32):
        ferric("pbe0-exact-link", n, chain(n), d)
print("wrote inputs under", OUT)
