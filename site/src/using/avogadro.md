# Avogadro plugin

[Avogadro 2](https://avogadro.cc) can run ferric from its menus through the
`avogadro-ferric` package plugin, which lives in this repository at
`plugins/avogadro-ferric/`. You need Avogadro 2.1.0 or later on Linux x86_64,
macOS arm64 (Apple Silicon) or Windows x86_64, the platforms ferric publishes
wheels for (see [Installation](./installation.md); the x86_64 wheels need a
CPU with AVX2 and FMA). The plugin installs
ferric 0.1.0rc12 or newer from PyPI by itself.

## What it adds

| Avogadro feature | What it does |
|---|---|
| Energy model **ferric (QM)** (Extensions > Calculate, and the Auto Optimize tool) | SCF energy and analytic gradient (RHF, UHF, RKS, UKS), so Avogadro's own optimizer and force display run on the QM surface |
| Charge models **ferric Lowdin / Hirshfeld / CHELPG** | Partial charges and the full QM electrostatic potential, for charge colouring and ESP surfaces |
| Input generator **ferric** (Input > ferric) | A ferric CLI input, `job.toml` plus `job.xyz` |
| Extensions > ferric > Single Point | Total energy; partial charges stored on the molecule |
| Extensions > ferric > Optimize Geometry | Geometry relaxed by ferric's optimizer |
| Extensions > ferric > Frequencies | Harmonic modes, animated in the Vibrations panel |
| Extensions > ferric > Molecular Orbitals | Basis set and MO coefficients, so Avogadro draws orbitals |
| Extensions > ferric > Configure… | Default method, basis, charge model, threads and memory |

Each menu command opens a dialog for the method (HF, LDA, PBE, BLYP, BP86,
PBE0, B3LYP or r2SCAN) and the basis set. Charge and multiplicity come from
the molecule; multiplicity above 1 runs unrestricted.

## Install

A listing in Avogadro's online plugin catalog has been submitted. Once it is
listed, open Extensions > Manage Plugins… and install `ferric`. Until then,
install by hand:

1. Clone the plugin into Avogadro's plugin directory. It is mirrored on its
   own at [github.com/mgoldey/avogadro-ferric](https://github.com/mgoldey/avogadro-ferric),
   so you do not need the whole ferric repository. Set `P` to the plugin
   directory for your Avogadro, running only the one line for your platform
   (quoted: the macOS path contains a space):

   ```sh
   P="$HOME/.local/share/OpenChemistry/Avogadro/plugins"                 # Linux
   ```

   ```sh
   P="$HOME/Library/Application Support/OpenChemistry/Avogadro/plugins"  # macOS
   ```

   ```sh
   P="$HOME/.var/app/org.openchemistry.Avogadro2/data/OpenChemistry/Avogadro/plugins"  # Flathub
   ```

   then

   ```sh
   git clone https://github.com/mgoldey/avogadro-ferric.git "$P/avogadro-ferric"
   ```

   On Windows, in PowerShell:

   ```powershell
   $P = "$env:LOCALAPPDATA\OpenChemistry\Avogadro\plugins"
   git clone https://github.com/mgoldey/avogadro-ferric.git "$P\avogadro-ferric"
   ```

   Avogadro's Extensions > Manage Plugins… "Install from Directory" action is
   an alternative on any platform. It links the directory when it can and
   copies it otherwise, so keep the source directory in place after installing
   (deleting a linked checkout removes the plugin). The mirror is synced from
   `plugins/avogadro-ferric` in this repository and can lag behind it: if its
   `pyproject.toml` does not list your platform under
   `[tool.pixi.workspace] platforms`, copy `plugins/avogadro-ferric` from a
   ferric checkout instead.
2. Install its environment, which installs ferric from PyPI:
   `pixi install --manifest-path "$P/avogadro-ferric/pyproject.toml"`
   (PowerShell: `pixi install --manifest-path "$P\avogadro-ferric\pyproject.toml"`;
   Flathub: `flatpak run --command=pixi org.openchemistry.Avogadro2 install --manifest-path "$P/avogadro-ferric/pyproject.toml"`).
   Outside Flathub this needs a `pixi` on your `PATH`; [pixi.sh](https://pixi.sh)
   lists the installers (on Windows, for example, `winget install prefix-dev.pixi`).
3. Start or restart Avogadro and answer Yes to "Install updated plugins?
   avogadro-ferric". The menus appear only after that.

The plugin README covers using a local ferric build instead of PyPI.

## Limits

- **Time limits set by Avogadro.** Avogadro waits 30 s for each energy and
  gradient during interactive optimization, and kills charge and potential
  calculations after 10 s. Use a small basis for these. The ferric menu
  commands have no time limit.
- **Closed shell only** for charges, the ESP and orbitals. Open-shell molecules
  get an energy from Single Point and an error for the rest.
- Elements H to Kr. No unit cells.

## How it was checked

The plugin's tests drive it the way Avogadro does: one process per call, JSON
on stdin. They check the gradient against finite differences of the reported
energy, the energy and ESP units, the frequencies and modes against ferric's
own, and the exported orbitals, evaluated by a port of Avogadro's evaluator,
against `ferric.eval_mo_on_points` to 1e-10. They pass against the ferric
0.1.0rc11 wheel from PyPI.

Inside Avogadro 2.1.0 (Flathub), the energy model's energies matched ferric's
to 1e-10 kJ/mol and its forces to 4e-11 kJ/mol/Å, and Avogadro's optimizer on the ferric
surface reached ferric's own minimum to 3e-5 Å. The menu commands and orbital
rendering were checked against the avogadrolibs source rather than in the
GUI. The plugin README has the details, the units and conventions, and a
five-minute manual check.
