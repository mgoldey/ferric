# Learn with notebooks

Each notebook asks one question about a molecule, runs ferric, changes
something and plots the result. You need some chemistry and some Python; you do
not need to have run a quantum chemistry program before. If you are new, read
them from the top.

- **Read** shows the notebook with its numbers and plots, from the latest
  nightly test run. Nothing to install.
- **Colab** opens it on Google's servers, where you can change it and run it
  again. Its first cell installs ferric.
- **Source** is the file on GitHub, stored without outputs.

## Questions about molecules

| The question | Notebook |
|---|---|
| **Start here.** What is the energy of a water molecule, what shape does it take, and how far can you believe the answer? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/01_quickstart.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/01_quickstart.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/01_quickstart.ipynb) |
| How do I take my molecule, as a SMILES string or an XYZ file, to an optimized structure and an IR spectrum? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/09_your_own_molecule.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/09_your_own_molecule.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/09_your_own_molecule.ipynb) |
| Where are the electrons in a water molecule, and what would a charge coming near it feel? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/02_orbitals_and_esp.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/02_orbitals_and_esp.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/02_orbitals_and_esp.ipynb) |
| How strong is a hydrogen bond? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/10_hydrogen_bond.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/10_hydrogen_bond.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/10_hydrogen_bond.ipynb) |
| What does water around a molecule do to it? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/03_solvent_and_qmmm.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/03_solvent_and_qmmm.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/03_solvent_and_qmmm.ipynb) |
| Which computed columns can a machine-learning model trust? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/05_ml_features.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/05_ml_features.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/05_ml_features.ipynb) |
| Can a molecule's orbitals be made to look like its chemical bonds, and what can you learn from them? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/07_orbital_localization.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/07_orbital_localization.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/07_orbital_localization.ipynb) |
| When a light pulse hits a molecule, where do the electrons go, and how fast? | [Read](https://matthew.thegoldeys.com/ferric/notebooks/11_charge_sloshing.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/11_charge_sloshing.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/11_charge_sloshing.ipynb) |

## How it works

These two open up a method instead of using it.

| The question | Notebook |
|---|---|
| How does a program find orbitals that depend on themselves? (Hartree–Fock, written out in numpy) | [Read](https://matthew.thegoldeys.com/ferric/notebooks/08_hartree_fock_by_hand.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/08_hartree_fock_by_hand.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/08_hartree_fock_by_hand.ipynb) |
| What does RPA correlation add that Hartree–Fock misses? (Stretching H₂ until second order fails, and the attraction between two argon atoms.) | [Read](https://matthew.thegoldeys.com/ferric/notebooks/06_rpa_from_first_principles.html) · [Colab](https://colab.research.google.com/github/mgoldey/ferric/blob/main/examples/notebooks/06_rpa_from_first_principles.ipynb) · [Source](https://github.com/mgoldey/ferric/blob/main/examples/notebooks/06_rpa_from_first_principles.ipynb) |

## Where to go from a notebook

| You want | Go to |
|---|---|
| A first run on your own machine | [Your first calculation](./using/quickstart.md) |
| The call to make, its options, units, limits and cost | [Choosing a method](./using/choosing-a-method.md), then [Methods](./methods/index.md) |
| Why an equation is true and how the code computes it | [The theory book](https://matthew.thegoldeys.com/ferric/book/index.html) |
