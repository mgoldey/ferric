# Where these geometries come from, and the terms they carry

The 18 files beside this one are the ACONF set: alkane conformers of butane, pentane and hexane, in Turbomole
`$coord` format and in bohr. They are not ferric's work and are not under ferric's licence.

They are the same geometries the Grimme group publishes as the ACONF subset of **GMTKN55**
(<https://github.com/grimme-lab/GMTKN55>, folder `ACONF`), which that group licenses under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):

> (c) 2017 Lars Goerigk, Andreas Hansen, Christoph Bauer, Stephan Ehrlich, Asim Najibi, Stefan Grimme and
> co-authors.

"The same geometries" is a measurement, not an assumption. Every one of the 18 files here matches its counterpart
in that set by name, by atom order and by coordinate, to within 5e-9 A after converting bohr to angstrom.

`../README.md` records that these came by way of the GMTKN30 database (Goerigk & Grimme, *JCTC* **7**, 291, 2011)
from the Bonn mirror. That is how they reached this repository; it is a different route to the same files, and
nothing here claims terms for that mirror. What is claimed is that these are the authors' ACONF geometries, and
that the authors publish them under CC BY 4.0.

## If you redistribute them

CC BY 4.0 asks for the credit above, a link to the licence, and a note of any changes. Nothing in this directory
has been changed: the files are as they were obtained. The authors also ask that the GMTKN55 paper be cited
(Goerigk et al. 2017, first entry below), so keep that reference with the files.

## Citations

If you publish results computed from these geometries, cite the database and the reference values:

- L. Goerigk, A. Hansen, C. Bauer, S. Ehrlich, A. Najibi, S. Grimme, *Phys. Chem. Chem. Phys.* **19**, 32184
  (2017), doi:10.1039/C7CP04913G.
- L. Goerigk, S. Grimme, *J. Chem. Theory Comput.* **7**, 291 (2011), doi:10.1021/ct100466k.
- D. Gruzman, A. Karton, J. M. L. Martin, *J. Phys. Chem. A* **113**, 11974 (2009), doi:10.1021/jp903640h, for the
  W1h-val CCSD(T)/CBS conformer energies that `../ACONFref.html` holds.
