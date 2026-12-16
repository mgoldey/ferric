import sys, time, ferric
n = int(sys.argv[1])
mol = ferric.Molecule.from_xyz(f"/home/user/ferric/testdata/molecules/alkane_{n}.xyz")
bs = ferric.BasisSet.bundled("def2-svp")
ints = ferric.AoIntegrals(mol, bs)
t = time.perf_counter(); x = ints.xc_functional("HYB_GGA_XC_WB97X"); print("xc setup", time.perf_counter() - t)
print("grid points", ferric.dft_grid_point_count(mol))
