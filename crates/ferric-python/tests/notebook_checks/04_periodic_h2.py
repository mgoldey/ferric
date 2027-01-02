# ruff: noqa: F821
# Run in the notebook's kernel after its last cell.

# PySCF 2.13.1, KRHF + FFTDF (mesh 31^3), exxdiv="ewald", the (1,1,2)
# Monkhorst-Pack points.
assert res.converged and abs(res.energy - (-1.4258185084)) < 1e-7
