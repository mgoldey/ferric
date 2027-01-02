# ruff: noqa: F821
# Run in the notebook's kernel after its last cell.

assert rhf.converged and abs(rhf.energy - (-78.04003626)) < 1e-6
for _r in results.values():
    _l = np.asarray(_r.c_loc())
    assert np.allclose(_l.T @ S @ _l, np.eye(8), atol=1e-9)
    assert np.allclose(_l @ _l.T, occ @ occ.T, atol=1e-9)
assert results["boys"].spreads().sum() < results["cholesky"].spreads().sum()

# Bananas (Boys, ER) against sigma and pi (PM, IBO).
for _m in METHODS[:4]:
    _bonds = cc_bonds(results[_m])
    assert len(_bonds) == 2, _m
    _off = np.abs(np.asarray(results[_m].centers())[_bonds, 0])
    if _m in ("pipek-mezey", "ibo"):
        assert _off.max() < 1e-4, _m
    else:
        assert _off.min() > 0.5, _m

# Functional maxima without blocks, against PySCF (scripts/validation/gen_localize.py).
for _m, _kw, _value in (
    ("pipek-mezey", {}, 5.066124),
    ("ibo", {"power": 2}, 4.990455),
    ("edmiston-ruedenberg", {}, 11.204260),
):
    assert abs(localize(_m, **_kw).objective[1] - _value) < 2e-6, _m

# Formaldehyde: two cores, then C-H, C-H, two C-O and two lone pairs on O.
assert mine_rhf.converged and (n_occ, n_core) == (8, 2)
_labels = [
    frozenset(x.split("-")) for x in viz.orbital_labels(mine, bs, mine_lmo.c_loc())
]
_kinds = sorted(
    "".join(sorted(a.rstrip("0123456789") for a in lab)) for lab in _labels[n_core:]
)
assert _kinds == ["CH", "CH", "CO", "CO", "O", "O"], _kinds
