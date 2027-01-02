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

# Pairs of decane: the numbers quoted in the text.
assert abs(mp2.mp2_corr - (-0.9163584)) < 1e-6
assert all(abs(_e.sum() - mp2.mp2_corr) < 1e-8 for _e in pairs.values())
assert all(_e.max() < 0 for _e in pairs.values())  # so "fraction recovered" makes sense
assert distance["canonical"].max() < 1e-6  # all canonical centres coincide
assert needed == {
    ("canonical", 0.99): 485,
    ("canonical", 0.999): 495,
    ("localized", 0.99): 197,
    ("localized", 0.999): 284,
}, needed
for _cut, _n, _mha in ((5, 315, 0.52), (6, 355, 0.17)):
    _keep = distance["localized"] < _cut
    _lost = 1000 * magnitude["localized"][~_keep].sum()
    assert _keep.sum() == _n and abs(_lost - _mha) < 0.01, (_cut, _keep.sum(), _lost)

# SN2: the two tracked pairs swap roles; everything else stays put.
_share = {
    _k: np.array([_p["shares"][:, _i] for _p in path]) for _k, _i in TRACKED.items()
}
_old, _new = _share["old C–Cl(b) bond"], _share["Cl(a) lone pair"]
assert old_bond != new_bond
assert np.all(np.diff(_old[:, 0]) < 0) and np.all(np.diff(_new[:, 0]) > 0)
for _got, _want in (
    (_old[0], (0.36, 0.00, 0.63)),
    (_old[3], (0.12, 0.00, 0.88)),
    (_new[0], (0.00, 0.99, 0.00)),
    (_new[3], (0.12, 0.88, 0.00)),
    (_new[-1], (0.36, 0.63, 0.00)),
):
    assert np.allclose(_got[:3], _want, atol=0.01), (_got, _want)
assert min(_p["match"][list(TRACKED.values())].min() for _p in path) > 0.9
_others = [_i for _i in range(11) if _i not in TRACKED.values()]
_all = np.array([_p["shares"][:, _others] for _p in path])
assert np.ptp(_all, axis=0).max() < 0.05

# Polarity.
for _name, _value in zip(
    ("methane", "ammonia", "water", "HF", "fluoromethane"),
    (0.52, 0.57, 0.62, 0.67, 0.67),
):
    assert np.allclose(heavy_share[_name], _value, atol=0.006), heavy_share[_name]
assert [len(heavy_share[_n]) for _n, _, _ in BONDS] == [4, 3, 2, 1, 1, 2]
assert abs(co_share["sigma"] - 0.58) < 0.01 and abs(co_share["pi"] - 0.63) < 0.01

# Methanethiol: C-H x3, S-H, C-S and two lone pairs on S.
assert mine_rhf.converged and (n_occ, n_core) == (13, 6)
_labels = [
    frozenset(x.split("-")) for x in viz.orbital_labels(mine, bs, mine_lmo.c_loc())
]
_kinds = sorted(
    "".join(sorted(a.rstrip("0123456789") for a in lab)) for lab in _labels[n_core:]
)
assert _kinds == ["CH", "CH", "CH", "CS", "HS", "S", "S"], _kinds

# Benzene: both Kekule structures, equally good.
assert sorted(kekule) == [
    ("C1-C2", "C3-C4", "C5-C6"),
    ("C1-C6", "C2-C3", "C4-C5"),
], kekule
assert np.ptp(list(kekule.values())) < 1e-8
