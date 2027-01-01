"""`LocalizedSpaces`, `LocalPairs` and `PairBlocks` (`blocks/local_pairs.rs`):
a mixed-operator local pair energy against numpy on water/cc-pVDZ with the
cc-pVDZ-RI fitting basis, 1s frozen.

The references are built here from `eri3` / `eri2` and the canonical orbitals
of the same RHF, so nothing but the raw integrals is shared with the code under
test. Two operators x, y with integrals J_x, J_y over (ia|jb):

    A T_x = J_x,   E = -<T_s, 2 (C + L) - swap(C + L)> + <T_l, swap(L)>,

with C the Coulomb integrals, L = C - erfc the long-range ones and s = C - L.
"""

from __future__ import annotations


import numpy as np
import pytest

ferric = pytest.importorskip("ferric", reason="the compiled extension is not built")

WATER = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n"
OMEGA = 0.5


@pytest.fixture(autouse=True)
def scratch(tmp_path):
    ferric.set_storage(None, str(tmp_path))
    yield
    ferric.set_storage()


class System:
    def __init__(self):
        mol = ferric.Molecule.from_xyz_string(WATER)
        bs = ferric.BasisSet.bundled("cc-pvdz")
        self.aux = ferric.BasisSet.bundled("cc-pvdz-ri")
        self.rhf = ferric.run_rhf(mol, bs, energy_conv=1e-11, density_conv=1e-10)
        self.ints = ferric.AoIntegrals(mol, bs)
        self.sp = ferric.LocalizedSpaces(self.ints, self.rhf, frozen_core=1)
        self.b = self.sp.factor(self.aux)
        c, e = self.rhf.mo_coefficients(), self.rhf.orbital_energies()
        self.co, self.cv = c[:, 1:5], c[:, 5:]
        self.eo, self.ev = e[1:5], e[5:]

    def dense(self, co, cv, operator="coulomb", omega=None):
        """(ia|jb) as x[i, j, a, b], in the RI of the operator's own metric."""
        t = np.einsum("Pmn,mi,na->Pia", self.eri3(operator, omega), co, cv)
        p, o, v = t.shape
        t = t.reshape(p, o * v)
        g = t.T @ np.linalg.solve(self.ints.eri2(self.aux, operator, omega), t)
        return g.reshape(o, v, o, v).transpose(0, 2, 1, 3)

    def eri3(self, operator, omega):
        return self.ints.eri3(self.aux, operator, omega)

    def full(self, **kw):
        return ferric.LocalPairs(self.sp.f_oo, self.sp.f_vv, **kw)

    def blocks(self, pairs):
        """(C, L) on the pattern of `pairs`."""
        c = pairs.integrals(self.sp, self.aux)
        return c, c - pairs.integrals(self.sp, self.aux, "erfc", OMEGA)


@pytest.fixture(scope="module")
def sys():
    return System()


def _swap(x):
    return x.transpose(0, 1, 3, 2)


def _dense_energy(c, lr, solve):
    w = c + lr
    ts, tl = solve(c - lr), solve(lr)
    return -np.sum(ts * (2 * w - _swap(w))) + np.sum(tl * _swap(lr))


def _energy(pairs, c, lr):
    ts, i1 = pairs.solve(c - lr, rtol=1e-12)
    tl, i2 = pairs.solve(lr, rtol=1e-12)
    assert i1["converged"] and i2["converged"]
    w = c + lr
    return -(2 * ts.dot(w) - ts.dot(w.swap())) + tl.dot(lr.swap())


def _canonical_energy(s):
    c = s.dense(s.co, s.cv)
    lr = c - s.dense(s.co, s.cv, "erfc", OMEGA)
    d = (
        s.ev[None, None, :, None]
        + s.ev[None, None, None, :]
        - s.eo[:, None, None, None]
        - s.eo[None, :, None, None]
    )
    return _dense_energy(c, lr, lambda x: x / d)


def _projected_solve(s, pairs, rhs):
    """The Galerkin solution from a dense A over the kept elements only."""
    idx = []
    for p, (i, j) in enumerate(pairs.pairs):
        v = np.array(pairs.virtuals(p))
        r, c = np.nonzero(pairs.mask(p))
        idx.append(np.stack([np.full(len(r), i), np.full(len(r), j), v[r], v[c]], 1))
    i, j, a, b = np.concatenate(idx).T
    foo, fvv, one = s.sp.f_oo, s.sp.f_vv, np.equal.outer
    ij, ab = one(i, i) & one(j, j), one(a, a) & one(b, b)
    op = ij * (fvv[np.ix_(a, a)] * one(b, b) + fvv[np.ix_(b, b)] * one(a, a))
    op -= ab * (foo[np.ix_(i, i)] * one(j, j) + foo[np.ix_(j, j)] * one(i, i))
    out = np.zeros_like(rhs)
    out[i, j, a, b] = np.linalg.solve(op, rhs[i, j, a, b])
    return out


def _truncated(s):
    """Pair (0, 3) dropped, six to nine virtuals per pair."""
    nv = s.sp.n_vir
    pairs = [(i, j) for i in range(4) for j in range(i, 4) if (i, j) != (0, 3)]
    virtuals = [
        sorted({(3 * k + 2 * m) % nv for m in range(6 + k % 4)}) for k in range(9)
    ]
    return s.full(pairs=pairs, virtuals=virtuals, add_mirrors=True)


def test_localized_spaces_rotate_the_canonical_orbitals(sys):
    sp = sys.sp
    assert (sp.n_occ, sp.n_vir) == (4, sys.cv.shape[1])
    for c_can, c_loc, u, f, e in [
        (sys.co, sp.c_occ, sp.u_occ, sp.f_oo, sys.eo),
        (sys.cv, sp.c_vir, sp.u_vir, sp.f_vv, sys.ev),
    ]:
        np.testing.assert_allclose(u.T @ u, np.eye(len(u)), atol=1e-9)
        np.testing.assert_allclose(c_can @ u, c_loc, atol=1e-8)
        np.testing.assert_allclose(f, u.T @ np.diag(e) @ u, atol=1e-7)
    dip = sys.ints.dipole()
    r = np.einsum("xmn,mi,ni->ix", dip, sp.c_occ, sp.c_occ)
    np.testing.assert_allclose(sp.occ_centers, r, atol=1e-8)
    b = sp.factor(sys.aux, "erfc", OMEGA)
    want = sys.dense(sp.c_occ, sp.c_vir, "erfc", OMEGA)
    got = (b.T @ b).reshape(4, sp.n_vir, 4, sp.n_vir).transpose(0, 2, 1, 3)
    np.testing.assert_allclose(got, want, atol=1e-10)


def test_complete_pattern_matches_dense_and_the_canonical_energy(sys):
    pairs = sys.full()
    assert pairs.kept_fraction == 1.0 and pairs.n_pairs == 16
    c, lr = sys.blocks(pairs)
    cd = sys.dense(sys.sp.c_occ, sys.sp.c_vir)
    np.testing.assert_allclose(c.to_dense(), cd, atol=1e-10)
    x = c.to_dense()
    np.testing.assert_array_equal(c.swap().to_dense(), _swap(x))
    assert c.dot(c.swap()) == pytest.approx(np.sum(x * _swap(x)), rel=1e-12)
    np.testing.assert_allclose(
        pairs.combine([(2.0, c), (-0.5, lr)]).to_dense(),
        2.0 * x - 0.5 * lr.to_dense(),
        atol=1e-14,
    )
    np.testing.assert_array_equal(pairs.blocks_from_dense(x).to_dense(), x)
    assert _energy(pairs, c, lr) == pytest.approx(_canonical_energy(sys), abs=1e-9)


def test_a_diagonal_occupied_fock_is_caught(sys):
    """Mutation: without the occupied off-diagonal Fock elements the localized
    energy is not the canonical one, by far more than the bar above."""
    f = np.diag(np.diag(sys.sp.f_oo))
    pairs = ferric.LocalPairs(f, sys.sp.f_vv)
    c, lr = sys.blocks(pairs)
    assert abs(_energy(pairs, c, lr) - _canonical_energy(sys)) > 1e-5


def test_truncated_pattern_gives_the_galerkin_solution(sys):
    pairs = _truncated(sys)
    assert pairs.n_pairs == 14 and (0, 3) not in pairs.pairs
    c, lr = sys.blocks(pairs)
    cd, ld = c.to_dense(), lr.to_dense()
    want = _dense_energy(cd, ld, lambda x: _projected_solve(sys, pairs, x))
    assert _energy(pairs, c, lr) == pytest.approx(want, abs=1e-10)
    assert abs(want - _canonical_energy(sys)) > 1e-4  # the truncation is real
    # a right-hand side with neither swap nor pair symmetry
    rng = np.random.default_rng(3)
    raw = rng.standard_normal(cd.shape)
    rhs = pairs.blocks_from_dense(raw)
    t, info = pairs.solve(rhs, rtol=1e-12)
    assert info["converged"] and info["iterations"] > 1
    np.testing.assert_allclose(
        t.to_dense(), _projected_solve(sys, pairs, raw), atol=1e-9
    )
    back = pairs.matvec(t) - rhs
    assert back.dot(back) < 1e-20 * rhs.dot(rhs)


def test_threshold_patterns(sys):
    sp = sys.sp
    eps = 1e-3
    full = sys.full()
    c, _ = sys.blocks(full)
    x = c.to_dense()
    cut = ferric.LocalPairs.from_operator(sp, sys.aux, eps)
    keep = (abs(x) > eps) | (abs(_swap(x)) > eps)
    assert 0 < cut.n_kept < full.n_kept
    got = cut.project(c).to_dense()
    np.testing.assert_array_equal(got, np.where(keep, x, 0.0))
    b = sp.factor(sys.aux)
    for same in [
        ferric.LocalPairs.from_factor(sp.f_oo, sp.f_vv, b, eps),
        full.with_threshold(c, eps),
    ]:
        assert same.pairs == cut.pairs
        for p in range(cut.n_pairs):
            assert same.virtuals(p) == cut.virtuals(p)
            np.testing.assert_array_equal(same.mask(p), cut.mask(p))


def test_ring_product_is_the_dense_sum_on_the_pattern(sys):
    """Blocks without a swap symmetry, on a truncated pattern: the reference
    sums over the virtuals that both pairs keep."""
    pairs = _truncated(sys)
    no, nv = pairs.n_occ, pairs.n_vir
    rng = np.random.default_rng(7)
    x, y = (
        pairs.blocks_from_dense(rng.standard_normal((no, no, nv, nv))) for _ in range(2)
    )
    dense = np.einsum("ikac,kjcb->ijab", x.to_dense(), y.to_dense())
    want = pairs.blocks_from_dense(dense).to_dense()
    got = pairs.ring_product(x, y).to_dense()
    assert np.abs(got - want).max() < 1e-12
    assert np.abs(want).max() > 1.0


def test_memory_and_disk_tiers_agree_bitwise(sys):
    def run(tier):
        pairs = _truncated(sys).with_storage(tier)
        c, lr = sys.blocks(pairs)
        t, info = pairs.solve(c + lr, rtol=1e-11)
        assert info["matvec"] == "halved"
        ax = pairs.matvec(t)
        assert {x.tier for x in (c, lr, t, ax, t.swap())} == {tier}
        return (
            lr.to_dense().tobytes(),
            t.to_dense().tobytes(),
            ax.to_dense().tobytes(),
            _energy(pairs, c, lr),
            info,
        )

    assert run("memory") == run("disk")


def _weights(x, eps, ratio):
    """The weights of the smooth cutoff, as book section 13.7 states them."""
    p = 8.0 if ratio >= 2.0 else 8.0 * np.log(2.0) / np.log(ratio)
    m = (0.5 * (np.abs(x) ** p + np.abs(_swap(x)) ** p)) ** (1.0 / p)
    width = np.log(ratio) - np.log(2.0) / p
    u = np.clip(np.log(ratio * np.maximum(m, 1e-300) / eps) / width, 0.0, 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def test_smooth_cutoff_matches_a_dense_solve(sys):
    """`y = w t` solves `(w A w + (1 - w^2) D) y' = w j`, `t = w y'`, on every
    element: numpy against the level shift of the pattern."""
    c, _ = sys.blocks(sys.full())
    x = c.to_dense()
    eps, ratio = 1e-3, 4.0
    w = _weights(x, eps, ratio)
    assert ((w > 0) & (w < 1)).sum() > 50 and (w == 0).sum() > 50
    foo, fvv = sys.sp.f_oo, sys.sp.f_vv
    pairs = ferric.LocalPairs.from_factor(foo, fvv, sys.b, eps, switch_ratio=ratio)
    assert pairs.n_kept == (w > 0).sum()
    dv, do = np.diag(fvv), np.diag(foo)
    den = (
        dv[None, None, :, None]
        + dv[None, None, None, :]
        - do[:, None, None, None]
        - do[None, :, None, None]
    )
    t, info = pairs.solve(pairs.blocks_from_factor(sys.b), rtol=1e-12)
    assert info["converged"]
    td = t.to_dense()
    assert not td[w == 0].any()
    at = np.einsum("ac,ijcb->ijab", fvv, td) + np.einsum("ijac,cb->ijab", td, fvv)
    at -= np.einsum("ik,kjab->ijab", foo, td) + np.einsum("ikab,kj->ijab", td, foo)
    y = np.divide(td, w, out=np.zeros_like(td), where=w > 0)
    np.testing.assert_allclose(w * at + (1.0 - w**2) * den * y, w * x, atol=1e-11)
    sharp = ferric.LocalPairs.from_factor(foo, fvv, sys.b, eps)
    assert pairs.n_kept > sharp.n_kept
    plain, _ = sharp.solve(sharp.blocks_from_factor(sys.b), rtol=1e-12)
    assert np.abs(plain.to_dense() - td).max() > 1e-6


def test_bad_cutoffs_are_refused(sys):
    foo, fvv = sys.sp.f_oo, sys.sp.f_vv
    for eps, ratio, needle in [
        (-1.0, 2.0, "eps"),
        (1e-3, 0.5, "switch_ratio"),
        (1e-3, float("nan"), "switch_ratio"),
        (1e3, 2.0, "keeps no pair"),
    ]:
        with pytest.raises(ValueError, match=needle):
            ferric.LocalPairs.from_factor(foo, fvv, sys.b, eps, switch_ratio=ratio)


@pytest.mark.needs_terf
def test_terf_is_coulomb_minus_terfc(sys):
    pairs = _truncated(sys)
    c = pairs.integrals(sys.sp, sys.aux)
    terfc = pairs.integrals(sys.sp, sys.aux, "terfc", r0=1.5)
    terf = pairs.integrals(sys.sp, sys.aux, "terf", r0=1.5)
    np.testing.assert_array_equal(terf.to_dense(), (c - terfc).to_dense())
    assert terf.dot(terf) > 0.0


def test_bad_input_is_refused(sys):
    foo, fvv, nv = sys.sp.f_oo, sys.sp.f_vv, sys.sp.n_vir
    make = ferric.LocalPairs
    for kw, match in [
        ({"pairs": [(0, 0), (0, 1)]}, "not closed"),
        ({"pairs": [(0, 1), (1, 0)], "virtuals": [[0, 1], [0, 2]]}, "not closed"),
        ({"pairs": [(0, 0), (0, 0)]}, "twice"),
        ({"pairs": [(0, 4)]}, "out of range"),
        ({"pairs": [(0, 0)], "virtuals": [[1, 0]]}, "strictly increasing"),
        ({"pairs": [(0, 0)], "virtuals": [[nv]]}, "below"),
        ({"pairs": [(0, 0)], "virtuals": []}, "virtual lists"),
    ]:
        with pytest.raises(ValueError, match=match):
            make(foo, fvv, **kw)
    with pytest.raises(ValueError, match="square"):
        make(foo[:, :2], fvv)
    with pytest.raises(ValueError, match="gap"):
        make(foo + 10.0 * np.eye(4), fvv)
    pairs, other = sys.full(), _truncated(sys)
    c, _ = sys.blocks(pairs)
    with pytest.raises(ValueError, match="columns"):
        pairs.blocks_from_factor(np.zeros((3, 5)))
    with pytest.raises(ValueError, match="shape"):
        pairs.blocks_from_dense(np.zeros((4, 4, nv, nv + 1)))
    with pytest.raises(ValueError, match="another pair system"):
        other.solve(c)
    with pytest.raises(ValueError, match="rtol"):
        pairs.solve(c, rtol=0.0)
    with pytest.raises(ValueError, match="terf"):
        sys.sp.factor(sys.aux, "terf", r0=1.0)
    with pytest.raises(ValueError, match="out of range"):
        c.block(16)


def test_occupied_couplings_against_einsum():
    rng = np.random.default_rng(3)
    f = rng.standard_normal((3, 3))
    f += f.T
    x = rng.standard_normal((3, 3, 4, 4))
    off = f - np.diag(np.diag(f))
    want = np.einsum("ik,kjab->ijab", off, x) + np.einsum("kj,ikab->ijab", off, x)
    assert np.allclose(ferric.occupied_couplings(f, x), want, rtol=0, atol=1e-13)
    with pytest.raises(ferric.InputError):
        ferric.occupied_couplings(f[:2, :2], x)


def test_switch_weight():
    x = np.array([[0.0, 1e-4, 1.5e-4], [2e-4, 3e-4, 1.0]])
    u = np.clip(np.log(np.maximum(x, 1e-300) / 1e-4) / np.log(3.0), 0, 1)
    want = u**3 * (10 - 15 * u + 6 * u**2)
    w = ferric.switch_weight(x, 1e-4, 3.0)
    assert np.allclose(w, want, rtol=0, atol=1e-14)
    assert w[0, 1] == 0.0 and w[1, 1] == 1.0 and 0 < w[0, 2] < w[1, 0] < 1
    with pytest.raises(ferric.InputError):
        ferric.switch_weight(x, 0.0, 3.0)
