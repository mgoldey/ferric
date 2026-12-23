//! Every shared particle and hole ladder against the plain contraction it
//! packs or streams, `Σ_cd (ac|bd) T_ijcd` and `Σ_kl (ik|jl) T_klab` as nested
//! sums over whole tensors, on random factors and amplitudes.
//!
//! The bar is the rounding bound of the sums: `8 n ε Σ|B||B||T|`, `n` the terms
//! of the longest one, `8` for the sums and differences the packings form. The
//! same results are held against a reference with one wrong sign, which must
//! miss the bar: a test that cannot see a sign cannot see a packing error.

use ferric_core::FerricError;
use ferric_tensors::contract::ladder::{
    npair, pack_tau_store, packed_dense_ladder, packed_rows_into, packed_vacbd,
    ri_ladder_contract_bare, ri_ladder_store_rows_into, ri_ladder_undressed_into,
    stored_ladder_into, VvBlocks, VvSource,
};
use ferric_tensors::contract::spin_ladder::{
    add_hole_ladder, add_ladder_rows, add_strict_ladder, hole_ladder_into, hole_ladder_panel_into,
    hole_ladder_rows_into, hole_matrix, pack_strict, pair_matrix, spin_ladder_into, spin_rows_into,
    stored_spin_ladder, SpinPair,
};
use ferric_tensors::store::{PanelStore, Panels, Residency, Tier};
use ndarray::{Array2, ArrayD, ArrayView2, IxDyn};

const NAUX: usize = 9;
const TIERS: [Tier; 3] = [Tier::Memory, Tier::Disk, Tier::Recompute];
/// `(no, nv)`: one of either, odd and even.
const SIZES: [(usize, usize); 6] = [(1, 1), (1, 5), (3, 1), (2, 4), (3, 7), (5, 6)];
/// Occupied and virtual orbitals of two spins.
const MIXED: [([usize; 2], [usize; 2]); 4] = [
    ([1, 1], [1, 1]),
    ([3, 1], [1, 5]),
    ([2, 3], [7, 4]),
    ([3, 2], [5, 5]),
];

fn random(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// `B[P,(p,q)]`, symmetric in `p, q`.
fn factor(n: usize, seed: u64) -> Array2<f64> {
    let mut r = random(seed);
    let mut b = Array2::zeros((NAUX, n * n));
    for p in 0..NAUX {
        for a in 0..n {
            for c in 0..=a {
                let v = r();
                b[[p, a * n + c]] = v;
                b[[p, c * n + a]] = v;
            }
        }
    }
    b
}

fn amplitudes(dims: [usize; 4], seed: u64) -> ArrayD<f64> {
    let mut r = random(seed);
    ArrayD::from_shape_fn(IxDyn(&dims), |_| r())
}

/// `T_ijab = T_jiba`.
fn pair_symmetric(no: usize, nv: usize) -> ArrayD<f64> {
    let x = amplitudes([no, no, nv, nv], 5);
    ArrayD::from_shape_fn(x.raw_dim(), |k| {
        x[[k[0], k[1], k[2], k[3]]] + x[[k[1], k[0], k[3], k[2]]]
    })
}

/// `T_ijab = −T_jiab = −T_ijba`.
fn antisymmetric(no: usize, nv: usize) -> ArrayD<f64> {
    let x = amplitudes([no, no, nv, nv], 6);
    ArrayD::from_shape_fn(x.raw_dim(), |k| {
        let (i, j, a, b) = (k[0], k[1], k[2], k[3]);
        x[[i, j, a, b]] - x[[j, i, a, b]] - x[[i, j, b, a]] + x[[j, i, b, a]]
    })
}

/// `(pq|rs)` at `[(p,q), (r,s)]` by a plain sum over `P`.
fn integrals(x: &Array2<f64>, y: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn((x.ncols(), y.ncols()), |(u, v)| {
        (0..NAUX).map(|p| x[[p, u]] * y[[p, v]]).sum()
    })
}

/// `Σ_cd (ac|bd) T_ijcd`.
fn plain_pp(v: &Array2<f64>, t: &ArrayD<f64>) -> ArrayD<f64> {
    let (na, nb) = (t.shape()[2], t.shape()[3]);
    ArrayD::from_shape_fn(t.raw_dim(), |k| {
        let mut z = 0.0;
        for c in 0..na {
            for d in 0..nb {
                z += v[[k[2] * na + c, k[3] * nb + d]] * t[[k[0], k[1], c, d]];
            }
        }
        z
    })
}

/// `Σ_kl (ik|jl) T_klab`.
fn plain_hh(v: &Array2<f64>, t: &ArrayD<f64>) -> ArrayD<f64> {
    let (n1, n2) = (t.shape()[0], t.shape()[1]);
    ArrayD::from_shape_fn(t.raw_dim(), |x| {
        let mut z = 0.0;
        for k in 0..n1 {
            for l in 0..n2 {
                z += v[[x[0] * n1 + k, x[1] * n2 + l]] * t[[k, l, x[2], x[3]]];
            }
        }
        z
    })
}

/// The plain contraction, its elementwise rounding bound, and the same
/// contraction with one sign wrong.
struct Reference {
    want: ArrayD<f64>,
    bar: ArrayD<f64>,
    wrong: ArrayD<f64>,
}

type Plain = fn(&Array2<f64>, &ArrayD<f64>) -> ArrayD<f64>;

impl Reference {
    fn new(plain: Plain, x: &Array2<f64>, y: &Array2<f64>, t: &ArrayD<f64>) -> Self {
        let abs = |b: &Array2<f64>| b.mapv(f64::abs);
        let n = t.shape();
        let terms = (NAUX + (n[0] * n[1]).max(n[2] * n[3])) as f64;
        let want = plain(&integrals(x, y), t);
        let bound = plain(&integrals(&abs(x), &abs(y)), &t.mapv(f64::abs));
        Reference {
            wrong: want.mapv(|w| -w),
            want,
            bar: bound * (8.0 * terms * f64::EPSILON),
        }
    }

    /// With the exchanged integral `(ad|bc)` for `(ac|bd)`: what the packed
    /// closed-shell ladder gives when its antisymmetric half has the wrong
    /// sign. `T_ijdc` reads the exchanged one.
    fn exchanged(mut self) -> Self {
        let mut w = self.want.view();
        w.swap_axes(2, 3);
        self.wrong = w.as_standard_layout().into_owned();
        self
    }

    fn misses(&self, got: &ArrayD<f64>, want: &ArrayD<f64>) -> usize {
        assert_eq!(got.shape(), want.shape());
        let far = |g: f64, w: f64, bar: f64| (g - w).abs() > bar || g.is_nan();
        let pairs = got.iter().zip(want).zip(&self.bar);
        pairs.filter(|((g, w), bar)| far(**g, **w, **bar)).count()
    }

    fn check(&self, what: &str, got: &ArrayD<f64>) {
        let off = self.misses(got, &self.want);
        assert_eq!(off, 0, "{what}: {off} elements miss the plain contraction");
    }

    /// The wrong sign is seen.
    fn check_wrong_sign_fails(&self, what: &str, got: &ArrayD<f64>) {
        assert!(
            self.misses(got, &self.wrong) > 0,
            "{what}: a wrong sign passes the bar"
        );
    }
}

fn store(b: &Array2<f64>, aux: usize) -> PanelStore {
    let data = b.iter().copied().collect();
    PanelStore::from_vec(b.nrows(), b.ncols(), aux, "B", data).unwrap()
}

/// `x[(p,q),(r,s)]` as a store in panels of `rows`.
fn row_store(x: ArrayView2<'_, f64>, rows: usize) -> PanelStore {
    let data = x.iter().copied().collect();
    PanelStore::from_vec(x.nrows(), x.ncols(), rows, "T", data).unwrap()
}

fn bits(x: &ArrayD<f64>) -> Vec<u64> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// `f` on every tier, which must agree to the bit, at 1 and at 4 threads.
fn on_every_tier(
    what: &str,
    f: impl Fn(Tier) -> Result<ArrayD<f64>, FerricError> + Sync,
) -> ArrayD<f64> {
    let first = f(Tier::Memory).unwrap();
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for tier in TIERS {
            let got = pool.install(|| f(tier)).unwrap();
            assert!(
                bits(&got) == bits(&first),
                "{what}: {tier:?} at {threads} threads moves bits"
            );
        }
    }
    first
}

#[test]
fn closed_shell_particle_ladders() {
    let mut signs_seen = 0;
    for (no, nv) in SIZES {
        let b = factor(nv, 11);
        let t = pair_symmetric(no, nv);
        let reference = Reference::new(plain_pp, &b, &b, &t).exchanged();
        let what = |k: &str| format!("{k}, no={no} nv={nv}");
        let b3 = b
            .clone()
            .into_shape_with_order(IxDyn(&[NAUX, nv, nv]))
            .unwrap();

        let mut results = vec![
            (
                what("packed rows in memory"),
                packed_dense_ladder(&packed_vacbd(&b3).unwrap(), &t, None).unwrap(),
            ),
            (
                what("RI, whole factor"),
                ri_ladder_contract_bare(&b3, &t, 2).unwrap(),
            ),
        ];
        let mut out = ArrayD::zeros(t.raw_dim());
        ri_ladder_undressed_into(&store(&b, 4), &t, 3, &mut out).unwrap();
        results.push((what("RI, factor on a store"), out));

        let taus = pack_tau_store(&row_store(pair_matrix(&t).unwrap(), 2), no, nv).unwrap();
        let mut out = ArrayD::zeros(t.raw_dim());
        ri_ladder_store_rows_into(
            &mut Panels::view(&store(&b, 4)),
            (no, nv),
            (&taus.0, &taus.1),
            5,
            out.as_slice_mut().unwrap(),
        )
        .unwrap();
        results.push((what("RI, blocks of packed rows"), out));

        for (rows, aux) in [(1, NAUX), (5, 4), (usize::MAX, NAUX)] {
            let name = what(&format!("stored packed rows, {rows} a panel"));
            let b = store(&b, aux);
            let got = on_every_tier(&name, |tier| {
                let at = Residency {
                    tier,
                    panel_rows: rows,
                };
                let mut c = Panels::build(npair(nv), nv * nv, "C", &at, |p0, o| {
                    packed_rows_into(&mut Panels::view(&b), nv, p0, o)
                })?;
                let mut out = ArrayD::zeros(t.raw_dim());
                let (tau, z) = (t.as_slice().unwrap(), out.as_slice_mut().unwrap());
                stored_ladder_into(&mut c, (no, nv), tau, z)?;
                Ok(out)
            });
            results.push((name, got));
        }
        for (name, got) in &results {
            reference.check(name, got);
            // One electron pair or one virtual has no antisymmetric half.
            if no > 1 && nv > 1 {
                reference.check_wrong_sign_fails(name, got);
                signs_seen += 1;
            }
        }
    }
    assert!(signs_seen > 0);
}

/// The kernels of one spin block, each returned as `[i,j,a,b]`.
fn spin_results(
    pair: SpinPair,
    (first, second): (&Array2<f64>, &Array2<f64>),
    t: &ArrayD<f64>,
) -> Vec<(String, ArrayD<f64>)> {
    let same = matches!(pair, SpinPair::Same { .. });
    let block = if same {
        pack_strict(t).unwrap()
    } else {
        pair_matrix(t).unwrap().to_owned()
    };
    // `[(b d), (a c)]`: the second spin is the outer electron, `a`.
    let dense = integrals(first, second);
    let whole = |z: Array2<f64>| -> ArrayD<f64> {
        let mut out = ArrayD::zeros(t.raw_dim());
        if same {
            add_strict_ladder(z.view(), &mut out).unwrap();
        } else {
            add_ladder_rows(pair, (0, 0), z.view(), out.as_slice_mut().unwrap());
        }
        out
    };
    let mut results = Vec::new();
    for (rows, aux) in [(1, NAUX), (5, 4), (usize::MAX, NAUX)] {
        let (x, y) = (store(first, aux), store(second, aux));
        let (nd, nc) = match pair {
            SpinPair::Same { nv, .. } => (nv, nv),
            SpinPair::Mixed { nv, .. } => (nv[0], nv[1]),
        };
        let with_source = |dense_source: bool, f: &mut dyn FnMut(VvSource<'_, '_>)| {
            let (mut x, mut y) = (Panels::view(&x), Panels::view(&y));
            // `[a, (b d), c]` for a panel of `a`.
            let mut blocks = VvBlocks::new(nc, aux, |a0, a1| {
                let block = Array2::from_shape_fn(((a1 - a0) * nd * nd, nc), |(r, c)| {
                    dense[[r % (nd * nd), (a0 + r / (nd * nd)) * nc + c]]
                });
                Ok(vec![((a0, a1), block.into_raw_vec_and_offset().0)])
            });
            match (dense_source, same) {
                (true, _) => f(VvSource::Blocks(&mut blocks)),
                (false, true) => f(VvSource::Same(&mut x)),
                (false, false) => f(VvSource::Mixed {
                    outer: &mut y,
                    inner: &mut x,
                }),
            }
        };
        for dense_source in [false, true] {
            let name = format!("{pair:?}, dense {dense_source}, {rows} rows");
            let mut z = Array2::zeros((pair.rows(), pair.cols()));
            let tp = row_store(block.view(), 2);
            with_source(dense_source, &mut |vv| {
                spin_ladder_into(vv, pair, &tp, rows, z.as_slice_mut().unwrap()).unwrap();
            });
            // The streamed ladder leaves the amplitudes' own layout.
            let streamed = if same {
                whole(z.t().as_standard_layout().into_owned())
            } else {
                z.into_shape_with_order(t.raw_dim()).unwrap()
            };
            results.push((format!("streamed, {name}"), streamed));

            let stored = on_every_tier(&name, |tier| {
                let at = Residency {
                    tier,
                    panel_rows: rows,
                };
                let n = pair.cols();
                let mut w = Panels::build(n, n, "W", &at, |p0, mut o| {
                    let mut done = Ok(());
                    with_source(dense_source, &mut |vv| {
                        done = spin_rows_into(vv, pair, p0, o.view_mut());
                    });
                    done
                })?;
                Ok(whole(stored_spin_ladder(&mut w, pair, block.view())?))
            });
            results.push((format!("stored, {name}"), stored));
        }
    }
    results
}

#[test]
fn spin_blocked_particle_ladders() {
    for (no, nv) in SIZES {
        let (b, t) = (factor(nv, 21), antisymmetric(no, nv));
        let reference = Reference::new(plain_pp, &b, &b, &t).exchanged();
        for (name, got) in spin_results(SpinPair::Same { no, nv }, (&b, &b), &t) {
            reference.check(&name, &got);
            if no > 1 && nv > 1 {
                reference.check_wrong_sign_fails(&name, &got);
            }
        }
    }
    for (no, nv) in MIXED {
        let (x, y) = (factor(nv[0], 22), factor(nv[1], 23));
        let t = amplitudes([no[0], no[1], nv[0], nv[1]], 7);
        let reference = Reference::new(plain_pp, &x, &y, &t);
        for (name, got) in spin_results(SpinPair::Mixed { no, nv }, (&x, &y), &t) {
            reference.check(&name, &got);
            reference.check_wrong_sign_fails(&name, &got);
        }
    }
}

/// The hole ladder of `block` by each kernel, as rows of the block.
fn hole_results(v: &Array2<f64>, block: &Array2<f64>) -> Vec<(&'static str, Array2<f64>)> {
    let mut whole = Array2::zeros(block.raw_dim());
    hole_ladder_into(v.view(), block.view(), whole.view_mut()).unwrap();

    let mut rows = Array2::zeros((block.ncols(), block.nrows()));
    hole_ladder_rows_into(v.view(), block.view(), rows.view_mut()).unwrap();

    let mut panels = Array2::zeros(block.raw_dim());
    let t = row_store(block.view(), 2);
    let (cols, cut) = (block.ncols(), block.nrows() / 2);
    let (head, tail) = panels.as_slice_mut().unwrap().split_at_mut(cut * cols);
    hole_ladder_panel_into(v.view(), &t, 0, head).unwrap();
    hole_ladder_panel_into(v.view(), &t, cut, tail).unwrap();

    vec![
        ("whole", whole),
        ("ladder rows", rows.t().as_standard_layout().into_owned()),
        ("panels", panels),
    ]
}

#[test]
fn hole_ladders() {
    for (no, nv) in SIZES {
        let (b, t) = (factor(no, 31), antisymmetric(no, nv));
        let reference = Reference::new(plain_hh, &b, &b, &t);
        let v = hole_matrix(SpinPair::Same { no, nv }, integrals(&b, &b).view());
        for (name, got) in hole_results(&v, &pack_strict(&t).unwrap()) {
            let mut out = ArrayD::zeros(t.raw_dim());
            let z = got.t().as_standard_layout().into_owned();
            add_strict_ladder(z.view(), &mut out).unwrap();
            let name = format!("same-spin hh {name}, no={no} nv={nv}");
            reference.check(&name, &out);
            if no > 1 && nv > 1 {
                reference.check_wrong_sign_fails(&name, &out);
            }
        }
    }
    for (no, nv) in MIXED {
        let (x, y) = (factor(no[0], 32), factor(no[1], 33));
        let t = amplitudes([no[0], no[1], nv[0], nv[1]], 8);
        let reference = Reference::new(plain_hh, &x, &y, &t);
        let v = hole_matrix(SpinPair::Mixed { no, nv }, integrals(&x, &y).view());
        let block = pair_matrix(&t).unwrap().to_owned();
        let mut results = hole_results(&v, &block);

        // `w[k,l,i,j]`, the intermediates' order.
        let w = v.t().as_standard_layout().into_owned();
        let w = w
            .into_shape_with_order(IxDyn(&[no[0], no[1], no[0], no[1]]))
            .unwrap();
        let mut out = ArrayD::zeros(t.raw_dim());
        add_hole_ladder(&w, &t, &mut out).unwrap();
        results.push(("four-index", pair_matrix(&out).unwrap().to_owned()));

        for (name, got) in results {
            let got = got.into_shape_with_order(t.raw_dim()).unwrap();
            let name = format!("mixed hh {name}, no={no:?} nv={nv:?}");
            reference.check(&name, &got);
            reference.check_wrong_sign_fails(&name, &got);
        }
    }
}

/// Operands that do not belong together are refused, not read.
#[test]
fn mismatched_shapes_are_errors() {
    let (no, nv) = (2, 4);
    let b = store(&factor(nv, 11), NAUX);
    let mut o = Array2::zeros((2, nv * nv));
    let last = npair(nv) - 1;
    assert!(packed_rows_into(&mut Panels::view(&b), nv, last, o.view_mut()).is_err());

    let c = store(&Array2::zeros((npair(nv), nv * nv)), 3);
    let tau = vec![0.0; no * no * nv * nv];
    let mut out = tau.clone();
    let mut c = Panels::view(&c);
    assert!(stored_ladder_into(&mut c, (no, nv), &tau[1..], &mut out).is_err());
    assert!(stored_ladder_into(&mut c, (no, nv - 1), &tau, &mut out).is_err());

    let pair = SpinPair::Same { no, nv };
    let t = Array2::zeros((pair.rows(), pair.cols()));
    assert!(stored_spin_ladder(&mut c, pair, t.view()).is_err());
    let mut o = Array2::zeros((2, pair.cols()));
    let vv = &mut Panels::view(&b);
    assert!(spin_rows_into(VvSource::Same(vv), pair, pair.cols() - 1, o.view_mut()).is_err());

    let v = Array2::<f64>::zeros((3, 3));
    let t = store(&Array2::zeros((3, 5)), 3);
    assert!(hole_ladder_panel_into(v.view(), &t, 2, &mut [0.0; 10]).is_err());
}
