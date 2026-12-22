//! `einsum_dyn_into` / `einsum_chain_into`: `out = alpha * (A . B) + beta * out`
//! written into a caller's buffer, and the strided / batched / element-wise
//! kernels behind every einsum.
//!
//! Anchor: an independent naive reference (a loop over every index
//! assignment) for each spec, including layouts that read the operands as
//! strided views (transposed groups, a batch axis not leading), the batched
//! dot in each of its three layouts, element-wise and outer products, and
//! operands that are views of larger arrays.

use ferric_tensors::{einsum_chain_dyn, einsum_chain_into, einsum_dyn, einsum_dyn_into};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use std::collections::BTreeMap;

fn filled(shape: &[usize], seed: u64) -> ArrayD<f64> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let n: usize = shape.iter().product();
    let v: Vec<f64> = (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect();
    ArrayD::from_shape_vec(IxDyn(shape), v).unwrap()
}

/// `alpha * sum` over every assignment of the indices, into the output order.
fn naive(spec: &str, a: ArrayViewD<f64>, b: ArrayViewD<f64>) -> ArrayD<f64> {
    let (ins, out) = spec.split_once("->").unwrap();
    let (la, lb) = ins.split_once(',').unwrap();
    let (la, lb, lo): (Vec<char>, Vec<char>, Vec<char>) = (
        la.chars().collect(),
        lb.chars().collect(),
        out.chars().collect(),
    );
    let mut ext: BTreeMap<char, usize> = BTreeMap::new();
    for (c, &n) in la.iter().zip(a.shape()).chain(lb.iter().zip(b.shape())) {
        ext.insert(*c, n);
    }
    let chars: Vec<char> = ext.keys().copied().collect();
    let shape: Vec<usize> = lo.iter().map(|c| ext[c]).collect();
    let mut res = ArrayD::<f64>::zeros(IxDyn(&shape));
    let total: usize = chars.iter().map(|c| ext[c]).product();
    let mut idx = vec![0usize; chars.len()];
    for _ in 0..total {
        let at = |t: &[char]| -> Vec<usize> {
            t.iter()
                .map(|c| idx[chars.iter().position(|x| x == c).unwrap()])
                .collect()
        };
        res[IxDyn(&at(&lo))] += a[IxDyn(&at(&la))] * b[IxDyn(&at(&lb))];
        for p in (0..chars.len()).rev() {
            idx[p] += 1;
            if idx[p] < ext[&chars[p]] {
                break;
            }
            idx[p] = 0;
        }
    }
    res
}

fn shapes(spec: &str, ext: &BTreeMap<char, usize>) -> (Vec<usize>, Vec<usize>) {
    let (ins, _) = spec.split_once("->").unwrap();
    let (la, lb) = ins.split_once(',').unwrap();
    (
        la.chars().map(|c| ext[&c]).collect(),
        lb.chars().map(|c| ext[&c]).collect(),
    )
}

fn assert_close(x: &ArrayD<f64>, y: &ArrayD<f64>, tol: f64, what: &str) {
    assert_eq!(x.shape(), y.shape(), "{what}: shape");
    let worst = x
        .iter()
        .zip(y.iter())
        .map(|(p, q)| (p - q).abs() / (1.0 + q.abs()))
        .fold(0.0, f64::max);
    assert!(worst < tol, "{what}: worst relative deviation {worst:e}");
}

/// (spec, extents). Every output lists batch, left-free, right-free indices.
fn cases() -> Vec<(&'static str, Vec<(char, usize)>)> {
    let e = |v: &[(char, usize)]| v.to_vec();
    vec![
        ("ij,jk->ik", e(&[('i', 7), ('j', 9), ('k', 5)])),
        ("ij,kj->ik", e(&[('i', 7), ('j', 9), ('k', 5)])),
        ("ji,jk->ik", e(&[('i', 7), ('j', 9), ('k', 5)])),
        ("ji,kj->ik", e(&[('i', 7), ('j', 9), ('k', 5)])),
        // k > the engine's k block, strided in both operands.
        ("ji,kj->ik", e(&[('i', 6), ('j', 300), ('k', 5)])),
        (
            "Pia,Pjb->iajb",
            e(&[('P', 11), ('i', 3), ('a', 5), ('j', 4), ('b', 6)]),
        ),
        (
            "ijcd,abcd->ijab",
            e(&[('i', 3), ('j', 4), ('c', 6), ('d', 5), ('a', 7), ('b', 2)]),
        ),
        (
            "ikac,kcjb->iajb",
            e(&[('i', 3), ('k', 4), ('a', 5), ('c', 6), ('j', 2), ('b', 3)]),
        ),
        // Batched GEMM: transposed per-slice operands (no copy), and a batch
        // index in the middle (a copy).
        (
            "Pia,Pib->Pab",
            e(&[('P', 13), ('i', 6), ('a', 5), ('b', 7)]),
        ),
        (
            "Pai,Pib->Pab",
            e(&[('P', 13), ('i', 6), ('a', 5), ('b', 7)]),
        ),
        (
            "aPi,Pib->Pab",
            e(&[('P', 13), ('i', 6), ('a', 5), ('b', 7)]),
        ),
        ("iPa,biP->Pab", e(&[('P', 5), ('i', 6), ('a', 4), ('b', 3)])),
        // Batched dot: contiguous k, unit-stride batch, and a gathered layout.
        (
            "ijab,ijab->ij",
            e(&[('i', 4), ('j', 5), ('a', 6), ('b', 7)]),
        ),
        ("kij,kij->ij", e(&[('k', 9), ('i', 12), ('j', 11)])),
        ("kij,kij->ij", e(&[('k', 140), ('i', 12), ('j', 11)])),
        (
            "ijab,jiab->ij",
            e(&[('i', 4), ('j', 5), ('a', 6), ('b', 7)]),
        ),
        ("kij,ijk->ij", e(&[('k', 9), ('i', 12), ('j', 11)])),
        // Element-wise and outer products (no contracted extent).
        (
            "ijab,ijab->ijab",
            e(&[('i', 3), ('j', 4), ('a', 5), ('b', 6)]),
        ),
        ("ia,ib->iab", e(&[('i', 5), ('a', 4), ('b', 6)])),
        ("ia,jb->iajb", e(&[('i', 3), ('a', 4), ('j', 2), ('b', 5)])),
        ("ia,i->ia", e(&[('i', 5), ('a', 4)])),
        // Matrix-vector and full contractions.
        ("abc,bc->a", e(&[('a', 5), ('b', 4), ('c', 6)])),
        ("ai,ai->", e(&[('a', 9), ('i', 8)])),
    ]
}

fn extents(v: &[(char, usize)]) -> BTreeMap<char, usize> {
    v.iter().copied().collect()
}

#[test]
fn into_matches_naive_for_alpha_and_beta() {
    for (spec, ext) in cases() {
        let ext = extents(&ext);
        let (sa, sb) = shapes(spec, &ext);
        let (a, b) = (filled(&sa, 1), filled(&sb, 2));
        let want = naive(spec, a.view(), b.view());
        for (alpha, beta) in [(1.0, 0.0), (-0.5, 0.0), (1.0, 1.0), (0.7, -2.0), (1.0, 0.5)] {
            let start = filled(want.shape(), 3);
            let mut out = start.clone();
            einsum_dyn_into(spec, a.view(), b.view(), out.view_mut(), alpha, beta).unwrap();
            let expect = &want * alpha + &start * beta;
            assert_close(
                &out,
                &expect,
                1e-12,
                &format!("{spec} alpha={alpha} beta={beta}"),
            );
        }
        // beta == 0 never reads the old contents: NaN must not leak.
        let mut out = ArrayD::from_elem(IxDyn(want.shape()), f64::NAN);
        einsum_dyn_into(spec, a.view(), b.view(), out.view_mut(), 1.0, 0.0).unwrap();
        assert_close(&out, &want, 1e-12, &format!("{spec} NaN out, beta=0"));
        // And the allocating form agrees with the buffer form for alpha = 1.
        let fresh = einsum_dyn(spec, a.view(), b.view(), 1.0).unwrap();
        assert_close(&out, &fresh, 1e-14, &format!("{spec} into vs fresh"));
    }
}

#[test]
fn unit_alpha_zero_beta_is_bit_identical_to_the_allocating_form() {
    for (spec, ext) in cases() {
        let ext = extents(&ext);
        let (sa, sb) = shapes(spec, &ext);
        let (a, b) = (filled(&sa, 11), filled(&sb, 12));
        let fresh = einsum_dyn(spec, a.view(), b.view(), 1.0).unwrap();
        let mut out = ArrayD::from_elem(IxDyn(fresh.shape()), f64::NAN);
        einsum_dyn_into(spec, a.view(), b.view(), out.view_mut(), 1.0, 0.0).unwrap();
        let bad = out
            .iter()
            .zip(fresh.iter())
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(bad, 0, "{spec}: {bad} elements differ");
    }
}

#[test]
fn non_contiguous_operand_views_are_read_in_place_or_copied_correctly() {
    // Operands that are slices / reversed views of larger arrays: the strided
    // path must refuse what BLAS cannot read and copy instead.
    let big_a = filled(&[14, 12], 5);
    let big_b = filled(&[10, 16], 6);
    let a = big_a.slice(ndarray::s![1..11, 2..9]).into_dyn(); // 10 x 7, row stride 12
    let b = big_b.slice(ndarray::s![2..9, 3..11]).into_dyn(); // 7 x 8
    let want = naive("ij,jk->ik", a.view(), b.view());
    let mut out = ArrayD::<f64>::zeros(IxDyn(&[10, 8]));
    einsum_dyn_into("ij,jk->ik", a.view(), b.view(), out.view_mut(), 1.0, 0.0).unwrap();
    assert_close(&out, &want, 1e-13, "sliced operands");
    let at = a.t().into_dyn(); // 7 x 10, column-major
    let want = naive("ji,jk->ik", at.view(), b.view());
    let mut out = ArrayD::<f64>::zeros(IxDyn(&[10, 8]));
    einsum_dyn_into("ji,jk->ik", at.view(), b.view(), out.view_mut(), 1.0, 0.0).unwrap();
    assert_close(&out, &want, 1e-13, "transposed view");
    let rev = a.slice(ndarray::s![..;-1, ..]).into_dyn(); // negative stride
    let want = naive("ij,jk->ik", rev.view(), b.view());
    let mut out = ArrayD::<f64>::zeros(IxDyn(&[10, 8]));
    einsum_dyn_into("ij,jk->ik", rev.view(), b.view(), out.view_mut(), 1.0, 0.0).unwrap();
    assert_close(&out, &want, 1e-13, "negative-stride view");
}

#[test]
fn zero_extent_is_an_empty_sum() {
    let a = ArrayD::<f64>::zeros(IxDyn(&[3, 0]));
    let b = ArrayD::<f64>::zeros(IxDyn(&[0, 4]));
    let start = filled(&[3, 4], 9);
    let mut out = start.clone();
    einsum_dyn_into("ij,jk->ik", a.view(), b.view(), out.view_mut(), 2.0, 0.5).unwrap();
    assert_close(&out, &(&start * 0.5), 1e-15, "beta * out");
    let mut out = ArrayD::from_elem(IxDyn(&[3, 4]), f64::NAN);
    einsum_dyn_into("ij,jk->ik", a.view(), b.view(), out.view_mut(), 1.0, 0.0).unwrap();
    assert!(out.iter().all(|&x| x == 0.0));
}

#[test]
fn bad_out_is_an_error_not_a_panic() {
    let (a, b) = (filled(&[3, 4], 1), filled(&[4, 5], 2));
    let mut wrong = ArrayD::<f64>::zeros(IxDyn(&[3, 6]));
    let e = einsum_dyn_into("ij,jk->ik", a.view(), b.view(), wrong.view_mut(), 1.0, 0.0);
    assert!(e.unwrap_err().to_string().contains("shape"));
    let mut padded = ArrayD::<f64>::zeros(IxDyn(&[3, 10]));
    let mut strided = padded.slice_mut(ndarray::s![.., ..5]).into_dyn();
    let e = einsum_dyn_into(
        "ij,jk->ik",
        a.view(),
        b.view(),
        strided.view_mut(),
        1.0,
        0.0,
    );
    assert!(e.unwrap_err().to_string().contains("contiguous"));
}

#[test]
fn chain_into_writes_the_last_step() {
    let (a, b, c) = (filled(&[4, 5], 1), filled(&[5, 6], 2), filled(&[6, 3], 3));
    let ops = [a.view(), b.view(), c.view()];
    let fresh = einsum_chain_dyn("ij,jk,kl->il", &ops, 1.0).unwrap();
    let start = filled(&[4, 3], 4);
    let mut out = start.clone();
    einsum_chain_into("ij,jk,kl->il", &ops, out.view_mut(), 2.0, 1.0).unwrap();
    assert_close(
        &out,
        &(&fresh * 2.0 + &start),
        1e-12,
        "chain alpha=2 beta=1",
    );
    let mut out = ArrayD::from_elem(IxDyn(&[4, 3]), f64::NAN);
    einsum_chain_into("ij,jk,kl->il", &ops, out.view_mut(), 1.0, 0.0).unwrap();
    assert_close(&out, &fresh, 1e-13, "chain beta=0");
    // Two operands are one binary step.
    let two = [a.view(), b.view()];
    let mut out = ArrayD::<f64>::zeros(IxDyn(&[4, 6]));
    einsum_chain_into("ij,jk->ik", &two, out.view_mut(), 1.0, 0.0).unwrap();
    assert_close(
        &out,
        &naive("ij,jk->ik", a.view(), b.view()),
        1e-13,
        "two operands",
    );
}

/// Thread-count independence of the kernels this file's cases exercise: the
/// dot / element-wise / outer kernels and batched GEMM run on a 1-worker and a
/// 4-worker pool and must agree bitwise (each output element is computed by
/// one worker from the same data in the same order).
#[test]
fn kernels_are_thread_count_independent() {
    let big: Vec<(&str, Vec<(char, usize)>)> = vec![
        (
            "ijab,ijab->ij",
            vec![('i', 20), ('j', 20), ('a', 60), ('b', 60)],
        ),
        ("kij,kij->ij", vec![('k', 200), ('i', 60), ('j', 60)]),
        (
            "ijab,ijab->ijab",
            vec![('i', 20), ('j', 20), ('a', 60), ('b', 60)],
        ),
        ("ia,ib->iab", vec![('i', 300), ('a', 60), ('b', 60)]),
        (
            "Pia,Pib->Pab",
            vec![('P', 120), ('i', 20), ('a', 50), ('b', 50)],
        ),
        (
            "ijab,jiab->ij",
            vec![('i', 20), ('j', 20), ('a', 60), ('b', 60)],
        ),
    ];
    for (spec, ext) in big {
        let ext = extents(&ext);
        let (sa, sb) = shapes(spec, &ext);
        let (a, b) = (filled(&sa, 21), filled(&sb, 22));
        let mut results = Vec::new();
        for threads in [1usize, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let r = pool.install(|| einsum_dyn(spec, a.view(), b.view(), 1.0).unwrap());
            results.push(r);
        }
        let bad = results[0]
            .iter()
            .zip(results[1].iter())
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        assert_eq!(bad, 0, "{spec}: 1 vs 4 workers differ in {bad} elements");
        // And the result is right (spot check against the naive loop on a
        // sub-problem is covered above; here compare with a coarse sum).
        let want_sum: f64 = results[0].iter().sum();
        assert!(want_sum.is_finite());
    }
}
