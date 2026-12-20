//! The direct J/K walk with the segmented low-`l` kernel
//! (`ferric_integrals::seg_kernel`, `FERRIC_SEG_KERNEL`) against the in-core
//! store built from libint2's integrals.
//!
//! The kernel's integrals agree with libint2's to `1e-13 |I| + 1e-15` each
//! (`seg_kernel/tests.rs`), so a J or K element built from them differs from
//! the store's by at most `1e-13 A + 1e-15 Σ|D|`-sized terms, with
//! `A = Σ |(μν|λσ)| |D_λσ|` from the absolute-value integrals. Each element is
//! checked against `1e-12 A + 1e-13`: a dropped image, a quartet in the wrong
//! layout or a wrong VRR term moves elements by O(|X|), far above it.
//!
//! Also checked: the kernel actually ran (the walk with it is not bitwise the
//! walk without it), and the walk with it is bitwise identical across thread
//! counts.
//!
//! The builders here set the kernel per builder, never through the
//! environment variable (the test harness runs tests in parallel).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::direct_jk::{DirectJK, GcRotate};
use ferric_scf::incore_jk::IncoreEri;
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

fn setup(xyz: &str, basis_name: &str, mult: usize) -> PreparedBasis {
    let path = format!(
        "{}/../../testdata/molecules/{xyz}",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(path).unwrap();
    let mol = Molecule::parse_xyz(&text, 0, mult).unwrap();
    PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap()
}

fn store(prep: &PreparedBasis) -> IncoreEri {
    let ctx = ParallelContext::default();
    let plan = IncoreEri::plan(prep, usize::MAX / 4).unwrap();
    let charge = plan.commit().unwrap();
    IncoreEri::build(&ctx, prep, Operator::coulomb(), &plan, charge).unwrap()
}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn random_density(n: usize, seed: u64, symmetric: bool) -> Array2<f64> {
    let mut s = seed;
    let mut d = Array2::from_shape_fn((n, n), |_| lcg(&mut s));
    if symmetric {
        d = 0.5 * (&d + &d.t());
    }
    d
}

fn bits(a: &Array2<f64>) -> Vec<u64> {
    a.iter().map(|v| v.to_bits()).collect()
}

/// Every element within `1e-12 A + 1e-13` of the reference.
fn check(what: &str, x: &Array2<f64>, r: &Array2<f64>, a: &Array2<f64>) {
    let mut worst = 0.0f64;
    for ((idx, &v), &w) in x.indexed_iter().zip(r.iter()) {
        let bar = 1e-12 * a[idx] + 1e-13;
        let diff = (v - w).abs();
        assert!(
            diff <= bar,
            "{what}{idx:?}: kernel walk {v:e} vs in-core {w:e} (diff {diff:e}, bar {bar:e})"
        );
        worst = worst.max(diff / bar);
    }
    let scale = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(scale > 1e-3, "{what}: vacuous comparison ({scale:e})");
    eprintln!("{what}: worst |diff|/bar {worst:.3e}");
}

/// A builder on the unrotated walk at threshold 0, kernel on or off.
fn builder<'a>(
    ctx: &'a ParallelContext,
    prep: &'a PreparedBasis,
    bounds: &'a SchwarzBounds,
    kernel: bool,
) -> DirectJK<'a> {
    DirectJK::new(ctx, prep, bounds, 0.0, usize::MAX / 4)
        .with_gc_rotation(GcRotate::Off)
        .with_seg_kernel(kernel)
}

#[test]
fn closed_shell_walk_with_the_kernel_matches_the_incore_store() {
    for (xyz, b) in [("ch3oh.xyz", "def2-svp"), ("benzene.xyz", "def2-svp")] {
        let prep = setup(xyz, b, 1);
        let n = prep.nbasis();
        let eri = store(&prep);
        let abs = eri.abs_copy().unwrap();
        let ctx = ParallelContext::default();
        let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
        let mut on = builder(&ctx, &prep, &bounds, true);
        let mut off = builder(&ctx, &prep, &bounds, false);
        for (i, d) in [random_density(n, 31, true), random_density(n, 32, false)]
            .iter()
            .enumerate()
        {
            let z = || Array2::<f64>::zeros((n, n));
            let (mut j, mut k) = (z(), z());
            on.build(d, &mut j, &mut k).unwrap();
            let (mut j0, mut k0) = (z(), z());
            off.build(d, &mut j0, &mut k0).unwrap();
            assert!(
                bits(&j) != bits(&j0) && bits(&k) != bits(&k0),
                "{xyz}: the kernel did not run"
            );
            let (jr, kr) = eri.jk_multi(&[d], &[d]).unwrap();
            let da = d.mapv(f64::abs);
            let (ja, ka) = abs.jk_multi(&[&da], &[&da]).unwrap();
            check(&format!("{xyz} J[{i}]"), &j, &jr[0], &ja[0]);
            check(&format!("{xyz} K[{i}]"), &k, &kr[0], &ka[0]);
        }
    }
}

#[test]
fn open_shell_walk_with_the_kernel_matches_the_incore_store() {
    let prep = setup("oh.xyz", "def2-svp", 2);
    let n = prep.nbasis();
    let eri = store(&prep);
    let abs = eri.abs_copy().unwrap();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let mut djk = builder(&ctx, &prep, &bounds, true);
    let (da, db) = (random_density(n, 41, true), random_density(n, 42, false));
    let dt = &da + &db;
    let z = || Array2::<f64>::zeros((n, n));
    let (mut j, mut ka, mut kb) = (z(), z(), z());
    djk.build_uhf(&dt, &da, &db, &mut j, &mut ka, &mut kb)
        .unwrap();
    let (jr, kr) = eri.spin_jk([&da, &db], true).unwrap();
    let kr = kr.unwrap();
    let (aa, ab) = (da.mapv(f64::abs), db.mapv(f64::abs));
    let (ja, kabs) = abs.spin_jk([&aa, &ab], true).unwrap();
    let kabs = kabs.unwrap();
    check("OH J", &j, &jr, &ja);
    check("OH K_a", &ka, &kr[0], &kabs[0]);
    check("OH K_b", &kb, &kr[1], &kabs[1]);
}

#[test]
fn walk_with_the_kernel_is_bitwise_identical_across_thread_counts() {
    let prep = setup("ch3oh.xyz", "def2-svp", 1);
    let n = prep.nbasis();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &prep).unwrap();
    let d = random_density(n, 51, true);
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = ParallelContext::default();
                let mut djk = DirectJK::new(&ctx, &prep, &bounds, 1e-12, usize::MAX / 4)
                    .with_gc_rotation(GcRotate::Off)
                    .with_seg_kernel(true);
                let z = || Array2::<f64>::zeros((n, n));
                let (mut j, mut k) = (z(), z());
                djk.build(&d, &mut j, &mut k).unwrap();
                [bits(&j), bits(&k)].concat()
            })
    };
    let one = run(1);
    for t in [2, 3, 4] {
        assert!(run(t) == one, "{t} threads differ from 1");
    }
}
