//! COSX on contraction-rotated kernel shells (`CosxConfig::gc_rotation`;
//! `cosx_k.rs` module doc, "Contraction rotation").
//!
//! With `χ = T χ'` the kernel's blocks obey `A^g = T A'^g Tᵀ`, so
//! `G = A F = T (A' (Tᵀ F))` EXACTLY: the builder transforms `F` forward,
//! runs the md3c1e kernel on the rotated shells and transforms `G` back.
//! Everything outside the kernel (grid values, masks, `Ktilde`, the fit)
//! stays on the parent AOs. Anchors:
//!
//! 1. unscreened, the rotated K equals the parent K to round-off (the
//!    construction anchor; a wrong `T`, a one-sided or skipped transform is
//!    O(1e-2..1) off);
//! 2. a basis nothing rotates in (def2-SVP) is the parent build bit for bit;
//! 3. with the production screens, the rotated K stays within the screen's
//!    own bar (1e-6) of the unscreened K, as the parent build does: the
//!    rotated screen runs at `COSX_ROT_SCREEN_FACTOR · t / ||T||_inf`;
//! 4. the rotated K is bitwise independent of the pool size.

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_scf::cosx_k::{CosxConfig, CosxK, CosxTimings};
use ferric_scf::direct_jk::GcRotate;
use ferric_scf::fock::KBuilder;
use ndarray::Array2;

const WATER: &str = "3
water
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
";

fn testdata(rel: &str) -> String {
    format!("{}/../../{rel}", env!("CARGO_MANIFEST_DIR"))
}

fn butane() -> Molecule {
    Molecule::load_xyz(&testdata("testdata/molecules/alkane_4.xyz")).expect("alkane_4.xyz")
}

fn water() -> Molecule {
    Molecule::parse_xyz(WATER, 0, 1).expect("water")
}

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    max_abs(&(a - b))
}

/// A deterministic, symmetric, density-like matrix: a projector onto `nocc`
/// orthonormalized random vectors in the AO metric is not needed — K is
/// linear in D, so any symmetric D with a realistic decay exercises every
/// path. `D_ij = 2 Σ_k c_ik c_jk` with smooth pseudo-random `c`.
fn density(n: usize, nocc: usize) -> Array2<f64> {
    let c = Array2::from_shape_fn((n, nocc), |(i, k)| {
        let x = (i * 7 + k * 13) as f64;
        (x * 0.37).sin() * (-((i as f64 - (k * n / nocc.max(1)) as f64).abs()) / 25.0).exp()
    });
    c.dot(&c.t()) * 2.0
}

fn cfg(rot: GcRotate, screened: bool) -> CosxConfig {
    let d = CosxConfig::default();
    CosxConfig {
        gc_rotation: Some(rot),
        final_grid: None,
        screen_thresh: if screened { d.screen_thresh } else { None },
        ..d
    }
}

fn build(mol: &Molecule, basis: &str, c: CosxConfig) -> (Array2<f64>, CosxTimings) {
    let bs = bundled(basis).expect("basis");
    let prep = PreparedBasis::new(mol, &bs).expect("prep");
    let ctx = ParallelContext::default();
    let n = prep.nbasis();
    let d = density(n, (mol.nelec() / 2) as usize);
    let mut kb = CosxK::new(&ctx, mol, &prep, c, usize::MAX).expect("CosxK::new");
    let mut k = Array2::zeros((n, n));
    kb.build(&d, &mut k).expect("build");
    (k, *kb.last_timings())
}

/// Anchor 1: unscreened, rotated == parent to round-off, both rotation
/// levels; and the rotation is live (columns were rotated).
#[test]
fn rotated_kernel_matches_parent_unscreened() {
    for (mol, label) in [(water(), "water"), (butane(), "butane")] {
        let (k0, t0) = build(&mol, "cc-pvdz", cfg(GcRotate::Off, false));
        assert_eq!(t0.gc_rotated_columns, 0, "{label}: Off must not rotate");
        let scale = max_abs(&k0).max(1.0);
        for rot in [GcRotate::Auto, GcRotate::Rot1] {
            let (k1, t1) = build(&mol, "cc-pvdz", cfg(rot, false));
            assert!(
                t1.gc_rotated_columns > 0,
                "{label}/{rot}: cc-pVDZ has generally contracted columns; nothing rotated"
            );
            let d = max_abs_diff(&k1, &k0);
            println!(
                "{label}/cc-pVDZ unscreened {rot}: max|K_rot - K| = {d:.3e} (max|K| {scale:.3e}, {} columns)",
                t1.gc_rotated_columns
            );
            assert!(d <= 1e-11 * scale, "{label}/{rot}: rotated K off by {d:e}");
        }
    }
}

/// Anchor 2: nothing rotates in a segmented basis: bit for bit.
#[test]
fn segmented_basis_is_the_parent_build_bitwise() {
    let mol = butane();
    let (k0, _) = build(&mol, "def2-svp", cfg(GcRotate::Off, true));
    let (k1, t1) = build(&mol, "def2-svp", cfg(GcRotate::Auto, true));
    assert_eq!(t1.gc_rotated_columns, 0);
    assert!(k0 == k1, "def2-SVP: max diff {:e}", max_abs_diff(&k0, &k1));
}

/// Anchor 3: the production screens on rotated shells keep K at least as
/// close to the unscreened K as on the parent shells, below the screen's
/// 1e-6 bar (`COSX_DEFAULT_SCREEN_THRESH`'s doc).
#[test]
fn rotated_screen_error_stays_below_the_screen_bar() {
    let mol = butane();
    let (k_ref, _) = build(&mol, "cc-pvdz", cfg(GcRotate::Off, false));
    let (k_off, t_off) = build(&mol, "cc-pvdz", cfg(GcRotate::Off, true));
    let (k_rot, t_rot) = build(&mol, "cc-pvdz", cfg(GcRotate::Auto, true));
    let (e_off, e_rot) = (max_abs_diff(&k_off, &k_ref), max_abs_diff(&k_rot, &k_ref));
    println!(
        "butane/cc-pVDZ screened: parent err {e_off:.3e} (kept {}), rotated err {e_rot:.3e} (kept {}), \
         rotated vs parent {:.3e}",
        t_off.pairs_kept,
        t_rot.pairs_kept,
        max_abs_diff(&k_rot, &k_off)
    );
    assert!(
        e_off < 1e-6 && e_rot < 1e-6,
        "screen error above 1e-6: {e_off:e} / {e_rot:e}"
    );
    // The calibration claim of `COSX_ROT_SCREEN_FACTOR`: no looser than the
    // parent screen (at factor 1 the rotated error was 4.6e-7 here).
    assert!(
        e_rot <= e_off,
        "rotated screen looser than the parent: {e_rot:e} > {e_off:e}"
    );
}

/// Anchor 4: the rotated build is bitwise independent of the pool size.
#[test]
fn rotated_k_is_bitwise_independent_of_the_pool() {
    let mol = water();
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let (k1, _) = one.install(|| build(&mol, "cc-pvdz", cfg(GcRotate::Auto, true)));
    let (k4, _) = four.install(|| build(&mol, "cc-pvdz", cfg(GcRotate::Auto, true)));
    assert!(
        k1 == k4,
        "pool size moved K by {:e}",
        max_abs_diff(&k1, &k4)
    );
}

/// SCF: RIJCOSX RHF (default COSX config, SCF grid only, pair screen off so
/// the rotation is exact) with the rotated kernel against the parent one:
/// same iteration count, energies within 1e-10 Ha (water/cc-pVDZ;
/// benzene/cc-pVDZ with `COSX_ROT_BENZENE=1`). With the production screen
/// the two keep different pair sets and agree only to the screen's level
/// (benzene: 2.9e-8 Ha, same 9 iterations; anchor 3 bounds that in K).
#[test]
fn rotated_scf_energy_and_iterations_match_parent() {
    use ferric_integrals::operator::Operator;
    use ferric_scf::options::KBuilderKind;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::screening::SchwarzBounds;
    let mut systems = vec![("water", water())];
    if std::env::var("COSX_ROT_BENZENE").is_ok() {
        systems.push((
            "benzene",
            Molecule::load_xyz(&testdata("testdata/molecules/benzene.xyz")).expect("benzene"),
        ));
    }
    for (label, mol) in systems {
        let bs = bundled("cc-pvdz").expect("basis");
        let prep = PreparedBasis::new(&mol, &bs).expect("prep");
        let op = Operator::coulomb();
        let run = |rot: GcRotate| {
            let bounds = SchwarzBounds::compute(op, &prep).expect("schwarz");
            let mut c = RhfConfig::default()
                .with_k_builder(KBuilderKind::Cosx)
                .with_cosx(cfg(rot, false));
            c.df_j_aux = Some("def2-universal-jkfit".into());
            solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &c).expect("rhf")
        };
        let (off, rot) = (run(GcRotate::Off), run(GcRotate::Auto));
        assert!(off.converged && rot.converged);
        let de = rot.energy - off.energy;
        println!(
            "{label}/cc-pVDZ RIJCOSX: parent E={:.12} ({} it), rotated E={:.12} ({} it), dE={de:+.3e}",
            off.energy, off.iterations, rot.energy, rot.iterations
        );
        assert_eq!(
            off.iterations, rot.iterations,
            "{label}: iteration count moved"
        );
        assert!(
            de.abs() <= 1e-10,
            "{label}: rotated energy off by {de:e} Ha"
        );
    }
}

/// The rotated kernel's screen runs at `COSX_ROT_SCREEN_FACTOR · t /
/// ||T||_inf`, `||T||_inf` from
/// the rotation's own rows (independently recomputed here), and the parent
/// kernel at `t` exactly.
#[test]
fn rotated_screen_threshold_is_divided_by_the_transform_norm() {
    use ferric_integrals::contraction_rotation::{RotatedBasis, RotationLevel};
    let mol = water();
    let bs = bundled("cc-pvdz").expect("basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    let ctx = ParallelContext::default();
    let t = CosxConfig::default()
        .screen_thresh
        .expect("screened by default");
    let r = RotatedBasis::detect_prepared(&prep, RotationLevel::Ogc)
        .expect("detect")
        .expect("cc-pVDZ rotates");
    let amp = (0..prep.nshells())
        .map(|k| r.row(k).iter().map(|(_, x)| x.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    assert!(amp > 1.0, "||T||_inf = {amp}: nothing to divide");
    let kb = CosxK::new(&ctx, &mol, &prep, cfg(GcRotate::Auto, true), usize::MAX).unwrap();
    assert_eq!(
        kb.kernel_screen_thresh(),
        Some(t * (ferric_scf::cosx_k::COSX_ROT_SCREEN_FACTOR / amp))
    );
    let kb = CosxK::new(&ctx, &mol, &prep, cfg(GcRotate::Off, true), usize::MAX).unwrap();
    assert_eq!(kb.kernel_screen_thresh(), Some(t));
}

/// The pair screen's Hölder bound on the ROTATED shells must dominate the
/// rotated kernel's blocks, `max_block |A'^g| <= estimate(s1, s2, r)`, at
/// every probe (nuclei, 1e-4 Bohr off them, a lattice through the box). The
/// rotated contractions are raw (libint renormalizes them), so the bound has
/// to be built on the renormalized coefficients the kernel uses
/// (`PairBounds::build_renormalized`); the plain build's count is printed as
/// the contrast (its rotated contractions with `s(c) < 1` underestimate).
#[test]
fn rotated_pair_bounds_dominate_the_rotated_blocks() {
    use ferric_integrals::contraction_rotation::{RotatedBasis, RotationLevel};
    use ferric_integrals::cosx_a::{CosxScreen, PairBounds};
    use ferric_integrals::md3c1e::Md3c1e;
    let mol = butane();
    let bs = bundled("cc-pvdz").expect("basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    let r = RotatedBasis::detect_prepared(&prep, RotationLevel::Ogc)
        .expect("detect")
        .expect("cc-pVDZ rotates");
    let kern = Md3c1e::new_renormalized(&r.prep).expect("kernel");
    let good = PairBounds::build_renormalized(&r.prep).expect("bounds");
    let raw = PairBounds::build(&r.prep).expect("raw bounds");
    let mut pts = Vec::new();
    for a in &mol.atoms {
        pts.push([a.x, a.y, a.zpos]);
        pts.push([a.x + 1e-4, a.y, a.zpos]);
    }
    let (lo, hi) = mol
        .atoms
        .iter()
        .fold(([f64::MAX; 3], [f64::MIN; 3]), |(lo, hi), a| {
            let c = [a.x, a.y, a.zpos];
            (
                std::array::from_fn(|k| lo[k].min(c[k] - 2.0)),
                std::array::from_fn(|k| hi[k].max(c[k] + 2.0)),
            )
        });
    for i in 0..6 {
        for j in 0..4 {
            for k in 0..4 {
                let f = [i as f64 / 5.0, j as f64 / 3.0, k as f64 / 3.0];
                pts.push(std::array::from_fn(|d| lo[d] + f[d] * (hi[d] - lo[d])));
            }
        }
    }
    let nsh = r.prep.nshells();
    let mut scr = kern.scratch();
    let (mut bad_good, mut bad_raw, mut worst) = (0usize, 0usize, 0.0_f64);
    for chunk in pts.chunks(16) {
        let batch = kern
            .a_matrices(chunk, None, CosxScreen::none(), &mut scr)
            .expect("A'");
        for (g, p) in chunk.iter().enumerate() {
            for s1 in 0..nsh {
                for s2 in 0..=s1 {
                    let (o1, n1) = (kern.shell_offset(s1), kern.shell_dim(s1));
                    let (o2, n2) = (kern.shell_offset(s2), kern.shell_dim(s2));
                    let mut t = 0.0_f64;
                    for a in 0..n1 {
                        for b in 0..n2 {
                            t = t.max(batch.a[(g, o1 + a, o2 + b)].abs());
                        }
                    }
                    let e = good.estimate(s1, s2, p);
                    bad_good += usize::from(t > e);
                    bad_raw += usize::from(t > raw.estimate(s1, s2, p));
                    if t > 1e-12 {
                        worst = worst.max(t / e);
                    }
                }
            }
        }
    }
    println!(
        "rotated butane/cc-pVDZ, {} probes: violations renormalized {bad_good}, raw {bad_raw}; \
         max true/bound {worst:.3e}",
        pts.len()
    );
    assert!(worst > 1e-2, "bound vacuous or nothing probed: {worst:e}");
    assert_eq!(bad_good, 0, "renormalized rotated bound underestimates");
}

/// Calibration sweep (printed, not asserted): the screened K error against
/// the unscreened K for the parent shells at the default threshold and the
/// rotated shells at the default and tighter thresholds (butane/cc-pVDZ,
/// alkane_6 with `COSX_ROT_SWEEP_HEXANE=1`).
#[test]
#[ignore = "calibration sweep; prints the table the rotated screen threshold is chosen from"]
fn rotated_screen_threshold_sweep() {
    let t = CosxConfig::default().screen_thresh.expect("screened");
    let mut mols = vec![("butane", butane())];
    if std::env::var("COSX_ROT_SWEEP_HEXANE").is_ok() {
        mols.push((
            "hexane",
            Molecule::load_xyz(&testdata("testdata/molecules/alkane_6.xyz")).expect("alkane_6"),
        ));
    }
    for (label, mol) in mols {
        let (k_ref, _) = build(&mol, "cc-pvdz", cfg(GcRotate::Off, false));
        let (k_off, t_off) = build(&mol, "cc-pvdz", cfg(GcRotate::Off, true));
        println!(
            "{label} parent t={t:.0e}: err {:.3e} kept {}",
            max_abs_diff(&k_off, &k_ref),
            t_off.pairs_kept
        );
        for f in [1.0, 0.3, 0.1, 0.03, 0.01] {
            let mut c = cfg(GcRotate::Auto, true);
            c.screen_thresh = Some(t * f);
            let (k, tm) = build(&mol, "cc-pvdz", c);
            println!(
                "{label} rotated t={:.1e}: err {:.3e} kept {}",
                t * f,
                max_abs_diff(&k, &k_ref),
                tm.pairs_kept
            );
        }
    }
}
