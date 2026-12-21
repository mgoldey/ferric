//! `CosxConfig::spatial_blocks`: the exchange grid reordered into compact
//! blocks is the same quadrature. K against the atom-ordered, unscreened,
//! dense build of the same grid, which never sees the reordering.

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::cosx_k::{final_pass_delta, CosxConfig, CosxHalfTransform, CosxK};
use ferric_scf::fock::KBuilder;
use ferric_scf::rhf::{build_jk, solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;

fn max_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    (a - b).iter().fold(0.0_f64, |m, v| m.max(v.abs()))
}

/// `(K, grid points in the builder's order, kept pair-points)`.
fn build(
    (mol, prep): (&Molecule, &PreparedBasis),
    cfg: CosxConfig,
    d: &Array2<f64>,
) -> (Array2<f64>, Vec<[f64; 3]>, usize) {
    let ctx = ParallelContext::default();
    let mut ck = CosxK::new(&ctx, mol, prep, cfg, usize::MAX).unwrap();
    let mut k = Array2::zeros(d.dim());
    ck.build(d, &mut k).unwrap();
    let kept = ck.last_timings().pairs_kept;
    (k, ck.grid_points().to_vec(), kept)
}

fn sorted_bits(p: &[[f64; 3]]) -> Vec<[u64; 3]> {
    let mut v: Vec<[u64; 3]> = p.iter().map(|x| x.map(f64::to_bits)).collect();
    v.sort_unstable();
    v
}

#[test]
fn reordered_grid_gives_the_same_exchange() {
    let mol = Molecule::load_xyz("../../testdata/molecules/alkane_4.xyz").unwrap();
    let prep = PreparedBasis::new(&mol, &bundled("def2-svp").unwrap()).unwrap();
    let ctx = ParallelContext::default();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let scf = solve_rhf(&ctx, &mol, &prep, op, &bounds, &RhfConfig::default()).unwrap();
    assert!(scf.converged);
    let d = scf.density_total.clone();
    let n = prep.nbasis();
    let (mut j, mut k_exact) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
    build_jk(&ctx, &prep, &bounds, 1e-14, &d, &mut j, &mut k_exact).unwrap();
    let sys = (&mol, &prep);

    let flat = CosxConfig::flat_reference();
    let tight = CosxConfig {
        screen_thresh: None,
        half_transform: CosxHalfTransform::Dense,
        ..flat.clone()
    };
    let compact = |c: &CosxConfig| CosxConfig {
        spatial_blocks: true,
        ..c.clone()
    };

    // Off by default, and the grid is only permuted.
    assert!(!CosxConfig::default().spatial_blocks);
    let (k_ref, p_atom, _) = build(sys, tight.clone(), &d);
    let (k_tight, p_compact, _) = build(sys, compact(&tight), &d);
    assert!(p_atom != p_compact, "the order did not change");
    assert_eq!(sorted_bits(&p_atom), sorted_bits(&p_compact));

    // Without screens nothing but the summation order differs. A weight left
    // behind in atom order would show at the size of K itself.
    let scale = k_ref.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let round = max_diff(&k_tight, &k_ref);
    assert!(round < 1e-10 * scale.max(1.0), "unscreened: {round:e}");

    // With the default screens: within the screening bar of
    // `cosx_k_anchors.rs`, far below the grid's own error.
    let grid_err = max_diff(&k_ref, &k_exact);
    let (k_atom, _, kept_atom) = build(sys, flat.clone(), &d);
    let (k_scr, _, kept_compact) = build(sys, compact(&flat), &d);
    let (e_atom, e_scr) = (max_diff(&k_atom, &k_ref), max_diff(&k_scr, &k_ref));
    eprintln!(
        "grid error {grid_err:.3e}; screen error atom order {e_atom:.3e}, compact {e_scr:.3e}; \
         kept pair-points {kept_atom} -> {kept_compact}"
    );
    assert!(e_scr > 0.0, "the screens dropped nothing");
    assert!(e_scr < 1e-6 && e_scr < 0.1 * grid_err);

    // The order and K do not depend on the pool.
    let in_pool = |t: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build()
            .unwrap()
            .install(|| build(sys, compact(&flat), &d))
    };
    let (one, four) = (in_pool(1), in_pool(4));
    assert!(one.1 == four.1 && one.1 == p_compact);
    assert!(one.0 == four.0, "K depends on the thread count");

    // The final pass builds its grid from the same config: on the SCF grid it
    // repeats the compact K exactly, and not the atom-ordered one.
    let cfg = compact(&flat);
    let pass = |k: &Array2<f64>| {
        final_pass_delta(
            &ctx,
            &mol,
            &prep,
            &cfg,
            &cfg.grid,
            usize::MAX,
            &[(&d, k, 1.0)],
        )
        .unwrap()
        .0
    };
    assert_eq!(pass(&k_scr), 0.0);
    assert!(pass(&k_atom) != 0.0);
}
