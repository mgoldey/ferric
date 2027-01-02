//! The KS analytic gradient differentiates the grid the SCF ran on (#428).
//!
//! `restricted_scf_gradient` / `unrestricted_scf_gradient` /
//! `restricted_open_scf_gradient` used to build the XC grid with
//! `AtomicGridConfig::default()` whatever `config.dft_grid` said, so a SCF on a
//! non-default (or pruned) grid was paired with the gradient of a different
//! surface. Each case here compares the production gradient entry point with a
//! central finite difference of the converged energy on the SAME grid.
//!
//! Bar derivation. `default_grid_floor_*` measures the FD floor of this harness
//! (step 1e-3 Bohr, SCF converged to 1e-11 Ha) on the default grid, where the
//! old code was already right: agreement is 0.9e-7..1.4e-7 Ha/Bohr, so
//! `BAR = 3e-7` is ~2x the floor. The non-default rows must meet the same bar. The second
//! assertion of `check` differentiates the default grid whatever the SCF ran on
//! and requires that pairing to miss by >= 10x the bar, so the anchor can
//! discriminate. The plain `ks_gradient_{closed,uks,roks}` take the grid from
//! the SCF result: `gradients` requires them to equal the production gradient.
// RI-J pinned to the f64 tensor (`ri_j_precision: Some(F64)` in every config
// here): these tests validate f64 implementation code against finite
// differences, another tier or f64 reference values at bars below the f32
// default's effect (its energy shift is ~1e-6 Ha, and its energy surface jitters
// by ~1e-7..1e-6 Ha between nearby geometries; site/src/reference/scf-options.md, "RI-J
// tensor precision").

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_dft::grid::AtomicGridConfig;
use ferric_dft::prune::PruneScheme;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::gradient::{
    restricted_open_scf_gradient, restricted_scf_gradient, unrestricted_scf_gradient,
};
use ferric_scf::ks_gradient::{
    ks_gradient_closed, ks_gradient_closed_with_exchange_on_grids, ks_gradient_roks,
    ks_gradient_roks_with_exchange_on_grids, ks_gradient_uks,
    ks_gradient_uks_with_exchange_on_grids, KsGradGrids,
};
use ferric_scf::optimize::{optimize_geometry, OptimizeConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ndarray::Array2;

const BAR: f64 = 3e-7;
const STEP: f64 = 1e-3;
const BASIS: &str = "6-31g";

const WATER: &str = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
const NH2: &str = "3\n\nN 0.0 0.0 0.1289\nH 0.0 0.8033 -0.5157\nH 0.0 -0.8033 -0.5157\n";

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Rks,
    Uks,
    Roks,
}

fn config(xc: &str, grid: Option<AtomicGridConfig>) -> RhfConfig {
    let mut c = RhfConfig::default()
        .with_ri_j_precision(ferric_scf::df_j::RiJPrecision::F64)
        .with_xc(xc)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-8)
        .with_max_iter(200);
    c.dft_grid = grid;
    c
}

fn energy(kind: Kind, mol: &Molecule, cfg: &RhfConfig) -> f64 {
    let bs = basis::bundled(BASIS).unwrap();
    let prep = PreparedBasis::new(mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    match kind {
        Kind::Rks => {
            solve_rhf(&ctx, mol, &prep, op, &bounds, cfg)
                .unwrap()
                .energy
        }
        Kind::Uks => solve_uhf(&ctx, mol, &prep, &bounds, cfg).unwrap().energy,
        Kind::Roks => {
            solve_rohf(&ctx, mol, &prep, op, &bounds, cfg)
                .unwrap()
                .energy
        }
    }
}

/// (production gradient, gradient on the default grid) at `mol`.
///
/// The plain `ks_gradient_*` entry point is given no grid and must return the
/// production gradient: it reads the grid from the SCF result.
fn gradients(kind: Kind, mol: &Molecule, xc: &str, cfg: &RhfConfig) -> (Array2<f64>, Array2<f64>) {
    let bs = basis::bundled(BASIS).unwrap();
    let prep = PreparedBasis::new(mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ParallelContext::default();
    let grids = KsGradGrids::default();
    macro_rules! three {
        ($r:expr, $production:ident, $plain:ident, $on_grids:ident) => {{
            let r = $r.unwrap();
            (
                $production(mol, &prep, &bs, op, &bounds, cfg, &r).unwrap(),
                $plain(mol, &prep, &bs, op, &bounds, xc, &r, None).unwrap(),
                $on_grids(mol, &prep, &bs, op, &bounds, xc, &r, None, None, &grids).unwrap(),
            )
        }};
    }
    let (production, plain, default) = match kind {
        Kind::Rks => three!(
            solve_rhf(&ctx, mol, &prep, op, &bounds, cfg),
            restricted_scf_gradient,
            ks_gradient_closed,
            ks_gradient_closed_with_exchange_on_grids
        ),
        Kind::Uks => three!(
            solve_uhf(&ctx, mol, &prep, &bounds, cfg),
            unrestricted_scf_gradient,
            ks_gradient_uks,
            ks_gradient_uks_with_exchange_on_grids
        ),
        Kind::Roks => three!(
            solve_rohf(&ctx, mol, &prep, op, &bounds, cfg),
            restricted_open_scf_gradient,
            ks_gradient_roks,
            ks_gradient_roks_with_exchange_on_grids
        ),
    };
    let off = (&production - &plain)
        .iter()
        .fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(
        off < 1e-11,
        "the plain entry point is {off:.3e} from the gradient of the SCF's grid"
    );
    (production, default)
}

/// (max|production - FD|, max|default-grid gradient - FD|) over all coordinates.
fn residuals(
    kind: Kind,
    xyz: &str,
    mult: usize,
    xc: &str,
    grid: Option<AtomicGridConfig>,
) -> (f64, f64) {
    residuals_cfg(kind, xyz, mult, xc, config(xc, grid))
}

fn residuals_cfg(kind: Kind, xyz: &str, mult: usize, xc: &str, cfg: RhfConfig) -> (f64, f64) {
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let (g, g_plain) = gradients(kind, &mol, xc, &cfg);
    let mut worst = 0.0f64;
    let mut worst_plain = 0.0f64;
    for a in 0..mol.atoms.len() {
        for c in 0..3 {
            let mut e = [0.0f64; 2];
            for (i, sgn) in [1.0, -1.0].into_iter().enumerate() {
                let mut m = mol.clone();
                match c {
                    0 => m.atoms[a].x += sgn * STEP,
                    1 => m.atoms[a].y += sgn * STEP,
                    _ => m.atoms[a].zpos += sgn * STEP,
                }
                e[i] = energy(kind, &m, &cfg);
            }
            let fd = (e[0] - e[1]) / (2.0 * STEP);
            worst = worst.max((g[(a, c)] - fd).abs());
            worst_plain = worst_plain.max((g_plain[(a, c)] - fd).abs());
        }
    }
    (worst, worst_plain)
}

fn flat() -> Option<AtomicGridConfig> {
    Some(AtomicGridConfig {
        n_radial: 40,
        n_angular: 194,
        prune: None,
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    })
}

/// Aggressive pruning (ORCA GridX / PySCF `sgx_prune` regions) on a coarse
/// radial grid, chosen so that the pruned and flat energies differ enough for
/// a gradient that ignored `prune` to be visible above the FD floor (see
/// `prune_sensitivity`, required >= 5x BAR: pruning moves this gradient by at most ~2.6e-6 (8.8x BAR) over the grids tried, so the discrimination is real but under 10x).
fn pruned() -> Option<AtomicGridConfig> {
    Some(AtomicGridConfig {
        n_radial: 20,
        n_angular: 194,
        prune: Some(PruneScheme::Sgx),
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    })
}

fn pruned_nwchem() -> Option<AtomicGridConfig> {
    Some(AtomicGridConfig {
        n_radial: 30,
        n_angular: 194,
        prune: Some(PruneScheme::NwchemLike),
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    })
}

/// max |g(pruned) - g(same grid, prune = None)|: what a gradient that dropped
/// `prune` would be off by. `check` requires >= 5x the bar (the best reachable
/// here is ~8.8x; see `pruned()`), or the pruned rows cannot tell "honours
/// prune" from "ignores prune".
fn prune_sensitivity(kind: Kind, xyz: &str, mult: usize, xc: &str, grid: AtomicGridConfig) -> f64 {
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let mut flat_twin = grid.clone();
    flat_twin.prune = None;
    let (gp, _) = gradients(kind, &mol, xc, &config(xc, Some(grid)));
    let (gf, _) = gradients(kind, &mol, xc, &config(xc, Some(flat_twin)));
    gp.iter()
        .zip(gf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

fn check(
    label: &str,
    kind: Kind,
    xyz: &str,
    mult: usize,
    xc: &str,
    grid: Option<AtomicGridConfig>,
) {
    let pruned_cfg = grid.clone().filter(|g| g.prune.is_some());
    let (res, plain) = residuals(kind, xyz, mult, xc, grid);
    if let Some(g) = pruned_cfg {
        // NwchemLike changes the energy by ~1e-10 Ha by design, so a gradient
        // that ignored it is invisible at FD precision; that row is a
        // consistency check only. Sgx is aggressive enough to discriminate.
        let discriminates = g.prune == Some(PruneScheme::Sgx);
        let sens = prune_sensitivity(kind, xyz, mult, xc, g);
        eprintln!("{label}: prune sensitivity {sens:.3e}");
        if discriminates {
            assert!(
                sens >= 5.0 * BAR,
                "{label}: prune sensitivity {sens:.3e} too small"
            );
        }
    }
    eprintln!("{label}: production-vs-FD {res:.3e}  default-grid-gradient-vs-FD {plain:.3e}");
    assert!(res < BAR, "{label}: analytic vs FD {res:.3e} >= {BAR:.0e}");
    assert!(
        plain >= 10.0 * BAR,
        "{label}: the pre-fix pairing (default-grid gradient, SCF on another grid) only \
         misses by {plain:.3e}; the anchor cannot discriminate"
    );
}

#[test]
fn default_grid_floor_rks_lda() {
    let (res, plain) = residuals(Kind::Rks, WATER, 1, "LDA", None);
    eprintln!("default grid RKS/LDA: {res:.3e} (plain {plain:.3e})");
    assert!(res < BAR && plain < BAR);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn default_grid_floor_uks_pbe() {
    let (res, plain) = residuals(Kind::Uks, NH2, 2, "PBE", None);
    eprintln!("default grid UKS/PBE: {res:.3e} (plain {plain:.3e})");
    assert!(res < BAR && plain < BAR);
}

#[test]
fn rks_lda_non_default_grid() {
    check("RKS LDA flat 40x194", Kind::Rks, WATER, 1, "LDA", flat());
}

#[test]
fn rks_pbe_non_default_grid() {
    check("RKS PBE flat 40x194", Kind::Rks, WATER, 1, "PBE", flat());
}

#[test]
fn rks_pbe_pruned_grid() {
    check(
        "RKS PBE pruned sgx 20x194",
        Kind::Rks,
        WATER,
        1,
        "PBE",
        pruned(),
    );
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_pbe_non_default_grid() {
    check("UKS PBE flat 40x194", Kind::Uks, NH2, 2, "PBE", flat());
}

#[test]
fn uks_pbe_pruned_grid() {
    check(
        "UKS PBE pruned sgx 20x194",
        Kind::Uks,
        NH2,
        2,
        "PBE",
        pruned(),
    );
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_pbe_non_default_grid() {
    check("ROKS PBE flat 40x194", Kind::Roks, NH2, 2, "PBE", flat());
}

#[test]
fn roks_pbe_pruned_grid() {
    check(
        "ROKS PBE pruned sgx 20x194",
        Kind::Roks,
        NH2,
        2,
        "PBE",
        pruned(),
    );
}

#[test]
fn rks_pbe_pruned_nwchem_grid() {
    check(
        "RKS PBE pruned nwchem 30x194",
        Kind::Rks,
        WATER,
        1,
        "PBE",
        pruned_nwchem(),
    );
}

// NOT covered here: the VV10 nonlocal gradient takes `nlc_grid` (threaded the
// same way) but carries no Becke weight-response term by design, so on a
// coarse NLC grid it misses FD of its own energy by ~1e-5 Ha/Bohr whatever
// grid it is given (measured 9e-6 on water / wB97X-V at 30x50): FD cannot
// discriminate a hard-coded 50x50 from the configured grid at that floor.

/// End to end: an optimization on a non-default grid stops at a stationary
/// point of THAT grid's energy. Pre-fix it converged on the default-grid
/// gradient, leaving a true residual gradient of the size of the miss
/// (~3e-4 Ha/Bohr on this system, see `rks_lda_non_default_grid`).
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn optimize_stops_at_a_stationary_point_of_the_scf_grid() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let cfg = config("LDA", flat());
    let opt = OptimizeConfig {
        g_max_thresh: 2e-6,
        g_rms_thresh: 1e-6,
        e_conv: 1e-10,
        ..Default::default()
    };
    let r = optimize_geometry(
        &ParallelContext::default(),
        &mol,
        BASIS,
        Operator::coulomb(),
        &cfg,
        &opt,
    )
    .unwrap();
    assert!(r.converged, "optimization did not converge");
    let mut worst = 0.0f64;
    for a in 0..r.mol.atoms.len() {
        for c in 0..3 {
            let mut e = [0.0f64; 2];
            for (i, sgn) in [1.0, -1.0].into_iter().enumerate() {
                let mut m = r.mol.clone();
                match c {
                    0 => m.atoms[a].x += sgn * STEP,
                    1 => m.atoms[a].y += sgn * STEP,
                    _ => m.atoms[a].zpos += sgn * STEP,
                }
                e[i] = energy(Kind::Rks, &m, &cfg);
            }
            worst = worst.max(((e[0] - e[1]) / (2.0 * STEP)).abs());
        }
    }
    eprintln!("max |FD gradient of the SCF-grid energy| at the optimum: {worst:.3e}");
    assert!(worst < 2e-5, "not stationary on the SCF grid: {worst:.3e}");
}

/// Non-FD guard that `nlc_grid` reaches the VV10 gradient. FD cannot
/// discriminate (the VV10 term has no Becke weight response, so it sits on a
/// ~1e-5 plateau), so compare two evaluations of the SAME converged SCF result
/// with a 30x50 and a 50x50 nonlocal grid: they must differ.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn nlc_grid_reaches_the_vv10_gradient() {
    use ferric_scf::ks_gradient::{ks_gradient_closed_with_exchange_on_grids, KsGradGrids};
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let bs = basis::bundled(BASIS).unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = config("wB97X-V", None);
    let r = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg).unwrap();
    let grad = |nlc: AtomicGridConfig| {
        let grids = KsGradGrids {
            nlc,
            ..KsGradGrids::default()
        };
        ks_gradient_closed_with_exchange_on_grids(
            &mol, &prep, &bs, op, &bounds, "wB97X-V", &r, None, None, &grids,
        )
        .unwrap()
    };
    let coarse = grad(AtomicGridConfig {
        n_radial: 30,
        n_angular: 50,
        prune: None,
        weight_cut: None,
        partition: ferric_dft::becke::PartitionScheme::Becke,
    });
    let default = grad(AtomicGridConfig::default_nlc());
    let diff = coarse
        .iter()
        .zip(default.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("VV10 gradient, nlc 30x50 vs 50x50: max diff {diff:.3e}");
    assert!(
        diff > 1e-7,
        "nlc_grid did not change the VV10 gradient: {diff:.3e}"
    );
}
