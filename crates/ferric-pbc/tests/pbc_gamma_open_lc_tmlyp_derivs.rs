//! Gamma-point open-shell force and stress of the range-separated meta-GGA
//! LC-TMLYP (`HYB_MGGA_XC_LC_TMLYP`, omega 0.28, `c_sr = 0`, `c_lr = 1`) on the
//! dense-AFT J and exchange (issue #731): `gamma_rsh::gamma_{uks,roks}_rsh_
//! {gradient,stress}` routed into the 1x1x1 k-point UKS / ROKS derivative,
//! whose own anchors (central FD of the k-point energy on dense and RS-GDF J/K,
//! the mutation ledger, singlet UKS == ROKS) are in
//! `pbc_kopen_hybrid_mgga_derivs.rs`. The routes were gated by the validated
//! range-separated GGA hybrids (HSE06 / CAM-B3LYP); the meta-GGA tau term is the
//! only difference, and it is the k-point derivative's.
//!
//! Oracles (constructions the k-point code does not share):
//!
//! * central FD of the GAMMA SCF energy (`gamma_uks_rsh` / `gamma_roks_rsh`: real
//!   lattice-summed AOs, the Gamma J and attenuated K, polarized XC with tau):
//!   one force component and the `eps_zz` strain derivative, UKS and ROKS;
//! * Gamma == a separately converged 1x1x1 k-point SCF and derivative;
//! * the mutation ledger of the range-separated exchange through the Gamma
//!   route (`KGradConfig::mutation`): the exchange dropped, the kernel factor
//!   dropped, the fractions swapped each miss the FD by more than 1e-5.

mod common;
#[path = "kroks_rsh_force_support/mod.rs"]
mod ro;
#[path = "kuks_rsh_force_support/mod.rs"]
mod uks;

use common::*;
use ferric_pbc::dense_aft::{DenseAftEri, ExxDiv, DEFAULT_DENSE_AFT_MAX_BYTES};
use ferric_pbc::gamma_rsh::{
    gamma_roks_rsh_gradient, gamma_roks_rsh_stress, gamma_uks_rsh_gradient, gamma_uks_rsh_stress,
    GammaRshExchange,
};
use ferric_pbc::kgrad::{KGradConfig, KGradMutation};
use ferric_pbc::kstress::KStressConfig;
use ferric_pbc::lattice::Cell;
use uks::*;

const LC: &str = "HYB_MGGA_XC_LC_TMLYP";
const X: ExxDiv = ExxDiv::Ewald;
const H: f64 = 1e-4;
const FORCE_BAR: f64 = 1e-7;
const STRESS_BAR: f64 = 5e-7;
const MUTANT_BAR: f64 = 1e-5;

/// A polarized Gamma SCF (UKS or ROKS) of LC-TMLYP on `cell` with everything
/// its routed derivative needs. The H3 doublet is collinear along z (the cell
/// of the range-separated Gamma fixtures), so the z force of the first atom
/// and `eps_zz` are the non-trivial components.
struct G {
    cell: Cell,
    prep: ferric_integrals::basis_bridge::PreparedBasis,
    hcfg: ferric_pbc::hcore::PeriodicHcoreConfig,
    ex: GammaRshExchange,
    ucfg: ferric_pbc::dft::GammaUksConfig,
    rcfg: ferric_pbc::rohf::GammaRoksConfig,
    scf: ferric_scf::result::ScfResult,
    roks: bool,
}

fn gamma(cell: Cell, roks: bool) -> G {
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hcfg = ferric_pbc::hcore::PeriodicHcoreConfig::with_omega(OMEGA);
    let hc = ferric_pbc::hcore::periodic_hcore(&cell, &prep, &hcfg).unwrap();
    let eri = DenseAftEri::build(
        &cell,
        &prep,
        &hc.s,
        X,
        PRECISION,
        DEFAULT_DENSE_AFT_MAX_BYTES,
    )
    .unwrap();
    let ex = GammaRshExchange::build_dense(&cell, &prep, &hc.s, X, &dense_cfg(None), rsh_of(LC))
        .unwrap();
    let mut ucfg = ferric_pbc::dft::GammaUksConfig::new(LC);
    ucfg.grid = grid_cfg();
    ucfg.exxdiv = X;
    ucfg.scf.energy_conv = 1e-13;
    ucfg.scf.density_conv = 1e-10;
    ucfg.scf.max_iter = 300;
    let mut rcfg = ferric_pbc::rohf::GammaRoksConfig::new(LC);
    rcfg.grid = grid_cfg();
    rcfg.exxdiv = X;
    rcfg.scf.energy_conv = 1e-13;
    rcfg.scf.density_conv = 1e-10;
    let ints = ferric_pbc::uhf::GammaUhfIntegrals::DenseAft(&eri);
    let scf = if roks {
        ferric_pbc::rohf::gamma_roks_rsh(&cell, &prep, &hc, ints, &ex, &rcfg)
            .unwrap()
            .scf
    } else {
        ferric_pbc::dft::gamma_uks_rsh(&cell, &prep, &hc, ints, &ex, &ucfg)
            .unwrap()
            .scf
    };
    assert!(scf.converged);
    G {
        cell,
        prep,
        hcfg,
        ex,
        ucfg,
        rcfg,
        scf,
        roks,
    }
}

fn force(g: &G, gm: Option<KGradMutation>) -> ndarray::Array2<f64> {
    let kg = KGradConfig {
        budget_bytes: Some(AMPLE),
        mutation: gm,
        ..Default::default()
    };
    if g.roks {
        gamma_roks_rsh_gradient(&g.cell, &g.prep, &g.hcfg, &g.scf, &g.rcfg, &g.ex, &kg)
            .unwrap()
            .grad
    } else {
        gamma_uks_rsh_gradient(&g.cell, &g.prep, &g.hcfg, &g.scf, &g.ucfg, &g.ex, &kg)
            .unwrap()
            .grad
    }
}

fn stress(g: &G) -> [[f64; 3]; 3] {
    let sc = KStressConfig {
        budget_bytes: Some(AMPLE),
        ..Default::default()
    };
    if g.roks {
        gamma_roks_rsh_stress(&g.cell, &g.prep, &g.hcfg, &g.scf, &g.rcfg, &g.ex, &sc)
            .unwrap()
            .de_deps
    } else {
        gamma_uks_rsh_stress(&g.cell, &g.prep, &g.hcfg, &g.scf, &g.ucfg, &g.ex, &sc)
            .unwrap()
            .de_deps
    }
}

fn energy(cell: Cell, roks: bool) -> f64 {
    gamma(cell, roks).scf.energy
}

fn strained(cell: &Cell, i: usize, j: usize, h: f64) -> Cell {
    let mut e = [[0.0; 3]; 3];
    e[i][j] = h;
    cell.strained(&e).unwrap()
}

/// FD of the Gamma energy (force component (0, z), strain eps_zz) against the
/// routed analytic values; the exchange ledger must miss the same FD.
fn fd_case(roks: bool) {
    let tag = if roks { "ROKS" } else { "UKS" };
    let g = gamma(cell_of(Kind::Tri(2), &H3D), roks);
    let an = force(&g, None);
    let st = stress(&g);
    let e = |p: &[[f64; 3]]| energy(cell_of(Kind::Tri(2), p), roks);
    let fd = (e(&moved(&H3D, 0, 2, H)) - e(&moved(&H3D, 0, 2, -H))) / (2.0 * H);
    let w = (an[(0, 2)] - fd).abs();
    let es = |h: f64| energy(strained(&g.cell, 2, 2, h), roks);
    let sfd = (es(H) - es(-H)) / (2.0 * H);
    let sw = (st[2][2] - sfd).abs();
    eprintln!(
        "{tag} LC-TMLYP Gamma: F(0,z) {:+.8e} FD {fd:+.8e} diff {w:.2e}; dE/de_zz {:+.8e} FD \
         {sfd:+.8e} diff {sw:.2e}",
        an[(0, 2)],
        st[2][2]
    );
    assert!(an[(0, 2)].abs() > 1e-3 && st[2][2].abs() > 1e-4, "trivial");
    assert!(w < FORCE_BAR, "{tag} force: {w:e}");
    assert!(sw < STRESS_BAR, "{tag} stress: {sw:e}");
    for m in [
        KGradMutation::ExchDropped,
        KGradMutation::RshNoKernelFactor,
        KGradMutation::RshSwapFractions,
    ] {
        let miss = (force(&g, Some(m))[(0, 2)] - fd).abs();
        eprintln!("  {tag} {m:?}: force miss {miss:.2e}");
        assert!(miss > MUTANT_BAR, "{tag} {m:?} survives: {miss:e}");
    }
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn uks_lc_tmlyp_gamma_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(false);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn roks_lc_tmlyp_gamma_derivatives_match_fd_of_the_gamma_energy() {
    fd_case(true);
}

/// GLUE: the routed Gamma force equals the force of a SEPARATELY converged
/// 1x1x1 k-point SCF (UKS and ROKS), and the sibling CAM-B3LYP (the same
/// attenuated exchange without the tau term) differs.
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn routed_lc_tmlyp_gamma_force_is_the_one_point_mesh_force() {
    let (d, guard, big) = gamma_vs_one_point(LC, X);
    eprintln!(
        "UKS LC-TMLYP: Gamma vs 1x1x1 force {d:.2e} (Fock guard {guard:.1e}, max|F| {big:.2e})"
    );
    assert!(d < ANCHOR_TOL && big > 1e-2, "UKS: {d:e}");
    let (d, guard, big) = ro::ro_gamma_vs_one_point(LC, X);
    eprintln!(
        "ROKS LC-TMLYP: Gamma vs 1x1x1 force {d:.2e} (Fock guard {guard:.1e}, max|F| {big:.2e})"
    );
    assert!(d < ANCHOR_TOL && big > 1e-2, "ROKS: {d:e}");
    let cam = gamma_force(&gamma_fixture(CAM, X)).unwrap();
    let lc = gamma_force(&gamma_fixture(LC, X)).unwrap();
    let sib = diff(&cam.grad, &lc.grad);
    eprintln!("UKS LC-TMLYP vs CAM-B3LYP force {sib:.2e}");
    assert!(sib > 1e-4, "{sib:e}");
}

/// The binding gate: the Gamma open-shell request gates admit LC-TMLYP force
/// and stress (dense-AFT) since #731, and still refuse the range-separated
/// GGA hybrids the validation does not cover, and the meta-GGA with VV10.
#[test]
fn the_request_gates_admit_lc_tmlyp_and_refuse_the_rest() {
    use ferric_pbc::dft::{
        check_gamma_open_mgga_jk, check_gamma_roks_request, check_gamma_uks_request,
    };
    use ferric_pbc::kxcgrad::Deriv;
    for d in [Deriv::Force, Deriv::Stress] {
        check_gamma_uks_request(LC, &[d]).unwrap();
        check_gamma_roks_request(LC, &[d]).unwrap();
    }
    check_gamma_open_mgga_jk(LC, "UKS", false).unwrap();
    for f in ["HYB_GGA_XC_WB97X"] {
        for gate in [check_gamma_uks_request, check_gamma_roks_request] {
            let e = gate(f, &[Deriv::Force]).unwrap_err().to_string();
            assert!(e.contains("validated for HSE06 / CAM-B3LYP"), "{f}: {e}");
        }
    }
    for gate in [check_gamma_uks_request, check_gamma_roks_request] {
        assert!(gate("wB97M-V", &[Deriv::Force]).is_err());
    }
}
