//! Shared fixtures of the Gamma-point open-shell meta-GGA derivative tests
//! (`pbc_gamma_open_mgga_derivs.rs` per commit,
//! `validation_pbc_gamma_open_mgga_derivs.rs` weekly): a converged Gamma UKS /
//! ROKS on the dense-AFT J, the routed force / stress
//! (`ferric_pbc::gamma_mgga`), and central FD of the Gamma energy.
#![allow(dead_code, unused_imports)]

use crate::common::*;
use ferric_core::FerricError;
use ferric_pbc::dense_aft::{
    DenseAftEri, ExxDiv, DEFAULT_DENSE_AFT_MAX_BYTES, DEFAULT_DENSE_AFT_PRECISION,
};
use ferric_pbc::dft::{gamma_uks, GammaUksConfig, PeriodicGridConfig};
use ferric_pbc::gamma_mgga::{
    gamma_roks_mgga_gradient, gamma_roks_mgga_stress, gamma_uks_mgga_gradient,
    gamma_uks_mgga_stress, GammaMggaDerivConfig,
};
use ferric_pbc::hcore::{periodic_hcore, PeriodicHcoreConfig};
use ferric_pbc::kdense_aft::KDenseAftConfig;
use ferric_pbc::kgrad::KGradConfig;
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kstress::KStressConfig;
use ferric_pbc::kuks::{solve_kuks_keep, KUksConfig};
use ferric_pbc::kuxcgrad::{
    kpoint_roks_gradient, kpoint_uks_gradient, KUksGradConfig, KUksGradient,
};
use ferric_pbc::kuxcstress::{kpoint_roks_stress, kpoint_uks_stress, KUksStress, KUksStressConfig};
use ferric_pbc::kxcgrad::{KRksGradConfig, KXcGrid, KXcMutation};
use ferric_pbc::kxcstress::{KRksStressConfig, KXcStressMutation};
use ferric_pbc::lattice::Cell;
use ferric_pbc::rohf::{gamma_roks, GammaRoksConfig};
use ferric_pbc::stress::Mat3;
use ferric_pbc::uhf::GammaUhfIntegrals;
use ferric_scf::result::ScfResult;
use ndarray::Array2;

pub const OMEGA: f64 = 0.8;
pub const AMPLE: usize = 1 << 31;
/// Three hydrogens in the cubic a = 4 cell: a doublet (`pbc_gamma_open_mgga.rs`).
pub const H3: [[f64; 3]; 3] = [[0.3, 0.2, 0.1], [0.3, 0.2, 1.5], [0.3, 1.9, 0.4]];
/// Explicit neighbour cutoff: the default depends on the cell, which strain
/// changes; this one is large enough that no image crosses it under the FD steps.
pub const CUTOFF: f64 = 14.0;
/// Central-difference step (Bohr for the force, strain for the stress).
pub const H: f64 = 1e-4;
/// Force / stress FD bars. MEASURED (H3 doublet, cubic 4 Bohr, (20, 50) grid,
/// h = 1e-4, 2026-11-30): force 2.7e-10 / 6.3e-10 (UKS SCAN / r2SCAN), 5.8e-10 /
/// 5.0e-10 (ROKS); stress 2.2e-7 (UKS SCAN), 2.4e-7 (ROKS SCAN), which is the
/// h^2 truncation of this cell's stress (it falls 4x per halving of h: the h
/// sweep and Richardson in `validation_pbc_gamma_open_mgga_derivs.rs`), not a
/// route defect (the routed Gamma stress equals the 1x1x1 one to 2e-12 /
/// 7.7e-11). The bars sit 2x above the measured floors; every mutant misses by
/// >= 1.4e-2 (>= 5e4 x the bar).
pub const FD_BAR: f64 = 1e-7;
pub const STRESS_FD_BAR: f64 = 5e-7;
/// Every ledger mutant must miss the FD by more than this.
pub const MUTANT_BAR: f64 = 1e-5;
/// Routed Gamma vs separately converged 1x1x1 k-point derivative.
pub const GLUE_BAR: f64 = 1e-9;

pub const FORCE_ROW: [(usize, usize); 2] = [(0, 2), (2, 1)];
pub const STRAIN_ROW: [(usize, usize); 2] = [(0, 0), (2, 2)];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Spin {
    Uks,
    Roks,
}

pub fn grid() -> PeriodicGridConfig {
    let mut g = PeriodicGridConfig::with_size(20, 50);
    g.neighbour_cutoff = Some(CUTOFF);
    g
}

pub fn hcfg() -> PeriodicHcoreConfig {
    PeriodicHcoreConfig::with_omega(OMEGA)
}

pub fn cell_of(pos: &[[f64; 3]]) -> Cell {
    let mut mol = hydrogens(pos);
    mol.multiplicity = 2;
    Cell::new(mol, cubic(4.0)).expect("cell")
}

pub fn uks_cfg(f: &str) -> GammaUksConfig {
    let mut c = GammaUksConfig::new(f);
    c.grid = grid();
    c.exxdiv = ExxDiv::Ewald;
    c.scf.energy_conv = 1e-13;
    c.scf.density_conv = 1e-10;
    c.scf.max_iter = 300;
    c
}

pub fn roks_cfg(f: &str) -> GammaRoksConfig {
    let mut c = GammaRoksConfig::new(f);
    c.grid = grid();
    c.exxdiv = ExxDiv::Ewald;
    c.scf.energy_conv = 1e-13;
    c.scf.density_conv = 1e-10;
    c.scf.max_iter = 300;
    c
}

/// A converged Gamma UKS or ROKS on the dense-AFT J.
pub struct G {
    pub cell: Cell,
    pub prep: ferric_integrals::basis_bridge::PreparedBasis,
    pub spin: Spin,
    pub ucfg: GammaUksConfig,
    pub rcfg: GammaRoksConfig,
    pub scf: ScfResult,
}

pub fn gamma(cell: Cell, f: &str, spin: Spin) -> G {
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let hc = periodic_hcore(&cell, &prep, &hcfg()).unwrap();
    let (ucfg, rcfg) = (uks_cfg(f), roks_cfg(f));
    let eri = DenseAftEri::build(
        &cell,
        &prep,
        &hc.s,
        ExxDiv::Ewald,
        DEFAULT_DENSE_AFT_PRECISION,
        DEFAULT_DENSE_AFT_MAX_BYTES,
    )
    .unwrap();
    let ints = GammaUhfIntegrals::DenseAft(&eri);
    let scf = match spin {
        Spin::Uks => {
            gamma_uks(&cell, &prep, &hc, ints, &ucfg)
                .unwrap_or_else(|e| panic!("gamma_uks {f}: {e}"))
                .scf
        }
        Spin::Roks => {
            gamma_roks(&cell, &prep, &hc, ints, &rcfg)
                .unwrap_or_else(|e| panic!("gamma_roks {f}: {e}"))
                .scf
        }
    };
    assert!(scf.converged, "{spin:?} {f}");
    G {
        cell,
        prep,
        spin,
        ucfg,
        rcfg,
        scf,
    }
}

pub fn energy(cell: Cell, f: &str, spin: Spin) -> f64 {
    gamma(cell, f, spin).scf.energy
}

pub fn dcfg() -> GammaMggaDerivConfig {
    GammaMggaDerivConfig {
        kdense: KDenseAftConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        grad: KGradConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        stress: KStressConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn force_with(g: &G, c: &GammaMggaDerivConfig) -> Result<KUksGradient, FerricError> {
    match g.spin {
        Spin::Uks => gamma_uks_mgga_gradient(&g.cell, &g.prep, &hcfg(), &g.scf, &g.ucfg, c),
        Spin::Roks => gamma_roks_mgga_gradient(&g.cell, &g.prep, &hcfg(), &g.scf, &g.rcfg, c),
    }
}

pub fn stress_with(g: &G, c: &GammaMggaDerivConfig) -> Result<KUksStress, FerricError> {
    match g.spin {
        Spin::Uks => gamma_uks_mgga_stress(&g.cell, &g.prep, &hcfg(), &g.scf, &g.ucfg, c),
        Spin::Roks => gamma_roks_mgga_stress(&g.cell, &g.prep, &hcfg(), &g.scf, &g.rcfg, c),
    }
}

pub fn force(g: &G, m: Option<KXcMutation>) -> KUksGradient {
    let c = GammaMggaDerivConfig {
        xc_grad_mutation: m,
        ..dcfg()
    };
    force_with(g, &c).expect("routed force")
}

pub fn stress(g: &G, m: Option<KXcStressMutation>) -> KUksStress {
    let c = GammaMggaDerivConfig {
        xc_stress_mutation: m,
        ..dcfg()
    };
    stress_with(g, &c).expect("routed stress")
}

pub fn moved(a: usize, x: usize, h: f64) -> Vec<[f64; 3]> {
    let mut p = H3.to_vec();
    p[a][x] += h;
    p
}

pub fn strained(cell: &Cell, i: usize, j: usize, h: f64) -> Cell {
    let mut e = [[0.0; 3]; 3];
    e[i][j] = h;
    cell.strained(&e).expect("strained cell")
}

pub fn fd_force(f: &str, spin: Spin, comps: &[(usize, usize)]) -> Vec<f64> {
    comps
        .iter()
        .map(|&(a, x)| {
            (energy(cell_of(&moved(a, x, H)), f, spin) - energy(cell_of(&moved(a, x, -H)), f, spin))
                / (2.0 * H)
        })
        .collect()
}

pub fn fd_stress(f: &str, spin: Spin, comps: &[(usize, usize)]) -> Vec<f64> {
    let cell = cell_of(&H3);
    comps
        .iter()
        .map(|&(i, j)| {
            (energy(strained(&cell, i, j, H), f, spin) - energy(strained(&cell, i, j, -H), f, spin))
                / (2.0 * H)
        })
        .collect()
}

/// `f64::max` drops a NaN operand, so a non-finite residual must be rejected
/// BEFORE the fold or it would read as "matches".
pub fn finite_residual(r: f64) -> f64 {
    assert!(
        r.is_finite(),
        "non-finite residual {r}: NaN would be dropped by f64::max"
    );
    r
}

pub fn worst_force(g: &Array2<f64>, fd: &[f64], comps: &[(usize, usize)]) -> f64 {
    comps.iter().zip(fd).fold(0.0_f64, |m, (&(a, x), v)| {
        m.max(finite_residual((g[(a, x)] - v).abs()))
    })
}

pub fn worst_stress(s: &Mat3, fd: &[f64], comps: &[(usize, usize)]) -> f64 {
    comps.iter().zip(fd).fold(0.0_f64, |m, (&(i, j), v)| {
        m.max(finite_residual((s[i][j] - v).abs()))
    })
}

pub fn diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    (a - b)
        .iter()
        .fold(0.0_f64, |m, x| m.max(finite_residual(x.abs())))
}

/// Force FD anchor of `spin` / `f`, plus the force mutants against the same FD.
pub fn force_case(spin: Spin, f: &str, mutants: &[KXcMutation]) {
    let g = gamma(cell_of(&H3), f, spin);
    let an = force(&g, None);
    let fd = fd_force(f, spin, &FORCE_ROW);
    let w = worst_force(&an.grad, &fd, &FORCE_ROW);
    eprintln!("{spin:?} {f}: Gamma routed force vs FD of the Gamma energy {w:.2e}");
    assert!(w < FD_BAR, "{spin:?} {f}: {w:e}");
    // Not a singlet in disguise and not a vanishing force.
    let big = an
        .grad
        .iter()
        .fold(0.0_f64, |m, x| m.max(finite_residual(x.abs())));
    assert!(big > 1e-3, "{spin:?} {f}: max |F| {big:e}");
    for &m in mutants {
        let mm = worst_force(&force(&g, Some(m)).grad, &fd, &FORCE_ROW);
        eprintln!("  {spin:?} {f} {m:?}: miss vs FD {mm:.2e}");
        assert!(mm > MUTANT_BAR, "{spin:?} {f} {m:?} survives: {mm:e}");
    }
}

pub fn stress_case(spin: Spin, f: &str, mutants: &[KXcStressMutation]) {
    let g = gamma(cell_of(&H3), f, spin);
    let an = stress(&g, None);
    let fd = fd_stress(f, spin, &STRAIN_ROW);
    let w = worst_stress(&an.de_deps, &fd, &STRAIN_ROW);
    eprintln!("{spin:?} {f}: Gamma routed dE/deps vs FD of the Gamma energy {w:.2e}");
    assert!(w < STRESS_FD_BAR, "{spin:?} {f}: {w:e}");
    for &m in mutants {
        let mm = worst_stress(&stress(&g, Some(m)).de_deps, &fd, &STRAIN_ROW);
        eprintln!("  {spin:?} {f} {m:?}: miss vs FD {mm:.2e}");
        assert!(mm > MUTANT_BAR, "{spin:?} {f} {m:?} survives: {mm:e}");
    }
}

pub const FORCE_MUTANTS: [KXcMutation; 3] = [
    KXcMutation::TauNoAo,
    KXcMutation::TauDoubled,
    KXcMutation::NoWeightDeriv,
];
pub const STRESS_MUTANTS: [KXcStressMutation; 3] = [
    KXcStressMutation::NoTauStrain,
    KXcStressMutation::TauDoubled,
    KXcStressMutation::NoWeightDeriv,
];
