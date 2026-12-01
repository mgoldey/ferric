//! Shared setup of the k-point ROKS meta-GGA tests on the dense-AFT AND the
//! RS-GDF J/K (issue #492): the ROKS twin of `kuks_mgga_rsgdf_support`
//! (which must be mounted as `crate::support`: this module reuses its cells,
//! aux sets, J/K builders, grids and FD helpers). Energies on the exact
//! pair-midpoint aux, force / stress fixtures on the atom-centred aux, and
//! the SCF-energy finite differences.
#![allow(dead_code)]

use crate::common::*;
use crate::support::*;
use ferric_core::basis::BasisSet;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::PeriodicGrid;
use ferric_pbc::hcore::kpoint::{periodic_hcore_kpts, PeriodicHcoreK};
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdft::{solve_krks, solve_krks_on_grid};
use ferric_pbc::kgrad::KGradConfig;
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kroks::{
    solve_kroks, solve_kroks_on_grid, KRohfMutation, KRoksConfig, KRoksResult,
};
use ferric_pbc::kscf::KJkKind;
use ferric_pbc::kstress::KStressConfig;
use ferric_pbc::kuks::KUksMggaMutation;
use ferric_pbc::kuxcgrad::{kpoint_roks_gradient, KUSpinMutation, KUksGradConfig, KUksGradient};
use ferric_pbc::kuxcstress::{kpoint_roks_stress, KUStressMutation, KUksStress, KUksStressConfig};
use ferric_pbc::kxcgrad::{KRksGradConfig, KXcGrid, KXcMutation};
use ferric_pbc::kxcstress::{KRksStressConfig, KXcStressMutation};
use ferric_pbc::lattice::Cell;

/// A deliberate defect of the k-ROKS meta-GGA SCF (the shared tau evaluator
/// or the ROKS coupling of the spin Focks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RDefect {
    Tau(KUksMggaMutation),
    Ro(KRohfMutation),
}

pub fn kroks_cfg(cell: &Cell, f: &str, jk: Jk, grid: &KXcGrid) -> KRoksConfig {
    let mut cfg = KRoksConfig::new(cell, ExxDiv::Ewald, f);
    cfg.rohf.hcore = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    cfg.rohf.scf.energy_conv = 1e-13;
    cfg.rohf.scf.grad_conv = 1e-10;
    cfg.rohf.scf.max_iter = 300;
    if jk == Jk::Gdf {
        cfg.rohf.jk = KJkKind::RsGdf;
        cfg.rohf.rsgdf = rsgdf_cfg();
    }
    if let KXcGrid::Atom(g) = grid {
        cfg.grid = g.clone();
    }
    cfg
}

/// Inputs of one k-ROKS SCF.
pub struct RRun<'a> {
    pub bs: &'a BasisSet,
    pub aux: Option<&'a PreparedBasis>,
    pub n: [usize; 3],
    pub f: &'a str,
    pub grid: &'a KXcGrid,
    pub defect: Option<RDefect>,
}

/// Converged k-ROKS energy of `run` on `cell`, or the error.
pub fn try_kroks(cell: &Cell, run: &RRun<'_>) -> Result<KRoksResult, FerricError> {
    let prep = prep_for(cell, run.bs);
    let mesh = KPointMesh::gamma_centred(cell, run.n).unwrap();
    let jk = if run.aux.is_some() {
        Jk::Gdf
    } else {
        Jk::Dense
    };
    let mut cfg = kroks_cfg(cell, run.f, jk, run.grid);
    match run.defect {
        Some(RDefect::Tau(m)) => cfg.mgga_mutation = Some(m),
        Some(RDefect::Ro(m)) => cfg.rohf.mutation = Some(m),
        None => {}
    }
    match run.grid {
        KXcGrid::Atom(_) => solve_kroks(cell, &prep, run.aux, &mesh, &cfg),
        KXcGrid::Uniform(u) => {
            let g = PeriodicGrid::uniform(cell, *u).unwrap();
            solve_kroks_on_grid(cell, &prep, run.aux, &mesh, &g, &cfg)
        }
    }
}

pub fn kroks(cell: &Cell, run: &RRun<'_>) -> KRoksResult {
    let r =
        try_kroks(cell, run).unwrap_or_else(|e| panic!("solve_kroks {} {:?}: {e}", run.f, run.n));
    assert!(r.scf.converged, "{} {:?} not converged", run.f, run.n);
    r
}

/// A converged k-ROKS state (STO-3G H, et-sp aux) with everything its force
/// and stress need, on the dense-AFT or the RS-GDF J/K.
pub struct RFx {
    pub cell: Cell,
    pub prep: PreparedBasis,
    pub aux: PreparedBasis,
    pub mesh: KPointMesh,
    pub n: [usize; 3],
    pub hk: PeriodicHcoreK,
    pub res: KRoksResult,
    pub grid: KXcGrid,
    pub f: String,
    pub jk: Jk,
    pub built: BuiltJk,
}

pub fn rfixture(cell: Cell, n: [usize; 3], f: &str, jk: Jk, grid: KXcGrid) -> RFx {
    let bs = pyscf_sto3g_h();
    let prep = prep_for(&cell, &bs);
    let aux = prep_for(&cell, &et_sp_aux());
    let mesh = KPointMesh::gamma_centred(&cell, n).unwrap();
    let res = kroks(
        &cell,
        &RRun {
            bs: &bs,
            aux: (jk == Jk::Gdf).then_some(&aux),
            n,
            f,
            grid: &grid,
            defect: None,
        },
    );
    let hk = periodic_hcore_kpts(
        &cell,
        &prep,
        &mesh,
        &PeriodicHcoreConfig::with_omega(OMEGA_HCORE),
    )
    .unwrap();
    let built = build_jk(jk, &cell, &prep, &aux, &mesh, &hk.s, f);
    RFx {
        cell,
        prep,
        aux,
        mesh,
        n,
        hk,
        res,
        grid,
        f: f.into(),
        jk,
        built,
    }
}

/// The SCF energy of the fixture's setup on a displaced / strained `cell`.
pub fn renergy_like(fx: &RFx, cell: &Cell) -> f64 {
    let aux = prep_for(cell, &et_sp_aux());
    kroks(
        cell,
        &RRun {
            bs: &pyscf_sto3g_h(),
            aux: (fx.jk == Jk::Gdf).then_some(&aux),
            n: fx.n,
            f: &fx.f,
            grid: &fx.grid,
            defect: None,
        },
    )
    .scf
    .energy
}

pub fn try_rforce(
    fx: &RFx,
    xm: Option<KXcMutation>,
    sm: Option<KUSpinMutation>,
) -> Result<KUksGradient, FerricError> {
    let cfg = KUksGradConfig {
        base: KRksGradConfig {
            grad: KGradConfig {
                budget_bytes: Some(AMPLE),
                ..Default::default()
            },
            grid: fx.grid.clone(),
            mutation: xm,
            exxdiv: Some(ExxDiv::Ewald),
            ..Default::default()
        },
        spin_mutation: sm,
    };
    let h = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    with_built(&fx.built, &fx.aux, |g, _| {
        kpoint_roks_gradient(
            &fx.cell,
            &fx.prep,
            &fx.mesh,
            &h,
            &fx.hk,
            g,
            &fx.res.scf,
            &fx.f,
            &cfg,
        )
    })
}

pub fn rforce(fx: &RFx, xm: Option<KXcMutation>, sm: Option<KUSpinMutation>) -> KUksGradient {
    try_rforce(fx, xm, sm).unwrap_or_else(|e| panic!("kpoint_roks_gradient {xm:?} {sm:?}: {e}"))
}

pub fn try_rstress(
    fx: &RFx,
    xm: Option<KXcStressMutation>,
    sm: Option<KUStressMutation>,
) -> Result<KUksStress, FerricError> {
    let cfg = KUksStressConfig {
        base: KRksStressConfig {
            stress: KStressConfig {
                budget_bytes: Some(AMPLE),
                ..Default::default()
            },
            grid: fx.grid.clone(),
            mutation: xm,
            exxdiv: Some(ExxDiv::Ewald),
            ..Default::default()
        },
        spin_mutation: sm,
    };
    let h = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    with_built(&fx.built, &fx.aux, |_, s| {
        kpoint_roks_stress(
            &fx.cell,
            &fx.prep,
            &fx.mesh,
            &h,
            &fx.hk,
            s,
            &fx.res.scf,
            &fx.f,
            &cfg,
        )
    })
}

pub fn rstress(
    fx: &RFx,
    xm: Option<KXcStressMutation>,
    sm: Option<KUStressMutation>,
) -> KUksStress {
    try_rstress(fx, xm, sm).unwrap_or_else(|e| panic!("kpoint_roks_stress {xm:?} {sm:?}: {e}"))
}

/// The closed-shell twin of a singlet ROKS fixture: energy of an independent
/// k-RKS SCF on the same cell, mesh, grid and J/K, with its force and stress
/// (the UKS helper [`rks_twin`] reads a UKS `Fx`; this one a ROKS `RFx`).
pub fn rks_twin_of(
    fx: &RFx,
) -> (
    f64,
    ferric_pbc::kxcgrad::KRksGradient,
    ferric_pbc::kxcstress::KRksStress,
) {
    use ferric_pbc::kxcgrad::kpoint_rks_gradient;
    use ferric_pbc::kxcstress::kpoint_rks_stress;
    let aux = (fx.jk == Jk::Gdf).then_some(&fx.aux);
    let cfg = krks_cfg(&fx.cell, &fx.f, fx.jk, &fx.grid);
    let r = match &fx.grid {
        KXcGrid::Atom(_) => solve_krks(&fx.cell, &fx.prep, aux, &fx.mesh, &cfg),
        KXcGrid::Uniform(u) => {
            let g = PeriodicGrid::uniform(&fx.cell, *u).unwrap();
            solve_krks_on_grid(&fx.cell, &fx.prep, aux, &fx.mesh, &g, &cfg)
        }
    }
    .unwrap_or_else(|e| panic!("solve_krks {}: {e}", fx.f));
    let h = PeriodicHcoreConfig::with_omega(OMEGA_HCORE);
    let gcfg = KRksGradConfig {
        grad: KGradConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        grid: fx.grid.clone(),
        exxdiv: Some(ExxDiv::Ewald),
        ..Default::default()
    };
    let scfg = KRksStressConfig {
        stress: KStressConfig {
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        grid: fx.grid.clone(),
        exxdiv: Some(ExxDiv::Ewald),
        ..Default::default()
    };
    let (g, s) = with_built(&fx.built, &fx.aux, |gj, sj| {
        (
            kpoint_rks_gradient(
                &fx.cell, &fx.prep, &fx.mesh, &h, &fx.hk, gj, &r.scf, &fx.f, &gcfg,
            ),
            kpoint_rks_stress(
                &fx.cell, &fx.prep, &fx.mesh, &h, &fx.hk, sj, &r.scf, &fx.f, &scfg,
            ),
        )
    });
    (r.scf.energy, g.unwrap(), s.unwrap())
}

/// Central FD of the converged k-ROKS SCF energy under atom displacement of
/// `pos` (cell `mk(pos)`), per listed `(atom, axis)`.
pub fn fd_roks_scf_force(
    fx: &RFx,
    mk: &dyn Fn(&[[f64; 3]]) -> Cell,
    pos: &[[f64; 3]],
    h: f64,
    comps: &[(usize, usize)],
) -> Vec<f64> {
    comps
        .iter()
        .map(|&(a, x)| {
            let ep = renergy_like(fx, &mk(&moved(pos, a, x, h)));
            let em = renergy_like(fx, &mk(&moved(pos, a, x, -h)));
            (ep - em) / (2.0 * h)
        })
        .collect()
}

/// Central FD of the converged k-ROKS SCF energy under cell strain.
pub fn fd_roks_scf_stress(fx: &RFx, h: f64, comps: &[(usize, usize)]) -> Vec<f64> {
    comps
        .iter()
        .map(|&(i, j)| {
            let ep = renergy_like(fx, &strained(&fx.cell, i, j, h));
            let em = renergy_like(fx, &strained(&fx.cell, i, j, -h));
            (ep - em) / (2.0 * h)
        })
        .collect()
}

/// `Σ_k Σ |D_α − D_β|` of a ROKS fixture.
pub fn rspin_asymmetry(fx: &RFx) -> f64 {
    fx.res
        .scf
        .density_alpha
        .iter()
        .zip(&fx.res.scf.density_beta)
        .map(|(a, b)| (a - b).iter().map(|z| z.norm()).sum::<f64>())
        .sum()
}
