//! k-point KS with NO exact exchange (pure LDA / GGA / meta-GGA) skips the
//! exchange: the SCF drivers build J alone ([`KPointJk::build_j`]) and the
//! energy-only and `_keep` drivers build only the q = 0 class of the RS-GDF
//! fit ([`KRsGdf::build_coulomb_only`]; the k force / stress need no more,
//! `tests/pbc_kderiv_no_exchange.rs`). Before the change K was built every
//! iteration and scaled by exactly 0, and every q class was fitted.
//!
//! Anchors (all BITWISE, `==` on `f64`):
//!
//! * `pure_ks_energy_is_bitwise_the_k_built_path` — for RKS / UKS / ROKS PBE
//!   on a mesh WITH q ≠ 0 classes (1x1x3 closed shell: non-TRIM q; 1x1x2
//!   open shell), the energy-only driver (Coulomb-only fit, J only), the
//!   `_keep` driver (Coulomb-only fit retained for the force / stress, J
//!   only; a hybrid's `_keep` retains the full fit) and the OLD arithmetic (full fit,
//!   injected through a builder that implements only `build`, so the
//!   default `build_j` builds K and throws it away) agree bit for bit, with
//!   the same iteration count.
//! * `hybrid_energy_is_bitwise_the_k_built_path` — the same comparison for
//!   PBE0 (a = 0.25, exchange REQUIRED): the driver must not take the J-only
//!   route (the old-arithmetic builder counts J-only requests: 0 for PBE0,
//!   > 0 for PBE, since every route gives the same energy through it).
//! * `zero_density_jk_and_xc_are_exactly_zero` — the iteration-0 skip (the
//!   core guess density is exactly zero, so its J, K, V_xc and E_xc are not
//!   built) is exact only if building them gives exact zeros: checked on
//!   the RS-GDF J/K (Madelung on) and the closed- and open-shell XC.
//! * `dm0_none_is_bitwise_and_a_converged_guess_reconverges` — the starting
//!   density option: `None` is bitwise the plain driver; the converged
//!   density as `dm0` reconverges in <= 2 iterations to the same energy.
//!
//! Artifact hypothesis: if the J-only route were taken for a hybrid, or
//! the Coulomb-only q = 0 block differed from the full build's, the energies
//! differ by the exchange energy (~0.1 Ha) or a fit error (~1e-5 Ha), never
//! by 0. If the iteration-0 skip fired on a non-zero guess, the guess run
//! starts from F = h and needs the full iteration count.
//!
//! Mutation record (2026-12-05, each run and reverted):
//! * kscf.rs `exchange = a != 0.0` -> `a >= 0.5` (K skipped for PBE0):
//!   `hybrid_energy_is_bitwise_the_k_built_path` FAILS.
//! * kuscf.rs `exchange` forced false (K skipped for UHF and hybrids):
//!   see the report; the pure-PBE UKS case stays green (correct: K enters
//!   with 0 there).
//! * kpoint.rs Coulomb-only build keeps the class with `mq != 0` instead of
//!   `== 0`: `pure_ks_energy_is_bitwise_the_k_built_path` FAILS.
//! * kscf.rs iteration-0 skip also with a guess (`dm_is_zero` initialised
//!   true): `dm0_none_is_bitwise_and_a_converged_guess_reconverges` FAILS.

mod common;

use common::*;
use ferric_core::basis::{self, BasisSet};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::dft::{PeriodicGrid, PeriodicXcConfig};
use ferric_pbc::hcore::kpoint::periodic_hcore_kpts;
use ferric_pbc::hcore::PeriodicHcoreConfig;
use ferric_pbc::kdft::{
    solve_krks_keep_on_grid, solve_krks_keep_with_guess, solve_krks_on_grid, KPeriodicXc,
    KRksConfig,
};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kroks::{
    solve_kroks_injected, solve_kroks_on_grid, solve_kroks_on_grid_keep, KRoksConfig,
};
use ferric_pbc::kscf::{solve_krks_injected, KJkKind, KPointInjection, KPointJk, KPointXc};
use ferric_pbc::kuks::{
    solve_kuks_on_grid, solve_kuks_on_grid_keep, KPeriodicXcPolarized, KUksConfig,
};
use ferric_pbc::kuscf::{solve_kuks_injected, KPointXcPolarized};
use ferric_pbc::lattice::Cell;
use ferric_pbc::rsgdf::kpoint::{KRsGdf, KRsGdfConfig};
use ferric_pbc::rsgdf::RsGdfConfig;
use ndarray::Array2;
use num_complex::Complex64;
use std::cell::Cell as StdCell;
use std::rc::Rc;

const AMPLE: usize = 1 << 30;
const GRID: usize = 20;

/// The OLD arithmetic: every J request builds K too (`build_j` builds K and
/// drops it, which is K scaled by exactly 0). It counts the J-only requests
/// so a test can tell WHICH route the driver took: a hybrid must never ask
/// for J alone, a pure functional always does.
struct KBuiltAlways<'a>(ferric_pbc::rsgdf::kpoint::KRsGdfJk<'a>, Rc<StdCell<usize>>);

impl KPointJk for KBuiltAlways<'_> {
    fn build(
        &mut self,
        dm: &[Array2<Complex64>],
        j: &mut [Array2<Complex64>],
        k: &mut [Array2<Complex64>],
    ) -> Result<(), ferric_core::FerricError> {
        self.0.build(dm, j, k)
    }

    fn build_j(
        &mut self,
        dm: &[Array2<Complex64>],
        j: &mut [Array2<Complex64>],
    ) -> Result<(), ferric_core::FerricError> {
        self.1.set(self.1.get() + 1);
        let mut k: Vec<Array2<Complex64>> = j.iter().map(|m| Array2::zeros(m.raw_dim())).collect();
        self.0.build(dm, j, &mut k)
    }
}

fn rsgdf_cfg() -> KRsGdfConfig {
    KRsGdfConfig {
        gdf: RsGdfConfig {
            omega: 0.8,
            exxdiv: ExxDiv::Ewald,
            budget_bytes: Some(AMPLE),
            ..Default::default()
        },
        mutation: None,
    }
}

fn aux_of(cell: &Cell) -> PreparedBasis {
    PreparedBasis::new(cell.mol(), &basis::bundled("cc-pvdz-ri").unwrap()).unwrap()
}

/// H3 doublet in a 4.5 Bohr cubic cell (open shell, N_alpha 2, N_beta 1).
fn h3_cell() -> Cell {
    let mut mol = hydrogens(&[[0.1, 0.2, 0.3], [0.1, 0.2, 1.7], [2.4, 2.5, 2.2]]);
    mol.multiplicity = 2;
    Cell::new(mol, cubic(4.5)).unwrap()
}

fn krks_cfg(cell: &Cell, functional: &str) -> KRksConfig {
    let mut c = KRksConfig::new(cell, ExxDiv::Ewald, functional);
    c.krhf.hcore = PeriodicHcoreConfig::with_omega(0.8);
    c.krhf.jk = KJkKind::RsGdf;
    c.krhf.rsgdf = rsgdf_cfg();
    c
}

/// `(E, iterations)` of the injected closed-shell SCF on the FULL fit with
/// K always built (the pre-change arithmetic).
fn krks_old(
    cell: &Cell,
    bs: &BasisSet,
    aux: &PreparedBasis,
    mesh: &KPointMesh,
    grid: &PeriodicGrid,
    cfg: &KRksConfig,
) -> (f64, usize, usize) {
    let prep = prep_for(cell, bs);
    let mut pxc = KPeriodicXc::new(cell, bs, &cfg.functional, grid, mesh, &cfg.xc).unwrap();
    let a = pxc.exact_exchange_fraction();
    let hk = periodic_hcore_kpts(cell, &prep, mesh, &cfg.krhf.hcore).unwrap();
    let gdf = KRsGdf::build(cell, &prep, aux, mesh, &hk.s, &cfg.krhf.rsgdf)
        .unwrap()
        .with_exxdiv(cfg.krhf.exxdiv);
    assert!(!gdf.is_coulomb_only());
    let j_only = Rc::new(StdCell::new(0));
    let inj = KPointInjection {
        s: hk.s.clone(),
        h: hk.h.clone(),
        vnn: hk.enn,
        jk: Box::new(KBuiltAlways(gdf.jk_builder(), j_only.clone())),
    };
    let r = solve_krks_injected(cell, mesh, &cfg.krhf.scf, inj, &mut pxc, a).unwrap();
    assert!(r.converged);
    (r.energy, r.iterations, j_only.get())
}

fn check_closed(functional: &str) {
    let cell = h2_cell(4.0);
    let bs = pyscf_sto3g_h();
    let prep = prep_for(&cell, &bs);
    let aux = aux_of(&cell);
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 3]).unwrap();
    let grid = PeriodicGrid::uniform(&cell, [GRID; 3]).unwrap();
    let cfg = krks_cfg(&cell, functional);
    let new = solve_krks_on_grid(&cell, &prep, Some(&aux), &mesh, &grid, &cfg).unwrap();
    let (keep, kept) =
        solve_krks_keep_on_grid(&cell, &prep, Some(&aux), &mesh, &grid, &cfg).unwrap();
    let (old, old_it, j_only) = krks_old(&cell, &bs, &aux, &mesh, &grid, &cfg);
    let hybrid = functional != "PBE";
    eprintln!("RKS {functional}: {j_only} J-only requests");
    if hybrid {
        assert_eq!(
            j_only, 0,
            "{functional}: the driver asked for J alone (K dropped)"
        );
    } else {
        assert!(
            j_only > 0,
            "{functional}: the driver never took the J-only route"
        );
    }
    let kept_cb = match &kept.jk {
        ferric_pbc::kscf::KRetainedJk::RsGdf(g) => g.is_coulomb_only(),
        _ => unreachable!(),
    };
    eprintln!(
        "RKS {functional}: E new {:.15} keep {:.15} old {old:.15}; iters {}/{}/{old_it}",
        new.scf.energy, keep.scf.energy, new.scf.iterations, keep.scf.iterations
    );
    assert_eq!(
        kept_cb, !hybrid,
        "{functional}: the _keep driver retains the Coulomb-only fit exactly when there is no exchange"
    );
    assert_eq!(
        new.scf.energy.to_bits(),
        old.to_bits(),
        "{functional}: energy-only vs old"
    );
    assert_eq!(
        keep.scf.energy.to_bits(),
        old.to_bits(),
        "{functional}: keep vs old"
    );
    assert_eq!(new.scf.iterations, old_it);
    assert_eq!(keep.scf.iterations, old_it);
    assert_eq!(new.e_xc.to_bits(), keep.e_xc.to_bits());
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn pure_ks_energy_is_bitwise_the_k_built_path() {
    check_closed("PBE");

    // Open shell: UKS and ROKS, PBE, 1x1x2.
    let cell = h3_cell();
    let bs = pyscf_sto3g_h();
    let prep = prep_for(&cell, &bs);
    let aux = aux_of(&cell);
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 2]).unwrap();
    let grid = PeriodicGrid::uniform(&cell, [GRID; 3]).unwrap();
    let hk_cfg = PeriodicHcoreConfig::with_omega(0.8);
    let hk = periodic_hcore_kpts(&cell, &prep, &mesh, &hk_cfg).unwrap();
    let full = KRsGdf::build(&cell, &prep, &aux, &mesh, &hk.s, &rsgdf_cfg()).unwrap();
    let v_m = mesh.madelung(&cell).unwrap();
    let j_only = Rc::new(StdCell::new(0));
    let inj = || KPointInjection {
        s: hk.s.clone(),
        h: hk.h.clone(),
        vnn: hk.enn,
        jk: Box::new(KBuiltAlways(
            full.jk_builder_with_madelung(v_m),
            j_only.clone(),
        )),
    };

    let mut ucfg = KUksConfig::new(&cell, ExxDiv::Ewald, "PBE");
    ucfg.kuhf.hcore = hk_cfg;
    ucfg.kuhf.jk = KJkKind::RsGdf;
    ucfg.kuhf.rsgdf = rsgdf_cfg();
    let unew = solve_kuks_on_grid(&cell, &prep, Some(&aux), &mesh, &grid, &ucfg).unwrap();
    let (ukeep, _) =
        solve_kuks_on_grid_keep(&cell, &prep, Some(&aux), &mesh, &grid, &ucfg).unwrap();
    let mut uxc = KPeriodicXcPolarized::new(&cell, &bs, "PBE", &grid, &mesh, &ucfg.xc).unwrap();
    let uold =
        solve_kuks_injected(&cell, &mesh, &ucfg.kuhf.scf, inj(), 2, 1, &mut uxc, 0.0).unwrap();
    eprintln!(
        "UKS PBE: E new {:.15} keep {:.15} old {:.15}; iters {}/{}/{}",
        unew.scf.energy,
        ukeep.scf.energy,
        uold.energy,
        unew.scf.iterations,
        ukeep.scf.iterations,
        uold.iterations
    );
    assert!(uold.converged);
    assert!(j_only.get() > 0, "UKS PBE never took the J-only route");
    assert_eq!(unew.scf.energy.to_bits(), uold.energy.to_bits());
    assert_eq!(ukeep.scf.energy.to_bits(), uold.energy.to_bits());
    assert_eq!(unew.scf.iterations, uold.iterations);

    j_only.set(0);
    let mut rcfg = KRoksConfig::new(&cell, ExxDiv::Ewald, "PBE");
    rcfg.rohf.hcore = hk_cfg;
    rcfg.rohf.jk = KJkKind::RsGdf;
    rcfg.rohf.rsgdf = rsgdf_cfg();
    let rnew = solve_kroks_on_grid(&cell, &prep, Some(&aux), &mesh, &grid, &rcfg).unwrap();
    let (rkeep, _) =
        solve_kroks_on_grid_keep(&cell, &prep, Some(&aux), &mesh, &grid, &rcfg).unwrap();
    let mut rxc = KPeriodicXcPolarized::new(&cell, &bs, "PBE", &grid, &mesh, &rcfg.xc).unwrap();
    let rold = solve_kroks_injected(
        &cell,
        &mesh,
        &rcfg.rohf.scf,
        inj(),
        2,
        1,
        Some(&mut rxc as &mut dyn KPointXcPolarized),
        0.0,
    )
    .unwrap();
    eprintln!(
        "ROKS PBE: E new {:.15} keep {:.15} old {:.15}; iters {}/{}/{}",
        rnew.scf.energy,
        rkeep.scf.energy,
        rold.energy,
        rnew.scf.iterations,
        rkeep.scf.iterations,
        rold.iterations
    );
    assert!(rold.converged);
    assert!(j_only.get() > 0, "ROKS PBE never took the J-only route");
    assert_eq!(rnew.scf.energy.to_bits(), rold.energy.to_bits());
    assert_eq!(rkeep.scf.energy.to_bits(), rold.energy.to_bits());
    assert_eq!(rnew.scf.iterations, rold.iterations);
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn hybrid_energy_is_bitwise_the_k_built_path() {
    check_closed("PBE0");
}

#[test]
fn zero_density_jk_and_xc_are_exactly_zero() {
    let cell = h2_cell(4.0);
    let bs = pyscf_sto3g_h();
    let prep = prep_for(&cell, &bs);
    let aux = aux_of(&cell);
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 2]).unwrap();
    let hk =
        periodic_hcore_kpts(&cell, &prep, &mesh, &PeriodicHcoreConfig::with_omega(0.8)).unwrap();
    let gdf = KRsGdf::build(&cell, &prep, &aux, &mesh, &hk.s, &rsgdf_cfg())
        .unwrap()
        .with_exxdiv(ExxDiv::Ewald);
    assert!(gdf.madelung() != 0.0);
    let n = prep.nbasis();
    let zero: Vec<Array2<Complex64>> = (0..mesh.nk()).map(|_| Array2::zeros((n, n))).collect();
    let one = Complex64::new(1.0, 1.0);
    let mut j: Vec<Array2<Complex64>> = zero.iter().map(|m| m.mapv(|_| one)).collect();
    let mut k = j.clone();
    gdf.jk_builder().build(&zero, &mut j, &mut k).unwrap();
    let all_zero = |v: &[Array2<Complex64>]| {
        v.iter()
            .all(|m| m.iter().all(|z| z.re == 0.0 && z.im == 0.0))
    };
    assert!(all_zero(&j) && all_zero(&k), "J/K of a zero density");

    let grid = PeriodicGrid::uniform(&cell, [GRID; 3]).unwrap();
    for f in ["LDA", "PBE", "SCAN"] {
        let mut x =
            KPeriodicXc::new(&cell, &bs, f, &grid, &mesh, &PeriodicXcConfig::default()).unwrap();
        let (e, v) = KPointXc::build(&mut x, &zero).unwrap();
        assert!(
            e == 0.0 && all_zero(&v),
            "{f}: closed-shell XC of a zero density"
        );
        let mut xp =
            KPeriodicXcPolarized::new(&cell, &bs, f, &grid, &mesh, &PeriodicXcConfig::default())
                .unwrap();
        let (e, va, vb) = xp.build_polarized(&zero, &zero).unwrap();
        assert!(
            e == 0.0 && all_zero(&va) && all_zero(&vb),
            "{f}: open-shell XC of a zero density"
        );
    }
}

#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn dm0_none_is_bitwise_and_a_converged_guess_reconverges() {
    let cell = h2_cell(4.0);
    let bs = pyscf_sto3g_h();
    let prep = prep_for(&cell, &bs);
    let aux = aux_of(&cell);
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 3]).unwrap();
    let mut cfg = krks_cfg(&cell, "PBE");
    cfg.grid.n_radial = 30;
    cfg.grid.n_angular = 110;
    let (a, _) = ferric_pbc::kdft::solve_krks_keep(&cell, &prep, Some(&aux), &mesh, &cfg).unwrap();
    let (b, _) = solve_krks_keep_with_guess(&cell, &prep, Some(&aux), &mesh, &cfg, None).unwrap();
    assert_eq!(a.scf.energy.to_bits(), b.scf.energy.to_bits());
    let (c, _) = solve_krks_keep_with_guess(
        &cell,
        &prep,
        Some(&aux),
        &mesh,
        &cfg,
        Some(&a.scf.densities),
    )
    .unwrap();
    eprintln!(
        "dm0: cold {:.15} ({} it), warm {:.15} ({} it)",
        a.scf.energy, a.scf.iterations, c.scf.energy, c.scf.iterations
    );
    assert!((c.scf.energy - a.scf.energy).abs() < 1e-10);
    assert!(
        c.scf.iterations <= 2,
        "warm start took {} iterations",
        c.scf.iterations
    );
    // A malformed guess is refused.
    let bad = vec![Array2::<Complex64>::zeros((1, 1)); mesh.nk()];
    assert!(solve_krks_keep_with_guess(&cell, &prep, Some(&aux), &mesh, &cfg, Some(&bad)).is_err());
}
