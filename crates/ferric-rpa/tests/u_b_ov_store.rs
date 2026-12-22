//! Open-shell dRPA and SR-MP2 + LR-RPA with both spins' `B(P|ia)` on the
//! tensor store (`ferric_rpa::u_b_ov_store`):
//!
//! * bitwise the same energies in memory, on disk and recomputed, at whole
//!   panels and in several;
//! * a UHF on a closed shell equals the restricted energy;
//! * PySCF's U-RI-RPA for H, OH and CH3 (`scripts/gen_pyscf_u_rpa_ref.py`);
//! * a doublet under a budget the in-core static route refuses;
//! * the erf + terf scan is bitwise the two separate scans, B and T;
//! * a ROHF reference adds the MP2 crate's singles, once and separately; a
//!   UHF one adds nothing.
//!
//! Mutations this catches: a spin counted twice or dropped (closed-shell and
//! PySCF anchors); a tier that changes a panel; the singles folded into the
//! ring energy or added at one scan point only.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::AO_SPILL_LABEL;
use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
use ferric_rpa::rs_mp2_rpa::{
    rs_mp2_lr_rpa_erf_terf_scan, rs_mp2_lr_rpa_r0_scan, rs_mp2_lr_rpa_scan, Attenuator,
    ErfTerfGrid, RsMp2RpaConfig, RsMp2RpaFormulation, RsMp2RpaResult,
};
use ferric_rpa::u_b_ov_store::U_B_OV_LABEL;
use ferric_rpa::{
    run_pdep_rpa_energy, run_u_pdep_rpa, run_u_pdep_rpa_energy, PdepRpaConfig, PdepRpaResult,
    RpaEnergyRoute,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::singles::rohf_singles_energy;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_tensors::store::Tier;
use ferric_testkit::tiers::{
    assert_off_memory_tiers_agree, assert_tiers_agree, policy_lock, Moves,
};

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const NH2: &str = "3\nNH2\nN 0 0 0.150\nH 0 0.800 -0.450\nH 0 -0.800 -0.450\n";
const OH: &str = "2\nOH\nO 0 0 0\nH 0 0 0.97\n";
const CH3: &str = "4\nCH3\nC 0 0 0\nH 1.079 0 0\nH -0.5395 0.934441 0\nH -0.5395 -0.934441 0\n";
const H: &str = "1\nH\nH 0 0 0\n";

const BOTH: [RsMp2RpaFormulation; 2] = [
    RsMp2RpaFormulation::DeltaLr,
    RsMp2RpaFormulation::CoupledRings,
];

/// Both spins' factors and the AO source they stream from.
const STORES: &[Moves<'static>] = &[
    (U_B_OV_LABEL, Tier::Recompute),
    (AO_SPILL_LABEL, Tier::Disk),
];
const FACTORS: &[Moves<'static>] = &[(U_B_OV_LABEL, Tier::Recompute)];

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
}

impl Sys {
    fn new(xyz: &str, mult: usize, obs: &str) -> Self {
        let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        Self { mol, obs, dfbs }
    }

    fn scf(&self, kind: &str) -> ScfResult {
        let op = Operator::coulomb();
        let bounds = SchwarzBounds::compute(op, &self.obs).unwrap();
        let ctx = ParallelContext::default();
        let cfg = RhfConfig::default()
            .with_max_iter(200)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-9);
        let r = match kind {
            "rhf" => solve_rhf(&ctx, &self.mol, &self.obs, op, &bounds, &cfg),
            "uhf" => solve_uhf(&ctx, &self.mol, &self.obs, &bounds, &cfg),
            _ => solve_rohf(&ctx, &self.mol, &self.obs, op, &bounds, &cfg),
        }
        .unwrap();
        assert!(r.converged);
        r
    }

    fn drpa(&self, scf: &ScfResult, cfg: &PdepRpaConfig) -> PdepRpaResult {
        let op = Operator::coulomb();
        let r = run_u_pdep_rpa_energy((&self.mol, &self.obs, &self.dfbs), op, scf, cfg, &COULOMB)
            .unwrap();
        assert_eq!(r.route, RpaEnergyRoute::AuxBasisLogDet);
        r
    }
}

const COULOMB: ferric_mp2::omega_ri::RiFit = ferric_mp2::omega_ri::RiFit::Coulomb;

/// Exact dRPA, `n_points` Gauss-Legendre points.
fn cfg(frozen_core: usize, n_points: usize, budget: Option<usize>) -> PdepRpaConfig {
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points,
            u0: 0.5,
        },
        ..ferric_rpa::energy_route::exact_drpa_config(frozen_core, budget)
    }
}

fn terf_tables() -> bool {
    let found = std::env::var("FERRIC_TERF_TABLE_DIR")
        .map(|d| std::path::Path::new(&d).join("16_4_2.bin").exists())
        == Ok(true);
    if !found {
        eprintln!("SKIP the terf part: FERRIC_TERF_TABLE_DIR tables absent");
    }
    found
}

#[test]
fn u_drpa_is_the_same_bits_in_memory_on_disk_and_recomputed() {
    let s = Sys::new(NH2, 2, "6-31g");
    for kind in ["uhf", "rohf"] {
        let scf = s.scf(kind);
        // 12 points: more than one batch in memory, one sweep off it.
        let e = assert_tiers_agree(&format!("U-dRPA store route, {kind}"), STORES, || {
            vec![s.drpa(&scf, &cfg(1, 12, Some(4_000_000_000))).e_rpa]
        });
        assert!(e[0] < -0.05, "implausible U-dRPA energy {}", e[0]);
    }
}

/// NH2 / aug-cc-pVDZ (naux 84, nov 144 + 111 with one frozen core) at 430 kB:
/// the static route's planes alone, `6 naux² + naux (nov_α + nov_β)` = 510 kB,
/// do not fit and it refuses; the store route holds one occupied orbital per
/// panel, on disk or recomputed, with the same bits, and agrees with the
/// whole-panel energy to rounding (other GEMM shapes).
#[test]
fn a_doublet_runs_under_a_budget_the_static_route_refuses() {
    let s = Sys::new(NH2, 2, "aug-cc-pvdz");
    assert_eq!((s.dfbs.nbasis(), s.obs.nbasis()), (84, 41), "fixture");
    let budget = 430_000;
    let planes = (6 * 84 * 84 + 84 * (4 * 36 + 3 * 37)) * 8;
    assert!(planes > budget, "fixture: {planes}");
    let uhf = s.scf("uhf");
    let tight = cfg(1, 6, Some(budget));
    let op = Operator::coulomb();
    let refused = run_u_pdep_rpa(&s.mol, &s.obs, &s.dfbs, op, &uhf, &tight);
    assert!(refused.is_err(), "the static route ran under {budget} B");
    let e = assert_off_memory_tiers_agree("U-dRPA, 430 kB", FACTORS, || {
        vec![s.drpa(&uhf, &tight).e_rpa]
    })[0];
    let _g = policy_lock();
    let ample = s.drpa(&uhf, &cfg(1, 6, Some(4_000_000_000))).e_rpa;
    assert!((e - ample).abs() < 1e-11, "{e} vs ample {ample}");
}

/// A UHF whose spins coincide gives the closed-shell energy.
#[test]
fn uhf_on_a_closed_shell_is_the_restricted_energy() {
    let s = Sys::new(WATER, 1, "cc-pvdz");
    let _g = policy_lock();
    let c = cfg(0, 20, None);
    let op = Operator::coulomb();
    let e_r = run_pdep_rpa_energy(&s.mol, &s.obs, &s.dfbs, op, &s.scf("rhf"), &c)
        .unwrap()
        .e_rpa;
    let u = s.drpa(&s.scf("uhf"), &c);
    assert!(e_r < -0.1);
    assert!((u.e_rpa - e_r).abs() < 1e-10, "{} vs {e_r}", u.e_rpa);
    assert!(u.e_singles.is_none());
}

/// PySCF U-RI-RPA / cc-pVDZ, cc-pVDZ-RI, all electrons, 20 Gauss-Legendre
/// points at u0 = 0.5. H has no beta electron, so one spin's store is empty.
/// The bar is that of the H value in `u_pdep_rpa.rs`: PySCF's SCF
/// convergence.
#[test]
fn pyscf_u_ri_rpa_values() {
    let _g = policy_lock();
    for (name, xyz, e_scf, e_c) in [
        ("H", H, -0.4992784034, -0.0096018190),
        ("OH", OH, -75.3938389266, -0.1845116418),
        ("CH3", CH3, -39.5638067649, -0.1732762583),
    ] {
        let s = Sys::new(xyz, 2, "cc-pvdz");
        let uhf = s.scf("uhf");
        assert!((uhf.energy - e_scf).abs() < 1e-5, "{name}: {}", uhf.energy);
        let r = s.drpa(&uhf, &cfg(0, 20, None));
        assert!((r.e_rpa - e_c).abs() < 1e-5, "{name}: {} vs {e_c}", r.e_rpa);
    }
}

/// The total on ROHF orbitals minus the rings is the MP2 crate's singles
/// energy, for all electrons and with a frozen core, on both routes; the ring
/// energy is the static route's.
#[test]
fn rohf_singles_are_added_once_and_kept_apart() {
    let _g = policy_lock();
    for (name, xyz) in [("OH", OH), ("CH3", CH3)] {
        let s = Sys::new(xyz, 2, "6-31g");
        let rohf = s.scf("rohf");
        for fc in [0, 1] {
            let singles = rohf_singles_energy(&s.mol, &rohf, fc)
                .unwrap()
                .expect("ROHF orbitals")
                .total();
            assert!(singles < -1e-5, "{name}: vacuous singles {singles}");
            let c = cfg(fc, 20, None);
            let store = s.drpa(&rohf, &c);
            let op = Operator::coulomb();
            let fixed = run_u_pdep_rpa(&s.mol, &s.obs, &s.dfbs, op, &rohf, &c).unwrap();
            assert!((store.e_rpa - fixed.e_rpa).abs() < 1e-10);
            for r in [&store, &fixed] {
                let d = r.e_corr_total() - r.e_rpa;
                assert!((d - singles).abs() < 1e-14, "{name}, fc {fc}: {d}");
                assert_eq!(r.e_singles.map(f64::to_bits), Some(singles.to_bits()));
            }
        }
        let uhf = s.scf("uhf");
        let r = s.drpa(&uhf, &cfg(0, 20, None));
        assert!(r.e_singles.is_none());
        assert_eq!(r.e_corr_total().to_bits(), r.e_rpa.to_bits());
    }
}

/// The numbers a scan point reports, in one list.
fn numbers(rs: &[RsMp2RpaResult]) -> Vec<f64> {
    rs.iter()
        .flat_map(|r| {
            [
                r.e_corr,
                r.total_energy,
                r.e_mp2_full,
                r.e_sr_mp2,
                r.e_lr_mp2,
                r.e_dmp2_lr,
            ]
            .into_iter()
            .chain(r.e_drpa_lr)
            .chain(r.e_delta_drpa_full)
            .chain(r.e_delta_drpa_sr)
        })
        .collect()
}

fn scan_cfg(attenuator: Attenuator) -> RsMp2RpaConfig {
    RsMp2RpaConfig {
        attenuator,
        frozen_core: 1,
        drpa: cfg(1, 10, Some(4_000_000_000)),
        ..Default::default()
    }
}

/// B and T of a doublet: the erf + terf run returns the erf scan and the r0
/// scan bit for bit, on every tier, and on ROHF orbitals every point carries
/// the same singles.
#[test]
fn open_shell_erf_terf_scan_is_bitwise_the_separate_scans() {
    if !terf_tables() {
        return;
    }
    let s = Sys::new(NH2, 2, "6-31g");
    let (omegas, r0s) = ([0.2, 0.4], [2.0, 3.18]);
    let grid = || ErfTerfGrid {
        omegas: &omegas,
        r0s: &r0s,
    };
    for kind in ["uhf", "rohf"] {
        let scf = s.scf(kind);
        let combined = || {
            let base = scan_cfg(Attenuator::Erf);
            rs_mp2_lr_rpa_erf_terf_scan(&s.mol, &s.obs, &s.dfbs, &scf, &base, grid(), &BOTH)
                .unwrap()
        };
        let all = assert_tiers_agree(&format!("erf + terf scan, {kind}"), STORES, || {
            let (erf, terf) = combined();
            let mut v = numbers(&erf);
            v.extend(numbers(&terf));
            v
        });
        let _g = policy_lock();
        let (erf, terf) = combined();
        let erf_ref = rs_mp2_lr_rpa_scan(
            &s.mol,
            &s.obs,
            &s.dfbs,
            &scf,
            &scan_cfg(Attenuator::Erf),
            &omegas,
            &BOTH,
        )
        .unwrap();
        let terf_ref = rs_mp2_lr_rpa_r0_scan(
            &s.mol,
            &s.obs,
            &s.dfbs,
            &scf,
            &scan_cfg(Attenuator::Terf),
            &r0s,
            &BOTH,
        )
        .unwrap();
        let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        assert_eq!(bits(numbers(&erf)), bits(numbers(&erf_ref)), "{kind} erf");
        assert_eq!(
            bits(numbers(&terf)),
            bits(numbers(&terf_ref)),
            "{kind} terf"
        );
        assert_eq!(all.len(), numbers(&erf).len() + numbers(&terf).len());
        assert_ne!(erf[0].e_corr, terf[0].e_corr, "the splits must differ");

        let singles = rohf_singles_energy(&s.mol, &scf, 1)
            .unwrap()
            .map(|e| e.total());
        assert_eq!(singles.is_some(), kind == "rohf");
        for r in erf.iter().chain(&terf) {
            assert_eq!(r.e_singles, singles);
            let total = scf.energy + r.e_corr + singles.unwrap_or(0.0);
            assert!((r.total_energy - total).abs() < 1e-11);
        }
    }
}
