//! The standalone exact dRPA (`run_pdep_rpa_energy`, the CLI's `kind =
//! "drpa"`) is charged and built like one operator of the rs-mp2-rpa scan:
//! the AO tensor at the tier the budget admits, dropped before the dRPA phase.
//!
//! # What is claimed
//!
//! 1. INVARIANT. On the same system and budget, the standalone charge never
//!    exceeds the scan's Coulomb stage (`scan_charge_for`), and they plan the
//!    same AO tier and the same persistent planes. The standalone run has no
//!    spin phase, so it is never larger. (Before this, the standalone charge
//!    held the AO tensor in core on top of every other plane.)
//! 2. A shape the in-core charge refuses is admitted at the packed and spill
//!    tiers: the budget is scaled below the old charge, not the system grown.
//! 3. At an ample budget the energy is bitwise the in-core path (the public
//!    pieces called with the full budget). The packed and spilled runs agree
//!    with it to `TIER_BAR`.
//!
//! # The bar (claim 3)
//!
//! Only `b = F (Q|ia)` depends on the tier: the stream sums the same `naux`
//! terms in different groupings (see `rs_mp2_rpa_spill_tier.rs`, which
//! derives the elementwise bound `2 γ_naux |F||raw|` and propagates it to the
//! energies). Here the observed spread (1e-16 to 2e-16 Ha on the water dimer) is recorded and the bar is stated at
//! 1e-12 Ha, three orders under the 1e-9 `e_conv` any caller applies to a
//! dRPA energy and in line with the scan test's measured tier agreement.
//!
//! # Mutation
//!
//! `closed_shell_charge_of` charging `ao_tensor_bytes` in core whatever the
//! tier makes claim 1 fail (`total` above the scan's) and claim 2 fail (the
//! spill-tier budget is refused).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::jk_storage::Tier;
use ferric_mp2::rimp2::{compute_rpa_intermediates, RiMp2Config};
use ferric_rpa::budget::{closed_shell_run_charge, EnergyRoutePlanes, PeakEstimateShape};
use ferric_rpa::energy_route::{
    aux_route_charge, exact_drpa_config, run_pdep_rpa_energy,
    run_pdep_rpa_energy_from_intermediates,
};
use ferric_rpa::rs_mp2_rpa::{scan_charge_for, RsMp2RpaConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;

/// Fixed so the per-worker terms do not read the machine.
const WORKERS: usize = 2;
const AMPLE: usize = 1 << 40;
const FROZEN: usize = 2;
/// Stated in the module docs.
const TIER_BAR: f64 = 1e-12;

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ScfResult,
}

fn setup() -> Sys {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/molecules/s22/water_dimer.xyz");
    let mol = Molecule::parse_xyz(&std::fs::read_to_string(p).unwrap(), 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("aug-cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("aug-cc-pvdz-rifit").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        Operator::coulomb(),
        &bounds,
        &RhfConfig::default()
            .with_max_iter(400)
            .with_energy_conv(1e-11)
            .with_density_conv(1e-10),
    )
    .unwrap();
    assert!(rhf.converged);
    Sys {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

fn pool() -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build()
        .unwrap()
}

fn drpa_cfg(budget: usize) -> ferric_rpa::PdepRpaConfig {
    exact_drpa_config(FROZEN, Some(budget))
}

fn standalone(sys: &Sys, budget: usize) -> ferric_rpa::budget::ScanCharge {
    aux_route_charge(&sys.mol, &sys.obs, &sys.dfbs, &drpa_cfg(budget)).unwrap()
}

fn scan(sys: &Sys, budget: usize) -> ferric_rpa::budget::ScanCharge {
    let mut cfg = RsMp2RpaConfig {
        frozen_core: FROZEN,
        ..Default::default()
    };
    cfg.drpa.memory_budget_bytes = Some(budget);
    scan_charge_for(&sys.mol, &sys.obs, &sys.dfbs, &cfg)
        .unwrap()
        .1
}

/// The largest budget at or below the in-core need whose planned tier is
/// `tier`, scanning down in 2% steps.
fn budget_for(sys: &Sys, tier: Tier) -> usize {
    let full = standalone(sys, AMPLE);
    assert_eq!(full.ao_tier, Tier::InCore);
    let mut b = full.total;
    while b > full.persistent {
        let c = standalone(sys, b);
        if c.ao_tier == tier && c.total <= b {
            return b;
        }
        b = b * 49 / 50;
    }
    panic!("no admitted budget reaches the {tier:?} tier");
}

/// Claim 1.
#[test]
fn the_standalone_charge_never_exceeds_the_scan_coulomb_stage() {
    let sys = setup();
    pool().install(|| {
        let full = standalone(&sys, AMPLE).total;
        let mut checked = 0;
        for k in 0..60 {
            let b = full * (100 - k) / 100;
            let (a, s) = (standalone(&sys, b), scan(&sys, b));
            assert_eq!(a.ao_tier, s.ao_tier, "tier at {b}");
            assert_eq!(a.persistent, s.persistent, "persistent at {b}");
            assert_eq!(a.ao_resident, s.ao_resident, "AO plane at {b}");
            assert!(
                a.total <= s.total,
                "standalone {} B exceeds the scan's Coulomb stage {} B at budget {b}",
                a.total,
                s.total
            );
            checked += 1;
        }
        assert_eq!(checked, 60);
        // REACHABILITY: the sweep crosses all three tiers.
        for tier in [Tier::InCore, Tier::InCorePacked, Tier::Spill] {
            let _ = budget_for(&sys, tier);
        }
    });
}

/// Claim 2: scale the budget, not the system.
#[test]
fn a_shape_the_in_core_charge_refuses_is_admitted_at_the_spill_tier() {
    let sys = setup();
    pool().install(|| {
        let nocc = (sys.mol.nelec() as usize) / 2;
        let shape = PeakEstimateShape {
            naux: sys.dfbs.nbasis(),
            nocc: nocc - FROZEN,
            nvir: sys.obs.nbasis() - nocc,
            n_quad: 20,
            n_workers: WORKERS,
            n_keep: sys.dfbs.nbasis(),
            grid: None,
            need_inv_dielectric: false,
            nao: sys.obs.nbasis(),
        };
        let nov = shape.nocc * shape.nvir;
        // The charge this run had before the tiers: every plane plus the
        // in-core AO tensor, with the scratch at the narrowest width.
        let old = closed_shell_run_charge(shape, EnergyRoutePlanes::AuxBasisLogDet, 1).total;
        for tier in [Tier::InCorePacked, Tier::Spill] {
            let b = budget_for(&sys, tier);
            let c = standalone(&sys, b);
            assert!(c.total <= b, "{tier:?}: charge {} over budget {b}", c.total);
            assert!(
                old > b,
                "{tier:?}: the old in-core charge {old} B must refuse {b} B (vacuous otherwise; nov = {nov})"
            );
            // And the run is admitted and completes at that budget.
            let e = run_pdep_rpa_energy(
                &sys.mol,
                &sys.obs,
                &sys.dfbs,
                Operator::coulomb(),
                &sys.rhf,
                &drpa_cfg(b),
            );
            assert!(e.is_ok(), "{tier:?} at {b} B refused: {:?}", e.err());
        }
    });
}

/// Claim 3.
#[test]
fn ample_budget_is_bitwise_in_core_and_tiers_agree() {
    let sys = setup();
    pool().install(|| {
        let run = |b: usize| {
            run_pdep_rpa_energy(
                &sys.mol,
                &sys.obs,
                &sys.dfbs,
                Operator::coulomb(),
                &sys.rhf,
                &drpa_cfg(b),
            )
            .unwrap()
            .e_rpa
        };
        // The pre-change pieces: intermediates built at the full budget, then
        // the routed energy.
        let ri = RiMp2Config {
            frozen_core: FROZEN,
            memory_budget_bytes: Some(AMPLE),
            ..Default::default()
        };
        let it = compute_rpa_intermediates(
            &sys.mol,
            &sys.obs,
            &sys.dfbs,
            Operator::coulomb(),
            &sys.rhf,
            &ri,
        )
        .unwrap();
        let reference = run_pdep_rpa_energy_from_intermediates(
            &it,
            &sys.mol,
            &sys.obs,
            &sys.dfbs,
            Operator::coulomb(),
            &sys.rhf,
            &drpa_cfg(AMPLE),
        )
        .unwrap()
        .e_rpa;
        let ample = run(AMPLE);
        assert_eq!(ample.to_bits(), reference.to_bits(), "in-core tier");
        for tier in [Tier::InCorePacked, Tier::Spill] {
            let b = budget_for(&sys, tier);
            assert_eq!(standalone(&sys, b).ao_tier, tier);
            let e = run(b);
            let d = (e - ample).abs();
            eprintln!("{tier:?}: |dE| = {d:.3e} Ha at budget {b} B");
            assert!(d <= TIER_BAR, "{tier:?}: |dE| = {d:e} > {TIER_BAR:e}");
        }
    });
}
