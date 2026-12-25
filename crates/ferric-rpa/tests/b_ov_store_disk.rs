//! Memory == disk == recompute, bit for bit, for the ferric-rpa consumers of
//! the tensor store (`ferric_tensors::store`):
//!
//! * `B(P|ia)` itself, streamed from a real AO source into ov panels
//!   (`b_ov_store::BOvPanels::build`) held in memory, on disk and recomputed;
//! * the closed-shell dRPA energy on the aux-basis log-det route under
//!   `storage = "memory"` (the in-core route), `"disk"` and `"recompute"` (the
//!   store route, `B` on disk or regenerated per panel, the frequency loop
//!   panel-outer), at a full-width panel and at a budget whose loop is
//!   panelled;
//! * the exchange variants (RPAx, SOSEX, ...), whose AO source leaves memory
//!   under `storage = "disk"` / `"recompute"`;
//! * unrestricted dRPA on the static route (its AO source leaves memory) and
//!   SR-MP2 + LR-RPA (closed shell: the AO source; open shell: both spins'
//!   `B` too). The open-shell store route has `u_b_ov_store.rs`.
//!
//! The panel width and the stream's chunks are functions of the shape and
//! the budget alone, never of the tier. Every energy test goes through
//! `ferric_testkit::tiers`, which checks that the named tensor left memory
//! (and, at the tight budget, that it was read in several panels).
//!
//! About 10 s.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::{ThreeIndexSource, AO_SPILL_LABEL};
use ferric_rpa::b_ov_store::BOvPanels;
use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
use ferric_rpa::rs_mp2_rpa::{rs_mp2_lr_rpa, RsMp2RpaConfig, RsMp2RpaFormulation};
use ferric_rpa::{
    run_pdep_rpa_energy, run_rpa_variants, run_u_pdep_rpa, PdepRpaConfig, RpaVariantsConfig,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_tensors::store::{Residency, StoragePolicy, Tier};
use ferric_testkit::tiers::{
    assert_off_memory_tiers_agree, assert_tiers_agree, placed_under, policy_lock, Moves,
};
use ndarray::s;

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";

const NH2: &str = "3\nNH2\nN 0 0 0.150\nH 0 0.800 -0.450\nH 0 -0.800 -0.450\n";

/// `B(P|ia)` of the closed-shell dRPA.
const B_OV: &[Moves<'static>] = &[("B(P|ia) [ov panel][P][ia]", Tier::Recompute)];
/// Families whose AO source is what leaves memory; it spills to disk under
/// `storage = "recompute"` too.
const AO_SOURCE: &[Moves<'static>] = &[(AO_SPILL_LABEL, Tier::Disk)];
/// The open-shell scan: the AO source and both spins' `B`.
const U_SCAN: &[Moves<'static>] = &[
    (AO_SPILL_LABEL, Tier::Disk),
    (ferric_rpa::u_b_ov_store::U_B_OV_LABEL, Tier::Recompute),
];

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ScfResult,
}

fn water(obs: &str) -> Sys {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default().with_density_conv(1e-9);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(rhf.converged);
    Sys {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

/// `B(P|ia)` streamed from the AO source into ov panels has the same bits in
/// memory, on disk and recomputed, and it is the one-pass build's `B`: to the
/// bit in panels of whole blocks of the sum over them (256 columns), which cut
/// an orbital here, and to rounding in narrower ones, which form their own
/// orbitals alone.
#[test]
fn stored_b_ov_is_the_same_bits_on_every_tier() {
    let s = water("aug-cc-pvtz");
    let fc = 1;
    let nocc_total = 5;
    let c = s.rhf.mos_r();
    let c_occ = c.slice(s![.., fc..nocc_total]).to_owned();
    let c_vir = c.slice(s![.., nocc_total..]).to_owned();
    let nvir = c_vir.ncols();
    let op = Operator::coulomb();
    let m = ferric_mo::metric_factor::MetricFactor::for_operator(op, &s.dfbs)
        .unwrap()
        .into_matrix()
        .unwrap();
    let mut src = ThreeIndexSource::build(op, &s.obs, &s.dfbs, 1 << 30).unwrap();
    let one_pass =
        ferric_mo::mo_stream::stream_dressed_mo_band(&mut src, &m, &c_occ, &c_vir, None).unwrap();
    assert!(4 * nvir > 256 && 256 % nvir != 0, "one block, cut orbitals");
    for width in [4 * nvir, 256, 2 * nvir, nvir + 5] {
        let mut dense = Vec::new();
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            let r = Residency {
                tier,
                panel_rows: 1,
            };
            let mut b = BOvPanels::build(&mut src, &m, (&c_occ, &c_vir), width, &r).unwrap();
            assert_eq!(b.tier(), tier);
            dense.push(b.to_dense().unwrap());
        }
        for (k, d) in dense.iter().enumerate().skip(1) {
            assert!(
                d.iter()
                    .zip(&dense[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "W = {width}: tier {k} differs from memory"
            );
        }
        let worst = dense[0]
            .iter()
            .zip(&one_pass)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let scale = one_pass.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let same = dense[0]
            .iter()
            .zip(&one_pass)
            .filter(|(a, b)| a.to_bits() == b.to_bits())
            .count();
        eprintln!(
            "W = {width}: stored vs one-pass B max |diff| {worst:.3e} (max |B| {scale:.3e}), \
             {same}/{} elements bit-identical",
            one_pass.len()
        );
        if width >= 256 {
            assert_eq!(same, one_pass.len(), "W = {width}");
        }
        // Rounding of an nao-long sum twice over: far below 1e-12 of |B|.
        assert!(worst <= 1e-12 * scale, "W = {width}: {worst:e}");
    }
}

fn drpa(s: &Sys, cfg: &PdepRpaConfig) -> f64 {
    let r = run_pdep_rpa_energy(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), &s.rhf, cfg).unwrap();
    assert_eq!(r.route, ferric_rpa::RpaEnergyRoute::AuxBasisLogDet);
    r.e_rpa
}

/// Exact dRPA of water on the aux-basis log-det route.
fn drpa_cfg(budget: Option<usize>) -> PdepRpaConfig {
    PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 6,
            u0: 0.5,
        },
        ..ferric_rpa::energy_route::exact_drpa_config(1, budget)
    }
}

/// dRPA with `B(P|ia)` in one panel (4 GB): the in-core route, `B` on disk
/// and `B` recomputed give the same energy bits. One panel holds every
/// occupied orbital, so its AO stream is the in-core build's.
#[test]
fn drpa_energy_is_the_same_bits_in_memory_on_disk_and_recomputed() {
    let s = water("cc-pvdz");
    let e = assert_tiers_agree("dRPA", B_OV, || {
        vec![drpa(&s, &drpa_cfg(Some(4_000_000_000)))]
    });
    assert!(e[0] < -0.1, "implausible dRPA energy {}", e[0]);
}

/// At 900 kB water/cc-pVDZ (naux 84, nov 76 with one frozen core) panels its
/// in-core frequency loop (8 nominal workers of (84 W + 84^2) f64 leave
/// W < nov). `B` on disk and recomputed in the same panels give the same
/// bits; the in-core route builds `B` in one AO pass instead of one per panel,
/// a GEMM of another shape, so it agrees to rounding only.
#[test]
fn drpa_energy_in_several_panels_is_the_same_bits_on_disk_and_recomputed() {
    let s = water("cc-pvdz");
    let run = || vec![drpa(&s, &drpa_cfg(Some(900_000)))];
    let e = assert_off_memory_tiers_agree("dRPA, 900 kB", B_OV, run)[0];
    let _g = policy_lock();
    let panelled = ferric_rpa::energy::panelled_frequency_loop_count();
    let e_mem = placed_under(StoragePolicy::Memory, run).0[0];
    assert!(
        ferric_rpa::energy::panelled_frequency_loop_count() > panelled,
        "the in-core loop did not panel"
    );
    assert!((e - e_mem).abs() < 1e-12, "{e} vs in-core {e_mem}");
}

/// The exchange variants (RPAx, SOSEX, ...) with their AO source out of
/// memory give the in-core energies to the last bit.
#[test]
fn exchange_variant_energies_are_the_same_bits_with_the_ao_source_out_of_memory() {
    let s = water("6-31g");
    let cfg = RpaVariantsConfig {
        frozen_core: 1,
        ..Default::default()
    };
    let e = assert_tiers_agree("RPA exchange variants", AO_SOURCE, || {
        let r = run_rpa_variants(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), &s.rhf, &cfg);
        let r = r.unwrap();
        ferric_rpa::RpaVariant::ALL
            .into_iter()
            .filter_map(|v| r.energy(v))
            .collect()
    });
    assert!(e.len() >= 4, "only {} variants compared", e.len());
}

/// The NH2 doublet in 6-31G on a UHF or ROHF reference.
fn nh2(rohf: bool) -> Sys {
    let mol = Molecule::parse_xyz(NH2, 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default().with_max_iter(200);
    let scf = if rohf {
        solve_rohf(&ctx, &mol, &obs, op, &bounds, &cfg)
    } else {
        solve_uhf(&ctx, &mol, &obs, &bounds, &cfg)
    }
    .unwrap();
    assert!(scf.converged);
    Sys {
        mol,
        obs,
        dfbs,
        rhf: scf,
    }
}

#[test]
fn unrestricted_drpa_energy_is_the_same_bits_with_the_ao_source_out_of_memory() {
    for rohf in [false, true] {
        let s = nh2(rohf);
        let cfg = drpa_cfg(None);
        let e = assert_tiers_agree(&format!("U-dRPA, ROHF {rohf}"), AO_SOURCE, || {
            let r = run_u_pdep_rpa(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), &s.rhf, &cfg);
            vec![r.unwrap().e_rpa]
        });
        assert!(e[0] < -0.05, "implausible U-dRPA energy {}", e[0]);
    }
}

#[test]
fn sr_mp2_lr_rpa_energy_is_the_same_bits_with_the_ao_source_out_of_memory() {
    for (what, s, moves) in [
        ("RHF", water("6-31g"), AO_SOURCE),
        ("UHF", nh2(false), U_SCAN),
    ] {
        for formulation in [
            RsMp2RpaFormulation::DeltaLr,
            RsMp2RpaFormulation::CoupledRings,
        ] {
            let cfg = RsMp2RpaConfig {
                frozen_core: 1,
                formulation,
                drpa: drpa_cfg(None),
                ..Default::default()
            };
            let label = format!("SR-MP2+LR-RPA {formulation:?}, {what}");
            assert_tiers_agree(&label, moves, || {
                let r = rs_mp2_lr_rpa(&s.mol, &s.obs, &s.dfbs, &s.rhf, &cfg).unwrap();
                vec![r.e_corr, r.e_sr_mp2, r.e_mp2_full]
            });
        }
    }
}
