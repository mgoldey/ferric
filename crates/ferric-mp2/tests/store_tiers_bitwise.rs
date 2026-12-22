//! Every RI-MP2 energy and gradient has the same bits with its tensors in
//! memory, on scratch disk and recomputed (`[memory] storage`), and each run
//! is checked to have put them there (`ferric_testkit::tiers`).
//!
//! Covered here: RI-MP2 (Coulomb, erfc, terfc), SCS-MP2 and SCS-MP2(2terfc)
//! energies on RHF, UHF and ROHF references and their gradients on RHF and
//! UHF, the static relaxed density, OO-RI-MP2 (energy and gradient), Laplace
//! MP2 and omega-RI-CDD-MP2. The direct LMP2 is covered in `src/lmp2_direct.rs`,
//! LCCD in `ferric-cc/tests/store_tiers_bitwise.rs`.
//!
//! A tensor that fits in memory is read in one panel on every tier, so the
//! `*_in_several_panels` tests shrink the budget below the in-memory floor and
//! compare disk with recompute there. The panelled `t2` and `b_full` of the
//! gradients are compared on all three tiers at fixed panel heights by the
//! `store_tests` module of `src/rimp2.rs`.
//!
//! About 10 s (water and NH2 in 6-31G, one energy in cc-pVDZ).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::AO_SPILL_LABEL;
use ferric_mp2::att_rimp2_gradient::{
    att_rimp2_gradient_analytical, terfc_rimp2_gradient_analytical,
    u_att_rimp2_gradient_analytical, u_terfc_rimp2_gradient_analytical,
};
use ferric_mp2::attenuated::AttenuatedMp2Config;
use ferric_mp2::cpks_polar::static_relaxed_density_ao;
use ferric_mp2::gradient::{rimp2_gradient_analytical, scs_mp2_gradient_analytical};
use ferric_mp2::laplace::laplace_ri_mp2;
use ferric_mp2::omega_ri_cdd::{omega_ri_cdd_mp2, OmegaRiCddConfig};
use ferric_mp2::oo_rimp2::{oo_ri_mp2, OoRiMp2Config, B_FULL_LABEL};
use ferric_mp2::oo_rimp2_gradient::oo_ri_mp2_gradient;
use ferric_mp2::rimp2::RiMp2Config;
use ferric_mp2::scs::{scs_mp2, scs_mp2_2terfc, ScsMp2Config, ScsMp2TerfcConfig};
use ferric_mp2::scs_2terfc_gradient::{
    scs_mp2_2terfc_gradient_analytical, u_scs_mp2_2terfc_gradient_analytical,
};
use ferric_mp2::u_oo_rimp2::{u_oo_ri_mp2, UOoRiMp2Config};
use ferric_mp2::u_rimp2::ri_mp2_spin_components_any;
use ferric_mp2::u_rimp2_gradient::u_rimp2_gradient_analytical;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_testkit::paths::use_terf_tables;
use ferric_testkit::tiers::{assert_off_memory_tiers_agree, assert_tiers_agree, Moves, Tier};
use ndarray::Array2;

const WATER: &str = "3\nwater\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
const NH2: &str = "3\nNH2\nN 0 0 0.150\nH 0 0.800 -0.450\nH 0 -0.800 -0.450\n";

/// The AO `(P|mn)` integrals every factor is streamed from: on scratch disk
/// under both `disk` and `recompute`.
const AO: Moves<'static> = (AO_SPILL_LABEL, Tier::Disk);
/// The dressed occupied-virtual factor of the energies.
const B_OV: &[Moves<'static>] = &[("RI-MP2 B(P|ia) occupied panels", Tier::Recompute), AO];
const U_B_OV: &[Moves<'static>] = &[("U-RI-MP2 B(P|ia) occupied panels", Tier::Recompute), AO];
/// The factor of the Laplace pair loop.
const LAPLACE: &[Moves<'static>] = &[("Laplace-MP2", Tier::Recompute), AO];
/// The dressed factor and its pseudo-MO transform at each point.
const CDD: &[Moves<'static>] = &[
    ("omega-RI-CDD B(P|ia)", Tier::Recompute),
    ("omega-RI-CDD B(t)", Tier::Recompute),
    AO,
];
/// The amplitudes and the all-orbital factor of the closed-shell Lagrangian.
const T2_AND_B_FULL: &[Moves<'static>] = &[
    ("MP2 t2 occupied slabs", Tier::Recompute),
    (B_FULL_LABEL, Tier::Recompute),
    AO,
];
/// The open-shell gradient keeps `t_aa`, `t_bb`, `t_ab` in memory.
const B_FULL: &[Moves<'static>] = &[(B_FULL_LABEL, Tier::Recompute), AO];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ref {
    Rhf,
    Uhf,
    Rohf,
}

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    bounds: SchwarzBounds,
    scf: ScfResult,
}

/// Water (RHF) or the NH2 doublet (UHF, ROHF) with a converged reference.
fn system(reference: Ref, obs: &str) -> Sys {
    use_terf_tables();
    let mol = match reference {
        Ref::Rhf => Molecule::parse_xyz(WATER, 0, 1),
        _ => Molecule::parse_xyz(NH2, 0, 2),
    }
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8);
    let scf = match reference {
        Ref::Rhf => solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg),
        Ref::Uhf => solve_uhf(&ctx, &mol, &obs, &bounds, &cfg),
        Ref::Rohf => solve_rohf(&ctx, &mol, &obs, op, &bounds, &cfg),
    }
    .unwrap();
    assert!(scf.converged, "{reference:?} reference");
    Sys {
        mol,
        obs,
        dfbs,
        bounds,
        scf,
    }
}

fn ri() -> RiMp2Config {
    RiMp2Config {
        frozen_core: 1,
        ..Default::default()
    }
}

fn att() -> AttenuatedMp2Config {
    AttenuatedMp2Config {
        frozen_core: 1,
        ..Default::default()
    }
}

fn scs_2terfc() -> ScsMp2TerfcConfig {
    ScsMp2TerfcConfig {
        frozen_core: 1,
        ..Default::default()
    }
}

/// 1.05 Å in Bohr.
fn terfc() -> Operator {
    Operator::terfc(1.05 / 0.529_177_210_92)
}

fn flat(g: Array2<f64>) -> Vec<f64> {
    assert!(
        g.iter().any(|x| x.abs() > 1e-3),
        "a vanishing gradient tests nothing"
    );
    g.iter().copied().collect()
}

fn components(s: &Sys, op: Operator, cfg: &RiMp2Config) -> Vec<f64> {
    let e = ri_mp2_spin_components_any(&s.mol, &s.obs, &s.dfbs, op, &s.scf, cfg).unwrap();
    assert!(e.e_total < -1e-3, "{op:?}: {}", e.e_total);
    vec![e.e_os, e.e_ss, e.e_total]
}

/// The panelled values `tight` against the in-memory ones `whole`. Disk and
/// recompute read the same panels, so an error at a panel boundary would pass
/// their comparison with each other. Nothing here is iterative, so only
/// rounding separates the two: `1e-12`, relative above 1.
fn assert_panels_match_whole(what: &str, tight: &[f64], whole: &[f64]) {
    assert_eq!(tight.len(), whole.len(), "{what}");
    for (a, b) in tight.iter().zip(whole) {
        let bar = 1e-12 * b.abs().max(1.0);
        assert!((a - b).abs() <= bar, "{what}: {tight:?} vs {whole:?}");
    }
}

/// One molecule per reference; every energy on it.
#[test]
fn mp2_energies() {
    for (reference, moves) in [(Ref::Rhf, B_OV), (Ref::Uhf, U_B_OV), (Ref::Rohf, U_B_OV)] {
        let s = system(reference, "6-31g");
        for op in [Operator::coulomb(), Operator::erfc(0.4), terfc()] {
            assert_tiers_agree(&format!("{reference:?} RI-MP2 {op:?}"), moves, || {
                components(&s, op, &ri())
            });
        }
        assert_tiers_agree(&format!("{reference:?} SCS-MP2"), moves, || {
            let cfg = ScsMp2Config {
                frozen_core: 1,
                ..Default::default()
            };
            let r = scs_mp2(&s.mol, &s.obs, &s.dfbs, &s.scf, &cfg).unwrap();
            vec![r.total_energy, r.scs_corr]
        });
        assert_tiers_agree(&format!("{reference:?} SCS-MP2(2terfc)"), moves, || {
            let r = scs_mp2_2terfc(&s.mol, &s.obs, &s.dfbs, &s.scf, &scs_2terfc()).unwrap();
            vec![r.total_energy, r.scs_corr]
        });
    }
}

/// Below the in-memory floor (`B(P|ia)` of both spins beside one pair-loop
/// worker) the factor is read a panel of occupied orbitals at a time.
#[test]
fn mp2_energies_in_several_panels() {
    for (reference, moves) in [(Ref::Rhf, B_OV), (Ref::Uhf, U_B_OV), (Ref::Rohf, U_B_OV)] {
        let s = system(reference, "cc-pvdz");
        let n = s.obs.nbasis();
        let occ: &[usize] = match reference {
            Ref::Rhf => &[5],
            _ => &[5, 4],
        };
        let ov: usize = occ.iter().map(|o| o * (n - o)).sum();
        let worker = 5 * (n - 4) * (n - 4);
        let cfg = RiMp2Config {
            memory_budget_bytes: Some(8 * (4 * s.dfbs.nbasis() * ov / 5 + worker)),
            ..Default::default()
        };
        let what = format!("{reference:?} RI-MP2, tight");
        let run = |cfg: &RiMp2Config| components(&s, Operator::coulomb(), cfg);
        let whole = assert_tiers_agree(&what, moves, || run(&RiMp2Config::default()));
        let tight = assert_off_memory_tiers_agree(&what, moves, || run(&cfg));
        assert_panels_match_whole(&what, &tight, &whole);
    }
}

/// Laplace MP2 and omega-RI-CDD-MP2 (screened and truncated, so that the kept
/// sets are part of the comparison), whole and below the in-memory floor.
#[test]
fn laplace_energies() {
    let s = system(Ref::Rhf, "cc-pvdz");
    let (no, nx, op) = (5, s.dfbs.nbasis(), Operator::coulomb());
    let nv = s.obs.nbasis() - no;
    let laplace = |budget| {
        let r = laplace_ri_mp2(&s.mol, &s.obs, &s.dfbs, op, &s.scf, 5, 0, budget).unwrap();
        vec![r.mp2_corr, r.e_os, r.e_ss]
    };
    let cdd = |budget| {
        let cfg = OmegaRiCddConfig {
            n_quad: 5,
            schwarz_thresh: 1e-8,
            pair_thresh: 1e-10,
            memory_budget_bytes: budget,
            ..Default::default()
        };
        let r = omega_ri_cdd_mp2(&s.mol, &s.obs, &s.dfbs, op, &s.scf, &cfg).unwrap();
        vec![r.e_coulomb, r.e_exchange.unwrap(), r.exchange_range_work]
    };
    let laplace_whole = assert_tiers_agree("Laplace-MP2", LAPLACE, || laplace(None));
    let cdd_whole = assert_tiers_agree("omega-RI-CDD-MP2", CDD, || cdd(None));
    // Four fifths of what the tensors need, beside one worker.
    let tensor = 4 * nx * no * nv / no;
    let tight = Some(8 * (tensor + no * nv * nv + 8 * nv));
    let got = assert_off_memory_tiers_agree("Laplace-MP2, tight", LAPLACE, || laplace(tight));
    assert_panels_match_whole("Laplace-MP2, tight", &got, &laplace_whole);
    let tight = Some(8 * (2 * tensor + nv * nv.max(2 * no) + 2 * nx * nx));
    let got = assert_off_memory_tiers_agree("omega-RI-CDD-MP2, tight", CDD, || cdd(tight));
    assert_panels_match_whole("omega-RI-CDD-MP2, tight", &got, &cdd_whole);
}

#[test]
fn rhf_gradients() {
    let s = system(Ref::Rhf, "6-31g");
    let (mol, obs, dfbs, bounds, rhf) = (&s.mol, &s.obs, &s.dfbs, &s.bounds, &s.scf);
    let c = Operator::coulomb();
    assert_tiers_agree("RI-MP2 gradient", T2_AND_B_FULL, || {
        flat(rimp2_gradient_analytical(mol, obs, dfbs, c, bounds, rhf, &ri(), None).unwrap())
    });
    assert_tiers_agree("SCS-MP2 gradient", T2_AND_B_FULL, || {
        let cfg = ScsMp2Config {
            frozen_core: 1,
            ..Default::default()
        };
        flat(scs_mp2_gradient_analytical(mol, obs, dfbs, c, bounds, rhf, &cfg, None).unwrap())
    });
    assert_tiers_agree("erfc RI-MP2 gradient", T2_AND_B_FULL, || {
        flat(att_rimp2_gradient_analytical(mol, obs, dfbs, bounds, rhf, &att(), None).unwrap())
    });
    assert_tiers_agree("terfc RI-MP2 gradient", T2_AND_B_FULL, || {
        let g = terfc_rimp2_gradient_analytical(mol, obs, dfbs, bounds, rhf, terfc(), &ri(), None);
        flat(g.unwrap())
    });
    assert_tiers_agree("SCS-MP2(2terfc) gradient", T2_AND_B_FULL, || {
        let g =
            scs_mp2_2terfc_gradient_analytical(mol, obs, dfbs, bounds, rhf, &scs_2terfc(), None);
        flat(g.unwrap())
    });
}

#[test]
fn uhf_gradients() {
    let s = system(Ref::Uhf, "6-31g");
    let (mol, obs, dfbs, bounds, uhf) = (&s.mol, &s.obs, &s.dfbs, &s.bounds, &s.scf);
    let c = Operator::coulomb();
    assert_tiers_agree("U-RI-MP2 gradient", B_FULL, || {
        flat(u_rimp2_gradient_analytical(mol, obs, dfbs, c, bounds, uhf, &ri(), None).unwrap())
    });
    assert_tiers_agree("erfc U-RI-MP2 gradient", B_FULL, || {
        flat(u_att_rimp2_gradient_analytical(mol, obs, dfbs, bounds, uhf, &att(), None).unwrap())
    });
    assert_tiers_agree("terfc U-RI-MP2 gradient", B_FULL, || {
        let g =
            u_terfc_rimp2_gradient_analytical(mol, obs, dfbs, bounds, uhf, terfc(), &ri(), None);
        flat(g.unwrap())
    });
    assert_tiers_agree("U-SCS-MP2(2terfc) gradient", B_FULL, || {
        let g =
            u_scs_mp2_2terfc_gradient_analytical(mol, obs, dfbs, bounds, uhf, &scs_2terfc(), None);
        flat(g.unwrap())
    });
}

/// The relaxed density behind the static polarizability: the gradients'
/// amplitudes and all-orbital factor.
#[test]
fn static_relaxed_density() {
    let s = system(Ref::Rhf, "6-31g");
    let ctx = ParallelContext::default();
    let (op, cfg) = (Operator::coulomb(), RiMp2Config::default());
    assert_tiers_agree("static relaxed density", T2_AND_B_FULL, || {
        let d =
            static_relaxed_density_ao(&ctx, &s.mol, &s.obs, &s.dfbs, op, &s.bounds, &s.scf, &cfg);
        flat(d.unwrap())
    });
}

/// The macro-iterations read `b_full` panels and t2 slabs; the gradient reads
/// `b_full` panels beside a dense t2.
#[test]
fn oo_rimp2_energy_and_gradient() {
    let s = system(Ref::Rhf, "6-31g");
    let (mol, obs, dfbs, bounds) = (&s.mol, &s.obs, &s.dfbs, &s.bounds);
    let c = Operator::coulomb();
    assert_tiers_agree("OO-RI-MP2", T2_AND_B_FULL, || {
        let cfg = OoRiMp2Config::default();
        let r = oo_ri_mp2(mol, obs, dfbs, c, bounds, &s.scf, &cfg, None).unwrap();
        let g = oo_ri_mp2_gradient(mol, obs, dfbs, c, bounds, &r, 0, None).unwrap();
        let mut out = vec![r.total_energy];
        out.extend(flat(g));
        out
    });
}

#[test]
fn u_oo_rimp2_energy() {
    let s = system(Ref::Uhf, "6-31g");
    assert_tiers_agree("U-OO-RI-MP2", B_FULL, || {
        let cfg = UOoRiMp2Config::default();
        let r = u_oo_ri_mp2(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &s.bounds,
            &s.scf,
            &cfg,
            None,
        );
        vec![r.unwrap().total_energy]
    });
}
