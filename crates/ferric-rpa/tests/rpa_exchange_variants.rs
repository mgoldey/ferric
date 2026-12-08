//! The dense RPA-variant route (`ferric_rpa::exchange_variants`) on real
//! molecules, against independent references already in the repository.
//!
//! * dRPA: the PySCF numpy plasmon references of
//!   `testdata/reference/validation/drpa_amplitude/` (water/6-31G, both
//!   frozen-core settings) and the in-crate `canonical_plasmon_drpa`.
//! * Second order: the MP2 that every exchange variant reduces to is checked
//!   against `ri_mp2` / `u_ri_mp2` on the same integrals.
//! * Unrestricted: a spin-symmetric UHF must give the restricted energies;
//!   OH/cc-pVDZ dRPA is pinned to the PySCF U-RI-RPA value that
//!   `tests/u_pdep_rpa.rs` uses.
//! * Stability: stretched H2/6-31G loses the RHF triplet channel (the RPAx
//!   instability), which must be reported per channel, with dRPA and SOSEX
//!   still evaluated (their channel has `A − B = Δ` and `A + B = Δ + 2K`,
//!   positive for any reference with positive gaps).

use std::path::{Path, PathBuf};

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::drpa_amplitude::{canonical_plasmon_drpa, AmplitudeDrpaConfig};
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_mp2::u_rimp2::u_ri_mp2;
use ferric_rpa::{run_rpa_variants, RpaVariant, RpaVariantsConfig, RpaVariantsResult};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::{solve_uhf, UhfConfig};
use ferric_scf::ScfResult;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("workspace root")
        .to_path_buf()
}

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
}

fn sys(xyz: &str, charge: i32, mult: usize, obs: &str, aux: &str) -> Sys {
    let mol = Molecule::parse_xyz(xyz, charge, mult).unwrap();
    let o = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let d = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    Sys {
        mol,
        obs: o,
        dfbs: d,
    }
}

fn rhf(s: &Sys) -> ScfResult {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let cfg = RhfConfig::default()
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10)
        .with_max_iter(200);
    let r = solve_rhf(
        &ParallelContext::default(),
        &s.mol,
        &s.obs,
        op,
        &bounds,
        &cfg,
    )
    .unwrap();
    assert!(r.converged);
    r
}

fn uhf(s: &Sys) -> ScfResult {
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &s.obs).unwrap();
    let cfg = UhfConfig::default()
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9)
        .with_max_iter(300);
    let r = solve_uhf(&ParallelContext::default(), &s.mol, &s.obs, &bounds, &cfg).unwrap();
    assert!(r.converged);
    r
}

fn run(s: &Sys, scf: &ScfResult, frozen_core: usize) -> RpaVariantsResult {
    let cfg = RpaVariantsConfig {
        frozen_core,
        ..Default::default()
    };
    run_rpa_variants(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), scf, &cfg).unwrap()
}

fn water_631g() -> Sys {
    let text =
        std::fs::read_to_string(workspace_root().join("testdata/molecules/validation/h2o.xyz"))
            .unwrap();
    sys(&text, 0, 1, "6-31g", "cc-pvdz-ri")
}

fn reference_e_corr(frozen_core: usize) -> f64 {
    let path = workspace_root().join("testdata/reference/validation/drpa_amplitude/h2o_6-31g.json");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    v["frozen_core"][frozen_core.to_string()]["e_corr"]
        .as_f64()
        .unwrap()
}

/// dRPA against PySCF's plasmon value (the Riccati validation's 3e-10 bar,
/// which covers the SCF and integral floor between the codes) and against
/// ferric's own plasmon formula; MP2 against RI-MP2.
#[test]
fn drpa_and_mp2_match_independent_routes_on_water() {
    let s = water_631g();
    let scf = rhf(&s);
    for fc in [0usize, 1] {
        let r = run(&s, &scf, fc);
        let e = r.energy(RpaVariant::Drpa).unwrap();
        let want = reference_e_corr(fc);
        assert!(
            (e - want).abs() < 3e-10,
            "fc {fc}: dRPA {e:.12} vs PySCF {want:.12}"
        );
        let plasmon = canonical_plasmon_drpa(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &scf,
            &AmplitudeDrpaConfig {
                frozen_core: fc,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            (e - plasmon).abs() < 1e-11,
            "fc {fc}: dRPA {e} vs plasmon {plasmon}"
        );
        let mp2 = ri_mp2(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &scf,
            &RiMp2Config {
                frozen_core: fc,
                ..Default::default()
            },
        )
        .unwrap()
        .mp2_corr;
        assert!(
            (r.mp2 - mp2).abs() < 1e-10,
            "fc {fc}: MP2 {} vs RI-MP2 {mp2}",
            r.mp2
        );
        assert!(
            r.max_riccati_residual < 1e-10,
            "residual {}",
            r.max_riccati_residual
        );
        assert!(r.stability.iter().all(|c| c.stable));
        for (v, o) in &r.variants {
            let e = o
                .energy()
                .unwrap_or_else(|| panic!("{v:?} unavailable: {o:?}"));
            assert!(
                e < 0.0 && e > 2.0 * r.mp2,
                "{v:?} = {e} implausible beside MP2 {}",
                r.mp2
            );
        }
    }
}

/// A UHF on closed-shell water takes the spin-orbital path; every variant but
/// SO1 must equal the spin-adapted value.
#[test]
fn spin_symmetric_uhf_matches_restricted() {
    let s = water_631g();
    let r = run(&s, &rhf(&s), 1);
    let u = run(&s, &uhf(&s), 1);
    assert!(u.unrestricted && !r.unrestricted);
    for v in RpaVariant::ALL {
        let er = r.energy(v).unwrap();
        match u.energy(v) {
            Some(eu) => assert!((er - eu).abs() < 2e-8, "{v:?}: RHF {er} vs UHF {eu}"),
            None => assert_eq!(v, RpaVariant::So1),
        }
    }
    assert!((r.mp2 - u.mp2).abs() < 2e-8);
}

/// OH/cc-pVDZ: U-dRPA against PySCF U-RI-RPA (-0.1845116418, the value
/// `tests/u_pdep_rpa.rs` pins; PySCF's 20-point frequency grid and SCF
/// convergence set the bar), U-MP2 against `u_ri_mp2` on the same integrals.
#[test]
fn open_shell_oh_drpa_matches_pyscf_and_mp2_matches_u_rimp2() {
    let s = sys(
        "2\noh\nO 0 0 0\nH 0 0 0.97\n",
        0,
        2,
        "cc-pvdz",
        "cc-pvdz-ri",
    );
    let scf = uhf(&s);
    let r = run(&s, &scf, 0);
    let e = r.energy(RpaVariant::Drpa).unwrap();
    assert!(
        (e - (-0.1845116418)).abs() < 2e-5,
        "OH U-dRPA {e:.10} vs PySCF -0.1845116418"
    );
    let ump2 = u_ri_mp2(
        &s.mol,
        &s.obs,
        &s.dfbs,
        Operator::coulomb(),
        &scf,
        &RiMp2Config::default(),
    )
    .unwrap()
    .mp2_corr;
    assert!(
        (r.mp2 - ump2).abs() < 1e-10,
        "U-MP2 {} vs u_ri_mp2 {ump2}",
        r.mp2
    );
    assert!(r.energy(RpaVariant::So1).is_none());
    for v in [
        RpaVariant::Sosex,
        RpaVariant::RpaxI,
        RpaVariant::RpaxII,
        RpaVariant::Rpax2,
        RpaVariant::So2,
    ] {
        let x = r.energy(v).unwrap_or_else(|| {
            panic!(
                "{v:?} unavailable on OH: {:#?} {:?}",
                r.stability, r.variants
            )
        });
        assert!(x < 0.0, "{v:?} = {x}");
    }
    // OH ²Π UHF: the spin rotation (spin-flip block) and the πx/πy rotation
    // (spin-conserving block) are zero modes, reported, not instabilities.
    for ch in ["spin-flip-exchange", "spin-conserving-exchange"] {
        let c = r.stability.iter().find(|c| c.channel == ch).unwrap();
        assert!(c.stable && c.zero_modes >= 1, "{c:?}");
    }
    assert!(
        r.notes.iter().any(|n| n.starts_with("RPAx-I")),
        "{:?}",
        r.notes
    );
}

fn h2(r_angstrom: f64) -> Sys {
    sys(
        &format!("2\nh2\nH 0 0 0\nH 0 0 {r_angstrom}\n"),
        0,
        1,
        "6-31g",
        "cc-pvdz-ri",
    )
}

/// H2/6-31G: stable at equilibrium; stretched, the RHF triplet channel of
/// the exchange kernel goes unstable, RPAx-II and SO1 report why, and the
/// direct channel (dRPA, SOSEX) stays real.
#[test]
fn stretched_h2_reports_the_triplet_instability() {
    let eq = h2(0.74);
    let r = run(&eq, &rhf(&eq), 0);
    assert!(r.stability.iter().all(|c| c.stable), "{:?}", r.stability);

    let st = h2(3.0);
    let r = run(&st, &rhf(&st), 0);
    let trip = r
        .stability
        .iter()
        .find(|c| c.channel == "triplet-exchange")
        .unwrap();
    assert!(!trip.stable, "{trip:?}");
    assert!(r.energy(RpaVariant::RpaxII).is_none());
    assert!(r.energy(RpaVariant::So1).is_none());
    assert!(r.energy(RpaVariant::Drpa).is_some());
    assert!(r.energy(RpaVariant::Sosex).is_some());
    let direct = r
        .stability
        .iter()
        .find(|c| c.channel == "singlet-direct")
        .unwrap();
    assert!(direct.stable && direct.min_eig_a_minus_b > 0.0);
}
