//! Fast (non-ignored) refusal tests for the user-facing `run_tddft`.
//!
//! The defect these pin (validation campaign F1): a KS reference used to run
//! WITHOUT the `(ia|f_xc|jb)` kernel term, print a warning, and return a
//! number. Every case below must now come back as an `Err` — never a number.
//!
//! Each refusal is asserted under a STARVED memory budget as well: if the
//! error were coming from the memory gate (or anything else after the
//! functional/spin gates), the message check would fail. That pins the order —
//! a refused functional must cost the user no integral work.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tddft::{run_tddft, TddftConfig, TddftMethod};

/// 1 kB: any run that reached the memory gate would fail THERE, with a
/// "memory plan" message instead of the refusal under test.
const STARVED: usize = 1_000;

fn water_hf() -> (
    Molecule,
    PreparedBasis,
    PreparedBasis,
    ferric_scf::ScfResult,
) {
    let xyz = "3\nH2O\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    assert!(rhf.converged);
    (mol, obs, dfbs, rhf)
}

/// A τ-only meta-GGA reference passes the functional gate (it has the τ
/// f_xc kernel) and so reaches the memory gate under the starved budget.
#[test]
fn meta_gga_reference_passes_the_functional_gate() {
    let (mol, obs, dfbs, rhf) = water_hf();
    for method in [TddftMethod::Tda, TddftMethod::Casida] {
        for xc in ["SCAN", "r2SCAN"] {
            let cfg = TddftConfig {
                n_roots: 3,
                method,
                memory_budget_bytes: Some(STARVED),
                xc: Some(xc.to_string()),
                ..Default::default()
            };
            let err = run_tddft(&mol, &obs, &dfbs, &rhf, &cfg)
                .expect_err("a 1 kB budget cannot hold the response matrices")
                .to_string();
            assert!(
                err.contains("memory plan"),
                "{method:?}/{xc}: must be stopped by the memory gate, not refused by the \
                 functional gate: {err}"
            );
        }
    }
}

/// VV10 has no f_xc kernel and is refused by the functional gate, before the
/// memory gate; a range-separated hybrid is accepted and reaches the memory
/// gate.
#[test]
fn vv10_references_are_refused_and_range_separated_ones_accepted() {
    let (mol, obs, dfbs, rhf) = water_hf();
    let cfg = TddftConfig {
        xc: Some("HYB_GGA_XC_CAM_B3LYP".to_string()),
        memory_budget_bytes: Some(STARVED),
        ..Default::default()
    };
    let err = run_tddft(&mol, &obs, &dfbs, &rhf, &cfg)
        .expect_err("a starved budget")
        .to_string();
    assert!(
        err.contains("memory plan"),
        "CAM-B3LYP must pass the functional gate and stop at the memory gate: {err}"
    );
    let cfg = TddftConfig {
        xc: Some("wB97X-V".to_string()),
        memory_budget_bytes: Some(STARVED),
        ..Default::default()
    };
    let err = run_tddft(&mol, &obs, &dfbs, &rhf, &cfg)
        .expect_err("no complete kernel; must be refused")
        .to_string();
    assert!(
        !err.contains("memory plan"),
        "wB97X-V: refused by the memory gate, i.e. the functional gate never fired: {err}"
    );
}

#[test]
fn c_hf_override_without_a_functional_is_refused() {
    let (mol, obs, dfbs, rhf) = water_hf();
    let cfg = TddftConfig {
        c_hf_override: Some(0.2),
        memory_budget_bytes: Some(STARVED),
        ..Default::default()
    };
    let err = run_tddft(&mol, &obs, &dfbs, &rhf, &cfg)
        .expect_err("c_hf = 0.2 on an HF reference is the old kernel-less hybrid number")
        .to_string();
    assert!(err.contains("c_hf"), "unhelpful refusal: {err}");
}

/// OH doublet, STO-3G: the UHF/UKS reference is accepted (it reaches the
/// memory gate under the starved budget); a triplet request on it and an
/// ROHF/ROKS reference are refused before any integral work.
#[test]
fn open_shell_references_unrestricted_accepted_restricted_open_refused() {
    let mol = Molecule::parse_xyz("2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.97\n", 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let ctx = ParallelContext::default();
    let scf_cfg = RhfConfig::default().with_max_iter(200);
    let uhf = solve_uhf(&ctx, &mol, &obs, &bounds, &scf_cfg).unwrap();
    assert!(uhf.converged, "OH/STO-3G UHF did not converge");
    let rohf =
        ferric_scf::rohf::solve_rohf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &scf_cfg)
            .unwrap();
    assert!(rohf.converged, "OH/STO-3G ROHF did not converge");

    for xc in [None, Some("PBE".to_string())] {
        let cfg = TddftConfig {
            xc: xc.clone(),
            memory_budget_bytes: Some(STARVED),
            ..Default::default()
        };
        let err = run_tddft(&mol, &obs, &dfbs, &uhf, &cfg)
            .expect_err("a 1 kB budget")
            .to_string();
        assert!(
            err.contains("memory plan"),
            "{xc:?}: UHF must reach the memory gate: {err}"
        );
        let triplet = TddftConfig {
            spin: ferric_tddft::ResponseSpin::Triplet,
            ..cfg.clone()
        };
        let err = run_tddft(&mol, &obs, &dfbs, &uhf, &triplet)
            .expect_err("triplet on UHF")
            .to_string();
        assert!(
            err.contains("spin-conserving"),
            "{xc:?}: refusal must say why: {err}"
        );
        // Raw, and as the unrestricted-form semicanonicalized result.
        let semi = ferric_scf::semicanonical::unrestricted_reference(&mol, &rohf).unwrap();
        assert_eq!(semi.spin, ferric_scf::Spin::Unrestricted);
        for reference in [&rohf, &*semi] {
            let err = run_tddft(&mol, &obs, &dfbs, reference, &cfg)
                .expect_err("ROHF/ROKS must be refused")
                .to_string();
            assert!(
                err.contains("ROHF/ROKS"),
                "{xc:?}: refusal must say why: {err}"
            );
        }
    }
}
