//! Anchors for the geometry drivers' resume files (`ferric_scf::geom_restart`).
//!
//! The kill is simulated by an energy correction that fails after `k` calls:
//! the optimizer (or the Hessian stencil) returns an error mid-run exactly as
//! a killed process stops, with the resume file holding whatever had been
//! written by then. The resumed run must then reproduce the uninterrupted
//! one BIT FOR BIT when nothing outside the stored state carries information
//! between steps (SCF warm start off), and to the SCF's convergence level
//! when the warm start is on (the first SCF after a resume starts from the
//! default guess, because the carried orbitals are not stored).
//!
//! If the implementation were broken (a field not restored, a step counter
//! off by one, a Hessian row keyed to the wrong displacement), the resumed
//! trace would differ from the uninterrupted one in at least one bit; a
//! correct one cannot differ at all, so bitwise equality distinguishes them.

use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_scf::checkpoint::{BuildStamp, IdentityField, ScfIdentity};
use ferric_scf::frequencies::{
    harmonic_frequencies_with_scf_correction, FrequencyConfig, FrequencyReference, HessianMethod,
};
use ferric_scf::geom_restart::{GeomRestart, ResumeSpec};
use ferric_scf::optimize::{
    optimize_geometry_with_correction, CoordSystem, OptimizeConfig, OptimizeResult,
};
use ferric_scf::rhf::RhfConfig;
use ndarray::Array2;
use std::path::{Path, PathBuf};

const BASIS: &str = "sto-3g";

/// Water, bent and stretched away from its STO-3G minimum so the search takes
/// several steps.
fn water() -> Molecule {
    Molecule::parse_xyz(
        "3\nwater\nO 0.0 0.0 0.0\nH 0.0 1.15 0.30\nH 0.0 -1.10 0.35\n",
        0,
        1,
    )
    .unwrap()
}

fn scf() -> RhfConfig {
    RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
}

fn build() -> BuildStamp {
    BuildStamp {
        version: "test".into(),
        commit: Some("0000000".into()),
        dirty: Some(false),
    }
}

fn identity(mol: &Molecule) -> Vec<IdentityField> {
    let bs = ferric_core::basis::bundled(BASIS).unwrap();
    ScfIdentity::new(
        mol,
        &bs,
        ferric_scf::Spin::Restricted,
        &Operator::coulomb(),
        &scf(),
    )
    .unwrap()
    .fields
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ferric-geom-restart-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn opt_config(coords: CoordSystem, warm: bool, resume: Option<&Path>) -> OptimizeConfig {
    OptimizeConfig {
        max_steps: 40,
        trust_radius: 0.1,
        coord_system: coords,
        scf_warm_start: warm,
        restart: GeomRestart {
            last_geometry: None,
            resume: resume.map(|p| ResumeSpec {
                path: p.to_path_buf(),
                identity: identity(&water()),
                build: build(),
            }),
        },
        ..Default::default()
    }
}

/// The optimization, with an energy correction of zero that fails on call
/// `fail_at` (1-based) to stand in for a kill.
fn optimize(opt: &OptimizeConfig, fail_at: Option<usize>) -> Result<OptimizeResult, FerricError> {
    let mut calls = 0usize;
    optimize_geometry_with_correction(
        &ParallelContext::default(),
        &water(),
        BASIS,
        Operator::coulomb(),
        &scf(),
        opt,
        |_| {
            calls += 1;
            if fail_at == Some(calls) {
                return Err(FerricError::General("injected kill".into()));
            }
            Ok((0.0, None))
        },
    )
}

fn assert_same_bits(a: &OptimizeResult, b: &OptimizeResult) {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let coords = |r: &OptimizeResult| {
        r.mol
            .atoms
            .iter()
            .flat_map(|a| [a.x, a.y, a.zpos])
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&a.energy_trace), bits(&b.energy_trace), "energy trace");
    assert_eq!(a.energy.to_bits(), b.energy.to_bits(), "final energy");
    assert_eq!(bits(&coords(a)), bits(&coords(b)), "final geometry");
    assert_eq!((a.steps, a.converged), (b.steps, b.converged));
    assert_eq!(a.rejected_steps, b.rejected_steps);
}

/// Uninterrupted vs killed-after-`k`-evaluations-and-resumed, bitwise.
fn killed_and_resumed_matches_uninterrupted(coords: CoordSystem, tag: &str) {
    let dir = scratch(tag);
    let reference = optimize(&opt_config(coords, false, None), None).unwrap();
    assert!(
        reference.converged,
        "{tag}: the reference run must converge"
    );
    assert!(
        reference.energy_trace.len() >= 7,
        "{tag}: too few steps to interrupt"
    );
    let path = dir.join("opt.json");
    let opt = opt_config(coords, false, Some(&path));
    // Same file, uninterrupted: the resume bookkeeping itself changes nothing.
    let fresh = optimize(&opt, None).unwrap();
    assert_same_bits(&reference, &fresh);
    std::fs::remove_file(&path).unwrap();
    // Killed during the 4th evaluation (step 3), then resumed.
    let err = optimize(&opt, Some(4)).unwrap_err();
    assert!(err.to_string().contains("injected kill"), "{err}");
    assert!(path.exists(), "{tag}: the resume file was not written");
    let resumed = optimize(&opt, None).unwrap();
    assert_same_bits(&reference, &resumed);
    // A second resume of a finished run evaluates nothing and agrees again.
    let again = optimize(&opt, Some(1)).unwrap();
    assert_same_bits(&reference, &again);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cartesian_optimization_resumes_bit_identically() {
    killed_and_resumed_matches_uninterrupted(CoordSystem::Cartesian, "cart");
}

#[test]
fn internal_coordinate_optimization_resumes_bit_identically() {
    killed_and_resumed_matches_uninterrupted(CoordSystem::RedundantInternal, "int");
}

/// With the SCF warm start on, the first SCF after a resume starts from the
/// default guess rather than the previous step's orbitals, so the resumed
/// path agrees to the SCF's convergence level (energy_conv 1e-10 here), not
/// bitwise.
#[test]
fn warm_started_optimization_resumes_to_scf_tolerance() {
    let dir = scratch("warm");
    let reference = optimize(&opt_config(CoordSystem::Cartesian, true, None), None).unwrap();
    let path = dir.join("opt.json");
    let opt = opt_config(CoordSystem::Cartesian, true, Some(&path));
    optimize(&opt, Some(4)).unwrap_err();
    let resumed = optimize(&opt, None).unwrap();
    assert!(resumed.converged);
    let de = (resumed.energy - reference.energy).abs();
    let dx = reference
        .mol
        .atoms
        .iter()
        .zip(&resumed.mol.atoms)
        .flat_map(|(a, b)| [a.x - b.x, a.y - b.y, a.zpos - b.zpos])
        .fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!(
        "warm-start resume: |dE| = {de:.3e} Ha, max |dx| = {dx:.3e} Bohr, steps {} vs {}",
        resumed.steps, reference.steps
    );
    assert!(de < 1e-8, "|dE| = {de:e}");
    assert!(dx < 1e-4, "max |dx| = {dx:e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mutation of the identity: another trust radius, another starting geometry
/// or another build is refused, and the file is left untouched; so is a file
/// with one flipped digit.
#[test]
fn a_mismatched_or_corrupt_optimizer_file_is_refused_and_kept() {
    let dir = scratch("refuse");
    let path = dir.join("opt.json");
    let opt = opt_config(CoordSystem::Cartesian, false, Some(&path));
    optimize(&opt, Some(3)).unwrap_err();
    let written = std::fs::read(&path).unwrap();

    let mut other_radius = opt.clone();
    other_radius.trust_radius = 0.15;
    let e = optimize(&other_radius, None).unwrap_err().to_string();
    assert!(e.contains("optimize.trust_radius"), "{e}");

    let mut other_build = opt.clone();
    other_build.restart.resume.as_mut().unwrap().build.commit = Some("1111111".into());
    let e = optimize(&other_build, None).unwrap_err().to_string();
    assert!(e.contains("build"), "{e}");

    let mut other_method = opt.clone();
    other_method.restart.resume.as_mut().unwrap().identity[0]
        .value
        .push('x');
    let e = optimize(&other_method, None).unwrap_err().to_string();
    assert!(e.contains("different calculation"), "{e}");

    let other_start = OptimizeConfig { ..opt.clone() };
    let mut calls = 0;
    let mut moved = water();
    moved.atoms[1].y += 1e-12;
    let e = optimize_geometry_with_correction(
        &ParallelContext::default(),
        &moved,
        BASIS,
        Operator::coulomb(),
        &scf(),
        &other_start,
        |_| {
            calls += 1;
            Ok((0.0, None))
        },
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("start_coordinates"), "{e}");
    assert_eq!(calls, 0, "a refused file must stop the run before any SCF");
    assert_eq!(
        std::fs::read(&path).unwrap(),
        written,
        "the file was changed"
    );

    let mut text = String::from_utf8(written).unwrap();
    let at = text.find("\"energy\":\"").unwrap() + 14;
    let flipped = if text.as_bytes()[at] == b'0' {
        "1"
    } else {
        "0"
    };
    text.replace_range(at..=at, flipped);
    std::fs::write(&path, &text).unwrap();
    let e = optimize(&opt, None).unwrap_err().to_string();
    assert!(e.contains("checksum"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

fn freq_config(resume: Option<&Path>, delta: f64) -> FrequencyConfig {
    FrequencyConfig {
        delta,
        reference: FrequencyReference::Rhf,
        hessian: HessianMethod::FiniteDifference,
        fd_resume: resume.map(|p| ResumeSpec {
            path: p.to_path_buf(),
            identity: identity(&water()),
            build: build(),
        }),
        ..Default::default()
    }
}

/// The finite-difference Hessian with a zero correction that fails on call
/// `fail_at` (call 1 is the reference geometry, then one per displacement).
fn fd_hessian(cfg: &FrequencyConfig, fail_at: Option<usize>) -> Result<Array2<f64>, FerricError> {
    let mut calls = 0usize;
    harmonic_frequencies_with_scf_correction(
        &ParallelContext::default(),
        &water(),
        BASIS,
        Operator::coulomb(),
        &scf(),
        cfg,
        |_, _| {
            calls += 1;
            if fail_at == Some(calls) {
                return Err(FerricError::General("injected kill".into()));
            }
            Ok((0.0, None))
        },
    )
    .map(|r| r.cartesian_hessian)
}

fn hessian_bits(h: &Array2<f64>) -> Vec<u64> {
    h.iter().map(|v| v.to_bits()).collect()
}

/// Interrupted after 7 of the 18 displaced gradients and resumed: the
/// Hessian is bit-identical to the uninterrupted one (no file), and so is a
/// rerun on the complete file, which evaluates only the reference point.
#[test]
fn fd_hessian_resumes_bit_identically() {
    let dir = scratch("fd");
    let delta = 5e-3;
    let reference = fd_hessian(&freq_config(None, delta), None).unwrap();
    let path = dir.join("rows.jsonl");
    let cfg = freq_config(Some(&path), delta);
    fd_hessian(&cfg, Some(9)).unwrap_err();
    let rows = std::fs::read_to_string(&path).unwrap().lines().count();
    assert_eq!(
        rows,
        1 + 7,
        "header plus the 7 rows completed before the kill"
    );
    let resumed = fd_hessian(&cfg, None).unwrap();
    assert_eq!(hessian_bits(&reference), hessian_bits(&resumed));
    // Complete file: only the reference point is evaluated (call 2 would be
    // the first displacement).
    let again = fd_hessian(&cfg, Some(2)).unwrap();
    assert_eq!(hessian_bits(&reference), hessian_bits(&again));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A torn last line (a kill during an append) is dropped and that row
/// recomputed; the Hessian is still bit-identical.
#[test]
fn a_torn_last_row_is_recomputed() {
    let dir = scratch("torn");
    let delta = 5e-3;
    let reference = fd_hessian(&freq_config(None, delta), None).unwrap();
    let path = dir.join("rows.jsonl");
    let cfg = freq_config(Some(&path), delta);
    fd_hessian(&cfg, Some(6)).unwrap_err();
    let mut text = std::fs::read_to_string(&path).unwrap();
    text.push_str("{\"checksum\":\"00");
    std::fs::write(&path, &text).unwrap();
    let resumed = fd_hessian(&cfg, None).unwrap();
    assert_eq!(hessian_bits(&reference), hessian_bits(&resumed));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Mutations: one corrupted stored row, and another step size, are refused
/// before any displaced gradient is computed.
#[test]
fn a_corrupt_row_or_another_delta_is_refused() {
    let dir = scratch("fdrefuse");
    let path = dir.join("rows.jsonl");
    let cfg = freq_config(Some(&path), 5e-3);
    fd_hessian(&cfg, Some(6)).unwrap_err();

    let e = fd_hessian(&freq_config(Some(&path), 1e-3), None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("fd.delta"), "{e}");

    let text = std::fs::read_to_string(&path).unwrap();
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let row = &mut lines[2];
    let at = row.find("\"gradient\":[\"").unwrap() + 15;
    let flipped = if row.as_bytes()[at] == b'0' { "1" } else { "0" };
    row.replace_range(at..=at, flipped);
    std::fs::write(&path, lines.join("\n") + "\n").unwrap();
    let e = fd_hessian(&cfg, Some(2)).unwrap_err().to_string();
    assert!(e.contains("checksum"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
