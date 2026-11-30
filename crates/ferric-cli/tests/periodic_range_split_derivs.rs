//! Issue #498 (range-split RS-GDF derivatives in the CLI): `[cell] range_split`
//! with `task = "optimize"` and with `[cell] stress = true`, per-commit
//! anchors. The harness is `open_rsh_cli/mod.rs` (the real `ferric-cli`
//! binary, the run log's `run_end` record, the library called on the SAME cell
//! with the CLI's configs restated).
//!
//! WHAT THE LIBRARY SUPPORTS (the gate is the library's, the CLI reuses it:
//! `ferric_pbc::rsgdf::split_gate::check_range_split_deriv`): the Gamma-point
//! RHF / UHF force and stress, and at a k-point mesh RHF / UHF / ROHF and the
//! RKS / ROKS PBE0 force and stress, for lambda <= 1. Everything else is
//! refused, by name, before any integral.
//!
//! EXACTNESS ANCHOR (CLI vs library, BIT FOR BIT): the CLI energy, force
//! (`final_gradient_hartree_per_bohr`, `max_steps = 0`: the gradient of the
//! input geometry) and stress (`stress_hartree_per_bohr3`) equal the library
//! entries the Python `with_gradient` / `with_stress` run, on the SPLIT RS-GDF
//! build (cc-pVDZ-RI, lambda 1). Each anchor also asserts that the library on
//! the UNSPLIT build is another set of bits (so `range_split` did take effect)
//! and within the split's truncation of it (so the split derivative is the
//! derivative of the same energy), the guard against a wiring that silently
//! runs the unsplit path.

mod open_rsh_cli;
use open_rsh_cli::*;

use ferric_integrals::operator::Operator;
use ferric_pbc::kstress::{kpoint_rhf_stress, KStressConfig};
use ferric_pbc::{
    gamma_rhf_gradient_rsgdf, gamma_rhf_stress_rsgdf, kpoint_rhf_gradient, periodic_hcore,
    solve_krhf_keep, ExxDiv, GammaGradConfig, GammaStressConfig, KGradConfig, KPointMesh,
    KRhfConfig, KRsGdfConfig, MeshCentring, RangeSplit, RsGdf, RsGdfConfig, RsGdfGradSource,
};
use ferric_scf::rhf::PeriodicInjection;

/// A closed-shell H2 run: Gamma point (`kpoints = false`) or the 1x1x2 mesh.
fn h2(tag: &'static str, task: &'static str, kpoints: bool, split: bool) -> Run<'static> {
    Run {
        kpoints,
        rsgdf: true,
        range_split: split,
        ..Run::new(tag, Spin::Rks, "", task)
    }
}

/// The RS-GDF config of a run: the CLI's `rsgdf_config` (cc-pVDZ-RI, default
/// omega, SR rotation on), with the split at lambda 1 or not.
fn gdf_cfg(split: bool, exxdiv: ExxDiv) -> RsGdfConfig {
    RsGdfConfig {
        exxdiv,
        range_split: split.then(|| RangeSplit::new(ferric_pbc::rsgdf::DEFAULT_RANGE_SPLIT_LAMBDA)),
        ..rsgdf_cfg(true)
    }
}

/// Library Gamma RHF `(E, force, sigma)` on the RS-GDF build, split or not,
/// at `x` (`None` = the fixture geometry): `crate::periodic::gamma_system`
/// (`for_gradient = true`), `gamma_rhf_scf` and the `_rsgdf` entries.
fn lib_gamma_rhf(r: &Run, split: bool, x: Option<&[f64]>) -> (f64, Vec<f64>, Vec<f64>) {
    let (cell, prep) = cell_at(r, x);
    let hcfg = hcore_cfg(true);
    let hc = periodic_hcore(&cell, &prep, &hcfg).unwrap();
    let aux = aux_of(&cell, true).unwrap();
    let fit = RsGdf::build_for_gradient(&cell, &prep, &aux, &hc.s, &gdf_cfg(split, ExxDiv::Ewald))
        .unwrap();
    let src = RsGdfGradSource {
        gdf: &fit,
        aux: &aux,
        aux_jac: None,
    };
    let inj = PeriodicInjection {
        s: hc.s.clone(),
        h: hc.h.clone(),
        vnn: hc.enn,
        j: Box::new(fit.j_builder()),
        k: Box::new(fit.k_builder()),
        xc: None,
    };
    let op = Operator::coulomb();
    let bounds = ferric_scf::screening::SchwarzBounds::compute(op, &prep).unwrap();
    let ctx = ferric_core::parallel::ParallelContext::default();
    let scf = ferric_scf::rhf::solve_rhf_injected(
        &ctx,
        cell.mol(),
        &prep,
        op,
        &bounds,
        &gamma_scf(),
        inj,
    )
    .expect("scf");
    let xd = ExxDiv::Ewald;
    let g = gamma_rhf_gradient_rsgdf(
        &cell,
        &prep,
        &hcfg,
        &hc,
        &src,
        &scf,
        xd,
        &GammaGradConfig::default(),
    )
    .expect("force");
    let s = gamma_rhf_stress_rsgdf(
        &cell,
        &prep,
        &hcfg,
        &hc,
        &src,
        &scf,
        xd,
        &GammaStressConfig::default(),
    )
    .expect("stress");
    (
        scf.energy,
        g.grad.iter().copied().collect(),
        s.sigma.iter().flatten().copied().collect(),
    )
}

/// Library k-point RHF `(E, force, sigma)` on the RS-GDF build of the 1x1x2
/// mesh, split or not (`crate::periodic::krhf_config`, `k_force_rhf`,
/// `k_stress_rhf`).
fn lib_k_rhf(r: &Run, split: bool, x: Option<&[f64]>) -> (f64, Vec<f64>, Vec<f64>) {
    let (cell, prep) = cell_at(r, x);
    let mesh = KPointMesh::new(&cell, KMESH, MeshCentring::Gamma).unwrap();
    let aux = aux_of(&cell, true).unwrap();
    let mut c = KRhfConfig::for_cell(&cell, ExxDiv::Ewald);
    c.scf = kscf();
    c.hcore = hcore_cfg(true);
    c.jk = jk_kind(true);
    c.dense = kdense();
    // The k-point build keeps the library's default exxdiv (the Gamma build
    // sets its own).
    c.rsgdf = KRsGdfConfig {
        gdf: RsGdfConfig {
            range_split: gdf_cfg(split, ExxDiv::Ewald).range_split,
            ..rsgdf_cfg(true)
        },
        ..Default::default()
    };
    let (res, kept) = solve_krhf_keep(&cell, &prep, Some(&aux), &mesh, &c).expect("scf");
    let budget = Some(kept.derivative_budget(None));
    let g = kpoint_rhf_gradient(
        &cell,
        &prep,
        &mesh,
        &c.hcore,
        &kept.hk,
        kept.grad_jk(Some(&aux), &c.rsgdf).unwrap(),
        &res,
        ExxDiv::Ewald,
        &KGradConfig {
            budget_bytes: budget,
            ..Default::default()
        },
    )
    .expect("force");
    let s = kpoint_rhf_stress(
        &cell,
        &prep,
        &mesh,
        &c.hcore,
        &kept.hk,
        kept.stress_jk(Some(&aux), &c.rsgdf).unwrap(),
        &res,
        ExxDiv::Ewald,
        &KStressConfig {
            budget_bytes: budget,
            ..Default::default()
        },
    )
    .expect("stress");
    (
        res.energy,
        g.grad.iter().copied().collect(),
        s.sigma.iter().flatten().copied().collect(),
    )
}

/// CLI force and stress of the split run equal `lib(split)` bit for bit, and
/// the unsplit library is another set of bits within `tol` of them.
fn anchor(tag: &'static str, kpoints: bool, tol: f64) {
    let lib = |r: &Run, split: bool, x: Option<&[f64]>| {
        if kpoints {
            lib_k_rhf(r, split, x)
        } else {
            lib_gamma_rhf(r, split, x)
        }
    };
    let rf = Run {
        steps: 0,
        ..h2(tag, "optimize", kpoints, true)
    };
    let (e, x, g) = cli_force(&rf);
    let (el, gl, _) = lib(&rf, true, Some(&x));
    assert_force_bit_equal(tag, &(e, x.clone(), g.clone()), (el, gl));
    let (_, gu, _) = lib(&rf, false, Some(&x));
    let d = max_diff(&g, &gu);
    eprintln!("{tag}: split vs unsplit force differs by {d:.2e}");
    assert_ne!(bits(&g), bits(&gu), "{tag}: the split changed no bit");
    assert!(d < tol, "{tag}: split force is not the unsplit one: {d:e}");

    let rs = h2(tag, "stress", kpoints, true);
    let c = cli_stress(&rs);
    let (el, _, sl) = lib(&rs, true, None);
    assert_stress_bit_equal(tag, &c, (el, sl));
    let (_, _, su) = lib(&rs, false, None);
    let d = max_diff(&c.1, &su);
    eprintln!("{tag}: split vs unsplit stress differs by {d:.2e}");
    assert_ne!(bits(&c.1), bits(&su), "{tag}: the split changed no bit");
    assert!(d < tol, "{tag}: split stress is not the unsplit one: {d:e}");
}

/// Gamma-point RHF (H2): `gamma_rhf_{gradient,stress}_rsgdf` on the split
/// build.
#[test]
fn gamma_rhf_split_force_and_stress_equal_the_library() {
    anchor("g-rhf-split", false, 1e-6);
}

/// k-point RHF (H2, 1x1x2): `kpoint_rhf_{gradient,stress}` on the split fit.
#[test]
fn kpoint_rhf_split_force_and_stress_equal_the_library() {
    anchor("k-rhf-split", true, 1e-6);
}

/// What the library gate refuses, by name, through the CLI (the gate is the
/// library's; this pins the wording and that the request is named).
#[test]
fn split_derivatives_keep_the_library_refusals() {
    let lib = "range_split with a force or stress is not supported on the";
    let split = |tag: &'static str, spin: Spin, f: &'static str, task: &'static str, k: bool| Run {
        kpoints: k,
        rsgdf: true,
        range_split: true,
        ..Run::new(tag, spin, f, task)
    };
    // Gamma ROHF: no Gamma anchor (the k-point ROHF on 1x1x1 is the route).
    let e = refused(&split("s-g-rohf", Spin::Roks, "", "optimize", false));
    assert!(
        e.contains("method.task = \"optimize\" with [cell] range_split")
            && e.contains(&format!("{lib} Gamma-point ROHF")),
        "{e}"
    );
    // Gamma Kohn-Sham, stress and force.
    for task in ["optimize", "stress"] {
        let e = refused(&split("s-g-rks", Spin::Rks, "PBE0", task, false));
        assert!(e.contains(&format!("{lib} Gamma-point RKS")), "{task}: {e}");
    }
    let e = refused(&split("s-k-rks-b3", Spin::Rks, "B3LYP", "stress", true));
    assert!(
        e.contains("[cell] stress = true:") && e.contains("validated for PBE0 only"),
        "{e}"
    );
    // k-point UKS: no split anchor.
    let e = refused(&split("s-k-uks", Spin::Uks, "PBE0", "optimize", true));
    assert!(e.contains(&format!("{lib} k-point UKS")), "{e}");
}
