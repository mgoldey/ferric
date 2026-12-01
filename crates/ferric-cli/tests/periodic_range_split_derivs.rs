//! Issue #498 (range-split RS-GDF derivatives in the CLI): `[cell] range_split`
//! with `task = "optimize"` and with `[cell] stress = true`, per-commit
//! anchors. The harness is `open_rsh_cli/mod.rs` (the real `ferric-cli`
//! binary, the run log's `run_end` record, the library called on the SAME cell
//! with the CLI's configs restated).
//!
//! WHAT THE LIBRARY SUPPORTS (the gate is the library's, the CLI reuses it:
//! `ferric_pbc::rsgdf::split_gate::check_range_split_deriv`): the force and
//! stress of every SCF route, at the Gamma point (RHF, UHF, RKS, UKS: force and
//! stress; ROHF, ROKS: force, and stress through the routed 1x1x1 k-point stress)
//! and at a k-point mesh, for any non-meta-GGA functional, the pure SCAN / r2SCAN / TPSS and
//! any lambda. A hybrid meta-GGA with a split is refused, by name, before any integral.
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

use ferric_pbc::dft::{gamma_rks, gamma_uks, GammaRksConfig, GammaUksConfig};
use ferric_pbc::grad::{
    gamma_rks_gradient_rsgdf, gamma_rohf_gradient_rsgdf, gamma_roks_gradient_rsgdf,
    gamma_uks_gradient_rsgdf,
};
use ferric_pbc::rohf::{gamma_rohf, gamma_roks, GammaRohfConfig, GammaRoksConfig};
use ferric_pbc::stress::{gamma_rks_stress_rsgdf, gamma_uks_stress_rsgdf};
use ferric_pbc::uhf::GammaUhfIntegrals;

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

/// Library Gamma KS / RO `(E, force, sigma)` on the (split or unsplit) RS-GDF build, the
/// native Gamma route the CLI runs for a non-range-separated functional
/// (`crate::periodic::gamma_energy_and_gradient`, `gamma_derivs`; configs `rks_config`,
/// `uks_config`, `roks_config`, `rohf_config`). `Spin::Roks` with no functional is ROHF.
/// The stress is `None` for ROHF / ROKS: their Gamma RS-GDF stress is the routed 1x1x1 one
/// (`gamma_mgga::gamma_{rohf,roks}_stress_jk`, anchored in `periodic_gamma_ro_rsgdf_stress.rs`).
fn lib_gamma_ks(r: &Run, split: bool, x: Option<&[f64]>) -> (f64, Vec<f64>, Option<Vec<f64>>) {
    let (cell, prep) = cell_at(r, x);
    let hcfg = hcore_cfg(true);
    let hc = periodic_hcore(&cell, &prep, &hcfg).unwrap();
    let aux = aux_of(&cell, true).unwrap();
    let cfg = RsGdfConfig {
        exxdiv: ExxDiv::Ewald,
        range_split: if split { r.split() } else { None },
        ..rsgdf_cfg(true)
    };
    let fit = RsGdf::build_for_gradient(&cell, &prep, &aux, &hc.s, &cfg).unwrap();
    let src = RsGdfGradSource {
        gdf: &fit,
        aux: &aux,
        aux_jac: None,
    };
    let ints = GammaUhfIntegrals::RsGdf(&fit);
    let (gc, sc) = (GammaGradConfig::default(), GammaStressConfig::default());
    let f = r.functional;
    let flat = |a: &ndarray::Array2<f64>| a.iter().copied().collect::<Vec<f64>>();
    let sig = |m: &[[f64; 3]; 3]| m.iter().flatten().copied().collect::<Vec<f64>>();
    match r.spin {
        Spin::Rks => {
            let mut c = GammaRksConfig::new(f);
            (c.grid, c.exxdiv, c.scf) = (grid(), ExxDiv::Ewald, gamma_scf());
            let scf = gamma_rks(&cell, &prep, &hc, ints, &c).expect("scf").scf;
            let g = gamma_rks_gradient_rsgdf(&cell, &prep, &hcfg, &hc, &src, &scf, &c, &gc)
                .expect("force");
            let s = gamma_rks_stress_rsgdf(&cell, &prep, &hcfg, &hc, &src, &scf, &c, &sc)
                .expect("stress");
            (scf.energy, flat(&g.grad), Some(sig(&s.sigma)))
        }
        Spin::Uks => {
            let mut c = GammaUksConfig::new(f);
            (c.grid, c.exxdiv, c.ewald_start) =
                (grid(), ExxDiv::Ewald, ferric_pbc::EwaldStart::Staged);
            c.scf = gamma_scf();
            let scf = gamma_uks(&cell, &prep, &hc, ints, &c).expect("scf").scf;
            let g = gamma_uks_gradient_rsgdf(&cell, &prep, &hcfg, &hc, &src, &scf, &c, &gc)
                .expect("force");
            let s = gamma_uks_stress_rsgdf(&cell, &prep, &hcfg, &hc, &src, &scf, &c, &sc)
                .expect("stress");
            (scf.energy, flat(&g.grad), Some(sig(&s.sigma)))
        }
        Spin::Roks if f.is_empty() => {
            let c = GammaRohfConfig {
                exxdiv: ExxDiv::Ewald,
                ewald_start: ferric_pbc::EwaldStart::Staged,
                scf: gamma_scf(),
                initial_mos: None,
                solver: Default::default(),
            };
            let scf = gamma_rohf(&cell, &prep, &hc, ints, &c).expect("scf").scf;
            let g =
                gamma_rohf_gradient_rsgdf(&cell, &prep, &hcfg, &hc, &src, &scf, ExxDiv::Ewald, &gc)
                    .expect("force");
            (scf.energy, flat(&g.grad), None)
        }
        Spin::Roks => {
            let mut c = GammaRoksConfig::new(f);
            (c.grid, c.exxdiv, c.ewald_start) =
                (grid(), ExxDiv::Ewald, ferric_pbc::EwaldStart::Staged);
            c.scf = gamma_scf()
                .with_level_shift(c.scf.level_shift)
                .with_max_iter(c.scf.max_iter);
            let scf = gamma_roks(&cell, &prep, &hc, ints, &c).expect("scf").scf;
            let g = gamma_roks_gradient_rsgdf(&cell, &prep, &hcfg, &hc, &src, &scf, &c, &gc)
                .expect("force");
            (scf.energy, flat(&g.grad), None)
        }
    }
}

/// The split run of `spin` / `functional` through the CLI: the force (`max_steps = 0`) and, with
/// `stress`, the stress, each EQUAL TO THE LIBRARY BIT FOR BIT, and the unsplit library is another
/// set of bits within `tol` of them (the split changed something and is the same energy's
/// derivative).
fn gamma_ks_anchor(tag: &'static str, spin: Spin, f: &'static str, stress: bool, tol: f64) {
    let base = Run {
        kpoints: false,
        rsgdf: true,
        range_split: true,
        ..Run::new(tag, spin, f, "optimize")
    };
    let rf = Run { steps: 0, ..base };
    let (e, x, g) = cli_force(&rf);
    let (el, gl, _) = lib_gamma_ks(&rf, true, Some(&x));
    assert_force_bit_equal(tag, &(e, x.clone(), g.clone()), (el, gl));
    let (_, gu, _) = lib_gamma_ks(&rf, false, Some(&x));
    let d = max_diff(&g, &gu);
    eprintln!("{tag}: split vs unsplit force differs by {d:.2e}");
    assert_ne!(bits(&g), bits(&gu), "{tag}: the split changed no bit");
    assert!(d < tol, "{tag}: split force is not the unsplit one: {d:e}");
    if !stress {
        return;
    }
    let rs = Run {
        task: "stress",
        ..base
    };
    let c = cli_stress(&rs);
    let (el, _, sl) = lib_gamma_ks(&rs, true, None);
    assert_stress_bit_equal(tag, &c, (el, sl.expect("stress")));
    let (_, _, su) = lib_gamma_ks(&rs, false, None);
    let su = su.expect("stress");
    let d = max_diff(&c.1, &su);
    eprintln!("{tag}: split vs unsplit stress differs by {d:.2e}");
    assert_ne!(bits(&c.1), bits(&su), "{tag}: the split changed no bit");
    assert!(d < tol, "{tag}: split stress is not the unsplit one: {d:e}");
}

/// Gamma-point RKS B3LYP (H2): `gamma_rks_{gradient,stress}_rsgdf` on the split build.
#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn gamma_rks_b3lyp_split_force_and_stress_equal_the_library() {
    gamma_ks_anchor("g-rks-split", Spin::Rks, "B3LYP", true, 1e-6);
}

/// Gamma-point UKS PBE0 (H3 doublet): `gamma_uks_{gradient,stress}_rsgdf` on the split build.
#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn gamma_uks_pbe0_split_force_and_stress_equal_the_library() {
    gamma_ks_anchor("g-uks-split", Spin::Uks, "PBE0", true, 1e-6);
}

/// Gamma-point ROHF and ROKS PBE (H3 doublet): the force on the split build (their stress is
/// the routed 1x1x1 k-point stress; its split FD is in
/// `ferric-pbc/tests/pbc_gamma_ro_rsgdf_stress.rs`).
#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn gamma_rohf_and_roks_split_forces_equal_the_library() {
    gamma_ks_anchor("g-rohf-split", Spin::Roks, "", false, 1e-6);
    gamma_ks_anchor("g-roks-split", Spin::Roks, "PBE", false, 1e-6);
}

/// k-point UKS PBE0 and ROKS B3LYP (H3 doublet, 1x1x2): force and stress through the CLI equal
/// the library's `kpoint_{uks,roks}_{gradient,stress}` on the split fit bit for bit.
fn k_open_anchor(tag: &'static str, spin: Spin, f: &'static str, lambda: Option<f64>) {
    let base = Run {
        kpoints: true,
        rsgdf: true,
        range_split: true,
        split_lambda: lambda,
        ..Run::new(tag, spin, f, "optimize")
    };
    let rf = Run { steps: 0, ..base };
    let (e, x, g) = cli_force(&rf);
    let lib = lib_force(&rf, Some(&x));
    assert_force_bit_equal(tag, &(e, x.clone(), g.clone()), lib);
    let unsplit = Run {
        range_split: false,
        split_lambda: None,
        ..rf
    };
    let (_, gu) = lib_force(&unsplit, Some(&x));
    let d = max_diff(&g, &gu);
    eprintln!("{tag}: split vs unsplit force differs by {d:.2e}");
    assert_ne!(bits(&g), bits(&gu), "{tag}: the split changed no bit");
    assert!(d < 1e-5, "{tag}: split force is not the unsplit one: {d:e}");

    let rs = Run {
        task: "stress",
        ..base
    };
    let c = cli_stress(&rs);
    assert_stress_bit_equal(tag, &c, lib_stress(&rs));
    let (_, su) = lib_stress(&Run {
        range_split: false,
        split_lambda: None,
        ..rs
    });
    let d = max_diff(&c.1, &su);
    eprintln!("{tag}: split vs unsplit stress differs by {d:.2e}");
    assert_ne!(bits(&c.1), bits(&su), "{tag}: the split changed no bit");
    assert!(
        d < 1e-5,
        "{tag}: split stress is not the unsplit one: {d:e}"
    );
}

#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn kpoint_uks_pbe0_split_force_and_stress_equal_the_library() {
    k_open_anchor("k-uks-split", Spin::Uks, "PBE0", None);
}

#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn kpoint_roks_b3lyp_split_force_and_stress_equal_the_library() {
    k_open_anchor("k-roks-split", Spin::Roks, "B3LYP", None);
}

/// `range_split = 2.0` (the gate used to refuse lambda > 1): the CLI force and stress equal the
/// library at lambda 2 bit for bit and are not the lambda 1 run's bits.
#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn kpoint_uks_split_at_lambda_two_equals_the_library() {
    k_open_anchor("k-uks-split-l2", Spin::Uks, "PBE0", Some(2.0));
}

/// k-point RKS PBE (a functional the gate used to refuse; no a-fraction): the split run takes the
/// gate, differs from the unsplit one and stays within the split's truncation of it.
#[test]
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn kpoint_rks_pbe_split_derivatives_run_and_differ_from_the_unsplit_ones() {
    let mk = |tag: &'static str, task: &'static str, split: bool| Run {
        kpoints: true,
        rsgdf: true,
        range_split: split,
        steps: 0,
        ..Run::new(tag, Spin::Rks, "PBE", task)
    };
    let (_, _, gs) = cli_force(&mk("k-rks-pbe-split", "optimize", true));
    let (_, _, gu) = cli_force(&mk("k-rks-pbe-unsplit", "optimize", false));
    let d = max_diff(&gs, &gu);
    eprintln!("k RKS PBE: split vs unsplit force differs by {d:.2e}");
    assert_ne!(bits(&gs), bits(&gu), "the split changed no bit");
    assert!(d < 1e-5, "{d:e}");
    let (_, ss) = cli_stress(&mk("k-rks-pbe-split-s", "stress", true));
    let (_, su) = cli_stress(&mk("k-rks-pbe-unsplit-s", "stress", false));
    let d = max_diff(&ss, &su);
    eprintln!("k RKS PBE: split vs unsplit stress differs by {d:.2e}");
    assert_ne!(bits(&ss), bits(&su), "the split changed no bit");
    assert!(d < 1e-5, "{d:e}");
}

/// The pure meta-GGA SCAN / TPSS with a split on the k-point mesh (UKS, ROKS; the gate used to
/// refuse them): the CLI force and stress equal the library on the SPLIT build bit for bit, and
/// the same run UNSPLIT is another set of bits (so `range_split` took effect). The physics is
/// `pbc_kmgga_split.rs` (central FD of the split energy, split-only mutants). One test per route:
/// both in one test (eight CLI runs, four library runs) passed the CI shard's 480 s cap.
fn kpoint_open_shell_meta_gga_split_anchor(
    spin: Spin,
    f: &'static str,
    tag: &'static str,
    unsplit_tags: [&'static str; 2],
) {
    {
        let mk = |tag: &'static str, task: &'static str, split: bool| Run {
            kpoints: true,
            rsgdf: true,
            range_split: split,
            ..Run::new(tag, spin, f, task)
        };
        let fr = Run {
            steps: 0,
            ..mk(tag, "optimize", true)
        };
        let (e, _, g) = force_anchor(&fr);
        // The numbers the Python pins (`test_pbc_range_split_derivs.py`) copy.
        eprintln!("PIN {tag} E {e:?} force {g:?}");
        let (_, _, gu) = cli_force(&Run {
            steps: 0,
            ..mk(unsplit_tags[0], "optimize", false)
        });
        assert_ne!(bits(&g), bits(&gu), "{tag}: the split changed no bit");
        assert!(max_diff(&g, &gu) < 1e-5, "{tag}: {:e}", max_diff(&g, &gu));
        let (_, s) = stress_anchor(&mk(tag, "stress", true));
        eprintln!("PIN {tag} stress {s:?}");
        let (_, su) = cli_stress(&mk(unsplit_tags[1], "stress", false));
        assert_ne!(
            bits(&s),
            bits(&su),
            "{tag}: the split changed no stress bit"
        );
        assert!(max_diff(&s, &su) < 1e-5, "{tag}: {:e}", max_diff(&s, &su));
    }
}

#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn kpoint_uks_scan_split_derivatives_equal_the_library() {
    // Distinct scratch tags per test: the two run concurrently.
    kpoint_open_shell_meta_gga_split_anchor(
        Spin::Uks,
        "SCAN",
        "k-uks-scan-split",
        ["k-uks-scan-unsplit-f", "k-uks-scan-unsplit-s"],
    );
}

#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn kpoint_roks_tpss_split_derivatives_equal_the_library() {
    kpoint_open_shell_meta_gga_split_anchor(
        Spin::Roks,
        "TPSS",
        "k-roks-tpss-split",
        ["k-roks-tpss-unsplit-f", "k-roks-tpss-unsplit-s"],
    );
}

/// What the library gate still refuses, by name, through the CLI (the gate is the library's;
/// this pins the wording and that the request is named).
#[test]
fn split_derivatives_keep_the_library_refusals() {
    let split = |tag: &'static str, spin: Spin, f: &'static str, task: &'static str, k: bool| Run {
        kpoints: k,
        rsgdf: true,
        range_split: true,
        ..Run::new(tag, spin, f, task)
    };
    // The closed-shell SCAN0 / TPSSh with a split are anchored since #731
    // (`pbc_kmgga_hybrid_split.rs`); the range-separated meta-GGA with a split has no
    // anchor (k-point RKS stress), nor does the open-shell hybrid (k-point UKS force).
    let e = refused(&split(
        "s-k-rks-lctm",
        Spin::Rks,
        "HYB_MGGA_XC_LC_TMLYP",
        "stress",
        true,
    ));
    assert!(
        e.contains("[cell] stress = true:")
            && e.contains("range_split with a force or stress is not supported on the k-point RKS")
            && e.contains("meta-GGA"),
        "{e}"
    );
    let e = refused(&split(
        "s-k-uks-scan0",
        Spin::Uks,
        "SCAN0",
        "optimize",
        true,
    ));
    // The open-shell hybrid meta-GGA derivative is validated unsplit since #731, so the
    // split gate answers: no split anchor, refused by name.
    assert!(
        e.contains("range_split with a force or stress is not supported on the k-point UKS")
            && e.contains("SCAN0")
            && e.contains("a hybrid or other meta-GGA with a split has no anchor"),
        "{e}"
    );
}

/// Gamma-point RKS and UKS CAM-B3LYP on the SPLIT RS-GDF build (the pair the library used to
/// refuse): the CLI force and stress equal the routed library entries
/// (`gamma_{rks,uks}_rsh_{gradient,stress}` on the kept exchange, whose full-Coulomb fit runs the
/// split) bit for bit, and the unsplit library is another set of bits within the split's
/// truncation.
#[test]
#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
fn gamma_rsh_split_force_and_stress_equal_the_library() {
    for (tag, spin) in [
        ("g-rsh-rks-split", Spin::Rks),
        ("g-rsh-uks-split", Spin::Uks),
    ] {
        let base = Run {
            kpoints: false,
            rsgdf: true,
            range_split: true,
            ..Run::new(tag, spin, CAM, "optimize")
        };
        let rf = Run { steps: 0, ..base };
        let (e, x, g) = cli_force(&rf);
        let lib = lib_force(&rf, Some(&x));
        assert_force_bit_equal(tag, &(e, x.clone(), g.clone()), lib);
        let unsplit = Run {
            range_split: false,
            ..rf
        };
        let (_, gu) = lib_force(&unsplit, Some(&x));
        let d = max_diff(&g, &gu);
        eprintln!("{tag}: split vs unsplit force differs by {d:.2e}");
        assert_ne!(bits(&g), bits(&gu), "{tag}: the split changed no bit");
        assert!(d < 1e-6, "{tag}: {d:e}");
        let rs = Run {
            task: "stress",
            ..base
        };
        let c = cli_stress(&rs);
        assert_stress_bit_equal(tag, &c, lib_stress(&rs));
        let (_, su) = lib_stress(&Run {
            range_split: false,
            ..rs
        });
        let d = max_diff(&c.1, &su);
        eprintln!("{tag}: split vs unsplit stress differs by {d:.2e}");
        assert_ne!(bits(&c.1), bits(&su), "{tag}: the split changed no bit");
        assert!(d < 1e-6, "{tag}: {d:e}");
    }
}
