//! Converged two-step CASSCF energies against `pyscf.mcscf.CASSCF`.
//!
//! References: `testdata/reference/casscf_<system>_pyscf.json`, written by
//! `scripts/gen_casscf_refs.py`. PySCF runs on ferric's AO integrals
//! (hcore, overlap, ERIs, nuclear repulsion from `ferric.AoIntegrals`) and
//! converges from its own RHF orbitals on those integrals. Ferric starts here
//! from its own exact-J/K RHF; no orbital passes between the codes. The
//! generator settings (PySCF `conv_tol` 1e-12, `conv_tol_grad` 1e-6, FCI
//! `conv_tol` 1e-14) are recorded in each JSON, and the generator refuses
//! to write a reference PySCF did not converge.
//!
//! Systems, 6-31G, closed-shell RHF start:
//!
//! * H2O CAS(4,4) above 3 core orbitals (`water.xyz`);
//! * N2 CAS(6,6) above 4 (`n2.xyz`, r = 1.0977 Å);
//! * N2 CAS(6,6) at r = 1.6 Å (geometry in the JSON), natural occupations
//!   1.90 / 1.72 / 0.28 / 0.10, a system the prototype never ran;
//! * O2 CAS(8,6) above 4 with `(n_alpha, n_beta) = (5, 3)` (`o2.xyz`): the
//!   lowest `M_s = 1` state, the triplet ground state (PySCF `<S²>` = 2).
//!
//! and, cc-pVDZ, H2O CAS(6,6) above 2 core (`water.xyz`), run with the
//! DEFAULT second-order handling (`stability = "follow"`) on the dense and
//! direct integral routes with both optimizers. Its RHF start is
//! C2v-symmetric and the orbital gradient along every irrep-mixing rotation
//! vanishes there, so an optimizer can stop at the symmetric saddle
//! −76.0833414443 Ha (λ_min −0.045 Ha; PySCF with symmetry on reaches the
//! same energy) instead of the minimum −76.1134898595 Ha; which one it reaches
//! is decided by round-off (the dense AH run did one on the 2026-12-05 base and
//! the other on the batch after it). The 6-31G systems above do not stop at a
//! saddle from their RHF start, which is why they never exposed this. The
//! reference is the lowest of PySCF's plain and three perturbed starts
//! (`e_total_by_start` in the JSON).
//!
//! # Bar
//!
//! Near a minimum `E − E_min ≤ ‖g‖² / (2 λ_min)` for each code, so
//! `|ΔE| ≤ (‖g‖² + ‖g_ref‖²) / (2 λ_min) + conv_tol + 2 · 4 ε |E| √N_det`.
//! `λ_min` is the lowest eigenvalue of the CI-relaxed orbital Hessian by
//! central differences of ferric's analytic gradient (`h = 1e-4`) at ferric's
//! converged orbitals. `‖g_ref‖` is twice PySCF's packed gradient norm: its
//! packing omits this crate's factor 2 on some entries, so `2 ‖g_PySCF‖`
//! bounds the norm in this crate's convention.
//!
//! The run's own stability check (`CasScfConfig::stability`, analytic
//! CI-relaxed Hessian by Davidson) must give the same lowest eigenvalue,
//! within the finite-difference bar below plus its Davidson residual, and
//! the verdict STABLE.
//!
//! The converged point is a minimum, not a saddle on which both codes could
//! stop alike (as the BFGS, AH and PySCF point of N2 CAS(10,10)/cc-pVDZ is,
//! `book/src/17-multireference/05-casscf.md#casscf-proven-stationary`): `λ_min(h) > 2 |λ_min(2h) −
//! λ_min(h)| / 3 + n δg / h`. The
//! first term is twice the leading `O(h²)` truncation error of the central
//! difference (the factor 2 for the higher orders); the second is the
//! gradient error `δg = 8 r + 4 ε n_mo² max|F|` (`r` the CI threshold, the
//! bar of `tests/casscf.rs` anchor 1) in each Hessian element
//! `(g₊ − g₋)/(2h)`, `|δH_ij| <= δg/h`, over the `n` pairs through
//! `‖δH‖₂ <= n max|δH_ij|`.
//!
//! Physics vs artifact: if both codes reach the same minimum, `ΔE` sits inside
//! the bar and the natural occupations and canonical orbital energies agree to
//! first order in the orbital error. A different stationary point shows as
//! `ΔE` far outside the bar (1e-3 Ha scale) with different natural
//! occupations; it is recorded as a different solution, the bar is not
//! widened. The occupations and the eigenvalues of the core and virtual blocks
//! of `F^I + F^A` (ordering-free, sorted) are printed, not gated.
//!
//! The integral fingerprint in the JSON (sum of `h`, `E_nuc`) is re-checked to
//! rounding, so a drift in ferric's integrals fails here rather than as a
//! CASSCF difference.
//!
//! # Measured (2026-11-11)
//!
//! Tables in `book/src/17-multireference/05-casscf.md#casscf`.

mod casscf_common;

use casscf_common::{
    f64s, hessian_min_eig, maxabs, molecule_text, num, pyscf_reference, setup_text, EPS,
};
use ferric_ci::casscf::{CasScfConfig, CasScfProblem};
use ferric_ci::run_casscf;
use ferric_integrals::oneelectron::hcore;

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn case(name: &str) {
    case_with(name, |_| {});
}

/// [`case`] with `tweak` applied to the run's config after the reference's
/// active space is set (`stability = "check"` unless `tweak` changes it).
fn case_with(name: &str, tweak: impl Fn(&mut CasScfConfig)) {
    let r = pyscf_reference(name);
    assert!(
        r["converged"].as_bool() == Some(true),
        "{name}: reference not converged"
    );
    let xyz = r["xyz"].as_str().unwrap().to_string();
    if let Some(src) = r["xyz_source"].as_str().filter(|s| *s != "inline") {
        assert_eq!(xyz, molecule_text(src), "{name}: {src} changed");
    }
    let basis_name = r["basis"].as_str().unwrap();
    let (mol, prep, rhf) = setup_text(&xyz, basis_name);

    let fp = &r["integral_fingerprint"];
    let h = hcore(&prep);
    let hsum: f64 = h.sum();
    let habs: f64 = h.iter().map(|x| x.abs()).sum();
    let d_h = (hsum - num(fp, "hcore_sum")).abs();
    let d_nuc = (mol.nuclear_repulsion() - num(fp, "e_nuc")).abs();
    assert!(
        d_h <= 8.0 * EPS * habs && d_nuc <= 8.0 * EPS * mol.nuclear_repulsion(),
        "{name}: integrals moved since the reference (sum h {d_h:e}, E_nuc {d_nuc:e})"
    );

    let nel = r["n_elec_active"].as_array().unwrap();
    let cfg = CasScfConfig {
        n_core: r["n_core"].as_u64().unwrap() as usize,
        n_active: r["n_active"].as_u64().unwrap() as usize,
        n_elec_active: (
            nel[0].as_u64().unwrap() as usize,
            nel[1].as_u64().unwrap() as usize,
        ),
        canonicalize: true,
        stability: ferric_ci::CasScfStabilityMode::Check,
        ..Default::default()
    };
    let mut cfg = cfg;
    tweak(&mut cfg);
    let name = &format!(
        "{name} [{:?} {:?} {:?}]",
        cfg.integrals, cfg.optimizer, cfg.stability
    );
    let res = run_casscf(&mol, &prep, &rhf, &cfg).unwrap();
    assert!(
        res.converged,
        "{name}: not converged in {} iterations",
        res.iterations
    );
    let problem = CasScfProblem::new(&mol, &prep, res.mo_coeff.ncols(), &cfg).unwrap();
    let h = 1e-4;
    let lam = hessian_min_eig(&problem, &res.mo_coeff, h);
    let lam_2h = hessian_min_eig(&problem, &res.mo_coeff, 2.0 * h);
    let npair = problem.pairs().len() as f64;
    let pt = problem.evaluate(&res.mo_coeff).unwrap();
    let nmo = res.mo_coeff.ncols() as f64;
    let dg = 8.0 * cfg.ci_conv_thresh + 4.0 * EPS * nmo * nmo * maxabs(&pt.f_general);
    let lam_bar = 2.0 * (lam_2h - lam).abs() / 3.0 + npair * dg / h;
    eprintln!("{name}: lambda_min {lam:.6} (2h: {lam_2h:.6}); minimum bar {lam_bar:.2e}");
    assert!(
        lam > lam_bar,
        "{name}: lowest CI-relaxed orbital Hessian eigenvalue {lam:e} <= bar {lam_bar:e}: \
         not a minimum"
    );
    // The analytic CI-relaxed eigenvalue of the run's stability check equals
    // the finite-difference one within the finite-difference bar plus the
    // Davidson residual (a Ritz value's error is at most its residual).
    let st = res
        .stability
        .as_ref()
        .unwrap_or_else(|| panic!("{name}: the run carries no stability check"));
    let d_lam = (st.lowest_eigenvalue - lam).abs();
    let an_bar = lam_bar + st.residual;
    eprintln!(
        "{name}: analytic lambda_min {:.8} vs FD {lam:.8}: diff {d_lam:.1e} (bar {an_bar:.1e}); \
         {} products, {} Davidson iterations, CI response residual {:.1e}",
        st.lowest_eigenvalue, st.products, st.iterations, st.ci_response_residual
    );
    assert_eq!(
        st.verdict(),
        ferric_scf::stability::StabilityVerdict::Stable,
        "{name}: {}",
        st.summary()
    );
    assert!(
        d_lam <= an_bar,
        "{name}: analytic lambda_min {} vs FD {lam}: {d_lam:e} > bar {an_bar:e}",
        st.lowest_eigenvalue
    );

    let e_ref = num(&r, "e_total");
    let g_ref = 2.0 * num(&r, "grad_norm_pyscf");
    let conv_tol = num(&r["settings"], "mc_conv_tol");
    let round = 4.0 * EPS * res.e_total.abs() * (res.n_determinants as f64).sqrt();
    let bar = (res.grad_norm.powi(2) + g_ref.powi(2)) / (2.0 * lam) + conv_tol + 2.0 * round;
    let de = res.e_total - e_ref;

    let (nc, na) = (cfg.n_core, cfg.n_active);
    let occ = sorted(res.rdms.dm1.diag().to_vec());
    let occ_ref = sorted(f64s(&r, "natural_occupations"));
    let eps = res.mo_energy.as_ref().unwrap();
    let core = sorted(eps[..nc].to_vec());
    let virt = sorted(eps[nc + na..].to_vec());
    let d_occ = max_diff(&occ, &occ_ref);
    let d_core = max_diff(&core, &sorted(f64s(&r, "core_fock_eigenvalues")));
    let d_virt = max_diff(&virt, &sorted(f64s(&r, "virtual_fock_eigenvalues")));
    let offdiag = {
        let d = &res.rdms.dm1;
        let mut m = 0.0f64;
        for t in 0..na {
            for u in 0..na {
                if t != u {
                    m = m.max(d[(t, u)].abs());
                }
            }
        }
        m
    };
    eprintln!(
        "{name}: E {:.13} vs PySCF {e_ref:.13}: dE {de:.2e} (bar {bar:.2e}); |g| {:.1e} \
         (PySCF x2 {g_ref:.1e}); lambda_min {lam:.4}; iterations {}; CI residual {:.1e}\n  \
         natural occupations {:?} (max diff {d_occ:.1e}, max |dm1 off-diag| {:.1e})\n  \
         max diff core Fock eigenvalues {d_core:.1e}, virtual {d_virt:.1e}",
        res.e_total,
        res.grad_norm,
        res.iterations,
        res.ci_residual_norm,
        occ.iter()
            .rev()
            .map(|x| (x * 1e6).round() / 1e6)
            .collect::<Vec<_>>(),
        offdiag
    );
    assert!(maxabs(&res.rdms.dm1) > 0.0);
    assert!(de.abs() <= bar, "{name}: |dE| {:e} > bar {bar:e}", de.abs());
}

#[test]
fn h2o_cas44_631g_matches_pyscf() {
    case("h2o_cas44_631g");
}

#[test]
fn n2_cas66_631g_matches_pyscf() {
    case("n2_cas66_631g");
}

#[test]
fn n2_stretched_cas66_631g_matches_pyscf() {
    case("n2_r1.6_cas66_631g");
}

#[test]
fn o2_triplet_cas86_631g_matches_pyscf() {
    case("o2_triplet_cas86_631g");
}

/// Water CAS(6,6)/cc-pVDZ reaches the PySCF minimum with the default
/// `stability` on both exact integral routes and with both optimizers,
/// whichever of them the round-off sends to the symmetric saddle first.
#[test]
fn h2o_cas66_ccpvdz_reaches_the_pyscf_minimum_on_every_route() {
    use ferric_ci::{CasScfIntegrals, CasScfOptimizer, CasScfStabilityMode};
    for integrals in [
        CasScfIntegrals::Dense,
        CasScfIntegrals::Direct {
            thresh: ferric_ci::casscf_ints::DEFAULT_INTEGRAL_THRESH,
        },
    ] {
        for optimizer in [CasScfOptimizer::AugmentedHessian, CasScfOptimizer::Bfgs] {
            case_with("h2o_cas66_ccpvdz", |c| {
                c.integrals = integrals;
                c.optimizer = optimizer;
                c.stability = CasScfStabilityMode::default();
            });
        }
    }
}

/// With `stability = "check"` (no following) every route either stops at the
/// PySCF minimum and is STABLE, or stops above it at a point the check flags
/// UNSTABLE (λ_min < 0): a converged endpoint above the minimum is never
/// reported as a minimum. At least one route must stop at the saddle, or the
/// UNSTABLE branch went unexercised and the test proves nothing about it.
#[test]
fn h2o_cas66_ccpvdz_check_flags_every_endpoint_above_the_minimum() {
    use ferric_ci::{CasScfIntegrals, CasScfOptimizer, CasScfStabilityMode};
    use ferric_scf::stability::StabilityVerdict;
    let r = pyscf_reference("h2o_cas66_ccpvdz");
    let e_ref = num(&r, "e_total");
    let (mol, prep, rhf) = setup_text(r["xyz"].as_str().unwrap(), "cc-pvdz");
    let mut saddles = 0;
    for integrals in [
        CasScfIntegrals::Dense,
        CasScfIntegrals::Direct {
            thresh: ferric_ci::casscf_ints::DEFAULT_INTEGRAL_THRESH,
        },
    ] {
        for optimizer in [CasScfOptimizer::AugmentedHessian, CasScfOptimizer::Bfgs] {
            let cfg = CasScfConfig {
                n_core: 2,
                n_active: 6,
                n_elec_active: (3, 3),
                integrals,
                optimizer,
                stability: CasScfStabilityMode::Check,
                ..Default::default()
            };
            let res = run_casscf(&mol, &prep, &rhf, &cfg).unwrap();
            let st = res.stability.as_ref().expect("check ran");
            let de = res.e_total - e_ref;
            eprintln!(
                "{integrals:?} {optimizer:?}: E {:.10} (dE {de:.2e}), {}",
                res.e_total,
                st.summary()
            );
            assert!(res.converged, "{integrals:?} {optimizer:?}: not converged");
            if de.abs() < 1e-8 {
                assert_eq!(st.verdict(), StabilityVerdict::Stable, "{}", st.summary());
            } else {
                assert!(
                    de > 1e-3,
                    "{integrals:?} {optimizer:?}: E {} below PySCF",
                    res.e_total
                );
                assert_eq!(st.verdict(), StabilityVerdict::Unstable, "{}", st.summary());
                assert!(st.lowest_eigenvalue < -1e-3, "{}", st.summary());
                saddles += 1;
            }
        }
    }
    assert!(
        saddles >= 1,
        "no route stopped at the symmetric saddle: the UNSTABLE branch is unexercised"
    );
}
