//! Is COSX `K(D)` a LINEAR map of the density? A diagnostic for the SCF's
//! `dp_max` plateau (RIJCOSX C12/cc-pVDZ: `dp_max` 1.5e-5, 1.4e-5, 1.0e-5
//! against the 1e-5 gate while `dp_rms` sits at 1-2e-7 and `dE` at ~9e-11).
//!
//! On a fixed grid the unscreened COSX build is EXACTLY linear in `D`
//! (`Ktilde = X (A (D X))^T`, then a fixed fit), so its quadrature error is a
//! fixed linear operator, not noise, and cannot stall a DIIS fixed point. Only
//! the DENSITY-DEPENDENT masks make `K` piecewise: the pair screen (per
//! sub-batch `fmax` of `F = D X`), the `Λ` row mask (`eps_d` on shell maxima
//! of `D`) and the touched-shell set `B` that follows them. This measures the
//! second difference
//!
//! ```text
//!     N = K(D0 + Δ) + K(D0 - Δ) - 2 K(D0)
//! ```
//!
//! (zero for a linear map up to rounding) for a perturbation `Δ` with the
//! sparsity of `D0` (`Δ_ij = δ r_ij D0_ij / max|D0|`, `r` symmetric uniform in
//! `[-1, 1]`, so `max|Δ| <= δ`), per mask variant, and the uncoupled orbital
//! response of `δF = N / 2` (`δD = 2 (C_v κ C_o^T + h.c.)`, `κ_ai = (C_a^T δF
//! C_i) / (ε_i − ε_a)`), i.e. the density jitter such a K defect produces.
//!
//! Artifact hypothesis: a linear map gives `max|N| ~ 1e-14 max|K|` for every
//! variant with the density masks off; if the masks are off and `N` is still
//! large, the harness (not the screen) is broken. The `noscreen_dense`
//! variant is that control.
//!
//! `#[ignore]`, env-driven (`COSX_DIAG_XYZ` path, default water;
//! `COSX_DIAG_BASIS` default cc-pvdz; `COSX_DIAG_DELTA` default 1e-5;
//! `COSX_DIAG_VARIANTS` comma list of `default`, `epsd0`, `noscreen`,
//! `noscreen_dense`, default `default,noscreen_dense`).

use ferric_core::basis::bundled;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::cosx_k::{CosxConfig, CosxHalfTransform, CosxK, COSX_DEFAULT_EPS_AO};
use ferric_scf::fock::KBuilder;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::{s, Array2};

const WATER: &str = "3
water
O  0.0000  0.0000  0.1173
H  0.0000  0.7572 -0.4692
H  0.0000 -0.7572 -0.4692
";

fn max_abs(a: &Array2<f64>) -> f64 {
    a.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
}

/// Deterministic symmetric uniform `[-1, 1]` matrix (64-bit LCG).
fn sym_random(n: usize, seed: u64) -> Array2<f64> {
    let mut x = seed;
    let mut r = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
            r[(i, j)] = v;
            r[(j, i)] = v;
        }
    }
    r
}

fn variant(name: &str) -> CosxConfig {
    let base = CosxConfig {
        final_grid: None,
        ..CosxConfig::default()
    };
    match name {
        "default" => base,
        "epsd0" => CosxConfig {
            half_transform: CosxHalfTransform::Sparse {
                eps_ao: COSX_DEFAULT_EPS_AO,
                eps_d: 0.0,
            },
            ..base
        },
        "noscreen" => CosxConfig {
            screen_thresh: None,
            ..base
        },
        "noscreen_dense" => CosxConfig {
            screen_thresh: None,
            half_transform: CosxHalfTransform::Dense,
            ..base
        },
        other => panic!("unknown COSX_DIAG_VARIANTS entry {other:?}"),
    }
}

#[test]
#[ignore = "diagnostic: COSX_DIAG_* env; minutes at C12/cc-pVDZ"]
fn cosx_k_second_difference_per_mask_variant() {
    let mol = match std::env::var("COSX_DIAG_XYZ") {
        Ok(p) => Molecule::load_xyz(&p).expect("xyz"),
        Err(_) => Molecule::parse_xyz(WATER, 0, 1).expect("water"),
    };
    let basis = std::env::var("COSX_DIAG_BASIS").unwrap_or_else(|_| "cc-pvdz".into());
    let delta: f64 = std::env::var("COSX_DIAG_DELTA")
        .ok()
        .map(|v| v.parse().expect("COSX_DIAG_DELTA"))
        .unwrap_or(1e-5);
    let variants =
        std::env::var("COSX_DIAG_VARIANTS").unwrap_or_else(|_| "default,noscreen_dense".into());

    let bs = bundled(&basis).expect("basis");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).expect("schwarz");
    let ctx = ParallelContext::default();
    let aux = "def2-universal-jkfit".to_string();
    let mut cfg = RhfConfig::default().with_density_conv(1e-8);
    cfg.df_j_aux = Some(ferric_scf::options::AuxBasis::parse(&aux.clone()).unwrap());
    cfg.df_k_aux = Some(ferric_scf::options::AuxBasis::parse(&aux).unwrap());
    let res = solve_rhf(&ctx, &mol, &prep, op, &bounds, &cfg).expect("rhf");
    assert!(res.converged, "reference RHF did not converge");
    let d0 = res.density_total.clone();
    let n = prep.nbasis();
    let nocc = (mol.nelec() / 2) as usize;
    let c = res.mos_r();
    let eps = res.eps_r();
    let (co, cv) = (c.slice(s![.., ..nocc]), c.slice(s![.., nocc..]));

    let r = sym_random(n, 0x5eed_c05c);
    let dmax = max_abs(&d0);
    let dd = Array2::from_shape_fn((n, n), |(i, j)| delta * r[(i, j)] * d0[(i, j)] / dmax);
    let dp = &d0 + &dd;
    let dm = &d0 - &dd;
    eprintln!(
        "[diag] nbf {n}, nocc {nocc}, max|D0| {dmax:.3e}, max|Δ| {:.3e}, HOMO-LUMO {:.4} Ha",
        max_abs(&dd),
        eps[nocc] - eps[nocc - 1]
    );

    for name in variants.split(',').map(str::trim).filter(|v| !v.is_empty()) {
        let mut kb = CosxK::new(&ctx, &mol, &prep, variant(name), usize::MAX).expect("CosxK");
        let mut ks = Vec::new();
        let mut kept = Vec::new();
        let t0 = std::time::Instant::now();
        for d in [&d0, &dp, &dm] {
            let mut k = Array2::<f64>::zeros((n, n));
            kb.build(d, &mut k).expect("build");
            kept.push(kb.last_timings().pairs_kept);
            ks.push(k);
        }
        let nk = &ks[1] + &ks[2] - &ks[0] * 2.0;
        // One-sided difference: the K change that is NOT the linear response.
        let lin = &ks[1] - &ks[0];
        let df = &nk * 0.5;
        let fvo = cv.t().dot(&df).dot(&co);
        let kappa =
            Array2::from_shape_fn(fvo.dim(), |(a, i)| fvo[(a, i)] / (eps[i] - eps[nocc + a]));
        let x = cv.dot(&kappa).dot(&co.t());
        let ddel = (&x + &x.t()) * 2.0;
        eprintln!(
            "[diag] {name:>15}: max|K| {:.3e} max|K(D+Δ)-K(D)| {:.3e} max|N| {:.3e} (rel {:.2e}) \
             -> uncoupled max|δD| {:.3e}, rms|δD| {:.3e}; kept pair-pts {:?}; {:.1} s",
            max_abs(&ks[0]),
            max_abs(&lin),
            max_abs(&nk),
            max_abs(&nk) / max_abs(&ks[0]),
            max_abs(&ddel),
            (ddel.iter().map(|v| v * v).sum::<f64>() / (n * n) as f64).sqrt(),
            kept,
            t0.elapsed().as_secs_f64()
        );
    }
}
