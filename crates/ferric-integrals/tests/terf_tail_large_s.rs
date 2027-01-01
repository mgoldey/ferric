//! Regression anchors for the terfc out-of-table route at large
//! s = phi^2 r0^2, reached only with a decoupled omega
//! (`Operator::terfc_with_omega`, s <= (r0*omega)^2).
//!
//! `terf_G_tail` formed G = F - Delta with a tail sum whose truncation index
//! is capped at 260, which cuts the sum below s from s ~ 122 up. Measured
//! against a 50-digit mpmath evaluation of the defining series, G was wrong by
//! 9e1 x F_m(S) at (S, s) = (80, 120) and 1.9e4 x F at (120, 120). That made
//! the terfc integral of tight pairs ~0 instead of ~Coulomb and
//! (P|Q)_terfc indefinite (A24 #20/#21, Ar, r0*omega = 32, aug-cc-pVDZ-RI).
//! Past TERF_TAIL_S_MAX = 100 the route now evaluates the series directly
//! (terf_G_series below S, s = 700, the log-space variant at or above it;
//! anchors cover both sides of that switch).
//!
//! References: G_{m,0}(S,s) = sum_i df(2i) * nabla^m pmf_S(i) * cdf_s(i), with
//! df(2i) = (2i)!!/(2i+1)!!, summed in 50- to 60-digit arithmetic; F_m(S) is the
//! Boys function. Each value is called through the test-only FFI hook
//! `scf_terfc_debug_tail_G`, the exact route `terf_aux` takes in production.

// Link the crate (and thereby the shim static library that carries the hook).
use ferric_integrals as _;

use std::os::raw::{c_double, c_int};

unsafe extern "C" {
    fn scf_terfc_debug_tail_G(s_big: c_double, s_small: c_double, m: c_int) -> c_double;
}

/// (S, s, m, G reference, F_m(S) reference)
#[rustfmt::skip]
const ANCHORS: &[(f64, f64, i32, f64, f64)] = &[
    (50.0, 120.0, 0, 2.4913212707084346e-9, 1.2533141373155003e-1),
    (80.0, 120.0, 0, 2.2152984140766689e-4, 9.9083182440150275e-2),
    (120.0, 120.0, 0, 4.0450539844910401e-2, 8.0901079689820802e-2),
    (120.0, 120.0, 4, 3.4714605838991235e-7, 2.5603459464913629e-9),
    (200.0, 120.0, 2, 1.1637301640197286e-6, 1.1749820037332815e-6),
    (300.0, 200.0, 0, 5.1166157329547821e-2, 5.1166335397324424e-2),
    (300.0, 200.0, 6, -4.9145403400081346e-12, 1.1399906902760361e-14),
    (120.0, 400.0, 1, -6.0499513154747986e-39, 3.3708783204092001e-4),
    (300.0, 400.0, 3, -1.3181002015028116e-8, 3.5532177359253073e-9),
    // Dispatch boundary: S, s < 700 stays on terf_G_series ...
    (699.0, 699.0, 0, 1.6760090414009784e-2, 3.3520180828019568e-2),
    // ... and S or s >= 700 takes terf_G_series_logspace.
    (700.0, 700.0, 0, 1.6748114642266969e-2, 3.3496229284533939e-2),
    (700.0, 700.0, 1, -3.4517991811266645e-4, 2.3925878060381385e-5),
    (1000.0, 1000.0, 0, 1.4012478040994822e-2, 2.8024956081989643e-2),
    (1000.0, 1000.0, 2, -3.6449064146925388e-7, 2.1018717061492233e-8),
    (300.0, 800.0, 0, 8.1969648568741487e-56, 5.1166335397324424e-2),
    (800.0, 750.0, 0, 2.8136505797558962e-2, 3.1332853432887506e-2),
];

#[test]
fn terf_tail_matches_reference_past_old_cap() {
    let mut worst = 0.0f64;
    for &(big, small, m, g_ref, f_ref) in ANCHORS {
        let g = unsafe { scf_terfc_debug_tail_G(big, small, m) };
        assert!(g.is_finite(), "non-finite G at S={big} s={small} m={m}");
        // Error measured against the integral's own scale: the larger of
        // |G| and F_m(S) (G_m can exceed F_m for m > 0 near S ~ s).
        let scale = g_ref.abs().max(f_ref);
        let rel = (g - g_ref).abs() / scale;
        worst = worst.max(rel);
        assert!(
            rel < 1e-9,
            "S={big} s={small} m={m}: G={g:e}, reference {g_ref:e}, error/scale {rel:.1e}"
        );
    }
    eprintln!("terf tail large-s anchors: worst error/scale {worst:.1e}");
}
