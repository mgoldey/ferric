//! Screened range-separated hybrid (SRSH) on the PBE form, as a
//! parameterised functional name.
//!
//! ```text
//! E_xc = α E_x^{HF,SR}(ω) + (1 − α) E_x^{ωPBE,SR}(ω)
//!      + (α + β) E_x^{HF,LR}(ω) + (1 − α − β) E_x^{ωPBE,LR}(ω) + E_c^{PBE}
//! ```
//!
//! (`book/src/19-tddft/08-srsh.md#srsh-def`). `α` is the short-range and
//! `α + β` the long-range exact-exchange fraction; the dielectrically
//! screened form sets `α + β = 1/ε`. The semilocal split is the HJS ωPBE
//! model. The name
//!
//! ```text
//! SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)     α + β = 1/ε
//! SRSH-PBE(alpha=0.35, beta=-0.3233, omega=0.192) β given directly
//! ```
//!
//! resolves to libxc `HYB_GGA_XC_CAM_PBEH` with its external parameters
//! `[_alpha, _beta, _omega] = [α + β, −β, ω]` (libxc's CAM convention: `_alpha`
//! is the long-range fraction, `_alpha + _beta` the short-range one). That
//! functional's semilocal part is `(1 − _alpha) E_x^PBE − _beta E_x^{HJS,SR}(ω)
//! + E_c^PBE`, which is the SRSH complement above term by term; the
//! identity is pinned by `tests::cam_pbeh_is_the_srsh_complement`.
//!
//! Because the override lives in the NAME, every consumer that resolves the
//! functional by name (the SCF exchange mixing via the definition's CAM
//! coefficients, the libxc semilocal complement, the TDA/TDDFT exchange
//! mixing and its f_xc kernel, the PCM-solvated variants of each) receives the
//! same three numbers. An `xc_omega` override on top replaces ω only and keeps
//! α and β ([`crate::libxc::xc_def_from_name_nspin_omega`]).
//!
//! Other libxc CAM functionals are not offered through this route: their
//! `set_ext_params` does not always rebuild the semilocal complement to match
//! the exact-exchange coefficients it reports (`HYB_GGA_XC_LRC_WPBEH` with
//! non-default `_alpha`/`_beta` reports the requested CAM coefficients but
//! evaluates a different semilocal part; `tests::lrc_wpbeh_ext_params_are_not_the_srsh_form`).

use crate::libxc::{FunctionalFamily, LibxcError, XcDef, XcFunctional};

/// The libxc functional the SRSH name resolves to.
pub const SRSH_LIBXC_ID: &str = "HYB_GGA_XC_CAM_PBEH";

/// Agreement required between the requested and the libxc-reported CAM
/// coefficients after the external parameters are applied.
const CAM_READBACK_TOL: f64 = 1e-14;

/// Parsed SRSH parameters (paper convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SrshParams {
    /// Short-range exact-exchange fraction `α`.
    pub alpha: f64,
    /// `β`: the long-range fraction is `α + β`.
    pub beta: f64,
    /// Range-separation parameter ω (Bohr⁻¹).
    pub omega: f64,
}

impl SrshParams {
    /// Long-range exact-exchange fraction `α + β`.
    pub fn c_lr(&self) -> f64 {
        self.alpha + self.beta
    }

    /// libxc `HYB_GGA_XC_CAM_PBEH` external parameters `[_alpha, _beta, _omega]`.
    pub fn libxc_ext_params(&self) -> [f64; 3] {
        [self.c_lr(), -self.beta, self.omega]
    }
}

fn bad(name: &str, why: impl std::fmt::Display) -> LibxcError {
    LibxcError::Unsupported(format!(
        "{name}: {why}. Expected SRSH-PBE(alpha=<SR fraction>, eps=<dielectric> | \
         beta=<LR - SR>, omega=<bohr^-1>)"
    ))
}

/// `Some(params)` when `name` is an `SRSH-PBE(...)` specification, `None` for
/// any other name. A name that starts as one but is malformed is an error,
/// never `None`: falling through to the libxc name lookup would lose the
/// parameters.
pub fn parse_srsh_name(name: &str) -> Result<Option<SrshParams>, LibxcError> {
    let trimmed = name.trim();
    let head: String = trimmed
        .chars()
        .take_while(|c| *c != '(')
        .filter(|c| *c != '-' && *c != '_' && !c.is_whitespace())
        .collect::<String>()
        .to_uppercase();
    if head != "SRSHPBE" {
        return Ok(None);
    }
    let open = trimmed
        .find('(')
        .ok_or_else(|| bad(name, "no parameter list"))?;
    if !trimmed.ends_with(')') {
        return Err(bad(name, "the parameter list is not closed"));
    }
    let body = &trimmed[open + 1..trimmed.len() - 1];
    let (mut alpha, mut beta, mut eps, mut omega) = (None, None, None, None);
    for item in body.split(',') {
        let (k, v) = item
            .split_once('=')
            .ok_or_else(|| bad(name, format!("'{}' is not key=value", item.trim())))?;
        let key = k.trim().to_ascii_lowercase();
        let val: f64 = v
            .trim()
            .parse()
            .map_err(|_| bad(name, format!("'{}' is not a number", v.trim())))?;
        if !val.is_finite() {
            return Err(bad(name, format!("{key} = {val} is not finite")));
        }
        let slot = match key.as_str() {
            "alpha" => &mut alpha,
            "beta" => &mut beta,
            "eps" | "epsilon" => &mut eps,
            "omega" => &mut omega,
            other => return Err(bad(name, format!("unknown parameter '{other}'"))),
        };
        if slot.replace(val).is_some() {
            return Err(bad(name, format!("parameter '{key}' given twice")));
        }
    }
    let alpha = alpha.ok_or_else(|| bad(name, "alpha is required"))?;
    let omega = omega.ok_or_else(|| bad(name, "omega is required"))?;
    let beta = match (beta, eps) {
        (Some(_), Some(_)) => return Err(bad(name, "give beta or eps, not both")),
        (None, None) => return Err(bad(name, "beta or eps is required")),
        (Some(b), None) => b,
        (None, Some(e)) if e >= 1.0 => 1.0 / e - alpha,
        (None, Some(e)) => return Err(bad(name, format!("eps = {e} is below 1"))),
    };
    if !(0.0..=1.0).contains(&alpha) {
        return Err(bad(name, format!("alpha = {alpha} is outside [0, 1]")));
    }
    let lr = alpha + beta;
    if !(0.0..=1.0).contains(&lr) {
        return Err(bad(name, format!("alpha + beta = {lr} is outside [0, 1]")));
    }
    if omega <= 0.0 {
        return Err(bad(name, format!("omega = {omega} must be positive")));
    }
    Ok(Some(SrshParams { alpha, beta, omega }))
}

/// The `XcDef` of an SRSH-PBE specification at `nspin`.
pub fn srsh_pbe_def(p: SrshParams, nspin: u32) -> Result<XcDef, LibxcError> {
    let mut f = XcFunctional::new(SRSH_LIBXC_ID, nspin)?;
    let names = f.ext_param_names();
    let want = ["_alpha", "_beta", "_omega"];
    if names.len() != want.len() {
        return Err(LibxcError::ExtParamCount {
            expected: want.len(),
            got: names.len(),
        });
    }
    for (pos, (have, w)) in names.iter().zip(want).enumerate() {
        if have != w {
            return Err(LibxcError::ExtParamName {
                position: pos,
                actual: have.clone(),
                expected: w.to_string(),
            });
        }
    }
    f.set_ext_params(&p.libxc_ext_params())?;
    let cam = f
        .cam_coefficients()
        .ok_or_else(|| LibxcError::Unsupported(format!("{SRSH_LIBXC_ID}: no CAM coefficients")))?;
    let off = (cam.c_sr - p.alpha)
        .abs()
        .max((cam.c_lr - p.c_lr()).abs())
        .max((cam.omega - p.omega).abs());
    if off > CAM_READBACK_TOL {
        return Err(LibxcError::Unsupported(format!(
            "{SRSH_LIBXC_ID}: libxc reports c_sr = {}, c_lr = {}, omega = {} after \
             setting alpha = {}, alpha + beta = {}, omega = {}",
            cam.c_sr,
            cam.c_lr,
            cam.omega,
            p.alpha,
            p.c_lr(),
            p.omega
        )));
    }
    f.set_family(FunctionalFamily::RangeSepGga);
    Ok(XcDef {
        funcs: vec![f],
        cam: Some(cam),
        vv10: None,
        b3lyp_mix: None,
        weights: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::libxc::xc_def_from_name_nspin;

    fn p(alpha: f64, beta: f64, omega: f64) -> SrshParams {
        SrshParams { alpha, beta, omega }
    }

    #[test]
    fn parses_eps_and_beta_forms() {
        let a = parse_srsh_name("SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)")
            .unwrap()
            .unwrap();
        assert!((a.c_lr() - 1.0 / 37.5).abs() < 1e-15);
        assert_eq!(a.alpha, 0.35);
        let b = parse_srsh_name("srsh_pbe( omega=0.2,beta=-0.1 ,alpha=0.3)")
            .unwrap()
            .unwrap();
        assert_eq!(b, p(0.3, -0.1, 0.2));
        assert!(parse_srsh_name("PBE0").unwrap().is_none());
        assert!(parse_srsh_name("HYB_GGA_XC_CAM_PBEH").unwrap().is_none());
    }

    #[test]
    fn malformed_specifications_are_errors_not_fallthrough() {
        for bad in [
            "SRSH-PBE",
            "SRSH-PBE(alpha=0.35, eps=37.5)",
            "SRSH-PBE(alpha=0.35, omega=0.2)",
            "SRSH-PBE(alpha=0.35, eps=37.5, beta=0.1, omega=0.2)",
            "SRSH-PBE(alpha=0.35, eps=0.5, omega=0.2)",
            "SRSH-PBE(alpha=0.35, eps=37.5, omega=0)",
            "SRSH-PBE(alpha=0.35, eps=37.5, omega=-0.1)",
            "SRSH-PBE(alpha=1.35, eps=37.5, omega=0.2)",
            "SRSH-PBE(alpha=0.35, beta=0.9, omega=0.2)",
            "SRSH-PBE(alpha=0.35, eps=37.5, omega=0.2, gamma=1)",
            "SRSH-PBE(alpha=0.35, alpha=0.3, eps=2, omega=0.2)",
            "SRSH-PBE(alpha=x, eps=2, omega=0.2)",
            "SRSH-PBE(alpha=0.35, eps=2, omega=0.2",
        ] {
            assert!(parse_srsh_name(bad).is_err(), "{bad} was accepted");
        }
    }

    #[test]
    fn libxc_reports_the_requested_coefficients() {
        for nspin in [1, 2] {
            let d = xc_def_from_name_nspin("SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)", nspin)
                .unwrap();
            let cam = d.cam.unwrap();
            assert!((cam.c_sr - 0.35).abs() < 1e-15, "{cam:?}");
            assert!((cam.c_lr - 1.0 / 37.5).abs() < 1e-15, "{cam:?}");
            assert!((cam.omega - 0.192).abs() < 1e-15, "{cam:?}");
            let k = crate::libxc::k_mix_from_xc_def(&d);
            assert!(k.sr == cam.c_sr && k.lr == cam.c_lr && k.omega == cam.omega);
            assert_eq!(d.funcs[0].applied_ext_params().unwrap().len(), 3);
        }
    }

    /// Per-point energy density of `def` (unpolarised GGA).
    fn exc(def: &XcDef, rho: &[f64], sigma: &[f64]) -> Vec<f64> {
        let f = &def.funcs[0];
        let n = rho.len();
        let (mut e, mut vr, mut vs) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        f.eval_gga_unpolarized(rho, sigma, &mut e, &mut vr, &mut vs);
        e.iter().zip(rho).map(|(e, r)| e * r).collect()
    }

    fn component(name: &str, omega: Option<f64>) -> XcDef {
        let mut f = XcFunctional::new(name, 1).unwrap();
        if let Some(w) = omega {
            let names = f.ext_param_names();
            let mut v = f.ext_param_defaults();
            v[names.iter().position(|n| n == "_omega").unwrap()] = w;
            f.set_ext_params(&v).unwrap();
        }
        XcDef {
            funcs: vec![f],
            cam: None,
            vv10: None,
            b3lyp_mix: None,
            weights: None,
        }
    }

    fn probe_points() -> (Vec<f64>, Vec<f64>) {
        let n = 40;
        let rho: Vec<f64> = (0..n)
            .map(|i| 10f64.powf(-4.0 + 5.0 * i as f64 / n as f64))
            .collect();
        let sigma: Vec<f64> = rho
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.powf(8.0 / 3.0) * 10f64.powf(-2.0 + 3.5 * ((i * 7) % n) as f64 / n as f64)
            })
            .collect();
        (rho, sigma)
    }

    /// `(1 − (α+β)) E_x^PBE + (α+β − α) E_x^{HJS,SR}(ω) + E_c^PBE` equals the
    /// resolved functional point by point, so the semilocal complement carries
    /// the same α, β and ω as the exact exchange.
    #[test]
    fn cam_pbeh_is_the_srsh_complement() {
        let (rho, sigma) = probe_points();
        let pbe = exc(&component("GGA_X_PBE", None), &rho, &sigma);
        let c = exc(&component("GGA_C_PBE", None), &rho, &sigma);
        for sp in [
            p(0.35, 1.0 / 37.5 - 0.35, 0.192),
            p(0.2, 0.8, 0.3),
            p(0.0, 0.5, 0.1),
        ] {
            let name = format!(
                "SRSH-PBE(alpha={}, beta={}, omega={})",
                sp.alpha, sp.beta, sp.omega
            );
            let got = exc(&xc_def_from_name_nspin(&name, 1).unwrap(), &rho, &sigma);
            let sr = exc(&component("GGA_X_HJS_PBE", Some(sp.omega)), &rho, &sigma);
            for i in 0..rho.len() {
                let want = (1.0 - sp.c_lr()) * pbe[i] + sp.beta * sr[i] + c[i];
                assert!(
                    (got[i] - want).abs() <= 1e-12 * want.abs().max(1e-10),
                    "{name} point {i}: {} vs {want}",
                    got[i]
                );
            }
        }
    }

    /// The reason the route is restricted to CAM_PBEH: LRC-ωPBEh with
    /// changed external parameters is not the SRSH form of the CAM
    /// coefficients libxc then reports.
    #[test]
    fn lrc_wpbeh_ext_params_are_not_the_srsh_form() {
        let (rho, sigma) = probe_points();
        let mut f = XcFunctional::new("HYB_GGA_XC_LRC_WPBEH", 1).unwrap();
        f.set_ext_params(&[0.5, -0.3, 0.25]).unwrap();
        let cam = f.cam_coefficients().unwrap();
        assert!((cam.c_lr - 0.5).abs() < 1e-15 && (cam.c_sr - 0.2).abs() < 1e-15);
        let lrc = XcDef {
            funcs: vec![f],
            cam: Some(cam),
            vv10: None,
            b3lyp_mix: None,
            weights: None,
        };
        let got = exc(&lrc, &rho, &sigma);
        let want = exc(
            &xc_def_from_name_nspin("SRSH-PBE(alpha=0.2, beta=0.3, omega=0.25)", 1).unwrap(),
            &rho,
            &sigma,
        );
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() / b.abs())
            .fold(0.0, f64::max);
        assert!(
            worst > 1e-2,
            "LRC-wPBEh now matches the SRSH form ({worst:e}); revisit"
        );
    }

    /// Per-point (e·ρ, vrho, vsigma) of `def` (unpolarised GGA).
    fn exc_v(def: &XcDef, rho: &[f64], sigma: &[f64]) -> [Vec<f64>; 3] {
        let f = &def.funcs[0];
        let n = rho.len();
        let (mut e, mut vr, mut vs) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        f.eval_gga_unpolarized(rho, sigma, &mut e, &mut vr, &mut vs);
        let er = e.iter().zip(rho).map(|(e, r)| e * r).collect();
        [er, vr, vs]
    }

    /// Limits of the family that libxc ships under their own names, with the
    /// same semilocal model (HJS ωPBE, PBE correlation):
    ///
    /// * ε = 1 (α + β = 1): LRC-ωPBEh (α = 0.2, ω = 0.2) and LRC-ωPBE
    ///   (α = 0, ω = 0.3);
    /// * β = 0: PBE0 at any ω (the HJS term carries weight β = 0).
    ///
    /// The α + β = 0 edge has no exact named twin:
    /// [`hjs_pbe_is_not_the_alpha_plus_beta_zero_limit`].
    ///
    /// The exact-exchange coefficients and exc, vrho, vsigma agree
    /// pointwise. (The SCF/TDDFT level is `tests/srsh_limits.rs`.)
    #[test]
    fn named_limits_of_the_family() {
        let (rho, sigma) = probe_points();
        for (srsh, named, sr, lr, omega) in [
            (
                "SRSH-PBE(alpha=0.2, eps=1, omega=0.2)",
                "HYB_GGA_XC_LRC_WPBEH",
                0.2,
                1.0,
                0.2,
            ),
            (
                "SRSH-PBE(alpha=0, eps=1, omega=0.3)",
                "HYB_GGA_XC_LRC_WPBE",
                0.0,
                1.0,
                0.3,
            ),
            (
                "SRSH-PBE(alpha=0.25, beta=0, omega=0.2)",
                "PBE0",
                0.25,
                0.25,
                0.2,
            ),
        ] {
            for nspin in [1, 2] {
                let a = xc_def_from_name_nspin(srsh, nspin).unwrap();
                let b = xc_def_from_name_nspin(named, nspin).unwrap();
                let (ka, kb) = (
                    crate::libxc::k_mix_from_xc_def(&a),
                    crate::libxc::k_mix_from_xc_def(&b),
                );
                assert!(
                    (ka.sr - sr).abs() < 1e-15 && (ka.lr - lr).abs() < 1e-15,
                    "{srsh}: {ka:?}"
                );
                assert!((ka.omega - omega).abs() < 1e-15, "{srsh}: {ka:?}");
                assert!(
                    (kb.sr - sr).abs() < 1e-15 && (kb.lr - lr).abs() < 1e-15,
                    "{named}: {kb:?}"
                );
                // A global hybrid has no ω; the β = 0 SRSH keeps its ω, with
                // zero weight on the long-range increment.
                if named != "PBE0" {
                    assert!((kb.omega - omega).abs() < 1e-15, "{named}: {kb:?}");
                }
            }
            let a = exc_v(&xc_def_from_name_nspin(srsh, 1).unwrap(), &rho, &sigma);
            let b = exc_v(&xc_def_from_name_nspin(named, 1).unwrap(), &rho, &sigma);
            for (what, x, y) in [
                ("exc", &a[0], &b[0]),
                ("vrho", &a[1], &b[1]),
                ("vsigma", &a[2], &b[2]),
            ] {
                for i in 0..rho.len() {
                    assert!(
                        (x[i] - y[i]).abs() <= 1e-12 * y[i].abs().max(1e-10),
                        "{srsh} vs {named}, {what} point {i}: {} vs {}",
                        x[i],
                        y[i]
                    );
                }
            }
        }
    }

    /// libxc's HSE-type `HYB_GGA_XC_HJS_PBE` (SR exact exchange 0.25, none at
    /// long range, ω = 0.11) has the SRSH coefficients at α = 0.25,
    /// β = −0.25, but builds its full-range semilocal exchange from the HJS
    /// model at ω = 0 instead of `GGA_X_PBE`. The HJS fit reproduces PBE
    /// exchange only to ~1e-7 to 4e-5 relative, so the two differ by that
    /// much (SCF: 3.4e-5 Ha on formaldehyde/6-31G). SRSH-PBE keeps
    /// `GGA_X_PBE` (the CAM_PBEH complement, PySCF-anchored); this pins the
    /// difference so a libxc change shows up.
    #[test]
    fn hjs_pbe_is_not_the_alpha_plus_beta_zero_limit() {
        let (rho, sigma) = probe_points();
        let srsh = "SRSH-PBE(alpha=0.25, beta=-0.25, omega=0.11)";
        let a = xc_def_from_name_nspin(srsh, 1).unwrap();
        let b = xc_def_from_name_nspin("HYB_GGA_XC_HJS_PBE", 1).unwrap();
        let (ka, kb) = (
            crate::libxc::k_mix_from_xc_def(&a),
            crate::libxc::k_mix_from_xc_def(&b),
        );
        assert!((ka.sr - kb.sr).abs() < 1e-15 && (ka.lr - kb.lr).abs() < 1e-15);
        assert!((ka.omega - kb.omega).abs() < 1e-15 && ka.lr == 0.0);
        let ea = exc(&a, &rho, &sigma);
        let eb = exc(&b, &rho, &sigma);
        let worst = ea
            .iter()
            .zip(&eb)
            .map(|(x, y)| (x - y).abs() / y.abs())
            .fold(0.0, f64::max);
        assert!(
            worst > 1e-8 && worst < 1e-3,
            "SRSH(alpha+beta=0) vs HJS-PBE: max relative exc difference {worst:e}; revisit"
        );
    }

    /// The response side reads the same three numbers: the exchange mixing
    /// of TDA/TDDFT and the f_xc kernel's libxc handle.
    #[test]
    fn response_resolution_carries_the_override() {
        let name = "SRSH-PBE(alpha=0.3, beta=0.2, omega=0.15)";
        let r = crate::lr_kernel::resolve_response_xc(name, "test").unwrap();
        assert_eq!((r.c_sr, r.c_lr, r.omega), (0.3, 0.3 + 0.2, 0.15));
        assert_eq!(
            r.xc_kernel.funcs[0].applied_ext_params().unwrap(),
            &p(0.3, 0.2, 0.15).libxc_ext_params()
        );
        assert_eq!(r.xc_kernel.funcs[0].nspin, 2);
    }

    #[test]
    fn omega_override_keeps_alpha_and_beta() {
        let name = "SRSH-PBE(alpha=0.35, eps=37.5, omega=0.192)";
        let d = crate::libxc::xc_def_from_name_nspin_omega(name, 2, 0.25).unwrap();
        let cam = d.cam.unwrap();
        assert!((cam.omega - 0.25).abs() < 1e-15);
        let lx = d.funcs[0].cam_coefficients().unwrap();
        assert!((lx.c_sr - 0.35).abs() < 1e-15, "{lx:?}");
        assert!((lx.c_lr - 1.0 / 37.5).abs() < 1e-15, "{lx:?}");
        assert!((lx.omega - 0.25).abs() < 1e-15, "{lx:?}");
        let beta = 1.0 / 37.5 - 0.35;
        let mut want = p(0.35, beta, 0.192).libxc_ext_params();
        want[2] = 0.25;
        assert_eq!(d.funcs[0].applied_ext_params().unwrap(), &want);
    }
}
