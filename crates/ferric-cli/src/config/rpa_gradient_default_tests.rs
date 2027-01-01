use super::*;
use ferric_rpa::gradient::RpaGradientMethod;

fn rpa(gradient: Option<&str>, trunc: Option<f64>) -> RpaCfg {
    RpaCfg {
        gradient: gradient.map(str::to_string),
        trunc_thresh: trunc,
        ..RpaCfg::default()
    }
}

/// An unset `[rpa] gradient` is not parsed to a method (it resolves in
/// `RpaGradientMethod::resolve_default`), and the unset `trunc_thresh` is 0
/// whatever the gradient method.
#[test]
fn unset_gradient_resolves_late_and_every_method_is_full_rank() {
    let trunc = |c: &RpaCfg| {
        c.pdep_config(c.rpa_quadrature().unwrap(), 0, None)
            .unwrap()
            .trunc_thresh
    };
    let c = rpa(None, None);
    let req = c.requested_gradient().unwrap();
    assert_eq!(req, None);
    assert_eq!(trunc(&c), 0.0);

    let c = rpa(Some("analytic"), None);
    let req = c.requested_gradient().unwrap();
    assert_eq!(req, Some(RpaGradientMethod::Analytic));
    assert_eq!(trunc(&c), 0.0);

    let c = rpa(Some("fd"), None);
    let req = c.requested_gradient().unwrap();
    assert!(matches!(
        req,
        Some(RpaGradientMethod::FiniteDifference { .. })
    ));
    assert_eq!(trunc(&c), 0.0);

    let c = rpa(None, Some(1e-3));
    assert_eq!(trunc(&c), 1e-3);
    assert!(rpa(Some("numeric"), None).requested_gradient().is_err());
}

/// `[scf] rsh_sr_ace` round-trips through the TOML parse and the
/// load-time validation: an integer refresh interval of at least 2.
#[test]
fn rsh_sr_ace_parses_and_validates() {
    let cfg = |kind: &str, task: &str, extra: &str| {
        toml::from_str::<Config>(&format!(
            "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\
             [basis]\nname = \"sto-3g\"\n\
             [method]\nkind = \"{kind}\"\ntask = \"{task}\"\n{extra}"
        ))
        .expect("test config must parse")
    };
    let ok = cfg("ksdft", "energy", "[scf]\nrsh_sr_ace = 3\n");
    assert_eq!(ok.scf.rsh_sr_ace, Some(3));
    ok.scf.validate().expect("k = 3 is valid");
    assert_eq!(cfg("ksdft", "energy", "").scf.rsh_sr_ace, None);
    for bad in [0, 1] {
        let c = cfg("ksdft", "energy", &format!("[scf]\nrsh_sr_ace = {bad}\n"));
        let e = c.scf.validate().expect_err("below 2 must be refused");
        assert!(e.contains("rsh_sr_ace"), "{e}");
    }
    let src = "[molecule]\nxyz = \"testdata/molecules/water.xyz\"\n\
               [basis]\nname = \"sto-3g\"\n[method]\nkind = \"ksdft\"\n\
               [scf]\nrsh_sr_ace = \"3\"\n";
    assert!(
        toml::from_str::<Config>(src).is_err(),
        "a string is not an interval"
    );
}
