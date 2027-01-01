use super::TddftCfg;
use ferric_tddft::TddftSolver;

#[test]
fn solver_key_is_strict() {
    let with = |s: Option<&str>| TddftCfg {
        solver: s.map(str::to_string),
        ..TddftCfg::default()
    };
    assert_eq!(with(None).solver().unwrap(), TddftSolver::Auto);
    assert_eq!(
        with(Some("Davidson")).solver().unwrap(),
        TddftSolver::Davidson
    );
    assert_eq!(with(Some("dense")).solver().unwrap(), TddftSolver::Dense);
    let e = with(Some("lanczos")).solver().unwrap_err();
    assert!(e.contains("[tddft] solver"), "{e}");
}

#[test]
fn spin_key_is_strict() {
    use ferric_tddft::ResponseSpin;
    let with = |s: Option<&str>| TddftCfg {
        spin: s.map(str::to_string),
        ..TddftCfg::default()
    };
    assert_eq!(with(None).spin().unwrap(), ResponseSpin::Singlet);
    assert_eq!(with(Some("Triplet")).spin().unwrap(), ResponseSpin::Triplet);
    assert_eq!(with(Some("singlet")).spin().unwrap(), ResponseSpin::Singlet);
    let e = with(Some("quintet")).spin().unwrap_err();
    assert!(e.contains("[tddft] spin"), "{e}");
}
