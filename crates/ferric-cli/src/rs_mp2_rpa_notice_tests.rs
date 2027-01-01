use super::rs_mp2_rpa_notices as notices;

#[test]
fn erf_prints_the_omega_notice_and_terf_adds_its_own() {
    let erf = notices(false);
    assert_eq!(erf.len(), 1);
    assert!(erf[0].contains("choice of omega is not"));
    let terf = notices(true);
    assert_eq!(terf.len(), 2);
    assert!(terf[1].contains("attenuator = \"terf\""));
}
