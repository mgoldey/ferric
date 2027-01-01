use super::{parameter_fit_notices, Config, Molecule};

fn notices(kind: &str, basis: &str, mp2: &str) -> Vec<String> {
    let cfg: Config = toml::from_str(&format!(
        "[molecule]\nxyz = \"w.xyz\"\n[basis]\nname = \"{basis}\"\n\
         [method]\nkind = \"{kind}\"\n[mp2]\n{mp2}\n"
    ))
    .unwrap();
    let water = "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";
    parameter_fit_notices(&cfg, &Molecule::parse_xyz(water, 0, 1).unwrap())
}

#[test]
fn the_fitted_setting_is_silent() {
    for (kind, basis, mp2) in [
        ("mp2-v", "aug-cc-pvtz", "frozen_core = 1"),
        ("scs-mp2-2terfc", "aug-cc-pvtz", "frozen_core = 1"),
        ("att-rimp2", "aug-cc-pvdz", ""),
        (
            "att-rimp2",
            "cc-pvdz",
            "frozen_core = 1\natt_operator = \"terfc\"",
        ),
        ("rimp2", "cc-pvdz", ""),
    ] {
        assert!(notices(kind, basis, mp2).is_empty(), "{kind} {basis}");
    }
}

#[test]
fn another_basis_or_core_warns() {
    assert_eq!(notices("att-rimp2", "cc-pvdz", "").len(), 1);
    assert_eq!(
        notices("att-rimp2", "cc-pvdz", "att_operator = \"terfc\"").len(),
        1
    );
    assert_eq!(
        notices("scs-mp2-2terfc", "aug-cc-pvtz", "frozen_core = 0").len(),
        1
    );
    let n = notices(
        "mp2-v",
        "cc-pvdz",
        "frozen_core = 1\nmp2v_attenuator = \"erfc\"",
    );
    assert_eq!(n.len(), 2);
    assert!(n[0].contains("cc-pvdz") && n[1].contains("erfc"));
}

#[test]
fn named_parameters_are_the_callers_own() {
    assert!(notices("att-rimp2", "cc-pvdz", "omega = 0.3").is_empty());
    let all = "r0_bonded = 0.8\nr0_nonbonded = 1.1\nc_os = 1.0\nc_ss = 1.0";
    assert!(notices("scs-mp2-2terfc", "cc-pvdz", all).is_empty());
}
