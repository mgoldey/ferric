use super::scf_functional;
use ferric_scf::df_j::ri_j_site_for_functional;
use ferric_scf::rhf::RhfConfig;

/// The run-start RI-J site of `method` with `[dft] functional = xc`.
fn overlap_site(method: &str, xc: Option<&str>) -> bool {
    let mut cfg = RhfConfig::default();
    cfg.xc = xc.map(str::to_string);
    ri_j_site_for_functional(300, scf_functional(method, &cfg)).jxc_overlap
}

#[test]
fn a_double_hybrid_site_follows_its_own_reference_functional() {
    // wB97X-L-V is range-separated: an overlap site, whatever the config says.
    assert!(overlap_site("wb97x-l-v", None));
    assert!(overlap_site("wb97x-l-v", Some("B3LYP")));
    // B2PLYP and DSD-PBEP86 are global hybrids: never overlap sites.
    for kind in ["b2plyp", "dsd-pbep86"] {
        assert!(!overlap_site(kind, Some("PBE")), "{kind}");
    }
    // Every other kind follows the config.
    assert!(overlap_site("ksdft", Some("PBE")));
    assert!(!overlap_site("ksdft", Some("B3LYP")));
}
