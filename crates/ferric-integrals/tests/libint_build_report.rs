//! `libint_max_am` / `libint_g12_max_am` report exactly what the
//! `libint2_params.h` the shim was compiled against says, for whichever
//! libint2 this build uses (no hard-coded version numbers).

use ferric_integrals::{
    libint_g12_max_am, libint_linkage, libint_max_am, libint_max_deriv_order,
    libint_spherical_aux_only,
};

#[allow(dead_code)]
mod cxx {
    include!("../build_support/cxx_target.rs");
}

/// `# define NAME <int>` from the compiled-against params header, if present.
fn header_macro(header: &str, name: &str) -> Option<i32> {
    header.lines().find_map(|line| {
        let mut words = line.trim_start_matches('#').split_whitespace();
        match (words.next(), words.next(), words.next()) {
            (Some("define"), Some(n), Some(v)) if n == name => v.parse().ok(),
            _ => None,
        }
    })
}

fn params_header() -> String {
    let path = concat!(
        env!("FERRIC_LIBINT_ROOT"),
        "/include/libint2/libint2_params.h"
    );
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

#[test]
fn max_am_matches_the_compiled_against_header() {
    let header = params_header();
    let report = libint_max_am();
    let classes = [
        ("eri", "eri"),
        ("eri3", "3eri"),
        ("eri2", "2eri"),
        ("onebody", "overlap"),
    ];
    assert_eq!(report.len(), classes.len());
    for (key, stem) in classes {
        let expected: Vec<i32> = ["", "1", "2"]
            .iter()
            .map_while(|d| header_macro(&header, &format!("LIBINT2_MAX_AM_{stem}{d}")))
            .collect();
        assert!(
            !expected.is_empty(),
            "header defines no LIBINT2_MAX_AM_{stem}"
        );
        assert_eq!(report[key], expected, "{key}");
    }
}

/// The macros under which `engine.impl.h` asserts on a Cartesian auxiliary
/// shell, as `config.h` defines them (2.7.2: `ERI3_PURE_SH`; 2.13:
/// `LIBINT_ERI3_PURE_SH`).
#[test]
fn spherical_aux_only_matches_the_compiled_against_header() {
    let path = concat!(env!("FERRIC_LIBINT_ROOT"), "/include/libint2/config.h");
    let header = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let report = libint_spherical_aux_only();
    assert_eq!(report.len(), 2);
    for (key, stem) in [("eri3", "ERI3_PURE_SH"), ("eri2", "ERI2_PURE_SH")] {
        let expected = [stem.to_string(), format!("LIBINT_{stem}")]
            .iter()
            .any(|name| header_macro(&header, name).is_some());
        assert_eq!(report[key], expected, "{key}");
    }
}

#[test]
fn deriv_entries_never_exceed_max_deriv_order() {
    let order = libint_max_deriv_order();
    for (key, ams) in libint_max_am() {
        assert!(!ams.is_empty(), "{key}");
        assert!(
            ams.len() as i32 <= order + 1,
            "{key}: {ams:?} vs deriv order {order}"
        );
        assert!(ams.iter().all(|&l| l >= 0), "{key}: {ams:?}");
    }
}

#[test]
fn g12_and_linkage_match_the_build() {
    let header = params_header();
    let expected = header_macro(&header, "LIBINT2_SUPPORT_G12")
        .and_then(|_| header_macro(&header, "LIBINT2_MAX_AM_R12kG12"));
    assert_eq!(libint_g12_max_am(), expected);
    // From the files under the root, by the per-target rule build.rs uses
    // (build_support/cxx_target.rs, unit-tested in cxx_target_flags.rs):
    // libint2.a, or int2.lib without a bin/int2.dll under MSVC.
    let root = env!("FERRIC_LIBINT_ROOT");
    let target = cxx::CxxTarget {
        os: std::env::consts::OS,
        env: if cfg!(target_env = "msvc") {
            "msvc"
        } else if cfg!(target_env = "gnu") {
            "gnu"
        } else {
            ""
        },
    };
    let exists = |rel: String| std::path::Path::new(&format!("{root}/{rel}")).exists();
    let is_static = target.libint_is_static(
        exists(format!("lib/{}", target.libint_static_archive())),
        exists("bin/int2.dll".to_string()),
    );
    assert_eq!(
        libint_linkage(),
        if is_static { "static" } else { "shared" }
    );
}
