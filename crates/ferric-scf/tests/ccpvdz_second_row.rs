//! cc-pVDZ second-row elements (Z = 11..18), from the Basis Set Exchange.
//!
//! # Why these were added
//!
//! ferric's bundled cc-pVDZ covered only Z = 1..10 — anomalous, since STO-3G,
//! 6-31G and def2-SVP all reach Z = 18 and aug-cc-pVDZ reaches Z = 36. The gap
//! surfaced when a DLPNO validation sweep could run H2S in STO-3G but not
//! cc-pVDZ.
//!
//! Fetched from `basissetexchange.org/api/basis/cc-pvdz/format/json` rather than
//! derived or hand-entered. (An aug-cc-pVDZ-minus-diffuse derivation was tried
//! first and turned out to be byte-identical to BSE's data — but "verified
//! against the authoritative source" is a better provenance than "happened to
//! agree with my reconstruction".)
//!
//! # PySCF references
//!
//! The references are PySCF 2.13.1 RHF energies computed with ferric's bundled
//! basis (`crates/ferric-core/src/basis/bundled/cc-pvdz.json`) passed to PySCF
//! as explicit exponents and coefficients.
//!
//! PySCF's own cc-pVDZ is a different basis for two of the six elements below: its
//! d exponent is 0.0973 for Na (the Basis Set Exchange has 0.0928) and 0.187
//! for Mg (0.1932). With PySCF's own basis NaH comes out 6.7e-6 Ha lower and
//! MgH2 6.1e-5 Ha higher, so a reference made with it does not apply here.
//!
//! The contracted s and p shells also look different: the Basis Set Exchange
//! includes the most diffuse primitive in the contractions and repeats it as a
//! shell of its own, while PySCF leaves it out of the contractions. The two
//! forms differ by a multiple of that separate shell and span the same space,
//! so individual integrals differ and SCF energies do not: Si, S, Cl and Ar
//! give the same energy with either basis.

use ferric_core::{basis, mol::Molecule, parallel::ParallelContext};
use ferric_integrals::{basis_bridge::PreparedBasis, operator::Operator};
use ferric_scf::{
    rhf::{solve_rhf, RhfConfig},
    screening::SchwarzBounds,
};

struct Case {
    label: &'static str,
    xyz: &'static str,
    nbasis: usize,
    /// PySCF 2.13.1 RHF energy at this geometry with ferric's bundled cc-pVDZ.
    pyscf: f64,
}

/// One molecule per element that has a bundled cc-pVDZ and a cheap closed-shell
/// hydride (or is a closed-shell atom).
const CASES: &[Case] = &[
    Case {
        label: "NaH (Z=11)",
        xyz: "2\n\nNa 0.0 0.0 0.0\nH 0.0 0.0 1.887\n",
        nbasis: 23,
        pyscf: -162.3839401579,
    },
    Case {
        label: "MgH2 (Z=12)",
        xyz: "3\n\nMg 0.0 0.0 0.0\nH 0.0 0.0 1.73\nH 0.0 0.0 -1.73\n",
        nbasis: 28,
        pyscf: -200.7293616206,
    },
    Case {
        label: "SiH4 (Z=14)",
        xyz: "5\n\nSi 0.0 0.0 0.0\nH 0.0 0.0 1.480\nH 1.395 0.0 -0.493\n\
              H -0.698 1.209 -0.493\nH -0.698 -1.209 -0.493\n",
        nbasis: 38,
        pyscf: -291.2428547526,
    },
    Case {
        label: "H2S (Z=16)",
        xyz: "3\n\nS 0.0 0.0 0.0\nH 0.0 0.0 1.336\nH 1.296 0.0 -0.323\n",
        nbasis: 28,
        pyscf: -398.6916925393,
    },
    Case {
        label: "HCl (Z=17)",
        xyz: "2\n\nCl 0.0 0.0 0.0\nH 0.0 0.0 1.275\n",
        nbasis: 23,
        pyscf: -460.0894465109,
    },
    Case {
        label: "Ar (Z=18)",
        xyz: "1\n\nAr 0.0 0.0 0.0\n",
        nbasis: 18,
        pyscf: -526.7998653097,
    },
];

fn run(case: &Case) -> f64 {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("cc-pvdz").expect("cc-pvdz must load");
    let mol = Molecule::parse_xyz(case.xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &bs).unwrap_or_else(|e| panic!("{}: {e:?}", case.label));
    assert_eq!(
        obs.nbasis(),
        case.nbasis,
        "{}: nbasis {} != PySCF's {} — the contraction STRUCTURE differs, not \
         just the numbers",
        case.label,
        obs.nbasis(),
        case.nbasis
    );
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_density_conv(1e-10)
        .with_max_iter(200);
    let rhf = solve_rhf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &cfg).unwrap();
    assert!(rhf.converged, "{}: SCF must converge", case.label);
    rhf.energy
}

/// Every second-row case reproduces PySCF's RHF energy in the same basis to
/// 1e-8 Ha.
#[ignore = "tier medium (10-60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn second_row_matches_pyscf_in_the_same_basis() {
    for case in CASES {
        let e = run(case);
        let d = (e - case.pyscf).abs();
        eprintln!(
            "{:12} ferric {e:.10}  PySCF {:.10}  |dE| = {d:.2e}",
            case.label, case.pyscf
        );
        assert!(
            d < 1e-8,
            "{}: ferric {e:.10} vs PySCF {:.10}, |dE| = {d:.3e}",
            case.label,
            case.pyscf
        );
    }
}

/// First-row elements must be untouched by the addition.
///
/// Guards against the install having rewritten Z = 1..10 while adding Z = 11..18.
#[test]
fn first_row_ccpvdz_is_unchanged() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let mol = Molecule::load_xyz(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/water.xyz"
    ))
    .unwrap();
    let obs = PreparedBasis::new(&mol, &bs).unwrap();
    assert_eq!(
        obs.nbasis(),
        24,
        "water/cc-pVDZ must still be 24 basis functions"
    );

    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_density_conv(1e-10)
        .with_max_iter(200);
    let rhf = solve_rhf(&ctx, &mol, &obs, Operator::coulomb(), &bounds, &cfg).unwrap();

    let expected = -76.0267679973766_f64;
    eprintln!(
        "water/cc-pVDZ ferric {:.10}  ref {expected:.10}",
        rhf.energy
    );
    assert!(
        (rhf.energy - expected).abs() < 1e-6,
        "water/cc-pVDZ moved to {:.10} (ref {expected:.10}) — adding Z = 11..18 \
         perturbed the existing first-row data",
        rhf.energy
    );
}
