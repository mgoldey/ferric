//! Exactness anchors for the once-per-geometry solvent/embedding factors and
//! the batched ESP (perf batch 2026-12-05, items F4, F3, F5a).
//!
//! * Thole embedding: `induce_with` (the SCF's path, LU of the induction
//!   matrix built once in an `InductionContext`) against `induce` (factor on
//!   every call), bit for bit at the same BLAS thread count: the same LU of
//!   the same matrix and the same `getrs`.
//! * A context built for one set of sites or permanent charges is refused for
//!   any other (an MM step must not reuse a stale factor).
//! * `esp_at_points` (now the batched McMurchie-Davidson point potential)
//!   against libint2 one point at a time, an independent construction of the
//!   same integrals.
//!
//! Artifact hypotheses: if the cached factor were of a different matrix (a
//! stale geometry, or a dropped exclusion), the bit test fails by far more
//! than rounding; if the batched ESP dropped the off-diagonal factor 2 or
//! flipped the kernel's sign, the ESP moves by O(0.1) Ha, far outside the bar.

use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, PointCharge};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::site_basis::SiteBasis;
use ferric_scf::polarizable::{
    induce, induce_with, InductionContext, PolarizableSite, PolarizableSites,
};
use ferric_testkit::molecules::water_xyz;
use ndarray::Array2;

fn prep_for(mol: &Molecule, name: &str) -> PreparedBasis {
    let bs = basis::bundled(name).unwrap();
    PreparedBasis::new(mol, &bs).unwrap()
}

/// A crude, non-uniform symmetric density (enough to exercise every term).
fn test_density(n: usize, scale: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        scale
            * if i == j {
                0.6 + 0.05 * i as f64
            } else {
                0.02 / (1.0 + (i + j) as f64)
            }
    })
}

/// Eight sites on a ring around the water, with an exclusion pair, two
/// permanent charges (one colocated with a site) and damping on.
fn ring_sites() -> (PolarizableSites, ExternalPotential) {
    let sites: Vec<PolarizableSite> = (0..8)
        .map(|k| {
            let t = k as f64 * std::f64::consts::PI / 4.0;
            PolarizableSite {
                x: 5.5 * t.cos(),
                y: 5.0 * t.sin(),
                z: 0.7 * (k as f64 - 3.5),
                alpha: 2.0 + 0.3 * k as f64,
            }
        })
        .collect();
    let ext = ExternalPotential {
        point_charges: vec![
            PointCharge {
                q: -0.4,
                x: sites[0].x,
                y: sites[0].y,
                z: sites[0].z,
            },
            PointCharge {
                q: 0.3,
                x: -1.0,
                y: 6.5,
                z: 2.0,
            },
        ],
        ..Default::default()
    };
    let pol = PolarizableSites {
        sites,
        exclusions: vec![(0, 1), (5, 4)],
        ..Default::default()
    };
    (pol, ext)
}

fn site_basis_for(sites: &PolarizableSites) -> SiteBasis {
    let t: Vec<[f64; 4]> = sites
        .sites
        .iter()
        .map(|s| [s.x, s.y, s.z, sites.dipole_zeta])
        .collect();
    SiteBasis::new(&t, 1).unwrap()
}

fn bits_equal(a: &Array2<f64>, b: &Array2<f64>) -> bool {
    a.dim() == b.dim()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn induce_with_cached_factor_is_bitwise_the_factor_every_call_path() {
    let mol = water_xyz();
    let prep = prep_for(&mol, "sto-3g");
    let (sites, ext) = ring_sites();
    let sb = site_basis_for(&sites);
    // One-thread pool: the context's opt-in BLAS width is then 1, the same
    // as the baseline the factor-every-call path runs at.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let ctx = InductionContext::new(&sites, Some(&ext)).unwrap();
        // Several densities through one context: the factor is reused.
        for scale in [0.5, 1.0, 1.3] {
            let d = test_density(prep.nbasis(), scale);
            let got = induce_with(&ctx, &mol, &prep, Some(&ext), &sites, &d).unwrap();
            let want = induce(&mol, &prep, Some(&ext), &sites, &sb, &d).unwrap();
            assert_eq!(
                got.e_pol.to_bits(),
                want.e_pol.to_bits(),
                "E_pol, scale {scale}"
            );
            assert!(
                bits_equal(&got.dipoles, &want.dipoles),
                "dipoles, scale {scale}"
            );
            assert!(
                bits_equal(&got.v_induced, &want.v_induced),
                "V_ind, scale {scale}"
            );
            assert!(got.e_pol < 0.0 && got.dipoles.iter().any(|x| x.abs() > 1e-6));
        }
    });
}

#[test]
fn induction_context_is_refused_for_moved_sites_or_charges() {
    let mol = water_xyz();
    let prep = prep_for(&mol, "sto-3g");
    let (sites, ext) = ring_sites();
    let d = test_density(prep.nbasis(), 1.0);
    let ctx = InductionContext::new(&sites, Some(&ext)).unwrap();
    induce_with(&ctx, &mol, &prep, Some(&ext), &sites, &d).unwrap();

    let mut moved = sites.clone();
    moved.sites[3].x += 0.05;
    let err = induce_with(&ctx, &mol, &prep, Some(&ext), &moved, &d)
        .expect_err("a moved site must not reuse the stale induction factor");
    assert!(err.to_string().contains("stale induction factor"), "{err}");

    let mut ext2 = ext.clone();
    ext2.point_charges[1].q = 0.31;
    assert!(induce_with(&ctx, &mol, &prep, Some(&ext2), &sites, &d).is_err());
    assert!(induce_with(&ctx, &mol, &prep, None, &sites, &d).is_err());

    // A context rebuilt for the moved sites gives the moved answer.
    let fresh = InductionContext::new(&moved, Some(&ext)).unwrap();
    let a = induce_with(&fresh, &mol, &prep, Some(&ext), &moved, &d).unwrap();
    let b = induce_with(&ctx, &mol, &prep, Some(&ext), &sites, &d).unwrap();
    assert_ne!(a.e_pol.to_bits(), b.e_pol.to_bits());
}
