use super::*;
use crate::basis::bundled;

fn aux(name: &str, z: i32, kind: Kind, threshold: f64) -> Vec<Shell> {
    let set = generate(&bundled(name).unwrap(), &[z], kind, threshold, 7).unwrap();
    set.shells[&z].clone()
}

/// Two unit charges `(p/pi)^(3/2) exp(-p r^2)` on one centre repel with
/// `2 sqrt(pq / (pi (p + q)))`.
#[test]
fn the_s_channel_is_the_repulsion_of_two_gaussian_charges() {
    for (p, q) in [(0.3, 0.3), (0.7, 41.0), (1.3e4, 0.05)] {
        let charge = |a: f64| (a / PI).powf(1.5) * (4.0 * PI).sqrt();
        let got = charge(p) * charge(q) * RadialCoulomb::new(0, 0, 0).value(p, q);
        let want = 2.0 * (p * q / (PI * (p + q))).sqrt();
        assert!((got / want - 1.0).abs() < 1e-14, "{p} {q}: {got} {want}");
    }
}

/// `r^2 r^l exp(-p r^2) = -d/dp r^l exp(-p r^2)` fixes the higher powers of r.
#[test]
fn higher_powers_of_r_are_exponent_derivatives() {
    for (channel, l, m) in [(0, 0, 0), (0, 2, 2), (2, 4, 2), (1, 3, 5)] {
        let (p, q, h) = (0.9, 2.3, 1e-5);
        let low = RadialCoulomb::new(channel, l, m);
        let high = RadialCoulomb::new(channel, l + 2, m).value(p, q);
        let fd = (low.value(p - h, q) - low.value(p + h, q)) / (2.0 * h);
        assert!(
            (fd / high - 1.0).abs() < 1e-7,
            "{channel} {l} {m}: {fd} {high}"
        );
    }
}

/// Function counts of the independent Python prototype
/// (closed-form matrices, dense decomposition).
#[test]
fn function_counts_match_the_prototype() {
    for (name, threshold, count) in [
        ("cc-pvdz", 1e-3, 58),
        ("cc-pvdz", 1e-5, 76),
        ("cc-pvdz", 1e-7, 88),
        ("6-31g*", 1e-4, 70),
        ("6-31g*", 1e-5, 80),
        ("cc-pvtz", 1e-5, 195),
        ("def2-tzvp", 1e-5, 226),
    ] {
        for kind in [Kind::Acd, Kind::Accd] {
            let n = functions_per_atom(&aux(name, 8, kind, threshold));
            assert_eq!(n, count, "{name} {threshold:e} {kind:?}");
        }
    }
}

#[test]
fn a_tighter_threshold_never_removes_functions() {
    let counts: Vec<usize> = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
        .iter()
        .map(|&t| functions_per_atom(&aux("cc-pvdz", 8, Kind::Acd, t)))
        .collect();
    assert!(counts.is_sorted() && counts[0] < counts[4], "{counts:?}");
}

/// acCD keeps the functions of aCD and shortens their contractions.
#[test]
fn accd_has_the_shells_of_acd_in_fewer_primitives() {
    let shape = |s: &[Shell]| s.iter().map(|s| (s.l, s.pure)).collect::<Vec<_>>();
    let primitives = |s: &[Shell]| s.iter().map(|s| s.exponents.len()).sum::<usize>();
    let (full, compact) = (
        aux("cc-pvdz", 8, Kind::Acd, 1e-5),
        aux("cc-pvdz", 8, Kind::Accd, 1e-5),
    );
    assert_eq!(shape(&full), shape(&compact));
    assert!(2 * primitives(&compact) < primitives(&full));
    for (a, b) in full.iter().zip(&compact) {
        assert!(b.exponents.len() <= a.exponents.len());
    }
}

/// A set is the same whatever else is in the molecule, and on every call.
#[test]
fn an_element_does_not_depend_on_the_others() {
    let orbital = bundled("def2-svp").unwrap();
    let make = |zs: &[i32]| generate(&orbital, zs, Kind::Accd, 1e-5, 7).unwrap();
    let (both, swapped) = (make(&[1, 8, 1]), make(&[8, 1]));
    assert_eq!(both, swapped);
    assert_eq!(both.shells[&8], make(&[8]).shells[&8]);
    assert_eq!(both.content_fingerprint(), swapped.content_fingerprint());
}

/// Iodine in def2-SVP has a core potential: its valence shells give the set.
#[test]
fn a_core_potential_element_uses_the_shells_it_has() {
    let orbital = bundled("def2-svp").unwrap();
    assert!(orbital.ecp_for_element(53).is_some());
    let set = generate(&orbital, &[53], Kind::Accd, 1e-5, 7).unwrap();
    assert!(set.ecps.is_empty());
    assert_eq!(functions_per_atom(&set.shells[&53]), 153);
}

#[test]
fn what_the_integral_library_lacks_is_refused_by_name() {
    let orbital = bundled("cc-pvdz").unwrap();
    let e = generate(&orbital, &[1, 8], Kind::Acd, 1e-5, 3)
        .unwrap_err()
        .to_string();
    for part in ["\"acd\" for O", "cc-pvdz", "l = 4", "l = 3"] {
        assert!(e.contains(part), "{part}: {e}");
    }
    for bad in [0.0, -1e-5, 1e-12, 0.1, f64::NAN] {
        let e = generate(&orbital, &[1], Kind::Acd, bad, 7).unwrap_err();
        assert!(e.to_string().contains("aux_threshold"), "{bad}: {e}");
    }
    assert!(generate(&orbital, &[92], Kind::Acd, 1e-5, 7).is_err());
}

#[test]
fn a_registered_set_is_found_by_its_name() {
    let set = generate(&bundled("cc-pvdz").unwrap(), &[1], Kind::Accd, 1e-5, 7).unwrap();
    let name = crate::basis::register_generated(set.clone());
    assert_eq!(name, set.name);
    assert_eq!(kind_of_name(&name), Some(Kind::Accd));
    assert_eq!(kind_of_name("cc-pvdz-ri"), None);
    assert!(
        describe(&name).starts_with(&format!("{name} (functions per atom: H ")),
        "{}",
        describe(&name)
    );
    assert_eq!(describe("cc-pvdz-ri"), "cc-pvdz-ri");
    assert_eq!(bundled(&name).unwrap(), set);
    assert_eq!(crate::basis::generated(&name), Some(set));
    // The name without its fingerprint, or the bare spelling, names no one set.
    assert!(bundled("accd(cc-pvdz,1e-5)").is_err());
    let e = bundled("accd").unwrap_err().to_string();
    assert!(e.contains("generated from the orbital basis"), "{e}");
}

/// `|f - g|^2` of two contractions of one product's angular part, in the
/// Coulomb norm summed over its channels.
fn distance(like: &Product, f: &[(f64, f64)], g: &[(f64, f64)]) -> f64 {
    let diff: Vec<(f64, f64)> = f
        .iter()
        .copied()
        .chain(g.iter().map(|&(e, c)| (e, -c)))
        .collect();
    let channel = |&(c, w): &(i32, f64)| {
        let j = RadialCoulomb::new(c, like.l, like.l);
        let row = |p: f64| -> f64 { diff.iter().map(|&(q, d)| d * j.value(p, q)).sum() };
        w * diff.iter().map(|&(p, d)| d * row(p)).sum::<f64>()
    };
    like.weights.iter().map(channel).sum()
}

/// The refit reaches its target for every kept product, from the loosest to
/// the tightest threshold and up to heavy elements.
#[test]
fn every_refit_reaches_its_target() {
    for (name, zs) in [
        ("6-31g*", &[8, 17][..]),
        ("cc-pvtz", &[8, 17, 35]),
        ("def2-tzvp", &[17, 26, 35, 53, 79]),
    ] {
        let orbital = bundled(name).unwrap();
        for &z in zs {
            let products = Products::of(&orbital.shells[&z]);
            for threshold in [1e-2, 1e-5, 1e-8, 1e-10] {
                let mut kept = select(&products, threshold);
                kept.sort_by_key(|&k| (products.list[k].l, products.list[k].key, k));
                let same = |&a: &usize, &b: &usize| products.list[a].key == products.list[b].key;
                for group in kept.chunk_by(same) {
                    let target = REFIT_FRACTION * threshold;
                    let fits = refit(&products, group, target);
                    for (&k, fit) in group.iter().zip(&fits) {
                        let q = &products.list[k];
                        let full = products.contraction(k);
                        let left = distance(q, &full, fit);
                        // Rounding of the difference of two norms.
                        let rounding = 1e-13 * distance(q, &full, &[]);
                        assert!(
                            left <= target + rounding,
                            "{name} Z={z} {threshold:e} l={}: {left:e} of {:e}",
                            q.l,
                            distance(q, &full, &[])
                        );
                    }
                }
            }
        }
    }
}
