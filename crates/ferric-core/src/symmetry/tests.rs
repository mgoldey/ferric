use super::*;
use crate::basis::bundled;
use crate::mol::{Atom, Molecule};

fn atom(z: i32, p: [f64; 3]) -> Atom {
    Atom {
        symbol: crate::elements::z_to_symbol(z).unwrap().to_string(),
        z,
        x: p[0],
        y: p[1],
        zpos: p[2],
        ghost: false,
        n_core_ecp: 0,
    }
}

fn mol_of(atoms: Vec<Atom>) -> Molecule {
    Molecule {
        atoms,
        charge: 0,
        multiplicity: 1,
    }
}

fn xyz(text: &str, mult: usize) -> Molecule {
    Molecule::parse_xyz(text, 0, mult).unwrap()
}

/// Rigid motion applied to every test geometry so that detection has to
/// find the symmetry frame rather than read it off the axes.
fn rigid(p: [f64; 3]) -> [f64; 3] {
    let (ax, ang) = ([0.3f64, -0.5, 0.8], 0.9f64);
    let n = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    let k = [ax[0] / n, ax[1] / n, ax[2] / n];
    let (c, s) = (ang.cos(), ang.sin());
    let kxp = [
        k[1] * p[2] - k[2] * p[1],
        k[2] * p[0] - k[0] * p[2],
        k[0] * p[1] - k[1] * p[0],
    ];
    let kdp = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
    let mut o = [0.0; 3];
    for i in 0..3 {
        o[i] = p[i] * c + kxp[i] * s + k[i] * kdp * (1.0 - c) + [0.7, -1.3, 2.1][i];
    }
    o
}

/// Four generic points of distinct species, each expanded by every operation
/// in `ops`: a molecule whose point group is exactly that group.
fn generic_molecule(ops: &[usize]) -> Molecule {
    let seeds = [
        (1, [0.71, 0.43, 0.97]),
        (6, [1.13, -0.82, 0.37]),
        (7, [-0.58, 1.27, 0.66]),
        (8, [0.31, 0.52, -1.41]),
    ];
    let mut atoms = Vec::new();
    for (z, p) in seeds {
        let mut images: Vec<[f64; 3]> = Vec::new();
        for &g in ops {
            let s = OP_SIGNS[g];
            let q = [p[0] * s[0] as f64, p[1] * s[1] as f64, p[2] * s[2] as f64];
            if images
                .iter()
                .all(|r| (0..3).any(|a| (r[a] - q[a]).abs() > 1e-9))
            {
                images.push(q);
            }
        }
        atoms.extend(images.into_iter().map(|q| atom(z, rigid(q))));
    }
    mol_of(atoms)
}

const GROUP_OPS: [(AbelianGroup, &[usize]); 8] = [
    (AbelianGroup::C1, &[0]),
    (AbelianGroup::Ci, &[0, 4]),
    (AbelianGroup::Cs, &[0, 5]),
    (AbelianGroup::C2, &[0, 1]),
    (AbelianGroup::C2v, &[0, 1, 6, 7]),
    (AbelianGroup::C2h, &[0, 1, 4, 5]),
    (AbelianGroup::D2, &[0, 1, 2, 3]),
    (AbelianGroup::D2h, &[0, 1, 2, 3, 4, 5, 6, 7]),
];

#[test]
fn every_abelian_group_is_detected_in_its_canonical_frame() {
    for (group, ops) in GROUP_OPS {
        let det = detect(&generic_molecule(ops), DEFAULT_SYMMETRY_TOL).unwrap();
        assert_eq!(det.group, group, "{}", group.name());
        assert_eq!(det.ops, ops, "{}: canonical frame", group.name());
        assert!(det.max_symmetrization_shift < 1e-10, "{}", group.name());
    }
}

#[test]
fn detected_atom_permutations_are_consistent_with_the_frame_and_the_group_law() {
    for (group, ops) in GROUP_OPS {
        let det = detect(&generic_molecule(ops), DEFAULT_SYMMETRY_TOL).unwrap();
        let n = det.molecule.atoms.len();
        let pos = |i: usize| {
            let a = &det.molecule.atoms[i];
            [a.x, a.y, a.zpos]
        };
        for (k, &g) in det.ops.iter().enumerate() {
            let mut seen = vec![false; n];
            for i in 0..n {
                let j = det.atom_perms[k][i];
                seen[j] = true;
                assert_eq!(det.molecule.atoms[i].z, det.molecule.atoms[j].z);
                for ax in 0..3 {
                    let image = pos(i)[ax] * OP_SIGNS[g][ax] as f64;
                    assert!(
                        (image - pos(j)[ax]).abs() < 1e-12,
                        "{} {}",
                        group.name(),
                        OP_NAMES[g]
                    );
                }
            }
            assert!(seen.iter().all(|&s| s), "permutation is a bijection");
        }
        for (a, &g) in det.ops.iter().enumerate() {
            for (b, &h) in det.ops.iter().enumerate() {
                let gh = compose(g, h);
                let c = det
                    .ops
                    .iter()
                    .position(|&o| o == gh)
                    .expect("group closes under composition");
                for i in 0..n {
                    assert_eq!(
                        det.atom_perms[c][i],
                        det.atom_perms[a][det.atom_perms[b][i]]
                    );
                }
            }
        }
    }
}

#[test]
fn irrep_count_equals_group_order_and_characters_are_orthogonal() {
    for (_, ops) in GROUP_OPS {
        let ir = irreps(ops).unwrap();
        assert_eq!(ir.len(), ops.len());
        assert!(
            ir[0].characters.iter().all(|&c| c == 1),
            "totally symmetric first"
        );
        for (a, x) in ir.iter().enumerate() {
            for (b, y) in ir.iter().enumerate() {
                let ip: i32 = x
                    .characters
                    .iter()
                    .zip(&y.characters)
                    .map(|(p, q)| (*p * *q) as i32)
                    .sum();
                assert_eq!(ip, if a == b { ops.len() as i32 } else { 0 });
            }
        }
        let labels: Vec<_> = ir.iter().map(|r| r.label).collect();
        let mut uniq = labels.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), labels.len(), "labels are distinct: {labels:?}");
    }
    let c2v: Vec<_> = irreps(&[0, 1, 6, 7])
        .unwrap()
        .iter()
        .map(|r| r.label)
        .collect();
    assert_eq!(c2v, ["A1", "A2", "B1", "B2"]);
}

const WATER: &str = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
const NH3: &str = "4\n\nN 0 0 0.1\nH 0.94 0 -0.3\nH -0.47 0.8140 -0.3\nH -0.47 -0.8140 -0.3\n";
const ETHYLENE: &str = "6\n\nC 0 0 0.667\nC 0 0 -0.667\nH 0 0.92 1.24\nH 0 -0.92 1.24\nH 0 0.92 -1.24\nH 0 -0.92 -1.24\n";
const METHANE: &str = "5\n\nC 0 0 0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n";
const H2: &str = "2\n\nH 0 0 0\nH 0 0 0.74\n";
const ASYM: &str = "4\n\nC 0 0 0\nO 1.2 0.1 0\nH -0.5 0.9 0.3\nF 0.2 -1.1 0.8\n";

fn benzene() -> Molecule {
    let mut s = String::from("12\n\n");
    for i in 0..6 {
        let t = i as f64 * std::f64::consts::FRAC_PI_3;
        s += &format!("C {} {} 0\n", 1.397 * t.cos(), 1.397 * t.sin());
    }
    for i in 0..6 {
        let t = i as f64 * std::f64::consts::FRAC_PI_3;
        s += &format!("H {} {} 0\n", 2.48 * t.cos(), 2.48 * t.sin());
    }
    xyz(&s, 1)
}

fn group_of(mol: &Molecule) -> AbelianGroup {
    detect(mol, DEFAULT_SYMMETRY_TOL).unwrap().group
}

#[test]
fn named_molecules_resolve_to_their_largest_abelian_subgroup() {
    assert_eq!(group_of(&xyz(WATER, 1)), AbelianGroup::C2v);
    assert_eq!(group_of(&xyz(NH3, 1)), AbelianGroup::Cs, "C3v -> Cs");
    assert_eq!(group_of(&xyz(ETHYLENE, 1)), AbelianGroup::D2h);
    assert_eq!(group_of(&benzene()), AbelianGroup::D2h, "D6h -> D2h");
    assert_eq!(group_of(&xyz(METHANE, 1)), AbelianGroup::D2, "Td -> D2");
    assert_eq!(group_of(&xyz(H2, 1)), AbelianGroup::D2h, "D-inf-h -> D2h");
    assert_eq!(group_of(&xyz(ASYM, 1)), AbelianGroup::C1);
    assert_eq!(group_of(&xyz("1\n\nNe 0 0 0\n", 1)), AbelianGroup::D2h);
}

fn sigma_at(mol: &Molecule, tol: f64) -> u32 {
    rotational_symmetry_number(mol, &vec![1.0; mol.atoms.len()], tol).unwrap()
}

/// Every proper rotation is counted, non-Abelian groups included, in any
/// orientation. The numbers are the orders of the rotation subgroups (C2, C3,
/// D2, D6, T, O, D3, I).
#[test]
fn rotational_symmetry_numbers_of_named_molecules() {
    let sf6 =
        "7\n\nS 0 0 0\nF 1.56 0 0\nF -1.56 0 0\nF 0 1.56 0\nF 0 -1.56 0\nF 0 0 1.56\nF 0 0 -1.56\n";
    // Staggered ethane, D3d.
    let mut ethane = String::from("8\n\nC 0 0 0.765\nC 0 0 -0.765\n");
    for k in 0..6 {
        let t = k as f64 * std::f64::consts::FRAC_PI_3;
        let z = if k % 2 == 0 { 1.16 } else { -1.16 };
        ethane += &format!("H {} {} {z}\n", 1.02 * t.cos(), 1.02 * t.sin());
    }
    // C60's vertices: a truncated icosahedron, so sigma is 60 without mirrors.
    let phi = (1.0 + 5f64.sqrt()) / 2.0;
    let mut c60 = String::from("60\n\n");
    for [p, q, r] in [
        [0.0, 1.0, 3.0 * phi],
        [1.0, 2.0 + phi, 2.0 * phi],
        [phi, 2.0, 2.0 * phi + 1.0],
    ] {
        for (sp, sq, sr) in (0..8).map(|k| (k & 1, (k >> 1) & 1, (k >> 2) & 1)) {
            if p == 0.0 && sp == 1 {
                continue;
            }
            let s = |bit: i32, v: f64| if bit == 1 { -0.7 * v } else { 0.7 * v };
            let v = [s(sp, p), s(sq, q), s(sr, r)];
            for k in 0..3 {
                c60 += &format!("C {} {} {}\n", v[k], v[(k + 1) % 3], v[(k + 2) % 3]);
            }
        }
    }
    let cases = [
        ("Ne", xyz("1\n\nNe 0 0 0\n", 1), 1),
        ("HF", xyz("2\n\nH 0 0 0\nF 0 0 0.92\n", 1), 1),
        ("H2", xyz(H2, 1), 2),
        ("water", xyz(WATER, 1), 2),
        ("NH3", xyz(NH3, 1), 3),
        ("ethylene", xyz(ETHYLENE, 1), 4),
        ("ethane", xyz(&ethane, 1), 6),
        ("CH4", xyz(METHANE, 1), 12),
        ("benzene", benzene(), 12),
        ("SF6", xyz(sf6, 1), 24),
        ("C60", xyz(&c60, 1), 60),
        ("asymmetric", xyz(ASYM, 1), 1),
    ];
    for (name, mol, sigma) in cases {
        for (ax, ang) in ROTATIONS {
            let turned = rotated(&mol, ax, ang);
            assert_eq!(sigma_at(&turned, SYMMETRY_NUMBER_TOL), sigma, "{name}");
        }
    }
}

/// The rotation count agrees with the C2 axes of the Abelian detection for
/// every group that detection can name.
#[test]
fn rotational_symmetry_number_agrees_with_the_abelian_groups() {
    for ops in [
        &[0usize][..],
        &[0, 4],
        &[0, 5],
        &[0, 1],
        &[0, 1, 6, 7],
        &[0, 1, 4, 5],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3, 4, 5, 6, 7],
    ] {
        let proper = ops.iter().filter(|&&k| k < 4).count() as u32;
        let mol = generic_molecule(ops);
        assert_eq!(sigma_at(&mol, SYMMETRY_NUMBER_TOL), proper, "{ops:?}");
    }
}

#[test]
fn isotopes_ghosts_and_distortions_change_the_symmetry_number() {
    let water = xyz(WATER, 1);
    let hdo = rotational_symmetry_number(&water, &[16.0, 1.0, 2.0], SYMMETRY_NUMBER_TOL).unwrap();
    assert_eq!(hdo, 1, "HDO");
    let ghost = format!("4\n\n{}@He 1.0 2.0 3.0\n", &WATER[3..]);
    assert_eq!(sigma_at(&xyz(&ghost, 1), SYMMETRY_NUMBER_TOL), 2);
    let mut nh3 = xyz(NH3, 1);
    nh3.atoms[1].x += 3e-3;
    assert_eq!(sigma_at(&nh3, SYMMETRY_NUMBER_TOL), 3, "optimizer noise");
    nh3.atoms[1].x += 0.1;
    assert_eq!(sigma_at(&nh3, SYMMETRY_NUMBER_TOL), 1, "a real distortion");
    // At every size of distortion the answer is the order of a subgroup.
    let mut ch4 = xyz(METHANE, 1);
    for _ in 0..60 {
        ch4.atoms[1].x += 5e-4;
        ch4.atoms[2].y += 3e-4;
        let s = sigma_at(&ch4, SYMMETRY_NUMBER_TOL);
        assert!([1, 2, 3, 4, 12].contains(&s), "{s}");
    }
    assert!(rotational_symmetry_number(&water, &[1.0], 1e-2).is_err());
    assert!(rotational_symmetry_number(&water, &[1.0; 3], 0.0).is_err());
}

#[test]
fn a_stretched_linear_molecule_keeps_d2h() {
    let far = format!("2\n\nH 0 0 0\nH 0 0 {}\n", 10000.0);
    assert_eq!(group_of(&xyz(&far, 1)), AbelianGroup::D2h);
}

#[test]
fn a_ghost_atom_is_a_different_species() {
    let ghost = "3\n\nO 0.0 0.0 0.1173\n@H 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
    assert_eq!(
        group_of(&Molecule::parse_xyz(ghost, 0, 2).unwrap()),
        AbelianGroup::Cs
    );
}

#[test]
fn a_distortion_above_tolerance_lowers_the_group_and_one_below_is_removed() {
    let water = xyz(WATER, 1);
    let bump = |d: f64| {
        let mut m = water.clone();
        m.atoms[1].y += d;
        m
    };
    let det = detect(&bump(1e-3), DEFAULT_SYMMETRY_TOL).unwrap();
    assert_eq!(
        det.group,
        AbelianGroup::Cs,
        "1e-3 Bohr distortion must break C2v"
    );
    assert_eq!(group_of(&bump(1e-2)), AbelianGroup::Cs);
    assert_eq!(
        detect(&bump(1e-3), 1e-2).unwrap().group,
        AbelianGroup::C2v,
        "tolerance is what decides"
    );
    let tiny = detect(&bump(2e-6), DEFAULT_SYMMETRY_TOL).unwrap();
    assert_eq!(tiny.group, AbelianGroup::C2v);
    assert!(tiny.max_symmetrization_shift > 1e-7 && tiny.max_symmetrization_shift < 4e-6);
}

#[test]
fn detection_rejects_a_bad_tolerance_and_an_empty_molecule() {
    assert!(detect(&xyz(WATER, 1), 0.0).is_err());
    assert!(detect(&xyz(WATER, 1), f64::NAN).is_err());
    assert!(detect(&mol_of(vec![]), 1e-4).is_err());
}

#[test]
fn input_frame_and_order_do_not_change_the_group() {
    let water = xyz(WATER, 1);
    let mut moved = water.clone();
    for a in moved.atoms.iter_mut() {
        let p = rigid([a.x, a.y, a.zpos]);
        (a.x, a.y, a.zpos) = (p[0], p[1], p[2]);
    }
    moved.atoms.reverse();
    let det = detect(&moved, DEFAULT_SYMMETRY_TOL).unwrap();
    assert_eq!(det.group, AbelianGroup::C2v);
    assert_eq!(det.ops, [0, 1, 6, 7]);
    // the symmetry frame puts the unique (O) atom on the z axis
    let o = det.molecule.atoms.iter().find(|a| a.z == 8).unwrap();
    assert!(o.x.abs() < 1e-12 && o.y.abs() < 1e-12);
}

#[test]
fn parity_table_matches_the_hand_derived_signs() {
    // pure p is (y, z, x)
    assert_eq!(ao_function_parity(1, 0, true), [0, 1, 0]);
    assert_eq!(ao_function_parity(1, 1, true), [0, 0, 1]);
    assert_eq!(ao_function_parity(1, 2, true), [1, 0, 0]);
    // pure d is (xy, yz, z2, xz, x2-y2)
    let d: Vec<_> = (0..5).map(|k| ao_function_parity(2, k, true)).collect();
    assert_eq!(d, [[1, 1, 0], [0, 1, 1], [0, 0, 0], [1, 0, 1], [0, 0, 0]]);
    // Cartesian d is (xx, xy, xz, yy, yz, zz)
    let c: Vec<_> = (0..6).map(|k| ao_function_parity(2, k, false)).collect();
    assert_eq!(
        c,
        [
            [0, 0, 0],
            [1, 1, 0],
            [1, 0, 1],
            [0, 0, 0],
            [0, 1, 1],
            [0, 0, 0]
        ]
    );
    // pure f: m=-3 (3x2y-y3) and m=3 (x3-3xy2)
    assert_eq!(ao_function_parity(3, 0, true), [0, 1, 0]);
    assert_eq!(ao_function_parity(3, 6, true), [1, 0, 0]);
}

#[test]
fn every_function_has_the_parity_of_its_degree() {
    for l in 0..=6 {
        for pure in [true, false] {
            for k in 0..crate::basis::num_functions(l, pure) {
                let p = ao_function_parity(l, k, pure);
                assert_eq!(
                    ((p[0] + p[1] + p[2]) as i32) % 2,
                    l % 2,
                    "l={l} k={k} pure={pure}"
                );
            }
        }
    }
}

fn all_cartesian(bs: &crate::basis::BasisSet) -> crate::basis::BasisSet {
    let mut out = bs.clone();
    for shells in out.shells.values_mut() {
        shells.iter_mut().for_each(|s| s.pure = false);
    }
    out
}

fn representation_cases() -> Vec<(&'static str, Molecule, crate::basis::BasisSet)> {
    let mut v = Vec::new();
    for (name, m) in [
        ("water", xyz(WATER, 1)),
        ("nh3", xyz(NH3, 1)),
        ("ethylene", xyz(ETHYLENE, 1)),
        ("benzene", benzene()),
        ("methane", xyz(METHANE, 1)),
        ("h2", xyz(H2, 1)),
        ("asym", xyz(ASYM, 1)),
    ] {
        for b in ["sto-3g", "cc-pvdz", "def2-svp", "aug-cc-pvtz"] {
            v.push((name, m.clone(), bundled(b).unwrap()));
        }
        v.push((name, m.clone(), all_cartesian(&bundled("cc-pvdz").unwrap())));
    }
    v.push(("water", xyz(WATER, 1), bundled("def2-qzvp").unwrap()));
    v
}

#[test]
fn ao_representation_is_an_orthogonal_representation_of_the_group() {
    for (name, mol, bs) in representation_cases() {
        let det = detect(&mol, DEFAULT_SYMMETRY_TOL).unwrap();
        let rep = AoRepresentation::new(&det, &det.molecule, &bs).unwrap();
        let n = rep.nao();
        let eye = ndarray::Array2::<f64>::eye(n);
        for (a, &g) in det.ops.iter().enumerate() {
            let ra = rep.dense(a);
            assert_eq!(ra.t().dot(&ra), eye, "{name}: R orthogonal");
            for (b, &h) in det.ops.iter().enumerate() {
                let c = det.ops.iter().position(|&o| o == compose(g, h)).unwrap();
                assert_eq!(
                    ra.dot(&rep.dense(b)),
                    rep.dense(c),
                    "{name}: R(g)R(h)=R(gh)"
                );
            }
        }
    }
}

#[test]
fn irrep_dimensions_sum_to_nao_and_projectors_resolve_the_identity() {
    for (name, mol, bs) in representation_cases() {
        let det = detect(&mol, DEFAULT_SYMMETRY_TOL).unwrap();
        let rep = AoRepresentation::new(&det, &det.molecule, &bs).unwrap();
        let dims = rep.irrep_dimensions().unwrap();
        assert_eq!(dims.iter().map(|d| d.1).sum::<usize>(), rep.nao(), "{name}");
        let mut total = ndarray::Array2::<f64>::zeros((rep.nao(), rep.nao()));
        for (ir, d) in &dims {
            let p = rep.projector(ir).unwrap();
            assert!(
                (p.dot(&p) - &p).iter().all(|x| x.abs() < 1e-12),
                "{name} {}: idempotent",
                ir.label
            );
            assert!(
                (p.diag().sum() - *d as f64).abs() < 1e-12,
                "{name}: trace is the dimension"
            );
            let u = rep.so_basis(ir).unwrap();
            assert!((u.t().dot(&u) - ndarray::Array2::<f64>::eye(*d))
                .iter()
                .all(|x| x.abs() < 1e-12));
            assert!(
                (u.dot(&u.t()) - &p).iter().all(|x| x.abs() < 1e-12),
                "{name}: P = U U^T"
            );
            total += &p;
        }
        assert!(
            (total - ndarray::Array2::<f64>::eye(rep.nao()))
                .iter()
                .all(|x| x.abs() < 1e-12),
            "{name}"
        );
    }
}

#[test]
fn water_cc_pvdz_irrep_dimensions_are_11_2_4_7() {
    let det = detect(&xyz(WATER, 1), DEFAULT_SYMMETRY_TOL).unwrap();
    let rep = AoRepresentation::new(&det, &det.molecule, &bundled("cc-pvdz").unwrap()).unwrap();
    let mut d: Vec<usize> = rep
        .irrep_dimensions()
        .unwrap()
        .iter()
        .map(|x| x.1)
        .collect();
    d.sort_unstable();
    assert_eq!(d, [2, 4, 7, 11]);
}

/// `n_h` hydrogens on a C3 axis at distinct heights plus one generic C3v
/// orbit of six carbons (expected group Cs: only the mirror survives the
/// generic placement). Optionally moved by the test's rigid motion.
fn axis_plus_generic_orbit(n_h: usize, moved: bool) -> Molecule {
    let place = |p: [f64; 3]| if moved { rigid(p) } else { p };
    let mut atoms: Vec<Atom> = (0..n_h)
        .map(|i| atom(1, place([0.0, 0.0, 1.0 + 0.37 * i as f64])))
        .collect();
    let (rho, delta, h) = (1.3f64, 0.2f64, 0.5f64);
    for k in 0..3 {
        let a = 2.0 * std::f64::consts::PI * k as f64 / 3.0;
        for s in [delta, -delta] {
            atoms.push(atom(
                6,
                place([rho * (a + s).cos(), rho * (a + s).sin(), h]),
            ));
        }
    }
    mol_of(atoms)
}

#[test]
fn large_molecules_find_mirrors_that_only_a_non_axial_class_reveals() {
    // 66 atoms = 60 collinear H (each its own class) + a 6-atom C orbit:
    // the case where proposing axes from the rarest classes alone fails.
    // 56 atoms is the exhaustive control; unrotated is the lucky-inertia control.
    for (n_h, moved) in [(60, true), (60, false), (50, true), (50, false)] {
        let det = detect(&axis_plus_generic_orbit(n_h, moved), DEFAULT_SYMMETRY_TOL).unwrap();
        assert_eq!(det.group, AbelianGroup::Cs, "n_h={n_h} moved={moved}");
    }
}

fn labelled_dims(mol: &Molecule, bs: &str) -> Vec<(&'static str, usize)> {
    let det = detect(mol, DEFAULT_SYMMETRY_TOL).unwrap();
    let rep = AoRepresentation::new(&det, &det.molecule, &bundled(bs).unwrap()).unwrap();
    let mut v: Vec<_> = rep
        .irrep_dimensions()
        .unwrap()
        .iter()
        .map(|(ir, d)| (ir.label, *d))
        .collect();
    v.sort_unstable();
    v
}

#[test]
fn c2v_labels_do_not_depend_on_the_input_orientation() {
    let water = xyz(WATER, 1);
    let permute = |f: fn([f64; 3]) -> [f64; 3], rot: bool| {
        let mut m = water.clone();
        for a in m.atoms.iter_mut() {
            let mut p = f([a.x, a.y, a.zpos]);
            if rot {
                p = rigid(p);
            }
            (a.x, a.y, a.zpos) = (p[0], p[1], p[2]);
        }
        m
    };
    let want = labelled_dims(&water, "cc-pvdz");
    assert_eq!(want, [("A1", 11), ("A2", 2), ("B1", 4), ("B2", 7)]);
    let planes: [fn([f64; 3]) -> [f64; 3]; 3] = [
        |p| [p[2], p[0], p[1]],
        |p| [p[1], p[2], p[0]],
        |p| [p[0], p[2], p[1]],
    ];
    for f in planes {
        for rot in [false, true] {
            assert_eq!(labelled_dims(&permute(f, rot), "cc-pvdz"), want);
        }
    }
}

#[test]
fn ao_representation_rejects_a_molecule_that_is_not_the_symmetry_frame_geometry() {
    let mol = xyz(WATER, 1);
    let det = detect(&mol, DEFAULT_SYMMETRY_TOL).unwrap();
    let bs = bundled("sto-3g").unwrap();
    assert!(AoRepresentation::new(&det, &det.molecule, &bs).is_ok());
    let mut moved = mol.clone();
    for a in moved.atoms.iter_mut() {
        let p = rigid([a.x, a.y, a.zpos]);
        (a.x, a.y, a.zpos) = (p[0], p[1], p[2]);
    }
    assert!(
        AoRepresentation::new(&det, &moved, &bs).is_err(),
        "input frame"
    );
    let mut shifted = det.molecule.clone();
    shifted.atoms[1].x += 10.0 * DEFAULT_SYMMETRY_TOL;
    assert!(AoRepresentation::new(&det, &shifted, &bs).is_err());
}

#[test]
fn an_external_potential_is_refused() {
    use crate::external_potential::{ExternalPotential, PointCharge};
    assert!(require_no_external_potential(None).is_ok());
    assert!(require_no_external_potential(Some(&ExternalPotential::default())).is_ok());
    let q = ExternalPotential {
        point_charges: vec![PointCharge {
            q: 0.1,
            x: 1.0,
            y: 2.0,
            z: 3.0,
        }],
        ..Default::default()
    };
    assert!(require_no_external_potential(Some(&q)).is_err());
    let field = ExternalPotential {
        field: Some([0.0, 0.0, 1e-3]),
        ..Default::default()
    };
    assert!(require_no_external_potential(Some(&field)).is_err());
}

#[test]
fn same_species_atoms_closer_than_twice_the_tolerance_are_an_error() {
    let mut mol = xyz(WATER, 1);
    mol.atoms[2].x = mol.atoms[1].x + 1e-5;
    mol.atoms[2].y = mol.atoms[1].y;
    mol.atoms[2].zpos = mol.atoms[1].zpos;
    assert!(detect(&mol, DEFAULT_SYMMETRY_TOL).is_err());
    assert!(
        detect(&mol, 1e-7).is_ok(),
        "resolvable at a tighter tolerance"
    );
}

fn rotated(mol: &Molecule, axis: [f64; 3], angle: f64) -> Molecule {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let k = [axis[0] / n, axis[1] / n, axis[2] / n];
    let (c, s) = (angle.cos(), angle.sin());
    let mut out = mol.clone();
    for a in out.atoms.iter_mut() {
        let p = [a.x, a.y, a.zpos];
        let kxp = [
            k[1] * p[2] - k[2] * p[1],
            k[2] * p[0] - k[0] * p[2],
            k[0] * p[1] - k[1] * p[0],
        ];
        let kdp = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
        let q: Vec<f64> = (0..3)
            .map(|i| p[i] * c + kxp[i] * s + k[i] * kdp * (1.0 - c))
            .collect();
        (a.x, a.y, a.zpos) = (q[0], q[1], q[2]);
    }
    out
}

const ROTATIONS: [([f64; 3], f64); 6] = [
    ([1.0, 0.0, 0.0], 0.0),
    ([0.3, -0.5, 0.8], 0.9),
    ([1.0, 1.0, 0.0], 0.4),
    ([0.0, 1.0, 1.0], 2.1),
    ([-0.7, 0.2, 0.5], 1.3),
    ([1.0, 2.0, 3.0], 0.7),
];

#[test]
fn td_and_d2d_molecules_resolve_to_d2_in_every_orientation() {
    // Td has order-4 subgroups D2, C2v and S4-containing ones; D2d likewise
    // has D2 and C2v. The rule is D2 (more C2 axes), independent of the input.
    let allene = xyz(
        "7\n\nC 0 0 0\nC 0 0 1.31\nC 0 0 -1.31\nH 0.93 0 1.87\nH -0.93 0 1.87\nH 0 0.93 -1.87\nH 0 -0.93 -1.87\n",
        1,
    );
    for base in [xyz(METHANE, 1), allene] {
        for (ax, ang) in ROTATIONS {
            let det = detect(&rotated(&base, ax, ang), DEFAULT_SYMMETRY_TOL).unwrap();
            assert_eq!(det.group, AbelianGroup::D2, "axis {ax:?} angle {ang}");
        }
    }
}

fn some_irrep_of(ops: &[usize], skip_totally_symmetric: bool) -> Irrep {
    let all = irreps(ops).unwrap();
    all.into_iter()
        .nth(usize::from(skip_totally_symmetric))
        .unwrap()
}

#[test]
fn a_foreign_irrep_is_rejected_by_projector_and_so_basis() {
    let det = detect(&xyz(ETHYLENE, 1), DEFAULT_SYMMETRY_TOL).unwrap();
    assert_eq!(det.ops.len(), 8);
    let rep = AoRepresentation::new(&det, &det.molecule, &bundled("sto-3g").unwrap()).unwrap();
    let own = some_irrep_of(&det.ops, true);
    assert!(rep.projector(&own).is_ok() && rep.so_basis(&own).is_ok());
    // order-1 irrep on an order-8 rep: would silently give I/8
    let c1 = some_irrep_of(&[0], false);
    // longer than the group: would index out of bounds
    let long = Irrep {
        label: "Ag",
        characters: vec![1; 9],
    };
    // shorter: would silently drop operations
    let short = Irrep {
        label: "Ag",
        characters: vec![1; 4],
    };
    // right length, wrong group (C2h irrep on a D2h rep of order 8 is the
    // same length only for D2h itself, so test a lookalike with flipped signs)
    let mut flipped = own.clone();
    flipped.characters[1] = -flipped.characters[1];
    for bad in [&c1, &long, &short, &flipped] {
        assert!(rep.projector(bad).is_err(), "{:?}", bad.characters);
        assert!(rep.so_basis(bad).is_err(), "{:?}", bad.characters);
    }
    // same length, different group: C2v irrep offered to a C2h representation
    let water = detect(&xyz(WATER, 1), DEFAULT_SYMMETRY_TOL).unwrap();
    let wrep = AoRepresentation::new(&water, &water.molecule, &bundled("sto-3g").unwrap()).unwrap();
    let c2h_irrep = some_irrep_of(&[0, 1, 4, 5], true);
    assert!(wrep.projector(&c2h_irrep).is_err());
    assert!(wrep.so_basis(&c2h_irrep).is_err());
}

#[test]
fn a_molecule_displaced_by_less_than_the_tolerance_is_still_rejected() {
    let det = detect(&xyz(WATER, 1), DEFAULT_SYMMETRY_TOL).unwrap();
    let bs = bundled("sto-3g").unwrap();
    let mut nudged = det.molecule.clone();
    nudged.atoms[1].y += 0.5 * DEFAULT_SYMMETRY_TOL;
    assert!(AoRepresentation::new(&det, &nudged, &bs).is_err());
    assert!(AoRepresentation::new(&det, &det.molecule.clone(), &bs).is_ok());
}

#[test]
fn open_operation_sets_are_rejected_and_all_eight_groups_accepted() {
    // C2(z)*sigma(xy) = i, and C2(z)*i = sigma(xy): neither set is a group.
    for open in [&[0usize, 1, 5, 6][..], &[0, 1, 4, 6], &[0, 8], &[0, 1, 2]] {
        assert!(AbelianGroup::from_ops(open).is_err(), "{open:?}");
        assert!(irreps(open).is_err(), "{open:?}");
    }
    for (group, ops) in GROUP_OPS {
        assert_eq!(AbelianGroup::from_ops(ops).unwrap(), group);
        assert_eq!(irreps(ops).unwrap().len(), ops.len());
    }
}

/// `rings` of `(z, n, radius, first angle / deg)` in the xy plane.
fn ring_molecule(rings: &[(i32, usize, f64, f64)]) -> Molecule {
    let mut atoms = Vec::new();
    for &(z, n, r, first) in rings {
        for k in 0..n {
            let t = first.to_radians() + std::f64::consts::TAU * k as f64 / n as f64;
            atoms.push(atom(z, [r * t.cos(), r * t.sin(), 0.0]));
        }
    }
    mol_of(atoms)
}

fn turned_about_z(mol: &Molecule, angle: f64) -> Molecule {
    let (s, c) = angle.sin_cos();
    let mut out = mol.clone();
    for a in &mut out.atoms {
        (a.x, a.y) = (c * a.x - s * a.y, s * a.x + c * a.y);
    }
    out
}

/// Atoms on the axes of the detected frame, and the framed geometry up to the
/// order and signs of the axes (the smallest sorted list of rounded |x|).
fn frame_kind(mol: &Molecule) -> (usize, Vec<(i32, [i64; 3])>) {
    let det = detect(mol, DEFAULT_SYMMETRY_TOL).unwrap();
    let framed: Vec<(i32, [f64; 3])> = det
        .molecule
        .atoms
        .iter()
        .map(|a| (a.z, [a.x.abs(), a.y.abs(), a.zpos.abs()]))
        .collect();
    let on = framed
        .iter()
        .filter(|(_, p)| p.iter().filter(|x| **x > 1e-3).count() < 2)
        .count();
    let list = |q: [usize; 3]| {
        let mut v: Vec<_> = framed
            .iter()
            .map(|(z, p)| (*z, q.map(|k| (p[k] * 1e3).round() as i64)))
            .collect();
        v.sort_unstable();
        v
    };
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    (on, orders.map(list).into_iter().min().unwrap())
}

/// A group with two kinds of largest Abelian subgroup frame: the kind follows
/// from the geometry, not from the input axes, the atom order or rounding. In
/// the last two molecules atoms lie on both kinds of axis, and the moments
/// decide (powers 4 and 8).
#[test]
fn the_kind_of_frame_is_a_property_of_the_geometry() {
    let octahedron = {
        let mut m = ring_molecule(&[(9, 4, 3.0, 0.0), (16, 1, 0.0, 0.0)]);
        m.atoms.push(atom(9, [0.0, 0.0, 3.0]));
        m.atoms.push(atom(9, [0.0, 0.0, -3.0]));
        m
    };
    let cases = [
        (
            "square",
            ring_molecule(&[(6, 4, 1.94, 45.0), (1, 4, 3.98, 45.0)]),
            0,
        ),
        (
            "hexagon",
            ring_molecule(&[(6, 6, 2.64, 0.0), (1, 6, 4.69, 0.0)]),
            4,
        ),
        ("octahedron", octahedron, 3),
        (
            "two squares",
            ring_molecule(&[(6, 4, 2.0, 0.0), (1, 4, 4.0, 45.0)]),
            4,
        ),
        (
            "two octagons",
            ring_molecule(&[(6, 8, 3.4, 0.0), (1, 8, 5.5, 22.5)]),
            4,
        ),
    ];
    for (name, mol, on_axes) in cases {
        let want = frame_kind(&mol);
        assert_eq!(want.0, on_axes, "{name}: atoms on the axes");
        for angle in [std::f64::consts::FRAC_PI_4, 0.5] {
            assert_eq!(
                frame_kind(&turned_about_z(&mol, angle)),
                want,
                "{name} turned {angle}"
            );
        }
        let mut reversed = mol.clone();
        reversed.atoms.reverse();
        assert_eq!(frame_kind(&reversed), want, "{name}, atoms reversed");
        for (x, y) in [(0.0, 1.9e-9), (1.9e-9, 0.0)] {
            let mut moved = mol.clone();
            moved.atoms[0].x += x;
            moved.atoms[0].y += y;
            assert_eq!(frame_kind(&moved), want, "{name}, one atom moved");
        }
        let mut tilted = mol.clone();
        for a in &mut tilted.atoms {
            [a.x, a.y, a.zpos] = rigid([a.x, a.y, a.zpos]);
        }
        assert_eq!(frame_kind(&tilted), want, "{name} tilted");
    }
}

/// The square's frame is the one its rectangles have.
#[test]
fn a_square_has_the_frame_of_a_rectangle() {
    let rectangle = |d: f64| {
        let at = |x: f64, y: f64| atom(6, [x * (1.37 + d), y * (1.37 - d), 0.0]);
        mol_of(vec![
            at(1.0, 1.0),
            at(-1.0, 1.0),
            at(-1.0, -1.0),
            at(1.0, -1.0),
        ])
    };
    for d in [0.0, 1e-6, 1e-3, 1e-1] {
        for angle in [0.0, 0.5] {
            let (on, _) = frame_kind(&turned_about_z(&rectangle(d), angle));
            assert_eq!(on, 0, "d = {d}, turned {angle}");
        }
    }
}
