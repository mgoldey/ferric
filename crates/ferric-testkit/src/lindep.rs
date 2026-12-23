//! Exactly linearly dependent basis sets, for tests that a function the SCF
//! drops is never used as an orbital.

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;

/// `bs` with the most diffuse shell of element `z` entered twice.
///
/// Every atom of that element then carries `2l + 1` exact copies, so the
/// overlap has that many null modes per atom. The space spanned is that of
/// `bs`: every energy and property equals the one in `bs`, where the
/// dependency is removed by hand. The atoms are unchanged, so gradients
/// compare row by row.
///
/// # Panics
///
/// If `bs` has no shell for `z`.
pub fn with_duplicate_shell(bs: &BasisSet, z: i32) -> BasisSet {
    let mut out = bs.clone();
    let shells = out.shells.get_mut(&z).expect("element in the basis");
    let least =
        |s: &ferric_core::basis::Shell| s.exponents.iter().copied().fold(f64::INFINITY, f64::min);
    let copy = shells
        .iter()
        .min_by(|a, b| least(a).total_cmp(&least(b)))
        .expect("a shell to copy")
        .clone();
    shells.push(copy);
    out
}

/// cc-pVDZ (H, N, O) with a hydrogen s shell entered twice, as the
/// Gaussian-94 text `[basis] path` reads: one exact copy on every hydrogen.
///
/// # Panics
///
/// If the bundled cc-pVDZ does not load.
pub fn doubled_cc_pvdz_g94() -> String {
    let bs = ferric_core::basis::bundled("cc-pvdz").expect("cc-pvdz");
    let bs = with_duplicate_shell(&bs, 1);
    let mut text = String::new();
    for (symbol, z) in [("H", 1), ("N", 7), ("O", 8)] {
        text += &format!("{symbol} 0\n");
        for sh in &bs.shells[&z] {
            let l = ["S", "P", "D"][sh.l as usize];
            text += &format!("{l} {} 1.00\n", sh.exponents.len());
            for (a, c) in sh.exponents.iter().zip(&sh.coefficients) {
                text += &format!("{a:e} {c:e}\n");
            }
        }
        text += "****\n";
    }
    text
}

/// A water molecule for the comparisons of this module.
pub fn water() -> Molecule {
    Molecule::parse_xyz(
        "3\nwater\nO 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161\n",
        0,
        1,
    )
    .expect("water")
}

/// The NH2 doublet for the open-shell comparisons of this module.
pub fn nh2() -> Molecule {
    Molecule::parse_xyz(
        "3\nNH2\nN 0.0 0.0 0.141750\nH 0.0 0.806460 -0.496124\nH 0.0 -0.806460 -0.496124\n",
        0,
        2,
    )
    .expect("NH2")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_shell_is_added_and_it_is_the_diffuse_one() {
        let bs = ferric_core::basis::bundled("cc-pvdz").unwrap();
        let dup = with_duplicate_shell(&bs, 1);
        let (h, hd) = (&bs.shells[&1], &dup.shells[&1]);
        assert_eq!(hd.len(), h.len() + 1);
        let last = hd.last().unwrap();
        assert!(h.contains(last));
        let least = |s: &ferric_core::basis::Shell| {
            s.exponents.iter().copied().fold(f64::INFINITY, f64::min)
        };
        assert!(h.iter().all(|s| least(last) <= least(s)));
        assert_eq!(bs.shells[&8], dup.shells[&8]);
    }
}
