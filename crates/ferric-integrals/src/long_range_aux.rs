//! The part of a fitting set that a long-range interaction needs.
//!
//! [`long_range_auxiliary`] keeps whole shells of a fitting set, the same
//! ones on every atom of an element, by the one-centre rule of
//! [`ferric_core::basis::shell_choice`]. The set it returns is an ordinary
//! [`BasisSet`], so every integral and every method that takes one takes it.

use crate::basis_bridge::PreparedBasis;
use crate::operator::{Operator, OperatorKind};
use crate::threeindex::coulomb_metric_2c;
use ferric_core::basis::{shell_choice, BasisSet};
use ferric_core::mol::{Atom, Molecule};
use ferric_core::FerricError;
use std::collections::HashMap;

/// The interaction whose metric chooses and fits the set of `op`: `erf` of
/// the same omega. An `erf` operator is its own; a `terf` operator has an
/// indefinite metric, which can neither rank functions nor fit a density.
pub fn fit_operator(op: Operator) -> Result<Operator, FerricError> {
    match op.kind {
        OperatorKind::ErfCoulomb | OperatorKind::Terf if !op.is_composite() => {
            Ok(Operator::erf(op.omega))
        }
        _ => Err(FerricError::Basis(format!(
            "a long-range fitting set is chosen for an erf or a terf interaction, not {:?}",
            op.kind
        ))),
    }
}

/// `threshold` as a usable one: finite and between 0 and 1, both excluded.
pub fn check_threshold(threshold: f64) -> Result<(), FerricError> {
    if threshold > 0.0 && threshold < 1.0 {
        return Ok(());
    }
    Err(FerricError::Basis(format!(
        "lr_aux_threshold is a share of a function's Coulomb self-repulsion and must lie \
         between 0 and 1 (both excluded), got {threshold}"
    )))
}

/// The shells of `aux` that the long-range interaction `op` (erf or terf)
/// needs on the elements `zs`, to `threshold`.
///
/// Per element, the one-centre block of erf(omega r)/r over the element's
/// shells is decomposed until no function, scaled to unit Coulomb
/// self-repulsion, keeps more than `threshold` outside the kept shells. The
/// choice depends on the element, on its shells in `aux`, on omega and on
/// `threshold`; not on the geometry, the axes, the order of the atoms or the
/// other elements. It may change with omega (with r0 for terf).
///
/// The name of the set states `aux`, the interaction and the threshold, and
/// ends in the fingerprint of the kept shells.
///
/// # Errors
/// An interaction that is neither erf nor terf, a threshold outside (0, 1),
/// an element `aux` lacks, or a threshold that keeps no shell at all.
pub fn long_range_auxiliary(
    aux: &BasisSet,
    zs: &[i32],
    op: Operator,
    threshold: f64,
) -> Result<BasisSet, FerricError> {
    let lr = fit_operator(op)?;
    check_threshold(threshold)?;
    let mut shells = HashMap::new();
    for &z in zs {
        if shells.contains_key(&z) {
            continue;
        }
        let all = aux
            .for_element(z)
            .ok_or_else(|| aux.missing_element_error(z))?;
        let one = PreparedBasis::new(&atom(z), aux)?;
        let functions: Vec<_> = one
            .shell_offsets()
            .iter()
            .zip(one.shell_dims())
            .map(|(&o, &n)| o..o + n)
            .collect();
        let coulomb = coulomb_metric_2c(Operator::coulomb(), &one)?;
        let metric = coulomb_metric_2c(lr, &one)?;
        let kept = shell_choice::choose(
            metric.view(),
            &coulomb.diag().to_vec(),
            &functions,
            threshold,
        )?;
        shells.insert(z, kept.into_iter().map(|s| all[s].clone()).collect());
    }
    if shells.values().all(Vec::is_empty) {
        return Err(FerricError::Basis(format!(
            "lr_aux_threshold = {threshold:e} keeps no function of {} for erf with omega = {} \
             Bohr^-1; use a smaller threshold",
            aux.name, lr.omega
        )));
    }
    let mut set = BasisSet {
        name: String::new(),
        shells,
        ecps: HashMap::new(),
    };
    set.name = format!(
        "lr({},erf({:.6}),{threshold:e})#{}",
        aux.name,
        lr.omega,
        set.content_fingerprint()
    );
    Ok(set)
}

/// One atom of element `z` at the origin.
fn atom(z: i32) -> Molecule {
    Molecule {
        atoms: vec![Atom {
            symbol: String::new(),
            z,
            x: 0.0,
            y: 0.0,
            zpos: 0.0,
            ghost: true,
            n_core_ecp: 0,
        }],
        charge: 0,
        multiplicity: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis::bundled;
    use ferric_core::units::BOHR_TO_ANGSTROM as A0;

    /// `[s, p, d, f, g]` shells kept on `z`.
    fn counts(set: &BasisSet, z: i32) -> [usize; 5] {
        let mut n = [0; 5];
        for s in set.for_element(z).unwrap() {
            n[s.l as usize] += 1;
        }
        n
    }

    fn small(op: Operator, threshold: f64) -> [[usize; 5]; 2] {
        let aux = bundled("def2-svp-rifit").unwrap();
        let set = long_range_auxiliary(&aux, &[6, 1], op, threshold).unwrap();
        [counts(&set, 6), counts(&set, 1)]
    }

    /// Shell counts of an independent implementation (numpy, one Cholesky per
    /// l), def2-svp-rifit, erf at 0.673 1/Angstrom.
    #[test]
    fn the_erf_choice_is_that_of_the_reference() {
        let op = Operator::erf(0.673 * A0);
        assert_eq!(small(op, 3e-2), [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]]);
        assert_eq!(small(op, 1e-2), [[2, 1, 1, 0, 0], [2, 1, 0, 0, 0]]);
        assert_eq!(small(op, 3e-3), [[2, 2, 2, 0, 0], [2, 1, 1, 0, 0]]);
    }

    /// The same for terf at r0 = 0.73 Angstrom, chosen in erf(1/(sqrt2 r0)).
    #[test]
    fn the_terf_choice_is_that_of_the_reference() {
        let op = Operator::terf(0.73 / A0);
        assert_eq!(small(op, 1e-1), [[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]]);
        assert_eq!(small(op, 3e-2), [[2, 2, 1, 0, 0], [2, 1, 1, 0, 0]]);
        assert_eq!(small(op, 1e-2), [[2, 2, 2, 1, 0], [2, 1, 1, 0, 0]]);
        assert_eq!(small(op, 3e-3), [[2, 2, 2, 1, 0], [2, 2, 1, 0, 0]]);
    }

    /// Element by element: neither the order of the elements nor the others
    /// present matter, and the kept shells are shells of the full set.
    #[test]
    fn the_choice_is_made_per_element() {
        let aux = bundled("aug-cc-pvdz-rifit").unwrap();
        let op = Operator::erf(0.35);
        let make = |zs: &[i32]| long_range_auxiliary(&aux, zs, op, 1e-2).unwrap();
        let (a, b, alone) = (make(&[8, 1, 6, 1]), make(&[1, 6, 8]), make(&[6]));
        assert_eq!(a, b);
        assert_eq!(a.for_element(6), alone.for_element(6));
        assert_eq!(a.elements(), [1, 6, 8]);
        for z in [1, 6, 8] {
            let full = aux.for_element(z).unwrap();
            let kept = a.for_element(z).unwrap();
            assert!(!kept.is_empty() && kept.len() < full.len(), "Z={z}");
            assert!(kept.iter().all(|s| full.contains(s)), "Z={z}");
        }
        assert!(
            a.name
                .starts_with("lr(aug-cc-pvdz-rifit,erf(0.350000),1e-2)#"),
            "{}",
            a.name
        );
    }

    /// Cartesian fitting shells are taken whole too.
    #[test]
    fn a_cartesian_set_is_cut_by_whole_shells() {
        let aux = bundled("def2-svp-rifit").unwrap();
        let mut cart = aux.clone();
        cart.shells
            .values_mut()
            .flatten()
            .filter(|s| s.l > 1)
            .for_each(|s| s.pure = false);
        let set = long_range_auxiliary(&cart, &[6], Operator::erf(0.35), 1e-2);
        if crate::capability::spherical_aux_only() {
            let e = set.unwrap_err().to_string();
            assert!(e.contains(crate::capability::SPHERICAL_AUX_ONLY), "{e}");
            return;
        }
        let set = set.unwrap();
        let kept = set.for_element(6).unwrap();
        assert!(kept.len() < cart.for_element(6).unwrap().len());
        assert!(kept.iter().any(|s| s.l == 2 && !s.pure));
    }

    #[test]
    fn what_cannot_be_chosen_is_refused_by_name() {
        let aux = bundled("def2-svp-rifit").unwrap();
        let err = |op, t| {
            long_range_auxiliary(&aux, &[6], op, t)
                .unwrap_err()
                .to_string()
        };
        for t in [0.0, 1.0, -1e-3, f64::NAN, f64::INFINITY] {
            let e = err(Operator::erf(0.35), t);
            assert!(e.contains("lr_aux_threshold"), "{t}: {e}");
        }
        assert!(err(Operator::coulomb(), 1e-2).contains("erf or a terf"));
        assert!(err(Operator::erfc(0.35), 1e-2).contains("erf or a terf"));
        assert!(err(Operator::erf(1e-3), 0.9).contains("keeps no function"));
        let e = long_range_auxiliary(&aux, &[118], Operator::erf(0.35), 1e-2).unwrap_err();
        assert!(e.to_string().contains("Z=118"), "{e}");
    }
}
