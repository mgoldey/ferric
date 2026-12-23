//! One molecule in a basis and in the same basis with a shell entered twice,
//! for the `lindep_retained` tests of every crate above ferric-scf (they
//! include this file by path; `ferric-testkit` cannot depend on ferric-scf).
//!
//! The copies span nothing new, so the plain basis is the same calculation
//! with the dependency removed by hand. The auxiliary basis is not touched.

#![allow(dead_code)]

use ferric_core::basis::{bundled, BasisSet};
use ferric_core::mol::Molecule;
use ferric_core::orbitals::retained_mo_count;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::{ScfResult, Spin};
use ferric_testkit::lindep::with_duplicate_shell;

pub struct Case {
    pub mol: Molecule,
    pub bs: BasisSet,
    pub obs: PreparedBasis,
    pub dfbs: PreparedBasis,
    pub bounds: SchwarzBounds,
    pub scf: ScfResult,
}

impl Case {
    /// Orbitals the SCF kept (α; both spins share one overlap).
    pub fn nmo(&self) -> usize {
        retained_mo_count(&self.scf.mos_alpha).unwrap()
    }
}

pub fn op() -> Operator {
    Operator::coulomb()
}

pub fn tight() -> RhfConfig {
    RhfConfig::default()
        .with_max_iter(300)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10)
}

/// `[plain, duplicated]` in cc-pVDZ, a hydrogen shell entered twice, exact
/// J/K: RHF on a singlet, UHF otherwise.
pub fn pair(mol: &Molecule) -> [Case; 2] {
    let spin = if mol.multiplicity == 1 {
        Spin::Restricted
    } else {
        Spin::Unrestricted
    };
    pair_with(mol, "cc-pvdz", 1, spin, &tight())
}

/// `[plain, duplicated]` SCF cases in `basis`, the most diffuse shell of
/// element `z` entered twice. Panics unless the SCF really dropped the copies
/// and reached the plain energy.
pub fn pair_with(mol: &Molecule, basis: &str, z: i32, spin: Spin, cfg: &RhfConfig) -> [Case; 2] {
    let bs = bundled(basis).unwrap();
    let cases = [bs.clone(), with_duplicate_shell(&bs, z)].map(|bs| {
        let obs = PreparedBasis::new(mol, &bs).unwrap();
        let dfbs = PreparedBasis::new(mol, &bundled("cc-pvdz-ri").unwrap()).unwrap();
        let bounds = SchwarzBounds::compute(op(), &obs).unwrap();
        let ctx = ParallelContext::default();
        let scf = match spin {
            Spin::Restricted => solve_rhf(&ctx, mol, &obs, op(), &bounds, cfg),
            Spin::Unrestricted => solve_uhf(&ctx, mol, &obs, &bounds, cfg),
            Spin::RestrictedOpen => solve_rohf(&ctx, mol, &obs, op(), &bounds, cfg),
        }
        .unwrap();
        assert!(scf.converged);
        Case {
            mol: mol.clone(),
            bs,
            obs,
            dfbs,
            bounds,
            scf,
        }
    });
    let [plain, dup] = &cases;
    assert_eq!(plain.nmo(), plain.obs.nbasis());
    assert!(dup.obs.nbasis() > plain.obs.nbasis());
    assert_eq!(dup.scf.mos_alpha.ncols(), dup.obs.nbasis());
    assert_eq!(
        dup.nmo(),
        plain.nmo(),
        "the SCF must drop the duplicated functions"
    );
    let (a, b) = (plain.scf.energy, dup.scf.energy);
    assert!((a - b).abs() < 1e-8, "SCF energy: {a} vs {b}");
    cases
}

/// `f` on both cases, equal to `tol`; the value on the plain basis.
pub fn same(what: &str, cases: &[Case; 2], tol: f64, f: impl Fn(&Case) -> f64) -> f64 {
    let (a, b) = (f(&cases[0]), f(&cases[1]));
    eprintln!("{what}: difference {:.2e}, bar {tol:.0e}", (a - b).abs());
    assert!((a - b).abs() < tol, "{what}: {a} vs {b}");
    a
}

/// As [`same`] for every element of a list.
pub fn same_list(what: &str, cases: &[Case; 2], tol: f64, f: impl Fn(&Case) -> Vec<f64>) {
    let (a, b) = (f(&cases[0]), f(&cases[1]));
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    for (k, (x, y)) in a.iter().zip(&b).enumerate() {
        assert!((x - y).abs() < tol, "{what} [{k}]: {x} vs {y}");
    }
}
