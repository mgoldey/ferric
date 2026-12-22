//! Energies on a `SortedBasis` equal the input-order ones (water / cc-pVDZ,
//! cc-pVDZ-RI, frozen core): RHF and RI-MP2 correlation within 1e-12 Eh for
//! a permuted atom order. Orbital energies and the energy are invariant
//! under an AO relabeling; what is left is integral and SCF round-off. A
//! sorted basis paired with unsorted per-shell data (the defect the loader
//! moves remove) moves these energies by far more than the bar.

use ferric_core::basis;
use ferric_core::layout::Permutation;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const WATER: &str = "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n";

/// (E_RHF, E_corr) of `mol` in cc-pVDZ / cc-pVDZ-RI.
fn energies(mol: &Molecule, obs: &PreparedBasis) -> (f64, f64) {
    let dfbs = PreparedBasis::new(mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, obs).unwrap();
    let c = RhfConfig::default()
        .with_energy_conv(1e-13)
        .with_density_conv(1e-11);
    let rhf = solve_rhf(&ParallelContext::default(), mol, obs, op, &bounds, &c).unwrap();
    assert!(rhf.converged);
    let cfg = RiMp2Config {
        frozen_core: 1,
        ..Default::default()
    };
    let corr = ri_mp2(mol, obs, &dfbs, op, &rhf, &cfg).unwrap().mp2_corr;
    (rhf.energy, corr)
}

#[test]
fn sorted_basis_energies_match_input_order() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let (e0, c0) = energies(&mol, &PreparedBasis::new(&mol, &bs).unwrap());
    let p = Permutation::from_order(vec![2, 0, 1]).unwrap();
    let sb = PreparedBasis::sorted_by(&mol, &bs, p).unwrap();
    assert!(!sb.aos().is_identity());
    let (e1, c1) = energies(sb.mol(), sb.prep());
    println!("dE_RHF {:.3e}  dE_corr {:.3e}", e1 - e0, c1 - c0);
    assert!((e1 - e0).abs() < 1e-12, "RHF {e1} vs {e0}");
    assert!((c1 - c0).abs() < 1e-12, "E_corr {c1} vs {c0}");
}
