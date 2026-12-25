//! The Gamma RS-GDF fit on the three storage tiers: `B` in memory, on scratch
//! disk and recomputed gives the same bits, a budget that does not hold it
//! completes instead of refusing, and the force builds keep it in memory.
//!
//! Mutations that must fail here: a panel width or a `J3` window reaching the
//! GEMM shapes of `fit::accumulate_b` (the bits differ between tiers); the
//! LR chunk derived from what a tier leaves (the same); a budget check on all
//! of `B` (`a_budget_without_room_for_b_completes`).

mod common;

use common::*;
use ferric_core::basis;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::ExxDiv;
use ferric_pbc::drpa::{gamma_drpa, GammaDrpaConfig, GammaDrpaIntegrals};
use ferric_pbc::hcore::{periodic_hcore, PeriodicHcore, PeriodicHcoreConfig};
use ferric_pbc::lattice::Cell;
use ferric_pbc::mp2::{gamma_mp2, GammaMp2Config, GammaMp2Integrals, Mp2Denominators};
use ferric_pbc::rsgdf::{RangeSplit, RsGdf, RsGdfConfig};
use ferric_scf::fock::{JBuilder, KBuilder};
use ferric_testkit::tiers::{
    assert_off_memory_tiers_agree, assert_tiers_agree, placed_under, policy_lock, StoragePolicy,
    Tier,
};
use ndarray::Array2;

const AMPLE: usize = 1 << 30;
const B: &[(&str, Tier)] = &[("RsGdf B(k|mu nu)", Tier::Recompute)];

struct System {
    cell: Cell,
    prep: PreparedBasis,
    aux: PreparedBasis,
    hc: PeriodicHcore,
}

impl System {
    fn new(cell: Cell, basis: &str, aux: &str) -> Self {
        let prep = prep_for(&cell, &basis::bundled(basis).unwrap());
        let aux = prep_for(&cell, &basis::bundled(aux).unwrap());
        let hc = periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(0.8)).unwrap();
        Self {
            cell,
            prep,
            aux,
            hc,
        }
    }

    /// H2, 28 aux functions: one block of `J3`.
    fn h2() -> Self {
        Self::new(h2_cell(5.0), "6-31g", "cc-pvdz-ri")
    }

    /// Three H2, more aux functions than one block of `J3` holds.
    fn three_h2() -> Self {
        let at = [
            [0.3, 0.2, 0.1],
            [1.7, 0.4, 0.2],
            [4.1, 3.9, 0.5],
            [4.3, 5.2, 0.9],
            [0.9, 4.4, 4.6],
            [1.2, 4.7, 5.9],
        ];
        let cell = Cell::new(hydrogens(&at), cubic(8.0)).unwrap();
        let sys = Self::new(cell, "6-31g", "cc-pvtz-rifit");
        assert!(sys.aux.nbasis() > 128, "one block: {}", sys.aux.nbasis());
        sys
    }

    fn fit(&self, budget: usize, split: Option<RangeSplit>) -> Result<RsGdf, FerricError> {
        let cfg = RsGdfConfig {
            omega: 0.8,
            budget_bytes: Some(budget),
            range_split: split,
            ..RsGdfConfig::default()
        };
        RsGdf::build(&self.cell, &self.prep, &self.aux, &self.hc.s, &cfg)
    }

    /// The RHF, MP2 and dRPA energies on `gdf`.
    fn energies(&self, gdf: &RsGdf) -> Vec<f64> {
        let (j, k) = (Box::new(gdf.j_builder()), Box::new(gdf.k_builder()));
        let rhf = gamma_rhf_jk(&self.cell, &self.prep, &self.hc, j, k);
        let mp2 = GammaMp2Config {
            frozen_core: 0,
            reference_exxdiv: ExxDiv::Ewald,
            denominators: Mp2Denominators::MadelungShifted,
            budget_bytes: Some(AMPLE),
        };
        let rpa = GammaDrpaConfig {
            budget_bytes: Some(AMPLE),
            ..GammaDrpaConfig::shifted(ExxDiv::Ewald)
        };
        let mp2 = gamma_mp2(&self.cell, &rhf, GammaMp2Integrals::RsGdf(gdf), &mp2).unwrap();
        let rpa = gamma_drpa(&self.cell, &rhf, GammaDrpaIntegrals::RsGdf(gdf), &rpa).unwrap();
        vec![rhf.energy, mp2.mp2_corr, rpa.drpa_corr]
    }

    /// `B`, then `J` and `K` of a fixed symmetric density.
    fn b_and_jk(&self, gdf: &RsGdf) -> Vec<f64> {
        let n = self.prep.nbasis();
        let d = Array2::from_shape_fn((n, n), |(i, j)| 1.0 / (1.0 + (i + j) as f64));
        let (mut j, mut k) = (Array2::zeros((n, n)), Array2::zeros((n, n)));
        gdf.j_builder().build(&d, &mut j).unwrap();
        gdf.k_builder().build(&d, &mut k).unwrap();
        let mut out = gdf.b().unwrap().iter().copied().collect::<Vec<f64>>();
        out.extend(j.iter().chain(k.iter()));
        out
    }
}

/// The largest difference of `J` and `K` elements (`B`'s rows carry the signs
/// of the metric's eigenvectors, so they are not compared).
fn jk_diff(a: &[f64], b: &[f64], n: usize) -> f64 {
    let tail = |x: &[f64]| x[x.len() - 2 * n * n..].to_vec();
    let pairs = tail(a).into_iter().zip(tail(b));
    pairs.fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn gamma_energies_have_the_same_bits_on_every_tier() {
    let sys = System::h2();
    let e = assert_tiers_agree("Gamma RHF, MP2, dRPA", B, || {
        sys.energies(&sys.fit(AMPLE, None).unwrap())
    });
    assert!(e[1] < -1e-4 && e[2] < -1e-4, "no correlation: {e:?}");
}

#[test]
fn the_range_split_fit_has_the_same_bits_on_every_tier() {
    let sys = System::h2();
    let split = Some(RangeSplit::new(1.0));
    assert_tiers_agree("Gamma range-split fit", B, || {
        sys.b_and_jk(&sys.fit(AMPLE, split).unwrap())
    });
}

/// `J3` in two windows and `B` in panels.
#[test]
fn a_fit_in_several_windows_has_the_same_bits() {
    let sys = System::three_h2();
    let ample = assert_tiers_agree("Gamma fit, two J3 blocks", B, || {
        sys.b_and_jk(&sys.fit(AMPLE, None).unwrap())
    });
    // One byte less than B and all of J3 hold together.
    let held = {
        let _g = policy_lock();
        let fit = || sys.fit(AMPLE, None).unwrap().stats().resident_bytes;
        placed_under(StoragePolicy::Memory, fit).0
    };
    let tight = assert_off_memory_tiers_agree("Gamma fit, tight budget", B, || {
        sys.b_and_jk(&sys.fit(held - 1, None).unwrap())
    });
    let d = jk_diff(&ample, &tight, sys.prep.nbasis());
    assert!(d < 1e-9, "J/K moved by {d:.2e} with the budget");
}

/// The least budget holds neither `B` nor what the fit was refused without
/// before (`B`, `J3` and a copy); the run at it finishes and agrees.
#[test]
fn a_budget_without_room_for_b_completes() {
    let sys = System::h2();
    let _g = policy_lock();
    let ((least, tight, storage), _) = placed_under(StoragePolicy::Auto, || {
        let least = least_budget((1, AMPLE), |b| sys.fit(b, None));
        let gdf = sys.fit(least, None).unwrap();
        (least, sys.energies(&gdf), gdf.b_storage())
    });
    let (ample, _) = placed_under(StoragePolicy::Memory, || sys.fit(AMPLE, None).unwrap());
    assert_eq!(ample.b_storage(), "memory");
    assert_eq!(storage, "recompute");
    let held = ample.stats().resident_bytes;
    assert!(least < held, "{least} bytes, all in memory needs {held}");
    for (a, b) in sys.energies(&ample).iter().zip(&tight) {
        assert!((a - b).abs() < 1e-9, "{a} and {b}");
    }
}

/// The force builds read `J3` and `B` whole: they stay in memory whatever is
/// asked, with the energy's bits.
#[test]
fn a_force_build_keeps_b_in_memory() {
    let sys = System::h2();
    let cfg = RsGdfConfig {
        omega: 0.8,
        budget_bytes: Some(AMPLE),
        ..RsGdfConfig::default()
    };
    let _g = policy_lock();
    let (force, placed) = placed_under(StoragePolicy::Disk, || {
        RsGdf::build_for_gradient(&sys.cell, &sys.prep, &sys.aux, &sys.hc.s, &cfg).unwrap()
    });
    assert!(placed.is_empty(), "{placed:?}");
    assert_eq!(force.b_storage(), "memory");
    let (energy, _) = placed_under(StoragePolicy::Disk, || sys.fit(AMPLE, None).unwrap());
    assert_eq!(energy.b_storage(), "disk");
    let (a, b) = (force.b().unwrap(), energy.b().unwrap());
    assert!(a
        .iter()
        .zip(b.iter())
        .all(|(x, y)| x.to_bits() == y.to_bits()));
}
