//! ROKS regression suite — restricted-open Kohn-Sham DFT (spin-pure ⟨S²⟩).
//!
//! References: PySCF 2.13.1 `dft.ROKS` with ferric's bundled cc-pVDZ, exact
//! Coulomb and exchange and a 150x590 unpruned grid (100x194 for VV10), converged
//! by the second-order solver from two starting guesses. PySCF's default DIIS
//! does not converge OH with LDA (100 cycles end 3.6 mHa too high), so
//! `mf.newton()` is needed to regenerate them.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;

const H: &str = "1\nH\nH 0 0 0\n";
const OH: &str = "2\nOH\nO 0 0 0\nH 0 0 0.97\n";

/// Bound for wB97X-V: ROKS fits range-separated exchange (RI-K), which moves H
/// and OH by about 1e-5 Ha from the exact-exchange reference.
const RSH_TOL: f64 = 2e-5;

/// Converged cc-pVDZ ROKS energy of a doublet, checked against `pyscf`.
fn assert_matches_pyscf(xc: &str, xyz: &str, pyscf: f64, tol: f64) {
    let mol = Molecule::parse_xyz(xyz, 0, 2).unwrap();
    let bs = basis::bundled("cc-pvdz").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = RhfConfig::default()
        .with_xc(xc)
        .with_energy_conv(1e-9)
        .with_density_conv(1e-7)
        .with_max_iter(400);
    let res = solve_rohf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg)
        .unwrap_or_else(|e| panic!("ROKS {xc}: {e:?}"));
    let d = res.energy - pyscf;
    eprintln!(
        "ROKS {xc} {}: E = {:.9} ({} iter), PySCF {pyscf:.9}, difference {d:.1e}",
        xyz.lines().nth(1).unwrap(),
        res.energy,
        res.iterations
    );
    assert!(res.converged, "ROKS {xc} did not converge");
    assert!(
        d.abs() < tol,
        "ROKS {xc}: E = {:.9}, PySCF {pyscf:.9}, difference {d:.2e} >= {tol:.0e}",
        res.energy
    );
}

// H atom: ROKS equals UKS (one unpaired electron, no closed shell).
#[test]
fn roks_h_atom_ccpvdz_lda() {
    assert_matches_pyscf("LDA", H, -0.477466856, 1e-6);
}

#[test]
fn roks_h_atom_ccpvdz_pbe() {
    assert_matches_pyscf("PBE", H, -0.498628118, 1e-6);
}

#[test]
fn roks_h_atom_ccpvdz_b3lyp() {
    assert_matches_pyscf("B3LYP", H, -0.501257937, 1e-6);
}

#[test]
fn roks_h_atom_ccpvdz_wb97x_v() {
    assert_matches_pyscf("wB97X-V", H, -0.499621017, RSH_TOL);
}

// OH (²Π): closed shell (4 doubly occupied) plus one singly occupied orbital.
#[test]
fn roks_oh_doublet_ccpvdz_lda() {
    assert_matches_pyscf("LDA", OH, -75.158358758, 1e-6);
}

#[test]
fn roks_oh_doublet_ccpvdz_pbe() {
    assert_matches_pyscf("PBE", OH, -75.643637028, 1e-6);
}

#[test]
fn roks_oh_doublet_ccpvdz_b3lyp() {
    assert_matches_pyscf("B3LYP", OH, -75.730506794, 1e-6);
}

#[test]
fn roks_oh_doublet_ccpvdz_wb97x_v() {
    assert_matches_pyscf("wB97X-V", OH, -75.702319349, RSH_TOL);
}
