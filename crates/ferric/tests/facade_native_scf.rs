//! Runs the `examples/rust_native_scf.rs` path (RHF, RI-MP2, PBE0 on water /
//! def2-SVP through the `ferric` facade only) and checks the energies against
//! PySCF 2.15.1, so the example in the README cannot silently break or drift.
//!
//! PySCF references (`scf.RHF`, `dfmp2.DFMP2` with auxbasis "def2-svp-ri",
//! `dft.RKS(xc="pbe0")` at grids.level 5; conv_tol 1e-12):
//!   RHF        -75.96096983360243
//!   DF-MP2 tot -76.16452822041117
//!   PBE0       -76.27628306536513
//! RHF and RI-MP2 agree to ~1e-11 Ha. PBE0 differs by ~3.4e-6 Ha, which is
//! the quadrature grid (ferric's default vs PySCF level 5), so its tolerance
//! is looser.

use ferric::mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric::prelude::*;

const WATER: &str = "3
water
O  0.000000  0.000000  0.117790
H  0.000000  0.755453 -0.471161
H  0.000000 -0.755453 -0.471161
";

#[test]
fn facade_rhf_rimp2_pbe0_water_def2svp() -> Result<(), FerricError> {
    let mol = Molecule::parse_xyz(WATER, 0, 1)?;
    let obs_set = basis::bundled("def2-svp")?;
    let obs = PreparedBasis::new(&mol, &obs_set)?;
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs)?;
    let ctx = ParallelContext::default();

    let rhf_cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8);
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &rhf_cfg)?;
    assert!(
        (rhf.energy - (-75.960_969_833_602_43)).abs() < 1e-8,
        "RHF {}",
        rhf.energy
    );

    let aux_set = basis::bundled("def2-svp-rifit")?;
    let aux = PreparedBasis::new(&mol, &aux_set)?;
    let mp2 = ri_mp2(&mol, &obs, &aux, op, &rhf, &RiMp2Config::default())?;
    assert!(
        (mp2.total_energy - (-76.164_528_220_411_17)).abs() < 1e-8,
        "RI-MP2 {}",
        mp2.total_energy
    );

    let ks_cfg = RhfConfig::default()
        .with_xc("PBE0")
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
        .with_ks_fits();
    let pbe0 = solve_rhf(&ctx, &mol, &obs, op, &bounds, &ks_cfg)?;
    assert!(
        (pbe0.energy - (-76.276_283_065_365_13)).abs() < 2e-5,
        "PBE0 {}",
        pbe0.energy
    );
    Ok(())
}
