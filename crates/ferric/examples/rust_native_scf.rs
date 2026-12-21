//! Pure-Rust RHF, RI-MP2 and PBE0 on water through the `ferric` facade crate.
//!
//! No Python, no CLI: everything goes through `ferric::prelude` plus the
//! `ferric::mp2` and `ferric::scf` re-exports, i.e. exactly what a downstream
//! crate gets from a `ferric = { git = "https://github.com/mgoldey/ferric" }`
//! dependency.
//!
//! Run with:
//!   OPENBLAS_NUM_THREADS=1 cargo run --release -p ferric --example rust_native_scf
//!
//! Build needs libint2 and libxc (see CONTRIBUTING.md / scripts/install-libint.sh).

use std::time::Instant;

use ferric::mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric::prelude::*;

const WATER: &str = "3
water
O  0.000000  0.000000  0.117790
H  0.000000  0.755453 -0.471161
H  0.000000 -0.755453 -0.471161
";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();

    let mol = Molecule::parse_xyz(WATER, 0, 1)?;
    let obs_set = basis::bundled("def2-svp")?;
    let obs = PreparedBasis::new(&mol, &obs_set)?;
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs)?;
    let ctx = ParallelContext::default();

    // 1. RHF reference (tight thresholds so MP2 sits on a converged density).
    let rhf_cfg = RhfConfig::default()
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8);
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &rhf_cfg)?;
    let t_rhf = t0.elapsed();

    // 2. RI-MP2 on that reference, with the matching def2 RI fitting basis.
    let aux_set = basis::bundled("def2-svp-rifit")?;
    let aux = PreparedBasis::new(&mol, &aux_set)?;
    let mp2 = ri_mp2(&mol, &obs, &aux, op, &rhf, &RiMp2Config::default())?;
    let t_mp2 = t0.elapsed();

    // 3. PBE0 Kohn-Sham: the same restricted solver with an XC functional set.
    let ks_cfg = RhfConfig::default()
        .with_xc("PBE0")
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8);
    let pbe0 = solve_rhf(&ctx, &mol, &obs, op, &bounds, &ks_cfg)?;
    let t_all = t0.elapsed();

    println!("water / def2-SVP");
    println!(
        "RHF energy:      {:.10} Ha  ({} iterations)",
        rhf.energy, rhf.iterations
    );
    println!("RI-MP2 corr:     {:.10} Ha", mp2.mp2_corr);
    println!("RI-MP2 total:    {:.10} Ha", mp2.total_energy);
    println!(
        "PBE0 energy:     {:.10} Ha  ({} iterations)",
        pbe0.energy, pbe0.iterations
    );
    println!(
        "Wall clock:      RHF {:.2?}, +RI-MP2 {:.2?}, +PBE0 {:.2?}",
        t_rhf,
        t_mp2 - t_rhf,
        t_all - t_mp2
    );
    Ok(())
}
