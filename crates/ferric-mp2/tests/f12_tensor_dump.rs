//! Writes the MP2-F12 integral tensors of an RHF reference to raw files for the
//! independent numpy port in `reference/mp2-f12/numpy_port/`. A no-op unless
//! `F12_DUMP` names an existing directory. Environment: `F12_XYZ` (molecule),
//! `F12_OBS` (bundled orbital basis), `F12_AUX` (bundled CABS source or a
//! Gaussian-94 file), `F12_GAMMA`.
//!
//! File format: one little-endian `u64` per dimension (4 for the integral
//! families, 2 for the matrices, 1 for `eps`), then the `f64` values in
//! row-major order; `meta.bin` holds `[nocc, nmo, ncabs, E_HF, gamma]`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::f12_mp2::{build_tensors, F12Config};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use std::io::Write;

fn dump(path: &str, v: &[f64], shape: &[usize]) {
    let mut f = std::fs::File::create(path).unwrap();
    for s in shape {
        f.write_all(&(*s as u64).to_le_bytes()).unwrap();
    }
    for x in v {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
}

#[test]
fn dump_f12_tensors_when_asked() {
    let Ok(out) = std::env::var("F12_DUMP") else {
        return;
    };
    let var =
        |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is required with F12_DUMP"));
    let mol = Molecule::load_xyz(&var("F12_XYZ")).unwrap();
    let obs = basis::bundled(&var("F12_OBS")).unwrap();
    let ax = var("F12_AUX");
    let aux = if std::path::Path::new(&ax).exists() {
        basis::load_g94(&ax).unwrap()
    } else {
        basis::bundled(&ax).unwrap()
    };
    let gamma: f64 = var("F12_GAMMA").parse().unwrap();
    let prep = PreparedBasis::new(&mol, &obs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &prep,
        op,
        &bounds,
        &RhfConfig::default()
            .with_energy_conv(1e-12)
            .with_density_conv(1e-10),
    )
    .unwrap();
    let nocc = (mol.nelec() / 2) as usize;
    let cfg = F12Config {
        gamma,
        ..Default::default()
    };
    let t = build_tensors(&mol, &obs, &aux, rhf.mos_r(), nocc, &cfg).unwrap();
    for (name, a) in [
        ("coul", &t.coul),
        ("stg", &t.stg),
        ("stg2", &t.stg2),
        ("yuk", &t.yuk),
    ] {
        let shape = a.shape().to_vec();
        dump(
            &format!("{out}/{name}.bin"),
            a.as_standard_layout().as_slice().unwrap(),
            &shape,
        );
    }
    for (name, a) in [("fock", &t.fock), ("kmat", &t.kmat), ("kin", &t.kin)] {
        dump(
            &format!("{out}/{name}.bin"),
            a.as_standard_layout().as_slice().unwrap(),
            &[t.np(), t.np()],
        );
    }
    dump(&format!("{out}/eps.bin"), rhf.eps_r(), &[rhf.eps_r().len()]);
    dump(
        &format!("{out}/meta.bin"),
        &[nocc as f64, t.nmo as f64, t.ncabs as f64, rhf.energy, gamma],
        &[5],
    );
}
