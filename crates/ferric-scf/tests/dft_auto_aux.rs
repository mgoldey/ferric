//! `df_j_aux` / `df_k_aux` left unset next to a functional are exact J and K,
//! bit for bit the run that names `""` for both, on a global and a
//! range-separated hybrid. `with_ks_fits` names the fits of a Kohn-Sham
//! optimization, which move the energy.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

fn run_h2(xc: &str, jk: impl Fn(RhfConfig) -> RhfConfig) -> f64 {
    let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
    let bs = basis::bundled("sto-3g").unwrap();
    let prep = PreparedBasis::new(&mol, &bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = jk(RhfConfig::default()
        .with_xc(xc)
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8));
    let res = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg).unwrap();
    res.energy
}

#[test]
fn unset_fits_are_exact_for_every_functional() {
    use ferric_scf::options::AuxBasis;
    for xc in ["PBE", "B3LYP", "wB97X-V"] {
        let unset = run_h2(xc, |c| c);
        let off = run_h2(xc, |c| {
            c.with_df_j_aux(AuxBasis::Off).with_df_k_aux(AuxBasis::Off)
        });
        let fitted = run_h2(xc, RhfConfig::with_ks_fits);
        let named = run_h2(xc, |c| {
            c.with_df_j_aux(AuxBasis::default_jk())
                .with_df_k_aux(AuxBasis::default_jk())
        });
        eprintln!("{xc} H2/STO-3G: unset {unset:.10}, fitted {fitted:.10}");
        assert_eq!(unset.to_bits(), off.to_bits(), "{xc}");
        assert!((fitted - named).abs() < 1e-10, "{xc}: {fitted} {named}");
        assert!((fitted - unset).abs() > 1e-9, "{xc}: nothing was fitted");
    }
}
