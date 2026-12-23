//! Prints the MP2-F12 pair table (pair functional, conventional coupling, their sum) of an
//! RHF reference. A no-op unless `F12_PAIRS` is set. Environment: `F12_XYZ`, `F12_OBS`,
//! `F12_AUX` (bundled), `F12_GAMMA`, `F12_GEMINAL` (`slater` or `stg-6g`), `F12_FROZEN`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::f12_mp2::{
    build_tensors, coupling_parts, intermediates, pair_energies, F12Config, Geminal,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[test]
fn print_pair_table_when_asked() {
    if std::env::var("F12_PAIRS").is_err() {
        return;
    }
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is required"));
    let mol = Molecule::load_xyz(&var("F12_XYZ")).unwrap();
    let obs = basis::bundled(&var("F12_OBS")).unwrap();
    let aux = basis::bundled(&var("F12_AUX")).unwrap();
    let gamma: f64 = var("F12_GAMMA").parse().unwrap();
    let frozen: usize = std::env::var("F12_FROZEN").map_or(1, |v| v.parse().unwrap());
    let geminal = Geminal::parse(&std::env::var("F12_GEMINAL").unwrap_or("slater".into())).unwrap();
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
        geminal,
        frozen_core: frozen,
        ..Default::default()
    };
    let t = build_tensors(&mol, &obs, &aux, rhf.mos_r(), nocc, &cfg).unwrap();
    let eps = rhf.eps_r();
    let im = intermediates(&t, eps, gamma);
    let pf = pair_energies(&im, eps, gamma, nocc, frozen);
    let (c1, c2) = coupling_parts(&t, eps, gamma, nocc, frozen);
    let cp = &c1 + &c2;
    println!("pair  functional  coupling  total");
    let (mut sf, mut sc) = (0.0, 0.0);
    for m in frozen..nocc {
        for n in m..nocc {
            let (f, c) = if m == n {
                (pf[(m, n)], cp[(m, n)])
            } else {
                (pf[(m, n)] + pf[(n, m)], cp[(m, n)] + cp[(n, m)])
            };
            sf += f;
            sc += c;
            println!("{} {} {f:.9} {c:.9} {:.9}", m + 1, n + 1, f + c);
        }
    }
    println!("sum {sf:.10} {sc:.10} {:.10}", sf + sc);
}
