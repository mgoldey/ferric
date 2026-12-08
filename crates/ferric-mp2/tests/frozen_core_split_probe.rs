//! Probe (not a gate): RI-MP2 analytic gradient vs central FD of the same
//! frozen-core energy when `frozen_core` cuts the near-degenerate C 1s set
//! of an alkane. `#[ignore]`; run with `--ignored --nocapture`.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::gradient::rimp2_gradient_analytical;
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

fn energy(mol: &Molecule, fc: usize) -> f64 {
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let obs = PreparedBasis::new(mol, &obs_bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ferric_core::parallel::ParallelContext::default();
    let rhf = solve_rhf(
        &ctx,
        mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::gradient_reference(None),
    )
    .unwrap();
    assert!(rhf.converged);
    let dfbs = PreparedBasis::new(mol, &aux_bs).unwrap();
    let cfg = RiMp2Config {
        frozen_core: fc,
        ..Default::default()
    };
    ri_mp2(mol, &obs, &dfbs, op, &rhf, &cfg)
        .unwrap()
        .total_energy
}

fn probe(n: usize, fc: usize, coords: &[(usize, usize)]) {
    probe_steps(n, fc, coords, &[1e-2, 1e-3, 1e-4, 1e-5]);
}

fn probe_steps(n: usize, fc: usize, coords: &[(usize, usize)], steps: &[f64]) {
    let path = format!(
        "{}/../../testdata/molecules/alkane_{n}.xyz",
        env!("CARGO_MANIFEST_DIR")
    );
    let mol = Molecule::load_xyz(&path).unwrap();
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ferric_core::parallel::ParallelContext::default();
    let rhf = solve_rhf(
        &ctx,
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::gradient_reference(None),
    )
    .unwrap();
    let eps: Vec<String> = rhf.eps_alpha[..n + 1]
        .iter()
        .map(|e| format!("{e:.8}"))
        .collect();
    eprintln!("C{n} fc={fc}: core eps {eps:?}");
    if fc > 0 {
        eprintln!(
            "  split gap eps[{}]-eps[{}] = {:.3e}",
            fc,
            fc - 1,
            rhf.eps_alpha[fc] - rhf.eps_alpha[fc - 1]
        );
    }
    let cfg = RiMp2Config {
        frozen_core: fc,
        ..Default::default()
    };
    let g = rimp2_gradient_analytical(&mol, &obs, &dfbs, op, &bounds, &rhf, &cfg, None);
    let g = match g {
        Ok(g) => g,
        Err(e) => {
            eprintln!("  analytic gradient refused: {e}");
            return;
        }
    };
    let gmax = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    eprintln!("  analytic max|g| = {gmax:.4e}");
    for &(a, c) in coords {
        let mut line = format!("  g[{a},{c}] analytic {:+.6e} | FD", g[(a, c)]);
        for &h in steps {
            let mut mp = mol.clone();
            let mut mm = mol.clone();
            let bump = |m: &mut Molecule, d: f64| match c {
                0 => m.atoms[a].x += d,
                1 => m.atoms[a].y += d,
                _ => m.atoms[a].zpos += d,
            };
            bump(&mut mp, h);
            bump(&mut mm, -h);
            let fd = (energy(&mp, fc) - energy(&mm, fc)) / (2.0 * h);
            line += &format!(" h={h:.0e}: {fd:+.6e}");
        }
        eprintln!("{line}");
    }
}

#[test]
#[ignore]
fn frozen_core_split_probe_ethane() {
    let coords = [(0, 0), (0, 1), (0, 2), (2, 0)];
    probe(2, 2, &coords);
    probe(2, 1, &coords);
}

#[test]
#[ignore]
fn frozen_core_split_probe_propane() {
    let coords = [(0, 0), (0, 1), (1, 1)];
    probe(3, 3, &coords);
    probe(3, 1, &coords);
    probe(3, 2, &coords);
}

#[test]
#[ignore]
fn frozen_core_split_probe_octane() {
    probe_steps(8, 1, &[(0, 0), (3, 1)], &[1e-3, 1e-4, 1e-5, 1e-6]);
}
