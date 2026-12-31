//! Anchors of closed-shell RI-CC2 (`ferric_cc::cc2`).
//!
//! # What is checked
//!
//! 1. Psi4 1.11 CC2 correlation energies on exact integrals (`scf_type pk`,
//!    `energy('cc2')`; the script is quoted at [`PSI4`]): neutral, anion, a
//!    triple bond, with and without a frozen core. ferric fits the integrals
//!    of the correlation step, so the two differ by the fitting error, which
//!    def2-QZVPP-RIFIT keeps small.
//! 2. The converged amplitudes solve the CC2 singles equation written with
//!    dense T1-dressed four-index integrals, the form in the papers, and the
//!    energy is that form's. Both sides use the same RI factors, so the bar is
//!    the solver's, not the fitting error.
//! 3. A budget that moves the AO tensor out of memory does not change the energy.
//! 4. A UHF reference is refused.

use ferric_cc::cc2::{cc2_memory_plan, cc2_on, Cc2Shape};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_mo::mo_transform::DressedRi;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::{PreparedSystem, ScfResult};
use ndarray::{concatenate, s, Array2, Array4, Axis};

const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
const H2: &str = "2\nH2\nH 0 0 0\nH 0 0 0.74\n";
const OH: &str = "2\nOH-\nO 0 0 0\nH 0 0 0.97\n";
const N2: &str = "2\nN2\nN 0 0 0\nN 0 0 1.10\n";
const AUX: &str = "def2-qzvpp-rifit";

/// `(xyz, charge, basis, frozen core, E_HF, E_CC2)`: Psi4 1.11 with
/// `basis <basis>, scf_type pk, e_convergence 1e-11, d_convergence 1e-9,
/// r_convergence 1e-9, freeze_core <fc>`, geometry in angstrom, symmetry c1.
const PSI4: [(&str, i32, &str, usize, f64, f64); 4] = [
    (WATER, 0, "cc-pvdz", 0, -76.0267679974, -76.2316657101),
    (WATER, 0, "cc-pvdz", 1, -76.0267679974, -76.2293255969),
    (OH, -1, "cc-pvdz", 0, -75.3308164838, -75.5284239447),
    (N2, 0, "cc-pvdz", 2, -108.9537962408, -109.2658874512),
];

fn system(xyz: &str, charge: i32, basis_name: &str) -> (PreparedSystem, ScfResult) {
    let mol = Molecule::parse_xyz(xyz, charge, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, sys.basis()).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, sys.mol(), sys.basis(), op, &bounds, &cfg).unwrap();
    assert!(rhf.converged);
    (sys, rhf)
}

fn config(frozen_core: usize) -> CcConfig {
    CcConfig {
        frozen_core,
        ..Default::default()
    }
}

#[test]
fn energies_match_psi4_to_the_fitting_error() {
    for (xyz, charge, name, frozen, e_hf, e_cc2) in PSI4 {
        let (sys, rhf) = system(xyz, charge, name);
        let aux = sys.prepare_aux(&basis::bundled(AUX).unwrap()).unwrap();
        let r = cc2_on(&aux, &rhf, &config(frozen)).unwrap();
        let (dhf, dcc) = (rhf.energy - e_hf, r.correlation_energy - (e_cc2 - e_hf));
        println!("{name} fc {frozen}: HF {dhf:+.1e}, CC2 correlation {dcc:+.2e} Ha");
        assert!(dhf.abs() < 1e-8, "HF differs by {dhf:.1e}");
        assert!(dcc.abs() < 2e-5, "CC2 correlation differs by {dcc:.1e}");
    }
}

/// `(energy, largest singles residual)` of the four-index form at `t1`.
fn four_index(ri: &DressedRi, rhf: &ScfResult, no: usize, t1: &Array2<f64>) -> (f64, f64) {
    let c = rhf.mos_r();
    let n = c.ncols();
    let nv = n - no;
    let eps = rhf.eps_r();
    let (co, cv) = (c.slice(s![.., ..no]), c.slice(s![.., no..]));
    let x = concatenate![Axis(1), co, &cv - &co.dot(t1)];
    let y = concatenate![Axis(1), &co + &cv.dot(&t1.t()), cv];
    let four = |l: &Array2<f64>, r: &Array2<f64>| -> Array4<f64> {
        let b = ri.block(l, r).unwrap();
        let naux = b.shape()[0];
        let b = b.into_shape_with_order((naux, n * n)).unwrap();
        b.t().dot(&b).into_shape_with_order((n, n, n, n)).unwrap()
    };
    let g0 = four(&c.to_owned(), &c.to_owned());
    let g = four(&x, &y);
    // h in the MO basis from the canonical Fock matrix of these integrals.
    let fock = |g: &Array4<f64>, h: &Array2<f64>| {
        Array2::from_shape_fn((n, n), |(p, q)| {
            h[[p, q]]
                + (0..no)
                    .map(|k| 2.0 * g[[p, q, k, k]] - g[[p, k, k, q]])
                    .sum::<f64>()
        })
    };
    let zero = Array2::zeros((n, n));
    let h0 = Array2::from_diag(&ndarray::aview1(eps)) - fock(&g0, &zero);
    let mut xm = Array2::<f64>::eye(n);
    let mut ym = Array2::<f64>::eye(n);
    xm.slice_mut(s![..no, no..]).assign(&-t1);
    ym.slice_mut(s![no.., ..no]).assign(&t1.t());
    let f = fock(&g, &xm.t().dot(&h0).dot(&ym));
    let t = |i: usize, a: usize, j: usize, b: usize| {
        g[[no + a, i, no + b, j]] / (eps[i] + eps[j] - eps[no + a] - eps[no + b])
    };
    let u = |i, a, j, b| 2.0 * t(i, a, j, b) - t(i, b, j, a);
    let (mut energy, mut worst) = (0.0, 0.0_f64);
    for i in 0..no {
        for a in 0..nv {
            let mut omega = f[[no + a, i]];
            for k in 0..no {
                for c in 0..nv {
                    omega += u(i, a, k, c) * f[[k, no + c]];
                    let tau = t(i, a, k, c) + t1[[i, a]] * t1[[k, c]];
                    energy += tau * (2.0 * g0[[i, no + a, k, no + c]] - g0[[i, no + c, k, no + a]]);
                    for d in 0..nv {
                        omega += u(i, c, k, d) * g[[k, no + d, no + a, no + c]];
                    }
                    for l in 0..no {
                        omega -= u(k, a, l, c) * g[[k, i, l, no + c]];
                    }
                }
            }
            worst = worst.max(omega.abs());
        }
    }
    (energy, worst)
}

#[test]
fn converged_amplitudes_solve_the_four_index_equations() {
    let (sys, rhf) = system(WATER, 0, "6-31g");
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let r = cc2_on(&aux, &rhf, &config(0)).unwrap();
    let ri = DressedRi::new(sys.op(), sys.basis(), aux.basis()).unwrap();
    let (energy, residual) = four_index(&ri, &rhf, r.t1.nrows(), &r.t1);
    println!(
        "energy differs by {:.1e}, residual {residual:.1e}",
        energy - r.correlation_energy
    );
    assert!((energy - r.correlation_energy).abs() < 1e-11);
    assert!(residual < 1e-7);
    // The check sees the amplitudes: zero singles leave a residual.
    let (_, at_zero) = four_index(&ri, &rhf, r.t1.nrows(), &Array2::zeros(r.t1.dim()));
    assert!(at_zero > 1e-3, "{at_zero:.1e}");
    let tight = CcConfig {
        energy_conv: 1e-14,
        ..config(0)
    };
    let again = cc2_on(&aux, &rhf, &tight).unwrap();
    assert!((again.correlation_energy - r.correlation_energy).abs() < 1e-9);
}

#[test]
fn a_tight_budget_gives_the_same_energy() {
    let (sys, rhf) = system(WATER, 0, "cc-pvdz");
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let ample = cc2_on(&aux, &rhf, &config(0)).unwrap();
    let shape = Cc2Shape {
        no: 5,
        nv: 19,
        nbas: 24,
        naux: aux.basis().nbasis(),
    };
    let dense = cc2_memory_plan(shape, 5, usize::MAX).peak_bytes();
    let at = |bytes: usize| {
        let cfg = CcConfig {
            memory_budget_bytes: Some(bytes),
            ..config(0)
        };
        cc2_on(&aux, &rhf, &cfg)
    };
    // Below the dense plan the AO tensor leaves memory.
    let tight = at(dense * 9 / 10).unwrap();
    let d = tight.correlation_energy - ample.correlation_energy;
    assert!(d.abs() < 1e-12, "{d:.1e}");
    assert!(at(dense / 20).is_err());
}

#[test]
fn singles_lower_the_energy_below_mp2() {
    let (sys, rhf) = system(H2, 0, "sto-3g");
    let aux = sys.prepare_aux(&basis::bundled(AUX).unwrap()).unwrap();
    let r = cc2_on(&aux, &rhf, &config(0)).unwrap();
    // Brillouin and symmetry: minimal-basis H2 has no singles at all.
    assert!(r.t1.iter().all(|t| t.abs() < 1e-10));
    assert!((r.correlation_energy - r.mp2_correlation_energy).abs() < 1e-14);
    let (sys, rhf) = system(WATER, 0, "6-31g");
    let aux = sys.prepare_aux(&basis::bundled(AUX).unwrap()).unwrap();
    let r = cc2_on(&aux, &rhf, &config(0)).unwrap();
    assert!(r.correlation_energy < r.mp2_correlation_energy - 1e-4);
}

#[test]
fn an_open_shell_reference_is_refused() {
    let mol = Molecule::parse_xyz("1\nH\nH 0 0 0\n", 0, 2).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, sys.basis()).unwrap();
    let uhf = ferric_scf::uhf::solve_uhf(
        &ParallelContext::default(),
        sys.mol(),
        sys.basis(),
        &bounds,
        &ferric_scf::uhf::UhfConfig::default(),
    )
    .unwrap();
    let aux = sys.prepare_aux(&basis::bundled(AUX).unwrap()).unwrap();
    let e = cc2_on(&aux, &uhf, &config(0)).unwrap_err();
    assert!(e.to_string().contains("closed-shell"), "{e}");
}
