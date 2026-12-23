//! Anchors of strict ADC(2) singlets (`ferric_cc::adc2`).
//!
//! # What is checked
//!
//! 1. The singles block `M11` equals the symmetrized singles block of the
//!    EOM-CCSD operator taken at `t1 = 0` and `t2` = the MP1 amplitudes,
//!    `½(A + Aᵀ)` (Hättig, Adv. Quantum Chem. 50, 37 (2005): ADC(2) is the
//!    symmetric part of the CC2 Jacobian at `t1 = 0`, and at `t1 = 0` the
//!    CC2 and EOM-CCSD singles-singles blocks are the same
//!    `⟨μ1|[H + [H, T2], τ_ν1]|HF⟩`). The EOM operator is a separate code,
//!    validated against PySCF EOM-CCSD, so this checks every `M11` term,
//!    its spin adaptation and its RI assembly (H2O / 6-31G, cc-pVDZ-RI).
//! 2. The folded Newton–Davidson roots equal the lowest eigenvalues of the
//!    whole symmetric singles+doubles matrix
//!    `[[M11, M21ᵀ G^½], [G^½ M21, D]]` built column by column and
//!    diagonalized by LAPACK, and the reported singles weights equal the
//!    dense eigenvectors' (H2O / 6-31G).
//! 3. PySCF's DF-ADC(2) singlets for H2O / cc-pVDZ with cc-pVDZ-RI
//!    (`pyscf/adc/test/test_radc/test_ee_df_H2O.py`, `test_ee_adc2`, PySCF
//!    commit 8de0083b, 2026-12-05): four roots and the DF-MP2 energy, same
//!    geometry, all electrons correlated, exact-integral RHF reference.
//!
//! # Bars
//!
//! * (1): both sides are sums of the same RI products in another order;
//!   bar 1e-10 Ha on every element.
//! * (2): the Newton stop is `|θ(ω) − ω| ≤ 1e-10` and the Davidson residual
//!   1e-8 (eigenvalue error ~1e-16/gap); bar 1e-8 Ha. Weights 1e-6.
//! * (3): PySCF asserts these values to 6 decimals (`assertAlmostEqual`,
//!   places = 6, i.e. |d| < 5e-7). The RHF references of two codes agree to
//!   ~1e-9 in orbital energies; bar 2e-6 Ha (0.05 meV) on ω and 1e-7 Ha on
//!   the MP2 energy.
//!
//! # Mutations (run by hand)
//!
//! * Drop the `K' Θ x` half of the second-order term: (1) fails (the block
//!   is no longer symmetric to ½(A+Aᵀ)), (3) fails by ~1e-2 Ha.
//! * Metric `G = 1` instead of `1 − ½P_ab`: (1) passes (it is a doubles
//!   term), (2) passes only if the dense side makes the same mistake (it
//!   builds `G^½` independently), (3) fails.

use ferric_cc::adc2::{adc2_plan, adc2_singlets, Adc2Config, Adc2Operator, Adc2Shape, Adc2Storage};
use ferric_cc::eom_ccsd::EomCcsdOperator;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ndarray::{Array1, Array2, Array4};
use ndarray_linalg::{Eigh, UPLO};

const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
/// PySCF test geometry: r = 0.957492 Å, ∠ = 104.468205°, O at the origin.
const WATER_PYSCF: &str =
    "3\nwater\nO 0.0 0.0 0.0\nH 0.0 -0.7569162649 0.5864031873\nH 0.0 0.7569162649 0.5864031873\n";

struct Case {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ScfResult,
}

fn case(xyz: &str, basis_name: &str, aux: &str) -> Case {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(rhf.converged);
    Case {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

fn operator(c: &Case) -> Adc2Operator {
    Adc2Operator::new(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        &c.rhf,
        0,
        Adc2Storage {
            max_space: 50,
            memory_budget_bytes: None,
        },
    )
    .unwrap()
}

/// Every product and the MP2 energy have the same bits at every band width of
/// one orbital block, agree to round-off between blocks, and the least budget is
/// that of a band of one orbital.
#[test]
fn the_band_width_moves_no_bit() {
    // Four waters 5 Å apart: 20 occupied orbitals, 32 virtuals, blocks of 8.
    let mut xyz = String::from("12\nfour waters\n");
    for k in 0..4 {
        for atom in WATER.lines().skip(2) {
            let f: Vec<&str> = atom.split_whitespace().collect();
            let x: f64 = f[1].parse::<f64>().unwrap() + 5.0 * k as f64;
            xyz += &format!("{} {x} {} {}\n", f[0], f[2], f[3]);
        }
    }
    let c = case(&xyz, "6-31g", "cc-pvdz-ri");
    let max_space = 4;
    let shape = Adc2Shape {
        no: 20,
        nv: 32,
        nbas: c.obs.nbasis(),
        naux: c.dfbs.nbasis(),
        max_space,
    };
    let run = |budget: usize| -> Vec<u64> {
        let at = Adc2Storage {
            max_space,
            memory_budget_bytes: Some(budget),
        };
        let op = Operator::coulomb();
        let opr = Adc2Operator::new(&c.mol, &c.obs, &c.dfbs, op, &c.rhf, 0, at).unwrap();
        assert_eq!(opr.sizes(), (shape.no, shape.nv));
        let x = Array1::from_shape_fn(20 * 32, |k| (0.7 * k as f64).sin());
        let (sigma, norm) = opr.apply_folded(x.view(), 0.1).unwrap();
        let m11 = opr.apply_m11(x.view()).unwrap();
        let scalars = [norm, opr.mp2_correlation_energy()];
        let all = sigma.iter().chain(&m11).chain(&scalars);
        all.map(|v| v.to_bits()).collect()
    };
    let ample = 1usize << 40;
    let plan = adc2_plan(shape, ample).unwrap();
    assert_eq!((plan.band, plan.block), (20, 8));
    let values = |bits: &[u64]| -> Vec<f64> { bits.iter().map(|&b| f64::from_bits(b)).collect() };
    let first = run(ample);
    // (block, its bits) and every band seen
    let mut per_block = vec![(8, first.clone())];
    let mut seen = vec![20];
    let mut worst = 0.0f64;
    let mut budget = 1usize << 30;
    let mut least = plan;
    while let Ok(plan) = adc2_plan(shape, budget) {
        least = plan.clone();
        if !seen.contains(&plan.band) {
            seen.push(plan.band);
            let got = run(budget);
            match per_block.iter().find(|(b, _)| *b == plan.block) {
                Some((b, want)) => assert!(&got == want, "band {} in blocks of {b}", plan.band),
                None => {
                    for (x, y) in values(&got).iter().zip(values(&first)) {
                        worst = worst.max((x - y).abs());
                    }
                    per_block.push((plan.block, got));
                }
            }
        }
        budget -= budget / 50;
    }
    assert!(seen.contains(&8), "no band of one block: {seen:?}");
    let blocks: Vec<usize> = per_block.iter().map(|(b, _)| *b).collect();
    eprintln!("ADC(2) bands {seen:?}, blocks {blocks:?}: at most {worst:.1e} between blocks");
    assert_eq!(blocks, [8, 4, 2, 1]);
    assert_eq!((least.band, least.block), (1, 1), "{least:?}");
    assert!(worst < 1e-12, "{worst:e} between orbital blocks");
}

/// A block of vectors has the same bits with `Θ` in memory, on disk and rebuilt
/// at one orbital block, agrees with its columns one by one, and reads a stored
/// `Θ` once for `naux / 3 = 28` vectors, a band per call. Catches: a pass per vector (30 times
/// the reads), a group or a panel that follows the tier.
#[test]
fn a_block_of_vectors_reads_theta_once_and_has_one_result_on_every_tier() {
    use ferric_tensors::store::{trace::record_io, Tier};
    let c = case(WATER, "6-31g", "cc-pvdz-ri");
    let (no, nv) = operator(&c).sizes();
    let shape = Adc2Shape {
        no,
        nv,
        nbas: c.obs.nbasis(),
        naux: c.dfbs.nbasis(),
        max_space: 50,
    };
    let n = 30;
    assert!((n / 2..n).contains(&(shape.naux / 3)), "not two passes");
    let x = Array2::from_shape_fn((no * nv, n), |(k, j)| ((3 * k + 7 * j) as f64).sin());
    let bits = |x: &Array2<f64>| -> Vec<u64> { x.iter().map(|x| x.to_bits()).collect() };
    let run = |budget: usize| {
        record_io(|| {
            let storage = Adc2Storage {
                max_space: 50,
                memory_budget_bytes: Some(budget),
            };
            let op = Operator::coulomb();
            let opr = Adc2Operator::new(&c.mol, &c.obs, &c.dfbs, op, &c.rhf, 0, storage).unwrap();
            let m11 = opr.apply_m11_block(x.view()).unwrap();
            (m11, opr.apply_folded_block(x.view(), 0.3).unwrap())
        })
    };
    // Every (tier, band) the budget can choose.
    let mut plans: Vec<(Tier, usize, usize)> = Vec::new();
    let mut results = Vec::new();
    let mut budget = 1usize << 30;
    while let Ok(plan) = adc2_plan(shape, budget) {
        let at = (plan.theta, plan.band, plan.block);
        if !plans.contains(&at) {
            plans.push(at);
            let (got, files) = run(budget);
            if plan.theta == Tier::Disk {
                let bands = no.div_ceil(plan.band) as u64;
                let theta = files.iter().find(|f| f.what.starts_with("theta"));
                let calls = theta.expect("theta on disk").calls;
                // two products of two passes each
                assert_eq!((calls.writes, calls.reads), (bands, 4 * bands), "{at:?}");
            }
            results.push((bits(&got.0), bits(&got.1), got));
        }
        budget -= budget / 50;
    }
    assert!(plans.iter().any(|p| p.0 == Tier::Disk), "{plans:?}");
    let mut compared = 0;
    for (k, (r, at)) in results.iter().zip(&plans).enumerate() {
        let Some(first) = plans[..k].iter().position(|p| p.2 == at.2) else {
            continue;
        };
        compared += usize::from(plans[first].0 != at.0);
        let same = r.0 == results[first].0 && r.1 == results[first].1;
        assert!(same, "{at:?} and {:?}", plans[first]);
    }
    assert!(compared > 0, "no two tiers at one block: {plans:?}");
    let (m11, folded) = &results[0].2;
    let opr = operator(&c);
    let bar = |x: &Array2<f64>| 1e-12 * x.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    for (k, col) in x.columns().into_iter().enumerate() {
        let off = &opr.apply_m11(col).unwrap() - &m11.column(k);
        assert!(off.iter().all(|d| d.abs() < bar(m11)), "column {k}");
        let off = &opr.apply_folded(col, 0.3).unwrap().0 - &folded.column(k);
        assert!(off.iter().all(|d| d.abs() < bar(folded)), "column {k}");
    }
}

/// `M11` as a dense matrix, one product per column.
fn dense_m11(opr: &Adc2Operator) -> Array2<f64> {
    let (no, nv) = opr.sizes();
    let n = no * nv;
    let mut m = Array2::<f64>::zeros((n, n));
    let mut e = Array1::<f64>::zeros(n);
    for k in 0..n {
        e[k] = 1.0;
        m.column_mut(k).assign(&opr.apply_m11(e.view()).unwrap());
        e[k] = 0.0;
    }
    m
}

#[test]
fn m11_is_the_symmetrized_eom_singles_block_at_mp1_amplitudes() {
    let c = case(WATER, "6-31g", "cc-pvdz-ri");
    let opr = operator(&c);
    let (no, nv) = opr.sizes();
    let t2: Array4<f64> = opr.mp1_amplitudes().unwrap();
    let t1 = Array2::<f64>::zeros((no, nv));
    let eom = EomCcsdOperator::new(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        &c.rhf,
        &t1,
        &t2,
        0,
        5,
        None,
        None,
    )
    .unwrap();
    let a = eom.singles_block().unwrap();
    let sym = (&a + &a.t()) * 0.5;
    let m = dense_m11(&opr);
    let asym = (&m - &m.t()).iter().fold(0.0f64, |x, y| x.max(y.abs()));
    let worst = (&m - &sym).iter().fold(0.0f64, |x, y| x.max(y.abs()));
    let eom_asym = (&a - &a.t()).iter().fold(0.0f64, |x, y| x.max(y.abs()));
    println!("M11 asym {asym:.2e}; |M11 - (A+A^T)/2| = {worst:.2e}; EOM A asym {eom_asym:.2e}");
    assert!(asym < 1e-12, "M11 is not symmetric: {asym:e}");
    assert!(
        eom_asym > 1e-6,
        "the EOM block should be non-symmetric at t2 != 0 (else the check is vacuous)"
    );
    assert!(worst < 1e-10, "M11 vs symmetrized EOM block: {worst:e}");
}

/// `G^½` on αβ doubles: `√½` on the `a↔b`-symmetric part, `√(3/2)` on the
/// antisymmetric part.
fn g_half(no: usize, nv: usize) -> Array2<f64> {
    let n = no * no * nv * nv;
    let idx = |i: usize, j: usize, a: usize, b: usize| ((i * no + j) * nv + a) * nv + b;
    let (p, m) = (0.5f64.sqrt(), 1.5f64.sqrt());
    let mut g = Array2::<f64>::zeros((n, n));
    for i in 0..no {
        for j in 0..no {
            for a in 0..nv {
                for b in 0..nv {
                    let r = idx(i, j, a, b);
                    if a == b {
                        g[[r, r]] = p;
                    } else {
                        g[[r, r]] += 0.5 * (p + m);
                        g[[r, idx(i, j, b, a)]] += 0.5 * (p - m);
                    }
                }
            }
        }
    }
    g
}

#[test]
fn folded_roots_equal_the_dense_singles_doubles_matrix() {
    let c = case(WATER, "6-31g", "cc-pvdz-ri");
    let opr = operator(&c);
    let (no, nv) = opr.sizes();
    let nov = no * nv;
    let nd = no * no * nv * nv;
    let m11 = dense_m11(&opr);
    let mut m21 = Array2::<f64>::zeros((nd, nov));
    let mut e = Array1::<f64>::zeros(nov);
    for k in 0..nov {
        e[k] = 1.0;
        m21.column_mut(k).assign(&opr.apply_m21(e.view()).unwrap());
        e[k] = 0.0;
    }
    let c21 = g_half(no, nv).dot(&m21);
    let n = nov + nd;
    let mut full = Array2::<f64>::zeros((n, n));
    full.slice_mut(ndarray::s![..nov, ..nov]).assign(&m11);
    full.slice_mut(ndarray::s![nov.., ..nov]).assign(&c21);
    full.slice_mut(ndarray::s![..nov, nov..]).assign(&c21.t());
    let d = opr.doubles_diagonal();
    for k in 0..nd {
        full[[nov + k, nov + k]] = d[k];
    }
    let (vals, vecs) = full.eigh(UPLO::Lower).unwrap();

    let n_roots = 5;
    let cfg = Adc2Config {
        n_roots,
        conv_tol: 1e-8,
        omega_tol: 1e-10,
        ..Default::default()
    };
    let res = adc2_singlets(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        &c.rhf,
        0,
        &cfg,
    )
    .unwrap();
    assert!(
        vals[n_roots - 1] < d.iter().cloned().fold(f64::INFINITY, f64::min),
        "the compared roots must lie below every doubles energy"
    );
    for k in 0..n_roots {
        let w_dense = vals[k];
        let x = vecs.column(k);
        let weight = x
            .slice(ndarray::s![..nov])
            .iter()
            .map(|v| v * v)
            .sum::<f64>();
        println!(
            "root {k}: folded {:.12} dense {w_dense:.12} |d| = {:.2e}; weight {:.8} vs {weight:.8}; \
             newton {}",
            res.excitation_energies[k],
            (res.excitation_energies[k] - w_dense).abs(),
            res.singles_weight[k],
            res.newton_iterations[k]
        );
        assert!(
            (res.excitation_energies[k] - w_dense).abs() < 1e-8,
            "root {k}: folded {} vs dense {w_dense}",
            res.excitation_energies[k]
        );
        assert!(
            (res.singles_weight[k] - weight).abs() < 1e-6,
            "root {k}: singles weight {} vs dense {weight}",
            res.singles_weight[k]
        );
        let s = &res.singles[k];
        let norm2 = 2.0 * s.iter().map(|v| v * v).sum::<f64>();
        assert!((norm2 - res.singles_weight[k]).abs() < 1e-10);
    }
}

#[test]
fn pyscf_df_adc2_water_cc_pvdz() {
    // pyscf/adc/test/test_radc/test_ee_df_H2O.py::test_ee_adc2.
    const PYSCF_E_MP2: f64 = -0.20397003815111225;
    const PYSCF_OMEGA: [f64; 4] = [0.2964652641, 0.3721878388, 0.3931892768, 0.4706609107];
    let c = case(WATER_PYSCF, "cc-pvdz", "cc-pvdz-ri");
    let cfg = Adc2Config {
        n_roots: 4,
        conv_tol: 1e-7,
        omega_tol: 1e-9,
        ..Default::default()
    };
    let res = adc2_singlets(
        &c.mol,
        &c.obs,
        &c.dfbs,
        Operator::coulomb(),
        &c.rhf,
        0,
        &cfg,
    )
    .unwrap();
    println!(
        "E_MP2 {:.12} (PySCF {PYSCF_E_MP2:.12}) |d| = {:.2e}",
        res.mp2_correlation_energy,
        (res.mp2_correlation_energy - PYSCF_E_MP2).abs()
    );
    assert!((res.mp2_correlation_energy - PYSCF_E_MP2).abs() < 1e-7);
    for (k, &w) in PYSCF_OMEGA.iter().enumerate() {
        let ours = res.excitation_energies[k];
        println!(
            "root {k}: ferric {ours:.10} PySCF {w:.10} |d| = {:.2e} Ha; singles weight {:.4}; \
             newton {}",
            (ours - w).abs(),
            res.singles_weight[k],
            res.newton_iterations[k]
        );
        assert!((ours - w).abs() < 2e-6, "root {k}: {ours} vs PySCF {w}");
    }
}
