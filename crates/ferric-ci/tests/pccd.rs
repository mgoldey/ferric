//! pCCD / oo-pCCD (`ferric_ci::pccd`) proofs. Fast tier; the N2 / H10 runs
//! are in `validation_pccd.rs` (`--run-ignored only`).
//!
//! Every closed form in the module is checked against something that does not
//! share its algebra:
//!
//! 1. The DOCI matrix from `J, K` against ferric's own Slater-Condon
//!    `general_element` on the seniority-zero determinants.
//! 2. The amplitude residual against `<Phi_i^a| H e^T |0> - E <Phi_i^a| e^T |0>`
//!    evaluated by explicit linear algebra in the C(n, N/2) pair-configuration
//!    space, at random amplitudes and at random (non-canonical) orbitals.
//! 3. The Jacobian against central differences of the residual, and the Lambda
//!    equations as `dL/dt = 0` by central differences of the explicit Lagrangian.
//! 4. The RDMs three ways: as `dL/d(integral)` by central differences, as the
//!    left-right expectation values `<0|(1+Lambda) e^{-T} X e^{T}|0>` in the
//!    configuration space, and by their traces (`sum gamma = N`,
//!    `sum Gamma_ppqq = N (N-1)`), at random `t` AND `lambda` (not converged).
//! 5. The orbital gradient against a central difference of the energy in
//!    `kappa` with the amplitudes re-solved, for pCCD and DOCI.
//! 6. Two-electron systems: one pair is exactly DOCI at ANY orbitals
//!    (`exp(T) = 1 + T`), DOCI is FCI when the orbitals are natural orbitals
//!    (Loewdin-Shull), so oo-pCCD = FCI; H2/STO-3G is also FCI at RHF by
//!    symmetry; HeH+/STO-3G is NOT (its RHF pCCD misses FCI, printed).
//! 7. Negative controls: each [`Mutation`] must be caught by the test that
//!    guards that piece (asserted below).
//!
//! # Mutation record
//!
//! Each row is a `Mutation` variant the tests below assert is caught
//! (`max deviation > bar`); the deviations are printed with `--nocapture`.
//!
//! | mutation                               | caught by                       |
//! |----------------------------------------|---------------------------------|
//! | drop quadratic `K_jb t_ib t_ja`        | residual vs configuration space |
//! | flip sign of `K_ab t_ib`               | residual vs configuration space |
//! | double the `t_ia S_ia` term            | residual vs configuration space |
//! | drop `-2K` of `Delta_ia`               | residual vs configuration space |
//! | RDM `dK_ia` without cross term         | RDM vs left-right expectation   |
//! | gradient without the `K` block         | gradient vs finite difference   |
//! | gradient `2F_tp` not `2(F_tp-F_pt)`    | gradient vs finite difference   |
//! | gradient missing the factor 2          | gradient vs finite difference   |

mod pccd_common;

use ferric_ci::integrals::ActiveSpaceIntegrals;
use ferric_ci::pccd::{
    doci_hamiltonian, doci_solve, evaluate, jacobian, lagrangian, optimize_orbitals,
    orbital_gradient_mutated, pccd_energy, pccd_rdm, pccd_rdm_mutated, reference_energy, residual,
    residual_mutated, rotate, solve_amplitudes, solve_lambda, transform, Mutation, OoConfig,
    PairInts, PairMethod,
};
use ferric_ci::strings::enumerate_strings;
use ferric_ci::{run_cas_ci_on_integrals, CasCiConfig};
use ndarray::{Array1, Array2};
use pccd_common::*;

fn random_t(no: usize, nv: usize, scale: f64, seed: u64) -> Array2<f64> {
    let mut g = Lcg(seed);
    Array2::from_shape_fn((no, nv), |_| scale * g.next())
}

/// RHF orbitals rotated by a random `kappa` so no integral is special.
fn rotated(sys: &System, scale: f64, seed: u64) -> Array2<f64> {
    let n = sys.rhf.mos_r().ncols();
    let mut g = Lcg(seed);
    let kappa: Vec<f64> = (0..n * (n - 1) / 2).map(|_| scale * g.next()).collect();
    rotate(sys.rhf.mos_r(), &kappa)
}

fn fci_on(ints: ActiveSpaceIntegrals, no: usize) -> f64 {
    let n = ints.n_active;
    let r = run_cas_ci_on_integrals(
        ints,
        &CasCiConfig {
            n_active: n,
            n_elec_active: (no, no),
            active_start: 0,
            conv_thresh: 1e-11,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r.converged);
    r.e_total
}

// ---------------------------------------------------------------- 0
#[test]
fn transform_matches_naive_four_index_transform() {
    let sys = system(&h_chain(4, 1.1), 0, "sto-3g");
    let c = rotated(&sys, 0.4, 3);
    let (pi, blocks) = transform(&sys.ao, &c);
    let full = mo_integrals(&sys.ao, &c);
    let n = c.ncols();
    let mut worst = 0.0f64;
    for p in 0..n {
        worst = worst.max((pi.h[p] - full.h[(p, p)]).abs());
        for q in 0..n {
            worst = worst.max((pi.j[(p, q)] - full.g(p, p, q, q)).abs());
            worst = worst.max((pi.k[(p, q)] - full.g(p, q, p, q)).abs());
            worst = worst.max((blocks.h_mo[(p, q)] - full.h[(p, q)]).abs());
            for u in 0..n {
                worst = worst.max((blocks.a[(p * n + q) * n + u] - full.g(p, q, u, u)).abs());
                worst = worst.max((blocks.b[(p * n + q) * n + u] - full.g(p, u, q, u)).abs());
            }
        }
    }
    eprintln!("transform vs naive: max dev {worst:.2e}");
    assert!(worst < 1e-12, "{worst}");
}

// ---------------------------------------------------------------- 1
#[test]
fn doci_matrix_equals_slater_condon_on_seniority_zero_determinants() {
    for (n_h, r) in [(4usize, 1.0), (6, 1.4)] {
        let sys = system(&h_chain(n_h, r), 0, "sto-3g");
        let c = rotated(&sys, 0.5, 11 + n_h as u64);
        let (pi, _) = transform(&sys.ao, &c);
        let (configs, h) = doci_hamiltonian(&pi, sys.no);
        let (configs_o, h_o) = doci_oracle(&mo_integrals(&sys.ao, &c), sys.no);
        assert_eq!(configs, configs_o);
        let dev = (&h - &h_o).iter().fold(0.0f64, |m, x| m.max(x.abs()));
        eprintln!("H{n_h}: DOCI matrix vs Slater-Condon, max dev {dev:.2e}");
        assert!(dev < 1e-11, "H{n_h}: {dev}");
        // The reference determinant is the RHF-like determinant of these orbitals.
        assert!((h[(0, 0)] - reference_energy(&pi, sys.no)).abs() < 1e-12);
    }
}

// ---------------------------------------------------------------- 2
#[test]
fn residual_equals_configuration_space_projection() {
    let mut worst_all = 0.0f64;
    for (n_h, r, seed) in [(4usize, 1.2, 5u64), (6, 1.6, 6), (8, 1.0, 7)] {
        let sys = system(&h_chain(n_h, r), 0, "sto-3g");
        let no = sys.no;
        let nv = n_h - no;
        let c = rotated(&sys, 0.4, seed);
        let (pi, _) = transform(&sys.ao, &c);
        let (configs, h) = doci_oracle(&mo_integrals(&sys.ao, &c), no);
        let t = random_t(no, nv, 0.3, 100 + seed);
        // psi = exp(T)|0>, then R_ia = (H psi)[Phi_i^a] - E psi[Phi_i^a].
        let tm = t_matrix(&configs, no, &t);
        let mut v0 = Array1::<f64>::zeros(configs.len());
        let ref_mask = (1u64 << no) - 1;
        let idx = |s: u64| configs.iter().position(|&x| x == s).unwrap();
        v0[idx(ref_mask)] = 1.0;
        let psi = exp_apply(&tm, &v0);
        let hpsi = h.dot(&psi);
        let e = hpsi[idx(ref_mask)];
        assert!((e - pccd_energy(&pi, no, &t)).abs() < 1e-11, "energy");
        let lib = residual(&pi, no, &t);
        let mut worst = 0.0f64;
        for i in 0..no {
            for a in 0..nv {
                let s = (ref_mask & !(1u64 << i)) | (1u64 << (no + a));
                let oracle = hpsi[idx(s)] - e * psi[idx(s)];
                worst = worst.max((oracle - lib[(i, a)]).abs());
            }
        }
        eprintln!(
            "H{n_h} no={no}: residual vs config-space projection, max dev {worst:.2e} \
             (max |R| {:.2e})",
            maxabs(lib.iter())
        );
        assert!(worst < 1e-11, "H{n_h}: {worst}");
        worst_all = worst_all.max(worst);

        // Negative controls: each bug must move the residual far above the bar.
        for mu in [
            Mutation::DropQuadratic,
            Mutation::FlipHopping,
            Mutation::DoubleDisconnected,
            Mutation::DropExchangeInDelta,
        ] {
            let bad = residual_mutated(&pi, no, &t, mu);
            let dev = (&bad - &lib).iter().fold(0.0f64, |m, x| m.max(x.abs()));
            eprintln!("  mutation {mu:?}: residual moves by {dev:.2e}");
            assert!(dev > 1e-5, "{mu:?} would not be caught: {dev}");
        }
    }
    assert!(worst_all < 1e-11);
}

// ---------------------------------------------------------------- 3
#[test]
fn jacobian_and_lambda_equations() {
    let sys = system(&h_chain(6, 1.5), 0, "sto-3g");
    let no = sys.no;
    let nv = 6 - no;
    let c = rotated(&sys, 0.3, 21);
    let (pi, _) = transform(&sys.ao, &c);
    let t = random_t(no, nv, 0.2, 9);
    let jac = jacobian(&pi, no, &t);
    let h = 1e-6;
    let mut worst = 0.0f64;
    for j in 0..no {
        for b in 0..nv {
            let (mut tp, mut tm) = (t.clone(), t.clone());
            tp[(j, b)] += h;
            tm[(j, b)] -= h;
            let fd = (residual(&pi, no, &tp) - residual(&pi, no, &tm)) / (2.0 * h);
            for i in 0..no {
                for a in 0..nv {
                    worst = worst.max((fd[(i, a)] - jac[(i * nv + a, j * nv + b)]).abs());
                }
            }
        }
    }
    eprintln!("Jacobian vs central difference of R: max dev {worst:.2e}");
    assert!(worst < 1e-8, "{worst}");

    // Solve, then dL/dt must vanish at (t, lambda) by central differences.
    let amp = solve_amplitudes(&pi, no, None, 1e-12, 100).unwrap();
    assert!(amp.residual < 1e-12);
    let lam = solve_lambda(&pi, no, &amp.t).unwrap();
    let mut worst = 0.0f64;
    for j in 0..no {
        for b in 0..nv {
            let (mut tp, mut tm) = (amp.t.clone(), amp.t.clone());
            tp[(j, b)] += h;
            tm[(j, b)] -= h;
            let d = (lagrangian(&pi, no, &tp, &lam) - lagrangian(&pi, no, &tm, &lam)) / (2.0 * h);
            worst = worst.max(d.abs());
        }
    }
    eprintln!("dL/dt at the Lambda solution: max {worst:.2e}");
    assert!(worst < 1e-8, "{worst}");
    // ... and not at a perturbed lambda (the check can fail).
    let mut lam_bad = lam.clone();
    lam_bad[(0, 0)] += 0.05;
    let (mut tp, mut tm) = (amp.t.clone(), amp.t.clone());
    tp[(0, 0)] += h;
    tm[(0, 0)] -= h;
    let d = (lagrangian(&pi, no, &tp, &lam_bad) - lagrangian(&pi, no, &tm, &lam_bad)) / (2.0 * h);
    assert!(d.abs() > 1e-4, "{d}");
}

// ---------------------------------------------------------------- 4
/// `<0|(1+Lambda) e^{-T} X e^{T}|0>` pieces in the configuration space.
struct LeftRight {
    configs: Vec<u64>,
    left: Array1<f64>,
    right: Array1<f64>,
}

fn left_right(no: usize, n: usize, t: &Array2<f64>, lam: &Array2<f64>) -> LeftRight {
    let configs = enumerate_strings(n, no);
    let idx = |s: u64| configs.iter().position(|&x| x == s).unwrap();
    let tm = t_matrix(&configs, no, t);
    let ref_mask = (1u64 << no) - 1;
    let mut v0 = Array1::<f64>::zeros(configs.len());
    v0[idx(ref_mask)] = 1.0;
    let right = exp_apply(&tm, &v0);
    // bra = <0| + sum lambda_ia <Phi_i^a| ; left = bra e^{-T}
    let mut bra = v0.clone();
    for i in 0..no {
        for a in 0..n - no {
            bra[idx((ref_mask & !(1u64 << i)) | (1u64 << (no + a)))] = lam[(i, a)];
        }
    }
    let neg_t_t = (-&tm).t().to_owned();
    let left = exp_apply(&neg_t_t, &bra);
    LeftRight {
        configs,
        left,
        right,
    }
}

impl LeftRight {
    fn n_p(&self, p: usize) -> f64 {
        self.configs
            .iter()
            .enumerate()
            .filter(|(_, &s)| s >> p & 1 == 1)
            .map(|(x, _)| self.left[x] * self.right[x])
            .sum()
    }
    fn n_pq(&self, p: usize, q: usize) -> f64 {
        self.configs
            .iter()
            .enumerate()
            .filter(|(_, &s)| s >> p & 1 == 1 && s >> q & 1 == 1)
            .map(|(x, _)| self.left[x] * self.right[x])
            .sum()
    }
    /// `<P_p^+ P_q>`: the pair moves q -> p.
    fn hop(&self, p: usize, q: usize) -> f64 {
        let idx: std::collections::HashMap<u64, usize> = self
            .configs
            .iter()
            .enumerate()
            .map(|(i, &s)| (s, i))
            .collect();
        let mut v = 0.0;
        for (x, &s) in self.configs.iter().enumerate() {
            if s >> q & 1 == 1 && s >> p & 1 == 0 {
                let s2 = (s & !(1u64 << q)) | (1u64 << p);
                v += self.left[idx[&s2]] * self.right[x];
            }
        }
        v
    }
}

#[test]
fn rdms_are_lagrangian_derivatives_and_left_right_expectations() {
    for (n_h, r, seed) in [(6usize, 1.5, 31u64), (8, 1.1, 32)] {
        let sys = system(&h_chain(n_h, r), 0, "sto-3g");
        let no = sys.no;
        let nv = n_h - no;
        let n = n_h;
        let c = rotated(&sys, 0.3, seed);
        let (pi, _) = transform(&sys.ao, &c);
        // Random t AND lambda: none of this needs the equations to hold.
        let t = random_t(no, nv, 0.25, seed + 1);
        let lam = random_t(no, nv, 0.25, seed + 2);
        let rdm = pccd_rdm(no, &t, &lam);

        // traces
        assert!((rdm.trace_1() - (2 * no) as f64).abs() < 1e-12, "trace 1");
        let ne = (2 * no) as f64;
        assert!((rdm.trace_2() - ne * (ne - 1.0)).abs() < 1e-11, "trace 2");

        // L from the RDMs is the explicit Lagrangian.
        let l_explicit = lagrangian(&pi, no, &t, &lam);
        let l_rdm = rdm.energy(&pi);
        eprintln!(
            "H{n_h}: L explicit - L from RDMs = {:.2e}",
            l_explicit - l_rdm
        );
        assert!((l_explicit - l_rdm).abs() < 1e-11);

        // each coefficient is dL/d(its integral)
        let h = 1e-5;
        let mut worst = 0.0f64;
        let perturb = |f: &dyn Fn(&mut PairInts, f64)| -> f64 {
            let (mut a, mut b) = (pi.clone(), pi.clone());
            f(&mut a, h);
            f(&mut b, -h);
            (lagrangian(&a, no, &t, &lam) - lagrangian(&b, no, &t, &lam)) / (2.0 * h)
        };
        for p in 0..n {
            worst = worst.max((perturb(&|x, d| x.h[p] += d) - rdm.gamma[p]).abs());
            worst = worst.max((perturb(&|x, d| x.k[(p, p)] += d) - rdm.d_jpp[p]).abs());
            for q in 0..p {
                worst = worst.max(
                    (perturb(&|x, d| {
                        x.j[(p, q)] += d;
                        x.j[(q, p)] += d;
                    }) - rdm.d_j[(p, q)])
                        .abs(),
                );
                worst = worst.max(
                    (perturb(&|x, d| {
                        x.k[(p, q)] += d;
                        x.k[(q, p)] += d;
                    }) - rdm.d_k[(p, q)])
                        .abs(),
                );
            }
        }
        eprintln!("H{n_h}: RDM blocks vs dL/d(integral): max dev {worst:.2e}");
        assert!(worst < 1e-7, "{worst}");

        // left-right expectation values in the configuration space
        let lr = left_right(no, n, &t, &lam);
        let mut worst = 0.0f64;
        for p in 0..n {
            worst = worst.max((2.0 * lr.n_p(p) - rdm.gamma[p]).abs());
            worst = worst.max((lr.n_p(p) - rdm.d_jpp[p]).abs());
            for q in 0..p {
                let nn = lr.n_pq(p, q);
                worst = worst.max((4.0 * nn - rdm.d_j[(p, q)]).abs());
                let dk = lr.hop(p, q) + lr.hop(q, p) - 2.0 * nn;
                worst = worst.max((dk - rdm.d_k[(p, q)]).abs());
            }
        }
        eprintln!("H{n_h}: RDM vs <0|(1+L)e^-T X e^T|0>: max dev {worst:.2e}");
        assert!(worst < 1e-11, "{worst}");

        // negative control
        let bad = pccd_rdm_mutated(no, &t, &lam, Mutation::RdmDropCross);
        let dev = (&bad.d_k - &rdm.d_k)
            .iter()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        eprintln!("  mutation RdmDropCross: dK moves by {dev:.2e}");
        assert!(dev > 1e-5);
    }
}

#[test]
fn rdm_energy_equals_amplitude_energy_and_doci_rdm_energy_equals_doci() {
    for r in [0.9, 1.5, 2.6] {
        let sys = system(&h_chain(6, r), 0, "sto-3g");
        let pt = evaluate(&sys.ao, sys.rhf.mos_r(), sys.no, PairMethod::Pccd, None).unwrap();
        let e_rdm = pt.rdm.energy(&pt.ints);
        eprintln!(
            "H6 R={r}: pCCD E {:.10}  E(RDM) - E = {:.2e}  (Newton {} its)",
            pt.energy,
            e_rdm - pt.energy,
            pt.amp_iterations
        );
        assert!((e_rdm - pt.energy).abs() < 1e-10);
        assert!((pt.rdm.trace_1() - 6.0).abs() < 1e-12);
        assert!((pt.rdm.trace_2() - 30.0).abs() < 1e-10);
        assert!(
            pt.energy < pt.e_ref + 1e-12,
            "correlation lowers the energy"
        );

        let d = evaluate(&sys.ao, sys.rhf.mos_r(), sys.no, PairMethod::Doci, None).unwrap();
        assert!((d.rdm.energy(&d.ints) - d.energy).abs() < 1e-11);
        assert!((d.rdm.trace_1() - 6.0).abs() < 1e-12);
        assert!((d.rdm.trace_2() - 30.0).abs() < 1e-11);
        // N-representability sanity of the DOCI (a true wavefunction): 0 <= n_p <= 1.
        for p in 0..6 {
            assert!(d.rdm.d_jpp[p] > -1e-12 && d.rdm.d_jpp[p] < 1.0 + 1e-12);
        }
    }
}

// ---------------------------------------------------------------- 5
#[test]
fn orbital_gradient_equals_finite_difference_of_the_energy() {
    for method in [PairMethod::Pccd, PairMethod::Doci] {
        for (n_h, r) in [(4usize, 1.4), (6, 1.0)] {
            let sys = system(&h_chain(n_h, r), 0, "sto-3g");
            let no = sys.no;
            let c = rotated(&sys, 0.25, 41 + n_h as u64);
            let pt = evaluate(&sys.ao, &c, no, method, None).unwrap();
            let g = pt.gradient.clone();
            assert!(maxabs(g.iter()) > 1e-2, "start must not be stationary");
            let nrot = g.len();
            let h = 1e-4;
            let mut worst = 0.0f64;
            let mut fd_all = vec![0.0; nrot];
            for k in 0..nrot {
                let mut kap = vec![0.0; nrot];
                kap[k] = h;
                let ep = evaluate(&sys.ao, &rotate(&c, &kap), no, method, Some(&pt.t))
                    .unwrap()
                    .energy;
                kap[k] = -h;
                let em = evaluate(&sys.ao, &rotate(&c, &kap), no, method, Some(&pt.t))
                    .unwrap()
                    .energy;
                fd_all[k] = (ep - em) / (2.0 * h);
                worst = worst.max((fd_all[k] - g[k]).abs());
            }
            eprintln!(
                "{method:?} H{n_h} R={r}: gradient vs central FD of E(kappa): max dev {worst:.2e} \
                 (max |g| {:.3})",
                maxabs(g.iter())
            );
            assert!(worst < 1e-6, "{method:?} H{n_h}: {worst}");

            if method == PairMethod::Pccd {
                for mu in [
                    Mutation::GradDropK,
                    Mutation::GradNoTranspose,
                    Mutation::GradHalve,
                ] {
                    let bad = orbital_gradient_mutated(&pt.blocks, &pt.rdm, mu);
                    let dev = bad
                        .iter()
                        .zip(&fd_all)
                        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                    eprintln!("  mutation {mu:?}: gradient is off by {dev:.2e}");
                    assert!(dev > 1e-4, "{mu:?} would not be caught: {dev}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 6
#[test]
fn one_pair_pccd_is_doci_at_any_orbitals_and_fci_when_seniority_zero() {
    // H2: STO-3G (sigma_g, sigma_u: FCI is seniority zero by symmetry) and
    // 6-31G** (FCI is NOT seniority zero in the RHF orbitals).
    for r in [0.5, 0.7414, 1.5, 3.0] {
        let sys = system(&diatomic("H", "H", r), 0, "sto-3g");
        let pt = evaluate(&sys.ao, sys.rhf.mos_r(), 1, PairMethod::Pccd, None).unwrap();
        let fci = fci_energy(&sys);
        eprintln!("H2/STO-3G R={r}: pCCD - FCI = {:.2e}", pt.energy - fci);
        assert!((pt.energy - fci).abs() < 1e-10, "R={r}");
    }
    for (name, xyz, charge) in [
        ("H2/6-31G**", diatomic("H", "H", 1.2), 0),
        ("HeH+/6-31G", diatomic("He", "H", 1.0), 1),
    ] {
        let bname = if name.starts_with("H2") {
            "6-31g**"
        } else {
            "6-31g"
        };
        let sys = system(&xyz, charge, bname);
        for (label, c) in [
            ("RHF", sys.rhf.mos_r().clone()),
            ("rotated", rotated(&sys, 0.5, 77)),
        ] {
            let pt = evaluate(&sys.ao, &c, 1, PairMethod::Pccd, None).unwrap();
            let d = doci_solve(&pt.ints, 1).unwrap();
            eprintln!("{name} {label}: pCCD - DOCI = {:.2e}", pt.energy - d.energy);
            assert!((pt.energy - d.energy).abs() < 1e-10, "{name} {label}");
        }
        // ... which is NOT FCI at the RHF orbitals.
        let pt = evaluate(&sys.ao, sys.rhf.mos_r(), 1, PairMethod::Pccd, None).unwrap();
        let fci = fci_energy(&sys);
        eprintln!("{name}: pCCD(RHF) - FCI = {:.3e}", pt.energy - fci);
        assert!(pt.energy - fci > 1e-6, "{name}: unexpectedly exact at RHF");
    }
    // HeH+ STO-3G: two orbitals of one symmetry, so the RHF pCCD misses FCI.
    let sys = system(&diatomic("He", "H", 0.8), 1, "sto-3g");
    let pt = evaluate(&sys.ao, sys.rhf.mos_r(), 1, PairMethod::Pccd, None).unwrap();
    let fci = fci_energy(&sys);
    eprintln!(
        "HeH+/STO-3G R=0.8: pCCD(RHF) - FCI = {:.3e}",
        pt.energy - fci
    );
    assert!(pt.energy - fci > 1e-7, "pCCD must not equal FCI here");
}

#[test]
fn oo_pccd_and_oo_doci_equal_fci_for_two_electrons() {
    let cases = [
        ("H2/STO-3G R=1.0", diatomic("H", "H", 1.0), 0, "sto-3g"),
        ("H2/6-31G** R=0.74", diatomic("H", "H", 0.74), 0, "6-31g**"),
        ("H2/6-31G** R=2.5", diatomic("H", "H", 2.5), 0, "6-31g**"),
        ("HeH+/STO-3G R=0.8", diatomic("He", "H", 0.8), 1, "sto-3g"),
        ("HeH+/6-31G R=1.2", diatomic("He", "H", 1.2), 1, "6-31g"),
    ];
    for (name, xyz, charge, bname) in cases {
        let sys = system(&xyz, charge, bname);
        let fci = fci_energy(&sys);
        for method in [PairMethod::Pccd, PairMethod::Doci] {
            let res = optimize_orbitals(
                &sys.ao,
                sys.rhf.mos_r(),
                1,
                &OoConfig {
                    method,
                    grad_tol: 1e-7,
                    // no energy-stability exit: stretched H2 has a flat valley
                    energy_tol: 0.0,
                    max_iter: 400,
                    ..Default::default()
                },
            )
            .unwrap();
            eprintln!(
                "{name} oo-{method:?}: E {:.10}  - FCI = {:.2e}  ({} its, |g| {:.1e}, start {:.6})",
                res.energy,
                res.energy - fci,
                res.iterations,
                res.grad_max,
                res.energy_start
            );
            assert!(res.converged, "{name} {method:?} did not converge");
            assert!((res.energy - fci).abs() < 1e-9, "{name} {method:?}");
            // FCI also from the optimised orbitals' own integrals: same number.
            let f2 = fci_on(mo_integrals(&sys.ao, &res.c), 1);
            assert!((f2 - fci).abs() < 1e-9);
        }
    }
}

#[test]
fn pccd_vs_doci_small_chains_is_close_but_not_equal() {
    // Two pairs (H4) and three pairs (H6): the pCCD space has fewer parameters
    // than DOCI (products of pair excitations replace free coefficients), so
    // the two differ; the difference is the measurement, not a bug.
    for (n_h, r) in [
        (4usize, 0.8),
        (4, 1.6),
        (4, 2.4),
        (6, 0.8),
        (6, 1.6),
        (6, 2.4),
    ] {
        let sys = system(&h_chain(n_h, r), 0, "sto-3g");
        let p = evaluate(&sys.ao, sys.rhf.mos_r(), sys.no, PairMethod::Pccd, None).unwrap();
        let d = evaluate(&sys.ao, sys.rhf.mos_r(), sys.no, PairMethod::Doci, None).unwrap();
        let fci = fci_energy(&sys);
        let oo_p =
            optimize_orbitals(&sys.ao, sys.rhf.mos_r(), sys.no, &OoConfig::default()).unwrap();
        let oo_d = optimize_orbitals(
            &sys.ao,
            sys.rhf.mos_r(),
            sys.no,
            &OoConfig {
                method: PairMethod::Doci,
                ..Default::default()
            },
        )
        .unwrap();
        eprintln!(
            "H{n_h} R={r}: [mEh] pCCD-DOCI {:9.4}  oo-pCCD-oo-DOCI {:9.4}  DOCI-FCI {:9.4}  \
             oo-DOCI-FCI {:9.4}  oo-pCCD-FCI {:9.4}",
            1e3 * (p.energy - d.energy),
            1e3 * (oo_p.energy - oo_d.energy),
            1e3 * (d.energy - fci),
            1e3 * (oo_d.energy - fci),
            1e3 * (oo_p.energy - fci)
        );
        assert!(
            (oo_p.converged || oo_p.energy_stable) && (oo_d.converged || oo_d.energy_stable),
            "H{n_h} R={r}"
        );
        // DOCI is a variational CI in a subspace of FCI.
        assert!(d.energy > fci - 1e-10 && oo_d.energy > fci - 1e-10);
        // orbital optimisation only helps the variational DOCI
        assert!(oo_d.energy < d.energy + 1e-10);
        // pCCD tracks DOCI to ~10 mEh at the RHF orbitals (the bar is the measured
        // maximum, 10.8 mEh for H6 at 2.4 A, with headroom) and to ~1 mEh at the
        // optimised ones; they are never identical for two or more pairs.
        let dp = (p.energy - d.energy).abs();
        let doo = (oo_p.energy - oo_d.energy).abs();
        assert!(
            dp < 1.5e-2 && dp > 1e-6,
            "pCCD vs DOCI at H{n_h} R={r}: {dp}"
        );
        assert!(
            doo < 2e-3 && doo > 1e-7,
            "oo-pCCD vs oo-DOCI at H{n_h} R={r}: {doo}"
        );
    }
}

#[test]
fn newton_amplitudes_converge_quadratically_from_the_mp2_like_start() {
    let sys = system(&h_chain(6, 1.2), 0, "sto-3g");
    let (pi, _) = transform(&sys.ao, sys.rhf.mos_r());
    let amp = solve_amplitudes(&pi, sys.no, None, 1e-12, 50).unwrap();
    eprintln!(
        "H6 R=1.2: {} Newton iterations, |R| {:.1e}",
        amp.iterations, amp.residual
    );
    assert!(amp.iterations <= 12);
    let e = pccd_energy(&pi, sys.no, &amp.t);
    // Any other starting point reaches the same root.
    let g = random_t(sys.no, 3, 0.05, 4);
    let amp2 = solve_amplitudes(&pi, sys.no, Some(&g), 1e-12, 50).unwrap();
    assert!((pccd_energy(&pi, sys.no, &amp2.t) - e).abs() < 1e-10);
}

// ---------------------------------------------------------------- 7
/// Seven pairs, ten orbitals (N2/STO-3G): the oracle space has 120
/// configurations and `no = 7` exercises every index class of the quadratic
/// terms with more than a handful of amplitudes.
#[test]
fn n2_sto3g_seven_pairs_oracles_and_references() {
    let sys = system(&diatomic("N", "N", 1.2), 0, "sto-3g");
    let no = sys.no;
    assert_eq!(no, 7);
    let n = sys.rhf.mos_r().ncols();
    let c = rotated(&sys, 0.15, 5);
    let (pi, _) = transform(&sys.ao, &c);
    let (configs, h) = doci_oracle(&mo_integrals(&sys.ao, &c), no);
    let t = random_t(no, n - no, 0.15, 12);
    let tm = t_matrix(&configs, no, &t);
    let ref_mask = (1u64 << no) - 1;
    let idx = |s: u64| configs.iter().position(|&x| x == s).unwrap();
    let mut v0 = Array1::<f64>::zeros(configs.len());
    v0[idx(ref_mask)] = 1.0;
    let psi = exp_apply(&tm, &v0);
    let hpsi = h.dot(&psi);
    let e = hpsi[idx(ref_mask)];
    let lib = residual(&pi, no, &t);
    let mut worst = 0.0f64;
    for i in 0..no {
        for a in 0..n - no {
            let s = (ref_mask & !(1u64 << i)) | (1u64 << (no + a));
            worst = worst.max((hpsi[idx(s)] - e * psi[idx(s)] - lib[(i, a)]).abs());
        }
    }
    eprintln!("N2/STO-3G: residual vs config space, max dev {worst:.2e}");
    assert!(worst < 1e-11);

    // gradient vs FD at a rotated (non-stationary) point
    let pt = evaluate(&sys.ao, &c, no, PairMethod::Pccd, None).unwrap();
    // |g| is ~8 here (core orbitals mixed), so the O(h^2) truncation of the central
    // difference is visible: measured 1.0e-5 at h=1e-4, 1.0e-7 at h=1e-5.
    let h = 1e-5;
    let mut gworst = 0.0f64;
    for k in 0..pt.gradient.len() {
        let mut kap = vec![0.0; pt.gradient.len()];
        kap[k] = h;
        let ep = evaluate(
            &sys.ao,
            &rotate(&c, &kap),
            no,
            PairMethod::Pccd,
            Some(&pt.t),
        )
        .unwrap()
        .energy;
        kap[k] = -h;
        let em = evaluate(
            &sys.ao,
            &rotate(&c, &kap),
            no,
            PairMethod::Pccd,
            Some(&pt.t),
        )
        .unwrap()
        .energy;
        gworst = gworst.max(((ep - em) / (2.0 * h) - pt.gradient[k]).abs());
    }
    eprintln!("N2/STO-3G: gradient vs FD, max dev {gworst:.2e}");
    assert!(gworst < 1e-6);

    // pCCD / DOCI / FCI at equilibrium-ish and stretched geometries
    for r in [1.1, 2.2] {
        let sys = system(&diatomic("N", "N", r), 0, "sto-3g");
        let fci = fci_energy(&sys);
        let p = evaluate(&sys.ao, sys.rhf.mos_r(), no, PairMethod::Pccd, None).unwrap();
        let d = evaluate(&sys.ao, sys.rhf.mos_r(), no, PairMethod::Doci, None).unwrap();
        let oo_p = optimize_orbitals(&sys.ao, sys.rhf.mos_r(), no, &OoConfig::default()).unwrap();
        let oo_d = optimize_orbitals(
            &sys.ao,
            sys.rhf.mos_r(),
            no,
            &OoConfig {
                method: PairMethod::Doci,
                ..Default::default()
            },
        )
        .unwrap();
        eprintln!(
            "N2/STO-3G R={r}: [mEh vs FCI] RHF-pCCD {:.3} DOCI {:.3} oo-pCCD {:.3} oo-DOCI {:.3} \
             (oo-pCCD {} its, oo-DOCI {} its)",
            1e3 * (p.energy - fci),
            1e3 * (d.energy - fci),
            1e3 * (oo_p.energy - fci),
            1e3 * (oo_d.energy - fci),
            oo_p.iterations,
            oo_d.iterations
        );
        assert!((oo_p.converged || oo_p.energy_stable) && (oo_d.converged || oo_d.energy_stable));
        assert!(d.energy > fci && oo_d.energy > fci - 1e-10 && oo_d.energy < d.energy + 1e-10);
        assert!((oo_p.energy - oo_d.energy).abs() < 5e-3);
    }
}
