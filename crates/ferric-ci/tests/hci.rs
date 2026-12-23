//! Heat-bath selected CI (`ferric_ci::hci`): correctness anchors.
//!
//! PROTOTYPE tests (branch `proto/hci-pt2`). Every number is checked against
//! ferric's own CAS-CI/FCI ([`ferric_ci::run_cas_ci_on_integrals`]), against
//! the dense Hamiltonian of [`ferric_ci::hamiltonian`], or against an exact
//! limit; there is no external reference code here.
//!
//! # Anchors
//!
//! 1. **Element level.** `HciKernel::connections` (sorted-list double
//!    excitations, own phases) against [`general_element`] for EVERY pair of
//!    determinants of a space with random integrals: same set of nonzero
//!    elements, same values and signs, each target once. Odd `N_α` (a β
//!    operator picks up `(-1)^{N_α}` in the α-before-β order) is included.
//! 2. **Exactness limit.** `eps1 = 0` selects every connected determinant,
//!    so `E_var` is the CAS-CI energy: random integrals with no symmetry, and
//!    N2 cc-pVDZ CAS(6,6) (the system of `validation_casci.rs`), at 1e-10.
//! 3. **Independent PT2.** For a selected space strictly inside the full
//!    space, `E_var` is the lowest eigenvalue of the dense Hamiltonian
//!    restricted to the space and `E_PT2` equals the brute-force
//!    `sum_{a not in V} (H c)_a^2 / (E_var - H_aa)` over the complement of
//!    the dense full-space matrix (`eps2 = 0`).
//! 4. **Convergence.** On H2O 6-31G (frozen O 1s, 8 active orbitals, 4α4β):
//!    `E_var` is non-increasing as `eps1` decreases and never below FCI, the
//!    error of `E_var + E_PT2` is below that of `E_var` at every `eps1`, and
//!    the `E_PT2 -> 0` extrapolation beats the best `E_var`.
//! 5. **Spin.** `<S^2>` of a singlet root with spin completion is 0 to
//!    round-off; without it the deviation is measured and asserted nonzero
//!    (the test would otherwise not exercise completion).
//!
//! # MUTATION LEDGER (anchor 2 and anchor 1 against `Fault`)
//!
//! `Fault` (a `#[doc(hidden)]` field of `HciConfig`) corrupts one phase or
//! one integral of the kernel. For each variant the `eps1 = 0` energy of
//! the random-integral system must miss CAS-CI by more than 1e-6 (or the
//! Davidson solve must refuse, which the unsymmetrized matrix can cause),
//! and the element comparison of anchor 1 must fail. The measured misses
//! are in `mutation_ledger_*` output (run with `--nocapture`) and copied
//! into `reference/hci/README.md`.

use ferric_ci::hamiltonian::{dense_hamiltonian, general_element, DeterminantSpace};
use ferric_ci::hci::{
    extrapolate, run_hci, run_hci_scan, Det, Fault, HciConfig, HciKernel, HciResult,
};
use ferric_ci::integrals::{build_active_space_integrals, ActiveSpaceIntegrals};
use ferric_ci::strings::enumerate_strings;
use ferric_ci::{run_cas_ci_on_integrals, CasCiConfig};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;
use ndarray_linalg::{Eigh, UPLO};
use std::collections::HashMap;
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Deterministic xorshift64* in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// Random spin-free Hamiltonian: symmetric `h` with a diagonal that grows
/// with the orbital index (so the aufbau determinant is a sensible start),
/// 8-fold-symmetric `(pq|rs)` scaled by `scale`, no spatial symmetry, so no
/// matrix element vanishes and every sign is visible.
fn random_integrals(n: usize, seed: u64, scale: f64) -> ActiveSpaceIntegrals {
    let mut rng = Rng(seed);
    let mut h = Array2::<f64>::zeros((n, n));
    for p in 0..n {
        for q in 0..=p {
            let v = 0.5 * rng.next() + if p == q { 1.5 * p as f64 } else { 0.0 };
            h[(p, q)] = v;
            h[(q, p)] = v;
        }
    }
    let idx = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    let mut eri = vec![f64::NAN; n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    if !eri[idx(p, q, r, s)].is_nan() {
                        continue;
                    }
                    let v = scale * rng.next();
                    for (a, b, c, d) in [
                        (p, q, r, s),
                        (q, p, r, s),
                        (p, q, s, r),
                        (q, p, s, r),
                        (r, s, p, q),
                        (s, r, p, q),
                        (r, s, q, p),
                        (s, r, q, p),
                    ] {
                        eri[idx(a, b, c, d)] = v;
                    }
                }
            }
        }
    }
    ActiveSpaceIntegrals {
        n_active: n,
        h,
        eri,
        e_core: -3.25,
    }
}

fn casci_total(ints: &ActiveSpaceIntegrals, na: usize, nb: usize) -> f64 {
    let cfg = CasCiConfig {
        n_active: ints.n_active,
        n_elec_active: (na, nb),
        conv_thresh: 1e-11,
        max_subspace: 60,
        max_iter: 400,
        ..CasCiConfig::default()
    };
    let r = run_cas_ci_on_integrals(ints.clone(), &cfg).expect("CAS-CI");
    assert!(r.converged, "CAS-CI reference did not converge");
    r.e_total
}

fn molecule_ints(
    xyz: &str,
    basis_name: &str,
    active_start: usize,
    n_active: usize,
) -> ActiveSpaceIntegrals {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/molecules")
        .join(xyz);
    let mol = Molecule::load_xyz(path.to_str().unwrap())
        .unwrap_or_else(|e| panic!("{}: {e:?}", path.display()));
    let prep = PreparedBasis::new(&mol, &basis::bundled(basis_name).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(300)
        .with_energy_conv(1e-12)
        .with_density_conv(1e-10);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &prep, op, &bounds, &cfg)
        .unwrap_or_else(|e| panic!("{xyz}/{basis_name}: RHF failed: {e:?}"));
    assert!(rhf.converged, "{xyz}/{basis_name}: RHF did not converge");
    build_active_space_integrals(&mol, &prep, &rhf, active_start, n_active, None).unwrap()
}

fn full_space(n: usize, na: usize, nb: usize) -> (Vec<Det>, DeterminantSpace) {
    let a = enumerate_strings(n, na);
    let b = enumerate_strings(n, nb);
    let mut dets = Vec::new();
    for &x in &a {
        for &y in &b {
            dets.push(Det { alpha: x, beta: y });
        }
    }
    (
        dets,
        DeterminantSpace {
            alpha_strings: a,
            beta_strings: b,
        },
    )
}

// ---------------------------------------------------------------------------
// Anchor 1: element level
// ---------------------------------------------------------------------------

/// Largest `|element difference|` between `connections` and `general_element`
/// over all pairs; panics on a missing/extra/duplicated target.
fn element_mismatch(ints: &ActiveSpaceIntegrals, na: usize, nb: usize, fault: Fault) -> f64 {
    let n = ints.n_active;
    let (dets, _) = full_space(n, na, nb);
    let kernel = HciKernel::new(ints, fault);
    let mut worst = 0.0f64;
    for &d in &dets {
        let mut got: HashMap<Det, f64> = HashMap::new();
        let mut dup = false;
        kernel.connections(d, 0.0, &mut |t, h| {
            dup |= got.insert(t, h).is_some();
        });
        assert!(!dup, "{fault:?}: a target was generated twice from {d:?}");
        for &t in &dets {
            if t == d {
                continue;
            }
            let want = general_element(ints, t.alpha, t.beta, d.alpha, d.beta);
            let have = got.get(&t).copied().unwrap_or(0.0);
            worst = worst.max((want - have).abs());
        }
        assert_eq!(
            kernel.diagonal(d),
            ints.e_core + general_element(ints, d.alpha, d.beta, d.alpha, d.beta)
        );
    }
    worst
}

#[test]
fn connections_match_slater_condon_on_every_pair() {
    for (n, na, nb, seed) in [(5, 3, 2, 11), (6, 3, 3, 12), (5, 2, 3, 13)] {
        let ints = random_integrals(n, seed, 0.4);
        let w = element_mismatch(&ints, na, nb, Fault::None);
        eprintln!("elements n={n} ({na},{nb}): max |d| = {w:.2e}");
        assert!(w < 1e-12, "n={n} ({na},{nb}): max element difference {w:e}");
    }
}

/// Anchor 1 against every fault: the element comparison must respond.
#[test]
fn mutation_ledger_elements() {
    let ints = random_integrals(5, 11, 0.4);
    for f in ALL_FAULTS {
        let w = element_mismatch(&ints, 3, 2, f);
        eprintln!("MUTATION elements {f:?}: max |d| = {w:.3e}");
        assert!(w > 1e-3, "{f:?} not detected at element level: {w:e}");
    }
}

const ALL_FAULTS: [Fault; 6] = [
    Fault::SinglePhase,
    Fault::SingleExchangeSign,
    Fault::SameSpinDoublePhase,
    Fault::OppositeSpinPhase,
    Fault::SameSpinExchangeSign,
    Fault::OppositeSpinIntegral,
];

// ---------------------------------------------------------------------------
// Anchor 2: eps1 = 0 is CAS-CI
// ---------------------------------------------------------------------------

fn exact_cfg(na: usize, nb: usize) -> HciConfig {
    let mut c = HciConfig::new(na, nb, 0.0);
    c.conv_thresh = 1e-11;
    c.max_subspace = 60;
    c
}

#[test]
fn eps1_zero_is_casci_on_random_integrals() {
    for (n, na, nb, seed) in [(6, 3, 3, 21), (6, 3, 2, 22), (7, 2, 2, 23)] {
        let ints = random_integrals(n, seed, 0.4);
        let want = casci_total(&ints, na, nb);
        let r = run_hci(&ints, &exact_cfg(na, nb)).unwrap();
        let (full, _) = full_space(n, na, nb);
        eprintln!(
            "n={n} ({na},{nb}) E_hci {:.12} E_casci {want:.12} |d| {:.2e} ndet {}",
            r.e_var,
            (r.e_var - want).abs(),
            r.n_det
        );
        assert!((r.e_var - want).abs() < 1e-10);
        assert_eq!(r.n_det, full.len(), "eps1 = 0 must select the whole space");
        assert_eq!(r.e_pt2, Some(0.0), "nothing is left outside the full space");
        assert_eq!(r.n_pt2_det, 0);
    }
}

#[test]
fn eps1_zero_is_casci_n2_ccpvdz_cas66() {
    // Active window as validation_casci.rs: 4 frozen, 6 active, N_det = 400.
    let ints = molecule_ints("n2.xyz", "cc-pvdz", 4, 6);
    let want = casci_total(&ints, 3, 3);
    let r = run_hci(&ints, &exact_cfg(3, 3)).unwrap();
    eprintln!(
        "N2 cc-pVDZ CAS(6,6): E_hci {:.12} E_casci {want:.12} |d| {:.2e} ndet {}",
        r.e_var,
        (r.e_var - want).abs(),
        r.n_det
    );
    assert!((r.e_var - want).abs() < 1e-10);
    assert!(r.s2.abs() < 1e-8, "S^2 {:e}", r.s2);
}

/// The mutation half of anchor 2: each fault must move the `eps1 = 0` energy
/// off CAS-CI (or make the unsymmetrized matrix refuse to converge).
#[test]
fn mutation_ledger_fci_limit() {
    let (n, na, nb) = (6, 3, 3);
    let ints = random_integrals(n, 21, 0.4);
    let want = casci_total(&ints, na, nb);
    let ok = run_hci(&ints, &exact_cfg(na, nb)).unwrap();
    assert!((ok.e_var - want).abs() < 1e-10, "unmutated control");
    for f in ALL_FAULTS {
        let mut cfg = exact_cfg(na, nb);
        cfg.fault = f;
        match run_hci(&ints, &cfg) {
            Ok(r) => {
                let d = (r.e_var - want).abs();
                eprintln!("MUTATION fci-limit {f:?}: |E - E_casci| = {d:.3e}");
                assert!(
                    d > 1e-6,
                    "{f:?} NOT detected by the FCI-limit anchor: {d:e}"
                );
            }
            Err(e) => eprintln!("MUTATION fci-limit {f:?}: refused ({e:?})"),
        }
    }
}

/// The same ledger with the Hamiltonian built densely from `connections`
/// and symmetrized, `(M + M^T)/2`. A phase fault that makes the stored
/// matrix unsymmetric (and so makes the Davidson solve refuse above) is
/// still read here as an energy, so every fault has an energy miss.
#[test]
fn mutation_ledger_fci_limit_symmetrized() {
    let (n, na, nb) = (6, 3, 3);
    let ints = random_integrals(n, 21, 0.4);
    let want = casci_total(&ints, na, nb);
    let (dets, _) = full_space(n, na, nb);
    let pos: HashMap<Det, usize> = dets.iter().enumerate().map(|(k, &d)| (d, k)).collect();
    let lowest = |fault: Fault| {
        let kernel = HciKernel::new(&ints, fault);
        let nd = dets.len();
        let mut m = Array2::<f64>::zeros((nd, nd));
        for (k, &d) in dets.iter().enumerate() {
            m[(k, k)] = kernel.diagonal(d);
            kernel.connections(d, 0.0, &mut |t, h| m[(pos[&t], k)] = h);
        }
        let sym = (&m + &m.t()) * 0.5;
        sym.eigh(UPLO::Upper).unwrap().0[0]
    };
    assert!((lowest(Fault::None) - want).abs() < 1e-10, "control");
    for f in ALL_FAULTS {
        let d = (lowest(f) - want).abs();
        eprintln!("MUTATION fci-limit (symmetrized) {f:?}: |E - E_casci| = {d:.3e}");
        assert!(d > 1e-6, "{f:?} NOT detected: {d:e}");
    }
}

// ---------------------------------------------------------------------------
// Anchor 3: independent dense variational energy and PT2
// ---------------------------------------------------------------------------

#[test]
fn variational_energy_and_pt2_match_dense_brute_force() {
    let (n, na, nb) = (6, 3, 3);
    let ints = random_integrals(n, 31, 0.15);
    let (full, space) = full_space(n, na, nb);
    let nd = full.len();
    let hfull = dense_hamiltonian(&ints, &space, None).unwrap();
    let pos: HashMap<Det, usize> = full.iter().enumerate().map(|(k, &d)| (d, k)).collect();

    for eps1 in [0.3, 0.1, 0.03] {
        let mut cfg = HciConfig::new(na, nb, eps1);
        cfg.eps2 = 0.0;
        cfg.conv_thresh = 1e-12;
        cfg.max_subspace = 60;
        let r = run_hci(&ints, &cfg).unwrap();
        assert!(r.n_det < nd, "eps1 = {eps1} selected the whole space");

        // Dense H restricted to the selected space: lowest eigenvalue.
        let idx: Vec<usize> = r.dets.iter().map(|d| pos[d]).collect();
        let m = idx.len();
        let mut sub = Array2::<f64>::zeros((m, m));
        for (a, &i) in idx.iter().enumerate() {
            for (b, &j) in idx.iter().enumerate() {
                sub[(a, b)] = hfull[(i, j)];
            }
        }
        let (ev, _) = sub.eigh(UPLO::Upper).unwrap();
        assert!(
            (ev[0] - r.e_var).abs() < 1e-10,
            "eps1={eps1}: E_var {} vs dense {}",
            r.e_var,
            ev[0]
        );

        // Brute-force Epstein-Nesbet over the complement.
        let mut cfull = vec![0.0; nd];
        for (&i, &ci) in idx.iter().zip(&r.coeffs) {
            cfull[i] = ci;
        }
        let in_v: Vec<bool> = {
            let mut v = vec![false; nd];
            for &i in &idx {
                v[i] = true;
            }
            v
        };
        let mut e2 = 0.0;
        for a in 0..nd {
            if in_v[a] {
                continue;
            }
            let num: f64 = (0..nd).map(|i| hfull[(a, i)] * cfull[i]).sum();
            e2 += num * num / (r.e_var - hfull[(a, a)]);
        }
        let got = r.e_pt2.unwrap();
        eprintln!(
            "eps1={eps1}: ndet {m} E_var {:.10} PT2 {got:.10} brute {e2:.10} |d| {:.2e}",
            r.e_var,
            (got - e2).abs()
        );
        assert!((got - e2).abs() < 1e-10, "PT2 {got} vs brute force {e2}");
        assert!(r.n_pt2_det > 0 && r.n_pt2_det <= nd - m);
    }
}

/// The heat-bath rule itself, against the dense Hamiltonian: after one pass
/// from the reference the added determinants are EXACTLY those with
/// `|H_a,ref| > eps1`, and a converged run is closed, i.e. no determinant
/// outside the space has `|H_ai c_i| > eps1` for any selected `i`.
#[test]
fn selection_is_exactly_the_heat_bath_rule() {
    let (n, na, nb) = (6, 3, 3);
    let ints = random_integrals(n, 51, 0.15);
    let (full, space) = full_space(n, na, nb);
    let hfull = dense_hamiltonian(&ints, &space, None).unwrap();
    let pos: HashMap<Det, usize> = full.iter().enumerate().map(|(k, &d)| (d, k)).collect();
    let reference = Det {
        alpha: 0b111,
        beta: 0b111,
    };
    let r0 = pos[&reference];
    for eps1 in [0.2, 0.05, 0.01] {
        let mut cfg = HciConfig::new(na, nb, eps1);
        cfg.max_macro_iter = 1;
        let one = run_hci(&ints, &cfg).unwrap();
        let mut want: Vec<Det> = full
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != r0 && hfull[(k, r0)].abs() > eps1)
            .map(|(_, &d)| d)
            .collect();
        want.push(reference);
        want.sort();
        let mut got = one.dets.clone();
        got.sort();
        assert_eq!(
            got, want,
            "eps1 = {eps1}: first pass is not the threshold set"
        );

        cfg.max_macro_iter = 200;
        cfg.conv_thresh = 1e-12;
        let r = run_hci(&ints, &cfg).unwrap();
        let mut cfull = vec![0.0; full.len()];
        let mut in_v = vec![false; full.len()];
        for (d, &c) in r.dets.iter().zip(&r.coeffs) {
            cfull[pos[d]] = c;
            in_v[pos[d]] = true;
        }
        let mut worst = 0.0f64;
        for a in (0..full.len()).filter(|&a| !in_v[a]) {
            for i in (0..full.len()).filter(|&i| in_v[i]) {
                worst = worst.max((hfull[(a, i)] * cfull[i]).abs());
            }
        }
        eprintln!(
            "eps1 {eps1}: ndet {}, largest outside |H c| = {worst:.3e}",
            r.n_det
        );
        assert!(
            worst <= eps1 + 1e-12,
            "space not closed: {worst:e} > {eps1:e}"
        );
    }
}

#[test]
fn pt2_screening_converges_to_the_exact_pt2_as_eps2_falls() {
    let (n, na, nb) = (6, 3, 3);
    let ints = random_integrals(n, 31, 0.15);
    let mut cfg = HciConfig::new(na, nb, 0.1);
    cfg.conv_thresh = 1e-12;
    cfg.eps2 = 0.0;
    let exact = run_hci(&ints, &cfg).unwrap().e_pt2.unwrap();
    let mut prev = f64::INFINITY;
    for eps2 in [3e-2, 3e-3, 3e-4, 3e-5, 3e-6, 3e-7] {
        cfg.eps2 = eps2;
        let e = run_hci(&ints, &cfg).unwrap().e_pt2.unwrap();
        let d = (e - exact).abs();
        eprintln!("eps2 {eps2:.0e}: PT2 {e:.10} exact {exact:.10} |d| {d:.2e}");
        assert!(d < prev, "screening error did not fall at eps2 = {eps2:e}");
        prev = d;
    }
    assert!(
        prev < 1e-6,
        "PT2 at eps2 = 3e-7 is {prev:e} from the exact one"
    );
}

#[test]
fn pt2_batches_give_the_same_pt2() {
    let ints = random_integrals(6, 31, 0.15);
    let mut cfg = HciConfig::new(3, 3, 0.1);
    cfg.eps2 = 0.0;
    let a = run_hci(&ints, &cfg).unwrap();
    cfg.pt2_batches = 4;
    let b = run_hci(&ints, &cfg).unwrap();
    assert_eq!(a.n_pt2_det, b.n_pt2_det);
    assert!((a.e_pt2.unwrap() - b.e_pt2.unwrap()).abs() < 1e-12);
}

/// The PT2 of a pool too small for the tables of all 64 groups has the bits of
/// one that holds them, at 1 and 4 threads, and a pool too small for one group
/// beside the merged table is refused. Catches: every group's table held until
/// the last is formed, with nothing charged.
#[test]
fn pt2_merges_early_in_a_small_pool_with_the_same_bits() {
    if ferric_testkit::pool::rerun_in_own_process() {
        return;
    }
    use ferric_core::memory::pool;
    let _slot = ferric_testkit::pool::CleanSlot::acquire();
    let ints = random_integrals(7, 31, 0.15);
    let mut cfg = HciConfig::new(3, 3, 0.03);
    cfg.eps2 = 0.0;
    let run = |capacity: usize, threads: usize| {
        pool::install_global(pool::MemoryPool::with_capacity_bytes(capacity));
        let r = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| run_hci(&ints, &cfg));
        let peak = pool::global().unwrap().peak_bytes();
        pool::clear_global();
        r.map(|r| (r.e_pt2.unwrap().to_bits(), r.n_pt2_det, r.n_det, peak))
    };
    let (e, n_pt2, n_det, _) = run(1 << 30, 4).unwrap();
    assert!(n_det >= 128 && n_pt2 > 100, "vacuous: {n_det}, {n_pt2}");
    let mut ran = Vec::new();
    let mut refused = 0;
    for kb in (8..2048).step_by(24) {
        for threads in [1, 4] {
            match run(kb << 10, threads) {
                Ok(r) => {
                    assert_eq!((r.0, r.1), (e, n_pt2), "{kb} KiB, {threads} threads");
                    assert!(r.3 > 0 && r.3 <= kb << 10, "charged {} of {kb} KiB", r.3);
                    ran.push(r.3);
                }
                Err(err) => {
                    assert!(err.to_string().contains("HCI PT2"), "{err}");
                    refused += 1;
                }
            }
        }
    }
    let (lo, hi) = (ran.iter().min().unwrap(), ran.iter().max().unwrap());
    assert!(
        refused > 0 && lo < hi,
        "vacuous: {refused} refused, {lo}..{hi} B"
    );
}

// ---------------------------------------------------------------------------
// Anchor 4: convergence on a molecule
// ---------------------------------------------------------------------------

fn h2o_ints() -> ActiveSpaceIntegrals {
    // O 1s frozen; orbitals 1..9: 4 occupied valence + 4 virtual, 8e in 8o.
    molecule_ints("water.xyz", "6-31g", 1, 8)
}

#[test]
fn energy_is_monotone_and_pt2_beats_variational_h2o_631g() {
    let ints = h2o_ints();
    let fci = casci_total(&ints, 4, 4);
    let mut base = HciConfig::new(4, 4, 0.0);
    base.conv_thresh = 1e-11;
    base.max_subspace = 60;
    let list = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 0.0];
    let res = run_hci_scan(&ints, &base, &list, 1e-2).unwrap();
    let mut prev_e = f64::INFINITY;
    let mut prev_n = 0;
    for (e1, r) in list.iter().zip(&res) {
        let err_var = r.e_var - fci;
        let err_tot = r.e_total() - fci;
        eprintln!(
            "eps1 {e1:7.0e}  ndet {:6}  E_var-FCI {err_var:+.3e}  PT2 {:+.3e}  E_tot-FCI {err_tot:+.3e}  S2 {:.1e}",
            r.n_det,
            r.e_pt2.unwrap(),
            r.s2
        );
        assert!(r.e_var <= prev_e + 1e-9, "E_var rose at eps1 = {e1:e}");
        assert!(r.n_det >= prev_n, "space shrank at eps1 = {e1:e}");
        assert!(
            err_var > -1e-9,
            "variational energy below FCI at eps1 = {e1:e}"
        );
        assert!(r.e_pt2.unwrap() < 0.0 || r.n_pt2_det == 0);
        if *e1 > 0.0 && err_var > 1e-6 {
            assert!(
                err_tot.abs() < 0.5 * err_var,
                "eps1 {e1:e}: |E_var+PT2-FCI| {:e} not below half of E_var-FCI {err_var:e}",
                err_tot.abs()
            );
        }
        prev_e = r.e_var;
        prev_n = r.n_det;
    }
    assert!(res.last().unwrap().e_var - fci < 1e-9);

    // The linear E_PT2 -> 0 extrapolation over the three tightest points that
    // still have a PT2 above round-off (eps1 = 1e-3, 3e-4, 1e-4). The loose
    // points (eps1 >= 1e-2) are not on the line: their E_var + E_PT2 errors
    // change sign.
    let tail: Vec<HciResult> = res[4..7].to_vec();
    let x = extrapolate(&tail, 3).expect("fit");
    let best_var = tail.last().unwrap().e_var;
    let best_tot = tail.last().unwrap().e_total();
    eprintln!(
        "extrapolated {:.9}  err {:+.2e} (fit rms {:.1e}, {} points); best E_var err {:+.2e}; best E_var+PT2 err {:+.2e}",
        x.e_total_fit,
        x.e_total_fit - fci,
        x.rms_total,
        x.n_points,
        best_var - fci,
        best_tot - fci
    );
    assert!((x.e_total_fit - fci).abs() < (best_var - fci).abs());
}

#[test]
fn variational_space_grows_and_stops() {
    // eps1 huge: the reference alone, PT2 from the singles/doubles it couples.
    let ints = h2o_ints();
    let mut cfg = HciConfig::new(4, 4, 1e9);
    cfg.eps2 = 0.0;
    let r = run_hci(&ints, &cfg).unwrap();
    assert_eq!(r.n_det, 1);
    assert!(r.iterations.is_empty());
    let ref_det = Det {
        alpha: 0b1111,
        beta: 0b1111,
    };
    assert_eq!(r.dets, vec![ref_det]);
    let kernel = HciKernel::new(&ints, Fault::None);
    assert!((r.e_var - kernel.diagonal(ref_det)).abs() < 1e-12);
    assert!(r.e_pt2.unwrap() < 0.0);
}

/// `HciResult::converged` is whether a pass selected nothing. The base had no
/// such field: a run that spent its `max_macro_iter` passes still growing
/// returned its last space like a converged one.
#[test]
fn the_result_says_whether_the_selection_ran_dry() {
    let ints = h2o_ints();
    let mut cfg = HciConfig::new(4, 4, 3e-3);
    cfg.conv_thresh = 1e-10;
    cfg.max_subspace = 60;
    let done = run_hci(&ints, &cfg).unwrap();
    assert!(
        done.converged,
        "the selection must run dry within the default cap"
    );
    assert!(done.n_det > 1);

    cfg.max_macro_iter = 1;
    let cut = run_hci(&ints, &cfg).unwrap();
    assert!(!cut.converged, "one pass cannot exhaust a growing space");
    assert_eq!(cut.iterations.len(), 1);
    assert!(cut.n_det < done.n_det);

    // The reference alone selects nothing: converged without a single pass.
    let mut huge = HciConfig::new(4, 4, 1e9);
    huge.eps2 = 0.0;
    assert!(run_hci(&ints, &huge).unwrap().converged);
}

// ---------------------------------------------------------------------------
// Anchor 5: spin
// ---------------------------------------------------------------------------

#[test]
fn spin_completion_makes_the_singlet_pure() {
    let ints = h2o_ints();
    let mut cfg = HciConfig::new(4, 4, 3e-3);
    cfg.conv_thresh = 1e-11;
    cfg.max_subspace = 60;
    let plain = run_hci(&ints, &cfg).unwrap();
    cfg.spin_complete = true;
    let done = run_hci(&ints, &cfg).unwrap();
    eprintln!(
        "eps1 3e-3: plain ndet {} S2 {:.3e} E_var {:.10}; spin-complete ndet {} S2 {:.3e} E_var {:.10}",
        plain.n_det, plain.s2, plain.e_var, done.n_det, done.s2, done.e_var
    );
    assert!(done.s2.abs() < 1e-8, "spin-complete S^2 = {:e}", done.s2);
    assert!(
        plain.s2.abs() > 1e-6,
        "incomplete space is already a singlet ({:e}); the test does not exercise completion",
        plain.s2
    );
    assert!(done.n_det >= plain.n_det);
}

#[test]
fn spin_completion_is_exact_at_eps1_zero_random_singlet_sector() {
    // Random spin-free integrals: eps1 = 0 is the whole Ms = 0 space, which
    // is spin-complete by itself, so S^2 is an integer-valued spin state.
    let ints = random_integrals(6, 41, 0.4);
    let r = run_hci(&ints, &exact_cfg(3, 3)).unwrap();
    let s = (r.s2 + 0.25).sqrt() - 0.5; // S(S+1) = s2
    eprintln!("S^2 = {:.3e}, S = {s:.6}", r.s2);
    assert!((s - s.round()).abs() < 1e-6, "S^2 {} is not S(S+1)", r.s2);
}

// ---------------------------------------------------------------------------
// Determinism and refusals
// ---------------------------------------------------------------------------

#[test]
fn run_is_deterministic() {
    let ints = h2o_ints();
    let cfg = HciConfig::new(4, 4, 1e-3);
    let a = run_hci(&ints, &cfg).unwrap();
    let b = run_hci(&ints, &cfg).unwrap();
    assert_eq!(a.dets, b.dets);
    assert!((a.e_var - b.e_var).abs() < 1e-11);
    assert!((a.e_pt2.unwrap() - b.e_pt2.unwrap()).abs() < 1e-11);
}

/// Catches: PT2 numerators or energies added in the order rayon splits the
/// work, whose last bits follow the thread count.
#[test]
fn the_energies_have_the_same_bits_at_any_thread_count() {
    let ints = h2o_ints();
    let mut cfg = HciConfig::new(4, 4, 1e-3);
    cfg.pt2_batches = 2;
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let r = pool.build().unwrap().install(|| run_hci(&ints, &cfg));
        let r = r.unwrap();
        (r.e_var.to_bits(), r.e_pt2.unwrap().to_bits(), r.n_pt2_det)
    };
    let one = run(1);
    let (e_var, e_pt2) = (f64::from_bits(one.0), f64::from_bits(one.1));
    eprintln!(
        "E_var {e_var:.17e} E_PT2 {e_pt2:.17e} ({} PT2 determinants)",
        one.2
    );
    assert!(one.2 > 500, "vacuous: {} PT2 determinants", one.2);
    for threads in [2, 5, 12] {
        assert_eq!(run(threads), one, "{threads} threads");
    }
}

#[test]
fn bad_inputs_are_refused() {
    let ints = random_integrals(5, 1, 0.1);
    let bad = [
        HciConfig::new(6, 2, 1e-3),
        HciConfig::new(2, 2, -1.0),
        {
            let mut c = HciConfig::new(2, 2, 1e-3);
            c.reference = Some(Det {
                alpha: 0b111,
                beta: 0b11,
            });
            c
        },
        {
            let mut c = HciConfig::new(2, 2, 1e-3);
            c.pt2_batches = 0;
            c
        },
        {
            let mut c = HciConfig::new(2, 2, 0.0);
            c.max_dets = 3;
            c
        },
    ];
    for (k, c) in bad.iter().enumerate() {
        assert!(run_hci(&ints, c).is_err(), "case {k} was accepted");
    }
}
