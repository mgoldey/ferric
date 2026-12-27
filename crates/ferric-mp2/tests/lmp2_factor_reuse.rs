//! Stage-5 factor reuse (`lmp2_direct::factor_reuse`) against the per-group
//! factorisation it replaces.
//!
//! A domain group whose domain contains a smaller group's is fitted from that
//! group's Cholesky factor and whitened strips (block Cholesky on the parent's
//! factor order, Schur complement for the new rows). `W_iᵀ W_j = A_iᵀ V⁻¹ A_j`
//! does not depend on the aux order, so the blocks equal the per-group ones to
//! rounding, not bit for bit. The oracle is the same code with
//! `scratch_budget_bytes = 0`: no ancestor factor fits the cache, every group
//! is a root and is factored from scratch in sorted-shell order — exactly the
//! pre-change path. (The budget also caps the stage-3 slabs, which moves the
//! strips at round-off only.)
//!
//! Bars: pair blocks to 1e-10 of max|J|, retained counts exactly, per pair the
//! contribution ⟨J, t⟩ over its blocks and the pattern (Hylleraas) energy to
//! 1e-10 Ha. Two correct f64 routes differ by O(κ(V_DD)·u) relative in J
//! (κ ≈ 1e6 on these domains: ~1e-10 worst case, measured far below); a wrong
//! factor or a dropped Schur row is an O(1e-3..1) miss.
//!
//! The production path must also be bit-identical across thread counts: the
//! forest is a pure function of the groups and the scratch budget.
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    checked_vvhv, hylleraas_energy, localized_spaces_lambda, AmplitudeLmp2Config, LocalizedSpaces,
};
use ferric_mp2::lmp2_direct::{assemble_ragged_direct_local_screened, DirectConfig};
use ferric_mp2::ragged::{solve_ragged, Ragged};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    spaces: LocalizedSpaces,
    gate_cal: Option<f64>,
}

fn sys(xyz: &str, fc: usize) -> Sys {
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/{xyz}",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let obs_bs = basis::bundled("6-31g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ferric_core::parallel::ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default().with_energy_conv(1e-10),
    )
    .unwrap();
    let cfg = AmplitudeLmp2Config::production(1e-4, fc, None);
    let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "reuse").unwrap();
    let spaces =
        localized_spaces_lambda(&mol, &obs, &rhf, fc, &vvhv, cfg.lambda_boys_spec()).unwrap();
    Sys {
        mol,
        obs,
        dfbs,
        spaces,
        gate_cal: cfg.pair_gate_cal,
    }
}

fn assemble(s: &Sys, eps: f64, fock: Option<f64>, dcfg: &DirectConfig) -> Ragged {
    assemble_stats(s, eps, fock, dcfg).0
}

/// The ragged system and the stage-5 scratch bound (which includes the
/// factors a group's ancestors retain: larger than the roots-only bound
/// exactly when some group is fitted from a parent).
fn assemble_stats(s: &Sys, eps: f64, fock: Option<f64>, dcfg: &DirectConfig) -> (Ragged, usize) {
    let (rg, _, st) = assemble_ragged_direct_local_screened(
        &s.mol,
        &s.obs,
        &s.dfbs,
        Operator::coulomb(),
        &s.spaces,
        eps,
        1.0,
        s.gate_cal,
        dcfg,
        fock,
        None,
    )
    .unwrap();
    (rg, st.group_scratch_bound_bytes)
}

/// (pattern energy, ⟨J, t⟩ of both orders of each pair (i ≤ j)).
fn energies(rg: &Ragged, s: &Sys) -> (f64, std::collections::BTreeMap<(usize, usize), f64>) {
    let (t, _, _, conv, _) = solve_ragged(rg, &s.spaces.f_oo, 1e-12, 4000).unwrap();
    assert!(conv, "pattern solve did not converge");
    let e = hylleraas_energy(rg, &s.spaces.f_oo, None, &t).unwrap();
    let mut pair = std::collections::BTreeMap::new();
    for (p, (pb, tb)) in rg.pairs.iter().zip(&t).enumerate() {
        let v: f64 = pb
            .j_blk
            .iter()
            .zip(tb.iter())
            .zip(&pb.pat)
            .filter(|(_, on)| **on)
            .map(|((j, t), _)| j * t)
            .sum();
        pair.insert((pb.i, pb.j), rg.orders(p) as f64 * v);
    }
    (e, pair)
}

/// Production (factor reuse) vs the per-group oracle on one system, at
/// `(eps, fock screen, kappa screen)` of one comparison.
type Case = (f64, Option<f64>, Option<f64>);

/// ε ∈ {0, 1e-4, 1e-3} with the default Fock screen and with the κ screen
/// (Fock screen off) the pin test uses.
const ALL_CASES: [Case; 5] = [
    (0.0, Some(1.0), None),
    (1e-4, Some(1.0), None),
    (1e-3, Some(1.0), None),
    (1e-4, None, Some(1.0)),
    (1e-3, None, Some(1.0)),
];

/// The production ε under each screen: what a larger system adds to the
/// octane sweep (deeper forests, and groups that extend under the κ screen).
/// All five cases on C20 take about 415 s in a debug build on a 6-core box
/// and were killed at the 480 s cap on a CI runner.
const LARGE_CASES: [Case; 2] = [(1e-4, Some(1.0), None), (1e-4, None, Some(1.0))];

fn check_against_oracle(s: &Sys, label: &str, cases: &[Case]) {
    let mut worst = (0.0f64, 0.0f64, 0.0f64);
    for &(eps, fock, kappa) in cases {
        let prod = DirectConfig {
            virt_schwarz_kappa: kappa,
            ..DirectConfig::production()
        };
        let oracle = DirectConfig {
            scratch_budget_bytes: 0,
            ..prod.clone()
        };
        let (a, bound_a) = assemble_stats(s, eps, fock, &prod);
        let (b, bound_b) = assemble_stats(s, eps, fock, &oracle);
        // reuse live: some group waits on a retained ancestor factor. Not
        // asserted under the κ screen: a group that takes the own-domain W
        // (domain exactly D_k) stays a root and parents nothing, which on
        // octane is every chain (measured: no group extended there)
        eprintln!(
            "REUSE {label} eps={eps:e} kappa={kappa:?}: bound {bound_a} vs roots-only {bound_b}"
        );
        if kappa.is_none() {
            assert!(bound_a > bound_b, "{label} eps={eps:e}: factor reuse inert");
        }
        assert_eq!(a.pairs.len(), b.pairs.len(), "{label}: pair lists differ");
        let jmax = b
            .pairs
            .iter()
            .flat_map(|p| p.j_blk.iter())
            .fold(0.0f64, |m, x| m.max(x.abs()));
        let (mut dj, mut kept_a, mut kept_b) = (0.0f64, 0usize, 0usize);
        for (x, y) in a.pairs.iter().zip(&b.pairs) {
            assert_eq!((x.i, x.j, &x.da, &x.db), (y.i, y.j, &y.da, &y.db));
            kept_a += x.pat.iter().filter(|&&p| p).count();
            kept_b += y.pat.iter().filter(|&&p| p).count();
            for (p, q) in x.j_blk.iter().zip(&y.j_blk) {
                dj = dj.max((p - q).abs());
            }
        }
        let (ea, pa) = energies(&a, s);
        let (eb, pb) = energies(&b, s);
        let dp = pa
            .iter()
            .map(|(k, v)| (v - pb[k]).abs())
            .fold(0.0f64, f64::max);
        let de = (ea - eb).abs();
        eprintln!(
            "REUSE {label} eps={eps:e} fock={fock:?} kappa={kappa:?}: pairs {} kept {kept_a}/{kept_b} \
             max|dJ|/max|J| {:.3e} max|d pair| {dp:.3e} dE {de:.3e} (E {ea:.12})",
            a.pairs.len(),
            dj / jmax
        );
        worst = (worst.0.max(dj / jmax), worst.1.max(dp), worst.2.max(de));
        assert_eq!(
            kept_a, kept_b,
            "{label} eps={eps:e}: retained count changed"
        );
        assert!(
            dj <= 1e-10 * jmax,
            "{label} eps={eps:e}: blocks differ {:.3e}",
            dj / jmax
        );
        assert!(
            dp <= 1e-10,
            "{label} eps={eps:e}: a pair contribution differs {dp:.3e}"
        );
        assert!(de <= 1e-10, "{label} eps={eps:e}: energy differs {de:.3e}");
    }
    eprintln!(
        "REUSE {label} worst: dJ/max|J| {:.3e} pair {:.3e} E {:.3e}",
        worst.0, worst.1, worst.2
    );
}

#[test]
fn factor_reuse_matches_the_per_group_oracle_octane() {
    check_against_oracle(&sys("alkane_8.xyz", 8), "C8", &ALL_CASES);
}

#[ignore = "tier slow (>=60s): CI runs it when an affected crate changes (scripts/ci_test_tiers.py)"]
#[test]
fn factor_reuse_matches_the_per_group_oracle_c20() {
    check_against_oracle(&sys("alkane_20.xyz", 20), "C20", &LARGE_CASES);
}

/// The forest, hence every block, does not depend on the thread count.
#[test]
fn factor_reuse_is_bit_identical_across_thread_counts() {
    let s = sys("alkane_8.xyz", 8);
    let run = |n: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(|| assemble(&s, 1e-4, Some(1.0), &DirectConfig::production()))
    };
    let (a, b) = (run(1), run(4));
    let bits = |r: &Ragged| -> Vec<u64> {
        r.pairs
            .iter()
            .flat_map(|p| p.j_blk.iter().map(|x| x.to_bits()))
            .collect()
    };
    assert_eq!(a.pairs.len(), b.pairs.len());
    assert!(
        bits(&a) == bits(&b),
        "blocks differ between 1 and 4 threads"
    );
}
