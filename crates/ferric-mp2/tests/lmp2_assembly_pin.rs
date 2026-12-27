//! Equivalence pin for the in-core pair assembly
//! (`lmp2_amplitude::assemble_ragged_direct_aux`) across a schedule change:
//! the per-pair Gram products were reorganised (one whitening solve instead
//! of an explicit-inverse GEMM, one wide `B̃_iᵀ B̃_{j≥i}` product per occupied
//! instead of one gathered GEMM per pair). Same contraction, new
//! factorization, so the blocks must match:
//!
//! 1. every retained block value equals the independently formed
//!    `J = B̃ᵀB̃` element (whitening by the explicit `L⁻¹`, one dense GEMM)
//!    to 1e-13 relative to max|J|, on every assembly configuration
//!    (Fock screen on/off, aux tail, ε = 0 and finite ε);
//! 2. the retained-element count and the pattern energy equal the values
//!    recorded from the pre-change code (37c375c42) — counts exactly, the
//!    energy to 1e-12 Ha.
//!
//! Mutation (seen to fail, see the commit): reading every pair's square
//! from the first partner's slice of the wide block fails both arms.
//!
//! Cross-machine bars. The recorded values come from one machine and
//! OpenBLAS build. The dense-Gram arm is recomputed here, so it holds on any
//! machine. For the recorded arms, another CPU or BLAS build reorders sums,
//! moving each value by ~1e-15 relative, and the pattern solve (stopped at a
//! 1e-11 residual) then moves the pattern energy by at most ~1e-11 Ha. So by
//! default the recorded energies and Σ |J| / Σ J² sums are compared to 1e-10
//! (absolute Ha, resp. relative). The retained counts stay EXACT: an element
//! flips only if its screening estimate lies within ~1e-15 relative of its
//! threshold, and with 4e4-3.5e6 elements per case the expected number of
//! such elements is far below one; a defect changes the counts by thousands.
//! `FERRIC_LMP2_PIN_BIT_EXACT=1` restores the refactor bars (1e-12), the check
//! to run on the machine that recorded the values.
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::metric::metric_inverse_sqrt;
use ferric_mp2::lmp2_amplitude::{
    assemble_basis, assemble_ragged_direct_aux, build_vvhv, hylleraas_energy, AmplitudeLmp2Config,
};
use ferric_mp2::ragged::{solve_ragged, Ragged};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

/// (label, eps, fock_screen, aux_tail_frac, recorded retained count,
/// recorded pattern energy). The eps = 0 row was recorded from 37c375c42; the
/// others on 2026-12-25, when the hard virtuals became the atoms' own
/// complement (kept before: 303708, 40039, 258292, 258299, 303717).
type Case = (&'static str, f64, Option<f64>, Option<f64>, usize, f64);

const CASES: &[Case] = &[
    (
        "eps0-fock",
        0.0,
        Some(1.0),
        None,
        1172889,
        -5.52576929592233812e-1,
    ),
    (
        "1e-4-fock",
        1e-4,
        Some(1.0),
        None,
        300049,
        -5.52024009500590607e-1,
    ),
    (
        "1e-3-fock",
        1e-3,
        Some(1.0),
        None,
        40497,
        -5.37872404174382313e-1,
    ),
    (
        "1e-4-plain",
        1e-4,
        None,
        None,
        254621,
        -5.51444469456959907e-1,
    ),
    (
        "1e-4-auxtail",
        1e-4,
        None,
        Some(0.1),
        254609,
        -5.51429170236241384e-1,
    ),
    (
        "1e-4-fock-auxtail",
        1e-4,
        Some(1.0),
        Some(0.1),
        300031,
        -5.52008856151406824e-1,
    ),
];

#[test]
fn incore_assembly_matches_the_dense_gram_and_the_recorded_values() {
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/alkane_6.xyz",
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
    let vvhv = build_vvhv(&mol, &obs, &obs_bs, &rhf).unwrap();
    let base = AmplitudeLmp2Config {
        frozen_core: 6,
        ..Default::default()
    };
    let lb = assemble_basis(&mol, &obs, &dfbs, op, &rhf, &base, &vvhv).unwrap();
    let (no, nv) = (lb.no, lb.nv);
    // the independent route: explicit L⁻¹, one dense GEMM, the full Gram
    let bt = metric_inverse_sqrt(&lb.v2c, op).unwrap().dot(&lb.b_flat);
    let j_dense = bt.t().dot(&bt);
    let jmax = j_dense.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let mut record = Vec::new();
    for &(label, eps, fock, tail, n_rec, e_rec) in CASES {
        let (rg, _, _, _) =
            assemble_ragged_direct_aux(&mol, &dfbs, op, &lb, eps, 1.0, None, None, tail, fock)
                .unwrap();
        let mut worst = 0.0f64;
        let mut kept = 0usize;
        for (p, pb) in rg.pairs.iter().enumerate() {
            for (r, &a) in pb.da.iter().enumerate() {
                for (c, &b) in pb.db.iter().enumerate() {
                    if !pb.pat[r * pb.db.len() + c] {
                        continue;
                    }
                    kept += rg.orders(p);
                    // the aux tail drops rows by design; only the full-aux
                    // configurations are compared element by element
                    if tail.is_none() {
                        let d = (pb.j_blk[(r, c)] - j_dense[(pb.i * nv + a, pb.j * nv + b)]).abs();
                        worst = worst.max(d);
                    }
                }
            }
        }
        let e = pattern_energy(&rg, &lb.f_oo);
        eprintln!(
            "PIN {label}: kept={kept} e={e:.17e} max|dJ|/max|J|={:.3e}",
            worst / jmax
        );
        record.push((label, kept, e, worst / jmax, n_rec, e_rec));
    }
    assert!(no > 4 && kept_nonvacuous(&record), "fixture too small");
    for (label, kept, e, rel, n_rec, e_rec) in record {
        assert!(
            rel < 1e-13,
            "{label}: block values off the dense Gram by {rel:.3e}"
        );
        assert_eq!(kept, n_rec, "{label}: retained count changed");
        let bar = recorded_bar();
        assert!(
            (e - e_rec).abs() < bar,
            "{label}: energy {e:.17e} vs recorded {e_rec:.17e} (bar {bar:e})"
        );
    }
}

/// The recorded-value bar: 1e-12 under `FERRIC_LMP2_PIN_BIT_EXACT=1`, else
/// the cross-machine 1e-10 (module doc).
fn recorded_bar() -> f64 {
    if std::env::var("FERRIC_LMP2_PIN_BIT_EXACT").is_ok_and(|v| v == "1") {
        1e-12
    } else {
        1e-10
    }
}

fn kept_nonvacuous(rec: &[(&str, usize, f64, f64, usize, f64)]) -> bool {
    // a finite-ε case must drop something, or the mask is not exercised
    rec.iter().any(|r| r.0 == "1e-3-fock" && r.1 < rec[0].1)
}

fn pattern_energy(rg: &Ragged, f_oo: &ndarray::Array2<f64>) -> f64 {
    let (t, _, _, conv, _) = solve_ragged(rg, f_oo, 1e-11, 2000).unwrap();
    assert!(conv, "pattern solve did not converge");
    hylleraas_energy(rg, f_oo, None, &t).unwrap()
}

/// Integral-direct arm (`lmp2_direct::assemble_ragged_direct_local_screened`),
/// pinned across the stage-5 overhead changes of 2026-12-05 (`fit_domain_group`:
/// lower-triangle V_DD gather, no per-pair column copies). Same factorization
/// and the same products, so per configuration the retained count must equal
/// the recorded value exactly, the retained-element sums Σ |J| and Σ J² to the
/// recorded bar (relative) and the pattern energy to it in Ha. Count, Σ J² and
/// energy were recorded from the code before the change (37c375c42 + the
/// in-core change 0149d7c51; the direct path was untouched by it).
///
/// Σ |J|, not the signed Σ J: an element J_ab of pair (i,j) changes sign with
/// the arbitrary sign of any of the four localized orbitals, so the signed sum
/// measures the orbital phase convention, not the assembly. The batch's SCF
/// changes moved the RHF reference in the last bits, flipped some phases, and moved
/// the signed Σ J of d-eps0-fock from 10.162 to 8.424 while count, Σ J² and
/// energy stayed within 2e-14 (fix-testfix, 2026-12-06). Σ |J| was recorded
/// at batch/perf-2026-12-05 32373bd82, where those three still match the
/// 37c375c42 recording. Octane, production maps: many domain groups,
/// pairs whose candidate set is a strict subset of an occupied's group
/// column union, and (κ screen on, Fock screen off) the own-domain W reuse.
///
/// Mutation (seen to fail, see the commit): reading pair (i,j)'s `W_j`
/// columns at `W_i`'s offset fails every arm.
type DirectCase = (
    &'static str,
    f64,
    Option<f64>,
    Option<f64>,
    usize,
    f64,
    f64,
    f64,
);

/// (label, eps, fock_screen, virt_schwarz_kappa, kept, Σ |J|, Σ J², pattern E),
/// recorded on 2026-12-25 with the atoms' own complement as hard virtuals
/// (kept before at finite eps: 470383, 56434, 395539). The eps = 0 energy
/// depends on the virtuals through the distance maps alone.
const DIRECT_CASES: &[DirectCase] = &[
    (
        "d-eps0-fock",
        0.0,
        Some(1.0),
        None,
        3515327,
        2.01147294216278084e2,
        1.65253063298771607e0,
        -7.35053245622744766e-1,
    ),
    (
        "d-1e-4-fock",
        1e-4,
        Some(1.0),
        None,
        463857,
        1.79868980568133026e2,
        1.65179843539012827e0,
        -7.34057488180120843e-1,
    ),
    (
        "d-1e-3-fock",
        1e-3,
        Some(1.0),
        None,
        57187,
        1.13172484171561109e2,
        1.62829604751863988e0,
        -7.13189399632236265e-1,
    ),
    (
        "d-1e-4-plain",
        1e-4,
        None,
        None,
        389733,
        1.76164007847426547e2,
        1.65152401109120106e0,
        -7.33185697568526584e-1,
    ),
    (
        "d-1e-4-kappa",
        1e-4,
        None,
        Some(1.0),
        389733,
        1.76164007847426632e2,
        1.65152401109119706e0,
        -7.33185697568525585e-1,
    ),
];

#[test]
fn direct_assembly_matches_the_recorded_values() {
    use ferric_mp2::lmp2_amplitude::{checked_vvhv, localized_spaces_lambda};
    use ferric_mp2::lmp2_direct::{assemble_ragged_direct_local_screened, DirectConfig};
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/alkane_8.xyz",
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
    let cfg = AmplitudeLmp2Config::production(1e-4, 8, None);
    let (vvhv, _) = checked_vvhv(&mol, &obs, &obs_bs, &rhf, "pin").unwrap();
    let spaces =
        localized_spaces_lambda(&mol, &obs, &rhf, 8, &vvhv, cfg.lambda_boys_spec()).unwrap();
    let recording = std::env::var_os("FERRIC_PIN_RECORD").is_some();
    for &(label, eps, fock, kappa, n_rec, s1_rec, s2_rec, e_rec) in DIRECT_CASES {
        let dcfg = DirectConfig {
            virt_schwarz_kappa: kappa,
            ..DirectConfig::production()
        };
        let (rg, _, st) = assemble_ragged_direct_local_screened(
            &mol,
            &obs,
            &dfbs,
            op,
            &spaces,
            eps,
            1.0,
            cfg.pair_gate_cal,
            &dcfg,
            fock,
            None,
        )
        .unwrap();
        let (mut kept, mut s1, mut s2) = (0usize, 0.0f64, 0.0f64);
        for (p, pb) in rg.pairs.iter().enumerate() {
            let orders = rg.orders(p);
            for (x, &on) in pb.j_blk.iter().zip(&pb.pat) {
                if on {
                    kept += orders;
                    s1 += orders as f64 * x.abs();
                    s2 += orders as f64 * x * x;
                }
            }
        }
        let e = pattern_energy(&rg, &spaces.f_oo);
        eprintln!(
            "PIN {label}: kept={kept} s1={s1:.17e} s2={s2:.17e} e={e:.17e} groups={} \
             occ/group={:.2} trsm={} reused={} cand={:.1}/{}",
            st.n_pair_groups,
            st.n_distinct_occ_per_group,
            st.n_trsm,
            st.n_w_reused,
            st.virt_cand_mean,
            st.virt_cand_max
        );
        if recording {
            continue;
        }
        assert!(st.n_pair_groups > 4, "{label}: too few domain groups");
        if kappa.is_some() {
            assert!(st.n_w_reused > 0, "{label}: reuse arm inert");
        }
        assert_eq!(kept, n_rec, "{label}: retained count changed");
        let bar = recorded_bar();
        assert!(
            (s1 - s1_rec).abs() <= bar * s1_rec.abs(),
            "{label}: Σ|J| {s1:.17e} vs {s1_rec:.17e} (bar {bar:e})"
        );
        assert!(
            (s2 - s2_rec).abs() <= bar * s2_rec,
            "{label}: ΣJ² {s2:.17e} vs {s2_rec:.17e} (bar {bar:e})"
        );
        assert!(
            (e - e_rec).abs() < bar,
            "{label}: energy {e:.17e} vs recorded {e_rec:.17e} (bar {bar:e})"
        );
    }
}
