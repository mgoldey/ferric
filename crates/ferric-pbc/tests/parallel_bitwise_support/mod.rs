//! Shared harness of `pbc_parallel_bitwise.rs` (per-commit canaries) and
//! `validation_pbc_parallel_bitwise.rs` (weekly): the fixtures, the bitwise
//! comparison helpers and every test body, parameterised by the thread
//! counts (and, where a canary shrinks it, the fixture) so the full anchors
//! and their canaries run the SAME code. The construction under test and
//! what each anchor guards are documented in `pbc_parallel_bitwise.rs`.
#![allow(dead_code)]

use crate::common::*;
use ferric_core::basis::{self, BasisSet, Shell};
use ferric_core::ecp::{EcpDef, EcpShell, EcpTerm};
use ferric_core::mol::{Atom, Molecule};
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_pbc::dense_aft::{
    DenseAftEri, ExxDiv, DEFAULT_DENSE_AFT_MAX_BYTES, DEFAULT_DENSE_AFT_PRECISION,
};
use ferric_pbc::dft::{gamma_uks, GammaUksConfig, PeriodicGridConfig};
use ferric_pbc::ecp::{
    periodic_ecp_gradient_with, EcpGradMutation, PeriodicEcpConfig, PeriodicEcpGradient,
};
use ferric_pbc::grad::{
    gamma_rhf_gradient_rsgdf, gamma_uks_gradient_rsgdf, overlap_kinetic_force_walk,
    GammaGradConfig, GammaGradient, GradMutation, RsGdfGradSource,
};
use ferric_pbc::hcore::kpoint::{
    overlap_kinetic_kpts_parallel_and_serial, periodic_hcore_kpts,
    sr_attraction_kpts_parallel_and_serial,
};
use ferric_pbc::hcore::{
    overlap_kinetic_parallel_and_serial, periodic_hcore, sr_attraction_parallel_and_serial,
    PeriodicHcore, PeriodicHcoreConfig, SrAttractionParts, SrBound, DEFAULT_HCORE_PRECISION,
};
use ferric_pbc::kgrad::{
    kpoint_rhf_gradient, KGradConfig, KGradJk, KGradMutation, KGradient, KRsGdfGradSource,
};
use ferric_pbc::kpts::KPointMesh;
use ferric_pbc::kscf::{
    solve_krhf, solve_krhf_injected, KJkKind, KPointInjection, KRhfConfig, KScfConfig,
};
use ferric_pbc::kstress::{kpoint_rhf_stress, KStress, KStressConfig, KStressJk};
use ferric_pbc::lattice::Cell;
use ferric_pbc::pair_ft::residues::{
    pair_ft_residues_chunked_serial_oracle, pair_ft_residues_chunked_timed,
};
use ferric_pbc::pair_ft::{
    pair_ft_bytes_per_g, pair_ft_chunked_serial_oracle, pair_ft_chunked_timed, pair_ft_with_thresh,
    CTR_LARGEST_GROUP, CTR_PARTIAL_WINDOW, CTR_PHASE_DIRECT_SITES, CTR_PHASE_SPLIT_SITES,
    CTR_SITES, CTR_SURVIVORS, DEFAULT_PAIR_FT_THRESH,
};
use ferric_pbc::rsgdf::kpoint::{
    add_exchange_grouped_and_serial, sr_bins_parallel_and_serial, sr_sums_gamma_and_single_bin,
    KRsGdf, KRsGdfConfig, SrBinsParts,
};
use ferric_pbc::rsgdf::{
    exchange_aux_groups, exchange_grouped_and_serial, lr_sums_parallel_and_serial, RangeSplit,
    RsGdf, RsGdfConfig, EXCHANGE_AUX_GROUPS,
};
use ferric_pbc::sr_rotation::SrColumnRotation;
use ferric_pbc::stress::{gamma_rhf_stress_rsgdf, GammaStress, GammaStressConfig, StressMutation};
use ferric_pbc::timing::PbcTimings;
use ferric_pbc::uhf::GammaUhfIntegrals;
use ferric_scf::fock::KBuilder;
use ndarray::{Array2, Array3, ShapeBuilder};
use num_complex::Complex64;
use std::collections::HashMap;

pub const THREADS: [usize; 3] = [1, 2, 6];
pub const HCORE_OMEGA: f64 = 0.8;
pub const AMPLE: usize = 1 << 30;
/// `pbc_rsgdf.rs` H2_PROTO_DE (cc-pvdz-ri, exxdiv none).
pub const H2_RI_DE_NONE: f64 = -1.974228505452e-06;
/// `pbc_krsgdf.rs` TRI_112_JKFIT (exxdiv none) and its tolerance.
pub const TRI_112_JKFIT_NONE: f64 = -1.5876606977729906;
pub const PIN_TOL: f64 = 1e-9;

/// Runs `f` inside a fresh rayon pool of `n` threads and returns its result.
pub fn in_pool<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .expect("rayon pool")
        .install(f)
}

pub fn gdf_cfg() -> RsGdfConfig {
    RsGdfConfig {
        omega: 1.0,
        exxdiv: ExxDiv::None,
        budget_bytes: Some(AMPLE),
        ..Default::default()
    }
}

/// Number of elements whose bits differ (dims asserted equal).
pub fn bit_diffs(a: &Array2<f64>, b: &Array2<f64>) -> usize {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// Asserts that `a` and `b` agree in every bit (see [`bit_diffs`]); `what`
/// labels a failure.
pub fn assert_bitwise(a: &Array2<f64>, b: &Array2<f64>, what: &str) {
    let d = bit_diffs(a, b);
    assert_eq!(d, 0, "{what}: {d} of {} elements differ in bits", a.len());
}

/// Number of complex elements whose bits (re or im) differ.
pub fn cbit_diffs(a: &Array2<Complex64>, b: &Array2<Complex64>) -> usize {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.re.to_bits() != y.re.to_bits() || x.im.to_bits() != y.im.to_bits())
        .count()
}

pub fn assert_cbitwise(a: &[Array2<Complex64>], b: &[Array2<Complex64>], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: matrix counts");
    for (k, (x, y)) in a.iter().zip(b).enumerate() {
        let d = cbit_diffs(x, y);
        assert_eq!(
            d,
            0,
            "{what}[{k}]: {d} of {} elements differ in bits",
            x.len()
        );
    }
}

pub fn assert_bins_bitwise(a: &[Array2<f64>], b: &[Array2<f64>], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: bin counts");
    for (r, (x, y)) in a.iter().zip(b).enumerate() {
        assert_bitwise(x, y, &format!("{what} bin {r}"));
    }
}

/// Bins holding at least one non-zero element.
pub fn live_bins(bins: &[Array2<f64>]) -> usize {
    bins.iter().filter(|m| m.iter().any(|x| *x != 0.0)).count()
}

/// ≥ 8 ordered shell pairs per thread at the largest pool of `threads` (the
/// canaries' smaller fixtures at 2 threads; the full anchors use
/// [`assert_split_binds`]).
pub fn assert_split_binds_at(prep: &PreparedBasis, threads: &[usize]) {
    let pairs = prep.nshells() * prep.nshells();
    let tmax = *threads.iter().max().unwrap();
    assert!(
        pairs >= 8 * tmax,
        "only {pairs} shell pairs: the {tmax}-thread split would not bind"
    );
}

/// ≥ 10 ordered shell pairs per thread at the largest pool.
pub fn assert_split_binds(prep: &PreparedBasis) {
    let pairs = prep.nshells() * prep.nshells();
    let tmax = *THREADS.iter().max().unwrap();
    assert!(
        pairs >= 10 * tmax,
        "only {pairs} shell pairs: the {tmax}-thread split would not bind"
    );
}

/// The full anchor: 4 H, STO-3G s + p (8 shells, 64 ordered pairs with
/// 1×1, 1×3, 3×3 blocks), jkfit aux (s/p/d on H), 1/2/6 threads.
pub fn rsgdf_sr_sums_are_bitwise_across_threads_and_vs_serial_body() {
    rsgdf_sr_sums_case(
        &sp_basis_h(),
        &basis::bundled("def2-universal-jkfit").unwrap(),
        &THREADS,
    );
}

/// Gamma RS-GDF SR sums on the triclinic 4 H cell in orbital basis `bs`
/// and aux `aux_bs` at `threads`.
pub fn rsgdf_sr_sums_case(bs: &BasisSet, aux_bs: &BasisSet, threads: &[usize]) {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, bs);
    let aux = prep_for(&cell, aux_bs);
    assert_split_binds_at(&prep, threads);
    let cfg = gdf_cfg();
    let runs: Vec<[(Array2<f64>, Array2<f64>); 2]> = threads
        .iter()
        .map(|&n| {
            in_pool(n, || {
                sr_sums_gamma_and_single_bin(&cell, &prep, &aux, &cfg).expect("SR sums")
            })
        })
        .collect();
    let [(j2_ref, j3_ref), _] = &runs[0];
    assert!(j3_ref.iter().any(|x| *x != 0.0), "J3: vacuous");
    let nao = prep.nbasis();
    for (&n, [(j2g, j3g), (j2b, j3b)]) in threads.iter().zip(&runs) {
        // Parallel Gamma J3 (s2) vs the serial L-outer ordered walk, same
        // thread count: the serial μ ≤ ν rows, mirrored.
        assert_bitwise(
            j3g,
            &mirror_upper_pair_rows(j3b, nao),
            &format!("J3 parallel (s2) vs serial walk mirrored ({n} threads)"),
        );
        assert_bitwise(j2g, j2b, &format!("J2 vs binned walk ({n} threads)"));
        // Across thread counts.
        assert_bitwise(j3g, j3_ref, &format!("J3 at {n} vs 1 thread"));
        assert_bitwise(j2g, j2_ref, &format!("J2 at {n} vs 1 thread"));
    }
}

pub fn hcore_sr_attraction_is_bitwise_across_threads_and_vs_serial_body() {
    hcore_sr_attraction_case(&sp_basis_h(), &THREADS);
}

/// Gamma `V_SR` (production and tracked-screen cases) and the full Gamma
/// hcore on the triclinic 4 H cell in basis `bs` at `threads`.
pub fn hcore_sr_attraction_case(bs: &BasisSet, threads: &[usize]) {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, bs);
    assert_split_binds_at(&prep, threads);
    // (cand, screen, track): production; screened at a looser threshold with
    // the predicted-skip tracking (the SR screening study path).
    let cases = [
        (DEFAULT_HCORE_PRECISION, DEFAULT_HCORE_PRECISION, false),
        (DEFAULT_HCORE_PRECISION, 1e-8, true),
    ];
    for (cand, screen, track) in cases {
        let runs: Vec<[SrAttractionParts; 2]> = threads
            .iter()
            .map(|&n| {
                in_pool(n, || {
                    sr_attraction_parallel_and_serial(
                        &cell,
                        &prep,
                        HCORE_OMEGA,
                        cand,
                        screen,
                        SrBound::Derived,
                        track,
                    )
                    .expect("SR attraction")
                })
            })
            .collect();
        let tag = format!("screen {screen:e}, track {track}");
        let (v_ref, nt_ref, ns_ref, p_ref) = &runs[0][0];
        assert!(v_ref.iter().any(|x| *x != 0.0), "{tag}: V_SR vacuous");
        assert!(*nt_ref > 0);
        if track {
            let p = p_ref.as_ref().expect("tracked");
            assert!(
                p.iter().any(|x| *x > 0.0),
                "{tag}: nothing skipped, so the tracking path is vacuous"
            );
        }
        for (&n, [par, ser]) in threads.iter().zip(&runs) {
            let (v, nt, ns, pred) = par;
            let (vs, nts, nss, preds) = ser;
            // s2 (hcore module doc "Orbital-pair symmetry"): the serial
            // ordered loop's μ ≤ ν elements, mirrored; the parallel counts
            // are in ordered-pair units.
            assert_bitwise(
                v,
                &mirror_upper(vs),
                &format!("{tag}: V_SR parallel (s2) vs serial mirrored ({n} threads)"),
            );
            assert_bitwise(v, v_ref, &format!("{tag}: V_SR at {n} vs 1 thread"));
            assert_eq!((nt, ns), (nts, nss), "{tag}: counters vs serial");
            assert_eq!((nt, ns), (nt_ref, ns_ref), "{tag}: counters vs 1 thread");
            match (pred, preds, p_ref) {
                (None, None, None) => assert!(!track),
                (Some(p), Some(ps), Some(p1)) => {
                    assert_bitwise(
                        p,
                        &mirror_upper(ps),
                        &format!("{tag}: predicted vs serial mirrored ({n} threads)"),
                    );
                    assert_bitwise(p, p1, &format!("{tag}: predicted at {n} vs 1 thread"));
                }
                _ => panic!("{tag}: predicted presence differs"),
            }
        }
    }

    // The full Gamma hcore (V_SR symmetrised, V, h) across thread counts.
    let hcs: Vec<_> = threads
        .iter()
        .map(|&n| {
            in_pool(n, || {
                periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(HCORE_OMEGA))
                    .expect("hcore")
            })
        })
        .collect();
    for (&n, hc) in threads.iter().zip(&hcs) {
        assert_bitwise(
            &hc.v_sr,
            &hcs[0].v_sr,
            &format!("hcore V_SR at {n} vs 1 thread"),
        );
        assert_bitwise(&hc.h, &hcs[0].h, &format!("hcore h at {n} vs 1 thread"));
        assert_eq!(hc.n_sr_triplets, hcs[0].n_sr_triplets);
    }
}

pub fn rsgdf_rhf_energy_is_bitwise_across_threads_body() {
    let cell = h2_cell(4.0);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let cfg = gdf_cfg();
    let runs: Vec<(Array2<f64>, Array2<f64>, f64)> = THREADS
        .iter()
        .map(|&n| {
            in_pool(n, || {
                let hc =
                    periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(HCORE_OMEGA))
                        .expect("hcore");
                let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &cfg).expect("rsgdf");
                let e = gamma_rhf_jk(
                    &cell,
                    &prep,
                    &hc,
                    Box::new(gdf.j_builder()),
                    Box::new(gdf.k_builder()),
                )
                .energy;
                (hc.h.clone(), gdf.b().unwrap().to_owned(), e)
            })
        })
        .collect();
    let (h1, b1, e1) = &runs[0];
    for (&n, (h, b, e)) in THREADS.iter().zip(&runs) {
        assert_bitwise(h, h1, &format!("h at {n} vs 1 thread"));
        assert_bitwise(b, b1, &format!("B at {n} vs 1 thread"));
        // h and B are bitwise equal here, so a difference below would come
        // from the SCF driver itself, not from the SR walks.
        assert_eq!(
            e.to_bits(),
            e1.to_bits(),
            "RS-GDF RHF energy at {n} threads {e:.17e} vs 1 thread {e1:.17e}"
        );
    }

    // Nothing moved against the pinned fitting error.
    let hc =
        periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(HCORE_OMEGA)).expect("hcore");
    let eri = DenseAftEri::build(
        &cell,
        &prep,
        &hc.s,
        ExxDiv::None,
        DEFAULT_DENSE_AFT_PRECISION,
        DEFAULT_DENSE_AFT_MAX_BYTES,
    )
    .expect("dense AFT");
    let e_dense = gamma_rhf(&cell, &prep, &hc, &eri).energy;
    let de = e1 - e_dense;
    assert!(
        (de - H2_RI_DE_NONE).abs() < 1e-9,
        "RS-GDF fitting error {de:e} vs pinned {H2_RI_DE_NONE:e}"
    );
}

pub fn krsgdf_sr_bins_are_bitwise_across_threads_and_vs_serial_body() {
    krsgdf_sr_bins_case(
        &sp_basis_h(),
        &basis::bundled("def2-universal-jkfit").unwrap(),
        &THREADS,
    );
}

/// k-point residue-binned SR metric / 3-centre bins (MP 1×2×2) on the
/// triclinic 4 H cell in basis `bs`, aux `aux_bs`, at `threads`.
pub fn krsgdf_sr_bins_case(bs: &BasisSet, aux_bs: &BasisSet, threads: &[usize]) {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, bs);
    let aux = prep_for(&cell, aux_bs);
    assert_split_binds_at(&prep, threads);
    // Monkhorst-Pack, even N: pair images binned mod 2N = [1, 4, 4]
    // (R_L = 16), aux images mod N = [1, 2, 2] (R_T = 4).
    let mesh = KPointMesh::monkhorst_pack(&cell, [1, 2, 2]).unwrap();
    assert_eq!(mesh.residue_moduli(), [1, 4, 4]);
    let cfg = gdf_cfg();
    let runs: Vec<[SrBinsParts; 2]> = threads
        .iter()
        .map(|&n| {
            in_pool(n, || {
                sr_bins_parallel_and_serial(&cell, &prep, &aux, &mesh, &cfg).expect("SR bins")
            })
        })
        .collect();
    let (j2_ref, j3_ref, n2_ref, n3_ref) = &runs[0][0];
    assert_eq!((j2_ref.len(), j3_ref.len()), (4, 64));
    eprintln!(
        "live bins: J2 {} of 4, J3 {} of 64",
        live_bins(j2_ref),
        live_bins(j3_ref)
    );
    // Several bins in BOTH dimensions carry sums, so the bin index is live.
    assert!(
        live_bins(j2_ref) >= 2,
        "J2: only {} live bins",
        live_bins(j2_ref)
    );
    assert!(
        live_bins(j3_ref) >= 8,
        "J3: only {} live bins",
        live_bins(j3_ref)
    );
    let shells = shell_of(&prep);
    for (&n, [par, ser]) in threads.iter().zip(&runs) {
        let (j2p, j3p, n2p, n3p) = par;
        let (j2s, j3s, n2s, n3s) = ser;
        assert_bins_bitwise(j2p, j2s, &format!("J2 parallel vs serial ({n} threads)"));
        // J3 is the s2 walk: the serial ordered bins under the −r_L map.
        let j3x = kpair_s2_expected(j3s, prep.nbasis(), &shells, [1, 4, 4], [1, 2, 2]);
        assert_bins_bitwise(j3p, &j3x, &format!("J3 s2 vs serial mapped ({n} threads)"));
        assert_bins_bitwise(j2p, j2_ref, &format!("J2 at {n} vs 1 thread"));
        assert_bins_bitwise(j3p, j3_ref, &format!("J3 at {n} vs 1 thread"));
        assert_eq!(n2p, n2s, "metric counts vs serial ({n} threads)");
        assert!(n3p < n3s, "s2 computed {n3p} of the ordered {n3s} triplets");
        assert_eq!((n2p, n3p), (n2_ref, n3_ref), "counts at {n} vs 1 thread");
    }
}

/// The k-point SR walks are admitted with ONE task's scratch and widen into
/// the rest of the budget: the same verdict at 1 and 8 threads, refused a byte
/// below it, and the same bins at every width.
pub fn krsgdf_sr_admission_ignores_the_thread_count_body() {
    let cell = h2_cell(4.0);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let aux = prep_for(&cell, &et_sp_aux());
    assert!(aux.nshells().pow(2) > 8, "vacuous: few metric tasks");
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 3]).unwrap();
    // One task: R_T residues of an orbital shell pair times every aux
    // function, or of an aux shell pair.
    let widest = |p: &PreparedBasis| p.shell_dims().iter().copied().max().unwrap();
    let r_t = 3;
    let one = r_t * (widest(&prep).pow(2) * aux.nbasis()).max(widest(&aux).pow(2)) * 8;
    let run = |threads: usize, budget: usize| {
        let cfg = RsGdfConfig {
            budget_bytes: Some(budget),
            ..gdf_cfg()
        };
        in_pool(threads, || {
            sr_bins_parallel_and_serial(&cell, &prep, &aux, &mesh, &cfg)
        })
    };
    let [(j2, j3, ..), _] = run(1, AMPLE).expect("ample budget");
    assert!(live_bins(&j3) > 0, "vacuous J3");
    for threads in [1, 8] {
        assert!(run(threads, one - 1).is_err(), "{threads} threads");
        for budget in [one, 3 * one] {
            let what = format!("{threads} threads, {budget} bytes");
            let [(a, b, ..), _] = run(threads, budget).expect(&what);
            assert_bins_bitwise(&a, &j2, &what);
            assert_bins_bitwise(&b, &j3, &what);
        }
    }
}

pub fn hcore_kpts_sr_attraction_is_bitwise_across_threads_and_vs_serial_body() {
    hcore_kpts_sr_attraction_case(&sp_basis_h(), &THREADS);
}

/// `V_SR(k)` vs the frozen serial k loop and the full `h(k)` (MP 1×2×2) on
/// the triclinic 4 H cell in basis `bs` at `threads`.
pub fn hcore_kpts_sr_attraction_case(bs: &BasisSet, threads: &[usize]) {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, bs);
    assert_split_binds_at(&prep, threads);
    // Complex phases on two axes (MP, even N).
    let mesh = KPointMesh::monkhorst_pack(&cell, [1, 2, 2]).unwrap();
    let cfg = PeriodicHcoreConfig::with_omega(HCORE_OMEGA);
    type VsrRuns = [(Vec<Array2<Complex64>>, usize); 2];
    let runs: Vec<VsrRuns> = threads
        .iter()
        .map(|&n| {
            in_pool(n, || {
                sr_attraction_kpts_parallel_and_serial(&cell, &prep, &mesh, &cfg).expect("V_SR(k)")
            })
        })
        .collect();
    let (v_ref, nt_ref) = &runs[0][0];
    assert_eq!(v_ref.len(), 4);
    assert!(*nt_ref > 0);
    assert!(
        v_ref.iter().any(|m| m.iter().any(|z| z.im != 0.0)),
        "V_SR(k): no imaginary part, so the phases are vacuous"
    );
    for (&n, [(v, nt), (vs, nts)]) in threads.iter().zip(&runs) {
        // s2: the serial ordered loop's μ ≤ ν elements and their conjugates.
        let vx: Vec<_> = vs.iter().map(mirror_upper_herm).collect();
        assert_cbitwise(v, &vx, &format!("V_SR(k) s2 vs serial ({n} threads)"));
        assert_cbitwise(v, v_ref, &format!("V_SR(k) at {n} vs 1 thread"));
        // `nt` is the s2 walk's ordered-equivalent count.
        assert_eq!(nt, nts, "triplets vs serial ({n} threads)");
        assert_eq!(nt, nt_ref, "triplets at {n} vs 1 thread");
    }

    // The full h(k) across thread counts.
    let hks: Vec<_> = threads
        .iter()
        .map(|&n| {
            in_pool(n, || {
                periodic_hcore_kpts(&cell, &prep, &mesh, &cfg).expect("hcore k")
            })
        })
        .collect();
    for (&n, hk) in threads.iter().zip(&hks) {
        assert_cbitwise(&hk.h, &hks[0].h, &format!("h(k) at {n} vs 1 thread"));
        assert_eq!(hk.n_sr_triplets, hks[0].n_sr_triplets);
        assert_eq!(
            hk.n_sr_triplets_ordered, *nt_ref,
            "hcore vs oracle triplet count"
        );
        assert!(hk.n_sr_triplets < hk.n_sr_triplets_ordered);
    }
}

pub fn krsgdf_blocks_and_krhf_energy_are_bitwise_across_threads_body() {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, &sp_basis_h());
    let aux = prep_for(&cell, &basis::bundled("def2-universal-jkfit").unwrap());
    assert_split_binds(&prep);
    krsgdf_blocks_and_krhf_energy_case(
        &cell,
        &prep,
        &aux,
        &[[1, 1, 2], [1, 1, 3]],
        &THREADS,
        Some(TRI_112_JKFIT_NONE),
    );
}

/// Every `B(k, k')`, `h(k)` and the k-point RS-GDF RHF energy at `threads`
/// on each mesh of `meshes`; `pin_112`, when given, is the 1×1×2 energy pin.
pub fn krsgdf_blocks_and_krhf_energy_case(
    cell: &Cell,
    prep: &PreparedBasis,
    aux: &PreparedBasis,
    meshes: &[[usize; 3]],
    threads: &[usize],
    pin_112: Option<f64>,
) {
    let hcfg = PeriodicHcoreConfig::with_omega(HCORE_OMEGA);
    let kcfg = KRsGdfConfig {
        gdf: gdf_cfg(),
        mutation: None,
    };
    for &n_mesh in meshes {
        let mesh = KPointMesh::gamma_centred(cell, n_mesh).unwrap();
        let nk = mesh.nk();
        type Run = (Vec<Array2<Complex64>>, Vec<Array2<Complex64>>, f64);
        let runs: Vec<Run> = threads
            .iter()
            .map(|&n| {
                in_pool(n, || {
                    let hk = periodic_hcore_kpts(cell, prep, &mesh, &hcfg).expect("hcore k");
                    let gdf = KRsGdf::build(cell, prep, aux, &mesh, &hk.s, &kcfg).expect("krsgdf");
                    let blocks: Vec<Array2<Complex64>> =
                        (0..nk * nk).map(|kk| gdf.block(kk / nk, kk % nk)).collect();
                    let mut cfg = KRhfConfig::for_cell(cell, ExxDiv::None);
                    cfg.scf = KScfConfig {
                        energy_conv: 1e-13,
                        grad_conv: 1e-10,
                        ..Default::default()
                    };
                    cfg.hcore = hcfg;
                    cfg.jk = KJkKind::RsGdf;
                    cfg.rsgdf = kcfg;
                    let r = solve_krhf(cell, prep, Some(aux), &mesh, &cfg).expect("krhf");
                    assert!(r.converged, "{n_mesh:?} at {n} threads did not converge");
                    (hk.h, blocks, r.energy)
                })
            })
            .collect();
        let (h1, b1, e1) = &runs[0];
        if n_mesh == [1, 1, 3] {
            // (At N = 2 every phase is ±1 and B is real by construction.)
            assert!(
                b1.iter().any(|b| b.iter().any(|z| z.im != 0.0)),
                "{n_mesh:?}: B(k, k') all real, so the q phases are vacuous"
            );
        }
        for (&n, (h, b, e)) in threads.iter().zip(&runs) {
            let tag = format!("{n_mesh:?} at {n} vs 1 thread");
            assert_cbitwise(h, h1, &format!("h(k) {tag}"));
            assert_cbitwise(b, b1, &format!("B(k, k') {tag}"));
            // h and B are bitwise equal here, so a difference below would
            // come from the SCF driver itself, not from the SR walks.
            assert_eq!(
                e.to_bits(),
                e1.to_bits(),
                "k-point RS-GDF RHF energy {tag}: {e:.17e} vs {e1:.17e}"
            );
        }
        if let (Some(pin), [1, 1, 2]) = (pin_112, n_mesh) {
            assert!(
                (e1 - pin).abs() < PIN_TOL,
                "1x1x2 energy {e1:.16} vs pin {pin:.16}"
            );
        }
    }
}

// ======================================================================
// Force / stress derivative walks (ordered-parallel, `ferric_pbc::ordered`)
// ======================================================================

/// `pbc_grad_rsgdf.rs` TRI_MOVED (Bohr): the triclinic s+p cell its RHF
/// force anchor converges on.
pub const TRI_MOVED: [[f64; 3]; 4] = [
    [0.13, 0.25, 0.31],
    [0.02, 0.27, 1.66],
    [2.47, 2.41, 2.25],
    [3.52, 2.98, 2.71],
];
pub const H3_ATOMS: [[f64; 3]; 3] = [[0.3, 0.2, 0.1], [0.35, 0.12, 1.5], [1.6, 0.9, 0.7]];
pub const GRAD_OMEGA: f64 = 0.8;
pub const GRAD_HCORE_PRECISION: f64 = 1e-14;

pub fn grad_hcore_cfg() -> PeriodicHcoreConfig {
    PeriodicHcoreConfig {
        precision: GRAD_HCORE_PRECISION,
        ..PeriodicHcoreConfig::with_omega(GRAD_OMEGA)
    }
}

pub fn cell_of(pos: &[[f64; 3]], lattice: [[f64; 3]; 3], mult: usize) -> Cell {
    let mut mol = hydrogens(pos);
    mol.multiplicity = mult;
    Cell::new(mol, lattice).expect("cell")
}

pub fn assert_mat3_bitwise(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3], what: &str) {
    for x in 0..3 {
        for z in 0..3 {
            assert_eq!(
                a[x][z].to_bits(),
                b[x][z].to_bits(),
                "{what}: element ({x}, {z}) {:.17e} vs {:.17e}",
                a[x][z],
                b[x][z]
            );
        }
    }
}

pub fn nonzero(a: &Array2<f64>) -> bool {
    a.iter().any(|x| *x != 0.0)
}

/// A Gamma RS-GDF system: hcore, `build_for_gradient` fit and its aux.
pub struct GdfSys {
    pub cell: Cell,
    pub prep: PreparedBasis,
    pub hc: PeriodicHcore,
    pub aux: PreparedBasis,
    pub gdf: RsGdf,
}

pub fn gdf_sys(cell: Cell, bs: &BasisSet) -> GdfSys {
    let prep = prep_for(&cell, bs);
    let hc = periodic_hcore(&cell, &prep, &grad_hcore_cfg()).expect("hcore");
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let gdf = RsGdf::build_for_gradient(&cell, &prep, &aux, &hc.s, &gdf_cfg())
        .expect("RsGdf::build_for_gradient");
    GdfSys {
        cell,
        prep,
        hc,
        aux,
        gdf,
    }
}

impl GdfSys {
    pub fn src(&self) -> RsGdfGradSource<'_> {
        RsGdfGradSource {
            gdf: &self.gdf,
            aux: &self.aux,
            aux_jac: None,
        }
    }
}

pub fn ggcfg(m: Option<GradMutation>) -> GammaGradConfig {
    GammaGradConfig {
        budget_bytes: Some(AMPLE),
        mutation: m,
        ..Default::default()
    }
}

/// `[1, 2, 6 threads, serial oracle at 1 thread, serial oracle at 6
/// threads]` of `f(mutation)`.
pub fn thread_runs<R: Send>(f: impl Fn(bool) -> R + Sync) -> (Vec<R>, [R; 2]) {
    thread_runs_at(&THREADS, f)
}

/// The largest pool of `threads`.
pub fn tmax(threads: &[usize]) -> usize {
    *threads.iter().max().expect("a thread count")
}

/// `[f(false) at each of threads..., serial oracle at 1 thread, serial
/// oracle at the largest pool]`.
pub fn thread_runs_at<R: Send>(
    threads: &[usize],
    f: impl Fn(bool) -> R + Sync,
) -> (Vec<R>, [R; 2]) {
    let par = threads.iter().map(|&n| in_pool(n, || f(false))).collect();
    let ser = [in_pool(1, || f(true)), in_pool(tmax(threads), || f(true))];
    (par, ser)
}

/// Every piece of a Gamma force the ordered walks feed, bitwise.
pub fn assert_gamma_grad_bitwise(a: &GammaGradient, b: &GammaGradient, what: &str) {
    assert_bitwise(&a.grad, &b.grad, &format!("{what}: grad"));
    let (p, q) = (&a.parts, &b.parts);
    assert_bitwise(&p.vsr_basis, &q.vsr_basis, &format!("{what}: vsr_basis"));
    assert_bitwise(&p.vsr_nuc, &q.vsr_nuc, &format!("{what}: vsr_nuc"));
    assert_bitwise(&p.fit_orb_sr, &q.fit_orb_sr, &format!("{what}: fit_orb_sr"));
    assert_bitwise(&p.fit_aux_sr, &q.fit_aux_sr, &format!("{what}: fit_aux_sr"));
    assert_bitwise(
        &p.fit_metric_sr,
        &q.fit_metric_sr,
        &format!("{what}: fit_metric_sr"),
    );
    assert_bitwise(&p.ecp, &q.ecp, &format!("{what}: ecp"));
    assert_eq!(a.n_sr_triplets, b.n_sr_triplets, "{what}: SR triplets");
    match (&a.fit, &b.fit) {
        (Some(f), Some(g)) => {
            assert_eq!(
                (f.n_sr3_deriv, f.n_sr2_deriv),
                (g.n_sr3_deriv, g.n_sr2_deriv),
                "{what}: SR derivative counts"
            );
        }
        (None, None) => {}
        _ => panic!("{what}: fit diagnostics presence differs"),
    }
}

/// Ordered-parallel derivative walks: the Gamma RHF RS-GDF force (SR
/// attraction walk + fit SR 3-centre + SR metric) at 1/2/6 threads equals
/// the FROZEN serial walks (`GradMutation::SerialDerivWalks`) BIT FOR BIT,
/// and the serial oracle itself is thread-count independent. Every walk's
/// output is non-zero (no vacuous comparison).
pub fn gamma_rhf_rsgdf_force_is_bitwise_across_threads_and_vs_serial_walks_body() {
    let sys = gdf_sys(cell_of(&TRI_MOVED, TRI_A, 1), &sp_basis_h());
    assert_split_binds(&sys.prep);
    gamma_rhf_rsgdf_force_case(&sys, &THREADS);
}

/// The Gamma RHF RS-GDF force of `sys` at `threads` vs the frozen serial
/// walks (`GradMutation::SerialDerivWalks`) at 1 and the largest pool.
pub fn gamma_rhf_rsgdf_force_case(sys: &GdfSys, threads: &[usize]) {
    let g = sys
        .gdf
        .clone()
        .with_exxdiv(&sys.cell, ExxDiv::None)
        .unwrap();
    let scf = gamma_rhf_jk(
        &sys.cell,
        &sys.prep,
        &sys.hc,
        Box::new(g.j_builder()),
        Box::new(g.k_builder()),
    );
    let run = |serial: bool| {
        let m = serial.then_some(GradMutation::SerialDerivWalks);
        gamma_rhf_gradient_rsgdf(
            &sys.cell,
            &sys.prep,
            &grad_hcore_cfg(),
            &sys.hc,
            &sys.src(),
            &scf,
            ExxDiv::None,
            &ggcfg(m),
        )
        .expect("gamma_rhf_gradient_rsgdf")
    };
    let (par, ser) = thread_runs_at(threads, run);
    let r = &ser[0];
    assert!(nonzero(&r.parts.vsr_basis) && nonzero(&r.parts.vsr_nuc));
    let p = &r.parts;
    assert!(
        nonzero(&p.fit_orb_sr) && nonzero(&p.fit_aux_sr) && nonzero(&p.fit_metric_sr),
        "fit SR force vacuous"
    );
    let f = r.fit.as_ref().expect("fit diagnostics");
    assert!(f.n_sr3_deriv > 0 && f.n_sr2_deriv > 0);
    assert_gamma_grad_bitwise(
        &ser[1],
        r,
        &format!("serial oracle at {} vs 1 thread", tmax(threads)),
    );
    for (&n, g) in threads.iter().zip(&par) {
        assert_gamma_grad_bitwise(g, r, &format!("RHF RS-GDF force at {n} threads vs serial"));
    }
}

/// The same for an open-shell hybrid: H3 doublet UKS PBE0 on RS-GDF.
pub fn gamma_uks_rsgdf_force_is_bitwise_across_threads_and_vs_serial_walks_body() {
    let sys = gdf_sys(cell_of(&H3_ATOMS, cubic(4.5), 2), &pyscf_sto3g_h());
    let dft = GammaUksConfig {
        grid: PeriodicGridConfig {
            neighbour_cutoff: Some(8.0),
            ..PeriodicGridConfig::with_size(40, 50)
        },
        exxdiv: ExxDiv::None,
        ..GammaUksConfig::new("PBE0")
    };
    let r = gamma_uks(
        &sys.cell,
        &sys.prep,
        &sys.hc,
        GammaUhfIntegrals::RsGdf(&sys.gdf),
        &dft,
    )
    .expect("gamma_uks");
    assert!(r.scf.converged);
    let run = |serial: bool| {
        let m = serial.then_some(GradMutation::SerialDerivWalks);
        gamma_uks_gradient_rsgdf(
            &sys.cell,
            &sys.prep,
            &grad_hcore_cfg(),
            &sys.hc,
            &sys.src(),
            &r.scf,
            &dft,
            &ggcfg(m),
        )
        .expect("gamma_uks_gradient_rsgdf")
    };
    let (par, ser) = thread_runs(run);
    assert!(nonzero(&ser[0].parts.vsr_basis) && nonzero(&ser[0].parts.fit_orb_sr));
    assert_gamma_grad_bitwise(&ser[1], &ser[0], "serial oracle at 6 vs 1 thread");
    for (&n, g) in THREADS.iter().zip(&par) {
        assert_gamma_grad_bitwise(
            g,
            &ser[0],
            &format!("UKS PBE0 RS-GDF force at {n} threads vs serial"),
        );
    }
}

/// The Gamma UKS PBE force on RS-GDF at budgets tight enough that the G-vector
/// chunks are sized by what the budget has left: 1 and 8 threads give the same
/// bits, and whatever fits at 1 thread fits at 8. Catches: the XC chunks'
/// reservation (one per live worker) staying on the ledger after the XC pass.
pub fn gamma_uks_force_ignores_the_thread_count_at_a_tight_budget_body() {
    let sys = gdf_sys(
        cell_of(&[H3_ATOMS[0], H3_ATOMS[1]], cubic(4.0), 1),
        &pyscf_sto3g_h(),
    );
    let dft = GammaUksConfig {
        grid: PeriodicGridConfig {
            neighbour_cutoff: Some(8.0),
            ..PeriodicGridConfig::with_size(40, 50)
        },
        exxdiv: ExxDiv::None,
        ..GammaUksConfig::new("PBE")
    };
    let r = gamma_uks(
        &sys.cell,
        &sys.prep,
        &sys.hc,
        GammaUhfIntegrals::RsGdf(&sys.gdf),
        &dft,
    )
    .expect("gamma_uks");
    assert!(r.scf.converged);
    let run = |threads: usize, budget: usize| {
        in_pool(threads, || {
            gamma_uks_gradient_rsgdf(
                &sys.cell,
                &sys.prep,
                &grad_hcore_cfg(),
                &sys.hc,
                &sys.src(),
                &r.scf,
                &dft,
                &GammaGradConfig {
                    budget_bytes: Some(budget),
                    ..Default::default()
                },
            )
        })
    };
    // The least budget one thread runs in, to 1 %.
    let (mut lo, mut hi) = (1usize, AMPLE);
    while hi - lo > hi / 100 {
        let mid = lo + (hi - lo) / 2;
        if run(1, mid).is_ok() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    for budget in [hi, hi + hi / 8, hi + hi / 4, hi + hi / 2] {
        // `hcore::G_CHUNK_BYTES`: below it the chunk budget is what is left.
        assert!(budget < 64 << 20, "vacuous: {budget} bytes is not tight");
        let one = run(1, budget).expect("fits at one thread");
        let many = run(8, budget).expect("fits at one thread, so it must fit at 8");
        assert_gamma_grad_bitwise(&many, &one, &format!("8 vs 1 thread at {budget} bytes"));
    }
}

/// The RS-GDF stress: SR attraction strain + fit SR 3-centre and metric
/// strain walks, bitwise across threads and vs the serial walks.
pub fn gamma_rhf_rsgdf_stress_is_bitwise_across_threads_and_vs_serial_walks_body() {
    gamma_rhf_rsgdf_stress_case(
        &gdf_sys(cell_of(&TRI_MOVED, TRI_A, 1), &sp_basis_h()),
        &THREADS,
    );
}

/// The Gamma RS-GDF stress of `sys` at `threads` vs the frozen serial
/// strain walks (`StressMutation::SerialDerivWalks`).
pub fn gamma_rhf_rsgdf_stress_case(sys: &GdfSys, threads: &[usize]) {
    let g = sys
        .gdf
        .clone()
        .with_exxdiv(&sys.cell, ExxDiv::None)
        .unwrap();
    let scf = gamma_rhf_jk(
        &sys.cell,
        &sys.prep,
        &sys.hc,
        Box::new(g.j_builder()),
        Box::new(g.k_builder()),
    );
    let run = |serial: bool| {
        let cfg = GammaStressConfig {
            budget_bytes: Some(AMPLE),
            mutation: serial.then_some(StressMutation::SerialDerivWalks),
            ..Default::default()
        };
        gamma_rhf_stress_rsgdf(
            &sys.cell,
            &sys.prep,
            &grad_hcore_cfg(),
            &sys.hc,
            &sys.src(),
            &scf,
            ExxDiv::None,
            &cfg,
        )
        .expect("gamma_rhf_stress_rsgdf")
    };
    let (par, ser) = thread_runs_at(threads, run);
    let r = &ser[0];
    let nz = |m: &[[f64; 3]; 3]| m.iter().flatten().any(|x| *x != 0.0);
    assert!(nz(&r.parts.vsr) && nz(&r.parts.fit_j3_sr) && nz(&r.parts.fit_j2_sr));
    let check = |a: &GammaStress, what: &str| {
        assert_mat3_bitwise(&a.de_deps, &r.de_deps, &format!("{what}: dE/dε"));
        assert_mat3_bitwise(&a.parts.vsr, &r.parts.vsr, &format!("{what}: vsr"));
        assert_mat3_bitwise(
            &a.parts.fit_j3_sr,
            &r.parts.fit_j3_sr,
            &format!("{what}: j3_sr"),
        );
        assert_mat3_bitwise(
            &a.parts.fit_j2_sr,
            &r.parts.fit_j2_sr,
            &format!("{what}: j2_sr"),
        );
    };
    check(
        &ser[1],
        &format!("serial oracle at {} vs 1 thread", tmax(threads)),
    );
    for (&n, s) in threads.iter().zip(&par) {
        check(s, &format!("RS-GDF stress at {n} threads vs serial"));
    }
}

/// `pbc_kgrad.rs`'s even-tempered s+p aux on H.
pub fn et_sp_aux() -> BasisSet {
    let mut shells = Vec::new();
    for a in [4.7, 1.9, 0.75, 0.3] {
        shells.push(Shell {
            l: 0,
            pure: false,
            exponents: vec![a],
            coefficients: vec![1.0],
        });
    }
    for a in [1.25, 0.5] {
        shells.push(Shell {
            l: 1,
            pure: false,
            exponents: vec![a],
            coefficients: vec![1.0],
        });
    }
    let mut m = HashMap::new();
    m.insert(1, shells);
    BasisSet {
        name: "et-sp-aux-H".into(),
        shells: m,
        ecps: HashMap::new(),
    }
}

/// k-point RS-GDF RHF forces (the L-weighted SR attraction visitor, the
/// phase-folded SR 3-centre and metric walks) on H2 1×1×3: bitwise across
/// threads and vs the serial walks (`KGradMutation::SerialDerivWalks`).
pub fn kpoint_rhf_rsgdf_force_is_bitwise_across_threads_and_vs_serial_walks_body() {
    kpoint_rhf_rsgdf_force_case([1, 1, 3], &THREADS);
}

/// k-point RS-GDF RHF force of off-axis H2 (STO-3G, ET s+p aux, a = 4) on
/// the Gamma-centred `n_mesh` at `threads` vs the frozen serial walks.
pub fn kpoint_rhf_rsgdf_force_case(n_mesh: [usize; 3], threads: &[usize]) {
    let cell = cell_of(&[[0.3, 0.2, 0.1], [0.35, 0.12, 1.5]], cubic(4.0), 1);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let aux = prep_for(&cell, &et_sp_aux());
    let mesh = KPointMesh::gamma_centred(&cell, n_mesh).unwrap();
    let hk = periodic_hcore_kpts(&cell, &prep, &mesh, &grad_hcore_cfg()).expect("hcore k");
    let kcfg = KRsGdfConfig {
        gdf: gdf_cfg(),
        mutation: None,
    };
    let gdf = KRsGdf::build(&cell, &prep, &aux, &mesh, &hk.s, &kcfg).expect("KRsGdf");
    let inj = KPointInjection {
        s: hk.s.clone(),
        h: hk.h.clone(),
        vnn: hk.enn,
        jk: Box::new(gdf.jk_builder_with_madelung(0.0)),
    };
    let scf_cfg = KScfConfig {
        energy_conv: 1e-13,
        grad_conv: 1e-10,
        max_iter: 400,
        ..Default::default()
    };
    let scf = solve_krhf_injected(&cell, &mesh, &scf_cfg, inj).expect("k-RHF");
    assert!(scf.converged);
    let src = KRsGdfGradSource {
        gdf: &gdf,
        cfg: &kcfg,
        aux: &aux,
    };
    let run = |serial: bool| {
        let cfg = KGradConfig {
            budget_bytes: Some(AMPLE),
            mutation: serial.then_some(KGradMutation::SerialDerivWalks),
            ..Default::default()
        };
        kpoint_rhf_gradient(
            &cell,
            &prep,
            &mesh,
            &grad_hcore_cfg(),
            &hk,
            KGradJk::RsGdf(src),
            &scf,
            ExxDiv::None,
            &cfg,
        )
        .expect("kpoint_rhf_gradient")
    };
    let (par, ser) = thread_runs_at(threads, run);
    let r = &ser[0];
    assert!(nonzero(&r.parts.vsr_basis) && nonzero(&r.parts.vsr_nuc));
    let check = |a: &KGradient, what: &str| {
        assert_bitwise(&a.grad, &r.grad, &format!("{what}: grad"));
        assert_bitwise(
            &a.parts.vsr_basis,
            &r.parts.vsr_basis,
            &format!("{what}: vsr_basis"),
        );
        assert_bitwise(
            &a.parts.vsr_nuc,
            &r.parts.vsr_nuc,
            &format!("{what}: vsr_nuc"),
        );
        assert_eq!(a.n_sr_triplets, r.n_sr_triplets, "{what}: SR triplets");
    };
    check(
        &ser[1],
        &format!("serial oracle at {} vs 1 thread", tmax(threads)),
    );
    for (&n, g) in threads.iter().zip(&par) {
        check(g, &format!("k-point RS-GDF force at {n} threads vs serial"));
    }
}

/// k-point RS-GDF RHF STRESS (the phase-folded SR 3-centre / metric strain
/// walks, the per-q LR strain, the G = 0 volume terms, plus the one-electron
/// pass) on H2 1×1×3 at 1/2/6 rayon threads: every part and the total are
/// bit-identical. The SR strain walks are the ordered-parallel ones
/// ([`ferric_pbc::ordered`]; their Gamma twins are compared with the frozen
/// serial walks in `gamma_rhf_rsgdf_stress_…`; at k the weights are per-(l,t)
/// / per-t bins of the SAME walk), and the LR strain pass is serial by
/// construction, so any thread-count dependence would be a regression of that
/// ordering.
pub fn kpoint_rhf_rsgdf_stress_is_bitwise_across_threads_body() {
    kpoint_rhf_rsgdf_stress_bitwise(None, &THREADS);
}

/// The same with the RANGE SPLIT (kept-call SR strain walks of the split plan
/// with the phase-folded weights, the moved-aux and smooth-pair LR strain
/// passes): bit-identical across 1/2/6 threads.
pub fn kpoint_rhf_split_rsgdf_stress_is_bitwise_across_threads_body() {
    kpoint_rhf_rsgdf_stress_bitwise(Some(RangeSplit::new(1.0)), &THREADS);
}

/// k-point RS-GDF RHF stress of off-axis H2 1×1×3, every part bitwise across
/// `threads` (first entry the reference).
pub fn kpoint_rhf_rsgdf_stress_bitwise(split: Option<RangeSplit>, threads: &[usize]) {
    let cell = cell_of(&[[0.3, 0.2, 0.1], [0.35, 0.12, 1.5]], cubic(4.0), 1);
    let prep = prep_for(&cell, &pyscf_sto3g_h());
    let aux = prep_for(&cell, &et_sp_aux());
    let mesh = KPointMesh::gamma_centred(&cell, [1, 1, 3]).unwrap();
    let hcfg = grad_hcore_cfg().with_sr_column_rotation(SrColumnRotation::Off);
    let hk = periodic_hcore_kpts(&cell, &prep, &mesh, &hcfg).expect("hcore k");
    let kcfg = KRsGdfConfig {
        gdf: RsGdfConfig {
            sr_column_rotation: SrColumnRotation::Off,
            range_split: split,
            ..gdf_cfg()
        },
        mutation: None,
    };
    let gdf = KRsGdf::build(&cell, &prep, &aux, &mesh, &hk.s, &kcfg).expect("KRsGdf");
    assert_eq!(
        !gdf.stats().split_counters.is_empty(),
        split.is_some(),
        "the split path must run exactly when requested"
    );
    let inj = KPointInjection {
        s: hk.s.clone(),
        h: hk.h.clone(),
        vnn: hk.enn,
        jk: Box::new(gdf.jk_builder_with_madelung(0.0)),
    };
    let scf_cfg = KScfConfig {
        energy_conv: 1e-13,
        grad_conv: 1e-10,
        max_iter: 400,
        ..Default::default()
    };
    let scf = solve_krhf_injected(&cell, &mesh, &scf_cfg, inj).expect("k-RHF");
    assert!(scf.converged);
    let src = KRsGdfGradSource {
        gdf: &gdf,
        cfg: &kcfg,
        aux: &aux,
    };
    let run = || {
        kpoint_rhf_stress(
            &cell,
            &prep,
            &mesh,
            &hcfg,
            &hk,
            KStressJk::RsGdf(src),
            &scf,
            ExxDiv::None,
            &KStressConfig {
                budget_bytes: Some(AMPLE),
                ..Default::default()
            },
        )
        .expect("kpoint_rhf_stress")
    };
    let runs: Vec<KStress> = threads.iter().map(|&n| in_pool(n, run)).collect();
    let r = &runs[0];
    let nz = |m: &[[f64; 3]; 3]| m.iter().flatten().any(|x| *x != 0.0);
    assert!(
        nz(&r.parts.vsr) && nz(&r.parts.fit_j3_sr) && nz(&r.parts.fit_j2_sr),
        "the SR strain walks must be reachable"
    );
    let named = |s: &KStress| {
        [
            ("dE/dε", s.de_deps),
            ("vsr", s.parts.vsr),
            ("vlr", s.parts.vlr),
            ("fit_j3_sr", s.parts.fit_j3_sr),
            ("fit_j3_lr", s.parts.fit_j3_lr),
            ("fit_j2_sr", s.parts.fit_j2_sr),
            ("fit_j2_lr", s.parts.fit_j2_lr),
            ("fit_g0_overlap", s.parts.fit_g0_overlap),
            ("fit_j3_g0_volume", s.parts.fit_j3_g0_volume),
            ("fit_j2_g0_volume", s.parts.fit_j2_g0_volume),
        ]
    };
    for (&n, s) in threads.iter().zip(&runs).skip(1) {
        for ((name, a), (_, b)) in named(s).iter().zip(named(r)) {
            assert_mat3_bitwise(
                a,
                &b,
                &format!("k RS-GDF stress {name} at {n} threads vs 1"),
            );
        }
    }
}

// ------------------------------------------------ periodic ECP force term

/// `pbc_grad_ecp.rs` fixtures (compact H–I, LANL2DZ ECP on I).
pub fn norm_shell(l: i32, exps: &[f64], coefs: &[f64]) -> Shell {
    let lf = l as f64;
    let mut s = 0.0;
    for (a, ca) in exps.iter().zip(coefs) {
        for (b, cb) in exps.iter().zip(coefs) {
            s += ca * cb * (2.0 * (a * b).sqrt() / (a + b)).powf(lf + 1.5);
        }
    }
    Shell {
        l,
        pure: false,
        exponents: exps.to_vec(),
        coefficients: coefs.iter().map(|c| c / s.sqrt()).collect(),
    }
}

pub fn lanl2dz_i_ecp() -> EcpDef {
    let ch = |l: i32, t: &[(i32, f64, f64)]| EcpShell {
        angular_momentum: l,
        terms: t
            .iter()
            .map(|&(n, z, d)| EcpTerm {
                coef: d,
                r_exp: n,
                gexp: z,
            })
            .collect(),
    };
    EcpDef {
        n_core: 46,
        shells: vec![
            ch(
                3,
                &[
                    (0, 1.0715702, -0.0747621),
                    (1, 44.1936028, -30.0811224),
                    (2, 12.9367609, -75.3722721),
                    (2, 3.1956412, -22.0563758),
                    (2, 0.8589806, -1.6979585),
                ],
            ),
            ch(
                0,
                &[
                    (0, 127.9202670, 2.9380036),
                    (1, 78.6211465, 41.2471267),
                    (2, 36.5146237, 287.8680095),
                    (2, 9.9065681, 114.3758506),
                    (2, 1.9420086, 37.6547714),
                ],
            ),
            ch(
                1,
                &[
                    (0, 13.0035304, 2.2222630),
                    (1, 76.0331404, 39.4090831),
                    (2, 24.1961684, 177.4075002),
                    (2, 6.4053433, 77.9889462),
                    (2, 1.5851786, 25.7547641),
                ],
            ),
            ch(
                2,
                &[
                    (0, 40.4278108, 7.0524360),
                    (1, 28.9084375, 33.3041635),
                    (2, 15.6268936, 186.9453875),
                    (2, 4.1442856, 71.9688361),
                    (2, 0.9377235, 9.3630657),
                ],
            ),
        ],
    }
}

pub fn hi_compact_basis() -> BasisSet {
    let mut shells = HashMap::new();
    shells.insert(
        1,
        vec![norm_shell(
            0,
            &[3.42525091, 0.62391373, 0.1688554],
            &[0.15432897, 0.53532814, 0.44463454],
        )],
    );
    shells.insert(
        53,
        vec![
            norm_shell(0, &[0.4653], &[1.0]),
            norm_shell(1, &[0.32], &[1.0]),
        ],
    );
    let mut ecps = HashMap::new();
    ecps.insert(53, lanl2dz_i_ecp());
    BasisSet {
        name: "HI-compact".into(),
        shells,
        ecps,
    }
}

pub fn hi_cell(bs: &BasisSet) -> Cell {
    let atom = |symbol: &str, z: i32, r: [f64; 3]| Atom {
        symbol: symbol.into(),
        z,
        x: r[0],
        y: r[1],
        zpos: r[2],
        ghost: false,
        n_core_ecp: 0,
    };
    let mut mol = Molecule {
        atoms: vec![
            atom("H", 1, [0.3, 0.2, 0.4]),
            atom("I", 53, [0.9, -0.4, 3.3]),
        ],
        charge: 0,
        multiplicity: 1,
    };
    mol.apply_ecp(bs);
    let a = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 7.0]];
    Cell::new(mol, a).expect("HI cell")
}

/// The periodic-ECP force term (one ECP derivative block per orbital image,
/// every addend replayed serially): bitwise across threads and vs the
/// frozen serial image loop (`EcpGradMutation::SerialImages`), on a fixed
/// symmetric density.
pub fn ecp_force_term_is_bitwise_across_threads_and_vs_serial_loop_body() {
    ecp_force_term_case(&THREADS);
}

/// The periodic-ECP force term at `threads` vs the frozen serial image loop.
pub fn ecp_force_term_case(threads: &[usize]) {
    let bs = hi_compact_basis();
    let cell = hi_cell(&bs);
    let prep = prep_for(&cell, &bs);
    let n = prep.nbasis();
    let d = Array2::from_shape_fn((n, n), |(i, j)| {
        let (a, b) = (i as f64, j as f64);
        0.3 * (1.1 * a + 0.7 * b).cos()
            + 0.3 * (1.1 * b + 0.7 * a).cos()
            + if i == j { 0.5 } else { 0.0 }
    });
    let ecfg = PeriodicEcpConfig::with_precision(GRAD_HCORE_PRECISION);
    let run = |serial: bool| {
        let m = serial.then_some(EcpGradMutation::SerialImages);
        periodic_ecp_gradient_with(&cell, &prep, &ecfg, &d, m)
            .expect("ECP gradient")
            .expect("cell has an ECP")
    };
    let (par, ser) = thread_runs_at(threads, run);
    let r = &ser[0];
    assert!(
        r.n_calls > 1,
        "only {} image(s): order is vacuous",
        r.n_calls
    );
    assert!(nonzero(&r.bra) && nonzero(&r.ket) && nonzero(&r.centre));
    let check = |a: &PeriodicEcpGradient, what: &str| {
        assert_bitwise(&a.grad, &r.grad, &format!("{what}: grad"));
        assert_bitwise(&a.bra, &r.bra, &format!("{what}: bra"));
        assert_bitwise(&a.ket, &r.ket, &format!("{what}: ket"));
        assert_bitwise(&a.centre, &r.centre, &format!("{what}: centre"));
        assert_eq!(
            (a.n_triples, a.n_triples_evaluated, a.n_calls),
            (r.n_triples, r.n_triples_evaluated, r.n_calls),
            "{what}: counts"
        );
    };
    check(
        &ser[1],
        &format!("serial oracle at {} vs 1 thread", tmax(threads)),
    );
    for (&nt, g) in threads.iter().zip(&par) {
        check(g, &format!("ECP force term at {nt} threads vs serial"));
    }
    // A mutant still flows through the parallel path (NoCentre drops it).
    let nc = in_pool(tmax(threads), || {
        periodic_ecp_gradient_with(&cell, &prep, &ecfg, &d, Some(EcpGradMutation::NoCentre))
            .unwrap()
            .unwrap()
    });
    assert!(!nonzero(&nc.centre), "NoCentre: centre part not dropped");
    assert_bitwise(&nc.bra, &r.bra, "NoCentre leaves bra untouched");
}

// ---------------------------------------------------------------------------
// LR pair FT: survivor-cached, shell-pair-parallel kernel (FINDINGS
// "Performance plan (research) — 2026-09-25" §5, "Pair-FT re-walk"), with
// the image-split phase (V2) and the per-site premultiplied F rows (V6).
//
// Construction under test: the primitive-pair screen is walked ONCE per
// call and cached per shell-group pair; every G chunk then runs in
// parallel over TASKS, each owning its pairs' row segments of P, written
// into output buffers REUSED (not re-zeroed) across chunks. Every element
// is a fixed function of (G, site list, term order), so production is BIT
// FOR BIT the same at 1/2/6 threads and chunked vs unchunked. It is NOT bit
// for bit the FROZEN pre-parallel kernels (`*_serial_oracle`, which re-walk
// the screen per chunk and evaluate e^{−iG·P_c} directly): it must agree
// with them elementwise within PAIR_FT_ORACLE_TOL (derivation there). What
// each test guards:
//
// * `pair_ft_kernels_match_frozen_serial_kernels_across_threads` — the
//   Gamma and the residue-binned kernels, s + Cartesian p + PURE d (the
//   cart→sph path), an unsorted G list with G = 0 (the |G| sort and the
//   scatter back), ≥ 3 chunks, on the IMAGE-SPLIT phase path (lattice G;
//   K = G + q with a common offset q), asserted via
//   `pair FT phase-split sites` > 0 and no direct-phase site. A survivor
//   list out of order, a window evaluated per chunk instead of over the
//   whole set, a dropped survivor that reached some G, a bucket mix-up, a
//   wrong image factor (sign, b/p, Miller index, the q offset), a pair-task
//   race or a missed write into a reused buffer (the chunks shrink from 7 G
//   to 6 G, so the last reuses a longer buffer's stale values) each break
//   it. Its G list ends (|G| <= 5.3) far inside every pair's window, so it
//   never takes the partial-window path (`0 < n_used < n_G`).
// * `pair_ft_kernels_match_frozen_serial_kernels_in_partial_windows`
//   — the same comparison on the same G directions scaled ×6 (|G| <= 31.6 /
//   35.4; still lattice points, Miller indices ×6, offset 6q), where the
//   p/d pairs' windows (|G| ≈ 17.5–20.8) and the s–p/d ones (≈ 27.3–29.5)
//   end INSIDE most chunks while the s–s ones (≈ 32–33.4) stay full;
//   asserts via `pair FT partial-window pair-chunks` that both kernels
//   really took that path. A nonzero written beyond a partial window (the
//   oracle has +0.0 there) breaks it. Both spd tests also assert that every
//   shell group is one shell (sites == survivors): they never share a site.
// * `pair_ft_kernels_match_frozen_serial_kernels_on_the_direct_phase` — the
//   G directions scaled ×1.5: NOT reciprocal-lattice points plus one offset
//   (half-integer Miller indices on odd rows), so the kernel must detect it
//   and take the DIRECT phase for every site (`pair FT direct-phase sites`
//   > 0, no split site). A detection that accepted this list (rounding the
//   Miller indices) moves elements by 0.31 (split_tolerance.py, M5).
// * `pair_ft_kernels_match_frozen_serial_kernels_with_general_contraction`
//   — the same comparison (G ×6, partial windows) on a GENERALLY CONTRACTED
//   basis: three s columns on one exponent set (one with zero coefficients,
//   as cc-pVDZ's third s) and two p columns on another, so the production
//   kernel groups shells, shares each site's phase/E/F values and the V6
//   products between the member shell pairs (whose coefficients, screens
//   and windows differ) and runs tasks over multi-shell bra groups. Asserts
//   survivors > sites and a group of 3 shells for both kernels. A site
//   value taken from the wrong member, an entry accumulated past its OWN
//   window (the site's is larger), a member mapped to the wrong accumulator
//   or AO rows/columns, or a wrong exp-table slot each break it.
// * `rsgdf_lr_sums_match_frozen_serial_across_threads` — the whole
//   RS-GDF LR stage (pair FT + aux FT + reused-buffer packing + the
//   row-blocked parallel J3 GEMMs, both terms per block, beside the J2
//   GEMMs) against the FROZEN serial stage at the SAME G chunks, with and
//   without the range split (moved-aux and smooth-pair LR passes): J2 (aux
//   only) bit for bit, J3 within LR_J3_REL_TOL, and both bit for bit across
//   threads.
// * `rsgdf_b_and_energy_are_bitwise_across_threads_with_several_lr_chunks` —
//   `RsGdf::build` under a budget that forces ≥ 3 LR chunks: J2 (via the fit
//   parts), B and the RHF energy at 1/2/6 threads, with and without split.
// ---------------------------------------------------------------------------

/// H: STO-3G s, Cartesian p (0.8) and a PURE d (0.9) — 3 shells per atom.
pub fn spd_basis_h() -> BasisSet {
    let mut s = BasisSet {
        name: "pbc-bitwise-spd-H".into(),
        shells: HashMap::new(),
        ecps: HashMap::new(),
    };
    let mut d = norm_shell(2, &[0.9], &[1.0]);
    d.pure = true;
    s.shells.insert(
        1,
        vec![
            norm_shell(
                0,
                &[3.42525091, 0.62391373, 0.1688554],
                &[0.15432897, 0.53532814, 0.44463454],
            ),
            norm_shell(1, &[0.8], &[1.0]),
            d,
        ],
    );
    s
}

/// H, generally contracted: three s columns on the STO-3G exponents (the
/// STO-3G contraction, a sign-changing one, and the diffuse primitive alone
/// with zero coefficients elsewhere, like cc-pVDZ's third s), two Cartesian p
/// columns on {1.2, 0.35} (the second the diffuse primitive alone) and a PURE
/// d (0.9): 6 shells, 3 shell groups per atom.
pub fn gc_basis_h() -> BasisSet {
    let mut s = BasisSet {
        name: "pbc-bitwise-gc-H".into(),
        shells: HashMap::new(),
        ecps: HashMap::new(),
    };
    let se = [3.42525091, 0.62391373, 0.1688554];
    let pe = [1.2, 0.35];
    let mut d = norm_shell(2, &[0.9], &[1.0]);
    d.pure = true;
    s.shells.insert(
        1,
        vec![
            norm_shell(0, &se, &[0.15432897, 0.53532814, 0.44463454]),
            norm_shell(0, &se, &[-0.3, 0.2, 1.0]),
            norm_shell(0, &se, &[0.0, 0.0, 1.0]),
            norm_shell(1, &pe, &[0.6, 0.5]),
            norm_shell(1, &pe, &[0.0, 1.0]),
            d,
        ],
    );
    s
}

/// `Σ m_i b_i` for `m ∈ {−2..=2}³` plus `shift`, in a deterministic
/// NON-|G|-sorted order (index permutation `i → 37 i mod 125`), G = 0 kept.
pub fn scrambled_gvecs(cell: &Cell, shift: [f64; 3]) -> Vec<[f64; 3]> {
    let b = cell.reciprocal();
    let mut all = Vec::new();
    for i in -2i32..=2 {
        for j in -2i32..=2 {
            for k in -2i32..=2 {
                let (i, j, k) = (i as f64, j as f64, k as f64);
                all.push([
                    i * b[0][0] + j * b[1][0] + k * b[2][0] + shift[0],
                    i * b[0][1] + j * b[1][1] + k * b[2][1] + shift[1],
                    i * b[0][2] + j * b[1][2] + k * b[2][2] + shift[2],
                ]);
            }
        }
    }
    let n = all.len();
    (0..n).map(|i| all[(37 * i) % n]).collect()
}

pub fn c3bit_diffs(a: &Array3<Complex64>, b: &Array3<Complex64>) -> usize {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.re.to_bits() != y.re.to_bits() || x.im.to_bits() != y.im.to_bits())
        .count()
}

/// Chunks of one chunked call: `(g0, [P_r])` in sink order.
pub type Chunks = Vec<(usize, Vec<Array3<Complex64>>)>;

/// Elementwise production-vs-FROZEN-oracle tolerance of the pair FT
/// (absolute; the test elements are O(1), max |P| = 2.44). DERIVED by an
/// operation-for-operation f64 replay of both kernels on exactly these
/// cells, bases and G lists (`prototypes/pbc/pair_ft_kernel/
/// split_tolerance.py`):
///
/// * CORRECT side: `Σ_terms |term| (|ΔU| + 8ε) ≤ 4.9e-15` per Cartesian
///   element (phase rounding of the split vs direct phase plus V6's
///   re-association; the realised coherent phase change is ≤ 4.2e-16), and
///   the WORST-CASE bound of the re-ordered sum `(n − 1) ε Σ|terms| ≤
///   6.4e-13` (≤ 1045 terms per element); ×4 for the pure-d transform on
///   both sides: ≤ 2.6e-12.
/// * MUTANT side (coherent element change, the smallest over the cases):
///   image factor conjugated 3.3e-4, `b/p` dropped 2.3e-4, `a/p` for `b/p`
///   3.3e-4, Miller index `m_0 + 1` 1.7e-2 (0.86 on the Gamma lists), the
///   split forced on the ×1.5 list 0.31.
///
/// 1e-11 sits ≥ 3.8× above the (pessimistic) correct bound and ≥ 2e7×
/// below every mutant.
pub const PAIR_FT_ORACLE_TOL: f64 = 1e-11;

/// `max_{r,m,n,g} max(|Δre|, |Δim|)` over two chunked calls, asserting the
/// same chunking and every difference finite.
pub fn chunks_max_diff(a: &Chunks, b: &Chunks, what: &str) -> f64 {
    assert_eq!(a.len(), b.len(), "{what}: chunk counts");
    let mut worst = 0.0_f64;
    for ((g0a, pa), (g0b, pb)) in a.iter().zip(b) {
        assert_eq!(g0a, g0b, "{what}: chunk offsets");
        assert_eq!(pa.len(), pb.len(), "{what}: bucket counts");
        for (x, y) in pa.iter().zip(pb) {
            assert_eq!(x.dim(), y.dim(), "{what}: chunk shapes");
            for (u, v) in x.iter().zip(y.iter()) {
                let d = (u.re - v.re).abs().max((u.im - v.im).abs());
                assert!(d.is_finite(), "{what}: non-finite difference {u} vs {v}");
                worst = worst.max(d);
            }
        }
    }
    worst
}

pub fn assert_chunks_close(a: &Chunks, b: &Chunks, what: &str) {
    let d = chunks_max_diff(a, b, what);
    assert!(
        d <= PAIR_FT_ORACLE_TOL,
        "{what}: max |production − oracle| = {d:.3e} > {PAIR_FT_ORACLE_TOL:.0e}"
    );
    eprintln!("{what}: max |production − oracle| = {d:.3e}");
}

pub fn assert_chunks_bitwise(a: &Chunks, b: &Chunks, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: chunk counts");
    for ((g0a, pa), (g0b, pb)) in a.iter().zip(b) {
        assert_eq!(g0a, g0b, "{what}: chunk offsets");
        assert_eq!(pa.len(), pb.len(), "{what}: bucket counts");
        for (r, (x, y)) in pa.iter().zip(pb).enumerate() {
            let d = c3bit_diffs(x, y);
            assert_eq!(
                d,
                0,
                "{what}: chunk g0 = {g0a}, bucket {r}: {d} of {} elements differ in bits",
                x.len()
            );
        }
    }
}

/// `v` with every component multiplied by `s` (`s = 1` is exact).
pub fn scaled(v: Vec<[f64; 3]>, s: f64) -> Vec<[f64; 3]> {
    v.into_iter()
        .map(|g| [g[0] * s, g[1] * s, g[2] * s])
        .collect()
}

/// Production chunked pair FT (Gamma and residue kernels): bit for bit at
/// 1/2/6 threads (and the unchunked entry point), and within
/// [`PAIR_FT_ORACLE_TOL`] of the FROZEN serial oracles, on `scrambled_gvecs`
/// scaled by `g_scale`, in basis `bs`. Returns the production runs' timings
/// (Gamma, residue) at 1 thread; their [`CTR_PARTIAL_WINDOW`] and phase-path
/// counts are asserted equal at every thread count.
pub fn pair_ft_case(bs: &BasisSet, g_scale: f64) -> (PbcTimings, PbcTimings) {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, bs);
    assert_split_binds(&prep);
    let n = prep.nbasis();
    let thresh = DEFAULT_PAIR_FT_THRESH;
    // 7 G per chunk: 125 G -> 18 chunks.
    let budget = 7 * pair_ft_bytes_per_g(n, 2);

    // --- Gamma kernel.
    let gv = scaled(scrambled_gvecs(&cell, [0.0; 3]), g_scale);
    assert!(gv.contains(&[0.0; 3]), "G = 0 missing");
    let gamma = |oracle: bool| -> (Chunks, PbcTimings) {
        let mut out: Chunks = Vec::new();
        let mut t = PbcTimings::default();
        let sink = |g0: usize, _: &[[f64; 3]], p: &Array3<Complex64>| {
            out.push((g0, vec![p.clone()]));
            Ok(())
        };
        let nc = if oracle {
            pair_ft_chunked_serial_oracle(&cell, &prep, &gv, thresh, budget, 0, sink)
        } else {
            pair_ft_chunked_timed(&cell, &prep, &gv, thresh, budget, 0, &mut t, sink)
        }
        .expect("pair FT");
        assert_eq!(nc, out.len());
        (out, t)
    };
    let oracle = in_pool(1, || gamma(true)).0;
    assert!(oracle.len() >= 3, "only {} G chunk(s)", oracle.len());
    assert!(
        oracle
            .iter()
            .all(|(_, p)| p[0].iter().any(|z| z.re != 0.0 || z.im != 0.0)),
        "a vacuous chunk"
    );
    let mut partial_gamma = Vec::new();
    let mut t_gamma = None;
    let mut prod_gamma: Option<Chunks> = None;
    for &nt in &THREADS {
        let (par, t) = in_pool(nt, || gamma(false));
        match &prod_gamma {
            None => assert_chunks_close(&par, &oracle, "Gamma pair FT vs frozen serial"),
            Some(p1) => {
                assert_chunks_bitwise(&par, p1, &format!("Gamma pair FT at {nt} vs 1 thread"))
            }
        }
        partial_gamma.push(counts(&t));
        t_gamma.get_or_insert(t);
        prod_gamma.get_or_insert(par);
    }
    let prod_gamma = prod_gamma.expect("a Gamma run");
    // The unchunked entry point is the same kernel over one chunk.
    let whole = in_pool(6, || {
        pair_ft_with_thresh(&cell, &prep, &gv, thresh).unwrap()
    });
    let mut g = 0usize;
    for (g0, p) in &prod_gamma {
        assert_eq!(*g0, g);
        let ng = p[0].dim().2;
        let slice = whole.slice(ndarray::s![.., .., g..g + ng]).to_owned();
        assert_eq!(c3bit_diffs(&slice, &p[0]), 0, "unchunked vs chunk at {g0}");
        g += ng;
    }

    // --- Residue-binned kernel at K = G + q (moduli differ per axis, so a
    // bucket mix-up in any dimension fails).
    let b = cell.reciprocal();
    let q = [
        0.3 * b[0][0] + 0.5 * b[2][0],
        0.3 * b[0][1] + 0.5 * b[2][1],
        0.3 * b[0][2] + 0.5 * b[2][2],
    ];
    let kv = scaled(scrambled_gvecs(&cell, q), g_scale);
    let moduli = [2, 1, 3];
    let kbudget = 7 * 6 * pair_ft_bytes_per_g(n, 2);
    let resid = |oracle: bool| -> (Chunks, PbcTimings) {
        let mut out: Chunks = Vec::new();
        let mut t = PbcTimings::default();
        let sink = |g0: usize, _: &[[f64; 3]], p: &[Array3<Complex64>]| {
            out.push((g0, p.to_vec()));
            Ok(())
        };
        let nc = if oracle {
            pair_ft_residues_chunked_serial_oracle(
                &cell, &prep, &kv, moduli, thresh, kbudget, 0, sink,
            )
        } else {
            pair_ft_residues_chunked_timed(
                &cell, &prep, &kv, moduli, thresh, kbudget, 0, &mut t, sink,
            )
        }
        .expect("residue pair FT");
        assert_eq!(nc, out.len());
        (out, t)
    };
    let roracle = in_pool(1, || resid(true)).0;
    assert!(roracle.len() >= 3, "only {} K chunk(s)", roracle.len());
    let live = roracle[0]
        .1
        .iter()
        .filter(|p| p.iter().any(|z| z.re != 0.0 || z.im != 0.0))
        .count();
    assert!(
        live >= 2,
        "only {live} live residue bucket(s): binning is vacuous"
    );
    let mut partial_resid = Vec::new();
    let mut t_resid = None;
    let mut prod_resid: Option<Chunks> = None;
    for &nt in &THREADS {
        let (par, t) = in_pool(nt, || resid(false));
        match &prod_resid {
            None => assert_chunks_close(&par, &roracle, "residue pair FT vs frozen serial"),
            Some(p1) => {
                assert_chunks_bitwise(&par, p1, &format!("residue pair FT at {nt} vs 1 thread"))
            }
        }
        partial_resid.push(counts(&t));
        t_resid.get_or_insert(t);
        prod_resid.get_or_insert(par);
    }
    // The window of a (pair, chunk) and the phase path of a site do not
    // depend on the thread count.
    for (what, v) in [("Gamma", &partial_gamma), ("residue", &partial_resid)] {
        assert!(
            v.iter().all(|&x| x == v[0]),
            "{what}: (partial-window, split, direct) counts differ across threads: {v:?}"
        );
    }
    (
        t_gamma.expect("a Gamma run"),
        t_resid.expect("a residue run"),
    )
}

/// `(partial windows, phase-split sites, direct-phase sites)` of a
/// production run.
pub fn counts(t: &PbcTimings) -> (u64, u64, u64) {
    (
        t.counter(CTR_PARTIAL_WINDOW).expect("window counter"),
        t.counter(CTR_PHASE_SPLIT_SITES).expect("split counter"),
        t.counter(CTR_PHASE_DIRECT_SITES).expect("direct counter"),
    )
}

/// Every site of both kernels took the image-split phase (`split`) or the
/// direct phase (`!split`), and at least one site was evaluated.
pub fn assert_phase_path(g: &PbcTimings, r: &PbcTimings, split: bool) {
    for (what, t) in [("Gamma", g), ("residue", r)] {
        let (_, ns, nd) = counts(t);
        let (reached, other) = if split { (ns, nd) } else { (nd, ns) };
        assert!(
            reached > 0 && other == 0,
            "{what}: {ns} phase-split and {nd} direct-phase sites; expected only {}",
            if split { "split" } else { "direct" }
        );
    }
}

/// `(survivors, sites, largest shell group)` of a production run.
pub fn sharing(t: &PbcTimings) -> (u64, u64, u64) {
    (
        t.counter(CTR_SURVIVORS).expect("survivor counter"),
        t.counter(CTR_SITES).expect("site counter"),
        t.counter(CTR_LARGEST_GROUP).expect("group counter"),
    )
}

/// The spd basis has one shell per group: no site is shared.
pub fn assert_no_sharing(t: &PbcTimings, what: &str) {
    let (surv, sites, largest) = sharing(t);
    assert!(
        surv > 0 && surv == sites && largest == 1,
        "{what}: {surv} survivors, {sites} sites, largest group {largest}"
    );
}

pub fn pair_ft_kernels_match_frozen_serial_kernels_across_threads_body() {
    let (g, r) = pair_ft_case(&spd_basis_h(), 1.0);
    assert_no_sharing(&g, "Gamma");
    assert_no_sharing(&r, "residue");
    assert_phase_path(&g, &r, true);
}

/// G scale of the direct-phase test: `1.5 Σ m_i b_i` has half-integer
/// Miller indices on odd rows (and `1.5 (G + q)` no common offset), so the
/// image split does not apply (Miller residual 6.4e14 of the acceptance
/// unit, `split_tolerance.py`).
pub const DIRECT_PHASE_G_SCALE: f64 = 1.5;

/// The comparison on a G list that is NOT reciprocal-lattice points plus
/// one offset: the kernel must detect it and evaluate every site with the
/// direct phase `e^{−iG·P_c}` (`plan.rs` module doc, "Phase").
pub fn pair_ft_kernels_match_frozen_serial_kernels_on_the_direct_phase_body() {
    let (g, r) = pair_ft_case(&spd_basis_h(), DIRECT_PHASE_G_SCALE);
    assert_phase_path(&g, &r, false);
}

/// G scale of the partial-window test (see below).
pub const PARTIAL_WINDOW_G_SCALE: f64 = 6.0;

/// The same comparison where the per-pair G window ends INSIDE the
/// chunks, so production accumulates `0..n_used` and writes `+0.0` beyond it
/// (`plan.rs` module doc) — the path the unscaled test never takes.
///
/// Expectation from the screen (`g2max = 4p [ln(|cc| e^{−ab r²/p} / thresh)
/// + 10 + (la + lb) ln |G|max]`, largest at a pair's nearest image; thresh
/// 1e-15; `cc = c_a c_b (π/p)^{3/2}` with unit-normalised primitives):
///
/// * one-atom p–p (0.8 + 0.8): p = 1.6, cc = 2p = 3.2, ln(3.2e15) = 35.7;
///   at |G|max = 31.6, g2max = 6.4 (35.7 + 10 + 2 ln 31.6) ≈ 337, |G| ≈ 18.3.
/// * one-atom d–d (0.9 + 0.9): p = 1.8, cc = 4p²/3 = 4.32;
///   g2max = 7.2 (36.0 + 10 + 4 ln 31.6) ≈ 431, |G| ≈ 20.8.
/// * pairs with the contracted STO-3G s: the tight 3.425 primitive sets the
///   window, |G| ≈ 27.3–29.5 against p/d, ≈ 32–33.4 for s–s (p = 6.85).
///
/// Unscaled, |G|max = 5.3 (5.9 for K = G + q) and every window is full. Scaled
/// ×6 the G run to 31.6 (35.4), so every pair involving only p/d shells and
/// the s–p/d pairs end inside the range while the s–s pairs stay full; the
/// scrambled order (index `37 i mod 125`) mixes small and large |G| in each
/// 7-G chunk, so the windows fall INSIDE chunks (not only between them). A
/// replay of the screen over the 18 chunks × 144 shell pairs predicts 1816
/// (Gamma) and 1960 (residue) partial pair-chunks; the test only requires
/// > 0 for each kernel.
pub fn pair_ft_kernels_match_frozen_serial_kernels_in_partial_windows_body() {
    let (g, r) = pair_ft_case(&spd_basis_h(), PARTIAL_WINDOW_G_SCALE);
    assert_no_sharing(&g, "Gamma");
    assert_no_sharing(&r, "residue");
    // ×6 keeps lattice points (Miller ×6, offset 6q): still the split.
    assert_phase_path(&g, &r, true);
    let partial = |t: &PbcTimings| t.counter(CTR_PARTIAL_WINDOW).expect("window counter");
    let (gamma, resid) = (partial(&g), partial(&r));
    assert!(
        gamma > 0,
        "Gamma kernel: no (pair, chunk) with 0 < n_used < n_G; the partial-window path is unreached"
    );
    assert!(
        resid > 0,
        "residue kernel: no (pair, chunk) with 0 < n_used < n_G; the partial-window path is unreached"
    );
}

/// The comparison on the generally contracted [`gc_basis_h`] with
/// the partial-window G scale: the production kernel's shared-site path
/// (shell groups of 3 s and 2 p columns; entries of one site with different
/// coefficients and windows, some of them zero; multi-shell bra-group tasks),
/// which the spd tests never reach (they assert sites == survivors).
pub fn pair_ft_kernels_match_frozen_serial_kernels_with_general_contraction_body() {
    let (g, r) = pair_ft_case(&gc_basis_h(), PARTIAL_WINDOW_G_SCALE);
    assert_phase_path(&g, &r, true);
    for (what, t) in [("Gamma", &g), ("residue", &r)] {
        let (surv, sites, largest) = sharing(t);
        assert!(
            sites > 0 && surv > sites,
            "{what}: {surv} survivors in {sites} sites: no site is shared, the grouped path is unreached"
        );
        assert_eq!(largest, 3, "{what}: the three s columns are not one group");
        assert!(
            t.counter(CTR_PARTIAL_WINDOW).expect("window counter") > 0,
            "{what}: no partial window"
        );
    }
}

/// `RsGdfConfig` of the LR tests: ω = 1, exxdiv none, `split` optional.
pub fn lr_cfg(split: Option<RangeSplit>, budget: usize) -> RsGdfConfig {
    RsGdfConfig {
        range_split: split,
        budget_bytes: Some(budget),
        ..gdf_cfg()
    }
}

/// Upper bound on the per-G bytes of every LR pass (`pair_ft` scratch plus
/// the moved-aux sink's, the largest of the three sinks).
pub fn lr_per_g_bound(prep: &PreparedBasis, aux: &PreparedBasis, lmax: usize) -> usize {
    let n = prep.nbasis();
    pair_ft_bytes_per_g(n, lmax) + 16 * n * n + 112 * aux.nbasis() + 64
}

/// Production-vs-FROZEN-oracle tolerance of `J3_LR`, relative to
/// `max |J3_LR|`. `J3_LR[mn, P] = Σ_G w(G) Re P_mn(G) A_P(G)*` (positive LR
/// Coulomb weights), so `|ΔJ3| ≤ max|ΔP| Σ_G w |A_P|`: with the pair FT's
/// elementwise bound (PAIR_FT_ORACLE_TOL's derivation: ≤ 2.6e-12 absolute
/// against max |P| 1.45 on this cell and basis, i.e. 1.8e-12 relative) the
/// relative change of J3 exceeds 1e-10 only if the G sum cancels by more
/// than 50× (`Σ_G w |P| |A| > 50 |J3|`). The phase mutants move image-
/// dependent P elements by 0.2–0.6 of max |P| at |G| ≤ 5.3 on this cell
/// (`split_tolerance.py` ×1 rows), i.e. J3 by O(1e-1) relative unless the
/// same 50×-plus cancellation hides them. Order-of-magnitude derived (the
/// aux side is not replayed); the elementwise pair-FT tests above carry the
/// tight bound.
pub const LR_J3_REL_TOL: f64 = 1e-10;

/// J3_LR between two G chunkings, relative to `max |J3_LR|`: a chunking
/// changes only the k-ranges of the accumulating GEMMs (issue #507 sizes
/// the chunk by `nao`). Measured 8.4e-16 (J3) and 1.3e-15 (J2) on this
/// cell (8 chunks vs one). Dropping every chunk after the first moves J3 by
/// 7.9e-7 relative (those chunks hold the small high-|G| tail), 6e6x above
/// this bar.
pub const LR_CHUNKING_REL_TOL: f64 = 1e-13;

/// Issue #507 anchor: the production LR sums do not depend on how the G
/// list is chunked (beyond GEMM summation order). Mutation ledger: a sink
/// that skips every chunk after the first (`_g0 > 0 => return` in
/// `Stage::lr_accumulate`'s sink) fails (J3 off by 4.2e-7 absolute).
pub fn rsgdf_lr_sums_are_invariant_to_the_g_chunking_body() {
    rsgdf_lr_g_chunking_case(&spd_basis_h(), 2, 8);
}

/// Issue #507: ≥ 8 G chunks vs one, on the triclinic 4 H cell in basis `bs`
/// (largest l `lmax`), cc-pvdz-ri aux. The many-chunk run's budget is
/// `n_g / g_div` G vectors at the per-G BOUND; the bound overestimates the
/// real per-G bytes by a basis-dependent amount, so `g_div` is chosen per
/// fixture to reach ≥ 8 chunks (s + p + d: 8; s + p: 10, at 8 it gave 7).
pub fn rsgdf_lr_g_chunking_case(bs: &BasisSet, lmax: usize, g_div: usize) {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, bs);
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let n_g = RsGdf::build(&cell, &prep, &aux, &Array2::eye(prep.nbasis()), &gdf_cfg())
        .expect("rsgdf")
        .stats()
        .n_g_half;
    let per_g = lr_per_g_bound(&prep, &aux, lmax);
    let cfg = lr_cfg(None, AMPLE);
    let run = |budget: usize| {
        let [(j2, j3, c), _] =
            lr_sums_parallel_and_serial(&cell, &prep, &aux, &cfg, budget).expect("LR");
        (j2, j3, c)
    };
    let (j2m, j3m, cm) = run(per_g * (n_g / g_div).max(1));
    let (j2o, j3o, co) = run(per_g * (n_g + 1));
    assert!(cm >= 8 && co == 1, "chunk counts {cm} / {co}");
    assert!(nonzero(&j3o) && nonzero(&j2o), "vacuous LR sums");
    for (name, a, b) in [("J3", &j3m, &j3o), ("J2", &j2m, &j2o)] {
        let amax = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let d = max_abs_diff(a, b);
        eprintln!("{name}_LR {cm} chunks vs 1: max diff {d:.3e} (max {amax:.3e})");
        assert!(
            d <= LR_CHUNKING_REL_TOL * amax,
            "{name}_LR: {cm} chunks vs 1 differ by {d:.3e} > {LR_CHUNKING_REL_TOL:.0e} x {amax:.3e}"
        );
    }
}

pub fn rsgdf_lr_sums_match_frozen_serial_across_threads_body() {
    // The triclinic cell of `pbc_rsgdf_split.rs` (the split moves the
    // STO-3G 0.169 primitive and 8/24 aux shells there) with a pure d added:
    // nao = 36, so J3 has 1296 rows and the row-blocked LR GEMM
    // (`LR_GEMM_ROW_BLOCK` = 512) really splits.
    rsgdf_lr_sums_case(
        &triclinic_cell(),
        &spd_basis_h(),
        2,
        &[None, Some(RangeSplit::default())],
        &THREADS,
        3,
    );
}

/// Rows per task of the production row-blocked LR J3 GEMM: a copy of the
/// private `rsgdf::LR_GEMM_ROW_BLOCK` (512), so a fixture can assert that
/// its J3 (`nao²` rows) really splits.
pub const LR_GEMM_ROW_BLOCK: usize = 512;

/// The triclinic [`TRI_A`] cell with SIX hydrogens ([`TRI_ATOMS`] plus two,
/// nearest H-H 1.33 Bohr including images): in the s + p `sp_basis_h`,
/// nao = 24 and J3 has 576 rows, two blocks of [`LR_GEMM_ROW_BLOCK`].
pub fn triclinic_6h_cell() -> Cell {
    let mut atoms = TRI_ATOMS.to_vec();
    atoms.extend([[1.3, 3.4, 1.0], [3.2, 0.9, 3.9]]);
    Cell::new(hydrogens(&atoms), TRI_A).expect("6 H triclinic cell")
}

/// The RS-GDF LR stage vs the FROZEN serial stage at the same G chunks
/// (≥ 4), on `cell` in basis `bs` (largest l `lmax`), for each of `splits`,
/// at `threads`. J3 (`nao²` rows) must span at least `min_j3_blocks` blocks
/// of [`LR_GEMM_ROW_BLOCK`], so with `min_j3_blocks ≥ 2` the production
/// row-blocked J3 GEMM really splits (at ≤ 1 block it takes the unsplit
/// call, the oracle's own shape).
pub fn rsgdf_lr_sums_case(
    cell: &Cell,
    bs: &BasisSet,
    lmax: usize,
    splits: &[Option<RangeSplit>],
    threads: &[usize],
    min_j3_blocks: usize,
) {
    let cell = cell.clone();
    let prep = prep_for(&cell, bs);
    let j3_blocks = prep.nbasis().pow(2).div_ceil(LR_GEMM_ROW_BLOCK);
    eprintln!(
        "nao {}: J3 has {} rows, {j3_blocks} LR GEMM block(s)",
        prep.nbasis(),
        prep.nbasis().pow(2)
    );
    assert!(
        j3_blocks >= min_j3_blocks,
        "J3 GEMM spans {j3_blocks} block(s) < {min_j3_blocks}"
    );
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    assert_split_binds_at(&prep, threads);
    let n_g = RsGdf::build(&cell, &prep, &aux, &Array2::eye(prep.nbasis()), &gdf_cfg())
        .expect("rsgdf")
        .stats()
        .n_g_half;
    // At most n_g / 8 G per chunk of the main pass.
    let budget = lr_per_g_bound(&prep, &aux, lmax) * (n_g / 8).max(1);
    let mut j3_by_split = Vec::new();
    for &split in splits {
        let tag = format!("split {}", split.is_some());
        let cfg = lr_cfg(split, AMPLE);
        let runs: Vec<[(Array2<f64>, Array2<f64>, usize); 2]> = threads
            .iter()
            .map(|&nt| {
                in_pool(nt, || {
                    lr_sums_parallel_and_serial(&cell, &prep, &aux, &cfg, budget).expect("LR")
                })
            })
            .collect();
        let [(_, j3p1, _), (j2s, j3s, cs)] = &runs[0];
        assert!(*cs >= 4, "{tag}: only {cs} LR chunk(s)");
        assert!(nonzero(j2s) && nonzero(j3s), "{tag}: vacuous LR sums");
        let j3max = j3s.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let d = max_abs_diff(j3p1, j3s);
        eprintln!("{tag}: max |J3_LR production − oracle| = {d:.3e} (max |J3| {j3max:.3e})");
        assert!(
            d <= LR_J3_REL_TOL * j3max,
            "{tag}: J3_LR production vs frozen serial differ by {d:.3e} > {LR_J3_REL_TOL:.0e} × {j3max:.3e}"
        );
        for (&nt, [(j2p, j3p, cp), (j2o, j3o, co)]) in threads.iter().zip(&runs) {
            assert_eq!((cp, co), (cs, cs), "{tag}: chunk counts at {nt} threads");
            assert_bitwise(
                j3p,
                j3p1,
                &format!("{tag}: production J3_LR at {nt} vs 1 thread"),
            );
            // J2_LR is aux × aux: no pair FT in it, still bit for bit.
            assert_bitwise(
                j2p,
                j2o,
                &format!("{tag}: J2_LR parallel vs serial ({nt} threads)"),
            );
            assert_bitwise(
                j3o,
                j3s,
                &format!("{tag}: serial J3_LR at {nt} vs 1 thread"),
            );
            assert_bitwise(
                j2o,
                j2s,
                &format!("{tag}: serial J2_LR at {nt} vs 1 thread"),
            );
        }
        j3_by_split.push(j3s.clone());
    }
    // The split really took the other LR passes.
    if j3_by_split.len() == 2 {
        assert!(
            bit_diffs(&j3_by_split[0], &j3_by_split[1]) > 0,
            "split and unsplit LR J3 are identical: the split LR passes did not run"
        );
    }
}

pub fn rsgdf_b_and_energy_are_bitwise_across_threads_with_several_lr_chunks_body() {
    rsgdf_b_and_energy_case(
        &spd_basis_h(),
        2,
        &[None, Some(RangeSplit::default())],
        &THREADS,
    );
}

/// `RsGdf::build` under a budget forcing ≥ 3 LR chunks: J2, B and the RHF
/// energy bitwise across `threads`, for each of `splits`, triclinic 4 H in
/// basis `bs` (largest l `lmax`), cc-pvdz-ri aux.
pub fn rsgdf_b_and_energy_case(
    bs: &BasisSet,
    lmax: usize,
    splits: &[Option<RangeSplit>],
    threads: &[usize],
) {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, bs);
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let hc =
        periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(HCORE_OMEGA)).expect("hcore");
    for &split in splits {
        let tag = format!("split {}", split.is_some());
        // Reference build at an ample budget: the resident bytes before the
        // LR chunks and the half-G count fix a budget with ≥ 3 LR chunks.
        // (build_with_fit_parts, like the runs below: its retained parts are
        // reserved before the snapshot.)
        let (ample, _) =
            RsGdf::build_with_fit_parts(&cell, &prep, &aux, &hc.s, &lr_cfg(split, AMPLE))
                .expect("rsgdf");
        let st = ample.stats();
        let budget =
            st.resident_bytes + lr_per_g_bound(&prep, &aux, lmax) * (st.n_g_half / 4).max(1);
        let runs: Vec<(Array2<f64>, Array2<f64>, f64, usize)> = threads
            .iter()
            .map(|&nt| {
                in_pool(nt, || {
                    let (gdf, parts) = RsGdf::build_with_fit_parts(
                        &cell,
                        &prep,
                        &aux,
                        &hc.s,
                        &lr_cfg(split, budget),
                    )
                    .expect("rsgdf (tight budget)");
                    let e = gamma_rhf_jk(
                        &cell,
                        &prep,
                        &hc,
                        Box::new(gdf.j_builder()),
                        Box::new(gdf.k_builder()),
                    )
                    .energy;
                    (
                        parts.j2,
                        gdf.b().unwrap().to_owned(),
                        e,
                        gdf.stats().n_g_chunks,
                    )
                })
            })
            .collect();
        let (j2_1, b1, e1, c1) = &runs[0];
        assert!(
            *c1 >= 3,
            "{tag}: only {c1} LR chunk(s) under the tight budget"
        );
        for (&nt, (j2, b, e, c)) in threads.iter().zip(&runs) {
            assert_eq!(c, c1, "{tag}: chunk count at {nt} threads");
            assert_bitwise(j2, j2_1, &format!("{tag}: J2 at {nt} vs 1 thread"));
            assert_bitwise(b, b1, &format!("{tag}: B at {nt} vs 1 thread"));
            assert_eq!(
                e.to_bits(),
                e1.to_bits(),
                "{tag}: RHF energy at {nt} threads {e:.17e} vs 1 thread {e1:.17e}"
            );
        }
        // Chunking only re-blocks the LR GEMM k-sums: the energy moves at
        // round-off level, not more.
        let e_ample = gamma_rhf_jk(
            &cell,
            &prep,
            &hc,
            Box::new(ample.j_builder()),
            Box::new(ample.k_builder()),
        )
        .energy;
        assert!(
            (e1 - e_ample).abs() <= 1e-11,
            "{tag}: tight-budget energy {e1:.15} vs ample {e_ample:.15}"
        );
    }
}

// ---------------------------------------------------------------------------
// hcore S/T (pair-parallel) and the RS-GDF exchange builds (aux groups).
//
// * `hcore_overlap_kinetic_is_bitwise_across_threads_and_vs_serial` — the
//   Gamma `S`/`T` lattice sums (parallel over ordered shell pairs, each
//   pair's block summed from zero over L ascending and COPIED) against the
//   FROZEN serial `L → i1 → i2` loop, at 1/2/6 threads, and the symmetrised
//   `periodic_hcore` S/T against the symmetrised oracle (wiring).
//   Mutants that must fail: `images.iter().rev()` in the pair task of
//   `hcore::overlap_kinetic` (per-element L order), or `if pair == 1 {
//   return Ok(()); }` at the top of its task (a skipped pair).
// * `hcore_kpts_overlap_kinetic_is_bitwise_across_threads_and_vs_serial` —
//   the same for `S(k)`/`T(k)` (`hcore::kpoint::overlap_kinetic_kpts`,
//   same mutants), on a mesh with complex phases.
// * `exchange_aux_groups_are_fixed_contiguous_and_cover_every_row` — the
//   aux grouping is a pure function of naux (never the thread count),
//   contiguous, covering, non-empty, at most `EXCHANGE_AUX_GROUPS` groups,
//   with the test sizes spelled out (naux = 37: 18 groups of 2 and a last
//   group of 1; naux = 10: 10 groups of 1).
// * `rsgdf_exchange_is_bitwise_across_threads_and_within_rounding_of_serial`
//   — the aux-grouped `K = Σ_a B_a D B_aᵀ` on synthetic B/D (n = 45, 70; D in
//   C and F layout) is bit-identical at 1/2/6 threads and within the derived
//   reassociation bound of the FROZEN serial loop
//   (`assert_within_reorder_bound`). At naux = 37 it must differ from the
//   serial loop in some bit (the grouping is live); at naux = 10 (single-row
//   groups: each partial is an exact `0 + x_a`, added in aux order) it must
//   EQUAL the serial running sum bit for bit.
// * `krsgdf_exchange_is_bitwise_across_threads_and_within_rounding_of_serial`
//   — the same for the complex k-point `out += s Σ_a B_a D B_a^H`
//   (`rsgdf::kpoint::add_exchange`), plain and conjugated, onto a non-zero
//   `out`.
// * `rsgdf_k_builder_is_the_grouped_exchange_on_a_real_b` — the production
//   `RsGdfK` (a real B, nao = 36) equals the grouped exchange bit for bit
//   (wiring, budget gate included), is bit-identical at 1/2/6 threads, and is
//   within the reassociation bound of the serial loop.
//
// Mutants that must fail (in `rsgdf::exchange_group` and the k-point
// `rsgdf::kpoint::add_exchange` / `exchange_group_partial` unless noted): skip group 0's partial in the
// final sum (`partials.iter().skip(1)`; bound); size the groups from
// `rayon::current_num_threads()` instead of `EXCHANGE_AUX_GROUPS` in
// `rsgdf::exchange_aux_groups` (cross-thread bits, the naux = 10 bitwise
// check, and the grouping test); drop the last aux row of each group
// (`g.start..g.end - 1`; bound); k-point only, the wrong conjugation
// (`if !conj` for `B_a`, or `B_a^H` formed without `conj`; bound). Summing
// the partials in reverse group order is deterministic and stays within the
// bound, so it is NOT a mutant this suite can or should kill.
// ---------------------------------------------------------------------------

/// Deterministic, sign-varying, magnitude-varying values (bits depend on
/// summation order).
pub fn synth(i: usize, salt: f64) -> f64 {
    let x = (i as f64) * 0.618_033_988_749 + salt;
    x.sin() * (1.0 + (i % 7) as f64) * 10f64.powi((i % 5) as i32 - 2)
}

pub fn synth_b(naux: usize, n: usize, salt: f64) -> Array2<f64> {
    Array2::from_shape_fn((naux, n * n), |(a, x)| synth(a * n * n + x, salt))
}

pub fn synth_d(n: usize, salt: f64) -> Array2<f64> {
    // Symmetric, like a density.
    Array2::from_shape_fn((n, n), |(i, j)| synth(i.min(j) * n + i.max(j), salt))
}

pub fn csynth(a: &Array2<f64>, b: &Array2<f64>) -> Array2<Complex64> {
    Array2::from_shape_fn(a.dim(), |ij| Complex64::new(a[ij], b[ij]))
}

pub fn hcore_overlap_kinetic_is_bitwise_across_threads_and_vs_serial_body() {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, &sp_basis_h());
    assert_split_binds(&prep);
    let cfg = PeriodicHcoreConfig::with_omega(HCORE_OMEGA);
    type StRuns = ([(Array2<f64>, Array2<f64>); 2], usize);
    let runs: Vec<StRuns> = THREADS
        .iter()
        .map(|&n| {
            in_pool(n, || {
                overlap_kinetic_parallel_and_serial(&cell, &prep, &cfg).expect("S/T")
            })
        })
        .collect();
    let ([(s1, t1), _], n_img) = &runs[0];
    assert!(
        *n_img > 1,
        "only {n_img} pair image(s): the L order is vacuous"
    );
    assert!(nonzero(s1) && nonzero(t1), "S/T vacuous");
    for (&n, ([(sp, tp), (ss, ts)], ni)) in THREADS.iter().zip(&runs) {
        assert_eq!(ni, n_img);
        // s2: the serial ordered loop's μ ≤ ν elements, mirrored.
        assert_bitwise(
            sp,
            &mirror_upper(ss),
            &format!("S parallel (s2) vs serial mirrored ({n} threads)"),
        );
        assert_bitwise(
            tp,
            &mirror_upper(ts),
            &format!("T parallel (s2) vs serial mirrored ({n} threads)"),
        );
        assert_bitwise(sp, s1, &format!("S at {n} vs 1 thread"));
        assert_bitwise(tp, t1, &format!("T at {n} vs 1 thread"));
    }
    // Wiring: periodic_hcore's S/T are the mirrored oracle, bit for bit
    // (s2 output is exactly symmetric, so its `symmetrize` is the identity).
    let ([_, (ss, ts)], _) = &runs[0];
    for &n in &THREADS {
        let hc = in_pool(n, || periodic_hcore(&cell, &prep, &cfg).expect("hcore"));
        assert_bitwise(&hc.s, &mirror_upper(ss), &format!("hcore S ({n} threads)"));
        assert_bitwise(&hc.t, &mirror_upper(ts), &format!("hcore T ({n} threads)"));
    }
}

/// `½(X + X^H)`, `hcore::kpoint::hermitize`'s expression.
pub fn herm(m: &Array2<Complex64>) -> Array2<Complex64> {
    let n = m.nrows();
    Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (m[(i, j)] + m[(j, i)].conj()))
}

pub fn hcore_kpts_overlap_kinetic_is_bitwise_across_threads_and_vs_serial_body() {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, &sp_basis_h());
    assert_split_binds(&prep);
    let mesh = KPointMesh::monkhorst_pack(&cell, [1, 2, 2]).unwrap();
    let cfg = PeriodicHcoreConfig::with_omega(HCORE_OMEGA);
    type StK = (Vec<Array2<Complex64>>, Vec<Array2<Complex64>>);
    let runs: Vec<([StK; 2], usize)> = THREADS
        .iter()
        .map(|&n| {
            in_pool(n, || {
                overlap_kinetic_kpts_parallel_and_serial(&cell, &prep, &mesh, &cfg)
                    .expect("S(k)/T(k)")
            })
        })
        .collect();
    let ([(s1, t1), _], n_img) = &runs[0];
    assert!(*n_img > 1, "only {n_img} pair image(s)");
    assert_eq!(s1.len(), 4);
    assert!(
        s1.iter().any(|m| m.iter().any(|z| z.im != 0.0)),
        "S(k): no imaginary part, so the phases are vacuous"
    );
    for (&n, ([(sp, tp), (ss, ts)], _)) in THREADS.iter().zip(&runs) {
        // s2 (`hcore::kpoint` module doc "Orbital-pair symmetry"): the serial
        // ordered loop's μ ≤ ν elements and their conjugates.
        let sx: Vec<_> = ss.iter().map(mirror_upper_herm).collect();
        let tx: Vec<_> = ts.iter().map(mirror_upper_herm).collect();
        assert_cbitwise(sp, &sx, &format!("S(k) s2 vs serial ({n} threads)"));
        assert_cbitwise(tp, &tx, &format!("T(k) s2 vs serial ({n} threads)"));
        assert_cbitwise(sp, s1, &format!("S(k) at {n} vs 1 thread"));
        assert_cbitwise(tp, t1, &format!("T(k) at {n} vs 1 thread"));
    }
    // periodic_hcore_kpts Hermitises the s2 matrices: off the diagonal that
    // is the identity, so the result is `herm` of the s2 matrices.
    let ([(sp, tp), _], _) = &runs[0];
    let (sh, th): (Vec<_>, Vec<_>) = (sp.iter().map(herm).collect(), tp.iter().map(herm).collect());
    for &n in &THREADS {
        let hk = in_pool(n, || {
            periodic_hcore_kpts(&cell, &prep, &mesh, &cfg).expect("hcore k")
        });
        assert_cbitwise(&hk.s, &sh, &format!("hcore S(k) ({n} threads)"));
        assert_cbitwise(&hk.t, &th, &format!("hcore T(k) ({n} threads)"));
    }
}

/// Safety factor over the reassociation bound of
/// [`assert_within_reorder_bound`].
pub const REORDER_SAFETY: f64 = 2.0;

/// `|grouped − serial| ≤ REORDER_SAFETY · m ε · S` element-wise, where `S` is
/// the sum of the magnitudes of the `m` summands of each element (`√2 ×` for
/// complex elements).
///
/// Derivation: the grouped and serial exchanges add the SAME rounded
/// per-aux-row GEMM products (identical calls: one length-n dot per element,
/// n below the BLAS k-block, alpha exact) and differ only in how those `m`
/// summands are bracketed (serial: one running sum; grouped: per-group
/// running sums from zero, then added in group order). Any bracketing of `m`
/// floating-point summands errs by at most `γ_{m−1} Σ|x|` (Higham, Accuracy
/// and Stability, §4.2), so two bracketings differ by at most
/// `2 γ_{m−1} Σ|x| < m ε Σ|x|` (`ε` = `f64::EPSILON` = 2u); complex adds do
/// that per component. `S` is recomputed here from B and D (its own rounding
/// is ~nε relative, absorbed by the safety factor).
///
/// Measured (grouped vs serial, n = 168, naux = 672, dry ice): max relative
/// to max|K| 2.9e-15 against a bound of order naux ε (Σ|x| / max|K|) ≈
/// 1.5e-13 × (Σ|x| / max|K|). A mutant that drops a group or an aux row
/// removes a whole summand `x_a`, i.e. ~`S / m` per element, which is
/// `1 / (2 m² ε)` ≈ 1.6e12 times this bound at m = 37: the tolerance cannot
/// mask it.
/// Returns (max |Δ|, max |Δ| / bound).
pub fn assert_within_reorder_bound<T>(
    grouped: &Array2<T>,
    serial: &Array2<T>,
    s: &Array2<f64>,
    m: usize,
    abs: impl Fn(&T, &T) -> f64,
    component_factor: f64,
    what: &str,
) -> (f64, f64) {
    assert_eq!(grouped.dim(), serial.dim());
    assert_eq!(grouped.dim(), s.dim());
    let c = REORDER_SAFETY * m as f64 * f64::EPSILON * component_factor;
    let (mut max_err, mut max_ratio) = (0.0_f64, 0.0_f64);
    for ((ij, x), y) in grouped.indexed_iter().zip(serial.iter()) {
        let err = abs(x, y);
        let bound = c * s[ij];
        assert!(
            err <= bound,
            "{what}: element {ij:?}: |grouped − serial| = {err:e} > {bound:e} \
             ({REORDER_SAFETY} × {m} ε × Σ|x| = {:e})",
            s[ij]
        );
        max_err = max_err.max(err);
        if bound > 0.0 {
            max_ratio = max_ratio.max(err / bound);
        }
    }
    (max_err, max_ratio)
}

/// `Σ_a |B_a D B_aᵀ|` element-wise (the summand magnitudes of K).
pub fn exchange_abs_terms(b: &Array2<f64>, d: &Array2<f64>) -> Array2<f64> {
    let n = d.nrows();
    let mut s = Array2::<f64>::zeros((n, n));
    for row in b.rows() {
        let bk = row.into_shape_with_order((n, n)).expect("B row");
        s += &bk.dot(d).dot(&bk.t()).mapv(f64::abs);
    }
    s
}

/// `|out0| + Σ_a |scale B_a D B_a^H|` element-wise (`B_a` conjugated when
/// `conj`): the summand magnitudes of the k-point exchange onto `out0`.
pub fn kexchange_abs_terms(
    b: &Array2<Complex64>,
    d: &Array2<Complex64>,
    conj: bool,
    scale: f64,
    out0: &Array2<Complex64>,
) -> Array2<f64> {
    let n = d.nrows();
    let mut s = out0.mapv(|z| z.norm());
    for row in b.rows() {
        let ba = row.into_shape_with_order((n, n)).expect("B row");
        let ba = if conj {
            ba.mapv(|z| z.conj())
        } else {
            ba.to_owned()
        };
        let bh = ba.t().mapv(|z| z.conj());
        s += &ba.dot(d).dot(&bh).mapv(|z| scale * z.norm());
    }
    s
}

pub fn exchange_aux_groups_are_fixed_contiguous_and_cover_every_row_body() {
    assert_eq!(EXCHANGE_AUX_GROUPS, 24);
    assert!(exchange_aux_groups(0).is_empty());
    assert_eq!(
        exchange_aux_groups(10),
        (0..10).map(|a| a..a + 1).collect::<Vec<_>>(),
        "naux < groups: one row per group"
    );
    // The synthetic tests' size: ceil(37 / 24) = 2 rows per group, so
    // ceil(37 / 2) = 19 groups, the last one a single row.
    let g37 = exchange_aux_groups(37);
    assert_eq!(g37.len(), 19);
    assert!(g37[..18].iter().all(|r| r.len() == 2));
    assert_eq!(g37[18], 36..37);
    // Fewer than EXCHANGE_AUX_GROUPS groups when the size does not divide:
    // ceil(49 / 24) = 3, ceil(49 / 3) = 17.
    let g49 = exchange_aux_groups(49);
    assert_eq!(g49.len(), 17);
    assert_eq!(g49[16], 48..49);
    assert_eq!(exchange_aux_groups(48).len(), 24);
    // Dry ice (the measured speed-ups): 24 groups of 28.
    let g672 = exchange_aux_groups(672);
    assert_eq!(g672.len(), 24);
    assert!(g672.iter().all(|r| r.len() == 28));
    for naux in 0..=300 {
        let g = exchange_aux_groups(naux);
        assert!(g.len() <= EXCHANGE_AUX_GROUPS, "naux = {naux}");
        if naux <= EXCHANGE_AUX_GROUPS {
            assert_eq!(g.len(), naux, "naux = {naux}: one row per group");
        }
        let mut next = 0;
        for (i, r) in g.iter().enumerate() {
            assert_eq!(r.start, next, "naux = {naux}: group {i} not contiguous");
            assert!(!r.is_empty(), "naux = {naux}: group {i} empty");
            if i + 1 < g.len() {
                assert_eq!(r.len(), g[0].len(), "naux = {naux}: group {i} size");
            } else {
                assert!(r.len() <= g[0].len(), "naux = {naux}: last group size");
            }
            next = r.end;
        }
        assert_eq!(next, naux, "naux = {naux}: rows not covered");
    }
    // Thread-count independence of the grouping itself.
    for &nt in &THREADS {
        assert_eq!(in_pool(nt, || exchange_aux_groups(37)), g37, "{nt} threads");
    }
}

pub fn rsgdf_exchange_is_bitwise_across_threads_and_within_rounding_of_serial_body() {
    for naux in [37usize, 10] {
        let groups = exchange_aux_groups(naux).len();
        assert!(groups > 1, "naux = {naux}: one group, grouping vacuous");
        for n in [45usize, 70] {
            let b = synth_b(naux, n, 0.3);
            let dc = synth_d(n, 1.7);
            let mut df = Array2::<f64>::zeros((n, n).f());
            df.assign(&dc);
            let s = exchange_abs_terms(&b, &dc);
            for (layout, d) in [("C", &dc), ("F", &df)] {
                let tag = format!("naux = {naux} ({groups} groups), n = {n}, D {layout}");
                let runs: Vec<[Array2<f64>; 2]> = THREADS
                    .iter()
                    .map(|&nt| in_pool(nt, || exchange_grouped_and_serial(&b, d).expect("K")))
                    .collect();
                let [k_grp1, k_ser1] = &runs[0];
                assert!(nonzero(k_ser1), "{tag}: K vacuous");
                for (&nt, [kg, ks]) in THREADS.iter().zip(&runs) {
                    assert_bitwise(kg, k_grp1, &format!("{tag}: grouped at {nt} vs 1 thread"));
                    assert_bitwise(ks, k_ser1, &format!("{tag}: serial at {nt} vs 1 thread"));
                }
                let (err, ratio) = assert_within_reorder_bound(
                    k_grp1,
                    k_ser1,
                    &s,
                    naux,
                    |x, y| (x - y).abs(),
                    1.0,
                    &format!("{tag}: grouped vs serial"),
                );
                let kmax = k_ser1.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                let diffs = bit_diffs(k_grp1, k_ser1);
                eprintln!(
                    "{tag}: grouped vs serial: {diffs} of {} elements differ, max |Δ| = \
                     {err:e} = {:e} max|K|, max |Δ| / bound = {ratio:e}",
                    k_ser1.len(),
                    err / kmax
                );
                if groups < naux {
                    // Multi-row groups re-bracket the aux sum: the grouping
                    // must be live, i.e. change some bit.
                    assert!(diffs > 0, "{tag}: grouped == serial bit for bit");
                } else {
                    // Single-row groups: every partial is one exact `0 + x_a`
                    // and they are added in aux order, i.e. exactly the
                    // serial running sum.
                    assert_eq!(diffs, 0, "{tag}: single-row groups vs serial");
                }
            }
        }
    }
}

pub fn krsgdf_exchange_is_bitwise_across_threads_and_within_rounding_of_serial_body() {
    let n = 45usize;
    let scale = 0.25;
    // Hermitian density.
    let dre = synth_d(n, 1.7);
    let dim = Array2::from_shape_fn((n, n), |(i, j)| {
        let v = synth(i.min(j) * n + i.max(j), 4.1);
        match i.cmp(&j) {
            std::cmp::Ordering::Less => v,
            std::cmp::Ordering::Greater => -v,
            std::cmp::Ordering::Equal => 0.0,
        }
    });
    let d = csynth(&dre, &dim);
    let out0 = csynth(&synth_d(n, 5.3), &synth_d(n, 6.1));
    for naux in [37usize, 10] {
        let groups = exchange_aux_groups(naux).len();
        assert!(groups > 1, "naux = {naux}: one group, grouping vacuous");
        let b = csynth(&synth_b(naux, n, 0.3), &synth_b(naux, n, 2.9));
        for conj in [false, true] {
            let tag = format!("naux = {naux} ({groups} groups), conj {conj}");
            let runs: Vec<[Array2<Complex64>; 2]> = THREADS
                .iter()
                .map(|&nt| {
                    in_pool(nt, || {
                        add_exchange_grouped_and_serial(&b, &d, conj, scale, &out0).expect("K(k)")
                    })
                })
                .collect();
            let [g1, s1] = &runs[0];
            assert!(cbit_diffs(s1, &out0) > 0, "{tag}: nothing added");
            for (&nt, [kg, ks]) in THREADS.iter().zip(&runs) {
                assert_cbitwise(
                    std::slice::from_ref(kg),
                    std::slice::from_ref(g1),
                    &format!("{tag}: K(k) grouped at {nt} vs 1 thread"),
                );
                assert_cbitwise(
                    std::slice::from_ref(ks),
                    std::slice::from_ref(s1),
                    &format!("{tag}: K(k) serial at {nt} vs 1 thread"),
                );
            }
            // naux + 1 summands per element: out0 and one per aux row.
            let s = kexchange_abs_terms(&b, &d, conj, scale, &out0);
            let (err, ratio) = assert_within_reorder_bound(
                g1,
                s1,
                &s,
                naux + 1,
                |x, y| (x - y).norm(),
                std::f64::consts::SQRT_2,
                &format!("{tag}: K(k) grouped vs serial"),
            );
            let kmax = s1.iter().fold(0.0_f64, |m, z| m.max(z.norm()));
            let diffs = cbit_diffs(g1, s1);
            eprintln!(
                "{tag}: grouped vs serial: {diffs} of {} elements differ, max |Δ| = {err:e} \
                 = {:e} max|K|, max |Δ| / bound = {ratio:e}",
                s1.len(),
                err / kmax
            );
            if groups < naux {
                assert!(diffs > 0, "{tag}: grouped == serial bit for bit");
            } else {
                assert_eq!(diffs, 0, "{tag}: single-row groups vs serial");
            }
        }
    }
}

pub fn rsgdf_k_builder_is_the_grouped_exchange_on_a_real_b_body() {
    let cell = triclinic_cell();
    let prep = prep_for(&cell, &spd_basis_h());
    let n = prep.nbasis();
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let hc =
        periodic_hcore(&cell, &prep, &PeriodicHcoreConfig::with_omega(HCORE_OMEGA)).expect("hcore");
    let gdf = RsGdf::build(&cell, &prep, &aux, &hc.s, &gdf_cfg()).expect("rsgdf");
    assert_eq!(
        gdf.madelung(),
        0.0,
        "exxdiv none: K is the B contraction alone"
    );
    let naux = gdf.b_dim().0;
    let groups = exchange_aux_groups(naux).len();
    assert!(
        groups > 1 && groups < naux,
        "naux_kept = {naux}: {groups} groups, need multi-row groups"
    );
    let d = synth_d(n, 0.9);
    let s = exchange_abs_terms(&gdf.b().unwrap().to_owned(), &d);
    let runs: Vec<(Array2<f64>, [Array2<f64>; 2])> = THREADS
        .iter()
        .map(|&nt| {
            in_pool(nt, || {
                let mut k = Array2::<f64>::zeros((n, n));
                gdf.k_builder().build(&d, &mut k).expect("RsGdfK");
                (
                    k,
                    exchange_grouped_and_serial(&gdf.b().unwrap().to_owned(), &d).expect("K"),
                )
            })
        })
        .collect();
    let (k_prod1, [_, ks1]) = &runs[0];
    assert!(nonzero(ks1));
    for (&nt, (k_prod, [kg, _])) in THREADS.iter().zip(&runs) {
        assert_bitwise(
            k_prod,
            kg,
            &format!("RsGdfK vs grouped exchange ({nt} threads)"),
        );
        assert_bitwise(k_prod, k_prod1, &format!("RsGdfK at {nt} vs 1 thread"));
    }
    let (err, ratio) = assert_within_reorder_bound(
        k_prod1,
        ks1,
        &s,
        naux,
        |x, y| (x - y).abs(),
        1.0,
        &format!("RsGdfK (naux_kept = {naux}, {groups} groups) vs serial"),
    );
    eprintln!(
        "RsGdfK real B (nao = {n}, naux_kept = {naux}, {groups} groups): max |Δ| vs serial = \
         {err:e}, max |Δ| / bound = {ratio:e}"
    );
}

// ---------------------------------------------------------------------------
// The overlap/kinetic derivative walk of the Gamma force (`grad.rs`
// `overlap_kinetic_force`): `for L { for s1 { for s2 } }` over the energy's
// pair images, ordered-parallel since the dry-ice force profile
// (`images x nshells^2` libint calls on ONE core). Its outputs are
// `parts.overlap` (M dS), `parts.kinetic` (D dT) and `parts.fit_g0`
// (M_g0 dS, plus the split smooth-overlap term). The frozen oracle is the
// verbatim pre-parallel loop (`GradMutation::SerialDerivWalks`).
// ---------------------------------------------------------------------------

/// FNV-1a over the IEEE bits, row-major: a printable fingerprint of a force
/// piece, recorded from the UNCHANGED serial loop before it was parallelised.
pub fn bits_hash(a: &Array2<f64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for x in a.iter() {
        for byte in x.to_bits().to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The force hcore config on the unrotated SR walk (a generally contracted
/// basis would otherwise be built column-rotated, which the force refuses).
pub fn unrotated_hcore_cfg() -> PeriodicHcoreConfig {
    grad_hcore_cfg().with_sr_column_rotation(SrColumnRotation::Off)
}

/// A compact generally contracted H (two s columns and two p columns on
/// shared primitive sets, one sign-changing): the contraction structure of
/// [`gc_basis_h`] without its diffuse primitives, whose image set makes an
/// unrotated force cell cost minutes.
pub fn gc_light_basis_h() -> BasisSet {
    let mut s = BasisSet {
        name: "pbc-bitwise-gc-light-H".into(),
        shells: HashMap::new(),
        ecps: HashMap::new(),
    };
    let se = [3.42525091, 0.62391373, 0.1688554];
    let pe = [1.2, 0.8];
    s.shells.insert(
        1,
        vec![
            norm_shell(0, &se, &[0.15432897, 0.53532814, 0.44463454]),
            norm_shell(0, &se, &[-0.3, 0.2, 1.0]),
            norm_shell(1, &pe, &[0.6, 0.5]),
            norm_shell(1, &pe, &[-0.4, 1.0]),
        ],
    );
    s
}

/// `gdf_sys` at an arbitrary RS-GDF config (so a range-split fit can be
/// driven through the same helper).
pub fn gdf_sys_with(cell: Cell, bs: &BasisSet, cfg: &RsGdfConfig) -> GdfSys {
    let prep = prep_for(&cell, bs);
    let hc = periodic_hcore(&cell, &prep, &unrotated_hcore_cfg()).expect("hcore");
    let aux = prep_for(&cell, &basis::bundled("cc-pvdz-ri").unwrap());
    let gdf = RsGdf::build_for_gradient(&cell, &prep, &aux, &hc.s, cfg)
        .expect("RsGdf::build_for_gradient");
    GdfSys {
        cell,
        prep,
        hc,
        aux,
        gdf,
    }
}

pub fn overlap_kinetic_force_end_to_end_is_bitwise_across_threads_and_vs_serial_loop_body() {
    let split = RsGdfConfig {
        range_split: Some(RangeSplit::default()),
        sr_column_rotation: SrColumnRotation::Off,
        ..gdf_cfg()
    };
    let cases: [(&str, BasisSet, RsGdfConfig); 1] = [("tri4H sp range-split", sp_basis_h(), split)];
    for (name, bs, cfg) in cases {
        let sys = gdf_sys_with(cell_of(&TRI_MOVED, TRI_A, 1), &bs, &cfg);
        let g = sys
            .gdf
            .clone()
            .with_exxdiv(&sys.cell, ExxDiv::None)
            .unwrap();
        let scf = gamma_rhf_jk(
            &sys.cell,
            &sys.prep,
            &sys.hc,
            Box::new(g.j_builder()),
            Box::new(g.k_builder()),
        );
        let run = |serial: bool| {
            let m = serial.then_some(GradMutation::SerialDerivWalks);
            gamma_rhf_gradient_rsgdf(
                &sys.cell,
                &sys.prep,
                &unrotated_hcore_cfg(),
                &sys.hc,
                &sys.src(),
                &scf,
                ExxDiv::None,
                &ggcfg(m),
            )
            .expect("gamma_rhf_gradient_rsgdf")
        };
        let (par, ser) = thread_runs(run);
        let r = &ser[0];
        let p = &r.parts;
        assert!(
            nonzero(&p.overlap) && nonzero(&p.kinetic) && nonzero(&p.fit_g0),
            "{name}: a vacuous overlap/kinetic/g0 piece"
        );
        // Reachability: more units than the first ordered window
        // (`ordered::FIRST_WINDOW` = 64; later windows grow with the budget),
        // so the walk spans more than one window, each split across threads.
        let units = r.n_images * sys.prep.nshells() * sys.prep.nshells();
        assert!(units >= 64 * 6, "{name}: only {units} units");
        eprintln!(
            "ANCHOR {name}: units {units} overlap {:016x} kinetic {:016x} fit_g0 {:016x} grad {:016x}",
            bits_hash(&p.overlap),
            bits_hash(&p.kinetic),
            bits_hash(&p.fit_g0),
            bits_hash(&r.grad)
        );
        let check = |g: &GammaGradient, what: &str| {
            assert_bitwise(&g.parts.overlap, &p.overlap, &format!("{name} {what}: dS"));
            assert_bitwise(&g.parts.kinetic, &p.kinetic, &format!("{name} {what}: dT"));
            assert_bitwise(&g.parts.fit_g0, &p.fit_g0, &format!("{name} {what}: g0"));
            assert_bitwise(&g.grad, &r.grad, &format!("{name} {what}: grad"));
        };
        check(&ser[1], "serial oracle at 6 vs 1 thread");
        for (&n, g) in THREADS.iter().zip(&par) {
            check(g, &format!("ordered-parallel at {n} threads vs serial"));
        }
    }
}

/// The overlap/kinetic derivative walk ALONE (the end-to-end force above
/// spends minutes elsewhere): `(Σ M dS, Σ D dT, Σ M_g0 dS)` of the
/// ordered-parallel walk at 1/2/6 threads equals the frozen serial loop bit
/// for bit, on s+p, a pure-d basis and two generally contracted ones, with
/// and without the `M_g0` contraction, over a pair-image list long enough
/// that every window is split across threads. The weights are synthetic and
/// order-sensitive (sign- and magnitude-varying), so a re-associated sum
/// changes bits.
pub fn overlap_kinetic_force_walk_is_bitwise_across_threads_and_vs_serial_loop_body() {
    let cell = cell_of(&TRI_MOVED, TRI_A, 1);
    let natoms = cell.positions().len();
    let bases: [(&str, BasisSet); 4] = [
        ("sp", sp_basis_h()),
        ("spd pure d", spd_basis_h()),
        ("gen-contracted light", gc_light_basis_h()),
        ("gen-contracted diffuse", gc_basis_h()),
    ];
    for (name, bs) in bases {
        let prep = prep_for(&cell, &bs);
        let n = prep.nbasis();
        // A fixed radius (not the energy's screen): the walk's own libint
        // screen decides which units survive.
        let images = cell.translations(7.0).expect("images");
        assert!(images.len() > 20, "{name}: {} images", images.len());
        let units = images.len() * prep.nshells() * prep.nshells();
        assert!(units >= 64 * 6, "{name}: {units} units: windows not split");
        let (m, d, mg) = (synth_d(n, 0.3), synth_d(n, 1.1), synth_d(n, 2.7));
        for with_g0 in [true, false] {
            let m_g0 = with_g0.then_some(&mg);
            let runs: Vec<_> = THREADS
                .iter()
                .map(|&t| {
                    in_pool(t, || {
                        [false, true].map(|serial| {
                            overlap_kinetic_force_walk(&prep, &images, &m, &d, m_g0, natoms, serial)
                                .expect("overlap/kinetic walk")
                        })
                    })
                })
                .collect();
            let [(s0, t0, g0), _] = &runs[0];
            assert!(nonzero(s0) && nonzero(t0), "{name}: vacuous dS/dT");
            assert_eq!(nonzero(g0), with_g0, "{name}: g0 presence");
            eprintln!(
                "WALK {name} g0={with_g0}: units {units} dS {:016x} dT {:016x} g0 {:016x}",
                bits_hash(s0),
                bits_hash(t0),
                bits_hash(g0)
            );
            for (&t, [par, ser]) in THREADS.iter().zip(&runs) {
                for (what, (a, b)) in [
                    ("dS", (&par.0, s0)),
                    ("dT", (&par.1, t0)),
                    ("g0", (&par.2, g0)),
                    ("dS serial", (&ser.0, s0)),
                    ("dT serial", (&ser.1, t0)),
                    ("g0 serial", (&ser.2, g0)),
                ] {
                    assert_bitwise(a, b, &format!("{name} g0={with_g0} {what} at {t} threads"));
                }
            }
        }
    }
}
