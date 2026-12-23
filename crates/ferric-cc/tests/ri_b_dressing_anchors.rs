//! Exactness anchors for the shared RI `B^P_pq` dressing (2026-12-05).
//!
//! Every dense-AO correlation family (CC, EOM, FNO, LinLCCD closed and open
//! shell, U-CCSD, DLPNO-LinLCCD(hh), MP3, LCCD/CEPA(0) and `whitened_oo_vv`)
//! builds its density-fitted MO blocks `B = M (Q|pq)` with `MᵀM = V⁻¹`. The
//! dressing was moved from a dense `L⁻¹ · X` GEMM to one shared, aux-chunked,
//! triangle-skipping product (`mo_transform::DressedRi`). That is the same
//! contraction in a different summation order, so `BᵀB = (pq|P) V⁻¹ (Q|rs)`
//! and every energy below can move only at rounding. The QQR-screened
//! attenuated MP2 and the Laplace MP2/SOS-MP2 dressings were tried on the same
//! route, measured no faster, and kept their own GEMMs; they stay anchored
//! here as regression guards.
//!
//! The recorded values were printed by THIS test at origin/main 37c375c42,
//! before the change (`RI_B_ANCHORS_PRINT=1` prints the current values).
//!
//! * If the new dressing is the same contraction: every value agrees to
//!   rounding (measured: bit-identical here, because water/cc-pVDZ-RI has
//!   naux < MO_STREAM_CHUNK = 256, so the dressing is one chunk; the
//!   multi-chunk path is pinned by `mo_transform`'s unit tests and by the
//!   larger systems timed in the 2026-12-05 report). The bar is 1e-10 Ha.
//! * If it is broken (a dropped or doubled aux chunk, a misaligned skipped
//!   row band, the wrong factor): `BᵀB` loses or gains whole aux rows and the
//!   energies move by 1e-4 Ha or more.
//!
//! MUTATION (seen to fail, 2026-12-05): skipping the last aux chunk in
//! `mo_transform::dress_rows` zeroes B here and fails all three tests (each
//! stops at its first anchor: |d| = 0.21, 6.9e-3 and 0.17 Ha).

use ferric_cc::ccd::ccd;
use ferric_cc::ccsd::ccsd;
use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::ccsd_t::ccsd_t;
use ferric_cc::ccsd_t_closed_shell::ccsd_t_closed_shell;
use ferric_cc::dlpno_linlccd::dlpno_linlccd_hh;
use ferric_cc::eom_ccsd::{eom_ccsd_singlets, EomCcsdConfig};
use ferric_cc::fno::{fno_reference_raw, FnoConfig, FnoCriterion};
use ferric_cc::linlccd::{linlccd, LadderVariant};
use ferric_cc::linlccd_u::u_linlccd;
use ferric_cc::u_ccsd::u_ccsd;
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::attenuated::{attenuated_ri_mp2, AttenuatedMp2Config};
use ferric_mp2::laplace::{
    laplace_ri_mp2, laplace_sos_mp2, LaplaceMp2, SosFormulation, SosMp2Config,
};
use ferric_mp2::lccd_cepa0::{lccd, LccdConfig};
use ferric_mp2::mo_transform::{whitened_oo_vv, AoTier};
use ferric_mp2::mp3::mp3_energy;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;

/// The bar: rounding of a reordered `BᵀB` moves these by <= 1e-12 Ha.
const TOL: f64 = 1e-10;

const WATER: &str = "3\n\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    bounds: SchwarzBounds,
}

fn system(charge: i32, mult: usize) -> Sys {
    let mol = Molecule::parse_xyz(WATER, charge, mult).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    Sys {
        mol,
        obs,
        dfbs,
        bounds,
    }
}

fn scf_cfg() -> RhfConfig {
    RhfConfig::default()
        .with_density_conv(1e-10)
        .with_energy_conv(1e-11)
        .with_max_iter(300)
}

fn rhf(s: &Sys) -> ScfResult {
    let ctx = ParallelContext::default();
    let r = solve_rhf(
        &ctx,
        &s.mol,
        &s.obs,
        Operator::coulomb(),
        &s.bounds,
        &scf_cfg(),
    )
    .unwrap();
    assert!(r.converged);
    r
}

fn uhf(s: &Sys) -> ScfResult {
    let ctx = ParallelContext::default();
    let r = solve_uhf(&ctx, &s.mol, &s.obs, &s.bounds, &scf_cfg()).unwrap();
    assert!(r.converged);
    r
}

fn cc_cfg() -> CcConfig {
    CcConfig {
        max_iter: 300,
        energy_conv: 1e-12,
        ..Default::default()
    }
}

/// Compare `got` with the recorded value, or print it when recording.
fn anchor(what: &str, got: f64, recorded: f64) {
    if std::env::var_os("RI_B_ANCHORS_PRINT").is_some() {
        eprintln!("ANCHOR {what:<28} {got:+.15e} recorded {recorded:+.15e}");
        if recorded.is_nan() {
            return;
        }
    }
    let d = (got - recorded).abs();
    assert!(
        d < TOL,
        "{what}: {got:+.15e} vs recorded {recorded:+.15e} (|d| {d:.2e} >= {TOL:.0e})"
    );
}

#[test]
fn closed_shell_cc_family_matches_recorded() {
    let s = system(0, 1);
    let r = rhf(&s);
    let op = Operator::coulomb();
    let cfg = cc_cfg();

    let cs = ccsd_closed_shell(&s.mol, &s.obs, &s.dfbs, op, &r, &cfg).unwrap();
    anchor(
        "ccsd_closed_shell",
        cs.correlation_energy,
        -2.135061893245334e-1,
    );
    let t = ccsd_t_closed_shell(&s.mol, &s.obs, &s.dfbs, op, &r, &cs, &cfg).unwrap();
    anchor("ccsd_t_closed_shell", t, -3.067057942330987e-3);

    let so = ccsd(&s.mol, &s.obs, &s.dfbs, op, &r, &cfg).unwrap();
    anchor(
        "ccsd (spin-orbital)",
        so.correlation_energy,
        -2.135061893174541e-1,
    );
    let t_so = ccsd_t(&s.mol, &s.obs, &s.dfbs, op, &r, &so, &cfg).unwrap();
    anchor("ccsd_t (spin-orbital)", t_so, -3.067057939962599e-3);

    let d = ccd(&s.mol, &s.obs, &s.dfbs, op, &r, &cfg).unwrap();
    anchor("ccd", d.correlation_energy, -2.127715787663588e-1);

    let eom_cfg = EomCcsdConfig {
        n_roots: 2,
        conv_tol: 1e-8,
        ..Default::default()
    };
    let eom = eom_ccsd_singlets(&s.mol, &s.obs, &s.dfbs, op, &r, &cs, 0, &eom_cfg).unwrap();
    anchor(
        "eom_ccsd omega_0",
        eom.excitation_energies[0],
        2.999479406179815e-1,
    );
    anchor(
        "eom_ccsd omega_1",
        eom.excitation_energies[1],
        3.756848822251381e-1,
    );

    let fno = fno_reference_raw(
        &s.mol,
        &s.obs,
        &s.dfbs,
        op,
        &r,
        &cfg,
        &FnoConfig {
            criterion: FnoCriterion::Retained(0.99),
        },
    )
    .unwrap();
    anchor("fno e_mp2_full", fno.e_mp2_full, -2.040334570553824e-1);
    anchor("fno e_mp2_kept", fno.e_mp2_kept, -1.996929297244797e-1);

    let l = linlccd(&s.mol, &s.obs, &s.dfbs, op, &r, &cfg, LadderVariant::Full).unwrap();
    anchor(
        "linlccd (full)",
        l.correlation_energy,
        -1.511024504710472e-1,
    );

    // Exact at t_cut_pno = 0; the reference solver converges on its own.
    let hh = linlccd(&s.mol, &s.obs, &s.dfbs, op, &r, &cfg, LadderVariant::Hh).unwrap();
    let dl = dlpno_linlccd_hh(&s.mol, &s.obs, &s.dfbs, op, &r, &cfg, 0.0, None).unwrap();
    let dev = (dl.correlation_energy - hh.correlation_energy).abs();
    assert!(
        dev < 1e-9,
        "dlpno_linlccd_hh is {dev:.3e} Ha off linlccd (hh)"
    );
}

#[test]
fn open_shell_cc_family_matches_recorded() {
    let s = system(1, 2);
    let u = uhf(&s);
    let op = Operator::coulomb();
    let cfg = cc_cfg();
    let uc = u_ccsd(&s.mol, &s.obs, &s.dfbs, op, &u, &cfg).unwrap();
    anchor("u_ccsd", uc.correlation_energy, -1.698260860192477e-1);
    let ul = u_linlccd(&s.mol, &s.obs, &s.dfbs, op, &u, &cfg, LadderVariant::Full).unwrap();
    anchor(
        "u_linlccd (full)",
        ul.correlation_energy,
        -1.141801155817035e-1,
    );
}

#[test]
fn mp2_family_matches_recorded() {
    let s = system(0, 1);
    let r = rhf(&s);
    let op = Operator::coulomb();

    let m3 = mp3_energy(&s.mol, &s.obs, &s.dfbs, op, &r, 0, None).unwrap();
    anchor("mp3 e_mp3", m3.e_mp3, -6.893643611724398e-3);

    let lc = lccd(&s.mol, &s.obs, &s.dfbs, op, &r, &LccdConfig::default()).unwrap();
    anchor("lccd_cepa0", lc.e_corr, -2.158285141298373e-1);

    let att = attenuated_ri_mp2(
        &s.mol,
        &s.obs,
        &s.dfbs,
        &r,
        &AttenuatedMp2Config {
            screen_thresh: Some(1e-10),
            ..Default::default()
        },
    )
    .unwrap();
    anchor("attenuated (screened)", att.mp2_corr, -1.986482514168000e-1);

    let lap_ao = laplace_ri_mp2(&s.mol, &s.obs, &s.dfbs, op, &r, 7, 0, None).unwrap();
    anchor(
        "laplace_ri_mp2 (ao)",
        lap_ao.mp2_corr,
        -2.040335401256440e-1,
    );
    let lap_mo = LaplaceMp2::new(7)
        .compute_mo(&s.mol, &s.obs, &s.dfbs, op, &r, 0)
        .unwrap();
    anchor("laplace compute_mo", lap_mo, -2.040335401256442e-1);

    let sos_cfg = SosMp2Config::default();
    for (name, f) in [
        ("sos mo", SosFormulation::Mo),
        ("sos ao", SosFormulation::Ao),
    ] {
        let e = laplace_sos_mp2(&s.mol, &s.obs, &s.dfbs, op, &r, &sos_cfg, f).unwrap();
        anchor(
            name,
            e.sos_corr,
            if name == "sos mo" {
                -1.981723416390006e-1
            } else {
                -1.981723416390005e-1
            },
        );
    }

    // whitened_oo_vv: tr(BᵀB) is invariant under the factor choice.
    let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, &s.dfbs).unwrap();
    let nocc = s.mol.nelec() as usize / 2;
    let c = r.mos_r();
    let c_occ = c.slice(ndarray::s![.., ..nocc]).to_owned();
    let c_vir = c.slice(ndarray::s![.., nocc..]).to_owned();
    let (boo, bvv) = whitened_oo_vv(
        op,
        &s.obs,
        &s.dfbs,
        &v2c,
        &c_occ,
        Some(&c_vir),
        AoTier::Dense,
    )
    .unwrap();
    let sq = |b: &ndarray::Array2<f64>| b.iter().map(|x| x * x).sum::<f64>();
    anchor("whitened tr(BooT Boo)", sq(&boo), 8.974662016456501e0);
    anchor(
        "whitened tr(BvvT Bvv)",
        sq(&bvv.unwrap()),
        1.867970405464966e1,
    );
}

/// `ferric_mp2::rimp2::MO_STREAM_CHUNK` (crate-private): the aux rows per
/// dressing chunk.
const MO_STREAM_CHUNK: usize = 256;

/// The multi-chunk dressing on a real system. Water/cc-pVDZ with the
/// aug-cc-pVQZ-RI auxiliary set has naux = 328, so `DressedRi` dresses in two
/// chunks (256 rows, then an unaligned 72), which the cc-pVDZ-RI fixture above
/// (naux 84, one chunk) never does. The orbital basis stays at 24 functions,
/// so the run takes seconds.
///
/// Reference: an independent construction in this test, `B = M · X` as ONE
/// dense GEMM over all 328 aux rows (the single-chunk product), with `X` the
/// MO-transformed AO tensor formed here row by row and `M` the production
/// factor itself (`cholesky_inverse_sqrt` for `DressedRi::new`,
/// `metric_inverse_sqrt` for `whitened_oo_vv`; reusing it keeps the factor's
/// conditioning out of the comparison, so only the summation order of the
/// dressing differs). Compared: the RI-MP2 energy that `fno_reference_raw`
/// (closed-shell `DressedRi::block`) and `mp3_energy` (spin-orbital, its MP2
/// part) build from their dressed blocks, and `whitened_oo_vv`'s
/// `tr(BᵀB)`, at the file's `TOL`.
///
/// * Same contraction: agreement to rounding (a reordered sum over 328 rows,
///   relative ~1e-14 of |E| ~ 0.2 Ha, far under `TOL`).
/// * A dropped, doubled or misaligned second chunk: 72 of the 328 aux rows
///   go missing from (or are counted twice in) `BᵀB`, which moves the MP2
///   energy by far more than 1e-4 Ha.
///
/// MUTATION (seen to fail, 2026-12-05): skipping the last aux chunk in
/// `mo_transform::dress_rows` (`if q1 == naux && q0 > 0 { break; }` at the
/// top of the loop, which leaves the one-chunk fixtures above untouched)
/// fails this test; see the commit for the printed differences.
#[test]
fn multi_chunk_dressing_matches_the_single_gemm_product() {
    use ndarray::{s, Array2};
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("aug-cc-pvqz-rifit").unwrap()).unwrap();
    let naux = dfbs.nbasis();
    assert!(
        naux > MO_STREAM_CHUNK && !naux.is_multiple_of(MO_STREAM_CHUNK),
        "naux {naux} must span more than one dressing chunk, the last one partial"
    );
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let s = Sys {
        mol,
        obs,
        dfbs,
        bounds,
    };
    let r = rhf(&s);
    let op = Operator::coulomb();
    let nbas = s.obs.nbasis();
    let nocc = s.mol.nelec() as usize / 2;
    let nvir = nbas - nocc;
    let c = r.mos_r();
    let c_occ = c.slice(s![.., ..nocc]).to_owned();
    let c_vir = c.slice(s![.., nocc..]).to_owned();
    let eps = r.eps_r();

    // X^P_{pq} = Σ_μν C_μp (P|μν) C_νq, one aux row at a time, flattened to
    // (naux, np·nq); then the single dense dressing GEMM.
    let eri3 = ferric_integrals::threeindex::eri3_tensor(op, &s.obs, &s.dfbs).unwrap();
    let mo_rows = |cl: &Array2<f64>, cr: &Array2<f64>| {
        let mut x = Array2::<f64>::zeros((naux, cl.ncols() * cr.ncols()));
        for p in 0..naux {
            let row = cl.t().dot(&eri3.slice(s![p, .., ..])).dot(cr);
            x.row_mut(p)
                .assign(&row.iter().copied().collect::<ndarray::Array1<f64>>());
        }
        x
    };
    let v2c = ferric_integrals::threeindex::coulomb_metric_2c(op, &s.dfbs).unwrap();
    let chol = ferric_mp2::rimp2::cholesky_inverse_sqrt(&v2c).unwrap();
    let b_ov = chol.dot(&mo_rows(&c_occ, &c_vir));

    // Closed-shell RI-MP2 from the reference B.
    let mut e_ref = 0.0;
    for i in 0..nocc {
        for j in 0..nocc {
            let bi = b_ov.slice(s![.., i * nvir..(i + 1) * nvir]);
            let bj = b_ov.slice(s![.., j * nvir..(j + 1) * nvir]);
            let g = bi.t().dot(&bj); // (ia|jb)
            for a in 0..nvir {
                for b in 0..nvir {
                    let d = eps[i] + eps[j] - eps[nocc + a] - eps[nocc + b];
                    e_ref += g[(a, b)] * (2.0 * g[(a, b)] - g[(b, a)]) / d;
                }
            }
        }
    }
    let cmp = |what: &str, got: f64, want: f64| {
        let d = (got - want).abs();
        eprintln!("MULTI-CHUNK {what:<24} {got:+.15e} single GEMM {want:+.15e} |d| {d:.2e}");
        assert!(
            d < TOL,
            "{what}: {got:+.15e} vs single GEMM {want:+.15e} (|d| {d:.2e})"
        );
    };

    let cfg = cc_cfg();
    let fno = fno_reference_raw(
        &s.mol,
        &s.obs,
        &s.dfbs,
        op,
        &r,
        &cfg,
        &FnoConfig {
            criterion: FnoCriterion::Retained(0.99),
        },
    )
    .unwrap();
    cmp("fno e_mp2_full", fno.e_mp2_full, e_ref);
    let m3 = mp3_energy(&s.mol, &s.obs, &s.dfbs, op, &r, 0, None).unwrap();
    cmp("mp3 e_mp2", m3.e_mp2, e_ref);

    let vis = ferric_mp2::rimp2::metric_inverse_sqrt(&v2c, op).unwrap();
    let sq = |b: &Array2<f64>| b.iter().map(|x| x * x).sum::<f64>();
    let (boo, bvv) = whitened_oo_vv(
        op,
        &s.obs,
        &s.dfbs,
        &v2c,
        &c_occ,
        Some(&c_vir),
        AoTier::Dense,
    )
    .unwrap();
    cmp(
        "whitened tr(BooT Boo)",
        sq(&boo),
        sq(&vis.dot(&mo_rows(&c_occ, &c_occ))),
    );
    cmp(
        "whitened tr(BvvT Bvv)",
        sq(&bvv.unwrap()),
        sq(&vis.dot(&mo_rows(&c_vir, &c_vir))),
    );
}
