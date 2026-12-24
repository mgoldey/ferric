//! The dense RPA-variant route (`ferric_rpa::exchange_variants`) on real
//! molecules, against independent references already in the repository.
//!
//! * dRPA: the PySCF numpy plasmon references of
//!   `testdata/reference/validation/drpa_amplitude/` (water/6-31G, both
//!   frozen-core settings) and the in-crate `canonical_plasmon_drpa`.
//! * Second order: the MP2 that every exchange variant reduces to is checked
//!   against `ri_mp2` / `u_ri_mp2` on the same integrals.
//! * Unrestricted: a spin-symmetric UHF must give the restricted energies;
//!   OH/cc-pVDZ dRPA is pinned to the PySCF U-RI-RPA value that
//!   `tests/u_pdep_rpa.rs` uses.
//! * Stability: stretched H2/6-31G loses the RHF triplet channel (the RPAx
//!   instability), which must be reported per channel, with dRPA and SOSEX
//!   still evaluated (their channel has `A − B = Δ` and `A + B = Δ + 2K`,
//!   positive for any reference with positive gaps).
//! * RPAx plasmon (`run_rpax`): second order equal to RI-MP2 (Coulomb and
//!   erfc), exchange-off singlet equal to the dRPA plasmon, water/aug-cc-pVDZ
//!   against the Python prototype's channel energies, and the stretched-H2
//!   triplet instability reported with its smallest Ω².

use std::path::{Path, PathBuf};

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::drpa_amplitude::{canonical_plasmon_drpa, AmplitudeDrpaConfig};
use ferric_mp2::rimp2::{ri_mp2, RiMp2Config};
use ferric_mp2::u_rimp2::u_ri_mp2;
use ferric_rpa::exchange_variants::build_ring_problem;
use ferric_rpa::RingIntegrals::{Exact, Ri};
use ferric_rpa::{run_rpa_variants, run_rpax, RpaVariant, RpaVariantsConfig, RpaVariantsResult};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::{solve_uhf, UhfConfig};
use ferric_scf::ScfResult;

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("workspace root")
        .to_path_buf()
}

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
}

fn sys(xyz: &str, charge: i32, mult: usize, obs: &str, aux: &str) -> Sys {
    let mol = Molecule::parse_xyz(xyz, charge, mult).unwrap();
    let o = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let d = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    Sys {
        mol,
        obs: o,
        dfbs: d,
    }
}

fn rhf(s: &Sys) -> ScfResult {
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let cfg = RhfConfig::default()
        .with_energy_conv(1e-11)
        .with_density_conv(1e-10)
        .with_max_iter(200);
    let r = solve_rhf(
        &ParallelContext::default(),
        &s.mol,
        &s.obs,
        op,
        &bounds,
        &cfg,
    )
    .unwrap();
    assert!(r.converged);
    r
}

fn uhf(s: &Sys) -> ScfResult {
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &s.obs).unwrap();
    let cfg = UhfConfig::default()
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9)
        .with_max_iter(300);
    let r = solve_uhf(&ParallelContext::default(), &s.mol, &s.obs, &bounds, &cfg).unwrap();
    assert!(r.converged);
    r
}

fn run(s: &Sys, scf: &ScfResult, frozen_core: usize) -> RpaVariantsResult {
    let cfg = RpaVariantsConfig {
        frozen_core,
        ..Default::default()
    };
    run_rpa_variants(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), scf, &cfg).unwrap()
}

fn water_631g() -> Sys {
    let text =
        std::fs::read_to_string(workspace_root().join("testdata/molecules/validation/h2o.xyz"))
            .unwrap();
    sys(&text, 0, 1, "6-31g", "cc-pvdz-ri")
}

fn reference_e_corr(frozen_core: usize) -> f64 {
    let path = workspace_root().join("testdata/reference/validation/drpa_amplitude/h2o_6-31g.json");
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    v["frozen_core"][frozen_core.to_string()]["e_corr"]
        .as_f64()
        .unwrap()
}

/// dRPA against PySCF's plasmon value (the Riccati validation's 3e-10 bar,
/// which covers the SCF and integral floor between the codes) and against
/// ferric's own plasmon formula; MP2 against RI-MP2.
#[test]
fn drpa_and_mp2_match_independent_routes_on_water() {
    let s = water_631g();
    let scf = rhf(&s);
    for fc in [0usize, 1] {
        let r = run(&s, &scf, fc);
        let e = r.energy(RpaVariant::Drpa).unwrap();
        let want = reference_e_corr(fc);
        assert!(
            (e - want).abs() < 3e-10,
            "fc {fc}: dRPA {e:.12} vs PySCF {want:.12}"
        );
        let plasmon = canonical_plasmon_drpa(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &scf,
            &AmplitudeDrpaConfig {
                frozen_core: fc,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            (e - plasmon).abs() < 1e-11,
            "fc {fc}: dRPA {e} vs plasmon {plasmon}"
        );
        let mp2 = ri_mp2(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &scf,
            &RiMp2Config {
                frozen_core: fc,
                ..Default::default()
            },
        )
        .unwrap()
        .mp2_corr;
        assert!(
            (r.mp2 - mp2).abs() < 1e-10,
            "fc {fc}: MP2 {} vs RI-MP2 {mp2}",
            r.mp2
        );
        assert!(
            r.max_riccati_residual < 1e-10,
            "residual {}",
            r.max_riccati_residual
        );
        assert!(r.stability.iter().all(|c| c.stable));
        for (v, o) in &r.variants {
            let e = o
                .energy()
                .unwrap_or_else(|| panic!("{v:?} unavailable: {o:?}"));
            assert!(
                e < 0.0 && e > 2.0 * r.mp2,
                "{v:?} = {e} implausible beside MP2 {}",
                r.mp2
            );
        }
    }
}

/// A UHF on closed-shell water takes the spin-orbital path; every variant but
/// SO1 must equal the spin-adapted value.
#[test]
fn spin_symmetric_uhf_matches_restricted() {
    let s = water_631g();
    let r = run(&s, &rhf(&s), 1);
    let u = run(&s, &uhf(&s), 1);
    assert!(u.unrestricted && !r.unrestricted);
    for v in RpaVariant::ALL {
        let er = r.energy(v).unwrap();
        match u.energy(v) {
            Some(eu) => assert!((er - eu).abs() < 2e-8, "{v:?}: RHF {er} vs UHF {eu}"),
            None => assert_eq!(v, RpaVariant::So1),
        }
    }
    assert!((r.mp2 - u.mp2).abs() < 2e-8);
}

/// OH/cc-pVDZ: U-dRPA against PySCF U-RI-RPA (-0.1845116418, the value
/// `tests/u_pdep_rpa.rs` pins; PySCF's 20-point frequency grid and SCF
/// convergence set the bar), U-MP2 against `u_ri_mp2` on the same integrals.
#[test]
fn open_shell_oh_drpa_matches_pyscf_and_mp2_matches_u_rimp2() {
    let s = sys(
        "2\noh\nO 0 0 0\nH 0 0 0.97\n",
        0,
        2,
        "cc-pvdz",
        "cc-pvdz-ri",
    );
    let scf = uhf(&s);
    let r = run(&s, &scf, 0);
    let e = r.energy(RpaVariant::Drpa).unwrap();
    assert!(
        (e - (-0.1845116418)).abs() < 2e-5,
        "OH U-dRPA {e:.10} vs PySCF -0.1845116418"
    );
    let ump2 = u_ri_mp2(
        &s.mol,
        &s.obs,
        &s.dfbs,
        Operator::coulomb(),
        &scf,
        &RiMp2Config::default(),
    )
    .unwrap()
    .mp2_corr;
    assert!(
        (r.mp2 - ump2).abs() < 1e-10,
        "U-MP2 {} vs u_ri_mp2 {ump2}",
        r.mp2
    );
    assert!(r.energy(RpaVariant::So1).is_none());
    for v in [
        RpaVariant::Sosex,
        RpaVariant::RpaxI,
        RpaVariant::RpaxII,
        RpaVariant::Rpax2,
        RpaVariant::So2,
    ] {
        let x = r.energy(v).unwrap_or_else(|| {
            panic!(
                "{v:?} unavailable on OH: {:#?} {:?}",
                r.stability, r.variants
            )
        });
        assert!(x < 0.0, "{v:?} = {x}");
    }
    // OH ²Π UHF: the spin rotation (spin-flip block) and the πx/πy rotation
    // (spin-conserving block) are zero modes, reported, not instabilities.
    for ch in ["spin-flip-exchange", "spin-conserving-exchange"] {
        let c = r.stability.iter().find(|c| c.channel == ch).unwrap();
        assert!(c.stable && c.zero_modes() >= 1, "{c:?}");
    }
    assert!(
        r.notes.iter().any(|n| n.starts_with("RPAx-I")),
        "{:?}",
        r.notes
    );
}

/// Open-shell RPAx with a zero mode of `A - B` and `A + B` at once, on exact
/// integrals, against a numpy program on PySCF integrals that never treats the
/// mode: it adds `eps` to both matrices and extrapolates to `eps = 0`
/// (six shifts from 1e-3 Eh down, Cholesky and a symmetric eigensolve). Eh, all
/// electrons, no counterpoise.
///
/// The spin rotation of a UHF has different null vectors in the two matrices,
/// with a cosine that falls with spin contamination: 0.994 for OH, 0.986 for
/// NH2 and 0.616 for allyl (`<S^2> - 3/4` = 0.0033, 0.0072, 0.312). OH
/// adds the turn of its pi hole, one vector common to both.
#[test]
fn rpax_with_zero_modes_in_both_matrices_matches_the_shifted_limit() {
    let allyl = "8\nallyl\nC 0 0 0.4343\nC 0 1.2277 -0.1956\nC 0 -1.2277 -0.1956\n\
                 H 0 0 1.5205\nH 0 2.1497 0.3656\nH 0 -2.1497 0.3656\n\
                 H 0 1.3069 -1.2722\nH 0 -1.3069 -1.2722\n";
    let file = |name: &str| {
        std::fs::read_to_string(workspace_root().join("testdata/molecules").join(name)).unwrap()
    };
    // (geometry, E of the conserving and the flip channel, cosines, zero modes of the first)
    let cases = [
        (
            file("oh.xyz"),
            [-0.02810356750, -0.03528896155],
            [Some(1.0), Some(0.99353)],
            1,
        ),
        (
            file("nh2.xyz"),
            [-0.05181037058, -0.06163181913],
            [None, Some(0.985759)],
            0,
        ),
        (
            allyl.to_string(),
            [-0.20902631824, -0.24017620386],
            [None, Some(0.616016)],
            0,
        ),
    ];
    for (xyz, want, cos, first) in &cases {
        let s = sys(xyz, 0, 2, "sto-3g", "cc-pvdz-ri");
        let name = xyz.lines().nth(1).unwrap();
        let scf = uhf(&s);
        let r = run_rpax(&s.mol, &s.obs, Exact, Operator::coulomb(), &scf, 0, None).unwrap();
        for (k, c) in r.channels.iter().enumerate() {
            let e = c.plasmon.unwrap_or_else(|| panic!("{name}: {c:?}"));
            println!("{name} {}: {e:.11} vs {:.11}", c.channel, want[k]);
            // The two SCFs and the 4-decimal coordinates set the bar.
            assert!((e - want[k]).abs() < 2e-8, "{name}: {e:.11} vs {}", want[k]);
            let z = &c.stability;
            let n = if k == 0 { *first } else { 1 };
            assert_eq!((z.zero_modes_a_minus_b, z.zero_modes_a_plus_b), (n, n));
            match (z.zero_mode_overlap, cos[k]) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 1e-4, "{name}: cosine {a}"),
                (a, b) => assert_eq!(a, b, "{name}"),
            }
        }
        // RPAx-II is the same energy from the amplitudes of these limits.
        let p = build_ring_problem(&s.mol, &s.obs, Exact, Operator::coulomb(), &scf, 0, None);
        let v = p
            .unwrap()
            .energies(&[RpaVariant::RpaxII, RpaVariant::So2], 8)
            .unwrap();
        let (a, b) = (v.energy(RpaVariant::RpaxII).unwrap(), r.e_corr.unwrap());
        assert!((a - b).abs() < 1e-8, "{name}: RPAx-II {a} vs RPAx {b}");
        // SO2 reads the spin-conserving amplitudes: 47 mEh wide for OH, by the
        // way its shared zero is reached, and unique for the other two.
        assert_eq!(v.energy(RpaVariant::So2).is_none(), *first == 1, "{name}");
    }
}

fn h2(r_angstrom: f64) -> Sys {
    sys(
        &format!("2\nh2\nH 0 0 0\nH 0 0 {r_angstrom}\n"),
        0,
        1,
        "6-31g",
        "cc-pvdz-ri",
    )
}

/// H2/6-31G: stable at equilibrium; stretched, the RHF triplet channel of
/// the exchange kernel goes unstable, RPAx-II and SO1 report why, and the
/// direct channel (dRPA, SOSEX) stays real.
#[test]
fn stretched_h2_reports_the_triplet_instability() {
    let eq = h2(0.74);
    let r = run(&eq, &rhf(&eq), 0);
    assert!(r.stability.iter().all(|c| c.stable), "{:?}", r.stability);

    let st = h2(3.0);
    let r = run(&st, &rhf(&st), 0);
    let trip = r
        .stability
        .iter()
        .find(|c| c.channel == "triplet-exchange")
        .unwrap();
    assert!(!trip.stable, "{trip:?}");
    assert!(r.energy(RpaVariant::RpaxII).is_none());
    assert!(r.energy(RpaVariant::So1).is_none());
    assert!(r.energy(RpaVariant::Drpa).is_some());
    assert!(r.energy(RpaVariant::Sosex).is_some());
    let direct = r
        .stability
        .iter()
        .find(|c| c.channel == "singlet-direct")
        .unwrap();
    assert!(direct.stable && direct.min_eig_a_minus_b > 0.0);
}

/// RPAx (TDHF kernel, `½[E_pl(S) + 3 E_pl(T)]`) on water/6-31G: its
/// second-order term is RI-MP2 with exchange on the same integrals (a sharp
/// identity), its plasmon energy is RPAx-II, and with exchange switched off
/// (`J' = X' = 0`) the singlet plasmon is the canonical dRPA plasmon energy.
#[test]
fn rpax_second_order_is_ri_mp2_and_exchange_off_is_drpa() {
    let s = water_631g();
    let scf = rhf(&s);
    for fc in [0usize, 1] {
        let x = run_rpax(
            &s.mol,
            &s.obs,
            Ri(&s.dfbs),
            Operator::coulomb(),
            &scf,
            fc,
            None,
        )
        .unwrap();
        let mp2 = ri_mp2(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &scf,
            &RiMp2Config {
                frozen_core: fc,
                ..Default::default()
            },
        )
        .unwrap()
        .mp2_corr;
        assert!(
            (x.second_order - mp2).abs() < 1e-10,
            "fc {fc}: RPAx E2 {} vs RI-MP2 {mp2}",
            x.second_order
        );
        let e = x.energy().unwrap();
        let ii = run(&s, &scf, fc).energy(RpaVariant::RpaxII).unwrap();
        assert!((e - ii).abs() < 1e-10, "fc {fc}: RPAx {e} vs RPAx-II {ii}");

        let mut p = build_ring_problem(
            &s.mol,
            &s.obs,
            Ri(&s.dfbs),
            Operator::coulomb(),
            &scf,
            fc,
            None,
        )
        .unwrap();
        let k = p.direct.k.clone().unwrap();
        p.direct.a_x = k.clone();
        p.direct.b_x = k;
        let singlet = p.rpax(None).unwrap().channels[0].plasmon.unwrap();
        let drpa = canonical_plasmon_drpa(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &scf,
            &AmplitudeDrpaConfig {
                frozen_core: fc,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            (singlet - drpa).abs() < 1e-11,
            "fc {fc}: exchange-off singlet {singlet} vs dRPA plasmon {drpa}"
        );
    }
}

/// Water/aug-cc-pVDZ (aux aug-cc-pVDZ-RIFIT, frozen core 1, RHF with RI-JK
/// def2-universal-jkfit, density_conv 1e-10; a monomer, so no CP question)
/// against the Python prototype `benchmarks/srlr_fit/rpax/rsx_proto.py`
/// (untracked; run 2026-12-17 on the rc14 wheel as `rsx_proto.py h2o.xyz
/// --basis adz --omega-ang 0.5 --no-erf` with `run_rhf` patched to
/// `density_conv=1e-10, max_iter=300`). It builds `J`, `J'`, `X'` from
/// `compute_eri3_mo`/`compute_metric_2c` with a symmetric `V^-1/2` and
/// diagonalizes the two channels itself. Values (Eh): Coulomb singlet
/// plasmon −0.2052256527468046, triplet −0.1337035491150118, E_RPAx =
/// ½(S + 3T) = −0.30316815004592; erfc at ω = 0.5 Å⁻¹ (0.2645886 bohr⁻¹;
/// every block and the fitting metric erfc) singlet −0.16690295627554974,
/// triplet −0.10093052821258652, E_RPAx = −0.23484727045665466. Its RI-MP2
/// (−0.2193945766651983 Coulomb, −0.20756446195851602 erfc) equals
/// ½[E2(S) + 3 E2(T)] to 1e-16 there.
#[test]
fn rpax_matches_the_prototype_on_water_adz() {
    let s = sys(
        &std::fs::read_to_string(workspace_root().join("testdata/molecules/validation/h2o.xyz"))
            .unwrap(),
        0,
        1,
        "aug-cc-pvdz",
        "aug-cc-pvdz-rifit",
    );
    let jk = ferric_scf::options::AuxBasis::parse("def2-universal-jkfit").unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &s.obs).unwrap();
    let cfg = RhfConfig::default()
        .with_density_conv(1e-10)
        .with_max_iter(300)
        .with_df_j_aux(jk.clone())
        .with_df_k_aux(jk);
    let scf = solve_rhf(
        &ParallelContext::default(),
        &s.mol,
        &s.obs,
        op,
        &bounds,
        &cfg,
    )
    .unwrap();
    assert!(scf.converged);
    let omega = 0.5 * 0.529177210903;
    for (op, want_s, want_t, want) in [
        (
            Operator::coulomb(),
            -0.2052256527468046,
            -0.1337035491150118,
            -0.30316815004592,
        ),
        (
            Operator::erfc(omega),
            -0.16690295627554974,
            -0.10093052821258652,
            -0.23484727045665466,
        ),
    ] {
        let x = run_rpax(&s.mol, &s.obs, Ri(&s.dfbs), op, &scf, 1, None).unwrap();
        let (es, et) = (
            x.channels[0].plasmon.unwrap(),
            x.channels[1].plasmon.unwrap(),
        );
        let e = x.energy().unwrap();
        eprintln!(
            "{:?}: S {es:.12} ({:+.2e}) T {et:.12} ({:+.2e}) RPAx {e:.12} ({:+.2e}); \
             min Omega^2 S {:?} T {:?}",
            op.kind,
            es - want_s,
            et - want_t,
            e - want,
            x.channels[0].stability.min_omega_sq,
            x.channels[1].stability.min_omega_sq,
        );
        for (got, want) in [(es, want_s), (et, want_t), (e, want)] {
            assert!((got - want).abs() < PROTOTYPE_BAR, "{got} vs {want}");
        }
        assert!((x.second_order - x.mp2).abs() < 1e-12);
    }
}

/// Agreement bar with the prototype (rc14 wheel, same SCF settings; its
/// `V^-1/2` is symmetric with a 1e-10 relative eigenvalue cut, this one
/// Cholesky). Measured 2026-12-17: 0 (Coulomb) and 1.3e-13 Eh (erfc), so
/// 1e-10 leaves room for BLAS summation order only.
const PROTOTYPE_BAR: f64 = 1e-10;

/// erfc: the second-order term is the attenuated RI-MP2 of the same
/// operator (every block, `J`, `J'`, `X'`, under erfc).
#[test]
fn rpax_erfc_second_order_is_attenuated_ri_mp2() {
    let s = water_631g();
    let scf = rhf(&s);
    let op = Operator::erfc(0.3);
    let x = run_rpax(&s.mol, &s.obs, Ri(&s.dfbs), op, &scf, 1, None).unwrap();
    let mp2 = ri_mp2(
        &s.mol,
        &s.obs,
        &s.dfbs,
        op,
        &scf,
        &RiMp2Config {
            frozen_core: 1,
            ..Default::default()
        },
    )
    .unwrap()
    .mp2_corr;
    assert!(
        (x.second_order - mp2).abs() < 1e-10,
        "erfc RPAx E2 {} vs attenuated RI-MP2 {mp2}",
        x.second_order
    );
    let coulomb = run_rpax(
        &s.mol,
        &s.obs,
        Ri(&s.dfbs),
        Operator::coulomb(),
        &scf,
        1,
        None,
    )
    .unwrap();
    let (e, ec) = (x.energy().unwrap(), coulomb.energy().unwrap());
    assert!(e < 0.0 && e > ec, "erfc {e} vs Coulomb {ec}");
}

/// Stretched H2/6-31G (3.0 Å): the RHF triplet RPAx channel is unstable.
/// No energy, never a NaN: the error names the channel and its smallest Ω².
#[test]
fn rpax_reports_the_stretched_h2_triplet_instability() {
    let st = h2(3.0);
    let x = run_rpax(
        &st.mol,
        &st.obs,
        Ri(&st.dfbs),
        Operator::coulomb(),
        &rhf(&st),
        0,
        None,
    )
    .unwrap();
    let t = &x.channels[1];
    eprintln!("stretched H2 triplet: {:?}", t.stability);
    assert!(x.e_corr.is_none() && t.plasmon.is_none() && !t.stability.stable);
    assert!(x.channels[0].plasmon.is_some_and(f64::is_finite));
    let err = format!("{}", x.energy().unwrap_err());
    assert!(err.contains("triplet-exchange"), "{err}");
    let w2 = t
        .stability
        .min_omega_sq
        .expect("one of A -+ B stays positive definite");
    assert!(w2 < 0.0, "{w2}");
}

/// Exact four-centre route (`RingIntegrals::Exact`) on water/6-31G, frozen
/// core 1: its second-order term is canonical (exact-ERI) MP2 to 1e-10 Eh,
/// Coulomb and erfc(0.3). The RI-minus-exact RPAx difference (cc-pVDZ-RI) is
/// reported next to the RI-MP2-minus-canonical-MP2 difference and must be of
/// the same size: the fit error of the ring blocks is the fit error of MP2's.
#[test]
fn rpax_exact_route_is_canonical_mp2_and_ri_error_matches_mp2s() {
    use ferric_mp2::canonical::canonical_mp2;
    let s = water_631g();
    let scf = rhf(&s);
    for op in [Operator::coulomb(), Operator::erfc(0.3)] {
        let exact = run_rpax(&s.mol, &s.obs, Exact, op, &scf, 1, None).unwrap();
        let ri = run_rpax(&s.mol, &s.obs, Ri(&s.dfbs), op, &scf, 1, None).unwrap();
        let mp2_exact = canonical_mp2(&s.mol, &s.obs, op, &scf, 1).unwrap();
        assert!(
            (exact.second_order - mp2_exact).abs() < 1e-10,
            "{:?}: exact-route RPAx E2 {} vs canonical MP2 {mp2_exact}",
            op.kind,
            exact.second_order
        );
        let d_rpax = ri.energy().unwrap() - exact.energy().unwrap();
        let d_mp2 = ri.second_order - mp2_exact;
        eprintln!(
            "{:?}: RPAx exact {:.12} RI {:.12} (RI - exact {d_rpax:+.3e}); \
             MP2 exact {mp2_exact:.12} RI {:.12} (RI - exact {d_mp2:+.3e}); ratio {:.3}",
            op.kind,
            exact.energy().unwrap(),
            ri.energy().unwrap(),
            ri.second_order,
            d_rpax / d_mp2
        );
        let ratio = (d_rpax / d_mp2).abs();
        assert!(
            d_mp2.abs() > 1e-7,
            "{:?}: RI-MP2 fit error {d_mp2}",
            op.kind
        );
        assert!(
            (0.2..5.0).contains(&ratio),
            "{:?}: RPAx RI error {d_rpax} vs MP2 RI error {d_mp2}",
            op.kind
        );
    }
}
