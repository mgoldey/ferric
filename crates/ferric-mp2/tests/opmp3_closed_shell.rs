//! The closed-shell spin-adapted RI OP-MP3 route (`opmp3_closed_shell`)
//! against the spin-blocked unrestricted RI route (`u_mp3`) on the same
//! closed-shell reference, orbitals and fitting basis.
//!
//! * Oracle: the spin-blocked route, an independent implementation of the
//!   same MP3 (its residual is proved equal to spin-orbital MP3 in
//!   `scripts/ump3_spin_blocks_sympy.py`, the closed-shell one in
//!   `scripts/opmp3_closed_shell_sympy.py`).
//! * Right: every family energy, both channels of `E2` and `E3`, and every
//!   element of the four W matrices per order agree to 1e-10 Eh. The two
//!   routes share the SCF and the semicanonical orbitals; they differ in the
//!   RI dressing (`DressedRi` against `u_mp3_eri`'s `V^{-1/2}`, both the
//!   Coulomb metric, equal to rounding) and in every contraction order, so
//!   the expected difference is rounding, ~1e-14 Eh; 1e-10 is the task bar.
//! * Not vacuous: the energies themselves are checked non-zero, the PBE0
//!   (RKS) reference has a non-zero `E_NBS`, and the He case has one
//!   occupied orbital (no same-spin pair: `W^SS = 0` on both routes).

#[path = "common/in_core_mp3_peaks.rs"]
mod in_core_mp3_peaks;

use ferric_core::basis;
use ferric_core::linalg::contraction_tolerance;
use ferric_core::mol::Molecule;
use ferric_integrals::operator::Operator;
use ferric_mp2::opmp3::{WChannels, WMatrices};
use ferric_mp2::opmp3_closed_shell::{
    cs_opmp3_layout, cs_opmp3_plan, cs_opmp3_w, cs_opmp3_w_at, CsOpmp3Amplitudes, CsOpmp3Shape,
    CsOpmp3Tiers, CsOpmp3Widths,
};
use ferric_mp2::opmp3_driver::{
    opmp3_on, opmp3_on_route, opmp3_preflight, opmp3_scf, Opmp3Config, Opmp3Integrals,
    Opmp3RefKind, Opmp3Result, Opmp3Route,
};
use ferric_mp2::third_order::{Output, RING_BLOCK_MAX};
use ferric_mp2::u_mp3::UMp3SpinReference;
use ferric_mp2::u_mp3::{u_mp3_plan, UMp3Channels, UMp3Dims, UMp3EriKind};
use ferric_scf::PreparedSystem;
use ferric_tensors::contract::ladder::PAIR_BLOCK;
use ferric_tensors::store::{StoragePolicy, Tier};

const WATER: &str = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n";
const WATER_DIMER: &str = "6\n\nO -1.551007 -0.114520 0.0\nH -1.934259 0.762503 0.0\n\
     H -0.599677 0.040712 0.0\nO 1.350625 0.111469 0.0\nH 1.680398 -0.373741 -0.758561\n\
     H 1.680398 -0.373741 0.758561\n";
const HE: &str = "1\n\nHe 0 0 0\n";
const OH: &str = "2\n\nO 0 0 0\nH 0 0 0.97\n";

/// The task bar for the two routes (Eh).
const BAR: f64 = 1e-10;

struct Pair {
    cs: Opmp3Result,
    spin_blocked: Opmp3Result,
}

fn both_routes(xyz: &str, reference: &str, frozen_core: usize) -> Pair {
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let mut config = Opmp3Config::new(Opmp3RefKind::parse_config_str(reference).unwrap());
    config.frozen_core = frozen_core;
    let scf = opmp3_scf(&sys, &config).unwrap();
    let ri = Opmp3Integrals::Ri(&aux);
    assert_eq!(Opmp3Route::select(&scf, ri), Opmp3Route::ClosedShellRi);
    Pair {
        cs: opmp3_on(&sys, &scf, ri, &config).unwrap(),
        spin_blocked: opmp3_on_route(&sys, &scf, ri, &config, Opmp3Route::SpinBlocked).unwrap(),
    }
}

fn close(ctx: &str, a: f64, b: f64) {
    assert!(
        (a - b).abs() <= BAR,
        "{ctx}: closed-shell {a:.14} vs spin-blocked {b:.14}"
    );
}

fn channels(ctx: &str, a: &UMp3Channels, b: &UMp3Channels) {
    close(&format!("{ctx} aa"), a.aa, b.aa);
    close(&format!("{ctx} bb"), a.bb, b.bb);
    close(&format!("{ctx} ab (OS)"), a.ab, b.ab);
    close(&format!("{ctx} SS"), a.same_spin(), b.same_spin());
}

fn matrices(ctx: &str, a: &WChannels, b: &WChannels) {
    for s in 0..2 {
        for (name, x, y) in [("SS", &a.ss[s], &b.ss[s]), ("OS", &a.os[s], &b.os[s])] {
            assert_eq!(x.dim(), y.dim(), "{ctx} {name}[{s}] shape");
            let d = (x - y).iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(d <= BAR, "{ctx} W^{name}[{s}]: max |diff| {d:.3e}");
        }
    }
}

fn agree(label: &str, p: &Pair) {
    let (a, b) = (&p.cs, &p.spin_blocked);
    close(&format!("{label} E_HF"), a.e_hf, b.e_hf);
    close(&format!("{label} E_NBS"), a.e_nbs, b.e_nbs);
    let (m, n) = (&a.models, &b.models);
    for (name, x, y) in [
        ("MP2", m.mp2, n.mp2),
        ("MP3", m.mp3, n.mp3),
        ("P-MP3", m.p_mp3, n.p_mp3),
        ("OP-MP3", m.op_mp3, n.op_mp3),
        ("SOP-MP3", m.sop_mp3, n.sop_mp3),
        ("SSD-OPMP3", m.ssd_opmp3, n.ssd_opmp3),
    ] {
        close(&format!("{label} {name}"), x, y);
    }
    channels(&format!("{label} E2"), &a.e2, &b.e2);
    channels(&format!("{label} E3"), &a.e3, &b.e3);
    let (WMatrices { w2, w3 }, WMatrices { w2: v2, w3: v3 }) = (&a.w, &b.w);
    matrices(&format!("{label} W2"), w2, v2);
    matrices(&format!("{label} W3"), w3, v3);
    assert_eq!(a.dims, b.dims, "{label} dims");
    assert!(
        m.mp2 < -1e-3 && (m.mp3 - m.mp2).abs() > 1e-4,
        "{label}: vacuous"
    );
    assert!(
        a.peak_bytes < b.peak_bytes,
        "{label}: closed-shell peak {} not below spin-blocked {}",
        a.peak_bytes,
        b.peak_bytes
    );
}

#[test]
fn water_hf_all_electron_closed_shell_equals_spin_blocked() {
    agree("H2O/cc-pVDZ HF fc0", &both_routes(WATER, "hf", 0));
}

#[test]
fn water_hf_frozen_core_closed_shell_equals_spin_blocked() {
    agree("H2O/cc-pVDZ HF fc1", &both_routes(WATER, "hf", 1));
}

/// An RKS reference: the HF Fock of the RKS density is the same for both
/// spins, so the closed-shell route applies; `E_NBS` is non-zero there.
#[test]
fn water_pbe0_reference_closed_shell_equals_spin_blocked() {
    let p = both_routes(WATER, "pbe0", 1);
    assert!(p.cs.e_nbs < -1e-6, "PBE0 E_NBS {}", p.cs.e_nbs);
    agree("H2O/cc-pVDZ PBE0 fc1", &p);
}

/// One occupied orbital: no same-spin pair, `W^SS = 0` exactly on both.
#[test]
fn helium_single_pair_closed_shell_equals_spin_blocked() {
    let p = both_routes(HE, "hf", 0);
    for w in [&p.cs.w.w2, &p.cs.w.w3] {
        assert!(w.ss.iter().all(|m| m.iter().all(|&x| x == 0.0)));
    }
    let (a, b) = (&p.cs.models, &p.spin_blocked.models);
    for (x, y) in [(a.mp2, b.mp2), (a.mp3, b.mp3), (a.op_mp3, b.op_mp3)] {
        close("He/cc-pVDZ", x, y);
    }
    channels("He E2", &p.cs.e2, &p.spin_blocked.e2);
    channels("He E3", &p.cs.e3, &p.spin_blocked.e3);
}

/// No virtual orbital (He/STO-3G): both routes give zero correlation and no
/// panic (`on_entries_never_panic` caught a zero-width chunking here).
#[test]
fn helium_minimal_basis_without_virtuals_is_zero_on_both_routes() {
    let mol = Molecule::parse_xyz(HE, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let config = Opmp3Config::new(Opmp3RefKind::Hf);
    let scf = opmp3_scf(&sys, &config).unwrap();
    let ri = Opmp3Integrals::Ri(&aux);
    for route in [Opmp3Route::ClosedShellRi, Opmp3Route::SpinBlocked] {
        let r = opmp3_on_route(&sys, &scf, ri, &config, route).unwrap();
        assert_eq!(r.dims.nv_a, 0, "{route:?}");
        assert_eq!((r.models.mp2, r.models.mp3), (0.0, 0.0), "{route:?}");
    }
}

/// What the closed-shell route cannot do is refused with the reason: exact
/// integrals, and an open-shell (ROHF) reference; the default routes them
/// to the spin-blocked route instead.
#[test]
fn closed_shell_route_refuses_exact_integrals_and_open_shells() {
    let config = Opmp3Config::new(Opmp3RefKind::Hf);
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let scf = opmp3_scf(&sys, &config).unwrap();
    assert_eq!(
        Opmp3Route::select(&scf, Opmp3Integrals::Exact),
        Opmp3Route::SpinBlocked
    );
    let err = opmp3_on_route(
        &sys,
        &scf,
        Opmp3Integrals::Exact,
        &config,
        Opmp3Route::ClosedShellRi,
    )
    .map(drop)
    .unwrap_err();
    assert!(err.to_string().contains("RI only"), "{err}");

    let oh = Molecule::parse_xyz(OH, 0, 2).unwrap();
    let sys = PreparedSystem::new(oh, &basis::bundled("sto-3g").unwrap()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let scf = opmp3_scf(&sys, &config).unwrap();
    let ri = Opmp3Integrals::Ri(&aux);
    assert_eq!(Opmp3Route::select(&scf, ri), Opmp3Route::SpinBlocked);
    let err = opmp3_on_route(&sys, &scf, ri, &config, Opmp3Route::ClosedShellRi)
        .map(drop)
        .unwrap_err();
    assert!(err.to_string().contains("restricted closed-shell"), "{err}");
}

/// The pre-SCF preflight takes the route the run takes: closed-shell RI for
/// a singlet with an auxiliary basis, spin-blocked otherwise.
#[test]
fn preflight_follows_the_route() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let (nbas, naux) = (24, 84);
    let shape = CsOpmp3Shape {
        no: 4,
        nv: 19,
        nbas,
        naux,
    };
    let cs = opmp3_preflight(&mol, nbas, Some(naux), 1, usize::MAX).unwrap();
    assert_eq!(cs, cs_opmp3_plan(shape, usize::MAX).1.peak_bytes());
    // Soft: a budget below the full-width peak takes narrower pp panels; only
    // the width-1 minimum is a refusal.
    let min = cs_opmp3_plan(shape, 0).1.peak_bytes();
    assert!(min < cs);
    assert_eq!(
        opmp3_preflight(&mol, nbas, Some(naux), 1, min).unwrap(),
        min
    );
    assert!(opmp3_preflight(&mol, nbas, Some(naux), 1, min - 1).is_err());
    let exact = opmp3_preflight(&mol, nbas, None, 1, usize::MAX).unwrap();
    let dims = UMp3Dims {
        no_a: 4,
        no_b: 4,
        nv_a: 19,
        nv_b: 19,
        nbas,
        naux: 0,
        frozen_core: 1,
    };
    let floor = |b| {
        let on = (StoragePolicy::Auto, None);
        let (_, plan) = u_mp3_plan(dims, UMp3EriKind::Exact, Output::W, b, on);
        plan.peak_bytes()
    };
    assert_eq!(exact, floor(usize::MAX));
    let min = floor(0);
    assert!(min <= exact);
    assert!(opmp3_preflight(&mol, nbas, None, 1, min).is_ok());
    assert!(opmp3_preflight(&mol, nbas, None, 1, min - 1).is_err());
}

/// S22 #5 (uracil dimer, aug-cc-pVDZ, frozen core 16, aug-cc-pVDZ-RIFIT):
/// no = 42 active, nv = 382, nbas = 440, naux = 1336. The in-core spin-blocked
/// peak is the 36.45 GB the CLI refused with; the closed-shell route's minimum
/// (the narrowest pp panel, every store on disk) and widest-block in-memory
/// peaks are printed; the minimum must be well below it. Computed from shapes
/// only.
#[test]
fn s22_5_preflight_peaks_old_vs_new() {
    let (no, nv, nbas, naux) = (42, 382, 440, 1336);
    let old = in_core_mp3_peaks::u_mp3_peak_bytes(
        &UMp3Dims {
            no_a: no,
            no_b: no,
            nv_a: nv,
            nv_b: nv,
            nbas,
            naux,
            frozen_core: 16,
        },
        false,
    );
    assert!(
        (old as f64 / 1e9 - 36.45).abs() < 0.005,
        "spin-blocked peak {:.2} GB",
        old as f64 / 1e9
    );
    let shape = CsOpmp3Shape { no, nv, nbas, naux };
    let (w_min, min) = cs_opmp3_plan(shape, 0);
    let (w_full, full) = cs_opmp3_plan(shape, usize::MAX);
    // Ample memory stops at 32 nv pairs per pp block, not all nv(nv+1)/2, in
    // whole blocks of pairs.
    assert_eq!(
        (w_min, w_full),
        (PAIR_BLOCK, 32 * nv - 32 * nv % PAIR_BLOCK)
    );
    let gb = |b: usize| b as f64 / 1e9;
    eprintln!(
        "S22#5 OP-MP3 peak: spin-blocked {:.2} GB; closed-shell {:.2} GB (narrowest) .. {:.2} GB \
         (everything in memory)\n{}",
        gb(old),
        gb(min.peak_bytes()),
        gb(full.peak_bytes()),
        min.report()
    );
    assert!(min.peak_bytes() * 3 < old);
}

/// Every bit of a run's output: the channel energies and the W matrices.
fn bits(a: &CsOpmp3Amplitudes) -> Vec<u64> {
    let mut v: Vec<u64> = [a.e2.aa, a.e2.bb, a.e2.ab, a.e3.aa, a.e3.bb, a.e3.ab]
        .iter()
        .map(|x| x.to_bits())
        .collect();
    for w in [&a.w.w2, &a.w.w3] {
        for m in w.ss.iter().chain(w.os.iter()) {
            v.extend(m.iter().map(|x| x.to_bits()));
        }
    }
    v
}

/// The tensor stores give the same bits on every tier (`B_vv` in memory, on
/// scratch disk, or recomputed from the AO integrals per panel; `T1`, the
/// residual and its packed pp ladder in memory or on disk), at the full widths (one panel each: the bits of the
/// budgeted run, i.e. of the historical in-memory route) and at narrow
/// panels that k-block the `P` and `(kl)` sums and form the residual a few
/// `i` at a time (a ragged last panel included). The narrow panels change only
/// rounding; the widths of the RI setup change no bit.
#[test]
fn memory_disk_and_recompute_give_identical_bits() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let auxb = aux.basis_for(&sys).unwrap();
    let scf = opmp3_scf(&sys, &Opmp3Config::new(Opmp3RefKind::Hf)).unwrap();
    let spin = UMp3SpinReference {
        mos: &scf.mos_alpha,
        eps: &scf.eps_alpha,
        nocc: 5,
    };
    let run = |w: CsOpmp3Widths, tiers: CsOpmp3Tiers| {
        cs_opmp3_w_at(sys.basis(), auxb, Operator::coulomb(), spin, 1, w, tiers).unwrap()
    };
    let (m, d, r) = (Tier::Memory, Tier::Disk, Tier::Recompute);
    // [B_vv, T1, R, Z]
    let all = [
        [m, m, m, m],
        [d, m, m, m],
        [r, m, m, m],
        [m, d, m, m],
        [m, m, d, m],
        [m, m, m, d],
        [m, d, d, d],
        [d, d, d, d],
        [r, d, d, d],
    ]
    .map(|[b_vv, t1, r, z]| CsOpmp3Tiers { b_vv, t1, r, z });

    let budgeted = cs_opmp3_w(sys.basis(), auxb, Operator::coulomb(), spin, 1, None).unwrap();
    let shape = CsOpmp3Shape {
        no: 4,
        nv: 19,
        nbas: 24,
        naux: 84,
    };
    let full = CsOpmp3Widths::full(shape);
    let reference = bits(&budgeted);
    for t in all {
        assert!(bits(&run(full, t)) == reference, "full widths, tiers {t:?}");
    }

    let narrow = CsOpmp3Widths {
        pp_rows: 50,
        vv_rows: 10,
        t1_rows: 5,
        k_batch: 3,
        k_block: full.k_block,
        r_occ: 3,
        ao_rows: 30,
        build_rows: 20,
    };
    let base = run(narrow, CsOpmp3Tiers::MEMORY);
    for t in &all[1..] {
        assert!(
            bits(&run(narrow, *t)) == bits(&base),
            "narrow widths, tiers {t:?}"
        );
    }
    let dense_setup = CsOpmp3Widths {
        ao_rows: 84,
        build_rows: 84,
        ..narrow
    };
    assert!(bits(&run(dense_setup, all[7])) == bits(&base));
    for (x, y) in [
        (base.e3.ab, budgeted.e3.ab),
        (base.e3.aa, budgeted.e3.aa),
        (base.e2.ab, budgeted.e2.ab),
    ] {
        assert!(x != 0.0 && (x - y).abs() < 1e-12, "{x} vs {y}");
    }
}

/// A budget-chosen run with every store on disk and the residual in panels
/// (water dimer, cc-pVDZ, no frozen core, at 3.4 MB: 1.8 times less than its
/// narrowest in-memory plan) against the ample one: the same energies and
/// W matrices to rounding.
#[test]
fn a_tight_budget_run_with_the_residual_in_panels_equals_the_ample_one() {
    let mol = Molecule::parse_xyz(WATER_DIMER, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let auxb = aux.basis_for(&sys).unwrap();
    let scf = opmp3_scf(&sys, &Opmp3Config::new(Opmp3RefKind::Hf)).unwrap();
    let spin = UMp3SpinReference {
        mos: &scf.mos_alpha,
        eps: &scf.eps_alpha,
        nocc: 10,
    };
    let shape = CsOpmp3Shape {
        no: 10,
        nv: 38,
        nbas: 48,
        naux: 168,
    };
    let budget = 3_400_000;
    let l = cs_opmp3_layout(shape, budget, StoragePolicy::Auto);
    let d = Tier::Disk;
    let on_disk = CsOpmp3Tiers {
        b_vv: d,
        t1: d,
        r: d,
        z: d,
    };
    assert_eq!(l.tiers, Some(on_disk), "{l:?}");
    assert!(l.widths.r_occ < shape.no, "{l:?}");
    let run = |b| cs_opmp3_w(sys.basis(), auxb, Operator::coulomb(), spin, 0, b).unwrap();
    let (tight, ample) = (run(Some(budget)), run(None));
    assert!(tight.peak_bytes <= budget && ample.peak_bytes > budget);
    // The budget decides the widths, and they decide the bits: the hook at
    // those widths, in memory, is the same run.
    let hook = cs_opmp3_w_at(
        sys.basis(),
        auxb,
        Operator::coulomb(),
        spin,
        0,
        l.widths,
        CsOpmp3Tiers::MEMORY,
    )
    .unwrap();
    assert!(bits(&tight) == bits(&hook));
    let (t, a): (Vec<f64>, Vec<f64>) = (
        bits(&tight).into_iter().map(f64::from_bits).collect(),
        bits(&ample).into_iter().map(f64::from_bits).collect(),
    );
    let worst = t
        .iter()
        .zip(&a)
        .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    eprintln!("tight against ample: max |diff| {worst:.2e}");
    assert!(ample.e3.ab.abs() > 1e-4, "vacuous");
    assert!(worst < 1e-12, "tight against ample: {worst:e}");
}

/// The motivating refusal: S22 #5 (uracil dimer, aug-cc-pVDZ, fc 16,
/// aug-cc-pVDZ-RIFIT; no = 42, nv = 382, nbas = 440, naux = 1336) at a
/// 4.29 GB budget. In memory it does not fit at any pp width; with `T1` and the
/// residual on scratch disk it does, and `B_vv`, which the pp ladder reads once
/// per block, stays in memory. Computed from shapes only.
#[test]
fn s22_5_fits_4_29_gb_with_stores_on_disk() {
    let shape = CsOpmp3Shape {
        no: 42,
        nv: 382,
        nbas: 440,
        naux: 1336,
    };
    let budget = 4_290_000_000usize;
    let mem = cs_opmp3_layout(shape, budget, StoragePolicy::Memory);
    assert!(mem.tiers.is_none() && mem.plan.check().is_err());
    let l = cs_opmp3_layout(shape, budget, StoragePolicy::Auto);
    assert!(l.plan.check().is_ok(), "{}", l.plan.report());
    assert!(l.plan.peak_bytes() <= budget);
    let tiers = l.tiers.expect("fits");
    assert_eq!(
        (tiers.b_vv, tiers.t1, tiers.r),
        (Tier::Memory, Tier::Disk, Tier::Disk),
        "B_vv moves last"
    );
    eprintln!(
        "S22#5 OP-MP3 at 4.29 GB: widths {:?}, {tiers:?}, peak {:.2} GB\n{}",
        l.widths,
        l.plan.peak_bytes() as f64 / 1e9,
        l.plan.report()
    );
}

/// Water cc-pVDZ (frozen core 1) at an ample budget and at 808,800 B, which
/// the pre-store route (lane base e6800f1d0) ran all in memory at its
/// narrowest pp width and which must still run all in memory: the energies
/// are the old route's (E3 OS `bf865f57e9325bd4`, E3 SS `3f5f202df13ab085`)
/// to roundoff (the in-block GEMM jobs and the k-batched `J` group the BLAS
/// calls differently, which moves the last bits; they never follow the thread
/// count or the tier). Measured: E3 OS `bf865f57e9325c06`, 8.7e-17 (8e-15
/// relative) from the old value.
#[test]
fn water_stays_in_memory_at_808800_bytes_with_the_old_energies_to_roundoff() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = sys
        .prepare_aux(&basis::bundled("cc-pvdz-ri").unwrap())
        .unwrap();
    let auxb = aux.basis_for(&sys).unwrap();
    let scf = opmp3_scf(&sys, &Opmp3Config::new(Opmp3RefKind::Hf)).unwrap();
    let spin = UMp3SpinReference {
        mos: &scf.mos_alpha,
        eps: &scf.eps_alpha,
        nocc: 5,
    };
    let shape = CsOpmp3Shape {
        no: 4,
        nv: 19,
        nbas: 24,
        naux: 84,
    };
    let l = cs_opmp3_layout(shape, 808_800, StoragePolicy::Auto);
    assert_eq!(l.tiers, Some(CsOpmp3Tiers::MEMORY), "{l:?}");
    assert_eq!(l.widths.k_block, RING_BLOCK_MAX, "whole ring blocks: {l:?}");
    for budget in [None, Some(808_800)] {
        let a = cs_opmp3_w(sys.basis(), auxb, Operator::coulomb(), spin, 1, budget).unwrap();
        for (got, old) in [
            (a.e3.ab, f64::from_bits(0xbf86_5f57_e932_5bd4)),
            (a.e3.aa, f64::from_bits(0x3f5f_202d_f13a_b085)),
        ] {
            eprintln!(
                "budget {budget:?}: E3 {got:e} ({:#018x}), old {old:e}",
                got.to_bits()
            );
            // Both are the same contraction at roundoff: within twice the
            // nested-sum bound (P, then (c,d)) scaled by |E3|.
            let tol = 2.0 * contraction_tolerance(84 + 19 * 19 + 2, 4, old.abs());
            assert!((got - old).abs() <= tol, "{got} vs {old} (bound {tol:e})");
        }
    }
}
