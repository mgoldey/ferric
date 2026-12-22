//! Closed-shell spin-adapted RI LinLCCD (`ferric_cc::linlccd::linlccd`,
//! `ferric_cc::linlccd_closed_shell`) against its oracles:
//!
//! * the spin-orbital solver on the SAME RI integrals
//!   (`linlccd_spin_orbital`): an exact reformulation, so agreement is at
//!   the solver tolerance, not the RI floor;
//! * RI-MP2 for `drivers-only` (the MP2 amplitude equation);
//! * the exact-integral spin-orbital route (`linlccd_exact`): the RI error,
//!   compared with the RI error of MP2 on the same system;
//!
//! plus the pp-ladder routes, the soft DIIS depth, the refusals, the
//! recorded anchors and the memory plan at the S22 #3 (formic acid dimer,
//! aug-cc-pVDZ) shape.

use ferric_cc::ccsd_closed_shell::LadderRoute;
use ferric_cc::linlccd::{
    linlccd, linlccd_spin_orbital, so_linlccd_memory_plan, LadderVariant, LinLccdIntegrals,
    LinLccdShape,
};
use ferric_cc::linlccd_closed_shell::{cs_linlccd_memory_plan, cs_linlccd_plan};
use ferric_cc::linlccd_exact::linlccd_exact;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::rimp2::{ri_mp2_spin_components, RiMp2Config};
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const VARIANTS: [LadderVariant; 3] = [
    LadderVariant::DriversOnly,
    LadderVariant::Hh,
    LadderVariant::Full,
];

fn mol_path(name: &str) -> String {
    format!(
        "{}/../../testdata/molecules/{}",
        env!("CARGO_MANIFEST_DIR"),
        name
    )
}

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ScfResult,
}

fn setup(xyz: &str, obs: &str, aux: &str) -> Sys {
    let mol = Molecule::load_xyz(&mol_path(xyz)).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled(aux).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        op,
        &bounds,
        &RhfConfig::default()
            .with_energy_conv(1e-11)
            .with_density_conv(1e-10)
            .with_max_iter(200),
    )
    .unwrap();
    assert!(rhf.converged, "reference SCF must converge");
    Sys {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

fn tight(frozen_core: usize) -> CcConfig {
    CcConfig {
        frozen_core,
        energy_conv: 1e-12,
        max_iter: 200,
        ..Default::default()
    }
}

fn e_cs(s: &Sys, cfg: &CcConfig, v: LadderVariant) -> f64 {
    linlccd(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), &s.rhf, cfg, v)
        .unwrap()
        .correlation_energy
}

/// The closed-shell route IS the spin-orbital equations on the same RI
/// integrals: energies to 1e-10 Eh and amplitudes to the αβ block, for every
/// variant (water/cc-pVDZ, cc-pvdz-ri, all electrons).
#[test]
fn closed_shell_matches_spin_orbital_every_variant() {
    let s = setup("water.xyz", "cc-pvdz", "cc-pvdz-ri");
    let cfg = tight(0);
    for v in VARIANTS {
        let cs = linlccd(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &s.rhf,
            &cfg,
            v,
        )
        .unwrap();
        let so = linlccd_spin_orbital(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &s.rhf,
            &cfg,
            v,
        )
        .unwrap();
        let de = cs.correlation_energy - so.correlation_energy;
        // T_ij^ab = t[i alpha, j beta, a alpha, b beta] (even = alpha, odd = beta).
        let (no, nv) = (cs.t2.shape()[0], cs.t2.shape()[2]);
        let mut dt = 0.0f64;
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    for b in 0..nv {
                        let x = cs.t2[[i, j, a, b]] - so.t2[[2 * i, 2 * j + 1, 2 * a, 2 * b + 1]];
                        dt = dt.max(x.abs());
                    }
                }
            }
        }
        eprintln!(
            "{v:12?} closed-shell {:.12}  spin-orbital {:.12}  dE {de:+.2e}  max dT {dt:.2e}",
            cs.correlation_energy, so.correlation_energy
        );
        assert!(de.abs() <= 1e-10, "{v:?}: dE = {de:+.3e}");
        assert!(dt <= 1e-8, "{v:?}: max |dT| = {dt:.3e}");
    }
}

/// `drivers-only` is the MP2 amplitude equation: RI-MP2 to 1e-10 Eh
/// (water/aug-cc-pVDZ, aug-cc-pvdz-ri, frozen core 1).
#[test]
fn drivers_only_equals_rimp2() {
    let s = setup("water.xyz", "aug-cc-pvdz", "aug-cc-pvdz-ri");
    let mp2 = ri_mp2_spin_components(
        &s.mol,
        &s.obs,
        &s.dfbs,
        Operator::coulomb(),
        &s.rhf,
        &RiMp2Config::default().with_frozen_core(1),
    )
    .unwrap()
    .0
    .e_total;
    let lin = e_cs(&s, &tight(1), LadderVariant::DriversOnly);
    eprintln!(
        "RI-MP2 {mp2:.12}  LinLCCD drivers-only {lin:.12}  diff {:+.2e}",
        lin - mp2
    );
    assert!((lin - mp2).abs() <= 1e-10, "diff {:+.3e}", lin - mp2);
}

/// RI against exact four-centre integrals (water/cc-pVDZ, cc-pvdz-ri, all
/// electrons): every variant's RI error is the size of the RI error of MP2
/// itself (`drivers-only`). Measured 2026-12-17: drivers-only +1.495e-5,
/// hh +8.80e-6 (0.59x), full -3.78e-5 (2.53x; the fitted virtual-virtual
/// densities of (ac|bd) carry the larger error, and the spin-orbital RI
/// route gives the same number to 1e-12, so it is the fit, not the solver).
/// Bounds: hh within 1x, full within 3x the RI-MP2 error.
#[test]
fn ri_error_is_the_size_of_the_rimp2_error() {
    let s = setup("water.xyz", "cc-pvdz", "cc-pvdz-ri");
    let cfg = tight(0);
    let err = |v| {
        let ri = e_cs(&s, &cfg, v);
        let ex = linlccd_exact(&s.mol, &s.obs, Operator::coulomb(), &s.rhf, &cfg, v)
            .unwrap()
            .correlation_energy;
        eprintln!(
            "{v:12?} RI {ri:.12}  exact {ex:.12}  RI error {:+.3e}",
            ri - ex
        );
        ri - ex
    };
    let mp2 = err(LadderVariant::DriversOnly);
    assert!(
        mp2.abs() > 1e-8 && mp2.abs() < 1e-4,
        "RI-MP2 error {mp2:+.3e}"
    );
    for (v, factor) in [(LadderVariant::Hh, 1.0), (LadderVariant::Full, 3.0)] {
        let e = err(v);
        assert!(
            e.abs() <= factor * mp2.abs(),
            "{v:?}: RI error {e:+.3e} vs the RI-MP2 error {mp2:+.3e}"
        );
    }
}

/// The RI pp route (pinned, ragged block 5 of nv = 19) reproduces the dense
/// packed route to 1e-12 Eh: same integrals, an algebraic refactor.
#[test]
fn full_ri_and_dense_pp_routes_agree() {
    let s = setup("water.xyz", "cc-pvdz", "cc-pvdz-ri");
    let run = |ladder, ri_ladder_block| {
        let cfg = CcConfig {
            ladder,
            ri_ladder_block,
            ..tight(0)
        };
        let r = linlccd(
            &s.mol,
            &s.obs,
            &s.dfbs,
            Operator::coulomb(),
            &s.rhf,
            &cfg,
            LadderVariant::Full,
        )
        .unwrap();
        (r.correlation_energy, r.ladder_route)
    };
    let (dense, rd) = run(CcsdLadder::Dense, None);
    let (ri, rr) = run(CcsdLadder::Ri, Some(5));
    assert_eq!(rd, Some(LadderRoute::Dense));
    assert_eq!(rr, Some(LadderRoute::Ri { block: 5 }));
    eprintln!(
        "Full dense {dense:.14}  RI(5) {ri:.14}  diff {:+.2e}",
        ri - dense
    );
    assert!((ri - dense).abs() <= 1e-12, "diff {:+.3e}", ri - dense);
}

/// A budget with room for only two in-memory DIIS vectors keeps the full
/// depth with the history on scratch disk (bit-identical energy) under the
/// default policy, and runs with two (same energy to 1e-10) when storage is
/// pinned to memory; one below the no-history floor is refused, naming the
/// plan. `Full` only: the other variants have no history (they are solved
/// directly).
#[test]
fn diis_depth_shrinks_under_a_tight_budget_and_the_floor_refuses() {
    use ferric_tensors::store::{set_storage_policy, StoragePolicy};
    let s = setup("water.xyz", "cc-pvdz", "cc-pvdz-ri");
    let (nocc, nbas) = (5, s.obs.nbasis());
    let shape = LinLccdShape {
        no: nocc,
        nv: nbas - nocc,
        nbas,
        naux: s.dfbs.nbasis(),
        diis_subspace: 6,
    };
    // The RI pp route at one block, so the route and its bits do not depend on
    // the budget. The history is what is left to give.
    let route = Some(LadderRoute::Ri { block: 1 });
    let peak =
        |n| cs_linlccd_memory_plan(shape, LadderVariant::Full, route, n, usize::MAX).peak_bytes();
    let budget = peak(2);
    let cfg = |b| CcConfig {
        memory_budget_bytes: b,
        ladder: CcsdLadder::Ri,
        ri_ladder_block: Some(1),
        ..tight(0)
    };
    let full = e_cs(&s, &cfg(None), LadderVariant::Full);

    // Default policy: the history moves to disk instead of shrinking (the
    // process-wide policy is only ever Memory or Auto here, which leaves the
    // other tests' ample-budget runs in memory either way).
    set_storage_policy(Some(StoragePolicy::Auto));
    let plan = cs_linlccd_plan(shape, LadderVariant::Full, &cfg(Some(budget)), budget).unwrap();
    assert_eq!(plan.diis_subspace, 6);
    let on_disk = e_cs(&s, &cfg(Some(budget)), LadderVariant::Full);
    assert_eq!(
        on_disk.to_bits(),
        full.to_bits(),
        "disk DIIS {on_disk:.14} vs {full:.14}"
    );

    set_storage_policy(Some(StoragePolicy::Memory));
    let plan = cs_linlccd_plan(shape, LadderVariant::Full, &cfg(Some(budget)), budget).unwrap();
    assert_eq!(plan.diis_subspace, 2);
    let shrunk = e_cs(&s, &cfg(Some(budget)), LadderVariant::Full);
    eprintln!("Full DIIS 6 {full:.12}  DIIS 2 {shrunk:.12}");
    assert!((full - shrunk).abs() <= 1e-10);

    let floor = peak(0);
    let err = linlccd(
        &s.mol,
        &s.obs,
        &s.dfbs,
        Operator::coulomb(),
        &s.rhf,
        &cfg(Some(floor - 1)),
        LadderVariant::Full,
    )
    .unwrap_err()
    .to_string();
    set_storage_policy(None);
    assert!(
        err.contains("closed-shell RI LinLCCD") && err.contains("budget is"),
        "{err}"
    );
}

/// An unrestricted reference is refused with a pointer to the open-shell
/// solver, and the integrals key parses strictly.
#[test]
fn open_shell_and_unknown_spellings_are_refused() {
    let mol = Molecule::parse_xyz("1\nH\nH 0 0 0\n", 0, 2).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
    let uhf = ferric_scf::uhf::solve_uhf(
        &ParallelContext::default(),
        &mol,
        &obs,
        &bounds,
        &RhfConfig::default(),
    )
    .unwrap();
    let err = linlccd(
        &mol,
        &obs,
        &dfbs,
        Operator::coulomb(),
        &uhf,
        &tight(0),
        LadderVariant::Hh,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("open-shell") && err.contains("u_linlccd"),
        "{err}"
    );

    assert_eq!(
        LinLccdIntegrals::parse_config_str("ri").unwrap(),
        LinLccdIntegrals::Ri
    );
    assert_eq!(
        LinLccdIntegrals::parse_config_str("exact").unwrap(),
        LinLccdIntegrals::Exact
    );
    for bad in ["RI", "df", ""] {
        let e = LinLccdIntegrals::parse_config_str(bad)
            .unwrap_err()
            .to_string();
        assert!(e.contains("'ri', 'exact'"), "{e}");
    }
}

/// Recorded anchors, closed-shell RI LinLCCD, Coulomb, energy_conv 1e-12.
/// Monomer: water/aug-cc-pVDZ, aug-cc-pvdz-ri, frozen core 1. Dimer: the
/// S22 water dimer/aug-cc-pVDZ, aug-cc-pvdz-ri, frozen core 2, the
/// correlation energy of the dimer (no counterpoise; not an interaction
/// energy). Regression pins recorded 2026-12-17 from this solver; their
/// independent check is `closed_shell_matches_spin_orbital_every_variant`
/// (the spin-orbital RI route, ≤1e-10) and, for drivers-only, RI-MP2.
#[test]
fn anchors_water_and_water_dimer_aug_cc_pvdz() {
    let anchors: [(&str, usize, LadderVariant, f64); 4] = [
        ("water.xyz", 1, LadderVariant::Hh, -0.185422138132),
        ("water.xyz", 1, LadderVariant::Full, -0.159910240191),
        ("s22/water_dimer.xyz", 2, LadderVariant::Hh, -0.373523392127),
        (
            "s22/water_dimer.xyz",
            2,
            LadderVariant::Full,
            -0.322374699957,
        ),
    ];
    let got: Vec<_> = anchors
        .iter()
        .map(|&(xyz, fc, v, want)| {
            let s = setup(xyz, "aug-cc-pvdz", "aug-cc-pvdz-ri");
            let e = e_cs(&s, &tight(fc), v);
            eprintln!("ANCHOR {xyz} fc={fc} {v:?}: {e:.12}");
            (xyz, v, e, want)
        })
        .collect();
    for (xyz, v, e, want) in got {
        assert!(
            (e - want).abs() <= 1e-9,
            "{xyz} {v:?}: {e:.12} vs anchor {want:.12}"
        );
    }
}

/// The memory plans at the S22 #3 shape (formic acid dimer, aug-cc-pVDZ,
/// aug-cc-pvdz-ri, frozen core 6: no = 18, nv = 150, nbas = 174), DIIS 6,
/// no budget limit: the spin-orbital route against the closed-shell one.
#[test]
fn s22_formic_acid_dimer_plan_peaks() {
    let xyz = "10\nformic acid dimer (S22 #3)\n\
        C -1.888896 -0.179692 0.000000\nO -1.493280 1.073689 0.000000\n\
        O -1.170435 -1.166590 0.000000\nH -2.979488 -0.258829 0.000000\n\
        H -0.498833 1.107479 0.000000\nC 1.888896 0.179692 0.000000\n\
        O 1.493280 -1.073689 0.000000\nO 1.170435 1.166590 0.000000\n\
        H 2.979488 0.258829 0.000000\nH 0.498833 -1.107479 0.000000\n";
    let mol = Molecule::parse_xyz(xyz, 0, 1).unwrap();
    let nbas = PreparedBasis::new(&mol, &basis::bundled("aug-cc-pvdz").unwrap())
        .unwrap()
        .nbasis();
    let naux = PreparedBasis::new(&mol, &basis::bundled("aug-cc-pvdz-ri").unwrap())
        .unwrap()
        .nbasis();
    let nocc = mol.nelec() as usize / 2;
    let shape = LinLccdShape {
        no: nocc - 6,
        nv: nbas - nocc,
        nbas,
        naux,
        diis_subspace: 6,
    };
    assert_eq!((shape.no, shape.nv, nbas), (18, 150, 174));
    let gb = |b: usize| b as f64 / 1e9;
    let cfg = CcConfig::default();
    for v in [LadderVariant::Hh, LadderVariant::Full] {
        let so = so_linlccd_memory_plan(shape, v, usize::MAX).peak_bytes();
        let cs = cs_linlccd_plan(shape, v, &cfg, usize::MAX).unwrap();
        eprintln!(
            "naux {naux} {v:?}: spin-orbital {:.2} GB, closed-shell {:.2} GB ({:?}, DIIS {})",
            gb(so),
            gb(cs.plan.peak_bytes()),
            cs.pp_route,
            cs.diis_subspace
        );
        eprintln!("{}", cs.plan.report());
        assert!(cs.plan.peak_bytes() * 8 < so, "{v:?}: not 8x smaller");
    }
    let ri_full = cs_linlccd_memory_plan(
        shape,
        LadderVariant::Full,
        Some(LadderRoute::Ri { block: 1 }),
        6,
        usize::MAX,
    );
    eprintln!(
        "Full, RI pp route at block 1: {:.2} GB",
        gb(ri_full.peak_bytes())
    );
    eprintln!("{}", ri_full.report());
}
