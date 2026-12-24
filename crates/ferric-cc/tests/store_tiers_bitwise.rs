//! Memory, disk and recompute tiers of the tensor store give the SAME BITS
//! for the CC/LCCD families (BITS RULE of the tensor-store design).
//!
//! Each solve runs once under every storage policy (`Memory`, `Disk`,
//! `Recompute`) through `ferric_testkit::tiers`, which compares the energies
//! bit for bit and checks that the named tensors really left memory:
//!
//! * the AO 3-index tensor behind [`DressedRi`] (stored panels on disk, or
//!   regenerated per pass from the integrals),
//! * the `ovvv` integrals of closed-shell CCSD, on both ladder routes, and of
//!   closed-shell (T), at budgets that read them in several panels,
//! * the DIIS histories (closed-shell CCSD, LinLCCD; `VecHistory` on disk),
//! * the drivers `(ia|jb)` of closed-shell LinLCCD (full), and `B_vv` of its
//!   RI ladder,
//! * the LCCD GMRES Krylov basis,
//! * the EOM-CCSD Davidson subspace and its products.
//!
//! * the RI strips of the integral-direct local LinLCCD.
//!
//! `DressedRi` is also checked directly with an odd panel width
//! that cuts across the dressing chunks.
use ferric_cc::ccsd_closed_shell::{ccsd_closed_shell, cs_ccsd_plan, CsCcsdShape, LadderRoute};
use ferric_cc::ccsd_t_closed_shell::{ccsd_t_closed_shell, cs_t_plan, CsTShape};
use ferric_cc::dlpno_linlccd::dlpno_linlccd_hh;
use ferric_cc::eom_ccsd::{eom_ccsd_singlets, EomCcsdConfig};
use ferric_cc::fno::{fno_reference_raw, FnoConfig, FnoCriterion};
use ferric_cc::linlccd::{linlccd, linlccd_spin_orbital, LadderVariant, LinLccdShape};
use ferric_cc::linlccd_amplitude::{
    amplitude_linlccd, amplitude_linlccd_direct, AmplitudeLinLccdConfig,
};
use ferric_cc::linlccd_closed_shell::cs_linlccd_plan;
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lccd_cepa0::{lccd, LccdConfig};
use ferric_mp2::lmp2_direct::DirectConfig;
use ferric_mp2::mo_factors::MoPair;
use ferric_mp2::mo_transform::{AoTier, DressedRi, AO_TENSOR_LABEL};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{Residency, StoragePolicy, Tier};
use ferric_testkit::tiers::{
    assert_off_memory_tiers_agree, assert_tiers_agree, placed_under, policy_lock, Moves,
};

/// The AO 3-index tensor every dressed block streams from.
const AO: Moves<'static> = (AO_TENSOR_LABEL, Tier::Recompute);
/// `ovvv` of closed-shell CCSD and (T).
const OVVV: Moves<'static> = ("ovvv (kd|ac)", Tier::Recompute);
/// Amplitude and error histories cannot be recomputed: they go to disk.
const DIIS: Moves<'static> = ("DIIS error history", Tier::Disk);
/// The drivers of closed-shell LinLCCD (full), read once per iteration.
const OVOV: Moves<'static> = ("(ia|jb) at [(i,j)]", Tier::Disk);

fn bits(xs: &[f64]) -> Vec<u64> {
    xs.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn cc_and_lccd_energies_are_bit_identical_in_memory_on_disk_and_recomputed() {
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();

    // DressedRi directly: an odd panel width (7 rows) that cuts across the
    // dressing chunks, on every tier.
    let c = rhf.mos_r();
    let no = (mol.nelec() as usize) / 2;
    let c_occ = c.slice(ndarray::s![.., ..no]).to_owned();
    let c_vir = c.slice(ndarray::s![.., no..]).to_owned();
    let pairs = [MoPair::new(&c_occ, &c_vir), MoPair::new(&c_vir, &c_vir)];
    let dense = DressedRi::new(op, &obs, &dfbs)
        .unwrap()
        .flats(&pairs)
        .unwrap();
    for tier in [Tier::Disk, Tier::Recompute] {
        let r = Residency {
            tier,
            panel_rows: 7,
        };
        let ri = DressedRi::with_tier(op, &obs, &dfbs, AoTier::Panels(r)).unwrap();
        assert_eq!(ri.tier(), tier);
        // Twice: a recomputed (or re-read) tensor gives the same blocks again.
        for _ in 0..2 {
            let got = ri.flats(&pairs).unwrap();
            for (g, d) in got.iter().zip(&dense) {
                assert_eq!(
                    bits(g.as_slice().unwrap()),
                    bits(d.as_slice().unwrap()),
                    "DressedRi at {tier:?}"
                );
            }
        }
    }

    let cfg = CcConfig {
        frozen_core: 1,
        ..Default::default()
    };

    let mut cs_ccsd = None;
    assert_tiers_agree("closed-shell CCSD", &[AO, OVVV, DIIS], || {
        let r = ferric_cc::ccsd_closed_shell::ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg)
            .unwrap();
        let e = r.correlation_energy;
        cs_ccsd = Some(r);
        vec![e]
    });

    let variants: [(LadderVariant, &[Moves]); 3] = [
        (LadderVariant::Full, &[AO, OVOV, DIIS]),
        (LadderVariant::Hh, &[AO]),
        (LadderVariant::DriversOnly, &[AO]),
    ];
    for (variant, moves) in variants {
        let what = format!("closed-shell LinLCCD {variant:?}");
        assert_tiers_agree(&what, moves, || {
            let r = linlccd(&mol, &obs, &dfbs, op, &rhf, &cfg, variant).unwrap();
            let mut out = vec![r.correlation_energy];
            out.extend(r.t2.iter());
            out
        });
    }

    let moves = [
        ("DLPNO-LinLCCD(hh) setup", Tier::Recompute),
        ("PairOverlaps", Tier::Recompute),
        DIIS,
    ];
    assert_tiers_agree("DLPNO-LinLCCD", &moves, || {
        let r = dlpno_linlccd_hh(&mol, &obs, &dfbs, op, &rhf, &cfg, 1e-6, None).unwrap();
        vec![r.correlation_energy]
    });

    assert_tiers_agree("FNO truncation", &[AO], || {
        let fno = FnoConfig {
            criterion: FnoCriterion::Retained(0.99),
        };
        let r = fno_reference_raw(&mol, &obs, &dfbs, op, &rhf, &cfg, &fno).unwrap();
        vec![r.e_mp2_full, r.e_mp2_kept]
    });

    assert_tiers_agree("spin-orbital LinLCCD", &[AO, DIIS], || {
        let r =
            linlccd_spin_orbital(&mol, &obs, &dfbs, op, &rhf, &cfg, LadderVariant::Full).unwrap();
        vec![r.correlation_energy]
    });

    assert_tiers_agree(
        "LCCD (GMRES)",
        &[
            AO,
            ("GMRES Krylov basis", Tier::Disk),
            ("LCCD (ac|bd) packed rows", Tier::Recompute),
        ],
        || {
            let lcfg = LccdConfig {
                frozen_core: 1,
                restart: 4,
                ..Default::default()
            };
            let r = lccd(&mol, &obs, &dfbs, op, &rhf, &lcfg).unwrap();
            vec![r.e_corr, r.relres, r.iterations as f64]
        },
    );

    let cc = cs_ccsd.expect("closed-shell CCSD ran");
    assert_tiers_agree("closed-shell (T)", &[AO, OVVV], || {
        vec![ccsd_t_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cc, &cfg).unwrap()]
    });

    let subspace = [
        AO,
        ("nonsymmetric Davidson subspace", Tier::Disk),
        ("nonsymmetric Davidson products", Tier::Disk),
    ];
    assert_tiers_agree("EOM-CCSD", &subspace, || {
        let ecfg = EomCcsdConfig {
            n_roots: 2,
            max_space: Some(12),
            ..Default::default()
        };
        let r = eom_ccsd_singlets(&mol, &obs, &dfbs, op, &rhf, &cc, 1, &ecfg).unwrap();
        r.excitation_energies
    });
}

/// Closed-shell CCSD on water/cc-pVTZ at one budget that fits in memory but
/// reads `ovvv` in several panels, under each policy: energy, both amplitudes.
/// A panel is whole blocks of 32 virtuals at four occupied orbitals, so the
/// basis must have more virtuals than that.
#[test]
fn cs_ccsd_reads_ovvv_in_panels_with_the_same_bits() {
    const BUDGET: usize = 100_000_000;
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvtz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvtz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let ctx = ParallelContext::default();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    // The RI block is pinned: its own width moves bits, and is not under test.
    for (ladder, block) in [(CcsdLadder::Dense, None), (CcsdLadder::Ri, Some(3))] {
        let cfg = CcConfig {
            frozen_core: 1,
            memory_budget_bytes: Some(BUDGET),
            ladder,
            ri_ladder_block: block,
            ..Default::default()
        };
        let shape = CsCcsdShape {
            no: 4,
            nv: obs.nbasis() - 5,
            nbas: obs.nbasis(),
            naux: dfbs.nbasis(),
            diis_subspace: cfg.diis_subspace,
        };
        // `ovvv` is read in several panels, at the same height on every tier.
        {
            let _g = policy_lock();
            for (p, tier) in [
                (StoragePolicy::Memory, Tier::Memory),
                (StoragePolicy::Disk, Tier::Disk),
                (StoragePolicy::Recompute, Tier::Recompute),
            ] {
                let at = placed_under(p, || cs_ccsd_plan(shape, &cfg, BUDGET).unwrap().ovvv).0;
                assert_eq!(at.tier, tier, "{ladder:?} {p:?}");
                assert!(at.panel_rows < shape.nv, "one panel only: {at:?}");
            }
        }
        let what = format!("closed-shell CCSD, {ladder:?} ladder");
        assert_tiers_agree(&what, &[AO, OVVV, DIIS], || {
            let r = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
            let mut out = vec![r.correlation_energy];
            out.extend(r.t1.iter().flatten().chain(r.t2.iter()));
            out
        });
    }
}

struct Water {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ferric_scf::result::ScfResult,
}

fn water(obs: &str) -> Water {
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    Water {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

/// The least budget, in steps of 5 kB, at which `fits` holds with every store
/// on disk and with every store recomputed.
fn least_off_memory_budget(fits: impl Fn(usize) -> bool) -> usize {
    let _g = policy_lock();
    (1..2000)
        .map(|k| 5000 * k)
        .find(|&b| {
            [StoragePolicy::Disk, StoragePolicy::Recompute]
                .into_iter()
                .all(|p| placed_under(p, || fits(b)).0)
        })
        .expect("fits in 10 MB")
}

/// LinLCCD(hh) and drivers-only on water/cc-pVDZ at the least budget they run
/// in: the AO tensor in panels off memory, and the amplitudes solved in
/// several panels of virtuals. Disk and recompute give the same bits, and the
/// one-panel answer of an ample budget, itself the same on all three tiers, to
/// rounding.
#[test]
fn linlccd_hh_in_virtual_panels_is_the_one_panel_answer() {
    let w = water("cc-pvdz");
    let op = Operator::coulomb();
    let shape = LinLccdShape {
        no: 5,
        nv: w.obs.nbasis() - 5,
        nbas: w.obs.nbasis(),
        naux: w.dfbs.nbasis(),
        diis_subspace: 6,
    };
    let cfg = |b| CcConfig {
        frozen_core: 0,
        memory_budget_bytes: b,
        ..Default::default()
    };
    for variant in [LadderVariant::Hh, LadderVariant::DriversOnly] {
        let run = |b| {
            let r = linlccd(&w.mol, &w.obs, &w.dfbs, op, &w.rhf, &cfg(b), variant).unwrap();
            let mut out = vec![r.correlation_energy];
            out.extend(r.t2.iter());
            out
        };
        let plan = |b| cs_linlccd_plan(shape, variant, &cfg(Some(b)), b).unwrap();
        let budget = least_off_memory_budget(|b| plan(b).plan.check().is_ok());
        {
            let _g = policy_lock();
            let rows = placed_under(StoragePolicy::Disk, || plan(budget).panel_virtuals).0;
            assert!(rows < shape.nv, "one panel at {budget} B");
        }
        let what = format!("LinLCCD {variant:?} at {budget} B");
        let tight = assert_off_memory_tiers_agree(&what, &[AO], || run(Some(budget)));
        const AMPLE: usize = 60_000_000;
        assert_eq!(plan(AMPLE).panel_virtuals, shape.nv);
        let one = format!("LinLCCD {variant:?} in one panel");
        let ample = assert_tiers_agree(&one, &[AO], || run(Some(AMPLE)));
        for (t, a) in tight.iter().zip(&ample) {
            assert!((t - a).abs() < 1e-12, "{what}: {t} vs {a}");
        }
    }
}

/// LinLCCD (full) on water/cc-pVDZ at the least budget it runs in at full DIIS
/// depth: the RI ladder in place of the packed rows, every store off memory.
/// The same bits from disk and with the AO tensor recomputed, and the ample
/// dense-ladder answer to the convergence threshold.
#[test]
fn full_linlccd_off_memory_is_the_in_memory_answer() {
    let w = water("cc-pvdz");
    let op = Operator::coulomb();
    let cfg = |b| CcConfig {
        memory_budget_bytes: b,
        energy_conv: 1e-12,
        ..Default::default()
    };
    let shape = LinLccdShape {
        no: 5,
        nv: w.obs.nbasis() - 5,
        nbas: w.obs.nbasis(),
        naux: w.dfbs.nbasis(),
        diis_subspace: cfg(None).diis_subspace,
    };
    let run = |b| {
        let c = cfg(b);
        let r = linlccd(&w.mol, &w.obs, &w.dfbs, op, &w.rhf, &c, LadderVariant::Full).unwrap();
        (r.correlation_energy, r.ladder_route)
    };
    let plan = |b| cs_linlccd_plan(shape, LadderVariant::Full, &cfg(Some(b)), b).unwrap();
    let budget = least_off_memory_budget(|b| {
        let p = plan(b);
        p.plan.check().is_ok() && p.diis_subspace == shape.diis_subspace
    });
    let tight = assert_off_memory_tiers_agree("LinLCCD full, tight", &[AO, OVOV], || {
        let (e, route) = run(Some(budget));
        assert!(matches!(route, Some(LadderRoute::Ri { .. })), "{route:?}");
        vec![e]
    });
    let _g = policy_lock();
    let (ample, route) = placed_under(StoragePolicy::Memory, || run(None)).0;
    assert_eq!(route, Some(LadderRoute::Dense));
    assert!((tight[0] - ample).abs() < 1e-11, "{} vs {ample}", tight[0]);
    // Under `auto` the depth never shrinks while the history can leave.
    let auto = placed_under(StoragePolicy::Auto, || plan(budget)).0;
    assert_eq!(auto.diis_subspace, shape.diis_subspace);
    assert_eq!(auto.diis, Tier::Disk);
}

/// Closed-shell (T) on water/cc-pVDZ at the least budget it runs in, `ovvv` in
/// several panels: the same bits from disk and recomputed, and the in-memory
/// answer to rounding.
#[test]
fn cs_t_in_ovvv_panels_is_the_in_memory_answer() {
    let w = water("cc-pvdz");
    let op = Operator::coulomb();
    let shape = CsTShape {
        no: 4,
        nv: w.obs.nbasis() - 5,
        nbas: w.obs.nbasis(),
        naux: w.dfbs.nbasis(),
    };
    let cfg = |b| CcConfig {
        frozen_core: 1,
        memory_budget_bytes: b,
        ..Default::default()
    };
    let (cc, ample) = {
        let _g = policy_lock();
        placed_under(StoragePolicy::Memory, || {
            let cc = ccsd_closed_shell(&w.mol, &w.obs, &w.dfbs, op, &w.rhf, &cfg(None)).unwrap();
            let e = ccsd_t_closed_shell(&w.mol, &w.obs, &w.dfbs, op, &w.rhf, &cc, &cfg(None));
            (cc, e.unwrap())
        })
        .0
    };
    let budget = least_off_memory_budget(|b| cs_t_plan(shape, b).is_ok());
    let tight = assert_off_memory_tiers_agree("closed-shell (T), tight", &[OVVV], || {
        let c = cfg(Some(budget));
        vec![ccsd_t_closed_shell(&w.mol, &w.obs, &w.dfbs, op, &w.rhf, &cc, &c).unwrap()]
    });
    assert!(ample < -1e-4, "(T) = {ample}");
    assert!((tight[0] - ample).abs() < 1e-12, "{} vs {ample}", tight[0]);
}

/// Local LinLCCD: the AO tensor behind the global route's whitened ladder
/// blocks, the RI strips of the integral-direct route, and on both the vectors
/// of the amplitude solve.
#[test]
fn local_linlccd_energies_are_the_same_bits_on_every_tier() {
    let w = water("6-31g");
    let obs_bs = basis::bundled("6-31g").unwrap();
    let op = Operator::coulomb();
    let cfg = AmplitudeLinLccdConfig {
        frozen_core: 1,
        ..Default::default()
    };
    let solve = [
        ("ragged PCG residual", Tier::Disk),
        ("ragged PCG amplitudes", Tier::Disk),
        ("ragged PCG A p", Tier::Disk),
    ];
    let global = [&[AO][..], &solve].concat();
    let direct = [
        &[("lmp2_direct per-occupied RI strips", Tier::Disk)][..],
        &solve,
    ]
    .concat();
    for variant in [LadderVariant::Hh, LadderVariant::Full] {
        assert_tiers_agree(&format!("local LinLCCD {variant:?}"), &global, || {
            let r = amplitude_linlccd(&w.mol, &w.obs, &obs_bs, &w.dfbs, op, &w.rhf, &cfg, variant);
            vec![r.unwrap().e_corr]
        });
        assert_tiers_agree(
            &format!("direct local LinLCCD {variant:?}"),
            &direct,
            || {
                let dcfg = DirectConfig::default();
                let r = amplitude_linlccd_direct(
                    &w.mol, &w.obs, &obs_bs, &w.dfbs, op, &w.rhf, &cfg, &dcfg, variant,
                );
                vec![r.unwrap().0.e_corr]
            },
        );
    }
}
