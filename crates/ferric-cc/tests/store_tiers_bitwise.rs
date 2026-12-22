//! Memory, disk and recompute tiers of the tensor store give the SAME BITS
//! for the CC/LCCD families (BITS RULE of the tensor-store design).
//!
//! Each solve runs once under every storage policy (`Memory`, `Disk`,
//! `Recompute`) through `ferric_testkit::tiers`, which compares the energies
//! bit for bit and checks that the named tensors really left memory:
//!
//! * the AO 3-index tensor behind [`DressedRi`] (stored panels on disk, or
//!   regenerated per pass from the integrals),
//! * the `ovvv` integrals of closed-shell CCSD, on both ladder routes, at a
//!   budget that reads them in several panels,
//! * the DIIS histories (closed-shell CCSD, LinLCCD; `VecHistory` on disk),
//! * the LCCD GMRES Krylov basis,
//! * the EOM-CCSD Davidson subspace and its products.
//!
//! `DressedRi` is also checked directly with an odd panel width
//! that cuts across the dressing chunks.
use ferric_cc::ccsd_closed_shell::{ccsd_closed_shell, cs_ccsd_plan, CsCcsdShape};
use ferric_cc::eom_ccsd::{eom_ccsd_singlets, EomCcsdConfig};
use ferric_cc::linlccd::{linlccd, linlccd_spin_orbital, LadderVariant};
use ferric_cc::{CcConfig, CcsdLadder};
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lccd_cepa0::{lccd, LccdConfig};
use ferric_mp2::mo_factors::MoPair;
use ferric_mp2::mo_transform::{AoTier, DressedRi, AO_TENSOR_LABEL};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_tensors::store::{Residency, StoragePolicy, Tier};
use ferric_testkit::tiers::{assert_tiers_agree, placed_under, policy_lock, Moves};

/// The AO 3-index tensor every dressed block streams from.
const AO: Moves<'static> = (AO_TENSOR_LABEL, Tier::Recompute);
/// `ovvv` of closed-shell CCSD.
const OVVV: Moves<'static> = ("ovvv (kd|ac)", Tier::Recompute);
/// Amplitude and error histories cannot be recomputed: they go to disk.
const DIIS: Moves<'static> = ("DIIS error history", Tier::Disk);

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

    // Its AO tensor stays dense (`DressedRi::new`): only the DIIS history moves.
    assert_tiers_agree("closed-shell LinLCCD", &[DIIS], || {
        let r = linlccd(&mol, &obs, &dfbs, op, &rhf, &cfg, LadderVariant::Full).unwrap();
        vec![r.correlation_energy]
    });

    assert_tiers_agree("spin-orbital LinLCCD", &[AO, DIIS], || {
        let r =
            linlccd_spin_orbital(&mol, &obs, &dfbs, op, &rhf, &cfg, LadderVariant::Full).unwrap();
        vec![r.correlation_energy]
    });

    // Its AO tensor stays dense too.
    assert_tiers_agree(
        "LCCD (GMRES)",
        &[("GMRES Krylov basis", Tier::Disk)],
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
    let subspace = [
        AO,
        ("EOM Davidson subspace V", Tier::Disk),
        ("EOM Davidson products AV", Tier::Disk),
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

/// Closed-shell CCSD on water/cc-pVDZ at one budget that fits in memory but
/// reads `ovvv` in several panels, under each policy: energy, both amplitudes.
#[test]
fn cs_ccsd_reads_ovvv_in_panels_with_the_same_bits() {
    const BUDGET: usize = 3_200_000;
    let mol = Molecule::parse_xyz(
        "3\nwater\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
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
