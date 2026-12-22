//! The open-shell solvers, ADC(2) and CCD on the tensor store: the same bits
//! with their tensors in memory, on disk and recomputed, and the same energies
//! under a budget that holds none of them.
//!
//! The storage policy is process-global, so everything runs in ONE test.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test --release -p ferric-cc --test open_shell_stores
//! ```

use ferric_cc::adc2::{adc2_plan, adc2_singlets, Adc2Config, Adc2Shape};
use ferric_cc::ccd::{ccd, ccd_spinorbital};
use ferric_cc::linlccd::LadderVariant;
use ferric_cc::linlccd_u::{u_linlccd_blocks, u_linlccd_plan, ULinLccdShape};
use ferric_cc::u_ccsd::{u_ccsd, u_ccsd_memory_plan, u_ccsd_plan, UCcsdShape};
use ferric_cc::u_ccsd_t::u_ccsd_t;
use ferric_cc::CcConfig;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::mo_transform::AoTier;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_tensors::store::{set_storage_policy, StoragePolicy, Tier};

fn under<T>(policy: StoragePolicy, f: impl FnOnce() -> T) -> T {
    set_storage_policy(Some(policy));
    let r = f();
    set_storage_policy(None);
    r
}

/// `f` under each forced policy; every one must give the memory run's bits.
fn same_bits_on_every_tier(what: &str, f: impl Fn() -> Vec<f64>) -> Vec<f64> {
    let want = under(StoragePolicy::Memory, &f);
    for p in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let got = under(p, &f);
        assert_eq!(got.len(), want.len());
        let k = got
            .iter()
            .zip(&want)
            .position(|(x, y)| x.to_bits() != y.to_bits());
        assert!(k.is_none(), "{what}, {p:?}: element {k:?} differs");
    }
    want
}

#[test]
fn open_shell_and_adc2_stores() {
    uccsd_and_linlccd();
    adc2_and_ccd();
}

/// OH/cc-pVTZ, one frozen core orbital per spin.
fn uccsd_and_linlccd() {
    // Holds every tensor and reads them in several panels; before the stores
    // a UCCSD of this size needed 91 MB.
    const AMPLE: usize = 60_000_000;
    const TIGHT: usize = 20_000_000;
    let mol = Molecule::parse_xyz("2\n\nO 0.0 0.0 0.0\nH 0.0 0.0 0.9697\n", 0, 2).unwrap();
    let basis = |n| PreparedBasis::new(&mol, &ferric_core::basis::bundled(n).unwrap()).unwrap();
    let (obs, aux) = (basis("cc-pvtz"), basis("cc-pvtz-rifit"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf_cfg = RhfConfig::default().with_density_conv(1e-8);
    let uhf = solve_uhf(&ParallelContext::default(), &mol, &obs, &bounds, &scf_cfg).unwrap();
    let cfg = |budget| CcConfig {
        frozen_core: 1,
        energy_conv: 1e-11,
        max_iter: 100,
        memory_budget_bytes: Some(budget),
        ..Default::default()
    };
    let shape = UCcsdShape {
        no: [4, 3],
        nv: [obs.nbasis() - 5, obs.nbasis() - 4],
        nbas: obs.nbasis(),
        naux: aux.nbasis(),
        diis_subspace: cfg(AMPLE).diis_subspace,
    };
    let lin = ULinLccdShape {
        no: shape.no,
        nv: shape.nv,
        nbas: shape.nbas,
        naux: shape.naux,
        diis_subspace: shape.diis_subspace,
    };
    // The forced policies move every block, and each is read in panels.
    for (p, tier) in [
        (StoragePolicy::Memory, Tier::Memory),
        (StoragePolicy::Disk, Tier::Disk),
        (StoragePolicy::Recompute, Tier::Recompute),
    ] {
        let (at, l) = under(p, || {
            (
                u_ccsd_plan(shape, AMPLE).unwrap(),
                u_linlccd_plan(lin, LadderVariant::Full, AMPLE).unwrap(),
            )
        });
        for r in at.ovvv {
            assert!(r.tier == tier && r.panel_rows < shape.nv[0], "{p:?}: {r:?}");
        }
        for r in at.vvvv.into_iter().chain(l.vvvv.unwrap()) {
            assert!(
                r.tier == tier && r.panel_rows < shape.nv[0] * (shape.nv[0] - 1) / 2,
                "{p:?}: {r:?}"
            );
        }
    }

    let solve = |budget| {
        let c = cfg(budget);
        let cc = u_ccsd(&mol, &obs, &aux, op, &uhf, &c).unwrap();
        let t = u_ccsd_t(&mol, &obs, &aux, op, &uhf, &cc, &c).unwrap();
        let mut out = vec![cc.correlation_energy, t.aaa, t.aab, t.abb, t.bbb];
        let a = &cc.amplitudes;
        out.extend(a.t1a.iter().chain(&a.t1b));
        out.extend(a.t2aa.iter().chain(&a.t2ab).chain(&a.t2bb));
        out
    };
    let blocks = |budget, variant| {
        u_linlccd_blocks(&mol, &obs, &aux, op, &uhf, &cfg(budget), variant).unwrap()
    };
    let linlccd = |budget| vec![blocks(budget, LadderVariant::Full).correlation_energy];
    let ample = same_bits_on_every_tier("UCCSD(T)", || solve(AMPLE));
    let ample_lin = same_bits_on_every_tier("U-LinLCCD", || linlccd(AMPLE));

    // Under a budget its tensors do not fit in, a run finishes on its own.
    assert!(u_ccsd_memory_plan(shape, Some(TIGHT)).check().is_err());
    let at = u_ccsd_plan(shape, TIGHT).unwrap();
    assert!(at.vvvv.iter().any(|r| r.tier == Tier::Recompute), "{at:?}");
    assert!(at.ovvv.iter().any(|r| r.tier != Tier::Memory), "{at:?}");
    for (x, y) in solve(TIGHT)[..5].iter().zip(&ample) {
        assert!((x - y).abs() < 1e-10, "tight {x}, ample {y}");
    }
    let l = u_linlccd_plan(lin, LadderVariant::Full, TIGHT).unwrap();
    let out_of_memory = |r: &ferric_tensors::store::Residency| r.tier == Tier::Recompute;
    assert!(l.vvvv.unwrap().iter().any(out_of_memory), "{l:?}");
    assert!((linlccd(TIGHT)[0] - ample_lin[0]).abs() < 1e-10);

    // The directly solved variants: the AO tensor moves, and under the least
    // budget that runs, the opposite-spin block is solved in several panels.
    for variant in [LadderVariant::Hh, LadderVariant::DriversOnly] {
        let direct = |budget| {
            let r = blocks(budget, variant);
            let [aa, bb] = &r.t2_same;
            let mut out = vec![r.correlation_energy];
            out.extend(aa.iter().chain(bb).chain(&r.t2_ab));
            out
        };
        let (mut low, mut least) = (0, AMPLE);
        while least - low > 1000 {
            let mid = (low + least) / 2;
            // The AO tensor on disk needs more than recomputed rows do.
            match under(StoragePolicy::Disk, || u_linlccd_plan(lin, variant, mid)) {
                Ok(_) => least = mid,
                Err(_) => low = mid,
            }
        }
        let at = under(StoragePolicy::Disk, || u_linlccd_plan(lin, variant, least)).unwrap();
        assert!(at.panel_virtuals.unwrap()[2] < shape.nv[0], "{at:?}");
        assert!(at.ao != AoTier::Dense, "{at:?}");
        let ample = same_bits_on_every_tier("direct U-LinLCCD", || direct(AMPLE));
        let tight = under(StoragePolicy::Disk, || direct(least));
        let again = under(StoragePolicy::Recompute, || direct(least));
        assert!(
            tight == again,
            "{variant:?}: the two tiers off memory differ"
        );
        assert_eq!(tight.len(), ample.len());
        for (x, y) in tight.iter().zip(&ample) {
            assert!((x - y).abs() < 1e-13, "{variant:?}: tight {x}, ample {y}");
        }
    }
}

/// Water/cc-pVDZ.
fn adc2_and_ccd() {
    let mol = Molecule::parse_xyz(
        "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap();
    let basis = |n| PreparedBasis::new(&mol, &ferric_core::basis::bundled(n).unwrap()).unwrap();
    let (obs, aux) = (basis("cc-pvdz"), basis("cc-pvdz-ri"));
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let scf_cfg = RhfConfig::default().with_density_conv(1e-9);
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &scf_cfg).unwrap();

    // 0.90 MB holds everything; 0.64 MB neither theta nor a whole product.
    const AMPLE: usize = 900_000;
    const TIGHT: usize = 640_000;
    let shape = Adc2Shape {
        no: 5,
        nv: obs.nbasis() - 5,
        nbas: obs.nbasis(),
        naux: aux.nbasis(),
        max_space: 50,
    };
    let p = adc2_plan(shape, AMPLE).unwrap();
    assert!(p.theta == Tier::Memory && p.band == 5, "{p:?}");
    let p = adc2_plan(shape, TIGHT).unwrap();
    assert!(p.theta != Tier::Memory && p.band < 5, "{p:?}");
    let roots = |budget| {
        let cfg = Adc2Config {
            n_roots: 3,
            memory_budget_bytes: Some(budget),
            ..Default::default()
        };
        let r = adc2_singlets(&mol, &obs, &aux, op, &rhf, 0, &cfg).unwrap();
        let mut out = r.excitation_energies;
        out.push(r.mp2_correlation_energy);
        out
    };
    let ample = same_bits_on_every_tier("ADC(2)", || roots(AMPLE));
    for (x, y) in roots(TIGHT).iter().zip(&ample) {
        assert!((x - y).abs() < 1e-9, "tight {x}, ample {y}");
    }

    // CCD without its singles is a different energy from CCSD, and the
    // spin-orbital residual shares no term with the spin-adapted one.
    let cfg = CcConfig {
        frozen_core: 1,
        energy_conv: 1e-12,
        max_iter: 100,
        ..Default::default()
    };
    let r = ccd(&mol, &obs, &aux, op, &rhf, &cfg).unwrap();
    let so = ccd_spinorbital(&mol, &obs, &aux, op, &rhf, &cfg).unwrap();
    let cs = ferric_cc::ccsd_closed_shell::ccsd_closed_shell(&mol, &obs, &aux, op, &rhf, &cfg);
    assert!((cs.unwrap().correlation_energy - r.correlation_energy).abs() > 1e-5);
    assert!(
        (r.correlation_energy - so.correlation_energy).abs() < 1e-10,
        "{} vs spin-orbital {}",
        r.correlation_energy,
        so.correlation_energy
    );
    let worst = (&r.t2 - &so.t2).iter().fold(0.0f64, |m, x| m.max(x.abs()));
    assert!(worst < 1e-6, "amplitudes differ by {worst:.1e}");
}
