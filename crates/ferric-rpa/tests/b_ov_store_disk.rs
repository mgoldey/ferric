//! Memory == disk == recompute, bit for bit, for the ferric-rpa consumers of
//! the tensor store (`ferric_tensors::store`):
//!
//! * `B(P|ia)` itself, streamed from a real AO source into ov panels
//!   (`b_ov_store::BOvPanels::build`) held in memory, on disk and recomputed;
//! * the closed-shell dRPA energy on the aux-basis log-det route under
//!   `storage = "memory"` (the in-core route), `"disk"` and `"recompute"` (the
//!   store route, `B` on disk or regenerated per panel, the frequency loop
//!   panel-outer), at a full-width panel and at a budget whose loop is
//!   panelled;
//! * the exchange variants (RPAx, SOSEX, ...), whose AO source leaves memory
//!   under `storage = "disk"` / `"recompute"`.
//!
//! The panel width and the stream's chunks are functions of the shape and
//! the budget alone, never of the tier. The policy is process-global, so
//! every test here holds one lock while it flips it.
//!
//! Vacuity: the dRPA cases assert the tier each run reached
//! (`b_ov_store::stored_tier_runs`) and, at the panelled budget, that the
//! in-core loop panelled (`energy::panelled_frequency_loop_count`).

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::ThreeIndexSource;
use ferric_rpa::b_ov_store::{stored_tier_runs, BOvPanels};
use ferric_rpa::config::{QuadratureConfig, QuadratureScheme};
use ferric_rpa::{run_pdep_rpa_energy, run_rpa_variants, PdepRpaConfig, RpaVariantsConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;
use ferric_tensors::store::{set_storage_policy, Residency, StoragePolicy, Tier};
use ndarray::s;
use std::sync::Mutex;

static POLICY: Mutex<()> = Mutex::new(());

const WATER: &str = "3\nH2O\nO 0 0 0.117790\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";

/// `f` under `policy`, restoring the environment default afterwards.
fn under<T>(policy: StoragePolicy, f: impl FnOnce() -> T) -> T {
    set_storage_policy(Some(policy));
    let r = f();
    set_storage_policy(None);
    r
}

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    rhf: ScfResult,
}

fn water(obs: &str) -> Sys {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled(obs).unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let cfg = RhfConfig::default().with_density_conv(1e-9);
    let rhf = solve_rhf(&ParallelContext::default(), &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(rhf.converged);
    Sys {
        mol,
        obs,
        dfbs,
        rhf,
    }
}

/// `B(P|ia)` streamed from the AO source into ov panels has the same bits in
/// memory, on disk and recomputed, at a width of whole occupied rows and at
/// a ragged one; and it is the one-pass build's `B` to rounding (the panel
/// streams fewer occupied orbitals, a GEMM of another shape).
#[test]
fn stored_b_ov_is_the_same_bits_on_every_tier() {
    let s = water("cc-pvdz");
    let fc = 1;
    let nocc_total = 5;
    let c = s.rhf.mos_r();
    let c_occ = c.slice(s![.., fc..nocc_total]).to_owned();
    let c_vir = c.slice(s![.., nocc_total..]).to_owned();
    let nvir = c_vir.ncols();
    let op = Operator::coulomb();
    let m = ferric_mp2::metric_factor::MetricFactor::for_operator(op, &s.dfbs)
        .unwrap()
        .into_matrix()
        .unwrap();
    let mut src = ThreeIndexSource::build(op, &s.obs, &s.dfbs, 1 << 30).unwrap();
    let one_pass =
        ferric_mp2::rimp2::stream_dressed_mo_band(&mut src, &m, &c_occ, &c_vir, None).unwrap();
    for width in [2 * nvir, nvir + 5] {
        let mut dense = Vec::new();
        for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
            let r = Residency {
                tier,
                panel_rows: 1,
            };
            let mut b = BOvPanels::build(&mut src, &m, (&c_occ, &c_vir), width, &r).unwrap();
            assert_eq!(b.tier(), tier);
            dense.push(b.to_dense().unwrap());
        }
        for (k, d) in dense.iter().enumerate().skip(1) {
            assert!(
                d.iter()
                    .zip(&dense[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "W = {width}: tier {k} differs from memory"
            );
        }
        let worst = dense[0]
            .iter()
            .zip(&one_pass)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        let scale = one_pass.iter().map(|x| x.abs()).fold(0.0, f64::max);
        let same = dense[0]
            .iter()
            .zip(&one_pass)
            .filter(|(a, b)| a.to_bits() == b.to_bits())
            .count();
        eprintln!(
            "W = {width}: stored vs one-pass B max |diff| {worst:.3e} (max |B| {scale:.3e}), \
             {same}/{} elements bit-identical",
            one_pass.len()
        );
        // Rounding of an nao-long sum twice over: far below 1e-12 of |B|.
        assert!(worst <= 1e-12 * scale, "W = {width}: {worst:e}");
    }
}

fn drpa(s: &Sys, cfg: &PdepRpaConfig) -> f64 {
    let r = run_pdep_rpa_energy(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), &s.rhf, cfg).unwrap();
    assert_eq!(r.route, ferric_rpa::RpaEnergyRoute::AuxBasisLogDet);
    r.e_rpa
}

/// dRPA on the aux-basis log-det route: `B(P|ia)` on disk and recomputed
/// give the same energy bits; the in-core route agrees with them to rounding
/// of the `B` build (measured and printed).
#[test]
fn drpa_energy_is_the_same_bits_on_disk_and_recomputed() {
    let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
    let s = water("cc-pvdz");
    let cfg = |budget: usize| PdepRpaConfig {
        quadrature: QuadratureConfig {
            scheme: QuadratureScheme::GaussLegendre,
            n_points: 6,
            u0: 0.5,
        },
        ..ferric_rpa::energy_route::exact_drpa_config(1, Some(budget))
    };
    // 4 GB: full width. 900 kB: water/cc-pVDZ (naux 84, nov 76 with one
    // frozen core) panels its in-core loop (8 nominal workers of
    // (84·W + 84²) f64 leave W < nov) and still fits the store route.
    for (budget, expect_panelled) in [(4_000_000_000usize, false), (900_000, true)] {
        let panelled = ferric_rpa::energy::panelled_frequency_loop_count();
        let e_mem = under(StoragePolicy::Memory, || drpa(&s, &cfg(budget)));
        assert_eq!(
            ferric_rpa::energy::panelled_frequency_loop_count() > panelled,
            expect_panelled,
            "budget {budget}: the in-core loop's panelling is not the one this case tests"
        );
        let mut store = Vec::new();
        for (policy, tier) in [
            (StoragePolicy::Disk, Tier::Disk),
            (StoragePolicy::Recompute, Tier::Recompute),
        ] {
            let before = stored_tier_runs(tier);
            store.push(under(policy, || drpa(&s, &cfg(budget))));
            assert!(
                stored_tier_runs(tier) > before,
                "budget {budget}: the {policy:?} run did not hold B at {tier:?}"
            );
        }
        let (e_disk, e_rec) = (store[0], store[1]);
        assert!(
            e_mem < -0.1,
            "budget {budget}: implausible dRPA energy {e_mem}"
        );
        assert_eq!(
            e_disk.to_bits(),
            e_rec.to_bits(),
            "budget {budget}: disk {e_disk:.16e} vs recompute {e_rec:.16e}"
        );
        eprintln!(
            "budget {budget}: in-core {e_mem:.16e}, store {e_disk:.16e}, diff {:.3e}, \
             bit-identical {}",
            e_disk - e_mem,
            e_disk.to_bits() == e_mem.to_bits()
        );
        assert!((e_disk - e_mem).abs() < 1e-12, "budget {budget}");
    }
}

/// The exchange variants with their AO source out of memory give the
/// in-core energies to the last bit.
#[test]
fn exchange_variant_energies_are_the_same_bits_with_the_ao_source_out_of_memory() {
    let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
    let s = water("6-31g");
    let cfg = RpaVariantsConfig {
        frozen_core: 1,
        ..Default::default()
    };
    let run =
        || run_rpa_variants(&s.mol, &s.obs, &s.dfbs, Operator::coulomb(), &s.rhf, &cfg).unwrap();
    let mem = under(StoragePolicy::Memory, run);
    for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
        let other = under(policy, run);
        let mut compared = 0;
        for v in ferric_rpa::RpaVariant::ALL {
            match (mem.energy(v), other.energy(v)) {
                (Some(a), Some(b)) => {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{policy:?} {v:?}: {a:.16e} vs {b:.16e}"
                    );
                    compared += 1;
                }
                (a, b) => assert_eq!(a.is_some(), b.is_some(), "{policy:?} {v:?}"),
            }
        }
        assert!(
            compared >= 4,
            "{policy:?}: only {compared} variants compared"
        );
    }
}
