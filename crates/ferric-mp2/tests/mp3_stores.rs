//! MP3 on tensor stores (`mp3`, `u_mp3`): the energies against a dense
//! spin-orbital MP3, the storage tiers against each other, and the plans
//! against the in-core routes they replaced.
//!
//! * Independent reference: `common/spin_orbital_mp3.rs`, every spin orbital
//!   in one dense block, the RI integrals built with an explicit inverse of the
//!   metric. It shares no contraction, storage or spin adaptation with the
//!   methods. Bar [`BAR`]: the same integrals summed in another order,
//!   ~1e4 terms x 1e-16 x 0.2 Eh = 2e-13, three decades below it.
//! * Tiers: memory, disk and recompute do the same arithmetic at given widths,
//!   so every bit agrees. Different widths regroup the sums: [`ROUNDING`].
//! * Not vacuous: every E3 channel compared is checked non-zero, and the
//!   budgets that force stores out of memory are checked to be below what the
//!   in-core route needed.

#[path = "common/in_core_mp3_peaks.rs"]
mod in_core_mp3_peaks;
#[path = "common/spin_orbital_mp3.rs"]
mod spin_orbital_mp3;

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::opmp3::{w_matrices, WMatrices};
use ferric_mp2::opmp3_closed_shell::{
    cs_mp3_energies, cs_mp3_energies_at, cs_mp3_plan, CsMp3Energies, CsOpmp3Shape, CsOpmp3Tiers,
};
use ferric_mp2::third_order::{Output, Widths, RING_BLOCK_MAX};
use ferric_mp2::u_mp3::{
    u_mp3, u_mp3_at, u_mp3_doubles, u_mp3_from_orbitals, u_mp3_full_widths, u_mp3_plan, u_mp3_w,
    UMp3Channels, UMp3Config, UMp3Dims, UMp3Eri, UMp3EriKind, UMp3SpinReference, UMp3Tiers,
};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::rohf::solve_rohf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::semicanonical::unrestricted_reference;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::ScfResult;
use ferric_tensors::store::{StoragePolicy, Tier};

/// Against the dense reference (Eh).
const BAR: f64 = 1e-10;
/// The same method at other widths (Eh).
const ROUNDING: f64 = 1e-12;
/// The same with only the ring block narrowed (Eh, and the elements of `W`).
const NARROWED: f64 = 1e-14;

const WATER: &str = "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n";
const OH: &str = "2\n\nO 0 0 0\nH 0 0 0.97\n";

struct Sys {
    mol: Molecule,
    obs: PreparedBasis,
    aux: PreparedBasis,
    scf: ScfResult,
}

fn system(xyz: &str, mult: usize, kind: &str) -> Sys {
    let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default();
    let scf = match kind {
        "rhf" => solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg),
        "uhf" => solve_uhf(&ctx, &mol, &obs, &bounds, &cfg),
        "rohf" => solve_rohf(&ctx, &mol, &obs, op, &bounds, &cfg),
        _ => panic!("unknown reference {kind}"),
    }
    .unwrap();
    assert!(scf.converged, "{kind}");
    Sys { mol, obs, aux, scf }
}

impl Sys {
    fn eri(&self, kind: UMp3EriKind) -> UMp3Eri<'_> {
        match kind {
            UMp3EriKind::Ri => UMp3Eri::Ri { aux: &self.aux },
            UMp3EriKind::Exact => UMp3Eri::Exact,
        }
    }

    fn ao(&self, kind: UMp3EriKind) -> Vec<f64> {
        let op = Operator::coulomb();
        match kind {
            UMp3EriKind::Ri => spin_orbital_mp3::ri_ao_eri(&self.obs, &self.aux, op),
            UMp3EriKind::Exact => ferric_integrals::dense_eri::dense_ao_eri(&self.obs, op).unwrap(),
        }
    }

    /// The closed-shell orbitals of an RHF.
    fn closed(&self) -> UMp3SpinReference<'_> {
        UMp3SpinReference {
            mos: self.scf.mos_r(),
            eps: self.scf.eps_r(),
            nocc: self.mol.nelec() as usize / 2,
        }
    }
}

/// The spin references of a UHF or semicanonicalized result.
fn spins<'a>(mol: &Molecule, u: &'a ScfResult) -> [UMp3SpinReference<'a>; 2] {
    let unpaired = mol.multiplicity - 1;
    let nb = (mol.nelec() as usize - unpaired) / 2;
    [
        UMp3SpinReference {
            mos: u.mos_a(),
            eps: u.eps_a(),
            nocc: nb + unpaired,
        },
        UMp3SpinReference {
            mos: u.mos_b(),
            eps: u.eps_b(),
            nocc: nb,
        },
    ]
}

fn close(ctx: &str, got: f64, want: f64, bar: f64) {
    let d = (got - want).abs();
    eprintln!("{ctx}: {got:+.13} against {want:+.13}, |d| {d:.1e}");
    assert!(d <= bar, "{ctx}: {got:.13} vs {want:.13}, |d| {d:.2e}");
}

fn bits(e: &[UMp3Channels]) -> Vec<u64> {
    e.iter()
        .flat_map(|e| [e.aa.to_bits(), e.bb.to_bits(), e.ab.to_bits()])
        .collect()
}

fn w_bits(w: &WMatrices) -> Vec<u64> {
    [&w.w2, &w.w3]
        .iter()
        .flat_map(|w| w.ss.iter().chain(w.os.iter()))
        .flat_map(|m| m.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        .collect()
}

fn largest_difference(a: &WMatrices, b: &WMatrices) -> f64 {
    let max = |x: &ndarray::Array2<f64>, y: &ndarray::Array2<f64>| {
        (x - y).iter().fold(0.0f64, |m, d| m.max(d.abs()))
    };
    let mut worst = 0.0f64;
    for (x, y) in [(&a.w2, &b.w2), (&a.w3, &b.w3)] {
        for s in 0..2 {
            worst = worst.max(max(&x.ss[s], &y.ss[s]));
            worst = worst.max(max(&x.os[s], &y.os[s]));
        }
    }
    worst
}

fn config(frozen_core: usize, memory_budget_bytes: Option<usize>) -> UMp3Config {
    UMp3Config {
        frozen_core,
        memory_budget_bytes,
    }
}

/// Closed-shell MP3 and the spin-blocked route on the same RHF, against the
/// dense reference, with and without a frozen core; the channels of the two
/// routes against each other.
#[test]
fn closed_shell_and_spin_blocked_equal_the_dense_reference() {
    let sys = system(WATER, 1, "rhf");
    let (op, spin) = (Operator::coulomb(), sys.closed());
    let ao = sys.ao(UMp3EriKind::Ri);
    for fc in [0, 1] {
        let (e2, e3) = spin_orbital_mp3::spin_orbital_mp3(&ao, sys.obs.nbasis(), [spin; 2], fc);
        let cs = cs_mp3_energies(&sys.obs, &sys.aux, op, spin, fc, None).unwrap();
        close(&format!("cs fc{fc} E2"), cs.e2.total(), e2, BAR);
        close(&format!("cs fc{fc} E3"), cs.e3.total(), e3, BAR);
        let ri = sys.eri(UMp3EriKind::Ri);
        let u = u_mp3_from_orbitals(&sys.obs, op, [spin; 2], 0.0, ri, &config(fc, None)).unwrap();
        for (what, a, b) in [("E2", cs.e2, u.e2), ("E3", cs.e3, u.e3)] {
            close(
                &format!("fc{fc} {what} aa"),
                u_part(b, 0),
                u_part(a, 0),
                BAR,
            );
            close(
                &format!("fc{fc} {what} bb"),
                u_part(b, 1),
                u_part(a, 1),
                BAR,
            );
            close(
                &format!("fc{fc} {what} ab"),
                u_part(b, 2),
                u_part(a, 2),
                BAR,
            );
            assert!(a.aa.abs() > 1e-5 && a.ab.abs() > 1e-5, "vacuous {what}");
        }
    }
}

fn u_part(e: UMp3Channels, k: usize) -> f64 {
    [e.aa, e.bb, e.ab][k]
}

/// UHF and semicanonicalized ROHF against the dense reference, RI and exact.
#[test]
fn open_shells_equal_the_dense_reference() {
    for kind in ["uhf", "rohf"] {
        let sys = system(OH, 2, kind);
        let view = unrestricted_reference(&sys.mol, &sys.scf).unwrap();
        let orbs = spins(&sys.mol, &view);
        for eri in [UMp3EriKind::Ri, UMp3EriKind::Exact] {
            let ao = sys.ao(eri);
            for fc in [0, 1] {
                let n = sys.obs.nbasis();
                let (e2, e3) = spin_orbital_mp3::spin_orbital_mp3(&ao, n, orbs, fc);
                let op = Operator::coulomb();
                let (src, cfg) = (sys.eri(eri), config(fc, None));
                let r = u_mp3(&sys.mol, &sys.obs, op, &sys.scf, src, &cfg).unwrap();
                let ctx = format!("OH {kind} {eri:?} fc{fc}");
                close(&format!("{ctx} E2"), r.e2.total(), e2, BAR);
                close(&format!("{ctx} E3"), r.e3.total(), e3, BAR);
                for x in [r.e3.aa, r.e3.bb, r.e3.ab] {
                    assert!(x.abs() > 1e-6, "vacuous channel: {:?}", r.e3);
                }
            }
        }
    }
}

/// The W matrices accumulated from the stores equal those of the dense
/// doubles, and their traces are the energies of the run that forms no W.
#[test]
fn w_from_the_stores_equals_w_from_dense_doubles() {
    let sys = system(OH, 2, "uhf");
    let (op, orbs) = (Operator::coulomb(), spins(&sys.mol, &sys.scf));
    for eri in [UMp3EriKind::Ri, UMp3EriKind::Exact] {
        let (src, cfg) = (sys.eri(eri), config(0, None));
        let w = u_mp3_w(&sys.obs, op, orbs, src, &cfg).unwrap();
        let d = u_mp3_doubles(&sys.mol, &sys.obs, op, &sys.scf, src, &cfg).unwrap();
        let worst = largest_difference(&w.w, &w_matrices(&d));
        assert!(worst < ROUNDING, "{eri:?}: W differs by {worst:.1e}");
        let e = u_mp3(&sys.mol, &sys.obs, op, &sys.scf, src, &cfg).unwrap();
        for (a, b) in [(w.e2, e.e2), (w.e3, e.e3)] {
            for k in 0..3 {
                close(
                    &format!("{eri:?} trace {k}"),
                    u_part(a, k),
                    u_part(b, k),
                    ROUNDING,
                );
            }
        }
    }
}

/// Widths that cut every tensor, with a ragged last panel in each, and one
/// index at a time.
fn cut_widths(full: Widths) -> [Widths; 2] {
    [
        Widths {
            pp_rows: 50,
            vv_rows: 11,
            t1_rows: 3,
            k_batch: 3,
            k_block: full.k_block,
            r_occ: 3,
            ao_rows: 30,
            build_rows: 22,
        },
        Widths {
            pp_rows: 17,
            vv_rows: 32,
            t1_rows: 7,
            k_batch: 1,
            k_block: full.k_block,
            r_occ: 1,
            ao_rows: full.ao_rows,
            build_rows: full.build_rows,
        },
    ]
}

/// The narrowest blocks of orbitals with whole auxiliary panels: the kernels run
/// on fixed blocks of pairs and of `k`, so these widths move no bit.
fn cut_orbitals(full: Widths) -> Widths {
    Widths {
        pp_rows: 1,
        k_batch: 1,
        r_occ: 1,
        ..full
    }
}

/// Every tier gives the same bits at the full widths and at narrow ones, for
/// the energies and for the W matrices. Narrow orbital blocks give the bits of
/// the full ones; auxiliary panels below a block of the sums move rounding.
#[test]
fn spin_blocked_tiers_are_bitwise_equal_at_every_width() {
    for (kind, eri) in [
        ("uhf", UMp3EriKind::Ri),
        ("rohf", UMp3EriKind::Ri),
        ("uhf", UMp3EriKind::Exact),
    ] {
        let sys = system(OH, 2, kind);
        let view = unrestricted_reference(&sys.mol, &sys.scf).unwrap();
        let orbs = spins(&sys.mol, &view);
        let op = Operator::coulomb();
        let planned = u_mp3(
            &sys.mol,
            &sys.obs,
            op,
            &sys.scf,
            sys.eri(eri),
            &config(1, None),
        );
        let planned = planned.unwrap();
        let run = |w: Widths, t: UMp3Tiers| {
            u_mp3_at(&sys.obs, op, orbs, sys.eri(eri), 1, (w, t)).unwrap()
        };
        let full = u_mp3_full_widths(planned.dims, eri);
        let memory = UMp3Tiers::all(Tier::Memory);
        let (d, m) = (Tier::Disk, Tier::Memory);
        let tiers = [
            UMp3Tiers::all(Tier::Disk),
            UMp3Tiers::all(Tier::Recompute),
            // One of each: the spins need not live in the same place.
            UMp3Tiers {
                t1: [d, m, d],
                r: [m, d, m],
                z: [d, m, d],
                b_vv: [m, Tier::Recompute],
                mo: [d, m, d, m, m, d, m, d],
                ao: d,
            },
        ];
        let (reference, _) = run(full, memory);
        assert_eq!(
            bits(&reference),
            bits(&[planned.e2, planned.e3]),
            "an ample budget runs at the full widths"
        );
        let (e, _) = run(cut_orbitals(full), memory);
        assert_eq!(bits(&e), bits(&reference), "{kind} {eri:?}: orbital blocks");
        let cut = cut_widths(full);
        // Exact integrals: panels of the AO tensor move no bit on any tier
        // (`cut[0]` also cuts the panels of virtuals, which does).
        let widths = match eri {
            UMp3EriKind::Exact => {
                let ao_rows = Widths { ao_rows: 5, ..full };
                for t in [memory, tiers[0], tiers[1]] {
                    let (e, _) = run(ao_rows, t);
                    assert_eq!(bits(&e), bits(&reference), "AO panels, {t:?}");
                }
                vec![full, cut[0]]
            }
            _ => vec![full, cut[0], cut[1]],
        };
        for w in widths {
            let (e, wm) = run(w, memory);
            for &t in &tiers {
                let (e2, wm2) = run(w, t);
                assert_eq!(bits(&e), bits(&e2), "{kind} {eri:?} {w:?} {t:?}");
                assert!(w_bits(&wm) == w_bits(&wm2), "{kind} {eri:?} {w:?} {t:?}");
            }
            for (a, b) in e.iter().zip(&reference) {
                for k in 0..3 {
                    close("widths", u_part(*a, k), u_part(*b, k), ROUNDING);
                    assert!(u_part(*b, k) != 0.0, "vacuous");
                }
            }
            close("Tr W3", wm.w3.trace(), e[1].total(), ROUNDING);
        }
    }
}

/// A ring block narrowed to fit the budget (`k_block`): at that width memory,
/// disk and recompute runs are bitwise equal, energies and `W`, and the
/// difference from whole blocks is rounding.
#[test]
fn narrowed_ring_blocks_are_bitwise_equal_on_every_tier() {
    let op = Operator::coulomb();
    let kept = [Tier::Memory, Tier::Disk, Tier::Recompute].map(UMp3Tiers::all);
    for (kind, eri) in [
        ("uhf", UMp3EriKind::Ri),
        ("rohf", UMp3EriKind::Ri),
        ("uhf", UMp3EriKind::Exact),
    ] {
        let sys = system(OH, 2, kind);
        let view = unrestricted_reference(&sys.mol, &sys.scf).unwrap();
        let orbs = spins(&sys.mol, &view);
        let run = |w: Widths, t: UMp3Tiers| {
            u_mp3_at(&sys.obs, op, orbs, sys.eri(eri), 0, (w, t)).unwrap()
        };
        let dims = u_mp3(
            &sys.mol,
            &sys.obs,
            op,
            &sys.scf,
            sys.eri(eri),
            &config(0, None),
        )
        .unwrap()
        .dims;
        let full = u_mp3_full_widths(dims, eri);
        let (whole, whole_w) = run(cut_orbitals(full), kept[0]);
        for k_block in [2, 1] {
            let w = Widths {
                k_block,
                ..cut_orbitals(full)
            };
            let (e, wm) = run(w, kept[0]);
            for t in &kept[1..] {
                let (e2, wm2) = run(w, *t);
                assert_eq!(bits(&e), bits(&e2), "{kind} {eri:?} {k_block} {t:?}");
                assert!(
                    w_bits(&wm) == w_bits(&wm2),
                    "{kind} {eri:?} {k_block} {t:?}"
                );
            }
            let off = (0..3)
                .flat_map(|k| [0, 1].map(|n| (u_part(e[n], k) - u_part(whole[n], k)).abs()))
                .fold(0.0, f64::max);
            let off_w = largest_difference(&wm, &whole_w);
            eprintln!("{kind} {eri:?}, ring blocks of {k_block}: E off {off:.1e}, W {off_w:.1e}");
            assert!(off < NARROWED && off_w < NARROWED, "{off:e}, {off_w:e}");
        }
    }
    let sys = system(WATER, 1, "rhf");
    let shape = CsOpmp3Shape {
        no: 5,
        nv: 19,
        nbas: sys.obs.nbasis(),
        naux: sys.aux.nbasis(),
    };
    let run = |w: Widths, tier: Tier| {
        let t1 = if tier == Tier::Memory {
            tier
        } else {
            Tier::Disk
        };
        let tiers = CsOpmp3Tiers {
            b_vv: tier,
            t1,
            ..CsOpmp3Tiers::MEMORY
        };
        let r = cs_mp3_energies_at(&sys.obs, &sys.aux, op, sys.closed(), 0, w, tiers).unwrap();
        [r.e2, r.e3]
    };
    let full = cut_orbitals(Widths::full(shape));
    let whole = run(full, Tier::Memory);
    for k_block in [2, 1] {
        let w = Widths { k_block, ..full };
        let e = run(w, Tier::Memory);
        for t in [Tier::Disk, Tier::Recompute] {
            assert_eq!(bits(&run(w, t)), bits(&e), "closed, {k_block} {t:?}");
        }
        let off = (0..3)
            .map(|k| (u_part(e[1], k) - u_part(whole[1], k)).abs())
            .fold(0.0, f64::max);
        eprintln!("closed, ring blocks of {k_block}: E3 off {off:.1e}");
        assert!(off < NARROWED, "{off:e}");
    }
}

/// The closed-shell energies: every tier gives the same bits at every width.
#[test]
fn closed_shell_tiers_are_bitwise_equal_at_every_width() {
    let sys = system(WATER, 1, "rhf");
    let shape = CsOpmp3Shape {
        no: 4,
        nv: 19,
        nbas: sys.obs.nbasis(),
        naux: sys.aux.nbasis(),
    };
    let (op, spin) = (Operator::coulomb(), sys.closed());
    let run = |w: Widths, b_vv: Tier, t1: Tier| -> CsMp3Energies {
        let tiers = CsOpmp3Tiers {
            b_vv,
            t1,
            ..CsOpmp3Tiers::MEMORY
        };
        cs_mp3_energies_at(&sys.obs, &sys.aux, op, spin, 1, w, tiers).unwrap()
    };
    let full = Widths::full(shape);
    let planned = cs_mp3_energies(&sys.obs, &sys.aux, op, spin, 1, None).unwrap();
    let (m, d, r) = (Tier::Memory, Tier::Disk, Tier::Recompute);
    let cut = cut_widths(full);
    let mut whole = None;
    for w in [full, cut[0], cut[1]] {
        let base = run(w, m, m);
        for (b_vv, t1) in [(d, m), (m, d), (d, d), (r, m), (r, d)] {
            let e = run(w, b_vv, t1);
            let same = bits(&[base.e2, base.e3]) == bits(&[e.e2, e.e3]);
            assert!(same, "{w:?} B_vv {b_vv:?} T1 {t1:?}: {base:?} {e:?}");
        }
        let whole = whole.get_or_insert(base);
        for k in 0..3 {
            close("widths", u_part(base.e3, k), u_part(whole.e3, k), ROUNDING);
        }
    }
    let whole = whole.unwrap();
    assert_eq!(bits(&[planned.e2, planned.e3]), bits(&[whole.e2, whole.e3]));
    let narrow = run(cut_orbitals(full), m, m);
    assert_eq!(bits(&[narrow.e2, narrow.e3]), bits(&[whole.e2, whole.e3]));
    assert!(
        whole.e3.ab.abs() > 1e-4 && whole.e3.aa.abs() > 1e-5,
        "vacuous"
    );
}

/// Budgets the in-core routes refused, down to the narrowest plan: the same
/// energies.
#[test]
fn runs_under_budgets_the_in_core_routes_refused() {
    let ladder = |floor: usize, old: usize| {
        assert!(floor < old, "nothing to gain: {floor} against {old}");
        [floor, floor + (old - floor) / 3, old - 1]
    };
    let op = Operator::coulomb();
    let auto = (StoragePolicy::Auto, None);

    let sys = system(WATER, 1, "rhf");
    let spin = sys.closed();
    let shape = CsOpmp3Shape {
        no: 5,
        nv: 19,
        nbas: sys.obs.nbasis(),
        naux: sys.aux.nbasis(),
    };
    let ample = cs_mp3_energies(&sys.obs, &sys.aux, op, spin, 0, None).unwrap();
    let floor = cs_mp3_plan(shape, 0, auto.0, auto.1).1.peak_bytes();
    let old = in_core_mp3_peaks::mp3_peak_bytes(shape.naux, shape.nbas, shape.no, shape.nv);
    for budget in ladder(floor, old) {
        let e = cs_mp3_energies(&sys.obs, &sys.aux, op, spin, 0, Some(budget)).unwrap();
        assert!(e.peak_bytes <= budget);
        close("water E3", e.e3.total(), ample.e3.total(), ROUNDING);
    }

    let sys = system(OH, 2, "uhf");
    for kind in [UMp3EriKind::Ri, UMp3EriKind::Exact] {
        let run = |b| {
            let cfg = config(0, b);
            u_mp3(&sys.mol, &sys.obs, op, &sys.scf, sys.eri(kind), &cfg).unwrap()
        };
        let ample = run(None);
        let floor = u_mp3_plan(ample.dims, kind, Output::Energies, 0, auto);
        let exact = kind == UMp3EriKind::Exact;
        let old = in_core_mp3_peaks::u_mp3_peak_bytes(&ample.dims, exact);
        for budget in ladder(floor.1.peak_bytes(), old) {
            let r = run(Some(budget));
            assert!(r.peak_bytes <= budget);
            close("OH E3", r.e3.total(), ample.e3.total(), ROUNDING);
        }
    }
}

/// The least budget from `floor` to `ample` whose widths `at` keep the sums of
/// `full` (whole panels, whole ring blocks), and those widths.
fn least_whole_budget(
    (floor, ample): (usize, usize),
    full: Widths,
    at: impl Fn(usize) -> Widths,
) -> (usize, Widths) {
    let whole = |w: &Widths| {
        (w.vv_rows, w.t1_rows, w.k_block) == (full.vv_rows, full.t1_rows, full.k_block)
    };
    let step = ((ample - floor) / 256).max(1);
    (floor..=ample)
        .step_by(step)
        .map(|b| (b, at(b)))
        .find(|(_, w)| whole(w))
        .expect("the ample budget keeps them")
}

/// The MP3 energies have the same bits at two budgets that keep every
/// summation block whole and at 1 and 4 threads; the two budgets give other
/// blocks of virtual pairs, `k` batches or integral panels.
#[test]
fn energies_do_not_follow_the_budget_or_the_threads() {
    let op = Operator::coulomb();
    let auto = StoragePolicy::Auto;
    let check = |what: &str, budgets: [usize; 2], run: &(dyn Fn(usize) -> Vec<u64> + Sync)| {
        let first = run(budgets[0]);
        for budget in budgets {
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
                let got = pool.unwrap().install(|| run(budget));
                assert_eq!(got, first, "{what}: {budget} B at {threads} threads");
            }
        }
    };

    let sys = system(WATER, 1, "rhf");
    let shape = CsOpmp3Shape {
        no: 5,
        nv: 19,
        nbas: sys.obs.nbasis(),
        naux: sys.aux.nbasis(),
    };
    let plan = |b| cs_mp3_plan(shape, b, auto, None);
    let ample = plan(usize::MAX);
    let ends = (plan(0).1.peak_bytes(), ample.1.peak_bytes());
    let (tight, w) = least_whole_budget(ends, ample.0, |b| plan(b).0);
    eprintln!("water: {} B {:?}; {tight} B {w:?}", ends.1, ample.0);
    assert_ne!(w, ample.0, "vacuous: one set of widths");
    check("water", [ends.1, tight], &|b| {
        let e = cs_mp3_energies(&sys.obs, &sys.aux, op, sys.closed(), 0, Some(b)).unwrap();
        bits(&[e.e2, e.e3])
    });

    let sys = system(OH, 2, "uhf");
    let run = |b| {
        let cfg = config(0, b);
        let eri = sys.eri(UMp3EriKind::Ri);
        u_mp3(&sys.mol, &sys.obs, op, &sys.scf, eri, &cfg).unwrap()
    };
    let dims = run(None).dims;
    let plan = |b| u_mp3_plan(dims, UMp3EriKind::Ri, Output::Energies, b, (auto, None));
    let ample = plan(usize::MAX);
    let ends = (plan(0).1.peak_bytes(), ample.1.peak_bytes());
    let (tight, w) = least_whole_budget(ends, ample.0, |b| plan(b).0);
    eprintln!("OH: {} B {:?}; {tight} B {w:?}", ends.1, ample.0);
    assert_ne!(w, ample.0, "vacuous: one set of widths");
    check("OH", [ends.1, tight], &|b| {
        let r = run(Some(b));
        bits(&[r.e2, r.e3])
    });
}

/// No shape the in-core routes admitted is refused: the narrowest plan is
/// below their peak over a grid of shapes. Toy shapes whose in-core peak is
/// under [`TOY`] bytes are left out: the narrowest `B_vv` build and pp block
/// have fixed minima there (the largest exception found has a 41 kB peak).
#[test]
fn no_shape_the_in_core_routes_fitted_is_refused() {
    const TOY: usize = 64 * 1024;
    let auto = (StoragePolicy::Auto, None);
    let mut compared = 0;
    let mut refused: Vec<(usize, String)> = Vec::new();
    let mut halved: Vec<(usize, String)> = Vec::new();
    for nbas in [7, 13, 24, 43, 60, 114, 250, 414] {
        for occ in [1, 2, 3, nbas / 4, nbas / 2] {
            for unpaired in [0, 1, 2] {
                for ratio in [2, 3, 5] {
                    let (no_a, naux): (usize, usize) = (occ.max(1), nbas * ratio);
                    let no_b = no_a.saturating_sub(unpaired);
                    let dims = UMp3Dims {
                        no_a,
                        no_b,
                        nv_a: nbas - no_a,
                        nv_b: nbas - no_b,
                        nbas,
                        naux,
                        frozen_core: 0,
                    };
                    for kind in [UMp3EriKind::Ri, UMp3EriKind::Exact] {
                        let exact = kind == UMp3EriKind::Exact;
                        let old = in_core_mp3_peaks::u_mp3_peak_bytes(&dims, exact);
                        for output in [Output::Energies, Output::W] {
                            let new = u_mp3_plan(dims, kind, output, 0, auto).1.peak_bytes();
                            if old >= TOY && new > old {
                                refused.push((old, format!("{new}: {dims:?} {kind:?} {output:?}")));
                            }
                            compared += usize::from(old >= TOY);
                            // How many of them need a halved ring block there.
                            let (w, plan) = u_mp3_plan(dims, kind, output, old, auto);
                            if old >= TOY && plan.peak_bytes() <= old && w.k_block < RING_BLOCK_MAX
                            {
                                halved.push((old, format!("{}: {dims:?} {kind:?}", w.k_block)));
                            }
                        }
                    }
                    let shape = CsOpmp3Shape {
                        no: no_a,
                        nv: nbas - no_a,
                        nbas,
                        naux,
                    };
                    let old = in_core_mp3_peaks::mp3_peak_bytes(naux, nbas, no_a, shape.nv);
                    let new = cs_mp3_plan(shape, 0, auto.0, auto.1).1.peak_bytes();
                    if old >= TOY && new > old {
                        refused.push((old, format!("{new}: closed {shape:?}")));
                    }
                }
            }
        }
    }
    assert!(compared > 1000, "vacuous: {compared} shapes compared");
    halved.sort();
    eprintln!(
        "{} of {compared} plans halve the ring block at the in-core peak; the largest: {:#?}",
        halved.len(),
        &halved[halved.len().saturating_sub(4)..]
    );
    refused.sort();
    assert!(
        refused.is_empty(),
        "{} of {compared} plans above the in-core peak; the largest: {:#?}",
        refused.len(),
        &refused[refused.len().saturating_sub(12)..]
    );
}

/// The plans of three systems against the in-core peaks, from shapes only:
/// benzene/aug-cc-pVTZ (frozen core 6, aug-cc-pVTZ-RIFIT), a doublet with one
/// electron fewer, and S22 #7 (aug-cc-pVDZ, frozen core 19).
#[test]
fn large_shapes_print_their_plans() {
    let auto = (StoragePolicy::Auto, None);
    let gb = |b: usize| b as f64 / 1e9;
    for (name, no, nv, nbas, naux) in [
        ("benzene aug-cc-pVTZ", 15, 393, 414, 912),
        ("S22-07 aug-cc-pVDZ", 49, 468, 536, 1621),
    ] {
        let shape = CsOpmp3Shape { no, nv, nbas, naux };
        let old = in_core_mp3_peaks::mp3_peak_bytes(naux, nbas, no, nv);
        let peak = |b| cs_mp3_plan(shape, b, auto.0, auto.1).1.peak_bytes();
        let (floor, ample) = (peak(0), peak(usize::MAX));
        eprintln!(
            "{name} closed MP3: in core {:.2} GB; floor {:.3}, one panel per store {:.2}",
            gb(old),
            gb(floor),
            gb(ample)
        );
        assert!(floor * 100 < old && ample < old);
        let dims = UMp3Dims {
            no_a: no,
            no_b: no - 1,
            nv_a: nv,
            nv_b: nv + 1,
            nbas,
            naux,
            frozen_core: 0,
        };
        let old = in_core_mp3_peaks::u_mp3_peak_bytes(&dims, false);
        for output in [Output::Energies, Output::W] {
            let peak = |b| {
                u_mp3_plan(dims, UMp3EriKind::Ri, output, b, auto)
                    .1
                    .peak_bytes()
            };
            let (floor, same) = (peak(0), peak(old));
            eprintln!(
                "{name} doublet {output:?}: in core {:.2} GB; floor {:.3}, at that budget {:.2}",
                gb(old),
                gb(floor),
                gb(same)
            );
            assert!(floor * 10 < old && same <= old);
        }
    }
}
