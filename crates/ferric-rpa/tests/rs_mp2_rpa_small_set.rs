//! `RsMp2RpaConfig::lr_aux_threshold`: the long-range numbers of `LrRings` in the part of the fitting set the long-range interaction needs.
//!
//! # What is claimed
//!
//! - The functions kept and the errors are those of an independent
//!   implementation (numpy on ferric's integrals, own quadrature): butane,
//!   def2-SVP with def2-svp-rifit, frozen core, erf 0.673 1/Å.
//! - As the threshold vanishes the erf energies become those of the full set,
//!   to 1e-10 Ha. The terf ones become those of the erf fit in the full set,
//!   as the square root of the threshold. That fit is not the Coulomb fit minus
//!   the terfc fit of a run without the setting: the two differ by the
//!   incompleteness of the set.
//! - The Coulomb and short-range numbers do not move by a bit.
//! - Rotating the molecule changes no energy by more than 1e-10 Ha.
//! - Along a fine path of a stretched bond the set stays the same and its error
//!   moves without a step: no choice in it reads the geometry.
//! - Nothing steps where an eigenvalue of the set's metric passes the threshold
//!   of a linear dependence: such modes fade out.
//! - The energies are the same bits with the tensors in memory, on disk and
//!   recomputed.
//! - An element that keeps no function beside one that does is served.
//! - An open-shell run on a closed-shell reference gives the closed-shell
//!   energies.
//! - A scan gives every point the set and the numbers of a run of its own.
//! - No budget that admits a run without the setting refuses it with it.
//! - `MixedRings` and unusable thresholds are refused by name.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::units::{ANGSTROM_TO_BOHR, BOHR_INV_PER_ANG_INV};
use ferric_integrals::capability::{spherical_aux_only, SPHERICAL_AUX_ONLY};
use ferric_integrals::long_range_aux::long_range_auxiliary;
use ferric_integrals::operator::Operator;
use ferric_integrals::three_index_source::AO_SPILL_LABEL;
use ferric_mo::omega_ri::RiFit;
use ferric_rpa::rs_mp2_rpa::{
    open_scan_plan, rs_mp2_lr_rpa_erf_terf_scan_on, rs_mp2_lr_rpa_on, rs_mp2_lr_rpa_r0_scan_on,
    scan_charge_for, Attenuator, ErfTerfGrid, RingSelection, RsMp2RpaConfig, RsMp2RpaFormulation,
    RsMp2RpaResult,
};
use ferric_rpa::run_pdep_rpa_fitted;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::uhf::solve_uhf;
use ferric_scf::{PreparedSystem, ScfResult};
use ferric_tensors::store::{StoragePolicy, Tier};
use ferric_testkit::paths::use_terf_tables;
use ferric_testkit::tiers::{assert_tiers_agree, placed_under, policy_lock, Moves};

const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
const HI: &str = "2\nHI\nI 0.0 0.0 0.0\nH 0.0 0.0 1.609\n";
/// [`WATER`] turned by an arbitrary rotation and moved, set by [`turned`].
const AXES: [[f64; 3]; 3] = [[0.36, 0.48, -0.80], [-0.80, 0.60, 0.00], [0.48, 0.64, 0.60]];
const FORMS: [Attenuator; 2] = [Attenuator::Erf, Attenuator::Terf];

struct Case {
    sys: PreparedSystem,
    scf: ScfResult,
    aux: basis::BasisSet,
}

fn case_of(mol: Molecule, open: bool) -> Case {
    case_in("def2-svp", mol, open, 1e-10)
}

fn case_in(orbital: &str, mol: Molecule, open: bool, density_conv: f64) -> Case {
    let sys = PreparedSystem::new(mol, &basis::bundled(orbital).unwrap()).unwrap();
    let bounds = SchwarzBounds::compute(Operator::coulomb(), sys.basis()).unwrap();
    let cfg = RhfConfig::default()
        .with_max_iter(400)
        .with_energy_conv(0.1 * density_conv)
        .with_density_conv(density_conv);
    let ctx = ParallelContext::default();
    let scf = if open {
        solve_uhf(&ctx, sys.mol(), sys.basis(), &bounds, &cfg)
    } else {
        let (mol, obs) = (sys.mol(), sys.basis());
        solve_rhf(&ctx, mol, obs, Operator::coulomb(), &bounds, &cfg)
    }
    .unwrap();
    assert!(scf.converged);
    let aux = basis::bundled(&format!("{orbital}-rifit")).unwrap();
    Case { sys, scf, aux }
}

fn water() -> Case {
    case_of(Molecule::parse_xyz(WATER, 0, 1).unwrap(), false)
}

fn turned() -> Case {
    let mut mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    for a in &mut mol.atoms {
        let r = [a.x, a.y, a.zpos];
        let at = |k: usize| (0..3).map(|j| AXES[k][j] * r[j]).sum::<f64>();
        (a.x, a.y, a.zpos) = (at(0) + 0.3, at(1) - 1.1, at(2) + 2.0);
    }
    case_of(mol, false)
}

fn cfg(attenuator: Attenuator, threshold: Option<f64>) -> RsMp2RpaConfig {
    use_terf_tables();
    RsMp2RpaConfig {
        attenuator,
        omega: 0.673 * BOHR_INV_PER_ANG_INV,
        r0: 0.73 * ANGSTROM_TO_BOHR,
        lr_aux_threshold: threshold,
        ..Default::default()
    }
}

impl Case {
    fn run(&self, cfg: &RsMp2RpaConfig) -> RsMp2RpaResult {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        rs_mp2_lr_rpa_on(&aux, &self.scf, cfg).unwrap()
    }

    fn error(&self, cfg: &RsMp2RpaConfig) -> String {
        let aux = self.sys.prepare_aux(&self.aux).unwrap();
        let r = rs_mp2_lr_rpa_on(&aux, &self.scf, cfg);
        r.unwrap_err().to_string()
    }
}

fn ring(r: &RsMp2RpaResult) -> f64 {
    r.e_drpa_lr.unwrap()
}

fn delta(r: &RsMp2RpaResult) -> f64 {
    ring(r) - r.e_dmp2_lr
}

fn close(what: &str, a: f64, b: f64, tol: f64) {
    println!("{what}: {a:.14} {b:.14} {:.1e}", a - b);
    assert!((a - b).abs() < tol, "{what}: {a} against {b}");
}

/// Reference: errors in µEh of the dRPA and of delta against the full set for
/// C4H10, def2-SVP with def2-svp-rifit, frozen core, erf 0.673 Å⁻¹ and terf
/// 0.73 Å, from a numpy code of the same formulas (terf fitted in the erf metric).
#[test]
fn errors_and_sizes_are_those_of_the_reference() {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../testdata/molecules/alkane_4.xyz"
    );
    let c = case_of(Molecule::load_xyz(p).unwrap(), false);
    let erf = (Attenuator::Erf, (-0.020416, 0.002059));
    let erf_errors = [
        (3e-2, 4 * 9 + 10 * 4, 48.24, -4.88),
        (1e-2, 4 * 10 + 10 * 5, 13.29, -1.15),
        (3e-3, 4 * 18 + 10 * 10, 0.19, -0.01),
    ];
    let terf = (Attenuator::Terf, (-0.015608, 0.001492));
    let terf_errors = [
        (3e-2, 152, -16.12, 2.31),
        (1e-2, 200, 0.31, 0.08),
        (3e-3, 230, -0.62, 0.10),
    ];
    for ((form, (e_ring, e_delta)), errors) in [(erf, erf_errors), (terf, terf_errors)] {
        let frozen = |t| RsMp2RpaConfig {
            frozen_core: 4,
            ..cfg(form, t)
        };
        let full = c.run(&frozen(None));
        assert!(full.lr_aux.is_none());
        // The quadratures differ (20 points here), so the full numbers agree to
        // the 1e-6 Ha the reference is quoted to.
        close("full dRPA", ring(&full), e_ring, 1e-6);
        close("full delta", delta(&full), e_delta, 1e-6);
        for (threshold, functions, d_ring, d_delta) in errors {
            let r = c.run(&frozen(Some(threshold)));
            let stats = r.lr_aux.unwrap();
            assert_eq!(stats.functions, functions);
            assert_eq!(stats.threshold, threshold);
            assert!(stats.functions_full > functions);
            let (ring_error, delta_error) = (ring(&r) - ring(&full), delta(&r) - delta(&full));
            close("dRPA error", 1e6 * ring_error, d_ring, 0.02);
            close("delta error", 1e6 * delta_error, d_delta, 0.02);
            // The rest of the energy is that of the full set, bit for bit.
            assert_eq!(r.e_mp2_full.to_bits(), full.e_mp2_full.to_bits());
            assert_eq!(r.e_sr_mp2.to_bits(), full.e_sr_mp2.to_bits());
            close("e_corr", r.e_corr, r.e_mp2_full + delta(&r), 1e-13);
        }
    }
}

/// With erf the integrals are a projection onto the kept functions, and the kept
/// functions of a lower threshold contain those of a higher one. So the dRPA falls
/// with the threshold, to that of the full set.
fn falls_to_the_full_set(c: &Case) {
    let full = c.run(&cfg(Attenuator::Erf, None));
    let runs = [3e-1, 1e-2, 1e-4, 1e-12].map(|t| c.run(&cfg(Attenuator::Erf, Some(t))));
    for pair in runs.windows(2) {
        let [a, b] = [&pair[0], &pair[1]].map(|r| r.lr_aux.unwrap().functions);
        assert!(a < b, "{a} and {b} functions");
        assert!(ring(&pair[0]) > ring(&pair[1]), "a larger set binds more");
        assert_eq!(pair[0].e_mp2_full.to_bits(), full.e_mp2_full.to_bits());
    }
    let [_, small, _, last] = &runs;
    assert!(small.lr_aux.unwrap().functions < small.lr_aux.unwrap().functions_full);
    close("dRPA", ring(last), ring(&full), 1e-10);
    close("total", last.total_energy, full.total_energy, 1e-10);
    // terf has another fit; its error is linear in the same residuals.
    let terf = |t| c.run(&cfg(Attenuator::Terf, Some(t)));
    let (whole, got) = (terf(1e-12), terf(1e-4));
    close("terf dRPA", ring(&got), ring(&whole), 1e-3 * 1e-4f64.sqrt());
}

fn kept(c: &Case) -> usize {
    let r = c.run(&cfg(Attenuator::Erf, Some(1e-2)));
    r.lr_aux.unwrap().functions
}

#[test]
fn a_ghost_atom_keeps_the_functions_of_its_element() {
    let ghost = format!("4{}@He 0.0 0.0 3.0\n", &WATER[1..]);
    let c = case_of(Molecule::parse_xyz(&ghost, 0, 1).unwrap(), false);
    let helium = Molecule::parse_xyz("1\nhelium\nHe 0.0 0.0 0.0\n", 0, 1).unwrap();
    assert_eq!(kept(&c), kept(&water()) + kept(&case_of(helium, false)));
    falls_to_the_full_set(&c);
}

#[test]
fn an_element_with_a_core_potential() {
    let c = case_of(Molecule::parse_xyz(HI, 0, 1).unwrap(), false);
    assert!(c.sys.mol().nelec() < 54, "iodine has a core potential");
    falls_to_the_full_set(&c);
}

#[test]
fn a_generated_set() {
    let mut c = water();
    let orbital = basis::bundled("def2-svp").unwrap();
    c.aux = basis::acd::generate(&orbital, &[1, 8], basis::acd::Kind::Accd, 1e-5, 6).unwrap();
    falls_to_the_full_set(&c);
}

#[test]
fn a_cartesian_set() {
    let mut c = water();
    let shells = c.aux.shells.values_mut().flatten();
    shells.filter(|s| s.l > 1).for_each(|s| s.pure = false);
    if spherical_aux_only() {
        let Err(e) = c.sys.prepare_aux(&c.aux) else {
            panic!("a set this libint2 cannot run was accepted");
        };
        assert!(e.to_string().contains(SPHERICAL_AUX_ONLY), "{e}");
        return;
    }
    falls_to_the_full_set(&c);
}

#[test]
fn a_vanishing_threshold_gives_the_full_set() {
    let c = water();
    let full = c.run(&cfg(Attenuator::Erf, None));
    let r = c.run(&cfg(Attenuator::Erf, Some(1e-12)));
    close("dRPA", ring(&r), ring(&full), 1e-10);
    close("dMP2", r.e_dmp2_lr, full.e_dmp2_lr, 1e-10);
    close("MP2[lr]", r.e_lr_mp2, full.e_lr_mp2, 1e-10);
    // terf: linear in the residuals, whose norm is at most the square root of
    // the threshold, and equal to the other fit as far as the set is complete.
    let run = |t| c.run(&cfg(Attenuator::Terf, Some(t)));
    let whole = run(1e-13);
    let kept = whole.lr_aux.unwrap();
    assert_eq!(kept.functions, kept.functions_full);
    for t in [1e-4, 1e-6, 1e-8, 1e-10] {
        let r = run(t);
        assert!(r.lr_aux.unwrap().functions < kept.functions);
        close("terf dRPA", ring(&r), ring(&whole), 1e-3 * t.sqrt());
        close("terf delta", delta(&r), delta(&whole), 1e-4 * t.sqrt());
    }
    let full = c.run(&cfg(Attenuator::Terf, None));
    close("terf dRPA, two fits", ring(&whole), ring(&full), 2e-7);
    close("terf delta, two fits", delta(&whole), delta(&full), 1e-8);
}

#[test]
fn rotating_the_molecule_changes_nothing() {
    let (a, b) = (water(), turned());
    for form in FORMS {
        for threshold in [3e-2, 1e-2] {
            let c = cfg(form, Some(threshold));
            let (a, b) = (a.run(&c), b.run(&c));
            assert_eq!(a.lr_aux, b.lr_aux);
            close("dRPA", ring(&a), ring(&b), 1e-10);
            close("delta", delta(&a), delta(&b), 1e-10);
            close("total", a.total_energy, b.total_energy, 1e-10);
        }
    }
}

#[test]
fn a_path_of_geometries_has_no_step() {
    const N: usize = 9;
    const STEP: f64 = 2e-3;
    let cases: Vec<Case> = (0..N)
        .map(|k| {
            let mut mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
            mol.atoms[1].y += STEP * k as f64;
            case_of(mol, false)
        })
        .collect();
    for form in FORMS {
        let runs: Vec<_> = cases
            .iter()
            .map(|c| (c.run(&cfg(form, Some(1e-2))), c.run(&cfg(form, None))))
            .collect();
        let kept = |r: &RsMp2RpaResult| r.lr_aux.unwrap().functions;
        assert!(runs.iter().all(|(r, _)| kept(r) == kept(&runs[0].0)));
        for (what, of) in [("dRPA", ring as fn(&_) -> f64), ("delta", delta)] {
            let error: Vec<f64> = runs.iter().map(|(r, full)| of(r) - of(full)).collect();
            // A smooth curve leaves third differences of the order STEP^3; a
            // step leaves its own size.
            let third = |e: &[f64]| (e[3] - 3.0 * e[2] + 3.0 * e[1] - e[0]).abs();
            let rough = error.windows(4).map(third).fold(0.0, f64::max);
            println!(
                "{form:?} {what}: error {:.2e}, roughness {rough:.1e}",
                error[0]
            );
            assert!(rough < 1e-10, "{form:?} {what}: {error:?}");
        }
    }
}

/// Eight H2 1 Å apart in aug-cc-pVDZ at fixed orbitals, with omega moved instead
/// of the atoms: at 0.2134 1/Å two eigenvalues of the metric of the 64 kept
/// functions pass 1e-10. Dropped there at once they step the terf dRPA by
/// 1.7e-10 Ha. The erf one steps by 2e-12 Ha, too
/// little for this scan; [`the_erf_fit_fades`] checks its fit.
#[test]
fn a_metric_eigenvalue_that_vanishes_leaves_no_step() {
    let mut xyz = String::from("16\nchain\n");
    for k in 0..8 {
        xyz += &format!("H 0.0 0.0 {k}.0\nH 0.74 0.0 {k}.0\n");
    }
    let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
    let c = case_in("aug-cc-pvdz", mol, false, 1e-7);
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    let r0s: Vec<f64> = (0..7)
        .map(|k| (0.21311 + 1e-4 * f64::from(k)) * BOHR_INV_PER_ANG_INV)
        .map(|omega| 1.0 / (omega * 2f64.sqrt()))
        .collect();
    let forms = [RsMp2RpaFormulation::LrRings];
    let at = cfg(Attenuator::Terf, Some(1e-2));
    let runs = rs_mp2_lr_rpa_r0_scan_on(&aux, &c.scf, &at, &r0s, &forms).unwrap();
    assert!(runs.iter().all(|r| r.lr_aux.unwrap().functions == 64));
    let e: Vec<f64> = runs.iter().map(ring).collect();
    let third = |e: &[f64]| (e[3] - 3.0 * e[2] + 3.0 * e[1] - e[0]).abs();
    let rough = e.windows(4).map(third).fold(0.0, f64::max);
    println!("chain dRPA {:.3e}, roughness {rough:.1e}", e[0]);
    assert!(rough < 2e-11, "{e:?}");
}

/// HI in a set whose erf metric has near-null modes: the long-range
/// dRPA is the one fitted with [`RiFit::Faded`], not the one with a hard limit.
#[test]
fn the_erf_fit_fades() {
    let c = case_of(Molecule::parse_xyz(HI, 0, 1).unwrap(), false);
    let at = cfg(Attenuator::Erf, Some(1e-12));
    let got = c.run(&at);
    let (mol, obs, op) = (c.sys.mol(), c.sys.basis(), Operator::erf(at.omega));
    let kept = long_range_auxiliary(&c.aux, &[53, 1], op, 1e-12).unwrap();
    let aux = c.sys.prepare_aux(&kept).unwrap();
    let of = |fit| {
        run_pdep_rpa_fitted(mol, obs, aux.basis(), op, &c.scf, &at.drpa, &fit)
            .unwrap()
            .e_rpa
    };
    close("dRPA", ring(&got), of(RiFit::Faded), 1e-12);
    let hard = (ring(&got) - of(RiFit::Coulomb)).abs();
    println!("against a hard limit: {hard:.1e}");
    assert!(hard > 1e-11);
}

/// Closed shell: the three-index integrals leave memory. Open shell: both
/// spins' factors too, those of either sign for terf.
#[test]
fn memory_disk_and_recompute_give_the_same_bits() {
    let mol = || Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let ao: Moves<'static> = (AO_SPILL_LABEL, Tier::Disk);
    let factors: Moves<'static> = (ferric_rpa::u_b_ov_store::U_B_OV_LABEL, Tier::Recompute);
    for (open, moves) in [(false, vec![ao]), (true, vec![ao, factors])] {
        let c = case_of(mol(), open);
        for form in FORMS {
            let e = assert_tiers_agree(&format!("open {open}, {form:?}"), &moves, || {
                let r = c.run(&cfg(form, Some(1e-2)));
                vec![ring(&r), r.e_dmp2_lr, r.e_lr_mp2, r.total_energy]
            });
            assert!(e[0] < 0.0);
            // The three stages use the same labels, so count: one AO source per
            // stage (Coulomb, short range, long range), and per stage both
            // spins' factors, twice for the two signs of the terf long range.
            let _g = policy_lock();
            let spins = if open { 2 } else { 0 };
            let signs = if form == Attenuator::Terf { 2 } else { 1 };
            let want = [3, spins * (2 + signs)];
            for policy in [StoragePolicy::Disk, StoragePolicy::Recompute] {
                let (_, placed) = placed_under(policy, || c.run(&cfg(form, Some(1e-2))));
                let count = |label| placed.iter().filter(|s| s.what.contains(label)).count();
                let got = [ao.0, factors.0].map(count);
                assert_eq!(got, want, "open {open}, {form:?}, {policy:?}: {placed:?}");
            }
        }
    }
}

/// LiH with a soft split and a loose threshold: lithium keeps one function,
/// hydrogen none. The run is that of the one function; only a threshold that
/// leaves every element empty is refused.
#[test]
fn an_element_may_keep_nothing_beside_one_that_does() {
    let mol = Molecule::parse_xyz("2\nLiH\nLi 0.0 0.0 0.0\nH 0.0 0.0 1.6\n", 0, 1).unwrap();
    let c = case_of(mol, false);
    let soft = |t| RsMp2RpaConfig {
        omega: 0.1,
        ..cfg(Attenuator::Erf, t)
    };
    let set = |t| long_range_auxiliary(&c.aux, &[3, 1], Operator::erf(0.1), t);
    let kept = set(0.3).unwrap();
    assert_eq!(kept.for_element(1).unwrap(), []);
    let full = c.run(&soft(None));
    let [loose, tight] = [0.3, 1e-4].map(|t| c.run(&soft(Some(t))));
    assert_eq!(loose.lr_aux.unwrap().functions, 1);
    assert!(0.0 > ring(&loose) && ring(&loose) > ring(&tight));
    close("dRPA", ring(&tight), ring(&full), 1e-7);
    assert!(c.error(&soft(Some(0.99))).contains("keeps no function"));
}

#[test]
fn an_open_shell_run_gives_the_closed_shell_energies() {
    let (r, u) = (
        water(),
        case_of(Molecule::parse_xyz(WATER, 0, 1).unwrap(), true),
    );
    for form in FORMS {
        let c = RsMp2RpaConfig {
            frozen_core: 1,
            ..cfg(form, Some(1e-2))
        };
        // The dense factors of a dRPA that needs the static eigenbasis; terf
        // has no such dRPA, and takes them for its second order only.
        let mut dense = c.clone();
        dense.drpa.trunc_thresh = 1e-14;
        let want = r.run(&c);
        let mut routes = vec![c];
        if form == Attenuator::Erf {
            routes.push(dense);
        }
        for c in routes {
            let got = u.run(&c);
            assert_eq!(got.lr_aux, want.lr_aux);
            close("dRPA", ring(&got), ring(&want), 1e-9);
            close("dMP2", got.e_dmp2_lr, want.e_dmp2_lr, 1e-9);
            close("MP2[lr]", got.e_lr_mp2, want.e_lr_mp2, 1e-9);
            close("total", got.total_energy, want.total_energy, 1e-9);
        }
    }
}

/// The numbers of `t` without the wall times of its stages, which no two runs share.
fn untimed(t: ferric_rpa::RangeTerms) -> ferric_rpa::RangeTerms {
    ferric_rpa::RangeTerms {
        ring_seconds: 0.0,
        setup_seconds: 0.0,
        ..t
    }
}

#[test]
fn every_point_of_a_scan_is_a_run_of_its_own() {
    let c = water();
    let aux = c.sys.prepare_aux(&c.aux).unwrap();
    let both = |t| RsMp2RpaConfig {
        rings: RingSelection::All,
        ..cfg(Attenuator::Terf, t)
    };
    let omegas = [0.3, 0.8];
    let r0s = [1.2, 2.4];
    let grid = ErfTerfGrid {
        omegas: &omegas,
        r0s: &r0s,
    };
    let scan = |t| {
        let forms = [RsMp2RpaFormulation::LrRings];
        rs_mp2_lr_rpa_erf_terf_scan_on(&aux, &c.scf, &both(t), grid, &forms).unwrap()
    };
    let (erf, terf) = scan(Some(1e-2));
    let (full_erf, full_terf) = scan(None);
    let mut sizes = Vec::new();
    for (k, r) in erf.iter().chain(&terf).enumerate() {
        let mut one = both(Some(1e-2));
        if k < 2 {
            one.attenuator = Attenuator::Erf;
            one.omega = omegas[k];
        } else {
            one.r0 = r0s[k - 2];
        }
        let own = c.run(&one);
        assert_eq!(r.lr_aux, own.lr_aux);
        for (a, b) in [
            (r.total_energy, own.total_energy),
            (ring(r), ring(&own)),
            (r.full.ring.unwrap(), own.full.ring.unwrap()),
            (r.sr.ring.unwrap(), own.sr.ring.unwrap()),
        ] {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let full = full_erf.iter().chain(&full_terf).nth(k).unwrap();
        assert_eq!(untimed(r.sr), untimed(full.sr));
        assert_eq!(untimed(r.full), untimed(full.full));
        sizes.push(r.lr_aux.unwrap().functions);
    }
    // The set follows the operator: a sharper one needs more functions.
    assert!(sizes[0] < sizes[1] && sizes[3] < sizes[2], "{sizes:?}");
}

/// The least budget of the run without the setting admits the run with it, and
/// the energies do not depend on the budget.
#[test]
fn no_budget_is_refused_because_of_the_setting() {
    let _tiers_as_planned = policy_lock();
    const AMPLE: usize = 1 << 34;
    // The least budget `admitted` takes, to 64 bytes, not above `yes`.
    let least = |admitted: &dyn Fn(usize) -> bool, mut yes: usize| {
        assert!(admitted(yes));
        let mut no = 0;
        while yes - no > 64 {
            let b = (no + yes) / 2;
            if admitted(b) {
                yes = b;
            } else {
                no = b;
            }
        }
        yes
    };
    for open in [false, true] {
        let c = case_of(Molecule::parse_xyz(WATER, 0, 1).unwrap(), open);
        let aux = c.sys.prepare_aux(&c.aux).unwrap();
        let (mol, obs) = (c.sys.mol(), c.sys.basis());
        for form in FORMS {
            let at = |b: usize, t| {
                let mut c = cfg(form, t);
                c.drpa.memory_budget_bytes = Some(b);
                c
            };
            // The plan of an open shell does not read the setting, so there the
            // run itself is asked.
            let admitted = |b: usize, t| {
                if open {
                    rs_mp2_lr_rpa_on(&aux, &c.scf, &at(b, t)).is_ok()
                } else {
                    let (_, charge) = scan_charge_for(mol, obs, aux.basis(), &at(b, t)).unwrap();
                    charge.total <= b
                }
            };
            let planned = |b: usize| open_scan_plan(mol, obs, aux.basis(), &at(b, None)).is_ok();
            let start = if open { least(&planned, AMPLE) } else { AMPLE };
            let least_full = least(&|b| admitted(b, None), start);
            let small = least(&|b| admitted(b, Some(1e-2)), least_full);
            println!("open {open} {form:?}: least budget {least_full}, with the setting {small}");
            assert!(small <= least_full);
            for t in [1e-2, 1e-12] {
                let r = c.run(&at(least_full, Some(t)));
                let want = c.run(&at(AMPLE, Some(t)));
                close("total", r.total_energy, want.total_energy, 1e-10);
            }
        }
    }
}

#[test]
fn what_the_setting_does_not_serve_is_refused_by_name() {
    let c = water();
    let coupled = RsMp2RpaConfig {
        formulation: RsMp2RpaFormulation::MixedRings,
        ..cfg(Attenuator::Erf, Some(1e-2))
    };
    let e = c.error(&coupled);
    assert!(
        e.contains("lr_aux_threshold") && e.contains("mixed-rings"),
        "{e}"
    );
    for t in [0.0, 1.0, -1.0, f64::NAN] {
        let e = c.error(&cfg(Attenuator::Erf, Some(t)));
        assert!(e.contains("lr_aux_threshold"), "{t}: {e}");
    }
}
