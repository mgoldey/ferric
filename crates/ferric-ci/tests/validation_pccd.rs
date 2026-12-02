//! VALIDATION tier of `ferric_ci::pccd`: the larger comparisons.
//!
//! ```text
//! cargo test -p ferric-ci --test validation_pccd --release -- --ignored --nocapture
//! ```
//!
//! * H10/STO-3G (five pairs in ten orbitals) against exact FCI (252^2 =
//!   63504 determinants) along a stretch 0.8 .. 2.8 A: DOCI, oo-DOCI, pCCD and
//!   oo-pCCD, with each oo curve followed by continuation from the previous
//!   geometry (the RHF-start stationary points beyond ~1.5 R_e are not the
//!   lowest ones, measured in `reference/pccd`).
//! * N2/cc-pVDZ (seven pairs, 28 orbitals, all electrons correlated): the
//!   continuation curve 1.0977 .. 2.0 A converges, every point is a
//!   stationary point (`max |g|` below the bar) and the energies rise
//!   monotonically with the bond length.
//!
//! Bars are the measured maxima with headroom, as in the other validation
//! tiers; the printed table is the measurement.

mod pccd_common;

use ferric_ci::pccd::{evaluate, optimize_orbitals_from, orthonormalize, OoConfig, PairMethod};
use pccd_common::*;

#[test]
#[ignore = "validation: H10/STO-3G stretch against FCI"]
fn h10_sto3g_stretch_against_fci() {
    let cfg_p = OoConfig::default();
    let cfg_d = OoConfig {
        method: PairMethod::Doci,
        ..Default::default()
    };
    let (mut prev_p, mut prev_d): (
        Option<ferric_ci::pccd::OoResult>,
        Option<ferric_ci::pccd::OoResult>,
    ) = (None, None);
    let mut npe = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for r in [0.8, 1.0, 1.4, 1.8, 2.2, 2.8] {
        let sys = system(&h_chain(10, r), 0, "sto-3g");
        let no = sys.no;
        let fci = fci_energy_at(&sys, 1e-8);
        let doci = evaluate(&sys.ao, sys.rhf.mos_r(), no, PairMethod::Doci, None).unwrap();
        let pccd = evaluate(&sys.ao, sys.rhf.mos_r(), no, PairMethod::Pccd, None).unwrap();
        let s = ferric_integrals::oneelectron::overlap(&sys.prep);
        let start = |prev: &Option<ferric_ci::pccd::OoResult>| match prev {
            Some(p) => orthonormalize(&p.c, &s).unwrap(),
            None => sys.rhf.mos_r().clone(),
        };
        let oo_p = optimize_orbitals_from(
            &sys.ao,
            &start(&prev_p),
            no,
            &cfg_p,
            prev_p.as_ref().map(|p| &p.point.t),
        )
        .unwrap();
        let oo_d = optimize_orbitals_from(&sys.ao, &start(&prev_d), no, &cfg_d, None).unwrap();
        eprintln!(
            "   oo-pCCD: conv {} |g| {:.1e} {} its; oo-DOCI: conv {} |g| {:.1e} {} its",
            oo_p.converged,
            oo_p.grad_max,
            oo_p.iterations,
            oo_d.converged,
            oo_d.grad_max,
            oo_d.iterations
        );
        assert!(oo_p.grad_max < 1e-4 && oo_d.grad_max < 1e-4, "R={r}");
        let (ep, ed) = (oo_p.energy - fci, oo_d.energy - fci);
        eprintln!(
            "H10/STO-3G R={r}: FCI {fci:.8}  [mEh vs FCI] RHF-DOCI {:8.3}  RHF-pCCD {:8.3}  \
             oo-DOCI {:8.3}  oo-pCCD {:8.3}  ({} / {} its)",
            1e3 * (doci.energy - fci),
            1e3 * (pccd.energy - fci),
            1e3 * ed,
            1e3 * ep,
            oo_p.iterations,
            oo_d.iterations
        );
        assert!(ed > -1e-10, "oo-DOCI is variational");
        if r > 2.7 {
            // the dissociation limit is recovered to ~2.5 mEh (measured), bar 20 mEh
            assert!(ep < 0.02 && ep > -1e-3, "oo-pCCD at 2.8: {ep}");
        }
        eprintln!(
            "   oo-pCCD - oo-DOCI = {:.3} mEh",
            1e3 * (oo_p.energy - oo_d.energy)
        );
        npe.0 = npe.0.min(ep);
        npe.1 = npe.1.max(ep);
        npe.2 = npe.2.min(ed);
        npe.3 = npe.3.max(ed);
        prev_p = Some(oo_p);
        prev_d = Some(oo_d);
    }
    eprintln!(
        "H10 NPE vs FCI: oo-pCCD {:.3} mEh, oo-DOCI {:.3} mEh",
        1e3 * (npe.1 - npe.0),
        1e3 * (npe.3 - npe.2)
    );
}

#[test]
#[ignore = "validation: N2/cc-pVDZ oo-pCCD continuation"]
fn n2_ccpvdz_continuation_is_converged_and_monotone() {
    let cfg = OoConfig {
        grad_tol: 1e-6,
        ..Default::default()
    };
    let mut prev: Option<ferric_ci::pccd::OoResult> = None;
    let mut last_e = f64::NEG_INFINITY;
    for r in [1.0977, 1.3, 1.6, 2.0] {
        let sys = system(&diatomic("N", "N", r), 0, "cc-pvdz");
        let (c0, t0) = match &prev {
            Some(p) => (
                orthonormalize(&p.c, &ferric_integrals::oneelectron::overlap(&sys.prep)).unwrap(),
                Some(p.point.t.clone()),
            ),
            None => (sys.rhf.mos_r().clone(), None),
        };
        let res = optimize_orbitals_from(&sys.ao, &c0, sys.no, &cfg, t0.as_ref()).unwrap();
        eprintln!(
            "N2/cc-pVDZ R={r}: RHF {:.8} oo-pCCD {:.8} ({} its, |g| {:.1e}, max|t| {:.3})",
            sys.rhf.energy,
            res.energy,
            res.iterations,
            res.grad_max,
            res.history.last().unwrap().t_max
        );
        assert!((res.converged || res.energy_stable) && res.grad_max < 1e-5);
        assert!(
            res.energy < sys.rhf.energy,
            "pCCD must lower the RHF energy"
        );
        assert!(res.energy > last_e, "energy must rise with the bond length");
        // pair occupations of a sensible seniority-zero state
        for g in &res.point.rdm.gamma {
            assert!(*g > -0.1 && *g < 2.1, "occupation {g}");
        }
        last_e = res.energy;
        prev = Some(res);
    }
}
