//! Every route that reads a closed-shell reference's orbitals as canonical
//! refuses an SCF that stopped at its iteration limit, with the
//! `ScfConvergence` error UCCSD raises, one test per route. The converged
//! reference is the control of each (a refusal that also fired on it would
//! prove nothing).
//!
//! The DLPNO-CCSD and DLPNO-CCSD(T) modules (`dlpno_ccsd*`) are kernels with no
//! driver that takes an SCF result, so they have nothing to refuse here; their
//! only driver with one is `dlpno_linlccd_hh`.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cc --test unconverged_reference_refusals
//! ```

use ferric_cc::adc2::{adc2_singlets, Adc2Config};
use ferric_cc::adc3::{adc3_singlets, Adc3Config};
use ferric_cc::dlpno_linlccd::{dense_linlccd_hh, dlpno_linlccd_hh};
use ferric_cc::fno::{fno_reference_raw, FnoConfig, FnoCriterion};
use ferric_cc::linlccd::{linlccd, linlccd_spin_orbital, LadderVariant};
use ferric_cc::linlccd_amplitude::{
    amplitude_linlccd, amplitude_linlccd_direct, AmplitudeLinLccdConfig,
};
use ferric_cc::linlccd_exact::linlccd_exact;
use ferric_cc::CcConfig;
use ferric_core::basis::{self, BasisSet};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_direct::DirectConfig;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::ScfResult;

const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";

struct Setup {
    mol: Molecule,
    obs: PreparedBasis,
    obs_bs: BasisSet,
    dfbs: PreparedBasis,
    good: ScfResult,
    short: ScfResult,
}

fn setup() -> Setup {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs_bs = basis::bundled("sto-3g").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9);
    let good = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg).unwrap();
    assert!(good.converged);
    let short = solve_rhf(&ctx, &mol, &obs, op, &bounds, &cfg.with_max_iter(2)).unwrap();
    assert!(
        !short.converged,
        "test premise: 2 iterations do not converge"
    );
    Setup {
        mol,
        obs,
        obs_bs,
        dfbs,
        good,
        short,
    }
}

fn refused<T>(r: Result<T, FerricError>, route: &str) {
    match r {
        Err(FerricError::ScfConvergence { .. }) => {}
        Err(e) => panic!("{route}: the wrong error: {e}"),
        Ok(_) => panic!("{route}: accepted an unconverged SCF"),
    }
}

fn cc() -> CcConfig {
    CcConfig {
        max_iter: 100,
        energy_conv: 1e-10,
        ..Default::default()
    }
}

#[test]
fn closed_shell_linlccd_refuses_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    let v = LadderVariant::Hh;
    assert!(linlccd(&s.mol, &s.obs, &s.dfbs, op, &s.good, &cc(), v).is_ok());
    refused(
        linlccd(&s.mol, &s.obs, &s.dfbs, op, &s.short, &cc(), v),
        "linlccd",
    );
}

#[test]
fn spin_orbital_linlccd_and_dense_hh_refuse_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    let v = LadderVariant::Hh;
    assert!(linlccd_spin_orbital(&s.mol, &s.obs, &s.dfbs, op, &s.good, &cc(), v).is_ok());
    refused(
        linlccd_spin_orbital(&s.mol, &s.obs, &s.dfbs, op, &s.short, &cc(), v),
        "linlccd_spin_orbital",
    );
    refused(
        dense_linlccd_hh(&s.mol, &s.obs, &s.dfbs, op, &s.short, &cc()),
        "dense_linlccd_hh",
    );
}

#[test]
fn exact_linlccd_refuses_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    let v = LadderVariant::Hh;
    assert!(linlccd_exact(&s.mol, &s.obs, op, &s.good, &cc(), v).is_ok());
    refused(
        linlccd_exact(&s.mol, &s.obs, op, &s.short, &cc(), v),
        "linlccd_exact",
    );
}

#[test]
fn dlpno_linlccd_refuses_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    assert!(dlpno_linlccd_hh(&s.mol, &s.obs, &s.dfbs, op, &s.good, &cc(), 0.0, None).is_ok());
    refused(
        dlpno_linlccd_hh(&s.mol, &s.obs, &s.dfbs, op, &s.short, &cc(), 0.0, None),
        "dlpno_linlccd_hh",
    );
}

#[test]
fn amplitude_linlccd_refuses_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    let v = LadderVariant::Hh;
    let cfg = AmplitudeLinLccdConfig {
        eps: 0.0,
        ..Default::default()
    };
    assert!(amplitude_linlccd(&s.mol, &s.obs, &s.obs_bs, &s.dfbs, op, &s.good, &cfg, v).is_ok());
    refused(
        amplitude_linlccd(&s.mol, &s.obs, &s.obs_bs, &s.dfbs, op, &s.short, &cfg, v),
        "amplitude_linlccd",
    );
    refused(
        amplitude_linlccd_direct(
            &s.mol,
            &s.obs,
            &s.obs_bs,
            &s.dfbs,
            op,
            &s.short,
            &cfg,
            &DirectConfig::default(),
            v,
        ),
        "amplitude_linlccd_direct",
    );
}

#[test]
fn adc2_refuses_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    let cfg = Adc2Config::default();
    assert!(adc2_singlets(&s.mol, &s.obs, &s.dfbs, op, &s.good, 0, &cfg).is_ok());
    refused(
        adc2_singlets(&s.mol, &s.obs, &s.dfbs, op, &s.short, 0, &cfg),
        "adc2_singlets",
    );
}

#[test]
fn adc3_refuses_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    let cfg = Adc3Config::default();
    assert!(adc3_singlets(&s.mol, &s.obs, &s.dfbs, op, &s.good, 0, &cfg).is_ok());
    refused(
        adc3_singlets(&s.mol, &s.obs, &s.dfbs, op, &s.short, 0, &cfg),
        "adc3_singlets",
    );
}

#[test]
fn fno_refuses_an_unconverged_reference() {
    let s = setup();
    let op = Operator::coulomb();
    let fno = FnoConfig {
        criterion: FnoCriterion::Occupation(1e-3),
    };
    assert!(fno_reference_raw(&s.mol, &s.obs, &s.dfbs, op, &s.good, &cc(), &fno).is_ok());
    refused(
        fno_reference_raw(&s.mol, &s.obs, &s.dfbs, op, &s.short, &cc(), &fno),
        "fno_reference_raw",
    );
}
