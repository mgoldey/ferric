//! The shared early memory check of the local methods
//! (`ferric_mp2::local_memory::local_memory_check`), per method on its real
//! driver: a budget one byte under the reported minimum is refused by the
//! early check (before the localization and the integrals), and a run at
//! EXACTLY the reported minimum is admitted and completes with the energy of
//! an unbudgeted run. The second half is what makes the check "never
//! stricter than the run": every later gate of the run admits it at that
//! budget.
//!
//! HOW THIS FAILS IF BROKEN: a charge above what the run allocates (or a
//! later gate stricter than it) fails the at-minimum run; a missing entry
//! check lets the one-byte-short run reach the localization, so the error
//! (if any) is not the early check's.
//!
//! Water/6-31G with cc-pVDZ-RI, frozen core 1: a few seconds per method.

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::operator::Operator;
use ferric_mp2::drpa_amplitude::{amplitude_drpa, AmplitudeDrpaConfig, LocalDrpaMemory};
use ferric_mp2::lmp2_amplitude::{amplitude_lmp2, AmplitudeLmp2Config, LocalMp2Memory};
use ferric_mp2::lmp2_direct::{amplitude_lmp2_direct, DirectConfig};
use ferric_mp2::local_memory::{local_memory_minimum, LocalMemoryModel, LocalShapes};
use ferric_mp2::local_operators::{LocalEps, LocalOperatorSession, DRPA_DIIS_SUBSPACE};
use ferric_mp2::local_opmp3::{local_opmp3_on, LocalOpmp3Memory};
use ferric_mp2::opmp3_driver::{opmp3_scf, Opmp3Config, Opmp3RefKind};
use ferric_scf::{PreparedSystem, ScfResult};

const FC: usize = 1;
const EARLY: &str = "refused before the localization and the integrals";

struct Setup {
    sys: PreparedSystem,
    aux: basis::BasisSet,
    rhf: ScfResult,
}

fn water_631g() -> Setup {
    let mol = Molecule::load_xyz(&format!(
        "{}/../../testdata/molecules/water.xyz",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let sys = PreparedSystem::new(mol, &basis::bundled("6-31g").unwrap()).unwrap();
    let rhf = opmp3_scf(&sys, &Opmp3Config::new(Opmp3RefKind::Hf)).unwrap();
    Setup {
        sys,
        aux: basis::bundled("cc-pvdz-ri").unwrap(),
        rhf,
    }
}

impl Setup {
    fn shapes(&self) -> LocalShapes {
        let naux = self.sys.prepare_aux(&self.aux).unwrap().basis().nbasis();
        LocalShapes::of_reference(self.sys.mol(), &self.rhf, naux, FC).unwrap()
    }

    fn minimum(&self, model: &dyn LocalMemoryModel) -> usize {
        local_memory_minimum("t", model, &self.shapes())
    }
}

/// The run one byte under the minimum is refused by the early check; the run
/// at the minimum is admitted and reproduces the unbudgeted energy.
fn assert_minimum_is_exact(
    what: &str,
    min: usize,
    run: impl Fn(Option<usize>) -> Result<f64, FerricError>,
) {
    let free = run(None).unwrap_or_else(|e| panic!("{what} unbudgeted: {e}"));
    let at = run(Some(min)).unwrap_or_else(|e| panic!("{what} at its minimum {min} B: {e}"));
    assert!((at - free).abs() < 1e-10, "{what}: {at} vs {free}");
    let msg = run(Some(min - 1))
        .map(|e| panic!("{what} one byte under its minimum ran: {e}"))
        .unwrap_err()
        .to_string();
    assert!(
        msg.contains(EARLY) && msg.contains(&format!("({min} bytes)")),
        "{what}: not the early check's refusal: {msg}"
    );
}

#[test]
fn the_pre_scf_shapes_bound_the_reference_shapes() {
    let su = water_631g();
    let s = su.shapes();
    let pre = LocalShapes::pre_scf(su.sys.mol(), su.sys.basis().nbasis(), s.naux, FC).unwrap();
    assert_eq!(pre, s, "no linear dependence here: the two must agree");
}

#[test]
fn local_mp2_runs_at_its_minimum_and_not_below() {
    let su = water_631g();
    let (sys, aux) = (&su.sys, su.sys.prepare_aux(&su.aux).unwrap());
    for eps in [1e-4, 0.0] {
        let cfg = |b| AmplitudeLmp2Config::production(eps, FC, b);
        let min = su.minimum(&LocalMp2Memory::in_core(&cfg(None)));
        assert_minimum_is_exact(&format!("local MP2 eps={eps}"), min, |b| {
            let (mol, obs, set, df) = (sys.mol(), sys.basis(), sys.basis_set(), aux.basis());
            amplitude_lmp2(mol, obs, set, df, Operator::coulomb(), &su.rhf, &cfg(b))
                .map(|r| r.e_corr)
        });
    }
}

/// The integral-direct route shares only the localized spaces: its minimum
/// passes the early check, and the run's own post-map gate (which sizes the
/// strips and pair blocks) is what refuses at that budget.
#[test]
fn integral_direct_local_mp2_passes_the_early_check_at_its_minimum() {
    let su = water_631g();
    let (sys, aux) = (&su.sys, su.sys.prepare_aux(&su.aux).unwrap());
    let eps = 1e-4;
    let min = su.minimum(&LocalMp2Memory::direct(eps));
    let run = |b| {
        let cfg = AmplitudeLmp2Config::production(eps, FC, b);
        let (mol, obs, set, df) = (sys.mol(), sys.basis(), sys.basis_set(), aux.basis());
        let dcfg = DirectConfig::production();
        amplitude_lmp2_direct(mol, obs, set, df, Operator::coulomb(), &su.rhf, &cfg, &dcfg)
    };
    let below = run(Some(min - 1)).map(drop).unwrap_err().to_string();
    assert!(below.contains(EARLY), "{below}");
    if let Err(e) = run(Some(min)) {
        let e = e.to_string();
        assert!(!e.contains(EARLY) && e.contains("lmp2_direct"), "{e}");
    }
}

#[test]
fn local_drpa_runs_at_its_minimum_and_not_below() {
    let su = water_631g();
    let (sys, aux) = (&su.sys, su.sys.prepare_aux(&su.aux).unwrap());
    for eps in [1e-3, 0.0] {
        let cfg = |b| AmplitudeDrpaConfig {
            eps,
            frozen_core: FC,
            eri3_budget_bytes: b,
            diis: Some(8),
            ..Default::default()
        };
        let min = su.minimum(&LocalDrpaMemory {
            eps,
            diis: Some(8),
            direct: None,
        });
        assert_minimum_is_exact(&format!("local dRPA eps={eps}"), min, |b| {
            let (mol, obs, set, df) = (sys.mol(), sys.basis(), sys.basis_set(), aux.basis());
            amplitude_drpa(mol, obs, set, df, Operator::coulomb(), &su.rhf, &cfg(b))
                .map(|r| r.e_corr)
        });
    }
}

/// The session behind the local range-separated MP2 + RPA.
#[test]
fn local_operator_session_runs_at_its_minimum_and_not_below() {
    let su = water_631g();
    let (sys, aux) = (&su.sys, su.sys.prepare_aux(&su.aux).unwrap());
    let eps = 0.0;
    let min = su.minimum(&LocalDrpaMemory {
        direct: None,
        eps,
        diis: Some(DRPA_DIIS_SUBSPACE),
    });
    assert_minimum_is_exact("local operator session", min, |b| {
        let system = (sys.mol(), sys.basis(), sys.basis_set(), aux.basis());
        let session =
            LocalOperatorSession::new("t", system, &su.rhf, &LocalEps::new(eps), (FC, b))?;
        let t = session.terms(Operator::erf(0.4))?;
        Ok(t.ring + t.e_mp2)
    });
}

#[test]
fn local_opmp3_runs_at_its_minimum_and_not_below() {
    let su = water_631g();
    let aux = su.sys.prepare_aux(&su.aux).unwrap();
    let local = AmplitudeLmp2Config::production(1e-4, FC, None);
    let config = |b| Opmp3Config {
        frozen_core: FC,
        memory_budget_bytes: b,
        ..Opmp3Config::new(Opmp3RefKind::Hf)
    };
    let min = su.minimum(&LocalOpmp3Memory::of(&local, &config(None)));
    assert_minimum_is_exact("local OP-MP3", min, |b| {
        local_opmp3_on(&aux, &su.rhf, &config(b), &local).map(|r| r.opmp3.e3.total())
    });
}
