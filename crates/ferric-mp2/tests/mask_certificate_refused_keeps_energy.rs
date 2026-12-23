//! A memory pool that admits the local MP2 solve but not the optional mask
//! certificate after it: the run returns the finished energy, bit for bit, and
//! says why the certificate is missing.
//!
//! The pool is halfway between the two measured peaks, the run without the
//! certificate and the run with it, on water in cc-pVDZ. The near-set threshold
//! is 0, so the certificate and not the solve sets the larger peak.
//!
//! Keep this file to ONE test: the global pool is per process.

use ferric_core::basis;
use ferric_core::memory::pool::{clear_global, install_global, MemoryPool};
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::lmp2_amplitude::{
    amplitude_lmp2_from_basis, assemble_basis, build_vvhv, AmplitudeLmp2Config, AmplitudeLmp2Result,
};
use ferric_mp2::lmp2_certificate::{CertValue, Lmp2Certificate, SystemShape};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

#[test]
fn a_certificate_that_does_not_fit_keeps_the_energy() {
    clear_global();
    let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
    let obs_bs = basis::bundled("cc-pvdz").unwrap();
    let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
    let aux = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &RhfConfig::default()).unwrap();
    let vvhv = build_vvhv(&mol, &obs, &obs_bs, &rhf).unwrap();
    let cfg = |mask_certificate: bool| AmplitudeLmp2Config {
        eps: 1e-4,
        frozen_core: 0,
        mask_certificate,
        mask_certificate_tau: Some(0.0),
        ..AmplitudeLmp2Config::strict_cg()
    };
    let lb = assemble_basis(&mol, &obs, &aux, op, &rhf, &cfg(true), &vvhv).unwrap();
    // one worker, so the peaks do not depend on which pairs run together
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let run = |certificate: bool, capacity: usize| {
        let pool = MemoryPool::with_capacity_bytes(capacity);
        install_global(pool.clone());
        let r: Result<AmplitudeLmp2Result, FerricError> = one.install(|| {
            let t0 = std::time::Instant::now();
            let cfg = cfg(certificate);
            amplitude_lmp2_from_basis((&mol, &obs, &aux), op, &rhf, (&cfg, &vvhv), &lb, t0)
        });
        clear_global();
        assert_eq!(pool.outstanding_bytes(), 0);
        (r.unwrap(), pool.peak_bytes())
    };

    const AMPLE: usize = 64_000_000_000;
    let (_, solve_peak) = run(false, AMPLE);
    let (full, certificate_peak) = run(true, AMPLE);
    assert!(full.mask_certificate.is_some() && full.mask_certificate_not_computed.is_none());
    assert!(
        solve_peak < certificate_peak,
        "{solve_peak} < {certificate_peak}: no pool lies between the two"
    );

    let (kept, _) = run(true, (solve_peak + certificate_peak) / 2);
    assert_eq!(kept.e_corr.to_bits(), full.e_corr.to_bits());
    assert_eq!(kept.e_total.to_bits(), full.e_total.to_bits());
    assert!(kept.mask_certificate.is_none());
    let why = kept.mask_certificate_not_computed.clone().expect("reason");
    for part in ["not computed: ", "mask certificate", " needs ", " is free"] {
        assert!(why.contains(part), "{part:?}: {why}");
    }
    assert!(!why.contains('\n'), "{why}");

    // the run log and Python serialize these fields; the grade block warns too
    let shape = SystemShape::new(&mol, &obs_bs);
    let cert = Lmp2Certificate::new(&cfg(true), None, &kept, &shape, &op);
    let field = |key: &str| {
        let hit = cert.fields().into_iter().find(|(k, _)| *k == key);
        hit.unwrap_or_else(|| panic!("no field {key}")).1
    };
    assert!(matches!(field("mask_certificate"), CertValue::Null));
    assert!(matches!(field("mask_certificate_not_computed"), CertValue::Str(s) if s == why));
    let unified = format!("{:?}", cert.certificate());
    assert!(unified.contains("not computed: "), "{unified}");
}
