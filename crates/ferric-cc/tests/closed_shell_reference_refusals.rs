//! Closed-shell CCSD, CCD, CCSD(T) and EOM-CCSD leave out every term with an
//! occupied-virtual Fock element, so (as UCCSD does) they must refuse an
//! SCF that stopped at its iteration limit and a Kohn-Sham reference, for
//! which those elements do not vanish. Closed-shell LinLCCD takes a
//! Kohn-Sham reference on purpose (wB97X-L-V) and must keep doing so.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-cc --test closed_shell_reference_refusals
//! ```

use ferric_cc::ccd::ccd;
use ferric_cc::ccsd::ccsd;
use ferric_cc::ccsd_closed_shell::ccsd_closed_shell;
use ferric_cc::ccsd_t::ccsd_t;
use ferric_cc::ccsd_t_closed_shell::ccsd_t_closed_shell;
use ferric_cc::eom_ccsd::{eom_ccsd_singlets, EomCcsdConfig};
use ferric_cc::linlccd::{linlccd, LadderVariant};
use ferric_cc::CcConfig;
use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const WATER: &str = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";

#[test]
fn closed_shell_cc_refuses_an_unconverged_or_kohn_sham_reference() {
    let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
    let obs = PreparedBasis::new(&mol, &basis::bundled("sto-3g").unwrap()).unwrap();
    let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &obs).unwrap();
    let ctx = ParallelContext::default();
    let scf_cfg = RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-11)
        .with_density_conv(1e-9);
    let cfg = CcConfig {
        max_iter: 100,
        energy_conv: 1e-10,
        ..Default::default()
    };

    // Control: the converged Hartree-Fock reference runs through all of them.
    let rhf = solve_rhf(&ctx, &mol, &obs, op, &bounds, &scf_cfg).unwrap();
    assert!(rhf.converged);
    let cc = ccsd_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
    assert!(ccsd_t_closed_shell(&mol, &obs, &dfbs, op, &rhf, &cc, &cfg).is_ok());
    assert!(ccd(&mol, &obs, &dfbs, op, &rhf, &cfg).is_ok());
    assert!(ccsd(&mol, &obs, &dfbs, op, &rhf, &cfg).is_ok());
    let eom_cfg = EomCcsdConfig {
        n_roots: 1,
        ..Default::default()
    };
    assert!(eom_ccsd_singlets(&mol, &obs, &dfbs, op, &rhf, &cc, 0, &eom_cfg).is_ok());

    // An SCF stopped at its iteration limit: `Ok`, with `converged = false`.
    let short = solve_rhf(
        &ctx,
        &mol,
        &obs,
        op,
        &bounds,
        &scf_cfg.clone().with_max_iter(2),
    )
    .unwrap();
    assert!(
        !short.converged,
        "test premise: 2 iterations do not converge"
    );
    let ccsd_t_ref = &cc;
    let errors = [
        (
            "CCSD",
            ccsd_closed_shell(&mol, &obs, &dfbs, op, &short, &cfg).err(),
        ),
        (
            "CCSD spin-orbital",
            ccsd(&mol, &obs, &dfbs, op, &short, &cfg).err(),
        ),
        ("CCD", ccd(&mol, &obs, &dfbs, op, &short, &cfg).err()),
        (
            "CCSD(T)",
            ccsd_t_closed_shell(&mol, &obs, &dfbs, op, &short, ccsd_t_ref, &cfg).err(),
        ),
        (
            "CCSD(T) spin-orbital",
            ccsd_t(&mol, &obs, &dfbs, op, &short, ccsd_t_ref, &cfg).err(),
        ),
        (
            "EOM-CCSD",
            eom_ccsd_singlets(&mol, &obs, &dfbs, op, &short, &cc, 0, &eom_cfg).err(),
        ),
    ];
    for (what, e) in errors {
        let e = e.unwrap_or_else(|| panic!("{what}: accepted an unconverged SCF"));
        assert!(
            matches!(e, FerricError::ScfConvergence { .. }),
            "{what}: {e}"
        );
    }

    // A Kohn-Sham result (any functional name on a converged restricted one).
    let mut rks = rhf.clone();
    rks.xc = Some("PBE".into());
    let errors = [
        (
            "CCSD",
            ccsd_closed_shell(&mol, &obs, &dfbs, op, &rks, &cfg).err(),
        ),
        ("CCD", ccd(&mol, &obs, &dfbs, op, &rks, &cfg).err()),
        (
            "CCSD(T)",
            ccsd_t_closed_shell(&mol, &obs, &dfbs, op, &rks, &cc, &cfg).err(),
        ),
        (
            "CCSD spin-orbital",
            ccsd(&mol, &obs, &dfbs, op, &rks, &cfg).err(),
        ),
        (
            "CCSD(T) spin-orbital",
            ccsd_t(&mol, &obs, &dfbs, op, &rks, &cc, &cfg).err(),
        ),
        (
            "EOM-CCSD",
            eom_ccsd_singlets(&mol, &obs, &dfbs, op, &rks, &cc, 0, &eom_cfg).err(),
        ),
    ];
    for (what, e) in errors {
        let e = e.unwrap_or_else(|| panic!("{what}: accepted a Kohn-Sham reference"));
        assert!(e.to_string().contains("Kohn-Sham"), "{what}: {e}");
    }

    // Closed-shell LinLCCD on a Kohn-Sham reference is intended.
    assert!(linlccd(&mol, &obs, &dfbs, op, &rks, &cfg, LadderVariant::Hh).is_ok());
}
