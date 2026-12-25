//! The free-atom volume (the TS / MBD@rsSCS ratio denominator) is a property
//! of the ISOLATED atom: the molecule's environment must not reach it.
//!
//!   OPENBLAS_NUM_THREADS=1 cargo test -p ferric-rpa --test free_atom_volume_environment

use ferric_core::basis;
use ferric_core::external_potential::{ExternalPotential, PointCharge};
use ferric_core::parallel::ParallelContext;
use ferric_integrals::operator::Operator;
use ferric_rpa::dispersion::live_free_atom_volume;
use ferric_scf::rhf::RhfConfig;

fn base() -> RhfConfig {
    RhfConfig::default()
        .with_max_iter(200)
        .with_energy_conv(1e-10)
        .with_density_conv(1e-8)
}

/// A +1 point charge 3 Bohr from the origin (where the free atom is solved)
/// and a uniform field: an environment that strongly polarizes an atom there.
fn embedded() -> RhfConfig {
    let mut c = base().with_external_potential(ExternalPotential {
        point_charges: vec![PointCharge {
            q: 1.0,
            x: 0.0,
            y: 0.0,
            z: 3.0,
        }],
        smeared_charges: Vec::new(),
        field: Some([0.0, 0.0, 0.02]),
    });
    c.cosmo = Some(Default::default());
    c
}

/// Catches: the environment leaking into the free-atom SCF (external
/// potential, COSMO). Bit-identical, because the stripped configuration IS
/// the vacuum one. O (open-shell triplet, UHF path) and Ne (closed-shell, RHF
/// path), in 6-31G: a minimal basis has no virtuals for Ne, so its density
/// cannot polarize and the test would pass vacuously (measured: 2e-16).
#[test]
fn free_atom_volume_ignores_the_molecular_environment() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let op = Operator::coulomb();
    for z in [8usize, 10] {
        let vac = live_free_atom_volume(&ctx, z, &bs, op, &base()).expect("vacuum");
        let emb = live_free_atom_volume(&ctx, z, &bs, op, &embedded()).expect("embedded");
        assert_eq!(
            vac.to_bits(),
            emb.to_bits(),
            "Z={z}: free volume {vac} (vacuum) vs {emb} (molecule embedded)"
        );
    }
}

/// Negative control: the environment above is strong enough that an atom
/// really solved inside it has a measurably different volume, so the test
/// above cannot pass by the environment being too weak to matter. Uses the
/// free-atom SCF directly, with the environment applied.
#[test]
fn the_environment_would_change_the_volume_if_applied() {
    use ferric_core::mol::Molecule;
    use ferric_integrals::basis_bridge::PreparedBasis;
    use ferric_rpa::properties::atomic_effective_volumes_hirshfeld;
    use ferric_scf::rhf::solve_rhf;
    use ferric_scf::screening::SchwarzBounds;

    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let op = Operator::coulomb();
    let mol = Molecule::parse_xyz("1\nNe\nNe 0 0 0\n", 0, 1).expect("Ne");
    let prep = PreparedBasis::new(&mol, &bs).expect("prep");
    let bounds = SchwarzBounds::compute(op, &prep).expect("bounds");
    let vol = |cfg: &RhfConfig| {
        let r = solve_rhf(&ctx, &mol, &prep, op, &bounds, cfg).expect("scf");
        assert!(r.converged);
        atomic_effective_volumes_hirshfeld(&mol, &bs, r.density_r(), None).expect("vol")[0]
    };
    let vac = vol(&base());
    let emb = vol(&embedded());
    let rel = (emb - vac).abs() / vac;
    println!("Ne/6-31G free volume: vacuum {vac:.10}, embedded {emb:.10}, rel {rel:.3e}");
    assert!(
        rel > 1e-6,
        "environment changed the volume by only {rel:.3e}"
    );
}

/// Catches: a molecular starting density (`dm0`, the molecule's basis
/// dimension) reaching the free-atom SCF, whose guess check then rejects it
/// and the volume is lost. Water/6-31G is 13 functions, O alone 9, Ne 9.
#[test]
fn free_atom_volume_ignores_the_molecular_starting_density() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let op = Operator::coulomb();
    let with_dm0 = base().with_init_guess_density(ndarray::Array2::eye(13));
    for z in [8usize, 10] {
        let vac = live_free_atom_volume(&ctx, z, &bs, op, &base()).expect("default guess");
        let dm0 = live_free_atom_volume(&ctx, z, &bs, op, &with_dm0)
            .unwrap_or_else(|e| panic!("Z={z}: free-atom SCF with a molecular dm0: {e}"));
        assert_eq!(vac.to_bits(), dm0.to_bits(), "Z={z}: {vac} vs {dm0}");
    }
}

/// Catches: the free atom solved without the basis set's ECP. Iodine in
/// def2-SVP has a 28-electron ECP; solved with all 53 electrons in the valence
/// basis the free-atom UHF panicked (occupied block past the basis dimension).
/// With the ECP applied it is the 25-electron valence atom, whose volume is a
/// finite positive number.
#[test]
fn free_atom_volume_of_an_ecp_atom_uses_the_ecp() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("def2-svp").expect("def2-svp");
    let v = live_free_atom_volume(&ctx, 53, &bs, Operator::coulomb(), &base()).expect("iodine");
    assert!(v.is_finite() && v > 0.0, "iodine free volume {v}");
}

/// Catches: exact short-range exchange (`RshSrExchange::Link`, closed-shell
/// RKS only) reaching the open-shell free-atom solve, where UKS refuses it
/// and the HF retry silently replaces the functional's volume. O is the
/// UHF path; the volume must be the fitted route's, bit for bit.
#[test]
fn free_atom_volume_solves_exact_sr_runs_on_the_fitted_route() {
    let ctx = ParallelContext::default();
    let bs = basis::bundled("6-31g").expect("6-31g");
    let op = Operator::coulomb();
    let fitted = base()
        .with_xc("HYB_GGA_XC_WB97X")
        .with_df_k_aux(ferric_scf::options::AuxBasis::default_jk());
    let mut link = fitted.clone();
    link.rsh_sr_exchange = ferric_scf::RshSrExchange::Link;
    let mut hf = fitted.clone();
    hf.xc = None;
    let v_fit = live_free_atom_volume(&ctx, 8, &bs, op, &fitted).expect("fitted");
    let v_link = live_free_atom_volume(&ctx, 8, &bs, op, &link).expect("link");
    let v_hf = live_free_atom_volume(&ctx, 8, &bs, op, &hf).expect("hf");
    assert_eq!(v_link.to_bits(), v_fit.to_bits(), "{v_link} vs {v_fit}");
    // The check can tell the HF fallback apart from the functional.
    assert!((v_hf - v_fit).abs() > 1e-6 * v_fit, "{v_hf} vs {v_fit}");
}
