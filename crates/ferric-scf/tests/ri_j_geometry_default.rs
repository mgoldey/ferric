//! An UNSET `ri_j_precision` is the f64 RI-J tensor for every task: a single
//! point, an optimization, a frequency run. An explicit value always wins.
//!
//! Observable: the energy at the starting geometry. PBE takes RI-J by default,
//! and the f32 and f64 tensors give energies that differ by ~1e-6 Ha, so each
//! unset run equals, bit for bit, exactly one of the two single-point
//! references.
//!
//! ```text
//! OPENBLAS_NUM_THREADS=1 cargo test -p ferric-scf --release --test ri_j_geometry_default
//! ```

use ferric_core::basis;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::df_j::{resolve_ri_j_precision, RiJPrecision, RiJPrecisionSource};
use ferric_scf::frequencies::{harmonic_frequencies, FrequencyConfig};
use ferric_scf::optimize::{optimize_geometry, OptimizeConfig};
use ferric_scf::rhf::{solve_rhf, RhfConfig};
use ferric_scf::screening::SchwarzBounds;

const WATER: &str = "3\n\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";
const BASIS: &str = "sto-3g";

fn water() -> Molecule {
    Molecule::parse_xyz(WATER, 0, 1).unwrap()
}

fn config(p: Option<RiJPrecision>) -> RhfConfig {
    let mut c = RhfConfig::default()
        .with_xc("PBE")
        .with_energy_conv(1e-10)
        .with_density_conv(1e-9)
        .with_ks_fits();
    c.ri_j_precision = p;
    c
}

/// A plain single-point SCF at the starting geometry.
fn single_point(p: Option<RiJPrecision>) -> f64 {
    let mol = water();
    let prep = PreparedBasis::new(&mol, &basis::bundled(BASIS).unwrap()).unwrap();
    let op = Operator::coulomb();
    let bounds = SchwarzBounds::compute(op, &prep).unwrap();
    let r = solve_rhf(
        &ParallelContext::default(),
        &mol,
        &prep,
        op,
        &bounds,
        &config(p),
    )
    .unwrap();
    assert!(r.converged);
    r.energy
}

fn first_optimize_energy(p: Option<RiJPrecision>) -> f64 {
    let opt = OptimizeConfig {
        max_steps: 1,
        ..Default::default()
    };
    let r = optimize_geometry(
        &ParallelContext::default(),
        &water(),
        BASIS,
        Operator::coulomb(),
        &config(p),
        &opt,
    )
    .unwrap();
    r.energy_trace[0]
}

const SITE: ferric_core::gpu::DeviceSite = ferric_core::gpu::DeviceSite {
    nbf: 10,
    jxc_overlap: false,
    cpu_f64: false,
};

#[test]
fn the_rule_is_explicit_else_f64_whatever_the_size_the_functional_or_the_task() {
    use RiJPrecision::{F32, F64};
    for nbf in [1, 297, 298, 511, 512, 100_000] {
        for jxc_overlap in [false, true] {
            let site = ferric_core::gpu::DeviceSite {
                nbf,
                jxc_overlap,
                ..SITE
            };
            for p in [F32, F64] {
                let r = resolve_ri_j_precision(Some(p), site);
                assert_eq!((r.precision, r.source), (p, RiJPrecisionSource::Explicit));
            }
            let r = resolve_ri_j_precision(None, site);
            assert_eq!((r.precision, r.source), (F64, RiJPrecisionSource::Default));
            for c in [config(None), config(None).for_geometry_task()] {
                assert_eq!(c.resolved_ri_j_precision(site).precision, F64);
            }
            let g = config(Some(F32)).for_geometry_task();
            assert_eq!(g.resolved_ri_j_precision(site).precision, F32);
        }
    }
}

#[test]
fn optimize_and_frequencies_default_to_f64_and_honour_an_explicit_f32() {
    let sp_f64 = single_point(Some(RiJPrecision::F64));
    let sp_f32 = single_point(Some(RiJPrecision::F32));
    assert_ne!(sp_f64.to_bits(), sp_f32.to_bits(), "observable is blind");
    // A single point with nothing set is the f64 run.
    assert_eq!(single_point(None).to_bits(), sp_f64.to_bits());

    let opt_default = first_optimize_energy(None);
    assert_eq!(opt_default.to_bits(), sp_f64.to_bits(), "optimize default");
    let opt_f32 = first_optimize_energy(Some(RiJPrecision::F32));
    assert_eq!(opt_f32.to_bits(), sp_f32.to_bits(), "optimize explicit f32");

    let freq = |p| {
        harmonic_frequencies(
            &ParallelContext::default(),
            &water(),
            BASIS,
            Operator::coulomb(),
            &config(p),
            &FrequencyConfig::default(),
        )
        .unwrap()
        .energy
    };
    assert_eq!(
        freq(None).to_bits(),
        sp_f64.to_bits(),
        "frequencies default"
    );
    assert_eq!(
        freq(Some(RiJPrecision::F32)).to_bits(),
        sp_f32.to_bits(),
        "frequencies explicit f32"
    );
}
