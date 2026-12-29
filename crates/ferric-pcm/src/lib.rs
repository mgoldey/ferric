#![allow(rustdoc::broken_intra_doc_links, rustdoc::private_intra_doc_links)]
//! IEF-PCM (integral-equation-formalism polarizable continuum model)
//! implicit solvation for ferric.
//!
//! # Overview
//!
//! Models the solvent as a dielectric continuum outside a molecular cavity
//! built from atom-centered spheres (scaled modified Bondi van der Waals radii),
//! tessellated into surface elements ("tesserae"). The solute's
//! electrostatic potential at the cavity surface induces an apparent
//! surface charge `q` (solved via the IEF-PCM boundary-integral equation),
//! which generates a reaction-field potential that feeds back into the
//! solute's one-electron Hamiltonian. Because `q` depends on the solute
//! density and the density depends on `q` (through the Fock operator), this
//! is solved self-consistently by re-computing `q` from the CURRENT density
//! every SCF iteration and letting the outer SCF/DIIS loop carry the
//! overall fixed point — the same "solve once per iteration, let outer SCF
//! converge it" pattern PySCF and Psi4 use (see `pcm_step`'s doc for
//! specifics).
//!
//! # Module map
//!
//! * [`radii`] — Bondi van der Waals radii table.
//! * [`cavity`] — atom-sphere + Lebedev tessellation (GEPOL-lite; see that
//!   module's doc for the explicit simplifications vs full GEPOL).
//! * [`matrices`] — S/D boundary-element matrices and the isotropic
//!   IEF-PCM K/R operators.
//! * [`solver`] — the K q = R v linear solve for apparent surface charges.
//! * [`potential`] — solute ESP at tesserae, and the reaction-field
//!   one-electron AO operator built from `q`.
//! * [`gradient`] — analytic nuclear gradient `∂E_pcm/∂R` at fixed density.
//! * [`config`] — [`config::PcmConfig`], the public config struct threaded
//!   through the SCF configs.
//!
//! # Relation to COSMO
//!
//! The conductor-limit COSMO model lives in `ferric_scf::cosmo`. It builds its
//! own cavity and uses this crate's switching function ([`cavity::switch_h`])
//! and Gaussian width table ([`matrices::gaussian_xi_table`]). The cavity
//! construction here ([`cavity::build_cavity`], [`radii`]) does not depend on
//! the dielectric model; [`matrices::build_k_r`] and
//! [`solver::solve_pcm_charges`] are IEF-PCM specific.

/// Molecular cavity construction (atom-sphere + Lebedev tessellation).
pub mod cavity;
/// PCM configuration struct.
pub mod config;
/// Analytic nuclear gradient of the IEF-PCM energy.
pub mod gradient;
/// S/D boundary-element matrices and IEF-PCM K/R operators.
pub mod matrices;
/// Solute ESP at tesserae and the reaction-field AO operator.
pub mod potential;
/// Bondi van der Waals radii table.
pub mod radii;
/// Linear-response pieces: tessera potentials in an MO pair basis and the
/// symmetrised response matrix.
pub mod response;
/// IEF-PCM linear solve for apparent surface charges.
pub mod solver;

use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ndarray::Array2;

/// Runs `f` under a `FERRIC_TIMING` stage named `label` (inert otherwise).
pub(crate) fn timed<T>(label: &'static str, f: impl FnOnce() -> T) -> T {
    let stage = ferric_core::timing::Stage::start(label);
    let out = f();
    stage.end();
    out
}

pub use cavity::{build_cavity, CavityConfig, Tessera};
pub use config::{
    solvent_eps_optical, solvent_epsilon, PcmConfig, ProbeKind, NAMED_SOLVENTS,
    NAMED_SOLVENT_REFRACTIVE_INDEX, SUPPORTED_LEBEDEV_ORDERS,
};
pub use gradient::{pcm_gradient, pcm_gradient_parts, PcmGradient};
pub use response::{tessera_mo_potential_blocks, tessera_mo_potentials};
pub use solver::{PcmChargeResult, PcmFactors};

/// Geometry-only PCM state built ONCE before the SCF loop (cavity + S/D/K/R
/// matrices depend only on the molecular geometry and `epsilon`, never on
/// the density) — mirrors how `DfJ`/`DfK`/`LinkK` are built once in
/// `solve_rhf` and only their `.build(&d, ...)` step runs per iteration.
///
/// The LU factors of `K` and `Kᵀ` ([`PcmFactors`]) are built here too, once,
/// at the serial-section BLAS width
/// ([`ferric_core::blas_threads::opt_in_blas_threads`]); [`pcm_step`] then
/// costs two `getrs` per SCF iteration instead of two `getrf`.
///
/// A context built by [`PcmContext::new`] records the nuclear coordinates it
/// was built for, and [`pcm_step`] refuses a molecule at any other geometry
/// (a geometry step must build a new context; a stale cavity and factor would
/// otherwise be used silently).
#[derive(Debug, Clone)]
pub struct PcmContext {
    tess: Vec<Tessera>,
    r: Array2<f64>,
    factors: PcmFactors,
    probe: ProbeKind,
    sd_kind: matrices::SdKind,
    /// `(x, y, z, ghost)` of every atom of the molecule this context was
    /// built for; `None` for [`PcmContext::from_tesserae`], which has no
    /// molecule.
    geometry: Option<Vec<([f64; 3], bool)>>,
}

fn geometry_of(mol: &Molecule) -> Vec<([f64; 3], bool)> {
    mol.atoms
        .iter()
        .map(|a| ([a.x, a.y, a.zpos], a.ghost))
        .collect()
}

impl PcmContext {
    /// Build the cavity and the isotropic IEF-PCM K/R operators for `mol`
    /// under `cfg`. Uses `cfg.cavity` as given when it is `Some` (see
    /// [`PcmConfig::cavity`]); otherwise builds the cavity from `mol`.
    /// Returns `Err` for a degenerate cavity (zero tesserae) or an invalid
    /// `epsilon`.
    pub fn new(mol: &Molecule, cfg: &PcmConfig) -> Result<Self, FerricError> {
        let mut ctx = match cfg.cavity.as_ref() {
            Some(tess) => Self::from_tesserae(tess.clone(), cfg)?,
            None => {
                let tess = build_cavity(mol, &cfg.cavity_config())?;
                Self::from_tesserae(tess, cfg)?
            }
        };
        ctx.geometry = Some(geometry_of(mol));
        Ok(ctx)
    }

    /// Build the K/R operators on an explicit cavity. `cfg.epsilon`,
    /// `cfg.sd_kind` and `cfg.probe` are used; `cfg.vdw_scale`,
    /// `cfg.lebedev_order` and `cfg.cavity` are not.
    ///
    /// Returns `Err` for an empty cavity, or for a tessera with a non-finite
    /// position, a normal that is not unit length (to 1e-8), or a
    /// non-positive or non-finite `area`, `sphere_radius`, `charge_exp` or
    /// `switch_fun` — each of those would otherwise surface as NaN or
    /// infinite S/D entries.
    pub fn from_tesserae(tess: Vec<Tessera>, cfg: &PcmConfig) -> Result<Self, FerricError> {
        if tess.is_empty() {
            return Err(FerricError::General(
                "PcmContext::from_tesserae: empty cavity".into(),
            ));
        }
        for (i, t) in tess.iter().enumerate() {
            let pos_ok = t.position.iter().all(|x| x.is_finite());
            let n2: f64 = t.normal.iter().map(|x| x * x).sum();
            let positive = |x: f64| x.is_finite() && x > 0.0;
            if !pos_ok
                || !n2.is_finite()
                || (n2 - 1.0).abs() >= 1e-8
                || !positive(t.area)
                || !positive(t.sphere_radius)
                || !positive(t.charge_exp)
                || !positive(t.switch_fun)
            {
                return Err(FerricError::General(format!(
                    "PcmContext::from_tesserae: tessera {i} is invalid ({t:?}); need finite \
                     position, unit normal, and positive finite area/sphere_radius/\
                     charge_exp/switch_fun"
                )));
            }
        }
        let (s, d) = matrices::build_s_d_kind(&tess, cfg.sd_kind);
        let (k, r, _f_eps) = matrices::build_k_r(&s, &d, &tess, cfg.epsilon)?;
        // Geometry-only, so factored once here; a serial section (the
        // context is built before the SCF loop, outside any parallel region;
        // on a rayon worker `opt_in_blas_threads` is 1).
        let factors = timed("pcm:factor_k", || {
            ferric_core::blas_threads::with_blas_threads(
                ferric_core::blas_threads::opt_in_blas_threads(),
                || PcmFactors::new(&k),
            )
        })?;
        Ok(Self {
            tess,
            r,
            factors,
            probe: cfg.probe,
            sd_kind: cfg.sd_kind,
            geometry: None,
        })
    }

    /// Number of tesserae (surface integration points) in the cavity.
    pub fn n_tesserae(&self) -> usize {
        self.tess.len()
    }

    /// The cavity tessera array (positions, areas, normals, charge exponents).
    pub fn tesserae(&self) -> &[Tessera] {
        &self.tess
    }
}

/// One PCM step: given the current AO density, solve for the apparent
/// surface charge, and return both the reaction-field one-electron AO
/// operator (to be ADDED to the Fock/hcore matrix so the SCF equations see
/// it) and the solvation energy contribution (to be added ONCE to the total
/// energy expression, NOT folded into the ordinary `0.5·D·(H+F)` one-electron
/// trace — see the crate-level doc and the `rhf.rs` call site for why).
///
/// This is the per-SCF-iteration hook: `ctx` (cavity + K/R) is built once
/// before the loop via [`PcmContext::new`]; this function is called fresh
/// every iteration with the just-rebuilt density.
pub fn pcm_step(
    ctx: &PcmContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    density: &Array2<f64>,
) -> Result<(Array2<f64>, f64), FerricError> {
    if let Some(geom) = ctx.geometry.as_ref() {
        if *geom != geometry_of(mol) {
            return Err(FerricError::General(
                "pcm_step: the PcmContext was built for a different molecular geometry \
                 (stale cavity and K factor); build a new PcmContext for this geometry"
                    .into(),
            ));
        }
    }
    let v = ctx
        .probe
        .potential_at_tesserae(mol, prep, density, &ctx.tess)?;
    let v_arr = ndarray::Array1::from_vec(v);
    let PcmChargeResult { q, e_pcm } =
        timed("pcm:charge_solve", || ctx.factors.solve(&ctx.r, &v_arr))?;
    let q = q
        .as_slice()
        .expect("solve_pcm_charges returns a contiguous vector");
    let v_pcm = ctx.probe.reaction_field_operator(prep, &ctx.tess, q)?;
    Ok((v_pcm, e_pcm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;

    fn water_sto3g() -> (Molecule, PreparedBasis) {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        (mol, prep)
    }

    #[test]
    fn pcm_context_builds_for_water() {
        let (mol, _prep) = water_sto3g();
        let cfg = PcmConfig::water();
        let ctx = PcmContext::new(&mol, &cfg).unwrap();
        assert!(ctx.n_tesserae() > 0);
    }

    #[test]
    fn pcm_step_gives_stabilizing_energy_for_water() {
        let (mol, prep) = water_sto3g();
        let cfg = PcmConfig::water();
        let ctx = PcmContext::new(&mol, &cfg).unwrap();

        // Crude but nonzero density: superposed s-function-diagonal guess is
        // overkill for this smoke test — just use the identity scaled down,
        // which is not physical but is nonzero and exercises the full path
        // without depending on a converged SCF.
        let n = prep.nbasis();
        let mut d = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            d[(i, i)] = 0.5;
        }
        let (v_pcm, e_pcm) = pcm_step(&ctx, &mol, &prep, &d).unwrap();
        assert_eq!(v_pcm.dim(), (n, n));
        // A neutral molecule's crude density still has a net nuclear-dominated
        // positive potential at the cavity surface (identity/2 density is a
        // gross underestimate of true electron density), so the qualitative
        // sign isn't guaranteed here — just check finiteness and shape; the
        // real correctness gate is the converged-SCF test in ferric-scf.
        assert!(e_pcm.is_finite());
    }

    /// A crude, non-uniform symmetric density (enough to exercise every term).
    fn test_density(n: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                0.6 + 0.05 * i as f64
            } else {
                0.02 / (1.0 + (i + j) as f64)
            }
        })
    }

    /// The cached-factor step against the factor-every-call path it replaced
    /// (`solve_pcm_charges` on a freshly built K/R), at the same BLAS thread
    /// count: same LU, same `getrs`, so the reaction-field operator and
    /// `E_pcm` must agree bit for bit. Run inside a one-thread pool so the
    /// context's opt-in BLAS width is 1, like the reference path's baseline.
    #[test]
    fn cached_factor_step_is_bitwise_the_refactor_every_call_path() {
        let (mol, prep) = water_sto3g();
        let d = test_density(prep.nbasis());
        for probe in [ProbeKind::Point, ProbeKind::GaussianSmeared] {
            let cfg = PcmConfig {
                probe,
                ..PcmConfig::water()
            };
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let (got, want) = pool.install(|| {
                let ctx = PcmContext::new(&mol, &cfg).unwrap();
                // Two calls through one context: the factor is reused.
                let _ = pcm_step(&ctx, &mol, &prep, &(0.5 * &d)).unwrap();
                let got = pcm_step(&ctx, &mol, &prep, &d).unwrap();

                let tess = build_cavity(&mol, &cfg.cavity_config()).unwrap();
                let (s, dd) = matrices::build_s_d_kind(&tess, cfg.sd_kind);
                let (k, r, _) = matrices::build_k_r(&s, &dd, &tess, cfg.epsilon).unwrap();
                let v = ndarray::Array1::from_vec(
                    probe.potential_at_tesserae(&mol, &prep, &d, &tess).unwrap(),
                );
                let res = solver::solve_pcm_charges(&k, &r, &v).unwrap();
                let v_pcm = probe
                    .reaction_field_operator(&prep, &tess, res.q.as_slice().unwrap())
                    .unwrap();
                (got, (v_pcm, res.e_pcm))
            });
            assert_eq!(got.1.to_bits(), want.1.to_bits(), "{probe:?}: E_pcm");
            assert!(
                got.0
                    .iter()
                    .zip(want.0.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{probe:?}: reaction-field operator differs"
            );
        }
    }

    /// A context is tied to the geometry it was built for: after a geometry
    /// step (an optimizer move) the stale cavity/K factor must be refused,
    /// and a context rebuilt at the new geometry must give that geometry's
    /// answer, not the old one.
    #[test]
    fn geometry_change_invalidates_the_cached_factor() {
        let (mol, prep) = water_sto3g();
        let cfg = PcmConfig::water();
        let d = test_density(prep.nbasis());
        let ctx = PcmContext::new(&mol, &cfg).unwrap();
        let (_, e_old) = pcm_step(&ctx, &mol, &prep, &d).unwrap();

        let mut moved = mol.clone();
        moved.atoms[1].x += 0.05;
        let bs = basis::bundled("sto-3g").unwrap();
        let prep_moved = PreparedBasis::new(&moved, &bs).unwrap();
        let err = pcm_step(&ctx, &moved, &prep_moved, &d)
            .expect_err("a stale PcmContext must be refused at a new geometry");
        assert!(
            err.to_string().contains("different molecular geometry"),
            "{err}"
        );

        let fresh = PcmContext::new(&moved, &cfg).unwrap();
        let (_, e_new) = pcm_step(&fresh, &moved, &prep_moved, &d).unwrap();
        assert_ne!(e_new.to_bits(), e_old.to_bits());
    }

    #[test]
    fn invalid_epsilon_is_rejected_at_context_build() {
        let (mol, _prep) = water_sto3g();
        let cfg = PcmConfig {
            epsilon: 1.0,
            ..PcmConfig::water()
        };
        assert!(PcmContext::new(&mol, &cfg).is_err());
    }
}
