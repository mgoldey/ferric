//! The driver: from a converged SCF to the time series.

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::oneelectron;
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::screening::SchwarzBounds;
use ndarray::Array2;
use num_complex::Complex64;

use crate::cubes::{with_writer, DensityCubes, Sink};
use crate::field::{ExternalField, Pulse};
use crate::hamiltonian::{refuse, MeanField};
use crate::propagate::{propagator_apply, Propagator};
use crate::spectrum::{kick_spectrum, SpectrumPoint};

/// Settings of one propagation.
#[derive(Debug, Clone, Copy)]
pub struct RtConfig {
    /// Time step (atomic units; 1 au = 24.19 as).
    pub dt: f64,
    /// Number of steps.
    pub n_steps: usize,
    /// The applied field.
    pub field: ExternalField,
    /// Convergence threshold of the midpoint Fock matrix.
    pub midpoint_tol: f64,
    /// Fock builds allowed per step.
    pub midpoint_max_iter: usize,
}

impl Default for RtConfig {
    fn default() -> Self {
        Self {
            dt: 0.05,
            n_steps: 1000,
            field: ExternalField::off(),
            midpoint_tol: 1e-9,
            midpoint_max_iter: 50,
        }
    }
}

/// The time series of a propagation, `n_steps + 1` samples from `t = 0`
/// (after the kick, if there is one).
#[derive(Debug, Clone)]
pub struct RtResult {
    /// Times (au).
    pub times: Vec<f64>,
    /// Total dipole moment about the coordinate origin (au).
    pub dipole: Vec<[f64; 3]>,
    /// Energy without the field interaction, nuclear repulsion included
    /// (Hartree). The interaction is `−μ·E`.
    pub energy: Vec<f64>,
    /// The applied field at each sample (au; a delta kick is not sampled).
    pub field: Vec<[f64; 3]>,
    /// Electron count `Tr[D S]`.
    pub electrons: Vec<f64>,
    /// `max |P² − 2P|` of the density `P` in the orthonormal basis.
    pub idempotency_error: Vec<f64>,
    /// Fock builds of all midpoint iterations.
    pub midpoint_builds: usize,
    /// Time (au) and path of each density cube file ([`run_rt_with_cubes`]).
    pub density_cubes: Vec<(f64, String)>,
    /// The field and time step of the run.
    pub config: RtConfig,
}

impl RtResult {
    /// The absorption spectrum along the kick direction ([`kick_spectrum`]).
    ///
    /// # Errors
    ///
    /// The run had no delta kick of nonzero strength.
    pub fn spectrum(
        &self,
        damping: f64,
        omegas: &[f64],
    ) -> Result<Vec<SpectrumPoint>, FerricError> {
        let Pulse::Kick { strength } = self.config.field.pulse else {
            return Err(FerricError::General(
                "rt: the absorption spectrum needs a delta-kick run".into(),
            ));
        };
        if strength == 0.0 {
            return Err(FerricError::General(
                "rt: the absorption spectrum needs a kick of nonzero strength".into(),
            ));
        }
        let n = self.config.field.direction();
        let along: Vec<f64> = self
            .dipole
            .iter()
            .map(|m| (0..3).map(|q| m[q] * n[q]).sum())
            .collect();
        Ok(kick_spectrum(
            &self.times,
            &along,
            strength,
            damping,
            omegas,
        ))
    }
}

/// Refuse time-stepping settings and references the propagator cannot honour.
fn check(mol: &Molecule, scf: &ScfResult, rt: &RtConfig) -> Result<(), FerricError> {
    if !(rt.dt.is_finite() && rt.dt > 0.0) {
        return Err(refuse(&format!("dt must be positive, got {}", rt.dt)));
    }
    if rt.n_steps == 0 {
        return Err(refuse("n_steps must be at least 1"));
    }
    if !(rt.midpoint_tol.is_finite() && rt.midpoint_tol > 0.0) || rt.midpoint_max_iter == 0 {
        return Err(refuse(
            "the midpoint tolerance and iteration limit must be positive",
        ));
    }
    if mol.multiplicity != 1 || scf.density_beta.is_some() {
        return Err(refuse(
            "only closed-shell (restricted) references are supported",
        ));
    }
    if !scf.converged {
        return Err(refuse("the SCF reference did not converge"));
    }
    Ok(())
}

/// The occupied columns of the SCF orbitals: those the density fills.
fn occupied(scf: &ScfResult, s: &Array2<f64>) -> Result<Vec<usize>, FerricError> {
    let c = &scf.mos_alpha;
    let sc = s.dot(c);
    let occ = sc.t().dot(&scf.density_total).dot(&sc);
    let mut out = Vec::new();
    for i in 0..c.ncols() {
        let n = occ[(i, i)];
        if (n - 2.0).abs() < 1e-4 {
            out.push(i);
        } else if n.abs() > 1e-4 {
            return Err(refuse(&format!(
                "orbital {i} of the reference has occupation {n:.6}, not 0 or 2"
            )));
        }
    }
    Ok(out)
}

/// Propagate the ground state `scf` of `config` under `rt.field`.
///
/// `config` is the configuration of the SCF: it supplies the functional, the
/// grids, the external potential and the integral threshold. J and K are exact.
///
/// # Errors
///
/// An unsupported reference, functional or setting (see the module docs), a
/// midpoint that does not converge, or an interrupt.
pub fn run_rt(
    ctx: &ParallelContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    config: &RhfConfig,
    scf: &ScfResult,
    rt: &RtConfig,
) -> Result<RtResult, FerricError> {
    let system = RtSystem {
        ctx,
        mol,
        prep,
        bounds,
        config,
        scf,
    };
    propagate(&system, rt, &mut |_, _, _| Ok(()))
}

/// What a propagation starts from: the arguments of [`run_rt`] before the
/// settings.
#[derive(Clone, Copy)]
pub struct RtSystem<'a> {
    /// The parallel context.
    pub ctx: &'a ParallelContext,
    /// The molecule.
    pub mol: &'a Molecule,
    /// Its prepared basis.
    pub prep: &'a PreparedBasis,
    /// Schwarz bounds of the Coulomb integrals.
    pub bounds: &'a SchwarzBounds,
    /// The configuration of the SCF.
    pub config: &'a RhfConfig,
    /// The converged ground state.
    pub scf: &'a ScfResult,
}

/// [`run_rt`], also writing the electron density of every `cubes.every`-th
/// step to a Gaussian cube file. A second thread evaluates and writes them, so
/// the time steps do not wait for the files; the call returns when the last
/// one is written. `basis` is the basis of `system.prep`.
///
/// # Errors
///
/// Those of [`run_rt`] and [`DensityCubes::check`], and a file that cannot be
/// written, which stops the propagation.
pub fn run_rt_with_cubes(
    system: &RtSystem<'_>,
    rt: &RtConfig,
    cubes: &DensityCubes,
    basis: &BasisSet,
) -> Result<RtResult, FerricError> {
    let samples = rt.n_steps / cubes.every.max(1) + 1;
    let (mut out, files) = with_writer(
        cubes,
        system.mol,
        basis,
        samples,
        system.prep.nbasis(),
        |sink| propagate(system, rt, sink),
    )?;
    out.density_cubes = files;
    Ok(out)
}

fn propagate(
    system: &RtSystem<'_>,
    rt: &RtConfig,
    sink: &mut Sink<'_>,
) -> Result<RtResult, FerricError> {
    let RtSystem {
        ctx,
        mol,
        prep,
        bounds,
        config,
        scf,
    } = *system;
    check(mol, scf, rt)?;
    if scf.df_jk.is_some() {
        return Err(refuse(
            "the reference SCF was density fitted; the propagation uses exact J and K",
        ));
    }
    let mut ham = MeanField::new(ctx, mol, prep, bounds, config, rt.field)?;

    let s = oneelectron::overlap(prep);
    let occ = occupied(scf, &s)?;
    let x = scf.mos_alpha.clone();
    let nmo = x.ncols();
    let c0 = Array2::from_shape_fn((nmo, occ.len()), |(p, i)| {
        Complex64::from(if p == occ[i] { 1.0 } else { 0.0 })
    });
    let mut prop = Propagator::new(x, c0, 0.0);
    prop.tol = rt.midpoint_tol;
    prop.max_iter = rt.midpoint_max_iter;

    if let Pulse::Kick { strength } = rt.field.pulse {
        // U = exp(-i κ n·r), the integral of the delta field over t = 0.
        let op = ham.position(rt.field.direction()).mapv(Complex64::from);
        let op = prop.to_orthonormal(&op);
        let kicked = propagator_apply(&op, strength, prop.orbitals())?;
        prop.set_orbitals(kicked);
    }

    let n_samples = rt.n_steps + 1;
    let mut out = RtResult {
        times: Vec::with_capacity(n_samples),
        dipole: Vec::with_capacity(n_samples),
        energy: Vec::with_capacity(n_samples),
        field: Vec::with_capacity(n_samples),
        electrons: Vec::with_capacity(n_samples),
        idempotency_error: Vec::with_capacity(n_samples),
        midpoint_builds: 0,
        density_cubes: Vec::new(),
        config: *rt,
    };
    for step in 0..n_samples {
        ctx.check_interrupted()?;
        if step > 0 {
            out.midpoint_builds += prop.step(&mut ham, rt.dt)?.midpoint_builds;
        }
        let eval = prop.evaluate(&mut ham)?;
        let (re, _) = prop.density();
        sink(step, prop.time(), &re)?;
        let mu = ham.dipole(&re);
        let c = prop.orbitals();
        let p = c.dot(&c.t().mapv(|z| z.conj())) * Complex64::from(2.0);
        let idem = (p.dot(&p) - &p * Complex64::from(2.0))
            .iter()
            .fold(0.0_f64, |m, z| m.max(z.norm()));
        out.times.push(prop.time());
        out.dipole.push(mu);
        out.energy.push(eval.energy);
        out.field.push(rt.field.at(prop.time()));
        out.electrons.push((&re * &s).sum());
        out.idempotency_error.push(idem);
    }
    Ok(out)
}
