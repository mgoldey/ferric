//! Closed-shell RI-RPA nuclear gradient by central finite differences.
//!
//! The gradient is NOT analytic. For every Cartesian coordinate it displaces
//! the atom by ±h, solves a fresh exact-J/K RHF (`density_conv` 1e-9) and a
//! full `run_pdep_rpa` at each point, and differences the TOTAL energy
//! E_RHF + E_c^RPA: g = (E(+h) − E(−h)) / 2h. Orbital response and any
//! geometry dependence of the PDEP basis are therefore included exactly, at
//! the cost of 6·N_atoms full RHF + RPA calculations per gradient, with the
//! O(h²) truncation error of a 3-point stencil (at h = 5e-4 Bohr on distorted
//! H2O/NH3 cc-pVDZ that is ≤ 5.6e-8 Ha/Bohr against a converged 5-point FD;
//! see tests/validation_rpa_gradient.rs).
//!
//! The analytic gradient (3-centre ERI derivatives + Z-vector orbital
//! response, the RI-MP2 gradient's structure) is
//! [`crate::gradient_analytic`]; [`RpaGradientMethod`](crate::gradient::RpaGradientMethod) picks one of the two
//! for the optimizer, and this route stays its oracle.

use ferric_core::basis::BasisSet;
use ferric_core::mol::Molecule;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_scf::direct_jk::GcKernel;
use ferric_scf::quartet_scatter::JkDigest;
use ferric_scf::result::ScfResult;
use ferric_scf::rhf::RhfConfig;
use ferric_scf::scf_jk::ReferenceScf;
use ferric_scf::screening::SchwarzBounds;
use ferric_scf::warm_start::{solve_rhf_warm, ScfWarmStart};
use ndarray::Array2;

use crate::config::Chi0Backend;
use crate::{run_pdep_rpa, Chi0Sparsity, PdepRpaConfig, PdepRpaResult};

/// The closed-shell RI-RPA nuclear gradient at the reference geometry, by a
/// 3-point central finite difference of the TOTAL energy E_RHF + E_c^RPA.
///
/// Returns a `(n_atoms, 3)` array of `dE_total / dR` in Hartree/Bohr — the
/// full RPA gradient, NOT the correlation part alone (despite the name). Do
/// not add `rhf_gradient` to it: that counts the RHF gradient twice.
///
/// # Restrictions
///
/// * Closed-shell only (open-shell U-RPA is C8 scope).
/// * Dense χ₀ only — returns an error for `Chi0Backend::Laplace`.
/// * Dense PDEP only — returns an error for `Chi0Sparsity::BoysScreened`.
///
/// # Arguments
///
/// * `mol`, `obs_basis`, `aux_basis` — geometry and basis sets at the
///   reference point.  Re-passed as BasisSet (not PreparedBasis) because the
///   underlying machinery needs to rebuild prepared bases at displaced
///   geometries.
/// * `op` — the ERI operator (typically `Operator::coulomb()`).
/// * `rpa_config` — RPA configuration; truncation threshold and Davidson
///   parameters are honored at every displaced point.
/// * `h` — finite-difference step in Bohr.  Default-recommended: `5e-4`.
pub fn rpa_correlation_gradient(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    h: f64,
) -> Result<Array2<f64>, FerricError> {
    rpa_correlation_gradient_warm(
        mol,
        obs_basis,
        aux_basis,
        op,
        rpa_config,
        h,
        &mut ScfWarmStart::new(false),
    )
}

/// [`rpa_correlation_gradient`] with the displaced RHFs warm-started.
///
/// Every displaced RHF starts from the orbitals `warm` carries (normally the
/// reference geometry's converged RHF, solved through `warm` just before;
/// without one, from the first displaced RHF), never from the previous
/// displacement: the stencil runs on [`ScfWarmStart::fork_anchored`], so SCF
/// residuals do not accumulate along it. `warm` itself is left at the
/// reference solution; the stencil's per-SCF records are appended to it. A
/// disabled carrier is exactly [`rpa_correlation_gradient`].
///
/// The warm and cold gradients differ only at the RHF convergence level
/// (`density_conv` 1e-9), amplified by the stencil: with `|δD|_F <= n
/// density_conv` per exit and an energy first order in the density
/// (E_c^RPA is not stationary in the orbitals), `|g_warm - g_cold| <= 2 K n
/// density_conv / h`, `K` the energy's density sensitivity (the unit test
/// `warm_rpa_gradient_matches_cold_within_the_scf_noise_bound` measures it).
pub fn rpa_correlation_gradient_warm(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    h: f64,
    warm: &mut ScfWarmStart,
) -> Result<Array2<f64>, FerricError> {
    fd_correlation_gradient(
        mol,
        obs_basis,
        aux_basis,
        op,
        rpa_config,
        FdStep {
            h,
            reference: &RhfConfig::gradient_reference(None),
        },
        warm,
    )
}

/// One finite-difference stencil's step and the config of the RHFs it solves.
#[derive(Debug, Clone, Copy)]
struct FdStep<'a> {
    /// Step in Bohr.
    h: f64,
    reference: &'a RhfConfig,
}

/// The converged reference RHF of every gradient route (finite difference
/// and analytic) at `mol` on `config`, solved through `warm`, with the
/// prepared orbital and RI bases and the Schwarz bounds it ran on (which
/// record its J/K digest and kernel for the analytic Z-vector response).
///
/// `config`'s tight convergence signal is `density_conv` (reachable under
/// the dP gate); a tight `energy_conv` floors under DF noise and would hang
/// the SCF at `max_iter`, see `rhf::scf_converged`.
pub(crate) fn solve_reference(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    config: &RhfConfig,
    warm: &mut ScfWarmStart,
) -> Result<(ScfResult, PreparedBasis, PreparedBasis, SchwarzBounds), FerricError> {
    let ctx = ParallelContext::default();
    let obs = PreparedBasis::new(mol, obs_basis)?;
    let dfbs = PreparedBasis::new(mol, aux_basis)?;
    let bounds = SchwarzBounds::compute_for_screening(op, &obs, config.screening)?;
    let rhf = solve_rhf_warm(&ctx, mol, &obs, op, &bounds, config, warm)?;
    if !rhf.converged {
        return Err(FerricError::ScfConvergence {
            iterations: rhf.iterations,
            last_energy: rhf.energy,
        });
    }
    Ok((rhf, obs, dfbs, bounds))
}

/// [`rpa_correlation_gradient_warm`] at `step`.
fn fd_correlation_gradient(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    step: FdStep<'_>,
    warm: &mut ScfWarmStart,
) -> Result<Array2<f64>, FerricError> {
    let h = step.h;
    if !matches!(rpa_config.chi0_backend, Chi0Backend::Dense) {
        return Err(FerricError::General(
            "rpa_correlation_gradient: only Chi0Backend::Dense is supported (Laplace path is energy-only; see C-grad scope)".into(),
        ));
    }
    if !matches!(rpa_config.chi0_sparsity, Chi0Sparsity::Dense) {
        return Err(FerricError::General(
            "rpa_correlation_gradient: only Chi0Sparsity::Dense is supported (BoysScreened gradient requires re-derivation of the Z-vector in the sparse representation; deferred)".into(),
        ));
    }

    let natoms = mol.atoms.len();
    let mut grad = Array2::<f64>::zeros((natoms, 3));
    let mut stencil = warm.fork_anchored();

    for atom in 0..natoms {
        for coord in 0..3 {
            let mut mol_p = mol.clone();
            let mut mol_m = mol.clone();
            apply_displacement(&mut mol_p, atom, coord, h);
            apply_displacement(&mut mol_m, atom, coord, -h);
            let e_p = rpa_total_energy(
                &mol_p,
                obs_basis,
                aux_basis,
                op,
                rpa_config,
                step.reference,
                &mut stencil,
            )?;
            let e_m = rpa_total_energy(
                &mol_m,
                obs_basis,
                aux_basis,
                op,
                rpa_config,
                step.reference,
                &mut stencil,
            )?;
            grad[(atom, coord)] = (e_p - e_m) / (2.0 * h);
        }
    }
    warm.extend_records(&stencil);

    Ok(grad)
}

fn apply_displacement(mol: &mut Molecule, atom: usize, coord: usize, h: f64) {
    match coord {
        0 => mol.atoms[atom].x += h,
        1 => mol.atoms[atom].y += h,
        _ => mol.atoms[atom].zpos += h,
    }
}

/// Re-solve RHF and re-run PDEP-RPA at a (possibly displaced) geometry and
/// return the TOTAL energy E_RHF + E_c^RPA, the quantity the FD gradient
/// differences.
fn rpa_total_energy(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    reference: &RhfConfig,
    warm: &mut ScfWarmStart,
) -> Result<f64, FerricError> {
    let (rhf, obs, dfbs, _) = solve_reference(mol, obs_basis, aux_basis, op, reference, warm)?;
    let r = run_pdep_rpa(mol, &obs, &dfbs, op, &rhf, rpa_config)?;
    Ok(rhf.energy + r.e_rpa)
}

/// The RPA total energy at the reference geometry and the full RPA nuclear
/// gradient (`rpa_correlation_gradient`, a finite difference of the total
/// energy). Used to drive geometry optimization.
pub fn total_rpa_gradient(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    h: f64,
) -> Result<(f64, Array2<f64>), FerricError> {
    total_rpa_gradient_warm(
        mol,
        obs_basis,
        aux_basis,
        op,
        rpa_config,
        h,
        &mut ScfWarmStart::new(false),
    )
}

/// [`total_rpa_gradient`] through an SCF warm-start carrier: the reference
/// RHF is solved through `warm` (warm-started from the previous geometry the
/// carrier saw, e.g. the previous optimizer step) and the displaced RHFs of
/// the finite difference start from it ([`rpa_correlation_gradient_warm`]).
/// A disabled carrier is exactly [`total_rpa_gradient`].
pub fn total_rpa_gradient_warm(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    h: f64,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>), FerricError> {
    fd_total_gradient(
        mol,
        obs_basis,
        aux_basis,
        op,
        rpa_config,
        FdStep {
            h,
            reference: &RhfConfig::gradient_reference(None),
        },
        warm,
    )
}

/// [`total_rpa_gradient_warm`] at `step`.
fn fd_total_gradient(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    step: FdStep<'_>,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>), FerricError> {
    let (rhf, obs, dfbs, _) = solve_reference(mol, obs_basis, aux_basis, op, step.reference, warm)?;
    let r: PdepRpaResult = run_pdep_rpa(mol, &obs, &dfbs, op, &rhf, rpa_config)?;
    let e_tot = rhf.energy + r.e_rpa;

    let grad = fd_correlation_gradient(mol, obs_basis, aux_basis, op, rpa_config, step, warm)?;
    Ok((e_tot, grad))
}

/// How the RPA nuclear gradient is evaluated (`[rpa] gradient`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RpaGradientMethod {
    /// 3-point central finite difference of `E_RHF + E_c^RPA` with step `h`
    /// (Bohr), [`rpa_correlation_gradient_warm`]: `6 N_atoms` RHF + RPA
    /// energies. `[rpa] gradient = "fd"`.
    FiniteDifference {
        /// Step in Bohr.
        h: f64,
    },
    /// [`crate::gradient_analytic`]: one RHF, one frequency loop and one
    /// Z-vector. Full rank (`trunc_thresh = 0`), dense χ₀, Coulomb only.
    /// `[rpa] gradient = "analytic"`.
    Analytic,
}

impl RpaGradientMethod {
    /// The finite-difference step the CLI and optimizer use, Bohr.
    pub const DEFAULT_FD_STEP: f64 = 5e-4;

    /// Strict parse of `[rpa] gradient`: `"fd"` (step
    /// [`Self::DEFAULT_FD_STEP`]) or `"analytic"`; anything else is an error.
    /// Unset resolves through [`Self::resolve_default`].
    pub fn parse_config_str(s: &str) -> Result<Self, FerricError> {
        match s {
            "fd" => Ok(Self::FiniteDifference {
                h: Self::DEFAULT_FD_STEP,
            }),
            "analytic" => Ok(Self::Analytic),
            other => Err(FerricError::General(format!(
                "[rpa] gradient = {other:?}: expected \"fd\" or \"analytic\""
            ))),
        }
    }

    /// The method an unset `[rpa] gradient` (CLI) or `rpa_gradient` (Python)
    /// resolves to for `cfg` and `op`: [`Self::Analytic`] when
    /// [`crate::gradient_analytic::check_analytic_scope`] accepts the
    /// configuration (full-rank PDEP basis, dense chi0, Coulomb operator),
    /// otherwise the finite-difference gradient at [`Self::DEFAULT_FD_STEP`]
    /// with the reason the analytic route was not used, which callers print
    /// and record in the certificate. An explicit `"analytic"` never falls
    /// back: it raises the same reason as an error.
    pub fn resolve_default(cfg: &PdepRpaConfig, op: Operator) -> (Self, Option<String>) {
        match crate::gradient_analytic::check_analytic_scope(cfg, op) {
            Ok(()) => (Self::Analytic, None),
            Err(e) => (
                Self::FiniteDifference {
                    h: Self::DEFAULT_FD_STEP,
                },
                Some(e.to_string()),
            ),
        }
    }

    /// [`Self::certificate_label`] plus, when the default fell back to finite
    /// differences, why the analytic gradient was not used.
    pub fn certificate_label_with(&self, fallback: Option<&str>) -> String {
        match fallback {
            None => self.certificate_label(),
            Some(why) => format!(
                "{} (default fell back from the analytic gradient: {why})",
                self.certificate_label()
            ),
        }
    }

    /// How the gradient was obtained, for the run certificate.
    pub fn certificate_label(&self) -> String {
        match self {
            Self::Analytic => "analytic RHF + RI-dRPA (Z-vector relaxed densities)".into(),
            Self::FiniteDifference { h } => {
                format!("finite difference of RHF + RPA (h = {h:e} Bohr)")
            }
        }
    }
}

/// How an RPA gradient driver evaluates the gradient and solves the
/// reference RHF it re-solves at each geometry (and, for the finite
/// difference, at each displaced point): the [`RpaGradientMethod`], the
/// reference's J/K digest and shared-primitive kernel setting (CLI `[scf]
/// jk_digest`, `[scf] gc_kernel`) and its other SCF settings. A bare
/// [`RpaGradientMethod`] converts with all of them at their defaults.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RpaGradientRoute {
    /// How the gradient is evaluated.
    pub method: RpaGradientMethod,
    /// The digest of the reference RHF's direct four-centre J/K builds
    /// ([`RhfConfig::jk_digest`]), recorded on the Schwarz bounds the RHF,
    /// and the analytic gradient's response, run on. `None`:
    /// `FERRIC_JK_DIGEST`, then `pair`.
    pub jk_digest: Option<JkDigest>,
    /// The shared-primitive kernel of the reference RHF's rotated direct
    /// J/K walk ([`RhfConfig::gc_kernel`]). `None`: `FERRIC_GC_KERNEL`, then
    /// `off`.
    pub gc_kernel: Option<GcKernel>,
    /// The settings of the reference RHF (convergence, guess, screening, ...).
    pub reference: ReferenceScf,
}

impl RpaGradientRoute {
    /// This route with the reference's J/K digest `digest`.
    pub fn with_jk_digest(mut self, digest: Option<JkDigest>) -> Self {
        self.jk_digest = digest;
        self
    }

    /// This route with the reference's shared-primitive kernel setting.
    pub fn with_gc_kernel(mut self, kernel: Option<GcKernel>) -> Self {
        self.gc_kernel = kernel;
        self
    }

    /// This route with the reference RHF solved on `config`, its `jk_digest`
    /// and `gc_kernel` included.
    ///
    /// # Errors
    ///
    /// An external potential (the RPA gradient has no embedding term) and the
    /// errors of [`ReferenceScf::new`].
    pub fn with_reference(mut self, config: &RhfConfig) -> Result<Self, FerricError> {
        if config.external_potential.is_some() {
            return Err(FerricError::General(
                "the RPA gradient has no embedding term: its reference SCF cannot take an \
                 external potential"
                    .into(),
            ));
        }
        self.reference = ReferenceScf::new(config)?;
        self.jk_digest = config.jk_digest;
        self.gc_kernel = config.gc_kernel;
        Ok(self)
    }

    /// The config of the reference RHF.
    fn reference_config(&self) -> RhfConfig {
        let mut cfg = self.reference.config(None);
        cfg.jk_digest = self.jk_digest.or(cfg.jk_digest);
        cfg.gc_kernel = self.gc_kernel.or(cfg.gc_kernel);
        cfg
    }
}

impl From<RpaGradientMethod> for RpaGradientRoute {
    fn from(method: RpaGradientMethod) -> Self {
        Self {
            method,
            jk_digest: None,
            gc_kernel: None,
            reference: ReferenceScf::default(),
        }
    }
}

/// `(E_RHF + E_c^RPA, dE/dR)` at `mol` by `route` (an [`RpaGradientMethod`]
/// alone, or with the reference's J/K digest), the reference RHF solved
/// through `warm` (see [`total_rpa_gradient_warm`] and
/// [`crate::gradient_analytic::rpa_analytic_gradient_warm`]).
pub fn total_rpa_gradient_by(
    mol: &Molecule,
    obs_basis: &BasisSet,
    aux_basis: &BasisSet,
    op: Operator,
    rpa_config: &PdepRpaConfig,
    route: impl Into<RpaGradientRoute>,
    warm: &mut ScfWarmStart,
) -> Result<(f64, Array2<f64>), FerricError> {
    let route = route.into();
    let reference = &route.reference_config();
    match route.method {
        RpaGradientMethod::FiniteDifference { h } => fd_total_gradient(
            mol,
            obs_basis,
            aux_basis,
            op,
            rpa_config,
            FdStep { h, reference },
            warm,
        ),
        RpaGradientMethod::Analytic => {
            let r = crate::gradient_analytic::analytic_gradient_warm(
                mol, obs_basis, aux_basis, op, rpa_config, reference, warm,
            )?;
            Ok((r.energy, r.gradient))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{QuadratureConfig, QuadratureScheme};
    use ferric_core::basis;

    fn h2o() -> Molecule {
        let xyz = "3\nwater\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n";
        Molecule::parse_xyz(xyz, 0, 1).unwrap()
    }

    fn small_rpa_cfg() -> PdepRpaConfig {
        PdepRpaConfig {
            frozen_core: 0,
            trunc_thresh: 1e-4,
            eigensolver_conv_thresh: 1e-10,
            quadrature: QuadratureConfig {
                scheme: QuadratureScheme::GaussLegendre,
                n_points: 16,
                u0: 0.5,
            },
            ..Default::default()
        }
    }

    /// The unset gradient resolves to the analytic one for a full-rank dense
    /// Coulomb configuration (the default of `[rpa] gradient` and Python's
    /// `rpa_gradient`) and to finite differences, with the reason, for a
    /// truncating PDEP basis or a non-Coulomb operator.
    #[test]
    fn unset_gradient_defaults_to_analytic_and_falls_back_with_a_reason() {
        let full = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..small_rpa_cfg()
        };
        let (m, why) = RpaGradientMethod::resolve_default(&full, Operator::coulomb());
        assert_eq!(m, RpaGradientMethod::Analytic);
        assert!(why.is_none());

        let (m, why) = RpaGradientMethod::resolve_default(&small_rpa_cfg(), Operator::coulomb());
        assert_eq!(
            m,
            RpaGradientMethod::FiniteDifference {
                h: RpaGradientMethod::DEFAULT_FD_STEP
            }
        );
        let why = why.expect("a truncating basis must say why");
        assert!(why.contains("trunc_thresh"), "{why}");
        assert!(m
            .certificate_label_with(Some(&why))
            .contains("default fell back from the analytic gradient"));

        let (m, why) = RpaGradientMethod::resolve_default(&full, Operator::erf(0.4));
        assert!(matches!(m, RpaGradientMethod::FiniteDifference { .. }));
        assert!(why.expect("non-Coulomb must say why").contains("Coulomb"));
    }

    /// Warm vs cold FD RPA gradient against `2 K n density_conv / h`
    /// (`rpa_correlation_gradient_warm` docs). `K` (Hartree per unit
    /// `|δD|_F`) is measured at the reference along the SCF's own convergence
    /// direction: E_RHF + E_c^RPA from a loose (1e-4) and a tight (1e-10)
    /// RHF, over the Frobenius norm of their density difference. Full-rank
    /// PDEP so no truncation decision can differ between the two runs.
    #[test]
    fn warm_rpa_gradient_matches_cold_within_the_scf_noise_bound() {
        let mol = h2o();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let cfg = PdepRpaConfig {
            trunc_thresh: 0.0,
            ..small_rpa_cfg()
        };
        let h = 5e-4;
        let (e_c, g_c) = total_rpa_gradient(&mol, &obs_bs, &aux_bs, op, &cfg, h).unwrap();
        let mut warm = ScfWarmStart::new(true);
        let (e_w, g_w) =
            total_rpa_gradient_warm(&mol, &obs_bs, &aux_bs, op, &cfg, h, &mut warm).unwrap();

        let ctx = ParallelContext::default();
        let obs = PreparedBasis::new(&mol, &obs_bs).unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_bs).unwrap();
        let bounds = SchwarzBounds::compute(op, &obs).unwrap();
        let at = |dc: f64| {
            let rhf_cfg = RhfConfig::default().with_density_conv(dc);
            let rhf = ferric_scf::rhf::solve_rhf(&ctx, &mol, &obs, op, &bounds, &rhf_cfg).unwrap();
            let r = run_pdep_rpa(&mol, &obs, &dfbs, op, &rhf, &cfg).unwrap();
            (rhf.energy + r.e_rpa, rhf.density_total)
        };
        let ((e_loose, d_loose), (e_tight, d_tight)) = (at(1e-4), at(1e-10));
        let dd = (&d_loose - &d_tight).mapv(|v| v * v).sum().sqrt();
        let k = (e_loose - e_tight).abs() / dd;
        let n = obs.nbasis() as f64;
        let bound = 2.0 * k * n * 1e-9 / h;
        let dg = (&g_w - &g_c).mapv(f64::abs).fold(0.0f64, |a, &b| a.max(b));
        let recs = warm.records();
        let (iw, nw) = (recs.iter().map(|r| r.iterations).sum::<usize>(), recs.len());
        eprintln!(
            "H2O/STO-3G RPA FD gradient: |g_warm - g_cold|_max {dg:.2e} (bound {bound:.2e}, \
             K {k:.3e}); |dE| {:.2e}; warm SCF iterations {iw} over {nw} SCFs",
            (e_w - e_c).abs()
        );
        assert!(dg <= bound, "|g_warm - g_cold| {dg:e} > bound {bound:e}");
        // The reference RHF (cold, first geometry) is bit-identical.
        assert_eq!(e_w.to_bits(), e_c.to_bits());
        // Reference + 6N displacements, every displacement warm from the reference.
        assert_eq!(nw, 1 + 6 * mol.atoms.len());
        assert!(recs[1..]
            .iter()
            .all(|r| r.cold.is_none() && !r.retried_cold));
        assert!(dg > 0.0, "warm and cold gradients are bit-identical");
    }

    #[test]
    fn test_rpa_gradient_translational_invariance() {
        // Sum of forces over all atoms must vanish in each Cartesian direction.
        // This is a property of any geometry-derived gradient regardless of accuracy.
        let mol = h2o();
        let obs_bs = basis::bundled("sto-3g").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let cfg = small_rpa_cfg();
        let grad = rpa_correlation_gradient(&mol, &obs_bs, &aux_bs, op, &cfg, 5e-4).unwrap();
        eprintln!("H2O/STO-3G RPA correlation gradient:");
        for (a, row) in grad.outer_iter().enumerate() {
            eprintln!(
                "  atom {a}: [{:+.6e}, {:+.6e}, {:+.6e}]",
                row[0], row[1], row[2]
            );
        }
        for c in 0..3 {
            let s: f64 = (0..3).map(|a| grad[(a, c)]).sum();
            assert!(s.abs() < 1e-6, "trans-invariance coord {c}: sum={s:.3e}");
        }
    }

    #[test]
    #[ignore] // ~1-2 min runtime
    fn test_rpa_gradient_h2o_ccpvdz_vs_fd() {
        // Self-consistency check: the FD gradient at h=5e-4 should
        // reproduce itself to round-off at h=2.5e-4 (Richardson convergence).
        let mol = h2o();
        let obs_bs = basis::bundled("cc-pvdz").unwrap();
        let aux_bs = basis::bundled("cc-pvdz-ri").unwrap();
        let op = Operator::coulomb();
        let cfg = small_rpa_cfg();
        let g1 = rpa_correlation_gradient(&mol, &obs_bs, &aux_bs, op, &cfg, 5e-4).unwrap();
        let g2 = rpa_correlation_gradient(&mol, &obs_bs, &aux_bs, op, &cfg, 2.5e-4).unwrap();
        eprintln!("=== H2O/cc-pVDZ RPA correlation gradient, FD step convergence ===");
        let mut max = 0.0_f64;
        for a in 0..3 {
            for c in 0..3 {
                let d = (g1[(a, c)] - g2[(a, c)]).abs();
                max = max.max(d);
                eprintln!(
                    "  atom={a} coord={c}: h=5e-4 {:+.8} h=2.5e-4 {:+.8} diff {:.2e}",
                    g1[(a, c)],
                    g2[(a, c)],
                    d
                );
            }
        }
        eprintln!("  max diff = {:.2e}", max);
        assert!(max < 5e-5, "FD convergence failed: {max:.2e}");
    }
}
