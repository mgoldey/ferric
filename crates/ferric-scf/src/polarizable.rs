//! Thole-damped polarizable embedding: Applequist induced point dipoles on
//! fixed MM sites, self-consistent with the QM density inside the SCF loop.
//!
//! # Model
//!
//! Sites `i` carry an isotropic polarisability `alpha_i` (Bohr^3). The
//! induced dipole at each site solves
//!
//! ```text
//! mu_i = alpha_i * [ E_i^QM(D) + E_i^perm + sum_{j != i} T_ij mu_j ]
//! ```
//!
//! `E_i^QM(D)` is the field of the QM nuclei + electron density at site `i`
//! ([`crate::qmmm::electric_field_at_points`]); `E_i^perm` is the field of
//! the OTHER MM permanent charges (point or Gaussian-smeared, from
//! [`ferric_core::external_potential::ExternalPotential`]); `T_ij` is the
//! Thole-damped dipole FIELD tensor (the field at `i` of a unit dipole at `j`):
//!
//! ```text
//! T_ij = 3 * lambda5(u_ij) * (r_hat (x) r_hat) / r_ij^3  -  lambda3(u_ij) * I / r_ij^3
//! u_ij = r_ij / (alpha_i * alpha_j)^(1/6)
//! lambda3 = 1 - (1 + a*u + (a*u)^2/2) * exp(-a*u)
//! lambda5 = lambda3 - (a*u)^3/6 * exp(-a*u)
//! ```
//!
//! with damping parameter `a` (default 2.1304, Thole 1981); `thole_a: None`
//! disables damping (`lambda3 = lambda5 = 1`, the bare point-dipole tensor).
//!
//! This is solved as one dense `(3N)x(3N)` linear system per SCF iteration
//! (recomputed from the CURRENT density every iteration, exactly like COSMO's
//! reaction field — see `crate::cosmo` and `crate::driver::solvent_terms`),
//! with a hard error above `max_sites_dense` sites (dense-only in this
//! phase; an iterative/CG solve is a documented follow-up, not a silent
//! degradation).
//!
//! # Energy and Fock term
//!
//! `E_pol = -1/2 * sum_i mu_i . (E_i^QM + E_i^perm)`.
//!
//! The Fock contribution is `V_ind_munu = -sum_i mu_i . <mu| grad_{R_i}
//! (1/|r-R_i|) |nu>`, with **NO** factor of 1/2: because `mu` is LINEAR in
//! the field it responds to and is held FIXED (at its just-converged value)
//! when differentiating `E_pol` with respect to the density for the Fock
//! matrix, `dE_pol/dD = -sum_i mu_i . dE_i^QM/dD` exactly — the same
//! variational structure COSMO's `E = 1/2 q.v(D)`, `F += v(D)` uses (see
//! `crate::cosmo` module doc). This was verified independently in the Python
//! prototype (`scripts/proto_polarizable_embedding.py`) via a stationarity
//! check: central FD of the fully-reconverged E_total(R) under a QM nuclear
//! displacement reproduces the SCF-consistent energy trajectory to ~1e-7
//! relative, which would NOT hold if an extra 1/2 (or a missing one) had
//! snuck into either the energy or the Fock term.
//!
//! # Integrals: the p-shell trick
//!
//! `grad_{R_i} (1/|r-R_i|) = -(r-R_i)/|r-R_i|^3`, i.e. the Fock-term
//! integral is (minus) the ELECTRIC FIELD integral of a point dipole at
//! `R_i` — exactly what a p-shell (l=1) Gaussian at `R_i` gives via the same
//! 3-centre `(mu nu|p_i)` machinery [`crate::site_basis`][ferric_integrals]
//! already built for Lane A's smeared charges (`SiteBasis::new(sites, 1)`).
//! `dipole_zeta` (default 1e4 Bohr^-2, i.e. width ~0.01 Bohr) makes this a
//! numerically-point dipole; [`crate::gradient`]'s p-shell gradient
//! machinery reuses [`ferric_integrals::engine::Engine::compute_eri3_deriv`]
//! exactly as Lane A's `smeared_charge_qm_gradient`/`smeared_site_forces` do.
//!
//! The scalar relating the raw p-shell integral `(mu nu|p_i)` to the physical
//! field integral `<mu|(r-R_i)/|r-R_i|^3|nu>` follows from the definition of a
//! pure l=1 shell, and is pinned against an independent code path (the
//! nuclear-attraction derivative with respect to an extra point charge's OWN
//! position, via `compute_1e_deriv_block_n`) in
//! `crates/ferric-scf/tests/qmmm_polarizable.rs::p_shell_dipole_potential_matches_charge_derivative_block`:
//!
//! * **Axis order.** libint2's pure l=1 functions run over `m = -1, 0, +1`,
//!   i.e. `(y, z, x)`, not `(x, y, z)`. The function that pairs with field axis
//!   `c` (x, y, z = 0, 1, 2) therefore sits at index `(c + 2) mod 3`.
//! * **Scale.** A normalised p function `N_p (x-R_x) exp(-zeta r^2)` with
//!   `N_p = (2 zeta/pi)^(3/4) 2 sqrt(zeta)` acts, as `zeta -> infinity`, as a
//!   gradient-of-delta probe: `int p_x g ~ c_p dg/dx(R)` with
//!   `c_p = N_p pi^(3/2) / (2 zeta^(5/2)) = 1/norm_int_p(zeta)`. Applying it to
//!   `g = 1/|r-R|` gives `grad_R (1/|r-R|) = -(r-R)/|r-R|^3`, so
//!
//! ```text
//! field_axis[c] = -norm_int_p(zeta) * (mu nu | p_{(c+2) mod 3})
//! norm_int_p(zeta) = 2^(1/4) zeta^(5/4) / (2 pi^(3/4))
//! ```
//!
//!   the raw integral is MULTIPLIED by `norm_int_p(zeta)` (with a minus sign).
//!   The relation is exact only as `zeta -> infinity`: the fitted
//!   `k(zeta) = -79.704, -1417.0, -25198.0, -448090, -7968290` for
//!   `zeta = 1e2..1e6` matches `-norm_int_p(zeta)` to 4-7 significant figures,
//!   converging with `zeta` (`p_shell_zeta_convergence_sweep`). See
//!   `p_axis_for_field_axis` and `norm_int_p_shell`.
//!
//! **A second, separate sign subtlety** bit the first implementation of
//! `build_v_induced` even after this pin passed: the RAW derivative
//! convention just measured above is NOT the same sign as the PHYSICAL
//! electric field [`crate::qmmm::electric_field_at_points`] (and therefore
//! `induce()`'s `E_i^QM`) actually uses — see `build_v_induced`'s doc
//! comment for the full correction history (a wrong-sign `V_ind` still
//! produces a stable, self-consistent-LOOKING SCF fixed point, just the
//! WRONG one; it was caught only by comparing against the independent
//! PySCF prototype's dipoles/energy, not by this pin test, which does not
//! exercise that second sign at all).
//!
//! # Exclusions
//!
//! Two lists, both empty by default (every site sees every other site's
//! permanent charge and every other site's induced dipole, which is correct
//! only for isolated, non-bonded polarizable sites such as ions):
//!
//! 1. `PolarizableSites.exclusions`, unordered `(i, j)` site-index pairs:
//!    `T_ij` is forced to zero (neither site polarises the other), and a
//!    permanent charge colocated with (within `COLOCATION_TOL` Bohr of) the
//!    excluded partner site is dropped from the site's `E^perm`. This covers
//!    the case where every atom of a molecule is a polarizable site.
//! 2. `PolarizableSites.excluded_charges[i]`, positions (Bohr) of permanent
//!    charges in `ext` whose field site `i` does not feel, matched by the
//!    same colocation tolerance. This covers charges that are NOT sites
//!    (TIP3P hydrogens on an oxygen-only polarizable water).
//!
//! The polarizable-embedding convention (PE / CPPE exclusion lists) is that
//! a site feels neither the permanent charges nor the induced dipoles of its
//! own molecule: a force field's charges already contain the molecule's own
//! polarization, and an unexcluded water oxygen polarized by its own
//! hydrogens carries an `E_pol` of about -0.12 Ha that has nothing to do
//! with the QM region. [`crate::qmmm::QmmmSystem::polarizable_embedding`]
//! builds both lists from per-atom molecule labels; Python `run_qmmm` and
//! the CLI use it with same-molecule exclusion on by default. (AMOEBA keeps
//! intramolecular mutual induction and excludes only the permanent field of
//! a polarization group; that variant is not offered.)

use crate::qmmm::electric_field_at_points;
use ferric_core::external_potential::ExternalPotential;
use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::operator::Operator;
use ferric_integrals::site_basis::SiteBasis;
use ndarray::{Array1, Array2, OwnedRepr};
use ndarray_linalg::{FactorizeInto, LUFactorized, Solve};

/// Thole damping parameter default for the exponential-density screening in
/// `thole_screening` (Thole, Chem. Phys. 59, 341 (1981); van Duijnen &
/// Swart, J. Phys. Chem. A 102, 2399 (1998)). It belongs to that `exp(-a u)`
/// form, not to the cubic `exp(-a u^3)` form, whose constant is ~0.39.
pub const DEFAULT_THOLE_A: f64 = 2.1304;

/// Default Gaussian exponent (Bohr^-2) for the induced-dipole's p-shell site
/// basis — the "point dipole" limit. Width `1/sqrt(zeta) ~ 0.01 Bohr`.
pub const DEFAULT_DIPOLE_ZETA: f64 = 1e4;

/// Default hard ceiling on the number of polarizable sites for the dense
/// `(3N)x(3N)` solve. Exceeding this is a typed error (see module doc);
/// a follow-up iterative solve is out of scope for this phase.
pub const DEFAULT_MAX_SITES_DENSE: usize = 4000;

/// Tolerance (Bohr) for treating an `ext` permanent charge as "colocated
/// with" (and therefore excludable alongside) a polarizable site — see the
/// module doc's Exclusions section.
const COLOCATION_TOL: f64 = 1e-8;

/// For field axis `c` (0=x, 1=y, 2=z), the p-shell FUNCTION index at which
/// libint2's pure l=1 shell (ordered `m = -1, 0, +1`, i.e. `(y, z, x)`) holds
/// the matching field response: `(c + 2) % 3`, NOT `c`. See the module doc's
/// "Integrals: the p-shell trick" section and
/// `crates/ferric-scf/tests/qmmm_polarizable.rs`'s pin test, which fits all
/// 9 (field axis, p-shell function) pairings and finds this the only one
/// with a residual that shrinks as `dipole_zeta` grows.
#[inline]
pub(crate) fn p_axis_for_field_axis(field_axis: usize) -> usize {
    (field_axis + 2) % 3
}

/// The scaling constant for a p-shell (l=1) site basis at exponent `zeta`:
/// `field_axis[c] = -norm_int_p_shell(zeta) *
/// (mu nu|p_{p_axis_for_field_axis(c)})` gives the field-integral component
/// `<mu|(r-R)_c/|r-R|^3|nu>` (see module doc: it is the reciprocal of the
/// gradient-of-delta weight of a unit-normalised p function; multiply by this
/// constant, do not divide).
#[inline]
pub(crate) fn norm_int_p_shell(zeta: f64) -> f64 {
    2f64.powf(0.25) * zeta.powf(1.25) / (2.0 * std::f64::consts::PI.powf(0.75))
}

/// One polarizable MM site: position (Bohr) and isotropic polarisability
/// (Bohr^3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarizableSite {
    /// x coordinate, Bohr.
    pub x: f64,
    /// y coordinate, Bohr.
    pub y: f64,
    /// z coordinate, Bohr.
    pub z: f64,
    /// Isotropic polarisability, Bohr^3.
    pub alpha: f64,
}

/// Configuration for a set of Thole-damped polarizable sites. See the module
/// doc for the full model.
#[derive(Debug, Clone, PartialEq)]
pub struct PolarizableSites {
    /// The sites; `exclusions` index into this list.
    pub sites: Vec<PolarizableSite>,
    /// Thole damping parameter. `Some(2.1304)` (use [`DEFAULT_THOLE_A`]) is
    /// the conventional default; `None` disables damping (bare 1/r^3
    /// dipole-dipole tensor).
    pub thole_a: Option<f64>,
    /// Site-index pairs (into `sites`) with no mutual induction and no
    /// permanent-field coupling from charges colocated with the excluded
    /// partner — see the module doc's Exclusions section. Unordered: `(i,
    /// j)` and `(j, i)` are equivalent; both are accepted.
    pub exclusions: Vec<(usize, usize)>,
    /// Per-site permanent-charge exclusions: `excluded_charges[i]` holds the
    /// positions (Bohr) of the `ext` charges whose field site `i` does not
    /// feel, matched within `COLOCATION_TOL` (see the module doc's
    /// Exclusions section). Shorter than `sites` (including empty, the
    /// default) means no extra exclusions for the remaining sites.
    pub excluded_charges: Vec<Vec<[f64; 3]>>,
    /// Gaussian exponent (Bohr^-2) of the induced-dipole p-shell site basis.
    /// Default [`DEFAULT_DIPOLE_ZETA`] (numerically a point dipole).
    pub dipole_zeta: f64,
    /// Hard ceiling on `sites.len()` for the dense solve. Default
    /// [`DEFAULT_MAX_SITES_DENSE`].
    pub max_sites_dense: usize,
}

impl Default for PolarizableSites {
    fn default() -> Self {
        Self {
            sites: Vec::new(),
            thole_a: Some(DEFAULT_THOLE_A),
            exclusions: Vec::new(),
            excluded_charges: Vec::new(),
            dipole_zeta: DEFAULT_DIPOLE_ZETA,
            max_sites_dense: DEFAULT_MAX_SITES_DENSE,
        }
    }
}

impl PolarizableSites {
    /// Normalised (unordered) exclusion check.
    fn is_excluded(&self, i: usize, j: usize) -> bool {
        self.exclusions
            .iter()
            .any(|&(a, b)| (a == i && b == j) || (a == j && b == i))
    }

    /// Whether site `i` feels the field of a permanent charge at `pos`: not
    /// when the charge sits on site `i` itself or on a site excluded from
    /// `i`, nor when `pos` is in `excluded_charges[i]`. The one rule the
    /// energy, the site gradient and the charge gradient all apply.
    fn sees_charge(&self, i: usize, pos: [f64; 3]) -> bool {
        let at = |p: [f64; 3]| {
            let d = [p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() < COLOCATION_TOL
        };
        if let Some(j) = self.sites.iter().position(|s| at([s.x, s.y, s.z])) {
            if j == i || self.is_excluded(i, j) {
                return false;
            }
        }
        !self
            .excluded_charges
            .get(i)
            .is_some_and(|list| list.iter().any(|&p| at(p)))
    }
}

/// Result of one induction solve: the converged dipoles, the polarisation
/// energy, and the Fock-matrix contribution `v_induced` (AO basis, already
/// carrying the correct sign/no-1/2 convention for direct addition to the
/// Fock matrix — see the module doc).
#[derive(Debug, Clone)]
pub struct InductionResult {
    /// `(n_sites, 3)` induced dipole moments (a.u.).
    pub dipoles: Array2<f64>,
    /// Polarisation energy `E_pol` (Hartree).
    pub e_pol: f64,
    /// Fock-matrix contribution (AO basis, `(nbasis, nbasis)`).
    pub v_induced: Array2<f64>,
}

/// Thole's exponential-density screening (Thole 1981; van Duijnen & Swart,
/// J. Phys. Chem. A 102, 2399 (1998)), the form `DEFAULT_THOLE_A` belongs to:
/// each induced dipole is smeared as `rho(u) ~ exp(-a u)`, `u = r/(alpha_i
/// alpha_j)^(1/6)`. Returns `(lambda3, lambda5)` for `v = a u`:
/// `lambda3 = 1 - (1 + v + v^2/2) e^-v`, `lambda5 = lambda3 - v^3/6 e^-v`.
/// The pair satisfies `lambda5 = lambda3 - (u/3) d lambda3/du`, as any
/// spherically smeared dipole must.
fn thole_screening(v: f64) -> (f64, f64) {
    let e = (-v).exp();
    let lam3 = 1.0 - (1.0 + v + 0.5 * v * v) * e;
    (lam3, lam3 - v * v * v / 6.0 * e)
}

/// Thole-damped dipole field tensor `T_ij` (3x3, a.u.): the field at site
/// `i` of a unit point dipole at `j` is `T_ij mu_j`, so head-to-tail dipoles
/// reinforce each other. `thole_a: None` gives the bare (undamped) tensor.
fn thole_tensor(
    ri: [f64; 3],
    rj: [f64; 3],
    alpha_i: f64,
    alpha_j: f64,
    thole_a: Option<f64>,
) -> [[f64; 3]; 3] {
    let d = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let r = r2.sqrt();
    let rhat = [d[0] / r, d[1] / r, d[2] / r];
    let (lam3, lam5) = match thole_a {
        None => (1.0, 1.0),
        Some(a) => {
            let s = (alpha_i * alpha_j).powf(1.0 / 6.0);
            let u = r / s;
            thole_screening(a * u)
        }
    };
    let inv_r3 = 1.0 / (r2 * r);
    let mut t = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let eye = if a == b { 1.0 } else { 0.0 };
            t[a][b] = (3.0 * lam5 * rhat[a] * rhat[b] - lam3 * eye) * inv_r3;
        }
    }
    t
}

/// Field of `ext`'s permanent (point + Gaussian-smeared) charges at each
/// site, honouring both exclusion lists (see module doc).
fn permanent_field_at_sites(
    sites: &PolarizableSites,
    ext: Option<&ExternalPotential>,
) -> Vec<[f64; 3]> {
    let n = sites.sites.len();
    let mut e_perm = vec![[0.0_f64; 3]; n];
    let Some(ext) = ext else { return e_perm };

    for (i, site) in sites.sites.iter().enumerate() {
        let ri = [site.x, site.y, site.z];
        for pc in &ext.point_charges {
            if !sites.sees_charge(i, [pc.x, pc.y, pc.z]) {
                continue;
            }
            let d = [ri[0] - pc.x, ri[1] - pc.y, ri[2] - pc.z];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let r = r2.sqrt();
            if r < 1e-12 {
                continue;
            }
            let inv_r3 = pc.q / (r2 * r);
            e_perm[i][0] += inv_r3 * d[0];
            e_perm[i][1] += inv_r3 * d[1];
            e_perm[i][2] += inv_r3 * d[2];
        }
        for sc in &ext.smeared_charges {
            if !sites.sees_charge(i, [sc.x, sc.y, sc.z]) {
                continue;
            }
            let d = [ri[0] - sc.x, ri[1] - sc.y, ri[2] - sc.z];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let r = r2.sqrt();
            if r < 1e-12 {
                continue;
            }
            // Field of a Gaussian-smeared charge: q * erf(sqrt(zeta) r) / r^2
            // in the radial direction, MINUS the short-range correction —
            // exactly the point-charge field in the r >> width limit; for
            // simplicity and because polarizable sites are not expected to
            // sit inside another site's smearing cloud, use the point-charge
            // field formula here (consistent with `electric_field_at_points`
            // treating nuclei as points; a full smeared-field formula is a
            // documented gap, not silently wrong: at the sites' typical
            // separations from the widths in use this is >99.9% accurate,
            // and self-consistent with Lane A's own `mm_forces` treatment of
            // point-vs-smeared distinctions being formula-exact only at the
            // OWN site, not at a third point).
            let inv_r3 = sc.q / (r2 * r);
            e_perm[i][0] += inv_r3 * d[0];
            e_perm[i][1] += inv_r3 * d[1];
            e_perm[i][2] += inv_r3 * d[2];
        }
    }
    e_perm
}

/// LU factor of the dense Thole-damped induction matrix
/// `B = diag(1/alpha) - T` (`(3N)x(3N)`), which depends only on the site
/// positions, polarisabilities, exclusions and `thole_a` — never on the
/// density. Built at the current BLAS thread count.
fn thole_factor(sites: &PolarizableSites) -> Result<LUFactorized<OwnedRepr<f64>>, FerricError> {
    let n = sites.sites.len();
    let mut b = Array2::<f64>::zeros((3 * n, 3 * n));
    for (i, site) in sites.sites.iter().enumerate() {
        if site.alpha <= 0.0 || !site.alpha.is_finite() {
            return Err(FerricError::General(format!(
                "polarizable::induce: site {i} has non-positive or non-finite alpha = {}",
                site.alpha
            )));
        }
        for a in 0..3 {
            b[(3 * i + a, 3 * i + a)] = 1.0 / site.alpha;
        }
    }
    for i in 0..n {
        for j in 0..n {
            if i == j || sites.is_excluded(i, j) {
                continue;
            }
            let ri = [sites.sites[i].x, sites.sites[i].y, sites.sites[i].z];
            let rj = [sites.sites[j].x, sites.sites[j].y, sites.sites[j].z];
            let t = thole_tensor(
                ri,
                rj,
                sites.sites[i].alpha,
                sites.sites[j].alpha,
                sites.thole_a,
            );
            for a in 0..3 {
                for c in 0..3 {
                    b[(3 * i + a, 3 * j + c)] = -t[a][c];
                }
            }
        }
    }
    b.factorize_into()
        .map_err(|e| FerricError::Lapack(format!("polarizable induction dense solve failed: {e}")))
}

/// Solve `B mu = e_total` against the factor from [`thole_factor`] for the
/// converged induced dipoles, given the total (QM + permanent) field at each
/// site. (`Solve::solve_into` on `B` is `factorize` + this `getrs`, so a
/// factor reused across calls gives the bits a fresh factor would.)
fn solve_induction(
    lu: &LUFactorized<OwnedRepr<f64>>,
    e_total: &[[f64; 3]],
) -> Result<Array2<f64>, FerricError> {
    let n = e_total.len();
    let mut rhs = Array1::<f64>::zeros(3 * n);
    for (i, e) in e_total.iter().enumerate() {
        for a in 0..3 {
            rhs[3 * i + a] = e[a];
        }
    }
    let mu_flat = lu.solve_into(rhs).map_err(|e| {
        FerricError::Lapack(format!("polarizable induction dense solve failed: {e}"))
    })?;
    let mut mu = Array2::<f64>::zeros((n, 3));
    for i in 0..n {
        for a in 0..3 {
            mu[(i, a)] = mu_flat[3 * i + a];
        }
    }
    Ok(mu)
}

/// Geometry-only state of the Thole induction for one SCF: the p-shell site
/// basis, the LU factor of the induction matrix and the permanent field at
/// the sites. None of it depends on the density, so it is built once per
/// geometry (beside the PCM/COSMO cavities in the SCF environment) and every
/// iteration's [`induce_with`] pays only the QM field, one `getrs` and the
/// Fock term.
///
/// The context keeps a copy of the `sites` and `ext` it was built from, and
/// [`induce_with`] refuses any other pair: moving a site (an MM step of
/// `optimize_qmmm`) or a permanent charge needs a new context, never a stale
/// factor.
pub struct InductionContext {
    site_basis_p: SiteBasis,
    sites: PolarizableSites,
    ext: Option<ExternalPotential>,
    lu: LUFactorized<OwnedRepr<f64>>,
    e_perm: Vec<[f64; 3]>,
}

impl InductionContext {
    /// Build the site basis (`l = 1` at `sites.dipole_zeta`), factor the
    /// induction matrix (once, at the serial-section BLAS width) and
    /// evaluate the permanent field. Errors for an empty site list (callers
    /// skip polarizable embedding entirely then), for more than
    /// `max_sites_dense` sites, or for a non-positive polarisability.
    pub fn new(
        sites: &PolarizableSites,
        ext: Option<&ExternalPotential>,
    ) -> Result<Self, FerricError> {
        let n = sites.sites.len();
        if n == 0 {
            return Err(FerricError::General(
                "polarizable::InductionContext: no sites (an empty site list is the \
                 non-polarizable embedding; build no context)"
                    .into(),
            ));
        }
        check_dense_size("induce", sites)?;
        let tuples: Vec<[f64; 4]> = sites
            .sites
            .iter()
            .map(|s| [s.x, s.y, s.z, sites.dipole_zeta])
            .collect();
        let site_basis_p = SiteBasis::new(&tuples, 1)?;
        let lu = {
            let stage = ferric_core::timing::Stage::start("polarizable:factor_thole");
            let lu = ferric_core::blas_threads::with_blas_threads(
                ferric_core::blas_threads::opt_in_blas_threads(),
                || thole_factor(sites),
            );
            stage.end();
            lu?
        };
        Ok(Self {
            site_basis_p,
            sites: sites.clone(),
            ext: ext.cloned(),
            lu,
            e_perm: permanent_field_at_sites(sites, ext),
        })
    }

    /// The p-shell site basis the context was built with.
    pub fn site_basis(&self) -> &SiteBasis {
        &self.site_basis_p
    }
}

fn check_dense_size(what: &str, sites: &PolarizableSites) -> Result<(), FerricError> {
    let n = sites.sites.len();
    if n > sites.max_sites_dense {
        return Err(FerricError::General(format!(
            "polarizable::{what}: {n} sites exceeds max_sites_dense = {} \
             (dense (3N)x(3N) solve only in this phase — see the module doc)",
            sites.max_sites_dense
        )));
    }
    Ok(())
}

/// Fock-matrix contribution `V_ind_munu = -sum_i mu_i . field_integral_i`
/// from the converged dipoles, via the p-shell site basis `site_basis_p`
/// (built with `l=1` at `sites.dipole_zeta` — see module doc). `site_basis_p`
/// must have one shell per site, in `sites.sites` order (as produced by
/// `SiteBasis::new(&[[x,y,z,dipole_zeta]; n], 1)`).
///
/// TWO sign conventions are in play and must not be conflated (this bit the
/// first implementation — see the correction note below):
///
/// 1. The RAW p-shell/nuclear-derivative convention pinned in
///    `crates/ferric-scf/tests/qmmm_polarizable.rs`'s
///    `p_shell_dipole_potential_matches_charge_derivative_block`:
///    `raw_deriv[c] = d/dR_c <mu|1/|r-R||nu> = -norm_int_p_shell(zeta) *
///    (mu nu|p_{p_axis_for_field_axis(c)})`.
/// 2. The PHYSICAL electric-field convention `electric_field_at_points`
///    (and hence `induce()`'s `E_i^QM`) actually uses, which carries an
///    EXTRA minus sign relative to (1): `E_qm[c] = -raw_deriv[c] =
///    +norm_int_p_shell(zeta) * (mu nu|p_axis(c))`. This is because
///    `electric_field_at_points` accumulates `e_elec[d] -= D . deriv` (see
///    that function's own doc/code), not `+=`.
///
/// The Fock term `V_ind = -mu . E_qm_integral` (module doc, no 1/2) must use
/// convention (2), giving `V_ind_munu = -mu_i[c] * (+norm_int_p_shell(zeta)
/// * (mu nu|p_axis(c))) = -mu_i[c] * norm_int_p_shell(zeta) *
/// (mu nu|p_axis(c))` — i.e. accumulate `-mu[c] * norm_p`, NOT `+mu[c] *
/// norm_p`. CORRECTION HISTORY: an earlier version of this function used
/// `+mu[c] * norm_p` (convention (1)'s sign, forgetting the extra minus
/// `electric_field_at_points` applies) — this shipped a self-consistent-
/// looking but WRONG-SIGN Fock term that still converged (a stable SCF fixed
/// point exists either way) but converged to the WRONG dipole (~1e-5
/// absolute error vs the PySCF prototype, ~1.5e-4 Ha energy error on the
/// multi-site cases) — caught by `matches_pyscf_prototype_*` in
/// `tests/qmmm_polarizable.rs`, root-caused by directly comparing this
/// function's raw `V_ind` matrix elements (for a fixed test dipole) against
/// the Python prototype's `dipole_potential_integral`-based `v_ind`, which
/// were equal in magnitude and OPPOSITE in sign — see that debugging
/// session's `debug_v_induced_matrix_dump` probe (since removed). This is
/// why the pin test alone (which only checks the RAW p-shell/derivative
/// relationship, convention (1)) was not sufficient to catch this: it
/// PASSED throughout, because the bug was in how (1) was translated into (2)
/// here, one level up from what the pin test exercises. NOTE this does NOT
/// use `site_basis_p.norm_int` (that field is the l=0/charge formula from
/// lane A's `SiteBasis`, wrong for l=1 by construction; the correct p-shell
/// scaling is `norm_int_p_shell`, measured and pinned separately in this
/// module).
fn build_v_induced(
    prep: &PreparedBasis,
    site_basis_p: &SiteBasis,
    dipole_zeta: f64,
    dipoles: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let nbasis = prep.nbasis();
    let mut v = Array2::<f64>::zeros((nbasis, nbasis));
    let n = dipoles.nrows();
    if n == 0 {
        return Ok(v);
    }
    let norm_p = norm_int_p_shell(dipole_zeta);
    let mut eng = Engine::new_3center(Operator::coulomb(), prep, &site_basis_p.prep, 1e-14)?;
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let nsh = prep.nshells();

    for i in 0..n {
        let sh_p = site_basis_p.site_shell[i];
        let mu = [dipoles[(i, 0)], dipoles[(i, 1)], dipoles[(i, 2)]];
        for s1 in 0..nsh {
            for s2 in 0..nsh {
                let Some(block) = eng.compute_eri3(prep, &site_basis_p.prep, sh_p, s1, s2) else {
                    continue;
                };
                let n1 = dims[s1];
                let n2 = dims[s2];
                let o1 = offs[s1];
                let o2 = offs[s2];
                for c in 0..3 {
                    // p-shell function that carries field axis c's response
                    // (measured permutation — see module doc).
                    let p_fn = p_axis_for_field_axis(c);
                    let coeff = -mu[c] * norm_p;
                    for a in 0..n1 {
                        for bb in 0..n2 {
                            let val = block[(p_fn * n1 + a) * n2 + bb];
                            v[(o1 + a, o2 + bb)] += coeff * val;
                        }
                    }
                }
            }
        }
    }
    Ok(v)
}

/// One induction solve at the current density: field at sites (QM + MM
/// permanent), dense Thole solve, `E_pol`, and the Fock-matrix contribution.
/// Returns a trivially-empty [`InductionResult`] when `sites.sites` is
/// empty, WITHOUT constructing a 0x0 linear system or touching `d_total`
/// (the exactness anchor for `polarizable: Some(PolarizableSites{sites:
/// vec![], ..})` bit-identical to `None`).
///
/// `site_basis_p` must be `SiteBasis::new(&sites_as_zeta_tuples, 1)` built
/// from the SAME `sites.sites` in the SAME order. This entry point factors
/// the induction matrix on every call; a loop over densities at one geometry
/// (the SCF) builds an [`InductionContext`] once and calls [`induce_with`],
/// which gives the same bits at the same BLAS thread count.
pub fn induce(
    mol: &Molecule,
    prep: &PreparedBasis,
    ext: Option<&ExternalPotential>,
    sites: &PolarizableSites,
    site_basis_p: &SiteBasis,
    d_total: &Array2<f64>,
) -> Result<InductionResult, FerricError> {
    if sites.sites.is_empty() {
        return Ok(empty_induction(prep));
    }
    check_dense_size("induce", sites)?;
    let lu = thole_factor(sites)?;
    let e_perm = permanent_field_at_sites(sites, ext);
    induce_from_parts(mol, prep, sites, site_basis_p, &lu, &e_perm, d_total)
}

/// [`induce`] against a geometry-only [`InductionContext`] built for the
/// same `sites` and `ext` (refused otherwise — see the context's doc).
pub fn induce_with(
    ctx: &InductionContext,
    mol: &Molecule,
    prep: &PreparedBasis,
    ext: Option<&ExternalPotential>,
    sites: &PolarizableSites,
    d_total: &Array2<f64>,
) -> Result<InductionResult, FerricError> {
    if *sites != ctx.sites || ext != ctx.ext.as_ref() {
        return Err(FerricError::General(
            "polarizable::induce_with: the InductionContext was built for different sites \
             or permanent charges (stale induction factor); build a new context"
                .into(),
        ));
    }
    induce_from_parts(
        mol,
        prep,
        sites,
        &ctx.site_basis_p,
        &ctx.lu,
        &ctx.e_perm,
        d_total,
    )
}

fn empty_induction(prep: &PreparedBasis) -> InductionResult {
    let nbasis = prep.nbasis();
    InductionResult {
        dipoles: Array2::zeros((0, 3)),
        e_pol: 0.0,
        v_induced: Array2::zeros((nbasis, nbasis)),
    }
}

fn induce_from_parts(
    mol: &Molecule,
    prep: &PreparedBasis,
    sites: &PolarizableSites,
    site_basis_p: &SiteBasis,
    lu: &LUFactorized<OwnedRepr<f64>>,
    e_perm: &[[f64; 3]],
    d_total: &Array2<f64>,
) -> Result<InductionResult, FerricError> {
    let n = sites.sites.len();
    let points: Vec<[f64; 3]> = sites.sites.iter().map(|s| [s.x, s.y, s.z]).collect();
    let e_qm = {
        let stage = ferric_core::timing::Stage::start("polarizable:qm_field");
        let e = electric_field_at_points(mol, prep, d_total, &points);
        stage.end();
        e?
    };
    let e_total: Vec<[f64; 3]> = e_qm
        .iter()
        .zip(e_perm.iter())
        .map(|(a, b)| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        .collect();

    let dipoles = {
        let stage = ferric_core::timing::Stage::start("polarizable:induction_solve");
        let mu = solve_induction(lu, &e_total);
        stage.end();
        mu?
    };

    let mut e_pol = 0.0_f64;
    for i in 0..n {
        e_pol -= 0.5
            * (dipoles[(i, 0)] * e_total[i][0]
                + dipoles[(i, 1)] * e_total[i][1]
                + dipoles[(i, 2)] * e_total[i][2]);
    }

    let v_induced = {
        let stage = ferric_core::timing::Stage::start("polarizable:fock_term");
        let v = build_v_induced(prep, site_basis_p, sites.dipole_zeta, &dipoles);
        stage.end();
        v?
    };

    Ok(InductionResult {
        dipoles,
        e_pol,
        v_induced,
    })
}

/// Polarisation energy from `E^perm` alone (dipoles induced by the OTHER
/// permanent MM charges, ignoring the QM region entirely) — the "MM-internal"
/// constant a caller can subtract to get an interaction energy that excludes
/// the MM region's own self-polarisation. Returns `0.0` for an empty site
/// list without any solve.
pub fn mm_only_polarization_energy(
    ext: Option<&ExternalPotential>,
    sites: &PolarizableSites,
) -> Result<f64, FerricError> {
    let n = sites.sites.len();
    if n == 0 {
        return Ok(0.0);
    }
    check_dense_size("mm_only_polarization_energy", sites)?;
    let e_perm = permanent_field_at_sites(sites, ext);
    let dipoles = solve_induction(&thole_factor(sites)?, &e_perm)?;
    let mut e_pol = 0.0_f64;
    for i in 0..n {
        e_pol -= 0.5
            * (dipoles[(i, 0)] * e_perm[i][0]
                + dipoles[(i, 1)] * e_perm[i][1]
                + dipoles[(i, 2)] * e_perm[i][2]);
    }
    Ok(e_pol)
}

// ---------------------------------------------------------------------------
// Task B3: gradients
// ---------------------------------------------------------------------------
//
// Two DISTINCT gradient formulas are needed, and conflating them is the
// classic bug here (caught by FD BEFORE any Rust was written — see the
// numerical toy-model check in this task's development notes):
//
// 1. QM-ATOM rows (`qm_gradient_contribution`): the fixed-mu derivative of
//    the FOCK TERM `V_ind` with respect to the QM basis-function centres.
//    This is a plain Hellmann-Feynman contraction `dE/dR_A = sum_munu D_munu
//    dV_ind_munu/dR_A` — no subtlety, because neither the Thole matrix `T`
//    nor `E_perm` depends on the electron density, so the mu-fixed
//    derivative of the FULL variational functional `W` reduces to exactly
//    this term when differentiating wrt D (see `build_v_induced`'s
//    validated Fock-term derivation).
//
// 2. SITE-position rows (`site_gradient`): geometric derivatives, where
//    BOTH `E^perm`/`E^QM`'s integrals AND `T_ij` depend on the site
//    position. Naively differentiating `E_pol = -1/2 mu.(E^QM+E^perm)` at
//    FIXED mu is WRONG here — MEASURED by FD on a classical two-site Thole
//    toy model (no QM at all): it disagreed with the true FD gradient in
//    both magnitude and (for some components) SIGN. The correct formula
//    comes from the variational functional actually stationary in mu,
//    `W[mu] = -mu.E_ext + 1/2 mu.diag(1/alpha).mu - 1/2 mu.T.mu` (mu* solves
//    `dW/dmu=0`, which is exactly the induction linear system, and `W[mu*]
//    == E_pol` by the standard quadratic-form identity) — ITS fixed-mu
//    derivative is
//
//    dE/dR = -sum_i mu_i . dE_i^total/dR  -  1/2 sum_{i!=j} mu_i . dT_ij/dR . mu_j
//
//    where `E_i^total = E_i^QM + E_i^perm`. The first term has a factor of 1
//    (not 1/2!) unlike a naive reading of `E_pol`'s own formula, and there
//    is a whole SECOND term (the T-derivative) that a naive `E_pol`-only
//    differentiation misses entirely. MEASURED: on a 2-site classical Thole
//    system, this formula reproduced central-FD gradients to 1e-8 absolute
//    on every component (both magnitude AND sign), while the naive
//    `-1/2 mu.dE_ext/dR` formula was off by roughly a factor of 2-20x and
//    wrong in sign on 2 of 6 components tested. NOTE on the `1/2` above:
//    it belongs to the SUM OVER BOTH ORDERINGS `i!=j` (i.e. `T_ij` in the
//    `(i,j)` term AND `T_ji` in the `(j,i)` term both contribute to
//    `dE/dR_i`); `site_gradient`'s implementation loops `j` ONCE per fixed
//    `i` (not also separately as "the other site"), so by the symmetric-
//    tensor identity `T_ji(Rj,Ri) = T_ij(Ri,Rj)^T` the two orderings'
//    contributions to `dE/dR_i` are EQUAL, and the loop's per-iteration
//    coefficient is `1`, not `1/2` — see the code comment at the actual
//    loop in [`site_gradient`] for the full accounting. Getting this wrong
//    (implementing literally `-1/2` inside that loop) was a real bug caught
//    by `site_force_with_polarizable_sites_matches_finite_difference`,
//    off by a clean factor of ~2.

/// QM-atom-centre gradient contribution of the induced-dipole terms — TWO
/// pieces, both at fixed (converged) `mu`:
///
/// 1. The Fock-term Hellmann-Feynman contraction `dE/dR_A = sum_munu D_munu
///    dV_ind_munu/dR_A`, using `Engine::compute_eri3_deriv`'s 9-block layout
///    (verified — see the module doc's p-shell section — P-major WITHIN
///    each of the 9 blocks, `block[b][(p*n1+i)*n2+j]`, `b = center*3 +
///    coord`, `center` in `{0=site, 1=sh1, 2=sh2}`). This one IS a plain
///    fixed-mu contraction (no `W`-vs-naive subtlety, unlike
///    [`site_gradient`]'s geometric terms), because the electron-density
///    dependence carries no `T`-like R-dependent self-coupling.
/// 2. The QM-NUCLEAR contribution to `E_i^QM`: nuclei are point charges
///    from a polarizable site's point of view, so moving QM atom `A`
///    changes `E_i^{QM,nuc}` exactly like moving any other point charge
///    does (`E_i^{QM,nuc} = sum_A Z_A (R_i-R_A)/|R_i-R_A|^3`), contributing
///    `-mu_i . dE_i^{QM,nuc}/dR_A` — via the SAME
///    `point_charge_field_grad_wrt_site` formula [`site_gradient`] uses
///    for the analogous MM-permanent-charge and site-nuclear terms (here
///    read at "dR_charge" since atom A plays the role of the FIXED charge
///    while the site is the fixed probe). MEASURED: omitting this term
///    left a residual ~2.6e-5 in `qm_gradient_with_polarizable_sites_matches_finite_difference`
///    even though piece (1) alone matched an isolated fixed-D/fixed-mu FD
///    check to 6 significant figures — the isolated check does not
///    exercise the nuclear term because it holds mu AND D fixed with no
///    nuclear-position dependence in scope, so it cannot see a term that
///    only shows up once nuclei are allowed to move.
///
/// Returns a `(natoms, 3)` array over the QM molecule described by `mol`/
/// `prep` (same atom ordering), zero when `sites.sites` is empty.
pub fn qm_gradient_contribution(
    mol: &Molecule,
    prep: &PreparedBasis,
    sites: &PolarizableSites,
    site_basis_p: &SiteBasis,
    dipoles: &Array2<f64>,
    d: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let natoms = prep
        .shell_to_atom()
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let mut grad = Array2::<f64>::zeros((natoms, 3));
    let n = sites.sites.len();
    if n == 0 {
        return Ok(grad);
    }

    // 2. QM-nuclear contribution: for each atom A and each site i,
    // -mu_i . dE_i^{QM,nuc}/dR_A = the "dR_charge" half of
    // point_charge_field_grad_wrt_site(site position, atom position, Z_A, mu_i).
    for (a_idx, atom) in mol.atoms.iter().enumerate() {
        let za = atom.effective_z() as f64;
        if za == 0.0 {
            continue;
        }
        let rc = [atom.x, atom.y, atom.zpos];
        for i in 0..n {
            let ri = [sites.sites[i].x, sites.sites[i].y, sites.sites[i].z];
            let mu_i = [dipoles[(i, 0)], dipoles[(i, 1)], dipoles[(i, 2)]];
            let (_, contrib_charge) = point_charge_field_grad_wrt_site(ri, rc, za, mu_i);
            grad[(a_idx, 0)] += contrib_charge[0];
            grad[(a_idx, 1)] += contrib_charge[1];
            grad[(a_idx, 2)] += contrib_charge[2];
        }
    }

    let norm_p = norm_int_p_shell(sites.dipole_zeta);
    let mut eng = Engine::new_3center_deriv(Operator::coulomb(), prep, &site_basis_p.prep, 1e-14)?;
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let sh2at = prep.shell_to_atom();
    let nsh = prep.nshells();

    for i in 0..n {
        let sh_p = site_basis_p.site_shell[i];
        let mu = [dipoles[(i, 0)], dipoles[(i, 1)], dipoles[(i, 2)]];
        for s1 in 0..nsh {
            for s2 in 0..nsh {
                let Some(deriv) = eng.compute_eri3_deriv(prep, &site_basis_p.prep, sh_p, s1, s2)
                else {
                    continue;
                };
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = 3 * n1 * n2; // nP=3 (p-shell) * n1 * n2
                let a1 = sh2at[s1];
                let a2 = sh2at[s2];
                for c in 0..3 {
                    let p_fn = p_axis_for_field_axis(c);
                    // dV_ind/dR = -mu[c]*norm_p * d(mu nu|p_{p_fn})/dR
                    let scale = -mu[c] * norm_p;
                    for a in 0..n1 {
                        for b in 0..n2 {
                            let mu_idx = offs[s1] + a;
                            let nu_idx = offs[s2] + b;
                            let dval = d[(mu_idx, nu_idx)];
                            let idx = (p_fn * n1 + a) * n2 + b;
                            for coord in 0..3 {
                                // block b = center*3 + coord; center 1 = sh1, center 2 = sh2.
                                let d1 = deriv[(3 + coord) * block_sz + idx];
                                let d2 = deriv[(6 + coord) * block_sz + idx];
                                grad[(a1, coord)] += scale * dval * d1;
                                grad[(a2, coord)] += scale * dval * d2;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(grad)
}

/// Shared QM-atom-centre polarizable gradient term for ANY SCF variant
/// (RHF/UHF/ROHF/RKS/UKS/ROKS alike): builds the same p-shell `SiteBasis`
/// [`qm_gradient_contribution`] needs and forwards to it. This exists so
/// every `*_gradient_with_polarizable` wrapper (see `crate::gradient` and
/// `crate::ks_gradient`) shares ONE construction of `site_basis_p` instead
/// of duplicating it per SCF variant — [`crate::gradient::rhf_gradient_with_polarizable`]
/// used to build it inline; this function factors that out byte-for-byte
/// (same `SiteBasis::new(&site_xyz, 1)` call, same field order), pinned by
/// `polarizable_gradient_term_matches_old_inline_construction` in
/// `crates/ferric-scf/tests/qmmm_polarizable_multivariant.rs`.
///
/// [`qm_gradient_contribution`]'s doc establishes this is a fixed-mu
/// Hellmann-Feynman contraction depending only on the TOTAL (spin-summed)
/// AO density `d_total` — nothing here is RHF-specific, so passing
/// `result.density_total()` (which returns the same array as `density_r()`
/// for a `Spin::Restricted` result, and `density_alpha + density_beta` for
/// `Unrestricted`/`RestrictedOpen`) is correct for every SCF variant.
///
/// Returns a zero `(natoms, 3)` array when `sites.sites` is empty (mirrors
/// [`qm_gradient_contribution`]'s own empty-sites short-circuit).
pub fn polarizable_gradient_term(
    mol: &Molecule,
    prep: &PreparedBasis,
    sites: &PolarizableSites,
    dipoles: &Array2<f64>,
    d_total: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let natoms = prep
        .shell_to_atom()
        .iter()
        .copied()
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    if sites.sites.is_empty() {
        return Ok(Array2::zeros((natoms, 3)));
    }
    let site_xyz: Vec<[f64; 4]> = sites
        .sites
        .iter()
        .map(|s| [s.x, s.y, s.z, sites.dipole_zeta])
        .collect();
    let site_basis_p = SiteBasis::new(&site_xyz, 1)?;
    qm_gradient_contribution(mol, prep, sites, &site_basis_p, dipoles, d_total)
}

/// Full `dE/dR_site` for each polarizable site, at FIXED (converged) `mu` —
/// see the module-level note above [`qm_gradient_contribution`] for why
/// this uses the `W`-derived formula, not a naive `E_pol` differentiation.
/// Three pieces, all evaluated at fixed `mu` (the converged dipoles):
///
/// 1. QM-centre part, via translational invariance of the p-shell 3-centre
///    integral: `dE/dR_site = -(dE/dR_sh1 + dE/dR_sh2)` for the SAME
///    contraction [`qm_gradient_contribution`] evaluates (the same trick
///    lane A's `smeared_site_forces` uses) — this captures BOTH the QM
///    electron-density part of `E_i^QM` (through the Fock-term integral)
///    correctly, since it is exactly `-mu_i . dE_i^QM_elec/dR_i` in the `W`
///    formula (electron-density-linear terms have no `T`-like R-dependent
///    coupling to worry about).
/// 2. `-mu_i . dE_i^{QM,nuc}/dR_i` — the QM NUCLEAR contribution to
///    `E_i^QM` is a plain point-charge field (nuclei are point charges from
///    a site's point of view), handled by `point_charge_field_grad_wrt_site`.
/// 3. `-mu_i . dE_i^perm/dR_i` for every OTHER permanent MM charge in `ext`
///    (respecting colocation-based exclusions, same convention as
///    `permanent_field_at_sites`), via the same point-charge-field
///    formula, PLUS `-sum_{j!=i} mu_i . dT_ij/dR_i . mu_j` (coefficient 1, not 1/2; the Thole
///    tensor's OWN geometric derivative — this term has NO analogue in the
///    Fock/QM path). `dT_ij/dR` is evaluated by central finite difference
///    of the (cheap, closed-form) `thole_tensor` function itself — NOT a
///    finite difference of any SCF energy — since deriving the analytic
///    rank-3 tensor derivative by hand carries real sign/algebra risk (this
///    module already found two independent sign bugs elsewhere) for a
///    function that costs nanoseconds to evaluate; `h=1e-6` central FD on
///    a smooth closed-form tensor is accurate to ~1e-10, far below this
///    function's own 1e-6 FD-vs-SCF-energy validation bar.
///
/// `mol`/`prep`/`d` describe the QM region as solved; `d` must be the
/// converged TOTAL density.
pub fn site_gradient(
    mol: &Molecule,
    prep: &PreparedBasis,
    d: &Array2<f64>,
    ext: Option<&ExternalPotential>,
    sites: &PolarizableSites,
    dipoles: &Array2<f64>,
) -> Result<Array2<f64>, FerricError> {
    let n = sites.sites.len();
    let mut grad = Array2::<f64>::zeros((n, 3));
    if n == 0 {
        return Ok(grad);
    }

    let norm_p = norm_int_p_shell(sites.dipole_zeta);
    let site_xyz: Vec<[f64; 4]> = sites
        .sites
        .iter()
        .map(|s| [s.x, s.y, s.z, sites.dipole_zeta])
        .collect();
    let site_basis_p = SiteBasis::new(&site_xyz, 1)?;

    // 1. QM-centre part via translational invariance (Fock-term derivative).
    let mut eng = Engine::new_3center_deriv(Operator::coulomb(), prep, &site_basis_p.prep, 1e-14)?;
    let offs = prep.shell_offsets();
    let dims = prep.shell_dims();
    let nsh = prep.nshells();
    for i in 0..n {
        let sh_p = site_basis_p.site_shell[i];
        let mu = [dipoles[(i, 0)], dipoles[(i, 1)], dipoles[(i, 2)]];
        let mut site_grad = [0.0_f64; 3];
        for s1 in 0..nsh {
            for s2 in 0..nsh {
                let Some(deriv) = eng.compute_eri3_deriv(prep, &site_basis_p.prep, sh_p, s1, s2)
                else {
                    continue;
                };
                let n1 = dims[s1];
                let n2 = dims[s2];
                let block_sz = 3 * n1 * n2;
                for c in 0..3 {
                    let p_fn = p_axis_for_field_axis(c);
                    let scale = -mu[c] * norm_p;
                    for a in 0..n1 {
                        for b in 0..n2 {
                            let mu_idx = offs[s1] + a;
                            let nu_idx = offs[s2] + b;
                            let dval = d[(mu_idx, nu_idx)];
                            let idx = (p_fn * n1 + a) * n2 + b;
                            for coord in 0..3 {
                                let d1 = deriv[(3 + coord) * block_sz + idx];
                                let d2 = deriv[(6 + coord) * block_sz + idx];
                                // dE/dR_site = -(dE/dR_sh1 + dE/dR_sh2) (translational invariance).
                                site_grad[coord] += -scale * dval * (d1 + d2);
                            }
                        }
                    }
                }
            }
        }
        grad[(i, 0)] += site_grad[0];
        grad[(i, 1)] += site_grad[1];
        grad[(i, 2)] += site_grad[2];
    }

    for i in 0..n {
        let ri = [sites.sites[i].x, sites.sites[i].y, sites.sites[i].z];
        let mu_i = [dipoles[(i, 0)], dipoles[(i, 1)], dipoles[(i, 2)]];
        let mut g = [0.0_f64; 3];

        // 2. QM nuclear point-charge contribution to E_i^QM.
        for atom in &mol.atoms {
            let za = atom.effective_z() as f64;
            if za == 0.0 {
                continue;
            }
            let rc = [atom.x, atom.y, atom.zpos];
            let (contrib, _) = point_charge_field_grad_wrt_site(ri, rc, za, mu_i);
            g[0] += contrib[0];
            g[1] += contrib[1];
            g[2] += contrib[2];
        }

        // 3a. Permanent MM point/smeared charges (excluding colocated + excluded pairs).
        if let Some(ext) = ext {
            for pc in &ext.point_charges {
                if !sites.sees_charge(i, [pc.x, pc.y, pc.z]) {
                    continue;
                }
                let rc = [pc.x, pc.y, pc.z];
                let (contrib, _) = point_charge_field_grad_wrt_site(ri, rc, pc.q, mu_i);
                g[0] += contrib[0];
                g[1] += contrib[1];
                g[2] += contrib[2];
            }
            for sc in &ext.smeared_charges {
                if !sites.sees_charge(i, [sc.x, sc.y, sc.z]) {
                    continue;
                }
                // Point-charge approximation for the smeared-charge field
                // gradient at the site (same simplification documented in
                // `permanent_field_at_sites`).
                let rc = [sc.x, sc.y, sc.z];
                let (contrib, _) = point_charge_field_grad_wrt_site(ri, rc, sc.q, mu_i);
                g[0] += contrib[0];
                g[1] += contrib[1];
                g[2] += contrib[2];
            }
        }

        // 3b. Thole tensor geometric derivative. `W` contains BOTH
        // `-1/2 mu_i.T_ij.mu_j` AND `-1/2 mu_j.T_ji.mu_i` for each
        // UNORDERED pair {i,j} (the induction functional sums over ALL
        // ordered pairs i!=j); by the symmetric-tensor identity
        // `T_ji(Rj,Ri) = T_ij(Ri,Rj)^T`, `mu_j.T_ji.mu_i = mu_i.T_ij.mu_j`,
        // so differentiating BOTH terms wrt R_i and collecting gives
        // `-mu_i.dT_ij/dR_i.mu_j` with COEFFICIENT 1, not 1/2 — verified
        // both analytically (sympy, scalar toy) and numerically (a
        // classical 2-site Thole system's FD gradient matched only with
        // coefficient 1; coefficient 1/2, the naive per-ordered-pair
        // reading, was off by exactly a factor of 2). Looping `j` once
        // per `i` here (not also visiting the "j as the outer site" case
        // separately) is what makes coefficient 1 the correct one for
        // THIS loop structure — do not "fix" this to 0.5 by analogy with
        // the -1/2 in E_pol's own formula, they are different terms of
        // different origin (see the module-level note preceding
        // `qm_gradient_contribution` for the full derivation).
        for j in 0..n {
            if j == i || sites.is_excluded(i, j) {
                continue;
            }
            let rj = [sites.sites[j].x, sites.sites[j].y, sites.sites[j].z];
            let mu_j = [dipoles[(j, 0)], dipoles[(j, 1)], dipoles[(j, 2)]];
            let ai = sites.sites[i].alpha;
            let aj = sites.sites[j].alpha;
            let h = 1e-6;
            for k in 0..3 {
                let mut ri_p = ri;
                let mut ri_m = ri;
                ri_p[k] += h;
                ri_m[k] -= h;
                let t_p = thole_tensor(ri_p, rj, ai, aj, sites.thole_a);
                let t_m = thole_tensor(ri_m, rj, ai, aj, sites.thole_a);
                // mu_i . dT_ij/dR_i[k] . mu_j
                let mut dot_p = 0.0_f64;
                let mut dot_m = 0.0_f64;
                for a in 0..3 {
                    for b in 0..3 {
                        dot_p += mu_i[a] * t_p[a][b] * mu_j[b];
                        dot_m += mu_i[a] * t_m[a][b] * mu_j[b];
                    }
                }
                let d_dot_dr = (dot_p - dot_m) / (2.0 * h);
                g[k] += -1.0 * d_dot_dr;
            }
        }

        grad[(i, 0)] += g[0];
        grad[(i, 1)] += g[1];
        grad[(i, 2)] += g[2];
    }

    Ok(grad)
}

/// `dE_pol/dR` for every PERMANENT charge in `ext` (point and Gaussian-
/// smeared, in `ext.point_charges`/`ext.smeared_charges` order respectively)
/// — the "other half" of [`site_gradient`]'s term 3a that `site_gradient`
/// itself never emits.
///
/// `W`'s `E_i^perm` term is `sum_i -mu_i . E_i^perm(R_i)`, and `E_i^perm`
/// depends explicitly on every permanent charge's position (not just the
/// site's), so by the SAME envelope-theorem argument [`site_gradient`]'s
/// module note gives for the site side, `dE_pol/dR_charge = sum_i
/// -mu_i . dE_i^perm/dR_charge` for every site `i` that sees this charge
/// (i.e. not colocated with/excluded from it). This is exactly the
/// `d/dR_charge` half of `point_charge_field_grad_wrt_site` that
/// `site_gradient` computes but discards (`let (contrib, _) = ...`) —
/// discarding it there was correct FOR THAT FUNCTION's contract (it only
/// ever returns site-indexed rows), but it means the charge's own row was
/// never populated anywhere in this crate before this function existed.
///
/// **This is a genuinely separate term from the classical charge-nuclear
/// energy's derivative w.r.t. a moving MM charge** (`ExternalPotential`
/// carries no such "moving charge" gradient at all, polarizable or not —
/// see `two_site_setup_no_colocated_charge`'s doc comment in
/// `tests/qmmm_polarizable.rs` for that separate, still-open gap). This
/// function closes only the `mu`-charge coupling piece of `E_pol`; it says
/// nothing about `Z_A q_c / |R_A - R_c|`.
///
/// Colocation/exclusion follows `permanent_field_at_sites`'s own
/// convention exactly (a charge colocated with site `i` contributes no
/// `E_i^perm`, hence no reaction force on that SAME charge from site `i`'s
/// own dipole — but it still feels every OTHER site's dipole normally).
/// Smeared charges use the same point-charge-field approximation
/// `permanent_field_at_sites` already uses for them (documented there).
///
/// Returns `(point_rows, smeared_rows)`, each zero-filled when `sites.sites`
/// is empty (so a caller can add this unconditionally without an `is_empty`
/// branch of its own).
pub fn charge_gradient_contribution(
    ext: &ExternalPotential,
    sites: &PolarizableSites,
    dipoles: &Array2<f64>,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let n = sites.sites.len();
    let mut point_rows = vec![[0.0_f64; 3]; ext.point_charges.len()];
    let mut smeared_rows = vec![[0.0_f64; 3]; ext.smeared_charges.len()];
    if n == 0 {
        return (point_rows, smeared_rows);
    }

    for (k, pc) in ext.point_charges.iter().enumerate() {
        let rc = [pc.x, pc.y, pc.z];
        for i in 0..n {
            if !sites.sees_charge(i, rc) {
                continue;
            }
            let ri = [sites.sites[i].x, sites.sites[i].y, sites.sites[i].z];
            let mu_i = [dipoles[(i, 0)], dipoles[(i, 1)], dipoles[(i, 2)]];
            let (_, g_charge) = point_charge_field_grad_wrt_site(ri, rc, pc.q, mu_i);
            point_rows[k][0] += g_charge[0];
            point_rows[k][1] += g_charge[1];
            point_rows[k][2] += g_charge[2];
        }
    }

    for (k, sc) in ext.smeared_charges.iter().enumerate() {
        let rc = [sc.x, sc.y, sc.z];
        for i in 0..n {
            if !sites.sees_charge(i, rc) {
                continue;
            }
            let ri = [sites.sites[i].x, sites.sites[i].y, sites.sites[i].z];
            let mu_i = [dipoles[(i, 0)], dipoles[(i, 1)], dipoles[(i, 2)]];
            let (_, g_charge) = point_charge_field_grad_wrt_site(ri, rc, sc.q, mu_i);
            smeared_rows[k][0] += g_charge[0];
            smeared_rows[k][1] += g_charge[1];
            smeared_rows[k][2] += g_charge[2];
        }
    }

    (point_rows, smeared_rows)
}

/// The two gradient contributions of `-mu . E_charge(R_site)`, where
/// `E_charge(r) = q (r - R_charge)/|r-R_charge|^3` is the field of a fixed
/// point charge `q` at the moving probe point `r`: `(d/dR_site, d/dR_charge)`.
/// `dE_charge[c]/dR_site[k] = q*(delta_ck/r^3 - 3 d[c] d[k]/r^5)`,
/// `d = r_site - r_charge`; `d/dR_charge = -d/dR_site` by translational
/// invariance of this two-point kernel.
fn point_charge_field_grad_wrt_site(
    r_site: [f64; 3],
    r_charge: [f64; 3],
    q: f64,
    mu: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let d = [
        r_site[0] - r_charge[0],
        r_site[1] - r_charge[1],
        r_site[2] - r_charge[2],
    ];
    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let r = r2.sqrt();
    let r3 = r2 * r;
    let r5 = r3 * r2;
    let mu_dot_d = mu[0] * d[0] + mu[1] * d[1] + mu[2] * d[2];
    let mut g_site = [0.0_f64; 3];
    for k in 0..3 {
        g_site[k] = -q * (mu[k] / r3 - 3.0 * mu_dot_d * d[k] / r5);
    }
    let g_charge = [-g_site[0], -g_site[1], -g_site[2]];
    (g_site, g_charge)
}

#[cfg(test)]
mod tests {
    use super::thole_screening;

    /// lambda5 = lambda3 - (u/3) d lambda3/du must hold for a spherically
    /// smeared dipole; a mismatched (lambda3, lambda5) pair fails it.
    #[test]
    fn thole_screening_pair_is_consistent() {
        for &v in &[0.05, 0.3, 1.0, 2.1304, 4.0, 9.0] {
            let h = 1e-5;
            let d3 = (thole_screening(v + h).0 - thole_screening(v - h).0) / (2.0 * h);
            let (l3, l5) = thole_screening(v);
            // d/du = a d/dv and u = v/a, so (u/3) d/du = (v/3) d/dv.
            let rhs = l3 - v / 3.0 * d3;
            assert!((l5 - rhs).abs() < 1e-9, "v={v}: lambda5 {l5} vs {rhs}");
            assert!((0.0..=1.0).contains(&l3) && l5 <= l3, "v={v}: {l3} {l5}");
        }
        // Far apart the damping vanishes.
        let (l3, l5) = thole_screening(60.0);
        assert!((1.0 - l3).abs() < 1e-20 && (1.0 - l5).abs() < 1e-20);
    }
}
