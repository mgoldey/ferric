//! COSMO (COnductor-like Screening MOdel) implicit solvation.
//!
//! Implements the classic Klamt & Schuurmann apparent-surface-charge (ASC)
//! continuum solvation model:
//!
//!   Klamt, A.; Schuurmann, G. "COSMO: A New Approach to Dielectric
//!   Screening in Solvents with Explicit Expressions for the Screening
//!   Energy and its Gradient." J. Chem. Soc., Perkin Trans. 2, 1993,
//!   799-805.
//!
//! # Model summary
//!
//! 1. **Cavity**: the solute is enclosed in a cavity built from atom-centered
//!    spheres, radius = (element van der Waals radius) x `radius_scale`
//!    (default 1.17, the original COSMO scale factor -- distinct from the
//!    1.2 "Q-Chem convention" used by some PCM variants). Each sphere is
//!    discretized with a fixed Lebedev angular grid (reusing
//!    [`ferric_dft::lebedev`]); each grid point's area is down-weighted by a
//!    smooth switching function of its distance into any neighboring atom's
//!    sphere (SWIG-style, Lange & Herbert, J. Chem. Phys. 133, 244111
//!    (2010), eq. 3.19 -- the same scheme PySCF's `pcm.py` uses), rather than
//!    a hard binary keep/discard cut. See `switch_h`/`switching_weight`
//!    below.
//! 2. **Segment interaction matrix** `S` (called `A` in some papers), default
//!    formulation [`crate::cosmo::SMatrixKind::GaussianSmeared`] (PySCF `pcm.py`
//!    convention, Li/Scalmani/Frisch, J. Chem. Phys. 122, 194110 (2005)):
//!    each segment is a Gaussian charge distribution of width `xi_k` set by
//!    its sphere's radius and its Lebedev weight only, giving off-diagonal `S_kl = erf(xi_kl *
//!    r_kl) / r_kl` (`xi_kl` the harmonic-combined width of segments k,l) and
//!    diagonal `S_kk = xi_k * sqrt(2/pi) / switch_fun_k`. The original
//!    [`crate::cosmo::SMatrixKind::PointCharge`] formulation is still available (for two
//!    distinct segments k != l, `S_kl = 1 / |s_k - s_l|`, bare Coulomb
//!    interaction between point charges at the segment centers; diagonal
//!    `S_kk = xi * sqrt(4*pi / a_k)`, `xi = 3.8`, derived by treating each
//!    segment as a small disk of area `a_k`, Klamt & Schuurmann eq. 7) but is
//!    no longer the default — see "Point-charge vs Gaussian-smeared segment
//!    representation" below for the measured effect of this choice.
//! 3. **Apparent surface charges**: given the solute's electrostatic
//!    potential `v_k` at each segment (nuclear + electronic), solve the
//!    linear system `S q = -f(eps) v` for the segment charges `q`, where
//!    `f(eps) = (eps - 1) / (eps + x)` is the dielectric scaling function.
//!    This module uses `x = 0.5` (the COSMO "ideal conductor boundary
//!    condition" value; C-PCM instead uses `x = 0` -- see Klamt & Schuurmann
//!    section 2, and cross-checked against PySCF's `solvent/pcm.py`, which
//!    implements exactly `f_epsilon = (eps - 1)/(eps + 0.5)` for
//!    `method="COSMO"`).
//! 4. **Reaction-field potential**: each segment charge acts on the solute
//!    exactly like an external point charge, contributing
//!    `V_reaction = -sum_k q_k <mu| 1/|r - s_k| |nu>` to the one-electron
//!    Hamiltonian (sign convention matches the nuclear-attraction operator:
//!    a positive point charge is *attractive* to electrons). This must be
//!    recomputed every SCF iteration since `q` depends on the converged
//!    density through `v_k`.
//! 5. **Solvation energy**: `E_cosmo = 0.5 * sum_k q_k v_k` (the standard
//!    ASC self-energy expression; the factor 1/2 accounts for the
//!    linear-response relationship between charge and potential).
//!
//! # What is deferred (explicitly out of scope for this module)
//!
//! * **Outlying charge correction** (Klamt & Jonas 1996): a small
//!   correction for solute electron density that leaks outside the cavity
//!   surface. Not implemented; the energy will be *slightly* under- or
//!   over-stabilized relative to a production COSMO code for exposed
//!   heteroatom lone pairs. Left as a documented gap.
//! * **Non-electrostatic terms** (cavitation, dispersion, repulsion -- the
//!   "CDS" terms in some SMx-flavored models): not implemented. This module
//!   is the pure electrostatic COSMO reaction field only.
//! * **Analytic gradients**: not implemented (no `cosmo_gradient` function).
//! * **GEPOL-style segment re-tessellation** of partially-buried spheres:
//!   not implemented. Each Lebedev segment keeps its own point and has its area
//!   scaled by a smooth SWIG switching weight (see the cavity section above)
//!   rather than being clipped to the exposed part of its tile. This is a
//!   simplification relative to production GEPOL cavities but converges to the
//!   same physics as the angular grid is refined.
//! * **Point-charge vs Gaussian-smeared segment representation
//!   (RESOLVED 2026-07-19)**: the `S`-matrix now defaults to
//!   [`crate::cosmo::SMatrixKind::GaussianSmeared`] (PySCF `pcm.py` convention). This was
//!   the single largest lever found across two investigation rounds on this
//!   module: on water/cc-pVDZ/eps=78.39 it moved the self-consistent
//!   solvation energy from -3.39 kcal/mol (old `PointCharge` default, ~43%
//!   of a from-scratch-reproduced PySCF SWIG-COSMO target of -5.94 kcal/mol)
//!   to -5.96 kcal/mol (~0.4% off that target) — bigger than the SWIG
//!   switching-function change (<0.5% effect, see the cavity section above).
//!   Two caveats worth recording precisely: (1) `V`/`V_reaction` (the
//!   solute<->segment potential and reaction-field integrals below) still
//!   use bare nuclear-attraction-type point-charge integrals, NOT PySCF's
//!   Gaussian-smeared `int3c2e`-based potential — only the `S`-matrix
//!   construction was ported, and that alone was already enough to close
//!   the gap to <1%, so the V/V_reaction smearing was NOT pursued (would add
//!   real complexity — a finite-exponent point-charge integral kernel ferric
//!   does not currently have — for a lever that measured near-negligible
//!   incremental value here). (2) An EARLIER same-day investigation
//!   documented a different pair of reference numbers (-9.30 kcal/mol
//!   target, -10.6 kcal/mol isolated-comparison result) that did NOT
//!   reproduce when independently re-derived for this pass, via two
//!   different methods (PySCF's own `PCM` class API, and a from-scratch
//!   port of `pcm.py`'s `gen_surface`/`get_D_S`) that agree with each other
//!   to <10% (-5.94 vs -5.41 kcal/mol, the latter being the closer bare-V/
//!   smeared-S isolation point) — see `crates/ferric-scf/tests/cosmo_water.rs`
//!   for the full methodology. The cavity itself (228 segments, 166.6819084
//!   Bohr^2 total area) is confirmed bit-for-bit identical between ferric
//!   and the re-derivation, ruling out a cavity mismatch as the source of
//!   that earlier discrepancy.

use ferric_core::mol::Molecule;
use ferric_core::special::erf;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ndarray::{Array1, Array2, OwnedRepr};
use ndarray_linalg::{FactorizeInto, LUFactorized, Solve};

use ferric_pcm::cavity::switch_h;
use ferric_pcm::matrices::gaussian_xi_table;

/// COSMO self-term prefactor (Klamt & Schuurmann 1993, eq. 7): `S_kk = xi *
/// sqrt(4*pi / a_k)`. This is the standard constant quoted throughout the
/// COSMO literature for a segment modeled as a small circular disk. Retained
/// as the bare-point-charge `S`-matrix formula (see [`SMatrixKind::PointCharge`]);
/// superseded by default with [`SMatrixKind::GaussianSmeared`] below.
const COSMO_XI: f64 = 3.8;

/// Which `S`-matrix (segment-interaction) formulation to use.
///
/// * [`SMatrixKind::PointCharge`] -- the original ferric formulation: each
///   segment is a bare point charge (`S_kl = 1/|s_k - s_l|` off-diagonal,
///   `S_kk = xi_COSMO * sqrt(4*pi/a_k)` diagonal, `xi_COSMO = 3.8` fixed).
/// * [`SMatrixKind::GaussianSmeared`] -- PySCF `pcm.py`'s formulation: each
///   segment is a Gaussian charge distribution of width `xi_k` set by its
///   sphere's radius and Lebedev weight only (`gaussian_xi_table`), giving
///   `S_kl = erf(xi_kl * r_kl) / r_kl` off-diagonal (`xi_kl` the harmonic-sum
///   combined width of segments k,l) and a diagonal `S_kk = xi_k *
///   sqrt(2/pi) / switch_fun_k`. This is the default (see
///   [`CosmoConfig::default`]); `PointCharge` is kept only for the
///   regression test that measures the isolated S-matrix effect and for any
///   future need to reproduce the pre-2026-07-19 numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SMatrixKind {
    /// Bare point-charge segments with the fixed `xi_COSMO = 3.8` diagonal.
    PointCharge,
    /// PySCF-style Gaussian-smeared segments (the default).
    GaussianSmeared,
}

impl Default for SMatrixKind {
    fn default() -> Self {
        SMatrixKind::GaussianSmeared
    }
}

/// Default COSMO cavity radius scale factor (Klamt & Schuurmann 1993).
pub const DEFAULT_RADIUS_SCALE: f64 = 1.17;

/// Default Lebedev angular grid order per atomic sphere. 110 points is a
/// reasonable accuracy/cost tradeoff for a fixed (non-adaptive) cavity grid;
/// see [`lebedev`](ferric_dft::lebedev) for supported orders.
pub const DEFAULT_LEBEDEV_ORDER: usize = 110;

/// Bondi (1964) van der Waals radii in Bohr, for the subset of elements this
/// module supports. Values in Angstrom (converted to Bohr below) match the
/// widely used Bondi table (also the basis PySCF's `pyscf.data.radii.VDW`
/// draws from for H-Cl; consistent to 3 decimal places against a local PySCF
/// checkout's `radii.VDW`, spot-checked during development).
use ferric_core::units::ANGSTROM_TO_BOHR;

fn bondi_radius_angstrom(z: i32) -> Option<f64> {
    let r = match z {
        1 => 1.20,  // H
        2 => 1.40,  // He
        3 => 1.82,  // Li
        4 => 1.53,  // Be
        5 => 1.92,  // B
        6 => 1.70,  // C
        7 => 1.55,  // N
        8 => 1.52,  // O
        9 => 1.47,  // F
        10 => 1.54, // Ne
        11 => 2.27, // Na
        12 => 1.73, // Mg
        13 => 1.84, // Al
        14 => 2.10, // Si
        15 => 1.80, // P
        16 => 1.80, // S
        17 => 1.75, // Cl
        18 => 1.88, // Ar
        19 => 2.75, // K
        20 => 2.31, // Ca
        35 => 1.85, // Br
        36 => 2.02, // Kr
        53 => 1.98, // I
        54 => 2.16, // Xe
        _ => return None,
    };
    Some(r)
}

/// Look up the Bondi van der Waals radius for element `z`, in Bohr.
/// Returns `Err` (never a fabricated fallback) for unsupported elements —
/// per the repo's "no silent fallback" convention, an unsupported element
/// must abort cavity construction rather than guess a radius.
pub fn bondi_radius_bohr(z: i32) -> Result<f64, FerricError> {
    bondi_radius_angstrom(z)
        .map(|r| r * ANGSTROM_TO_BOHR)
        .ok_or_else(|| {
            FerricError::General(format!(
                "cosmo: no Bondi van der Waals radius tabulated for Z={z}; \
                 add an entry to cosmo::bondi_radius_angstrom or exclude this \
                 element from the solvated region"
            ))
        })
}

/// User-facing COSMO configuration. `#[serde(deny_unknown_fields)]` per the
/// repo's config-honesty convention (a typo'd TOML key must hard-error, not
/// silently no-op).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CosmoConfig {
    /// Solvent dielectric constant (e.g. 78.39 for water at 298 K, PySCF/
    /// Q-Chem default 78.3553). Must be finite and > 1.0 (a vacuum has no
    /// solvation and should use `external_potential`/`cosmo: None` instead).
    pub epsilon: f64,
    /// Cavity radius scale factor applied to each atom's Bondi vdW radius.
    /// Default [`DEFAULT_RADIUS_SCALE`] (1.17, the original Klamt-Schuurmann
    /// value) when not specified in TOML (see `Default` impl).
    #[serde(default = "default_radius_scale")]
    pub radius_scale: f64,
    /// Lebedev angular grid order per atomic sphere. Default
    /// [`DEFAULT_LEBEDEV_ORDER`]. Must be one of
    /// [`ferric_pcm::SUPPORTED_LEBEDEV_ORDERS`] (the positive-weight Lebedev
    /// rules, which have a Gaussian-charge width).
    #[serde(default = "default_lebedev_order")]
    pub lebedev_order: usize,
    /// Segment-interaction (`S`-matrix) formulation. Default
    /// [`SMatrixKind::GaussianSmeared`] (PySCF `pcm.py` convention, added
    /// 2026-07-19 -- see the module doc-comment's "Point-charge segment
    /// representation" section for the measured effect of this choice).
    /// [`SMatrixKind::PointCharge`] reproduces the original bare-point-charge
    /// formula this module shipped with.
    #[serde(default)]
    pub s_matrix_kind: SMatrixKind,
}

fn default_radius_scale() -> f64 {
    DEFAULT_RADIUS_SCALE
}
fn default_lebedev_order() -> usize {
    DEFAULT_LEBEDEV_ORDER
}

impl Default for CosmoConfig {
    fn default() -> Self {
        Self {
            epsilon: 78.39,
            radius_scale: DEFAULT_RADIUS_SCALE,
            lebedev_order: DEFAULT_LEBEDEV_ORDER,
            s_matrix_kind: SMatrixKind::default(),
        }
    }
}

impl CosmoConfig {
    /// COSMO dielectric scaling function `f(eps) = (eps - 1) / (eps + 0.5)`
    /// (the ideal-conductor-boundary-condition form; x = 0.5). Cross-checked
    /// against PySCF `solvent/pcm.py`'s `method="COSMO"` branch:
    /// `f_epsilon = (epsilon - 1.0)/(epsilon + 1.0/2.0)`.
    pub fn f_epsilon(&self) -> f64 {
        (self.epsilon - 1.0) / (self.epsilon + 0.5)
    }

    fn validate(&self) -> Result<(), FerricError> {
        if !self.epsilon.is_finite() || self.epsilon <= 1.0 {
            return Err(FerricError::General(format!(
                "cosmo: epsilon must be finite and > 1.0, got {}",
                self.epsilon
            )));
        }
        if !self.radius_scale.is_finite() || self.radius_scale <= 0.0 {
            return Err(FerricError::General(format!(
                "cosmo: radius_scale must be finite and > 0, got {}",
                self.radius_scale
            )));
        }
        if !ferric_pcm::SUPPORTED_LEBEDEV_ORDERS.contains(&self.lebedev_order) {
            return Err(FerricError::General(format!(
                "cosmo: lebedev_order must be one of {:?} (the positive-weight Lebedev rules \
                 with a Gaussian-charge width), got {}",
                ferric_pcm::SUPPORTED_LEBEDEV_ORDERS,
                self.lebedev_order
            )));
        }
        Ok(())
    }
}

/// One discretized surface segment ("tessera") of the cavity.
#[derive(Debug, Clone, Copy)]
struct Segment {
    pos: [f64; 3],
    area: f64,
    /// Gaussian charge-distribution width `xi_k` for this segment (only
    /// meaningful for [`SMatrixKind::GaussianSmeared`]; computed
    /// unconditionally at build time since it's cheap and needed by the
    /// diagonal self-term too). `xi_k = XI[ng] / (r_vdw * sqrt(w_k))`, PySCF
    /// `gen_surface` convention (`w_k` = unnormalized Lebedev weight, sums to
    /// `4*pi`).
    charge_exp: f64,
    /// Raw switching-function value at this segment's center (`swf` in
    /// PySCF, `h`-product over all other spheres) BEFORE folding into area —
    /// needed separately by the Gaussian-smeared diagonal self-term
    /// (`S_kk = xi_k * sqrt(2/pi) / switch_fun_k`).
    switch_fun: f64,
}

/// A constructed COSMO cavity: exposed surface segments over all atomic
/// spheres, and the LU factor of the segment-interaction matrix `S` (of the
/// kind named by the config the cavity was built with). `S` depends only on
/// the segments, so it is built and factored once per geometry, not once per
/// SCF iteration.
///
/// The cavity records the nuclear coordinates it was built for, and
/// [`cosmo_reaction_field`] refuses a molecule at any other geometry.
#[derive(Clone)]
pub struct CosmoCavity {
    segments: Vec<Segment>,
    /// `(kind, LU(S))`, factored once at the serial-section BLAS width.
    s_factor: (SMatrixKind, LUFactorized<OwnedRepr<f64>>),
    /// `(x, y, z, ghost)` of every atom of the molecule built for.
    geometry: Vec<([f64; 3], bool)>,
}

impl std::fmt::Debug for CosmoCavity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CosmoCavity")
            .field("segments", &self.segments)
            .field("s_kind", &self.s_factor.0)
            .finish_non_exhaustive()
    }
}

fn geometry_of(mol: &Molecule) -> Vec<([f64; 3], bool)> {
    mol.atoms
        .iter()
        .map(|a| ([a.x, a.y, a.zpos], a.ghost))
        .collect()
}

/// LU factor of the segment-interaction matrix `S` of `kind`.
fn factor_s(
    segments: &[Segment],
    kind: SMatrixKind,
) -> Result<LUFactorized<OwnedRepr<f64>>, FerricError> {
    build_s_matrix(segments, kind)
        .factorize_into()
        .map_err(|e| {
            FerricError::Lapack(format!(
            "cosmo: segment-interaction-matrix solve failed (singular S — degenerate cavity?): {e}"
        ))
        })
}

impl CosmoCavity {
    /// Number of surface segments ("tesserae") in the cavity.
    pub fn n_segments(&self) -> usize {
        self.segments.len()
    }

    /// Total exposed surface area, in Bohr^2.
    pub fn total_area(&self) -> f64 {
        self.segments.iter().map(|s| s.area).sum()
    }

    /// Build a cavity from atom-centered Lebedev-discretized spheres,
    /// scaled-Bondi radii, using a SWIG-style smooth switching function
    /// (Lange & Herbert, JCP 133, 244111 (2010), eq. 3.19 — the same scheme
    /// PySCF's `pcm.py` uses for `method="COSMO"`) instead of a hard
    /// point-in-sphere visibility trim: a grid point on atom A's sphere gets
    /// its area scaled by `prod_{B != A} h(d_AB)`, where `d_AB` measures how
    /// far the point sits into (or out of) atom B's switching zone
    /// (`h`=`switch_h`). A point that is far outside every other sphere
    /// keeps its full area (`h -> 1`); a point deep inside another sphere is
    /// smoothly suppressed to zero area (`h -> 0`) rather than discarded in
    /// one hard step. Points whose total switching weight underflows
    /// (`< 1e-16`, matching PySCF's own cutoff) are dropped as an
    /// optimization only — this is a numerical floor, not a physics cutoff.
    /// Ghost atoms (basis-only, zero nuclear charge) are excluded from the
    /// cavity — they carry no physical volume to screen.
    ///
    /// Returns `Err` if any real atom's element has no tabulated Bondi
    /// radius, or if the resulting cavity has zero segments (e.g. every atom
    /// is a ghost, or is fully buried — degenerate/unphysical input).
    pub fn build(mol: &Molecule, config: &CosmoConfig) -> Result<Self, FerricError> {
        config.validate()?;

        let real_atoms: Vec<(usize, [f64; 3], f64)> = mol
            .atoms
            .iter()
            .enumerate()
            .filter(|(_, a)| !a.ghost)
            .map(|(i, a)| -> Result<(usize, [f64; 3], f64), FerricError> {
                let r = bondi_radius_bohr(a.z)? * config.radius_scale;
                Ok((i, [a.x, a.y, a.zpos], r))
            })
            .collect::<Result<Vec<_>, _>>()?;

        if real_atoms.is_empty() {
            return Err(FerricError::General(
                "cosmo: no real (non-ghost) atoms to build a cavity around".into(),
            ));
        }

        let (unit_pts, weights) = ferric_dft::lebedev::lebedev(config.lebedev_order);
        let n_grid = unit_pts.len() as f64;

        // Per-atom switching-zone geometry (PySCF gen_surface / Lange &
        // Herbert eq. 3.19-3.21): the transition band width R_sw scales with
        // the LOCAL Lebedev point density (sqrt(14/N)) so a finer angular
        // grid gets a narrower (more resolved) switching zone, and R_in is
        // the radius at which the switching function starts to turn on.
        let r_sw: Vec<f64> = real_atoms
            .iter()
            .map(|&(_, _, r)| r * (14.0 / n_grid).sqrt())
            .collect();
        let r_in: Vec<f64> = real_atoms
            .iter()
            .zip(r_sw.iter())
            .map(|(&(_, _, r), &rsw)| {
                let ratio = r / rsw;
                let alpha = 0.5 + ratio - (ratio * ratio - 1.0 / 28.0).sqrt();
                r - alpha * rsw
            })
            .collect();

        let xi_prefactor = gaussian_xi_table(config.lebedev_order).unwrap_or_else(|e| {
            unreachable!("CosmoConfig::validate should have rejected this earlier: {e}")
        });

        let mut segments = Vec::new();
        for &(ia, center_a, r_a) in real_atoms.iter() {
            let sphere_area = 4.0 * std::f64::consts::PI * r_a * r_a;
            for (pt, w) in unit_pts.iter().zip(weights.iter()) {
                let p = [
                    center_a[0] + r_a * pt[0],
                    center_a[1] + r_a * pt[1],
                    center_a[2] + r_a * pt[2],
                ];
                // PySCF's `w` is the Lebedev weight in ITS convention, which
                // sums to 4*pi over a sphere (ferric's `lebedev()` sums to 1
                // -- see `ferric_dft::lebedev` doc-comment); convert once
                // here so `xi_k = XI[ng] / (r_vdw * sqrt(w_pyscf))` matches
                // `gen_surface`'s `xi = XI[ng] / (r_vdw * w**0.5)` exactly.
                let w_pyscf = w * 4.0 * std::f64::consts::PI;
                let charge_exp = xi_prefactor / (r_a * w_pyscf.sqrt());
                // Smooth switching weight: product of h(d) over every OTHER
                // real atom's sphere (own-atom factor is exactly 1, matching
                // PySCF's diJ[:, ia] = 1.0).
                let mut swf = 1.0_f64;
                for (ib_idx, &(ib, center_b, _)) in real_atoms.iter().enumerate() {
                    if ib == ia {
                        continue;
                    }
                    let dx = p[0] - center_b[0];
                    let dy = p[1] - center_b[1];
                    let dz = p[2] - center_b[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    let d = (dist - r_in[ib_idx]) / r_sw[ib_idx];
                    // PySCF clamps sub-1e-8 differences to exactly 0 before
                    // calling switch_h — a numerical tidiness step, not part
                    // of the physical switching shape.
                    let d = if d.abs() < 1e-8 { 0.0 } else { d };
                    swf *= switch_h(d);
                    if swf == 0.0 {
                        break;
                    }
                }
                // Numerical floor matching PySCF's `w*swf > 1e-16` keep
                // criterion — points below this contribute negligible area
                // and would otherwise bloat the segment count for free.
                if w * swf <= 1e-16 {
                    continue;
                }
                segments.push(Segment {
                    pos: p,
                    // Lebedev weights sum to 1 over the sphere, so w*sphere_area
                    // is exactly the area subtended by this node; swf smoothly
                    // down-scales it near a neighboring sphere's boundary.
                    area: w * sphere_area * swf,
                    charge_exp,
                    switch_fun: swf,
                });
            }
        }

        if segments.is_empty() {
            return Err(FerricError::General(
                "cosmo: cavity construction produced zero exposed surface segments \
                 (fully buried geometry?)"
                    .into(),
            ));
        }

        let kind = config.s_matrix_kind;
        let stage = ferric_core::timing::Stage::start("cosmo:factor_s");
        let lu = ferric_core::blas_threads::with_blas_threads(
            ferric_core::blas_threads::opt_in_blas_threads(),
            || factor_s(&segments, kind),
        );
        stage.end();
        Ok(Self {
            segments,
            s_factor: (kind, lu?),
            geometry: geometry_of(mol),
        })
    }
}

/// Build the symmetric segment-interaction matrix `S` (n_seg x n_seg),
/// per `kind`:
///
/// * [`SMatrixKind::PointCharge`]: off-diagonal bare Coulomb
///   `1/|s_k - s_l|`, diagonal COSMO self-term `COSMO_XI *
///   sqrt(4*pi/a_k)` (the module's original formula).
/// * [`SMatrixKind::GaussianSmeared`]: off-diagonal `erf(xi_kl * r_kl) /
///   r_kl` where `xi_kl = xi_k*xi_l / sqrt(xi_k^2 + xi_l^2)` is the
///   harmonic-combined Gaussian width of the two segments, diagonal
///   `xi_k * sqrt(2/pi) / switch_fun_k` -- both exactly PySCF
///   `pcm.py::get_D_S`'s formula.
fn build_s_matrix(segments: &[Segment], kind: SMatrixKind) -> Array2<f64> {
    let n = segments.len();
    let mut s = Array2::<f64>::zeros((n, n));
    match kind {
        SMatrixKind::PointCharge => {
            for k in 0..n {
                let ak = segments[k].area;
                s[(k, k)] = COSMO_XI * (4.0 * std::f64::consts::PI / ak).sqrt();
                for l in 0..k {
                    let dx = segments[k].pos[0] - segments[l].pos[0];
                    let dy = segments[k].pos[1] - segments[l].pos[1];
                    let dz = segments[k].pos[2] - segments[l].pos[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    let v = 1.0 / r;
                    s[(k, l)] = v;
                    s[(l, k)] = v;
                }
            }
        }
        SMatrixKind::GaussianSmeared => {
            for k in 0..n {
                let xi_k = segments[k].charge_exp;
                let swf_k = segments[k].switch_fun;
                s[(k, k)] = xi_k * (2.0 / std::f64::consts::PI).sqrt() / swf_k;
                for l in 0..k {
                    let xi_l = segments[l].charge_exp;
                    let dx = segments[k].pos[0] - segments[l].pos[0];
                    let dy = segments[k].pos[1] - segments[l].pos[1];
                    let dz = segments[k].pos[2] - segments[l].pos[2];
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    let xi_kl = xi_k * xi_l / (xi_k * xi_k + xi_l * xi_l).sqrt();
                    // SAFETY: erf is the C standard library error function; f64 input is always valid.
                    let v = erf(xi_kl * r) / r;
                    s[(k, l)] = v;
                    s[(l, k)] = v;
                }
            }
        }
    }
    s
}

/// Result of a single COSMO reaction-field evaluation for a given density.
#[derive(Debug, Clone)]
#[must_use]
pub struct CosmoResult {
    /// Reaction-field addition to the one-electron Hamiltonian (hcore/Fock),
    /// shape (nbasis, nbasis). Symmetric.
    pub v_reaction: Array2<f64>,
    /// COSMO solvation (free) energy contribution, in Hartree. Negative
    /// (stabilizing) for a polar solute in a polar solvent.
    pub e_cosmo: f64,
    /// Converged apparent surface charges, one per cavity segment.
    pub charges: Array1<f64>,
}

/// Evaluate the COSMO reaction field for the given solute density.
///
/// This is the per-SCF-iteration entry point: computes the solute's
/// electrostatic potential at each cavity segment (nuclear + electronic,
/// via the same "nuclear attraction with a point charge at an arbitrary
/// point" primitive used by [`crate::properties::esp_at_atoms`], just
/// evaluated at cavity segments instead of atoms), solves the COSMO linear
/// system for the apparent surface charges, and builds the reaction-field
/// matrix to add to the Fock/hcore.
///
/// Returns `Err` if the segment-interaction-matrix solve is singular/fails
/// (LAPACK failure) or if `density`'s shape doesn't match `prep.nbasis()` —
/// never a fabricated/clamped charge vector.
pub fn cosmo_reaction_field(
    mol: &Molecule,
    prep: &PreparedBasis,
    cavity: &CosmoCavity,
    config: &CosmoConfig,
    density: &Array2<f64>,
) -> Result<CosmoResult, FerricError> {
    let nbas = prep.nbasis();
    if density.shape() != [nbas, nbas] {
        return Err(FerricError::General(format!(
            "cosmo_reaction_field: density shape {:?} != ({nbas},{nbas})",
            density.shape()
        )));
    }
    config.validate()?;

    if cavity.geometry != geometry_of(mol) {
        return Err(FerricError::General(
            "cosmo_reaction_field: the CosmoCavity was built for a different molecular \
             geometry (stale cavity and S factor); build a new CosmoCavity for this geometry"
                .into(),
        ));
    }

    // Per-segment solute potential v_k = V_nuc(s_k) − Σ_uv D_uv (uv|1/|r−s_k|),
    // the electronic term through the shared batched kernel of the PCM crate
    // (libint2 for a basis it refuses).
    let points: Vec<[f64; 3]> = cavity.segments.iter().map(|s| s.pos).collect();
    let rep = {
        let stage = ferric_core::timing::Stage::start("cosmo:potential_at_segments");
        let rep = ferric_pcm::potential::electron_potential_at_points(prep, density, &points);
        stage.end();
        rep?
    };
    let mut v = Array1::<f64>::zeros(points.len());
    for (k, (seg, v_rep)) in cavity.segments.iter().zip(&rep).enumerate() {
        // Nuclear contribution: V_nuc(s_k) = sum_A Z_A_eff / |s_k - R_A|
        // (real atoms only; ghosts contribute zero effective charge).
        let mut v_nuc = 0.0_f64;
        for atom in &mol.atoms {
            if atom.ghost {
                continue;
            }
            let dx = seg.pos[0] - atom.x;
            let dy = seg.pos[1] - atom.y;
            let dz = seg.pos[2] - atom.zpos;
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r < 1e-10 {
                return Err(FerricError::General(format!(
                    "cosmo_reaction_field: segment {k} coincides with an atom center"
                )));
            }
            v_nuc += atom.effective_z() as f64 / r;
        }
        v[k] = v_nuc - v_rep;
    }

    // Solve S q = -f(eps) v for the apparent surface charges, against the
    // cavity's factor of S (a config naming another S kind factors its own).
    let rhs = -config.f_epsilon() * &v;
    let stage = ferric_core::timing::Stage::start("cosmo:charge_solve");
    let charges = if cavity.s_factor.0 == config.s_matrix_kind {
        cavity.s_factor.1.solve(&rhs)
    } else {
        factor_s(&cavity.segments, config.s_matrix_kind)?.solve(&rhs)
    };
    stage.end();
    let charges = charges.map_err(|e| {
        FerricError::Lapack(format!(
            "cosmo: segment-interaction-matrix solve failed (singular S — degenerate cavity?): {e}"
        ))
    })?;

    // E_cosmo = 1/2 sum_k q_k v_k.
    let e_cosmo = 0.5 * charges.dot(&v);

    // V_reaction = sum_k q_k <mu| -1/|r-s_k| |nu>: a real charge q_k at s_k
    // acts on the electrons like a nucleus (the PCM reaction-field operator).
    let v_reaction = {
        let stage = ferric_core::timing::Stage::start("cosmo:reaction_field_operator");
        let op = ferric_pcm::potential::point_charge_operator(
            prep,
            &points,
            charges
                .as_slice()
                .expect("solve returns a contiguous vector"),
        );
        stage.end();
        op?
    };

    Ok(CosmoResult {
        v_reaction,
        e_cosmo,
        charges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use ferric_testkit::molecules::water_xyz;

    #[test]
    fn bondi_radius_known_elements() {
        // H = 1.20 Angstrom, O = 1.52 Angstrom (Bondi 1964).
        let rh = bondi_radius_bohr(1).unwrap();
        let ro = bondi_radius_bohr(8).unwrap();
        assert!((rh - 1.20 * ANGSTROM_TO_BOHR).abs() < 1e-10);
        assert!((ro - 1.52 * ANGSTROM_TO_BOHR).abs() < 1e-10);
    }

    #[test]
    fn bondi_radius_unsupported_element_errors() {
        // No fabricated fallback: an element with no tabulated radius must
        // hard-error, e.g. Z=118 (Oganesson, absurdly out of scope).
        let err = bondi_radius_bohr(118);
        assert!(err.is_err());
    }

    #[test]
    fn f_epsilon_matches_pyscf_cosmo_convention() {
        // f(eps) = (eps-1)/(eps+0.5); water eps=78.39 -> ~0.9810.
        let cfg = CosmoConfig {
            epsilon: 78.39,
            ..Default::default()
        };
        let f = cfg.f_epsilon();
        let expected = (78.39 - 1.0) / (78.39 + 0.5);
        assert!((f - expected).abs() < 1e-12);
        assert!(
            f > 0.98 && f < 1.0,
            "f(eps) for water should be close to 1 (near-conductor limit), got {f}"
        );
    }

    #[test]
    fn f_epsilon_vacuum_limit_is_zero() {
        // eps -> 1 (vacuum): f(eps) -> 0, no screening.
        let cfg = CosmoConfig {
            epsilon: 1.0 + 1e-9,
            ..Default::default()
        };
        assert!(cfg.f_epsilon().abs() < 1e-6);
    }

    #[test]
    fn config_rejects_invalid_epsilon() {
        let cfg = CosmoConfig {
            epsilon: 0.5,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
        let cfg2 = CosmoConfig {
            epsilon: f64::NAN,
            ..Default::default()
        };
        assert!(cfg2.validate().is_err());
    }

    #[test]
    fn config_rejects_invalid_lebedev_order() {
        // 7 is no Lebedev rule; 230 is one, with negative weights.
        for order in [7, 230] {
            let cfg = CosmoConfig {
                lebedev_order: order,
                ..Default::default()
            };
            assert!(cfg.validate().is_err(), "{order}");
        }
        for order in ferric_pcm::SUPPORTED_LEBEDEV_ORDERS {
            let cfg = CosmoConfig {
                lebedev_order: order,
                ..Default::default()
            };
            assert!(cfg.validate().is_ok(), "{order}");
        }
    }

    #[test]
    fn cavity_build_water_nonzero_segments() {
        let mol = water_xyz();
        let cfg = CosmoConfig::default();
        let cavity = CosmoCavity::build(&mol, &cfg).unwrap();
        assert!(cavity.n_segments() > 0);
        assert!(cavity.total_area() > 0.0);
        // Sanity: total area should be less than the sum of full sphere
        // areas (some area is buried at the O-H bonds) but not by too much
        // for a small bent triatomic (most of each sphere stays exposed).
        let r_o = bondi_radius_bohr(8).unwrap() * cfg.radius_scale;
        let r_h = bondi_radius_bohr(1).unwrap() * cfg.radius_scale;
        let full_area = 4.0 * std::f64::consts::PI * (r_o * r_o + 2.0 * r_h * r_h);
        assert!(cavity.total_area() < full_area);
        assert!(cavity.total_area() > 0.5 * full_area);
    }

    #[test]
    fn cavity_build_ghost_only_errors() {
        let mut mol = water_xyz();
        for atom in mol.atoms.iter_mut() {
            atom.ghost = true;
        }
        let cfg = CosmoConfig::default();
        assert!(CosmoCavity::build(&mol, &cfg).is_err());
    }

    #[test]
    fn s_matrix_symmetric_and_diagonal_positive_point_charge() {
        let mol = water_xyz();
        let cfg = CosmoConfig {
            lebedev_order: 26,
            ..Default::default()
        };
        let cavity = CosmoCavity::build(&mol, &cfg).unwrap();
        let s = build_s_matrix(&cavity.segments, SMatrixKind::PointCharge);
        let n = cavity.n_segments();
        for k in 0..n {
            assert!(s[(k, k)] > 0.0, "diagonal must be positive");
            for l in 0..n {
                assert!(
                    (s[(k, l)] - s[(l, k)]).abs() < 1e-12,
                    "S not symmetric at ({k},{l})"
                );
            }
        }
    }

    #[test]
    fn s_matrix_symmetric_and_diagonal_positive_gaussian_smeared() {
        let mol = water_xyz();
        let cfg = CosmoConfig {
            lebedev_order: 26,
            ..Default::default()
        };
        let cavity = CosmoCavity::build(&mol, &cfg).unwrap();
        let s = build_s_matrix(&cavity.segments, SMatrixKind::GaussianSmeared);
        let n = cavity.n_segments();
        for k in 0..n {
            assert!(s[(k, k)] > 0.0, "diagonal must be positive");
            for l in 0..n {
                assert!(
                    (s[(k, l)] - s[(l, k)]).abs() < 1e-12,
                    "S not symmetric at ({k},{l})"
                );
            }
        }
    }

    fn water_ccpvdz() -> (Molecule, PreparedBasis) {
        let mol = water_xyz();
        let bs = ferric_core::basis::bundled("cc-pvdz").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        (mol, prep)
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

    /// The batched-kernel COSMO step against the per-segment libint2
    /// construction it replaced (libint probe per segment for `v`, a fresh
    /// LU of `S` for `q`, libint point charges for `V_reaction`). Different
    /// integral kernels and summation order, so rounding-equal: the kernel's
    /// per-integral bar against libint is `1e-12 * max(1, max|A|)`, giving
    /// `|dv| <= 1e-12 * A_scale * sum|D|` (A_scale <= ~1 at segments ≥ 2 Bohr
    /// from nuclei); `E_cosmo` is asserted at 1e-10 Ha (the brief's SCF bar),
    /// `q` and `V_reaction` at 1e-10.
    #[test]
    fn reaction_field_matches_the_per_segment_libint_reference() {
        let (mol, prep) = water_ccpvdz();
        let d = test_density(prep.nbasis());
        for kind in [SMatrixKind::GaussianSmeared, SMatrixKind::PointCharge] {
            let cfg = CosmoConfig {
                s_matrix_kind: kind,
                ..Default::default()
            };
            let cavity = CosmoCavity::build(&mol, &cfg).unwrap();
            let got = cosmo_reaction_field(&mol, &prep, &cavity, &cfg, &d).unwrap();

            let pts: Vec<[f64; 3]> = cavity.segments.iter().map(|s| s.pos).collect();
            let rep = ferric_pcm::potential::electron_potential_libint(&prep, &d, &pts).unwrap();
            let v = Array1::from_iter(pts.iter().zip(&rep).map(|(p, r)| {
                let nuc: f64 = mol
                    .atoms
                    .iter()
                    .map(|a| {
                        let dx = p[0] - a.x;
                        let dy = p[1] - a.y;
                        let dz = p[2] - a.zpos;
                        a.effective_z() as f64 / (dx * dx + dy * dy + dz * dz).sqrt()
                    })
                    .sum();
                nuc - r
            }));
            let rhs = -cfg.f_epsilon() * &v;
            let q = build_s_matrix(&cavity.segments, kind).solve(&rhs).unwrap();
            let e_ref = 0.5 * q.dot(&v);
            let v_ref = ferric_pcm::potential::point_charge_operator_libint(
                &prep,
                &pts,
                q.as_slice().unwrap(),
            )
            .unwrap();

            let de = (got.e_cosmo - e_ref).abs();
            let dq = (&got.charges - &q)
                .iter()
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            let dv = (&got.v_reaction - &v_ref)
                .iter()
                .fold(0.0_f64, |m, x| m.max(x.abs()));
            eprintln!("{kind:?}: |dE| {de:.2e}, max|dq| {dq:.2e}, max|dV| {dv:.2e}, E {e_ref:.6e}");
            assert!(e_ref.abs() > 1e-3, "{kind:?}: test must be non-trivial");
            assert!(de <= 1e-10, "{kind:?}: |dE_cosmo| {de:e}");
            assert!(dq <= 1e-10, "{kind:?}: max|dq| {dq:e}");
            assert!(dv <= 1e-10, "{kind:?}: max|dV| {dv:e}");
        }
    }

    /// The COSMO step is the same bits in pools of 1 and 6 threads (fixed
    /// batching in the shared kernel; the factor of `S` is built where the
    /// cavity is built, here inside each pool, so at one BLAS thread).
    #[test]
    fn reaction_field_is_pool_size_invariant() {
        let (mol, prep) = water_ccpvdz();
        let d = test_density(prep.nbasis());
        let cfg = CosmoConfig::default();
        let run = |n: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| {
                    let cavity = CosmoCavity::build(&mol, &cfg).unwrap();
                    cosmo_reaction_field(&mol, &prep, &cavity, &cfg, &d).unwrap()
                })
        };
        let (a, b) = (run(1), run(6));
        assert_eq!(a.e_cosmo.to_bits(), b.e_cosmo.to_bits());
        assert!(a
            .v_reaction
            .iter()
            .zip(b.v_reaction.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    /// A cavity (and its factor of `S`) is tied to the geometry it was built
    /// for: a geometry step must build a new one, never reuse the stale one.
    #[test]
    fn geometry_change_invalidates_the_cavity_and_s_factor() {
        let (mol, prep) = water_ccpvdz();
        let d = test_density(prep.nbasis());
        let cfg = CosmoConfig::default();
        let cavity = CosmoCavity::build(&mol, &cfg).unwrap();
        let old = cosmo_reaction_field(&mol, &prep, &cavity, &cfg, &d).unwrap();

        let mut moved = mol.clone();
        moved.atoms[2].zpos += 0.05;
        let bs = ferric_core::basis::bundled("cc-pvdz").unwrap();
        let prep_moved = PreparedBasis::new(&moved, &bs).unwrap();
        let err = cosmo_reaction_field(&moved, &prep_moved, &cavity, &cfg, &d)
            .expect_err("a stale cavity must be refused at a new geometry");
        assert!(err.to_string().contains("different molecular"), "{err}");

        let fresh = CosmoCavity::build(&moved, &cfg).unwrap();
        let new = cosmo_reaction_field(&moved, &prep_moved, &fresh, &cfg, &d).unwrap();
        assert_ne!(new.e_cosmo.to_bits(), old.e_cosmo.to_bits());
    }
}
