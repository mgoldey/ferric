//! Variable-cell coordinates for a periodic optimization driven by the
//! analytic stress: the map from a flat optimizer vector to a lattice and
//! atom positions, and the composite gradient of the enthalpy back onto that
//! vector. Pure arithmetic; no SCF, no I/O.
//!
//! # Coordinates
//!
//! The initial lattice `A0` (rows `a0_i`) is the reference. The cell is
//! described by a deformation `F = I + e`, with `e` SYMMETRIC (six degrees of
//! freedom, no rigid rotation of the cell, which the energy cannot see):
//!
//! ```text
//!   a_i = F a0_i          (lattice rows)
//!   r_A = F r~_A          (atoms; r~ is the REFERENCE-frame position, so the
//!                          fractional coordinates are those of r~ in A0)
//! ```
//!
//! The optimizer vector is `x = [r~ (3 N atoms), cell DOFs]`. The cell DOFs
//! are `L e` with `L = Omega0^(1/3)` ([`CellCoords::length`]) and the six
//! symmetric components weighted so the Frobenius norm of `e` is the Euclidean
//! norm of the DOFs: diagonal `L e_aa`, off-diagonal `sqrt(2) L e_ab`
//! (a < b). A cell DOF is therefore a LENGTH (the displacement of a lattice
//! vector of length `L` per unit strain), so a shared trust radius means a
//! comparable displacement for atoms and cell, and the cell gradient
//! `dH/dx_cell` is in Hartree/Bohr like a force. The isotropic mode has one DOF,
//! `F = (1 + e) I`, `x_cell = L e`.
//!
//! # Gradient
//!
//! The stress is `sigma_ab = Omega^-1 dE/d eps_ab` under `r -> (1 + eps) r`
//! with fractional coordinates fixed (`crate::stress`; not symmetrized). At the
//! current `F`, a change `dF` acts on the cell as the strain
//! `eps = dF F^-1` (lattice `(1 + eps) F a0 = (F + dF) a0`, atoms likewise at
//! fixed `r~`), so
//!
//! ```text
//!   dE = Omega sum_ab sigma_ab (dF F^-1)_ab   =>   dE/dF = Omega sigma F^-T .
//! ```
//!
//! With the external pressure `P` the optimized quantity is the enthalpy
//! `H = E + P Omega`, `Omega = Omega0 det F`, `dOmega/dF = Omega F^-T`:
//!
//! ```text
//!   dH/dF = Omega (sigma + P I) F^-T                     (cell)
//!   dH/dr~ = F^T dE/dr                                   (atoms, r = F r~)
//! ```
//!
//! and `sigma = -P I` is the stationary condition. A symmetric `e` sends the
//! gradient onto the DOFs as `G_ab + G_ba` (a < b), `G_aa` (diagonal), then
//! divides by `L` (and by `sqrt(2)` for the weighted off-diagonals). The
//! isotropic mode is the trace: `dH/de = sum_a dH/dF_aa = Omega tr(sigma + P I)
//! / (1 + e)` because `F^-T = I/(1 + e)`.
//!
//! Only the symmetric part of `sigma` enters (the antisymmetric part is a
//! rotation torque: zero for a rotation-invariant energy, the orientation noise of
//! an atom-centred XC grid otherwise), which makes `sym(sigma) = -P I` exactly
//! the stationary condition. Without it the stationary point of the symmetric-`F`
//! gradient shifts by (antisymmetric part) x (anisotropy of `F`), measured 0.1 GPa on
//! a 30 x 50 grid.
//!
//! The atom gradient is the force in the DEFORMED frame mapped by `F^T`
//! (the chain rule of `r = F r~`); the cell gradient holds `r~` fixed, which
//! is exactly the fractional-coordinate-fixed strain the stress differentiates.

use ferric_core::FerricError;

/// 3x3 matrix, row major.
pub type Mat3 = [[f64; 3]; 3];

/// Which cell degrees of freedom move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellMode {
    /// Six symmetric strain components (shape and volume).
    Full,
    /// One isotropic strain: `F = (1 + e) I` (volume only, shape fixed).
    Isotropic,
}

impl CellMode {
    /// Number of cell degrees of freedom.
    pub fn n_dof(self) -> usize {
        match self {
            CellMode::Full => 6,
            CellMode::Isotropic => 1,
        }
    }
}

/// TEST ONLY: a deliberate defect of the composite gradient, for the mutation
/// tests (`tests/pbc_cellopt.rs` and the CLI anchor). Never set in production.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellGradMutation {
    /// The stress enters with the wrong sign.
    SigmaSign,
    /// `F^-T` dropped: the stress is used as `Omega (sigma + P I)` raw.
    NoFInvT,
    /// The `P I` term dropped from the cell gradient (the enthalpy's `P Omega`).
    NoPressure,
    /// The atom gradient is not mapped by `F^T` (`dE/dr` used as `dE/dr~`).
    AtomsUnmapped,
}

/// The deformed cell an optimizer vector describes.
#[derive(Debug, Clone, PartialEq)]
pub struct DeformedCell {
    /// `F = I + e`.
    pub f: Mat3,
    /// Lattice rows `F a0_i`, Bohr.
    pub lattice: Mat3,
    /// Atom positions `F r~`, flat `[x0, y0, z0, x1, ...]`, Bohr.
    pub positions: Vec<f64>,
    /// `Omega0 det F`, Bohr^3.
    pub volume: f64,
}

/// The variable-cell coordinate system of one optimization (see the module
/// doc).
#[derive(Debug, Clone)]
pub struct CellCoords {
    mode: CellMode,
    lattice0: Mat3,
    omega0: f64,
    length: f64,
    n_atoms: usize,
}

fn det3(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// `m^-1`, `None` for a (numerically) singular matrix.
fn inv3(m: &Mat3) -> Option<Mat3> {
    let d = det3(m);
    if !d.is_finite() || d.abs() < 1e-14 {
        return None;
    }
    let c = |r: usize, s: usize| {
        let (r1, r2) = ((r + 1) % 3, (r + 2) % 3);
        let (s1, s2) = ((s + 1) % 3, (s + 2) % 3);
        m[r1][s1] * m[r2][s2] - m[r1][s2] * m[r2][s1]
    };
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            // inverse = adj / det = cofactor^T / det
            *v = c(j, i) / d;
        }
    }
    Some(out)
}

fn matvec(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    let mut o = [0.0; 3];
    for (a, oa) in o.iter_mut().enumerate() {
        *oa = m[a][0] * v[0] + m[a][1] * v[1] + m[a][2] * v[2];
    }
    o
}

fn transpose(m: &Mat3) -> Mat3 {
    let mut t = [[0.0; 3]; 3];
    for (a, row) in t.iter_mut().enumerate() {
        for (b, v) in row.iter_mut().enumerate() {
            *v = m[b][a];
        }
    }
    t
}

fn matmul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut o = [[0.0; 3]; 3];
    for (i, row) in o.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

/// Smallest `det F` an optimizer step may reach: a cell squeezed to a tenth of
/// its volume is a runaway step, not a geometry (and a negative determinant
/// would flip handedness).
const MIN_DET_F: f64 = 0.1;

impl CellCoords {
    /// The coordinates relative to `lattice0` (Bohr, rows) for `n_atoms`.
    ///
    /// # Errors
    /// A non-finite or singular lattice.
    pub fn new(mode: CellMode, lattice0: Mat3, n_atoms: usize) -> Result<Self, FerricError> {
        if lattice0.iter().flatten().any(|v| !v.is_finite()) {
            return Err(FerricError::General(
                "CellCoords: non-finite lattice".to_string(),
            ));
        }
        let omega0 = det3(&lattice0).abs();
        if !(omega0 > 0.0) || inv3(&lattice0).is_none() {
            return Err(FerricError::General(
                "CellCoords: singular lattice".to_string(),
            ));
        }
        Ok(Self {
            mode,
            lattice0,
            omega0,
            length: omega0.cbrt(),
            n_atoms,
        })
    }

    /// The mode.
    pub fn mode(&self) -> CellMode {
        self.mode
    }

    /// The length `L = Omega0^(1/3)` (Bohr) that turns a strain into a cell
    /// coordinate.
    pub fn length(&self) -> f64 {
        self.length
    }

    /// The reference volume `Omega0` (Bohr^3).
    pub fn reference_volume(&self) -> f64 {
        self.omega0
    }

    /// Length of the optimizer vector: `3 N + n_dof`.
    pub fn len(&self) -> usize {
        3 * self.n_atoms + self.mode.n_dof()
    }

    /// `true` for a zero-atom, zero-DOF vector (never constructed).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The optimizer vector of the undeformed cell with atoms at `positions`
    /// (flat, Bohr; `F = I` so `r~ = r`).
    pub fn initial(&self, positions: &[f64]) -> Result<Vec<f64>, FerricError> {
        if positions.len() != 3 * self.n_atoms {
            return Err(FerricError::General(format!(
                "CellCoords::initial: {} coordinates for {} atoms",
                positions.len(),
                self.n_atoms
            )));
        }
        let mut x = positions.to_vec();
        x.extend(std::iter::repeat_n(0.0, self.mode.n_dof()));
        Ok(x)
    }

    /// The deformation `F` of the cell coordinates `xc` (length `n_dof`).
    pub fn deformation(&self, xc: &[f64]) -> Mat3 {
        let l = self.length;
        let mut f = [[0.0; 3]; 3];
        for (a, row) in f.iter_mut().enumerate() {
            row[a] = 1.0;
        }
        match self.mode {
            CellMode::Isotropic => {
                for (a, row) in f.iter_mut().enumerate() {
                    row[a] += xc[0] / l;
                }
            }
            CellMode::Full => {
                for a in 0..3 {
                    f[a][a] += xc[a] / l;
                }
                let s = std::f64::consts::FRAC_1_SQRT_2 / l;
                // DOF order after the diagonal: (0,1), (0,2), (1,2).
                for (k, (a, b)) in [(0, 1), (0, 2), (1, 2)].into_iter().enumerate() {
                    let e = xc[3 + k] * s;
                    f[a][b] += e;
                    f[b][a] += e;
                }
            }
        }
        f
    }

    /// The deformed cell of the optimizer vector `x`.
    ///
    /// # Errors
    /// A wrong length, non-finite entries, or a deformation with
    /// `det F < 0.1` (a runaway step).
    pub fn physical(&self, x: &[f64]) -> Result<DeformedCell, FerricError> {
        if x.len() != self.len() {
            return Err(FerricError::General(format!(
                "CellCoords::physical: vector of {} for {} expected",
                x.len(),
                self.len()
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(FerricError::General(
                "CellCoords::physical: non-finite coordinates".to_string(),
            ));
        }
        let f = self.deformation(&x[3 * self.n_atoms..]);
        let det = det3(&f);
        if det < MIN_DET_F {
            return Err(FerricError::General(format!(
                "cell relaxation step collapsed the cell: det F = {det:.4} < {MIN_DET_F} \
                 (a runaway step; lower [optimize] trust_radius)"
            )));
        }
        let mut lattice = [[0.0; 3]; 3];
        for (row, a0) in lattice.iter_mut().zip(&self.lattice0) {
            *row = matvec(&f, *a0);
        }
        let mut positions = Vec::with_capacity(3 * self.n_atoms);
        for r in x[..3 * self.n_atoms].chunks(3) {
            positions.extend_from_slice(&matvec(&f, [r[0], r[1], r[2]]));
        }
        Ok(DeformedCell {
            f,
            lattice,
            positions,
            volume: self.omega0 * det,
        })
    }

    /// The enthalpy `H = E + P Omega` (Hartree; `pressure` in Hartree/Bohr^3).
    pub fn enthalpy(energy: f64, pressure: f64, volume: f64) -> f64 {
        energy + pressure * volume
    }

    /// The gradient of the enthalpy with respect to the optimizer vector.
    ///
    /// `de_dr` is the analytic force gradient `dE/dr` in the DEFORMED frame
    /// (flat, Hartree/Bohr), `sigma` the analytic stress (Hartree/Bohr^3, not
    /// symmetrized) at that deformed cell, `pressure` in Hartree/Bohr^3.
    /// `at` is the deformed cell the SCF was run on (from
    /// [`CellCoords::physical`]).
    ///
    /// # Errors
    /// A wrong `de_dr` length.
    pub fn gradient(
        &self,
        at: &DeformedCell,
        de_dr: &[f64],
        sigma: &Mat3,
        pressure: f64,
    ) -> Result<Vec<f64>, FerricError> {
        self.gradient_with(at, de_dr, sigma, pressure, None)
    }

    /// [`CellCoords::gradient`] with an optional TEST-ONLY defect.
    #[doc(hidden)]
    pub fn gradient_with(
        &self,
        at: &DeformedCell,
        de_dr: &[f64],
        sigma: &Mat3,
        pressure: f64,
        mutation: Option<CellGradMutation>,
    ) -> Result<Vec<f64>, FerricError> {
        if de_dr.len() != 3 * self.n_atoms {
            return Err(FerricError::General(format!(
                "CellCoords::gradient: force gradient of {} for {} atoms",
                de_dr.len(),
                self.n_atoms
            )));
        }
        let f = &at.f;
        let ft = transpose(f);
        let f_inv = inv3(f).ok_or_else(|| {
            FerricError::General("CellCoords::gradient: singular deformation".to_string())
        })?;
        let f_inv_t = transpose(&f_inv);
        let mut g = Vec::with_capacity(self.len());
        // dH/dr~ = F^T dE/dr.
        for gr in de_dr.chunks(3) {
            if mutation == Some(CellGradMutation::AtomsUnmapped) {
                g.extend_from_slice(gr);
            } else {
                g.extend_from_slice(&matvec(&ft, [gr[0], gr[1], gr[2]]));
            }
        }
        // dH/dF = Omega (sigma + P I) F^-T.
        let sign = if mutation == Some(CellGradMutation::SigmaSign) {
            -1.0
        } else {
            1.0
        };
        let p = if mutation == Some(CellGradMutation::NoPressure) {
            0.0
        } else {
            pressure
        };
        // The antisymmetric part of sigma is the torque of a rotation, which
        // the energy of a rotation-invariant model does not feel; in a
        // numerical model it is the orientation noise of the XC grid. A rotation
        // is not a degree of freedom of this optimizer, so only the symmetric
        // part drives it, and the stationary point is `sym(sigma) = -P I`
        // exactly (see `symmetrized`).
        let mut s = symmetrized(sigma);
        for (a, row) in s.iter_mut().enumerate() {
            for v in row.iter_mut() {
                *v *= sign;
            }
            row[a] += p;
        }
        let dh_df = if mutation == Some(CellGradMutation::NoFInvT) {
            let mut m = s;
            for v in m.iter_mut().flatten() {
                *v *= at.volume;
            }
            m
        } else {
            let mut m = matmul(&s, &f_inv_t);
            for v in m.iter_mut().flatten() {
                *v *= at.volume;
            }
            m
        };
        let l = self.length;
        match self.mode {
            CellMode::Isotropic => {
                // F = (1 + e) I: dH/de = sum_a dH/dF_aa.
                g.push((dh_df[0][0] + dh_df[1][1] + dh_df[2][2]) / l);
            }
            CellMode::Full => {
                for (a, row) in dh_df.iter().enumerate() {
                    g.push(row[a] / l);
                }
                let s2 = std::f64::consts::SQRT_2;
                for (a, b) in [(0, 1), (0, 2), (1, 2)] {
                    g.push((dh_df[a][b] + dh_df[b][a]) / (s2 * l));
                }
            }
        }
        Ok(g)
    }
}

impl CellMode {
    /// The stress residual (Hartree/Bohr^3) of `sigma` at external pressure `P`
    /// that THIS mode can drive to zero: `max |sym(sigma) + P I|` when the whole
    /// cell moves, `|tr(sigma)/3 + P|` (the pressure) when only the volume does
    /// (the deviatoric stress of a fixed shape is not a residual). Infinity for
    /// a non-finite stress.
    pub fn stress_residual(self, sigma: &Mat3, pressure: f64) -> f64 {
        match self {
            CellMode::Full => stress_residual_max(sigma, pressure),
            CellMode::Isotropic => {
                let r = ((sigma[0][0] + sigma[1][1] + sigma[2][2]) / 3.0 + pressure).abs();
                if r.is_finite() {
                    r
                } else {
                    f64::INFINITY
                }
            }
        }
    }
}

/// `(sigma + sigma^T) / 2`.
pub fn symmetrized(sigma: &Mat3) -> Mat3 {
    let mut s = [[0.0; 3]; 3];
    for (a, row) in s.iter_mut().enumerate() {
        for (b, v) in row.iter_mut().enumerate() {
            *v = 0.5 * (sigma[a][b] + sigma[b][a]);
        }
    }
    s
}

/// `max_ab |sym(sigma)_ab - sigma_ab|`: the size of the antisymmetric part
/// dropped by [`CellCoords::gradient`] (Hartree/Bohr^3; infinity for a NaN).
pub fn antisymmetric_max(sigma: &Mat3) -> f64 {
    let mut m = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            let v = 0.5 * (sigma[a][b] - sigma[b][a]);
            if !v.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(v.abs());
        }
    }
    m
}

/// `max_ab |sigma_ab + P delta_ab|` over the SYMMETRIC part of the residual
/// (Hartree/Bohr^3; a non-finite entry gives infinity, never a silent pass).
pub fn stress_residual_max(sigma: &Mat3, pressure: f64) -> f64 {
    let mut m = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            let v = 0.5 * (sigma[a][b] + sigma[b][a]) + if a == b { pressure } else { 0.0 };
            if !v.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(v.abs());
        }
    }
    m
}
