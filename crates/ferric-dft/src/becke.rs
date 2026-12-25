//! Becke fuzzy atomic weights for atomic partition of space.
//!
//! Becke 1988 (J. Chem. Phys. 88, 2547): each atom A gets a smooth weight
//! function `w^A(r) ∈ [0, 1]` of position, with `Σ_A w^A(r) = 1` everywhere.
//! The weight depends only on **geometry** (atom positions and atomic-size
//! radii) — no electron density required, unlike Hirshfeld.
//!
//! Construction:
//!
//! 1. For each pair (A, B): hyperbolic coordinate
//!    `μ_AB(r) = (r_A − r_B) / R_AB` where `r_X = |r − R_X|`.
//! 2. Bragg-Slater size correction: rescale μ by `a_AB` to bias the
//!    boundary toward the smaller atom.
//! 3. Apply Becke smoothing polynomial three times: `f(f(f(μ)))`,
//!    `f(x) = (3 x − x³) / 2`.
//! 4. Cell function `s_AB = (1 − f(f(f(μ_AB)))) / 2`.
//! 5. Cell function `P_A = Π_{B ≠ A} s_AB`.
//! 6. Normalized weight: `w^A = P_A / Σ_B P_B`.

use ferric_core::mol::Molecule;

/// Bragg-Slater atomic radius of element `z` in Bohr, from [`BRAGG_ANGSTROM`]
/// (1.0 Å outside its range, Z > 130). Becke 1988 recommends a slight
/// modification (Becke radii), but Bragg-Slater is the common default and the
/// one PySCF uses.
pub(crate) fn bragg_slater_bohr(z: i32) -> f64 {
    let r_a = usize::try_from(z)
        .ok()
        .and_then(|i| BRAGG_ANGSTROM.get(i))
        .copied()
        .unwrap_or(1.0);
    r_a * ferric_core::units::ANGSTROM_TO_BOHR
}

/// Bragg–Slater radii in Å indexed by Z (index 0 is PySCF's ghost-atom value):
/// PySCF's `pyscf.data.radii.BRAGG` (Slater's 1964 radii) for every element
/// except the noble gases He, Ne and Ar, which Slater's table does not give.
/// There ferric keeps its own 0.30 / 0.45 / 0.71 Å where PySCF chose 1.40 /
/// 1.50 / 1.80: cDFT defines its constrained populations through this Becke
/// partition, and ferric's HeNe+ cDFT results are stated on these values.
/// Consequence: a KS energy of a molecule containing He, Ne or Ar is
/// integrated on a different Becke partition from PySCF's (both converge to
/// the same energy with the grid; they agree only to the grid error).
/// Becke partitioning (`becke_atomic_radii_adjust`) and NWChem pruning both
/// read this table.
const BRAGG_ANGSTROM: [f64; 131] = [
    1.999999, 0.35, 0.3, 1.45, 1.05, 0.85, 0.7, 0.65, 0.6, 0.5, // Z=0..9
    0.45, 1.8, 1.5, 1.25, 1.1, 1.0, 1.0, 1.0, 0.71, 2.2, // Z=10..19
    1.8, 1.6, 1.4, 1.35, 1.4, 1.4, 1.4, 1.35, 1.35, 1.35, // Z=20..29
    1.35, 1.3, 1.25, 1.15, 1.15, 1.15, 1.9, 2.35, 2.0, 1.8, // Z=30..39
    1.55, 1.45, 1.45, 1.35, 1.3, 1.35, 1.4, 1.6, 1.55, 1.55, // Z=40..49
    1.45, 1.45, 1.4, 1.4, 2.1, 2.6, 2.15, 1.95, 1.85, 1.85, // Z=50..59
    1.85, 1.85, 1.85, 1.85, 1.8, 1.75, 1.75, 1.75, 1.75, 1.75, // Z=60..69
    1.75, 1.75, 1.55, 1.45, 1.35, 1.35, 1.3, 1.35, 1.35, 1.35, // Z=70..79
    1.5, 1.9, 1.8, 1.6, 1.9, 1.45, 2.1, 1.8, 2.15, 1.95, // Z=80..89
    1.8, 1.8, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, // Z=90..99
    1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, // Z=100..109
    1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, // Z=110..119
    1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, // Z=120..129
    1.75, // Z=130..130
];

/// Becke smoothing polynomial f(x) = (3x - x³) / 2, applied n times.
/// n = 3 is the standard choice (Becke 1988).
fn becke_smoothing(mu: f64, n_iter: usize) -> f64 {
    let mut x = mu;
    for _ in 0..n_iter {
        x = 0.5 * x * (3.0 - x * x);
    }
    x
}

/// Becke fuzzy weight `w^A(r)` for atom `a_idx` evaluated at position `r`.
///
/// Linear in atom count (Σ_B P_B normalization), quadratic in atom count
/// per atom (Π_{B≠A} s_AB).
pub fn becke_weight(mol: &Molecule, a_idx: usize, r: [f64; 3]) -> f64 {
    let natoms = mol.atoms.len();
    if natoms == 0 {
        return 0.0;
    }
    if natoms == 1 {
        return 1.0;
    }
    // Distances r_X = |r - R_X|.
    let mut r_dists = vec![0.0_f64; natoms];
    for x in 0..natoms {
        let dx = r[0] - mol.atoms[x].x;
        let dy = r[1] - mol.atoms[x].y;
        let dz = r[2] - mol.atoms[x].zpos;
        r_dists[x] = (dx * dx + dy * dy + dz * dz).sqrt();
    }

    // Cell functions P_A = Π_{B ≠ A} s_AB(μ_AB).
    let mut p_cell = vec![1.0_f64; natoms];
    for a in 0..natoms {
        let ra_z = mol.atoms[a].z;
        let r_a_bs = bragg_slater_bohr(ra_z);
        for b in 0..natoms {
            if a == b {
                continue;
            }
            let rb_z = mol.atoms[b].z;
            let r_b_bs = bragg_slater_bohr(rb_z);
            let dx = mol.atoms[a].x - mol.atoms[b].x;
            let dy = mol.atoms[a].y - mol.atoms[b].y;
            let dz = mol.atoms[a].zpos - mol.atoms[b].zpos;
            let r_ab = (dx * dx + dy * dy + dz * dz).sqrt();
            if r_ab < 1e-12 {
                continue; // degenerate; skip
            }
            // Hyperbolic coordinate.
            let mu = (r_dists[a] - r_dists[b]) / r_ab;
            // Bragg-Slater size correction (Becke Eq. A4):
            //   χ = R_A / R_B
            //   u = (χ - 1) / (χ + 1)
            //   a = u / (u² - 1)
            //   |a| ≤ 0.5 clipped
            //   ν = μ + a (1 - μ²)
            let chi = r_a_bs / r_b_bs;
            let u = (chi - 1.0) / (chi + 1.0);
            let a_corr = (u / (u * u - 1.0)).clamp(-0.5, 0.5);
            let nu = mu + a_corr * (1.0 - mu * mu);
            // Apply Becke smoothing 3 times.
            let smoothed = becke_smoothing(nu, 3);
            // Cell function s_AB.
            let s_ab = 0.5 * (1.0 - smoothed);
            p_cell[a] *= s_ab;
        }
    }
    let total: f64 = p_cell.iter().sum();
    if total < 1e-30 {
        return 0.0;
    }
    p_cell[a_idx] / total
}

/// All atom weights at one point (more efficient than calling becke_weight
/// N times, since the cell-function loop is shared).
pub fn becke_weights_all(mol: &Molecule, r: [f64; 3]) -> Vec<f64> {
    let natoms = mol.atoms.len();
    if natoms == 0 {
        return vec![];
    }
    if natoms == 1 {
        return vec![1.0];
    }
    let mut r_dists = vec![0.0_f64; natoms];
    for x in 0..natoms {
        let dx = r[0] - mol.atoms[x].x;
        let dy = r[1] - mol.atoms[x].y;
        let dz = r[2] - mol.atoms[x].zpos;
        r_dists[x] = (dx * dx + dy * dy + dz * dz).sqrt();
    }
    let mut p_cell = vec![1.0_f64; natoms];
    for a in 0..natoms {
        let r_a_bs = bragg_slater_bohr(mol.atoms[a].z);
        for b in 0..natoms {
            if a == b {
                continue;
            }
            let r_b_bs = bragg_slater_bohr(mol.atoms[b].z);
            let dx = mol.atoms[a].x - mol.atoms[b].x;
            let dy = mol.atoms[a].y - mol.atoms[b].y;
            let dz = mol.atoms[a].zpos - mol.atoms[b].zpos;
            let r_ab = (dx * dx + dy * dy + dz * dz).sqrt();
            if r_ab < 1e-12 {
                continue;
            }
            let mu = (r_dists[a] - r_dists[b]) / r_ab;
            let chi = r_a_bs / r_b_bs;
            let u = (chi - 1.0) / (chi + 1.0);
            let a_corr = (u / (u * u - 1.0)).clamp(-0.5, 0.5);
            let nu = mu + a_corr * (1.0 - mu * mu);
            let smoothed = becke_smoothing(nu, 3);
            let s_ab = 0.5 * (1.0 - smoothed);
            p_cell[a] *= s_ab;
        }
    }
    let total: f64 = p_cell.iter().sum();
    if total < 1e-30 {
        return vec![0.0; natoms];
    }
    p_cell.iter().map(|p| p / total).collect()
}

/// [`becke_weights_all`] for one molecule and many points: the per-pair geometry
/// once, and no allocation per point.
///
/// Every intermediate is the same expression on the same inputs as
/// [`becke_weights_all`], and the factors of each cell multiply in the same
/// ascending order, so [`Self::weight`] returns the same bits.
///
/// # Why stopping a cell at an exact zero keeps the bits
///
/// A cell whose product reached exactly `0.0` skips its remaining factors. That
/// could only matter through the sign of the zero: `+0.0 * s` is `-0.0` if a
/// later factor `s` were negative, and the sign would reach `P_home / total`. No
/// factor is negative, because `s = 0.5 * (1.0 - smoothed)` and `smoothed <= 1.0`
/// in round-to-nearest doubles, as follows. Write `f(x) = (0.5 * x) * (3.0 - x * x)`,
/// as [`becke_smoothing`] evaluates it, and `u = 2^-53`.
///
/// - Domain. [`Self::stop_limit`] admits a stop only if every `r_X < 2^30 * R_min`.
///   Then the rounding of `r_A - r_B` moves `|μ|` past the triangle inequality by
///   less than `2^-20`. `ν = μ + a(1 - μ²)` with `|a| <= 0.5` is monotone in `μ` with
///   `ν(±1) = ±1`, so `|ν| <= 1 + 2^-18`.
/// - `x = 1 - d`, `0 < d`, `x >= 1/√2`. `x` is a multiple of `u`, so `1 - 2d =
///   2x - 1` is a multiple of `2u`, which is representable and below `x²`, so
///   `x * x` rounds to at least it: `x² - (x * x) <= d²`. The subtraction rounds by at most `2^-52`. So
///   before the last rounding the product is at most `1 - d² + 2^-53(1 - d)`, below
///   the midpoint `1 + 2^-53`, and it rounds to at most `1.0`.
/// - `x = 1 + d`, `0 <= d < 2^-17`. The same argument gives at most
///   `1 - d² + 2^-54(1 + d)`, again below that midpoint.
/// - `|x| < 1/√2`. `|f(x)|` is below `0.89`. `f(-x) = -f(x)` exactly, since
///   round-to-nearest is symmetric, which gives the negative side.
///
/// So `f` maps the domain into `[-1, 1]`, and `[-1, 1]` into itself, which makes
/// `smoothed <= 1.0` and `s` in `[+0.0, 1.0]` after all three iterations. `1.0 -
/// smoothed` is `+0.0` when they are equal. A product of such factors from `1.0`
/// is never `-0.0` and stays `+0.0` once there.
///
/// Atoms under 2^-30 of the point's distance apart leave that domain (`f(-2.055)`
/// is `1.26`), as do non-finite coordinates. Such points run every factor.
pub(crate) struct BeckeTable {
    n: usize,
    xyz: Vec<[f64; 3]>,
    r_ab: Vec<f64>,
    /// `1.0 / r_ab` (unused where `r_ab < 1e-12`), as [`becke_weights_and_grad`]
    /// forms it per point. Empty unless built by [`Self::new_for_grad`].
    inv_r_ab: Vec<f64>,
    /// `R_A - R_B`, as [`becke_weights_and_grad`] forms it per point. Empty
    /// unless built by [`Self::new_for_grad`].
    r_ab_vec: Vec<[f64; 3]>,
    a_corr: Vec<f64>,
    stop_limit: f64,
    /// The cell smoothing (Becke 1988 or SSF); see [`partition_cell_factor`].
    scheme: PartitionScheme,
}

/// Per-thread work space of [`BeckeTable::weight`].
pub(crate) struct BeckeScratch {
    r: Vec<f64>,
    p: Vec<f64>,
}

impl BeckeTable {
    /// The Becke 1988 partition's table.
    pub(crate) fn new(mol: &Molecule) -> Self {
        Self::new_with(mol, PartitionScheme::Becke)
    }

    /// The table of `scheme`'s partition (same pair geometry and size
    /// adjustment; only the cell smoothing differs).
    pub(crate) fn new_with(mol: &Molecule, scheme: PartitionScheme) -> Self {
        let n = mol.atoms.len();
        let mut r_ab = vec![0.0; n * n];
        let mut a_corr = vec![0.0; n * n];
        let mut r_min = f64::INFINITY;
        for a in 0..n {
            let r_a_bs = bragg_slater_bohr(mol.atoms[a].z);
            for b in 0..n {
                if a == b {
                    continue;
                }
                let r_b_bs = bragg_slater_bohr(mol.atoms[b].z);
                let dx = mol.atoms[a].x - mol.atoms[b].x;
                let dy = mol.atoms[a].y - mol.atoms[b].y;
                let dz = mol.atoms[a].zpos - mol.atoms[b].zpos;
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                r_ab[a * n + b] = r;
                if r.is_nan() {
                    r_min = 0.0;
                } else if r >= 1e-12 {
                    r_min = r_min.min(r);
                }
                let chi = r_a_bs / r_b_bs;
                let u = (chi - 1.0) / (chi + 1.0);
                a_corr[a * n + b] = (u / (u * u - 1.0)).clamp(-0.5, 0.5);
            }
        }
        Self {
            n,
            xyz: mol.atoms.iter().map(|at| [at.x, at.y, at.zpos]).collect(),
            r_ab,
            inv_r_ab: Vec::new(),
            r_ab_vec: Vec::new(),
            a_corr,
            stop_limit: BECKE_STOP_RATIO * r_min,
            scheme,
        }
    }

    /// [`Self::new`] plus the pair geometry only [`Self::home_weight_grad`] reads
    /// (`1/R_AB` and `R_A - R_B`, `32·natoms²` bytes), which the energy-only users
    /// do without.
    #[cfg(test)]
    pub(crate) fn new_for_grad(mol: &Molecule) -> Self {
        Self::new_for_grad_with(mol, PartitionScheme::Becke)
    }

    /// [`Self::new_for_grad`] for `scheme`'s partition.
    pub(crate) fn new_for_grad_with(mol: &Molecule, scheme: PartitionScheme) -> Self {
        let mut t = Self::new_with(mol, scheme);
        let n = t.n;
        t.inv_r_ab = t.r_ab.iter().map(|&r| 1.0 / r).collect();
        t.r_ab_vec = (0..n * n)
            .map(|ab| {
                let (a, b) = (ab / n, ab % n);
                [
                    t.xyz[a][0] - t.xyz[b][0],
                    t.xyz[a][1] - t.xyz[b][1],
                    t.xyz[a][2] - t.xyz[b][2],
                ]
            })
            .collect();
        t
    }

    pub(crate) fn natoms(&self) -> usize {
        self.n
    }

    pub(crate) fn scratch(&self) -> BeckeScratch {
        BeckeScratch {
            r: vec![0.0; self.n],
            p: vec![0.0; self.n],
        }
    }

    /// Fill `rd` with the distances from `r` to each atom, and say whether a cell
    /// may stop at an exact zero for this point (see [`BeckeTable`]).
    fn distances(&self, r: [f64; 3], rd: &mut [f64]) -> bool {
        self.distances_with(r, rd, |_, _, _| {})
    }

    /// [`Self::distances`], also handing `visit(x, r - R_x, r_x)` each atom's
    /// offset and distance: the one place the exact-zero domain is decided, for
    /// the weight and its gradient alike.
    #[inline]
    fn distances_with(
        &self,
        r: [f64; 3],
        rd: &mut [f64],
        mut visit: impl FnMut(usize, [f64; 3], f64),
    ) -> bool {
        let mut may_stop = true;
        for x in 0..self.n {
            let dx = r[0] - self.xyz[x][0];
            let dy = r[1] - self.xyz[x][1];
            let dz = r[2] - self.xyz[x][2];
            rd[x] = (dx * dx + dy * dy + dz * dz).sqrt();
            visit(x, [dx, dy, dz], rd[x]);
            // Written so a NaN distance also clears it.
            may_stop &= rd[x] < self.stop_limit;
        }
        may_stop
    }

    /// `becke_weights_all(mol, r)[home]`, bit for bit. The one exception is the sign
    /// of a NaN result when an atom coordinate is itself NaN.
    pub(crate) fn weight(&self, r: [f64; 3], home: usize, scratch: &mut BeckeScratch) -> f64 {
        self.weights(r, scratch).of(home)
    }

    /// Every atom's weight at `r`: `becke_weights_all(mol, r)[a]` is
    /// `.of(a)`, bit for bit (the exception of [`Self::weight`] aside).
    pub(crate) fn weights<'s>(
        &self,
        r: [f64; 3],
        scratch: &'s mut BeckeScratch,
    ) -> BeckeWeights<'s> {
        self.cells(r, scratch);
        BeckeWeights {
            total: scratch.p.iter().sum(),
            p: &scratch.p,
        }
    }

    /// The cell products `P_A` of every atom at `r` into `scratch.p` (and the
    /// point-atom distances into `scratch.r`): the products of
    /// [`becke_weights_all`] bit for bit, each stopped at an exact zero inside the
    /// domain argued on [`BeckeTable`]. Read them with [`BeckeScratch::cells`].
    ///
    /// # The nearest-atom prescreen
    ///
    /// Inside that domain every factor lies in `[+0.0, 1.0]`, so a cell holding
    /// one exactly-zero factor is `+0.0` whatever order its factors multiply
    /// in. The likeliest such factor is the pair with the atom nearest the point,
    /// whose `μ` is closest to `+1` for every other cell. So each cell
    /// first evaluates that one factor (the same expression as in the ascending
    /// loop, hence the same bits) and is `+0.0` at once when it is; the others
    /// run their full product in ascending order, as before.
    pub(crate) fn cells(&self, r: [f64; 3], scratch: &mut BeckeScratch) {
        let n = self.n;
        let BeckeScratch { r: rd, p: pc } = scratch;
        let may_stop = self.distances(r, rd);
        // The atom nearest the point (first on ties); only read when may_stop.
        let mut near = 0;
        if may_stop {
            for x in 1..n {
                if rd[x] < rd[near] {
                    near = x;
                }
            }
        }
        for a in 0..n {
            let ra = rd[a];
            let rab = &self.r_ab[a * n..a * n + n];
            let ac = &self.a_corr[a * n..a * n + n];
            if may_stop && a != near && rab[near] >= 1e-12 {
                let mu = (ra - rd[near]) / rab[near];
                let nu = mu + ac[near] * (1.0 - mu * mu);
                if partition_cell_factor(self.scheme, nu) == 0.0 {
                    pc[a] = 0.0;
                    continue;
                }
            }
            let mut p = 1.0_f64;
            for b in 0..n {
                if a == b || rab[b] < 1e-12 {
                    continue;
                }
                let mu = (ra - rd[b]) / rab[b];
                let nu = mu + ac[b] * (1.0 - mu * mu);
                p *= partition_cell_factor(self.scheme, nu);
                if may_stop && p == 0.0 {
                    break;
                }
            }
            pc[a] = p;
        }
    }
}

/// The weights of one point, from [`BeckeTable::weights`].
pub(crate) struct BeckeWeights<'s> {
    total: f64,
    p: &'s [f64],
}

impl BeckeWeights<'_> {
    /// Atom `a`'s weight: `P_a / Σ_B P_B`, or `0.0` where that sum is below `1e-30`
    /// (as [`becke_weights_all`]).
    pub(crate) fn of(&self, a: usize) -> f64 {
        if self.total < 1e-30 {
            return 0.0;
        }
        self.p[a] / self.total
    }
}

impl BeckeScratch {
    /// The cell products of the last [`BeckeTable::cells`] call.
    pub(crate) fn cells(&self) -> &[f64] {
        &self.p
    }
}

/// Per-thread work space of [`BeckeTable::home_weight_grad`].
///
/// The pair caches (`mu`, `s_pair`, `ds_dmu`) are `natoms²`, row `A` holding
/// cell `A`'s pairs; only the rows of cells that survive the exact-zero screen
/// are read, and each such row is written in full first. The `dense_*` fields
/// belong to [`BeckeTable::home_weight_grad_unscreened`] and stay empty until a
/// point outside the screening domain needs it.
pub(crate) struct BeckeGradScratch {
    rd: Vec<f64>,
    unit: Vec<[f64; 3]>,
    mu: Vec<f64>,
    s_pair: Vec<f64>,
    ds_dmu: Vec<f64>,
    p_cell: Vec<f64>,
    dp_home: Vec<[f64; 3]>,
    dt: Vec<[f64; 3]>,
    dense_ds_dra: Vec<[f64; 3]>,
    dense_ds_drb: Vec<[f64; 3]>,
    dense_dp: Vec<[f64; 3]>,
    /// Cells the last [`BeckeTable::home_weight_grad`] call skipped as exactly
    /// zero (tests only).
    #[cfg(test)]
    skipped: usize,
    /// Whether the last [`BeckeTable::home_weight_grad`] call left the screening
    /// domain and ran the unscreened algorithm (tests only).
    #[cfg(test)]
    fell_back: bool,
}

impl BeckeTable {
    /// Work space for [`Self::home_weight_grad`].
    ///
    /// # Panics
    ///
    /// If the table was not built by [`Self::new_for_grad`].
    pub(crate) fn grad_scratch(&self) -> BeckeGradScratch {
        let n = self.n;
        assert_eq!(
            self.inv_r_ab.len(),
            n * n,
            "BeckeTable::grad_scratch: build the table with new_for_grad"
        );
        BeckeGradScratch {
            rd: vec![0.0; n],
            unit: vec![[0.0; 3]; n],
            mu: vec![0.0; n * n],
            s_pair: vec![0.0; n * n],
            ds_dmu: vec![0.0; n * n],
            p_cell: vec![1.0; n],
            dp_home: vec![[0.0; 3]; n],
            dt: vec![[0.0; 3]; n],
            dense_ds_dra: Vec::new(),
            dense_ds_drb: Vec::new(),
            dense_dp: Vec::new(),
            #[cfg(test)]
            skipped: 0,
            #[cfg(test)]
            fell_back: false,
        }
    }

    /// Fill `s.rd` and `s.unit` for the point `r`, exactly as
    /// [`becke_weights_and_grad`] does, and say whether the point lies in the
    /// exact-zero domain of [`BeckeTable`] (the test of [`Self::distances`]).
    fn grad_distances(&self, r: [f64; 3], s: &mut BeckeGradScratch) -> bool {
        let unit = &mut s.unit;
        self.distances_with(r, &mut s.rd, |x, [dx, dy, dz], rx| {
            let inv = if rx > 1e-30 { 1.0 / rx } else { 0.0 };
            unit[x] = [dx * inv, dy * inv, dz * inv];
        })
    }

    /// `becke_weights_and_grad(mol, r).1[home]` — the lab-fixed derivative of the
    /// HOME atom's weight with respect to every nucleus — bit for bit, written
    /// into `out` (length `natoms`).
    ///
    /// Same expressions on the same inputs in the same order as
    /// [`becke_weights_and_grad`] (the pair geometry `R_AB`, `1/R_AB`, `R_A - R_B`
    /// and `a_AB` come from the table, which computes them with that function's
    /// exact expressions), with the pair geometry hoisted out of the per-point
    /// work, flat scratch reused across points, and only the one `dw` row the
    /// grid response reads assembled. Pinned by
    /// `home_weight_grad_is_becke_weights_and_grad_bit_for_bit` and
    /// `screened_home_weight_grad_is_the_unscreened_one_bit_for_bit`.
    ///
    /// # Exact-zero cell screen
    ///
    /// A cell `A` whose product `P_A = Π_B s_AB` is exactly `0.0` adds nothing,
    /// bit for bit, so its derivative row (`natoms` pairs of chain-rule work) is
    /// skipped, and its product stops at the first exact zero. On the 98-atom
    /// alkane chain most cells at a grid point are exactly zero (an atom far from
    /// the point, with many atoms in between, gets many tiny factors whose
    /// product underflows); in a compact cluster far fewer are. The argument,
    /// for a point inside the domain of [`BeckeTable`] (every `r_X < 2^30 R_min`,
    /// none NaN; any other point runs [`Self::home_weight_grad_unscreened`]):
    ///
    /// - `P_A` keeps its bits. Every factor is in `[+0.0, 1.0]` there (the
    ///   argument on [`BeckeTable`]; `μ` here is `(r_A - r_B) · (1/R_AB)`, whose two
    ///   extra roundings stay far inside its `2^-20` margin), so a product that
    ///   reached `+0.0` stays `+0.0`, and a skipped coincident pair is a factor
    ///   `1.0` in the reference.
    /// - The reference's row of such a cell is `+0.0`. Its terms are
    ///   `(P_A / s_AB) · ds = (+0.0 / s_AB) · ds`, with `s_AB >= 1e-30` (smaller
    ///   factors are skipped by both) and `ds` finite (in the domain `|μ|`, `ν`
    ///   and the `f_k` are bounded, `1/R_AB <= 1e12` and `|unit| <= 1`), so each
    ///   is `±0.0`, and `+0.0` plus `±0.0` is `+0.0`.
    /// - Adding a `+0.0` row entry to an accumulator `dT_C` that started at
    ///   `+0.0` leaves its bits: `x + 0.0 = x` for `x != 0`, and the accumulator is
    ///   never `-0.0` (round-to-nearest sums give `-0.0` only from `-0.0 + -0.0`,
    ///   and no reference row entry is `-0.0`, each being `+0.0` plus terms). So
    ///   `dT` has its bits without the row.
    /// - If the home cell itself is zero, its row is `+0.0` and `P_home` is
    ///   `+0.0`, which the final formula is given as such.
    ///
    /// Every zero-sign step above rests on the reference's `dp` and `dT`
    /// accumulators starting at `+0.0` (as they do there and here).
    ///
    /// The same zero-addition argument removes the reference's `natoms²` `dp`
    /// matrix: each surviving cell's row goes straight into `dT`, cells in the
    /// reference's ascending order, and only the home row is kept (as
    /// `0.0 + term`, the reference's single-term sum, which turns a `-0.0` term
    /// into `+0.0`).
    pub(crate) fn home_weight_grad(
        &self,
        r: [f64; 3],
        home: usize,
        s: &mut BeckeGradScratch,
        out: &mut [[f64; 3]],
    ) {
        let n = self.n;
        if n <= 1 {
            out.iter_mut().for_each(|o| *o = [0.0; 3]);
            return;
        }
        let in_domain = self.grad_distances(r, s);
        #[cfg(test)]
        {
            s.skipped = 0;
            s.fell_back = !in_domain;
        }
        if !in_domain {
            self.home_weight_grad_unscreened(r, home, s, out);
            return;
        }
        out.iter_mut().for_each(|o| *o = [0.0; 3]);
        // Pass 1: the cell products, stopping a cell at an exact zero, caching
        // μ, s and ∂s/∂μ of every pair of a cell that survives.
        for a in 0..n {
            let row = a * n..a * n + n;
            let ra = s.rd[a];
            let (rab, inv_rab, ac) = (
                &self.r_ab[row.clone()],
                &self.inv_r_ab[row.clone()],
                &self.a_corr[row.clone()],
            );
            let (mu_row, s_row, dsm_row) = (
                &mut s.mu[row.clone()],
                &mut s.s_pair[row.clone()],
                &mut s.ds_dmu[row],
            );
            let mut p = 1.0_f64;
            for b in 0..n {
                if a == b || rab[b] < 1e-12 {
                    continue;
                }
                let mu = (ra - s.rd[b]) * inv_rab[b];
                let (sv, ds_dmu) = partition_pair_step(self.scheme, mu, ac[b]);
                mu_row[b] = mu;
                s_row[b] = sv;
                dsm_row[b] = ds_dmu;
                p *= sv;
                if p == 0.0 {
                    break;
                }
            }
            s.p_cell[a] = p;
            #[cfg(test)]
            {
                s.skipped += usize::from(p == 0.0);
            }
        }
        let t: f64 = s.p_cell.iter().sum();
        if t < 1e-30 {
            return;
        }
        let inv_t = 1.0 / t;
        // Pass 2: the derivative rows of the surviving cells, summed into dT.
        s.dt.iter_mut().for_each(|v| *v = [0.0; 3]);
        s.dp_home.iter_mut().for_each(|v| *v = [0.0; 3]);
        for a in 0..n {
            let pa = s.p_cell[a];
            if pa == 0.0 {
                continue;
            }
            let row = a * n..a * n + n;
            let (rab, inv_rab, vec_ab) = (
                &self.r_ab[row.clone()],
                &self.inv_r_ab[row.clone()],
                &self.r_ab_vec[row.clone()],
            );
            let (mu_row, s_row, dsm_row) =
                (&s.mu[row.clone()], &s.s_pair[row.clone()], &s.ds_dmu[row]);
            let ua = s.unit[a];
            let mut dpaa = [0.0_f64; 3];
            for b in 0..n {
                if a == b || rab[b] < 1e-12 {
                    continue;
                }
                let sv = s_row[b];
                if sv.abs() < 1e-30 {
                    continue;
                }
                let ratio = pa / sv;
                let (mu, inv_r_ab, ds_dmu) = (mu_row[b], inv_rab[b], dsm_row[b]);
                let ub = s.unit[b];
                let mut dpab = [0.0_f64; 3];
                for k in 0..3 {
                    let ab_term = mu * inv_r_ab * inv_r_ab * vec_ab[b][k];
                    let dmu_dra = -ua[k] * inv_r_ab - ab_term;
                    let dmu_drb = ub[k] * inv_r_ab + ab_term;
                    dpaa[k] += ratio * (ds_dmu * dmu_dra);
                    dpab[k] = 0.0 + ratio * (ds_dmu * dmu_drb);
                }
                for k in 0..3 {
                    s.dt[b][k] += dpab[k];
                }
                if a == home {
                    s.dp_home[b] = dpab;
                }
            }
            for k in 0..3 {
                s.dt[a][k] += dpaa[k];
            }
            if a == home {
                s.dp_home[a] = dpaa;
            }
        }
        let ph = s.p_cell[home];
        for c in 0..n {
            for k in 0..3 {
                out[c][k] = inv_t * s.dp_home[c][k] - ph * inv_t * inv_t * s.dt[c][k];
            }
        }
    }

    /// [`Self::home_weight_grad`] without the exact-zero screen: the reference
    /// algorithm of [`becke_weights_and_grad`] on the table's pair geometry,
    /// every cell's derivative row assembled into a `natoms²` matrix. Used for
    /// points outside the screening domain, and as the reference the screen is
    /// pinned to.
    pub(crate) fn home_weight_grad_unscreened(
        &self,
        r: [f64; 3],
        home: usize,
        s: &mut BeckeGradScratch,
        out: &mut [[f64; 3]],
    ) {
        let n = self.n;
        out.iter_mut().for_each(|o| *o = [0.0; 3]);
        if n <= 1 {
            return;
        }
        self.grad_distances(r, s);
        for v in [&mut s.dense_ds_dra, &mut s.dense_ds_drb, &mut s.dense_dp] {
            v.clear();
            v.resize(n * n, [0.0; 3]);
        }
        s.s_pair.iter_mut().for_each(|v| *v = 1.0);
        for a in 0..n {
            for b in 0..n {
                if a == b {
                    continue;
                }
                let ab = a * n + b;
                let r_ab = self.r_ab[ab];
                if r_ab < 1e-12 {
                    continue;
                }
                let inv_r_ab = self.inv_r_ab[ab];
                let r_ab_vec = self.r_ab_vec[ab];
                let mu = (s.rd[a] - s.rd[b]) * inv_r_ab;
                let (s_ab, ds_dmu) = partition_pair_step(self.scheme, mu, self.a_corr[ab]);
                s.s_pair[ab] = s_ab;
                for k in 0..3 {
                    let ab_term = mu * inv_r_ab * inv_r_ab * r_ab_vec[k];
                    let dmu_dra = -s.unit[a][k] * inv_r_ab - ab_term;
                    let dmu_drb = s.unit[b][k] * inv_r_ab + ab_term;
                    s.dense_ds_dra[ab][k] = ds_dmu * dmu_dra;
                    s.dense_ds_drb[ab][k] = ds_dmu * dmu_drb;
                }
            }
        }
        for a in 0..n {
            let mut p = 1.0_f64;
            for b in 0..n {
                if a == b {
                    continue;
                }
                p *= s.s_pair[a * n + b];
            }
            s.p_cell[a] = p;
        }
        let t: f64 = s.p_cell.iter().sum();
        if t < 1e-30 {
            return;
        }
        let inv_t = 1.0 / t;
        for a in 0..n {
            for b in 0..n {
                if a == b {
                    continue;
                }
                let sv = s.s_pair[a * n + b];
                if sv.abs() < 1e-30 {
                    continue;
                }
                let ratio = s.p_cell[a] / sv;
                for k in 0..3 {
                    s.dense_dp[a * n + a][k] += ratio * s.dense_ds_dra[a * n + b][k];
                    s.dense_dp[a * n + b][k] += ratio * s.dense_ds_drb[a * n + b][k];
                }
            }
        }
        s.dt.iter_mut().for_each(|v| *v = [0.0; 3]);
        for a in 0..n {
            for c in 0..n {
                for k in 0..3 {
                    s.dt[c][k] += s.dense_dp[a * n + c][k];
                }
            }
        }
        let ph = s.p_cell[home];
        for c in 0..n {
            for k in 0..3 {
                out[c][k] = inv_t * s.dense_dp[home * n + c][k] - ph * inv_t * inv_t * s.dt[c][k];
            }
        }
    }
}

/// One pair's cell step and its slope from `μ_AB` and `a_AB`: `(s_AB, ∂s_AB/∂μ)`
/// with `ν = μ + a(1 − μ²)`, `s = (1 − f³(ν))/2` and `∂s/∂μ = −½ · f₂'f₁'f₀' ·
/// ∂ν/∂μ`, `fₖ' = 1.5(1 − fₖ²)`. The one copy of these expressions for
/// [`becke_weights_and_grad`] and both [`BeckeTable`] gradient paths, which must
/// agree bit for bit.
#[inline(always)]
fn becke_pair_step(mu: f64, a_corr: f64) -> (f64, f64) {
    let nu = mu + a_corr * (1.0 - mu * mu);
    let dnu_dmu = 1.0 - 2.0 * a_corr * mu;
    let f0 = nu;
    let f0p = 1.5 * (1.0 - f0 * f0);
    let f1 = 0.5 * f0 * (3.0 - f0 * f0);
    let f1p = 1.5 * (1.0 - f1 * f1);
    let f2 = 0.5 * f1 * (3.0 - f1 * f1);
    let f2p = 1.5 * (1.0 - f2 * f2);
    let f3 = 0.5 * f2 * (3.0 - f2 * f2);
    let df3_dnu = f2p * f1p * f0p;
    (0.5 * (1.0 - f3), -0.5 * df3_dnu * dnu_dmu)
}

/// One cell factor `s = (1 - g(nu))/2` of `scheme` at the size-adjusted
/// coordinate `nu`. For Becke this is the expression [`becke_weights_all`]
/// evaluates (same bits). For SSF it is [`ssf_smoothing`]'s step, clipped at
/// `+0.0` so a rounding of `g` past 1 can never make a factor negative (the
/// exact-zero stops of [`BeckeTable`] rely on factors in `[+0.0, 1.0]`).
#[inline(always)]
pub(crate) fn partition_cell_factor(scheme: PartitionScheme, nu: f64) -> f64 {
    match scheme {
        PartitionScheme::Becke => 0.5 * (1.0 - becke_smoothing(nu, 3)),
        PartitionScheme::Ssf => ssf_cell_factor(nu),
    }
}

/// SSF's cell factor `max(+0.0, (1 - g(nu))/2)`.
#[inline(always)]
fn ssf_cell_factor(nu: f64) -> f64 {
    let s = 0.5 * (1.0 - ssf_smoothing(nu));
    if s > 0.0 {
        s
    } else {
        0.0
    }
}

/// [`becke_pair_step`] for `scheme`: `(s_AB, ds_AB/dmu)`. Becke's branch is
/// [`becke_pair_step`] itself (same bits); SSF's slope is
/// `-1/2 g'(nu) dnu/dmu` inside the switching zone and exactly 0 outside it,
/// and also wherever the clipped factor is 0.
#[inline(always)]
pub(crate) fn partition_pair_step(scheme: PartitionScheme, mu: f64, a_corr: f64) -> (f64, f64) {
    match scheme {
        PartitionScheme::Becke => becke_pair_step(mu, a_corr),
        PartitionScheme::Ssf => {
            let nu = mu + a_corr * (1.0 - mu * mu);
            let dnu_dmu = 1.0 - 2.0 * a_corr * mu;
            let s = ssf_cell_factor(nu);
            if s == 0.0 {
                return (0.0, 0.0);
            }
            let (_, g1) = smoothing_and_slope(PartitionScheme::Ssf, nu);
            (s, -0.5 * g1 * dnu_dmu)
        }
    }
}

/// `(g, g', g'')` of SSF's smoothing in `nu`: the polynomial
/// `(35m - 35m^3 + 21m^5 - 5m^7)/16`, `m = nu/a`, inside `|nu| < a` and the
/// constants `-1`, `1` (zero slope and curvature) outside it.
pub(crate) fn ssf_smoothing_derivs(nu: f64) -> (f64, f64, f64) {
    if nu <= -SSF_A || nu >= SSF_A {
        return (ssf_smoothing(nu), 0.0, 0.0);
    }
    let m = nu / SSF_A;
    let one = 1.0 - m * m;
    let g1 = 35.0 * one * one * one / (16.0 * SSF_A);
    let g2 = -210.0 * m * one * one / (16.0 * SSF_A * SSF_A);
    (ssf_smoothing(nu), g1, g2)
}

/// See [`BeckeTable`]: `2^30`, the point-to-atom over atom-to-atom distance ratio
/// below which a cell may stop at an exact zero.
const BECKE_STOP_RATIO: f64 = 1_073_741_824.0;

/// Becke fuzzy weights and their **lab-fixed-r** nuclear gradients.
///
/// Returns `(weights, dw)` where:
/// - `weights[a]` is `w^a(r)` (matches `becke_weights_all`)
/// - `dw[a][b][α]` is `∂w^a(r)/∂R_b^α` with `r` held fixed in the lab frame.
///
/// Used by the XC nuclear-gradient grid-response correction (P2.1). The
/// full PySCF "weight1" convention (which includes the home-translation
/// `∇_r w` chain-rule piece) is built on top in
/// `crate::grid::build_atomic_grid_with_response` via the
/// translational-invariance identity `Σ_c ∂w/∂R_c|_{r fixed} + ∇_r w = 0`.
///
/// Cost is O(natoms² + natoms³) per call (the pair caches + the response
/// accumulation); dominated by the AO derivative work in practice.
///
/// Derivation. With `μ_AB = (r_A − r_B) / R_AB`, `r_X = |r − R_X|`,
/// `R_AB = |R_A − R_B|`, the size-corrected coordinate is
/// `ν_AB = μ_AB + a_AB (1 − μ_AB²)` and the smoothed step is
/// `s_AB = (1 − f³(ν_AB)) / 2`. The cell function `P_A = Π_{B≠A} s_AB`,
/// and `w^A = P_A / T` with `T = Σ_C P_C`. Then
///
/// ```text
///   ∂μ_AB/∂R_C^α =
///     +δ_{CA} · [ −(r−R_A)^α / (r_A · R_AB)
///                 − (μ_AB / R_AB²) · (R_A − R_B)^α ]
///     +δ_{CB} · [ +(r−R_B)^α / (r_B · R_AB)
///                 + (μ_AB / R_AB²) · (R_A − R_B)^α ]
///   ∂ν/∂μ = 1 − 2 a_AB μ_AB
///   ∂f³/∂ν = f₂'·f₁'·f₀'  with fₖ' = 1.5·(1 − fₖ²) at the kth iterate.
///   ∂s_AB/∂R_C = −0.5 · (∂f³/∂ν) · (∂ν/∂μ) · ∂μ/∂R_C
/// ```
pub fn becke_weights_and_grad(mol: &Molecule, r: [f64; 3]) -> (Vec<f64>, Vec<Vec<[f64; 3]>>) {
    let natoms = mol.atoms.len();
    if natoms <= 1 {
        let w = if natoms == 1 { vec![1.0] } else { vec![] };
        let dw = vec![vec![[0.0; 3]; natoms]; natoms];
        return (w, dw);
    }

    let mut r_dists = vec![0.0_f64; natoms];
    let mut r_unit = vec![[0.0_f64; 3]; natoms];
    for x in 0..natoms {
        let dx = r[0] - mol.atoms[x].x;
        let dy = r[1] - mol.atoms[x].y;
        let dz = r[2] - mol.atoms[x].zpos;
        let rx = (dx * dx + dy * dy + dz * dz).sqrt();
        r_dists[x] = rx;
        let inv = if rx > 1e-30 { 1.0 / rx } else { 0.0 };
        r_unit[x] = [dx * inv, dy * inv, dz * inv];
    }

    let mut s_pair = vec![1.0_f64; natoms * natoms];
    let mut ds_dra = vec![[0.0_f64; 3]; natoms * natoms];
    let mut ds_drb = vec![[0.0_f64; 3]; natoms * natoms];
    let idx = |a: usize, b: usize| -> usize { a * natoms + b };

    for a in 0..natoms {
        let r_a_bs = bragg_slater_bohr(mol.atoms[a].z);
        for b in 0..natoms {
            if a == b {
                continue;
            }
            let r_b_bs = bragg_slater_bohr(mol.atoms[b].z);
            let dxab = mol.atoms[a].x - mol.atoms[b].x;
            let dyab = mol.atoms[a].y - mol.atoms[b].y;
            let dzab = mol.atoms[a].zpos - mol.atoms[b].zpos;
            let r_ab = (dxab * dxab + dyab * dyab + dzab * dzab).sqrt();
            if r_ab < 1e-12 {
                continue;
            }
            let inv_r_ab = 1.0 / r_ab;
            let r_ab_vec = [dxab, dyab, dzab];

            let mu = (r_dists[a] - r_dists[b]) * inv_r_ab;

            let chi = r_a_bs / r_b_bs;
            let u = (chi - 1.0) / (chi + 1.0);
            let a_corr = (u / (u * u - 1.0)).clamp(-0.5, 0.5);
            let (s_ab, ds_dmu) = becke_pair_step(mu, a_corr);

            s_pair[idx(a, b)] = s_ab;

            let mut dmu_dra = [0.0_f64; 3];
            let mut dmu_drb = [0.0_f64; 3];
            for k in 0..3 {
                let ab_term = mu * inv_r_ab * inv_r_ab * r_ab_vec[k];
                dmu_dra[k] = -r_unit[a][k] * inv_r_ab - ab_term;
                dmu_drb[k] = r_unit[b][k] * inv_r_ab + ab_term;
            }
            for k in 0..3 {
                ds_dra[idx(a, b)][k] = ds_dmu * dmu_dra[k];
                ds_drb[idx(a, b)][k] = ds_dmu * dmu_drb[k];
            }
        }
    }

    let mut p_cell = vec![1.0_f64; natoms];
    for a in 0..natoms {
        for b in 0..natoms {
            if a == b {
                continue;
            }
            p_cell[a] *= s_pair[idx(a, b)];
        }
    }
    let t: f64 = p_cell.iter().sum();
    if t < 1e-30 {
        return (vec![0.0; natoms], vec![vec![[0.0; 3]; natoms]; natoms]);
    }
    let inv_t = 1.0 / t;
    let weights: Vec<f64> = p_cell.iter().map(|p| p * inv_t).collect();

    let mut dp = vec![vec![[0.0_f64; 3]; natoms]; natoms];
    for a in 0..natoms {
        for b in 0..natoms {
            if a == b {
                continue;
            }
            let s = s_pair[idx(a, b)];
            if s.abs() < 1e-30 {
                continue;
            }
            let ratio = p_cell[a] / s;
            for k in 0..3 {
                dp[a][a][k] += ratio * ds_dra[idx(a, b)][k];
                dp[a][b][k] += ratio * ds_drb[idx(a, b)][k];
            }
        }
    }

    let mut dt = vec![[0.0_f64; 3]; natoms];
    for a in 0..natoms {
        for c in 0..natoms {
            for k in 0..3 {
                dt[c][k] += dp[a][c][k];
            }
        }
    }

    let mut dw = vec![vec![[0.0_f64; 3]; natoms]; natoms];
    for a in 0..natoms {
        for c in 0..natoms {
            for k in 0..3 {
                dw[a][c][k] = inv_t * dp[a][c][k] - p_cell[a] * inv_t * inv_t * dt[c][k];
            }
        }
    }

    (weights, dw)
}

// ────────────────────────────────────────────────────────────────────────────
// Explicit-neighbour-list partition (periodic grids, Stage 2 PBC)
// ────────────────────────────────────────────────────────────────────────────
//
// Additive: the molecular `becke_weight*` functions above are untouched. The
// periodic grid (`ferric_pbc::dft`) needs the fuzzy-cell weight of a HOME
// atom evaluated over an explicit list of IMAGE atoms (every image within a
// cutoff D of the point), not over `mol.atoms`; this is that kernel. With the
// list = the molecule's atoms and `PartitionScheme::Becke` it is the molecular
// `becke_weights_all` bit for bit (pinned by
// `partition_over_molecule_atoms_is_becke_weights_all`).

/// Smoothing of the cell step function `s(ν) = ½(1 − g(ν))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartitionScheme {
    /// Becke 1988: `g = f(f(f(ν)))`, `f(x) = (3x − x³)/2` (ferric's molecular
    /// partition). Tails are polynomial: every atom in the list contributes.
    Becke,
    /// Stratmann–Scuseria–Frisch (CPL 257, 213 (1996)), PySCF `stratmann`:
    /// `g = (35m − 35m³ + 21m⁵ − 5m⁷)/16`, `m = ν/0.64`, and `g = ±1` for
    /// `|ν| ≥ 0.64`. COMPACT support: an atom farther than `κ` times the
    /// point's nearest-atom distance has no weight of its own (`κ = 1.64/0.36`
    /// for equal radii, up to 9.6 with the size adjustment). It can still be a
    /// factor in the cell function of another atom `E`, out to `κ d_E`, so a
    /// list cut at `κ d_min` is NOT exact; one cut at `κ² d_min` is, and
    /// [`SsfReach::support`] finds the smaller list that is exact at a given
    /// point. The default for periodic grids (FINDINGS
    /// "Iteration 8": periodic SSF ≡ molecular SSF to 1e-16 in a 20+ Bohr
    /// box, Becke only algebraically).
    #[default]
    Ssf,
}

impl PartitionScheme {
    /// What a grid certificate appends for this partition: nothing for
    /// Becke (the partition before Dec 2026), `", ssf partition"` for SSF.
    pub fn certificate_suffix(self) -> &'static str {
        match self {
            PartitionScheme::Becke => "",
            PartitionScheme::Ssf => ", ssf partition",
        }
    }

    /// Strict parse: `"becke"` or `"ssf"` (case-insensitive); anything else
    /// is an error (config honesty — never a silent default).
    pub fn parse_config_str(s: &str) -> Result<Self, ferric_core::error::FerricError> {
        match s.to_ascii_lowercase().as_str() {
            "becke" => Ok(Self::Becke),
            "ssf" | "stratmann" => Ok(Self::Ssf),
            other => Err(ferric_core::error::FerricError::General(format!(
                "partition scheme must be \"becke\" or \"ssf\", got {other:?}"
            ))),
        }
    }
}

/// SSF compact-support half-width `a` (|ν| ≥ a ⇒ s ∈ {0, 1} exactly).
pub const SSF_A: f64 = 0.64;

/// SSF smoothing `g(ν)` (PySCF `gen_grid.stratmann`): odd, `g(±a) = ±1`,
/// `g'(±a) = 0`, and exactly `±1` outside `(−a, a)`.
pub fn ssf_smoothing(nu: f64) -> f64 {
    if nu <= -SSF_A {
        return -1.0;
    }
    if nu >= SSF_A {
        return 1.0;
    }
    let m = nu / SSF_A;
    let m2 = m * m;
    m * (35.0 + m2 * (-35.0 + m2 * (21.0 - 5.0 * m2))) / 16.0
}

/// One atom of an explicit neighbour list (Bohr; `z` selects the Bragg-Slater
/// radius of the size adjustment).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeighbourAtom {
    /// Position (Bohr).
    pub xyz: [f64; 3],
    /// Atomic number.
    pub z: i32,
}

/// `|p − q|`.
#[inline(always)]
fn distance(p: &[f64; 3], q: &[f64; 3]) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let dz = p[2] - q[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Becke's size adjustment `a_BC` from the two Bragg-Slater radii, clipped to
/// `|a| ≤ ½`.
#[inline(always)]
fn size_adjustment(radius_b: f64, radius_c: f64) -> f64 {
    let chi = radius_b / radius_c;
    let u = (chi - 1.0) / (chi + 1.0);
    (u / (u * u - 1.0)).clamp(-0.5, 0.5)
}

/// Coordinates of one ordered pair of listed atoms at a point.
struct ListedPair {
    /// `R_BC`.
    r_bc: f64,
    /// `μ_BC = (d_B − d_C)/R_BC`.
    mu: f64,
    /// `a_BC`.
    a_corr: f64,
    /// `ν_BC = μ + a (1 − μ²)`.
    nu: f64,
}

/// The pair `(B, C)` every explicit-list kernel evaluates, in the operation
/// order of [`becke_weights_all`] (bit-identity); `None` when the two atoms
/// coincide, which contributes no factor.
#[inline(always)]
fn listed_pair(
    atoms: &[NeighbourAtom],
    r_d: &[f64],
    radii: &[f64],
    b: usize,
    c: usize,
) -> Option<ListedPair> {
    let r_bc = distance(&atoms[b].xyz, &atoms[c].xyz);
    if r_bc < 1e-12 {
        return None;
    }
    let mu = (r_d[b] - r_d[c]) / r_bc;
    let a_corr = size_adjustment(radii[b], radii[c]);
    Some(ListedPair {
        r_bc,
        mu,
        a_corr,
        nu: mu + a_corr * (1.0 - mu * mu),
    })
}

/// Below this `Σ_B P_B` an explicit-list weight is 0. The sum is far below 1 in
/// the middle of a wide vacuum gap (1e-27 at 18 Bohr from a graphene sheet), so
/// the bar is the smallest normal number, not a physical scale.
const NO_CELL: f64 = f64::MIN_POSITIVE;

/// A cell function this much smaller than the nearest atom's counts as 0 in
/// [`SsfReach::support`]: a thousand of them change a weight by 1e-21, far
/// below rounding. In a vacuum gap thousands of image atoms have such cell
/// functions, and following each one's reach would cost a list of ten thousand.
const NEGLIGIBLE_CELL: f64 = 1e-24;

/// What [`SsfReach::support`] found.
#[derive(Debug, Clone, PartialEq)]
pub enum SsfSupport {
    /// The home atom's weight at the point is 0 (exactly, or below 1e-24 of
    /// the nearest atom's).
    Dead,
    /// The answer needs every atom within this distance (Bohr) of the point;
    /// it is larger than the distance the caller vouched for.
    Needs(f64),
    /// Indices of the atoms that give the home atom's exact weight and weight
    /// derivatives, nearest to the point first.
    Atoms(Vec<usize>),
}

/// How far an SSF partition reaches, per pair of elements.
///
/// `s_BC = 0` once `d_B ≥ κ_BC d_C` (triangle inequality), with
/// `κ_BC = (1 + m)/(1 − m)` and `m + a_BC(1 − m²) = 0.64`; since
/// `ν_EB = −ν_BE`, also `s_EB = 1` once `d_B ≥ κ_BE d_E`. So atom `B` has
/// `P_B = 0` beyond `min_C κ_BC d_C`, and changes no other cell function once
/// it is beyond `κ_BE d_E` of every atom `E` that has weight. The second
/// radius is up to `κ` times the first (book, `ssf-support`).
#[derive(Debug, Clone)]
pub struct SsfReach {
    /// Distinct atomic numbers.
    species: Vec<i32>,
    /// `kappa[b · n + c] = κ_BC`.
    kappa: Vec<f64>,
}

impl SsfReach {
    /// The reach table of the elements in `zs` (repeats allowed).
    pub fn new(zs: &[i32]) -> Self {
        let mut species = zs.to_vec();
        species.sort_unstable();
        species.dedup();
        let mut kappa = Vec::with_capacity(species.len() * species.len());
        for &b in &species {
            for &c in &species {
                let a = size_adjustment(bragg_slater_bohr(b), bragg_slater_bohr(c));
                // The root of a m² − m + (0.64 − a) = 0 in (−1, 1), in the
                // form that is regular at a = 0.
                let k = SSF_A - a;
                let m = 2.0 * k / (1.0 + (1.0 - 4.0 * a * k).sqrt());
                // The margin keeps an atom that rounding puts on the edge.
                kappa.push((1.0 + m) / (1.0 - m) * (1.0 + 1e-12));
            }
        }
        Self { species, kappa }
    }

    fn species_of(&self, z: i32) -> usize {
        self.species
            .binary_search(&z)
            .expect("SsfReach: element not in the table")
    }

    /// `κ_BC` for two elements of the table.
    pub fn kappa(&self, z_b: i32, z_c: i32) -> f64 {
        self.kappa[self.species_of(z_b) * self.species.len() + self.species_of(z_c)]
    }

    /// The atoms that determine the SSF weight of `atoms[home]` at `r` in an
    /// infinite set of which `atoms` holds every member within `known` of `r`
    /// (it may hold farther ones). A larger `known` changes neither the list
    /// nor its order, except the order of atoms equally far from `r`, which is
    /// that of `atoms`.
    ///
    /// [`partition_weight_over`] and [`partition_weight_over_and_grad`] on the
    /// returned list give the weight and derivatives over the infinite set to
    /// rounding: an atom left out has no weight and is a factor of exactly 1,
    /// with zero slope, in the cell function of every atom that has.
    pub fn support(
        &self,
        atoms: &[NeighbourAtom],
        home: usize,
        r: [f64; 3],
        known: f64,
    ) -> SsfSupport {
        let n_sp = self.species.len();
        let r_d: Vec<f64> = atoms.iter().map(|a| distance(&r, &a.xyz)).collect();
        let radii: Vec<f64> = atoms.iter().map(|a| bragg_slater_bohr(a.z)).collect();
        let mut near: Vec<usize> = (0..atoms.len()).filter(|&i| r_d[i] <= known).collect();
        near.sort_by(|&i, &j| r_d[i].total_cmp(&r_d[j]));
        let factor = |b: usize, c: usize| {
            listed_pair(atoms, &r_d, &radii, b, c)
                .map_or(1.0, |p| partition_cell_factor(PartitionScheme::Ssf, p.nu))
        };
        // P_B over a list, stopped once it is `floor` or less: more atoms only
        // lower it.
        let cell_function = |b: usize, over: &[usize], floor: f64| {
            let mut p = 1.0;
            for &c in over {
                if c != b {
                    p *= factor(b, c);
                }
                if p <= floor {
                    break;
                }
            }
            p
        };
        let home_p = cell_function(home, &near, 0.0);
        if home_p == 0.0 {
            return SsfSupport::Dead;
        }
        let Some(&nearest) = near.first() else {
            return SsfSupport::Needs(2.0 * known);
        };
        let sp: Vec<usize> = near.iter().map(|&i| self.species_of(atoms[i].z)).collect();
        // The distance beyond which each element has no weight.
        let own_reach: Vec<f64> = (0..n_sp)
            .map(|b| {
                near.iter()
                    .zip(&sp)
                    .map(|(&i, &c)| self.kappa[b * n_sp + c] * r_d[i])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        // The largest distance at which an atom can matter to the cell function
        // of `e`; that of the nearest atom covers every `own_reach`.
        let reach_from = |e: usize| {
            let c = self.species_of(atoms[e].z);
            (0..n_sp)
                .map(|b| self.kappa[b * n_sp + c] * r_d[e])
                .fold(0.0, f64::max)
        };
        if reach_from(nearest) > known {
            return SsfSupport::Needs(reach_from(nearest));
        }
        // Complete, and never 0: no pair with a nearer first atom reaches 0.64.
        let floor = NEGLIGIBLE_CELL * cell_function(nearest, &near, 0.0);
        if home_p <= floor {
            return SsfSupport::Dead;
        }
        // Every atom that may have weight, plus the atoms that set `own_reach`
        // (every kappa exceeds 1, so an atom beyond `known` sets none).
        let inner: Vec<bool> = near
            .iter()
            .zip(&sp)
            .map(|(&i, &s)| {
                r_d[i] <= own_reach[s]
                    || (0..n_sp).any(|b| self.kappa[b * n_sp + s] * r_d[i] == own_reach[b])
            })
            .collect();
        let candidates: Vec<usize> = near
            .iter()
            .zip(&inner)
            .filter_map(|(&i, &k)| k.then_some(i))
            .collect();
        let live: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&e| cell_function(e, &candidates, floor) > floor)
            .collect();
        let furthest = live.iter().map(|&e| reach_from(e)).fold(0.0, f64::max);
        if furthest > known {
            return SsfSupport::Needs(furthest);
        }
        let matters = |i: usize, s: usize| {
            live.iter().any(|&e| {
                let c = self.species_of(atoms[e].z);
                e != i && r_d[i] < self.kappa[s * n_sp + c] * r_d[e] && factor(e, i) != 1.0
            })
        };
        SsfSupport::Atoms(
            near.iter()
                .zip(sp.iter().zip(&inner))
                .filter(|&(&i, (&s, &k))| k || matters(i, s))
                .map(|(&i, _)| i)
                .collect(),
        )
    }
}

/// Fuzzy-cell weight of `atoms[home]` at `r` over the explicit list `atoms`,
/// with the same Becke/Bragg-Slater size adjustment as [`becke_weights_all`]
/// (`ν = μ + a(1 − μ²)`, `|a| ≤ ½`):
///
/// ```text
/// P_B(r) = Π_{C ≠ B} ½(1 − g(ν_BC(r))),    w = P_home / Σ_B P_B
/// ```
///
/// The CALLER chooses the list; for a periodic grid it is the exact support
/// ([`SsfReach::support`]) or, with a named cutoff D, every image atom within D
/// of `r` (the same atoms for every home at a given `r`, so the weights stay an
/// exact partition of unity). Size-adjustment caveat for
/// SSF: with `|a| = ½` (e.g. Li–H) `ν → −1 + 4 r_B/R_BC`, so an atom `C` at
/// distance `R_BC` still enters the SSF support while `r_B > 0.09 R_BC` —
/// the exact zone is ~0.09 of the separation, not the 0.18 an unadjusted
/// `ν = μ` would give (measured, FINDINGS "Iteration 8").
///
/// Returns 0 when `home` is out of range or every cell function vanishes.
pub fn partition_weight_over(
    scheme: PartitionScheme,
    atoms: &[NeighbourAtom],
    home: usize,
    r: [f64; 3],
) -> f64 {
    let n = atoms.len();
    if home >= n {
        return 0.0;
    }
    if n == 1 {
        return 1.0;
    }
    let r_d: Vec<f64> = atoms.iter().map(|a| distance(&r, &a.xyz)).collect();
    let radii: Vec<f64> = atoms.iter().map(|a| bragg_slater_bohr(a.z)).collect();
    let mut p_cell = vec![1.0_f64; n];
    for b in 0..n {
        let mut pb = 1.0_f64;
        for c in 0..n {
            if b == c {
                continue;
            }
            let Some(pair) = listed_pair(atoms, &r_d, &radii, b, c) else {
                continue;
            };
            let g = match scheme {
                PartitionScheme::Becke => becke_smoothing(pair.nu, 3),
                PartitionScheme::Ssf => ssf_smoothing(pair.nu),
            };
            pb *= 0.5 * (1.0 - g);
            if pb == 0.0 {
                break; // every further factor is finite: P_B stays 0
            }
        }
        p_cell[b] = pb;
    }
    let total: f64 = p_cell.iter().sum();
    if total < NO_CELL {
        return 0.0;
    }
    p_cell[home] / total
}

/// `(g(ν), dg/dν)` of the cell-function smoothing (`s = ½(1 − g)`).
fn smoothing_and_slope(scheme: PartitionScheme, nu: f64) -> (f64, f64) {
    match scheme {
        PartitionScheme::Ssf => {
            if nu <= -SSF_A || nu >= SSF_A {
                return (ssf_smoothing(nu), 0.0);
            }
            let m = nu / SSF_A;
            let one = 1.0 - m * m;
            (ssf_smoothing(nu), 35.0 * one * one * one / (16.0 * SSF_A))
        }
        PartitionScheme::Becke => {
            // Chain rule through the three iterates, f'(x) = 1.5 (1 − x²).
            let mut x = nu;
            let mut slope = 1.0;
            for _ in 0..3 {
                slope *= 1.5 * (1.0 - x * x);
                x = 0.5 * x * (3.0 - x * x);
            }
            (x, slope)
        }
    }
}

/// [`partition_weight_over`] and its derivative with respect to the
/// position of EVERY listed atom at FIXED `r`: `(w, dw)` with
/// `dw[k][α] = ∂w/∂X_{k,α}` (lab-fixed point; the caller adds the point's own
/// motion, `∇_r w = −Σ_k dw[k]` by translation invariance, and folds image
/// atoms onto their cell atoms). `w` is bit-identical to
/// [`partition_weight_over`] (same products in the same order).
///
/// With `μ_BC = (d_B − d_C)/R_BC`, `ν = μ + a_BC(1 − μ²)`,
/// `s_BC = ½(1 − g(ν))`, `u_B = (r − X_B)/d_B`, `e_BC = (X_B − X_C)/R_BC`:
///
/// ```text
/// ∂μ_BC/∂X_B = −(u_B + μ_BC e_BC)/R_BC,   ∂μ_BC/∂X_C = (u_C + μ_BC e_BC)/R_BC
/// ∂s_BC/∂μ   = −½ g'(ν)(1 − 2 a_BC μ)
/// ∂P_B/∂X    = Σ_C (∂s_BC/∂μ) (Π_{C'≠C} s_BC') ∂μ_BC/∂X
/// ∂w/∂X      = (∂P_home/∂X − w Σ_B ∂P_B/∂X) / Σ_B P_B
/// ```
///
/// The excluded products `Π_{C'≠C}` are prefix × suffix products, never
/// `P_B / s_BC` — SSF cell functions have EXACT zeros. The `a_BC` size
/// adjustment depends only on the atomic numbers, so it carries no
/// derivative. Changes of the neighbour list itself (the caller's hard
/// distance cutoff) are not differentiable and are ignored.
///
/// Returns `(0, zeros)` when `home` is out of range or every cell function
/// vanishes, and `(1, zeros)` for a one-atom list.
pub fn partition_weight_over_and_grad(
    scheme: PartitionScheme,
    atoms: &[NeighbourAtom],
    home: usize,
    r: [f64; 3],
) -> (f64, Vec<[f64; 3]>) {
    let n = atoms.len();
    let mut dw = vec![[0.0_f64; 3]; n];
    if home >= n {
        return (0.0, dw);
    }
    if n == 1 {
        return (1.0, dw);
    }
    let r_d: Vec<f64> = atoms.iter().map(|a| distance(&r, &a.xyz)).collect();
    let u: Vec<[f64; 3]> = atoms
        .iter()
        .zip(&r_d)
        .map(|(a, &d)| {
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            [
                (r[0] - a.xyz[0]) * inv,
                (r[1] - a.xyz[1]) * inv,
                (r[2] - a.xyz[2]) * inv,
            ]
        })
        .collect();
    let radii: Vec<f64> = atoms.iter().map(|a| bragg_slater_bohr(a.z)).collect();
    let mut p_cell = vec![1.0_f64; n];
    // Σ_B ∂P_B/∂X_D and ∂P_home/∂X_D.
    let mut dsum = vec![[0.0_f64; 3]; n];
    let mut dhome = vec![[0.0_f64; 3]; n];
    // Per-B scratch over C.
    let mut s = vec![1.0_f64; n];
    let mut q = vec![0.0_f64; n];
    let mut mu = vec![0.0_f64; n];
    let mut rbc = vec![1.0_f64; n];
    let mut pre = vec![1.0_f64; n];
    for b in 0..n {
        let mut pb = 1.0_f64;
        let mut n_zero = 0usize;
        for c in 0..n {
            s[c] = 1.0;
            q[c] = 0.0;
            mu[c] = 0.0;
            rbc[c] = 1.0;
            if b == c {
                continue;
            }
            let Some(pair) = listed_pair(atoms, &r_d, &radii, b, c) else {
                continue;
            };
            let (g, gp) = smoothing_and_slope(scheme, pair.nu);
            let sbc = 0.5 * (1.0 - g);
            pb *= sbc;
            s[c] = sbc;
            q[c] = -0.5 * gp * (1.0 - 2.0 * pair.a_corr * pair.mu);
            mu[c] = pair.mu;
            rbc[c] = pair.r_bc;
            if sbc == 0.0 {
                n_zero += 1;
                if n_zero >= 2 {
                    break; // P_B and every excluded product are 0
                }
            }
        }
        p_cell[b] = pb;
        // Two or more exact zeros: every excluded product vanishes.
        if n_zero >= 2 {
            continue;
        }
        // Prefix products; the suffix is accumulated in the backward sweep.
        let mut acc = 1.0_f64;
        for c in 0..n {
            pre[c] = acc;
            acc *= s[c];
        }
        let mut suf = 1.0_f64;
        for c in (0..n).rev() {
            let excl = pre[c] * suf;
            suf *= s[c];
            if q[c] == 0.0 || excl == 0.0 {
                continue;
            }
            let coef = q[c] * excl / rbc[c];
            let inv = 1.0 / rbc[c];
            for k in 0..3 {
                let e = (atoms[b].xyz[k] - atoms[c].xyz[k]) * inv;
                let me = mu[c] * e;
                let d_b = -coef * (u[b][k] + me);
                let d_c = coef * (u[c][k] + me);
                dsum[b][k] += d_b;
                dsum[c][k] += d_c;
                if b == home {
                    dhome[b][k] += d_b;
                    dhome[c][k] += d_c;
                }
            }
        }
    }
    let total: f64 = p_cell.iter().sum();
    if total < NO_CELL {
        return (0.0, dw);
    }
    let w = p_cell[home] / total;
    for d in 0..n {
        for k in 0..3 {
            dw[d][k] = (dhome[d][k] - w * dsum[d][k]) / total;
        }
    }
    (w, dw)
}

/// Smooth replacement for the hard "image atom within `cutoff` of the point"
/// mask of a periodic neighbour list: atom `C` at distance `d` from the point
/// takes part with presence
///
/// ```text
/// f(d) = 1                               d <= cutoff − width
/// f(d) = t³(10 − 15t + 6t²),  t = (cutoff − d)/width
/// f(d) = 0                               d >= cutoff
/// ```
///
/// (quintic smoothstep: `f`, `f'` and `f''` continuous at both ends).
/// [`partition_weight_over_switched`] uses it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeighbourSwitch {
    /// Distance (Bohr) at and beyond which an atom is absent.
    pub cutoff: f64,
    /// Taper width (Bohr), `0 < width < cutoff`.
    pub width: f64,
}

impl NeighbourSwitch {
    /// `(f(d), df/dd)`.
    pub fn value_and_slope(&self, d: f64) -> (f64, f64) {
        if d <= self.cutoff - self.width {
            return (1.0, 0.0);
        }
        if d >= self.cutoff {
            return (0.0, 0.0);
        }
        let t = (self.cutoff - d) / self.width;
        let omt = 1.0 - t;
        let f = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
        let fp = -30.0 * t * t * omt * omt / self.width;
        (f, fp)
    }
}

/// [`partition_weight_over`] with the neighbour list's hard distance mask
/// replaced by the smooth presence `f_k = f(|r − X_k|)` of
/// [`NeighbourSwitch`] (the home atom included):
///
/// ```text
/// t_BC = 1 − f_C (1 − s_BC),   P_B = f_B Π_{C ≠ B} t_BC,   w = P_home / Σ_B P_B
/// ```
///
/// An atom with `f = 1` enters exactly as in [`partition_weight_over`]; one
/// with `f = 0` drops out (its own `P` is 0 and every factor it contributes
/// is 1), so the weight is continuous as an image crosses `cutoff`. The list
/// is still the same for every home at a given `r`, so the weights remain an
/// exact partition of unity wherever some atom has `f = 1` and `P > 0` (the
/// periodic grid guarantees it by requiring `cutoff − width ≥` the covering
/// radius). With every `f = 1` the weight equals [`partition_weight_over`]'s
/// up to rounding (`1 − (1 − s)` is not bitwise `s`), which is why the
/// periodic grid calls the unswitched kernel when the width is 0.
pub fn partition_weight_over_switched(
    scheme: PartitionScheme,
    atoms: &[NeighbourAtom],
    home: usize,
    r: [f64; 3],
    switch: NeighbourSwitch,
) -> f64 {
    switched_weight(scheme, atoms, home, r, switch, false).0
}

/// [`partition_weight_over_switched`] and its derivative with respect to
/// every listed atom at fixed `r` (the same contract as
/// [`partition_weight_over_and_grad`]; `w` is bit-identical to
/// [`partition_weight_over_switched`]). Beyond that function's terms, the
/// presence derivatives `∂f_k/∂X_k = −f'(d_k) u_k` enter as
///
/// ```text
/// ∂t_BC/∂X = f_C ∂s_BC/∂X − (1 − s_BC) ∂f_C/∂X
/// ∂P_B/∂X  = (∂f_B/∂X) Π_C t_BC + f_B Σ_C (Π_{C'≠C} t_BC') ∂t_BC/∂X
/// ```
pub fn partition_weight_over_switched_and_grad(
    scheme: PartitionScheme,
    atoms: &[NeighbourAtom],
    home: usize,
    r: [f64; 3],
    switch: NeighbourSwitch,
) -> (f64, Vec<[f64; 3]>) {
    switched_weight(scheme, atoms, home, r, switch, true)
}

/// Per-pair cell-function quantities of `(B, C)` for the switched kernel.
struct PairTerm {
    /// `t_BC = 1 − f_C (1 − s_BC)`.
    t: f64,
    /// `∂t_BC/∂μ_BC = f_C ∂s_BC/∂μ`.
    dt_dmu: f64,
    /// `μ_BC`.
    mu: f64,
    /// `R_BC`.
    r_bc: f64,
    /// `1 − s_BC` (multiplies `−∂f_C/∂X`).
    one_minus_s: f64,
}

/// One cell function's pair term (`None` when C is absent or coincides with B).
#[allow(clippy::too_many_arguments)]
fn switched_pair(
    scheme: PartitionScheme,
    atoms: &[NeighbourAtom],
    r_d: &[f64],
    radii: &[f64],
    f: &[f64],
    b: usize,
    c: usize,
) -> Option<PairTerm> {
    if b == c || f[c] == 0.0 {
        return None;
    }
    let ListedPair {
        r_bc,
        mu,
        a_corr,
        nu,
    } = listed_pair(atoms, r_d, radii, b, c)?;
    let (g, gp) = smoothing_and_slope(scheme, nu);
    let s = 0.5 * (1.0 - g);
    let one_minus_s = 1.0 - s;
    Some(PairTerm {
        t: 1.0 - f[c] * one_minus_s,
        dt_dmu: f[c] * (-0.5 * gp * (1.0 - 2.0 * a_corr * mu)),
        mu,
        r_bc,
        one_minus_s,
    })
}

/// Shared body of the switched kernels (one code path, so the value-only and
/// the gradient entry points return the bit-identical weight).
fn switched_weight(
    scheme: PartitionScheme,
    atoms: &[NeighbourAtom],
    home: usize,
    r: [f64; 3],
    switch: NeighbourSwitch,
    want_grad: bool,
) -> (f64, Vec<[f64; 3]>) {
    let n = atoms.len();
    let mut dw = vec![[0.0_f64; 3]; if want_grad { n } else { 0 }];
    if home >= n {
        return (0.0, dw);
    }
    let r_d: Vec<f64> = atoms
        .iter()
        .map(|a| {
            let dx = r[0] - a.xyz[0];
            let dy = r[1] - a.xyz[1];
            let dz = r[2] - a.xyz[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .collect();
    let (f, fp): (Vec<f64>, Vec<f64>) = r_d.iter().map(|&d| switch.value_and_slope(d)).unzip();
    let u: Vec<[f64; 3]> = atoms
        .iter()
        .zip(&r_d)
        .map(|(a, &d)| {
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            [
                (r[0] - a.xyz[0]) * inv,
                (r[1] - a.xyz[1]) * inv,
                (r[2] - a.xyz[2]) * inv,
            ]
        })
        .collect();
    let radii: Vec<f64> = atoms.iter().map(|a| bragg_slater_bohr(a.z)).collect();
    let mut p_cell = vec![0.0_f64; n];
    let mut dsum = vec![[0.0_f64; 3]; if want_grad { n } else { 0 }];
    let mut dhome = vec![[0.0_f64; 3]; if want_grad { n } else { 0 }];
    let mut terms: Vec<Option<PairTerm>> = Vec::with_capacity(n);
    let mut pre = vec![1.0_f64; n];
    for b in 0..n {
        if f[b] == 0.0 {
            continue; // absent: P_B = 0 and (f' = 0 there) no derivative
        }
        terms.clear();
        let mut prod = 1.0_f64;
        let mut n_zero = 0usize;
        for c in 0..n {
            let term = switched_pair(scheme, atoms, &r_d, &radii, &f, b, c);
            if let Some(tm) = &term {
                prod *= tm.t;
                if tm.t == 0.0 {
                    n_zero += 1;
                }
            }
            terms.push(term);
            // P_B is already exactly 0; every further factor is finite. The
            // gradient still needs the full row while one zero factor's
            // excluded product can be nonzero (n_zero < 2), and `terms` is
            // only indexed in that case.
            if prod == 0.0 && (!want_grad || n_zero >= 2) {
                break;
            }
        }
        p_cell[b] = f[b] * prod;
        if !want_grad {
            continue;
        }
        // Presence of B itself: ∂P_B/∂X_B += f'(d_B)(−u_B) Π_C t_BC.
        let mut acc_b = [0.0_f64; 3];
        if fp[b] != 0.0 && prod != 0.0 {
            for k in 0..3 {
                acc_b[k] -= fp[b] * u[b][k] * prod;
            }
        }
        // Two or more exact zeros: every excluded product vanishes.
        if n_zero < 2 {
            let mut acc = 1.0_f64;
            for (c, tm) in terms.iter().enumerate() {
                pre[c] = acc;
                if let Some(tm) = tm {
                    acc *= tm.t;
                }
            }
            let mut suf = 1.0_f64;
            for c in (0..n).rev() {
                let Some(tm) = &terms[c] else { continue };
                let excl = pre[c] * suf;
                suf *= tm.t;
                if excl == 0.0 {
                    continue;
                }
                let coef = f[b] * excl;
                let cmu = coef * tm.dt_dmu / tm.r_bc;
                let cf = coef * tm.one_minus_s * fp[c];
                let inv = 1.0 / tm.r_bc;
                let mut d_c = [0.0_f64; 3];
                for k in 0..3 {
                    let me = tm.mu * (atoms[b].xyz[k] - atoms[c].xyz[k]) * inv;
                    acc_b[k] -= cmu * (u[b][k] + me);
                    // −(1 − s) ∂f_C/∂X_C = (1 − s) f'(d_C) u_C
                    d_c[k] = cmu * (u[c][k] + me) + cf * u[c][k];
                }
                for k in 0..3 {
                    dsum[c][k] += d_c[k];
                    if b == home {
                        dhome[c][k] += d_c[k];
                    }
                }
            }
        }
        for k in 0..3 {
            dsum[b][k] += acc_b[k];
            if b == home {
                dhome[b][k] += acc_b[k];
            }
        }
    }
    let total: f64 = p_cell.iter().sum();
    if total < NO_CELL {
        return (0.0, vec![[0.0_f64; 3]; if want_grad { n } else { 0 }]);
    }
    let w = p_cell[home] / total;
    if want_grad {
        for d in 0..n {
            for k in 0..3 {
                dw[d][k] = (dhome[d][k] - w * dsum[d][k]) / total;
            }
        }
    }
    (w, dw)
}

#[cfg(test)]
mod tests {
    /// Spot values of PySCF's `radii.BRAGG` in Å (`BRAGG[z] * BOHR`), mostly
    /// past Ar, where a table without them falls back to 1.0 Å. The iodine value moves the
    /// CH3I/def2-SVP PBE energy by 1.76e-4 Ha against PySCF.
    #[test]
    fn bragg_radii_match_pyscf() {
        let pyscf_angstrom = [
            (1, 0.35),
            (6, 0.7),
            (17, 1.0),
            (36, 1.9),
            (26, 1.4),
            (35, 1.15),
            (50, 1.45),
            (53, 1.4),
            (79, 1.35),
            (86, 2.1),
        ];
        for (z, r) in pyscf_angstrom {
            let got = super::bragg_slater_bohr(z) / ferric_core::units::ANGSTROM_TO_BOHR;
            assert!((got - r).abs() < 1e-12, "Z={z}: {got} Å, PySCF {r} Å");
        }
        // The noble gases deliberately keep ferric's values (see BRAGG_ANGSTROM).
        for (z, r) in [(2, 0.3), (10, 0.45), (18, 0.71)] {
            let got = super::bragg_slater_bohr(z) / ferric_core::units::ANGSTROM_TO_BOHR;
            assert!((got - r).abs() < 1e-12, "Z={z}: {got} Å, ferric's {r} Å");
        }
    }

    use super::*;
    use ferric_core::mol::{Atom, Molecule};

    fn h2_at(d: f64) -> Molecule {
        Molecule {
            atoms: vec![
                Atom {
                    symbol: "H".into(),
                    z: 1,
                    x: -d / 2.0,
                    y: 0.0,
                    zpos: 0.0,
                    ghost: false,
                    n_core_ecp: 0,
                },
                Atom {
                    symbol: "H".into(),
                    z: 1,
                    x: d / 2.0,
                    y: 0.0,
                    zpos: 0.0,
                    ghost: false,
                    n_core_ecp: 0,
                },
            ],
            charge: 0,
            multiplicity: 1,
        }
    }

    #[test]
    fn becke_weights_sum_to_one_h2() {
        let mol = h2_at(1.4);
        // Sample at several positions; weights must sum to 1.
        for r in &[
            [0.0, 0.0, 0.0],
            [-0.7, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [0.0, 1.0, 0.5],
            [2.0, 2.0, 2.0],
        ] {
            let w = becke_weights_all(&mol, *r);
            let sum: f64 = w.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "Becke weights at {:?}: sum {sum}, weights {:?}",
                r,
                w
            );
        }
    }

    #[test]
    fn becke_weight_centered_at_atom_is_one() {
        let mol = h2_at(1.4);
        // At atom A, w_A → 1 (smoothing function saturates at boundary).
        let w0 = becke_weights_all(&mol, [-0.7, 0.0, 0.0]);
        assert!(
            (w0[0] - 1.0).abs() < 1e-6,
            "Becke w_A at R_A = {} (expect 1)",
            w0[0]
        );
        let w1 = becke_weights_all(&mol, [0.7, 0.0, 0.0]);
        assert!(
            (w1[1] - 1.0).abs() < 1e-6,
            "Becke w_B at R_B = {} (expect 1)",
            w1[1]
        );
    }

    #[test]
    fn becke_weight_midpoint_h2_is_half() {
        let mol = h2_at(1.4);
        // At midpoint of homonuclear H2, both weights are 1/2.
        let w = becke_weights_all(&mol, [0.0, 0.0, 0.0]);
        assert!((w[0] - 0.5).abs() < 1e-12, "Becke w midpoint H2: {:?}", w);
        assert!((w[1] - 0.5).abs() < 1e-12, "Becke w midpoint H2: {:?}", w);
    }

    /// `BeckeTable::home_weight_grad` is the home row of `becke_weights_and_grad`
    /// bit for bit (it replaced that call in the gradient's response grid), over
    /// points near, between and far from the atoms of a heteronuclear molecule
    /// with unequal Bragg-Slater radii, plus a coincident-atom pair (the
    /// `R_AB < 1e-12` skip).
    #[test]
    fn home_weight_grad_is_becke_weights_and_grad_bit_for_bit() {
        let at = |symbol: &str, z: i32, x: f64, y: f64, zpos: f64| Atom {
            symbol: symbol.into(),
            z,
            x,
            y,
            zpos,
            ghost: false,
            n_core_ecp: 0,
        };
        let mols = [
            Molecule {
                atoms: vec![
                    at("O", 8, 0.0, 0.0, 0.2),
                    at("H", 1, 0.0, 1.43, -0.9),
                    at("H", 1, 0.1, -1.4, -0.95),
                    at("S", 16, 2.9, 0.3, 1.1),
                ],
                charge: 0,
                multiplicity: 1,
            },
            Molecule {
                atoms: vec![
                    at("C", 6, 0.0, 0.0, 0.0),
                    at("C", 6, 0.0, 0.0, 0.0),
                    at("N", 7, 1.2, 0.0, 0.0),
                ],
                charge: 0,
                multiplicity: 1,
            },
        ];
        let mut checked = 0usize;
        for mol in &mols {
            let table = BeckeTable::new_for_grad(mol);
            let mut s = table.grad_scratch();
            let n = mol.atoms.len();
            let mut out = vec![[0.0; 3]; n];
            for i in 0..400 {
                let t = i as f64;
                let r = [
                    3.0 * (0.37 * t).sin(),
                    2.5 * (0.71 * t).cos(),
                    1.5 + 4.0 * (0.13 * t).sin() * (0.29 * t).cos(),
                ];
                let (_, dw) = becke_weights_and_grad(mol, r);
                for home in 0..n {
                    table.home_weight_grad(r, home, &mut s, &mut out);
                    for c in 0..n {
                        for k in 0..3 {
                            assert_eq!(
                                out[c][k].to_bits(),
                                dw[home][c][k].to_bits(),
                                "point {i} home {home} atom {c} axis {k}"
                            );
                        }
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000);
    }

    #[test]
    fn becke_weights_and_grad_match_value() {
        let mol = h2_at(1.4);
        let r = [0.3, 0.4, 0.5];
        let w_val = becke_weights_all(&mol, r);
        let (w_g, _) = becke_weights_and_grad(&mol, r);
        for a in 0..2 {
            assert!((w_val[a] - w_g[a]).abs() < 1e-14);
        }
    }

    #[test]
    fn becke_weights_grad_sums_to_zero_h2() {
        let mol = h2_at(1.4);
        for r in &[[0.3, 0.4, 0.5_f64], [-0.2, 0.6, 0.0], [0.7, -0.1, 0.4]] {
            let (_, dw) = becke_weights_and_grad(&mol, *r);
            for c in 0..2 {
                for k in 0..3 {
                    let s: f64 = (0..2).map(|a| dw[a][c][k]).sum();
                    assert!(s.abs() < 1e-12, "Σ_A dw^A/dR_{c}^{k} = {s:.3e} at r={r:?}");
                }
            }
        }
    }

    #[test]
    fn becke_weights_grad_finite_difference_ch() {
        let r = [0.4_f64, 0.3, 0.2];
        let h = 1e-5;

        let build = |atoms: Vec<Atom>| Molecule {
            atoms,
            charge: 0,
            multiplicity: 1,
        };

        let base = vec![
            Atom {
                symbol: "C".into(),
                z: 6,
                x: 0.0,
                y: 0.0,
                zpos: 0.0,
                ghost: false,
                n_core_ecp: 0,
            },
            Atom {
                symbol: "H".into(),
                z: 1,
                x: 2.0,
                y: 0.0,
                zpos: 0.0,
                ghost: false,
                n_core_ecp: 0,
            },
        ];
        let mol = build(base.clone());
        let (_, dw_ana) = becke_weights_and_grad(&mol, r);

        let mut max_err: f64 = 0.0;
        for c in 0..2 {
            for k in 0..3 {
                let mut atoms_plus = base.clone();
                let mut atoms_minus = base.clone();
                match k {
                    0 => {
                        atoms_plus[c].x += h;
                        atoms_minus[c].x -= h;
                    }
                    1 => {
                        atoms_plus[c].y += h;
                        atoms_minus[c].y -= h;
                    }
                    _ => {
                        atoms_plus[c].zpos += h;
                        atoms_minus[c].zpos -= h;
                    }
                }
                let w_plus = becke_weights_all(&build(atoms_plus), r);
                let w_minus = becke_weights_all(&build(atoms_minus), r);
                for a in 0..2 {
                    let fd = (w_plus[a] - w_minus[a]) / (2.0 * h);
                    let ana = dw_ana[a][c][k];
                    let diff = (fd - ana).abs();
                    if diff > max_err {
                        max_err = diff;
                    }
                }
            }
        }
        eprintln!("Becke grad max |ana − FD| = {max_err:.3e}");
        assert!(max_err < 1e-7, "Becke grad FD mismatch = {max_err:.3e}");
    }

    #[test]
    fn becke_size_correction_biases_toward_smaller_atom() {
        // CH₄-like atom pair: C and H. The boundary should be shifted
        // toward the smaller H (R_BS: C=0.70 Å, H=0.35 Å).
        let mol = Molecule {
            atoms: vec![
                Atom {
                    symbol: "C".into(),
                    z: 6,
                    x: 0.0,
                    y: 0.0,
                    zpos: 0.0,
                    ghost: false,
                    n_core_ecp: 0,
                },
                Atom {
                    symbol: "H".into(),
                    z: 1,
                    x: 2.0,
                    y: 0.0,
                    zpos: 0.0,
                    ghost: false,
                    n_core_ecp: 0,
                },
            ],
            charge: 0,
            multiplicity: 1,
        };
        // Midpoint: x=1.0. Without size correction this would give w_C = w_H = 0.5.
        // With size correction toward smaller H, w_C should exceed 0.5.
        let w = becke_weights_all(&mol, [1.0, 0.0, 0.0]);
        assert!(
            w[0] > 0.5,
            "C-H midpoint Becke: w_C should exceed 0.5 from size correction, got w_C={}",
            w[0]
        );
    }
}

#[cfg(test)]
pub(crate) mod partition_over_tests {
    use super::*;
    use ferric_core::mol::{Atom, Molecule};

    fn atom(z: i32, sym: &str, p: [f64; 3]) -> Atom {
        Atom {
            symbol: sym.into(),
            z,
            x: p[0],
            y: p[1],
            zpos: p[2],
            ghost: false,
            n_core_ecp: 0,
        }
    }

    fn lih_ch() -> Molecule {
        Molecule {
            atoms: vec![
                atom(3, "Li", [0.3, 0.2, 0.1]),
                atom(1, "H", [0.3, 0.2, 3.1]),
                atom(6, "C", [1.9, -0.4, 1.2]),
            ],
            charge: 0,
            multiplicity: 1,
        }
    }

    fn list(mol: &Molecule) -> Vec<NeighbourAtom> {
        mol.atoms
            .iter()
            .map(|a| NeighbourAtom {
                xyz: [a.x, a.y, a.zpos],
                z: a.z,
            })
            .collect()
    }

    /// The list kernel with the molecule's atoms and Becke smoothing IS the
    /// molecular `becke_weights_all` (heteronuclear: size adjustment active).
    /// Mutation: a different ν/size-adjust formula in the list kernel fails.
    #[test]
    fn partition_over_molecule_atoms_is_becke_weights_all() {
        let mol = lih_ch();
        let nb = list(&mol);
        for r in [
            [0.0, 0.0, 0.0],
            [0.3, 0.2, 1.6],
            [1.0, -0.2, 2.2],
            [-2.0, 1.5, 0.4],
            [0.31, 0.19, 0.12],
        ] {
            let w = becke_weights_all(&mol, r);
            for (a, wa) in w.iter().enumerate() {
                let wl = partition_weight_over(PartitionScheme::Becke, &nb, a, r);
                assert!((wl - wa).abs() <= 1e-15, "atom {a} at {r:?}: {wl} vs {wa}");
            }
        }
    }

    /// SSF polynomial: odd, ±1 with zero slope at ±a, exactly ±1 outside,
    /// and the closed form at m = ½: g = (35/2 − 35/8 + 21/32 − 5/128)/16
    /// = 0.85888671875 (exact in binary).
    #[test]
    fn ssf_polynomial_shape() {
        assert_eq!(ssf_smoothing(0.0), 0.0);
        assert_eq!(ssf_smoothing(SSF_A), 1.0);
        assert_eq!(ssf_smoothing(-SSF_A), -1.0);
        assert_eq!(ssf_smoothing(0.9), 1.0);
        assert_eq!(ssf_smoothing(-0.7), -1.0);
        // Continuity and zero slope at the support edge.
        let e = 1e-6;
        assert!((ssf_smoothing(SSF_A - e) - 1.0).abs() < 1e-9);
        let m = 0.5_f64;
        let want = (35.0 * m - 35.0 * m.powi(3) + 21.0 * m.powi(5) - 5.0 * m.powi(7)) / 16.0;
        assert!((ssf_smoothing(0.5 * SSF_A) - want).abs() < 1e-15);
        assert!((want - 0.858_886_718_75).abs() < 1e-15, "{want}");
        for x in [0.1, 0.33, 0.6] {
            assert!((ssf_smoothing(x) + ssf_smoothing(-x)).abs() < 1e-15);
        }
    }

    /// Both schemes are a partition of unity over any list, and SSF is
    /// exactly 1 at a nucleus whose neighbours are far (compact support).
    #[test]
    fn list_weights_sum_to_one_and_ssf_is_exact_near_a_nucleus() {
        let nb = list(&lih_ch());
        for scheme in [PartitionScheme::Becke, PartitionScheme::Ssf] {
            for r in [[0.0, 0.0, 0.0], [1.0, -0.2, 2.2], [5.0, 4.0, -3.0]] {
                let sum: f64 = (0..nb.len())
                    .map(|a| partition_weight_over(scheme, &nb, a, r))
                    .sum();
                assert!((sum - 1.0).abs() < 1e-14, "{scheme:?} {r:?}: {sum}");
            }
        }
        let w = partition_weight_over(PartitionScheme::Ssf, &nb, 1, [0.3, 0.2, 3.15]);
        assert_eq!(w, 1.0);
        assert_eq!(
            partition_weight_over(PartitionScheme::Ssf, &nb, 7, [0.0; 3]),
            0.0
        );
    }

    /// `partition_weight_over_and_grad`: `w` bit-identical to
    /// `partition_weight_over`; `dw` vs central FD of the atom positions
    /// (both schemes, every home, points inside the SSF switching zone), and
    /// `−Σ_k dw[k]` vs FD of the point position (translation invariance).
    /// Mutation: dropping the `μ e_BC` term or the `(1 − 2aμ)` factor fails
    /// the FD bound by orders (heteronuclear list: `a ≠ 0`).
    #[test]
    fn partition_weight_derivative_matches_fd() {
        let nb = list(&lih_ch());
        let h = 1e-5;
        let mut worst = 0.0_f64;
        let mut live = 0.0_f64;
        for scheme in [PartitionScheme::Becke, PartitionScheme::Ssf] {
            for r in [[0.9, 0.0, 1.4], [0.6, -0.1, 2.0], [1.2, -0.3, 1.0]] {
                for home in 0..nb.len() {
                    let (w, dw) = partition_weight_over_and_grad(scheme, &nb, home, r);
                    assert_eq!(w, partition_weight_over(scheme, &nb, home, r));
                    let mut dr = [0.0_f64; 3];
                    for (k, dk) in dw.iter().enumerate() {
                        for x in 0..3 {
                            dr[x] -= dk[x];
                            let (mut p, mut m) = (nb.clone(), nb.clone());
                            p[k].xyz[x] += h;
                            m[k].xyz[x] -= h;
                            let fd = (partition_weight_over(scheme, &p, home, r)
                                - partition_weight_over(scheme, &m, home, r))
                                / (2.0 * h);
                            worst = worst.max((fd - dk[x]).abs());
                            live = live.max(fd.abs());
                        }
                    }
                    for x in 0..3 {
                        let (mut rp, mut rm) = (r, r);
                        rp[x] += h;
                        rm[x] -= h;
                        let fd = (partition_weight_over(scheme, &nb, home, rp)
                            - partition_weight_over(scheme, &nb, home, rm))
                            / (2.0 * h);
                        worst = worst.max((fd - dr[x]).abs());
                    }
                }
            }
        }
        eprintln!("partition weight derivative vs FD: {worst:.2e} (max |dw| {live:.2e})");
        assert!(live > 1e-2, "the probe points must lie in a switching zone");
        assert!(worst < 1e-8, "{worst:e}");
    }

    /// The book's three atoms on a line through the point (distances 1, 2.2 and
    /// 4.6 with `κ = 4.556`): the third has no weight but moves the first's by
    /// 1.8e-3, so the support holds it. One beyond `κ · 2.2` is left out, and
    /// changes no weight or derivative.
    #[test]
    fn ssf_support_keeps_a_weightless_atom_that_matters() {
        let at = |x: f64| NeighbourAtom {
            xyz: [x, 0.0, 0.0],
            z: 1,
        };
        let r = [0.0; 3];
        let line = [at(-1.0), at(2.2), at(-4.6), at(10.1)];
        let reach = SsfReach::new(&[1]);
        assert_eq!(
            reach.support(&line, 0, r, 50.0),
            SsfSupport::Atoms(vec![0, 1, 2])
        );
        // The third atom's own weight is 0.
        assert_eq!(reach.support(&line, 2, r, 50.0), SsfSupport::Dead);
        // A caller that vouches for less is told how far to look: 4.56 for the
        // nearest atom, then 10.02 for the second.
        for (known, want) in [(4.0, 41.0 / 9.0), (5.0, 2.2 * 41.0 / 9.0)] {
            match reach.support(&line, 0, r, known) {
                SsfSupport::Needs(d) => assert!((d - want).abs() < 1e-9, "{d} vs {want}"),
                other => panic!("{other:?}"),
            }
        }
        let w = |n: usize| partition_weight_over(PartitionScheme::Ssf, &line[..n], 0, r);
        assert!((w(3) - w(2)).abs() > 1e-3, "{} {}", w(3), w(2));
        assert_eq!(w(4), w(3));
        let dw =
            |n: usize| partition_weight_over_and_grad(PartitionScheme::Ssf, &line[..n], 0, r).1;
        assert_eq!(dw(4)[..3], dw(3)[..]);
        assert_eq!(dw(4)[3], [0.0; 3]);
    }

    #[test]
    fn partition_scheme_parse_is_strict() {
        assert_eq!(
            PartitionScheme::parse_config_str("SSF").unwrap(),
            PartitionScheme::Ssf
        );
        assert_eq!(
            PartitionScheme::parse_config_str("becke").unwrap(),
            PartitionScheme::Becke
        );
        assert!(PartitionScheme::parse_config_str("hirshfeld").is_err());
    }

    // ── switched neighbour mask (#495) ──────────────────────────────────────
    //
    // Mutation ledger (each applied to `switched_weight`, all ten
    // `partition_over_tests` run, then reverted; measured):
    //   M1 drop the presence derivative of C (`cf = 0`)        → derivative FD miss 5.6e-4
    //   M2 drop the presence derivative of B itself             → derivative FD miss 9.2e-7
    //   M3 wrong sign on the C presence term                    → derivative FD miss 1.1e-3
    //   M4 `t = 1 − f_C s` instead of `1 − f_C (1 − s)`         → anchor fails, FD miss 1.4
    //   M5 `P_B` without its own `f_B` factor                   → derivative FD miss 3.3e-5
    // (unmutated floor 2.6e-10; bar 1e-8.)

    /// Mixed-Z cluster around the origin: two atoms deep inside, the rest
    /// spread so that at `r` some fall in the switch zone `[D − W, D]`.
    fn switch_cluster() -> (Vec<NeighbourAtom>, [f64; 3]) {
        let atoms = vec![
            NeighbourAtom {
                xyz: [0.0, 0.0, 0.0],
                z: 3,
            },
            NeighbourAtom {
                xyz: [1.9, 0.4, -0.3],
                z: 1,
            },
            NeighbourAtom {
                xyz: [-1.2, 1.7, 0.8],
                z: 6,
            },
            NeighbourAtom {
                xyz: [3.6, -1.1, 0.9],
                z: 1,
            },
            NeighbourAtom {
                xyz: [-2.9, -2.4, 1.6],
                z: 3,
            },
            NeighbourAtom {
                xyz: [0.7, 3.8, -2.2],
                z: 1,
            },
        ];
        (atoms, [0.6, 0.5, -0.2])
    }

    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    /// The quintic taper: endpoints, value/derivative continuity, and the
    /// analytic slope against FD.
    #[test]
    fn neighbour_switch_is_a_c2_taper() {
        let sw = NeighbourSwitch {
            cutoff: 5.0,
            width: 1.5,
        };
        assert_eq!(sw.value_and_slope(3.5), (1.0, 0.0));
        assert_eq!(sw.value_and_slope(5.0), (0.0, 0.0));
        let (f_in, fp_in) = sw.value_and_slope(3.5 + 1e-9);
        let (f_out, fp_out) = sw.value_and_slope(5.0 - 1e-9);
        assert!((f_in - 1.0).abs() < 1e-20 && fp_in.abs() < 1e-15);
        assert!(f_out.abs() < 1e-20 && fp_out.abs() < 1e-15);
        let mut worst = 0.0_f64;
        for i in 1..30 {
            let d = 3.5 + 1.5 * i as f64 / 30.0;
            let h = 1e-6;
            let fd = (sw.value_and_slope(d + h).0 - sw.value_and_slope(d - h).0) / (2.0 * h);
            worst = worst.max((fd - sw.value_and_slope(d).1).abs());
        }
        assert!(worst < 1e-8, "{worst:e}");
    }

    /// EXACTNESS ANCHOR: with every atom fully present (cutoff far beyond the
    /// cluster) the switched kernel IS the unswitched one, value and
    /// derivative, to rounding.
    #[test]
    fn switched_kernel_matches_unswitched_when_every_atom_is_fully_present() {
        let (atoms, r) = switch_cluster();
        let sw = NeighbourSwitch {
            cutoff: 100.0,
            width: 2.0,
        };
        for scheme in [PartitionScheme::Ssf, PartitionScheme::Becke] {
            for home in 0..atoms.len() {
                let (w0, d0) = partition_weight_over_and_grad(scheme, &atoms, home, r);
                let (w1, d1) = partition_weight_over_switched_and_grad(scheme, &atoms, home, r, sw);
                assert!(
                    (w0 - w1).abs() < 1e-14,
                    "{scheme:?} home {home}: {w0} vs {w1}"
                );
                for (a, b) in d0.iter().zip(&d1) {
                    for k in 0..3 {
                        assert!((a[k] - b[k]).abs() < 1e-13, "{scheme:?} {a:?} vs {b:?}");
                    }
                }
            }
        }
    }

    /// Partition of unity over the homes that are present (f > 0), with atoms
    /// in the switch zone; and the value-only entry equals the gradient
    /// entry's weight bit for bit.
    #[test]
    fn switched_weights_are_a_partition_of_unity() {
        let (atoms, r) = switch_cluster();
        let ds: Vec<f64> = atoms.iter().map(|a| dist(a.xyz, r)).collect();
        let sw = NeighbourSwitch {
            cutoff: 4.2,
            width: 1.5,
        };
        let partial = ds
            .iter()
            .filter(|&&d| d > sw.cutoff - sw.width && d < sw.cutoff)
            .count();
        assert!(partial >= 2, "probe needs atoms in the switch zone: {ds:?}");
        for scheme in [PartitionScheme::Ssf, PartitionScheme::Becke] {
            let mut sum = 0.0;
            for home in 0..atoms.len() {
                let w = partition_weight_over_switched(scheme, &atoms, home, r, sw);
                let (wg, _) = partition_weight_over_switched_and_grad(scheme, &atoms, home, r, sw);
                assert_eq!(w.to_bits(), wg.to_bits());
                if ds[home] >= sw.cutoff {
                    assert_eq!(w, 0.0);
                }
                sum += w;
            }
            assert!((sum - 1.0).abs() < 1e-14, "{scheme:?}: {sum}");
        }
    }

    /// Analytic derivative (atoms in the switch zone, so the presence terms
    /// are live) against central FD of the atom positions and of the point.
    /// Measured worst 2.6e-10 (h = 1e-5); the bar 1e-8 sits between that and
    /// the smallest mutant miss (M2, 9.2e-7).
    #[test]
    fn switched_partition_derivative_matches_fd() {
        let (atoms, r0) = switch_cluster();
        let sw = NeighbourSwitch {
            cutoff: 4.2,
            width: 1.5,
        };
        let h = 1e-5;
        let mut worst = 0.0_f64;
        let mut live_switch = 0.0_f64;
        for scheme in [PartitionScheme::Ssf, PartitionScheme::Becke] {
            for r in [r0, [0.2, -0.4, 0.3], [1.0, 0.9, -0.6]] {
                for home in 0..atoms.len() {
                    let (_, dw) =
                        partition_weight_over_switched_and_grad(scheme, &atoms, home, r, sw);
                    let mut dr = [0.0_f64; 3];
                    for (k, dk) in dw.iter().enumerate() {
                        let d = dist(atoms[k].xyz, r);
                        if d > sw.cutoff - sw.width && d < sw.cutoff {
                            live_switch =
                                live_switch.max(dk.iter().fold(0.0, |m, x| m.max(x.abs())));
                        }
                        for x in 0..3 {
                            dr[x] -= dk[x];
                            let (mut p, mut m) = (atoms.clone(), atoms.clone());
                            p[k].xyz[x] += h;
                            m[k].xyz[x] -= h;
                            let fd = (partition_weight_over_switched(scheme, &p, home, r, sw)
                                - partition_weight_over_switched(scheme, &m, home, r, sw))
                                / (2.0 * h);
                            worst = worst.max((fd - dk[x]).abs());
                        }
                    }
                    for x in 0..3 {
                        let (mut rp, mut rm) = (r, r);
                        rp[x] += h;
                        rm[x] -= h;
                        let fd = (partition_weight_over_switched(scheme, &atoms, home, rp, sw)
                            - partition_weight_over_switched(scheme, &atoms, home, rm, sw))
                            / (2.0 * h);
                        worst = worst.max((fd - dr[x]).abs());
                    }
                }
            }
        }
        eprintln!(
            "switched derivative vs FD: {worst:.2e} (max |dw| on a tapered atom {live_switch:.2e})"
        );
        assert!(
            live_switch > 1e-3,
            "an atom in the taper must carry a derivative"
        );
        assert!(worst < 1e-8, "{worst:e}");
    }

    /// Continuity across the cutoff, the defect this switch removes: an atom
    /// just beyond `D` gives EXACTLY the weight of the list without it, and
    /// just inside it moves the weight by O(ε³) (the hard mask jumps by the
    /// atom's full effect).
    #[test]
    fn crossing_the_cutoff_is_continuous() {
        let (mut atoms, r) = switch_cluster();
        let sw = NeighbourSwitch {
            cutoff: 3.0,
            width: 1.5,
        };
        // Keep only atoms fully present, then add one that we slide across D.
        atoms.retain(|a| dist(a.xyz, r) <= sw.cutoff - sw.width);
        let dir = [0.6, -0.48, 0.64];
        let at = |d: f64| NeighbourAtom {
            xyz: [r[0] + d * dir[0], r[1] + d * dir[1], r[2] + d * dir[2]],
            z: 1,
        };
        for scheme in [PartitionScheme::Ssf, PartitionScheme::Becke] {
            let base = partition_weight_over_switched(scheme, &atoms, 0, r, sw);
            let mut with = atoms.clone();
            with.push(at(sw.cutoff + 1e-9));
            assert_eq!(
                partition_weight_over_switched(scheme, &with, 0, r, sw).to_bits(),
                base.to_bits()
            );
            let eps = 1e-3;
            with.pop();
            with.push(at(sw.cutoff - eps));
            let w_in = partition_weight_over_switched(scheme, &with, 0, r, sw);
            assert!(
                (w_in - base).abs() < 1e-7,
                "{scheme:?}: {:e}",
                (w_in - base).abs()
            );
            // The hard mask: the same atom just inside changes w by its full effect.
            let hard = partition_weight_over(scheme, &with, 0, r);
            let hard_base = partition_weight_over(scheme, &atoms, 0, r);
            eprintln!(
                "{scheme:?}: hard-mask jump {:.2e}, switched change at D - 1e-3: {:.2e}",
                (hard - hard_base).abs(),
                (w_in - base).abs()
            );
            if scheme == PartitionScheme::Becke {
                // Measured 9.3e-8: the hard mask really jumps here.
                assert!((hard - hard_base).abs() > 1e-8);
            }
        }
    }
    /// Evenly spread points around and far from `mol`, in a fixed order.
    fn probe_points(mol: &Molecule, reach: &[f64]) -> Vec<(usize, [f64; 3])> {
        let mut out = Vec::new();
        let (pts, _) = ferric_quadrature::lebedev::lebedev(110);
        for (home, at) in mol.atoms.iter().enumerate() {
            for &r in reach {
                for p in &pts {
                    let q = [at.x + r * p[0], at.y + r * p[1], at.zpos + r * p[2]];
                    out.push((home, q));
                }
                // On the axes, where Lebedev has points too, plus an exact atom hit.
                out.push((home, [at.x + r, at.y, at.zpos]));
            }
            out.push((home, [at.x, at.y, at.zpos]));
        }
        out
    }

    fn assert_table_matches_reference(mol: &Molecule, reach: &[f64]) -> (usize, usize) {
        let table = BeckeTable::new(mol);
        let mut scratch = table.scratch();
        let (mut zero_cells, mut pts) = (0, 0);
        for (home, q) in probe_points(mol, reach) {
            let reference = becke_weights_all(mol, q);
            for (h, w) in reference.iter().enumerate() {
                let got = table.weight(q, h, &mut scratch);
                assert_eq!(
                    got.to_bits(),
                    w.to_bits(),
                    "atom {h} at {q:?} near {home}: {got:e} vs {w:e}"
                );
                zero_cells += usize::from(*w == 0.0);
            }
            pts += 1;
        }
        (zero_cells, pts)
    }

    fn chain(n: usize, sym: &str, spacing: f64, bent: bool) -> Molecule {
        let mut s = format!("{n}\nchain\n");
        for i in 0..n {
            let y = if bent && i % 2 == 1 { 0.63 } else { 0.0 };
            s.push_str(&format!("{sym} {:.6} {y} 0.1\n", i as f64 * spacing));
        }
        Molecule::parse_xyz(&s, 0, if n.is_multiple_of(2) { 1 } else { 2 }).unwrap()
    }

    /// The table with its exact-zero stop must return the reference bits, sign of
    /// zero included, and the stop must actually be reached: a long chain drives
    /// far cells to exactly zero.
    #[test]
    fn table_weight_has_the_bits_of_becke_weights_all() {
        let reach = [0.001, 0.3, 1.0, 2.5, 7.0, 40.0, 1e4];
        let long = chain(24, "C", 1.54, true);
        let (zeros, _) = assert_table_matches_reference(&long, &reach);
        assert!(
            zeros > 1000,
            "the exact-zero stop was not exercised: {zeros}"
        );
        // Unequal radii (a_corr at its clamp), a collinear molecule (μ reaches ±1
        // up to rounding), one atom, and two coincident atoms (a skipped pair).
        let mixed = Molecule::parse_xyz(
            "5\nmixed\nH 0 0 0\nK 3 0 0\nF 0 2 0\nBr 0 0 4\nH 1 1 1\n",
            0,
            2,
        )
        .unwrap();
        assert_table_matches_reference(&mixed, &reach);
        assert_table_matches_reference(&chain(9, "H", 0.74, false), &reach);
        let one = Molecule::parse_xyz("1\nne\nNe 0 0 0\n", 0, 1).unwrap();
        assert_table_matches_reference(&one, &reach);
        let same = Molecule::parse_xyz("3\nsame\nH 0 0 0\nH 0 0 0\nH 0 0 1\n", 0, 2).unwrap();
        assert_table_matches_reference(&same, &reach);
        // A water chain: heteroatomic pairs (unequal radii, a_corr != 0) on the
        // nearest-atom prescreen, and an H as the nearest atom of many points.
        let mut s = String::from("36\nwater chain\n");
        for i in 0..12 {
            let x = i as f64 * 2.85;
            s.push_str(&format!(
                "O {x} 0 0\nH {} 0 0\nH {} 0.926627 0\n",
                x + 0.9572,
                x - 0.239987
            ));
        }
        let water = Molecule::parse_xyz(&s, 0, 1).unwrap();
        let (zeros, _) = assert_table_matches_reference(&water, &reach);
        assert!(zeros > 1000, "the prescreen was not exercised: {zeros}");
    }

    /// A water chain: heteroatomic pairs (unequal radii, a_corr != 0) on the
    /// nearest-atom prescreen of [`BeckeTable::cells`], and an H as the nearest
    /// atom of many points.
    #[test]
    fn table_weight_keeps_the_bits_on_a_water_chain() {
        let reach = [0.001, 0.3, 1.0, 2.5, 7.0, 40.0, 1e4];
        let mut s = String::from("36\nwater chain\n");
        for i in 0..12 {
            let x = i as f64 * 2.85;
            s.push_str(&format!(
                "O {x} 0 0\nH {} 0 0\nH {} 0.926627 0\n",
                x + 0.9572,
                x - 0.239987
            ));
        }
        let water = Molecule::parse_xyz(&s, 0, 1).unwrap();
        let (zeros, _) = assert_table_matches_reference(&water, &reach);
        assert!(zeros > 1000, "the prescreen was not exercised: {zeros}");
    }

    /// Atoms nearly on top of each other seen from far away leave the domain of
    /// the argument on [`BeckeTable`]: rounding pushes |μ| far past 1 and a factor
    /// can go negative. The guard must then run every factor, so the sign of a
    /// zero still matches the reference.
    #[test]
    fn table_weight_keeps_the_sign_of_zero_outside_the_stop_domain() {
        // At x near 2^29 the spacing of doubles is 2^-23. The two near atoms sit
        // either side of half of that, 1.2e-12 apart, so r - R rounds apart by a whole
        // spacing: |μ| is about 1e5. Beyond the atom at 60 the last cell first meets
        // that atom (μ = 1, an exact zero), then its neighbour (μ < 0, a negative
        // factor), which makes the cell -0.0.
        let half = 2.0_f64.powi(-24);
        let mol = Molecule {
            atoms: vec![
                atom(6, "C", [60.0, 0.0, 0.0]),
                atom(6, "C", [half - 6e-13, 0.0, 0.0]),
                atom(6, "C", [half + 6e-13, 0.0, 0.0]),
            ],
            charge: 0,
            multiplicity: 1,
        };
        let table = BeckeTable::new(&mol);
        let mut scratch = table.scratch();
        let (mut negative_zero, mut checked) = (0usize, 0usize);
        for k in 0..2000u32 {
            let q = [
                2.0_f64.powi(29) + f64::from(k) * 2.0_f64.powi(-20),
                0.0,
                0.0,
            ];
            let reference = becke_weights_all(&mol, q);
            for (h, w) in reference.iter().enumerate() {
                assert_eq!(table.weight(q, h, &mut scratch).to_bits(), w.to_bits());
                negative_zero += usize::from(w.to_bits() == (-0.0f64).to_bits());
                checked += 1;
            }
        }
        assert!(
            negative_zero > 0,
            "no -0.0 in {checked} weights, so this test cannot see the guard"
        );
    }

    /// The stop is allowed exactly below `2^30 * R_min`, for a point just inside and
    /// just outside, with `R_min` the smallest pair a cell does not skip. The bits at
    /// this boundary cannot show a wrong ratio, because rounding only reaches a
    /// negative factor at far larger ratios, so this pins the decision itself.
    #[test]
    fn stop_is_allowed_only_inside_the_guard_ratio() {
        let ratio = 2.0_f64.powi(30);
        let at = |x: f64| [x, 0.0, 0.0];
        let unit = Molecule {
            atoms: vec![atom(6, "C", at(0.0)), atom(6, "C", at(1.0))],
            charge: 0,
            multiplicity: 1,
        };
        let table = BeckeTable::new(&unit);
        let mut rd = vec![0.0; 2];
        assert!(table.distances(at(ratio - 2.0), &mut rd), "just inside");
        assert!(!table.distances(at(ratio + 2.0), &mut rd), "just outside");
        assert!(!table.distances(at(f64::NAN), &mut rd), "a NaN distance");
        for x in [ratio - 2.0, ratio + 2.0] {
            let reference = becke_weights_all(&unit, at(x));
            let mut scratch = table.scratch();
            for (h, w) in reference.iter().enumerate() {
                assert_eq!(table.weight(at(x), h, &mut scratch).to_bits(), w.to_bits());
            }
        }
        // A pair under the 1e-12 skip does not set R_min: it is never divided by.
        let skipped = Molecule {
            atoms: vec![
                atom(6, "C", at(0.0)),
                atom(6, "C", at(5e-13)),
                atom(6, "C", at(3.0)),
            ],
            charge: 0,
            multiplicity: 1,
        };
        let table = BeckeTable::new(&skipped);
        let mut rd = vec![0.0; 3];
        assert!(
            table.distances(at(2.0 * ratio), &mut rd),
            "R_min is about 3"
        );
        assert!(
            !table.distances(at(4.0 * ratio), &mut rd),
            "R_min is about 3"
        );
    }

    /// The gradient twin of `stop_is_allowed_only_inside_the_guard_ratio`:
    /// `home_weight_grad` screens exactly below `2^30 * R_min` and falls back to
    /// the unscreened algorithm just above it and for a NaN point, through the
    /// same decision as the weight (`distances_with`), with the reference bits on
    /// both sides.
    #[test]
    fn grad_screen_is_used_only_inside_the_guard_ratio() {
        let ratio = 2.0_f64.powi(30);
        let at = |x: f64| [x, 0.0, 0.0];
        let unit = Molecule {
            atoms: vec![atom(6, "C", at(0.0)), atom(6, "C", at(1.0))],
            charge: 0,
            multiplicity: 1,
        };
        let skipped = Molecule {
            atoms: vec![
                atom(6, "C", at(0.0)),
                atom(6, "C", at(5e-13)),
                atom(6, "C", at(3.0)),
            ],
            charge: 0,
            multiplicity: 1,
        };
        // (molecule, a point just inside, one just outside): R_min is 1, then about 3
        // (the pair under the 1e-12 skip does not set it).
        let cases = [
            (&unit, ratio - 2.0, ratio + 2.0),
            (&skipped, 2.0 * ratio, 4.0 * ratio),
        ];
        for (mol, inside, outside) in cases {
            let n = mol.atoms.len();
            let table = BeckeTable::new_for_grad(mol);
            let mut s = table.grad_scratch();
            let mut out = vec![[0.0; 3]; n];
            for (x, far) in [(inside, false), (outside, true)] {
                let (_, dw) = becke_weights_and_grad(mol, at(x));
                for home in 0..n {
                    table.home_weight_grad(at(x), home, &mut s, &mut out);
                    assert_eq!(s.fell_back, far, "x = {x:e}");
                    for c in 0..n {
                        for k in 0..3 {
                            assert_eq!(out[c][k].to_bits(), dw[home][c][k].to_bits());
                        }
                    }
                }
            }
            table.home_weight_grad(at(f64::NAN), 0, &mut s, &mut out);
            assert!(s.fell_back, "a NaN point takes the unscreened path");
        }
    }

    /// `f` as the code evaluates it stays at or below 1 where the argument on
    /// [`BeckeTable`] says it does, on the scales where the rounding could matter.
    #[test]
    fn smoothing_never_exceeds_one_in_its_domain() {
        for e in 1..60 {
            let w = 2.0_f64.powi(-e);
            for k in 0..200_000u64 {
                // A fixed low-discrepancy walk through (0, w).
                let d =
                    w * ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 11) as f64) * 2.0_f64.powi(-53);
                for x in [1.0 - d, 1.0 + d * 2.0_f64.powi(-18)] {
                    assert!(becke_smoothing(x, 1) <= 1.0, "f({x:e}) exceeds 1");
                    assert!(becke_smoothing(-x, 1) >= -1.0, "f({:e}) below -1", -x);
                    assert!(becke_smoothing(x, 3) <= 1.0, "f3({x:e}) exceeds 1");
                }
            }
        }
    }

    /// A compact 3-D cluster: `(H2O)_{nx·ny·nz}` on a 2.9 Å cubic lattice, each
    /// water turned by its own angle.
    pub(crate) fn water_cluster(nx: u32, ny: u32, nz: u32) -> Molecule {
        let mut s = format!("{}\nwater cluster\n", 3 * nx * ny * nz);
        let mut i = 0.0_f64;
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let o = [2.9 * f64::from(x), 2.9 * f64::from(y), 2.9 * f64::from(z)];
                    let (sa, ca) = (1.3 * i).sin_cos();
                    let (sb, cb) = (0.7 * i).sin_cos();
                    s.push_str(&format!("O {} {} {}\n", o[0], o[1], o[2]));
                    for sign in [1.0, -1.0] {
                        // (0, ±0.755, -0.589) turned about x by b, then about z by a.
                        let (hy, hz) = (
                            sign * 0.755 * cb + 0.589 * sb,
                            sign * 0.755 * sb - 0.589 * cb,
                        );
                        let (hx, hy) = (-hy * sa, hy * ca);
                        s.push_str(&format!("H {} {} {}\n", o[0] + hx, o[1] + hy, o[2] + hz));
                    }
                    i += 1.0;
                }
            }
        }
        Molecule::parse_xyz(&s, 0, 1).unwrap()
    }

    /// The exact-zero cell screen of `home_weight_grad` returns the bits of the
    /// unscreened algorithm and of `becke_weights_and_grad`, on an elongated
    /// molecule (C16H34, where most cells are zero) and a compact one (a water
    /// cluster, where fewer are), and the screen really fires on both. The reach
    /// covers the grid's radial range, a point on a nucleus, and points past the
    /// screening domain (which take the unscreened path). The test-only
    /// observables pin which path ran: the screen at every in-domain point, the
    /// fallback at every far one, so a kernel that always took either path fails.
    #[test]
    fn screened_home_weight_grad_is_the_unscreened_one_bit_for_bit() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/molecules");
        let alkane = Molecule::load_xyz(root.join("alkane_16.xyz").to_str().unwrap()).unwrap();
        let reach = [0.0, 0.05, 0.4, 1.3, 3.0, 7.0, 15.0, 1e4, 1e11];
        for (name, mol, min_zero_frac) in [
            ("alkane", alkane, 0.3),
            ("cluster", water_cluster(3, 3, 3), 0.02),
        ] {
            let n = mol.atoms.len();
            let table = BeckeTable::new_for_grad(&mol);
            let (mut s, mut d) = (table.grad_scratch(), table.grad_scratch());
            let (mut out, mut reference) = (vec![[0.0; 3]; n], vec![[0.0; 3]; n]);
            let (pts, _) = ferric_quadrature::lebedev::lebedev(14);
            let (mut skipped, mut cells, mut checked) = (0usize, 0usize, 0usize);
            let (mut screened_pts, mut far_pts) = (0usize, 0usize);
            for (home, at) in mol.atoms.iter().enumerate() {
                for (ir, &rr) in reach.iter().enumerate() {
                    for (ip, p) in pts.iter().enumerate() {
                        let q = [at.x + rr * p[0], at.y + rr * p[1], at.zpos + rr * p[2]];
                        for h in [home, (home + 7 * ip + 3 * ir) % n] {
                            table.home_weight_grad(q, h, &mut s, &mut out);
                            // 1e11 is past 2^30 R_min (R_min about 2 Bohr); 1e4 is not.
                            let far = rr > 1e9;
                            assert_eq!(s.fell_back, far, "{name}: path at {q:?}");
                            if far {
                                assert_eq!(s.skipped, 0);
                                far_pts += 1;
                            } else {
                                assert_eq!(
                                    s.skipped,
                                    s.p_cell.iter().filter(|&&p| p == 0.0).count(),
                                    "{name}: every zero cell is skipped at {q:?}"
                                );
                                skipped += s.skipped;
                                cells += n;
                                screened_pts += usize::from(s.skipped > 0);
                            }
                            table.home_weight_grad_unscreened(q, h, &mut d, &mut reference);
                            for c in 0..n {
                                for k in 0..3 {
                                    assert_eq!(
                                        out[c][k].to_bits(),
                                        reference[c][k].to_bits(),
                                        "{name}: home {h} at {q:?}, atom {c} axis {k}"
                                    );
                                }
                            }
                            checked += 1;
                        }
                        // The independent per-point function too, on a sample.
                        if ip % 5 == 0 {
                            let (_, dw) = becke_weights_and_grad(&mol, q);
                            table.home_weight_grad(q, home, &mut s, &mut out);
                            for c in 0..n {
                                for k in 0..3 {
                                    assert_eq!(out[c][k].to_bits(), dw[home][c][k].to_bits());
                                }
                            }
                        }
                    }
                }
            }
            let frac = skipped as f64 / cells as f64;
            assert!(
                frac > min_zero_frac,
                "{name}: only {skipped} of {cells} cells were skipped, the screen is not exercised"
            );
            assert!(
                screened_pts > 0 && far_pts > 0,
                "{name}: both paths must run"
            );
            assert!(checked > 1000);
        }
    }

    /// Timing, not a check: `home_weight_grad` (screened) against
    /// `home_weight_grad_unscreened` (the reference algorithm the screen
    /// replaced) on every 4th point of the production KS grid of the 98-atom
    /// alkane C32H66 and of a compact `(H2O)36` cluster (108 atoms), one thread,
    /// best of three alternating passes, with the fraction of exactly-zero cells.
    /// `cargo test -p ferric-dft --lib --release -- --ignored --nocapture
    /// time_screened_home_weight_grad`.
    #[test]
    #[ignore = "timing harness, run by hand"]
    fn time_screened_home_weight_grad() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/molecules");
        let alkane = Molecule::load_xyz(root.join("alkane_32.xyz").to_str().unwrap()).unwrap();
        for (name, mol) in [("C32H66", alkane), ("(H2O)36", water_cluster(4, 3, 3))] {
            let n = mol.atoms.len();
            let cfg = crate::grid::AtomicGridConfig::production();
            let pts: Vec<_> = crate::grid::atomic_quadrature_points(&mol, &cfg)
                .into_iter()
                .step_by(4)
                .collect();
            let table = BeckeTable::new_for_grad(&mol);
            let mut s = table.grad_scratch();
            let mut out = vec![[0.0; 3]; n];
            let (mut zero, mut home_zero) = (0usize, 0usize);
            for &(home, q, _) in &pts {
                table.home_weight_grad(q, home, &mut s, &mut out);
                zero += s.p_cell.iter().filter(|&&p| p == 0.0).count();
                home_zero += usize::from(s.p_cell[home] == 0.0);
            }
            let (mut best_s, mut best_u) = (f64::INFINITY, f64::INFINITY);
            let mut sink = 0.0;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                for &(home, q, _) in &pts {
                    table.home_weight_grad(q, home, &mut s, &mut out);
                    sink += out[home][0];
                }
                best_s = best_s.min(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                for &(home, q, _) in &pts {
                    table.home_weight_grad_unscreened(q, home, &mut s, &mut out);
                    sink += out[home][0];
                }
                best_u = best_u.min(t.elapsed().as_secs_f64());
            }
            println!(
                "{name}: {n} atoms, {} points timed; zero cells {:.1}%, zero home cells {:.2}%; \
                 unscreened {best_u:.2} s, screened {best_s:.2} s, x{:.2} ({sink:e})",
                pts.len(),
                100.0 * zero as f64 / (pts.len() * n) as f64,
                100.0 * home_zero as f64 / pts.len() as f64,
                best_u / best_s,
            );
        }
    }

    /// Count, not a check (B6 step 0): on the production KS grid, how many
    /// staged points a "home cell first" pass could drop before forming the
    /// other cells, and the share of pair evaluations that would save. A point
    /// is provably cut when its home cell is exactly zero (inside the domain of
    /// [`BeckeTable`]) or `scale * P_home < cut * P_X / 2` for `X` the nearest
    /// other atom (`w <= P_home / P_X` up to rounding). `cargo test -p
    /// ferric-dft --lib --release -- --ignored --nocapture count_home_first_skips`.
    #[test]
    #[ignore = "correctness: asserts the home-first Becke skip count and weights are exact (wrong == 0); was: count harness, run by hand"]
    fn count_home_first_skips() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/molecules");
        let load = |f: &str| Molecule::load_xyz(root.join(f).to_str().unwrap()).unwrap();
        let cut = crate::grid::DEFAULT_WEIGHT_CUT;
        for (name, mol) in [
            ("C12H26", load("alkane_12.xyz")),
            ("C32H66", load("alkane_32.xyz")),
            ("(H2O)12", water_cluster(3, 2, 2)),
            ("(H2O)36", water_cluster(4, 3, 3)),
            ("sulfamethoxazole", load("sulfamethoxazole.xyz")),
        ] {
            let n = mol.atoms.len();
            let cfg = crate::grid::AtomicGridConfig::production();
            let pre = crate::grid::uncut_quadrature_points(&mol, &cfg);
            let table = BeckeTable::new_for_grad(&mol);
            let mut sc = table.scratch();
            let (mut anti, mut pairs) = (0usize, 0usize);
            for a in 0..n {
                for b in a + 1..n {
                    pairs += 1;
                    anti += usize::from(table.a_corr[b * n + a] == -table.a_corr[a * n + b]);
                }
            }
            let (mut mu_same, mut mu_all) = (0usize, 0usize);
            // Pair evaluations of one cell, as `cells` runs it.
            let cell = |a: usize, rd: &[f64], may_stop: bool| -> (f64, usize) {
                let (rab, ac) = (
                    &table.r_ab[a * n..a * n + n],
                    &table.a_corr[a * n..a * n + n],
                );
                let (mut p, mut k) = (1.0_f64, 0usize);
                for b in 0..n {
                    if a == b || rab[b] < 1e-12 {
                        continue;
                    }
                    let mu = (rd[a] - rd[b]) / rab[b];
                    let nu = mu + ac[b] * (1.0 - mu * mu);
                    p *= 0.5 * (1.0 - becke_smoothing(nu, 3));
                    k += 1;
                    if may_stop && p == 0.0 {
                        break;
                    }
                }
                (p, k)
            };
            let mut rd = vec![0.0; n];
            let (mut dropped, mut home_zero, mut provable, mut wrong) =
                (0usize, 0usize, 0usize, 0usize);
            let (mut pairs_full, mut pairs_b6) = (0usize, 0usize);
            for &(home, q, scale) in &pre {
                let may_stop = table.distances(q, &mut rd);
                let mut full = 0usize;
                let mut pc = vec![0.0; n];
                for a in 0..n {
                    let (p, k) = cell(a, &rd, may_stop);
                    pc[a] = p;
                    full += k;
                }
                let w = scale * table.weight(q, home, &mut sc);
                let is_dropped = !(w.is_nan() || w.abs() >= cut);
                dropped += usize::from(is_dropped);
                pairs_full += full;
                let x = (0..n)
                    .filter(|&b| b != home)
                    .min_by(|&i, &j| rd[i].total_cmp(&rd[j]))
                    .unwrap_or(home);
                let (ph, kh) = cell(home, &rd, may_stop);
                let (px, kx) = cell(x, &rd, may_stop);
                assert_eq!(ph.to_bits(), pc[home].to_bits());
                let skip = may_stop && (ph == 0.0 || scale * ph < 0.5 * cut * px);
                if skip {
                    provable += 1;
                    home_zero += usize::from(ph == 0.0);
                    wrong += usize::from(!is_dropped);
                    pairs_b6 += kh + if ph == 0.0 { 0 } else { kx };
                } else {
                    pairs_b6 += full;
                }
                if !is_dropped {
                    for a in 0..n {
                        for b in 0..n {
                            if a == b || table.r_ab[a * n + b] < 1e-12 {
                                continue;
                            }
                            let d = rd[a] - rd[b];
                            mu_all += 1;
                            mu_same += usize::from(
                                (d / table.r_ab[a * n + b]).to_bits()
                                    == (d * table.inv_r_ab[a * n + b]).to_bits(),
                            );
                        }
                    }
                }
            }
            println!(
                "{name}: antisymmetric a_corr pairs {anti}/{pairs}; kept-point pairs with \
                 (ra-rb)/R == (ra-rb)*(1/R): {:.1}%",
                100.0 * mu_same as f64 / mu_all.max(1) as f64
            );
            let npre = pre.len();
            println!(
                "{name}: {n} atoms, {npre} staged pts; cut by reference {dropped} ({:.1}%); \
                 home-first skippable {provable} ({:.1}%, of which P_home==0 {home_zero}); \
                 unsound {wrong}; pair evals full {pairs_full} -> {pairs_b6} ({:.1}% saved)",
                100.0 * dropped as f64 / npre as f64,
                100.0 * provable as f64 / npre as f64,
                100.0 * (1.0 - pairs_b6 as f64 / pairs_full as f64),
            );
            assert_eq!(wrong, 0);
        }
    }
}
