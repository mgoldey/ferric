//! The smooth forms of the locality maps. A map that keeps or drops a whole
//! piece makes the energy step as the atoms move; here the piece fades out over
//! a window at a fixed ratio of the map's key, by the one switch function of
//! [`crate::cutoff`]. Derivation: `book/src/13-local-mp2/07-smooth-cutoff.md`.
use super::*;
use crate::cutoff::{smoothstep, Switch};
use std::borrow::Cow;

/// An atom's part of an orbital is whole from [`DirectConfig::ao_tail`] on and
/// gone at that over this.
pub const AO_TAIL_SWITCH: f64 = 3.0;
/// A shell triple is whole from [`DirectConfig::schwarz_skip`] on and gone at
/// that over this.
pub const SCHWARZ_SKIP_SWITCH: f64 = 2.0;
/// A virtual is whole up to [`DirectConfig::virt_radius_bohr`] and gone from that
/// radius over this fraction on.
pub const VIRT_RADIUS_SWITCH: f64 = 0.9;

impl DirectConfig {
    /// These maps under the amplitude cutoff `cut`: a sharp mask
    /// (`switch_ratio = 1`) has sharp maps.
    pub fn under(&self, cut: Cutoff) -> Self {
        Self {
            smooth_maps: self.smooth_maps && cut.ratio > 1.0,
            ..self.clone()
        }
    }

    /// The switch of a map with threshold `key`, `None` where the map is sharp or
    /// off. It lies below the threshold, and the smooth size of a piece is never
    /// below its sharp one, so every piece the sharp map keeps is whole.
    fn window(&self, key: f64, ratio: f64) -> Option<Switch> {
        let at = key / ratio;
        (self.smooth_maps && key > 0.0).then_some(Switch { at, ratio })
    }

    /// The switch of the shell-triple cut.
    pub(super) fn skip_window(&self) -> Option<Switch> {
        self.window(self.schwarz_skip, SCHWARZ_SKIP_SWITCH)
    }

    /// The bound below which a shell triple is not evaluated.
    pub(super) fn skip_floor(&self) -> f64 {
        self.skip_window().map_or(self.schwarz_skip, |cut| cut.at)
    }

    /// The distance from an occupied from which on a virtual has no part in its
    /// domain: `R/0.9` ([`VIRT_RADIUS_SWITCH`]) for the virtual radius `R`, `R`
    /// where the map is sharp. `None` keeps every virtual.
    pub(super) fn virt_extent(&self) -> Option<f64> {
        let near = self.virt_radius_bohr?;
        Some(match self.smooth_maps {
            true => near / VIRT_RADIUS_SWITCH,
            false => near,
        })
    }

    /// `s_ia` of every occupied and virtual: 1 up to the virtual radius `R`
    /// between their centroids, 0 from [`Self::virt_extent`] on, and
    /// `s((R/0.9 − r)/(R/0.9 − R))` between. `None` where the map is sharp or
    /// off. The window lies outside `R`: every element the sharp map keeps is
    /// whole, so the energy is not further from the exact one.
    pub(super) fn virt_reach(&self, spaces: &LocalizedSpaces) -> Option<Array2<f64>> {
        let near = self.virt_radius_bohr.filter(|_| self.smooth_maps)?;
        let far = self.virt_extent()?;
        let width = far - near;
        let occ = rows_as_points(spaces.occ_centers.view());
        let vir = rows_as_points(spaces.virt_centers.view());
        Some(Array2::from_shape_fn((occ.len(), vir.len()), |(i, a)| {
            smoothstep((far - dist2(occ[i], vir[a]).sqrt()) / width)
        }))
    }
}

/// The factor of each candidate virtual of pair `(i, j)`,
/// `h_a = 1 − (1 − s_ia)(1 − s_ja)`: whole where it is whole for either occupied.
pub(super) fn pair_reach(
    s: Option<&Array2<f64>>,
    (i, j): (usize, usize),
    cand: &[usize],
) -> Vec<f64> {
    let h = |s: &Array2<f64>, a: usize| match (s[(i, a)], s[(j, a)]) {
        (x, y) if x == 1.0 || y == 1.0 => 1.0,
        (x, y) => 1.0 - (1.0 - x) * (1.0 - y),
    };
    s.map_or(Vec::new(), |s| cand.iter().map(|&a| h(s, a)).collect())
}

/// The elements `r ≤ c` of a pair of `n` candidates that can have a level shift:
/// all under a smooth amplitude cutoff, else those with a virtual that the factors
/// `reach` ([`pair_reach`]) do not leave whole.
pub(super) fn n_shifts(cut: Cutoff, n: usize, reach: &[f64]) -> usize {
    let whole = match cut.is_smooth() {
        true => 0,
        false => n - reach.iter().filter(|&&h| h < 1.0).count(),
    };
    (n * (n + 1) - whole * (whole + 1)) / 2
}

impl BatchCtx<'_> {
    /// What the integrals of aux shell `sp` with the shell pair `pr` are
    /// multiplied by: the switch of the triple's bound, 1 for a sharp cut.
    pub(super) fn triple_weight(&self, sp: usize, pr: &NeedPair) -> f64 {
        match (self.skip_window, self.qpair) {
            (Some(cut), Some((q, qp))) => cut.weight(qp[sp] * q[(pr.ua, pr.ub)]),
            _ => 1.0,
        }
    }
}

/// The factors of a triple's bound that a smooth cut reads, `(Q(μν) w(μν), q_P)`
/// as in [`schwarz_triple_factors`], from sums where that one takes the largest
/// element: `Q² = Σ (μν|μν)` and `q_P² = Σ (P|P)` over the functions, and
///
/// `w² = 1 + (rᵒ_μ rᵛ_ν + rᵛ_μ rᵒ_ν)²`,
///
/// `rᵒ`, `rᵛ` the root of the sum of `C²` over the functions of the shell and
/// all occupied or virtual orbitals. Each is at least the sharp factor, so the
/// product is a bound too, and none has a kink or sees a mixing of the functions
/// of a shell, of the occupieds or of the virtuals.
pub(super) fn smooth_triple_factors(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    (c_occ, c_vir): (&Array2<f64>, &Array2<f64>),
    schwarz_skip: f64,
) -> Result<(Array2<f64>, Vec<f64>), FerricError> {
    use ferric_integrals::schwarz::{BoundFlavor, ShellBounds};
    let bounds = ShellBounds::compute(op, obs, BoundFlavor::Trace)
        .map_err(|e| no_schwarz_bounds(op, schwarz_skip, e))?;
    let (mut q, _) = bounds.into_parts();
    let (dims, offs) = (obs.shell_dims(), obs.shell_offsets());
    let norms = |c: &Array2<f64>| -> Vec<f64> {
        let rows = |sh: usize| c.slice(s![offs[sh]..offs[sh] + dims[sh], ..]);
        let norm = |sh: usize| rows(sh).iter().map(|x| x * x).sum::<f64>().sqrt();
        (0..obs.nshells()).map(norm).collect()
    };
    let (ro, rv) = (norms(c_occ), norms(c_vir));
    for ((a, b), q) in q.indexed_iter_mut() {
        *q *= 1.0f64.hypot(ro[a] * rv[b] + ro[b] * rv[a]);
    }
    Ok((q, ShellBounds::aux(op, dfbs, BoundFlavor::Trace)?))
}

/// Orbital coefficients as the integral passes read them, and per column the
/// shells they are read on.
pub(super) type OnShells<'a> = (Cow<'a, Array2<f64>>, Vec<Vec<usize>>);

/// The columns of `c` without their small parts.
///
/// Smooth: the part of a column on one ATOM is multiplied by the switch of its
/// norm `√(Σ_{μ on the atom} C_μ²)` over `[ao_tail / 3, ao_tail]`. That norm does
/// not change when the atom's functions turn or mix, so the weight does not
/// depend on the orientation or on the order of its shells.
///
/// Sharp: a shell is read iff its largest `|C|` is at least `ao_tail`.
pub(super) fn without_tails<'a>(
    obs: &PreparedBasis,
    c: &'a Array2<f64>,
    dcfg: &DirectConfig,
) -> OnShells<'a> {
    let Some(cut) = dcfg.window(dcfg.ao_tail, AO_TAIL_SWITCH) else {
        let of = |x| supp_shells(obs, x, dcfg.ao_tail);
        return (Cow::Borrowed(c), c.columns().into_iter().map(of).collect());
    };
    let (dims, offs, atom) = (obs.shell_dims(), obs.shell_offsets(), obs.shell_to_atom());
    let n_atoms = atom.iter().max().map_or(0, |&a| a + 1);
    let mut out = c.clone();
    let mut supp = Vec::with_capacity(c.ncols());
    for mut col in out.columns_mut() {
        let funcs = |sh: usize| offs[sh]..offs[sh] + dims[sh];
        let mut norm2 = vec![0.0f64; n_atoms];
        for (sh, &a) in atom.iter().enumerate() {
            norm2[a] += funcs(sh).map(|f| col[f] * col[f]).sum::<f64>();
        }
        let w: Vec<f64> = norm2.iter().map(|n| cut.weight(n.sqrt())).collect();
        for (sh, &a) in atom.iter().enumerate() {
            funcs(sh).for_each(|f| col[f] *= w[a]);
        }
        supp.push((0..atom.len()).filter(|&sh| w[atom[sh]] > 0.0).collect());
    }
    (Cow::Owned(out), supp)
}
