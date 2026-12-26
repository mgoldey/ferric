//! The smooth forms of the locality maps. A map that keeps or drops a whole
//! piece makes the energy step as the atoms move; here the piece fades out over
//! a window at a fixed ratio of the map's key, by the one switch function of
//! [`crate::cutoff`]. Derivation: `book/src/13-local-mp2/07-smooth-cutoff.md`.
use super::*;
use std::borrow::Cow;

/// An atom's part of an orbital is whole from this many
/// [`DirectConfig::ao_tail`] on.
pub const AO_TAIL_SWITCH: f64 = 3.0;
/// A shell triple is whole from this many [`DirectConfig::schwarz_skip`] on.
pub const SCHWARZ_SKIP_SWITCH: f64 = 2.0;

impl DirectConfig {
    /// These maps under the amplitude cutoff `cut`: a sharp mask
    /// (`switch_ratio = 1`) has sharp maps.
    pub fn under(&self, cut: Cutoff) -> Self {
        Self {
            smooth_maps: self.smooth_maps && cut.ratio > 1.0,
            ..self.clone()
        }
    }

    /// The switch of a map with threshold `at`, `None` where the map is sharp or
    /// off.
    fn window(&self, at: f64, ratio: f64) -> Option<Cutoff> {
        (self.smooth_maps && at > 0.0).then_some(Cutoff { eps: at, ratio })
    }

    /// The switch of the shell-triple cut.
    pub(super) fn skip_window(&self) -> Option<Cutoff> {
        self.window(self.schwarz_skip, SCHWARZ_SKIP_SWITCH)
    }
}

impl BatchCtx<'_> {
    /// What the integrals of aux shell `sp` with the shell pair `pr` are
    /// multiplied by: the switch of the triple's bound, 1 for a sharp cut.
    pub(super) fn triple_weight(&self, sp: usize, pr: &NeedPair) -> f64 {
        match (self.skip_window, self.qpair) {
            (Some(cut), Some((q, qp))) => {
                let bound = qp[sp] * q[(pr.ua, pr.ub)];
                cut.weight(bound, bound)
            }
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
    spaces: &LocalizedSpaces,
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
    let (ro, rv) = (norms(&spaces.c_locc), norms(&spaces.c_vloc));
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
/// norm `√(Σ_{μ on the atom} C_μ²)` over `[ao_tail, 3 ao_tail]`. That norm does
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
        let w: Vec<f64> = norm2
            .iter()
            .map(|n| cut.weight(n.sqrt(), n.sqrt()))
            .collect();
        for (sh, &a) in atom.iter().enumerate() {
            funcs(sh).for_each(|f| col[f] *= w[a]);
        }
        supp.push((0..atom.len()).filter(|&sh| w[atom[sh]] > 0.0).collect());
    }
    (Cow::Owned(out), supp)
}
