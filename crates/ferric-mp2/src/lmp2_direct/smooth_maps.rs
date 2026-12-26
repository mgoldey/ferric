//! The smooth forms of the locality maps. A map that keeps or drops a whole
//! piece makes the energy step as the atoms move; here the piece fades out over
//! a window at a fixed ratio of the map's key, by the one switch function of
//! [`crate::cutoff`]. Derivation: `book/src/13-local-mp2/07-smooth-cutoff.md`.
use super::*;
use std::borrow::Cow;

/// An atom's part of an orbital is whole from this many
/// [`DirectConfig::ao_tail`] on.
pub const AO_TAIL_SWITCH: f64 = 3.0;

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
