//! Schwarz-screened AO shell pairs for a compressed RI-J tensor.
//!
//! RI-J stores `B[P, μν] = (P|μν)` for every AO pair, but on a molecule of any
//! size most pairs are numerically zero: two functions on distant atoms barely
//! overlap. Cauchy-Schwarz bounds every element of a pair's row,
//!
//! ```text
//!   |(P|μν)| <= Q_{μν} · Q_P,    Q_{μν} = sqrt((μν|μν)),  Q_P = sqrt((P|P)),
//! ```
//!
//! so a shell pair with `Q[s1, s2] · max_P Q_P <= thresh` has EVERY element of
//! its rows at or below `thresh`, and storing it buys nothing a `thresh`-level
//! calculation can see. Measured on danuglipron (71 atoms, def2-SVP,
//! def2-universal-jkfit, nbf 724, naux 3635): at `thresh = 1e-12`, 56.0% of
//! the 56,616 shell pairs and 52.0% of the 262,450 packed function pairs
//! survive, so the stored tensor drops from 7.63 GB to 3.97 GB.
//!
//! [`PairScreen`] is the kept-pair list and the stored-column layout;
//! [`fill_eri3_pairs`] computes ONLY the kept shell pairs straight into that
//! layout, so the dropped pairs cost neither memory nor integral time.
//!
//! # Error bound on J
//!
//! A dropped pair's Coulomb element is set to zero. Its true value is
//! `J_μν = Σ_P (P|μν) c_P`, so the error is
//!
//! ```text
//!   |J_μν| <= Σ_P |(P|μν)| |c_P| <= Q_{μν} Σ_P Q_P |c_P|
//!          <= thresh · Σ_P |c_P| · Q_P / max_P Q_P,
//! ```
//!
//! which is at most `thresh · Σ_P |c_P|`. Kept pairs are computed exactly as
//! the unscreened build computes them (same engine call), so they carry no
//! screening error; their contribution to `d_P` loses only the dropped pairs'
//! `Σ (P|μν) D_μν`, bounded the same way with `|D_μν|` in place of `|c_P|`.

use crate::basis_bridge::PreparedBasis;
use crate::operator::Operator;
use crate::shell_pairs::{packed_len, PairCut, PairOrder, ShellPairSet, Triangle};
use ferric_core::FerricError;
use ndarray::Array2;

/// `max_P sqrt(|(P|P)|)` over the diagonal of the aux metric `v`, the
/// `q_aux_max` of [`PairScreen::schwarz`]: a left
/// fold from `0.0` in diagonal order with `f64::max` (so NaN entries are
/// ignored and an empty metric gives `0.0`). The `abs` guards a slightly
/// negative rounded diagonal.
pub fn aux_schwarz_max(v: &Array2<f64>) -> f64 {
    v.diag().iter().fold(0.0_f64, |m, &x| m.max(x.abs().sqrt()))
}

/// The AO shell pairs whose RI-J rows survive a Schwarz screen, and the column
/// layout the compressed tensor stores them in.
///
/// Columns are grouped by kept shell pair, in `(s1, s2 <= s1)` row-major
/// order; within a pair they run `(i, j)` row-major with `j <= i` on a diagonal
/// pair. Every column is a function pair `(μ, ν)` with `ν <= μ`, the same
/// triangle the packed tier stores, so a consumer only needs [`Self::cols`].
#[derive(Debug, Clone)]
pub struct PairScreen {
    shell_pairs: ShellPairSet,
    /// First stored column of each kept shell pair; one trailing entry = ncols.
    col_start: Vec<usize>,
    cols: Vec<(u32, u32)>,
    total_pairs: usize,
    total_shell_pairs: usize,
    thresh: f64,
}

impl PairScreen {
    /// Screen `obs`'s shell pairs with the operator's own Schwarz table:
    /// keep `(s1, s2)` iff `Q[s1, s2] · q_aux_max > thresh`, where `q_aux_max`
    /// is `max_P sqrt((P|P))` of the SAME operator's aux metric.
    pub fn schwarz(
        op: Operator,
        obs: &PreparedBasis,
        q_aux_max: f64,
        thresh: f64,
    ) -> Result<Self, FerricError> {
        let q = crate::schwarz::schwarz(op, obs)?;
        Ok(Self::from_shell_bounds(
            &q,
            obs.shell_dims(),
            obs.shell_offsets(),
            q_aux_max,
            thresh,
        ))
    }

    /// The pure part of [`Self::schwarz`]: build the layout from a shell-pair
    /// bound table `q` (`nsh × nsh`), the shell sizes and offsets.
    ///
    /// The keep rule is [`PairCut::above`]`(thresh, [q_aux_max])`: strict
    /// `>`, a NaN product dropped, `thresh <= 0` keeping every pair (DF-J
    /// never builds a screen at `thresh <= 0`).
    pub fn from_shell_bounds(
        q: &Array2<f64>,
        dims: &[usize],
        offs: &[usize],
        q_aux_max: f64,
        thresh: f64,
    ) -> Self {
        let nsh = dims.len();
        let nao = offs.get(nsh).copied().unwrap_or(0);
        let shell_pairs = ShellPairSet::build(
            q.view(),
            &PairCut::above(thresh, &[q_aux_max]),
            Triangle::Lower,
            PairOrder::RowMajor,
        );
        let mut screen = Self {
            shell_pairs: ShellPairSet::all(0, Triangle::Lower),
            col_start: vec![0],
            cols: Vec::new(),
            total_pairs: packed_len(nao),
            total_shell_pairs: packed_len(nsh),
            thresh,
        };
        for (s1, s2) in shell_pairs.iter() {
            screen.push_columns(s1, s2, dims, offs);
        }
        screen.shell_pairs = shell_pairs;
        screen
    }

    fn push_columns(&mut self, s1: usize, s2: usize, dims: &[usize], offs: &[usize]) {
        for i in 0..dims[s1] {
            let jmax = if s1 == s2 { i + 1 } else { dims[s2] };
            for j in 0..jmax {
                self.cols
                    .push(((offs[s1] + i) as u32, (offs[s2] + j) as u32));
            }
        }
        self.col_start.push(self.cols.len());
    }

    /// Stored columns (kept function pairs).
    pub fn ncols(&self) -> usize {
        self.cols.len()
    }
    /// `(μ, ν <= μ)` of every stored column, in storage order.
    pub fn cols(&self) -> &[(u32, u32)] {
        &self.cols
    }
    /// `(μ, ν <= μ)` of every function pair the screen drops, row-major: what
    /// a tensor held unscreened must leave out to give the screened tensor's
    /// J.
    pub fn dropped_cols(&self) -> Vec<(u32, u32)> {
        let packed = |mu: usize, nu: usize| mu * (mu + 1) / 2 + nu;
        let mut kept = vec![false; self.total_pairs];
        for &(mu, nu) in &self.cols {
            kept[packed(mu as usize, nu as usize)] = true;
        }
        let mut out = Vec::with_capacity(self.total_pairs - self.cols.len());
        let (mut mu, mut nu) = (0u32, 0u32);
        for k in kept {
            if !k {
                out.push((mu, nu));
            }
            (mu, nu) = if nu == mu { (mu + 1, 0) } else { (mu, nu + 1) };
        }
        out
    }
    /// Function pairs of the full packed triangle, `nao(nao+1)/2`.
    pub fn total_pairs(&self) -> usize {
        self.total_pairs
    }
    /// Kept and total shell pairs.
    pub fn shell_pair_counts(&self) -> (usize, usize) {
        (self.shell_pairs.len(), self.total_shell_pairs)
    }
    /// The screening threshold this layout was built with.
    pub fn thresh(&self) -> f64 {
        self.thresh
    }
}

/// Fill `out` (`(p1 - p0, screen.ncols())`) with `(P|μν)` for aux rows
/// `[p0, p1)` and the kept pairs only.
///
/// Every stored value comes from the same `Engine::compute_eri3` call, with the
/// same engine precision, as `threeindex::eri3_block_screened(.., None)`, so it
/// is BIT-IDENTICAL to the corresponding element of the unscreened tensor.
/// Parallel over aux shells; each writes a disjoint band of rows.
pub fn fill_eri3_pairs(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    (p0, p1): (usize, usize),
    screen: &PairScreen,
    out: &mut Array2<f64>,
) -> Result<(), FerricError> {
    check_band(dfbs, (p0, p1))?;
    check_layout(obs, screen)?;
    let ncols = screen.ncols();
    if out.dim() != (p1 - p0, ncols) {
        return Err(FerricError::General(format!(
            "pair-screened block: out is {:?}, expected ({}, {ncols})",
            out.dim(),
            p1 - p0
        )));
    }
    let rows = out
        .as_slice_mut()
        .ok_or_else(|| FerricError::General("pair-screened block not contiguous".into()))?;
    // `Some` refuses no value.
    fill_eri3_pairs_with(op, (obs, dfbs), (p0, p1), screen, rows, Some).map(|_| ())
}

/// A value [`fill_eri3_pairs_with`]'s `store` refused: global aux row, stored
/// column, and the integral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefusedValue {
    pub row: usize,
    pub col: usize,
    pub value: f64,
}

/// Why the parallel fill stopped: an engine error, or a refused value.
enum FillStop {
    Err(FerricError),
    Refused(RefusedValue),
}

impl From<FerricError> for FillStop {
    fn from(e: FerricError) -> Self {
        FillStop::Err(e)
    }
}

/// [`fill_eri3_pairs`] storing `store(x)` for every integral `x` into `out`
/// (`(p1 - p0) × screen.ncols()`, row-major), the same engine calls in the
/// same order. `store` returning `None` stops the fill and the refused value
/// is returned (`Ok(Some(..))`; with several refusals in flight, which one is
/// unspecified, and the rest of `out` is unspecified). The f32 RI-J tier
/// passes its rounding here, so it is filled without an f64 copy; a row the
/// engine screens stays as `out` held it (zero in every caller).
pub fn fill_eri3_pairs_with<T: Copy + Send + Sync>(
    op: Operator,
    (obs, dfbs): (&PreparedBasis, &PreparedBasis),
    (p0, p1): (usize, usize),
    screen: &PairScreen,
    out: &mut [T],
    store: impl Fn(f64) -> Option<T> + Sync,
) -> Result<Option<RefusedValue>, FerricError> {
    check_band(dfbs, (p0, p1))?;
    check_layout(obs, screen)?;
    let ncols = screen.ncols();
    if out.len() != (p1 - p0) * ncols {
        return Err(FerricError::General(format!(
            "pair-screened block: out holds {} values, expected ({}, {ncols})",
            out.len(),
            p1 - p0
        )));
    }
    let out_ptr = out.as_mut_ptr() as usize;
    let (dims_df, offs_df) = (dfbs.shell_dims(), dfbs.shell_offsets());
    // One pooled engine per rayon worker (never one per rayon split); an
    // engine-construction error surfaces here.
    let filled = crate::threeindex::for_each_eri3_engine(
        (op, obs, dfbs),
        true,
        dfbs.nshells(),
        |eng, empty, sp| -> Result<(), FillStop> {
            let (pbase, np) = (offs_df[sp], dims_df[sp]);
            if pbase + np <= p0 || pbase >= p1 {
                return Ok(());
            }
            // SAFETY: aux shell `sp` owns rows [pbase, pbase+np) ∩ [p0, p1),
            // disjoint from every other shell's, and `out` outlives the loop.
            let base = out_ptr as *mut T;
            for (k, (s1, s2)) in screen.shell_pairs.iter().enumerate() {
                if empty.contains(s1, s2) {
                    continue; // null for every aux shell
                }
                let Some(block) = eng.compute_eri3(obs, dfbs, sp, s1, s2) else {
                    continue; // engine-screened: the row keeps its value, as unscreened
                };
                let (n1, n2) = (obs.shell_dims()[s1], obs.shell_dims()[s2]);
                for p in (pbase.max(p0) - pbase)..(np.min(p1 - pbase)) {
                    let row = unsafe { base.add((pbase + p - p0) * ncols) };
                    let col0 = screen.col_start[k];
                    scatter_pair_row(block, (p, n1, n2), s1 == s2, col0, row, &store).map_err(
                        |(col, value)| {
                            FillStop::Refused(RefusedValue {
                                row: pbase + p,
                                col,
                                value,
                            })
                        },
                    )?;
                }
            }
            Ok(())
        },
    );
    match filled {
        Ok(()) => Ok(None),
        Err(FillStop::Err(e)) => Err(e),
        Err(FillStop::Refused(r)) => Ok(Some(r)),
    }
}

/// Refuse an aux band that is reversed or runs past `dfbs`. Called before any
/// `p1 - p0`, so a bad band is an error, not an underflow panic or silently
/// zero trailing rows.
pub(crate) fn check_band(
    dfbs: &PreparedBasis,
    (p0, p1): (usize, usize),
) -> Result<(), FerricError> {
    if p0 > p1 || p1 > dfbs.nbasis() {
        return Err(FerricError::General(format!(
            "pair-screened block: invalid aux band [{p0}, {p1}) for naux = {}",
            dfbs.nbasis()
        )));
    }
    Ok(())
}

/// Refuse a screen built for a different orbital basis: every kept shell pair
/// must index a shell of `obs` and own exactly as many stored columns as that
/// pair has function pairs. This is what keeps every `scatter_pair_row` write
/// inside its row, since `PairScreen` is public and could be built from other
/// shell dimensions.
fn check_layout(obs: &PreparedBasis, screen: &PairScreen) -> Result<(), FerricError> {
    let dims = obs.shell_dims();
    let width = |s1: usize, s2: usize| -> Option<usize> {
        let (a, b) = (*dims.get(s1)?, *dims.get(s2)?);
        Some(if s1 == s2 { packed_len(a) } else { a * b })
    };
    for (k, (s1, s2)) in screen.shell_pairs.iter().enumerate() {
        let stored = screen.col_start[k + 1] - screen.col_start[k];
        if width(s1, s2) != Some(stored) {
            return Err(FerricError::General(format!(
                "pair-screened block: the screen does not match the orbital basis \
                 (shell pair ({s1}, {s2}) stores {stored} columns)"
            )));
        }
    }
    Ok(())
}

/// Store one aux function's `(n1 × n2)` shell-pair block into its columns
/// starting at `col0` (lower triangle only on a diagonal pair), each value
/// through `store`; `Err((col, value))` at the first value it refuses.
fn scatter_pair_row<T>(
    block: &[f64],
    (p, n1, n2): (usize, usize, usize),
    diagonal: bool,
    col0: usize,
    row: *mut T,
    store: &impl Fn(f64) -> Option<T>,
) -> Result<(), (usize, f64)> {
    let mut c = col0;
    for i in 0..n1 {
        let jmax = if diagonal { i + 1 } else { n2 };
        for j in 0..jmax {
            let x = block[(p * n1 + i) * n2 + j];
            let v = store(x).ok_or((c, x))?;
            // SAFETY: `c` < the pair's col_start[k+1] <= ncols, and `row`
            // points at this aux row's ncols contiguous elements.
            unsafe { *row.add(c) = v };
            c += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The layout is the packed triangle restricted to kept shell pairs: with
    /// nothing dropped it enumerates every `(μ, ν <= μ)` exactly once.
    #[test]
    fn keeping_everything_covers_the_packed_triangle_once() {
        let dims = [1usize, 3, 5, 1];
        let offs = [0usize, 1, 4, 9, 10];
        let q = Array2::from_elem((4, 4), 1.0);
        let s = PairScreen::from_shell_bounds(&q, &dims, &offs, 1.0, 0.0);
        assert_eq!(s.ncols(), s.total_pairs());
        let mut seen = std::collections::BTreeSet::new();
        for &(mu, nu) in s.cols() {
            assert!(nu <= mu);
            assert!(seen.insert((mu, nu)), "({mu},{nu}) stored twice");
        }
        assert_eq!(seen.len(), 10 * 11 / 2);
        assert_eq!(s.shell_pair_counts(), (10, 10));
    }

    /// A pair is kept iff its bound times `q_aux_max` EXCEEDS the threshold
    /// (equal is dropped: every element is then <= thresh).
    #[test]
    fn the_threshold_is_strict() {
        let dims = [2usize, 2];
        let offs = [0usize, 2, 4];
        // Exactly representable: 0.5 * 2.0 == 1.0 == thresh.
        let q = Array2::from_shape_vec((2, 2), vec![4.0, 0.5, 0.5, 4.0]).unwrap();
        let s = PairScreen::from_shell_bounds(&q, &dims, &offs, 2.0, 1.0);
        assert_eq!(
            s.shell_pair_counts(),
            (2, 3),
            "the (1,0) pair is exactly at thresh"
        );
        assert_eq!(s.ncols(), 3 + 3);
        assert!(s.cols().iter().all(|&(mu, nu)| (mu < 2) == (nu < 2)));
    }

    fn water(basis: &str) -> PreparedBasis {
        let mol = ferric_core::mol::Molecule::parse_xyz(
            "3\n\nO 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467\n",
            0,
            1,
        )
        .unwrap();
        PreparedBasis::new(&mol, &ferric_core::basis::bundled(basis).unwrap()).unwrap()
    }

    fn fill_err(
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        band: (usize, usize),
        screen: &PairScreen,
    ) -> String {
        let mut out = Array2::<f64>::zeros((1, screen.ncols()));
        fill_eri3_pairs(Operator::coulomb(), obs, dfbs, band, screen, &mut out)
            .expect_err("must be refused")
            .to_string()
    }

    /// `PairScreen` and `fill_eri3_pairs` are public, so a screen built for a
    /// different orbital basis must be refused before the raw-pointer scatter,
    /// not written past its rows.
    #[test]
    fn a_screen_for_another_basis_is_refused() {
        let (svp, sto, aux) = (
            water("def2-svp"),
            water("sto-3g"),
            water("def2-universal-jkfit"),
        );
        let screen = PairScreen::schwarz(Operator::coulomb(), &svp, 1.0, 0.0).unwrap();
        let msg = fill_err(&sto, &aux, (0, 1), &screen);
        assert!(msg.contains("does not match the orbital basis"), "{msg}");
    }

    /// A reversed band or one past naux is an error, not an underflow panic or
    /// silently zero trailing rows.
    #[test]
    fn an_invalid_aux_band_is_refused() {
        let (obs, aux) = (water("sto-3g"), water("def2-universal-jkfit"));
        let screen = PairScreen::schwarz(Operator::coulomb(), &obs, 1.0, 0.0).unwrap();
        let naux = aux.nbasis();
        for band in [(3, 1), (0, naux + 1)] {
            let msg = fill_err(&obs, &aux, band, &screen);
            assert!(msg.contains("invalid aux band"), "{band:?}: {msg}");
        }
    }
}
