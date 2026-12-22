//! The exact AO integrals `(μν|λσ)` as a row-panelled tensor: row `μ`, column
//! `(ν n + λ) n + σ`.
//!
//! [`AoEriRows`] computes any range of rows from the unique shell quartets
//! that touch it. A quartet's value goes to the same elements whatever the
//! range, so rows computed alone have the bits of the whole tensor
//! ([`dense_ao_eri`]), and [`AoEri`] keeps the tensor in memory, on scratch
//! disk or nowhere with one set of bits.
//!
//! The whole tensor costs one evaluation of each unique quartet. In panels a
//! quartet is evaluated once for every panel its four shells touch, at most
//! four times in all.

use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::engine_pool::EnginePool;
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{placed, PanelStore, Panels, Residency, StoreWant, Tier};
use ndarray::ArrayViewMut2;
use rayon::prelude::*;

/// Plan and trace label of the tensor.
pub const AO_ERI_LABEL: &str = "AO integrals (mn|ls) [m][nls]";

/// libint precision of the quartets.
const PRECISION: f64 = 1e-14;

/// Computes rows of `(μν|λσ)`.
pub struct AoEriRows<'a> {
    prep: &'a PreparedBasis,
    pool: EnginePool,
    /// Canonical shell pairs `(s1 >= s2)`.
    pairs: Vec<(usize, usize)>,
}

/// The shared output of the scatter.
struct RowsPtr(*mut f64);
// SAFETY: tasks write disjoint element sets (each AO element is produced by
// exactly one canonical quartet, owned by exactly one task); no aliasing.
unsafe impl Send for RowsPtr {}
unsafe impl Sync for RowsPtr {}

impl<'a> AoEriRows<'a> {
    /// The integrals of `op` over `prep`. `op` is honored, so attenuated
    /// operators work too.
    pub fn new(prep: &'a PreparedBasis, op: Operator) -> Result<Self, FerricError> {
        let nsh = prep.nshells();
        Ok(Self {
            prep,
            pool: EnginePool::new(op, prep, PRECISION)?,
            pairs: (0..nsh)
                .flat_map(|s1| (0..=s1).map(move |s2| (s1, s2)))
                .collect(),
        })
    }

    /// Rows `μ0 .. μ0 + out.nrows()` into `out` (`nbas³` columns, zeroed: a
    /// quartet libint screens to nothing is left as it is).
    pub fn fill(&self, mu0: usize, mut out: ArrayViewMut2<'_, f64>) -> Result<(), FerricError> {
        let n = self.prep.nbasis();
        let rows = out.nrows();
        if mu0 + rows > n || out.ncols() != n.pow(3) {
            return Err(FerricError::General(format!(
                "AO integral rows {mu0}..{} x {} of an {n}-function basis",
                mu0 + rows,
                out.ncols()
            )));
        }
        let out = out.as_slice_mut().ok_or_else(|| {
            FerricError::General("AO integral rows: the panel is not contiguous".to_string())
        })?;
        let ptr = RowsPtr(out.as_mut_ptr());
        if rows == n {
            self.scatter(&ptr, None);
        } else if rows > 0 {
            self.scatter(&ptr, Some((mu0, mu0 + rows)));
        }
        Ok(())
    }

    /// Evaluate every canonical quartet with a shell in `range` (all of them
    /// for `None`), in parallel over the first pair.
    fn scatter(&self, out: &RowsPtr, range: Option<(usize, usize)>) {
        let (dims, offs) = (self.prep.shell_dims(), self.prep.shell_offsets());
        let in_range = |s: usize| match range {
            None => true,
            Some((lo, hi)) => offs[s] < hi && offs[s] + dims[s] > lo,
        };
        let touching: Vec<usize> = (0..self.pairs.len())
            .filter(|&p| in_range(self.pairs[p].0) || in_range(self.pairs[p].1))
            .collect();
        let touching = &touching;
        self.pairs
            .par_iter()
            .enumerate()
            .for_each(|(p12, &(s1, s2))| {
                self.pool.with(|eng| {
                    let mut one = |p34: usize| {
                        let (s3, s4) = self.pairs[p34];
                        let sh = [s1, s2, s3, s4];
                        match range {
                            // SAFETY (both): the ranges are those `out` was
                            // sized for in `fill`, and this task owns the
                            // quartet's elements.
                            None => unsafe { self.quartet(eng, sh, out, Some) },
                            Some((lo, hi)) => unsafe {
                                self.quartet(eng, sh, out, |m| (m >= lo && m < hi).then(|| m - lo))
                            },
                        }
                    };
                    if in_range(s1) || in_range(s2) {
                        (0..=p12).for_each(&mut one);
                    } else {
                        touching
                            .iter()
                            .copied()
                            .take_while(|&p34| p34 <= p12)
                            .for_each(&mut one);
                    }
                });
            });
    }

    /// Evaluate one quartet and write it to its eight images; `row(μ)` is the
    /// row of `out` that holds `μ`, `None` when no row does.
    ///
    /// # Safety
    ///
    /// Every `row(μ)` is a row of `out` (rows of `nbas³`), and no other task
    /// writes this quartet's elements.
    #[inline(always)]
    unsafe fn quartet(
        &self,
        eng: &mut Engine,
        [s1, s2, s3, s4]: [usize; 4],
        out: &RowsPtr,
        row: impl Fn(usize) -> Option<usize>,
    ) {
        let n = self.prep.nbasis();
        let (dims, offs) = (self.prep.shell_dims(), self.prep.shell_offsets());
        let Some(q) = eng.compute_quartet(self.prep, s1, s2, s3, s4) else {
            return;
        };
        let (n1, n2, n3, n4) = (dims[s1], dims[s2], dims[s3], dims[s4]);
        for a in 0..n1 {
            let mu = offs[s1] + a;
            for b in 0..n2 {
                let nu = offs[s2] + b;
                for c in 0..n3 {
                    let la = offs[s3] + c;
                    for d in 0..n4 {
                        let sg = offs[s4] + d;
                        let val = q[((a * n2 + b) * n3 + c) * n4 + d];
                        for [i, j, k, l] in [
                            [mu, nu, la, sg],
                            [nu, mu, la, sg],
                            [mu, nu, sg, la],
                            [nu, mu, sg, la],
                            [la, sg, mu, nu],
                            [sg, la, mu, nu],
                            [la, sg, nu, mu],
                            [sg, la, nu, mu],
                        ] {
                            if let Some(r) = row(i) {
                                // SAFETY: r is a row of `out` and j, k, l < n
                                // (this function's contract).
                                unsafe { *out.0.add(((r * n + j) * n + k) * n + l) = val };
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Build the dense AO ERI tensor `(μν|λσ)` exactly, with no density fitting.
///
/// Returns a flat `nbas⁴` buffer indexed `((μ·n + ν)·n + λ)·n + σ`, in chemist
/// notation. Uses 8-fold permutational symmetry, so only ~1/8 of the shell quartets
/// are evaluated and each is scattered to its distinct images.
///
/// This is O(nbas⁴) memory. Callers must apply their own memory guard; this
/// function does not (the caller knows what else it holds co-resident).
/// [`AoEri`] is the same tensor with a place to live.
pub fn dense_ao_eri(prep: &PreparedBasis, op: Operator) -> Result<Vec<f64>, FerricError> {
    let n = prep.nbasis();
    let mut ao = vec![0.0f64; n.pow(4)];
    let view = ArrayViewMut2::from_shape((n, n.pow(3)), &mut ao)
        .map_err(|e| FerricError::General(format!("AO integral shape: {e}")))?;
    AoEriRows::new(prep, op)?.fill(0, view)?;
    Ok(ao)
}

/// The AO integrals in memory, on disk, or recomputed on every read, in
/// panels of whole rows `μ`.
pub struct AoEri {
    nbas: usize,
    kind: Kind,
}

enum Kind {
    Stored(PanelStore),
    Recompute { op: Operator, panel_rows: usize },
}

impl AoEri {
    /// The tensor of `nbas` functions read `panel_rows` rows at a time, for
    /// the residency decision.
    pub fn want(nbas: usize, panel_rows: usize) -> StoreWant {
        StoreWant::new(AO_ERI_LABEL, nbas, nbas.saturating_pow(3), panel_rows).recomputable()
    }

    /// The integrals of `op` over `prep` at `r`. In memory they are one pass
    /// over the unique quartets at any panel width.
    pub fn build(prep: &PreparedBasis, op: Operator, r: &Residency) -> Result<Self, FerricError> {
        let nbas = prep.nbasis();
        let cols = nbas.pow(3);
        let r = placed(nbas, cols, *r);
        let kind = match r.tier {
            Tier::Memory => {
                return Self::from_vec(nbas, r.panel_rows, dense_ao_eri(prep, op)?);
            }
            Tier::Disk => {
                let rows = AoEriRows::new(prep, op)?;
                let store =
                    Panels::build(nbas, cols, AO_ERI_LABEL, &r, |mu0, out| rows.fill(mu0, out))?
                        .into_store()
                        .ok_or_else(|| {
                            FerricError::General(
                                "AO integrals: a disk tensor has a store".to_string(),
                            )
                        })?;
                Kind::Stored(store)
            }
            Tier::Recompute => Kind::Recompute {
                op,
                panel_rows: r.panel_rows,
            },
        };
        Ok(Self { nbas, kind })
    }

    /// An existing dense tensor (as [`dense_ao_eri`] lays it out), in memory.
    pub fn from_vec(nbas: usize, panel_rows: usize, eri: Vec<f64>) -> Result<Self, FerricError> {
        let store = PanelStore::from_vec(nbas, nbas.pow(3), panel_rows, AO_ERI_LABEL, eri)?;
        Ok(Self {
            nbas,
            kind: Kind::Stored(store),
        })
    }

    /// Basis functions.
    pub fn nbas(&self) -> usize {
        self.nbas
    }

    /// Where the tensor lives.
    pub fn tier(&self) -> Tier {
        match &self.kind {
            Kind::Stored(s) => s.tier(),
            Kind::Recompute { .. } => Tier::Recompute,
        }
    }

    /// The panels, to read. `prep` is the basis the tensor was built on; only
    /// a recomputed tensor reads it.
    pub fn panels<'p>(&'p self, prep: &'p PreparedBasis) -> Result<Panels<'p>, FerricError> {
        if prep.nbasis() != self.nbas {
            return Err(FerricError::General(format!(
                "AO integrals of {} functions read with a basis of {}",
                self.nbas,
                prep.nbasis()
            )));
        }
        match &self.kind {
            Kind::Stored(s) => Ok(Panels::view(s)),
            Kind::Recompute { op, panel_rows } => {
                let rows = AoEriRows::new(prep, *op)?;
                let r = Residency {
                    tier: Tier::Recompute,
                    panel_rows: *panel_rows,
                };
                Panels::build(
                    self.nbas,
                    self.nbas.pow(3),
                    AO_ERI_LABEL,
                    &r,
                    move |mu0, out| rows.fill(mu0, out),
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    const WATER: &str = "3\nH2O\nO 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n";

    fn water(name: &str) -> PreparedBasis {
        let mol = Molecule::parse_xyz(WATER, 0, 1).unwrap();
        PreparedBasis::new(&mol, &basis::bundled(name).unwrap()).unwrap()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Every tier at widths that split shells gives the elements of the
    /// tensor filled from all `nsh⁴` quartets, no symmetry used. Bar 1e-14:
    /// the engine precision of both.
    #[test]
    fn every_tier_and_width_is_the_all_quartet_tensor() {
        // cc-pVDZ: p and d shells, so a 5-row panel starts inside a shell.
        let prep = water("cc-pvdz");
        let (n, nsh) = (prep.nbasis(), prep.nshells());
        let (dims, offs) = (prep.shell_dims(), prep.shell_offsets());
        let op = Operator::coulomb();
        let mut eng = Engine::new_2e(op, &prep, PRECISION).unwrap();
        let mut want = vec![0.0f64; n.pow(4)];
        for s in 0..nsh.pow(4) {
            let (s1, s2) = (s / nsh.pow(3), s / nsh.pow(2) % nsh);
            let (s3, s4) = (s / nsh % nsh, s % nsh);
            let Some(q) = eng.compute_quartet(&prep, s1, s2, s3, s4) else {
                continue;
            };
            let (n2, n3, n4) = (dims[s2], dims[s3], dims[s4]);
            for (e, &x) in q.iter().enumerate().take(dims[s1] * n2 * n3 * n4) {
                let i = offs[s1] + e / (n2 * n3 * n4);
                let j = offs[s2] + e / (n3 * n4) % n2;
                let k = offs[s3] + e / n4 % n3;
                let l = offs[s4] + e % n4;
                want[((i * n + j) * n + k) * n + l] = x;
            }
        }
        assert!(want.iter().filter(|x| x.abs() > 1e-3).count() > 1000);
        let dense = dense_ao_eri(&prep, op).unwrap();
        for (g, w) in dense.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-14, "{g} vs {w}");
        }
        for panel_rows in [n, 5, 1] {
            for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                let ao = AoEri::build(&prep, op, &Residency { tier, panel_rows }).unwrap();
                assert_eq!(ao.tier(), tier);
                // Twice: a recomputed tensor repeats its bits.
                for _ in 0..2 {
                    let mut got = Vec::new();
                    ao.panels(&prep)
                        .unwrap()
                        .for_each_panel(|r0, v| {
                            assert_eq!(r0 % panel_rows, 0);
                            got.extend_from_slice(v.as_slice().unwrap());
                            Ok(())
                        })
                        .unwrap();
                    assert!(bits(&got) == bits(&dense), "{tier:?}, {panel_rows} rows");
                }
            }
        }
    }

    #[test]
    fn a_wrong_shape_is_refused() {
        let prep = water("sto-3g");
        let n = prep.nbasis();
        let rows = AoEriRows::new(&prep, Operator::coulomb()).unwrap();
        let mut a = ndarray::Array2::<f64>::zeros((2, n.pow(3)));
        assert!(rows.fill(n - 1, a.view_mut()).is_err());
        assert!(rows.fill(n - 2, a.view_mut()).is_ok());
        let ao = AoEri::from_vec(n, n, vec![0.0; n.pow(4)]).unwrap();
        assert!(ao.panels(&water("cc-pvdz")).is_err());
        assert!(AoEri::from_vec(n, n, vec![0.0; 3]).is_err());
    }
}
