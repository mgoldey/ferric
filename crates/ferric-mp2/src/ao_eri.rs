//! The exact AO integrals `(μν|λσ)` as a row-panelled tensor: row `μ`, column
//! `(ν n + λ) n + σ`.
//!
//! [`ferric_integrals::dense_eri::AoEriRows`] computes any range of rows from the unique shell quartets
//! that touch it. A quartet's value goes to the same elements whatever the
//! range, so rows computed alone have the bits of the whole tensor
//! ([`dense_ao_eri`](ferric_integrals::dense_eri::dense_ao_eri)), and [`AoEri`](crate::ao_eri::AoEri) keeps the tensor in memory, on scratch
//! disk or nowhere with one set of bits.
//!
//! The whole tensor costs one evaluation of each unique quartet. In panels a
//! quartet is evaluated once for every panel its four shells touch, at most
//! four times in all.

use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::dense_eri::{dense_ao_eri, AoEriRows};
use ferric_integrals::operator::Operator;
use ferric_tensors::store::{placed, PanelStore, Panels, Residency, StoreWant, Tier};

/// Plan and trace label of the tensor.
pub const AO_ERI_LABEL: &str = "AO integrals (mn|ls) [m][nls]";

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
    use ferric_integrals::dense_eri::PRECISION;
    use ferric_integrals::engine::Engine;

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
