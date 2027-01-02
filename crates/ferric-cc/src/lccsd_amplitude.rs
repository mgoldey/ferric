//! Amplitude-threshold closed-shell linearized CCSD in the localized basis:
//! local CCD ([`crate::ccd_amplitude`]) without its quadratic terms and with the
//! singles.
//!
//! The equations are those of `book/src/16-coupled-cluster/14-local-ccsd.md`,
//! proved by `scripts/cc_local_ccsd_sympy.py`. In the notation of local CCD:
//!
//! ```text
//! R2 = V + F(T) + HH(T) + PP(T) + P{X(t1) + V U − J T − S(J T̃)}
//! X_ij[a,b] = Σ_c (ac|jb) t_ic − Σ_k t_ka (ki|jb)
//! R1 = t1 f_vv − f_oo t1 + Σ_kc [2(ia|kc) − (ki|ac)] t_kc + X†(U)
//! E  = Σ V U
//! ```
//!
//! # What is truncated
//!
//! The doubles as in local CCD. The single `t_i^a` is kept when `a` is in the
//! domain of the diagonal pair `(i, i)`, with its virtual weight there: there is
//! no threshold of their own. The integrals that multiply `t1` are kept on the
//! pair domains with their weights, like the other intermediates: `(ia|kc)` and
//! `(ki|ac)` are those of the ring terms, and `c` in `(ac|jb)` is in the domain
//! of `(i, j)`. At `eps = 0` nothing is truncated.
//!
//! Closed-shell RHF.

use std::borrow::Cow;

use ndarray::{Array1, Array2, Axis};

use ferric_core::basis::BasisSet;
use ferric_core::error::FerricError;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::{shift_of, WEIGHT_FLOOR};
use ferric_mp2::lmp2_direct::{DirectConfig, FitBlocks};
use ferric_mp2::singles_coupling::SinglesCoupling;
use ferric_scf::{PreparedAux, ScfResult};

use crate::ccd_amplitude::{AmplitudeCcdConfig, AmplitudeCcdResult, KeptSingles};
use crate::local_doubles::{
    run_direct, run_in_core, Amplitudes, Integrals, IterationShape, LocalSystem, OrderedAmplitudes,
    PairEquations, PairSpace, Solved, Terms,
};

/// [`amplitude_lccsd`] on the system `aux` was prepared on.
///
/// # Errors
///
/// As [`amplitude_lccsd`].
pub fn amplitude_lccsd_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    aux.check_restricted_reference(rhf)?;
    run_in_core::<Lccsd>(LocalSystem::of(aux, rhf), cfg)
}

/// Amplitude-threshold linearized CCSD of a closed-shell Hartree-Fock
/// reference.
///
/// # Errors
///
/// As [`crate::ccd_amplitude::amplitude_ccd`].
pub fn amplitude_lccsd(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    dfbs: &PreparedBasis,
    op: Operator,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    let sys = LocalSystem {
        mol,
        obs,
        obs_bs,
        dfbs,
        op,
        rhf,
    };
    run_in_core::<Lccsd>(sys, cfg)
}

/// Integral-direct [`amplitude_lccsd`]. As in
/// [`crate::ccd_amplitude::amplitude_ccd_direct_on`]; `(ac|jb)` and `(ki|jb)`
/// come from the same pair fits
/// ([`ferric_mp2::lmp2_direct::assemble_ccsd_fitted_direct_at`]).
///
/// # Errors
///
/// As [`amplitude_lccsd`].
pub fn amplitude_lccsd_direct_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
    dcfg: &DirectConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    aux.check_restricted_reference(rhf)?;
    run_direct::<Lccsd>(LocalSystem::of(aux, rhf), cfg, dcfg)
}

/// The equations of linearized CCSD for the drivers of
/// [`crate::local_doubles`].
struct Lccsd;

impl PairEquations for Lccsd {
    const NAME: &'static str = "amplitude LCCSD";
    const BLOCKS: FitBlocks = FitBlocks::Singles;

    /// `V`, `J`, `T`, `T̃`, `U` and the three ring products on the ordered
    /// pairs; the history, five more amplitude vectors and the driver on the
    /// stored ones; `(ki|jb)` and the singles residual of each pair; the dense
    /// singles with their history.
    fn iteration_elems(shape: &IterationShape, diis: usize) -> usize {
        (shape.ordered.saturating_mul(8))
            .saturating_add(shape.stored.saturating_mul(2 * diis + 6))
            .saturating_add(shape.internal.saturating_mul(2))
            .saturating_add(shape.singles.saturating_mul(2 * diis + 6))
    }

    fn solve(
        space: &PairSpace<'_>,
        integrals: Integrals<'_>,
        cfg: &AmplitudeCcdConfig,
    ) -> Result<Solved, FerricError> {
        let Integrals {
            hh,
            oo,
            v,
            j,
            pp,
            internal,
        } = integrals;
        let (v_o, j_o) = (space.on_domains(&v), space.on_domains(&j));
        drop((v, j));
        let budget = cfg.memory_budget_bytes;
        let kept = SinglesSpace::of(space);
        let coupling = SinglesCoupling {
            rg: space.rg,
            pp: &pp,
            internal: &internal,
            weights: &space.weights,
            memory_budget_bytes: budget,
        };
        let (t, iterations, relres) = space.solve(&kept.inverse, cfg, |t| {
            let amplitudes = OrderedAmplitudes::of(space, &t.doubles);
            let mut singles = kept.one_body(space, &t.singles);
            add_singles_rings(space, (&v_o, &j_o), &t.singles, &mut singles);
            let mut driver: Vec<Array2<f64>> =
                space.rg.pairs.iter().map(|pb| pb.j_blk.clone()).collect();
            coupling.apply((&t.singles, &t.doubles), &mut singles, &mut driver)?;
            kept.project(&mut singles);
            let terms = Terms {
                driver: driver.into_iter().map(Cow::Owned).collect(),
                hole_hole: (&oo[..]).into(),
                w1: (&v_o[..]).into(),
                w2: (&j_o[..]).into(),
                fock: None,
            };
            let doubles = space.residual((&t.doubles, &amplitudes), terms, (&hh, &pp), budget)?;
            Ok(Amplitudes { singles, doubles })
        })?;
        Ok(Solved {
            singles: Some(KeptSingles {
                kept: kept.inverse.iter().filter(|&&x| x != 0.0).count(),
                norm: (&t.singles * &t.singles).sum().sqrt(),
            }),
            doubles: t.doubles,
            iterations,
            relres,
        })
    }
}

/// The singles that are kept.
struct SinglesSpace {
    /// The level shift `D (1/w² − 1)` of each, `D = f_aa − f_ii`.
    shift: Array2<f64>,
    /// `w²/D`, 0 for a single that is not kept.
    inverse: Array2<f64>,
}

impl SinglesSpace {
    /// The virtuals of the domain of each diagonal pair, with their weights.
    fn of(space: &PairSpace<'_>) -> Self {
        let mut kept = Self {
            shift: Array2::zeros((space.no, space.nv)),
            inverse: Array2::zeros((space.no, space.nv)),
        };
        for (pb, weights) in space.rg.pairs.iter().zip(&space.weights) {
            if pb.i != pb.j {
                continue;
            }
            for (&a, &w) in pb.da.iter().zip(weights) {
                if w > WEIGHT_FLOOR {
                    let gap = space.rg.f_vv[(a, a)] - space.f_oo[(pb.i, pb.i)];
                    kept.shift[(pb.i, a)] = shift_of(w, gap);
                    kept.inverse[(pb.i, a)] = w * w / gap;
                }
            }
        }
        kept
    }

    /// `t1 f_vv − f_oo t1` and the level shift.
    fn one_body(&self, space: &PairSpace<'_>, t1: &Array2<f64>) -> Array2<f64> {
        t1.dot(&*space.rg.f_vv) - space.f_oo.dot(t1) + &self.shift * t1
    }

    fn project(&self, r1: &mut Array2<f64>) {
        r1.zip_mut_with(&self.inverse, |r, &x| {
            if x == 0.0 {
                *r = 0.0;
            }
        });
    }
}

/// `r1[i,a] += Σ_kc [2(ia|kc) − (ki|ac)] t_kc`, both integrals on the pair
/// domains with their weights.
fn add_singles_rings(
    space: &PairSpace<'_>,
    (v_o, j_o): (&[Array2<f64>], &[Array2<f64>]),
    t1: &Array2<f64>,
    r1: &mut Array2<f64>,
) {
    for (ik, (v, j)) in space.ordered.iter().zip(v_o.iter().zip(j_o)) {
        let domain = &space.rg.pairs[ik.p].da;
        let t_k: Array1<f64> = t1.row(ik.j).select(Axis(0), domain);
        let x = 2.0 * v.dot(&t_k) - j.dot(&t_k);
        for (&a, x) in domain.iter().zip(&x) {
            r1[(ik.i, a)] += x;
        }
    }
}

#[cfg(test)]
mod estimate_tests {
    use super::*;

    /// The singles are dense and in the DIIS history even when no pair is kept.
    #[test]
    fn the_estimate_counts_the_dense_singles() {
        let shape = IterationShape {
            ordered: 0,
            stored: 0,
            internal: 0,
            listed: 0,
            singles: 100 * 1000,
        };
        assert_eq!(Lccsd::iteration_elems(&shape, 8), 100 * 1000 * 22);
    }
}
