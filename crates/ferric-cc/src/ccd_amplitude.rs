//! Amplitude-threshold closed-shell CCD in the localized basis: the ring and
//! quadratic member of the single-threshold family (MP2:
//! `ferric_mp2::lmp2_amplitude`; dRPA: `ferric_mp2::drpa_amplitude`; LinLCCD:
//! [`crate::linlccd_amplitude`]).
//!
//! The equations are those of `book/src/16-coupled-cluster/13-local-ccd.md`,
//! proved by `scripts/cc_local_ccd_sympy.py`. With every quantity a matrix
//! over the pair index `(ia)` and `U = 2T − T̃`:
//!
//! ```text
//! R  = V + F(T) + HH(T) + PP(T) + P{F'vv T − T F'oo + W1 U − W2 T − S(W2 T̃)}
//! M  = U V,   W1 = V + (M − T Ṽ)/2,   W2 = J − (T̃ Ṽ)/2
//! F'vv[a,c] = −Σ_k M[ka,kc],   F'oo[k,i] = Σ_c M[ic,kc]
//! HH_ij = Σ_kl [(ik|jl) + Σ_cd (kc|ld) t_ij^cd] t_kl
//! E  = Σ V U
//! ```
//!
//! Every product is block-wise on the ragged pair blocks: the ladders are
//! [`ferric_mp2::ladders`] (the dressed hole-hole coefficients go in as one
//! value per entry of an [`HhSources`] list), the compound products are
//! [`ferric_mp2::ragged::ring_product`].
//!
//! # Where the compound matrices live
//!
//! Amplitudes are kept on the pattern. Every other compound matrix (V, J, M,
//! W1, W2) is kept on the virtual domain of its pair and multiplied by the
//! virtual weights of [`ferric_mp2::ragged::PairBlock::virtual_weights`], so that a virtual
//! enters a domain with no step in the energy. On a sharp mask the weights
//! are 1 on the domain. At `eps = 0` the domains are all virtuals and the
//! equations are canonical CCD ([`crate::ccd::ccd`]) in a rotated basis.
//!
//! `(ik|jl)` and its dressing are held only where the hole-hole ladder reads
//! them: for a kept pair `(i, j)` and a source pair `(k, l)` whose patterns
//! share an element ([`HhSources`]).
//!
//! Scope: assembly on the global RI factor, dense J and ladder blocks
//! (`naux·nv²`, `no²·nv²`). No cost or scaling claim attaches to this module.
//! Closed-shell RHF.

use ndarray::Array2;
use rayon::prelude::*;

use ferric_core::basis::BasisSet;
use ferric_core::error::FerricError;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mp2::cutoff::SWITCH_RATIO_DEFAULT;
use ferric_mp2::ladders::HhSources;
use ferric_mp2::lmp2_amplitude::FOCK_SCREEN_KAPPA_DEFAULT;
use ferric_mp2::lmp2_direct::{DirectConfig, FitBlocks};
use ferric_mp2::ragged::ring_product;
use ferric_scf::{PreparedAux, ScfResult};

use crate::local_doubles::{
    run_direct, run_in_core, Amplitudes, Integrals, IterationShape, LocalSystem, OrderedAmplitudes,
    PairEquations, PairSpace, Solved, Terms,
};

/// Configuration for amplitude-threshold CCD.
#[derive(Debug, Clone)]
pub struct AmplitudeCcdConfig {
    /// Threshold ε on |(ia|jb)| (swap-closed test); 0 keeps everything.
    pub eps: f64,
    /// Width of the smooth cutoff ([`ferric_mp2::cutoff`]); 1 is the sharp
    /// mask. Unused at `eps = 0`.
    pub switch_ratio: f64,
    /// The Fock-propagated screen of the local MP2 at this κ
    /// ([`ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::fock_screen`]).
    pub fock_screen: Option<f64>,
    /// λ of the λ-Boys occupied orbitals ([`ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::lambda_boys`]).
    pub lambda_boys: f64,
    /// [`ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::lambda_boys_solver`].
    pub lambda_boys_solver: ferric_mo::boys::LambdaBoysSolver,
    /// The integral-free pair gate of the direct route
    /// ([`ferric_mp2::lmp2_amplitude::AmplitudeLmp2Config::pair_gate_cal`]); `None` keeps every pair.
    pub pair_gate_cal: Option<f64>,
    /// The localization of the occupied orbitals.
    pub localization: ferric_mo::localize::OccupiedScheme,
    /// Lowest occupied MOs excluded from the localized occupied space.
    pub frozen_core: usize,
    /// Residual bar, `‖R‖ / ‖V‖` over the pattern.
    pub rtol: f64,
    /// Iteration cap; reaching it is an error.
    pub max_iter: usize,
    /// DIIS subspace of the amplitude iteration.
    pub diis: usize,
    /// Byte budget; `None` auto-resolves.
    pub memory_budget_bytes: Option<usize>,
}

impl Default for AmplitudeCcdConfig {
    fn default() -> Self {
        Self {
            eps: 1e-4,
            switch_ratio: SWITCH_RATIO_DEFAULT,
            fock_screen: Some(FOCK_SCREEN_KAPPA_DEFAULT),
            lambda_boys: ferric_mo::boys::LAMBDA_BOYS_DEFAULT,
            lambda_boys_solver: ferric_mo::boys::LAMBDA_BOYS_SOLVER,
            pair_gate_cal: None,
            localization: Default::default(),
            frozen_core: 0,
            rtol: 1e-9,
            max_iter: 200,
            diis: 8,
            memory_budget_bytes: None,
        }
    }
}

/// The single amplitudes of a local solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeptSingles {
    /// How many `t_i^a` are kept.
    pub kept: usize,
    /// `‖t1‖`, `(Σ_ia t_i^a²)^½`.
    pub norm: f64,
}

/// Result of an amplitude-threshold CCD or linearized CCSD calculation.
#[derive(Debug, Clone)]
#[must_use]
pub struct AmplitudeCcdResult {
    /// Correlation energy (Hartree), `Σ (ia|jb)(2 t_ij^ab − t_ij^ba)`.
    pub e_corr: f64,
    /// Reference SCF energy plus `e_corr` (Hartree).
    pub e_total: f64,
    /// Kept `(ia, jb)` amplitude entries divided by `(no·nv)²`.
    pub keep_fraction: f64,
    /// Amplitude iterations.
    pub iterations: usize,
    /// The singles; `None` for a method without them.
    pub singles: Option<KeptSingles>,
    /// Final `‖R‖ / ‖V‖`.
    pub relres: f64,
    /// What the localization did.
    pub lambda_boys: ferric_mo::boys::LambdaBoysReport,
    /// Where the direct route kept its particle-particle factors (`"memory"`
    /// or `"disk"`); `None` in core.
    pub pp_factors: Option<&'static str>,
}

/// [`amplitude_ccd`] on the system `aux` was prepared on.
pub fn amplitude_ccd_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    aux.check_restricted_reference(rhf)?;
    run_in_core::<Ccd>(LocalSystem::of(aux, rhf), cfg)
}

/// Amplitude-threshold CCD of a closed-shell Hartree-Fock reference.
///
/// # Errors
///
/// A reference that is not converged Hartree-Fock, a plan over budget, or an
/// iteration that does not reach `rtol`.
pub fn amplitude_ccd(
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
    run_in_core::<Ccd>(sys, cfg)
}

/// Integral-direct [`amplitude_ccd`]: the global `(P|ia)`, `(P|ab)` and AO
/// 3-index tensors are never formed. The pattern and the driver come from the
/// per-occupied strips of direct local MP2, `(ik|jl)` from the direct
/// occupied pass, and each pair's `(ia|jb)`, `(ij|ab)` and `(ac|bd)` from a fit
/// in its aux domain ([`ferric_mp2::lmp2_direct::assemble_ccd_fitted_direct_at`]). The fit is a second
/// approximation, set by `dcfg`.
///
/// # Errors
///
/// As [`amplitude_ccd`].
pub fn amplitude_ccd_direct_on(
    aux: &PreparedAux<'_>,
    rhf: &ScfResult,
    cfg: &AmplitudeCcdConfig,
    dcfg: &DirectConfig,
) -> Result<AmplitudeCcdResult, FerricError> {
    aux.check_restricted_reference(rhf)?;
    run_direct::<Ccd>(LocalSystem::of(aux, rhf), cfg, dcfg)
}

/// The equations of CCD for the drivers of [`crate::local_doubles`].
pub(crate) struct Ccd;

impl PairEquations for Ccd {
    const NAME: &'static str = "amplitude CCD";
    const BLOCKS: FitBlocks = FitBlocks::Doubles;

    /// At its residual, `V`, `Ṽ`, `J`, `T`, `T̃`, `U` and five intermediates on
    /// the ordered pairs; the DIIS history and five more amplitude vectors on
    /// the stored ones; and the dressed hole-hole coefficients.
    fn iteration_elems(shape: &IterationShape, diis: usize) -> usize {
        (shape.ordered.saturating_mul(11))
            .saturating_add(shape.stored.saturating_mul(2 * diis + 5))
            .saturating_add(shape.listed)
    }

    fn solve(
        space: &PairSpace<'_>,
        integrals: Integrals<'_>,
        cfg: &AmplitudeCcdConfig,
    ) -> Result<Solved, FerricError> {
        let Integrals {
            hh, oo, v, j, pp, ..
        } = integrals;
        let v_o = space.on_domains(&v);
        let dressing = Dressing {
            vx_o: v_o.iter().map(|v| v.t().to_owned()).collect(),
            j_o: space.on_domains(&j),
            space,
            v_o,
            hh: &hh,
            oo: &oo,
        };
        drop((v, j));
        let budget = cfg.memory_budget_bytes;
        let (t, iterations, relres) = space.solve(&Array2::zeros((0, 0)), cfg, |t| {
            let amplitudes = OrderedAmplitudes::of(space, &t.doubles);
            let terms = dressing.terms(&t.doubles, &amplitudes);
            let doubles = space.residual((&t.doubles, &amplitudes), terms, (&hh, &pp), budget)?;
            Ok(Amplitudes {
                singles: Array2::zeros((0, 0)),
                doubles,
            })
        })?;
        Ok(Solved {
            singles: None,
            doubles: t.doubles,
            iterations,
            relres,
        })
    }
}

/// The integrals that dress the intermediates of CCD.
struct Dressing<'a> {
    space: &'a PairSpace<'a>,
    /// V = (ia|jb), Ṽ = (ib|ja) and J = (ij|ab) on the domains, weighted.
    v_o: Vec<Array2<f64>>,
    vx_o: Vec<Array2<f64>>,
    j_o: Vec<Array2<f64>>,
    /// The source pairs of each stored pair's hole-hole ladder, and `(ik|jl)`
    /// of each entry.
    hh: &'a HhSources,
    oo: &'a [f64],
}

impl Dressing<'_> {
    /// The intermediates at the stored amplitudes `t`.
    fn terms(&self, t: &[Array2<f64>], amplitudes: &OrderedAmplitudes) -> Terms<'_> {
        let space = self.space;
        let product = |x: &[Array2<f64>], y| space.weighted(ring_product(space.rg, x, y));
        let m = product(&amplitudes.u, &self.v_o);
        let t_vx = product(&amplitudes.t, &self.vx_o);
        let tx_vx = product(&amplitudes.tx, &self.vx_o);
        let w1: Vec<Array2<f64>> = (self.v_o.iter().zip(&m).zip(&t_vx))
            .map(|((v, m), x)| v + &(0.5 * (m - x)))
            .collect();
        let w2: Vec<Array2<f64>> = (self.j_o.iter().zip(&tx_vx))
            .map(|(j, x)| j - &(0.5 * x))
            .collect();
        Terms {
            driver: space.bare_driver(),
            hole_hole: self.dressed_oo(t).into(),
            w1: w1.into(),
            w2: w2.into(),
            fock: Some(self.partial_traces(&m)),
        }
    }

    /// `F'vv[a,c] = −Σ_k M[ka,kc]` and `F'oo[k,i] = Σ_c M[ic,kc]`.
    fn partial_traces(&self, m: &[Array2<f64>]) -> (Array2<f64>, Array2<f64>) {
        let space = self.space;
        let mut f_vv = Array2::<f64>::zeros((space.nv, space.nv));
        let mut f_oo = Array2::<f64>::zeros((space.no, space.no));
        for (r, m) in space.ordered.iter().zip(m) {
            f_oo[(r.j, r.i)] = m.diag().sum();
            if r.i == r.j {
                let d = &space.rg.pairs[r.p].da;
                for ((a, c), &x) in m.indexed_iter() {
                    f_vv[(d[a], d[c])] -= x;
                }
            }
        }
        (f_vv, f_oo)
    }

    /// The hole-hole coefficients at the stored amplitudes `t`:
    /// `(ik|jl) + Σ_cd (kc|ld) t_ij^cd` for each listed pair `(i,j)` and source
    /// `(k,l)`, `c` and `d` over the virtuals that both keep.
    fn dressed_oo(&self, t: &[Array2<f64>]) -> Vec<f64> {
        let mut w = self.oo.to_vec();
        let runs = self.hh.per_pair_mut(&mut w);
        runs.into_par_iter().enumerate().for_each(|(p, run)| {
            let domain = |p: usize| &self.space.rg.pairs[p].da;
            let t = &t[p];
            let mut position = vec![usize::MAX; self.space.nv];
            for (a, &v) in domain(p).iter().enumerate() {
                position[v] = a;
            }
            // (position in (k,l), position in (i,j)) of the shared virtuals
            let mut shared: Vec<(usize, usize)> = Vec::new();
            for (w, &s) in run.iter_mut().zip(self.hh.of_pair(p)) {
                let (src, v) = (&self.space.ordered[s as usize], &self.v_o[s as usize]);
                shared.clear();
                let on = domain(src.p).iter().enumerate();
                shared.extend(
                    on.filter(|&(_, &x)| position[x] != usize::MAX)
                        .map(|(c, &x)| (c, position[x])),
                );
                let mut sum = 0.0;
                for &(cs, co) in &shared {
                    for &(ds, d_o) in &shared {
                        sum += v[(cs, ds)] * t[(co, d_o)];
                    }
                }
                *w += sum;
            }
        });
        w
    }
}
