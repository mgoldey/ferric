//! RI-K with a local occupied factor AND a local auxiliary index: every group
//! of density vectors is fitted with the auxiliary functions near it only.
//!
//! [`crate::df_pair::local`] makes the occupied side of RI-K local (`D = L Lᵀ`,
//! `L` the pivoted Cholesky factor) and leaves the fit global, so its cost
//! still grows as N²: every group of vectors meets every auxiliary function.
//! Here a group `g` keeps the functions of a domain `D_g` around itself,
//!
//! ```text
//!   T^P_{μi} = Σ_ν (P|μν) L_νi            P ∈ D_g, i ∈ g, μ ∈ A_g
//!   Z_g      = Λ_g⁻¹ T_g                  Λ_g Λ_gᵀ = (P|Q) on D_g
//!   K        = Σ_g Z_gᵀ Z_g
//! ```
//!
//! which is the global Coulomb-metric fit of the products `(μ i|` projected on
//! the span of `D_g`. `D_g`, `A_g` and the group's support stop growing with
//! the molecule, so the work and the stored integrals are linear in its size.
//! It is the local density-fitted exchange of Polly, Werner, Manby and Knowles
//! (Mol. Phys. 102, 2311 (2004)) with Cholesky vectors of the density in place
//! of localized orbitals.
//!
//! # Sign and size of the error
//!
//! `Z_gᵀ Z_g` with a smaller `D_g` is an orthogonal projection of the same
//! vectors, so for every factor `L`
//!
//! ```text
//!   K_global − K = Σ_g Σ_{i∈g} (δ_{μi}|δ_{νi}),   δ = the part of the global
//!                                                  fit outside span(D_g)
//! ```
//!
//! is positive semidefinite, and so is `K` itself. The exchange energy is
//! never too low, for any density: `E[D] ≥ E_global[D] ≥ min E_global`. The
//! collapse robust pair fits can suffer (Merlot et al., J. Comput. Chem. 34,
//! 1486 (2013)) needs an indefinite interaction, which this K cannot have.
//!
//! The size is MEASURED, not bounded a priori. With the functions of `D_g`
//! ordered by distance, row `P` of `Z_g` is what function `P` adds to the fit
//! of its predecessors, so `tr(P Z_Pᵀ Z_P)` is exactly the exchange energy lost
//! by stopping before `P`. One radius serves all groups. What lies beyond it is
//! estimated by the energy of its outermost `SHELL` Å, times the ratio of the
//! two that a wider build of the same run measured, if one has; the estimate
//! must be within half the tolerance, or the build runs again with a wider
//! radius. Each build then sets the next one's radius from its own bands: the
//! smallest whose measured loss is at most a quarter of the tolerance. The
//! stand-in assumes the loss keeps falling at least as fast as it does across
//! that shell; that is an observation about jkfit-like sets, not a theorem.
//!
//! The other approximations, dropping small elements of `L`, small columns `μ`
//! and the density the pivoted Cholesky factor stops short of, carry a rigorous
//! Cauchy-Schwarz bound held to the other half of the tolerance
//! (`Plan::bound`).
//!
//! An SCF whose density still moves by more than `MOVING` is far from its
//! exit, and its builds may miss the fit's half by up to `LOOSE` times
//! ([`NearbyK::for_scf`]).
//!
//! # Cost
//!
//! With `N_v` vectors, `D` functions per domain and `A` columns per group the
//! work per build is `N_v D² A + N_v D A²`: linear in the molecule. What stays
//! above linear is planning (one dense `n × n` by `n × groups` product, the
//! pivoted Cholesky factor) and whatever else the SCF does.

use crate::df_pair::local::pivoted_cholesky_of_factor;
use ferric_core::blas_ffi::{dgemm_, dsyrk_, dtrmm_};
use ferric_core::linalg::cholesky_inverse_lower;
use ferric_core::memory::pool::Reservation;
use ferric_core::memory::BudgetResolution;
use ferric_core::timing::Stage;
use ferric_core::units::BOHR_TO_ANGSTROM;
use ferric_core::worker_width::{try_ordered_waves, WorkerWidth};
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::engine::Engine;
use ferric_integrals::engine_pool::{for_each_with_engine, EnginePool, DF_ERI_PRECISION};
use ferric_integrals::operator::Operator;
use ndarray::{s, Array1, Array2, ArrayView2};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

/// Density vectors per group.
pub const GROUP: usize = 5;
/// A group's pivots lie within this distance (Å) of its first one.
const GROUP_SPAN: f64 = 8.0;
/// Orbital functions per triangular solve (each brings `|g|` columns).
const SOLVE_COLS: usize = 16;
/// Å added to an auxiliary atom's distance from an orbital atom per e-fold
/// that atom's weight in the group lies below the group's largest: a
/// domain follows the group's support and not only its centre.
const WEIGHT_LENGTH: f64 = 1.0;
/// Share of the truncation budget spent on whole columns; the rest goes to
/// single (shell, atom) parts of the columns kept.
const COLUMN_SHARE: f64 = 0.5;
/// Share of the truncation budget the density missing from the Cholesky factor
/// may take before C's own columns replace the factor.
const RESIDUAL_SHARE: f64 = 0.1;
/// Width (Å) of the outer shell whose energy stands in for what a domain
/// leaves out.
pub const SHELL: usize = 3;
/// Radius (Å) of the first build at a tolerance of 1e-5 Ha (1 Å more per
/// decade below), the smallest one taken, and the growth when an untried
/// radius is too small.
const RADIUS_START: f64 = 11.0;
const RADIUS_MIN: usize = 6;
const RADIUS_GROWTH: usize = 3;
/// Nearer than this (Å) every auxiliary atom is in the first band.
const CORE: usize = 3;

/// Largest expected domain, as a fraction of the auxiliary basis, that is
/// worth taking ([`NearbyK::pays`]), and the radius (Å) it is counted at.
///
/// Measured against the global fit (PBE0 / def2-SVP water chains, 4 threads,
/// whole runs): slower at 32 waters (0.20 of the basis); at 48 (0.13) and 64
/// faster at 1e-5 Ha and level at 1e-6; at 96 the global fit's tensor no longer
/// fits 15 GB.
const GATE_FRACTION: f64 = 1.0 / 6.0;
const GATE_RADIUS: f64 = 9.0;

/// Densities further than this (largest element) from the last ones of their
/// run are still moving: an SCF at such a step is far from its exit, so a build
/// [`NearbyK::for_scf`] takes the domains it has instead of widening them and
/// starting over, as long as the fit's error stays within `LOOSE` times its
/// share of the tolerance.
const MOVING: f64 = 1e-2;
const LOOSE: f64 = 1e3;
/// The bytes charged over this are what kept metric data may take (the factors
/// beyond it are formed again where they are used); the integrals get the
/// rest.
const FIT_SHARE: usize = 3;
/// Å past the first radius within which a pair's auxiliary atoms are counted
/// when a run's memory is reserved up front: a group reaches further than the
/// pair's own atoms.
const RESERVE_REACH: f64 = 3.0;

static RI_K_LOCAL_AUX: ferric_core::config::ConfigVar<bool> = ferric_core::config::ConfigVar {
    env_name: "FERRIC_RI_K_LOCAL_AUX",
    default: false,
    parse: ferric_core::config::parse_toggle,
    validate: ferric_core::config::accept_any,
};

/// The tolerance of a run's nearby-aux K, `None` when it is off: the config's
/// `ri_k_local_aux`, or when unset `FERRIC_RI_K_LOCAL_AUX`, turns it on, and
/// the tolerance is `ri_k_local`'s
/// ([`crate::df_pair::local::resolve_local_tol`]), without which it is an
/// error.
pub fn resolve_nearby_tol(aux: Option<bool>, tol: Option<f64>) -> Result<Option<f64>, FerricError> {
    let on = match aux {
        Some(on) => on,
        None => RI_K_LOCAL_AUX
            .get()
            .map(|r| r.value)
            .map_err(|e| FerricError::General(format!("FERRIC_RI_K_LOCAL_AUX: {e}")))?,
    };
    if !on {
        return Ok(None);
    }
    match crate::df_pair::local::resolve_local_tol(tol)? {
        Some(t) => Ok(Some(t)),
        None => Err(FerricError::General(
            "[scf] ri_k_local_aux needs a tolerance: set ri_k_local (Hartree)".into(),
        )),
    }
}

/// What the last build did.
#[derive(Debug, Clone, Copy, Default)]
pub struct NearbyReport {
    /// Domain radius (Å) used.
    pub radius: usize,
    /// Estimate of the exchange energy the domains leave out (Ha, `α = 1`,
    /// one spin's `tr(P K)`); 0 when every domain is the whole molecule.
    pub fit_error: f64,
    /// Rigorous bound on the truncation of the density factor (Ha).
    pub factor_bound: f64,
    pub groups: usize,
    /// Mean and largest number of auxiliary functions in a domain.
    pub mean_aux: f64,
    /// Mean number of orbital functions a group's K block covers.
    pub mean_cols: f64,
    pub max_aux: usize,
    /// Bytes of stored three-centre integrals, and all bytes reserved.
    pub stored_bytes: usize,
    pub reserved_bytes: usize,
    /// Bytes of kept metric blocks and factors.
    pub fit_bytes: usize,
    /// Contractions this build ran: more than one when it had to widen.
    pub passes: usize,
    /// The density was still moving, so the fit was held to `LOOSE` times
    /// its share only ([`NearbyK::for_scf`]).
    pub loose: bool,
}

/// Raw `(P|μν)` of one atom pair `a ≥ b` for a list of auxiliary atoms:
/// column-major `[P][ν ∈ b][μ ∈ a]`.
#[derive(Default)]
struct PairBlock {
    /// Auxiliary atoms, ascending, with the first row of each.
    aux: Vec<(u32, u32)>,
    rows: usize,
    data: Vec<f64>,
}

/// One group of density vectors and what it touches.
struct Group {
    vecs: Vec<usize>,
    /// The pivot functions of `vecs`: the group's identity between builds.
    pivots: Vec<usize>,
    /// `A_g`, ascending.
    cols: Vec<usize>,
    /// Per function of `A_g`, its row in `reads`.
    row: Vec<u32>,
    /// Per kept shell of `A_g`: the support atoms its half-transform reads and
    /// the index of each pair.
    reads: Vec<Vec<(u32, u32)>>,
    /// Per atom of the support, its truncated rows of `L` (`n_b × |g|`,
    /// column-major).
    support: Vec<(usize, Vec<f64>)>,
    /// Distance band of every auxiliary atom: its effective distance (Å),
    /// rounded up, at least [`CORE`].
    band: Vec<usize>,
}

/// The groups of a density factor and the bound on what they drop.
struct Plan {
    groups: Vec<Group>,
    /// `|tr(P K) − tr(P K̃)| ≤ bound` for the truncation of `L` and of the
    /// column lists.
    bound: f64,
}

/// Schwarz bound of one (shell, support atom) part of a half-transform.
struct PairBound {
    shell: u32,
    atom: u32,
    id: u32,
    full: f64,
}

/// A group's [`PairBound`]s, by shell, and their sum per shell.
struct Bounds {
    pairs: Vec<PairBound>,
    shell: Vec<f64>,
}

/// What a plan drops: the parts whose error is at most a cut.
struct Screen {
    /// `(shell, group)`: the energy an error of 1 in the shell's columns costs.
    weight: Array2<f64>,
    col_cut: f64,
    pair_cut: f64,
    /// The errors dropped, summed.
    bound: f64,
}

impl Screen {
    fn keeps(&self, g: usize, b: &Bounds, x: &PairBound) -> bool {
        let w = self.weight[(x.shell as usize, g)];
        w * b.shell[x.shell as usize] > self.col_cut && w * x.full > self.pair_cut
    }
}

/// The auxiliary side of a group: its functions by band and their metric
/// factor. Kept between builds under the group's pivots: the bands then stay
/// those of the density that made them, so K changes smoothly from build to
/// build, and a smaller radius reads the leading part of the same factor.
struct Fit {
    /// Distance band of every auxiliary atom ([`Group::band`]).
    band: Vec<usize>,
    /// Auxiliary atoms by band, then index, and the first row of each.
    atoms: Vec<(u32, usize)>,
    /// End row of each band, from [`CORE`] to the radius the factor covers.
    ends: Vec<usize>,
    /// `Λ⁻¹`, row-major lower, of the metric of `atoms`.
    /// `None` when the budget has no room for it.
    linv: Option<Array2<f64>>,
    /// The last contraction that used it.
    used: usize,
}

impl Fit {
    /// Rows of the domain at `radius` (at most the radius covered).
    fn rows(&self, radius: usize) -> usize {
        self.ends[radius - CORE]
    }
    fn covers(&self, radius: usize) -> bool {
        radius - CORE < self.ends.len()
    }
}

/// What tells a build that its SCF is still far from its exit.
struct Moving {
    /// The overlap matrix.
    s: Array2<f64>,
    /// The last two densities.
    last: Vec<Array2<f64>>,
    /// The run's first density was not idempotent.
    guess: bool,
}

/// RI-K with nearby auxiliary functions (module docs). Coulomb operator, one
/// rank, f64.
pub struct NearbyK {
    op: Operator,
    obs: PreparedBasis,
    dfbs: PreparedBasis,
    /// Atom positions, Å.
    xyz: Vec<[f64; 3]>,
    ao: Vec<Range<usize>>,
    ao_atom: Vec<usize>,
    /// Per atom, the connected piece of the kept-pair graph it lies in, named
    /// by the piece's lowest atom: atoms of fragments too far apart to share a
    /// pair lie in different pieces.
    piece: Vec<usize>,
    aux: Vec<Range<usize>>,
    obs_shells: Vec<Range<usize>>,
    aux_shells: Vec<Range<usize>>,
    /// Shell-pair Schwarz factors, zero for a dropped pair.
    q: Array2<f64>,
    /// Kept atom pairs `(a, b ≤ a)`.
    pairs: Vec<(u32, u32)>,
    /// Per atom, its partners and the pair's index.
    partners: Vec<Vec<(u32, u32)>>,
    tol: f64,
    budget: BudgetResolution,
    blocks: Vec<PairBlock>,
    metric: HashMap<(u32, u32), Vec<f64>>,
    fits: HashMap<Vec<usize>, Fit>,
    /// Set for the builds of an SCF ([`NearbyK::for_scf`]).
    moving: Option<Moving>,
    /// The build under way is the SCF's own ([`NearbyK::in_scf`]).
    scf: bool,
    /// Contractions so far.
    runs: usize,
    /// The memory reserved so far, and its bytes.
    charges: Vec<Reservation>,
    charged: usize,
    /// Bytes [`Self::grow`] leaves free in the pool for the scratch of a build.
    spare: usize,
    /// Bytes of the integrals one group reads, the most of any: they are held
    /// together, so kept metric data makes way for them.
    one_group: usize,
    /// Radius of the next build, and (loss at it) / (energy of its outer
    /// shell) as a wider build measured it.
    radius: usize,
    ratio: Option<f64>,
    report: NearbyReport,
}

fn explicit(bytes: usize) -> BudgetResolution {
    BudgetResolution {
        bytes,
        source: ferric_core::memory::BudgetSource::Explicit,
    }
}

fn duplicate(b: &PreparedBasis) -> Result<PreparedBasis, FerricError> {
    let shells: Vec<ferric_core::basis::Shell> = b
        .located_shells()
        .iter()
        .map(|s| ferric_core::basis::Shell {
            l: s.l,
            pure: s.pure,
            exponents: s.exponents.to_vec(),
            coefficients: s.coefficients.to_vec(),
        })
        .collect();
    b.with_contractions(&shells, &b.basis_set().name)
}

/// The connected piece of every atom in the graph of kept pairs, named by its
/// lowest atom.
fn pieces(partners: &[Vec<(u32, u32)>]) -> Vec<usize> {
    let mut piece = vec![usize::MAX; partners.len()];
    for first in 0..partners.len() {
        let mut open = vec![first];
        while let Some(a) = open.pop() {
            if piece[a] == usize::MAX {
                piece[a] = first;
                open.extend(partners[a].iter().map(|&(b, _)| b as usize));
            }
        }
    }
    piece
}

fn shells_by_atom(b: &PreparedBasis) -> Vec<Range<usize>> {
    let mut out = vec![0..0; b.natoms()];
    for (s, &a) in b.shell_to_atom().iter().enumerate() {
        if out[a].is_empty() {
            out[a] = s..s + 1;
        } else {
            out[a].end = s + 1;
        }
    }
    out
}

impl NearbyK {
    /// Set up for `(op, obs, dfbs)`: shell pairs with `Q · q_aux_max ≤ thresh`
    /// are dropped, as the pair-major tensor drops them; `tol` (Ha) is the
    /// error allowed per build in one spin's `tr(P K)`, half of it for the fit
    /// and half for the truncation of the density factor; the stored
    /// integrals stay within `budget` bytes (beyond it they are recomputed
    /// group by group). No integral over `(P|μν)` is computed here.
    pub fn new(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        thresh: f64,
        tol: f64,
        budget: usize,
    ) -> Result<Self, FerricError> {
        if op.kind != ferric_integrals::operator::OperatorKind::Coulomb || op.is_composite() {
            return Err(FerricError::General(
                "nearby-aux RI-K is built for the plain Coulomb operator only".into(),
            ));
        }
        if !(tol.is_finite() && tol > 0.0) {
            return Err(FerricError::General(format!(
                "nearby-aux RI-K: the tolerance must be positive, got {tol}"
            )));
        }
        let q_aux = ferric_integrals::schwarz::schwarz3_aux(op, dfbs)?
            .into_iter()
            .fold(0.0f64, f64::max);
        let mut q = ferric_integrals::schwarz::schwarz(op, obs)?;
        q.mapv_inplace(|v| {
            if thresh <= 0.0 || v * q_aux > thresh {
                v
            } else {
                0.0
            }
        });
        let obs_shells = shells_by_atom(obs);
        let natom = obs.natoms();
        let mut pairs = Vec::new();
        let mut partners = vec![Vec::new(); natom];
        for a in 0..natom {
            for b in 0..=a {
                let kept = obs_shells[a]
                    .clone()
                    .any(|s1| obs_shells[b].clone().any(|s2| q[(s1, s2)] > 0.0));
                if kept {
                    let id = pairs.len() as u32;
                    partners[a].push((b as u32, id));
                    if a != b {
                        partners[b].push((a as u32, id));
                    }
                    pairs.push((a as u32, b as u32));
                }
            }
        }
        let blocks = pairs.iter().map(|_| PairBlock::default()).collect();
        Ok(Self {
            op,
            xyz: obs
                .atoms()
                .iter()
                .map(|a| {
                    [
                        a.x * BOHR_TO_ANGSTROM,
                        a.y * BOHR_TO_ANGSTROM,
                        a.z * BOHR_TO_ANGSTROM,
                    ]
                })
                .collect(),
            ao: obs.atom_ao_ranges(),
            ao_atom: obs.ao_to_atom(),
            piece: pieces(&partners),
            aux: dfbs.atom_ao_ranges(),
            aux_shells: shells_by_atom(dfbs),
            obs: duplicate(obs)?,
            dfbs: duplicate(dfbs)?,
            obs_shells,
            q,
            pairs,
            partners,
            tol,
            budget: explicit(0),
            blocks,
            metric: HashMap::new(),
            fits: HashMap::new(),
            moving: None,
            scf: false,
            runs: 0,
            charges: Vec::new(),
            charged: 0,
            spare: 0,
            one_group: 0,
            radius: (RADIUS_START + (1e-5 / tol).log10())
                .ceil()
                .clamp(RADIUS_MIN as f64, 100.0) as usize,
            ratio: None,
            report: NearbyReport::default(),
        }
        .with_budget(explicit(budget)))
    }

    /// Hold the stored integrals and metric factors to `budget` bytes, and
    /// reserve now what the first builds are expected to keep: whoever sizes
    /// itself by what is left (the XC grid's AO blocks) sizes itself after the
    /// tensor-holding K builders, and this one holds nothing yet.
    #[must_use]
    pub fn with_budget(mut self, budget: BudgetResolution) -> Self {
        self.budget = budget;
        self.grow(self.expected_bytes());
        self
    }

    fn expected_bytes(&self) -> usize {
        let reach = self.radius as f64 + RESERVE_REACH;
        let pairs = self.pairs.par_iter().map(|&(a, b)| {
            let (xa, xb) = (self.xyz[a as usize], self.xyz[b as usize]);
            let rows: usize = (self.xyz.iter().zip(&self.aux))
                .filter(|&(&x, _)| dist(x, xa).min(dist(x, xb)) <= reach)
                .map(|(_, r)| r.len())
                .sum();
            8 * rows * self.ao[a as usize].len() * self.ao[b as usize].len()
        });
        pairs.sum::<usize>() / (FIT_SHARE - 1) * FIT_SHARE
    }

    /// Reserve up to `want` bytes in all, within the numeric budget: what is
    /// kept and what is formed again follows from it. When the process pool
    /// refuses that, the record says so: as a budget too small when the pool
    /// is that budget, else as a change by live memory.
    fn grow(&mut self, want: usize) {
        use ferric_core::memory::pool::{global_available_bytes, try_reserve_global};
        const LABEL: &str = "nearby-aux RI-K (P|mu nu)";
        let more = want.min(self.budget.bytes).saturating_sub(self.charged);
        if more == 0 {
            return;
        }
        let free = global_available_bytes().map_or(more, |free| free.saturating_sub(self.spare));
        let whole = (free >= more).then(|| try_reserve_global(LABEL, more));
        if let Some(r) = whole.flatten() {
            self.charges.push(r);
            self.charged += more;
            return;
        }
        let less = free.min(more);
        if let Some(r) = try_reserve_global(LABEL, less) {
            self.charges.push(r);
            self.charged += less;
        }
        use ferric_core::memory::{choices, pool::global};
        let (site, chosen) = (
            "nearby-aux RI-K",
            "integrals and metric factors beyond the free memory formed again in every build",
        );
        // A pool of the budget itself is short only of what the run holds
        // beside this, which repeats at the same budget. A smaller pool is the
        // free memory of a run whose budget is not set.
        if global().is_some_and(|p| p.capacity_bytes() == self.budget.bytes) {
            let why = format!("{more} more bytes do not fit beside what the run already holds");
            choices::record_narrowed(site, chosen, self.budget, why);
        } else {
            let why = format!("{more} more bytes do not fit in the free memory");
            choices::record_changed(site, chosen, self.budget, why);
        }
    }

    /// Leave `need` bytes of the pool to the scratch of a build: when less is
    /// free, give back that much of what is reserved for kept data, and drop the
    /// kept data beyond the rest. It is formed again where it is read.
    fn make_room(&mut self, need: usize) {
        use ferric_core::memory::pool::{global_available_bytes, try_reserve_global};
        self.spare = need;
        let free = global_available_bytes().unwrap_or(usize::MAX);
        if free >= need || self.charged == 0 {
            return;
        }
        let less = self.charged.saturating_sub(need - free);
        self.charges.clear();
        self.charged = 0;
        if let Some(r) = try_reserve_global("nearby-aux RI-K (P|mu nu)", less) {
            self.charges.push(r);
            self.charged = less;
        }
        self.trim_fits();
        if self.stored_bytes() > self.integral_room() {
            self.drop_blocks();
        }
    }

    /// Drop kept metric data that has no room any more.
    fn trim_fits(&mut self) {
        if self.fit_bytes() > self.fit_room() {
            self.fits.values_mut().for_each(|f| f.linv = None);
        }
        if self.fit_bytes() > self.fit_room() {
            self.metric.clear();
        }
    }

    /// Scratch of the largest group of `plan` at `radius` when its factor is
    /// formed again.
    fn largest_group(&self, plan: &Plan, radius: usize) -> usize {
        let rows = |band: &[usize]| -> usize {
            (band.iter().zip(&self.aux))
                .filter(|&(&b, _)| b <= radius)
                .map(|(_, r)| r.len())
                .sum()
        };
        let one = |g: &Group| {
            let band = self.fits.get(&g.pivots).map_or(&g.band, |f| &f.band);
            Self::group_bytes(g, rows(band), false)
        };
        plan.groups.iter().map(one).max().unwrap_or(0)
    }

    /// The builds of one SCF: while the density still moves by more than
    /// `MOVING`, a build may leave `LOOSE` times the fit's share behind
    /// rather than run twice. The first build has nothing to compare with, and
    /// is loose only when its density is not idempotent, which a guess made of
    /// atoms is not and the density of a finished SCF is. Every build near
    /// convergence is held to the tolerance.
    ///
    /// Only the builds made while [`Self::in_scf`] is on count: a response
    /// build on the same object (a Newton step, a stability check) is held to
    /// the tolerance and leaves the comparison alone.
    #[must_use]
    pub fn for_scf(mut self) -> Self {
        self.moving = Some(Moving {
            s: ferric_integrals::oneelectron::overlap(&self.obs),
            last: Vec::new(),
            guess: false,
        });
        self
    }

    /// Say whether the builds that follow are an SCF's own ([`Self::for_scf`]).
    pub fn in_scf(&mut self, on: bool) {
        self.scf = on;
    }

    /// Whether `p = c cᵀ` is still far from self-consistent ([`Self::for_scf`]).
    fn still_moving(&mut self, c: &Array2<f64>, p: &Array2<f64>) -> bool {
        let Some(Moving { s, last, guess }) = &mut self.moving else {
            return false;
        };
        if last.is_empty() {
            // P idempotent ⇒ tr(PSPS) = tr(PS). A closed shell's density may
            // come with its factor 2, and then 2 tr(PS).
            let ps = product(p, s);
            let tr: f64 = (0..c.nrows()).map(|i| ps[(i, i)]).sum();
            let tr2: f64 = ps.iter().zip(ps.t().iter()).map(|(a, b)| a * b).sum();
            let off = (tr2 - tr).abs().min((tr2 - 2.0 * tr).abs());
            *guess = off > MOVING * tr.abs().max(1.0);
        }
        // The nearest of the last two: the two spins of an open shell
        // alternate. Before there are two, only a run that began from a guess
        // is known to be far from its end.
        let nearest = last
            .iter()
            .map(|q| {
                p.iter()
                    .zip(q)
                    .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()))
            })
            .fold(f64::INFINITY, f64::min);
        let moved = nearest > MOVING && (*guess || last.len() == 2);
        if last.len() == 2 {
            last.remove(0);
        }
        last.push(p.clone());
        moved
    }

    /// Whether the nearby fit is expected to cost less than the global one: the
    /// auxiliary functions within `GATE_RADIUS` of an atom, averaged over the
    /// atoms, are at most `GATE_FRACTION` of the molecule's. Geometry only,
    /// so it is known before the first density.
    pub fn pays(&self) -> bool {
        if crate::df_pair::local::gate_lifted() {
            return true;
        }
        let near: usize = self
            .xyz
            .iter()
            .map(|&a| {
                (self.xyz.iter().zip(&self.aux))
                    .filter(|&(&x, _)| dist(a, x) <= GATE_RADIUS)
                    .map(|(_, r)| r.len())
                    .sum::<usize>()
            })
            .sum();
        near as f64 <= GATE_FRACTION * (self.naux() * self.xyz.len()) as f64
    }

    /// AO functions.
    pub fn nao(&self) -> usize {
        self.ao_atom.len()
    }
    /// Auxiliary functions of the molecule.
    pub fn naux(&self) -> usize {
        self.dfbs.nbasis()
    }
    /// The tolerance, Ha.
    pub fn tol(&self) -> f64 {
        self.tol
    }
    /// What the last build did.
    pub fn report(&self) -> NearbyReport {
        self.report
    }
    /// Bytes held: stored integrals, metric blocks and metric factors.
    pub fn bytes(&self) -> usize {
        self.stored_bytes() + self.fit_bytes()
    }
    fn fit_room(&self) -> usize {
        (self.charged / FIT_SHARE).min(self.charged.saturating_sub(self.one_group))
    }
    fn integral_room(&self) -> usize {
        self.charged - self.fit_room()
    }
    fn fit_bytes(&self) -> usize {
        self.metric.values().map(|v| v.len() * 8).sum::<usize>()
            + self
                .fits
                .values()
                .map(|f| f.linv.as_ref().map_or(0, |v| v.len() * 8))
                .sum::<usize>()
    }
    fn stored_bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.data.len() * 8).sum()
    }

    /// `K = Σ_P (B_P C)(B_P C)ᵀ` of the nearby fit for an `n × m` factor `c`.
    /// `k` is overwritten and exactly symmetric.
    pub fn build_k_occ(&mut self, c: &Array2<f64>, k: &mut Array2<f64>) -> Result<(), FerricError> {
        let built = self.build_k_occ_impl(c, k);
        if std::env::var_os("FERRIC_RI_K_LOCAL_DEBUG").is_some() {
            eprintln!("[ri-k-local-aux] tol {:e} {:?}", self.tol, self.report);
        }
        built
    }

    fn build_k_occ_impl(
        &mut self,
        c: &Array2<f64>,
        k: &mut Array2<f64>,
    ) -> Result<(), FerricError> {
        let n = self.nao();
        if c.nrows() != n || k.dim() != (n, n) {
            return Err(FerricError::General(format!(
                "nearby-aux K: C has {} rows and K is {:?}, expected {n} and ({n}, {n})",
                c.nrows(),
                k.dim()
            )));
        }
        k.fill(0.0);
        self.report = NearbyReport::default();
        if c.ncols() == 0 || n == 0 {
            return Ok(());
        }
        let p = product(c, &c.t().as_standard_layout().into_owned());
        let t = Stage::start("nearby-k:plan");
        let plan = self.plan(c, &p);
        t.end();
        if plan.groups.is_empty() {
            return Ok(());
        }
        let share = 0.5 * self.tol;
        let loose = self.scf && self.still_moving(c, &p);
        let allowed = if loose { LOOSE * share } else { share };
        let mut passes = 0;
        loop {
            passes += 1;
            let radius = self.radius;
            let (e, complete) = self.run(&plan, &p, radius, k)?;
            // e[r − CORE] is the energy of band r.
            let shell = |r: usize| -> f64 { e[r - CORE + 1 - SHELL..=r - CORE].iter().sum() };
            let beyond = match self.ratio {
                _ if complete => 0.0,
                Some(q) => q * shell(radius),
                None => shell(radius),
            };
            if beyond > allowed {
                // A radius that sufficed until the density moved needs little
                // more; an untried one is a guess.
                self.radius = match self.ratio {
                    Some(_) => radius + 2,
                    None => radius + RADIUS_GROWTH,
                };
                self.ratio = None;
                self.fits.clear();
                continue;
            }
            if loose && beyond > 0.5 * share && self.runs > 1 {
                // One wider build measures how far the outer shell overstates
                // the loss, so that the builds after it can be narrower and the
                // first strict one need not run twice. Not on the guess, whose
                // radius says little about the density after it.
                self.radius = radius + 2;
            }
            // The next build's radius: the smallest whose loss, measured here
            // band by band, leaves the density room to change.
            let mut loss = beyond;
            for r in (RADIUS_MIN..radius).rev() {
                loss += e[r + 1 - CORE];
                if loss > 0.5 * share {
                    break;
                }
                let outer = shell(r);
                self.radius = r;
                self.ratio = (outer > 0.0).then(|| loss / outer);
            }
            self.report.fit_error = beyond;
            self.report.factor_bound = plan.bound;
            self.report.passes = passes;
            self.report.loose = loose;
            return Ok(());
        }
    }

    /// The groups of `c cᵀ`, truncated as far as half the tolerance allows.
    fn plan(&self, c: &Array2<f64>, p: &Array2<f64>) -> Plan {
        let budget = 0.5 * self.tol;
        let (l, piv, residual) = self.local_factor(c, p, budget);
        let lists = self.group_lists(&piv);
        let bounds: Vec<Bounds> = lists.par_iter().map(|g| self.bounds(&l, g)).collect();
        let spend = if crate::df_pair::local::untruncated() {
            -1.0
        } else {
            budget - residual
        };
        let screen = self.screen(&bounds, p, spend);
        let bound = residual + screen.bound;
        let groups = lists
            .into_par_iter()
            .zip(&bounds)
            .enumerate()
            .map(|(g, (vecs, b))| self.group(&l, &piv, vecs, b, |x| screen.keeps(g, b, x)))
            .filter(|g| !g.cols.is_empty())
            .collect();
        Plan { groups, bound }
    }

    /// A local factor of the density `p = c cᵀ`, the function each column is
    /// centred on, and the bound on what the factor leaves out: the pivoted
    /// Cholesky factor, or `c` itself when that one stops too short of it.
    fn local_factor(
        &self,
        c: &Array2<f64>,
        p: &Array2<f64>,
        budget: f64,
    ) -> (Array2<f64>, Vec<usize>, f64) {
        let (l, piv) = pivoted_cholesky_of_factor(c);
        let residual = self.residual_bound(&l, p);
        if residual <= RESIDUAL_SHARE * budget {
            return (l, piv, residual);
        }
        let largest = |i: usize| {
            let col = c.column(i);
            (0..c.nrows()).fold(0, |m, mu| if col[mu].abs() > col[m].abs() { mu } else { m })
        };
        (c.to_owned(), (0..c.ncols()).map(largest).collect(), 0.0)
    }

    /// Vectors in the order of their pivots, at most [`GROUP`] to a group, none
    /// further than [`GROUP_SPAN`] from the group's first and none from another
    /// piece of the molecule: separated fragments keep the groups, and so the
    /// domains, they have alone.
    fn group_lists(&self, piv: &[usize]) -> Vec<Vec<usize>> {
        let mut order: Vec<usize> = (0..piv.len()).collect();
        let piece = |k: usize| self.piece[self.ao_atom[piv[k]]];
        order.sort_by_key(|&k| (piece(k), piv[k], k));
        let at = |k: usize| self.xyz[self.ao_atom[piv[k]]];
        let mut lists: Vec<Vec<usize>> = Vec::new();
        for k in order {
            match lists.last_mut() {
                Some(g)
                    if g.len() < GROUP
                        && piece(g[0]) == piece(k)
                        && dist(at(g[0]), at(k)) <= GROUP_SPAN =>
                {
                    g.push(k);
                }
                _ => lists.push(vec![k]),
            }
        }
        lists
    }

    /// Which parts of the half-transforms to drop for at most `spend` of
    /// `tr(P K)`.
    fn screen(&self, bounds: &[Bounds], p: &Array2<f64>, spend: f64) -> Screen {
        // The error of `r_s` in shell `s` is `2 rᵀ|P|e + rᵀ|P|r ≤ 3 rᵀ|P|e`
        // (`r ≤ e`): its weight is `3 |P| e` summed over the shell.
        let (dims, offs) = (self.obs.shell_dims(), self.obs.shell_offsets());
        let nsh = dims.len();
        let mut e = Array2::<f64>::zeros((self.nao(), bounds.len()));
        for (mut col, b) in e.columns_mut().into_iter().zip(bounds) {
            for (s, &v) in b.shell.iter().enumerate() {
                col.slice_mut(ndarray::s![offs[s]..offs[s] + dims[s]])
                    .fill(v);
            }
        }
        let pe = product(&p.mapv(f64::abs), &e);
        let weight = Array2::from_shape_fn((nsh, bounds.len()), |(s, g)| {
            3.0 * (offs[s]..offs[s] + dims[s])
                .map(|mu| pe[(mu, g)])
                .sum::<f64>()
        });
        // Columns first (they save the most work), then single parts of the
        // columns that stay, the cheapest errors first.
        let (col_cut, col_bound) = budget_cut(
            bounds.iter().zip(weight.columns()).flat_map(|(b, w)| {
                b.shell
                    .iter()
                    .zip(w)
                    .map(|(e, w)| w * e)
                    .collect::<Vec<f64>>()
            }),
            COLUMN_SHARE * spend,
        );
        let mut screen = Screen {
            weight,
            col_cut,
            pair_cut: f64::NEG_INFINITY,
            bound: 0.0,
        };
        let (pair_cut, pair_bound) = budget_cut(
            bounds.iter().enumerate().flat_map(|(g, b)| {
                let screen = &screen;
                b.pairs
                    .iter()
                    .filter(move |x| screen.keeps(g, b, x))
                    .map(move |x| screen.weight[(x.shell as usize, g)] * x.full)
            }),
            spend - col_bound,
        );
        screen.pair_cut = pair_cut;
        screen.bound = col_bound + pair_bound;
        screen
    }

    /// The group of the vectors `vecs` with the parts that `keep` keeps.
    fn group(
        &self,
        l: &Array2<f64>,
        piv: &[usize],
        vecs: Vec<usize>,
        bounds: &Bounds,
        keep: impl Fn(&PairBound) -> bool,
    ) -> Group {
        let (dims, offs) = (self.obs.shell_dims(), self.obs.shell_offsets());
        let (mut cols, mut row, mut reads) = (Vec::new(), Vec::new(), Vec::new());
        let mut in_support = vec![false; self.ao.len()];
        for x in bounds.pairs.chunk_by(|x, y| x.shell == y.shell) {
            let kept = x.iter().filter(|x| keep(x));
            let list: Vec<(u32, u32)> = kept.map(|x| (x.atom, x.id)).collect();
            if list.is_empty() {
                continue;
            }
            for &(b, _) in &list {
                in_support[b as usize] = true;
            }
            let s = x[0].shell as usize;
            cols.extend(offs[s]..offs[s] + dims[s]);
            row.resize(cols.len(), reads.len() as u32);
            reads.push(list);
        }
        let support: Vec<(usize, Vec<f64>)> = (0..self.ao.len())
            .filter(|&b| in_support[b])
            .map(|b| {
                let rows = self.ao[b].clone();
                let lb = vecs
                    .iter()
                    .flat_map(|&k| rows.clone().map(move |nu| l[(nu, k)]));
                (b, lb.collect())
            })
            .collect();
        Group {
            pivots: vecs.iter().map(|&k| piv[k]).collect(),
            band: self.bands(&support),
            vecs,
            cols,
            row,
            reads,
            support,
        }
    }

    /// The distance band of every auxiliary atom from a group's support
    /// ([`Group::band`]).
    fn bands(&self, support: &[(usize, Vec<f64>)]) -> Vec<usize> {
        let weight: Vec<f64> = support
            .iter()
            .map(|(_, lb)| lb.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        let top = weight.iter().fold(0.0f64, |a, &w| a.max(w));
        let effective = |x: [f64; 3]| {
            support
                .iter()
                .zip(&weight)
                .filter(|&(_, &w)| w > 0.0)
                .map(|((b, _), &w)| dist(x, self.xyz[*b]) + WEIGHT_LENGTH * (top / w).ln())
                .fold(f64::INFINITY, f64::min)
        };
        self.xyz
            .iter()
            .map(|&x| (effective(x).ceil() as usize).max(CORE))
            .collect()
    }

    /// A bound on `tr(P K_R)` for the density the factor leaves out, `R = C Cᵀ
    /// − L Lᵀ`: R is positive semidefinite, so `|R_λσ| ≤ r_λ r_σ` with `r_λ² =
    /// R_λλ`, and `0 ≤ tr(P K_R) ≤ vᵀ|P|v` with `v_μ = Σ_λ Q_μλ r_λ`.
    fn residual_bound(&self, l: &Array2<f64>, p: &Array2<f64>) -> f64 {
        let (dims, offs) = (self.obs.shell_dims(), self.obs.shell_offsets());
        let r: Vec<f64> = (0..dims.len())
            .map(|s| {
                (offs[s]..offs[s] + dims[s])
                    .map(|mu| {
                        let ll: f64 = l.row(mu).iter().map(|v| v * v).sum();
                        (p[(mu, mu)] - ll).max(0.0).sqrt()
                    })
                    .sum()
            })
            .collect();
        let v: Vec<f64> = (self.q.rows().into_iter().zip(dims))
            .flat_map(|(q, &d)| {
                let v: f64 = q.iter().zip(&r).map(|(q, r)| q * r).sum();
                std::iter::repeat_n(v, d)
            })
            .collect();
        p.rows()
            .into_iter()
            .zip(&v)
            .map(|(row, x)| x * row.iter().zip(&v).map(|(p, y)| p.abs() * y).sum::<f64>())
            .sum()
    }

    /// Per shell, `Σ_{ν ∈ s} ‖L_ν,g‖` .
    fn shell_norms(&self, l: &Array2<f64>, vecs: &[usize]) -> Vec<f64> {
        let (dims, offs) = (self.obs.shell_dims(), self.obs.shell_offsets());
        (0..dims.len())
            .map(|s| {
                (offs[s]..offs[s] + dims[s])
                    .map(|nu| {
                        vecs.iter()
                            .map(|&k| l[(nu, k)])
                            .map(|v| v * v)
                            .sum::<f64>()
                            .sqrt()
                    })
                    .sum()
            })
            .collect()
    }

    /// `Σ_{ν ∈ atom} Q_μν x_ν` for `μ` in `shell` (`x` summed per shell).
    fn pair_bound(&self, shell: u32, atom: u32, x: &[f64]) -> f64 {
        self.obs_shells[atom as usize]
            .clone()
            .map(|s2| self.q[(shell as usize, s2)] * x[s2])
            .sum()
    }

    /// The Schwarz bounds of a group's half-transform (`‖T_μ‖ ≤ Σ_ν Q_μν
    /// ‖L_ν,g‖`), pair by pair.
    fn bounds(&self, l: &Array2<f64>, vecs: &[usize]) -> Bounds {
        let x = self.shell_norms(l, vecs);
        let mut out = Bounds {
            pairs: Vec::new(),
            shell: vec![0.0; x.len()],
        };
        for (a, shells) in self.obs_shells.iter().enumerate() {
            for s in shells.clone() {
                for &(atom, id) in &self.partners[a] {
                    let full = self.pair_bound(s as u32, atom, &x);
                    if full > 0.0 {
                        out.shell[s] += full;
                        out.pairs.push(PairBound {
                            shell: s as u32,
                            atom,
                            id,
                            full,
                        });
                    }
                }
            }
        }
        out
    }

    /// `k ← Σ_g Z_gᵀ Z_g` with every domain at `radius`; returns the energy
    /// `tr(P K)` of each band, and whether every domain is the whole molecule.
    fn run(
        &mut self,
        plan: &Plan,
        p: &Array2<f64>,
        radius: usize,
        k: &mut Array2<f64>,
    ) -> Result<(Vec<f64>, bool), FerricError> {
        k.fill(0.0);
        self.runs += 1;
        let t = Stage::start("nearby-k:metric");
        self.make_room(self.largest_group(plan, radius));
        self.update_fits(plan, radius)?;
        t.end();
        let fits: Vec<&Fit> = plan.groups.iter().map(|g| &self.fits[&g.pivots]).collect();
        let complete = fits.iter().all(|f| f.band.iter().all(|&b| b <= radius));
        let rows: Vec<usize> = fits.iter().map(|f| f.rows(radius)).collect();
        let t = Stage::start("nearby-k:needs");
        let needs: Vec<BTreeSet<(u32, u32)>> = plan
            .groups
            .par_iter()
            .zip(&fits)
            .map(|(g, f)| Self::needs(g, f, f.rows(radius)))
            .collect();
        drop(fits);
        self.report.radius = radius;
        self.report.groups = rows.len();
        self.report.mean_aux = rows.iter().sum::<usize>() as f64 / rows.len() as f64;
        self.report.mean_cols = plan.groups.iter().map(|g| g.cols.len()).sum::<usize>() as f64
            / plan.groups.len() as f64;
        self.report.max_aux = rows.iter().copied().max().unwrap_or(0);
        let mut energies = vec![0.0; radius - CORE + 1];
        let all: BTreeSet<(u32, u32)> = needs.iter().flatten().copied().collect();
        let bytes = self.bytes_of(&all);
        self.grow(bytes.saturating_mul(FIT_SHARE) / (FIT_SHARE - 1));
        self.one_group = needs.iter().map(|n| self.bytes_of(n)).max().unwrap_or(0);
        self.trim_fits();
        let direct = bytes > self.integral_room();
        if !direct && bytes + self.stale_bytes(&all) > self.integral_room() {
            self.drop_blocks();
        }
        t.end();
        for batch in self.batches(&needs, direct) {
            if direct {
                self.drop_blocks();
            }
            let wanted = needs[batch.clone()].iter().flatten().copied().collect();
            let t = Stage::start("nearby-k:integrals");
            self.fetch(&wanted)?;
            t.end();
            let t = Stage::start("nearby-k:contract");
            self.contract(&plan.groups[batch], radius, p, k, &mut energies)?;
            t.end();
        }
        let n = k.nrows();
        for mu in 0..n {
            for nu in 0..mu {
                k[(nu, mu)] = k[(mu, nu)];
            }
        }
        self.report.stored_bytes = self.stored_bytes();
        self.report.reserved_bytes = self.charged;
        self.report.fit_bytes = self.fit_bytes();
        if direct {
            self.drop_blocks();
        }
        Ok((energies, complete))
    }

    /// The groups whose integrals are held together: all of them, or, when the
    /// integrals are `direct`, as many at a time as there is room for.
    fn batches(&self, needs: &[BTreeSet<(u32, u32)>], direct: bool) -> Vec<Range<usize>> {
        if !direct {
            return std::iter::once(0..needs.len()).collect();
        }
        let mut out: Vec<Range<usize>> = Vec::new();
        let mut held: BTreeSet<(u32, u32)> = BTreeSet::new();
        for (g, need) in needs.iter().enumerate() {
            held.extend(need);
            match out.last_mut() {
                Some(b) if self.bytes_of(&held) <= self.integral_room() => b.end = g + 1,
                _ => {
                    out.push(g..g + 1);
                    held.clone_from(need);
                }
            }
        }
        out
    }

    /// Add `Z_gᵀ Z_g` of `groups` to the lower triangle of `k` and their energy
    /// to its bands, in the order of the groups.
    fn contract(
        &self,
        groups: &[Group],
        radius: usize,
        p: &Array2<f64>,
        k: &mut Array2<f64>,
        energies: &mut [f64],
    ) -> Result<(), FerricError> {
        const LABEL: &str = "nearby-aux RI-K groups";
        let largest = groups
            .iter()
            .map(|g| {
                let f = &self.fits[&g.pivots];
                Self::group_bytes(g, f.rows(radius), f.linv.is_some())
            })
            .max()
            .unwrap_or(0);
        // One group always runs: this narrows the fan-out and refuses nothing.
        let free = ferric_core::memory::pool::global_available_bytes().unwrap_or(usize::MAX);
        let left = self.budget.bytes.saturating_sub(self.charged).min(free);
        let width = WorkerWidth::beside(largest, 0, left);
        let wave = width.live_workers(LABEL, groups.len());
        let _charge = width.charge_soft(LABEL, groups.len());
        try_ordered_waves(
            groups.len(),
            wave,
            || (),
            |_, i| {
                let g = &groups[i];
                self.group_k(g, &self.fits[&g.pivots], radius, p.view())
            },
            |i, (kg, e)| {
                let cols = &groups[i].cols;
                for (a, &mu) in cols.iter().enumerate() {
                    for (b, &nu) in cols.iter().enumerate().take(a + 1) {
                        k[(mu, nu)] += kg[(a, b)];
                    }
                }
                energies.iter_mut().zip(e).for_each(|(s, v)| *s += v);
            },
        )
    }

    /// Scratch of one [`Self::group_k`] with `nd` auxiliary functions: Z, the group's K and its partials, and
    /// the metric with its factor when that is formed again.
    fn group_bytes(g: &Group, nd: usize, factor_kept: bool) -> usize {
        let (na, ni) = (g.cols.len(), g.vecs.len());
        let metric = if factor_kept { 0 } else { 2 * nd * nd };
        8 * (nd * ni * na + (1 + ni.div_ceil(4)) * na * na + metric)
    }

    fn block_bytes(&self, id: u32, x: u32) -> usize {
        let (a, b) = self.pairs[id as usize];
        self.aux[x as usize].len() * self.ao[a as usize].len() * self.ao[b as usize].len() * 8
    }

    fn bytes_of(&self, blocks: &BTreeSet<(u32, u32)>) -> usize {
        blocks.iter().map(|&(id, x)| self.block_bytes(id, x)).sum()
    }

    /// The `(pair, auxiliary atom)` blocks a group reads.
    fn needs(g: &Group, f: &Fit, rows: usize) -> BTreeSet<(u32, u32)> {
        let ids: BTreeSet<u32> = g.reads.iter().flatten().map(|&(_, id)| id).collect();
        let atoms = || f.atoms.iter().take_while(|&&(_, r)| r < rows);
        ids.into_iter()
            .flat_map(|id| atoms().map(move |&(x, _)| (id, x)))
            .collect()
    }

    fn drop_blocks(&mut self) {
        self.blocks
            .iter_mut()
            .for_each(|b| *b = PairBlock::default());
    }

    /// Bytes held of integrals that are not in `wanted`.
    fn stale_bytes(&self, wanted: &BTreeSet<(u32, u32)>) -> usize {
        self.blocks
            .iter()
            .enumerate()
            .flat_map(|(id, b)| b.aux.iter().map(move |&(x, _)| (id as u32, x)))
            .filter(|k| !wanted.contains(k))
            .map(|(id, x)| self.block_bytes(id, x))
            .sum()
    }

    /// Compute the missing blocks of `wanted` and merge them in.
    fn fetch(&mut self, wanted: &BTreeSet<(u32, u32)>) -> Result<(), FerricError> {
        let mut missing: Vec<(usize, Vec<u32>)> = Vec::new();
        for &(id, x) in wanted {
            let held = &self.blocks[id as usize].aux;
            if held.binary_search_by_key(&x, |&(y, _)| y).is_err() {
                match missing.last_mut() {
                    Some((last, v)) if *last == id as usize => v.push(x),
                    _ => missing.push((id as usize, vec![x])),
                }
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let pool = EnginePool::from_fn(|| {
            Engine::new_3center(self.op, &self.obs, &self.dfbs, DF_ERI_PRECISION)
        })?;
        // The old blocks move into the workers, so that each is freed as soon
        // as its larger copy exists.
        let missing: Vec<(usize, Vec<u32>, PairBlock)> = missing
            .into_iter()
            .map(|(id, add)| (id, add, std::mem::take(&mut self.blocks[id])))
            .collect();
        let this = &*self;
        let merged: Vec<(usize, PairBlock)> = missing
            .into_par_iter()
            .map(|(id, add, old)| (id, pool.with(|eng| this.extend_block(eng, id, &old, &add))))
            .collect();
        for (id, blk) in merged {
            self.blocks[id] = blk;
        }
        Ok(())
    }

    /// Block `id`, `old` so far, with the auxiliary atoms `add` (ascending, none
    /// held).
    fn extend_block(&self, eng: &mut Engine, id: usize, old: &PairBlock, add: &[u32]) -> PairBlock {
        let (a, b) = self.pairs[id];
        let (ra, rb) = (&self.ao[a as usize], &self.ao[b as usize]);
        let (na, nb) = (ra.len(), rb.len());
        let mut atoms: Vec<u32> = old
            .aux
            .iter()
            .map(|&(x, _)| x)
            .chain(add.iter().copied())
            .collect();
        atoms.sort_unstable();
        let mut rows = 0usize;
        let aux: Vec<(u32, u32)> = atoms
            .iter()
            .map(|&x| {
                let at = rows as u32;
                rows += self.aux[x as usize].len();
                (x, at)
            })
            .collect();
        let mut data = vec![0.0; rows * na * nb];
        let row_of =
            |x: u32| aux[aux.binary_search_by_key(&x, |&(y, _)| y).expect("listed")].1 as usize;
        for &(x, from) in &old.aux {
            let (to, len, from) = (row_of(x), self.aux[x as usize].len(), from as usize);
            for c in 0..na * nb {
                data[c * rows + to..c * rows + to + len]
                    .copy_from_slice(&old.data[c * old.rows + from..c * old.rows + from + len]);
            }
        }
        let (dims, offs) = (self.obs.shell_dims(), self.obs.shell_offsets());
        let (dims_x, offs_x) = (self.dfbs.shell_dims(), self.dfbs.shell_offsets());
        for &x in add {
            let to = row_of(x);
            let x0 = self.aux[x as usize].start;
            for s1 in self.obs_shells[a as usize].clone() {
                for s2 in self.obs_shells[b as usize].clone() {
                    if s2 > s1 || self.q[(s1, s2)] == 0.0 {
                        continue;
                    }
                    for sp in self.aux_shells[x as usize].clone() {
                        let Some(v) = eng.compute_eri3(&self.obs, &self.dfbs, sp, s1, s2) else {
                            continue;
                        };
                        let (n1, n2) = (dims[s1], dims[s2]);
                        let (i0, j0) = (offs[s1] - ra.start, offs[s2] - rb.start);
                        let p0 = to + offs_x[sp] - x0;
                        for p in 0..dims_x[sp] {
                            for i in 0..n1 {
                                for j in 0..n2 {
                                    let val = v[(p * n1 + i) * n2 + j];
                                    data[((i0 + i) * nb + j0 + j) * rows + p0 + p] = val;
                                    if a == b {
                                        data[((j0 + j) * nb + i0 + i) * rows + p0 + p] = val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        PairBlock { aux, rows, data }
    }

    /// A [`Fit`] covering `radius` for every group; those two contractions old
    /// are dropped (an open-shell run alternates between two densities).
    fn update_fits(&mut self, plan: &Plan, radius: usize) -> Result<(), FerricError> {
        let now = self.runs;
        self.fits.retain(|_, f| f.used + 2 >= now);
        let mut todo: Vec<(&Group, Vec<usize>)> = Vec::new();
        for g in &plan.groups {
            match self.fits.get_mut(&g.pivots) {
                Some(f) if f.covers(radius) && f.linv.is_some() => f.used = now,
                Some(f) => todo.push((g, f.band.clone())),
                None => todo.push((g, g.band.clone())),
            }
        }
        if todo.is_empty() {
            return Ok(());
        }
        let keys: Vec<Vec<u32>> = todo
            .iter()
            .map(|(_, band)| {
                let mut near: Vec<u32> = (0..self.aux.len() as u32)
                    .filter(|&x| band[x as usize] <= radius && !self.aux[x as usize].is_empty())
                    .collect();
                near.sort_by_key(|&x| (band[x as usize], x));
                near
            })
            .collect();
        self.fetch_metric(&keys)?;
        // Factors of other densities go first when there is no room for these.
        // Their bands stay: a domain never depends on the memory there is.
        let size = |key: &Vec<u32>| -> usize {
            let d: usize = key.iter().map(|&x| self.aux[x as usize].len()).sum();
            8 * d * d
        };
        let sizes: Vec<usize> = keys.iter().map(size).collect();
        let room = self.fit_room();
        let mut held = self.fit_bytes();
        if held + sizes.iter().sum::<usize>() > room {
            self.fits
                .values_mut()
                .filter(|f| f.used != now)
                .for_each(|f| f.linv = None);
            held = self.fit_bytes();
        }
        let keep: Vec<bool> = sizes
            .iter()
            .map(|b| {
                let fits = held + b <= room;
                held += if fits { *b } else { 0 };
                fits
            })
            .collect();
        // A factor is charged where it is kept; the metric it is formed from is
        // the scratch.
        const LABEL: &str = "nearby-aux RI-K metric factors";
        let kept = sizes.iter().zip(&keep).filter(|&(_, &keep)| keep);
        let largest = kept.map(|(&b, _)| b).max().unwrap_or(0);
        let free = ferric_core::memory::pool::global_available_bytes()
            .unwrap_or(usize::MAX)
            .min(self.budget.bytes.saturating_sub(self.charged));
        let width = WorkerWidth::beside(largest, 0, free);
        let _charge = width.charge_soft(LABEL, keys.len());
        let mut made: Vec<Option<Array2<f64>>> = Vec::with_capacity(keys.len());
        try_ordered_waves(
            keys.len(),
            width.wave_len(LABEL, keys.len()),
            || (),
            |_, i| {
                keep[i]
                    .then(|| self.factor_of(keys[i].iter().copied()))
                    .transpose()
            },
            |_, linv| made.push(linv),
        )?;
        for (((g, band), key), linv) in todo.into_iter().zip(keys).zip(made) {
            let mut rows = 0;
            let mut atoms = Vec::with_capacity(key.len());
            let mut ends = vec![0usize; radius - CORE + 1];
            for x in key {
                atoms.push((x, rows));
                rows += self.aux[x as usize].len();
                ends[band[x as usize] - CORE..].fill(rows);
            }
            let fit = Fit {
                band,
                atoms,
                ends,
                linv,
                used: now,
            };
            self.fits.insert(g.pivots.clone(), fit);
        }
        Ok(())
    }

    /// Compute the metric blocks among the atoms of each of `keys` that are not
    /// held yet, as far as they take at most half of the metric data's room;
    /// [`metric_of`](Self::metric_of) forms the others where it reads them.
    fn fetch_metric(&mut self, keys: &[Vec<u32>]) -> Result<(), FerricError> {
        let mut blocks: BTreeSet<(u32, u32)> = BTreeSet::new();
        for key in keys {
            for &x in key {
                for &y in key {
                    if y <= x && !self.metric.contains_key(&(x, y)) {
                        blocks.insert((x, y));
                    }
                }
            }
        }
        let mut held: usize = self.metric.values().map(|v| v.len() * 8).sum();
        let room = self.fit_room() / 2;
        let blocks: Vec<(u32, u32)> = blocks
            .into_iter()
            .take_while(|&(x, y)| {
                held += 8 * self.aux[x as usize].len() * self.aux[y as usize].len();
                held <= room
            })
            .collect();
        let made: Vec<std::sync::Mutex<Vec<f64>>> =
            blocks.iter().map(|_| std::sync::Mutex::default()).collect();
        for_each_with_engine(
            blocks.len() > 8,
            blocks.len(),
            || Engine::new_2center(self.op, &self.dfbs, DF_ERI_PRECISION),
            |eng, i| -> Result<(), FerricError> {
                let (x, y) = blocks[i];
                *made[i]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    self.metric_block(eng, x as usize, y as usize);
                Ok(())
            },
        )?;
        for (key, v) in blocks.into_iter().zip(made) {
            self.metric.insert(
                key,
                v.into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
        }
        Ok(())
    }

    /// `(P|Q)`, `P` on atom `x` (rows) and `Q` on atom `y`, row-major.
    fn metric_block(&self, eng: &mut Engine, x: usize, y: usize) -> Vec<f64> {
        let (rx, ry) = (&self.aux[x], &self.aux[y]);
        let mut out = vec![0.0; rx.len() * ry.len()];
        let (dims, offs) = (self.dfbs.shell_dims(), self.dfbs.shell_offsets());
        for sp in self.aux_shells[x].clone() {
            for sq in self.aux_shells[y].clone() {
                let v = eng.compute_eri2(&self.dfbs, sp, sq);
                for p in 0..dims[sp] {
                    for q in 0..dims[sq] {
                        out[(offs[sp] - rx.start + p) * ry.len() + offs[sq] - ry.start + q] =
                            v[p * dims[sq] + q];
                    }
                }
            }
        }
        out
    }

    /// Row-major lower `Λ⁻¹` of the metric of the atoms `key`, in that order.
    /// A metric with (numerically) dependent functions keeps those that come
    /// first ([`independent_inverse_lower`]).
    fn factor_of(&self, key: impl Iterator<Item = u32>) -> Result<Array2<f64>, FerricError> {
        let key: Vec<u32> = key.collect();
        let v = self.metric_of(&key)?;
        let linv = cholesky_inverse_lower(&v).unwrap_or_else(|_| independent_inverse_lower(&v));
        drop(v);
        Ok(if linv.is_standard_layout() {
            linv
        } else {
            linv.as_standard_layout().into_owned()
        })
    }

    /// The metric of the atoms `key`, in that order.
    fn metric_of(&self, key: &[u32]) -> Result<Array2<f64>, FerricError> {
        let mut eng: Option<Engine> = None;
        let mut at = Vec::with_capacity(key.len());
        let mut n = 0;
        for &x in key {
            at.push(n);
            n += self.aux[x as usize].len();
        }
        let mut v = Array2::<f64>::zeros((n, n));
        for (i, &x) in key.iter().enumerate() {
            for (j, &y) in key.iter().enumerate() {
                if y > x {
                    continue;
                }
                let made;
                let blk = match self.metric.get(&(x, y)) {
                    Some(b) => b,
                    None => {
                        if eng.is_none() {
                            eng = Some(Engine::new_2center(self.op, &self.dfbs, DF_ERI_PRECISION)?);
                        }
                        let eng = eng.as_mut().expect("made above");
                        made = self.metric_block(eng, x as usize, y as usize);
                        &made
                    }
                };
                let ny = self.aux[y as usize].len();
                for (r, row) in blk.chunks(ny).enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        v[(at[i] + r, at[j] + c)] = val;
                        v[(at[j] + c, at[i] + r)] = val;
                    }
                }
            }
        }
        Ok(v)
    }

    /// `Z_gᵀ Z_g` over the group's columns (lower triangle in row-major
    /// order) and its energy `tr(P Z_gᵀ Z_g)` by band.
    fn group_k(
        &self,
        g: &Group,
        f: &Fit,
        radius: usize,
        p: ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Vec<f64>), FerricError> {
        let (na, ni, nd) = (g.cols.len(), g.vecs.len(), f.rows(radius));
        let mut kg = Array2::<f64>::zeros((na, na));
        let ends = &f.ends[..=radius - CORE];
        let mut energies = vec![0.0; ends.len()];
        if nd == 0 {
            return Ok((kg, energies));
        }
        let mut row_of = vec![usize::MAX; self.aux.len()];
        for &(x, r) in f.atoms.iter().take_while(|&&(_, r)| r < nd) {
            row_of[x as usize] = r;
        }
        let made;
        let linv = match &f.linv {
            Some(v) => v,
            None => {
                let atoms = f.atoms.iter().take_while(|&&(_, r)| r < nd);
                made = self.factor_of(atoms.map(|&(x, _)| x))?;
                &made
            }
        };
        let mut support: Vec<Option<&[f64]>> = vec![None; self.ao.len()];
        for (b, lb) in &g.support {
            support[*b] = Some(lb);
        }
        // Z, column-major [P][i][μ].
        let ld = nd * ni;
        let mut z = vec![0.0f64; ld * na];
        z.par_chunks_mut(ld * SOLVE_COLS)
            .zip(
                g.cols
                    .par_chunks(SOLVE_COLS)
                    .zip(g.row.par_chunks(SOLVE_COLS)),
            )
            .for_each_init(Vec::new, |tmp, (zs, (mus, rows))| {
                for ((zcol, &mu), &r) in zs.chunks_mut(ld).zip(mus).zip(rows) {
                    let reads = &g.reads[r as usize];
                    self.half_transform((mu, reads), (ni, nd), &support, &row_of, tmp, zcol);
                }
                dress(linv, nd, zs);
            });
        // K band by band: the band's rows of every (i, μ) column.
        let mut lo = 0usize;
        for (&hi, energy) in ends.iter().zip(energies.iter_mut()) {
            if hi == lo {
                continue;
            }
            // Fixed chunks of the vector index, folded in order.
            let parts: Vec<Array2<f64>> = (0..ni.div_ceil(4))
                .into_par_iter()
                .map(|c| {
                    let mut kc = Array2::<f64>::zeros((na, na));
                    for i in 4 * c..(4 * c + 4).min(ni) {
                        syrk_rows(&z[i * nd + lo..], hi - lo, ld, na, &mut kc);
                    }
                    kc
                })
                .collect();
            for kc in parts {
                for (a, &mu) in g.cols.iter().enumerate() {
                    let (row, src) = (kc.row(a), p.row(mu));
                    let mut s = 0.0;
                    for (b, &nu) in g.cols.iter().enumerate().take(a) {
                        s += row[b] * src[nu];
                        kg[(a, b)] += row[b];
                    }
                    kg[(a, a)] += row[a];
                    *energy += 2.0 * s + row[a] * src[mu];
                }
            }
            lo = hi;
        }
        Ok((kg, energies))
    }

    /// `zcol[P + nd·i] = Σ_ν (P|μν) L_νi` over the domain's `nd` rows, for
    /// `ni` vectors.
    fn half_transform(
        &self,
        (mu, reads): (usize, &[(u32, u32)]),
        (ni, nd): (usize, usize),
        support: &[Option<&[f64]>],
        row_of: &[usize],
        tmp: &mut Vec<f64>,
        zcol: &mut [f64],
    ) {
        let a = self.ao_atom[mu];
        let off = mu - self.ao[a].start;
        for &(b, id) in reads {
            let b = b as usize;
            let Some(lb) = support[b] else { continue };
            let blk = &self.blocks[id as usize];
            let first = blk
                .aux
                .iter()
                .position(|&(x, _)| row_of[x as usize] != usize::MAX);
            let last = blk
                .aux
                .iter()
                .rposition(|&(x, _)| row_of[x as usize] != usize::MAX);
            let (Some(first), Some(last)) = (first, last) else {
                continue;
            };
            let r0 = blk.aux[first].1 as usize;
            let r1 = blk.aux[last].1 as usize + self.aux[blk.aux[last].0 as usize].len();
            let (na, nb, rows) = (self.ao[a].len(), self.ao[b].len(), r1 - r0);
            // The stored block is [P][ν ∈ smaller atom][μ ∈ larger atom].
            let (start, lda) = if a >= b {
                (off * nb * blk.rows, blk.rows)
            } else {
                (off * blk.rows, blk.rows * na)
            };
            tmp.resize(rows * ni, 0.0);
            let (m, n, kk, lda) = (rows as i32, ni as i32, nb as i32, lda as i32);
            // SAFETY: column ν of A starts at `start + r0 + ν·lda` and holds
            // `rows` values inside the block (`[rows][nb][na]` or its mirror);
            // B is the `nb × ni` support block; C is `rows × ni` = `tmp`.
            unsafe {
                dgemm_(
                    c"N".as_ptr().cast(),
                    c"N".as_ptr().cast(),
                    &m,
                    &n,
                    &kk,
                    &1.0,
                    blk.data.as_ptr().add(start + r0),
                    &lda,
                    lb.as_ptr(),
                    &kk,
                    &0.0,
                    tmp.as_mut_ptr(),
                    &m,
                );
            }
            for &(x, at) in &blk.aux[first..=last] {
                let to = row_of[x as usize];
                if to == usize::MAX {
                    continue;
                }
                let (len, at) = (self.aux[x as usize].len(), at as usize - r0);
                for i in 0..ni {
                    let src = &tmp[i * rows + at..i * rows + at + len];
                    let dst = &mut zcol[i * nd + to..i * nd + to + len];
                    dst.iter_mut().zip(src).for_each(|(d, s)| *d += s);
                }
            }
        }
    }
}

/// The largest cut `t` whose dropped errors (`≤ t`) sum to at most `budget`,
/// and that sum. A negative cut drops nothing.
fn budget_cut(errors: impl Iterator<Item = f64>, budget: f64) -> (f64, f64) {
    let mut v: Vec<f64> = errors.collect();
    v.sort_unstable_by(f64::total_cmp);
    let (mut cut, mut sum, mut i) = (-1.0, 0.0, 0);
    while i < v.len() {
        // Equal errors go together: which of them stay must not depend on
        // their order.
        let j = i + v[i..].iter().take_while(|&&x| x == v[i]).count();
        let next = sum + v[i] * (j - i) as f64;
        if next > budget {
            break;
        }
        (cut, sum, i) = (v[i], next, j);
    }
    (cut, sum)
}

/// Smallest squared norm, relative to its own, of what a function adds to those
/// before it that [`independent_inverse_lower`] keeps.
const DEPENDENT: f64 = 1e-12;

/// `X`, lower triangular, for a metric `v` whose Cholesky factor breaks down:
/// Gram-Schmidt in the metric, where a function that depends on those before it
/// gets a zero row. `Xᵀ X` fits in the span of the rest, and the leading rows
/// are the factor of the leading functions, as for `Λ⁻¹`.
fn independent_inverse_lower(v: &Array2<f64>) -> Array2<f64> {
    let n = v.nrows();
    let mut x = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        let vj = v.slice(s![..j, j]);
        let mut row = Array1::<f64>::zeros(j);
        let mut left = v[(j, j)];
        if j > 0 {
            let done = x.slice(s![..j, ..j]);
            let c = done.dot(&vj);
            left -= c.dot(&c);
            row = -done.t().dot(&c);
        }
        if left <= DEPENDENT * v[(j, j)] {
            continue;
        }
        let scale = 1.0 / left.sqrt();
        x.slice_mut(s![j, ..j]).assign(&(row * scale));
        x[(j, j)] = scale;
    }
    x
}

/// `z ← Λ⁻¹ z` for the columns of `z` (`n` rows), `linv` the row-major lower
/// `Λ⁻¹`, of which the leading `n × n` part is read. Row `p` of the result
/// reads the first `p + 1` rows only.
fn dress(linv: &Array2<f64>, n: usize, z: &mut [f64]) {
    assert!(linv.is_standard_layout() && n <= linv.nrows());
    let (ni, ki, lda) = (n as i32, (z.len() / n) as i32, linv.ncols() as i32);
    // SAFETY: the row-major lower `Λ⁻¹` is the column-major upper `(Λ⁻¹)ᵀ`
    // (leading dimension `lda ≥ n`); `z` holds `ki` columns of `n` values.
    unsafe {
        dtrmm_(
            c"L".as_ptr().cast(),
            c"U".as_ptr().cast(),
            c"T".as_ptr().cast(),
            c"N".as_ptr().cast(),
            &ni,
            &ki,
            &1.0,
            linv.as_ptr(),
            &lda,
            z.as_mut_ptr(),
            &ni,
        );
    }
}

/// `k += Aᵀ A` for the `rows × n` column-major `a` (leading dimension `ld`);
/// the lower triangle in row-major order.
fn syrk_rows(a: &[f64], rows: usize, ld: usize, n: usize, k: &mut Array2<f64>) {
    assert!((n - 1) * ld + rows <= a.len());
    let (ni, kk, lda) = (n as i32, rows as i32, ld as i32);
    // SAFETY: A is `rows × n` inside `a` (asserted); the output is `n × n`.
    unsafe {
        dsyrk_(
            c"U".as_ptr().cast(),
            c"T".as_ptr().cast(),
            &ni,
            &kk,
            &1.0,
            a.as_ptr(),
            &lda,
            &1.0,
            k.as_mut_ptr(),
            &ni,
        );
    }
}

fn product(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((a.nrows(), b.ncols()));
    ferric_core::linalg::par_gemm(1.0, &a.view(), &b.view(), 0.0, &mut out);
    out
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Atoms 0-2-4 and 1-3 are two chains whatever their numbering, and atom 5
    /// is alone; a piece is found through atoms that share no pair directly.
    #[test]
    fn pieces_follow_kept_pairs_and_not_atom_order() {
        let links = [(0, 2), (2, 4), (1, 3)];
        let mut partners = vec![Vec::new(); 6];
        for (id, (a, b)) in links.into_iter().enumerate() {
            partners[a as usize].push((b, id as u32));
            partners[b as usize].push((a, id as u32));
        }
        assert_eq!(pieces(&partners), [0, 1, 0, 1, 0, 5]);
    }

    /// With a function that repeats a mix of others, the factor still whitens
    /// the rest and reproduces the metric, and its leading rows are the factor
    /// of the leading functions.
    #[test]
    fn a_dependent_function_is_left_out_of_the_fit() {
        let (n, dep) = (12, 7);
        // An SPD metric, then row and column `dep` = f1 - 2 f4.
        let m = Array2::from_shape_fn((n, n), |(i, j)| ((3 * i + 7 * j * j) % 11) as f64 - 5.0);
        let spd = m.dot(&m.t()) + Array2::<f64>::eye(n) * 3.0;
        let mut t = Array2::<f64>::eye(n);
        t[(dep, dep)] = 0.0;
        (t[(dep, 1)], t[(dep, 4)]) = (1.0, -2.0);
        let v = t.dot(&spd).dot(&t.t());
        let x = independent_inverse_lower(&v);
        assert!(x.row(dep).iter().all(|&a| a == 0.0));
        let mut one = Array2::<f64>::eye(n);
        one[(dep, dep)] = 0.0;
        let max = |a: Array2<f64>| a.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(max(x.dot(&v).dot(&x.t()) - one) < 1e-10);
        assert!(max(v.dot(&x.t()).dot(&x).dot(&v) - &v) < 1e-9);
        let lead = independent_inverse_lower(&v.slice(s![..9, ..9]).to_owned());
        assert_eq!(lead, x.slice(s![..9, ..9]));
        // On a positive definite metric it is the Cholesky one.
        assert!(
            max(independent_inverse_lower(&spd) - cholesky_inverse_lower(&spd).unwrap()) < 1e-10
        );
    }

    /// Nothing over the budget is dropped, equal errors stay or go together,
    /// and a negative budget drops nothing, zeros included.
    #[test]
    fn a_budget_cut_takes_the_cheapest_errors_whole() {
        let v = [3.0, 1.0, 1.0, 0.0, 2.0];
        assert_eq!(budget_cut(v.into_iter(), 4.5), (2.0, 4.0));
        assert_eq!(budget_cut(v.into_iter(), 1.5), (0.0, 0.0));
        assert_eq!(budget_cut(v.into_iter(), -1.0), (-1.0, 0.0));
    }
}
