//! Opt-in LOCAL build of the VV-HV localized virtual space.
//!
//! [`crate::lmp2_amplitude::build_vvhv`] (the DENSE build, the default) is
//! O(N³): a global Cholesky solve `S⁻¹ S_x`, the occupied projector
//! `C_o C_oᵀ S` as a dense product, a global eigh of the projected-minimal
//! Gram, an all-pairs Boys sweep, dense candidate Grams, a dense greedy
//! pivoted Cholesky, a global Löwdin eigh and a full `F·C_h`. This module
//! keeps that construction STEP FOR STEP and replaces each dense global
//! operation by a threshold-sparse one that is exact as its thresholds go to
//! zero.
//!
//! WHY the dense build stays the default: step 0 measured the reach of the
//! span-critical intermediates at the τ the 1e-8 construction check needs
//! (τ ≈ 1e-9) at 62-95 Bohr on n-alkanes (6-31G), so a truncated product drops
//! nothing until the chain is ≈ 2 r(τ) ≈ 140-190 Bohr long (C60-C80), and the
//! wall-clock crossover against the (constant-factor-fixed) dense build lies
//! well past C100. The local build is therefore an opt-in
//! (`VirtualSpace::Local`, CLI `[local] virtual_space = "local"`).
//!
//! Every run reports which build it used
//! ([`VirtualSpaceReport`]).

use ferric_core::basis::BasisSet;
use ferric_core::error::FerricError;
use ferric_core::linalg::{eigh_dc, Uplo};
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_scf::result::ScfResult;

use std::sync::Arc;

use ndarray::Array2;
use rayon::prelude::*;

use ferric_integrals::oneelectron::{dipole, overlap, r2_moment};

use crate::lmp2_amplitude::{
    boys_error, build_vvhv_traced_dense, canonical_orth, cross_overlap_with_minimal_atoms,
    hard_complement, solve_spd, warn_ranked_hard, HardSet, StageTimings, VvHv,
    LMP2_BOYS_MAX_SWEEPS, RANKED_DEPENDENT,
};
use crate::lmp2_certificate::CertValue;
use crate::vvhv_bsr::{
    heap_pivoted_cholesky, newton_schulz_inv_sqrt, tc2_projector, BlockCount, Bsr, Partition,
    TieRule,
};
use ferric_mo::boys::LAMBDA_BOYS_SOLVER;

/// Which VV-HV virtual-space build a local MP2 run uses.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum VirtualSpace {
    /// [`crate::lmp2_amplitude::build_vvhv`]: the dense O(N³) build (default).
    #[default]
    Dense,
    /// The threshold-sparse build of this module, with its thresholds.
    Local(LocalVvhvConfig),
}

impl VirtualSpace {
    /// The accepted spellings of [`VirtualSpace::parse_config_str`].
    pub const SPELLINGS: [&'static str; 2] = ["dense", "local"];

    /// Strict parse of the selector: `"dense"` or `"local"` (lower case),
    /// with `cfg` the thresholds of the local build. Anything else is an
    /// error, never a silent default.
    pub fn parse_config_str(s: &str, cfg: LocalVvhvConfig) -> Result<Self, String> {
        match s {
            "dense" => Ok(Self::Dense),
            "local" => Ok(Self::Local(cfg)),
            other => Err(format!(
                "virtual_space = {other:?}: expected one of {}",
                Self::SPELLINGS
                    .iter()
                    .map(|v| format!("\"{v}\""))
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    /// The selector spelling (`"dense"` / `"local"`), the inverse of
    /// [`Self::parse_config_str`].
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Dense => "dense",
            Self::Local(_) => "local",
        }
    }
}

/// Thresholds of the local VV-HV build. Every one has a trivial limit in which
/// it is a no-op ([`LocalVvhvConfig::trivial`], the exactness-anchor
/// configuration).
///
/// The split follows the design's span-critical / basis-choice
/// classification: an error in a SPAN-CRITICAL step (the occupied projector,
/// the two orthonormalizations, the final guard) moves the ε = 0 energy at
/// first order, so it is truncated at the tight `tau`; an error in a
/// BASIS-CHOICE step (the projected-minimal solve, the valence spectral
/// projector, the hard-virtual pivot Gram and Cholesky rows, the Boys pair
/// screen) only rotates the basis inside the exact virtual space, so it is
/// truncated at the loose `tau_loose`.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalVvhvConfig {
    /// Span-critical block drop threshold (Frobenius norm of an atom-group
    /// block). 0 drops nothing.
    pub tau: f64,
    /// Basis-choice block drop threshold. 0 drops nothing.
    pub tau_loose: f64,
    /// Neighbourhood radius (Bohr) of the domain-local `S⁻¹ S_x` solves:
    /// each atom group's projected minimal functions are solved in the AOs of
    /// the groups within this distance. `None` = one global solve.
    pub solve_radius_bohr: Option<f64>,
    /// Boys pair screen: pair (i, j) is not rotated in a sweep when
    /// `|q_ij| < boys_tau · |R_i − R_j|` (q_ij the dipole coupling, R the
    /// centroids); every skipped rotation then has `|θ| ≤ boys_tau`. 0 rotates
    /// every pair.
    pub boys_tau: f64,
    /// Starting basis of the valence-virtual Boys localization.
    pub valence_start: ValenceStart,
}

/// Starting basis of the valence-virtual Boys localization.
///
/// Boys stops at a sweep max |θ| < 1e-8, so its columns carry the start's
/// imprint at the ~1e-10..1e-9 level even when two starts reach the same
/// maximum (measured C4/6-31G: purified vs canonical start, same span to
/// 5e-14, columns 5.5e-10 apart, energy 1.7e-13 apart at eps = 1e-4). The
/// trivial-limit anchor compares only what is fixed to rounding (valence
/// span and Boys functional, hard columns), so it does not NEED the dense
/// start; [`LocalVvhvConfig::trivial`] keeps it so that the anchor isolates
/// the sparse stages from the start choice (the purified start is anchored
/// separately, test T-A2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValenceStart {
    /// Spectral projector (purification) + column-normalized pivoted
    /// Cholesky + Newton-Schulz Löwdin: the local route (production).
    Purified,
    /// The dense build's start: a global eigh of the projected-minimal Gram
    /// (`canonical_orth`), O(n_min³). The trivial-limit anchor configuration.
    Canonical,
}

impl Default for LocalVvhvConfig {
    /// The production thresholds (see `site/src/methods/mp2.md` for the
    /// measured justification).
    fn default() -> Self {
        Self {
            tau: 1e-9,
            tau_loose: 1e-6,
            solve_radius_bohr: Some(30.0),
            boys_tau: 1e-8,
            valence_start: ValenceStart::Purified,
        }
    }
}

impl LocalVvhvConfig {
    /// Every threshold at its no-op limit and the dense build's valence
    /// start: the local build must then reproduce the dense build (hard
    /// columns, valence span and Boys functional, energies: the exactness
    /// anchor).
    pub fn trivial() -> Self {
        Self {
            tau: 0.0,
            tau_loose: 0.0,
            solve_radius_bohr: None,
            boys_tau: 0.0,
            valence_start: ValenceStart::Canonical,
        }
    }

    /// Reject non-finite / negative thresholds and a non-positive radius.
    pub fn validate(&self) -> Result<(), FerricError> {
        let bad = |k: &str, x: f64| {
            FerricError::General(format!(
                "local VV-HV: {k} must be finite and >= 0 (got {x})"
            ))
        };
        for (k, x) in [
            ("tau", self.tau),
            ("tau_loose", self.tau_loose),
            ("boys_tau", self.boys_tau),
        ] {
            if !(x.is_finite() && x >= 0.0) {
                return Err(bad(k, x));
            }
        }
        if let Some(r) = self.solve_radius_bohr {
            if !(r.is_finite() && r > 0.0) {
                return Err(FerricError::General(format!(
                    "local VV-HV: solve_radius_bohr must be finite and > 0 (got {r})"
                )));
            }
        }
        Ok(())
    }
}

/// Sparsity counters and stage timers of one local VV-HV build (the
/// honest-measurement surface: the locality claim is these counters, so they
/// are reported, not inferred).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LocalVvhvStats {
    /// Atom groups (a heavy atom with its nearest hydrogens).
    pub n_groups: usize,
    /// Block-sparse products formed.
    pub n_products: usize,
    /// Atom-group blocks kept by the thresholds, over every truncated
    /// product and conversion.
    pub blocks_kept: u64,
    /// Atom-group blocks dropped by the thresholds, over the same operations.
    pub blocks_dropped: u64,
    /// Mean domain-local solve neighbourhood size (AOs).
    pub solve_domain_aos_mean: f64,
    /// Largest domain-local solve neighbourhood size (AOs).
    pub solve_domain_aos_max: usize,
    /// Trace-correcting purification iterations of the valence projector.
    pub purification_iterations: usize,
    /// Newton-Schulz iterations of the valence Löwdin orthogonalization.
    pub ns_iterations_valence: usize,
    /// Newton-Schulz iterations of the hard-virtual Löwdin orthogonalization.
    pub ns_iterations_hard: usize,
    /// Newton-Schulz iterations of the guard step.
    pub ns_iterations_guard: usize,
    /// Heap pops of the heap-pivoted Cholesky, summed over the valence and
    /// hard-virtual selections.
    pub heap_pops: u64,
    /// Per-atom Fock blocks diagonalized (hard-virtual pseudo-canonicalization).
    pub n_fock_atom_blocks: usize,
    /// Boys sweeps.
    pub boys_sweeps: usize,
    /// Boys pair rotations evaluated.
    pub boys_pairs_evaluated: u64,
    /// Boys pair rotations skipped by the screen.
    pub boys_pairs_screened: u64,
    /// Mean block-row fill (kept blocks per block row, as a fraction of the
    /// groups) of the final virtual coefficients.
    pub cv_row_fill_mean: f64,
    /// Largest block-row fill of the final virtual coefficients.
    pub cv_row_fill_max: f64,
    /// Wall seconds of the build (excluding the construction check).
    pub t_build_s: f64,
}

/// Which virtual-space build a run used, and its counters.
#[derive(Debug, Clone, PartialEq)]
pub enum VirtualSpaceReport {
    /// The caller supplied the space (`*_with_virtuals` entry points).
    CallerSupplied,
    /// The dense default build.
    Dense,
    /// The local build, with the thresholds it ran at and its counters.
    Local {
        /// Thresholds the build ran at.
        config: LocalVvhvConfig,
        /// Sparsity counters and timers of the build.
        stats: LocalVvhvStats,
    },
}

impl VirtualSpaceReport {
    /// Label of the build: `"caller-supplied"`, `"dense"` or `"local"`.
    pub fn build(&self) -> &'static str {
        match self {
            Self::CallerSupplied => "caller-supplied",
            Self::Dense => "dense",
            Self::Local { .. } => "local",
        }
    }

    /// `(t_spaces + t_loc) / t_corr` of a run, with `t_corr = t_spaces +
    /// t_assembly + t_solve` (the correlation stage; `t_assembly` includes
    /// `t_loc`, the reference is excluded).
    pub fn spaces_share(t: &StageTimings) -> (f64, f64) {
        let t_corr = t.t_spaces_s + t.t_assembly_s + t.t_solve_s;
        let share = if t_corr > 0.0 {
            (t.t_spaces_s + t.t_loc_s) / t_corr
        } else {
            f64::NAN
        };
        (share, t_corr)
    }

    /// The one line every amplitude-threshold LMP2 run prints: which build
    /// it used, why, and what it cost.
    pub fn log_line(&self, t: &StageTimings) -> String {
        let (share, t_corr) = Self::spaces_share(t);
        let cost = format!(
            "t_spaces {:.3} s + t_loc {:.3} s = {:.1}% of t_corr {:.3} s",
            t.t_spaces_s,
            t.t_loc_s,
            100.0 * share,
            t_corr
        );
        match self {
            Self::CallerSupplied => {
                format!("virtual space: caller-supplied VV-HV (not built here); {cost}")
            }
            Self::Dense => format!(
                "virtual space: dense VV-HV build (the default; O(N^3)). The local build \
                 ([local] virtual_space = \"local\") is opt-in because it pays off only well \
                 past ~C100. This run: {cost}"
            ),
            Self::Local { config, stats } => format!(
                "virtual space: LOCAL VV-HV build (opt-in): tau {:.0e}, tau_loose {:.0e}, \
                 solve_radius {}, boys_tau {:.0e}; blocks kept/dropped {}/{}, products {}, \
                 Newton-Schulz iters valence/hard/guard {}/{}/{}, purification iters {}, \
                 solve domain AOs mean/max {:.0}/{}, C_v row fill mean/max {:.2}/{:.2}, Boys \
                 sweeps {} (pairs evaluated/screened {}/{}); {cost}",
                config.tau,
                config.tau_loose,
                config
                    .solve_radius_bohr
                    .map_or("global".to_string(), |r| format!("{r} Bohr")),
                config.boys_tau,
                stats.blocks_kept,
                stats.blocks_dropped,
                stats.n_products,
                stats.ns_iterations_valence,
                stats.ns_iterations_hard,
                stats.ns_iterations_guard,
                stats.purification_iterations,
                stats.solve_domain_aos_mean,
                stats.solve_domain_aos_max,
                stats.cv_row_fill_mean,
                stats.cv_row_fill_max,
                stats.boys_sweeps,
                stats.boys_pairs_evaluated,
                stats.boys_pairs_screened,
            ),
        }
    }
}

impl VirtualSpaceReport {
    /// The report as result-dict fields (CLI run log `local` object, Python
    /// `local` dict): `virtual_space` (the build), `virtual_space_log` (the
    /// printed line) and `virtual_space_local` (thresholds + counters of the
    /// local build; null otherwise).
    pub fn fields(&self, t: &StageTimings) -> Vec<(&'static str, CertValue)> {
        use CertValue as V;
        let local = match self {
            Self::Local { config, stats } => V::Map(vec![
                ("tau", V::F64(config.tau)),
                ("tau_loose", V::F64(config.tau_loose)),
                ("solve_radius_bohr", config.solve_radius_bohr.into()),
                ("boys_tau", V::F64(config.boys_tau)),
                ("n_groups", V::Usize(stats.n_groups)),
                ("n_products", V::Usize(stats.n_products)),
                ("blocks_kept", V::Usize(stats.blocks_kept as usize)),
                ("blocks_dropped", V::Usize(stats.blocks_dropped as usize)),
                ("solve_domain_aos_mean", V::F64(stats.solve_domain_aos_mean)),
                ("solve_domain_aos_max", V::Usize(stats.solve_domain_aos_max)),
                (
                    "purification_iterations",
                    V::Usize(stats.purification_iterations),
                ),
                (
                    "ns_iterations_valence",
                    V::Usize(stats.ns_iterations_valence),
                ),
                ("ns_iterations_hard", V::Usize(stats.ns_iterations_hard)),
                ("ns_iterations_guard", V::Usize(stats.ns_iterations_guard)),
                ("heap_pops", V::Usize(stats.heap_pops as usize)),
                ("n_fock_atom_blocks", V::Usize(stats.n_fock_atom_blocks)),
                ("boys_sweeps", V::Usize(stats.boys_sweeps)),
                (
                    "boys_pairs_evaluated",
                    V::Usize(stats.boys_pairs_evaluated as usize),
                ),
                (
                    "boys_pairs_screened",
                    V::Usize(stats.boys_pairs_screened as usize),
                ),
                ("cv_row_fill_mean", V::F64(stats.cv_row_fill_mean)),
                ("cv_row_fill_max", V::F64(stats.cv_row_fill_max)),
                ("t_build_s", V::F64(stats.t_build_s)),
            ]),
            _ => V::Null,
        };
        vec![
            ("virtual_space", V::Str(self.build().to_string())),
            ("virtual_space_log", V::Str(self.log_line(t))),
            ("virtual_space_local", local),
        ]
    }
}

/// One local VV-HV build: the space, the AO index of every selected
/// hard virtual's label (the dense build's trace), and the
/// counters.
#[derive(Debug, Clone)]
pub struct LocalVvhv {
    /// The localized virtual space.
    pub vv: VvHv,
    /// One label per hard virtual: its atom, or the AO picked at each pivot
    /// (`HardSet`).
    pub hard_labels: Vec<usize>,
    /// Counters and timers of the build.
    pub stats: LocalVvhvStats,
}

/// Deliberate defects for the mutation tests (design T-B′). Production uses
/// [`Knobs::default`], which changes nothing.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Knobs {
    /// Truncate the occupied density projector at this τ instead of `tau`.
    pub density_tau: Option<f64>,
    /// Stop every Newton-Schulz iteration one step before convergence.
    pub ns_stop_early: bool,
    /// The pivot tie rule.
    pub tie: TieRule,
    /// The hard set.
    pub hard: HardSet,
    /// Skip the final re-projection / re-orthonormalization guard.
    pub skip_guard: bool,
    /// Add `δ · c_occ[:, j mod nocc]` to every virtual column j before the
    /// guard (an occupied leak of known size the guard must remove).
    pub occ_leak: Option<f64>,
}

impl Default for Knobs {
    fn default() -> Self {
        Self {
            density_tau: None,
            ns_stop_early: false,
            tie: TieRule::Lowest,
            hard: HardSet::AtomComplement,
            skip_guard: false,
            occ_leak: None,
        }
    }
}

/// Per column, the atom group of its largest-magnitude AO coefficient (a
/// bookkeeping partition of an orbital space; any partition is exact).
fn home_partition(c: &Array2<f64>, aop: &Arc<Partition>) -> Arc<Partition> {
    let labels: Vec<usize> = c
        .columns()
        .into_iter()
        .map(|col| {
            let mu = col
                .iter()
                .enumerate()
                .fold((0usize, -1.0f64), |b, (i, x)| {
                    if x.abs() > b.1 {
                        (i, x.abs())
                    } else {
                        b
                    }
                })
                .0;
            aop.place[mu].0
        })
        .collect();
    Partition::from_labels(&labels, aop.ngroups())
}

/// Atom groups: every heavy atom with the hydrogens nearest to it (each
/// atom its own group when there is no heavy atom). Returns the group of
/// every atom and the group count.
fn atom_groups(mol: &Molecule) -> (Vec<usize>, usize) {
    let heavy: Vec<usize> = (0..mol.atoms.len())
        .filter(|&a| mol.atoms[a].z > 1)
        .collect();
    if heavy.is_empty() {
        return ((0..mol.atoms.len()).collect(), mol.atoms.len());
    }
    let mut gid = vec![usize::MAX; mol.atoms.len()];
    for (g, &a) in heavy.iter().enumerate() {
        gid[a] = g;
    }
    for a in 0..mol.atoms.len() {
        if gid[a] == usize::MAX {
            let near = heavy
                .iter()
                .enumerate()
                .min_by(|&(_, &p), &(_, &q)| atom_dist(mol, a, p).total_cmp(&atom_dist(mol, a, q)))
                .map(|(g, _)| g)
                .expect("heavy atoms exist");
            gid[a] = near;
        }
    }
    (gid, heavy.len())
}

fn atom_dist(mol: &Molecule, a: usize, b: usize) -> f64 {
    let (p, q) = (&mol.atoms[a], &mol.atoms[b]);
    ((p.x - q.x).powi(2) + (p.y - q.y).powi(2) + (p.zpos - q.zpos).powi(2)).sqrt()
}

/// A1 (basis choice): the projected minimal functions `T = S⁻¹ S_x`. With a
/// radius, the functions of each atom group are solved in the AOs of the
/// groups within `radius` of it (`T[D, g] = S_DD⁻¹ S_x[D, g]`, zero outside
/// `D`); without one (or when every neighbourhood is the whole molecule), one
/// global solve. Blocks below `tau_loose` are dropped.
#[allow(clippy::too_many_arguments)]
fn projected_minimal(
    mol: &Molecule,
    s: &Array2<f64>,
    s_x: &Array2<f64>,
    aop: &Arc<Partition>,
    minp: &Arc<Partition>,
    atom_group: &[usize],
    cfg: &LocalVvhvConfig,
    cnt: &mut BlockCount,
    stats: &mut LocalVvhvStats,
) -> Result<Bsr, FerricError> {
    let ng = aop.ngroups();
    let mut group_atoms = vec![Vec::new(); ng];
    for (a, &g) in atom_group.iter().enumerate() {
        group_atoms[g].push(a);
    }
    let gdist = |g: usize, h: usize| -> f64 {
        group_atoms[g]
            .iter()
            .flat_map(|&a| group_atoms[h].iter().map(move |&b| (a, b)))
            .map(|(a, b)| atom_dist(mol, a, b))
            .fold(f64::INFINITY, f64::min)
    };
    let domains: Option<Vec<Vec<usize>>> = cfg.solve_radius_bohr.and_then(|r| {
        let d: Vec<Vec<usize>> = (0..ng)
            .map(|g| (0..ng).filter(|&h| gdist(g, h) <= r).collect())
            .collect();
        // every neighbourhood the whole molecule: the global solve is the same
        (!d.iter().all(|x| x.len() == ng)).then_some(d)
    });
    let nao = aop.n();
    let Some(domains) = domains else {
        let t = solve_spd(s, s_x)?;
        stats.solve_domain_aos_mean = nao as f64;
        stats.solve_domain_aos_max = nao;
        return Ok(Bsr::from_dense(
            &t,
            aop.clone(),
            minp.clone(),
            cfg.tau_loose,
            cnt,
        ));
    };
    // per minimal group: its neighbourhood solve, as blocks (row group h, g)
    let per_group: Vec<Result<(usize, Vec<(usize, Array2<f64>)>), FerricError>> = (0..ng)
        .into_par_iter()
        .map(|g| {
            let mcols = &minp.groups[g];
            if mcols.is_empty() {
                return Ok((0, Vec::new()));
            }
            let rows: Vec<usize> = domains[g]
                .iter()
                .flat_map(|&h| aop.groups[h].iter().copied())
                .collect();
            let sdd =
                Array2::from_shape_fn((rows.len(), rows.len()), |(i, j)| s[(rows[i], rows[j])]);
            let rhs =
                Array2::from_shape_fn((rows.len(), mcols.len()), |(i, j)| s_x[(rows[i], mcols[j])]);
            let x = solve_spd(&sdd, &rhs)?;
            let mut out = Vec::new();
            let mut off = 0;
            for &h in &domains[g] {
                let nh = aop.groups[h].len();
                if nh > 0 {
                    out.push((h, x.slice(ndarray::s![off..off + nh, ..]).to_owned()));
                }
                off += nh;
            }
            Ok((rows.len(), out))
        })
        .collect();
    let mut t = Bsr::zeros(aop.clone(), minp.clone());
    let (mut sum, mut max, mut n) = (0usize, 0usize, 0usize);
    for (g, res) in per_group.into_iter().enumerate() {
        let (dim, blocks) = res?;
        if dim > 0 {
            sum += dim;
            max = max.max(dim);
            n += 1;
        }
        for (h, b) in blocks {
            t.blk[h].push((g, b));
        }
    }
    stats.solve_domain_aos_mean = sum as f64 / n.max(1) as f64;
    stats.solve_domain_aos_max = max;
    for row in &mut t.blk {
        row.sort_by_key(|(g, _)| *g);
    }
    Ok(t.drop_below(cfg.tau_loose, cnt))
}

/// Screened Boys localization (design candidate F): the Jacobi sweep of
/// [`ferric_mo::boys::boys_localize`] (same pair order, same angle, same skip
/// and stop rules) with a pair screen: pair (i, j) is not rotated when
/// `|q_ij| < boys_tau · |R_i − R_j|`, q_ij = (⟨i|x|j⟩, ⟨i|y|j⟩, ⟨i|z|j⟩) and
/// R the current centroids. For a screened pair `A ≈ Σ_α (q_ii − q_jj)²/4`
/// and `|θ| ≈ |B|/(4A) ≤ |q_ij| / |R_i − R_j| < boys_tau`, so with
/// `boys_tau <= 1e-8` the screened fixed point meets the unscreened stopping
/// test. `boys_tau = 0` screens nothing and is bitwise `boys_localize` given
/// the same `d`.
///
/// `c` (nbas, n) is rotated in place; `d` are the MO dipole matrices
/// `Cᵀ dip_α C` (n, n). Returns (sweeps, pairs evaluated, pairs screened,
/// converged).
pub(crate) fn boys_screened(
    c: &mut Array2<f64>,
    d: &mut [Array2<f64>; 3],
    boys_tau: f64,
    max_iter: usize,
) -> (usize, u64, u64, bool) {
    let n = c.ncols();
    let mut ct: Array2<f64> = c.t().as_standard_layout().into_owned();
    let (mut evaluated, mut screened) = (0u64, 0u64);
    let mut converged = false;
    let mut iterations = 0;
    'outer: for _sweep in 0..max_iter {
        iterations += 1;
        let mut max_theta: f64 = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                if boys_tau > 0.0 {
                    let mut q2 = 0.0;
                    let mut r2 = 0.0;
                    for dm in d.iter() {
                        q2 += dm[(i, j)] * dm[(i, j)];
                        r2 += (dm[(i, i)] - dm[(j, j)]).powi(2);
                    }
                    if q2 < boys_tau * boys_tau * r2 {
                        screened += 1;
                        continue;
                    }
                }
                evaluated += 1;
                let mut big_a = 0.0_f64;
                let mut big_b = 0.0_f64;
                for dm in d.iter() {
                    let da = dm[(i, i)] - dm[(j, j)];
                    let oa = dm[(i, j)];
                    big_a += da * da / 4.0 - oa * oa;
                    big_b += oa * da;
                }
                let theta = f64::atan2(-big_b, big_a) / 4.0;
                if theta.abs() > max_theta {
                    max_theta = theta.abs();
                }
                if theta.abs() < 1e-12 {
                    continue;
                }
                let cos_t = theta.cos();
                let sin_t = theta.sin();
                {
                    let (mut ri, mut rj) =
                        ct.multi_slice_mut((ndarray::s![i, ..], ndarray::s![j, ..]));
                    for (x, y) in ri.iter_mut().zip(rj.iter_mut()) {
                        let ci = *x;
                        let cj = *y;
                        *x = cos_t * ci - sin_t * cj;
                        *y = sin_t * ci + cos_t * cj;
                    }
                }
                for dm in d.iter_mut() {
                    for p in 0..n {
                        let dpi = dm[(p, i)];
                        let dpj = dm[(p, j)];
                        dm[(p, i)] = cos_t * dpi - sin_t * dpj;
                        dm[(p, j)] = sin_t * dpi + cos_t * dpj;
                    }
                    for p in 0..n {
                        let dip_val = dm[(i, p)];
                        let djp = dm[(j, p)];
                        dm[(i, p)] = cos_t * dip_val - sin_t * djp;
                        dm[(j, p)] = sin_t * dip_val + cos_t * djp;
                    }
                }
            }
        }
        if max_theta < 1e-8 {
            converged = true;
            break 'outer;
        }
    }
    c.assign(&ct.t());
    (iterations, evaluated, screened, converged)
}

/// Build the VV-HV space with the local construction.
pub fn build_vvhv_local(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    cfg: &LocalVvhvConfig,
) -> Result<LocalVvhv, FerricError> {
    build_vvhv_local_with_fock(mol, obs, obs_bs, rhf, rhf.fock_r(), cfg)
}

/// [`build_vvhv_local`] with the AO Fock matrix `f_ao` that
/// pseudo-canonicalizes the hard virtuals supplied by the caller (the
/// local-build sibling of [`crate::lmp2_amplitude::build_vvhv_with_fock`]).
pub fn build_vvhv_local_with_fock(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    cfg: &LocalVvhvConfig,
) -> Result<LocalVvhv, FerricError> {
    build_vvhv_local_with(mol, obs, obs_bs, rhf, f_ao, cfg, Knobs::default())
}

/// Rotate the columns of each atom in `c` to the eigenvectors of their block
/// `cᵀ F c` (`fc` = F c; `parents` gives the atom of each column). Returns the
/// number of blocks.
fn canonicalize_by_atom(
    c: &mut Bsr,
    fc: &Bsr,
    columns: &Partition,
    parents: &[usize],
) -> Result<usize, FerricError> {
    let ng = columns.groups.len();
    let mut n_blocks = 0;
    for (g, cols) in columns.groups.iter().enumerate() {
        if cols.is_empty() {
            continue;
        }
        let mut fgg = Array2::<f64>::zeros((cols.len(), cols.len()));
        for gi in 0..ng {
            if let (Some(a), Some(b)) = (c.get(gi, g), fc.get(gi, g)) {
                ndarray::linalg::general_mat_mul(1.0, &a.t(), b, 1.0, &mut fgg);
            }
        }
        let mut by_atom: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (q, &k) in cols.iter().enumerate() {
            by_atom.entry(parents[k]).or_default().push(q);
        }
        for pos in by_atom.values() {
            let blk = Array2::from_shape_fn((pos.len(), pos.len()), |(r, c)| fgg[(pos[r], pos[c])]);
            let (_, u) = eigh_dc(&blk, Uplo::Lower)?;
            n_blocks += 1;
            for gi in 0..ng {
                if let Some(b) = c.get_mut(gi, g) {
                    let rot = b.select(ndarray::Axis(1), pos).dot(&u);
                    for (k, &q) in pos.iter().enumerate() {
                        b.column_mut(q).assign(&rot.column(k));
                    }
                }
            }
        }
    }
    Ok(n_blocks)
}

/// [`build_vvhv_local`] with the mutation knobs.
pub(crate) fn build_vvhv_local_with(
    mol: &Molecule,
    obs: &PreparedBasis,
    obs_bs: &BasisSet,
    rhf: &ScfResult,
    f_ao: &Array2<f64>,
    cfg: &LocalVvhvConfig,
    knobs: Knobs,
) -> Result<LocalVvhv, FerricError> {
    cfg.validate()?;
    let t_start = std::time::Instant::now();
    let mut stats = LocalVvhvStats::default();
    let mut cnt = BlockCount::default();

    let s = overlap(obs);
    let nao = obs.nbasis();
    let nocc_total = (mol.nelec() as usize) / 2;
    let nmo = ferric_core::orbitals::retained_mo_count(rhf.mos_r())?;
    if nmo < nao {
        // The domain solves below invert blocks of S and take every AO as a
        // candidate: neither exists once the SCF dropped a function.
        eprintln!(
            "local VV-HV: {} linearly dependent function(s) dropped by the SCF; running the \
             dense build",
            nao - nmo
        );
        let (vv, hard_labels) = build_vvhv_traced_dense(mol, obs, obs_bs, rhf, f_ao, knobs.hard)?;
        return Ok(LocalVvhv {
            vv,
            hard_labels,
            stats,
        });
    }
    let (atom_group, ng) = atom_groups(mol);
    stats.n_groups = ng;
    let a2a = obs.ao_to_atom();
    let aop = Partition::from_labels(&a2a.iter().map(|&a| atom_group[a]).collect::<Vec<_>>(), ng);
    let (s_x, nmin, min_atom) = cross_overlap_with_minimal_atoms(mol, obs, obs_bs)?;
    let minp = Partition::from_labels(
        &min_atom.iter().map(|&a| atom_group[a]).collect::<Vec<_>>(),
        ng,
    );

    // A1: projected minimal functions (domain-local solves)
    let t_b = projected_minimal(
        mol,
        &s,
        &s_x,
        &aop,
        &minp,
        &atom_group,
        cfg,
        &mut cnt,
        &mut stats,
    )?;

    // A2 (span-critical): the occupied projector from the density
    // D = C_o C_oᵀ, truncated at tau: T_v = T − D (S T). ONE dense GEMM forms
    // D; ScfResult::density_alpha is NOT used, because the SCF returns the
    // density of its last iteration and the MOs of one more diagonalization,
    // so the two differ at the convergence level (measured on C8:
    // see `density_alpha_lags_the_mos` in the anchor tests), which would put
    // the span check at that level instead of 1e-13.
    let c_occ_all = rhf.mos_r().slice(ndarray::s![.., ..nocc_total]).to_owned();
    let d_occ = Bsr::from_dense(
        &c_occ_all.dot(&c_occ_all.t()),
        aop.clone(),
        aop.clone(),
        knobs.density_tau.unwrap_or(cfg.tau),
        &mut cnt,
    );
    let s_b = Bsr::from_dense(&s, aop.clone(), aop.clone(), cfg.tau, &mut cnt);
    let st = s_b.mul(&t_b, cfg.tau, &mut cnt);
    let tv_b = t_b.axpby(
        1.0,
        &d_occ.mul(&st, cfg.tau, &mut cnt),
        -1.0,
        cfg.tau,
        &mut cnt,
    );
    let ds_b = d_occ.mul(&s_b, cfg.tau, &mut cnt);

    // ---- remaining stages: the dense construction (oracle copy) ----
    let n_l = nmin.checked_sub(nocc_total).ok_or_else(|| {
        FerricError::General(format!(
            "local VV-HV: minimal basis ({nmin}) smaller than nocc ({nocc_total})"
        ))
    })?;
    let dip_b: Vec<Bsr> = dipole(obs, [0.0, 0.0, 0.0])?
        .iter()
        .map(|m| Bsr::from_dense(m, aop.clone(), aop.clone(), cfg.tau, &mut cnt))
        .collect();
    // A3 (basis choice): the valence space is the top-n_l eigenspace of
    // O^T = T_vᵀ S T_v, taken as its spectral projector Π (trace-correcting
    // purification, tau_loose) instead of a global eigh; n_l columns of the
    // redundant set T_v Π (tau, so they stay in the virtual space) are picked
    // by greedy pivoted Cholesky on their COLUMN-NORMALIZED Gram (step 0:
    // the unnormalized selection's κ jumps 22/108/285 with size, normalized
    // stays 6-11) and Löwdin-orthonormalized by Newton-Schulz (tau).
    let cl0_b = if n_l > 0 && cfg.valence_start == ValenceStart::Canonical {
        let cl = canonical_orth(&tv_b.to_dense(), &s, n_l)?;
        let hp = home_partition(&cl, &aop);
        Some(Bsr::from_dense(&cl, aop.clone(), hp, cfg.tau, &mut cnt))
    } else if n_l > 0 {
        let stv = s_b.mul(&tv_b, cfg.tau, &mut cnt);
        let ot = tv_b.transpose().mul(&stv, cfg.tau_loose, &mut cnt);
        let (pi, it) = tc2_projector(&ot, n_l, cfg.tau_loose, &mut cnt)?;
        stats.purification_iterations = it;
        let p = tv_b.mul(&pi, cfg.tau, &mut cnt);
        let sp = s_b.mul(&p, cfg.tau, &mut cnt);
        let mut g = p.transpose().mul(&sp, cfg.tau_loose, &mut cnt);
        let dg = g.diag();
        let dmax = dg.iter().copied().fold(0.0f64, f64::max);
        let inv: Vec<f64> = dg
            .iter()
            .map(|&x| {
                if x > 1e-10 * dmax {
                    1.0 / x.sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        g.scale_rows(&inv);
        g.scale_cols(&inv);
        let (vpiv, pops) = heap_pivoted_cholesky(&g, n_l, cfg.tau_loose, knobs.tie)?;
        stats.heap_pops += pops;
        let valp = Partition::from_labels(
            &vpiv.iter().map(|&m| minp.place[m].0).collect::<Vec<_>>(),
            ng,
        );
        let mut psel = p.select_cols(&vpiv, valp);
        psel.scale_cols(&vpiv.iter().map(|&m| inv[m]).collect::<Vec<_>>());
        let oval = psel
            .transpose()
            .mul(&s_b.mul(&psel, cfg.tau, &mut cnt), cfg.tau, &mut cnt);
        let (z, nit) = newton_schulz_inv_sqrt(
            &oval,
            cfg.tau,
            knobs.ns_stop_early,
            &mut cnt,
            "valence Löwdin",
        )?;
        stats.ns_iterations_valence = nit;
        Some(psel.mul(&z, cfg.tau, &mut cnt))
    } else {
        None
    };
    // F (basis choice): screened Boys of the valence virtuals. The MO dipole
    // matrices come from the block-sparse dipole integrals; pairs whose
    // dipole coupling is below boys_tau·|R_i − R_j| are not rotated.
    let mut maximum_unconfirmed = false;
    let c_l = match cl0_b {
        Some(cl0_b) => {
            let mut d: [Array2<f64>; 3] = Default::default();
            for (x, m) in dip_b.iter().enumerate() {
                d[x] = cl0_b
                    .transpose()
                    .mul(&m.mul(&cl0_b, cfg.tau, &mut cnt), cfg.tau, &mut cnt)
                    .to_dense();
            }
            let mut cl = cl0_b.to_dense();
            let (sweeps, ev, sc, converged) =
                boys_screened(&mut cl, &mut d, cfg.boys_tau, LMP2_BOYS_MAX_SWEEPS);
            if !converged {
                // the dense build's Newton stage, from the last sweep
                let dip: [Array2<f64>; 3] = std::array::from_fn(|x| dip_b[x].to_dense());
                let end = ferric_mo::boys::boys_newton_finish(
                    &cl,
                    &dip,
                    &LAMBDA_BOYS_SOLVER,
                    ferric_mo::boys::CURVATURE_LIMITS,
                )
                .map_err(|e| boys_error("valence virtuals, local build", e))?;
                ferric_mo::boys::warn_unconfirmed_maximum(end.maximum_unconfirmed.as_deref());
                maximum_unconfirmed = end.maximum_unconfirmed.is_some();
                cl = end.orbitals;
            }
            stats.boys_sweeps = sweeps;
            stats.boys_pairs_evaluated = ev;
            stats.boys_pairs_screened = sc;
            cl
        }
        None => Array2::<f64>::zeros((nao, 0)),
    };
    let n_h = nao - nocc_total - n_l;
    let mut hard_labels = Vec::new();
    let mut hard_atom = Vec::new();
    let mut ranked_hard = None;
    let c_h = if n_h > 0 {
        // A4 (span-critical): the projector X = 1 − D S − C_l C_lᵀ S.
        let cl_b = Bsr::from_dense(
            &c_l,
            aop.clone(),
            home_partition(&c_l, &aop),
            cfg.tau,
            &mut cnt,
        );
        let cls = cl_b.mul(
            &cl_b.transpose().mul(&s_b, cfg.tau, &mut cnt),
            cfg.tau,
            &mut cnt,
        );
        let x_b = Bsr::identity(aop.clone())
            .axpby(1.0, &ds_b, -1.0, cfg.tau, &mut cnt)
            .axpby(1.0, &cls, -1.0, cfg.tau, &mut cnt);
        // A7 (span-critical): Löwdin of the selected set, by Newton-Schulz
        // on its exact Gram (tau): C_h⁰ = Sel (Selᵀ S Sel)^{-1/2}.
        let lowdin = |gram: &Bsr, cnt: &mut BlockCount| {
            newton_schulz_inv_sqrt(
                gram,
                cfg.tau,
                knobs.ns_stop_early,
                cnt,
                "hard-virtual Löwdin",
            )
        };
        let fixed = hard_complement(knobs.hard, &a2a, &s, &s_x, &min_atom);
        let fixed = fixed.and_then(|(z, parents)| {
            // A5, A6: the hard set is the atoms' own complement, projected.
            let hardp = Partition::from_labels(
                &parents.iter().map(|&a| atom_group[a]).collect::<Vec<_>>(),
                ng,
            );
            let z_b = Bsr::from_dense(&z, aop.clone(), hardp.clone(), cfg.tau, &mut cnt);
            let y_b = x_b.mul(&z_b, cfg.tau, &mut cnt);
            let sy = s_b.mul(&y_b, cfg.tau, &mut cnt);
            let o = y_b.transpose().mul(&sy, cfg.tau, &mut cnt);
            let (z, nit) = lowdin(&o, &mut cnt).map_err(|_| Some(RANKED_DEPENDENT))?;
            Ok((hardp, y_b, parents, z, nit))
        });
        ranked_hard = fixed.as_ref().err().copied().flatten();
        warn_ranked_hard(ranked_hard);
        let (hardp, sel_b, sel_parents, z, nit) = if let Ok(fixed) = fixed {
            hard_labels.clone_from(&fixed.2);
            fixed
        } else {
            // The dense build's pivoted choice: AOs with ‖x_μ‖²_S > 1e-8,
            // normalized; parent = the AO's atom.
            let sx_b = s_b.mul(&x_b, cfg.tau, &mut cnt);
            let nrm2 = x_b.col_dots(&sx_b);
            let keep: Vec<usize> = (0..nao).filter(|&c| nrm2[c] > 1e-8).collect();
            let candp = Partition::from_labels(
                &keep.iter().map(|&c| aop.place[c].0).collect::<Vec<_>>(),
                ng,
            );
            let inv: Vec<f64> = keep.iter().map(|&c| 1.0 / nrm2[c].sqrt()).collect();
            let mut xn = x_b.select_cols(&keep, candp.clone());
            xn.scale_cols(&inv);
            let mut sxn = sx_b.select_cols(&keep, candp.clone());
            sxn.scale_cols(&inv);
            // A5 (basis choice): spread weights w = 1/max(⟨r²⟩ − |⟨r⟩|², 1e-6)
            // about the ORIGIN, as the dense build (a different origin would move
            // near-tied pivots for an arithmetic reason), and the weighted Gram
            // M = W X̂ᵀ S X̂ W / w_max² truncated at tau_loose. The exact Gram
            // X̂ᵀ S X̂ (tau) is kept for the Löwdin step.
            let r2_b = Bsr::from_dense(
                &r2_moment(obs, [0.0; 3])?,
                aop.clone(),
                aop.clone(),
                cfg.tau,
                &mut cnt,
            );
            let r2v = xn.col_dots(&r2_b.mul(&xn, cfg.tau, &mut cnt));
            let dv: Vec<Vec<f64>> = dip_b
                .iter()
                .map(|m| xn.col_dots(&m.mul(&xn, cfg.tau, &mut cnt)))
                .collect();
            let w: Vec<f64> = (0..keep.len())
                .map(|k| {
                    let mut c2 = 0.0;
                    for d in &dv {
                        c2 += d[k] * d[k];
                    }
                    1.0 / (r2v[k] - c2).max(1e-6)
                })
                .collect();
            let wmax = w.iter().fold(0.0f64, |m, &x| m.max(x));
            let wr: Vec<f64> = w.iter().map(|x| x / wmax).collect();
            let gx = xn.transpose().mul(&sxn, cfg.tau, &mut cnt);
            let mut m = gx.clone();
            m.scale_rows(&wr);
            m.scale_cols(&wr);
            let m = m.drop_below(cfg.tau_loose, &mut cnt);
            // A6 (basis choice, reproduced exactly at tau_loose = 0): greedy
            // pivoted Cholesky by max-heap, the dense build's tie rule.
            let (piv, pops) = heap_pivoted_cholesky(&m, n_h, cfg.tau_loose, knobs.tie)?;
            stats.heap_pops += pops;
            hard_labels = piv.iter().map(|&p| keep[p]).collect();
            let hardp = Partition::from_labels(
                &piv.iter().map(|&p| candp.place[p].0).collect::<Vec<_>>(),
                ng,
            );
            let sel_b = xn.select_cols(&piv, hardp.clone());
            let sel_parents: Vec<usize> = piv.iter().map(|&p| a2a[keep[p]]).collect();
            let o_sel = gx.select(&piv, hardp.clone(), &piv, hardp.clone());
            let (z, nit) = lowdin(&o_sel, &mut cnt)?;
            (hardp, sel_b, sel_parents, z, nit)
        };
        stats.ns_iterations_hard = nit;
        let mut ch_b = sel_b.mul(&z, cfg.tau, &mut cnt);
        // A8 (basis choice): per-atom pseudo-canonicalization from the
        // atom-diagonal blocks F^h_AA = C_{h,A}ᵀ F C_{h,A} only (a
        // block-diagonal rotation: span and orthonormality unchanged). The
        // columns of one atom are a subset of one atom-group column block.
        let f_b = Bsr::from_dense(f_ao, aop.clone(), aop.clone(), cfg.tau, &mut cnt);
        let fc = f_b.mul(&ch_b, cfg.tau, &mut cnt);
        stats.n_fock_atom_blocks += canonicalize_by_atom(&mut ch_b, &fc, &hardp, &sel_parents)?;
        hard_atom = sel_parents;
        ch_b.to_dense()
    } else {
        Array2::<f64>::zeros((nao, 0))
    };
    let mut c_v = Array2::<f64>::zeros((nao, n_l + n_h));
    c_v.slice_mut(ndarray::s![.., ..n_l]).assign(&c_l);
    c_v.slice_mut(ndarray::s![.., n_l..]).assign(&c_h);
    if let Some(delta) = knobs.occ_leak {
        for (j, mut col) in c_v.columns_mut().into_iter().enumerate() {
            col.scaled_add(delta, &c_occ_all.column(j % nocc_total));
        }
    }
    // A9 (span-critical guard): C_v ← Löwdin((1 − D S) C_v) over the whole
    // set, at tau. In exact arithmetic the identity on an orthonormal set in
    // the virtual space (so the anchor holds); at finite tau it removes the
    // occupied leak and the non-orthogonality the truncated steps left.
    let mut cv_b = Bsr::from_dense(
        &c_v,
        aop.clone(),
        home_partition(&c_v, &aop),
        cfg.tau,
        &mut cnt,
    );
    if !knobs.skip_guard && n_l + n_h > 0 {
        let leak = d_occ.mul(&s_b.mul(&cv_b, cfg.tau, &mut cnt), cfg.tau, &mut cnt);
        let p = cv_b.axpby(1.0, &leak, -1.0, cfg.tau, &mut cnt);
        let o = p
            .transpose()
            .mul(&s_b.mul(&p, cfg.tau, &mut cnt), cfg.tau, &mut cnt);
        let (z, nit) =
            newton_schulz_inv_sqrt(&o, cfg.tau, knobs.ns_stop_early, &mut cnt, "guard Löwdin")?;
        stats.ns_iterations_guard = nit;
        cv_b = p.mul(&z, cfg.tau, &mut cnt);
    }
    let (fill_mean, fill_max) = cv_b.row_fill();
    stats.cv_row_fill_mean = fill_mean;
    stats.cv_row_fill_max = fill_max;
    let c_vloc = cv_b.to_dense();

    stats.n_products = cnt.products;
    stats.blocks_kept = cnt.kept;
    stats.blocks_dropped = cnt.dropped;
    stats.t_build_s = t_start.elapsed().as_secs_f64();
    Ok(LocalVvhv {
        vv: VvHv {
            c_vloc,
            n_valence: n_l,
            n_hard: n_h,
            maximum_unconfirmed,
            hard_atom,
            ranked_hard,
        },
        hard_labels,
        stats,
    })
}

#[cfg(test)]
#[path = "vvhv_local_anchor.rs"]
pub(crate) mod anchor;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_space_parse_is_strict() {
        assert_eq!(
            VirtualSpace::parse_config_str("dense", LocalVvhvConfig::default()),
            Ok(VirtualSpace::Dense)
        );
        assert_eq!(
            VirtualSpace::parse_config_str("local", LocalVvhvConfig::trivial()),
            Ok(VirtualSpace::Local(LocalVvhvConfig::trivial()))
        );
        for bad in ["Dense", "LOCAL", "sparse", ""] {
            assert!(VirtualSpace::parse_config_str(bad, LocalVvhvConfig::default()).is_err());
        }
        assert_eq!(VirtualSpace::default(), VirtualSpace::Dense);
    }

    #[test]
    fn local_config_validation_rejects_bad_values() {
        assert!(LocalVvhvConfig::default().validate().is_ok());
        assert!(LocalVvhvConfig::trivial().validate().is_ok());
        for c in [
            LocalVvhvConfig {
                tau: -1.0,
                ..LocalVvhvConfig::default()
            },
            LocalVvhvConfig {
                tau_loose: f64::NAN,
                ..LocalVvhvConfig::default()
            },
            LocalVvhvConfig {
                boys_tau: f64::INFINITY,
                ..LocalVvhvConfig::default()
            },
            LocalVvhvConfig {
                solve_radius_bohr: Some(0.0),
                ..LocalVvhvConfig::default()
            },
        ] {
            assert!(c.validate().is_err(), "{c:?}");
        }
    }

    #[test]
    fn log_line_names_the_build_and_the_share() {
        let t = StageTimings {
            t_spaces_s: 1.0,
            t_loc_s: 0.5,
            t_assembly_s: 2.0,
            t_solve_s: 1.0,
            t_reference_s: 9.0,
        };
        let l = VirtualSpaceReport::Dense.log_line(&t);
        assert!(l.contains("dense VV-HV build"), "{l}");
        assert!(l.contains("37.5% of t_corr 4.000 s"), "{l}");
        let l = VirtualSpaceReport::Local {
            config: LocalVvhvConfig::default(),
            stats: LocalVvhvStats::default(),
        }
        .log_line(&t);
        assert!(
            l.contains("LOCAL VV-HV build") && l.contains("tau 1e-9"),
            "{l}"
        );
    }
}
