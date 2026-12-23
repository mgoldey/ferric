//! What one iteration of the DF-guess pre-stage costs against one exact
//! J/K iteration, estimated before either runs.
//!
//! The pre-stage ([`crate::ladder::solve_rhf_with_df_guess`]) only pays for
//! itself when a fitted iteration is much cheaper than a four-centre one. That
//! holds for small, dense systems in large or diffuse bases (benzene/aDZ: a
//! fitted J/K build ~1% of an exact one) and fails for large, sparse ones in
//! small bases, where Schwarz screening makes the direct build grow roughly
//! quadratically while the fitted exchange contraction grows as
//! `naux·nbf²·nocc`. See
//! [`PreStageCost`](crate::df_guess_cost::PreStageCost) for the two work
//! counts and
//! [`PreStageCost::policy`](crate::df_guess_cost::PreStageCost::policy) for
//! the measurements behind the thresholds.

use crate::screening::SchwarzBounds;
use ferric_core::mol::Molecule;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::shell_pairs::{packed_len, Triangle};

/// The two work counts the pre-stage decision compares.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreStageCost {
    /// Schwarz-surviving shell quartets of the exact J/K build, each weighted
    /// by its function count (`Σ nf_P nf_Q nf_R nf_S` over canonical
    /// quartets with `Q_PQ · Q_RS ≥ thresh`). Primitive counts are left out:
    /// weighting by them put cc-pVDZ and def2-SVP dodecane, whose measured
    /// exact builds differ by 1.3x, 35x apart.
    pub exact_work: f64,
    /// Floating-point work of one fitted exchange build:
    /// `naux · nbf² · nocc` (the half-transform and the contraction).
    pub fitted_work: f64,
}

impl PreStageCost {
    /// `fitted_work / exact_work`: the larger, the less a fitted iteration
    /// saves against an exact one.
    pub fn ratio(&self) -> f64 {
        if self.exact_work > 0.0 {
            self.fitted_work / self.exact_work
        } else {
            f64::INFINITY
        }
    }

    /// How a defaulted pre-stage runs for this [`ratio`](Self::ratio):
    /// [`PreStagePolicy::Tight`] below [`TIGHT_BELOW`],
    /// [`PreStagePolicy::Skip`] above [`SKIP_ABOVE`],
    /// [`PreStagePolicy::Loose`] between.
    ///
    /// MEASURED 2026-12-19 (4 threads, exact J/K, PBE0 unless marked HF; the
    /// fitted/exact column is one fitted J/K build over one exact one, both
    /// from the run's own timing table):
    ///
    /// | system                    | ratio | fitted/exact | guess on | guess off |
    /// |---------------------------|------:|-------------:|---------:|----------:|
    /// | benzene aug-cc-pVDZ HF    |   2.5 |        0.046 |   5.48 s |    7.49 s |
    /// | benzene def2-TZVP         |   1.9 |        0.030 |   9.87 s |   12.59 s |
    /// | dodecane cc-pVDZ HF       |  11.8 |        0.038 |  19.53 s |   38.15 s |
    /// | dodecane def2-SVP         |  16.7 |        0.046 |  15.85 s |   31.87 s |
    /// | C24H50 cc-pVDZ HF         |  34.7 |        0.078 | 107.85 s |  188.49 s |
    /// | (H2O)8 def2-SVP           |  45.4 |        0.080 |   6.54 s |    6.75 s |
    /// | (H2O)16 def2-SVP          |   161 |        0.24  |  18.91 s |   18.14 s |
    /// | (H2O)24 def2-SVP          |   349 |        0.45  |  46.56 s |   39.75 s |
    /// | (H2O)32 def2-SVP          |   608 |        0.66  |  97.04 s |   75.62 s |
    /// | (H2O)48 def2-SVP          |  1344 |        1.24  | 313.10 s |  187.79 s |
    ///
    /// The "guess on" column is the pre-stage before this policy (tight, on
    /// the production grid); the water chains ran a flat 75x302 grid. A
    /// fitted iteration saves about half an exact one per iteration spent
    /// (loose: 8 fitted iterations for 6 exact ones saved), so the pre-stage
    /// pays while fitted/exact stays below ~0.6. `log(fitted/exact)` follows
    /// `0.57·log(ratio)` to within a factor 1.5 on these ten systems, which
    /// puts fitted/exact = 0.5 near ratio 500. Running to the stall point
    /// (4 more fitted iterations for 1 exact one) pays below ~0.25: with the
    /// pre-stage on its coarse grid, tight beat loose at 16 waters (13.73 s
    /// vs 14.11 s) and on dodecane/def2-SVP (15.31 s vs 19.05 s), and lost at
    /// 24 waters (38.16 s vs 36.16 s). Loose at 32 waters was 73.99 s against
    /// 75.62 s with no pre-stage, so the skip there gives up nothing.
    pub fn policy(&self) -> PreStagePolicy {
        let r = self.ratio();
        if r > SKIP_ABOVE {
            PreStagePolicy::Skip(format!(
                "estimated not to pay: a fitted J/K build costs about as much as an exact one \
                 here (work ratio {r:.0} > {SKIP_ABOVE:.0}); set [scf] df_guess = true to run it"
            ))
        } else if r < TIGHT_BELOW {
            PreStagePolicy::Tight
        } else {
            PreStagePolicy::Loose
        }
    }
}

/// [`PreStageCost::ratio`] below which the pre-stage runs to its stall point.
pub const TIGHT_BELOW: f64 = 200.0;
/// [`PreStageCost::ratio`] above which a defaulted pre-stage is skipped.
pub const SKIP_ABOVE: f64 = 500.0;

/// How the DF-guess pre-stage runs ([`PreStageCost::policy`]).
#[derive(Debug, Clone, PartialEq)]
pub enum PreStagePolicy {
    /// To the fitted Fock's stall point (the caller's own thresholds).
    Tight,
    /// To the loosened gate (three orders looser on the density).
    Loose,
    /// Not at all, for the reason given.
    Skip(String),
}

/// Number of auxiliary functions of `aux` (a bundled fitting set) on `mol`,
/// or `None` when it does not load or misses an element.
pub fn aux_function_count(mol: &Molecule, aux: &str) -> Option<usize> {
    let set = ferric_core::basis::bundled(aux).ok()?;
    let mut n = 0usize;
    for a in &mol.atoms {
        for sh in set.for_element(a.z)? {
            let l = sh.l as usize;
            n += if sh.pure {
                2 * l + 1
            } else {
                (l + 1) * (l + 2) / 2
            };
        }
    }
    Some(n)
}

/// Estimate [`PreStageCost`] for a closed-shell SCF with `nocc` doubly
/// occupied orbitals on `prep`/`bounds`, fitted on `naux` functions and
/// screened at `thresh`.
///
/// The exact count sorts the shell pairs by their Schwarz factor, so every
/// pair's surviving partners are a prefix of that order: `O(npair log npair)`
/// time and `O(npair)` memory, far below one Fock build.
pub fn estimate(
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    nocc: usize,
    naux: usize,
    thresh: f64,
) -> PreStageCost {
    let dims = prep.shell_dims();
    let nsh = dims.len().min(bounds.nshells);
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(packed_len(nsh));
    for (p, q) in Triangle::Lower.pairs(nsh) {
        let qpq = bounds.q[[p, q]];
        if qpq <= 0.0 {
            continue;
        }
        let w = (dims[p] * dims[q]) as f64;
        pairs.push((qpq, w));
    }
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut prefix = Vec::with_capacity(pairs.len() + 1);
    prefix.push(0.0f64);
    let mut acc = 0.0;
    for &(_, w) in &pairs {
        acc += w;
        prefix.push(acc);
    }
    let mut exact = 0.0;
    for &(qa, wa) in &pairs {
        // Partners kb with qa·qb ≥ thresh form the prefix [0, k).
        let cut = thresh / qa;
        let k = pairs.partition_point(|&(qb, _)| qb >= cut);
        exact += wa * prefix[k];
    }
    let nbf = prep.nbasis() as f64;
    PreStageCost {
        // Each unordered quartet was counted twice.
        exact_work: 0.5 * exact,
        fitted_work: naux as f64 * nbf * nbf * nocc as f64,
    }
}
