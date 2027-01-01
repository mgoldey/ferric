//! Heat-bath selected CI (HCI) with a deterministic Epstein–Nesbet PT2.
//!
//! PROTOTYPE (branch `proto/hci-pt2`): no CLI kind, no Python binding, no
//! book section yet. See `reference/hci/README.md` for the measurements and
//! the go/no-go note.
//!
//! The method (Holmes, Tubman, Umrigar, JCTC 12, 3674 (2016); the
//! deterministic PT2 is the one of Sharma, Holmes, Jeanmairet, Alavi,
//! Umrigar, JCTC 13, 1595 (2017)):
//!
//! 1. Start from one determinant `D_0` (the aufbau determinant of the
//!    supplied orbitals unless the caller names another).
//! 2. Diagonalize `H` in the current space `V` for the lowest root `c`.
//! 3. Add to `V` every determinant `D_a` reached by a single or double
//!    excitation from some `D_i` in `V` with `|H_ai c_i| > eps1`. For doubles
//!    `|H_ai| = |(ri|sj) - (rj|si)|` (same spin) or `|(ri|sj)|` (opposite
//!    spin) does not depend on the determinant, so the integrals of each
//!    occupied pair `(i, j)` are pre-sorted by magnitude ([`HeatBath`]) and
//!    the loop over `(r, s)` stops at the first element below
//!    `eps1 / |c_i|`; the cost per determinant is the number of
//!    determinants it actually selects, not the number of excitations.
//!    Singles are checked one by one.
//! 4. Repeat from 2 until a pass adds nothing.
//!
//! The variational energy is `E_var`. The Epstein–Nesbet correction over the
//! determinants `D_a` outside `V` is
//!
//! ```text
//! E_PT2 = sum_{a not in V}  ( sum_{i in V, |H_ai c_i| > eps2} H_ai c_i )^2
//!                           / ( E_var - H_aa ),
//! ```
//!
//! evaluated exactly (no sampling) from the same sorted lists. With
//! `eps2 = 0` it is the full second-order correction of the space.
//! `E_var + E_PT2` is extrapolated against `E_PT2 -> 0` by [`extrapolate`].
//!
//! ## Conventions
//!
//! * A determinant is an α/β pair of `u64` strings ([`Det`], bit `p` =
//!   active orbital `p`), the same strings as [`crate::strings`], so an
//!   active space holds at most [`crate::strings::MAX_ACTIVE_ORBITALS`]
//!   orbitals. Phases and matrix elements are those of
//!   [`crate::hamiltonian::general_element`] (α string before β string,
//!   ascending orbitals); a test compares every generated element with it.
//! * Energies include `ints.e_core`, so `E_var` at `eps1 = 0` on a full
//!   window is [`crate::CasCiResult::e_total`].
//! * Selection is by `Ms = (n_alpha - n_beta) / 2` only. Heat-bath
//!   selection is not spin-adapted, so a singlet's space is generally not
//!   spin-complete and `<S^2>` is not 0; [`HciConfig::spin_complete`] adds,
//!   for each selected determinant, every determinant with the same
//!   spatial occupation pattern (which makes `P S^2 P = S^2`, so a
//!   singlet root is exactly a singlet), at the price of a larger space.
//!
//! ## Not implemented
//!
//! * Point-group symmetry, excited states, RDMs, and use as a CASSCF
//!   solver (no 1-/2-RDM from the selected wavefunction yet).
//! * Stochastic or semistochastic PT2 (the deterministic PT2 holds the
//!   whole set `{D_a}` in memory; [`HciConfig::pt2_batches`] bounds that at
//!   the price of repeating the enumeration).
//! * Distributed memory. The Hamiltonian is stored sparse in memory
//!   ([`HciConfig::max_h_nnz`] refuses a build past the cap).

use crate::davidson::{davidson_lowest_from, lowest_root, CiDavidsonResult};
use crate::hamiltonian::diagonal_element;
use crate::integrals::ActiveSpaceIntegrals;
use crate::strings::{enumerate_strings, occupied_orbitals, phase_below, MAX_ACTIVE_ORBITALS};
use ferric_core::FerricError;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Determinants and hashing
// ---------------------------------------------------------------------------

/// A determinant: α and β occupation strings over the active orbitals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Det {
    /// α occupation string (bit `p` set = orbital `p` occupied).
    pub alpha: u64,
    /// β occupation string.
    pub beta: u64,
}

/// Hasher for [`Det`] keys: one multiply-rotate per word and a final
/// avalanche. Bit strings differ in high bits as often as in low ones, which
/// a bare multiplicative hash maps to colliding buckets.
#[derive(Default, Clone, Copy)]
pub struct DetHasher(u64);

impl Hasher for DetHasher {
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type Build = BuildHasherDefault<DetHasher>;
type DetMap<V> = HashMap<Det, V, Build>;
type DetSet = HashSet<Det, Build>;

#[inline]
fn bit(p: usize) -> u64 {
    1u64 << p
}

// ---------------------------------------------------------------------------
// Deliberate faults (test hook)
// ---------------------------------------------------------------------------

/// A deliberately wrong Slater–Condon rule, for mutation tests only.
///
/// Every variant other than [`Fault::None`] corrupts one phase factor or one
/// integral of the Hamiltonian this module builds, so a test can show that
/// its exactness anchor (`eps1 = 0` reproduces FCI) responds to it. Nothing
/// outside `tests/hci.rs` sets one.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fault {
    /// The correct Hamiltonian.
    #[default]
    None,
    /// Single excitation `i -> a`: the creation phase counts the electrons
    /// below `a` in the string that still holds `i`.
    SinglePhase,
    /// Single excitation: `+ (ap|pi)` instead of `- (ap|pi)` over the
    /// same-spin spectators.
    SingleExchangeSign,
    /// Same-spin double: the second annihilation phase is counted in the
    /// string that still holds the first orbital.
    SameSpinDoublePhase,
    /// Opposite-spin double: the β creation phase is counted in the string
    /// that still holds the annihilated β orbital.
    OppositeSpinPhase,
    /// Same-spin double: `(ai|bj) + (aj|bi)` instead of `-`.
    SameSpinExchangeSign,
    /// Opposite-spin double: `(aj|bi)` instead of `(ai|bj)`.
    OppositeSpinIntegral,
}

// ---------------------------------------------------------------------------
// Sorted double-excitation tables
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Entry {
    /// First created orbital (α for the opposite-spin lists).
    a: u8,
    /// Second created orbital (β for the opposite-spin lists).
    b: u8,
    /// `<D'|H|D>` up to the phase.
    v: f64,
}

/// Double-excitation integrals sorted by magnitude, per occupied pair.
///
/// * `opposite[i * n + j]`: α `i` and β `j` removed; entries `(a, b)` with
///   `v = (ai|bj)`.
/// * `same[i * n + j]` (`i < j`): two same-spin orbitals removed; entries
///   `a < b` with `v = (ai|bj) - (aj|bi)`.
///
/// Each list is sorted by `|v|` descending (ties by `(a, b)`, so the order
/// does not depend on the thread count) and holds no zero. Entries whose
/// created orbitals coincide with a removed one are left out.
#[derive(Debug, Clone)]
pub struct HeatBath {
    n: usize,
    opposite: Vec<Vec<Entry>>,
    same: Vec<Vec<Entry>>,
}

fn sort_entries(v: &mut [Entry]) {
    v.sort_by(|x, y| {
        y.v.abs()
            .partial_cmp(&x.v.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(x.a.cmp(&y.a))
            .then(x.b.cmp(&y.b))
    });
}

impl HeatBath {
    /// Build the sorted lists from the active-space integrals.
    pub fn new(ints: &ActiveSpaceIntegrals, fault: Fault) -> Self {
        let n = ints.n_active;
        let opposite: Vec<Vec<Entry>> = (0..n * n)
            .into_par_iter()
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                let mut l = Vec::with_capacity((n - 1) * (n - 1));
                for a in 0..n {
                    for b in 0..n {
                        if a == i || b == j {
                            continue;
                        }
                        let v = if fault == Fault::OppositeSpinIntegral {
                            ints.g(a, j, b, i)
                        } else {
                            ints.g(a, i, b, j)
                        };
                        if v != 0.0 {
                            l.push(Entry {
                                a: a as u8,
                                b: b as u8,
                                v,
                            });
                        }
                    }
                }
                sort_entries(&mut l);
                l
            })
            .collect();
        let same: Vec<Vec<Entry>> = (0..n * n)
            .into_par_iter()
            .map(|ij| {
                let (i, j) = (ij / n, ij % n);
                if i >= j {
                    return Vec::new();
                }
                let mut l = Vec::new();
                for a in 0..n {
                    for b in a + 1..n {
                        if a == i || a == j || b == i || b == j {
                            continue;
                        }
                        let ex = ints.g(a, j, b, i);
                        let v = if fault == Fault::SameSpinExchangeSign {
                            ints.g(a, i, b, j) + ex
                        } else {
                            ints.g(a, i, b, j) - ex
                        };
                        if v != 0.0 {
                            l.push(Entry {
                                a: a as u8,
                                b: b as u8,
                                v,
                            });
                        }
                    }
                }
                sort_entries(&mut l);
                l
            })
            .collect();
        HeatBath { n, opposite, same }
    }

    /// Total number of stored entries.
    pub fn n_entries(&self) -> usize {
        self.opposite.iter().map(Vec::len).sum::<usize>()
            + self.same.iter().map(Vec::len).sum::<usize>()
    }
}

// ---------------------------------------------------------------------------
// Hamiltonian kernel: connected determinants with their matrix elements
// ---------------------------------------------------------------------------

/// Generates the determinants connected to a given one by `H`, with their
/// Slater–Condon matrix elements, in order of decreasing double-excitation
/// magnitude per pair (so a caller can stop early).
pub struct HciKernel<'a> {
    ints: &'a ActiveSpaceIntegrals,
    tab: HeatBath,
    fault: Fault,
}

impl<'a> HciKernel<'a> {
    /// Kernel over `ints` with the sorted lists built (`fault` is
    /// [`Fault::None`] outside mutation tests).
    pub fn new(ints: &'a ActiveSpaceIntegrals, fault: Fault) -> Self {
        HciKernel {
            ints,
            tab: HeatBath::new(ints, fault),
            fault,
        }
    }

    /// The sorted tables.
    pub fn tables(&self) -> &HeatBath {
        &self.tab
    }

    /// Diagonal element including `e_core`.
    pub fn diagonal(&self, d: Det) -> f64 {
        self.ints.e_core
            + diagonal_element(
                self.ints,
                &occupied_orbitals(d.alpha),
                &occupied_orbitals(d.beta),
            )
    }

    /// Phase of moving one electron `i -> a` in string `s`.
    #[inline]
    fn move_phase(&self, s: u64, i: usize, a: usize) -> f64 {
        let first = phase_below(s, i);
        if self.fault == Fault::SinglePhase {
            first * phase_below(s, a)
        } else {
            first * phase_below(s & !bit(i), a)
        }
    }

    /// Single excitation `i -> a` in string `s`, with `other` the other
    /// spin's string.
    fn single(&self, s: u64, other: u64, i: usize, a: usize) -> f64 {
        let ints = self.ints;
        let mut val = ints.h[(a, i)];
        let mut m = s & !bit(i);
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            let ex = ints.g(a, p, p, i);
            val += ints.g(a, i, p, p)
                + if self.fault == Fault::SingleExchangeSign {
                    ex
                } else {
                    -ex
                };
        }
        let mut m = other;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            val += ints.g(a, i, p, p);
        }
        self.move_phase(s, i, a) * val
    }

    /// Phase of the same-spin double `i<j -> a<b` in string `s`.
    #[inline]
    fn same_phase(&self, s: u64, i: usize, j: usize, a: usize, b: usize) -> f64 {
        let mut t = s;
        let mut ph = phase_below(t, i);
        t &= !bit(i);
        ph *= if self.fault == Fault::SameSpinDoublePhase {
            phase_below(s, j)
        } else {
            phase_below(t, j)
        };
        t &= !bit(j);
        ph *= phase_below(t, b);
        t |= bit(b);
        ph * phase_below(t, a)
    }

    /// Call `f(target, H_target,d)` for every determinant connected to `d`
    /// by a single or double excitation whose matrix element exceeds
    /// `cutoff` in magnitude (`cutoff = 0` skips only exact zeros).
    pub fn connections<F: FnMut(Det, f64)>(&self, d: Det, cutoff: f64, f: &mut F) {
        let n = self.tab.n;
        let full = if n >= 64 { u64::MAX } else { bit(n) - 1 };
        let occ_a = occupied_orbitals(d.alpha);
        let occ_b = occupied_orbitals(d.beta);
        let free_a = full & !d.alpha;
        let free_b = full & !d.beta;

        // Singles.
        for &i in &occ_a {
            let mut m = free_a;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                m &= m - 1;
                let h = self.single(d.alpha, d.beta, i, a);
                if h.abs() > cutoff {
                    f(
                        Det {
                            alpha: d.alpha ^ bit(i) ^ bit(a),
                            beta: d.beta,
                        },
                        h,
                    );
                }
            }
        }
        for &i in &occ_b {
            let mut m = free_b;
            while m != 0 {
                let a = m.trailing_zeros() as usize;
                m &= m - 1;
                let h = self.single(d.beta, d.alpha, i, a);
                if h.abs() > cutoff {
                    f(
                        Det {
                            alpha: d.alpha,
                            beta: d.beta ^ bit(i) ^ bit(a),
                        },
                        h,
                    );
                }
            }
        }

        // Same-spin doubles.
        for (s, occ, is_alpha) in [(d.alpha, &occ_a, true), (d.beta, &occ_b, false)] {
            for x in 0..occ.len() {
                for y in x + 1..occ.len() {
                    let (i, j) = (occ[x], occ[y]);
                    for e in &self.tab.same[i * n + j] {
                        if e.v.abs() <= cutoff {
                            break;
                        }
                        let (a, b) = (e.a as usize, e.b as usize);
                        if s & (bit(a) | bit(b)) != 0 {
                            continue;
                        }
                        let h = self.same_phase(s, i, j, a, b) * e.v;
                        let t = s ^ bit(i) ^ bit(j) ^ bit(a) ^ bit(b);
                        f(
                            if is_alpha {
                                Det {
                                    alpha: t,
                                    beta: d.beta,
                                }
                            } else {
                                Det {
                                    alpha: d.alpha,
                                    beta: t,
                                }
                            },
                            h,
                        );
                    }
                }
            }
        }

        // Opposite-spin doubles.
        for &i in &occ_a {
            for &j in &occ_b {
                for e in &self.tab.opposite[i * n + j] {
                    if e.v.abs() <= cutoff {
                        break;
                    }
                    let (a, b) = (e.a as usize, e.b as usize);
                    if d.alpha & bit(a) != 0 || d.beta & bit(b) != 0 {
                        continue;
                    }
                    let pa = phase_below(d.alpha, i) * phase_below(d.alpha & !bit(i), a);
                    let pb = phase_below(d.beta, j)
                        * if self.fault == Fault::OppositeSpinPhase {
                            phase_below(d.beta, b)
                        } else {
                            phase_below(d.beta & !bit(j), b)
                        };
                    f(
                        Det {
                            alpha: d.alpha ^ bit(i) ^ bit(a),
                            beta: d.beta ^ bit(j) ^ bit(b),
                        },
                        pa * pb * e.v,
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sparse Hamiltonian over the selected space
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct Row {
    cols: Vec<u32>,
    vals: Vec<f64>,
}

/// Off-diagonal part of `H` over the selected determinants, one row per
/// determinant, grown in place when determinants are appended.
struct SparseH {
    rows: Vec<Row>,
    diag: Vec<f64>,
    nnz: usize,
}

impl SparseH {
    fn new() -> Self {
        SparseH {
            rows: Vec::new(),
            diag: Vec::new(),
            nnz: 0,
        }
    }

    /// Append `new` (already inserted into `index`, at positions
    /// `self.rows.len() ..`). Rows of the new determinants are built from
    /// their own connections; their entries into the old determinants are
    /// transposed into the old rows, so old rows are never rebuilt.
    fn extend(&mut self, kernel: &HciKernel<'_>, new: &[Det], index: &DetMap<u32>, h_tol: f64) {
        let n_old = self.rows.len();
        let built: Vec<(Row, f64)> = new
            .par_iter()
            .map(|&d| {
                let mut row = Row::default();
                kernel.connections(d, h_tol, &mut |t, h| {
                    if let Some(&j) = index.get(&t) {
                        row.cols.push(j);
                        row.vals.push(h);
                    }
                });
                (row, kernel.diagonal(d))
            })
            .collect();
        for (row, dg) in built {
            self.nnz += row.cols.len();
            self.rows.push(row);
            self.diag.push(dg);
        }
        let (old, newer) = self.rows.split_at_mut(n_old);
        let mut added = 0usize;
        for (k, row) in newer.iter().enumerate() {
            for (&j, &v) in row.cols.iter().zip(&row.vals) {
                if (j as usize) < n_old {
                    let r = &mut old[j as usize];
                    r.cols.push((n_old + k) as u32);
                    r.vals.push(v);
                    added += 1;
                }
            }
        }
        self.nnz += added;
    }

    fn matvec(&self, x: &[f64]) -> Vec<f64> {
        self.rows
            .par_iter()
            .enumerate()
            .map(|(k, r)| {
                let mut s = self.diag[k] * x[k];
                for (&j, &v) in r.cols.iter().zip(&r.vals) {
                    s += v * x[j as usize];
                }
                s
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Configuration and result
// ---------------------------------------------------------------------------

/// Settings of one HCI run.
#[derive(Debug, Clone, Copy)]
pub struct HciConfig {
    /// α electrons in the active space.
    pub n_alpha: usize,
    /// β electrons in the active space.
    pub n_beta: usize,
    /// Selection threshold: add `D_a` when `|H_ai c_i| > eps1` for some
    /// `D_i` in the space. `0` selects every connected determinant and
    /// converges to FCI.
    pub eps1: f64,
    /// PT2 screening: only `|H_ai c_i| > eps2` enter `sum_i H_ai c_i`.
    /// `0` is the exact second-order correction of the space.
    pub eps2: f64,
    /// Compute the Epstein–Nesbet correction.
    pub pt2: bool,
    /// Complete the spin: add every determinant with the same spatial
    /// occupation pattern as a selected one.
    pub spin_complete: bool,
    /// Cap on selection passes.
    pub max_macro_iter: usize,
    /// Davidson residual threshold.
    pub conv_thresh: f64,
    /// Davidson subspace dimension.
    pub max_subspace: usize,
    /// Davidson iteration cap per solve.
    pub max_davidson_iter: usize,
    /// Refuse to grow the space past this many determinants.
    pub max_dets: usize,
    /// Refuse a sparse Hamiltonian with more stored off-diagonal elements
    /// than this (12 bytes each).
    pub max_h_nnz: usize,
    /// Matrix elements with `|H| <= h_tol` are not stored. `0` stores every
    /// nonzero element (exact in the space).
    pub h_tol: f64,
    /// Passes over the space in the PT2. Each holds one table of `1 /
    /// pt2_batches` of the PT2 determinants, and beside it the tables of the
    /// groups of selected determinants not yet added to it: two per thread,
    /// fewer where memory is short, one at least. A determinant reached from
    /// several of those groups is held once in each.
    pub pt2_batches: usize,
    /// Starting determinant; `None` = lowest orbitals occupied.
    pub reference: Option<Det>,
    /// Mutation-test hook; [`Fault::None`] in every real run.
    #[doc(hidden)]
    pub fault: Fault,
}

impl HciConfig {
    /// Defaults for `(n_alpha, n_beta)` electrons at selection threshold
    /// `eps1`: `eps2 = eps1 / 100`, PT2 on, no spin completion.
    pub fn new(n_alpha: usize, n_beta: usize, eps1: f64) -> Self {
        HciConfig {
            n_alpha,
            n_beta,
            eps1,
            eps2: eps1 / 100.0,
            pt2: true,
            spin_complete: false,
            max_macro_iter: 200,
            conv_thresh: 1e-9,
            max_subspace: 30,
            max_davidson_iter: 300,
            max_dets: 30_000_000,
            max_h_nnz: 400_000_000,
            h_tol: 0.0,
            pt2_batches: 1,
            reference: None,
            fault: Fault::None,
        }
    }
}

/// One selection pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HciIteration {
    /// Determinants after the pass.
    pub n_det: usize,
    /// Determinants the pass added.
    pub n_new: usize,
    /// Variational energy after re-diagonalizing.
    pub e_var: f64,
    /// Davidson iterations of that solve.
    pub davidson_iters: usize,
}

/// Wall time of the phases (seconds).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HciTimings {
    /// Sorted-list construction.
    pub tables: f64,
    /// Heat-bath selection (including spin completion).
    pub select: f64,
    /// Sparse Hamiltonian build.
    pub build: f64,
    /// Davidson solves.
    pub diag: f64,
    /// Deterministic PT2.
    pub pt2: f64,
}

/// Result of one HCI run.
#[derive(Debug, Clone)]
pub struct HciResult {
    /// Variational energy of the lowest state of the selected space, `e_core`
    /// included. Below the last entry of `iterations` if the final check found a
    /// lower state than the one followed. A state whose determinants do not
    /// couple to the reference (another symmetry) never enters the space.
    pub e_var: f64,
    /// Epstein–Nesbet correction (`None` when [`HciConfig::pt2`] is off).
    /// Not negative-definite in general; see
    /// [`HciResult::pt2_small_denominators`].
    pub e_pt2: Option<f64>,
    /// Determinants in the space.
    pub n_det: usize,
    /// Distinct determinants that received a PT2 numerator.
    pub n_pt2_det: usize,
    /// PT2 determinants with `E_var - H_aa > -1e-6` (intruder-like: the
    /// term is large or of the wrong sign). Reported, not dropped.
    pub pt2_small_denominators: usize,
    /// Whether the selection ended because a pass selected nothing new. `false`
    /// means [`HciConfig::max_macro_iter`] passes were spent with the space
    /// still growing: `e_var` and `e_pt2` are those of the last space, not of
    /// the converged one.
    pub converged: bool,
    /// One record per selection pass.
    pub iterations: Vec<HciIteration>,
    /// Selected determinants (index = position in `coeffs`).
    pub dets: Vec<Det>,
    /// Normalized root over `dets`.
    pub coeffs: Vec<f64>,
    /// `<S^2>` of the root.
    pub s2: f64,
    /// Wall time per phase.
    pub timings: HciTimings,
}

impl HciResult {
    /// `E_var + E_PT2` (just `E_var` when the PT2 was not computed).
    pub fn e_total(&self) -> f64 {
        self.e_var + self.e_pt2.unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------------
// Spin
// ---------------------------------------------------------------------------

/// Every determinant with the same spatial occupation pattern as `d` and the
/// same `Ms` (the doubly occupied orbitals fixed, the singly occupied ones
/// distributed over α and β in every way), `d` itself included.
pub fn spin_partners(d: Det, mut out: impl FnMut(Det)) {
    let dbl = d.alpha & d.beta;
    let sa = d.alpha & !d.beta;
    let sb = d.beta & !d.alpha;
    let open = sa | sb;
    let pos = occupied_orbitals(open);
    let k = sa.count_ones() as usize;
    for sel in enumerate_strings(pos.len(), k) {
        let mut alpha_open = 0u64;
        for (t, &p) in pos.iter().enumerate() {
            if sel >> t & 1 == 1 {
                alpha_open |= bit(p);
            }
        }
        out(Det {
            alpha: dbl | alpha_open,
            beta: dbl | (open ^ alpha_open),
        });
    }
}

/// `<S^2>` of the normalized expansion `c` over `dets`:
/// `|S_+ c|^2 + Ms (Ms + 1)` with `Ms = (n_alpha - n_beta) / 2`.
///
/// `S_+ = sum_p a^+_{p,α} a_{p,β}` acts on the α-before-β determinants of
/// this module with phase `(-1)^(N_α + #β below p + #α below p)`; the
/// `N_α` factor is common to every term.
pub fn spin_squared(dets: &[Det], c: &[f64]) -> f64 {
    assert_eq!(dets.len(), c.len());
    let (na, nb) = dets
        .first()
        .map(|d| (d.alpha.count_ones() as i64, d.beta.count_ones() as i64))
        .unwrap_or((0, 0));
    let ms = 0.5 * (na - nb) as f64;
    let mut sp: DetMap<f64> = DetMap::default();
    for (d, &ci) in dets.iter().zip(c) {
        let mut m = d.beta & !d.alpha;
        while m != 0 {
            let p = m.trailing_zeros() as usize;
            m &= m - 1;
            let below = bit(p) - 1;
            let par = na as u32 + (d.beta & below).count_ones() + (d.alpha & below).count_ones();
            let sgn = if par.is_multiple_of(2) { 1.0 } else { -1.0 };
            let t = Det {
                alpha: d.alpha | bit(p),
                beta: d.beta & !bit(p),
            };
            *sp.entry(t).or_insert(0.0) += sgn * ci;
        }
    }
    let nrm: f64 = c.iter().map(|x| x * x).sum();
    let plus: f64 = sp.values().map(|x| x * x).sum();
    (plus + ms * (ms + 1.0) * nrm) / nrm
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

fn check(ints: &ActiveSpaceIntegrals, cfg: &HciConfig) -> Result<Det, FerricError> {
    let n = ints.n_active;
    if n == 0 || n > MAX_ACTIVE_ORBITALS {
        return Err(FerricError::General(format!(
            "HCI: n_active = {n} outside 1..={MAX_ACTIVE_ORBITALS}"
        )));
    }
    if ints.h.dim() != (n, n) || ints.eri.len() != n.pow(4) {
        return Err(FerricError::General(
            "HCI: integral arrays do not match n_active".to_string(),
        ));
    }
    if cfg.n_alpha > n || cfg.n_beta > n {
        return Err(FerricError::General(format!(
            "HCI: electrons per spin ({}, {}) exceed n_active ({n})",
            cfg.n_alpha, cfg.n_beta
        )));
    }
    if !(cfg.eps1 >= 0.0) || !(cfg.eps2 >= 0.0) || !(cfg.h_tol >= 0.0) {
        return Err(FerricError::General(
            "HCI: eps1, eps2 and h_tol must be >= 0".to_string(),
        ));
    }
    if cfg.pt2_batches == 0 {
        return Err(FerricError::General(
            "HCI: pt2_batches must be >= 1".to_string(),
        ));
    }
    let low = |k: usize| if k == 0 { 0 } else { bit(k) - 1 };
    let r = cfg.reference.unwrap_or(Det {
        alpha: low(cfg.n_alpha),
        beta: low(cfg.n_beta),
    });
    let full = if n >= 64 { u64::MAX } else { bit(n) - 1 };
    if r.alpha.count_ones() as usize != cfg.n_alpha
        || r.beta.count_ones() as usize != cfg.n_beta
        || (r.alpha | r.beta) & !full != 0
    {
        return Err(FerricError::General(
            "HCI: reference determinant does not match the electron counts / orbitals".to_string(),
        ));
    }
    Ok(r)
}

/// Heat-bath selection pass: every determinant outside `index` reached from
/// a selected one with `|H c| > eps1` (and, with `spin_complete`, its spin
/// partners), sorted so the result does not depend on the thread count.
fn select(
    kernel: &HciKernel<'_>,
    dets: &[Det],
    c: &[f64],
    index: &DetMap<u32>,
    eps1: f64,
    spin_complete: bool,
) -> Vec<Det> {
    let found: DetSet = (0..dets.len())
        .into_par_iter()
        .fold(DetSet::default, |mut set, k| {
            let ck = c[k].abs();
            if ck > 0.0 {
                kernel.connections(dets[k], eps1 / ck, &mut |t, _| {
                    if !index.contains_key(&t) {
                        set.insert(t);
                    }
                });
            }
            set
        })
        .reduce(DetSet::default, |mut a, mut b| {
            if a.len() < b.len() {
                std::mem::swap(&mut a, &mut b);
            }
            a.extend(b);
            a
        });
    let mut out: DetSet = DetSet::default();
    if spin_complete {
        for d in found {
            spin_partners(d, |p| {
                if !index.contains_key(&p) {
                    out.insert(p);
                }
            });
        }
    } else {
        out = found;
    }
    let mut v: Vec<Det> = out.into_iter().collect();
    v.sort_unstable();
    v
}

/// Groups of selected determinants whose contributions to `Σ_i H_ai c_i` are
/// summed apart, and hash shards of the PT2 determinants `a`. Both fixed: they
/// set the order of the sums, which must not follow the thread count.
const PT2_GROUPS: usize = 64;
const PT2_SHARDS: usize = 64;

/// A hash of `t` for the PT2 passes and shards, unrelated to [`DetHasher`] (a
/// shard would otherwise fill only a part of its own map's buckets).
fn pt2_hash(t: &Det) -> u64 {
    (t.alpha.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ t.beta.wrapping_mul(0xc2b2_ae3d_27d4_eb4f)) >> 20
}

/// Bytes of a hash table of determinants and their numerators.
fn pt2_table_bytes(m: &DetMap<f64>) -> usize {
    // A power of two of buckets, at most 7/8 of them full; one control byte
    // each beside the entry.
    let buckets = match m.capacity() {
        0 => return 0,
        n if n < 8 => (n + 1).next_power_of_two(),
        n => (n * 8 / 7).next_power_of_two(),
    };
    buckets * (std::mem::size_of::<(Det, f64)>() + 1)
}

/// Groups whose tables are formed before they are added to the merged one,
/// which holds `held` bytes: at most `most`, as many as `room` bytes hold when
/// each takes `group` bytes and the merged table doubles, at least one.
///
/// # Errors
///
/// The merged table and one group do not fit.
fn pt2_wave(most: usize, held: usize, group: usize, room: usize) -> Result<usize, FerricError> {
    let least = held.saturating_add(group);
    if least > room {
        return Err(FerricError::General(format!(
            "HCI PT2: the determinant tables need at least {:.3} GB, {:.3} GB are free; raise \
             pt2_batches or the memory budget",
            least as f64 / 1e9,
            room as f64 / 1e9
        )));
    }
    let spare = room.saturating_sub(held.saturating_mul(2));
    Ok((spare / group.max(1)).clamp(1, most.max(1)))
}

/// An upper bound of [`pt2_table_bytes`] of one group of `dets` determinants
/// with `(na, nb)` electrons in `n` orbitals: every single and double
/// excitation of each, all distinct and past the cutoff, and no more than the
/// determinants there are. Loose by the factor the cutoff and the overlaps
/// save, so it sizes the first wave and never refuses a run.
fn pt2_group_bound(n: usize, (na, nb): (usize, usize), dets: usize) -> usize {
    let (va, vb) = (n - na, n - nb);
    let two = |k: usize| k * k.saturating_sub(1) / 2;
    let excitations = na * va + nb * vb + two(na) * two(va) + two(nb) * two(vb) + na * va * nb * vb;
    let choose = |k: usize| (0..k).fold(1.0f64, |c, i| c * (n - i) as f64 / (i + 1) as f64);
    // Saturates at usize::MAX.
    let all = (choose(na) * choose(nb)).ceil() as usize;
    let entries = dets.saturating_mul(excitations).min(all);
    // At most 16/7 buckets per entry, and the least table of every shard.
    let buckets = (entries.saturating_mul(16) / 7).saturating_add(4 * PT2_SHARDS);
    buckets.saturating_mul(std::mem::size_of::<(Det, f64)>() + 1)
}

/// Bytes the PT2 tables may take: the budget, or what the pool has free.
fn pt2_room() -> usize {
    let budget = ferric_core::memory::resolve_budget_bytes(None);
    ferric_core::memory::pool::global_available_bytes().map_or(budget, |free| free.min(budget))
}

/// Deterministic Epstein–Nesbet PT2 of the space (`dets`, `c`, `e_var`).
/// Returns `(E_PT2, number of PT2 determinants, small-denominator count)`.
///
/// The bits do not depend on the thread count or on the memory: each numerator
/// adds its groups in ascending order, and the energy its shards. The groups
/// are formed in waves ([`pt2_wave`]) and each wave is added to the merged
/// table before the next, so the wave's size sets the memory only. The first
/// wave is sized by a bound ([`pt2_group_bound`]), the later ones by the
/// largest group so far.
///
/// # Errors
///
/// The tables do not fit in memory ([`pt2_wave`]).
fn pt2(
    kernel: &HciKernel<'_>,
    dets: &[Det],
    c: &[f64],
    index: &DetMap<u32>,
    e_var: f64,
    eps2: f64,
    batches: usize,
) -> Result<(f64, usize, usize), FerricError> {
    let group = dets.len().div_ceil(PT2_GROUPS).max(1);
    // `Σ_i H_ai c_i` over one group's `i`, by shard of `a`.
    let numerators = |g: usize, batch: usize| -> Vec<DetMap<f64>> {
        let mut shards = vec![DetMap::<f64>::default(); PT2_SHARDS];
        for k in g * group..((g + 1) * group).min(dets.len()) {
            let ck = c[k];
            if ck == 0.0 {
                continue;
            }
            kernel.connections(dets[k], eps2 / ck.abs(), &mut |t, h| {
                let hash = pt2_hash(&t);
                if (hash % batches as u64) as usize == batch && !index.contains_key(&t) {
                    let shard = (hash >> 32) as usize % PT2_SHARDS;
                    *shards[shard].entry(t).or_insert(0.0) += h * ck;
                }
            });
        }
        shards
    };
    // One shard's part of the energy. The map's iteration order follows from
    // its insertions, which are fixed.
    let shard_energy = |acc: Option<DetMap<f64>>| -> (f64, usize, usize) {
        let acc = acc.unwrap_or_default();
        let (mut e, mut small) = (0.0, 0);
        for (t, num) in &acc {
            let den = e_var - kernel.diagonal(*t);
            e += num * num / den;
            small += usize::from(den > -1e-6);
        }
        (e, acc.len(), small)
    };
    let n_groups = dets.len().div_ceil(group);
    let most = (2 * rayon::current_num_threads()).clamp(4, PT2_GROUPS);
    let (mut e, mut n_det, mut n_small) = (0.0, 0, 0);
    for batch in 0..batches {
        // One table per shard: the first group's, the later ones added to it.
        let mut merged: Vec<Option<DetMap<f64>>> = (0..PT2_SHARDS).map(|_| None).collect();
        let (mut g0, mut group_bytes) = (0, 0);
        // What a group takes is known after the first wave; until then a bound.
        let electrons = dets.first().map_or((0, 0), |d| {
            (d.alpha.count_ones() as usize, d.beta.count_ones() as usize)
        });
        let bound = pt2_group_bound(kernel.ints.n_active, electrons, group);
        let mut charge = None;
        while g0 < n_groups {
            drop(charge.take());
            let held: usize = merged.iter().flatten().map(pt2_table_bytes).sum();
            let room = pt2_room();
            let expected = if g0 == 0 {
                bound.min(room)
            } else {
                group_bytes
            };
            let wave = pt2_wave(most, held, expected, room)?.min(n_groups - g0);
            charge = Some(ferric_core::memory::pool::reserve_global(
                "HCI PT2 determinant tables",
                held.saturating_add(wave.saturating_mul(expected)),
            )?);
            let by_group: Vec<Vec<DetMap<f64>>> = (g0..g0 + wave)
                .into_par_iter()
                .map(|g| numerators(g, batch))
                .collect();
            for g in &by_group {
                group_bytes = group_bytes.max(g.iter().map(pt2_table_bytes).sum());
            }
            let mut by_shard: Vec<Vec<DetMap<f64>>> =
                (0..PT2_SHARDS).map(|_| Vec::with_capacity(wave)).collect();
            for shards in by_group {
                for (to, m) in by_shard.iter_mut().zip(shards) {
                    to.push(m);
                }
            }
            merged
                .par_iter_mut()
                .zip(by_shard)
                .for_each(|(acc, groups)| {
                    for g in groups {
                        match acc {
                            None => *acc = Some(g),
                            Some(acc) => {
                                for (t, v) in g {
                                    *acc.entry(t).or_insert(0.0) += v;
                                }
                            }
                        }
                    }
                });
            g0 += wave;
        }
        let parts: Vec<(f64, usize, usize)> = merged.into_par_iter().map(shard_energy).collect();
        drop(charge);
        for (de, n, small) in parts {
            e += de;
            n_det += n;
            n_small += small;
        }
    }
    Ok((e, n_det, n_small))
}

/// The root of `h` that `guess` leads to, or the lowest one (`lowest`).
fn solve_root(
    h: &SparseH,
    guess: &[f64],
    lowest: bool,
    cfg: &HciConfig,
    tm: &mut HciTimings,
) -> Result<CiDavidsonResult, FerricError> {
    let t = Instant::now();
    let n = h.diag.len();
    let matvec = |x: &[f64]| h.matvec(x);
    let (conv, space, iters) = (cfg.conv_thresh, cfg.max_subspace, cfg.max_davidson_iter);
    let res = if lowest {
        lowest_root(n, matvec, &h.diag, Some(guess), conv, space, iters)?
    } else {
        davidson_lowest_from(n, matvec, &h.diag, Some(guess), conv, space, iters)?
    };
    tm.diag += t.elapsed().as_secs_f64();
    if !res.converged {
        return Err(FerricError::General(format!(
            "HCI: Davidson did not reach {conv:e} at {n} determinants"
        )));
    }
    Ok(res)
}

/// Compare the state `c` with the lowest root of `h` and take that one if it is
/// lower; whether it was.
fn take_lower_root(
    h: &SparseH,
    c: &mut Vec<f64>,
    e_var: &mut f64,
    cfg: &HciConfig,
    tm: &mut HciTimings,
) -> Result<bool, FerricError> {
    let res = solve_root(h, c, true, cfg, tm)?;
    let lower = *e_var - res.eigenvalue > cfg.conv_thresh;
    if lower {
        *e_var = res.eigenvalue;
        *c = res.eigenvector;
    }
    Ok(lower)
}

/// Run heat-bath selected CI with the deterministic PT2 on `ints`.
///
/// Errors: invalid configuration, a space past [`HciConfig::max_dets`] or
/// [`HciConfig::max_h_nnz`], PT2 tables that do not fit in memory, or a Davidson solve that misses
/// [`HciConfig::conv_thresh`] (never returned as if converged). A selection
/// that is still growing after [`HciConfig::max_macro_iter`] passes returns
/// its last space with [`HciResult::converged`] `false`.
pub fn run_hci(ints: &ActiveSpaceIntegrals, cfg: &HciConfig) -> Result<HciResult, FerricError> {
    let reference = check(ints, cfg)?;
    let mut tm = HciTimings::default();
    let t0 = Instant::now();
    let kernel = HciKernel::new(ints, cfg.fault);
    tm.tables = t0.elapsed().as_secs_f64();

    let mut dets: Vec<Det> = vec![reference];
    let mut index: DetMap<u32> = DetMap::default();
    index.insert(reference, 0);
    let mut h = SparseH::new();
    let t = Instant::now();
    h.extend(&kernel, &dets, &index, cfg.h_tol);
    tm.build += t.elapsed().as_secs_f64();
    let mut c = vec![1.0f64];
    let mut e_var = h.diag[0];
    let mut iterations = Vec::new();
    let mut converged = false;
    // Whether `c` was compared with the lowest root of the present space.
    let mut checked = true;

    for _ in 0..cfg.max_macro_iter {
        let t = Instant::now();
        let new = select(&kernel, &dets, &c, &index, cfg.eps1, cfg.spin_complete);
        tm.select += t.elapsed().as_secs_f64();
        if new.is_empty() {
            if !checked {
                checked = true;
                if take_lower_root(&h, &mut c, &mut e_var, cfg, &mut tm)? {
                    continue;
                }
            }
            converged = true;
            break;
        }
        if dets.len() + new.len() > cfg.max_dets {
            return Err(FerricError::General(format!(
                "HCI: space would reach {} determinants, past max_dets = {}",
                dets.len() + new.len(),
                cfg.max_dets
            )));
        }
        let n_old = dets.len();
        for (k, &d) in new.iter().enumerate() {
            index.insert(d, (n_old + k) as u32);
        }
        dets.extend_from_slice(&new);
        let t = Instant::now();
        h.extend(&kernel, &new, &index, cfg.h_tol);
        tm.build += t.elapsed().as_secs_f64();
        if h.nnz > cfg.max_h_nnz {
            return Err(FerricError::General(format!(
                "HCI: sparse Hamiltonian holds {} elements, past max_h_nnz = {}",
                h.nnz, cfg.max_h_nnz
            )));
        }

        // First-order amplitudes for the new determinants as the guess.
        let mut guess = c.clone();
        guess.resize(dets.len(), 0.0);
        for k in n_old..dets.len() {
            let r = &h.rows[k];
            let num: f64 = r
                .cols
                .iter()
                .zip(&r.vals)
                .filter(|&(&j, _)| (j as usize) < n_old)
                .map(|(&j, &v)| v * c[j as usize])
                .sum();
            let den = e_var - h.diag[k];
            if den < -1e-8 {
                guess[k] = num / den;
            }
        }
        // The first space is checked for a lower root, and so is the last one;
        // in between the root is followed.
        checked = iterations.is_empty();
        let res = solve_root(&h, &guess, checked, cfg, &mut tm)?;
        e_var = res.eigenvalue;
        c = res.eigenvector;
        iterations.push(HciIteration {
            n_det: dets.len(),
            n_new: new.len(),
            e_var,
            davidson_iters: res.iterations,
        });
    }

    if !checked {
        take_lower_root(&h, &mut c, &mut e_var, cfg, &mut tm)?;
    }

    let (e_pt2, n_pt2_det, small) = if cfg.pt2 {
        let t = Instant::now();
        let (e, n, s) = pt2(&kernel, &dets, &c, &index, e_var, cfg.eps2, cfg.pt2_batches)?;
        tm.pt2 = t.elapsed().as_secs_f64();
        (Some(e), n, s)
    } else {
        (None, 0, 0)
    };
    let s2 = spin_squared(&dets, &c);
    Ok(HciResult {
        e_var,
        e_pt2,
        n_det: dets.len(),
        n_pt2_det,
        pt2_small_denominators: small,
        converged,
        iterations,
        dets,
        coeffs: c,
        s2,
        timings: tm,
    })
}

// ---------------------------------------------------------------------------
// Scan and extrapolation
// ---------------------------------------------------------------------------

/// Linear extrapolation of an HCI series to `E_PT2 -> 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Extrapolation {
    /// Intercept of the fit `E_var + E_PT2 = a + b E_PT2` (the quoted
    /// extrapolated energy).
    pub e_total_fit: f64,
    /// Slope `b` of that fit.
    pub slope_total: f64,
    /// Root-mean-square residual of that fit.
    pub rms_total: f64,
    /// Intercept of the fit `E_var = a + b E_PT2`, for comparison.
    pub e_var_fit: f64,
    /// Points used.
    pub n_points: usize,
}

fn line_fit(x: &[f64], y: &[f64]) -> Option<(f64, f64, f64)> {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let sxx: f64 = x.iter().map(|v| (v - mx) * (v - mx)).sum();
    if !(sxx > 0.0) {
        return None;
    }
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let b = sxy / sxx;
    let a = my - b * mx;
    let rms = (x
        .iter()
        .zip(y)
        .map(|(xi, yi)| (yi - a - b * xi).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    Some((a, b, rms))
}

/// Fit the points `(E_PT2, E_var)` of `results` (those with a nonzero PT2: a
/// zero one means the series reached its limit and carries no slope) by least
/// squares and report the `E_PT2 = 0` intercepts. Uses the `n_last` points
/// with the smallest `|E_PT2|` (at least 2). `None` when fewer than two
/// results have a PT2 or their PT2 values coincide.
pub fn extrapolate(results: &[HciResult], n_last: usize) -> Option<Extrapolation> {
    let mut pts: Vec<(f64, f64)> = results
        .iter()
        .filter_map(|r| r.e_pt2.filter(|p| *p != 0.0).map(|p| (p, r.e_var)))
        .collect();
    if pts.len() < 2 {
        return None;
    }
    pts.sort_by(|a, b| a.0.abs().partial_cmp(&b.0.abs()).unwrap());
    pts.truncate(n_last.max(2));
    let x: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let y_tot: Vec<f64> = pts.iter().map(|p| p.0 + p.1).collect();
    let y_var: Vec<f64> = pts.iter().map(|p| p.1).collect();
    let (a, b, rms) = line_fit(&x, &y_tot)?;
    let (av, _, _) = line_fit(&x, &y_var)?;
    Some(Extrapolation {
        e_total_fit: a,
        slope_total: b,
        rms_total: rms,
        e_var_fit: av,
        n_points: pts.len(),
    })
}

/// Run [`run_hci`] at each `eps1` of `eps1_list` (in the order given; the
/// base config's `eps2` is `eps1 * eps2_ratio` and `eps1 = 0` keeps
/// `eps2 = 0`).
pub fn run_hci_scan(
    ints: &ActiveSpaceIntegrals,
    base: &HciConfig,
    eps1_list: &[f64],
    eps2_ratio: f64,
) -> Result<Vec<HciResult>, FerricError> {
    eps1_list
        .iter()
        .map(|&e1| {
            let mut cfg = *base;
            cfg.eps1 = e1;
            cfg.eps2 = e1 * eps2_ratio;
            run_hci(ints, &cfg)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wave is as wide as the room allows, never empty, and a room below
    /// the merged table and one group is refused with the figure.
    #[test]
    fn pt2_waves_narrow_and_then_refuse() {
        let gb = 1_000_000_000;
        assert_eq!(pt2_wave(12, 0, 0, gb).unwrap(), 12, "nothing measured yet");
        assert_eq!(pt2_wave(12, gb, gb, 100 * gb).unwrap(), 12);
        assert_eq!(pt2_wave(12, gb, gb, 7 * gb).unwrap(), 5);
        assert_eq!(pt2_wave(12, 3 * gb, gb, 4 * gb).unwrap(), 1);
        let e = pt2_wave(12, 3 * gb, gb, 4 * gb - 1).unwrap_err();
        assert!(e.to_string().contains("4.000 GB"), "{e}");
        assert!(e.to_string().contains("pt2_batches"), "{e}");
    }

    /// The bound of the first wave holds the table of every determinant within
    /// two excitations of a group. Catches: a missing excitation class, and
    /// buckets counted as entries.
    #[test]
    fn the_first_wave_is_bounded_from_above() {
        let n = 6;
        let half: Vec<u64> = (0..1u64 << n).filter(|s| s.count_ones() == 3).collect();
        let r = half[0];
        let mut m = DetMap::<f64>::default();
        for &alpha in &half {
            for &beta in &half {
                let away = ((alpha ^ r).count_ones() + (beta ^ r).count_ones()) / 2;
                if (1..=2).contains(&away) {
                    m.insert(Det { alpha, beta }, 0.0);
                }
            }
        }
        assert_eq!(m.len(), 2 * 9 + 2 * 9 + 81, "singles and doubles");
        assert!(pt2_group_bound(n, (3, 3), 1) >= pt2_table_bytes(&m));
        // Never more than the 400 determinants there are.
        let most = 25 * (400 * 16 / 7 + 4 * PT2_SHARDS);
        assert_eq!(pt2_group_bound(n, (3, 3), 1000), most);
        assert!(pt2_group_bound(64, (32, 32), usize::MAX) > 1 << 60);
    }

    /// The figure behind the waves is what the allocator is asked for, within
    /// the few bytes of the table's trailing control group.
    #[test]
    fn the_table_figure_follows_the_entries() {
        let mut m = DetMap::<f64>::default();
        assert_eq!(pt2_table_bytes(&m), 0);
        for k in 0..2000u64 {
            m.insert(Det { alpha: k, beta: 1 }, 0.0);
            let slots = pt2_table_bytes(&m) / 25;
            assert!(slots.is_power_of_two() && slots > m.len());
            assert!(m.len() < 8 || slots * 7 / 8 == m.capacity(), "{}", m.len());
        }
    }

    #[test]
    fn spin_squared_of_single_determinants() {
        // Closed shell: 0. One α in 0 and one β in 1 (Ms = 0): 1. Two α: 2.
        let cs = [Det {
            alpha: 0b11,
            beta: 0b11,
        }];
        assert!(spin_squared(&cs, &[1.0]).abs() < 1e-14);
        let os = [Det {
            alpha: 0b01,
            beta: 0b10,
        }];
        assert!((spin_squared(&os, &[1.0]) - 1.0).abs() < 1e-14);
        let tr = [Det {
            alpha: 0b11,
            beta: 0,
        }];
        assert!((spin_squared(&tr, &[1.0]) - 2.0).abs() < 1e-14);
    }

    #[test]
    fn open_shell_pair_singlet_and_triplet_combinations() {
        // alpha{0} beta{1} and alpha{1} beta{0}: the + combination is the
        // triplet (S^2 = 2) and the - combination the singlet (0) in the
        // alpha-before-beta convention used here.
        let d1 = Det {
            alpha: 0b01,
            beta: 0b10,
        };
        let d2 = Det {
            alpha: 0b10,
            beta: 0b01,
        };
        let r = 0.5f64.sqrt();
        let plus = spin_squared(&[d1, d2], &[r, r]);
        let minus = spin_squared(&[d1, d2], &[r, -r]);
        let (lo, hi) = (plus.min(minus), plus.max(minus));
        assert!(
            lo.abs() < 1e-14 && (hi - 2.0).abs() < 1e-14,
            "{plus} {minus}"
        );
    }

    #[test]
    fn spin_partners_enumerate_the_configuration() {
        let d = Det {
            alpha: 0b0111,
            beta: 0b1001,
        };
        // doubly occupied {0}; open {1,2} alpha, {3} beta -> C(3,2) = 3.
        let mut v = Vec::new();
        spin_partners(d, |p| v.push(p));
        assert_eq!(v.len(), 3);
        assert!(v.contains(&d));
        for p in &v {
            assert_eq!(p.alpha.count_ones(), 3);
            assert_eq!(p.beta.count_ones(), 2);
            assert_eq!(p.alpha | p.beta, d.alpha | d.beta);
            assert_eq!(p.alpha & p.beta, d.alpha & d.beta);
        }
    }

    #[test]
    fn line_fit_recovers_a_line() {
        let x = [1.0, 2.0, 4.0];
        let y: Vec<f64> = x.iter().map(|v| 3.0 - 0.5 * v).collect();
        let (a, b, rms) = line_fit(&x, &y).unwrap();
        assert!((a - 3.0).abs() < 1e-14 && (b + 0.5).abs() < 1e-14 && rms < 1e-14);
        assert!(line_fit(&[1.0, 1.0], &[0.0, 1.0]).is_none());
    }

    #[test]
    fn det_hasher_spreads_high_bit_differences() {
        use std::hash::BuildHasher;
        let b = Build::default();
        let mut seen = HashSet::new();
        for k in 0..64 {
            let d = Det {
                alpha: 1u64 << k,
                beta: 0,
            };
            seen.insert(b.hash_one(d) & 0xff);
        }
        assert!(seen.len() > 30, "only {} distinct low bytes", seen.len());
    }
}
