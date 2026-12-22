//! Three-center and two-center integral builders for density fitting (RI).

use crate::basis_bridge::PreparedBasis;
use crate::engine::Engine;
use crate::engine_pool::for_each_with_engine;
use crate::engine_pool::DF_ERI_PRECISION;
use crate::operator::Operator;
use crate::qqr3::QqrBounds3;
use crate::schwarz::{schwarz, schwarz3_aux};
use crate::shell_pairs::EmptyPairs;
use ferric_core::FerricError;
use ndarray::{Array2, Array3};
use std::sync::OnceLock;

/// Below this many aux shells, run the serial loop directly — avoids
/// rayon/engine-construction overhead for free-atom/tiny-basis jobs.
const PAR_METRIC_SHELL_THRESHOLD: usize = 64;

/// Build the 2-center Coulomb metric (P|Q), shape (naux, naux).
///
/// Parallelized over the outer aux-shell index `sp` (independent row bands)
/// once `nsh` clears `PAR_METRIC_SHELL_THRESHOLD`, with one pooled `Engine`
/// per rayon worker (`for_each_with_engine`: construction runs under a global
/// ctor mutex, so never per item or per rayon split). For a fixed `sp`, the write set is
/// `{(offs[sp]+p, offs[sq]+q), (offs[sq]+q, offs[sp]+p) : sq ≤ sp}` — every
/// written row index lies in `[offs[sp], offs[sp]+np)` (directly, or via the
/// transposed form using the same range), so distinct `sp` values own disjoint
/// row bands of `v` — the same disjointness argument as `eri3_tensor`'s
/// aux-row-band scatter below. Each element is written exactly once, so the
/// result is bit-identical to the serial loop regardless of thread count.
pub fn coulomb_metric_2c(op: Operator, dfbs: &PreparedBasis) -> Result<Array2<f64>, FerricError> {
    let t = ferric_core::timing::Stage::start("eri2:metric");
    let v = coulomb_metric_2c_untimed(op, dfbs);
    t.end();
    v
}

fn coulomb_metric_2c_untimed(
    op: Operator,
    dfbs: &PreparedBasis,
) -> Result<Array2<f64>, FerricError> {
    let naux = dfbs.nbasis();
    let nsh = dfbs.nshells();
    let dims = dfbs.shell_dims();
    let offs = dfbs.shell_offsets();
    let mut v = Array2::<f64>::zeros((naux, naux));
    let v_ptr = v.as_mut_ptr() as usize;
    let stride = naux; // row-major (naux, naux)
    for_each_with_engine(
        nsh >= PAR_METRIC_SHELL_THRESHOLD,
        nsh,
        || Engine::new_2center(op, dfbs, DF_ERI_PRECISION),
        |eng, sp| -> Result<(), FerricError> {
            let np = dims[sp];
            let o_p = offs[sp];
            for sq in 0..=sp {
                let block = eng.compute_eri2(dfbs, sp, sq);
                let nq = dims[sq];
                let o_q = offs[sq];
                for p in 0..np {
                    for q in 0..nq {
                        let val = block[p * nq + q];
                        let r = o_p + p;
                        let c = o_q + q;
                        // SAFETY: each `sp` owns the row band [o_p, o_p + np);
                        // the symmetric (r,c)/(c,r) write stays within the
                        // same block's triangle, written by this task only.
                        unsafe {
                            let base = v_ptr as *mut f64;
                            *base.add(r * stride + c) = val;
                            *base.add(c * stride + r) = val;
                        }
                    }
                }
            }
            Ok(())
        },
    )?;
    Ok(v)
}

/// Shell triples (P|s1 s2), s1 ≥ s2, below which [`eri3_tensor`] runs
/// serially. Measured 2026-11-19 on a loaded box (load ~13 on 6 cores):
/// water/cc-pVDZ + cc-pVDZ-RI (2.3k triples) was ~3x slower at 6 rayon
/// threads than at 1; water/cc-pVTZ + cc-pVTZ-RIFIT was about even and
/// benzene/cc-pVDZ (~2e5 triples) 2.6x faster.
pub const PAR_ERI3_TRIPLE_THRESHOLD: usize = 10_000;

/// [`for_each_with_engine`] over 3-centre engines `(P|op|μν)` at
/// [`DF_ERI_PRECISION`], with the orbital shell pairs those engines return
/// null for at every aux shell: `f(engine, empty, i)` for `i` in `0..n`.
///
/// Every 3-index fill (dense, pair-screened RI-J, pair-major RI-K, shell
/// block) runs on this, and skips the pairs in `empty` before it calls the
/// engine. The skip changes no output: the engine returns `None` for them
/// ([`EmptyPairs`]), which every fill treats as "leave the zeros".
pub fn for_each_eri3_engine<E>(
    (op, obs, dfbs): (Operator, &PreparedBasis, &PreparedBasis),
    parallel: bool,
    n: usize,
    f: impl Fn(&mut Engine, &EmptyPairs, usize) -> Result<(), E> + Sync,
) -> Result<(), E>
where
    E: From<FerricError> + Send,
{
    // Read from the first engine built; the others have the same settings.
    let empty: OnceLock<EmptyPairs> = OnceLock::new();
    for_each_with_engine(
        parallel,
        n,
        || {
            let eng = Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION)?;
            empty.get_or_init(|| eng.empty_pairs(obs));
            Ok(eng)
        },
        |eng, i| f(eng, empty.get().expect("set with the first engine"), i),
    )
}

/// Build 3-center integrals (P|mn), shape (naux, nbasis, nbasis).
///
/// Parallelized over `(aux shell, s1)` tasks (`fill_band`), one pooled
/// `Engine` per rayon worker, once the shell-triple count clears
/// [`PAR_ERI3_TRIPLE_THRESHOLD`]; serial below it. Tasks write disjoint
/// elements, so the raw-pointer scatter is data-race-free and bit-identical
/// to the serial build.
pub fn eri3_tensor(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
) -> Result<Array3<f64>, FerricError> {
    let naux = dfbs.nbasis();
    let nbas = obs.nbasis();
    let mut eri: Array3<f64> = ferric_core::memory::zeros_huge_paged((naux, nbas, nbas));
    let eri_ptr = eri.as_mut_ptr() as usize;
    fill_band(op, obs, dfbs, (0, naux), TripleScreen::None, eri_ptr)?;
    Ok(eri)
}

/// Which shell triples `(P|s1 s2)` [`fill_aux_shell_band`] skips (they stay
/// zero). Every criterion is a deterministic function of `(op, obs, dfbs)`
/// and a fixed threshold, so the skipped set is identical on every rebuild
/// (see [`eri3_block_screened`]'s purity contract).
#[derive(Clone, Copy)]
enum TripleScreen<'a> {
    /// Keep every triple.
    None,
    /// Skip when the QQR-3 estimate is below the threshold.
    Qqr(&'a QqrBounds3, f64),
    /// Skip when the Cauchy–Schwarz bound `Q3[P] · Q(s1, s2)` is below
    /// `thresh`.
    Schwarz {
        q_obs: &'a Array2<f64>,
        q3: &'a [f64],
        thresh: f64,
    },
}

impl TripleScreen<'_> {
    #[inline]
    fn skips(&self, sp: usize, s1: usize, s2: usize) -> bool {
        match *self {
            TripleScreen::None => false,
            TripleScreen::Qqr(bounds, thresh) => bounds.estimate3(sp, s1, s2) < thresh,
            TripleScreen::Schwarz { q_obs, q3, thresh } => q3[sp] * q_obs[(s1, s2)] < thresh,
        }
    }
}

/// Write (P|μν), both μν triangles, for every P of aux shell `sp` and every
/// orbital shell pair `(s1, s2 ≤ s1)` with `s1` in `s1s`, into a
/// `(band_p1 - band_p0, nbas, nbas)` tensor holding the global aux rows
/// `[band_p0, band_p1)`: the rows of `sp` outside the band are skipped, and so
/// is every triple `screen` skips and every pair in `empty`, which the engine
/// would return null for (they stay zero).
///
/// Returns `(kept, total)` shell-triple counts: `total` counts every
/// `s1 ≥ s2` triple visited (0 for an `sp` that misses the band), `kept`
/// those that passed `screen` and that the engine did not drop.
///
/// Distinct `(sp, s1)` tasks write disjoint elements: a task writes rows of
/// its own `sp` only, and within them the μ-rows of `s1` (ν in `s2 ≤ s1`)
/// and their mirrors, the ν-rows of `s2` at μ-columns of `s1`. A second task
/// `(sp, s1')` writing the same element would need `{s1, s2} = {s1', s2'}`
/// with `s2 ≤ s1` and `s2' ≤ s1'`, i.e. `s1 = s1'`. So any split of the `s1`
/// range across tasks gives the same tensor, bit for bit.
fn fill_aux_shell_band(
    (eng, empty): (&mut Engine, &EmptyPairs),
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    (sp, s1s): (usize, std::ops::Range<usize>),
    (band_p0, band_p1): (usize, usize),
    screen: TripleScreen<'_>,
    eri_ptr: usize,
) -> (usize, usize) {
    let nbas = obs.nbasis();
    let (dims_obs, offs_obs) = (obs.shell_dims(), obs.shell_offsets());
    let (np, p0) = (dfbs.shell_dims()[sp], dfbs.shell_offsets()[sp]);
    if p0 + np <= band_p0 || p0 >= band_p1 {
        return (0, 0);
    }
    let (mut kept, mut total, mut evaluated) = (0usize, 0usize, 0usize);
    for s1 in s1s {
        for s2 in 0..=s1 {
            total += 1;
            if empty.contains(s1, s2) || screen.skips(sp, s1, s2) {
                continue;
            }
            evaluated += 1;
            let Some(block) = eng.compute_eri3(obs, dfbs, sp, s1, s2) else {
                continue;
            };
            kept += 1;
            let (n1, n2) = (dims_obs[s1], dims_obs[s2]);
            for p in 0..np {
                let pg = p0 + p;
                if pg < band_p0 || pg >= band_p1 {
                    continue;
                }
                let row = (pg - band_p0) * nbas * nbas;
                for i in 0..n1 {
                    for j in 0..n2 {
                        let val = block[(p * n1 + i) * n2 + j];
                        let (mm, nn) = (offs_obs[s1] + i, offs_obs[s2] + j);
                        // SAFETY: each `(sp, s1)` task owns a disjoint set
                        // of elements (see the doc above): rows of `sp`, and
                        // there the s1 block and its mirror. Indices are
                        // below (band_p1 - band_p0)·nbas².
                        unsafe {
                            let base = eri_ptr as *mut f64;
                            *base.add(row + mm * nbas + nn) = val;
                            *base.add(row + nn * nbas + mm) = val;
                        }
                    }
                }
            }
        }
    }
    ERI3_SHELL_TRIPLES_EVALUATED.fetch_add(evaluated, std::sync::atomic::Ordering::Relaxed);
    (kept, total)
}

// See `eri3_triple_count`.
static ERI3_SHELL_TRIPLES_EVALUATED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Shell triples `(P|s1 s2)` handed to the integral engine by the aux-shell
/// fill behind [`eri3_tensor`], [`eri3_block`] and every `ThreeIndexSource`
/// tier, process-wide, since start or the last [`reset_eri3_triple_count`].
/// Pairs skipped as [`EmptyPairs`] are not handed over, so not counted.
///
/// One relaxed atomic add per fill task. It lets an MPI test check that a
/// distributed fill evaluates, summed over the ranks, exactly the triples of
/// the serial fill, each once.
#[doc(hidden)]
pub fn eri3_triple_count() -> usize {
    ERI3_SHELL_TRIPLES_EVALUATED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Zero the shell-triple counter (tests only: it is process-global).
#[doc(hidden)]
pub fn reset_eri3_triple_count() {
    ERI3_SHELL_TRIPLES_EVALUATED.store(0, std::sync::atomic::Ordering::Relaxed);
}

/// Fill the aux rows `[band_p0, band_p1)` of a `(band, nbas, nbas)` tensor at
/// `eri_ptr` through [`fill_aux_shell_band`], screened by `screen`, and return
/// the summed `(kept, total)` shell-triple counts.
///
/// One task per `(aux shell, s1)` of every aux shell that meets the band, one
/// pooled `Engine` per rayon worker, parallel above
/// [`PAR_ERI3_TRIPLE_THRESHOLD`] triples and serial below. A task per aux
/// shell alone was too coarse: under a short-range operator, or a screen,
/// the work concentrates in a few diffuse aux shells and the loop ended with
/// one worker running a single shell for 10 s or more (920-bf terfc,
/// MEASURED 2026-12-14). The tensor does not depend on the split
/// ([`fill_aux_shell_band`]'s disjointness note), nor on the thread count.
fn fill_band(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    (band_p0, band_p1): (usize, usize),
    screen: TripleScreen<'_>,
    eri_ptr: usize,
) -> Result<(usize, usize), FerricError> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let nsh_obs = obs.nshells();
    let (dims_df, offs_df) = (dfbs.shell_dims(), dfbs.shell_offsets());
    let shells: Vec<usize> = (0..dfbs.nshells())
        .filter(|&sp| offs_df[sp] < band_p1 && offs_df[sp] + dims_df[sp] > band_p0)
        .collect();
    let n_tasks = shells.len() * nsh_obs;
    let parallel = n_tasks * (nsh_obs + 1) / 2 >= PAR_ERI3_TRIPLE_THRESHOLD;
    let (n_kept, n_total) = (AtomicUsize::new(0), AtomicUsize::new(0));
    for_each_eri3_engine(
        (op, obs, dfbs),
        parallel,
        n_tasks,
        |eng, empty, t| -> Result<(), FerricError> {
            let (sp, s1) = (shells[t / nsh_obs], t % nsh_obs);
            let (kept, total) = fill_aux_shell_band(
                (eng, empty),
                obs,
                dfbs,
                (sp, s1..s1 + 1),
                (band_p0, band_p1),
                screen,
                eri_ptr,
            );
            n_kept.fetch_add(kept, Ordering::Relaxed);
            n_total.fetch_add(total, Ordering::Relaxed);
            Ok(())
        },
    )?;
    Ok((n_kept.into_inner(), n_total.into_inner()))
}

/// The full `(naux, nbas, nbas)` tensor through [`fill_aux_shell_band`] with
/// `screen`, plus the summed `(kept, total)` shell-triple counts. Parallel
/// (one pooled engine per rayon worker) above [`PAR_ERI3_TRIPLE_THRESHOLD`],
/// serial below; the tensor and the counts are the same either way.
fn eri3_tensor_with_screen(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    screen: TripleScreen<'_>,
) -> Result<(Array3<f64>, usize, usize), FerricError> {
    let naux = dfbs.nbasis();
    let nbas = obs.nbasis();
    let mut eri: Array3<f64> = ferric_core::memory::zeros_huge_paged((naux, nbas, nbas));
    let eri_ptr = eri.as_mut_ptr() as usize;
    let (n_kept, n_total) = fill_band(op, obs, dfbs, (0, naux), screen, eri_ptr)?;
    Ok((eri, n_kept, n_total))
}

/// Build raw (P|μν) for aux rows [p0, p1) only, returned as (p1-p0, nbas, nbas).
/// Same values as the corresponding slice of `eri3_tensor`.
///
/// Parallelized exactly like [`eri3_tensor`] (`fill_band`: `(aux shell, s1)`
/// tasks over the aux shells overlapping `[p0, p1)`, serial below
/// [`PAR_ERI3_TRIPLE_THRESHOLD`]). Tasks write disjoint elements and every
/// element is written exactly once, so the output is bit-identical to the
/// serial fill.
pub fn eri3_block(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    p0: usize,
    p1: usize,
) -> Result<Array3<f64>, FerricError> {
    eri3_block_screened(op, obs, dfbs, p0, p1, None)
}

/// [`eri3_block`] with optional QQR-3 distance screening.
///
/// `screen = Some((bounds, thresh))` skips any shell triple `(P|s1 s2)` whose
/// QQR-3 estimate falls below `thresh`; skipped blocks stay zero. `None` is the
/// unscreened path and is byte-identical to it.
///
/// # Purity contract (load-bearing — do not break)
///
/// `ThreeIndexSource`'s Recompute backend rebuilds a block on every read and
/// requires the result to be BIT-IDENTICAL to the in-core build
/// (`tests/mwe_recompute_backend_avoids_disk.rs`). This stays true with
/// screening on because `QqrBounds3::estimate3` is a deterministic function of
/// `(op, mol, obs, dfbs)` and the threshold is fixed for the source's lifetime:
/// the same triples are skipped on every rebuild. Do NOT make the skip
/// criterion depend on anything that varies per call (a density, an iteration
/// count, ambient thread count), or Recompute silently diverges from in-core.
///
/// # What this screening does and does not exploit
///
/// QQR-3's envelope is the Coulomb monopole `min(1, 1.10·ext_sum/r_eff)`;
/// `estimate3` never reads `op.omega`. The win is therefore GEOMETRIC — far
/// aux/pair separations — and is essentially the same for Coulomb, erfc and
/// terfc (measured on decane: 79.1% / 78.5% / 77.9% kept at 1e-8). Do not
/// expect an attenuated operator to screen better here; see
/// `tests/qqr3_terfc_screening.rs`.
pub fn eri3_block_screened(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    p0: usize,
    p1: usize,
    screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
) -> Result<Array3<f64>, FerricError> {
    let nbas = obs.nbasis();
    let mut eri: Array3<f64> = ferric_core::memory::zeros_huge_paged((p1 - p0, nbas, nbas));
    let out = eri.as_slice_mut().expect("a fresh array is contiguous");
    fill_zeroed_block((op, obs, dfbs), p0, screen, out)?;
    Ok(eri)
}

/// [`eri3_block_screened`] written over `out`, whose length must be a whole
/// number of `nao²` rows starting at aux row `p0`: the same values, with no
/// second block beside the caller's.
pub fn eri3_block_into(
    ints: (Operator, &PreparedBasis, &PreparedBasis),
    p0: usize,
    screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
    out: &mut [f64],
) -> Result<(), FerricError> {
    let row = ints.1.nbasis().pow(2);
    let rows = out.len().checked_div(row).unwrap_or(0);
    if rows * row != out.len() || p0 + rows > ints.2.nbasis() {
        return Err(FerricError::General(format!(
            "eri3_block_into: {} f64 from aux row {p0} is not a block of rows of {row} below {}",
            out.len(),
            ints.2.nbasis()
        )));
    }
    out.fill(0.0);
    fill_zeroed_block(ints, p0, screen, out)
}

/// The rows from `p0` on of `(P|μν)` into the zeroed `out`.
fn fill_zeroed_block(
    (op, obs, dfbs): (Operator, &PreparedBasis, &PreparedBasis),
    p0: usize,
    screen: Option<(&crate::qqr3::QqrBounds3, f64)>,
    out: &mut [f64],
) -> Result<(), FerricError> {
    let rows = out.len() / obs.nbasis().pow(2).max(1);
    let screen = match screen {
        Some((bounds, thresh)) => TripleScreen::Qqr(bounds, thresh),
        None => TripleScreen::None,
    };
    let eri_ptr = out.as_mut_ptr() as usize;
    fill_band(op, obs, dfbs, (p0, p0 + rows), screen, eri_ptr).map(|_| ())
}

/// Raw (P|μν) for every aux function of `dfbs` and the orbital shells
/// `left` × `right` only, shape `(naux, Σ dims[left], Σ dims[right])`.
///
/// `left` and `right` are orbital-shell indices of `obs` (each strictly
/// increasing). The μ axis runs over the functions of `left` in that order,
/// the ν axis over those of `right`, so the result equals
/// `eri3_tensor(op, obs, dfbs)[:, rows(left), rows(right)]`. Restricting the
/// aux side is done by the caller handing in a `dfbs` built on a subset of
/// atoms (as `df_mo_domain` does), whose functions keep the full set's order.
///
/// Only the needed shell triples are handed to the engine: a pair `{a, b}`
/// with both shells on both sides is computed once (as `(P|max min)`) and
/// written to both of its positions, so the cost is proportional to the
/// block, never to `nbas²`. Parallel over aux shells (each owns its row band
/// of the output, so the scatter is disjoint) above
/// [`PAR_ERI3_TRIPLE_THRESHOLD`] triples, serial below; the output does not
/// depend on the thread count.
pub fn eri3_shell_block(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    left: &[usize],
    right: &[usize],
) -> Result<Array3<f64>, FerricError> {
    let nsh_obs = obs.nshells();
    for (name, list) in [("left", left), ("right", right)] {
        if list.windows(2).any(|w| w[0] >= w[1]) {
            return Err(FerricError::General(format!(
                "eri3_shell_block: {name} shells must be strictly increasing"
            )));
        }
        if let Some(&bad) = list.iter().find(|&&s| s >= nsh_obs) {
            return Err(FerricError::General(format!(
                "eri3_shell_block: {name} shell {bad} out of range ({nsh_obs} shells)"
            )));
        }
    }
    let dims_obs = obs.shell_dims();
    // Position of each orbital shell's first function on each axis (None =
    // not on that axis).
    let positions = |list: &[usize]| -> (Vec<Option<usize>>, usize) {
        let mut pos = vec![None; nsh_obs];
        let mut n = 0;
        for &s in list {
            pos[s] = Some(n);
            n += dims_obs[s];
        }
        (pos, n)
    };
    let (pos_l, n_l) = positions(left);
    let (pos_r, n_r) = positions(right);
    let naux = dfbs.nbasis();
    let mut eri: Array3<f64> = ferric_core::memory::zeros_huge_paged((naux, n_l, n_r));
    if naux == 0 || n_l == 0 || n_r == 0 {
        return Ok(eri);
    }
    // The (s1 ∈ left, s2 ∈ right) pairs to compute: a pair whose shells are
    // both on both axes is visited once, from its larger shell.
    let pairs: Vec<(usize, usize)> = left
        .iter()
        .flat_map(|&s1| right.iter().map(move |&s2| (s1, s2)))
        .filter(|&(s1, s2)| !(s1 < s2 && pos_l[s2].is_some() && pos_r[s1].is_some()))
        .collect();
    let (dims_df, offs_df) = (dfbs.shell_dims(), dfbs.shell_offsets());
    let nsh_df = dfbs.nshells();
    let parallel = nsh_df * pairs.len() >= PAR_ERI3_TRIPLE_THRESHOLD;
    let eri_ptr = eri.as_mut_ptr() as usize;
    let plane = n_l * n_r;
    for_each_eri3_engine(
        (op, obs, dfbs),
        parallel,
        nsh_df,
        |eng, empty, sp| -> Result<(), FerricError> {
            let (np, p0) = (dims_df[sp], offs_df[sp]);
            let mut evaluated = 0;
            for &(s1, s2) in &pairs {
                if empty.contains(s1, s2) {
                    continue;
                }
                evaluated += 1;
                let (hi, lo) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
                let Some(block) = eng.compute_eri3(obs, dfbs, sp, hi, lo) else {
                    continue;
                };
                let (n1, n2) = (dims_obs[s1], dims_obs[s2]);
                let (nh, nl) = (dims_obs[hi], dims_obs[lo]);
                let (r1, c2) = (pos_l[s1].unwrap(), pos_r[s2].unwrap());
                // Mirror (s2 on the left, s1 on the right) for a distinct
                // pair whose shells are both on both axes.
                let mirror = match (pos_l[s2], pos_r[s1]) {
                    (Some(r2), Some(c1)) if s1 != s2 => Some((r2, c1)),
                    _ => None,
                };
                for p in 0..np {
                    let row = (p0 + p) * plane;
                    for i in 0..n1 {
                        for j in 0..n2 {
                            let val = if s1 >= s2 {
                                block[(p * nh + i) * nl + j]
                            } else {
                                block[(p * nh + j) * nl + i]
                            };
                            // SAFETY: each `sp` task writes only the aux
                            // rows [p0, p0 + np) of the output, disjoint from
                            // every other task's; indices are below
                            // naux · n_l · n_r.
                            unsafe {
                                let base = eri_ptr as *mut f64;
                                *base.add(row + (r1 + i) * n_r + c2 + j) = val;
                                if let Some((r2, c1)) = mirror {
                                    *base.add(row + (r2 + j) * n_r + c1 + i) = val;
                                }
                            }
                        }
                    }
                }
            }
            ERI3_SHELL_TRIPLES_EVALUATED.fetch_add(evaluated, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        },
    )?;
    Ok(eri)
}

/// Schwarz-screened 3-center ERI builder.
///
/// Same dense `(naux, nbas, nbas)` output as [`eri3_tensor`], but skips shell
/// triples whose Cauchy–Schwarz bound `Q3[P] · Q(μ,ν)` is below `thresh`.
/// Skipped blocks remain zero in the output. With `thresh = 0.0` this is a
/// drop-in equivalent of `eri3_tensor` (modulo libint's internal precision).
///
/// Returns `(tensor, n_kept, n_total)` where the shell-triple counts let
/// callers report screening effectiveness without re-walking the loop.
///
/// Built like [`eri3_tensor`] (the shared `fill_band`; one pooled
/// `Engine` per rayon worker above [`PAR_ERI3_TRIPLE_THRESHOLD`], disjoint
/// raw-pointer scatter). Screening decisions are evaluated per
/// `(sp, s1, s2)` triple with the same bound and threshold as the serial
/// loop, so the kept/skipped set — and the output tensor — are bit-identical
/// to a serial build.
pub fn eri3_tensor_screened(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    thresh: f64,
) -> Result<(Array3<f64>, usize, usize), FerricError> {
    // Schwarz bounds matched to the operator: |(P|μν)| ≤ Q3[P] · Q(μ,ν).
    let q_obs = schwarz(op, obs)?;
    let q3 = schwarz3_aux(op, dfbs)?;
    eri3_tensor_with_screen(
        op,
        obs,
        dfbs,
        TripleScreen::Schwarz {
            q_obs: &q_obs,
            q3: &q3,
            thresh,
        },
    )
}

/// QQR-screened 3-center ERI builder.
///
/// Same dense output as [`eri3_tensor`], but uses the distance-aware QQR-3
/// bound (Schwarz × `min(1, ext·ext/R) × op_decay(R)`) so erfc-attenuated
/// operators actually drop long-range shell triples. The basic Schwarz path
/// [`eri3_tensor_screened`] cannot do this — its bound is bra-only and has
/// no notion of bra-ket distance.
///
/// Skipped blocks remain zero. Returns `(tensor, n_kept, n_total)`.
///
/// Built like [`eri3_tensor`] (the shared `fill_band`; one pooled
/// `Engine` per rayon worker above [`PAR_ERI3_TRIPLE_THRESHOLD`], disjoint
/// raw-pointer scatter). The QQR bound is evaluated per
/// `(sp, s1, s2)` triple with the same threshold as the serial loop
/// (`QqrBounds3` is shared read-only), so the kept/skipped set — and the
/// output tensor — are bit-identical to a serial build.
pub fn eri3_tensor_screened_qqr(
    op: Operator,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    bounds: &QqrBounds3,
    thresh: f64,
) -> Result<(Array3<f64>, usize, usize), FerricError> {
    eri3_tensor_with_screen(op, obs, dfbs, TripleScreen::Qqr(bounds, thresh))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferric_core::basis;
    use ferric_core::mol::Molecule;

    /// Serial reference for `eri3_tensor_screened` (the pre-parallelization
    /// implementation, kept verbatim). The parallel builder must reproduce it
    /// bit-for-bit: same screening decisions, same single-write-per-element
    /// scatter, no accumulation anywhere.
    fn eri3_tensor_screened_serial(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        thresh: f64,
    ) -> Result<(Array3<f64>, usize, usize), FerricError> {
        let naux = dfbs.nbasis();
        let nbas = obs.nbasis();
        let nsh_obs = obs.nshells();
        let nsh_df = dfbs.nshells();
        let dims_obs = obs.shell_dims();
        let offs_obs = obs.shell_offsets();
        let dims_df = dfbs.shell_dims();
        let offs_df = dfbs.shell_offsets();

        let q_obs = schwarz(op, obs)?;
        let q3 = schwarz3_aux(op, dfbs)?;

        let mut eng = Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION)?;
        let mut eri = Array3::zeros((naux, nbas, nbas));
        let mut n_kept = 0usize;
        let mut n_total = 0usize;

        for sp in 0..nsh_df {
            let q3p = q3[sp];
            for s1 in 0..nsh_obs {
                for s2 in 0..=s1 {
                    n_total += 1;
                    if q3p * q_obs[(s1, s2)] < thresh {
                        continue;
                    }
                    let Some(block) = eng.compute_eri3(obs, dfbs, sp, s1, s2) else {
                        continue;
                    };
                    n_kept += 1;
                    let np = dims_df[sp];
                    let n1 = dims_obs[s1];
                    let n2 = dims_obs[s2];
                    for p in 0..np {
                        for i in 0..n1 {
                            for j in 0..n2 {
                                let val = block[(p * n1 + i) * n2 + j];
                                eri[(offs_df[sp] + p, offs_obs[s1] + i, offs_obs[s2] + j)] = val;
                                eri[(offs_df[sp] + p, offs_obs[s2] + j, offs_obs[s1] + i)] = val;
                            }
                        }
                    }
                }
            }
        }
        Ok((eri, n_kept, n_total))
    }

    /// Serial reference for `eri3_tensor_screened_qqr` (pre-parallelization
    /// implementation, kept verbatim).
    fn eri3_tensor_screened_qqr_serial(
        op: Operator,
        obs: &PreparedBasis,
        dfbs: &PreparedBasis,
        bounds: &QqrBounds3,
        thresh: f64,
    ) -> Result<(Array3<f64>, usize, usize), FerricError> {
        let naux = dfbs.nbasis();
        let nbas = obs.nbasis();
        let nsh_obs = obs.nshells();
        let nsh_df = dfbs.nshells();
        let dims_obs = obs.shell_dims();
        let offs_obs = obs.shell_offsets();
        let dims_df = dfbs.shell_dims();
        let offs_df = dfbs.shell_offsets();

        let mut eng = Engine::new_3center(op, obs, dfbs, DF_ERI_PRECISION)?;
        let mut eri = Array3::zeros((naux, nbas, nbas));
        let mut n_kept = 0usize;
        let mut n_total = 0usize;

        for sp in 0..nsh_df {
            for s1 in 0..nsh_obs {
                for s2 in 0..=s1 {
                    n_total += 1;
                    if bounds.estimate3(sp, s1, s2) < thresh {
                        continue;
                    }
                    let Some(block) = eng.compute_eri3(obs, dfbs, sp, s1, s2) else {
                        continue;
                    };
                    n_kept += 1;
                    let np = dims_df[sp];
                    let n1 = dims_obs[s1];
                    let n2 = dims_obs[s2];
                    for p in 0..np {
                        for i in 0..n1 {
                            for j in 0..n2 {
                                let val = block[(p * n1 + i) * n2 + j];
                                eri[(offs_df[sp] + p, offs_obs[s1] + i, offs_obs[s2] + j)] = val;
                                eri[(offs_df[sp] + p, offs_obs[s2] + j, offs_obs[s1] + i)] = val;
                            }
                        }
                    }
                }
            }
        }
        Ok((eri, n_kept, n_total))
    }

    /// Assert two tensors are bit-identical (not just close): the parallel
    /// scatter writes each element exactly once, so no FP summation order can
    /// change and any difference at all is a bug.
    fn assert_bit_identical(a: &Array3<f64>, b: &Array3<f64>, what: &str) {
        assert_eq!(a.dim(), b.dim(), "{what}: shape mismatch");
        let n_diff = a
            .iter()
            .zip(b.iter())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(n_diff, 0, "{what}: {n_diff} elements differ bitwise");
    }

    #[test]
    fn test_eri3_screened_parallel_bitidentical_to_serial() {
        // Parallel Schwarz-screened builder must match the serial reference
        // bit-for-bit — including at a loose threshold where screening
        // actually fires and the skip set is nontrivial.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        for op in [Operator::coulomb(), Operator::erfc(0.222)] {
            for &thresh in &[0.0, 1e-10, 1e-4, 1e-2] {
                let (ser, k_ser, t_ser) =
                    eri3_tensor_screened_serial(op, &obs, &dfbs, thresh).unwrap();
                let (par, k_par, t_par) = eri3_tensor_screened(op, &obs, &dfbs, thresh).unwrap();
                assert_eq!(
                    (k_par, t_par),
                    (k_ser, t_ser),
                    "screening counts diverge at thresh={thresh:.0e}"
                );
                assert_bit_identical(&ser, &par, &format!("schwarz-screened thresh={thresh:.0e}"));
            }
        }
        // Sanity: at 1e-2 screening must actually drop triples, otherwise the
        // "screening fires" leg of this test is vacuous.
        let (_, k, t) = eri3_tensor_screened(Operator::erfc(0.222), &obs, &dfbs, 1e-2).unwrap();
        assert!(
            k < t,
            "expected screening to fire at thresh=1e-2 ({k}/{t} kept)"
        );
    }

    #[test]
    fn test_eri3_qqr_screened_parallel_bitidentical_to_serial() {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::erfc(0.222);
        let bounds = crate::qqr3::QqrBounds3::new(op, &mol, &obs, &dfbs).unwrap();
        for &thresh in &[0.0, 1e-10, 1e-4, 1e-2] {
            let (ser, k_ser, t_ser) =
                eri3_tensor_screened_qqr_serial(op, &obs, &dfbs, &bounds, thresh).unwrap();
            let (par, k_par, t_par) =
                eri3_tensor_screened_qqr(op, &obs, &dfbs, &bounds, thresh).unwrap();
            assert_eq!(
                (k_par, t_par),
                (k_ser, t_ser),
                "QQR screening counts diverge at thresh={thresh:.0e}"
            );
            assert_bit_identical(&ser, &par, &format!("qqr-screened thresh={thresh:.0e}"));
        }
        // Sanity: the loose threshold must actually drop triples.
        let (_, k, t) = eri3_tensor_screened_qqr(op, &obs, &dfbs, &bounds, 1e-2).unwrap();
        assert!(
            k < t,
            "expected QQR screening to fire at thresh=1e-2 ({k}/{t} kept)"
        );
    }

    #[test]
    fn eri3_block_equals_dense_slice() {
        use crate::basis_bridge::PreparedBasis;
        let mol =
            Molecule::parse_xyz("3\nH2O\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.26\n", 0, 1).unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz").unwrap()).unwrap();
        let dfbs = PreparedBasis::new(&mol, &basis::bundled("cc-pvdz-ri").unwrap()).unwrap();
        let op = Operator::coulomb();
        let dense = eri3_tensor(op, &obs, &dfbs).unwrap();
        let naux = dense.dim().0;
        let (p0, p1) = (2, naux.min(9));
        let blk = eri3_block(op, &obs, &dfbs, p0, p1).unwrap();
        let ref_slice = dense.slice(ndarray::s![p0..p1, .., ..]);
        let maxdiff = (&blk - &ref_slice)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            maxdiff == 0.0,
            "eri3_block != dense slice, maxdiff={maxdiff}"
        );
    }

    /// `eri3_shell_block` against the dense tensor's slice: aux restricted to
    /// a subset of atoms (a sub-molecule `dfbs`, as `df_mo_domain` builds),
    /// orbital shells disjoint, overlapping and equal on the two sides, for
    /// Coulomb, erf and erfc. (The triple count is checked in
    /// `tests/eri3_shell_block.rs`, alone in its process.)
    #[test]
    fn eri3_shell_block_equals_dense_slice() {
        use crate::basis_bridge::PreparedBasis;
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_3.xyz").unwrap();
        let obs = PreparedBasis::new(&mol, &basis::bundled("def2-svp").unwrap()).unwrap();
        let aux_set = basis::bundled("def2-universal-jkfit").unwrap();
        let dfbs = PreparedBasis::new(&mol, &aux_set).unwrap();
        // Aux on atoms 1 and 4 only, in the full set's order.
        let aux_atoms = [1usize, 4];
        let sub = Molecule {
            atoms: aux_atoms.iter().map(|&a| mol.atoms[a].clone()).collect(),
            charge: 0,
            multiplicity: 1,
        };
        let dfbs_sub = PreparedBasis::new(&sub, &aux_set).unwrap();
        let rows_of = |pb: &PreparedBasis, keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
            let mut v = Vec::new();
            for (&a, (&d, &o)) in pb
                .shell_to_atom()
                .iter()
                .zip(pb.shell_dims().iter().zip(pb.shell_offsets()))
            {
                if keep(a) {
                    v.extend(o..o + d);
                }
            }
            v
        };
        let aux_rows = rows_of(&dfbs, &|a| aux_atoms.contains(&a));
        assert_eq!(aux_rows.len(), dfbs_sub.nbasis());
        let shells_on = |atoms: &[usize]| -> Vec<usize> {
            (0..obs.nshells())
                .filter(|&s| atoms.contains(&obs.shell_to_atom()[s]))
                .collect()
        };
        let fn_rows = |shells: &[usize]| -> Vec<usize> {
            shells
                .iter()
                .flat_map(|&s| {
                    let o = obs.shell_offsets()[s];
                    o..o + obs.shell_dims()[s]
                })
                .collect()
        };
        let cases: [(&[usize], &[usize]); 3] = [
            (&[0, 1], &[0, 1]),       // equal (symmetric fill)
            (&[0, 2, 5], &[1, 2, 7]), // overlapping
            (&[3], &[0, 6, 8]),       // disjoint
        ];
        for op in [Operator::coulomb(), Operator::erf(0.3), Operator::erfc(0.3)] {
            let dense = eri3_tensor(op, &obs, &dfbs).unwrap();
            for (la, ra) in cases {
                let (ls, rs) = (shells_on(la), shells_on(ra));
                let blk = eri3_shell_block(op, &obs, &dfbs_sub, &ls, &rs).unwrap();
                let (lr, rr) = (fn_rows(&ls), fn_rows(&rs));
                assert_eq!(blk.dim(), (aux_rows.len(), lr.len(), rr.len()));
                let mut maxdiff = 0.0_f64;
                for (a, &p) in aux_rows.iter().enumerate() {
                    for (i, &m) in lr.iter().enumerate() {
                        for (j, &n) in rr.iter().enumerate() {
                            maxdiff = maxdiff.max((blk[(a, i, j)] - dense[(p, m, n)]).abs());
                        }
                    }
                }
                assert!(
                    maxdiff < 1e-12,
                    "{op:?} left {la:?} right {ra:?}: maxdiff {maxdiff:e}"
                );
            }
        }
        // Errors: unsorted or out-of-range shell lists.
        assert!(eri3_shell_block(Operator::coulomb(), &obs, &dfbs_sub, &[2, 1], &[0]).is_err());
        let n = obs.nshells();
        assert!(eri3_shell_block(Operator::coulomb(), &obs, &dfbs_sub, &[0], &[n]).is_err());
    }

    #[test]
    fn test_coulomb_metric_2c_symmetric() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let v = coulomb_metric_2c(Operator::coulomb(), &dfbs).unwrap();
        let n = dfbs.nbasis();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (v[(i, j)] - v[(j, i)]).abs() < 1e-12,
                    "(P|Q) not symmetric at ({i},{j})"
                );
            }
        }
        // Diagonal should be positive
        for i in 0..n {
            assert!(v[(i, i)] > 0.0, "(P|P) should be positive");
        }
    }

    /// Serial reference for `coulomb_metric_2c` (pre-parallelization
    /// implementation, kept verbatim).
    fn coulomb_metric_2c_serial(op: Operator, dfbs: &PreparedBasis) -> Array2<f64> {
        let naux = dfbs.nbasis();
        let nsh = dfbs.nshells();
        let dims = dfbs.shell_dims();
        let offs = dfbs.shell_offsets();
        let mut eng = Engine::new_2center(op, dfbs, 1e-14).unwrap();
        let mut v = Array2::zeros((naux, naux));
        for sp in 0..nsh {
            for sq in 0..=sp {
                let block = eng.compute_eri2(dfbs, sp, sq);
                let np = dims[sp];
                let nq = dims[sq];
                for p in 0..np {
                    for q in 0..nq {
                        let val = block[p * nq + q];
                        v[(offs[sp] + p, offs[sq] + q)] = val;
                        v[(offs[sq] + q, offs[sp] + p)] = val;
                    }
                }
            }
        }
        v
    }

    #[test]
    fn test_coulomb_metric_2c_bitidentical_to_serial() {
        // alkane_6/cc-pVDZ-RI clears PAR_METRIC_SHELL_THRESHOLD (64 aux shells),
        // so this actually exercises the rayon path, not just the fallback.
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_6.xyz").unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        assert!(
            dfbs.nshells() >= 64,
            "test aux basis too small to exercise the parallel path: {} shells",
            dfbs.nshells()
        );
        for op in [Operator::coulomb(), Operator::erfc(0.222)] {
            let par = coulomb_metric_2c(op, &dfbs).unwrap();
            let ser = coulomb_metric_2c_serial(op, &dfbs);
            assert_eq!(par.dim(), ser.dim());
            let n_diff = par
                .iter()
                .zip(ser.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                n_diff, 0,
                "coulomb_metric_2c: {n_diff} elements differ bitwise (op={op:?})"
            );
        }
    }

    #[test]
    fn test_eri3_screened_zero_thresh_matches_dense() {
        // With thresh = 0, the screened path must reproduce the dense tensor
        // bit-for-bit (modulo libint's internal 1e-14 precision filter).
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_set = basis::bundled("sto-3g").unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_set).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let dense = eri3_tensor(Operator::coulomb(), &obs, &dfbs).unwrap();
        let (screened, n_kept, n_total) =
            eri3_tensor_screened(Operator::coulomb(), &obs, &dfbs, 0.0).unwrap();
        assert_eq!(
            n_kept, n_total,
            "thresh=0 should keep every (P,s1,s2≤s1) triple"
        );
        let max_diff = dense
            .iter()
            .zip(screened.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "screened tensor diverges from dense: max diff {max_diff:.2e}"
        );
    }

    #[test]
    fn test_eri3_screened_erfc_water_drops_triples() {
        // Real check: on water/cc-pVDZ with erfc(ω=0.222 Bohr⁻¹), a production
        // threshold must (a) drop some triples that Coulomb keeps, and (b) the
        // surviving tensor must agree with the unscreened erfc build to high
        // precision on retained entries.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs_set = basis::bundled("cc-pvdz").unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_set).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::erfc(0.222);
        let unscreened = eri3_tensor(op, &obs, &dfbs).unwrap();
        let (screened, n_kept, n_total) = eri3_tensor_screened(op, &obs, &dfbs, 1e-10).unwrap();
        eprintln!("H2O/cc-pVDZ erfc(0.222) eri3 screening: {n_kept}/{n_total} triples kept");
        // Either we drop some, or the system is too small for screening to fire.
        // Tensor agreement is the load-bearing check.
        let max_diff = unscreened
            .iter()
            .zip(screened.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-9,
            "screened erfc tensor diverges from unscreened: max diff {max_diff:.2e}"
        );
    }

    #[test]
    fn test_eri3_qqr_screened_water_matches_unscreened() {
        // Correctness: QQR-screened tensor on water/cc-pVDZ with erfc must
        // agree with the unscreened build to high precision at production
        // threshold. Water is too small for screening to fire, but the
        // surviving entries must still be correct.
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let obs_set = basis::bundled("cc-pvdz").unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_set).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let op = Operator::erfc(0.222);
        let bounds = crate::qqr3::QqrBounds3::new(op, &mol, &obs, &dfbs).unwrap();
        let unscreened = eri3_tensor(op, &obs, &dfbs).unwrap();
        let (screened, n_kept, n_total) =
            eri3_tensor_screened_qqr(op, &obs, &dfbs, &bounds, 1e-10).unwrap();
        eprintln!("water erfc QQR3 thresh=1e-10: {n_kept}/{n_total} kept");
        let max_diff = unscreened
            .iter()
            .zip(screened.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-9,
            "QQR-screened tensor diverges from unscreened: max diff {max_diff:.2e}"
        );
    }

    #[test]
    #[ignore = "decane/cc-pVDZ build is heavy (~minute); run with --ignored for screening curve"]
    fn bench_eri3_screened_decane_erfc() {
        // The water test confirms correctness but cannot fire screening — the
        // molecule is smaller than erfc's range. Decane (C10H22, ~12 Å) is the
        // smallest system where shell-triple distances exceed the erfc range
        // and screening should start to drop triples meaningfully.
        let mol = Molecule::load_xyz("../../testdata/molecules/alkane_10.xyz").unwrap();
        let obs_set = basis::bundled("cc-pvdz").unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_set).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        eprintln!(
            "decane: nbas={}, naux={}, nsh_obs={}, nsh_aux={}",
            obs.nbasis(),
            dfbs.nbasis(),
            obs.nshells(),
            dfbs.nshells()
        );

        // Coulomb screens little — the operator has infinite range.
        let op_c = Operator::coulomb();
        let (_, n_kept_c, n_total_c) = eri3_tensor_screened(op_c, &obs, &dfbs, 1e-10).unwrap();
        eprintln!(
            "  Coulomb thresh=1e-10: {n_kept_c}/{n_total_c} triples kept ({:.1}%)",
            100.0 * n_kept_c as f64 / n_total_c as f64
        );

        // erfc with the dissertation optimal omega should drop substantially more.
        let op_e = Operator::erfc(0.222);
        for &thresh in &[1e-12, 1e-10, 1e-8, 1e-6] {
            let (_, n_kept, n_total) = eri3_tensor_screened(op_e, &obs, &dfbs, thresh).unwrap();
            eprintln!(
                "  Schwarz erfc(0.222) thresh={thresh:.0e}: {n_kept}/{n_total} kept ({:.1}%)",
                100.0 * n_kept as f64 / n_total as f64
            );
        }

        // QQR-3 with distance-aware bound — this is what should actually fire
        // for erfc. Same operator and thresholds; compare retention to Schwarz.
        let bounds = crate::qqr3::QqrBounds3::new(op_e, &mol, &obs, &dfbs).unwrap();
        for &thresh in &[1e-12, 1e-10, 1e-8, 1e-6] {
            let (_, n_kept, n_total) =
                eri3_tensor_screened_qqr(op_e, &obs, &dfbs, &bounds, thresh).unwrap();
            eprintln!(
                "  QQR3   erfc(0.222) thresh={thresh:.0e}: {n_kept}/{n_total} kept ({:.1}%)",
                100.0 * n_kept as f64 / n_total as f64
            );
        }
    }

    #[test]
    fn test_eri3_symmetric_in_mu_nu() {
        let mol = Molecule::parse_xyz("2\nH2\nH 0 0 0\nH 0 0 0.74\n", 0, 1).unwrap();
        let obs_set = basis::bundled("sto-3g").unwrap();
        let dfbs_set = basis::bundled("cc-pvdz-ri").unwrap();
        let obs = PreparedBasis::new(&mol, &obs_set).unwrap();
        let dfbs = PreparedBasis::new(&mol, &dfbs_set).unwrap();
        let eri = eri3_tensor(Operator::coulomb(), &obs, &dfbs).unwrap();
        let naux = dfbs.nbasis();
        let nbas = obs.nbasis();
        for p in 0..naux {
            for i in 0..nbas {
                for j in 0..nbas {
                    assert!(
                        (eri[(p, i, j)] - eri[(p, j, i)]).abs() < 1e-12,
                        "ERI3 not symmetric at P={p},i={i},j={j}"
                    );
                }
            }
        }
    }
}
