//! Direct J and K matrices from a pool of integral engines, for one density or
//! a stack of them.

use crate::direct_jk::gc_rotation::GcSlot;
use crate::screening::SchwarzBounds;
use ferric_core::parallel::ParallelContext;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ndarray::Array2;

/// Build the Coulomb (J) and exchange (K) matrices from the density matrix.
///
/// Uses Schwarz screening and 8-fold permutational symmetry of the ERIs.
///
/// Constructs a fresh [`crate::engine_pool::EnginePool`] every call. Fine for
/// one-shot callers (a single SCF Fock build per density update), but hot
/// repeat-callers (Newton/CPKS Hessian-vector products that call this dozens
/// of times per outer iteration on the SAME geometry/basis) should instead
/// build the pool ONCE and call [`build_jk_with_pool`] directly — see that
/// function's doc.
pub fn build_jk(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
) -> Result<usize, FerricError> {
    crate::quartet_scatter::check_nbf_shapes(
        "build_jk",
        prep.nbasis(),
        &[("d", d.dim()), ("j", j.dim()), ("k", k.dim())],
    )?;
    if let Some(store) = crate::incore_jk::store_for(bounds, prep)? {
        store.add_jk(d, j, k)?;
        return Ok(store.quartets());
    }
    let thresh = bounds.screen.full_build(thresh);
    let precision = ferric_integrals::engine_pool::eri_precision();
    // On a rotated basis the engines are the cached rotated ones; no pool on
    // the parent shells is built.
    // Both steps are rank-local before the build's first vote (the rotation
    // charge, or the digest): a failure is cast in that vote.
    let first_vote = |e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e);
    let rot = GcSlot::for_engines(bounds, prep, bounds.op, precision).map_err(first_vote)?;
    if let Some(rot) = rot {
        return rotated_jk(
            ctx,
            thresh,
            d,
            j,
            k,
            (rot, ctx.check_interrupted()),
            crate::reduce::default_band_bytes(),
        );
    }
    let pool =
        crate::engine_pool::EnginePool::new(bounds.op, prep, precision).map_err(first_vote)?;
    build_jk_with_pool(
        ctx,
        prep,
        bounds,
        thresh,
        d,
        j,
        k,
        &pool,
        crate::reduce::default_band_bytes(),
    )
}

/// Same as [`build_jk`], but takes a caller-supplied [`crate::engine_pool::EnginePool`]
/// instead of constructing one internally, and an explicit `band_bytes` live-set
/// budget for the deterministic reduction (see `reduce::resolve_band_bytes`).
///
/// `EnginePool` construction is geometry/basis-only (density-independent), so
/// it is safe — and, for repeat callers, important for performance — to build
/// it ONCE outside a Hessian-vector-product / CG loop and reuse it across
/// calls on the same `(prep, bounds.op)`. Reduction order (grouped
/// deterministic sum over shell-pair groups) is unchanged from `build_jk` and
/// does not depend on the pool OR on `band_bytes`, so results stay bit-identical
/// across thread counts AND across any choice of `band_bytes` — this parameter
/// affects ONLY the live-set/parallel width of the reduction, never the result
/// (see `reduce.rs` module docs). Repeat-callers that have a solver-resolved
/// `ooc_budget` in scope should pass `reduce::resolve_band_bytes(ooc_budget)`
/// instead of the env/auto-resolved `reduce::default_band_bytes()`, so the
/// TOML/config budget actually governs this scratch too.
#[allow(clippy::too_many_arguments)]
pub fn build_jk_with_pool(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<usize, FerricError> {
    use crate::quartet_scatter::{
        build_d_max_shell, canonical_bra_pairs, scatter_bra_pair, DensityScreen, JkDigest, JkMode,
        PairSpec, SymScale,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    crate::quartet_scatter::check_nbf_shapes(
        "build_jk_with_pool",
        prep.nbasis(),
        &[("d", d.dim()), ("j", j.dim()), ("k", k.dim())],
    )?;
    if let Some(store) = crate::incore_jk::store_for(bounds, prep)? {
        store.add_jk(d, j, k)?;
        return Ok(store.quartets());
    }
    let thresh = bounds.screen.full_build(thresh);
    // Rank-local steps before the build's first vote (the rotation charge,
    // or the digest): settled in it ([`pooled_pre`]).
    let (rot, interrupted) = pooled_pre(ctx, bounds, prep, pool)?;
    if let Some(rot) = rot {
        return rotated_jk(ctx, thresh, d, j, k, (rot, interrupted), band_bytes);
    }
    // The rotated build's inner walk is reported by `rotated_jk`.
    let t0 =
        (ferric_core::timing::enabled() && !bounds.gc.is_inert()).then(std::time::Instant::now);

    let nsh = prep.nshells();
    let nbf = prep.nbasis();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let computed_quartets = AtomicUsize::new(0);

    // Shell-blocked density-max table for Häser-Ahlrichs pair-wise screening.
    let d_max_shell = build_d_max_shell(prep, d);

    let shell_pairs: Vec<_> = canonical_bra_pairs(nsh);

    // MPI rank striping: every rank builds the identical `shell_pairs` list
    // above, then `ParallelContext::stripe` keeps only its own disjoint,
    // covering partition (see its doc for why round-robin, and the
    // bit-identity argument). Without this, every rank computed the FULL J/K
    // redundantly and the unconditional Allreduce below N-folded the result
    // instead of summing a genuine partition (confirmed: -np 2 water RHF
    // converged to ≈-3958 Ha instead of -76.03 Ha). This preserves the
    // thread-count bit-identity invariant this function is already relied on
    // for (see build_jk_bit_identical_across_thread_counts below).
    let shell_pairs: Vec<_> = ctx.stripe(shell_pairs);

    // One engine per rayon thread (see engine_pool) — constructing an engine in
    // the fold init fires once per work-chunk, not per thread, storming the
    // global libint2 ctor mutex on heavy-element bases. The pool is passed in
    // by the caller (see `build_jk_with_pool` doc) rather than built here, so
    // hot repeat-callers (Newton/CPKS) can construct it once outside their
    // loop instead of once per call.

    // Deterministic, memory-bounded reduction (see direct_jk.rs / reduce.rs).
    // The old `fold(..).reduce(..)` tree combined per-chunk (J,K) partials in a
    // worker-count-dependent order, so J/K (and every downstream SCF energy,
    // gradient, and MP2/RPA number built on this density) drifted ~1 ULP with
    // RAYON_NUM_THREADS (proven by the P7 whole-pipeline gradient bit-identity
    // test: RHF gradient differed in the last bits between 1 and 4 threads,
    // traced here). Partition the (s1,s2) shell-pair work list — a pure
    // function of nsh, never of the thread count — and fold group partials in
    // strict ascending group order: bit-identical across thread counts.
    let n_pairs = shell_pairs.len();
    let group_size = crate::reduce::deterministic_group_size(n_pairs);
    let n_groups = n_pairs.div_ceil(group_size.max(1)).max(1);

    // `band_bytes` is now an explicit parameter (see doc above): callers with
    // a solver-resolved `ooc_budget` pass `reduce::resolve_band_bytes(ooc_budget)`;
    // the plain `build_jk` wrapper and other no-budget callers pass
    // `reduce::default_band_bytes()` (env/auto-resolved), preserving the old
    // behavior byte-for-byte.
    let screen = DensityScreen::SixPair(&d_max_shell);
    // The CSB screen (with its ket lists, see `CsbScreen`) when
    // `[scf] screening = "csb"` attached an `M` table; `None` is plain
    // Schwarz, byte-identical.
    let csb = bounds
        .csb_m
        .as_ref()
        .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, thresh));
    let csb = csb.as_ref();
    // One group's bra pairs scattered into `mode`.
    let run = |g: usize, mode: &mut JkMode<'_>| {
        let lo = g * group_size;
        let hi = (lo + group_size).min(n_pairs);
        let mut local_count = 0usize;
        for &(s1, s2) in &shell_pairs[lo..hi] {
            if ferric_core::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            pool.with(|engine| {
                local_count += scatter_bra_pair(
                    engine,
                    prep,
                    dims,
                    offs,
                    &bounds.q,
                    csb,
                    bounds.csam_x.as_ref(),
                    &screen,
                    thresh,
                    d,
                    s1,
                    s2,
                    mode,
                    true,
                );
            });
        }
        computed_quartets.fetch_add(local_count, std::sync::atomic::Ordering::Relaxed);
    };
    let built = match bounds.digest.mode_collective(ctx, interrupted)? {
        JkDigest::Legacy => {
            let mut total_j = Array2::<f64>::zeros((nbf, nbf));
            let mut total_k = Array2::<f64>::zeros((nbf, nbf));
            crate::reduce::grouped_deterministic_sum_pair(
                &mut total_j,
                &mut total_k,
                n_groups,
                nbf,
                band_bytes,
                |g| {
                    let mut mode = JkMode::new_both(nbf);
                    run(g, &mut mode);
                    match mode {
                        JkMode::Both(j, k) => Ok((j, k)),
                        _ => unreachable!("build_jk_with_pool's legacy walk uses JkMode::Both"),
                    }
                },
            )
            .map(|()| [total_j, total_k])
        }
        JkDigest::Pair => PairSpec::both(nbf, dims, d, SymScale::Own)
            .sum_groups(ctx, n_groups, band_bytes, None, run)
            .map(|mut out| {
                [
                    out.j.take().expect("the J+K pair digest builds J"),
                    out.k.pop().expect("the J+K pair digest builds K"),
                ]
            }),
    };

    // MPI: reduce the rank-LOCAL partials, THEN accumulate. This function
    // ACCUMULATES onto `j`/`k` without zeroing them, so an Allreduce of the
    // output buffers would also multiply any pre-existing caller contents by the
    // world size. See `reduce::reduce_partial_across_ranks`. The build's
    // outcome since the digest vote is settled in the first reduction.
    let [total_j, total_k] = crate::reduce::reduce_partials_across_ranks(
        ctx,
        built,
        (nbf, nbf),
        crate::rank_agree::stage::DIRECT_JK,
    )?;

    *j += &total_j;
    *k += &total_k;

    let computed = computed_quartets.load(Ordering::SeqCst);
    if let Some(t0) = t0 {
        report_pooled_jk(false, t0.elapsed().as_secs_f64(), computed);
    }
    Ok(computed)
}

/// `FERRIC_TIMING` line of one pooled J/K build ([`build_jk_with_pool`]):
/// the response, Newton and stability builds.
fn report_pooled_jk(rotated: bool, wall: f64, quartets: usize) {
    if !ferric_core::timing::enabled() {
        return;
    }
    let what = if rotated {
        "rotated (gc rotation)"
    } else {
        "unrotated"
    };
    eprintln!("[timing] pooled-jk build ({what}): wall {wall:.3} s, {quartets} quartets");
}

/// The rotation of a pooled build and the engines on its shells.
type PooledRotation = (
    std::sync::Arc<crate::direct_jk::gc_rotation::RotatedJk>,
    std::sync::Arc<crate::engine_pool::EnginePool>,
);

/// The rank-local steps of a pooled build before its first collective:
/// the rotation ([`GcSlot::for_pool`]) and the interrupt check. The
/// rotation's failure is cast in the build's first vote
/// ([`crate::direct_jk::gc_rotation::fail_first_vote`]; the rotation was
/// being built, so the other ranks are at the rotated build's charge) and
/// returned; the interrupt's outcome is handed back to be settled in the
/// build's first collective (the rotation charge, the digest, or the
/// reduction of a build without a vote).
fn pooled_pre(
    ctx: &ParallelContext,
    bounds: &SchwarzBounds,
    prep: &PreparedBasis,
    pool: &crate::engine_pool::EnginePool,
) -> Result<(Option<PooledRotation>, Result<(), FerricError>), FerricError> {
    let rot = GcSlot::for_pool(bounds, prep, pool)
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    Ok((rot, ctx.check_interrupted()))
}

/// A pooled J/K build on the rotated shells of `rot`
/// ([`crate::direct_jk::gc_rotation`]): `D' = Tᵀ D T`, the unrotated walk
/// on the rotated basis, bounds and engines, then `j += T J' Tᵀ`,
/// `k += T K' Tᵀ`. Exact for any `D`; the transforms are serial, so the
/// result does not depend on the thread count.
fn rotated_jk(
    ctx: &ParallelContext,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
    ((rot, pool), prior): (PooledRotation, Result<(), FerricError>),
    band_bytes: usize,
) -> Result<usize, FerricError> {
    let t0 = std::time::Instant::now();
    let _charge = rot.charge_collective(ctx, prior, 3)?;
    let dr = rot.forward(d);
    let n = dr.nrows();
    let (mut jr, mut kr) = (Array2::<f64>::zeros((n, n)), Array2::<f64>::zeros((n, n)));
    let computed = build_jk_with_pool(
        ctx,
        &rot.basis.prep,
        &rot.bounds,
        thresh,
        &dr,
        &mut jr,
        &mut kr,
        &pool,
        band_bytes,
    )?;
    rot.back_add(&jr, j)?;
    rot.back_add(&kr, k)?;
    report_pooled_jk(true, t0.elapsed().as_secs_f64(), computed);
    Ok(computed)
}

/// The power of two `2^e` that brings `max_abs` into `(½, 1]`, as
/// `(2^e, 2^-e)`; `None` for `max_abs == 0`.
///
/// Scaling by a power of two is exact in floating point, so a linear operator
/// whose implementation screens on an ABSOLUTE threshold (the J/K builds skip
/// quartets with `bound · max|D| < thresh`) becomes exactly homogeneous when
/// applied to `2^-e · x` and scaled back by `2^e`. Response solvers need this:
/// their trial vectors shrink with the residual, and an absolute screen then
/// drops a growing share of the coupling (see [`build_jk_with_pool_homogeneous`]).
pub fn pow2_normalizer(max_abs: f64) -> Option<(f64, f64)> {
    if max_abs == 0.0 {
        return None;
    }
    let e = max_abs.log2().ceil() as i32;
    Some((2f64.powi(e), 2f64.powi(-e)))
}

/// [`build_jk_with_pool`] made homogeneous in `d`: `J(s·D) = s·J(D)` and
/// `K(s·D) = s·K(D)` exactly for any power of two `s`, for the response
/// matvecs (CPHF/CPKS, Newton, stability) whose trial densities shrink with
/// the residual.
///
/// `d` is scaled by the [`pow2_normalizer`] of `max|d|` before the build and
/// the matrices by its inverse after, so the absolute `bound · max|D| < thresh`
/// screen always sees a density with `max|D| ∈ (½, 1]`. A density already in
/// that range takes [`build_jk_with_pool`] directly, bit for bit; a zero `d`
/// adds nothing. Accumulates onto `j`/`k` like [`build_jk_with_pool`].
///
/// Use it only where `d` is a linear-response operand. An SCF Fock build
/// (incremental or not) wants the absolute screen: there the dropped
/// integrals bound an absolute Fock error.
#[allow(clippy::too_many_arguments)]
pub fn build_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: &Array2<f64>,
    j: &mut Array2<f64>,
    k: &mut Array2<f64>,
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<usize, FerricError> {
    let dmax = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let Some((scale, inv_scale)) = pow2_normalizer(dmax) else {
        return Ok(0);
    };
    if scale == 1.0 {
        return build_jk_with_pool(ctx, prep, bounds, thresh, d, j, k, pool, band_bytes);
    }
    let unit = inv_scale * d;
    let mut ju = Array2::<f64>::zeros(j.dim());
    let mut ku = Array2::<f64>::zeros(k.dim());
    let n = build_jk_with_pool(
        ctx, prep, bounds, thresh, &unit, &mut ju, &mut ku, pool, band_bytes,
    )?;
    j.scaled_add(scale, &ju);
    k.scaled_add(scale, &ku);
    Ok(n)
}

/// Open-shell response potentials in ONE quartet pass: `J(D_α + D_β)` and,
/// with `exchange`, `K(D_α)` and `K(D_β)` (`None` without), homogeneous in
/// `(D_α, D_β)` as [`build_jk_with_pool_homogeneous`] is in `D`: both spin
/// densities are scaled by the [`pow2_normalizer`] of their joint `max|D|`
/// before the build and the matrices by its inverse after.
///
/// It replaces two closed-shell `(J, K)` builds (one per spin) in the UHF/UKS
/// CPHF and three in the open-shell Newton/TRAH matvecs. See
/// [`build_response_jk_with_pool_homogeneous`], which this calls.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_spin_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    d: [&Array2<f64>; 2],
    exchange: bool,
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<(Array2<f64>, Option<[Array2<f64>; 2]>), FerricError> {
    let pass = PooledPass {
        prep,
        bounds,
        thresh,
        pool,
        band_bytes,
    };
    let (j, k) = build_response_jk_with_pool_homogeneous(ctx, pass, &d, true, exchange)?;
    let k = match k {
        Some(mut k) => {
            let kb = k.pop().expect("K of the beta density");
            let ka = k.pop().expect("K of the alpha density");
            Some([ka, kb])
        }
        None => None,
    };
    Ok((j.expect("J was requested"), k))
}

/// One pooled quartet pass of the response J/K builds: the basis `prep`, its
/// Schwarz `bounds`, the integral threshold `thresh`, the per-thread engine
/// `pool` and the reduction band `band_bytes`
/// ([`crate::reduce::resolve_band_bytes`]).
#[derive(Clone, Copy)]
pub(crate) struct PooledPass<'a> {
    pub(crate) prep: &'a PreparedBasis,
    pub(crate) bounds: &'a SchwarzBounds,
    pub(crate) thresh: f64,
    pub(crate) pool: &'a crate::engine_pool::EnginePool,
    pub(crate) band_bytes: usize,
}

/// The response potentials of one or two densities `d` (a closed-shell
/// perturbation, or the `(D_α, D_β)` of an open-shell one) from ONE quartet
/// pass: `J[Σ d]` when `want_j`, `K[d_i]` of each when `want_k` (`None` for
/// what was not asked for; neither asked, no pass). Homogeneous in `d`: the
/// densities are scaled by the [`pow2_normalizer`] of their joint `max|D|`
/// before the build and the matrices by its inverse after.
///
/// The integrals are computed once and contracted with every density through
/// the build's digest ([`crate::quartet_scatter::JkDigest`]: the pair digest
/// by default, the `JkMode` image scatter for `legacy`). The quartet screen is
/// the six-pairing one when J is built and the four exchange pairings
/// ([`DensityScreen::FourPairK`](crate::quartet_scatter::DensityScreen)) for
/// K alone, on `Σ |d_i|` (an elementwise bound on every density contracted,
/// the total included), symmetrized so it also bounds a transposed read. Fold
/// order is a pure function of the shell-pair list, so the result does not
/// depend on the thread count. The in-core store and the contraction
/// rotation are honoured as in [`build_jk`].
pub(crate) fn build_response_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    pass: PooledPass<'_>,
    d: &[&Array2<f64>],
    want_j: bool,
    want_k: bool,
) -> Result<(Option<Array2<f64>>, Option<Vec<Array2<f64>>>), FerricError> {
    let PooledPass {
        prep,
        bounds,
        thresh,
        pool,
        band_bytes,
    } = pass;
    use crate::quartet_scatter::{
        build_d_max_shell, build_d_max_shell_spin_sum, canonical_bra_pairs, scatter_bra_pair,
        DensityScreen, JkDigest, JkMode, PairSpec, SymScale,
    };
    assert!(
        matches!(d.len(), 1 | 2),
        "build_response_jk_with_pool_homogeneous takes one or two densities"
    );
    if !want_j && !want_k {
        return Ok((None, None));
    }
    let nbf = prep.nbasis();
    // The store lookup is rank-local before the build's first vote: cast in
    // it. The store's replicated build issues no collective.
    let store = crate::incore_jk::store_for(bounds, prep)
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    if let Some(store) = store {
        // The in-core store builds J and K together; keep what was asked for.
        let (j, k) = if d.len() == 1 {
            let (mut j, mut k) = (Array2::zeros((nbf, nbf)), Array2::zeros((nbf, nbf)));
            store.add_jk(d[0], &mut j, &mut k)?;
            (j, Some(vec![k]))
        } else {
            let (j, k) = store.spin_jk([d[0], d[1]], want_k)?;
            (j, k.map(Vec::from))
        };
        return Ok((want_j.then_some(j), if want_k { k } else { None }));
    }
    let thresh = bounds.screen.full_build(thresh);
    let (rot, interrupted) = pooled_pre(ctx, bounds, prep, pool)?;
    if let Some((rot, rpool)) = rot {
        // The rotated build of the same call (module `direct_jk::gc_rotation`).
        let _charge = rot.charge_collective(ctx, interrupted, 3 * d.len())?;
        let dr: Vec<Array2<f64>> = d.iter().map(|x| rot.forward(x)).collect();
        let rotated = PooledPass {
            prep: &rot.basis.prep,
            bounds: &rot.bounds,
            thresh,
            pool: &rpool,
            band_bytes,
        };
        let (jr, kr) = build_response_jk_with_pool_homogeneous(
            ctx,
            rotated,
            &dr.iter().collect::<Vec<_>>(),
            want_j,
            want_k,
        )?;
        let j = jr.map(|j| rot.back(&j)).transpose()?;
        let k = kr
            .map(|ks| {
                ks.iter()
                    .map(|k| rot.back(k))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        return Ok((j, k));
    }
    let zero = || Array2::<f64>::zeros((nbf, nbf));
    let dmax = d
        .iter()
        .flat_map(|m| m.iter())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let Some((scale, inv_scale)) = pow2_normalizer(dmax) else {
        return Ok((
            want_j.then(zero),
            want_k.then(|| d.iter().map(|_| zero()).collect()),
        ));
    };
    let u: Vec<Array2<f64>> = d.iter().map(|x| inv_scale * *x).collect();
    let open = u.len() == 2;
    let total = if open { &u[0] + &u[1] } else { u[0].clone() };
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let mut d_max_shell = if open {
        build_d_max_shell_spin_sum(prep, &u[0], &u[1])
    } else {
        build_d_max_shell(prep, &u[0])
    };
    // The build's first vote; the interrupt check is settled in it.
    let digest = bounds.digest.mode_collective(ctx, interrupted)?;
    // Legacy K of two densities has no K-only mode: it runs `JkMode::Uhf`
    // (J discarded), so it needs the J pairings in its screen too.
    let j_in_walk = want_j || (open && digest == JkDigest::Legacy);
    if !j_in_walk {
        // FourPairK needs a symmetric table (its doc); max(t, tᵀ) is one.
        let t = d_max_shell.t().to_owned();
        d_max_shell.zip_mut_with(&t, |a, b| *a = a.max(*b));
    }
    let screen = if j_in_walk {
        DensityScreen::SixPair(&d_max_shell)
    } else {
        DensityScreen::FourPairK(&d_max_shell)
    };
    // The CSB screen (with its ket lists, see `CsbScreen`) when
    // `[scf] screening = "csb"` attached an `M` table; `None` is plain
    // Schwarz, byte-identical.
    let csb = bounds
        .csb_m
        .as_ref()
        .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, thresh));
    let csb = csb.as_ref();
    let shell_pairs = ctx.stripe(canonical_bra_pairs(prep.nshells()));
    let n_pairs = shell_pairs.len();
    let group_size = crate::reduce::deterministic_group_size(n_pairs);
    let n_groups = n_pairs.div_ceil(group_size.max(1)).max(1);
    let t0 = ferric_core::timing::enabled().then(std::time::Instant::now);
    let quartets = std::sync::atomic::AtomicUsize::new(0);
    let run = |g: usize, mode: &mut JkMode<'_>| {
        let lo = g * group_size;
        let hi = (lo + group_size).min(n_pairs);
        let mut count = 0usize;
        for &(s1, s2) in &shell_pairs[lo..hi] {
            if ferric_core::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            pool.with(|engine| {
                count += scatter_bra_pair(
                    engine,
                    prep,
                    dims,
                    offs,
                    &bounds.q,
                    csb,
                    bounds.csam_x.as_ref(),
                    &screen,
                    thresh,
                    &total,
                    s1,
                    s2,
                    mode,
                    true,
                );
            });
        }
        quartets.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    };
    // The walk's outcome (sum_groups' charge vote is rank-consistent; the
    // folds are rank-local) is settled in the first reduction below.
    type Built = (Option<Array2<f64>>, Option<Vec<Array2<f64>>>);
    let built: Result<Built, FerricError> = match digest {
        JkDigest::Pair => {
            // The bra-pair-local digest of the SCF walks: same integrals and
            // screen, its summation order.
            let kd: Vec<&Array2<f64>> = if want_k {
                u.iter().collect()
            } else {
                Vec::new()
            };
            let mut spec = if want_j && want_k && !open {
                PairSpec::both(nbf, dims, &u[0], SymScale::Own)
            } else {
                PairSpec::response(nbf, dims, want_j.then_some(&total), &kd)
            };
            spec.sum_groups(ctx, n_groups, band_bytes, None, run)
                .map(|out| (out.j, want_k.then_some(out.k)))
        }
        JkDigest::Legacy => {
            let mut a = zero();
            let mut b = zero();
            let mut c = zero();
            match (open, want_j, want_k) {
                (false, true, true) => crate::reduce::grouped_deterministic_sum_pair(
                    &mut a,
                    &mut b,
                    n_groups,
                    nbf,
                    band_bytes,
                    |g| {
                        let mut mode = JkMode::new_both(nbf);
                        run(g, &mut mode);
                        match mode {
                            JkMode::Both(j, k) => Ok((j, k)),
                            _ => unreachable!("JkMode::Both in, JkMode::Both out"),
                        }
                    },
                )
                .map(|()| (Some(a), Some(vec![b]))),
                (_, true, false) | (false, false, true) => {
                    let j_only = want_j;
                    crate::reduce::grouped_deterministic_sum(
                        &mut a,
                        n_groups,
                        nbf,
                        band_bytes,
                        |g| {
                            let mut mode = if j_only {
                                JkMode::new_j(nbf)
                            } else {
                                JkMode::new_k(nbf)
                            };
                            run(g, &mut mode);
                            match mode {
                                JkMode::JOnly(m) | JkMode::KOnly(m) => Ok(m),
                                _ => unreachable!("JkMode::JOnly/KOnly in, the same out"),
                            }
                        },
                    )
                    .map(|()| {
                        if j_only {
                            (Some(a), None)
                        } else {
                            (None, Some(vec![a]))
                        }
                    })
                }
                (true, _, true) => crate::reduce::grouped_deterministic_sum_triple(
                    &mut a,
                    &mut b,
                    &mut c,
                    n_groups,
                    nbf,
                    band_bytes,
                    |g| {
                        let mut mode = JkMode::new_uhf(nbf, &u[0], &u[1]);
                        run(g, &mut mode);
                        match mode {
                            JkMode::Uhf(j, ka, kb, _, _) => Ok((j, ka, kb)),
                            _ => unreachable!("JkMode::Uhf in, JkMode::Uhf out"),
                        }
                    },
                )
                .map(|()| (want_j.then_some(a), Some(vec![b, c]))),
                (_, false, false) => unreachable!("returned early"),
            }
        }
    };
    // J (when asked) then each K, in a fixed order on every rank; the
    // first reduction settles the build's outcome, the rest are plain.
    let nk = if want_k { d.len() } else { 0 };
    let flat = built.and_then(|(j, k)| {
        let mats: Vec<Array2<f64>> = j.into_iter().chain(k.into_iter().flatten()).collect();
        if mats.len() == usize::from(want_j) + nk {
            Ok(mats)
        } else {
            Err(FerricError::General(format!(
                "response J/K: {} matrices built, {} expected",
                mats.len(),
                usize::from(want_j) + nk
            )))
        }
    });
    let stage = crate::rank_agree::stage::DIRECT_JK;
    let mut reduced = Vec::with_capacity(usize::from(want_j) + nk);
    match flat {
        Err(e) => return Err(crate::reduce::fail_reduction(ctx, e, (nbf, nbf), stage)),
        Ok(mats) => {
            for m in mats {
                let r = crate::reduce::reduce_partial_across_ranks(ctx, Ok(m), (nbf, nbf), stage)?;
                reduced.push(scale * r);
            }
        }
    }
    if let Some(t0) = t0 {
        report_pooled_jk(
            false,
            t0.elapsed().as_secs_f64(),
            quartets.load(std::sync::atomic::Ordering::Relaxed),
        );
    }
    let mut it = reduced.into_iter();
    let j = if want_j { it.next() } else { None };
    let k = want_k.then(|| it.collect());
    Ok((j, k))
}

/// Coulomb matrices of every `jd` density and exchange matrices of every `kd`
/// density from ONE quartet pass (the block CPHF/CPKS solves every nuclear
/// coordinate at once, so the integrals are computed once per iteration, not
/// once per coordinate). Homogeneous in each density separately, as
/// [`build_jk_with_pool_homogeneous`]: each is scaled by its own
/// [`pow2_normalizer`] before the build and its matrix by the inverse after
/// (a zero density gives zero matrices). The quartet screen is the
/// six-pairing one on the elementwise max of all the scaled `|D|` and
/// `|Dᵀ|`, a bound for every density. Fold order is a pure function of the
/// shell-pair list, so the result does not depend on the thread count.
///
/// Exact for NON-symmetric densities too: unless every exchange density is
/// symmetric to roundoff (then each is symmetrised, as the pair digest does,
/// and a transposed image is its direct tile transposed), the
/// [`JkMode::Multi`](crate::quartet_scatter::JkMode::Multi) digest
/// applies each of the eight images `(ab|cd)` of a computed integral
/// literally (`J[a,b] += D[c,d]·v`, `K[a,c] += D[b,d]·v`), never folding a
/// pair of images through `D = Dᵀ`, so `K[D]` is the general
/// `Σ (μλ|νσ) D_λσ` (and `J[D] = J[½(D + Dᵀ)]`). The scatter reads the
/// density blocks of both orientations (`D[s4,s2]` as well as `D[s2,s4]`),
/// which is why the screening table takes `max(|D|, |Dᵀ|)`; for a symmetric
/// density that is `|D|` itself, so the symmetric callers are unchanged.
/// [`build_multi_jk`] is the public entry point.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_multi_jk_with_pool_homogeneous(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    jd: &[&Array2<f64>],
    kd: &[&Array2<f64>],
    pool: &crate::engine_pool::EnginePool,
    band_bytes: usize,
) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
    use crate::quartet_scatter::{
        build_d_max_shell, canonical_bra_pairs, scatter_bra_pair, DensityScreen, JkMode,
    };
    // Nothing to build (both matrices fitted): no pass, and no zero-width
    // partial for the fold to split into rows.
    if jd.is_empty() && kd.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    // The store lookup is rank-local before the build's first vote (cast in
    // it, as the rotation is in `pooled_pre`). The store's replicated build
    // issues no collective; it is attached on every rank or on none.
    let store = crate::incore_jk::store_for(bounds, prep)
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    if let Some(store) = store {
        return store.jk_multi(jd, kd);
    }
    let thresh = bounds.screen.full_build(thresh);
    let (rot, interrupted) = pooled_pre(ctx, bounds, prep, pool)?;
    // The unrotated walk's first vote. Its only data collective is the
    // reduction below, but a rank that failed before it knew which build
    // it runs (the caller's set-up, the store lookup, the rotation) casts
    // its failure in a vote tagged as every direct build's first one
    // (`fail_first_vote`, `stage::JK_DIGEST`; the rotated build's is its
    // charge), and must meet this build there, not in the reduction. The
    // interrupt check is settled in the same vote.
    let interrupted = if rot.is_none() {
        Ok(crate::rank_agree::agree_ok(
            ctx,
            interrupted,
            crate::rank_agree::stage::JK_DIGEST,
        )?)
    } else {
        interrupted
    };
    if let Some((rot, rpool)) = rot {
        // The rotated build of the same call (module `direct_jk::gc_rotation`).
        let _charge = rot.charge_collective(ctx, interrupted, 2 * (jd.len() + kd.len()))?;
        let jr: Vec<Array2<f64>> = jd.iter().map(|d| rot.forward(d)).collect();
        let kr: Vec<Array2<f64>> = kd.iter().map(|d| rot.forward(d)).collect();
        let (js, ks) = build_multi_jk_with_pool_homogeneous(
            ctx,
            &rot.basis.prep,
            &rot.bounds,
            thresh,
            &jr.iter().collect::<Vec<_>>(),
            &kr.iter().collect::<Vec<_>>(),
            &rpool,
            band_bytes,
        )?;
        let back = |xs: Vec<Array2<f64>>| -> Result<Vec<Array2<f64>>, FerricError> {
            xs.iter().map(|x| rot.back(x)).collect()
        };
        return Ok((back(js)?, back(ks)?));
    }
    let nbf = prep.nbasis();
    // The exchange stack takes the symmetric kernel (a transposed image is
    // the transpose of its direct tile) when every density is symmetric to
    // roundoff, symmetrised as the pair digest symmetrises such a density
    // (`quartet_scatter::is_symmetric_to_roundoff`): the response densities
    // `C κ Cᵀ + (C κ Cᵀ)ᵀ` are symmetric only to GEMM rounding.
    let k_symmetrize = kd
        .iter()
        .all(|d| crate::quartet_scatter::is_symmetric_to_roundoff(d, None));
    let (jst, jscale) = stack_multi_densities(nbf, jd, false);
    let (kst, kscale) = stack_multi_densities(nbf, kd, k_symmetrize);
    let dabs = multi_density_abs_max(nbf, &[&jst, &kst]);
    let d_max_shell = build_d_max_shell(prep, &dabs);
    let screen = DensityScreen::SixPair(&d_max_shell);
    // The CSB screen (with its ket lists, see `CsbScreen`) when
    // `[scf] screening = "csb"` attached an `M` table; `None` is plain
    // Schwarz, byte-identical.
    let csb = bounds
        .csb_m
        .as_ref()
        .map(|m| crate::quartet_scatter::CsbScreen::new(&bounds.q, m, &screen, thresh));
    let csb = csb.as_ref();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let shell_pairs = ctx.stripe(canonical_bra_pairs(prep.nshells()));
    let n_pairs = shell_pairs.len();
    let (mj, mk) = (jd.len(), kd.len());
    let ncol = mj + mk;
    let group_size = multi_group_size(n_pairs, ncol);
    let n_groups = n_pairs.div_ceil(group_size.max(1)).max(1);
    let k_sym = crate::quartet_scatter::stack_is_symmetric(&kst);
    // One (nbf², mj + mk) partial per group: the band budget is shared by the
    // matrices each partial holds. The partials are folded onto `acc` with the
    // accumulator split across threads ([`grouped_deterministic_fold_columns`]):
    // every element still receives its group additions in ascending group order,
    // so the bits are those of a serial fold and no thread count can change them.
    // Each group's walk writes straight into its fold slot `y` (the interleaved
    // layout `JkMode::Multi` scatters into): no per-group allocation or copy.
    let t0 = ferric_core::timing::enabled().then(std::time::Instant::now);
    let quartets = std::sync::atomic::AtomicUsize::new(0);
    let mut acc = Array2::<f64>::zeros((nbf * nbf, ncol));
    let band = crate::reduce::band_width(nbf, band_bytes / ncol.max(1));
    let mut scratch: Vec<Vec<f64>> = Vec::new();
    crate::reduce::grouped_deterministic_fold_columns(
        acc.as_slice_mut()
            .expect("a fresh standard-layout accumulator"),
        n_groups,
        band,
        &mut scratch,
        |g, y| {
            let lo = g * group_size;
            let hi = (lo + group_size).min(n_pairs);
            let mut mode = JkMode::new_multi(&jst, &kst, y, k_sym);
            let mut count = 0usize;
            for &(s1, s2) in &shell_pairs[lo..hi] {
                if ferric_core::INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
                    continue;
                }
                pool.with(|engine| {
                    count += scatter_bra_pair(
                        engine,
                        prep,
                        dims,
                        offs,
                        &bounds.q,
                        csb,
                        bounds.csam_x.as_ref(),
                        &screen,
                        thresh,
                        &dabs,
                        s1,
                        s2,
                        &mut mode,
                        true,
                    );
                });
            }
            quartets.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
        },
    );
    if let Some(t0) = t0 {
        eprintln!(
            "[timing] multi-jk build (m = {mj} J + {mk} K, {n_groups} groups): wall {:.3} s, {} quartets",
            t0.elapsed().as_secs_f64(),
            quartets.load(std::sync::atomic::Ordering::Relaxed)
        );
    }
    // Nothing fallible since the first vote (which settled the interrupt
    // check); the reduction stays a settled one.
    let acc = crate::reduce::reduce_partial_across_ranks(
        ctx,
        interrupted.map(|()| acc),
        (nbf * nbf, ncol),
        crate::rank_agree::stage::DIRECT_JK,
    )?;
    let unstack = |lo: usize, scales: &[f64]| -> Vec<Array2<f64>> {
        scales
            .iter()
            .enumerate()
            .map(|(i, &sc)| {
                let col = acc.column(lo + i).to_owned();
                sc * col.into_shape_with_order((nbf, nbf)).expect("nbf² entries")
            })
            .collect()
    };
    Ok((unstack(0, &jscale), unstack(mj, &kscale)))
}

/// The `(nbf, nbf, m)` stack of [`build_multi_jk_with_pool_homogeneous`]:
/// each density scaled into max|D| ∈ (½, 1] (its scale returned; 0 for a
/// zero density, whose lane stays zero) and, with `symmetrize`, replaced by
/// its symmetric part `½(D + Dᵀ)`, which is exactly symmetric.
pub(super) fn stack_multi_densities(
    nbf: usize,
    ds: &[&Array2<f64>],
    symmetrize: bool,
) -> (ndarray::Array3<f64>, Vec<f64>) {
    let mut out = ndarray::Array3::<f64>::zeros((nbf, nbf, ds.len()));
    let mut scales = Vec::with_capacity(ds.len());
    for (i, d) in ds.iter().enumerate() {
        let dmax = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        match pow2_normalizer(dmax) {
            Some((scale, inv)) => {
                let mut lane = out.index_axis_mut(ndarray::Axis(2), i);
                if symmetrize {
                    lane.assign(&((0.5 * inv) * &(*d + &d.t())));
                } else {
                    lane.assign(&(inv * *d));
                }
                scales.push(scale);
            }
            None => scales.push(0.0),
        }
    }
    (out, scales)
}

/// Fewest reduction groups of a multi-density build: enough to keep a pool of
/// workers fed. A constant, never the thread count, so the partition (and the
/// fold order) stays a pure function of the work list and `m`.
const MULTI_MIN_GROUPS: usize = 64;

/// Bra pairs per reduction group of [`build_multi_jk_with_pool_homogeneous`]
/// with `ncol` matrices per partial: [`crate::reduce::deterministic_group_size`],
/// coarsened so the group count is at most `max(TARGET_GROUPS / ncol,
/// MULTI_MIN_GROUPS)`. Every group zeroes and folds a dense `nbf²·ncol`
/// partial, so at 1024 groups the zero-and-fold traffic grows with `ncol` and
/// rivals the digest itself; the coarser partition keeps it near that of a
/// single-density build. A pure function of `(n_pairs, ncol)`.
pub(super) fn multi_group_size(n_pairs: usize, ncol: usize) -> usize {
    let target = (crate::reduce::TARGET_GROUPS / ncol.max(1)).max(MULTI_MIN_GROUPS);
    crate::reduce::deterministic_group_size(n_pairs).max(n_pairs.div_ceil(target).max(1))
}

/// `max_i max(|D_i[μ,ν]|, |D_i[ν,μ]|)` over the `(nbf, nbf, m)` stacks: the
/// screening table of [`build_multi_jk_with_pool_homogeneous`], symmetric so
/// it bounds the transposed density reads of a non-symmetric density.
pub(super) fn multi_density_abs_max(nbf: usize, stacks: &[&ndarray::Array3<f64>]) -> Array2<f64> {
    let mut dabs = Array2::<f64>::zeros((nbf, nbf));
    for st in stacks {
        for ((mu, nu, _), v) in st.indexed_iter() {
            let a = &mut dabs[(mu, nu)];
            *a = a.max(v.abs());
        }
    }
    for mu in 0..nbf {
        for nu in 0..mu {
            let m = dabs[(mu, nu)].max(dabs[(nu, mu)]);
            dabs[(mu, nu)] = m;
            dabs[(nu, mu)] = m;
        }
    }
    dabs
}

/// Coulomb matrices of every `jd` density and exchange matrices of every `kd`
/// density, any REAL densities (symmetric or not), from ONE pass over the
/// Schwarz-screened four-centre integrals of `bounds.op`:
/// `J[D] = Σ (μν|λσ) D_λσ` (which only sees `½(D + Dᵀ)`) and
/// `K[D] = Σ (μλ|νσ) D_λσ` (`K[Dᵀ] = K[D]ᵀ`, so an antisymmetric density
/// gives an antisymmetric K).
///
/// Homogeneous in each density: `thresh` screens each density scaled into
/// `max|D| ∈ (½, 1]` ([`pow2_normalizer`]), so `J(s·D) = s·J(D)` exactly for
/// a power of two `s` — the property a response solver's shrinking trial
/// vectors need. Builds its own engine pool; the in-core store and the
/// contraction rotation are honoured as in [`build_jk`], and both are exact
/// for any density. The scatter applies each of the eight images of an
/// integral literally and never folds two of them by assuming `D = Dᵀ`, so
/// it is exact for a non-symmetric density.
pub fn build_multi_jk(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    bounds: &SchwarzBounds,
    thresh: f64,
    jd: &[&Array2<f64>],
    kd: &[&Array2<f64>],
) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
    let shapes: Vec<(&str, (usize, usize))> = jd
        .iter()
        .map(|d| ("jd", d.dim()))
        .chain(kd.iter().map(|d| ("kd", d.dim())))
        .collect();
    // Nothing to build: no pass, no collective, on any rank (the inputs are
    // the same on every rank), and no engine pool.
    if jd.is_empty() && kd.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    // Both steps are rank-local before the build's first vote: a failure is
    // cast in that vote, so no rank leaves while the others wait in it.
    let pool = crate::quartet_scatter::check_nbf_shapes("build_multi_jk", prep.nbasis(), &shapes)
        .and_then(|()| {
            crate::engine_pool::EnginePool::new(
                bounds.op,
                prep,
                ferric_integrals::engine_pool::eri_precision(),
            )
        })
        .and_then(|p| {
            crate::rank_agree::fault_point(crate::rank_agree::stage::MULTI_JK_SETUP).map(|()| p)
        })
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    build_multi_jk_with_pool_homogeneous(
        ctx,
        prep,
        bounds,
        thresh,
        jd,
        kd,
        &pool,
        crate::reduce::default_band_bytes(),
    )
}

/// [`build_multi_jk`] on the Schwarz bounds of `op` it computes first (the
/// Python `AoIntegrals.jk` stack path). The bounds are rank-local, so a
/// failure there is cast in the build's first vote
/// (`crate::direct_jk::gc_rotation::fail_first_vote`): no rank leaves while
/// the others wait in it. The fault-injection site is
/// [`crate::rank_agree::stage::MULTI_JK_SCHWARZ`].
pub fn build_multi_jk_screened(
    ctx: &ParallelContext,
    prep: &PreparedBasis,
    op: Operator,
    thresh: f64,
    jd: &[&Array2<f64>],
    kd: &[&Array2<f64>],
) -> Result<(Vec<Array2<f64>>, Vec<Array2<f64>>), FerricError> {
    // Nothing to build: no bounds, no pass and no collective on any rank, as
    // in `build_multi_jk`.
    if jd.is_empty() && kd.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let bounds = SchwarzBounds::compute(op, prep)
        .and_then(|b| {
            crate::rank_agree::fault_point(crate::rank_agree::stage::MULTI_JK_SCHWARZ).map(|()| b)
        })
        .map_err(|e| crate::direct_jk::gc_rotation::fail_first_vote(ctx, e))?;
    build_multi_jk(ctx, prep, &bounds, thresh, jd, kd)
}
