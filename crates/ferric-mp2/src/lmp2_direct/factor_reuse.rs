//! Stage-5 factor reuse across nested domain groups (exact reorganisation).
//!
//! A domain group's fit domain `D = D_i ∪ D_j` very often CONTAINS the domain
//! of a smaller group: measured on n-alkanes (6-31G / cc-pVDZ-RI, ε = 1e-4,
//! production maps) 805 of 1031 groups at C32 and 187 of 251 at C20, with the
//! largest such subset holding a median 94% / 93% of the group's aux
//! functions. Each group is then fitted from its PARENT (the largest group
//! whose domain is a strict subset of its own) instead of from scratch:
//!
//! * Factor. Order the group's aux functions as the parent's factor order
//!   `S` followed by the new functions `R = D \ S` (sorted shells). With
//!   `L_S` the parent's factor, `Y = L_S⁻¹ V_SR`, the Schur complement
//!   `Σ = V_RR − Yᵀ Y` and `L_Σ = chol(Σ)`,
//!   `L = [[L_S, 0], [Yᵀ, L_Σ]]` is the Cholesky factor of `V_DD` in that
//!   order: `|S|³/3` of the `|D|³/3` factorisation is not redone.
//! * Whitening. `W_k = L⁻¹ A_k` splits into `W_top = L_S⁻¹ A_k[S]` and
//!   `W_bot = L_Σ⁻¹ (A_k[R] − Yᵀ W_top)`. For an occupied the parent also
//!   whitened, `W_top` IS the parent's `W_k` (same factor, same rows), so only
//!   the `|R|` new rows are solved. The parent whitens each such occupied over
//!   the union of its own and its descendants' columns ([`GroupForest::want`]).
//!
//! `W_iᵀ W_j = A_iᵀ V_DD⁻¹ A_j` does not depend on the order of the aux
//! functions, so the fitted pair blocks are the from-scratch ones up to
//! rounding (≈ κ(V_DD)·u), not bit for bit. A group with no parent (a root)
//! is fitted exactly as before, in sorted-shell order. The forest is a pure
//! function of the groups and the scratch budget, never of the thread count,
//! so a run is bit-identical across thread counts. With the budget too small
//! to retain an ancestor chain a group is made a root (factored from scratch,
//! the same blocks to rounding); `scratch_budget_bytes = 0` makes every group
//! a root, which is the test oracle.
//!
//! Scheduling: a tree is one serial task (a child needs its parent's factor),
//! so trees are split until none holds more than `1/FOREST_MIN_TREES` of the
//! estimated work (a constant, not the thread count), and workers pull trees
//! largest first. Measured before both (C32): stage-5 thread-seconds fell from
//! 105 to 70 but the wall did not move, the 25 natural trees being handed out
//! by a par_iter that gives the first thieves the small tail.
use super::*;

/// A fitted group's factor and whitened strips, retained while its children
/// (in the [`GroupForest`]) are fitted from it.
pub(super) struct NodeFactor {
    /// Aux shells in factor order.
    pub(super) shells: Vec<usize>,
    /// Aux functions in factor order (the rows of `l` and of every `W_k`).
    pub(super) funcs: Vec<usize>,
    /// Lower Cholesky factor of `V` over `funcs`.
    pub(super) l: Array2<f64>,
    /// The group's whitened occupieds over `funcs`.
    pub(super) ws: GroupWs,
}

/// A child's factor relative to its parent: the new shells and functions
/// (`R`, after the parent's `S`), `Y = L_S⁻¹ V_SR` (`|S| × |R|`) and the
/// Schur complement's factor `L_Σ` (`|R| × |R|`).
pub(super) struct Extension {
    pub(super) new_shells: Vec<usize>,
    pub(super) new_funcs: Vec<usize>,
    pub(super) y: Array2<f64>,
    pub(super) ls: Array2<f64>,
}

/// `V[order, order[n_head..]]`: the columns of the new shells over every row
/// of `order`, column-major `d × r` (the rows of the head shells are `V_SR`,
/// the rest `V_RR`, whose strict upper triangle is left zero: only the lower
/// triangle of the Schur complement is factored).
fn gather_vdd_cols(
    order: &[usize],
    n_head: usize,
    dims_df: &[usize],
    metric_blocks: &MetricBlocks,
    what: &str,
) -> Result<Array2<f64>, FerricError> {
    let d: usize = order.iter().map(|&sh| dims_df[sh]).sum();
    let mut loc = Vec::with_capacity(order.len());
    let mut acc = 0usize;
    for &sh in order {
        loc.push(acc);
        acc += dims_df[sh];
    }
    let p = loc.get(n_head).copied().unwrap_or(d);
    let r = d - p;
    let mut buf = vec![0.0f64; d * r];
    for (by, &sq) in order.iter().enumerate().skip(n_head) {
        for (bx, &sp) in order.iter().enumerate() {
            if bx >= n_head && bx < by {
                continue; // strict upper triangle of V_RR
            }
            let (key, transposed) = if sp >= sq {
                ((sp, sq), false)
            } else {
                ((sq, sp), true)
            };
            let blk = metric_blocks.get(key.0, key.1).ok_or_else(|| {
                FerricError::General(format!(
                    "lmp2_direct: metric block ({sp},{sq}) missing for {what}"
                ))
            })?;
            let at = (dims_df[sp], dims_df[sq], loc[bx], loc[by] - p);
            copy_metric_block(&mut buf, d, blk, transposed, at, false);
        }
    }
    Ok(Array2::from_shape_vec((d, r).f(), buf).expect("d·r buffer"))
}

/// The child group `dsh`'s factor from its parent's: `Y` and `L_Σ`
/// (module doc). `dsh` must contain the parent's shells.
pub(super) fn extend_factor(
    ctx: &PairFitCtx<'_>,
    par: &NodeFactor,
    dsh: &[usize],
    what: &str,
) -> Result<Extension, FerricError> {
    let head: BTreeSet<usize> = par.shells.iter().copied().collect();
    let new_shells: Vec<usize> = dsh.iter().copied().filter(|s| !head.contains(s)).collect();
    if new_shells.len() + par.shells.len() != dsh.len() {
        return Err(FerricError::General(format!(
            "lmp2_direct: parent domain is not inside the domain of the {what} (construction bug)"
        )));
    }
    let order: Vec<usize> = par.shells.iter().chain(&new_shells).copied().collect();
    let c = gather_vdd_cols(
        &order,
        par.shells.len(),
        ctx.dims_df,
        ctx.metric_blocks,
        what,
    )?;
    let p = par.funcs.len();
    let mut c_s = Array2::<f64>::zeros((p, c.ncols()).f());
    c_s.assign(&c.slice(s![..p, ..]));
    let y = whiten(&par.l, c_s, what)?;
    let mut schur = Array2::<f64>::zeros((c.nrows() - p, c.ncols()).f());
    schur.assign(&c.slice(s![p.., ..]));
    drop(c);
    ferric_core::linalg::gemm(-1.0, &y.t(), &y, 1.0, &mut schur);
    let ls = chol_lower(schur, &format!("{what}, Schur complement"))?;
    Ok(Extension {
        new_funcs: shell_funcs(ctx.dfbs, &new_shells),
        new_shells,
        y,
        ls,
    })
}

/// The child's whitened occupieds over the parent's rows then the new ones
/// (module doc): occupieds the parent did not whiten are solved against
/// `L_S` (one batched solve), the others take the parent's `W_k` as their top
/// rows; then every bottom block is `L_Σ⁻¹ (A_k[R] − Yᵀ W_top)` in one GEMM
/// and one solve. Columns of each `W_k` are `want[k]`; `counts.n_trsm` counts
/// every occupied (each runs the bottom solve), `counts.solved_cols` the
/// columns solved against `L_S`.
pub(super) fn whiten_extended(
    ctx: &PairFitCtx<'_>,
    par: &NodeFactor,
    ext: &Extension,
    want: BTreeMap<usize, Vec<usize>>,
    n_pairs: usize,
    counts: &mut GroupCounts,
) -> Result<GroupWs, FerricError> {
    let t0 = Instant::now();
    let (p, r) = (par.funcs.len(), ext.new_funcs.len());
    let (solve, take): (Vec<_>, Vec<_>) = want
        .into_iter()
        .partition(|(k, _)| !par.ws.at.contains_key(k));
    let n_s: usize = solve.iter().map(|(_, c)| c.len()).sum();
    let n: usize = n_s + take.iter().map(|(_, c)| c.len()).sum::<usize>();
    counts.n_occ += solve.len() + take.len();
    counts.n_trsm += solve.len() + take.len();
    counts.n_from_parent += take.len();
    counts.solved_cols = n_s;
    let what = format!("a group of {n_pairs} pairs (extended)");
    let mut top = Array2::<f64>::zeros((p, n_s).f());
    let mut bot = Array2::<f64>::zeros((r, n).f());
    let mut at = HashMap::with_capacity(solve.len() + take.len());
    let mut off = 0usize;
    for (k, cols) in solve.into_iter().chain(take) {
        let w = cols.len();
        if off < n_s {
            gather_strip_into(
                ctx.strips,
                k,
                &par.funcs,
                Some(&cols),
                &what,
                top.slice_mut(s![.., off..off + w]),
            )?;
        }
        gather_strip_into(
            ctx.strips,
            k,
            &ext.new_funcs,
            Some(&cols),
            &what,
            bot.slice_mut(s![.., off..off + w]),
        )?;
        at.insert(k, (cols, WSrc::Solved(off)));
        off += w;
    }
    counts.t_rhs_gather = t0.elapsed().as_secs_f64();
    let mut solved = Array2::<f64>::zeros((p + r, n).f());
    if n_s > 0 {
        let top = whiten(&par.l, top, &what)?;
        solved.slice_mut(s![..p, ..n_s]).assign(&top);
    }
    for (k, (cols, src)) in &at {
        let WSrc::Solved(o) = *src else { continue };
        if o >= n_s {
            let w = par.ws.select(*k, cols);
            solved.slice_mut(s![..p, o..o + cols.len()]).assign(&w);
        }
    }
    ferric_core::linalg::gemm(-1.0, &ext.y.t(), &solved.slice(s![..p, ..]), 1.0, &mut bot);
    let bot = whiten(&ext.ls, bot, &what)?;
    solved.slice_mut(s![p.., ..]).assign(&bot);
    Ok(GroupWs { solved, at })
}

/// A child group fitted from its parent: [`extend_factor`], then
/// [`whiten_extended`]; with `keep`, the assembled factor for its children.
pub(super) fn factor_from_parent(
    ctx: &PairFitCtx<'_>,
    par: &NodeFactor,
    (dsh, pxs): (&[usize], &[usize]),
    want: BTreeMap<usize, Vec<usize>>,
    keep: bool,
    what: &str,
) -> Result<Factored, FerricError> {
    let mut clock = Instant::now();
    let ext = extend_factor(ctx, par, dsh, what)?;
    let t_chol = lap(&mut clock);
    let mut counts = GroupCounts {
        prefix_funcs: par.funcs.len(),
        ..GroupCounts::default()
    };
    let ws = whiten_extended(ctx, par, &ext, want, pxs.len(), &mut counts)?;
    counts.t = [0.0, t_chol, lap(&mut clock), 0.0];
    let d = par.funcs.len() + ext.new_funcs.len();
    counts.scratch_bytes += ws.bytes() + 8 * (d * d + 2 * d * ext.new_funcs.len());
    let node = keep.then(|| {
        let l = assemble_factor(par, &ext);
        let shells = par.shells.iter().chain(&ext.new_shells).copied().collect();
        let funcs = par.funcs.iter().chain(&ext.new_funcs).copied().collect();
        (shells, funcs, l)
    });
    Ok((ws, counts, node))
}

/// `L = [[L_S, 0], [Yᵀ, L_Σ]]` over the parent's functions then the new ones.
pub(super) fn assemble_factor(par: &NodeFactor, ext: &Extension) -> Array2<f64> {
    let (p, r) = (par.funcs.len(), ext.new_funcs.len());
    let mut l = Array2::<f64>::zeros((p + r, p + r).f());
    l.slice_mut(s![..p, ..p]).assign(&par.l);
    l.slice_mut(s![p.., ..p]).assign(&ext.y.t());
    l.slice_mut(s![p.., p..]).assign(&ext.ls);
    l
}

/// The parent/child structure of a rank's domain groups (indices into its
/// group list) and each group's whitening columns.
pub(super) struct GroupForest {
    pub(super) parent: Vec<Option<usize>>,
    pub(super) children: Vec<Vec<usize>>,
    /// Per group, per distinct occupied `k`: the sorted columns `W_k` is
    /// whitened over — the union of its pairs' candidate sets, widened by the
    /// columns of every child that takes `W_k` from it.
    pub(super) want: Vec<BTreeMap<usize, Vec<usize>>>,
    /// Bytes of the ancestors' retained [`NodeFactor`]s while a group is
    /// fitted (0 for a root).
    pub(super) anc_bytes: Vec<usize>,
    /// Groups that had a parent but were made roots because the ancestor
    /// chain did not fit the cache budget.
    pub(super) n_cut: usize,
}

impl GroupForest {
    /// Every group a root (the per-group factorisation; the oracle).
    pub(super) fn roots_only(
        group_list: &[(Vec<usize>, Vec<usize>)],
        unique: &[(usize, usize)],
        pair_cands: &[Vec<usize>],
        dressed: Option<usize>,
    ) -> Self {
        let g = group_list.len();
        Self {
            parent: vec![None; g],
            children: vec![Vec::new(); g],
            want: cand_unions(group_list, unique, pair_cands, dressed),
            anc_bytes: vec![0; g],
            n_cut: 0,
        }
    }

    /// Roots in the order to dispatch them: largest estimated subtree flops
    /// first (so the longest trees start first), ties by index.
    pub(super) fn roots_by_cost(&self, dfuncs: &[usize]) -> Vec<usize> {
        let mut cost = vec![0.0f64; self.parent.len()];
        for (x, c) in cost.iter_mut().enumerate() {
            let d = dfuncs[x] as f64;
            let n: usize = self.want[x].values().map(Vec::len).sum();
            *c = d * d * (d / 3.0 + n as f64);
        }
        let mut tree = vec![0.0f64; self.parent.len()];
        for x in 0..self.parent.len() {
            tree[self.root_of(x)] += cost[x];
        }
        let mut roots: Vec<usize> = (0..self.parent.len())
            .filter(|&x| self.parent[x].is_none())
            .collect();
        roots.sort_by(|&a, &b| tree[b].total_cmp(&tree[a]).then(a.cmp(&b)));
        roots
    }

    pub(super) fn root_of(&self, mut x: usize) -> usize {
        while let Some(p) = self.parent[x] {
            x = p;
        }
        x
    }

    /// Groups in DFS order from `root` (parents before children).
    pub(super) fn subtree(&self, root: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack = vec![root];
        while let Some(x) = stack.pop() {
            out.push(x);
            stack.extend(self.children[x].iter().rev());
        }
        out
    }
}

/// Each group's distinct occupieds (with `dressed`, their dressed copies too:
/// [`group_cand_unions`]) → the union of its pairs' candidate sets.
pub(super) fn cand_unions(
    group_list: &[(Vec<usize>, Vec<usize>)],
    unique: &[(usize, usize)],
    pair_cands: &[Vec<usize>],
    dressed: Option<usize>,
) -> Vec<BTreeMap<usize, Vec<usize>>> {
    group_list
        .iter()
        .map(|(_, pxs)| {
            group_cand_unions(pxs, unique, pair_cands, dressed)
                .into_iter()
                .map(|(k, c)| (k, c.into_iter().collect()))
                .collect()
        })
        .collect()
}

/// Bytes a fitted group retains for its children: its factor and whitened
/// occupieds, `8·(d² + d·Σ_k |want_k|)`.
fn retained_bytes(d: usize, want: &BTreeMap<usize, Vec<usize>>) -> usize {
    let n: usize = want.values().map(Vec::len).sum();
    8 * d * (d + n)
}

/// What [`build_forest`] reads besides the groups.
pub(super) struct ForestInput<'a> {
    pub(super) unique: &'a [(usize, usize)],
    pub(super) pair_cands: &'a [Vec<usize>],
    /// [`PairFitCtx::dressed`].
    pub(super) dressed: Option<usize>,
    /// Aux functions per group domain.
    pub(super) dfuncs: &'a [usize],
    pub(super) nsh: usize,
    /// Per group: may be a parent (it is fitted: not every pair proved
    /// empty, and its whitened strips cover any columns a child asks for).
    pub(super) can_parent: &'a [bool],
    /// Per group: may take a parent.
    pub(super) can_child: &'a [bool],
    /// Ancestor bytes a group may wait on (the cache budget).
    pub(super) cache_budget: usize,
}

/// Each group's parent: the largest (most functions; ties: higher index)
/// eligible group whose domain is a strict subset of its own; then the
/// columns (children's columns folded into their parents') and the cache
/// budget cut (a group whose ancestors would retain more than the budget is
/// made a root). Deterministic: no thread count is read.
pub(super) fn build_forest(
    group_list: &[(Vec<usize>, Vec<usize>)],
    inp: &ForestInput<'_>,
) -> GroupForest {
    let g = group_list.len();
    let words = inp.nsh.div_ceil(64);
    let bits: Vec<Vec<u64>> = group_list
        .iter()
        .map(|(dsh, _)| {
            let mut b = vec![0u64; words];
            for &sh in dsh {
                b[sh / 64] |= 1 << (sh % 64);
            }
            b
        })
        .collect();
    let subset = |a: usize, b: usize| bits[a].iter().zip(&bits[b]).all(|(x, y)| x & !y == 0);
    let mut by_size: Vec<usize> = (0..g).collect();
    by_size.sort_by_key(|&x| (inp.dfuncs[x], x));
    let mut parent = vec![None; g];
    for (pos, &x) in by_size.iter().enumerate() {
        if !inp.can_child[x] {
            continue;
        }
        parent[x] = by_size[..pos]
            .iter()
            .rev()
            .copied()
            .filter(|&y| inp.dfuncs[y] < inp.dfuncs[x])
            .find(|&y| inp.can_parent[y] && subset(y, x));
    }
    let base = cand_unions(group_list, inp.unique, inp.pair_cands, inp.dressed);
    split_trees(&mut parent, &base, inp.dfuncs, &by_size);
    let mut want = fold_columns(&base, &parent, &by_size);
    // the cut: parents before children (ascending size)
    let mut anc = vec![0usize; g];
    let mut n_cut = 0usize;
    for &x in &by_size {
        if let Some(p) = parent[x] {
            let a = anc[p] + retained_bytes(inp.dfuncs[p], &want[p]);
            if a > inp.cache_budget {
                parent[x] = None;
                n_cut += 1;
            } else {
                anc[x] = a;
            }
        }
    }
    if n_cut > 0 {
        // a cut link no longer widens its former parent's columns; widths
        // only shrink, so the retained bytes stay within the budget
        want = fold_columns(&base, &parent, &by_size);
    }
    let mut children = vec![Vec::new(); g];
    for x in 0..g {
        if let Some(p) = parent[x] {
            children[p].push(x);
        }
    }
    GroupForest {
        parent,
        children,
        want,
        anc_bytes: anc,
        n_cut,
    }
}

/// Trees at least this many to a forest: a tree runs as one serial task, so
/// one tree must not hold more than about `1/FOREST_MIN_TREES` of the work. A
/// constant, never the thread count, so the forest (and every block) is the
/// same on any machine. Measured on the C20/C32 domain dumps (flop model,
/// 6 workers): C20's 13 natural trees schedule at 1.44x the ideal makespan,
/// 33 trees at 1.04x for +4.6% flops; C32 (25 trees) gains nothing and
/// loses 0.3%.
const FOREST_MIN_TREES: f64 = 24.0;

/// No tree is split below this estimated cost (flop units of
/// [`split_trees`], ~0.5 s of one core): a small system keeps its reuse.
const FOREST_MIN_SPLIT_COST: f64 = 2e10;

/// Cut child links until no tree's estimated cost (`d²·(d/3 + Σ_k|C_k|)` per
/// group, its from-scratch cost) exceeds `1/FOREST_MIN_TREES` of the total:
/// children first (descending size), each group dropping its most expensive
/// subtrees first. A cut child becomes a root (factored from scratch).
fn split_trees(
    parent: &mut [Option<usize>],
    base: &[BTreeMap<usize, Vec<usize>>],
    dfuncs: &[usize],
    by_size: &[usize],
) {
    let est: Vec<f64> = (0..parent.len())
        .map(|x| {
            let d = dfuncs[x] as f64;
            let n: usize = base[x].values().map(Vec::len).sum();
            d * d * (d / 3.0 + n as f64)
        })
        .collect();
    let cap = (est.iter().sum::<f64>() / FOREST_MIN_TREES).max(FOREST_MIN_SPLIT_COST);
    let mut children = vec![Vec::new(); parent.len()];
    for (x, p) in parent.iter().enumerate() {
        if let Some(p) = p {
            children[*p].push(x);
        }
    }
    let mut sub = est.clone();
    for &x in by_size.iter().rev() {
        let mut kids = std::mem::take(&mut children[x]);
        kids.sort_by(|&a, &b| sub[b].total_cmp(&sub[a]).then(a.cmp(&b)));
        let mut total = est[x] + kids.iter().map(|&c| sub[c]).sum::<f64>();
        for &c in &kids {
            if total <= cap {
                break;
            }
            parent[c] = None;
            total -= sub[c];
        }
        sub[x] = total;
    }
}

/// Columns per group: its own candidate unions, widened (children first:
/// descending size) by each child's columns for the occupieds both whiten.
fn fold_columns(
    base: &[BTreeMap<usize, Vec<usize>>],
    parent: &[Option<usize>],
    by_size: &[usize],
) -> Vec<BTreeMap<usize, Vec<usize>>> {
    let mut want = base.to_vec();
    for &x in by_size.iter().rev() {
        let Some(p) = parent[x] else { continue };
        let child = std::mem::take(&mut want[x]);
        for (k, cols) in &child {
            if let Some(pc) = want[p].get_mut(k) {
                *pc = sorted_union([pc.iter().copied(), cols.iter().copied()]);
            }
        }
        want[x] = child;
    }
    want
}

/// The stage-5 forest of this rank's groups: under the production path, each
/// group fitted from its parent where one exists ([`build_forest`]); the test
/// oracles and mutants keep every group a root. The cache budget (what the
/// ancestors of one group may retain) is [`DirectConfig::scratch_budget_bytes`],
/// capped under a memory gate; over it a group is factored from scratch,
/// with a warning (the same blocks to rounding).
pub(super) fn stage5_forest(
    ctx: &PairFitCtx<'_>,
    group_list: &[(Vec<usize>, Vec<usize>)],
    (path, dcfg): (FitPath, &DirectConfig),
    (gate, base_bytes): (Option<SolveGate>, usize),
    est: &DirectMemoryEstimate,
) -> GroupForest {
    if path != FitPath::Cholesky {
        return GroupForest::roots_only(group_list, ctx.unique, ctx.pair_cands, ctx.dressed);
    }
    let dfuncs: Vec<usize> = group_list
        .iter()
        .map(|(dsh, _)| dsh.iter().map(|&sh| ctx.dims_df[sh]).sum())
        .collect();
    // a group that takes the κ screen's own-domain W (domain exactly D_k)
    // stays a root and parents nothing: that W covers only its own columns
    let own_reuse: Vec<bool> = group_list
        .iter()
        .map(|(dsh, pxs)| {
            ctx.own_w.is_some_and(|own| {
                pxs.iter().any(|&px| {
                    let (i, j) = ctx.unique[px];
                    [i, j]
                        .iter()
                        .any(|&k| own[k].is_some() && ctx.aux_dom[k] == *dsh)
                })
            })
        })
        .collect();
    // Independent of the pair skip, so the skip never changes a block: a
    // group whose pairs are all proved empty is still factored when it has
    // children ([`run_stage5`]).
    let can_parent: Vec<bool> = own_reuse.iter().map(|&o| !o).collect();
    let can_child = can_parent.clone();
    // What one group's ancestors may retain: the scratch budget, and under a
    // memory gate half of what the budget leaves beside the resident set
    // (the rest for the pair blocks and the group scratch). When the
    // pre-flight is exact the pair blocks are known, so it is what a run of
    // one group at a time leaves, less the up to three more group scratches a
    // fit from a parent's factor takes ([`group_scratch_bound`]).
    let cache_budget = match gate {
        Some(g) if est.exact => {
            let held = est.fits_peak() + 3 * est.group_scratch_bytes;
            dcfg.scratch_budget_bytes
                .min(g.budget_bytes.saturating_sub(held))
        }
        Some(g) => dcfg
            .scratch_budget_bytes
            .min(g.budget_bytes.saturating_sub(base_bytes) / 2),
        None => dcfg.scratch_budget_bytes,
    };
    let forest = build_forest(
        group_list,
        &ForestInput {
            unique: ctx.unique,
            pair_cands: ctx.pair_cands,
            dressed: ctx.dressed,
            dfuncs: &dfuncs,
            nsh: ctx.dfbs.nshells(),
            can_parent: &can_parent,
            can_child: &can_child,
            cache_budget,
        },
    );
    #[cfg(test)]
    LAST_FOREST.with(|c| c.set((forest.parent.iter().flatten().count(), forest.n_cut)));
    if forest.n_cut > 0 {
        let kept = forest.parent.iter().flatten().count();
        ferric_core::memory::warn_width_collapsed(
            "LMP2 stage-5 factor cache",
            kept,
            kept + forest.n_cut,
            cache_budget,
            "domain groups whose parent's factor the scratch budget cannot hold were \
             factored from scratch (same blocks to rounding, more flops)",
        );
    }
    forest
}

#[cfg(test)]
thread_local! {
    /// The last production forest built on this thread: (groups with a
    /// parent, groups cut by the cache budget). For the inertness check.
    pub(super) static LAST_FOREST: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

/// What [`run_stage5`] schedules.
pub(super) struct Stage5Plan<'a> {
    pub(super) group_list: &'a [(Vec<usize>, Vec<usize>)],
    pub(super) forest: &'a GroupForest,
    pub(super) path: FitPath,
    /// Whiten one pair at a time ([`fit_group_by_pair`]); every group is a root.
    pub(super) by_pair: bool,
    pub(super) virt_dom: &'a [Vec<usize>],
    /// [`gate_squares`] of the run.
    pub(super) squares: usize,
    pub(super) gate: Option<SolveGate>,
    pub(super) base_bytes: usize,
    /// [`BlockCharge::over`].
    pub(super) over: Option<(usize, &'a str)>,
    pub(super) est: DirectMemoryEstimate,
}

/// [`run_stage5`]'s schedule counters.
pub(super) struct Stage5Sched {
    pub(super) scratch_bound: usize,
    pub(super) concurrent: usize,
    pub(super) n_waves: usize,
    pub(super) in_flight_peak: usize,
    /// Groups whitened one pair at a time.
    pub(super) n_by_pair: usize,
    /// The refusal of the memory gate ([`BlockCharge`]).
    pub(super) tripped: Option<(String, bool)>,
}

/// The trees of a forest, largest first, with the bounds the waves are sized by.
struct TreeList {
    roots: Vec<usize>,
    /// The groups of each tree.
    trees: Vec<Vec<usize>>,
    /// Per tree: its largest (retained ancestors + group scratch).
    scratch: Vec<usize>,
    /// Per tree: the bound of its pair blocks.
    blocks: Vec<usize>,
}

/// The fitted groups by tree, and how the trees were scheduled.
struct Waves {
    results: Vec<Vec<(usize, GroupResult)>>,
    concurrent: usize,
    n_waves: usize,
    /// The largest scratch bound of a tree, as it was fitted.
    scratch: usize,
    /// A wave stopped at the budget, not at the end of the list.
    limited: bool,
}

/// One run of [`run_stage5`]: what it fits, the memory gate and the groups in
/// flight.
struct Stage5Run<'a> {
    ctx: &'a PairFitCtx<'a>,
    plan: &'a Stage5Plan<'a>,
    workers: usize,
    charge: Option<BlockCharge<'a>>,
    in_flight: AtomicUsize,
    in_flight_peak: AtomicUsize,
    trace_groups: bool,
}

impl Stage5Run<'_> {
    /// Scratch bound of group `x` whitened one pair at a time.
    fn pair_scratch(&self, x: usize) -> usize {
        let (ctx, (dsh, pxs)) = (self.ctx, &self.plan.group_list[x]);
        by_pair_scratch_bound(
            ctx.dfbs,
            (dsh.as_slice(), pxs.as_slice()),
            ctx.unique,
            ctx.pair_cands,
            (self.plan.squares, ctx.dressed.is_some()),
        )
    }

    /// Scratch bound of group `x` fitted as the plan says.
    fn group_scratch(&self, x: usize) -> usize {
        if self.plan.by_pair {
            return self.pair_scratch(x);
        }
        let (ctx, forest) = (self.ctx, self.plan.forest);
        let (dsh, pxs) = &self.plan.group_list[x];
        group_scratch_bound(
            ctx.dfbs,
            (dsh.as_slice(), pxs.as_slice()),
            &forest.want[x],
            ctx.pair_cands,
            self.plan.squares,
            forest.parent[x].is_some(),
        )
    }

    fn tree_list(&self) -> TreeList {
        let (ctx, forest, group_list) = (self.ctx, self.plan.forest, self.plan.group_list);
        let dfuncs: Vec<usize> = group_list
            .iter()
            .map(|(dsh, _)| dsh.iter().map(|&sh| ctx.dims_df[sh]).sum())
            .collect();
        let roots = forest.roots_by_cost(&dfuncs);
        let trees: Vec<Vec<usize>> = roots.iter().map(|&r| forest.subtree(r)).collect();
        let held = |&x: &usize| forest.anc_bytes[x] + self.group_scratch(x);
        let built = |&x: &usize| group_block_bound(ctx, &group_list[x].1);
        TreeList {
            scratch: trees
                .iter()
                .map(|t| t.iter().map(held).max().unwrap_or(0))
                .collect(),
            blocks: trees.iter().map(|t| t.iter().map(built).sum()).collect(),
            roots,
            trees,
        }
    }

    /// Fit group `x`, from the factor of its `parent` if it has one, and charge
    /// its blocks. Returns its own factor when a child needs it. After the memory
    /// gate tripped nothing is fitted.
    fn fit_group(
        &self,
        x: usize,
        parent: Option<&NodeFactor>,
        by_pair: bool,
    ) -> (GroupResult, Option<NodeFactor>) {
        let (ctx, forest) = (self.ctx, self.plan.forest);
        let (dsh, pxs) = &self.plan.group_list[x];
        if self.charge.as_ref().is_some_and(BlockCharge::is_tripped) {
            return (Ok((Vec::new(), GroupCounts::default())), None);
        }
        let keep = !by_pair && !forest.children[x].is_empty();
        if !keep && ctx.skip.is_some_and(|sk| pxs.iter().all(|&px| sk[px])) {
            // every pair proved empty and no child needs the factor: no
            // Cholesky, no whitening, no fit
            let out = pxs.iter().map(|&px| (px, Vec::new())).collect();
            let counts = GroupCounts {
                skipped: true,
                ..GroupCounts::default()
            };
            return (Ok((out, counts)), None);
        }
        let now = self.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
        self.in_flight_peak.fetch_max(now, Ordering::Relaxed);
        let want = forest.want[x].clone();
        let out = match self.plan.path {
            #[cfg(test)]
            FitPath::InverseOracle => {
                inverse_oracle::fit_domain_group_inverse_oracle(ctx, dsh, pxs)
                    .map(|s| (s, GroupCounts::default(), None))
            }
            _ if by_pair => fit_group_by_pair(ctx, (dsh.as_slice(), pxs.as_slice()))
                .map(|(s, counts)| (s, counts, None)),
            _ => fit_domain_group(ctx, (dsh.as_slice(), pxs.as_slice()), want, parent, keep),
        };
        self.in_flight.fetch_sub(1, Ordering::Relaxed);
        let (slot, counts, node) = match out {
            Ok(o) => o,
            Err(e) => return (Err(e), None),
        };
        if self.trace_groups {
            trace_group(ctx, self.plan.virt_dom, dsh, pxs, &counts);
        }
        if let Some(c) = &self.charge {
            c.charge(&slot);
        }
        (Ok((slot, counts)), node)
    }

    /// Fit the trees of `roots`, in dispatch order, pulled one at a time by
    /// `workers` loops: largest first really runs first (a par_iter over the list
    /// would hand its tail, the small trees, to the first thieves). The schedule
    /// never changes a block.
    fn pull(&self, roots: &[usize]) -> Vec<Vec<(usize, GroupResult)>> {
        use rayon::prelude::*;
        let next = AtomicUsize::new(0);
        let run_tree = |root: usize| {
            let mut out = Vec::new();
            let fit = |x, p: Option<&NodeFactor>| self.fit_group(x, p, self.plan.by_pair);
            visit(root, None, &self.plan.forest.children, &fit, &mut out);
            out
        };
        (0..self.workers.min(roots.len()))
            .into_par_iter()
            .flat_map_iter(|_| {
                std::iter::from_fn(|| {
                    let t = next.fetch_add(1, Ordering::Relaxed);
                    roots.get(t).map(|&r| run_tree(r))
                })
                .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Whether tree `t` is whitened a pair at a time in the `avail` bytes left.
    /// The dressed occupieds double a group's strips. A tree that may not fit with
    /// them takes less scratch this way than its plain strips take. A tree that
    /// shares a wave fits by its bounds, so the choice does not depend on the
    /// threads.
    fn too_wide(&self, list: &TreeList, t: usize, avail: usize) -> bool {
        let bound = list.scratch[t] + list.blocks[t];
        self.ctx.dressed.is_some()
            && !self.plan.by_pair
            && self.plan.path.triangular()
            && bound > avail
    }

    /// The largest [`Self::pair_scratch`] of the groups of `tree`.
    fn tree_pair_scratch(&self, tree: &[usize]) -> usize {
        let of = tree.iter().map(|&x| self.pair_scratch(x));
        of.max().unwrap_or(0)
    }

    /// Fit the groups of `tree`, one after the other, a pair at a time.
    fn tree_by_pair(&self, tree: &[usize], c: &BlockCharge) -> Vec<(usize, GroupResult)> {
        c.scratch
            .store(self.tree_pair_scratch(tree), Ordering::Relaxed);
        tree.iter()
            .map(|&x| (x, self.fit_group(x, None, true).0))
            .collect()
    }

    /// Fit the trees in waves sized against what the gate `c` has left.
    fn in_waves(&self, list: &TreeList, c: &BlockCharge) -> Waves {
        let n = list.roots.len();
        let mut done = Waves {
            results: Vec::with_capacity(n),
            concurrent: 0,
            n_waves: 0,
            scratch: 0,
            limited: false,
        };
        let mut start = 0;
        while start < n && !c.is_tripped() {
            let held = c.base_bytes + c.ragged.load(Ordering::Relaxed);
            let avail = c.budget_bytes.saturating_sub(held);
            done.n_waves += 1;
            if self.too_wide(list, start, avail) {
                done.results.push(self.tree_by_pair(&list.trees[start], c));
                done.concurrent = done.concurrent.max(1);
                done.scratch = done.scratch.max(self.tree_pair_scratch(&list.trees[start]));
                start += 1;
                continue;
            }
            let wave = plan_group_wave(start, &list.scratch, &list.blocks, self.workers, avail);
            done.concurrent = done.concurrent.max((wave.end - start).min(self.workers));
            done.limited |= wave.budget_limited;
            let widest = list.scratch[start..wave.end].iter().copied().max();
            done.scratch = done.scratch.max(widest.unwrap_or(0));
            c.scratch.store(wave.scratch, Ordering::Relaxed);
            done.results.extend(self.pull(&list.roots[start..wave.end]));
            start = wave.end;
        }
        done
    }

    /// The results in group order and the counters of the schedule. Warns when the
    /// budget let only one tree run at a time.
    fn report(self, done: Waves) -> (Vec<GroupResult>, Stage5Sched) {
        if let Some(c) = &self.charge {
            if done.limited && done.concurrent == 1 && self.workers > 1 {
                ferric_core::memory::warn_width_collapsed(
                    "LMP2 pair-fit groups",
                    1,
                    self.workers,
                    c.budget_bytes.saturating_sub(c.base_bytes),
                    "stage-5 domain-group trees ran one at a time beside the pair blocks (same \
                     blocks, serial)",
                );
            }
        }
        let mut flat: Vec<(usize, GroupResult)> = done.results.into_iter().flatten().collect();
        flat.sort_by_key(|(x, _)| *x);
        let fitted_by_pair = |r: &&(usize, GroupResult)| matches!(&r.1, Ok((_, c)) if c.by_pair);
        let sched = Stage5Sched {
            scratch_bound: done.scratch,
            concurrent: done.concurrent,
            n_waves: done.n_waves,
            in_flight_peak: self.in_flight_peak.into_inner(),
            n_by_pair: flat.iter().filter(fitted_by_pair).count(),
            tripped: self
                .charge
                .and_then(|c| c.tripped.into_inner().ok().flatten()),
        };
        (flat.into_iter().map(|(_, r)| r).collect(), sched)
    }
}

/// Fit every group of the forest: one task per tree (roots dispatched
/// largest first), each walking its tree parents-first and dropping a
/// group's retained factor once its children are done. Trees run in waves
/// sized against what the budget leaves beside the resident set and the
/// blocks built so far, charging each tree its blocks' bound and, as
/// scratch, its largest (retained ancestors + group scratch). A tree's
/// groups are fitted from the same parents whatever the schedule, so the
/// blocks do not depend on it. Returns the per-group results in group order.
pub(super) fn run_stage5(
    ctx: &PairFitCtx<'_>,
    plan: Stage5Plan<'_>,
) -> (Vec<GroupResult>, Stage5Sched) {
    let run = Stage5Run {
        ctx,
        plan: &plan,
        workers: rayon::current_num_threads().max(1),
        charge: plan.gate.map(|g| BlockCharge {
            budget_bytes: g.budget_bytes,
            base_bytes: plan.base_bytes,
            over: plan.over,
            est: plan.est,
            scratch: AtomicUsize::new(0),
            ragged: AtomicUsize::new(0),
            vectors: AtomicUsize::new(0),
            tripped: Mutex::new(None),
        }),
        in_flight: AtomicUsize::new(0),
        in_flight_peak: AtomicUsize::new(0),
        trace_groups: std::env::var_os(GROUP_TRACE_ENV).is_some_and(|v| !v.is_empty()),
    };
    if run.trace_groups {
        trace_forest(ctx, plan.forest);
    }
    let list = run.tree_list();
    let done = match &run.charge {
        None => Waves {
            results: run.pull(&list.roots),
            concurrent: run.workers,
            n_waves: 1,
            scratch: list.scratch.iter().copied().max().unwrap_or(0),
            limited: false,
        },
        Some(c) => run.in_waves(&list, c),
    };
    run.report(done)
}

/// Fit `x` (from `parent`), then its children from its retained factor,
/// which is dropped when they are done. A group that returns no factor (an
/// error, or the budget gate tripped) leaves its subtree unfitted: the error
/// or the trip is reported for the whole stage.
fn visit<F>(
    x: usize,
    parent: Option<&NodeFactor>,
    children: &[Vec<usize>],
    run: &F,
    out: &mut Vec<(usize, GroupResult)>,
) where
    F: Fn(usize, Option<&NodeFactor>) -> (GroupResult, Option<NodeFactor>),
{
    let (r, node) = run(x, parent);
    out.push((x, r));
    if let Some(node) = node {
        for &c in &children[x] {
            visit(c, Some(&node), children, run, out);
        }
    }
}

/// With [`GROUP_TRACE_ENV`]: one `[lmp2-forest]` summary line, and with
/// [`DOMAIN_DUMP_ENV`] the aux shell sizes and every occupied's D_i.
fn trace_forest(ctx: &PairFitCtx<'_>, forest: &GroupForest) {
    let n = forest.parent.len();
    let ext = forest.parent.iter().flatten().count();
    let depth = (0..n)
        .map(|mut x| {
            let mut d = 0;
            while let Some(p) = forest.parent[x] {
                x = p;
                d += 1;
            }
            d
        })
        .max()
        .unwrap_or(0);
    eprintln!(
        "[lmp2-forest] groups={n} extended={ext} roots={} cut={} depth_max={depth} \
         anc_bytes_max={}",
        n - ext,
        forest.n_cut,
        forest.anc_bytes.iter().copied().max().unwrap_or(0)
    );
    if std::env::var_os(DOMAIN_DUMP_ENV).is_some_and(|v| !v.is_empty()) {
        let dims: Vec<String> = ctx.dims_df.iter().map(usize::to_string).collect();
        eprintln!("[lmp2-dims] {}", dims.join(","));
        for (i, dom) in ctx.aux_dom.iter().enumerate() {
            let sh: Vec<String> = dom.iter().map(usize::to_string).collect();
            eprintln!("[lmp2-dom] {i} {}", sh.join(","));
        }
    }
}
