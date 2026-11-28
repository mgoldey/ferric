//! Stage 3 under a rank stripe with DISJOINT strip ownership
//! ([`Eri3Pass::AuxMajor`](super::Eri3Pass::AuxMajor)).
//!
//! Without this every rank built the strips its own pair groups read from
//! aux-shell tasks over its own partners; partner sets span the chain, so the
//! ranks re-evaluated the same shell triples (summed 1.94x / 2.89x / 5.57x
//! the serial count at 2 / 3 / 6 ranks on C20 / 6-31G, eps 1e-4).
//!
//! Here the aux-shell tasks are the ones of the serial build (every occupied
//! of every rank, so the same slab axes and the same bits), and each task
//! has exactly one owner: a contiguous run of aux shells per rank, balanced
//! on the task's slab size with
//! [`contiguous_cost_split`](crate::mpi_rimp2::contiguous_cost_split), a pure
//! function, so every rank knows every owner without talking. The owner
//! writes a task's rows into PARTIAL strips (the occupied's serial strip
//! restricted to the owner's aux shells). One ragged all-to-all per round
//! then sends rank `r`, for each occupied `i` its pairs read, the rows of
//! `i`'s strip on `r`'s own aux set and `r`'s own columns. The message needs
//! no header: for sender `s` and receiver `r`, occupied `i` ascending, aux
//! shell `sp` in `owned(s) ∩ aux_ext_r[i]` ascending, an
//! `(n_sp × |virt_ext_r[i]|)` row-major block. A receiver's strip has the
//! shape it had before and the serial strip's values: entries are copied,
//! never recomputed, so every (shell triple) is evaluated once over the job.
//!
//! Rounds: contiguous occupied ranges whose largest per-rank send and
//! receive stay within about an eighth of the largest total (and within the
//! stage-3 scratch budget and MPI's int count); every rank computes the same
//! rounds from the same maps, and they check it before the first exchange.
//! A round's partial strips are dropped once packed and its held strips are
//! allocated only then, so the two sets never coexist in full.
//!
//! Prototype: `scripts/prototypes/mpi_lmp2_strip_owner_proto.py` (fake ranks:
//! each piece built once, tasks == serial, strips bit-identical; at C20 at
//! most ~75 MiB received per rank against 3.3M / 6.5M / 15.8M shell triples
//! saved at 2 / 3 / 6 ranks).

use std::sync::Mutex;
use std::time::Instant;

use ferric_core::error::FerricError;

use super::{
    attach_strips, aux_own_coeffs, aux_shell_occupieds, aux_tasks, run_aux_tasks, shell_funcs,
    sorted_union, BatchCtx, BatchOut, DirectStats, RankStripe, Strip,
};

/// Per rank, per occupied: the extended aux shells and virtuals of that
/// rank's partners (empty for an occupied the rank never fits).
type ExtSets = (Vec<Vec<usize>>, Vec<Vec<usize>>);

fn extended(
    partners: &[Vec<usize>],
    (aux_dom, virt_dom): (&[Vec<usize>], &[Vec<usize>]),
) -> ExtSets {
    let aux = partners
        .iter()
        .map(|p| sorted_union(p.iter().map(|&j| aux_dom[j].iter().copied())))
        .collect();
    let vir = partners
        .iter()
        .map(|p| sorted_union(p.iter().map(|&j| virt_dom[j].iter().copied())))
        .collect();
    (aux, vir)
}

/// Contiguous `[i0, i1)` occupied ranges whose largest per-rank send and
/// receive (f64 elements) stay within `cap` (a single occupied may exceed it
/// and then goes alone). `elems[i][s][r]` = what `s` sends `r` for `i`.
pub(super) fn exchange_rounds(elems: &[Vec<Vec<usize>>], cap: usize) -> Vec<(usize, usize)> {
    let no = elems.len();
    let size = elems.first().map_or(0, |e| e.len());
    let mut rounds = Vec::new();
    let (mut lo, mut send, mut recv) = (0, vec![0usize; size], vec![0usize; size]);
    for (i, m) in elems.iter().enumerate() {
        let over = (0..size).any(|s| send[s] + m[s].iter().sum::<usize>() > cap)
            || (0..size).any(|r| recv[r] + (0..size).map(|s| m[s][r]).sum::<usize>() > cap);
        if over && lo < i {
            rounds.push((lo, i));
            lo = i;
            send.iter_mut().for_each(|x| *x = 0);
            recv.iter_mut().for_each(|x| *x = 0);
        }
        for s in 0..size {
            for r in 0..size {
                send[s] += m[s][r];
                recv[r] += m[s][r];
            }
        }
    }
    if lo < no || no == 0 {
        rounds.push((lo, no));
    }
    rounds
}

/// Round size (f64 elements): an eighth of the largest per-rank send or
/// receive, so the transport buffers stay a fraction of the strips a rank
/// holds, within the stage-3 scratch budget and MPI's int count. A pure
/// function of maps every rank shares, so every rank gets the same rounds.
fn round_cap(elems: &[Vec<Vec<usize>>], budget_bytes: usize) -> usize {
    let size = elems.first().map_or(0, |e| e.len());
    let mut most = 0usize;
    for x in 0..size {
        let send: usize = elems.iter().map(|m| m[x].iter().sum::<usize>()).sum();
        let recv: usize = elems
            .iter()
            .map(|m| (0..size).map(|s| m[s][x]).sum::<usize>())
            .sum();
        most = most.max(send).max(recv);
    }
    let hard = (budget_bytes / 16).clamp(1, (i32::MAX as usize) / 2);
    most.div_ceil(EXCHANGE_ROUNDS).clamp(1, hard)
}

/// Target number of exchange rounds (see [`round_cap`]).
const EXCHANGE_ROUNDS: usize = 8;

/// Stage 3 with one owner per aux-shell task (module doc). Returns this
/// rank's strips (its own partners' shape) as [`BatchOut`]s carrying the
/// owned tasks' counters, so the summed counters over ranks are the serial
/// ones.
pub(super) fn owned_aux_major_pass(
    ctx: &BatchCtx<'_>,
    stripe: &RankStripe,
    doms: (&[Vec<usize>], &[Vec<usize>]),
    budget_bytes: usize,
    stats: &mut DirectStats,
) -> Result<Vec<BatchOut>, FerricError> {
    let pctx = stripe.ctx;
    let (me, size) = (pctx.rank, pctx.size);
    let no = ctx.spaces.no;
    let (naux, nv) = (ctx.dfbs.nbasis(), ctx.spaces.nv);
    let (dims_df, offs_df) = (ctx.dfbs.shell_dims(), ctx.dfbs.shell_offsets());

    // The serial build's maps: every rank's partners together.
    let all_partners: Vec<Vec<usize>> = (0..no)
        .map(|i| sorted_union(stripe.partners_all.iter().map(|p| p[i].iter().copied())))
        .collect();
    let (g_aux, g_vir) = extended(&all_partners, doms);
    let gctx = BatchCtx {
        aux_ext: &g_aux,
        virt_ext: &g_vir,
        ..*ctx
    };
    let local: Vec<ExtSets> = stripe
        .partners_all
        .iter()
        .map(|p| extended(p, doms))
        .collect();

    // Task ownership: contiguous aux shells by slab size.
    let own = aux_own_coeffs(&gctx, stats);
    let occs = aux_shell_occupieds(&gctx);
    let tasks = aux_tasks(&gctx, &own, &occs);
    let cost: Vec<f64> = tasks
        .iter()
        .map(|(sp, _, ax)| (dims_df[*sp] * ax.nsf * ax.nnf) as f64)
        .collect();
    let cuts = crate::mpi_rimp2::contiguous_cost_split(&cost, size);
    let shells_of: Vec<Vec<usize>> = (0..size)
        .map(|r| tasks[cuts[r]..cuts[r + 1]].iter().map(|t| t.0).collect())
        .collect();
    let mut owns_shell = vec![false; ctx.dfbs.nshells()];
    for &sp in &shells_of[me] {
        owns_shell[sp] = true;
    }

    // Partial strips: the serial strip on this rank's shells only.
    let partial: Vec<Mutex<Strip>> = (0..no)
        .map(|i| {
            let mine: Vec<usize> = g_aux[i]
                .iter()
                .copied()
                .filter(|&sp| owns_shell[sp])
                .collect();
            if mine.is_empty() {
                Strip::absent()
            } else {
                Strip::zeros(shell_funcs(ctx.dfbs, &mine), g_vir[i].clone(), naux, nv)
            }
        })
        .map(Mutex::new)
        .collect();
    let mut out = run_aux_tasks(
        &gctx,
        &own,
        &partial,
        &tasks[cuts[me]..cuts[me + 1]],
        budget_bytes,
        stats,
    );
    drop(tasks);
    drop(own);
    let mut partial: Vec<Strip> = partial
        .into_iter()
        .map(|m| m.into_inner().expect("strip lock"))
        .collect();

    // What each rank sends each rank, per occupied (the same on every rank).
    let in_set = |set: &[usize], sp: usize| set.binary_search(&sp).is_ok();
    let elems: Vec<Vec<Vec<usize>>> = (0..no)
        .map(|i| {
            (0..size)
                .map(|s| {
                    (0..size)
                        .map(|r| {
                            let (aux_r, vir_r) = (&local[r].0[i], &local[r].1[i]);
                            shells_of[s]
                                .iter()
                                .filter(|&&sp| in_set(aux_r, sp))
                                .map(|&sp| dims_df[sp] * vir_r.len())
                                .sum()
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let rounds = exchange_rounds(&elems, round_cap(&elems, budget_bytes));
    let (hi, lo) = pctx.all_reduce_extremes(rounds.len() as f64);
    if hi != lo {
        return Err(FerricError::General(format!(
            "lmp2_direct: ranks disagree on the strip exchange rounds ({lo} vs {hi})"
        )));
    }

    // This rank's strips, in the shape its own pairs read, allocated in the
    // round that fills them (a round's partial strips are freed once packed,
    // so the held strips grow while the partial ones shrink).
    let (my_aux, my_vir) = &local[me];
    let mut mine: Vec<Option<Strip>> = (0..no).map(|_| None).collect();
    let t_x = Instant::now();
    let mut sent = 0usize;
    for &(i0, i1) in &rounds {
        let mut send = Vec::new();
        let mut counts = vec![0usize; size];
        for (r, (aux_r, vir_r)) in local.iter().enumerate() {
            let at = send.len();
            for (i, p) in partial.iter().enumerate().take(i1).skip(i0) {
                for &sp in shells_of[me].iter().filter(|&&sp| in_set(&aux_r[i], sp)) {
                    for f in offs_df[sp]..offs_df[sp] + dims_df[sp] {
                        let row = p.b.row(p.row_pos[f]);
                        send.extend(vir_r[i].iter().map(|&a| row[p.col_pos[a]]));
                    }
                }
            }
            counts[r] = send.len() - at;
            if r != me {
                sent += 8 * counts[r];
            }
        }
        for p in &mut partial[i0..i1] {
            *p = Strip::absent();
        }
        let (recv, at) = pctx.all_to_all_v(&send, &counts)?;
        drop(send);
        for (i, slot) in mine.iter_mut().enumerate().take(i1).skip(i0) {
            if stripe.needed[i] {
                let rows = shell_funcs(ctx.dfbs, &my_aux[i]);
                *slot = Some(Strip::zeros(rows, my_vir[i].clone(), naux, nv));
            }
        }
        for (s, shells) in shells_of.iter().enumerate() {
            let mut k = at[s];
            for (i, slot) in mine.iter_mut().enumerate().take(i1).skip(i0) {
                let Some(st) = slot.as_mut() else { continue };
                let ncol = st.cols.len();
                for &sp in shells.iter().filter(|&&sp| in_set(&my_aux[i], sp)) {
                    for f in offs_df[sp]..offs_df[sp] + dims_df[sp] {
                        let row = st.row_pos[f];
                        st.b.row_mut(row)
                            .as_slice_mut()
                            .expect("strip rows are contiguous")
                            .copy_from_slice(&recv[k..k + ncol]);
                        k += ncol;
                    }
                }
            }
            if k != at[s + 1] {
                return Err(FerricError::General(format!(
                    "lmp2_direct: strip message from rank {s} has {} values, the layout {}",
                    at[s + 1] - at[s],
                    k - at[s]
                )));
            }
        }
    }
    stats.t_strip_exchange_s = t_x.elapsed().as_secs_f64();
    stats.strip_exchange_bytes = sent;
    stats.strip_exchange_rounds = rounds.len();
    let built: Vec<(usize, Strip)> = mine
        .into_iter()
        .enumerate()
        .filter_map(|(i, s)| s.map(|s| (i, s)))
        .collect();
    attach_strips(&mut out, built);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::exchange_rounds;

    fn elems(per_i: &[usize], size: usize) -> Vec<Vec<Vec<usize>>> {
        per_i.iter().map(|&e| vec![vec![e; size]; size]).collect()
    }

    #[test]
    fn rounds_cover_every_occupied_once_in_order() {
        for cap in [1, 5, 13, 1000] {
            let e = elems(&[3, 0, 7, 2, 2, 9, 1], 2);
            let r = exchange_rounds(&e, cap);
            assert_eq!(r.first().map(|x| x.0), Some(0));
            assert_eq!(r.last().map(|x| x.1), Some(7));
            assert!(r.windows(2).all(|w| w[0].1 == w[1].0 && w[0].0 < w[0].1));
        }
        assert_eq!(exchange_rounds(&elems(&[3, 0, 7], 2), 1000), vec![(0, 3)]);
        assert_eq!(exchange_rounds(&[], 10), vec![(0, 0)]);
    }

    #[test]
    fn rounds_respect_the_cap_unless_one_occupied_exceeds_it() {
        let e = elems(&[3, 3, 3, 20, 3], 3);
        for (i0, i1) in exchange_rounds(&e, 18) {
            let send: usize = (i0..i1).map(|i| e[i][0].iter().sum::<usize>()).sum();
            assert!(send <= 18 || i1 - i0 == 1, "round [{i0},{i1}) sends {send}");
        }
    }
}
