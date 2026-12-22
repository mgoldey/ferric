//! The planner against an independent walk of the loop nest: `Walk` allocates
//! and frees every buffer slice by slice, decides whether an operand can be
//! read in place by listing the offsets of its elements, and counts what it
//! reads. The brute force tries every index and every width with it.

use super::*;
use std::collections::{HashMap, HashSet};

/// f64 at the peak, f64 read from disk, f64 recomputed.
type Walked = (usize, usize, usize);
/// An admissible split (or none) and its walk.
type Tried = (Option<(Candidate, usize)>, Walked);

#[derive(Default)]
struct Heap {
    live: usize,
    peak: usize,
}

impl Heap {
    fn take(&mut self, n: usize) -> usize {
        self.live += n;
        self.peak = self.peak.max(self.live);
        n
    }

    fn give(&mut self, n: usize) {
        self.live -= n;
    }
}

/// Every value of the multi-index over `n`, the last axis fastest.
pub(in crate::contract) fn counter(n: &[usize]) -> Vec<Vec<usize>> {
    n.iter().fold(vec![Vec::new()], |all, &n| {
        all.iter()
            .flat_map(|v| {
                (0..n).map(move |i| {
                    let mut v = v.clone();
                    v.push(i);
                    v
                })
            })
            .collect()
    })
}

/// A C-contiguous allocation of `extents` over `labels`.
struct Block {
    labels: Vec<char>,
    extents: Vec<usize>,
}

impl Block {
    /// The offsets of the elements of `group`, its last index fastest, within
    /// a view of extents `n`.
    fn offsets(&self, group: &[char], n: &HashMap<char, usize>) -> Vec<usize> {
        let step = |c: char| -> usize {
            let at = self.labels.iter().position(|&x| x == c).unwrap();
            self.extents[at + 1..].iter().product()
        };
        let dims: Vec<usize> = group.iter().map(|c| n[c]).collect();
        let sum =
            |v: &Vec<usize>| -> usize { v.iter().zip(group).map(|(i, &c)| i * step(c)).sum() };
        counter(&dims).iter().map(sum).collect()
    }

    /// `(extent, step)` of each group when its offsets are evenly spaced and,
    /// for a GEMM, one matrix axis has step 1 and the other clears it. A vector
    /// goes to the BLAS at any step.
    fn in_place(
        &self,
        groups: [&[char]; 3],
        n: &HashMap<char, usize>,
        gemm: bool,
    ) -> Option<[(usize, usize); 3]> {
        let mut out = [(1, 1); 3];
        for (o, g) in out.iter_mut().zip(groups) {
            let at = self.offsets(g, n);
            let step = if at.len() > 1 { at[1] - at[0] } else { 1 };
            if at.windows(2).any(|w| w[1] != w[0] + step) {
                return None;
            }
            *o = (at.len(), step);
        }
        let [_, (m, a), (k, b)] = out;
        let matrix = m > 1 && k > 1;
        let blas = (a == 1 && b >= m) || (b == 1 && a >= k);
        (!gemm || !matrix || blas).then_some(out)
    }
}

struct Walk<'j> {
    job: &'j Job,
    split: Option<(char, usize)>,
    heap: Heap,
    disk: usize,
    recomputed: usize,
    how: Vec<&'static str>,
    /// Size of each live intermediate.
    acc: Vec<Option<usize>>,
}

impl Walk<'_> {
    fn count(&mut self, tier: Tier, n: usize) {
        match tier {
            Tier::Memory => {}
            Tier::Disk => self.disk += n,
            Tier::Recompute => self.recomputed += n,
        }
    }

    fn size(&self, term: &[char], n: &HashMap<char, usize>) -> usize {
        term.iter().map(|c| n[c]).product()
    }

    fn ops(&self, i: usize) -> Vec<usize> {
        if i == 0 {
            vec![0, 1]
        } else {
            vec![i + 1]
        }
    }

    fn base(&self, k: usize) -> usize {
        self.job.operands[k].base.unwrap_or(k)
    }

    /// How each operand is read, written out from the module notes.
    fn decide(&mut self) {
        let j = self.job;
        let split = self.split.map(|s| s.0);
        for i in 0..j.steps.len() {
            let mut free = Vec::new();
            for k in self.ops(i) {
                self.how[k] = match j.operands[k].stored {
                    None => "dense",
                    Some(s) if Some(s.index) == split => "slice",
                    Some(s) => {
                        free.push((k, s.index, s.rows));
                        "stream"
                    }
                };
            }
            if free.len() == 2 && (free[0].1, free[0].2) != (free[1].1, free[1].2) {
                let elems = |k: usize| j.elems(&j.operands[k].term);
                let (a, b) = (free[0].0, free[1].0);
                self.how[if elems(b) <= elems(a) { b } else { a }] = "whole";
            }
        }
    }

    fn hold_tensors(&mut self, full: &HashMap<char, usize>) {
        let mut seen = HashSet::new();
        let job = self.job;
        for (k, op) in job.operands.iter().enumerate() {
            let all = self.size(&op.term, full);
            let Some(s) = op.stored.filter(|s| s.tier != Tier::Memory) else {
                if op.base.is_none() {
                    self.heap.take(all);
                }
                continue;
            };
            if !seen.insert((self.base(k), self.how[k])) {
                continue;
            }
            let n = full[&s.index];
            let rows = match self.how[k] {
                "slice" => self.split.unwrap().1,
                "stream" => s.rows,
                _ => n,
            };
            // The panel being read ahead.
            let ahead = usize::from(s.tier == Tier::Disk && self.how[k] != "whole");
            self.heap.take((rows * (1 + ahead)).min(n) * (all / n));
            if self.how[k] == "whole" {
                self.count(s.tier, all);
            }
        }
        let mut out = full.clone();
        if let (Some(s), Some((c, w))) = (self.disk_output(), self.split) {
            if s.index == c {
                out.insert(c, w);
            }
        }
        let n = self.size(&job.out, &out);
        self.heap.take(n);
    }

    fn disk_output(&self) -> Option<Stored> {
        self.job.output.filter(|s| s.tier == Tier::Disk)
    }

    /// The allocation behind operand `k`, or behind the intermediate `inter`.
    fn block(&self, k: usize, n: &HashMap<char, usize>, full: &HashMap<char, usize>) -> Block {
        let op = &self.job.operands[k];
        let Some(s) = op.stored else {
            let extents = op.term.iter().map(|c| full[c]).collect();
            return Block {
                labels: op.term.clone(),
                extents,
            };
        };
        let mut labels = vec![s.index];
        labels.extend(op.term.iter().filter(|&&c| c != s.index));
        let mut extents: Vec<usize> = labels.iter().map(|c| full[c]).collect();
        if s.tier != Tier::Memory && self.how[k] != "whole" {
            extents[0] = n[&s.index];
        }
        Block { labels, extents }
    }

    /// Step `i` on the slice whose extents are `slice`; `seen` are the stored
    /// slices this pass already has.
    fn step(
        &mut self,
        i: usize,
        slice: &HashMap<char, usize>,
        full: &HashMap<char, usize>,
        seen: &mut HashSet<usize>,
    ) {
        let j = self.job;
        let s = &j.steps[i];
        let last = i + 1 == j.steps.len();
        let ops = self.ops(i);
        for &k in &ops {
            if self.how[k] == "slice" && seen.insert(self.base(k)) {
                let n = self.size(&j.operands[k].term, slice);
                self.count(j.operands[k].stored.unwrap().tier, n);
            }
        }
        if !last && self.acc[i].is_none() {
            let n = self.size(&s.out, slice);
            self.acc[i] = Some(self.heap.take(n));
        }
        let streamed: Vec<usize> = (ops.iter().copied())
            .filter(|&k| self.how[k] == "stream")
            .collect();
        let panel = streamed.first().map(|&k| j.operands[k].stored.unwrap());
        let (rows, extent) = panel.map_or((1, 1), |p| (p.rows, full[&p.index]));
        for x0 in (0..extent).step_by(rows) {
            let mut n = slice.clone();
            if let Some(p) = panel {
                n.insert(p.index, rows.min(extent - x0));
            }
            let once: HashSet<usize> = streamed.iter().map(|&k| self.base(k)).collect();
            for b in once {
                let k = *streamed.iter().find(|&&k| self.base(k) == b).unwrap();
                let of = self.size(&j.operands[k].term, full) / extent;
                self.count(
                    j.operands[k].stored.unwrap().tier,
                    of * rows.min(extent - x0),
                );
            }
            let first = if i == 0 {
                self.block(0, &n, full)
            } else {
                let labels = j.steps[i - 1].out.clone();
                let extents = labels.iter().map(|c| slice[c]).collect();
                Block { labels, extents }
            };
            let second = self.block(i + 1, &n, full);
            let blocks = if s.swapped {
                [second, first]
            } else {
                [first, second]
            };
            let dest = if last {
                let mut extents: Vec<usize> = s.out.iter().map(|c| full[c]).collect();
                if self
                    .disk_output()
                    .is_some_and(|d| Some(d.index) == self.split.map(|s| s.0))
                {
                    extents[0] = slice[&s.out[0]];
                }
                extents
            } else {
                s.out.iter().map(|c| slice[c]).collect()
            };
            let held = self.scratch(s, blocks, dest, &n);
            self.heap.give(held);
        }
    }

    /// Take the copies and the output buffer of one GEMM; how much that is.
    fn scratch(
        &mut self,
        s: &Step,
        [left, right]: [Block; 2],
        dest: Vec<usize>,
        n: &HashMap<char, usize>,
    ) -> usize {
        let of = |class: IndexClass| -> Vec<char> {
            let of = s.classes.iter().filter(|x| x.1 == class);
            of.map(|x| x.0).collect()
        };
        let (b, l) = (of(IndexClass::Batch), of(IndexClass::FreeLeft));
        let (r, c) = (of(IndexClass::FreeRight), of(IndexClass::Contracted));
        let e = |g: &[char]| g.iter().map(|c| n[c]).product::<usize>();
        let dot = e(&l) == 1 && e(&r) == 1 && e(&b) > 1 && e(&c) > 1;
        let gemm = e(&c) > 1 && !dot;
        let views = [
            left.in_place([&b, &l, &c], n, gemm).map(|v| [v[0], v[2]]),
            right.in_place([&b, &c, &r], n, gemm).map(|v| [v[0], v[1]]),
        ];
        let mut held = 0;
        for (view, block) in views.iter().zip([&left, &right]) {
            if view.is_none() {
                held += self.heap.take(e(&block.labels));
            }
        }
        if dot {
            // Strides over (batch, contracted) once each side is readable.
            let at = views.map(|v| v.map_or((0, 1), |v| (v[0].1, v[1].1)));
            let by_batch =
                e(&b) >= 64 && at.iter().any(|x| x.1 != 1) && at.iter().all(|x| x.0 == 1);
            if !by_batch {
                for _ in at.iter().filter(|x| x.1 != 1) {
                    held += self.heap.take(e(&b) * e(&c));
                }
            }
        }
        let dest = Block {
            labels: s.out.clone(),
            extents: dest,
        };
        let at = dest.offsets(&s.out, n);
        if at.iter().enumerate().any(|(i, &o)| i != o) {
            held += self.heap.take(at.len());
        }
        held
    }

    fn drop_acc(&mut self, i: usize) {
        let n = self.acc[i].take().expect("a live intermediate");
        self.heap.give(n);
    }
}

fn walk(job: &Job, split: Option<(char, usize)>) -> Walked {
    let full: HashMap<char, usize> = job.extents.iter().copied().collect();
    let mut w = Walk {
        job,
        split,
        heap: Heap::default(),
        disk: 0,
        recomputed: 0,
        how: vec!["dense"; job.operands.len()],
        acc: vec![None; job.steps.len()],
    };
    w.decide();
    w.hold_tensors(&full);
    let steps = job.steps.len();
    let (f, l) = match split {
        None => (steps, steps),
        Some((c, _)) => {
            let on: Vec<usize> = (0..steps).filter(|&i| job.steps[i].carries(c)).collect();
            (on[0], on[on.len() - 1])
        }
    };
    let mut once = HashSet::new();
    for i in 0..f {
        w.step(i, &full, &full, &mut once);
        if i > 0 {
            w.drop_acc(i - 1);
        }
    }
    if let Some((c, width)) = split {
        for s0 in (0..full[&c]).step_by(width) {
            let mut slice = full.clone();
            slice.insert(c, width.min(full[&c] - s0));
            let mut seen = HashSet::new();
            for i in f..=l {
                w.step(i, &slice, &full, &mut seen);
                if i > f {
                    w.drop_acc(i - 1);
                }
            }
        }
        if f > 0 {
            w.drop_acc(f - 1);
        }
        for i in l + 1..steps {
            w.step(i, &full, &full, &mut once);
            w.drop_acc(i - 1);
        }
    }
    (w.heap.peak, w.disk, w.recomputed)
}

/// Every split the rules allow, at every width, with its walk.
fn every_split(job: &Job) -> Vec<Tried> {
    let mut all = vec![(None, walk(job, None))];
    for c in job.candidates() {
        for width in (c.align..job.extent(c.index)).step_by(c.align) {
            all.push((Some((c, width)), walk(job, Some((c.index, width)))));
        }
    }
    all
}

/// Whether `p` is what the brute force would choose under `elems`: its split,
/// its peak and its traffic.
fn check(job: &Job, all: &[Tried], p: &ContractPlan) -> Result<(), String> {
    let elems = p.budget_bytes / F64;
    let split = p.split.map(|s| (s.index, s.width));
    let same = |x: &Option<(Candidate, usize)>| x.map(|(c, w)| (c.index, w)) == split;
    let Some((_, own)) = all.iter().find(|(x, _)| same(x)) else {
        return Err(format!("{split:?} is not an admissible split"));
    };
    let said = (p.peak_elems, p.bytes_read / 8, p.bytes_recomputed / 8);
    if said != (own.0, own.1 as u64, own.2 as u64) {
        return Err(format!("the plan says {said:?}, the walk gives {own:?}"));
    }
    if p.fits != (own.0 <= elems) {
        return Err("fits is wrong".into());
    }
    let least = all.iter().map(|x| x.1 .0).min().unwrap();
    if least > elems {
        return if own.0 == least {
            Ok(())
        } else {
            Err(format!("nothing fits, but {least} is smaller"))
        };
    }
    let whole = all[0].1 .0 <= elems;
    if whole || split.is_none() {
        return if whole && split.is_none() {
            Ok(())
        } else {
            Err("split when everything fits, or not split when it does not".into())
        };
    }
    let key = |(c, w): (Candidate, usize), t: &Walked| {
        let slices = job.extent(c.index).div_ceil(w);
        let class = c.class != IndexClass::Batch;
        (t.1 + t.2, slices, class, c.at, usize::MAX - w)
    };
    let best = |summed: bool| {
        all.iter()
            .filter(|x| x.1 .0 <= elems)
            .filter_map(|x| x.0.map(|s| (key(s, &x.1), s)))
            .filter(|x| (x.1 .0.class == IndexClass::Contracted) == summed)
            .min_by_key(|x| x.0)
    };
    let want = match (best(false), best(true)) {
        (Some(f), Some(s)) if 2 * s.0 .0 < f.0 .0 => s,
        (Some(f), _) => f,
        (None, s) => s.expect("something fits"),
    };
    let want = Some((want.1 .0.index, want.1 .1));
    if want == split {
        Ok(())
    } else {
        Err(format!("the search takes {want:?}, the plan {split:?}"))
    }
}

pub(in crate::contract) struct Lcg(pub u64);

impl Lcg {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = (self.0)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }

    pub fn of<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len())]
    }
}

const SPECS: [&str; 20] = [
    "ij,jk->ik",
    "ik,kj->ji",
    "Pia,Pjb->iajb",
    "ijcd,abcd->ijab",
    "Pia,Pib->Pab",
    "ijab,ijab->ij",
    "kij,kij->ij",
    "ij,ij->",
    "ia,jb->iajb",
    "ikac,kcjb->iajb",
    "Pac,Pbd,ijcd->ijab",
    "Pik,Pjl,klab->ijab",
    "Pkc,Pjb,ikac->iajb",
    "ij,jk,jl->ikl",
    "ab,bc,cd,de->ae",
    "Pia,ia,Qia->PQ",
    "kml,nlk->mn",
    "xki,ikx->x",
    "kxy,yxk->xy",
    "kxl,lnk->xn",
];

/// A random small contraction; a k-block of `k_block`.
pub(in crate::contract) fn random_job(r: &mut Lcg, k_block: usize) -> Job {
    let spec = r.of(&SPECS);
    let (terms, out) = split_spec(spec).unwrap();
    let mut n: HashMap<char, usize> = HashMap::new();
    for &c in terms.iter().flatten() {
        let e = r.of(&[1, 2, 3, 4, 5, 7]);
        n.entry(c).or_insert(e);
    }
    if n.len() < 4 && r.below(4) == 0 {
        n.insert(terms[0][0], r.of(&[64, 70, 130]));
    }
    let twice = terms.len() > 2 && terms[0].len() == terms[1].len() && r.below(3) > 0;
    let repeat =
        twice && (terms[0].iter().zip(&terms[1])).all(|(a, b)| a == b || !terms[0].contains(b));
    if repeat {
        for (a, b) in terms[0].iter().zip(&terms[1]) {
            let e = n[a];
            n.insert(*b, e);
        }
    }
    let shapes: Vec<Vec<usize>> = (terms.iter())
        .map(|t| t.iter().map(|c| n[c]).collect())
        .collect();
    let operands = (terms.iter().enumerate())
        .map(|(k, t)| match k {
            1 if repeat => Placement::SameAs(0),
            _ if r.below(2) == 0 => Placement::Memory,
            _ => Placement::Panels {
                index: r.of(t),
                rows: 1 + r.below(3),
                tier: r.of(&[Tier::Memory, Tier::Disk, Tier::Recompute]),
            },
        })
        .collect();
    let output = match out.first() {
        Some(&index) if r.below(3) == 0 => Placement::Panels {
            index,
            rows: 1 + r.below(2),
            tier: Tier::Disk,
        },
        _ => Placement::Memory,
    };
    let shapes: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    Job::new(spec, &shapes, &Placements { operands, output }, k_block).unwrap()
}

/// Every split of random small contractions costs what the walk of its loops
/// costs, and at budgets around every kind of outcome the planner takes the
/// split the exhaustive search takes. The k-block is 128 or 4: with 4,
/// contracted splits are reachable at these extents.
#[test]
fn the_plan_is_the_exhaustive_search() {
    let mut r = Lcg(11);
    let (mut unsplit, mut free, mut summed, mut over) = (0, 0, 0, 0);
    for round in 0..1200 {
        let job = random_job(&mut r, if round % 3 == 0 { GEMM_K_BLOCK } else { 4 });
        let all = every_split(&job);
        for (s, w) in &all {
            let c = job.cost(s.map(|(c, w)| (c.index, w)));
            let got = (c.peak(), c.read as usize / 8, c.recomputed as usize / 8);
            assert_eq!(got, *w, "{} {:?} {s:?}", job.spec, job.extents);
            assert!(c.full_peak() <= c.peak());
        }
        let mut peaks: Vec<usize> = all.iter().map(|x| x.1 .0).collect();
        peaks.sort_unstable();
        let budgets = [peaks[0] - 1, peaks[0], r.of(&peaks), r.of(&peaks)];
        for b in budgets {
            let p = job.choose(b * F64);
            check(&job, &all, &p).unwrap_or_else(|e| {
                panic!("{:?} at {b} f64: {e}\n{p}", job.operands);
            });
            match p.split.map(|s| s.class) {
                _ if !p.fits => over += 1,
                None => unsplit += 1,
                Some(IndexClass::Contracted) => summed += 1,
                Some(_) => free += 1,
            }
        }
    }
    // Every kind of outcome was reached.
    for n in [unsplit, free, summed, over] {
        assert!(n > 20, "{unsplit} {free} {summed} {over}");
    }
}

/// The widest fitting width as the planner first searched it: every width, from
/// the widest down.
fn widest_of_all(job: &Job, c: Candidate, elems: usize) -> (usize, usize) {
    let mut all = (1..=c.max).rev().map(|m| job.sized(c, m));
    let o = all.find(|o| o.cost.peak() <= elems).unwrap_or_else(|| {
        let (one, two) = (job.sized(c, 1), job.sized(c, c.max.min(2)));
        if two.cost.peak() < one.cost.peak() {
            two
        } else {
            one
        }
    });
    (o.width, o.cost.peak())
}

/// The search over ranges of widths takes the width that trying every width
/// takes, also where a copy comes or goes with the width.
#[test]
fn the_width_search_is_the_search_over_every_width() {
    let mut r = Lcg(29);
    let mut stepped = 0;
    let random = (0..1500)
        .map(|round| random_job(&mut r, if round % 3 == 0 { GEMM_K_BLOCK } else { 4 }))
        .collect::<Vec<_>>();
    // Batched dots across the length where they stop copying.
    let around = (60..140).flat_map(|n| {
        let job = |spec, shapes: [&[usize]; 2]| {
            Job::new(spec, &shapes, &Placements::memory(2), GEMM_K_BLOCK).unwrap()
        };
        [
            job("kij,kij->ij", [&[3, n, 2], &[3, n, 2]]),
            job("kx,kx->x", [&[5, n], &[5, n]]),
            job("kxl,lnk->xn", [&[8, n, 3], &[3, 6, 8]]),
        ]
    });
    for job in random.into_iter().chain(around) {
        for c in job.candidates() {
            let costs: Vec<Cost> = (1..=c.max).map(|m| job.sized(c, m).cost).collect();
            let peaks: Vec<usize> = costs.iter().map(Cost::peak).collect();
            // The last slice, or a wider slice, may need less than a narrower.
            stepped += usize::from(peaks.windows(2).any(|w| w[1] < w[0]));
            let least = *peaks.iter().min().unwrap();
            for b in [
                least - 1,
                least,
                r.of(&peaks),
                r.of(&peaks),
                r.of(&peaks) - 1,
            ] {
                let o = job.widest(c, b);
                let want = widest_of_all(&job, c, b);
                assert_eq!(
                    (o.width, o.cost.peak()),
                    want,
                    "{} {:?} {:?} {c:?} at {b} f64",
                    job.spec,
                    job.extents,
                    job.operands
                );
            }
        }
    }
    assert!(
        stepped > 50,
        "only {stepped} candidates have a falling peak"
    );
}

/// A long index costs a bisection, not a walk, when an operand must be copied
/// into GEMM order and the budget has room for the tensors but not the copies.
#[test]
fn a_long_index_is_searched_in_few_steps() {
    let n = 1_000_000;
    let cases: [(&str, [&[usize]; 2]); 4] = [
        ("kml,nlk->mn", [&[64, n, 8], &[6, 8, 64]]),
        ("mxk,nk->mxn", [&[7, n, 64], &[6, 64]]),
        ("kal,lbk->ab", [&[n, 20, 256], &[256, 20, n]]),
        ("xki,ikx->x", [&[n, 5, 3], &[3, 5, n]]),
    ];
    for (spec, shapes) in cases {
        let job = Job::new(spec, &shapes, &Placements::memory(2), GEMM_K_BLOCK).unwrap();
        let held = job.cost(None).held();
        for c in job.candidates().into_iter().filter(|c| c.max > 1000) {
            let peak = job.sized(c, c.max).cost.peak();
            assert!(peak > held + n / 2, "{spec} {c:?} needs no copy");
            for elems in [
                held,
                held + 1,
                held + 3000,
                held + (peak - held) / 3,
                peak - 1,
            ] {
                let tried = std::cell::Cell::new(0usize);
                job.widest_by(c, elems, &|m| {
                    tried.set(tried.get() + 1);
                    job.sized(c, m)
                });
                assert!(tried.get() <= 128, "{spec} {c:?}: {} widths", tried.get());
            }
        }
    }
}

fn ladder_plan(budget: usize) -> (Job, ContractPlan) {
    let (nx, no, nv) = (24, 3, 9);
    let b = [nx, nv, nv];
    let placements = Placements {
        operands: vec![Placement::Memory, Placement::SameAs(0), Placement::Memory],
        output: Placement::Memory,
    };
    let shapes: [&[usize]; 3] = [&b, &b, &[no, no, nv, nv]];
    let job = Job::new("Pac,Pbd,ijcd->ijab", &shapes, &placements, GEMM_K_BLOCK).unwrap();
    let p = job.choose(budget * F64);
    (job, p)
}

/// Wrong plans do not pass the check the test above relies on.
#[test]
fn wrong_plans_are_rejected() {
    // Resident 1944 + 2 * 729; four `a` need 2 * 4 * 729 + 9 * 4 * 9 beside it.
    let budget = 1944 + 2 * 729 + 2 * 4 * 729 + 9 * 4 * 9;
    let (job, right) = ladder_plan(budget);
    let all = every_split(&job);
    check(&job, &all, &right).unwrap();
    let s = right.split.unwrap();
    assert_eq!((s.index, s.width, s.slices), ('a', 4, 3));

    let at = |index: char, width: usize| {
        let c = *job.candidates().iter().find(|c| c.index == index).unwrap();
        job.record(
            Some((c, width)),
            job.cost(Some((index, width))),
            budget * F64,
        )
    };
    // Too wide, too narrow, another index at the same cost, and an index that
    // leaves (ac|bd) whole.
    for wrong in [at('a', 5), at('a', 3), at('b', 4), at('i', 1)] {
        assert!(check(&job, &all, &wrong).is_err(), "{wrong}");
    }
    let whole = job.record(None, job.cost(None), budget * F64);
    assert!(check(&job, &all, &whole).is_err());
    // A contracted split off the k-block.
    let mut wrong = right.clone();
    wrong.split = Some(Split {
        index: 'c',
        width: 1,
        ..s
    });
    assert!(check(&job, &all, &wrong).is_err());
    // A plan that hides the gathered copy of (ac|bd), or a pass over a store.
    let mut wrong = right.clone();
    wrong.peak_elems -= 4 * 729;
    assert!(check(&job, &all, &wrong).is_err());
    let mut wrong = right;
    wrong.bytes_read += 8;
    assert!(check(&job, &all, &wrong).is_err());
}

/// The plan is the same whatever pool it is made in.
#[test]
fn the_plan_does_not_follow_the_thread_count() {
    let in_pool = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(|| {
            assert_eq!(rayon::current_num_threads(), threads);
            [3000, 6000, 9000, 20_000].map(|b| ladder_plan(b).1)
        })
    };
    let one = in_pool(1);
    assert!(one.iter().any(|p| p.split.is_some()));
    assert_eq!(one, in_pool(5));
}

/// A contracted split is cut on the k-blocks of the fused axis, and only its
/// outermost index is cut.
#[test]
fn contracted_splits_keep_the_blocks_of_the_whole_gemm() {
    let c = |spec: &str, shapes: &[&[usize]]| {
        let p = Placements::memory(shapes.len());
        let job = Job::new(spec, shapes, &p, GEMM_K_BLOCK).unwrap();
        let mut c = job.candidates();
        c.retain(|c| c.class == IndexClass::Contracted);
        c.iter().map(|c| (c.index, c.align)).collect::<Vec<_>>()
    };
    assert_eq!(c("mk,kn->mn", &[&[4, 300], &[300, 4]]), [('k', 128)]);
    assert!(c("mk,kn->mn", &[&[4, 128], &[128, 4]]).is_empty());
    // k = (k, c) with 40 inner: whole 128-blocks every 16 k.
    let t: &[usize] = &[20, 20, 40, 40];
    assert_eq!(c("ikac,kcjb->iajb", &[t, &[20, 40, 20, 40]]), [('k', 16)]);
    // Too few k for that: no contracted split at all.
    let t: &[usize] = &[10, 10, 40, 40];
    assert!(c("ikac,kcjb->iajb", &[t, &[10, 40, 10, 40]]).is_empty());
}

/// The memory plan of a contraction has its peak, and the text says when the
/// budget is exceeded.
#[test]
fn the_memory_plan_and_the_text_agree_with_the_plan() {
    for budget in [100, 9000, 100_000] {
        let (_, p) = ladder_plan(budget);
        let m = p.memory_plan();
        assert_eq!(m.peak_bytes(), p.peak_bytes());
        assert_eq!(m.check().is_ok(), p.fits);
        assert_eq!(p.to_string().contains("EXCEEDS"), !p.fits);
    }
    let (_, p) = ladder_plan(9000);
    let text = p.to_string();
    assert!(text.contains("split a (free-right, 9)"), "{text}");
    assert!(
        text.contains("ijcd,acbd->ijab (terms exchanged), per slice"),
        "{text}"
    );
}

#[test]
fn bad_input_is_an_error_and_empty_tensors_are_not() {
    let two: [&[usize]; 2] = [&[2, 3], &[3, 4]];
    let with = |a: Placement, b: Placement, output: Placement| {
        let p = Placements {
            operands: vec![a, b],
            output,
        };
        plan("ij,jk->ik", &two, &p, 1000)
    };
    let m = Placement::Memory;
    let panels = |index, tier| Placement::Panels {
        index,
        rows: 1,
        tier,
    };
    assert!(with(m, m, m).is_ok());
    assert!(with(panels('k', Tier::Disk), m, m).is_err());
    assert!(with(Placement::SameAs(0), m, m).is_err());
    assert!(with(m, Placement::SameAs(0), m).is_err());
    assert!(with(m, m, panels('k', Tier::Disk)).is_err());
    assert!(with(m, m, panels('i', Tier::Recompute)).is_err());
    assert!(with(m, m, panels('i', Tier::Disk)).is_ok());
    let p = Placements::memory(2);
    assert!(plan("ij,jk", &two, &p, 1000).is_err());
    assert!(plan("ij,jk->k", &two, &p, 1000).is_err());
    assert!(plan("ij,jk->ik", &two[..1], &p, 1000).is_err());
    assert!(plan("ij,jk->ik", &[&[2, 3], &[4, 4]], &p, 1000).is_err());
    let huge = usize::MAX / 2;
    assert!(plan("ij,jk->ik", &[&[huge, 3], &[3, 4]], &p, 1000).is_err());
    let empty = plan("ij,jk->ik", &[&[0, 3], &[3, 4]], &p, 1000).unwrap();
    assert_eq!((empty.peak_elems, empty.flops, empty.fits), (12, 0.0, true));
}
