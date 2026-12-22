//! The peak a contraction plan predicts, against the Rust heap of running it,
//! operands and output included.
//!
//! Not on the heap counted here: OpenBLAS's packing buffers. Allowed beside the
//! peak: the view lists of a batched GEMM, and the pages by which a direct read
//! is longer than its rows (`SLACK`).
//!
//! Mutations this catches: a slice kept while the next is read, an intermediate
//! held whole, and a second buffer behind a disk read all pass the peak; an
//! over-charged plan falls below the lower bound.
//!
//! Keep this file to ONE test: the counting allocator sees every thread.

#[path = "../../ferric-cc/tests/counting/mod.rs"]
mod counting;

use counting::charged_run;
use ferric_tensors::contract::execute::{contract, Dest, Source};
use ferric_tensors::contract::plan::{plan, ContractPlan, Placement, Placements};
use ferric_tensors::store::{PanelStore, Panels, Residency, StoragePolicy, Tier};
use ndarray::{ArrayD, IxDyn};

const SLACK: usize = 64 << 10;

/// Build the operands of `p`, run it, and drop everything; the bytes read.
fn run(p: &ContractPlan) -> u64 {
    let value = |i: usize| ((i * 7919 + 13) % 1009) as f64 / 1009.0;
    let mut dense: Vec<ArrayD<f64>> = Vec::new();
    let mut stored: Vec<Panels<'_>> = Vec::new();
    for (shape, place) in p.shapes.iter().zip(&p.placements.operands) {
        let elems: usize = shape.iter().product();
        match *place {
            Placement::Memory => {
                let v = (0..elems).map(value).collect();
                dense.push(ArrayD::from_shape_vec(IxDyn(shape), v).unwrap());
            }
            // Every stored operand below has its panel index first.
            Placement::Panels { rows, tier, .. } => {
                let (n, cols) = (shape[0], elems / shape[0]);
                let at = Residency {
                    tier,
                    panel_rows: rows,
                };
                let fill = move |r0: usize, mut v: ndarray::ArrayViewMut2<'_, f64>| {
                    for ((r, c), x) in v.indexed_iter_mut() {
                        *x = value((r0 + r) * cols + c);
                    }
                    Ok(())
                };
                stored.push(Panels::build(n, cols, "operand", &at, fill).unwrap());
            }
            _ => {}
        }
    }
    let (mut d, mut s) = (dense.iter(), stored.iter_mut());
    let operands = (p.placements.operands.iter())
        .map(|place| match *place {
            Placement::Memory => Source::Memory(d.next().unwrap().view()),
            Placement::SameAs(b) => Source::SameAs(b),
            _ => Source::Panels(s.next().unwrap()),
        })
        .collect();
    let (_, out) = p.spec.split_once("->").unwrap();
    let extent = |c: char| {
        let terms = p.spec.split("->").next().unwrap().split(',');
        let all = terms.flat_map(str::chars).zip(p.shapes.iter().flatten());
        *all.into_iter().find(|x| x.0 == c).unwrap().1
    };
    let shape: Vec<usize> = out.chars().map(extent).collect();
    let moved = if p.placements.output == Placement::Memory {
        let mut to = ArrayD::zeros(IxDyn(&shape));
        contract(p, operands, Dest::Memory(to.view_mut()), 1.0, 0.0)
    } else {
        let at = Residency {
            tier: Tier::Disk,
            panel_rows: 1,
        };
        let cols = shape[1..].iter().product();
        let mut to = PanelStore::new(shape[0], cols, "output", &at).unwrap();
        contract(p, operands, Dest::Store(&mut to), 1.0, 0.0)
    };
    let moved = moved.unwrap();
    assert_eq!(moved.read, p.bytes_read, "{p}");
    assert_eq!(moved.recomputed, p.bytes_recomputed, "{p}");
    moved.read + moved.recomputed
}

#[test]
fn the_predicted_peak_covers_the_heap() {
    let panels = |index, rows, tier| Placement::Panels { index, rows, tier };
    let (no, nv, nx) = (8, 40, 96);
    let b: &[usize] = &[nx, nv, nv];
    let t: &[usize] = &[no, no, nv, nv];
    let ov: &[usize] = &[no, nv, no, nv];
    let oo: &[usize] = &[no, no, no, no];
    let m = Placement::Memory;
    // Spec, shapes, placements, output, and the part of the way from the
    // smallest peak to the largest that the budget is.
    type Row<'a> = (&'a str, Vec<&'a [usize]>, Vec<Placement>, Placement, f64);
    let same = Placement::SameAs(0);
    let ladder = "Pac,Pbd,ijcd->ijab";
    let rows: Vec<Row<'_>> = vec![
        (ladder, vec![b, b, t], vec![m, same, m], m, 1.0),
        (ladder, vec![b, b, t], vec![m, same, m], m, 0.3),
        (
            ladder,
            vec![b, b, t],
            vec![panels('P', 16, Tier::Disk), same, m],
            m,
            0.2,
        ),
        (
            ladder,
            vec![b, b, t],
            vec![panels('P', 16, Tier::Recompute), same, m],
            m,
            0.2,
        ),
        (
            "ijkl,klab->ijab",
            vec![oo, t],
            vec![m, panels('k', 1, Tier::Disk)],
            panels('i', 1, Tier::Disk),
            0.5,
        ),
        (
            "iakc,kcjb->iajb",
            vec![ov, ov],
            vec![panels('i', 1, Tier::Disk), m],
            panels('i', 1, Tier::Disk),
            0.4,
        ),
    ];
    let mut split = 0;
    for (spec, shapes, operands, output, part) in rows {
        let places = Placements { operands, output };
        let at = |budget| plan(spec, &shapes, &places, budget).unwrap();
        let (least, most) = (at(0).peak_bytes(), at(usize::MAX).peak_bytes());
        let p = at(least + (part * (most - least) as f64) as usize);
        assert!(p.fits, "{p}");
        split += usize::from(p.split.is_some());
        let peak = p.peak_bytes();
        // Nothing is charged to the pool: the slack is the whole prediction.
        let (_, high) = charged_run(
            &p.to_string(),
            StoragePolicy::Auto,
            usize::MAX / 2,
            peak + SLACK,
            || run(&p),
        );
        assert!(
            high * 10 >= peak * 7,
            "heap high-water {high} B is far below the plan's:\n{p}"
        );
    }
    assert!(split >= 5, "only {split} plans were split");
}
