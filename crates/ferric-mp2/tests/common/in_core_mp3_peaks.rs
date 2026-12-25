//! The co-resident peaks of the in-core MP3 routes the tensor-store ones
//! replaced: every block whole, six dressed RI blocks (unrestricted) or the
//! spin-orbital `(2 nv)^4` tensor (closed shell). Kept as the bar the plans of
//! the store routes are measured against; nothing runs these layouts.
#![allow(dead_code)] // not every binary that includes this module uses both

use ferric_mp2::u_mp3::UMp3Dims;

fn prod(d: [usize; 4]) -> usize {
    d.iter().fold(1usize, |p, &x| p.saturating_mul(x))
}

/// Elements co-resident at the widest point of a block of exact integrals
/// formed by four whole quarter transforms: the max
/// over consecutive intermediate pairs `y_k + y_{k+1}` (the AO input is held
/// by the caller and not counted).
pub fn exact_block_transient(nbas: usize, d: [usize; 4]) -> usize {
    let n = nbas;
    let y1 = n.saturating_pow(3).saturating_mul(d[0]);
    let y2 = n
        .saturating_pow(2)
        .saturating_mul(d[0])
        .saturating_mul(d[1]);
    let y3 = n
        .saturating_mul(d[0])
        .saturating_mul(d[1])
        .saturating_mul(d[2]);
    let y4 = d[0]
        .saturating_mul(d[1])
        .saturating_mul(d[2])
        .saturating_mul(d[3]);
    y1.saturating_add(y2)
        .max(y2.saturating_add(y3))
        .max(y3.saturating_add(y4))
}

/// Elements co-resident when the source builds the block of dims `d` (the
/// output itself for RI, the quarter-transform intermediates for exact).
fn block_cost(exact: bool, nbas: usize, d: [usize; 4]) -> usize {
    if exact {
        exact_block_transient(nbas, d).max(prod(d))
    } else {
        prod(d)
    }
}

fn ri_build_elems(dm: &UMp3Dims) -> usize {
    let (a, n) = (dm.naux, dm.nbas);
    let q = a.min(ferric_mo::mo_rows::MO_STREAM_CHUNK);
    let spin = |o: usize, v: usize| {
        let half = prod3(q, o, n);
        let widest = (o * v).max(o * o).max(v * v);
        let blocks = a.saturating_mul(o * v + o * o + v * v);
        (half, half.saturating_add(q.saturating_mul(widest)), blocks)
    };
    let (half_a, chunk_a, out_a) = spin(dm.no_a, dm.nv_a);
    let (half_b, chunk_b, out_b) = spin(dm.no_b, dm.nv_b);
    let chunk = chunk_a.max(chunk_b).max(half_a.saturating_add(half_b));
    prod3(a, a, 1)
        .saturating_add(prod3(a, n, n))
        .saturating_add(out_a)
        .saturating_add(out_b)
        .saturating_add(chunk)
        .max(prod3(a, a, 3))
}

fn prod3(a: usize, b: usize, c: usize) -> usize {
    a.saturating_mul(b).saturating_mul(c)
}

fn amplitude_stage_elems(dm: &UMp3Dims, exact: bool) -> usize {
    let (oa, ob, va, vb, n) = (dm.no_a, dm.no_b, dm.nv_a, dm.nv_b, dm.nbas);
    let bc = |d: [usize; 4]| block_cost(exact, n, d);
    let (saa, sbb, sab) = (
        prod([oa, oa, va, va]),
        prod([ob, ob, vb, vb]),
        prod([oa, ob, va, vb]),
    );
    let s = saa + sbb + sab;
    let builds = bc([oa, va, oa, va])
        .max(2 * saa + bc([ob, vb, ob, vb]))
        .max(2 * (saa + sbb) + bc([oa, va, ob, vb]))
        .max(3 * s);
    let ring =
        (4 * s + bc([oa, oa, va, va]).max(bc([ob, ob, vb, vb]))).max(5 * s + saa.max(sbb).max(sab));
    let exchange = |d: [usize; 4]| {
        let z = prod(d);
        bc(d).max(2 * z).max(z + 2 * sab)
    };
    let exch = exchange([oa, oa, vb, vb]).max(exchange([va, va, ob, ob]));
    let hole = |d: [usize; 4]| bc(d).max(2 * prod(d));
    let holes = hole([oa, oa, oa, oa])
        .max(hole([ob, ob, ob, ob]))
        .max(hole([oa, oa, ob, ob]));
    // RI: the slab, its [c,d,b] copy and one output; exact: the whole block
    // with the slab borrowed from it, plus the copy and the output.
    let ladder = |v1: usize, v2: usize, o12: usize| {
        let copy_and_out = v1 * v2 * v2 + o12 * v2;
        if exact {
            bc([v1, v1, v2, v2]).max(prod([v1, v1, v2, v2]) + copy_and_out)
        } else {
            v1 * v2 * v2 + copy_and_out
        }
    };
    let ladders = ladder(va, va, oa * oa)
        .max(ladder(va, vb, oa * ob))
        .max(ladder(vb, vb, ob * ob));
    builds.max(ring).max(3 * s + exch.max(holes).max(ladders))
}

/// Bytes the in-core unrestricted MP3 held at its peak.
pub fn u_mp3_peak_bytes(dm: &UMp3Dims, exact: bool) -> usize {
    let n = dm.nbas;
    let coeffs = n.saturating_mul(dm.no_a + dm.nv_a + dm.no_b + dm.nv_b);
    let (build, held) = if exact {
        let ao = n.saturating_pow(4);
        (ao, ao)
    } else {
        let a = dm.naux;
        let held = a.saturating_mul(
            dm.no_a * dm.no_a
                + dm.no_a * dm.nv_a
                + dm.nv_a * dm.nv_a
                + dm.no_b * dm.no_b
                + dm.no_b * dm.nv_b
                + dm.nv_b * dm.nv_b,
        );
        (ri_build_elems(dm), held)
    };
    let stage = build.max(held.saturating_add(amplitude_stage_elems(dm, exact)));
    coeffs.saturating_add(stage).saturating_mul(8)
}

/// Bytes the in-core spin-orbital closed-shell MP3 held at its peak.
pub fn mp3_peak_bytes(naux: usize, nbas: usize, no: usize, nv: usize) -> usize {
    let a = naux;
    let a2 = a.saturating_mul(a);
    let coeffs = nbas.saturating_mul(no.saturating_add(nv));
    let eri3 = a.saturating_mul(nbas).saturating_mul(nbas);
    let ov = a.saturating_mul(no).saturating_mul(nv);
    let oo = a.saturating_mul(no).saturating_mul(no);
    let vv = a.saturating_mul(nv).saturating_mul(nv);

    let metric = a2.saturating_mul(3);
    let ri_build = eri3
        .saturating_add(ov.saturating_mul(2))
        .max(eri3.saturating_add(ov).saturating_add(oo.saturating_mul(2)))
        .max(
            eri3.saturating_add(ov)
                .saturating_add(oo)
                .saturating_add(vv.saturating_mul(2)),
        );
    let held_ri = ov.saturating_mul(2).saturating_add(oo).saturating_add(vv);
    // b_vo is built (from b_ov) while `ri` is still alive.
    let ri_build = ri_build.max(eri3.saturating_add(held_ri));

    let s = no.saturating_mul(no).saturating_mul(nv).saturating_mul(nv);
    let d = s.saturating_mul(16);
    let nv4 = nv.saturating_pow(4);
    let no4 = no.saturating_pow(4);
    let v4 = nv4.saturating_mul(16);
    let o4 = no4.saturating_mul(16);
    let oovv_build = s.saturating_add(d);
    let vvvv_build = d.saturating_add(nv4).saturating_add(v4);
    let oooo_build = d.saturating_add(v4).saturating_add(no4).saturating_add(o4);
    let kcbj = d
        .saturating_add(v4)
        .saturating_add(o4)
        .saturating_add(s)
        .saturating_add(ov);
    let ovvo_build = d
        .saturating_mul(2)
        .saturating_add(v4)
        .saturating_add(o4)
        .saturating_add(s.saturating_mul(2));
    let amplitudes = v4.saturating_add(o4).saturating_add(d.saturating_mul(4));
    let e_ph = d.saturating_mul(6);
    let four_index = oovv_build
        .max(vvvv_build)
        .max(oooo_build)
        .max(kcbj)
        .max(ovvo_build)
        .max(amplitudes)
        .max(e_ph);

    // `DressedRi` (eri3_ao and V^{-1/2}) is alive through the RI build only.
    // It used to be charged under every 4-index stage as well, which put the
    // plan A·N² + 2A² above the heap (487 kB at water/cc-pVDZ, release) and
    // refused jobs that fit.
    let held = a2.saturating_mul(2);
    let stage = metric
        .max(held.saturating_add(ri_build))
        .max(held_ri.saturating_add(four_index));
    coeffs.saturating_add(stage).saturating_mul(8)
}
