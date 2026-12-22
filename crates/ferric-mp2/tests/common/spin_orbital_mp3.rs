//! Dense spin-orbital MP2 and MP3: the independent reference of the MP3 tests.
//!
//! Every tensor is whole and in memory, over all spin orbitals, so this shares
//! no contraction, storage or spin adaptation with the methods under test.
//! Small systems only.
#![allow(dead_code)] // not every binary that includes this module uses all of it

use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_integrals::threeindex::{coulomb_metric_2c, eri3_tensor};
use ferric_mp2::u_mp3::UMp3SpinReference;
use ferric_mp2::u_mp3_eri::exact_mo_block;
use ferric_tensors::{einsum, Axis, Tensor};
use ndarray::{Array2, Array4, ArrayD, IxDyn};
use ndarray_linalg::Inverse;

/// Spin-orbital MP2 and MP3 correlation energies `(e_mp2, e_mp3)` from the
/// antisymmetrized blocks a spin-orbital MP3 needs: `<ij||ab>` `(O,O,V,V)`,
/// `<ab||cd>` `(V,V,V,V)`, `<ij||kl>` `(O,O,O,O)` and `<kb||cj>` `(O,V,V,O)`
/// (indexed `[k,b,c,j]`), with spin-orbital energies `eo` (length O) and `ev`
/// (length V).
pub fn mp3_energy_from_spin_orbital_blocks(
    asym_oovv_t: ArrayD<f64>,
    v_vvvv: ArrayD<f64>,
    v_oooo: ArrayD<f64>,
    v_ovvo: ArrayD<f64>,
    eo: &[f64],
    ev: &[f64],
) -> (f64, f64) {
    let (no2, nv2) = (eo.len(), ev.len());
    // t[i,j,a,b] = <ij||ab> / (eo_i + eo_j - ev_a - ev_b)
    let mut t = ArrayD::zeros(IxDyn(&[no2, no2, nv2, nv2]));
    for i in 0..no2 {
        for j in 0..no2 {
            for a in 0..nv2 {
                for b in 0..nv2 {
                    let d = eo[i] + eo[j] - ev[a] - ev[b];
                    t[[i, j, a, b]] = asym_oovv_t[[i, j, a, b]] / d;
                }
            }
        }
    }

    // `t_t` needs an owned amplitude copy (used by every energy term); the
    // original `t` is kept owned so its LAST use (the t_iakc permute in e_ph)
    // can consume it without a clone.
    let t_t = Tensor::new(t.clone(), [Axis::O, Axis::O, Axis::V, Axis::V]);
    // The amplitude fill above already consumed asym_oovv_t by value reads, but
    // it is still needed for e_mp2 — move it into oovv_t (no clone).
    let oovv_t = Tensor::new(asym_oovv_t, [Axis::O, Axis::O, Axis::V, Axis::V]);

    // e_mp2 = 0.25 * sum t * <ij||ab>; oovv_t freed at end of scope.
    let e_mp2: f64 = {
        let v = 0.25 * einsum!("ijab,ijab->", &t_t, &oovv_t);
        drop(oovv_t);
        v
    };

    // e_pp = 0.125 * t_ijab <ab||cd> t_ijcd. Compute first so the (2nv)^4 hog
    // v_vvvv is moved into vvvv_t and freed (with x) as early as possible.
    let e_pp: f64 = {
        let vvvv_t = Tensor::new(v_vvvv, [Axis::V, Axis::V, Axis::V, Axis::V]);
        let x: ArrayD<f64> = einsum!("ijab,abcd->ijcd", &t_t, &vvvv_t);
        let x_t = Tensor::new(x, [Axis::O, Axis::O, Axis::V, Axis::V]);
        0.125 * einsum!("ijcd,ijcd->", &x_t, &t_t)
    };

    // e_hh = 0.125 * <kl||ij> t_ijab t_klab; v_oooo moved into oooo_t and freed.
    let e_hh: f64 = {
        let oooo_t = Tensor::new(v_oooo, [Axis::O, Axis::O, Axis::O, Axis::O]);
        let y: ArrayD<f64> = einsum!("klij,ijab->klab", &oooo_t, &t_t);
        let y_t = Tensor::new(y, [Axis::O, Axis::O, Axis::V, Axis::V]);
        0.125 * einsum!("klab,klab->", &y_t, &t_t)
    };

    // e_ph = sum_{ijabkc} t[i,j,a,b] ovvo[k,b,c,j] t[i,k,a,c]; v_ovvo moved in.
    let e_ph: f64 = {
        let ovvo_t = Tensor::new(v_ovvo, [Axis::O, Axis::V, Axis::V, Axis::O]);
        // z[i,a,k,c] = sum_{j,b} t[i,j,a,b] ovvo[k,b,c,j]
        let z: ArrayD<f64> = einsum!("ijab,kbcj->iakc", &t_t, &ovvo_t);
        let z_t = Tensor::new(z, [Axis::O, Axis::V, Axis::O, Axis::V]);
        // t[i,k,a,c] in (i,a,k,c) order: permute storage (i,k,a,c)->(i,a,k,c) =
        // axes [0,2,1,3]. This is the LAST use of `t`; `.to_owned()` on the
        // permuted view still makes a d-sized copy.
        let t_iakc = t.permuted_axes(IxDyn(&[0, 2, 1, 3])).to_owned();
        let t_iakc_t = Tensor::new(t_iakc, [Axis::O, Axis::V, Axis::O, Axis::V]);
        einsum!("iakc,iakc->", &z_t, &t_iakc_t)
    };

    (e_mp2, e_pp + e_hh + e_ph)
}

/// The dense AO tensor `(mn|ls) = sum_PQ (mn|P) [V^-1]_PQ (Q|ls)` of the RI in
/// `aux`, from an explicit inverse of the metric (the methods use a Cholesky
/// factor and never form this tensor).
pub fn ri_ao_eri(obs: &PreparedBasis, aux: &PreparedBasis, op: Operator) -> Vec<f64> {
    let v_inv = coulomb_metric_2c(op, aux).unwrap().inv().unwrap();
    let b = eri3_tensor(op, obs, aux).unwrap();
    let (naux, n, _) = b.dim();
    let b = b
        .as_standard_layout()
        .into_owned()
        .into_shape_with_order((naux, n * n))
        .unwrap();
    let g = b.t().dot(&v_inv.dot(&b));
    g.as_standard_layout().iter().copied().collect()
}

/// `(e_mp2, e_mp3)` of the orbitals `[alpha, beta]`, used as given, over the
/// dense AO tensor `ao`: every spin orbital listed, every block expanded.
pub fn spin_orbital_mp3(
    ao: &[f64],
    nbas: usize,
    spins: [UMp3SpinReference<'_>; 2],
    frozen_core: usize,
) -> (f64, f64) {
    // g[s][t][p, q, r, x] = (pq|rx), p and q of spin s, r and x of spin t.
    let g: Vec<Vec<Array4<f64>>> = (0..2)
        .map(|s| {
            let block = |t: usize| {
                let (l, r): (&Array2<f64>, &Array2<f64>) = (spins[s].mos, spins[t].mos);
                exact_mo_block(ao, nbas, [l, l, r, r])
            };
            (0..2).map(block).collect()
        })
        .collect();
    // <pq|rx> = (pr|qx), zero unless the spins of p, r and of q, x agree.
    type SpinOrbital = (usize, usize);
    let coulomb = |p: SpinOrbital, q: SpinOrbital, r: SpinOrbital, x: SpinOrbital| {
        if p.0 == r.0 && q.0 == x.0 {
            g[p.0][q.0][[p.1, r.1, q.1, x.1]]
        } else {
            0.0
        }
    };
    let occ: Vec<SpinOrbital> = (0..2)
        .flat_map(|s| (frozen_core..spins[s].nocc).map(move |p| (s, p)))
        .collect();
    let vir: Vec<SpinOrbital> = (0..2)
        .flat_map(|s| (spins[s].nocc..spins[s].mos.ncols()).map(move |p| (s, p)))
        .collect();
    let asym = |a: &[SpinOrbital], b: &[SpinOrbital], c: &[SpinOrbital], d: &[SpinOrbital]| {
        ArrayD::from_shape_fn(IxDyn(&[a.len(), b.len(), c.len(), d.len()]), |i| {
            let (p, q, r, x) = (a[i[0]], b[i[1]], c[i[2]], d[i[3]]);
            coulomb(p, q, r, x) - coulomb(p, q, x, r)
        })
    };
    let energies =
        |list: &[SpinOrbital]| -> Vec<f64> { list.iter().map(|&(s, p)| spins[s].eps[p]).collect() };
    mp3_energy_from_spin_orbital_blocks(
        asym(&occ, &occ, &vir, &vir),
        asym(&vir, &vir, &vir, &vir),
        asym(&occ, &occ, &occ, &occ),
        asym(&occ, &vir, &vir, &occ),
        &energies(&occ),
        &energies(&vir),
    )
}
