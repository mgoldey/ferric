//! Linear-response IEF-PCM: the pieces a response kernel (TDDFT A and B)
//! needs to add the solvent polarisation induced by a transition density.
//!
//! The IEF-PCM energy of a density `D` is `E(D) = ½ v(D)ᵀ Q v(D)` with
//! `Q = K⁻¹R` and `v_k(D) = v_k^nuc − Σ_μν D_μν L^k_μν`, where
//! `L^k_μν = ⟨μ| φ_k |ν⟩` is the potential integral of tessera `k` (`1/|r −
//! r_k|` for a point probe, `erf(ξ_k |r − r_k|)/|r − r_k|` for a
//! Gaussian-smeared one). Its second derivative is
//!
//! ```text
//!     ∂²E / ∂D_μν ∂D_λσ = Σ_kl L^k_μν (Q_sym)_kl L^l_λσ,   Q_sym = ½ (Q + Qᵀ)
//! ```
//!
//! independent of `D` (`v` is affine in `D`). In a particle-hole basis
//! `(pq)` this is `Lᵀ Q_sym L` with `L[k, pq] = (C_pᵀ L^k C_q)`. It enters
//! the response matrices exactly where the Coulomb term `(ia|jb)` does
//! (`book/src/19-tddft/07-pcm.md#pcm-kernel`).
//!
//! [`tessera_mo_potentials`] builds `L`; [`PcmContext::response_matrix`]
//! builds `Q_sym` for the context's dielectric.

use rayon::prelude::*;
use std::os::raw::c_int;

use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::cosx_screen::CosxScreen;
use ferric_integrals::engine::Engine;
use ferric_integrals::ffi::{self, CAtom};
use ferric_integrals::md3c1e::Md3c1e;
use ferric_integrals::operator::Operator;
use ferric_integrals::site_basis::SiteBasis;
use ndarray::{Array2, ArrayView2};

use crate::cavity::Tessera;
use crate::config::ProbeKind;
use crate::PcmContext;

/// Tesserae per batch of [`tessera_mo_potentials`]. Fixed, so the result does
/// not depend on the thread count: each tessera's row is computed
/// independently and written to its own slot.
const MO_CHUNK: usize = 16;

impl PcmContext {
    /// The symmetrised IEF-PCM response matrix `Q_sym = ½ (K⁻¹R + (K⁻¹R)ᵀ)`
    /// of this context's dielectric, `(n_tess, n_tess)`.
    ///
    /// `(K⁻¹R)ᵀ = Rᵀ K⁻ᵀ`, so `Q_sym v` is the symmetrised charge
    /// [`crate::solver::solve_pcm_charges`] returns for the potential `v`
    /// (PySCF `pcm.py::_B_dot_x`'s `q_sym`).
    pub fn response_matrix(&self) -> Result<Array2<f64>, FerricError> {
        let k_inv = self.factors.k_inverse()?;
        let q = k_inv.dot(&self.r);
        Ok(0.5 * (&q + &q.t()))
    }

    /// The same cavity, S/D formulation and probe under dielectric
    /// `epsilon` (the cavity does not depend on the dielectric). For the
    /// optical dielectric of a nonequilibrium response.
    pub fn with_epsilon(&self, epsilon: f64) -> Result<Self, FerricError> {
        let cfg = crate::PcmConfig {
            epsilon,
            sd_kind: self.sd_kind,
            probe: self.probe,
            cavity: None,
            ..crate::PcmConfig::water()
        };
        Self::from_tesserae(self.tess.clone(), &cfg)
    }

    /// How the tesserae couple to the solute density.
    pub fn probe(&self) -> ProbeKind {
        self.probe
    }
}

/// `L[k, p·n_r + q] = Σ_μν C_l[μ, p] L^k_μν C_r[ν, q]` for every tessera `k`,
/// with `L^k_μν = ⟨μ| φ_k |ν⟩` the repulsive potential integral of the
/// probe kind (`+1/|r − r_k|`, or `erf(ξ_k |r − r_k|)/|r − r_k|`).
///
/// `−Σ_pq L[k, pq] M_pq` is the electronic potential at tessera `k` of the
/// density `C_l M C_rᵀ` (its symmetric part; `L^k` is symmetric), the
/// electronic term of [`ProbeKind::potential_at_tesserae`].
///
/// Memory: the `(n_tess, n_l·n_r)` result, plus per worker one batch of
/// `MO_CHUNK` AO matrices.
pub fn tessera_mo_potentials(
    probe: ProbeKind,
    prep: &PreparedBasis,
    tess: &[Tessera],
    c_left: ArrayView2<'_, f64>,
    c_right: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, FerricError> {
    let mut out = tessera_mo_potential_blocks(probe, prep, tess, &[(c_left, c_right)])?;
    Ok(out.remove(0))
}

/// [`tessera_mo_potentials`] for several `(C_l, C_r)` pairs in one sweep of the
/// per-tessera AO matrices (the occupied-virtual, occupied-occupied and
/// virtual-virtual blocks of a state-specific solvent term share them: one
/// integral pass instead of one per block). Block `b` of the result is
/// `tessera_mo_potentials(.., blocks[b].0, blocks[b].1)`.
pub fn tessera_mo_potential_blocks(
    probe: ProbeKind,
    prep: &PreparedBasis,
    tess: &[Tessera],
    blocks: &[(ArrayView2<'_, f64>, ArrayView2<'_, f64>)],
) -> Result<Vec<Array2<f64>>, FerricError> {
    let nbf = prep.nbasis();
    for (c_left, c_right) in blocks {
        if c_left.nrows() != nbf || c_right.nrows() != nbf {
            return Err(FerricError::General(format!(
                "tessera_mo_potentials: coefficient rows {} / {} != nbasis {nbf}",
                c_left.nrows(),
                c_right.nrows()
            )));
        }
    }
    let ao = AoSource::new(probe, prep, tess)?;
    let mut outs: Vec<Array2<f64>> = blocks
        .iter()
        .map(|(l, r)| Array2::<f64>::zeros((tess.len(), l.ncols() * r.ncols())))
        .collect();
    // Hand each worker the disjoint row chunks of every block, so the result is
    // written in place (no second copy of the planes: a virtual-virtual block of
    // a large molecule is gigabytes).
    let mut chunk_iters: Vec<_> = outs
        .iter_mut()
        .map(|o| o.axis_chunks_iter_mut(ndarray::Axis(0), MO_CHUNK))
        .collect();
    let n_chunks = tess.len().div_ceil(MO_CHUNK);
    let jobs: Vec<Vec<ndarray::ArrayViewMut2<'_, f64>>> = (0..n_chunks)
        .map(|_| {
            chunk_iters
                .iter_mut()
                .map(|it| it.next().expect("one chunk per block per index"))
                .collect()
        })
        .collect();
    jobs.into_par_iter()
        .enumerate()
        .map_init(
            || ao.worker(),
            |w, (c, mut views)| -> Result<(), FerricError> {
                let w = w
                    .as_mut()
                    .map_err(|e| FerricError::General(e.to_string()))?;
                let lo = c * MO_CHUNK;
                let ks: Vec<usize> = (lo..(lo + MO_CHUNK).min(tess.len())).collect();
                let mats = ao.matrices(w, &ks)?;
                for (r, m) in mats.iter().enumerate() {
                    for ((c_left, c_right), view) in blocks.iter().zip(views.iter_mut()) {
                        let t = c_left.t().dot(m);
                        let prod = t.dot(c_right);
                        // Logical (row-major) order whatever the product's layout.
                        for (dst, src) in view.row_mut(r).iter_mut().zip(prod.iter()) {
                            *dst = *src;
                        }
                    }
                }
                Ok(())
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    Ok(outs)
}

/// Where the per-tessera AO matrices come from.
enum AoSource<'a> {
    /// Point probe, batched McMurchie-Davidson kernel.
    Md(Box<Md3c1e>, &'a [Tessera]),
    /// Point probe, libint2 nuclear attraction (bases the kernel refuses).
    Libint(&'a PreparedBasis, &'a [Tessera]),
    /// Gaussian-smeared probe: 3-centre Coulomb against unit s-Gaussians.
    Smeared(Box<SiteBasis>, &'a PreparedBasis),
}

/// Per-worker integral state.
enum Worker {
    Md(Box<ferric_integrals::md3c1e::Md3c1eScratch>),
    Engine(Box<Engine>),
}

impl<'a> AoSource<'a> {
    fn new(
        probe: ProbeKind,
        prep: &'a PreparedBasis,
        tess: &'a [Tessera],
    ) -> Result<Self, FerricError> {
        Ok(match probe {
            ProbeKind::Point => match Md3c1e::new(prep) {
                Ok(k) => Self::Md(Box::new(k), tess),
                Err(_) => Self::Libint(prep, tess),
            },
            ProbeKind::GaussianSmeared => {
                let sites: Vec<[f64; 4]> = tess
                    .iter()
                    .map(|t| {
                        [
                            t.position[0],
                            t.position[1],
                            t.position[2],
                            t.charge_exp * t.charge_exp,
                        ]
                    })
                    .collect();
                Self::Smeared(Box::new(SiteBasis::new(&sites, 0)?), prep)
            }
        })
    }

    fn worker(&self) -> Result<Worker, FerricError> {
        Ok(match self {
            Self::Md(k, _) => Worker::Md(Box::new(k.scratch())),
            Self::Libint(prep, _) => Worker::Engine(Box::new(
                Engine::new_1e(ffi::OP_NUCLEAR, prep, 1e-14).map_err(|e| {
                    FerricError::General(format!("tessera_mo_potentials: engine init: {e}"))
                })?,
            )),
            Self::Smeared(sb, prep) => Worker::Engine(Box::new(Engine::new_3center(
                Operator::coulomb(),
                prep,
                &sb.prep,
                1e-14,
            )?)),
        })
    }

    /// The AO matrices `L^k` of the tesserae `ks`, in order.
    fn matrices(&self, w: &mut Worker, ks: &[usize]) -> Result<Vec<Array2<f64>>, FerricError> {
        match (self, w) {
            (Self::Md(kernel, tess), Worker::Md(scr)) => {
                let pts: Vec<[f64; 3]> = ks.iter().map(|&k| tess[k].position).collect();
                let batch = kernel.a_matrices(&pts, None, CosxScreen::none(), scr)?;
                Ok(batch.a.outer_iter().map(|m| m.to_owned()).collect())
            }
            (Self::Libint(prep, tess), Worker::Engine(eng)) => ks
                .iter()
                .map(|&k| libint_point_matrix(eng, prep, &tess[k]))
                .collect(),
            (Self::Smeared(sb, prep), Worker::Engine(eng)) => ks
                .iter()
                .map(|&k| Ok(smeared_matrix(eng, prep, sb, k)))
                .collect(),
            _ => unreachable!("worker kind matches its source"),
        }
    }
}

/// Fill the symmetric `n×n` matrix from shell-pair blocks `[n1][n2]`
/// (`s1 >= s2`) scaled by `scale`.
fn symmetric_from_pairs(
    prep: &PreparedBasis,
    mut block: impl FnMut(usize, usize) -> Option<Vec<f64>>,
    scale: f64,
) -> Array2<f64> {
    let n = prep.nbasis();
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let mut m = Array2::<f64>::zeros((n, n));
    for s1 in 0..prep.nshells() {
        for s2 in 0..=s1 {
            let Some(blk) = block(s1, s2) else { continue };
            let (n1, n2) = (dims[s1], dims[s2]);
            for i in 0..n1 {
                for j in 0..n2 {
                    let v = scale * blk[i * n2 + j];
                    m[(offs[s1] + i, offs[s2] + j)] = v;
                    m[(offs[s2] + j, offs[s1] + i)] = v;
                }
            }
        }
    }
    m
}

/// `⟨μ| 1/|r − r_k| |ν⟩` by libint2: a unit probe charge's attraction
/// integral is `−⟨1/r⟩`.
fn libint_point_matrix(
    eng: &mut Engine,
    prep: &PreparedBasis,
    t: &Tessera,
) -> Result<Array2<f64>, FerricError> {
    let probe = [CAtom {
        atomic_number: 1.0,
        x: t.position[0],
        y: t.position[1],
        z: t.position[2],
    }];
    // SAFETY: probe is a stack-local [CAtom; 1] that outlives the FFI call;
    // eng is a valid Engine handle; len=1 matches the array.
    let rc = unsafe {
        ffi::scf_engine_set_point_charges(eng.handle_mut(), probe.as_ptr(), probe.len() as c_int)
    };
    if rc < 0 {
        return Err(FerricError::General(format!(
            "tessera_mo_potentials: set_point_charges failed (rc={rc})"
        )));
    }
    Ok(symmetric_from_pairs(
        prep,
        |s1, s2| Some(eng.compute_1e_block(prep, s1, s2).to_vec()),
        -1.0,
    ))
}

/// `⟨μ| erf(ξ_k |r − r_k|)/|r − r_k| |ν⟩`: the 3-centre `(μν|g_k)` over the
/// unit-self-overlap Gaussian divided by its integral.
fn smeared_matrix(eng: &mut Engine, prep: &PreparedBasis, sb: &SiteBasis, k: usize) -> Array2<f64> {
    let sh_p = sb.site_shell[k];
    symmetric_from_pairs(
        prep,
        |s1, s2| {
            eng.compute_eri3(prep, &sb.prep, sh_p, s1, s2)
                .map(<[f64]>::to_vec)
        },
        1.0 / sb.norm_int[k],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PcmConfig, PcmContext};
    use ferric_core::basis;
    use ferric_core::mol::Molecule;
    use ndarray::Array1;

    fn water(basis_name: &str) -> (Molecule, PreparedBasis) {
        let mol = Molecule::load_xyz("../../testdata/molecules/water.xyz").unwrap();
        let bs = basis::bundled(basis_name).unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        (mol, prep)
    }

    /// Deterministic, non-symmetric pseudo-random matrix.
    fn pseudo(r: usize, c: usize, seed: f64) -> Array2<f64> {
        Array2::from_shape_fn((r, c), |(i, j)| {
            ((i as f64 * 1.37 + j as f64 * 0.71 + seed).sin() * 0.5).tanh()
        })
    }

    /// Catches: a product that comes out column-major (not just inputs that
    /// are): with one AO a `1 x 2` row-major left block and a `1 x 2`
    /// column-major right block give a column-major `2 x 2` product in
    /// ndarray, and reading it through `as_slice()` panics or, copying in
    /// storage order, transposes the pair ordering. The result must equal the
    /// one from row-major blocks, in logical `(l, r)` order.
    #[test]
    fn a_column_major_product_is_read_in_logical_order() {
        use ndarray::ShapeBuilder;
        let mol = Molecule::parse_xyz("1\nHe\nHe 0.0 0.0 0.0\n", 0, 1).unwrap();
        let bs = basis::bundled("sto-3g").unwrap();
        let prep = PreparedBasis::new(&mol, &bs).unwrap();
        assert_eq!(prep.nbasis(), 1, "the one-AO case");
        let cfg = PcmConfig::water().with_lebedev_order(26).unwrap();
        let ctx = PcmContext::new(&mol, &cfg).unwrap();
        let tess = ctx.tesserae();
        let left = Array2::from_shape_vec((1, 2), vec![0.7, -0.4]).unwrap();
        let right_c = Array2::from_shape_vec((1, 2), vec![0.3, 1.1]).unwrap();
        let mut right_f = Array2::<f64>::zeros((1, 2).f());
        right_f.assign(&right_c);
        let want =
            tessera_mo_potentials(ProbeKind::Point, &prep, tess, left.view(), right_c.view())
                .unwrap();
        let got = tessera_mo_potentials(ProbeKind::Point, &prep, tess, left.view(), right_f.view())
            .unwrap();
        assert_eq!(got.ncols(), 4);
        let worst = (&got - &want).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(worst < 1e-12, "layout changed the result by {worst:e}");
        // The (0,1) and (1,0) pair columns differ (left != right), so a
        // transposed read would show.
        let asym = (&got.column(1) - &got.column(2))
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(asym > 1e-6, "the pair columns must differ: {asym:e}");
    }

    /// Catches: the one-sweep multi-block path crossing its blocks' columns or
    /// rows (the in-place chunk writes), or dropping the tail chunk. Each block
    /// must equal its own `tessera_mo_potentials` call, for a tessera count that
    /// is not a multiple of the chunk size.
    #[test]
    fn potential_blocks_equal_separate_calls() {
        let (mol, prep) = water("cc-pvdz");
        let n = prep.nbasis();
        let cfg = PcmConfig::water().with_lebedev_order(26).unwrap();
        let ctx = PcmContext::new(&mol, &cfg).unwrap();
        // Drop a few tesserae so the last chunk is short.
        let tess = &ctx.tesserae()[..ctx.tesserae().len() - 3];
        assert!(
            !tess.len().is_multiple_of(MO_CHUNK),
            "want a ragged tail chunk"
        );
        let (a, b, c) = (pseudo(n, 3, 0.2), pseudo(n, 5, 1.1), pseudo(n, 2, 2.7));
        let blocks = [
            (a.view(), b.view()),
            (a.view(), a.view()),
            (c.view(), b.view()),
        ];
        let got = tessera_mo_potential_blocks(ProbeKind::Point, &prep, tess, &blocks).unwrap();
        assert_eq!(got.len(), 3);
        for ((l, r), g) in blocks.iter().zip(&got) {
            let want = tessera_mo_potentials(ProbeKind::Point, &prep, tess, *l, *r).unwrap();
            assert_eq!(g.dim(), want.dim());
            let worst = (g - &want).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(worst < 1e-12, "block differs by {worst:e}");
        }
    }

    /// Catches: the per-tessera row being flattened in storage order instead of
    /// logical order (a column-major coefficient block panicked on
    /// `as_slice()`, or scrambled the pair ordering).
    #[test]
    fn column_major_coefficients_give_the_same_potentials() {
        let (mol, prep) = water("cc-pvdz");
        let n = prep.nbasis();
        let cfg = PcmConfig::water().with_lebedev_order(26).unwrap();
        let ctx = PcmContext::new(&mol, &cfg).unwrap();
        let tess = ctx.tesserae();
        let (a, b) = (pseudo(n, 3, 0.2), pseudo(n, 4, 1.1));
        let f_order = |m: &Array2<f64>| {
            use ndarray::ShapeBuilder;
            let mut f = Array2::<f64>::zeros(m.dim().f());
            f.assign(m);
            f
        };
        let (af, bf) = (f_order(&a), f_order(&b));
        assert!(
            af.as_slice().is_none() || n == 1,
            "want a column-major block"
        );
        let want =
            tessera_mo_potentials(ProbeKind::Point, &prep, tess, a.view(), b.view()).unwrap();
        let got =
            tessera_mo_potentials(ProbeKind::Point, &prep, tess, af.view(), bf.view()).unwrap();
        let worst = (&got - &want).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(worst < 1e-12, "layout changed the result by {worst:e}");
    }

    /// Catches: a sign error in `L`, a missing off-diagonal shell-pair fill,
    /// a wrong smeared normalisation, or a probe kind wired to the other
    /// kind's integrals. `L` contracted with `M` must give minus the
    /// electronic potential of `C_l M C_rᵀ` that the SCF path computes
    /// ([`ProbeKind::potential_at_tesserae`] of the density minus that of
    /// the zero density), for both probes and both point routes.
    #[test]
    fn mo_potentials_reproduce_the_scf_electronic_potential() {
        let (mol, prep) = water("cc-pvdz");
        let n = prep.nbasis();
        let cfg = PcmConfig::water().with_lebedev_order(26).unwrap();
        let ctx = PcmContext::new(&mol, &cfg).unwrap();
        let tess = ctx.tesserae();
        let (cl, cr, m) = (pseudo(n, 3, 0.2), pseudo(n, 5, 1.1), pseudo(3, 5, 2.3));
        let d = cl.dot(&m).dot(&cr.t());
        let d_sym = 0.5 * (&d + &d.t());
        let zero = Array2::<f64>::zeros((n, n));
        let m_flat = Array1::from_iter(m.iter().copied());
        for probe in [ProbeKind::Point, ProbeKind::GaussianSmeared] {
            let l = tessera_mo_potentials(probe, &prep, tess, cl.view(), cr.view()).unwrap();
            let got = l.dot(&m_flat);
            let v_d = probe
                .potential_at_tesserae(&mol, &prep, &d_sym, tess)
                .unwrap();
            let v_0 = probe
                .potential_at_tesserae(&mol, &prep, &zero, tess)
                .unwrap();
            let scale = got.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
            assert!(scale > 1e-3, "{probe:?}: degenerate test potential");
            for k in 0..tess.len() {
                let want = -(v_d[k] - v_0[k]);
                assert!(
                    (got[k] - want).abs() < 1e-11 * scale.max(1.0),
                    "{probe:?} tessera {k}: L.M {} vs -v_elec {want}",
                    got[k]
                );
            }
        }
        // The libint point route against the batched kernel.
        let src = AoSource::Libint(&prep, tess);
        let mut w = src.worker().unwrap();
        let ks: Vec<usize> = (0..tess.len()).step_by(7).collect();
        let lib = src.matrices(&mut w, &ks).unwrap();
        let md = AoSource::new(ProbeKind::Point, &prep, tess).unwrap();
        assert!(matches!(md, AoSource::Md(..)), "cc-pVDZ takes the kernel");
        let mut wm = md.worker().unwrap();
        let mdm = md.matrices(&mut wm, &ks).unwrap();
        for (a, b) in lib.iter().zip(&mdm) {
            let d = (a - b).iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
            assert!(d < 1e-11, "libint vs md3c1e L^k differ by {d:e}");
        }
    }

    /// Catches: `Q_sym` built from `(K⁻¹R)` without the symmetrisation, or
    /// with the transposed-product ordering. `Q_sym v` must equal the SCF
    /// solver's symmetrised charges for an arbitrary potential.
    #[test]
    fn response_matrix_matches_the_scf_charge_solve() {
        let (mol, _) = water("sto-3g");
        let ctx = PcmContext::new(&mol, &PcmConfig::water()).unwrap();
        let q = ctx.response_matrix().unwrap();
        let v = Array1::from_iter(
            ctx.tesserae()
                .iter()
                .map(|t| 0.1 + 0.05 * t.position[2] + 0.02 * t.position[1] * t.position[1]),
        );
        let want = ctx.factors.solve(&ctx.r, &v).unwrap();
        let got = q.dot(&v);
        let d = (&got - &want.q)
            .iter()
            .fold(0.0_f64, |m, &x| m.max(x.abs()));
        assert!(d < 1e-12, "Q_sym v differs from the charge solve by {d:e}");
        let asym = (&q - &q.t()).iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        assert_eq!(asym, 0.0);
    }

    /// Catches: `with_epsilon` keeping the old dielectric, or rebuilding a
    /// different cavity. Q scales with f(ε) = (ε−1)/(ε+1) at fixed cavity
    /// (K's `f(ε)` term aside, so only the limits are pinned): ε → 1 gives
    /// zero response, and the optical dielectric screens less than the
    /// static one.
    #[test]
    fn with_epsilon_keeps_the_cavity_and_changes_the_screening() {
        let (mol, _) = water("sto-3g");
        let stat = PcmContext::new(&mol, &PcmConfig::water()).unwrap();
        let opt = stat.with_epsilon(1.7764).unwrap();
        assert_eq!(opt.n_tesserae(), stat.n_tesserae());
        let near_vac = stat.with_epsilon(1.0 + 1e-9).unwrap();
        let v = Array1::from_elem(stat.n_tesserae(), 0.1);
        let e = |c: &PcmContext| 0.5 * c.response_matrix().unwrap().dot(&v).dot(&v);
        let (es, eo, ev) = (e(&stat), e(&opt), e(&near_vac));
        assert!(es < eo && eo < 0.0, "static {es} optical {eo}");
        assert!(ev.abs() < 1e-8 * es.abs(), "eps -> 1 response {ev}");
    }
}
