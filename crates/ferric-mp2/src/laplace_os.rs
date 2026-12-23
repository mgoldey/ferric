//! The Laplace opposite-spin MP2 kernel, closed and open shell.
//!
//! With `1/x ≈ Σ_k w_k e^{-t_k x}` and `(ia|jb) = Σ_P B^P_ia B^P_jb`, the
//! opposite-spin energy is
//!
//! ```text
//! E_OS = -Σ_k w_k Σ_PQ J^α_PQ(t_k) J^β_PQ(t_k)
//! J^σ_PQ(t) = Σ_ia B^P_ia B^Q_ia e^{-t(ε_a - ε_i)},   i, a of spin σ.
//! ```
//!
//! A closed shell is the case `J^α = J^β`: its spin list has one entry and the
//! energy is `-Σ_k w_k Σ_PQ J_PQ(t_k)²`. Derivation:
//! `book/src/12-oo-laplace/03-laplace-mp2.md`; checks:
//! `scripts/laplace_open_shell_sos_sympy.py`.
//!
//! The factors `B_σ` are occupied panels ([`crate::mo_factors::ov_panels`]) in
//! memory, on disk or recomputed. Each panel adds its share to the lower
//! triangle of every `J^σ(t)`, so nothing of size `naux·nocc·nvir` is copied.
//! `B` is built and `J` summed in blocks of occupied orbitals fixed by the
//! shape ([`panel_grid`]), so the panel height, which follows the budget, moves
//! no bit unless not even one block fits.

use ferric_core::mol::Molecule;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
pub use ferric_quadrature::LaplaceQuadrature;
use ferric_scf::{ScfResult, Spin};
use ferric_tensors::store::{storage_policy, Panels, StoragePolicy, Tier};
use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array2, ArrayView2, Axis};
use rayon::prelude::*;

use crate::laplace::LaplaceMp2;
use crate::mo_factors::{note_grid_panels, ov_panels, MoPair, ROW_GRID};
use crate::rimp2::{OvSource, OvStorePlan};

/// Column-block width of the `J` lower triangle. Fixed (not derived from the
/// thread count) so the blocking, and hence every bit of the trace, is the
/// same on any pool.
pub(crate) const J_COL_BLOCK: usize = 128;

/// Least width of the weighted copy of `B` the `J` GEMMs read; above it the
/// width is `naux`, so the copy is no larger than `J`.
const WEIGHTED_MIN_COLS: usize = 1024;

/// The range `[ymin, ymax]` of the opposite-spin denominators
/// `ε_a + ε_b − ε_i − ε_j`, `(i, a)` of the first and `(j, b)` of the last
/// entry of `spins`, each entry one spin's `(occupied, virtual)` orbital
/// energies.
///
/// The denominator is a sum of two independent excitation energies, one per
/// spin, so its extremes are the sums of theirs:
/// `ymin = Σ_σ (min ε_vir,σ − max ε_occ,σ)` and
/// `ymax = Σ_σ (max ε_vir,σ − min ε_occ,σ)`, both attained. One entry (closed
/// shell) counts twice, `2(LUMO − HOMO)` and `2(max − min)`. The range of one
/// spin alone, doubled, misses denominators whenever the other spin has the
/// smaller gap or the wider spread.
///
/// Virtual energies must exclude the padding of a basis with dropped linear
/// dependences (orbital energy `1e6`). The order of the energies is free. An
/// empty space and a range that is not positive (a reference that is not
/// aufbau-ordered, for which `1/x` has no such expansion) are errors.
pub fn opposite_spin_range(spins: &[(&[f64], &[f64])]) -> Result<(f64, f64), FerricError> {
    let (first, last) = match spins {
        [one] => (one, one),
        [a, b] => (a, b),
        _ => {
            return Err(FerricError::General(format!(
                "Laplace range: one spin (closed shell) or two, got {}",
                spins.len()
            )))
        }
    };
    let ends = |&(occ, vir): &(&[f64], &[f64])| -> Result<(f64, f64), FerricError> {
        if occ.is_empty() || vir.is_empty() {
            return Err(FerricError::General(format!(
                "Laplace range: {} occupied and {} virtual orbitals leave no excitation",
                occ.len(),
                vir.len()
            )));
        }
        let min = |e: &[f64]| e.iter().copied().fold(f64::INFINITY, f64::min);
        let max = |e: &[f64]| e.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Ok((min(vir) - max(occ), max(vir) - min(occ)))
    };
    let ((g0, w0), (g1, w1)) = (ends(first)?, ends(last)?);
    let (ymin, ymax) = (g0 + g1, w0 + w1);
    if !(ymin > 0.0 && ymax.is_finite()) {
        return Err(FerricError::General(format!(
            "Laplace MP2 needs positive denominators, but the smallest \
             e_a + e_b - e_i - e_j of this reference is {ymin} Ha (largest {ymax}): \
             an occupied orbital lies at or above a virtual one"
        )));
    }
    Ok((ymin, ymax))
}

/// `Σ x·y` over the lower triangle of a symmetric product, for one column
/// block whose first row is on the diagonal: strictly-lower elements twice,
/// diagonal ones once, the upper part of the diagonal tile skipped.
fn tile_dot(x: &ArrayView2<'_, f64>, y: &ArrayView2<'_, f64>) -> f64 {
    let mut sum = 0.0;
    for (r, (xr, yr)) in x.rows().into_iter().zip(y.rows()).enumerate() {
        for (c, (&u, &v)) in xr.iter().zip(yr).enumerate() {
            if r > c {
                sum += 2.0 * (u * v);
            } else if r == c {
                sum += u * v;
            }
        }
    }
    sum
}

/// `Σ_PQ J_PQ²` for the symmetric `J = b bᵀ`, from its lower triangle.
///
/// `J` is built in fixed `J_COL_BLOCK`-wide column blocks: block `[q0, q1)`
/// is the GEMM `b[q0.., :] · b[q0..q1, :]ᵀ`, rows `P ≥ q0` only, so the work is
/// about half of the full `naux² · nov` product and no `naux²` matrix is held.
/// Each block's squares are summed serially ([`tile_dot`]) and the block sums
/// are folded in block order, so the result does not depend on the pool size.
/// The blocks are a nested rayon fan-out: the caller's quadrature points are
/// fewer than the pool's threads.
pub(crate) fn sos_j_square_trace(b: &Array2<f64>) -> f64 {
    let naux = b.nrows();
    let starts: Vec<usize> = (0..naux).step_by(J_COL_BLOCK).collect();
    let block_sums: Vec<f64> = starts
        .par_iter()
        .map(|&q0| {
            let q1 = (q0 + J_COL_BLOCK).min(naux);
            let rows = b.slice(s![q0.., ..]);
            let cols = b.slice(s![q0..q1, ..]);
            let mut tile = Array2::<f64>::zeros((naux - q0, q1 - q0));
            general_mat_mul(1.0, &rows, &cols.t(), 0.0, &mut tile);
            tile_dot(&tile.view(), &tile.view())
        })
        .collect();
    block_sums.iter().sum()
}

/// `Σ_PQ X_PQ Y_PQ` of two symmetric matrices held as lower triangles, the
/// column-block sums folded in block order.
fn lower_dot(x: &Array2<f64>, y: &Array2<f64>) -> f64 {
    let naux = x.nrows();
    let starts: Vec<usize> = (0..naux).step_by(J_COL_BLOCK).collect();
    let block_sums: Vec<f64> = starts
        .par_iter()
        .map(|&q0| {
            let q1 = (q0 + J_COL_BLOCK).min(naux);
            tile_dot(&x.slice(s![q0.., q0..q1]), &y.slice(s![q0.., q0..q1]))
        })
        .collect();
    block_sums.iter().sum()
}

/// Occupied orbitals per weighted copy of `B`, a power of two: the `J` sum
/// runs in blocks of this many, counted from the first orbital of a panel.
fn weighted_orbitals(naux: usize, nvir: usize) -> usize {
    let most = (naux.max(WEIGHTED_MIN_COLS) / nvir.max(1)).max(1);
    1 << most.ilog2()
}

/// Occupied orbitals per block of the factors `shapes` (`(naux, nocc, nvir)`):
/// a multiple of every spin's `J` block and of [`ROW_GRID`]. Panels of whole
/// blocks change neither the factors nor the sums.
fn panel_grid(shapes: &[(usize, usize, usize)]) -> usize {
    // All powers of two, so the largest is a multiple of the others.
    let steps = shapes
        .iter()
        .map(|&(naux, _, v)| weighted_orbitals(naux, v));
    steps.fold(ROW_GRID, usize::max)
}

/// Bytes one quadrature point holds in [`opposite_spin_energy`]: one `naux²`
/// matrix per spin and one weighted copy. `shapes` are `(naux, nocc, nvir)`.
fn point_bytes(shapes: &[(usize, usize, usize)]) -> usize {
    let squares = shapes
        .iter()
        .map(|&(naux, _, _)| naux.saturating_mul(naux))
        .fold(0usize, usize::saturating_add);
    let copy = shapes
        .iter()
        .map(|&(naux, o, v)| {
            naux.saturating_mul(weighted_orbitals(naux, v).min(o))
                .saturating_mul(v)
        })
        .max()
        .unwrap_or(0);
    squares.saturating_add(copy).saturating_mul(8)
}

/// Adds `Σ_ia b[P,ia] b[Q,ia] (occ[i] vir[a])²` to the lower triangle
/// (column blocks of `J_COL_BLOCK`, diagonal tiles whole) of `j`, in blocks of
/// [`weighted_orbitals`]. `b` is `(naux, occ.len()·vir.len())`.
fn accumulate_j(b: &ArrayView2<'_, f64>, occ: &[f64], vir: &[f64], j: &mut Array2<f64>) {
    let (naux, nv) = (b.nrows(), vir.len());
    let step = weighted_orbitals(naux, nv);
    let mut buf = vec![0.0f64; naux * step.min(occ.len()) * nv];
    for (k, w) in occ.chunks(step).enumerate() {
        let (c0, cols) = (k * step * nv, w.len() * nv);
        let buf = &mut buf[..naux * cols];
        buf.par_chunks_mut(cols).enumerate().for_each(|(p, dst)| {
            let row = b.slice(s![p, c0..c0 + cols]);
            let row = row.as_slice().expect("B rows are contiguous");
            for ((d, r), &oi) in dst.chunks_mut(nv).zip(row.chunks(nv)).zip(w) {
                for ((x, &y), va) in d.iter_mut().zip(r).zip(vir) {
                    *x = y * (oi * va);
                }
            }
        });
        let bt = ArrayView2::from_shape((naux, cols), &*buf).expect("the weighted copy");
        j.axis_chunks_iter_mut(Axis(1), J_COL_BLOCK)
            .into_par_iter()
            .enumerate()
            .for_each(|(k, mut tile)| {
                let (q0, n) = (k * J_COL_BLOCK, tile.ncols());
                general_mat_mul(
                    1.0,
                    &bt.slice(s![q0.., ..]),
                    &bt.slice(s![q0..q0 + n, ..]).t(),
                    1.0,
                    &mut tile.slice_mut(s![q0.., ..]),
                );
            });
    }
}

/// `E_OS = -Σ_k w_k Σ_PQ J^first_PQ(t_k) J^last_PQ(t_k)` from the dressed
/// factors `b` as occupied panels (one row per occupied orbital, each panel
/// the aux-major block `(naux, n·nvir)`, as [`crate::mo_factors::ov_panels`]
/// builds them) and the matching `(occupied, virtual)` orbital energies: one
/// entry for a closed shell, two (alpha, beta) for an open one.
///
/// `wave` quadrature points are accumulated per read of the factors; it
/// changes no bit, and neither does the tier, nor the panel height among
/// multiples of the `J` block (`weighted_orbitals`).
pub fn opposite_spin_energy(
    b: &mut [Panels<'_>],
    eps: &[(&[f64], &[f64])],
    points: &[f64],
    weights: &[f64],
    wave: usize,
) -> Result<f64, FerricError> {
    let bad = |m: String| Err(FerricError::General(format!("opposite-spin Laplace: {m}")));
    if b.len() != eps.len() || !(1..=2).contains(&b.len()) || points.len() != weights.len() {
        return bad(format!(
            "{} factors, {} spins, {} points and {} weights",
            b.len(),
            eps.len(),
            points.len(),
            weights.len()
        ));
    }
    if eps.iter().any(|(o, v)| o.is_empty() || v.is_empty()) {
        // One spin without an occupied or a virtual orbital: no pair at all.
        return Ok(0.0);
    }
    let naux = b[0].cols() / eps[0].1.len();
    for (f, (occ, vir)) in b.iter().zip(eps) {
        if f.rows() != occ.len() || f.cols() != naux * vir.len() {
            return bad(format!(
                "a factor of {} x {} for {} occupied, {} virtual and {naux} auxiliary functions",
                f.rows(),
                f.cols(),
                occ.len(),
                vir.len()
            ));
        }
    }
    let mut energy = 0.0;
    let wave = wave.max(1);
    for (ts, ws) in points.chunks(wave).zip(weights.chunks(wave)) {
        // Per point, one lower triangle per spin.
        let mut js: Vec<Vec<Array2<f64>>> = ts
            .iter()
            .map(|_| b.iter().map(|_| Array2::zeros((naux, naux))).collect())
            .collect();
        for (spin, (factor, &(occ, vir))) in b.iter_mut().zip(eps).enumerate() {
            // e^{-t(ε_a - ε_i)/2} = occ_w[i] · vir_w[a] on each factor.
            let weigh = |t: f64, e: &[f64], sign: f64| -> Vec<f64> {
                e.iter().map(|&e| (sign * 0.5 * t * e).exp()).collect()
            };
            let w: Vec<(Vec<f64>, Vec<f64>)> = ts
                .iter()
                .map(|&t| (weigh(t, occ, 1.0), weigh(t, vir, -1.0)))
                .collect();
            factor.for_each_panel(|i0, panel| {
                let n = panel.nrows();
                let flat = panel.as_slice().expect("a whole panel is contiguous");
                let block = ArrayView2::from_shape((naux, n * vir.len()), flat)
                    .map_err(|e| FerricError::General(format!("B(P|ia) panel shape: {e}")))?;
                js.par_iter_mut().zip(&w).for_each(|(j, (occ_w, vir_w))| {
                    accumulate_j(&block, &occ_w[i0..i0 + n], vir_w, &mut j[spin]);
                });
                Ok(())
            })?;
        }
        for (j, &w) in js.iter().zip(ws) {
            energy -= w * lower_dot(&j[0], &j[j.len() - 1]);
        }
    }
    Ok(energy)
}

/// One spin's active occupied and retained virtual orbitals.
pub(crate) struct OsSpin {
    c_occ: Array2<f64>,
    c_vir: Array2<f64>,
    /// Every occupied energy, frozen core included, in orbital order.
    eps_occ_all: Vec<f64>,
    frozen_core: usize,
    eps_vir: Vec<f64>,
}

impl OsSpin {
    fn is_empty(&self) -> bool {
        self.c_occ.ncols() == 0 || self.c_vir.ncols() == 0
    }

    fn eps(&self) -> (&[f64], &[f64]) {
        (&self.eps_occ_all[self.frozen_core..], &self.eps_vir)
    }

    fn shape(&self, naux: usize) -> (usize, usize, usize) {
        (naux, self.c_occ.ncols(), self.c_vir.ncols())
    }
}

/// `c` and `eps` without the zero columns of a basis with dropped linear
/// dependences. The semi-canonical rotation of an ROHF reference can move them
/// off the end, so they are found by value: a normalized orbital has a
/// coefficient far above `1e-10` in any usable basis, and a dropped column is
/// zero to round-off.
fn retained(c: Array2<f64>, eps: &[f64]) -> (Array2<f64>, Vec<f64>) {
    let keep: Vec<usize> = (0..c.ncols())
        .filter(|&a| c.column(a).iter().any(|x| x.abs() > 1e-10))
        .collect();
    if keep.len() == c.ncols() {
        return (c, eps.to_vec());
    }
    let kept = Array2::from_shape_fn((c.nrows(), keep.len()), |(m, a)| c[[m, keep[a]]]);
    (kept, keep.iter().map(|&a| eps[a]).collect())
}

/// The spin list of `scf`: one entry for a restricted reference, alpha and
/// beta for a UHF-shaped one.
fn spin_list(
    mol: &Molecule,
    obs: &PreparedBasis,
    scf: &ScfResult,
    frozen_core: usize,
) -> Result<Vec<OsSpin>, FerricError> {
    if matches!(scf.spin, Spin::Restricted) {
        let ((_, nvir, _, nocc_total), c_occ, c_vir) =
            crate::rimp2::active_mo_blocks(mol, obs, scf, frozen_core)?;
        let eps = scf.eps_r();
        return Ok(vec![OsSpin {
            c_occ,
            c_vir,
            eps_occ_all: eps[..nocc_total].to_vec(),
            frozen_core,
            eps_vir: eps[nocc_total..nocc_total + nvir].to_vec(),
        }]);
    }
    [true, false]
        .into_iter()
        .map(|alpha| {
            let ov = crate::rimp2::spin_ov_blocks(mol, obs, scf, frozen_core, alpha)?;
            let eps = if alpha { scf.eps_a() } else { scf.eps_b() };
            let (c_vir, eps_vir) = retained(ov.c_vir, &eps[ov.nocc_total..]);
            Ok(OsSpin {
                c_occ: ov.c_occ,
                c_vir,
                eps_occ_all: eps[..ov.nocc_total].to_vec(),
                frozen_core,
                eps_vir,
            })
        })
        .collect()
}

const LABEL: &str = "Laplace SOS-MP2";

/// Where the factors live, the budget their AO source is built at, and how
/// many quadrature points share one read of the factors.
struct SosPlan {
    ov: OvStorePlan,
    source_budget: usize,
    wave: usize,
    /// Points the plan's own charge covers.
    group: usize,
}

impl SosPlan {
    /// The factors beside one point's matrices; when they do not fit whole, a
    /// quarter of the budget goes to more points per read (each further read
    /// is a pass over the disk, or over the integrals).
    fn decide(
        shapes: &[(usize, usize, usize)],
        npoints: usize,
        src: OvSource,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let per_point = point_bytes(shapes);
        let grid = panel_grid(shapes);
        let at = |group: usize| -> Result<Self, FerricError> {
            let beside = per_point.saturating_mul(group);
            let (ov, source_budget) =
                OvStorePlan::decide_on_grid(LABEL, shapes, beside, grid, budget)?
                    .beside_source(src, budget)?;
            let wave = group.saturating_mul(ov.width.width).min(npoints);
            Ok(Self {
                ov,
                source_budget,
                wave,
                group,
            })
        };
        let one = at(1)?;
        let whole = one
            .ov
            .residency
            .iter()
            .zip(shapes)
            .all(|(r, s)| r.panel_rows >= s.1);
        let group = (budget / 4 / per_point.max(1)).min(npoints);
        if whole || group <= one.wave {
            return Ok(one);
        }
        // More points must not cut the panels below one block, which would
        // move the bits.
        let block = grid.min(shapes.iter().map(|s| s.1).max().unwrap_or(1));
        let more = at(group)
            .ok()
            .filter(|p| p.ov.panel_rows() >= block.min(one.ov.panel_rows()));
        Ok(more.unwrap_or(one))
    }

    /// Record how the factors were cut: the least budget that holds one block
    /// is one point beside three panels of it.
    fn note(&self, shapes: &[(usize, usize, usize)], explicit: Option<usize>) {
        let grid = panel_grid(shapes);
        let nocc = shapes.iter().map(|s| s.1).max().unwrap_or(1);
        let row = shapes
            .iter()
            .map(|&(naux, _, v)| naux.saturating_mul(v).saturating_mul(8))
            .fold(0usize, usize::saturating_add);
        let block = row.saturating_mul(3 * grid.min(nocc));
        note_grid_panels(
            "laplace-sos-occupied-panels",
            explicit,
            (self.ov.panel_rows(), grid, nocc),
            point_bytes(shapes).saturating_add(block),
        );
    }

    /// [`decide`](Self::decide); where `budget` does not hold one quadrature
    /// point beside the narrowest panels, the plan of the least budget that
    /// does, with a warning: the run goes over instead of being refused, except
    /// under `storage = "memory"`, which asks for the factors whole.
    fn decide_or_least(
        shapes: &[(usize, usize, usize)],
        npoints: usize,
        src: OvSource,
        budget: usize,
    ) -> Result<Self, FerricError> {
        let refusal = match Self::decide(shapes, npoints, src, budget) {
            Ok(plan) => return Ok(plan),
            Err(e) => e,
        };
        if storage_policy()? == StoragePolicy::Memory {
            return Err(refusal);
        }
        let row = shapes
            .iter()
            .map(|&(naux, _, v)| naux.saturating_mul(v).saturating_mul(8))
            .fold(0usize, usize::saturating_add);
        for panels in [4, 8, 16] {
            let least = point_bytes(shapes).saturating_add(row.saturating_mul(panels));
            if least <= budget {
                continue;
            }
            if let Ok(plan) = Self::decide(shapes, npoints, src, least) {
                eprintln!(
                    "ferric WARNING [{LABEL}]: one quadrature point beside the narrowest \
                     B(P|ia) panels takes {:.4} GB, over the {:.4} GB memory budget; running at \
                     that size",
                    least as f64 / 1e9,
                    budget as f64 / 1e9
                );
                return Ok(plan);
            }
        }
        Err(refusal)
    }
}

/// The unscaled opposite-spin energy of a restricted, unrestricted or
/// restricted-open reference; see
/// [`LaplaceMp2::compute_sos_mo`]. `settings` gives the number of quadrature
/// points and the budget. Also returns the quadrature it fitted, `None` when a
/// spin has no occupied or no virtual orbital and nothing was integrated.
pub(crate) fn reference_energy(
    mol: &Molecule,
    obs: &PreparedBasis,
    dfbs: &PreparedBasis,
    op: Operator,
    scf: &ScfResult,
    frozen_core: usize,
    settings: &LaplaceMp2,
) -> Result<(f64, Option<LaplaceQuadrature>), FerricError> {
    let semi = ferric_scf::semicanonical::unrestricted_reference(mol, scf)?;
    let spins = spin_list(mol, obs, &semi, frozen_core)?;
    if spins.iter().any(OsSpin::is_empty) {
        // No opposite-spin pair (the hydrogen atom). `n_quad` is still
        // validated, so a bad value is an error on every system.
        LaplaceQuadrature::new(settings.n_quad, 1.0, 1.0)?;
        return Ok((0.0, None));
    }
    // Over all occupied orbitals, frozen core included: a superset of the
    // correlated denominators, the range the closed-shell grids are fitted to.
    let ranges: Vec<(&[f64], &[f64])> = spins
        .iter()
        .map(|s| (s.eps_occ_all.as_slice(), s.eps_vir.as_slice()))
        .collect();
    let (ymin, ymax) = opposite_spin_range(&ranges)?;
    let quad = LaplaceQuadrature::new(settings.n_quad, ymin, ymax)?;

    let naux = dfbs.nbasis();
    let budget = crate::rimp2::eri3_budget_bytes(settings.memory_budget_bytes);
    let shapes: Vec<_> = spins.iter().map(|s| s.shape(naux)).collect();
    let nov: usize = shapes.iter().map(|&(_, o, v)| o * v).sum();
    // The chunk k-blocks the dressing sum: from the numeric budget.
    let stream = crate::rimp2::mo_stream_budget(settings.memory_budget_bytes, naux, nov);
    let chunk = crate::rimp2::mo_stream_chunk_for(nov, stream);
    let src = OvSource {
        naux,
        nao: obs.nbasis(),
        chunk,
    };
    let plan = SosPlan::decide_or_least(&shapes, quad.points.len(), src, budget)?;
    plan.note(&shapes, settings.memory_budget_bytes);
    let _charge = plan
        .ov
        .charge("Laplace SOS-MP2 B(P|ia), J(t) of one read's points");
    let _more_points = crate::rimp2::charge_mo_side_soft(
        "Laplace SOS-MP2 J(t) of the further points",
        point_bytes(&shapes).saturating_mul(plan.wave.saturating_sub(plan.group)),
    );

    let (src_op, dress) =
        crate::omega_ri::fit_dressing(&crate::rimp2::RiFit::Coulomb, op, dfbs, budget)?;
    let source = std::cell::RefCell::new(Some(
        ferric_integrals::three_index_source::ThreeIndexSource::build(
            src_op,
            obs,
            dfbs,
            plan.source_budget,
        )?,
    ));
    let pairs: Vec<MoPair<'_>> = spins
        .iter()
        .map(|s| MoPair::on_left_grid(&s.c_occ, &s.c_vir, panel_grid(&shapes)))
        .collect();
    let mut b = ov_panels(
        &source,
        &dress,
        &pairs,
        chunk,
        &plan.ov.residency,
        "Laplace SOS-MP2 B(P|ia) occupied panels",
    )?;
    if b.iter().all(|f| f.tier() != Tier::Recompute) {
        drop(source.borrow_mut().take());
    }
    let eps: Vec<(&[f64], &[f64])> = spins.iter().map(OsSpin::eps).collect();
    let energy = opposite_spin_energy(&mut b, &eps, &quad.points, &quad.weights, plan.wave)?;
    Ok((energy, Some(quad)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::laplace::{laplace_sos_mp2, SosFormulation, SosMp2Config};
    use crate::rimp2::store_tests::{with_policy, POLICY};
    use crate::rimp2::RiMp2Config;
    use crate::u_rimp2::u_ri_mp2;
    use ferric_core::basis;
    use ferric_core::parallel::ParallelContext;
    use ferric_scf::rhf::{solve_rhf, RhfConfig};
    use ferric_scf::rohf::solve_rohf;
    use ferric_scf::screening::SchwarzBounds;
    use ferric_scf::uhf::solve_uhf;
    use ferric_tensors::store::Residency;

    const WATER: &str = "3\n\nO 0 0 0.11779\nH 0 0.755453 -0.471161\nH 0 -0.755453 -0.471161\n";
    const OH: &str = "2\n\nO 0 0 0\nH 0 0 0.97\n";

    struct Sys {
        mol: Molecule,
        obs: PreparedBasis,
        dfbs: PreparedBasis,
        bounds: SchwarzBounds,
    }

    impl Sys {
        fn new(xyz: &str, mult: usize, obs: &str) -> Self {
            let mol = Molecule::parse_xyz(xyz, 0, mult).unwrap();
            let prep = |b: &str| PreparedBasis::new(&mol, &basis::bundled(b).unwrap()).unwrap();
            let (obs, dfbs) = (prep(obs), prep("cc-pvdz-ri"));
            let bounds = SchwarzBounds::compute(Operator::coulomb(), &obs).unwrap();
            Sys {
                mol,
                obs,
                dfbs,
                bounds,
            }
        }

        fn cfg() -> RhfConfig {
            RhfConfig::default()
                .with_max_iter(200)
                .with_energy_conv(1e-11)
                .with_density_conv(1e-9)
        }

        fn uhf(&self) -> ScfResult {
            let ctx = ParallelContext::default();
            solve_uhf(&ctx, &self.mol, &self.obs, &self.bounds, &Self::cfg()).unwrap()
        }

        fn rohf(&self) -> ScfResult {
            solve_rohf(
                &ParallelContext::default(),
                &self.mol,
                &self.obs,
                Operator::coulomb(),
                &self.bounds,
                &Self::cfg(),
            )
            .unwrap()
        }

        fn rhf(&self) -> ScfResult {
            solve_rhf(
                &ParallelContext::default(),
                &self.mol,
                &self.obs,
                Operator::coulomb(),
                &self.bounds,
                &Self::cfg(),
            )
            .unwrap()
        }

        fn sos(
            &self,
            scf: &ScfResult,
            n_quad: usize,
            budget: Option<usize>,
            form: SosFormulation,
        ) -> Result<f64, FerricError> {
            let cfg = SosMp2Config {
                c_os: 1.0,
                n_quad,
                memory_budget_bytes: budget,
                ..Default::default()
            };
            let op = Operator::coulomb();
            laplace_sos_mp2(&self.mol, &self.obs, &self.dfbs, op, scf, &cfg, form).map(|r| r.e_os)
        }

        /// The opposite-spin component of U-RI-MP2: canonical denominators,
        /// no Laplace transform.
        fn e_ab(&self, scf: &ScfResult) -> f64 {
            let cfg = RiMp2Config::default();
            let op = Operator::coulomb();
            u_ri_mp2(&self.mol, &self.obs, &self.dfbs, op, scf, &cfg)
                .unwrap()
                .components
                .e_ab
        }
    }

    /// `sup |1/x − Σ w e^{-tx}|` on a dense logarithmic grid of `[lo, hi]`.
    fn sup_error(points: &[f64], weights: &[f64], lo: f64, hi: f64) -> f64 {
        let n = 20_000;
        (0..=n)
            .map(|k| {
                let x = lo * (hi / lo).powf(k as f64 / n as f64);
                let sum: f64 = points
                    .iter()
                    .zip(weights)
                    .map(|(&t, &w)| w * (-t * x).exp())
                    .sum();
                (1.0 / x - sum).abs()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn the_range_spans_the_mixed_spin_denominators() {
        // Alpha: gap 0.7, spread 21.5. Beta: gap 0.3, spread 25.0 (unsorted).
        let (oa, va): (&[f64], &[f64]) = (&[-20.0, -0.9, -0.5], &[0.2, 1.5]);
        let (ob, vb): (&[f64], &[f64]) = (&[-0.6, -21.0], &[4.0, -0.3, 1.0]);
        let (lo, hi) = opposite_spin_range(&[(oa, va), (ob, vb)]).unwrap();
        let mut x: Vec<f64> = Vec::new();
        for &i in oa {
            for &a in va {
                for &j in ob {
                    for &b in vb {
                        x.push(a + b - i - j);
                    }
                }
            }
        }
        let min = x.iter().copied().fold(f64::INFINITY, f64::min);
        let max = x.iter().copied().fold(0.0, f64::max);
        assert!((lo - min).abs() < 1e-14 && (hi - max).abs() < 1e-13);

        // Alpha alone gives [1.4, 43], which misses both ends; the grid fitted
        // to it is worse than the one fitted to the mixed-spin range where the
        // energy's denominators are.
        let (la, ha) = opposite_spin_range(&[(oa, va)]).unwrap();
        assert!(la > min && ha < max);
        let right = LaplaceQuadrature::new(7, lo, hi).unwrap();
        let wrong = LaplaceQuadrature::new(7, la, ha).unwrap();
        let err = |q: &LaplaceQuadrature| sup_error(&q.points, &q.weights, lo, hi);
        assert!(
            err(&wrong) > 10.0 * err(&right),
            "{:e} vs {:e}",
            err(&wrong),
            err(&right)
        );

        // The closed shell is the one-entry list, equal to alpha = beta.
        let twice = opposite_spin_range(&[(oa, va), (oa, va)]).unwrap();
        assert_eq!((la, ha), twice);
        assert_eq!((la, ha), (2.0 * (0.2 - -0.5), 2.0 * (1.5 - -20.0)));

        // No excitation, no positive gap, no spin.
        assert!(opposite_spin_range(&[(oa, va), (&[][..], vb)]).is_err());
        assert!(opposite_spin_range(&[(va, oa)]).is_err());
        assert!(opposite_spin_range(&[(&va[..1], &va[..1])]).is_err());
        assert!(opposite_spin_range(&[]).is_err());
    }

    /// The kernel against the explicit four-index sum at fixed grid points,
    /// for two spins of different shape and for one, at every tier, panel
    /// height and wave. The sizes cross a `J` column block (naux > 128) and a
    /// weighted copy (nocc·nvir > 1024).
    #[test]
    fn the_kernel_is_the_four_index_sum_at_any_tier_panel_and_wave() {
        let naux = 150;
        let mut seed = 11u64;
        let mut r = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        let shapes = [(13usize, 100usize), (4, 107)];
        let b: Vec<Array2<f64>> = shapes
            .iter()
            .map(|&(o, v)| Array2::from_shape_fn((naux, o * v), |_| r()))
            .collect();
        let energies: Vec<(Vec<f64>, Vec<f64>)> = shapes
            .iter()
            .map(|&(o, v)| {
                (
                    (0..o).map(|i| -2.0 + 0.1 * i as f64).collect(),
                    (0..v).map(|a| 0.2 + 0.03 * a as f64).collect(),
                )
            })
            .collect();
        let (points, weights) = ([0.05, 0.3, 1.1], [0.1, 0.4, 1.3]);
        let direct = |s: usize, q: usize| -> f64 {
            let g = b[s].t().dot(&b[q]);
            let x = |s: usize| {
                let (occ, vir) = &energies[s];
                let mut x: Vec<f64> = Vec::new();
                for i in occ {
                    x.extend(vir.iter().map(|a| a - i));
                }
                x
            };
            let (xs, xq) = (x(s), x(q));
            let mut e = 0.0;
            for ((ia, jb), &v) in g.indexed_iter() {
                for (&t, &w) in points.iter().zip(&weights) {
                    e -= w * v * v * (-t * (xs[ia] + xq[jb])).exp();
                }
            }
            e
        };
        let panels = |s: usize, tier: Tier, panel_rows: usize| -> Panels<'_> {
            let (o, v) = shapes[s];
            let bs = &b[s];
            let fill = move |i0: usize, mut p: ndarray::ArrayViewMut2<'_, f64>| {
                let n = p.nrows();
                let part = bs.slice(s![.., i0 * v..(i0 + n) * v]);
                for (x, &y) in p.iter_mut().zip(part.iter()) {
                    *x = y;
                }
                Ok(())
            };
            Panels::build(o, naux * v, "test", &Residency { tier, panel_rows }, fill).unwrap()
        };
        for spins in [vec![0usize, 1], vec![0]] {
            let want = direct(spins[0], spins[spins.len() - 1]);
            assert!(want.abs() > 1.0, "a visible energy: {want}");
            let eps: Vec<(&[f64], &[f64])> = spins
                .iter()
                .map(|&s| (energies[s].0.as_slice(), energies[s].1.as_slice()))
                .collect();
            // Whole and in panels of one `J` block (8 orbitals): the same bits.
            assert_eq!(weighted_orbitals(naux, 100), 8);
            let mut in_blocks: Option<u64> = None;
            for height in [13usize, 8, 5, 1] {
                let mut first: Option<u64> = None;
                for tier in [Tier::Memory, Tier::Disk, Tier::Recompute] {
                    for wave in [1usize, 2, 3] {
                        let mut f: Vec<_> =
                            spins.iter().map(|&s| panels(s, tier, height)).collect();
                        let e =
                            opposite_spin_energy(&mut f, &eps, &points, &weights, wave).unwrap();
                        // Every term is of one sign, so the relative rounding
                        // error is at most that of the longest summation, the
                        // 1300 · 1300 · 3 terms of the direct sum times u.
                        assert!(
                            (e - want).abs() < 6e-10 * want.abs(),
                            "{spins:?} height {height} {tier:?} wave {wave}: {e} vs {want}"
                        );
                        assert_eq!(e.to_bits(), *first.get_or_insert(e.to_bits()));
                        if height >= 8 {
                            let whole = *in_blocks.get_or_insert(e.to_bits());
                            assert_eq!(e.to_bits(), whole, "height {height} moves a bit");
                        }
                    }
                }
            }
        }
        // Two spins are not the closed-shell formula of the first.
        assert!((direct(0, 1) - direct(0, 0)).abs() > 1e-2 * direct(0, 0).abs());
    }

    /// Every budget that holds a block of the panel grid beside one point gives
    /// panels of whole blocks, whatever else it leaves room for, and budgets
    /// below that narrower ones.
    #[test]
    fn panels_are_whole_blocks_at_every_budget_that_holds_one() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let shapes = [(900usize, 200usize, 150usize), (900, 190, 160)];
        let grid = panel_grid(&shapes);
        assert_eq!(grid, ROW_GRID);
        let src = OvSource {
            naux: 900,
            nao: 230,
            chunk: 256,
        };
        let row = 8 * 900 * (150 + 160);
        let one_block = point_bytes(&shapes) + 3 * grid * row;
        let mut heights = std::collections::BTreeSet::new();
        for k in 0..60 {
            let budget = one_block + k * 5 * row / 2;
            let h = SosPlan::decide(&shapes, 7, src, budget)
                .unwrap()
                .ov
                .panel_rows();
            assert!(h == 200 || h.is_multiple_of(grid), "{h} at {budget}");
            heights.insert(h);
        }
        assert!(heights.len() > 2, "vacuous: {heights:?}");
        let below = SosPlan::decide(&shapes, 7, src, one_block - 3 * row).unwrap();
        assert!(below.ov.panel_rows() < grid);
    }

    /// UHF: the opposite-spin component of U-RI-MP2 within the error of the
    /// quadrature, at 3, 5 and 7 points. Every term of `E_OS` has one sign, so
    /// a grid whose worst error on `[ymin, ymax]` is `δ` moves the energy by at
    /// most `δ Σ g² ≤ δ ymax |E_OS|`.
    #[test]
    fn uhf_matches_the_opposite_spin_u_ri_mp2_energy_and_converges() {
        let sys = Sys::new(OH, 2, "cc-pvdz");
        let uhf = sys.uhf();
        let want = sys.e_ab(&uhf);
        assert!(want < -1e-2, "a visible correlation energy: {want}");
        let ((oa, va), (ob, vb)) = (uhf.eps_a().split_at(5), uhf.eps_b().split_at(4));
        let (lo, hi) = opposite_spin_range(&[(oa, va), (ob, vb)]).unwrap();
        assert_ne!((lo, hi), opposite_spin_range(&[(oa, va)]).unwrap());
        let mut bars = Vec::new();
        for n_quad in [3, 5, 7] {
            let got = sys.sos(&uhf, n_quad, None, SosFormulation::Mo).unwrap();
            let q = LaplaceQuadrature::new(n_quad, lo, hi).unwrap();
            let bar = 1.01 * sup_error(&q.points, &q.weights, lo, hi) * hi * want.abs() + 1e-11;
            eprintln!("OH n_quad={n_quad}: {got:.12} vs {want:.12}, bar {bar:.2e}");
            assert!((got - want).abs() <= bar, "{got} vs {want}, bar {bar:.2e}");
            bars.push((bar, (got - want).abs()));
        }
        assert!(bars[2].0 < bars[1].0 && bars[1].0 < bars[0].0, "{bars:?}");
        assert!(bars[2].1 < bars[0].1 && bars[2].1 < 1e-5, "{bars:?}");
    }

    /// ROHF: the doubles term on the semi-canonical orbitals, the same
    /// orbitals U-RI-MP2 uses, and a different number from UHF.
    #[test]
    fn rohf_is_the_doubles_term_on_semicanonical_orbitals() {
        let sys = Sys::new(OH, 2, "cc-pvdz");
        let rohf = sys.rohf();
        let want = sys.e_ab(&rohf);
        let got = sys.sos(&rohf, 7, None, SosFormulation::Mo).unwrap();
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        let uhf = sys.sos(&sys.uhf(), 7, None, SosFormulation::Mo).unwrap();
        assert!((uhf - got).abs() > 1e-6, "UHF {uhf}, ROHF {got}");
    }

    /// The total on ROHF holds the singles energy of SCS-MP2 at the same
    /// coefficients, unscaled and with the same frozen core; that on UHF has
    /// none. Catches: a ROHF total of the doubles alone.
    #[test]
    fn rohf_total_includes_the_singles_of_scs_mp2() {
        use crate::scs::{scs_mp2, ScsMp2Config};
        let sys = Sys::new(OH, 2, "cc-pvdz");
        let (rohf, uhf) = (sys.rohf(), sys.uhf());
        for frozen_core in [0, 1] {
            let sos = |scf: &ScfResult| {
                let cfg = SosMp2Config {
                    c_os: 1.3,
                    n_quad: 7,
                    frozen_core,
                    ..Default::default()
                };
                let (op, form) = (Operator::coulomb(), SosFormulation::Mo);
                laplace_sos_mp2(&sys.mol, &sys.obs, &sys.dfbs, op, scf, &cfg, form).unwrap()
            };
            let cfg = ScsMp2Config {
                c_os: 1.3,
                c_ss: 0.0,
                frozen_core,
                ..Default::default()
            };
            let scs = scs_mp2(&sys.mol, &sys.obs, &sys.dfbs, &rohf, &cfg).unwrap();
            let got = sos(&rohf);
            let singles = got.e_singles.expect("a ROHF reference").total();
            assert!(singles < -1e-4, "vacuous: {singles}");
            assert_eq!(singles, scs.e_singles.unwrap().total());
            assert_eq!(got.total_energy, rohf.energy + got.sos_corr + singles);
            // The doubles differ by the quadrature error only.
            let (l, c) = (got.total_energy, scs.total_energy);
            assert!((l - c).abs() < 1.3e-5, "{l} vs {c}");

            let u = sos(&uhf);
            assert!(u.e_singles.is_none());
            assert_eq!(u.total_energy, uhf.energy + u.sos_corr);
        }
    }

    /// UHF on a closed shell gives the restricted energy; the other
    /// formulations refuse a UHF reference.
    #[test]
    fn uhf_on_a_closed_shell_is_the_restricted_energy() {
        let sys = Sys::new(WATER, 1, "6-31g");
        let (uhf, rhf) = (sys.uhf(), sys.rhf());
        for n_quad in [3, 7] {
            let u = sys.sos(&uhf, n_quad, None, SosFormulation::Mo).unwrap();
            let r = sys.sos(&rhf, n_quad, None, SosFormulation::Mo).unwrap();
            assert!((u - r).abs() < 1e-8, "UHF {u} vs RHF {r}");
        }
        for form in [
            SosFormulation::Ao,
            SosFormulation::AoSparse(8.0),
            SosFormulation::Local(8.0),
        ] {
            let e = sys.sos(&uhf, 7, None, form).unwrap_err().to_string();
            assert!(e.contains("closed-shell"), "{e}");
        }
    }

    /// The hydrogen atom has no opposite-spin pair; a bad `n_quad` is still
    /// refused.
    #[test]
    fn an_empty_spin_channel_gives_zero() {
        let sys = Sys::new("1\n\nH 0 0 0\n", 2, "cc-pvdz");
        let uhf = sys.uhf();
        assert_eq!(sys.sos(&uhf, 7, None, SosFormulation::Mo).unwrap(), 0.0);
        assert!(sys.sos(&uhf, 4, None, SosFormulation::Mo).is_err());
    }

    /// The whole driver, open and closed shell: the same bits in memory, on
    /// disk and recomputed.
    #[test]
    fn the_driver_gives_the_same_bits_at_every_tier() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let open = Sys::new(OH, 2, "cc-pvdz");
        let closed = Sys::new(WATER, 1, "6-31g");
        for (sys, scf) in [(&open, open.uhf()), (&closed, closed.rhf())] {
            let run = |p| {
                with_policy(p, || {
                    sys.sos(&scf, 7, None, SosFormulation::Mo)
                        .unwrap()
                        .to_bits()
                })
            };
            let mem = run(StoragePolicy::Memory);
            assert_eq!(run(StoragePolicy::Disk), mem);
            assert_eq!(run(StoragePolicy::Recompute), mem);
        }
    }

    /// A budget the dense AO formulation refuses, and which does not hold the
    /// factor whole: the MO formulation runs in narrow panels off memory and
    /// gives the energy of an ample budget, to rounding.
    #[test]
    fn a_budget_the_ao_formulation_refuses_runs_in_panels() {
        let _g = POLICY.lock().unwrap_or_else(|e| e.into_inner());
        let sys = Sys::new(WATER, 1, "cc-pvdz");
        let rhf = sys.rhf();
        let (naux, nao) = (sys.dfbs.nbasis(), sys.obs.nbasis());
        let shapes = [(naux, 5, nao - 5)];
        let row = 8 * naux * (nao - 5);
        let budget = point_bytes(&shapes) + 4 * row;
        let src = OvSource {
            naux,
            nao,
            chunk: crate::rimp2::mo_stream_chunk_for(5 * (nao - 5), budget),
        };
        let plan = SosPlan::decide(&shapes, 7, src, budget).unwrap();
        assert!(plan.ov.residency[0].panel_rows < 5);
        assert_ne!(plan.ov.residency[0].tier, Tier::Memory);
        assert!(plan.ov.floor_bytes <= budget);

        let refused = sys
            .sos(&rhf, 7, Some(budget), SosFormulation::Ao)
            .unwrap_err()
            .to_string();
        assert!(refused.contains("AO path needs"), "{refused}");
        let tight = sys.sos(&rhf, 7, Some(budget), SosFormulation::Mo).unwrap();
        let ample = sys.sos(&rhf, 7, None, SosFormulation::Mo).unwrap();
        assert!((tight - ample).abs() < 1e-11, "{tight} vs {ample}");

        // Below one quadrature point: the least plan runs, no refusal, unless
        // the factors were asked for in memory.
        let below = point_bytes(&shapes) / 2;
        assert!(SosPlan::decide(&shapes, 7, src, below).is_err());
        let least = sys.sos(&rhf, 7, Some(below), SosFormulation::Mo).unwrap();
        assert!((least - ample).abs() < 1e-11, "{least} vs {ample}");
        let forced = with_policy(StoragePolicy::Memory, || {
            sys.sos(&rhf, 7, Some(below), SosFormulation::Mo)
        });
        assert!(forced.is_err());
    }
}
