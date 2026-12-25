//! The fixed-density first-order AO matrices of the response: `∂S/∂x` and one
//! `∂F_σ/∂x|_D` per spin, for every nuclear coordinate `x`.
//!
//! They are the largest arrays of a Hessian with exact exchange: `3N·n²`
//! doubles each (`N` atoms, `n` basis functions), `1 + n_spin` of them. Both
//! are kept as row panels ([`ferric_tensors::store`]), row `x`, in memory or on
//! scratch disk. When they do not fit they are also built in panels, whole
//! atoms at a time: a pass over the derivative quartets keeps only the
//! coordinates of its panel. An element then sees the additions of the whole
//! build in the same order, so neither the tier nor the panel width changes a
//! bit. In `P` panels a quartet is evaluated once per panel its atoms are in,
//! at most `min(P, 4)` times.
//!
//! They are not recomputed on demand: a read costs the quartet pass again, and
//! the RI and XC terms added to them would have to be kept anyway, so
//! `storage = "recompute"` puts them on disk.

use super::*;
use crate::direct_jk::gc_rotation::RotatedJk;
use crate::gradient::deriv_walk::{shell_block_max_into, symmetrize_max};
use crate::gradient::Weight;
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan, F64_BYTES};
use ferric_core::memory::pool::{reserve_global, Reservation};
use ferric_tensors::store::{
    decide_all, memory_only_notice, PanelStore, Panels, Residency, StoreWant, Tier,
};
use ndarray::ArrayViewMut2;

/// Plan and trace labels of the two stores.
pub(super) const F1_LABEL: &str = "Hessian first-order Fock F^x [x][spin mn]";
pub(super) const S1_LABEL: &str = "Hessian overlap derivatives S^x [x][mn]";

/// The two-electron part of one spin's fixed-density first-order Fock matrix,
/// `G^x = J^x(coulomb) − k_scale·K^x(exchange)`: RHF `(D, D, ½)`; UHF spin σ
/// `(D_α + D_β, D_σ, 1)`.
#[derive(Clone, Copy)]
pub(super) struct FockSpec<'a> {
    pub(super) coulomb: &'a Array2<f64>,
    pub(super) exchange: &'a Array2<f64>,
    pub(super) k_scale: f64,
}

/// How a first-order Fock walk ([`first_order_ao`], [`deriv1_g_matrices`]) is
/// budgeted.
#[derive(Clone, Copy, Debug)]
pub(super) struct Fock1Budget {
    /// The run's memory budget when it is set.
    pub(super) explicit: Option<usize>,
    /// Band bytes of the walk's group partials ([`hessian_band_bytes`]).
    pub(super) band_bytes: usize,
    /// Charge the first-order matrices here; `false` when the caller has
    /// charged that phase already (the RI-K route's `reserve_cphf_phase`,
    /// which counts the Fock sets and their accumulators, `∂S/∂x` and `h1`).
    pub(super) charge_outputs: bool,
}

impl Fock1Budget {
    /// The run's band, charging the outputs unless `charged_by_caller`.
    pub(super) fn for_run(config: &RhfConfig, charged_by_caller: bool) -> Self {
        Fock1Budget {
            explicit: crate::rhf::set_three_index_budget(config.three_index_budget_bytes),
            band_bytes: hessian_band_bytes(config),
            charge_outputs: !charged_by_caller,
        }
    }

    /// No run in hand (piece tests): the env/auto budget, outputs charged.
    pub(super) fn unconfigured() -> Self {
        Fock1Budget {
            explicit: None,
            band_bytes: crate::reduce::default_band_bytes(),
            charge_outputs: true,
        }
    }

    /// `bytes` of `part` of the first-order plane, unless the caller did it.
    fn charge(&self, part: &str, bytes: usize) -> Result<Option<Reservation>, FerricError> {
        self.charge_outputs
            .then(|| reserve_global(&format!("{FOCK1_PLANE} {part}"), bytes))
            .transpose()
    }
}

/// `∂S/∂x` and the fixed-density first-order Fock matrices
/// `∂F_σ/∂x|_D = ∂h/∂x + G_σ^x` for every nuclear coordinate x (3N rows, each
/// matrix nbf × nbf, symmetric), one Fock set per [`FockSpec`].
/// PySCF: `make_h1` (`h1ao`; UHF `(h1aoa, h1aob)`) and the `s1ao` assembled in
/// `hess_elec` / `solve_mo1`.
pub(super) struct FirstOrderAo {
    nbf: usize,
    nspin: usize,
    /// Row `x`: `∂S/∂x`.
    s1: PanelStore,
    /// Row `x`: the spins' `∂F_σ/∂x`, one after the other.
    f1: PanelStore,
    /// The pool charge of the two stores (`None` when the caller's phase
    /// charge counts them), held as long as they are.
    _charge: Option<Reservation>,
}

/// The `nbf × nbf` matrices laid one after the other in `row`.
fn matrices(row: ndarray::ArrayView1<'_, f64>, nbf: usize) -> Vec<ArrayView2<'_, f64>> {
    let row = row.to_slice().expect("a store row is contiguous");
    row.chunks_exact(nbf * nbf)
        .map(|m| ArrayView2::from_shape((nbf, nbf), m).expect("nbf × nbf"))
        .collect()
}

impl FirstOrderAo {
    /// Nuclear coordinates, `3N`.
    pub(super) fn n_coords(&self) -> usize {
        self.s1.rows()
    }

    /// `F_spin^x += dm[x]`.
    pub(super) fn add(&mut self, spin: usize, dm: &[Array2<f64>]) -> Result<(), FerricError> {
        self.add_to(spin..spin + 1, dm)
    }

    /// `F^x += dm[x]` for every spin.
    pub(super) fn add_to_every_spin(&mut self, dm: &[Array2<f64>]) -> Result<(), FerricError> {
        self.add_to(0..self.nspin, dm)
    }

    fn add_to(
        &mut self,
        spins: std::ops::Range<usize>,
        dm: &[Array2<f64>],
    ) -> Result<(), FerricError> {
        let (nbf, sq) = (self.nbf, self.nbf * self.nbf);
        if dm.len() != self.f1.rows() || dm.iter().any(|m| m.dim() != (nbf, nbf)) {
            return Err(FerricError::General(format!(
                "Hessian first-order Fock: {} matrices to add for {} coordinates of {nbf} x {nbf}",
                dm.len(),
                self.f1.rows()
            )));
        }
        self.f1.for_each_panel_mut(|x0, mut panel| {
            for (mut row, m) in panel.rows_mut().into_iter().zip(&dm[x0..]) {
                for sp in spins.clone() {
                    let mut f = row
                        .slice_mut(s![sp * sq..(sp + 1) * sq])
                        .into_shape_with_order((nbf, nbf))
                        .expect("one matrix of a row");
                    f += m;
                }
            }
            Ok(())
        })
    }

    /// `f(∂S/∂x)`.
    pub(super) fn with_s1<R>(
        &self,
        x: usize,
        f: impl FnOnce(ArrayView2<'_, f64>) -> R,
    ) -> Result<R, FerricError> {
        self.s1.with_rows(
            x,
            1,
            &mut Vec::new(),
            |v| f(matrices(v.row(0), self.nbf)[0]),
        )
    }

    /// `f([∂F_σ/∂x; σ])`.
    pub(super) fn with_f1<R>(
        &self,
        x: usize,
        f: impl FnOnce(&[ArrayView2<'_, f64>]) -> R,
    ) -> Result<R, FerricError> {
        self.f1
            .with_rows(x, 1, &mut Vec::new(), |v| f(&matrices(v.row(0), self.nbf)))
    }

    /// `f(x, ∂S/∂x)` for every coordinate in order.
    pub(super) fn for_each_s1(
        &self,
        mut f: impl FnMut(usize, ArrayView2<'_, f64>),
    ) -> Result<(), FerricError> {
        self.s1.for_each_panel(|x0, v| {
            for (i, row) in v.rows().into_iter().enumerate() {
                f(x0 + i, matrices(row, self.nbf)[0]);
            }
            Ok(())
        })
    }

    /// `f(x, [∂F_σ/∂x; σ])` for every coordinate in order.
    pub(super) fn for_each_f1(
        &self,
        mut f: impl FnMut(usize, &[ArrayView2<'_, f64>]),
    ) -> Result<(), FerricError> {
        self.f1.for_each_panel(|x0, v| {
            for (i, row) in v.rows().into_iter().enumerate() {
                f(x0 + i, &matrices(row, self.nbf));
            }
            Ok(())
        })
    }

    /// `Cᵀ (∂F_spin/∂x) C_occ` for every coordinate.
    pub(super) fn f1_mo(
        &self,
        spin: usize,
        frame: &MoFrame<'_>,
    ) -> Result<Vec<Array2<f64>>, FerricError> {
        let mut out = Vec::with_capacity(self.n_coords());
        self.for_each_f1(|_, f| out.push(frame.to_mo(f[spin])))?;
        Ok(out)
    }

    /// `Cᵀ (∂S/∂x) C_occ` for every coordinate.
    pub(super) fn s1_mo(&self, frame: &MoFrame<'_>) -> Result<Vec<Array2<f64>>, FerricError> {
        let mut out = Vec::with_capacity(self.n_coords());
        self.for_each_s1(|_, s| out.push(frame.to_mo(s)))?;
        Ok(out)
    }

    /// Copies of one spin's `∂F/∂x` (support functions and tests).
    pub(super) fn f1_matrices(&self, spin: usize) -> Result<Vec<Array2<f64>>, FerricError> {
        let mut out = Vec::with_capacity(self.n_coords());
        self.for_each_f1(|_, f| out.push(f[spin].to_owned()))?;
        Ok(out)
    }
}

/// The XC first-order matrices are formed whole, by one pass over the grid,
/// before they are added to the stores: a `[memory] storage` of `disk` or
/// `recompute` is told so.
pub(super) fn xc_storage_notice(
    natoms: usize,
    nbf: usize,
    nspin: usize,
) -> Result<(), FerricError> {
    memory_only_notice(
        "the Kohn-Sham Hessian's XC first-order matrices V_xc^x",
        (3 * natoms * nspin * nbf * nbf).saturating_mul(F64_BYTES),
    )
}

/// Where the two stores live and how many coordinates (whole atoms) are built
/// at a time: `([F, S], bytes charged for them)`.
///
/// The width is the widest the budget holds. It cannot change a number, so
/// what the pool has free may narrow it. A budget below the narrowest build is
/// not refused here: the pool is, by name, when the arrays are charged.
fn first_order_residency(
    prep: &PreparedBasis,
    natoms: usize,
    nspin: usize,
    budget: Fock1Budget,
) -> Result<([Residency; 2], usize), FerricError> {
    let (sq, n3, nsh) = (prep.nbasis() * prep.nbasis(), 3 * natoms, prep.nshells());
    let wants = |w: usize| {
        [
            StoreWant::new(F1_LABEL, n3, nspin * sq, w),
            StoreWant::new(S1_LABEL, n3, sq, w),
        ]
    };
    let plan_for = |w: usize, bytes: usize| {
        let mut plan = MemoryPlan::with_budget_bytes(bytes, "analytic Hessian");
        plan.reserve(
            "screening tables, pair list and density copies",
            4 * nsh * nsh + 2 * nspin * sq,
            Lifetime::Resident,
        );
        plan.reserve(
            "one-electron panel and one group partial",
            (2 + nspin) * w * sq,
            Lifetime::Transient,
        );
        plan
    };
    let peak = |w: usize| {
        let tier = if w >= n3 { Tier::Memory } else { Tier::Disk };
        let stores: usize = wants(w).iter().map(|s| s.charged_elems(tier)).sum();
        plan_for(w, usize::MAX)
            .peak_bytes()
            .saturating_add(stores.saturating_mul(F64_BYTES))
    };
    let ceiling = if budget.charge_outputs {
        MemoryPlan::from_global_pool(budget.explicit, FOCK1_PLANE)
            .budget_bytes()
            .max(peak(3.min(n3)))
    } else {
        usize::MAX
    };
    let w = 3 * widest_fitting(natoms, |a| peak(3 * a) <= ceiling);
    let wants = wants(w);
    let r = decide_all(&mut plan_for(w, ceiling), &wants)?;
    let charged = wants[0].charged_elems(r[0].tier) + wants[1].charged_elems(r[1].tier);
    Ok(([r[0], r[1]], charged.saturating_mul(F64_BYTES)))
}

pub(super) fn first_order_ao(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    natoms: usize,
    extra: &[PointCharge],
    specs: &[FockSpec<'_>],
    budget: Fock1Budget,
) -> Result<FirstOrderAo, FerricError> {
    let (nbf, nspin) = (prep.nbasis(), specs.len());
    let (n3, sq) = (3 * natoms, nbf * nbf);
    let ([rf, rs], bytes) = first_order_residency(prep, natoms, nspin, budget)?;
    let _charge = budget.charge("matrices", bytes)?;
    // `∂T/∂x` and `∂V/∂x` of one panel, freed before the CPHF.
    let _h_charge = budget.charge(
        "one-electron panel",
        (2 * rf.panel_rows.min(n3) * sq).saturating_mul(F64_BYTES),
    )?;
    let store = |p: Panels<'_>| {
        p.into_store().ok_or_else(|| {
            FerricError::General("the first-order matrices have no recomputed form".to_string())
        })
    };
    let f1 = with_first_order_walk(prep, op, bounds, specs, |walk| {
        store(Panels::build(
            n3,
            nspin * sq,
            F1_LABEL,
            &rf,
            |x0, mut out| {
                walk.fill(x0, out.view_mut(), budget.band_bytes)?;
                let mut h = Array2::<f64>::zeros((out.nrows(), sq));
                add_one_electron_derivs(prep, extra, x0, h.view_mut())?;
                for (mut row, h) in out.rows_mut().into_iter().zip(h.rows()) {
                    for sp in 0..nspin {
                        let mut f = row.slice_mut(s![sp * sq..(sp + 1) * sq]);
                        f += &h;
                    }
                }
                Ok(())
            },
        )?)
    })?;
    let s1 = store(Panels::build(n3, sq, S1_LABEL, &rs, |x0, out| {
        fill_deriv1_1e(prep, &[], ffi::OP_OVERLAP, x0, out)
    })?)?;
    Ok(FirstOrderAo {
        nbf,
        nspin,
        s1,
        f1,
        _charge,
    })
}

/// `out[x] = ∂T/∂x + ∂V/∂x` for the coordinates `x0 ..` of `out` (zeroed, one
/// `nbf²` row each), `V` the attraction to the nuclei and to `extra`.
pub(super) fn add_one_electron_derivs(
    prep: &PreparedBasis,
    extra: &[PointCharge],
    x0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    fill_deriv1_1e(prep, &[], ffi::OP_KINETIC, x0, out.view_mut())?;
    let mut v = Array2::<f64>::zeros(out.dim());
    fill_deriv1_1e(prep, extra, ffi::OP_NUCLEAR, x0, v.view_mut())?;
    out += &v;
    Ok(())
}

/// The matrices of every nuclear coordinate that `fill(0, rows)` writes into
/// zeroed `(3N, nbf²)` rows.
pub(super) fn deriv1_1e_matrices(
    prep: &PreparedBasis,
    natoms: usize,
    fill: impl FnOnce(usize, ArrayViewMut2<'_, f64>) -> Result<(), FerricError>,
) -> Result<Vec<Array2<f64>>, FerricError> {
    let nbf = prep.nbasis();
    let mut rows = Array2::<f64>::zeros((3 * natoms, nbf * nbf));
    fill(0, rows.view_mut())?;
    Ok(rows
        .rows()
        .into_iter()
        .map(|row| matrices(row, nbf)[0].to_owned())
        .collect())
}

/// Full AO matrices `∂O/∂x` of a 1e operator for the nuclear coordinates `x0
/// ..` of `out` (zeroed, one `nbf²` row each), including (nuclear attraction)
/// the operator-centre derivatives.
pub(super) fn fill_deriv1_1e(
    prep: &PreparedBasis,
    extra: &[PointCharge],
    op_kind: std::os::raw::c_int,
    x0: usize,
    mut out: ArrayViewMut2<'_, f64>,
) -> Result<(), FerricError> {
    let (n_charges, mut centres) = one_electron_centres(op_kind, prep, extra);
    let mut eng = Engine::new_1e_deriv(op_kind, prep, 1e-14)?;
    if n_charges > 0 {
        load_charges(&mut eng, prep, extra)?;
    }
    let (nbf, x1) = (prep.nbasis(), x0 + out.nrows());
    let dims = prep.shell_dims();
    let offs = prep.shell_offsets();
    let sh2at = prep.shell_to_atom();
    let here = |atom: usize| atom != EXTERNAL_CENTRE && 3 * atom < x1 && 3 * atom + 3 > x0;
    for (s1, s2) in Triangle::Lower.pairs(prep.nshells()) {
        centres[0] = sh2at[s1];
        centres[1] = sh2at[s2];
        if !centres.iter().any(|&atom| here(atom)) {
            continue;
        }
        let Some(blocks) = eng.compute_1e_deriv_block_n(prep, s1, s2, n_charges) else {
            continue;
        };
        let n = dims[s1] * dims[s2];
        for (k, &atom) in centres.iter().enumerate() {
            if !here(atom) {
                continue;
            }
            for a in (0..3).filter(|a| (x0..x1).contains(&(3 * atom + a))) {
                let src = &blocks[(3 * k + a) * n..(3 * k + a + 1) * n];
                let pair = (offs[s1], dims[s1], offs[s2], dims[s2]);
                let m = out
                    .row_mut(3 * atom + a - x0)
                    .into_shape_with_order((nbf, nbf))
                    .map_err(|e| FerricError::General(format!("1e derivative row: {e}")))?;
                scatter_pair_block(m, src, pair, s1 != s2);
            }
        }
    }
    Ok(())
}

/// Add a shell-pair block (row-major n1 × n2) at (o1, o2), and its transpose
/// at (o2, o1) when the canonical pair stands for both orders.
fn scatter_pair_block(
    mut m: ArrayViewMut2<'_, f64>,
    src: &[f64],
    (o1, n1, o2, n2): (usize, usize, usize, usize),
    both: bool,
) {
    for i in 0..n1 {
        for j in 0..n2 {
            let v = src[i * n2 + j];
            m[(o1 + i, o2 + j)] += v;
            if both {
                m[(o2 + j, o1 + i)] += v;
            }
        }
    }
}

/// `G^x` for every nuclear coordinate x and every [`FockSpec`], in memory:
/// `g[spec][x]` ([`FirstOrderWalk::fill`]).
pub(super) fn deriv1_g_matrices(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    natoms: usize,
    specs: &[FockSpec<'_>],
    budget: Fock1Budget,
) -> Result<Vec<Vec<Array2<f64>>>, FerricError> {
    let (nbf, n3) = (prep.nbasis(), 3 * natoms);
    let cols = specs.len() * nbf * nbf;
    let _acc_charge = budget.charge("accumulator", (n3 * cols).saturating_mul(F64_BYTES))?;
    let mut g = Array2::<f64>::zeros((n3, cols));
    with_first_order_walk(prep, op, bounds, specs, |walk| {
        walk.fill(0, g.view_mut(), budget.band_bytes)
    })?;
    Ok((0..specs.len())
        .map(|sp| {
            g.rows()
                .into_iter()
                .map(|row| matrices(row, nbf)[sp].to_owned())
                .collect()
        })
        .collect())
}

/// `G^x_pq = Σ_rs [∂(pq|rs)/∂x D^J_rs − k ∂(pr|qs)/∂x D^K_rs]` for nuclear
/// coordinates x and every [`FockSpec`] `(D^J, D^K, k)`, from ERI first
/// derivatives (PySCF `make_h1`'s `vj1 − ½vk1`, UHF `vj1 − vk1a/b`, +
/// transpose). Each quartet's derivatives are computed once for all specs.
///
/// Memory planes (`deriv_walk`): the density bounds, the work list, the
/// operands' copies and one band of group partials, each under its own name.
struct FirstOrderWalk<'w> {
    prep: &'w PreparedBasis,
    walk: QuartetWalk<'w>,
    ops: Vec<FockOperands<'w>>,
    /// `None` when no quartet is left.
    pool: Option<EnginePool>,
    /// The contraction rotation `prep` and the densities are in.
    rotation: Option<&'w RotatedJk>,
    _copies_charge: Reservation,
}

/// `f` on the walk of `specs`: on the contraction-rotated shells when the
/// bounds carry a rotation (`G^x = T G'^x Tᵀ` from the rotated densities `Tᵀ D
/// T`, as for J and K).
fn with_first_order_walk<R>(
    prep: &PreparedBasis,
    op: Operator,
    bounds: &SchwarzBounds,
    specs: &[FockSpec<'_>],
    f: impl FnOnce(&FirstOrderWalk<'_>) -> Result<R, FerricError>,
) -> Result<R, FerricError> {
    let Some(r) = crate::gradient::gradient_rotation(prep, op, bounds)? else {
        return f(&FirstOrderWalk::new(prep, op, bounds, specs, None)?);
    };
    let nbf = prep.nbasis();
    let _copies_charge = deriv_walk::charge_density_copies(
        FOCK1_PLANE,
        (2 * specs.len() * nbf * nbf).saturating_mul(F64_BYTES),
    )?;
    let rot: Vec<(Array2<f64>, Array2<f64>)> = specs
        .iter()
        .map(|sp| (r.forward(sp.coulomb), r.forward(sp.exchange)))
        .collect();
    let rspecs: Vec<FockSpec<'_>> = specs
        .iter()
        .zip(&rot)
        .map(|(sp, (j, k))| FockSpec {
            coulomb: j,
            exchange: k,
            k_scale: sp.k_scale,
        })
        .collect();
    // Bound: a tail temporary would outlive the rotated densities it borrows.
    let walk = FirstOrderWalk::new(&r.basis.prep, op, &r.bounds, &rspecs, Some(&*r))?;
    f(&walk)
}

impl<'w> FirstOrderWalk<'w> {
    fn new(
        prep: &'w PreparedBasis,
        op: Operator,
        bounds: &'w SchwarzBounds,
        specs: &[FockSpec<'w>],
        rotation: Option<&'w RotatedJk>,
    ) -> Result<Self, FerricError> {
        let nsh = prep.nshells();
        let (mut tj, mut tk) = (
            Array2::<f64>::zeros((nsh, nsh)),
            Array2::<f64>::zeros((nsh, nsh)),
        );
        for sp in specs {
            shell_block_max_into(prep, &sp.coulomb.view(), 1.0, &mut tj);
            shell_block_max_into(prep, &sp.exchange.view(), sp.k_scale, &mut tk);
        }
        symmetrize_max(&mut tj);
        symmetrize_max(&mut tk);
        let walk = QuartetWalk::new(
            bounds,
            Weight::Linear { tj, tk },
            FOCK1_SCREEN,
            MAX_QUARTET_GROUPS,
            FOCK1_PLANE,
        )?;
        let ops: Vec<FockOperands<'w>> = specs.iter().map(FockOperands::new).collect();
        let _copies_charge = deriv_walk::charge_density_copies(
            FOCK1_PLANE,
            deriv_walk::owned_bytes(ops.iter().flat_map(|o| [&o.dj, &o.dk])),
        )?;
        let pool = (walk.n_groups() > 0)
            .then(|| EnginePool::from_fn(|| Engine::new_2e_deriv(op, prep, eri_precision())))
            .transpose()?;
        Ok(FirstOrderWalk {
            prep,
            walk,
            ops,
            pool,
            rotation,
            _copies_charge,
        })
    }

    /// `G^x` of the coordinates `x0 ..` of `out` (zeroed; one row per
    /// coordinate, the specs' `nbf²` matrices one after the other).
    ///
    /// The quartets come from a [`QuartetWalk`] screened at [`FOCK1_SCREEN`]
    /// against the pairwise density bound ([`Weight::Linear`]), in at most
    /// [`MAX_QUARTET_GROUPS`] fixed groups; each group fills a partial of
    /// `out`'s shape, folded in group order
    /// (`grouped_deterministic_fold_columns`, buffers reused). The groups do
    /// not depend on `out`, so a row has the same bits in every panel and at
    /// every thread count. Quartets with no centre in the panel are skipped.
    fn fill(
        &self,
        x0: usize,
        mut out: ArrayViewMut2<'_, f64>,
        band_bytes: usize,
    ) -> Result<(), FerricError> {
        let Some(pool) = &self.pool else {
            return Ok(());
        };
        let prep = self.prep;
        let (nbf, nspec) = (prep.nbasis(), self.ops.len());
        let (sq, x1) = (nbf * nbf, x0 + out.nrows());
        let (dims, offs, sh2at) = (
            prep.shell_dims(),
            prep.shell_offsets(),
            prep.shell_to_atom(),
        );
        let here = |atom: usize| 3 * atom < x1 && 3 * atom + 3 > x0;
        // Partials held at once: the band budget over the partial size, never
        // more than MAX_FOLD_PARTIALS or the group count, narrowed to what the
        // pool has free (the band changes no bit).
        let part_bytes = out.len().saturating_mul(F64_BYTES);
        let (band, _band_charge) = deriv_walk::charge_group_band(
            FOCK1_PLANE,
            (band_bytes / part_bytes.max(1))
                .clamp(1, crate::reduce::MAX_FOLD_PARTIALS)
                .min(self.walk.n_groups()),
            part_bytes,
        )?;
        let acc = out.as_slice_mut().ok_or_else(|| {
            FerricError::General("Hessian first-order Fock: panel layout".to_string())
        })?;
        crate::reduce::grouped_deterministic_fold_columns(
            acc,
            self.walk.n_groups(),
            band,
            &mut Vec::new(),
            |g, y| {
                y.fill(0.0);
                let mut v = Vec::new();
                let mut tiles: Vec<FockTiles> = (0..nspec).map(|_| FockTiles::default()).collect();
                let mut work = FockWork::default();
                pool.with(|eng| {
                    self.walk.for_each_in_group(g, |s1, s2, s3, s4| {
                        if ![s1, s2, s3, s4].iter().any(|&s| here(sh2at[s])) {
                            return;
                        }
                        let Some(dq) = eng.compute_eri_deriv_quartet(prep, s1, s2, s3, s4) else {
                            return;
                        };
                        let blk = QuartetBlock::new(dims, offs, sh2at, s1, s2, s3, s4);
                        for (t, o) in tiles.iter_mut().zip(&self.ops) {
                            t.gather(o, &blk);
                        }
                        let (atoms, n_atoms) = distinct_atoms(&blk.atoms);
                        for &atom in &atoms[..n_atoms] {
                            for a in (0..3).filter(|a| (x0..x1).contains(&(3 * atom + a))) {
                                atom_summed_deriv(dq, &blk, atom, a, &mut v);
                                for (si, t) in tiles.iter().enumerate() {
                                    let m = (3 * atom + a - x0) * nspec + si;
                                    t.scatter(
                                        &v,
                                        &blk,
                                        &mut y[m * sq..(m + 1) * sq],
                                        nbf,
                                        &mut work,
                                    );
                                }
                            }
                        }
                    });
                });
            },
        );
        if let Some(r) = self.rotation {
            for m in acc.chunks_exact_mut(sq) {
                let rotated = Array2::from_shape_vec((nbf, nbf), m.to_vec())
                    .map_err(|e| FerricError::General(format!("rotated first-order Fock: {e}")))?;
                let back = r.back(&rotated)?;
                for (d, s) in m.iter_mut().zip(back.iter()) {
                    *d = *s;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of the first-order matrices computed in panels of any width, one
    /// coordinate included, have the bits of the whole build, on bounds with
    /// and without a contraction rotation (water/cc-pVDZ rotates).
    #[test]
    fn a_panel_has_the_bits_of_the_whole_build() {
        let _slot = ferric_testkit::pool::CleanSlot::acquire();
        let mol = ferric_testkit::molecules::water_xyz();
        let prep =
            PreparedBasis::new(&mol, &ferric_core::basis::bundled("cc-pvdz").unwrap()).unwrap();
        let op = Operator::coulomb();
        let n = prep.nbasis();
        let sym = |a: f64| {
            Array2::from_shape_fn((n, n), |(i, j)| {
                (a * (i + j) as f64).sin() / (1.0 + i.abs_diff(j) as f64)
            })
        };
        let (d, da) = (sym(0.7), sym(1.3));
        let specs = [1.0, 0.5].map(|k_scale| FockSpec {
            coulomb: &d,
            exchange: &da,
            k_scale,
        });
        let (n3, cols) = (3 * mol.atoms.len(), 2 * n * n);
        let band = crate::reduce::default_band_bytes();
        for rotate in [false, true] {
            let bounds = SchwarzBounds::compute(op, &prep).unwrap();
            if rotate {
                bounds
                    .gc
                    .set_request(Some(crate::direct_jk::GcRotate::Auto));
            }
            with_first_order_walk(&prep, op, &bounds, &specs, |walk| {
                assert_eq!(walk.rotation.is_some(), rotate);
                let mut whole = Array2::<f64>::zeros((n3, cols));
                walk.fill(0, whole.view_mut(), band)?;
                assert!(whole.iter().any(|x| x.abs() > 1e-2));
                for w in [1usize, 3, 6] {
                    let mut cut = Array2::<f64>::zeros((n3, cols));
                    for x0 in (0..n3).step_by(w) {
                        let x1 = (x0 + w).min(n3);
                        walk.fill(x0, cut.slice_mut(s![x0..x1, ..]), band)?;
                    }
                    assert!(
                        cut.iter()
                            .zip(&whole)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "rotate {rotate}, {w} coordinates at a time"
                    );
                }
                Ok(())
            })
            .unwrap();
        }
        let extra = [];
        let mut whole = Array2::<f64>::zeros((n3, n * n));
        add_one_electron_derivs(&prep, &extra, 0, whole.view_mut()).unwrap();
        assert!(whole.iter().any(|x| x.abs() > 1e-2));
        for x in 0..n3 {
            let mut row = Array2::<f64>::zeros((1, n * n));
            add_one_electron_derivs(&prep, &extra, x, row.view_mut()).unwrap();
            assert!(
                row.iter()
                    .zip(whole.row(x))
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "one-electron row {x}"
            );
        }
    }
}
