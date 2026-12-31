//! Both spins' `B_σ(P|ia)` on the tensor store, for the open-shell
//! aux-basis log-det dRPA and the open-shell SR-MP2 + LR-RPA scan.
//!
//! # Layout
//!
//! `B_σ` is held in occupied panels ([`ferric_mp2::u_rimp2::u_ov_panels`]):
//! one row per active occupied orbital, the panel of `n` of them the aux-major
//! block `(naux, n·nvir_σ)`. That block is both what the U-MP2 pair loop
//! multiplies and an ov panel of the frequency loop, so one factor serves
//! both, and in memory (one panel) it is the array of one AO pass, with no
//! copy.
//!
//! # The dRPA
//!
//! `ε̃(iω) = I + Σ_σ B_σ S_σ(ω)² B_σᵀ`, `S_σ² = 2 e_ia / (ω² + e_ia²)`: the
//! closed-shell panel loop ([`crate::panel_freq::dielectrics_over_channels`])
//! with two channels. A signed interaction (terf as Coulomb RI minus terfc
//! RI) stacks the two factors' rows and applies the signature after the sum
//! ([`crate::energy::eval_signed_trace_log_summands`]).
//!
//! # Plan
//!
//! One [`UStorePlan`] decides every factor that is alive at once: both spins,
//! and for a terf scan the held Coulomb pair beside the terfc one. Panel
//! height, frequency panel width and the first batch of frequencies follow
//! (shape, budget) alone, so the tier changes no bit. Per stage it charges
//!
//! * the fill: the metric (two `naux²`), one MO chunk and, in narrower panels,
//!   the panel being produced; the AO source is built at what is left;
//! * the pair loop: one worker's `g_i` (more run when the budget holds them);
//! * the dRPA: `naux²` per frequency of a batch and one scaled panel per
//!   frequency group;
//!
//! beside the factors at their tiers. The whole blocks that the fill and the
//! pair loop form around a panel that cuts one count towards the panel height
//! and are charged, but refuse no run: one that holds no panel beside them runs
//! at one orbital per panel and holds that much over its budget. A block is cut
//! only below 256 virtual orbitals, so it is a few hundred columns. A batch is at most eight frequencies
//! with every factor in memory (as many `naux²` as the in-core loop holds on
//! eight workers) and as many as fit otherwise, so that a factor on disk is
//! read, or a recomputed one regenerated, as few times as the budget allows.
//! The frequencies are independent: the batch changes no bit.

use crate::config::Chi0Backend;
use crate::energy::{dielectric_trace_log_summand, panel_sizing_workers};
use crate::panel_freq::{accumulate_channels, OvChannel, OvPanelSource};
use crate::sternheimer::{finish_panelled_dielectric, finish_signed_dielectric, SYRK_SUM_BLOCK};
use ferric_core::memory::plan::{widest_fitting, Lifetime, MemoryPlan};
use ferric_core::memory::pool::{reserve_global, try_reserve_global, Reservation};
use ferric_core::orbitals::OrbitalSpaces;
use ferric_core::worker_width::WorkerWidth;
use ferric_core::FerricError;
use ferric_integrals::basis_bridge::PreparedBasis;
use ferric_integrals::operator::Operator;
use ferric_mo::intermediates::SpinOv;
use ferric_mo::metric_factor::CrossDressing;
use ferric_mo::mo_factors::{cut_panel_bytes, gathered_pair_bytes};
use ferric_mo::mo_rows::mo_stream_scratch_bytes;
use ferric_mo::omega_ri::RiFit;
use ferric_mo::ov_store::u_mo_side_worker_bytes;
use ferric_mp2::u_rimp2::{
    u_ov_panels, u_ov_panels_signed, u_pair_energies_from_panels, SpinChannel, SpinPanels,
    URiMp2Components,
};
use ferric_tensors::grid::Grid;
use ferric_tensors::store::{Panels, Residency, StoragePolicy, StoreWant, Tier};
use ndarray::{s, Array1, Array2, ArrayView2};

/// Label of the factor stores (each names its operator set and spin after it).
pub const U_B_OV_LABEL: &str = "U-RPA B(P|ia) occupied panels";

/// Occupied panels of one spin's `B(P|ia)` read as the ov panels of the
/// frequency loop, `width` columns at a time, starting again at every block of
/// `occ_blocks` (so neither the width nor the occupied panel moves a bit when
/// both are whole blocks). With `neg` the rows are the stacked factor
/// `[B₊; B₋]`, copied panel by panel into one buffer.
pub struct OccOvPanels<'b, 'p> {
    pos: &'b mut Panels<'p>,
    neg: Option<&'b mut Panels<'p>>,
    nvir: usize,
    width: usize,
}

impl<'b, 'p> OccOvPanels<'b, 'p> {
    /// Panels of rows `naux·nvir` (one per occupied orbital), read `width`
    /// columns at a time.
    ///
    /// # Errors
    ///
    /// `nvir = 0`, rows that are not a multiple of it, or a `neg` with other
    /// occupied orbitals or another panel height.
    pub fn new(
        pos: &'b mut Panels<'p>,
        neg: Option<&'b mut Panels<'p>>,
        nvir: usize,
        width: usize,
    ) -> Result<Self, FerricError> {
        let bad = |p: &Panels<'_>| nvir == 0 || !p.cols().is_multiple_of(nvir);
        let mismatch = neg.as_deref().is_some_and(|n| {
            bad(n) || (n.rows(), n.panel_rows()) != (pos.rows(), pos.panel_rows())
        });
        if bad(pos) || mismatch {
            return Err(FerricError::General(format!(
                "occupied ov panels: rows of {} f64 for {nvir} virtual orbitals, or two factors \
                 of different occupied panels",
                pos.cols()
            )));
        }
        let width = width.clamp(1, (pos.panel_rows() * nvir).max(1));
        Ok(Self {
            pos,
            neg,
            nvir,
            width,
        })
    }

    /// Rows of the `+` factor.
    fn n_pos(&self) -> usize {
        self.pos.cols() / self.nvir
    }
}

/// The blocks of occupied orbitals the ring's sums start again at: at least
/// [`SYRK_SUM_BLOCK`] columns `n·nvir` each.
fn occ_blocks(nocc: usize, nvir: usize) -> Grid {
    Grid::of_items(nocc, nvir, SYRK_SUM_BLOCK)
}

fn shape_err(e: ndarray::ShapeError) -> FerricError {
    FerricError::General(format!("occupied ov panel shape: {e}"))
}

/// A whole occupied panel `(n, naux·nvir)` as the aux-major `(naux, n·nvir)`
/// block it holds.
fn aux_major<'a>(
    v: &'a ArrayView2<'_, f64>,
    nvir: usize,
) -> Result<ArrayView2<'a, f64>, FerricError> {
    let (n, cols) = v.dim();
    let data = v
        .as_slice()
        .ok_or_else(|| FerricError::General("occupied ov panel is not contiguous".into()))?;
    ArrayView2::from_shape((cols / nvir, n * nvir), data).map_err(shape_err)
}

impl OvPanelSource for OccOvPanels<'_, '_> {
    fn naux(&self) -> usize {
        self.n_pos() + self.neg.as_deref().map_or(0, |n| n.cols() / self.nvir)
    }
    fn nov(&self) -> usize {
        self.pos.rows() * self.nvir
    }
    fn width(&self) -> usize {
        self.width
    }
    fn for_each_panel(
        &mut self,
        f: &mut dyn FnMut(usize, usize, ArrayView2<'_, f64>) -> Result<(), FerricError>,
    ) -> Result<(), FerricError> {
        let (n_pos, naux, nvir, width) = (self.n_pos(), self.naux(), self.nvir, self.width);
        let height = self.pos.panel_rows().max(1);
        let blocks = occ_blocks(self.pos.rows(), nvir);
        let neg = &mut self.neg;
        let mut nbuf = Vec::new();
        let mut stack = Array2::<f64>::zeros((if neg.is_some() { naux } else { 0 }, width));
        self.pos.for_each_panel(|r0, v| {
            let b = aux_major(&v, nvir)?;
            let first = r0 * nvir;
            let mut read = |minus: Option<ArrayView2<'_, f64>>| -> Result<(), FerricError> {
                let cuts = blocks.within(r0, r0 + v.nrows()).flat_map(|(lo, hi)| {
                    let (lo, hi) = ((lo - r0) * nvir, (hi - r0) * nvir);
                    (lo..hi)
                        .step_by(width)
                        .map(move |c0| (c0, (c0 + width).min(hi)))
                });
                for (c0, c1) in cuts {
                    let part = b.slice(s![.., c0..c1]);
                    match &minus {
                        None => f(first + c0, first + c1, part)?,
                        Some(m) => {
                            let mut out = stack.slice_mut(s![.., ..c1 - c0]);
                            out.slice_mut(s![..n_pos, ..]).assign(&part);
                            out.slice_mut(s![n_pos.., ..])
                                .assign(&m.slice(s![.., c0..c1]));
                            f(first + c0, first + c1, out.view())?
                        }
                    }
                }
                Ok(())
            };
            match neg.as_deref_mut() {
                None => read(None),
                Some(n) => n.with_panel(r0 / height, &mut nbuf, |_, w| {
                    read(Some(aux_major(&w, nvir)?))
                })?,
            }
        })
    }
}

/// The shape a [`UStorePlan`] is made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UStoreShape {
    /// Auxiliary functions.
    pub naux: usize,
    /// Orbital basis functions.
    pub nao: usize,
    /// `(active occupied, virtual)` of alpha and beta.
    pub spins: [(usize, usize); 2],
    /// Frequencies of the dRPA quadrature.
    pub n_freq: usize,
}

/// The [`UStoreShape`] of an open-shell molecule with `frozen_core` frozen
/// orbitals per spin and `n_freq` frequencies. `nmo` is `[α, β]`: the orbitals
/// the reference retained, or before the SCF the basis size, their upper bound.
pub fn u_store_shape(
    (mol, obs, dfbs): (&ferric_core::mol::Molecule, &PreparedBasis, &PreparedBasis),
    nmo: [usize; 2],
    frozen_core: usize,
    n_freq: usize,
) -> Result<UStoreShape, FerricError> {
    let spaces = OrbitalSpaces::unrestricted(mol, nmo, frozen_core)?;
    Ok(UStoreShape {
        naux: dfbs.nbasis(),
        nao: obs.nbasis(),
        spins: spaces.alpha_beta()?.map(|s| (s.nocc, s.nvir)),
        n_freq,
    })
}

/// What a run does with the factors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UStoreLoad {
    /// The U-MP2 pair loops run on them.
    pub pairs: bool,
    /// A second (Coulomb) pair of factors stays beside the current one.
    pub held: bool,
    /// The dRPA of the stacked `[B₊; B₋]` runs (`2 naux` rows).
    pub signed_ring: bool,
}

/// Where both spins' factors live and the widths of the loops that read them
/// (see the module docs).
#[derive(Clone, Debug)]
pub struct UStorePlan {
    /// Alpha and beta of the operator being computed.
    pub residency: [Residency; 2],
    /// Alpha and beta of the held Coulomb pair (equal to `residency` when the
    /// run holds none).
    pub held: [Residency; 2],
    /// Columns per panel of the frequency loop.
    pub width: usize,
    /// Frequencies per sweep over the panels.
    pub batch: usize,
    /// Occupied orbitals of a pair-loop wave the budget holds.
    pub pair_width: WorkerWidth,
    /// Budget to build the AO source at.
    pub ao_budget: usize,
    /// The largest stage, everything included but the AO source of the fill.
    pub peak_bytes: usize,
    /// Bytes charged for the whole run: the factors at their tiers and what a
    /// recomputed one keeps.
    pub resident_bytes: usize,
    /// Extra bytes of the fill, the pair loop and the dRPA.
    pub fill_bytes: usize,
    /// One worker's `g_i` and the blocks formed around cut panels.
    pub pair_bytes: usize,
    /// Accumulators and scaled panels of one batch.
    pub ring_bytes: usize,
}

const F64: usize = 8;

/// The sizes a plan is built from, at one panel height.
struct Sizes {
    shape: UStoreShape,
    load: UStoreLoad,
    nocc_max: usize,
    /// Count the whole blocks formed around a panel that cuts one.
    blocks: bool,
}

impl Sizes {
    fn new(shape: UStoreShape, load: UStoreLoad) -> Self {
        let nocc_max = shape.spins[0].0.max(shape.spins[1].0).max(1);
        Self {
            shape,
            load,
            nocc_max,
            blocks: true,
        }
    }

    /// The tallest panels of which three per factor fit in `avail` f64 beside
    /// the fill and the smallest loop, whole blocks of the ring's sums for both
    /// spins (their grids nest), at least one orbital. The blocks formed around
    /// a cut panel are left out where not even one orbital fits beside them.
    fn panel_height(&self, avail: usize) -> usize {
        let least = self.pair().max(self.ring(1, 1));
        let holds = |z: &Self, h: usize| {
            z.set(h)
                .saturating_mul(3 * z.sets())
                .saturating_add(least.max(z.fill(h)).max(z.pair_loop(h)))
                <= avail
        };
        let admit = self.least();
        let sizes = if holds(self, 1) { self } else { &admit };
        let [a, b] = (self.shape.spins).map(|(o, v)| occ_blocks(o, v.max(1)).block());
        Grid::new(self.nocc_max, a.max(b))
            .whole_or_less(widest_fitting(self.nocc_max, |h| holds(sizes, h)))
    }

    /// These sizes without the blocks formed around a cut panel: what a run is
    /// admitted on.
    fn least(&self) -> Self {
        Self {
            blocks: false,
            ..*self
        }
    }

    fn sets(&self) -> usize {
        1 + usize::from(self.load.held)
    }

    /// Elements of a panel of `h` occupied orbitals per spin.
    fn panels(&self, h: usize) -> [usize; 2] {
        self.shape
            .spins
            .map(|(o, v)| o.min(h).saturating_mul(v).saturating_mul(self.shape.naux))
    }

    /// The whole dressing blocks a panel of `h` that cuts one is formed in:
    /// one spin at a time.
    fn cut(&self, h: usize) -> usize {
        if !self.blocks {
            return 0;
        }
        let of = |(o, v)| cut_panel_bytes(self.shape.naux, (o, v), h) / F64;
        let [a, b] = self.shape.spins.map(of);
        a.max(b)
    }

    /// Both spins' panels of `h` occupied orbitals.
    fn set(&self, h: usize) -> usize {
        let [a, b] = self.panels(h);
        a.saturating_add(b)
    }

    /// The MO chunk of a fill in panels of `h`: both spins in one pass when
    /// they are whole, else one spin's panel.
    fn chunk(&self, h: usize) -> usize {
        // A cut panel is formed as whole blocks, which the chunk spans.
        let cols = self.shape.spins.map(|(o, v)| {
            let formed = usize::from(self.blocks) * cut_panel_bytes(1, (o, v), h) / F64;
            formed.max(o.min(h).saturating_mul(v))
        });
        let width = if h >= self.nocc_max {
            cols[0].saturating_add(cols[1])
        } else {
            cols[0].max(cols[1])
        };
        mo_stream_scratch_bytes(self.shape.naux, width) / F64
    }

    /// The fill beside the factors: the metric and its factor, the MO chunk,
    /// and the panel being produced when a panel is not the whole factor.
    fn fill(&self, h: usize) -> usize {
        let metric = self.shape.naux.saturating_mul(self.shape.naux);
        let produced = if h >= self.nocc_max {
            0
        } else {
            let [a, b] = self.panels(h);
            a.max(b).saturating_mul(2).saturating_add(self.cut(h))
        };
        metric
            .saturating_mul(2)
            .saturating_add(self.chunk(h))
            .saturating_add(produced)
    }

    /// One pair-loop worker's `g_i`.
    fn pair(&self) -> usize {
        if !self.load.pairs {
            return 0;
        }
        let [(oa, va), (ob, vb)] = self.shape.spins;
        u_mo_side_worker_bytes(oa, va, ob, vb) / F64
    }

    /// The pair loop in panels of `h`: one worker, and the block of right
    /// orbitals gathered from panels that cut one.
    fn pair_loop(&self, h: usize) -> usize {
        self.pair().saturating_add(self.gathered(h))
    }

    fn gathered(&self, h: usize) -> usize {
        if !self.load.pairs || !self.blocks {
            return 0;
        }
        let of = |(o, v)| gathered_pair_bytes(self.shape.naux, (o, v), h) / F64;
        let [a, b] = self.shape.spins.map(of);
        a.max(b)
    }

    /// Rows of the widest dielectric.
    fn rows(&self) -> usize {
        self.shape.naux * (1 + usize::from(self.load.signed_ring))
    }

    /// Scaled panels alive for a batch of `n` (one per frequency group, and
    /// the stacked one of a signed factor).
    fn scaled(&self, n: usize) -> usize {
        n.min(panel_sizing_workers()) + usize::from(self.load.signed_ring)
    }

    /// The dRPA at `n` frequencies per batch and panels of `w` columns.
    fn ring(&self, n: usize, w: usize) -> usize {
        if self.shape.n_freq == 0 {
            return 0;
        }
        let m = self.rows();
        n.saturating_mul(m)
            .saturating_mul(m)
            .saturating_add(self.scaled(n).saturating_mul(m).saturating_mul(w))
    }

    /// What a recomputed factor keeps for its producer and its readers: the
    /// metric factor, the MO chunk, and beside the panel its want charges the
    /// pair loop's second panel and the producer's output.
    fn regenerated(&self, h: usize) -> usize {
        let [a, b] = self.panels(h);
        let metric = self.shape.naux.saturating_mul(self.shape.naux);
        metric
            .saturating_add(self.chunk(h))
            .saturating_add(a.max(b).saturating_mul(2))
            .saturating_add(self.cut(h))
    }
}

impl UStorePlan {
    /// Decide the factors of `shape` for `load` under `budget` bytes and the
    /// storage policy in force.
    ///
    /// # Errors
    ///
    /// Not even recomputed factors in panels of one occupied orbital fit, or
    /// `storage = "memory"` and the factors do not.
    pub fn decide(
        label: &str,
        shape: UStoreShape,
        load: UStoreLoad,
        budget: usize,
    ) -> Result<Self, FerricError> {
        use ferric_tensors::store::{residency::move_notice, scratch, storage_policy};
        let free = scratch::free_bytes(&scratch::scratch_dir());
        Self::decide_with(
            label,
            (shape, load),
            budget,
            (storage_policy()?, free),
            &mut |w, tier| move_notice(label, w, tier),
        )
    }

    /// The errors of [`decide`](Self::decide) for a stage that runs later,
    /// without its notices.
    pub(crate) fn check(
        label: &str,
        shape: UStoreShape,
        load: UStoreLoad,
        budget: usize,
    ) -> Result<(), FerricError> {
        use ferric_tensors::store::{scratch, storage_policy};
        let free = scratch::free_bytes(&scratch::scratch_dir());
        let storage = (storage_policy()?, free);
        Self::decide_with(label, (shape, load), budget, storage, &mut |_, _| ()).map(|_| ())
    }

    /// [`decide`](Self::decide) with the policy, the free scratch bytes
    /// (`None`: ample) and the move notice injected.
    pub fn decide_with(
        label: &str,
        (shape, load): (UStoreShape, UStoreLoad),
        budget: usize,
        (policy, disk_free): (StoragePolicy, Option<u64>),
        notice: &mut dyn FnMut(&StoreWant, Tier),
    ) -> Result<Self, FerricError> {
        let z = Sizes::new(shape, load);
        let nocc_max = z.nocc_max;
        let avail = budget / F64;
        // Panel height: every occupied orbital when all the factors fit beside
        // the smallest loop and the fill (one AO pass, whose output is the
        // store); else the tallest panel of which three per factor do (two on
        // disk or in the pair loop, one being produced).
        let least = z.pair().max(z.ring(1, 1));
        let whole = z.sets().saturating_mul(z.set(nocc_max));
        let fits_whole = whole.saturating_add(least.max(z.fill(nocc_max))) <= avail;
        let admit = z.least();
        let height = if fits_whole {
            nocc_max
        } else {
            z.panel_height(avail)
        };
        let beside = if fits_whole {
            whole
        } else {
            z.set(height).saturating_mul(3 * z.sets()).min(whole)
        };
        // Frequency panel and batch from what those panels leave.
        let nvir_max = shape.spins[0].1.max(shape.spins[1].1).max(1);
        let cols = shape
            .spins
            .iter()
            .map(|&(o, v)| o.min(height).saturating_mul(v))
            .max()
            .unwrap_or(1)
            .max(1);
        let room = avail.saturating_sub(beside);
        let full = panel_sizing_workers().min(shape.n_freq.max(1));
        let batch = widest_fitting(full, |n| z.ring(n, nvir_max.min(cols)) <= room);
        let m = z.rows();
        let width = Grid::new(cols, SYRK_SUM_BLOCK).whole_or_less(
            room.saturating_sub(z.ring(batch, 0)) / z.scaled(batch).saturating_mul(m).max(1),
        );

        let spin_names = ["alpha", "beta"];
        let plan_for = |tiers: &[Tier]| {
            let mut p = MemoryPlan::with_budget_bytes(budget, label);
            p.reserve(
                "fill: metric and its factor, MO chunk, panel being produced",
                admit.fill(height),
                Lifetime::Transient,
            );
            p.reserve(
                "pair loop: g_i of one worker",
                admit.pair_loop(height),
                Lifetime::Transient,
            );
            p.reserve(
                &format!("dRPA: {batch} dielectrics of {m}^2, scaled panels of {width} columns"),
                z.ring(batch, width),
                Lifetime::Transient,
            );
            if tiers.contains(&Tier::Recompute) {
                p.reserve(
                    "recomputed B(P|ia): metric factor, MO chunk, two more panels",
                    admit.regenerated(height),
                    Lifetime::Resident,
                );
            }
            // The held pair leaves memory first: it is read once per point,
            // the current one is also written once per operator.
            let mut wants = Vec::with_capacity(4);
            let sets: &[&str] = if load.held {
                &["held Coulomb", "current operator"]
            } else {
                &["current operator"]
            };
            for set in sets {
                for (spin, &(o, v)) in spin_names.iter().zip(&shape.spins) {
                    wants.push(
                        StoreWant::new(
                            format!("{U_B_OV_LABEL}, {set}, {spin}"),
                            o,
                            shape.naux.saturating_mul(v),
                            height,
                        )
                        .recomputable(),
                    );
                }
            }
            (p, wants)
        };
        let (plan, r) =
            ferric_tensors::store::decide_tier_dependent(plan_for, policy, disk_free, notice);
        let r = r?;
        let residency = [r[r.len() - 2], r[r.len() - 1]];
        let held = [r[0], r[1]];
        let transient = admit
            .fill(height)
            .max(admit.pair_loop(height))
            .max(z.ring(batch, width))
            * F64;
        let resident_bytes = plan.peak_bytes().saturating_sub(transient);
        // A recomputed factor forms its blocks again at every read.
        let recomputed = r.iter().any(|r| r.tier == Tier::Recompute);
        let formed = z
            .regenerated(height)
            .saturating_sub(admit.regenerated(height))
            * F64;
        let formed = if recomputed { formed } else { 0 };
        // Off memory a sweep costs a read (or a rebuild) of every panel: take
        // as many frequencies per sweep as fit.
        let off = r.iter().any(|r| r.tier != Tier::Memory);
        let batch = if off && batch == full && shape.n_freq > full {
            widest_fitting(shape.n_freq, |n| {
                resident_bytes.saturating_add(z.ring(n.max(full), width).saturating_mul(F64))
                    <= budget
            })
            .max(full)
        } else {
            batch
        };
        let ring_bytes = z.ring(batch, width).saturating_mul(F64);
        let ring_bytes = ring_bytes.saturating_add(formed);
        let fill_bytes = z.fill(height) * F64;
        let pair_bytes = (z.pair_loop(height) * F64).saturating_add(formed);
        let loops = pair_bytes.max(ring_bytes);
        let pair_width = WorkerWidth::admit(
            &format!("{label} pair loop"),
            // One gathered block for the whole loop, a `g_i` per worker; the
            // block takes only what one worker leaves.
            pair_bytes
                .saturating_sub(z.pair() * F64)
                .saturating_add(resident_bytes)
                .min(budget.saturating_sub(z.pair() * F64))
                .max(resident_bytes),
            z.pair() * F64,
            budget,
        )?;
        // A recomputed factor keeps the source through the loops; otherwise it
        // stands beside the fill alone.
        let beside_source = resident_bytes.saturating_add(if recomputed {
            fill_bytes.max(loops)
        } else {
            fill_bytes
        });
        let ao_budget = ferric_mo::mo_factors::usable_source_budget(
            budget.saturating_sub(beside_source),
            (shape.naux, shape.nao),
            budget,
        );
        Ok(Self {
            residency,
            held,
            width,
            batch: batch.max(1),
            pair_width,
            ao_budget,
            peak_bytes: resident_bytes.saturating_add(fill_bytes.max(loops)),
            resident_bytes,
            fill_bytes,
            pair_bytes,
            ring_bytes,
        })
    }
}

/// Say, and keep in the record of choices, that a run holds more than its budget:
/// the blocks formed around panels that cut one ([`UStorePlan::peak_bytes`]).
fn note_over_budget(label: &str, peak: usize, budget: usize) {
    use ferric_core::memory::{choices, resolve_numeric_budget};
    let over = peak.saturating_sub(budget);
    if over == 0 {
        return;
    }
    let text = format!(
        "{:.3} MB over the {:.3} MB budget, for whole blocks around the narrowest panels \
         (the energy is not affected)",
        over as f64 / 1e6,
        budget as f64 / 1e6
    );
    eprintln!("note: {label}: runs {text}. A larger budget avoids this.");
    choices::record("u-rpa-memory", text, resolve_numeric_budget(Some(budget)));
}

/// The factors of one operator, alpha then beta.
pub(crate) type SpinFactors<'p> = [Panels<'p>; 2];

/// An open-shell run on the store: the reference's orbital blocks and
/// energies, the plan and its pool charge.
pub(crate) struct UStore<'a> {
    obs: &'a PreparedBasis,
    dfbs: &'a PreparedBasis,
    spins: [SpinOv; 2],
    eps: [&'a [f64]; 2],
    plan: UStorePlan,
    label: String,
    metric_budget: usize,
    /// Stands in for the dense factor of a `SpinChannel`, which nothing reads.
    none: Array2<f64>,
    _factors: Reservation,
}

impl<'a> UStore<'a> {
    /// Plan and charge a run of `load` on the UHF-shaped reference `uhf`.
    pub(crate) fn new(
        label: String,
        (mol, obs, dfbs, uhf): (
            &ferric_core::mol::Molecule,
            &'a PreparedBasis,
            &'a PreparedBasis,
            &'a ferric_scf::ScfResult,
        ),
        frozen_core: usize,
        (load, n_freq): (UStoreLoad, usize),
        budget: usize,
    ) -> Result<Self, FerricError> {
        let spaces = uhf.orbital_spaces(mol, frozen_core)?;
        let spins = ferric_mp2::u_rimp2::both_spin_ov_blocks(uhf, &spaces)?;
        let nmo = spaces.alpha_beta()?.map(|s| s.nmo());
        let shape = u_store_shape((mol, obs, dfbs), nmo, frozen_core, n_freq)?;
        let plan = UStorePlan::decide(&label, shape, load, budget)?;
        note_over_budget(&label, plan.peak_bytes, budget);
        let _factors = reserve_global(&format!("{label} [B(P|ia)]"), plan.resident_bytes)?;
        Ok(Self {
            obs,
            dfbs,
            spins,
            eps: [uhf.eps_a(), uhf.eps_b()],
            plan,
            label,
            metric_budget: budget,
            none: Array2::zeros((0, 0)),
            _factors,
        })
    }

    /// Active occupied and virtual energies per spin, alpha first.
    pub(crate) fn energies(&self) -> [(&'a [f64], &'a [f64]); 2] {
        [
            self.spins[0].energies(self.eps[0]),
            self.spins[1].energies(self.eps[1]),
        ]
    }

    /// Both spins' factors under `op`, fitted as `fit` says; `held` for the pair that stays through
    /// a signed scan. The AO source leaves memory under the `disk` and
    /// `recompute` storage policies, as the closed-shell store route's does.
    pub(crate) fn build(
        &self,
        op: Operator,
        held: bool,
        fit: &RiFit,
    ) -> Result<SpinFactors<'_>, FerricError> {
        let _fill = self.phase("fill", self.plan.fill_bytes);
        let residency = if held {
            &self.plan.held
        } else {
            &self.plan.residency
        };
        let source = self.source_budget()?;
        let t = crate::timing::Stage::start("updep:b_ov_store(ERI3+metric+MOtransform)");
        let b = u_ov_panels(
            (self.obs, self.dfbs, op, fit),
            &self.spins,
            residency,
            source,
            self.metric_budget,
            U_B_OV_LABEL,
        )?;
        t.end();
        Ok(b)
    }

    /// Both spins' factors of `op` fitted in the metric of `fit`
    /// ([`CrossDressing`]): those entering with `+1`
    /// where a held pair would be, then those entering with `-1`.
    pub(crate) fn build_signed(
        &self,
        op: Operator,
        fit: Operator,
    ) -> Result<(SpinFactors<'_>, SpinFactors<'_>), FerricError> {
        // The dressing is made before the first integral and is small beside a
        // fill, unless there are fewer orbital pairs than fitting functions.
        let dressing = CrossDressing::build_bytes(self.dfbs.nbasis());
        let _fill = self.phase("fill", self.plan.fill_bytes.max(dressing));
        let t = crate::timing::Stage::start("updep:b_ov_store(ERI3+metric+MOtransform)");
        let dressing = CrossDressing::new(op, fit, self.dfbs)?;
        let [pos, neg] = u_ov_panels_signed(
            (self.obs, self.dfbs),
            &dressing,
            &self.spins,
            [&self.plan.held, &self.plan.residency],
            self.source_budget()?,
            U_B_OV_LABEL,
        )?;
        t.end();
        Ok((pos, neg))
    }

    /// The budget the AO source is built at, under the storage policy.
    fn source_budget(&self) -> Result<usize, FerricError> {
        crate::b_ov_store::ao_source_budget(
            self.plan.ao_budget,
            self.dfbs.nbasis(),
            self.obs.nbasis(),
        )
    }

    /// Soft pool charge of one stage beside the factors.
    fn phase(&self, what: &str, bytes: usize) -> Option<Reservation> {
        try_reserve_global(&format!("{} [{what}]", self.label), bytes)
    }

    /// The U-MP2 blocks and the same-spin direct sums of `pos` (minus `neg`).
    pub(crate) fn pair_energies<'p>(
        &self,
        pos: &mut SpinFactors<'p>,
        neg: Option<&mut SpinFactors<'p>>,
    ) -> Result<(URiMp2Components, [f64; 2]), FerricError> {
        const LOOP: &str = "U-RPA pair loop g_i blocks";
        let _pairs = self.phase("pair loop g_i", self.plan.pair_bytes);
        let run = self.plan.pair_width.run_width(LOOP);
        let wave = |p: &Panels<'_>| match p.tier() {
            Tier::Memory => run,
            _ => run.min(p.panel_rows()),
        };
        let mut waves = [wave(&pos[0]), wave(&pos[1])];
        if let Some(n) = &neg {
            waves = [waves[0].min(wave(&n[0])), waves[1].min(wave(&n[1]))];
        }
        // `_pairs` is one worker's block; the rest run beside it.
        let [nocc_a, nocc_b] = self.energies().map(|(occ, _)| occ.len());
        let live = waves[0].min(nocc_a).max(waves[1].min(nocc_b));
        let _others = self.plan.pair_width.charge_others(LOOP, live);
        let [pa, pb] = pos;
        let (na, nb) = match neg {
            Some([a, b]) => (Some(a), Some(b)),
            None => (None, None),
        };
        u_pair_energies_from_panels(
            SpinPanels { pos: pa, neg: na },
            SpinPanels { pos: pb, neg: nb },
            (
                SpinChannel::of(&self.spins[0], &self.none, self.eps[0]),
                SpinChannel::of(&self.spins[1], &self.none, self.eps[1]),
            ),
            waves,
            true,
        )
    }

    /// The per-frequency summands `ln det ε̃ − tr(ε̃ − I)` of the spin-summed
    /// dRPA of `pos` (minus `neg`).
    pub(crate) fn trace_log_summands<'p>(
        &self,
        pos: &mut SpinFactors<'p>,
        neg: Option<&mut SpinFactors<'p>>,
        freqs: &[f64],
    ) -> Result<Vec<f64>, FerricError> {
        self.trace_log_summands_on(Chi0Backend::Dense, pos, neg, freqs)
    }

    /// [`trace_log_summands`](Self::trace_log_summands) with the energy
    /// denominator of χ₀ evaluated by `kernel`.
    pub(crate) fn trace_log_summands_on<'p>(
        &self,
        kernel: Chi0Backend,
        pos: &mut SpinFactors<'p>,
        neg: Option<&mut SpinFactors<'p>>,
        freqs: &[f64],
    ) -> Result<Vec<f64>, FerricError> {
        let _ring = self.phase("dRPA dielectrics", self.plan.ring_bytes);
        let [pa, pb] = pos;
        let (na, nb) = match neg {
            Some([a, b]) => (Some(a), Some(b)),
            None => (None, None),
        };
        let mut factors = [
            SpinPanels { pos: pa, neg: na },
            SpinPanels { pos: pb, neg: nb },
        ];
        let energies = self.energies();
        let loops = (self.plan.width, self.plan.batch);
        u_trace_log_summands_on(kernel, &mut factors, energies, freqs, loops)
    }
}

/// The summands of a spin-summed dRPA over occupied panels: per spin the `+`
/// factor and, for a signed interaction, the `−` one; `energies` the active
/// occupied and virtual orbital energies of each spin; `width` columns per
/// panel and `batch` frequencies per sweep. A spin with no excitation adds
/// nothing.
pub fn u_trace_log_summands<'b, 'p>(
    factors: &mut [SpinPanels<'b, 'p>; 2],
    energies: [(&[f64], &[f64]); 2],
    freqs: &[f64],
    loops: (usize, usize),
) -> Result<Vec<f64>, FerricError> {
    u_trace_log_summands_on(Chi0Backend::Dense, factors, energies, freqs, loops)
}

/// [`u_trace_log_summands`] with the energy denominator of χ₀ evaluated by
/// `kernel`, each spin on nodes for its own gaps.
fn u_trace_log_summands_on<'b, 'p>(
    kernel: Chi0Backend,
    factors: &mut [SpinPanels<'b, 'p>; 2],
    energies: [(&[f64], &[f64]); 2],
    freqs: &[f64],
    (width, batch): (usize, usize),
) -> Result<Vec<f64>, FerricError> {
    use ferric_integrals::blas_threads::with_blas_threads;
    use rayon::prelude::*;
    let mut out = Vec::with_capacity(freqs.len());
    for fs in freqs.chunks(batch.max(1)) {
        let mut srcs = Vec::with_capacity(2);
        let mut scales: Vec<Vec<Array1<f64>>> = Vec::with_capacity(2);
        let kernels = fs
            .iter()
            .map(|&w| crate::laplace_chi0::backend_at(kernel, &energies, w))
            .collect::<Result<Vec<_>, FerricError>>()?;
        // Rows of the `+` factor when the factors are signed.
        let mut signed = None;
        for (SpinPanels { pos, neg }, (eo, ev)) in factors.iter_mut().zip(energies) {
            if eo.is_empty() || ev.is_empty() {
                continue;
            }
            let src = OccOvPanels::new(pos, neg.as_deref_mut(), ev.len(), width)?;
            signed = src.neg.is_some().then(|| src.n_pos());
            srcs.push(src);
            scales.push(
                fs.iter()
                    .zip(&kernels)
                    .map(|(&w, &k)| crate::laplace_chi0::backend_scale_factors(k, (eo, ev), w, 2.0))
                    .collect::<Result<_, FerricError>>()?,
            );
        }
        if srcs.is_empty() {
            return Ok(vec![0.0; freqs.len()]);
        }
        let mut channels: Vec<OvChannel<'_>> = srcs
            .iter_mut()
            .zip(&scales)
            .map(|(src, scales)| OvChannel { src, scales })
            .collect();
        let mut accs = accumulate_channels(&mut channels)?;
        let part: Vec<f64> = with_blas_threads(1, || {
            accs.par_iter_mut()
                .map(|e| match signed {
                    None => {
                        finish_panelled_dielectric(e);
                        dielectric_trace_log_summand(e, "dielectric log-det failed")
                    }
                    Some(n_pos) => {
                        finish_signed_dielectric(e, n_pos);
                        dielectric_trace_log_summand(e, "signed dielectric log-det failed")
                    }
                })
                .collect::<Result<Vec<f64>, FerricError>>()
        })?;
        out.extend(part);
    }
    Ok(out)
}
